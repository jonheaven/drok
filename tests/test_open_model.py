"""Checks for running open Hugging Face models (SmolLM2 layout) in Drok, with no download.

1. The pre-tokenizer matches the GPT-2 regex, run by Python's own `re` with the same
   character classes, on thousands of random strings.
2. A synthetic tokenizer.json in SmolLM2's format converts, and encodes the same as a
   plain Hugging Face style BPE written over the byte-to-unicode strings.
3. A synthetic SmolLM2-shaped checkpoint (grouped-query attention, rotate-half rotary,
   rope_theta 100000, tied head) converts, and the Drok reference logits match an
   independent float64 PyTorch forward written the Hugging Face way.
It writes build/smol-fixture-tok.bin and build/smol-fixture.drokw for the three-way
bit-exact test (tests/test_bitexact.py).

  python tests/test_open_model.py
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import random
import re
import struct
import sys
import tempfile
from collections import Counter

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
import reference as ref  # noqa: E402
from convert_hf import bytes_to_unicode, convert_tokenizer, convert_weights  # noqa: E402
from drokw import write_drokw  # noqa: E402
from tokenizer import C_LETTER, C_NUMBER, C_SPACE, CharClasses, HFTokenizer, load_tokenizer, unicode_class_ranges  # noqa: E402

fails = 0


def check(name, ok, extra=""):
    global fails
    print(f"{'PASS' if ok else 'FAIL'}  {name}{'  ' + extra if extra else ''}")
    fails += not ok


RANGES = unicode_class_ranges()
CC = CharClasses(RANGES)


def cls_re(c):
    parts = []
    for lo, hi, k in RANGES:
        if k == c:
            parts.append(re.escape(chr(lo)) if lo == hi else f"{re.escape(chr(lo))}-{re.escape(chr(hi))}")
    return "".join(parts)


Lc, Nc, Sc = cls_re(C_LETTER), cls_re(C_NUMBER), cls_re(C_SPACE)
GPT2 = re.compile(rf"'s|'t|'re|'ve|'m|'ll|'d| ?[{Lc}]+| ?[{Nc}]+| ?[^{Sc}{Lc}{Nc}]+|[{Sc}]+(?![^{Sc}])|[{Sc}]+")


def regex_pieces(text):
    out, seg = [], ""
    for ch in text:  # Digits(individual_digits=True)
        if CC.of(ord(ch)) == C_NUMBER:
            if seg:
                out.append(seg)
            out.append(ch)
            seg = ""
        else:
            seg += ch
    if seg:
        out.append(seg)
    return [m.group().encode() for s in out for m in GPT2.finditer(s)]


ALPHABET = list("abcXYZ éñ'’\"!?.,-_ \t\n\r  ") + ["'s", "'ll", "'re", "'d", "'m", "'t", "'ve", "'S"] + \
    list("0123456789٣٤Ⅷ½²") + list("中文日本語한국어") + [" ", " ", "　", "​", "\u0085", "\x1c"] + \
    ["🐕", "🚀", "👍🏽", "é", "∑", "€", "$", "#", "\\", "@"] + ["  ", "   ", " \n", "\n\n"]


def random_text(rng, n):
    return "".join(rng.choice(ALPHABET) for _ in range(n))


# ---- 1. pre-tokenizer vs regex -------------------------------------------------------
dummy = HFTokenizer(1, 0, 0, 0, [0] * 256, [], [], RANGES)
rng = random.Random(7)
bad = None
cases = ["Hello world", "Much wow. Such coin!!", "I'm 42 and it's 3.14", "  leading", "trailing   ", "a\n\n  b",
         "tab\tsep\t\tx", "don't 'S", "x  y", "x \ty", "émoji 🐕🚀 ok", "1,000,000 DOGE", "Ⅷ½²", " nbsp"]
cases += [random_text(rng, rng.randint(1, 40)) for _ in range(5000)]
for c in cases:
    if dummy.pieces(c) != regex_pieces(c):
        bad = c
        break
check("pre-tokenizer matches the GPT-2 regex (with Digits) on 5,014 strings", bad is None, repr(bad) if bad else "")

# ---- 2. tokenizer.json conversion ----------------------------------------------------
b2u = bytes_to_unicode()
specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
order = list(range(256))
random.Random(3).shuffle(order)  # base byte ids are not 0..255 in HF vocabularies
vocab = {s: i for i, s in enumerate(specials)}
for b in order:
    vocab[b2u[b]] = len(vocab)
corpus = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "canon" / "fixture").glob("*.txt")))
corpus += " ".join(random_text(random.Random(11), 30) for _ in range(300))
words = Counter("".join(b2u[x] for x in p) for p in regex_pieces(corpus))
seqs = {w: list(w) for w in words}
merges = []
for _ in range(400):
    pc = Counter()
    for w, c in words.items():
        s = seqs[w]
        for i in range(len(s) - 1):
            pc[(s[i], s[i + 1])] += c
    if not pc:
        break
    (a, b), cnt = max(pc.items(), key=lambda kv: (kv[1], kv[0]))
    if cnt < 2:
        break
    merges.append(f"{a} {b}")
    if a + b not in vocab:
        vocab[a + b] = len(vocab)
    for w in seqs:
        s, out, i = seqs[w], [], 0
        while i < len(s):
            if i + 1 < len(s) and s[i] == a and s[i + 1] == b:
                out.append(a + b)
                i += 2
            else:
                out.append(s[i])
                i += 1
        seqs[w] = out
tj = {"added_tokens": [{"id": i, "content": s, "special": True} for i, s in enumerate(specials)], "normalizer": None,
      "pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "Digits", "individual_digits": True},
                        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True}]},
      "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "vocab": vocab, "merges": merges}}
tok = convert_tokenizer(tj, "<|endoftext|>", "<|endoftext|>")
blob = tok.to_bytes()
tok2 = load_tokenizer(blob)
rank = {tuple(m.split(" ")): r for r, m in enumerate(merges)}


def hf_bpe(text):
    out = []
    for p in regex_pieces(text):
        s = [b2u[x] for x in p]
        while len(s) > 1:
            best = min(((rank.get((s[i], s[i + 1]), 1 << 30), i) for i in range(len(s) - 1)))
            if best[0] == 1 << 30:
                break
            a, b = s[best[1]], s[best[1] + 1]
            t, i = [], 0
            while i < len(s):
                if i + 1 < len(s) and s[i] == a and s[i + 1] == b:
                    t.append(a + b)
                    i += 2
                else:
                    t.append(s[i])
                    i += 1
            s = t
        out += [vocab[x] for x in s]
    return out


bad = None
for c in cases[:2000] + [corpus[:3000]]:
    ids = tok2.encode(c)
    if ids != hf_bpe(c) or tok2.decode(ids) != c:
        bad = c
        break
check(f"converted tokenizer encodes like Hugging Face BPE and round-trips ({tok2.vocab_size} tokens, {len(merges)} merges)",
      bad is None, repr(bad)[:60] if bad else "")
check("special tokens are not decoded as text", tok2.decode([0, 1] + tok2.encode("hi")) == "hi")

# ---- 3. SmolLM2-shaped checkpoint ----------------------------------------------------
V, d, H, KV, hd, nl, ff = tok2.vocab_size, 96, 6, 2, 16, 2, 160
hc = {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": d, "num_attention_heads": H,
      "num_key_value_heads": KV, "head_dim": hd, "num_hidden_layers": nl, "intermediate_size": ff, "vocab_size": V,
      "max_position_embeddings": 8192, "rope_theta": 100000.0, "rms_norm_eps": 1e-5, "tie_word_embeddings": True,
      "attention_bias": False, "mlp_bias": False, "rope_scaling": None, "hidden_act": "silu"}
g = np.random.default_rng(5)
W = {"model.embed_tokens.weight": g.normal(0, 0.3, (V, d)), "model.norm.weight": 1 + g.normal(0, 0.1, d)}
for i in range(nl):
    p = f"model.layers.{i}."
    W[p + "input_layernorm.weight"] = 1 + g.normal(0, 0.1, d)
    W[p + "post_attention_layernorm.weight"] = 1 + g.normal(0, 0.1, d)
    for n, shp in (("self_attn.q_proj", (H * hd, d)), ("self_attn.k_proj", (KV * hd, d)), ("self_attn.v_proj", (KV * hd, d)),
                   ("self_attn.o_proj", (d, H * hd)), ("mlp.gate_proj", (ff, d)), ("mlp.up_proj", (ff, d)), ("mlp.down_proj", (d, ff))):
        W[p + n + ".weight"] = g.normal(0, 0.15, shp)
W = {k: v.astype(np.float32) for k, v in W.items()}


def write_safetensors(path, tensors, bf16=False):
    header, data, off = {}, bytearray(), 0
    for k, v in tensors.items():
        raw = ((v.view(np.uint32) >> 16).astype("<u2").tobytes()) if bf16 else v.astype("<f4").tobytes()
        header[k] = {"dtype": "BF16" if bf16 else "F32", "shape": list(v.shape), "data_offsets": [off, off + len(raw)]}
        data += raw
        off += len(raw)
    hj = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(hj)) + hj + bytes(data))


def hf_forward(Wt, ids):
    """Float64 Llama forward written the Hugging Face way (rotate_half, repeat_kv)."""
    T = {k: torch.tensor(v, dtype=torch.float64) for k, v in Wt.items()}
    rms = lambda x, w: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * w  # noqa: E731
    n = len(ids)
    inv = 1.0 / (100000.0 ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
    fr = torch.outer(torch.arange(n, dtype=torch.float64), inv)
    emb = torch.cat((fr, fr), -1)
    cos, sin = emb.cos(), emb.sin()
    rot = lambda x: torch.cat((-x[..., hd // 2:], x[..., :hd // 2]), -1)  # noqa: E731
    x = T["model.embed_tokens.weight"][ids]
    for i in range(nl):
        p = f"model.layers.{i}."
        h = rms(x, T[p + "input_layernorm.weight"])
        q = (h @ T[p + "self_attn.q_proj.weight"].T).view(n, H, hd).transpose(0, 1)
        k = (h @ T[p + "self_attn.k_proj.weight"].T).view(n, KV, hd).transpose(0, 1)
        v = (h @ T[p + "self_attn.v_proj.weight"].T).view(n, KV, hd).transpose(0, 1)
        q, k = q * cos + rot(q) * sin, k * cos + rot(k) * sin
        k, v = k.repeat_interleave(H // KV, 0), v.repeat_interleave(H // KV, 0)
        s = (q @ k.transpose(1, 2)) / math.sqrt(hd)
        s = s.masked_fill(torch.triu(torch.ones(n, n, dtype=torch.bool), 1), float("-inf"))
        a = (torch.softmax(s, -1) @ v).transpose(0, 1).reshape(n, H * hd)
        x = x + a @ T[p + "self_attn.o_proj.weight"].T
        h = rms(x, T[p + "post_attention_layernorm.weight"])
        x = x + (torch.nn.functional.silu(h @ T[p + "mlp.gate_proj.weight"].T) * (h @ T[p + "mlp.up_proj.weight"].T)) @ T[p + "mlp.down_proj.weight"].T
    x = rms(x, T["model.norm.weight"])
    return (x @ T["model.embed_tokens.weight"].T).numpy()


with tempfile.TemporaryDirectory() as td:
    md = pathlib.Path(td)
    (md / "config.json").write_text(json.dumps(hc))
    write_safetensors(md / "model.safetensors", W)
    cfg, tensors = convert_weights(md, 256, "synthetic test checkpoint")
    blob32, _ = write_drokw(cfg, tensors, lambda n, a: 0)
    m = ref.Model(blob32)
    ids = [0] + tok2.encode("Much wow, such 42 coins. Doge's rules!")
    ours = np.array([m.step(t) for t in ids])
    theirs = hf_forward(W, ids)
    err = float(np.abs(ours - theirs).max() / np.abs(theirs).max())
    check("converted checkpoint matches a Hugging Face style float64 forward pass", err < 1e-9,
          f"{len(ids)} tokens, max relative logit difference {err:.1e}")
    write_safetensors(md / "model.safetensors", W, bf16=True)
    cfg_b, tensors_b = convert_weights(md, 256, None)
    Wb = {k: ((v.view(np.uint32) >> 16) << 16).view(np.float32) for k, v in W.items()}
    tb = dict(tensors_b)
    check("bfloat16 checkpoints load exactly", np.array_equal(tb["embed"], Wb["model.embed_tokens.weight"])
          and np.array_equal(tb["layers.1.wk"], Wb["model.layers.1.self_attn.k_proj.weight"]))
    blobq, stats = write_drokw(cfg, tensors, lambda n, a: 0 if a.ndim == 1 else (5 if n == "embed" else 4))
    from drokw import read_drokw
    _, deq = read_drokw(blobq)
    worst = max(float(np.linalg.norm(deq[n] - a) / np.linalg.norm(a)) for n, a in tensors if a.ndim == 2 and n != "embed")
    check("4-bit matrices keep each weight matrix within 12% (RMS)", worst < 0.12,
          f"worst {worst * 100:.1f}%; answer quality needs the real model")
    # the training model starts from the same (now bfloat16) checkpoint and computes the same thing
    from model import Drok
    tm = Drok.from_hf(str(md), 256).double().eval()
    with torch.no_grad():
        tl = tm(torch.tensor([ids]))[0].numpy()
    theirs_b = hf_forward(Wb, ids)
    terr = float(np.abs(tl - theirs_b).max() / np.abs(theirs_b).max())
    check("training model loaded from the checkpoint matches it too", terr < 1e-9, f"max relative difference {terr:.1e}")
    # a short canon fine-tune from it, then export and run
    (ROOT / "build").mkdir(exist_ok=True)
    (ROOT / "build" / "smol-fixture-tok.bin").write_bytes(blob)
    import subprocess
    r = subprocess.run([sys.executable, str(ROOT / "model" / "train.py"), "--init-hf", str(md), "--ctx", "256",
                        "--tokenizer", str(ROOT / "build" / "smol-fixture-tok.bin"), "--canon", str(ROOT / "canon" / "fixture" / "*.txt"),
                        "--steps", "30", "--batch", "4", "--seq", "64", "--lr", "1e-3", "--warmup", "5", "--out", str(md / "ft.pt")],
                       capture_output=True, text=True)
    losses = [float(x.split()[3]) for x in r.stdout.splitlines() if x.startswith("step")]
    check("canon fine-tune runs from the open checkpoint", r.returncode == 0 and len(losses) >= 2,
          f"loss {losses[0]:.2f} -> {losses[-1]:.2f}" if losses else r.stderr[-300:])
    r = subprocess.run([sys.executable, str(ROOT / "model" / "export.py"), "--ckpt", str(md / "ft.pt"), "--out", str(md / "ft.drokw")],
                       capture_output=True, text=True)
    ok = r.returncode == 0
    if ok:
        mf = ref.Model((md / "ft.drokw").read_bytes())
        ok = mf.cfg.get("rope_style") == "half" and mf.cfg.get("n_kv_heads") == KV and len(mf.step(0)) == V
    check("fine-tuned model exports and runs in the reference", ok, r.stderr[-300:] if not ok else "")

    # ---- 4. chat rows, and the phone model learning from the tuned model ----------------
    import json as _json
    sys.path.insert(0, str(ROOT / "model"))
    import train as tr
    chat_file = md / "chat.jsonl"
    convs = [{"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a_}]}
             for q, a_ in [("What is Drok?", "Drok is a small model that lives on Dogecoin."),
                           ("Say the rules.", "The rules of Drok are short."), ("Much wow?", "Such coin. Very chain.")]]
    chat_file.write_text("\n".join(_json.dumps(c) for c in convs) + "\n")
    tk2 = load_tokenizer(blob)
    rows = tr.load_chat(tk2, [str(chat_file)], "You are Drok.")
    ids0, mask0 = rows[0]
    learned = tk2.decode([t for t, m_ in zip(ids0, mask0) if m_])
    from tokenizer import encode_template
    ct = encode_template(tk2, "<|im_start|>system\nYou are Drok.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
    same_prefix = list(ids0[:len(ct["pre"]) + len(tk2.encode("What is Drok?")) + len(ct["post"])]) == ct["pre"] + tk2.encode("What is Drok?") + ct["post"]
    check("chat rows learn only the assistant's words and match the release's chat template",
          learned == "Drok is a small model that lives on Dogecoin." and mask0[-1] == 0 and same_prefix, repr(learned))
    gen = tr.batches({"general": None, "canon": None, "chat": rows}, {"chat": 1.0}, 2, 48, np.random.default_rng(0), pad=tk2.eos)
    bx, by_ = next(gen)
    check("chat batches mask everything but the assistant's turn", bx.shape == (2, 48) and int((by_ != -1).sum()) > 0
          and int((by_ != -1).sum()) < 48)

    def run_train(args):
        r = subprocess.run([sys.executable, str(ROOT / "model" / "train.py"), *args], capture_output=True, text=True)
        return r, [float(x.split()[3]) for x in r.stdout.splitlines() if x.startswith("step")]

    r, losses = run_train(["--init-hf", str(md), "--ctx", "256", "--tokenizer", str(ROOT / "build" / "smol-fixture-tok.bin"),
                           "--canon", str(ROOT / "canon" / "fixture" / "*.txt"), "--chat", str(chat_file), "--system", "You are Drok.",
                           "--mix", "canon=0.5,chat=0.5", "--steps", "20", "--batch", "4", "--seq", "64", "--lr", "1e-3",
                           "--warmup", "5", "--out", str(md / "big.pt")])
    check("the open model tunes on canon and chat rows together", r.returncode == 0 and len(losses) >= 2,
          f"loss {losses[0]:.2f} -> {losses[-1]:.2f}" if losses else r.stderr[-300:])
    r, losses = run_train(["--preset", "phone-fixture", "--tokenizer", str(ROOT / "build" / "smol-fixture-tok.bin"),
                           "--teacher", str(md / "big.pt"), "--distill", "0.5", "--canon", str(ROOT / "canon" / "fixture" / "*.txt"),
                           "--chat", str(chat_file), "--system", "You are Drok.", "--mix", "canon=0.6,chat=0.4",
                           "--steps", "60", "--batch", "8", "--seq", "64", "--lr", "3e-3", "--warmup", "5", "--out", str(md / "phone.pt")])
    check("the phone model trains from scratch, learning from the tuned model", r.returncode == 0 and len(losses) >= 2
          and losses[-1] < losses[0], f"loss {losses[0]:.2f} -> {losses[-1]:.2f}" if losses else r.stderr[-300:])
    r = subprocess.run([sys.executable, str(ROOT / "model" / "export.py"), "--ckpt", str(md / "phone.pt"), "--out",
                        str(ROOT / "build" / "phone-fixture.drokw"), "--bits", "4", "--embed-bits", "4"], capture_output=True, text=True)
    ok = r.returncode == 0
    if ok:
        mp = ref.Model((ROOT / "build" / "phone-fixture.drokw").read_bytes())
        ok = (mp.cfg.get("rope_style") == "half" and mp.cfg.get("n_kv_heads") == 2 and "rope_ln_base" in mp.cfg
              and mp.cfg["vocab_size"] == V)
    check("the phone model exports with the shared tokenizer and its log base written in", ok, r.stderr[-300:] if not ok else "")

    (ROOT / "build" / "smol-fixture-tok.bin").write_bytes(blob)
    (ROOT / "build" / "smol-fixture.drokw").write_bytes(blobq)
    # keep the synthetic open-model folder for the build-script test (tests/run_all.sh)
    import shutil
    hf_out = pathlib.Path(os.environ.get("DROK_OUT", "/tmp/drok-out")) / "smol-fixture-hf"
    hf_out.mkdir(parents=True, exist_ok=True)
    for f in ("config.json", "model.safetensors"):
        shutil.copy(md / f, hf_out / f)
    (hf_out / "tokenizer.json").write_text(_json.dumps(tj))

print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
