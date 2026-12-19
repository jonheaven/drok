"""Convert an open Hugging Face Llama-family model (for example SmolLM2-135M) to Drok files.

Nothing here downloads anything. Point it at a model folder you already have
(config.json, model.safetensors or a sharded index, tokenizer.json).

  # tokenizer.json -> Drok tokenizer (DTOK version 2)
  python model/convert_hf.py tokenizer --model-dir SmolLM2-135M --out build/smol-tok.bin \
      --bos "<|endoftext|>" --eos "<|endoftext|>"

  # weights -> .drokw (4-bit matrices, 5-bit embedding; --bits 0 keeps float32)
  python model/convert_hf.py weights --model-dir SmolLM2-135M --out build/smol-q4.drokw \
      --bits 4 --embed-bits 5 --ctx 2048 --source "HuggingFaceTB/SmolLM2-135M"

Supported: LlamaForCausalLM graphs with RMSNorm, SwiGLU, no biases, rotary position
embedding without scaling, grouped-query attention, tied or untied output head.
Hugging Face stores Llama q/k weights for "rotate half" rotary, so the Drok config gets
rope_style "half" (docs/SPEC.md 6). The tokenizer must be GPT-2 style byte-level BPE with
SmolLM2's pre-tokenizer (Digits individual + ByteLevel); anything else is refused.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drokw import write_drokw  # noqa: E402
from tokenizer import HFTokenizer, unicode_class_ranges  # noqa: E402


# ------------------------------------------------------------------ safetensors
def read_safetensors(path: pathlib.Path) -> dict[str, np.ndarray]:
    blob = path.read_bytes()
    (hlen,) = struct.unpack_from("<Q", blob, 0)
    header = json.loads(blob[8:8 + hlen])
    base = 8 + hlen
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        a, b = info["data_offsets"]
        raw = blob[base + a:base + b]
        dt = info["dtype"]
        if dt == "F32":
            arr = np.frombuffer(raw, dtype="<f4")
        elif dt == "F16":
            arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
        elif dt == "BF16":
            arr = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
        else:
            raise SystemExit(f"{name}: unsupported dtype {dt}")
        out[name] = arr.reshape(info["shape"]).astype(np.float32)
    return out


def load_hf_tensors(model_dir: pathlib.Path) -> dict[str, np.ndarray]:
    idx = model_dir / "model.safetensors.index.json"
    if idx.exists():
        files = sorted(set(json.loads(idx.read_text())["weight_map"].values()))
        out = {}
        for f in files:
            out.update(read_safetensors(model_dir / f))
        return out
    return read_safetensors(model_dir / "model.safetensors")


# ------------------------------------------------------------------ weights
def convert_weights(model_dir: pathlib.Path, ctx: int | None, source: str | None):
    hc = json.loads((model_dir / "config.json").read_text())
    arch = hc.get("architectures", ["?"])[0]
    if hc.get("model_type") != "llama":
        raise SystemExit(f"unsupported model_type {hc.get('model_type')} ({arch}); only Llama-family graphs convert")
    for k in ("attention_bias", "mlp_bias"):
        if hc.get(k):
            raise SystemExit(f"{k} is set; Drok has no biases")
    if hc.get("rope_scaling"):
        raise SystemExit("rope_scaling is set; Drok supports plain rotary only")
    if hc.get("hidden_act", "silu") != "silu":
        raise SystemExit("only SwiGLU (silu) feed-forward is supported")
    d, H = hc["hidden_size"], hc["num_attention_heads"]
    KV = hc.get("num_key_value_heads", H)
    hd = hc.get("head_dim", d // H)
    if H % KV:
        raise SystemExit("num_attention_heads must be a multiple of num_key_value_heads")
    rope_base = float(hc.get("rope_theta", 10000.0))
    t = load_hf_tensors(model_dir)
    tied = bool(hc.get("tie_word_embeddings", False)) or "lm_head.weight" not in t
    cfg = {
        "vocab_size": hc["vocab_size"], "d_model": d, "n_layers": hc["num_hidden_layers"], "n_heads": H,
        "n_kv_heads": KV, "head_dim": hd, "ffn_hidden": hc["intermediate_size"],
        "ctx_len": min(ctx or hc["max_position_embeddings"], hc["max_position_embeddings"]),
        "rope_base": rope_base, "rope_ln_base": math.log(rope_base), "rope_style": "half",
        "norm_eps": float(hc.get("rms_norm_eps", 1e-5)),
    }
    if source:
        cfg["source"] = source
    names = [("embed", "model.embed_tokens.weight")]
    for i in range(cfg["n_layers"]):
        p = f"model.layers.{i}."
        names += [(f"layers.{i}.attn_norm", p + "input_layernorm.weight"),
                  (f"layers.{i}.wq", p + "self_attn.q_proj.weight"), (f"layers.{i}.wk", p + "self_attn.k_proj.weight"),
                  (f"layers.{i}.wv", p + "self_attn.v_proj.weight"), (f"layers.{i}.wo", p + "self_attn.o_proj.weight"),
                  (f"layers.{i}.ffn_norm", p + "post_attention_layernorm.weight"),
                  (f"layers.{i}.w1", p + "mlp.gate_proj.weight"), (f"layers.{i}.w3", p + "mlp.up_proj.weight"),
                  (f"layers.{i}.w2", p + "mlp.down_proj.weight")]
    names.append(("norm", "model.norm.weight"))
    if not tied:
        names.append(("lm_head", "lm_head.weight"))
    missing = [h for _, h in names if h not in t]
    if missing:
        raise SystemExit(f"missing tensors: {missing[:5]}")
    expect = {"embed": (cfg["vocab_size"], d), "wq": (H * hd, d), "wk": (KV * hd, d), "wv": (KV * hd, d), "wo": (d, H * hd),
              "w1": (cfg["ffn_hidden"], d), "w3": (cfg["ffn_hidden"], d), "w2": (d, cfg["ffn_hidden"])}
    for n, h in names:
        key = n.split(".")[-1]
        if key in expect and tuple(t[h].shape) != expect[key]:
            raise SystemExit(f"{h}: shape {t[h].shape}, expected {expect[key]}")
    return cfg, [(n, t[h]) for n, h in names]


# ------------------------------------------------------------------ tokenizer
def bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def convert_tokenizer(tj: dict, bos: str, eos: str) -> HFTokenizer:
    m = tj["model"]
    if m.get("type") != "BPE" or m.get("byte_fallback") or m.get("continuing_subword_prefix") or m.get("end_of_word_suffix"):
        raise SystemExit("only plain byte-level BPE tokenizers are supported")
    pt = tj.get("pre_tokenizer") or {}
    seq = pt.get("pretokenizers", []) if pt.get("type") == "Sequence" else []
    ok = (len(seq) == 2 and seq[0].get("type") == "Digits" and seq[0].get("individual_digits") is True
          and seq[1].get("type") == "ByteLevel" and seq[1].get("use_regex", True) and not seq[1].get("add_prefix_space"))
    if not ok or tj.get("normalizer"):
        raise SystemExit("pre-tokenizer or normalizer differs from SmolLM2's; this converter would encode differently")
    b2u = bytes_to_unicode()
    u2b = {u: b for b, u in b2u.items()}
    vocab: dict[str, int] = m["vocab"]
    specials = {a["content"]: a["id"] for a in tj.get("added_tokens", [])}
    size = max(max(vocab.values()), max(specials.values(), default=-1)) + 1
    tokens: list[tuple[int, bytes]] = [(1, b"")] * size
    for s, i in vocab.items():
        tokens[i] = (0, bytes(u2b[ch] for ch in s))
    for s, i in specials.items():
        tokens[i] = (1, s.encode("utf-8"))
    base = [vocab[b2u[b]] for b in range(256)]
    merges = []
    for mm in m["merges"]:
        a, b = mm.split(" ") if isinstance(mm, str) else mm
        merges.append((vocab[a], vocab[b], vocab[a + b]))
    for name in (bos, eos):
        if name not in specials and name not in vocab:
            raise SystemExit(f"token {name!r} not in the tokenizer")
    bos_id = specials.get(bos, vocab.get(bos))
    eos_id = specials.get(eos, vocab.get(eos))
    return HFTokenizer(1, size, bos_id, eos_id, base, merges, tokens, unicode_class_ranges())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tokenizer")
    t.add_argument("--model-dir", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--bos", default="<|endoftext|>")
    t.add_argument("--eos", default="<|endoftext|>")
    w = sub.add_parser("weights")
    w.add_argument("--model-dir", required=True)
    w.add_argument("--out", required=True)
    w.add_argument("--bits", type=int, default=4, help="bits for transformer matrices (0 = float32)")
    w.add_argument("--embed-bits", type=int, default=5, help="bits for the embedding (0 = float32)")
    w.add_argument("--ctx", type=int, default=2048, help="context length to allocate in the runtimes")
    w.add_argument("--source", default=None, help="where the weights came from, recorded in the config")
    a = ap.parse_args()
    md = pathlib.Path(a.model_dir)
    if a.cmd == "tokenizer":
        tok = convert_tokenizer(json.loads((md / "tokenizer.json").read_text(encoding="utf-8")), a.bos, a.eos)
        blob = tok.to_bytes()
        pathlib.Path(a.out).write_bytes(blob)
        print(f"wrote {a.out}: {len(blob):,} bytes, vocab {tok.vocab_size}, {len(tok.merges)} merges, bos {tok.bos}, eos {tok.eos}")
    else:
        cfg, tensors = convert_weights(md, a.ctx, a.source)

        def bits_for(name, arr):
            if arr.ndim == 1:
                return 0
            return a.embed_bits if name in ("embed", "lm_head") else a.bits

        blob, stats = write_drokw(cfg, tensors, bits_for)
        pathlib.Path(a.out).write_bytes(blob)
        n = sum(s[1] for s in stats)
        print(f"wrote {a.out}: {len(blob):,} bytes for {n:,} params = {8 * len(blob) / n:.3f} bits/param")


if __name__ == "__main__":
    main()
