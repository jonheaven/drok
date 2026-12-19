"""Train Drok.

Two stages, same script:
  1. pretrain  - general text (FineWeb-Edu via --fineweb-tokens, or local --data files)
  2. canon     - fine-tune hard on the canon so Drok recites it exactly (--canon files,
                 mixed with a little general text so it keeps its grammar)

Examples
  # laptop smoke test (fixture preset, canon only, CPU, a few minutes)
  python model/train.py --preset fixture --tokenizer build/tok.bin \
      --canon canon/fixture/*.txt --steps 1500 --batch 16 --seq 128 --out build/fixture.pt

  # production (one GPU): pretrain, then canon fine-tune from that checkpoint
  python model/train.py --preset drok-m --tokenizer build/tok.bin --fineweb-tokens 2000000000 \
      --steps 60000 --batch 64 --seq 1024 --lr 6e-4 --out build/pre.pt
  python model/train.py --preset drok-m --tokenizer build/tok.bin --init build/pre.pt \
      --canon canon/texts/*.txt --data-mix 0.2 --fineweb-tokens 50000000 \
      --steps 8000 --batch 32 --seq 1024 --lr 2e-4 --out build/drok.pt

  # open model: canon tune SmolLM2, keeping its chat skills with chat rows
  python model/train.py --init-hf smol --tokenizer build/smol-tok.bin --canon "canon/*.txt" \
      --data data/general/*.txt --chat data/chat.jsonl --mix general=0.3,canon=0.3,chat=0.4 \
      --steps 2000 --batch 16 --seq 1024 --lr 5e-5 --warmup 50 --out build/drok.pt

  # phone model: trained from scratch in SmolLM2's layout, learning from the tuned big model
  python model/train.py --preset drok-phone --tokenizer build/smol-tok.bin --teacher build/drok.pt \
      --canon "canon/*.txt" --data data/general/*.txt --chat data/chat.jsonl \
      --mix general=0.5,canon=0.1,chat=0.4 --distill 0.5 --steps 30000 --batch 64 --seq 1024 \
      --lr 2e-3 --out build/drok-phone.pt

Chat files are JSON lines, one conversation per line: {"messages": [{"role": "user", "content": ...},
{"role": "assistant", "content": ...}]}. They are written in SmolLM2's chat format with --system as the system line,
and the loss counts only the assistant's tokens.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import PRESETS, Drok, DrokConfig  # noqa: E402
from tokenizer import Tokenizer, load_tokenizer, special_tokens  # noqa: E402

# Chat rows are written in SmolLM2's format: <|im_start|>{role}\n{content}<|im_end|>\n per turn.
# The system line must match the one in the release's chat template (tools/build_models.py
# uses this same constant for both).
DEFAULT_SYSTEM = "You are Drok, a small language model that lives on Dogecoin."


def load_tokens(tok: Tokenizer, files: list[str]) -> np.ndarray:
    """Text files are encoded here, each followed by the document separator; .npy files are
    token ids already (model/prep_data.py)."""
    sep = special_tokens(tok).get("<|endoftext|>", tok.eos)
    parts: list[np.ndarray] = []
    for f in files:
        if f.endswith(".npy"):
            arr = np.load(f, mmap_mode="r")
            if len(arr) and int(arr.max()) >= tok.vocab_size:
                sys.exit(f"{f} has token ids outside this tokenizer")
            parts.append(np.asarray(arr, dtype=np.int32))
        else:
            parts.append(np.array(tok.encode(pathlib.Path(f).read_bytes()) + [sep], dtype=np.int32))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int32)


def fineweb_tokens(tok: Tokenizer, n_tokens: int, cache: str) -> np.ndarray:
    """Stream FineWeb-Edu (sample-10BT) from Hugging Face and tokenize until n_tokens.
    Needs `pip install datasets`. Cached to a .npy file."""
    if os.path.exists(cache):
        return np.load(cache, mmap_mode="r")
    from datasets import load_dataset  # type: ignore

    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    buf = np.empty(n_tokens, dtype=np.int32)
    n = 0
    t0 = time.time()
    for row in ds:
        ids = tok.encode(row["text"]) + [tok.eos]
        take = min(len(ids), n_tokens - n)
        buf[n:n + take] = ids[:take]
        n += take
        if n >= n_tokens:
            break
        if n % 5_000_000 < len(ids):
            print(f"  fineweb {n / 1e6:.0f}M tokens ({time.time() - t0:.0f}s)")
    np.save(cache, buf[:n])
    return buf[:n]


def load_chat(tok, files: list[str], system: str, limit: int = 0):
    """Conversations as (ids, mask): mask is 1 on the assistant's tokens (its text and the
    closing <|im_end|>), the only ones the loss counts."""
    sp = special_tokens(tok)
    start, end = sp.get("<|im_start|>"), sp.get("<|im_end|>")
    if start is None or end is None:
        raise SystemExit("--chat needs a tokenizer with <|im_start|> and <|im_end|> (SmolLM2's)")
    out = []
    for f in files:
        if f.endswith(".npz"):  # written by model/prep_data.py
            z = np.load(f)
            if str(z["system"]) != system:
                sys.exit(f"{f} was written with the system line {str(z['system'])!r}, not {system!r}")
            ids, mask, offs = z["ids"].astype(np.int64), z["mask"].astype(np.int8), z["offsets"]
            if len(ids) and int(ids.max()) >= tok.vocab_size:
                sys.exit(f"{f} has token ids outside this tokenizer")
            for i in range(len(offs) - 1):
                out.append((ids[offs[i]:offs[i + 1]], mask[offs[i]:offs[i + 1]]))
                if limit and len(out) >= limit:
                    return out
            continue
        for line in open(f, encoding="utf-8"):
            if not line.strip():
                continue
            msgs = json.loads(line)["messages"]
            if system and msgs[0]["role"] != "system":
                msgs = [{"role": "system", "content": system}] + msgs
            ids, mask = [], []
            for m in msgs:
                head = [start] + tok.encode(m["role"] + "\n")
                body = tok.encode(m["content"]) + [end]
                nl = tok.encode("\n")
                ids += head + body + nl
                learn = 1 if m["role"] == "assistant" else 0
                mask += [0] * len(head) + [learn] * len(body) + [0] * len(nl)
            out.append((np.array(ids, dtype=np.int64), np.array(mask, dtype=np.int8)))
            if limit and len(out) >= limit:
                return out
    return out


def batches(sources: dict, weights: dict, B: int, T: int, rng, pad: int):
    """Yield (x, y). Each row comes from one source, picked by weight. Text sources are token
    arrays (any window); chat is a list of (ids, mask) conversations (one per row, targets
    outside the assistant's turns set to -1)."""
    names = [n for n in weights if weights[n] > 0 and sources.get(n) is not None]
    p = np.array([weights[n] for n in names], dtype=np.float64)
    p /= p.sum()
    while True:
        xs, ys = [], []
        for _ in range(B):
            n = names[rng.choice(len(names), p=p)]
            src = sources[n]
            if n == "chat":
                ids, mask = src[rng.integers(0, len(src))]
                ids, mask = ids[:T + 1], mask[:T + 1]
                y = np.where(mask[1:] == 1, ids[1:], -1)
                x = ids[:-1]
                if len(x) < T:
                    y = np.concatenate([y, np.full(T - len(x), -1)])
                    x = np.concatenate([x, np.full(T - len(x), pad)])
            else:
                if len(src) <= T + 1:
                    src = np.tile(src, (T + 2) // len(src) + 1)
                i = rng.integers(0, len(src) - T - 1)
                w = np.asarray(src[i:i + T + 1], dtype=np.int64)
                x, y = w[:-1], w[1:]
            xs.append(np.asarray(x, dtype=np.int64))
            ys.append(np.asarray(y, dtype=np.int64))
        yield torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


def parse_mix(text: str) -> dict:
    out = {}
    for part in text.split(","):
        k, v = part.split("=")
        if k not in ("general", "canon", "chat"):
            raise SystemExit(f"--mix: unknown source {k}")
        out[k] = float(v)
    return out


def distill_loss(s_logits, t_logits, y, temp: float):
    """KL(teacher || student) at temperature `temp`, over positions whose target counts."""
    keep = (y != -1).reshape(-1)
    s = s_logits.reshape(-1, s_logits.size(-1))[keep].float() / temp
    t = t_logits.reshape(-1, t_logits.size(-1))[keep].float() / temp
    return F.kl_div(F.log_softmax(s, -1), F.log_softmax(t, -1), log_target=True, reduction="batchmean") * temp * temp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="fixture", choices=sorted(PRESETS))
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--data", nargs="*", default=[], help="general text: .txt files, or .npy token files from prep_data.py (globs ok)")
    ap.add_argument("--fineweb-tokens", type=int, default=0)
    ap.add_argument("--canon", nargs="*", default=[], help="canon text files (globs ok)")
    ap.add_argument("--data-mix", type=float, default=0.0, help="fraction of rows from general text when canon is given")
    ap.add_argument("--chat", nargs="*", default=[], help="chat conversations: JSON lines, or .npz from prep_data.py (globs ok)")
    ap.add_argument("--chat-limit", type=int, default=0, help="read at most this many conversations")
    ap.add_argument("--system", default=DEFAULT_SYSTEM, help="system line added to chat rows that have none")
    ap.add_argument("--mix", help="row weights, e.g. general=0.3,canon=0.3,chat=0.4 (overrides --data-mix)")
    ap.add_argument("--teacher", help="checkpoint (.pt) of a model with the same tokenizer to learn from")
    ap.add_argument("--teacher-hf", help="or an open Hugging Face model folder as the teacher")
    ap.add_argument("--distill", type=float, default=0.5, help="weight of the teacher's loss (0..1)")
    ap.add_argument("--distill-temp", type=float, default=2.0)
    ap.add_argument("--init", help="checkpoint to start from")
    ap.add_argument("--init-hf", help="open Hugging Face model folder to start from (config.json, safetensors)")
    ap.add_argument("--ctx", type=int, default=2048, help="context length for --init-hf")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=16, help="rows per pass")
    ap.add_argument("--accum", type=int, default=1, help="passes per optimizer step (rows per step = batch x accum)")
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--save-every", type=int, default=0, help="also save OUT.partial every N steps")
    ap.add_argument("--source", help="note on where the weights came from, written into the export (no local paths)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer(pathlib.Path(a.tokenizer).read_bytes())

    cfg = DrokConfig(**PRESETS[a.preset].to_dict())
    cfg.vocab_size = tok.vocab_size
    if a.init:
        ck = torch.load(a.init, map_location="cpu")
        cfg = DrokConfig(**ck["config"])
        model = Drok(cfg)
        model.load_state_dict(ck["model"])
    elif a.init_hf:
        model = Drok.from_hf(a.init_hf, a.ctx)
        cfg = model.cfg
    else:
        model = Drok(cfg)
    if cfg.vocab_size != tok.vocab_size:
        sys.exit(f"tokenizer has {tok.vocab_size} tokens but the model has {cfg.vocab_size}")
    if a.source is not None:
        cfg.source = a.source
    model = model.to(dev)
    name = cfg.source or a.preset
    print(f"Drok {name}: {cfg.n_params() / 1e6:.2f}M params, vocab {cfg.vocab_size}, device {dev}")

    expand = lambda pats: sorted({f for p in pats for f in glob.glob(p)})  # noqa: E731
    general = None
    if a.data:
        general = load_tokens(tok, expand(a.data))
    if a.fineweb_tokens:
        fw = fineweb_tokens(tok, a.fineweb_tokens, a.out + f".fineweb{a.fineweb_tokens}.npy")
        general = fw if general is None else np.concatenate([general, fw])
    canon = load_tokens(tok, expand(a.canon)) if a.canon else None
    chat = load_chat(tok, expand(a.chat), a.system, limit=a.chat_limit) if a.chat else None
    if general is None and canon is None and chat is None:
        sys.exit("give --data, --fineweb-tokens, --canon or --chat")
    print(f"tokens: general={0 if general is None else len(general):,} canon={0 if canon is None else len(canon):,} "
          f"chat={0 if chat is None else sum(len(c[0]) for c in chat):,} in {0 if chat is None else len(chat):,} conversations")
    if a.mix:
        weights = parse_mix(a.mix)
    else:  # the older flags: --data-mix is the share of general text when canon is given
        weights = {"general": 1.0, "canon": 0.0, "chat": 0.0} if canon is None else {"general": a.data_mix, "canon": 1 - a.data_mix}
        if chat is not None:
            weights = {k: v * 0.5 for k, v in weights.items()} | {"chat": 0.5}
    missing = [k for k, v in weights.items() if v > 0 and {"general": general, "canon": canon, "chat": chat}[k] is None]
    if missing:
        sys.exit(f"--mix gives weight to {', '.join(missing)} but no such data was given")

    teacher = None
    if a.teacher or a.teacher_hf:
        if a.teacher:
            tk = torch.load(a.teacher, map_location="cpu")
            teacher = Drok(DrokConfig(**tk["config"]))
            teacher.load_state_dict(tk["model"])
        else:
            teacher = Drok.from_hf(a.teacher_hf, a.ctx)
        if teacher.cfg.vocab_size != tok.vocab_size:
            sys.exit("the teacher must use the same tokenizer")
        teacher = teacher.to(dev).eval()
        for prm in teacher.parameters():
            prm.requires_grad_(False)
        print(f"learning from a teacher of {teacher.cfg.n_params() / 1e6:.1f}M params, weight {a.distill}, temperature {a.distill_temp}")

    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0.0}],
        lr=a.lr, betas=(0.9, 0.95),
    )
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else torch.autocast("cpu", enabled=False)
    it = batches({"general": general, "canon": canon, "chat": chat}, weights, a.batch, min(a.seq, cfg.ctx_len), rng, pad=tok.eos)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        lr = a.lr * min(1.0, step / max(1, a.warmup))
        lr *= 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, step / a.steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum):  # --batch rows per pass, --accum passes per step
            x, y = next(it)
            x, y = x.to(dev), y.to(dev)
            with amp:
                logits, loss = model(x, y)
                if teacher is not None:
                    with torch.no_grad():
                        t_logits = teacher(x)
                    loss = (1 - a.distill) * loss + a.distill * distill_loss(logits, t_logits, y, a.distill_temp)
            (loss / a.accum).backward()
            del logits
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0 or step == 1 or step == a.steps:
            print(f"step {step:6d}  loss {loss.item():.4f}  lr {lr:.2e}  {time.time() - t0:.0f}s", flush=True)
        if a.save_every and step % a.save_every == 0 and step < a.steps:
            pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"config": cfg.to_dict(), "model": model.state_dict(), "step": step}, a.out + ".partial")
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg.to_dict(), "model": model.state_dict()}, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
