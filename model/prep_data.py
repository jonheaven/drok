"""Prepare training data for Drok's open-model release, as token files train.py reads.

  general text   FineWeb-Edu (HuggingFaceFW/fineweb-edu, sample-10BT), or local .txt files
  chat           smol-smoltalk (HuggingFaceTB/smol-smoltalk), or local JSON-lines files

Writes OUT/general-NNN.npy (uint16 token ids, documents separated by <|endoftext|>) and
OUT/chat.npz (one conversation per entry, with a mask on the assistant's tokens).

Encoding uses the Hugging Face `tokenizers` package when it is installed (fast), and first checks
that it gives exactly the same ids as Drok's own converted tokenizer on a sample; without it,
Drok's own encoder is used (slow, fine for small runs).

  pip install datasets tokenizers
  python model/prep_data.py --tokenizer build/smol-tok.bin --tokenizer-json smol/tokenizer.json \
      --out data --general-tokens 600000000 --chat-convs 200000

Downloads happen only when no local files are given. Nothing is uploaded anywhere.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tokenizer import load_tokenizer, special_tokens  # noqa: E402

DEFAULT_SYSTEM = "You are Drok, a small language model that lives on Dogecoin."
SHARD_TOKENS = 50_000_000


class Encoder:
    """Drok's tokenizer, or the Hugging Face one after checking that the two agree."""

    def __init__(self, drok_tok_path: str, tokenizer_json: str | None):
        self.tok = load_tokenizer(pathlib.Path(drok_tok_path).read_bytes())
        self.fast = None
        if tokenizer_json:
            try:
                from tokenizers import Tokenizer as HFT  # type: ignore
                self.fast = HFT.from_file(tokenizer_json)
            except ImportError:
                print("tokenizers is not installed; using Drok's own encoder (slow)")

    def check(self, texts: list[str]):
        if not self.fast:
            return
        bad = [t for t in texts if self.fast.encode(t, add_special_tokens=False).ids != self.tok.encode(t)]
        if bad:
            sys.exit(f"Hugging Face and Drok tokenizers disagree on {len(bad)} of {len(texts)} samples, "
                     f"for example {bad[0][:80]!r}; not writing data")
        print(f"tokenizers agree on {len(texts)} samples; using the fast one")

    def encode_many(self, texts: list[str]) -> list[list[int]]:
        if self.fast:
            return [e.ids for e in self.fast.encode_batch(texts, add_special_tokens=False)]
        return [self.tok.encode(t) for t in texts]


def iter_general(files: list[str]):
    if files:
        for f in files:
            yield pathlib.Path(f).read_text(encoding="utf-8")
        return
    from datasets import load_dataset  # type: ignore
    for row in load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True):
        yield row["text"]


def iter_chat(files: list[str]):
    if files:
        for f in files:
            for line in open(f, encoding="utf-8"):
                if line.strip():
                    yield json.loads(line)["messages"]
        return
    from datasets import load_dataset  # type: ignore
    for row in load_dataset("HuggingFaceTB/smol-smoltalk", split="train", streaming=True):
        yield row["messages"]


def write_general(enc: Encoder, texts, n_tokens: int, out: pathlib.Path, batch: int = 1000):
    sep = special_tokens(enc.tok).get("<|endoftext|>", enc.tok.eos)
    buf, shard, t0, checked = [], 0, time.time(), False
    pending: list[str] = []

    def flush_shard(final=False):
        nonlocal buf, shard
        while len(buf) >= SHARD_TOKENS or (final and buf):
            part, buf = buf[:SHARD_TOKENS], buf[SHARD_TOKENS:]
            np.save(out / f"general-{shard:03d}.npy", np.array(part, dtype=np.uint16))
            shard += 1

    for text in texts:
        pending.append(text)
        if len(pending) < batch:
            continue
        if not checked:
            enc.check(pending[:300])
            checked = True
        for ids in enc.encode_many(pending):
            buf.extend(ids + [sep])
        pending = []
        flush_shard()
        done = shard * SHARD_TOKENS + len(buf)
        print(f"  general {done / 1e6:.0f}M tokens ({time.time() - t0:.0f}s)", flush=True)
        if done >= n_tokens:
            break
    if pending:
        if not checked:
            enc.check(pending[:300])
        for ids in enc.encode_many(pending):
            buf.extend(ids + [sep])
    done = shard * SHARD_TOKENS + len(buf)
    if done > n_tokens:
        buf = buf[:len(buf) - (done - n_tokens)]
    flush_shard(final=True)
    return min(done, n_tokens)


def write_chat(enc: Encoder, convs, n_convs: int, system: str, out: pathlib.Path):
    sp = special_tokens(enc.tok)
    start, end = sp["<|im_start|>"], sp["<|im_end|>"]
    ids_all, mask_all, offsets, n, checked = [], [], [0], 0, False
    nl = None
    for msgs in convs:
        msgs = [m for m in msgs if m.get("role") in ("system", "user", "assistant") and isinstance(m.get("content"), str)]
        if not any(m["role"] == "assistant" for m in msgs):
            continue
        if system and msgs[0]["role"] != "system":
            msgs = [{"role": "system", "content": system}] + msgs
        segs = []
        for m in msgs:
            segs += [m["role"] + "\n", m["content"]]
        if not checked:
            enc.check([s for s in segs if s][:50])
            checked = True
            nl = enc.encode_many(["\n"])[0]
        encs = enc.encode_many(segs)
        for i, m in enumerate(msgs):
            head = [start] + encs[2 * i]
            body = encs[2 * i + 1] + [end]
            learn = 1 if m["role"] == "assistant" else 0
            ids_all += head + body + nl
            mask_all += [0] * len(head) + [learn] * len(body) + [0] * len(nl)
        offsets.append(len(ids_all))
        n += 1
        if n % 10000 == 0:
            print(f"  chat {n:,} conversations", flush=True)
        if n >= n_convs:
            break
    np.savez(out / "chat.npz", ids=np.array(ids_all, dtype=np.uint16), mask=np.array(mask_all, dtype=np.uint8),
             offsets=np.array(offsets, dtype=np.int64), system=np.array(system))
    return n, len(ids_all)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True, help="Drok tokenizer converted from the open model (convert_hf.py)")
    ap.add_argument("--tokenizer-json", help="the open model's tokenizer.json, for fast encoding")
    ap.add_argument("--out", required=True)
    ap.add_argument("--general-tokens", type=int, default=600_000_000)
    ap.add_argument("--general-files", nargs="*", default=[], help="local .txt files instead of FineWeb-Edu (globs ok)")
    ap.add_argument("--chat-convs", type=int, default=200_000)
    ap.add_argument("--chat-files", nargs="*", default=[], help="local JSON-lines files instead of smol-smoltalk (globs ok)")
    ap.add_argument("--system", default=DEFAULT_SYSTEM)
    a = ap.parse_args()
    enc = Encoder(a.tokenizer, a.tokenizer_json)
    if enc.tok.vocab_size > 65536:
        sys.exit("vocabulary too large for uint16 token files")
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    expand = lambda pats: sorted({f for p in pats for f in glob.glob(p)})  # noqa: E731
    if a.general_tokens:
        n = write_general(enc, iter_general(expand(a.general_files)), a.general_tokens, out)
        print(f"general: {n:,} tokens")
    if a.chat_convs:
        n, t = write_chat(enc, iter_chat(expand(a.chat_files)), a.chat_convs, a.system, out)
        print(f"chat: {n:,} conversations, {t:,} tokens")


if __name__ == "__main__":
    main()
