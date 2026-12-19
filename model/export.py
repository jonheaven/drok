"""Export a trained checkpoint to .drokw and report size and quantization error.

  python model/export.py --ckpt build/drok.pt --out build/drok.drokw [--bits 4] [--embed-bits 5]
"""
from __future__ import annotations

import argparse
import os
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drokw import read_drokw, write_drokw  # noqa: E402
from model import Drok, DrokConfig  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bits", type=int, default=4, help="bits for transformer matrices")
    ap.add_argument("--embed-bits", type=int, default=5, help="bits for the (tied) embedding")
    ap.add_argument("--check", action="store_true", help="re-read and compare logits with the float model")
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu")
    cfg = DrokConfig(**ck["config"])
    model = Drok(cfg)
    model.load_state_dict(ck["model"])
    model.eval()
    tensors = [(n, t.detach().float().numpy()) for n, t in model.named_tensors()]

    def bits_for(name, w):
        if w.ndim == 1:
            return 0
        return a.embed_bits if name == "embed" else a.bits

    blob, stats = write_drokw(cfg.to_dict(), tensors, bits_for)
    pathlib.Path(a.out).write_bytes(blob)
    n = sum(s[1] for s in stats)
    print(f"wrote {a.out}: {len(blob):,} bytes for {n:,} params = {8 * len(blob) / n:.3f} bits/param")
    for name, cnt, bpw in stats:
        if name in ("embed", "layers.0.wq", "layers.0.w1", "layers.0.w2"):
            print(f"  {name:16s} {cnt:>10,}  {bpw:.3f} bits/weight")

    if a.check:
        _, deq = read_drokw(blob)
        q = Drok(cfg)
        sd = q.state_dict()
        mapping = dict(model.named_tensors())
        name_of = {id(p): n for n, p in mapping.items()}
        with torch.no_grad():
            for (n, p_orig), (n2, p_new) in zip(model.named_tensors(), q.named_tensors()):
                assert n == n2
                p_new.copy_(torch.from_numpy(deq[n]))
        del sd, name_of
        x = torch.randint(0, cfg.vocab_size, (2, min(64, cfg.ctx_len)))
        with torch.no_grad():
            lf = model(x)
            lq = q(x)
        rel = ((lf - lq).norm() / lf.norm()).item()
        agree = (lf.argmax(-1) == lq.argmax(-1)).float().mean().item()
        print(f"quantized vs float: relative logit error {rel:.4f}, top-1 agreement {agree * 100:.1f}%")


if __name__ == "__main__":
    main()
