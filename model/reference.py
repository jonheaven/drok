"""Normative pure-Python Drok inference (slow, exact).

This file is the reference the JS and C runtimes must match bit for bit. It reads the
tokenizer (.bin) and weights (.drokw), runs the forward pass with the fixed operation
order from docs/SPEC.md section 7, and samples with the XorShift32 PRNG.

  python model/reference.py --tok build/tok.bin --weights build/drok.drokw \
      --prompt "Drok is" --seed 42 --temp 0.8 --top-k 40 --max 40
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detmath import LN_ROPE_BASE_10000, XorShift32, det_exp, det_sincos, rope_inv_freq  # noqa: E402
from drokw import read_drokw  # noqa: E402
from tokenizer import Tokenizer, load_tokenizer  # noqa: E402


def matvec(W, x):
    """W: list of rows (lists of float). y[o] = sum_i W[o][i]*x[i], i ascending, acc from 0.0."""
    out = []
    for row in W:
        acc = 0.0
        for wi, xi in zip(row, x):
            acc += wi * xi
        out.append(acc)
    return out


def rmsnorm(x, w, eps):
    ss = 0.0
    for v in x:
        ss += v * v
    r = 1.0 / math.sqrt(ss / float(len(x)) + eps)
    return [(xi * r) * wi for xi, wi in zip(x, w)]


class Model:
    def __init__(self, weights_blob: bytes):
        cfg, t = read_drokw(weights_blob)
        self.cfg = cfg
        conv = lambda a: [[float(v) for v in row] for row in a.tolist()]  # noqa: E731
        self.embed = conv(t["embed"])
        self.layers = []
        for i in range(cfg["n_layers"]):
            p = f"layers.{i}."
            self.layers.append({
                "attn_norm": [float(v) for v in t[p + "attn_norm"].tolist()],
                "wq": conv(t[p + "wq"]), "wk": conv(t[p + "wk"]), "wv": conv(t[p + "wv"]), "wo": conv(t[p + "wo"]),
                "ffn_norm": [float(v) for v in t[p + "ffn_norm"].tolist()],
                "w1": conv(t[p + "w1"]), "w3": conv(t[p + "w3"]), "w2": conv(t[p + "w2"]),
            })
        self.norm = [float(v) for v in t["norm"].tolist()]
        self.head = conv(t["lm_head"]) if "lm_head" in t else self.embed  # tied unless lm_head is present
        self.H = cfg["n_heads"]
        self.KV = cfg.get("n_kv_heads", self.H)  # grouped-query attention when KV < H
        self.hd = cfg.get("head_dim", cfg["d_model"] // self.H)
        self.half = cfg.get("rope_style", "interleaved") == "half"
        self.eps = float(cfg["norm_eps"])
        if "rope_ln_base" in cfg:
            ln_base = float(cfg["rope_ln_base"])
        else:
            ln_base = LN_ROPE_BASE_10000 if cfg["rope_base"] == 10000.0 else math.log(cfg["rope_base"])
        self.inv = rope_inv_freq(self.hd, ln_base)
        self.reset()

    def reset(self):
        self.kc = [[] for _ in self.layers]
        self.vc = [[] for _ in self.layers]
        self.pos = 0

    def _rope(self, v, pos):
        """Rotate pairs: (2j, 2j+1) for rope_style "interleaved", (j, j+hd/2) for "half"."""
        out = list(v)
        half = self.hd // 2
        for h in range(len(v) // self.hd):
            base = h * self.hd
            for j in range(half):
                s, c = det_sincos(float(pos) * self.inv[j])
                i0, i1 = (base + j, base + j + half) if self.half else (base + 2 * j, base + 2 * j + 1)
                a, b = out[i0], out[i1]
                out[i0] = a * c - b * s
                out[i1] = a * s + b * c
        return out

    def step(self, token: int):
        """Feed one token, return logits for the next."""
        x = list(self.embed[token])
        pos = self.pos
        scale = 1.0 / math.sqrt(float(self.hd))
        for li, L in enumerate(self.layers):
            h = rmsnorm(x, L["attn_norm"], self.eps)
            q = self._rope(matvec(L["wq"], h), pos)
            k = self._rope(matvec(L["wk"], h), pos)
            v = matvec(L["wv"], h)
            self.kc[li].append(k)
            self.vc[li].append(v)
            att = [0.0] * len(q)
            for hh in range(self.H):
                b = hh * self.hd
                kb = (hh // (self.H // self.KV)) * self.hd  # the key/value head this query head reads
                scores = []
                for s in range(pos + 1):
                    ks = self.kc[li][s]
                    acc = 0.0
                    for e in range(self.hd):
                        acc += q[b + e] * ks[kb + e]
                    scores.append(acc * scale)
                m = scores[0]
                for sc in scores:
                    if sc > m:
                        m = sc
                ex = [det_exp(sc - m) for sc in scores]
                z = 0.0
                for e_ in ex:
                    z += e_
                for e in range(self.hd):
                    acc = 0.0
                    for s in range(pos + 1):
                        acc += (ex[s] / z) * self.vc[li][s][kb + e]
                    att[b + e] = acc
            o = matvec(L["wo"], att)
            x = [xi + oi for xi, oi in zip(x, o)]
            h = rmsnorm(x, L["ffn_norm"], self.eps)
            g = matvec(L["w1"], h)
            u = matvec(L["w3"], h)
            a = [(gi / (1.0 + det_exp(-gi))) * ui for gi, ui in zip(g, u)]
            d = matvec(L["w2"], a)
            x = [xi + di for xi, di in zip(x, d)]
        h = rmsnorm(x, self.norm, self.eps)
        self.pos += 1
        return matvec(self.head, h)


def sample(logits, temp: float, top_k: int, rng: XorShift32) -> int:
    n = len(logits)
    if temp <= 0.0:
        best = 0
        for i in range(1, n):
            if logits[i] > logits[best]:
                best = i
        return best
    z = [l / temp for l in logits]
    order = sorted(range(n), key=lambda i: (-z[i], i))
    if 0 < top_k < n:
        order = order[:top_k]
    m = z[order[0]]
    ex = [det_exp(z[i] - m) for i in order]
    tot = 0.0
    for e in ex:
        tot += e
    target = rng.uniform() * tot
    cum = 0.0
    for i, e in zip(order, ex):
        cum += e
        if cum > target:
            return i
    return order[-1]


def logits_hash(logits) -> str:
    import struct
    return hashlib.sha256(b"".join(struct.pack("<d", v) for v in logits)).hexdigest()


def generate(model: Model, tok: Tokenizer, prompt: str, seed: int, temp: float, top_k: int, max_new: int,
             chat: dict | None = None):
    """chat, if given, is a model's {"pre": [ids], "post": [ids]} from the manifest (SPEC 7.5)."""
    model.reset()
    rng = XorShift32(seed)
    ids = (list(chat["pre"]) if chat else [tok.bos]) + tok.encode(prompt) + (list(chat["post"]) if chat else [])
    logits = None
    for t in ids:
        logits = model.step(t)
    first_hash = logits_hash(logits)
    out = []
    for _ in range(max_new):
        if model.pos >= model.cfg["ctx_len"]:
            break
        nxt = sample(logits, temp, top_k, rng)
        if nxt == tok.eos:
            break
        out.append(nxt)
        logits = model.step(nxt)
    return out, first_hash


def transcript_id(manifest_id: str, prompt: str, seed: int, temp: float, top_k: int, out_ids, model_key: str = "") -> str:
    """Hash that names one Drok answer (docs/SPEC.md 7.6)."""
    rec = {"k": top_k, "m": manifest_id, "o": list(out_ids), "p": prompt, "s": seed, "t": int(round(temp * 1000)),
           "w": model_key}
    blob = json.dumps(rec, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--max", type=int, default=40)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--chat", help="chat template with {prompt}, e.g. '<|im_start|>user\\n{prompt}<|im_end|>\\n<|im_start|>assistant\\n'")
    a = ap.parse_args()
    tok = load_tokenizer(pathlib.Path(a.tok).read_bytes())
    m = Model(pathlib.Path(a.weights).read_bytes())
    chat = None
    if a.chat:
        from tokenizer import encode_template
        chat = encode_template(tok, a.chat.encode().decode("unicode_escape"))
    out, h0 = generate(m, tok, a.prompt, a.seed, a.temp, a.top_k, a.max, chat)
    if a.json:
        print(json.dumps({"ids": out, "text": tok.decode(out), "first_logits_sha256": h0}))
    else:
        print(a.prompt + tok.decode(out))
        print("ids:", out)
        print("first logits sha256:", h0)
