"""Drok model definition (PyTorch, training side).

Decoder-only transformer: RMSNorm (pre-norm), rotary position embedding (on interleaved
pairs, or on halves for models converted from Hugging Face), multi-head or grouped-query
causal attention, SwiGLU feed-forward, tied input/output embedding, no biases. The inference runtimes (runtime/drok.js, runtime/c/drok.c, model/reference.py)
implement exactly this graph. See docs/SPEC.md section 6.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DrokConfig:
    vocab_size: int = 8192
    d_model: int = 448
    n_layers: int = 10
    n_heads: int = 7
    ffn_hidden: int = 1216
    ctx_len: int = 1024
    rope_base: float = 10000.0
    norm_eps: float = 1e-5
    n_kv_heads: int = 0          # 0 = same as n_heads; fewer = grouped-query attention
    head_dim: int = 0            # 0 = d_model // n_heads
    rope_style: str = "interleaved"  # or "half" (Hugging Face Llama layout)
    rope_ln_base: float = 0.0    # 0 = derived from rope_base
    source: str = ""             # where the starting weights came from, if not trained here

    def __post_init__(self):
        self.n_kv_heads = self.n_kv_heads or self.n_heads
        self.head_dim = self.head_dim or self.d_model // self.n_heads
        if not self.rope_ln_base and self.rope_base != 10000.0:
            # Written into the weights so no runtime computes a logarithm (SPEC 7.4).
            self.rope_ln_base = math.log(self.rope_base)

    def to_dict(self) -> dict:
        d = asdict(self)
        if not d["source"]:
            del d["source"]
        if not d["rope_ln_base"]:
            del d["rope_ln_base"]
        return d

    def n_params(self) -> int:
        d, f, v, n = self.d_model, self.ffn_hidden, self.vocab_size, self.n_layers
        q, kv = self.n_heads * self.head_dim, self.n_kv_heads * self.head_dim
        per_layer = 2 * d * q + 2 * d * kv + 3 * d * f + 2 * d
        return v * d + n * per_layer + d


# Size presets. "fixture" is for tests on a laptop CPU. The others are production options
# (see docs/PLAN.md, "Model size options").
PRESETS = {
    "fixture": DrokConfig(vocab_size=512, d_model=96, n_layers=3, n_heads=4, ffn_hidden=256, ctx_len=256),
    "drok-s": DrokConfig(vocab_size=4096, d_model=384, n_layers=8, n_heads=6, ffn_hidden=1024, ctx_len=512),
    "drok-m": DrokConfig(vocab_size=8192, d_model=512, n_layers=10, n_heads=8, ffn_hidden=1408, ctx_len=1024),
    "drok-l": DrokConfig(vocab_size=8192, d_model=640, n_layers=12, n_heads=10, ffn_hidden=1728, ctx_len=1024),
    # The phone model: SmolLM2's tokenizer and layout (so it shares the tokenizer file, the chat
    # template, and can learn from the big model's outputs), small enough for a phone browser.
    "drok-phone": DrokConfig(vocab_size=49152, d_model=256, n_layers=8, n_heads=4, n_kv_heads=2, head_dim=64,
                             ffn_hidden=704, ctx_len=2048, rope_base=100000.0, rope_style="half"),
    # Test-sized model in the phone layout, for the fixture tokenizers.
    "phone-fixture": DrokConfig(vocab_size=512, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16,
                                ffn_hidden=128, ctx_len=256, rope_base=100000.0, rope_style="half"),
}


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def rope_tables(cfg: DrokConfig, T: int, device):
    hd = cfg.head_dim
    i = torch.arange(0, hd, 2, device=device, dtype=torch.float64)
    inv = torch.exp(-(i / hd) * (cfg.rope_ln_base or math.log(cfg.rope_base)))
    pos = torch.arange(T, device=device, dtype=torch.float64)
    ang = pos[:, None] * inv[None, :]
    return torch.cos(ang), torch.sin(ang)  # float64; cast to the activations' type where used


def apply_rope(x, cos, sin, style="interleaved"):
    # x: (B, H, T, hd); rotate pairs (x[2i], x[2i+1]), or (x[i], x[i + hd/2]) for "half"
    if style == "half":
        h = x.shape[-1] // 2
        x0, x1 = x[..., :h], x[..., h:]
        return torch.cat((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1)
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    r0 = x0 * cos - x1 * sin
    r1 = x0 * sin + x1 * cos
    return torch.stack((r0, r1), dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self, cfg: DrokConfig):
        super().__init__()
        d, f = cfg.d_model, cfg.ffn_hidden
        q, kv = cfg.n_heads * cfg.head_dim, cfg.n_kv_heads * cfg.head_dim
        self.cfg = cfg
        self.attn_norm = RMSNorm(d, cfg.norm_eps)
        self.wq = nn.Linear(d, q, bias=False)
        self.wk = nn.Linear(d, kv, bias=False)
        self.wv = nn.Linear(d, kv, bias=False)
        self.wo = nn.Linear(q, d, bias=False)
        self.ffn_norm = RMSNorm(d, cfg.norm_eps)
        self.w1 = nn.Linear(d, f, bias=False)  # gate
        self.w3 = nn.Linear(d, f, bias=False)  # up
        self.w2 = nn.Linear(f, d, bias=False)  # down

    def forward(self, x, cos, sin):
        B, T, d = x.shape
        H, KV, hd, st = self.cfg.n_heads, self.cfg.n_kv_heads, self.cfg.head_dim, self.cfg.rope_style
        h = self.attn_norm(x)
        q = self.wq(h).view(B, T, H, hd).transpose(1, 2)
        k = self.wk(h).view(B, T, KV, hd).transpose(1, 2)
        v = self.wv(h).view(B, T, KV, hd).transpose(1, 2)
        ct = torch.float64 if q.dtype == torch.float64 else torch.float32
        cos, sin = cos.to(ct), sin.to(ct)
        q, k = apply_rope(q, cos, sin, st), apply_rope(k, cos, sin, st)
        if KV != H:
            k, v = k.repeat_interleave(H // KV, dim=1), v.repeat_interleave(H // KV, dim=1)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.wo(a.transpose(1, 2).reshape(B, T, H * hd))
        h = self.ffn_norm(x)
        return x + self.w2(F.silu(self.w1(h)) * self.w3(h))


class Drok(nn.Module):
    def __init__(self, cfg: DrokConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.apply(self._init)
        for b in self.blocks:  # scaled residual init
            nn.init.normal_(b.wo.weight, std=0.02 / math.sqrt(2 * cfg.n_layers))
            nn.init.normal_(b.w2.weight, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        cos, sin = rope_tables(self.cfg, T, idx.device)
        x = self.embed(idx)
        for b in self.blocks:
            x = b(x, cos, sin)
        x = self.norm(x)
        logits = x @ self.embed.weight.t()
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1)
        return logits, loss

    @classmethod
    def from_hf(cls, model_dir: str, ctx: int | None = None) -> "Drok":
        """Start from an open Hugging Face Llama-family checkpoint (see convert_hf.py)."""
        from convert_hf import convert_weights
        c, tensors = convert_weights(__import__("pathlib").Path(model_dir), ctx, None)
        c["source"] = c.get("source") or __import__("pathlib").Path(model_dir).name  # the folder's name, never a full path
        m = cls(DrokConfig(**c))
        own = dict(m.named_tensors())
        with torch.no_grad():
            for name, arr in tensors:
                if name not in own:
                    raise SystemExit(f"{name}: an untied output head is not supported for fine-tuning")
                own[name].copy_(torch.from_numpy(arr))
        return m

    def named_tensors(self):
        """Tensors in the canonical export order (docs/SPEC.md 6.3)."""
        yield "embed", self.embed.weight
        for i, b in enumerate(self.blocks):
            for name in ("attn_norm", "wq", "wk", "wv", "wo", "ffn_norm", "w1", "w3", "w2"):
                mod = getattr(b, name)
                yield f"layers.{i}.{name}", mod.weight
        yield "norm", self.norm.weight
