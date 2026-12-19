"""Deterministic math for Drok inference (docs/SPEC.md section 7).

Every function here uses only IEEE-754 double +, -, *, / and sqrt, in a fixed order, so
the same code in JavaScript (runtime/drok.js) and C (runtime/c/drok.c, built with
-ffp-contract=off) returns bit-identical results on every machine. That is what makes a
Drok answer reproducible from (manifest, prompt, seed).
"""
from __future__ import annotations

LN2_HI = 6.93147180369123816490e-01
LN2_LO = 1.90821492927058770002e-10
INV_LN2 = 1.44269504088896338700e+00
PIO2_HI = 1.57079632673412561417e+00
PIO2_LO = 6.07710050650619224932e-11
INV_PIO2 = 6.36619772367581382433e-01
LN_ROPE_BASE_10000 = 9.21034037197618236e+00  # ln(10000)

# 2^k for k in [-1074, 1023], built by exact doubling/halving.
_POW2 = {}
_v = 1.0
for _k in range(0, 1024):
    _POW2[_k] = _v
    _v = _v * 2.0
_v = 1.0
for _k in range(0, -1075, -1):
    _POW2[_k] = _v
    _v = _v * 0.5


def rint(x: float) -> float:
    """Round half away from zero, using only floor-free double ops via int()."""
    return float(int(x + 0.5)) if x >= 0 else -float(int(-x + 0.5))


def det_exp(x: float) -> float:
    if x > 709.0:
        x = 709.0
    if x < -745.0:
        return 0.0
    k = rint(x * INV_LN2)
    r = (x - k * LN2_HI) - k * LN2_LO
    # Taylor to degree 13 on |r| <= 0.35, Horner form
    p = 1.0 / 6227020800.0
    p = p * r + 1.0 / 479001600.0
    p = p * r + 1.0 / 39916800.0
    p = p * r + 1.0 / 3628800.0
    p = p * r + 1.0 / 362880.0
    p = p * r + 1.0 / 40320.0
    p = p * r + 1.0 / 5040.0
    p = p * r + 1.0 / 720.0
    p = p * r + 1.0 / 120.0
    p = p * r + 1.0 / 24.0
    p = p * r + 1.0 / 6.0
    p = p * r + 0.5
    p = p * r + 1.0
    p = p * r + 1.0
    ki = int(k)
    if ki < -1074:
        return 0.0
    if ki < -1000:  # avoid underflow of 2^k before multiplying
        return (p * _POW2[ki + 200]) * _POW2[-200]
    return p * _POW2[ki]


def _sin_poly(r: float) -> float:
    r2 = r * r
    p = -1.0 / 1307674368000.0
    p = p * r2 + 1.0 / 6227020800.0
    p = p * r2 - 1.0 / 39916800.0
    p = p * r2 + 1.0 / 362880.0
    p = p * r2 - 1.0 / 5040.0
    p = p * r2 + 1.0 / 120.0
    p = p * r2 - 1.0 / 6.0
    return r + r * (r2 * p)


def _cos_poly(r: float) -> float:
    r2 = r * r
    p = 1.0 / 20922789888000.0
    p = p * r2 - 1.0 / 87178291200.0
    p = p * r2 + 1.0 / 479001600.0
    p = p * r2 - 1.0 / 3628800.0
    p = p * r2 + 1.0 / 40320.0
    p = p * r2 - 1.0 / 720.0
    p = p * r2 + 1.0 / 24.0
    p = p * r2 - 0.5
    return 1.0 + r2 * p


def det_sincos(x: float) -> tuple[float, float]:
    """sin and cos for 0 <= x < 2^20 (RoPE angles)."""
    k = rint(x * INV_PIO2)
    r = (x - k * PIO2_HI) - k * PIO2_LO
    q = int(k) & 3
    s, c = _sin_poly(r), _cos_poly(r)
    if q == 0:
        return s, c
    if q == 1:
        return c, -s
    if q == 2:
        return -s, -c
    return -c, s


def rope_inv_freq(head_dim: int, ln_base: float = LN_ROPE_BASE_10000) -> list[float]:
    return [det_exp(-(float(2 * j) / float(head_dim)) * ln_base) for j in range(head_dim // 2)]


class XorShift32:
    """PRNG for sampling: xorshift32, uniform = (x >> 8) * 2^-24."""

    def __init__(self, seed: int):
        s = seed & 0xFFFFFFFF
        self.x = s if s else 0x9E3779B9

    def next_u32(self) -> int:
        x = self.x
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        self.x = x
        return x

    def uniform(self) -> float:
        return float(self.next_u32() >> 8) * (1.0 / 16777216.0)
