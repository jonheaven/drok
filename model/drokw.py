"""The .drokw weight format: grouped integer quantization + canonical Huffman coding.

Writer (from a PyTorch checkpoint or numpy arrays) and reader (back to float32 arrays).
Byte layout is normative and documented in docs/SPEC.md section 6.2. The JavaScript and C
runtimes contain their own readers for the same layout.
"""
from __future__ import annotations

import heapq
import json
import struct

import numpy as np

MAGIC = b"DRKW"
VERSION = 1
KIND_F32 = 0
KIND_QUANT = 1
MAX_CODE_LEN = 24


# ---------------------------------------------------------------- Huffman
def huffman_lengths(freqs: list[int], limit: int = MAX_CODE_LEN) -> list[int]:
    syms = [i for i, f in enumerate(freqs) if f > 0]
    lengths = [0] * len(freqs)
    if not syms:
        return lengths
    if len(syms) == 1:
        lengths[syms[0]] = 1
        return lengths
    heap = [(freqs[s], s, [s]) for s in syms]  # (weight, tiebreak, members)
    heapq.heapify(heap)
    while len(heap) > 1:
        w1, t1, m1 = heapq.heappop(heap)
        w2, t2, m2 = heapq.heappop(heap)
        for s in m1 + m2:
            lengths[s] += 1
        heapq.heappush(heap, (w1 + w2, min(t1, t2), m1 + m2))
    if max(lengths) > limit:
        # Rare: clamp and repair the Kraft sum by lengthening the shortest codes.
        lengths = [min(l, limit) if l else 0 for l in lengths]
        while sum(2.0 ** -l for l in lengths if l) > 1.0:
            i = min((i for i, l in enumerate(lengths) if 0 < l < limit), key=lambda i: (lengths[i], -freqs[i]))
            lengths[i] += 1
    return lengths


def canonical_codes(lengths: list[int]) -> dict[int, tuple[int, int]]:
    """symbol -> (code, length). Symbols are ordered by (length, symbol)."""
    order = sorted((l, s) for s, l in enumerate(lengths) if l > 0)
    codes = {}
    code = 0
    prev = order[0][0] if order else 0
    for l, s in order:
        code <<= (l - prev)
        codes[s] = (code, l)
        code += 1
        prev = l
    return codes


class BitWriter:
    def __init__(self):
        self.buf = bytearray()
        self.acc = 0
        self.n = 0
        self.total = 0

    def write(self, code: int, length: int):
        self.acc = (self.acc << length) | code
        self.n += length
        self.total += length
        while self.n >= 8:
            self.n -= 8
            self.buf.append((self.acc >> self.n) & 0xFF)
        self.acc &= (1 << self.n) - 1

    def finish(self) -> bytes:
        if self.n:
            self.buf.append((self.acc << (8 - self.n)) & 0xFF)
            self.n = 0
        return bytes(self.buf)


def huffman_decode(stream: bytes, n_bits: int, lengths: list[int], count: int) -> np.ndarray:
    maxlen = max(lengths)
    cnt = [0] * (maxlen + 1)
    for l in lengths:
        if l:
            cnt[l] += 1
    sorted_syms = [s for l, s in sorted((l, s) for s, l in enumerate(lengths) if l > 0)]
    first = [0] * (maxlen + 2)
    index = [0] * (maxlen + 2)
    code = 0
    idx = 0
    for l in range(1, maxlen + 1):
        first[l] = code
        index[l] = idx
        code = (code + cnt[l]) << 1
        idx += cnt[l]
    # vectorised enough for tests: plain loop over bits
    bits = np.unpackbits(np.frombuffer(stream, dtype=np.uint8))[:n_bits]
    out = np.empty(count, dtype=np.int32)
    pos = 0
    for k in range(count):
        code = 0
        for l in range(1, maxlen + 1):
            code = (code << 1) | int(bits[pos])
            pos += 1
            off = code - first[l]
            if off < cnt[l]:
                out[k] = sorted_syms[index[l] + off]
                break
        else:
            raise ValueError("bad Huffman stream")
    return out


# ---------------------------------------------------------------- quantization
def pick_group(cols: int) -> int:
    for g in (64, 32, 16, 8):
        if cols % g == 0:
            return g
    return cols


def quantize_groups(w: np.ndarray, bits: int, group: int):
    """Return (q int, scales f16). value = q * float(scale_f16). q in [-2^(b-1), 2^(b-1)-1].
    The scale per group is chosen from a small grid to minimise squared error."""
    qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    g = w.reshape(-1, group).astype(np.float64)
    amax = np.abs(g).max(axis=1)
    amax[amax == 0] = 1e-8
    best_err = np.full(len(g), np.inf)
    best_scale = np.zeros(len(g), dtype=np.float16)
    best_q = np.zeros_like(g, dtype=np.int32)
    for f in np.linspace(0.55, 1.0, 19):
        s16 = (amax * f / qmax).astype(np.float16)
        s16[s16 == 0] = np.float16(6e-8)
        s = s16.astype(np.float64)
        q = np.clip(np.rint(g / s[:, None]), qmin, qmax).astype(np.int32)
        err = ((q * s[:, None] - g) ** 2).sum(axis=1)
        m = err < best_err
        best_err[m], best_scale[m], best_q[m] = err[m], s16[m], q[m]
    return best_q.reshape(-1), best_scale


def write_drokw(config: dict, tensors: list[tuple[str, np.ndarray]], bits_for) -> bytes:
    out = bytearray(MAGIC)
    cj = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    out += struct.pack("<HI", VERSION, len(cj)) + cj
    out += struct.pack("<I", len(tensors))
    stats = []
    for name, w in tensors:
        w = np.asarray(w, dtype=np.float32)
        nb = name.encode()
        out += struct.pack("<B", len(nb)) + nb
        bits = bits_for(name, w)
        if w.ndim == 1 or bits == 0:
            out += struct.pack("<BB", KIND_F32, w.ndim) + struct.pack(f"<{w.ndim}I", *w.shape)
            out += w.astype("<f4").tobytes()
            stats.append((name, w.size, 32.0))
            continue
        group = pick_group(w.shape[-1])
        q, scales = quantize_groups(w, bits, group)
        nsym = 1 << bits
        sym = q + (1 << (bits - 1))
        freqs = np.bincount(sym, minlength=nsym).tolist()
        lengths = huffman_lengths(freqs)
        codes = canonical_codes(lengths)
        bw = BitWriter()
        table = [codes.get(s, (0, 0)) for s in range(nsym)]
        for s in sym.tolist():
            c, l = table[s]
            bw.write(c, l)
        stream = bw.finish()
        out += struct.pack("<BB", KIND_QUANT, w.ndim) + struct.pack(f"<{w.ndim}I", *w.shape)
        out += struct.pack("<BHI", bits, group, len(scales))
        out += scales.astype("<f2").tobytes()
        out += struct.pack("<H", nsym) + bytes(lengths)
        out += struct.pack("<I", bw.total) + stream
        bpw = (bw.total + 16 * len(scales)) / w.size
        stats.append((name, w.size, bpw))
    return bytes(out), stats


def read_drokw(blob: bytes):
    if blob[:4] != MAGIC:
        raise ValueError("not a .drokw file")
    version, clen = struct.unpack_from("<HI", blob, 4)
    if version != VERSION:
        raise ValueError(f"unsupported .drokw version {version}")
    p = 10
    config = json.loads(blob[p:p + clen])
    p += clen
    (n,) = struct.unpack_from("<I", blob, p)
    p += 4
    tensors = {}
    for _ in range(n):
        (ln,) = struct.unpack_from("<B", blob, p)
        p += 1
        name = blob[p:p + ln].decode()
        p += ln
        kind, ndim = struct.unpack_from("<BB", blob, p)
        p += 2
        shape = struct.unpack_from(f"<{ndim}I", blob, p)
        p += 4 * ndim
        count = int(np.prod(shape))
        if kind == KIND_F32:
            tensors[name] = np.frombuffer(blob, dtype="<f4", count=count, offset=p).reshape(shape).copy()
            p += 4 * count
            continue
        bits, group, ng = struct.unpack_from("<BHI", blob, p)
        p += 7
        scales = np.frombuffer(blob, dtype="<f2", count=ng, offset=p).astype(np.float32)
        p += 2 * ng
        (nsym,) = struct.unpack_from("<H", blob, p)
        p += 2
        lengths = list(blob[p:p + nsym])
        p += nsym
        (nbits,) = struct.unpack_from("<I", blob, p)
        p += 4
        nbytes = (nbits + 7) // 8
        sym = huffman_decode(blob[p:p + nbytes], nbits, lengths, count)
        p += nbytes
        q = sym - (1 << (bits - 1))
        w = (q.reshape(-1, group).astype(np.float32) * scales[:, None]).reshape(shape)
        tensors[name] = w
    if p != len(blob):
        raise ValueError(f"trailing bytes in .drokw ({len(blob) - p})")
    return config, tensors
