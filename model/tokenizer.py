"""Drok byte-level BPE tokenizer (training, encoding, decoding, binary format).

Zero dependencies. The pre-tokenizer is a tiny byte-class state machine so that the
Python, JavaScript (runtime/drok.js) and C (runtime/c/drok.c) encoders produce the same
token ids for the same bytes. See docs/SPEC.md section 5.

Ids 0..255 are raw bytes. Ids 256..256+M-1 are merges, in rank order. The id after the
last merge is <|eot|> (end of text), which separates documents during training.
"""
from __future__ import annotations

import re
import struct
from collections import Counter

MAGIC = b"DTOK"
VERSION = 1

# byte classes
L, D, P, S, W = 0, 1, 2, 3, 4
WORD = (L, D, P)


def byte_class(b: int) -> int:
    if b == 0x20:
        return S
    if b in (0x09, 0x0A, 0x0B, 0x0C, 0x0D):
        return W
    if 0x30 <= b <= 0x39:
        return D
    if (0x41 <= b <= 0x5A) or (0x61 <= b <= 0x7A) or b >= 0x80:
        return L
    return P


def pretokenize(data: bytes) -> list[bytes]:
    """Split bytes into chunks. A single leading space attaches to the following run of
    letters, digits or punctuation. Other whitespace forms its own chunk."""
    out = []
    n = len(data)
    i = 0
    while i < n:
        start = i
        c = byte_class(data[i])
        if data[i] == 0x20 and i + 1 < n and byte_class(data[i + 1]) in WORD:
            i += 1
            c = byte_class(data[i])
        if c in WORD:
            while i < n and byte_class(data[i]) == c:
                i += 1
        else:
            while i < n and byte_class(data[i]) in (S, W):
                if data[i] == 0x20 and i > start and i + 1 < n and byte_class(data[i + 1]) in WORD:
                    break
                i += 1
        out.append(data[start:i])
    return out


class Tokenizer:
    def __init__(self, merges: list[tuple[int, int]]):
        self.merges = list(merges)
        self.ranks = {pair: r for r, pair in enumerate(self.merges)}
        self.vocab = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self.eot = len(self.vocab)
        self.bos = self.eos = self.eot
        self.vocab_size = self.eot + 1
        self._cache: dict[bytes, list[int]] = {}

    # ---- encoding -------------------------------------------------------
    def _encode_chunk(self, chunk: bytes) -> list[int]:
        hit = self._cache.get(chunk)
        if hit is not None:
            return hit
        ids = list(chunk)
        while len(ids) >= 2:
            best_rank = None
            best_pair = None
            for j in range(len(ids) - 1):
                r = self.ranks.get((ids[j], ids[j + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = (ids[j], ids[j + 1])
            if best_pair is None:
                break
            new_id = 256 + best_rank
            merged = []
            j = 0
            while j < len(ids):
                if j + 1 < len(ids) and ids[j] == best_pair[0] and ids[j + 1] == best_pair[1]:
                    merged.append(new_id)
                    j += 2
                else:
                    merged.append(ids[j])
                    j += 1
            ids = merged
        if len(self._cache) < 200_000:
            self._cache[chunk] = ids
        return ids

    def encode(self, text: str | bytes) -> list[int]:
        data = text.encode("utf-8") if isinstance(text, str) else text
        out: list[int] = []
        for ch in pretokenize(data):
            out.extend(self._encode_chunk(ch))
        return out

    def decode_bytes(self, ids) -> bytes:
        return b"".join(self.vocab[i] for i in ids if i < self.eot)

    def decode(self, ids) -> str:
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    # ---- binary format ---------------------------------------------------
    def to_bytes(self) -> bytes:
        out = bytearray(MAGIC)
        out += struct.pack("<HI", VERSION, len(self.merges))
        for a, b in self.merges:
            out += struct.pack("<HH", a, b)
        return bytes(out)

    @classmethod
    def from_bytes(cls, blob: bytes) -> "Tokenizer":
        if blob[:4] != MAGIC:
            raise ValueError("not a Drok tokenizer")
        version, n = struct.unpack_from("<HI", blob, 4)
        if version != VERSION:
            raise ValueError(f"unsupported tokenizer version {version}")
        merges = [struct.unpack_from("<HH", blob, 10 + 4 * i) for i in range(n)]
        return cls(merges)


# ---------------------------------------------------------------------------------------
# Version 2: byte-level BPE tokenizers converted from Hugging Face tokenizer.json
# (GPT-2 style, as used by SmolLM2). Same binary family, magic "DTOK", version 2.
#
#   "DTOK" u16 version=2 u8 pretok u32 vocab_size u32 bos u32 eos
#   256 x u32 base_id[byte]
#   u32 n_merges, n x (u32 a, u32 b, u32 result)         rank = index
#   vocab_size x (u8 flags, u16 len, bytes)                flags bit0 = special (not decoded)
#   u32 n_ranges, n x (u32 lo, u32 hi, u8 class)           class 1 letter, 2 number, 3 space
#
# pretok 1 = Hugging Face Sequence[Digits(individual_digits), ByteLevel(use_regex,
# add_prefix_space=false)]: each numeric character is its own piece, then the GPT-2 split
#   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
# runs on each piece, over Unicode code points. The class table travels inside the file, so
# every runtime classifies characters the same way whatever its own Unicode version.
# Special tokens are never matched inside text; callers insert their ids directly.
# ---------------------------------------------------------------------------------------
NONE_ID = 0xFFFFFFFF
C_LETTER, C_NUMBER, C_SPACE = 1, 2, 3
# Unicode White_Space (what Oniguruma's \s matches)
WHITE_SPACE = [(0x09, 0x0D), (0x20, 0x20), (0x85, 0x85), (0xA0, 0xA0), (0x1680, 0x1680), (0x2000, 0x200A),
               (0x2028, 0x2029), (0x202F, 0x202F), (0x205F, 0x205F), (0x3000, 0x3000)]


def unicode_class_ranges() -> list[tuple[int, int, int]]:
    """Letter / number / space ranges from this Python's Unicode database."""
    import unicodedata
    ws = set()
    for lo, hi in WHITE_SPACE:
        ws.update(range(lo, hi + 1))
    ranges: list[list[int]] = []
    for cp in range(0x110000):
        if cp in ws:
            c = C_SPACE
        else:
            cat = unicodedata.category(chr(cp))
            c = C_LETTER if cat[0] == "L" else C_NUMBER if cat[0] == "N" else 0
        if not c:
            continue
        if ranges and ranges[-1][2] == c and ranges[-1][1] == cp - 1:
            ranges[-1][1] = cp
        else:
            ranges.append([cp, cp, c])
    return [tuple(r) for r in ranges]


class CharClasses:
    def __init__(self, ranges):
        import bisect
        self._bisect = bisect.bisect_right
        self.lo = [r[0] for r in ranges]
        self.hi = [r[1] for r in ranges]
        self.cls = [r[2] for r in ranges]

    def of(self, cp: int) -> int:
        i = self._bisect(self.lo, cp) - 1
        return self.cls[i] if i >= 0 and cp <= self.hi[i] else 0


_CONTRACTIONS = ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d")


def gpt2_split(cps: list[int], cc: CharClasses) -> list[tuple[int, int]]:
    """Spans of the GPT-2 pre-tokenizer regex over a list of code points."""
    n = len(cps)
    cls = [cc.of(c) for c in cps]
    out = []
    i = 0
    while i < n:
        # 's 't 're 've 'm 'll 'd
        if cps[i] == 0x27:
            hit = next((len(w) for w in _CONTRACTIONS
                        if cps[i:i + len(w)] == [ord(ch) for ch in w]), 0)
            if hit:
                out.append((i, i + hit))
                i += hit
                continue
        # ' ?\p{L}+', ' ?\p{N}+', ' ?[^\s\p{L}\p{N}]+'
        j = i + 1 if (cps[i] == 0x20 and i + 1 < n and cls[i + 1] != C_SPACE) else i
        c = cls[j]
        if c != C_SPACE:
            k = j
            while k < n and cls[k] == c:
                k += 1
            out.append((i, k))
            i = k
            continue
        # '\s+(?!\S)', then '\s+'
        k = i
        while k < n and cls[k] == C_SPACE:
            k += 1
        if k < n and k - i > 1:
            k -= 1
        out.append((i, k))
        i = k
    return out


class HFTokenizer:
    """Byte-level BPE converted from a Hugging Face tokenizer.json (DTOK version 2)."""

    def __init__(self, pretok, vocab_size, bos, eos, base, merges, tokens, ranges):
        self.pretok, self.vocab_size, self.bos, self.eos = pretok, vocab_size, bos, eos
        self.eot = eos
        self.base = list(base)
        self.merges = list(merges)
        self.ranks = {}
        for r, (a, b, res) in enumerate(self.merges):
            self.ranks.setdefault((a, b), (r, res))  # the first (lowest rank) wins
        self.tokens = list(tokens)  # (flags, bytes)
        self.ranges = list(ranges)
        self.cc = CharClasses(self.ranges)
        self._cache: dict[bytes, list[int]] = {}

    def pieces(self, text: str) -> list[bytes]:
        cps = [ord(ch) for ch in text]
        out = []
        start = 0
        segs = []
        for i, cp in enumerate(cps):  # Digits(individual_digits=True)
            if self.cc.of(cp) == C_NUMBER:
                if i > start:
                    segs.append(cps[start:i])
                segs.append([cp])
                start = i + 1
        if start < len(cps):
            segs.append(cps[start:])
        for seg in segs:
            for a, b in gpt2_split(seg, self.cc):
                out.append("".join(map(chr, seg[a:b])).encode("utf-8"))
        return out

    def _encode_chunk(self, chunk: bytes) -> list[int]:
        hit = self._cache.get(chunk)
        if hit is not None:
            return hit
        ids = [self.base[b] for b in chunk]
        while len(ids) >= 2:
            best = None
            for j in range(len(ids) - 1):
                r = self.ranks.get((ids[j], ids[j + 1]))
                if r is not None and (best is None or r[0] < best[0]):
                    best = (r[0], r[1], ids[j], ids[j + 1])
            if best is None:
                break
            _, res, a, b = best
            merged = []
            j = 0
            while j < len(ids):
                if j + 1 < len(ids) and ids[j] == a and ids[j + 1] == b:
                    merged.append(res)
                    j += 2
                else:
                    merged.append(ids[j])
                    j += 1
            ids = merged
        if len(self._cache) < 200_000:
            self._cache[chunk] = ids
        return ids

    def encode(self, text: str | bytes) -> list[int]:
        if isinstance(text, bytes):
            text = text.decode("utf-8", errors="replace")
        out: list[int] = []
        for p in self.pieces(text):
            out.extend(self._encode_chunk(p))
        return out

    def decode_bytes(self, ids) -> bytes:
        return b"".join(self.tokens[i][1] for i in ids if not self.tokens[i][0] & 1)

    def decode(self, ids) -> str:
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    def to_bytes(self) -> bytes:
        out = bytearray(MAGIC)
        out += struct.pack("<HBIII", 2, self.pretok, self.vocab_size, self.bos, self.eos)
        out += struct.pack("<256I", *self.base)
        out += struct.pack("<I", len(self.merges))
        for m in self.merges:
            out += struct.pack("<III", *m)
        for flags, bs in self.tokens:
            out += struct.pack("<BH", flags, len(bs)) + bs
        out += struct.pack("<I", len(self.ranges))
        for lo, hi, c in self.ranges:
            out += struct.pack("<IIB", lo, hi, c)
        return bytes(out)

    @classmethod
    def from_bytes(cls, blob: bytes) -> "HFTokenizer":
        version, pretok, vs, bos, eos = struct.unpack_from("<HBIII", blob, 4)
        if version != 2 or pretok != 1:
            raise ValueError("unsupported tokenizer")
        p = 4 + 15
        base = struct.unpack_from("<256I", blob, p)
        p += 1024
        (nm,) = struct.unpack_from("<I", blob, p)
        p += 4
        merges = [struct.unpack_from("<III", blob, p + 12 * i) for i in range(nm)]
        p += 12 * nm
        tokens = []
        for _ in range(vs):
            flags, ln = struct.unpack_from("<BH", blob, p)
            p += 3
            tokens.append((flags, bytes(blob[p:p + ln])))
            p += ln
        (nr,) = struct.unpack_from("<I", blob, p)
        p += 4
        ranges = [struct.unpack_from("<IIB", blob, p + 9 * i) for i in range(nr)]
        p += 9 * nr
        if p != len(blob):
            raise ValueError("trailing bytes in tokenizer")
        return cls(pretok, vs, bos, eos, base, merges, tokens, ranges)


def special_tokens(tok) -> dict[str, int]:
    """Names of special tokens: the flagged entries of a v2 tokenizer, or <|eot|> for v1."""
    if hasattr(tok, "tokens"):
        return {bs.decode("utf-8"): i for i, (flags, bs) in enumerate(tok.tokens) if flags & 1 and bs}
    return {"<|eot|>": tok.eot}


def encode_template(tok, template: str) -> dict:
    """Turn a chat template such as
        "<|im_start|>system\nYou are Drok.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    into the id lists the manifest stores (SPEC 7.5). Special-token names become their ids; the
    text between them is encoded normally. The text must contain {prompt} exactly once."""
    if template.count("{prompt}") != 1:
        raise ValueError("chat template must contain {prompt} exactly once")
    specials = special_tokens(tok)
    pat = re.compile("|".join(re.escape(k) for k in sorted(specials, key=len, reverse=True))) if specials else None

    def enc(text: str) -> list[int]:
        out, pos = [], 0
        for m in (pat.finditer(text) if pat else []):
            out += tok.encode(text[pos:m.start()]) + [specials[m.group()]]
            pos = m.end()
        return out + tok.encode(text[pos:])

    before, after = template.split("{prompt}")
    return {"template": template, "pre": enc(before), "post": enc(after)}


def load_tokenizer(blob: bytes):
    """Read either tokenizer version."""
    if blob[:4] != MAGIC:
        raise ValueError("not a Drok tokenizer")
    (version,) = struct.unpack_from("<H", blob, 4)
    return HFTokenizer.from_bytes(blob) if version == 2 else Tokenizer.from_bytes(blob)


def train_bpe(texts: list[bytes], vocab_size: int, verbose: bool = False) -> Tokenizer:
    """Classic BPE on pre-tokenized chunk counts. Ties break on the smaller pair, so the
    result is deterministic for the same input."""
    n_merges = vocab_size - 257
    if n_merges < 0:
        raise ValueError("vocab_size must be at least 257")
    counts: Counter = Counter()
    for t in texts:
        counts.update(pretokenize(t))
    words = [(list(w), c) for w, c in counts.items()]
    merges: list[tuple[int, int]] = []
    pair_counts: Counter = Counter()
    for ids, c in words:
        for j in range(len(ids) - 1):
            pair_counts[(ids[j], ids[j + 1])] += c
    for m in range(n_merges):
        if not pair_counts:
            break
        best = max(pair_counts.items(), key=lambda kv: (kv[1], (-kv[0][0], -kv[0][1])))
        pair, cnt = best
        if cnt < 2:
            break
        new_id = 256 + m
        merges.append(pair)
        for wi, (ids, c) in enumerate(words):
            if len(ids) < 2:
                continue
            j = 0
            changed = False
            out = []
            while j < len(ids):
                if j + 1 < len(ids) and ids[j] == pair[0] and ids[j + 1] == pair[1]:
                    out.append(new_id)
                    j += 2
                    changed = True
                else:
                    out.append(ids[j])
                    j += 1
            if changed:
                for k in range(len(ids) - 1):
                    pair_counts[(ids[k], ids[k + 1])] -= c
                for k in range(len(out) - 1):
                    pair_counts[(out[k], out[k + 1])] += c
                words[wi] = (out, c)
        pair_counts = Counter({p: v for p, v in pair_counts.items() if v > 0})
        if verbose and (m + 1) % 500 == 0:
            print(f"  merge {m + 1}/{n_merges}")
    return Tokenizer(merges)


if __name__ == "__main__":
    import argparse
    import pathlib

    ap = argparse.ArgumentParser(description="Train a Drok BPE tokenizer")
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--out", required=True)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    texts = [pathlib.Path(f).read_bytes() for f in a.files]
    tok = train_bpe(texts, a.vocab_size, verbose=True)
    pathlib.Path(a.out).write_bytes(tok.to_bytes())
    print(f"wrote {a.out}: {len(tok.merges)} merges, vocab {tok.vocab_size}")
