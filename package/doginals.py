"""Doginals helpers for Drok packaging.

* Exact ports of the transaction-count and fee estimators that the stack already uses
  (command.dog/api/src/inscribe_jobs/quote.rs, which mirrors wow
  packages/wowweb/src/lib/dogetag/doginal-chain.ts), so Drok's numbers match what the
  command.dog inscribe-jobs worker will quote.
* A MOCK chain builder: real Dogecoin transaction serialisation and real doginals.js
  scriptSig layout, but dummy signatures and dummy P2SH hashes. It is only for tests of
  the "rebuild from raw transactions" install path. Never broadcast these.
* A parser that rebuilds an inscription from raw transactions by walking vin[0] back
  from the reveal, used by tests and mirrored in web/loader.js.
"""
from __future__ import annotations

import hashlib
import math
import struct

MAX_CHUNK_LEN = 240
MAX_PAYLOAD_LEN = 1500
MIN_FEE_KOINU = 1_000_000          # doginals.js / command.dog floor per transaction
INSCRIPTION_DEST_KOINU = 100_000   # carrier output on the reveal (0.001 DOGE)
EST_VBYTES_PER_STAGE = 720         # command.dog P2SH quote heuristic
MEMPOOL_ANCESTOR_LIMIT = 25        # Dogecoin Core default; keep one slot of slack
CHAIN_TX_BUDGET = 24
KOINU_PER_DOGE = 100_000_000


# ----------------------------------------------------------------- script chunks
def push_bytes(b: bytes) -> bytes:
    n = len(b)
    if n == 0:
        return b"\x00"
    if n <= 75:
        return bytes([n]) + b
    if n <= 255:
        return b"\x4c" + bytes([n]) + b
    return b"\x4d" + struct.pack("<H", n) + b


def push_num(n: int) -> bytes:
    if n == 0:
        return b"\x00"
    if n <= 16:
        return bytes([0x50 + n])
    if n < 128:
        return b"\x01" + bytes([n])
    return b"\x02" + bytes([n % 256, n // 256])


def inscription_chunks(content: bytes, mime: str, marker: bytes = b"ord") -> list[bytes]:
    parts = [content[i:i + MAX_CHUNK_LEN] for i in range(0, len(content), MAX_CHUNK_LEN)] or [b""]
    chunks = [push_bytes(marker), push_num(len(parts)), push_bytes(mime.encode())]
    for i, p in enumerate(parts):
        chunks.append(push_num(len(parts) - i - 1))
        chunks.append(push_bytes(p))
    return chunks


def split_into_partials(chunks: list[bytes]) -> list[list[bytes]]:
    """Port of extract_partial / split_into_partials (command.dog quote.rs)."""
    queue = list(chunks)
    partials = []
    while queue:
        partial = []
        if not partials:
            partial.append(queue.pop(0))
        while len(b"".join(partial)) <= MAX_PAYLOAD_LEN and queue:
            partial.append(queue.pop(0))
            if not queue:
                break
            partial.append(queue.pop(0))
        while len(b"".join(partial)) > MAX_PAYLOAD_LEN and len(partial) >= 2:
            b_ = partial.pop()
            a_ = partial.pop()
            queue.insert(0, b_)
            queue.insert(0, a_)
        partials.append(partial)
    return partials


def p2sh_tx_count(size: int, mime: str, marker: bytes = b"ord") -> int:
    """Transactions for one item in P2SH doginals.js style: commit + partials."""
    return len(split_into_partials(inscription_chunks(b"\0" * size, mime, marker))) + 1


def fee_for_vbytes(vbytes: int, rate_koinu_per_kb: int) -> int:
    raw = (vbytes * rate_koinu_per_kb + 999) // 1000
    return max(MIN_FEE_KOINU, raw)


def p2sh_quote_koinu(size: int, mime: str, rate_koinu_per_kb: int) -> tuple[int, int]:
    """command.dog estimate_item_fee_sats (P2SH heuristic)."""
    stages = p2sh_tx_count(size, mime)
    return stages, stages * fee_for_vbytes(EST_VBYTES_PER_STAGE, rate_koinu_per_kb) + INSCRIPTION_DEST_KOINU


def p2sh_real_size_koinu(size: int, mime: str, rate_koinu_per_kb: int) -> tuple[int, int, int]:
    """Our own estimate from the real serialized size of each P2SH stage
    (sig 72+1, lock script push, input/output overhead). Returns (txs, bytes, koinu)."""
    partials = split_into_partials(inscription_chunks(b"\0" * size, mime))
    total_bytes = 0
    total_fee = 0
    commit = 10 + 148 + 2 * 34  # one P2PKH input, P2SH + change outputs
    total_bytes += commit
    total_fee += fee_for_vbytes(commit, rate_koinu_per_kb)
    for p in partials:
        lock = 34 + 1 + len(p) + 1  # <pubkey33> CHECKSIGVERIFY DROP*n OP_1
        script_sig = len(b"".join(p)) + 73 + (3 if lock > 75 else 1) + lock
        tx = 10 + 32 + 4 + 3 + script_sig + 4 + 34
        total_bytes += tx
        total_fee += fee_for_vbytes(tx, rate_koinu_per_kb)
    return len(partials) + 1, total_bytes, total_fee + INSCRIPTION_DEST_KOINU


def _p2pkh_push(n: int) -> int:
    if n == 0:
        return 1
    if n <= 75:
        return 1 + n
    if n <= 255:
        return 2 + n
    return 3 + n


def p2pkh_quote_koinu(size: int, mime: str, rate_koinu_per_kb: int, marker: bytes = b"ord") -> tuple[int, int, int]:
    """Port of estimate_item_p2pkh_dog_style_sats (command.dog default mode p2pkh_core).
    Returns (txs, bytes, koinu)."""
    fee_per_vbyte = rate_koinu_per_kb / 1000.0
    lens = [min(MAX_CHUNK_LEN, size - i) for i in range(0, size, MAX_CHUNK_LEN)]
    per_tx = MAX_PAYLOAD_LEN // MAX_CHUNK_LEN
    groups = [lens[i:i + per_tx] for i in range(0, len(lens), per_tx)] or [[]]
    n_txs = len(groups)
    n_chunks = len(lens)
    fees, sizes = [], []
    idx = 0
    for ti, g in enumerate(groups):
        seg = 0
        if ti == 0:
            seg += _p2pkh_push(len(marker)) + _p2pkh_push(2) + _p2pkh_push(len(mime.encode()))
        for cl in g:
            remaining = (n_chunks - 1 - idx) & 0xFFFF
            seg += 1 if remaining <= 16 else (2 if remaining <= 127 else 3)
            seg += _p2pkh_push(cl)
            idx += 1
        script_sig = seg + 75 + 34
        varint = 1 if script_sig < 0xFD else 3
        n_out = 2 if ti == 0 else 1
        total = 10 + (32 + 4 + varint + script_sig + 4) + n_out * 34
        sizes.append(total)
        fees.append(math.ceil(total * fee_per_vbyte))
    carry = [0] * n_txs
    carry[-1] = INSCRIPTION_DEST_KOINU
    for i in range(n_txs - 2, -1, -1):
        carry[i] = carry[i + 1] + fees[i + 1]
    return n_txs, sum(sizes), carry[0] + fees[0]


def max_piece_bytes(mime: str = "application/octet-stream", budget: int = CHAIN_TX_BUDGET) -> int:
    """Largest piece whose inscription chain stays within the mempool ancestor budget in
    both P2SH (doginals.js) and P2PKH (command.dog p2pkh_core) modes."""
    lo, hi = 1, 200_000
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if p2sh_tx_count(mid, mime) <= budget and p2pkh_quote_koinu(mid, mime, 1_000_000)[0] <= budget:
            lo = mid
        else:
            hi = mid - 1
    return lo


# ----------------------------------------------------------------- tx serialisation
def varint(n: int) -> bytes:
    if n < 0xFD:
        return bytes([n])
    if n <= 0xFFFF:
        return b"\xfd" + struct.pack("<H", n)
    return b"\xfe" + struct.pack("<I", n)


def dsha(b: bytes) -> bytes:
    return hashlib.sha256(hashlib.sha256(b).digest()).digest()


def txid_of(raw: bytes) -> str:
    return dsha(raw)[::-1].hex()


def serialize_tx(inputs: list[tuple[str, int, bytes]], outputs: list[tuple[int, bytes]]) -> bytes:
    out = struct.pack("<i", 1) + varint(len(inputs))
    for txid, vout, script in inputs:
        out += bytes.fromhex(txid)[::-1] + struct.pack("<I", vout) + varint(len(script)) + script + b"\xff\xff\xff\xff"
    out += varint(len(outputs))
    for value, script in outputs:
        out += struct.pack("<q", value) + varint(len(script)) + script
    return out + b"\x00\x00\x00\x00"


def _mock_p2sh(lock: bytes) -> bytes:
    return b"\xa9\x14" + hashlib.sha256(lock).digest()[:20] + b"\x87"  # MOCK hash, not hash160


def mock_inscription_chain(content: bytes, mime: str, seed: bytes = b"drok") -> tuple[str, list[bytes]]:
    """Build commit + partial txs for `content`. Returns (inscription_id, [raw txs]).
    MOCK ONLY: dummy signatures, dummy P2SH hashes. Do not broadcast."""
    pub = b"\x02" + hashlib.sha256(seed + b"pub").digest()
    sig = b"\x30" + hashlib.sha256(seed + b"sig").digest() * 2 + b"\x01\x01\x01\x01\x01\x01\x01\x01"
    sig = sig[:72]
    partials = split_into_partials(inscription_chunks(content, mime))
    locks = [push_bytes(pub) + b"\xad" + b"\x75" * len(p) + b"\x51" for p in partials]
    fund_txid = hashlib.sha256(seed + content[:64]).hexdigest()
    p2pkh = b"\x76\xa9\x14" + hashlib.sha256(seed).digest()[:20] + b"\x88\xac"
    commit = serialize_tx([(fund_txid, 0, push_bytes(sig) + push_bytes(pub))],
                          [(INSCRIPTION_DEST_KOINU + 5_000_000 * len(partials), _mock_p2sh(locks[0])), (50_000_000, p2pkh)])
    raws = [commit]
    prev = txid_of(commit)
    for i, p in enumerate(partials):
        script_sig = b"".join(p) + push_bytes(sig) + push_bytes(locks[i])
        last = i == len(partials) - 1
        out_script = p2pkh if last else _mock_p2sh(locks[i + 1])
        raw = serialize_tx([(prev, 0, script_sig)], [(INSCRIPTION_DEST_KOINU, out_script)])
        raws.append(raw)
        prev = txid_of(raw)
    return prev + "i0", raws


def _encode_count(n: int) -> bytes:
    """command.dog wallet_chain.rs encode_count."""
    if n == 0:
        return b"\x00"
    if n <= 16:
        return bytes([0x50 + n])
    if n <= 127:
        return bytes([0x01, n])
    return bytes([0x02, n & 0xFF, n >> 8])


def mock_p2pkh_core_chain(content: bytes, mime: str, seed: bytes = b"drok", marker: bytes = b"ord") -> tuple[str, list[bytes]]:
    """Layout of command.dog's default inscribe mode (p2pkh_core, wallet_chain.rs): 240-byte
    chunks, 6 per transaction, scriptSig = [marker, u16 n_txs, mime]? (count, chunk)* sig pubkey,
    each transaction spending output 0 of the one before. MOCK ONLY: dummy signatures, fake
    funding. Do not broadcast."""
    pub = b"\x02" + hashlib.sha256(seed + b"pub").digest()
    sig = (b"\x30" + hashlib.sha256(seed + b"sig").digest() * 3)[:71]
    chunks = [content[i:i + MAX_CHUNK_LEN] for i in range(0, len(content), MAX_CHUNK_LEN)]
    per_tx = MAX_PAYLOAD_LEN // MAX_CHUNK_LEN
    groups = [chunks[i:i + per_tx] for i in range(0, len(chunks), per_tx)]
    p2pkh = b"\x76\xa9\x14" + hashlib.sha256(seed).digest()[:20] + b"\x88\xac"
    prev = hashlib.sha256(seed + content[:64]).hexdigest()
    raws, k = [], 0
    for t, g in enumerate(groups):
        segs = b""
        if t == 0:
            segs += push_bytes(marker) + push_bytes(len(groups).to_bytes(2, "little")) + push_bytes(mime.encode())
        for c in g:
            segs += _encode_count(len(chunks) - 1 - k) + push_bytes(c)
            k += 1
        raw = serialize_tx([(prev, 0, segs + push_bytes(sig) + push_bytes(pub))], [(INSCRIPTION_DEST_KOINU, p2pkh)])
        raws.append(raw)
        prev = txid_of(raw)
    return prev + "i0", raws


# ----------------------------------------------------------------- parser
def parse_tx(raw: bytes) -> dict:
    p = 4

    def rv():
        nonlocal p
        b = raw[p]
        p += 1
        if b < 0xFD:
            return b
        if b == 0xFD:
            v = struct.unpack_from("<H", raw, p)[0]
            p += 2
            return v
        v = struct.unpack_from("<I", raw, p)[0]
        p += 4
        return v

    n_in = rv()
    ins = []
    for _ in range(n_in):
        prev = raw[p:p + 32][::-1].hex()
        vout = struct.unpack_from("<I", raw, p + 32)[0]
        p += 36
        sl = rv()
        ins.append({"prev": prev, "vout": vout, "script": raw[p:p + sl]})
        p += sl + 4
    return {"vin": ins}


def script_pushes(script: bytes) -> list:
    """Returns pushes as bytes, or int for OP_0/OP_1..OP_16. Raises on non-push opcodes."""
    out = []
    i = 0
    while i < len(script):
        op = script[i]
        i += 1
        if op == 0:
            out.append(0)
        elif op <= 75:
            out.append(script[i:i + op])
            i += op
        elif op == 0x4C:
            n = script[i]
            out.append(script[i + 1:i + 1 + n])
            i += 1 + n
        elif op == 0x4D:
            n = struct.unpack_from("<H", script, i)[0]
            out.append(script[i + 2:i + 2 + n])
            i += 2 + n
        elif op == 0x4E:
            n = struct.unpack_from("<I", script, i)[0]
            out.append(script[i + 4:i + 4 + n])
            i += 4 + n
        elif 0x51 <= op <= 0x60:
            out.append(op - 0x50)
        else:
            raise ValueError(f"non-push opcode {op:#x}")
    return out


def as_num(x) -> int:
    if isinstance(x, int):
        return x
    return int.from_bytes(x, "little") if x else 0


def rebuild_from_txs(inscription_id: str, get_raw) -> tuple[str, bytes]:
    """Walk vin[0] back from the reveal until the partial that starts with 'ord'."""
    txid = inscription_id.split("i")[0]
    partials = []
    for _ in range(10_000):
        raw = get_raw(txid)
        if txid_of(raw) != txid:
            raise ValueError("raw transaction does not hash to its txid")
        vin0 = parse_tx(raw)["vin"][0]
        pushes = script_pushes(vin0["script"])[:-2]
        partials.append(pushes)
        if pushes and pushes[0] in (b"ord", b"dog"):
            break
        txid = vin0["prev"]
    else:
        raise ValueError("inscription chain too long")
    pushes = [x for p in reversed(partials) for x in p]
    mime = pushes[2].decode() if isinstance(pushes[2], bytes) else ""
    body = bytearray()
    expect = None
    for j in range(3, len(pushes) - 1, 2):
        cd = as_num(pushes[j])
        if expect is not None and cd != expect - 1:
            raise ValueError("countdown out of order")
        expect = cd
        data = pushes[j + 1]
        body += data if isinstance(data, bytes) else b""
        if cd == 0:
            break
    return mime, bytes(body)
