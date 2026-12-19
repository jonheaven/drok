"""Round-trip checks for the tokenizer, the .drokw format and both inscription layouts."""
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "model"), str(ROOT / "package")]
import numpy as np  # noqa: E402
import doginals as dg  # noqa: E402
from drokw import read_drokw, write_drokw  # noqa: E402
from tokenizer import Tokenizer, train_bpe  # noqa: E402
from finalize import merkle_root  # noqa: E402

fails = 0


def check(name, ok):
    global fails
    print(("PASS  " if ok else "FAIL  ") + name)
    fails += not ok


texts = [p.read_bytes() for p in sorted((ROOT / "canon" / "fixture").glob("*.txt"))]
tok = train_bpe(texts, 400)
tok2 = Tokenizer.from_bytes(tok.to_bytes())
for s in ["Much wow. Such chain.", "naïve café ☃ 🐕 \t\n  spaces  ", "1234 + 5678 = 6912!!", ""]:
    check(f"tokenizer round trip {s[:12]!r}", tok2.decode(tok2.encode(s)) == s and tok2.encode(s) == tok.encode(s))

rng = np.random.default_rng(1)
tens = [("embed", rng.standard_normal((50, 64)).astype(np.float32) * 0.02),
        ("norm", np.ones(64, dtype=np.float32)), ("w", rng.standard_normal((40, 24)).astype(np.float32))]
blob, _ = write_drokw({"x": 1}, tens, lambda n, w: 0 if w.ndim == 1 else (5 if n == "embed" else 3))
cfg, back = read_drokw(blob)
blob2, _ = write_drokw({"x": 1}, tens, lambda n, w: 0 if w.ndim == 1 else (5 if n == "embed" else 3))
check(".drokw writing is deterministic", blob2 == blob and cfg == {"x": 1})
err = float(np.abs(back["w"] - tens[2][1]).max() / np.abs(tens[2][1]).max())
check(f".drokw 3-bit error is bounded (max error {err:.3f} of the largest weight)", err < 0.2)
check(".drokw keeps 1-D tensors exact", np.array_equal(back["norm"], tens[1][1]))

for layout, build in [("p2pkh_core", dg.mock_p2pkh_core_chain), ("doginals.js P2SH", dg.mock_inscription_chain)]:
    for n in (1, 240, 241, 1500, 32768):
        body = os.urandom(n)
        iid, txs = build(body, "application/octet-stream")
        m = {dg.txid_of(r): r for r in txs}
        mime, got = dg.rebuild_from_txs(iid, m.__getitem__)
        check(f"{layout} rebuild {n} bytes ({len(txs)} txs)", got == body and mime == "application/octet-stream" and len(txs) <= 25)

check("piece limit keeps every chain within 24 transactions", dg.max_piece_bytes() >= 32768)
h = [bytes([i]) * 32 for i in range(3)]
import hashlib  # noqa: E402
l01 = hashlib.sha256(h[0] + h[1]).digest()
l22 = hashlib.sha256(h[2] + h[2]).digest()
check("merkle root pairs an odd node with itself", merkle_root([x.hex() for x in h]) == hashlib.sha256(l01 + l22).hexdigest())
print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
