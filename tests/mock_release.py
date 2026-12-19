"""Run all three phases against a MOCK chain and write a directory a mock dogex can serve.

Both command.dog's p2pkh_core layout (default) and the classic doginals.js P2SH layout are
supported. Every transaction here has dummy signatures and fake funding. None of it is valid on
Dogecoin and none of it is ever broadcast; it only exercises the byte layout.

  python tests/mock_release.py --release build/release --chain build/mockchain
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "package"))
import doginals as dg  # noqa: E402


MODE = "p2pkh_core"


def mock_inscribe(chain: pathlib.Path, job_path: pathlib.Path, items_dir: pathlib.Path) -> dict[str, str]:
    job = json.loads(job_path.read_text())
    ids = {}
    for it in job["items"]:
        body = (items_dir / it["filename"]).read_bytes()
        build = dg.mock_p2pkh_core_chain if MODE == "p2pkh_core" else dg.mock_inscription_chain
        iid, txs = build(body, it["content_type"], seed=it["filename"].encode())
        for raw in txs:
            (chain / "tx" / f"{dg.txid_of(raw)}.hex").write_text(raw.hex())
        (chain / "content" / iid).write_bytes(body)
        (chain / "mime" / iid).write_text(it["content_type"])
        ids[it["filename"]] = iid
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    ap.add_argument("--chain", required=True)
    ap.add_argument("--mode", choices=["p2pkh_core", "p2sh_doginals_js"], default="p2pkh_core",
                    help="p2pkh_core is command.dog's default; p2sh_doginals_js is the classic doginals.js layout")
    a = ap.parse_args()
    global MODE
    MODE = a.mode
    rel, chain = pathlib.Path(a.release), pathlib.Path(a.chain)
    if chain.exists():
        shutil.rmtree(chain)
    for sub in ("tx", "content", "mime"):
        (chain / sub).mkdir(parents=True)

    fin = [sys.executable, str(ROOT / "package" / "finalize.py")]
    run = lambda *args: print(subprocess.run(fin + list(args), check=True, capture_output=True, text=True).stdout.strip())  # noqa: E731
    jobs1 = sorted((rel / "phase1").glob("inscribe-job*.json"))
    ids1 = {}
    for j in jobs1:
        ids1.update(mock_inscribe(chain, j, rel / "phase1" / "items"))
    (rel / "mock-ids-phase1.json").write_text(json.dumps(ids1, indent=2))
    run("tables", "--release", str(rel), "--ids", str(rel / "mock-ids-phase1.json"))
    ids2 = mock_inscribe(chain, rel / "phase2" / "inscribe-job.json", rel / "phase2" / "items")
    (rel / "mock-ids-phase2.json").write_text(json.dumps(ids2, indent=2))
    run("manifest", "--release", str(rel), "--ids", str(rel / "mock-ids-phase1.json"), "--ids", str(rel / "mock-ids-phase2.json"))
    ids3 = mock_inscribe(chain, rel / "phase3" / "inscribe-job.json", rel / "phase3" / "items")
    manifest_id = ids3["manifest.json"]
    run("page", "--release", str(rel), "--manifest-id", manifest_id)
    ids4 = mock_inscribe(chain, rel / "phase4" / "inscribe-job.json", rel / "phase4" / "items")
    info = {"manifest_id": manifest_id,
            "manifest_sha256": dg.hashlib.sha256((rel / "phase3" / "items" / "manifest.json").read_bytes()).hexdigest(),
            "page_id": ids4["index.html"],
            "inscriptions": len(ids1) + len(ids2) + 2, "mode": MODE,
            "transactions": len(list((chain / "tx").iterdir()))}
    (chain / "release.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
