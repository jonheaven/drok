"""Phases 2 to 4 of a Drok release, each run once the earlier phase has inscription ids.

  phase 2  piece tables: one per model, listing that model's tokenizer and weight pieces
  phase 3  manifest: shared files, the models, their tables, and a Merkle root over every piece
  phase 4  page: the installer, pinning the manifest by id and SHA-256

  # after phase 1 is inscribed (save command.dog's GET /v1/inscribe-jobs/{id} result)
  python package/finalize.py tables   --release build/release --ids phase1-job.json
  # after phase 2 is inscribed
  python package/finalize.py manifest --release build/release --ids phase1-job.json --ids phase2-job.json
  # after phase 3 is inscribed
  python package/finalize.py page     --release build/release --manifest-id <txid>i0

--ids takes command.dog job JSON ({"items":[{"filename","inscription_id"},...]}) or a plain
{"filename": "inscription_id"} map, and may be given more than once. Nothing here touches the
network.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import doginals as dg  # noqa: E402

ID_RE = re.compile(r"^[0-9a-f]{64}i\d+$")
PIECE_BYTES = 32 * 1024


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def canon_json(obj) -> bytes:
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode("utf-8")


def merkle_root(leaves_hex: list[str]) -> str:
    """SPEC 8.3: single SHA-256, leaves in manifest order, odd node paired with itself."""
    level = [bytes.fromhex(h) for h in leaves_hex]
    if not level:
        return "00" * 32
    while len(level) > 1:
        level = [hashlib.sha256(level[i] + (level[i + 1] if i + 1 < len(level) else level[i])).digest()
                 for i in range(0, len(level), 2)]
    return level[0].hex()


def load_ids(paths: list[str]) -> dict[str, str]:
    m: dict[str, str] = {}
    for path in paths:
        j = json.loads(pathlib.Path(path).read_text())
        m.update({it["filename"]: it.get("inscription_id") for it in j["items"]} if isinstance(j, dict) and "items" in j else j)
    bad = [k for k, v in m.items() if not (isinstance(v, str) and ID_RE.match(v))]
    if bad:
        sys.exit(f"missing or malformed inscription ids for: {', '.join(bad[:5])}{' …' if len(bad) > 5 else ''}")
    return m


def with_ids(f: dict, ids: dict[str, str]) -> dict:
    pieces = []
    for p in f["pieces"]:
        if p["filename"] not in ids:
            sys.exit(f"no inscription id for {p['filename']}")
        pieces.append({"id": ids[p["filename"]], "size": p["size"], "sha256": p["sha256"]})
    return {"path": f["path"], "role": f["role"], "mime": f["mime"], "size": f["size"], "sha256": f["sha256"], "pieces": pieces}


def write_phase(rel: pathlib.Path, phase: str, name: str, files: list[tuple[str, str, bytes]], rate: int):
    d = rel / phase / "items"
    d.mkdir(parents=True, exist_ok=True)
    for old in d.iterdir():
        old.unlink()
    items = []
    for fname, mime, b in files:
        (d / fname).write_bytes(b)
        items.append({"filename": fname, "content_type": mime, "content_length": len(b), "content_sha256": sha(b)})
    (rel / phase / "inscribe-job.json").write_text(json.dumps(
        {"display_name": name, "fee_rate_koinu_per_kb": rate, "marker": "ord", "inscribe_mode": "p2pkh_core", "items": items}, indent=2))
    tx = k = 0
    for it in items:
        t, _, kk = dg.p2pkh_quote_koinu(it["content_length"], it["content_type"], rate)
        tx, k = tx + t, k + kk
    return {"inscriptions": len(items), "bytes": sum(len(b) for _, _, b in files), "txs": tx, "doge": round(k / dg.KOINU_PER_DOGE, 4)}


def cmd_tables(rel: pathlib.Path, ids: dict[str, str], rate: int):
    pj = json.loads((rel / "pieces.json").read_text())
    by_path = {f["path"]: f for f in pj["files"]}
    out, record = [], {}
    for m in pj["models"]:
        table = canon_json({"p": "drok-table", "v": 1, "model": m["key"],
                            "files": [with_ids(by_path[p], ids) for p in (m["tokenizer"], m["weights"])]})
        chunks = [table[i:i + PIECE_BYTES] for i in range(0, len(table), PIECE_BYTES)]
        names = []
        for k, c in enumerate(chunks):
            fname = f"table-{m['key']}.json" + (f".part{k + 1:03d}of{len(chunks):03d}" if len(chunks) > 1 else "")
            out.append((fname, "application/json" if len(chunks) == 1 else "application/octet-stream", c))
            names.append({"filename": fname, "size": len(c), "sha256": sha(c)})
        record[m["key"]] = {"size": len(table), "sha256": sha(table), "pieces": names}
    (rel / "tables.json").write_text(json.dumps(record, indent=2))
    return write_phase(rel, "phase2", f"{pj['meta']['name']} {pj['meta']['version']} phase 2 (piece tables)", out, rate)


def build_manifest(rel: pathlib.Path, ids: dict[str, str], supersedes: str | None) -> bytes:
    pj = json.loads((rel / "pieces.json").read_text())
    tables = json.loads((rel / "tables.json").read_text())
    meta, by_path = pj["meta"], {f["path"]: f for f in pj["files"]}
    files = [with_ids(by_path[p], ids) for p in meta["shared"]]
    leaves = [p["sha256"] for f in files for p in f["pieces"]]
    shared_bytes = sum(f["size"] for f in files)
    models = []
    for m in pj["models"]:
        t = tables[m["key"]]
        table = {"size": t["size"], "sha256": t["sha256"],
                 "pieces": [{"id": ids[p["filename"]], "size": p["size"], "sha256": p["sha256"]} for p in t["pieces"]]}
        leaves += [p["sha256"] for p in t["pieces"]]
        leaves += [p["sha256"] for path in (m["tokenizer"], m["weights"]) for p in by_path[path]["pieces"]]
        models.append({**m, "table": table,
                       "download_bytes": shared_bytes + by_path[m["tokenizer"]]["size"] + by_path[m["weights"]]["size"]})
    manifest = {
        "p": "drok", "v": 1,
        "name": meta["name"], "version": meta["version"], "license": meta["license"], "home": meta["home"],
        "entry": meta["entry"], "canon": meta["canon"], "files": files, "models": models,
        "default_model": meta["default_model"], "piece_count": len(leaves), "merkle_root": merkle_root(leaves),
        "supersedes": supersedes,
    }
    return canon_json(manifest)


def strip_exports(js: str) -> str:
    """Inline a module into the page: drop `export`, whole-line comments and indentation.
    The readable source is inscribed separately; this only keeps the page on one chain.
    Safe because loader.js and canon.js have no multi-line string literals (checked here)."""
    if any("\n" in m.group() for m in re.finditer(r"`[^`]*`", js)):
        raise SystemExit("inlined JS has a multi-line template literal; can't strip indentation safely")
    js = re.sub(r"^export\s+", "", js, flags=re.M)
    js = re.sub(r"^[ \t]*//.*\n", "", js, flags=re.M)
    return re.sub(r"^[ \t]+", "", js, flags=re.M)


def build_page(manifest_id: str, manifest_sha: str) -> bytes:
    tpl = (ROOT / "web" / "index.html").read_text()
    page = (tpl.replace("__MANIFEST_ID__", manifest_id).replace("__MANIFEST_SHA256__", manifest_sha)
            .replace("/*__LOADER__*/", strip_exports((ROOT / "web" / "loader.js").read_text()))
            .replace("/*__CANON__*/", strip_exports((ROOT / "web" / "canon.js").read_text())))
    return page.encode("utf-8")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tables")
    t.add_argument("--release", required=True)
    t.add_argument("--ids", action="append", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--release", required=True)
    m.add_argument("--ids", action="append", required=True)
    m.add_argument("--supersedes", default=None, help="manifest id of the release this one replaces")
    p = sub.add_parser("page")
    p.add_argument("--release", required=True)
    p.add_argument("--manifest-id", required=True)
    for s in (t, m, p):
        s.add_argument("--fee-rate", type=int, default=1_000_000)
    a = ap.parse_args()
    rel = pathlib.Path(a.release)

    if a.cmd == "tables":
        print(json.dumps({"phase2": cmd_tables(rel, load_ids(a.ids), a.fee_rate)}))
    elif a.cmd == "manifest":
        blob = build_manifest(rel, load_ids(a.ids), a.supersedes)
        if len(blob) > dg.max_piece_bytes("application/json"):
            sys.exit(f"manifest is {len(blob)} bytes, over one chain; move more into piece tables")
        est = write_phase(rel, "phase3", "Drok manifest (phase 3)", [("manifest.json", "application/json", blob)], a.fee_rate)
        print(json.dumps({"phase3": est, "manifest_sha256": sha(blob)}))
    else:
        if not ID_RE.match(a.manifest_id):
            sys.exit("--manifest-id must look like <64 hex>i0")
        blob = (rel / "phase3" / "items" / "manifest.json").read_bytes()
        page = build_page(a.manifest_id, sha(blob))
        limit = dg.max_piece_bytes("text/html;charset=utf-8")
        if len(page) > limit:
            sys.exit(f"page is {len(page)} bytes, over one chain ({limit})")
        est = write_phase(rel, "phase4", "Drok page (phase 4)", [("index.html", "text/html;charset=utf-8", page)], a.fee_rate)
        print(json.dumps({"phase4": est, "page_sha256": sha(page)}))


if __name__ == "__main__":
    main()
