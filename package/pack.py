"""Pack a Drok release into Doginal-sized pieces (phase 1 of 4).

A release holds one or more models. Files every model uses (canon, runtimes, loader, spec,
training code) are inscribed once; each model adds its weights and, if not already present,
its tokenizer. Models that share a tokenizer (the same network exported at 4 and 3 bits) share
that file too.

Inputs: a models file (JSON list), for example
  [{"key": "drok-q4", "label": "Drok, 4-bit", "guidance": "Best answers. Laptops and desktops.",
    "tokenizer": "build/smol-tok.bin", "weights": "build/drok-q4.drokw",
    "chat": "<|im_start|>system\\nYou are Drok.<|im_end|>\\n<|im_start|>user\\n{prompt}<|im_end|>\\n<|im_start|>assistant\\n",
    "golden_prompt": "What is Dogecoin?"}, ...]
The first model is the default. "chat" and "golden_prompt" are optional.

Writes:
  OUT/phase1/items/NNNN-<name>        one file per inscription, exact bytes
  OUT/phase1/inscribe-job.json        command.dog POST /v1/inscribe-jobs body
  OUT/pieces.json                     what each piece is (for finalize.py)
  OUT/estimate.json                   transactions, bytes and fees, per phase and per model

  python package/pack.py --models models.json --canon "canon/*.txt" --out build/release \
      --name Drok --version 1.0.0 --golden-prompt "Drok is" --runner /tmp/drok

Nothing here touches the network or a wallet.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "model"))
import doginals as dg  # noqa: E402

PIECE_BYTES = 32 * 1024
FEE_RATE_KOINU_PER_KB = 1_000_000  # 0.01 DOGE/kB, the stack's inclusion floor

MIME = {
    ".txt": "text/plain;charset=utf-8",
    ".md": "text/markdown;charset=utf-8",
    ".js": "text/javascript;charset=utf-8",
    ".mjs": "text/javascript;charset=utf-8",
    ".py": "text/x-python;charset=utf-8",
    ".c": "text/x-c;charset=utf-8",
    ".json": "application/json",
    ".html": "text/html;charset=utf-8",
}

# Shared source files, inscribed once per release. Paths are relative to the drok/ folder.
SOURCE_FILES = [
    ("docs/SPEC.md", "spec"),
    ("runtime/drok.js", "runtime"),
    ("web/loader.js", "loader"),
    ("web/canon.js", "canon-tools"),
    ("runtime/c/drok.c", "c-runner"),
    ("tools/drok-install.mjs", "cli"),
    ("model/model.py", "training"),
    ("model/train.py", "training"),
    ("model/tokenizer.py", "training"),
    ("model/drokw.py", "training"),
    ("model/detmath.py", "training"),
    ("model/reference.py", "training"),
    ("model/export.py", "training"),
]
ENTRY = {"runtime": "runtime/drok.js", "loader": "web/loader.js", "canon_tools": "web/canon.js",
         "spec": "docs/SPEC.md", "c_runner": "runtime/c/drok.c", "cli": "tools/drok-install.mjs"}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def weights_config(wb: bytes) -> dict:
    n = int.from_bytes(wb[6:10], "little")
    return json.loads(wb[10:10 + n])


def n_params(cfg: dict) -> int:
    d, L, V, F = cfg["d_model"], cfg["n_layers"], cfg["vocab_size"], cfg["ffn_hidden"]
    return V * d + L * (2 * d + 4 * d * d + 3 * d * F) + d


def golden_vector(tok_path: str, weights_path: str, prompt: str, max_new: int, runner: str | None,
                  chat: dict | None = None) -> dict:
    g = {"prompt": prompt, "seed": 42, "temp_milli": 0, "top_k": 0, "max_new": max_new}
    ids_arg = lambda xs: ",".join(map(str, xs)) if xs else "-"  # noqa: E731
    extra = [ids_arg(chat["pre"]), ids_arg(chat["post"])] if chat else []
    if runner == "node":  # the browser runtime under Node (no C compiler needed, e.g. on Windows)
        r = subprocess.run(["node", str(ROOT / "tools" / "drok-run.mjs"), tok_path, weights_path, prompt, "42", "0", "0",
                            str(max_new), *extra], check=True, capture_output=True, text=True, encoding="utf-8")
        j = json.loads(r.stdout)
        g["ids"], g["first_logits_sha256"] = j["ids"], j["first_logits_sha256"]
    elif runner:
        out = subprocess.run([runner, tok_path, weights_path, prompt, "42", "0", "0", str(max_new), *extra],
                             check=True, capture_output=True, text=True, encoding="utf-8", errors="replace").stdout.splitlines()
        g["first_logits_sha256"] = next(x.split()[1] for x in out if x.startswith("first_logits_sha256"))
        g["ids"] = [int(x) for x in next(x for x in out if x.startswith("ids")).split()[1:]]
    else:
        import reference as ref
        from tokenizer import load_tokenizer

        tok = load_tokenizer(pathlib.Path(tok_path).read_bytes())
        m = ref.Model(pathlib.Path(weights_path).read_bytes())
        g["ids"], g["first_logits_sha256"] = ref.generate(m, tok, prompt, 42, 0.0, 0, max_new, chat)
    return g


def estimate_items(items: list[dict], rate: int) -> dict:
    tx = by = k = 0
    for it in items:
        t, b, kk = dg.p2pkh_quote_koinu(it["content_length"], it["content_type"], rate)
        tx, by, k = tx + t, by + b, k + kk
    return {"inscriptions": len(items), "payload_bytes": sum(i["content_length"] for i in items),
            "txs": tx, "tx_bytes": by, "koinu": k, "doge": round(k / dg.KOINU_PER_DOGE, 4)}


class Packer:
    """Cuts files into pieces and numbers them as inscription items."""

    def __init__(self, items_dir: pathlib.Path, piece_bytes: int):
        self.dir, self.P, self.n = items_dir, piece_bytes, 0
        self.files: list[dict] = []
        self.by_path: dict[str, dict] = {}

    def add(self, rel: str, role: str, mime: str, data: bytes) -> dict:
        if rel in self.by_path:
            if self.by_path[rel]["sha256"] != sha(data):
                sys.exit(f"two different files want the path {rel}")
            return self.by_path[rel]
        chunks = [data[i:i + self.P] for i in range(0, len(data), self.P)] or [b""]
        piece_mime = mime if len(chunks) == 1 else "application/octet-stream"
        entry = {"path": rel, "role": role, "mime": mime, "size": len(data), "sha256": sha(data), "pieces": []}
        for k, c in enumerate(chunks):
            self.n += 1
            fname = f"{self.n:04d}-{rel.replace('/', '_')}" + (f".part{k + 1:03d}of{len(chunks):03d}" if len(chunks) > 1 else "")
            (self.dir / fname).write_bytes(c)
            entry["pieces"].append({"filename": fname, "size": len(c), "sha256": sha(c), "mime": piece_mime})
        self.files.append(entry)
        self.by_path[rel] = entry
        return entry

    def items(self, paths=None) -> list[dict]:
        return [{"filename": p["filename"], "content_type": p["mime"], "content_length": p["size"], "content_sha256": p["sha256"]}
                for f in self.files if paths is None or f["path"] in paths for p in f["pieces"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="JSON list of models; the first is the default")
    ap.add_argument("--canon", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="Drok")
    ap.add_argument("--version", default="1.0.0")
    ap.add_argument("--home", default="https://drok.lol")
    ap.add_argument("--license", default="MIT (code); see canon/LICENSES for texts")
    ap.add_argument("--golden-prompt", default="Drok is")
    ap.add_argument("--golden-tokens", type=int, default=16)
    ap.add_argument("--runner", help="compiled C runner for golden vectors, or 'node' for the JS runtime; else pure Python (slow)")
    ap.add_argument("--piece-bytes", type=int, default=PIECE_BYTES)
    ap.add_argument("--fee-rate", type=int, default=FEE_RATE_KOINU_PER_KB, help="koinu per kB")
    a = ap.parse_args()

    if a.piece_bytes > dg.max_piece_bytes():
        sys.exit(f"--piece-bytes {a.piece_bytes} is over the chain limit {dg.max_piece_bytes()}")
    models_in = json.loads(pathlib.Path(a.models).read_text())
    keys = [m["key"] for m in models_in]
    if not models_in or len(set(keys)) != len(keys):
        sys.exit("models must be a non-empty list with unique keys")

    out = pathlib.Path(a.out)
    items_dir = out / "phase1" / "items"
    items_dir.mkdir(parents=True, exist_ok=True)
    for old in items_dir.iterdir():
        old.unlink()
    for old in (out / "phase1").glob("inscribe-job*.json"):
        old.unlink()
    pk = Packer(items_dir, a.piece_bytes)

    for rel, role in SOURCE_FILES:
        p = ROOT / rel
        pk.add(rel, role, MIME[p.suffix], p.read_bytes())
    canon_docs = []
    for f in sorted({x for pat in a.canon for x in glob.glob(pat)}):
        p = pathlib.Path(f)
        b = p.read_bytes()
        title = b.decode("utf-8", "replace").strip().splitlines()[0][:80] if b.strip() else p.stem
        rel = f"canon/{p.name}"
        pk.add(rel, "canon", MIME.get(p.suffix, "text/plain;charset=utf-8"), b)
        canon_docs.append({"path": rel, "title": title, "size": len(b), "sha256": sha(b)})
    shared = [f["path"] for f in pk.files]

    models = []
    for m in models_in:
        tb = pathlib.Path(m["tokenizer"]).read_bytes()
        wb = pathlib.Path(m["weights"]).read_bytes()
        cfg = weights_config(wb)
        tok_path = f"tokenizers/{cfg['vocab_size']}-{sha(tb)[:12]}.bin"
        w_path = f"models/{m['key']}.drokw"
        pk.add(tok_path, "tokenizer", "application/octet-stream", tb)
        pk.add(w_path, "weights", "application/octet-stream", wb)
        params = n_params(cfg)
        chat = None
        if m.get("chat"):  # a chat template with {prompt}; instruct models need one (SPEC 7.5)
            from tokenizer import encode_template, load_tokenizer
            chat = encode_template(load_tokenizer(tb), m["chat"])
        models.append({
            "key": m["key"], "label": m.get("label", m["key"]), "guidance": m.get("guidance", ""),
            "params": params, "bits_per_param": round(8 * len(wb) / params, 3), "config": cfg,
            "tokenizer": tok_path, "weights": w_path,
            "golden": golden_vector(m["tokenizer"], m["weights"], m.get("golden_prompt", a.golden_prompt),
                                    a.golden_tokens, a.runner, chat),
            **({"chat": chat} if chat else {}),
        })

    meta = {"name": a.name, "version": a.version, "license": a.license, "home": a.home,
            "entry": ENTRY, "canon": canon_docs, "shared": shared, "default_model": models[0]["key"]}
    (out / "pieces.json").write_text(json.dumps({"meta": meta, "models": models, "files": pk.files}, indent=2))

    items = pk.items()
    jobs = [items[i:i + 2000] for i in range(0, len(items), 2000)]  # command.dog takes 2,000 items per job
    for j, chunk in enumerate(jobs):
        name = "inscribe-job.json" if len(jobs) == 1 else f"inscribe-job-{j + 1}.json"
        (out / "phase1" / name).write_text(json.dumps({
            "display_name": f"{a.name} {a.version} phase 1 (pieces{'' if len(jobs) == 1 else f', part {j + 1}'})",
            "fee_rate_koinu_per_kb": a.fee_rate, "marker": "ord", "inscribe_mode": "p2pkh_core", "items": chunk}, indent=2))

    per_model = {}
    shared_bytes = sum(pk.by_path[p]["size"] for p in shared)
    for m in models:
        own = [m["tokenizer"], m["weights"]]
        per_model[m["key"]] = {
            "download_bytes": shared_bytes + sum(pk.by_path[p]["size"] for p in own),
            "weights_bytes": pk.by_path[m["weights"]]["size"],
            "params": m["params"], "bits_per_param": m["bits_per_param"],
            "if_released_alone": estimate_items(pk.items(set(shared + own)), a.fee_rate),
        }
    summary = {"fee_rate_koinu_per_kb": a.fee_rate, "piece_bytes": a.piece_bytes,
               "phase1": estimate_items(items, a.fee_rate),
               "shared": estimate_items(pk.items(set(shared)), a.fee_rate),
               "models": per_model,
               "note": "Phases 2-4 (piece tables, manifest, page) add a few more inscriptions; finalize.py prints them."}
    (out / "estimate.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
