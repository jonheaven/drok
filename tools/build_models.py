"""Build Drok's three models and pack the release, in one command, on a machine with a GPU.

  Drok        SmolLM2-135M-Instruct tuned on the canon, 4-bit   (default, laptops and desktops)
  Drok Lite   the same model at 3-bit                           (smaller download)
  Drok Phone  an 18.5M-parameter model in SmolLM2's layout, trained here and learning
              from the tuned Drok; it shares the tokenizer and chat format (phones)

Steps (each can be run alone with --only, or resumed with --from):
  download   SmolLM2-135M-Instruct from Hugging Face             -> WORK/smol/
  tokenizer  convert its tokenizer to Drok's format                -> WORK/smol-tok.bin
  data       FineWeb-Edu text and smol-smoltalk chats, as tokens   -> WORK/data/
  tune       canon tune of SmolLM2 (keeps its chat skills)          -> WORK/drok.pt
  export     Drok 4-bit and Drok Lite 3-bit, checked               -> WORK/drok-q4.drokw, drok-q3.drokw
  phone      train the phone model from the tuned Drok, export      -> WORK/drok-phone.pt, .drokw
  pack       models file and phase 1 of the release                -> WORK/models.json, WORK/release/

  pip install torch numpy safetensors huggingface_hub datasets tokenizers
  python tools/build_models.py --work build/v1 --canon "canon/*.txt"

Works on Windows, macOS and Linux. Needs Python 3.10+, Node 18+ (or a C compiler) and, for
the tune and phone steps, an NVIDIA GPU with 16 GB or more (with less, pass --small-gpu).
Nothing here inscribes, broadcasts, spends or uploads anything.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
PY = sys.executable
REPO = "HuggingFaceTB/SmolLM2-135M-Instruct"
SYSTEM = "You are Drok, a small language model that lives on Dogecoin."
CHAT = "<|im_start|>system\n" + SYSTEM + "<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
STEPS = ["download", "tokenizer", "data", "tune", "export", "phone", "pack"]
SOURCE = "SmolLM2-135M-Instruct by Hugging Face (Apache 2.0), tuned on the Drok canon"
PHONE_SOURCE = "Drok Phone: trained for Drok in SmolLM2's layout, learning from the tuned SmolLM2-135M-Instruct"


def run(cmd: list[str], dry: bool):
    print("\n$ " + " ".join(f'"{c}"' if (" " in c or "*" in c) else c for c in cmd), flush=True)
    if not dry:
        r = subprocess.run(cmd, cwd=ROOT)
        if r.returncode:
            sys.exit(f"step failed with exit code {r.returncode}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="build/v1", help="folder for everything this writes")
    ap.add_argument("--canon", nargs="+", default=["canon/*.txt"])
    ap.add_argument("--smol-dir", help="an already downloaded SmolLM2 folder (skips the download)")
    ap.add_argument("--from", dest="start", choices=STEPS, default=STEPS[0])
    ap.add_argument("--only", choices=STEPS)
    ap.add_argument("--general-tokens", type=int, default=600_000_000)
    ap.add_argument("--chat-convs", type=int, default=200_000)
    ap.add_argument("--general-files", nargs="*", default=[], help="local .txt files instead of FineWeb-Edu")
    ap.add_argument("--chat-files", nargs="*", default=[], help="local JSON-lines chats instead of smol-smoltalk")
    ap.add_argument("--tune-steps", type=int, default=1000)
    ap.add_argument("--phone-steps", type=int, default=15000)
    ap.add_argument("--small-gpu", action="store_true", help="smaller passes, more of them (same rows per step)")
    ap.add_argument("--quick", action="store_true", help="tiny settings, to check the pipeline end to end")
    ap.add_argument("--version", default="1.0.0")
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    a = ap.parse_args()

    w = (ROOT / a.work).resolve()
    w.mkdir(parents=True, exist_ok=True)
    smol = pathlib.Path(a.smol_dir).resolve() if a.smol_dir else w / "smol"
    tok, data = w / "smol-tok.bin", w / "data"
    todo = [a.only] if a.only else STEPS[STEPS.index(a.start):]
    if a.smol_dir and "download" in todo:
        todo.remove("download")
    q = a.quick
    # rows per pass and passes per step; rows per step stay the same with --small-gpu
    tb, ta = (2, 2) if q else ((2, 8) if a.small_gpu else (4, 4))
    pb, pa = (4, 2) if q else ((4, 16) if a.small_gpu else (8, 8))
    seq = "64" if q else "1024"
    ctx = "256" if q else "2048"
    runner = shutil.which("cc") or shutil.which("gcc")
    if runner:
        exe = w / ("drok.exe" if sys.platform == "win32" else "drok")
        if "pack" in todo:
            run([runner, "-O2", "-std=c99", "-ffp-contract=off", "-o", str(exe), "runtime/c/drok.c", "-lm"], a.dry_run)
        runner = str(exe)
    else:
        runner = "node"

    for step in todo:
        if step == "download":
            if a.dry_run:
                print(f"\n# download {REPO} into {smol}")
                continue
            from huggingface_hub import snapshot_download  # type: ignore
            snapshot_download(REPO, local_dir=str(smol),
                              allow_patterns=["config.json", "model.safetensors", "tokenizer.json", "LICENSE*", "README.md"])
        elif step == "tokenizer":
            run([PY, "model/convert_hf.py", "tokenizer", "--model-dir", str(smol), "--out", str(tok), "--bos", "1", "--eos", "2"], a.dry_run)
        elif step == "data":
            cmd = [PY, "model/prep_data.py", "--tokenizer", str(tok), "--tokenizer-json", str(smol / "tokenizer.json"),
                   "--out", str(data), "--general-tokens", str(a.general_tokens), "--chat-convs", str(a.chat_convs), "--system", SYSTEM]
            if a.general_files:
                cmd += ["--general-files", *a.general_files]
            if a.chat_files:
                cmd += ["--chat-files", *a.chat_files]
            run(cmd, a.dry_run)
        elif step == "tune":
            run([PY, "model/train.py", "--init-hf", str(smol), "--ctx", ctx, "--tokenizer", str(tok),
                 "--canon", *a.canon, "--data", str(data / "general-*.npy"), "--chat", str(data / "chat.npz"),
                 "--system", SYSTEM, "--mix", "general=0.3,canon=0.1,chat=0.6",
                 "--steps", str(a.tune_steps), "--batch", str(tb), "--accum", str(ta), "--seq", seq,
                 "--lr", "5e-5", "--warmup", "50" if not q else "2", "--wd", "0.0", "--save-every", "200", "--source", SOURCE,
                 "--out", str(w / "drok.pt")], a.dry_run)
        elif step == "export":
            for bits, emb, name in ((4, 5, "drok-q4"), (3, 4, "drok-q3")):
                run([PY, "model/export.py", "--ckpt", str(w / "drok.pt"), "--out", str(w / f"{name}.drokw"),
                     "--bits", str(bits), "--embed-bits", str(emb), "--check"], a.dry_run)
        elif step == "phone":
            run([PY, "model/train.py", "--preset", "phone-fixture" if q else "drok-phone", "--tokenizer", str(tok),
                 "--teacher", str(w / "drok.pt"), "--distill", "0.5", "--distill-temp", "2",
                 "--canon", *a.canon, "--data", str(data / "general-*.npy"), "--chat", str(data / "chat.npz"),
                 "--system", SYSTEM, "--mix", "general=0.5,canon=0.05,chat=0.45",
                 "--steps", str(a.phone_steps), "--batch", str(pb), "--accum", str(pa), "--seq", seq,
                 "--lr", "2e-3", "--warmup", "500" if not q else "2", "--save-every", "1000", "--source", PHONE_SOURCE,
                 "--out", str(w / "drok-phone.pt")], a.dry_run)
            run([PY, "model/export.py", "--ckpt", str(w / "drok-phone.pt"), "--out", str(w / "drok-phone.drokw"),
                 "--bits", "4", "--embed-bits", "4", "--check"], a.dry_run)
        elif step == "pack":
            models = [
                {"key": "drok", "label": "Drok", "guidance": "Best answers. For laptops and desktops; about 700 MB of memory.",
                 "tokenizer": str(tok), "weights": str(w / "drok-q4.drokw"), "chat": CHAT, "golden_prompt": "What is Dogecoin?"},
                {"key": "drok-lite", "label": "Drok Lite", "guidance": "The same model at 3 bits: a smaller download, slightly rougher answers.",
                 "tokenizer": str(tok), "weights": str(w / "drok-q3.drokw"), "chat": CHAT, "golden_prompt": "What is Dogecoin?"},
                {"key": "drok-phone", "label": "Drok Phone", "guidance": "Small and quick, for phones and tablets; simpler answers.",
                 "tokenizer": str(tok), "weights": str(w / "drok-phone.drokw"), "chat": CHAT, "golden_prompt": "What is Dogecoin?"},
            ]
            if not a.dry_run:
                (w / "models.json").write_text(json.dumps(models, indent=2) + "\n", encoding="utf-8")
            run([PY, "package/pack.py", "--models", str(w / "models.json"), "--canon", *a.canon, "--out", str(w / "release"),
                 "--name", "Drok", "--version", a.version, "--runner", runner,
                 "--license", "Code MIT; Drok and Drok Lite weights from SmolLM2 (Apache 2.0); see canon/LICENSES for texts"], a.dry_run)
            if not a.dry_run:
                print(f"\nphase 1 is ready in {w / 'release'}; estimate in {w / 'release' / 'estimate.json'}. Nothing was inscribed.")


if __name__ == "__main__":
    main()
