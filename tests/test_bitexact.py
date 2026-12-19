"""Python reference, JavaScript runtime and C runner must agree bit for bit (SPEC 7)."""
import argparse
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
import reference as ref  # noqa: E402
from tokenizer import encode_template, load_tokenizer, special_tokens  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tok", required=True)
ap.add_argument("--weights", required=True)
ap.add_argument("--c", required=True)
a = ap.parse_args()
tok = load_tokenizer(pathlib.Path(a.tok).read_bytes())
model = ref.Model(pathlib.Path(a.weights).read_bytes())
# A chat template like an instruct model's, using whatever special tokens this tokenizer has.
sp = sorted(special_tokens(tok), key=lambda k: special_tokens(tok)[k])
tmpl = (f"{sp[1]}system\nYou are Drok.{sp[2]}\n{sp[1]}user\n{{prompt}}{sp[2]}\n{sp[1]}assistant\n" if len(sp) >= 3
        else "Question: {prompt}\nAnswer:")
chat = encode_template(tok, tmpl)
MID, KEY = "ab" * 32 + "i0", "drok-q4"
fails = 0
for prompt, seed, tm, k, n, ch in [("Much wow", 42, 800, 40, 24, None), ("The rules of Drok", 3, 0, 0, 24, None),
                                   ("Dogecoin", 7, 1200, 0, 16, None), ("naïve ☃", 1, 500, 5, 16, None),
                                   ("What is Dogecoin?", 9, 700, 20, 16, chat)]:
    ids, h = ref.generate(model, tok, prompt, seed, tm / 1000, k, n, ch)
    extra = [",".join(map(str, ch["pre"])) or "-", ",".join(map(str, ch["post"])) or "-"] if ch else []
    js = json.loads(subprocess.run(["node", str(ROOT / "tools" / "drok-run.mjs"), a.tok, a.weights, prompt, str(seed), str(tm), str(k), str(n),
                                    *extra, *([MID, KEY] if ch else [])],
                                   check=True, capture_output=True, text=True, encoding="utf-8", errors="replace").stdout)
    c = subprocess.run([a.c, a.tok, a.weights, prompt, str(seed), str(tm), str(k), str(n), *extra], check=True, capture_output=True, text=True, encoding="utf-8", errors="replace").stdout.splitlines()
    c_h = next(x.split()[1] for x in c if x.startswith("first_logits_sha256"))
    c_ids = [int(x) for x in next(x for x in c if x.startswith("ids")).split()[1:]]
    ok = js["first_logits_sha256"] == h == c_h and js["ids"] == ids == c_ids
    if ch:  # the answer id names the model too, and Python and JavaScript agree on it
        ok = ok and js["transcript"] == ref.transcript_id(MID, prompt, seed, tm / 1000, k, ids, KEY) != ref.transcript_id(MID, prompt, seed, tm / 1000, k, ids, "other")
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {prompt!r} seed {seed} temp {tm / 1000} top-k {k}{' chat' if ch else ''}: {len(ids)} tokens, logits {h[:16]}…")
print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
