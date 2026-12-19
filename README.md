# Drok

A small language model inscribed on Dogecoin as Doginals, with its canon, runtimes and
training code. The page inscription installs it from the chain, checks every byte, and runs it
in the browser. Same prompt, seed and settings give the same answer on every machine. Home:
drok.lol.

Drok starts from an open model (SmolLM2-135M-Instruct, Apache 2.0) tuned on Drok's canon. One
release can carry several sizes; the page suggests one for the device and lets people pick.

- Plan: [docs/PLAN.md](docs/PLAN.md)
- Specification: [docs/SPEC.md](docs/SPEC.md)
- drok.lol split: [docs/DROK_LOL_SPLIT.md](docs/DROK_LOL_SPLIT.md)
- Building on a rented GPU: [docs/CLOUD_BUILD.md](docs/CLOUD_BUILD.md)

## Layout

| folder | what |
|---|---|
| `model/` | tokenizer, model, training, open-model conversion (`convert_hf.py`), export to `.drokw`, deterministic math, Python reference |
| `runtime/` | `drok.js` (browser and Node) and `c/drok.c` (C99), bit-exact with the reference |
| `web/` | `loader.js` (install from chain), `canon.js` (retrieval, citations), `index.html` (page template) |
| `package/` | `doginals.py` (layouts, fee estimates, mock chains), `pack.py` (phase 1), `finalize.py` (phases 2 to 4) |
| `site/` | the drok.lol site: the inscribed page plus pass-through to dogex |
| `tools/` | `drok-install.mjs`, a command-line installer |
| `tests/` | format, bit-exact and end-to-end install tests with a mock chain and mock dogex |
| `canon/fixture/` | placeholder texts for tests only |

## Try it locally

Needs Python 3 with `torch` and `numpy`, Node 18+, and a C compiler (on Windows, use WSL for
the shell script, or run each line by hand). Generated files go to /tmp/drok-out.

```sh
sh tests/run_all.sh
node tests/mock_dogex.mjs /tmp/drok-out/mockchain-p2pkh_core 8811
# open http://127.0.0.1:8811/
```

The mock chain uses dummy signatures and fake funding. It is never broadcast.

## Release

1. On a machine with an NVIDIA GPU (Windows works), build Drok, Drok Lite and Drok Phone and
   pack phase 1 in one command:
   `python tools/build_models.py --work build/v1 --canon "canon/*.txt"` (see its header for what
   to install and what each step does; `--dry-run` prints the commands). It writes
   `build/v1/release/phase1/inscribe-job*.json` (command.dog `POST /v1/inscribe-jobs` bodies of
   up to 2,000 items), the item files, and `estimate.json`.
2. Or run the steps by hand: `model/convert_hf.py`, `model/prep_data.py`, `model/train.py`,
   `model/export.py`, then `package/pack.py --models models.json`.
3. After phase 1 is inscribed, save the job results and run
   `python package/finalize.py tables --release build/v1/release --ids phase1-job.json`.
4. After phase 2 is inscribed, run
   `python package/finalize.py manifest --release build/v1/release --ids phase1-job.json --ids phase2-job.json`.
5. After the manifest is inscribed, run
   `python package/finalize.py page --release build/v1/release --manifest-id <id>i0`.
6. Verify: `node tools/drok-install.mjs --manifest <id>i0 --sha256 <manifest sha256>`.

Nothing in this folder broadcasts a transaction or spends DOGE.
