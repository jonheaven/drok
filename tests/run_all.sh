#!/bin/sh
# Full local check: unit round trips, three-way bit-exact inference, pack, mock chain, install.
# Needs Python 3 with torch + numpy, Node 18+, and a C compiler. Nothing touches the network.
set -e
cd "$(dirname "$0")/.."
B=${DROK_BUILD:-build}
# Generated release and mock chains go outside the shared folder; they are rebuilt every run.
O=${DROK_OUT:-/tmp/drok-out}
rm -rf "$O" && mkdir -p "$O"
cc -O2 -std=c99 -ffp-contract=off -o /tmp/drok runtime/c/drok.c -lm
python3 tests/test_formats.py
python3 tests/test_bitexact.py --tok $B/tok.bin --weights $B/fixture.drokw --c /tmp/drok
python3 tests/test_bitexact.py --tok $B/tok.bin --weights $B/fixture-q3.drokw --c /tmp/drok
python3 tests/test_bitexact.py --tok $B/tok-b.bin --weights $B/fixture-b.drokw --c /tmp/drok
DROK_OUT=$O python3 tests/test_open_model.py
echo "== build script, end to end on the synthetic open model (tiny settings)"
python3 tools/build_models.py --work $O/v1-quick --smol-dir $O/smol-fixture-hf --quick --canon 'canon/fixture/*.txt' \
  --general-files 'canon/fixture/*.txt' --chat-files tests/fixture-chat.jsonl --tune-steps 10 --phone-steps 20 > $O/build-quick.log
python3 -c "import json,sys; m=json.load(open('$O/v1-quick/release/pieces.json'))['models']; ok=[x['key'] for x in m]==['drok','drok-lite','drok-phone'] and len({x['tokenizer'] for x in m})==1; print(('PASS' if ok else 'FAIL')+'  build script packs Drok, Drok Lite and Drok Phone with one shared tokenizer'); sys.exit(0 if ok else 1)"
python3 tests/test_bitexact.py --tok $B/smol-fixture-tok.bin --weights $B/smol-fixture.drokw --c /tmp/drok
python3 tests/test_bitexact.py --tok $B/smol-fixture-tok.bin --weights $B/phone-fixture.drokw --c /tmp/drok
python3 package/pack.py --models tests/fixture-models.json --canon 'canon/fixture/*.txt' \
  --out $O/release --name "Drok fixture" --version 0.0.1-test --golden-prompt "The rules of Drok" --runner /tmp/drok > /dev/null
for mode in p2pkh_core p2sh_doginals_js; do
  python3 tests/mock_release.py --release $O/release --chain $O/mockchain-$mode --mode $mode > /dev/null
  echo "== install from mock chain ($mode)"
  node tests/e2e_install.mjs $O/mockchain-$mode
done
