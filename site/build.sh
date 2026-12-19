#!/bin/sh
# Build the drok.lol site: the root page is byte-for-byte the inscribed page (phase 4), so the
# site and the chain serve the same thing. /content/* is proxied to dogex, so the page's
# same-host source works at drok.lol. Every byte the page loads is still checked by hash.
#   sh site/build.sh build/release
set -e
cd "$(dirname "$0")/.."
REL=${1:-build/release}
mkdir -p site/public
cp "$REL/phase4/items/index.html" site/public/index.html
cp docs/SPEC.md site/public/spec.md
cp docs/PLAN.md site/public/plan.md
cp tools/drok-install.mjs site/public/drok-install.mjs
echo "site/public ready: index.html is the inscribed page ($(wc -c < site/public/index.html) bytes)"
