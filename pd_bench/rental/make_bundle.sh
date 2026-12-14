#!/usr/bin/env bash
# Run on the dev box: packs everything the rental machine needs into one
# tarball (no git push needed). Upload it with scp, then on the rental box:
#   tar xzf pd_rental.tar.gz && cd pd_rental && bash pd_bench/rental/setup.sh && bash pd_bench/rental/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${1:-$PWD/pd_rental.tar.gz}
T=$(mktemp -d)
mkdir -p "$T/pd_rental"
# Our changes to SGLang, relative to the clean v1.0.0 tag (the branch base).
git diff v1.0.0 -- python/sglang > "$T/pd_rental/sglang-pd.patch"
git ls-files --others --exclude-standard python/sglang | while read -r f; do
  git diff --no-index /dev/null "$f" >> "$T/pd_rental/sglang-pd.patch" || true
done
rsync -a --exclude results --exclude local_env.sh --exclude __pycache__ pd_bench "$T/pd_rental/"
git rev-parse HEAD > "$T/pd_rental/BASE_COMMIT"
tar czf "$OUT" -C "$T" pd_rental
rm -rf "$T"
echo "wrote $OUT ($(du -h "$OUT" | cut -f1)); patch touches:"
tar xzf "$OUT" -O pd_rental/sglang-pd.patch | grep '^+++ ' | sed 's/^+++ b\//  /'
