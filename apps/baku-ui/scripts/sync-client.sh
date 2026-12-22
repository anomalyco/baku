#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
repo="${BLOOD_REPO:-$HOME/work/blood}"
mkdir -p pkg target
stage=$(mktemp -d "$PWD/target/http.XXXXXX")
trap 'rm -rf "$stage"' EXIT
# Use the package manifests for the entire HTTP/TLS closure, including
# the retry scheduler and HTTP's verification dependencies.
if [[ -n "${BLOOD_UI_REV:-}" ]]; then
  rev="$BLOOD_UI_REV"
elif git -C "$repo" rev-parse --verify "origin/main^{commit}" >/dev/null 2>&1; then
  rev="origin/main"
else
  rev="HEAD"
fi
libs=(diff verify schedule tls http)
git -C "$repo" archive "$rev" "${libs[@]/#/pkg/}" | tar xf - -C "$stage"
for lib in "${libs[@]}"; do
  rm -rf "pkg/$lib"
  mv "$stage/pkg/$lib" pkg/
done
