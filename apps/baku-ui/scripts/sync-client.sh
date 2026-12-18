#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
repo="${BLOOD_REPO:-$HOME/work/blood}"
mkdir -p pkg target
stage=$(mktemp -d "$PWD/target/http.XXXXXX")
trap 'rm -rf "$stage"' EXIT
# Use the package manifests for the entire HTTP/TLS closure, including
# the retry scheduler and HTTP's verification dependencies.
rev="${BLOOD_UI_REV:-origin/main}"
libs=(diff verify schedule tls tlsio http)
git -C "$repo" archive "$rev" "${libs[@]/#/pkg/}" | tar xf - -C "$stage"
for lib in "${libs[@]}"; do
  rm -rf "pkg/$lib"
  mv "$stage/pkg/$lib" pkg/
done
