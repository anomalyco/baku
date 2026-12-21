#!/usr/bin/env bash
# Run on Ubuntu in plan, before any repository build code runs. Hash the workflow itself
# so the image digest, runner OSes, GCC/MSVC majors and build flags cannot drift from the
# key. The builders pin Blender (including its dependency revisions), USD and kernels.
. "$(dirname "$0")/lib.sh"
case "$1" in linux-x64 | darwin-arm64 | windows-x64) ;; *) die "Unknown lib platform" ;; esac
export LC_ALL=C
{
  printf 'libbaku-v1 %s\n' "$1"
  sha256 .github/workflows/release.yml .github/release/lib-recipe-key.sh .github/release/lib-cache.sh \
    tools/build-blender.sh tools/build-blender.ps1 tools/build-usd-nopy.sh tools/build-usd-nopy.ps1 \
    tools/fetch-cycles-kernels.sh tools/ci-build-lib.sh tools/msvc.ps1 \
    tools/build-edit-codecs.sh crates/ba-edit/src/codec/sys.rs \
    tools/build-cycles-sdk.sh tools/build-cycles-sdk.ps1 tools/build-cycles-worker.sh \
    tools/build-cycles-worker.ps1 tools/pack-cycles-worker.sh
  # The Cycles worker in the lib compiles the BLAKE3 crate that Cargo.lock pins.
  grep -x -A 3 'name = "blake3"' Cargo.lock
  # Include paths as well as bytes, with no shell splitting of file names.
  find patches native/ba-cycles-worker ! -type d -print0 | sort -z | while IFS= read -r -d '' file; do
    [ -f "$file" ] && [ ! -L "$file" ] || die "Expected a regular recipe file"
    sha256 "$file"
  done
} | sha256 | cut -c1-64
