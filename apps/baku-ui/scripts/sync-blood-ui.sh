#!/usr/bin/env bash
# Sync upstream Blood pkg/ui packages from a local Blood checkout ($BLOOD_REPO).
set -euo pipefail
cd "$(dirname "$0")/.."
repo="${BLOOD_REPO:-$HOME/work/blood}"
if ! git -C "$repo" rev-parse --git-dir >/dev/null 2>&1; then
  echo "Set BLOOD_REPO to a local Blood checkout containing pkg/ui (default: $HOME/work/blood)." >&2
  exit 1
fi
if [[ -n "${BLOOD_UI_REV:-}" ]]; then
  rev="$BLOOD_UI_REV"
elif git -C "$repo" rev-parse --verify "origin/main^{commit}" >/dev/null 2>&1; then
  rev="origin/main"
else
  rev="HEAD"
fi
mkdir -p target
scripts/fixture.sh
stage="$(mktemp -d "$PWD/target/pkg.XXXXXX")"
trap 'rm -rf "$stage"' EXIT
# Resolve once so a concurrent fetch cannot mix package versions.
rev="$(git -C "$repo" rev-parse --verify "$rev^{commit}")"
git -C "$repo" archive "$rev" pkg/{abi,image,ui} | tar xf - -C "$stage"
# UiA11yNode has no string identifier slot. Unpack the app's AX metadata only
# at the native boundary; preserve the upstream numeric ids for routing.
(cd "$stage" && patch -p1 < "$OLDPWD/scripts/haunt.diff")
# Native builds scrub CPATH. Stage the optional SDK under the package's
# declared include root so the cache sees the same headers as Clang.
if [[ $OSTYPE == linux* ]]; then
  include="$stage/pkg/ui/linux/third_party"
  gpu="${WGPU_HOME:-$HOME/.local/opt/wgpu-29}"
  if [[ -d "$gpu/include/webgpu" ]]; then
    cp -R "$gpu/include/webgpu" "$include/"
  fi
  sdk="$PWD/target/sdk/usr/include"
  if [[ -d "$sdk" ]]; then
    cp -R "$sdk/." "$include/"
    sed -i 's|"linux/third_party", "mac"|"linux/third_party", "linux/third_party/harfbuzz", "linux/third_party/freetype2", "mac"|' "$stage/pkg/ui/package.blood"
  fi
fi
rm -rf pkg
mv "$stage/pkg" pkg
if [[ -f deps/engine/src/metal.blood ]]; then
  scripts/sync-blood-gpu.sh
else
  scripts/sync-blood-gpu.sh --portable
fi
BLOOD_REPO="$repo" BLOOD_UI_REV="$rev" scripts/sync-client.sh
scripts/blood load .
