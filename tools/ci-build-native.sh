#!/usr/bin/env bash
# Usage: tools/ci-build-native.sh <prefix>. Cache <prefix>/lib, not the SDK.
# BA_CI_SRC selects fresh CI inputs; local builds may reuse BLENDER_SRC_ROOT.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
[[ $# == 1 && -n $1 ]] || { echo "usage: $0 <prefix>" >&2; exit 2; }
mkdir -p "$1"
prefix=$(cd "$1" && pwd)
if [[ -e $prefix/lib || -L $prefix/lib ]]; then
  echo "Expected a fresh $prefix/lib" >&2
  exit 1
fi
if [[ -n ${BA_CI_SRC:-} ]]; then
  [[ ! -e $BA_CI_SRC ]] || rmdir "$BA_CI_SRC"
  export BLENDER_SRC_ROOT=$BA_CI_SRC
  unset BLENDER_DIR BLENDER_BUILD_DIR BLENDER_LIBDIR PORTABLE_BLENDER_DIR OPTIX_ROOT_DIR
fi
root=${BLENDER_SRC_ROOT:-$HOME/src/cycles-sdk}
export BA_CYCLES_WORKER_OUT=$root/worker
platform=linux_x64
if [[ $(uname -s) == Darwin ]]; then platform=macos_arm64; fi
libs=${BLENDER_LIBDIR:-${BLENDER_DIR:-$root/blender}/lib/$platform}
stage=$(mktemp -d "$prefix/.native.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT

# The worker builds the same C BLAKE3 sources as the locked Rust dependency.
(cd "$here/.." && cargo fetch --locked --target "$(rustc -vV | sed -n 's/^host: //p')")
"$here/build-cycles-sdk.sh"
"$here/build-cycles-worker.sh" --full
cp -R "$BA_CYCLES_WORKER_OUT/package" "$stage/cycles"
BAKU_EDIT_FFMPEG="$libs/ffmpeg" "$here/build-edit-codecs.sh" "$stage/edit"
links=$(find "$stage" -type l -print)
[[ -z $links ]] || { echo "Unexpected symlinks: $links" >&2; exit 1; }
# The worker builder verified this exact closure, including the OIDN plugin.
diff -qr "$BA_CYCLES_WORKER_OUT/package" "$stage/cycles"
env -i "$stage/cycles/ba-cycles-worker" --version --features
chmod 755 "$stage"
mv "$stage" "$prefix/lib"
