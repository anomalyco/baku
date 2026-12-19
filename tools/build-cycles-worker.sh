#!/usr/bin/env bash
# Run after tools/build-blender.sh and cargo fetch --locked.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
out="${BA_CYCLES_WORKER_OUT:-$repo/build/ba-cycles-worker}"
src="${BLENDER_SRC_ROOT:-$HOME/src}"
export BLENDER_DIR="${BLENDER_DIR:-$src/blender}"
export BLENDER_BUILD_DIR="${BLENDER_BUILD_DIR:-$src/build-baku}"
export BAKU_LIB_DIR="${BAKU_LIB_DIR:-$HOME/opt/baku/lib}"
if [[ $(uname -s) == Darwin ]]; then
  platform=macos_arm64
  export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-13.3}"
else
  platform=linux_x64
fi
export BLENDER_LIBDIR="${BLENDER_LIBDIR:-$BLENDER_DIR/lib/$platform}"
cmake -S "$repo/native/ba-cycles-worker" -B "$out" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBLENDER_DIR="$BLENDER_DIR" -DBLENDER_BUILD_DIR="$BLENDER_BUILD_DIR" \
  -DBLENDER_LIBDIR="$BLENDER_LIBDIR" -DBAKU_LIB_DIR="$BAKU_LIB_DIR"
cmake --build "$out" --parallel "${JOBS:-4}"
bin="$out/package/ba-cycles-worker"
if [[ $platform == linux_x64 ]]; then
  deps="$(unset LD_LIBRARY_PATH; ldd "$bin")"
else
  deps="$(otool -L "$bin")"
fi
if grep -Ei 'libbaku|libpython|libbf_|not found' <<<"$deps"; then
  echo "Unexpected worker dependencies" >&2
  exit 1
fi
"$bin" --dump-node-registry > "$out/registry.json"
echo "$bin"
