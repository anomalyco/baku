#!/usr/bin/env bash
# Build the standalone Cycles worker and stage its relocatable package.
# Run after tools/build-cycles-sdk.sh and cargo fetch --locked.
#
# usage: tools/build-cycles-worker.sh [--slim|--full]
#   --slim  configure with -DBA_CYCLES_SLIM=ON (smaller CPU/OptiX package)
#   --full  configure with -DBA_CYCLES_SLIM=OFF (default full build)
#
# Environment overrides: BLENDER_SRC_ROOT, BLENDER_DIR, BLENDER_BUILD_DIR,
# BLENDER_LIBDIR, PORTABLE_BLENDER_DIR, BA_CYCLES_WORKER_OUT, JOBS (default 4),
# BA_CYCLES_SLIM (1/ON or 0/OFF when no flag is given).
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"

slim=OFF
if [[ "${BA_CYCLES_SLIM:-}" =~ ^(1|ON|on|TRUE|true|YES|yes)$ ]]; then
  slim=ON
fi
while [[ $# -gt 0 ]]; do
  case "$1" in
    --slim) slim=ON; shift ;;
    --full) slim=OFF; shift ;;
    -h|--help)
      sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

out="${BA_CYCLES_WORKER_OUT:-$repo/build/ba-cycles-worker}"
src="${BLENDER_SRC_ROOT:-$HOME/src/cycles-sdk}"
export BLENDER_DIR="${BLENDER_DIR:-$src/blender}"
export BLENDER_BUILD_DIR="${BLENDER_BUILD_DIR:-$src/build-cycles}"
export PORTABLE_BLENDER_DIR="${PORTABLE_BLENDER_DIR:-$src/blender-official}"
if [[ $(uname -s) == Darwin ]]; then
  platform=macos_arm64
  export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-13.3}"
else
  platform=linux_x64
fi
export BLENDER_LIBDIR="${BLENDER_LIBDIR:-$BLENDER_DIR/lib/$platform}"
jobs="${JOBS:-4}"
link=()
if [[ $platform == linux_x64 ]]; then
  # The worker names libatomic without using it. GCC as RHEL builds it records every named
  # library as needed (Debian's and Ubuntu's drop the unused ones), and not every Linux
  # installs libatomic: import only what the worker uses, whichever GCC links it.
  link=("-DCMAKE_EXE_LINKER_FLAGS=${LDFLAGS:+$LDFLAGS }-Wl,--as-needed")
fi

cmake -S "$repo/native/ba-cycles-worker" -B "$out" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBLENDER_DIR="$BLENDER_DIR" -DBLENDER_BUILD_DIR="$BLENDER_BUILD_DIR" \
  -DBLENDER_LIBDIR="$BLENDER_LIBDIR" -DPORTABLE_BLENDER_DIR="$PORTABLE_BLENDER_DIR" \
  -DBA_CYCLES_SLIM="$slim" ${link[@]+"${link[@]}"}
cmake --build "$out" --parallel "$jobs"

bin="$out/package/ba-cycles-worker"
if [[ ! -x "$bin" ]]; then
  echo "Worker was not staged: $bin" >&2
  exit 1
fi
# Verify the staged closure (recursive readelf/otool), forbidden deps and a
# clean-environment smoke test before returning the package.
# A minimal Rocky build host may only have the SDK's versioned interpreter.
# Keep it build-only and outside the package.
if ! command -v python3 >/dev/null 2>&1; then
  pybin=$(mktemp -d "$out/.verify.XXXXXXXX")
  trap 'rm -rf "$pybin"' EXIT
  ln -s "$BLENDER_LIBDIR/python/bin/python3.13" "$pybin/python3"
  export PATH="$pybin:$PATH"
fi
bash "$repo/tools/pack-cycles-worker.sh" --verify "$out/package"
(
  unset LD_LIBRARY_PATH DYLD_LIBRARY_PATH
  "$bin" --dump-node-registry > "$out/registry.json"
)
echo "$bin"
