#!/usr/bin/env bash
# Builds the lib for a release (.github/workflows/release.yml) from pinned sources, and installs it
# into <install dir>:
# - Blender and its exact precompiled library gitlinks, from SHA-256-pinned mirror archives;
# - on Linux, Cycles' CUDA and OptiX kernels from the official build (fetch-cycles-kernels.sh).
# build-blender.sh is then called with explicit paths - the only build entry point, exactly as a
# local cold build calls it - and builds/installs, with ccache when CCACHE names it. A
# Python/GL/X11/Vulkan-free OpenUSD is built there through tools/build-usd-nopy.sh.
#
# BAKU_BUNDLE_CYCLES=1 also builds the standalone Cycles worker from the same unpacked
# Blender source and precompiled libraries (tools/build-cycles-sdk.sh and
# tools/build-cycles-worker.sh, which verifies the package with tools/pack-cycles-worker.sh)
# and installs it as <install dir>/cycles: ba-cycles-worker with its libraries, kernels and
# colour management, and no Python, Blender or libbaku. tools/release-build.sh and
# tools/release-build-lib.sh ship that directory as lib/cycles.
#
# The release plan hashes the complete recipe in .github/release/lib-recipe-key.sh.
#
# usage: tools/ci-build-lib.sh <install dir>
# BAKU_MIRROR_BASE overrides the versioned GitHub release URL for all Blender and
# OpenUSD archives. A replica must serve identical files; failed downloads are fatal.
# Environment: BA_CI_SRC (sources and build tree; default $RUNNER_TEMP/src), CCACHE, JOBS,
# BAKU_BUNDLE_CYCLES.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ $# -eq 1 ] || { echo "usage: $0 <install dir>" >&2; exit 2; }
install=$1
[ ! -e "$install/cycles" ] || { echo "Expected no $install/cycles" >&2; exit 1; }
src="${BA_CI_SRC:-${RUNNER_TEMP:?set BA_CI_SRC or RUNNER_TEMP}/src}"
case "$(uname -s)" in
  Darwin) platform=macos_arm64 ;;
  *) case "$(uname -m)" in
       aarch64) platform=linux_arm64 ;;
       *)       platform=linux_x64 ;;
     esac
esac
mkdir -p "$src"

echo "lib recipe key sha256 ${LIB_RECIPE_KEY:-not set (local build)}"
# Never reuse a prepared developer tree in a release. build-blender.sh installs both
# verified archives, including the codec SDK used below.
[ ! -e "$src/blender" ] || { echo "Expected a clean $src/blender" >&2; exit 1; }
libs="$src/blender/lib/$platform"

if [ "$platform" != macos_arm64 ]; then
  "$here/fetch-cycles-kernels.sh" "$src/blender-official"
  export PORTABLE_BLENDER_DIR="$src/blender-official"
fi

# The same entry point as a local cold build, with every path explicit: the source tree, the
# pinned dependency tree and the shim patch. build-blender.sh builds the Python/GL-free OpenUSD
# overlay through tools/build-usd-nopy.sh with LIBDIR_OVERLAY, BLENDER_LIBDIR and PATCHDIR under
# $src, so CI and a developer build cannot take different code paths or discover different trees.
repo="$(cd "$here/.." && pwd)"
jobs="${JOBS:-$(getconf _NPROCESSORS_ONLN)}"
BLENDER_SRC_ROOT="$src" BLENDER_DIR="$src/blender" BLENDER_LIBDIR="" \
  BLENDER_BUILD_DIR="$src/build" BAKU_LIB_DIR="$install" \
  BAKU_PATCH="$repo/patches/blender-5.3-ba-lib.patch" \
  JOBS="$jobs" \
  "$here/build-blender.sh"

# Link the edit runtime on both Unix platforms while the pinned static
# archives still exist. The workflow caches the whole install, not the SDK.
BAKU_EDIT_FFMPEG="$libs/ffmpeg" "$here/build-edit-codecs.sh" "$install/edit"

if [ "${BAKU_BUNDLE_CYCLES:-}" = 1 ]; then
  # libbaku is installed. Its shim patch and the worker's Cycles patch edit the same files,
  # so return the tree to stock Blender; build-cycles-sdk.sh then applies its own patch and
  # builds the Cycles archives in a second build tree, against the stock library tree.
  git -C "$src/blender" apply --reverse "$repo/patches/blender-5.3-ba-lib.patch"

  # The worker compiles the BLAKE3 C sources of the crate Cargo.lock pins. This runs before
  # the release installs a Rust toolchain, so fetch that one crate, by the lock's checksum.
  read -r blake3 checksum < <(awk '
    /^\[\[package\]\]/ { found = 0 }
    $0 == "name = \"blake3\"" { found = 1 }
    found && $1 == "version" { gsub(/"/, "", $3); version = $3 }
    found && $1 == "checksum" { gsub(/"/, "", $3); print version, $3; exit }' "$repo/Cargo.lock")
  [[ "$blake3" =~ ^[0-9]+(\.[0-9]+)*$ && "$checksum" =~ ^[0-9a-f]{64}$ ]] ||
    { echo "Cargo.lock pins no blake3 crate" >&2; exit 1; }
  curl -fsSL --retry 3 -o "$src/blake3.crate" "https://static.crates.io/crates/blake3/blake3-$blake3.crate"
  if command -v sha256sum > /dev/null; then
    digest=$(sha256sum "$src/blake3.crate")
  else
    digest=$(shasum -a 256 "$src/blake3.crate")
  fi
  [ "${digest%% *}" = "$checksum" ] || { echo "SHA-256 mismatch for blake3-$blake3.crate" >&2; exit 1; }
  mkdir -p "$src/cargo/registry/src/crates.io"
  tar -xzf "$src/blake3.crate" -C "$src/cargo/registry/src/crates.io"

  export BLENDER_SRC_ROOT="$src" BLENDER_DIR="$src/blender" BLENDER_LIBDIR="$libs"
  export BLENDER_BUILD_DIR="$src/build-cycles" BA_CYCLES_WORKER_OUT="$src/worker"
  JOBS="$jobs" "$here/build-cycles-sdk.sh"
  CARGO_HOME="$src/cargo" JOBS="$jobs" "$here/build-cycles-worker.sh" --full
  cp -R "$BA_CYCLES_WORKER_OUT/package" "$install/cycles"
  # The worker builder verified this exact closure, including the OIDN plugin.
  links=$(find "$install/cycles" -type l -print)
  [ -z "$links" ] || { echo "Unexpected symlinks: $links" >&2; exit 1; }
  diff -qr "$BA_CYCLES_WORKER_OUT/package" "$install/cycles"
  env -i "$install/cycles/ba-cycles-worker" --version --features
fi

# The tree CI uploads must be the tree the gate passed: the builder ran the fail-closed gate after
# install, and this run repeats it read-only against the prefix (BAKU_SCAN_ONLY=1 writes nothing).
# It is the same check a developer runs, so a prefix that changed after the build, or an install
# whose required libraries/ABI exports are not there, fails here instead of in the release gate.
BAKU_SCAN_ONLY=1 BAKU_LIB_DIR="$install" "$here/build-blender.sh"
