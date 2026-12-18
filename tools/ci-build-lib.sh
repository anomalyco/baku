#!/usr/bin/env bash
# Builds the lib for a release (.github/workflows/release.yml) from pinned sources, and installs it
# into <install dir>:
# - Blender and its exact precompiled library gitlinks, from SHA-256-pinned mirror archives;
# - on Linux, Cycles' CUDA and OptiX kernels from the official build (fetch-cycles-kernels.sh).
# build-blender.sh is then called with explicit paths - the only build entry point, exactly as a
# local cold build calls it - and builds/installs, with ccache when CCACHE names it. A
# Python/GL/X11/Vulkan-free OpenUSD is built there through tools/build-usd-nopy.sh.
#
# The release plan hashes the complete recipe in .github/release/lib-recipe-key.sh.
#
# usage: tools/ci-build-lib.sh <install dir>
# BAKU_MIRROR_BASE overrides the versioned GitHub release URL for all Blender and
# OpenUSD archives. A replica must serve identical files; failed downloads are fatal.
# Environment: BA_CI_SRC (sources and build tree; default $RUNNER_TEMP/src), CCACHE, JOBS.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ $# -eq 1 ] || { echo "usage: $0 <install dir>" >&2; exit 2; }
install=$1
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
BLENDER_SRC_ROOT="$src" BLENDER_DIR="$src/blender" BLENDER_LIBDIR="" \
  BLENDER_BUILD_DIR="$src/build" BAKU_LIB_DIR="$install" \
  BAKU_PATCH="$repo/patches/blender-5.3-ba-lib.patch" \
  JOBS="${JOBS:-$(getconf _NPROCESSORS_ONLN)}" \
  "$here/build-blender.sh"

# Link the edit runtime on both Unix platforms while the pinned static
# archives still exist. The workflow caches the whole install, not the SDK.
BAKU_EDIT_FFMPEG="$libs/ffmpeg" "$here/build-edit-codecs.sh" "$install/edit"

# The tree CI uploads must be the tree the gate passed: the builder ran the fail-closed gate after
# install, and this run repeats it read-only against the prefix (BAKU_SCAN_ONLY=1 writes nothing).
# It is the same check a developer runs, so a prefix that changed after the build, or an install
# whose required libraries/ABI exports are not there, fails here instead of in the release gate.
BAKU_SCAN_ONLY=1 BAKU_LIB_DIR="$install" "$here/build-blender.sh"
