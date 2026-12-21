#!/usr/bin/env bash
# Build only the Cycles 5.3 Release archives for build-cycles-worker.sh.
# Use a dedicated tree (BLENDER_SRC_ROOT, default ~/src/cycles-sdk). Pinned
# git checkouts of Blender, its vendor libdir and OptiX work offline too.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=${BLENDER_SRC_ROOT:-$HOME/src/cycles-sdk}
src=${BLENDER_DIR:-$root/blender}
build=${BLENDER_BUILD_DIR:-$root/build-cycles}
patch=$here/../patches/cycles-5.3-worker.patch
mirror=${BAKU_MIRROR_BASE:-https://github.com/anomalyco/baku-upstream-mirror/releases/download/v5.3.0-usd26.08}
args=()
case $(uname -s)-$(uname -m) in
  Darwin-arm64)
    platform=macos_arm64
    lib_commit=15fb54980d88e6e1a19ae050faf5fbbd1db6364c
    lib_digest=46ecb397d25d9229c38b23a19b5e582eb3a312f75a0d539df5481ff88c4d8b1d
    SDKROOT=$(xcrun --sdk macosx --show-sdk-path)
    export SDKROOT
    args+=(-DWITH_CYCLES_DEVICE_METAL=ON -DWITH_VULKAN_BACKEND=OFF)
    ;;
  Linux-x86_64)
    platform=linux_x64
    lib_commit=e92f1a54a92c774fbeb0cf51c4652bc510d9a50a
    lib_digest=9e5fab019a0b1635c4e65f624c66f18b8fcc28b4195608ed162f43a4bf38ea93
    args+=(-DWITH_CYCLES_DEVICE_CUDA=ON -DWITH_CYCLES_DEVICE_OPTIX=ON -DWITH_CUDA_DYNLOAD=ON
      -DWITH_CYCLES_DEVICE_HIP=ON -DWITH_CYCLES_DEVICE_HIPRT=OFF
      -DWITH_GHOST_WAYLAND=OFF -DWITH_GHOST_X11=OFF)
    ;;
  *) echo "Expected Linux x64 or macOS arm64" >&2; exit 2 ;;
esac
libs=${BLENDER_LIBDIR:-$src/lib/$platform}

sha256_of() {
  if command -v sha256sum >/dev/null; then
    sha256sum "$1" | cut -d ' ' -f 1
  else
    shasum -a 256 "$1" | cut -d ' ' -f 1
  fi
}

# The archives contain the pinned Git blobs with LFS pointers materialized. Only
# publish a complete tree; never overlay a partial extraction or a developer checkout.
install_tree() (
  local dir=$1 commit=$2 digest=$3 url=$4 tmp
  if [ -e "$dir/.git" ] && [ ! -f "$dir/.baku-sha256" ]; then
    [ "$(git -C "$dir" rev-parse HEAD)" = "$commit" ] || {
      echo "Expected $commit in $dir" >&2; exit 1
    }
    return
  fi
  if [ -f "$dir/.baku-sha256" ]; then
    [ "$(cat "$dir/.baku-sha256")" = "$digest" ] || {
      echo "Wrong archive in $dir; select a clean tree" >&2; exit 1
    }
    return
  fi
  mkdir -p "$(dirname "$dir")"
  if [ -d "$dir" ]; then rmdir "$dir"; fi
  tmp="$(mktemp -d "$dir.tmp.XXXXXXXX")"
  trap 'rm -rf "$tmp"' EXIT
  echo "Fetching $dir at $commit"
  curl -fsSL --retry 3 -o "$tmp/archive" "$url"
  [ "$(sha256_of "$tmp/archive")" = "$digest" ] || {
    echo "SHA-256 mismatch for $dir (expected $digest)" >&2; exit 1
  }
  mkdir "$tmp/tree"
  case "$url" in
    *.tar.gz) tar -xzf "$tmp/archive" -C "$tmp/tree" --strip-components=1 ;;
    *.tar.zst) zstd -dcq "$tmp/archive" | tar -xf - -C "$tmp/tree" ;;
    *) echo "Unsupported archive: $url" >&2; exit 1 ;;
  esac
  printf '%s\n' "$digest" > "$tmp/tree/.baku-sha256"
  mv "$tmp/tree" "$dir"
)

install_tree "$src" 02f0899d78e374b63e7181d9061e1f7ab03419cc \
  e6720e6c339b37b04746272176aaa5a73dfb3f70368705e817704ae402f3f195 "${mirror%/}/blender.tar.zst"
install_tree "$libs" "$lib_commit" "$lib_digest" "${mirror%/}/$platform.tar.zst"
if [[ $platform == linux_x64 ]]; then
  optix=${OPTIX_ROOT_DIR:-$root/optix-dev}
  rev=50021ea0af6d41609a97777ceebbdf1e1d34efe7
  install_tree "$optix" "$rev" 4edf6be8cef40b4f41c181ff181a033b996daf1d8c4206695e4da746137e6af1 \
    "https://github.com/NVIDIA/optix-dev/archive/$rev.tar.gz"
  args+=("-DOPTIX_ROOT_DIR:PATH=$optix")
  portable=${PORTABLE_BLENDER_DIR:-$root/blender-official}
  if [[ -z ${PORTABLE_BLENDER_DIR:-} && ! -f $portable/5.3/scripts/addons_core/cycles/lib/kernel_optix.ptx.zst ]]; then
    "$here/fetch-cycles-kernels.sh" "$portable"
  fi
elif [[ ! -e $libs/.git ]]; then
  # platform_apple.cmake checks for a populated submodule.
  mkdir "$libs/.git"
fi

if ! git -C "$src" apply --reverse --check "$patch" 2>/dev/null; then
  git -C "$src" apply --check "$patch"
  git -C "$src" apply "$patch"
fi
test -f "$src/intern/cycles/device/ba_external.h"
if [[ -n ${CCACHE:-} ]]; then
  args+=("-DCMAKE_C_COMPILER_LAUNCHER=$CCACHE" "-DCMAKE_CXX_COMPILER_LAUNCHER=$CCACHE")
fi
cmake -S "$src" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release "-DLIBDIR:PATH=$libs" \
  "-DCMAKE_PROJECT_Blender_INCLUDE:FILEPATH=$here/../native/ba-cycles-worker/CMakeLists.txt" \
  -DWITH_BLENDER=OFF -DWITH_CYCLES=ON -DWITH_CYCLES_STANDALONE=ON \
  -DWITH_CYCLES_STANDALONE_GUI=OFF -DWITH_CYCLES_HYDRA_RENDER_DELEGATE=OFF \
  -DWITH_HEADLESS=ON -DWITH_USD=OFF -DWITH_PYTHON=OFF -DWITH_CYCLES_OSL=ON \
  -DWITH_CYCLES_DEVICE_ONEAPI=OFF "${args[@]}"
cmake --build "$build" --parallel "${JOBS:-4}" --target ba-cycles-sdk
