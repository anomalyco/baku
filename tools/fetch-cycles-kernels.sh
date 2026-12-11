#!/usr/bin/env bash
# Cycles' precompiled CUDA and OptiX kernels from the official Blender 5.3.0 Linux build, checked
# against the SHA-256 blender.org publishes for it, into <dir>/5.3/scripts/addons_core/cycles/lib:
# a PORTABLE_BLENDER_DIR for build-blender.sh, which builds no GPU kernels itself
# (WITH_CYCLES_CUDA_BINARIES=OFF) and fails without these.
#
# usage: tools/fetch-cycles-kernels.sh <dir>
set -euo pipefail

URL="https://download.blender.org/release/Blender5.3/blender-5.3.0-linux-x64.tar.xz"
SHA256="dacb8264197a3f7fda6001285a5a506fc97ee943881261c2c3bd63c882f22e05"
KERNELS="5.3/scripts/addons_core/cycles/lib"

[ $# -eq 1 ] || { echo "usage: $0 <dir>" >&2; exit 2; }
dir=$1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

curl -fsSL --retry 3 -o "$tmp/blender.tar.xz" "$URL"
echo "$SHA256  $tmp/blender.tar.xz" | sha256sum -c --quiet -
mkdir -p "$dir"
tar -xJf "$tmp/blender.tar.xz" -C "$dir" --strip-components=1 --wildcards \
  "*/$KERNELS/kernel_sm_*.cubin.zst" "*/$KERNELS/kernel_compute_*.ptx.zst" "*/$KERNELS/kernel_optix*.ptx.zst"
echo "Cycles kernels: $(find "$dir/$KERNELS" -type f | wc -l) files in $dir/$KERNELS"