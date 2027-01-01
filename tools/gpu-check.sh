#!/usr/bin/env bash
# tools/gpu-check.sh: run the pure-Blood GPU package tests, the same on Linux and macOS.
# Every render of the check queues for ba's own GPU slots like any session's; the check
# holds no slot of its own. Stock Blender of the lib's version (BA_STOCK_BLENDER, else
# ~/opt/blender/blender) is the parity reference when present.
set -euo pipefail
cd "$(dirname "$0")/.."

die() { echo "gpu-check: $*" >&2; exit 1; }

# Blood compiler lookup matching tools/build-blood-host.sh.
blood_bin="${BLOOD:-${BA_BLOOD_BIN:-}}"
if [ -z "$blood_bin" ]; then
  pinned_blood_ver="$(sed -n 's/^version = "\(.*\)"/\1/p' tools/blood-toolchain.toml 2>/dev/null | sed -n '1p')"
  pinned_blood_ver="${pinned_blood_ver:-0.0.30}"
  if [ -x "$HOME/.local/share/blood-$pinned_blood_ver/blood" ]; then
    blood_bin="$HOME/.local/share/blood-$pinned_blood_ver/blood"
  elif [ -x "$HOME/.blood/toolchains/v$pinned_blood_ver/blood" ]; then
    blood_bin="$HOME/.blood/toolchains/v$pinned_blood_ver/blood"
  elif command -v blood >/dev/null 2>&1; then
    blood_bin="$(command -v blood)"
  elif [ -x "$HOME/.local/bin/blood" ]; then
    blood_bin="$HOME/.local/bin/blood"
  else
    die "blood compiler not found (set BLOOD / BA_BLOOD_BIN)"
  fi
fi
case "$blood_bin" in
  */*) ;;
  *) blood_bin="$(command -v "$blood_bin" 2>/dev/null || true)" ;;
esac
[[ -n "$blood_bin" && -x "$blood_bin" ]] || die "blood compiler is not executable: ${blood_bin:-${BLOOD:-blood}}"

stock=${BA_STOCK_BLENDER:-$HOME/opt/blender/blender}
if [ -x "$stock" ]; then
  export BA_STOCK_BLENDER=$stock
  echo "tools/gpu-check.sh: parity against $("$stock" --factory-startup -b --version 2>/dev/null | head -1)" >&2
else
  echo "tools/gpu-check.sh: no stock Blender at ${BA_STOCK_BLENDER:-$HOME/opt/blender/blender}: parity checks are left out (set BA_STOCK_BLENDER)" >&2
fi

packages=(
  blood/ba-bake-gpu
  blood/ba-remesh-gpu
  blood/ba-rigid-gpu
  blood/ba-fluid-gpu
  blood/ba-snow-gpu
  blood/ba-cloth-gpu
  blood/ba-hair-gpu
  blood/ba-geonodes-gpu
  blood/ba-eval-gpu
)
status=0
for package in "${packages[@]}"; do
  echo "tools/gpu-check.sh: $package" >&2
  "$blood_bin" test --engine native --release "$package" || status=1
done
exit $status
