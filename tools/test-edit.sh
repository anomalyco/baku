#!/usr/bin/env bash
# Native edit gates on a machine with the matching FFmpeg 8 SDK.
# BAKU_EDIT_FFMPEG=.../blender/lib/linux_x64/ffmpeg tools/test-edit.sh
set -euo pipefail
cd "$(dirname "$0")/.."

die() { echo "test-edit: $*" >&2; exit 1; }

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

if [ -z "${BAKU_EDIT_LIB_DIR:-}" ]; then
  export BAKU_EDIT_LIB_DIR="$PWD/build/edit-codecs"
  tools/build-edit-codecs.sh "$BAKU_EDIT_LIB_DIR"
fi
"$blood_bin" test --engine native --release blood/ba-frames blood/ba-edit
