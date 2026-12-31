#!/usr/bin/env bash
# Compile the Blood GPU compute programs to MSL and SPIR-V 1.5 and regenerate
# blood/ba-{bake,remesh,rigid}-gpu/shaders_gen.blood.
#
# Usage: tools/compile-blood-shaders.sh [--check] [--require-val]
#                                      [--pkg bake|remesh|rigid|all]
#                                      [--blood PATH]
#
# Options:
#   --check         Generate into a temp dir and diff against the checked-in
#                   shaders_gen.blood files; exit nonzero on drift.
#   --require-val   Fail when spirv-val is not available (otherwise validation is
#                   skipped when spirv-val is absent).
#   --pkg NAME      Only process bake, remesh, rigid, or all (default: all).
#   --blood PATH    Explicit Blood compiler path.
#
# Environment:
#   BLOOD / BA_BLOOD_BIN  Blood compiler executable (same lookup as
#                         tools/build-blood-host.sh).
#   SLANGC                Slang compiler executable (default: slangc on PATH;
#                         expected version 2026.24.2).
#   BLOOD_DB              Passed through unchanged when set.
#   TMPDIR                Parent directory for the temporary build directory.
set -euo pipefail
export LC_ALL=C

die() { echo "compile-blood-shaders: $*" >&2; exit 1; }

usage() {
  awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"
}

check=0
require_val=0
pkg_filter="all"
blood_bin=""
slangc=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check)
      check=1
      shift
      ;;
    --require-val)
      require_val=1
      shift
      ;;
    --pkg)
      [[ $# -ge 2 ]] || die "--pkg requires bake|remesh|rigid|all"
      pkg_filter="$2"
      shift 2
      ;;
    --pkg=*)
      pkg_filter="${1#*=}"
      shift
      ;;
    --blood)
      [[ $# -ge 2 ]] || die "--blood requires an executable path"
      blood_bin="$2"
      shift 2
      ;;
    --blood=*)
      blood_bin="${1#*=}"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown option: $1 (see --help)"
      ;;
  esac
done

case "$pkg_filter" in
  all|bake|remesh|rigid) ;;
  *) die "invalid --pkg: $pkg_filter (expected bake, remesh, rigid, or all)" ;;
esac

abs_file() {
  local d
  d="$(cd "$(dirname "$1")" && pwd)"
  printf "%s/%s\n" "$d" "$(basename "$1")"
}

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
os="$(uname -s)"

if [[ -n "${BLOOD_DB:-}" && "$BLOOD_DB" != /* ]]; then
  db_dir="$(dirname "$BLOOD_DB")"
  if [[ -d "$db_dir" ]]; then
    BLOOD_DB="$(cd "$db_dir" && pwd)/$(basename "$BLOOD_DB")"
  else
    BLOOD_DB="$PWD/$BLOOD_DB"
  fi
  export BLOOD_DB
fi

# Blood compiler lookup matching tools/build-blood-host.sh.
if [[ -z "$blood_bin" ]]; then
  blood_bin="${BLOOD:-${BA_BLOOD_BIN:-}}"
fi
if [[ -z "$blood_bin" ]]; then
  pinned_blood_ver="$(sed -n 's/^version = "\(.*\)"/\1/p' "$repo_root/tools/blood-toolchain.toml" 2>/dev/null | sed -n '1p')"
  pinned_blood_ver="${pinned_blood_ver:-0.0.28}"
  if [[ -x "$HOME/.local/share/blood-$pinned_blood_ver/blood" ]]; then
    blood_bin="$HOME/.local/share/blood-$pinned_blood_ver/blood"
  elif [[ -x "$HOME/.blood/toolchains/v$pinned_blood_ver/blood" ]]; then
    blood_bin="$HOME/.blood/toolchains/v$pinned_blood_ver/blood"
  elif command -v blood >/dev/null 2>&1; then
    blood_bin="$(command -v blood)"
  elif [[ -x "$HOME/.local/bin/blood" ]]; then
    blood_bin="$HOME/.local/bin/blood"
  else
    die "blood compiler not found (set BLOOD / BA_BLOOD_BIN or put blood on PATH)"
  fi
fi
[[ -x "$blood_bin" ]] || die "blood compiler is not executable: $blood_bin"
blood_bin="$(abs_file "$blood_bin")"

# Slang compiler lookup (SLANGC / PATH); expected version 2026.24.2.
expected_slang_ver="2026.24.2"
if [[ -z "$slangc" ]]; then
  slangc="${SLANGC:-}"
fi
if [[ -z "$slangc" ]]; then
  if command -v slangc >/dev/null 2>&1; then
    slangc="$(command -v slangc)"
  fi
fi
if [[ -z "$slangc" ]]; then
  die "slangc not found (set SLANGC or put slangc on PATH; expected version $expected_slang_ver)"
fi
case "$slangc" in
  */*) ;;
  *) slangc="$(command -v "$slangc" 2>/dev/null || true)" ;;
esac
[[ -n "$slangc" && -x "$slangc" ]] || die "slangc is not executable: ${SLANGC:-slangc}"
slangc="$(abs_file "$slangc")"

ver_raw="$("$slangc" -v 2>&1 || true)"
slang_ver="$(printf '%s\n' "$ver_raw" | sed -n '1{s/\r$//;s/^[[:space:]]*//;s/[[:space:]]*$//;p;}')"
[[ -n "$slang_ver" ]] || die "could not determine slangc version from: $slangc -v"
if [[ "$slang_ver" != "$expected_slang_ver" ]]; then
  echo "compile-blood-shaders: warning: slangc version $slang_ver (expected $expected_slang_ver)" >&2
fi

spirv_val=""
if command -v spirv-val >/dev/null 2>&1; then
  spirv_val="$(command -v spirv-val)"
fi
if [[ "$require_val" -eq 1 && -z "$spirv_val" ]]; then
  die "spirv-val not found (required by --require-val)"
fi
if [[ -n "$spirv_val" ]]; then
  case "$spirv_val" in
    */*) spirv_val="$(abs_file "$spirv_val")" ;;
  esac
fi

metal_ok=0
if [[ "$os" == "Darwin" ]] && command -v xcrun >/dev/null 2>&1 && xcrun -f metal >/dev/null 2>&1; then
  metal_ok=1
fi

tmp_base="${TMPDIR:-/tmp}"
tmp_base="${tmp_base%/}"
[[ -n "$tmp_base" ]] || tmp_base="/tmp"
tmp="$(mktemp -d "$tmp_base/ba-compile-shaders.XXXXXX")"
case "$tmp" in
  /*) ;;
  *) tmp="$(cd "$tmp" && pwd)" ;;
esac
tmp_dst=""
cleanup() {
  rm -rf "$tmp"
  if [[ -n "${tmp_dst:-}" ]]; then
    rm -f "$tmp_dst"
  fi
}
trap cleanup EXIT

slang_dir="$tmp/slang"
build_dir="$tmp/build"
gen_dir="$tmp/gen"
mkdir -p "$slang_dir" "$build_dir" "$gen_dir"

# The test emits <pkg>__<kernel>.slang and <pkg>__<kernel>.hash into
# BAKU_EMIT_SLANG_DIR. BLOOD_DB (when set) is inherited unchanged.
(
  cd "$repo_root"
  BAKU_EMIT_SLANG_DIR="$slang_dir" "$blood_bin" --no-color test blood/ba-gpu/gpu_tests.blood -k "shader_sources"
)

find_emitted() {
  local pkg="$1" kernel="$2" ext="$3"
  local matches=()
  local f
  while IFS= read -r f; do
    matches+=("$f")
  done < <(find "$slang_dir" -type f -name "*__${kernel}.${ext}" | sort)
  if [[ ${#matches[@]} -eq 0 ]]; then
    while IFS= read -r f; do
      matches+=("$f")
    done < <(find "$slang_dir" -type f -name "${kernel}.${ext}" | sort)
  fi
  if [[ ${#matches[@]} -eq 0 ]]; then
    die "missing emitted ${pkg}__${kernel}.${ext} in $slang_dir (shader_sources did not emit it)"
  fi
  if [[ ${#matches[@]} -gt 1 ]]; then
    die "multiple emitted files for ${pkg}__${kernel}.${ext}: ${matches[*]}"
  fi
  printf '%s\n' "${matches[0]}"
}

# Emit a standard double-quoted Blood string literal: escapes backslash, quote,
# dollar (Blood interpolation), and control whitespace; preserves trailing newline.
encode_blood_string() {
  local file="$1"
  local trailing=0
  if [[ -s "$file" ]]; then
    if [[ "$(tail -c 1 "$file" | od -An -tu1 | tr -d ' \t\r\n')" == "10" ]]; then
      trailing=1
    fi
  fi
  awk -v trailing="$trailing" '
    BEGIN { printf "\"" }
    {
      if (NR > 1) printf "\\n"
      line = $0
      n = length(line)
      for (i = 1; i <= n; i++) {
        c = substr(line, i, 1)
        if (c == "\\") printf "\\\\"
        else if (c == "\"") printf "\\\""
        else if (c == "$") printf "$$"
        else if (c == "\t") printf "\\t"
        else if (c == "\r") printf "\\r"
        else printf "%s", c
      }
    }
    END {
      if (trailing == 1) printf "\\n"
      printf "\""
    }
  ' "$file"
}

targets=()

emit_pkg() {
  local pkg="$1" namespace="$2" rel_out="$3"
  shift 3
  local out="$gen_dir/$rel_out"
  local kernels=("$@")
  mkdir -p "$(dirname "$out")"
  {
    printf '// Generated by tools/compile-blood-shaders.sh (slangc %s). Do not edit by hand.\n\n' "$slang_ver"
    printf 'namespace %s\n\n' "$namespace"
  } > "$out"

  local kernel name slang hash_file hash msl spv air b64
  for kernel in "${kernels[@]}"; do
    name="$(printf '%s' "$kernel" | tr '[:lower:]' '[:upper:]')"
    slang="$(find_emitted "$pkg" "$kernel" slang)"
    hash_file="$(find_emitted "$pkg" "$kernel" hash)"

    hash="$(tr -d ' \t\r\n' < "$hash_file")"
    if ! [[ "$hash" =~ ^[0-9a-fA-F]{64}$ ]]; then
      die "invalid hash for $pkg/$kernel in $hash_file: '$hash' (expected 64 hex chars)"
    fi

    msl="$build_dir/${pkg}__${kernel}.metal"
    air="$build_dir/${pkg}__${kernel}.air"
    spv="$build_dir/${pkg}__${kernel}.spv"

    # -line-directive-mode none keeps MSL free of temporary source paths so the
    # checked-in generated string is deterministic.
    (
      cd "$slang_dir"
      "$slangc" "${slang##*/}" -line-directive-mode none -g0 -O2 -Wno-56005 -entry cs_main -target metal -o "$msl"
    )
    [[ -s "$msl" ]] || die "slangc produced no MSL for $pkg/$kernel"

    if [[ "$metal_ok" -eq 1 ]]; then
      xcrun metal -std=metal3.2 -fno-fast-math -ffp-contract=off -c "$msl" -o "$air"
    fi

    (
      cd "$slang_dir"
      "$slangc" "${slang##*/}" -line-directive-mode none -g0 -O2 -entry cs_main -target spirv -profile spirv_1_5 -o "$spv"
    )
    [[ -s "$spv" ]] || die "slangc produced no SPIR-V for $pkg/$kernel"

    if [[ -n "$spirv_val" ]]; then
      "$spirv_val" --target-env vulkan1.3 "$spv"
    fi

    b64="$(base64 < "$spv" | tr -d '\r\n')"
    [[ -n "$b64" ]] || die "failed to base64-encode SPIR-V for $pkg/$kernel"

    {
      printf 'pub const HASH_%s: str = "%s"\n' "$name" "$hash"
      printf 'pub const MSL_%s: str = ' "$name"
      encode_blood_string "$msl"
      printf '\n'
      printf 'pub const SPV_%s_B64: str = "%s"\n\n' "$name" "$b64"
    } >> "$out"
  done

  targets+=("$rel_out")
}

case "$pkg_filter" in
  all|bake)
    emit_pkg bake ba_bake_gpu blood/ba-bake-gpu/shaders_gen.blood bake pad
    ;;
esac
case "$pkg_filter" in
  all|remesh)
    emit_pkg remesh ba_remesh_gpu blood/ba-remesh-gpu/shaders_gen.blood extract
    ;;
esac
case "$pkg_filter" in
  all|rigid)
    emit_pkg rigid ba_rigid_gpu blood/ba-rigid-gpu/shaders_gen.blood clear predict gather_prim gather_full project record
    ;;
esac

if [[ "$check" -eq 1 ]]; then
  status=0
  for rel in "${targets[@]}"; do
    gen="$gen_dir/$rel"
    checked="$repo_root/$rel"
    if [[ ! -f "$checked" ]]; then
      echo "compile-blood-shaders: missing checked-in $rel" >&2
      status=1
      continue
    fi
    if ! diff -u "$checked" "$gen"; then
      echo "compile-blood-shaders: $rel is out of date; run tools/compile-blood-shaders.sh" >&2
      status=1
    fi
  done
  exit "$status"
fi

for rel in "${targets[@]}"; do
  dst="$repo_root/$rel"
  mkdir -p "$(dirname "$dst")"
  tmp_dst="$dst.tmp.$$"
  cp "$gen_dir/$rel" "$tmp_dst"
  mv -f "$tmp_dst" "$dst"
  tmp_dst=""
done

echo "compile-blood-shaders: updated ${targets[*]}" >&2
