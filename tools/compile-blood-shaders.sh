#!/usr/bin/env bash
# Compile the Blood GPU compute programs to MSL and SPIR-V 1.5 and regenerate
# all checked-in shader tables:
#   bake, remesh, rigid  -> blood/ba-{bake,remesh,rigid}-gpu/shaders_gen.blood
#   fluid                -> blood/ba-fluid-gpu/src/gen/gen_<group>.blood + gen_index.blood
#   snow                 -> blood/ba-snow-gpu/shaders_gen_<group>.blood + revision_gen.blood
#   cloth, hair          -> blood/ba-{cloth,hair}-gpu/shaders_gen*.blood
#   geonodes, eval       -> blood/ba-{geonodes,eval}-gpu/shaders_gen.blood
#   edit                 -> blood/ba-edit/shaders_gen.blood
#   core                 -> blood/ba-core/preview_raster/shaders_gen.blood
#
# Each kernel is stored as a deterministic, checksummed, raw zstd-compressed
# `[u8; N]` byte literal (`MSL_<K>_ZST` and `SPV_<K>_ZST`) encoded via Blood's
# built-in `std.compress.zstd` (zero external compressor dependency).
#
# Usage: tools/compile-blood-shaders.sh [--check] [--require-val]
#                                       [--pkg NAME[,NAME...]] [--group NAME]
#                                       [--jobs N] [--blood PATH] [--frozen]
#                                       [--slang-dir DIR] [--keep-errors DIR]
#
# Options:
#   --check             Generate into a temp dir and diff against the checked-in
#                       generated files; exit nonzero on drift or stale outputs.
#   --require-val       Fail when spirv-val is not available (otherwise validation
#                       is skipped when spirv-val is absent).
#   --pkg NAME          Packages to process: bake, remesh, rigid, fluid, snow,
#                       cloth, hair, geonodes, eval, edit, core, or all
#                       (default: all).
#                       Repeatable and/or comma-separated.
#   --group NAME        Restrict groups for fluid, snow, cloth, or hair. For snow
#                       NAME is core, layout, mesh, refine, air, couple, revision,
#                       or all. For fluid NAME is forwarded to the emission test
#                       (or filters --slang-dir). For cloth/hair NAME filters the
#                       emitted manifest groups.
#   --jobs N            Parallel slangc workers (default: CPU count).
#   --blood PATH        Explicit Blood compiler path.
#   --frozen            Pass --frozen to Blood emission tests where supported
#                       (fluid always uses --frozen).
#   --slang-dir DIR     Compile an already-emitted Slang directory instead of
#                       running shader_sources emission tests. Every emitted
#                       .slang is verified against its .hash sidecar (BLAKE3 of
#                       the .slang contents, computed via the Blood compiler).
#   --keep-errors DIR   Copy failed compile logs and .slang sources into DIR.
#   -h, --help          Show this help.
#
# Environment:
#   BLOOD / BA_BLOOD_BIN  Blood compiler executable (same lookup as
#                         tools/build-blood-host.sh; fallback version 0.0.30).
#   SLANGC                Slang compiler executable (default: slangc on PATH;
#                         expected version 2026.24.2).
#   SPIRV_VAL             spirv-val executable (default: spirv-val on PATH).
#   BLOOD_DB              Passed through unchanged when set.
#   TMPDIR                Parent directory for temporary build files.
set -euo pipefail
export LC_ALL=C

die() { echo "compile-blood-shaders: $*" >&2; exit 1; }

usage() {
  awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"
}

check=0
require_val=0
frozen=0
group_filter=""
blood_bin=""
slangc=""
spirv_val="${SPIRV_VAL:-}"
jobs=""
keep_err_dir=""
slang_dir_arg=""
pkg_bake=0
pkg_remesh=0
pkg_rigid=0
pkg_fluid=0
pkg_snow=0
pkg_cloth=0
pkg_hair=0
pkg_geonodes=0
pkg_eval=0
pkg_edit=0
pkg_core=0

set_all_pkgs() {
  pkg_bake=1
  pkg_remesh=1
  pkg_rigid=1
  pkg_fluid=1
  pkg_snow=1
  pkg_cloth=1
  pkg_hair=1
  pkg_geonodes=1
  pkg_eval=1
  pkg_edit=1
  pkg_core=1
}

add_pkg_token() {
  local tok="$1"
  case "$tok" in
    all) set_all_pkgs ;;
    bake) pkg_bake=1 ;;
    remesh) pkg_remesh=1 ;;
    rigid) pkg_rigid=1 ;;
    fluid) pkg_fluid=1 ;;
    snow) pkg_snow=1 ;;
    cloth) pkg_cloth=1 ;;
    hair) pkg_hair=1 ;;
    geonodes) pkg_geonodes=1 ;;
    eval) pkg_eval=1 ;;
    edit) pkg_edit=1 ;;
    core) pkg_core=1 ;;
    *)
      die "invalid --pkg: $tok (expected bake, remesh, rigid, fluid, snow, cloth, hair, geonodes, eval, edit, core, or all)"
      ;;
  esac
}

parse_pkg_arg() {
  local rest="$1"
  local tok=""
  [[ -n "$rest" ]] || die "--pkg requires a package name"
  while :; do
    case "$rest" in
      *,*)
        tok="${rest%%,*}"
        rest="${rest#*,}"
        ;;
      *)
        tok="$rest"
        rest=""
        ;;
    esac
    [[ -n "$tok" ]] || die "invalid empty --pkg entry in: $1"
    add_pkg_token "$tok"
    [[ -n "$rest" ]] || break
  done
}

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
    --frozen)
      frozen=1
      shift
      ;;
    --pkg)
      [[ $# -ge 2 ]] || die "--pkg requires a package name"
      parse_pkg_arg "$2"
      shift 2
      ;;
    --pkg=*)
      parse_pkg_arg "${1#*=}"
      shift
      ;;
    --group)
      [[ $# -ge 2 ]] || die "--group requires a name"
      group_filter="$2"
      shift 2
      ;;
    --group=*)
      group_filter="${1#*=}"
      shift
      ;;
    --jobs)
      [[ $# -ge 2 ]] || die "--jobs requires a positive integer"
      jobs="$2"
      shift 2
      ;;
    --jobs=*)
      jobs="${1#*=}"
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
    --slang-dir)
      [[ $# -ge 2 ]] || die "--slang-dir requires a directory"
      slang_dir_arg="$2"
      shift 2
      ;;
    --slang-dir=*)
      slang_dir_arg="${1#*=}"
      shift
      ;;
    --keep-errors)
      [[ $# -ge 2 ]] || die "--keep-errors requires a directory"
      keep_err_dir="$2"
      shift 2
      ;;
    --keep-errors=*)
      keep_err_dir="${1#*=}"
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

if [[ "$pkg_bake" -eq 0 && "$pkg_remesh" -eq 0 && "$pkg_rigid" -eq 0 \
      && "$pkg_fluid" -eq 0 && "$pkg_snow" -eq 0 && "$pkg_cloth" -eq 0 \
      && "$pkg_hair" -eq 0 && "$pkg_geonodes" -eq 0 && "$pkg_eval" -eq 0 \
      && "$pkg_edit" -eq 0 && "$pkg_core" -eq 0 ]]; then
  set_all_pkgs
fi

if [[ -n "$group_filter" ]]; then
  if [[ "$pkg_bake" -eq 1 || "$pkg_remesh" -eq 1 || "$pkg_rigid" -eq 1 \
        || "$pkg_geonodes" -eq 1 || "$pkg_eval" -eq 1 \
        || "$pkg_edit" -eq 1 || "$pkg_core" -eq 1 ]]; then
    die "--group is only supported for fluid, snow, cloth, and hair packages"
  fi
  if [[ "$group_filter" == "all" ]]; then
    group_filter=""
  fi
fi

if [[ -n "$slang_dir_arg" && ! -d "$slang_dir_arg" ]]; then
  die "--slang-dir is not a directory: $slang_dir_arg"
fi

abs_file() {
  local d
  d="$(cd "$(dirname "$1")" && pwd)"
  printf "%s/%s\n" "$d" "$(basename "$1")"
}

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
os="$(uname -s)"

if [[ -z "$jobs" ]]; then
  if command -v nproc >/dev/null 2>&1; then
    jobs="$(nproc 2>/dev/null || true)"
  fi
  if [[ -z "$jobs" ]] && command -v sysctl >/dev/null 2>&1; then
    jobs="$(sysctl -n hw.ncpu 2>/dev/null || true)"
  fi
  if [[ -z "$jobs" ]]; then
    jobs=4
  fi
fi
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || die "invalid --jobs: $jobs (must be a positive integer)"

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
  pinned_blood_ver="${pinned_blood_ver:-0.0.30}"
  if [[ -x "$HOME/.local/share/blood-$pinned_blood_ver/blood" ]]; then
    blood_bin="$HOME/.local/share/blood-$pinned_blood_ver/blood"
  elif [[ -x "$HOME/.blood/toolchains/v$pinned_blood_ver/blood" ]]; then
    blood_bin="$HOME/.blood/toolchains/v$pinned_blood_ver/blood"
  elif command -v blood >/dev/null 2>&1; then
    blood_bin="$(command -v blood)"
  elif [[ -x "$HOME/.local/bin/blood" ]]; then
    blood_bin="$HOME/.local/bin/blood"
  else
    die "blood compiler not found (set BLOOD / BA_BLOOD_BIN or pass --blood)"
  fi
fi
case "$blood_bin" in
  */*) ;;
  *) blood_bin="$(command -v "$blood_bin" 2>/dev/null || true)" ;;
esac
[[ -n "$blood_bin" && -x "$blood_bin" ]] || die "blood compiler is not executable: ${blood_bin:-${BLOOD:-blood}}"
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

if [[ -z "$spirv_val" ]] && command -v spirv-val >/dev/null 2>&1; then
  spirv_val="$(command -v spirv-val)"
fi
if [[ "$require_val" -eq 1 && -z "$spirv_val" ]]; then
  die "spirv-val not found (required by --require-val)"
fi
if [[ -n "$spirv_val" ]]; then
  case "$spirv_val" in
    */*) ;;
    *) spirv_val="$(command -v "$spirv_val" 2>/dev/null || true)" ;;
  esac
  [[ -n "$spirv_val" && -x "$spirv_val" ]] || die "spirv-val is not executable: ${SPIRV_VAL:-spirv-val}"
  spirv_val="$(abs_file "$spirv_val")"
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
case "$tmp" in
  *$'\t'*|*$'\n'*|*$'\r'*) die "unsupported control character in TMPDIR path: $tmp" ;;
esac

if [[ -n "$slang_dir_arg" ]]; then
  slang_dir="$(cd "$slang_dir_arg" && pwd)"
  fluid_slang_dir="$slang_dir"
  core_slang_dir="$slang_dir"
else
  slang_dir="$tmp/slang"
  mkdir -p "$slang_dir"
  fluid_slang_dir="$tmp/slang_fluid"
  mkdir -p "$fluid_slang_dir"
  core_slang_dir="$tmp/slang_core"
  mkdir -p "$core_slang_dir"
fi
build_dir="$tmp/build"
gen_dir="$tmp/gen"
canon_dir="$tmp/canon"
mkdir -p "$build_dir" "$gen_dir" "$canon_dir"

failed_list="$tmp/failed.txt"
: > "$failed_list"
stale_status=0
targets=()
pkg_bases=()
pkg_kernels=()
job_pids=()
job_keys=()
fluid_knames=()
ch_all_groups=()
ch_all_kernels=()
ch_groups=()
ch_kernels=()
ch_order=()
current_hash_list=""

frozen_arg=""
if [[ "$frozen" -eq 1 ]]; then
  frozen_arg="--frozen"
fi

# Compress compiled MSL and SPIR-V binaries into deterministic, checksummed
# zstd frames using Blood's built-in std.compress.zstd (zero external tool
# dependency, byte-identical across OSes for the pinned Blood toolchain) and
# emit `HASH_<K>`, `MSL_<K>_ZST`, and `SPV_<K>_ZST` Blood fragments.
shader_enc_bin=""
ensure_shader_encoder() {
  if [[ -n "$shader_enc_bin" && -x "$shader_enc_bin" ]]; then
    return 0
  fi
  local enc_dir="$tmp/enc_pkg"
  mkdir -p "$enc_dir"
  cat > "$enc_dir/package.blood" <<'BLOOD'
Package {
    name: "ba_shader_zst_enc"
    version: "0.1.0"
    entry: "ba_shader_zst_enc.main"
    caps: [.Env, .Fs, .Stdio]
}
BLOOD
  cat > "$enc_dir/main.blood" <<'BLOOD'
namespace ba_shader_zst_enc

priv fn hex_lower(nibble: u8) -> u8 {
    if nibble < 10u8 { 48u8 + nibble } else { 87u8 + nibble }
}

priv fn push_byte_lit(mut out: std.bytes.Bytes, data: [u8]) {
    out.push_byte(98u8)
    out.push_byte(34u8)
    for b in data {
        if b >= 32u8 && b <= 126u8 && b != 34u8 && b != 92u8 && b != 36u8 {
            out.push_byte(b)
        } else {
            out.push_byte(92u8)
            out.push_byte(120u8)
            out.push_byte(hex_lower(b >> 4u8))
            out.push_byte(hex_lower(b & 15u8))
        }
    }
    out.push_byte(34u8)
}

priv fn compress_verified(raw: [u8], mut scratch: std.compress.zstd.CompressScratch, mut zst: Vec<u8>) -> bool {
    zst.clear()
    let opts = std.compress.zstd.EncodeOptions {
        window_log: 17u64
        checksum: true
        content_size: .Some(raw.len())
    }
    let _ = std.compress.zstd.compress_options_with_scratch_into(raw, opts, mut scratch, mut zst)
    let dec = std.compress.zstd.decompress(zst.view_of(), std.u64.MAX) catch {
        _ => return false
    }
    if dec.len() != raw.len() {
        return false
    }
    let i = 0u64
    while i < raw.len() {
        if dec[i] != raw[i] {
            return false
        }
        i += 1u64
    }
    true
}

priv fn encode_one(
    upper: str,
    hash: str,
    msl_path: str,
    spv_path: str,
    frag_path: str,
    mut scratch: std.compress.zstd.CompressScratch,
    mut msl_zst: Vec<u8>,
    mut spv_zst: Vec<u8>,
) -> bool needs { std.sys.Fs, std.sys.Stdio } {
    let msl_raw = std.sys.Fs.read(msl_path.clone()) catch {
        _ => {
            std.sys.Stdio.eprintln("compile-blood-shaders: cannot read MSL ${msl_path}")
            return false
        }
    }
    let spv_raw = std.sys.Fs.read(spv_path.clone()) catch {
        _ => {
            std.sys.Stdio.eprintln("compile-blood-shaders: cannot read SPIR-V ${spv_path}")
            return false
        }
    }
    if !compress_verified(msl_raw.view_of(), mut scratch, mut msl_zst) {
        std.sys.Stdio.eprintln("compile-blood-shaders: MSL zstd round-trip failed for ${upper}")
        return false
    }
    if !compress_verified(spv_raw.view_of(), mut scratch, mut spv_zst) {
        std.sys.Stdio.eprintln("compile-blood-shaders: SPIR-V zstd round-trip failed for ${upper}")
        return false
    }
    let out = std.bytes.Bytes.with_capacity(256u64 + (msl_zst.len() + spv_zst.len()) * 3u64)
    out.push_str("pub const HASH_")
    out.push_str(upper)
    out.push_str(": str = \"")
    out.push_str(hash)
    out.push_str("\"\n")
    out.push_str("pub const MSL_")
    out.push_str(upper)
    out.push_str("_ZST: [u8; ")
    out.push_u64(msl_zst.len())
    out.push_str("] = ")
    push_byte_lit(mut out, msl_zst.view_of())
    out.push_byte(10u8)
    out.push_str("pub const SPV_")
    out.push_str(upper)
    out.push_str("_ZST: [u8; ")
    out.push_u64(spv_zst.len())
    out.push_str("] = ")
    push_byte_lit(mut out, spv_zst.view_of())
    out.push_str("\n\n")
    let ok = try {
        std.sys.Fs.write(frag_path.clone(), std.bytes.Bytes.into_vec(move out))?
        true
    } catch {
        _ => {
            std.sys.Stdio.eprintln("compile-blood-shaders: cannot write fragment ${frag_path}")
            false
        }
    }
    ok
}

pub fn main() -> u8 {
    provide { std.sys.SystemEnv, std.sys.SystemFs, std.sys.SystemStdio } {
        let .Some(list_path) = std.sys.Env.var("BA_SHADER_ENCODE_LIST") else {
            std.sys.Stdio.eprintln("compile-blood-shaders: BA_SHADER_ENCODE_LIST is not set")
            return 2u8
        }
        let raw = std.sys.Fs.read_text(list_path.clone()) catch {
            _ => {
                std.sys.Stdio.eprintln("compile-blood-shaders: cannot read encode list ${list_path}")
                return 2u8
            }
        }
        let scratch = std.compress.zstd.CompressScratch.new()
        let msl_zst: Vec<u8> = []
        let spv_zst: Vec<u8> = []
        let bad = 0u64
        for line in std.text.lines(raw) {
            if std.text.trim(line.clone()).is_empty() {
                continue
            }
            let parts = std.text.split(line, "\t")
            if parts.len() != 5u64 {
                std.sys.Stdio.eprintln("compile-blood-shaders: malformed encode list line: ${line}")
                bad += 1u64
                continue
            }
            if !encode_one(parts[0].clone(), parts[1].clone(), parts[2].clone(), parts[3].clone(), parts[4].clone(), mut scratch, mut msl_zst, mut spv_zst) {
                bad += 1u64
            }
        }
        if bad > 0u64 { 1u8 } else { 0u8 }
    }
}
BLOOD
  shader_enc_bin="$tmp/encode_shader_zst"
  if ! ( unset BLOOD_DB; cd "$enc_dir" && "$blood_bin" --no-color build ba_shader_zst_enc.main -o "$shader_enc_bin" ) >/dev/null; then
    die "failed to build temporary Blood zstd shader encoder"
  fi
}

run_shader_encode() {
  local list_file="$1"
  [[ -s "$list_file" ]] || return 0
  ensure_shader_encoder
  if ! BA_SHADER_ENCODE_LIST="$list_file" "$shader_enc_bin"; then
    die "zstd shader encoding failed"
  fi
}

# Recompute the BLAKE3 hex of every .slang listed in a "hash<TAB>path" list
# using the Blood compiler itself (zero external hash tool dependencies) and
# fail if any .hash sidecar does not match the .slang contents.
run_slang_hash_verify() {
  local list_file="$1"
  local script="$tmp/verify_slang_hash.blood"
  if [[ ! -f "$script" ]]; then
    cat > "$script" <<'BLOOD'
namespace ba_shader_hash_verify

pub fn main() -> u8 {
    provide { std.sys.SystemEnv, std.sys.SystemFs, std.sys.SystemStdio } {
        let list_path = match std.sys.Env.var("BA_SLANG_HASH_LIST") {
            .Some(p) => p
            .None => {
                std.sys.Stdio.eprintln("compile-blood-shaders: BA_SLANG_HASH_LIST is not set")
                return 2u8
            }
        }
        let raw = try {
            std.sys.Fs.read_text(list_path.clone())?
        } catch {
            _ => {
                std.sys.Stdio.eprintln("compile-blood-shaders: cannot read hash list ${list_path}")
                return 2u8
            }
        }
        let bad = 0u64
        for line in std.text.lines(raw) {
            if std.text.trim(line.clone()).len() == 0u64 {
                continue
            }
            let parts = std.text.split(line, "\t")
            if parts.len() != 2u64 {
                std.sys.Stdio.eprintln("compile-blood-shaders: malformed hash list line: ${line}")
                bad = bad + 1u64
                continue
            }
            let expected = std.text.ascii_lower_str(std.text.trim(parts[0].clone()))
            let path = parts[1].clone()
            let text = try {
                std.sys.Fs.read_text(path.clone())?
            } catch {
                _ => {
                    std.sys.Stdio.eprintln("compile-blood-shaders: cannot read ${path} listed in ${list_path}")
                    bad = bad + 1u64
                    continue
                }
            }
            let actual = std.enc.hex_32(std.hash.blake3(std.bytes.of_str(text).view_of()))
            if actual != expected {
                std.sys.Stdio.eprintln("compile-blood-shaders: --slang-dir hash mismatch for ${path}: .hash says ${expected}, actual BLAKE3 of .slang is ${actual}")
                bad = bad + 1u64
            }
        }
        if bad > 0u64 {
            return 1u8
        }
        0u8
    }
}
BLOOD
  fi
  if ! ( cd "$tmp" && BA_SLANG_HASH_LIST="$list_file" "$blood_bin" --no-color run "$script" ) >/dev/null; then
    die "--slang-dir hash verification failed for $slang_dir (stale or modified .slang/.hash sidecar)"
  fi
}

find_emitted() {
  local pkg="$1" kernel="$2" ext="$3" flexible="$4"
  if [[ "$flexible" -eq 0 ]]; then
    local exact="$slang_dir/${pkg}__${kernel}.${ext}"
    [[ -f "$exact" ]] || die "missing emitted ${pkg}__${kernel}.${ext} in $slang_dir (shader_sources did not emit it)"
    printf '%s\n' "$exact"
    return 0
  fi
  if [[ "$flexible" -eq 2 ]]; then
    local prefixed="$slang_dir/${pkg}__${kernel}.${ext}"
    local bare="$slang_dir/${kernel}.${ext}"
    if [[ -f "$prefixed" ]]; then
      printf '%s\n' "$prefixed"
      return 0
    fi
    [[ -f "$bare" ]] || die "missing emitted ${kernel}.${ext} in $slang_dir (shader_sources did not emit it)"
    printf '%s\n' "$bare"
    return 0
  fi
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

prepare_kernel() {
  local pkg="$1" kernel="$2" base="$3" flexible="$4"
  local slang_src hash_src hash_line
  slang_src="$(find_emitted "$pkg" "$kernel" slang "$flexible")"
  hash_src="$(find_emitted "$pkg" "$kernel" hash "$flexible")"
  hash_line="$(tr -d ' \t\r\n' < "$hash_src")"
  if ! [[ "$hash_line" =~ ^[0-9a-fA-F]{64}$ ]]; then
    die "invalid hash for $pkg/$kernel in $hash_src: '$hash_line' (expected 64 hex chars)"
  fi
  rm -f "$canon_dir/${base}.slang" "$canon_dir/${base}.hash"
  ln -s "$slang_src" "$canon_dir/${base}.slang"
  ln -s "$hash_src" "$canon_dir/${base}.hash"
  if [[ -n "$slang_dir_arg" ]]; then
    case "$slang_src" in
      *$'\t'*|*$'\n'*|*$'\r'*) die "unsupported control character in --slang-dir path: $slang_src" ;;
    esac
    printf '%s\t%s\n' "$hash_line" "$slang_src" >> "$current_hash_list"
  fi
  pkg_bases+=("$base")
  pkg_kernels+=("$kernel")
}

verify_current_hashes() {
  if [[ -n "$slang_dir_arg" && -s "$current_hash_list" ]]; then
    run_slang_hash_verify "$current_hash_list"
  fi
}

compile_job() {
  local base="$1" kernel="$2"
  local slang_file="$canon_dir/${base}.slang"
  local hash_file="$canon_dir/${base}.hash"
  [[ -f "$slang_file" ]] || { echo "missing $slang_file" >&2; return 1; }
  [[ -f "$hash_file" ]] || { echo "missing $hash_file" >&2; return 1; }
  local hash
  hash="$(tr -d ' \t\r\n' < "$hash_file")"
  if ! [[ "$hash" =~ ^[0-9a-fA-F]{64}$ ]]; then
    echo "invalid hash for $base in $hash_file: '$hash' (expected 64 hex chars)" >&2
    return 1
  fi

  local msl="$build_dir/${base}.metal"
  local air="$build_dir/${base}.air"
  local spv="$build_dir/${base}.spv"
  local frag="$build_dir/${base}.frag"

  # -line-directive-mode none keeps MSL free of temporary source paths so the
  # checked-in generated string is deterministic.
  (
    cd "$canon_dir"
    "$slangc" "${base}.slang" -line-directive-mode none -g0 -O2 -Wno-56005 -entry cs_main -target metal -o "$msl"
  ) || { echo "slangc MSL failed for $base" >&2; return 1; }
  [[ -s "$msl" ]] || { echo "slangc produced no MSL for $base" >&2; return 1; }

  if [[ "$metal_ok" -eq 1 ]]; then
    xcrun metal -std=metal3.2 -fno-fast-math -ffp-contract=off -c "$msl" -o "$air" \
      || { echo "xcrun metal failed for $base" >&2; return 1; }
  fi

  (
    cd "$canon_dir"
    "$slangc" "${base}.slang" -line-directive-mode none -g0 -O2 -entry cs_main -target spirv -profile spirv_1_5 -o "$spv"
  ) || { echo "slangc SPIR-V failed for $base" >&2; return 1; }
  [[ -s "$spv" ]] || { echo "slangc produced no SPIR-V for $base" >&2; return 1; }

  if [[ -n "$spirv_val" ]]; then
    "$spirv_val" --target-env vulkan1.3 "$spv" \
      || { echo "spirv-val failed for $base" >&2; return 1; }
  fi

  local upper meta
  upper="$(printf '%s' "$kernel" | tr '[:lower:]' '[:upper:]')"
  meta="$build_dir/${base}.meta"
  printf '%s\t%s\t%s\t%s\t%s\n' "$upper" "$hash" "$msl" "$spv" "$frag" > "$meta"
  if [[ ! -s "$meta" ]]; then
    echo "failed to write encode metadata for $base" >&2
    return 1
  fi
}

drain_one_job() {
  local pid="${job_pids[0]}"
  local key="${job_keys[0]}"
  local st=0
  if wait "$pid"; then
    st=0
  else
    st=$?
  fi
  if [[ ${#job_pids[@]} -eq 1 ]]; then
    job_pids=()
    job_keys=()
  else
    job_pids=("${job_pids[@]:1}")
    job_keys=("${job_keys[@]:1}")
  fi
  local base kernel
  base="${key%% *}"
  kernel="${key#* }"
  if [[ "$st" -ne 0 ]]; then
    local log="$build_dir/${base}.log"
    echo "compile-blood-shaders: failed to compile $base" >&2
    if [[ -f "$log" ]]; then
      head -n 40 "$log" >&2 || true
    fi
    printf '%s %s\n' "$base" "$kernel" >> "$failed_list"
  else
    rm -f "$build_dir/${base}.log"
  fi
  return 0
}

compile_all_jobs() {
  job_pids=()
  job_keys=()
  local n i base kernel pid
  n=${#pkg_bases[@]}
  i=0
  while [[ "$i" -lt "$n" ]]; do
    base="${pkg_bases[$i]}"
    kernel="${pkg_kernels[$i]}"
    while [[ ${#job_pids[@]} -ge $jobs ]]; do
      drain_one_job
    done
    ( compile_job "$base" "$kernel" ) >"$build_dir/${base}.log" 2>&1 &
    pid=$!
    job_pids+=("$pid")
    job_keys+=("$base $kernel")
    i=$((i + 1))
  done
  while [[ ${#job_pids[@]} -gt 0 ]]; do
    drain_one_job
  done
  if [[ -s "$failed_list" ]]; then
    if [[ -n "$keep_err_dir" ]]; then
      mkdir -p "$keep_err_dir"
      local line fb fk
      while IFS= read -r line; do
        fb="${line%% *}"
        fk="${line#* }"
        if [[ -f "$build_dir/${fb}.log" ]]; then
          cp "$build_dir/${fb}.log" "$keep_err_dir/${fb}.log"
        fi
        if [[ -f "$canon_dir/${fb}.slang" ]]; then
          cp "$canon_dir/${fb}.slang" "$keep_err_dir/${fb}.slang" 2>/dev/null || true
        fi
      done < "$failed_list"
    fi
    local nfail
    nfail="$(wc -l < "$failed_list" | tr -d ' ')"
    die "one or more shader compilations failed ($nfail)"
  fi
  local enc_list="$tmp/encode_list.tsv"
  : > "$enc_list"
  i=0
  while [[ "$i" -lt "$n" ]]; do
    base="${pkg_bases[$i]}"
    cat "$build_dir/${base}.meta" >> "$enc_list"
    i=$((i + 1))
  done
  run_shader_encode "$enc_list"
  i=0
  while [[ "$i" -lt "$n" ]]; do
    base="${pkg_bases[$i]}"
    [[ -s "$build_dir/${base}.frag" ]] || die "missing encoded fragment for $base"
    i=$((i + 1))
  done
}

is_target() {
  local needle="$1"
  local i=0
  while [[ "$i" -lt ${#targets[@]} ]]; do
    if [[ "${targets[$i]}" == "$needle" ]]; then
      return 0
    fi
    i=$((i + 1))
  done
  return 1
}

process_single() {
  local pkg="$1" namespace="$2" rel_out="$3" flexible="$4" header_script="$5"
  shift 5
  local k
  pkg_bases=()
  pkg_kernels=()
  current_hash_list="$tmp/hash_${pkg}.txt"
  : > "$current_hash_list"
  for k in "$@"; do
    prepare_kernel "$pkg" "$k" "${pkg}__${k}" "$flexible"
  done
  verify_current_hashes
  compile_all_jobs

  local out="$gen_dir/$rel_out"
  mkdir -p "$(dirname "$out")"
  {
    printf '// Generated by %s (slangc %s). Do not edit by hand.\n\n' "$header_script" "$slang_ver"
    printf 'namespace %s\n\n' "$namespace"
    local i n
    n=${#pkg_bases[@]}
    i=0
    while [[ "$i" -lt "$n" ]]; do
      cat "$build_dir/${pkg_bases[$i]}.frag"
      i=$((i + 1))
    done
  } > "$out"
  targets+=("$rel_out")
}

process_fluid() {
  local saved_slang_dir="$slang_dir"
  slang_dir="$fluid_slang_dir"
  local pkg="fluid"
  pkg_bases=()
  pkg_kernels=()
  current_hash_list="$tmp/hash_fluid.txt"
  : > "$current_hash_list"
  local bases_file="$tmp/fluid_bases.txt"
  : > "$bases_file"
  local f b grp kname
  for f in "$fluid_slang_dir"/*.slang; do
    [[ -e "$f" ]] || continue
    b="${f##*/}"
    b="${b%.slang}"
    if [[ -n "$group_filter" ]]; then
      case "$b" in
        "${group_filter}__"*) ;;
        *) continue ;;
      esac
    fi
    case "$b" in
      *__*) ;;
      *) die "unsupported fluid shader base name (expected <group>__<kernel>): $b" ;;
    esac
    printf '%s\n' "$b" >> "$bases_file"
    grp="${b%%__*}"
    kname="${b#*__}"
    prepare_kernel "$grp" "$kname" "$b" 0
  done
  [[ -s "$bases_file" ]] || die "no .slang files emitted"
  verify_current_hashes
  compile_all_jobs

  local groups_file="$tmp/fluid_groups.txt"
  sed 's/__.*$//' "$bases_file" | sort -u > "$groups_file"
  local total out upper i n base kern j m
  total="$(wc -l < "$bases_file" | tr -d ' ')"
  while IFS= read -r grp; do
    out="$gen_dir/blood/ba-fluid-gpu/src/gen/gen_${grp}.blood"
    mkdir -p "$(dirname "$out")"
    {
      printf '// Generated by tools/compile-blood-fluid-shaders.sh (slangc %s). Do not edit by hand.\n' "$slang_ver"
      printf 'namespace ba_fluid_gpu.gen.%s\n\n' "$grp"
    } > "$out"
    fluid_knames=()
    n=${#pkg_bases[@]}
    i=0
    while [[ "$i" -lt "$n" ]]; do
      base="${pkg_bases[$i]}"
      case "$base" in
        "${grp}__"*)
          kern="${base#${grp}__}"
          fluid_knames+=("$kern")
          cat "$build_dir/${base}.frag" >> "$out"
          ;;
      esac
      i=$((i + 1))
    done
    {
      m=${#fluid_knames[@]}
      printf 'pub fn lookup_hash(name: str) -> Option<str> {\n'
      printf '    match name {\n'
      j=0
      while [[ "$j" -lt "$m" ]]; do
        kern="${fluid_knames[$j]}"
        upper="$(printf '%s' "$kern" | tr '[:lower:]' '[:upper:]')"
        printf '        "%s" => .Some(HASH_%s.clone())\n' "$kern" "$upper"
        j=$((j + 1))
      done
      printf '        _ => .None\n'
      printf '    }\n'
      printf '}\n\n'
      printf 'pub fn lookup_msl(name: str) -> Option<Result<Vec<u8>, std.compress.zstd.Error>> {\n'
      printf '    match name {\n'
      j=0
      while [[ "$j" -lt "$m" ]]; do
        kern="${fluid_knames[$j]}"
        upper="$(printf '%s' "$kern" | tr '[:lower:]' '[:upper:]')"
        printf '        "%s" => .Some(try std.compress.zstd.decompress(MSL_%s_ZST, std.u64.MAX))\n' "$kern" "$upper"
        j=$((j + 1))
      done
      printf '        _ => .None\n'
      printf '    }\n'
      printf '}\n\n'
      printf 'pub fn lookup_spv(name: str) -> Option<Result<Vec<u8>, std.compress.zstd.Error>> {\n'
      printf '    match name {\n'
      j=0
      while [[ "$j" -lt "$m" ]]; do
        kern="${fluid_knames[$j]}"
        upper="$(printf '%s' "$kern" | tr '[:lower:]' '[:upper:]')"
        printf '        "%s" => .Some(try std.compress.zstd.decompress(SPV_%s_ZST, std.u64.MAX))\n' "$kern" "$upper"
        j=$((j + 1))
      done
      printf '        _ => .None\n'
      printf '    }\n'
      printf '}\n'
    } >> "$out"
    targets+=("blood/ba-fluid-gpu/src/gen/gen_${grp}.blood")
  done < "$groups_file"

  if [[ -z "$group_filter" ]]; then
    local idx="$gen_dir/blood/ba-fluid-gpu/src/gen/gen_index.blood"
    mkdir -p "$(dirname "$idx")"
    {
      printf '// Generated by tools/compile-blood-fluid-shaders.sh (slangc %s). Do not edit by hand.\n' "$slang_ver"
      printf 'namespace ba_fluid_gpu.gen\n\n'
      printf 'pub fn compiled_hash(group: str, name: str) -> Option<str> {\n'
      printf '    match group {\n'
      while IFS= read -r grp; do
        printf '        "%s" => ba_fluid_gpu.gen.%s.lookup_hash(name)\n' "$grp" "$grp"
      done < "$groups_file"
      printf '        _ => .None\n'
      printf '    }\n'
      printf '}\n\n'
      printf 'pub fn compiled_msl(group: str, name: str) -> Option<Result<Vec<u8>, std.compress.zstd.Error>> {\n'
      printf '    match group {\n'
      while IFS= read -r grp; do
        printf '        "%s" => ba_fluid_gpu.gen.%s.lookup_msl(name)\n' "$grp" "$grp"
      done < "$groups_file"
      printf '        _ => .None\n'
      printf '    }\n'
      printf '}\n\n'
      printf 'pub fn compiled_spv(group: str, name: str) -> Option<Result<Vec<u8>, std.compress.zstd.Error>> {\n'
      printf '    match group {\n'
      while IFS= read -r grp; do
        printf '        "%s" => ba_fluid_gpu.gen.%s.lookup_spv(name)\n' "$grp" "$grp"
      done < "$groups_file"
      printf '        _ => .None\n'
      printf '    }\n'
      printf '}\n'
    } > "$idx"
    targets+=("blood/ba-fluid-gpu/src/gen/gen_index.blood")
  fi

  if [[ -z "$group_filter" ]]; then
    local dst_dir="$repo_root/blood/ba-fluid-gpu/src/gen"
    local old bn rel
    for old in "$dst_dir"/gen_*.blood; do
      [[ -e "$old" ]] || continue
      bn="${old##*/}"
      rel="blood/ba-fluid-gpu/src/gen/$bn"
      if ! is_target "$rel"; then
        if [[ "$check" -eq 1 ]]; then
          echo "compile-blood-shaders: stale generated file $rel; run tools/compile-blood-shaders.sh" >&2
          stale_status=1
        else
          rm -f "$old"
          echo "compile-blood-shaders: removed stale $rel" >&2
        fi
      fi
    done
  fi
  slang_dir="$saved_slang_dir"
}

SNOW_CORE_KERNELS=(grid_settle step_advance step_observe couple_step_advance deform_sdf_build_narrow_band contact_accumulate)
SNOW_LAYOUT_KERNELS=(
  layout_begin layout_forget layout_claim layout_plan layout_number
  layout_count layout_scan_bins layout_scan_chunk layout_scan_top layout_scan_block
  layout_move_particles layout_halo layout_number_halo layout_link layout_reach
  full_begin full_forget full_claim full_plan full_measure
  full_classify full_wake_near full_hold_ring full_order full_zero_cells
  full_count full_scan_cells full_scan_chunks full_scan_top full_scan_finish
  full_move_particles full_count_halo full_finish
)
SNOW_MESH_KERNELS=(
  mesh_forget mesh_begin mesh_mark_full mesh_mark_interior mesh_claim
  mesh_number mesh_plan mesh_splat mesh_relax mesh_classify
  mesh_scan_chunk mesh_scan_top mesh_scan_finish mesh_emit_vertices mesh_emit_triangles
  couple_mesh_emit_vertices
)
SNOW_REFINE_KERNELS=(
  refine_init_verts refine_init_verts_stain refine_plan_stain refine_flip_quads
  refine_count_v2t refine_scan_v2t_chunk refine_scan_v2t_mid refine_scan_v2t_top
  refine_scan_v2t_finish refine_fill_v2t refine_build_adj_and_normals refine_filter_normals
  refine_project_verts refine_finalize_normals refine_compute_cot_weights refine_diffuse_state
  refine_diffuse_stain_wet refine_diffuse_stain_only refine_unpremultiply_stain refine_dilate_stain_rgb
  refine_pack_refined refine_pack_refined_stain refine_block_hash refine_block_hash_coupled
)
SNOW_AIR_KERNELS=(
  air_seed_flakes air_flakes air_shed air_grains air_deposit air_keep air_finish
  wind_init wind_voxelise wind_advect_forward wind_advect_correct
  wind_diverge wind_pressure_red wind_pressure_black wind_project
)
SNOW_COUPLE_KERNELS=(
  couple_init_pore_grid couple_move_wet_layout couple_move_wet_full
  couple_snow_to_liquid_splat couple_snow_to_liquid_sdf couple_cool_free_liquid_particles
  couple_ingest_infiltration couple_darcy_richards_step couple_stefan_enthalpy_step
  couple_wake_from_liquid couple_liquid_to_snow_particles couple_commit_meltwater
  couple_collect_dead_slots couple_exfiltrate_pore_liquid couple_liquid_to_snow_grid
  couple_wick_stain
)

emit_snow_group() {
  local g="$1"
  shift
  local rel="blood/ba-snow-gpu/shaders_gen_${g}.blood"
  local out="$gen_dir/$rel"
  mkdir -p "$(dirname "$out")"
  {
    printf '// Generated by tools/compile-snow-shaders.sh (slangc %s). Do not edit by hand.\n\n' "$slang_ver"
    printf 'namespace ba_snow_gpu\n\n'
    local k
    for k in "$@"; do
      cat "$build_dir/snow__${k}.frag"
    done
  } > "$out"
  targets+=("$rel")
}

process_snow() {
  local snow_group="${group_filter:-all}"
  case "$snow_group" in
    all|core|layout|mesh|refine|air|couple|revision) ;;
    *) die "invalid --group for snow: $snow_group (expected core, layout, mesh, refine, air, couple, revision, or all)" ;;
  esac
  pkg_bases=()
  pkg_kernels=()
  current_hash_list="$tmp/hash_snow.txt"
  : > "$current_hash_list"
  local k

  if [[ "$snow_group" == "all" || "$snow_group" == "core" ]]; then
    for k in "${SNOW_CORE_KERNELS[@]}"; do
      prepare_kernel snow "$k" "snow__${k}" 0
    done
  fi
  if [[ "$snow_group" == "all" || "$snow_group" == "layout" ]]; then
    for k in "${SNOW_LAYOUT_KERNELS[@]}"; do
      prepare_kernel snow "$k" "snow__${k}" 0
    done
  fi
  if [[ "$snow_group" == "all" || "$snow_group" == "mesh" ]]; then
    for k in "${SNOW_MESH_KERNELS[@]}"; do
      prepare_kernel snow "$k" "snow__${k}" 0
    done
  fi
  if [[ "$snow_group" == "all" || "$snow_group" == "refine" ]]; then
    for k in "${SNOW_REFINE_KERNELS[@]}"; do
      prepare_kernel snow "$k" "snow__${k}" 0
    done
  fi
  if [[ "$snow_group" == "all" || "$snow_group" == "air" ]]; then
    for k in "${SNOW_AIR_KERNELS[@]}"; do
      prepare_kernel snow "$k" "snow__${k}" 0
    done
  fi
  if [[ "$snow_group" == "all" || "$snow_group" == "couple" ]]; then
    for k in "${SNOW_COUPLE_KERNELS[@]}"; do
      prepare_kernel snow "$k" "snow__${k}" 0
    done
  fi

  verify_current_hashes
  compile_all_jobs

  if [[ "$snow_group" == "all" || "$snow_group" == "core" ]]; then
    emit_snow_group core "${SNOW_CORE_KERNELS[@]}"
  fi
  if [[ "$snow_group" == "all" || "$snow_group" == "layout" ]]; then
    emit_snow_group layout "${SNOW_LAYOUT_KERNELS[@]}"
  fi
  if [[ "$snow_group" == "all" || "$snow_group" == "mesh" ]]; then
    emit_snow_group mesh "${SNOW_MESH_KERNELS[@]}"
  fi
  if [[ "$snow_group" == "all" || "$snow_group" == "refine" ]]; then
    emit_snow_group refine "${SNOW_REFINE_KERNELS[@]}"
  fi
  if [[ "$snow_group" == "all" || "$snow_group" == "air" ]]; then
    emit_snow_group air "${SNOW_AIR_KERNELS[@]}"
  fi
  if [[ "$snow_group" == "all" || "$snow_group" == "couple" ]]; then
    emit_snow_group couple "${SNOW_COUPLE_KERNELS[@]}"
  fi

  local hash_file="$slang_dir/snow__host_source.hash"
  [[ -f "$hash_file" ]] || die "missing $hash_file"
  local host_hash
  host_hash="$(tr -d ' \t\r\n' < "$hash_file")"
  [[ "$host_hash" =~ ^[0-9a-fA-F]{64}$ ]] || die "invalid host source hash: $host_hash"
  local rel="blood/ba-snow-gpu/revision_gen.blood"
  local out="$gen_dir/$rel"
  mkdir -p "$(dirname "$out")"
  {
    printf '// Generated by tools/compile-snow-shaders.sh (slangc %s). Do not edit by hand.\n\n' "$slang_ver"
    printf 'namespace ba_snow_gpu\n\n'
    printf 'pub const HOST_SOURCE_HASH: str = "%s"\n' "$host_hash"
  } > "$out"
  targets+=("$rel")

  if [[ "$check" -eq 1 && "$snow_group" == "all" ]]; then
    local f srel
    for f in "$repo_root"/blood/ba-snow-gpu/shaders_gen_*.blood; do
      [[ -e "$f" ]] || continue
      srel="blood/ba-snow-gpu/${f##*/}"
      if ! is_target "$srel"; then
        echo "compile-blood-shaders: stale generated file $srel; run tools/compile-blood-shaders.sh" >&2
        stale_status=1
      fi
    done
  fi
}

process_cloth_hair() {
  local pkg="$1"
  local manifest="$slang_dir/${pkg}__manifest.txt"
  [[ -f "$manifest" ]] || die "missing emitted manifest ${pkg}__manifest.txt in $slang_dir (shader_sources did not emit it)"

  ch_all_groups=()
  ch_all_kernels=()
  local line group kernel extra i j dup
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%$'\r'}"
    if [[ "$line" =~ ^[[:space:]]*$ ]]; then
      continue
    fi
    group=""
    kernel=""
    extra=""
    read -r group kernel extra <<< "$line" || true
    if [[ -z "$group" || -z "$kernel" || -n "$extra" ]]; then
      die "malformed manifest line in $manifest: '$line' (expected '<group> <kernel>')"
    fi
    if ! [[ "$group" =~ ^[A-Za-z0-9_]+$ ]]; then
      die "invalid group '$group' in $manifest"
    fi
    if ! [[ "$kernel" =~ ^[A-Za-z0-9_]+$ ]]; then
      die "invalid kernel '$kernel' in $manifest"
    fi
    dup=0
    i=0
    while [[ "$i" -lt ${#ch_all_kernels[@]} ]]; do
      if [[ "${ch_all_kernels[$i]}" == "$kernel" ]]; then
        dup=1
      fi
      i=$((i + 1))
    done
    [[ "$dup" -eq 0 ]] || die "duplicate kernel '$kernel' in $manifest"
    ch_all_groups+=("$group")
    ch_all_kernels+=("$kernel")
  done < "$manifest"
  [[ ${#ch_all_kernels[@]} -gt 0 ]] || die "empty manifest: $manifest"

  i=0
  while [[ "$i" -lt ${#ch_all_kernels[@]} ]]; do
    local ak="${ch_all_kernels[$i]}"
    [[ -f "$slang_dir/${pkg}__${ak}.slang" ]] || die "missing emitted ${pkg}__${ak}.slang in $slang_dir"
    [[ -f "$slang_dir/${pkg}__${ak}.hash" ]] || die "missing emitted ${pkg}__${ak}.hash in $slang_dir"
    i=$((i + 1))
  done

  ch_groups=()
  ch_kernels=()
  i=0
  while [[ "$i" -lt ${#ch_all_kernels[@]} ]]; do
    group="${ch_all_groups[$i]}"
    kernel="${ch_all_kernels[$i]}"
    if [[ -z "$group_filter" || "$group_filter" == "$group" ]]; then
      ch_groups+=("$group")
      ch_kernels+=("$kernel")
    fi
    i=$((i + 1))
  done
  [[ ${#ch_kernels[@]} -gt 0 ]] || die "no manifest entries for --group '$group_filter' in $manifest"

  pkg_bases=()
  pkg_kernels=()
  current_hash_list="$tmp/hash_${pkg}.txt"
  : > "$current_hash_list"
  i=0
  while [[ "$i" -lt ${#ch_kernels[@]} ]]; do
    kernel="${ch_kernels[$i]}"
    prepare_kernel "$pkg" "$kernel" "${pkg}__${kernel}" 0
    i=$((i + 1))
  done
  verify_current_hashes
  compile_all_jobs

  ch_order=()
  i=0
  while [[ "$i" -lt ${#ch_kernels[@]} ]]; do
    group="${ch_groups[$i]}"
    local found=0
    j=0
    while [[ "$j" -lt ${#ch_order[@]} ]]; do
      if [[ "${ch_order[$j]}" == "$group" ]]; then
        found=1
      fi
      j=$((j + 1))
    done
    if [[ "$found" -eq 0 ]]; then
      ch_order+=("$group")
    fi
    i=$((i + 1))
  done

  local only_main=0
  if [[ ${#ch_order[@]} -eq 1 && "${ch_order[0]}" == "main" ]]; then
    only_main=1
  fi
  local namespace="ba_${pkg}_gpu"
  local rel out gi nbase
  gi=0
  while [[ "$gi" -lt ${#ch_order[@]} ]]; do
    group="${ch_order[$gi]}"
    if [[ "$only_main" -eq 1 ]]; then
      rel="blood/ba-${pkg}-gpu/shaders_gen.blood"
    else
      rel="blood/ba-${pkg}-gpu/shaders_gen_${group}.blood"
    fi
    out="$gen_dir/$rel"
    mkdir -p "$(dirname "$out")"
    {
      printf '// Generated by tools/compile-cloth-hair-shaders.sh (slangc %s). Do not edit by hand.\n\n' "$slang_ver"
      printf 'namespace %s\n\n' "$namespace"
      i=0
      while [[ "$i" -lt ${#ch_kernels[@]} ]]; do
        if [[ "${ch_groups[$i]}" == "$group" ]]; then
          cat "$build_dir/${pkg}__${ch_kernels[$i]}.frag"
        fi
        i=$((i + 1))
      done
    } > "$out"
    targets+=("$rel")
    gi=$((gi + 1))
  done

  if [[ "$pkg" == "cloth" ]]; then
    local rev_file="$slang_dir/cloth__garment_revision.hash"
    if [[ -f "$rev_file" ]]; then
      local rev
      rev="$(tr -d ' \t\r\n' < "$rev_file")"
      if ! [[ "$rev" =~ ^[0-9a-fA-F]{64}$ ]]; then
        die "invalid garment revision hash in $rev_file: '$rev' (expected 64 hex chars)"
      fi
      rel="blood/ba-cloth-gpu/shaders_gen_meta.blood"
      out="$gen_dir/$rel"
      mkdir -p "$(dirname "$out")"
      {
        printf '// Generated by tools/compile-cloth-hair-shaders.sh (slangc %s). Do not edit by hand.\n\n' "$slang_ver"
        printf 'namespace ba_cloth_gpu\n\n'
        printf 'pub const GARMENT_REVISION: str = "%s"\n' "$rev"
      } > "$out"
      targets+=("$rel")
    fi
  fi

  if [[ -z "$group_filter" ]]; then
    local pkg_rel_dir="blood/ba-${pkg}-gpu"
    local f bn srel first_line
    for f in "$repo_root/$pkg_rel_dir"/shaders_gen*.blood; do
      [[ -e "$f" ]] || continue
      bn="${f##*/}"
      srel="$pkg_rel_dir/$bn"
      if ! is_target "$srel"; then
        if [[ "$check" -eq 1 ]]; then
          echo "compile-blood-shaders: stale generated file $srel; run tools/compile-blood-shaders.sh" >&2
          stale_status=1
        else
          first_line="$(head -n 1 "$f" || true)"
          case "$first_line" in
            "// Generated by tools/compile-cloth-hair-shaders.sh "*)
              rm -f "$f"
              echo "compile-blood-shaders: removed stale $srel" >&2
              ;;
            *)
              die "refusing to remove unexpected file $srel (not generated by this script)"
              ;;
          esac
        fi
      fi
    done
  fi
}

CORE_KERNELS=(
  instance_cull instance_scatter point_cull point_scatter clear
  clip_setup clip_setup_cloud bin_count tri_size_work
  raster_depth raster_id raster_shade
  point_prepare point_depth point_id point_shade point_soft
  resolve_1x resolve_ssaa2x2
  comp_blur_h comp_blur_v comp_alpha_over comp_exposure_gamma comp_mix comp_glare_threshold
)

process_core() {
  local saved_slang_dir="$slang_dir"
  slang_dir="$core_slang_dir"
  pkg_bases=()
  pkg_kernels=()
  current_hash_list="$tmp/hash_core.txt"
  : > "$current_hash_list"
  local k upper
  for k in "${CORE_KERNELS[@]}"; do
    prepare_kernel core "$k" "core__${k}" 2
  done
  verify_current_hashes
  compile_all_jobs

  local rel="blood/ba-core/preview_raster/shaders_gen.blood"
  local out="$gen_dir/$rel"
  mkdir -p "$(dirname "$out")"
  {
    printf '// Generated by tools/compile-blood-shaders.sh (slangc %s). Do not edit by hand.\n\n' "$slang_ver"
    printf 'namespace ba_core.preview_raster\n\n'
    for k in "${CORE_KERNELS[@]}"; do
      cat "$build_dir/core__${k}.frag"
    done
    printf 'pub fn kernel_hash(name: str) -> str {\n'
    printf '    match name {\n'
    for k in "${CORE_KERNELS[@]}"; do
      upper="$(printf '%s' "$k" | tr '[:lower:]' '[:upper:]')"
      printf '        "%s" => HASH_%s.clone()\n' "$k" "$upper"
    done
    printf '        _ => ""\n'
    printf '    }\n'
    printf '}\n\n'
    cat <<'BLOOD'
priv fn prgen_decompress(name: str, kind: str, zst: [u8]) -> Result<Vec<u8>, ba_core.Error> {
    let res: Result<Vec<u8>, std.compress.zstd.Error> = try std.compress.zstd.decompress(zst, std.u64.MAX)
    match move res {
        .Ok(bytes) => .Ok(move bytes)
        .Err(_) => .Err(ba_core.err("invalid embedded ${kind} zstd payload for '${name}'"))
    }
}

BLOOD
    printf 'pub fn kernel_msl_bytes(name: str) -> Result<Vec<u8>, ba_core.Error> {\n'
    printf '    match name {\n'
    for k in "${CORE_KERNELS[@]}"; do
      upper="$(printf '%s' "$k" | tr '[:lower:]' '[:upper:]')"
      printf '        "%s" => prgen_decompress(name, "MSL", MSL_%s_ZST)\n' "$k" "$upper"
    done
    printf '        _ => .Err(ba_core.err("MSL source for '\''${name}'\'' has not been generated"))\n'
    printf '    }\n'
    printf '}\n\n'
    printf 'pub fn kernel_spv_bytes(name: str) -> Result<Vec<u8>, ba_core.Error> {\n'
    printf '    match name {\n'
    for k in "${CORE_KERNELS[@]}"; do
      upper="$(printf '%s' "$k" | tr '[:lower:]' '[:upper:]')"
      printf '        "%s" => prgen_decompress(name, "SPIR-V", SPV_%s_ZST)\n' "$k" "$upper"
    done
    printf '        _ => .Err(ba_core.err("SPIR-V bytecode for '\''${name}'\'' has not been generated"))\n'
    printf '    }\n'
    printf '}\n\n'
    cat <<'BLOOD'
pub fn kernel_module(name: str, use_spirv: bool) -> Result<graphics.dispatch.gpu.KernelModule, ba_core.Error> {
    if kernel_hash(name).is_empty() {
        return .Err(ba_core.err("shader bytecode for '${name}' has not been generated"))
    }
    let pbytes = kernel_param_words(name) * 4u32
    let params = graphics.dispatch.gpu.ParamsMode.UniformBuffer {
        group: 0u32
        binding: 0u32
        metal_slot: 0u32
        bytes: pbytes
    }
    if std.os.target() is .MacOs {
        if use_spirv {
            return .Err(ba_core.err("SPIR-V bytecode for '${name}' is not embedded on macOS"))
        }
        let bytes = kernel_msl_bytes(name)?
        .Ok(graphics.dispatch.gpu.KernelModule {
            format: .Msl
            entry: "cs_main"
            bytes: move bytes
            params: .Some(params)
        })
    } else {
        if !use_spirv {
            return .Err(ba_core.err("MSL source for '${name}' is not embedded on this target"))
        }
        let bytes = kernel_spv_bytes(name)?
        .Ok(graphics.dispatch.gpu.KernelModule {
            format: .Spirv
            entry: "main"
            bytes: move bytes
            params: .Some(params)
        })
    }
}
BLOOD
  } > "$out"
  targets+=("$rel")
  slang_dir="$saved_slang_dir"
}

# ---------------------------------------------------------------------------
# Emit Slang sources via the per-package shader_sources tests (unless
# --slang-dir was supplied).
# ---------------------------------------------------------------------------
if [[ -z "$slang_dir_arg" ]]; then
  if [[ "$pkg_bake" -eq 1 ]]; then
    (
      cd "$repo_root"
      BAKU_EMIT_SLANG_DIR="$slang_dir" "$blood_bin" --no-color $frozen_arg test --engine native blood/ba-bake-gpu/shader_emit_tests.blood -k "shader_sources"
    )
  fi
  if [[ "$pkg_remesh" -eq 1 ]]; then
    (
      cd "$repo_root"
      BAKU_EMIT_SLANG_DIR="$slang_dir" "$blood_bin" --no-color $frozen_arg test --engine native blood/ba-remesh-gpu/shader_emit_tests.blood -k "shader_sources"
    )
  fi
  if [[ "$pkg_rigid" -eq 1 ]]; then
    (
      cd "$repo_root"
      BAKU_EMIT_SLANG_DIR="$slang_dir" "$blood_bin" --no-color $frozen_arg test --engine native blood/ba-rigid-gpu/shader_emit_tests.blood -k "shader_sources"
    )
  fi
  if [[ "$pkg_geonodes" -eq 1 ]]; then
    (
      cd "$repo_root"
      BAKU_EMIT_SLANG_DIR="$slang_dir" "$blood_bin" --no-color $frozen_arg test --engine native blood/ba-geonodes-gpu -k "shader_sources"
    )
  fi
  if [[ "$pkg_eval" -eq 1 ]]; then
    (
      cd "$repo_root"
      BAKU_EMIT_SLANG_DIR="$slang_dir" "$blood_bin" --no-color $frozen_arg test --engine native blood/ba-eval-gpu -k "shader_sources"
    )
  fi
  if [[ "$pkg_fluid" -eq 1 ]]; then
    (
      cd "$repo_root"
      BAKU_EMIT_SLANG_DIR="$fluid_slang_dir" \
      BAKU_EMIT_SLANG_GROUP="$group_filter" \
      "$blood_bin" --no-color --frozen test --engine native --show-output \
        blood/ba-fluid-gpu/src/tests/shader_emit_tests.blood -k "shader_sources"
    )
  fi
  if [[ "$pkg_snow" -eq 1 ]]; then
    (
      cd "$repo_root"
      BAKU_EMIT_SLANG_DIR="$slang_dir" "$blood_bin" --no-color $frozen_arg test --engine native --release blood/ba-snow-gpu/shader_tests.blood -k "shader_sources"
    )
  fi
  if [[ "$pkg_cloth" -eq 1 ]]; then
    (
      cd "$repo_root"
      BAKU_EMIT_SLANG_DIR="$slang_dir" "$blood_bin" --no-color $frozen_arg test --engine native blood/ba-cloth-gpu/shader_emit_tests.blood -k "shader_sources"
    )
  fi
  if [[ "$pkg_hair" -eq 1 ]]; then
    (
      cd "$repo_root"
      BAKU_EMIT_SLANG_DIR="$slang_dir" "$blood_bin" --no-color $frozen_arg test --engine native blood/ba-hair-gpu/shader_emit_tests.blood -k "shader_sources"
    )
  fi
  if [[ "$pkg_edit" -eq 1 ]]; then
    (
      cd "$repo_root"
      BAKU_EMIT_SLANG_DIR="$slang_dir" "$blood_bin" --no-color $frozen_arg test --engine native blood/ba-edit/compositor_tests.blood -k "shader_sources"
    )
  fi
  if [[ "$pkg_core" -eq 1 ]]; then
    (
      cd "$repo_root"
      BAKU_EMIT_SLANG_DIR="$core_slang_dir" "$blood_bin" --no-color $frozen_arg test --engine native blood/ba-core/tests/preview_raster_tests.blood -k "shader_sources"
    )
  fi
fi

# ---------------------------------------------------------------------------
# Compile and regenerate each selected package.
# ---------------------------------------------------------------------------
if [[ "$pkg_bake" -eq 1 ]]; then
  process_single bake ba_bake_gpu blood/ba-bake-gpu/shaders_gen.blood 1 tools/compile-blood-shaders.sh \
    bake pad
fi
if [[ "$pkg_remesh" -eq 1 ]]; then
  process_single remesh ba_remesh_gpu blood/ba-remesh-gpu/shaders_gen.blood 1 tools/compile-blood-shaders.sh \
    extract
fi
if [[ "$pkg_rigid" -eq 1 ]]; then
  process_single rigid ba_rigid_gpu blood/ba-rigid-gpu/shaders_gen.blood 1 tools/compile-blood-shaders.sh \
    clear predict gather_prim gather_full project record
fi
if [[ "$pkg_fluid" -eq 1 ]]; then
  process_fluid
fi
if [[ "$pkg_snow" -eq 1 ]]; then
  process_snow
fi
if [[ "$pkg_cloth" -eq 1 ]]; then
  process_cloth_hair cloth
fi
if [[ "$pkg_hair" -eq 1 ]]; then
  process_cloth_hair hair
fi
if [[ "$pkg_geonodes" -eq 1 ]]; then
  process_single geonodes ba_geonodes_gpu blood/ba-geonodes-gpu/shaders_gen.blood 0 tools/compile-blood-shaders-geo-eval.sh \
    fill gather face_normals vertex_normals transform field_set_position \
    density_counts density_samples scatter_cdf scatter_sample \
    instance_transforms realize_geometry realize_attributes \
    weld_insert weld_neighbor armature_skin armature_deform displace \
    array_bounds array_transform bevel_edge_pos bevel_vertex_pos \
    bevel_edge_uv bevel_vertex_uv mirror solidify extrude subsurf
fi
if [[ "$pkg_eval" -eq 1 ]]; then
  process_single eval ba_eval_gpu blood/ba-eval-gpu/shaders_gen.blood 0 tools/compile-blood-shaders-geo-eval.sh \
    armature normals shrink shrink_stream smooth smooth_corrective smooth_reconstruct subdiv displace_axis overlap
fi
if [[ "$pkg_edit" -eq 1 ]]; then
  process_single edit ba_edit.compositor blood/ba-edit/shaders_gen.blood 0 tools/compile-blood-shaders.sh \
    horizontal vertical down up finish
fi
if [[ "$pkg_core" -eq 1 ]]; then
  process_core
fi

if [[ "$check" -eq 1 ]]; then
  status="$stale_status"
  i=0
  while [[ "$i" -lt ${#targets[@]} ]]; do
    rel="${targets[$i]}"
    gen="$gen_dir/$rel"
    checked="$repo_root/$rel"
    if [[ ! -f "$checked" ]]; then
      echo "compile-blood-shaders: missing checked-in $rel" >&2
      status=1
    elif ! diff -u "$checked" "$gen"; then
      echo "compile-blood-shaders: $rel is out of date; run tools/compile-blood-shaders.sh" >&2
      status=1
    fi
    i=$((i + 1))
  done
  if [[ "$status" -eq 0 ]]; then
    echo "compile-blood-shaders: OK (${#targets[@]} generated files up to date)" >&2
  fi
  exit "$status"
fi

i=0
while [[ "$i" -lt ${#targets[@]} ]]; do
  rel="${targets[$i]}"
  dst="$repo_root/$rel"
  mkdir -p "$(dirname "$dst")"
  tmp_dst="$dst.tmp.$$"
  cp "$gen_dir/$rel" "$tmp_dst"
  mv -f "$tmp_dst" "$dst"
  tmp_dst=""
  i=$((i + 1))
done

if [[ ${#targets[@]} -gt 0 ]]; then
  echo "compile-blood-shaders: updated ${targets[*]}" >&2
fi