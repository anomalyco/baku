#!/usr/bin/env bash
# Compile ba_fluid_gpu portable graphics.shaders ComputePrograms to MSL and
# SPIR-V 1.5 (with optional spirv-val and macOS xcrun metal validation) and
# regenerate blood/ba-fluid-gpu/src/gen/gen_<group>.blood + gen_index.blood.
#
# Follows the tools/compile-blood-shaders.sh convention (Slang 2026.24.2).
#
# Usage: tools/compile-blood-fluid-shaders.sh [--check] [--require-val]
#                                            [--group NAME] [--blood PATH]
#                                            [--jobs N] [--keep-errors DIR]
#
# Environment:
#   BLOOD / BA_BLOOD_BIN  Blood compiler executable.
#   SLANGC                Slang compiler executable (expected 2026.24.2).
#   SPIRV_VAL             spirv-val executable (default: spirv-val on PATH).
#   BLOOD_DB              Passed through unchanged when set.
#   TMPDIR                Parent directory for temporary files.
set -euo pipefail
export LC_ALL=C

die() { echo "compile-blood-fluid-shaders: $*" >&2; exit 1; }

check=0
require_val=0
group_filter=""
blood_bin=""
slangc="${SLANGC:-}"
spirv_val="${SPIRV_VAL:-}"
jobs=""
keep_err_dir=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check) check=1; shift ;;
    --require-val) require_val=1; shift ;;
    --group) [[ $# -ge 2 ]] || die "--group requires NAME"; group_filter="$2"; shift 2 ;;
    --group=*) group_filter="${1#*=}"; shift ;;
    --blood) [[ $# -ge 2 ]] || die "--blood requires PATH"; blood_bin="$2"; shift 2 ;;
    --blood=*) blood_bin="${1#*=}"; shift ;;
    --jobs) [[ $# -ge 2 ]] || die "--jobs requires N"; jobs="$2"; shift 2 ;;
    --jobs=*) jobs="${1#*=}"; shift ;;
    --keep-errors) [[ $# -ge 2 ]] || die "--keep-errors requires DIR"; keep_err_dir="$2"; shift 2 ;;
    -h|--help)
      awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"
      exit 0
      ;;
    *) die "unknown option: $1" ;;
  esac
done

abs_file() {
  local d
  d="$(cd "$(dirname "$1")" && pwd)"
  printf "%s/%s\n" "$d" "$(basename "$1")"
}

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
os="$(uname -s)"

if [[ -z "$jobs" ]]; then
  if command -v nproc >/dev/null 2>&1; then
    jobs="$(nproc)"
  elif command -v sysctl >/dev/null 2>&1; then
    jobs="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
  else
    jobs=4
  fi
fi

if [[ -z "$blood_bin" ]]; then
  blood_bin="${BLOOD:-${BA_BLOOD_BIN:-}}"
fi
if [[ -z "$blood_bin" ]]; then
  pinned="$(sed -n 's/^version = "\(.*\)"/\1/p' "$repo_root/tools/blood-toolchain.toml" 2>/dev/null | sed -n '1p')"
  pinned="${pinned:-0.0.28}"
  if [[ -x "$HOME/.local/share/blood-$pinned/blood" ]]; then
    blood_bin="$HOME/.local/share/blood-$pinned/blood"
  elif command -v blood >/dev/null 2>&1; then
    blood_bin="$(command -v blood)"
  else
    die "blood compiler not found (set BLOOD or pass --blood)"
  fi
fi
[[ -x "$blood_bin" ]] || die "blood compiler not executable: $blood_bin"
blood_bin="$(abs_file "$blood_bin")"

if [[ -z "$slangc" ]]; then
  if command -v slangc >/dev/null 2>&1; then
    slangc="$(command -v slangc)"
  else
    die "slangc not found (set SLANGC; expected 2026.24.2)"
  fi
fi
[[ -x "$slangc" ]] || die "slangc not executable: $slangc"
slangc="$(abs_file "$slangc")"

expected_slang_ver="2026.24.2"
slang_ver="$("$slangc" -v 2>&1 | sed -n '1{s/\r$//;s/^[[:space:]]*//;s/[[:space:]]*$//;p;}')"
[[ -n "$slang_ver" ]] || die "could not read slangc version"
if [[ "$slang_ver" != "$expected_slang_ver" ]]; then
  echo "compile-blood-fluid-shaders: warning: slangc $slang_ver (expected $expected_slang_ver)" >&2
fi

if [[ -z "$spirv_val" ]] && command -v spirv-val >/dev/null 2>&1; then
  spirv_val="$(command -v spirv-val)"
fi
if [[ "$require_val" -eq 1 && -z "$spirv_val" ]]; then
  die "spirv-val not found (required by --require-val)"
fi
if [[ -n "$spirv_val" ]]; then
  [[ -x "$spirv_val" ]] || die "spirv-val not executable: $spirv_val"
  spirv_val="$(abs_file "$spirv_val")"
fi

metal_ok=0
if [[ "$os" == "Darwin" ]] && command -v xcrun >/dev/null 2>&1 && xcrun -f metal >/dev/null 2>&1; then
  metal_ok=1
fi

tmp_base="${TMPDIR:-/tmp}"
tmp_base="${tmp_base%/}"
[[ -n "$tmp_base" ]] || tmp_base="/tmp"
tmp="$(mktemp -d "$tmp_base/ba-fluid-shaders.XXXXXX")"
cleanup() { rm -rf "$tmp"; }
trap cleanup EXIT

slang_dir="$tmp/slang"
build_dir="$tmp/build"
gen_dir="$tmp/gen"
err_dir="$tmp/err"
mkdir -p "$slang_dir" "$build_dir" "$gen_dir" "$err_dir"

(
  cd "$repo_root"
  BAKU_EMIT_SLANG_DIR="$slang_dir" \
  BAKU_EMIT_SLANG_GROUP="$group_filter" \
  "$blood_bin" --no-color --frozen test --engine native --show-output \
    blood/ba-fluid-gpu/src/tests/shader_emit_tests.blood -k "shader_sources"
)

worker="$tmp/compile_one.sh"
cat > "$worker" <<'WORKER'
#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C
base="$1"
slang_dir="$2"
build_dir="$3"
err_dir="$4"
slangc="$5"
spirv_val="$6"
metal_ok="$7"

slang="$slang_dir/${base}.slang"
hash_file="$slang_dir/${base}.hash"
msl="$build_dir/${base}.metal"
air="$build_dir/${base}.air"
spv="$build_dir/${base}.spv"
b64="$build_dir/${base}.spv.b64"
msl_lit="$build_dir/${base}.msl.lit"
log="$err_dir/${base}.log"

hash="$(tr -d ' \t\r\n' < "$hash_file")"
if ! [[ "$hash" =~ ^[0-9a-fA-F]{64}$ ]]; then
  echo "invalid hash for $base: $hash" > "$log"
  exit 1
fi

if ! (cd "$slang_dir" && "$slangc" "${base}.slang" -line-directive-mode none -g0 -O2 -Wno-56005 -entry cs_main -target metal -o "$msl") >"$log" 2>&1; then
  echo "[MSL_FAIL] $base" >> "$log"
  exit 1
fi
if [[ ! -s "$msl" ]]; then
  echo "[MSL_EMPTY] $base" >> "$log"
  exit 1
fi

if [[ "$metal_ok" -eq 1 ]]; then
  if ! xcrun metal -std=metal3.2 -fno-fast-math -ffp-contract=off -c "$msl" -o "$air" >>"$log" 2>&1; then
    echo "[METAL_AIR_FAIL] $base" >> "$log"
    exit 1
  fi
fi

if ! (cd "$slang_dir" && "$slangc" "${base}.slang" -line-directive-mode none -g0 -O2 -entry cs_main -target spirv -profile spirv_1_5 -o "$spv") >>"$log" 2>&1; then
  echo "[SPV_FAIL] $base" >> "$log"
  exit 1
fi
if [[ ! -s "$spv" ]]; then
  echo "[SPV_EMPTY] $base" >> "$log"
  exit 1
fi

if [[ -n "$spirv_val" ]]; then
  if ! "$spirv_val" --target-env vulkan1.3 "$spv" >>"$log" 2>&1; then
    echo "[SPIRV_VAL_FAIL] $base" >> "$log"
    exit 1
  fi
fi

base64 < "$spv" | tr -d '\r\n' > "$b64"

trailing=0
if [[ "$(tail -c 1 "$msl" | od -An -tu1 | tr -d ' \t\r\n')" == "10" ]]; then
  trailing=1
fi
awk -v trailing="$trailing" '
  BEGIN { printf "\"" }
  {
    if (NR > 1) printf "\\n"
    line = $0
    gsub(/\\/, "\\\\", line)
    gsub(/"/, "\\\"", line)
    gsub(/\$/, "$$", line)
    gsub(/\t/, "\\t", line)
    gsub(/\r/, "\\r", line)
    printf "%s", line
  }
  END {
    if (trailing == 1) printf "\\n"
    printf "\""
  }
' "$msl" > "$msl_lit"

rm -f "$log"
WORKER
chmod +x "$worker"

bases_file="$tmp/bases.txt"
find "$slang_dir" -maxdepth 1 -type f -name '*.slang' -exec basename {} .slang \; | sort > "$bases_file"
total="$(wc -l < "$bases_file" | tr -d ' ')"
[[ "$total" -gt 0 ]] || die "no .slang files emitted"

echo "compile-blood-fluid-shaders: compiling $total kernels (jobs=$jobs, slangc=$slang_ver, spirv-val=${spirv_val:-none}, metal=$metal_ok)" >&2

set +e
xargs -P "$jobs" -I{} "$worker" "{}" "$slang_dir" "$build_dir" "$err_dir" "$slangc" "$spirv_val" "$metal_ok" < "$bases_file"
rc=$?
set -e

fail_logs=()
while IFS= read -r lf; do
  fail_logs+=("$lf")
done < <(find "$err_dir" -maxdepth 1 -type f -name '*.log' | sort)

if [[ "$rc" -ne 0 || ${#fail_logs[@]} -gt 0 ]]; then
  echo "compile-blood-fluid-shaders: ${#fail_logs[@]} / $total kernels FAILED:" >&2
  for lf in "${fail_logs[@]}"; do
    bn="$(basename "$lf" .log)"
    echo "=== FAIL: $bn ===" >&2
    head -n 40 "$lf" >&2
    if [[ -n "$keep_err_dir" ]]; then
      mkdir -p "$keep_err_dir"
      cp "$lf" "$keep_err_dir/${bn}.log"
      cp "$slang_dir/${bn}.slang" "$keep_err_dir/${bn}.slang" 2>/dev/null || true
    fi
  done
  exit 1
fi

groups_file="$tmp/groups.txt"
sed 's/__.*$//' "$bases_file" | sort -u > "$groups_file"

while IFS= read -r grp; do
  out="$gen_dir/gen_${grp}.blood"
  {
    printf '// Generated by tools/compile-blood-fluid-shaders.sh (slangc %s). Do not edit by hand.\n' "$slang_ver"
    printf 'namespace ba_fluid_gpu.gen.%s\n\n' "$grp"
  } > "$out"

  klist=()
  while IFS= read -r base; do
    case "$base" in
      "${grp}__"*)
        kname="${base#${grp}__}"
        klist+=("$kname")
        uname="$(printf '%s' "$kname" | tr '[:lower:]' '[:upper:]')"
        hash="$(tr -d ' \t\r\n' < "$slang_dir/${base}.hash")"
        {
          printf 'pub const HASH_%s: str = "%s"\n' "$uname" "$hash"
          printf 'pub const MSL_%s: str = ' "$uname"
          cat "$build_dir/${base}.msl.lit"
          printf '\n'
          printf 'pub const SPV_%s_B64: str = "' "$uname"
          cat "$build_dir/${base}.spv.b64"
          printf '"\n\n'
        } >> "$out"
        ;;
    esac
  done < "$bases_file"

  {
    printf 'pub fn lookup(name: str) -> Option<ba_fluid_gpu.CompiledBlob> {\n'
    printf '    match name {\n'
    for kname in "${klist[@]}"; do
      uname="$(printf '%s' "$kname" | tr '[:lower:]' '[:upper:]')"
      printf '        "%s" => .Some(ba_fluid_gpu.CompiledBlob { hash: HASH_%s.clone(), msl: MSL_%s.clone(), spv_b64: SPV_%s_B64.clone() })\n' "$kname" "$uname" "$uname" "$uname"
    done
    printf '        _ => .None\n'
    printf '    }\n'
    printf '}\n'
  } >> "$out"
done < "$groups_file"

if [[ -z "$group_filter" ]]; then
  idx="$gen_dir/gen_index.blood"
  {
    printf '// Generated by tools/compile-blood-fluid-shaders.sh (slangc %s). Do not edit by hand.\n' "$slang_ver"
    printf 'namespace ba_fluid_gpu.gen\n\n'
    printf 'pub fn compiled_blob(group: str, name: str) -> Option<ba_fluid_gpu.CompiledBlob> {\n'
    printf '    match group {\n'
    while IFS= read -r grp; do
      printf '        "%s" => ba_fluid_gpu.gen.%s.lookup(name)\n' "$grp" "$grp"
    done < "$groups_file"
    printf '        _ => .None\n'
    printf '    }\n'
    printf '}\n'
  } > "$idx"
fi

dst_dir="$repo_root/blood/ba-fluid-gpu/src/gen"
mkdir -p "$dst_dir"

if [[ "$check" -eq 1 ]]; then
  status=0
  for gf in "$gen_dir"/*.blood; do
    bn="$(basename "$gf")"
    if [[ ! -f "$dst_dir/$bn" ]]; then
      echo "compile-blood-fluid-shaders: missing $bn" >&2
      status=1
    elif ! cmp -s "$dst_dir/$bn" "$gf"; then
      echo "compile-blood-fluid-shaders: $bn is out of date" >&2
      status=1
    fi
  done
  if [[ "$status" -eq 0 ]]; then
    echo "compile-blood-fluid-shaders: OK ($total kernels up to date)" >&2
  fi
  exit "$status"
fi

if [[ -z "$group_filter" ]]; then
  for old in "$dst_dir"/gen_*.blood; do
    [[ -e "$old" ]] || continue
    bn="$(basename "$old")"
    if [[ ! -f "$gen_dir/$bn" ]]; then
      rm -f "$old"
    fi
  done
fi

for gf in "$gen_dir"/*.blood; do
  bn="$(basename "$gf")"
  cp "$gf" "$dst_dir/${bn}.tmp.$$"
  mv -f "$dst_dir/${bn}.tmp.$$" "$dst_dir/$bn"
done

echo "compile-blood-fluid-shaders: updated $total kernels in blood/ba-fluid-gpu/src/gen/" >&2
