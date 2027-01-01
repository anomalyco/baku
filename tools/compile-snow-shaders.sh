#!/usr/bin/env bash
# Compile ba_snow_gpu's 110 portable graphics.shaders compute programs to MSL and
# SPIR-V 1.5 and regenerate blood/ba-snow-gpu/shaders_gen_*.blood.
#
# Usage: tools/compile-snow-shaders.sh [--check] [--require-val]
#                                      [--group core|layout|mesh|refine|air|couple|revision|all]
#                                      [--blood PATH] [--jobs N] [--frozen]
#
# Environment:
#   BLOOD / BA_BLOOD_BIN  Blood compiler executable (defaults to pinned 0.0.28).
#   SLANGC                Slang compiler executable (expected version 2026.24.2).
#   SPIRV_VAL             Optional spirv-val executable (defaults to PATH).
#   BLOOD_DB              Passed through unchanged when set.
#   TMPDIR                Parent directory for temporary build files.
set -euo pipefail
export LC_ALL=C

die() { echo "compile-snow-shaders: $*" >&2; exit 1; }

usage() {
  awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"
}

check=0
require_val=0
frozen=0
group_filter="all"
blood_bin=""
slangc=""
jobs=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check) check=1; shift ;;
    --require-val) require_val=1; shift ;;
    --frozen) frozen=1; shift ;;
    --group)
      [[ $# -ge 2 ]] || die "--group requires a name"
      group_filter="$2"; shift 2 ;;
    --group=*) group_filter="${1#*=}"; shift ;;
    --blood)
      [[ $# -ge 2 ]] || die "--blood requires a path"
      blood_bin="$2"; shift 2 ;;
    --blood=*) blood_bin="${1#*=}"; shift ;;
    --jobs)
      [[ $# -ge 2 ]] || die "--jobs requires a positive integer"
      jobs="$2"; shift 2 ;;
    --jobs=*) jobs="${1#*=}"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option: $1 (see --help)" ;;
  esac
done

case "$group_filter" in
  all|core|layout|mesh|refine|air|couple|revision) ;;
  *) die "invalid --group: $group_filter" ;;
esac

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
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || die "invalid --jobs: $jobs"

if [[ -n "${BLOOD_DB:-}" && "$BLOOD_DB" != /* ]]; then
  db_dir="$(dirname "$BLOOD_DB")"
  if [[ -d "$db_dir" ]]; then
    BLOOD_DB="$(cd "$db_dir" && pwd)/$(basename "$BLOOD_DB")"
  else
    BLOOD_DB="$PWD/$BLOOD_DB"
  fi
  export BLOOD_DB
fi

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

expected_slang_ver="2026.24.2"
slangc="${SLANGC:-}"
if [[ -z "$slangc" ]] && command -v slangc >/dev/null 2>&1; then
  slangc="$(command -v slangc)"
fi
[[ -n "$slangc" ]] || die "slangc not found (set SLANGC or put slangc on PATH; expected $expected_slang_ver)"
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
  echo "compile-snow-shaders: warning: slangc version $slang_ver (expected $expected_slang_ver)" >&2
fi

spirv_val="${SPIRV_VAL:-}"
if [[ -z "$spirv_val" ]] && command -v spirv-val >/dev/null 2>&1; then
  spirv_val="$(command -v spirv-val)"
fi
if [[ "$require_val" -eq 1 && -z "$spirv_val" ]]; then
  die "spirv-val not found (required by --require-val)"
fi
if [[ -n "$spirv_val" ]]; then
  [[ -x "$spirv_val" ]] || die "spirv-val is not executable: $spirv_val"
  spirv_val="$(abs_file "$spirv_val")"
fi

metal_ok=0
if [[ "$os" == "Darwin" ]] && command -v xcrun >/dev/null 2>&1 && xcrun -f metal >/dev/null 2>&1; then
  metal_ok=1
fi

tmp_base="${TMPDIR:-/tmp}"
tmp_base="${tmp_base%/}"
[[ -n "$tmp_base" ]] || tmp_base="/tmp"
tmp="$(mktemp -d "$tmp_base/ba-compile-snow-shaders.XXXXXX")"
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

blood_flags=(--no-color)
if [[ "$frozen" -eq 1 ]]; then
  blood_flags+=(--frozen)
fi

(
  cd "$repo_root"
  BAKU_EMIT_SLANG_DIR="$slang_dir" "$blood_bin" "${blood_flags[@]}" test --engine native --release blood/ba-snow-gpu/shader_tests.blood -k "shader_sources"
)

# Fast POSIX awk string-literal encoder (escapes \, ", $, \t, \r, \n).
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
  ' "$file"
}

compile_one() {
  local kernel="$1"
  local slang="$slang_dir/snow__${kernel}.slang"
  local hash_file="$slang_dir/snow__${kernel}.hash"
  [[ -f "$slang" ]] || { echo "missing $slang" >&2; return 1; }
  [[ -f "$hash_file" ]] || { echo "missing $hash_file" >&2; return 1; }
  local hash
  hash="$(tr -d ' \t\r\n' < "$hash_file")"
  [[ "$hash" =~ ^[0-9a-fA-F]{64}$ ]] || { echo "invalid hash for $kernel: $hash" >&2; return 1; }

  local msl="$build_dir/${kernel}.metal"
  local air="$build_dir/${kernel}.air"
  local spv="$build_dir/${kernel}.spv"
  local frag="$build_dir/${kernel}.frag"

  (
    cd "$slang_dir"
    "$slangc" "snow__${kernel}.slang" -line-directive-mode none -g0 -O2 -Wno-56005 -entry cs_main -target metal -o "$msl"
  ) || { echo "slangc MSL failed for $kernel" >&2; return 1; }
  [[ -s "$msl" ]] || { echo "empty MSL for $kernel" >&2; return 1; }

  if [[ "$metal_ok" -eq 1 ]]; then
    xcrun metal -std=metal3.2 -fno-fast-math -ffp-contract=off -c "$msl" -o "$air" \
      || { echo "xcrun metal failed for $kernel" >&2; return 1; }
  fi

  (
    cd "$slang_dir"
    "$slangc" "snow__${kernel}.slang" -line-directive-mode none -g0 -O2 -entry cs_main -target spirv -profile spirv_1_5 -o "$spv"
  ) || { echo "slangc SPIR-V failed for $kernel" >&2; return 1; }
  [[ -s "$spv" ]] || { echo "empty SPIR-V for $kernel" >&2; return 1; }

  if [[ -n "$spirv_val" ]]; then
    "$spirv_val" --target-env vulkan1.3 "$spv" \
      || { echo "spirv-val failed for $kernel" >&2; return 1; }
  fi

  local b64 name
  b64="$(base64 < "$spv" | tr -d '\r\n')"
  [[ -n "$b64" ]] || { echo "base64 failed for $kernel" >&2; return 1; }
  name="$(printf '%s' "$kernel" | tr '[:lower:]' '[:upper:]')"

  {
    printf 'pub const HASH_%s: str = "%s"\n' "$name" "$hash"
    printf 'pub const MSL_%s: str = ' "$name"
    encode_blood_string "$msl" || { echo "encode failed for $kernel" >&2; return 1; }
    printf '\n'
    printf 'pub const SPV_%s_B64: str = "%s"\n\n' "$name" "$b64"
  } > "$frag"
}

export -f encode_blood_string compile_one
export slang_dir build_dir slangc spirv_val metal_ok

CORE_KERNELS=(
  grid_settle step_advance step_observe couple_step_advance
  deform_sdf_build_narrow_band contact_accumulate
)
LAYOUT_KERNELS=(
  layout_begin layout_forget layout_claim layout_plan layout_number
  layout_count layout_scan_bins layout_scan_chunk layout_scan_top layout_scan_block
  layout_move_particles layout_halo layout_number_halo layout_link layout_reach
  full_begin full_forget full_claim full_plan full_measure
  full_classify full_wake_near full_hold_ring full_order full_zero_cells
  full_count full_scan_cells full_scan_chunks full_scan_top full_scan_finish
  full_move_particles full_count_halo full_finish
)
MESH_KERNELS=(
  mesh_forget mesh_begin mesh_mark_full mesh_mark_interior mesh_claim
  mesh_number mesh_plan mesh_splat mesh_relax mesh_classify
  mesh_scan_chunk mesh_scan_top mesh_scan_finish mesh_emit_vertices mesh_emit_triangles
  couple_mesh_emit_vertices
)
REFINE_KERNELS=(
  refine_init_verts refine_init_verts_stain refine_plan_stain refine_flip_quads
  refine_count_v2t refine_scan_v2t_chunk refine_scan_v2t_mid refine_scan_v2t_top
  refine_scan_v2t_finish refine_fill_v2t refine_build_adj_and_normals refine_filter_normals
  refine_project_verts refine_finalize_normals refine_compute_cot_weights refine_diffuse_state
  refine_diffuse_stain_wet refine_diffuse_stain_only refine_unpremultiply_stain refine_dilate_stain_rgb
  refine_pack_refined refine_pack_refined_stain refine_block_hash refine_block_hash_coupled
)
AIR_KERNELS=(
  air_seed_flakes air_flakes air_shed air_grains air_deposit air_keep air_finish
  wind_init wind_voxelise wind_advect_forward wind_advect_correct
  wind_diverge wind_pressure_red wind_pressure_black wind_project
)
COUPLE_KERNELS=(
  couple_init_pore_grid couple_move_wet_layout couple_move_wet_full
  couple_snow_to_liquid_splat couple_snow_to_liquid_sdf couple_cool_free_liquid_particles
  couple_ingest_infiltration couple_darcy_richards_step couple_stefan_enthalpy_step
  couple_wake_from_liquid couple_liquid_to_snow_particles couple_commit_meltwater
  couple_collect_dead_slots couple_exfiltrate_pore_liquid couple_liquid_to_snow_grid
  couple_wick_stain
)

selected=()
selected_count=0
targets=()
add_group() {
  local g="$1"; shift
  if [[ "$group_filter" == "all" || "$group_filter" == "$g" ]]; then
    selected+=("$@")
    selected_count=$((selected_count + $#))
  fi
}
add_group core "${CORE_KERNELS[@]}"
add_group layout "${LAYOUT_KERNELS[@]}"
add_group mesh "${MESH_KERNELS[@]}"
add_group refine "${REFINE_KERNELS[@]}"
add_group air "${AIR_KERNELS[@]}"
add_group couple "${COUPLE_KERNELS[@]}"

if [[ "$selected_count" -gt 0 ]]; then
  printf '%s\n' "${selected[@]}" | xargs -P "$jobs" -I {} bash -c 'set -euo pipefail; compile_one "$1"' _ {}
fi

emit_group() {
  local g="$1"; shift
  [[ "$group_filter" == "all" || "$group_filter" == "$g" ]] || return 0
  local rel="blood/ba-snow-gpu/shaders_gen_${g}.blood"
  local out="$gen_dir/$rel"
  mkdir -p "$(dirname "$out")"
  {
    printf '// Generated by tools/compile-snow-shaders.sh (slangc %s). Do not edit by hand.\n\n' "$slang_ver"
    printf 'namespace ba_snow_gpu\n\n'
    local k
    for k in "$@"; do
      cat "$build_dir/${k}.frag"
    done
  } > "$out"
  targets+=("$rel")
}

emit_revision() {
  local rel="blood/ba-snow-gpu/revision_gen.blood"
  local out="$gen_dir/$rel"
  local hash_file="$slang_dir/snow__host_source.hash"
  [[ -f "$hash_file" ]] || die "missing $hash_file"
  local host_hash
  host_hash="$(tr -d ' \t\r\n' < "$hash_file")"
  [[ "$host_hash" =~ ^[0-9a-fA-F]{64}$ ]] || die "invalid host source hash: $host_hash"
  mkdir -p "$(dirname "$out")"
  {
    printf '// Generated by tools/compile-snow-shaders.sh (slangc %s). Do not edit by hand.\n\n' "$slang_ver"
    printf 'namespace ba_snow_gpu\n\n'
    printf 'pub const HOST_SOURCE_HASH: str = "%s"\n' "$host_hash"
  } > "$out"
  targets+=("$rel")
}

emit_group core "${CORE_KERNELS[@]}"
emit_group layout "${LAYOUT_KERNELS[@]}"
emit_group mesh "${MESH_KERNELS[@]}"
emit_group refine "${REFINE_KERNELS[@]}"
emit_group air "${AIR_KERNELS[@]}"
emit_group couple "${COUPLE_KERNELS[@]}"
emit_revision

if [[ "$check" -eq 1 ]]; then
  status=0
  for rel in "${targets[@]}"; do
    if [[ ! -f "$repo_root/$rel" ]]; then
      echo "compile-snow-shaders: missing $rel" >&2
      status=1
    elif ! diff -q "$repo_root/$rel" "$gen_dir/$rel" >/dev/null; then
      echo "compile-snow-shaders: $rel is out of date" >&2
      status=1
    fi
  done
  exit "$status"
fi

for rel in "${targets[@]}"; do
  dst="$repo_root/$rel"
  tmp_dst="$dst.tmp.$$"
  cp "$gen_dir/$rel" "$tmp_dst"
  mv -f "$tmp_dst" "$dst"
  tmp_dst=""
done

echo "compile-snow-shaders: compiled $selected_count kernels into ${#targets[@]} files (slangc $slang_ver, spirv-val=${spirv_val:-none}, metal=$metal_ok)" >&2
