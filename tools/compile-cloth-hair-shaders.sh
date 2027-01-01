#!/usr/bin/env bash
# Compile the Blood GPU cloth and hair compute programs to MSL and SPIR-V 1.5
# and regenerate blood/ba-{cloth,hair}-gpu/shaders_gen*.blood.
#
# Usage: tools/compile-cloth-hair-shaders.sh [--check] [--require-val]
#                                          [--pkg cloth|hair|all]
#                                          [--blood PATH] [--jobs N]
#                                          [--slang-dir DIR]
#
# Options:
#   --check         Generate into a temp dir and diff against the checked-in
#                   generated files; exit nonzero on drift or stale outputs.
#   --require-val   Fail when spirv-val is not available (otherwise validation is
#                   skipped when spirv-val is absent).
#   --pkg NAME      Only process cloth, hair, or all (default: all).
#   --blood PATH    Explicit Blood compiler path.
#   --jobs N        Parallel slangc workers (default: CPU count).
#   --slang-dir DIR Compile an already-emitted Slang directory instead of
#                   running the shader_sources emission tests. Every .slang is
#                   verified against its .hash sidecar (BLAKE3 of the .slang
#                   contents, computed via the Blood compiler) before compiling.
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

die() { echo "compile-cloth-hair-shaders: $*" >&2; exit 1; }

usage() {
  awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"
}

check=0
require_val=0
pkg_filter="all"
blood_bin=""
slang_dir_arg=""
jobs_arg=""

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
      [[ $# -ge 2 ]] || die "--pkg requires cloth|hair|all"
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
    --jobs)
      [[ $# -ge 2 ]] || die "--jobs requires a positive integer"
      jobs_arg="$2"
      shift 2
      ;;
    --jobs=*)
      jobs_arg="${1#*=}"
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
  all|cloth|hair) ;;
  *) die "invalid --pkg: $pkg_filter (expected cloth, hair, or all)" ;;
esac

os="$(uname -s)"

if [[ -z "$jobs_arg" ]]; then
  jobs=""
  if [[ "$os" == "Darwin" ]] && command -v sysctl >/dev/null 2>&1; then
    jobs="$(sysctl -n hw.ncpu 2>/dev/null || true)"
  elif command -v nproc >/dev/null 2>&1; then
    jobs="$(nproc 2>/dev/null || true)"
  fi
  case "$jobs" in
    ''|*[!0-9]*) jobs=4 ;;
  esac
  if [[ ${#jobs} -gt 9 ]]; then
    jobs=4
  fi
  jobs=$((10#$jobs))
  if [[ "$jobs" -lt 1 ]]; then
    jobs=4
  fi
else
  case "$jobs_arg" in
    ''|*[!0-9]*) die "--jobs must be a positive integer: $jobs_arg" ;;
  esac
  if [[ ${#jobs_arg} -gt 9 ]]; then
    die "--jobs is too large (at most 9 digits): $jobs_arg"
  fi
  jobs=$((10#$jobs_arg))
  if [[ "$jobs" -lt 1 ]]; then
    die "--jobs must be >= 1: $jobs_arg"
  fi
fi

abs_file() {
  local d
  d="$(cd "$(dirname "$1")" && pwd)"
  printf "%s/%s\n" "$d" "$(basename "$1")"
}

repo_root="$(cd "$(dirname "$0")/.." && pwd)"

if [[ -n "${BLOOD_DB:-}" && "$BLOOD_DB" != /* ]]; then
  db_dir="$(dirname "$BLOOD_DB")"
  if [[ -d "$db_dir" ]]; then
    BLOOD_DB="$(cd "$db_dir" && pwd)/$(basename "$BLOOD_DB")"
  else
    BLOOD_DB="$PWD/$BLOOD_DB"
  fi
  export BLOOD_DB
fi

tmp_base="${TMPDIR:-/tmp}"
tmp_base="${tmp_base%/}"
[[ -n "$tmp_base" ]] || tmp_base="/tmp"
tmp="$(mktemp -d "$tmp_base/ba-compile-cloth-hair.XXXXXX")"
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

build_dir="$tmp/build"
gen_dir="$tmp/gen"
mkdir -p "$build_dir" "$gen_dir"

if [[ -n "$slang_dir_arg" ]]; then
  [[ -d "$slang_dir_arg" ]] || die "--slang-dir is not a directory: $slang_dir_arg"
  slang_dir="$(cd "$slang_dir_arg" && pwd)"
else
  slang_dir="$tmp/slang"
  mkdir -p "$slang_dir"
fi

# Blood compiler lookup matching tools/build-blood-host.sh. Also required when
# --slang-dir is passed, to recompute BLAKE3 hashes of the emitted .slang files.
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
case "$blood_bin" in
  */*) ;;
  *) blood_bin="$(command -v "$blood_bin" 2>/dev/null || true)" ;;
esac
[[ -n "$blood_bin" && -x "$blood_bin" ]] || die "blood compiler is not executable: ${BLOOD:-$blood_bin}"
blood_bin="$(abs_file "$blood_bin")"

# Slang compiler lookup (SLANGC / PATH); expected version 2026.24.2.
expected_slang_ver="2026.24.2"
slangc="${SLANGC:-}"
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
  echo "compile-cloth-hair-shaders: warning: slangc version $slang_ver (expected $expected_slang_ver)" >&2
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

# Emit a standard double-quoted Blood string literal: escapes backslash, quote,
# dollar (Blood interpolation), and control whitespace; preserves trailing
# newline. Uses gsub/split tokens instead of a per-character loop and avoids
# backslash replacement ambiguity between awk implementations.
encode_blood_string() {
  local file="$1"
  local trailing=0
  if [[ -s "$file" ]]; then
    if [[ "$(tail -c 1 "$file" | od -An -tu1 | tr -d ' \t\r\n')" == "10" ]]; then
      trailing=1
    fi
  fi
  awk -v trailing="$trailing" '
    BEGIN {
      bs = sprintf("%c", 92)
      tab = sprintf("%c", 9)
      cr = sprintf("%c", 13)
      printf "\""
    }
    {
      if (NR > 1) printf "\\n"
      line = $0
      sent = ""
      for (c = 1; c < 256; c++) {
        if (c == 10) continue
        ch = sprintf("%c", c)
        if (index(line, ch) == 0) { sent = ch; break }
      }
      if (sent == "") sent = sprintf("%c", 1)
      gsub(/\\/, sent "b", line)
      gsub(/"/, sent "q", line)
      gsub(tab, sent "t", line)
      gsub(cr, sent "r", line)
      gsub(/\$/, sent "d", line)
      np = split(line, parts, sent)
      printf "%s", parts[1]
      for (i = 2; i <= np; i++) {
        code = substr(parts[i], 1, 1)
        rest = substr(parts[i], 2)
        if (code == "b") printf "%s%s", bs, bs
        else if (code == "q") printf "%s%s", bs, "\""
        else if (code == "t") printf "%s%s", bs, "t"
        else if (code == "r") printf "%s%s", bs, "r"
        else if (code == "d") printf "$$"
        printf "%s", rest
      }
    }
    END {
      if (trailing == 1) printf "\\n"
      printf "\""
    }
  ' "$file"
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
                std.sys.Stdio.eprintln("compile-cloth-hair-shaders: BA_SLANG_HASH_LIST is not set")
                return 2u8
            }
        }
        let raw = try {
            std.sys.Fs.read_text(list_path.clone())?
        } catch {
            _ => {
                std.sys.Stdio.eprintln("compile-cloth-hair-shaders: cannot read hash list ${list_path}")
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
                std.sys.Stdio.eprintln("compile-cloth-hair-shaders: malformed hash list line: ${line}")
                bad = bad + 1u64
                continue
            }
            let expected = std.text.ascii_lower_str(std.text.trim(parts[0].clone()))
            let path = parts[1].clone()
            let text = try {
                std.sys.Fs.read_text(path.clone())?
            } catch {
                _ => {
                    std.sys.Stdio.eprintln("compile-cloth-hair-shaders: cannot read ${path} listed in ${list_path}")
                    bad = bad + 1u64
                    continue
                }
            }
            let actual = std.enc.hex_32(std.hash.blake3(std.bytes.of_str(text).view_of()))
            if actual != expected {
                std.sys.Stdio.eprintln("compile-cloth-hair-shaders: --slang-dir hash mismatch for ${path}: .hash says ${expected}, actual BLAKE3 of .slang is ${actual}")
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

compile_kernel_job() {
  local pkg="$1" kernel="$2"
  local slang_file="$slang_dir/${pkg}__${kernel}.slang"
  local hash_file="$slang_dir/${pkg}__${kernel}.hash"
  local upper msl air spv frag hash base
  upper="$(printf '%s' "$kernel" | tr '[:lower:]' '[:upper:]')"
  hash="$(tr -d ' \t\r\n' < "$hash_file")"
  if ! [[ "$hash" =~ ^[0-9a-fA-F]{64}$ ]]; then
    echo "invalid hash for $pkg/$kernel in $hash_file: '$hash' (expected 64 hex chars)" >&2
    return 1
  fi
  msl="$build_dir/${pkg}__${kernel}.metal"
  air="$build_dir/${pkg}__${kernel}.air"
  spv="$build_dir/${pkg}__${kernel}.spv"
  frag="$build_dir/${pkg}__${kernel}.frag"
  base="${slang_file##*/}"

  # -line-directive-mode none keeps MSL free of temporary source paths so the
  # checked-in generated string is deterministic.
  (
    cd "$slang_dir"
    "$slangc" "$base" -line-directive-mode none -g0 -O2 -Wno-56005 -entry cs_main -target metal -o "$msl"
  )
  if [[ ! -s "$msl" ]]; then
    echo "slangc produced no MSL for $pkg/$kernel" >&2
    return 1
  fi

  if [[ "$metal_ok" -eq 1 ]]; then
    xcrun metal -std=metal3.2 -fno-fast-math -ffp-contract=off -c "$msl" -o "$air"
  fi

  (
    cd "$slang_dir"
    "$slangc" "$base" -line-directive-mode none -g0 -O2 -entry cs_main -target spirv -profile spirv_1_5 -o "$spv"
  )
  if [[ ! -s "$spv" ]]; then
    echo "slangc produced no SPIR-V for $pkg/$kernel" >&2
    return 1
  fi

  if [[ -n "$spirv_val" ]]; then
    "$spirv_val" --target-env vulkan1.3 "$spv"
  fi

  rm -f "$frag"
  {
    printf 'pub const HASH_%s: str = "%s"\n' "$upper" "$hash"
    printf 'pub const MSL_%s: str = ' "$upper"
    encode_blood_string "$msl"
    printf '\n'
    printf 'pub const SPV_%s_B64: str = "' "$upper"
    base64 < "$spv" | tr -d '\r\n'
    printf '"\n\n'
  } > "$frag"
  if [[ ! -s "$frag" ]]; then
    echo "failed to write generated fragment for $pkg/$kernel" >&2
    return 1
  fi
}

job_pids=()
job_names=()
compile_failed=0

drain_one_job() {
  local pid="${job_pids[0]}"
  local name="${job_names[0]}"
  local st=0
  if wait "$pid"; then
    st=0
  else
    st=$?
  fi
  if [[ ${#job_pids[@]} -eq 1 ]]; then
    job_pids=()
    job_names=()
  else
    job_pids=("${job_pids[@]:1}")
    job_names=("${job_names[@]:1}")
  fi
  if [[ "$st" -ne 0 ]]; then
    local jpkg="${name%% *}"
    local jkernel="${name#* }"
    local log="$build_dir/${jpkg}__${jkernel}.log"
    echo "compile-cloth-hair-shaders: failed to compile $jpkg/$jkernel" >&2
    if [[ -f "$log" ]]; then
      cat "$log" >&2
    fi
    compile_failed=1
  fi
}

emit_pkg_slang() {
  local pkg="$1"
  local test_file=""
  case "$pkg" in
    cloth) test_file="blood/ba-cloth-gpu/shader_emit_tests.blood" ;;
    hair) test_file="blood/ba-hair-gpu/shader_emit_tests.blood" ;;
  esac
  (
    cd "$repo_root"
    BAKU_EMIT_SLANG_DIR="$slang_dir" "$blood_bin" --no-color test --engine native "$test_file" -k "shader_sources"
  ) || die "emission failed for $pkg ($test_file)"
}

targets=()

process_pkg() {
  local pkg="$1"
  local manifest="$slang_dir/${pkg}__manifest.txt"
  [[ -f "$manifest" ]] || die "missing emitted manifest ${pkg}__manifest.txt in $slang_dir (shader_sources did not emit it)"

  local -a m_groups
  local -a m_kernels
  m_groups=()
  m_kernels=()
  local line group kernel extra i j found dup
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
    for ((i=0; i<${#m_kernels[@]}; i++)); do
      if [[ "${m_kernels[i]}" == "$kernel" ]]; then
        dup=1
      fi
    done
    [[ "$dup" -eq 0 ]] || die "duplicate kernel '$kernel' in $manifest"
    m_groups+=("$group")
    m_kernels+=("$kernel")
  done < "$manifest"

  [[ ${#m_kernels[@]} -gt 0 ]] || die "empty manifest: $manifest"

  for ((i=0; i<${#m_kernels[@]}; i++)); do
    kernel="${m_kernels[i]}"
    [[ -f "$slang_dir/${pkg}__${kernel}.slang" ]] || die "missing emitted ${pkg}__${kernel}.slang in $slang_dir"
    [[ -f "$slang_dir/${pkg}__${kernel}.hash" ]] || die "missing emitted ${pkg}__${kernel}.hash in $slang_dir"
  done

  if [[ -n "$slang_dir_arg" ]]; then
    local list_file="$build_dir/${pkg}__hash_list.txt"
    local slang_file hash_file hash_line
    : > "$list_file"
    for ((i=0; i<${#m_kernels[@]}; i++)); do
      kernel="${m_kernels[i]}"
      slang_file="$slang_dir/${pkg}__${kernel}.slang"
      hash_file="$slang_dir/${pkg}__${kernel}.hash"
      case "$slang_file" in
        *$'\t'*|*$'\n'*|*$'\r'*) die "unsupported control character in --slang-dir path: $slang_file" ;;
      esac
      hash_line="$(tr -d ' \t\r\n' < "$hash_file")"
      if ! [[ "$hash_line" =~ ^[0-9a-fA-F]{64}$ ]]; then
        die "invalid hash for $pkg/$kernel in $hash_file: '$hash_line' (expected 64 hex chars)"
      fi
      printf '%s\t%s\n' "$hash_line" "$slang_file" >> "$list_file"
    done
    run_slang_hash_verify "$list_file"
  fi

  job_pids=()
  job_names=()
  compile_failed=0
  local pid
  for ((i=0; i<${#m_kernels[@]}; i++)); do
    kernel="${m_kernels[i]}"
    while [[ ${#job_pids[@]} -ge $jobs ]]; do
      drain_one_job
    done
    ( compile_kernel_job "$pkg" "$kernel" ) >"$build_dir/${pkg}__${kernel}.log" 2>&1 &
    pid=$!
    job_pids+=("$pid")
    job_names+=("$pkg $kernel")
  done
  while [[ ${#job_pids[@]} -gt 0 ]]; do
    drain_one_job
  done
  if [[ "$compile_failed" -ne 0 ]]; then
    die "one or more shader compilations failed"
  fi

  local -a groups
  groups=()
  for ((i=0; i<${#m_groups[@]}; i++)); do
    group="${m_groups[i]}"
    found=0
    for ((j=0; j<${#groups[@]}; j++)); do
      if [[ "${groups[j]}" == "$group" ]]; then
        found=1
      fi
    done
    if [[ "$found" -eq 0 ]]; then
      groups+=("$group")
    fi
  done

  local only_main=0
  if [[ ${#groups[@]} -eq 1 && "${groups[0]}" == "main" ]]; then
    only_main=1
  fi

  local namespace="ba_${pkg}_gpu"
  local rel out gi ki
  for ((gi=0; gi<${#groups[@]}; gi++)); do
    group="${groups[gi]}"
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
      for ((ki=0; ki<${#m_kernels[@]}; ki++)); do
        if [[ "${m_groups[ki]}" == "$group" ]]; then
          cat "$build_dir/${pkg}__${m_kernels[ki]}.frag"
        fi
      done
    } > "$out"
    targets+=("$rel")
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
}

selected_pkgs=()
case "$pkg_filter" in
  all) selected_pkgs=(cloth hair) ;;
  cloth) selected_pkgs=(cloth) ;;
  hair) selected_pkgs=(hair) ;;
esac

if [[ -z "$slang_dir_arg" ]]; then
  for ((i=0; i<${#selected_pkgs[@]}; i++)); do
    emit_pkg_slang "${selected_pkgs[i]}"
  done
fi

for ((i=0; i<${#selected_pkgs[@]}; i++)); do
  process_pkg "${selected_pkgs[i]}"
done

stale_status=0
for ((i=0; i<${#selected_pkgs[@]}; i++)); do
  pkg="${selected_pkgs[i]}"
  pkg_rel_dir="blood/ba-${pkg}-gpu"
  for f in "$repo_root/$pkg_rel_dir"/shaders_gen*.blood; do
    [[ -e "$f" ]] || continue
    base="${f##*/}"
    rel="$pkg_rel_dir/$base"
    expected=0
    for ((j=0; j<${#targets[@]}; j++)); do
      if [[ "${targets[j]}" == "$rel" ]]; then
        expected=1
      fi
    done
    if [[ "$expected" -eq 0 ]]; then
      if [[ "$check" -eq 1 ]]; then
        echo "compile-cloth-hair-shaders: stale generated file $rel; run tools/compile-cloth-hair-shaders.sh" >&2
        stale_status=1
      else
        first_line="$(head -n 1 "$f" || true)"
        case "$first_line" in
          "// Generated by tools/compile-cloth-hair-shaders.sh "*)
            rm -f "$f"
            echo "compile-cloth-hair-shaders: removed stale $rel" >&2
            ;;
          *)
            die "refusing to remove unexpected file $rel (not generated by this script)"
            ;;
        esac
      fi
    fi
  done
done

if [[ "$check" -eq 1 ]]; then
  status="$stale_status"
  for ((i=0; i<${#targets[@]}; i++)); do
    rel="${targets[i]}"
    gen="$gen_dir/$rel"
    checked="$repo_root/$rel"
    if [[ ! -f "$checked" ]]; then
      echo "compile-cloth-hair-shaders: missing checked-in $rel" >&2
      status=1
      continue
    fi
    if ! diff -u "$checked" "$gen"; then
      echo "compile-cloth-hair-shaders: $rel is out of date; run tools/compile-cloth-hair-shaders.sh" >&2
      status=1
    fi
  done
  exit "$status"
fi

for ((i=0; i<${#targets[@]}; i++)); do
  rel="${targets[i]}"
  dst="$repo_root/$rel"
  mkdir -p "$(dirname "$dst")"
  tmp_dst="$dst.tmp.$$"
  cp "$gen_dir/$rel" "$tmp_dst"
  mv -f "$tmp_dst" "$dst"
  tmp_dst=""
done

echo "compile-cloth-hair-shaders: updated ${targets[*]}" >&2