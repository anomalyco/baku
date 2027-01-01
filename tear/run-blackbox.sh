#!/usr/bin/env bash
# tear/run-blackbox.sh: run the zero-internal-dependency black-box Tear suite
# (tear/blackbox) against the shipped pure-Blood `ba` and `ba-daemon` by default,
# or against ANY directory containing `ba` and `ba-daemon` via --bin-dir.
#
# Usage:
#   tear/run-blackbox.sh [--with-cloud-mock] [--gpu]
#   tear/run-blackbox.sh --bin-dir /path/to/bin
#   BA_TEAR_BIN_DIR=/path/to/bin tear/run-blackbox.sh
#   tear/run-blackbox.sh --bin-dir /path/to/bin --cloud-bin-dir /path/to/cloud-bin
#   tear/run-blackbox.sh --p2p-relay-bin /path/to/p2p-relay [--require-p2p-relay]
#   tear/run-blackbox.sh --track t04_snapshots_mvcc
#   tear/run-blackbox.sh --pbt-only | --mbt-only
#   tear/run-blackbox.sh --plant-bug-check
#   tear/run-blackbox.sh --mbt-runs 10 --mbt-time 5m -- --test bb_t04_snapshots
#
# When neither --bin-dir nor BA_TEAR_BIN_DIR is given, builds the pure-Blood
# `ba` and `ba-daemon` via tools/build-blood-host.sh into
# $CARGO_TARGET_DIR/blood-host (plus $CARGO_TARGET_DIR/blood-host-cloud when
# --with-cloud-mock is requested).
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"
export PATH="$HOME/.cargo/bin:$PATH"
export CARGO_NET_GIT_FETCH_WITH_CLI=true

manifest="$repo_root/tear/blackbox/Cargo.toml"
bin_dir="${BA_TEAR_BIN_DIR:-}"
cloud_bin_dir="${BA_TEAR_CLOUD_BIN_DIR:-}"
p2p_relay_bin="${BA_TEAR_P2P_RELAY:-${BAKU_P2P_RELAY_BIN:-}}"
gpu=0
run_pbt=1
run_mbt=1
plant_bug_check=0
require_cloud_mock=0
build_cloud_mock=0
require_p2p_relay=0
threads="${BA_TEAR_THREADS:-4}"
mbt_runs="${BA_TEAR_MBT_RUNS:-6}"
mbt_time="${BA_TEAR_MBT_TIME:-15m}"
mbt_jobs="${BA_TEAR_MBT_JOBS:-2}"
tracks=()
tear_args=()
pbt_filter=()

usage() {
  sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bin-dir) bin_dir="$2"; shift 2 ;;
    --bin-dir=*) bin_dir="${1#*=}"; shift ;;
    --cloud-bin-dir) cloud_bin_dir="$2"; shift 2 ;;
    --cloud-bin-dir=*) cloud_bin_dir="${1#*=}"; shift ;;
    --p2p-relay-bin) p2p_relay_bin="$2"; shift 2 ;;
    --p2p-relay-bin=*) p2p_relay_bin="${1#*=}"; shift ;;
    --require-p2p-relay) require_p2p_relay=1; shift ;;
    --gpu) gpu=1; shift ;;
    --pbt-only) run_pbt=1; run_mbt=0; shift ;;
    --mbt-only) run_pbt=0; run_mbt=1; shift ;;
    --plant-bug-check) plant_bug_check=1; run_pbt=0; run_mbt=1; shift ;;
    --require-cloud-mock) require_cloud_mock=1; shift ;;
    --with-cloud-mock) build_cloud_mock=1; shift ;;
    --threads) threads="$2"; shift 2 ;;
    --mbt-runs) mbt_runs="$2"; shift 2 ;;
    --mbt-time) mbt_time="$2"; shift 2 ;;
    --mbt-jobs) mbt_jobs="$2"; shift 2 ;;
    --track) tracks+=("$2"); shift 2 ;;
    --filter) pbt_filter+=("$2"); shift 2 ;;
    -h|--help) usage ;;
    --) shift; tear_args+=("$@"); break ;;
    *) echo "run-blackbox.sh: unknown option: $1" >&2; exit 2 ;;
  esac
done

# Keep the black-box crate's target directory separate from the engine build when
# both CARGO_TARGET_DIR and BA_TEAR_BB_TARGET_DIR are set, so it never forces or
# contends with a Baku Rust workspace build.
engine_target_dir="${CARGO_TARGET_DIR:-${BA_TEAR_BB_TARGET_DIR:-$repo_root/target}}"
bb_target_dir="${BA_TEAR_BB_TARGET_DIR:-$engine_target_dir}"
export CARGO_TARGET_DIR="$bb_target_dir"
export PBT_FAILURE_DIR="${PBT_FAILURE_DIR:-none}"

# 1. Dependency-purity gate: zero path dependencies and zero internal Baku crates.
if grep -nE '^\s*(ba-[A-Za-z0-9_-]+|ufbx-write)\s*=|\{[^}]*\bpath\s*=|path\s*=\s*"\.\.' "$manifest" >/dev/null; then
  echo "run-blackbox.sh: FAIL: $manifest references an internal Baku crate or parent path" >&2
  exit 1
fi
if [[ -f "$repo_root/tear/blackbox/Cargo.lock" ]]; then
  bad_pkgs=$(awk '
    /^\[\[package\]\]/ { name=""; src="" }
    /^name = / { gsub(/"/, "", $3); name=$3 }
    /^source = / { src=$3 }
    /^$/ {
      if (name != "" && name != "ba-tear-blackbox" && (name ~ /^ba-/ || name == "ufbx-write" || src == "")) {
        print name
      }
      name=""; src=""
    }
    END {
      if (name != "" && name != "ba-tear-blackbox" && (name ~ /^ba-/ || name == "ufbx-write" || src == "")) {
        print name
      }
    }
  ' "$repo_root/tear/blackbox/Cargo.lock")
  if [[ -n "$bad_pkgs" ]]; then
    echo "run-blackbox.sh: FAIL: forbidden internal/path packages in tear/blackbox/Cargo.lock: $bad_pkgs" >&2
    exit 1
  fi
fi

# Resolve the optional real `p2p-relay` binary used by the relay/backpressure tests
# before any host build so validation failures exit immediately.
p2p_relay_configured=0
if [[ -n "$p2p_relay_bin" ]]; then
  p2p_relay_configured=1
elif command -v p2p-relay >/dev/null 2>&1; then
  p2p_relay_bin="$(command -v p2p-relay)"
fi
if [[ -n "$p2p_relay_bin" ]]; then
  if [[ ! -x "$p2p_relay_bin" ]]; then
    echo "run-blackbox.sh: p2p-relay binary is not executable: $p2p_relay_bin" >&2
    if [[ "$require_p2p_relay" -eq 1 || "$p2p_relay_configured" -eq 1 ]]; then
      exit 2
    fi
    p2p_relay_bin=""
  else
    p2p_relay_bin="$(cd "$(dirname "$p2p_relay_bin")" && pwd)/$(basename "$p2p_relay_bin")"
    export BA_TEAR_P2P_RELAY="$p2p_relay_bin"
  fi
fi
if [[ "$require_p2p_relay" -eq 1 ]]; then
  if [[ -z "$p2p_relay_bin" || ! -x "$p2p_relay_bin" ]]; then
    echo "run-blackbox.sh: --require-p2p-relay set, but no executable p2p-relay found (pass --p2p-relay-bin or set BA_TEAR_P2P_RELAY)" >&2
    exit 2
  fi
  export BA_TEAR_REQUIRE_P2P_RELAY=1
fi

# Resolve the pinned Blood compiler before building so the pure-Blood host build
# and the black-box tests share the exact same compiler.
pinned_blood_ver="$(sed -n 's/^version = "\(.*\)"/\1/p' "$repo_root/tools/blood-toolchain.toml" 2>/dev/null | head -n 1)"
pinned_blood_ver="${pinned_blood_ver:-0.0.30}"
if [[ -z "${BA_TEAR_BLOOD_BIN:-}" ]]; then
  if [[ -n "${BLOOD:-}" ]]; then
    export BA_TEAR_BLOOD_BIN="$BLOOD"
  elif [[ -n "${BA_BLOOD_BIN:-}" ]]; then
    export BA_TEAR_BLOOD_BIN="$BA_BLOOD_BIN"
  elif [[ -x "$HOME/.local/share/blood-$pinned_blood_ver/blood" ]]; then
    export BA_TEAR_BLOOD_BIN="$HOME/.local/share/blood-$pinned_blood_ver/blood"
  elif [[ -x "$HOME/.blood/toolchains/v$pinned_blood_ver/blood" ]]; then
    export BA_TEAR_BLOOD_BIN="$HOME/.blood/toolchains/v$pinned_blood_ver/blood"
  fi
fi

# 2. Resolve or build target pure-Blood `ba` + `ba-daemon`.
if [[ -z "$bin_dir" ]]; then
  blood_flag=()
  [[ -n "${BA_TEAR_BLOOD_BIN:-}" ]] && blood_flag=(--blood "$BA_TEAR_BLOOD_BIN")
  host_out="$engine_target_dir/blood-host"
  echo "[blackbox] no --bin-dir given; building pure-Blood ba and ba-daemon into $host_out..." >&2
  CARGO_TARGET_DIR="$engine_target_dir" BLOOD_FROZEN=1 \
    "$repo_root/tools/build-blood-host.sh" --out "$host_out" ${blood_flag[@]+"${blood_flag[@]}"}
  bin_dir="$host_out/bin"
  if [[ "$build_cloud_mock" -eq 1 && -z "$cloud_bin_dir" ]]; then
    cloud_out="$engine_target_dir/blood-host-cloud"
    echo "[blackbox] --with-cloud-mock: building pure-Blood cloud-mock host into $cloud_out..." >&2
    CARGO_TARGET_DIR="$engine_target_dir" BLOOD_FROZEN=1 \
      "$repo_root/tools/build-blood-host.sh" --out "$cloud_out" --cloud-mock ${blood_flag[@]+"${blood_flag[@]}"}
    cloud_bin_dir="$cloud_out/bin"
  fi
fi

bin_dir="$(cd "$bin_dir" && pwd)"
if [[ ! -x "$bin_dir/ba" || ! -x "$bin_dir/ba-daemon" ]]; then
  echo "run-blackbox.sh: expected executable ba and ba-daemon in $bin_dir" >&2
  exit 2
fi
bin_prefix="$(dirname "$bin_dir")"
case "$(uname -s)" in
  Darwin) shlib_ext="dylib" ;;
  *) shlib_ext="so" ;;
esac

# Verify companion lib/libba_ffi.{so,dylib} when `ba` dynamically links it.
needs_ffi=0
if [[ "$shlib_ext" == "so" ]] && command -v readelf >/dev/null 2>&1; then
  readelf -d "$bin_dir/ba" 2>/dev/null | grep -q "(NEEDED).*\[libba_ffi\.so\]" && needs_ffi=1 || true
elif [[ "$shlib_ext" == "dylib" ]] && command -v otool >/dev/null 2>&1; then
  otool -L "$bin_dir/ba" 2>/dev/null | grep -q "libba_ffi\.dylib" && needs_ffi=1 || true
fi
if [[ "$needs_ffi" -eq 1 && ! -f "$bin_prefix/lib/libba_ffi.$shlib_ext" && ! -f "$bin_dir/libba_ffi.$shlib_ext" ]]; then
  echo "run-blackbox.sh: $bin_dir/ba links libba_ffi.$shlib_ext, expected $bin_prefix/lib/libba_ffi.$shlib_ext" >&2
  exit 2
fi

# The caller's BLOOD_DB (if any) belongs to the repo workspace used above;
# do not leak it into temporary fixture workspaces built during tests.
unset BLOOD_DB

export BA_TEAR_BIN_DIR="$bin_dir"
export BA_TEAR_GPU="$gpu"

# Forward and auto-discover companion paths into BA_TEAR_* so they survive host env scrubbing.
baku_data_dir="${XDG_DATA_HOME:-$HOME/.local/share}/baku"
if [[ -z "${BA_TEAR_CYCLES_WORKER:-}" ]]; then
  if [[ -n "${BA_CYCLES_WORKER:-}" ]]; then
    export BA_TEAR_CYCLES_WORKER="$BA_CYCLES_WORKER"
  elif [[ -n "${BA_CORE_CYCLES_WORKER:-}" ]]; then
    export BA_TEAR_CYCLES_WORKER="$BA_CORE_CYCLES_WORKER"
  else
    for cand in \
      "$bin_prefix/lib/cycles/ba-cycles-worker" \
      "$repo_root/build/ba-cycles-worker/package/ba-cycles-worker" \
      "$repo_root/dist/native/cycles/ba-cycles-worker" \
      "$baku_data_dir/current/lib/cycles/ba-cycles-worker" \
      "$HOME/.local/share/baku/current/lib/cycles/ba-cycles-worker"; do
      if [[ -x "$cand" ]]; then
        export BA_TEAR_CYCLES_WORKER="$cand"
        break
      fi
    done
  fi
fi
if [[ -z "${BA_TEAR_EDIT_LIB_DIR:-}" ]]; then
  if [[ -n "${BAKU_EDIT_LIB_DIR:-}" ]]; then
    export BA_TEAR_EDIT_LIB_DIR="$BAKU_EDIT_LIB_DIR"
  else
    for cand in \
      "$bin_prefix/lib/edit" \
      "$repo_root/build/edit" \
      "$repo_root/dist/native/edit" \
      "$baku_data_dir/current/lib/edit" \
      "$HOME/.local/share/baku/current/lib/edit"; do
      if [[ -f "$cand/libba_media.$shlib_ext" ]]; then
        export BA_TEAR_EDIT_LIB_DIR="$cand"
        break
      fi
    done
  fi
fi
if [[ -z "${BA_TEAR_BLOOD_SDK:-}" ]]; then
  if [[ -n "${BAKU_BLOOD_SDK:-}" ]]; then
    export BA_TEAR_BLOOD_SDK="$BAKU_BLOOD_SDK"
  elif [[ -f "$bin_prefix/bindings/blood/baku.blood" ]]; then
    export BA_TEAR_BLOOD_SDK="$bin_prefix/bindings/blood"
  elif [[ -f "$repo_root/bindings/blood/baku.blood" ]]; then
    export BA_TEAR_BLOOD_SDK="$repo_root/bindings/blood"
  fi
fi
if [[ -n "${TMPDIR:-}" && -z "${BA_TEAR_TMPDIR:-}" ]]; then
  export BA_TEAR_TMPDIR="$TMPDIR"
fi

supports_cloud_mock() {
  local d="$1"
  [[ -x "$d/ba" ]] || return 1
  if grep -qa 'BAKU_FARM_MOCK_HTTP' "$d/ba"; then return 0; fi
  local p
  p="$(dirname "$d")"
  for lib in libba_ffi.so libba_ffi.dylib; do
    if [[ -f "$p/lib/$lib" ]] && grep -qa "$lib" "$d/ba" && grep -qa 'BAKU_FARM_MOCK_HTTP' "$p/lib/$lib"; then
      return 0
    fi
  done
  return 1
}

cloud_mock=0
if [[ -n "$cloud_bin_dir" ]]; then
  cloud_bin_dir="$(cd "$cloud_bin_dir" && pwd)"
  if ! supports_cloud_mock "$cloud_bin_dir"; then
    echo "run-blackbox.sh: --cloud-bin-dir $cloud_bin_dir does not support BAKU_FARM_MOCK_HTTP" >&2
    exit 2
  fi
  export BA_TEAR_CLOUD_BIN_DIR="$cloud_bin_dir"
  cloud_mock=1
elif supports_cloud_mock "$bin_dir"; then
  cloud_mock=1
fi
if [[ "$require_cloud_mock" -eq 1 && "$cloud_mock" -eq 0 ]]; then
  echo "run-blackbox.sh: --require-cloud-mock set, but no BAKU_FARM_MOCK_HTTP-capable ba found" >&2
  exit 2
fi
export BA_TEAR_CLOUD_MOCK="$cloud_mock"

echo "[blackbox] bin_dir=$BA_TEAR_BIN_DIR gpu=$gpu cloud_mock=$cloud_mock p2p_relay=${BA_TEAR_P2P_RELAY:-none} blood=${BA_TEAR_BLOOD_BIN:-auto} sdk=${BA_TEAR_BLOOD_SDK:-auto} cycles=${BA_TEAR_CYCLES_WORKER:-none} edit=${BA_TEAR_EDIT_LIB_DIR:-none}" >&2

# 3. Ensure pinned tear-cli is installed when running MBT.
rev=$(sed -n 's/^tear-host = .*rev = "\([0-9a-f]*\)".*/\1/p' "$manifest")
tear_bin="$HOME/.cache/tear-cli-${rev:0:7}/bin/tear"
if [[ "$run_mbt" -eq 1 && ! -x "$tear_bin" ]]; then
  cargo install --locked --git https://github.com/anomalyco/tear --rev "$rev" \
    --root "$HOME/.cache/tear-cli-${rev:0:7}" tear-cli
fi

# 4. Build the black-box host binary (and test binaries when running PBT).
if [[ "$run_mbt" -eq 1 || "$gpu" -eq 1 ]]; then
  cargo build --release --manifest-path "$manifest" --bin ba-tear-bb
fi
host_bin="$CARGO_TARGET_DIR/release/ba-tear-bb"
export TEAR_CALL_TIMEOUT_MS="${TEAR_CALL_TIMEOUT_MS:-60000}"

run_inner() {
  local rc=0
  if [[ "$run_pbt" -eq 1 ]]; then
    local test_flags=()
    for tr in ${tracks[@]+"${tracks[@]}"}; do
      test_flags+=(--test "$tr")
    done
    if [[ "$gpu" -eq 1 ]]; then
      echo "[blackbox] running GPU PBT/integration tests (serial, --test-threads=1)..." >&2
      local gpu_skip=()
      if [[ "$cloud_mock" -eq 0 ]]; then
        gpu_skip+=(--skip cloud_mock_)
      fi
      local gpu_targets=(--tests)
      if [[ ${#test_flags[@]} -gt 0 ]]; then
        gpu_targets=("${test_flags[@]}")
      fi
      cargo test --no-fail-fast --manifest-path "$manifest" "${gpu_targets[@]}" -- \
        --ignored --test-threads=1 gpu_ ${gpu_skip[@]+"${gpu_skip[@]}"} ${pbt_filter[@]+"${pbt_filter[@]}"} || rc=1
    else
      if [[ ${#tracks[@]} -gt 0 ]]; then
        local t_threads="$threads"
        for tr in "${tracks[@]}"; do
          if [[ "$tr" == t22_* || "$tr" == t23_* || "$tr" == t24_* || "$tr" == t25_* || "$tr" == t26_* ]]; then
            t_threads=1
          fi
        done
        echo "[blackbox] running selected GPU-free PBT/integration tests (--test-threads=$t_threads)..." >&2
        cargo test --no-fail-fast --manifest-path "$manifest" "${test_flags[@]}" -- \
          --test-threads="$t_threads" ${pbt_filter[@]+"${pbt_filter[@]}"} || rc=1
      else
        local core_flags=() farm_flags=()
        for tf in "$repo_root"/tear/blackbox/tests/*.rs; do
          [[ -f "$tf" ]] || continue
          local tname
          tname="$(basename "$tf" .rs)"
          case "$tname" in
            t22_*|t23_*|t24_*|t25_*|t26_*) farm_flags+=(--test "$tname") ;;
            *) core_flags+=(--test "$tname") ;;
          esac
        done
        if [[ ${#core_flags[@]} -gt 0 ]]; then
          echo "[blackbox] running GPU-free core PBT/integration tests (--test-threads=$threads)..." >&2
          cargo test --no-fail-fast --manifest-path "$manifest" "${core_flags[@]}" -- \
            --test-threads="$threads" ${pbt_filter[@]+"${pbt_filter[@]}"} || rc=1
        fi
        if [[ ${#farm_flags[@]} -gt 0 ]]; then
          echo "[blackbox] running GPU-free multi-process farm tests (--test-threads=1)..." >&2
          cargo test --no-fail-fast --manifest-path "$manifest" "${farm_flags[@]}" -- \
            --test-threads=1 ${pbt_filter[@]+"${pbt_filter[@]}"} || rc=1
        fi
      fi
      if [[ "$cloud_mock" -eq 1 ]]; then
        local cloud_targets=()
        local all_cloud=(t25_farm_cloud_broker t25_farm_cloud_deep t26_farm_chaos_monkey)
        if [[ ${#tracks[@]} -gt 0 ]]; then
          for ct in "${all_cloud[@]}"; do
            [[ -f "$repo_root/tear/blackbox/tests/$ct.rs" ]] || continue
            for tr in "${tracks[@]}"; do
              if [[ "$tr" == "$ct" || ( "$tr" == *cloud* && "$ct" == *"$tr"* ) ]]; then
                cloud_targets+=(--test "$ct")
                break
              fi
            done
          done
        else
          for ct in "${all_cloud[@]}"; do
            [[ -f "$repo_root/tear/blackbox/tests/$ct.rs" ]] && cloud_targets+=(--test "$ct")
          done
        fi
        if [[ ${#cloud_targets[@]} -gt 0 ]]; then
          echo "[blackbox] running cloud-mock HTTP stand-in tests (--test-threads=1)..." >&2
          cargo test --no-fail-fast --manifest-path "$manifest" "${cloud_targets[@]}" -- \
            --ignored --test-threads=1 cloud_mock_ --skip gpu_ ${pbt_filter[@]+"${pbt_filter[@]}"} || rc=1
        fi
      fi
    fi
  fi

  if [[ "$run_mbt" -eq 1 ]]; then
    local count
    count="$("$host_bin" --count)"
    if [[ "$count" -eq 0 ]]; then
      echo "[blackbox] ba-tear-bb serves 0 MBT models for gpu=$gpu cloud_mock=$cloud_mock" >&2
    elif [[ "$plant_bug_check" -eq 1 ]]; then
      echo "[blackbox] running --plant-bug negative verification across MBT models..." >&2
      local checked=0 missed=0
      while IFS=$'\t' read -r id bug_col; do
        local bug="${bug_col#bug=}"
        [[ "$bug" == "-" || -z "$bug" ]] && continue
        if [[ ${#tracks[@]} -gt 0 ]]; then
          local matched=0
          for tr in "${tracks[@]}"; do
            local prefix="bb_${tr%%_*}_"
            if [[ "$id" == "$prefix"* ]]; then matched=1; break; fi
          done
          [[ "$matched" -eq 1 ]] || continue
        fi
        checked=$((checked + 1))
        local pb_out pb_rc=0
        pb_out="$("$tear_bin" test --host "$host_bin" --test "$id" --plant-bug --no-shrink --runs 25 --time 90s --jobs 1 2>&1)" || pb_rc=$?
        if [[ "$pb_rc" -eq 0 ]]; then
          echo "[blackbox] FAIL: --plant-bug ($bug) was NOT caught by $id" >&2
          missed=$((missed + 1))
        elif grep -q 'failed:' <<<"$pb_out"; then
          local reason
          reason="$(grep -m1 'failed:' <<<"$pb_out" | sed 's/^[[:space:]]*//')"
          echo "[blackbox] OK: $id caught planted bug '$bug' ($reason)" >&2
        else
          echo "[blackbox] FAIL: $id exited $pb_rc without a failure assertion for '$bug'" >&2
          printf '%s\n' "$pb_out" | tail -n 5 >&2
          missed=$((missed + 1))
        fi
      done < <("$host_bin" --list)
      echo "[blackbox] plant-bug summary: checked=$checked caught=$((checked - missed)) missed=$missed" >&2
      [[ "$missed" -eq 0 && "$checked" -gt 0 ]] || rc=1
    else
      local jobs="$mbt_jobs"
      [[ "$gpu" -eq 1 ]] && jobs=1
      echo "[blackbox] running $count MBT models (runs=$mbt_runs, time=$mbt_time, jobs=$jobs)..." >&2
      local mbt_track_args=()
      if [[ ${#tracks[@]} -gt 0 && ${#tear_args[@]} -eq 0 ]]; then
        while IFS=$'\t' read -r id _; do
          for tr in "${tracks[@]}"; do
            local prefix="bb_${tr%%_*}_"
            if [[ "$id" == "$prefix"* ]]; then
              mbt_track_args+=(--test "$id")
            fi
          done
        done < <("$host_bin" --list)
      fi
      if [[ ${#tracks[@]} -gt 0 && ${#tear_args[@]} -eq 0 && ${#mbt_track_args[@]} -eq 0 ]]; then
        echo "[blackbox] no MBT models matched selected --track filter" >&2
      else
        "$tear_bin" test --host "$host_bin" --progress --runs "$mbt_runs" --time "$mbt_time" \
          --jobs "$jobs" ${mbt_track_args[@]+"${mbt_track_args[@]}"} ${tear_args[@]+"${tear_args[@]}"} || rc=1
      fi
    fi
  fi

  if [[ -x "$host_bin" ]]; then
    "$host_bin" --sweep || true
  fi
  return "$rc"
}

if [[ "$gpu" -eq 1 && "${BA_TEAR_HOLDING_GPU_SLOT:-0}" != "1" ]]; then
  export BA_TEAR_HOLDING_GPU_SLOT=1
  reexec=("$0" --bin-dir "$bin_dir" --gpu --threads 1 --mbt-runs "$mbt_runs" --mbt-time "$mbt_time")
  [[ -n "$cloud_bin_dir" ]] && reexec+=(--cloud-bin-dir "$cloud_bin_dir")
  [[ -n "$p2p_relay_bin" ]] && reexec+=(--p2p-relay-bin "$p2p_relay_bin")
  [[ "$require_p2p_relay" -eq 1 ]] && reexec+=(--require-p2p-relay)
  [[ "$run_pbt" -eq 1 && "$run_mbt" -eq 0 ]] && reexec+=(--pbt-only)
  [[ "$run_pbt" -eq 0 && "$run_mbt" -eq 1 && "$plant_bug_check" -eq 0 ]] && reexec+=(--mbt-only)
  [[ "$plant_bug_check" -eq 1 ]] && reexec+=(--plant-bug-check)
  for tr in ${tracks[@]+"${tracks[@]}"}; do reexec+=(--track "$tr"); done
  for fl in ${pbt_filter[@]+"${pbt_filter[@]}"}; do reexec+=(--filter "$fl"); done
  [[ ${#tear_args[@]} -gt 0 ]] && reexec+=(-- "${tear_args[@]}")
  exec "$host_bin" --hold-gpu-slot "${reexec[@]}"
fi

run_inner
