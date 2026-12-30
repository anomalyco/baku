#!/usr/bin/env bash
# tear/run-blackbox.sh: run the zero-internal-dependency black-box Tear suite
# (tear/blackbox) against ANY directory containing `ba` and `ba-daemon`
# (Rust today, pure-Blood tomorrow).
#
# Usage:
#   tear/run-blackbox.sh --bin-dir /path/to/bin
#   BA_TEAR_BIN_DIR=/path/to/bin tear/run-blackbox.sh
#   tear/run-blackbox.sh --bin-dir /path/to/bin --cloud-bin-dir /path/to/cloud-bin
#   tear/run-blackbox.sh --bin-dir /path/to/bin --gpu
#   tear/run-blackbox.sh --bin-dir /path/to/bin --track t04_snapshots_mvcc
#   tear/run-blackbox.sh --bin-dir /path/to/bin --pbt-only | --mbt-only
#   tear/run-blackbox.sh --bin-dir /path/to/bin --plant-bug-check
#   tear/run-blackbox.sh --bin-dir /path/to/bin --mbt-runs 10 --mbt-time 5m -- --test bb_t04_snapshots
#
# When neither --bin-dir nor BA_TEAR_BIN_DIR is given, builds release `ba` and
# `ba-daemon` once from this checkout into $CARGO_TARGET_DIR/release (plus a
# separate cloud-mock `ba` when --with-cloud-mock is requested).
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"
export PATH="$HOME/.cargo/bin:$PATH"
export CARGO_NET_GIT_FETCH_WITH_CLI=true

manifest="$repo_root/tear/blackbox/Cargo.toml"
bin_dir="${BA_TEAR_BIN_DIR:-}"
cloud_bin_dir="${BA_TEAR_CLOUD_BIN_DIR:-}"
gpu=0
run_pbt=1
run_mbt=1
plant_bug_check=0
require_cloud_mock=0
build_cloud_mock=0
threads="${BA_TEAR_THREADS:-4}"
mbt_runs="${BA_TEAR_MBT_RUNS:-6}"
mbt_time="${BA_TEAR_MBT_TIME:-15m}"
mbt_jobs="${BA_TEAR_MBT_JOBS:-2}"
tracks=()
tear_args=()
pbt_filter=()

usage() {
  sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bin-dir) bin_dir="$2"; shift 2 ;;
    --bin-dir=*) bin_dir="${1#*=}"; shift ;;
    --cloud-bin-dir) cloud_bin_dir="$2"; shift 2 ;;
    --cloud-bin-dir=*) cloud_bin_dir="${1#*=}"; shift ;;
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

# Keep the black-box crate's target directory separate from the engine build so
# it never forces or contends with a Baku Rust workspace build.
export CARGO_TARGET_DIR="${BA_TEAR_BB_TARGET_DIR:-${CARGO_TARGET_DIR:-$repo_root/target}}"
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

# 2. Resolve or build target `ba` + `ba-daemon`.
if [[ -z "$bin_dir" ]]; then
  echo "[blackbox] no --bin-dir given; building release ba and ba-daemon..." >&2
  cargo build --release --locked -p ba-cli -p ba-daemon
  bin_dir="$CARGO_TARGET_DIR/release"
  if [[ "$build_cloud_mock" -eq 1 && -z "$cloud_bin_dir" ]]; then
    cloud_stage="$CARGO_TARGET_DIR/bb-cloud-bin"
    mkdir -p "$cloud_stage"
    cp -f "$bin_dir/ba-daemon" "$cloud_stage/ba-daemon"
    stock_ba="$CARGO_TARGET_DIR/bb-stock-bin"
    mkdir -p "$stock_ba"
    cp -f "$bin_dir/ba" "$stock_ba/ba"
    cp -f "$bin_dir/ba-daemon" "$stock_ba/ba-daemon"
    cargo build --release --locked -p ba-cli --features test-hooks
    cp -f "$bin_dir/ba" "$cloud_stage/ba"
    bin_dir="$stock_ba"
    cloud_bin_dir="$cloud_stage"
  fi
fi

bin_dir="$(cd "$bin_dir" && pwd)"
if [[ ! -x "$bin_dir/ba" || ! -x "$bin_dir/ba-daemon" ]]; then
  echo "run-blackbox.sh: expected executable ba and ba-daemon in $bin_dir" >&2
  exit 2
fi
export BA_TEAR_BIN_DIR="$bin_dir"
export BA_TEAR_GPU="$gpu"

# Forward optional companion paths into BA_TEAR_* so they survive host env scrubbing.
if [[ -z "${BA_TEAR_CYCLES_WORKER:-}" && -n "${BA_CYCLES_WORKER:-}" ]]; then
  export BA_TEAR_CYCLES_WORKER="$BA_CYCLES_WORKER"
fi
if [[ -z "${BA_TEAR_EDIT_LIB_DIR:-}" && -n "${BAKU_EDIT_LIB_DIR:-}" ]]; then
  export BA_TEAR_EDIT_LIB_DIR="$BAKU_EDIT_LIB_DIR"
fi
if [[ -z "${BA_TEAR_BLOOD_BIN:-}" ]]; then
  if [[ -n "${BLOOD:-}" ]]; then
    export BA_TEAR_BLOOD_BIN="$BLOOD"
  elif [[ -n "${BA_BLOOD_BIN:-}" ]]; then
    export BA_TEAR_BLOOD_BIN="$BA_BLOOD_BIN"
  elif [[ -x "$HOME/.local/share/blood-0.0.26/blood" ]]; then
    export BA_TEAR_BLOOD_BIN="$HOME/.local/share/blood-0.0.26/blood"
  fi
fi
if [[ -z "${BA_TEAR_BLOOD_SDK:-}" && -n "${BAKU_BLOOD_SDK:-}" ]]; then
  export BA_TEAR_BLOOD_SDK="$BAKU_BLOOD_SDK"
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

echo "[blackbox] bin_dir=$BA_TEAR_BIN_DIR gpu=$gpu cloud_mock=$cloud_mock blood=${BA_TEAR_BLOOD_BIN:-auto}" >&2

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
      cargo test --manifest-path "$manifest" "${gpu_targets[@]}" -- \
        --ignored --test-threads=1 gpu_ ${gpu_skip[@]+"${gpu_skip[@]}"} ${pbt_filter[@]+"${pbt_filter[@]}"}
    else
      if [[ ${#tracks[@]} -gt 0 ]]; then
        local t_threads="$threads"
        for tr in "${tracks[@]}"; do
          if [[ "$tr" == t22_* || "$tr" == t23_* || "$tr" == t24_* || "$tr" == t25_* ]]; then
            t_threads=1
          fi
        done
        echo "[blackbox] running selected GPU-free PBT/integration tests (--test-threads=$t_threads)..." >&2
        cargo test --manifest-path "$manifest" "${test_flags[@]}" -- \
          --test-threads="$t_threads" ${pbt_filter[@]+"${pbt_filter[@]}"}
      else
        local core_flags=() farm_flags=()
        for tf in "$repo_root"/tear/blackbox/tests/*.rs; do
          [[ -f "$tf" ]] || continue
          local tname
          tname="$(basename "$tf" .rs)"
          case "$tname" in
            t22_*|t23_*|t24_*|t25_*) farm_flags+=(--test "$tname") ;;
            *) core_flags+=(--test "$tname") ;;
          esac
        done
        if [[ ${#core_flags[@]} -gt 0 ]]; then
          echo "[blackbox] running GPU-free core PBT/integration tests (--test-threads=$threads)..." >&2
          cargo test --manifest-path "$manifest" "${core_flags[@]}" -- \
            --test-threads="$threads" ${pbt_filter[@]+"${pbt_filter[@]}"}
        fi
        if [[ ${#farm_flags[@]} -gt 0 ]]; then
          echo "[blackbox] running GPU-free multi-process farm tests (--test-threads=1)..." >&2
          cargo test --manifest-path "$manifest" "${farm_flags[@]}" -- \
            --test-threads=1 ${pbt_filter[@]+"${pbt_filter[@]}"}
        fi
      fi
      if [[ "$cloud_mock" -eq 1 ]]; then
        local run_cloud=1
        if [[ ${#tracks[@]} -gt 0 ]]; then
          run_cloud=0
          for tr in "${tracks[@]}"; do
            if [[ "$tr" == *t25* || "$tr" == *cloud* ]]; then run_cloud=1; fi
          done
        fi
        if [[ "$run_cloud" -eq 1 ]]; then
          echo "[blackbox] running cloud-mock HTTP stand-in tests (--test-threads=1)..." >&2
          cargo test --manifest-path "$manifest" --test t25_farm_cloud_broker -- \
            --ignored --test-threads=1 cloud_mock_ --skip gpu_ ${pbt_filter[@]+"${pbt_filter[@]}"}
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
          --jobs "$jobs" ${mbt_track_args[@]+"${mbt_track_args[@]}"} ${tear_args[@]+"${tear_args[@]}"}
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
  [[ "$run_pbt" -eq 1 && "$run_mbt" -eq 0 ]] && reexec+=(--pbt-only)
  [[ "$run_pbt" -eq 0 && "$run_mbt" -eq 1 && "$plant_bug_check" -eq 0 ]] && reexec+=(--mbt-only)
  [[ "$plant_bug_check" -eq 1 ]] && reexec+=(--plant-bug-check)
  for tr in ${tracks[@]+"${tracks[@]}"}; do reexec+=(--track "$tr"); done
  for fl in ${pbt_filter[@]+"${pbt_filter[@]}"}; do reexec+=(--filter "$fl"); done
  [[ ${#tear_args[@]} -gt 0 ]] && reexec+=(-- "${tear_args[@]}")
  exec "$host_bin" --hold-gpu-slot "${reexec[@]}"
fi

run_inner
