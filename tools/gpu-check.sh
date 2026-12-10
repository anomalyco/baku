#!/bin/bash
# tools/gpu-check.sh [RUNS]: the manual GPU check, the same on Linux and macOS.
# 1. The workspace's GPU tests, chosen by their ignore reason ("needs GPU", "needs the GPU", ...;
#    benchmarks and other ignored tests are left out), built and run with --release one at a time.
# 2. tear's GPU render model: tear/run.sh --gpu --test render_gpu, RUNS runs (5 by default).
# The whole check holds one of ba's own GPU slots (config.gpu_slots lock files at config's
# gpu_slot_prefix, else ~/.blender-agent/gpu-slot), so it queues behind other sessions' renders
# and theirs behind it. Stock Blender of the lib's version (BA_STOCK_BLENDER, else
# ~/opt/blender/blender) is the parity reference: without it the parity checks (the test that
# needs stock Blender, tear's Stock and Dither steps) are left out, and the check says so.
# Both steps run; the check fails when either does.
set -eu
cd "$(dirname "$0")/.."
runs=${1:-5}
target=${CARGO_TARGET_DIR:-$PWD/target}
if [ -z "${BA_GPU_SLOT_HELD+held}" ]; then
  cargo build --release -q -p ba-supervisor --example hold-gpu-slot
  exec "$target/release/examples/hold-gpu-slot" "$0" "$@"
fi
echo "tools/gpu-check.sh: holding GPU slot ${BA_GPU_SLOT_HELD:-none (gpu_slots 0)}" >&2

stock=${BA_STOCK_BLENDER:-$HOME/opt/blender/blender}
if [ -x "$stock" ]; then
  export BA_STOCK_BLENDER=$stock
  echo "tools/gpu-check.sh: parity against $("$stock" --factory-startup -b --version 2>/dev/null | head -1)" >&2
else
  stock=
  echo "tools/gpu-check.sh: no stock Blender at ${BA_STOCK_BLENDER:-$HOME/opt/blender/blender}: the parity checks are left out (set BA_STOCK_BLENDER)" >&2
fi

# The GPU tests: "<file>|<reason>|<fn>" for every #[ignore = "needs [the] GPU..."].
gpu_tests() {
  local line file reason want=
  while IFS= read -r line; do
    case "$line" in
      *'#[ignore = "'*)
        file=${line%%:*}
        reason=${line#*'#[ignore = "'}
        reason=${reason%%\"*}
        want=1
        ;;
      *)
        if [ -n "$want" ] && [[ "$line" =~ fn\ ([a-z0-9_]+)\( ]]; then
          echo "$file|$reason|${BASH_REMATCH[1]}"
          want=
        fi
        ;;
    esac
  done < <(git grep -n -A6 -E '^[[:space:]]*#\[ignore = "needs (the )?GPU' -- 'crates/*.rs')
}

status=0
# The CLI tests run the ba built next to ba-daemon.
cargo build --release -q --workspace
cargo test --release -q --workspace --no-run
passed=0 failed=0 left_out=0
while IFS='|' read -r file reason name; do
  if [ -z "$stock" ] && [[ "$reason" == *"stock Blender"* ]]; then
    echo "left out (no stock Blender): $name" >&2
    left_out=$((left_out + 1))
    continue
  fi
  crate=${file#crates/}; crate=${crate%%/*}
  case "$file" in
    */tests/*) select=(--workspace --test "$(basename "$file" .rs)") ;;
    *) if [ -f "crates/$crate/src/lib.rs" ]; then select=(-p "$crate" --lib); else select=(-p "$crate" --bins); fi ;;
  esac
  out=$(cargo test --release -q "${select[@]}" -- --ignored --test-threads=1 "$name" 2>&1) || true
  ran=$(echo "$out" | sed -n 's/^test result: [a-zA-Z]*\. \([0-9]*\) passed; \([0-9]*\) failed.*/\1 \2/p' | awk '{p+=$1; f+=$2} END {print p+0, f+0}')
  if [ "$ran" = "1 0" ]; then
    echo "ok      $name" >&2
    passed=$((passed + 1))
  else
    echo "FAILED  $name ($file; passed and failed: $ran)" >&2
    echo "$out" | grep -E -A12 "^---- |panicked at" | head -40 >&2
    failed=$((failed + 1))
    status=1
  fi
done < <(gpu_tests)
echo "tools/gpu-check.sh: GPU tests: $passed passed, $failed failed, $left_out left out" >&2

weights=()
[ -n "$stock" ] || weights=(--weight stock=0 --weight dither=0)
# This check already holds a slot: tear runs without a second wrapper.
BA_TEAR_GPU_WRAP= tear/run.sh --gpu --test render_gpu --runs "$runs" ${weights[@]+"${weights[@]}"} || status=1
exit $status