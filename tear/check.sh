#!/bin/bash
# tear/check.sh: the CI-style tear gate. Runs every tear-pbt property (cargo test in tear/, 100
# cases each; PBT_PROFILE=nightly for 1000) and a short model-based budget of every GPU-free test
# (tear/run.sh --runs 20 --time 4m). Exit 0 only when both pass. Fits a 10-minute tool call.
#   tear/check.sh                         # includes pbt_lint, mbt_lint and the lint host
#   tear/check.sh --lint                  # focused stress run, no time limit
#   tear/check.sh --blackbox [--bin-dir DIR]  # zero-internal-dep black-box suite (tear/blackbox)
#   tear/check.sh --farm-seams            # 500 cases/property + 100 twenty-step histories
#   MBT_RUNS=50 MBT_TIME=8m tear/check.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=$HOME/.cargo/bin:$PATH
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$PWD/target}
export CARGO_NET_GIT_FETCH_WITH_CLI=true
# Failures found here are not saved for the next run: fix them, keep their regression test.
export PBT_FAILURE_DIR=${PBT_FAILURE_DIR:-none}
if [ "${1:-}" = --blackbox ]; then
  shift
  exec tear/run-blackbox.sh "$@"
fi
if [ "${1:-}" = --farm-seams ]; then
  PBT_MAX_RUNS=${FARM_CASES:-500} cargo test --manifest-path tear/Cargo.toml --test pbt_farm_seams
  PBT_MAX_RUNS=${MBT_RUNS:-100} cargo test --manifest-path tear/Cargo.toml --test mbt_farm_seams
  exit 0
fi
if [ "${1:-}" = --lint ]; then
  # Keep the native history count independent of the property stress budget.
  PBT_MAX_RUNS=${LINT_CASES:-200} cargo test --manifest-path tear/Cargo.toml --test pbt_lint
  PBT_MAX_RUNS=${MBT_RUNS:-100} cargo test --manifest-path tear/Cargo.toml --test mbt_lint
  exec tear/run.sh --test lint --weight Finish=0 --runs "${MBT_RUNS:-100}"
fi
if [ -z "${BA_TEAR_BIN_DIR:-}" ]; then
  CARGO_LOCKED=true ./tools/build-blood-host.sh --out "$CARGO_TARGET_DIR/blood-host"
  export BA_TEAR_BIN_DIR="$CARGO_TARGET_DIR/blood-host/bin"
fi
# Cargo discovers pbt_farm_seams and mbt_farm_seams here, including on the ordinary gate.
cargo test --manifest-path tear/Cargo.toml -- --test-threads=4
exec tear/run.sh --bin-dir "$BA_TEAR_BIN_DIR" --runs "${MBT_RUNS:-20}" --time "${MBT_TIME:-4m}"
