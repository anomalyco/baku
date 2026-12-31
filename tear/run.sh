#!/bin/bash
# tear/run.sh [--gpu] [--bin-dir DIR] [TEAR TEST FLAGS...]: build Baku's pure-Blood binaries (ba, ba-daemon)
# via tools/build-blood-host.sh and the suite's host (ba-tear), then run `tear test` on the host with the
# tear CLI built from the revision tear/Cargo.toml pins for tear-host (a CLI from another revision
# may speak another protocol). The CLI installs once per revision into ~/.cache/tear-cli-<rev>/bin.
#   tear/run.sh                              # every GPU-free test at the default count
#   tear/run.sh --test snapshots --runs 200 --time 8m
#   tear/run.sh --gpu --test render_gpu --runs 20
#   tear/run.sh --test authoring --replay tpbt1_…
#   tear/run.sh --runs 1000 > tear-long.log 2>&1 &   # the long run: in the background
# --gpu serves the GPU group (render_gpu) and lets its daemons start with BAKU_GPU=1;
# without it the host serves only GPU-free tests and every daemon it starts holds no VRAM.
# The GPU is shared: a --gpu run is one GPU job. It queues for one of ba's GPU slots with every
# session's renders before tear starts (ba-tear --hold-gpu-slot; no step clock runs while it
# waits) and holds it to the end; inside, the trials' daemons and stock Blender queue for the
# run's own slot, only behind each other.
# Stock Blender (M-REN-5) comes from BA_TEAR_STOCK_BLENDER. The host drops every BAKU_*
# and BA_* variable except the suite's own BA_TEAR_*, so a machine's BA_STOCK_BLENDER only reaches
# stock Blender through this handover.
# --progress (always on here) prints "tear: <test>: N/total runs, F failures, Ts" to stderr once a
# second. --time stops starting trials once the budget is spent, so a run ends inside a tool
# timeout; one it cut short says "(time budget reached)" and hasn't run the full count.
# Each trial's daemons, sockets and snapshots live under the trial's data dir and are stopped by
# PID at close; nothing touches other agents' sessions.
set -eu
cd "$(dirname "$0")/.."
export PATH=$HOME/.cargo/bin:$PATH
gpu=0
bin_dir="${BA_TEAR_BIN_DIR:-}"
args=()
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) gpu=1; shift ;;
    --bin-dir) bin_dir="$2"; shift 2 ;;
    --bin-dir=*) bin_dir="${1#*=}"; shift ;;
    *) args+=("$1"); shift ;;
  esac
done
# tear/ is its own workspace: without one target folder its host would build into tear/target.
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$PWD/target}
# Fetch tear with git, so the machine's git settings (a proxy, a URL rewrite) apply.
export CARGO_NET_GIT_FETCH_WITH_CLI=true
rev=$(sed -n 's/^tear-host = .*rev = "\([0-9a-f]*\)".*/\1/p' tear/Cargo.toml)
tear=$HOME/.cache/tear-cli-${rev:0:7}/bin/tear
[ -x "$tear" ] || cargo install --locked --git https://github.com/anomalyco/tear --rev "$rev" --root "$HOME/.cache/tear-cli-${rev:0:7}" tear-cli
if [ -z "$bin_dir" ]; then
  CARGO_LOCKED=true ./tools/build-blood-host.sh --out "$CARGO_TARGET_DIR/blood-host"
  bin_dir=$CARGO_TARGET_DIR/blood-host/bin
else
  bin_dir=$(cd "$bin_dir" && pwd)
fi
cargo build --release -q --manifest-path tear/Cargo.toml --bin ba-tear
export BA_TEAR_BIN_DIR=$bin_dir
export BA_TEAR_GPU=$gpu
if [ -z "${BA_TEAR_STOCK_BLENDER:-}" ] && [ -n "${BA_STOCK_BLENDER:-}" ]; then
  export BA_TEAR_STOCK_BLENDER=$BA_STOCK_BLENDER
fi
# tear's per-act budget (TEAR_CALL_TIMEOUT_MS, tear's default 10 s) bounds one host request and
# catches a hung daemon. It is twice the slowest legitimate step on the slower OS (timed per
# request, 50 runs per model): a valid jobs request queued behind the round's generated jobs,
# 9.6 s on an M4 Max (4.3 s on Linux); lifecycle's Finish is next, 7.6 s (5.1 s). A value the
# caller sets wins.
export TEAR_CALL_TIMEOUT_MS=${TEAR_CALL_TIMEOUT_MS:-20000}
if [ "$("$CARGO_TARGET_DIR/release/ba-tear" --count)" = 0 ]; then
  echo "tear/run.sh: the host serves no model-based tests (BA_TEAR_GPU=$gpu); nothing to run" >&2
  exit 0
fi
if [ "$gpu" = 1 ]; then
  # A GPU session compiles Cycles' kernels in the background from its start (minutes on a cold
  # Metal cache, nothing to compile on other devices). Wait for that once, outside the per-act
  # budget, in a GPU daemon the harness starts as it starts the trials' (see ba-tear's
  # wait_for_cycles_kernels); a long compile is bounded only by the caller's own timeout.
  host=$CARGO_TARGET_DIR/release/ba-tear
  exec "$host" --hold-gpu-slot bash -c '"$1" --wait-cycles-kernels || exit 1; shift; exec "$@"' \
    bash "$host" "$tear" test --host "$host" --progress ${args[@]+"${args[@]}"}
fi
exec "$tear" test --host "$CARGO_TARGET_DIR/release/ba-tear" --progress ${args[@]+"${args[@]}"}
