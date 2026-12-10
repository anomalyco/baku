#!/bin/bash
# tear/run.sh [--gpu] [TEAR TEST FLAGS...]: build blender-agent's release binaries (ba, ba-daemon)
# and the suite's host (ba-tear) into one target folder, then run `tear test` on the host with the
# tear CLI built from the revision tear/Cargo.toml pins for tear-host (a CLI from another revision
# may speak another protocol). The CLI installs once per revision into ~/.cache/tear-cli-<rev>/bin.
#   tear/run.sh                              # every GPU-free test at the default count
#   tear/run.sh --test snapshots --runs 200 --time 8m
#   tear/run.sh --gpu --test render_gpu --runs 20
#   tear/run.sh --test authoring --replay tpbt1_…
#   tear/run.sh --runs 1000 > tear-long.log 2>&1 &   # the long run: in the background
# --gpu serves the GPU group (render_gpu) and lets its daemons start with BLENDER_AGENT_GPU=1;
# without it the host serves only GPU-free tests and every daemon it starts holds no VRAM.
# The GPU is shared: with --gpu the whole tear run (its GPU daemons and the stock-Blender renders
# of M-REN-5) holds a slot of the machine's GPU gate for its duration. BA_TEAR_GPU_WRAP names the
# gate (default ~/work/gpu-slot.sh; it is used only where that file exists, and BA_TEAR_GPU_WRAP=
# runs without one). The slot is one of ba's own (the wrapper's default prefix), so the run queues
# behind other sessions' renders; GPU_SLOT_PREFIX, CSK_GPU_SLOTS=2 and CSK_MIN_FREE_MIB=4000 can be
# overridden from the environment. Without a wrapper the run is gated only by ba's own GPU slots,
# which serialise its renders one at a time but know nothing of the stock-Blender renders of
# M-REN-5 (a bare Blender process) or of the run's idle time; set BA_TEAR_GPU_WRAP to gate those.
# Stock Blender (M-REN-5) comes from BA_TEAR_STOCK_BLENDER. The host drops every BLENDER_AGENT_*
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
args=()
for a in "$@"; do
  if [ "$a" = "--gpu" ]; then gpu=1; else args+=("$a"); fi
done
# tear/ is its own workspace: without one target folder its host would build into tear/target.
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$PWD/target}
# tear is private: fetch it with git, which has the machine's GitHub access.
export CARGO_NET_GIT_FETCH_WITH_CLI=true
rev=$(sed -n 's/^tear-host = .*rev = "\([0-9a-f]*\)".*/\1/p' tear/Cargo.toml)
tear=$HOME/.cache/tear-cli-${rev:0:7}/bin/tear
[ -x "$tear" ] || cargo install --locked --git ssh://git@github.com/anomalyco/tear --rev "$rev" --root "$HOME/.cache/tear-cli-${rev:0:7}" tear-cli
cargo build --release -q -p ba-cli -p ba-daemon
cargo build --release -q --manifest-path tear/Cargo.toml --bin ba-tear
export BA_TEAR_BIN_DIR=$CARGO_TARGET_DIR/release
export BA_TEAR_GPU=$gpu
if [ -z "${BA_TEAR_STOCK_BLENDER:-}" ] && [ -n "${BA_STOCK_BLENDER:-}" ]; then
  export BA_TEAR_STOCK_BLENDER=$BA_STOCK_BLENDER
fi
# tear's per-act budget (TEAR_CALL_TIMEOUT_MS, tear's default 10 s) bounds one host request and
# catches a hung daemon. It is twice the slowest legitimate step on the slower OS (timed per
# request, 50 runs per model): a valid jobs request queued behind the round's generated jobs,
# 9.6 s on an M4 Max (4.3 s on Linux); lifecycle's Finish is next, 7.6 s (5.1 s). A value the
# caller sets wins.
timeout_ms=${TEAR_CALL_TIMEOUT_MS:-20000}
explicit=${TEAR_CALL_TIMEOUT_MS:+1}
# A cold Cycles GPU kernel cache compiles the kernels on the first render: 145 s for one tiny
# Metal frame on an M4 (measured; 38 ms warm), which no normal per-act budget holds. Only the
# run that must compile gets one that fits; a warm cache keeps the usual budget.
if [ "$gpu" = 1 ]; then
  cache=${BLENDER_AGENT_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/blender-agent}
  if ! ls "$cache"/cycles/kernels/* >/dev/null 2>&1 && [ -z "$explicit" ]; then
    timeout_ms=200000
    echo "tear/run.sh: cold Cycles kernel cache in $cache; per-call timeout $timeout_ms ms for this run" >&2
  fi
fi
export TEAR_CALL_TIMEOUT_MS=$timeout_ms
if [ "$("$CARGO_TARGET_DIR/release/ba-tear" --count)" = 0 ]; then
  echo "tear/run.sh: the host serves no model-based tests (BA_TEAR_GPU=$gpu); nothing to run" >&2
  exit 0
fi
if [ "$gpu" = 1 ]; then
  wrap=${BA_TEAR_GPU_WRAP-$HOME/work/gpu-slot.sh}
  if [ -n "$wrap" ] && [ -x "$wrap" ]; then
    # No GPU_SLOT_PREFIX default: the wrapper then locks the slot files ba's own daemons use, so the run
    # queues behind other sessions' renders instead of sharing the card with them.
    export CSK_GPU_SLOTS=${CSK_GPU_SLOTS:-2}
    export CSK_MIN_FREE_MIB=${CSK_MIN_FREE_MIB:-4000}
    exec "$wrap" "$tear" test --host "$CARGO_TARGET_DIR/release/ba-tear" --progress ${args[@]+"${args[@]}"}
  elif [ -n "${BA_TEAR_GPU_WRAP:-}" ]; then
    echo "tear/run.sh: BA_TEAR_GPU_WRAP=$BA_TEAR_GPU_WRAP is not executable" >&2
    exit 2
  else
    echo "tear/run.sh: no GPU wrapper at $wrap; this run is gated only by ba's own GPU slots" >&2
  fi
fi
exec "$tear" test --host "$CARGO_TARGET_DIR/release/ba-tear" --progress ${args[@]+"${args[@]}"}
