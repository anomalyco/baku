#!/bin/bash
# tools/gpu-check.sh [RUNS]: the GPU gate, the same on Linux and macOS. It runs every #[ignore]d
# workspace test (the GPU tests: Cycles on the session's device and EEVEE/Workbench on the GPU
# module, warm renders against cold ones, contact-sheet tiles against single renders, renders and
# saves against stock Blender) one at a time, then tear's GPU render model (tear/run.sh --gpu
# --test render_gpu, RUNS runs, 20 by default).
# Needs the Blender lib (BLENDER_AGENT_LIB_DIR, or the default install) and stock Blender of the
# lib's version as the parity reference: BA_STOCK_BLENDER, else ~/opt/blender/blender. Without it
# the stock comparisons would skip, so the gate refuses to start.
# The test step holds a slot of the machine's GPU gate (~/work/gpu-slot.sh) where that file
# exists, as tear/run.sh does; BA_GPU_WRAP names another one, BA_GPU_WRAP= runs without.
set -eu
cd "$(dirname "$0")/.."
runs=${1:-20}
stock=${BA_STOCK_BLENDER:-$HOME/opt/blender/blender}
if [ ! -x "$stock" ]; then
  echo "tools/gpu-check.sh: no stock Blender at $stock; set BA_STOCK_BLENDER" >&2
  exit 2
fi
export BA_STOCK_BLENDER=$stock
echo "tools/gpu-check.sh: stock $("$stock" --factory-startup -b --version 2>/dev/null | head -1)" >&2
# The tests that drive the CLI run the ba binary built next to ba-daemon.
cargo build --workspace
wrap=${BA_GPU_WRAP-$HOME/work/gpu-slot.sh}
[ -n "$wrap" ] && [ -x "$wrap" ] || wrap=
# Both steps run; the gate fails when either does.
status=0
${wrap:+"$wrap"} cargo test --workspace --no-fail-fast -- --ignored --test-threads=1 || status=1
tear/run.sh --gpu --test render_gpu --runs "$runs" || status=1
exit $status