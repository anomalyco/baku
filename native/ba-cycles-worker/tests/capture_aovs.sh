#!/usr/bin/env bash
# Capture independent float render passes using an installed dev-77.
# Usage: BA_DEV77_CLI=/path/to/bin/ba capture_aovs.sh FIXTURE_DIR [SMOKE_DIR]
set -euo pipefail
cli=${BA_DEV77_CLI:?set BA_DEV77_CLI to the dev-77 executable}
[[ "$("$cli" --version)" == *dev-77* ]] || { echo "Expected dev-77" >&2; exit 1; }
export BAKU_DAEMON_BIN="$(dirname "$cli")/ba-daemon"
scripts=$(cd "$(dirname "$0")" && pwd)
runtime=$(mktemp -d)
export BAKU_RUNTIME_DIR="$runtime/rt" BAKU_STATE_DIR="$runtime/state"
ba() { "$cli" --session "aov-reference-$$" "$@"; }
cleanup() {
  ba session.shutdown >/dev/null || true
  rm -rf "$runtime"
}
trap cleanup EXIT
capture() {
  local dir script name file device params
  dir=$(cd "$1" && pwd)
  script="$scripts/$2"
  file="$dir/$3"
  # Reopen before each device to avoid accumulating compositor nodes.
  for name in CPU OPTIX; do
    device=CPU
    if [[ "$name" == OPTIX ]]; then device=GPU; fi
    mkdir -p "$dir/$name"
    ba session.open --path "$file" --read_only true
    params=$(python3 -c 'import json,sys;print(json.dumps({"dir":sys.argv[1]}))' "$dir/$name")
    ba script.run --root "$scripts" --path "$script" --params "$params"
    ba render.frame --path "$dir/$name/reference.png" --samples 4 --device "$device" --attach none |
      python3 -c 'import json,sys; r=json.load(sys.stdin); print(r["device"]); assert r["device"] == sys.argv[1]' "$name"
  done
}
capture "$1" aov_reference.js cube.blend
if [[ -n "${2:-}" ]]; then capture "$2" holdout_reference.js smoke.blend; fi
