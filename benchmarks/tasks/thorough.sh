#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exec bun benchmarks/tasks/thorough.mjs "$@"
