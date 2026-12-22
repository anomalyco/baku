# fast-bench

For the separate Rust timeline and native media gate, see [edit-fast](edit/).

Check the next edit in a warm scene before running a full BlenderBench evaluation.
This Linux harness drives `ba mcp` directly. The parent `ba-bench` crate measures
the in-process engine.

Use Python 3.11+ with Pillow, `bubblewrap` (unprivileged user namespaces enabled)
and Baku with [stateless MCP](https://github.com/anomalyco/baku/pull/142).
Put `ba` on `PATH` with `ba-daemon` beside it. The runner follows symlinks to
find the package's optional `../lib/` directory (`cycles/ba-cycles-worker` and
`edit/libba_media.so`). Override with `--ba` / `BAKU_BIN` and `--lib` for a
source build.

```sh
cd crates/ba-bench/fast
./fast-bench                             # Tier A (default): CPU, ~14 s, $0
./fast-bench --check                     # Test all five graders offline
./fast-bench --tier b                    # Tier B: ~1 min, ~$0.24
./fast-bench --tier both                 # Run B only after A succeeds
./fast-bench --candidate "$other_bin/ba" # Interleave two builds, Tier A
./fast-bench --tier both --candidate "$other_bin/ba" --candidate-lib "$other_lib"
```

Times and cost are observations for one build, not limits on provider charges.
**Tier B calls a paid model.** It needs an authenticated OpenCode CLI with
`opencode/deepseek-v4.1-flash-ultra-fast#high`. It runs five tasks per build,
records per-step USD and stops scheduling near the $2 budget. The spend guard
uses completed steps; a request can still be in flight.

- **A:** Cold/warm worker startup, 105 atomic edits each in 1K and 5K objects,
  evaluated transforms, rollback/digest and snapshot restore, a combined
  edit/check/preview/save, native tile-cache reuse and revert, 82K/328K
  triangle GLB, FBX and `.blend` I/O, and a two-worker merge. `--gpu` adds
  only a GPU boot probe. To coordinate shared hardware, `BAKU_BENCH_GPU_WRAPPER`
  can prefix that worker's command with a lock or scheduler.
- **B:** Build and frame, edit an animated panel after 100 committed changes,
  recover from a deliberate type error, assemble worker parts, then animate,
  render and export. Each task gets a fresh sandbox and five checks on the
  reopened scene, tool receipts or delivered files. All five must pass.
  The intentional rollback is included in the error rate and counted separately.
- **A/B:** A candidate uses its own packaged library if present, otherwise the
  baseline's. Arms alternate first mover with matching seeds. `--reverse` swaps
  the order, `--seed` changes the seed. Compare a flag on the same binaries with
  `--candidate-env BAKU_TASKS=0`. Model and cache behavior can vary between runs.

Read `report.json` for raw measurements and `report.md` for the comparison
under `runs/<timestamp>/` or `--out NEW_DIR`. Compare two repeats offline with
`./fast-bench --compare RUN1 RUN2`. Review lost checks before interpreting
cost per passing task, model turns, tool calls, fresh/cached tokens or latency.
Exit 2 indicates an incomplete or over-budget run. `--strict` also returns 1
if an agent task fails.
