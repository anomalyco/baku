# Director and asset handoff benchmarks

Use a short checkout path (daemon sockets), Bun and a matching Baku library.
From the repository root:

```sh
cargo build -p ba-cli -p ba-daemon
benchmarks/tasks/fast.sh
# Optional: compare against a separately built base executable
bun benchmarks/tasks/wire.mjs /absolute/path/to/base/ba
# Paid: eight cold arms and up to four blind comparisons
benchmarks/tasks/thorough.sh
```

Set `BA` to the candidate `ba` path, e.g. `BA=target/release/ba`. Both suites
isolate their runtime below `target/`, use CPU Cycles and stop only their own
daemons. Build time is outside the measured interval.

## Fast: deterministic, no model calls

- Kill a real worker after claim, wait on the board through lease expiry, reclaim
  and reject its stale heartbeat. Race twelve CLI processes for one claim.
- Build three Blender collections and a GLB concurrently in four named sessions.
  Check evaluated lint and measured mesh clearance. Deliberately submit a clipping
  take; independently reopen the snapshot, measure the defect, reject, repair and
  reject a delayed approval of the first take.
- Verify linked library ownership and separately append/import the approved set.
  Check mesh count, world transforms, dimensions, modifier, GLB membership,
  duplicate rejection and cross-asset clipping. Check swatch pixel coverage/order,
  luma spread and exact CPU render equality after reopening the saved scene.

`KEEP=1` preserves the run for diagnosis. The sub-minute target assumes a warm
build and an available CPU. The wire check compares the actual `tools/list`
response line across pooled/legacy, with/without schemas, tasks on/off.

## Thorough: OpenCode v2 trials

Requires routes for `opencode/gpt-6.3-astra#high`,
`opencode/deepseek-v4.1-flash-ultra-fast` and `opencode/gemini-4-carbon#high`.
Runs agents with `--auto` in fresh arm directories. `ARM_SECONDS` sets the shared
wall budget per arm (default 1200). The two scene briefs and grading code live in
`thorough.mjs`. Arm order alternates by scene; blind A/B image order is randomized.

The control gets a single fresh session. The treatment director creates four
tasks with spatial contracts; the harness dispatches the same model in four
parallel fresh sessions and resumes the director with independent previews.
One repair cycle is allowed. The director must accept every receipt and assemble
the assets. Task creation does not launch processes. These are cooperative roles;
the log is not an authentication boundary.

Both arms must deliver `final.png` and `final.blend`. A timed-out arm with a saved blend gets diagnostic geometry and a re-render but remains incomplete and unjudged. Independent scoring reopens
the blend and renders again with identical settings. Counts are evaluated mesh
triangles and distinct Principled default color/metallic/roughness tuples, not a
quality score. Near-gap counts are lower bounds at the 1000-finding cap. Wall
time includes delegation and review; token columns sum all agents' step-finish
events (cache separate). Incomplete arms, unavailable models and malformed votes
are unscored, return nonzero and remain in the report. One pair is a tuning
observation; repeat before inferring a model-wide effect.

The command prints the run directory. `results.json` and session event streams
stay local. Only `site/` and anonymized, re-rendered `media/` are for sharing.
To regenerate the report without model calls: `bun benchmarks/tasks/report.mjs RUN_DIR`.

## What the baseline actually offered

At `8873342e` the board lived in `ba-supervisor`, outside the scene command
registry. Its locked log prevented interleaved writes, but `set` let two workers
both believe they owned an assignment. `review` was just a label. `needs` woke
roles without gating work; indirect cycles were possible. Separate `put` and
`set` calls could publish mismatched revisions and ordinary paths were mutable.
A torn log tail could swallow the next event, and two same-role waiters could
both consume a wake. Library loading required hand-written selection and scene
linking. These are reproducible coordination risks; historical agent intent
cannot be inferred from the implementation.

Scoped handoffs opt in with `--deliver`. Unscoped tasks remain free-form. Use
one shared runtime per production, unique sessions/paths per attempt and packed
dependencies. Review checks snapshot integrity; artistic, collection and layout
checks belong to the reviewer. Assembly loads only named collections (or whole
GLBs), not a worker's world or active-camera setting. Linked assets depend on
retaining the snapshots. The CLI exposes this workflow without expanding MCP
tool definitions.

## Separate runner / visual judge

Model catalogs are per OpenCode server. If the CLI lacks a provider route,
use the exact same provider/model and variant from a Code Mode server that
lists it. Keep each arm isolated and log the transport and session IDs.
`agent.start()` lets the director resume after the parallel `ask()` calls.
Count all completed assistant steps across the director and workers, including
repairs. For an externally launched arm, score the saved outputs identically:

```sh
bun benchmarks/tasks/score.mjs /absolute/path/to/arm
```

This expects `final.blend` and `final.png`, uses a dedicated `score` session,
writes `score.png` and outputs one JSON record. Only pass the randomized A/B
copies of `score.png` and scene brief to a fresh vision judge. With Code Mode,
use `agent()` so the judge can open both images via `tools.read`; a text-only
call with paths cannot see the images. Record the mapping privately before
judging. Do not silently swap models, tally missing votes, or mix partial runs
into a completed pair.

### Reading the outcome

Check **submissions**, not just assignment or time spent. In a failed directed
arm, compare `task show` cards with the elapsed budget and each worker's last
saved scene. A worker that keeps polishing until timeout cannot be reviewed.
Reserve time for assembly in the brief; use a first-delivery deadline shorter
than the worker lease. Compare scale and contact in the combined shot, not only
the isolated previews. Higher triangle and material counts are not a visual win.

After recovery an automatically restarted daemon may contain the factory cube.
The scorer checks the saved file and PID before trusting render and lint
measurements. An unavailable lint measurement is reported separately from a
valid render, never as zero findings.
