# Baku UI under Tear

Run `scripts/tear.sh` from `apps/baku-ui` after the [normal setup](README.md#build).
The runner uses `blood` and `ba` on PATH (or `BLOOD_BIN` for Blood) and runs the
studio and Tear tests together **once** (Blood also selects transitive tests).
It builds `baku.main` and requires a real native offscreen PNG on the host.
The properties use `ui.slab.FakeShell` and `OutlineText` so scheduling, font
availability and GPU timing cannot change a trace.

## Replay

Each generated case starts a fresh Park–Miller stream from its numbered seed.
Only disposable paths under `target/` use wall time. Every history and state
trace creates a separate `ba edit init` store with two PNG-backed shots and
a WAV. All edits are local. Cancel assertions inspect the actual argv at
the dispatch boundary. The visibility regression uses its own temporary session. The normal path
removes each disposable project after replay.

```sh
scripts/blood test src/tear_pbt_tests.blood -k P-UI-3 --timeout 900 --show-output
scripts/blood test src/tear_mbt_tests.blood -k M-UI-1 --timeout 900 --show-output
```

For a single seed, narrow the numbered loop in the named test to `n..n+1`
(using literal bounds). P-UI-1/3/4/5 report the shortest failing prefix
with the same failure category. P-UI-2 reduces shots, cues, pins and viewport
dimensions. M-UI-1 prints the seed and a deletion-minimal `op:arg` tape;
`trial` can replay the printed `Action` values directly. Parameters are drawn
before shrinking. A smaller explanation must fail for the same reason.

## Contracts

| ID | Default sample | Oracle |
| --- | ---: | --- |
| P-UI-1 | 512 × 24 operations | One to 50,000 frames; step/jump, pan, zoom and Fit. Project the original continuous pointer coordinate back through the new viewport (≤1 px). Check film bounds, unchanged frame, tick pitch and actual ruler text/badge boxes at 960–2560 pt. |
| P-UI-2 | 320 resizes | Edit/Scene, all inspector tabs, A/B, 0–150 shots, 0–120 concurrent cues, solo/mute/fold masks over four roles, jobs, deadlines, farm and 0–40 pins. Resize from a presented frame to 1024×680 through 2560×1440. |
| P-UI-3 | 300 histories × 6 revisions | Shuffle real `take.add`, `take.pick`, `clip.set`, `stem.set`, insert undo/redo. A separate shot clock predicts touched dots since review and drift since pin. Compare A and B against exact project bytes, pick and published context. |
| P-UI-4 | 320 × 20 events | Pointer down/up, focus, tabs, job replacement, named keys and ASCII. An independent millisecond deadline model checks event, argv and target. Includes 3,999, 4,000 and 4,001 ms. |
| P-UI-5 | 16 bursts × 16 frames | AX identity, monitor, atomic snapshot, complete append-only log and replayed Hex fields, including multiple writes per millisecond. Also checks every truncated prefix of project/farm fixtures, invalid input, empty cuts and missing PNGs. |
| P-UI-6 | 128 revisions + 40 layouts; Metal adds 400 rigs and 201 picks | Reconcile selection, bounds, lint and context across deltas. Cycle every display state and audit frames. Check frustum containment, orbit limits, pan orthogonality, zoom inversion, projected hit/miss rays and nearest-face choice. |
| P-UI-7 | 64 drawer layouts, 256 switches, a 60-key burst and one daemon fixture | Audit Workspace and Director, validate host and session identity across reconnects, isolate editing and Escape, verify queued context does not follow subsequent selections, and check active-layer visibility against evaluated geometry. |
| P-UI-8 | 1,661 desktop widths, six sheet sizes, three model scales and a camera fixture | Check window-space controls against traffic-light and trailing insets, show Cancel only for an active job, open the sheet under its trigger, preserve explicit titles, ignore giant planes and off-camera props for fit, and bound dolly, clip planes and AO. |
| P-UI-17 | 128 seeded comparisons and a real edit | Scrub and step both takes, pin through a cut, swap, unpin to a neighbor, drag a wipe, audit both panes at varied window sizes and pixel densities, and verify Pick B advances only the intended shot by one revision. |
| P-UI-18 | 8 binary records, every torn prefix, 1,024 corruptions, 128 discovery orders, 64 × 96 seeks | Check envelope, signed coordinates, generation, JPEG pixels, snapshot mapping, chooser identity and layout, peer deduplication, offline isolation, independent pinned B, stale replies and both decoded cache bounds. |
| M-UI-2 | 64 × 32 remote transitions | A separate revision and write-grant oracle follows pick, conflict, denial, disconnect and reconnect. The outgoing operation must use the expected revision and peer, with no local edit fallback. |
| M-UI-1 | 100 trials × 25 transitions | A separate director model checks frame, viewport, playback, workspace, inspector, track masks, comparison, picks, revisions, pins, acknowledgement, deadlines, dispatch and dimensions after each step. Replay uses slab Tape, presented controls, Studio messages, the host's wheel and scrub functions, real `ba` commits, external edits, farm/PNG faults and file export. |

P-UI-1 through P-UI-6 and M-UI-1: **1,876 portable property cases, 601 additional Metal cases and 2,500 model transitions**,
plus regressions and fault proofs. The fixed traces include 93 UI picks,
95 external picks, 87 farm faults, 90 PNG removals, 89 file exports and
44 complete cancellation sequences on each side of the deadline.

The layout gate encodes `FrameBuffers`,
measures each run, calls `ui.audit_frame` with the actual viewport, checks
unique `baku.*` names and labels, and requires positive presented boxes.
Scrollable descendants retain logical AX sizes; hit collisions use their
visible intersections. Contrast uses WCAG relative luminance of the encoded
run and composited fill at the run centre (minimum 4.5:1), not a palette
allowlist. This is a text-ground check, not pixel sampling of antialiasing.
The Metal/wgpu capture is a separate native smoke check.

`warm_frames` uses a runtime zero-heap budget and `std.perf.heap_allocs` for
32 alternating hover paints and idle ticks. Rebuilds that format new labels
are checked against the window's node reservation, not claimed allocation-free.

### Reading a reduced trace

| Op | Action | Op | Action |
| ---: | --- | ---: | --- |
| 0 | reload | 13 | mute |
| 1 | scrub | 14 | fold |
| 2 | pan | 15 | compare |
| 3 | pointer zoom | 16 | UI pick |
| 4 | hover | 17 | pin |
| 5/6 | step back/forward | 18 | external pick |
| 7/8 | previous/next shot | 19 | review |
| 9 | play/pause | 20 | cancel click |
| 10 | change workspace | 21 | advance clock (ms) |
| 11 | inspector | 22/23 | corrupt farm / remove PNG |
| 12 | solo | 24/25 | resize / export Hex |

## Permanent witnesses

- **P-UI-1:** 25 frames → 24 at the midpoint of a 764 pt rail. An integral
  left edge loses half a frame (~16 pt). Seed 3, three frames at 977 pt,
  overran the steering bar before any input.
- **P-UI-2:** seed 1, four shots and 15 cues at 1024×680 spilled a hit box
  below the window. Seeds 1/4/5 retain the dim take/track, selected farm RTT
  and retake placeholder contrast cases.
- **P-UI-3:** seed 1, prefix 5. Pin shot a at f115 on q in r4; adding r
  without changing the pick in r5 failed to warn.
  A review acknowledges the whole displayed revision; older pins keep their
  own history. Undoing a change can restore the same bytes without undoing
  the fact that the shot was touched.
- **P-UI-4:** click Cancel Job then press Enter. Also replay two pre-paint
  presses, replacement of the armed job, focus and deadline boundaries.
- **P-UI-5:** the studio fixture at f142 checks the full monitor address.
  Rapid replay requires lossless active stems and complete flag records,
  including quoted and non-ASCII notes.
- **M-UI-1:** seed 42, mutate the real output after zoom (`op=3`) or dispatch
  cancel on first click (`op=20`). Each mutant must fail its own oracle,
  shrink to that single action and pass with the mutation removed. Faults
  exist only in the test driver.

## Workspace, visibility and live sessions

`scripts/tear.sh` runs the evaluated-snapshot visibility check on a disposable
daemon. The posed hero is linked through visible and hidden collections.
The test checks the binary position and inventory with disabled viewport
and excluded parents, object viewport/render flags, local hide, WIRE and
BOUNDS helpers. Collection render-only flags are not exposed by the stream.

**P-UI-9** splits the length and binary payload, coalesces a heartbeat,
checks malformed lengths and indices, applies a transform-only patch,
clears a camera, removes and restores an instance and rejects stale hashes
after a new subscription.

**P-UI-10** exercises the actual disclosure and open hit targets, including
nested projects, a sibling with a common path prefix, section order and
absence of Files when every scene belongs to a project. It checks the camera
menu, focal-length labels, one-camera toggle, orbit and shading exits from
Render. On Metal the projected corners of a rolled camera must land on its
own frame, with the up marker outside the top edge.

**P-UI-11** checks backing dimensions on Retina and standard displays and
changes height alone. Lens checks compare a wide and telephoto view on the
same sensor. The Metal test projects both ends of each extended corner ray
into a square viewport, verifies the authored gate and checks self-hiding.

**P-UI-12** checks signed frame ranges, play and pause, keyboard steps,
endpoint clamps and pointer scrubbing without moving the Edit playhead.
Outliner tests search a 2,005-entity inventory, open a result beyond the
first screen, exercise filtering and disclosure, distinguish entity icons,
and retain parent links in nested collection metadata.

**P-UI-13** drives discovered tabs and all six panel controls through the
slab, checks JSON dispatch and stale-selection rejection, and verifies the
separate broker routes. For the opt-in socket test set `BAKU_RUNTIME_DIR`
and `BAKU_TEST_PANEL_SESSION` to a disposable test session (local or
`peer:session`) with two cameras, a mesh, and a first panel whose first slider
reversibly changes that mesh. The test invokes the slider, checks for a new
mesh hash on the open watch, resets it, and seeks one frame and back. Set
`BAKU_TEST_PANEL_INSPECT=1` to require both mutations to be denied instead.

**P-UI-14** verifies frame-only hierarchy stability, LRU eviction, cache
invalidation, retention of deformed mesh slots, inclusive looping and
coalescing. A 1,285-instance timing test uses the actual playhead path and
requires median pose application under one millisecond with zero RPCs.

For a live regression, build the [Metal viewer](README.md#live-scene-on-apple-silicon)
and observe a disposable session with `--scene-stats` and a separate UI home.
Add, move and remove a visible object from a second client. Compare inventory,
bounds and WindowServer captures after each `scene_delta` event. Moving the
object should report zero mesh bytes. Stop the test session and restart it
under the same name. Check the offline state and a fresh snapshot. Repeat
with a paired peer using `--session studio:layout`. The context timestamp
follows external-slot upload; it does not measure display scan-out.

The Director connection property checks editor layout, masked credentials,
endpoint validation and the immutable target of an in-flight turn. The HUD
test uses the actual compositor layers for hit-overlap auditing and verifies
that floating controls cannot initiate camera drags. The canvas reaches the
bottom of the window.

The runner also executes the [standalone client tests](packages/opencode_client/)
against loopback HTTP and HTTPS servers. Set `OC_TEST_LIVE=1` for the real
local service test. The TLS fixture requires `openssl` on PATH.
