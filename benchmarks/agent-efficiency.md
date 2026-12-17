# Parallel shot fixes and swept clearance

## Repeating the geometry measurement

Use a disposable copy and one fresh named session per executable. Open the
same shot, then time each of the following as a separate `ba script` program
using `summary.elapsed_ms` (not file-open time). Compare the returned arrays
in order. For a warm measurement repeat the batch in that session. Include
the first call separately: device setup and contention can dominate it.

```js
const pairs = [{a:"Body", b:"Coat"}, {a:"Finger", b:"Coat"}];
const rows = [];
for (let frame = 1; frame <= 36; ++frame) {
  for (const pair of pairs) {
    const r = await ba.spatial.clearance({...pair, frame});
    rows.push([r.state, r.signed_distance_mm]);
  }
}
return [C.scene.frame_current, rows];
```

```js
const pairs = [{a:"Body", b:"Coat"}, {a:"Finger", b:"Coat"}];
const r = await ba.spatial.clearance({pairs, frame_start:1, frame_end:36});
return [C.scene.frame_current, r.results.map(x => [x.state, x.signed_distance_mm]), r.gpu];
```

The private test shot used a copy of the Kit asset with a keyed right
forearm, a 10,582-vertex linear-skinned body, a 6,003-vertex coat with
Solidify and level-2 Subsurf, and the bone-parented index nail. Names
above are abbreviated. The playhead started at 7. This is a derived pose
test, not the full production scene or a replay of the reported 65 s.

Pass 1 uses one Blender sweep, shared per-frame meshes and Rayon.
Pass 2 also shares static BVHs across frames. For a GPU-specific run,
track a triangulated copy of the nail with a unit-weight translation
bone using the 36 sampled fingertip offsets. Keep the coat stationary in
world space and test that pair. This lets the sweep mute the source
modifier, sample only palettes, then submit the poses together. The GPU
path deliberately excludes arbitrary rotations, blended weights and
changing polygon diagonals: even small rounding differences can flip the
state or the penetration witness. These inputs use Blender's evaluated
mesh, as does a busy GPU. The returned `gpu` list names meshes actually
evaluated on device. Timings measure the combination of sharing, fewer
seeks, BVH parallelism and eligible GPU work, not a GPU-only speedup.

## Cold production brief

Give fresh Astra high sessions isolated copies of the same three scenes,
the corresponding release binaries and SKILL.md. Only the working directory
changes between arms. Allow delegation, without prompting specific commands.

1. Preserve the playhead and animation; shift Hand right uniformly so its
   minimum exact clearance from Coat over frames 1–36 is 2–4 mm.
2. Set the stage floor Principled roughness to 0.78 and metallic to zero.
3. Center the end title at x=y=0 without changing the type or camera.

Require one new blend and small camera PNG per scene. Independently compare
input bytes, reopen each output and check the motion, minimum, playhead,
shader values, title and camera. Count assistant messages, output tokens
and tool runtime (ran to completed) from session events. Record concurrent
edits, board use, batch clearance and Workbench from the calls themselves.
A single paired trial is evidence of behavior, not a latency guarantee.
