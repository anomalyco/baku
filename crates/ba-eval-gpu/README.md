# ba-eval-gpu

`mesh.evaluate` returns object-local positions, one normal per vertex, and polygon
indices. For example:

```sh
ba mesh evaluate --objects '["Skin"]' --frames '[1,10]' --solver AUTO
ba describe mesh.evaluate
```

```js
const { results } = await ba.mesh.evaluate({objects:["Skin"],solver:"GPU"});
```

`AUTO` falls back to Blender for the **entire object** on an unsupported setting,
resource limit or unavailable adapter. Each fallback row carries a reason. `GPU`
errors instead. `BLENDER` reads the evaluated viewport mesh. `apply:true` links
one detached, smooth-shaded geometry snapshot at the current frame and returns
its name. It keeps the source stack intact. The snapshot is a geometry-only
mesh; materials, attributes, UVs and loose edges are not part of this API.
Blender fallback reports differing custom normals in `corner_normals` in
polygon-corner order and preserves them on the snapshot.

## Coverage

- Armature: vertex-group LBS, or preserve-volume dual quaternions for rigid
  bone channels. Blending takes place in rig space before the mesh transform,
  including for scaled mesh objects. Influences are not truncated. Ordinary stacked armatures
  run in sequence. Envelopes, B-Bones, animated bone flags, masks and
  multi-modifier blending require Blender.
- One uncreased Catmull-Clark Subsurf, levels 1–3, finite refinement or
  default-quality limit positions. Boundary interpolation can preserve corners.
- Constant local Displace (X/Y/Z or normal); nearest-surface Shrinkwrap
  onto a triangulated target with a rigid relative transform.
- Smooth (axis masks, repeated midpoint averaging), SIMPLE Corrective Smooth
  with original rest coordinates or smooth-only mode. Full correction needs
  unchanged topology.
- Terminal Weighted Normal: face area, corner angle or their product on a
  shared smooth fan. Custom normals in Blender are quantized, so comparisons
  use a vector tolerance.

Frame ranges share base geometry and settings. For animated armatures the
command samples pose palettes with the source stack temporarily muted using
the same restoration transaction as playback capture. Hidden rigs retain
their Armature dependency during sampling. Animated modifier
settings and moving target queries fall back. Playback packs themselves carry
transform tracks and skin palettes, not per-frame mesh arrays.

## Execution

`Evaluator::new` compiles CPU topology tables, packs frame-major bone palettes,
and allocates the staging and ping-pong buffers. Call `run` for one compute
submission over the batch or `run_frame(i)` to scrub a single palette.
Each dispatch has three storage bindings and one uniform. Readback copies
only the final positions and normals. The device and shader pipelines are
cached. The caller's buffer budget includes staging and transient coordinates,
but not CPU preprocessing or backend driver overhead.

The JSON command caps results at 8 million combined position, normal and
face-corner entries. Use the Rust API directly for large animation batches.
Geometry is frame-major; all frames share the same face array.

## Checks and benchmarks

```sh
cargo test -p ba-eval-gpu
cargo test -p ba-eval-gpu --test hardware -- --ignored --nocapture
cargo test -p ba-commands --features script --test integration mesh_evaluate_parity -- --ignored --nocapture
cargo test --manifest-path tear/Cargo.toml --test eval_gpu --locked
cargo run --release -p ba-eval-gpu --example batch
cargo run -p ba-commands --features script --example mesh_eval
BA_EVAL_SCENE=/path/to/scene.blend cargo test -p ba-commands --features script --lib evaluate::bench::scene_batch -- --ignored --nocapture
```

The synthetic fixture is a 5,000-vertex two-bone torus (DQ → finite Subsurf
L2 → SIMPLE corrective smooth-only → Weighted Normal). The Blender timer
includes frame seeks and `to_mesh`/clear. The GPU timers cover warmed
single-frame or batched execution, including readback; palette acquisition,
topology preparation and JSON serialization are outside these timings.
The private-scene diagnostic prints the eligible stack counts and separately
times Blender scene evaluation, GPU setup and replay. Scene seeks also evaluate
objects outside the supported subset. These are component timings, not
end-to-end command speedups.
