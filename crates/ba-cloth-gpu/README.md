# ba-cloth-gpu

Experimental fixed-topology, world-space XPBD for mesh garments. The default
`bake.physics` cloth path is still Blender. Use a **copy** of a scene for GPU
playback: a successful solve replaces CLOTH with absolute shape keys, disables
the baked upstream modifiers and keeps the finishing stack. This is a scene
conversion, not a point cache that `bake.clear` can reverse. Save to a new
`.blend`; reopen the input to change simulation settings.

```sh
ba cloth presets
ba describe cloth.solve
ba describe bake.physics --full
ba bake.physics --kind CLOTH --solver GPU --objects '["Shirt","Coat"]' \
    --frame_start 1 --frame_end 190 \
    --gpu_cloth '{"preset":"wool_coat","substeps":20,"iterations":2}'
# Shorthand using the default step count:
ba cloth solve --objects '["Shirt","Coat"]' --gpu_cloth '{"preset":"wool_coat"}'
```

```js
const fabrics = ba.cloth.presets();
return await ba.cloth.solve({
    objects: ["Shirt", "Coat"], preset: "wool_coat", iterations: 2,
    wind: [0.2, 0, 0], thickness: 0.004, self_distance: 0.003
});
```

`ba.cloth.solve` delegates to `ba.bake.physics` so scene-write policy,
admission and cancellation apply to both. CLI options go under `gpu_cloth`;
the script convenience function takes the same fields flat. Empty selection
uses scene order. Specify inside-out order for layers: each garment sees
the previous garments as moving surfaces, with no feedback to lower layers.

## Model

- Blender's loop triangles, original edge set and evaluated pre-cloth vertices
  provide the rest mesh on the first frame. All lengths assume one Blender unit
  per metre. Original edges share stretch compliance in both weave directions;
  added triangulation diagonals use shear compliance. Each manifold interior
  edge contributes one signed dihedral with the initial rest angle.
- Each color has exclusive writes to its vertices. A GPU dispatch boundary
  separates colors. Multipliers are reset at the first iteration of each
  small step. Area-weighted masses, per-incident-triangle drag/lift, velocity
  damping and shortest-path limits to hard anchors run alongside these
  constraints. `vertex_group_mass` takes precedence over a group named `Pin`.
  Weight 1 follows the evaluated position; partial weights use soft pins.
- The seven presets are estimates. Without a preset, per-point mass is
  converted to area density and stiffnesses scale reference compliances
  inversely. This is an approximation, not Blender parameter parity.
  `use_self_collision` and `self_distance_min` control self contact unless
  overridden. Scene fps and gravity apply. `wind` is a uniform velocity.
- The shared lazy wgpu device uses seven storage bindings. Two flat hashes
  use integer atomic linked lists and stable nearest-feature tie breaks.
  Moving body triangles insert expanded AABBs into at most eight cells;
  exact barycentric closest points supply normal distance and tangential
  surface motion. The gap defaults to cloth distance plus the largest active
  collider margin. Self contact examines nearby vertices and their incident
  faces in a 27-cell stencil, excluding connected neighbors. A snapshot keeps
  neighbor reads independent of correction writes.
- `budget_mb` limits estimated device buffer allocations (512 MiB default,
  2048 MiB maximum); pipelines, driver allocations and host playback are
  separate. At most 40 million vertex samples and 10,000 frames are accepted.
  Keyed or shared source meshes are copied before publishing, with the source
  retained as a datablock. Integer frames are the playback contract.

## Limits

Use outward-wound collision meshes, stable vertex order and a nondegenerate
manifold cloth mesh. Topology changes, sewing, pressure, wind effectors,
animated material settings, per-collection collision filtering and exact
Blender rest-key behavior are not supported. Discrete contact can miss fast
crossings, edge-edge contact and large triangles spanning the self stencil.
A crowded hash cell can become quadratic. Hard pins can prescribe intersections.
Check the result on the target motion, including the shortest edges. Repeatability
is for the same device and driver, not cross-vendor floating-point identity.

## Reproduce

In separate fresh sessions, use the same setup for each backend. The setup
script clears the current scene. Compare `elapsed_ms` on the complete bake;
`gpu_cloth.layers[].solver_ms` only times advances including readback.

```sh
ba script crates/ba-cloth-gpu/examples/studio.js --atomic false
ba bake.physics --kind CLOTH --solver BLENDER
# In a fresh session, repeat setup then:
ba bake.physics --kind CLOTH --solver GPU \
  --gpu_cloth '{"preset":"wool_coat","substeps":20,"iterations":2}'
ba script crates/ba-cloth-gpu/examples/measure.js --atomic false --timeout_ms 600000
```

For a binary repeatability check give `measure.js` an explicit `--root` and
`--params '{"prefix":"run1-"}'`, repeat with another prefix and compare the
five frame-major f32 files byte for byte. Recheck after saving and reopening.

```sh
cargo test --release -p ba-cloth-gpu -- --include-ignored --test-threads=1
cargo test -p ba-commands --features script --test integration cloth_gpu:: -- --ignored
cargo test --manifest-path tear/Cargo.toml --test pbt_cloth_gpu
```
