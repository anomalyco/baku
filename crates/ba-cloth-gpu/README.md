# ba-cloth-gpu

Experimental fixed-topology, world-space XPBD for mesh garments and [volumetric soft bodies](#volumetric-soft-bodies).

`ba bake.physics --kind CLOTH` defaults to `AUTO`. It selects GPU on an enabled
daemon with a compatible adapter unless preflight rejects the request (for
example pressure, sewing, internal springs, dynamic rest mesh or a non-unit
frame step). Check `solver_used` and, on fallback, `fallback_reason`.
`--solver BLENDER` forces native baking. `--solver GPU` and `ba.cloth.solve`
surface errors instead of switching solvers. Once sampling or publication
starts, errors are not retried through a different backend.

Use a **copy** of the scene for GPU playback: a successful solve replaces CLOTH with absolute shape keys, disables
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
    objects: ["Shirt", "Coat"], frames: 190, preset: "wool_coat", iterations: 2,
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
  **Conflicting targets:** if two full pins prescribe an edge longer than 105%
  of its rest length, the garment switches to yielding attachments for the
  rest of the take. This can move pins substantially. Check
  `gpu_cloth.layers[].max_pin_displacement_m` and `max_extension_percent`.
  Set `relax_pins:false` to insist on the original tracks, or true to start
  with yielding attachments. This path alternates a unilateral stretch
  envelope with local contact planes and restarts its momentum on refresh.
  Yielding fits use a four-point rest-curvature stencil instead of the signed
  angle gradient near folds. Their projected writes use a binary grid of
  2⁻²⁰ m to keep small rounding errors out of the feedback loop. After
  the projected sweeps, the solver reconciles residual edge stretch
  across the entire garment before re-querying contact. Each endpoint
  can use half the remaining slack to 109% of rest length on its
  tightest incident edge. This limits how far opposing contact planes
  can pull a seam apart. It is not a global strain bound or a guarantee
  of clearance when the garment is trapped inside intersecting surfaces.
  Every substep uses this fit. Before a sample becomes a moving
  collider for the next layer, extra sweeps reconcile residual chains
  above 8.5% extension. Contact recovery and the velocity bound run
  after those sweeps.
  A mass-weighted one-ring damper acts on relative velocities in yielding
  fits. Playback uses the solved samples directly, including during holds
  (`damped_samples` remains zero).
- The seven presets are estimates. Without a preset, per-point mass is
  converted to area density and stiffnesses scale reference compliances
  inversely. This is an approximation, not Blender parameter parity.
  `use_self_collision` and `self_distance_min` control self contact unless
  overridden. Scene fps and gravity apply. `wind` is a uniform velocity.
- The shared lazy wgpu device uses eight storage bindings. Separate grids
  use integer atomic linked lists and stable nearest-feature tie breaks.
  Small moving triangles insert their unpadded bounds into at most eight
  fine cells. The query covers the contact band (at most three cells
  per axis), so a wide initial search does not scatter each triangle
  across a large shared bucket. Larger faces use a coarse grid with
  padded bounds and a single-cell query. Exact barycentric closest
  points supply normal distance and tangential surface motion.
  Back-face tests compare against the previous moving face and
  the estimated segment crossing. Yielding fits additionally recover initial
  overlaps against consistently oriented closed shells within the search
  band, prioritizing body clearance where two margins cannot fit.
  Contact cancels approaching normal velocity relative to the moving
  feature and bounds friction by the normal impulse. Penetration repair
  and fit projection do not supply additional launch speed.
  The gap defaults to cloth distance plus the largest active
  collider margin. Self contact examines nearby vertices and their incident
  faces in a 27-cell stencil, excluding connected neighbors. On a single
  connected panel the gap is limited to 90% of rest separation; disconnected
  panels keep the requested gap even if initially too close. A snapshot keeps
  neighbor reads independent of correction writes.
- `budget_mb` limits estimated device buffer allocations (512 MiB default,
  2048 MiB maximum); pipelines, driver allocations and host playback are
  separate. At most 40 million vertex samples and 10,000 frames are accepted.
  Keyed or shared source meshes are copied before publishing, with the source
  retained as a datablock. Integer frames are the playback contract.

## Collider animation

Both `gpu_cloth` and `gpu_softbody` include `colliders` and `collider_eval`
in the bake receipt. The two script solve helpers use the same paths.

- `GPU_RIGID` uploads a fixed local mesh once and samples the object matrix.
- `GPU_SKIN` runs a single linear armature through `ba-eval-gpu`. It uses
  all deform weights, including vertices with more than four influences.
- `GPU_EVAL` streams the supported modifier stack. This includes rigid
  preserve-volume bone channels, uncreased Catmull-Clark, constant local
  displacement, Smooth, SIMPLE Corrective Smooth and nearest-surface
  Shrinkwrap against a rigidly moving target. Full corrective reconstruction
  requires the original topology; after subdivision use smooth-only mode.
  Terminal Weighted Normal does not change positions.
- `EVALUATED` reads Blender's evaluated mesh for this object only. Check
  `reason` for unsupported settings, animated modifiers, shape keys, moving
  target geometry or resource limits. A DQ channel acquiring scale switches
  to this path on that frame. Mesh topology must stay fixed during the bake.

Blender supplies the first visible loop triangles after subdivision. Cloth
uses the matching evaluated pose once to identify outward closed shells
for overlap recovery. For each Shrinkwrap object, both solvers first collect
visible poses with the supported stack muted where possible. A GPU preflight
compares the first visible pose to Blender (0.001 mm world-space threshold)
and checks every pose for competing projections within a small tolerance.
The guard includes offset-sensitive contacts and the scale of world translations
before cancellation. Every 128 submissions a queue fence bounds outstanding
work without reading or clearing the result. Both checks set one sticky word: **one four-byte read per object per take**.
Rejection restores the full Blender stack before sampling the first endpoint.
The solver never consumes a rejected prefix. Other resident stacks require
no admission readback.

Accepted poses are replayed from their input palettes, without retaining a
take of vertex buffers. Changed poses switch to Blender. This trades an
extra scene sweep and GPU evaluation for fewer synchronization points.
Target-space projection and traversal follow Blender's binary loop-triangle
BVH; the guard remains necessary because upstream floating-point arithmetic
and Blender's previous-vertex seed can change the nearest hit. The distance
tolerance is a heuristic, not a guarantee of exact parity on arbitrary meshes.

The GPU producer retains immutable weights, subdivision tables and target BVHs.
Each frame's final local positions feed a world-space endpoint kernel on
the XPBD device. The solver copies those endpoint pairs device-to-device
before reducing triangle span and travel for the spatial hash. Each layer
uses the same producers, then appends earlier garments. Visibility resets
the sweep on reactivation; reflected transforms reverse the contact normal.
A live Blender dependent can require leaving a source stack enabled.
The garment's own upstream geometry still supplies its pin targets.

`collider_eval` counts `gpu` and `cpu_fallback` objects and `cpu_mesh_reads`
(fallback frames only, excluding setup reference geometry).
Milliseconds here are host timings:
setup, pose capture, GPU command submission and Blender fallback. Setup
includes Shrinkwrap preflight and the status wait. Other GPU work can overlap solver work; it is not a GPU timestamp. `evaluate_ms` measures
the whole dependency graph update separately. For numerical diagnostics:

```sh
BA_COLLIDER_SCENE=/path/to/unbaked.blend cargo test -p ba-commands --lib \
  cloth_gpu::colliders::scene_parity -- --ignored --nocapture
cargo test --locked --manifest-path tear/Cargo.toml --test pbt_resident_colliders
```

The ignored test keeps Blender live and compares the world endpoints to
`to_mesh()` every frame. It fails above 0.001 mm and on unexpected fallback.
In mixed scenes specify the exact permitted CPU objects as JSON, for example
`BA_COLLIDER_FALLBACKS='["Fallback"]'`. Nearest-surface queries
at nearly tied features can choose different primitives; validate the
actual scene before relying on that bound.

## Pin feasibility

For two target vertices separated by distance `D`, a connecting path with
rest length `L`, and maximum extension `e`, at least one target must miss by
`max(0, D - L * (1 + e)) / 2` or more (triangle inequality). On the wool-coat
stress fixture, a 15-edge path connects pins 9688 and 3644. At frame 120,
`D = 269.751 mm` and `L = 144.092 mm`. Even before collision is considered,
a 5% strain ceiling implies at least 59.227 mm of yield. Changing the control
track or the rest pattern is necessary to require both 10 mm and 5%.


## Limits

Use outward-wound collision meshes, stable vertex order and a nondegenerate
manifold cloth mesh. Topology changes, sewing, pressure, wind effectors,
animated material settings, per-collection collision filtering and exact
Blender rest-key behavior are not supported. Discrete contact can miss fast
crossings, edge-edge contact and large triangles spanning the self stencil.
Overfull contact chains fail the solve. Hard pins can prescribe intersections.
Check the result on the target motion, including the shortest edges. Integer-frame playback
does not imply that a fresh simulation reproduces its inputs or its result bit
for bit. Test repeated solves on the same device and driver; cross-backend bit equality is not a contract.

## Reproduce

In separate fresh sessions, use the same setup for each backend. The setup
script clears the current scene. Compare `elapsed_ms` on the complete bake;
GPU admission is reported separately in `gpu_wait_ms`. `gpu_cloth` breaks
out scene evaluation, bulk reads and key writes. `layers[].solver_ms` times
host submission and capture (including upload, readback and conversion).
These overlap GPU work. Up to 16 outer-layer samples are read per transfer;
an inner garment must feed the next collider before advancing the scene.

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

## Volumetric soft bodies

`ba bake.physics --kind SOFT_BODY` selects the GPU for supported mesh
modifiers on a GPU daemon. `AUTO` falls back to Blender at preflight (GPU
off, no adapter, non-unit step, self-collision, stiff quads or unsupported
object type). `BLENDER` selects native point caches. `GPU` fails explicitly.
Use `solver_used` and `fallback_reason` to check. As with cloth, **save a
copy**: successful GPU publication replaces the modifier with absolute
shape keys, disables the upstream stack and retains downstream modifiers.
`bake.clear` clears native caches; it cannot undo this conversion.

```sh
ba softbody presets
ba describe softbody.solve
ba softbody solve --objects '["Seat"]' --solver GPU \
  --gpu_softbody '{"preset":"cushion_foam","resolution":10,"iterations":2}'
```

```js
return await ba.softbody.solve({
  objects: ["Thigh"], frames: 120, solver: "GPU",
  preset: "muscle", resolution: 18, iterations: 6, goal_stiffness: 0.95
});
```

- Use a closed, fixed-topology surface. Triangle/box overlap and exterior
  flood fill select occupied voxels. Each cell center connects to twelve
  matching face triangles on a body-centered lattice. Interior cavities
  fill, close surfaces may bridge, and thin details below the cell size
  follow a coarse proxy. `resolution` (1–40, default 6) counts cells on
  the longest axis. Rust callers can supply their own nodes, tetrahedra
  and embedding or use `Cage::explicit` to sample the nodes directly.
- Four barycentric weights transfer every render point from its containing
  tet. With `use_goal`, a named `vertex_group_goal` supplies painted
  weights remapped through the goal range, otherwise `goal_default` applies. The normalized transpose of
  the embedding lifts displacements and local painted-patch rotations to the cage. Weight 1 follows
  the evaluated surface exactly; softer goals use `goal_spring` or the
  override. Hard targets take precedence over collision.
- The six presets are passive isotropic estimates in SI units. Density
  is kg/m³, Young's modulus Pa, Poisson ratio 0 ≤ ν < 0.5, damping s⁻¹,
  friction dimensionless. Without a preset, point mass scales reference
  density independently of render subdivision, pull/push/bend scale stiffness and damping includes medium drag from
  the modifier. These are approximations, not a spring-by-spring match.
- The coupled stable Neo-Hookean XPBD solve uses signed `J = det(F)`,
  `‖F‖` and rest-volume-scaled compliances (Macklin & Müller, 2021).
  With physical Lamé coefficients λ and μ, the determinant coefficient
  is λ + μ and its offset is 1 + μ/(λ + μ). A separate geometric repair
  handles mirrored and rank-deficient elements. Greedy colors assign all
  four vertices exclusively. The same eight storage bindings serve cloth
  and solids. Gravity, damping, moving triangle contact and Coulomb friction
  are evaluated at each substep. Each submitted frame ends with one GPU
  surface transfer; up to 16 independent frames share a readback.
- Increase `iterations` (1–8, default 4) for heavy indentation or near-incompressible
  materials. Use closed outward-wound obstacles and enough substeps (8–20, default 16)
  for their speed. Contact tests cage nodes against triangles, not every
  embedded point or edge. Open borders, large per-step motion and
  inconsistent targets can allow penetration. Volume accuracy depends
  on load, resolution, material and iteration budget. Reproducibility
  is measured on the same device/driver, not between different GPUs.

Reproduce the compression and replay audit, the Blender drop and cold
reopen tests, and the property checks:

```sh
cargo run --release -p ba-cloth-gpu --example indent
cargo test --release -p ba-commands --features script --test integration softbody_gpu:: -- --ignored --nocapture --test-threads=1
cargo test --manifest-path tear/Cargo.toml --test pbt_softbody_gpu
```

`examples/soft_studio.js` clears the scene and bakes the 96-frame jelly
and cushion shot in a fresh GPU session. Use `ba render.sequence` for
frames 1–96 at 24 fps.
