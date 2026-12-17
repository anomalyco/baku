# ba-rigid-gpu

Bake a Blender rigid-body world to editable animation:

```sh
ba rigid presets
ba rigid solve --solver AUTO --frame_start 1 --frame_end 120
ba bake.physics --kind RIGID_BODY --solver GPU --to_keyframes true --rigid_preset quality
ba describe rigid.solve --full
```

`rigid.solve` defaults to keyframes. This writes linear location and rotation
curves for selected ACTIVE bodies and removes their rigid bodies, so Blender
plays the curves on reopen. PASSIVE colliders keep their animation.
`bake.physics` retains the existing point-cache default: use `to_keyframes`
to opt into conversion. `AUTO` uses Bullet for native caches, GPU-disabled
sessions and unsupported scenes (including rigid-body constraints). Explicit
`GPU` requires a supported keyframe bake. `BULLET` requests Blender's solver.

## Model and bounds

The Rust API takes world-space positions in metres, velocities in m/s and
rad/s, local-space geometry, xyzw quaternions, and one pose per output frame
for animated colliders. Mass zero denotes an immovable or kinematic collider.
Frame zero is the initial configuration. A capsule's segment is along local Z.
Hulls need closed, convex, outward-wound triangles. Triangle meshes can be
open but cannot be dynamic. Use primitive colliders for large debris piles;
polytope SAT visits triangle features directly.

Each substep predicts poses, scatters body IDs into a spatial hash, gathers
contacts, then iterates a zero-compliance XPBD projection and velocity solve.
Colliders larger than a cell are tested separately. Contact rows are sorted by
ID after the unordered integer scatter. Each invocation writes only its own
row and body, reading a common snapshot. This targets repeatability on the
same device and driver, not matching floating-point bits between vendors.

The solver rotates the local inverse inertia into world space, computes
contact-point velocities and projects the tangential impulse into the
Coulomb disk. Restitution uses incoming normal speed. Box face clipping
reduces a patch to a representative point. Centred vertical support chains
use shock propagation. Swept face checks cover fast primitives crossing a
static slab; arbitrary dynamic pairs use discrete substeps. This is not a
general continuous collision or bonded fracture solver. The showcase uses
separate, pre-fractured pieces.

Eight storage bindings hold the two states, metadata, triangles, hash,
contact rows, animated poses and output. `estimate_bytes` budgets these,
uniforms, staging and retained poses before allocation. The default cap is
1 GiB. Contact storage is bounded by 128 MiB and 96 contacts per body;
overflow fails the bake. History is read back in batches of at most 64 MiB.
Blender's scene evaluation and animation-curve storage are additional costs.

## Reproduction

```sh
cargo test -p ba-rigid-gpu --lib --test rigid -- --include-ignored --test-threads=1
cargo test --manifest-path tear/Cargo.toml --test pbt_rigid_gpu -- --test-threads=1
cargo test -p ba-commands --features script --test integration rigid_gpu:: -- --ignored --test-threads=1
BA_RIGID_TIMINGS=1 cargo run --release -p ba-rigid-gpu --example pile -- 1000 1000 10000 50000
cargo run --release -p ba-rigid-gpu --example showcase -- --out ./collapse
```

The pile timing covers `solve`, including pipeline preparation, GPU work,
mapping and decoding all transforms. The repeated 1,000-body run separates
cold compilation from a warm run. On timestamp-capable devices the example
also reports the last substep in each batch. Blender's bake timer includes
dependency-graph evaluation and cache writing. Neither timing includes scene
construction or rendering; these measure different bake paths, not a ratio
of solver kernels.
