# Baku properties under tear

What the tear suite holds Baku to. Every property has an id; a test names the ids it
covers in its doc comment, and a failure's identity (`assert:<name>`) starts with the id
(`assert:M-SNAP-1@objects.Cube.location`, `P-FR-3` in a PBT panic) so a report maps straight
back here.

Two layers (tear's PRINCIPLES.md):

- **P-\***: native properties (`tear-pbt` under `cargo test` in `tear/`) over parsers,
  codecs, the validator, diff algebra, imaging, config, the job queue, naming, edit invariants and the farm stores.
  The PR profile defaults to 100 cases (`PBT_PROFILE=nightly` for 1000); expensive native edit
  trials set their own counts.
- **M-\***: model-based tests with seeded, shrinkable action sequences. The daemon models
  (`tear-host`, `tear/run.sh`) open **real** `ba-daemon` processes with in-process Blender
  per trial and drive the real front doors (socket protocol, `ba` CLI, `ba mcp`). State is a small
  reference model of what was done; Blender itself (through `script.run` reading `bpy.data`)
  is a second, independent oracle next to `scene.inspect` / `snapshot.diff`.
  **M-EDIT** drives the sessionless `ba-edit` library directly under `cargo test`, with a
  shrinkable action program, a separate history model and decoded movies as its oracles.
  **M-LINT-2** runs shrinkable scene histories under `cargo test` and shares its reference
  model with the `lint` daemon test. `tear/check.sh --lint` runs just the dedicated lint
  targets (200 cases/property, 100 histories and 100 full 20-step daemon trials; override with
  `LINT_CASES` and `MBT_RUNS`). The ordinary gate discovers both targets and the host.
  **M-FARM** runs in `cargo test` so that transport faults are delivered in a reproducible order.
  **M-CLOUD** runs the broker and durable reservations in the Tear host itself.

## Platforms

The suite runs on Linux, macOS and Windows. Windows uses native AF_UNIX sockets (the endpoint is a
socket file there too) and `TerminateProcess` where Unix sends signals. What the platform cannot
express is not run, never silently weakened: M-LIFE-7 (removing the socket file under a live
daemon) and M-LIFE-6's whole-runtime-folder removal are Unix-only, because Windows keeps a bound
AF_UNIX socket file open; the GPU-device observation (`ba-test-support::gpu_devices_open`) reports
an error on Windows instead of an empty list, so GPU-leak properties run on Linux and macOS.

## P: native properties

### P-PM: scene pipeline (`tests/pbt_perf_mog.rs`)

Run `cargo test --locked --release -p ba-scene-graph --lib pbt_perf_mog`.
On Linux with OptiX, set `BA_CYCLES_WORKER` to the staged binary and append
`-- --include-ignored --test-threads=1` to exercise the native comparison.
The Tear workspace forwards the GPU test only when both the worker path
and an explicit `OPTIX` entry in `BA_CYCLES_DEVICES` are present.

| ID | Invariant |
| --- | --- |
| P-PM-1 | 1,024 seeded multi-stream scenes produce identical serial and parallel BSG1 payloads, descriptors and roots, including signed zero. |
| P-PM-2 | Segmented encoded tiles and contiguous assets share a digest and allocation. A conflicting ID or corrupted payload is rejected. |
| P-PM-3 | Linux OptiX: the same 204,800-triangle grid and cube produce ≥100 dB PSNR on both 512×512 AgX and linear pixel planes with serial and parallel worker ingestion. |
| P-PM-4 | Linux: after four warm-ups, 20 more 16 MiB scene loads stay within 32 MiB of warm RSS; lease and region counts return to zero each round. |

### P-CCL-PRODUCTION standalone Cycles
- **P-CCL-PRODUCTION** With `BA_CYCLES_WORKER` set, compare the linear RGB
  of a lit UV atlas, transform plus vertex motion, hair strands and a generated
  OpenVDB cloud with the installed Cycles oracle (minimum PSNR 60 dB).
  Empty UV coverage must fail before writing files. On Linux OptiX, replace
  a deliberately different proxy mesh with a fenced wgpu position export,
  compare against canonical CPU positions, reject malformed leases and check
  resource counts across 100 alternating topologies. See
  [the worker protocol](../native/ba-cycles-worker/PRODUCTION.md) and
  `tests/mbt_cycles_production.rs` for the device matrix and invocation.

### P-BL-CORPUS · Blender 5.3.1 differential

`cargo test --manifest-path tear/Cargo.toml --test blender_parity_corpus`
checks the manifest, including the minimum case counts. The binaries and private
fixtures live outside git. On the Linux review machine:

```sh
export BA_PARITY_CORPUS="$HOME/work/blender-parity-corpus"
cargo test --manifest-path tear/Cargo.toml --test blender_parity_corpus -- --ignored --exact corpus_integrity
# Use the reviewed source in the dataset to build the standalone adapter against this checkout.
"$BA_PARITY_CORPUS/build-probe.sh" "$PWD"
export BA_PARITY_PROBE="$BA_PARITY_CORPUS/.scratch/probe/target/release/corpus-probe"
export BA_CORE_CYCLES_WORKER=/absolute/path/to/packaged/ba-cycles-worker
cargo test --manifest-path tear/Cargo.toml --test blender_parity_corpus -- --ignored --exact stock_vs_native --nocapture
```

The integrity check streams SHA-256 over the inputs, auxiliary assets, and
goldens. The differential launches the supplied probe **once per scene** with
`INPUT.blend OUTPUT_DIR`. It is intentionally red until parity is achieved.
The probe and worker run independently of the Tear harness; the latter has
the usual development dependencies. Never distribute private fixtures.

- `result.json` must report `open: true` with no error, mesh names and counts,
  offsets into `verts.f32` (little-endian world-space XYZ, offsets in vertices),
  and armature-space bone matrices by name. Mesh vertex distances and absolute
  bone component differences are bounded by `1e-4`. This checks the evaluated
  mesh streams and poses, not arbitrary curve or volume data.
- `native.exr` and `native.png` must each reach 60 dB RGB and alpha PSNR at 512²
  (OptiX, seed 42, 8 samples, AgX, no denoising). Peak is fixed at 1 for both
  formats. A highlight above 1 does not relax the threshold.
- `native.glb` must be byte-identical to the stock current-frame export.
  A `glb_error` or a mesh-only diagnostic projection fails this strict gate.
  Differences in serialization alone can fail it.

The manifest includes small Python generators for the raw, compressed,
reflected-instance and historical controls. For example, in a **fresh**
directory containing `blends/`, extract `.generators.controls | join("\n")`
with `jq -r` and run it with stock Blender 5.3.1 in background mode.
Regeneration can change `.blend` addresses and hashes; the archived files
define the pinned baseline. Other generators, probe source and run scripts
are part of the private dataset.

### P-PB · Authored Blender meshes and native binary glTF

Run `cargo test --manifest-path tear/Cargo.toml --test pbt_parity_burndown`.
Each property runs 1,024 shrinkable seeds in an isolated release-mode
`ba-blend` integration executable. Replay a minimized example with e.g.
`BLEND_CASE=42 cargo test --locked --release -p ba-blend --test parity_polygon`.
Fixtures are generated in memory.

- **P-PB-1** Compare legacy SDNA layouts with modern mesh attributes, including
  positions, edges, face offsets, corners, UVs and material slots. Check that
  in-place edits respect the record stride.
- **P-PB-2** Project rotated polygons of 3–64 corners in either winding.
  Check signed area (absolute error below 1e-4), orientation, corner bounds and
  determinism with concavities, duplicates, collinear runs and collapsed rings.
- **P-PB-3** Check material partitioning and reflected instances. glTF determines
  front faces from the world determinant; a reflected node needs no index swap.
- **P-PB-4** Read back binary glTF chunks, buffer views, accessors, indices,
  attributes and world bounds for generated meshes.
- **P-PB-5** Round-trip shader sockets and links, camera and light fields;
  use SDNA edits to exercise Mix, Image, orthographic and non-point variants.
- **P-PB-6** Compare grid sizes at 4× triangle count, bound encoded bytes and
  verify index counts. A separate 102,400-triangle case measures import/export
  time and caps Linux process peak RSS at 256 MiB.

The static path (`cargo run --release -p ba-blend --example native_glb -- in.blend out.glb`)
exports authored mesh data directly. These properties do not substitute for
the evaluated BSG1, rendering or byte-identical full-scene gates above.

### P-BL lossless Blender files
- **P-BL-1** Truncate at generated byte offsets and corrupt BHead sizes, SDNA
  table counts and compressed streams. Invalid structural boundaries return
  errors within the expansion budget. Mutated inputs must never panic.
- **P-BL-2** Generate transformed meshes and shaders. Two independent encodes
  agree, including after decompression. Preserve injected opaque blocks and
  every untouched byte through a fixed-width edit.
- **P-BL-3** Three generated cases use the installed Blender 5.3 `ba` (override
  with `BA_BLEND_ORACLE`). Compare positions, topology, UVs, transforms, camera,
  light and shader values through RNA, render, save with Blender and check the
  edited file on reopen. Each case has its own temporary directory and session.

### P-QA isolated renders and policies
- **P-QA-1** Vary aspect, field of view, literal/glob selection and prior visibility.
  A hidden or occluded subject fills the center. Replaying its recorded view matrix
  and vertical FOV reproduces every RGB pixel. Restore flags after success and failure.
- **P-QA-2** For N bare meshes and a missing texture UV, suppressing no_material
  accounts for N rows. Adding geometry_only accounts for N+1 and removes the UV
  error before escalation even when the result limit is zero.

### P-LINT evaluated scene diagnostics
- **P-LINT-1** Inject four known defects in each of 100 scenes: a buried mesh (both
  name orders), an animated crossing of known depth and outline, an anisotropic
  quad and a flipped island. Match the entire reported set, including no findings
  for a clean quad, touching solids or a baselined kitbash. Restore the playhead.
- **P-LINT-2** A solid buries its prop; an open room, an inward hull and a two-wall
  cavity do not. Include a grazing exit and check direction and depth after a common
  translation, rotation and positive uniform scale.
- **P-LINT-3** Diagonal UV maps give known singular values, determinant signs and
  density deviations. Check strict cutoffs and missing/linked layers through Mapping,
  including named UV maps. Reordering polygons or cycling loops on an affine quad
  preserves the report and produces an empty baseline diff, even across a diagonal swap.
- **P-LINT-4** Save, permute, deepen, promote by a few float steps, introduce,
  resolve and re-save. Only new or increased issues survive; a severity promotion
  survives the numeric tolerance. **P-LINT-4-budget** counts streamed entries across
  flushes and checks atomic rejection over each of the byte and entry limits.
- **P-LINT-5** An unselected card can hide just the contact. Reject a non-camera
  explicitly. Project a visible UV defect analytically and verify the highlighted
  pixels and rendered content with and without a cropped border.
- **P-LINT-6** Advisory and strict results count before truncation. Check process
  exits (0/6) in the host; compare decoded still, sequence and sheet pixels before
  and after lint in the native property.
- **P-LINT-7** Compare posed edge and area ratios with an analytic local scale under
  random world rotations and loop permutations. A non-deforming mask must not
  count toward skin weight sums, influence limits or dominant bone attribution.
- **P-LINT-8** Rotate and scale a head rig with shallow curls and beard, varying
  penetration and binding. Keep the same curls hitting the shoulder, deep hair,
  stamp/glasses, torso/pillar and garment/skin crossings actionable.

### P-FR framing (`ba-protocol::framing`, messages)
- **P-FR-1** `read_frame(encode_frame(v)) == Some(v)` for any JSON value under the limit
  (nested, unicode, escapes, numbers that round-trip).
- **P-FR-2** N concatenated frames read back as the N values in order, then `None` (clean EOF).
- **P-FR-3** A stream cut inside a frame is an error (`UnexpectedEof`), never `Some(_)`, never a
  panic; a cut exactly between frames is a clean `None`.
- **P-FR-4** A length prefix above the limit is rejected before the body is read or allocated;
  a body of exactly the limit is accepted, limit+1 rejected, on read and on write.
- **P-FR-5** Garbage bodies (non-UTF-8, non-JSON, wrong shape for `T`) give `InvalidData`,
  never a panic.
- **P-FR-6** `Request`, `Response` (ok and err), `ProgressEvent`, `ErrorBody` serde round-trip;
  every `ErrorCode` string form round-trips and has a non-empty `fix_hint`.

### P-SHM mesh codec (`ba-protocol::shm`)
- **P-SHM-1** Every mesh that passes `validate()` round-trips write→read bit-exactly, and the file
  is exactly `encoded_len()` bytes.
- **P-SHM-2** `validate()` accepts exactly what the reference rules accept (verts a multiple of 3,
  face sizes ≥ 3 summing to the index count, indices in range); the writer refuses the rest.
- **P-SHM-3** Any truncation, extension or byte flip of an encoded file reads back as an error or
  as a mesh that itself passes `validate()`; never a panic, never an allocation driven by an
  unchecked header count.

### P-SPEC validator and registry (`ba-spec`)
- **P-SPEC-1** Every registered command's documented examples validate against its own schema.
- **P-SPEC-2** Params generated from each registered command's schema are accepted.
- **P-SPEC-3** One mutation of valid params (drop a required key, wrong JSON type, value outside an
  enum, number outside min/max, string outside length/pattern, array outside item bounds, unknown
  key where `additionalProperties: false`) is rejected, with an error naming the mutated path.
- **P-SPEC-4** `validate_params` never panics on arbitrary JSON against any registered schema.
- **P-SPEC-5** Registry: names unique and dot-namespaced; `get`/`find_command` agree with `all`;
  MCP names unique, valid and mapping back; `by_category` partitions `all`; `search(name)` finds
  the command.

### P-CLI argument parsing (`ba-cli`)
- **P-CLI-1** Global flags give the same parse at any position in argv.
- **P-CLI-2** The same params as `--json`, `--params`, `@file`, stdin and typed `--flag value`
  pairs produce the same request params. Mixing them merges: the whole-object source is the base,
  typed flags override it per key, other keys are kept (never the source beating a flag, never a
  dropped key).
- **P-CLI-3** Typed flag coercion agrees with a reference coercer derived from each command's
  schema (integers, numbers, booleans, enums, arrays, objects).
- **P-CLI-4** Bad input (unknown flag, missing value, bad JSON, wrong type, out of range) is a
  structured error with code, exit status and a fix hint saying what was wrong and how to fix it
  (the flag, the expected type/enum/range); parsing never panics on arbitrary argv.

### P-DIFF snapshot diff algebra (`ba-commands::diff`)
- **P-DIFF-1** `diff(a, a)` reports nothing added, removed or modified.
- **P-DIFF-2** `diff(a, b)` is the inverse of `diff(b, a)`: added↔removed, before↔after.
- **P-DIFF-3** A change to any single field kind (transform, type, parent, modifiers, constraints,
  custom props, drivers, fcurves/keys, materials, scene fields) is reported at exactly that object
  and field and nowhere else.
- **P-DIFF-4** The diff does not depend on object or key order; `summary` counts agree with the
  lists.

### GPU fluid (`tests/pbt_fluid_gpu.rs`, `tests/mbt_fluid_gpu.rs`)

- **P-FLUID-SURFACE-LIMIT** Vary the domain across page boundaries. At exact fit,
  retain half-pitch sampling. One byte short names the binding, allocation or
  scene budget; raising the budget cannot erase a hardware limit.
- **P-FLUID-MESH-TWIST** Vary off-centre rigid motion, fractional time and quaternion
  sign. Check transformed distance, outward normal, point velocity against a
  finite difference, and the stationary hold beyond the last key.
- **M-FLUID-KEYED-SKIN** On a live GPU impact a welded leaf, withdraw and rotate
  it, then reopen and seek the cache. Wet sample IDs persist and the closed
  film's back vertices remain at the authored local offset on every seek.

#### V6 liquid

Run `cargo test --manifest-path tear/Cargo.toml --test pbt_fluid_gpu --test mbt_fluid_gpu -- v6 --test-threads=1 --nocapture`.
The V6 properties each run 32 generated cases on the same adapter, plus
explicit regressions where specified. They skip without a wgpu adapter.
The glass test shares its fixture with the legacy P-FLUID-GPU-15.

- **P-FLUID-V6-MGPCG**: the diagnostic longitudinal wave on odd/even rectangular
  grids, sealed or open, has nonzero initial divergence and relative L2
  divergence below 1e-4 after 24 requested iterations. Separately, run the
  production projection (4–6 cycles) in a partially filled tank with a GFM
  free surface, submerged sphere cutting wet cells and a density jump of
  1.2–4×. Both layers must lose at least 75% of their initial vertical plug
  speed (RMS of all three components), with no penetration or speed clamps.
- **P-FLUID-V6-VISCOSITY**: vary viscosity, direction and phase of a force-free
  transverse shear. Relative to the inviscid transfer, the interior mode
  follows `1/(1 + (mu/rho) k² dt)` within 0.03 and kinetic energy drops by
  at least 10%. Relative drift stays below 0.2% for linear momentum and
  1% for angular momentum, including APIC spin.
- **P-FLUID-V6-APIC**: cyclic shear of both signs exercises the legacy
  determinant above 1e6. Bound the reconstructed V6 Frobenius norm by
  `6/dt` and absolute determinant by `1/dt³` using the actual substep
  (10 ppm readback tolerance). Require saturation under rank-one and
  full-rank stress across time steps, with no primary speed clamp.
- **P-FLUID-V6-SPARSE**: compare dense and paged 8³ meshes at matched pitch
  and kernel radius. Move to a disjoint page set, resize and return on the
  same allocations. Check closed topology, counts, signed volume and seam
  positions and normals in all three axes at every extraction.
- **P-FLUID-V6-FOAM**: foam-off water and ArterialBlood have no cellular
  scratch, secondary births or additional residency over master-off,
  even with aerodynamic stripping enabled for blood. Check both through
  reset against nucleating foam-on controls.
- **P-FLUID-V6-RAYLEIGH-PLATEAU**: perturb a stationary oblique cylinder
  at `kR = 2π/10`. The central mass mode grows by over 25% before pinch-off.
  Within 96 ms a gap wider than two voxels separates the reconstructed
  surface triangles while each lobe retains over half its original mass.
- **P-FLUID-GPU-15-V6**: vary a subvoxel pane's offset. All primary markers
  and mesh vertices must remain on the incident side, including at impact.
  Check film and fog reconstruction support and reopen the sealed spray cache.
- **M-FLUID-V6-REPLAY**: generated step, inspect, cancel, reset and re-init
  histories with two timed pulses match complete particle records from an
  uninterrupted unmeshed bake, including after rejected calls. Sparse mesh
  counts and volume match a second reference inspected every frame.

### P-TEX texture extraction (`ba-imaging`)
- **P-TEX-1** Perspective quads map corners and round-trip within 0.5 pixel.
- **P-TEX-2** Tile edges match exactly. Sparse push-pull fills every hole with finite colour without inventing confidence.
- **P-TEX-3** Delighting reduces a multiplicative gradient by over half while preserving linear-light RGB ratios.
- **P-TEX-4** BVH visibility obeys segment bounds, receiver exclusion and monotonicity under added occluders.
- **P-TEX-5** Random BVH4 segments agree with a brute-force f64 plane and oriented half-space oracle.
- **P-TEX-6** Periodic quilts preserve ramp continuity at the cut and both borders.
- **P-TEX-7** Tangent normals have unit length within quantization, upward +Y and neutral transparent boundaries.

### P-EVAL-GPU Modifier stack evaluation (`tests/eval_gpu.rs`)
- **P-EVAL-GPU-1–3** Planar and weighted normals, normalized LBS and rigid dual-quaternion deformation.
- **P-EVAL-GPU-4–5** Nearest surface projection with signed offset and Catmull-Clark level 1–3 refinement.
- **P-EVAL-GPU-6–7** Bit-identical frame batches and fail-closed device buffer budgets.

### Geometry nodes and modifier evaluation

`tests/pbt_geonodes_gpu.rs` supplies Tear-generated seed batches to the
`ba-geonodes-gpu` `properties` example. This keeps the two Cargo workspaces
independent. Replay with `cargo run -p ba-geonodes-gpu --example properties -- parity 42`
(substitute `manifold` or `dag`). The runner prints the selected adapter;
on a headless host it exercises the CPU fallback only.

| ID | Invariant |
| --- | --- |
| P-GN-1 | A subdivide, normal displacement and multi-axis mirror stack has identical indices and face offsets across backends, finite positions and normals, and maximum component error below 1e-4. |
| P-GN-2 | Closed meshes retain paired, oppositely oriented edges under subdivision, mirror and solidify. A rim closes an open grid; welding near-coincident copies reduces the vertex count without invalid indices. |
| P-GN-3 | Equal seeds reproduce point coordinates exactly. Cycles, missing links and incompatible sockets produce errors. |

### P-AN native rig animation (`tests/pbt_native_rigs.rs`)

`tests/pbt_native_rigs.rs` supplies Tear-generated seed batches to the
`ba-geonodes-gpu` `rig_properties` example, keeping the isolated Tear
workspace independent while compiling the native crates in the root workspace.
Replay with `cargo run -p ba-geonodes-gpu --example rig_properties -- curve 42`
(substitute `pose`, `malformed` or `parity`). The parity mode requires a real
hardware GPU: without one it prints an explicit `skip parity:` line and the
property skips without a CPU fallback.

| ID | Invariant |
| --- | --- |
| P-AN-1 | Generated monotone Bezier F-curves return every key's value, clamp to the first/last key before and after the range, stay within the endpoint interval and never reverse direction. |
| P-AN-2 | Disabled, off and zero-influence constraints leave the owner unchanged; Copy Transforms returns the target, Copy Location/Rotation/Scale preserve untouched channels, Damped Track and Track To aim the tracked axis at the target, limits clamp only selected components, Child Of composes with its inverse and cancels it. IK reaches reachable targets, extends to full reach for unreachable targets, preserves bone lengths, head-to-tail connectivity and handedness, stays finite for pole points at the root/on-axis/at the target and is invariant under a common rigid transform. |
| P-AN-3 | For generated shaped meshes (basis, shape deltas and mixed/empty bone weights) LBS and DQS deformation on a real hardware GPU matches CPU skinning within 1e-5 Euclidean distance; geometric normals match CPU recomputation from the same final positions within 1e-5, and updated palettes/coefficients stay live across calls. No CPU fallback; no adapter reports an explicit skip. |
| P-AN-4 | Malformed curves (non-finite frame/value/handles, unordered keys), constraints (bad influence, kind, mix mode, axes, limits, inverse or non-finite transforms), IK chains (empty, length mismatch, non-positive/non-finite lengths, non-finite target/pole, degenerate bones), rigs (pose channels naming missing bones) and overrides (dangling override pointer reported as a warning, never accepted as an override) fail closed without panicking and leave inputs unmodified where applicable. |

### P-BAKE GPU mesh-map baking (`tests/pbt_bake_gpu.rs`)
- **P-BAKE-1** A closed box unwrapped into six UV cells covers every texel, with flat tangent normals and outward axis-aligned object normals at each face centre.
- **P-BAKE-2** Margin padding includes every pixel within the requested px distance of the covered island, never extends past that band, and leaves distant corners uncovered.
- **P-BAKE-3** Rigid rotations keep tangent normals flat and rotate object-space normals to the transformed face normal.
- **P-BAKE-4** Positive and negative high surfaces bake signed EXR heights and PNG heights normalized by max(cage_extrusion, max_ray_distance) in the documented range.
- **P-BAKE-5** Repeating a bake over every map and padded texels is bit-identical, with finite values and matching coverage.
- **P-BAKE-6** Settings defaults, snake_case Map names, Format names/extensions, validation bounds and rejected unknown fields match the public contract.
- **P-BAKE-7** Open sky and enclosed receivers yield exact AO, known interior thickness and a finite fully occluded bent normal.
- **P-BAKE-8** An invalid second command restores overwritten map bytes, removes new files and rolls back Blender image creation.

### P-REMESH GPU remeshing and QEM (`tests/pbt_remesh_gpu.rs`)
- **P-REMESH-GPU-1** Remeshing closed boxes and spheres in dual-contour and surface-nets modes yields finite, valid, outward-wound closed 2-manifolds.
- **P-REMESH-GPU-2** Remeshing preserves enclosed volume within voxel-scaled error.
- **P-REMESH-GPU-3** Symmetric Chamfer distance and maximum surface deviation between input and remesh stay within voxel-scaled bounds.
- **P-REMESH-GPU-4** Boolean union, difference and intersection match analytic box volumes; union and intersection commute, inclusion-exclusion holds, and smooth union/difference stay within their sharp counterparts' volume bounds.
- **P-REMESH-GPU-5** Empty boolean results (self/contained difference, disjoint intersection) return `Ok` with an empty mesh.
- **P-REMESH-GPU-6** Over-budget settings are rejected by remesh and boolean while the default budget succeeds.
- **P-REMESH-GPU-7** QEM decimation reaches `target_tris` while keeping corner UVs and every UV seam edge.
- **P-REMESH-GPU-8** Boundary-preserving QEM decimation reaches `target_tris` and keeps the open mesh's boundary edge set.
- **P-REMESH-GPU-9** Repeated remesh, boolean and decimate calls are bit-identical.

### P-IMG imaging (`ba-imaging`)
- **P-IMG-1** Contact sheet: `auto_cols` and sheet dimensions follow the documented formula, every
  tile lands in its cell (solid tiles probed by pixel), labels stay inside their tile, the pixel
  guard rejects oversized sheets with an error.
- **P-IMG-2** `model_image_size`: longest side `min(MODEL_IMAGE_MAX_EDGE, longest)`, sides ≥ 1,
  aspect kept to one pixel, never upscaled.
- **P-IMG-3** Stats: values in their documented ranges, exact for solid images, `is_blank` agrees
  with its documented rule.
- **P-IMG-STATS** Random crops: RGB and luma percentiles are ordered and match sorted samples; above, below and equal counts conserve pixels, and mask counts match a direct scan.
- **P-IMG-DIFF** Random cropped pairs: error is symmetric, self-error is zero, and RGB error, changed counts, percentages and bounds match direct comparison at each threshold.

### P-RENDER worker inputs and Metal (`tests/pbt_scene.rs`)
- **P-RENDER-1** An operator-imported numbered VDB can become a sequence and dispatch
  without reopening. Changing a sibling invalidates even a warm renderer.
- **P-RENDER-2** With a wgpu adapter, a gas bake binds a Volume at the requested start
  and offset. Its second frame dispatches immediately; deleting it blocks dispatch.
- **P-RENDER-3** A keyed procedural Ocean in GENERATE or DISPLACE mode passes worker
  verification and farm export; adding live cloth blocks both.
- **P-RENDER-4** Only a single Cycles Metal cold-kernel error on Metal retries once.
  The second outcome is final, including a permanent fault or another cold miss.
- **P-RENDER-5** Packed and referenced images exceeding 16384 pixels on either axis produce a farm
  warning naming the image, dimensions and remedy. Exactly 16384 is valid.

### P-CH farm chaos recovery (`tests/mbt_farm_chaos_fixes.rs`)

- **P-CH-1** Reclaim, reconnect, finish and cancel project the same outstanding
  frame owners in scheduler, Home status and telemetry. A worker with no
  outstanding frame cannot remain rendering.
- **P-CH-2** Cloud eligibility resolves the actual Cycles lane before provider
  creation. An explicitly disabled GPU cannot incur a rental.
- **P-CH-3** A full BKU1 v2 roster starts each authorized local or iroh
  subscription, including reconnects. Concurrent subscribers have independent
  cursors, ListSessions retains capacity, and revocation ends open streams.
- **P-CH-4** Full borders, dormant output nodes, packed images and RGB/RGBA
  8/16-bit sequences pass the real export check. Partial borders and active
  file outputs are refused. Set `BAKU_CHAOS_CORPUS` to the directory containing
  the original Italian Flat and Classroom files for read-only corpus checks.
- **P-CH-5** A healthy warm worker survives successive scenes without re-probing
  its device. Cancellation and actual child faults still retire unsafe state.

### P-FARM render farm (`tests/pbt_farm.rs`)
- **P-FARM-1** Control frames and bulk headers round-trip through the real Writer/Reader and
  header codec with the assigned epoch and sequence; truncated, badly versioned, unknown-tag or
  repeated-sequence frames are rejected. A Manifest encodes canonically, its chunks are
  equal-sized except the last, and any single-byte change (in place, inserted or removed) or
  damaged descriptor is refused.
- **P-FARM-2** Under any interleaving of pulls, commits, renewals, expiries, releases and cancel,
  verified work is never reissued, leases stay contiguous and bounded, and the counters partition
  the run; only a fully verified run completes.
- **P-FARM-3** A lease grant is usable only by its owner peer, connection epoch, attempt and
  ordinals before its deadline; renewal extends only a still-live matching grant.
- **P-FARM-4** Wrong peer, invite ID or token cannot consume a grant. Parking, verifying and
  resuming a checkpoint preserve it; reuse of a destroyed name does not. Revocation cuts off
  every grant immediately, is idempotent, survives a restart and requires explicit re-pairing.
  Re-hosting after 65 generation rotations reclaims retired grants, without evicting any of
  the 64 current grants or silently admitting a 65th.
- **P-FARM-5** Signed invitations are worker-bound and single-use. Whitespace around a pasted
  line is legal; damage, truncation, prefix/suffix junk and replay are not.
- **P-FARM-6** The real FsStore survives a close/reopen. Every leaf must match the length,
  BLAKE3 and SHA-256. Reassembly rejects changed, reordered, short or foreign content.
- **P-FARM-7** A valid invitation cannot override an unknown or mismatched ABI, profile or
  device. Checks use the same owner-relative resolver as export; an outside path or missing
  root gives `asset_outside_root` before materializing files.
- **P-FARM-8** Status is atomic and bounded to 64 KiB. Limit lists and text, strip secrets
  and control characters, report stale envelopes and keep peer prefixes unique across lanes.
- **P-FARM-9** Inactive rendering makes zero client calls even with a client installed.
  Status creates no farm directory and ignores a leftover snapshot. Enabling the policy
  reaches the same instrumented client and makes the snapshot visible.

- **P-FARM-15** Vary one bit in an evaluated pose matrix or endpoint and verify
  the sealed and reopened digests still match. An authored transform or IK edit must
  change the digest. Round-trip the reload refusal and reject unknown failure codes.

### P-FARM seams (`tests/pbt_farm_seams.rs`)

`tear/check.sh` discovers both seam targets through Cargo. `tear/check.sh --farm-seams`
runs a focused stress pass: 500 generated cases per property and 100 histories of 20 steps
each (`FARM_CASES` and `MBT_RUNS` override the counts). No physical GPU is needed.

- **P-FARM-10** Exit a child without destructors during staging or between renames. Inspect
  the interrupted prefix, then replay through `publish` before retrying. For the gap with
  no callback, finish the last rename and replay with and without the checksummed commit
  marker. After recovery every destination equals the old take (including absent frames)
  or the committed take byte for byte; no journal or `.baku-publish-*` area remains.
- **P-FARM-11** On Unix, race reads against atomic `current` switches. A stable same
  generation needs no restart. A version change or same-version repair blocks admission,
  keeps a live lease renewable and accepts its result before handover. Check the locked
  broker receipt during drain and again at replacement readiness.
- **P-FARM-12** Check both scaled sides against 65,536 and area against 64 million pixels
  at 1–1000%. Only 8-bit RGB/RGBA sequences reach the client. Capture and reparse
  `BAFLUID1`, delete the sources and bind liquid, spray, wetting, thin film, shallow
  water, scalars and VDB at different frames. Sparse extents (1 B–3 GiB) with bad headers
  distinguish refusal before copy from payload validation. Check the per-file cap and
  six retained volumes plus one proxy exceeding the per-frame scratch allowance.
- **P-FARM-13** A persisted pending route permits another dial but grants no authority.
  Check acknowledgement, restart, revoke, fresh join and pruning of expired tickets on
  reopen. On Unix, newly created keys are 0600; altered bytes, group/other permissions
  and symlinks fail closed. Restoring the original key restores the original identity.
- **P-FARM-14** A GPU warmup returning `LocalPriority` over loopback yields credit without
  reporting backend failure. Check the same GPU after resumption. Repeated mid-lease
  yields fence stale attempts; a fresh claim and the home lane finish every frame once.

### P-FP cold farm staging (`tests/pbt_farm_p2p_invariant.rs`)

- **P-FP-1** In 1,024 randomized controlled-transport trials, authenticate 2–8
  LAN and disposable invite workers and sign a simultaneous cold wave for 1–32
  distinct leaves. Exactly one primary per leaf; Home sends exactly one payload
  plus per-worker descriptors (≤1.25× unique bytes). Peers serve the other
  copies; savings are positive. Verify every recipient against the source.
- **P-FP-2** In 1,024 fault schedules, disconnect a primary after a credited
  read or stall its response at the transport boundary. Exercise the production
  revoke/timeout race, reauthorize missing reads at Home and verify every
  surviving spool byte-for-byte and by BLAKE3 under a deadline.
- **P-FP-3** Run real Home and three separate disposable worker processes over
  iroh with fresh caches, single-use cloud invites and a >24 MiB scene.
  Advertise an unreachable private NIC plus relay hint; only the authenticated
  Home path supplies the reachable mapped address. Require ≥50% secondary
  peer bytes, positive savings, ≤1.25× Home bytes and exact per-leaf BLAKE3
  proofs at the renderer boundary. Repeat with a process kill after its first
  seed receipt; both survivors must finish. Set `BAKU_TEAR_RELAY_PORT` to a
  loopback iroh-relay HTTP port to repeat with IP transports disabled and
  check that relay traffic includes peer bytes.

### P-CFG config (`ba-protocol::config`)
- **P-CFG-1** `save_to` then `load_file` round-trips every config.
- **P-CFG-2** Env override > file > default for every key in `ENV_OVERRIDES`; an invalid env value
  is an error naming the variable; deprecated `BA_*` aliases lose to `BAKU_*`.

### P-JOB job queue (`ba-daemon::JobQueue`)
- **P-JOB-1** `take_next` order is submission order (FIFO) for any
  interleaving of submits and takes.
- **P-JOB-2** Cancel: a queued job becomes terminal `cancelled` and is never taken; a running job
  gets its cancel flag; cancelling a terminal job succeeds and leaves it untouched
  (`cancelled: false`, as the job.cancel spec says); an unknown id is a structured `NOT_FOUND`.
- **P-JOB-3** States move only along queued→running→{done, failed, cancelled} and
  queued→cancelled; terminal states are sticky; `pending()`/`running()` agree with the records.
- **P-JOB-4** Retention keeps at most the cap of finished jobs, oldest finished dropped first,
  never an active job.

### P-SUP supervisor naming (`ba-supervisor`)
- **P-SUP-1** `validate_session_id` accepts exactly the reference grammar.
- **P-SUP-2** `socket_path_for` is deterministic, distinct for distinct (root, session), uses
  `<root>/s/<hash>.sock` when `<root>/sockets/<id>.sock` is too long, and is at most
  `MAX_SOCKET_PATH_BYTES` whenever that short name fits.
- **P-SUP-3** Record, log and lock paths stay inside the runtime root and differ per session; pool
  worker session ids are distinct valid ids.

### P-MCP MCP surface (`ba-mcp`)
- **P-MCP-1** Tools ↔ MCP-listed commands is a bijection (dots → underscores) plus the server-answered
  `ba_describe`, every name valid.
- **P-MCP-2** The stdio transport never panics on arbitrary lines and answers malformed input with the
  right JSON-RPC error code; a stateless direct request without its metadata is refused before
  dispatch.
- **P-MCP-3** Stateless (`2026-07-28`) metadata is checked per request before any tool runs:
  `server/discover` and every direct request after era selection need `_meta` with a
  protocolVersion string and a clientCapabilities object (missing/malformed → `-32602`,
  unsupported → `-32022`; a bare `ping` before `initialize` remains a legal legacy probe); modern
  successes carry `resultType:"complete"` (discover/list also `ttlMs:0`/`cacheScope:"private"`);
  a valid legacy `initialize` still negotiates without metadata, keeps metadata-free calls, and
  a malformed modern request never changes the era.

### BKU1 remote editing (`tests/pbt_remote_edit.rs`)

Run `cargo test --locked --manifest-path tear/Cargo.toml --test pbt_remote_edit` with the
same native libraries as P-EDIT. The tests run in-process on CPU. Programs shrink as vectors;
use `PBT_SEED` or the printed `PBT_REPLAY` token to reproduce a failure.

- **P-REMOTE-WIRE** All eight edit calls and replies, including every edit operation, nested
  views and signed source frames, preserve typed values, routing and control requirements.
  Relay changes the correlation ID and preserves the payload. Truncated streams and wrong IDs fail.
- **P-REMOTE-LIMITS** Bound names in UTF-8 bytes, project counts, poster sizes, dimensions,
  pixel count and encoded bytes. Reject unknown operation tags and inconsistent raw lengths.
  Exercise the largest legal RGBA frame with metadata alone.
- **P-REMOTE-ROOT** Duplicate nested layouts in two roots, exact byte budgets, regular files,
  and on Unix replacing a directory with a link. The competing-writers regression checks
  one commit, one conflict, idempotent replay and withdrawal at the final lease.
- **M-REMOTE-SLOTS** Compare every acceptance and preemption with four independent high-water
  marks (two connections × two slots), including zero, duplicates, invalid slots and `u64::MAX`.
- **M-REMOTE-LRU** Compare hits and final contents with an ordered list, recomputing retained
  bytes after every step. Vary one cache-key field at a time, replace entries, refresh hits,
  skip oversized writes and evict multiple frames.
- **M-REMOTE-EDIT** Eight generated histories plus a pinned trace drive `Registry::handle` via
  BKU1 with two temporary 32×16 projects sharing shot and take names. After each step compare
  both snapshots and both on-disk heads with independent revision, pick and retake models.
  Check replayed receipts, revision conflicts, viewer and read-only denials, conditional
  snapshots, prefetch and duplicate generations. Compare decoded source pictures pixel by
  pixel (exact RGB, RGBA and PNG; JPEG within three codes).

### P-EDIT-GPU linear mastering (`tests/pbt_edit_gpu.rs`)

- **P-EDIT-GPU-1** Every sRGB code round trips. Dissolves and dips preserve endpoints; invalid budgets and rasters fail.
- **P-EDIT-GPU-2** Neutral AgX ramps are monotone. Normalized bloom preserves constant radiance and a high threshold is a no-op.
- **P-EDIT-GPU-3** Two native readbacks in reverse order match CPU to one code across grades and odd sizes; repeating each frame is exact. Skips without hardware.


### P-EDIT portable editing, frame reuse and delivery (`tests/pbt_edit.rs`)

From the repository root, set `BAKU_EDIT_LIB_DIR` to the private codec bundle
(see [build instructions](../DESIGN-AND-BENCH.md)).
Run `cargo test --manifest-path tear/Cargo.toml --locked`. Append `--test pbt_edit --test mbt_edit`
for just these edit suites. They use temporary projects, CPU Cycles and real codecs. Edit trials
disable Tear's `TooSlow` check: only case counts bound the search, never wall time. Use
`PBT_SEED`, `PBT_MAX_RUNS` and the printed `PBT_REPLAY` token as for the other properties.

- **P-EDIT-1** Valid tagged scene takes, including signed frame keys, round-trip through edits,
  replay and relocation without the import originals. A bad path fails the entire batch.
- **P-EDIT-2** Concurrent revision-checked writers have one winner; rolling back only the
  document cannot rewind a sequence of committed revisions or make a slot writable again.
- **P-EDIT-3** Display PNGs carry an explicit `sRGB` chunk. Truncating a PNG, damaging a CRC,
  or corrupting or shortening the zlib trailer under a valid CRC is rejected. Splitting IDAT
  at any byte preserves pixel identity.
- **P-EDIT-4** A mapped dependency changes just its own source frame. A build change invalidates
  every frame. Verify the numbered rasters as well as the actual fill counts.
- **P-EDIT-5** Check the real build stamp and compare warm and fresh Cycles pixels after changing
  a binary transform map and moving an imported PLY. With both a driver and a driver-free View
  Layer attribute material, check that a one-frame repair and stepped selection preserve pixels
  while editing the authored end or step invalidates them. The Rust RNA fixture runs in a CPU
  process with its own frame store.
- **P-EDIT-6** Forward travel time of a moving dialogue event predicts both the audible envelope
  and pre-fader ducking across mixer block boundaries.
- **P-EDIT-7** True peak at the last sample equals the same crest inside a longer clip; padding
  never extends the measured presentation.
- **P-EDIT-8** A short pulse shifted inside a fixed-length buffer has the predicted signed lag.
- **P-EDIT-9** Single-item viewport pages include exactly the clips intersecting the dissolve
  handles, on both sides of the cut.
- **P-EDIT-10** At random rational frame rates, round the absolute endpoint once. Independently
  inspect the MP4 edit list, priming and packet counts, locate an impulse in decoded AAC and
  decode every bar-coded SDR or HDR10 picture, down to movies shorter than one AAC packet.
- **P-EDIT-11** Substituting an equal-size asset's index cannot change the requested waveform.
- **P-EDIT-12** Project native pictures onto two placements and mixed-direction ramps, using
  an independent sampler in zero-based picture ordinals. Check the inverse frame list, clip
  filter, ordering, signed sample offsets and rational 48 kHz boundaries.
- **P-EDIT-13** Execute the three-stem CLI help recipe on seeded waveforms; check duck depth,
  12 ms fade, silence, decoded LUFS, true peak, sync and packet reuse after a picture retake.
- **P-EDIT-INGEST** Mono/stereo sources at 8–192 kHz round once onto the 48 kHz clock. Renames
  reuse SHA-pinned PCM, damaged cache entries repair byte-for-byte, and changed bytes miss.

### P-FBX native FBX binary writer (`ufbx-write` ↔ `ufbx`)
- **P-FBX-1** Random valid polygon meshes (tris/quads/n-gons, normals, UVs, vertex colors, per-face materials, Blender Phong PBR roughness/metalness) round-trip through `ufbx-write` → `ufbx` preserving topology, coordinates, attributes and material values.
- **P-FBX-2** Random node hierarchies with perspective/orthographic cameras and point/directional/spot/area lights round-trip preserving parents, world transforms, camera parameters and light settings.
- **P-FBX-3** Random skinned and blend-shaped meshes with linear animation keyframes evaluate at mid-animation to the analytical skinned + morphed vertex positions.
- **P-FBX-4** `make_euler_continuous_deg` preserves exact rotation quaternion equivalence and round-trips through `quat_to_euler_deg`/`euler_deg_to_quat`.

## M: model-based tests of the real system

### M-EDIT in-process project model (`tests/mbt_edit.rs`)

Seed `0xBAED17`, two fixed traces and six generated programs of 10–24 actions by default.
Each program ends with a build. A plain model keeps two stacks, saved states, a media bin
and independent clip, take and sound parameters for each cut.

- **M-EDIT-1** After each action, including rejected actions, retries and reopen, compare the
  revision, undo/redo targets, snapshot bindings and ordered deltas. Compare every previous
  journal record byte for byte. Edits after undo or snapshot restore invalidate redo.
- **M-EDIT-2** Adding media, copying/selecting cuts, swapping takes, cutting, trimming, retiming
  and replacing/mixing a stem agree with the model for **both** cuts, including source IDs,
  gain, bin contents and waveform references.
- **M-EDIT-3** Every build decodes to the exact model frame IDs in order, including holds,
  ramps and reverse playback. Inspect AAC sample count and read the master PCM at three positions.
- **M-EDIT-4** The same IDs identify source-picture triggers. Check signed reel origins (3086
  and −7), every event placement and its exact sample on both cuts after each slip, ripple,
  retime, take swap, history change and reload.

### M-FARM: deterministic broker traces (`tests/mbt_farm.rs`)

Three workers pull from two independently granted sessions. A small reference table records
membership, open attempts and expected pixels. The real broker selects the lane and ordinal,
checks each fetch and commits canonical PNGs through its journal. Only delivery order, time
and the pixel source are controlled: one logical tick per action, no sleep or timeout oracle.
The test-only hooks are enabled in this isolated workspace. Real QUIC runs separately in
`crates/ba-farm/tests/loopback.rs`, and `tools/farm-smoke.sh target/release --stress` exercises the CLI.

- **M-FARM-1** Host, join, revoke and reconnect cannot disclose a scene or lease to a peer
  without the current session grant, connection and credit. A stale fetch fails after revoke.
- **M-FARM-2** A completion must match one outstanding ordinal and the submitted content.
  Check the closed PNG's decoded pixels, receipt SHA-256 and monotone progress. Corrupt frames
  and delayed duplicate returns cannot create a second receipt.
- **M-FARM-3** Disconnects, crashes, foreground yields, revocation and cancellation leave no
  orphaned leases. A disconnect fences immediately. A silent crash expires after a logical
  lease period while the other lanes renew; no late heartbeat or new epoch can revive it.
- **M-FARM-4** After faults stop, surviving lanes including home finish in a bounded number
  of transitions. A surviving worker can retry a lost frame, and repeated foreground yields
  leave the last attempt for home. Exhausting a mixed-profile calibration stops new offers
  to that peer for this run, even after reconnect. A pipe rendezvous kills a real test renderer
  mid-lease (SIGKILL on Unix, TerminateProcess on Windows) and checks that only unfinished
  work is retried.
- **M-FARM-5** (`tests/mbt_farm_seams.rs`) Interleave publication, writer death,
  recovery and retry with a pending join across restart, revoke/rejoin, GPU yield and
  re-lease, and a generation switch before or after the job finishes. Every 20-step
  history checks the pairing model, worker backend and credit, live attempt, drain
  readiness and recovered bytes. Reap abandoned job scratch and require no remaining
  receipt directories. Unix uses real install links; Windows injects the upgrade
  signal at the broker boundary.
- **M-FARM-6** Restart a document and broker, then grant credit to a warming
  worker mid-sequence. Watch access expires with the document. Removing a grant
  fences outstanding transfers; selective unhost preserves unrelated grants.
- **M-FARM-7** Permute runtime-only, state-only and combined overrides across
  processes. Each acquires a real GPU admission lock under the selected root.
- **M-FARM-8** Render a regrouped keyed mesh over generated frame ranges and
  chunk boundaries. Adding an explicit missing external source to the same
  object must identify the proxy, frame and sample before PNG verification.

- **M-FARM-9** (`tests/mbt_farm_bsg1.rs`) Four evaluated transform revisions
  round-trip through FsStore. The exact set of misses matches an independent
  content inventory, warm frames require less than 16 KiB, and pins return to zero.
- **M-FARM-10** Reject either digest mismatch, corrupt arena bytes and malformed
  native framing. Legacy v1 never implies native capabilities.
- **M-FARM-11** Run the `ba-farm` example `bsg_fleet` with both devices and
  `BSG_FLEET_DIR` pointing to the four numbered dev-77 PNGs and committed
  `N.OPTIX.png`, `N.METAL.png` results. Run `fleet_matches_dev77` with
  `--ignored --nocapture` to require changing frames and RGB PSNR ≥60 dB per device.

- **M-FARM-12** On Unix kill a child after receiving a native request twice
  over a real paired connection. Require a failed lease, reaped child, no
  active run, pins or staged scenes, a fresh readiness probe, and no Linux
  spool descriptors. Aborting an in-flight future must reap the renderer
  before reuse and remove the private read-only inputs on the spool volume.

Run the farm targets with `cargo test --manifest-path tear/Cargo.toml --locked --test "pbt_farm*" --test "mbt_farm*"`.
The farm properties have fixed default seeds; `PBT_SEED` and Tear's printed replay token
override them. Trials doing durable writes use bounded case/operation counts instead of the
pure-code speed check, so storage latency does not determine correctness.

### M-CLOUD: cloud farm lifecycle (`src/cloud_farm.rs`)

Run `tear/run.sh --test cloud_farm --runs 20 --weight Finish=0` with the pinned Tear
0.4.0 CLI. Each trial uses a private supervisor root, the production reservation store
and an in-process `ba_farm::broker::Home`. The driver controls message delivery, elapsed
time and the pixel source. Provider acknowledgements and terminal confirmations are
test inputs; this model makes no provider requests and does not run Cycles or QUIC.

- **M-CLOUD-1** Reopen the store after every action. Compare exact launch tags,
  outstanding reservations, per-batch, hourly and cumulative limits, regressed clocks
  and settled micro-USD against a two-slot account. Pending creates and unconfirmed
  deletes still count. An ambiguous create costs at least the entire reservation.
  `--plant-bug` drops a reservation write and must fail at `M-CLOUD-1@liabilities`.
- **M-CLOUD-2** Reject pairing replay by either identity, a foreign resume, warming
  workers, another session or document, expired and reused operations. Membership
  alone never enables an ordinary render. Only the selected worker may fetch a
  cloud sequence, even with another matching idle worker.
- **M-CLOUD-3** Leave a real remote frame leased across steps. Return it, disconnect
  and resume, or revoke mid-render. Fence stale transfers and duplicate completions.
  Home must finish the remaining frames in bounded transitions; verify the decoded
  pixels, unique ordinals, progress and remote contribution through the run journal.
- **M-CLOUD-4** Advance across redemption, idle and hard deadlines, rotate the
  supervisor document, reopen the broker with the same identity, or request teardown.
  Reuse can extend warmth only up to the hard deadline. Finish settles all simulated
  terminal confirmations and checks for surviving grants, reservations and journals.

### Daemon models (`tear/run.sh`)

Each daemon model opens fresh daemons per trial in the trial's own runtime directory and, after
**every** step, checks:

- **M-ALL-1** The daemon still answers `session.ping`: no command, valid or not, kills it.
- **M-ALL-2** Every error is structured: a known `ErrorCode`, a non-empty message and fix hint;
  invalid params give `VALIDATION_ERROR` naming the path; nothing is `INTERNAL_ERROR`.
- **M-ALL-3** At trial end nothing leaks: no session's life lock is held (no daemon runs) and
  no life lock file, socket, record, supervisor lock or scratch file of the trial survives close.

| Test id | GPU | Properties |
|---|---|---|
| `snapshots` | no | **M-SNAP-1** restoring any snapshot gives exactly the saved state (model, bpy probe, and `snapshot.diff` against it empty). **M-SNAP-2** `snapshot.diff` live-vs-snapshot equals the model's diff. **M-SNAP-3** undo (`steps`) walks parents exactly as the model's history. **M-SNAP-4** (not covered: the snapshot branch commands and `snapshot.list` were removed with the command cut). **M-SNAP-5** session.save → session.open round-trips the state as Blender's save does: data-blocks nothing uses are not written. |
| `authoring` | no | **M-AUTH-1** after every op, `scene.inspect` agrees with the model (objects, types, transforms, parents, collections, visibility, materials, modifiers, constraints, custom props, drivers, keyframes). **M-AUTH-2** an independent `bpy.data` probe through `script.run` agrees with the model. **M-AUTH-3** a program the model knows Blender refuses fails with the documented code and leaves the scene unchanged (rolled back). Ops, as `script.run` programs (bpy): object create/transform/look-at/apply-transform/rename/parent/hide/custom props/collection/delete/duplicate/join, mesh from_pydata, materials and slots, material node trees, modifier add/set/remove/apply, constraint add/set/remove, rig controls/drivers, keyframes/F-modifiers; session reset/save/open. |
| `render` | no (Cycles CPU, tiny) | **M-REN-1** a warm render after any op sequence equals a cold render of the same saved state in a fresh daemon (the stale-render class). **M-REN-2** `render.frame` with a preview preset leaves render settings unchanged. **M-REN-3** contact-sheet tiles equal the frames rendered alone and the layout matches. **M-REN-4** stats are in range and `is_blank` holds exactly for empty frames. GPU-free that means Cycles CPU only: M-REN-1, M-REN-2 through render.frame's per-call overrides, M-REN-4 and M-REN-5 (stock Cycles CPU); the preview presets and contact sheets have no Cycles mode and a GPU-free daemon refuses Workbench/EEVEE, so M-REN-2 (preview, contact sheet) and M-REN-3 run in `render_gpu`. **M-REN-6** a GPU-free daemon refuses every GPU-only request (Workbench/EEVEE previews, frames and contact sheets, `session.ping {"init_gpu": true}`, render.frame `device: "GPU"`) with `INVALID_STATE` and the opt-in hint, leaves the scene and its render settings unchanged, and never has a GPU device open. |
| `render_gpu` | yes | M-REN-1..4 with workbench / eevee_fast / eevee_full, render.frame and render.sequence; EEVEE renders from different processes (M-REN-1, M-REN-5) are compared within `PixelTolerance::CROSS_PROCESS` (stock EEVEE isn't reproducible across processes), everything else exactly. **M-REN-5** our render equals stock Blender's (`~/opt/blender/blender -b`, the same 5.3.0) render of the same saved .blend with the same engine, samples and resolution, within a small stated tolerance, over generated scenes that vary material features: backface culling (inverted-hull outlines), blend/alpha modes, transparency, displacement, SSS, emission, and generated node trees. |
| `render_eviction` | yes (Linux/macOS) | **M-REN-7** Ten cycles in one author: reopen, key an edit, render twice, animate, recheck restored pixels and reset. CPU every third cycle. Exact RGBA and expected silhouette; reset drops the worker. Compare the last two three-cycle combined high-water marks (Linux Private_Dirty / macOS phys_footprint), allowing 64 MiB allocator noise. |
| `jobs` | no | **M-JOB-1** observed job states only move along valid transitions and end terminal; jobs start in submission order (FIFO); every new id is `job-<incarnation>-<sequence>` (one incarnation per daemon, increasing sequence, never a reused bare sequence); `@drain`: a synchronous scene command runs after every job queued before it (a sync read sees a queued job's write); `@control`: control-plane commands (`session.ping`, `job.*`, `config.get`, `session.shutdown`) answer while a job runs, never behind it. **M-JOB-2** cancelling queued/running jobs ends them `cancelled` and later jobs still run. **M-JOB-3** progress is monotone and complete for done jobs. **M-JOB-4** concurrent clients (concurrent steps) never corrupt state: the scene equals some serial order of their ops and every reply matches its request id. |
| `lifecycle` | no | **M-LIFE-1** after SIGKILL, the supervisor's restart restores the last snapshot. **M-LIFE-2** idle shutdown fires once no work is left (an idle connection and `ba daemon status` polling do not hold it, a job or an in-flight request does) and removes the socket. **M-LIFE-3** `session.shutdown` / `ba daemon stop --session` remove the session's snapshots, socket and record. **M-LIFE-4** auto-start after a stop gives a fresh working session. **M-LIFE-5** after every step a daemon of the session runs exactly when the model says it is up, and running means its life lock is held. **M-LIFE-6** nothing is replaced or deleted under a held lock (the known daemon still holds it, its last snapshot is there); a daemon whose lock file was removed exits deleting nothing and the next command recovers; after its runtime folder (snapshots included) was removed, the next command starts fresh. **M-LIFE-7** a socket file removed under a live daemon is bound again by that daemon. Plants: `life5-forget-live`, `life6-clean-held`. |
| `lint` | no | **M-LINT-1** Predict CLI contacts, baseline changes, allowlist suppression and escalation before top zero. **M-LINT-2** Share a live/saved model with `tests/mbt_lint.rs` (100 × 15 generated actions plus explicit histories): add or key a pin, change penetration, toggle a hidden mirror, move a bead between room and solid, edit and reorder UVs, occlude, allow, save, compare, render. Inject `lint-stale-baseline` (skip save) or `lint-ignore-allowlist` (drop policy) with `--bug-name`. |
| `frontdoors` | no | **M-FD-1** the same command through the socket, the `ba` CLI and `ba mcp` gives the same result (modulo timing) or the same error code. **M-FD-2** CLI exit status and MCP `isError` agree with the error code. **M-FD-3** CLI and MCP leave the session in the same state the socket path would. |
| `pooled` | no | **M-POOL-1** a modern pooled stdio server replays a keyed reset after a lost reply or a new MCP process without rerunning the reset or starting a second worker for it; a keyed reset still in flight on one process when a second process replays its key answers that reset's session and leaves the worker PIDs alone; a named reset reuses its one worker; an anonymous unkeyed reset is a new pending document (no worker); the same key with different arguments is `INVALID_STATE` and changes nothing; every reply wait has a deadline, so a silent server fails its step instead of stalling the trial; Finish leaves no session, life lock, socket or record. |
| `export` | no | **M-EXP-1** `asset.export` to FBX validates its result schema, writes binary FBX 7400 and preserves selection and frame/subframe. **M-EXP-2** Re-importing exported FBX via `wm.fbx_import` preserves object types, mesh verts/polys/UVs/colors/materials/shape keys, camera/light settings, armature bones and animation presence/absence. **M-EXP-3** Invalid export parameters fail with structured `VALIDATION_ERROR`/`NOT_FOUND` and a non-empty fix hint. |
| `freestyle` | no (Cycles CPU, tiny) | **M-FRS-1** randomized Freestyle line sets and color/alpha/thickness/geometry modifier stacks never crash and two consecutive renders are bit-identical. **M-FRS-2** warm render equals cold render of the saved `.blend`. **M-FRS-3** rendered output matches stock Blender 5.3.0 bit-for-bit on Cycles CPU. |
| `script` | no | **M-SCR-1** RNA handle validity across creation, removal and address reuse (`session_uid`). **M-SCR-2** `fs.*`/`import`/Python-operator confinement. **M-SCR-3** `atomic: true` rollback restores exact pre-run scene and `filepath`/`dirty` across `ba.*` (asset.load), RNA, ID properties, `bpy.ops.*` and `session.open`. **M-SCR-4** retired: `ba.step` was removed (3253140). **M-SCR-5** Collection member vs item name precedence, non-integer keys, read-only prototype members and `D`/`C` shadowing. **M-SCR-6** Compact results match `detail: true` on every kept field, drop only unset/default fields unless `more` says so, and `more` follow-ups return the exact detail call (scene.inspect). |

## Not covered (and why)

Filled in as the suite lands; see the list at the end of this file.

- Each `render.sequence` frame is compared with a cold `render.frame` in B (M-REN-1). EEVEE runs through `render.frame` (scene settings, i.e. eevee_full fidelity) and `render.frame` preview presets / contact sheets (all three preview modes).

### Hair guide geometry — `tests/pbt_hair_gpu.rs`

- **P-HAIR-GPU-1**: moving head poses round-trip world and bind coordinates.
- **P-HAIR-GPU-2**: a translating sphere and moving edge can cross strictly
  between two clear samples. Detect either traversal and certify a separated pass.
- **P-HAIR-GPU-3**: rest-frame increments of coiled guides are unit
  quaternions; a collapsed edge is invalid.
- **P-HAIR-GPU-4**: an incomplete or truncated PC2 stream fails; a complete
  carrier has the declared point count, byte length and little-endian fields.

The GPU-free properties do not instantiate a device. The ignored
`ba-hair-gpu/tests/gpu_hair.rs` test exercises real hardware, including hard
length projection, swept segment checks and repeatable output on one device.
- **P-HAIR-GPU-5 / 6:** gravitational equilibrium of a free swivel and the
  loaded elastic throat versus a hard horizontal boundary.
- **P-HAIR-GPU-7 / 8:** distal shear, scaled bending compliance and anchor
  moment; torque balance, unwrapped roll and sign-continuous material frames.
- **P-HAIR-GPU-9 / 10:** arc-resolution and clock invariants; co-moving frames
  and guide permutation.
- **P-HAIR-GPU-11 / 12:** quadratic crossflow, axial resistance, area
  saturation, implicit slip and conservative inter-guide exchange.
- **P-HAIR-GPU-13 / 14:** moving-surface Coulomb friction and interior swept
  contact with spheres, capsules and moving triangles.
- **P-HAIR-GPU-15 / 16:** explicit angular samples versus endpoint lerp;
  coupled compliance, elastic extension and nonconvergence rejection.
- **P-HAIR-GPU-17 / 18:** rotation-equivariant material-edge followers and
  cache fingerprint, payload, ordering and actor mismatch rejection.
- **P-HAIR-GPU-19 / 20:** connected optical width, insertion, aperture and
  posed triangle clearance. These are fixture properties. Run the hardware
  tests and `follow` on real posed curves separately; neither a synthetic
  image scan nor one passing guide certifies a groom.

### Blood Motion interchange
- **P-BM-1**: Blender border edges reproject to the same gate after top-left EXR placement.
- **P-BM-2**: fractional cuts, source events and signed placements survive aligned PCM24 export and the verified adapter’s nearest-even clock.
- **M-BM** (`script`): import off-axis cameras amid live scene changes; project a known world point through Blender's evaluated gate.
- **M-EDIT-5**: after retimes, repeats, swaps and history changes, every exported event and the printed stem match the independent cut and gain model.
- **P-EXT-7**: named lookup, selector resolution, inventory and search agree for every default/ID exclusion combination.
- **P-EXT-8**: generated suffixes and action names stay within the declared asset and panel vocabularies; unknown control fields fail closed.
- **M-EXT-3**: project installs/removals shadow and reveal the embedded package across policy changes; stale default selectors never bypass a project pin.

- `P-SCENE-WATCH` (`tests/pbt_scene_watch.rs`): reconstruct visible scene state through adds, transforms, deformations, removals and visibility changes; each distinct mesh appears on the wire once per subscription.
- `P-PLAYBACK-PACK` (`tests/pbt_scene_watch.rs`): random chunk boundaries, transform and visibility reconstruction, padding and malformed section offsets.
- `P-WATCH-PLAYBACK` (`tests/pbt_scene_watch.rs`): late and slow cursors see complete geometry and current layout across reused buffers and coalesced seeks.

### Indexed meshes and evaluated comparisons (`tests/pbt_mesh_buffers.rs`)

- **P-MESH-BUFFERS-1**: randomized triangle soups, Uint16 and Uint32 indexing,
  axis changes, normals, UV expansion, byte colors and typed attributes agree
  with Blender bulk readback. Invalid buffers leave the ID counts unchanged
  with the outer script transaction disabled.
- **P-MESH-COMPARE-1**: identity, symmetry, plane-normal translations, exact
  orthographic pixel shifts and timeline restoration.
- **P-MESH-COMPARE-2**: isolated displacement and threshold / transverse
  crossing transitions for POINT and FACE regions, including pre-existing events.

### Receipt phases (`tests/pbt_phases.rs`)

- **P-PHASES-1**: after every step of a random command timeline (work, slot and
  kernel waits, execution starts and stops; an end, failure or cancellation at
  any step) `queue_wait_ms`, `eval_ms` and `exec_ms` equal an independent
  timeline model, and with the kernel wait they are the session queue plus the
  call: every microsecond once.
- **P-PHASES-2**: receipts stay finite, never negative and inside the call
  whatever a render worker reported (missing, negative, non-finite, oversized);
  a consistent worker keeps its execution and gains the author's queue and
  staging. Results that are not objects are untouched.
- **P-PHASES-3**: a real engine behind a random session queue and a GPU slot
  another holder keeps: `spatial.clearance` (pair and batch), frames (also
  nested in a script), compact sequences and sheets
  report at least the queue, the slot wait on top of it and never an admission
  before the slot is free; `elapsed_ms` is its four parts; a render cancelled
  while it queues leaves nothing behind; a call nested in `script.run` queued
  for nothing.

## BSG1 evaluated snapshots (`tests/pbt_scene_graph.rs`)

Run `cargo test --locked -p ba-scene-graph --test pbt_scene_graph` from the
repository root. The isolated Tear target forwards to this same source so the
standalone run needs neither Blender nor a GPU. Seeds are deterministic;
the scheduling of the actor threads is deliberately left to the OS.

| ID | Invariant and oracle |
|---|---|
| P-SG-1 | 1,000 shuffled builds (including negative zero) agree on the entire BSG1 descriptor and root. |
| P-SG-2 | 1,000 edits: compare the actual CAS set difference to the receipt. A transform or position stream replacement changes at most four hashes. The 10k test checks physical sharing by pointer identity. |
| P-SG-3 | 1,000 wire mutations, truncations and overlapping locators plus malformed, rehashed records, topology, floats, IDs, schema, cyclic parents, UTF-8 and count boundaries must fail before a view exists. A 65-entity acyclic parent chain must round-trip. |
| P-SG-4 | 100 histories × 10 two-actor races: check both assignments or exactly one winner, exact conflict IDs and no partial stale multi-delete. |
| P-SG-5 | 400 commits, three independent lagging cursors and 1,200 historical samples; check sequence, parent, root, immutable pins and actual backing drop after retirement. |
| P-SG-6 | Exec a second process with only a read capability and ticket. Require distinct virtual addresses, byte parity of every slab and 1,000 generated instances, normal release and forced termination while pinned. |

Run the measurement tests separately, with `cargo test --release -p
ba-scene-graph --test bench -- --include-ignored --nocapture --test-threads=1`.
Bytes written count new logical CAS payload, excluding allocator and persistent
index overhead. Timings and RSS are observations, not fixed CI thresholds.

### Blender import and live parity (`pbt_parity_core`)

Run `cargo test --release --locked -p ba-core --test pbt_parity_core`.
The Tear entry point forwards to this same native-only target. Each row
uses 1,024 reproducible cases. The geometry and material generators batch
independent inputs into one document to keep the test inexpensive.

| Property | Oracle |
|---|---|
| P-PC-1 | Project concave, collinear, coincident and collapsed rings with either winding on three planes. Require Blender's n−2 loop triangles, signed area, exact directed boundary cancellation and unique corner UVs. |
| P-PC-2 | Import randomized authored Noise → Bump → Principled graphs twice, check identical roots, socket values, connectivity and canonical graph decode. |
| P-PC-3 | Vary lens, RGB, energy and exposure in SDNA. Check the perspective half-angle tangent and power against a double-precision reference. |
| P-PC-4 | Link mirrored users to one two-material mesh. Require one geometry resource, exact signed scales, per-face slots and material IDs. |
| P-PC-5 | Issue disjoint lens and energy writes from one base. Require two successful submissions with no retries, both BKU1 deltas in order, correct roots and an immutable old pin. |

Run `cargo test --release --locked -p ba-core --test pbt_parity_eval_render`.
These rows vary a stock Blender 5.3 fixture over 1,024 cases each. Regenerate
it with `blender -b --factory-startup -P crates/ba-core/tests/fixtures/eval/generate.py`.

| Property | Oracle |
|---|---|
| P-PC-6 | Vary an Array's count and signed offset before a render-only Mirror. Check winding, every vertex, unchanged shared cage and identical repeated import roots. |
| P-PC-7 | Sample a single-bone linear action with a location limit and relative shape key across subframes. Check the clamped translation on all skinned vertices and finite unit normals. |
| P-PC-8 | Bind shared Noise outputs to two chained Bump nodes. Verify deterministic link encoding, scalar/color socket selection and rejection of a normal back-edge. |
| P-PC-9 | Round-trip focus, f-stop, aspect, rotation and blade count. Check the thin-lens radius and reject invalid values and blade counts. |

Run `cargo test --release --locked -p ba-core --test pbt_parity_track4`.
Each property runs 1,024 cases without a Blender runtime. P-PC-10 and
P-PC-11 vary the stock 5.3 fixture `track4.blend` and its library
`eval.blend`. Regenerate the former with
`blender -b --factory-startup -P crates/ba-core/tests/fixtures/eval/track4.py`.
P-PC-12 builds and rebuilds BSG1 scenes; P-PC-13 generates SDNA in Rust.

| Property | Oracle |
|---|---|
| P-PC-10 | Vary Array count after a Boolean difference and Bevel width on the angle-limited cylinder caps. Require watertight manifold edges, exact triangle/vertex counts, signed volume and bounds, cap bevel position and deterministic roots. |
| P-PC-11 | Vary the saved subframe and a linked library mesh's relative shape weight across the pose constraint clamp. Require exact bone-parented Tip transform, skinned positions and finite unit normals. |
| P-PC-12 | Export evaluated BSG1 scenes with mirrored and non-mirrored world transforms, UV seams and two materials to native GLB. Require GLB chunk/accessor bounds and counts, world-space POSITION min/max, mirrored index order, UV flip, unit normals, material partition and byte determinism. |
| P-PC-13 | Vary Principled, emission, bump, noise, world background and light parameters. Require exact finite lowering, deterministic canonical graph encoding, rejection of non-finite inputs and material cycles. |

Run `cargo test --release --locked -p ba-core --lib pbt_parity_track5a`.
Each property runs 1,024 seeded cases. P-PC-14 uses the Blender 5.3
`crates/ba-blend/tests/instances.blend` fixture: a two-point poly spline
and a collection Empty with an offset and an off-scene tetrahedron.

| Property | Oracle |
|---|---|
| P-PC-14 | Vary bevel depth, extrusion, translation and signed nonuniform instance scales. Check world bounds, radial winding and determinant-scaled signed volume. |
| P-PC-15 | Vary cutter scale and reflection, bevel width, shell thickness, offset and flip. Check directed edge pairing, cavity and mirrored shell volumes, UV domains, bevel profile and budget rejection. |
| P-PC-16 | Vary subframe, shape weight, constraint limit, B-Bone segments and ease. Check the straight spline’s arc-length error bound, bone-parented transform and skinned positions; compare two-link IK against a pole-plane law-of-cosines oracle. |
| P-PC-17 | Rebuild a BSG1 tetrahedron with a UV seam, shear, signed scale and translation. Decode GLB accessors independently, check exact counts and bounds, and consume each transformed oriented triangle once. |

The in-process generator is separate from the cross-process iroh gate:
`cargo test --release --locked --manifest-path crates/ba-core/remote/Cargo.toml --test mbt_tandem_iroh_bku1`.
Run `cargo test --release --locked -p ba-core --lib` for the complementary
normal fan, color-ramp, world-limit, generated-coordinate and tiny-instance
projection checks. The corpus render gate compares each image against
stock independently; successful import alone is not a render pass.

### Native modeling — `pbt_shape_dsl`

Run `cargo test --locked -p ba-native-script --test pbt_shape_dsl` (1,024 seeded trials per property).
Set `BA_CYCLES_WORKER` to the worker executable to require pixel checks in P-SH-4.

| ID | Property |
|---|---|
| P-SH-1 | Closed primitives, lathe, holed extrusion, variable-radius spline tube, arc, sweep, loft and smooth SDF have finite bounds, oriented closed topology and positive volume. |
| P-SH-2 | Chain union, subtraction, intersection, rim fillet, chamfer, shell and subdivision. Check closed, nondegenerate results, including open-top shells and thickened sheets. |
| P-SH-3 | Ground, stack and align reflected, rotated parts against scalar and shape anchors within 1e-5 on each axis. |
| P-SH-4 | Commit all 24 presets with randomized overrides, project to BSG1, reload saved swatches into a SceneStore and check each rendered tile for finite, nonblank output with the worker. |
| P-SH-5 | Bad radii, masks, profiles, axes and presets throw single-line diagnostics naming a correction. |

### Native session broker (`mbt_core_mvcc_live`)

Run `cargo test --locked --release -p ba-core -- --nocapture` at the workspace
root. The isolated Tear target forwards to the native-only
test graph. The fixture supplies two immutable meshes; replace means rebind
one instance. The UI playhead is presentation state on this static scene.

| Property | Oracle |
|---|---|
| P-CORE-1 | Two authenticated writers, 200 agent edits and 100 deliberately stale camera/light edits. Verify every receipt, final transforms, exact stale conflict IDs and atomic rejection of a mixed write. |
| P-CORE-2 | Watch from revision zero. Decode every BKU1 frame, check sequence, parent, root, changed IDs and projected BLAKE3, then remove an entity. Release gate: nearest-rank p95 from before sending each edit through decoding the complete delta, below 2 ms over the 300 edits. |
| P-CORE-3 | A second process checks every BSG1 slab at revision 50, holds the read-only mapping through revision 300 for at least 150 ms, and checks again. Both normal exit and forced kill must return lease and region counts to zero. |
| P-CORE-4 | Cross-session and read-only capability rejection, legacy snapshot/watch/frame/playback decode, exact ba-spec registry coverage, compiler retry and stale-result checks, and an all-target dependency-tree ban on Blender linkage. |
| P-CORE-5 | Race 500 pairs of conflicting two-entity writes while holding two revision-zero mappings. Verify exactly one winner per revision, no losing side effect, and both full pinned payloads. Re-exec the standalone broker and retain a validated mapping across publisher exit. |

Set `BA_CORE_CYCLES_WORKER` to the packaged standalone worker executable to
also render a 128×128 CPU still from the live pin in P-CORE-3. Require the
worker's reported revision and root to match the lease and verify PNG output.
Unix passes the arena as an inherited read-only fd. The current Windows
worker takes a staged file; the broker-to-consumer mapping remains read-only.

### Native `.blend` loop (`mbt_native_e2e`)

`cargo test --release --locked -p ba-core --test mbt_native_e2e` runs in
the native dependency graph. The isolated Tear target forwards to this
command. No `.blend` is opened by an authoring runtime during the native run.

| Property | Oracle |
|---|---|
| P-NATIVE-1 | Pin the import. Mutate a transform, vertex and Principled color in one revision. The old uncompressed file must be byte-identical; both sidecar and fresh exports must return the edited values. |
| P-NATIVE-2 | Race an entity writer against whole-scene evaluation. Exactly one wins, slow and fast cursors observe consecutive roots, and deletion tombstones survive resource replacements. |
| P-NATIVE-3 | Subdivide and displace a UV triangle, distribute 30 points, instance cubes and realize 240 vertices / 360 triangles. Check per-revision BKU1 mesh payloads, shared prototype bindings, LBS/DQS, and immutable pins. |
| P-NATIVE-4 | Hardware gate: use a real 5.3 file, require a GPU adapter, a material/pose publication through BKU1 decode below 1 ms, increasing progressive samples and convergence at 4 spp. Compare the final AgX RGB display to a dev-76 render of the same saved geometry at ≥60 dB PSNR. On Unix also kill the actual worker and require a replacement to render a new revision. |

Run the full gate from the repository root on macOS or Linux:

```sh
export BA_CORE_CYCLES_WORKER=/absolute/path/to/package/ba-cycles-worker
cargo test --release --locked -p ba-core --test mbt_native_e2e --no-run
# Set TEST_EXE to the executable path printed by the preceding command.
python3 crates/ba-core/bench/prove.py "$TEST_EXE"
```

The harness creates a temporary 256×256 scene in an isolated dev-76 session
and shuts it down. It times the prebuilt native executable, including GPU
initialization, the CPU Cycles child, watch and save, then separately times
dev-76 open, evaluate, render and save. Peak RSS is the largest sampled
sum across the client and child processes (including the detached daemon);
shared pages can be counted twice. The harness reports median wall time and
maximum sampled RSS over three cold process pairs. Use the same density (24), seed (7)
and nonintersecting 4 cm cube instances for both workflows. Gate full-image
RGB PSNR and exact alpha against **both** the independently evaluated dev-76
scene and the native output reopened by dev-76. Check exact float32 positions,
triangle indices, object translation and material base color on both exports.
The fixture generator and oracle require `ba 0.0.0-dev-76` on `PATH`.

## Farm fault and publication regressions (`pbt_chaos_v4_fixes.rs`)

Build `ba-chaos`, `ba-cli`, and `ba-daemon` from the same checkout. Put the
build directory on `PATH`; for a custom Cargo target directory set
`BA_CHAOS_BIN` to the absolute controller path. The tests share one fresh
`--local-only --profile quick` run, with an isolated CPU worker and no provider.

| ID | Observable property |
|---|---|
| P-CM-1 | 1,024 seeded expiry/release and delayed-upload schedules. The next attempt precedes fresh work, has a higher sequence, and is the only writer. Every rejected stale replay increments the counter exactly once. |
| P-CM-2 | Capture the first terminal BKU1 update after observing a live run. Immediately enumerate, decode and hash all destination PNGs before waiting for CLI success; after teardown independently verify geometry and bytes. |
| P-CM-3 | Saturate and release the roster budget; distinguish `WATCH_BUSY` from `PEER_DENIED`. Exercise 30 live subscribers, half-roster replacement waves, strict v2 decoding and concurrent CLI calls. The broker FD count returns to baseline. |
| P-CM-4 | Persist generic and specialized Metal binaries, leave a torn staging tree, then attempt an invalid replacement. Only the prior complete generation can be restored. |
| P-CM-5 | Validate topology configuration using the public CLI; require successful local execution, cleanup, and both reports. |

For a hardware or hybrid run use `ba-chaos --config mesh.toml`. The optional
`--only F2,F5` selector limits faults; teardown still runs. F1–F3 require
the corresponding worker faults and a workload long enough for real leases.
F4 needs three fresh provider instances, and F6 verifies subsequent warm reuse.
The custom adapter takes `provider_file` and `origin` as for `ba farm provider
add`, plus a `list_cmd` returning JSON rows with `id` and `name` (the ledger
tag), and `delete_cmd` or `delete_hook` with `{id}` and optionally `{tag}`.
No credentials belong in the configuration: `api_key_env` names a variable
available on Home. A missing topology or an unobserved event is not proof of
a passing fault. Warm-up time measures probe readiness; production recovery
includes calibration, a newly issued lease and a verified frame.

## Progressive Cycles (`tests/mbt_cycles_progressive.rs`)

Set `BA_CYCLES_WORKER` to the packaged binary and run `cargo test --locked
--manifest-path tear/Cargo.toml --test mbt_cycles_progressive -- --nocapture
--test-threads=1` with the dev-75 oracle libraries. `BA_CCL_DEVICE=OPTIX`
selects the NVIDIA backend. `BA_CCL_ONESHOT` can point at a separate
one-shot build of #389. `BA_CCL_RESULTS` retains the parity images.
See `native/ba-cycles-worker/LIVE.md` for the stream layout.

| ID | Invariant and oracle |
|---|---|
| P-LIVE-1 | Revision mismatch fails closed. Sequence, revision, dimensions, samples, denoise state and both payloads agree with notifications. Two alternating slots disappear on clean shutdown. |
| P-LIVE-2 | After 1/4/16/64 spp, both linear and AgX RGB PSNR ≥60 dB and alpha equal against independent one-shot and dev-75 renders. |
| P-LIVE-3 | Replay camera, transform, mesh, shader, removal and insertion against fresh renders; camera and transform have zero OptiX BLAS work or packed vertex uploads. |
| P-LIVE-4 | On Linux, set `BA_CCL_STRESS` to a result directory for 30-revision warm timings and 20 edits at 30 Hz at both sizes. Check cancellation, latest convergence and resource bounds. Latencies are measurements. |

## Native CLI routing (`tests/mbt_cli_native_route.rs`)

This test is also a `ba-cli` test target so its standalone build needs no
Blender SDK. Run `cargo test --locked --release -p ba-cli --test mbt_cli_native_route`.
For the complete gate, set `BAKU_DAEMON_BIN` to the installed dev-76 executable
and add `-- --include-ignored --nocapture`. Only `live_daemon_fallback` enables
a real daemon. When running from the Tear workspace, set `BA_NATIVE_CLI` to
the absolute path of the branch's release `ba`.

| ID | Invariant and oracle |
|---|---|
| P-NATIVE-1 | `BA_NATIVE=1` status starts at revision 0. A successful script publishes exactly one revision and new root. A subsequent CLI process sees the same object. |
| P-NATIVE-2 | Unsupported modifier, computed property, data write, or dynamic import poisons the draft even across JS `catch`. Strict mode reports `FallbackRequired`. Ordinary native mode attempts the daemon. Prior root, revision and sentinel GLB are unchanged. An uncaught JS error also rolls back. |
| P-NATIVE-3 | A legacy `.blend` open routes through core's compiler requirement; default CLI use never creates a native document. A live dev-76 fallback returns the actual `bpy.app.version`. |
| P-NATIVE-4 | Cross-check typed buffers, transform writes, primitive closure, camera/light data and a known 1 mm gap. Replay the cold agent's mug script: one connected closed solid, genus 1, both exports. |
| P-NATIVE-5 | Moon: the Stage 1 DATA JSON (SHA-256 `54b4a101e090a6742329013f8d1ad4be7063ddd91eb6d1937c9c61e2770b480d`), 30 maria, 48 named + 220 random cutters and 88 rim tori. Every output mesh must be watertight. Record `build_ms` before shading/export and peak RSS for the entire invocation. |

For loader and interchange checks, run a fresh release process with an
unavailable daemon and capture its actual mappings during CSG:

```sh
d=$(mktemp -d)
BAKU_DAEMON_BIN="$d/no-daemon" target/release/ba --runtime-dir "$d" \
  --native --native-strict script crates/ba-native-script/examples/moon.js \
  --root "$d" --params '{"blend":"moon.blend","glb":"moon.glb"}' >"$d/result.json" &
pid=$!
# macOS: also check the load commands; Linux: cat /proc/$pid/maps instead.
otool -L target/release/ba >"$d/linked"
vmmap "$pid" >"$d/map"
wait "$pid"
test -s "$d/map" && ! grep -i libbaku "$d/map" "$d/linked"
```

Record RSS with `/usr/bin/time -l` on macOS (bytes) or `/usr/bin/time -v` on
Linux (KiB). In a separate empty dev-76 session run `session.open --path
"$d/moon.blend"`, then `session.reset` and `asset.import --path "$d/moon.glb"`.
After each load compare `D.objects` mesh names and polygon counts with
`result.topology` in `result.json`. Timings and RSS are measurements.

## Default CLI engine — `mbt_default_native_cli`

`cargo test --locked -p ba-cli --test mbt_default_native_cli` runs the
portable lifecycle case. The live gates require packaged binaries, not a
Blender SDK or any Blender dependency in the CLI test executable:

```sh
BA_CYCLES_WORKER=/absolute/path/to/ba-cycles-worker \
BA_DEV77_CLI=/absolute/path/to/dev-77/bin/ba \
BAKU_DAEMON_BIN=/absolute/path/to/dev-77/bin/ba-daemon \
cargo test --locked -p ba-cli --test mbt_default_native_cli -- --include-ignored --nocapture
```

| Property | Observable invariant |
|---|---|
| P-DEFAULT-1 | Plain reset, script, save, open, inspect and shutdown use one named authoring head. An unsupported strict draft and a failed `--no-start` migration leave its revision and root unchanged. Reopening a native save restores the geometry and transforms, with no extra authored camera or light. |
| P-DEFAULT-2 | A real unported `C.view_layer` access transfers both meshes, transforms and active selection once. `status` names `ba-daemon`, reports the reason and entity count, and subsequent scripts remain on that owner until shutdown. |
| P-DEFAULT-3 | A subpixel UV triangle covers zero texel centers. The worker must reject it and an existing output must survive byte-for-byte. |
| P-DEFAULT-4 | The plain CLI builds a cratered CSG Moon with camera, material and light, lints, exports GLB, renders and bakes. A separate installed dev-77 loads the same saved scene. CPU AgX frame (4 samples) and raw RGBA16 Combined lightmap (16 samples) must each reach 60 dB RGB PSNR at 128×128 against that independent nonconstant reference. |
| P-DEFAULT-5 | On macOS/Linux sample the live CLI, warm owner and Cycles worker during rendering, then the CLI and one-shot bake worker. `vmmap`/`/proc` must be readable and show no `libbaku`. Use a host that permits inspection of child processes. |

The standalone studio path admits static scenes. A `.blend` import must
reproduce its decompressed SDNA bytes before it can replace the native
document. Blender-only authoring data, unsupported options or a missing
worker require the compatibility path; `--native-strict` denies it.

The ordinary `zero_flag_lifecycle_and_abort` case also builds the studio Moon
CSG scene with plain `ba script`, then uses top-level `session.save`,
`mesh.inspect`, `export.glb`, `lint` and `status` without any worker, daemon
or oracle binary. The ignored `zero_flag_bake_missing_uv_unwraps_simple_atlas`
gate runs the exact missing-UV command `ba bake --object Moon --path FILE.png
--type COMBINED --resolution 64 --samples 4 --unwrap true`: without `--unwrap
true` it must fail before writing, and with it the result is a 64×64 raw
RGBA16 PNG with positive `texels` and `uv: "generated"`. The process-map
gate samples the plain CLI during that CSG script too, as well as the warm
owner and worker during rendering and the one-shot bake worker: on macOS
`vmmap -w` and on Linux `/proc/<pid>/maps` must be readable and contain no
`libbaku`, with `BAKU_DAEMON_BIN` pointed at a nonexistent path.

`scripted_document_effects_are_checked_before_publication` checks that an
in-script save and reset update the named session, that a computed save
to a tracked shot cannot publish an earlier staged export, and that strict
mode refuses background options without changing the scene. The live
`daemon_generation_owns_checkpoint_and_reason` gate checks the checkpoint
through a ping, stops the daemon, reuses its name, and checks that neither
the old file nor its reason survives into the next generation.

## Standalone ABI, render passes and wake — `pbt_ffi_aovs_wake`

`cargo test --locked -j4 -p ba-ffi` runs the portable cases in the
standalone graph. The Tear target forwards to that graph. Run
`cargo test --locked -j4 -p ba-ffi --test pbt_ffi_aovs_wake gpu_seek -- --ignored --nocapture`
on a machine with a compute adapter. Run `cargo test --locked -p ba-fluid-gpu wake`
for the field and file-format cases.

For [P-FI-1..5](tests/pbt_ffi_motion_interop.rs), build `ba-cli` and `ba-ffi`;
set `BA_BIN`, `BA_CYCLES_WORKER` (full package) and on macOS `BA_FFI_LIB`
to absolute paths. Run `cargo test --locked -j4 -p ba-ffi --test pbt_ffi_motion_interop -- --include-ignored`
with a GPU. P-FI-1 also runs without a worker or GPU.

| Property | Observable invariant |
|---|---|
| P-FI-1 | 16 seeded native SDNA scenes: packed (source deleted) and external PNGs bind their exact bytes to Base Color, emission and transmission survive validated BSG1, and unsupported node IDs reach the ABI with material context. |
| P-FI-2 | Opaque, transparent and isolated holdout CPU renders: finite unit-range alpha and matte, complementary only for a held-out mesh. Invalid modes fail before rendering. |
| P-FI-3 | An asymmetric emissive sphere verifies top-first associated coverage, HDR, signed RGB normals and HALF-finite depth including sky. |
| P-FI-4 | Worker help/features, denoise alias and custom sky sentinel, cold probes (default, explicit, strict, attach-only), daemon-only metadata routing, stale executables, and macOS dylib install name. |
| P-FI-5 | Two independent 60k-particle blood_spray solves have identical SHA-256 for each of four nonempty liquid OBJ frames on the same adapter. |
| P-FFI-1 | Null pointers, malformed triangle indices, oversized counts, stale IDs and cross-kind IDs return errors. The error is local to the calling thread. A panic maps to `BA_PANIC`. Two concurrent frees have exactly one winner. |
| P-FFI-2 | A triangle survives save/open and exports a BSG1 descriptor plus populated arena. The [compiled C example](../crates/ba-ffi/README.md) also invokes deformation, Cycles and mask reads, including 100 create/step/free cycles. |
| P-WAKE-1 | CPU and GPU plane lengths agree; finite masks lie in [0,1], foam preserves submerged bubbles, normals have unit length, and independent prop immersion changes aeration. Seeking back recovers the exact original sample on the same device. A one-float-short read leaves every sentinel untouched. |
| P-WAKE-2 | A 120-frame, 60 fps twin-outboard bake writes synchronized float EXR and grayscale PNG planes with exact physical scale and timing metadata. Measure frame computation and encoding separately. |
| P-AOV-1 | A single CPU or OptiX render yields 23 named finite float channels. Beauty matches a separate Combined render. `BA_AOV_DEV77` enables the independent scene-linear pass comparison (unit-peak PSNR ≥60 dB); the visible holdout gate requires both solid and empty pixels. |
| P-AOV-2 | With no `--aovs`, the median paired elapsed-time delta versus the base worker is ≤1% per device. Warm both packages, then run 40 pairs in alternating order, including process startup, render and EXR output. |

```sh
export BA_CYCLES_WORKER=/path/to/current/ba-cycles-worker
export BA_CYCLES_BASE=/path/to/base/ba-cycles-worker
export BA_DEV77_CLI=/path/to/dev-77/bin/ba
export BA_AOV_FIXTURE="$(mktemp -d)"
export BA_HOLDOUT_DEV77=/absolute/path/to/c-smoke-output
cargo test --locked -p ba-ffi --lib write_aov_fixture -- --ignored
native/ba-cycles-worker/tests/capture_aovs.sh "$BA_AOV_FIXTURE" "$BA_HOLDOUT_DEV77"
export BA_AOV_DEV77="$BA_AOV_FIXTURE" BA_AOV_SCENE="$BA_AOV_FIXTURE/scene.bsg"
cargo test --locked -p ba-ffi --test pbt_ffi_aovs_wake multipass_exr -- --ignored --nocapture
cargo test --locked -p ba-ffi --test pbt_ffi_aovs_wake beauty_only_overhead -- --ignored --nocapture
export BA_HOLDOUT_ENTITY=03000000000000000000000000000000
export BA_AOV_SCENE="$BA_HOLDOUT_DEV77/smoke.bsg"
cargo test --locked -p ba-ffi --test pbt_ffi_aovs_wake visible_holdout -- --ignored --nocapture
```

The cube fixture uses a non-axis-aligned emissive mesh, a perspective
camera, point light, 512×512 pixels and four samples. The reference script
uses a separate installed CLI to render each device's float EXRs with the
same seed and no denoising or adaptive sampling. It renders the C smoke
triangle as a holdout in a separate scene. The worker's nonempty matte
must match one minus the independently rendered alpha at ≥60 dB.

For the RTX bake run `cargo run --locked --release -j4 -p ba-fluid-gpu
--example wake_bake -- --out wake-out --frames 120 --fps 60 --bench`.
See [the output format](../crates/ba-fluid-gpu/WAKE.md) for signed plane
encodings and timing definitions.

### Tandem authoring and QUIC (`mbt_tandem_iroh_bku1`)

From the repository root:

```sh
cargo test --release --locked --manifest-path crates/ba-core/remote/Cargo.toml \
  --test mbt_tandem_iroh_bku1 -- --nocapture
```

* The same build and lighting batches run solo (A), across 120 changes
  to the phone, light and camera (B), and across 120 interactive writes
  including a competing material assignment (C). Require two successful
  commits, no retries, all intended values, unchanged solo receipt shape,
  one sub-120-byte handoff and exact preemption/undo data in C.
* Two writers race 500 times on different fields of one entity. Also
  check scoped reservations, independent attributes, material creation
  and transform keys at different frames.
* For the cold run, launch a fresh agent per condition with the same
  scene brief. Supply its first JSON action as `BAKU_BUILD` (object with
  `parts`: 3–16 XYZ triples, `color`: linear RGB) and `BAKU_MODE=A`, `B`
  or `C`. Append `cold_agent -- --ignored --nocapture` in place of
  `-- --nocapture` above. Feed the first `wire:` receipt to the agent;
  supply its second JSON action (`energy`, `camera_x`, `roughness`) on
  stdin. `BAKU_FINISH` permits exact replay. The UI writer runs at 60 Hz
  while the agent considers its second action. Count actual model calls
  and the UTF-8 receipt payloads after `wire:` (exclude the BKU1 binary
  framing and test diagnostics).
* The child-process test uses two real loopback-only iroh endpoints,
  a watch-only grant and a watch/edit grant. Measure p95 over 40 edits
  from submission through remote delta decode (<5 ms); verify pinned
  slab cache reuse, a <150,000-byte 4 spp preview and exact undo data
  after a concurrent host edit. Shutdown must release all peer session
  references and mapped lease allocations. Set `BAKU_W4_CYCLES` to a
  packaged worker path to substitute an actual CPU Cycles 4 spp frame
  for the portable noisy RGBA8 fixture.

Cold run on M4 (one fresh `opencode/deepseek-v4.1-flash` session per row,
same brief, typed Build and Finish schemas, live receipt between calls).
A turn is a model action submission, including any failed submission or
retry. Tokens below use `o200k_base` as an explicit comparison tokenizer;
they are not provider billing totals. Bytes exclude the binary envelope.
Root digest decimal lengths vary, so handoff size is measured by removing
only the optional member from each response.

| Condition | Actions | Retries | Response bytes | Tokens | Handoff bytes |
|---|---:|---:|---:|---:|---:|
| A Solo | 2 | 0 | 274 | 142 | 0 |
| B Disjoint | 2 | 0 | 394 | 172 | 114 |
| C Competing material | 2 | 0 | 393 | 172 | 113 |

All three final scene assertions passed. This measures two-stage batch
authoring, not an open-ended planning task. The deterministic test fixes
the action inputs across rows; the cold agents each chose their own.

## Native bpy authoring (`tests/mbt_bpy_native_parity.rs`)

`cargo test --release -p ba-native-script --test mbt_bpy_native_parity`
runs the authoring tests without the daemon dependencies of the Tear package.
`cargo tree -p ba-native-script --target all` must have no `blender-sys` or
`libbaku` entry. Use `--all-targets -- -D warnings` with `cargo clippy -p
ba-native-script` on macOS, Linux and Windows.

| ID | Invariant and oracle |
|---|---|
| P-BPY-1 | Track `-Z` at a non-axis-aligned target with `Y` up, rotate back through quaternion/Euler/matrix conversions, and invert an affine transform of a nonzero point. Error < 1e-5. |
| P-BPY-2 | Unsupported modifier, driver, computed Grease Pencil call or dynamic import, even caught in JS after a staged save, must return typed `FallbackRequired`. Check the sidecar bytes, root, revision and existing destination independently. |
| P-BPY-3 | Reopen live wrappers, nodes, selection, camera and light data; scrub object, lens, pose, DOF, shader and energy keys in a later transaction. Read layered action keys and all three light IDs from the saved `.blend` with `ba-blend`. |
| P-BPY-4 | Exercise async wrapper returns, data creation before linking, operator context overrides, mixed device names, input bounds, evaluated text dimensions and unapplied subdivision. |
| P-BPY-5 | With `BA_BPY_MOON_JS` pointing at the original Moon (`d2d7b673a92860d71fed61c8cdab9c19bc3a9a29731a46f6c1922868f95a6a36` SHA-256), replace only the literal `/data/home/moon/moon_blender.blend` output path. Require < 2500 ms build time, closed highland/maria/rims, matching native triangle total, and only those three render-visible meshes in `.blend`. This is distinct from P-NATIVE-5's adapted fixture. |
| P-BPY-6 | With `BA_BPY_ORACLE` pointing at dev-77 `ba` and `BA_BPY_SCREEN` at a PNG, run `examples/studio.js` through both engines. Compare transforms to 1e-5 and exact topology counts at frames 1/30/60. Match each serialized phone, floor and screen vertex one-to-one within 1e-5. Reopen both files, render frame 30 in CPU Cycles at 256×144, 4 spp, require nonblank frames, edge distance < 2 px and mean-luma difference < 0.01. This is a similarity gate, not pixel equality. |

Run the external cases serially with `-- --include-ignored --test-threads=1
--nocapture`. The in-process test's elapsed ratio includes dev-77 process
launch but not native process startup/teardown. For end-to-end timings,
build `cargo build --release -p ba-native-script --example native_bpy`.
Run `target/release/examples/native_bpy SCRIPT OUTPUT_DIR` with a pre-existing
directory containing `screen.png` for the studio case. For Moon, copy the
original script with just its destination changed to an absolute file
inside that directory. Compare the same script in a fresh dev-77 session.
Measure *both* process lifetimes and the actual daemon's RSS separately from
the thin CLI. On macOS use `/usr/bin/time -l` (bytes); record the allocator
configuration, e.g. `MallocSpaceEfficient=1`, for all participants.

The Stage 1 manifold triangulation differs from Blender EXACT. In the
dev-77 comparison the visible triangle totals were 454,448 native vs
423,462 oracle. The Moon gate does not assert identical tessellation, render
pixels, `.blend` bytes or BSG1 roots.


### Blender shader, display and light parity (Track 5B)

Run `cargo test --release --locked -p ba-core --lib pbt_parity_track5b`.
Each property runs 1,024 deterministic trials inside the bridge so it can
exercise private lowering without a Blender runtime or public test hooks.

| Property | Oracle |
|---|---|
| P-PC-18 | Nest the real Grouped fixture inside a second shader group. Vary its socket default and insert zero to seven reroutes and muted nodes. Check that the active BSDF, roughness and surface link survive, and encoding is deterministic and acyclic. |
| P-PC-19 | Vary spectral constants and all four sky models. Check finite colors, the procedural environment record, mix/background links, both environment projections, and rejection of non-finite sky fields and invalid enum labels. |
| P-PC-20 | Patch SDNA view, look, exposure and gamma. Verify exact BSG1 values and texture labels for color space, alpha association, extension and interpolation. |
| P-PC-21 | Check normalized and unnormalized point, spot, sun and four area shapes under reflected nonuniform scale, mesh emission strength through BSG1, and start/center/end shutter duration and zero containment. |

### Mesh evaluation domains (Track 7A)

Run `BA_REQUIRE_GPU=1 cargo test --release --locked -p ba-core --lib pbt_parity_track7a -- --nocapture`.
Each property covers 1,024 inputs. Without `BA_REQUIRE_GPU`, the device check
allows the CPU fallback and reports the adapter selected.

| Property | Oracle |
|---|---|
| P-PC-32 | Evaluate render-only Mirror and viewport-only Array on a shared cage. Verify independent multiplicities, subdivision level selection, and the single-face boundary recurrence at varying isolation depths. |
| P-PC-33 | Resolve a Library BHead and linked rig placeholder against a real master. Compare linked and local poses over a retimed NLA strip, check B-Bone palette cardinality, and verify a signed twist driver against the analytic rotation. |
| P-PC-34 | Check layer exclusion vs viewport hiding, translated collection instances, and the separation of a particle emitter's polygon domain from its render hair. Verify the root diameter of stored paths. |
| P-PC-35 | Sample a legacy curve inside and beyond the endpoints. Check path length, finite rotations, tube diameter, packed glyph extrusion and finite normals after lowering. |
| P-PC-36 | Batch 1,024 distinct triangles. Compare each face normal bitwise for serial and 2/3/8-way evaluation. Require identical indices and positions on CPU and the selected device, plus independent copy offsets. |

### Saved-frame geometry (Track 6A)

Run `cargo test --release --locked -p ba-core --lib pbt_parity_track6a`.
Each property runs 1,024 randomized trials against the evaluated bridge and
saved fixtures, without a Blender runtime.

| Property | Oracle |
|---|---|
| P-PC-22 | Vary array count/offset, mirror reflection, rimmed shell thickness/offset/flip and bevel width/segments, including concave solidified sheets. Require finite meshes, paired directed manifold edges, closed signed volumes matching the stack oracle, analytic bounds and deterministic reruns. |
| P-PC-23 | Vary saved frame/subframe, Lift shape weight, location limit, B-Bone segments/ease, signed local swing/twist drivers, ActionSlot clip time scaling/reversal/repetition and random two-bone IK chains. Check palette endpoints and monotonic ring order, shape coefficients, skinned and bone-parented transforms, and law-of-cosines/pole-plane IK. |
| P-PC-24 | Vary collection instance offsets, instance/local locations and signed nonuniform scales. Check independent row-vector composition, stable instance paths and matrices, and deterministic lowered mesh and transform results. |
| P-PC-25 | Vary stored parent particle taper and hair-curve radii, legacy curve bevel, packed-font size/extrusion and metaball radius on saved fixtures. Require finite bounded positions and normals, exact strand radius/tangent rings, curve bounds, extruded text extents and metaball field bounds. |
| P-PC-26 | Vary scene transforms, signed scale, geometry and Principled material. Independently decode the exported GLB for node/mesh/material counts, index accessor counts, world POSITION bounds, oriented triangle consumption and material binding. |

### Render import and worker staging (Track 6B)

Run `cargo test --release --locked -p ba-core --lib pbt_parity_track6b`.
Each property runs 1,024 trials. The worker test compiles a standalone C++20
executable with `CXX` (default `c++`, or `cl` in a Visual Studio shell).

| Property | Oracle |
|---|---|
| P-PC-27 | Lower a nested group and a separate volume branch. Check the sampled Principled roughness and volume density after socket validation, reject cycles, and check hair parameter tags and vector-handle curve interpolation. |
| P-PC-28 | Patch object ray visibility, holdout and catcher flags. Check the serialized masks, four procedural sky models, nonfinite rejection, and unnormalized area power under nonuniform reflected scale. |
| P-PC-29 | Check start, centered and end shutter intervals at 3, 5 and 9 steps. Validate affine interpolation and both transform and deformation records through a snapshot rebuild; reject truncated motion. |
| P-PC-30 | Patch display, look, exposure and gamma. Check texture color-space and alpha labels, encoded tile order, byte preservation, and duplicate tile rejection. |
| P-PC-31 | Run eight lanes of 128 randomized C++ trials against the worker's production staging guard, including exception unwinding. Verify the three named normal channels and finite half-range depth for sky, infinities, NaNs and arbitrary floats. |

### Imported Cycles materials and shading (P-PC-37–40)

`cargo test --locked -p ba-core --lib pbt_parity_track7b` exercises 1,024 seeded trials per property. P-PC-40 also compiles a C++20 check of the worker's EXR plate helpers.

| Property | Oracle |
|---|---|
| P-PC-37 | Resolve a packed library with colliding root and child addresses. Verify material slots, independent group instance defaults, packed image bytes and alpha modes. |
| P-PC-38 | Vary the grid payload's placement, precision, clipping, step size, density attribute, blackbody intensity and temperature. Negative clipping must suppress staging. |
| P-PC-39 | Read strand positions, offsets, radius and poly shape from 5.3 attributes. Verify Chiang/Huang model, parametrization, melanin, redness and radial roughness. |
| P-PC-40 | Round-trip Principled subsurface, transmission, glass and thin-film inputs through BSG1. Check blood-motion EXR channel separation, finite depth and transmittance on the worker. |

### Blender native geometry and rig parity (Track 8A)

Run `cargo test --locked --release -p ba-core --lib pbt_parity_track8a`. Each property checks 1,024 inputs using the in-process native bridge.

| ID | Invariant |
|---|---|
| P-PC-41 | A continuous UV chart stays in its source hull and agrees across shared fillet boundaries. The original faces retain their slots, the fillet gets the requested slot, and the two border edges inherit sharpness. |
| P-PC-42 | Change the saved Geometry Nodes seed and density on a unit-area emitter. The realized BSG1 snapshot retains instance counts, face materials and instance centers inside the source triangle. |
| P-PC-43 | Mutate individual legacy 2.93 MVert positions using the file's own SDNA stride. A uniform tangent-space normal displacement moves every shared Multires vertex out by its magnitude without changing connectivity. |
| P-PC-44 | Child Of inverse and influence plus Damped Track preserve the expected location and tracking direction; render visibility and particle modifier overrides select the intended geometry. |
| P-PC-45 | Reopen GLB JSON and BIN for multiple transformed instances, including reflections. Verify drawn counts, accessor bounds and indexed triangle winding against independent world-space expectations. |

### Native schema, polygon editing and workbench previews

Run `cargo test --locked --release -p ba-core --test pbt_oblit_pr3`. The
macOS Tear entry point also dispatches typed describes against a fresh 5.3 session
and passes them to the same standalone runner. No live engine is needed for
the captured differential or any geometry or pixel property.

| ID | Property |
|---|---|
| P-OB-1 | dev-83 (56e5abe), GPU off, script enabled: 4,111 structs, 7,124 kind-qualified describes including native operators, and 1,781 warmed searches. Check the complete capture digest, every typed lookup, and a separately recorded transcript of ranked responses (including category, limit, socket previews and headless filter). |
| P-OB-2 | Each of the 13 operations from the closed spec on 1,024 seeded prisms of varying valence and dimensions. Require finite positions and loop UVs, valid bounds, noncollapsed faces, paired opposite half-edges, positive signed volume, Euler characteristic two and the operation-specific change. Start weld and orientation repair with a split seam and a reversed face respectively. |
| P-OB-3 | 1,024 seeded camera/mesh pairs, both projections and presets, flat/smooth/clay/matcap and 1x/4x sampling. Require byte-repeatable frames, known nearest depth, nonblank bounded coverage, independent analytic projection and identical visibility with or without ink. |

### Native authoring and library import (`pbt_oblit_pr4.rs`)

Run `cargo test --locked -p ba-core --test pbt_oblit_pr4`. Each property runs 1,024 deterministic cases. Failures identify the case and seed.

| Property | Invariant |
|---|---|
| P-OB-4 | Open a factory document byte-exactly, change the cube transform, save and reopen. Compare authored coordinates, evaluated world translation, BSG1 descriptor/payload round-trip and rebuilt graph roots. A rejected transaction preserves the edit; restoring the initial checkpoint recovers the original bytes and graph. |
| P-OB-5 | Create and resolve named objects, reject non-finite, out-of-range and read-only writes without changing bytes, seek and update the graph, then remove the object. Check frame, evaluated coordinates, membership and stale-handle rejection. |
| P-OB-6 | Import the same root twice in one request, varying transforms, path and append/link/override mode. Check name collisions, deduplicated closure counts, zero dangling pointers and each object → mesh → material → node tree → link endpoint, library identity and override reference. Unrelated lights are excluded. |

### Native session, scene, mesh, spatial and camera commands (`pbt_oblit_pr5a.rs`)

Run `cargo test --locked -p ba-commands --test pbt_oblit_pr5a`. Each property runs 1,024 deterministic cases through `ba_commands::native_core_ops` and never calls the old engine library. Every successful result is checked against its command's result schema. Failures identify the case and seed.

| Property | Invariant |
|---|---|
| P-OB-7 | Reset to random render settings, author one to three rotated boxes from buffers, and read them back: scene counts, object bounds, watertight topology and signed volume. Save a snapshot, then subdivide, translate, sculpt, add an object or subtract a primitive box, and check the edit's own invariant (Euler characteristic, volume, displacement, clipped volume) and the snapshot diff. A refused command, including a pipeline that fails after its first step, leaves the bytes, path, frame, dirty flag and command count unchanged. Restoring the snapshot recovers its bytes. Save, reset and reopen keep the content digest. Schema describes repeat exactly and searches respect their limit. |
| P-OB-8 | Two rotated boxes, apart or crossing by a margin. The clearance equals an independent vertex-triangle and edge-edge minimum over all triangle pairs to a nanometre, with both witness points on their surfaces. Exact overlap follows a fifteen-axis separation test and box overlap follows the world bounds and their shared volume. A random plane through a box cuts one closed loop whose area and perimeter match a per-triangle section. Projected bounds, depth, pixels and coverage match an independent pinhole. All of these leave the bytes and frame unchanged. A camera fit reports the same solution dry and applied, and the applied camera frames the box to the requested fill, centred, without turning. |

### Native asset exchange, images and textures (`pbt_oblit_pr5b.rs`)

Run `cargo test --locked -p ba-commands --test pbt_oblit_pr5b`. Each property runs 1,024 seeded cases through `ba_commands::native_assets_ops`, with parameters and results held to the `ba-spec` schemas. Failures identify the case and seed.

| Property | Invariant |
|---|---|
| P-OB-9 | Two random grids of quads and triangles per case, with corner normals, corner UVs, per-face materials and rotated, unevenly scaled transforms. OBJ returns every polygon, attribute, material group and material value exactly; STL returns the fanned triangles in order with their facet normals; FBX returns the same polygons within float tolerance. Built into a document, `export.glb` reports the triangle count and Y-up bounds. One of GLB, glTF, OBJ, STL and FBX is exported and imported into a fresh document, which keeps triangle count, bounds and every world point; OBJ, STL and FBX also keep area, OBJ and FBX each polygon, UV and face material name, and a glTF each material's colour. The export leaves the source bytes unchanged. USD and Alembic are refused with nothing written, and an over-budget glTF keeps the previous file and leaves no staging file. Saved as a library, the first object is appended, linked or overridden: its mesh and material slots arrive, the other grid does not, linked data rejects writes, an override is editable, in the scene and shares its name with the original, `reuse_local` adds nothing and a missing name changes no byte. A catalog path keeps one UUID, and a data-block tagged with it is listed and loaded as that catalog's asset while the untagged grid is not. |
| P-OB-10 | Random images stored as 16-bit PNG or float EXR with HDR and negative values. A raw save writes 8- and 16-bit PNG clamped and rounded to nearest and half and float EXR exactly. A colour-managed save through the Standard view equals the raw one for display-referred pixels and applies the sRGB transfer to scene-linear ones; under AgX it is refused. No save edits the document or leaves a stray file. `image.stats` agrees with the saved bytes on range, mean, mask count and a one-pixel crop; `image.diff` finds no change in a copy, exactly one changed pixel at its position, and both across a sequence. `texture.extract` applies EXIF orientations 1 to 8, keeps a non-square size, returns the photographed quadrant's colour, and writes all maps of the pack or none. `texture.delight` halves the luminance spread of a wall lit along x, keeps alpha, leaves every pixel bordering a transparent hole equal to the far pixel of its column, and replaces an existing pack in place. `texture.project` bakes a camera's colour onto the UV square and nothing outside a UV mask. |

### Native bake and GPU physics commands (`pbt_oblit_pr5c.rs`)

Run `cargo test --locked --release -p ba-commands --features script --test pbt_oblit_pr5c`. Each property runs 1,024 deterministic cases on two lanes against the native scene engine, through the dispatch the command registry will use. Failures identify the case and seed. Cases that solve or bake on a GPU return early on a machine without a wgpu adapter; cache clearing and the fluid cache round trip run everywhere.

| Property | Invariant |
|---|---|
| P-OB-11 | `bake.maps`: a UV-mapped quad at a seeded size, place and scale, baked to a seeded map list, resolution, sampling, margin and green-axis convention. Even cases bake the quad against itself (normal, object normal, AO, bent normal, curvature, thickness, height, material id, vertex colour); odd cases bake it against a lifted, sloped high surface authored in an object space of another scale (normal, object normal, height, material id, vertex colour). Require one file per map in request order, a fully covered chart, the closed-form value of every texel (the slope in the green channel with its sign per convention, the height per row), identical bytes from a second bake, an untouched document, and a refusal without files for a mesh without UVs. Resident GPU stack: a seeded displacement installed on a moved cube shifts every evaluated vertex by exactly its vector and leaves the object's placement alone, repeats bit-identically on a later evaluation, is not published by a one-off evaluation, and leaves the rest mesh when removed. `bake.clear`: a cloth or soft-body cache marked baked over a seeded range with a seeded subset of frame files on disk. A request for another family frees nothing; the selecting request (all, by object, by kind) clears the baked state, deletes exactly the cache's frame files, keeps the document size, and a second call changes nothing. |
| P-OB-12 | Every case seeks two seeded frames per layer of a synthetic fluid sequence (liquid and spray, strides 1–3, empty samples) into one object each and compares authored and evaluated geometry bit for bit, empty samples included; a frame outside the take is refused without an edit; every sixteenth case imports the take as keyed objects and checks it again after a reload. Cases then rotate over three solvers. Rigid: a seeded body placement, object filter, range, step and preset; exactly the selected ACTIVE bodies are keyed and leave the rigid-body world, keys start at the authored pose, fall monotonically within free-fall bounds, play back identically after a reload, and every sixteenth case re-solves to an identical document. Cloth and soft body: a seeded range and preset; one cache file per frame, the first frame is the authored shape, pinned cloth stays put, the soft body stays above the floor, a saved and reopened document plays the same frames, and `bake.clear` returns the rest shape. Every 128th case also solves a seeded liquid drop, checks the surface stays in its domain, that the uploaded mesh is the last cached frame and that the written cache imports as the same take. |

### script.run on the native document engine (`pbt_oblit_pr6.rs`)

Run `cargo test --locked -p ba-commands --features script --test pbt_oblit_pr6`. Each property runs 1,024 deterministic cases, each on its own engine. Failures identify the case and seed.

| Property | Invariant |
|---|---|
| P-OB-13 | One program moves the cube through `D`, sets a custom property, uploads a seeded quad grid with `bulk.mesh_upload` and reads it back, takes a `mathutils` cross and dot product, appends or links a light with `D.libraries.load`, and seeks a frame through `C`. A third of the cases return, a third throw on the last line, a third run with `rollback: true`. What the program reads back equals an independent model. A committed run leaves exactly that in the document and in a reopen of its bytes, and reports the grid and the cube as changed. A thrown run and a probe leave every byte of the document and its evaluated graph root as they were. |
| P-OB-14 | Four invariants per case. (1) The same program runs as the caller's, as a named Text block and as a registered block: a command outside the closed profile is absent from `ba` and never dispatched, a file or render operator and `D.libraries.load` report `PERMISSION_DENIED`, and `Policy` agrees with an independent list of open roots. (2) Seven seeded paths (`..`, `.`, nested folders, a link out of the root, absolute paths inside and outside) are written with `fs.write`: each lands where a lexical model says, or is refused for `fs.write`, `fs.read` and `fs.exists` alike, and the folder above the root holds what it held. (3) Three seeded bad writes fail with their code (`RNA_VALUE`, `RNA_RANGE`, `RNA_READ_ONLY`, `RNA_TYPE`, `RNA_DRIVEN`, `RNA_REMOVED`, `RNA_LINKED`) where they are made; uncaught, the run fails and the document's bytes are unchanged. (4) Seeded location keys go into one action with one slot, layer, strip and channel bag, the evaluated position at each keyed frame is the keyed value, and a run that throws leaves no action. |

### Blender native geometry, normals and motion parity (Track 9A)

Run `cargo test --locked --release -p ba-core --lib pbt_parity_track9a`. Each property checks 1,024 generated inputs against an independent model of the Blender 5.3 rule.

| ID | Invariant |
|---|---|
| P-PC-46 | Edge Split on random quad grids with random sharp edges. Every corner's vertex matches a plain-list model of Blender's BMesh walk, which itself reproduces 18 Blender 5.3.1 results: fans leave in disk-cycle order and the last one keeps the original vertex. Original edges keep their slots and flags. One trial in eight stacks a second face on a quad, and a fixed case with three faces on one edge matches Blender. |
| P-PC-47 | Solidify followed by Subsurf. The rebuilt edge domain lists source edges, their offset copies, then one rim edge per boundary vertex. The reversed shell keeps corner zero, rim quads follow source edge order, and materials, flat flags and UVs follow their owning face. |
| P-PC-48 | Smooth fans stop at flat faces and sharp edges, a lone corner takes its face normal unchanged, and fan normals match an angle-weighted reference, with or without a stored edge domain. Moving loop normals of a deforming flat cube equal each sample's polygon normal, indexed by the center sample's triangles even when a quad flips its diagonal. |
| P-PC-49 | Catmull-Clark limit tangents on the refined cage. On an affine image of a regular grid they point along the grid axes and opposite neighbors cancel. They ignore translation, scale linearly, are absent on an open boundary, and sum to zero around a valence-three corner. On uneven fans of valence 3, 5 and 8 each tangent and the normal lie within 1e-4 degrees of the ring subdivided to convergence. |
| P-PC-50 | Sine, Cosine and Absolute field nodes match `f32` math. Smoothstep and Smootherstep Map Range match Blender's clamped polynomials, stay inside the target range, are monotone in the input, and return the lower bound for an empty source range. |
### Unified `ba.shape` extended interface

Run `cargo test --locked --release -p ba-native-script --test pbt_shape_interface`. Each property checks randomized geometry and placement chains on the pure-Rust kernel without a Blender runtime.

| ID | Property |
|---|---|
| P-SH-6 | 1,024 seeded trials across `box`, `rbox` (scalar and independent `{ xy, top, bottom }`), `cyl`, `cone`, `capsule`, `dome`, `wedge`, `torus`, and `cushion`. Require watertight manifolds with strictly positive signed volume. |
| P-SH-7 | 1,024 seeded relational `.z0()` and `.on(base, { gap })` placements. Require resulting `bbox.min[2]` to match `base.bbox.max[2] + gap` within 1 mm tolerance. |
| P-SH-8 | 256 seeded `.cleave()`, `.recess()`, and `.mirror()` operations. Require watertight outputs, strictly reduced volume after recess cuts, and doubled volume for disjoint mirrored pairs. |
| P-SH-9 | 256 seeded pairs of identical CW and CCW closed `revolve()` ring profiles. Require both outputs to be watertight, positively oriented, and match in signed volume. |

### P-SH-10: Declarative shader graph & skeletal rig `.blend` round-trip
- **Test:** `tear/tests/pbt_shape_interface.rs::pbt_shape_shader_graph_and_rig_roundtrip_32`
- **Invariant:** Randomized `mat.graph(n => ...)` (with `blackbody`, `noise`, `lightPath`, `mixShader`) and hierarchical `rig()` chains (2–5 bones, auto capsule skinning, IK constraint, pose keyframes) serialize to valid Blender 5.3 SDNA `.blend` datablocks that parse via `ba_blend::Blend::parse` and load cleanly via `ba_core::blend_bridge::load_blend_to_store`.

### Blender native materials, triangulation, modifiers, rigs and node groups (Track 10A)

Run `cargo test --locked --release -p ba-core --lib pbt_parity_track10a`. Each test checks 1,024 or more generated inputs against an independent model of the Blender 5.3 rule.

| ID | Invariant |
|---|---|
| P-PC-51 | Pre-3.0 untyped socket values follow their socket type, and legacy closures, Mapping storage, camera depth of field and light energy match the versioned graph. An unmerged Mirror keeps each face's first corner. Noise F-Modifiers reproduce 40 values recorded from Blender 5.3.1 bit for bit, wrap past 1e5 and 1e6 like its Perlin lattice, and stack by the value rule. A Material Output without a Surface or Volume link has no closure, and collection copies of scene objects share the prototype's evaluated geometry. |
| P-PC-52 | Quads split along the diagonal that leaves no fold and n-gons follow the polyfill ear sweep, checked in exact integer arithmetic. Matrix products pair their terms like `mul_m4_m4m4`, the inverse is the exact adjugate, linear blend skinning divides the summed offsets, and pose channels keep Blender's rounding. Subsurf loops and corner values follow `subdiv_foreach` order, stay stable, and decline unsupported cages. Legacy Noise Texture storage is versioned by file version. |
| P-PC-53 | A bevelled cuboid is the offset of the shrunk box and a prism rim bevel matches the fillet's closed form. An unselected bevel keeps every element in order, Array repeats the edge list per copy, and subdivided quads take Blender's edge and corner order. Boolean triangulation and merge follow the exact solver's source faces. Viewport normals round like the glTF exporter before corners merge. |
| P-PC-54 | A pose with a constraint cycle evaluates only where every bone on a cycle keeps its saved matrix through each stage, and saved matrices never change an acyclic pose. Floor, Locked Track and Action constraints match Blender's matrices and lattice hooks match all seven falloff types. |
| P-PC-55 | Simple subdivision keeps Blender's element order and interpolation. Selection copies keep order and attributes, face-region extrusion keeps order and offsets, fields follow Blender's math and domain rules, Sample Index reads or defaults, the Normal field matches Newell face normals and angle-weighted vertex normals, and Join appends and fills defaults. |

### Blender linked libraries, collection copies, shader graphs, hair, modifiers and rigs (Track 11)

Run `cargo test --locked --release -p ba-core --lib pbt_parity_track11`. Each test checks 1,024 or more generated inputs against an independent model of the Blender 5.3 rule.

| ID | Invariant |
|---|---|
| P-PC-59 | Generated convex boxes through the real boolean modifier entry point match the closed-form intersection, union and difference volumes, stay closed and consistently wound, keep the input face and vertex order for a disjoint difference, return the cutter cage for a contained intersection, and list union faces in input-mesh order. Single-segment edge bevels of generated cuboids keep 24 vertices, 8 corner triangles and 18 quads, place every vertex at the requested width from the inset box, match the closed-form rounded surface area and keep positive volume, while an angle limit above the dihedral angle leaves every element unchanged. Nearest-point triangle projection matches an independent plane-and-edge closest-point model and returns barycentric coordinates that sum to one. |
| P-PC-56 | Generated nested collection-instancing trees with random offsets, render-hidden collections and objects, ray visibility flags, modified and unmodified mesh members, lights and non-white Empty colours match an independent model of Blender's dupli expansion: every copy has the collection-cache order index, transform, visibility mask, Object Info random id and colour attribute, members share one evaluated prototype mesh, a render modifier member is evaluated, and instanced lights keep their records. |
| P-PC-58 | Particle PATH hair follows Blender 5.3 saved-key interpolation (Cardinal and B-spline), mean-value emission weights and simple child offsets, the shaperadius root/tip shape curve, and normalized per-key intercept and per-curve length attributes. |
| P-PC-61 | Invented size, count and depth ceilings are removed: modifier preflight accepts subdivision levels 0..=11, faces beyond 256 corners and array weld work beyond the old budget; deep and wide geometry-node fields and color ramps beyond 16 stops evaluate to their independent piecewise values; and max-sized mesh header counts return errors instead of allocating. |
| P-PC-57 | Generated Cycles light and integrator property sets, present, absent and legacy file versions, follow Blender's sync and versioning rules for bounces, clamps, blur, sampler, Fast GI, world sampling and lamp fields; the encoded profile and light settings match the independent model; and generated light node trees lower to the expected graph. |
| P-PC-62 | Particle instance matrices follow Blender object_duplis placement for rotate/no-scale/global/whole-collection flags and collection offsets, member picks are deterministic index modulo or the seeded Blender RNG stream, hair parent face assignment follows particle_distribute area-weighted selection and original-index sorting, and particle-system modifiers pass through emissive stacks unchanged. |
| P-PC-65 | Deform modifiers follow Blender's rules on generated cages: Smooth repeats edge-midpoint averaging with fac_orig/fac_new and axis gating; Curve deformation builds Blender's axis track quaternion (including the negative-axis up-axis correction), zeroes the deformation axis and applies path radius, translation and rotation. |
| P-PC-60 | Generated-vertex linear blend skinning through the armature and mesh bind spaces matches an independent double-precision sum of weighted bone offsets divided by the summed weight, leaving empty-weight vertices at the bind point. Generated bone chains with parent links, Copy Location constraints and driven influence channels match an independent hierarchy sweep; saved pose matrices affect only a settled dependency cycle and never change an acyclic pose, while an unsettled cycle is refused. |
| P-PC-64 | Material graphs lower Displacement outputs for all three displacement methods, inline group roots despite stale links, map Toon, Sheen, Normal, Particle Info and Subsurface Scattering nodes without dropping links, keep graphs beyond 64 nodes and 128 links, and apply the legacy displacement, Voronoi, Velvet and Mapping versioning rules. |
| P-PC-63 | Geometry Proximity returns the nearest point and distance over generated triangle meshes, Sample Nearest Surface interpolates point-domain normals at the barycentric closest point, Rotate Vector matches quaternion rotation, Mix matches endpoint-preserving linear interpolation, and Object Info relative transforms produce the decomposed location and rotation through the native node interpreter. UV Sphere matches ring, edge and corner order; Flip Faces reverses selected winding and corner data; Switch and Index Switch pick per element with out-of-range defaults; Random Value matches the hash models for float, int, vector and bool; Distribute Points on Faces matches the Random and Poisson samplers and elimination order; Instance on Points copies selected point attributes and loc/rot/scale transforms; Realize Instances orders and mixes meshes, instance attributes and generated ids; Blur Attribute matches neighbor mixing over point domains; Noise Texture matches 2D/3D fractal noise with distortion; Merge by Distance averages merged positions and attributes in survivor order (1,024 seeded trials each). |
| P-PC-66 | Sample Nearest returns the nearest element index across point, edge, face and corner domains, Geometry Proximity tessellates quad targets to match the independent two-triangle closest-point model, and Store Named Attribute packs shader-accessible RGBA attributes while preserving typed float/vector attributes across stack round-trips; OpenSubdiv face-varying Catmull-Clark UV subdivision matches linear, boundary-preserving and smooth-all stencils on stitched and seamed quad patches; Curve bevel-factor intervals trim and interpolate open 3D splines (including reversed intervals and sub-epsilon empty spans), and Font 2D contour offset dilation clips retrograde miters without dropping acute concave glyphs (1,024 seeded trials each). |

### P-SFR: snow, EXR plates, bounded sim caches, farm bundles, and `ba run` (`tests/pbt_snow_sim_farm_and_run.rs`)

Run `cargo test --manifest-path tear/Cargo.toml --test pbt_snow_sim_farm_and_run`. Covers the shipped invariants from PRs #545, #548, #549, #553, and #555 with deterministic `tear-pbt` seeds.

| ID | Invariant |
| --- | --- |
| P-SFR-1 | Across randomized and exhaustive `(steps in 1..=160, every in 1..=32)` pairs, `ba_snow_gpu::solver::sort_batch_plan` produces strictly even batch counts when `sorts <= steps`, every batch in `1..=every`, and gap-free/overlap-free coverage of `0..steps`; when `sorts > steps` (odd `steps`, `every == 1`), `trailing_layout_flip` realigns `particle_side` while keeping `layout_side` on the last settled grid. |
| P-SFR-2 | Across randomized oscillating and reversing translational/rotational keyframes, `SnowConfig::collider_speed(frame)` samples interior sub-frame times, never reports `0` on a reversing shake (at least the interval mean speed), and ignores disabled colliders. |
| P-SFR-3 | `grid.wgsl::settle` subtracts Coulomb friction before loading the adhesion bond: compressed nodes under sub-Coulomb shear (and up to `coulomb + bond`) incur zero bond slip-weakening and zero slip, shear above `coulomb + bond` weakens the bond, and a real GPU `SnowSolver` slab holds under sub-Coulomb shear while sliding under super-Coulomb shear. |
| P-SFR-4 | Across randomized resolutions, frame numbers, unordered/duplicate pass lists, and formats (`Png`, `OpenExr`, `OpenExrMultilayer`), `ba-frames` canonicalizes pass keys, round-trips packed binary `BAFR0001`/`BAFM0001`/`BAFP0001` receipts/manifests/reports with zero JSON sidecars for EXR, hits on repeat resolve, validates EXRs via `verify_exr` (rejecting truncation, bad magic/version, corrupt tail, and size mismatch), tags color layers with `colorInteropID = "lin_rec709_scene"` and Rec.709/D65 chromaticities while leaving `Depth`/`Normal` untagged, and reclaims both `.exr` and `.bfr` on `Store::prune(0)`. |
| P-SFR-5 | Across randomized multi-camera `.blend` scenes (2–4 cameras), mutating `Cam_A`'s location or lens changes `Cam_A`'s `sequence_camera_digests` entry and `for_camera("Cam_A")` while leaving `global` and `Cam_B` (plus any other isolated cameras) bit-identical; mutating a shared mesh invalidates `global` and every camera. |
| P-SFR-6 | Pure-binary `BKU1` `0x0f`/`0x8f` (`SessionInfo`), `0x10`/`0x90` (`RenderFrame`), and `0x1a`/`0x9a` (`RenderSequence`) round-trip across randomized fields, enum bounds, optional strings, sparse/negative frames, and routing headers without colliding with `binary::bridge`, and reject invalid enum tags, invalid bounds, empty optional strings, embedded NULs, truncations, and trailing bytes. |
| P-SFR-7 | Across randomized multi-frame snow meshes spanning multiple 16,384-vertex chunks with static and mutated chunks, `BSNOW002` round-trips within quantization tolerance (matching `BSNOW001` decoded geometry), deduplicates shared static `chunks/*.bchk` blobs, uses strictly fewer bytes on disk than both raw buffers and `BSNOW001`, and decodes both `BSNOW001` and `BSNOW002` cleanly. |
| P-SFR-8 | `BFLUID01` round-trips liquid, optional spray, and optional wetting meshes (rejecting wrong frame, truncation, and bad magic). Across randomized `N = 20..=80` frame sequences and byte/frame budgets, `CoupledSnowCache`, `LocalLiquidCache`, and `SharedLiquidCache` always retain the latest frame, never exceed the byte or frame budget when holding more than one frame, write 0 bytes to disk without `cache_dir`, and reload evicted frames from disk (`BSNOW002`/`BFLUID01`) on backward seek. |
| P-SFR-9 | Repeated `ba_camera_key_loc` + `ba_camera_key_target` calls on a heavy scene with an active snow overlay perform zero overlay materializations and zero `snapshot_for_render` calls and finish well within budget. |
| P-SFR-10 | Across randomized `--arg k=v` and trailing `-- key=val` / `--k=v` / `--k v` / `--flag` combinations, `ba run` parses and exposes script args via `BaHostApi` (`with_host_args`, restoring on exit) while keeping the BLAKE3 `.blood` artifact hash 100% invariant; editing any sibling local `.blood` module strictly invalidates the hash, and malformed args are rejected. |
| P-SFR-11 | Across randomized typed `ba edit` CLI invocations (`conform`, `sheet`, `stem set/remove`, `master`, `overlay set/remove`, `take pick`, `inspect`), parsing succeeds with zero JSON tokens and usage text exposes no `--args`/`--ops`/`{`. `ba guide --list` starts with `run` and has no separate `blood` topic; `ba guide`, `guide.md`, and both `SKILL.md` files contain zero `ba.shape`, `script.run`, `ffmpeg`, or `ffprobe`. |
| P-SFR-12 | Device parsing and binary tags accept `AUTO`/`CPU`/`GPU`/`OPTIX`/`METAL` (0..=4) and reject unknown values. Lazy GPU (`GpuMode::On` with `engine.gpu_enabled() == false` and `renderer_state.enabled == true`) admits explicit `GPU` and the platform backend (`OPTIX`/`METAL`) and restores `gpu_enabled` afterward, while `GpuMode::Off` rejects `GPU`/`OPTIX`/`METAL` with `InvalidState` (`gpu = false`). |
| P-SFR-13 | Across randomized multi-frame `BSNOW002` + coupled `BFLUID01` bundles, `BASIM001` `SimIndex` and trailer round-trip and reject unsorted chunks, out-of-bounds extents, and trailing bytes. `ba-farm` slice projection places static chunks referenced by every frame in `view.shared` once with identical BLAKE3 CAS keys across leases, omits unleased frames, and `cache::decode_with_chunks` decodes leased frames zero-copy from projected wire slices. |
| P-SFR-14 | Both `session.save` (including `copy: true`) and `checkpoint::save` idle-park flush background `.bsnow` writers (when GPU is available), embed `BASIMSRC` with a normalized absolute `cache_dir` and surviving materials, and reopening in a fresh `NativeEngine` outside any `ba-edit` project discovers the cache via `source::local` and binds exact per-frame animated snow geometry on frames 0 and 1 without leaving residual document edits. |
| P-SFR-15 | Fresh `ba_scene_new()` (`Scene.new()`) scenes default to `CYCLES`, `ba_scene_set_render_engine` (`Scene.render_engine`) switches cleanly on standalone and engine-backed scenes while rejecting invalid names, and `render.sequence` farm preflight refuses an EEVEE `.blend` fail-fast (`not_cycles`) when `--engine` is omitted and accepts `--engine CYCLES` while restoring the session's engine afterward. |

### P-BH / P-BD: zero-split pure-Blood ba and ba-daemon (`tests/pbt_blood_daemon.rs`)

Run `REQUIRE_BLOOD_HOST=1 cargo test --manifest-path tear/Cargo.toml --test pbt_blood_daemon` after building `dist/blood-host/` and `target/release/{ba,ba-daemon}`. Without `REQUIRE_BLOOD_HOST`, tests skip cleanly when `dist/blood-host/bin/ba` is absent.

| ID | Invariant |
| --- | --- |
| P-BH-1 | Blood `ba-daemon` started with `--park-on-idle --idle-shutdown 2 --no-gpu` checkpoints an unsaved dirty scene on clean idle exit (code 0); `ba_supervisor::parking::is_parked` reports true and restarting Blood `ba-daemon` on the same session restores the created object. |
| P-BH-2 | When Blood `ba-daemon` fails to bind `--socket` (path is an existing directory), it exits non-zero without consuming or deleting the session's parked checkpoint; a subsequent normal start on the same session still restores the dirty object. |
| P-BH-3 | Blood `ba-daemon` holds its session `LifeLock` for its entire lifetime and only releases it after joining the actor, writing `<runtime>/logs/<session>.diag.json` with `clean_exit: true`, and removing both the socket and the session record. |
| P-BH-4 | `ba_os_write_all` in `blood/ba-daemon/os_rt.c` obeys its deadline on a full `AF_UNIX` `socketpair` with no reader (returning `-1` in under 2000 ms for an 80 ms timeout), and a stalled client that never reads does not block a second client's `session.ping` or `BKU1` `0x0f` on a live Blood `ba-daemon`. |
| P-BH-5 | Slowloris clients sending partial prefaces (`"BK"`, `"BKU1"` plus partial header) do not head-of-line block fresh `BKU1` `0x0f` `SessionInfo` or `session.ping` clients, and a `BKU1` `0x0f` request queued behind a running `daemon.selftest` actor job streams at least one `0x81` heartbeat frame before its final reply. |
| P-BH-6 | Unauthenticated connect-and-close probes, `session.ping`, and `BKU1` `0x1f` `HostCaps` probes sent every 400 ms do not reset Blood `ba-daemon`'s `--idle-shutdown 2` timer; the daemon still exits cleanly before 6 s. |
| P-BH-7 | Removing a live Blood `ba-daemon`'s socket file or replacing it with a regular file causes the same daemon PID to rebind the socket and answer `session.ping` within 5 s. |
| P-BH-8 | `BKU1` `0x1f` `HostCaps` returns `0x9f` (20-byte body, `flags & 1 == 1`, `abi_tag != 0`) on Blood `ba-daemon` and `0x80` (`SESSION_ERROR`) on static Rust `ba-daemon`; Blood `ba run` against static Rust `ba-daemon` falls back to a legacy `ba_blood_entry` plugin (no `ba_blood_entry_direct`) and succeeds; direct plugins in `blood-cache/` with a wrong or missing `ba_blood_direct_abi_tag` are rejected with `BA_HOTLOAD_OTHER_BUILD` (status 100) without executing `ba_blood_entry_direct`. |
| P-BH-9 | Blood `ba program.run` matches Rust `ba program.run` exit codes and behavior for `inputs`, `args`, `post_render`, `--denoise false`, `--include_qa false`, `--include_qa true`, and `--json`, without rejecting or misparsing `--denoise false` as `true`. |
| P-BH-10 | `BKU1` `0x0f` `SessionInfo` reports the true `producer_generation` matching `session.info` (not `scene_revision` 0/1/2), remains unchanged across repeated reads (`session.info`, `scene.inspect`, `0x0f`), advances by 1 on `session.reset`, and takes a distinct non-trivial value when a new Blood `ba-daemon` starts. |
| P-BH-11 | Blood `ba-daemon` started with explicit `--token ""` rejects `BKU1` `0x0f` without `FLAG_TOKEN` or with `"wrong"` (`AUTH_ERROR`), accepts `FLAG_TOKEN` with `""` (`0x8f`), accepts Blood `ba --token "" session.ping`, and rejects Blood `ba session.ping` without `--token`; `BAKU_TOKEN=""` in the environment leaves auth disabled, matching Rust `ba-daemon`. |
| P-BH-12 | Blood `ba run` writes `.sdk-direct-hash` and `.verified-blood` atomically with no leftover `.tmp.*` files, regenerates `.sdk-direct-hash` when overwritten with a stale key, survives 4 concurrent `ba run` invocations against a fresh `blood-cache/` with zero errors or leftover `.tmp.*` files, and produces distinct `artifact_hash` values when an extension `[blood]` package moves `sub/a.blood` to `other/a.blood`. |
| P-BH-13 | Malformed `BKU1` frames with non-zero `id` (unknown opcodes `0x0b`/`0x7f`, `reserved = 1`, `flags = 3`, truncated `FLAG_TOKEN` prefix, truncated or trailing-byte `0x0f` body, and unauthenticated malformed frames on a token-protected daemon) produce byte-for-byte identical `0x80` error frames (`id == 0`, matching `code` and `"invalid baku.bin-rpc/1 frame"`) from Blood `ba-daemon` and Rust `ba-daemon`. |
| P-BH-14 | `blood/ba/dispatch_cmd.blood` performs no JSON array/string serialization and `blood/` plus `crates/ba-host-bridge/` contain no `std.json`, `serde_json`, or `json!`; Blood `ba bake`, `ba bake.cycles`, and `ba bake.snow` match Rust `ba` on `--sources`, `--high`, `--material-slots`, `--pass-filter`, `--no-pass-direct`, and `--selected-to-active`; `libba_ffi` exports `ba_scene_set_render_engine` matching `ba_ffi::BA_HOST_API` (slot 298) and `s.render_engine(...)` executes end to end via Blood `ba run` against Blood `ba-daemon`. |
| P-BD-15 | `crates/ba-daemon/src/host_bridge.rs` does not exist; `crates/ba-host-bridge/src/` exports zero `ba_bridge_daemon_*` symbols and at most 21 `extern "C"` functions matching `blood/ba_bridge/bridge.blood`; `crates/ba-host-bridge/Cargo.toml` has no `serde_json`; `blood/` and `crates/ba-host-bridge/` contain zero `serde_json`/`json!`/`std.json`; `libba_ffi` exports all `ba_eng_*`, `ba_farm_run`, `ba_cli_dispatch`, and `ba_scene_set_render_engine`, and zero `ba_bridge_daemon_*` symbols. |
| P-BD-16 | With 32 concurrent clients mixing 8 slow/partial-preface connections, 8 legacy `session.ping`, 8 `BKU1` `0x1f` `HostCaps`, and 8 `BKU1` `0x0f` `SessionInfo` alongside a blocking `daemon.selftest` scene-plane job, all fast control-plane calls finish in under 1500 ms without head-of-line blocking, all `0x0f` calls complete cleanly, and on Linux `/proc/<pid>/status` `Threads:` exceeds 2. |
| P-BD-17 | Blood `ba-daemon`'s background job queue executes queued `daemon.selftest` jobs in FIFO submission order, reports accurate `job.list` and `job.status`, streams live progress events on `job.wait` (`stream_progress: true`) to completion, cancels both queued and running jobs via `job.cancel`, and records `job_ended` for `ba wait --job`. |
| P-BD-18 | Blood `ba-daemon --park-on-idle --idle-shutdown 2 --no-gpu` preserves both a `.bsnow` (`BASIMSRC`) persisted simulation source and completed background job history across idle park and resume in a fresh daemon process. |
| P-BD-19 | Blood `ba-daemon` rejects wrong-token `BKU2` handshakes before server `Hello`, negotiates `ALL_LOCAL_CAPS` for valid tokens, delivers `Topic::Scene` snapshots, returns `Missing` for unauthorized `GetBlobs` hashes and verified `SCM_RIGHTS` `RegionFd` mappings for authorized mesh blobs above `inline_limit`, and keeps the daemon alive past `--idle-shutdown 2` while a `BKU2` subscriber stays attached before exiting cleanly on disconnect. |
| P-BD-20 | `BAKU_UNCLAIMED=2` expires and exits cleanly (removing the socket) when only probed with `session.ping`, stays alive once claimed by a real command, `SIGTERM` tears down cleanly (removing socket and session record, writing `diag.json` with `clean_exit: true`, releasing `LifeLock` last), and explicit `session.shutdown` after resuming a parked session leaves no stale parked checkpoint. |
| P-BD-21 | `BKU1` `AnimKeysEdit` claims a `BAKU_UNCLAIMED` lease (keeping the daemon alive past expiry), `BKU1` `SetFrame` returns a small monotonic 0-based `scene_revision` distinct from randomized `producer_generation`, and `BKU1` `PlaybackPack` 12-byte presence-tagged optional bounds (`frame_start`, `frame_end`, `include_skin`) decode cleanly. |
| P-BD-22 | Repeat `job.cancel` on already-cancelled queued or terminal running jobs reports `cancelled: false`, `daemon.selftest` preserves `job_name` and `total_frames`, `BJHB` v2 idle park/resume preserves `name`, `frames_done`, `total_frames`, `last_frame` (`frame`), and `queued`/`running` events, and non-streaming `job.wait` (`stream_progress: false`) emits keepalives under rapid progress events. |
| P-BD-23 | `BKU2` malformed `Action` arguments return a `Reply` error with code `INVALID_ARGS` while keeping the connection alive, `BKU2` `AnimKeysEdit` rejects unknown operations with `INVALID_OP`, and `BKU2` `PerfDump` returns a non-empty `.bperf` file path on disk. |
| P-BD-24 | `BKU1` `SetFrame` and `AnimKeysList` succeed while removed unwrapped framed `session_rpc` calls (`scene.set_frame`, `anim.keys.list` with `params.session`) are rejected with standard `Response`-enveloped `UNKNOWN_COMMAND` / `VALIDATION_ERROR`, `SIGTERM` cancels a long-running `daemon.selftest` job promptly and exits cleanly with `clean_exit: true` in `diag.json`, and `--socket` inside an existing `0755` user-owned directory leaves that directory `0755`. |
| P-BD-25 | `ba_os_shm_create_pair` in `blood/ba-daemon/os_rt.c` returns an `O_RDWR` writer fd and an `O_RDONLY` reader fd (both `FD_CLOEXEC`, exact requested size, `F_SEAL_SEAL \| F_SEAL_SHRINK \| F_SEAL_GROW` on Linux, working `pwrite`/`pread`, and `EBADF` on `pwrite` to the reader fd), and continuous `BKU1` `Watch` delivers strictly monotonic incremental `Cursor` revisions across edits and reports `removed` when an object is deleted. |
| P-BD-26 | On Blood `ba-daemon`, `BKU1` `0x1b` `ProgramRun` (mode `1` inline `code`) returns `0x9b` with a 64-hex `artifact_hash` and `cache_hit` (`false` then `true`), claims a `BAKU_UNCLAIMED=2` session lease, and returns `0x80` `BLOOD_COMPILE_ERROR` on invalid Blood code, while `BKU1` `0x1f` `HostCaps` returns `0x9f` (20-byte body, `flags & 1 == 1`, `abi_tag != 0`) with zero opcode collision. |
| P-BD-27 | Plain Blood `ba run` against a static Rust ephemeral `ba-daemon` (`BAKU_DAEMON_BIN`, no `--session`/`--socket`, `LD_LIBRARY_PATH`/`DYLD_LIBRARY_PATH` unset) exits 0 with `ok: true`, `engine: "ba-daemon"`, a `run-*` `session`, and zero leaked `run-*` sessions/sockets/locks; Blood `ba --socket <sock> --token <tok> run` with a separate client `BAKU_RUNTIME_DIR` exits 0 and creates the object; `BJHB` idle park/resume restores the updated `session.status` `entities` count and continues `daemon.selftest` job ID suffixes at `>= 3` after two pre-park jobs; and `BKU1` `0x1b` `ProgramRun` invalidates a live `BKU1` `Watch` observer so a subsequent frame delivers the newly created object. |
| P-BD-28 | On both pure-Blood and Rust `ba-daemon`, opening a `.blend` with 1-keyframe camera `location`/`rotation_euler` fcurves and calling `anim.keys.list` (via `ba` CLI and persistent-socket RPC) returns a `Response`-enveloped `baku.anim-timeline/1` reply with the `Camera` track and keeps the socket open, unknown params (including removed `params.session`) return `VALIDATION_ERROR`, removed framed `scene.set_frame` returns `UNKNOWN_COMMAND`, `BKU1` `Call::AnimKeysList` returns the same `Camera` track, and the daemon stays alive and responsive with the same PID. |
