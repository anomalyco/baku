# Saved-frame parity: Track 4

## Export one frame

With `ba` on the path, use an explicit read-only native session for an
evaluated export of a `.blend` file:

```sh
ba --native-strict --session model session.open --json '{"path":"model.blend","read_only":true}'
ba --native-strict --session model export.glb --path model.glb
ba --native-strict --session model session.shutdown
```

Opening pins a BSG1 descriptor and the ordered slabs it references in
`scene.bin`. Each export checks the descriptor, lengths, slab hashes and
graph before rebuilding the scene. It can run after the source and its
libraries are removed. A pinned session accepts info, ping, export, reset,
reopen and shutdown. Editing requires a new editable document. This is a
saved-frame export; it does not export action tracks or skin controllers.

`ba_core::glb::write` takes an evaluated `Scene`. Mesh nodes bake their
world transform and map Blender coordinates to `[x, z, -y]`. Winding is
reversed once for reflected instances. Normals use the inverse transpose.
The exporter splits material primitives, splits vertices on corner-normal
and UV discontinuities, flips V, and emits constant PBR factors and direct
base-color images, linked alpha, and HDR emission. Cameras and punctual lights are exported; area lights
retain a transform node. Arbitrary shader DAGs, non-mesh geometry, and
Blender metadata do not have a lossless mapping here. Use the matching
Cycles worker for the updated emitter-shape and entity flags and JPEG
staging. JPEGs stay compressed in the scene and are decoded for validation
when the worker stages the image. The exporter
excludes synthetic emitters and singular-transform proxies. Like the stock
full-scene export, it includes authored meshes hidden from rendering,
including both cutter objects in the stacked-modifier scene.

## Differential

Use the [source revision](https://github.com/anomalyco/baku/commit/bc45c57a679fa2e1e7da89125ae0111d38d9ab6b)
with its matching worker. The baseline is
[`cfa0a35d`](https://github.com/anomalyco/baku/commit/cfa0a35d80a20cb8a0f86bbd97f9692de04305c7).
The [Tear properties](../tear/PROPERTIES.md) exercise all four new paths
with `cargo test --release --locked -p ba-core --test pbt_parity_track4`.

Both native builds were run on Linux against the same 59 inputs and stock
Blender **5.3.1 `6dba84d904e6`** goldens. Input hashes were checked against
the stock runs. The [corpus manifest](../tools/parity-corpus-manifest.json)
describes the fixtures. Settings: OptiX, 512 × 512, 8 samples, seed 42,
denoising and adaptive sampling off. The native comparison used the same
probe and scoring rules as PR #409 (`probe.rs` SHA-256 prefix `3b055009d27f`,
`run.py` `720eaf96424e`, `measure.py` `93fa426c1dce`, `score.py`
`b0e283638b90`, `gaps.py` `2446aaee8e93`).

Geometry requires membership, vertex and triangle counts, ordered world-space
positions, bounds and posed bone matrices within 1e-4. The original probe
separately solves rigs on GPU and substitutes successful skin positions.
A supplemental check reads BSG1 directly and excludes bone matrices.
Stock geometry uses the viewport depsgraph; native import uses render flags
and render subdivision levels. The comparison intentionally preserves that
difference. Linear and AgX each use the worse of RGB and alpha PSNR with
unit peak. A larger PSNR is not an independent higher-fidelity verdict.

For a reproduction in a separate copy of the Linux corpus harness, keep
`blends/` and `golden/` fixed, use an empty `native/` for **each** revision,
and rebuild the probe and matching worker before scoring. In the Track 3
harness the commands are:

```sh
export CARGO_BUILD_JOBS=4 JOBS=4
bash rebuild.sh "$BAKU_CHECKOUT"
bash score-all.sh
```

The harness and licensed inputs are external to this checkout. A previous
`native/<id>/run.json` makes the runner skip that input; the two runs
must not reuse those files. Validator and bounds checks below are
supplemental and do not change the full-scene byte comparison.

| Check (59 scenes) | `cfa0a35d` | Track 4 |
|---|---:|---:|
| BSG1 import | 59 | 59 |
| Geometry + rig | 35 | 40 |
| Direct BSG1 positions and topology, excluding bones | 35 | 40 |
| Completed image pairs | 59 | 59 |
| Linear ≥60 dB | 7 | 14 |
| AgX ≥60 dB | 6 | 18 |
| Both ≥60 dB | 6 | 14 |
| Full native session export without fallback | 0 | 59 |
| GLB exactly equal to stock bytes | 0 | 0 |
| Independently verified HIGHER_FIDELITY_IMPROVEMENT | 0 | 0 |
| Median stock/native render time ratio | 1.40× | 1.49× |
| Median peak RSS saved vs stock | 26.4% | 26.5% |

The baseline could write a single mesh projection after `session.open`
failed. That output is excluded from the native session export count.
Khronos glTF Validator 2.0.0-dev.3.10 found zero errors across the 59
new files. Against `oracle.glb`, 36 matched POSITION counts,
37 matched triangle counts, 42 matched mesh counts, and
44 matched material counts. Nodes and primitives can be partitioned
differently. A supplemental POSITION scan of default scene nodes matched
39 world AABBs (absolute tolerance 1e-4 plus 1e-6 relative;
no skinning, morphs or GPU instancing in that scan). Count and bounds
agreement do not imply geometry or material equivalence. The corpus
classifies every scene as a gap because exact GLB bytes are required.

Counting the default scene's **drawn mesh nodes**, rather than unique
primitive arrays, changes the result. 45 scenes match mesh-instance counts,
37 match drawn POSITION counts, 39 match drawn triangle counts, and 44
match the number of used materials. 27 match all four counts and bounds
together. This is a summary check, not an equality test for topology,
UVs or material graphs. For example, Blender shares a mesh in the mirrored
instance control; the baked native GLB stores two. Both draw two objects,
48 vertices and 24 triangles with one material.

Of those 27 cases, 20 also matched every static world-space triangle,
including winding. This supplemental check resolves node transforms,
corrects reflections by determinant and matches triangle corners up to
cyclic rotation, consuming each reference triangle once (1e-4 absolute
per coordinate). Six did not match; one contained skinning or morph
targets outside this check. These results do not establish equivalent
shader, UV or normal output.

No previous geometry or PSNR threshold pass was lost. The three legacy
files, curved B-Bone and cross-armature copy cases gained geometry.
Extraneous mesh instances fell from 1271 to 0.
Median linear / AgX PSNR across the 15 shader fixtures changed from
27.94 / 36.53 to 55.86 / 66.48 dB.
All new threshold passes were in tier B (Blender-authored fixtures).
None of the ten official scenes or two studio scenes cleared the full
geometry or either 60 dB threshold. Individual scores did regress: 10 linear and 5 AgX,
with largest drops on `a_classroom` (-11.74 dB linear)
and `a_victor` (-1.72 dB AgX).

The speed ratio compares the stock render call with fresh worker startup
through image delivery. Peak RSS uses sampled process trees across the
whole job, including export. Import time medians were 4.83 →
4.87 ms. These shared-host timings are descriptive, not a
controlled guarantee of lower cost on every scene.

The median of the paired native head/base ratios was 0.943× for import,
0.908× for worker time and 0.997× for peak RSS. Some scenes use more
memory than the baseline: the largest proportional increase was `a_victor`
(1511 → 3582 MB). The baseline did not load the new JPEG textures.
Keeping JPEGs compressed through BSG1 reduced the cost relative to an
intermediate PNG-transcoding implementation, but did not eliminate the
additional memory for decoded pixels.

## Remaining differences

The classifier assigns 12 failures to modifier stacks and seven to
rigs. Those labels represent the first failing check, not exhaustive
diagnoses. Three originally stack-labeled legacy files now pass; the
BMW and Fishy Cat cases moved into that bucket after clearing earlier
bind and membership failures. The other two newly passing geometry
cases were classified as rig binding and vertex deviation respectively.
Remaining examples include arbitrary geometry-node groups,
complex bevel junctions, viewport versus render stacks, three-link IK
and linked rig targets. The probe's independent solve cannot resolve a
file-relative library from an in-memory `Blend` alone. The native importer
does resolve the linked body but its max vertex error is still about
2.25e-4. Render gaps include motion samples, non-mesh objects, UDIMs,
linked world lighting and shader graphs. Boolean inputs must be bounded,
outward-facing closed solids. The Rust manifold solver does not promise
Blender's exact topology or coplanar tie-breaking.

One measured settings mismatch: stock Classroom has direct / indirect
sample clamps 5.5 / 3, eight maximum bounces and the light tree off.
Victor has clamps 15 / 3 and two maximum bounces. The standalone worker
uses a common integrator configuration with 12 maximum bounces. This
difference alone has not been isolated as the cause of either regression.

## Per-scene results

The last column counts triangles over exported mesh primitives, not
instances. The before / after values use the same frame and resolution.

| Scene | Geometry + rig | Linear dB | AgX dB | GLB triangles (stock / native) |
|---|---|---:|---:|---:|
| `a_bmw27` | gap → gap | -8.13 → -8.58 | 8.02 → 6.57 | 405922 / 424184 |
| `a_classroom` | gap → gap | 7.89 → -3.85 | 8.71 → 11.77 | 1068648 / 346118 |
| `a_fishy_cat` | gap → gap | 5.06 → 4.79 | 8.74 → 8.53 | 939556 / 343264 |
| `a_italian_flat` | gap → gap | 7.00 → 7.46 | 10.02 → 10.35 | 3194905 / 11755708 |
| `a_junkshop` | gap → gap | -2.93 → -2.96 | 7.28 → 7.31 | 5774198 / 4198958 |
| `a_koro` | gap → gap | 0.75 → 0.75 | 0.75 → 0.75 | 26329 / 27289 |
| `a_lone_monk` | gap → gap | -6.27 → -3.82 | 10.04 → 11.69 | 1742831 / 719659 |
| `a_monster_under_the_bed` | gap → gap | 3.70 → 3.96 | 8.52 → 8.85 | 1586448 / 1342004 |
| `a_nishita_sky` | gap → gap | -45.07 → -45.07 | 6.82 → 6.82 | 3708494 / 3695994 |
| `a_victor` | gap → gap | 3.09 → 3.00 | 13.48 → 11.76 | 2360822 / 1469397 |
| `b_control_instance` | pass → pass | 62.56 → 111.98 | 57.94 → 89.93 | 12 / 24 |
| `b_control_raw` | pass → pass | 81.70 → 89.64 | 74.64 → 85.88 | 12 / 12 |
| `b_control_zstd` | pass → pass | 81.70 → 89.64 | 74.64 → 85.88 | 12 / 12 |
| `b_history_apply_scale` | pass → pass | 82.89 → 118.25 | 74.30 → 90.46 | 12 / 12 |
| `b_history_edit_mirror` | pass → pass | 82.88 → 111.58 | 74.23 → 88.22 | 12 / 12 |
| `b_history_hsv_far` | pass → pass | 84.97 → 116.03 | 74.77 → 90.19 | 12 / 12 |
| `b_history_targetless_ik` | pass → pass | 84.84 → 115.54 | 75.77 → 90.65 | 12 / 12 |
| `b_legacy_293` | gap → pass | -9.59 → -9.61 | 16.73 → 16.70 | 6856 / 4456 |
| `b_legacy_360` | gap → pass | 20.08 → 20.13 | 24.13 → 23.96 | 7960 / 5576 |
| `b_legacy_420` | gap → pass | 20.16 → 23.50 | 27.08 → 28.55 | 7304 / 5576 |
| `b_mesh_area_spot_sun` | pass → pass | 30.76 → 52.07 | 39.38 → 60.86 | 6790 / 6790 |
| `b_mesh_degenerate_uv` | gap → gap | 22.42 → 22.93 | 29.60 → 30.12 | 4904 / 5000 |
| `b_mesh_dof_camera` | pass → pass | 22.58 → 28.89 | 33.58 → 36.17 | 18676 / 18676 |
| `b_mesh_geo_nodes` | gap → gap | 3.20 → 3.16 | 13.63 → 13.63 | 40212 / 288 |
| `b_mesh_hair_curves` | pass → pass | 18.61 → 18.72 | 24.05 → 24.12 | 6640 / 6640 |
| `b_mesh_material_slots` | pass → pass | 37.22 → 53.58 | 38.46 → 57.96 | 3164 / 3272 |
| `b_mesh_motion_blur` | pass → pass | 17.56 → 16.97 | 31.25 → 32.41 | 4668 / 4668 |
| `b_mesh_negative_scale` | gap → gap | 18.24 → 22.06 | 28.89 → 32.97 | 3718 / 3710 |
| `b_mesh_ngons_normals` | gap → gap | 12.29 → 12.60 | 30.19 → 32.51 | 3942 / 3790 |
| `b_mesh_openvdb_smoke` | pass → pass | 10.07 → 10.07 | 13.49 → 13.50 | 1956 / 1956 |
| `b_mesh_ortho_camera` | pass → pass | 31.81 → 55.98 | 37.58 → 63.21 | 4618 / 4618 |
| `b_mesh_stacked_modifiers` | gap → gap | 18.56 → 23.54 | 24.85 → 37.22 | 6464 / 8308 |
| `b_rig_bbone` | gap → pass | 22.92 → 25.33 | 36.15 → 40.63 | 3312 / 3312 |
| `b_rig_child_of` | pass → pass | 25.18 → 28.77 | 37.58 → 42.42 | 2020 / 2020 |
| `b_rig_copy` | gap → pass | 18.84 → 27.34 | 30.64 → 40.09 | 15380 / 15380 |
| `b_rig_damped_track` | pass → pass | 24.68 → 27.42 | 35.64 → 40.43 | 9376 / 9376 |
| `b_rig_ik` | gap → gap | 10.42 → 10.46 | 22.80 → 22.91 | 7284 / 7284 |
| `b_rig_limit` | pass → pass | 21.83 → 23.19 | 33.46 → 35.77 | 7684 / 7684 |
| `b_rig_linked` | gap → gap | 14.46 → 14.67 | 26.05 → 26.36 | 7880 / 7880 |
| `b_rig_master` | pass → pass | 26.42 → 33.47 | 36.48 → 42.92 | 7656 / 7656 |
| `b_rig_shapes` | pass → pass | 22.70 → 24.39 | 31.33 → 32.27 | 7284 / 7284 |
| `b_rig_slots` | pass → pass | 22.79 → 24.01 | 33.70 → 35.66 | 9172 / 9172 |
| `b_shader_bump_normal_map` | pass → pass | 28.85 → 55.86 | 36.74 → 63.06 | 5294 / 5294 |
| `b_shader_emission_hdri` | pass → pass | 35.97 → 35.98 | 33.78 → 33.78 | 5294 / 5294 |
| `b_shader_glass_shadows` | pass → pass | 20.04 → 47.43 | 37.27 → 55.21 | 2258 / 2258 |
| `b_shader_groups_muted_reroutes` | pass → pass | 28.96 → 70.63 | 34.48 → 74.05 | 5294 / 5294 |
| `b_shader_hsv_hsl_bspline` | pass → pass | 23.79 → 55.46 | 36.53 → 68.44 | 5294 / 5294 |
| `b_shader_hsv_hsl_constant` | pass → pass | 27.94 → 67.82 | 36.99 → 72.81 | 5294 / 5294 |
| `b_shader_image_packed_relative` | pass → pass | 32.59 → 69.80 | 36.49 → 72.73 | 5294 / 5294 |
| `b_shader_image_udim` | pass → pass | 18.57 → 18.58 | 24.25 → 24.38 | 2236 / 2236 |
| `b_shader_inputs_attributes` | pass → pass | 23.50 → 39.04 | 37.26 → 53.00 | 5614 / 5614 |
| `b_shader_mapping_textures` | pass → pass | 28.33 → 67.00 | 36.12 → 70.79 | 5294 / 5294 |
| `b_shader_mix_rgb_float_vector` | pass → pass | 26.36 → 70.00 | 37.01 → 72.21 | 5294 / 5294 |
| `b_shader_multi_bsdf_mix` | pass → pass | 20.00 → 60.80 | 35.07 → 69.75 | 5614 / 5614 |
| `b_shader_noise_voronoi` | pass → pass | 29.81 → 66.06 | 37.43 → 66.48 | 5614 / 5614 |
| `b_shader_principled_layers` | pass → pass | 14.59 → 17.78 | 26.08 → 27.61 | 5306 / 5306 |
| `b_shader_wave_brick_checker` | pass → pass | 30.10 → 49.62 | 38.29 → 53.29 | 5306 / 5306 |
| `c_01` | gap → gap | -1.86 → 5.28 | 13.40 → 13.91 | 5330726 / 2493586 |
| `c_02` | gap → gap | 11.46 → 11.41 | 20.07 → 21.05 | 2280882 / 468907 |
