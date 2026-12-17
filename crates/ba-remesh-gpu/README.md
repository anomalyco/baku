# Mesh processing

```sh
ba mesh remesh --object Sculpt --voxel_size_mm 1 --mode dual_contour
ba mesh boolean --a Body --b Cutter --op smooth_difference --voxel_size_mm 1 --smooth_radius_mm 2
ba mesh decimate --object Sculpt --target_tris 20000
```

The equivalent script calls are `ba.mesh.remesh`, `ba.mesh.boolean` and
`ba.mesh.decimate`. Use `ba describe mesh.remesh --full` etc. for the contracts.
These commands edit base mesh data. Boolean writes **a**, including for an
empty result, and leaves **b** in the scene. Distances use world millimetres,
including scene unit scale. Only material indices and the active UV layer are
transferred. Other custom attributes are discarded. Work on a single-user
mesh without shape keys.

## Implementation and limits

- CPU: transform, validate, partition triangles into threaded BVHs, and mark
  8³ bricks by triangle/box overlap. Expand by the maximum smooth displacement
  (`radius / 4`). Reject out-of-budget plans before GPU buffer allocation.
- GPU: one 64-thread group samples each brick and its positive halo at integer
  grid coordinates. Four storage bindings hold nodes, triangles, brick origins
  and compacted output. Closed oriented meshes use signed ray crossings. Open
  edge chains use a full solid-angle sum in f32, much slower on large inputs.
  Inconsistent orientation and sub-voxel detail can change the sampled solid.
- SDF union, difference and intersection use `min(a,b)`, `max(a,-b)` and
  `max(a,b)`. Smooth union and difference use polynomial blending. These are
  sampled operations, not exact mesh arrangements. Use a pitch finer than the
  thinnest feature. A voxel grid can miss an entire thin component.
- Surface Nets uses crossing centroids. Dual contouring solves a regularized
  3×3 least-squares system biased toward that centroid, then clamps inside the
  cell. `preserve_sharp=false` uses Surface Nets. A workgroup prefix scan
  compacts cells; the host sorts their IDs for deterministic stitching and
  chooses the shorter quad diagonal. Ambiguous vertex links trigger shifted
  grids, then a conforming tetrahedral split using GPU signs and interpolated
  source distances. Invalid topology is rejected. Paired directed edges,
  finite nondegenerate faces, single vertex fans and signed volume are checked;
  this does not constitute a global triangle self-intersection test.
- `adaptivity` simplifies before nearest-face attribute projection. UVs use a
  shared nearest-triangle sample per output vertex. At a detected chart or
  operand discontinuity, the face uses its own side of the seam. A triangle
  spanning multiple UV islands cannot reproduce all of them exactly.
- QEM runs on CPU with Rayon, ordered independent batches, link and normal
  checks, and accumulated plane quadrics. Material discontinuities, UV seams,
  sharp dihedrals and borders can limit reduction. Explicit targets must be
  reachable: fixed boundaries allow removing two triangles per collapse,
  and closed surfaces always have even triangle counts. Ratio requests round
  to legal parity.

## Reproduce

```sh
cargo test --locked -p ba-remesh-gpu
cargo test --locked -p ba-remesh-gpu --test surfaces -- --ignored --nocapture
cargo test --locked -p ba-commands --features script --test integration -- mesh_remesh:: --ignored --test-threads=1
cargo test --locked --manifest-path tear/Cargo.toml --test pbt_remesh_gpu -- --test-threads=1
cargo run --locked --release -p ba-remesh-gpu --example bench
```

Set `BA_REMESH_OBJ_DIR` to export the deterministic inputs and outputs, or
append `-- --inputs-only` for source OBJs. `BA_REMESH_REPEAT` defaults to 3.
Windows: select `WGPU_DX12_COMPILER=fxc` or `dxc` and put the Windows SDK
x64 compiler directory on PATH for DXC.

Measured milliseconds, median of three, on shared hosts. Columns compare
Blender 5.3 via Baku, initial Rust implementation, then bounded attribute
lookup, tighter brick coverage, scan compaction and batched QEM improvements.
Blender timings cover the native voxel remesh operator or modifier application.
Rust timings cover the mesh API including preprocessing, compute, readback,
validation and attributes, excluding device creation and Blender scene I/O.

| Case | Apple M4 · CPU / P1 / P2 | Ryzen 9950X3D + RTX 5090 · CPU / P1 / P2 |
|---|---:|---:|
| 200k sculpt, 2 mm | 551 / 787 / 121 | 290 / 303 / 238 |
| 200k sculpt, 1 mm | 899 / 4085 / 229 | 250 / 756 / 220 |
| 2 × 100k gears, Exact vs 1 mm union | 1675 / 2563 / 247 | 1232 / 720 / 126 |
| 1 mm smooth union, 2 mm radius | — / 2496 / 283 | — / 609 / 147 |
| 200k → 20k, CPU decimation | 2761 / 1753 / 284 | 2717 / 1237 / 776 |

The 1 mm dual contour sculpt had 129,624 triangles, 0.0046% absolute
volume error and 0.00236 voxels symmetric mean vertex-to-surface distance.
The 2 mm result had 32,424 triangles, 0.0184% error and 0.00441 voxels
or less. These are fixture measurements, not universal error bounds.

