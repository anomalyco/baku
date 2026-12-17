# Triangle buffers and evaluated mesh regression

```sh
ba mesh from_buffers --name A --positions '[0,0,0,1,0,0,0,1,0]'
ba mesh.from_buffers --name B --positions '[0,0,0.005,1,0,0.005,0,1,0.005]'
ba mesh compare --a A --b B --frames '[1,20]' --heatmap_out changes.png
```

For generated meshes keep the data in Code Mode:

```js
const r = await ba.mesh.from_buffers({
  name: "Rig", positions, indices, normals, up_axis: "Y",
  uvs: { UVMap: texcoords }, colors,
  attributes: { regionId, jointWeights, jointIndices,
    panel: { data: panelIds, domain: "FACE", type: "INT" } }
})
return await ba.mesh.compare({
  a: "Reference", b: r.object, regions: "auto", resolution: 512,
  views: [{ location: [0,-4,0], target: [0,0,0], fov_v: 45 }],
  heatmap_out: "qa/changes.png" // supply a script root for file output
})
```

`ba describe mesh.from_buffers --full` and `ba describe mesh.compare --full`
list the options. Both are available through `ba_exec` as well.

## Contracts

* Positions and normals are XYZ. The Y-up basis maps X→X, Y→Z, Z→−Y.
  Its columns are orthonormal and X × Z = −Y, so determinant +1 preserves
  dot products, normal lengths and orientation. Supply unit normals for shading.
  Indices are triangle triples. Omit them for consecutive triples of points.
* Float colors are linear; byte RGB(A) channels divide by 255, with alpha
  defaulting to 1. UV map values are per point; each loop reads its own index.
  Bare float attributes infer widths 1–4 as FLOAT, FLOAT2, FLOAT_VECTOR,
  FLOAT_COLOR. Explicit QUATERNION is Blender order (w,x,y,z). Integer vectors
  use numbered scalar INT attributes, e.g. `jointIndices_0` through `_3`.
* Validate before creating Blender IDs. Populate an unlinked mesh object and
  publish by linking it or swapping the local object's mesh pointer after all
  columns succeed. Replacement preserves the object, its animation and existing
  collection links. A named material or collection must already exist.
* `a_to_b_mm` samples A's surface vertices against B's evaluated world-space
  triangles, and conversely for `b_to_a_mm`. Loose vertices are excluded.
  The symmetric distribution pools both sets. The summary pools frames, with
  nearest-rank quantiles. Scene units convert the distances to mm. These are
  **not** tracking distances between vertices sharing an index. A plane moved
  along its normal by d has distance |d| everywhere, but tangential translation
  can leave a point on the other surface. The test suite checks both the
  normal case and a separate exhaustive point/triangle projection oracle.
* `per_region` groups baseline samples. Automatic labels use scalar POINT or
  FACE `regionId`, then dominant positive vertex-group weights, then material
  slot names. A list selects labels; `none` disables the work. A triangle's
  majority point label owns it for pair clearance; three-way ties have no
  owner. Surface distances still include every triangle. Compare pairs present
  in both meshes. A gap event crosses from ≤ threshold to > threshold;
  a crossing is a new intersection under `spatial.clearance` semantics.
* A corresponding incident triangle supplies an upper bound, never a forced
  match. A BVH subtree is pruned only if its box cannot improve that bound.
  Region BVHs replace a full index only when their disjoint triangle sets
  cover the entire mesh. Otherwise the full mesh is indexed separately.
* Views use camera-space clipping and double-sided pixel-center coverage.
  Camera matrices are column-major. `ortho_scale` specifies full view height
  instead of `fov_v`. Default views jointly fit both objects at each frame.
  Contours are foreground pixels adjacent to background on a four-neighbor
  grid. The two 1D lower-envelope passes minimize squared x and y offsets
  exactly, then take square roots at opposite-contour pixels in both directions.
  Each parabola enters and leaves the envelope at most once: O(width × height).
  For a translated square the **maximum**, not necessarily the mean, is the
  pixel shift. Two empty masks have IoU 1; if just one is empty the contour
  metric is null. Summary IoU weights each mask by its union pixel count.
  PNG columns are views, rows are frames: green overlap, cyan removed, red added.

## Reproduction

```sh
cargo run --release -p ba-commands --features script --example mesh_buffers \
  --config 'profile.release.package.ba-commands.codegen-units=16'
cargo test --manifest-path tear/Cargo.toml --test pbt_mesh_buffers
cargo test -p ba-commands --features script --lib spatial::compare
cargo test -p ba-commands --features script --test integration mesh_buffers::
```

One warmup, median of seven measured iterations. Two closed tessellated
tori (100,000 vertices, 200,000 triangles total) with Y-up Float32 positions,
normals, UVs, RGBA, Int32 region IDs and four joint weights. Compare two
100,000-triangle variants with a sinusoidal pose change and a new 5 mm
separation, including three 512² views, clearance, contour transforms and
PNG publication. Times measure native handlers and the Blender OBJ operator,
excluding fixture generation, VM startup, scene reset and writing the OBJ.
The prewritten OBJ has matching positions, normals, UVs and indices; it does
not carry custom attributes. The benchmark asserts import counts and the
new gap, and hashes all comparison metrics and PNG bytes (excluding path and
elapsed time).

### M5 measurements

Three release binaries, replayed back-to-back on a shared MacBook M5. All
times below are medians in ms. The OBJ control varies with machine load;
ratios are observed wall-clock ratios, not isolated CPU costs.

| Stage | from_buffers | wm.obj_import | OBJ / buffers | compare |
| --- | ---: | ---: | ---: | ---: |
| R1: owned columns, serial queries, edge reference | 12.510542 | 127.972625 | 10.23× | 317.761125 |
| R2: borrowed columns, parallel queries | 7.903250 | 105.944667 | 13.41× | 138.926083 |
| R3: packed UV/XYZ writes, partition reuse, nearest hints, row edges and reusable EDT scratch | 4.544125 | 72.601375 | 15.98× | 80.248458 |

During development the original per-stage medians (buffers / OBJ / compare)
were 13.457 / 140.592 / 269.888, 12.201 / 149.290 / 179.997 and
7.964 / 86.882 / 116.723 ms. The three replay binaries produced the same
BLAKE3 for all 24 comparison receipts + PNGs:
`100cf4299c952e3545a29124f8627fce3bf8d5cc61b6510214ebe9a058a0f0ee`.
