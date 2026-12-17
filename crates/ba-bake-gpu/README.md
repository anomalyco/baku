# GPU mesh maps

`ba bake.maps --low Game --high Sculpt --directory maps --maps '["normal","ao","height"]'`
writes `maps/normal.png`, `maps/ao.png` and `maps/height.png`. The same command in
a script with a writable root:

```js
const { paths, metrics } = await ba.bake.maps({
  low: "Game", high: "Sculpt", resolution: 4096, directory: "maps",
  maps: ["normal", "ao", "curvature", "thickness", "height"],
  cage_extrusion: 0.1, max_ray_distance: 0.1, ao_samples: 16, pack: true
});
```

`ba describe bake.maps --full` lists all nine maps and settings. `pack` also
loads new Non-Color images and embeds their bytes in the scene. The command
stages all encodes before replacing files and uses the script rollback journal.

## Geometry and conventions

- One square [0,1] UV tile on the evaluated low mesh, render UV layer preferred.
  Overlap uses the first covering triangle in mesh order. A conservative fallback
  checks the texel square when none of the 1/2/4 sample positions hits a triangle.
  Leave room between islands for the requested margin and mip chain.
- Omit `high` for self-baking. Otherwise transform evaluated meshes to low-local
  space, project from the smoothed extruded cage towards the low surface and
  continue up to `max_ray_distance` **behind** it. A named `cage` replaces
  extrusion and requires matching triangulated topology and winding.
  The nearest intersection wins. Check `metrics.covered` before padding.
- Tangents use the Rust MikkTSpace implementation on split corners. Normal and
  bent-normal outputs use an orthonormalized tangent frame; set `directx:true`
  for −Y. `object_normal` uses low-local axes. V is up; PNG/EXR row zero is top.
- AO is the visible fraction of a cosine-weighted hemisphere. Bent normals use
  those same visible directions. Thickness is the first opposite-normal hit
  divided by `ao_distance`, zero on a miss. Curvature uses signed one-ring
  normal variation, flat at 0.5; the response depends on source tessellation.
- Height is signed along the projection axis. EXR stores it in low-local units;
  PNG remaps ±max(extrusion, rear reach) to [0,1] and clamps. Material indices
  occupy RGB, low byte first. Vertex colors are linear RGB; missing colors
  default to white. All outputs are RGB data without a display transform.

## Implementation and measurement

One CPU binned-SAH build produces depth-first BVH2 nodes with skip links. One
GPU workgroup per nonempty 8×8 UV bin shares its projections across the map set.
The traversal uses seven storage buffers and no variable-depth local stack.
Large results are read back in bounded batches. The nearest-seed field uses
horizontal jump flooding followed by a bounded exact vertical minimum, avoiding
the lost sites of ordinary 2D jump flooding. The encoders gather from this
field in parallel. The input limit is 650,000 triangles per mesh and fewer than
16 million triangle/tile references.

```sh
cargo test --release -p ba-bake-gpu --test analytic -- --ignored --nocapture
cargo test --manifest-path tear/Cargo.toml --test pbt_bake_gpu
cargo build --release -p ba-bake-gpu --example sculpt
# Run the example in an empty output directory.
mkdir -p target/map-bench
(cd target/map-bench && OBJ=1 ../release/examples/sculpt)
```

The example generates 200,000 and 5,000 triangles, then measures a five-map bake
at 1024, 2048 and 4096. `BENT=1` adds a sixth output. `gpu_ms` covers the fused UV
raster and trace dispatches, `padding_ms` the separate seed passes, and
`readback_ms` the host copies after waiting. Timestamp support is optional.
Wall time includes initialization, transfers, waits and image encoding, but
not fixture generation, Blender extraction or loading images into Blender.
