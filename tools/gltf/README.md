# glTF differential tests

Run the [stock Blender and Khronos suites](upstream/README.md) for the full
parity gate. The local regression scenes below cover a smaller set of cases.

`cargo test -p ba-commands --features script --test gltf` exercises the native
handler in process, without a GPU or a running daemon. It builds each scene
with Psychoscript and writes GLB and separate glTF, both plain and compressed.
It then imports all 42 outputs through `asset.import`, `asset.load` or
`bpy.ops.import_scene.gltf` and re-exports to GLB. It also checks that malformed
inputs leave the pre-existing scene usable.

For the differential run use a Blender library with the 5.3 glTF add-on.
From the repository root:

```sh
export BA_GLTF_TEST_DIR="$(mktemp -d)"
npm install --prefix "$BA_GLTF_TEST_DIR" --ignore-scripts --no-audit --no-fund \
  gltf-validator@2.0.0-dev.3.10 meshoptimizer@1.3.0 draco3d@1.5.9 fast-png@6.4.0
BA_GLTF_REPS=11 cargo test -p ba-commands --features script --test gltf -- --nocapture
NODE_PATH="$BA_GLTF_TEST_DIR/node_modules" node tools/gltf/validate.cjs "$BA_GLTF_TEST_DIR"
```

The test calls the stock operator directly for the oracle, with cameras,
lights and tangents enabled. Each pair uses the same live scene. Times in ms
cover the export call through file close. The GLB runs alternate which writer
goes first. Discard the first pair for warm comparisons. The separate glTF
runs, compressed exports and selected frame range are correctness checks.

The validator checks 100 files, including sidecar resources: 15 reference pairs,
28 compressed outputs and 42 native roundtrips. The comparison
resolves accessor and image references, canonicalizes oriented triangles,
compares SHA-256 hashes at four decimal places, and checks numeric values,
accessor counts, hierarchy, materials, decoded PNGs, inverse binds and sampled
animation. A non-root skinned mesh triggers the same warning in both writers.

Khronos reports both compression extensions as unsupported, so the test also
decodes the streams using the upstream JavaScript/WASM readers. Meshopt is
checked against the full uncompressed geometry. Draco uses quantization;
check the decoded faces and positions against the source within tolerance,
including point order when morph targets are present.
