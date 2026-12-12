# FBX differential, round-trip & Blender corpus tests

`cargo test -p ba-commands --features script --test fbx` exercises the native
Rust FBX exporter (`ufbx-write` FFI over shared scene extraction in
`asset::scene`) in process, without a GPU or a running daemon.

## Baku scenes & timings

The integration test builds each scene with Psychoscript (`tools/gltf/*.js` plus
`tools/fbx/extras.js`) and exports with both `asset.export` (native Rust) and
Blender's stock `EXPORT_SCENE_OT_fbx` operator on the same live scene.

Each exported pair is verified two ways:
1. Direct `ufbx` read: binary version 7400, Blender-compatible creator, node
   hierarchy and world transforms, polygons, vertices, normals, UV sets, vertex
   colors, tangents/binormals, per-face materials, Blender Phong PBR values,
   cameras, lights, skinning, blend shapes, and mid-animation evaluation via
   `ufbx::evaluate_scene`.
2. Round-trip through Blender's native C++ FBX importer (`WM_OT_fbx_import`),
   comparing canonical scene dumps between the native and Python exports.

Warm median timings (alternating order, discarding the first pair):

```sh
BA_FBX_REPS=11 cargo test -p ba-commands --features script --test fbx fbx_scenes_roundtrip_and_parity -- --nocapture
```

## Adopted Blender 5.3 FBX corpus

When pointed at Blender 5.3's `tests/files/io_tests/fbx` directory, the
`blender_fbx_corpus_adoption` test runs every fixture (honoring `<stem>.json`
import parameters): imports via `WM_OT_fbx_import`, exports via both stock
Python `EXPORT_SCENE_OT_fbx` and native `asset.export`, re-imports both via
`WM_OT_fbx_import`, and compares canonical scene dumps using Blender's
`io_report.py` formatting rules.

```sh
BA_FBX_RUN_CORPUS=1 cargo test -p ba-commands --features script --test fbx blender_fbx_corpus_adoption -- --nocapture
```

## Tear property tests

- Pure-Rust `ufbx-write` ↔ `ufbx` properties (`P-FBX-1..4`):
  `cargo test --manifest-path tear/Cargo.toml --test pbt_fbx`
- Model-based `ba-daemon` round-trip test (`M-EXP-1..3`):
  `tear/run.sh --test export --runs 20`
