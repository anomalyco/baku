//! T13 deep: .blend, .glb/.gltf, .usd/.usda, .obj, .stl, .ply, and .fbx round-trip parity.
#![cfg(unix)]

#[path = "common_g2/mod.rs"]
mod common;

#[path = "t13_io_roundtrip_deep/s01_blend_fidelity.rs"]
mod s01_blend_fidelity;
#[path = "t13_io_roundtrip_deep/s02_gltf_geom_pbr.rs"]
mod s02_gltf_geom_pbr;
#[path = "t13_io_roundtrip_deep/s03_gltf_rig_anim_morph.rs"]
mod s03_gltf_rig_anim_morph;
#[path = "t13_io_roundtrip_deep/s04_usd_obj_stl_ply.rs"]
mod s04_usd_obj_stl_ply;
#[path = "t13_io_roundtrip_deep/s05_fbx_cross_corrupt.rs"]
mod s05_fbx_cross_corrupt;
