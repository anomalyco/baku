//! T09 deep: Principled BSDF, procedural shader node graphs, attributes, slots, and Cycles limits.
#![cfg(unix)]

#[path = "common_g2/mod.rs"]
mod common;

#[path = "t09_materials_nodes_deep/s01_principled_bsdf.rs"]
mod s01_principled_bsdf;
#[path = "t09_materials_nodes_deep/s02_procedural_textures.rs"]
mod s02_procedural_textures;
#[path = "t09_materials_nodes_deep/s03_math_ramp_mix.rs"]
mod s03_math_ramp_mix;
#[path = "t09_materials_nodes_deep/s04_bump_normal_fresnel_ao_geom.rs"]
mod s04_bump_normal_fresnel_ao_geom;
#[path = "t09_materials_nodes_deep/s05_material_slots.rs"]
mod s05_material_slots;
#[path = "t09_materials_nodes_deep/s06_uv_attrs_images.rs"]
mod s06_uv_attrs_images;
#[path = "t09_materials_nodes_deep/s07_shader_limits.rs"]
mod s07_shader_limits;
