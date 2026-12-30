//! T07 deep: core mesh ops, procedural geometry, modifiers, CSG, shape keys, and sculpt.
#![cfg(unix)]

#[path = "common_g2/mod.rs"]
mod common;

#[path = "t07_mesh_modifiers_deep/s01_primitives_shape.rs"]
mod s01_primitives_shape;
#[path = "t07_mesh_modifiers_deep/s02_subsurf.rs"]
mod s02_subsurf;
#[path = "t07_mesh_modifiers_deep/s03_bevel.rs"]
mod s03_bevel;
#[path = "t07_mesh_modifiers_deep/s04_solidify.rs"]
mod s04_solidify;
#[path = "t07_mesh_modifiers_deep/s05_mirror_array.rs"]
mod s05_mirror_array;
#[path = "t07_mesh_modifiers_deep/s06_boolean_csg.rs"]
mod s06_boolean_csg;
#[path = "t07_mesh_modifiers_deep/s07_triangulate_decimate.rs"]
mod s07_triangulate_decimate;
#[path = "t07_mesh_modifiers_deep/s08_displace_shrinkwrap_remesh.rs"]
mod s08_displace_shrinkwrap_remesh;
#[path = "t07_mesh_modifiers_deep/s09_shapekeys_uv_attrs_bmesh.rs"]
mod s09_shapekeys_uv_attrs_bmesh;
#[path = "t07_mesh_modifiers_deep/s10_stack_order.rs"]
mod s10_stack_order;
#[path = "t07_mesh_modifiers_deep/s11_sculpt_evaluate.rs"]
mod s11_sculpt_evaluate;
