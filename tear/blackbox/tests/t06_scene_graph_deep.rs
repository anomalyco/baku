//! T06 deep: transforms, hierarchy, parenting, constraints, spatial queries, and scene graph.
#![cfg(unix)]

#[path = "common_g2/mod.rs"]
mod common;

#[path = "t06_scene_graph_deep/s01_trs_conventions.rs"]
mod s01_trs_conventions;
#[path = "t06_scene_graph_deep/s02_shear_negscale.rs"]
mod s02_shear_negscale;
#[path = "t06_scene_graph_deep/s03_deep_chains.rs"]
mod s03_deep_chains;
#[path = "t06_scene_graph_deep/s04_reparenting.rs"]
mod s04_reparenting;
#[path = "t06_scene_graph_deep/s05_visibility_lifecycle.rs"]
mod s05_visibility_lifecycle;
#[path = "t06_scene_graph_deep/s06_bounds_spatial.rs"]
mod s06_bounds_spatial;
#[path = "t06_scene_graph_deep/s07_mixed_constraints.rs"]
mod s07_mixed_constraints;
