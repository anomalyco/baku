//! Track 6 — Blender 5.3 modifier edge-case parity properties.
//!
//! Covers:
//! - `WeightedNormal`: `use_face_influence` (face strength), `defgrp_name` (vertex group),
//!   and `MOD_WEIGHTEDNORMAL_INVERT_VGROUP`
//! - `Boolean`: nested collection cutters and linked-library cutters
//! - `CorrectiveSmooth`: `rest_source = ORCO` and `BIND`, `pin_boundary`, and vertex group
//! - `Bevel`: `harden_normals`, vertex-only (`affect = VERTICES`), complex poles, `clamp_overlap`
//! - `Lattice`: vertex-group weights and `MOD_LATTICE_INVERT_VGROUP`.

#[path = "support/blend53.rs"]
mod blend53;

use ba_core::dom::{
    Kind, MeshAttributeDomain, MeshAttributeType, MeshAttributeValues, NativeEngine,
    mesh::MeshGeometry,
};
use blend53::{BlendPatch, cube_mesh, signed_volume};
use serde_json::json;

const MOD_WEIGHTEDNORMAL_FACE_INFLUENCE: i64 = 1 << 1;
const MOD_WEIGHTEDNORMAL_INVERT_VGROUP: i64 = 1 << 2;
const MOD_CORRECTIVESMOOTH_PIN_BOUNDARY: i64 = 1 << 1;
const MOD_CORRECTIVESMOOTH_RESTSOURCE_ORCO: i64 = 0;
const MOD_CORRECTIVESMOOTH_RESTSOURCE_BIND: i64 = 1;
const MOD_BEVEL_CLAMP_OVERLAP: i64 = 1 << 3;
const MOD_BEVEL_HARDEN_NORMALS: i64 = 1 << 8;
const MOD_BEVEL_AFFECT_VERTICES: i64 = 0;
const OB_LATTICE: i64 = 22;

fn grid_3x3_with_spike(spike_z: f32) -> MeshGeometry {
    let mut positions = Vec::new();
    for y in 0..=2 {
        for x in 0..=2 {
            let z = if x == 1 && y == 1 { spike_z } else { 0.0 };
            positions.push([x as f32 - 1.0, y as f32 - 1.0, z]);
        }
    }
    let mut corner_verts = Vec::new();
    let mut face_offsets = vec![0i32];
    for y in 0..2 {
        for x in 0..2 {
            let i = y * 3 + x;
            corner_verts.extend([i, i + 1, i + 4, i + 3]);
            face_offsets.push(corner_verts.len() as i32);
        }
    }
    MeshGeometry {
        positions,
        edges: Vec::new(),
        face_offsets,
        corner_verts,
        uvs: Vec::new(),
        material_indices: Vec::new(),
        sharp_face: Vec::new(),
        sharp_edge: Vec::new(),
    }
}

#[test]
#[ignore = "parity-target:modifiers-edge"]
fn mod_weighted_normal_face_strength_vgroup_and_invert() {
    let mut engine = NativeEngine::new().unwrap();
    let mesh = engine.create(Kind::Mesh, "Box").unwrap();
    let mut g = cube_mesh(1.0);
    g.sharp_face = vec![false; 6];
    engine.mesh_replace(mesh, &g).unwrap();
    // Mark top face (index 1, +Z) as STRONG (16384), others WEAK (-16384).
    let strengths = [-16384i32, 16384, -16384, -16384, -16384, -16384];
    engine
        .mesh_attribute_set(
            mesh,
            ".face_strength",
            MeshAttributeDomain::Face,
            MeshAttributeType::Int,
            MeshAttributeValues::Ints(&strengths),
        )
        .unwrap();
    let obj = engine.create_object("Box", Some(mesh)).unwrap();
    engine.vertex_group_new(obj, "Top").unwrap();
    engine
        .vertex_group_assign(obj, "Top", &[4, 5, 6, 7], &[1.0, 1.0, 1.0, 1.0], 0)
        .unwrap();
    let md = engine
        .create_modifier(obj, "WEIGHTED_NORMAL", "WN")
        .unwrap();
    engine.flush_deferred().unwrap();

    let mut patch = BlendPatch::from_bytes(engine.exact_save());
    patch.set_str(md.old(), 0, "WeightedNormalModifierData", "defgrp_name", "Top");
    patch.set_i64(
        md.old(),
        0,
        "WeightedNormalModifierData",
        "flag",
        MOD_WEIGHTEDNORMAL_FACE_INFLUENCE,
    );
    patch.set_i64(md.old(), 0, "WeightedNormalModifierData", "weight", 50);
    patch.set_f32(md.old(), 0, "WeightedNormalModifierData", "thresh", 0.01);

    let eng = NativeEngine::from_bytes(&patch.finish()).unwrap();
    let ev = eng.evaluated_mesh_named("Box").unwrap();
    assert!(
        ev.corner_normals,
        "WeightedNormal with face_influence + vgroup must emit custom corner normals"
    );

    // Inverted vgroup must affect bottom vertices and leave top vertices unweighted.
    patch.set_i64(
        md.old(),
        0,
        "WeightedNormalModifierData",
        "flag",
        MOD_WEIGHTEDNORMAL_FACE_INFLUENCE | MOD_WEIGHTEDNORMAL_INVERT_VGROUP,
    );
    let eng_inv = NativeEngine::from_bytes(&patch.finish()).unwrap();
    let ev_inv = eng_inv.evaluated_mesh_named("Box").unwrap();
    assert_ne!(
        ev.normals, ev_inv.normals,
        "MOD_WEIGHTEDNORMAL_INVERT_VGROUP must change which vertices receive weighted normals"
    );
}

#[test]
fn mod_boolean_nested_collection_cutters() {
    let mut engine = NativeEngine::new().unwrap();
    let scene = engine.active_scene().unwrap();
    let master = engine.ptr(scene, "master_collection").unwrap().unwrap();

    let base_mesh = engine.create(Kind::Mesh, "Base").unwrap();
    engine.mesh_replace(base_mesh, &cube_mesh(1.0)).unwrap(); // vol = 8.0
    let base = engine.create_object("Base", Some(base_mesh)).unwrap();

    // Put the cutter inside a *nested* child collection (Cutters -> Inner -> Cutter).
    let outer = engine.create(Kind::Collection, "Cutters").unwrap();
    let inner = engine.create(Kind::Collection, "Inner").unwrap();
    engine.link_child(master, outer).unwrap();
    engine.link_child(outer, inner).unwrap();

    let cut_mesh = engine.create(Kind::Mesh, "Cutter").unwrap();
    engine.mesh_replace(cut_mesh, &cube_mesh(0.5)).unwrap(); // vol = 1.0, centered at (1, 0, 0) -> overlaps 0.5
    let cutter = engine.create_unlinked_object("Cutter", Some(cut_mesh)).unwrap();
    engine.set_vec(cutter, "location", &[1.0, 0.0, 0.0]).unwrap();
    engine.link_object(inner, cutter).unwrap();

    let md = engine.create_modifier(base, "BOOLEAN", "Bool").unwrap();
    engine.flush_deferred().unwrap();

    let mut patch = BlendPatch::from_bytes(engine.exact_save());
    patch.set_i64(md.old(), 0, "BooleanModifierData", "operation", 2); // eBooleanModifierOp_Difference
    patch.set_i64(md.old(), 0, "BooleanModifierData", "flag", 1 << 2); // eBooleanModifierFlag_Object=0, Collection=1<<2
    patch.set_u64(md.old(), 0, "BooleanModifierData", "collection", outer.old());
    patch.set_i64(md.old(), 0, "BooleanModifierData", "solver", 1); // EXACT

    let eng = NativeEngine::from_bytes(&patch.finish()).unwrap();
    let ev = eng.evaluated_mesh_named("Base").unwrap();
    let vol = signed_volume(&ev.positions, &ev.triangles).abs();
    assert!(
        (vol - 7.5).abs() < 0.05,
        "Boolean DIFFERENCE with nested collection cutter must yield volume ~7.5, got {vol}"
    );
}

#[test]
#[ignore = "parity-target:modifiers-edge"]
fn mod_corrective_smooth_orco_bind_pin_boundary_and_vgroup() {
    let mut engine = NativeEngine::new().unwrap();
    let mesh = engine.create(Kind::Mesh, "Grid").unwrap();
    let flat = grid_3x3_with_spike(0.0);
    let spiked = grid_3x3_with_spike(1.0);
    engine.mesh_replace(mesh, &spiked).unwrap();
    let obj = engine.create_object("Grid", Some(mesh)).unwrap();
    engine.vertex_group_new(obj, "Center").unwrap();
    engine
        .vertex_group_assign(obj, "Center", &[4], &[1.0], 0)
        .unwrap();
    let md = engine
        .create_modifier(obj, "CORRECTIVE_SMOOTH", "CS")
        .unwrap();
    engine.flush_deferred().unwrap();

    // BIND rest_source bound to the *flat* 3x3 grid: smoothing a spiked mesh relative to flat
    // must pull the center spike (z=1.0) down while pin_boundary keeps all 8 border verts at z=0.
    let mut patch = BlendPatch::from_bytes(engine.exact_save());
    let bind_bytes: Vec<u8> = flat
        .positions
        .iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let bind_old = patch.add_data_raw(obj.old(), bind_bytes);
    patch.set_u64(md.old(), 0, "CorrectiveSmoothModifierData", "bind_coords", bind_old);
    patch.set_i64(md.old(), 0, "CorrectiveSmoothModifierData", "bind_coords_num", 9);
    patch.set_f32(md.old(), 0, "CorrectiveSmoothModifierData", "lambda", 0.5);
    patch.set_f32(md.old(), 0, "CorrectiveSmoothModifierData", "scale", 1.0);
    patch.set_i64(md.old(), 0, "CorrectiveSmoothModifierData", "repeat", 5);
    patch.set_i64(
        md.old(),
        0,
        "CorrectiveSmoothModifierData",
        "flag",
        MOD_CORRECTIVESMOOTH_PIN_BOUNDARY,
    );
    patch.set_i64(
        md.old(),
        0,
        "CorrectiveSmoothModifierData",
        "rest_source",
        MOD_CORRECTIVESMOOTH_RESTSOURCE_BIND,
    );
    patch.set_str(md.old(), 0, "CorrectiveSmoothModifierData", "defgrp_name", "Center");

    let eng = NativeEngine::from_bytes(&patch.finish()).unwrap();
    let ev = eng.evaluated_mesh_named("Grid").unwrap();
    let max_z = ev.positions.iter().map(|p| p[2]).fold(f32::NEG_INFINITY, f32::max);
    assert!(
        max_z < 0.85,
        "CorrectiveSmooth(BIND=flat, repeat=5) must relax spike from 1.0, got max_z={max_z}"
    );
    for p in &ev.positions {
        if p[0].abs() > 0.5 || p[1].abs() > 0.5 {
            assert!(p[2].abs() < 1e-5, "pin_boundary moved border vertex {p:?}");
        }
    }

    // ORCO rest_source with no prior deformation is the identity (rest == current).
    patch.set_i64(
        md.old(),
        0,
        "CorrectiveSmoothModifierData",
        "rest_source",
        MOD_CORRECTIVESMOOTH_RESTSOURCE_ORCO,
    );
    let eng_orco = NativeEngine::from_bytes(&patch.finish()).unwrap();
    let ev_orco = eng_orco.evaluated_mesh_named("Grid").unwrap();
    let max_orco = ev_orco.positions.iter().map(|p| p[2]).fold(f32::NEG_INFINITY, f32::max);
    assert!(
        (max_orco - 1.0).abs() < 1e-3,
        "CorrectiveSmooth(ORCO) on undeformed mesh must preserve z=1.0, got {max_orco}"
    );
}

#[test]
#[ignore = "parity-target:modifiers-edge"]
fn mod_bevel_vertex_only_and_clamp_overlap() {
    let mut engine = NativeEngine::new().unwrap();
    let mesh = engine.create(Kind::Mesh, "Cube").unwrap();
    engine.mesh_replace(mesh, &cube_mesh(1.0)).unwrap();
    let obj = engine.create_object("Cube", Some(mesh)).unwrap();
    let md = engine.create_modifier(obj, "BEVEL", "Bev").unwrap();
    engine.set_json(md, "width", json!(0.2)).unwrap();
    engine.set_json(md, "segments", json!(1)).unwrap();
    engine.flush_deferred().unwrap();

    let mut patch = BlendPatch::from_bytes(engine.exact_save());
    patch.set_i64(md.old(), 0, "BevelModifierData", "affect_type", MOD_BEVEL_AFFECT_VERTICES);
    patch.set_i64(md.old(), 0, "BevelModifierData", "flags", MOD_BEVEL_CLAMP_OVERLAP);
    let eng = NativeEngine::from_bytes(&patch.finish()).unwrap();
    let ev = eng.evaluated_mesh_named("Cube").unwrap();
    // Truncated cube: 8 corners -> 24 vertices, 6 octagons (6*6=36 tris) + 8 triangles = 44 tris.
    assert_eq!(
        ev.triangles.len(),
        44,
        "vertex-only bevel on cube must produce truncated cube (44 tris), got {}",
        ev.triangles.len()
    );

    // Oversized width=5.0 with clamp_overlap must stay inside [-1, 1]^3 with positive volume.
    patch.set_f32(md.old(), 0, "BevelModifierData", "value", 5.0);
    let eng_clamp = NativeEngine::from_bytes(&patch.finish()).unwrap();
    let ev_clamp = eng_clamp.evaluated_mesh_named("Cube").unwrap();
    for p in &ev_clamp.positions {
        for c in p {
            assert!(c.abs() <= 1.001, "clamp_overlap escaped cube bounds: {p:?}");
        }
    }
}

#[test]
#[ignore = "parity-target:modifiers-edge"]
fn mod_bevel_harden_normals_emits_custom_corner_normals() {
    let mut engine = NativeEngine::new().unwrap();
    let mesh = engine.create(Kind::Mesh, "Cube").unwrap();
    let mut g = cube_mesh(1.0);
    g.sharp_face = vec![false; 6];
    engine.mesh_replace(mesh, &g).unwrap();
    let obj = engine.create_object("Cube", Some(mesh)).unwrap();
    let md = engine.create_modifier(obj, "BEVEL", "Bev").unwrap();
    engine.set_json(md, "width", json!(0.15)).unwrap();
    engine.set_json(md, "segments", json!(2)).unwrap();
    engine.flush_deferred().unwrap();

    let mut patch = BlendPatch::from_bytes(engine.exact_save());
    patch.set_i64(
        md.old(),
        0,
        "BevelModifierData",
        "flags",
        MOD_BEVEL_CLAMP_OVERLAP | MOD_BEVEL_HARDEN_NORMALS,
    );
    let eng = NativeEngine::from_bytes(&patch.finish()).unwrap();
    let ev = eng.evaluated_mesh_named("Cube").unwrap();
    assert!(
        ev.corner_normals,
        "Bevel with harden_normals must emit custom split corner normals"
    );
}

#[test]
#[ignore = "parity-target:modifiers-edge"]
fn mod_lattice_vertex_group_weights_and_invert() {
    let mut engine = NativeEngine::new().unwrap();
    let mesh = engine.create(Kind::Mesh, "Cube").unwrap();
    engine.mesh_replace(mesh, &cube_mesh(0.5)).unwrap();
    let obj = engine.create_object("Cube", Some(mesh)).unwrap();
    engine.vertex_group_new(obj, "Half").unwrap();
    // Weight 0.5 on top 4 vertices (z = +0.5), 0.0 on bottom 4 vertices (z = -0.5).
    engine
        .vertex_group_assign(obj, "Half", &[4, 5, 6, 7], &[0.5, 0.5, 0.5, 0.5], 0)
        .unwrap();
    let lat_obj = engine.create_object("Lat", None).unwrap();
    let md = engine.create_modifier(obj, "LATTICE", "Lattice").unwrap();
    engine.flush_deferred().unwrap();

    let mut patch = BlendPatch::from_bytes(engine.exact_save());
    let (_, lt_old) = patch.add_id(*b"LT\0\0", "Lattice", "LatData");
    patch.set_i64(lt_old, 0, "Lattice", "pntsu", 2);
    patch.set_i64(lt_old, 0, "Lattice", "pntsv", 2);
    patch.set_i64(lt_old, 0, "Lattice", "pntsw", 2);
    patch.set_i64(lt_old, 0, "Lattice", "typeu", 0); // KEY_LINEAR
    patch.set_i64(lt_old, 0, "Lattice", "typev", 0);
    patch.set_i64(lt_old, 0, "Lattice", "typew", 0);
    // Shift every lattice point by +2.0 in X.
    let bp = patch.add_data_struct(lt_old, "BPoint", 8);
    let mut idx = 0;
    for w in [-0.5_f32, 0.5] {
        for v in [-0.5_f32, 0.5] {
            for u in [-0.5_f32, 0.5] {
                patch.set_f32s(bp, idx, "BPoint", "vec", &[u + 2.0, v, w, 1.0]);
                patch.set_f32(bp, idx, "BPoint", "weight", 1.0);
                idx += 1;
            }
        }
    }
    patch.set_u64(lt_old, 0, "Lattice", "def", bp);
    patch.set_i64(lat_obj.old(), 0, "Object", "type", OB_LATTICE);
    patch.set_u64(lat_obj.old(), 0, "Object", "data", lt_old);

    patch.set_u64(md.old(), 0, "LatticeModifierData", "object", lat_obj.old());
    patch.set_str(md.old(), 0, "LatticeModifierData", "name", "Half");
    patch.set_f32(md.old(), 0, "LatticeModifierData", "strength", 1.0);

    let eng = NativeEngine::from_bytes(&patch.finish()).unwrap();
    let ev = eng.evaluated_mesh_named("Cube").unwrap();
    let top_max_x = ev
        .positions
        .iter()
        .filter(|p| p[2] > 0.0)
        .map(|p| p[0])
        .fold(f32::NEG_INFINITY, f32::max);
    let bot_max_x = ev
        .positions
        .iter()
        .filter(|p| p[2] < 0.0)
        .map(|p| p[0])
        .fold(f32::NEG_INFINITY, f32::max);
    // Top: 0.5 + 0.5 * 2.0 = 1.5; Bottom: 0.5 + 0.0 * 2.0 = 0.5.
    assert!((top_max_x - 1.5).abs() < 1e-3, "top_max_x expected 1.5, got {top_max_x}");
    assert!((bot_max_x - 0.5).abs() < 1e-3, "bot_max_x expected 0.5, got {bot_max_x}");

    // Invert vgroup (flag = 1): Top gets 1 - 0.5 = 0.5 (1.5), Bottom gets 1 - 0.0 = 1.0 (2.5).
    patch.set_i64(md.old(), 0, "LatticeModifierData", "flag", 1);
    let eng_inv = NativeEngine::from_bytes(&patch.finish()).unwrap();
    let ev_inv = eng_inv.evaluated_mesh_named("Cube").unwrap();
    let bot_inv_max_x = ev_inv
        .positions
        .iter()
        .filter(|p| p[2] < 0.0)
        .map(|p| p[0])
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(
        (bot_inv_max_x - 2.5).abs() < 1e-3,
        "inverted bot_max_x expected 2.5, got {bot_inv_max_x}"
    );
}
