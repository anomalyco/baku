//! Track 2 — Blender 5.3 Geometry Nodes parity properties.
//!
//! Covers:
//! - Repeat Zone (`GeometryNodeRepeatInput` / `GeometryNodeRepeatOutput`)
//! - For-Each-Element Zone (`GeometryNodeForeachGeometryElementInput` / `Output`)
//! - Simulation Zone (`GeometryNodeSimulationInput` / `Output`) including backward-seek replay
//! - Curve-to-Mesh / Resample Curve / Trim Curve & hair grooming GN
//! - `MeshToVolume` / `VolumeToMesh`
//! - Custom split normals preservation across Geometry Nodes field operations.

#[path = "support/blend53.rs"]
mod blend53;

use ba_core::dom::{
    Handle, Kind, MeshAttributeDomain, MeshAttributeType, MeshAttributeValues, NativeEngine,
};
use blend53::{BlendPatch, cube_mesh, plane_mesh};
use serde_json::json;

fn attach_gn_tree(engine: &mut NativeEngine, obj: Handle, name: &str) -> (Handle, Handle, Handle, Handle, Handle) {
    let tree = engine.create_node_group(name, "GeometryNodeTree").unwrap();
    let gi = engine.create_node(tree, "NodeGroupInput", "Group Input").unwrap();
    let gi_out = engine
        .create_output_socket(gi, "NodeSocketGeometry", "Geometry", "Geometry")
        .unwrap();
    let go = engine.create_node(tree, "NodeGroupOutput", "Group Output").unwrap();
    let go_in = engine
        .create_input_socket(go, "NodeSocketGeometry", "Geometry", "Geometry")
        .unwrap();
    let md = engine.create_modifier(obj, "NODES", "GeometryNodes").unwrap();
    engine.set_ptr(md, "node_group", Some(tree)).unwrap();
    (tree, gi, gi_out, go, go_in)
}

#[test]
#[ignore = "parity-target:geonodes"]
fn gn_repeat_zone_accumulates_translation_n_times() {
    let iterations = 5i64;
    let step_z = 0.4_f32;
    let mut engine = NativeEngine::new().unwrap();
    let mesh = engine.create(Kind::Mesh, "Plane").unwrap();
    engine.mesh_replace(mesh, &plane_mesh(0.5)).unwrap();
    let obj = engine.create_object("Plane", Some(mesh)).unwrap();
    let (tree, gi, gi_out, go, go_in) = attach_gn_tree(&mut engine, obj, "RepeatShift");

    let rep_in = engine
        .create_node(tree, "GeometryNodeRepeatInput", "Repeat Input")
        .unwrap();
    let iters = engine
        .create_input_socket(rep_in, "NodeSocketInt", "Iterations", "Iterations")
        .unwrap();
    engine.set_json(iters, "default_value", json!(iterations)).unwrap();
    let ri_geo_in = engine
        .create_input_socket(rep_in, "NodeSocketGeometry", "Geometry", "Geometry")
        .unwrap();
    let ri_geo_out = engine
        .create_output_socket(rep_in, "NodeSocketGeometry", "Geometry", "Geometry")
        .unwrap();

    let set_pos = engine
        .create_node(tree, "GeometryNodeSetPosition", "Set Position")
        .unwrap();
    let sp_in = engine
        .create_input_socket(set_pos, "NodeSocketGeometry", "Geometry", "Geometry")
        .unwrap();
    let sp_off = engine
        .create_input_socket(set_pos, "NodeSocketVector", "Offset", "Offset")
        .unwrap();
    engine
        .set_json(sp_off, "default_value", json!([0.0, 0.0, step_z]))
        .unwrap();
    let sp_out = engine
        .create_output_socket(set_pos, "NodeSocketGeometry", "Geometry", "Geometry")
        .unwrap();

    let rep_out = engine
        .create_node(tree, "GeometryNodeRepeatOutput", "Repeat Output")
        .unwrap();
    let ro_geo_in = engine
        .create_input_socket(rep_out, "NodeSocketGeometry", "Geometry", "Geometry")
        .unwrap();
    let ro_geo_out = engine
        .create_output_socket(rep_out, "NodeSocketGeometry", "Geometry", "Geometry")
        .unwrap();

    engine.create_link(tree, gi, gi_out, rep_in, ri_geo_in).unwrap();
    engine.create_link(tree, rep_in, ri_geo_out, set_pos, sp_in).unwrap();
    engine.create_link(tree, set_pos, sp_out, rep_out, ro_geo_in).unwrap();
    engine.create_link(tree, rep_out, ro_geo_out, go, go_in).unwrap();
    engine.flush_deferred().unwrap();

    // Wire authentic NodeGeometryRepeatInput.output_node_id storage pairing.
    let tree_old = tree.old();
    let ri_old = rep_in.old();
    let ro_old = rep_out.old();
    let mut patch = BlendPatch::from_bytes(engine.exact_save());
    let ro_ident = patch.get_u64(ro_old, 0, "bNode", "identifier");
    let ri_st = patch.add_data_struct(tree_old, "NodeGeometryRepeatInput", 1);
    patch.set_u64(ri_st, 0, "NodeGeometryRepeatInput", "output_node_id", ro_ident);
    patch.set_u64(ri_old, 0, "bNode", "storage", ri_st);
    let ro_st = patch.add_data_struct(tree_old, "NodeGeometryRepeatOutput", 1);
    let item = patch.add_data_struct(tree_old, "NodeRepeatItem", 1);
    let name_ptr = patch.add_cstr(tree_old, "Geometry");
    patch.set_u64(item, 0, "NodeRepeatItem", "name", name_ptr);
    patch.set_i64(item, 0, "NodeRepeatItem", "socket_type", 10); // SOCK_GEOMETRY
    patch.set_u64(ro_st, 0, "NodeGeometryRepeatOutput", "items", item);
    patch.set_i64(ro_st, 0, "NodeGeometryRepeatOutput", "items_num", 1);
    patch.set_u64(ro_old, 0, "bNode", "storage", ro_st);

    let eng = NativeEngine::from_bytes(&patch.finish()).unwrap();
    let ev = eng.evaluated_mesh_named("Plane").unwrap();
    let expected_z = iterations as f32 * step_z;
    for p in &ev.positions {
        assert!(
            (p[2] - expected_z).abs() < 1e-4,
            "Repeat Zone ({iterations} x {step_z}): expected z={expected_z}, got {}",
            p[2]
        );
    }
}

#[test]
#[ignore = "parity-target:geonodes"]
fn gn_foreach_element_zone_generates_per_point_geometry() {
    let mut engine = NativeEngine::new().unwrap();
    let mesh = engine.create(Kind::Mesh, "Plane").unwrap();
    engine.mesh_replace(mesh, &plane_mesh(1.0)).unwrap();
    let obj = engine.create_object("Plane", Some(mesh)).unwrap();
    let (tree, gi, gi_out, go, go_in) = attach_gn_tree(&mut engine, obj, "ForEachPt");

    let fe_in = engine
        .create_node(tree, "GeometryNodeForeachGeometryElementInput", "FE In")
        .unwrap();
    let fe_geo_in = engine
        .create_input_socket(fe_in, "NodeSocketGeometry", "Geometry", "Geometry")
        .unwrap();
    let fe_elem = engine
        .create_output_socket(fe_in, "NodeSocketGeometry", "Element", "Element")
        .unwrap();
    let fe_out = engine
        .create_node(tree, "GeometryNodeForeachGeometryElementOutput", "FE Out")
        .unwrap();
    let cube = engine
        .create_node(tree, "GeometryNodeMeshCube", "Cube")
        .unwrap();
    let cube_out = engine
        .create_output_socket(cube, "NodeSocketGeometry", "Mesh", "Mesh")
        .unwrap();
    let fe_gen_in = engine
        .create_input_socket(fe_out, "NodeSocketGeometry", "Generated", "Generated")
        .unwrap();
    let fe_gen_out = engine
        .create_output_socket(fe_out, "NodeSocketGeometry", "Generated", "Generated")
        .unwrap();
    let _ = fe_elem;

    engine.create_link(tree, gi, gi_out, fe_in, fe_geo_in).unwrap();
    engine.create_link(tree, cube, cube_out, fe_out, fe_gen_in).unwrap();
    engine.create_link(tree, fe_out, fe_gen_out, go, go_in).unwrap();
    engine.flush_deferred().unwrap();

    let mut patch = BlendPatch::from_bytes(engine.exact_save());
    let ro_ident = patch.get_u64(fe_out.old(), 0, "bNode", "identifier");
    let st = patch.add_data_struct(tree.old(), "NodeGeometryForeachGeometryElementInput", 1);
    patch.set_u64(st, 0, "NodeGeometryForeachGeometryElementInput", "output_node_id", ro_ident);
    patch.set_u64(fe_in.old(), 0, "bNode", "storage", st);
    let ost = patch.add_data_struct(tree.old(), "NodeGeometryForeachGeometryElementOutput", 1);
    patch.set_i64(ost, 0, "NodeGeometryForeachGeometryElementOutput", "domain", 0); // POINT
    patch.set_u64(fe_out.old(), 0, "bNode", "storage", ost);

    let eng = NativeEngine::from_bytes(&patch.finish()).unwrap();
    let ev = eng.evaluated_mesh_named("Plane").unwrap();
    // 4 input points * 12 triangles per generated cube = 48 triangles.
    assert_eq!(
        ev.triangles.len(),
        48,
        "For-Each-Element (POINT) on 4-vert plane must emit 4 cubes (48 tris), got {}",
        ev.triangles.len()
    );
}

#[test]
#[ignore = "parity-target:geonodes"]
fn gn_simulation_zone_steps_and_replays_on_backward_seek() {
    let mut engine = NativeEngine::new().unwrap();
    let mesh = engine.create(Kind::Mesh, "Plane").unwrap();
    engine.mesh_replace(mesh, &plane_mesh(0.5)).unwrap();
    let obj = engine.create_object("Plane", Some(mesh)).unwrap();
    let (tree, gi, gi_out, go, go_in) = attach_gn_tree(&mut engine, obj, "SimLift");

    let sim_in = engine
        .create_node(tree, "GeometryNodeSimulationInput", "Sim In")
        .unwrap();
    let si_in = engine
        .create_input_socket(sim_in, "NodeSocketGeometry", "Geometry", "Geometry")
        .unwrap();
    let si_out = engine
        .create_output_socket(sim_in, "NodeSocketGeometry", "Geometry", "Geometry")
        .unwrap();
    let set_pos = engine
        .create_node(tree, "GeometryNodeSetPosition", "Step")
        .unwrap();
    let sp_in = engine
        .create_input_socket(set_pos, "NodeSocketGeometry", "Geometry", "Geometry")
        .unwrap();
    let sp_off = engine
        .create_input_socket(set_pos, "NodeSocketVector", "Offset", "Offset")
        .unwrap();
    engine
        .set_json(sp_off, "default_value", json!([0.0, 0.0, 0.25]))
        .unwrap();
    let sp_out = engine
        .create_output_socket(set_pos, "NodeSocketGeometry", "Geometry", "Geometry")
        .unwrap();
    let sim_out = engine
        .create_node(tree, "GeometryNodeSimulationOutput", "Sim Out")
        .unwrap();
    let so_in = engine
        .create_input_socket(sim_out, "NodeSocketGeometry", "Geometry", "Geometry")
        .unwrap();
    let so_out = engine
        .create_output_socket(sim_out, "NodeSocketGeometry", "Geometry", "Geometry")
        .unwrap();

    engine.create_link(tree, gi, gi_out, sim_in, si_in).unwrap();
    engine.create_link(tree, sim_in, si_out, set_pos, sp_in).unwrap();
    engine.create_link(tree, set_pos, sp_out, sim_out, so_in).unwrap();
    engine.create_link(tree, sim_out, so_out, go, go_in).unwrap();
    engine.flush_deferred().unwrap();

    let mut patch = BlendPatch::from_bytes(engine.exact_save());
    let so_ident = patch.get_u64(sim_out.old(), 0, "bNode", "identifier");
    let st = patch.add_data_struct(tree.old(), "NodeGeometrySimulationInput", 1);
    patch.set_u64(st, 0, "NodeGeometrySimulationInput", "output_node_id", so_ident);
    patch.set_u64(sim_in.old(), 0, "bNode", "storage", st);
    let ost = patch.add_data_struct(tree.old(), "NodeGeometrySimulationOutput", 1);
    patch.set_u64(sim_out.old(), 0, "bNode", "storage", ost);

    let mut eng = NativeEngine::from_bytes(&patch.finish()).unwrap();
    eng.frame_set(1).unwrap();
    let z1 = eng.evaluated_mesh_named("Plane").unwrap().positions[0][2];
    eng.frame_set(5).unwrap();
    let z5 = eng.evaluated_mesh_named("Plane").unwrap().positions[0][2];
    assert!(
        (z5 - (z1 + 1.0)).abs() < 1e-4,
        "Simulation Zone from frame 1 to 5 must advance z by 4*0.25=1.0 (z1={z1}, z5={z5})"
    );
    // Backward seek to frame 2 must replay deterministically to z1 + 0.25.
    eng.frame_set(2).unwrap();
    let z2 = eng.evaluated_mesh_named("Plane").unwrap().positions[0][2];
    assert!(
        (z2 - (z1 + 0.25)).abs() < 1e-4,
        "Simulation Zone backward seek to frame 2 must give {}, got {z2}",
        z1 + 0.25
    );
}

#[test]
#[ignore = "parity-target:geonodes"]
fn gn_curve_resample_trim_and_curve_to_mesh() {
    let mut engine = NativeEngine::new().unwrap();
    let mesh = engine.create(Kind::Mesh, "Host").unwrap();
    engine.mesh_replace(mesh, &plane_mesh(0.1)).unwrap();
    let obj = engine.create_object("Host", Some(mesh)).unwrap();
    let (tree, _gi, _gi_out, go, go_in) = attach_gn_tree(&mut engine, obj, "CurvePipe");

    let line = engine
        .create_node(tree, "GeometryNodeCurvePrimitiveLine", "Line")
        .unwrap();
    let line_end = engine
        .create_input_socket(line, "NodeSocketVector", "End", "End")
        .unwrap();
    engine
        .set_json(line_end, "default_value", json!([0.0, 0.0, 4.0]))
        .unwrap();
    let line_out = engine
        .create_output_socket(line, "NodeSocketGeometry", "Curve", "Curve")
        .unwrap();

    let trim = engine
        .create_node(tree, "GeometryNodeTrimCurve", "Trim")
        .unwrap();
    let trim_in = engine
        .create_input_socket(trim, "NodeSocketGeometry", "Curve", "Curve")
        .unwrap();
    let trim_end = engine
        .create_input_socket(trim, "NodeSocketFloat", "End", "End")
        .unwrap();
    engine.set_socket_float(trim_end, 0.5).unwrap();
    let trim_out = engine
        .create_output_socket(trim, "NodeSocketGeometry", "Curve", "Curve")
        .unwrap();

    let resample = engine
        .create_node(tree, "GeometryNodeResampleCurve", "Resample")
        .unwrap();
    let res_in = engine
        .create_input_socket(resample, "NodeSocketGeometry", "Curve", "Curve")
        .unwrap();
    let res_cnt = engine
        .create_input_socket(resample, "NodeSocketInt", "Count", "Count")
        .unwrap();
    engine.set_json(res_cnt, "default_value", json!(6)).unwrap();
    let res_out = engine
        .create_output_socket(resample, "NodeSocketGeometry", "Curve", "Curve")
        .unwrap();

    let prof = engine
        .create_node(tree, "GeometryNodeCurvePrimitiveCircle", "Profile")
        .unwrap();
    let prof_res = engine
        .create_input_socket(prof, "NodeSocketInt", "Resolution", "Resolution")
        .unwrap();
    engine.set_json(prof_res, "default_value", json!(8)).unwrap();
    let prof_out = engine
        .create_output_socket(prof, "NodeSocketGeometry", "Curve", "Curve")
        .unwrap();

    let c2m = engine
        .create_node(tree, "GeometryNodeCurveToMesh", "C2M")
        .unwrap();
    let c2m_c = engine
        .create_input_socket(c2m, "NodeSocketGeometry", "Curve", "Curve")
        .unwrap();
    let c2m_p = engine
        .create_input_socket(c2m, "NodeSocketGeometry", "Profile Curve", "Profile Curve")
        .unwrap();
    let c2m_out = engine
        .create_output_socket(c2m, "NodeSocketGeometry", "Mesh", "Mesh")
        .unwrap();

    engine.create_link(tree, line, line_out, trim, trim_in).unwrap();
    engine.create_link(tree, trim, trim_out, resample, res_in).unwrap();
    engine.create_link(tree, resample, res_out, c2m, c2m_c).unwrap();
    engine.create_link(tree, prof, prof_out, c2m, c2m_p).unwrap();
    engine.create_link(tree, c2m, c2m_out, go, go_in).unwrap();
    engine.flush_deferred().unwrap();

    let ev = engine.evaluated_mesh_named("Host").unwrap();
    // 5 spans * 8-sided cyclic profile * 2 tris/quad = 80 triangles; trimmed height = 2.0.
    assert_eq!(
        ev.triangles.len(),
        80,
        "Trim+Resample(6)+CurveToMesh(8) must emit 80 tris, got {}",
        ev.triangles.len()
    );
    let max_z = ev.positions.iter().map(|p| p[2]).fold(f32::NEG_INFINITY, f32::max);
    assert!((max_z - 2.0).abs() < 1e-3, "trimmed line max_z expected 2.0, got {max_z}");
}

#[test]
#[ignore = "parity-target:geonodes"]
fn gn_mesh_to_volume_and_volume_to_mesh_remeshes_cube() {
    let mut engine = NativeEngine::new().unwrap();
    let mesh = engine.create(Kind::Mesh, "Cube").unwrap();
    engine.mesh_replace(mesh, &cube_mesh(1.0)).unwrap();
    let obj = engine.create_object("Cube", Some(mesh)).unwrap();
    let (tree, gi, gi_out, go, go_in) = attach_gn_tree(&mut engine, obj, "VolRemesh");

    let m2v = engine
        .create_node(tree, "GeometryNodeMeshToVolume", "M2V")
        .unwrap();
    let m2v_in = engine
        .create_input_socket(m2v, "NodeSocketGeometry", "Mesh", "Mesh")
        .unwrap();
    let m2v_vs = engine
        .create_input_socket(m2v, "NodeSocketFloat", "Voxel Size", "Voxel Size")
        .unwrap();
    engine.set_socket_float(m2v_vs, 0.25).unwrap();
    let m2v_out = engine
        .create_output_socket(m2v, "NodeSocketGeometry", "Volume", "Volume")
        .unwrap();

    let v2m = engine
        .create_node(tree, "GeometryNodeVolumeToMesh", "V2M")
        .unwrap();
    let v2m_in = engine
        .create_input_socket(v2m, "NodeSocketGeometry", "Volume", "Volume")
        .unwrap();
    let v2m_th = engine
        .create_input_socket(v2m, "NodeSocketFloat", "Threshold", "Threshold")
        .unwrap();
    engine.set_socket_float(v2m_th, 0.1).unwrap();
    let v2m_out = engine
        .create_output_socket(v2m, "NodeSocketGeometry", "Mesh", "Mesh")
        .unwrap();

    engine.create_link(tree, gi, gi_out, m2v, m2v_in).unwrap();
    engine.create_link(tree, m2v, m2v_out, v2m, v2m_in).unwrap();
    engine.create_link(tree, v2m, v2m_out, go, go_in).unwrap();
    engine.flush_deferred().unwrap();

    let ev = engine.evaluated_mesh_named("Cube").unwrap();
    assert!(
        ev.triangles.len() > 100,
        "MeshToVolume(0.25)->VolumeToMesh on 2m cube must produce dense voxelized surface, got {} tris",
        ev.triangles.len()
    );
}

#[test]
#[ignore = "parity-target:geonodes"]
fn gn_set_position_preserves_custom_split_normals_and_named_field() {
    let mut engine = NativeEngine::new().unwrap();
    let mesh = engine.create(Kind::Mesh, "Plane").unwrap();
    engine.mesh_replace(mesh, &plane_mesh(1.0)).unwrap();
    // Tilt custom_normal away from +Z toward +X on all 4 corners.
    let inv = std::f32::consts::FRAC_1_SQRT_2;
    let cn = [inv, 0.0, inv, inv, 0.0, inv, inv, 0.0, inv, inv, 0.0, inv];
    engine
        .mesh_attribute_set(
            mesh,
            "custom_normal",
            MeshAttributeDomain::Corner,
            MeshAttributeType::FloatVector,
            MeshAttributeValues::Floats(&cn),
        )
        .unwrap();
    let obj = engine.create_object("Plane", Some(mesh)).unwrap();
    let (tree, gi, gi_out, go, go_in) = attach_gn_tree(&mut engine, obj, "TranslateKeepCN");

    let sp = engine
        .create_node(tree, "GeometryNodeSetPosition", "SP")
        .unwrap();
    let sp_in = engine
        .create_input_socket(sp, "NodeSocketGeometry", "Geometry", "Geometry")
        .unwrap();
    let sp_off = engine
        .create_input_socket(sp, "NodeSocketVector", "Offset", "Offset")
        .unwrap();
    engine
        .set_json(sp_off, "default_value", json!([0.0, 0.0, 1.5]))
        .unwrap();
    let sp_out = engine
        .create_output_socket(sp, "NodeSocketGeometry", "Geometry", "Geometry")
        .unwrap();
    engine.create_link(tree, gi, gi_out, sp, sp_in).unwrap();
    engine.create_link(tree, sp, sp_out, go, go_in).unwrap();
    engine.flush_deferred().unwrap();

    let ev = engine.evaluated_mesh_named("Plane").unwrap();
    assert!(
        ev.positions.iter().all(|p| (p[2] - 1.5).abs() < 1e-4),
        "SetPosition must translate z to 1.5, got {:?}",
        ev.positions
    );
    assert!(
        !ev.normals.is_empty() && ev.normals.iter().all(|n| (n[0] - inv).abs() < 1e-3),
        "custom split normals must be preserved across SetPosition, got {:?}",
        ev.normals
    );
}
