//! Integration and differential tests for the live Blender 5.3 `DATA_TRANSFER` modifier.

use ba_core::dom::{
    Handle, Kind, MeshAttributeDomain, MeshAttributeType, MeshAttributeValues, NativeEngine,
    ResetSpec, Result, mesh::MeshGeometry,
};
use glam::Vec3;
use serde_json::json;

fn empty_engine() -> Result<NativeEngine> {
    let bytes = ResetSpec::default().encode()?;
    NativeEngine::from_bytes(&bytes)
}

fn upload_geometry_with_materials(
    engine: &mut NativeEngine,
    name: &str,
    geom: &MeshGeometry,
    materials: &[Handle],
) -> Result<Handle> {
    let master = engine
        .ptr(engine.active_scene()?, "master_collection")?
        .expect("scene master collection");
    let mesh = engine.create(Kind::Mesh, &format!("{name}Mesh"))?;
    let obj = engine.create_object(name, Some(mesh))?;
    let _ = engine.link_object(master, obj);
    for &mat in materials {
        engine.append_material(obj, mat)?;
    }
    engine.mesh_replace(obj, geom)?;
    Ok(obj)
}

fn upload_geometry(engine: &mut NativeEngine, name: &str, geom: &MeshGeometry) -> Result<Handle> {
    upload_geometry_with_materials(engine, name, geom, &[])
}

fn quad_strip_z() -> MeshGeometry {
    MeshGeometry {
        positions: vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 0.0, 2.0],
            [1.0, 0.0, 2.0],
        ],
        edges: Vec::new(),
        face_offsets: vec![0, 4, 8],
        corner_verts: vec![0, 2, 3, 1, 2, 4, 5, 3],
        uvs: vec![
            [0.0, 0.0],
            [0.0, 0.5],
            [1.0, 0.5],
            [1.0, 0.0],
            [0.0, 0.5],
            [0.0, 1.0],
            [1.0, 1.0],
            [1.0, 0.5],
        ],
        material_indices: vec![0, 0],
        sharp_face: vec![false, true],
        sharp_edge: Vec::new(),
    }
}

/// Build a two-bone armature ("Lower" [0,0,0]->[0,0,1], "Upper" [0,0,1]->[0,0,2])
/// and rotate "Upper" by `upper_rx_radians` around X.
fn create_two_bone_rig(
    engine: &mut NativeEngine,
    name: &str,
    upper_rx_radians: f32,
) -> Result<(Handle, Handle)> {
    let master = engine
        .ptr(engine.active_scene()?, "master_collection")?
        .expect("scene master collection");
    let arm_data = engine.create(Kind::Armature, &format!("{name}Data"))?;
    let lower = engine.create_bone(arm_data, "Lower", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None)?;
    let _upper =
        engine.create_bone(arm_data, "Upper", [0.0, 0.0, 1.0], [0.0, 0.0, 2.0], Some(lower))?;
    let rig_obj = engine.create_object(name, Some(arm_data))?;
    let _ = engine.link_object(master, rig_obj);
    engine.sync_armature_poses(arm_data)?;

    let pose = engine
        .ptr(rig_obj, "pose")?
        .expect("synced pose on armature object");
    for pbone in engine.collection_items(pose, "bones")? {
        if engine.get_json(pbone, "name")?.as_str() == Some("Upper") {
            engine.set_str(pbone, "rotation_mode", "XYZ")?;
            engine.set_vec(pbone, "rotation_euler", &[upper_rx_radians, 0.0, 0.0])?;
        }
    }
    Ok((rig_obj, arm_data))
}

fn attach_armature_modifier(
    engine: &mut NativeEngine,
    mesh_obj: Handle,
    rig_obj: Handle,
) -> Result<Handle> {
    let arm_mod = engine.create_modifier(mesh_obj, "ARMATURE", "Armature")?;
    engine.set_ptr(arm_mod, "object", Some(rig_obj))?;
    Ok(arm_mod)
}

fn assert_vec3_close(got: [f32; 3], exp: [f32; 3], tol: f32, label: &str) {
    let d = Vec3::from(got).distance(Vec3::from(exp));
    assert!(
        d <= tol,
        "{label}: got {got:?}, expected {exp:?} (diff {d} > {tol})"
    );
}

fn assert_vec2_close(got: [f32; 2], exp: [f32; 2], tol: f32, label: &str) {
    let dx = (got[0] - exp[0]).abs();
    let dy = (got[1] - exp[1]).abs();
    assert!(
        dx <= tol && dy <= tol,
        "{label}: got {got:?}, expected {exp:?} (tol {tol})"
    );
}

#[test]
fn vgroup_weights_topology_and_nearest_drive_live_armature_garment() -> Result<()> {
    let mut engine = empty_engine()?;
    let (rig_obj, _) = create_two_bone_rig(&mut engine, "Rig", std::f32::consts::FRAC_PI_2)?;

    let body_geom = quad_strip_z();
    let body = upload_geometry(&mut engine, "Body", &body_geom)?;
    engine.vertex_group_new(body, "Lower")?;
    engine.vertex_group_new(body, "Upper")?;
    engine.foreach_set_floats(
        body,
        "vertex_groups.Lower",
        "weights",
        &[1.0, 1.0, 0.5, 0.5, 0.0, 0.0],
    )?;
    engine.foreach_set_floats(
        body,
        "vertex_groups.Upper",
        "weights",
        &[0.0, 0.0, 0.5, 0.5, 1.0, 1.0],
    )?;
    attach_armature_modifier(&mut engine, body, rig_obj)?;

    // Garment A: identical topology, ZERO authored vertex groups, [DATA_TRANSFER(TOPOLOGY), ARMATURE].
    let garment_topo = upload_geometry(&mut engine, "GarmentTopo", &body_geom)?;
    let dt_topo = engine.create_modifier(garment_topo, "DATA_TRANSFER", "Transfer")?;
    engine.set_data_transfer_object(dt_topo, Some(body))?;
    engine.set_json(dt_topo, "data_types_verts", json!(["VGROUP_WEIGHTS"]))?;
    engine.set_str(dt_topo, "vert_mapping", "TOPOLOGY")?;
    attach_armature_modifier(&mut engine, garment_topo, rig_obj)?;

    // Note: Body has an ARMATURE modifier, so when DATA_TRANSFER evaluates Body via target_mesh,
    // Body is already posed if its ARMATURE is active; disable Body's ARMATURE for rest-space transfer,
    // or test against analytical posed coordinates! Let's verify analytical posed coordinates AND
    // disable Body's ARMATURE on a rest donor so TOPOLOGY and NEAREST match exact analytical skinning!
    let body_arm = engine.find_modifier(body, "Armature")?;
    engine.set_bool(body_arm, "show_render", false)?;

    assert_eq!(engine.mesh_stack_decline(garment_topo)?, None);
    let eval_topo = engine.evaluated_mesh_named("GarmentTopo")?;
    // Analytical skinning for Rx(+90 deg) around pivot (0, 0, 1):
    // Rx(+90) maps (x, y, z) around (0,0,1) to (x, -(z-1), 1 + y).
    // z=0 (100% Lower): (x, 0, 0)
    // z=1 (50% Lower, 50% Upper): pivot (x, 0, 1) -> (x, 0, 1)
    // z=2 (100% Upper): (x, -(2-1), 1 + 0) = (x, -1, 1)
    assert_vec3_close(eval_topo.positions[0], [0.0, 0.0, 0.0], 1e-5, "topo v0");
    assert_vec3_close(eval_topo.positions[2], [0.0, 0.0, 1.0], 1e-5, "topo v2");
    assert_vec3_close(eval_topo.positions[4], [0.0, -1.0, 1.0], 1e-5, "topo v4");
    assert_vec3_close(eval_topo.positions[5], [1.0, -1.0, 1.0], 1e-5, "topo v5");

    // Re-enable Body's ARMATURE with a rest copy to prove 100% differential parity against direct ARMATURE!
    let direct_body = upload_geometry(&mut engine, "DirectBody", &body_geom)?;
    engine.vertex_group_new(direct_body, "Lower")?;
    engine.vertex_group_new(direct_body, "Upper")?;
    engine.foreach_set_floats(
        direct_body,
        "vertex_groups.Lower",
        "weights",
        &[1.0, 1.0, 0.5, 0.5, 0.0, 0.0],
    )?;
    engine.foreach_set_floats(
        direct_body,
        "vertex_groups.Upper",
        "weights",
        &[0.0, 0.0, 0.5, 0.5, 1.0, 1.0],
    )?;
    attach_armature_modifier(&mut engine, direct_body, rig_obj)?;
    let eval_direct = engine.evaluated_mesh_named("DirectBody")?;
    for (i, (&got, &exp)) in eval_topo
        .positions
        .iter()
        .zip(&eval_direct.positions)
        .enumerate()
    {
        assert_vec3_close(got, exp, 1e-5, &format!("direct vs dt+arm vertex {i}"));
    }

    // Garment B: reversed vertex ordering + slight normal offset y = 0.02, using NEAREST.
    let mut reversed_geom = MeshGeometry {
        positions: body_geom
            .positions
            .iter()
            .rev()
            .map(|&[x, y, z]| [x, y + 0.02, z])
            .collect(),
        edges: Vec::new(),
        face_offsets: vec![0, 4, 8],
        corner_verts: vec![5, 3, 2, 4, 3, 1, 0, 2],
        uvs: Vec::new(),
        material_indices: Vec::new(),
        sharp_face: vec![false, false],
        sharp_edge: Vec::new(),
    };
    let _ = &mut reversed_geom;
    let garment_near = upload_geometry(&mut engine, "GarmentNearest", &reversed_geom)?;
    let dt_near = engine.create_modifier(garment_near, "DATA_TRANSFER", "Transfer")?;
    engine.set_str(dt_near, "object", "Body")?;
    engine.set_json(dt_near, "data_types_verts", json!(["VGROUP_WEIGHTS"]))?;
    engine.set_str(dt_near, "vert_mapping", "NEAREST")?;
    attach_armature_modifier(&mut engine, garment_near, rig_obj)?;

    assert_eq!(engine.mesh_stack_decline(garment_near)?, None);
    let eval_near = engine.evaluated_mesh_named("GarmentNearest")?;
    // Vertex 0 of GarmentNearest was (1.0, 0.02, 2.0) -> maps to Body v5 (100% Upper):
    // Rx(+90) around (0,0,1) maps (1.0, 0.02, 2.0) -> (1.0, -1.0, 1.02).
    assert_vec3_close(eval_near.positions[0], [1.0, -1.0, 1.02], 1e-5, "nearest v0");
    // Vertex 5 of GarmentNearest was (0.0, 0.02, 0.0) -> maps to Body v0 (100% Lower): unchanged!
    assert_vec3_close(eval_near.positions[5], [0.0, 0.02, 0.0], 1e-5, "nearest v5");
    Ok(())
}

#[test]
fn vgroup_weights_polyinterp_nearest_and_projected_face_interpolated() -> Result<()> {
    let mut engine = empty_engine()?;
    let (rig_obj, _) = create_two_bone_rig(&mut engine, "Rig", std::f32::consts::FRAC_PI_2)?;

    // Single source quad z in [0, 2], x in [0, 1], y = 0, normal +Y:
    // z=0 has Lower=1, Upper=0; z=2 has Lower=0, Upper=1.
    let src_geom = MeshGeometry {
        positions: vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 2.0],
            [1.0, 0.0, 2.0],
        ],
        edges: Vec::new(),
        face_offsets: vec![0, 4],
        corner_verts: vec![0, 2, 3, 1],
        uvs: Vec::new(),
        material_indices: Vec::new(),
        sharp_face: vec![false],
        sharp_edge: Vec::new(),
    };
    let src = upload_geometry(&mut engine, "Donor", &src_geom)?;
    engine.vertex_group_new(src, "Lower")?;
    engine.vertex_group_new(src, "Upper")?;
    engine.foreach_set_floats(src, "vertex_groups.Lower", "weights", &[1.0, 1.0, 0.0, 0.0])?;
    engine.foreach_set_floats(src, "vertex_groups.Upper", "weights", &[0.0, 0.0, 1.0, 1.0])?;

    // Garment with interior vertices at z = 0.5, z = 1.0, z = 1.5 (offset at y = 0.1)
    // AND an off-side flap at x in [3.0, 4.0] (outside Donor's X=[0, 1] projection!).
    let dst_geom = MeshGeometry {
        positions: vec![
            [0.25, 0.1, 0.5],
            [0.75, 0.1, 0.5],
            [0.25, 0.1, 1.5],
            [0.75, 0.1, 1.5],
            // Disjoint second quad far outside Donor's X projection (x in [3, 4]):
            [3.0, 0.1, 1.5],
            [4.0, 0.1, 1.5],
            [3.0, 0.1, 2.0],
            [4.0, 0.1, 2.0],
        ],
        edges: Vec::new(),
        face_offsets: vec![0, 4, 8],
        corner_verts: vec![0, 2, 3, 1, 4, 6, 7, 5],
        uvs: Vec::new(),
        material_indices: Vec::new(),
        sharp_face: vec![false, false],
        sharp_edge: Vec::new(),
    };

    // 1) POLYINTERP_NEAREST: interpolates barycentrically at z=0.5 (Lower=0.75, Upper=0.25)
    //    and z=1.5 (Lower=0.25, Upper=0.75), AND clamps x=[3,4] to closest edge x=1!
    let g_nearest = upload_geometry(&mut engine, "GarmentPolyInterp", &dst_geom)?;
    let dt1 = engine.create_modifier(g_nearest, "DATA_TRANSFER", "DT")?;
    engine.set_data_transfer_object(dt1, Some(src))?;
    engine.set_json(dt1, "data_types_verts", json!(["VGROUP_WEIGHTS"]))?;
    engine.set_str(dt1, "vert_mapping", "POLYINTERP_NEAREST")?;
    attach_armature_modifier(&mut engine, g_nearest, rig_obj)?;

    assert_eq!(engine.mesh_stack_decline(g_nearest)?, None);
    let eval1 = engine.evaluated_mesh_named("GarmentPolyInterp")?;
    // At z=0.5, y=0.1: Lower keeps (0.25, 0.1, 0.5); Upper maps (0.25, 0.1, 0.5) -> (0.25, -(0.5-1), 1+0.1) = (0.25, 0.5, 1.1).
    // Linear blend 0.75 * Lower + 0.25 * Upper = (0.25, 0.75*0.1 + 0.25*0.5, 0.75*0.5 + 0.25*1.1) = (0.25, 0.2, 0.65)!
    assert_vec3_close(eval1.positions[0], [0.25, 0.2, 0.65], 1e-5, "polyinterp z=0.5");
    // At z=1.5, y=0.1: Lower keeps (0.25, 0.1, 1.5); Upper maps -> (0.25, -0.5, 1.1).
    // Linear blend 0.25 * Lower + 0.75 * Upper = (0.25, 0.025 - 0.375, 0.375 + 0.825) = (0.25, -0.35, 1.2)!
    assert_vec3_close(eval1.positions[2], [0.25, -0.35, 1.2], 1e-5, "polyinterp z=1.5");
    // Flap vertex 6 at (3.0, 0.1, 2.0) clamped to Donor corner (1, 0, 2) -> Upper=1.0 -> deformed!
    assert_vec3_close(eval1.positions[6], [3.0, -1.0, 1.1], 1e-5, "polyinterp clamped flap");

    // 2) PROJECTED_FACE_INTERPOLATED (POLYINTERP_VNORPROJ):
    //    Quad 0 at y = +0.1 has normal +Y; bidirectional raycast (-Y direction!) hits Donor at y = 0!
    //    Quad 1 at x in [3, 4] has normal +Y; rays along +-Y MISS Donor completely, leaving Quad 1 untouched!
    let g_proj = upload_geometry(&mut engine, "GarmentProj", &dst_geom)?;
    let dt2 = engine.create_modifier(g_proj, "DATA_TRANSFER", "DT")?;
    engine.set_data_transfer_object(dt2, Some(src))?;
    engine.set_json(dt2, "data_types_verts", json!(["VGROUP_WEIGHTS"]))?;
    engine.set_str(dt2, "vert_mapping", "POLYINTERP_VNORPROJ")?;
    attach_armature_modifier(&mut engine, g_proj, rig_obj)?;

    assert_eq!(engine.mesh_stack_decline(g_proj)?, None);
    let eval2 = engine.evaluated_mesh_named("GarmentProj")?;
    assert_vec3_close(eval2.positions[0], [0.25, 0.2, 0.65], 1e-5, "vnorproj hit z=0.5");
    assert_vec3_close(eval2.positions[2], [0.25, -0.35, 1.2], 1e-5, "vnorproj hit z=1.5");
    // Missed rays on Quad 1 -> 0 weights -> untouched at rest coordinates!
    assert_vec3_close(eval2.positions[4], [3.0, 0.1, 1.5], 1e-5, "vnorproj miss v4");
    assert_vec3_close(eval2.positions[6], [3.0, 0.1, 2.0], 1e-5, "vnorproj miss v6");
    Ok(())
}

#[test]
fn vgroup_layer_selection_bone_deform_bone_select_and_index_dst() -> Result<()> {
    let mut engine = empty_engine()?;
    let (rig_obj, arm_data) = create_two_bone_rig(&mut engine, "RigSel", std::f32::consts::FRAC_PI_2)?;
    // Add a non-deform helper bone "Helper" that is also rotated, to prove BONE_DEFORM excludes it!
    let helper_bone =
        engine.create_bone(arm_data, "Helper", [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], None)?;
    engine.set_bool(helper_bone, "use_deform", false)?;
    engine.sync_armature_poses(arm_data)?;

    let geom = quad_strip_z();
    let donor = upload_geometry(&mut engine, "DonorRig", &geom)?;
    engine.vertex_group_new(donor, "Helper")?;
    engine.vertex_group_new(donor, "Lower")?;
    engine.vertex_group_new(donor, "Upper")?;
    engine.foreach_set_floats(donor, "vertex_groups.Helper", "weights", &[1.0; 6])?;
    engine.foreach_set_floats(
        donor,
        "vertex_groups.Lower",
        "weights",
        &[1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
    )?;
    engine.foreach_set_floats(
        donor,
        "vertex_groups.Upper",
        "weights",
        &[0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
    )?;
    // Donor needs an Armature modifier referencing RigSel so BONE_DEFORM / BONE_SELECT find the rig
    // (keep show_viewport=true, show_render=false so donor stays in rest pose while associating RigSel).
    let donor_arm = attach_armature_modifier(&mut engine, donor, rig_obj)?;
    engine.set_bool(donor_arm, "show_render", false)?;

    // Test BONE_SELECT: select ONLY "Upper" bone on RigSel!
    let upper_bone = engine.find_bone(arm_data, "Upper")?;
    engine.set_bool(upper_bone, "select", true)?;

    let dst_sel = upload_geometry(&mut engine, "DstBoneSelect", &geom)?;
    let dt_sel = engine.create_modifier(dst_sel, "DATA_TRANSFER", "DT")?;
    engine.set_data_transfer_object(dt_sel, Some(donor))?;
    engine.set_json(dt_sel, "data_types_verts", json!(["VGROUP_WEIGHTS"]))?;
    engine.set_str(dt_sel, "vert_mapping", "TOPOLOGY")?;
    engine.set_str(dt_sel, "layers_vgroup_select_src", "BONE_SELECT")?;
    engine.set_str(dt_sel, "layers_vgroup_select_dst", "NAME")?;
    attach_armature_modifier(&mut engine, dst_sel, rig_obj)?;

    assert_eq!(engine.mesh_stack_decline(dst_sel)?, None);
    let eval_sel = engine.evaluated_mesh_named("DstBoneSelect")?;
    // Top vertices (4, 5) received "Upper" and rotated; bottom vertices stayed at rest.
    assert_vec3_close(eval_sel.positions[4], [0.0, -1.0, 1.0], 1e-5, "bone_select upper");
    assert_vec3_close(eval_sel.positions[0], [0.0, 0.0, 0.0], 1e-5, "bone_select lower untouched");

    // Test BONE_DEFORM + INDEX destination mapping:
    let dst_def = upload_geometry(&mut engine, "DstBoneDeform", &geom)?;
    let dt_def = engine.create_modifier(dst_def, "DATA_TRANSFER", "DT")?;
    engine.set_data_transfer_object(dt_def, Some(donor))?;
    engine.set_json(dt_def, "data_types_verts", json!(["VGROUP_WEIGHTS"]))?;
    engine.set_str(dt_def, "vert_mapping", "TOPOLOGY")?;
    engine.set_str(dt_def, "layers_vgroup_select_src", "BONE_DEFORM")?;
    engine.set_str(dt_def, "layers_vgroup_select_dst", "INDEX")?;
    attach_armature_modifier(&mut engine, dst_def, rig_obj)?;

    assert_eq!(engine.mesh_stack_decline(dst_def)?, None);
    let eval_def = engine.evaluated_mesh_named("DstBoneDeform")?;
    assert_vec3_close(eval_def.positions[4], [0.0, -1.0, 1.0], 1e-5, "bone_deform upper");

    // Test single vertex group selection by dynamic group name -> mapped into pre-existing group by INDEX!
    let dst_single = upload_geometry(&mut engine, "DstSingleGroup", &geom)?;
    let dt_single = engine.create_modifier(dst_single, "DATA_TRANSFER", "DT")?;
    engine.set_data_transfer_object(dt_single, Some(donor))?;
    engine.set_json(dt_single, "data_types_verts", json!(["VGROUP_WEIGHTS"]))?;
    engine.set_str(dt_single, "vert_mapping", "TOPOLOGY")?;
    engine.set_str(dt_single, "layers_vgroup_select_src", "Upper")?;
    engine.set_str(dt_single, "layers_vgroup_select_dst", "NAME")?;
    assert_eq!(engine.get_json(dt_single, "layers_vgroup_select_src")?, json!("Upper"));
    attach_armature_modifier(&mut engine, dst_single, rig_obj)?;
    let eval_single = engine.evaluated_mesh_named("DstSingleGroup")?;
    assert_vec3_close(eval_single.positions[5], [1.0, -1.0, 1.0], 1e-5, "single named vgroup");
    Ok(())
}

#[test]
fn uv_transfer_across_topology_nearest_polyinterp_and_projected() -> Result<()> {
    let mut engine = empty_engine()?;

    // Source quad in X-Y plane at z = 0: [0, 2] x [0, 2], UVs [0, 1] x [0, 1].
    let src_geom = MeshGeometry {
        positions: vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 2.0, 0.0],
            [0.0, 2.0, 0.0],
        ],
        edges: Vec::new(),
        face_offsets: vec![0, 4],
        corner_verts: vec![0, 1, 2, 3],
        uvs: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        material_indices: Vec::new(),
        sharp_face: vec![false],
        sharp_edge: Vec::new(),
    };
    let src = upload_geometry(&mut engine, "UvSrc", &src_geom)?;
    // Add a second named UV map "DetailUV" scaled by 4x!
    engine.mesh_attribute_set(
        src,
        "DetailUV",
        MeshAttributeDomain::Corner,
        MeshAttributeType::Float2,
        MeshAttributeValues::Floats(&[0.0, 0.0, 4.0, 0.0, 4.0, 4.0, 0.0, 4.0]),
    )?;

    // 1) TOPOLOGY onto a UV-less quad (creates missing UV layers automatically!).
    let mut bare_quad = src_geom.clone();
    bare_quad.uvs.clear();
    let dst_topo = upload_geometry(&mut engine, "UvTopo", &bare_quad)?;
    let dt_topo = engine.create_modifier(dst_topo, "DATA_TRANSFER", "DT")?;
    engine.set_data_transfer_object(dt_topo, Some(src))?;
    engine.set_json(dt_topo, "data_types_loops", json!(["UV"]))?;
    engine.set_str(dt_topo, "loop_mapping", "TOPOLOGY")?;
    engine.set_str(dt_topo, "layers_uv_select_src", "DetailUV")?;
    engine.set_str(dt_topo, "layers_uv_select_dst", "NAME")?;

    assert_eq!(engine.mesh_stack_decline(dst_topo)?, None);
    let eval_topo = engine.evaluated_mesh_named("UvTopo")?;
    // Two triangles from quad [0, 1, 2, 3] -> 6 corners with DetailUV in [0..4]!
    assert_eq!(eval_topo.uvs.len(), 6);
    assert!(
        eval_topo
            .uvs
            .iter()
            .any(|uv| (uv[0] - 4.0).abs() < 1e-5 && (uv[1] - 4.0).abs() < 1e-5),
        "expected DetailUV (4, 4) in {:?}",
        eval_topo.uvs
    );

    // 2) NEAREST_POLYNOR: shifted quad at z = 0.25 with rotated corner start [1, 2, 3, 0].
    let shifted_quad = MeshGeometry {
        positions: vec![
            [0.0, 0.0, 0.25],
            [2.0, 0.0, 0.25],
            [2.0, 2.0, 0.25],
            [0.0, 2.0, 0.25],
        ],
        edges: Vec::new(),
        face_offsets: vec![0, 4],
        corner_verts: vec![1, 2, 3, 0],
        uvs: Vec::new(),
        material_indices: Vec::new(),
        sharp_face: vec![false],
        sharp_edge: Vec::new(),
    };
    let dst_near = upload_geometry(&mut engine, "UvNearest", &shifted_quad)?;
    let dt_near = engine.create_modifier(dst_near, "DATA_TRANSFER", "DT")?;
    engine.set_data_transfer_object(dt_near, Some(src))?;
    engine.set_json(dt_near, "data_types_loops", json!(["UV"]))?;
    engine.set_str(dt_near, "loop_mapping", "NEAREST_POLYNOR")?;
    engine.set_str(dt_near, "layers_uv_select_src", "ACTIVE")?;

    assert_eq!(engine.mesh_stack_decline(dst_near)?, None);
    let eval_near = engine.evaluated_mesh_named("UvNearest")?;
    for (tri, uv_tri) in eval_near.triangles.iter().zip(eval_near.uvs.as_chunks::<3>().0) {
        for (&vi, &uv) in tri.iter().zip(uv_tri) {
            let p = eval_near.positions[vi as usize];
            assert_vec2_close(uv, [p[0] * 0.5, p[1] * 0.5], 1e-5, "nearest_polynor uv");
        }
    }

    // 3) POLYINTERP_NEAREST: smaller interior quad [0.5, 1.5] x [0.5, 1.5] at z = 0.5
    //    must receive exact interpolated UVs [0.25, 0.75] x [0.25, 0.75]!
    let inner_quad = MeshGeometry {
        positions: vec![
            [0.5, 0.5, 0.5],
            [1.5, 0.5, 0.5],
            [1.5, 1.5, 0.5],
            [0.5, 1.5, 0.5],
        ],
        edges: Vec::new(),
        face_offsets: vec![0, 4],
        corner_verts: vec![0, 1, 2, 3],
        uvs: Vec::new(),
        material_indices: Vec::new(),
        sharp_face: vec![false],
        sharp_edge: Vec::new(),
    };
    let dst_interp = upload_geometry(&mut engine, "UvPolyInterp", &inner_quad)?;
    let dt_interp = engine.create_modifier(dst_interp, "DATA_TRANSFER", "DT")?;
    engine.set_data_transfer_object(dt_interp, Some(src))?;
    engine.set_json(dt_interp, "data_types_loops", json!(["UV"]))?;
    engine.set_str(dt_interp, "loop_mapping", "POLYINTERP_NEAREST")?;
    engine.set_str(dt_interp, "layers_uv_select_src", "ACTIVE")?;

    assert_eq!(engine.mesh_stack_decline(dst_interp)?, None);
    let eval_interp = engine.evaluated_mesh_named("UvPolyInterp")?;
    for (tri, uv_tri) in eval_interp
        .triangles
        .iter()
        .zip(eval_interp.uvs.as_chunks::<3>().0)
    {
        for (&vi, &uv) in tri.iter().zip(uv_tri) {
            let p = eval_interp.positions[vi as usize];
            assert_vec2_close(uv, [p[0] * 0.5, p[1] * 0.5], 1e-5, "polyinterp uv");
        }
    }

    // 4) PROJECTED_FACE_INTERPOLATED (POLYINTERP_LNORPROJ):
    //    Two quads with authored default UVs = [9.0, 9.0]:
    //    - Face 0 over [0.5, 1.5]^2 at z = -0.4 (bidirectional +Z/-Z ray hits UvSrc at z = 0!)
    //    - Face 1 over [5.0, 6.0]^2 at z = -0.4 (bidirectional ray misses -> keeps [9.0, 9.0]!)
    let proj_quads = MeshGeometry {
        positions: vec![
            [0.5, 0.5, -0.4],
            [1.5, 0.5, -0.4],
            [1.5, 1.5, -0.4],
            [0.5, 1.5, -0.4],
            [5.0, 5.0, -0.4],
            [6.0, 5.0, -0.4],
            [6.0, 6.0, -0.4],
            [5.0, 6.0, -0.4],
        ],
        edges: Vec::new(),
        face_offsets: vec![0, 4, 8],
        corner_verts: vec![0, 1, 2, 3, 4, 5, 6, 7],
        uvs: vec![[9.0, 9.0]; 8],
        material_indices: Vec::new(),
        sharp_face: vec![true, true],
        sharp_edge: Vec::new(),
    };
    let dst_proj = upload_geometry(&mut engine, "UvProj", &proj_quads)?;
    let dt_proj = engine.create_modifier(dst_proj, "DATA_TRANSFER", "DT")?;
    engine.set_data_transfer_object(dt_proj, Some(src))?;
    engine.set_json(dt_proj, "data_types_loops", json!(["UV"]))?;
    engine.set_str(dt_proj, "loop_mapping", "POLYINTERP_LNORPROJ")?;
    engine.set_str(dt_proj, "layers_uv_select_src", "ACTIVE")?;

    assert_eq!(engine.mesh_stack_decline(dst_proj)?, None);
    let eval_proj = engine.evaluated_mesh_named("UvProj")?;
    for (tri, uv_tri) in eval_proj
        .triangles
        .iter()
        .zip(eval_proj.uvs.as_chunks::<3>().0)
    {
        for (&vi, &uv) in tri.iter().zip(uv_tri) {
            let p = eval_proj.positions[vi as usize];
            if p[0] < 3.0 {
                assert_vec2_close(uv, [p[0] * 0.5, p[1] * 0.5], 1e-5, "lnorproj hit uv");
            } else {
                assert_vec2_close(uv, [9.0, 9.0], 1e-5, "lnorproj miss uv untouched");
            }
        }
    }
    Ok(())
}

#[test]
fn custom_normal_transfer_respects_use_object_transform_true_vs_false() -> Result<()> {
    let mut engine = empty_engine()?;

    // Source plane tilted in local space: normal pointing along (+1/sqrt(2), 0, +1/sqrt(2)) in Src local space.
    // v0=(0,0,0), v1=(0,1,0), v2=(-1,1,1), v3=(-1,0,1):
    // edge1 = (0,1,0), edge2 = (-1,1,1) -> (0,1,0) x (-1,1,1) = (1, 0, 1) -> unit = (0.70710678, 0, 0.70710678).
    let tilted = MeshGeometry {
        positions: vec![
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 1.0, 1.0],
            [-1.0, 0.0, 1.0],
        ],
        edges: Vec::new(),
        face_offsets: vec![0, 4],
        corner_verts: vec![0, 1, 2, 3],
        uvs: Vec::new(),
        material_indices: Vec::new(),
        sharp_face: vec![false],
        sharp_edge: Vec::new(),
    };
    let src = upload_geometry(&mut engine, "NormalSrc", &tilted)?;
    // Rotate NormalSrc by +90 degrees around Z in world space!
    // Rz(+90 deg) maps local normal (+s, 0, +s) to world normal (0, +s, +s) where s = 1/sqrt(2).
    engine.set_vec(src, "rotation_euler", &[0.0, 0.0, std::f32::consts::FRAC_PI_2])?;

    // Destination flat horizontal quad in X-Y plane (unrotated in world space, local == world, authored normal = +Z).
    let flat_dst = MeshGeometry {
        positions: vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        edges: Vec::new(),
        face_offsets: vec![0, 4],
        corner_verts: vec![0, 1, 2, 3],
        uvs: Vec::new(),
        material_indices: Vec::new(),
        sharp_face: vec![true],
        sharp_edge: Vec::new(),
    };

    let s = std::f32::consts::FRAC_1_SQRT_2;

    // Case 1: use_object_transform = true -> destination receives world-aligned normal (0, +s, +s)!
    let dst_global = upload_geometry(&mut engine, "DstGlobalNormal", &flat_dst)?;
    let dt_global = engine.create_modifier(dst_global, "DATA_TRANSFER", "DT")?;
    engine.set_data_transfer_object(dt_global, Some(src))?;
    engine.set_json(dt_global, "data_types_loops", json!(["CUSTOM_NORMAL"]))?;
    engine.set_str(dt_global, "loop_mapping", "TOPOLOGY")?;
    engine.set_bool(dt_global, "use_object_transform", true)?;

    assert_eq!(engine.mesh_stack_decline(dst_global)?, None);
    let eval_global = engine.evaluated_mesh_named("DstGlobalNormal")?;
    assert!(eval_global.corner_normals);
    assert_eq!(eval_global.normals.len(), 6);
    for (i, &n) in eval_global.normals.iter().enumerate() {
        assert!((Vec3::from(n).length() - 1.0).abs() < 1e-5);
        assert_vec3_close(n, [0.0, s, s], 1e-4, &format!("global custom normal {i}"));
    }

    // Case 2: use_object_transform = false -> destination receives raw source local normal (+s, 0, +s)!
    let dst_local = upload_geometry(&mut engine, "DstLocalNormal", &flat_dst)?;
    let dt_local = engine.create_modifier(dst_local, "DATA_TRANSFER", "DT")?;
    engine.set_data_transfer_object(dt_local, Some(src))?;
    engine.set_json(dt_local, "data_types_loops", json!(["CUSTOM_NORMAL"]))?;
    engine.set_str(dt_local, "loop_mapping", "TOPOLOGY")?;
    engine.set_bool(dt_local, "use_object_transform", false)?;

    assert_eq!(engine.mesh_stack_decline(dst_local)?, None);
    let eval_local = engine.evaluated_mesh_named("DstLocalNormal")?;
    assert!(eval_local.corner_normals);
    for (i, &n) in eval_local.normals.iter().enumerate() {
        assert!((Vec3::from(n).length() - 1.0).abs() < 1e-5);
        assert_vec3_close(n, [s, 0.0, s], 1e-4, &format!("local custom normal {i}"));
    }
    Ok(())
}

#[test]
fn poly_smooth_and_material_transfer_across_mappings() -> Result<()> {
    let mut engine = empty_engine()?;
    let mat0 = engine.create(Kind::Material, "MatZero")?;
    let mat1 = engine.create(Kind::Material, "MatOne")?;
    let mat2 = engine.create(Kind::Material, "MatTwo")?;

    // Donor strip with 2 faces:
    // Face 0 (z in [0, 1]): smooth (sharp_face = false), material = 1
    // Face 1 (z in [1, 2]): flat   (sharp_face = true),  material = 2
    let mut src_geom = quad_strip_z();
    src_geom.sharp_face = vec![false, true];
    src_geom.material_indices = vec![1, 2];
    let src = upload_geometry_with_materials(&mut engine, "PolyDonor", &src_geom, &[mat0, mat1, mat2])?;

    // Destination strip offset to y = 0.3, plus a 3rd face at z in [4, 5] (ray miss in PNORPROJ!).
    // Authored: all smooth (sharp_face = false -> tri_flags = 1), all material 0.
    let dst_geom = MeshGeometry {
        positions: vec![
            [0.0, 0.3, 0.0],
            [1.0, 0.3, 0.0],
            [0.0, 0.3, 1.0],
            [1.0, 0.3, 1.0],
            [0.0, 0.3, 2.0],
            [1.0, 0.3, 2.0],
            [0.0, 0.3, 4.0],
            [1.0, 0.3, 4.0],
            [0.0, 0.3, 5.0],
            [1.0, 0.3, 5.0],
        ],
        edges: Vec::new(),
        face_offsets: vec![0, 4, 8, 12],
        corner_verts: vec![0, 2, 3, 1, 2, 4, 5, 3, 6, 8, 9, 7],
        uvs: Vec::new(),
        material_indices: vec![0, 0, 0],
        sharp_face: vec![false, false, false],
        sharp_edge: Vec::new(),
    };
    let dst = upload_geometry_with_materials(&mut engine, "PolyDst", &dst_geom, &[mat0, mat1, mat2])?;

    let dt = engine.create_modifier(dst, "DATA_TRANSFER", "DT")?;
    engine.set_data_transfer_object(dt, Some(src))?;
    engine.set_json(dt, "data_types_polys", json!(["POLY_SMOOTH", "MATERIAL"]))?;
    engine.set_str(dt, "poly_mapping", "POLYINTERP_PNORPROJ")?;

    assert_eq!(engine.mesh_stack_decline(dst)?, None);
    let eval = engine.evaluated_mesh_named("PolyDst")?;
    // 3 quads -> 6 triangles (2 per quad):
    // Quad 0 (tris 0..2): hit Donor Face 0 -> smooth (flag = 1), material = 1
    // Quad 1 (tris 2..4): hit Donor Face 1 -> flat   (flag = 0), material = 2
    // Quad 2 (tris 4..6): ray miss         -> kept   (flag = 1), material = 0
    assert_eq!(eval.tri_material, vec![1, 1, 2, 2, 0, 0]);
    assert_eq!(eval.tri_flags, vec![1, 1, 0, 0, 1, 1]);

    // Switch to NEAREST: Quad 2 at z in [4, 5] now maps to nearest Donor Face 1 (flat, material = 2)!
    engine.set_str(dt, "poly_mapping", "NEAREST")?;
    let eval_near = engine.evaluated_mesh_named("PolyDst")?;
    assert_eq!(eval_near.tri_material, vec![1, 1, 2, 2, 2, 2]);
    assert_eq!(eval_near.tri_flags, vec![1, 1, 0, 0, 0, 0]);
    Ok(())
}

#[test]
fn max_distance_vgroup_mask_inversion_and_all_mix_modes() -> Result<()> {
    let mut engine = empty_engine()?;
    let (rig_obj, _) = create_two_bone_rig(&mut engine, "RigMix", std::f32::consts::FRAC_PI_2)?;

    // Donor quad at y = 0, z in [1, 2] with Upper = 0.6 on all 4 vertices.
    let src_geom = MeshGeometry {
        positions: vec![
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 0.0, 2.0],
            [0.0, 0.0, 2.0],
        ],
        edges: Vec::new(),
        face_offsets: vec![0, 4],
        corner_verts: vec![0, 1, 2, 3],
        uvs: vec![[0.8, 0.4]; 4],
        material_indices: vec![0],
        sharp_face: vec![true],
        sharp_edge: Vec::new(),
    };
    let src = upload_geometry(&mut engine, "MixDonor", &src_geom)?;
    engine.vertex_group_new(src, "Upper")?;
    engine.foreach_set_floats(src, "vertex_groups.Upper", "weights", &[0.6, 0.6, 0.6, 0.6])?;

    // Destination has 2 vertices at z=2 near y=0 (y = 0.2, distance 0.2) and 2 vertices far (y = 1.5, distance 1.5).
    // All 4 vertices start with Lower = 1.0, Upper = 0.4.
    // Note: Rig armature deform normalizes (Lower, Upper) weights per vertex, so if Lower = 0.5 and Upper = w_u,
    // effective Upper share is w_u / (0.5 + w_u). Even simpler: use a single-bone rig or Lower = 1.0 - Upper?
    // Wait: with ONLY ONE deforming bone ("Slide" translating +2.0 on X!) AND an Armature mask or 2nd fixed bone?
    // Even cleaner: let's test UV values directly for exact numeric verification of ALL 7 mix modes + mix_factor
    // AND test VGROUP_WEIGHTS with a 2-bone rig where Lower = 0.5 is constant so Upper weight w_u produces a strictly
    // monotonic, exact analytical position `frac = w_u / (0.5 + w_u)`!
    let dst_geom = MeshGeometry {
        positions: vec![
            [0.0, 0.2, 2.0],
            [1.0, 0.2, 2.0],
            [1.0, 1.5, 2.0],
            [0.0, 1.5, 2.0],
        ],
        edges: Vec::new(),
        face_offsets: vec![0, 4],
        corner_verts: vec![0, 1, 2, 3],
        uvs: vec![
            [0.2, 0.9],
            [0.7, 0.1],
            [0.4, 0.4],
            [0.4, 0.4],
        ],
        material_indices: vec![0],
        sharp_face: vec![false],
        sharp_edge: Vec::new(),
    };
    let dst = upload_geometry(&mut engine, "MixDst", &dst_geom)?;
    engine.vertex_group_new(dst, "Lower")?;
    engine.vertex_group_new(dst, "Upper")?;
    engine.vertex_group_new(dst, "Mask")?;
    engine.foreach_set_floats(dst, "vertex_groups.Lower", "weights", &[0.5, 0.5, 0.5, 0.5])?;
    engine.foreach_set_floats(dst, "vertex_groups.Upper", "weights", &[0.2, 0.8, 0.2, 0.2])?;
    // Mask: v0 = 1.0, v1 = 0.0, v2 = 1.0, v3 = 0.0
    engine.foreach_set_floats(dst, "vertex_groups.Mask", "weights", &[1.0, 0.0, 1.0, 0.0])?;

    let dt = engine.create_modifier(dst, "DATA_TRANSFER", "DT")?;
    engine.set_data_transfer_object(dt, Some(src))?;
    engine.set_json(dt, "data_types_verts", json!(["VGROUP_WEIGHTS"]))?;
    engine.set_json(dt, "data_types_loops", json!(["UV"]))?;
    engine.set_str(dt, "vert_mapping", "NEAREST")?;
    engine.set_str(dt, "loop_mapping", "NEAREST_POLYNOR")?;
    attach_armature_modifier(&mut engine, dst, rig_obj)?;

    // 1) Test max_distance = 0.5 (v0, v1 at dist 0.2 are within 0.5; v2, v3 at dist 1.5 are skipped!)
    engine.set_bool(dt, "use_max_distance", true)?;
    engine.set_f64(dt, "max_distance", 0.5)?;
    let eval_maxd = engine.evaluated_mesh_named("MixDst")?;
    // v0 got Upper = 0.6 (share = 0.6 / (0.5 + 0.6) = 6/11):
    // Lower keeps z = 2.0; Upper maps (0, 0.2, 2.0) -> (0, -1.0, 1.2).
    // Blended z for v0 = (5/11)*2.0 + (6/11)*1.2 = 17.2 / 11.0!
    assert!((eval_maxd.positions[0][2] - (17.2 / 11.0)).abs() < 1e-5);
    // v2 was skipped by max_distance -> kept Upper = 0.2 (share = 0.2 / 0.7 = 2/7):
    // Lower keeps z = 2.0; Upper maps (1, 1.5, 2.0) -> (1, -1.0, 2.5).
    // Blended z for v2 = (5/7)*2.0 + (2/7)*2.5 = 15.0 / 7.0!
    assert!((eval_maxd.positions[2][2] - (15.0 / 7.0)).abs() < 1e-5);

    // Disable max_distance so all 4 vertices are in range, then test vertex_group Mask + invert_vertex_group!
    engine.set_bool(dt, "use_max_distance", false)?;
    engine.set_str(dt, "vertex_group", "Mask")?;
    engine.set_bool(dt, "invert_vertex_group", false)?;
    let eval_mask = engine.evaluated_mesh_named("MixDst")?;
    // v0 (Mask=1) transferred Upper=0.6 -> z = 17.2 / 11.0;
    // v1 (Mask=0) kept Upper=0.8 (share = 0.8 / 1.3 = 8/13 -> z = (5*2.0 + 8*1.2)/13 = 19.6 / 13.0)!
    assert!((eval_mask.positions[0][2] - (17.2 / 11.0)).abs() < 1e-5);
    assert!((eval_mask.positions[1][2] - (19.6 / 13.0)).abs() < 1e-5);

    // Invert vertex group: now v0 (inv=0) keeps Upper=0.2 (share = 2/7 -> z = (5*2.0 + 2*1.2)/7 = 12.4 / 7.0),
    // and v1 (inv=1) receives Upper=0.6 (z = 17.2 / 11.0)!
    engine.set_bool(dt, "invert_vertex_group", true)?;
    let eval_inv = engine.evaluated_mesh_named("MixDst")?;
    assert!((eval_inv.positions[0][2] - (12.4 / 7.0)).abs() < 1e-5);
    assert!((eval_inv.positions[1][2] - (17.2 / 11.0)).abs() < 1e-5);

    // Clear mask and test all 7 mix_modes + mix_factor across weights and UVs!
    engine.set_str(dt, "vertex_group", "")?;
    engine.set_bool(dt, "invert_vertex_group", false)?;

    // Helper reading corner 0 UV (dst=[0.2, 0.9], src=[0.8, 0.4]) and corner 1 UV (dst=[0.7, 0.1], src=[0.8, 0.4])
    // Note quad [0, 1, 2, 3] triangulates to [0, 1, 2] and [0, 2, 3], so uvs[0] is corner 0 and uvs[1] is corner 1!
    let check_uv01 = |eng: &NativeEngine| -> Result<([f32; 2], [f32; 2])> {
        let ev = eng.evaluated_mesh_named("MixDst")?;
        let mut uv_v0 = None;
        let mut uv_v1 = None;
        for (tri, uv_tri) in ev.triangles.iter().zip(ev.uvs.as_chunks::<3>().0) {
            for (&vi, &uv) in tri.iter().zip(uv_tri) {
                if vi == 0 {
                    uv_v0 = Some(uv);
                } else if vi == 1 {
                    uv_v1 = Some(uv);
                }
            }
        }
        Ok((uv_v0.unwrap(), uv_v1.unwrap()))
    };

    // REPLACE with mix_factor = 0.5: dst + (src - dst)*0.5 -> v0=[0.5, 0.65]
    engine.set_str(dt, "mix_mode", "REPLACE")?;
    engine.set_f64(dt, "mix_factor", 0.5)?;
    let (uv0, _) = check_uv01(&engine)?;
    assert_vec2_close(uv0, [0.5, 0.65], 1e-5, "REPLACE 0.5");

    // MIX with mix_factor = 1.0: 0.5*(dst + src) -> v0=[0.5, 0.65]
    engine.set_str(dt, "mix_mode", "MIX")?;
    engine.set_f64(dt, "mix_factor", 1.0)?;
    let (uv0, _) = check_uv01(&engine)?;
    assert_vec2_close(uv0, [0.5, 0.65], 1e-5, "MIX 1.0");

    // ADD with mix_factor = 0.5: dst + ((dst + src) - dst)*0.5 = dst + 0.5*src -> v0=[0.2 + 0.4, 0.9 + 0.2] = [0.6, 1.1]
    // And v0 Upper weight: 0.2 + 0.5*0.6 = 0.5 -> share = 0.5 / (0.5 + 0.5) = 0.5 -> z = 0.5*2.0 + 0.5*1.2 = 1.6!
    engine.set_str(dt, "mix_mode", "ADD")?;
    engine.set_f64(dt, "mix_factor", 0.5)?;
    let (uv0, _) = check_uv01(&engine)?;
    assert_vec2_close(uv0, [0.6, 1.1], 1e-5, "ADD 0.5");
    assert!((engine.evaluated_mesh_named("MixDst")?.positions[0][2] - 1.6).abs() < 1e-5);

    // SUB with mix_factor = 0.5: dst - 0.5*src -> v1=[0.7 - 0.4, 0.1 - 0.2] = [0.3, -0.1]
    // And v1 Upper weight: 0.8 - 0.5*0.6 = 0.5 -> share = 0.5 -> z = 1.6!
    engine.set_str(dt, "mix_mode", "SUB")?;
    engine.set_f64(dt, "mix_factor", 0.5)?;
    let (_, uv1) = check_uv01(&engine)?;
    assert_vec2_close(uv1, [0.3, -0.1], 1e-5, "SUB 0.5");
    assert!((engine.evaluated_mesh_named("MixDst")?.positions[1][2] - 1.6).abs() < 1e-5);

    // MUL with mix_factor = 1.0: dst * src -> v0=[0.16, 0.36], v1 Upper = 0.8 * 0.6 = 0.48
    engine.set_str(dt, "mix_mode", "MUL")?;
    engine.set_f64(dt, "mix_factor", 1.0)?;
    let (uv0, _) = check_uv01(&engine)?;
    assert_vec2_close(uv0, [0.16, 0.36], 1e-5, "MUL 1.0");
    let expected_z_mul = (0.5 * 2.0 + 0.48 * 1.2) / (0.5 + 0.48);
    assert!((engine.evaluated_mesh_named("MixDst")?.positions[1][2] - expected_z_mul).abs() < 1e-5);

    // ABOVE_THRESHOLD with mix_factor (threshold) = 0.5:
    // v0 Upper = 0.2 < 0.5 -> untouched (0.2 -> z = 12.4 / 7.0);
    // v1 Upper = 0.8 >= 0.5 -> replaced by 0.6 (z = 17.2 / 11.0)!
    // v0 UV = [0.2 (<0.5 -> kept 0.2), 0.9 (>=0.5 -> replaced 0.4)]!
    engine.set_str(dt, "mix_mode", "ABOVE_THRESHOLD")?;
    engine.set_f64(dt, "mix_factor", 0.5)?;
    let (uv0, _) = check_uv01(&engine)?;
    assert_vec2_close(uv0, [0.2, 0.4], 1e-5, "ABOVE_THRESHOLD 0.5 uv");
    let ev_above = engine.evaluated_mesh_named("MixDst")?;
    assert!((ev_above.positions[0][2] - (12.4 / 7.0)).abs() < 1e-5);
    assert!((ev_above.positions[1][2] - (17.2 / 11.0)).abs() < 1e-5);

    // BELOW_THRESHOLD with mix_factor (threshold) = 0.5:
    // v0 Upper = 0.2 <= 0.5 -> replaced by 0.6 (z = 17.2 / 11.0);
    // v1 Upper = 0.8 > 0.5  -> untouched (0.8 -> z = 19.6 / 13.0)!
    // v0 UV = [0.2 (<=0.5 -> replaced 0.8), 0.9 (>0.5 -> kept 0.9)]!
    engine.set_str(dt, "mix_mode", "BELOW_THRESHOLD")?;
    engine.set_f64(dt, "mix_factor", 0.5)?;
    let (uv0, _) = check_uv01(&engine)?;
    assert_vec2_close(uv0, [0.8, 0.9], 1e-5, "BELOW_THRESHOLD 0.5 uv");
    let ev_below = engine.evaluated_mesh_named("MixDst")?;
    assert!((ev_below.positions[0][2] - (17.2 / 11.0)).abs() < 1e-5);
    assert!((ev_below.positions[1][2] - (19.6 / 13.0)).abs() < 1e-5);

    // Also verify RNA path round-tripping (`rna_set_any_json` / `rna_get_json`) for Psychoscript parity!
    engine.rna_set_any_json(
        "bpy.data.objects['MixDst'].modifiers['DT'].mix_mode",
        "\"REPLACE\"",
    )?;
    engine.rna_set_any_json(
        "bpy.data.objects['MixDst'].modifiers['DT'].mix_factor",
        "1.0",
    )?;
    assert_eq!(
        engine.rna_get_json("bpy.data.objects['MixDst'].modifiers['DT'].object")?,
        "\"MixDonor\""
    );
    assert_eq!(
        engine.rna_get_json("bpy.data.objects['MixDst'].modifiers['DT'].mix_mode")?,
        "\"REPLACE\""
    );
    Ok(())
}

#[test]
fn source_with_modifier_stack_and_cyclic_dependency_guard() -> Result<()> {
    let mut engine = empty_engine()?;

    // Source quad has SUBSURF level 1 (so source is evaluated via `super::target_mesh` before transfer!).
    let src_geom = MeshGeometry {
        positions: vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 2.0, 0.0],
            [0.0, 2.0, 0.0],
        ],
        edges: Vec::new(),
        face_offsets: vec![0, 4],
        corner_verts: vec![0, 1, 2, 3],
        uvs: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        material_indices: Vec::new(),
        sharp_face: vec![false],
        sharp_edge: Vec::new(),
    };
    let src = upload_geometry(&mut engine, "SubdivSrc", &src_geom)?;
    let sub = engine.create_modifier(src, "SUBSURF", "Subsurf")?;
    engine.set_i32(sub, "levels", 1)?;
    engine.set_i32(sub, "render_levels", 1)?;

    let mut dst_geom = src_geom.clone();
    dst_geom.uvs.clear();
    let dst = upload_geometry(&mut engine, "SubdivDst", &dst_geom)?;
    let dt = engine.create_modifier(dst, "DATA_TRANSFER", "DT")?;
    engine.set_data_transfer_object(dt, Some(src))?;
    engine.set_json(dt, "data_types_loops", json!(["UV"]))?;
    engine.set_str(dt, "loop_mapping", "POLYINTERP_NEAREST")?;

    assert_eq!(engine.mesh_stack_decline(dst)?, None);
    let eval_dst = engine.evaluated_mesh_named("SubdivDst")?;
    assert_eq!(eval_dst.uvs.len(), 6);

    // Cyclic dependency (SubdivSrc also DATA_TRANSFERs back from SubdivDst) must be detected cleanly
    // without infinite recursion, surfacing a partial-stack warning or stack decline.
    let dt_back = engine.create_modifier(src, "DATA_TRANSFER", "BackCycle")?;
    engine.set_data_transfer_object(dt_back, Some(dst))?;
    engine.set_json(dt_back, "data_types_loops", json!(["UV"]))?;
    let cyclic_eval = engine.evaluated_mesh_named("SubdivDst")?;
    assert!(!cyclic_eval.positions.is_empty());
    assert!(!engine.warnings().is_empty() || engine.mesh_stack_decline(dst)?.is_some());
    Ok(())
}

#[test]
fn custom_normal_spatial_mappings_slerp_and_non_uniform_scale() -> Result<()> {
    let mut engine = empty_engine()?;

    // Source smooth tent: center ridge at x=1, z=1, left edge x=0,z=0, right edge x=2,z=0, y in [0, 2].
    // Left face normal = (-1/sqrt(2), 0, 1/sqrt(2)); right face normal = (+1/sqrt(2), 0, 1/sqrt(2));
    // Smooth ridge vertices (x=1) have vertex normal = (0, 0, 1)!
    let tent = MeshGeometry {
        positions: vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [1.0, 2.0, 1.0],
            [2.0, 2.0, 0.0],
        ],
        edges: Vec::new(),
        face_offsets: vec![0, 4, 8],
        corner_verts: vec![0, 1, 4, 3, 1, 2, 5, 4],
        uvs: Vec::new(),
        material_indices: Vec::new(),
        sharp_face: vec![false, false],
        sharp_edge: Vec::new(),
    };
    let src = upload_geometry(&mut engine, "TentSrc", &tent)?;

    // Destination flat quad directly over the left slope x in [0.25, 0.75], y in [0.5, 1.5], z = 2.0 (authored normal = +Z).
    let probe = MeshGeometry {
        positions: vec![
            [0.5, 0.5, 2.0],
            [0.9, 0.5, 2.0],
            [0.9, 1.5, 2.0],
            [0.5, 1.5, 2.0],
        ],
        edges: Vec::new(),
        face_offsets: vec![0, 4],
        corner_verts: vec![0, 1, 2, 3],
        uvs: Vec::new(),
        material_indices: Vec::new(),
        sharp_face: vec![true],
        sharp_edge: Vec::new(),
    };
    let dst = upload_geometry(&mut engine, "TentProbe", &probe)?;
    let dt = engine.create_modifier(dst, "DATA_TRANSFER", "DT")?;
    engine.set_data_transfer_object(dt, Some(src))?;
    engine.set_json(dt, "data_types_loops", json!(["CUSTOM_NORMAL"]))?;
    engine.set_str(dt, "loop_mapping", "POLYINTERP_LNORPROJ")?;

    assert_eq!(engine.mesh_stack_decline(dst)?, None);
    let eval_proj = engine.evaluated_mesh_named("TentProbe")?;
    assert!(eval_proj.corner_normals);
    for &n in &eval_proj.normals {
        // Interpolated between (-1/sqrt(2), 0, 1/sqrt(2)) at x=0 and (0, 0, 1) at x=1 -> strictly negative X, positive Z, unit length!
        assert!((Vec3::from(n).length() - 1.0).abs() < 1e-5);
        assert!(n[0] < -0.05 && n[2] > 0.7, "expected tilted normal, got {n:?}");
    }

    // Test slerp mixing with mix_factor = 0.5 between destination +Z and source normal!
    engine.set_str(dt, "loop_mapping", "NEAREST_NORMAL")?;
    engine.set_f64(dt, "mix_factor", 0.5)?;
    let eval_slerp = engine.evaluated_mesh_named("TentProbe")?;
    for &n in &eval_slerp.normals {
        assert!((Vec3::from(n).length() - 1.0).abs() < 1e-5);
    }

    // Test non-uniform scale on TentSrc ([2.0, 1.0, 1.0]) with use_object_transform = true:
    // Left face slope z = x in local space becomes z = x / 2 in world space -> world normal proportional to (-1, 0, 2) / sqrt(5)!
    let mut flat_tent = tent.clone();
    flat_tent.sharp_face = vec![true, true];
    engine.mesh_replace(src, &flat_tent)?;
    engine.set_vec(src, "scale", &[2.0, 1.0, 1.0])?;
    engine.set_str(dt, "loop_mapping", "POLYINTERP_LNORPROJ")?;
    engine.set_f64(dt, "mix_factor", 1.0)?;

    let eval_scaled = engine.evaluated_mesh_named("TentProbe")?;
    let inv_sqrt5 = 1.0 / 5.0_f32.sqrt();
    for &n in &eval_scaled.normals {
        assert_vec3_close(n, [-inv_sqrt5, 0.0, 2.0 * inv_sqrt5], 1e-4, "non-uniform scaled normal");
    }
    Ok(())
}

#[test]
fn edge_interp_and_poly_mask_and_mix_modes() -> Result<()> {
    let mut engine = empty_engine()?;
    let (rig_obj, _) = create_two_bone_rig(&mut engine, "RigEdge", std::f32::consts::FRAC_PI_2)?;
    let mat0 = engine.create(Kind::Material, "M0")?;
    let mat1 = engine.create(Kind::Material, "M1")?;
    let mat2 = engine.create(Kind::Material, "M2")?;
    let mat3 = engine.create(Kind::Material, "M3")?;

    let mut src_geom = quad_strip_z();
    src_geom.positions = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 2.0],
        [1.0, 0.0, 2.0],
    ];
    src_geom.face_offsets = vec![0, 4];
    src_geom.corner_verts = vec![0, 2, 3, 1];
    src_geom.uvs.clear();
    src_geom.material_indices = vec![2];
    src_geom.sharp_face = vec![true];

    let src = upload_geometry_with_materials(
        &mut engine,
        "EdgeDonor",
        &src_geom,
        &[mat0, mat1, mat2, mat3],
    )?;
    engine.vertex_group_new(src, "Lower")?;
    engine.vertex_group_new(src, "Upper")?;
    engine.foreach_set_floats(src, "vertex_groups.Lower", "weights", &[1.0, 1.0, 0.0, 0.0])?;
    engine.foreach_set_floats(src, "vertex_groups.Upper", "weights", &[0.0, 0.0, 1.0, 1.0])?;

    // Destination quad near x = 0 edge at z in [0.5, 1.5], plus a 2nd masked-out face:
    let dst_geom = MeshGeometry {
        positions: vec![
            [-0.05, 0.0, 0.5],
            [0.05, 0.0, 0.5],
            [-0.05, 0.0, 1.5],
            [0.05, 0.0, 1.5],
            [0.0, 0.0, 0.2],
            [1.0, 0.0, 0.2],
            [1.0, 0.0, 0.8],
            [0.0, 0.0, 0.8],
        ],
        edges: Vec::new(),
        face_offsets: vec![0, 4, 8],
        corner_verts: vec![0, 2, 3, 1, 4, 5, 6, 7],
        uvs: Vec::new(),
        material_indices: vec![1, 1],
        sharp_face: vec![false, false],
        sharp_edge: Vec::new(),
    };
    let dst = upload_geometry_with_materials(
        &mut engine,
        "EdgeDst",
        &dst_geom,
        &[mat0, mat1, mat2, mat3],
    )?;
    engine.vertex_group_new(dst, "PolyMask")?;
    // Face 0 has PolyMask = 1.0; Face 1 has PolyMask = 0.0!
    engine.foreach_set_floats(
        dst,
        "vertex_groups.PolyMask",
        "weights",
        &[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    )?;

    let dt = engine.create_modifier(dst, "DATA_TRANSFER", "DT")?;
    engine.set_data_transfer_object(dt, Some(src))?;
    engine.set_json(dt, "data_types_verts", json!(["VGROUP_WEIGHTS"]))?;
    engine.set_json(dt, "data_types_polys", json!(["SMOOTH", "MATERIAL"]))?;
    engine.set_str(dt, "vert_mapping", "EDGEINTERP_NEAREST")?;
    engine.set_str(dt, "poly_mapping", "NEAREST")?;
    engine.set_str(dt, "vertex_group", "PolyMask")?;
    engine.set_str(dt, "mix_mode", "ADD")?;
    engine.set_f64(dt, "mix_factor", 1.0)?;
    attach_armature_modifier(&mut engine, dst, rig_obj)?;

    assert_eq!(engine.mesh_stack_decline(dst)?, None);
    let eval = engine.evaluated_mesh_named("EdgeDst")?;
    // Face 0 (PolyMask = 1): material ADD (1 + 2 = 3), sharp_face ADD (false || true = true -> flag = 0)!
    // Face 1 (PolyMask = 0): untouched -> material = 1, sharp_face = false (flag = 1)!
    assert_eq!(eval.tri_material, vec![3, 3, 1, 1]);
    assert_eq!(eval.tri_flags, vec![0, 0, 1, 1]);
    // Vertex 0 at (-0.05, 0.0, 0.5) projected onto edge (0,0,0)->(0,0,2) at t = 0.25 -> Lower=0.75, Upper=0.25!
    // Rx(+90) around (0,0,1) maps (-0.05, 0.0, 0.5) -> (-0.05, 0.5, 1.0);
    // 0.75 * (-0.05, 0.0, 0.5) + 0.25 * (-0.05, 0.5, 1.0) = (-0.05, 0.125, 0.625)!
    assert_vec3_close(eval.positions[0], [-0.05, 0.125, 0.625], 1e-5, "edgeinterp v0");
    Ok(())
}