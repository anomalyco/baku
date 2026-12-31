//! Track P0-D Asset I/O Full Cutover Parity tests covering Audit #10, #11, #12, #13, #14, #15, and #16.

use super::{
    NativeContext, bvh, dispatch, fbx, files::DirectFiles, gltf, gltf_rig, import, model, obj, stl, svg,
    uv_layout,
};
use ba_core::dom::{Kind, NativeEngine};
use ba_core::engine_abi::CommandError;
use serde_json::{Value, json};
use std::path::Path;

fn run(engine: &mut NativeEngine, command: &str, params: Value) -> Result<Value, CommandError> {
    let mut files = DirectFiles;
    dispatch(
        &mut NativeContext {
            engine,
            files: &mut files,
        },
        command,
        &params,
    )
}

fn factory() -> NativeEngine {
    let bytes = ba_core::dom::ResetSpec {
        factory: true,
        ..Default::default()
    }
    .encode()
    .unwrap();
    NativeEngine::from_bytes(&bytes).unwrap()
}

fn text(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

#[test]
fn p0_audit10_gltf_rig_morph_and_anim_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = NativeEngine::new().unwrap();
    // Create 2-bone armature
    let arm_data = engine.create(Kind::Armature, "HeroRig").unwrap();
    let arm_obj = engine.create_object("HeroRig", Some(arm_data)).unwrap();
    let b_root = engine
        .create_bone(arm_data, "Root", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None)
        .unwrap();
    let _b_tip = engine
        .create_bone(
            arm_data,
            "Tip",
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 2.0],
            Some(b_root),
        )
        .unwrap();
    let _ = engine.ensure_object_pose(arm_obj).unwrap();

    // Create mesh bound to HeroRig with shape key "Smile"
    let mesh_data = engine.create(Kind::Mesh, "HeroMesh").unwrap();
    let mesh_obj = engine.create_object("HeroMesh", Some(mesh_data)).unwrap();
    engine
        .mesh_replace(
            mesh_data,
            &ba_core::dom::mesh::MeshGeometry {
                positions: vec![
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 0.0, 2.0],
                    [0.0, 0.0, 2.0],
                ],
                edges: Vec::new(),
                face_offsets: vec![0, 4],
                corner_verts: vec![0, 1, 2, 3],
                uvs: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                material_indices: Vec::new(),
                sharp_face: Vec::new(),
                sharp_edge: Vec::new(),
            },
        )
        .unwrap();
    engine
        .vertex_group_assign(mesh_obj, "Root", &[0, 1], &[1.0, 1.0], 0)
        .unwrap();
    engine
        .vertex_group_assign(mesh_obj, "Tip", &[2, 3], &[1.0, 1.0], 0)
        .unwrap();
    let arm_mod = engine.create_modifier(mesh_obj, "ARMATURE", "Armature").unwrap();
    engine.set_ptr(arm_mod, "object", Some(arm_obj)).unwrap();

    let _basis = engine.shape_key_add(mesh_obj, "Basis", false).unwrap();
    let smile = engine.shape_key_add(mesh_obj, "Smile", false).unwrap();
    engine
        .key_block_set_points_flat(
            smile,
            &[
                0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.5, 2.5, 0.0, 0.5, 2.5,
            ],
        )
        .unwrap();
    engine.set_json(smile, "value", json!(0.25)).unwrap();

    // Keyframe bone pose & shape key weight across frames 1..=5
    let scene = engine.active_scene().unwrap();
    engine.set_json(scene, "frame_start", json!(1)).unwrap();
    engine.set_json(scene, "frame_end", json!(5)).unwrap();
    engine
        .keyframes_insert(
            arm_obj,
            r#"pose.bones["Tip"].location"#,
            &[(1.0, vec![0.0, 0.0, 0.0]), (5.0, vec![0.0, 0.5, 0.0])],
        )
        .unwrap();
    let key_h = engine.ptr(mesh_data, "key").unwrap().unwrap();
    engine
        .keyframes_insert(
            key_h,
            r#"key_blocks["Smile"].value"#,
            &[(1.0, vec![0.0]), (5.0, vec![1.0])],
        )
        .unwrap();

    // Export GLB with export_animations OMITTED (Audit #14: default must be true!)
    let glb_path = dir.path().join("rigged_morphed.glb");
    run(&mut engine, "asset.export", json!({"path": text(&glb_path)})).unwrap();
    let glb_bytes = std::fs::read(&glb_path).unwrap();
    let container = gltf::container(&glb_bytes).unwrap();
    assert_eq!(container.json["skins"].as_array().unwrap().len(), 1);
    assert!(container.json["skins"][0]["inverseBindMatrices"].is_u64());
    assert!(container.json["meshes"][0]["primitives"][0]["attributes"]["JOINTS_0"].is_u64());
    assert!(container.json["meshes"][0]["primitives"][0]["attributes"]["WEIGHTS_0"].is_u64());
    assert_eq!(
        container.json["meshes"][0]["primitives"][0]["targets"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        container.json["meshes"][0]["extras"]["targetNames"],
        json!(["Smile"])
    );
    let anim_channels = container.json["animations"][0]["channels"]
        .as_array()
        .unwrap();
    assert!(
        anim_channels
            .iter()
            .any(|c| c["target"]["path"] == "weights"),
        "expected morph weights channel: {anim_channels:?}"
    );
    assert!(
        anim_channels
            .iter()
            .any(|c| c["target"]["path"] == "translation"),
        "expected bone translation channel: {anim_channels:?}"
    );

    // Import back into a fresh NativeEngine and verify rig + morph + animations survived!
    let mut dst = NativeEngine::new().unwrap();
    let imported = run(&mut dst, "asset.import", json!({"path": text(&glb_path)})).unwrap();
    assert_eq!(
        imported["datablocks"]["armatures"].as_array().unwrap().len(),
        1
    );
    let imp_mesh_obj = dst.find(Kind::Object, "HeroMesh").unwrap();
    let imp_mesh_data = dst.ptr(imp_mesh_obj, "data").unwrap().unwrap();
    let (_, keys) = gltf_rig::read_shape_keys(&dst, imp_mesh_data).unwrap();
    assert_eq!(keys.len(), 1);
    assert_eq!(keys[0].0, "Smile");
    assert!(
        imported["datablocks"]["actions"].as_array().unwrap().len() >= 2,
        "expected both bone & morph actions: {imported}"
    );
}

#[test]
fn p0_audit10_fbx_rig_morph_and_anim_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = NativeEngine::new().unwrap();
    let arm_data = engine.create(Kind::Armature, "FbxRig").unwrap();
    let arm_obj = engine.create_object("FbxRig", Some(arm_data)).unwrap();
    let b0 = engine
        .create_bone(arm_data, "Root", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None)
        .unwrap();
    let _b1 = engine
        .create_bone(arm_data, "Tip", [0.0, 0.0, 1.0], [0.0, 0.0, 2.0], Some(b0))
        .unwrap();
    let _ = engine.ensure_object_pose(arm_obj).unwrap();

    let mesh_data = engine.create(Kind::Mesh, "FbxHero").unwrap();
    let mesh_obj = engine.create_object("FbxHero", Some(mesh_data)).unwrap();
    engine
        .mesh_replace(
            mesh_data,
            &ba_core::dom::mesh::MeshGeometry {
                positions: vec![
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 0.0, 2.0],
                    [0.0, 0.0, 2.0],
                ],
                edges: Vec::new(),
                face_offsets: vec![0, 4],
                corner_verts: vec![0, 1, 2, 3],
                uvs: Vec::new(),
                material_indices: Vec::new(),
                sharp_face: Vec::new(),
                sharp_edge: Vec::new(),
            },
        )
        .unwrap();
    engine
        .vertex_group_assign(mesh_obj, "Root", &[0, 1], &[1.0, 1.0], 0)
        .unwrap();
    engine
        .vertex_group_assign(mesh_obj, "Tip", &[2, 3], &[1.0, 1.0], 0)
        .unwrap();
    let m = engine.create_modifier(mesh_obj, "ARMATURE", "Arm").unwrap();
    engine.set_ptr(m, "object", Some(arm_obj)).unwrap();
    let _basis = engine.shape_key_add(mesh_obj, "Basis", false).unwrap();
    let wink = engine.shape_key_add(mesh_obj, "Wink", false).unwrap();
    engine
        .key_block_set_points_flat(
            wink,
            &[
                0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.4, 2.0, 0.0, 0.4, 2.0,
            ],
        )
        .unwrap();
    let scene = engine.active_scene().unwrap();
    engine.set_json(scene, "frame_start", json!(1)).unwrap();
    engine.set_json(scene, "frame_end", json!(4)).unwrap();
    let key_h = engine.ptr(mesh_data, "key").unwrap().unwrap();
    engine
        .keyframes_insert(
            key_h,
            r#"key_blocks["Wink"].value"#,
            &[(1.0, vec![0.0]), (4.0, vec![1.0])],
        )
        .unwrap();
    engine
        .keyframes_insert(
            arm_obj,
            r#"pose.bones["Tip"].location"#,
            &[(1.0, vec![0.0, 0.0, 0.0]), (4.0, vec![0.3, 0.0, 0.0])],
        )
        .unwrap();

    let fbx_path = dir.path().join("rigged_morphed.fbx");
    run(&mut engine, "asset.export", json!({"path": text(&fbx_path)})).unwrap();
    let read = fbx::read_at(&std::fs::read(&fbx_path).unwrap(), 24.0).unwrap();
    assert_eq!(read.skins.len(), 1);
    assert_eq!(read.skins[0].joints.len(), 2);
    assert_eq!(read.meshes[0].morph_targets.len(), 1);
    assert_eq!(read.meshes[0].morph_targets[0].name, "Wink");
    assert!(!read.morph_motions.is_empty(), "expected FBX morph animation");
    assert!(!read.bone_motions.is_empty(), "expected FBX bone animation");

    // Import back into NativeEngine
    let mut dst = NativeEngine::new().unwrap();
    let imported = run(&mut dst, "asset.import", json!({"path": text(&fbx_path)})).unwrap();
    assert_eq!(
        imported["datablocks"]["armatures"].as_array().unwrap().len(),
        1
    );
    let imp_obj = dst.find(Kind::Object, "FbxHero").unwrap();
    let imp_data = dst.ptr(imp_obj, "data").unwrap().unwrap();
    let (_, keys) = gltf_rig::read_shape_keys(&dst, imp_data).unwrap();
    assert_eq!(keys.len(), 1);
    assert_eq!(keys[0].0, "Wink");
}

#[test]
fn p0_audit12_draco_meshopt_and_quantization_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = factory();

    // 1. Draco export (with custom quantization level!) -> re-import!
    let draco_path = dir.path().join("cube_draco.glb");
    run(
        &mut engine,
        "asset.export",
        json!({
            "path": text(&draco_path),
            "objects": ["Cube"],
            "gltf_compression": "draco",
            "export_draco_mesh_compression_level": 8,
            "export_draco_position_quantization": 12
        }),
    )
    .unwrap();
    let mut dst_draco = NativeEngine::new().unwrap();
    let imp_draco = run(
        &mut dst_draco,
        "asset.import",
        json!({"path": text(&draco_path)}),
    )
    .unwrap();
    assert_eq!(imp_draco["datablocks"]["meshes"], json!(["Cube"]));
    let cube_d = dst_draco.find(Kind::Object, "Cube").unwrap();
    assert_eq!(
        dst_draco.mesh_geometry(cube_d).unwrap().face_offsets.len() - 1,
        12
    );

    // 2. Meshopt export -> re-import!
    let meshopt_path = dir.path().join("cube_meshopt.glb");
    run(
        &mut engine,
        "asset.export",
        json!({
            "path": text(&meshopt_path),
            "objects": ["Cube"],
            "gltf_compression": "meshopt"
        }),
    )
    .unwrap();
    let mut dst_mopt = NativeEngine::new().unwrap();
    let imp_mopt = run(
        &mut dst_mopt,
        "asset.import",
        json!({"path": text(&meshopt_path)}),
    )
    .unwrap();
    assert_eq!(imp_mopt["datablocks"]["meshes"], json!(["Cube"]));
    let cube_m = dst_mopt.find(Kind::Object, "Cube").unwrap();
    assert_eq!(
        dst_mopt.mesh_geometry(cube_m).unwrap().face_offsets.len() - 1,
        12
    );

    // 3. KHR_mesh_quantization (I16 normalized POSITION + I8 normalized NORMAL, 4-byte aligned strides) + KHR_animation_pointer tolerance!
    use base64::Engine as _;
    let mut bin = Vec::new();
    for tri in [[0i16, 0, 0], [32767, 0, 0], [0, 32767, 0]] {
        for v in tri {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        bin.extend_from_slice(&0i16.to_le_bytes()); // pad to 8-byte stride
    }
    let norm_off = bin.len();
    for _ in 0..3 {
        bin.extend_from_slice(&[0u8, 0, 127, 0]); // pad to 4-byte stride
    }
    let time_off = bin.len();
    for v in [0.0f32, 1.0] {
        bin.extend_from_slice(&v.to_le_bytes());
    }
    let val_off = bin.len();
    for v in [0.2f32, 0.8] {
        bin.extend_from_slice(&v.to_le_bytes());
    }
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bin);
    let quant_gltf = json!({
        "asset": {"version": "2.0"},
        "extensionsUsed": ["KHR_mesh_quantization", "KHR_animation_pointer"],
        "extensionsRequired": ["KHR_mesh_quantization"],
        "buffers": [{"byteLength": bin.len(), "uri": format!("data:application/octet-stream;base64,{b64}")}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 24, "byteStride": 8},
            {"buffer": 0, "byteOffset": norm_off, "byteLength": 12, "byteStride": 4},
            {"buffer": 0, "byteOffset": time_off, "byteLength": 8},
            {"buffer": 0, "byteOffset": val_off, "byteLength": 8}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5122, "normalized": true, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5120, "normalized": true, "count": 3, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0.0], "max": [1.0]},
            {"bufferView": 3, "componentType": 5126, "count": 2, "type": "SCALAR"}
        ],
        "meshes": [{"name": "QuantTri", "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}}]}],
        "nodes": [{"name": "QuantTri", "mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
        "animations": [{
            "name": "PtrAnim",
            "samplers": [{"input": 2, "output": 3, "interpolation": "LINEAR"}],
            "channels": [{"sampler": 0, "target": {"path": "pointer", "extensions": {"KHR_animation_pointer": {"pointer": "/materials/0/pbrMetallicRoughness/roughnessFactor"}}}}]
        }]
    });
    let read_q = gltf::read(quant_gltf.to_string().as_bytes(), &|_| Err(String::new())).unwrap();
    assert_eq!(read_q.triangle_count(), 1);
    assert!((read_q.meshes[0].positions[1][0] - 1.0).abs() < 1e-3);
}

#[test]
fn p0_audit11_and_13_gltf_extensions_webp_ktx2_bump_orm_mask_and_modifiers() {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = factory();
    let cube = engine.find(Kind::Object, "Cube").unwrap();
    let mat = engine.create(Kind::Material, "AuditMat").unwrap();
    engine.enable_nodes(mat).unwrap();
    engine
        .idprop_set(mat, "gltf_double_sided", json!(false))
        .unwrap();
    engine
        .idprop_set(mat, "gltf_alpha_mode", json!("MASK"))
        .unwrap();
    engine
        .idprop_set(mat, "gltf_alpha_cutoff", json!(0.37))
        .unwrap();
    let tree = engine.node_tree(mat).unwrap().unwrap();
    let bsdf = engine
        .nodes(tree)
        .unwrap()
        .into_iter()
        .find(|&n| {
            engine
                .value(n)
                .is_ok_and(|v| v.string("idname") == "ShaderNodeBsdfPrincipled")
        })
        .unwrap();
    engine
        .set_socket_float(engine.find_socket(bsdf, "IOR").unwrap(), 1.33)
        .unwrap();
    engine
        .set_socket_float(engine.find_socket(bsdf, "Anisotropic").unwrap(), 0.6)
        .unwrap();
    // Direct ORM image plugged into Roughness & Metallic WITHOUT SeparateColor: R=50, G=128, B=220
    let mut orm_png = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut orm_png, 2, 2);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc.write_header().unwrap();
        w.write_image_data(&[
            50, 128, 220, 255, 50, 128, 220, 255, 50, 128, 220, 255, 50, 128, 220, 255,
        ])
        .unwrap();
    }
    let orm_img = engine.create_packed_image("ORM.png", "", &orm_png).unwrap();
    let tex_n = engine
        .create_node_at(tree, "ShaderNodeTexImage", "ORM", [-300.0, 0.0])
        .unwrap();
    let tex_c = engine
        .create_output_socket(tex_n, "NodeSocketColor", "Color", "Color")
        .unwrap();
    engine.set_ptr(tex_n, "image", Some(orm_img)).unwrap();
    engine
        .create_link(
            tree,
            tex_n,
            tex_c,
            bsdf,
            engine.find_socket(bsdf, "Roughness").unwrap(),
        )
        .unwrap();
    engine
        .create_link(
            tree,
            tex_n,
            tex_c,
            bsdf,
            engine.find_socket(bsdf, "Metallic").unwrap(),
        )
        .unwrap();
    // Plug ShaderNodeBump height map into Normal -> MUST NOT become normalTexture!
    let bump = engine
        .create_node_at(tree, "ShaderNodeBump", "Bump", [-150.0, -200.0])
        .unwrap();
    let bump_h = engine
        .create_input_socket(bump, "NodeSocketFloat", "Height", "Height")
        .unwrap();
    let bump_o = engine
        .create_output_socket(bump, "NodeSocketVector", "Normal", "Normal")
        .unwrap();
    engine.create_link(tree, tex_n, tex_c, bump, bump_h).unwrap();
    engine
        .create_link(
            tree,
            bump,
            bump_o,
            bsdf,
            engine.find_socket(bsdf, "Normal").unwrap(),
        )
        .unwrap();

    let mesh_data = engine.ptr(cube, "data").unwrap().unwrap();
    engine.append_material(mesh_data, mat).unwrap();
    engine
        .idprop_set(mesh_data, "mesh_tag", json!("kept_after_subsurf"))
        .unwrap();
    let sub = engine.create_modifier(cube, "SUBSURF", "Subsurf").unwrap();
    let _ = engine.set_json(sub, "levels", json!(1));
    let _ = engine.set_json(sub, "render_levels", json!(1));

    // Export with WEBP, tangents, extras
    let webp_glb = dir.path().join("audit13_webp.glb");
    let exported = run(
        &mut engine,
        "asset.export",
        json!({
            "path": text(&webp_glb),
            "objects": ["Cube"],
            "export_image_format": "WEBP",
            "export_tangents": true,
            "export_extras": true
        }),
    )
    .unwrap();
    assert!(
        exported["warnings"].to_string().contains("ShaderNodeBump"),
        "expected Bump warning: {exported}"
    );
    let cont = gltf::container(&std::fs::read(&webp_glb).unwrap()).unwrap();
    let m0 = &cont.json["materials"][0];
    assert_eq!(m0["alphaMode"], json!("MASK"));
    assert!((m0["alphaCutoff"].as_f64().unwrap() - 0.37).abs() < 1e-4);
    assert_eq!(m0["doubleSided"], json!(false));
    assert!(
        m0.get("normalTexture").is_none(),
        "Bump height map must NEVER become normalTexture"
    );
    assert!(m0["extensions"]["KHR_materials_ior"]["ior"].as_f64().unwrap() > 1.3);
    assert!(
        m0["extensions"]["KHR_materials_anisotropy"]["anisotropyStrength"]
            .as_f64()
            .unwrap()
            > 0.5
    );
    assert!(
        cont.json["samplers"]
            .as_array()
            .is_some_and(|s| !s.is_empty())
    );
    assert_eq!(cont.json["images"][0]["mimeType"], json!("image/webp"));
    assert!(cont.json["meshes"][0]["primitives"][0]["attributes"]["TANGENT"].is_u64());
    assert_eq!(
        cont.json["meshes"][0]["extras"]["mesh_tag"],
        json!("kept_after_subsurf")
    );
    // Re-import WebP GLB and verify ORM image kept G=128, B=220 (not clobbered with R=50!)
    let read_webp = gltf::read(&std::fs::read(&webp_glb).unwrap(), &|_| Err(String::new())).unwrap();
    let mr_idx = read_webp.materials[0].metallic_roughness_texture.unwrap();
    let decoded_mr = ::image::load_from_memory(&read_webp.textures[mr_idx].bytes)
        .unwrap()
        .to_rgba8();
    let px = decoded_mr.get_pixel(0, 0).0;
    assert_eq!(px[1], 128, "ORM green (roughness) clobbered: {px:?}");
    assert_eq!(px[2], 220, "ORM blue (metallic) clobbered: {px:?}");

    // Export with KTX2 -> verify mimeType == image/ktx2, cap_textures within max_edge succeeds, and re-import works!
    let ktx_glb = dir.path().join("audit11_ktx2.glb");
    run(
        &mut engine,
        "asset.export",
        json!({
            "path": text(&ktx_glb),
            "objects": ["Cube"],
            "export_image_format": "KTX2",
            "max_texture_edge": 64
        }),
    )
    .unwrap();
    let ktx_cont = gltf::container(&std::fs::read(&ktx_glb).unwrap()).unwrap();
    assert_eq!(ktx_cont.json["images"][0]["mimeType"], json!("image/ktx2"));
    let read_ktx = gltf::read(&std::fs::read(&ktx_glb).unwrap(), &|_| Err(String::new())).unwrap();
    assert!(!read_ktx.textures.is_empty());

    // Unknown KHR_materials_* extension in extensionsRequired MUST be refused!
    let bad_req = json!({
        "asset": {"version": "2.0"},
        "extensionsUsed": ["KHR_materials_nonexistent_future"],
        "extensionsRequired": ["KHR_materials_nonexistent_future"],
        "scenes": [{"nodes": []}],
        "scene": 0
    });
    let err = gltf::read(bad_req.to_string().as_bytes(), &|_| Err(String::new())).unwrap_err();
    assert!(err.contains("KHR_materials_nonexistent_future"), "{err}");

    // Mirrored object (det < 0) animation import must NOT be dropped!
    let mut mirrored = model::Model::default();
    let mut tri = model::Mesh::named("Mirrored");
    tri.positions = vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    tri.push_face(&[0, 1, 2]);
    tri.set_matrix(glam::Mat4::from_scale(glam::Vec3::new(-1.0, 1.0, 1.0)));
    mirrored.meshes.push(tri);
    mirrored.animations.push("MirrorAnim".into());
    mirrored.motions.push(model::Motion {
        animation: 0,
        target: model::Target::Mesh(0),
        first_frame: 1,
        transforms: vec![
            model::rows(glam::Mat4::from_scale_rotation_translation(
                glam::Vec3::new(-1.0, 1.0, 1.0),
                glam::Quat::IDENTITY,
                glam::Vec3::new(0.0, 0.0, 0.0),
            )),
            model::rows(glam::Mat4::from_scale_rotation_translation(
                glam::Vec3::new(-1.0, 1.0, 1.0),
                glam::Quat::IDENTITY,
                glam::Vec3::new(2.0, 0.0, 0.0),
            )),
        ],
    });
    let mut mir_eng = NativeEngine::new().unwrap();
    let built = super::scene::build(
        &mut mir_eng,
        &mirrored,
        &super::scene::BuildOptions {
            merge_vertices: false,
            merge_material_slots: true,
        },
    )
    .unwrap();
    assert!(
        built.warnings.is_empty(),
        "mirrored animation must import cleanly: {:?}",
        built.warnings
    );
    assert!(built.datablocks.contains_key("actions"));
}

#[test]
fn p0_audit15_bvh_svg_and_uv_layout_round_trip() {
    let dir = tempfile::tempdir().unwrap();

    // 1. BVH import -> export round-trip!
    let bvh_src = "\
HIERARCHY
ROOT Hips
{
\tOFFSET 0.0 0.0 0.0
\tCHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
\tJOINT Spine
\t{
\t\tOFFSET 0.0 1.0 0.0
\t\tCHANNELS 3 Zrotation Xrotation Yrotation
\t\tEnd Site
\t\t{
\t\t\tOFFSET 0.0 0.8 0.0
\t\t}
\t}
}
MOTION
Frames: 3
Frame Time: 0.041667
0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0
0.5 0.1 0.0 10.0 0.0 0.0 15.0 0.0 0.0
1.0 0.2 0.0 20.0 0.0 0.0 30.0 0.0 0.0
";
    let mut engine = NativeEngine::new().unwrap();
    let arm_name = bvh::import_bvh_str(
        &mut engine,
        bvh_src,
        "WalkClip",
        1.0,
        1,
        "-Z",
        "Y",
        true,
        true,
    )
    .unwrap();
    let arm_obj = engine.find(Kind::Object, &arm_name).unwrap();
    let arm_data = engine.ptr(arm_obj, "data").unwrap().unwrap();
    assert_eq!(engine.bones(arm_data).unwrap().len(), 2);
    let bvh_out = bvh::export_bvh_str(&mut engine, 1, 3, 1.0, false).unwrap();
    assert!(bvh_out.contains("ROOT Hips"));
    assert!(bvh_out.contains("JOINT Spine"));
    assert!(bvh_out.contains("Frames: 3"));

    // 2. SVG import (path + rect + circle + transform + fill color)!
    let svg_src = r##"<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100">
  <g transform="translate(10, 20)">
    <path id="Logo" d="M 0 0 L 50 0 C 60 10 60 40 50 50 Z" fill="#ff3300" />
    <rect id="Box" x="5" y="5" width="20" height="10" fill="blue" />
    <circle id="Dot" cx="30" cy="30" r="10" fill="#00ff00" />
  </g>
</svg>"##;
    let mut svg_eng = NativeEngine::new().unwrap();
    let created = svg::import_svg_str(&mut svg_eng, svg_src, "logo.svg").unwrap();
    assert_eq!(created.len(), 3, "{created:?}");
    let logo = svg_eng.find(Kind::Object, "Logo").unwrap();
    let logo_cv = svg_eng.ptr(logo, "data").unwrap().unwrap();
    assert!(svg_eng.curves_point_count(logo_cv).unwrap() >= 4);

    // 3. UV Layout export in PNG, SVG, and EPS!
    let uv_eng = factory();
    for (mode, ext, magic) in [
        (uv_layout::Mode::Png, "png", b"\x89PNG" as &[u8]),
        (uv_layout::Mode::Svg, "svg", b"<?xml"),
        (uv_layout::Mode::Eps, "eps", b"%!PS-Adobe"),
    ] {
        let out_p = dir.path().join(format!("layout.{ext}"));
        let params = uv_layout::Params {
            filepath: text(&out_p),
            export_all: true,
            export_tiles: uv_layout::Tiles::None,
            modified: false,
            mode,
            width: 128,
            height: 128,
            opacity: 0.25,
        };
        let files = uv_layout::export_direct(&uv_eng, &params).unwrap();
        assert_eq!(files.len(), 1);
        let bytes = std::fs::read(&files[0]).unwrap();
        assert!(bytes.starts_with(magic), "mode {ext} missing magic header");
    }
}

#[test]
fn p0_audit16_ply_obj_mtl_multiframe_ascii_stl_and_usda_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = factory();

    // 1. PLY binary & ASCII round-trip!
    for (fname, ascii) in [("cube_bin.ply", false), ("cube_ascii.ply", true)] {
        let path = dir.path().join(fname);
        run(
            &mut engine,
            "asset.export",
            json!({"path": text(&path), "objects": ["Cube"], "ascii_format": ascii}),
        )
        .unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert!(bytes.starts_with(b"ply\n"));
        let mut dst = NativeEngine::new().unwrap();
        let imp = run(&mut dst, "asset.import", json!({"path": text(&path)})).unwrap();
        assert_eq!(imp["datablocks"]["meshes"].as_array().unwrap().len(), 1);
        let obj = dst
            .find(
                Kind::Object,
                imp["datablocks"]["meshes"][0].as_str().unwrap(),
            )
            .unwrap();
        assert_eq!(dst.mesh_geometry(obj).unwrap().face_offsets.len() - 1, 6);
    }

    // 2. ASCII STL export & re-import!
    let stl_ascii = dir.path().join("cube_ascii.stl");
    run(
        &mut engine,
        "asset.export",
        json!({"path": text(&stl_ascii), "objects": ["Cube"], "ascii": true}),
    )
    .unwrap();
    let stl_txt = std::fs::read_to_string(&stl_ascii).unwrap();
    assert!(stl_txt.starts_with("solid "));
    assert!(stl_txt.contains("facet normal"));
    let read_stl = stl::read(stl_txt.as_bytes(), "Cube").unwrap();
    assert_eq!(read_stl.triangle_count(), 12);

    // 3. OBJ with full .mtl texture maps (map_Kd, map_Bump, map_Ke) round-trip!
    let mut png_bytes = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut png_bytes, 2, 2);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc.write_header().unwrap();
        w.write_image_data(&[
            255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 0, 255,
        ])
        .unwrap();
    }
    let mut obj_model = model::Model::default();
    let mut m = model::Mesh::named("Quad");
    m.positions = vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
    m.push_face(&[0, 1, 2, 3]);
    m.uvs = vec![[0., 0.], [1., 0.], [1., 1.], [0., 1.]];
    m.slots = vec![Some(0)];
    m.face_slots = vec![0];
    obj_model.meshes.push(m);
    obj_model.textures.push(model::Texture {
        name: "albedo".into(),
        bytes: png_bytes.clone(),
    });
    obj_model.textures.push(model::Texture {
        name: "normal".into(),
        bytes: png_bytes.clone(),
    });
    obj_model.textures.push(model::Texture {
        name: "emit".into(),
        bytes: png_bytes,
    });
    let mut mat = model::Material::named("Textured");
    mat.texture = Some(0);
    mat.normal_texture = Some(1);
    mat.emissive_texture = Some(2);
    obj_model.materials.push(mat);
    let written = obj::write(&obj_model, "quad.mtl");
    let mtl_str = String::from_utf8(written.mtl.clone().unwrap()).unwrap();
    assert!(mtl_str.contains("map_Kd albedo.png"), "{mtl_str}");
    assert!(mtl_str.contains("map_Bump -bm 1 normal.png"), "{mtl_str}");
    assert!(mtl_str.contains("map_Ke emit.png"), "{mtl_str}");
    assert_eq!(written.textures.len(), 3);
    let obj_back = obj::read(&written.obj, "Quad", &|name| {
        if name == "quad.mtl" {
            written.mtl.clone()
        } else {
            written
                .textures
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, b)| b.clone())
        }
    })
    .unwrap();
    assert!(obj_back.materials[0].texture.is_some());
    assert!(obj_back.materials[0].normal_texture.is_some());
    assert!(obj_back.materials[0].emissive_texture.is_some());

    // 4. Multi-frame OBJ export!
    let seq_obj = dir.path().join("anim.obj");
    let seq_res = run(
        &mut engine,
        "asset.export",
        json!({"path": text(&seq_obj), "objects": ["Cube"], "frame_start": 1, "frame_end": 3}),
    )
    .unwrap();
    assert_eq!(seq_res["files"].as_array().unwrap().len(), 3);
    assert!(dir.path().join("anim_0001.obj").exists());
    assert!(dir.path().join("anim_0002.obj").exists());
    assert!(dir.path().join("anim_0003.obj").exists());

    // 5. USDA / USD scene export & re-import!
    let usd_path = dir.path().join("scene.usda");
    run(&mut engine, "asset.export", json!({"path": text(&usd_path)})).unwrap();
    let usd_txt = std::fs::read_to_string(&usd_path).unwrap();
    assert!(usd_txt.starts_with("#usda 1.0"));
    let mut dst_usd = NativeEngine::new().unwrap();
    let imp_usd = run(&mut dst_usd, "asset.import", json!({"path": text(&usd_path)})).unwrap();
    assert_eq!(imp_usd["datablocks"]["meshes"], json!(["Cube"]));
    assert_eq!(imp_usd["datablocks"]["cameras"], json!(["Camera"]));
    assert_eq!(imp_usd["datablocks"]["lights"], json!(["Light"]));
}

/// COLOR_0 multiplies the base colour, as glTF says and Blender does, unless the material is
/// also on a mesh without colours.
#[test]
fn gltf_vertex_colours_are_seen() {
    let floats = |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let mut bin = floats(&[0., 0., 0., 1., 0., 0., 0., 1., 0.]);
    bin.extend(floats(&[1., 0., 0., 0.2, 0.4, 0.6, 1., 1., 1.]));
    let primitive = |colours: bool, material: usize| match colours {
        true => json!({"attributes": {"POSITION": 0, "COLOR_0": 1}, "material": material}),
        false => json!({"attributes": {"POSITION": 0}, "material": material}),
    };
    let document = json!({
        "asset": {"version": "2.0"}, "scene": 0,
        "scenes": [{"nodes": [0, 1, 2]}],
        "nodes": [{"mesh": 0}, {"mesh": 1}, {"mesh": 2}],
        "meshes": [
            {"primitives": [primitive(true, 0)]},
            {"primitives": [primitive(true, 1), primitive(true, 2)]},
            {"primitives": [primitive(false, 2)]},
        ],
        "materials": [
            {"name": "White"},
            {"name": "Tinted", "pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.25, 1.0, 1.0]}},
            {"name": "Shared"},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 36},
        ],
        "buffers": [{"byteLength": bin.len()}],
    });
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("painted.glb");
    std::fs::write(&path, gltf::pack(&document, &bin).unwrap()).unwrap();
    let mut engine = factory();
    run(&mut engine, "asset.import", json!({"path": text(&path)})).unwrap();
    let nodes = |name: &str| {
        let material = engine.find(Kind::Material, name).unwrap();
        let tree = engine.node_tree(material).unwrap().unwrap();
        let nodes = engine.nodes(tree).unwrap().into_iter();
        let kinds = nodes.map(|node| engine.value(node).unwrap().string("idname").to_owned());
        kinds.filter(|kind| kind.ends_with("Attribute") || kind.ends_with("Mix")).collect::<Vec<_>>()
    };
    assert_eq!(nodes("White"), ["ShaderNodeAttribute"]);
    assert_eq!(nodes("Tinted"), ["ShaderNodeAttribute", "ShaderNodeMix"]);
    assert!(nodes("Shared").is_empty());

    // What is rendered: the tint times the colours, not one of the two.
    let file = engine.document();
    let tinted = file.materials().find(|material| material.name == "Tinted").unwrap();
    let mut scene = ba_data_abi::scene_graph::Scene::default();
    let graph = ba_core::blend_bridge::material_graph(file, &tinted, &mut scene, dir.path()).unwrap();
    let mix = graph.nodes.values().find(|node| node.ty == "mix_color").unwrap();
    assert_eq!(format!("{:?}", mix.params["blend_type"]), r#"Enum("multiply")"#);
    assert_eq!(format!("{:?}", mix.params["a"]), "F3([0.5, 0.25, 1.0])");
    assert!(!mix.params.contains_key("b"), "the colours are not linked: {mix:?}");
}

/// Runs `f` on the live scene of a document, with the importer that `ba run` gives it.
fn in_live_scene<T>(engine: &mut NativeEngine, f: impl FnOnce(u64) -> T) -> T {
    let mut hook = |engine: &mut NativeEngine, path: &Path| {
        import::objects(engine, path).map_err(|error| anyhow::Error::msg(error.message))
    };
    let mut overlay = ba_ffi::EngineOverlay::default();
    engine
        .defer_edit_no_flush(|engine| {
            Ok(ba_ffi::with_host_pipeline_ops(
                None,
                None,
                Some(&mut hook as &mut ba_ffi::HostImportFn),
                || ba_ffi::with_engine_scene_overlay(engine, &mut overlay, f).0,
            ))
        })
        .unwrap()
}

fn done(status: ba_ffi::BaStatus, what: &str) {
    let message = ba_ffi::last_error_string();
    assert_eq!(status, ba_ffi::BaStatus::Ok, "{what}: {message}");
}

/// A post with two bones, a colour that runs up it and a second shape, beside a lamp.
fn rigged_post() -> NativeEngine {
    let mut engine = NativeEngine::new().unwrap();
    let data = engine.create(Kind::Armature, "PostRig").unwrap();
    let rig = engine.create_object("PostRig", Some(data)).unwrap();
    let lower = engine
        .create_bone(data, "Lower", [0.0; 3], [0.0, 0.0, 1.0], None)
        .unwrap();
    engine
        .create_bone(data, "Upper", [0.0, 0.0, 1.0], [0.0, 0.0, 2.0], Some(lower))
        .unwrap();
    engine.ensure_object_pose(rig).unwrap();
    let mesh = engine.create(Kind::Mesh, "Post").unwrap();
    let post = engine.create_object("Post", Some(mesh)).unwrap();
    let positions: Vec<[f32; 3]> = (0..=4)
        .flat_map(|z| [-0.2, 0.2].map(|x| [x, 0.0, z as f32 * 0.5]))
        .collect();
    let corner_verts: Vec<i32> = (0..4)
        .flat_map(|z| [0, 1, 3, 2].map(|v| 2 * z + v))
        .collect();
    let colours: Vec<f32> = (corner_verts.iter())
        .flat_map(|&v| [positions[v as usize][2] / 2.0, 0.25, 0.5, 1.0])
        .collect();
    engine
        .mesh_replace(
            mesh,
            &ba_core::dom::mesh::MeshGeometry {
                edges: vec![],
                face_offsets: (0..=4).map(|f| f * 4).collect(),
                uvs: vec![[0.5; 2]; corner_verts.len()],
                corner_verts,
                material_indices: vec![],
                sharp_face: vec![],
                sharp_edge: vec![],
                positions: positions.clone(),
            },
        )
        .unwrap();
    engine
        .mesh_attribute_set(
            mesh,
            "Paint",
            ba_core::dom::MeshAttributeDomain::Corner,
            ba_core::dom::MeshAttributeType::FloatColor,
            ba_core::dom::MeshAttributeValues::Floats(&colours),
        )
        .unwrap();
    for (bone, vertices) in [("Lower", [0, 1, 2, 3, 4, 5].as_slice()), ("Upper", &[6, 7, 8, 9])] {
        engine
            .vertex_group_assign(post, bone, vertices, &vec![1.0; vertices.len()], 0)
            .unwrap();
    }
    let skin = engine.create_modifier(post, "ARMATURE", "Armature").unwrap();
    engine.set_ptr(skin, "object", Some(rig)).unwrap();
    engine.shape_key_add(post, "Basis", false).unwrap();
    let wide = engine.shape_key_add(post, "Wide", false).unwrap();
    let flat: Vec<f32> = positions.iter().flat_map(|p| [p[0] * 2.0, p[1], p[2]]).collect();
    engine.key_block_set_points_flat(wide, &flat).unwrap();
    engine.set_json(wide, "value", json!(0.0)).unwrap();
    let lamp = engine.create(Kind::Light, "Lamp").unwrap();
    engine.create_object("Lamp", Some(lamp)).unwrap();
    engine
}

#[test]
fn scripts_import_rigs_colours_and_shapes() {
    let dir = tempfile::tempdir().unwrap();
    let mut source = rigged_post();
    let glb = dir.path().join("post.glb");
    let blend = dir.path().join("post.blend");
    run(&mut source, "asset.export", json!({"path": text(&glb)})).unwrap();
    std::fs::write(&blend, source.exact_save()).unwrap();
    for (path, kind) in [(&glb, 3), (&blend, 2)] {
        let what = text(path);
        let file = std::ffi::CString::new(what.clone()).unwrap();
        let mut engine = NativeEngine::new().unwrap();
        // The names of the file are taken: the parts keep theirs all the same.
        let taken = engine.create(Kind::Mesh, "Post").unwrap();
        engine.create_object("Post", Some(taken)).unwrap();
        let bounds = |engine: &mut NativeEngine| {
            in_live_scene(engine, |scene| {
                let mut part = 0;
                let mut bounds = ba_ffi::BaBounds::default();
                unsafe {
                    done(ba_ffi::ba_scene_part(scene, 0, c"Post".as_ptr(), &mut part), &what);
                    done(ba_ffi::ba_object_bounds(scene, part, 1, &mut bounds), &what);
                }
                [bounds.min, bounds.max].map(|p| p.map(|v| (v * 1000.0).round() / 1000.0 + 0.0))
            })
        };
        in_live_scene(&mut engine, |scene| {
            let mut asset = u32::MAX;
            done(
                unsafe { ba_ffi::ba_scene_import(scene, file.as_ptr(), kind, &mut asset) },
                &what,
            );
            assert_eq!(asset, 0);
        });
        assert_eq!(bounds(&mut engine), [[-0.2, 0.0, 0.0], [0.2, 0.0, 2.0]], "{what}");
        assert!(engine.items(Kind::Light).is_empty(), "{what}: a light came along");

        let rig = engine.find(Kind::Object, "PostRig").unwrap();
        let post = engine.find(Kind::Object, "Post.001").unwrap();
        let mesh = engine.ptr(post, "data").unwrap().unwrap();
        let (_, shapes) = gltf_rig::read_shape_keys(&engine, mesh).unwrap();
        assert_eq!(shapes.len(), 1, "{what}");
        assert_eq!(shapes[0].0, "Wide", "{what}");
        let colours: Vec<_> = (engine.mesh_attributes(mesh).unwrap().into_iter())
            .filter(|attribute| attribute.data_type == "FLOAT_COLOR")
            .collect();
        assert_eq!(colours.len(), 1, "{what}: {colours:?}");

        // A bone moves the vertices it holds, and only those.
        let pose = engine.ensure_object_pose(rig).unwrap().unwrap();
        for bone in engine.collection_items(pose, "bones").unwrap() {
            if engine.value(bone).unwrap().string("name") == "Upper" {
                engine.set_str(bone, "rotation_mode", "XYZ").unwrap();
                let quarter = std::f32::consts::FRAC_PI_2;
                engine.set_vec(bone, "rotation_euler", &[quarter, 0.0, 0.0]).unwrap();
            }
        }
        let bent = bounds(&mut engine);
        assert!(bent[1][2] < 1.6 && bent[1][1] - bent[0][1] > 0.8, "{what}: {bent:?}");

        // The asset moves as a whole, also after saving.
        in_live_scene(&mut engine, |scene| {
            let at = unsafe {
                ba_ffi::ba_scene_asset_pose(scene, 0, 0, c"".as_ptr(), 10.0, 0.0, 0.0)
            };
            done(at, "place");
        });
        let moved = bent.map(|[x, y, z]| [x + 10.0, y, z]);
        assert_eq!(bounds(&mut engine), moved, "{what}");
        assert_eq!(engine.get_json(rig, "location").unwrap()[0], json!(10.0));
        let mut opened = NativeEngine::from_bytes(engine.exact_save()).unwrap();
        assert_eq!(bounds(&mut opened), moved, "{what}: after opening");
    }

    // A character needs a rig; a failed import leaves nothing.
    let file = std::ffi::CString::new(text(&dir.path().join("plain.glb"))).unwrap();
    let mut plain = NativeEngine::new().unwrap();
    let mesh = plain.create(Kind::Mesh, "Plain").unwrap();
    let from = source.find(Kind::Object, "Post").unwrap();
    let from = source.ptr(from, "data").unwrap().unwrap();
    plain
        .mesh_replace(mesh, &source.mesh_geometry(from).unwrap())
        .unwrap();
    plain.create_object("Plain", Some(mesh)).unwrap();
    run(&mut plain, "asset.export", json!({"path": file.to_str().unwrap()})).unwrap();
    let mut engine = NativeEngine::new().unwrap();
    let before = engine.exact_save().to_vec();
    in_live_scene(&mut engine, |scene| {
        let mut asset = 0;
        let status = unsafe { ba_ffi::ba_scene_import(scene, file.as_ptr(), 3, &mut asset) };
        assert_ne!(status, ba_ffi::BaStatus::Ok);
        assert!(ba_ffi::last_error_string().contains("no bound skin"));
    });
    assert_eq!(engine.exact_save(), before);
}

#[test]
fn an_imported_object_with_keys_can_be_placed() {
    let dir = tempfile::tempdir().unwrap();
    let mut source = rigged_post();
    let post = source.find(Kind::Object, "Post").unwrap();
    for modifier in source.modifiers(post).unwrap() {
        source.remove_modifier(post, modifier).unwrap();
    }
    source
        .keyframes_insert(
            post,
            "location",
            &[(0.0, vec![0.0; 3]), (10.0, vec![0.0, 3.0, 0.0])],
        )
        .unwrap();
    let path = dir.path().join("moving.blend");
    std::fs::write(&path, source.exact_save()).unwrap();
    let file = std::ffi::CString::new(text(&path)).unwrap();
    let mut engine = NativeEngine::new().unwrap();
    in_live_scene(&mut engine, |scene| {
        let mut asset = 0;
        unsafe {
            done(ba_ffi::ba_scene_import(scene, file.as_ptr(), 0, &mut asset), "import");
            for x in [5.0, 20.0] {
                done(
                    ba_ffi::ba_scene_asset_pose(scene, asset, 0, c"".as_ptr(), x, 0.0, 0.0),
                    "place",
                );
            }
        }
    });
    for (frame, y) in [(0, 0.0), (10, 3.0)] {
        engine.frame_set(frame).unwrap();
        let place = engine.evaluated_mesh_named("Post").unwrap().transform;
        assert_eq!([place[3], place[7], place[11]], [20.0, y, 0.0], "frame {frame}");
    }
}

/// A bone animation bends the mesh the same way after a trip through a glTF file.
#[test]
fn gltf_bone_animation_bends_the_mesh_as_before() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bend.glb");
    let mut source = NativeEngine::new().unwrap();
    let data = source.create(Kind::Armature, "BendRig").unwrap();
    let rig = source.create_object("BendRig", Some(data)).unwrap();
    // One bone along each kind of direction: up, sideways, level.
    let joints = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.6, 0.3, 1.5], [1.4, -0.2, 1.5]];
    let mut parent = None;
    for (i, ends) in joints.windows(2).enumerate() {
        let bone = source.create_bone(data, &format!("Bone{i}"), ends[0], ends[1], parent);
        parent = Some(bone.unwrap());
    }
    source.ensure_object_pose(rig).unwrap();
    let mesh = source.create(Kind::Mesh, "Bend").unwrap();
    let bend = source.create_object("Bend", Some(mesh)).unwrap();
    let positions: Vec<[f32; 3]> = (joints.iter())
        .flat_map(|&[x, y, z]| [[x, y - 0.1, z], [x, y + 0.1, z]])
        .collect();
    source
        .mesh_replace(
            mesh,
            &ba_core::dom::mesh::MeshGeometry {
                edges: vec![],
                face_offsets: (0..=3).map(|f| f * 4).collect(),
                corner_verts: (0..3).flat_map(|f| [0, 1, 3, 2].map(|v| 2 * f + v)).collect(),
                uvs: vec![],
                material_indices: vec![],
                sharp_face: vec![],
                sharp_edge: vec![],
                positions,
            },
        )
        .unwrap();
    for (bone, vertices) in [("Bone0", &[0, 1, 2, 3][..]), ("Bone1", &[4, 5]), ("Bone2", &[6, 7])] {
        source
            .vertex_group_assign(bend, bone, vertices, &vec![1.0; vertices.len()], 0)
            .unwrap();
    }
    let skin = source.create_modifier(bend, "ARMATURE", "Armature").unwrap();
    source.set_ptr(skin, "object", Some(rig)).unwrap();
    let turn = |angle: f32, axis: glam::Vec3| {
        let q = glam::Quat::from_axis_angle(axis.normalize(), angle);
        vec![q.w, q.x, q.y, q.z]
    };
    let still = turn(0.0, glam::Vec3::X);
    let channels: Vec<_> = [
        turn(0.4, glam::Vec3::Z),
        turn(1.2, glam::vec3(1.0, 0.3, 0.2)),
        turn(-0.8, glam::vec3(0.2, 0.1, 1.0)),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, q)| {
        let path = format!(r#"pose.bones["Bone{i}"].rotation_quaternion"#);
        (path, vec![(1.0, still.clone()), (9.0, q)])
    })
    .collect();
    source.keyframes_insert_batch(rig, &channels).unwrap();
    let scene = source.active_scene().unwrap();
    source.set_json(scene, "frame_start", json!(1)).unwrap();
    source.set_json(scene, "frame_end", json!(9)).unwrap();
    run(&mut source, "asset.export", json!({"path": text(&path)})).unwrap();

    let mut target = factory();
    run(&mut target, "asset.import", json!({"path": text(&path)})).unwrap();
    let points = |engine: &mut NativeEngine, frame: i32| -> Vec<glam::Vec3> {
        engine.frame_set(frame).unwrap();
        let mesh = engine.evaluated_mesh_named("Bend").unwrap();
        let to = model::matrix(&mesh.transform);
        mesh.positions.iter().map(|&p| to.transform_point3(p.into())).collect()
    };
    let rest = points(&mut source, 1);
    for frame in [1, 5, 9] {
        let (want, got) = (points(&mut source, frame), points(&mut target, frame));
        for (i, p) in want.iter().enumerate() {
            let near = got.iter().map(|q| q.distance(*p)).fold(f32::MAX, f32::min);
            assert!(near < 2e-3, "frame {frame}: vertex {i} is {near} off");
        }
        if frame == 9 {
            assert!(want.iter().zip(&rest).any(|(a, b)| a.distance(*b) > 0.5));
        }
    }
}

/// Turns the axes of every joint of a GLB, which changes nothing of what is seen.
fn twist_joints(glb: &[u8]) -> Vec<u8> {
    let container = gltf::container(glb).unwrap();
    let (mut json, mut bin) = (container.json.clone(), container.bin.clone().unwrap());
    let nodes = json["nodes"].as_array().unwrap().clone();
    let numbers = |value: &Value| -> Vec<f32> {
        value.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect()
    };
    let local = |node: &Value| {
        if node["matrix"].is_array() {
            return glam::Mat4::from_cols_slice(&numbers(&node["matrix"]));
        }
        let or = |key: &str, default: &[f32]| match node[key].is_array() {
            true => numbers(&node[key]),
            false => default.to_vec(),
        };
        glam::Mat4::from_scale_rotation_translation(
            glam::Vec3::from_slice(&or("scale", &[1.0; 3])),
            glam::Quat::from_slice(&or("rotation", &[0.0, 0.0, 0.0, 1.0])),
            glam::Vec3::from_slice(&or("translation", &[0.0; 3])),
        )
    };
    let joints: Vec<usize> = (json["skins"][0]["joints"].as_array().unwrap().iter())
        .map(|joint| joint.as_u64().unwrap() as usize)
        .collect();
    let twist = |node: usize| match joints.iter().position(|&joint| joint == node) {
        Some(at) => glam::Mat4::from_euler(glam::EulerRot::XYZ, 0.7 + at as f32, -0.4, 1.1),
        None => glam::Mat4::IDENTITY,
    };
    let parent = |node: usize| {
        nodes.iter().position(|other| {
            other["children"].as_array().is_some_and(|c| c.contains(&json!(node)))
        })
    };
    let turned: Vec<Value> = (0..nodes.len())
        .map(|i| {
            let mut node = nodes[i].clone();
            let above = parent(i).map_or(glam::Mat4::IDENTITY, twist);
            let matrix = above.inverse() * local(&node) * twist(i);
            for key in ["translation", "rotation", "scale"] {
                node.as_object_mut().unwrap().remove(key);
            }
            node["matrix"] = json!(matrix.to_cols_array());
            node
        })
        .collect();
    json["nodes"] = json!(turned);
    let accessor = json["skins"][0]["inverseBindMatrices"].as_u64().unwrap() as usize;
    let view = json["accessors"][accessor]["bufferView"].as_u64().unwrap() as usize;
    let start = json["bufferViews"][view]["byteOffset"].as_u64().unwrap_or(0) as usize;
    for (i, &joint) in joints.iter().enumerate() {
        let bytes = &mut bin[start + 64 * i..start + 64 * (i + 1)];
        let old: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        let new = twist(joint).inverse() * glam::Mat4::from_cols_slice(&old);
        let new: Vec<u8> = new.to_cols_array().iter().flat_map(|v| v.to_le_bytes()).collect();
        bytes.copy_from_slice(&new);
    }
    gltf::pack(&json, &bin).unwrap()
}

/// Poses and clips move an imported rig in the live scene as they do in a standalone one.
#[test]
fn imported_rigs_are_posed_and_play_clips() {
    let dir = tempfile::tempdir().unwrap();
    let mut source = rigged_post();
    let [glb, blend, twisted] = ["post.glb", "post.blend", "twisted.glb"].map(|f| dir.path().join(f));
    run(&mut source, "asset.export", json!({"path": text(&glb)})).unwrap();
    std::fs::write(&blend, source.exact_save()).unwrap();
    std::fs::write(&twisted, twist_joints(&std::fs::read(&glb).unwrap())).unwrap();
    let clip = |name: &str, looping: bool, walk: f32| {
        let turn = |i: usize, joint: usize| {
            let axis = glam::vec3(1.0, 0.3, -0.5 * joint as f32).normalize();
            glam::Quat::from_axis_angle(axis, 0.2 * i as f32 + 0.1).to_array()
        };
        let path = dir.path().join(name);
        ba_anim::bmot::BmotClip {
            fps: 24.0,
            rig_kind: ba_anim::bmot::RigKind::Canonical,
            looping,
            joint_names: vec!["Lower".into(), "Upper".into()],
            parent_indices: vec![-1, 0],
            rest_offsets: vec![[0.0; 3], [0.0, 0.0, 1.0]],
            blendshape_names: vec![],
            root_pos: (0..5).map(|i| [walk * i as f32 + 3.0, 0.0, 0.0]).collect(),
            joint_rot: (0..5).flat_map(|i| [turn(i, 0), turn(i, 1)]).collect(),
            foot_contacts: None,
            key_author: None,
            blendshapes: vec![],
        }
        .write_to_file(&path)
        .unwrap();
        std::ffi::CString::new(text(&path)).unwrap()
    };
    let (once, round) = (clip("once.bmot", false, 0.0), clip("round.bmot", true, 0.5));
    type Act<'a> = Box<dyn Fn(u64) + 'a>;
    let pose = |scene, channel, name: &std::ffi::CStr, v: [f32; 3]| {
        let status = unsafe {
            ba_ffi::ba_scene_asset_pose(scene, 0, channel, name.as_ptr(), v[0], v[1], v[2])
        };
        done(status, "pose");
    };
    let play = |scene, clip: &std::ffi::CString, start| {
        done(unsafe { ba_ffi::ba_scene_motion(scene, 0, clip.as_ptr(), start) }, "motion");
    };
    let acts: [(&str, u32, Act<'_>); 6] = [
        ("posed", 0, Box::new(|s| pose(s, 3, c"Upper", [0.9, 0.3, -0.4]))),
        ("posed and placed", 0, Box::new(|s| {
            pose(s, 0, c"", [2.0, -1.0, 0.5]);
            pose(s, 3, c"Lower", [0.0, 0.5, 0.2]);
            pose(s, 1, c"", [0.0, 0.3, 1.0]);
        })),
        ("a clip", 2, Box::new(|s| play(s, &once, 2))),
        ("a clip that repeats and walks", 2, Box::new(|s| play(s, &round, 2))),
        ("walking from another place", 0, Box::new(|s| {
            pose(s, 0, c"", [1.0, 2.0, 0.0]);
            play(s, &round, 0);
            pose(s, 1, c"", [0.0, 0.0, 1.2]);
            pose(s, 2, c"", [2.0, 2.0, 2.0]);
        })),
        ("a pose stays through a clip, the last clip counts", 0, Box::new(|s| {
            play(s, &round, 0);
            pose(s, 3, c"Upper", [0.0, 0.8, 0.0]);
            play(s, &once, 0);
        })),
    ];
    for (path, kind) in [(&blend, 2), (&glb, 3), (&twisted, 3)] {
        let file = std::ffi::CString::new(text(path)).unwrap();
        let import = |scene| {
            let mut asset = u32::MAX;
            done(unsafe { ba_ffi::ba_scene_import(scene, file.as_ptr(), kind, &mut asset) }, "import");
        };
        for (what, start, act) in &acts {
            let what = format!("{}: {what}", path.file_name().unwrap().display());
            let mut standalone = 0;
            done(unsafe { ba_ffi::ba_scene_new(&mut standalone) }, "new");
            import(standalone);
            act(standalone);
            let mut engine = NativeEngine::new().unwrap();
            in_live_scene(&mut engine, |scene| {
                import(scene);
                act(scene);
            });
            let mut opened = NativeEngine::from_bytes(engine.exact_save()).unwrap();
            for frame in (*start..start + 9).chain([start + 31]) {
                let mut want = ba_ffi::BaBounds::default();
                let mut part = 0;
                unsafe {
                    done(ba_ffi::ba_scene_frame(standalone, frame), "frame");
                    done(ba_ffi::ba_scene_part(standalone, 0, c"Post".as_ptr(), &mut part), "part");
                    done(ba_ffi::ba_object_bounds(standalone, part, 1, &mut want), "bounds");
                }
                for engine in [&mut engine, &mut opened] {
                    engine.frame_set(frame as i32).unwrap();
                    let mesh = engine.evaluated_mesh_named("Post").unwrap();
                    let to = model::matrix(&mesh.transform);
                    let points = mesh.positions.iter().map(|&p| to.transform_point3(p.into()));
                    let (min, max) = points.fold((glam::Vec3::MAX, glam::Vec3::MIN), |(a, b), p| (a.min(p), b.max(p)));
                    let far = min.distance(want.min.into()).max(max.distance(want.max.into()));
                    assert!(far < 2e-3, "{what}, frame {frame}: {min} {max}, not {want:?}");
                }
            }
            unsafe { ba_ffi::ba_scene_free(standalone) };
        }
        let mut engine = NativeEngine::new().unwrap();
        in_live_scene(&mut engine, |scene| {
            import(scene);
            let nobody = unsafe {
                ba_ffi::ba_scene_asset_pose(scene, 0, 3, c"Tail".as_ptr(), 0.1, 0.0, 0.0)
            };
            assert_eq!(nobody, ba_ffi::BaStatus::InvalidArgument);
            assert!(ba_ffi::last_error_string().contains("unknown joint 'Tail'"));
        });
    }
}

/// A script keys single bones of an armature, or of the one that moves a mesh.
#[test]
fn scripts_key_the_bones_of_a_rig() {
    let mut engine = rigged_post();
    in_live_scene(&mut engine, |scene| {
        let half = std::f32::consts::FRAC_1_SQRT_2;
        type Key = (&'static std::ffi::CStr, u32, [f32; 4], Option<[f32; 3]>);
        let keys: [Key; 3] = [
            (c"PostRig", 0, [0.0, 0.0, 0.0, 1.0], Some([0.0; 3])),
            (c"Post", 10, [half, 0.0, 0.0, half], Some([0.0, 0.5, 0.0])),
            (c"Post", 20, [0.0, 0.0, 0.0, 1.0], None),
        ];
        for (name, frame, turn, offset) in keys {
            let mut id = 0;
            unsafe {
                done(ba_ffi::ba_scene_find_object(scene, name.as_ptr(), &mut id), "find");
                let offset = offset.as_ref().map_or(std::ptr::null(), |o: &[f32; 3]| o.as_ptr());
                let bone = c"Upper".as_ptr();
                done(ba_ffi::ba_armature_set_bone_pose(scene, id, bone, frame, turn.as_ptr(), offset), "key");
            }
        }
    });
    let tip = |engine: &mut NativeEngine, frame| {
        engine.frame_set(frame).unwrap();
        engine.evaluated_mesh_named("Post").unwrap().positions[9]
    };
    assert_eq!(tip(&mut engine, 0), [0.2, 0.0, 2.0]);
    // The bone stands on z = 1 and points up: a quarter about its x lays it down along -y,
    // half a unit further up.
    let [x, y, z] = tip(&mut engine, 10);
    assert!((x - 0.2).abs() < 1e-4 && (y.abs() - 1.0).abs() < 1e-4 && (z - 1.5).abs() < 1e-4, "{x} {y} {z}");
}
