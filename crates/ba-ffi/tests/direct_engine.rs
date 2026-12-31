use ba_core::dom::{
    Handle, Kind, MeshAttributeDomain, MeshAttributeType, MeshAttributeValues, NativeEngine,
    mesh::MeshGeometry,
};
use ba_ffi::*;
use std::collections::HashSet;
use std::ffi::CString;

fn ok(status: BaStatus, what: &str) {
    assert_eq!(
        status,
        BaStatus::Ok,
        "{what}: {}",
        ba_ffi::last_error_string()
    );
}

fn approx(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-4 * b.abs().max(1.0)
}

fn assert_vec3(actual: [f32; 3], expected: [f32; 3]) {
    for axis in 0..3 {
        assert!(
            approx(actual[axis], expected[axis]),
            "component {axis}: expected {expected:?}, got {actual:?}"
        );
    }
}

fn assert_vec4(actual: [f32; 4], expected: [f32; 4]) {
    for axis in 0..4 {
        assert!(
            approx(actual[axis], expected[axis]),
            "component {axis}: expected {expected:?}, got {actual:?}"
        );
    }
}

fn assert_bounds(bounds: BaBounds, min: [f32; 3], max: [f32; 3]) {
    assert_vec3(bounds.min, min);
    assert_vec3(bounds.max, max);
}

fn parse_nul_list(bytes: &[u8]) -> Vec<String> {
    bytes
        .split(|&byte| byte == 0)
        .filter(|item| !item.is_empty())
        .map(|item| String::from_utf8(item.to_vec()).unwrap())
        .collect()
}

fn json_vec3(value: serde_json::Value) -> [f32; 3] {
    let array = value.as_array().expect("expected JSON array");
    assert_eq!(array.len(), 3);
    array
        .iter()
        .map(|item| item.as_f64().expect("expected number") as f32)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap()
}

fn json_vec4(value: serde_json::Value) -> [f32; 4] {
    let array = value.as_array().expect("expected JSON array");
    assert_eq!(array.len(), 4);
    array
        .iter()
        .map(|item| item.as_f64().expect("expected number") as f32)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap()
}

fn read_name(what: &str, call: impl FnOnce(*mut u8, usize, *mut usize) -> BaStatus) -> String {
    let mut buffer = [0u8; 256];
    let mut length = 0usize;
    ok(call(buffer.as_mut_ptr(), buffer.len(), &mut length), what);
    String::from_utf8(buffer[..length].to_vec()).unwrap()
}

fn read_nul_names(
    what: &str,
    call: impl FnOnce(*mut u8, usize, *mut usize) -> BaStatus,
) -> Vec<String> {
    let mut buffer = [0u8; 1024];
    let mut length = 0usize;
    ok(call(buffer.as_mut_ptr(), buffer.len(), &mut length), what);
    parse_nul_list(&buffer[..length])
}

fn scene_info(scene: u64) -> BaSceneInfo {
    let mut info = BaSceneInfo::default();
    ok(unsafe { ba_scene_info(scene, &mut info) }, "scene_info");
    info
}

fn find_id(scene: u64, name: &str) -> u32 {
    let name = CString::new(name).unwrap();
    let mut id = 0u32;
    ok(
        unsafe { ba_scene_find_object(scene, name.as_ptr(), &mut id) },
        "scene_find_object",
    );
    id
}

fn find_status(scene: u64, name: &str) -> BaStatus {
    let name = CString::new(name).unwrap();
    let mut id = 0u32;
    unsafe { ba_scene_find_object(scene, name.as_ptr(), &mut id) }
}

fn list_objects(scene: u64, pattern: &str) -> Vec<u32> {
    let pattern = CString::new(pattern).unwrap();
    let mut buffer = vec![0u32; 4096];
    let mut length = 0usize;
    ok(
        unsafe {
            ba_scene_objects(
                scene,
                pattern.as_ptr(),
                buffer.as_mut_ptr(),
                buffer.len(),
                &mut length,
            )
        },
        "scene_objects",
    );
    buffer.truncate(length);
    buffer
}

fn list_selected(scene: u64) -> Vec<u32> {
    let mut buffer = [0u32; 64];
    let mut length = 0usize;
    ok(
        unsafe { ba_scene_selected(scene, buffer.as_mut_ptr(), buffer.len(), &mut length) },
        "scene_selected",
    );
    buffer[..length].to_vec()
}

fn list_collections(scene: u64) -> Vec<u32> {
    let mut buffer = [0u32; 64];
    let mut length = 0usize;
    ok(
        unsafe { ba_scene_collections(scene, buffer.as_mut_ptr(), buffer.len(), &mut length) },
        "scene_collections",
    );
    buffer[..length].to_vec()
}

fn list_collection_objects(scene: u64, id: u32, recursive: u32) -> Vec<u32> {
    let mut buffer = [0u32; 64];
    let mut length = 0usize;
    ok(
        unsafe {
            ba_collection_objects(
                scene,
                id,
                recursive,
                buffer.as_mut_ptr(),
                buffer.len(),
                &mut length,
            )
        },
        "collection_objects",
    );
    buffer[..length].to_vec()
}

fn list_materials(scene: u64) -> Vec<u32> {
    let mut buffer = [0u32; 64];
    let mut length = 0usize;
    ok(
        unsafe { ba_scene_materials(scene, buffer.as_mut_ptr(), buffer.len(), &mut length) },
        "scene_materials",
    );
    buffer[..length].to_vec()
}

fn list_lights(scene: u64) -> Vec<u32> {
    let mut buffer = [0u32; 64];
    let mut length = 0usize;
    ok(
        unsafe { ba_scene_lights(scene, buffer.as_mut_ptr(), buffer.len(), &mut length) },
        "scene_lights",
    );
    buffer[..length].to_vec()
}

fn list_cameras(scene: u64) -> Vec<u32> {
    let mut buffer = [0u32; 64];
    let mut length = 0usize;
    ok(
        unsafe { ba_scene_cameras(scene, buffer.as_mut_ptr(), buffer.len(), &mut length) },
        "scene_cameras",
    );
    buffer[..length].to_vec()
}

fn object_name(scene: u64, id: u32) -> String {
    read_name("object_name", |out, cap, len| unsafe {
        ba_object_name(scene, id, out, cap, len)
    })
}

fn collection_name(scene: u64, id: u32) -> String {
    read_name("collection_name", |out, cap, len| unsafe {
        ba_collection_name(scene, id, out, cap, len)
    })
}

fn material_name(scene: u64, id: u32) -> String {
    read_name("material_name", |out, cap, len| unsafe {
        ba_material_name(scene, id, out, cap, len)
    })
}

fn light_name(scene: u64, id: u32) -> String {
    read_name("light_name", |out, cap, len| unsafe {
        ba_light_name(scene, id, out, cap, len)
    })
}

fn camera_name(scene: u64, id: u32) -> String {
    read_name("camera_name", |out, cap, len| unsafe {
        ba_camera_name(scene, id, out, cap, len)
    })
}

fn object_kind(scene: u64, id: u32) -> u32 {
    let mut kind = 0u32;
    ok(
        unsafe { ba_object_kind(scene, id, &mut kind) },
        "object_kind",
    );
    kind
}

fn object_bounds(scene: u64, id: u32, evaluated: bool) -> BaBounds {
    let mut bounds = BaBounds::default();
    ok(
        unsafe { ba_object_bounds(scene, id, u32::from(evaluated), &mut bounds) },
        "object_bounds",
    );
    bounds
}

fn object_pos(scene: u64, id: u32) -> [f32; 3] {
    let mut xyz = [0.0f32; 3];
    ok(
        unsafe { ba_object_get_pos(scene, id, xyz.as_mut_ptr()) },
        "object_get_pos",
    );
    xyz
}

fn object_rot(scene: u64, id: u32) -> [f32; 3] {
    let mut xyz = [0.0f32; 3];
    ok(
        unsafe { ba_object_get_rot(scene, id, xyz.as_mut_ptr()) },
        "object_get_rot",
    );
    xyz
}

fn object_scale(scene: u64, id: u32) -> [f32; 3] {
    let mut xyz = [0.0f32; 3];
    ok(
        unsafe { ba_object_get_scale(scene, id, xyz.as_mut_ptr()) },
        "object_get_scale",
    );
    xyz
}

fn object_children(scene: u64, id: u32) -> Vec<u32> {
    let mut buffer = [0u32; 64];
    let mut length = 0usize;
    ok(
        unsafe { ba_object_children(scene, id, buffer.as_mut_ptr(), buffer.len(), &mut length) },
        "object_children",
    );
    buffer[..length].to_vec()
}

fn object_material_slots(scene: u64, id: u32) -> Vec<u32> {
    let mut buffer = [0u32; 16];
    let mut length = 0usize;
    ok(
        unsafe {
            ba_object_material_slots(scene, id, buffer.as_mut_ptr(), buffer.len(), &mut length)
        },
        "object_material_slots",
    );
    buffer[..length].to_vec()
}

fn object_modifiers(scene: u64, id: u32) -> Vec<String> {
    read_nul_names("object_modifiers", |out, cap, len| unsafe {
        ba_object_modifiers(scene, id, out, cap, len)
    })
}

fn object_shape_keys(scene: u64, id: u32) -> Vec<String> {
    read_nul_names("object_shape_keys", |out, cap, len| unsafe {
        ba_object_shape_keys(scene, id, out, cap, len)
    })
}

fn object_attributes(scene: u64, id: u32) -> Vec<String> {
    read_nul_names("object_attributes", |out, cap, len| unsafe {
        ba_object_attributes(scene, id, out, cap, len)
    })
}

fn object_hidden(scene: u64, id: u32) -> u32 {
    let mut hidden = 0u32;
    ok(
        unsafe { ba_object_is_hidden(scene, id, &mut hidden) },
        "object_is_hidden",
    );
    hidden
}

fn material_float(scene: u64, id: u32, param: u32) -> f32 {
    let mut value = 0.0f32;
    ok(
        unsafe { ba_material_get_float(scene, id, param, &mut value) },
        "material_get_float",
    );
    value
}

fn material_color(scene: u64, id: u32, param: u32) -> [f32; 4] {
    let mut rgba = [0.0f32; 4];
    ok(
        unsafe { ba_material_get_color(scene, id, param, rgba.as_mut_ptr()) },
        "material_get_color",
    );
    rgba
}

fn light_pos(scene: u64, id: u32) -> [f32; 3] {
    let mut xyz = [0.0f32; 3];
    ok(
        unsafe { ba_light_get_pos(scene, id, xyz.as_mut_ptr()) },
        "light_get_pos",
    );
    xyz
}

fn light_color(scene: u64, id: u32) -> [f32; 3] {
    let mut rgb = [0.0f32; 3];
    ok(
        unsafe { ba_light_get_color(scene, id, rgb.as_mut_ptr()) },
        "light_get_color",
    );
    rgb
}

fn light_energy(scene: u64, id: u32) -> f32 {
    let mut watts = 0.0f32;
    ok(
        unsafe { ba_light_get_energy(scene, id, &mut watts) },
        "light_get_energy",
    );
    watts
}

fn camera_pos(scene: u64, id: u32) -> [f32; 3] {
    let mut xyz = [0.0f32; 3];
    ok(
        unsafe { ba_camera_get_pos(scene, id, xyz.as_mut_ptr()) },
        "camera_get_pos",
    );
    xyz
}

fn camera_lens(scene: u64, id: u32) -> f32 {
    let mut lens = 0.0f32;
    ok(
        unsafe { ba_camera_get_lens(scene, id, &mut lens) },
        "camera_get_lens",
    );
    lens
}

fn scene_frame(scene: u64) -> i32 {
    let mut frame = 0i32;
    ok(
        unsafe { ba_scene_get_frame(scene, &mut frame) },
        "scene_get_frame",
    );
    frame
}

fn cube_geometry() -> MeshGeometry {
    let positions = vec![
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ];
    let faces = [
        [0, 2, 3, 1],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 4, 6, 2],
        [1, 3, 7, 5],
    ];
    let corner_verts = faces.iter().flatten().copied().collect();
    let face_offsets = (0..=faces.len() as i32).map(|i| i * 4).collect();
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

fn plane_geometry() -> MeshGeometry {
    MeshGeometry {
        positions: vec![
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ],
        edges: Vec::new(),
        face_offsets: vec![0, 4],
        corner_verts: vec![0, 1, 2, 3],
        uvs: Vec::new(),
        material_indices: Vec::new(),
        sharp_face: Vec::new(),
        sharp_edge: Vec::new(),
    }
}

fn merge_geometry() -> MeshGeometry {
    MeshGeometry {
        positions: vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
        ],
        edges: Vec::new(),
        face_offsets: vec![0, 3, 6],
        corner_verts: vec![0, 1, 2, 3, 4, 5],
        uvs: Vec::new(),
        material_indices: Vec::new(),
        sharp_face: Vec::new(),
        sharp_edge: Vec::new(),
    }
}

fn grid_geometry(nx: usize, ny: usize) -> MeshGeometry {
    let mut positions = Vec::new();
    for y in 0..=ny {
        for x in 0..=nx {
            positions.push([x as f32 / nx as f32 - 0.5, y as f32 / ny as f32 - 0.5, 0.0]);
        }
    }
    let mut corner_verts = Vec::new();
    let mut face_offsets = vec![0i32];
    for y in 0..ny {
        for x in 0..nx {
            let i = y * (nx + 1) + x;
            let a = i as i32;
            let b = (i + 1) as i32;
            let c = (i + nx + 2) as i32;
            let d = (i + nx + 1) as i32;
            corner_verts.extend([a, b, c, d]);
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

fn create_mesh_object(engine: &mut NativeEngine, name: &str, geometry: &MeshGeometry) -> Handle {
    let mesh = engine.create(Kind::Mesh, &format!("{name}_Mesh")).unwrap();
    engine.mesh_replace(mesh, geometry).unwrap();
    engine.create_object(name, Some(mesh)).unwrap()
}

fn build_layered_material(engine: &mut NativeEngine, name: &str) -> Handle {
    let material = engine.create(Kind::Material, name).unwrap();
    engine.enable_nodes(material).unwrap();
    let tree = engine.node_tree(material).unwrap().unwrap();
    let bsdf = engine.find_node(tree, "Principled BSDF").unwrap();

    let noise = engine
        .create_node(tree, "ShaderNodeTexNoise", "Noise Texture")
        .unwrap();
    let noise_scale = engine
        .create_input_socket(noise, "NodeSocketFloat", "Scale", "Scale")
        .unwrap();
    engine.set_socket_float(noise_scale, 4.0).unwrap();
    let noise_fac = engine
        .create_output_socket(noise, "NodeSocketFloat", "Fac", "Factor")
        .unwrap();

    let bump = engine.create_node(tree, "ShaderNodeBump", "Bump").unwrap();
    let bump_strength = engine
        .create_input_socket(bump, "NodeSocketFloat", "Strength", "Strength")
        .unwrap();
    engine.set_socket_float(bump_strength, 0.35).unwrap();
    let bump_height = engine
        .create_input_socket(bump, "NodeSocketFloat", "Height", "Height")
        .unwrap();
    let _bump_normal = engine
        .create_input_socket(bump, "NodeSocketVector", "Normal", "Normal")
        .unwrap();
    let bump_normal_out = engine
        .create_output_socket(bump, "NodeSocketVector", "Normal", "Normal")
        .unwrap();

    engine
        .create_link(tree, noise, noise_fac, bump, bump_height)
        .unwrap();
    let bsdf_normal = engine.find_socket(bsdf, "Normal").unwrap();
    engine
        .create_link(tree, bump, bump_normal_out, bsdf, bsdf_normal)
        .unwrap();
    material
}

fn socket_float(engine: &NativeEngine, material: Handle, node_name: &str, socket: &str) -> f32 {
    let tree = engine.node_tree(material).unwrap().unwrap();
    let node = engine.find_node(tree, node_name).unwrap();
    let socket = engine.find_socket(node, socket).unwrap();
    engine
        .get_json(socket, "default_value")
        .unwrap()
        .as_f64()
        .unwrap() as f32
}

fn socket_color(
    engine: &NativeEngine,
    material: Handle,
    node_name: &str,
    socket: &str,
) -> [f32; 4] {
    let tree = engine.node_tree(material).unwrap().unwrap();
    let node = engine.find_node(tree, node_name).unwrap();
    let socket = engine.find_socket(node, socket).unwrap();
    json_vec4(engine.get_json(socket, "default_value").unwrap())
}

#[test]
fn direct_engine_queries_and_inplace_mutations_preserve_existing_scene() {
    let mut engine = NativeEngine::new().unwrap();
    let scene = engine.active_scene().unwrap();
    let master = engine.ptr(scene, "master_collection").unwrap().unwrap();
    let collection = engine.create(Kind::Collection, "Props").unwrap();
    engine.link_child(master, collection).unwrap();
    let material = build_layered_material(&mut engine, "Layered");

    let cube = cube_geometry();
    let prop_a = create_mesh_object(&mut engine, "Prop_A", &cube);
    engine.append_material(prop_a, material).unwrap();
    engine.link_object(collection, prop_a).unwrap();
    engine.shape_key_add(prop_a, "Smile", false).unwrap();
    let modifier = engine.create_modifier(prop_a, "BEVEL", "Bevel").unwrap();
    engine
        .set_json(modifier, "width", serde_json::json!(0.05))
        .unwrap();
    engine
        .set_json(modifier, "segments", serde_json::json!(2))
        .unwrap();
    let prop_a_mesh = engine.ptr(prop_a, "data").unwrap().unwrap();
    let wear = [0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
    engine
        .mesh_attribute_set(
            prop_a_mesh,
            "wear",
            MeshAttributeDomain::Point,
            MeshAttributeType::Float,
            MeshAttributeValues::Floats(&wear),
        )
        .unwrap();

    let prop_b = create_mesh_object(&mut engine, "Prop_B", &cube);
    engine
        .set_json(prop_b, "hide_viewport", serde_json::json!(true))
        .unwrap();
    engine
        .set_json(prop_b, "hide_render", serde_json::json!(true))
        .unwrap();

    let prop_c = create_mesh_object(&mut engine, "Prop_C", &cube);
    engine
        .set_vec(prop_c, "location", &[4.0, 0.0, 0.0])
        .unwrap();
    let _prop_child = create_mesh_object(&mut engine, "Prop_Child", &cube);

    let light_data = engine.create(Kind::Light, "Key_Lamp").unwrap();
    let light_obj = engine.create_object("Key_Lamp", Some(light_data)).unwrap();
    engine
        .set_vec(light_obj, "location", &[2.0, -3.0, 6.0])
        .unwrap();
    engine
        .set_json(light_data, "energy", serde_json::json!(500.0))
        .unwrap();
    engine
        .set_json(light_data, "color", serde_json::json!([1.0, 0.95, 0.9]))
        .unwrap();

    let cam_data_hero = engine.create(Kind::Camera, "Cam_Hero").unwrap();
    let cam_hero = engine
        .create_object("Cam_Hero", Some(cam_data_hero))
        .unwrap();
    engine
        .set_vec(cam_hero, "location", &[0.0, -6.0, 2.0])
        .unwrap();
    engine.set_f64(cam_data_hero, "lens", 50.0).unwrap();
    let cam_data_alt = engine.create(Kind::Camera, "Cam_Alt").unwrap();
    let cam_alt = engine.create_object("Cam_Alt", Some(cam_data_alt)).unwrap();
    engine
        .set_vec(cam_alt, "location", &[-3.0, -5.0, 1.5])
        .unwrap();
    engine.set_f64(cam_data_alt, "lens", 35.0).unwrap();
    engine.set_ptr(scene, "camera", Some(cam_hero)).unwrap();

    engine.flush_deferred().unwrap();

    let tree = engine.node_tree(material).unwrap().unwrap();
    assert_eq!(engine.nodes(tree).unwrap().len(), 4);
    assert_eq!(engine.links(tree).unwrap().len(), 3);

    let saved_state = [0x00u8, 0x11, 0x22, 0x33, 0x80, 0x7f, 0xfe, 0xff];
    let state_slot = CString::new("baku.direct.test.v1").unwrap();
    let state_entity = CString::new("").unwrap();

    let mut edited_flag = false;
    engine
        .defer_edit_no_flush(|engine| {
            let ((), edited) = ba_ffi::with_engine_scene(engine, |s| {
                assert_eq!(unsafe { ba_scene_free(s) }, BaStatus::InvalidHandle);

                let info = scene_info(s);
                assert_eq!(info.is_engine_backed, 1);
                assert_eq!(info.object_count, 7);
                assert_eq!(info.mesh_count, 4);
                assert_eq!(info.material_count, 1);
                assert_eq!(info.light_count, 1);
                assert_eq!(info.camera_count, 2);
                // The embedded master collection is not a top-level Kind::Collection.
                assert_eq!(info.collection_count, 1);
                assert_eq!(info.frame_start, 1);
                assert_eq!(info.frame_end, 250);
                assert_eq!(info.fps, 24);
                assert!(approx(info.fps_base, 1.0));
                assert_eq!(info.has_active_camera, 1);
                assert_eq!(info.has_bounds, 1);
                assert_vec3(info.bounds_min, [-1.0, -1.0, -1.0]);
                assert_vec3(info.bounds_max, [5.0, 1.0, 1.0]);
                assert_eq!(info.total_vertices, 32);
                assert_eq!(info.total_faces, 24);

                let prop_a_id = find_id(s, "Prop_A");
                let prop_b_id = find_id(s, "Prop_B");
                let prop_c_id = find_id(s, "Prop_C");
                let prop_child_id = find_id(s, "Prop_Child");
                assert_ne!(find_status(s, "No_Such_Object"), BaStatus::Ok);

                let all = list_objects(s, "");
                assert_eq!(all.len(), 7);
                for id in [prop_a_id, prop_b_id, prop_c_id, prop_child_id] {
                    assert!(all.contains(&id));
                }
                let prefix = list_objects(s, "Prop_");
                let glob = list_objects(s, "Prop_*");
                assert_eq!(
                    prefix.into_iter().collect::<HashSet<_>>(),
                    HashSet::from([prop_a_id, prop_b_id, prop_c_id, prop_child_id])
                );
                assert_eq!(
                    glob.into_iter().collect::<HashSet<_>>(),
                    HashSet::from([prop_a_id, prop_b_id, prop_c_id, prop_child_id])
                );

                // Verify clearing selection before setting a custom pair (create_object may select new objects).
                ok(
                    unsafe { ba_scene_set_selected(s, std::ptr::null(), 0, BA_INVALID_ID) },
                    "scene_set_selected clear",
                );
                assert!(list_selected(s).is_empty());
                let selection = [prop_a_id, prop_c_id];
                ok(
                    unsafe {
                        ba_scene_set_selected(s, selection.as_ptr(), selection.len(), prop_a_id)
                    },
                    "scene_set_selected",
                );
                assert_eq!(
                    list_selected(s).into_iter().collect::<HashSet<_>>(),
                    HashSet::from([prop_a_id, prop_c_id])
                );

                let collections = list_collections(s);
                // Excludes the embedded scene master collection (matches bpy.data.collections).
                assert_eq!(collections.len(), 1);
                let mut coll_id = 0u32;
                let c_props = CString::new("Props").unwrap();
                ok(
                    unsafe { ba_scene_find_collection(s, c_props.as_ptr(), &mut coll_id) },
                    "scene_find_collection",
                );
                assert!(collections.contains(&coll_id));
                assert_eq!(collection_name(s, coll_id), "Props");
                assert_eq!(list_collection_objects(s, coll_id, 0), vec![prop_a_id]);
                assert_eq!(list_collection_objects(s, coll_id, 1), vec![prop_a_id]);

                let materials = list_materials(s);
                assert_eq!(materials.len(), 1);
                let material_id = materials[0];
                assert_eq!(material_name(s, material_id), "Layered");

                let lights = list_lights(s);
                assert_eq!(lights.len(), 1);
                let light_id = lights[0];
                let mut found_light = 0u32;
                let c_lamp = CString::new("Key_Lamp").unwrap();
                ok(
                    unsafe { ba_light_find(s, c_lamp.as_ptr(), &mut found_light) },
                    "light_find",
                );
                assert_eq!(found_light, light_id);
                assert_eq!(light_name(s, light_id), "Key_Lamp");
                let mut light_object_id = 0u32;
                ok(
                    unsafe { ba_light_as_object(s, light_id, &mut light_object_id) },
                    "light_as_object",
                );
                assert_eq!(object_name(s, light_object_id), "Key_Lamp");
                assert_eq!(object_kind(s, light_object_id), BA_OBJ_LIGHT);

                let cameras = list_cameras(s);
                assert_eq!(cameras.len(), 2);
                let mut hero_id = 0u32;
                let mut alt_id = 0u32;
                let c_hero = CString::new("Cam_Hero").unwrap();
                let c_alt = CString::new("Cam_Alt").unwrap();
                ok(
                    unsafe { ba_camera_find(s, c_hero.as_ptr(), &mut hero_id) },
                    "camera_find hero",
                );
                ok(
                    unsafe { ba_camera_find(s, c_alt.as_ptr(), &mut alt_id) },
                    "camera_find alt",
                );
                assert_ne!(hero_id, alt_id);
                assert!(cameras.contains(&hero_id));
                assert!(cameras.contains(&alt_id));
                assert_eq!(info.active_camera_id, hero_id);
                assert_eq!(camera_name(s, hero_id), "Cam_Hero");
                let mut active_camera = 0u32;
                ok(
                    unsafe { ba_camera_active(s, &mut active_camera) },
                    "camera_active",
                );
                assert_eq!(active_camera, hero_id);
                ok(ba_camera_set_active(s, alt_id), "camera_set_active alt");
                ok(
                    unsafe { ba_camera_active(s, &mut active_camera) },
                    "camera_active alt",
                );
                assert_eq!(active_camera, alt_id);
                ok(ba_camera_set_active(s, hero_id), "camera_set_active hero");
                ok(
                    unsafe { ba_camera_active(s, &mut active_camera) },
                    "camera_active hero",
                );
                assert_eq!(active_camera, hero_id);
                let mut camera_object_id = 0u32;
                ok(
                    unsafe { ba_camera_as_object(s, hero_id, &mut camera_object_id) },
                    "camera_as_object",
                );
                assert_eq!(object_name(s, camera_object_id), "Cam_Hero");
                assert_eq!(object_kind(s, camera_object_id), BA_OBJ_CAMERA);

                assert_eq!(object_name(s, prop_a_id), "Prop_A");
                assert_eq!(object_kind(s, prop_a_id), BA_OBJ_MESH);
                assert_bounds(
                    object_bounds(s, prop_a_id, false),
                    [-1.0, -1.0, -1.0],
                    [1.0, 1.0, 1.0],
                );
                let evaluated_bounds = object_bounds(s, prop_a_id, true);
                assert!(evaluated_bounds.min[0] <= evaluated_bounds.max[0]);
                assert_vec3(object_pos(s, prop_a_id), [0.0, 0.0, 0.0]);
                assert_vec3(object_rot(s, prop_a_id), [0.0, 0.0, 0.0]);
                assert_vec3(object_scale(s, prop_a_id), [1.0, 1.0, 1.0]);

                assert_vec3(object_pos(s, prop_c_id), [4.0, 0.0, 0.0]);
                ok(ba_object_move_by(s, prop_c_id, 1.0, 2.0, 3.0), "move_by");
                assert_vec3(object_pos(s, prop_c_id), [5.0, 2.0, 3.0]);
                ok(
                    ba_object_rotate_by(s, prop_c_id, 0.0, 0.0, 0.5),
                    "rotate_by",
                );
                assert_vec3(object_rot(s, prop_c_id), [0.0, 0.0, 0.5]);
                ok(
                    ba_scene_pose(s, prop_c_id, 0, 0, 4.0, 0.0, 0.0),
                    "scene_pose location",
                );
                assert_vec3(object_pos(s, prop_c_id), [4.0, 0.0, 0.0]);
                ok(
                    ba_scene_pose(s, prop_c_id, 1, 0, 0.0, 0.0, 0.0),
                    "scene_pose rotation",
                );
                assert_vec3(object_rot(s, prop_c_id), [0.0, 0.0, 0.0]);
                ok(
                    ba_scene_pose(s, prop_c_id, 2, 0, 2.0, 1.0, 1.0),
                    "scene_pose scale",
                );
                assert_vec3(object_scale(s, prop_c_id), [2.0, 1.0, 1.0]);
                ok(
                    ba_scene_pose(s, prop_c_id, 2, 0, 1.0, 1.0, 1.0),
                    "scene_pose scale reset",
                );

                ok(ba_scene_parent(s, prop_child_id, prop_a_id), "scene_parent");
                let mut has_parent = 0u32;
                let mut parent_id = 0u32;
                ok(
                    unsafe {
                        ba_object_get_parent(s, prop_child_id, &mut has_parent, &mut parent_id)
                    },
                    "object_get_parent",
                );
                assert_eq!(has_parent, 1);
                assert_eq!(parent_id, prop_a_id);
                assert_eq!(object_children(s, prop_a_id), vec![prop_child_id]);
                ok(ba_object_unparent(s, prop_child_id), "object_unparent");
                ok(
                    unsafe {
                        ba_object_get_parent(s, prop_child_id, &mut has_parent, &mut parent_id)
                    },
                    "object_get_parent unparented",
                );
                assert_eq!(has_parent, 0);
                assert!(object_children(s, prop_a_id).is_empty());

                let mut dup_id = BA_INVALID_ID;
                let mut inst_id = BA_INVALID_ID;
                let c_dup = CString::new("Prop_Dup").unwrap();
                let c_inst = CString::new("Prop_Inst").unwrap();
                ok(
                    unsafe { ba_object_duplicate(s, prop_a_id, c_dup.as_ptr(), 0, &mut dup_id) },
                    "object_duplicate deep",
                );
                ok(
                    unsafe { ba_object_duplicate(s, prop_a_id, c_inst.as_ptr(), 1, &mut inst_id) },
                    "object_duplicate linked",
                );
                assert_ne!(dup_id, prop_a_id);
                assert_ne!(inst_id, prop_a_id);
                assert_ne!(dup_id, inst_id);
                assert_eq!(object_name(s, dup_id), "Prop_Dup");
                assert_eq!(object_name(s, inst_id), "Prop_Inst");
                ok(ba_mesh_solidify(s, dup_id, 0.1, 0.0), "solidify duplicate");

                let mut delete_id = BA_INVALID_ID;
                let c_delete = CString::new("Prop_Delete").unwrap();
                ok(
                    unsafe {
                        ba_object_duplicate(s, prop_c_id, c_delete.as_ptr(), 0, &mut delete_id)
                    },
                    "object_duplicate temp",
                );
                ok(ba_object_delete(s, delete_id), "object_delete");
                assert_ne!(find_status(s, "Prop_Delete"), BaStatus::Ok);

                assert_eq!(object_hidden(s, prop_b_id), 1);
                ok(ba_object_set_hidden(s, prop_b_id, 0), "object_set_hidden 0");
                assert_eq!(object_hidden(s, prop_b_id), 0);
                ok(ba_object_set_hidden(s, prop_b_id, 1), "object_set_hidden 1");
                assert_eq!(object_hidden(s, prop_b_id), 1);

                ok(
                    ba_object_place_on(s, prop_c_id, prop_a_id, 0.5),
                    "object_place_on",
                );
                assert_vec3(object_pos(s, prop_c_id), [4.0, 0.0, 2.5]);
                assert_bounds(
                    object_bounds(s, prop_c_id, false),
                    [3.0, -1.0, 1.5],
                    [5.0, 1.0, 3.5],
                );
                ok(
                    ba_object_align_to(s, prop_c_id, prop_a_id, 1, BA_ALIGN_CENTER),
                    "object_align_to",
                );
                assert_vec3(object_pos(s, prop_c_id), [0.0, 0.0, 2.5]);
                ok(
                    ba_scene_pose(s, prop_c_id, 0, 0, 4.0, 0.0, 0.0),
                    "scene_pose restore",
                );
                assert_vec3(object_pos(s, prop_c_id), [4.0, 0.0, 0.0]);

                assert_eq!(object_material_slots(s, prop_a_id), vec![material_id]);
                assert_eq!(object_modifiers(s, prop_a_id), vec!["Bevel".to_owned()]);
                assert_eq!(object_shape_keys(s, prop_a_id), vec!["Smile".to_owned()]);
                assert!(object_attributes(s, prop_a_id).contains(&"wear".to_owned()));
                assert!(object_modifiers(s, prop_b_id).is_empty());
                assert!(object_shape_keys(s, prop_b_id).is_empty());

                ok(
                    ba_material_set_float(s, material_id, BA_MAT_ROUGHNESS, 0.17),
                    "material_set_float",
                );
                assert!(approx(
                    material_float(s, material_id, BA_MAT_ROUGHNESS),
                    0.17
                ));
                ok(
                    ba_material_set_color(s, material_id, BA_MAT_BASE_COLOR, 0.2, 0.4, 0.6, 0.8),
                    "material_set_color",
                );
                assert_vec4(
                    material_color(s, material_id, BA_MAT_BASE_COLOR),
                    [0.2, 0.4, 0.6, 0.8],
                );

                assert_vec3(light_pos(s, light_id), [2.0, -3.0, 6.0]);
                ok(
                    ba_light_set_pos(s, light_id, 1.0, -2.0, 5.0),
                    "light_set_pos",
                );
                assert_vec3(light_pos(s, light_id), [1.0, -2.0, 5.0]);
                ok(
                    ba_light_look_at(s, light_id, 0.0, 0.0, 0.0),
                    "light_look_at",
                );
                ok(ba_light_set_energy(s, light_id, 321.0), "light_set_energy");
                assert!(approx(light_energy(s, light_id), 321.0));
                ok(
                    ba_light_set_color(s, light_id, 0.3, 0.6, 0.9),
                    "light_set_color",
                );
                assert_vec3(light_color(s, light_id), [0.3, 0.6, 0.9]);
                ok(
                    ba_light_set_temperature(s, light_id, 5600.0),
                    "light_set_temperature",
                );
                ok(ba_light_set_spread(s, light_id, 0.75), "light_set_spread");
                ok(ba_light_set_shadow(s, light_id, 1), "light_set_shadow");
                ok(
                    ba_light_key_energy(s, light_id, 12, 777.0),
                    "light_key_energy",
                );

                assert_vec3(camera_pos(s, hero_id), [0.0, -6.0, 2.0]);
                ok(
                    ba_camera_set_pos(s, hero_id, 1.0, -5.0, 2.5),
                    "camera_set_pos",
                );
                assert_vec3(camera_pos(s, hero_id), [1.0, -5.0, 2.5]);
                ok(
                    ba_camera_look_at(s, hero_id, 0.0, 0.0, 0.0),
                    "camera_look_at",
                );
                ok(ba_camera_set_lens(s, hero_id, 85.0), "camera_set_lens");
                assert!(approx(camera_lens(s, hero_id), 85.0));
                ok(ba_camera_set_dof(s, hero_id, 4.5, 2.0), "camera_set_dof");
                ok(
                    ba_camera_set_shift(s, hero_id, 0.1, -0.05),
                    "camera_set_shift",
                );
                ok(
                    ba_camera_frame_object(s, hero_id, prop_a_id, 1.5),
                    "camera_frame_object",
                );

                ok(ba_scene_set_frame_range(s, 10, 120), "set_frame_range");
                ok(ba_scene_set_fps(s, 30, 1.001), "set_fps");
                ok(ba_scene_frame(s, 42), "scene_frame");
                assert_eq!(scene_frame(s), 42);
                let updated = scene_info(s);
                assert_eq!(updated.frame_current, 42);
                assert_eq!(updated.frame_start, 10);
                assert_eq!(updated.frame_end, 120);
                assert_eq!(updated.fps, 30);
                assert!(approx(updated.fps_base, 1.001));

                ok(
                    unsafe {
                        ba_ext_state_set(
                            s,
                            state_entity.as_ptr(),
                            state_slot.as_ptr(),
                            saved_state.as_ptr(),
                            saved_state.len(),
                        )
                    },
                    "ext_state_set",
                );
                let mut state_out = [0u8; 16];
                let mut state_len = 0usize;
                ok(
                    unsafe {
                        ba_ext_state_get(
                            s,
                            state_entity.as_ptr(),
                            state_slot.as_ptr(),
                            state_out.as_mut_ptr(),
                            state_out.len(),
                            &mut state_len,
                        )
                    },
                    "ext_state_get",
                );
                assert_eq!(state_len, saved_state.len());
                assert_eq!(&state_out[..state_len], &saved_state);
            });
            edited_flag = edited;
            Ok(())
        })
        .unwrap();
    assert!(edited_flag);
    engine.flush_deferred().unwrap();

    let material_h = engine.find(Kind::Material, "Layered").unwrap();
    let tree = engine.node_tree(material_h).unwrap().unwrap();
    assert_eq!(engine.nodes(tree).unwrap().len(), 4);
    assert_eq!(engine.links(tree).unwrap().len(), 3);
    engine.find_node(tree, "Noise Texture").unwrap();
    engine.find_node(tree, "Bump").unwrap();
    assert!(approx(
        socket_float(&engine, material_h, "Principled BSDF", "Roughness"),
        0.17
    ));
    assert_vec4(
        socket_color(&engine, material_h, "Principled BSDF", "Base Color"),
        [0.2, 0.4, 0.6, 0.8],
    );

    let hidden_h = engine.find(Kind::Object, "Prop_B").unwrap();
    assert_eq!(
        engine.get_json(hidden_h, "hide_viewport").unwrap(),
        serde_json::json!(true)
    );
    assert_eq!(
        engine.get_json(hidden_h, "hide_render").unwrap(),
        serde_json::json!(true)
    );

    let prop_a_h = engine.find(Kind::Object, "Prop_A").unwrap();
    let source_mesh_h = engine.ptr(prop_a_h, "data").unwrap().unwrap();
    let source_geometry = engine.mesh_geometry(source_mesh_h).unwrap();
    assert_eq!(source_geometry.positions.len(), 8);
    assert_eq!(source_geometry.face_offsets.len() - 1, 6);
    let dup_h = engine.find(Kind::Object, "Prop_Dup").unwrap();
    let inst_h = engine.find(Kind::Object, "Prop_Inst").unwrap();
    let dup_mesh_h = engine.ptr(dup_h, "data").unwrap().unwrap();
    let inst_mesh_h = engine.ptr(inst_h, "data").unwrap().unwrap();
    assert_ne!(dup_mesh_h.old(), source_mesh_h.old());
    assert_eq!(inst_mesh_h.old(), source_mesh_h.old());
    let dup_geometry = engine.mesh_geometry(dup_mesh_h).unwrap();
    assert!(
        dup_geometry.positions.len() != source_geometry.positions.len()
            || dup_geometry.face_offsets.len() != source_geometry.face_offsets.len(),
        "deep duplicate mutation must not touch the source mesh"
    );
    let prop_c_h = engine.find(Kind::Object, "Prop_C").unwrap();
    let prop_c_mesh_h = engine.ptr(prop_c_h, "data").unwrap().unwrap();
    let prop_c_geometry = engine.mesh_geometry(prop_c_mesh_h).unwrap();
    assert_eq!(prop_c_geometry.positions.len(), 8);
    assert_eq!(prop_c_geometry.face_offsets.len() - 1, 6);
    assert_vec3(
        json_vec3(engine.get_json(prop_c_h, "location").unwrap()),
        [4.0, 0.0, 0.0],
    );

    let light_h = engine.find(Kind::Object, "Key_Lamp").unwrap();
    let light_data_h = engine.ptr(light_h, "data").unwrap().unwrap();
    assert!(approx(
        engine
            .get_json(light_data_h, "spread")
            .unwrap()
            .as_f64()
            .unwrap() as f32,
        0.75
    ));
    assert!(approx(
        engine
            .get_json(light_data_h, "temperature")
            .unwrap()
            .as_f64()
            .unwrap() as f32,
        5600.0
    ));
    assert_eq!(
        engine.get_json(light_data_h, "use_shadow").unwrap(),
        serde_json::json!(true)
    );
    assert!(
        !engine.items(Kind::Action).is_empty(),
        "light_key_energy should create an animation action"
    );

    let camera_h = engine.find(Kind::Object, "Cam_Hero").unwrap();
    let camera_data_h = engine.ptr(camera_h, "data").unwrap().unwrap();
    assert_eq!(
        engine.get_json(camera_data_h, "dof.use_dof").unwrap(),
        serde_json::json!(true)
    );
    assert!(approx(
        engine
            .get_json(camera_data_h, "dof.focus_distance")
            .unwrap()
            .as_f64()
            .unwrap() as f32,
        4.5
    ));
    assert!(approx(
        engine
            .get_json(camera_data_h, "dof.aperture_fstop")
            .unwrap()
            .as_f64()
            .unwrap() as f32,
        2.0
    ));
    let aperture_ratio = engine
        .get_json(camera_data_h, "dof.aperture_ratio")
        .unwrap()
        .as_f64()
        .unwrap();
    assert!(
        aperture_ratio >= 0.01,
        "aperture_ratio must remain >= 0.01, got {aperture_ratio}"
    );
    assert!(approx(
        engine
            .get_json(camera_data_h, "shift_x")
            .unwrap()
            .as_f64()
            .unwrap() as f32,
        0.1
    ));
    assert!(approx(
        engine
            .get_json(camera_data_h, "shift_y")
            .unwrap()
            .as_f64()
            .unwrap() as f32,
        -0.05
    ));

    let scene_h = engine.active_scene().unwrap();
    let key = ba_ffi::host::ext_state_idprop_key("baku.direct.test.v1");
    let persisted = engine.idprop_get_bytes(scene_h, &key).unwrap();
    assert_eq!(persisted.as_slice(), saved_state.as_slice());
}

#[test]
fn direct_engine_mesh_ops_modifiers_and_shape_keys() {
    let mut engine = NativeEngine::new().unwrap();
    let cube = cube_geometry();
    let bevel_box = create_mesh_object(&mut engine, "BevelBox", &cube);
    let subdiv_box = create_mesh_object(&mut engine, "SubdivBox", &cube);
    let extrude_plane = create_mesh_object(&mut engine, "ExtrudePlane", &plane_geometry());
    let solidify_plane = create_mesh_object(&mut engine, "SolidifyPlane", &plane_geometry());
    let smooth_box = create_mesh_object(&mut engine, "SmoothBox", &cube);
    let merge_mesh = create_mesh_object(&mut engine, "MergeMesh", &merge_geometry());
    let decimate_mesh = create_mesh_object(&mut engine, "DecimateMesh", &grid_geometry(16, 16));
    let join_target = create_mesh_object(&mut engine, "JoinTarget", &cube);
    let join_other = create_mesh_object(&mut engine, "JoinOther", &cube);
    engine
        .set_vec(join_other, "location", &[3.0, 0.0, 0.0])
        .unwrap();
    let update_mesh = create_mesh_object(&mut engine, "UpdateMesh", &cube);
    let mod_mesh = create_mesh_object(&mut engine, "ModMesh", &cube);
    let shape_mesh = create_mesh_object(&mut engine, "ShapeMesh", &cube);
    let shape_key = engine.shape_key_add(shape_mesh, "Smile", false).unwrap();
    let shifted: Vec<f32> = cube
        .positions
        .iter()
        .flat_map(|point| [point[0], point[1], point[2] + 0.5])
        .collect();
    engine
        .key_block_set_points_flat(shape_key, &shifted)
        .unwrap();
    let _ = bevel_box;
    let _ = subdiv_box;
    let _ = extrude_plane;
    let _ = solidify_plane;
    let _ = smooth_box;
    let _ = merge_mesh;
    let _ = decimate_mesh;
    let _ = join_target;
    let _ = join_other;
    let _ = update_mesh;
    let _ = mod_mesh;
    let _ = shape_mesh;
    engine.flush_deferred().unwrap();

    let mut new_positions: Vec<f32> = Vec::new();
    for (index, point) in cube.positions.iter().enumerate() {
        let mut point = *point;
        if index == 0 {
            point[2] += 1.0;
        }
        new_positions.extend(point);
    }

    let mut edited_flag = false;
    engine
        .defer_edit_no_flush(|engine| {
            let ((), edited) = ba_ffi::with_engine_scene(engine, |s| {
                let bevel_id = find_id(s, "BevelBox");
                let subdiv_id = find_id(s, "SubdivBox");
                let extrude_id = find_id(s, "ExtrudePlane");
                let solidify_id = find_id(s, "SolidifyPlane");
                let smooth_id = find_id(s, "SmoothBox");
                let merge_id = find_id(s, "MergeMesh");
                let decimate_id = find_id(s, "DecimateMesh");
                let join_target_id = find_id(s, "JoinTarget");
                let join_other_id = find_id(s, "JoinOther");
                let update_id = find_id(s, "UpdateMesh");
                let mod_id = find_id(s, "ModMesh");
                let shape_id = find_id(s, "ShapeMesh");

                ok(ba_mesh_bevel(s, bevel_id, 0.1, 2, 0.5, 0), "mesh_bevel");
                ok(ba_mesh_subdivide(s, subdiv_id, 1, 0.25), "mesh_subdivide");
                ok(
                    ba_mesh_extrude(s, extrude_id, 0.0, 0.0, 0.5, 0.9),
                    "mesh_extrude",
                );
                ok(ba_mesh_solidify(s, solidify_id, 0.1, 0.0), "mesh_solidify");
                ok(
                    ba_mesh_smooth_verts(s, smooth_id, 0.5, 2),
                    "mesh_smooth_verts",
                );
                ok(
                    ba_mesh_recalc_normals(s, smooth_id, 0),
                    "mesh_recalc_normals",
                );
                ok(
                    ba_mesh_merge_by_distance(s, merge_id, 0.01),
                    "mesh_merge_by_distance",
                );
                ok(ba_mesh_decimate(s, decimate_id, 0.25), "mesh_decimate");
                let others = [join_other_id];
                ok(
                    unsafe { ba_mesh_join(s, join_target_id, others.as_ptr(), others.len()) },
                    "mesh_join",
                );
                assert_ne!(find_status(s, "JoinOther"), BaStatus::Ok);
                ok(
                    unsafe {
                        ba_scene_update_mesh(
                            s,
                            update_id,
                            new_positions.as_ptr(),
                            new_positions.len(),
                            std::ptr::null(),
                            0,
                            std::ptr::null(),
                            0,
                        )
                    },
                    "scene_update_mesh",
                );

                let subsurf = BaModifierSpec {
                    kind: BA_MOD_SUBSURF,
                    param0: 0.0,
                    param1: 0.0,
                    param2: 0.0,
                    param3: 0.0,
                    count: 1,
                    flags: 0,
                    target_id: BA_INVALID_ID,
                    text: std::ptr::null(),
                };
                let c_sub = CString::new("Sub").unwrap();
                ok(
                    unsafe { ba_mesh_add_modifier(s, mod_id, c_sub.as_ptr(), &subsurf) },
                    "mesh_add_modifier subsurf",
                );
                let bevel_spec = BaModifierSpec {
                    kind: BA_MOD_BEVEL,
                    param0: 0.05,
                    param1: 0.5,
                    param2: 0.0,
                    param3: 0.0,
                    count: 2,
                    flags: 0,
                    target_id: BA_INVALID_ID,
                    text: std::ptr::null(),
                };
                let c_bevel_mod = CString::new("BevelMod").unwrap();
                ok(
                    unsafe { ba_mesh_add_modifier(s, mod_id, c_bevel_mod.as_ptr(), &bevel_spec) },
                    "mesh_add_modifier bevel",
                );
                let c_levels = CString::new("levels").unwrap();
                ok(
                    unsafe {
                        ba_mesh_set_modifier_param(
                            s,
                            mod_id,
                            c_sub.as_ptr(),
                            c_levels.as_ptr(),
                            2.0,
                        )
                    },
                    "mesh_set_modifier_param levels",
                );
                let c_width = CString::new("width").unwrap();
                ok(
                    unsafe {
                        ba_mesh_set_modifier_param(
                            s,
                            mod_id,
                            c_bevel_mod.as_ptr(),
                            c_width.as_ptr(),
                            0.1,
                        )
                    },
                    "mesh_set_modifier_param width",
                );
                assert_eq!(
                    object_modifiers(s, mod_id),
                    vec!["Sub".to_owned(), "BevelMod".to_owned()]
                );
                ok(
                    unsafe { ba_mesh_remove_modifier(s, mod_id, c_bevel_mod.as_ptr()) },
                    "mesh_remove_modifier",
                );
                assert_eq!(object_modifiers(s, mod_id), vec!["Sub".to_owned()]);
                ok(
                    unsafe { ba_mesh_apply_modifiers(s, mod_id) },
                    "mesh_apply_modifiers",
                );
                assert!(object_modifiers(s, mod_id).is_empty());

                let c_smile = CString::new("Smile").unwrap();
                ok(
                    unsafe { ba_mesh_set_shape_key_name(s, shape_id, c_smile.as_ptr(), 0.75) },
                    "mesh_set_shape_key_name",
                );
                ok(
                    unsafe { ba_mesh_key_shape_key_name(s, shape_id, c_smile.as_ptr(), 5, 0.25) },
                    "mesh_key_shape_key_name",
                );
            });
            edited_flag = edited;
            Ok(())
        })
        .unwrap();
    assert!(edited_flag);
    engine.flush_deferred().unwrap();

    let face_count = |engine: &NativeEngine, name: &str| -> usize {
        let object = engine.find(Kind::Object, name).unwrap();
        let mesh = engine.ptr(object, "data").unwrap().unwrap();
        engine.mesh_geometry(mesh).unwrap().face_offsets.len() - 1
    };
    let vertex_count = |engine: &NativeEngine, name: &str| -> usize {
        let object = engine.find(Kind::Object, name).unwrap();
        let mesh = engine.ptr(object, "data").unwrap().unwrap();
        engine.mesh_geometry(mesh).unwrap().positions.len()
    };

    assert!(face_count(&engine, "BevelBox") > 6);
    assert!(face_count(&engine, "SubdivBox") > 6);
    assert!(face_count(&engine, "ExtrudePlane") > 1);
    assert!(vertex_count(&engine, "ExtrudePlane") > 4);
    assert!(face_count(&engine, "SolidifyPlane") > 1);
    assert!(vertex_count(&engine, "SolidifyPlane") > 4);
    assert_eq!(vertex_count(&engine, "SmoothBox"), 8);
    assert!(vertex_count(&engine, "MergeMesh") < 6);
    assert!(face_count(&engine, "DecimateMesh") < 256);
    assert_eq!(face_count(&engine, "JoinTarget"), 12);
    assert!(engine.find(Kind::Object, "JoinOther").is_err());

    let update_object = engine.find(Kind::Object, "UpdateMesh").unwrap();
    let update_mesh_h = engine.ptr(update_object, "data").unwrap().unwrap();
    let updated_geometry = engine.mesh_geometry(update_mesh_h).unwrap();
    assert_eq!(updated_geometry.positions.len(), 8);
    assert_eq!(updated_geometry.corner_verts.len(), 24);
    assert_eq!(updated_geometry.face_offsets.len() - 1, 6);
    assert!(approx(updated_geometry.positions[0][2], 0.0));

    let mod_object = engine.find(Kind::Object, "ModMesh").unwrap();
    assert!(
        engine.modifiers(mod_object).unwrap().is_empty(),
        "apply_modifiers should consume the stack"
    );
    assert!(face_count(&engine, "ModMesh") > 6);

    let shape_object = engine.find(Kind::Object, "ShapeMesh").unwrap();
    let shape_mesh_h = engine.ptr(shape_object, "data").unwrap().unwrap();
    let key_h = engine.ptr(shape_mesh_h, "key").unwrap().unwrap();
    let blocks = engine.collection_items(key_h, "block").unwrap();
    let mut smile_value = None;
    for block in blocks {
        if engine.value(block).unwrap().string("name") == "Smile" {
            smile_value = Some(engine.get_json(block, "value").unwrap().as_f64().unwrap() as f32);
        }
    }
    assert!(approx(smile_value.expect("Smile shape key block"), 0.75));
    assert!(!engine.items(Kind::Action).is_empty());
    let actions: Vec<_> = engine.document().actions().collect();
    assert_eq!(actions.len(), 1);
    let curves: Vec<_> = actions[0].all_fcurves().collect();
    assert_eq!(curves.len(), 1);
    assert_eq!(curves[0].rna_path, "key_blocks[\"Smile\"].value");
    assert_eq!(curves[0].keyframes.len(), 1);
    assert_eq!(curves[0].keyframes[0].frame, 5.0);
    assert!(approx(curves[0].keyframes[0].value, 0.25));
    engine.frame_set(5).unwrap();
    engine.flush_deferred().unwrap();
    assert_eq!(engine.frame(), 5);
    engine.evaluate_current().unwrap();
}

#[test]
fn direct_engine_link_asset_with_override() {
    let temp = tempfile::tempdir().unwrap();
    let blend_path = temp.path().join("master_crate.blend");
    let c_path = CString::new(blend_path.to_str().unwrap()).unwrap();

    let mut document_scene = 0u64;
    unsafe {
        ok(ba_scene_new(&mut document_scene), "scene_new");
        let mut crate_id = 0u32;
        ok(
            ba_scene_primitive(
                document_scene,
                c"MasterCrate".as_ptr(),
                0,
                1.0,
                1.0,
                1.0,
                0,
                &mut crate_id,
            ),
            "primitive MasterCrate",
        );
        ok(
            ba_scene_save_blend(document_scene, c_path.as_ptr()),
            "save MasterCrate blend",
        );
        ok(ba_scene_free(document_scene), "free document scene");
    }

    let mut engine = NativeEngine::new().unwrap();
    let mut out_ids = [0u32; 8];
    let mut out_len = 0usize;
    let mut edited_flag = false;
    engine
        .defer_edit_no_flush(|engine| {
            let ((), edited) = ba_ffi::with_engine_scene(engine, |s| {
                // Asking for the size first must not link it a second time.
                for (room, status) in [(0, BaStatus::BufferTooSmall), (8, BaStatus::Ok)] {
                    let linked = unsafe {
                        ba_scene_link_asset(
                            s,
                            c_path.as_ptr(),
                            c"MasterCrate".as_ptr(),
                            1,
                            out_ids.as_mut_ptr(),
                            room,
                            &mut out_len,
                        )
                    };
                    assert_eq!(linked, status);
                }
                assert_eq!(out_len, 1);
                let id = out_ids[0];
                assert_ne!(id, BA_INVALID_ID);
                assert_eq!(object_name(s, id), "MasterCrate");
                assert_eq!(object_kind(s, id), BA_OBJ_MESH);
                assert_eq!(find_id(s, "MasterCrate"), id);
            });
            edited_flag = edited;
            Ok(())
        })
        .unwrap();
    assert!(edited_flag);
    engine.flush_deferred().unwrap();

    let copies = (engine.items(Kind::Object).into_iter())
        .filter(|&o| engine.get_json(o, "name").unwrap().as_str().unwrap().starts_with("MasterCrate"))
        .count();
    // The object in its library and the override of it.
    assert_eq!(copies, 2);
    let object = engine.find(Kind::Object, "MasterCrate").unwrap();
    let mesh = engine.ptr(object, "data").unwrap().unwrap();
    let geometry = engine.mesh_geometry(mesh).unwrap();
    assert!(!geometry.positions.is_empty());
    assert!(geometry.face_offsets.len() > 1);
}

#[test]
fn direct_engine_link_asset_master_propagation_and_multi_camera_cuts() {
    let temp = tempfile::tempdir().unwrap();
    let assets_dir = temp.path().join("assets");
    std::fs::create_dir_all(&assets_dir).unwrap();
    let hero_path = assets_dir.join("hero.blend");
    let shot_path = temp.path().join("shot.blend");

    let build_master = |color: [f32; 3], dims: [f32; 3], mat_name: &str| {
        let mut eng = NativeEngine::new().unwrap();
        let mut overlay = EngineOverlay::default();
        let c_hero = CString::new(hero_path.to_str().unwrap()).unwrap();
        let c_mat = CString::new(mat_name).unwrap();
        eng.defer_edit_no_flush(|engine| {
            let _ = ba_ffi::with_engine_scene_overlay(engine, &mut overlay, |s| unsafe {
                let mut mat_id = 0u32;
                let mut pbr: BaPbr = std::mem::zeroed();
                pbr.base_color = color;
                pbr.roughness = 0.35;
                pbr.ior = 1.45;
                pbr.specular = 0.5;
                ok(ba_scene_pbr(s, c_mat.as_ptr(), &pbr, &mut mat_id), "master pbr");

                let mut hero_id = 0u32;
                ok(
                    ba_scene_primitive(
                        s,
                        c"Hero".as_ptr(),
                        0,
                        dims[0],
                        dims[1],
                        dims[2],
                        0,
                        &mut hero_id,
                    ),
                    "master hero primitive",
                );
                ok(ba_scene_assign(s, hero_id, mat_id), "assign master material");
                ok(ba_scene_save_blend(s, c_hero.as_ptr()), "save hero.blend");
            });
            Ok(())
        })
        .unwrap();
    };

    // 1. Author initial master: blue 1x1x1 Hero.
    build_master([0.05, 0.15, 0.92], [1.0, 1.0, 1.0], "HeroBlue");

    // 2. Author shot.blend linking Hero with override, animating across frames 0..24,
    //    and defining two distinct camera cuts via ba_scene_shot (frame 0 Wide, frame 12 Close).
    {
        let mut eng = NativeEngine::new().unwrap();
        let mut overlay = EngineOverlay::default();
        let c_hero = CString::new(hero_path.to_str().unwrap()).unwrap();
        let c_shot = CString::new(shot_path.to_str().unwrap()).unwrap();
        eng.defer_edit_no_flush(|engine| {
            let _ = ba_ffi::with_engine_scene_overlay(engine, &mut overlay, |s| unsafe {
                ok(ba_scene_sky(s, 0.12, 0.14, 0.18), "sky");
                let mut linked_ids = [0u32; 8];
                let mut linked_len = 0usize;
                ok(
                    ba_scene_link_asset(
                        s,
                        c_hero.as_ptr(),
                        c"Hero".as_ptr(),
                        1,
                        linked_ids.as_mut_ptr(),
                        linked_ids.len(),
                        &mut linked_len,
                    ),
                    "link Hero override",
                );
                assert_eq!(linked_len, 1);
                let hero_id = linked_ids[0];
                // Animate Hero smoothly from x = -1.0 (frame 0) to x = 1.4 (frame 24).
                ok(ba_scene_pose(s, hero_id, 3, 0, -1.0, 0.0, 0.5), "key f0");
                ok(ba_scene_pose(s, hero_id, 3, 24, 1.4, 0.0, 0.5), "key f24");

                let cam_wide = BaCamera {
                    eye: [0.0, -5.5, 2.0],
                    target: [0.0, 0.0, 0.5],
                    lens_mm: 35.0,
                    focus_m: 0.0,
                    fstop: 0.0,
                    shutter: 0.0,
                    shutter_open: 0.0,
                    shutter_close: 0.0,
                    continuous: 0,
                };
                let cam_close = BaCamera {
                    eye: [0.4, -2.6, 0.9],
                    target: [0.2, 0.0, 0.5],
                    lens_mm: 75.0,
                    focus_m: 0.0,
                    fstop: 0.0,
                    shutter: 0.0,
                    shutter_open: 0.0,
                    shutter_close: 0.0,
                    continuous: 0,
                };
                ok(ba_scene_shot(s, 0, c"Wide".as_ptr(), &cam_wide), "shot Wide");
                ok(ba_scene_shot(s, 12, c"Close".as_ptr(), &cam_close), "shot Close");
                ok(ba_scene_save_blend(s, c_shot.as_ptr()), "save shot.blend");
            });
            Ok(())
        })
        .unwrap();
    }

    let render_workbench = |scene: u64, frame: u32, out_png: &std::path::Path| -> image::RgbImage {
        let c_png = CString::new(out_png.to_str().unwrap()).unwrap();
        let film = BaFilm {
            width: 96,
            height: 72,
            samples: 1,
            columns: 0,
            shutter: 0.0,
        };
        unsafe {
            ok(
                ba_scene_set_render_engine(scene, c"WORKBENCH".as_ptr()),
                "set workbench",
            );
            ok(
                ba_scene_render_ex(
                    scene,
                    &film,
                    c"CPU".as_ptr(),
                    [frame].as_ptr(),
                    1,
                    0,
                    c_png.as_ptr(),
                ),
                "render workbench",
            );
        }
        image::open(out_png).unwrap().to_rgb8()
    };

    let dominant_rgb = |img: &image::RgbImage| -> (f64, f64, f64) {
        let (mut r_sum, mut g_sum, mut b_sum, mut count) = (0.0, 0.0, 0.0, 0usize);
        for px in img.pixels() {
            // Focus on strongly saturated hero pixels (excluding neutral grey/dark background).
            let r = px[0] as f64 / 255.0;
            let g = px[1] as f64 / 255.0;
            let b = px[2] as f64 / 255.0;
            let sat = r.max(g).max(b) - r.min(g).min(b);
            if sat > 0.18 {
                r_sum += r;
                g_sum += g;
                b_sum += b;
                count += 1;
            }
        }
        assert!(count > 20, "expected visible saturated Hero pixels, got {count}");
        (r_sum / count as f64, g_sum / count as f64, b_sum / count as f64)
    };

    // 3. Reopen shot.blend before editing master: verify blue pixels + multi-camera cut.
    let c_shot = CString::new(shot_path.to_str().unwrap()).unwrap();
    {
        let mut s = 0u64;
        unsafe { ok(ba_scene_open_native(c_shot.as_ptr(), &mut s), "open shot before") };
        let img11 = render_workbench(s, 11, &temp.path().join("before_f11.png"));
        let img12 = render_workbench(s, 12, &temp.path().join("before_f12.png"));
        let (r, _, b) = dominant_rgb(&img12);
        assert!(b > r + 0.15, "before master edit expected blue Hero, got r={r:.3} b={b:.3}");
        assert_ne!(
            img11.as_raw(),
            img12.as_raw(),
            "camera cut between frame 11 and frame 12 must produce distinct renders"
        );
        unsafe { ok(ba_scene_free(s), "free shot before") };
    }

    // 4. Edit & re-save assets/hero.blend ONLY (red material + 2.2x1.0x1.6 geometry)
    //    WITHOUT touching shot.blend!
    build_master([0.95, 0.05, 0.05], [2.2, 1.0, 1.6], "HeroRed");

    // 5. Reopen shot.blend and verify material propagation, mesh geometry propagation,
    //    local override animation preservation, and multi-camera cut preservation.
    {
        let mut engine = NativeEngine::open(&shot_path).unwrap();
        let mut overlay = EngineOverlay::default();

        // Check mesh geometry updated to 2.2 x 1.0 x 1.6!
        let hero_h = engine.find(Kind::Object, "Hero").unwrap();
        let mesh_h = engine.ptr(hero_h, "data").unwrap().unwrap();
        let geom = engine.mesh_geometry(mesh_h).unwrap();
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for p in &geom.positions {
            for a in 0..3 {
                min[a] = min[a].min(p[a]);
                max[a] = max[a].max(p[a]);
            }
        }
        assert!(
            ((max[0] - min[0]) - 2.2).abs() < 1e-3
                && ((max[1] - min[1]) - 1.0).abs() < 1e-3
                && ((max[2] - min[2]) - 1.6).abs() < 1e-3,
            "mesh geometry did not propagate from updated master: extent = {:?}",
            [max[0] - min[0], max[1] - min[1], max[2] - min[2]]
        );

        // Check local override animation preserved across frames 0, 11, 12, 24!
        let pos_at = |eng: &mut NativeEngine, ov: &mut EngineOverlay, frame: u32| -> [f32; 3] {
            let snap = export_scene_snapshot(eng, ov, frame);
            let e = snapshot_entity_named(&snap, "Hero").expect("Hero entity in snapshot");
            [e.transform[3], e.transform[7], e.transform[11]]
        };
        let p0 = pos_at(&mut engine, &mut overlay, 0);
        let p11 = pos_at(&mut engine, &mut overlay, 11);
        let p12 = pos_at(&mut engine, &mut overlay, 12);
        let p24 = pos_at(&mut engine, &mut overlay, 24);
        assert!(
            (p0[0] - (-1.0)).abs() < 1e-2 && (p24[0] - 1.4).abs() < 1e-2,
            "local override animation lost on master reload: p0={p0:?} p24={p24:?}"
        );
        assert!(
            p11[0] > p0[0] && p12[0] > p11[0] && p24[0] > p12[0],
            "expected smooth monotonic Hero motion across cut: p0={p0:?} p11={p11:?} p12={p12:?} p24={p24:?}"
        );

        // Check multi-camera cut between frame 11 (Wide) and frame 12 (Close)!
        let snap11 = export_scene_snapshot(&mut engine, &mut overlay, 11);
        let snap12 = export_scene_snapshot(&mut engine, &mut overlay, 12);
        let cam11 = snap11.render_settings().camera;
        let cam12 = snap12.render_settings().camera;
        assert_ne!(
            cam11, cam12,
            "expected distinct active cameras at frame 11 vs frame 12"
        );
        let c11 = snap11.camera(cam11).unwrap();
        let c12 = snap12.camera(cam12).unwrap();
        assert!(
            (c11.lens_mm - 35.0).abs() < 1e-2 && (c12.lens_mm - 75.0).abs() < 1e-2,
            "expected Wide (35mm) at f11 and Close (75mm) at f12, got {} vs {}",
            c11.lens_mm,
            c12.lens_mm
        );
    }

    // Check rendered pixels shifted from blue-dominant to red-dominant!
    {
        let mut s = 0u64;
        unsafe { ok(ba_scene_open_native(c_shot.as_ptr(), &mut s), "open shot after") };
        let img11 = render_workbench(s, 11, &temp.path().join("after_f11.png"));
        let img12 = render_workbench(s, 12, &temp.path().join("after_f12.png"));
        let (r, _, b) = dominant_rgb(&img12);
        assert!(
            r > b + 0.15,
            "after master edit expected red Hero without editing shot.blend, got r={r:.3} b={b:.3}"
        );
        assert_ne!(img11.as_raw(), img12.as_raw());
        unsafe { ok(ba_scene_free(s), "free shot after") };
    }
}

#[test]
fn direct_engine_link_asset_parent_hierarchy_and_editable_overrides() {
    let temp = tempfile::tempdir().unwrap();
    let truck_path = temp.path().join("truck.blend");
    let shot_path = temp.path().join("truck_shot.blend");

    // 1. Build a multi-level parented master assembly: Truck -> Cab -> Headlight, Truck -> Wheel_FL.
    let build_truck = |cab_color: [f32; 3], wheel_scale: f32| {
        let mut eng = NativeEngine::new().unwrap();
        let mut overlay = EngineOverlay::default();
        let c_truck = CString::new(truck_path.to_str().unwrap()).unwrap();
        eng.defer_edit_no_flush(|engine| {
            let _ = ba_ffi::with_engine_scene_overlay(engine, &mut overlay, |s| unsafe {
                let mut cab_mat = 0u32;
                let mut pbr: BaPbr = std::mem::zeroed();
                pbr.base_color = cab_color;
                pbr.roughness = 0.3;
                pbr.ior = 1.45;
                pbr.specular = 0.5;
                ok(ba_scene_pbr(s, c"CabPaint".as_ptr(), &pbr, &mut cab_mat), "cab pbr");

                let (mut truck, mut cab, mut headlight, mut wheel) = (0u32, 0u32, 0u32, 0u32);
                ok(
                    ba_scene_primitive(s, c"Truck".as_ptr(), 0, 2.0, 4.0, 0.5, 0, &mut truck),
                    "Truck root",
                );
                ok(
                    ba_scene_primitive(s, c"Cab".as_ptr(), 0, 1.8, 1.6, 1.2, 0, &mut cab),
                    "Cab child",
                );
                ok(ba_scene_assign(s, cab, cab_mat), "assign cab mat");
                ok(ba_scene_parent(s, cab, truck), "parent Cab -> Truck");
                ok(ba_scene_pose(s, cab, 0, 0, 0.0, 1.0, 0.85), "position Cab");

                ok(
                    ba_scene_primitive(s, c"Headlight".as_ptr(), 0, 0.2, 0.2, 0.2, 0, &mut headlight),
                    "Headlight grandchild",
                );
                ok(ba_scene_parent(s, headlight, cab), "parent Headlight -> Cab");
                ok(ba_scene_pose(s, headlight, 0, 0, 0.7, 0.85, 0.0), "position Headlight");

                ok(
                    ba_scene_primitive(
                        s,
                        c"Wheel_FL".as_ptr(),
                        0,
                        0.4 * wheel_scale,
                        0.8 * wheel_scale,
                        0.8 * wheel_scale,
                        0,
                        &mut wheel,
                    ),
                    "Wheel_FL child",
                );
                ok(ba_scene_parent(s, wheel, truck), "parent Wheel_FL -> Truck");
                ok(ba_scene_pose(s, wheel, 0, 0, -1.0, 1.2, -0.2), "position Wheel_FL");

                ok(ba_scene_save_blend(s, c_truck.as_ptr()), "save truck.blend");
            });
            Ok(())
        })
        .unwrap();
    };
    build_truck([0.08, 0.22, 0.85], 1.0);

    // 2. Link "Truck" with make_override = true: must bring in ALL 4 hierarchy objects,
    //    keep "Truck" at index 0, and allow moving/rotating/keyframing every returned handle
    //    and every object from s.objects("*") with ZERO "linked datablock" errors!
    {
        let mut eng = NativeEngine::new().unwrap();
        let mut overlay = EngineOverlay::default();
        let c_truck = CString::new(truck_path.to_str().unwrap()).unwrap();
        let c_shot = CString::new(shot_path.to_str().unwrap()).unwrap();
        eng.defer_edit_no_flush(|engine| {
            let _ = ba_ffi::with_engine_scene_overlay(engine, &mut overlay, |s| unsafe {
                let mut linked_ids = [0u32; 16];
                let mut linked_len = 0usize;
                ok(
                    ba_scene_link_asset(
                        s,
                        c_truck.as_ptr(),
                        c"Truck".as_ptr(),
                        1,
                        linked_ids.as_mut_ptr(),
                        linked_ids.len(),
                        &mut linked_len,
                    ),
                    "link Truck hierarchy override",
                );
                assert_eq!(
                    linked_len, 4,
                    "linking parent OB Truck must include Truck + Cab + Headlight + Wheel_FL"
                );
                let names: Vec<String> = (0..linked_len)
                    .map(|i| object_name(s, linked_ids[i]))
                    .collect();
                assert_eq!(names[0], "Truck", "requested root Truck must be first: {names:?}");
                for expected in ["Cab", "Headlight", "Wheel_FL"] {
                    assert!(
                        names.iter().any(|n| n == expected),
                        "missing descendant {expected} in linked hierarchy: {names:?}"
                    );
                }

                // Move & animate Truck root AND spin Wheel_FL: zero "linked datablock" errors!
                let truck_id = linked_ids[0];
                let wheel_id = linked_ids
                    .iter()
                    .copied()
                    .take(linked_len)
                    .find(|&id| object_name(s, id) == "Wheel_FL")
                    .unwrap();
                ok(ba_scene_pose(s, truck_id, 0, 0, 10.0, 2.0, 0.0), "move Truck .at");
                ok(ba_scene_pose(s, truck_id, 3, 0, 10.0, 2.0, 0.0), "key_loc Truck f0");
                ok(ba_scene_pose(s, truck_id, 3, 24, 22.0, 2.0, 0.0), "key_loc Truck f24");
                ok(ba_scene_pose(s, wheel_id, 4, 0, 0.0, 0.0, 0.0), "key_rot Wheel f0");
                ok(ba_scene_pose(s, wheel_id, 4, 24, std::f32::consts::TAU, 0.0, 0.0), "key_rot Wheel f24");

                // Also verify ba_scene_objects("*") returns ONLY editable scene objects (no hidden linked shadows).
                let mut all_ids = [0u32; 32];
                let mut all_len = 0usize;
                ok(
                    ba_scene_objects(s, c"*".as_ptr(), all_ids.as_mut_ptr(), all_ids.len(), &mut all_len),
                    "scene_objects *",
                );
                let truck_matches: Vec<u32> = all_ids[..all_len]
                    .iter()
                    .copied()
                    .filter(|&id| object_name(s, id) == "Truck")
                    .collect();
                assert_eq!(
                    truck_matches.len(),
                    1,
                    "scene_objects must not expose duplicate read-only linked shadow of Truck"
                );
                ok(ba_scene_pose(s, truck_matches[0], 1, 0, 0.0, 0.0, 0.1), "rot Truck from scene_objects");

                ok(ba_scene_save_blend(s, c_shot.as_ptr()), "save truck_shot.blend");
            });
            Ok(())
        })
        .unwrap();
    }

    // 3. Edit truck.blend ONLY (resize Wheel_FL to 2x and change Cab paint to red),
    //    reopen truck_shot.blend, and verify child geometry updated AND hierarchy moved together!
    build_truck([0.92, 0.06, 0.06], 2.0);
    {
        let mut engine = NativeEngine::open(&shot_path).unwrap();
        let mut overlay = EngineOverlay::default();

        // Verify reopening did not duplicate local override objects across the hierarchy.
        for expected in ["Truck", "Cab", "Headlight", "Wheel_FL"] {
            let local_count = engine
                .items(Kind::Object)
                .into_iter()
                .filter(|&h| {
                    engine
                        .value(h)
                        .is_ok_and(|v| v.ptr("id.lib") == 0 && v.id_name() == expected)
                })
                .count();
            assert_eq!(
                local_count, 1,
                "expected exactly 1 local override for {expected} after reopen, got {local_count}"
            );
        }

        // Check grandchild Headlight world position follows animated Truck root at frame 0 & frame 24!
        let snap0 = export_scene_snapshot(&mut engine, &mut overlay, 0);
        let snap24 = export_scene_snapshot(&mut engine, &mut overlay, 24);
        let truck0 = snapshot_entity_named(&snap0, "Truck").expect("Truck f0");
        let truck24 = snapshot_entity_named(&snap24, "Truck").expect("Truck f24");
        let hl0 = snapshot_entity_named(&snap0, "Headlight").expect("Headlight f0");
        let hl24 = snapshot_entity_named(&snap24, "Headlight").expect("Headlight f24");
        assert!((truck0.transform[3] - 10.0).abs() < 1e-2, "Truck f0 x={}", truck0.transform[3]);
        assert!((truck24.transform[3] - 22.0).abs() < 1e-2, "Truck f24 x={}", truck24.transform[3]);
        assert!(
            ((hl24.transform[3] - hl0.transform[3]) - 12.0).abs() < 1e-2,
            "Headlight must travel +12m with parent Truck: f0={} f24={}",
            hl0.transform[3],
            hl24.transform[3]
        );

        // Check Wheel_FL mesh updated to 2x size from edited master without editing truck_shot.blend!
        let wheel_h = engine.find(Kind::Object, "Wheel_FL").unwrap();
        let wheel_mesh = engine.ptr(wheel_h, "data").unwrap().unwrap();
        let geom = engine.mesh_geometry(wheel_mesh).unwrap();
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        for p in &geom.positions {
            min_x = min_x.min(p[0]);
            max_x = max_x.max(p[0]);
        }
        assert!(
            ((max_x - min_x) - 0.8).abs() < 1e-3,
            "expected updated 2x Wheel_FL width 0.8, got {}",
            max_x - min_x
        );
    }
}

#[test]
fn direct_engine_atomic_rollback_is_byte_identical() {
    let mut engine = NativeEngine::new().unwrap();
    let cube = cube_geometry();
    for index in 0..5 {
        create_mesh_object(&mut engine, &format!("Roll_{index}"), &cube);
    }
    build_layered_material(&mut engine, "Roll_Mat_A");
    build_layered_material(&mut engine, "Roll_Mat_B");
    for index in 0..2 {
        let name = format!("Roll_Light_{index}");
        let data = engine.create(Kind::Light, &name).unwrap();
        let object = engine.create_object(&name, Some(data)).unwrap();
        engine
            .set_vec(object, "location", &[index as f32, 0.0, 3.0])
            .unwrap();
        engine
            .set_json(
                data,
                "energy",
                serde_json::json!(100.0 * (index as f32 + 1.0)),
            )
            .unwrap();
    }
    engine.flush_deferred().unwrap();

    let before = engine.exact_save().to_vec();
    let checkpoint = engine.checkpoint();

    let mut edited_flag = false;
    engine
        .defer_edit_no_flush(|engine| {
            let ((), edited) = ba_ffi::with_engine_scene(engine, |s| {
                let mut ids = [0u32; 5];
                for (slot, index) in (0..5).enumerate() {
                    ids[slot] = find_id(s, &format!("Roll_{index}"));
                }
                ok(ba_object_move_by(s, ids[0], 1.0, 2.0, 3.0), "move Roll_0");
                ok(ba_object_set_hidden(s, ids[1], 1), "hide Roll_1");
                ok(
                    ba_object_rotate_by(s, ids[2], 0.0, 0.0, 0.25),
                    "rotate Roll_2",
                );
                ok(ba_object_delete(s, ids[3]), "delete Roll_3");
                let mut dup = BA_INVALID_ID;
                let c_dup = CString::new("Roll_Dup").unwrap();
                ok(
                    unsafe { ba_object_duplicate(s, ids[4], c_dup.as_ptr(), 0, &mut dup) },
                    "duplicate Roll_4",
                );
                let materials = list_materials(s);
                assert_eq!(materials.len(), 2);
                ok(
                    ba_material_set_float(s, materials[0], BA_MAT_ROUGHNESS, 0.11),
                    "material roughness",
                );
                let lights = list_lights(s);
                assert_eq!(lights.len(), 2);
                ok(ba_light_set_energy(s, lights[0], 42.0), "light energy");
                ok(ba_scene_frame(s, 33), "scene frame");
            });
            edited_flag = edited;
            Ok(())
        })
        .unwrap();
    assert!(edited_flag);

    engine.restore(&checkpoint).unwrap();
    assert_eq!(engine.exact_save(), before.as_slice());
    assert!(engine.find(Kind::Object, "Roll_3").is_ok());
    assert!(engine.find(Kind::Object, "Roll_Dup").is_err());
}

#[test]
fn direct_engine_synthetic_1000_object_scene_delta_and_rollback() {
    let mut engine = NativeEngine::new().unwrap();
    let shared_mesh = engine.create(Kind::Mesh, "SharedMesh").unwrap();
    engine.mesh_replace(shared_mesh, &cube_geometry()).unwrap();
    for index in 0..1000 {
        let name = format!("Item_{index:04}");
        engine.create_object(&name, Some(shared_mesh)).unwrap();
    }
    for index in 0..5 {
        let material = engine
            .create(Kind::Material, &format!("Syn_Mat_{index}"))
            .unwrap();
        engine.enable_nodes(material).unwrap();
    }
    for index in 0..3 {
        let name = format!("Syn_Light_{index}");
        let data = engine.create(Kind::Light, &name).unwrap();
        engine.create_object(&name, Some(data)).unwrap();
        engine
            .set_json(
                data,
                "energy",
                serde_json::json!(100.0 * (index as f32 + 1.0)),
            )
            .unwrap();
    }
    engine.flush_deferred().unwrap();

    let ((), _) = ba_ffi::with_engine_scene(&mut engine, |s| {
        let info = scene_info(s);
        assert_eq!(info.is_engine_backed, 1);
        assert!(
            info.object_count >= 1000,
            "object_count {}",
            info.object_count
        );
        assert_eq!(info.material_count, 5);
        assert_eq!(info.light_count, 3);
        let matching = list_objects(s, "Item_09*");
        assert_eq!(matching.len(), 100);
        let mut seen = HashSet::new();
        for id in matching {
            let name = object_name(s, id);
            assert!(name.starts_with("Item_09"), "unexpected {name}");
            assert!(seen.insert(name));
        }
    });

    let before = engine.exact_save().to_vec();
    let checkpoint = engine.checkpoint();

    let mut edited_flag = false;
    engine
        .defer_edit_no_flush(|engine| {
            let ((), edited) = ba_ffi::with_engine_scene(engine, |s| {
                let target = find_id(s, "Item_0500");
                ok(
                    ba_object_move_by(s, target, 10.0, 0.0, 0.0),
                    "move Item_0500",
                );
                let materials = list_materials(s);
                assert_eq!(materials.len(), 5);
                ok(
                    ba_material_set_float(s, materials[0], BA_MAT_ROUGHNESS, 0.25),
                    "synthetic material roughness",
                );
                let mut light_id = 0u32;
                let c_light = CString::new("Syn_Light_0").unwrap();
                ok(
                    unsafe { ba_light_find(s, c_light.as_ptr(), &mut light_id) },
                    "find synthetic light",
                );
                ok(
                    ba_light_set_energy(s, light_id, 999.0),
                    "synthetic light energy",
                );
                ok(ba_scene_frame(s, 77), "synthetic frame");
            });
            edited_flag = edited;
            Ok(())
        })
        .unwrap();
    assert!(edited_flag);
    engine.flush_deferred().unwrap();

    let shared_h = engine
        .ptr(engine.find(Kind::Object, "Item_0000").unwrap(), "data")
        .unwrap()
        .unwrap();
    let mut untouched = 0usize;
    for object in engine.items(Kind::Object) {
        let name = engine.value(object).unwrap().id_name().to_owned();
        if !name.starts_with("Item_") {
            continue;
        }
        let location = json_vec3(engine.get_json(object, "location").unwrap());
        if name == "Item_0500" {
            assert_vec3(location, [10.0, 0.0, 0.0]);
        } else {
            assert_vec3(location, [0.0, 0.0, 0.0]);
            let data = engine.ptr(object, "data").unwrap().unwrap();
            assert_eq!(data.old(), shared_h.old());
            untouched += 1;
        }
    }
    assert_eq!(untouched, 999);
    assert_eq!(engine.frame(), 77);

    let untouched_material = engine.find(Kind::Material, "Syn_Mat_1").unwrap();
    assert!(approx(
        socket_float(&engine, untouched_material, "Principled BSDF", "Roughness"),
        0.5
    ));
    let untouched_light = engine.find(Kind::Object, "Syn_Light_1").unwrap();
    let untouched_light_data = engine.ptr(untouched_light, "data").unwrap().unwrap();
    assert!(approx(
        engine
            .get_json(untouched_light_data, "energy")
            .unwrap()
            .as_f64()
            .unwrap() as f32,
        200.0
    ));

    engine.restore(&checkpoint).unwrap();
    assert_eq!(engine.exact_save(), before.as_slice());
}

#[test]
fn standalone_document_fallback_and_open_native_parity() {
    let mut scene = 0u64;
    unsafe {
        ok(ba_scene_new(&mut scene), "scene_new");
    }

    let mut prop_a = 0u32;
    let mut prop_b = 0u32;
    unsafe {
        ok(
            ba_scene_primitive(scene, c"Prop_A".as_ptr(), 0, 1.0, 1.0, 1.0, 0, &mut prop_a),
            "primitive Prop_A",
        );
        ok(
            ba_scene_primitive(scene, c"Prop_B".as_ptr(), 1, 2.0, 2.0, 0.0, 0, &mut prop_b),
            "primitive Prop_B",
        );
    }
    let pbr = BaPbr {
        base_color: [0.2, 0.4, 0.6],
        roughness: 0.35,
        ior: 1.5,
        ..Default::default()
    };
    let mut material_id = 0u32;
    unsafe {
        ok(
            ba_scene_pbr(scene, c"Lacquer".as_ptr(), &pbr, &mut material_id),
            "scene_pbr Lacquer",
        );
    }
    ok(ba_scene_assign(scene, prop_a, material_id), "scene_assign");

    let lamp = BaLight {
        kind: 4,
        eye: [2.0, -3.0, 5.0],
        target: [0.0, 0.0, 0.0],
        rgb: [1.0, 0.9, 0.8],
        energy: 500.0,
        size: 1.0,
        kelvin: 0.0,
        angle: 1.0,
        blend: 0.25,
    };
    let mut light_id = 0u32;
    unsafe {
        ok(
            ba_scene_add_light(scene, &lamp, &mut light_id),
            "scene_add_light",
        );
    }

    let camera = BaCamera {
        eye: [0.0, -5.0, 2.0],
        target: [0.0, 0.0, 0.0],
        lens_mm: 50.0,
        focus_m: 0.0,
        fstop: 0.0,
        shutter: 0.0,
        shutter_open: 0.0,
        shutter_close: 0.0,
        continuous: 0,
    };
    let mut camera_id = 0u32;
    unsafe {
        ok(
            ba_camera_add(scene, c"Cam_Main".as_ptr(), &camera, &mut camera_id),
            "camera_add",
        );
    }

    let info = scene_info(scene);
    assert_eq!(info.is_engine_backed, 0);
    assert_eq!(info.object_count, 4);
    assert_eq!(info.mesh_count, 2);
    assert_eq!(info.material_count, 1);
    assert_eq!(info.light_count, 1);
    assert_eq!(info.camera_count, 1);
    assert_eq!(info.collection_count, 1);
    assert_eq!(info.has_bounds, 1);
    assert_vec3(info.bounds_min, [-1.0, -1.0, -0.5]);
    assert_vec3(info.bounds_max, [1.0, 1.0, 0.5]);

    let c_prop_a = CString::new("Prop_A").unwrap();
    let mut found = 0u32;
    unsafe {
        ok(
            ba_scene_find_object(scene, c_prop_a.as_ptr(), &mut found),
            "fallback find object",
        );
    }
    assert_eq!(found, prop_a);
    let all = list_objects(scene, "");
    assert_eq!(all.len(), 4);
    assert!(all.contains(&prop_a));
    assert!(all.contains(&prop_b));
    let prop_only = list_objects(scene, "Prop_*");
    assert_eq!(
        prop_only.into_iter().collect::<HashSet<_>>(),
        HashSet::from([prop_a, prop_b])
    );

    assert_eq!(object_name(scene, prop_a), "Prop_A");
    assert_eq!(object_kind(scene, prop_a), BA_OBJ_MESH);
    assert_bounds(
        object_bounds(scene, prop_a, false),
        [-0.5, -0.5, -0.5],
        [0.5, 0.5, 0.5],
    );
    assert_vec3(object_pos(scene, prop_a), [0.0, 0.0, 0.0]);
    assert_vec3(object_rot(scene, prop_a), [0.0, 0.0, 0.0]);
    assert_vec3(object_scale(scene, prop_a), [1.0, 1.0, 1.0]);
    ok(
        ba_object_move_by(scene, prop_a, 1.0, 2.0, 3.0),
        "fallback move_by",
    );
    assert_vec3(object_pos(scene, prop_a), [1.0, 2.0, 3.0]);
    ok(
        ba_object_rotate_by(scene, prop_a, 0.0, 0.0, 0.5),
        "fallback rotate_by",
    );
    assert_vec3(object_rot(scene, prop_a), [0.0, 0.0, 0.5]);

    ok(ba_scene_parent(scene, prop_b, prop_a), "fallback parent");
    let mut has_parent = 0u32;
    let mut parent_id = 0u32;
    unsafe {
        ok(
            ba_object_get_parent(scene, prop_b, &mut has_parent, &mut parent_id),
            "fallback get_parent",
        );
    }
    assert_eq!(has_parent, 1);
    assert_eq!(parent_id, prop_a);
    assert_eq!(object_children(scene, prop_a), vec![prop_b]);
    ok(ba_object_unparent(scene, prop_b), "fallback unparent");
    unsafe {
        ok(
            ba_object_get_parent(scene, prop_b, &mut has_parent, &mut parent_id),
            "fallback get_parent cleared",
        );
    }
    assert_eq!(has_parent, 0);

    ok(ba_object_set_hidden(scene, prop_b, 1), "fallback hide");
    assert_eq!(object_hidden(scene, prop_b), 1);
    ok(ba_object_set_hidden(scene, prop_b, 0), "fallback unhide");
    assert_eq!(object_hidden(scene, prop_b), 0);

    let c_copy = CString::new("Prop_Copy").unwrap();
    let mut copy_id = 0u32;
    unsafe {
        ok(
            ba_object_duplicate(scene, prop_a, c_copy.as_ptr(), 0, &mut copy_id),
            "fallback duplicate",
        );
    }
    assert_ne!(copy_id, prop_a);
    assert_eq!(object_name(scene, copy_id), "Prop_Copy");
    assert_eq!(object_kind(scene, copy_id), BA_OBJ_MESH);
    ok(ba_object_delete(scene, copy_id), "fallback delete");
    assert_ne!(
        unsafe {
            let mut missing = 0u32;
            ba_scene_find_object(scene, c_copy.as_ptr(), &mut missing)
        },
        BaStatus::Ok
    );

    assert_eq!(object_material_slots(scene, prop_a), vec![material_id]);
    assert!(object_modifiers(scene, prop_a).is_empty());
    assert!(object_shape_keys(scene, prop_a).is_empty());
    assert!(object_attributes(scene, prop_a).is_empty());

    assert_eq!(material_name(scene, material_id), "Lacquer");
    ok(
        ba_material_set_float(scene, material_id, BA_MAT_ROUGHNESS, 0.2),
        "fallback material set float",
    );
    assert!(approx(
        material_float(scene, material_id, BA_MAT_ROUGHNESS),
        0.2
    ));
    ok(
        ba_material_set_color(scene, material_id, BA_MAT_BASE_COLOR, 0.1, 0.2, 0.3, 0.4),
        "fallback material set color",
    );
    assert_vec4(
        material_color(scene, material_id, BA_MAT_BASE_COLOR),
        [0.1, 0.2, 0.3, 0.4],
    );

    assert_eq!(list_lights(scene), vec![light_id]);
    let lamp_name = light_name(scene, light_id);
    assert_eq!(lamp_name, "Light");
    let c_lamp = CString::new(lamp_name).unwrap();
    let mut found_light = 0u32;
    unsafe {
        ok(
            ba_light_find(scene, c_lamp.as_ptr(), &mut found_light),
            "fallback light_find",
        );
    }
    assert_eq!(found_light, light_id);
    let mut light_object_id = 0u32;
    unsafe {
        ok(
            ba_light_as_object(scene, light_id, &mut light_object_id),
            "fallback light_as_object",
        );
    }
    assert_ne!(light_object_id, light_id);
    assert_eq!(object_name(scene, light_object_id), "Light");
    assert_eq!(object_kind(scene, light_object_id), BA_OBJ_LIGHT);
    assert_vec3(light_pos(scene, light_id), [2.0, -3.0, 5.0]);
    ok(
        ba_light_set_pos(scene, light_id, 4.0, 5.0, 6.0),
        "fallback light_set_pos",
    );
    assert_vec3(light_pos(scene, light_id), [4.0, 5.0, 6.0]);
    ok(
        ba_light_look_at(scene, light_id, 0.0, 1.0, 0.0),
        "fallback light_look_at",
    );
    ok(
        ba_light_set_energy(scene, light_id, 750.0),
        "fallback light_set_energy",
    );
    assert!(approx(light_energy(scene, light_id), 750.0));
    ok(
        ba_light_set_color(scene, light_id, 0.25, 0.5, 0.75),
        "fallback light_set_color",
    );
    assert_vec3(light_color(scene, light_id), [0.25, 0.5, 0.75]);
    ok(
        ba_light_set_temperature(scene, light_id, 4800.0),
        "fallback light_set_temperature",
    );
    ok(
        ba_light_set_shadow(scene, light_id, 1),
        "fallback light_set_shadow",
    );

    assert_eq!(list_cameras(scene), vec![camera_id]);
    assert_eq!(camera_name(scene, camera_id), "Cam_Main");
    let c_cam = CString::new("Cam_Main").unwrap();
    let mut found_camera = 0u32;
    unsafe {
        ok(
            ba_camera_find(scene, c_cam.as_ptr(), &mut found_camera),
            "fallback camera_find",
        );
    }
    assert_eq!(found_camera, camera_id);
    let mut camera_object_id = 0u32;
    unsafe {
        ok(
            ba_camera_as_object(scene, camera_id, &mut camera_object_id),
            "fallback camera_as_object",
        );
    }
    assert_ne!(camera_object_id, camera_id);
    assert_eq!(object_kind(scene, camera_object_id), BA_OBJ_CAMERA);
    ok(
        ba_camera_set_active(scene, camera_id),
        "fallback camera_set_active",
    );
    let mut active_camera = 0u32;
    unsafe {
        ok(
            ba_camera_active(scene, &mut active_camera),
            "fallback camera_active",
        );
    }
    assert_eq!(active_camera, camera_id);
    assert_vec3(camera_pos(scene, camera_id), [0.0, -5.0, 2.0]);
    ok(
        ba_camera_set_pos(scene, camera_id, 1.0, -4.0, 3.0),
        "fallback camera_set_pos",
    );
    assert_vec3(camera_pos(scene, camera_id), [1.0, -4.0, 3.0]);
    ok(
        ba_camera_look_at(scene, camera_id, 0.0, 0.0, 0.0),
        "fallback camera_look_at",
    );
    ok(
        ba_camera_set_lens(scene, camera_id, 35.0),
        "fallback camera_set_lens",
    );
    assert!(approx(camera_lens(scene, camera_id), 35.0));
    ok(
        ba_camera_set_dof(scene, camera_id, 3.0, 2.8),
        "fallback camera_set_dof",
    );
    ok(
        ba_camera_set_shift(scene, camera_id, 0.1, -0.05),
        "fallback camera_set_shift",
    );
    ok(
        ba_camera_frame_object(scene, camera_id, prop_a, 1.2),
        "fallback camera_frame_object",
    );

    ok(
        ba_scene_set_frame_range(scene, 5, 60),
        "fallback set_frame_range",
    );
    ok(ba_scene_set_fps(scene, 30, 1.0), "fallback set_fps");
    ok(ba_scene_frame(scene, 12), "fallback scene_frame");
    assert_eq!(scene_frame(scene), 12);
    let updated = scene_info(scene);
    assert_eq!(updated.frame_current, 12);
    assert_eq!(updated.frame_start, 5);
    assert_eq!(updated.frame_end, 60);
    assert_eq!(updated.fps, 30);
    assert!(approx(updated.fps_base, 1.0));
    ok(unsafe { ba_scene_free(scene) }, "fallback scene_free");

    let mut source = NativeEngine::new().unwrap();
    let material = build_layered_material(&mut source, "OpenLayered");
    let mesh = source.create(Kind::Mesh, "OpenMesh").unwrap();
    source.mesh_replace(mesh, &cube_geometry()).unwrap();
    let object = source.create_object("OpenMesh", Some(mesh)).unwrap();
    source.append_material(object, material).unwrap();
    for index in 0..2 {
        let name = format!("OpenLight_{index}");
        let data = source.create(Kind::Light, &name).unwrap();
        let light_object = source.create_object(&name, Some(data)).unwrap();
        source
            .set_vec(light_object, "location", &[index as f32, 0.0, 3.0])
            .unwrap();
        source
            .set_json(data, "energy", serde_json::json!(200.0))
            .unwrap();
    }
    source.flush_deferred().unwrap();

    let temp = tempfile::tempdir().unwrap();
    let blend_path = temp.path().join("opened.blend");
    std::fs::write(&blend_path, source.exact_save()).unwrap();
    let reopened = NativeEngine::open(&blend_path).unwrap();
    let reopened_material = reopened.find(Kind::Material, "OpenLayered").unwrap();
    let reopened_tree = reopened.node_tree(reopened_material).unwrap().unwrap();
    assert_eq!(reopened.nodes(reopened_tree).unwrap().len(), 4);
    assert_eq!(reopened.links(reopened_tree).unwrap().len(), 3);

    let c_path = CString::new(blend_path.to_str().unwrap()).unwrap();
    let mut native_scene = 0u64;
    unsafe {
        ok(
            ba_scene_open_native(c_path.as_ptr(), &mut native_scene),
            "scene_open_native",
        );
    }
    let native_info = scene_info(native_scene);
    assert_eq!(native_info.is_engine_backed, 1);
    assert_eq!(native_info.object_count, 3);
    assert_eq!(native_info.mesh_count, 1);
    assert_eq!(native_info.material_count, 1);
    assert_eq!(native_info.light_count, 2);
    assert_eq!(native_info.camera_count, 0);
    // No user collections exist; the master collection is not top-level.
    assert_eq!(native_info.collection_count, 0);
    assert_eq!(native_info.has_active_camera, 0);
    assert_eq!(native_info.active_camera_id, BA_INVALID_ID);
    assert_eq!(list_lights(native_scene).len(), 2);
    let materials = list_materials(native_scene);
    assert_eq!(materials.len(), 1);
    assert_eq!(material_name(native_scene, materials[0]), "OpenLayered");
    ok(
        unsafe { ba_scene_free(native_scene) },
        "free opened native scene",
    );
    assert_eq!(
        unsafe { ba_scene_free(native_scene) },
        BaStatus::InvalidHandle
    );
}

fn fluid_tub_triangles() -> (Vec<f32>, Vec<u32>) {
    let segs = 32usize;
    let r_in = 0.34f32;
    let r_out = 0.42f32;
    let z_bot_out = 0.06f32;
    let z_bot_in = 0.12f32;
    let z_rim = 0.50f32;
    let profile = [
        (r_out, z_bot_out),
        (r_out, z_rim),
        (r_in, z_rim),
        (r_in, z_bot_in),
    ];
    let mut verts: Vec<[f32; 3]> = vec![[0.0, 0.0, z_bot_out], [0.0, 0.0, z_bot_in]];
    for &(r, z) in &profile {
        for s in 0..segs {
            let a = std::f32::consts::TAU * (s as f32) / (segs as f32);
            verts.push([r * a.cos(), r * a.sin(), z]);
        }
    }
    let ring = |k: usize, s: usize| (2 + k * segs + (s % segs)) as u32;
    let mut tris: Vec<u32> = Vec::new();
    for s in 0..segs {
        tris.extend([0, ring(0, s + 1), ring(0, s)]);
    }
    for k in 0..3 {
        for s in 0..segs {
            let a = ring(k, s);
            let b = ring(k, s + 1);
            let c = ring(k + 1, s + 1);
            let d = ring(k + 1, s);
            tris.extend([a, b, c, a, c, d]);
        }
    }
    for s in 0..segs {
        tris.extend([1, ring(3, s), ring(3, s + 1)]);
    }
    (verts.into_iter().flatten().collect(), tris)
}

fn fluid_mesh_stats(engine: &NativeEngine, name: &str) -> Option<(usize, usize)> {
    let object = engine.find(Kind::Object, name).ok()?;
    let mesh = engine.ptr(object, "data").ok()??;
    let geometry = engine.mesh_geometry(mesh).ok()?;
    Some((
        geometry.positions.len(),
        geometry.face_offsets.len().saturating_sub(1),
    ))
}

fn fluid_material_node_types(engine: &NativeEngine, object_name: &str) -> Vec<String> {
    let object = engine.find(Kind::Object, object_name).unwrap();
    let mesh = engine.ptr(object, "data").unwrap().unwrap();
    let slots = engine.material_slots(mesh).unwrap();
    let material = slots
        .into_iter()
        .flatten()
        .next()
        .unwrap_or_else(|| panic!("{object_name} has no material"));
    let tree = engine.node_tree(material).unwrap().unwrap();
    engine
        .nodes(tree)
        .unwrap()
        .into_iter()
        .map(|node| {
            engine
                .value(node)
                .unwrap()
                .string("idname")
                .to_owned()
        })
        .collect()
}

#[test]
fn direct_engine_fluid_lifecycle_materializes_persists_caches_and_rolls_back() {
    let mut engine = NativeEngine::new().unwrap();
    let light_data = engine.create(Kind::Light, "FluidTestLight").unwrap();
    let light_object = engine
        .create_object("FluidTestLight", Some(light_data))
        .unwrap();
    engine
        .set_vec(light_object, "location", &[2.0, -2.0, 4.0])
        .unwrap();
    engine
        .set_json(light_data, "energy", serde_json::json!(800.0))
        .unwrap();
    let camera_data = engine.create(Kind::Camera, "FluidTestCamera").unwrap();
    let camera_object = engine
        .create_object("FluidTestCamera", Some(camera_data))
        .unwrap();
    engine
        .set_vec(camera_object, "location", &[0.0, -2.5, 1.6])
        .unwrap();
    let scene_h = engine.active_scene().unwrap();
    engine
        .set_ptr(scene_h, "camera", Some(camera_object))
        .unwrap();
    engine.flush_deferred().unwrap();

    let mut overlay = EngineOverlay::default();
    let (xyz, indices) = fluid_tub_triangles();
    let vertex_count = xyz.len() / 3;
    let triangle_count = indices.len() / 3;
    let domain = BaLiquidDomain {
        min: [-0.65, -0.65, 0.0],
        max: [0.65, 0.65, 1.0],
        grid: [32, 32, 24],
        fps: 24.0,
        particles_per_cell: 8,
        jitter: 0.7,
        rate: 85.0,
        weber: 1.5,
        eject: 0.25,
        custom_adhesion: 1,
        adhesion_strength: 22.0,
        contact_angle_deg: 26.0,
        wall_friction: 0.95,
        yield_stress: 4.5,
        detach_velocity: 1.4,
        band_voxels: 2.5,
        pin_noise: 0.25,
        custom_splash: 1,
        splash_enabled: 1,
        velocity_threshold: 0.9,
        crest_threshold: 0.06,
        radius_min_m: 0.0015,
        radius_max_m: 0.0045,
        lifetime_s: 2.0,
        air_drag: 0.25,
        max_particles: 0,
        max_whitewater: 0,
        viscosity: -1.0,
        surface_tension: -1.0,
    };
    let look = BaLiquidLook::default();
    let emitters = [
        BaEmitter {
            kind: BA_EMITTER_BOX,
            continuous: 0,
            start_frame: 0,
            end_frame: 0,
            p0: [-0.31, -0.31, 0.13],
            p1: [0.31, 0.31, 0.485],
            jitter: -1.0,
            ..Default::default()
        },
        BaEmitter {
            kind: BA_EMITTER_JET,
            continuous: 1,
            start_frame: 0,
            end_frame: 10,
            p0: [-0.14, 0.0, 0.80],
            p1: [0.45, 0.0, -3.0],
            velocity: [0.45, 0.0, -3.0],
            r0: 0.045,
            spread: 0.04,
            turbulence: 0.08,
            jitter: -1.0,
            ..Default::default()
        },
    ];

    // Turn 1: register the liquid, materialize frame 10, verify PR #487 nodes and wetting.
    engine
        .defer_edit_no_flush(|eng| {
            let ((), _) = with_engine_scene_overlay(eng, &mut overlay, |scene| {
                let mut tub_id = 0u32;
                ok(
                    unsafe {
                        ba_scene_add_mesh(
                            scene,
                            c"Tub".as_ptr(),
                            xyz.as_ptr(),
                            vertex_count,
                            indices.as_ptr(),
                            triangle_count,
                            &mut tub_id,
                        )
                    },
                    "add fluid tub",
                );
                let obstacles = [BaObstacle {
                    scene,
                    id: tub_id,
                    sticky: 1,
                    center: [0.0; 3],
                    half_extents: [0.0; 3],
                    adhesion: 24.0,
                    friction: 1.0,
                }];
                ok(
                    unsafe {
                        ba_scene_liquid(
                            scene,
                            c"blood".as_ptr(),
                            u32::MAX,
                            &domain,
                            &look,
                            emitters.as_ptr(),
                            emitters.len(),
                            obstacles.as_ptr(),
                            obstacles.len(),
                        )
                    },
                    "turn 1 ba_scene_liquid",
                );
            });
            Ok(())
        })
        .unwrap();
    assert_eq!(overlay.fluid_source_count(), 1);
    let qa = engine_qa_summary_with_overlay(&engine, Some(&overlay));
    assert_eq!(qa["fluid_sources"], 1);
    assert!(
        engine_materialize_overlay(&mut engine, &mut overlay, 10).unwrap(),
        "first materialization must do work"
    );
    engine.flush_deferred().unwrap();

    let (liquid_vertices, liquid_faces) =
        fluid_mesh_stats(&engine, "Fluid.0.Liquid").expect("Fluid.0.Liquid missing");
    assert!(liquid_vertices > 0 && liquid_faces > 0);
    let liquid_nodes = fluid_material_node_types(&engine, "Fluid.0.Liquid");
    let count_node = |name: &str| {
        liquid_nodes
            .iter()
            .filter(|node| node.as_str() == name)
            .count()
    };
    assert_eq!(
        count_node("ShaderNodeBsdfPrincipled"),
        1,
        "expected single consolidated blood BSDF, got {liquid_nodes:?}"
    );
    assert_eq!(count_node("ShaderNodeMixShader"), 0);
    assert_eq!(count_node("ShaderNodeVolumePrincipled"), 1);
    assert_eq!(count_node("ShaderNodeVolumeAbsorption"), 0);
    assert_eq!(count_node("ShaderNodeVolumeScatter"), 0);
    assert_eq!(count_node("ShaderNodeAddShader"), 0);
    assert!(liquid_nodes.iter().any(|node| node == "ShaderNodeValToRGB"));

    let mut saw_wetting = false;
    if let Some((vertices, faces)) = fluid_mesh_stats(&engine, "Fluid.0.Spray") {
        assert!(vertices > 0 && faces > 0);
    }
    if let Some((vertices, faces)) = fluid_mesh_stats(&engine, "Fluid.0.Wetting.0") {
        assert!(vertices > 0 && faces > 0);
        saw_wetting = true;
        let object = engine.find(Kind::Object, "Fluid.0.Wetting.0").unwrap();
        let mesh = engine.ptr(object, "data").unwrap().unwrap();
        let attributes = engine.mesh_attributes(mesh).unwrap();
        assert!(
            attributes.iter().any(|attribute| attribute.name == "wet_mask"),
            "Wetting.0 must carry a wet_mask attribute"
        );
        assert_eq!(
            engine
                .get_json(object, "visible_shadow")
                .unwrap()
                .as_bool(),
            Some(false)
        );
        let wetting_nodes = fluid_material_node_types(&engine, "Fluid.0.Wetting.0");
        assert!(wetting_nodes.iter().any(|node| node == "ShaderNodeAttribute"));
    }
    assert!(saw_wetting, "expected sticky tub to generate Fluid.0.Wetting.0");
    let steps_after_10 = overlay.total_liquid_sim_steps();
    assert!(steps_after_10 > 0);

    // Turn 2: warm delta touching only light energy must not resimulate.
    let light_object = engine.find(Kind::Object, "FluidTestLight").unwrap();
    let light_data = engine.ptr(light_object, "data").unwrap().unwrap();
    engine
        .set_json(light_data, "energy", serde_json::json!(1400.0))
        .unwrap();
    engine.flush_deferred().unwrap();
    assert_eq!(overlay.fluid_source_count(), 1);
    engine_materialize_overlay(&mut engine, &mut overlay, 10).unwrap();
    engine.flush_deferred().unwrap();
    assert_eq!(overlay.total_liquid_sim_steps(), steps_after_10);
    let (vertices, faces) =
        fluid_mesh_stats(&engine, "Fluid.0.Liquid").expect("warm Fluid.0.Liquid missing");
    assert!(vertices > 0 && faces > 0);
    let warm_nodes = fluid_material_node_types(&engine, "Fluid.0.Liquid");
    assert_eq!(
        warm_nodes
            .iter()
            .filter(|node| node.as_str() == "ShaderNodeBsdfPrincipled")
            .count(),
        1
    );
    assert_eq!(
        warm_nodes
            .iter()
            .filter(|node| node.as_str() == "ShaderNodeMixShader")
            .count(),
        0
    );
    assert_eq!(
        warm_nodes
            .iter()
            .filter(|node| node.as_str() == "ShaderNodeVolumePrincipled")
            .count(),
        1
    );
    assert_eq!(
        warm_nodes
            .iter()
            .filter(|node| node.as_str() == "ShaderNodeVolumeAbsorption")
            .count(),
        0
    );
    assert_eq!(
        warm_nodes
            .iter()
            .filter(|node| node.as_str() == "ShaderNodeVolumeScatter")
            .count(),
        0
    );
    assert_eq!(
        warm_nodes
            .iter()
            .filter(|node| node.as_str() == "ShaderNodeAddShader")
            .count(),
        0
    );

    // Turn 3: backward seek to frame 2 must hit the solved cache with zero sim steps.
    engine_materialize_overlay(&mut engine, &mut overlay, 2).unwrap();
    engine.flush_deferred().unwrap();
    assert_eq!(overlay.total_liquid_sim_steps(), steps_after_10);
    let (back_vertices, back_faces) =
        fluid_mesh_stats(&engine, "Fluid.0.Liquid").expect("frame 2 Fluid.0.Liquid missing");
    assert!(back_vertices > 0 && back_faces > 0);

    // Turn 4: identical liquid re-registration replaces cleanly and keeps warm cache.
    engine
        .defer_edit_no_flush(|eng| {
            let ((), _) = with_engine_scene_overlay(eng, &mut overlay, |scene| {
                let tub_id = find_id(scene, "Tub");
                let obstacles = [BaObstacle {
                    scene,
                    id: tub_id,
                    sticky: 1,
                    center: [0.0; 3],
                    half_extents: [0.0; 3],
                    adhesion: 24.0,
                    friction: 1.0,
                }];
                ok(
                    unsafe {
                        ba_scene_liquid(
                            scene,
                            c"blood".as_ptr(),
                            u32::MAX,
                            &domain,
                            &look,
                            emitters.as_ptr(),
                            emitters.len(),
                            obstacles.as_ptr(),
                            obstacles.len(),
                        )
                    },
                    "turn 4 ba_scene_liquid",
                );
            });
            Ok(())
        })
        .unwrap();
    assert_eq!(overlay.fluid_source_count(), 1);
    assert_eq!(overlay.total_liquid_sim_steps(), steps_after_10);
    engine_materialize_overlay(&mut engine, &mut overlay, 10).unwrap();
    engine.flush_deferred().unwrap();
    assert_eq!(overlay.total_liquid_sim_steps(), steps_after_10);
    let (warm_vertices, warm_faces) =
        fluid_mesh_stats(&engine, "Fluid.0.Liquid").expect("reused Fluid.0.Liquid missing");
    assert!(warm_vertices > 0 && warm_faces > 0);

    // Turn 5: a failing/aborted fluid turn rolls back overlay + engine byte-identically.
    engine.flush_deferred().unwrap();
    let before = engine.exact_save().to_vec();
    let engine_checkpoint = engine.checkpoint();
    let overlay_checkpoint = overlay.checkpoint();
    let other_domain = BaLiquidDomain {
        min: [-0.5, -0.5, 0.0],
        max: [0.5, 0.5, 0.8],
        grid: [24, 24, 20],
        fps: 24.0,
        particles_per_cell: 8,
        jitter: 0.65,
        ..Default::default()
    };
    let other_emitters = [BaEmitter {
        kind: BA_EMITTER_JET,
        continuous: 1,
        start_frame: 0,
        end_frame: 8,
        p0: [0.03, -0.02, 0.55],
        p1: [0.12, 0.0, -3.2],
        velocity: [0.12, 0.0, -3.2],
        r0: 0.045,
        spread: 0.04,
        turbulence: 0.05,
        jitter: -1.0,
        ..Default::default()
    }];
    engine
        .defer_edit_no_flush(|eng| {
            let ((), _) = with_engine_scene_overlay(eng, &mut overlay, |scene| {
                let tub_id = find_id(scene, "Tub");
                let obstacles = [BaObstacle {
                    scene,
                    id: tub_id,
                    sticky: 1,
                    center: [0.0; 3],
                    half_extents: [0.0; 3],
                    adhesion: 18.0,
                    friction: 0.85,
                }];
                ok(
                    unsafe {
                        ba_scene_liquid(
                            scene,
                            c"blood".as_ptr(),
                            u32::MAX,
                            &other_domain,
                            &look,
                            other_emitters.as_ptr(),
                            other_emitters.len(),
                            obstacles.as_ptr(),
                            obstacles.len(),
                        )
                    },
                    "turn 5 aborted liquid registration",
                );
            });
            Ok(())
        })
        .unwrap();
    overlay.restore(&overlay_checkpoint);
    engine.restore(&engine_checkpoint).unwrap();
    assert_eq!(overlay.fluid_source_count(), 1);
    assert_eq!(overlay.total_liquid_sim_steps(), steps_after_10);
    assert_eq!(engine.exact_save(), before.as_slice());

    // Turn 6: invalid collider handles fail closed without touching previous liquids.
    engine
        .defer_edit_no_flush(|eng| {
            let ((), _) = with_engine_scene_overlay(eng, &mut overlay, |scene| {
                let bad = [BaObstacle {
                    scene,
                    id: 99999,
                    sticky: 1,
                    center: [0.0; 3],
                    half_extents: [0.0; 3],
                    adhesion: -1.0,
                    friction: -1.0,
                }];
                let status = unsafe {
                    ba_scene_liquid(
                        scene,
                        c"blood".as_ptr(),
                        u32::MAX,
                        &domain,
                        &look,
                        emitters.as_ptr(),
                        emitters.len(),
                        bad.as_ptr(),
                        bad.len(),
                    )
                };
                assert!(
                    matches!(status, BaStatus::InvalidArgument | BaStatus::InvalidHandle),
                    "invalid collider handle must fail closed, got {status:?}: {}",
                    last_error_string()
                );
            });
            Ok(())
        })
        .unwrap();
    assert_eq!(overlay.fluid_source_count(), 1);
    assert_eq!(overlay.total_liquid_sim_steps(), steps_after_10);
}

fn collect_owner_curve_ipos(engine: &NativeEngine, owner: Handle) -> Vec<(String, Vec<u8>)> {
    let Some((action, slot)) = engine.bound_action(owner).expect("bound_action") else {
        return Vec::new();
    };
    let action_value = engine.value(action).expect("action value");
    let parsed = ba_data_abi::blend::rig::action(action_value).expect("parse action");
    let mut curves: Vec<_> = parsed.slot_fcurves(slot).collect();
    if curves.is_empty() {
        curves = parsed.all_fcurves().collect();
    }
    curves
        .into_iter()
        .map(|curve| {
            let ipos = curve.keyframes.iter().map(|kf| kf.interpolation).collect();
            (curve.rna_path.clone(), ipos)
        })
        .collect()
}

fn assert_paths_have_ipo(
    engine: &NativeEngine,
    owner: Handle,
    expected_paths: &[&str],
    expected_ipo: u8,
) {
    let curves = collect_owner_curve_ipos(engine, owner);
    for &expected_path in expected_paths {
        let matching: Vec<_> = curves
            .iter()
            .filter(|(path, _)| path == expected_path)
            .collect();
        assert!(
            !matching.is_empty(),
            "expected F-curve for path {expected_path:?}, found: {curves:?}"
        );
        for (_, ipos) in matching {
            assert!(
                !ipos.is_empty(),
                "expected non-empty keyframes for path {expected_path:?}"
            );
            for &ipo in ipos {
                assert_eq!(
                    ipo, expected_ipo,
                    "path {expected_path:?}: expected ipo {expected_ipo}, got {ipos:?}"
                );
            }
        }
    }
}

#[test]
fn direct_engine_anim_interpolation_light_and_camera_tracks() {
    let mut engine = NativeEngine::new().expect("new native engine");

    let cam_data = engine.create(Kind::Camera, "InterpCam").expect("cam data");
    let cam_obj = engine
        .create_object("InterpCam", Some(cam_data))
        .expect("cam obj");
    let scene_h = engine.active_scene().expect("active scene");
    engine
        .set_ptr(scene_h, "camera", Some(cam_obj))
        .expect("set active camera");

    let light_data = engine.create(Kind::Light, "InterpLight").expect("light data");
    let light_obj = engine
        .create_object("InterpLight", Some(light_data))
        .expect("light obj");

    let light_id = {
        let mut found = None;
        let ((), edited) = ba_ffi::with_engine_scene(&mut engine, |s| {
            // Keyframe camera object (location + rotation_euler via target) and camera data (lens + dof).
            ok(ba_camera_key_loc(s, 0, 0.0, -5.0, 2.0), "camera_key_loc f0");
            ok(
                ba_camera_key_loc(s, 10, 2.0, -4.0, 3.0),
                "camera_key_loc f10",
            );
            ok(
                ba_camera_key_target(s, 0, 0.0, 0.0, 0.5),
                "camera_key_target f0",
            );
            ok(
                ba_camera_key_target(s, 10, 0.5, 0.0, 1.0),
                "camera_key_target f10",
            );
            ok(ba_camera_key_lens(s, 0, 35.0), "camera_key_lens f0");
            ok(ba_camera_key_lens(s, 10, 85.0), "camera_key_lens f10");
            ok(ba_camera_key_dof(s, 0, 3.0, 2.8), "camera_key_dof f0");
            ok(ba_camera_key_dof(s, 10, 6.0, 5.6), "camera_key_dof f10");

            // Keyframe light data (energy, color, temperature) and light object location.
            let mut lid = BA_INVALID_ID;
            ok(
                unsafe { ba_light_find(s, c"InterpLight".as_ptr(), &mut lid) },
                "light_find InterpLight",
            );
            found = Some(lid);
            ok(ba_light_key_energy(s, lid, 0, 100.0), "light_key_energy f0");
            ok(
                ba_light_key_energy(s, lid, 10, 500.0),
                "light_key_energy f10",
            );
            ok(
                ba_light_key_color(s, lid, 0, 1.0, 0.9, 0.8),
                "light_key_color f0",
            );
            ok(
                ba_light_key_color(s, lid, 10, 0.6, 0.8, 1.0),
                "light_key_color f10",
            );
            ok(
                ba_light_key_temperature(s, lid, 0, 3200.0),
                "light_key_temperature f0",
            );
            ok(
                ba_light_key_temperature(s, lid, 10, 6500.0),
                "light_key_temperature f10",
            );
            let mut light_obj_id = BA_INVALID_ID;
            ok(
                unsafe { ba_light_as_object(s, lid, &mut light_obj_id) },
                "light_as_object",
            );
            ok(
                ba_scene_pose(s, light_obj_id, 3, 0, 1.0, -2.0, 4.0),
                "light obj key loc f0",
            );
            ok(
                ba_scene_pose(s, light_obj_id, 3, 10, 2.0, -1.0, 5.0),
                "light obj key loc f10",
            );

            // Switch camera tracks (channel 6) to Step (ipo == 0) and light tracks (channel 5) to Step (ipo == 0).
            ok(
                ba_anim_set_interpolation(s, 0, 6, BA_INTERP_STEP),
                "camera interp step",
            );
            ok(
                ba_anim_set_interpolation(s, lid, 5, BA_INTERP_STEP),
                "light interp step",
            );

            // Invalid channel 7 must still fail with BA_INVALID_ARGUMENT.
            let bad = ba_anim_set_interpolation(s, 0, 7, BA_INTERP_BEZIER);
            assert_eq!(bad, BaStatus::InvalidArgument);
            assert!(
                last_error_string().contains("0..=6"),
                "unexpected error for channel 7: {}",
                last_error_string()
            );

            // Invalid light id for channel 5 must fail with BA_INVALID_ARGUMENT.
            assert_eq!(
                ba_anim_set_interpolation(s, 9999, 5, BA_INTERP_STEP),
                BaStatus::InvalidArgument
            );
        });
        assert!(edited);
        found.unwrap()
    };

    assert_paths_have_ipo(&engine, cam_obj, &["location", "rotation_euler"], 0);
    assert_paths_have_ipo(
        &engine,
        cam_data,
        &["lens", "dof.focus_distance", "dof.aperture_fstop"],
        0,
    );
    assert_paths_have_ipo(
        &engine,
        light_data,
        &["energy", "color", "temperature"],
        0,
    );
    assert_paths_have_ipo(&engine, light_obj, &["location"], 0);

    // Switch both to Bezier (ipo == 2) and verify.
    let ((), edited) = ba_ffi::with_engine_scene(&mut engine, |s| {
        ok(
            ba_anim_set_interpolation(s, 0, 6, BA_INTERP_BEZIER),
            "camera interp bezier",
        );
        ok(
            ba_anim_set_interpolation(s, light_id, 5, BA_INTERP_BEZIER),
            "light interp bezier",
        );
    });
    assert!(edited);

    assert_paths_have_ipo(&engine, cam_obj, &["location", "rotation_euler"], 2);
    assert_paths_have_ipo(
        &engine,
        cam_data,
        &["lens", "dof.focus_distance", "dof.aperture_fstop"],
        2,
    );
    assert_paths_have_ipo(
        &engine,
        light_data,
        &["energy", "color", "temperature"],
        2,
    );
    assert_paths_have_ipo(&engine, light_obj, &["location"], 2);

    // Switch both to Linear (ipo == 1) and verify.
    let ((), edited) = ba_ffi::with_engine_scene(&mut engine, |s| {
        ok(
            ba_anim_set_interpolation(s, 0, 6, BA_INTERP_LINEAR),
            "camera interp linear",
        );
        ok(
            ba_anim_set_interpolation(s, light_id, 5, BA_INTERP_LINEAR),
            "light interp linear",
        );
    });
    assert!(edited);

    assert_paths_have_ipo(&engine, cam_obj, &["location", "rotation_euler"], 1);
    assert_paths_have_ipo(
        &engine,
        cam_data,
        &["lens", "dof.focus_distance", "dof.aperture_fstop"],
        1,
    );
    assert_paths_have_ipo(
        &engine,
        light_data,
        &["energy", "color", "temperature"],
        1,
    );
    assert_paths_have_ipo(&engine, light_obj, &["location"], 1);
}

#[test]
fn host_api_v3_layout_and_size() {
    let api = unsafe { &*ba_ffi::ba_host_api() };
    assert_eq!(BA_HOST_ABI_VERSION, 3);
    assert_eq!(api.abi_version, BA_HOST_ABI_VERSION);
    assert_eq!(api.struct_size as usize, std::mem::size_of::<BaHostApi>());
    assert_eq!(
        std::mem::size_of::<BaHostApi>(),
        8 + 346 * std::mem::size_of::<usize>()
    );
}

#[test]
fn dense_hair_curves_roundtrip_blend_and_bsg1_without_drop() {
    // 100k strands x 12 points = 1.2M curve keys with per-strand UVs,
    // per-strand float attribute, and per-point RGBA attribute.
    let strands = 100_000usize;
    let pts_per_strand = 12usize;
    let points = strands * pts_per_strand;
    let mut xyz = Vec::with_capacity(points * 3);
    let mut radii = Vec::with_capacity(points);
    let mut offsets = Vec::with_capacity(strands + 1);
    let mut uvs = Vec::with_capacity(strands * 2);
    let mut strand_id = Vec::with_capacity(strands);
    let mut tint = Vec::with_capacity(points * 4);
    for s in 0..strands {
        offsets.push((s * pts_per_strand) as u32);
        let x = (s % 500) as f32 * 0.002;
        let y = (s / 500) as f32 * 0.002;
        uvs.extend_from_slice(&[x.fract(), y.fract()]);
        strand_id.push(s as f32 / strands as f32);
        for p in 0..pts_per_strand {
            xyz.extend_from_slice(&[x, y, p as f32 * 0.01]);
            radii.push(0.001);
            tint.extend_from_slice(&[0.5, 0.25, 0.1, 1.0]);
        }
    }
    offsets.push(points as u32);

    let mut engine = NativeEngine::new().expect("engine");
    let dir = tempfile::tempdir().expect("tempdir");
    let bsg_path = dir.path().join("dense.bsg");
    let bin_path = dir.path().join("dense.bin");
    let bsg_c = CString::new(bsg_path.to_str().unwrap()).unwrap();
    let bin_c = CString::new(bin_path.to_str().unwrap()).unwrap();

    let ((), edited) = ba_ffi::with_engine_scene(&mut engine, |scene| unsafe {
        let mat = BaMaterial {
            rgb: [0.2, 0.1, 0.05],
            metallic: 0.0,
            roughness: 0.4,
            emission: [0.0; 3],
            strength: 0.0,
            transmission: 0.0,
            bump: 0.0,
            noise_scale: 1.0,
        };
        let mut mat_id = 0u32;
        ok(
            ba_scene_material(scene, c"HairMat".as_ptr(), &mat, &mut mat_id),
            "material",
        );
        let (mut attr_tint, mut attr_sid, mut em) = (0u32, 0u32, 0u32);
        ok(
            ba_shader_node_add(scene, mat_id, c"attribute".as_ptr(), &mut attr_tint),
            "attr tint",
        );
        ok(
            ba_shader_set_str(
                scene,
                mat_id,
                attr_tint,
                c"attribute".as_ptr(),
                c"tint".as_ptr(),
            ),
            "set tint",
        );
        ok(
            ba_shader_node_add(scene, mat_id, c"attribute".as_ptr(), &mut attr_sid),
            "attr sid",
        );
        ok(
            ba_shader_set_str(
                scene,
                mat_id,
                attr_sid,
                c"attribute".as_ptr(),
                c"strand_id".as_ptr(),
            ),
            "set sid",
        );
        ok(
            ba_shader_node_add(scene, mat_id, c"emission".as_ptr(), &mut em),
            "emission",
        );
        ok(
            ba_shader_link(scene, mat_id, attr_tint, c"Color".as_ptr(), em, c"Color".as_ptr()),
            "link tint",
        );
        ok(
            ba_shader_link(
                scene,
                mat_id,
                attr_sid,
                c"Fac".as_ptr(),
                em,
                c"Strength".as_ptr(),
            ),
            "link sid",
        );
        ok(
            ba_shader_output(scene, mat_id, c"Surface".as_ptr(), em, c"Emission".as_ptr()),
            "output",
        );

        let mut id = 0u32;
        ok(
            ba_scene_curves_uv(
                scene,
                c"DenseGroom".as_ptr(),
                mat_id,
                xyz.as_ptr(),
                radii.as_ptr(),
                points,
                offsets.as_ptr(),
                strands,
                uvs.as_ptr(),
                &mut id,
            ),
            "ba_scene_curves_uv",
        );
        ok(
            ba_curves_set_attribute(
                scene,
                id,
                c"strand_id".as_ptr(),
                1,
                1,
                strand_id.as_ptr(),
                strands,
            ),
            "strand_id",
        );
        ok(
            ba_curves_set_attribute(scene, id, c"tint".as_ptr(), 0, 4, tint.as_ptr(), points),
            "tint",
        );
        ok(
            ba_scene_export_bsg1(scene, bsg_c.as_ptr(), bin_c.as_ptr(), 32, 32, 1),
            "export bsg1",
        );

        // Negative checks: malformed payloads must return explicit errors.
        let mut bad_id = 0u32;
        let bad_xyz = [0.0f32, 0.0, f32::NAN, 0.0, 0.0, 1.0];
        let good_r = [0.01f32, 0.01];
        let bad_r = [-0.01f32, 0.01];
        let good_off = [0u32, 2];
        let bad_off = [0u32, 1];
        assert_ne!(
            ba_scene_curves(
                scene,
                c"BadNan".as_ptr(),
                mat_id,
                bad_xyz.as_ptr(),
                good_r.as_ptr(),
                2,
                good_off.as_ptr(),
                1,
                &mut bad_id,
            ),
            BaStatus::Ok
        );
        assert_ne!(
            ba_scene_curves(
                scene,
                c"BadRad".as_ptr(),
                mat_id,
                xyz.as_ptr(),
                bad_r.as_ptr(),
                2,
                good_off.as_ptr(),
                1,
                &mut bad_id,
            ),
            BaStatus::Ok
        );
        assert_ne!(
            ba_scene_curves(
                scene,
                c"BadOff".as_ptr(),
                mat_id,
                xyz.as_ptr(),
                good_r.as_ptr(),
                2,
                bad_off.as_ptr(),
                1,
                &mut bad_id,
            ),
            BaStatus::Ok
        );
        assert_ne!(
            ba_curves_set_attribute(scene, id, c"bad".as_ptr(), 0, 1, good_r.as_ptr(), 2),
            BaStatus::Ok
        );
    });
    assert!(edited);
    assert!(std::fs::metadata(&bin_path).unwrap().len() > 100_000_000);

    // Save and reload through .blend and verify zero dropped strands/attributes.
    let saved = engine.exact_save().to_vec();
    let reloaded = NativeEngine::from_bytes(&saved).expect("reload");
    let snap = reloaded.snapshot();
    let root = snap.root_record();
    assert_eq!(ba_core::scene::ids(&snap, root.geometry).count(), 1);
    let mut saw_hair01 = false;
    let mut saw_hair03 = false;
    for aid in ba_core::scene::ids(&snap, root.assets) {
        let Some(bytes) = snap.asset(aid) else { continue };
        if bytes.starts_with(b"BAHAIR01") {
            assert_eq!(u32::from_le_bytes(bytes[72..76].try_into().unwrap()) as usize, points);
            assert_eq!(u32::from_le_bytes(bytes[76..80].try_into().unwrap()) as usize, strands);
            saw_hair01 = true;
        } else if bytes.starts_with(b"BAHAIR03") {
            assert_eq!(u32::from_le_bytes(bytes[24..28].try_into().unwrap()) as usize, points);
            assert_eq!(u32::from_le_bytes(bytes[28..32].try_into().unwrap()) as usize, strands);
            assert_eq!(u32::from_le_bytes(bytes[32..36].try_into().unwrap()), 2);
            saw_hair03 = true;
        }
    }
    assert!(saw_hair01, "missing BAHAIR01 after .blend reload");
    assert!(saw_hair03, "missing BAHAIR03 after .blend reload");
}

fn make_scaling_grid(side: usize) -> (Vec<f32>, Vec<u32>) {
    let stride = side + 1;
    let mut xyz = Vec::with_capacity(stride * stride * 3);
    for y in 0..stride {
        for x in 0..stride {
            xyz.push(x as f32 * 0.01);
            xyz.push(y as f32 * 0.01);
            xyz.push(((x * 3 + y * 5) % 7) as f32 * 0.001);
        }
    }
    let mut indices = Vec::with_capacity(side * side * 6);
    for y in 0..side {
        for x in 0..side {
            let i0 = (y * stride + x) as u32;
            let i1 = i0 + 1;
            let i2 = i0 + stride as u32;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i1, i3, i0, i3, i2]);
        }
    }
    (xyz, indices)
}

fn write_test_png(path: &std::path::Path, width: u32, height: u32, seed: u64) -> Vec<u8> {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut rgba = vec![0u8; (width * height * 4) as usize];
    for chunk in rgba.as_chunks_mut::<4>().0 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let b = state.to_le_bytes();
        chunk[0] = b[0];
        chunk[1] = b[1];
        chunk[2] = b[2];
        chunk[3] = 255;
    }
    let mut encoded = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut encoded, width, height);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        enc.set_compression(png::Compression::Fast);
        let mut writer = enc.write_header().unwrap();
        writer.write_image_data(&rgba).unwrap();
    }
    std::fs::write(path, &encoded).unwrap();
    encoded
}

fn populate_character_batch(
    scene: u64,
    char_idx: usize,
    mats_per_char: usize,
    tex_path: &CString,
    xyz: &[f32],
    indices: &[u32],
) -> f64 {
    let vert_count = xyz.len() / 3;
    let tri_count = indices.len() / 3;
    let mut mesh_ids = [0u32; 2];
    for (m, slot) in mesh_ids.iter_mut().enumerate() {
        let name = CString::new(format!("RegChar{char_idx}_Mesh{m}")).unwrap();
        unsafe {
            ok(
                ba_scene_add_mesh(
                    scene,
                    name.as_ptr(),
                    xyz.as_ptr(),
                    vert_count,
                    indices.as_ptr(),
                    tri_count,
                    slot,
                ),
                "add_mesh",
            );
        }
    }
    let mut img_id = 0u32;
    unsafe {
        ok(
            ba_image_load(
                scene,
                tex_path.as_ptr(),
                c"sRGB".as_ptr(),
                c"auto".as_ptr(),
                &mut img_id,
            ),
            "image_load",
        );
    }

    let t0 = std::time::Instant::now();
    for m in 0..mats_per_char {
        let name = CString::new(format!("RegChar{char_idx}_Mat{m}")).unwrap();
        let pbr = BaPbr {
            base_color: [0.5, 0.4, 0.3],
            roughness: 0.4,
            ior: 1.45,
            ..Default::default()
        };
        let mut mat_id = 0u32;
        unsafe {
            ok(ba_scene_pbr(scene, name.as_ptr(), &pbr, &mut mat_id), "pbr");
        }
        ok(ba_scene_assign(scene, mesh_ids[m % 2], mat_id), "assign");
        ok(
            ba_material_set_float(scene, mat_id, BA_MAT_ROUGHNESS, 0.25 + m as f32 * 0.01),
            "set roughness",
        );
        ok(
            ba_material_set_color(scene, mat_id, BA_MAT_BASE_COLOR, 0.6, 0.5, 0.4, 1.0),
            "set base color",
        );
        let (mut tc, mut map, mut img, mut noise, mut ramp, mut bump) = (0, 0, 0, 0, 0, 0);
        unsafe {
            ok(ba_shader_node_add(scene, mat_id, c"tex_coord".as_ptr(), &mut tc), "tc");
            ok(ba_shader_node_add(scene, mat_id, c"mapping".as_ptr(), &mut map), "map");
            ok(ba_shader_node_add(scene, mat_id, c"image_texture".as_ptr(), &mut img), "img");
            ok(ba_shader_node_add(scene, mat_id, c"noise_texture".as_ptr(), &mut noise), "noise");
            ok(ba_shader_node_add(scene, mat_id, c"color_ramp".as_ptr(), &mut ramp), "ramp");
            ok(ba_shader_node_add(scene, mat_id, c"ShaderNodeBump".as_ptr(), &mut bump), "bump");
            ok(ba_shader_set_image_id(scene, mat_id, img, img_id), "set img");
            ok(ba_shader_set_float(scene, mat_id, noise, c"Scale".as_ptr(), 8.0 + m as f32), "scale");
            ok(ba_shader_set_float(scene, mat_id, bump, c"Strength".as_ptr(), 0.2), "strength");
            let scale = [2.0f32, 2.0, 1.0];
            ok(ba_shader_set_vec(scene, mat_id, map, c"Scale".as_ptr(), scale.as_ptr()), "vec");
            let pos = [0.0f32, 0.5, 1.0];
            let rgba = [0.0f32, 0.0, 0.0, 1.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0];
            ok(ba_shader_set_ramp(scene, mat_id, ramp, pos.as_ptr(), rgba.as_ptr(), 3), "ramp stops");
            ok(ba_shader_link(scene, mat_id, tc, c"UV".as_ptr(), map, c"Vector".as_ptr()), "l1");
            ok(ba_shader_link(scene, mat_id, map, c"Vector".as_ptr(), img, c"Vector".as_ptr()), "l2");
            ok(ba_shader_link(scene, mat_id, map, c"Vector".as_ptr(), noise, c"Vector".as_ptr()), "l3");
            ok(ba_shader_link(scene, mat_id, noise, c"Fac".as_ptr(), ramp, c"Fac".as_ptr()), "l4");
            ok(ba_shader_link(scene, mat_id, ramp, c"Color".as_ptr(), bump, c"Height".as_ptr()), "l5");
            ok(ba_shader_link(scene, mat_id, img, c"Color".as_ptr(), 1, c"Base Color".as_ptr()), "l6");
            ok(ba_shader_link(scene, mat_id, bump, c"Normal".as_ptr(), 1, c"Normal".as_ptr()), "l7");
        }
    }
    t0.elapsed().as_secs_f64() * 1000.0
}

#[test]
fn direct_engine_material_edits_cow_rollback_roundtrip_and_linear_scaling() {
    use sha2::{Digest, Sha256};

    let dir = tempfile::tempdir().unwrap();
    let png_path = dir.path().join("tex.png");
    let png_bytes = write_test_png(&png_path, 256, 256, 42);
    let tex_c = CString::new(png_path.to_str().unwrap()).unwrap();
    // 60x60 grid = 7,200 tris; 2 per character = 14,400 tris/char.
    let (xyz, indices) = make_scaling_grid(60);

    let mut engine = NativeEngine::new().unwrap();
    let mut overlay = EngineOverlay::default();

    // 1. Commit character 0 (creates a non-empty structural overlay).
    let base_cp = engine.checkpoint();
    let base_sha = Sha256::digest(engine.exact_save());
    let mut mat_ms_per_char = Vec::new();
    engine
        .defer_edit_no_flush(|eng| {
            with_engine_scene_overlay(eng, &mut overlay, |scene| {
                mat_ms_per_char.push(populate_character_batch(scene, 0, 8, &tex_c, &xyz, &indices));
            });
            Ok(())
        })
        .unwrap();

    // 2. Checkpoint over the non-empty overlay, perform structural adds/edits/deletes,
    //    query user counts (populating users_cache), then roll back and verify SHA-256
    //    byte-identical restoration and full COW isolation.
    let mid_cp = engine.checkpoint();
    let mid_bytes = engine.exact_save().to_vec();
    let mid_sha = Sha256::digest(&mid_bytes);
    assert_ne!(mid_sha, base_sha);
    let mid_mat0 = engine.find(Kind::Material, "RegChar0_Mat0").unwrap();
    let mid_mat_last = engine.find(Kind::Material, "RegChar0_Mat7").unwrap();
    let mid_mat_last_users = engine.get_json(mid_mat_last, "users").unwrap();

    let mut doomed_handle = None;
    engine
        .defer_edit_no_flush(|eng| {
            with_engine_scene_overlay(eng, &mut overlay, |scene| {
                populate_character_batch(scene, 99, 4, &tex_c, &xyz, &indices);
            });
            doomed_handle = Some(eng.find(Kind::Material, "RegChar99_Mat0").unwrap());
            // Also delete a previously added material (unlinked) and mutate an existing one.
            eng.remove(mid_mat0).unwrap();
            let _ = eng.get_json(mid_mat_last, "users").unwrap();
            Ok(())
        })
        .unwrap();
    assert!(engine.find(Kind::Material, "RegChar0_Mat0").is_err());
    assert!(engine.find(Kind::Material, "RegChar99_Mat0").is_ok());

    engine.restore(&mid_cp).unwrap();
    assert_eq!(Sha256::digest(engine.exact_save()), mid_sha);
    assert_eq!(engine.exact_save(), mid_bytes.as_slice());
    assert!(engine.find(Kind::Material, "RegChar0_Mat0").is_ok());
    assert!(engine.find(Kind::Material, "RegChar99_Mat0").is_err());
    assert!(engine.value(doomed_handle.unwrap()).is_err());
    assert_eq!(engine.get_json(mid_mat_last, "users").unwrap(), mid_mat_last_users);

    // 3. Add 3 more characters (total N=4) and verify per-character material edit cost
    //    does not blow up quadratically as the scene grows 4x.
    engine
        .defer_edit_no_flush(|eng| {
            with_engine_scene_overlay(eng, &mut overlay, |scene| {
                for c in 1..4 {
                    mat_ms_per_char.push(populate_character_batch(
                        scene, c, 8, &tex_c, &xyz, &indices,
                    ));
                }
            });
            Ok(())
        })
        .unwrap();
    engine.flush_deferred_eval().unwrap();
    engine.flush_deferred().unwrap();

    // Under O(N) total (O(1) per character), char 3 takes ~1x char 0; under the old
    // O(N^2) bug, char 3 took ~4-10x+ char 0. Allow generous headroom for shared CI load.
    let c0 = mat_ms_per_char[0].max(1.0);
    let c3 = mat_ms_per_char[3];
    assert!(
        c3 < c0 * 3.5 + 150.0,
        "material edit cost grew super-linearly across characters: {mat_ms_per_char:?}"
    );

    // 4. Verify serialized .blend block offsets match a fresh parse and reload cleanly.
    let saved = engine.exact_save().to_vec();
    let parsed = ba_data_abi::blend::Blend::parse(&saved).expect("serialized blend must parse");
    assert_eq!(engine.document().blocks(), parsed.blocks());
    for mat in engine.items(Kind::Material) {
        assert_eq!(engine.document().block(mat.old()), parsed.block(mat.old()));
    }

    let out_path = dir.path().join("roundtrip.blend");
    std::fs::write(&out_path, &saved).unwrap();
    let reloaded = NativeEngine::open(&out_path).expect("reload saved blend");
    assert_eq!(reloaded.items(Kind::Object).len(), engine.items(Kind::Object).len());
    assert_eq!(reloaded.items(Kind::Mesh).len(), engine.items(Kind::Mesh).len());
    assert_eq!(reloaded.items(Kind::Material).len(), engine.items(Kind::Material).len());
    assert_eq!(reloaded.items(Kind::Image).len(), engine.items(Kind::Image).len());

    let rel_mat = reloaded.find(Kind::Material, "RegChar3_Mat7").unwrap();
    let rel_tree = reloaded.node_tree(rel_mat).unwrap().expect("node tree");
    assert!(reloaded.nodes(rel_tree).unwrap().len() >= 8);
    assert!(reloaded.links(rel_tree).unwrap().len() >= 8);
    assert_eq!(
        reloaded.get_json(rel_mat, "users").unwrap(),
        engine
            .get_json(engine.find(Kind::Material, "RegChar3_Mat7").unwrap(), "users")
            .unwrap()
    );
    let rel_img = reloaded.items(Kind::Image)[0];
    assert!(
        reloaded.image_packed_bytes(rel_img).unwrap().is_none(),
        "image_load must leave the file external until Image.pack()"
    );
    let canonical_png_path = std::fs::canonicalize(&png_path).unwrap();
    assert_eq!(
        reloaded.image_filepath(rel_img).unwrap(),
        canonical_png_path.to_str().unwrap()
    );
    let expected = ba_core::dom::media::decode_image_pixels(&png_bytes).unwrap();
    assert_eq!(reloaded.image_pixels(rel_img).unwrap(), expected);

    // 5. Rolling all the way back to the initial checkpoint is also SHA-256 identical.
    engine.restore(&base_cp).unwrap();
    assert_eq!(Sha256::digest(engine.exact_save()), base_sha);
}

fn snow_test_config(last_frame: u32) -> BaSnowConfig {
    BaSnowConfig {
        cell: 0.04,
        fps: 24.0,
        min: [-0.5, -0.5, -0.1],
        max: [0.5, 0.5, 0.6],
        gravity: [0.0, 0.0, -9.81],
        substeps: 2,
        courant: 0.45,
        rest_speed: 0.03,
        rest_frames: 5,
        measure_contact: 1,
        last_frame,
    }
}

fn register_test_snow(s: u64, ball: u32, ground: u32) {
    let cfg = snow_test_config(6);
    let mut packed = BaSnowMaterial::default();
    ok(
        unsafe { ba_snow_material(c"packed".as_ptr(), &mut packed) },
        "snow material packed",
    );
    let mat = [packed];
    let solids = [
        BaSnowSolid {
            kind: BA_SNOW_SOLID_PLANE,
            p0: [0.0, 0.0, 0.0],
            p1: [0.0, 0.0, 1.0],
            friction: 0.6,
            adhesion: 300.0,
            ..Default::default()
        },
        BaSnowSolid {
            id: ball,
            kind: BA_SNOW_SOLID_MESH,
            friction: 0.3,
            adhesion: 0.0,
            ..Default::default()
        },
    ];
    let cover = BaSnowCover {
        depth_m: 0.08,
        min: [-0.4, -0.4],
        max: [0.4, 0.4],
        first_receiver: 0,
        receiver_count: 1,
        ..Default::default()
    };
    let receivers = [ground];
    let look = BaSnowLook::default();
    let mut out = 0u32;
    ok(
        unsafe {
            ba_scene_snow(
                s,
                &cfg,
                mat.as_ptr(),
                1,
                solids.as_ptr(),
                solids.len(),
                &cover,
                1,
                receivers.as_ptr(),
                1,
                std::ptr::null(),
                0,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &look,
                std::ptr::null(),
                &mut out,
            )
        },
        "scene_snow",
    );
    assert_eq!(out, 0);
}

fn snow_test_engine() -> (NativeEngine, EngineOverlay) {
    let mut engine = NativeEngine::new().unwrap();
    create_mesh_object(&mut engine, "Ground", &plane_geometry());
    let ball = create_mesh_object(&mut engine, "Ball", &cube_geometry());
    engine.set_vec(ball, "scale", &[0.08, 0.08, 0.08]).unwrap();
    let light_data = engine.create(Kind::Light, "SnowLight").unwrap();
    let light_object = engine.create_object("SnowLight", Some(light_data)).unwrap();
    engine
        .set_vec(light_object, "location", &[2.0, -2.0, 4.0])
        .unwrap();
    engine
        .set_json(light_data, "energy", serde_json::json!(800.0))
        .unwrap();
    let camera_data = engine.create(Kind::Camera, "SnowCamera").unwrap();
    let camera_object = engine.create_object("SnowCamera", Some(camera_data)).unwrap();
    engine
        .set_vec(camera_object, "location", &[0.0, -2.0, 1.2])
        .unwrap();
    let scene = engine.active_scene().unwrap();
    engine.set_ptr(scene, "camera", Some(camera_object)).unwrap();
    engine.flush_deferred().unwrap();
    (engine, EngineOverlay::default())
}

fn key_test_ball(s: u64, ball: u32) {
    for frame in 0..=6u32 {
        let z = 0.5 - 0.4 * (frame as f32 / 6.0);
        ok(
            ba_scene_pose(s, ball, 3, frame, 0.0, 0.0, z),
            "key ball location",
        );
    }
}

fn decode_exported_snapshot(descriptor: &[u8], arena: &[u8]) -> ba_data_abi::scene_graph::Snapshot {
    assert!(descriptor.len() >= 128 && &descriptor[..4] == b"BSG1");
    let count = u32::from_le_bytes(descriptor[24..28].try_into().unwrap()) as usize;
    assert_eq!(descriptor.len(), 128 + count * 64);
    let mut offset = 0usize;
    let mut payloads = Vec::new();
    for index in 0..count {
        let row = &descriptor[128 + index * 64..128 + (index + 1) * 64];
        let length = u64::from_le_bytes(row[48..56].try_into().unwrap()) as usize;
        payloads.extend_from_slice(&arena[offset..offset + length]);
        let padding = if length == 0 {
            64
        } else {
            (64 - length % 64) % 64
        };
        offset += length + padding;
    }
    assert_eq!(offset, arena.len());
    ba_data_abi::scene_graph::Snapshot::read_payloads(
        descriptor,
        std::io::Cursor::new(&payloads),
        payloads.len() as u64,
    )
    .unwrap()
}

fn export_scene_snapshot(
    engine: &mut NativeEngine,
    overlay: &mut EngineOverlay,
    frame: u32,
) -> ba_data_abi::scene_graph::Snapshot {
    let temp = tempfile::tempdir().unwrap();
    let descriptor_path = temp.path().join("scene.bsg1");
    let arena_path = temp.path().join("scene.arena");
    let descriptor_c = CString::new(descriptor_path.to_str().unwrap()).unwrap();
    let arena_c = CString::new(arena_path.to_str().unwrap()).unwrap();
    let ((), _) = with_engine_scene_overlay(engine, overlay, |scene| {
        ok(ba_scene_frame(scene, frame), "scene frame");
        ok(
            unsafe {
                ba_scene_export_bsg1(scene, descriptor_c.as_ptr(), arena_c.as_ptr(), 64, 40, 1)
            },
            "scene_export_bsg1",
        );
    });
    let descriptor = std::fs::read(descriptor_path).unwrap();
    let arena = std::fs::read(arena_path).unwrap();
    decode_exported_snapshot(&descriptor, &arena)
}

fn snapshot_string(snapshot: &ba_data_abi::scene_graph::Snapshot, hash: ba_data_abi::scene_graph::H) -> Option<String> {
    let bytes = snapshot.bytes(hash)?;
    if bytes.len() < 8 {
        return None;
    }
    let len = u32::from_le_bytes(bytes[4..8].try_into().ok()?) as usize;
    std::str::from_utf8(bytes.get(8..8 + len)?).ok().map(str::to_owned)
}

fn snapshot_entity_named(
    snapshot: &ba_data_abi::scene_graph::Snapshot,
    name: &str,
) -> Option<ba_data_abi::scene_graph::Entity> {
    ba_core::scene::entities(snapshot)
        .find(|entity| snapshot_string(snapshot, entity.name).as_deref() == Some(name))
}

fn snow_center_top(
    snapshot: &ba_data_abi::scene_graph::Snapshot,
    entity: &ba_data_abi::scene_graph::Entity,
    radius: f32,
) -> f32 {
    let mesh = snapshot.mesh_view(entity.geometry).unwrap();
    let mut top = f32::NEG_INFINITY;
    for index in 0..mesh.positions.len() {
        let p = mesh.position(index).unwrap();
        if p[0].abs() <= radius && p[1].abs() <= radius {
            top = top.max(p[2]);
        }
    }
    assert!(top.is_finite(), "no snow surface near the ball path");
    top
}

#[test]
fn direct_engine_snow_snapshot_shows_keyed_print_and_motion() {
    let (mut engine, mut overlay) = snow_test_engine();
    engine
        .defer_edit_no_flush(|eng| {
            let ((), _) = with_engine_scene_overlay(eng, &mut overlay, |scene| {
                ok(ba_camera_set_shutter(scene, 0.5), "camera shutter");
                key_test_ball(scene, find_id(scene, "Ball"));
                register_test_snow(scene, find_id(scene, "Ball"), find_id(scene, "Ground"));
            });
            Ok(())
        })
        .unwrap();
    engine.flush_deferred().unwrap();
    assert_eq!(overlay.snow_source_count(), 1);
    let qa = engine_qa_summary_with_overlay(&engine, Some(&overlay));
    assert_eq!(qa["snow_sources"], 1);

    let frame0 = export_scene_snapshot(&mut engine, &mut overlay, 0);
    let frame6 = export_scene_snapshot(&mut engine, &mut overlay, 6);
    let entity = snapshot_entity_named(&frame6, "Snow.0.Surface")
        .expect("snow surface missing from frame 6 snapshot");
    let view = frame6.mesh_view(entity.geometry).unwrap();
    assert!(!view.positions.is_empty());
    assert!(view.normals.is_some(), "snow surface must carry normals");
    assert_eq!(view.tri_material.len(), view.indices.len());
    assert_ne!(view.record.deform, ba_data_abi::scene_graph::NULL, "snow must carry velocity motion");
    assert!(frame6.material(view.slots[0]).is_some(), "snow material missing");
    assert!(
        frame6.slabs().any(|slab| {
            let bytes = slab.bytes();
            bytes.starts_with(b"BAATTR02")
                && bytes
                    .windows(b".cycles.attr.snow_state".len())
                    .any(|window| window == b".cycles.attr.snow_state")
        }),
        "snow_state attribute asset missing"
    );
    let surface0 = snapshot_entity_named(&frame0, "Snow.0.Surface").unwrap();
    let top0 = snow_center_top(&frame0, &surface0, 0.06);
    let top6 = snow_center_top(&frame6, &entity, 0.06);
    assert!(
        (top6 - top0).abs() > 0.01,
        "keyed solid must leave a print in the snow surface: frame 0 top {top0}, frame 6 top {top6}"
    );
    let mut contact = [0.0f32; 6];
    let ((), _) = with_engine_scene_overlay(&mut engine, &mut overlay, |scene| {
        ok(
            unsafe { ba_scene_snow_contact(scene, 0, 1, contact.as_mut_ptr()) },
            "snow contact",
        );
    });
    assert!(
        contact.iter().any(|value| value.abs() > 1e-6),
        "keyed solid must load the snow: {contact:?}"
    );

    let steps = overlay.total_snow_sim_steps();
    assert!(steps > 0);
    engine
        .defer_edit_no_flush(|eng| {
            let ((), _) = with_engine_scene_overlay(eng, &mut overlay, |scene| {
                register_test_snow(scene, find_id(scene, "Ball"), find_id(scene, "Ground"));
            });
            Ok(())
        })
        .unwrap();
    assert_eq!(overlay.snow_source_count(), 1);
    assert_eq!(overlay.total_snow_sim_steps(), steps, "warm rerun reuses source");
    let mut stats = BaSnowStats::default();
    let ((), _) = with_engine_scene_overlay(&mut engine, &mut overlay, |scene| {
        ok(unsafe { ba_scene_snow_stats(scene, 0, &mut stats) }, "snow stats");
    });
    assert_eq!(stats.frame, 6);
    let _ = export_scene_snapshot(&mut engine, &mut overlay, 2);
}

#[test]
fn direct_engine_snow_checkpoint_restore_removes_sources() {
    let (mut engine, mut overlay) = snow_test_engine();
    let before = engine.exact_save().to_vec();
    let engine_checkpoint = engine.checkpoint();
    let overlay_checkpoint = overlay.checkpoint();
    engine
        .defer_edit_no_flush(|eng| {
            let ((), _) = with_engine_scene_overlay(eng, &mut overlay, |scene| {
                key_test_ball(scene, find_id(scene, "Ball"));
                register_test_snow(scene, find_id(scene, "Ball"), find_id(scene, "Ground"));
            });
            Ok(())
        })
        .unwrap();
    engine.flush_deferred().unwrap();
    assert_eq!(overlay.snow_source_count(), 1);
    let snapshot = export_scene_snapshot(&mut engine, &mut overlay, 2);
    assert!(snapshot_entity_named(&snapshot, "Snow.0.Surface").is_some());

    overlay.restore(&overlay_checkpoint);
    engine.restore(&engine_checkpoint).unwrap();
    assert_eq!(overlay.snow_source_count(), 0);
    assert_eq!(engine.exact_save(), before.as_slice());
    let qa = engine_qa_summary_with_overlay(&engine, Some(&overlay));
    assert_eq!(qa["snow_sources"], 0);
    let snapshot = export_scene_snapshot(&mut engine, &mut overlay, 0);
    assert!(snapshot_entity_named(&snapshot, "Snow.0.Surface").is_none());
}

#[test]
fn direct_engine_snow_liquid_auto_coupling_and_opt_out() {
    let mut engine = NativeEngine::new().unwrap();
    let mut overlay = EngineOverlay::default();

    // Register a resting snowpad and an overlapping arterial blood jet aimed down at it.
    engine
        .defer_edit_no_flush(|eng| {
            let ((), _) = with_engine_scene_overlay(eng, &mut overlay, |scene| {
                let mut ground_id = 0u32;
                ok(
                    unsafe {
                        ba_scene_primitive(
                            scene,
                            c"Ground".as_ptr(),
                            0, // box
                            2.0,
                            2.0,
                            0.05,
                            0,
                            &mut ground_id,
                        )
                    },
                    "ground plane",
                );

                // Snowpad at z = 0.0..0.16
                let snow_cfg = BaSnowConfig {
                    cell: 0.03,
                    fps: 24.0,
                    min: [-0.45, -0.45, -0.05],
                    max: [0.45, 0.45, 0.65],
                    gravity: [0.0, 0.0, -9.81],
                    substeps: 0,
                    courant: 0.5,
                    rest_speed: 0.03,
                    rest_frames: 5,
                    measure_contact: 0,
                    last_frame: 12,
                };
                let mat = BaSnowMaterial::from(ba_snow_gpu::SnowMaterial::packed());
                let floor = BaSnowSolid {
                    id: 0,
                    kind: BA_SNOW_SOLID_PLANE,
                    p0: [0.0, 0.0, 0.0],
                    p1: [0.0, 0.0, 1.0],
                    r: 0.0,
                    h: 0.0,
                    friction: 0.5,
                    adhesion: 40.0,
                    shell: 0.0,
                };
                let vol = BaSnowVolume {
                    kind: 0,
                    id: 0,
                    min: [-0.30, -0.30, 0.0],
                    max: [0.30, 0.30, 0.16],
                    center: [0.0; 3],
                    radius: 0.0,
                    velocity: [0.0; 3],
                    material: 0,
                    at_rest: 1,
                };
                let look = BaSnowLook::default();
                let mut snow_idx = 0u32;
                ok(
                    unsafe {
                        ba_scene_snow(
                            scene,
                            &snow_cfg,
                            &mat,
                            1,
                            &floor,
                            1,
                            std::ptr::null(),
                            0,
                            std::ptr::null(),
                            0,
                            &vol,
                            1,
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            &look,
                            std::ptr::null(),
                            &mut snow_idx,
                        )
                    },
                    "register snow",
                );

                // Overlapping ArterialBlood jet aimed down onto the snowpad.
                let domain = BaLiquidDomain {
                    min: [-0.4, -0.4, 0.0],
                    max: [0.4, 0.4, 0.6],
                    grid: [36, 36, 28],
                    fps: 24.0,
                    particles_per_cell: 8,
                    jitter: 0.5,
                    ..BaLiquidDomain::default()
                };
                let emitter = BaEmitter {
                    scene: 0,
                    kind: BA_EMITTER_JET,
                    id: 0,
                    continuous: 1,
                    start_frame: 0,
                    end_frame: 8,
                    particles_per_cell: 8,
                    p0: [0.0, 0.0, 0.35],
                    p1: [0.0, 0.0, -1.0],
                    velocity: [0.0, 0.0, -5.5],
                    r0: 0.05,
                    r1: 0.0,
                    spread: 0.05,
                    turbulence: 0.05,
                    jitter: 0.5,
                };
                let liq_look = BaLiquidLook::default();
                ok(
                    unsafe {
                        ba_scene_liquid(
                            scene,
                            c"blood".as_ptr(),
                            u32::MAX,
                            &domain,
                            &liq_look,
                            &emitter,
                            1,
                            std::ptr::null(),
                            0,
                        )
                    },
                    "register blood liquid",
                );
            });
            Ok(())
        })
        .unwrap();
    engine.flush_deferred().unwrap();

    // Smart default: auto-coupled without any explicit coupling call!
    let snap6 = export_scene_snapshot(&mut engine, &mut overlay, 6);
    assert!(
        snapshot_entity_named(&snap6, "Snow.0.Surface").is_some(),
        "coupled snow surface missing"
    );
    assert!(
        snapshot_entity_named(&snap6, "Fluid.0.Liquid").is_some(),
        "coupled liquid mesh missing"
    );
    let has_stain_attr = snap6.slabs().any(|slab| {
        let bytes = slab.bytes();
        bytes.starts_with(b"BAATTR02")
            && bytes
                .windows(b".cycles.attr.snow_stain".len())
                .any(|w| w == b".cycles.attr.snow_stain")
    });
    assert!(
        has_stain_attr,
        "auto-coupled snow surface must emit .cycles.attr.snow_stain into BSG1 snapshot"
    );
    // Decode and inspect actual snow_stain RGBA values from BAATTR02 slab!
    let stain_slab = snap6.slabs().find(|slab| {
        let b = slab.bytes();
        b.starts_with(b"BAATTR02")
            && b.windows(b".cycles.attr.snow_stain".len())
                .any(|w| w == b".cycles.attr.snow_stain")
    }).expect("stain slab");
    let sb = stain_slab.bytes();
    let label_len = u32::from_le_bytes(sb[88..92].try_into().unwrap()) as usize;
    let payload = &sb[92 + label_len + 1..];
    let n_verts = payload.len() / 16;
    let mut max_a = 0.0f32;
    let mut max_r = 0.0f32;
    let mut nonzero = 0usize;
    for chunk in payload.as_chunks::<16>().0 {
        let r = f32::from_le_bytes(chunk[0..4].try_into().unwrap());
        let a = f32::from_le_bytes(chunk[12..16].try_into().unwrap());
        max_r = max_r.max(r);
        max_a = max_a.max(a);
        if a > 0.2 { nonzero += 1; }
    }
    println!("BSG1 snow_stain proof: verts={n_verts} nonzero(>0.2)={nonzero} max_r={max_r:.3} max_a={max_a:.3}");
    assert!(nonzero > 20 && max_a > 0.3 && max_r > 0.25, "BSG1 snow_stain must carry non-zero crimson stain values!");

    // Backward seek hits cache cleanly (zero extra sim steps).
    let steps_before = overlay.total_snow_sim_steps();
    let snap2 = export_scene_snapshot(&mut engine, &mut overlay, 2);
    assert!(snapshot_entity_named(&snap2, "Snow.0.Surface").is_some());
    assert_eq!(
        overlay.total_snow_sim_steps(),
        steps_before,
        "backward seek must hit coupled frame cache"
    );

    // Explicit opt-out disables coupling cleanly (zero snow_stain attribute) and rolls back cleanly!
    let cp_eng = engine.checkpoint();
    let cp_ov = overlay.checkpoint();
    engine
        .defer_edit_no_flush(|eng| {
            let ((), _) = with_engine_scene_overlay(eng, &mut overlay, |scene| {
                let disabled = BaSnowLiquidCoupling {
                    enabled: 0,
                    ..BaSnowLiquidCoupling::default()
                };
                ok(
                    unsafe { ba_scene_couple_snow_liquid(scene, &disabled) },
                    "disable coupling",
                );
            });
            Ok(())
        })
        .unwrap();
    engine.flush_deferred().unwrap();
    let snap_off = export_scene_snapshot(&mut engine, &mut overlay, 2);
    let has_stain_off = snap_off.slabs().any(|slab| {
        let bytes = slab.bytes();
        bytes.starts_with(b"BAATTR02")
            && bytes
                .windows(b".cycles.attr.snow_stain".len())
                .any(|w| w == b".cycles.attr.snow_stain")
    });
    assert!(
        !has_stain_off,
        "disabled coupling must emit zero snow_stain attribute"
    );

    // Rollback restores auto-coupled state.
    overlay.restore(&cp_ov);
    engine.restore(&cp_eng).unwrap();
    let snap_restored = export_scene_snapshot(&mut engine, &mut overlay, 2);
    let has_stain_restored = snap_restored.slabs().any(|slab| {
        let bytes = slab.bytes();
        bytes.starts_with(b"BAATTR02")
            && bytes
                .windows(b".cycles.attr.snow_stain".len())
                .any(|w| w == b".cycles.attr.snow_stain")
    });
    assert!(
        has_stain_restored,
        "checkpoint rollback must restore coupled snow state"
    );
}

fn assert_uv_atlas(geometry: &MeshGeometry, label: &str) {
    let corner_count = geometry.corner_verts.len();
    assert_eq!(
        geometry.uvs.len(),
        corner_count,
        "{label}: expected one UV per corner"
    );
    for (index, uv) in geometry.uvs.iter().enumerate() {
        assert!(
            uv[0].is_finite() && uv[1].is_finite(),
            "{label}: non-finite UV {index}: {uv:?}"
        );
        assert!(
            (0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1]),
            "{label}: UV {index} outside [0, 1]: {uv:?}"
        );
    }
    let mut boxes = Vec::new();
    let mut total_area = 0.0f32;
    for (face_index, window) in geometry.face_offsets.windows(2).enumerate() {
        let start = window[0] as usize;
        let end = window[1] as usize;
        assert!(
            end > start && end <= geometry.uvs.len(),
            "{label}: invalid face {face_index} corner range {start}..{end}"
        );
        let face = &geometry.uvs[start..end];
        let mut min = [f32::INFINITY; 2];
        let mut max = [f32::NEG_INFINITY; 2];
        let mut area = 0.0f32;
        for (corner, uv) in face.iter().enumerate() {
            let next = face[(corner + 1) % face.len()];
            min[0] = min[0].min(uv[0]);
            min[1] = min[1].min(uv[1]);
            max[0] = max[0].max(uv[0]);
            max[1] = max[1].max(uv[1]);
            area += uv[0] * next[1] - next[0] * uv[1];
        }
        let area = area.abs() * 0.5;
        assert!(
            area > 1e-5,
            "{label}: face {face_index} has zero UV area ({area})"
        );
        total_area += area;
        boxes.push((min, max));
    }
    assert!(
        total_area <= 1.0 + 1e-3,
        "{label}: UV area {total_area} exceeds the unit square"
    );
    for i in 0..boxes.len() {
        for j in i + 1..boxes.len() {
            let overlap_x =
                (boxes[i].1[0].min(boxes[j].1[0]) - boxes[i].0[0].max(boxes[j].0[0])).max(0.0);
            let overlap_y =
                (boxes[i].1[1].min(boxes[j].1[1]) - boxes[i].0[1].max(boxes[j].0[1])).max(0.0);
            assert!(
                overlap_x <= 1e-4 || overlap_y <= 1e-4,
                "{label}: UV faces {i} and {j} overlap by {overlap_x} x {overlap_y}"
            );
        }
    }
}

fn read_mesh_colors(scene: u64, object: u32, name: &str) -> Vec<f32> {
    let name = CString::new(name).unwrap();
    let mut probe = [0.0f32; 1];
    let mut required = 0usize;
    let status = unsafe {
        ba_mesh_attr_read_colors(
            scene,
            object,
            name.as_ptr(),
            probe.as_mut_ptr(),
            probe.len(),
            &mut required,
        )
    };
    assert_eq!(
        status,
        BaStatus::BufferTooSmall,
        "sizing query for {:?}: {}",
        name,
        ba_ffi::last_error_string()
    );
    assert!(
        required > 1,
        "sizing query must report the full float count for {:?}",
        name
    );
    let mut values = vec![0.0f32; required];
    let mut written = 0usize;
    ok(
        unsafe {
            ba_mesh_attr_read_colors(
                scene,
                object,
                name.as_ptr(),
                values.as_mut_ptr(),
                values.len(),
                &mut written,
            )
        },
        "mesh_attr_read_colors",
    );
    assert_eq!(written, required);
    values.truncate(written);
    values
}

fn read_glb_json(path: &std::path::Path) -> serde_json::Value {
    let bytes = std::fs::read(path).expect("read GLB");
    assert!(bytes.starts_with(b"glTF"), "GLB magic missing");
    assert!(bytes.len() >= 20, "GLB header truncated");
    let chunk_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let chunk_type = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
    assert_eq!(chunk_type, 0x4E4F534A, "first GLB chunk must be JSON");
    let end = 20usize
        .checked_add(chunk_len)
        .expect("GLB chunk length overflow");
    assert!(end <= bytes.len(), "GLB JSON chunk truncated");
    serde_json::from_slice(&bytes[20..end]).expect("parse GLB JSON")
}

#[test]
fn direct_engine_game_asset_pipeline_primitives() {
    let dir = tempfile::tempdir().unwrap();
    let png_path = dir.path().join("source.png");
    let png_bytes = write_test_png(&png_path, 4, 4, 7);
    let png_text = png_path.to_str().unwrap().to_owned();

    let mut engine = NativeEngine::new().unwrap();
    let cube_mesh = engine.create(Kind::Mesh, "CubeMesh").unwrap();
    engine.mesh_replace(cube_mesh, &cube_geometry()).unwrap();
    engine.create_object("Cube", Some(cube_mesh)).unwrap();
    let orphan_mesh = engine.create(Kind::Mesh, "OrphanMesh").unwrap();
    engine.mesh_replace(orphan_mesh, &cube_geometry()).unwrap();
    engine.create_object("Orphan", Some(orphan_mesh)).unwrap();
    let packed_now = engine.create(Kind::Image, "PackedByOp").unwrap();
    engine.set_image_filepath(packed_now, &png_text).unwrap();
    let auto_packed = engine.create(Kind::Image, "AutoPacked").unwrap();
    engine.set_image_filepath(auto_packed, &png_text).unwrap();
    engine.flush_deferred().unwrap();

    let color0: Vec<f32> = (0..24)
        .flat_map(|i| {
            [
                (i % 5) as f32 * 0.25,
                (i % 4) as f32 * 0.25,
                (i % 3) as f32 * 0.25,
                1.0,
            ]
        })
        .collect();
    let color1: Vec<f32> = (0..24)
        .flat_map(|i| {
            [
                1.0 - (i % 2) as f32 * 0.5,
                0.5,
                (i % 3) as f32 * 0.25,
                1.0,
            ]
        })
        .collect();
    let color2: Vec<f32> = (0..8)
        .flat_map(|i| [(i % 2) as f32, 0.0, 0.5, 1.0])
        .collect();

    let ((), _) = ba_ffi::with_engine_scene(&mut engine, |scene| unsafe {
        let cube = find_id(scene, "Cube");
        let layers = read_nul_names("mesh_uv_layers", |out, cap, len| {
            ba_mesh_uv_layers(scene, cube, out.cast(), cap, len)
        });
        assert!(!layers.iter().any(|name| name == "Lightmap"));
        let lightmap = c"Lightmap";
        let backup = c"Backup";
        ok(
            ba_mesh_uv_add(scene, cube, lightmap.as_ptr()),
            "mesh_uv_add Lightmap",
        );
        assert_ne!(
            ba_mesh_uv_add(scene, cube, lightmap.as_ptr()),
            BaStatus::Ok,
            "duplicate UV layer must be rejected"
        );
        ok(
            ba_mesh_uv_add(scene, cube, backup.as_ptr()),
            "mesh_uv_add Backup",
        );
        let layers = read_nul_names("mesh_uv_layers", |out, cap, len| {
            ba_mesh_uv_layers(scene, cube, out.cast(), cap, len)
        });
        assert!(layers.iter().any(|name| name == "Lightmap"), "{layers:?}");
        assert!(layers.iter().any(|name| name == "Backup"), "{layers:?}");
        ok(
            ba_mesh_uv_set_active(scene, cube, lightmap.as_ptr(), 0),
            "mesh_uv_set_active edit",
        );
        ok(
            ba_mesh_uv_set_active(scene, cube, lightmap.as_ptr(), 1),
            "mesh_uv_set_active render",
        );
        ok(
            ba_mesh_uv_smart_project(scene, cube, lightmap.as_ptr(), 66.0, 0.02),
            "mesh_uv_smart_project",
        );
    });
    let cube_mesh_handle = engine.find(Kind::Mesh, "CubeMesh").unwrap();
    let geometry = engine.mesh_geometry(cube_mesh_handle).unwrap();
    assert_uv_atlas(&geometry, "smart project");

    let ((), _) = ba_ffi::with_engine_scene(&mut engine, |scene| unsafe {
        let cube = find_id(scene, "Cube");
        ok(
            ba_mesh_uv_lightmap_pack(scene, cube, c"Lightmap".as_ptr(), 0.02),
            "mesh_uv_lightmap_pack",
        );
    });
    let geometry = engine.mesh_geometry(cube_mesh_handle).unwrap();
    assert_uv_atlas(&geometry, "lightmap pack");

    let ((), _) = ba_ffi::with_engine_scene(&mut engine, |scene| unsafe {
        let cube = find_id(scene, "Cube");
        for (name, domain, kind) in [
            ("attr_float", 0u32, 0u32),
            ("attr_int", 0, 1),
            ("attr_bool", 2, 2),
            ("attr_float2", 1, 3),
            ("attr_vec", 0, 4),
            ("attr_float_color", 0, 5),
            ("attr_byte_color", 1, 6),
        ] {
            let name = CString::new(name).unwrap();
            ok(
                ba_mesh_attr_add(scene, cube, name.as_ptr(), domain, kind),
                "mesh_attr_add",
            );
        }
        let names = read_nul_names("mesh_attr_names", |out, cap, len| {
            ba_mesh_attr_names(scene, cube, out.cast(), cap, len)
        });
        for expected in [
            "Lightmap",
            "attr_float",
            "attr_int",
            "attr_bool",
            "attr_float2",
            "attr_vec",
            "attr_float_color",
            "attr_byte_color",
        ] {
            assert!(
                names.iter().any(|name| name == expected),
                "mesh_attr_names missing {expected}: {names:?}"
            );
        }
        ok(
            ba_mesh_attr_set_colors(scene, cube, c"COLOR_0".as_ptr(), 1, color0.as_ptr(), 24),
            "mesh_attr_set_colors COLOR_0",
        );
        ok(
            ba_mesh_attr_set_colors(scene, cube, c"COLOR_1".as_ptr(), 1, color1.as_ptr(), 24),
            "mesh_attr_set_colors COLOR_1",
        );
        ok(
            ba_mesh_attr_set_colors(scene, cube, c"COLOR_2".as_ptr(), 0, color2.as_ptr(), 8),
            "mesh_attr_set_colors COLOR_2",
        );
        let names = read_nul_names("mesh_attr_names", |out, cap, len| {
            ba_mesh_attr_names(scene, cube, out.cast(), cap, len)
        });
        for expected in ["COLOR_0", "COLOR_1", "COLOR_2"] {
            assert!(
                names.iter().any(|name| name == expected),
                "mesh_attr_names missing {expected}: {names:?}"
            );
        }
        assert_eq!(read_mesh_colors(scene, cube, "COLOR_0"), color0);
        assert_eq!(read_mesh_colors(scene, cube, "COLOR_1"), color1);
        assert_eq!(read_mesh_colors(scene, cube, "COLOR_2"), color2);
        ok(
            ba_mesh_attr_remove(scene, cube, c"attr_int".as_ptr()),
            "mesh_attr_remove",
        );
        let names = read_nul_names("mesh_attr_names", |out, cap, len| {
            ba_mesh_attr_names(scene, cube, out.cast(), cap, len)
        });
        assert!(!names.iter().any(|name| name == "attr_int"));
        ok(
            ba_mesh_uv_remove(scene, cube, c"Backup".as_ptr()),
            "mesh_uv_remove Backup",
        );
        let layers = read_nul_names("mesh_uv_layers", |out, cap, len| {
            ba_mesh_uv_layers(scene, cube, out.cast(), cap, len)
        });
        assert!(!layers.iter().any(|name| name == "Backup"), "{layers:?}");
        assert!(layers.iter().any(|name| name == "Lightmap"), "{layers:?}");
    });

    let ((), _) = ba_ffi::with_engine_scene(&mut engine, |scene| unsafe {
        let cube = find_id(scene, "Cube");
        let material = BaMaterial {
            rgb: [0.5, 0.25, 0.125],
            metallic: 0.0,
            roughness: 0.5,
            emission: [0.0; 3],
            strength: 0.0,
            transmission: 0.0,
            bump: 0.0,
            noise_scale: 1.0,
        };
        let mut mat_a = 0u32;
        let mut mat_b = 0u32;
        ok(
            ba_scene_material(scene, c"SlotA".as_ptr(), &material, &mut mat_a),
            "material SlotA",
        );
        ok(
            ba_scene_material(scene, c"SlotB".as_ptr(), &material, &mut mat_b),
            "material SlotB",
        );
        ok(
            ba_object_clear_materials(scene, cube),
            "object_clear_materials initial",
        );
        ok(
            ba_object_set_material_slot(scene, cube, 0, mat_a),
            "object_set_material_slot 0",
        );
        ok(
            ba_object_set_material_slot(scene, cube, 1, mat_b),
            "object_set_material_slot append 1",
        );
        assert_eq!(object_material_slots(scene, cube), vec![mat_a, mat_b]);
        ok(
            ba_object_set_material_slot(scene, cube, 0, BA_INVALID_ID),
            "object_set_material_slot clear 0",
        );
        assert_eq!(
            object_material_slots(scene, cube),
            vec![BA_INVALID_ID, mat_b]
        );
        assert_ne!(
            ba_object_set_material_slot(scene, cube, 3, mat_a),
            BaStatus::Ok,
            "out-of-range material slot must be rejected"
        );
        ok(
            ba_object_clear_materials(scene, cube),
            "object_clear_materials",
        );
        assert!(object_material_slots(scene, cube).is_empty());
        ok(
            ba_object_set_material_slot(scene, cube, 0, mat_a),
            "object_set_material_slot restore 0",
        );
        ok(
            ba_object_set_material_slot(scene, cube, 1, mat_b),
            "object_set_material_slot restore 1",
        );

        let mut verts = 0u64;
        let mut faces = 0u64;
        let mut tris = 0u64;
        ok(
            ba_object_poly_count(scene, cube, &mut verts, &mut faces, &mut tris),
            "object_poly_count",
        );
        assert_eq!((verts, faces, tris), (8, 6, 12));

        let rgba = [
            255u8, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 0, 255,
        ];
        let mut image_id = 0u32;
        ok(
            ba_image_from_rgba8(
                scene,
                c"LightmapImage".as_ptr(),
                2,
                2,
                rgba.as_ptr(),
                c"sRGB".as_ptr(),
                c"straight".as_ptr(),
                &mut image_id,
            ),
            "image_from_rgba8",
        );
        let mut found = 0u32;
        ok(
            ba_scene_find_image(scene, c"LightmapImage".as_ptr(), &mut found),
            "scene_find_image",
        );
        assert_eq!(found, image_id);
        let mut missing = 0u32;
        assert_ne!(
            ba_scene_find_image(scene, c"NoSuchImage".as_ptr(), &mut missing),
            BaStatus::Ok,
            "missing image must fail"
        );
        let png_out = CString::new(dir.path().join("saved.png").to_str().unwrap()).unwrap();
        let exr_out = CString::new(dir.path().join("saved.exr").to_str().unwrap()).unwrap();
        let png_direct =
            CString::new(dir.path().join("saved_png.png").to_str().unwrap()).unwrap();
        ok(
            ba_image_save_ex(scene, image_id, png_out.as_ptr()),
            "image_save_ex PNG",
        );
        ok(
            ba_image_save_ex(scene, image_id, exr_out.as_ptr()),
            "image_save_ex EXR",
        );
        ok(
            ba_image_save_png(scene, image_id, png_direct.as_ptr()),
            "image_save_png on NativeEngine",
        );
        let mut pack_id = 0u32;
        ok(
            ba_scene_find_image(scene, c"PackedByOp".as_ptr(), &mut pack_id),
            "scene_find_image PackedByOp",
        );
        ok(ba_image_pack(scene, pack_id), "image_pack");
        let mut auto_id = 0u32;
        ok(
            ba_scene_find_image(scene, c"AutoPacked".as_ptr(), &mut auto_id),
            "scene_find_image AutoPacked",
        );
    });
    for name in ["saved.png", "saved_png.png"] {
        let bytes = std::fs::read(dir.path().join(name)).unwrap();
        assert!(
            bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]),
            "{name} must start with the PNG signature"
        );
    }
    let exr = std::fs::read(dir.path().join("saved.exr")).unwrap();
    assert!(
        exr.starts_with(&[0x76, 0x2f, 0x31, 0x01]),
        "saved.exr must start with the OpenEXR magic"
    );
    let packed_now_handle = engine.find(Kind::Image, "PackedByOp").unwrap();
    assert_eq!(
        engine.image_packed_bytes(packed_now_handle).unwrap().as_deref(),
        Some(png_bytes.as_slice())
    );
    let auto_packed_handle = engine.find(Kind::Image, "AutoPacked").unwrap();
    assert!(
        engine.image_packed_bytes(auto_packed_handle).unwrap().is_none(),
        "AutoPacked must stay unpacked until save autopack"
    );

    let glb_path = dir.path().join("selected.glb");
    let glb_c = CString::new(glb_path.to_str().unwrap()).unwrap();
    let export_opts = CString::new(
        r#"{"animations":false,"vertex_colors":"ACTIVE","all_vertex_colors":true,"selected_only":true,"apply_modifiers":true,"cameras":false,"lights":false,"y_up":true}"#,
    )
    .unwrap();
    let ((), _) = ba_ffi::with_engine_scene(&mut engine, |scene| unsafe {
        let cube = find_id(scene, "Cube");
        let selected = [cube];
        ok(
            ba_scene_set_selected(scene, selected.as_ptr(), selected.len(), cube),
            "scene_set_selected",
        );
        ok(
            ba_scene_export_asset_ex(scene, glb_c.as_ptr(), export_opts.as_ptr()),
            "scene_export_asset_ex GLB",
        );
    });
    let glb = read_glb_json(&glb_path);
    let glb_text = serde_json::to_string(&glb).unwrap();
    assert!(
        glb_text.contains("COLOR_0"),
        "GLB must carry COLOR_0: {glb_text}"
    );
    assert!(
        glb_text.contains("COLOR_1"),
        "GLB must carry COLOR_1: {glb_text}"
    );
    let node_names: Vec<&str> = glb["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|node| node["name"].as_str())
        .collect();
    assert!(node_names.contains(&"Cube"), "GLB nodes: {node_names:?}");
    assert!(
        !node_names.contains(&"Orphan"),
        "selected_only export leaked unselected object: {node_names:?}"
    );

    let saved_path = dir.path().join("pipeline_saved.blend");
    let saved_c = CString::new(saved_path.to_str().unwrap()).unwrap();
    let ((), _) = ba_ffi::with_engine_scene(&mut engine, |scene| unsafe {
        ok(
            ba_scene_save_blend_ex(scene, saved_c.as_ptr(), 1, 1, 0, 0),
            "scene_save_blend_ex",
        );
    });
    assert_eq!(
        engine
            .image_packed_bytes(engine.find(Kind::Image, "AutoPacked").unwrap())
            .unwrap()
            .as_deref(),
        Some(png_bytes.as_slice()),
        "save autopack must pack external images"
    );
    let mut reloaded = NativeEngine::open(&saved_path).expect("reload saved blend");
    assert!(reloaded.find(Kind::Object, "Cube").is_ok());
    assert!(reloaded.find(Kind::Material, "SlotA").is_ok());
    assert!(reloaded.find(Kind::Material, "SlotB").is_ok());
    let reloaded_auto = reloaded.find(Kind::Image, "AutoPacked").unwrap();
    assert_eq!(
        reloaded.image_packed_bytes(reloaded_auto).unwrap().as_deref(),
        Some(png_bytes.as_slice())
    );
    let ((), _) = ba_ffi::with_engine_scene(&mut reloaded, |scene| unsafe {
        let cube = find_id(scene, "Cube");
        let names = read_nul_names("reloaded mesh_attr_names", |out, cap, len| {
            ba_mesh_attr_names(scene, cube, out.cast(), cap, len)
        });
        assert!(names.iter().any(|name| name == "COLOR_0"), "{names:?}");
        assert!(names.iter().any(|name| name == "COLOR_1"), "{names:?}");
        assert!(names.iter().any(|name| name == "COLOR_2"), "{names:?}");
        let layers = read_nul_names("reloaded mesh_uv_layers", |out, cap, len| {
            ba_mesh_uv_layers(scene, cube, out.cast(), cap, len)
        });
        assert!(layers.iter().any(|name| name == "Lightmap"), "{layers:?}");
        assert_eq!(read_mesh_colors(scene, cube, "COLOR_0"), color0);
        assert_eq!(read_mesh_colors(scene, cube, "COLOR_1"), color1);
        assert_eq!(read_mesh_colors(scene, cube, "COLOR_2"), color2);
        let mut verts = 0u64;
        let mut faces = 0u64;
        let mut tris = 0u64;
        ok(
            ba_object_poly_count(scene, cube, &mut verts, &mut faces, &mut tris),
            "reloaded object_poly_count",
        );
        assert_eq!((verts, faces, tris), (8, 6, 12));
        let slots = object_material_slots(scene, cube);
        assert_eq!(slots.len(), 2, "slots: {slots:?}");
        assert!(slots.iter().all(|&slot| slot != BA_INVALID_ID));
    });

    let ((), _) = ba_ffi::with_engine_scene(&mut engine, |scene| unsafe {
        let orphan = find_id(scene, "Orphan");
        ok(ba_object_delete(scene, orphan), "delete Orphan");
        let mut removed = 0u32;
        ok(
            ba_scene_purge_orphans(scene, &mut removed),
            "scene_purge_orphans",
        );
        assert!(removed >= 1, "expected at least one orphan removed, got {removed}");
    });
    assert!(engine.find(Kind::Object, "Orphan").is_err());
    assert!(engine.find(Kind::Mesh, "OrphanMesh").is_err());

    let bake_path = dir.path().join("bake_out.exr");
    let bake_path_text = bake_path.to_str().unwrap();
    let bad_bake_options = [
        (
            "bad bake type",
            CString::new(format!(
                r#"{{"type":"BOGUS","path":"{bake_path_text}"}}"#
            ))
            .unwrap(),
        ),
        (
            "missing path and image_name",
            CString::new(r#"{"type":"DIFFUSE"}"#).unwrap(),
        ),
        (
            "invalid normal space",
            CString::new(format!(
                r#"{{"type":"NORMAL","normal_space":"TANGENTT","path":"{bake_path_text}"}}"#
            ))
            .unwrap(),
        ),
        (
            "invalid format",
            CString::new(format!(
                r#"{{"type":"DIFFUSE","format":"tiff","path":"{bake_path_text}"}}"#
            ))
            .unwrap(),
        ),
    ];
    let ((), _) = ba_ffi::with_engine_scene(&mut engine, |scene| unsafe {
        let cube = find_id(scene, "Cube");
        for (label, opts) in &bad_bake_options {
            let status =
                ba_scene_bake_ex(scene, cube, std::ptr::null(), 0, opts.as_ptr());
            assert_eq!(
                status,
                BaStatus::InvalidArgument,
                "{label}: {}",
                ba_ffi::last_error_string()
            );
        }
    });
}

#[test]
fn host_args_slots_295_to_297_roundtrip_and_restore() {
    let api = unsafe { &*ba_ffi::ba_host_api() };
    let mut count = 99u32;
    assert_eq!(unsafe { (api.host_arg_count)(&mut count) }, BaStatus::Ok);
    assert_eq!(count, 0);

    let args = vec![
        ("beat".to_owned(), "1".to_owned()),
        ("spp".to_owned(), "96".to_owned()),
        ("beat".to_owned(), "2".to_owned()),
        ("long".to_owned(), "x".repeat(300)),
    ];
    ba_ffi::with_host_args(args, || unsafe {
        let mut n = 0u32;
        assert_eq!((api.host_arg_count)(&mut n), BaStatus::Ok);
        assert_eq!(n, 4);

        // Last duplicate key wins.
        let mut buf = [0u8; 16];
        let mut out_len = 0usize;
        let mut found = 0u32;
        assert_eq!(
            (api.host_arg_get)(c"beat".as_ptr(), buf.as_mut_ptr(), buf.len(), &mut out_len, &mut found),
            BaStatus::Ok
        );
        assert_eq!(found, 1);
        assert_eq!(&buf[..out_len], b"2");

        // Missing key returns found=0, BA_OK.
        assert_eq!(
            (api.host_arg_get)(c"missing".as_ptr(), buf.as_mut_ptr(), buf.len(), &mut out_len, &mut found),
            BaStatus::Ok
        );
        assert_eq!(found, 0);
        assert_eq!(out_len, 0);

        // BufferTooSmall reports exact required length.
        assert_eq!(
            (api.host_arg_get)(c"long".as_ptr(), buf.as_mut_ptr(), buf.len(), &mut out_len, &mut found),
            BaStatus::BufferTooSmall
        );
        assert_eq!(found, 1);
        assert_eq!(out_len, 300);
        let mut big = vec![0u8; out_len];
        assert_eq!(
            (api.host_arg_get)(c"long".as_ptr(), big.as_mut_ptr(), big.len(), &mut out_len, &mut found),
            BaStatus::Ok
        );
        assert_eq!(big, vec![b'x'; 300]);

        // Indexed lookup.
        let mut kbuf = [0u8; 16];
        let mut vbuf = [0u8; 16];
        let mut klen = 0usize;
        let mut vlen = 0usize;
        assert_eq!(
            (api.host_arg_at)(1, kbuf.as_mut_ptr(), kbuf.len(), &mut klen, vbuf.as_mut_ptr(), vbuf.len(), &mut vlen),
            BaStatus::Ok
        );
        assert_eq!(&kbuf[..klen], b"spp");
        assert_eq!(&vbuf[..vlen], b"96");
        assert_eq!(
            (api.host_arg_at)(99, kbuf.as_mut_ptr(), kbuf.len(), &mut klen, vbuf.as_mut_ptr(), vbuf.len(), &mut vlen),
            BaStatus::InvalidArgument
        );
    });

    // Guard restores empty args on exit.
    assert_eq!(unsafe { (api.host_arg_count)(&mut count) }, BaStatus::Ok);
    assert_eq!(count, 0);
}

#[test]
fn heavy_scene_mesh_swap_and_60_camera_target_keys_complete_fast() {
    let mut engine = NativeEngine::new().expect("engine");
    let mut overlay = ba_ffi::EngineOverlay::default();

    // Populate a heavy background mesh (120k vertices / 40k triangles) simulating a solved hillside.
    let tri_count = 40_000usize;
    let mut verts = Vec::with_capacity(tri_count * 9);
    let mut indices = Vec::with_capacity(tri_count * 3);
    let mut faces = Vec::with_capacity(tri_count);
    for t in 0..tri_count {
        let x = (t % 200) as f32 * 0.1;
        let y = (t / 200) as f32 * 0.1;
        verts.extend_from_slice(&[x, y, 0.0, x + 0.08, y, 0.0, x, y + 0.08, 0.02]);
        let b = (t * 3) as i32;
        indices.extend_from_slice(&[b, b + 1, b + 2]);
        faces.push(3i32);
    }
    engine
        .mesh_upload("HeavyHillside", &verts, &indices, &faces, true)
        .expect("upload heavy mesh");
    engine
        .mesh_upload(
            "Prop",
            &[0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0],
            &[0, 1, 2],
            &[3],
            false,
        )
        .expect("upload prop");
    engine.flush_deferred().expect("initial flush");

    // Create a small prop to swap and key the camera across 60 frames inside defer_edit_no_flush.
    let t0 = std::time::Instant::now();
    let _cp = engine.checkpoint();
    let _ocp = overlay.checkpoint();
    engine
        .defer_edit_no_flush(|eng| {
            let ((), edited) = ba_ffi::with_engine_scene_overlay(eng, &mut overlay, |s| unsafe {
                let prop = find_id(s, "Prop");
                let new_xyz: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.5];
                let new_tris: [u32; 3] = [0, 1, 2];
                ok(
                    ba_scene_update_mesh(
                        s,
                        prop,
                        new_xyz.as_ptr(),
                        new_xyz.len(),
                        std::ptr::null(),
                        0,
                        new_tris.as_ptr(),
                        new_tris.len(),
                    ),
                    "swap prop mesh",
                );
                for f in 0..60u32 {
                    let angle = f as f32 * 0.05;
                    ok(
                        ba_camera_key_loc(s, f, angle.cos() * 6.0, angle.sin() * 6.0, 2.5),
                        "camera_key_loc",
                    );
                    ok(
                        ba_camera_key_target(s, f, 0.0, 0.0, 0.5),
                        "camera_key_target",
                    );
                }
            });
            assert!(edited);
            Ok(())
        })
        .expect("deferred edit");
    let edit_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("heavy scene (120k verts) mesh swap + 60 camera loc/target keys: {edit_ms:.2} ms");
    assert!(
        edit_ms < 5_000.0,
        "expected mesh swap + 60 camera_key_target calls in ms, took {edit_ms:.2} ms"
    );
}

/// A sheet of `n` by `n` quads in the XZ plane, 1 m by 1 m, standing on z = 1.
fn sheet_geometry(n: usize) -> MeshGeometry {
    let mut positions = vec![];
    let mut uvs = vec![];
    let mut corner_verts = vec![];
    let step = |i: usize| i as f32 / n as f32;
    for j in 0..=n {
        for i in 0..=n {
            positions.push([step(i) - 0.5, 0.2, 1.0 + step(j)]);
        }
    }
    for j in 0..n {
        for i in 0..n {
            for [a, b] in [[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]] {
                corner_verts.push((b * (n + 1) + a) as i32);
                uvs.push([step(a), step(b)]);
            }
        }
    }
    let faces = n * n;
    MeshGeometry {
        positions,
        edges: vec![],
        face_offsets: (0..=faces as i32).map(|f| f * 4).collect(),
        corner_verts,
        uvs,
        material_indices: vec![0; faces],
        sharp_face: vec![true; faces],
        sharp_edge: vec![],
    }
}

/// A body with a spine that bows over ten frames, and a sheet on the same rig
/// that is pinned along its upper edge and gets thickness and subdivision.
fn garment_test_engine() -> (NativeEngine, EngineOverlay) {
    let mut engine = NativeEngine::new().unwrap();
    let data = engine.create(Kind::Armature, "RigData").unwrap();
    let lower = engine
        .create_bone(data, "Lower", [0.0; 3], [0.0, 0.0, 1.0], None)
        .unwrap();
    engine
        .create_bone(data, "Upper", [0.0, 0.0, 1.0], [0.0, 0.0, 2.0], Some(lower))
        .unwrap();
    let rig = engine.create_object("Rig", Some(data)).unwrap();
    engine.sync_armature_poses(data).unwrap();
    let pose = engine.ptr(rig, "pose").unwrap().unwrap();
    for bone in engine.collection_items(pose, "bones").unwrap() {
        if engine.get_json(bone, "name").unwrap().as_str() == Some("Upper") {
            engine.set_str(bone, "rotation_mode", "XYZ").unwrap();
            for (frame, bow) in [(0.0, 0.0), (10.0, 0.8)] {
                engine.set_vec(bone, "rotation_euler", &[bow, 0.0, 0.0]).unwrap();
                engine
                    .keyframe_insert(bone, "rotation_euler", -1, Some(frame))
                    .unwrap();
            }
        }
    }
    let mut torso = cube_geometry();
    for p in &mut torso.positions {
        *p = [p[0] * 0.1, p[1] * 0.05, 1.5 + p[2] * 0.4];
    }
    let sheet = sheet_geometry(8);
    for (name, geometry) in [("Torso", &torso), ("Cape", &sheet)] {
        let object = create_mesh_object(&mut engine, name, geometry);
        let count = geometry.positions.len();
        engine
            .vertex_group_assign(object, "Upper", &[], &vec![1.0; count], 0)
            .unwrap();
        let skin = engine.create_modifier(object, "ARMATURE", "Skin").unwrap();
        engine.set_ptr(skin, "object", Some(rig)).unwrap();
    }
    let cape = engine.find(Kind::Object, "Cape").unwrap();
    let top: Vec<f32> = (0..81).map(|i| if i >= 72 { 1.0 } else { 0.0 }).collect();
    engine.vertex_group_assign(cape, "Pin", &[], &top, 0).unwrap();
    engine.flush_deferred().unwrap();
    (engine, EngineOverlay::default())
}

struct TestWardrobe {
    config: BaGarmentConfig,
    garments: Vec<BaGarment>,
    zones: Vec<BaGarmentZone>,
    bodies: Vec<BaGarmentBody>,
    names: &'static std::ffi::CStr,
    cache: Option<CString>,
}

impl TestWardrobe {
    fn cape(scene: u64, last_frame: u32) -> Self {
        Self {
            config: BaGarmentConfig {
                substeps: 10,
                last_frame,
                ..Default::default()
            },
            garments: vec![BaGarment {
                id: find_id(scene, "Cape"),
                ..Default::default()
            }],
            zones: vec![BaGarmentZone {
                garment: 0,
                kind: BA_GARMENT_ZONE_PIN,
                group: 0,
                first: 0,
                count: 0,
                value: [1.0; 2],
            }],
            bodies: vec![BaGarmentBody {
                id: find_id(scene, "Torso"),
                friction: 1.0,
                gap: 0.001,
            }],
            names: c"Pin",
            cache: None,
        }
    }

    fn declare(&self, scene: u64) -> (BaStatus, u32) {
        let mut fabric = [std::mem::MaybeUninit::<BaGarmentMaterial>::uninit()];
        let mut out = u32::MAX;
        let status = unsafe {
            ok(
                ba_garment_material(c"cotton_poplin".as_ptr(), fabric[0].as_mut_ptr()),
                "garment material",
            );
            ba_scene_garments(
                scene,
                &self.config,
                self.garments.as_ptr(),
                self.garments.len(),
                fabric.as_ptr().cast(),
                1,
                self.zones.as_ptr(),
                self.zones.len(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                self.bodies.as_ptr(),
                self.bodies.len(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                self.names.as_ptr(),
                self.cache.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
                &mut out,
            )
        };
        (status, out)
    }
}

fn on_scene<T>(
    engine: &mut NativeEngine,
    overlay: &mut EngineOverlay,
    f: impl FnOnce(u64) -> T,
) -> T {
    engine
        .defer_edit_no_flush(|eng| Ok(with_engine_scene_overlay(eng, overlay, f).0))
        .unwrap()
}

/// World positions of an evaluated mesh.
fn world_points(snapshot: &ba_data_abi::scene_graph::Snapshot, name: &str) -> Vec<glam::Vec3> {
    let entity = snapshot_entity_named(snapshot, name).unwrap();
    let t = entity.transform;
    let view = snapshot.mesh_view(entity.geometry).unwrap();
    (0..view.positions.len())
        .map(|i| {
            let [x, y, z] = view.position(i).unwrap();
            glam::Vec3::from_array(std::array::from_fn(|r| {
                t[r * 4] * x + t[r * 4 + 1] * y + t[r * 4 + 2] * z + t[r * 4 + 3]
            }))
        })
        .collect()
}

fn garment_stats(engine: &mut NativeEngine, overlay: &mut EngineOverlay) -> BaGarmentStats {
    let mut stats = BaGarmentStats::default();
    on_scene(engine, overlay, |scene| {
        ok(
            unsafe { ba_scene_garment_stats(scene, 0, &mut stats) },
            "garment stats",
        );
    });
    stats
}

#[test]
fn direct_engine_garment_follows_its_rig_and_leaves_the_document_alone() {
    let (mut engine, mut overlay) = garment_test_engine();
    let skinned: Vec<_> = [0, 6, 10]
        .map(|f| world_points(&export_scene_snapshot(&mut engine, &mut overlay, f), "Cape"))
        .into();
    engine.frame_set(0).unwrap();
    let before = engine.exact_save().to_vec();
    on_scene(&mut engine, &mut overlay, |scene| {
        assert_eq!(TestWardrobe::cape(scene, 10).declare(scene), (BaStatus::Ok, 0));
    });
    assert_eq!(engine.exact_save(), before, "sampling the bodies left edits behind");
    assert_eq!(overlay.garment_source_count(), 1);
    assert_eq!(overlay.total_garment_sim_steps(), 0, "nothing was rendered yet");
    let qa = engine_qa_summary_with_overlay(&engine, Some(&overlay));
    assert_eq!(qa["garment_sources"], 1);

    let start = export_scene_snapshot(&mut engine, &mut overlay, 0);
    for (a, b) in world_points(&start, "Cape").iter().zip(&skinned[0]) {
        assert!(a.distance(*b) < 1e-5, "frame 0 is the starting pose");
    }
    let six = world_points(&export_scene_snapshot(&mut engine, &mut overlay, 6), "Cape");
    assert_eq!(overlay.total_garment_sim_steps(), 6);
    for i in 72..81 {
        assert!(six[i].distance(skinned[1][i]) < 1e-4, "pin {i} left the rig");
    }
    assert!(skinned[1][76].distance(skinned[0][76]) > 0.2, "the rig did not move");
    assert!(six[4].distance(skinned[1][4]) > 0.05, "the free edge is still skinned");
    assert!(six.iter().all(|p| p.is_finite()));

    // Forward continues, backward is known, and other frames stay possible.
    let ten = world_points(&export_scene_snapshot(&mut engine, &mut overlay, 10), "Cape");
    assert_eq!(overlay.total_garment_sim_steps(), 10);
    let again = world_points(&export_scene_snapshot(&mut engine, &mut overlay, 6), "Cape");
    assert_eq!(again, six);
    assert_eq!(overlay.total_garment_sim_steps(), 10, "a backward seek was solved again");
    assert_ne!(ten, six);
    let stats = garment_stats(&mut engine, &mut overlay);
    assert_eq!((stats.frame, stats.vertices, stats.triangles), (6, 81, 128));
    assert_eq!((stats.solved, stats.loaded, stats.damaged), (10, 0, 0));
    assert!(stats.warp[0] <= stats.warp[1] && stats.warp[1] < 0.1, "{stats:?}");

    engine.frame_set(0).unwrap();
    assert_eq!(engine.exact_save(), before, "rendering changed the document");

    // A frame that cannot be solved is an error and leaves nothing behind either.
    on_scene(&mut engine, &mut overlay, |scene| {
        ok(ba_scene_frame(scene, 12), "scene frame");
        assert_eq!(ba_scene_lint(scene), BaStatus::Engine);
        assert!(ba_ffi::last_error_string().contains("last_frame"));
        ok(ba_scene_frame(scene, 0), "scene frame");
    });
    assert_eq!(engine.exact_save(), before, "a failed frame changed the document");

    // The same script again on the warm session continues the same solve.
    on_scene(&mut engine, &mut overlay, |scene| {
        assert_eq!(TestWardrobe::cape(scene, 10).declare(scene), (BaStatus::Ok, 0));
    });
    assert_eq!(overlay.garment_source_count(), 1);
    assert_eq!(overlay.total_garment_sim_steps(), 10);
    // Another wind of the script is another solve.
    on_scene(&mut engine, &mut overlay, |scene| {
        let mut other = TestWardrobe::cape(scene, 10);
        other.config.gravity = [0.0, 0.0, -1.6];
        assert_eq!(other.declare(scene), (BaStatus::Ok, 0));
    });
    assert_eq!(overlay.garment_source_count(), 1);
    assert_eq!(overlay.total_garment_sim_steps(), 0);
}

#[test]
fn direct_engine_garment_modifiers_after_the_cloth_see_the_solved_cloth() {
    let (mut engine, mut overlay) = garment_test_engine();
    let cape = engine.find(Kind::Object, "Cape").unwrap();
    let on = |engine: &mut NativeEngine, overlay: &mut EngineOverlay| {
        on_scene(engine, overlay, |scene| {
            assert_eq!(TestWardrobe::cape(scene, 4).declare(scene).0, BaStatus::Ok);
        });
        world_points(&export_scene_snapshot(engine, overlay, 4), "Cape")
    };
    let bare = on(&mut engine, &mut overlay);
    let solid = engine.create_modifier(cape, "SOLIDIFY", "Thickness").unwrap();
    engine
        .set_json(solid, "thickness", serde_json::json!(0.02))
        .unwrap();
    let thick = on(&mut engine, &mut overlay);
    assert_eq!(thick.len(), 2 * bare.len());
    assert_eq!(overlay.total_garment_sim_steps(), 4, "thickness is no input of the solve");
    for (i, p) in bare.iter().enumerate() {
        let near = thick.iter().map(|q| q.distance(*p)).fold(f32::MAX, f32::min);
        assert!(near < 0.021, "vertex {i} is {near} from the thick cloth");
    }
    engine.create_modifier(cape, "SUBSURF", "Smooth").unwrap();
    let fine = on(&mut engine, &mut overlay);
    assert!(fine.len() > 3 * thick.len());
    // A rig after them would move the vertices they made, which no pin can follow.
    let late = engine.create_modifier(cape, "LATTICE", "Late").unwrap();
    let _ = late;
    engine.frame_set(0).unwrap();
    on_scene(&mut engine, &mut overlay, |scene| {
        assert_eq!(
            TestWardrobe::cape(scene, 4).declare(scene).0,
            BaStatus::InvalidArgument
        );
        assert!(ba_ffi::last_error_string().contains("Cape"));
    });
}

#[test]
fn direct_engine_garment_declaration_that_fails_changes_nothing() {
    let (mut engine, mut overlay) = garment_test_engine();
    on_scene(&mut engine, &mut overlay, |scene| {
        assert_eq!(TestWardrobe::cape(scene, 3).declare(scene).0, BaStatus::Ok);
    });
    let good = world_points(&export_scene_snapshot(&mut engine, &mut overlay, 3), "Cape");
    let before = engine.exact_save().to_vec();
    type Spoil = fn(&mut TestWardrobe);
    let spoilers: [(Spoil, &str); 8] = [
        (|w| w.names = c"Nope", "Nope"),
        (|w| w.zones[0].group = 7, "vertex group"),
        (|w| w.zones[0].garment = 3, "garment 3"),
        (|w| w.garments[0].material = 9, "material 9"),
        (|w| w.garments[0].rest = 9, "rest"),
        (|w| w.bodies[0].id = w.garments[0].id, "body"),
        (|w| w.bodies[0].gap = -1.0, "Torso"),
        (|w| w.config.fps = 0.0, "settings"),
    ];
    for (spoil, word) in spoilers {
        on_scene(&mut engine, &mut overlay, |scene| {
            let mut wrong = TestWardrobe::cape(scene, 3);
            spoil(&mut wrong);
            assert_eq!(wrong.declare(scene), (BaStatus::InvalidArgument, u32::MAX));
            let said = ba_ffi::last_error_string();
            assert!(said.contains(word), "{said}");
        });
        assert_eq!(engine.exact_save(), before, "{word}");
        assert_eq!(overlay.garment_source_count(), 1, "{word}");
    }
    assert_eq!(
        world_points(&export_scene_snapshot(&mut engine, &mut overlay, 3), "Cape"),
        good
    );
    assert_eq!(overlay.total_garment_sim_steps(), 3);

    let checkpoint = overlay.checkpoint();
    on_scene(&mut engine, &mut overlay, |scene| {
        let mut other = TestWardrobe::cape(scene, 3);
        other.config.damping = 1.0;
        assert_eq!(other.declare(scene).0, BaStatus::Ok);
        assert_eq!(TestWardrobe::cape(scene, 3).declare(scene).0, BaStatus::InvalidArgument);
    });
    overlay.restore(&checkpoint);
    assert_eq!(overlay.total_garment_sim_steps(), 3);
}

#[test]
fn direct_engine_garment_frames_come_from_the_cache_folder() {
    let folder = tempfile::tempdir().unwrap();
    let solve = |last: u32| {
        let (mut engine, mut overlay) = garment_test_engine();
        on_scene(&mut engine, &mut overlay, |scene| {
            let mut w = TestWardrobe::cape(scene, 5);
            w.cache = Some(CString::new(folder.path().to_str().unwrap()).unwrap());
            assert_eq!(w.declare(scene).0, BaStatus::Ok);
        });
        let points = world_points(&export_scene_snapshot(&mut engine, &mut overlay, last), "Cape");
        (points, garment_stats(&mut engine, &mut overlay))
    };
    let (first, stats) = solve(5);
    assert_eq!((stats.solved, stats.loaded), (5, 0));
    let (second, stats) = solve(5);
    assert_eq!((stats.solved, stats.loaded), (0, 1));
    assert_eq!(first, second);
    let shot = std::fs::read_dir(folder.path()).unwrap().next().unwrap().unwrap().path();
    let file = shot.join("cloth_000005.bcloth");
    let bytes = std::fs::read(&file).unwrap();
    std::fs::write(&file, &bytes[..bytes.len() / 2]).unwrap();
    let (third, stats) = solve(5);
    assert_eq!((stats.solved, stats.damaged), (5, 1));
    assert_eq!(first, third);
    assert_eq!(std::fs::read(&file).unwrap(), bytes);
}

#[test]
fn direct_engine_garment_blurs_by_the_motion_of_the_cloth() {
    let (mut engine, mut overlay) = garment_test_engine();
    on_scene(&mut engine, &mut overlay, |scene| {
        ok(ba_camera_set_shutter(scene, 0.5), "camera shutter");
        assert_eq!(TestWardrobe::cape(scene, 6).declare(scene).0, BaStatus::Ok);
    });
    // The last frame blurs too.
    let poses = [5, 6].map(|f| export_scene_snapshot(&mut engine, &mut overlay, f));
    let points = poses.each_ref().map(|s| world_points(s, "Cape"));
    let entity = snapshot_entity_named(&poses[1], "Cape").unwrap();
    let motion = poses[1].mesh_view(entity.geometry).unwrap().record.deform;
    assert_ne!(motion, ba_data_abi::scene_graph::NULL, "the cloth has no deformation blur");
    let bytes = |h| poses[1].bytes(h).unwrap();
    let floats = |b: &[u8]| -> Vec<f32> {
        b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
    };
    // The motion record ends with the hashes of its times and of its samples.
    let record = bytes(motion);
    let values = bytes(record[record.len() - 32..].try_into().unwrap());
    let samples: Vec<Vec<f32>> = values
        .as_chunks::<32>()
        .0
        .iter()
        .map(|h| floats(bytes(*h)))
        .collect();
    assert_eq!(samples.len(), 3);
    for (i, p) in points[1].iter().enumerate() {
        let at = |s: usize| glam::Vec3::from_slice(&samples[s][3 * i..]);
        assert!(at(1).distance(*p) < 1e-5, "the middle of the exposure is the frame");
        let open = p.lerp(points[0][i], 0.25);
        assert!(at(0).distance(open) < 1e-5, "vertex {i}");
    }
    assert!(samples[0] != samples[2]);
}

#[test]
fn direct_engine_garments_share_meshes_and_become_bodies() {
    let (mut engine, mut overlay) = garment_test_engine();
    let cape = engine.find(Kind::Object, "Cape").unwrap();
    let data = engine.ptr(cape, "data").unwrap();
    let twin = engine.create_object("Twin", data).unwrap();
    engine.set_vec(twin, "location", &[3.0, 0.0, 0.0]).unwrap();
    engine.flush_deferred().unwrap();
    let rest = world_points(&export_scene_snapshot(&mut engine, &mut overlay, 4), "Twin");
    let before = engine.exact_save().to_vec();
    on_scene(&mut engine, &mut overlay, |scene| {
        assert_eq!(TestWardrobe::cape(scene, 4).declare(scene), (BaStatus::Ok, 0));
        // The solved cape is what the second garment meets.
        let mut second = TestWardrobe::cape(scene, 4);
        second.bodies[0].id = second.garments[0].id;
        second.garments[0].id = find_id(scene, "Twin");
        second.names = c"Pin";
        second.zones.clear();
        assert_eq!(second.declare(scene), (BaStatus::Ok, 1));
    });
    let snapshot = export_scene_snapshot(&mut engine, &mut overlay, 4);
    let twin = world_points(&snapshot, "Twin");
    // Free fall for four frames, while the other user of the mesh hangs.
    assert!(twin[40].z < rest[40].z - 0.1, "the twin did not fall");
    let cape = world_points(&snapshot, "Cape");
    assert!(cape[76].z > 1.5, "the cape fell with its twin");
    assert_eq!(engine.exact_save(), before);
}
#[test]
fn direct_engine_garment_pins_follow_shape_keys_of_a_mirrored_mesh() {
    let (mut engine, mut overlay) = garment_test_engine();
    let flag = create_mesh_object(&mut engine, "Flag", &sheet_geometry(8));
    engine.set_vec(flag, "scale", &[-1.0, 1.0, 1.0]).unwrap();
    engine.set_vec(flag, "location", &[2.0, 0.0, 0.0]).unwrap();
    engine.flush_deferred().unwrap();
    let raised: Vec<[f32; 3]> = (sheet_geometry(8).positions.iter())
        .map(|p| [p[0], p[1] + 0.5, p[2]])
        .collect();
    on_scene(&mut engine, &mut overlay, |scene| {
        let id = find_id(scene, "Flag");
        let mut key = 0;
        unsafe {
            ok(
                ba_mesh_add_shape_key(scene, id, c"Out".as_ptr(), raised.as_ptr().cast(), 81, &mut key),
                "shape key",
            );
        }
        for (frame, value) in [(0, 0.0), (5, 1.0)] {
            ok(ba_mesh_key_shape_key(scene, id, key, frame, value), "key shape key");
        }
        let top: Vec<f32> = (0..81).map(|i| (i >= 72) as u32 as f32).collect();
        ok(
            unsafe { ba_mesh_set_vertex_group(scene, id, c"Pin".as_ptr(), top.as_ptr(), 81) },
            "vertex group",
        );
    });
    let moved = world_points(&export_scene_snapshot(&mut engine, &mut overlay, 5), "Flag");
    on_scene(&mut engine, &mut overlay, |scene| {
        let mut w = TestWardrobe::cape(scene, 5);
        w.garments[0].id = find_id(scene, "Flag");
        assert_eq!(w.declare(scene).0, BaStatus::Ok);
    });
    let solved = world_points(&export_scene_snapshot(&mut engine, &mut overlay, 5), "Flag");
    for i in 72..81 {
        assert!(solved[i].distance(moved[i]) < 1e-4, "pin {i} left its shape key");
    }
    assert!((moved[4].y - 0.7).abs() < 1e-4, "the key did not move the mesh");
    assert!(solved[4].y < 0.65, "the hem still wears the shape key");
    let stats = garment_stats(&mut engine, &mut overlay);
    assert!(stats.warp[1] < 0.1 && stats.warp[0] > -0.2, "{stats:?}");
}

/// `ChildOf` leaves an object where it is and carries it along from then on.
#[test]
fn direct_engine_child_of_follows_its_target() {
    let build = |scene: u64| {
        let mut ids = [0; 2];
        for (id, name) in ids.iter_mut().zip([c"Hand", c"Cup"]) {
            ok(
                unsafe { ba_scene_primitive(scene, name.as_ptr(), 0, 1.0, 1.0, 1.0, 0, id) },
                "box",
            );
        }
        let [hand, cup] = ids;
        for (id, channel, frame, [x, y, z]) in [
            (cup, 0, 0, [3.0, 0.0, 1.0]),
            (hand, 3, 0, [1.0, 0.0, 0.0]),
            (hand, 3, 10, [1.0, 5.0, 0.0]),
            (hand, 4, 0, [0.0, 0.0, 0.0]),
            (hand, 4, 10, [0.0, 0.0, std::f32::consts::FRAC_PI_2]),
        ] {
            ok(ba_scene_pose(scene, id, channel, frame, x, y, z), "pose");
        }
        ok(ba_scene_frame(scene, 0), "frame");
        ok(ba_object_add_constraint(scene, cup, 2, hand, 1.0, 0, 2), "constraint");
        cup
    };
    // Two to the side of the hand at first, and still when the hand has turned.
    let places = [(0, [3.0, 0.0, 1.0]), (10, [1.0, 7.0, 1.0])];

    let mut standalone = 0;
    ok(unsafe { ba_scene_new(&mut standalone) }, "scene_new");
    let cup = build(standalone);
    for (frame, place) in places {
        ok(ba_scene_frame(standalone, frame), "frame");
        let half = [0.5; 3];
        let [min, max] = [-1.0, 1.0].map(|side| std::array::from_fn(|i| place[i] + side * half[i]));
        assert_bounds(object_bounds(standalone, cup, true), min, max);
    }
    unsafe { ba_scene_free(standalone) };

    let mut engine = NativeEngine::new().unwrap();
    on_scene(&mut engine, &mut EngineOverlay::default(), build);
    let mut opened = NativeEngine::from_bytes(engine.exact_save()).unwrap();
    for engine in [&mut engine, &mut opened] {
        for (frame, place) in places {
            let snapshot = export_scene_snapshot(engine, &mut EngineOverlay::default(), frame);
            let t = snapshot_entity_named(&snapshot, "Cup").unwrap().transform;
            assert_vec3([t[3], t[7], t[11]], place);
        }
    }
}

/// Joined objects keep their materials, face by face, whatever slots the target had.
#[test]
fn joined_objects_keep_their_materials() {
    let mut engine = NativeEngine::new().unwrap();
    let mut overlay = EngineOverlay::default();
    let cube = cube_geometry();
    let materials: Vec<_> = (["Brass", "Red", "Blue"].iter())
        .map(|name| engine.create(Kind::Material, name).unwrap())
        .collect();
    // Which materials each object has, and the slot of its faces: the last one.
    let parts = [
        ("Rim", vec![0]),
        ("Gem", vec![1]),
        ("Pin", vec![2, 0]),
        ("Cap", vec![1]),
    ];
    for (name, slots) in &parts {
        let object = create_mesh_object(&mut engine, name, &cube);
        for &slot in slots {
            engine.append_material(object, materials[slot]).unwrap();
        }
        let mut geometry = cube.clone();
        let faces = geometry.face_offsets.len() - 1;
        geometry.material_indices = vec![slots.len() as i32 - 1; faces];
        engine.mesh_replace(object, &geometry).unwrap();
    }
    engine.flush_deferred().unwrap();
    on_scene(&mut engine, &mut overlay, |scene| {
        let rim = find_id(scene, "Rim");
        let others = ["Gem", "Pin", "Cap"].map(|name| find_id(scene, name));
        ok(
            unsafe { ba_mesh_join(scene, rim, others.as_ptr(), others.len()) },
            "join",
        );
    });
    let rim = engine.find(Kind::Object, "Rim").unwrap();
    let slots = engine.material_slots(rim).unwrap();
    assert_eq!(
        slots,
        materials.iter().copied().map(Some).collect::<Vec<_>>()
    );
    let mesh = engine.ptr(rim, "data").unwrap().unwrap();
    let faces = engine.mesh_geometry(mesh).unwrap().material_indices;
    let per_part = cube.face_offsets.len() - 1;
    let expected: Vec<i32> = [0, 1, 0, 1]
        .into_iter()
        .flat_map(|slot| vec![slot; per_part])
        .collect();
    assert_eq!(faces, expected);
}

fn body(scene: u64, id: u32, shape: u32, half: [f32; 3], mass: f32) -> BaBody {
    BaBody {
        scene,
        id,
        shape,
        half,
        mass,
        velocity: [0.0; 3],
        angular_velocity: [0.0; 3],
        friction: 0.5,
        restitution: 0.1,
        linear_damping: 0.0,
        angular_damping: 0.0,
    }
}

fn bake_rigid(scene: u64, frames: u32, bodies: &[BaBody]) -> BaStatus {
    let config = BaRigid {
        frames,
        fps: 24.0,
        gravity: [0.0, 0.0, -9.81],
        substeps: 6,
        iterations: 4,
        budget_bytes: 1 << 30,
    };
    unsafe { ba_scene_rigid(scene, &config, bodies.as_ptr(), bodies.len()) }
}

/// A tilted box above a floor that is lifted from frame 24 on.
fn rigid_boxes(scene: u64) -> [BaBody; 2] {
    let mut ids = [0; 2];
    for (id, (name, size)) in ids
        .iter_mut()
        .zip([(c"Floor", [6.0, 6.0, 0.2]), (c"Crate", [1.0, 0.6, 0.4])])
    {
        let [x, y, z] = size;
        ok(
            unsafe { ba_scene_primitive(scene, name.as_ptr(), 0, x, y, z, 0, id) },
            "box",
        );
    }
    for (channel, id, frame, [x, y, z]) in [
        (0, ids[1], 0, [0.0, 0.0, 2.5]),
        (1, ids[1], 0, [0.4, 0.0, 0.0]),
        (3, ids[0], 24, [0.0; 3]),
        (3, ids[0], 47, [0.0, 0.0, 1.0]),
    ] {
        ok(ba_scene_pose(scene, id, channel, frame, x, y, z), "pose");
    }
    [
        body(scene, ids[0], 0, [3.0, 3.0, 0.1], 0.0),
        body(scene, ids[1], 0, [0.5, 0.3, 0.2], 1.0),
    ]
}

#[test]
fn direct_engine_rigid_bodies_move_as_in_a_standalone_scene() {
    let frames = [0, 6, 12, 23, 47];
    let mut standalone = 0u64;
    ok(unsafe { ba_scene_new(&mut standalone) }, "scene_new");
    let bodies = rigid_boxes(standalone);
    ok(bake_rigid(standalone, 48, &bodies), "standalone bake");
    let expected = frames.map(|frame| {
        ok(ba_scene_frame(standalone, frame), "scene frame");
        object_bounds(standalone, bodies[1].id, true)
    });
    unsafe { ba_scene_free(standalone) };

    let mut engine = NativeEngine::new().unwrap();
    let mut overlay = EngineOverlay::default();
    on_scene(&mut engine, &mut overlay, |scene| {
        ok(bake_rigid(scene, 48, &rigid_boxes(scene)), "bake");
    });
    let lowest = |engine: &mut NativeEngine, overlay: &mut EngineOverlay, frame| {
        world_points(&export_scene_snapshot(engine, overlay, frame), "Crate")
            .iter()
            .fold([f32::MAX, f32::MIN], |[lo, hi], p| [lo.min(p.z), hi.max(p.z)])
    };
    for (frame, want) in frames.into_iter().zip(expected) {
        let [lo, hi] = lowest(&mut engine, &mut overlay, frame);
        assert!((lo - want.min[2]).abs() < 1e-3, "frame {frame}: {lo} is not {want:?}");
        assert!((hi - want.max[2]).abs() < 1e-3, "frame {frame}: {hi} is not {want:?}");
    }
    let heights = frames.map(|frame| lowest(&mut engine, &mut overlay, frame)[0]);
    assert!(heights[0] > 2.0 && heights[3] < 0.2, "the crate did not fall: {heights:?}");
    assert!(heights[4] > 1.0, "the floor did not lift the crate: {heights:?}");

    // The result is part of the document, not of the session.
    let crate_object = engine.find(Kind::Object, "Crate").unwrap();
    assert!(engine.bound_action(crate_object).unwrap().is_some());
    let mut nothing = EngineOverlay::default();
    assert_eq!(lowest(&mut engine, &mut nothing, 23)[0], heights[3]);

    // A second bake replaces the first, however long that was.
    let bake = |engine: &mut NativeEngine, overlay: &mut EngineOverlay, frames| {
        on_scene(engine, overlay, |scene| {
            let [floor, falling] = ["Floor", "Crate"].map(|name| find_id(scene, name));
            let bodies = [
                body(scene, floor, 0, [3.0, 3.0, 0.1], 0.0),
                body(scene, falling, 0, [0.5, 0.3, 0.2], 1.0),
            ];
            (bake_rigid(scene, frames, &bodies), ba_ffi::last_error_string())
        })
    };
    let actions = engine.items(Kind::Action).len();
    engine.frame_set(30).unwrap();
    assert_eq!(bake(&mut engine, &mut overlay, 7).0, BaStatus::Ok);
    assert_eq!(engine.items(Kind::Action).len(), actions);
    assert!((lowest(&mut engine, &mut overlay, 6)[0] - heights[1]).abs() < 1e-3);
    assert_eq!(
        lowest(&mut engine, &mut overlay, 23),
        lowest(&mut engine, &mut overlay, 6)
    );
}

#[test]
fn direct_engine_rigid_body_with_a_pose_of_its_own_is_refused() {
    let mut engine = NativeEngine::new().unwrap();
    let mut overlay = EngineOverlay::default();
    on_scene(&mut engine, &mut overlay, |scene| {
        let [floor, falling] = rigid_boxes(scene);
        ok(ba_scene_pose(scene, falling.id, 3, 0, 0.0, 0.0, 2.5), "key");
        assert_eq!(bake_rigid(scene, 12, &[floor, falling]), BaStatus::InvalidArgument);
        assert!(ba_ffi::last_error_string().contains("'Crate' must have no parent"));
        assert_eq!(bake_rigid(scene, 12, &[floor, floor]), BaStatus::InvalidArgument);
        assert!(ba_ffi::last_error_string().contains("'Floor' is given twice"));
    });
}

#[test]
fn direct_engine_rigid_bodies_see_parents_and_hidden_objects() {
    let mut engine = NativeEngine::new().unwrap();
    let mut overlay = EngineOverlay::default();
    on_scene(&mut engine, &mut overlay, |scene| {
        let mut bodies = rigid_boxes(scene);
        let mut lift = 0;
        ok(
            unsafe {
                ba_scene_primitive(scene, c"Lift".as_ptr(), 0, 0.1, 0.1, 0.1, 0, &mut lift)
            },
            "box",
        );
        let mut table = 0;
        ok(
            unsafe {
                ba_scene_primitive(scene, c"Table".as_ptr(), 0, 4.0, 4.0, 0.2, 0, &mut table)
            },
            "box",
        );
        ok(ba_scene_pose(scene, lift, 3, 0, 0.0, 0.0, 1.0), "key");
        ok(ba_scene_pose(scene, lift, 3, 30, 0.0, 0.0, 1.3), "key");
        ok(ba_scene_parent(scene, table, lift), "parent");
        ok(ba_object_set_hidden(scene, table, 1), "hide");
        bodies[0] = body(scene, table, 0, [2.0, 2.0, 0.1], 0.0);
        ok(ba_scene_pose(scene, bodies[1].id, 1, 0, 0.4, 0.3, 0.2), "pose");
        ok(bake_rigid(scene, 48, &bodies), "bake");
    });
    let snapshot = export_scene_snapshot(&mut engine, &mut overlay, 47);
    let low = world_points(&snapshot, "Crate")
        .iter()
        .fold(f32::MAX, |low, p| low.min(p.z));
    assert!((low - 1.4).abs() < 0.01, "the crate is not on the lifted table: {low}");
}

fn cloth_config(frames: u32) -> BaCloth {
    BaCloth {
        frames,
        fps: 24.0,
        gravity: [0.0, 0.0, -9.81],
        wind: [0.0; 3],
        damping: 0.1,
        substeps: 10,
        iterations: 1,
        thickness: 0.01,
        self_distance: 0.0,
        pin_compliance: 0.0,
        speed_limit: 20.0,
        budget_mb: 512,
        relax_pins: 0,
        fabric: 0,
        kg_m2: 0.0,
        stretch: 0.0,
        shear: 0.0,
        bend: 0.0,
        drag: 0.0,
        lift: 0.0,
        friction: 0.0,
    }
}

const JELLY: BaSoftBody = BaSoftBody {
    resolution: 4,
    material: 4,
    density: 0.0,
    young: 0.0,
    poisson: 0.0,
    damping: 0.0,
    friction: 0.0,
};

/// A sheet in the air, turned and moved from the origin, with its first edge
/// as pins, and a block that rises below it.
fn cloth_and_block(scene: u64) -> ([u32; 2], Vec<f32>) {
    let n = 12u32;
    let points: Vec<[f32; 3]> = (0..=n)
        .flat_map(|y| (0..=n).map(move |x| [x, y].map(|v| v as f32 / n as f32 - 0.5)))
        .map(|[x, y]| [x, y, 0.0])
        .collect();
    let faces: Vec<[u32; 3]> = (0..n)
        .flat_map(|y| (0..n).map(move |x| y * (n + 1) + x))
        .flat_map(|i| [[i, i + 1, i + n + 2], [i, i + n + 2, i + n + 1]])
        .collect();
    let mut ids = [0; 2];
    unsafe {
        ok(
            ba_scene_add_mesh(
                scene,
                c"Sheet".as_ptr(),
                points.as_ptr().cast(),
                points.len(),
                faces.as_ptr().cast(),
                faces.len(),
                &mut ids[0],
            ),
            "sheet",
        );
        ok(
            ba_scene_primitive(scene, c"Block".as_ptr(), 0, 0.4, 0.4, 0.4, 0, &mut ids[1]),
            "block",
        );
    }
    for (channel, id, frame, [x, y, z]) in [
        (0, ids[0], 0, [0.3, 0.0, 1.0]),
        (1, ids[0], 0, [0.0, 0.0, 0.5]),
        (3, ids[1], 0, [0.3, 0.0, 0.2]),
        (3, ids[1], 12, [0.3, 0.0, 0.7]),
    ] {
        ok(ba_scene_pose(scene, id, channel, frame, x, y, z), "pose");
    }
    let pins = (0..points.len()).map(|i| (i <= n as usize) as u32 as f32);
    (ids, pins.collect())
}

fn standalone_points(scene: u64, id: u32, frame: u32) -> BaBounds {
    ok(ba_scene_frame(scene, frame), "scene frame");
    object_bounds(scene, id, true)
}

fn point_bounds(points: &[glam::Vec3]) -> BaBounds {
    BaBounds {
        min: points.iter().fold(glam::Vec3::MAX, |a, &b| a.min(b)).into(),
        max: points.iter().fold(glam::Vec3::MIN, |a, &b| a.max(b)).into(),
    }
}

#[test]
fn direct_engine_cloth_and_soft_body_move_as_in_a_standalone_scene() {
    let solve = |scene: u64, soft: bool| {
        let ([sheet, block], pins) = cloth_and_block(scene);
        let config = cloth_config(16);
        // A soft body needs a volume: the block falls onto the sheet's place.
        let status = unsafe {
            if soft {
                ba_scene_soft_body(
                    scene,
                    block,
                    &config,
                    &JELLY,
                    [0.0; 8].as_ptr(),
                    8,
                    &sheet,
                    1,
                )
            } else {
                ba_scene_cloth(scene, sheet, &config, pins.as_ptr(), pins.len(), &block, 1)
            }
        };
        ok(status, "solve");
        [sheet, block][soft as usize]
    };
    for (soft, name) in [(false, "Sheet"), (true, "Block")] {
        let mut standalone = 0u64;
        ok(unsafe { ba_scene_new(&mut standalone) }, "scene_new");
        let id = solve(standalone, soft);
        let mut engine = NativeEngine::new().unwrap();
        let mut overlay = EngineOverlay::default();
        on_scene(&mut engine, &mut overlay, |scene| {
            solve(scene, soft);
        });
        let start = world_points(&export_scene_snapshot(&mut engine, &mut overlay, 0), name);
        for frame in [0, 5, 12, 15, 40] {
            let want = standalone_points(standalone, id, frame);
            let points = world_points(&export_scene_snapshot(&mut engine, &mut overlay, frame), name);
            let got = point_bounds(&points);
            for (a, b) in got.min.iter().chain(&got.max).zip(want.min.iter().chain(&want.max)) {
                assert!((a - b).abs() < 2e-3, "{name} at {frame}: {got:?} is not {want:?}");
            }
            if frame == 15 {
                let moved = points.iter().zip(&start).map(|(a, b)| a.distance(*b));
                assert!(moved.fold(0.0, f32::max) > 0.1, "{name} did not move");
            }
        }
        unsafe { ba_scene_free(standalone) };
    }
}

#[test]
fn direct_engine_cloth_leaves_the_document_alone() {
    let (mut engine, mut overlay) = garment_test_engine();
    let cape = engine.find(Kind::Object, "Cape").unwrap();
    let skinned = world_points(&export_scene_snapshot(&mut engine, &mut overlay, 8), "Cape");
    engine.frame_set(0).unwrap();
    let before = engine.exact_save().to_vec();
    let drape = |engine: &mut NativeEngine, overlay: &mut EngineOverlay, group: &std::ffi::CStr| {
        on_scene(engine, overlay, |scene| {
            let ids = ["Cape", "Torso"].map(|name| find_id(scene, name));
            let config = cloth_config(10);
            let status = unsafe {
                ba_scene_cloth_vgroup(scene, ids[0], &config, group.as_ptr(), &ids[1], 1)
            };
            (status, ba_ffi::last_error_string())
        })
    };
    let (status, message) = drape(&mut engine, &mut overlay, c"Nothing");
    assert_eq!(status, BaStatus::InvalidArgument);
    assert!(message.contains("'Cape' has no vertex group 'Nothing'"), "{message}");
    assert_eq!(drape(&mut engine, &mut overlay, c"Pin").0, BaStatus::Ok);
    assert_eq!(engine.exact_save(), before, "solving left edits behind");

    // The pins follow the rig, the rest hangs and swings.
    let cloth = world_points(&export_scene_snapshot(&mut engine, &mut overlay, 8), "Cape");
    for i in 72..81 {
        assert!(cloth[i].distance(skinned[i]) < 1e-3, "pin {i} left the rig");
    }
    assert!(cloth[4].distance(skinned[4]) > 0.05, "the free edge is still skinned");
    engine.frame_set(0).unwrap();
    assert_eq!(engine.exact_save(), before, "rendering changed the document");

    // Modifiers after the rig see the solved cloth, and another solve replaces it.
    let solid = engine.create_modifier(cape, "SOLIDIFY", "Thickness").unwrap();
    engine
        .set_json(solid, "thickness", serde_json::json!(0.02))
        .unwrap();
    assert_eq!(drape(&mut engine, &mut overlay, c"Pin").0, BaStatus::Ok);
    let thick = world_points(&export_scene_snapshot(&mut engine, &mut overlay, 8), "Cape");
    assert_eq!(thick.len(), 2 * cloth.len());
    for (i, p) in cloth.iter().enumerate() {
        let near = thick.iter().map(|q| q.distance(*p)).fold(f32::MAX, f32::min);
        assert!(near < 0.022, "vertex {i} is {near} from the thick cloth");
    }

    // One mesh cannot be a cloth and a garment.
    on_scene(&mut engine, &mut overlay, |scene| {
        let status = TestWardrobe::cape(scene, 4).declare(scene).0;
        assert_eq!(status, BaStatus::InvalidArgument);
        assert!(ba_ffi::last_error_string().contains("already has cloth"));
    });
}

/// Settings read as the scene has them, leave it alone when written back, and reach the
/// saved scene and its export.
#[test]
fn render_settings_reach_the_scene_and_its_export() {
    let mut engine = NativeEngine::new().unwrap();
    let mut overlay = EngineOverlay::default();
    create_mesh_object(&mut engine, "Sheet", &sheet_geometry(2));
    engine.flush_deferred().unwrap();
    let untouched = engine.exact_save().to_vec();
    let mut found = BaRenderSettings {
        struct_size: size_of::<BaRenderSettings>() as u32,
        ..Default::default()
    };
    let ((), edited) = with_engine_scene_overlay(&mut engine, &mut overlay, |scene| unsafe {
        ok(ba_scene_get_render_settings(scene, &mut found), "read");
        ok(ba_scene_set_render_settings(scene, &found), "write back");
    });
    let standard = BaRenderSettings {
        max_bounces: 12,
        diffuse_bounces: 4,
        glossy_bounces: 4,
        transmission_bounces: 12,
        transparent_max_bounces: 8,
        clamp_direct: 0.0,
        clamp_indirect: 10.0,
        adaptive_threshold: 0.01,
        denoise_prefilter: BA_PREFILTER_ACCURATE,
        ..found
    };
    assert_eq!(found, standard);
    assert!(!edited);
    assert_eq!(engine.exact_save(), untouched);
    // The profile lines of an export and its prefilter code.
    let exported = |engine: &mut NativeEngine, overlay: &mut EngineOverlay| {
        let snapshot = export_scene_snapshot(engine, overlay, 1);
        let find = |tag: &[u8]| {
            let hit = |slab: &&[u8]| slab.windows(tag.len()).any(|part| part == tag);
            snapshot
                .slabs()
                .map(|slab| slab.bytes())
                .find(hit)
                .unwrap()
                .to_vec()
        };
        let text = String::from_utf8(find(b"\ncycles-v1 ")[4..].to_vec()).unwrap();
        let lines: Vec<_> = text.lines().map(str::to_owned).collect();
        (lines, u32::from(find(b"BACYC001")[49]))
    };
    let (before, prefilter) = exported(&mut engine, &mut overlay);
    assert_eq!(prefilter, BA_PREFILTER_ACCURATE);

    let wanted = BaRenderSettings {
        max_bounces: 64,
        diffuse_bounces: 5,
        glossy_bounces: 48,
        transmission_bounces: 33,
        transparent_max_bounces: 128,
        clamp_direct: 3.5,
        clamp_indirect: 0.0,
        adaptive_threshold: 0.25,
        denoise_prefilter: BA_PREFILTER_NONE,
        ..found
    };
    on_scene(&mut engine, &mut overlay, |scene| unsafe {
        ok(ba_scene_set_render_settings(scene, &wanted), "write");
        for bad in [
            BaRenderSettings {
                glossy_bounces: 1025,
                max_bounces: 7,
                ..wanted
            },
            BaRenderSettings {
                clamp_direct: f32::NAN,
                max_bounces: 7,
                ..wanted
            },
            BaRenderSettings {
                clamp_indirect: -1.0,
                max_bounces: 7,
                ..wanted
            },
            BaRenderSettings {
                adaptive_threshold: 1.5,
                max_bounces: 7,
                ..wanted
            },
            BaRenderSettings {
                denoise_prefilter: 0,
                max_bounces: 7,
                ..wanted
            },
            BaRenderSettings {
                struct_size: 36,
                max_bounces: 7,
                ..wanted
            },
        ] {
            assert_eq!(
                ba_scene_set_render_settings(scene, &bad),
                BaStatus::InvalidArgument,
                "{bad:?}"
            );
        }
        // Putting settings back after a failure keeps its reason.
        let reason = host::last_error_string();
        assert!(reason.contains("size"), "{reason}");
        ok_keeping(ba_scene_set_render_settings(scene, &wanted), &reason);
        let mut read = found;
        ok(ba_scene_get_render_settings(scene, &mut read), "read again");
        assert_eq!(read, wanted);
    });
    let (after, prefilter) = exported(&mut engine, &mut overlay);
    assert_eq!(prefilter, BA_PREFILTER_NONE);
    assert_eq!(before.len(), after.len());
    let changed: Vec<_> = (before.iter().zip(&after).filter(|(a, b)| a != b))
        .map(|(_, line)| line.as_str())
        .collect();
    assert_eq!(
        changed,
        [
            "cycles-v1 64 5 48 33 128 0 3.5 0 1 1 1 0 1 0 0 1 0 1 10",
            "cycles-v2 1 0.25 0 1"
        ]
    );
}

fn ok_keeping(status: BaStatus, reason: &str) {
    assert_eq!(status, BaStatus::Ok);
    assert_eq!(host::last_error_string(), reason);
}

/// Light that has to pass twelve clear sheets needs more than the eight a scene allows,
/// in this scene and in the file it is saved to.
#[test]
fn pictures_follow_the_bounce_limits() {
    if std::env::var_os("BA_CYCLES_WORKER").is_none() {
        eprintln!("skipped: BA_CYCLES_WORKER is not set");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let shot = |scene: u64, name: &str| {
        let path = dir.path().join(name);
        let png = CString::new(path.to_str().unwrap()).unwrap();
        let film = BaFilm {
            width: 32,
            height: 32,
            samples: 4,
            columns: 0,
            shutter: 0.0,
        };
        ok(
            unsafe {
                ba_scene_render_ex(
                    scene,
                    &film,
                    c"CPU".as_ptr(),
                    [1u32].as_ptr(),
                    1,
                    1,
                    png.as_ptr(),
                )
            },
            "render",
        );
        image::open(path).unwrap().to_rgb8()[(16, 16)][1]
    };
    let mut engine = NativeEngine::new().unwrap();
    let mut overlay = EngineOverlay::default();
    on_scene(&mut engine, &mut overlay, |scene| unsafe {
        let mut mats = [0u32; 2];
        for (mat, kind, socket) in [
            (0, c"emission", c"emission"),
            (1, c"transparent_bsdf", c"BSDF"),
        ] {
            let base: BaMaterial = std::mem::zeroed();
            ok(
                ba_scene_material(scene, kind.as_ptr(), &base, &mut mats[mat]),
                "material",
            );
            let mut node = 0u32;
            ok(
                ba_shader_node_add(scene, mats[mat], kind.as_ptr(), &mut node),
                "node",
            );
            ok(
                ba_shader_output(scene, mats[mat], c"surface".as_ptr(), node, socket.as_ptr()),
                "output",
            );
        }
        for i in 0..=12 {
            let z = i as f32 * 0.05;
            let xyz = [-1.0f32, -1.0, z, 1.0, -1.0, z, 1.0, 1.0, z, -1.0, 1.0, z];
            let name = CString::new(format!("Sheet{i}")).unwrap();
            let mut id = 0u32;
            ok(
                ba_scene_add_mesh(
                    scene,
                    name.as_ptr(),
                    xyz.as_ptr(),
                    4,
                    [0u32, 1, 2, 0, 2, 3].as_ptr(),
                    2,
                    &mut id,
                ),
                "sheet",
            );
            ok(
                ba_scene_assign(scene, id, mats[usize::from(i > 0)]),
                "assign",
            );
        }
        let mut view: BaCamera = std::mem::zeroed();
        (view.eye, view.lens_mm) = ([0.0, -0.001, 2.5], 50.0);
        let mut camera = 0u32;
        ok(
            ba_camera_add(scene, c"View".as_ptr(), &view, &mut camera),
            "camera",
        );
        ok(ba_camera_set_active(scene, camera), "active camera");
        let standard = shot(scene, "standard.png");
        let mut settings = BaRenderSettings {
            struct_size: size_of::<BaRenderSettings>() as u32,
            ..Default::default()
        };
        ok(ba_scene_get_render_settings(scene, &mut settings), "read");
        settings.transparent_max_bounces = 16;
        ok(ba_scene_set_render_settings(scene, &settings), "write");
        let more = shot(scene, "more.png");
        assert!(
            standard < 5 && more > 150,
            "standard {standard}, more {more}"
        );
    });
    let mut opened = NativeEngine::from_bytes(engine.exact_save()).unwrap();
    on_scene(&mut opened, &mut EngineOverlay::default(), |scene| {
        let more = shot(scene, "opened.png");
        assert!(more > 150, "opened {more}");
    });
}

struct MeshRead {
    sizes: BaMeshInfo,
    positions: Vec<f32>,
    uvs: Vec<f32>,
    face_offsets: Vec<u32>,
    corner_points: Vec<u32>,
    face_materials: Vec<u32>,
    face_flat: Vec<u8>,
    triangles: Vec<u32>,
    triangle_faces: Vec<u32>,
    sharp_edges: Vec<u32>,
}

/// Ask for the sizes, then for everything.
fn read_mesh(scene: u64, id: u32, evaluated: u32) -> MeshRead {
    use std::ptr::null_mut;
    let mut sizes = BaMeshInfo {
        struct_size: size_of::<BaMeshInfo>() as u32,
        ..Default::default()
    };
    ok(
        unsafe {
            ba_mesh_read(
                scene,
                id,
                evaluated,
                &mut sizes,
                null_mut(),
                null_mut(),
                null_mut(),
                null_mut(),
                null_mut(),
                null_mut(),
                null_mut(),
                null_mut(),
                null_mut(),
            )
        },
        "sizes",
    );
    let n = |count: u64| count as usize;
    let mut read = MeshRead {
        sizes,
        positions: vec![0.0; 3 * n(sizes.points)],
        uvs: vec![0.0; 2 * n(sizes.uvs)],
        face_offsets: vec![0; n(sizes.faces) + 1],
        corner_points: vec![0; n(sizes.corners)],
        face_materials: vec![0; n(sizes.faces)],
        face_flat: vec![0; n(sizes.faces)],
        triangles: vec![0; 3 * n(sizes.triangles)],
        triangle_faces: vec![0; n(sizes.triangles)],
        sharp_edges: vec![0; 2 * n(sizes.sharp_edges)],
    };
    ok(
        unsafe {
            ba_mesh_read(
                scene,
                id,
                evaluated,
                &mut read.sizes,
                read.positions.as_mut_ptr(),
                read.uvs.as_mut_ptr(),
                read.face_offsets.as_mut_ptr(),
                read.corner_points.as_mut_ptr(),
                read.face_materials.as_mut_ptr(),
                read.face_flat.as_mut_ptr(),
                read.triangles.as_mut_ptr(),
                read.triangle_faces.as_mut_ptr(),
                read.sharp_edges.as_mut_ptr(),
            )
        },
        "mesh",
    );
    assert_eq!(read.sizes, sizes);
    read
}

/// A house front: a square and a gable of five corners with an inward point, in two
/// materials, with UVs, a flat face and a sharp edge.
#[test]
fn a_mesh_is_read_as_it_is_and_as_its_modifiers_leave_it() {
    let mut engine = NativeEngine::new().unwrap();
    let mut overlay = EngineOverlay::default();
    let positions = vec![
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 2.0, 0.0],
        [0.0, 2.0, 0.0],
        [2.0, 4.0, 0.0],
        [1.0, 2.5, 0.0],
        [0.0, 4.0, 0.0],
    ];
    let corner_verts = vec![0, 1, 2, 3, 3, 2, 4, 5, 6];
    let uvs: Vec<[f32; 2]> = (0..9)
        .map(|i| [i as f32 * 0.1, 1.0 - i as f32 * 0.1])
        .collect();
    let mut geometry = MeshGeometry {
        positions: positions.clone(),
        edges: vec![
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 0],
            [2, 4],
            [4, 5],
            [5, 6],
            [6, 3],
        ],
        face_offsets: vec![0, 4, 9],
        corner_verts: corner_verts.clone(),
        uvs: uvs.clone(),
        material_indices: vec![0, 1],
        sharp_face: vec![true, false],
        sharp_edge: vec![false, false, true, false, false, false, false, false],
    };
    // The second material has to be there before a face can use it.
    let materials = std::mem::take(&mut geometry.material_indices);
    let front = create_mesh_object(&mut engine, "Front", &geometry);
    for name in ["Wall", "Gable"] {
        let material = engine.create(Kind::Material, name).unwrap();
        engine.append_material(front, material).unwrap();
    }
    geometry.material_indices = materials;
    engine.mesh_replace(front, &geometry).unwrap();
    engine.set_vec(front, "location", &[5.0, 0.0, 0.0]).unwrap();
    let mut sheet = sheet_geometry(1);
    sheet.uvs.clear();
    create_mesh_object(&mut engine, "Bare", &sheet);
    engine.flush_deferred().unwrap();
    on_scene(&mut engine, &mut overlay, |scene| {
        let id = find_id(scene, "Front");
        let read = read_mesh(scene, id, 0);
        // In its own space, wherever the object stands.
        assert_eq!(read.positions, positions.as_flattened());
        assert_eq!(read.uvs, uvs.as_flattened());
        assert_eq!(read.face_offsets, [0, 4, 9]);
        assert_eq!(
            read.corner_points,
            corner_verts.iter().map(|&v| v as u32).collect::<Vec<_>>()
        );
        assert_eq!(read.face_materials, [0, 1]);
        assert_eq!(read.face_flat, [1, 0]);
        assert_eq!(read.sharp_edges, [2, 3]);
        assert_eq!(read.triangle_faces, [0, 0, 1, 1, 1]);
        // The triangles cover the faces, facing the same way, the inward point included.
        let area: Vec<f32> = (read.triangles.as_chunks::<3>().0.iter())
            .map(|t| {
                let [a, b, c] =
                    [t[0], t[1], t[2]].map(|c| positions[corner_verts[c as usize] as usize]);
                ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2.0
            })
            .collect();
        assert!(area.iter().all(|a| *a > 0.0), "{area:?}");
        assert!((area[0] + area[1] - 4.0).abs() < 1e-6);
        assert!(
            (area[2..].iter().sum::<f32>() - 2.5).abs() < 1e-6,
            "{area:?}"
        );

        let bare = read_mesh(scene, find_id(scene, "Bare"), 0);
        assert_eq!((bare.sizes.uvs, bare.sizes.sharp_edges), (0, 0));

        assert_eq!(read_mesh(scene, id, 1).positions, read.positions);
        assert_eq!(read.sizes.matrix_world[12..], [5.0, 0.0, 0.0, 1.0]);

        // Too little room, an unknown layout and what is no mesh are refused.
        let mut sizes = BaMeshInfo {
            points: 3,
            ..read.sizes
        };
        let mut some = vec![0.0f32; 9];
        use std::ptr::null_mut;
        let mut ask = |sizes: &mut BaMeshInfo, id| unsafe {
            ba_mesh_read(
                scene,
                id,
                0,
                sizes,
                some.as_mut_ptr(),
                null_mut(),
                null_mut(),
                null_mut(),
                null_mut(),
                null_mut(),
                null_mut(),
                null_mut(),
                null_mut(),
            )
        };
        assert_eq!(ask(&mut sizes, id), BaStatus::BufferTooSmall);
        assert_eq!(sizes, read.sizes);
        sizes.struct_size = 8;
        assert_eq!(ask(&mut sizes, id), BaStatus::InvalidArgument);
        assert_eq!(
            ask(&mut read_mesh(scene, id, 0).sizes, 9999),
            BaStatus::InvalidArgument
        );
    });
    let modifier = engine.create_modifier(front, "SUBSURF", "Smooth").unwrap();
    engine
        .set_json(modifier, "levels", serde_json::json!(1))
        .unwrap();
    engine
        .set_json(modifier, "render_levels", serde_json::json!(1))
        .unwrap();
    on_scene(&mut engine, &mut overlay, |scene| {
        let id = find_id(scene, "Front");
        assert_eq!(read_mesh(scene, id, 0).sizes.points, 7);
        let smooth = read_mesh(scene, id, 1);
        // One quad per corner; a point per point, edge and face.
        assert_eq!((smooth.sizes.faces, smooth.sizes.points), (9, 7 + 8 + 2));
        assert_eq!(smooth.face_materials, [0, 0, 0, 0, 1, 1, 1, 1, 1]);
        assert_eq!(smooth.sizes.uvs, smooth.sizes.corners);
    });
}

/// A red cube at x = -2 and a turned blue one at x = 3, as files bring them.
fn two_cubes(dir: &std::path::Path, name: &str) -> CString {
    let path = CString::new(dir.join(name).to_str().unwrap()).unwrap();
    let mut engine = NativeEngine::new().unwrap();
    for (name, x, turn) in [("Left", -2.0, 0.0), ("Right", 3.0, 0.5)] {
        let object = create_mesh_object(&mut engine, name, &cube_geometry());
        let material = engine.create(Kind::Material, name).unwrap();
        engine.append_material(object, material).unwrap();
        engine.set_vec(object, "location", &[x, 0.0, 0.0]).unwrap();
        engine
            .set_vec(object, "rotation_euler", &[0.0, 0.0, turn])
            .unwrap();
    }
    engine.flush_deferred().unwrap();
    if name.ends_with(".blend") {
        std::fs::write(dir.join(name), engine.exact_save()).unwrap();
        return path;
    }
    ba_ffi::with_engine_scene(&mut engine, |scene| {
        ok(
            unsafe { ba_scene_export_asset(scene, 1, path.as_ptr()) },
            "export",
        );
    });
    path
}

/// Files of every kind come into a live scene, with their parts by name, can be placed, and
/// are still known after saving and opening.
#[test]
fn assets_are_imported_into_a_live_scene() {
    let dir = tempfile::tempdir().unwrap();
    // Whether the parts of a file go by its own names.
    for (ext, apart) in [
        ("glb", true),
        ("blend", true),
        ("obj", true),
        ("fbx", false),
        ("usda", false),
        ("ply", false),
        ("stl", false),
    ] {
        let path = two_cubes(dir.path(), &format!("two.{ext}"));
        let mut engine = NativeEngine::new().unwrap();
        let mut asset = u32::MAX;
        on_scene(&mut engine, &mut EngineOverlay::default(), |scene| unsafe {
            match ext {
                "glb" => ok(ba_scene_import(scene, path.as_ptr(), 1, &mut asset), ext),
                "blend" => ok(ba_scene_import(scene, path.as_ptr(), 0, &mut asset), ext),
                _ => ok(ba_scene_import_asset(scene, path.as_ptr(), &mut asset), ext),
            }
            ok(
                ba_scene_asset_pose(scene, asset, 0, c"".as_ptr(), 10.0, 0.0, 0.0),
                "place",
            );
        });
        // A mesh of a `.blend` keeps its shading: this one is smooth all over.
        if ext == "blend" {
            let object = engine.find(Kind::Object, "Left").unwrap();
            let mesh = engine.ptr(object, "data").unwrap().unwrap();
            let geometry = engine.mesh_geometry(mesh).unwrap();
            assert_eq!(geometry.sharp_face, [false; 6]);
            assert_eq!(geometry.sharp_edge, [false; 12]);
        }
        let mut opened = NativeEngine::from_bytes(engine.exact_save()).unwrap();
        for engine in [&mut engine, &mut opened] {
            let objects: Vec<String> = (engine.items(Kind::Object).into_iter())
                .map(|object| {
                    engine
                        .get_json(object, "name")
                        .unwrap()
                        .as_str()
                        .unwrap()
                        .to_owned()
                })
                .filter(|name| name.starts_with("Asset.") || name == "Left" || name == "Right")
                .collect();
            on_scene(engine, &mut EngineOverlay::default(), |scene| {
                let extent = |id: u32| {
                    let mut bounds = BaBounds::default();
                    ok(
                        unsafe { ba_object_bounds(scene, id, 1, &mut bounds) },
                        "bounds",
                    );
                    (bounds.min[0], bounds.max[0])
                };
                let part = |name: &std::ffi::CStr| {
                    let mut part = 0u32;
                    ok(
                        unsafe { ba_scene_part(scene, asset, name.as_ptr(), &mut part) },
                        ext,
                    );
                    extent(part)
                };
                let near = |(a, b): (f32, f32), (c, d): (f32, f32)| {
                    assert!(
                        (a - c).abs() < 1e-3 && (b - d).abs() < 1e-3,
                        "{ext}: {a} {b}, not {c} {d}"
                    );
                };
                // Half the width of the cube turned by half a radian.
                let half = 0.5f32.cos() + 0.5f32.sin();
                if apart {
                    near(part(c"Left"), (7.0, 9.0));
                    near(part(c"Right"), (13.0 - half, 13.0 + half));
                }
                let all = (objects.iter().map(|name| extent(find_id(scene, name))))
                    .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
                    .unwrap();
                near(all, (7.0, 13.0 + half));
            });
        }
    }
}

/// A GLB with one triangle whose colour, normal, roughness and metal come from images.
fn textured_glb(path: &std::path::Path, colour: &[u8], data: &[u8]) {
    let mut bin: Vec<u8> = Vec::new();
    let floats = |values: &[f32]| {
        values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>()
    };
    let mut views = Vec::new();
    for part in [
        floats(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
        floats(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]),
        colour.to_vec(),
        data.to_vec(),
    ] {
        views.push(
            serde_json::json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": part.len()}),
        );
        bin.extend(part);
        bin.resize(bin.len().next_multiple_of(4), 0);
    }
    let json = serde_json::json!({
        "asset": {"version": "2.0"}, "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "Sign"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "material": 0}]}],
        "materials": [{
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicRoughnessTexture": {"index": 1},
            },
            "normalTexture": {"index": 1},
        }],
        "textures": [{"source": 0}, {"source": 1}],
        "images": [
            {"bufferView": 2, "mimeType": "image/png"},
            {"bufferView": 3, "mimeType": "image/png"},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"},
        ],
        "bufferViews": views,
        "buffers": [{"byteLength": bin.len()}],
    });
    let mut json = json.to_string().into_bytes();
    json.resize(json.len().next_multiple_of(4), b' ');
    let mut file = b"glTF".to_vec();
    let total = 12 + 8 + json.len() + 8 + bin.len();
    for word in [2, total as u32, json.len() as u32] {
        file.extend(word.to_le_bytes());
    }
    file.extend(b"JSON");
    file.extend(json);
    file.extend((bin.len() as u32).to_le_bytes());
    file.extend(b"BIN\0");
    file.extend(bin);
    std::fs::write(path, file).unwrap();
}

/// Imported materials bring their images, and a `.blend` its materials as they are.
#[test]
fn imported_materials_keep_their_images() {
    let dir = tempfile::tempdir().unwrap();
    let png = |rgb: [u8; 3]| {
        let mut bytes = std::io::Cursor::new(Vec::new());
        image::RgbImage::from_pixel(4, 4, image::Rgb(rgb))
            .write_to(&mut bytes, image::ImageFormat::Png)
            .unwrap();
        bytes.into_inner()
    };
    let (colour, data) = (png([200, 40, 20]), png([128, 128, 255]));
    textured_glb(&dir.path().join("sign.glb"), &colour, &data);

    let import = |file: &str, kind: u32| {
        let path = CString::new(dir.path().join(file).to_str().unwrap()).unwrap();
        let mut engine = NativeEngine::new().unwrap();
        on_scene(&mut engine, &mut EngineOverlay::default(), |scene| {
            let mut asset = 0u32;
            ok(
                unsafe { ba_scene_import(scene, path.as_ptr(), kind, &mut asset) },
                file,
            );
        });
        engine
    };
    // The nodes of a material, and its images with what they are read as.
    let look = |engine: &NativeEngine| {
        let object = engine.find(Kind::Object, "Asset.0.Mesh.0").unwrap();
        let material = engine.material_slots(object).unwrap()[0].unwrap();
        let tree = engine.node_tree(material).unwrap().unwrap();
        let mut nodes: Vec<String> = (engine.nodes(tree).unwrap().into_iter())
            .map(|node| engine.value(node).unwrap().string("idname").to_owned())
            .collect();
        nodes.sort();
        let mut images: Vec<_> = (engine.items(Kind::Image).into_iter())
            .map(|image| {
                let space = engine.get_json(image, "colorspace_settings.name").unwrap();
                let bytes = engine.image_packed_bytes(image).unwrap().unwrap();
                (space.as_str().unwrap().to_owned(), bytes)
            })
            .collect();
        images.sort();
        (nodes, images)
    };
    let glb = import("sign.glb", 1);
    let (nodes, images) = look(&glb);
    let count = |name: &str| nodes.iter().filter(|node| *node == name).count();
    assert_eq!(
        (count("ShaderNodeTexImage"), count("ShaderNodeNormalMap")),
        (4, 1),
        "{nodes:?}"
    );
    // One image for all that read the same file the same way.
    assert_eq!(
        images,
        [("Non-Color".to_owned(), data), ("sRGB".to_owned(), colour)]
    );

    std::fs::write(dir.path().join("sign.blend"), glb.exact_save()).unwrap();
    assert_eq!(look(&import("sign.blend", 0)), (nodes, images));
}

/// Bounds of an object that moves are those of the current frame, as in a standalone scene.
/// What stands on it or looks at it goes by them.
#[test]
fn direct_engine_bounds_follow_keys_parents_and_constraints() {
    // Boxes of one unit: one that moves, its child, one that looks up where the first is.
    let build = |scene: u64| -> [u32; 3] {
        let mut ids = [0; 3];
        for (id, name) in ids.iter_mut().zip([c"Cart", c"Load", c"Copy"]) {
            ok(
                unsafe { ba_scene_primitive(scene, name.as_ptr(), 0, 1.0, 1.0, 1.0, 0, id) },
                "box",
            );
        }
        let [cart, load, copy] = ids;
        ok(ba_scene_pose(scene, load, 0, 0, 0.0, 0.0, 1.0), "pose");
        ok(ba_scene_parent(scene, load, cart), "parent");
        for (frame, x) in [(0, 0.0), (10, 5.0)] {
            ok(ba_scene_pose(scene, cart, 3, frame, x, 0.0, x), "key");
        }
        ok(ba_object_add_constraint(scene, copy, 1, load, 1.0, 0, 2), "constraint");
        ids
    };
    let places = |scene: u64, ids: [u32; 3]| {
        for (frame, x) in [(0, 0.0), (10, 5.0), (4, 2.0)] {
            ok(ba_scene_frame(scene, frame), "frame");
            for (id, up) in ids.into_iter().zip([0.0, 1.0, 1.0]) {
                let z = x + up;
                let bounds = object_bounds(scene, id, true);
                assert_bounds(bounds, [x - 0.5, -0.5, z - 0.5], [x + 0.5, 0.5, z + 0.5]);
            }
        }
    };
    let mut standalone = 0;
    ok(unsafe { ba_scene_new(&mut standalone) }, "scene_new");
    let ids = build(standalone);
    places(standalone, ids);
    unsafe { ba_scene_free(standalone) };

    let mut engine = NativeEngine::new().unwrap();
    on_scene(&mut engine, &mut EngineOverlay::default(), |scene| {
        let ids = build(scene);
        places(scene, ids);
        // Where it was put is another question.
        assert_bounds(object_bounds(scene, ids[0], false), [-0.5; 3], [0.5; 3]);
        let mut cup = 0;
        ok(
            unsafe { ba_scene_primitive(scene, c"Cup".as_ptr(), 0, 1.0, 1.0, 1.0, 0, &mut cup) },
            "box",
        );
        ok(ba_scene_frame(scene, 10), "frame");
        ok(ba_object_place_on(scene, cup, ids[0], 0.0), "place on");
        assert_bounds(object_bounds(scene, cup, true), [-0.5, -0.5, 5.5], [0.5, 0.5, 6.5]);
    });
}

/// On a standalone scene, a body tilted about all axes starts as it was put and comes to
/// rest on the floor.
#[test]
fn standalone_rigid_bodies_keep_their_tilt() {
    let mut scene = 0;
    ok(unsafe { ba_scene_new(&mut scene) }, "scene_new");
    let mut ids = [0; 2];
    for (id, (name, [x, y, z])) in ids
        .iter_mut()
        .zip([(c"Floor", [6.0, 6.0, 0.2]), (c"Crate", [1.0, 0.6, 0.4])])
    {
        ok(
            unsafe { ba_scene_primitive(scene, name.as_ptr(), 0, x, y, z, 0, id) },
            "box",
        );
    }
    let falling = ids[1];
    ok(ba_scene_pose(scene, falling, 0, 0, 0.0, 0.0, 2.5), "pose");
    ok(ba_scene_pose(scene, falling, 1, 0, 0.7, -0.4, 1.1), "pose");
    let put = object_bounds(scene, falling, true);
    let body = |id, half, mass| BaBody {
        scene,
        id,
        shape: 0,
        half,
        mass,
        velocity: [0.0; 3],
        angular_velocity: [0.0; 3],
        friction: 0.5,
        restitution: 0.0,
        linear_damping: 0.0,
        angular_damping: 0.0,
    };
    let bodies = [body(ids[0], [3.0, 3.0, 0.1], 0.0), body(falling, [0.5, 0.3, 0.2], 1.0)];
    let config = BaRigid {
        frames: 121,
        fps: 24.0,
        gravity: [0.0, 0.0, -9.81],
        substeps: 6,
        iterations: 4,
        budget_bytes: 1 << 30,
    };
    ok(unsafe { ba_scene_rigid(scene, &config, bodies.as_ptr(), 2) }, "rigid");
    let start = object_bounds(scene, falling, true);
    assert_bounds(start, put.min, put.max);
    ok(ba_scene_frame(scene, 120), "frame");
    let low = object_bounds(scene, falling, true).min[2];
    assert!((low - 0.1).abs() < 5e-3, "the crate lies at {low}");
    unsafe { ba_scene_free(scene) };
}

/// ShaderNodeValue and ShaderNodeRGB hold their values on their output sockets;
/// setting "value" / "color" writes those outputs and survives lowering.
#[test]
fn shader_value_and_rgb_nodes_accept_value_and_color() {
    let mut engine = NativeEngine::new().unwrap();
    let mut overlay = EngineOverlay::default();
    on_scene(&mut engine, &mut overlay, |scene| {
        let mut mat = 0u32;
        let mat_spec = BaMaterial {
            rgb: [0.5, 0.5, 0.5],
            metallic: 0.0,
            roughness: 0.5,
            emission: [0.0; 3],
            strength: 0.0,
            transmission: 0.0,
            bump: 0.0,
            noise_scale: 0.0,
        };
        ok(
            unsafe { ba_scene_material(scene, c"ValMat".as_ptr(), &mat_spec, &mut mat) },
            "material",
        );
        let mut val_node = 0u32;
        let mut rgb_node = 0u32;
        ok(
            unsafe { ba_shader_node_add(scene, mat, c"value".as_ptr(), &mut val_node) },
            "ShaderNodeValue",
        );
        ok(
            unsafe { ba_shader_node_add(scene, mat, c"color".as_ptr(), &mut rgb_node) },
            "ShaderNodeRGB",
        );
        ok(
            unsafe { ba_shader_set_float(scene, mat, val_node, c"value".as_ptr(), 3.25) },
            "ShaderNodeValue set float",
        );
        ok(
            unsafe { ba_shader_set_int(scene, mat, val_node, c"Value".as_ptr(), 7) },
            "ShaderNodeValue set int",
        );
        ok(
            unsafe { ba_shader_set_float(scene, mat, val_node, c"value".as_ptr(), 2.5) },
            "ShaderNodeValue set float final",
        );
        let rgb = [0.2f32, 0.4, 0.8];
        ok(
            unsafe { ba_shader_set_vec(scene, mat, rgb_node, c"color".as_ptr(), rgb.as_ptr()) },
            "ShaderNodeRGB set color",
        );
        let mut rgb_alias_node = 0u32;
        ok(
            unsafe { ba_shader_node_add(scene, mat, c"rgb".as_ptr(), &mut rgb_alias_node) },
            "ShaderNodeRGB via rgb alias",
        );
        ok(
            unsafe { ba_shader_set_vec(scene, mat, rgb_alias_node, c"color".as_ptr(), rgb.as_ptr()) },
            "ShaderNodeRGB rgb alias set color",
        );
    });
    let mat_h = engine.find(Kind::Material, "ValMat").unwrap();
    let tree = engine.node_tree(mat_h).unwrap().unwrap();
    let val_h = engine.find_node(tree, "Value").unwrap();
    let rgb_h = engine.find_node(tree, "RGB").unwrap();
    let val_out = engine.outputs(val_h).unwrap()[0];
    let rgb_out = engine.outputs(rgb_h).unwrap()[0];
    let val_v = engine
        .get_json(val_out, "default_value")
        .unwrap()
        .as_f64()
        .unwrap() as f32;
    assert!((val_v - 2.5).abs() < 1e-5, "ShaderNodeValue output was {val_v}");
    let rgb_v = json_vec4(engine.get_json(rgb_out, "default_value").unwrap());
    assert!(
        (rgb_v[0] - 0.2).abs() < 1e-5
            && (rgb_v[1] - 0.4).abs() < 1e-5
            && (rgb_v[2] - 0.8).abs() < 1e-5,
        "ShaderNodeRGB output was {rgb_v:?}"
    );
}
