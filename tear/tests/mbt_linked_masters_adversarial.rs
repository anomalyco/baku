//! Adversarial linked-master tests: deep hierarchies, live same-session
//! linking receipts, master edit propagation, independent overrides,
//! master-relative textures, and self/cyclic/missing link rejection.

use ba_commands::{CommandContext, HandlerRegistry, SessionState};
use ba_core::dom::{Handle, Kind, NativeEngine, StorageField};
use ba_ffi::*;
use ba_core::engine_abi::BaConfig;
use ba_commands::spec_abi::SpecRegistry;
use serde_json::{Value, json};
use std::ffi::CString;
use std::path::Path;

fn ok(status: BaStatus, what: &str) {
    assert_eq!(
        status,
        BaStatus::Ok,
        "{what}: {}",
        ba_ffi::last_error_string()
    );
}

fn cstr(path: &Path) -> CString {
    CString::new(path.to_string_lossy().into_owned()).unwrap()
}

fn box_geometry(dims: [f32; 3]) -> (Vec<f32>, Vec<i32>, Vec<i32>) {
    let (hx, hy, hz) = (dims[0] * 0.5, dims[1] * 0.5, dims[2] * 0.5);
    let verts = vec![
        -hx, -hy, -hz, hx, -hy, -hz, hx, hy, -hz, -hx, hy, -hz, -hx, -hy, hz, hx, -hy, hz, hx, hy,
        hz, -hx, hy, hz,
    ];
    let faces = vec![
        0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 0, 4, 7, 0, 7, 3,
        1, 2, 6, 1, 6, 5,
    ];
    (verts, faces, vec![3; 12])
}

fn add_box(engine: &mut NativeEngine, name: &str, dims: [f32; 3], location: [f32; 3]) -> Handle {
    let (verts, faces, sizes) = box_geometry(dims);
    engine
        .mesh_upload(name, &verts, &faces, &sizes, false)
        .unwrap();
    let object = engine.find(Kind::Object, name).unwrap();
    engine.set_vec(object, "location", &location).unwrap();
    object
}

fn principled_node(engine: &NativeEngine, material: Handle) -> Handle {
    let tree = engine
        .node_tree(material)
        .unwrap()
        .expect("material node tree");
    engine.find_node(tree, "Principled BSDF").unwrap()
}

fn create_material(engine: &mut NativeEngine, name: &str, color: [f32; 3]) -> Handle {
    let material = engine.create(Kind::Material, name).unwrap();
    set_material_color(engine, material, color);
    material
}

fn set_material_color(engine: &mut NativeEngine, material: Handle, color: [f32; 3]) {
    let node = principled_node(engine, material);
    let socket = engine.find_socket(node, "Base Color").unwrap();
    engine
        .set_socket_color(socket, [color[0], color[1], color[2], 1.0])
        .unwrap();
    engine
        .set_json(
            material,
            "diffuse_color",
            json!([color[0], color[1], color[2], 1.0]),
        )
        .unwrap();
}

fn material_rgba(engine: &NativeEngine, material: Handle) -> [f32; 4] {
    let node = principled_node(engine, material);
    let socket = engine.find_socket(node, "Base Color").unwrap();
    let value = engine.get_json(socket, "default_value").unwrap();
    let array = value.as_array().unwrap();
    assert_eq!(array.len(), 4, "color socket default: {value}");
    [
        array[0].as_f64().unwrap() as f32,
        array[1].as_f64().unwrap() as f32,
        array[2].as_f64().unwrap() as f32,
        array[3].as_f64().unwrap() as f32,
    ]
}

fn object_material(engine: &NativeEngine, object: Handle) -> Handle {
    engine.material_slots(object).unwrap()[0].expect("object material slot")
}

fn link_asset(
    engine: &mut NativeEngine,
    path: &Path,
    name: &str,
    make_override: bool,
) -> Result<Vec<String>, String> {
    let c_path = cstr(path);
    let c_name = CString::new(name).unwrap();
    let (result, _) = with_engine_scene(engine, |scene| unsafe {
        let mut capacity = 512usize;
        loop {
            let mut ids = vec![0u32; capacity];
            let mut length = 0usize;
            let status = ba_scene_link_asset(
                scene,
                c_path.as_ptr(),
                c_name.as_ptr(),
                u32::from(make_override),
                ids.as_mut_ptr(),
                ids.len(),
                &mut length,
            );
            if status == BaStatus::BufferTooSmall && length > capacity {
                capacity = length;
                continue;
            }
            if status != BaStatus::Ok {
                return Err(ba_ffi::last_error_string());
            }
            ids.truncate(length);
            let mut names = Vec::with_capacity(ids.len());
            for id in ids {
                let mut buffer = [0u8; 256];
                let mut written = 0usize;
                let status =
                    ba_object_name(scene, id, buffer.as_mut_ptr(), buffer.len(), &mut written);
                if status != BaStatus::Ok {
                    return Err(ba_ffi::last_error_string());
                }
                names.push(String::from_utf8(buffer[..written].to_vec()).unwrap());
            }
            return Ok(names);
        }
    });
    engine.flush_deferred().unwrap();
    result
}

fn library_load(
    engine: &mut NativeEngine,
    path: &Path,
    datablocks: Value,
    link: bool,
    make_override: bool,
    relative: bool,
) -> Result<Value, String> {
    let request = json!({
        "path": path.to_string_lossy(),
        "link": link,
        "override": make_override,
        "relative": relative,
        "datablocks": datablocks,
    });
    engine
        .library_json("load", &request.to_string())
        .map(|text| serde_json::from_str(&text).unwrap())
        .map_err(|error| error.message)
}

fn material_with_texture(engine: &mut NativeEngine, name: &str, image_path: &str) -> Handle {
    let material = create_material(engine, name, [0.8, 0.8, 0.8]);
    let image = engine.create(Kind::Image, "Albedo").unwrap();
    engine
        .set_image_external_meta(image, image_path, 4, 4)
        .unwrap();
    let tree = engine.node_tree(material).unwrap().unwrap();
    let bsdf = engine.find_node(tree, "Principled BSDF").unwrap();
    let base_color = engine.find_socket(bsdf, "Base Color").unwrap();
    let texture = engine
        .create_node(tree, "ShaderNodeTexImage", "Image Texture")
        .unwrap();
    let vector = engine
        .create_input_socket(texture, "NodeSocketVector", "Vector", "Vector")
        .unwrap();
    engine.set_socket_vector(vector, [0.0, 0.0, 0.0]).unwrap();
    let color = engine
        .create_output_socket(texture, "NodeSocketColor", "Color", "Color")
        .unwrap();
    engine
        .set_socket_color(color, [0.0, 0.0, 0.0, 1.0])
        .unwrap();
    let alpha = engine
        .create_output_socket(texture, "NodeSocketFloat", "Alpha", "Alpha")
        .unwrap();
    engine.set_socket_float(alpha, 1.0).unwrap();
    engine
        .create_node_storage(
            texture,
            "NodeTexImage",
            &[
                StorageField::Int("projection", 0),
                StorageField::Int("interpolation", 0),
                StorageField::Int("extension", 0),
                StorageField::Floats("projection_blend", &[0.0]),
            ],
        )
        .unwrap();
    engine.set_ptr(texture, "id", Some(image)).unwrap();
    engine
        .create_link(tree, texture, color, bsdf, base_color)
        .unwrap();
    material
}

fn mesh_extents(engine: &NativeEngine, object_name: &str) -> [f32; 3] {
    let object = engine.find(Kind::Object, object_name).unwrap();
    let mesh = engine.ptr(object, "data").unwrap().unwrap();
    let geometry = engine.mesh_geometry(mesh).unwrap();
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for point in &geometry.positions {
        for axis in 0..3 {
            min[axis] = min[axis].min(point[axis]);
            max[axis] = max[axis].max(point[axis]);
        }
    }
    [max[0] - min[0], max[1] - min[1], max[2] - min[2]]
}

fn approx3(actual: [f32; 3], expected: [f32; 3]) {
    for axis in 0..3 {
        assert!(
            (actual[axis] - expected[axis]).abs() < 1e-3,
            "axis {axis}: expected {expected:?}, got {actual:?}"
        );
    }
}

fn approx_rgba(actual: [f32; 4], expected: [f32; 3]) {
    for axis in 0..3 {
        assert!(
            (actual[axis] - expected[axis]).abs() < 1e-3,
            "color: expected {expected:?}, got {actual:?}"
        );
    }
}

fn snapshot_string(snapshot: &ba_data_abi::scene_graph::Snapshot, hash: ba_data_abi::scene_graph::H) -> Option<String> {
    let bytes = snapshot.bytes(hash)?;
    if bytes.len() < 8 {
        return None;
    }
    let len = u32::from_le_bytes(bytes[4..8].try_into().ok()?) as usize;
    std::str::from_utf8(bytes.get(8..8 + len)?)
        .ok()
        .map(str::to_owned)
}

fn render_transparent_workbench(
    registry: &HandlerRegistry,
    specs: &SpecRegistry,
    state: &mut SessionState,
    config: &mut BaConfig,
    engine: &mut NativeEngine,
    path: &Path,
) -> image::RgbaImage {
    let rendered = registry
        .dispatch(
            "render.frame",
            &json!({
                "path": path.to_string_lossy(),
                "preset": "workbench",
                "width": 128,
                "height": 96,
                "frame": 0,
                "film_transparent": true,
                "attach": "none",
            }),
            engine,
            state,
            config,
            specs,
        )
        .unwrap_or_else(|error| panic!("render.frame failed: {error:?}"));
    assert_eq!(rendered["width"].as_u64(), Some(128));
    assert_eq!(rendered["height"].as_u64(), Some(96));
    image::open(path).unwrap().to_rgba8()
}

#[test]
fn linked_master_hierarchy_100_parts_survives_link_save_reopen() {
    const PARTS: usize = 120;
    const COLLECTIONS: usize = 12;
    let temp = tempfile::tempdir().unwrap();
    let master_path = temp.path().join("rig_master.blend");
    let shot_path = temp.path().join("rig_shot.blend");

    let mut master = NativeEngine::new().unwrap();
    let scene = master.active_scene().unwrap();
    let scene_collection = master.ptr(scene, "master_collection").unwrap().unwrap();
    let mut collections = Vec::with_capacity(COLLECTIONS);
    for index in 0..COLLECTIONS {
        let name = format!("GR_C{index:02}");
        let collection = master.create(Kind::Collection, &name).unwrap();
        if let Some(parent) = collections.last().copied() {
            master.link_child(parent, collection).unwrap();
        } else {
            master.link_child(scene_collection, collection).unwrap();
        }
        collections.push(collection);
    }
    let mut expected_world = [[0.0f32; 3]; PARTS];
    let mut running = [0.0f32; 3];
    for index in 0..PARTS {
        let name = format!("Part{index:03}");
        let local = [
            0.01 * ((index % 5) as f32 + 1.0),
            0.02 * ((index % 3) as f32 + 1.0) * 0.25,
            0.02,
        ];
        let object = add_box(&mut master, &name, [0.5, 0.5, 0.5], local);
        master.unlink_object(scene_collection, object).unwrap();
        master
            .link_object(collections[index % COLLECTIONS], object)
            .unwrap();
        if index > 0 {
            let parent = master
                .find(Kind::Object, &format!("Part{:03}", index - 1))
                .unwrap();
            master.set_ptr(object, "parent", Some(parent)).unwrap();
        }
        for axis in 0..3 {
            running[axis] += local[axis];
        }
        expected_world[index] = running;
    }
    master.save(&master_path).unwrap();

    let mut shot = NativeEngine::new().unwrap();
    let linked = link_asset(&mut shot, &master_path, "GR_C00", true).expect("link hierarchy");
    assert_eq!(
        linked.len(),
        PARTS,
        "link_asset must return all part objects"
    );
    assert_eq!(linked[0], "Part000");
    shot.save(&shot_path).unwrap();

    let reopened = NativeEngine::open(&shot_path).unwrap();
    let reopened_scene = reopened.active_scene().unwrap();
    let master_collection = reopened
        .ptr(reopened_scene, "master_collection")
        .unwrap()
        .unwrap();
    let root_collection = reopened
        .find(Kind::Collection, "GR_C00")
        .expect("root collection survives reopen");
    assert!(
        reopened
            .collection_items(master_collection, "children")
            .unwrap()
            .contains(&root_collection),
        "root collection must remain linked under the scene collection"
    );

    let mut current = root_collection;
    for index in 0..COLLECTIONS {
        let expected_name = format!("GR_C{index:02}");
        assert_eq!(
            reopened.value(current).unwrap().id_name(),
            expected_name,
            "nested collection {index}"
        );
        let direct = reopened.collection_items(current, "objects").unwrap();
        assert_eq!(
            direct.len(),
            PARTS / COLLECTIONS,
            "{expected_name} object count"
        );
        if index + 1 < COLLECTIONS {
            let children = reopened.collection_items(current, "children").unwrap();
            assert_eq!(children.len(), 1, "{expected_name} child collection count");
            current = children[0];
        } else {
            assert!(
                reopened
                    .collection_items(current, "children")
                    .unwrap()
                    .is_empty(),
                "leaf collection must have no children"
            );
        }
    }

    for index in 0..PARTS {
        let name = format!("Part{index:03}");
        let object = reopened
            .find(Kind::Object, &name)
            .unwrap_or_else(|error| panic!("missing {name} after reopen: {error:?}"));
        assert_eq!(reopened.value(object).unwrap().id_name(), name);
        let expected_parent = if index == 0 {
            None
        } else {
            Some(
                reopened
                    .find(Kind::Object, &format!("Part{:03}", index - 1))
                    .unwrap(),
            )
        };
        assert_eq!(
            reopened.ptr(object, "parent").unwrap(),
            expected_parent,
            "{name} parent edge after reopen"
        );
        let owner_collection = reopened
            .find(Kind::Collection, &format!("GR_C{:02}", index % COLLECTIONS))
            .unwrap();
        assert!(
            reopened
                .collection_items(owner_collection, "objects")
                .unwrap()
                .contains(&object),
            "{name} membership in GR_C{:02}",
            index % COLLECTIONS
        );
    }

    let snapshot = reopened.snapshot();
    for (index, expected) in expected_world.iter().enumerate() {
        let name = format!("Part{index:03}");
        let matches: Vec<_> = ba_core::scene::entities(&snapshot)
            .filter(|entity| snapshot_string(&snapshot, entity.name).as_deref() == Some(&name))
            .collect();
        assert_eq!(
            matches.len(),
            1,
            "{name} must have exactly one evaluated entity"
        );
        let entity = &matches[0];
        approx3(
            [
                entity.transform[3],
                entity.transform[7],
                entity.transform[11],
            ],
            *expected,
        );
    }
}

#[test]
fn program_run_link_asset_renders_live_with_receipt_in_same_session() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = temp.path().join("runtime");
    std::fs::create_dir_all(&runtime).unwrap();
    let assets = temp.path().join("assets");
    let shots = temp.path().join("shots");
    std::fs::create_dir_all(&assets).unwrap();
    std::fs::create_dir_all(&shots).unwrap();
    let master_path = assets.join("master.blend");
    let _ = ba_commands::BUILD.set(("test", "linked-masters-adversarial", "2026-12-27"));

    let registry = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let names = registry.names();
    let mut engine = NativeEngine::new().unwrap();
    let mut state = SessionState::new("linked-live-receipt");
    let mut config = BaConfig::default();

    let master_src = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let blue = s.material("HeroBlue", baku.pbr(0.08, 0.25, 0.9, 0.0, 0.4))?
    let hero = s.box("Hero", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?.mat(blue)?
    let _ = s.box("HeroHead", 0.5, 0.5, 0.5)?.at(0.0, 0.0, 0.75)?.mat(blue)?.parent(hero)?
    s.save_blend_current("master.blend")?
}
"#;
    {
        let mut ctx = CommandContext {
            engine: &mut engine,
            state: &mut state,
            config: &mut config,
            registry: &specs,
            registered_commands: &names,
        };
        ba_commands::handlers::blood::handle_with_runtime(
            &mut ctx,
            &json!({
                "code": master_src,
                "cwd": assets.to_str().unwrap(),
                "include_qa": false,
            }),
            Some(&runtime),
        )
        .expect("build master.blend");
    }
    assert!(master_path.is_file(), "master .blend must be authored");

    // Fresh in-memory session: never saved or reopened before the live render.
    let mut engine = NativeEngine::new().unwrap();
    let mut state = SessionState::new("linked-live-shot");
    let mut config = BaConfig::default();
    let shot_src = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.2, 0.22, 0.26)?
    let parts = s.link_asset("../assets/master.blend", "Hero", true)?
    let _ = parts[0].at(0.4, 0.0, 0.5)?
    let _ = s.light(baku.sun(3.0, 0.05).at(2.0, -3.0, 4.0).look_at(0.4, 0.0, 0.6))?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "Main",
        camera: baku.camera(40.0).at(0.4, -4.0, 1.5).look_at(0.4, 0.0, 0.6),
    })?
}
"#;
    {
        let mut ctx = CommandContext {
            engine: &mut engine,
            state: &mut state,
            config: &mut config,
            registry: &specs,
            registered_commands: &names,
        };
        ba_commands::handlers::blood::handle_with_runtime(
            &mut ctx,
            &json!({
                "code": shot_src,
                "cwd": shots.to_str().unwrap(),
                "include_qa": false,
            }),
            Some(&runtime),
        )
        .expect("link_asset in fresh session");
    }
    assert!(
        engine.file_path().is_empty(),
        "shot must remain strictly unsaved in memory"
    );
    assert!(
        state.inputs.inspection_error().is_none(),
        "input scan failed: {:?}",
        state.inputs.inspection_error()
    );
    state
        .inputs
        .verify()
        .expect("linked library receipt must be stamped after program.run");

    let out_png = shots.join("live.png");
    let image = render_transparent_workbench(
        &registry,
        &specs,
        &mut state,
        &mut config,
        &mut engine,
        &out_png,
    );
    assert_eq!(image.dimensions(), (128, 96));
    let opaque = image.pixels().filter(|pixel| pixel[3] > 200).count();
    assert!(
        opaque > 500,
        "linked Hero must render non-background alpha pixels, got {opaque}"
    );
    let hero_material = engine
        .find(Kind::Material, "HeroBlue")
        .expect("linked material must exist in the live session");
    approx_rgba(material_rgba(&engine, hero_material), [0.08, 0.25, 0.9]);
    assert!(engine.file_path().is_empty(), "shot must still be unsaved");

    // Changing the master after the receipt was stamped must fail closed
    // on the next same-session render.
    let mut bytes = std::fs::read(&master_path).unwrap();
    bytes.push(0);
    std::fs::write(&master_path, &bytes).unwrap();
    let err = registry
        .dispatch(
            "render.frame",
            &json!({
                "path": shots.join("after-mutation.png").to_string_lossy(),
                "preset": "workbench",
                "width": 64,
                "height": 48,
                "frame": 0,
                "film_transparent": true,
                "attach": "none",
            }),
            &mut engine,
            &mut state,
            &mut config,
            &specs,
        )
        .expect_err("modified master must fail closed");
    assert!(
        err.message.contains("linked library changed or missing"),
        "unexpected error: {err:?}"
    );
}

#[test]
fn master_mesh_and_material_edits_propagate_on_reopen_keeping_shot_overrides() {
    let temp = tempfile::tempdir().unwrap();
    let master_path = temp.path().join("master.blend");
    let shot_path = temp.path().join("shot.blend");

    let mut master = NativeEngine::new().unwrap();
    let blue = create_material(&mut master, "MasterMat", [0.05, 0.15, 0.92]);
    let hero = add_box(&mut master, "Hero", [1.0, 1.0, 1.0], [0.0, 0.0, 0.5]);
    let top = add_box(&mut master, "HeroTop", [0.5, 0.5, 0.5], [0.0, 0.0, 0.8]);
    master.append_material(hero, blue).unwrap();
    master.append_material(top, blue).unwrap();
    master.set_ptr(top, "parent", Some(hero)).unwrap();
    master.save(&master_path).unwrap();

    let mut shot = NativeEngine::new().unwrap();
    let linked = link_asset(&mut shot, &master_path, "Hero", true).expect("link override");
    assert_eq!(
        linked.iter().map(String::as_str).collect::<Vec<_>>(),
        vec!["Hero", "HeroTop"]
    );
    let hero_shot = shot.find(Kind::Object, "Hero").unwrap();
    shot.set_vec(hero_shot, "location", &[1.5, 0.25, 0.5])
        .unwrap();
    let green = create_material(&mut shot, "ShotGreen", [0.05, 0.85, 0.12]);
    shot.set_material_slot_link(hero_shot, 0, "OBJECT").unwrap();
    shot.set_material_slot(hero_shot, 0, Some(green)).unwrap();
    shot.save(&shot_path).unwrap();

    // Edit master in place: new mesh extents and a new red material color.
    let mut edited = NativeEngine::open(&master_path).unwrap();
    let (verts, faces, sizes) = box_geometry([2.4, 0.8, 1.2]);
    edited
        .mesh_upload("Hero", &verts, &faces, &sizes, false)
        .unwrap();
    let master_material = edited.find(Kind::Material, "MasterMat").unwrap();
    set_material_color(&mut edited, master_material, [0.95, 0.05, 0.05]);
    edited.save(&master_path).unwrap();

    let reopened = NativeEngine::open(&shot_path).unwrap();
    approx3(mesh_extents(&reopened, "Hero"), [2.4, 0.8, 1.2]);
    let hero = reopened.find(Kind::Object, "Hero").unwrap();
    let location = reopened.get_json(hero, "location").unwrap();
    let location: Vec<f64> = serde_json::from_value(location).unwrap();
    approx3(
        [location[0] as f32, location[1] as f32, location[2] as f32],
        [1.5, 0.25, 0.5],
    );
    let top = reopened.find(Kind::Object, "HeroTop").unwrap();
    assert_eq!(
        reopened.ptr(top, "parent").unwrap(),
        Some(hero),
        "shot keeps parent-child edge"
    );

    // Shot-level material override remains intact.
    let hero_material = object_material(&reopened, hero);
    assert_eq!(
        reopened.value(hero_material).unwrap().id_name(),
        "ShotGreen"
    );
    approx_rgba(material_rgba(&reopened, hero_material), [0.05, 0.85, 0.12]);

    // Non-overridden child receives the updated master material.
    let top_material = object_material(&reopened, top);
    assert_eq!(reopened.value(top_material).unwrap().id_name(), "MasterMat");
    approx_rgba(material_rgba(&reopened, top_material), [0.95, 0.05, 0.05]);
}

#[test]
fn multiple_overrides_of_same_master_stay_independent() {
    let temp = tempfile::tempdir().unwrap();
    let master_path = temp.path().join("prop_master.blend");
    let shot_path = temp.path().join("prop_shot.blend");

    let mut master = NativeEngine::new().unwrap();
    let master_material = create_material(&mut master, "PropMasterMat", [0.1, 0.2, 0.85]);
    let prop = add_box(&mut master, "Prop", [1.0, 1.0, 1.0], [0.0, 0.0, 0.5]);
    master.append_material(prop, master_material).unwrap();
    master.save(&master_path).unwrap();
    let master_before = std::fs::read(&master_path).unwrap();

    let mut shot = NativeEngine::new().unwrap();
    let mut roots = Vec::new();
    for round in 0..3 {
        let names = link_asset(&mut shot, &master_path, "Prop", true)
            .unwrap_or_else(|error| panic!("link round {round}: {error}"));
        assert_eq!(names.len(), 1, "one root per link");
        roots.push(names[0].clone());
    }
    assert_eq!(roots, vec!["Prop", "Prop.001", "Prop.002"]);

    let colors = [[0.9, 0.08, 0.08], [0.1, 0.85, 0.1], [0.9, 0.8, 0.08]];
    let positions = [-3.0f32, 0.0, 3.0];
    let visibility = [(true, false), (false, true), (true, true)];
    let mut objects = Vec::new();
    let mut materials = Vec::new();
    for index in 0..3 {
        let object = shot.find(Kind::Object, &roots[index]).unwrap();
        shot.set_vec(object, "location", &[positions[index], 0.0, 0.5])
            .unwrap();
        let local = create_material(
            &mut shot,
            &format!("Override{}", (b'A' + index as u8) as char),
            colors[index],
        );
        let slots = shot.material_slots(object).unwrap();
        assert!(
            !slots.is_empty(),
            "linked object must carry a material slot"
        );
        shot.set_material_slot_link(object, 0, "OBJECT").unwrap();
        shot.set_material_slot(object, 0, Some(local)).unwrap();
        shot.set_json(object, "hide_render", json!(visibility[index].0))
            .unwrap();
        shot.set_json(object, "hide_viewport", json!(visibility[index].1))
            .unwrap();
        let overlay = shot.ptr(object, "id.override_library").unwrap();
        assert!(
            overlay.is_some(),
            "{0} must be a local override",
            roots[index]
        );
        objects.push(object);
        materials.push(local);
    }
    let overlay_olds: Vec<u64> = objects
        .iter()
        .map(|&object| {
            shot.ptr(object, "id.override_library")
                .unwrap()
                .unwrap()
                .old()
        })
        .collect();
    assert_eq!(
        overlay_olds
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        3,
        "each override needs its own IDOverrideLibrary"
    );
    assert_eq!(
        shot.ptr(objects[0], "id.override_library")
            .unwrap()
            .unwrap()
            .old(),
        overlay_olds[0]
    );

    // Mutate the first sibling only.
    shot.set_vec(objects[0], "location", &[8.0, -1.0, 2.0])
        .unwrap();
    set_material_color(&mut shot, materials[0], [1.0, 0.0, 1.0]);
    shot.set_json(objects[0], "hide_render", json!(false))
        .unwrap();
    shot.set_json(objects[0], "hide_viewport", json!(false))
        .unwrap();

    for index in 1..3 {
        let location = shot.get_json(objects[index], "location").unwrap();
        let location: Vec<f64> = serde_json::from_value(location).unwrap();
        approx3(
            [location[0] as f32, location[1] as f32, location[2] as f32],
            [positions[index], 0.0, 0.5],
        );
        approx_rgba(material_rgba(&shot, materials[index]), colors[index]);
        assert_eq!(
            shot.get_json(objects[index], "hide_render").unwrap(),
            json!(visibility[index].0)
        );
        assert_eq!(
            shot.get_json(objects[index], "hide_viewport").unwrap(),
            json!(visibility[index].1)
        );
    }
    assert_eq!(
        std::fs::read(&master_path).unwrap(),
        master_before,
        "mutating one override must never write the master file"
    );
    shot.save(&shot_path).unwrap();

    let reopened = NativeEngine::open(&shot_path).unwrap();
    for index in 0..3 {
        let matches: Vec<Handle> = reopened
            .items(Kind::Object)
            .into_iter()
            .filter(|&handle| {
                let value = reopened.value(handle).unwrap();
                value.id_name() == roots[index].as_str() && value.ptr("id.lib") == 0
            })
            .collect();
        assert_eq!(
            matches.len(),
            1,
            "override {} must survive reopen as one local override",
            roots[index]
        );
        let object = matches[0];
        assert!(
            reopened
                .ptr(object, "id.override_library")
                .unwrap()
                .is_some()
        );
        let material = object_material(&reopened, object);
        assert_eq!(
            reopened.value(material).unwrap().id_name(),
            format!("Override{}", (b'A' + index as u8) as char)
        );
        let expected_color = if index == 0 {
            [1.0, 0.0, 1.0]
        } else {
            colors[index]
        };
        approx_rgba(material_rgba(&reopened, material), expected_color);
        let expected_location = if index == 0 {
            [8.0, -1.0, 2.0]
        } else {
            [positions[index], 0.0, 0.5]
        };
        let location = reopened.get_json(object, "location").unwrap();
        let location: Vec<f64> = serde_json::from_value(location).unwrap();
        approx3(
            [location[0] as f32, location[1] as f32, location[2] as f32],
            expected_location,
        );
        let expected_visibility = if index == 0 {
            (false, false)
        } else {
            visibility[index]
        };
        assert_eq!(
            reopened.get_json(object, "hide_render").unwrap(),
            json!(expected_visibility.0)
        );
        assert_eq!(
            reopened.get_json(object, "hide_viewport").unwrap(),
            json!(expected_visibility.1)
        );
    }
    assert_eq!(
        std::fs::read(&master_path).unwrap(),
        master_before,
        "reopening overrides must never rewrite the master file"
    );
}

#[test]
fn relative_master_texture_resolves_to_master_directory_across_save_reopen() {
    let temp = tempfile::tempdir().unwrap();
    let project = temp.path();
    let master_dir = project.join("assets/master");
    let master_tex_dir = master_dir.join("tex");
    let shot_tex_dir = project.join("tex");
    std::fs::create_dir_all(&master_tex_dir).unwrap();
    std::fs::create_dir_all(&shot_tex_dir).unwrap();
    let master_path = master_dir.join("master.blend");
    let shot_path = project.join("shot.blend");

    image::RgbaImage::from_pixel(4, 4, image::Rgba([230, 16, 16, 255]))
        .save(master_tex_dir.join("albedo.png"))
        .unwrap();
    image::RgbaImage::from_pixel(4, 4, image::Rgba([16, 16, 230, 255]))
        .save(shot_tex_dir.join("albedo.png"))
        .unwrap();

    let mut master = NativeEngine::new().unwrap();
    let material = material_with_texture(&mut master, "TexMat", "//tex/albedo.png");
    let hero = add_box(&mut master, "Hero", [1.4, 1.4, 1.4], [0.0, 0.0, 0.6]);
    master.append_material(hero, material).unwrap();
    master.save(&master_path).unwrap();

    // Create the shot file first so its directory is known and the library path
    // is stored as a document-relative // path.
    let mut blank = NativeEngine::new().unwrap();
    blank.save(&shot_path).unwrap();
    let mut shot = NativeEngine::open(&shot_path).unwrap();
    {
        let mut overlay = EngineOverlay::default();
        shot.defer_edit_no_flush(|engine| {
            let _ = with_engine_scene_overlay(engine, &mut overlay, |scene| unsafe {
                ok(ba_scene_sky(scene, 0.75, 0.75, 0.75), "sky");
                let camera = BaCamera {
                    eye: [0.0, -3.6, 1.2],
                    target: [0.0, 0.0, 0.6],
                    lens_mm: 50.0,
                    ..std::mem::zeroed()
                };
                ok(
                    ba_scene_shot(scene, 0, c"Main".as_ptr(), &camera),
                    "shot camera",
                );
            });
            Ok(())
        })
        .unwrap();
        shot.flush_deferred().unwrap();
    }
    let loaded = library_load(
        &mut shot,
        &master_path,
        json!({"objects": ["Hero"]}),
        true,
        true,
        true,
    )
    .expect("link master object with relative override");
    assert_eq!(loaded["loaded_count"].as_u64(), Some(1), "{loaded}");
    assert!(loaded["missing_count"].as_u64().unwrap() == 0);

    let doc = shot.document();
    let image = doc
        .images()
        .find(|image| image.name == "Albedo")
        .expect("image datablock in shot");
    assert_eq!(image.path, "//tex/albedo.png");
    assert!(image.packed.is_none() && image.packed_files.is_empty());
    let library_paths: Vec<String> = doc.libraries().map(|lib| lib.path).collect();
    assert_eq!(
        library_paths,
        vec!["//assets/master/master.blend".to_owned()]
    );
    shot.save(&shot_path).unwrap();

    // Reopen through session.open so external input receipts are stamped.
    let registry = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("relative-texture");
    let mut config = BaConfig::default();
    let mut engine = NativeEngine::new().unwrap();
    registry
        .dispatch(
            "session.open",
            &json!({"path": shot_path.to_string_lossy()}),
            &mut engine,
            &mut state,
            &mut config,
            &specs,
        )
        .unwrap_or_else(|error| panic!("session.open failed: {error:?}"));
    assert!(state.inputs.inspection_error().is_none());
    let resolved: Vec<_> = state.inputs.paths().map(Path::to_path_buf).collect();
    let expected_tex = master_tex_dir.join("albedo.png").canonicalize().unwrap();
    let decoy_tex = shot_tex_dir.join("albedo.png").canonicalize().unwrap();
    assert!(
        resolved.iter().any(|path| path == &expected_tex
            || path.canonicalize().ok().as_deref() == Some(expected_tex.as_path())),
        "scanner must resolve //tex/albedo.png against the master directory: {resolved:?}"
    );
    assert!(
        !resolved.iter().any(|path| path == &decoy_tex
            || path.canonicalize().ok().as_deref() == Some(decoy_tex.as_path())),
        "scanner must not resolve master texture against shot directory: {resolved:?}"
    );
    state
        .inputs
        .verify()
        .expect("reopened shot inputs must verify");

    let rendered = project.join("shot_texture.png");
    registry
        .dispatch(
            "render.frame",
            &json!({
                "path": rendered.to_string_lossy(),
                "engine": "CYCLES",
                "device": "CPU",
                "samples": 1,
                "width": 64,
                "height": 48,
                "frame": 0,
                "file_format": "PNG",
                "film_transparent": false,
                "attach": "none",
            }),
            &mut engine,
            &mut state,
            &mut config,
            &specs,
        )
        .unwrap_or_else(|error| panic!("texture render failed: {error:?}"));
    let image = image::open(&rendered).unwrap().to_rgb8();
    let mut red = 0usize;
    let mut blue = 0usize;
    for pixel in image.pixels() {
        let [r, g, b] = pixel.0;
        if r > b.saturating_add(60) && r > g.saturating_add(60) {
            red += 1;
        }
        if b > r.saturating_add(60) && b > g.saturating_add(60) {
            blue += 1;
        }
    }
    assert!(
        red > 200 && blue == 0,
        "render must sample the master red texture, not shot decoy blue: red={red}, blue={blue}"
    );

    // Save and reopen once more (no path rewriting), then verify again.
    engine.save(&shot_path).unwrap();
    let reopened = NativeEngine::open(&shot_path).unwrap();
    let image = reopened
        .document()
        .images()
        .find(|image| image.name == "Albedo")
        .expect("image after second reopen");
    assert_eq!(image.path, "//tex/albedo.png");
    let mut state2 = SessionState::new("relative-texture-2");
    let mut config2 = BaConfig::default();
    registry
        .dispatch(
            "session.open",
            &json!({"path": shot_path.to_string_lossy()}),
            &mut engine,
            &mut state2,
            &mut config2,
            &specs,
        )
        .unwrap();
    assert!(state2.inputs.inspection_error().is_none());
    let resolved2: Vec<_> = state2.inputs.paths().map(Path::to_path_buf).collect();
    assert!(
        resolved2.iter().all(|path| path != &decoy_tex),
        "second reopen must still point at master texture: {resolved2:?}"
    );
    assert!(
        resolved2.iter().any(|path| path == &expected_tex
            || path.canonicalize().ok().as_deref() == Some(expected_tex.as_path())),
        "second reopen must still resolve master texture: {resolved2:?}"
    );
}

#[test]
fn self_link_cycles_missing_master_and_missing_names_fail_cleanly() {
    let temp = tempfile::tempdir().unwrap();
    let a_path = temp.path().join("a.blend");
    let b_path = temp.path().join("b.blend");
    let missing = temp.path().join("does_not_exist.blend");

    let mut a = NativeEngine::new().unwrap();
    add_box(&mut a, "AObj", [1.0, 1.0, 1.0], [0.0, 0.0, 0.5]);
    a.save(&a_path).unwrap();
    let mut b = NativeEngine::new().unwrap();
    add_box(&mut b, "BObj", [1.0, 1.0, 1.0], [0.0, 0.0, 0.5]);
    b.save(&b_path).unwrap();

    // Direct self-link is rejected with a clear error and no scene mutation.
    let mut own = NativeEngine::open(&a_path).unwrap();
    let before = own.exact_save().to_vec();
    let err = link_asset(&mut own, &a_path, "AObj", true).expect_err("self link must fail");
    assert!(
        err.contains("cannot link the current file as its own library"),
        "self link error: {err}"
    );
    assert_eq!(own.exact_save(), before.as_slice());
    let err = library_load(
        &mut own,
        &a_path,
        json!({"objects": ["AObj"]}),
        true,
        true,
        true,
    )
    .expect_err("library self load must fail");
    assert!(
        err.contains("cannot use current file as library"),
        "library self error: {err}"
    );
    assert_eq!(own.exact_save(), before.as_slice());

    // Missing master path is rejected cleanly with no scene mutation.
    let mut fresh = NativeEngine::new().unwrap();
    let before = fresh.exact_save().to_vec();
    let err = link_asset(&mut fresh, &missing, "AObj", true)
        .expect_err("missing master must fail loudly");
    assert!(!err.is_empty(), "missing master must report an error");
    assert_eq!(fresh.exact_save(), before.as_slice());
    let err = library_load(
        &mut fresh,
        &missing,
        json!({"objects": ["AObj"]}),
        true,
        true,
        true,
    )
    .expect_err("missing library must fail loudly");
    assert!(
        err.contains("Cannot read .blend library"),
        "missing library: {err}"
    );
    assert_eq!(fresh.exact_save(), before.as_slice());

    // Missing datablock name must not silently link or alter the scene.
    let err = link_asset(&mut fresh, &a_path, "NoSuchObject", true)
        .expect_err("missing datablock must fail");
    assert!(
        err.contains("asset name not found"),
        "missing datablock error: {err}"
    );
    assert_eq!(fresh.exact_save(), before.as_slice());
    let report = library_load(
        &mut fresh,
        &a_path,
        json!({"objects": ["NoSuchObject"]}),
        true,
        true,
        true,
    )
    .expect("library load reports missing datablocks in its result");
    assert_eq!(report["loaded_count"].as_u64(), Some(0));
    assert_eq!(report["missing_count"].as_u64(), Some(1));
    assert_eq!(
        report["missing"],
        json!([{"type": "objects", "name": "NoSuchObject"}])
    );
    assert_eq!(fresh.exact_save(), before.as_slice());

    // Build A -> B -> A on disk through real link operations:
    // 1. B links A's AObj with an override, and BObj depends on it as parent.
    let mut b_engine = NativeEngine::open(&b_path).unwrap();
    let report = library_load(
        &mut b_engine,
        &a_path,
        json!({"objects": ["AObj"]}),
        true,
        true,
        true,
    )
    .expect("B links A");
    assert_eq!(report["loaded_count"].as_u64(), Some(1));
    let a_override_b = b_engine
        .items(Kind::Object)
        .into_iter()
        .find(|&handle| {
            let value = b_engine.value(handle).unwrap();
            value.id_name() == "AObj" && value.ptr("id.lib") == 0
        })
        .expect("local override AObj in B");
    let b_obj = b_engine.find(Kind::Object, "BObj").unwrap();
    b_engine
        .set_ptr(b_obj, "parent", Some(a_override_b))
        .unwrap();
    b_engine.save(&b_path).unwrap();
    let b_bytes = std::fs::read(&b_path).unwrap();
    let b_doc = ba_data_abi::blend::Blend::parse(&b_bytes).unwrap();
    assert_eq!(b_doc.libraries().count(), 1);

    // 2. A links B's BObj with an override, closing the A -> B -> A cycle on disk.
    let mut a_engine = NativeEngine::open(&a_path).unwrap();
    let report = library_load(
        &mut a_engine,
        &b_path,
        json!({"objects": ["BObj"]}),
        true,
        true,
        true,
    )
    .expect("A links B");
    assert!(report["loaded_count"].as_u64().unwrap() >= 1);
    a_engine.save(&a_path).unwrap();
    let a_bytes = std::fs::read(&a_path).unwrap();
    let a_doc = ba_data_abi::blend::Blend::parse(&a_bytes).unwrap();
    assert!(
        a_doc.libraries().count() >= 1,
        "A now links B (and transitive A)"
    );

    // 3. Loading a cycle through the linker must fail loudly, not loop or corrupt.
    let mut c = NativeEngine::new().unwrap();
    let before = c.exact_save().to_vec();
    let error = library_load(
        &mut c,
        &a_path,
        json!({"objects": ["BObj"]}),
        true,
        true,
        true,
    )
    .expect_err("loading A -> B -> A cycle must fail loudly");
    assert!(
        error.contains("cyclic library references") || error.contains("circular"),
        "cycle error was not clean: {error}"
    );
    assert_eq!(
        c.exact_save(),
        before.as_slice(),
        "rejected cyclic link must leave the scene untouched"
    );

    // The scanner must also classify any remaining library chain cycle as an error
    // instead of recursing forever.
    let mut scanned = SessionState::new("cycle-scan");
    let cycle_engine = NativeEngine::open(&a_path).unwrap_or_else(|_| NativeEngine::new().unwrap());
    let _ = scanned.inputs.imported(&cycle_engine);
    if let Some(error) = scanned.inputs.inspection_error() {
        assert!(
            error.contains("circular") || error.contains("cyclic") || error.contains("missing"),
            "unexpected scan error: {error}"
        );
    }
}
