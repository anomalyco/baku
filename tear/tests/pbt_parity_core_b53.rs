//! Core post-libbaku Blender 5.3 parity property tests:
//! - ID user counts (`id.us`) under create / link / unlink / `copy_id` / `remove` / `remove_unlinking`
//! - Euler (all 6 orders), Quaternion, and `matrix_parent_inverse` transform invariants
//! - Principled BSDF & Cycles light / camera / color-management Blender 5.3 defaults
//! - Blender 5.3 slotted actions & keyframe interpolation across frames and save/reload
//! - `session.save` `//` relative path remap & `use_autopack` round-trip

use ba_commands::{HandlerRegistry, SessionState};
use ba_core::blend_bridge::extract_color_settings;
use ba_core::dom::{Handle, Kind, NativeEngine, mesh::MeshGeometry};
use ba_core::engine_abi::BaConfig;
use ba_commands::spec_abi::SpecRegistry;
use glam::{DMat4, DQuat, DVec3, EulerRot};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs;
use tear_pbt::prelude::*;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn f64_range(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        lo + (hi - lo) * u
    }
    fn usize_range(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next_u64() as usize) % (hi - lo + 1)
    }
}

fn id_us(engine: &NativeEngine, h: Handle) -> i64 {
    // Blender 5.3 writes id.us = 0 on disk and recomputes live refcounts (ID.users).
    engine.get_json(h, "users").unwrap().as_i64().unwrap()
}

fn tri_mesh() -> MeshGeometry {
    MeshGeometry {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        edges: Vec::new(),
        face_offsets: vec![0, 3],
        corner_verts: vec![0, 1, 2],
        uvs: Vec::new(),
        material_indices: Vec::new(),
        sharp_face: Vec::new(),
        sharp_edge: Vec::new(),
    }
}

fn read_mat4_col_major(v: &Value) -> DMat4 {
    let arr = v.as_array().expect("matrix_world array");
    assert_eq!(arr.len(), 16, "expected 16 column-major floats");
    let cols: [f64; 16] = std::array::from_fn(|i| arr[i].as_f64().unwrap());
    DMat4::from_cols_array(&cols)
}

fn assert_mat4_close(actual: DMat4, expected: DMat4, tol: f64, label: &str) {
    let a = actual.to_cols_array();
    let e = expected.to_cols_array();
    for i in 0..16 {
        assert!(
            (a[i] - e[i]).abs() <= tol,
            "{label}: entry {i} mismatch: actual={actual:?} expected={expected:?}"
        );
    }
}

#[tear_pbt::test]
fn p_core_1_id_user_counts_create_link_unlink_copy_remove() {
    property(r#gen::u64_range(1..=10_000), |_cx, seed| {
        let mut rng = Rng::new(seed);
        let mut engine = NativeEngine::new().unwrap();
        let scene = engine.active_scene().unwrap();
        let master = engine.ptr(scene, "master_collection").unwrap().unwrap();

        // Newly created unreferenced Mesh & Material start at id.us == 0.
        let mesh = engine.create(Kind::Mesh, "SharedMesh").unwrap();
        engine.mesh_replace(mesh, &tri_mesh()).unwrap();
        prop_assert_eq!(id_us(&engine, mesh), 0);

        let mat = engine.create(Kind::Material, "SharedMat").unwrap();
        prop_assert_eq!(id_us(&engine, mat), 0);
        engine.append_material(mesh, mat).unwrap();
        prop_assert_eq!(id_us(&engine, mat), 1);

        // Create k objects sharing `mesh`, each linked into master collection (id.us == 1).
        let k = rng.usize_range(2, 6);
        let mut objs = Vec::with_capacity(k);
        for i in 0..k {
            let ob = engine
                .create_object(&format!("Obj_{i}"), Some(mesh))
                .unwrap();
            prop_assert_eq!(id_us(&engine, ob), 1);
            objs.push(ob);
        }
        prop_assert_eq!(id_us(&engine, mesh), k as i64);

        // Link/unlink into an extra child collection increments/decrements object id.us.
        let col = engine.create(Kind::Collection, "Extra").unwrap();
        prop_assert_eq!(id_us(&engine, col), 0);
        engine.link_child(master, col).unwrap();
        prop_assert_eq!(id_us(&engine, col), 1);
        engine.link_object(col, objs[0]).unwrap();
        prop_assert_eq!(id_us(&engine, objs[0]), 2);
        engine.unlink_object(col, objs[0]).unwrap();
        prop_assert_eq!(id_us(&engine, objs[0]), 1);

        // copy_id of an object creates an unlinked copy (id.us == 0) that adds a user to `mesh`.
        let copy = engine.copy_id(objs[0]).unwrap();
        prop_assert_eq!(id_us(&engine, copy), 0);
        prop_assert_eq!(id_us(&engine, mesh), (k + 1) as i64);

        // Removing an unlinked copy drops mesh's user count back to k.
        engine.remove(copy).unwrap();
        prop_assert_eq!(id_us(&engine, mesh), k as i64);

        // remove_unlinking of the material clears the mesh slot without leaving dangling pointers.
        engine.remove_unlinking(mat).unwrap();
        prop_assert!(engine.find(Kind::Material, "SharedMat").is_err());
        let slots = engine.material_slots(mesh).unwrap();
        prop_assert!(slots.iter().all(Option::is_none), "dangling slot: {slots:?}");

        // remove_unlinking every object brings mesh id.us cleanly back to 0.
        for (idx, ob) in objs.into_iter().enumerate() {
            engine.remove_unlinking(ob).unwrap();
            prop_assert_eq!(id_us(&engine, mesh), (k - 1 - idx) as i64);
        }
        engine.remove(mesh).unwrap();
        prop_assert!(engine.find(Kind::Mesh, "SharedMesh").is_err());
    })
    .property_id("P-CORE-1")
    .seed(0x0519_0001)
    .runs(20)
    .check();
}

#[tear_pbt::test]
fn p_core_2_euler_quaternion_and_parent_inverse_transforms() {
    // Blender's extrinsic Euler order "XYZ" equals intrinsic ZYX: R = Rz(z) * Ry(y) * Rx(x).
    type EulerFn = fn(f64, f64, f64) -> DQuat;
    let orders: [(&str, EulerFn); 6] = [
        ("XYZ", |x, y, z| DQuat::from_euler(EulerRot::ZYX, z, y, x)),
        ("XZY", |x, y, z| DQuat::from_euler(EulerRot::YZX, y, z, x)),
        ("YXZ", |x, y, z| DQuat::from_euler(EulerRot::ZXY, z, x, y)),
        ("YZX", |x, y, z| DQuat::from_euler(EulerRot::XZY, x, z, y)),
        ("ZXY", |x, y, z| DQuat::from_euler(EulerRot::YXZ, y, x, z)),
        ("ZYX", |x, y, z| DQuat::from_euler(EulerRot::XYZ, x, y, z)),
    ];

    property(r#gen::u64_range(1..=10_000), |_cx, seed| {
        let mut rng = Rng::new(seed);
        let mut engine = NativeEngine::new().unwrap();

        let (order_name, make_quat) = orders[rng.usize_range(0, 5)];
        let p_loc = DVec3::new(
            rng.f64_range(-5.0, 5.0),
            rng.f64_range(-5.0, 5.0),
            rng.f64_range(-5.0, 5.0),
        );
        let p_rot = [
            rng.f64_range(-2.0, 2.0),
            rng.f64_range(-2.0, 2.0),
            rng.f64_range(-2.0, 2.0),
        ];
        let p_scale = DVec3::new(
            rng.f64_range(0.5, 2.5),
            rng.f64_range(0.5, 2.5),
            rng.f64_range(0.5, 2.5),
        );

        let parent = engine.create_object("Parent", None).unwrap();
        engine
            .set_json(parent, "rotation_mode", json!(order_name))
            .unwrap();
        engine
            .set_vec(
                parent,
                "location",
                &[p_loc.x as f32, p_loc.y as f32, p_loc.z as f32],
            )
            .unwrap();
        engine
            .set_vec(
                parent,
                "rotation_euler",
                &[p_rot[0] as f32, p_rot[1] as f32, p_rot[2] as f32],
            )
            .unwrap();
        engine
            .set_vec(
                parent,
                "scale",
                &[p_scale.x as f32, p_scale.y as f32, p_scale.z as f32],
            )
            .unwrap();

        // Child using QUATERNION rotation mode (Blender stores [w, x, y, z]).
        let c_loc = DVec3::new(
            rng.f64_range(-3.0, 3.0),
            rng.f64_range(-3.0, 3.0),
            rng.f64_range(-3.0, 3.0),
        );
        let c_quat = DQuat::from_xyzw(
            rng.f64_range(-1.0, 1.0),
            rng.f64_range(-1.0, 1.0),
            rng.f64_range(-1.0, 1.0),
            rng.f64_range(0.2, 1.0),
        )
        .normalize();
        let c_scale = DVec3::new(
            rng.f64_range(0.5, 2.0),
            rng.f64_range(0.5, 2.0),
            rng.f64_range(0.5, 2.0),
        );

        let child = engine.create_object("Child", None).unwrap();
        engine
            .set_json(child, "rotation_mode", json!("QUATERNION"))
            .unwrap();
        engine
            .set_vec(
                child,
                "location",
                &[c_loc.x as f32, c_loc.y as f32, c_loc.z as f32],
            )
            .unwrap();
        engine
            .set_vec(
                child,
                "rotation_quaternion",
                &[
                    c_quat.w as f32,
                    c_quat.x as f32,
                    c_quat.y as f32,
                    c_quat.z as f32,
                ],
            )
            .unwrap();
        engine
            .set_vec(
                child,
                "scale",
                &[c_scale.x as f32, c_scale.y as f32, c_scale.z as f32],
            )
            .unwrap();
        engine.set_ptr(child, "parent", Some(parent)).unwrap();

        let exp_parent = DMat4::from_scale_rotation_translation(
            p_scale,
            make_quat(p_rot[0], p_rot[1], p_rot[2]),
            p_loc,
        );
        let exp_local = DMat4::from_scale_rotation_translation(c_scale, c_quat, c_loc);

        // Set matrix_parent_inverse = exp_parent^-1 (Blender's "Set Parent (Keep Transform)").
        let pinv = exp_parent.inverse();
        let pinv_cols: Vec<f64> = pinv.to_cols_array().to_vec();
        engine
            .set_json(child, "matrix_parent_inverse", json!(pinv_cols))
            .unwrap();
        engine.flush_deferred().unwrap();

        let got_parent = read_mat4_col_major(&engine.get_json(parent, "matrix_world").unwrap());
        assert_mat4_close(got_parent, exp_parent, 1e-4, &format!("parent {order_name}"));

        // With parentinv = M_parent^-1, M_child_world == M_child_local!
        let got_child = read_mat4_col_major(&engine.get_json(child, "matrix_world").unwrap());
        assert_mat4_close(got_child, exp_local, 5e-4, &format!("child keep-xform {order_name}"));

        // Reset parentinv to identity -> M_child_world == M_parent * M_child_local.
        let ident = json!(DMat4::IDENTITY.to_cols_array().to_vec());
        engine
            .set_json(child, "matrix_parent_inverse", ident)
            .unwrap();
        engine.flush_deferred().unwrap();
        let got_child2 = read_mat4_col_major(&engine.get_json(child, "matrix_world").unwrap());
        assert_mat4_close(
            got_child2,
            exp_parent * exp_local,
            5e-4,
            &format!("child composed {order_name}"),
        );
    })
    .property_id("P-CORE-2")
    .seed(0x0519_0002)
    .runs(30)
    .check();
}

#[test]
fn p_core_3_blender53_defaults_principled_light_camera_color_management() {
    let mut engine = NativeEngine::new().unwrap();

    // Color management defaults (Blender 5.3: sRGB / AgX / None / exposure 0 / gamma 1).
    let cm = extract_color_settings(engine.document());
    assert_eq!(cm.display, "sRGB");
    assert_eq!(cm.view, "AgX");
    assert_eq!(cm.look, "None");
    assert!((cm.exposure - 0.0).abs() < 1e-6);
    assert!((cm.gamma - 1.0).abs() < 1e-6);
    assert!(!cm.use_curve_mapping);
    assert!(!cm.use_white_balance);
    assert!((cm.white_balance_temperature - 6500.0).abs() < 1e-3);
    assert!((cm.white_balance_tint - 10.0).abs() < 1e-3);

    // Principled BSDF defaults.
    let mat = engine.create(Kind::Material, "DefaultMat").unwrap();
    engine.enable_nodes(mat).unwrap();
    let tree = engine.node_tree(mat).unwrap().unwrap();
    let bsdf = engine.find_node(tree, "Principled BSDF").unwrap();
    let sock_f = |name: &str| -> f64 {
        let s = engine.find_socket(bsdf, name).unwrap();
        engine.get_json(s, "default_value").unwrap().as_f64().unwrap()
    };
    assert!((sock_f("Metallic") - 0.0).abs() < 1e-5);
    assert!((sock_f("Roughness") - 0.5).abs() < 1e-5);
    assert!((sock_f("IOR") - 1.5).abs() < 1e-5);
    assert!((sock_f("Alpha") - 1.0).abs() < 1e-5);

    // Light defaults + use_shadow toggle (PR #519).
    let light = engine.create(Kind::Light, "DefaultLight").unwrap();
    assert_eq!(engine.get_json(light, "use_shadow").unwrap(), json!(true));
    engine.set_json(light, "use_shadow", json!(false)).unwrap();
    assert_eq!(engine.get_json(light, "use_shadow").unwrap(), json!(false));
    let lcol = engine.get_json(light, "color").unwrap();
    let lcol = lcol.as_array().unwrap();
    assert_eq!(lcol.len(), 3);
    for c in lcol {
        assert!((c.as_f64().unwrap() - 1.0).abs() < 1e-5);
    }

    // Camera DNA defaults (DNA_camera_defaults.h: 50mm lens, 36x24mm sensor, clip 0.1..100, ortho_scale 6).
    let cam = engine.create(Kind::Camera, "DefaultCam").unwrap();
    assert!((engine.get_json(cam, "lens").unwrap().as_f64().unwrap() - 50.0).abs() < 1e-4);
    assert!((engine.get_json(cam, "sensor_width").unwrap().as_f64().unwrap() - 36.0).abs() < 1e-4);
    assert!((engine.get_json(cam, "sensor_height").unwrap().as_f64().unwrap() - 24.0).abs() < 1e-4);
    assert!((engine.get_json(cam, "clip_start").unwrap().as_f64().unwrap() - 0.1).abs() < 1e-4);
    assert!((engine.get_json(cam, "clip_end").unwrap().as_f64().unwrap() - 100.0).abs() < 1e-4);
    assert!((engine.get_json(cam, "ortho_scale").unwrap().as_f64().unwrap() - 6.0).abs() < 1e-4);
}

#[tear_pbt::test]
fn p_core_4_slotted_actions_and_keyframe_interpolation_roundtrip() {
    property(r#gen::u64_range(1..=10_000), |_cx, seed| {
        let mut rng = Rng::new(seed);
        let x0 = rng.f64_range(-10.0, 10.0);
        let x1 = rng.f64_range(-10.0, 10.0);
        let y0 = rng.f64_range(-10.0, 10.0);
        let y1 = rng.f64_range(-10.0, 10.0);

        let mut engine = NativeEngine::new().unwrap();
        let a = engine.create_object("A", None).unwrap();
        let b = engine.create_object("B", None).unwrap();

        engine.set_vec(a, "location", &[x0 as f32, 0.0, 0.0]).unwrap();
        engine.keyframe_insert(a, "location", 0, Some(1.0)).unwrap();
        engine.set_vec(a, "location", &[x1 as f32, 0.0, 0.0]).unwrap();
        engine.keyframe_insert(a, "location", 0, Some(11.0)).unwrap();

        engine.set_vec(b, "location", &[0.0, y0 as f32, 0.0]).unwrap();
        engine.keyframe_insert(b, "location", 1, Some(1.0)).unwrap();
        engine.set_vec(b, "location", &[0.0, y1 as f32, 0.0]).unwrap();
        engine.keyframe_insert(b, "location", 1, Some(11.0)).unwrap();

        // Set A's F-curve to LINEAR (ipo=1) and B's to CONSTANT (ipo=0).
        for (owner, ipo) in [(a, 1i64), (b, 0i64)] {
            let (act, slot) = engine.bound_action(owner).unwrap().expect("bound action");
            prop_assert_ne!(slot, 0, "Blender 5.3 action must bind a non-zero slot handle");
            let av = engine.value(act).unwrap();
            let parsed = ba_data_abi::blend::rig::action(av).unwrap();
            let mut edits = engine.field_edits();
            for c in parsed.slot_fcurves(slot) {
                let cv = av.get(c.old).unwrap();
                for pt in cv.array("bezt") {
                    edits.int(pt.field("ipo").unwrap(), ipo).unwrap();
                }
            }
            engine.apply_fields(edits).unwrap();
        }

        // Save and reopen to verify Blender 5.3 slotted action persistence.
        let bytes = engine.exact_save().to_vec();
        let mut reopened = NativeEngine::from_bytes(&bytes).unwrap();
        let ra = reopened.find(Kind::Object, "A").unwrap();
        let rb = reopened.find(Kind::Object, "B").unwrap();

        // Midpoint frame 6: A is exact linear midpoint, B holds y0 (constant).
        reopened.frame_set(6).unwrap();
        let ma = read_mat4_col_major(&reopened.get_json(ra, "matrix_world").unwrap());
        let mb = read_mat4_col_major(&reopened.get_json(rb, "matrix_world").unwrap());
        let exp_mid = 0.5 * (x0 + x1);
        prop_assert!(
            (ma.w_axis.x - exp_mid).abs() < 1e-4,
            "linear midpoint: got {}, expected {exp_mid}",
            ma.w_axis.x
        );
        prop_assert!(
            (mb.w_axis.y - y0).abs() < 1e-4,
            "constant hold: got {}, expected {y0}",
            mb.w_axis.y
        );

        // Endpoint frame 11: both reach their final key.
        reopened.frame_set(11).unwrap();
        let ma11 = read_mat4_col_major(&reopened.get_json(ra, "matrix_world").unwrap());
        let mb11 = read_mat4_col_major(&reopened.get_json(rb, "matrix_world").unwrap());
        prop_assert!((ma11.w_axis.x - x1).abs() < 1e-4);
        prop_assert!((mb11.w_axis.y - y1).abs() < 1e-4);
    })
    .property_id("P-CORE-4")
    .seed(0x0519_0004)
    .runs(20)
    .check();
}

#[tear_pbt::test]
fn p_core_5_session_save_relative_remap_and_autopack_roundtrip() {
    property(r#gen::u64_range(1..=10_000), |_cx, seed| {
        let mut rng = Rng::new(seed);
        let tmp = tempfile::tempdir().unwrap();
        let dir_a = tmp.path().join("proj/shots/a");
        let dir_b = tmp.path().join("proj/archive/2026/b");
        let tex_dir = dir_a.join("textures");
        fs::create_dir_all(&tex_dir).unwrap();
        fs::create_dir_all(&dir_b).unwrap();

        let payload_len = rng.usize_range(32, 512);
        let payload: Vec<u8> = (0..payload_len)
            .map(|_| (rng.next_u64() & 0xff) as u8)
            .collect();
        let payload_sha: [u8; 32] = Sha256::digest(&payload).into();
        let tex_path = tex_dir.join("albedo.png");
        fs::write(&tex_path, &payload).unwrap();

        let reg = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut engine = NativeEngine::new().unwrap();
        let mut state = SessionState::new("pbt-save");
        let mut config = BaConfig::default();

        let path_a = dir_a.join("scene.blend");
        let path_b = dir_b.join("scene_moved.blend");
        reg.dispatch(
            "session.save",
            &json!({ "path": path_a }),
            &mut engine,
            &mut state,
            &mut config,
            &specs,
        )
        .unwrap();

        let img = engine.create(Kind::Image, "Albedo").unwrap();
        engine
            .set_image_filepath(img, "//textures/albedo.png")
            .unwrap();
        engine
            .set_json(img, "use_fake_user", json!(true))
            .unwrap();

        // Save-As to dir_b without autopack: `//` filepath must remap to resolve to the same file!
        reg.dispatch(
            "session.save",
            &json!({ "path": path_b }),
            &mut engine,
            &mut state,
            &mut config,
            &specs,
        )
        .unwrap();
        let reopened_b = NativeEngine::open(&path_b).unwrap();
        let img_b = reopened_b.find(Kind::Image, "Albedo").unwrap();
        let stored = reopened_b.image_filepath(img_b).unwrap();
        prop_assert!(stored.starts_with("//"), "expected // relative path, got {stored:?}");
        let resolved = ba_commands::expand_path(&stored, path_b.to_str().unwrap()).unwrap();
        prop_assert_eq!(
            fs::canonicalize(&resolved).unwrap(),
            fs::canonicalize(&tex_path).unwrap(),
            "remapped path {stored:?} did not resolve to original texture"
        );
        prop_assert!(reopened_b.image_packed_bytes(img_b).unwrap().is_none());

        // Enable autopack, save again, delete the external file, and verify exact SHA-256!
        engine.set_use_autopack(true).unwrap();
        prop_assert!(engine.use_autopack());
        reg.dispatch(
            "session.save",
            &json!({ "path": path_b }),
            &mut engine,
            &mut state,
            &mut config,
            &specs,
        )
        .unwrap();
        fs::remove_file(&tex_path).unwrap();

        let packed_eng = NativeEngine::open(&path_b).unwrap();
        prop_assert!(packed_eng.use_autopack());
        let packed_img = packed_eng.find(Kind::Image, "Albedo").unwrap();
        let packed_bytes = packed_eng
            .image_packed_bytes(packed_img)
            .unwrap()
            .expect("autopacked image bytes");
        let got_sha: [u8; 32] = Sha256::digest(&packed_bytes).into();
        prop_assert_eq!(got_sha, payload_sha);
    })
    .property_id("P-CORE-5")
    .seed(0x0519_0005)
    .runs(12)
    .check();
}
