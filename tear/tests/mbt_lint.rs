//! M-LINT-2: generated live-scene histories. Shrink the entire program,
//! including saves, policy changes and intervening observations.
#[path = "../src/lint/model.rs"]
mod model;
#[path = "support/scene.rs"]
mod scene;

use model::{ACTIONS, Action::*, START, State};
use scene::Scene;
use scene::shared_engine;
use serde_json::json;
use tear_pbt::prelude::*;

/// M-LINT-2. Every edit is observed both absolutely and relative to the
/// last durable save. Render at least once, including after the last edit.
#[tear_pbt::test(profile = "pr")]
fn live_history() {
    property(
        r#gen::vec(r#gen::constant_from(ACTIONS.to_vec()), 15),
        |cx, program| {
            for op in &program {
                cx.collect(format!("{op:?}"));
            }
            shared_engine(move |engine| {
                let dir = tempfile::tempdir().unwrap();
                let file = dir.path().join("base.json");
                let mut s = Scene::new(engine);
                s.js(START);
                let mut m = State::default();
                for (step, op) in [Add(false), UV(1), Save]
                    .into_iter()
                    .chain(program)
                    .chain([Render])
                    .enumerate()
                {
                    if let Some(js) = m.edit(op) {
                        s.js(&js);
                    }
                    if matches!(op, Save) {
                        s.ok("scene.lint", json!({"save_baseline":file,"top":0}));
                    }
                    if matches!(op, Render) {
                        let path = dir.path().join(format!("{step}.png"));
                        s.ok("render.frame", json!({"path":path}));
                        assert!(image::open(path).is_ok(), "M-LINT-2 render");
                    }
                    if step < 2 {
                        continue;
                    }
                    for query in [op, Static] {
                        let q = m.query(query, &file);
                        let out = s.ok("scene.lint", q.clone());
                        m.verify(&q, &out)
                            .unwrap_or_else(|e| panic!("M-LINT-2 step {step} {op:?}: {e}"));
                    }
                }
            });
        },
    )
    .example(vec![
        Add(true),
        Key(30),
        Allow,
        Card,
        Allow,
        Hidden,
        Bury,
        UV(2),
        Save,
        UV(3),
        Permute,
        Warning,
        TopZero,
        Render,
        Card,
    ])
    .example(vec![
        Move(0),
        UV(-1),
        Error,
        Warning,
        Save,
        UV(1),
        Bury,
        Bury,
        Hidden,
        Hidden,
        Add(false),
        Advisory,
        Static,
        Save,
        Move(25),
    ])
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("M-LINT-2")
    .seed(0xBA_11_07)
    .runs(100)
    .check();
}

use ba_commands::native_core_ops::geom::author;
use ba_core::dom::{Handle, Kind, NativeEngine};

/// Copy one serialized field from `source` to `target`, preserving its width.
fn patch_blend_field(engine: &mut NativeEngine, target: &str, source: &str, field: &str) {
    let (len, bytes) = {
        let doc = engine.document();
        let object = |name: &str| doc.objects().find(|o| o.name == name).unwrap();
        let target_old = object(target).old;
        let source_old = object(source).old;
        let slot = doc
            .get(target_old)
            .unwrap()
            .field(field)
            .expect("target field");
        let value = doc
            .get(source_old)
            .unwrap()
            .field(field)
            .expect("source field")
            .bytes()
            .to_vec();
        (slot.bytes().len(), value)
    };
    assert_eq!(len, bytes.len(), "field width mismatch");
    let mut stream = engine.exact_save().to_vec();
    let at = stream
        .windows(bytes.len())
        .position(|window| window == bytes.as_slice())
        .expect("target field bytes in stream");
    stream[at..at + len].copy_from_slice(&bytes);
    *engine = NativeEngine::from_bytes(&stream).unwrap();
}

fn set_object_vec(engine: &mut NativeEngine, object: &str, property: &str, value: [f32; 3]) {
    engine
        .rna_set_f32_array(&format!("objects[\"{object}\"].{property}"), &value)
        .unwrap();
}

fn add_cube(engine: &mut NativeEngine, name: &str, half: f32, at: [f64; 3]) {
    author::create_mesh_object(engine, name, &author::cube(half), Some(at)).unwrap();
}

fn add_tri_mesh(engine: &mut NativeEngine, name: &str, verts: &[[f32; 3]], triangles: &[[u32; 3]]) {
    let geometry = author::from_triangles(verts, triangles);
    author::create_mesh_object(engine, name, &geometry, None).unwrap();
}

fn aim_camera(engine: &mut NativeEngine) {
    let data = engine.create(Kind::Camera, "Cam").unwrap();
    let camera = engine.create_object("Cam", Some(data)).unwrap();
    let scene = engine.active_scene().unwrap();
    engine.set_ptr(scene, "camera", Some(camera)).unwrap();
    set_object_vec(engine, "Cam", "location", [7.36, -6.93, 4.96]);
    set_object_vec(engine, "Cam", "rotation_euler", [1.1093, 0., 0.8149]);
}

/// Lint and validation over a deliberately hostile scene: overlapping solids,
/// zero-area faces, duplicate requested names, a cyclic dependency, a driver
/// with no target and a missing image file. Every call must be read-only and
/// byte-for-byte idempotent.
#[test]
fn adversarial_health_history_is_read_only_and_idempotent() {
    shared_engine(|engine| {
        let dir = tempfile::tempdir().unwrap();
        let mut s = Scene::new(engine);
        aim_camera(s.engine);
        add_cube(s.engine, "Alpha", 1., [0., 0., 0.]);
        add_cube(s.engine, "Bravo", 1., [1.5, 0.25, 0.25]);
        // Two zero-area triangles and a valid triangle in one mesh.
        add_tri_mesh(
            s.engine,
            "Sliver",
            &[
                [0., 0., 5.],
                [1., 0., 5.],
                [2., 0., 5.],
                [4., 0., 5.],
                [4., 3., 5.],
                [5., 2., 5.],
            ],
            &[[0, 1, 2], [0, 1, 2], [3, 4, 5]],
        );
        // Requesting the same name twice must never create two Twin IDs.
        let mesh1 = s.engine.create(Kind::Mesh, "TwinMesh1").unwrap();
        s.engine.create_object("Twin", Some(mesh1)).unwrap();
        let mesh2 = s.engine.create(Kind::Mesh, "TwinMesh2").unwrap();
        let twin2 = s.engine.create_object("Twin", Some(mesh2)).unwrap();
        let _: Handle = twin2;
        set_object_vec(s.engine, "Twin.001", "location", [12., 0., 0.]);
        set_object_vec(s.engine, "Twin.001", "scale", [1., 0., 1.]);

        let names: Vec<String> = s
            .engine
            .document()
            .objects()
            .map(|o| o.name.clone())
            .collect();
        let mut unique = names.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), names.len(), "duplicate names: {names:?}");
        assert_eq!(
            names.iter().filter(|n| n.starts_with("Twin")).count(),
            2,
            "{names:?}"
        );
        assert!(names.iter().any(|n| n == "Twin.001"), "{names:?}");

        let image = s.engine.create(Kind::Image, "MissingTex").unwrap();
        let gone = dir.path().join("missing.png");
        s.engine
            .set_image_filepath(image, gone.to_str().unwrap())
            .unwrap();
        let alpha = s.engine.find(Kind::Object, "Alpha").unwrap();
        let bravo = s.engine.find(Kind::Object, "Bravo").unwrap();
        s.engine.set_ptr(bravo, "parent", Some(alpha)).unwrap();
        let follow = s
            .engine
            .create_constraint(alpha, "COPY_LOCATION", "Follow")
            .unwrap();
        s.engine.set_ptr(follow, "target", Some(bravo)).unwrap();
        let sliver = s.engine.find(Kind::Object, "Sliver").unwrap();
        let curve = s.engine.driver_add(sliver, "location", 0).unwrap()[0];
        s.engine.driver_variable_add(curve, "dangling").unwrap();

        let before = s.engine.exact_save().to_vec();
        let frame = s.engine.frame();
        let lint = s.ok("scene.lint", json!({"include_static": true}));
        assert_eq!(lint, s.ok("scene.lint", json!({"include_static": true})));
        assert!(s.engine.exact_save() == before.as_slice());
        assert_eq!(s.engine.frame(), frame);
        let clipping = lint["findings"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["kind"] == "clipping")
            .unwrap_or_else(|| panic!("no clipping finding: {lint:#}"));
        assert_eq!(clipping["objects"], json!(["Alpha", "Bravo"]));
        assert_eq!(clipping["severity"], "error");
        assert_eq!(clipping["visible"], true);
        for row in lint["findings"].as_array().unwrap() {
            for object in row["objects"].as_array().into_iter().flatten() {
                assert!(
                    names.iter().any(|n| Some(n.as_str()) == object.as_str()),
                    "finding names unknown object {object}: {row:#}"
                );
            }
        }
        let suppressed = s.ok(
            "scene.lint",
            json!({"include_static": true, "suppress": ["missing_image"]}),
        );
        assert_eq!(suppressed["suppressed_count"], 1);
        assert_eq!(suppressed["suppressed_codes"], json!(["missing_image"]));

        let validated = s.ok("scene.validate", json!({}));
        assert_eq!(validated, s.ok("scene.validate", json!({})));
        assert!(s.engine.exact_save() == before.as_slice());
        assert_eq!(s.engine.frame(), frame);
        let codes: Vec<&str> = validated["issues"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|row| row["code"].as_str())
            .collect();
        for required in [
            "dependency_cycle",
            "invalid_driver",
            "missing_image",
            "zero_scale",
        ] {
            assert!(
                codes.contains(&required),
                "missing {required}: {validated:#}"
            );
        }
        let cycle = validated["issues"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["code"] == "dependency_cycle")
            .unwrap();
        let message = cycle["message"].as_str().unwrap();
        assert!(message.contains("Alpha/TRANSFORM"));
        assert!(message.contains("Bravo/TRANSFORM"));
    });
}

#[test]
fn raw_duplicate_names_are_rejected_or_handled_deterministically() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        let mesh_a = s.engine.create(Kind::Mesh, "AlphaMesh").unwrap();
        s.engine.create_object("Alpha", Some(mesh_a)).unwrap();
        let mesh_b = s.engine.create(Kind::Mesh, "BravoMesh").unwrap();
        s.engine.create_object("Bravo", Some(mesh_b)).unwrap();
        patch_blend_field(s.engine, "Bravo", "Alpha", "id.name");
        let loaded = NativeEngine::from_bytes(s.engine.exact_save());
        match loaded {
            Ok(loaded) => {
                *s.engine = loaded;
                let before = s.engine.exact_save().to_vec();
                let frame = s.engine.frame();
                let first = s.ok("scene.lint", json!({"include_static": true}));
                let second = s.ok("scene.lint", json!({"include_static": true}));
                assert_eq!(first, second);
                assert!(s.engine.exact_save() == before.as_slice());
                assert_eq!(s.engine.frame(), frame);
                let validated = s.ok("scene.validate", json!({}));
                assert!(s.engine.exact_save() == before.as_slice());
                assert!(validated["issues"].is_array());
            }
            Err(_) => {
                // Strict rejection of duplicate ID names before evaluation is
                // also a valid outcome; it must never silently drop a scene.
            }
        }
    });
}

#[test]
fn lint_baseline_and_crop_writes_are_atomic_and_idempotent() {
    shared_engine(|engine| {
        let dir = tempfile::tempdir().unwrap();
        let mut s = Scene::new(engine);
        aim_camera(s.engine);
        add_cube(s.engine, "Base", 1., [0., 0., 0.]);
        add_cube(s.engine, "Overlap", 1., [1.5, 0.25, 0.25]);
        let baseline = dir.path().join("baseline.json");
        let first = s.ok(
            "scene.lint",
            json!({"include_static": true, "save_baseline": baseline}),
        );
        assert!(
            first["findings"]
                .as_array()
                .unwrap()
                .iter()
                .any(|row| row["kind"] == "clipping" && row["visible"] == true)
        );
        let saved_bytes = std::fs::read(&baseline).unwrap();
        let doc_before = s.engine.exact_save().to_vec();
        let frame_before = s.engine.frame();

        let again = s.ok(
            "scene.lint",
            json!({"include_static": true, "save_baseline": baseline}),
        );
        assert_eq!(again, first, "saving the same baseline twice changes it");
        assert_eq!(std::fs::read(&baseline).unwrap(), saved_bytes);
        assert!(s.engine.exact_save() == doc_before.as_slice());

        let clean = s.ok("scene.lint", json!({"baseline": baseline}));
        assert_eq!(clean["errors"], 0);
        assert_eq!(clean["warnings"], 0);
        assert_eq!(clean["ok"], true);
        assert_eq!(clean["findings"], json!([]));
        assert_eq!(
            s.ok("scene.lint", json!({"baseline": baseline})),
            clean,
            "baseline comparison is not idempotent"
        );

        // Crops fail after the scan and staged baseline are written. The
        // existing baseline and the live document must remain untouched.
        let blocker = dir.path().join("blocker");
        std::fs::write(&blocker, b"not a directory").unwrap();
        let failed = s.call(
            "scene.lint",
            json!({
                "include_static": true,
                "save_baseline": baseline,
                "crops": blocker,
            }),
        );
        assert!(failed.is_err(), "crops into a regular file must fail");
        assert_eq!(
            std::fs::read(&baseline).unwrap(),
            saved_bytes,
            "failed lint replaced the baseline partway through"
        );
        assert_eq!(std::fs::read(&blocker).unwrap(), b"not a directory");
        assert!(s.engine.exact_save() == doc_before.as_slice());
        assert_eq!(s.engine.frame(), frame_before);
        assert_eq!(
            s.ok("scene.lint", json!({"baseline": baseline})),
            clean,
            "failed lint changed later observations"
        );

        // A real edit produces new findings; repeated lint and baseline saves stay identical.
        add_cube(s.engine, "Extra", 1., [0.5, 0., 0.]);
        let changed = s.ok("scene.lint", json!({"include_static": true}));
        assert!(
            changed["findings"].as_array().unwrap().iter().any(|row| {
                row["kind"] == "clipping"
                    && row["objects"]
                        .as_array()
                        .is_some_and(|names| names.iter().any(|n| n == "Extra"))
            }),
            "{changed:#}"
        );
        assert_eq!(changed, s.ok("scene.lint", json!({"include_static": true})));
        let new_baseline = dir.path().join("baseline2.json");
        let saved1 = s.ok(
            "scene.lint",
            json!({"include_static": true, "save_baseline": new_baseline}),
        );
        let bytes1 = std::fs::read(&new_baseline).unwrap();
        let saved2 = s.ok(
            "scene.lint",
            json!({"include_static": true, "save_baseline": new_baseline}),
        );
        assert_eq!(saved1, saved2);
        assert_eq!(std::fs::read(&new_baseline).unwrap(), bytes1);
    });
}
