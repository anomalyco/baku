//! render.frame's real results match its published result_schema: PNG (pixels re-encoded
//! here), JPEG and OPEN_EXR (written by Blender). Cycles CPU, so it runs without a GPU. The preview presets
//! need a GPU; their results are checked in spec_result_schema_gpu.rs.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};

const SCENE: &str = r#"
const sc = C.scene;
bpy.ops.mesh.primitive_cube_add();
const cam = D.objects.new("Cam", D.cameras.new("Cam"));
sc.collection.objects.link(cam);
cam.location = [4, -4, 3];
cam.rotation_euler = [1.1, 0, 0.785];
sc.camera = cam;
"#;

/// queue_wait_ms, eval_ms and exec_ms are on the result, finite and never negative, and with
/// the waits they are elapsed_ms: no time is counted twice.
fn phases(result: &Value) -> [f64; 3] {
    let ms = |key: &str| result.get(key).and_then(Value::as_f64);
    let phases = ["queue_wait_ms", "eval_ms", "exec_ms"].map(|key| {
        let value = ms(key).unwrap_or_else(|| panic!("no {key} in {result}"));
        assert!(value.is_finite() && value >= 0.0, "{key} in {result}");
        value
    });
    if let Some(elapsed) = ms("elapsed_ms") {
        // Direct dispatch has no session queue. Even a compact result that omits
        // gpu_wait_ms below 1 ms still includes that wait in queue_wait_ms.
        let parts = phases.iter().sum::<f64>() + ms("kernel_compile_ms").unwrap_or(0.0);
        assert!((parts - elapsed).abs() <= 0.02, "{parts} of {result}");
    }
    phases
}

#[test]
fn render_frame_results_match_their_result_schema() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut eng = NativeEngine::init_default(false).expect("ba_init failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("teartest-fix-render-result-schemas");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::Off,
        cycles_device: "CPU".into(),
        ..BaConfig::default()
    };
    let schema = specs.get("render.frame").unwrap().result_schema.clone();
    let mut ok = |cmd: &str, params: Value| -> Value {
        handlers
            .dispatch(cmd, &params, &mut eng, &mut state, &mut cfg, &specs)
            .unwrap_or_else(|e| panic!("{cmd} {params} failed: {e:?}"))
    };
    let dir = std::env::temp_dir().join(format!("ba_render_result_schemas_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    ok("session.reset", json!({"width": 32, "height": 18}));
    ok("script.run", json!({"code": SCENE}));
    ok(
        "script.run",
        json!({"code": "C.scene.render.engine = 'CYCLES'\nC.scene.cycles.samples = 1"}),
    );
    for format in ["PNG", "JPEG", "OPEN_EXR"] {
        let out = dir.join(format!("f.{}", format.to_lowercase()));
        let result = ok("render.frame", json!({"file_format": format, "path": out}));
        let errors = ba_spec::validate_params(&result, &schema);
        assert!(
            errors.is_empty(),
            "render.frame {format} does not match its schema: {errors:?}\n{result}"
        );
        assert_eq!(result["file_format"], format);
        assert!(result["elapsed_ms"].as_f64().is_some(), "{result}");
        assert!(result["preview"]["width"].is_u64(), "{result}");
        assert!(
            phases(&result)[2] > 0.0,
            "the render is execution: {result}"
        );
    }
    let project = ba_edit::Project::open(&dir).unwrap();
    project
        .init(ba_edit::Timeline {
            canvas: [32, 18],
            ..Default::default()
        })
        .unwrap();
    let frames = dir.join("shots/open/frames");
    let still = ok(
        "render.frame",
        json!({"file_format":"PNG","path":frames.join("board/still.png")}),
    );
    assert_eq!(still["edit_take"]["take"], "board");
    assert!(ba_spec::validate_params(&still, &schema).is_empty());
    let sequence = ok(
        "render.sequence",
        json!({"frame_start":1,"frame_end":2,"out_dir":frames.join("final")}),
    );
    assert_eq!(sequence["edit_take"]["frames"], 2);
    assert!(phases(&sequence)[2] > 0.0, "{sequence}");
    let sheet = ok(
        "render.contact_sheet",
        json!({"frames":[1,2],"path":dir.join("sheet.png")}),
    );
    assert!(
        phases(&sheet)[2] > 0.0,
        "kept in the compact result: {sheet}"
    );
    ok(
        "script.run",
        json!({"code":"bpy.ops.mesh.primitive_cube_add({location:[0,0,4]}); C.active_object.name='Above';"}),
    );
    let clearance = specs
        .get("spatial.clearance")
        .unwrap()
        .result_schema
        .clone();
    for params in [
        json!({"a":"Cube","b":"Above"}),
        json!({"pairs":[["Cube","Above"]],"frames":[1,2]}),
    ] {
        let gap = ok("spatial.clearance", params);
        assert!(
            ba_spec::validate_params(&gap, &clearance).is_empty(),
            "{gap}"
        );
        assert_eq!(phases(&gap)[0], 0.0, "{gap}");
    }
    assert_eq!(sequence["edit_take"]["active_pick"], "board");
    assert_eq!(sequence["edit_take"]["takes"], json!(["board", "final"]));
    for (file, take) in [
        (frames.join("lights/"), "lights"),
        (frames.join("pose.png"), "pose"),
        (dir.join("shots/open/top.png"), "top"),
    ] {
        let still = ok("render.frame", json!({"file_format":"PNG","path":file}));
        assert_eq!(still["edit_take"]["take"], take, "{still}");
        assert_eq!(still["edit_take"]["active_pick"], "board");
    }
    assert_eq!(
        project.snapshot().unwrap().shots["open"].takes["final"].available,
        [1, 3]
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn lineage_guards_the_author_before_dispatch() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut eng = NativeEngine::init_default(false).unwrap();
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("lineage-author");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::Off,
        cycles_device: "CPU".into(),
        ..BaConfig::default()
    };
    let mut call = |name: &str, args: Value| {
        handlers.dispatch(name, &args, &mut eng, &mut state, &mut cfg, &specs)
    };
    let dir = tempfile::tempdir().unwrap();
    let p = ba_edit::Project::open(dir.path()).unwrap();
    p.init(ba_edit::Timeline::default()).unwrap();
    let root = p.directory();
    let old = root.join("shots/s09b/stage29.blend");
    let new = root.join("shots/s09b/floor68.blend");
    call("session.reset", json!({"width":32,"height":18})).unwrap();
    call("script.run",json!({"code":format!("{SCENE}\nC.scene.render.engine='CYCLES'; C.scene.cycles.samples=1;")})).unwrap();
    call("session.save", json!({"path":old})).unwrap();
    let copy = call(
        "script.run",
        json!({"code":"C.scene.frame_end=2","post":{"save":new}}),
    )
    .unwrap();
    assert!(new.exists(), "{copy}");
    let resolved = call("session.open", json!({"path":root.join("s09b")})).unwrap();
    assert_eq!(resolved["resolved_shot"], "s09b");
    assert_eq!(resolved["canonical_path"], json!(new));
    let pinned = std::fs::read(root.join(".baku-edit/lineage.json")).unwrap();
    let original = std::fs::read(&new).unwrap();
    let blocked = root.join("shots/s09b/blocked.blend");
    let review = call("session.open", json!({"path":new,"read_only":true})).unwrap();
    assert_eq!(review["read_only"], true);
    assert!(call("session.save", json!({"path":new})).is_err());
    let post = call(
        "script.run",
        json!({"code":"C.scene.frame_end=5","post":{"save":blocked}}),
    )
    .unwrap();
    assert_eq!(post["post"]["error"]["failed"], "save");
    assert_eq!(post["post"]["error"]["code"], "INVALID_STATE");
    assert!(call("script.run",json!({"code":"bpy.ops.wm.save_as_mainfile({filepath:params.dest})","params":{"dest":new}})).is_err());
    assert!(
        call(
            "script.run",
            json!({"code":"await ba.session.reset({}); throw new Error('abort')"})
        )
        .is_err()
    );
    assert_eq!(call("session.info", json!({})).unwrap()["read_only"], true);
    assert!(call("session.save", json!({"path":blocked})).is_err());
    assert!(!blocked.exists());
    assert_eq!(std::fs::read(&new).unwrap(), original);
    assert_eq!(
        std::fs::read(root.join(".baku-edit/lineage.json")).unwrap(),
        pinned
    );
    let opened = call("session.open", json!({"path":old})).unwrap();
    assert_eq!(opened["stale_scene"]["canonical"], json!(new));
    assert!(
        call("session.save", json!({"path":blocked}))
            .unwrap_err()
            .message
            .contains("stale scene")
    );
    let params =
        json!({"frames":[1,2],"tile_width":64,"tile_height":36,"path":root.join("sheet.png")});
    let sheet = call("render.contact_sheet", params.clone()).unwrap();
    assert!(
        ba_spec::validate_params(
            &sheet,
            &specs.get("render.contact_sheet").unwrap().result_schema
        )
        .is_empty(),
        "{sheet}"
    );
    assert_eq!(sheet["stale_scene"], opened["stale_scene"]);
    assert_eq!(
        std::fs::read(root.join(".baku-edit/lineage.json")).unwrap(),
        pinned
    );
    let file = root.join("project.json");
    let mut doc: Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    doc["canonical_lock"] = json!(true);
    std::fs::write(file, serde_json::to_vec(&doc).unwrap()).unwrap();
    for (name, args) in [
        ("session.open", json!({"path":old})),
        ("render.contact_sheet", params),
        ("render.frame", json!({"path":root.join("still.png")})),
        ("render.sequence", json!({"out_dir":root.join("range")})),
    ] {
        let err = call(name, args).unwrap_err();
        assert!(err.message.contains("floor68.blend"), "{err:?}");
    }
    assert!(!root.join("still.png").exists());
    assert!(!root.join("range").exists());
    call("session.open", json!({"path":"s09b"})).unwrap();
    let backup = root.join("shots/s09b/backup.blend");
    call("session.save", json!({"path":backup,"copy":true})).unwrap();
    assert_eq!(
        p.resolve_source("s09b", None).unwrap()["canonical_path"],
        json!(new)
    );
    for n in [1, 2] {
        let path = root.join(format!("shots/s09b/pass{n}.blend"));
        let preview = root.join(format!("pass{n}.png"));
        let out=call("script.run",json!({"code":"C.scene.frame_end=3","post":{"save":path,"preview":{"path":preview,"device":"CPU"}}})).unwrap();
        assert!(preview.is_file(), "{out}");
        assert_eq!(
            p.resolve_source("s09b", None).unwrap()["canonical_path"],
            json!(path)
        );
        assert!(out["post"]["preview"].get("stale_scene").is_none(), "{out}");
        phases(&out["post"]["preview"]);
    }
    let aborted = call(
        "script.run",
        json!({"code":"await ba.session.reset({}); throw new Error('rollback');"}),
    );
    assert!(aborted.is_err());
    let scene = ba_edit::lineage::Scene::find(&new).unwrap().unwrap();
    assert!(
        scene
            .begin_save(&new, None)
            .err()
            .unwrap()
            .is::<ba_edit::lineage::CheckedOut>()
    );
    let restored = call(
        "render.frame",
        json!({"path":root.join("restored.png"),"device":"CPU"}),
    )
    .unwrap();
    assert_eq!(
        restored["canonical_path"],
        json!(root.join("shots/s09b/pass2.blend"))
    );
    let scratch = root.join("scratch.blend");
    call("session.save", json!({"path":scratch})).unwrap();
    assert!(
        call("session.open", json!({"path":scratch}))
            .unwrap()
            .get("stale_scene")
            .is_none()
    );
}

#[cfg(feature = "farm")]
#[test]
#[ignore = "needs a GPU for the native WGSL solver and blocking previews"]
fn lineage_auto_bake_and_blocking_presets() {
    if !crate::support::in_fresh_process() {
        return;
    }
    verify_auto_bake(false);
}

#[cfg(feature = "farm")]
#[test]
#[ignore = "needs a GPU for the native WGSL solver and blocking previews"]
fn lineage_auto_bake_with_sibling_edit() {
    if !crate::support::in_fresh_process() {
        return;
    }
    verify_auto_bake(true);
}

#[cfg(feature = "farm")]
fn verify_auto_bake(sibling: bool) {
    let mut eng = NativeEngine::init_default(true).unwrap();
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("lineage-fluid");
    let mut cfg = BaConfig {
        cycles_device: "CPU".into(),
        ..Default::default()
    };
    let mut call = |name: &str, args: Value| {
        handlers
            .dispatch(name, &args, &mut eng, &mut state, &mut cfg, &specs)
            .unwrap_or_else(|e| panic!("{name} {e:?}"))
    };
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let project = if sibling {
        root.join("edit")
    } else {
        root.clone()
    };
    std::fs::create_dir_all(&project).unwrap();
    let p = ba_edit::Project::open(project).unwrap();
    p.init(ba_edit::Timeline::default()).unwrap();
    let cache = root.join("shots/s12/blood");
    std::fs::create_dir_all(&cache).unwrap();
    let recipe = json!({"scenario":"blood_spray","preset":"blood","resolution":[32,32,32],"allow_coarse":true,"layers":["liquid"]});
    std::fs::write(
        cache.join("recipe.json"),
        serde_json::to_vec(&recipe).unwrap(),
    )
    .unwrap();
    call("session.reset", json!({"width":96,"height":64}));
    call(
        "script.run",
        json!({"code":format!("{SCENE}\nC.scene.render.engine='CYCLES'; C.scene.cycles.samples=1; C.scene.frame_end=3; D.objects['Cube']['baku_fluid_bfluid_dir']='//blood';")}),
    );
    call(
        "session.save",
        json!({"path":root.join("shots/s12/flip.blend")}),
    );
    let sheet =
        json!({"frames":[1,2],"tile_width":96,"tile_height":64,"path":root.join("review.png")});
    for preset in ["workbench", "wireframe"] {
        let mut args = sheet.clone();
        args["preset"] = json!(preset);
        let out = call("render.contact_sheet", args);
        assert_eq!(out["auto_bake_skipped"], "blocking_preset", "{out}");
        assert_eq!(out["stale_dependencies"][0]["frames"], 0);
        assert!(!cache.join("frame_0001.bfluid").exists());
    }
    for (cmd, args, count) in [
        (
            "render.frame",
            json!({"frame":1,"path":root.join("one.png")}),
            1,
        ),
        ("render.contact_sheet", sheet, 2),
        (
            "render.sequence",
            json!({"frame_start":3,"frame_end":3,"out_dir":root.join("frames")}),
            3,
        ),
    ] {
        let out = call(cmd, args);
        assert!(
            ba_spec::validate_params(&out, &specs.get(cmd).unwrap().result_schema).is_empty(),
            "{cmd}: {out}"
        );
        assert_eq!(out["auto_baked"][0]["frames"], count, "{out}");
        let seq = ba_fluid_gpu::sequence::Sequence::open(&cache).unwrap();
        seq.verify(&cache, None).unwrap();
        assert!(
            seq.layers[&ba_fluid_gpu::sequence::Layer::Liquid]
                .iter()
                .all(|s| s.vertices > 0)
        );
    }
    assert_eq!(p.source_report().unwrap()["source_warnings"], json!([]));
    std::fs::write(cache.join("frame_0002.bfluid"), b"stale").unwrap();
    let repair = call(
        "render.frame",
        json!({"frame":2,"preset":"workbench","auto_bake":true,"path":root.join("forced.png")}),
    );
    assert_eq!(repair["auto_baked"][0]["frames"], 2);
    assert_eq!(p.source_report().unwrap()["source_warnings"], json!([]));
    let seq = ba_fluid_gpu::sequence::Sequence::open(&cache).unwrap();
    assert_eq!(seq.frame_end, 3);
    seq.verify(&cache, None).unwrap();
}
