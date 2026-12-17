//! render.frame's real results match its published result_schema: PNG (pixels re-encoded
//! here), JPEG and OPEN_EXR (written by Blender). Cycles CPU, so it runs without a GPU. The preview presets
//! need a GPU; their results are checked in spec_result_schema_gpu.rs.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::BlenderEngine;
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

#[test]
fn render_frame_results_match_their_result_schema() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let eng = BlenderEngine::init_default(false).expect("ba_init failed");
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
            .dispatch(cmd, &params, &eng, &mut state, &mut cfg, &specs)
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
