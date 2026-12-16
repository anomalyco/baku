//! What render.frame reports about the frame it wrote: the statistics of the written frame (an
//! OPEN_EXR's as its PNG would read), preset scene echoes the samples it rendered with, and only
//! PNG, JPEG and OPEN_EXR are written.
//! Cycles CPU, so it runs without a GPU.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, ErrorCode};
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
const sun = D.objects.new("Sun", D.lights.new("Sun", "SUN"));
sc.collection.objects.link(sun);
sun.data.energy = 3;
sun.rotation_euler = [0.6, 0.2, 0.4];
sc.render.engine = 'CYCLES';
sc.cycles.samples = 1;
"#;

#[test]
fn render_frame_reports_the_frame_it_wrote() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let eng = BlenderEngine::init_default(false).expect("ba_init failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("teartest-render-frame-reporting");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::Off,
        cycles_device: "CPU".into(),
        ..BaConfig::default()
    };
    let mut call = |cmd: &str, params: Value| {
        handlers.dispatch(cmd, &params, &eng, &mut state, &mut cfg, &specs)
    };
    macro_rules! ok {
        ($cmd:expr, $params:expr $(,)?) => {{
            let params: Value = $params;
            call($cmd, params.clone()).unwrap_or_else(|e| panic!("{} {params} failed: {e:?}", $cmd))
        }};
    }
    let dir =
        std::env::temp_dir().join(format!("ba_render_frame_reporting_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    ok!("session.reset", json!({"width": 64, "height": 36}));
    ok!("script.run", json!({"code": SCENE}));

    let out = dir.join("frame.jpg");
    let result = ok!("render.frame", json!({"file_format": "JPEG", "path": out}),);
    assert_eq!(result["stats"]["is_blank"], false, "{result}");
    assert_eq!(result["samples"], 1, "the scene's samples: {result}");

    let result = ok!(
        "render.frame",
        json!({"samples": 2, "path": dir.join("two.png")}),
    );
    assert_eq!(result["samples"], 2, "the override: {result}");

    // OPEN_EXR keeps linear data; its statistics are those of the frame colour-managed.
    let exr = dir.join("linear.exr");
    let result = ok!(
        "render.frame",
        json!({"file_format": "OPEN_EXR", "path": exr}),
    );
    assert!(exr.is_file(), "{result}");
    assert_eq!(result["stats"]["is_blank"], false, "{result}");
    assert_eq!(result["warnings"], json!([]), "{result}");

    // The scene's own format is the default, and any other format is refused before rendering.
    ok!(
        "script.run",
        json!({"code": "C.scene.render.image_settings.file_format = 'TIFF'"}),
    );
    let tiff = dir.join("scene_format");
    let err = call("render.frame", json!({"path": tiff})).unwrap_err();
    assert_eq!(err.code, ErrorCode::ValidationError, "{err:?}");
    assert!(std::fs::read_dir(&dir).unwrap().all(|e| {
        !e.unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with("scene_format")
    }));
    let result = ok!(
        "render.frame",
        json!({"file_format": "PNG", "path": dir.join("png.png")}),
    );
    assert_eq!(result["file_format"], "PNG");

    // The numeric ID property is how an NVIDIA-authored file stores OptiX.
    // Even where the enum item is hidden, render only the evaluated copy with OIDN.
    use blender_sys::rna;
    ok!(
        "script.run",
        json!({"code":"C.scene.cycles.use_denoising=true;"})
    );
    rna::begin().unwrap();
    let cycles = rna::path_resolve(rna::root(1).unwrap(), "scene.cycles", false).unwrap();
    eng.rna_idprop_set_typed((cycles.num as u64) >> 16, "denoiser", "int", "2")
        .unwrap();
    rna::end();
    let translated = ok!(
        "render.frame",
        json!({"device":"CPU","file_format":"PNG","path":dir.join("oidn.png")})
    );
    assert!(
        translated["warnings"]
            .to_string()
            .contains("OPENIMAGEDENOISE"),
        "{translated}"
    );
    assert_eq!(
        ok!(
            "script.run",
            json!({"code":"return C.scene.cycles.get('denoiser');"})
        )["result"],
        2
    );

    let _ = std::fs::remove_dir_all(&dir);
}
