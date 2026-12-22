//! Timeline markers (made through the bpy binding) and per-shot contact sheets with the
//! session tile cache. Cycles on the CPU (preset scene), so it runs without a GPU.
//!
//! The cache must never hand back a tile that differs from a fresh render: every reused sheet
//! is compared with a cache=false render of the same state.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};
use std::path::Path;

/// Three emissive planes far apart (red, green, blue), a camera above each, black world.
const SCENE: &str = r#"
const sc = C.scene;
for (const o of [...D.objects]) D.objects.remove(o, {do_unlink: true});
sc.world = sc.world || D.worlds.new("World");
sc.world.use_nodes = true;
sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0;
for (const [name, x, color] of [["R", 0, [1, 0, 0, 1]], ["G", 100, [0, 1, 0, 1]], ["B", 200, [0, 0, 1, 1]]]) {
  const me = D.meshes.new(name);
  me.from_pydata([[-6, -6, 0], [6, -6, 0], [6, 6, 0], [-6, 6, 0]], [], [[0, 1, 2, 3]]);
  const ob = D.objects.new(name, me);
  sc.collection.objects.link(ob);
  ob.location.x = x;
  const mat = D.materials.new(name);
  const nt = mat.node_tree;
  nt.nodes.clear();
  const em = nt.nodes.new("ShaderNodeEmission");
  em.inputs["Color"].default_value = color;
  const out = nt.nodes.new("ShaderNodeOutputMaterial");
  nt.links.new(em.outputs[0], out.inputs[0]);
  me.materials.append(mat);
  const cam = D.objects.new("Cam" + name, D.cameras.new("Cam" + name));
  sc.collection.objects.link(cam);
  cam.location = [x, 0, 10];
}
sc.camera = D.objects.get("CamR");
sc.frame_start = 1;
sc.frame_end = 30;
"#;

const W: u32 = 32;
const H: u32 = 18;
const BORDER: u32 = 2;

fn rgb(path: &Path) -> image::RgbImage {
    image::open(path)
        .unwrap_or_else(|e| panic!("open {}: {e}", path.display()))
        .to_rgb8()
}

/// Dominant channel (0 = red, 1 = green, 2 = blue) at the centre of tile i of a one-row sheet.
fn tile_colour(img: &image::RgbImage, i: u32) -> usize {
    let px = img
        .get_pixel(BORDER + i * (W + BORDER) + W / 2, BORDER + H / 2)
        .0;
    (0..3).max_by_key(|c| px[*c]).unwrap()
}

fn reused(sheet: &Value) -> Vec<(String, usize, usize)> {
    sheet["shots"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| {
            (
                s["name"].as_str().unwrap().to_string(),
                s["reused_frames"].as_array().unwrap().len(),
                s["rendered_frames"].as_array().unwrap().len(),
            )
        })
        .collect()
}

/// One Blender per process, so every case shares one test.
#[test]
fn markers_define_shots_and_shot_sheets_reuse_only_unchanged_tiles() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut eng = NativeEngine::init_default(false).expect("ba_init failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("teartest-r2-shots");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::Off,
        cycles_device: "CPU".into(),
        ..BaConfig::default()
    };
    // These tests check the sheet's full report.
    let mut call = |cmd: &str, mut params: Value| -> Result<Value, CommandError> {
        if cmd == "render.contact_sheet" && params.get("detail").is_none() {
            params["detail"] = json!(true);
        }
        let out = handlers.dispatch(cmd, &params, &mut eng, &mut state, &mut cfg, &specs)?;
        let errors = ba_spec::validate_params(&out, &specs.get(cmd).unwrap().result_schema);
        assert!(
            errors.is_empty(),
            "{cmd} result vs schema: {errors:?}\n{out}"
        );
        Ok(out)
    };
    macro_rules! ok {
        ($cmd:expr, $params:expr) => {
            call($cmd, $params).unwrap_or_else(|e| panic!("{} failed: {e:?}", $cmd))
        };
    }
    let dir = std::env::temp_dir().join(format!("ba_r2_shots_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    ok!("session.reset", json!({"width": W, "height": H}));
    ok!("script.run", json!({"code": SCENE}));
    ok!(
        "script.run",
        json!({"code": "const r = C.scene.render;\nr.engine = 'CYCLES';\nC.scene.cycles.samples = 1;\nC.scene.view_settings.view_transform = 'Standard'"})
    );

    // Three camera-bound markers: s1 cuts to CamR at 1, s2 to CamG at 11, s3 to CamB at 21.
    // (The marker.* commands are gone; markers are scene data, made through the bpy binding.)
    ok!(
        "script.run",
        json!({"code": r#"
for (const [name, frame, cam] of [["s1", 1, "CamR"], ["s2", 11, "CamG"], ["s3", 21, "CamB"]]) {
  C.scene.timeline_markers.new(name, {frame: frame}).camera = D.objects.get(cam);
}
"#})
    );

    let sheet_args = |name: &str, cache: bool| {
        json!({"shots": true, "preset": "scene", "tile_width": W, "tile_height": H,
               "cols": 3, "gutter": BORDER, "label_position": "none", "cache": cache,
               "path": dir.join(format!("{name}.png"))})
    };
    let fresh = |call: &mut dyn FnMut(&str, Value) -> Result<Value, CommandError>, name: &str| {
        let sheet = call("render.contact_sheet", sheet_args(name, false)).unwrap();
        assert_eq!(sheet["cache"]["enabled"], false, "{sheet}");
        rgb(&dir.join(format!("{name}.png")))
    };

    // Cold: every shot rendered from its own camera, middle frames, shot/camera labels.
    let cold = ok!("render.contact_sheet", sheet_args("cold", true));
    assert_eq!(cold["frames"], json!([6, 16, 26]), "{cold}");
    assert_eq!(
        cold["labels"],
        json!(["s1 / CamR", "s2 / CamG", "s3 / CamB"])
    );
    assert_eq!(cold["cache"]["tiles_rendered"], 3, "{cold}");
    assert_eq!(
        cold["cache"]["isolated_cameras"],
        json!(["CamB", "CamG", "CamR"]),
        "{cold}"
    );
    let img = rgb(&dir.join("cold.png"));
    assert_eq!(
        (0..3).map(|i| tile_colour(&img, i)).collect::<Vec<_>>(),
        [0, 1, 2]
    );

    // Warm: nothing changed, nothing rendered, same pixels.
    let warm = ok!("render.contact_sheet", sheet_args("warm", true));
    assert_eq!(warm["cache"]["tiles_reused"], 3, "{warm}");
    assert_eq!(warm["anim_frames_rendered"], 0, "{warm}");
    assert_eq!(rgb(&dir.join("warm.png")).as_raw(), img.as_raw());

    // Moving one shot camera re-renders only its shot.
    ok!(
        "script.run",
        json!({"code": "D.objects.get('CamG').location = [103, 0, 10]"})
    );
    let cam = ok!("render.contact_sheet", sheet_args("cam", true));
    assert_eq!(
        reused(&cam),
        [
            ("s1".into(), 1, 0),
            ("s2".into(), 0, 1),
            ("s3".into(), 1, 0)
        ],
        "{cam}"
    );
    assert_eq!(
        rgb(&dir.join("cam.png")).as_raw(),
        fresh(&mut call, "cam_fresh").as_raw()
    );

    // A material edit anywhere re-renders every shot.
    ok!(
        "script.run",
        json!({"code": "D.materials.get('B').node_tree.nodes.get('Emission').inputs.get('Color').default_value = [0, 0, 0.5, 1]"})
    );
    let mat = ok!("render.contact_sheet", sheet_args("mat", true));
    assert_eq!(mat["cache"]["tiles_rendered"], 3, "{mat}");
    assert_eq!(
        rgb(&dir.join("mat.png")).as_raw(),
        fresh(&mut call, "mat_fresh").as_raw()
    );

    // Editing an image file on disk re-renders every shot.
    let tex = dir.join("texture.png");
    image::RgbImage::from_pixel(2, 2, image::Rgb([255, 0, 0]))
        .save(&tex)
        .unwrap();
    ok!(
        "script.run",
        json!({"code": format!(
            "D.images.load({})",
            serde_json::to_string(&tex.to_string_lossy()).unwrap()
        )})
    );
    ok!("render.contact_sheet", sheet_args("tex", true));
    let tex_warm = ok!("render.contact_sheet", sheet_args("tex", true));
    assert_eq!(tex_warm["cache"]["tiles_reused"], 3, "{tex_warm}");
    std::thread::sleep(std::time::Duration::from_millis(20));
    image::RgbImage::from_pixel(2, 2, image::Rgb([0, 255, 0]))
        .save(&tex)
        .unwrap();
    let tex_edit = ok!("render.contact_sheet", sheet_args("tex", true));
    assert_eq!(tex_edit["cache"]["tiles_rendered"], 3, "{tex_edit}");

    // Retiming a cut changes the two shots around it.
    ok!(
        "script.run",
        json!({"code": "C.scene.timeline_markers.get('s3').frame = 25"})
    );
    let cut = ok!("render.contact_sheet", sheet_args("cut", true));
    assert_eq!(cut["frames"], json!([6, 18, 28]), "{cut}");
    assert_eq!(
        reused(&cut),
        [
            ("s1".into(), 1, 0),
            ("s2".into(), 0, 1),
            ("s3".into(), 0, 1)
        ],
        "{cut}"
    );

    // Rebinding a camera re-renders that shot from the new camera.
    ok!(
        "script.run",
        json!({"code": "C.scene.timeline_markers.get('s1').camera = D.objects.get('CamB')"})
    );
    let rebind = ok!("render.contact_sheet", sheet_args("rebind", true));
    assert_eq!(reused(&rebind)[0], ("s1".into(), 0, 1), "{rebind}");
    let img = rgb(&dir.join("rebind.png"));
    assert_eq!(tile_colour(&img, 0), 2);
    assert_eq!(img.as_raw(), fresh(&mut call, "rebind_fresh").as_raw());

    // per_shot samples part centres, one row per shot.
    let multi = ok!(
        "render.contact_sheet",
        json!({"shots": true, "per_shot": 2, "preset": "scene", "tile_width": W, "tile_height": H})
    );
    assert_eq!(multi["frames"], json!([3, 8, 14, 21, 26, 29]), "{multi}");
    assert_eq!(
        (multi["cols"].clone(), multi["rows"].clone()),
        (json!(2), json!(3))
    );
    assert_eq!(multi["labels"][1], "s1 / CamB / 8");

    // Misuse is reported.
    let err = call(
        "render.contact_sheet",
        json!({"shots": true, "frames": [1]}),
    )
    .unwrap_err();
    assert_eq!(err.code, ErrorCode::ValidationError, "{err:?}");
    let err = call("render.contact_sheet", json!({"per_shot": 2})).unwrap_err();
    assert_eq!(err.code, ErrorCode::ValidationError, "{err:?}");
    ok!(
        "script.run",
        json!({"code": "for (const m of ['s1', 's2', 's3']) C.scene.timeline_markers.get(m).camera = null"})
    );
    let err = call("render.contact_sheet", json!({"shots": true})).unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidState, "{err:?}");

    let _ = std::fs::remove_dir_all(&dir);
}
