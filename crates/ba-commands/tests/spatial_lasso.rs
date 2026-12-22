//! End-to-end integration tests for `<image>.cam.json` sidecar emission in `render.frame`
//! and `render.contact_sheet` and 3D resolution via `spatial.lasso`.

use ba_commands::native_core_ops::geom::author;
use ba_commands::{HandlerRegistry, SessionState};
use ba_core::cam_sidecar::cam_sidecar_path;
use ba_core::dom::Kind;
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};
use std::fs;
use std::time::Instant;

fn as_vec3(v: &Value) -> [f64; 3] {
    let a = v.as_array().expect("vec3");
    [
        a[0].as_f64().unwrap(),
        a[1].as_f64().unwrap(),
        a[2].as_f64().unwrap(),
    ]
}

fn assert_close3(actual: [f64; 3], expected: [f64; 3], tol: f64, label: &str) {
    for i in 0..3 {
        assert!(
            (actual[i] - expected[i]).abs() <= tol,
            "{label}[{i}]: actual={actual:?}, expected={expected:?}, tol={tol}"
        );
    }
}

fn assert_valid_lasso_schema(specs: &SpecRegistry, result: &Value) {
    let spec = specs.get("spatial.lasso").expect("spatial.lasso spec");
    let errs = ba_spec::validate_params(result, &spec.result_schema);
    assert!(
        errs.is_empty(),
        "spatial.lasso result failed result_schema: {errs:?}\n{result}"
    );
    let structured = ba_mcp::result::tool_result(spec, result)["structuredContent"].clone();
    let mcp_errs = ba_spec::validate_params(&structured, &ba_mcp::tools::output_schema(spec));
    assert!(
        mcp_errs.is_empty(),
        "spatial.lasso structuredContent failed MCP outputSchema: {mcp_errs:?}\n{structured}"
    );
}

#[test]
fn render_frame_and_contact_sheet_sidecars_feed_spatial_lasso_end_to_end() {
    let mut engine = NativeEngine::init_default(false).expect("NativeEngine");
    engine.file_reset(256, 256, 4, 24).expect("file_reset");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("e2e-spatial-lasso");
    let mut cfg = BaConfig::default();

    let tmp = tempfile::tempdir().expect("tempdir");
    let dir = tmp.path();

    // Build deterministic scene: 2m cube at origin + 1m radius sphere at (3, 0, 0),
    // perspective front camera at (0, -6, 0) looking +Y, and ortho top camera at (0, 0, 8) looking -Z.
    author::create_mesh_object(
        &mut engine,
        "HeroCube",
        &author::cube(1.0),
        Some([0.0, 0.0, 0.0]),
    )
    .unwrap();
    author::create_mesh_object(
        &mut engine,
        "SideSphere",
        &author::uv_sphere(1.0, 128, 64),
        Some([3.0, 0.0, 0.0]),
    )
    .unwrap();

    let cam_persp_data = engine.create(Kind::Camera, "CamFrontPersp").unwrap();
    engine.set_json(cam_persp_data, "lens", json!(50.0)).unwrap();
    let cam_persp = engine
        .create_object("CamFrontPersp", Some(cam_persp_data))
        .unwrap();
    engine
        .set_json(cam_persp, "location", json!([0.0, -6.0, 0.0]))
        .unwrap();
    engine
        .set_json(
            cam_persp,
            "rotation_euler",
            json!([std::f64::consts::FRAC_PI_2, 0.0, 0.0]),
        )
        .unwrap();

    let cam_ortho_data = engine.create(Kind::Camera, "CamTopOrtho").unwrap();
    engine
        .set_json(cam_ortho_data, "type", json!("ORTHO"))
        .unwrap();
    engine
        .set_json(cam_ortho_data, "ortho_scale", json!(4.0))
        .unwrap();
    let cam_ortho = engine
        .create_object("CamTopOrtho", Some(cam_ortho_data))
        .unwrap();
    engine
        .set_json(cam_ortho, "location", json!([0.0, 0.0, 8.0]))
        .unwrap();
    engine
        .set_json(cam_ortho, "rotation_euler", json!([0.0, 0.0, 0.0]))
        .unwrap();

    let scene_handle = engine.active_scene().unwrap();
    engine
        .set_ptr(scene_handle, "camera", Some(cam_persp))
        .unwrap();

    // 1. Scratch-dir render (no 'path') MUST NOT write any .cam.json into scratch_dir.
    let scratch_render = handlers
        .dispatch(
            "render.frame",
            &json!({"preset": "workbench", "width": 128, "height": 128}),
            &mut engine,
            &mut state,
            &mut cfg,
            &specs,
        )
        .expect("scratch render.frame");
    let scratch_out = std::path::PathBuf::from(scratch_render["path"].as_str().unwrap());
    assert!(!cam_sidecar_path(&scratch_out).exists());
    let scratch_cam_files = fs::read_dir(&state.scratch_dir)
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().ends_with(".cam.json"))
        .count();
    assert_eq!(scratch_cam_files, 0, "scratch_dir must never gain .cam.json");

    // 2. Unsaved render.frame PNG emits <out>.cam.json (omitting scene_path & ortho_scale).
    let unsaved_png = dir.join("unsaved.png");
    handlers
        .dispatch(
            "render.frame",
            &json!({
                "preset": "workbench",
                "width": 256,
                "height": 256,
                "path": &unsaved_png
            }),
            &mut engine,
            &mut state,
            &mut cfg,
            &specs,
        )
        .expect("unsaved render.frame");
    let unsaved_cam_path = cam_sidecar_path(&unsaved_png);
    assert_eq!(unsaved_cam_path, dir.join("unsaved.png.cam.json"));
    assert!(unsaved_cam_path.is_file());
    let unsaved_cam: Value =
        serde_json::from_slice(&fs::read(&unsaved_cam_path).unwrap()).unwrap();
    assert_eq!(unsaved_cam["version"], 1);
    assert_eq!(unsaved_cam["width"], 256);
    assert_eq!(unsaved_cam["height"], 256);
    assert!(
        unsaved_cam.get("scene_path").is_none(),
        "unsaved scene must omit scene_path: {unsaved_cam}"
    );
    assert_eq!(unsaved_cam["panels"][0]["name"], "CamFrontPersp");
    assert_eq!(unsaved_cam["panels"][0]["rect_px"], json!([0, 0, 256, 256]));
    assert_eq!(unsaved_cam["panels"][0]["projection"], "perspective");
    assert!(unsaved_cam["panels"][0].get("ortho_scale").is_none());
    assert!(unsaved_cam["panels"][0]["fov_y_rad"].is_number());
    assert!(unsaved_cam["panels"][0]["view_plane"].is_array());

    // 3. Temporary 'view' override in render.frame is captured BEFORE restoring active camera!
    let view_png = dir.join("sphere_view.png");
    handlers
        .dispatch(
            "render.frame",
            &json!({
                "preset": "workbench",
                "width": 256,
                "height": 256,
                "view": {
                    "location": [3.0, -6.0, 0.0],
                    "target": [3.0, 0.0, 0.0],
                    "lens": 50.0
                },
                "path": &view_png
            }),
            &mut engine,
            &mut state,
            &mut cfg,
            &specs,
        )
        .expect("view render.frame");
    let t0 = Instant::now();
    let sphere_lasso = handlers
        .dispatch(
            "spatial.lasso",
            &json!({
                "image": &view_png,
                "rect": [0.49, 0.49, 0.51, 0.51]
            }),
            &mut engine,
            &mut state,
            &mut cfg,
            &specs,
        )
        .expect("spatial.lasso on view render");
    let sphere_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(sphere_ms < 15.0, "spatial.lasso took {sphere_ms:.2} ms");
    assert_valid_lasso_schema(&specs, &sphere_lasso);
    assert_eq!(sphere_lasso["hit"], true);
    assert_eq!(sphere_lasso["hit_objects"][0]["name"], "SideSphere");
    assert_close3(as_vec3(&sphere_lasso["center"]), [3.0, -1.0, 0.0], 1e-3, "sphere center");
    assert_close3(as_vec3(&sphere_lasso["nearest"]), [3.0, -1.0, 0.0], 1e-3, "sphere nearest");
    assert_close3(as_vec3(&sphere_lasso["normal"]), [0.0, -1.0, 0.0], 1e-3, "sphere normal");

    // Verify fallback discovery of <stem>.cam.json when <image>.cam.json is renamed.
    let stem_cam = view_png.with_extension("cam.json");
    fs::rename(cam_sidecar_path(&view_png), &stem_cam).unwrap();
    let fallback_lasso = handlers
        .dispatch(
            "spatial.lasso",
            &json!({
                "image": &view_png,
                "rect": [0.49, 0.49, 0.51, 0.51]
            }),
            &mut engine,
            &mut state,
            &mut cfg,
            &specs,
        )
        .expect("fallback stem.cam.json discovery");
    assert_eq!(fallback_lasso["hit"], true);
    assert_eq!(fallback_lasso["hit_objects"][0]["name"], "SideSphere");

    // 4. Save .blend, then render multi-camera contact sheet (CamFrontPersp + CamTopOrtho)
    //    with title strip, label band above tiles, and custom gutter!
    let saved_blend = dir.join("scene.blend");
    handlers
        .dispatch(
            "session.save",
            &json!({"path": &saved_blend}),
            &mut engine,
            &mut state,
            &mut cfg,
            &specs,
        )
        .expect("session.save");

    let sheet_png = dir.join("multi_sheet.png");
    let sheet_res = handlers
        .dispatch(
            "render.contact_sheet",
            &json!({
                "preset": "workbench",
                "cols": 2,
                "tile_width": 240,
                "tile_height": 240,
                "gutter": 6,
                "title": "Turntable Review",
                "label_position": "above",
                "path": &sheet_png
            }),
            &mut engine,
            &mut state,
            &mut cfg,
            &specs,
        )
        .expect("render.contact_sheet");
    let sheet_cam_path = cam_sidecar_path(&sheet_png);
    assert!(sheet_cam_path.is_file());
    let sheet_cam: Value = serde_json::from_slice(&fs::read(&sheet_cam_path).unwrap()).unwrap();
    let cells_json: Value =
        serde_json::from_slice(&fs::read(sheet_res["cells"].as_str().unwrap()).unwrap()).unwrap();

    assert_eq!(sheet_cam["version"], 1);
    assert_eq!(sheet_cam["width"], sheet_res["width"]);
    assert_eq!(sheet_cam["height"], sheet_res["height"]);
    assert_eq!(
        sheet_cam["scene_path"],
        json!(saved_blend.to_string_lossy())
    );
    let panels = sheet_cam["panels"].as_array().unwrap();
    assert_eq!(panels.len(), 2);
    // Cameras are sorted alphabetically in per-camera contact sheet: CamFrontPersp, CamTopOrtho.
    assert_eq!(panels[0]["name"], "CamFrontPersp");
    assert_eq!(panels[0]["projection"], "perspective");
    assert!(panels[0].get("ortho_scale").is_none());
    assert!(panels[0]["fov_y_rad"].is_number());
    assert_eq!(panels[0]["rect_px"], cells_json["cells"][0]["rect"]);

    assert_eq!(panels[1]["name"], "CamTopOrtho");
    assert_eq!(panels[1]["projection"], "ortho");
    assert_eq!(panels[1]["ortho_scale"], 4.0);
    assert!(panels[1].get("fov_y_rad").is_none());
    assert_eq!(panels[1]["rect_px"], cells_json["cells"][1]["rect"]);

    // Lasso in Panel 0 center -> hits HeroCube front face y = -1.0, normal [0, -1, 0].
    let r0: [u32; 4] = serde_json::from_value(panels[0]["rect_px"].clone()).unwrap();
    let p0_cx = f64::from(r0[0]) + 0.5 * f64::from(r0[2]);
    let p0_cy = f64::from(r0[1]) + 0.5 * f64::from(r0[3]);
    let crop0 = dir.join("crop_panel0.png");
    let hit0 = handlers
        .dispatch(
            "spatial.lasso",
            &json!({
                "image": &sheet_png,
                "polygon_px": [
                    [p0_cx - 12.0, p0_cy - 12.0],
                    [p0_cx + 12.0, p0_cy - 12.0],
                    [p0_cx + 12.0, p0_cy + 12.0],
                    [p0_cx - 12.0, p0_cy + 12.0]
                ],
                "out_crop": &crop0,
                "note": "fix front bevel"
            }),
            &mut engine,
            &mut state,
            &mut cfg,
            &specs,
        )
        .expect("lasso panel 0");
    assert_valid_lasso_schema(&specs, &hit0);
    assert_eq!(hit0["hit"], true);
    assert_eq!(hit0["panel"], "CamFrontPersp");
    assert_eq!(hit0["hit_objects"][0]["name"], "HeroCube");
    assert_close3(as_vec3(&hit0["center"]), [0.0, -1.0, 0.0], 1e-3, "sheet panel 0 center");
    assert_close3(as_vec3(&hit0["normal"]), [0.0, -1.0, 0.0], 1e-6, "sheet panel 0 normal");
    assert!(crop0.is_file());
    assert_eq!(hit0["out_path"], json!(crop0.to_string_lossy()));
    let hit0_prompt = hit0["agent_prompt"].as_str().unwrap();
    assert!(
        hit0_prompt.contains("Objects: HeroCube (100.0% of lasso rays, 100.0% hit share)"),
        "{hit0_prompt}"
    );
    assert!(hit0_prompt.contains("
Surface Hit Center: ["), "{hit0_prompt}");
    assert!(hit0_prompt.contains("
Nearest Surface Hit: ["), "{hit0_prompt}");
    assert!(hit0_prompt.contains("
Surface Normal: ["), "{hit0_prompt}");
    assert!(hit0_prompt.contains("
Surface Hit BBox: min ["), "{hit0_prompt}");
    assert!(hit0_prompt.contains("
Surface Hit Radius: "), "{hit0_prompt}");

    // Lasso in Panel 1 center -> hits HeroCube top face z = +1.0, normal [0, 0, 1].
    let r1: [u32; 4] = serde_json::from_value(panels[1]["rect_px"].clone()).unwrap();
    let p1_cx = f64::from(r1[0]) + 0.5 * f64::from(r1[2]);
    let p1_cy = f64::from(r1[1]) + 0.5 * f64::from(r1[3]);
    let hit1 = handlers
        .dispatch(
            "spatial.lasso",
            &json!({
                "image": &sheet_png,
                "polygon_px": [
                    [p1_cx - 12.0, p1_cy - 12.0],
                    [p1_cx + 12.0, p1_cy - 12.0],
                    [p1_cx + 12.0, p1_cy + 12.0],
                    [p1_cx - 12.0, p1_cy + 12.0]
                ]
            }),
            &mut engine,
            &mut state,
            &mut cfg,
            &specs,
        )
        .expect("lasso panel 1");
    assert_valid_lasso_schema(&specs, &hit1);
    assert_eq!(hit1["hit"], true);
    assert_eq!(hit1["panel"], "CamTopOrtho");
    assert_eq!(hit1["hit_objects"][0]["name"], "HeroCube");
    assert_close3(as_vec3(&hit1["center"]), [0.0, 0.0, 1.0], 1e-3, "sheet panel 1 center");
    assert_close3(as_vec3(&hit1["normal"]), [0.0, 0.0, 1.0], 1e-6, "sheet panel 1 normal");

    // 5. Reset session to completely empty: spatial.lasso auto-loads cam_meta.scene_path
    //    via a temporary NativeEngine WITHOUT mutating or dirtying the active session!
    handlers
        .dispatch(
            "session.reset",
            &json!({}),
            &mut engine,
            &mut state,
            &mut cfg,
            &specs,
        )
        .expect("session.reset");
    assert_eq!(engine.document().ids("OB").count(), 0);
    assert!(!state.dirty);

    let auto_scene_hit = handlers
        .dispatch(
            "spatial.lasso",
            &json!({
                "image": &sheet_png,
                "polygon_px": [
                    [p1_cx - 10.0, p1_cy - 10.0],
                    [p1_cx + 10.0, p1_cy - 10.0],
                    [p1_cx + 10.0, p1_cy + 10.0],
                    [p1_cx - 10.0, p1_cy + 10.0]
                ]
            }),
            &mut engine,
            &mut state,
            &mut cfg,
            &specs,
        )
        .expect("auto scene_path lasso");
    assert_valid_lasso_schema(&specs, &auto_scene_hit);
    assert_eq!(auto_scene_hit["hit"], true);
    assert_eq!(auto_scene_hit["hit_objects"][0]["name"], "HeroCube");
    assert_close3(
        as_vec3(&auto_scene_hit["center"]),
        [0.0, 0.0, 1.0],
        1e-3,
        "auto scene_path center",
    );
    assert_eq!(
        engine.document().ids("OB").count(),
        0,
        "temporary scene load must not mutate active session"
    );
    assert!(!state.dirty);
}