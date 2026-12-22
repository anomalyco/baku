//! Spatial queries over several frames: camera.fit across a frame range (one camera for the
//! union, per-frame report), exact (evaluated vertex) fitting against camera.project exact, and
//! camera.project (with and without objects) through marker-bound cameras. GPU-free.
//!
//! The ball's keys are written through the bpy binding in `script.run` (cargo feature
//! "script"), so the whole file needs it.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, ErrorCode};
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};

use crate::support;
use support::key_two;

struct T {
    eng: NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl T {
    fn call(&mut self, cmd: &str, params: Value) -> Result<Value, ba_protocol::CommandError> {
        self.handlers.dispatch(
            cmd,
            &params,
            &mut self.eng,
            &mut self.state,
            &mut self.cfg,
            &self.specs,
        )
    }

    fn ok(&mut self, cmd: &str, params: Value) -> Value {
        self.call(cmd, params.clone())
            .unwrap_or_else(|e| panic!("{cmd} {params} failed: {e:?}"))
    }

    fn reset_cam(&mut self) {
        self.ok(
            "script.run",
            json!({"code": r#"let ob = D.objects.get("Cam");
if (ob === null) {
  ob = D.objects.new("Cam", D.cameras.new("Cam"));
  C.scene.collection.objects.link(ob);
}
ob.location = [0, -10, 0];
ob.rotation_euler = Vector([0, 0, 0]).sub(ob.location).to_track_quat("-Z", "Y").to_euler();
ob.data.type = "PERSP";
ob.data.lens = 50;
C.scene.camera = ob;
return true;"#}),
        );
    }
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("not a number: {v}"))
}

fn close(v: &Value, want: f64, tol: f64, what: &str) {
    assert!((f(v) - want).abs() <= tol, "{what}: {v} != {want}");
}

/// Union [u0, v0, u1, v1] of the per-frame bounds of the first object.
fn union_bounds(p: &Value) -> [f64; 4] {
    let mut u = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for fr in p["per_frame"].as_array().unwrap() {
        let b = &fr["objects"][0]["bounds"];
        u = [
            u[0].min(f(&b[0])),
            u[1].min(f(&b[1])),
            u[2].max(f(&b[2])),
            u[3].max(f(&b[3])),
        ];
    }
    u
}

#[test]
fn spatial_queries_across_frames_and_marker_cameras() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut t = T {
        eng: NativeEngine::init_default(false).expect("ba_init failed"),
        handlers: HandlerRegistry::new(),
        specs: SpecRegistry::load_all(),
        state: SessionState::new("teartest-r2-spatial-frames"),
        cfg: BaConfig::default(),
    };
    t.ok("session.reset", json!({}));
    t.ok(
        "script.run",
        json!({"code": r#"C.scene.render.resolution_x = 1920;
C.scene.render.resolution_y = 1080;
C.scene.render.resolution_percentage = 50;
await bpy.ops.mesh.primitive_uv_sphere_add({radius: 1});
C.view_layer.objects.active.name = "Ball";
return true;"#}),
    );
    t.reset_cam();
    // A unit-radius ball moving from x=-2 (frame 1) to x=+2 (frame 48).
    // Keys are written through the bpy binding, so this test needs script.run.
    t.ok(
        "script.run",
        key_two("Ball", "location", 0, [(1.0, -2.0), (48.0, 2.0)]),
    );
    t.ok(
        "script.run",
        json!({"code": "C.scene.frame_current = 1; return true;"}),
    );
    let ends = json!({"frame_start": 1, "frame_end": 48, "frame_step": 47});
    let with = |extra: Value| {
        let mut p = ends.clone();
        for (k, v) in extra.as_object().unwrap() {
            p[k] = v.clone();
        }
        p
    };

    // --- camera.fit across the first and last frame: one position frames the union.
    let fit = t.ok(
        "camera.fit",
        with(json!({"objects": ["Ball"], "fill": 0.6, "fill_axis": "width", "apply": true})),
    );
    assert_eq!(fit["converged"], true);
    assert_eq!(fit["frame"], 1);
    assert_eq!(fit["frame_count"], 2);
    assert_eq!(fit["source"], "bounds");
    close(&fit["after"]["fill"], 0.6, 1e-5, "union width share");
    let rows = fit["per_frame"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    for r in rows {
        close(
            &r["visible_fraction"],
            1.0,
            1e-9,
            "each frame fully in frame",
        );
        assert_eq!(r["cropped"], json!([]));
        assert!(f(&r["fill"]) < 0.6, "one frame is part of the union");
    }
    let p = t.ok(
        "camera.project",
        with(json!({"objects": ["Ball"], "per_frame": true})),
    );
    let [u0, _, u1, _] = union_bounds(&p);
    assert!(
        (u1 - u0 - 0.6).abs() < 1e-4,
        "projected union width {}",
        u1 - u0
    );
    assert!(((u0 + u1) * 0.5 - 0.5).abs() < 1e-4, "union centred");
    // Lens mode fits the union too.
    let fit = t.ok(
        "camera.fit",
        with(json!({"objects": ["Ball"], "fill": 0.3, "fill_axis": "height", "mode": "lens"})),
    );
    close(&fit["after"]["fill"], 0.3, 1e-6, "lens union fill");
    assert_eq!(fit["fill_mode"], "union");
    assert!(fit.get("binding_frame").is_none());

    // --- fill_mode min_frame: every frame reaches the target (the ball spans a third of the
    // union's width at each end), the union stays in frame, the smallest frame is named.
    let frame_fills = |fit: &Value| -> Vec<f64> {
        fit["per_frame"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| f(&r["fill"]))
            .collect()
    };
    for mode in ["distance", "lens"] {
        t.reset_cam();
        let fit = t.ok(
            "camera.fit",
            with(json!({"objects": ["Ball"], "fill": 0.25, "fill_axis": "width", "fill_mode": "min_frame", "mode": mode})),
        );
        assert_eq!(fit["fill_mode"], "min_frame");
        assert_eq!(fit["converged"], true, "{fit}");
        let fills = frame_fills(&fit);
        let least = fills.iter().cloned().fold(f64::INFINITY, f64::min);
        assert!((least - 0.25).abs() < 1e-4, "{mode}: {fills:?}");
        assert!(fills.iter().all(|x| *x >= 0.25 - 1e-4), "{mode}: {fills:?}");
        let binding = fit["per_frame"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["frame"] == fit["binding_frame"])
            .unwrap_or_else(|| panic!("{mode}: binding_frame {fit}"));
        close(
            &binding["fill"],
            least,
            1e-5,
            "binding frame has the least fill",
        );
        for r in fit["per_frame"].as_array().unwrap() {
            close(
                &r["visible_fraction"],
                1.0,
                1e-9,
                "min_frame keeps frames in",
            );
        }
        assert!(fit.get("warnings").is_none(), "{fit}");
    }
    // Unreachable without cropping: 0.4 per frame needs the union 1.2 frames wide. The fit keeps
    // every frame in frame, falls short, and says so.
    for mode in ["distance", "lens"] {
        t.reset_cam();
        let fit = t.ok(
            "camera.fit",
            with(json!({"objects": ["Ball"], "fill": 0.4, "fill_axis": "width", "fill_mode": "min_frame", "mode": mode})),
        );
        assert_eq!(fit["converged"], false, "{mode}: {fit}");
        let fills = frame_fills(&fit);
        assert!(
            fills.iter().all(|x| *x < 0.4 && *x > 0.3),
            "{mode}: {fills:?}"
        );
        for r in fit["per_frame"].as_array().unwrap() {
            close(
                &r["visible_fraction"],
                1.0,
                1e-4,
                "short fit stays in frame",
            );
        }
        let warning = fit["warnings"][0].as_str().unwrap();
        assert!(
            warning.starts_with(&format!(
                "fill_mode min_frame: frame {} reaches only",
                fit["binding_frame"]
            )),
            "{warning}"
        );
    }

    // --- exact: fit the mesh silhouette, which camera.project exact then confirms.
    t.reset_cam();
    let fit = t.ok(
        "camera.fit",
        json!({"objects": ["Ball"], "frame": 1, "fill": 0.4, "fill_axis": "height", "exact": true, "apply": true}),
    );
    assert_eq!(fit["source"], "mesh");
    assert_eq!(fit["converged"], true, "{fit}");
    close(&fit["after"]["fill"], 0.4, 1e-4, "exact fit fill");
    let p = t.ok(
        "camera.project",
        json!({"objects": ["Ball"], "frame": 1, "exact": true}),
    );
    let b = &p["objects"][0]["bounds"];
    close(
        &json!(f(&b[3]) - f(&b[1])),
        0.4,
        1e-4,
        "projected exact height",
    );
    // A bounds fit to the same target leaves the silhouette short of it.
    t.reset_cam();
    t.ok(
        "camera.fit",
        json!({"objects": ["Ball"], "frame": 1, "fill": 0.4, "fill_axis": "height", "apply": true}),
    );
    let p = t.ok(
        "camera.project",
        json!({"objects": ["Ball"], "frame": 1, "exact": true}),
    );
    let b = &p["objects"][0]["bounds"];
    assert!(
        f(&b[3]) - f(&b[1]) < 0.39,
        "bounds fit leaves the silhouette smaller: {b}"
    );
    // Exact over both frames (distance) and lens: the union of the silhouettes hits the target.
    t.reset_cam();
    let fit = t.ok(
        "camera.fit",
        with(json!({"objects": ["Ball"], "fill": 0.5, "fill_axis": "width", "exact": true, "apply": true})),
    );
    assert_eq!(fit["converged"], true, "{fit}");
    let p = t.ok(
        "camera.project",
        with(json!({"objects": ["Ball"], "per_frame": true, "exact": true})),
    );
    let [u0, _, u1, _] = union_bounds(&p);
    assert!(
        (u1 - u0 - 0.5).abs() < 1e-4,
        "exact union width {}",
        u1 - u0
    );
    t.reset_cam();
    let fit = t.ok(
        "camera.fit",
        with(json!({"objects": ["Ball"], "fill": 0.5, "fill_axis": "width", "exact": true, "mode": "lens", "apply": true})),
    );
    close(&fit["after"]["fill"], 0.5, 1e-6, "exact lens fill");
    let p = t.ok(
        "camera.project",
        with(json!({"objects": ["Ball"], "per_frame": true, "exact": true})),
    );
    let [u0, _, u1, _] = union_bounds(&p);
    assert!(
        (u1 - u0 - 0.5).abs() < 1e-4,
        "exact lens union width {}",
        u1 - u0
    );

    // --- Marker-bound cameras: frames from 30 on render through Far.
    t.reset_cam();
    t.ok(
        "script.run",
        json!({"code": r#"const cam = D.cameras.new("Far");
const far = D.objects.new("Far", cam);
far.location = [0, -25, 3];
far.rotation_euler = Vector([0, 0, 0]).sub(far.location).to_track_quat("-Z", "Y").to_euler();
cam.lens = 35;
C.scene.collection.objects.link(far);
C.scene.timeline_markers.new("A", {frame: 1}).camera = D.objects.get("Cam");
C.scene.timeline_markers.new("B", {frame: 30}).camera = far;
return true;"#}),
    );
    let p = t.ok(
        "camera.project",
        with(json!({"objects": ["Ball"], "per_frame": true})),
    );
    assert_eq!(p["camera"], "Cam");
    assert_eq!(
        p["cameras"],
        json!([{"camera": "Cam", "frame_start": 1, "frame_end": 1}, {"camera": "Far", "frame_start": 48, "frame_end": 48}])
    );
    assert_eq!(p["per_frame"][0]["camera"], "Cam");
    assert_eq!(p["per_frame"][1]["camera"], "Far");
    for (i, (cam, frame)) in [("Cam", 1), ("Far", 48)].into_iter().enumerate() {
        let one = t.ok(
            "camera.project",
            json!({"objects": ["Ball"], "camera": cam, "frame": frame}),
        );
        assert_eq!(
            p["per_frame"][i]["objects"][0]["bounds"], one["objects"][0]["bounds"],
            "frame {frame} goes through {cam}"
        );
    }
    let v = t.ok("camera.project", json!({"frame": 40}));
    assert_eq!(v["camera"], "Far");
    let e = t
        .call("camera.fit", with(json!({"objects": ["Ball"]})))
        .unwrap_err();
    assert_eq!(e.code, ErrorCode::ValidationError);
    assert!(
        e.message.contains("Cam") && e.message.contains("Far"),
        "{}",
        e.message
    );
    let fit = t.ok("camera.fit", json!({"objects": ["Ball"], "frame": 40}));
    assert_eq!(fit["camera"], "Far");
    assert!(fit.get("per_frame").is_none());
}
