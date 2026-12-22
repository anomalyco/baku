//! Spatial queries against known geometry: camera.project / camera.fit and scene.overlaps.
//! Projection is checked against analytic values. Prints per-query latency. GPU-free.
//! The scene is built through script.run's bpy binding, so the file needs "script".

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};
use std::time::Instant;

use crate::support;
use support::key_two;

fn close(a: &Value, b: f64, tol: f64, what: &str) {
    let v = a
        .as_f64()
        .unwrap_or_else(|| panic!("{what}: not a number: {a}"));
    assert!((v - b).abs() <= tol, "{what}: {v} != {b}");
}

fn close_rect(a: &Value, b: &Value, tol: f64, what: &str) {
    for i in 0..4 {
        close(&a[i], b[i].as_f64().unwrap(), tol, &format!("{what}[{i}]"));
    }
}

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

    /// Fixture setup through script.run's bpy binding.
    fn script(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code}))["result"].clone()
    }

    /// Warm median of 25 runs, in milliseconds.
    fn lat(&mut self, cmd: &str, params: Value) -> f64 {
        let mut ms: Vec<f64> = (0..25)
            .map(|_| {
                let t = Instant::now();
                self.ok(cmd, params.clone());
                t.elapsed().as_secs_f64() * 1000.0
            })
            .collect();
        ms.sort_by(f64::total_cmp);
        let median = ms[ms.len() / 2];
        eprintln!("latency {cmd} {params}: {median:.3} ms");
        median
    }
}

#[test]
fn spatial_queries_match_analytic_geometry() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut t = T {
        eng: NativeEngine::init_default(false).expect("ba_init failed"),
        handlers: HandlerRegistry::new(),
        specs: SpecRegistry::load_all(),
        state: SessionState::new("teartest-r2-spatial"),
        cfg: BaConfig::default(),
    };

    t.ok("session.reset", json!({}));
    // Camera at y=-10 looking along +Y: camera x = world x, camera y = world z, depth = y + 10.
    t.script(
        r#"C.scene.render.resolution_x = 1920;
C.scene.render.resolution_y = 1080;
C.scene.render.resolution_percentage = 50;
const cam = D.cameras.new("Cam");
const camOb = D.objects.new("Cam", cam);
camOb.location = [0, -10, 0];
camOb.rotation_euler = Vector([0, 0, 0]).sub(camOb.location).to_track_quat("-Z", "Y").to_euler();
cam.lens = 50;
C.scene.collection.objects.link(camOb);
C.scene.camera = camOb;
for (const [name, loc] of [["Box", [0, 0, 0]], ["Edge", [4, 0, 0]],
                           ["Far", [50, 0, 0]], ["Behind", [0, -20, 0]]]) {
  await bpy.ops.mesh.primitive_cube_add({size: 2, location: loc});
  C.view_layer.objects.active.name = name;
}
return true;"#,
    );

    // --- camera.project, analytic: nearest face at depth 9, half view 0.36 x 0.2025 at depth 1.
    let p = t.ok(
        "camera.project",
        json!({"objects": ["Box", "Edge", "Far", "Behind"]}),
    );
    assert_eq!(p["camera"], "Cam");
    assert_eq!(p["resolution"], json!([960, 540]));
    // The camera the projection used, once: its optics and where it is.
    let info = &p["camera_info"];
    assert_eq!(info["type"], "PERSP", "{info}");
    assert_eq!(info["lens"], 50.0, "{info}");
    assert_eq!(info["sensor_fit"], "AUTO", "{info}");
    assert_eq!(info["sensor_width"], 36.0, "{info}");
    assert_eq!(info["clip_start"], 0.1, "{info}");
    close(&info["matrix_world"][1][3], -10.0, 1e-9, "camera y");
    let rows = p["objects"].as_array().unwrap();
    let (u, v) = ((1.0 / 9.0) / 0.72, (1.0 / 9.0) / 0.405);
    let b = &rows[0];
    close_rect(
        &b["bounds"],
        &json!([0.5 - u, 0.5 - v, 0.5 + u, 0.5 + v]),
        1e-5,
        "Box bounds",
    );
    close_rect(
        &b["pixels"],
        &json!([
            (0.5 - u) * 960.0,
            (0.5 - v) * 540.0,
            (0.5 + u) * 960.0,
            (0.5 + v) * 540.0
        ]),
        1e-3,
        "Box pixels",
    );
    close(&b["visible_fraction"], 1.0, 1e-9, "Box visible");
    close(&b["frame_coverage"], 4.0 * u * v, 1e-5, "Box coverage");
    close(&b["distance"], 10.0, 1e-5, "Box distance");
    assert_eq!(b["depth"], json!([9.0, 11.0]));
    assert_eq!(b["cropped"], json!([]));
    assert_eq!(b["in_frame"], true);
    let e = &rows[1];
    assert_eq!(e["cropped"], json!(["right"]));
    let e_u0 = 0.5 + (3.0 / 11.0) / 0.72;
    let e_u1 = 0.5 + (5.0 / 9.0) / 0.72;
    close(&e["bounds"][0], e_u0, 1e-5, "Edge u0");
    close(&e["bounds"][2], e_u1, 1e-5, "Edge u1");
    close(
        &e["visible_fraction"],
        (1.0 - e_u0) / (e_u1 - e_u0),
        1e-5,
        "Edge visible",
    );
    assert_eq!(rows[2]["in_frame"], false);
    assert_eq!(rows[2]["visible_fraction"], 0.0);
    assert_eq!(rows[3]["behind_camera"], true);
    assert_eq!(rows[3]["bounds"], Value::Null);

    // --- Frame range: Box slides from x=0 (frame 1) to x=6 (frame 11) and leaves the frame.
    // Keys are written through the bpy binding, so the range needs script.run.
    #[cfg(feature = "script")]
    {
        t.ok(
            "script.run",
            key_two("Box", "location", 0, [(1.0, 0.0), (11.0, 6.0)]),
        );
        t.ok(
            "script.run",
            json!({"code": "C.scene.frame_current = 1; return true;"}),
        );
        let p = t.ok(
            "camera.project",
            json!({"objects": ["Box"], "frame_start": 1, "frame_end": 11, "per_frame": true}),
        );
        assert_eq!(p["frame_count"], 11);
        let s = &p["objects"][0];
        close(
            &s["visible_fraction"]["max"],
            1.0,
            1e-9,
            "range visible max",
        );
        close(
            &s["visible_fraction"]["min"],
            0.0,
            1e-9,
            "range visible min",
        );
        close(&s["bounds"][0], 0.5 - u, 1e-5, "range union u0");
        let in_frame = s["frames_in_frame"].as_u64().unwrap();
        assert!((5..11).contains(&in_frame), "frames_in_frame {in_frame}");
        assert_eq!(s["cropped"], json!(["right"]));
        assert_eq!(p["per_frame"].as_array().unwrap().len(), 11);
        close(
            &p["per_frame"][10]["objects"][0]["bounds"][0],
            0.5 + (5.0 / 11.0) / 0.72,
            1e-5,
            "frame 11 u0",
        );
        let scene = t.ok("scene.inspect", json!({}));
        assert_eq!(scene["frame_current"], 1, "frame restored");
    }

    // --- camera.project without objects: in-frame renderable objects, largest coverage first.
    let vis = t.ok("camera.project", json!({}));
    let names: Vec<&str> = vis["objects"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, vec!["Box", "Edge"]);
    assert_eq!(vis["candidates"], 4);
    // Over a range: in frame at any frame, by largest coverage; limit keeps the count.
    let range = t.ok(
        "camera.project",
        json!({"frame_start": 1, "frame_end": 3, "limit": 1}),
    );
    assert_eq!(range["visible_count"], 2);
    assert_eq!(range["objects"].as_array().unwrap().len(), 1);
    assert_eq!(range["objects"][0]["name"], "Box");
    t.script(r#"D.objects.get("Edge").hide_render = true; return true;"#);
    let vis = t.ok("camera.project", json!({}));
    assert_eq!(vis["visible_count"], 1);
    t.script(r#"D.objects.get("Edge").hide_render = false; return true;"#);

    // --- lookup errors name the param and how to fix it, like other object lookups.
    let e = t
        .call(
            "camera.project",
            json!({"camera": "Nope", "objects": ["Box"]}),
        )
        .unwrap_err();
    assert_eq!(e.code, ba_protocol::ErrorCode::NotFound);
    assert_eq!(e.message, "Camera 'Nope' not found");
    assert!(e.fix_hint.unwrap_or_default().contains("'camera'"));
    let e = t
        .call("scene.overlaps", json!({"objects": ["Box", "Ghost"]}))
        .unwrap_err();
    assert_eq!(e.message, "Object(s) not found: Ghost");

    // --- camera.fit: dry run leaves the camera alone; apply writes it; lens mode zooms.
    t.state.dirty = false;
    let fit = t.ok("camera.fit", json!({"objects": ["Box"], "fill": 0.5}));
    assert!(
        !t.state.dirty,
        "a dry-run camera.fit must not mark the session dirty"
    );
    assert_eq!(fit["converged"], true);
    close(&fit["after"]["fill"], 0.5, 1e-5, "fit fill");
    close(
        &fit["after"]["bounds"][0],
        0.5 - 0.5
            * (fit["after"]["bounds"][2].as_f64().unwrap()
                - fit["after"]["bounds"][0].as_f64().unwrap()),
        1e-5,
        "fit centred",
    );
    let cam = t.ok("scene.object_inspect", json!({"name": "Cam"}));
    close(
        &cam["world_matrix"][1][3],
        -10.0,
        1e-5,
        "dry run kept camera",
    );
    let fit = t.ok(
        "camera.fit",
        json!({"objects": ["Box"], "fill": 0.5, "apply": true}),
    );
    assert!(
        t.state.dirty,
        "an applied camera.fit marks the session dirty"
    );
    let cam = t.ok("scene.object_inspect", json!({"name": "Cam"}));
    for i in 0..3 {
        close(
            &cam["world_matrix"][i][3],
            fit["after"]["location"][i].as_f64().unwrap(),
            1e-4,
            "applied location",
        );
    }
    let p = t.ok("camera.project", json!({"objects": ["Box"]}));
    let bb = &p["objects"][0]["bounds"];
    let fill = (bb[2].as_f64().unwrap() - bb[0].as_f64().unwrap())
        .max(bb[3].as_f64().unwrap() - bb[1].as_f64().unwrap());
    assert!(
        (fill - 0.5).abs() < 1e-4,
        "projected fill after apply {fill}"
    );
    let fit = t.ok(
        "camera.fit",
        json!({"objects": ["Box"], "fill": 0.3, "mode": "lens", "apply": true}),
    );
    let lens = t.script(r#"return D.cameras.get("Cam").lens;"#);
    close(
        &lens,
        fit["after"]["lens"].as_f64().unwrap(),
        1e-3,
        "applied lens",
    );
    let p = t.ok("camera.project", json!({"objects": ["Box"]}));
    let bb = &p["objects"][0]["bounds"];
    let fill = (bb[2].as_f64().unwrap() - bb[0].as_f64().unwrap())
        .max(bb[3].as_f64().unwrap() - bb[1].as_f64().unwrap());
    assert!(
        (fill - 0.3).abs() < 1e-4,
        "projected fill after lens fit {fill}"
    );
    // fill_axis width: fill is the share of the frame width, in both modes.
    for mode in ["distance", "lens"] {
        let fit = t.ok(
            "camera.fit",
            json!({"objects": ["Box"], "fill": 0.6, "fill_axis": "width", "mode": mode}),
        );
        assert_eq!(fit["fill_axis"], "width");
        let b = &fit["after"]["bounds"];
        close(
            &json!(b[2].as_f64().unwrap() - b[0].as_f64().unwrap()),
            0.6,
            1e-4,
            "width share after a width fit",
        );
        close(
            &fit["after"]["fill"],
            0.6,
            1e-4,
            "fill reports the width share",
        );
    }
    let e = t
        .call(
            "camera.fit",
            json!({"objects": ["Box"], "fill_axis": "diagonal"}),
        )
        .unwrap_err();
    assert_eq!(e.code, ba_protocol::ErrorCode::ValidationError);

    // --- scene.overlaps: Inner inside Box, Touch crossing Box, Diag only box-overlapping.
    t.script(
        r#"async function cube(name, loc, scale, rotZ) {
  await bpy.ops.mesh.primitive_cube_add({size: 2, location: loc});
  const ob = C.view_layer.objects.active;
  ob.name = name;
  if (scale !== undefined) ob.scale = scale;
  if (rotZ !== undefined) ob.rotation_euler = [0, 0, rotZ];
  return ob;
}
await cube("Inner", [0, 0, 0], [0.2, 0.2, 0.2]);
await cube("Touch", [1.5, 0.3, 0.2]);
await cube("Diag", [1.9, 1.9, 0], undefined, Math.PI / 4);
return true;"#,
    );
    let set = json!(["Box", "Inner", "Touch", "Diag"]);
    let o = t.ok("scene.overlaps", json!({"objects": set}));
    let pair_names = |o: &Value| -> Vec<(String, String)> {
        o["pairs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                let (a, b) = (
                    r["a"].as_str().unwrap().to_string(),
                    r["b"].as_str().unwrap().to_string(),
                );
                if a < b { (a, b) } else { (b, a) }
            })
            .collect()
    };
    let aabb = pair_names(&o);
    for want in [("Box", "Inner"), ("Box", "Touch"), ("Box", "Diag")] {
        assert!(
            aabb.contains(&(want.0.into(), want.1.into())),
            "aabb pairs {aabb:?} miss {want:?}"
        );
    }
    let bt = o["pairs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["a"] == "Box" && r["b"] == "Touch")
        .unwrap();
    close(
        &bt["aabb_overlap_volume"],
        0.5 * 1.7 * 1.8,
        1e-5,
        "Box/Touch overlap volume",
    );
    close(
        &bt["aabb_overlap_fraction"],
        0.5 * 1.7 * 1.8 / 8.0,
        1e-5,
        "Box/Touch overlap fraction",
    );
    let o = t.ok("scene.overlaps", json!({"objects": set, "exact": true}));
    let exact = pair_names(&o);
    assert!(exact.contains(&("Box".into(), "Touch".into())), "{exact:?}");
    assert!(exact.contains(&("Box".into(), "Inner".into())), "{exact:?}");
    assert!(!exact.contains(&("Box".into(), "Diag".into())), "{exact:?}");
    for r in o["pairs"].as_array().unwrap() {
        if r["b"] == "Inner" {
            assert_eq!(r["contained"], "b_in_a");
            assert_eq!(r["intersecting_tris"], 0);
        }
        if r["b"] == "Touch" {
            assert!(r["intersecting_tris"].as_u64().unwrap() > 0);
            close(
                &r["intersection"]["min"][0],
                0.5,
                1e-4,
                "intersection x min",
            );
            close(
                &r["intersection"]["max"][0],
                1.0,
                1e-4,
                "intersection x max",
            );
        }
    }
    let o = t.ok(
        "scene.overlaps",
        json!({"objects": ["Touch"], "against": ["Box", "Diag"], "exact": true}),
    );
    let names = pair_names(&o);
    assert!(names.contains(&("Box".into(), "Touch".into())), "{names:?}");
    assert!(
        o["pairs"]
            .as_array()
            .unwrap()
            .iter()
            .all(|r| r["a"] == "Touch" || r["b"] == "Touch")
    );
    // Box is keyed to x=6 at frame 11, away from Touch (keys need script.run).
    #[cfg(feature = "script")]
    {
        let o = t.ok(
            "scene.overlaps",
            json!({"objects": ["Box", "Touch"], "frame": 11, "exact": true}),
        );
        assert_eq!(o["overlap_count"], 0);
        assert!(o.get("gaps").is_none());
    }
    // gap: non-overlapping checked pairs with their bounding-box distance, nearest first; in
    // exact mode a box-overlapping pair whose meshes do not intersect is at 0.
    t.script(
        r#"for (const [name, loc] of [["GapA", [20, 0, 0]], ["GapB", [23, 4, 0]]]) {
  await bpy.ops.mesh.primitive_cube_add({size: 2, location: loc});
  C.view_layer.objects.active.name = name;
}
return true;"#,
    );
    let o = t.ok(
        "scene.overlaps",
        json!({"objects": ["GapA", "GapB", "Touch"], "gap": true}),
    );
    assert_eq!(o["overlap_count"], 0);
    let gaps = o["gaps"].as_array().unwrap();
    assert_eq!(gaps.len(), 3, "{o}");
    assert_eq!(
        (gaps[0]["a"].as_str(), gaps[0]["b"].as_str()),
        (Some("GapA"), Some("GapB"))
    );
    close(
        &gaps[0]["distance"],
        5f64.sqrt(),
        1e-5,
        "GapA/GapB box distance",
    );
    assert!(gaps[1]["distance"].as_f64() <= gaps[2]["distance"].as_f64());
    let o = t.ok(
        "scene.overlaps",
        json!({"objects": ["Box", "Diag", "GapA"], "gap": true, "exact": true, "limit": 1}),
    );
    assert_eq!(o["overlap_count"], 0, "{o}");
    assert_eq!(
        o["gaps"],
        json!([{"a": "Box", "b": "Diag", "distance": 0.0}]),
        "{o}"
    );
    t.script(
        r#"for (const name of ["GapA", "GapB"]) D.objects.remove(D.objects.get(name));
return true;"#,
    );

    // --- A floor crossing the near plane: camera 2 m above a 200 m plane, looking along it.
    // Bounds and exact agree (the near-plane crossings of the mesh edges count), the floor
    // covers the frame below its far edge, and visible_fraction is taken over view angles.
    t.script(
        r#"const cam = D.cameras.new("FloorCam");
const ob = D.objects.new("FloorCam", cam);
ob.location = [0, 0, 2];
ob.rotation_euler = Vector([0, 100, 2]).sub(ob.location).to_track_quat("-Z", "Y").to_euler();
cam.lens = 50;
C.scene.collection.objects.link(ob);
await bpy.ops.mesh.primitive_plane_add({size: 200});
C.view_layer.objects.active.name = "Floor";
return true;"#,
    );
    let hy = 0.36 * 540.0 / 960.0;
    let v1 = 0.5 - 0.02 / (2.0 * hy);
    let across = f64::atan(0.36) / f64::atan(1000.0);
    let up = (f64::atan(-0.02) - f64::atan(-hy)) / (f64::atan(-0.02) - f64::atan(-20.0));
    for exact in [false, true] {
        let p = t.ok(
            "camera.project",
            json!({"camera": "FloorCam", "objects": ["Floor"], "exact": exact}),
        );
        let f = &p["objects"][0];
        let what = if exact { "exact" } else { "bounds" };
        assert_eq!(f["clipped"], json!(["near"]), "{what}");
        assert!(
            f["note"]
                .as_str()
                .unwrap()
                .starts_with("Crosses the near plane"),
            "{what}: {f}"
        );
        assert_eq!(f["in_frame"], true, "{what}");
        close(&f["bounds"][3], v1, 1e-5, &format!("{what} far edge"));
        close(&f["frame_coverage"], v1, 1e-5, &format!("{what} coverage"));
        close(
            &f["visible_fraction"],
            across * up,
            1e-5,
            &format!("{what} visible"),
        );
    }
    // Range summaries carry the note too; rows in front of the camera do not.
    let p = t.ok(
        "camera.project",
        json!({"camera": "FloorCam", "objects": ["Floor"], "frame_start": 1, "frame_end": 2}),
    );
    assert!(p["objects"][0]["note"].is_string(), "{p}");
    for frames in [json!({}), json!({"frame_start": 1, "frame_end": 2})] {
        let mut params = json!({"camera": "Cam", "objects": ["Box"]});
        params
            .as_object_mut()
            .unwrap()
            .extend(frames.as_object().unwrap().clone());
        let p = t.ok("camera.project", params);
        assert_eq!(p["objects"][0]["clipped"], json!([]), "{p}");
        assert!(p["objects"][0].get("note").is_none(), "{p}");
    }
    t.script(
        r#"for (const name of ["Floor", "FloorCam"]) D.objects.remove(D.objects.get(name));
return true;"#,
    );

    // --- Latency (warm, median of 25 runs).
    let objects = vis_names(&t.eng);
    t.lat("camera.project", json!({"objects": ["Box", "Edge"]}));
    t.lat("camera.project", json!({"objects": ["Box"], "exact": true}));
    t.lat(
        "camera.project",
        json!({"objects": ["Box"], "frame_start": 1, "frame_end": 11}),
    );
    t.lat("camera.project", json!({}));
    t.lat("camera.fit", json!({"objects": ["Box"]}));
    t.lat("scene.overlaps", json!({}));
    t.lat("scene.overlaps", json!({"objects": objects, "exact": true}));
}

fn vis_names(eng: &NativeEngine) -> Vec<String> {
    let raw = eng.scene_inspect_json().unwrap();
    let v: Value = serde_json::from_str(&raw).unwrap();
    v["objects"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|o| o["name"].as_str().map(str::to_string))
                .filter(|n| n != "Cam" && n != "Peg")
                .collect()
        })
        .unwrap_or_default()
}
