//! camera.fit with points: the camera from 2D-3D correspondences. A parented camera with lens
//! shift and a non-default rotation mode is moved and zoomed away from a known pose; the solve
//! recovers that pose and lens from pixels that bpy_extras' world_to_camera_view gives at it
//! (so the solve's projection is the one scripts and camera.project use), reports it as the
//! camera's own properties, and apply writes exactly those. What cannot determine a camera is
//! refused with the reason. GPU-free, on the shared engine.
#![cfg(feature = "script")]

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError};
use ba_spec::SpecRegistry;
use blender_sys::{BlenderEngine, shared_engine};
use serde_json::{Value, json};

struct Session<'a> {
    eng: &'a BlenderEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl<'a> Session<'a> {
    fn new(eng: &'a BlenderEngine, name: &str) -> Self {
        let mut s = Self {
            eng,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new(name),
            cfg: BaConfig::default(),
        };
        s.ok("session.reset", json!({}));
        s
    }

    fn call(&mut self, cmd: &str, params: Value) -> Result<Value, CommandError> {
        self.handlers.dispatch(
            cmd,
            &params,
            self.eng,
            &mut self.state,
            &mut self.cfg,
            &self.specs,
        )
    }

    fn ok(&mut self, cmd: &str, params: Value) -> Value {
        self.call(cmd, params.clone())
            .unwrap_or_else(|e| panic!("{cmd} {params} failed: {e:?}"))
    }

    fn script(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code}))["result"].take()
    }
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap_or_else(|| panic!("not a list: {v}"))
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn close(a: &Value, b: &Value, tol: f64, what: &str) {
    let (a, b) = (floats(a), floats(b));
    assert_eq!(a.len(), b.len(), "{what}: {a:?} vs {b:?}");
    for (x, y) in a.iter().zip(&b) {
        assert!((x - y).abs() <= tol, "{what}: {a:?} vs {b:?}");
    }
}

/// A rig empty carrying a camera (rotation mode YXZ, shift, sensor fit VERTICAL), twelve world
/// points around the origin, and their pixels from the camera at its true pose.
const BUILD: &str = r#"import { world_to_camera_view } from 'bpy_extras.object_utils';
const s = C.scene;
s.render.resolution_x = 640; s.render.resolution_y = 480; s.render.resolution_percentage = 100;
const rig = D.objects.new("Rig", null); s.collection.objects.link(rig);
rig.location = [1.0, -2.0, 0.5]; rig.rotation_euler = [0.0, 0.0, 0.4];
const cd = D.cameras.new("Cam");
cd.lens = 38.0; cd.shift_x = 0.06; cd.shift_y = -0.04; cd.sensor_fit = "VERTICAL"; cd.sensor_height = 24.0;
const cam = D.objects.new("Cam", cd); s.collection.objects.link(cam);
cam.parent = rig; cam.rotation_mode = "YXZ";
cam.location = [3.0, -6.0, 2.5]; cam.rotation_euler = [1.2, 0.3, 0.35];
s.camera = cam;
const me = D.meshes.new("Box");
me.from_pydata([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0], [-1, -1, 1.5], [1, -1, 1.5], [1, 1, 1.5], [-1, 1, 1.5]], [], []);
const box = D.objects.new("Box", me); s.collection.objects.link(box);
box.location = [0.5, 0.5, 0.0];
C.view_layer.update();
const world = [[0, 0, 0], [2, 0, 0], [0, 2, 0], [-1.5, 1, 0.2], [1, -1.5, 1.8], [-0.5, -0.8, 2.4],
               [2.2, 1.7, 0.9], [-1.8, -1.2, 1.1], [0.4, 2.6, 2.0]];
const pixel = (co) => { const v = world_to_camera_view(s, cam, Vector(co)); return [v.x * 640, (1 - v.y) * 480]; };
const truth = { location: cam.location.toArray(), rotation: cam.rotation_euler.toArray(), lens: cd.lens,
  points: world.map((w) => ({ world: w, pixel: pixel(w) })),
  vertices: [0, 2, 6].map((i) => ({ object: "Box", vertex: i, pixel: pixel(box.matrix_world.matmul(me.vertices[i].co).toArray()) })) };
// The start: moved, turned and zoomed away from the truth.
cam.location = [2.2, -7.5, 1.6]; cam.rotation_euler = [1.05, 0.15, 0.6]; cd.lens = 30.0;
C.view_layer.update();
return truth;"#;

#[test]
fn points_solve_recovers_a_known_camera_and_apply_writes_it() {
    shared_engine(false, |eng| {
        let mut s = Session::new(eng, "teartest-camera-fit-points");
        let truth = s.script(BUILD);
        let mut points: Vec<Value> = truth["points"].as_array().unwrap().clone();
        points.extend(truth["vertices"].as_array().unwrap().iter().cloned());

        let dry = s.ok(
            "camera.fit",
            json!({"points": points, "solve": "pose_lens"}),
        );
        assert_eq!(dry["applied"], json!(false), "{dry}");
        assert_eq!(dry["rotation_mode"], json!("YXZ"), "{dry}");
        assert!(dry["rms_px"].as_f64().unwrap() < 1e-3, "{dry}");
        assert!(dry["rms_px_before"].as_f64().unwrap() > 10.0, "{dry}");
        assert_eq!(dry["residual_px"].as_array().unwrap().len(), 12, "{dry}");
        // The camera's own (parent-space) properties, as they were at the truth.
        close(&dry["location"], &truth["location"], 1e-4, "location");
        close(
            &dry["rotation_euler"],
            &truth["rotation"],
            1e-4,
            "rotation_euler",
        );
        assert!((dry["lens"].as_f64().unwrap() - 38.0).abs() < 1e-3, "{dry}");
        // A dry run leaves the camera where it was.
        let unchanged =
            s.script("return [C.scene.camera.location.toArray(), C.scene.camera.data.lens];");
        close(
            &unchanged[0],
            &json!([2.2, -7.5, 1.6]),
            1e-6,
            "dry run location",
        );

        let applied = s.ok(
            "camera.fit",
            json!({"points": points, "solve": "pose_lens", "apply": true}),
        );
        assert_eq!(applied["applied"], json!(true), "{applied}");
        let now = s.script(
            "const c = C.scene.camera; return [c.location.toArray(), c.rotation_euler.toArray(), c.data.lens];",
        );
        // apply writes what the dry run reported.
        close(&now[0], &dry["location"], 1e-4, "applied location");
        close(&now[1], &dry["rotation_euler"], 1e-4, "applied rotation");
        assert!((now[2].as_f64().unwrap() - dry["lens"].as_f64().unwrap()).abs() < 1e-3);
        // From the solved camera the points are already at their pixels.
        let again = s.ok("camera.fit", json!({"points": points, "solve": "pose"}));
        assert!(again["rms_px_before"].as_f64().unwrap() < 1e-3, "{again}");

        // Lens alone, the pose kept: zoom back to the true focal length from the true pose.
        s.script("C.scene.camera.data.lens = 50.0; return 0;");
        let lens = s.ok("camera.fit", json!({"points": points, "solve": "lens"}));
        assert!(
            (lens["lens"].as_f64().unwrap() - 38.0).abs() < 1e-3,
            "{lens}"
        );
        close(
            &lens["location"],
            &truth["location"],
            1e-4,
            "lens solve keeps the location",
        );
    });
}

#[test]
fn points_solve_refuses_what_does_not_determine_a_camera() {
    shared_engine(false, |eng| {
        let mut s = Session::new(eng, "teartest-camera-fit-points-refusals");
        let truth = s.script(BUILD);
        let points = truth["points"].as_array().unwrap().clone();
        let reason = |s: &mut Session, params: Value| -> String {
            let e = s
                .call("camera.fit", params.clone())
                .err()
                .unwrap_or_else(|| panic!("{params} answered"));
            format!("{:?} {}", e.code, e.message)
        };
        let few = reason(&mut s, json!({"points": points[..3]}));
        assert!(few.contains("at least 4"), "{few}");
        // Points on one plane (z = 0) with the lens free.
        let flat: Vec<Value> = points
            .iter()
            .filter(|p| p["world"][2].as_f64() == Some(0.0))
            .cloned()
            .collect();
        let mut flat6 = flat.clone();
        flat6.extend(flat.iter().map(|p| {
            let mut q = p.clone();
            q["world"][0] = json!(p["world"][0].as_f64().unwrap() + 0.5);
            q
        }));
        let plane = reason(&mut s, json!({"points": flat6, "solve": "pose_lens"}));
        assert!(plane.contains("one plane"), "{plane}");
        let line: Vec<Value> = (0..5)
            .map(|i| json!({"world": [i as f64, 0.0, 0.0], "pixel": [100.0 + 10.0 * i as f64, 200.0]}))
            .collect();
        let on_line = reason(&mut s, json!({"points": line}));
        assert!(on_line.contains("one line"), "{on_line}");
        let mixed = reason(&mut s, json!({"points": points, "objects": ["Box"]}));
        assert!(mixed.contains("objects"), "{mixed}");
        let vertex = reason(
            &mut s,
            json!({"points": [{"object": "Box", "vertex": 99, "pixel": [1, 1]}]}),
        );
        assert!(vertex.contains("vertex 99"), "{vertex}");
    });
}
