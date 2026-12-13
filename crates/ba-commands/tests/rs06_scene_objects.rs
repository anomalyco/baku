//! RS-06 integration test: the kept scene/object/mesh commands on one in-process Blender.
//! The scene is built through script.run's bpy binding (object.create and the other object.*
//! commands are gone); scene.inspect, scene.object_inspect, scene.validate, scene.overlaps and
//! mesh.bmesh_ops are the subjects.
//! The scene is built through script.run's bpy binding, so this needs the crate's `script` feature.
#![cfg(feature = "script")]

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::SpecRegistry;
use blender_sys::{BlenderEngine, shared_engine};
use serde_json::{Value, json};

struct Harness<'a> {
    eng: &'a BlenderEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl<'a> Harness<'a> {
    fn new(eng: &'a BlenderEngine) -> Self {
        Self {
            eng,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new("test-rs06"),
            cfg: BaConfig::default(),
        }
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

    fn run(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code}))
    }
}

fn close(a: f64, b: f64, eps: f64) -> bool {
    (a - b).abs() <= eps
}

fn assert_vec3(value: &Value, expected: [f64; 3], eps: f64) {
    let arr = value.as_array().expect("expected array");
    assert_eq!(arr.len(), 3);
    for (i, e) in expected.iter().enumerate() {
        let got = arr[i].as_f64().unwrap();
        assert!(
            close(got, *e, eps),
            "component {i}: got {got}, want {e} ({value})"
        );
    }
}

fn issue_codes(value: &Value) -> Vec<String> {
    value["issues"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|i| i["code"].as_str().map(str::to_string))
        .collect()
}

const BUILD: &str = r#"function cube(name) {
  const me = D.meshes.new(name);
  me.from_pydata([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], [], [[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]);
  const ob = D.objects.new(name, me);
  C.scene.collection.objects.link(ob);
  return ob;
}
cube('C1');
const cam = D.objects.new('Cam', D.cameras.new('Cam'));
C.scene.collection.objects.link(cam);
cam.location = [0, -6, 2];
C.scene.camera = cam;
const key = D.objects.new('Key', D.lights.new('Key', 'AREA'));
C.scene.collection.objects.link(key);
key.location = [3, -3, 4];
const parent = D.objects.new('P', null);
C.scene.collection.objects.link(parent);
parent.location = [5, 0, 0];
const kid = cube('Kid0');
kid.parent = parent;
kid.location = [1, 2, 3];
return D.objects.length;"#;

#[test]
fn rs06_scene_object_and_mesh() {
    // Blender can only be initialised once per process, and the overlaps test below needs the
    // same engine, so both run on the one shared engine.
    shared_engine(|eng| {
        let mut h = Harness::new(eng);
        // The engine starts on Blender's own startup scene; the empty-scene check needs a reset.
        h.ok("session.reset", json!({}));
        scene_object_and_mesh(&mut h);
    });
}

fn scene_object_and_mesh(h: &mut Harness<'_>) {
    let names = h.handlers.names();
    for expected in [
        "scene.inspect",
        "scene.object_inspect",
        "scene.validate",
        "scene.overlaps",
        "mesh.bmesh_ops",
    ] {
        assert!(
            names.iter().any(|n| n == expected),
            "missing handler {expected}"
        );
    }
    // The deleted object commands are gone from the registry.
    for gone in [
        "object.create",
        "object.transform",
        "object.set",
        "object.delete",
        "object.duplicate",
        "object.join",
        "object.drop",
        "mesh.from_data",
        "mesh.vertex_groups",
    ] {
        assert!(
            !names.iter().any(|n| n == gone),
            "{gone} must not be registered"
        );
    }

    // Empty scene: no camera is an error.
    let v = h.ok("scene.validate", json!({}));
    assert_eq!(v["ok"], false);
    assert!(issue_codes(&v).contains(&"missing_camera".to_string()));

    h.ok("session.reset", json!({}));
    h.run(BUILD);

    // --- scene.inspect -----------------------------------------------------
    let overview = h.ok("scene.inspect", json!({}));
    assert!(overview.get("objects").is_none(), "{overview}");
    assert_eq!(overview["counts"]["MESH"], json!(2), "{overview}");
    assert_eq!(overview["counts"]["CAMERA"], json!(1), "{overview}");
    assert_eq!(overview["counts"]["LIGHT"], json!(1), "{overview}");
    assert_eq!(overview["counts"]["EMPTY"], json!(1), "{overview}");
    assert_eq!(overview["objects_total"], json!(5), "{overview}");
    assert_eq!(overview["camera"], json!("Cam"), "{overview}");

    let rows = h.ok(
        "scene.inspect",
        json!({"type_filter": ["MESH"], "detail": true}),
    );
    let listed: Vec<&str> = rows["objects"]
        .as_array()
        .expect("rows")
        .iter()
        .filter_map(|row| row["name"].as_str())
        .collect();
    assert_eq!(listed, vec!["C1", "Kid0"], "{rows}");
    let c1 = rows["objects"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["name"] == "C1")
        .unwrap();
    assert_eq!(c1["type"], json!("MESH"));
    assert_vec3(&c1["location"], [0.0, 0.0, 0.0], 1e-6);
    assert_eq!(c1["parent"], Value::Null);
    assert_eq!(c1["hide_render"], json!(false));

    // --- scene.object_inspect ---------------------------------------------
    let detail = h.ok("scene.object_inspect", json!({"name": "C1"}));
    assert_eq!(detail["type"], json!("MESH"));
    assert_eq!(detail["mesh"]["vertices"], json!(8), "{detail}");
    assert_eq!(detail["mesh"]["edges"], json!(12), "{detail}");
    assert_eq!(detail["mesh"]["polygons"], json!(6), "{detail}");
    assert_vec3(&detail["world_bbox"]["min"], [-1.0, -1.0, -1.0], 1e-5);
    assert_vec3(&detail["world_bbox"]["max"], [1.0, 1.0, 1.0], 1e-5);

    let kid = h.ok("scene.object_inspect", json!({"name": "Kid0"}));
    assert_eq!(kid["parent"], json!("P"), "{kid}");
    assert_vec3(&kid["transform"]["location"], [1.0, 2.0, 3.0], 1e-6);
    assert_vec3(
        &json!([
            kid["world_matrix"][0][3],
            kid["world_matrix"][1][3],
            kid["world_matrix"][2][3]
        ]),
        [6.0, 2.0, 3.0],
        1e-5,
    );

    // --- scene.validate ----------------------------------------------------
    let report = h.ok("scene.validate", json!({}));
    assert!(
        !issue_codes(&report).contains(&"missing_camera".to_string()),
        "{report}"
    );
    // The camera renders no light? The area light is there; the meshes have no material.
    assert!(report["issues"].as_array().unwrap().len() >= 2, "{report}");

    // --- mesh.bmesh_ops ----------------------------------------------------
    let out = h.ok(
        "mesh.bmesh_ops",
        json!({"object": "C1", "ops": [{"op": "subdivide", "cuts": 1}]}),
    );
    assert_eq!(out["object"], json!("C1"));
    assert!(out["vertices"].as_u64().unwrap() > 8, "{out}");
    assert!(out["edges"].as_u64().unwrap() > 12, "{out}");
    assert!(out["polygons"].as_u64().unwrap() > 6, "{out}");
    let err = h
        .call(
            "mesh.bmesh_ops",
            json!({"object": "Missing", "ops": [{"op": "subdivide"}]}),
        )
        .unwrap_err();
    assert_eq!(err.code, ErrorCode::NotFound);
    let err = h
        .call(
            "mesh.bmesh_ops",
            json!({"object": "Cam", "ops": [{"op": "subdivide"}]}),
        )
        .unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidState, "{err:?}");
}

#[test]
fn rs06_vertex_selection_limits_deformation_and_smoothing() {
    shared_engine(|eng| {
        let mut h = Harness::new(eng);
        let read = "const points = []; for (const v of D.objects.get('B').data.vertices) \
                    points.push(v.co.toArray()); return points;";
        for op in [
            json!({"op":"gaussian_deform", "radius":2.0, "delta":0.1, "selection":{"verts":[0]}}),
            json!({"op":"smooth", "iterations":2, "factor":0.5, "selection":{"verts":[0]}}),
        ] {
            h.ok("session.reset", json!({}));
            h.run("bpy.ops.mesh.primitive_cube_add(); C.active_object.name = 'B';");
            let before = h.run(read);
            h.ok("mesh.bmesh_ops", json!({"object":"B", "ops":[op]}));
            let after = h.run(read);
            let a = before["result"].as_array().unwrap();
            let b = after["result"].as_array().unwrap();
            assert_eq!(a.len(), 8);
            assert_ne!(a[0], b[0], "{op}");
            assert_eq!(a[1..], b[1..], "{op}");
        }

        // Resolve against the current mesh, clear tags between steps, and treat [] as none.
        h.ok(
            "mesh.bmesh_ops",
            json!({"object":"B","ops":[{"op":"subdivide","cuts":1}]}),
        );
        let before = h.run(read);
        h.ok(
            "mesh.bmesh_ops",
            json!({"object":"B","ops":[
                {"op":"gaussian_deform","radius":2.0,"delta":0.1,"selection":{"indices":[8,8]}},
                {"op":"smooth","selection":{"verts":[]}}
            ]}),
        );
        let after = h.run(read);
        let a = before["result"].as_array().unwrap();
        let b = after["result"].as_array().unwrap();
        assert_eq!(a.len(), b.len());
        for i in 0..a.len() {
            assert_eq!(a[i] != b[i], i == 8);
        }

        // A bad index must not commit an earlier edit in the same pipeline.
        let bad = json!({"object":"B","ops":[
            {"op":"smooth","selection":"all"},
            {"op":"gaussian_deform","delta":0.1,"selection":{"verts":[a.len()]}}
        ]});
        assert!(h.call("mesh.bmesh_ops", bad).is_err());
        assert_eq!(h.run(read)["result"], after["result"]);
    });
}

/// Each bmesh op entry is checked against its own op's parameters (the command schema lists
/// only the op names): the inputs accepted and refused are the same as when the schema held
/// every op, and a refusal names the parameters the op takes.
#[test]
fn rs06_bmesh_ops_checks_each_op_against_its_params() {
    shared_engine(|eng| {
        let mut h = Harness::new(eng);
        h.ok("session.reset", json!({}));
        h.run("bpy.ops.mesh.primitive_cube_add(); C.active_object.name = 'B';");
        for good in [
            json!([{"op": "subdivide", "cuts": 2, "smoothness": 0.5, "selection": "all"}]),
            json!([{"op": "extrude", "offset": [0, 0, 1], "selection": {"faces": [0, 1]}}]),
            json!([{"op": "bevel", "offset": 0.02, "segments": 3, "affect": "VERTICES"}]),
            json!([{"op": "scale_verts", "scale": 2}, {"op": "scale_verts", "scale": [1, 2, 3]}]),
            json!([{"op": "transform", "scale": [1, 1, 2], "rotate_degrees": [0, 0, 90]}]),
            json!([{"op": "gaussian_deform", "center": [0, 0, 1], "radius": 0.5}]),
            json!([{"op": "merge_by_distance", "distance": 0.001}, {"op": "recalc_normals"}]),
            json!([{"op": "set_smooth_shading", "smooth": false, "selection": {"indices": [3]}}]),
        ] {
            h.ok("mesh.bmesh_ops", json!({"object": "B", "ops": good}));
        }
        for bad in [
            json!([{"op": "bevel", "cuts": 2}]),
            json!([{"op": "subdivide", "cuts": 0}]),
            json!([{"op": "scale_verts", "scale": [1, 2]}]),
            json!([{"op": "extrude", "selection": "some"}]),
            json!([{"op": "extrude", "selection": {"loops": [0]}}]),
            json!([{"op": "recalc_normals"}, {"op": "smooth", "factor": "x"}]),
            json!([{"op": "spin"}]),
            json!([{"op": 3}]),
            json!([{"cuts": 2}]),
            json!([]),
        ] {
            let err = h
                .call("mesh.bmesh_ops", json!({"object": "B", "ops": bad.clone()}))
                .unwrap_err();
            assert_eq!(err.code, ErrorCode::ValidationError, "{bad}: {err:?}");
        }
        let err = h
            .call(
                "mesh.bmesh_ops",
                json!({"object": "B", "ops": [{"op": "subdivide"}, {"op": "bevel", "cuts": 2}]}),
            )
            .unwrap_err();
        let details = err.details.clone().unwrap_or_default();
        assert_eq!(details["index"], 1, "{err:?}");
        assert_eq!(details["op"], "bevel", "{err:?}");
        let accepted: Vec<&str> = details["accepted"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .collect();
        for name in [
            "offset",
            "segments",
            "affect",
            "profile",
            "clamp_overlap",
            "selection",
        ] {
            assert!(accepted.contains(&name), "{name} missing from {accepted:?}");
            assert!(
                err.fix_hint.as_deref().unwrap_or_default().contains(name),
                "{err:?}"
            );
        }
        assert!(!accepted.contains(&"cuts"), "{accepted:?}");
        assert!(
            details["errors"][0]
                .as_str()
                .unwrap()
                .starts_with("params.ops[1].cuts"),
            "{err:?}"
        );
    });
}

#[test]
fn rs06_scene_overlaps_reports_box_pairs() {
    shared_engine(|eng| {
        let mut h = Harness::new(eng);
        scene_overlaps_reports_box_pairs(&mut h);
    });
}

fn scene_overlaps_reports_box_pairs(h: &mut Harness<'_>) {
    h.ok("session.reset", json!({}));
    h.run(
        "function cube(name, at) {\
           const me = D.meshes.new(name);\
           me.from_pydata([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], [], [[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]);\
           const ob = D.objects.new(name, me);\
           C.scene.collection.objects.link(ob);\
           ob.location = at;\
           return ob;\
         }\
         cube('A', [0, 0, 0]);\
         cube('B', [1, 0, 0]);\
         cube('C', [8, 0, 0]);\
         return 1",
    );

    let report = h.ok("scene.overlaps", json!({}));
    assert_eq!(report["mode"], json!("aabb"));
    assert_eq!(report["objects_checked"], json!(3), "{report}");
    let pairs: Vec<(String, String)> = report["pairs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            (
                p["a"].as_str().unwrap().to_string(),
                p["b"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    assert!(
        pairs.contains(&("A".to_string(), "B".to_string())),
        "{report}"
    );
    assert!(
        !pairs
            .iter()
            .any(|(a, b)| (a == "A" && b == "C") || (a == "C" && b == "A")),
        "{report}"
    );

    // Moving B clear of A leaves no overlap; gap reports the clearance.
    h.run("D.objects.get('B').location = [20, 0, 0]; return 1");
    let report = h.ok("scene.overlaps", json!({"gap": true}));
    assert_eq!(report["overlap_count"], json!(0), "{report}");
    let gaps = report["gaps"].as_array().unwrap();
    assert!(
        gaps.iter()
            .any(|g| { (g["a"] == "A" && g["b"] == "B") || (g["a"] == "B" && g["b"] == "A") }),
        "{report}"
    );
}
