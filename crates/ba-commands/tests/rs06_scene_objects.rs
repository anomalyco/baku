//! RS-06 integration test: the kept scene/object/mesh commands on one in-process Blender.
//! The scene is built through script.run's bpy binding (object.create and the other object.*
//! commands are gone); scene.inspect, scene.object_inspect, scene.validate, scene.overlaps and
//! mesh.bmesh_ops are the subjects.
//! The scene is built through script.run's bpy binding, so this needs the crate's `script` feature.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::SpecRegistry;
use crate::support::{NativeEngine, shared_engine};
use serde_json::{Value, json};

struct Harness<'a> {
    eng: &'a mut NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl<'a> Harness<'a> {
    fn new(eng: &'a mut NativeEngine) -> Self {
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

// --- mesh.bmesh_ops selections ---------------------------------------------------------------

/// Object B's geometry: vertex coordinates, face vertex cycles and normals, edges as vertex
/// pairs, and face smooth flags.
const SNAP: &str = "const me = D.objects.get('B').data; return {\
    verts: Array.from(me.vertices).map(v => v.co.toArray()),\
    faces: Array.from(me.polygons).map(p => Array.from(p.vertices)),\
    normals: Array.from(me.polygons).map(p => p.normal.toArray()),\
    edges: Array.from(me.edges).map(e => Array.from(e.vertices)),\
    smooth: Array.from(me.polygons).map(p => p.use_smooth)};";

/// The fixtures, each the object B: a cube (8/12/6); three quads, two sharing an edge and one
/// apart; a strip of two quads plus one apart; two pairs of close vertices on wire edges.
const FIXTURES: &str = "const fixture = (name) => {\
    if (name === 'cube') { bpy.ops.mesh.primitive_cube_add(); C.active_object.name = 'B'; return; }\
    const me = D.meshes.new('M');\
    if (name === 'quads') me.from_pydata([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[1,0,0],[2,0,0],[2,1,0],[1,1,0],[4,0,0],[5,0,0],[5,1,0],[4,1,0]], [], [[0,1,2,3],[4,5,6,7],[8,9,10,11]]);\
    else if (name === 'strip') me.from_pydata([[0,0,0],[1,0,0],[2,0,0],[0,1,0],[1,1,0],[2,1,0],[4,0,0],[5,0,0],[5,1,0],[4,1,0]], [], [[0,1,4,3],[1,2,5,4],[6,7,8,9]]);\
    else if (name === 'pairs') me.from_pydata([[0,0,0],[0,0,0.0001],[3,0,0],[3,0,0.0001],[1,0,0],[2,0,0]], [[0,4],[1,4],[2,5],[3,5]], []);\
    const ob = D.objects.new('B', me); C.scene.collection.objects.link(ob); };";

const FLIP: &str =
    "const me = D.objects.get('B').data; me.polygons[0].flip(); me.polygons[1].flip();";

fn fixture(h: &mut Harness, name: &str) -> Value {
    h.ok("session.reset", json!({}));
    h.run(&format!("{FIXTURES} fixture('{name}');"));
    snap(h)
}

fn snap(h: &mut Harness) -> Value {
    h.run(SNAP)["result"].clone()
}

fn bmesh(h: &mut Harness, ops: Value) -> Result<Value, CommandError> {
    h.call("mesh.bmesh_ops", json!({"object": "B", "ops": ops}))
}

fn with_selection(op: &Value, selection: Value) -> Value {
    let mut op = op.clone();
    op["selection"] = selection;
    op
}

fn arr(v: &Value) -> &Vec<Value> {
    v.as_array().expect("array")
}

fn counts(s: &Value) -> (usize, usize, usize) {
    (
        arr(&s["verts"]).len(),
        arr(&s["edges"]).len(),
        arr(&s["faces"]).len(),
    )
}

fn indices(v: &Value) -> Vec<usize> {
    arr(v)
        .iter()
        .map(|i| i.as_u64().unwrap() as usize)
        .collect()
}

/// What every op shares, on `name` changed by `prepare` first: omitted and 'all' give the same
/// result and change the mesh, an empty list of `kind` changes nothing, and every bad selection
/// (out of range, two keys, none, not an integer, a kind the op cannot use) fails with
/// VALIDATION_ERROR and leaves the mesh as it was, also after a valid op in the same call.
fn shared_selection_checks(
    h: &mut Harness,
    name: &str,
    prepare: &str,
    op: &Value,
    kind: &str,
    refused: &[&str],
) {
    let start = |h: &mut Harness| {
        fixture(h, name);
        if !prepare.is_empty() {
            h.run(prepare);
        }
        snap(h)
    };
    let before = start(h);
    bmesh(h, json!([op])).unwrap();
    let omitted = snap(h);
    assert_ne!(omitted, before, "{op} without selection changes nothing");
    start(h);
    bmesh(h, json!([with_selection(op, json!("all"))])).unwrap();
    assert_eq!(snap(h), omitted, "{op}: 'all' differs from omitted");

    start(h);
    bmesh(h, json!([with_selection(op, json!({kind: []}))])).unwrap();
    assert_eq!(
        snap(h),
        before,
        "{op}: an empty {kind} list changed the mesh"
    );

    let count = match kind {
        "verts" => arr(&before["verts"]).len(),
        "edges" => arr(&before["edges"]).len(),
        _ => arr(&before["faces"]).len(),
    };
    let mut bad = vec![
        (json!({kind: [count]}), Some("out of range")),
        (json!({kind: [0], "indices": [0]}), None),
        (json!({}), None),
        (json!({kind: [0.5]}), None),
    ];
    for other in refused {
        bad.push((json!({*other: [0]}), Some("cannot name")));
    }
    for (selection, says) in bad {
        for prefix in [
            vec![],
            vec![json!({"op": "transform", "translate": [1, 0, 0]})],
        ] {
            start(h);
            let mut ops = prefix.clone();
            ops.push(with_selection(op, selection.clone()));
            let err = bmesh(h, json!(ops)).unwrap_err();
            assert_eq!(err.code, ErrorCode::ValidationError, "{selection}: {err:?}");
            if let Some(says) = says {
                let at = format!("ops[{}] {}", prefix.len(), op["op"].as_str().unwrap());
                assert!(
                    err.message.contains(&at) && err.message.contains(says),
                    "{selection}: {}",
                    err.message
                );
            }
            assert_eq!(snap(h), before, "{op} with {selection} changed the mesh");
        }
    }
}

#[test]
fn rs06_bmesh_subdivide_selection() {
    shared_engine(|eng| {
        let mut h = Harness::new(eng);
        let op = json!({"op": "subdivide", "cuts": 1});
        let before = fixture(&mut h, "cube");
        bmesh(&mut h, json!([with_selection(&op, json!({"edges": [0]}))])).unwrap();
        let after = snap(&mut h);
        // One new vertex, at the middle of edge 0; the cube's own vertices stay.
        assert_eq!(arr(&after["verts"]).len(), 9, "{after}");
        assert_eq!(
            arr(&after["verts"])[..8],
            arr(&before["verts"])[..],
            "{after}"
        );
        let e = indices(&before["edges"][0]);
        for i in 0..3 {
            let mid = (before["verts"][e[0]][i].as_f64().unwrap()
                + before["verts"][e[1]][i].as_f64().unwrap())
                / 2.0;
            assert!(
                close(after["verts"][8][i].as_f64().unwrap(), mid, 1e-6),
                "{after}"
            );
        }
        // A face maps to its edges: a grid in the remote quad only.
        let before = fixture(&mut h, "quads");
        bmesh(&mut h, json!([with_selection(&op, json!({"faces": [2]}))])).unwrap();
        let after = snap(&mut h);
        assert_eq!(
            (arr(&after["verts"]).len(), arr(&after["faces"]).len()),
            (17, 6),
            "{after}"
        );
        assert_eq!(
            arr(&after["faces"])[..2],
            arr(&before["faces"])[..2],
            "{after}"
        );
        shared_selection_checks(&mut h, "cube", "", &op, "edges", &["verts"]);
    });
}

#[test]
fn rs06_bmesh_triangulate_selection() {
    shared_engine(|eng| {
        let mut h = Harness::new(eng);
        let op = json!({"op": "triangulate"});
        let before = fixture(&mut h, "quads");
        bmesh(&mut h, json!([with_selection(&op, json!({"faces": [2]}))])).unwrap();
        let after = snap(&mut h);
        let faces = arr(&after["faces"]);
        assert_eq!(faces.len(), 4, "{after}");
        assert_eq!(faces[..2], arr(&before["faces"])[..2], "{after}");
        assert!(faces[2..].iter().all(|f| arr(f).len() == 3), "{after}");
        assert_eq!(after["verts"], before["verts"]);
        shared_selection_checks(&mut h, "quads", "", &op, "faces", &["verts", "edges"]);
    });
}

#[test]
fn rs06_bmesh_recalc_normals_selection() {
    shared_engine(|eng| {
        let mut h = Harness::new(eng);
        let op = json!({"op": "recalc_normals"});
        let fresh = fixture(&mut h, "cube");
        h.run(FLIP);
        let flipped = snap(&mut h);
        bmesh(&mut h, json!([with_selection(&op, json!({"faces": [0]}))])).unwrap();
        let after = snap(&mut h);
        // Face 0 points out again; face 1, not selected, stays reversed.
        let normal = |s: &Value, f: usize| -> [f64; 3] {
            [0, 1, 2].map(|i| s["normals"][f][i].as_f64().unwrap())
        };
        assert_vec3(&after["normals"][0], normal(&fresh, 0), 1e-6);
        assert_vec3(&after["normals"][1], normal(&flipped, 1), 1e-6);
        assert_eq!(arr(&after["faces"])[1..], arr(&flipped["faces"])[1..]);
        shared_selection_checks(&mut h, "cube", FLIP, &op, "faces", &["verts", "edges"]);
    });
}

#[test]
fn rs06_bmesh_merge_by_distance_selection() {
    shared_engine(|eng| {
        let mut h = Harness::new(eng);
        let op = json!({"op": "merge_by_distance", "distance": 0.001});
        // Both vertices of the first pair and one of the second: only the first pair welds.
        // Edges map to their vertices (0-4, 1-4, 2-5: vertices 0, 1, 2, 4, 5).
        for selection in [json!({"verts": [0, 1, 2]}), json!({"edges": [0, 1, 2]})] {
            let before = fixture(&mut h, "pairs");
            bmesh(&mut h, json!([with_selection(&op, selection.clone())])).unwrap();
            let after = snap(&mut h);
            assert_eq!(arr(&after["verts"]).len(), 5, "{selection}: {after}");
            for kept in [2, 3, 4, 5] {
                assert!(
                    arr(&after["verts"]).contains(&before["verts"][kept]),
                    "{selection}: {after}"
                );
            }
        }
        shared_selection_checks(&mut h, "pairs", "", &op, "verts", &[]);
    });
}

#[test]
fn rs06_bmesh_bevel_selection() {
    shared_engine(|eng| {
        let mut h = Harness::new(eng);
        let op = json!({"op": "bevel", "offset": 0.05, "segments": 2});
        let before = fixture(&mut h, "cube");
        let e = indices(&before["edges"][0]);
        bmesh(&mut h, json!([with_selection(&op, json!({"edges": [0]}))])).unwrap();
        let after = snap(&mut h);
        assert_eq!(counts(&after), (12, 18, 8), "{after}");
        for (i, v) in arr(&before["verts"]).iter().enumerate() {
            assert_eq!(
                arr(&after["verts"]).contains(v),
                !e.contains(&i),
                "vertex {i}: {after}"
            );
        }
        let vop = json!({"op": "bevel", "offset": 0.05, "segments": 2, "affect": "VERTICES"});
        fixture(&mut h, "cube");
        bmesh(&mut h, json!([with_selection(&vop, json!({"verts": [0]}))])).unwrap();
        let after = snap(&mut h);
        assert_eq!(counts(&after), (14, 21, 9), "{after}");
        for (i, v) in arr(&before["verts"]).iter().enumerate() {
            assert_eq!(
                arr(&after["verts"]).contains(v),
                i != 0,
                "vertex {i}: {after}"
            );
        }
        // A vertex selection in edge mode names the parameter that bevels vertices.
        fixture(&mut h, "cube");
        let err = bmesh(&mut h, json!([with_selection(&op, json!({"verts": [0]}))])).unwrap_err();
        assert!(err.message.contains("affect: 'VERTICES'"), "{err:?}");
        shared_selection_checks(&mut h, "cube", "", &op, "edges", &["verts"]);
        shared_selection_checks(&mut h, "cube", "", &vop, "verts", &[]);
    });
}

#[test]
fn rs06_bmesh_extrude_selection() {
    shared_engine(|eng| {
        let mut h = Harness::new(eng);
        let op = json!({"op": "extrude", "offset": [0, 0, 1]});
        // A face extrudes as a region with its edges (four walls, the old cap gone), an edge into
        // a strip, a vertex into a wire.
        for (selection, expect) in [
            (json!({"faces": [0]}), (12, 20, 10)),
            (json!({"indices": [0]}), (12, 20, 10)),
            (json!({"edges": [0]}), (10, 15, 7)),
            (json!({"verts": [0]}), (9, 13, 6)),
        ] {
            let before = fixture(&mut h, "cube");
            bmesh(&mut h, json!([with_selection(&op, selection.clone())])).unwrap();
            let after = snap(&mut h);
            assert_eq!(counts(&after), expect, "{selection}: {after}");
            assert_eq!(
                arr(&after["verts"])[..8],
                arr(&before["verts"])[..],
                "{selection}"
            );
        }
        shared_selection_checks(&mut h, "cube", "", &op, "faces", &[]);
    });
}

#[test]
fn rs06_bmesh_inset_selection() {
    shared_engine(|eng| {
        let mut h = Harness::new(eng);
        // A region gets one ring around the two adjacent quads; individually each gets its own.
        // The quad apart stays as it was.
        for (op, expect) in [
            (json!({"op": "inset", "thickness": 0.1}), (16, 23, 9)),
            (
                json!({"op": "inset", "thickness": 0.1, "individual": true}),
                (18, 27, 11),
            ),
        ] {
            let before = fixture(&mut h, "strip");
            bmesh(
                &mut h,
                json!([with_selection(&op, json!({"faces": [0, 1]}))]),
            )
            .unwrap();
            let after = snap(&mut h);
            assert_eq!(counts(&after), expect, "{op}: {after}");
            assert!(
                arr(&after["faces"]).contains(&json!([6, 7, 8, 9])),
                "{op}: {after}"
            );
            assert_eq!(
                arr(&after["verts"])[6..10],
                arr(&before["verts"])[6..10],
                "{op}"
            );
            shared_selection_checks(&mut h, "strip", "", &op, "faces", &["verts", "edges"]);
        }
    });
}

/// Runs `op` with `selection` on a cube: the vertices in `moved` move, the others stay exactly,
/// and the topology stays.
fn vertex_op_moves(
    h: &mut Harness,
    op: &Value,
    selection: Value,
    moved: &[usize],
) -> (Value, Value) {
    let before = fixture(h, "cube");
    bmesh(h, json!([with_selection(op, selection.clone())])).unwrap();
    let after = snap(h);
    for i in 0..8 {
        assert_eq!(
            before["verts"][i] != after["verts"][i],
            moved.contains(&i),
            "{op} {selection} vertex {i}: {after}"
        );
    }
    assert_eq!(after["faces"], before["faces"]);
    (before, after)
}

#[test]
fn rs06_bmesh_transform_selection() {
    shared_engine(|eng| {
        let mut h = Harness::new(eng);
        let op = json!({"op": "transform", "translate": [0, 0, 1]});
        let cube = fixture(&mut h, "cube");
        let face = indices(&cube["faces"][0]);
        let (before, after) = vertex_op_moves(&mut h, &op, json!({"faces": [0]}), &face);
        for i in face {
            let z = before["verts"][i][2].as_f64().unwrap() + 1.0;
            assert!(
                close(after["verts"][i][2].as_f64().unwrap(), z, 1e-6),
                "{after}"
            );
        }
        // indices are vertices; an integral 1.0 is the index 1.
        vertex_op_moves(&mut h, &op, json!({"indices": [1.0]}), &[1]);
        shared_selection_checks(&mut h, "cube", "", &op, "verts", &[]);
    });
}

#[test]
fn rs06_bmesh_scale_verts_selection() {
    shared_engine(|eng| {
        let mut h = Harness::new(eng);
        let op = json!({"op": "scale_verts", "scale": [2, 3, 4], "center": [1, 1, 1]});
        let cube = fixture(&mut h, "cube");
        let e = indices(&cube["edges"][0]);
        let (before, after) = vertex_op_moves(&mut h, &op, json!({"edges": [0]}), &e);
        for i in e {
            for (axis, s) in [2.0, 3.0, 4.0].iter().enumerate() {
                let b = before["verts"][i][axis].as_f64().unwrap();
                let a = after["verts"][i][axis].as_f64().unwrap();
                assert!(close(a, 1.0 + (b - 1.0) * s, 1e-6), "{after}");
            }
        }
        shared_selection_checks(&mut h, "cube", "", &op, "verts", &[]);
    });
}

#[test]
fn rs06_bmesh_noise_displace_selection() {
    shared_engine(|eng| {
        let mut h = Harness::new(eng);
        let op = json!({"op": "noise_displace", "strength": 0.3, "scale": 1.7, "seed": 5});
        let cube = fixture(&mut h, "cube");
        bmesh(&mut h, json!([op])).unwrap();
        let everywhere = snap(&mut h);
        // A selected vertex moves exactly as it does when every vertex is displaced.
        let face = indices(&cube["faces"][0]);
        let (_, after) = vertex_op_moves(&mut h, &op, json!({"faces": [0]}), &face);
        for i in face {
            assert_eq!(after["verts"][i], everywhere["verts"][i], "vertex {i}");
        }
        shared_selection_checks(&mut h, "cube", "", &op, "verts", &[]);
    });
}

#[test]
fn rs06_bmesh_set_smooth_shading_selection() {
    shared_engine(|eng| {
        let mut h = Harness::new(eng);
        let flat = json!({"op": "set_smooth_shading", "smooth": false});
        let smooth = json!({"op": "set_smooth_shading", "smooth": true});
        // In pipeline order: smooth faces 0 and 1, then flatten 1.
        fixture(&mut h, "quads");
        let ops = json!([
            flat,
            with_selection(&smooth, json!({"faces": [0, 1]})),
            with_selection(&flat, json!({"faces": [1]}))
        ]);
        bmesh(&mut h, ops).unwrap();
        assert_eq!(snap(&mut h)["smooth"], json!([true, false, false]));
        // Faces made from a shaded face inherit its shading.
        fixture(&mut h, "quads");
        let ops = json!([
            flat,
            with_selection(&smooth, json!({"faces": [2]})),
            {"op": "triangulate", "selection": {"faces": [2]}}
        ]);
        bmesh(&mut h, ops).unwrap();
        assert_eq!(snap(&mut h)["smooth"], json!([false, false, true, true]));
        shared_selection_checks(&mut h, "cube", "", &smooth, "faces", &["verts", "edges"]);
    });
}

/// The spec's own example, and indices resolved against the geometry the step before made.
#[test]
fn rs06_bmesh_selection_in_one_pipeline() {
    shared_engine(|eng| {
        let mut h = Harness::new(eng);
        fixture(&mut h, "cube");
        let ops = json!([
            {"op": "extrude", "offset": [0, 0, 0.1], "selection": {"faces": [0]}},
            {"op": "triangulate"},
            {"op": "set_smooth_shading", "smooth": true}
        ]);
        bmesh(&mut h, ops).unwrap();
        let after = snap(&mut h);
        assert_eq!(arr(&after["verts"]).len(), 12, "{after}");
        assert_eq!(arr(&after["faces"]).len(), 20, "{after}");
        assert!(arr(&after["smooth"]).iter().all(|s| s == true), "{after}");

        // Vertex 8 exists only after the subdivision in the same call.
        fixture(&mut h, "cube");
        bmesh(&mut h, json!([{"op": "subdivide", "cuts": 1}])).unwrap();
        let twin = snap(&mut h);
        fixture(&mut h, "cube");
        let ops = json!([
            {"op": "subdivide", "cuts": 1},
            {"op": "transform", "translate": [0, 0, 1], "selection": {"indices": [8]}}
        ]);
        bmesh(&mut h, ops).unwrap();
        let after = snap(&mut h);
        for (i, (a, b)) in arr(&twin["verts"])
            .iter()
            .zip(arr(&after["verts"]))
            .enumerate()
        {
            assert_eq!(a != b, i == 8, "vertex {i}");
        }
    });
}

/// Each selected case gives what stock Blender's bmesh.ops give on the same elements, passed in
/// the editor's slot order (mesh order, edges before faces). GPU-free; needs stock Blender
/// (BA_STOCK_BLENDER, default ~/opt/blender/blender).
#[test]
fn rs06_bmesh_selection_matches_stock() {
    let stock_bin = std::env::var_os("BA_STOCK_BLENDER")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default())
                .join("opt/blender/blender")
        });
    assert!(
        stock_bin.is_file(),
        "stock Blender not found at {}",
        stock_bin.display()
    );
    let dir = std::env::temp_dir().join(format!("ba_rs06_stock_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let script = dir.join("stock.py");
    std::fs::write(&script, STOCK_BMESH_PY).unwrap();
    let out = std::process::Command::new(&stock_bin)
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("DYLD_LIBRARY_PATH")
        .env_remove("DYLD_FALLBACK_LIBRARY_PATH")
        .args([
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
        ])
        .arg(&script)
        .output()
        .expect("run stock Blender");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "stock Blender failed: {text}");
    let _ = std::fs::remove_dir_all(&dir);
    let stock: Value = text
        .lines()
        .find_map(|l| l.strip_prefix("STOCK "))
        .map(|l| serde_json::from_str(l).unwrap())
        .unwrap_or_else(|| panic!("no result from stock Blender: {text}"));

    shared_engine(move |eng| {
        let mut h = Harness::new(eng);
        let sel = |op: Value, selection: Value| json!([with_selection(&op, selection)]);
        let cases = [
            (
                "subdivide edges",
                "cube",
                sel(json!({"op": "subdivide", "cuts": 1}), json!({"edges": [0]})),
            ),
            (
                "subdivide faces",
                "quads",
                sel(json!({"op": "subdivide", "cuts": 1}), json!({"faces": [0]})),
            ),
            (
                "triangulate",
                "quads",
                sel(json!({"op": "triangulate"}), json!({"faces": [0]})),
            ),
            (
                "merge",
                "pairs",
                sel(
                    json!({"op": "merge_by_distance", "distance": 0.001}),
                    json!({"verts": [0, 1, 2]}),
                ),
            ),
            (
                "bevel edges",
                "cube",
                sel(
                    json!({"op": "bevel", "offset": 0.05, "segments": 2}),
                    json!({"edges": [0]}),
                ),
            ),
            (
                "bevel verts",
                "cube",
                sel(
                    json!({"op": "bevel", "offset": 0.05, "segments": 2, "affect": "VERTICES"}),
                    json!({"verts": [0]}),
                ),
            ),
            (
                "extrude faces",
                "cube",
                sel(
                    json!({"op": "extrude", "offset": [0, 0, 1]}),
                    json!({"faces": [0]}),
                ),
            ),
            (
                "extrude edges",
                "cube",
                sel(
                    json!({"op": "extrude", "offset": [0, 0, 1]}),
                    json!({"edges": [0]}),
                ),
            ),
            (
                "extrude verts",
                "cube",
                sel(
                    json!({"op": "extrude", "offset": [0, 0, 1]}),
                    json!({"verts": [0]}),
                ),
            ),
            (
                "inset region",
                "strip",
                sel(
                    json!({"op": "inset", "thickness": 0.1}),
                    json!({"faces": [0, 1]}),
                ),
            ),
            (
                "inset individual",
                "strip",
                sel(
                    json!({"op": "inset", "thickness": 0.1, "individual": true}),
                    json!({"faces": [0, 1]}),
                ),
            ),
            (
                "smooth",
                "cube",
                sel(
                    json!({"op": "smooth", "factor": 0.5, "iterations": 1}),
                    json!({"verts": [0]}),
                ),
            ),
            (
                "recalc_normals",
                "cube",
                sel(json!({"op": "recalc_normals"}), json!({"faces": [0]})),
            ),
        ];
        for (name, fx, ops) in cases {
            fixture(&mut h, fx);
            if name == "recalc_normals" {
                h.run(FLIP);
            }
            bmesh(&mut h, ops).unwrap();
            let ba = snap(&mut h);
            // Faces as oriented cycles in any order: the order extrude's walls come in varies
            // from run to run in stock too (pointer-keyed maps in bmo_extrude/bmo_dupe).
            assert_eq!(
                cycles(&ba["faces"]),
                cycles(&stock[name]["faces"]),
                "{name} faces"
            );
            for key in ["verts", "smooth"] {
                assert!(
                    same_values(&ba[key], &stock[name][key]),
                    "{name} {key}: ba {} stock {}",
                    ba[key],
                    stock[name][key]
                );
            }
            assert_eq!(
                json!(arr(&ba["edges"]).len()),
                stock[name]["edges"],
                "{name}: edges"
            );
        }
    });
}

/// Face cycles, each rotated to start at its lowest vertex (orientation kept), sorted.
fn cycles(faces: &Value) -> Vec<Vec<u64>> {
    let mut out: Vec<Vec<u64>> = arr(faces)
        .iter()
        .map(|f| {
            let mut c: Vec<u64> = arr(f).iter().map(|i| i.as_f64().unwrap() as u64).collect();
            let start = (0..c.len()).min_by_key(|&i| c[i]).unwrap_or(0);
            c.rotate_left(start);
            c
        })
        .collect();
    out.sort();
    out
}

/// Equal JSON, numbers compared by value (Python writes 1.0 where JavaScript writes 1).
fn same_values(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| same_values(p, q))
        }
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
        _ => a == b,
    }
}

const STOCK_BMESH_PY: &str = r#"
import bpy, bmesh, json
out = {}
def fixture(name):
    bpy.ops.wm.read_homefile(use_empty=True)
    if name == "cube":
        bpy.ops.mesh.primitive_cube_add()
        ob = bpy.context.active_object
    else:
        me = bpy.data.meshes.new("M")
        if name == "quads":
            me.from_pydata([(0,0,0),(1,0,0),(1,1,0),(0,1,0),(1,0,0),(2,0,0),(2,1,0),(1,1,0),(4,0,0),(5,0,0),(5,1,0),(4,1,0)], [], [(0,1,2,3),(4,5,6,7),(8,9,10,11)])
        elif name == "strip":
            me.from_pydata([(0,0,0),(1,0,0),(2,0,0),(0,1,0),(1,1,0),(2,1,0),(4,0,0),(5,0,0),(5,1,0),(4,1,0)], [], [(0,1,4,3),(1,2,5,4),(6,7,8,9)])
        elif name == "pairs":
            me.from_pydata([(0,0,0),(0,0,0.0001),(3,0,0),(3,0,0.0001),(1,0,0),(2,0,0)], [(0,4),(1,4),(2,5),(3,5)], [])
        ob = bpy.data.objects.new("B", me); bpy.context.scene.collection.objects.link(ob)
    ob.name = "B"
    return ob
def snap(me):
    return {"verts": [list(v.co) for v in me.vertices], "faces": [list(p.vertices) for p in me.polygons], "edges": len(me.edges), "smooth": [p.use_smooth for p in me.polygons]}
def run(case, fx, fn):
    ob = fixture(fx); me = ob.data
    bm = bmesh.new(); bm.from_mesh(me)
    for seq in (bm.verts, bm.edges, bm.faces): seq.ensure_lookup_table()
    fn(bm)
    bm.normal_update(); bm.to_mesh(me); bm.free(); me.update()
    out[case] = snap(me)
V = lambda bm, ids: [bm.verts[i] for i in ids]
E = lambda bm, ids: [bm.edges[i] for i in ids]
F = lambda bm, ids: [bm.faces[i] for i in ids]
run("subdivide edges", "cube", lambda bm: bmesh.ops.subdivide_edges(bm, edges=E(bm,[0]), cuts=1, smooth=0, fractal=0, use_grid_fill=True))
run("subdivide faces", "quads", lambda bm: bmesh.ops.subdivide_edges(bm, edges=list(bm.faces[0].edges), cuts=1, smooth=0, fractal=0, use_grid_fill=True))
run("triangulate", "quads", lambda bm: bmesh.ops.triangulate(bm, faces=F(bm,[0])))
def flip(bm):
    bmesh.ops.reverse_faces(bm, faces=F(bm,[0,1]))
run("recalc_normals", "cube", lambda bm: (flip(bm), bm.normal_update(), bmesh.ops.recalc_face_normals(bm, faces=F(bm,[0]))))
run("merge", "pairs", lambda bm: bmesh.ops.remove_doubles(bm, verts=V(bm,[0,1,2]), dist=0.001))
run("bevel edges", "cube", lambda bm: bmesh.ops.bevel(bm, geom=E(bm,[0]), offset=0.05, segments=2, affect='EDGES', profile=0.5, clamp_overlap=True))
run("bevel verts", "cube", lambda bm: bmesh.ops.bevel(bm, geom=V(bm,[0]), offset=0.05, segments=2, affect='VERTICES', profile=0.5, clamp_overlap=True))
def ext_faces(bm):
    f = bm.faces[0]; r = bmesh.ops.extrude_face_region(bm, geom=sorted(f.edges, key=lambda e: e.index) + [f])
    bmesh.ops.translate(bm, vec=(0,0,1), verts=[e for e in r["geom"] if isinstance(e, bmesh.types.BMVert)])
run("extrude faces", "cube", ext_faces)
def ext_edges(bm):
    r = bmesh.ops.extrude_edge_only(bm, edges=E(bm,[0])); bmesh.ops.translate(bm, vec=(0,0,1), verts=[e for e in r["geom"] if isinstance(e, bmesh.types.BMVert)])
run("extrude edges", "cube", ext_edges)
def ext_verts(bm):
    r = bmesh.ops.extrude_vert_indiv(bm, verts=V(bm,[0])); bmesh.ops.translate(bm, vec=(0,0,1), verts=r["verts"])
run("extrude verts", "cube", ext_verts)
run("inset region", "strip", lambda bm: bmesh.ops.inset_region(bm, faces=F(bm,[0,1]), use_boundary=True, use_even_offset=True, use_interpolate=True, thickness=0.1, depth=0))
run("inset individual", "strip", lambda bm: bmesh.ops.inset_individual(bm, faces=F(bm,[0,1]), use_even_offset=True, use_interpolate=True, thickness=0.1, depth=0))
run("smooth", "cube", lambda bm: bmesh.ops.smooth_vert(bm, verts=V(bm,[0]), factor=0.5, use_axis_x=True, use_axis_y=True, use_axis_z=True))
print("STOCK " + json.dumps(out))"#;
