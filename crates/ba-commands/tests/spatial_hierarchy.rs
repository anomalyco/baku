//! Hierarchy options of the spatial queries on a small rigged figure: camera.project and
//! camera.fit with include_children (an armature stands for the meshes it deforms) and
//! scene.overlaps with include_children / ignore_same_hierarchy. Expected values are analytic.
//! GPU-free. The rig is built through script.run's bpy binding (no armature command survives).

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};

fn close(a: &Value, b: f64, tol: f64, what: &str) {
    let v = a
        .as_f64()
        .unwrap_or_else(|| panic!("{what}: not a number: {a}"));
    assert!((v - b).abs() <= tol, "{what}: {v} != {b}");
}

/// Set (empty) > Rig (armature: Lower 0..2 and Upper 2..4 along +Z) > Body and Head (2 m cubes
/// at z 1 and 2.5, each fully weighted to one bone, Armature modifier) and Gizmo (render-hidden
/// cube far away); Set > Desk (6 x 6 x 1.2 slab, top at z 0.1, crossing Body's bottom).
/// Upper is posed 1 m along +X, so the evaluated Head spans x 0..2.
const RIG: &str = r#"
const sc = C.scene;
const vl = C.view_layer;
function child(name, parent) {
  const ob = D.objects.get(name);
  ob.parent = parent;
  ob.matrix_parent_inverse = Matrix.Identity(4);
  return ob;
}
const arm = D.armatures.new("RigData");
const rig = D.objects.new("Rig", arm);
sc.collection.objects.link(rig);
vl.objects.active = rig;
rig.select_set(true);
await bpy.ops.object.mode_set({mode: "EDIT"}, {object: rig});
for (const [name, z0, z1] of [["Lower", 0, 2], ["Upper", 2, 4]]) {
  const b = arm.edit_bones.new(name);
  b.head = [0, 0, z0];
  b.tail = [0, 0, z1];
}
await bpy.ops.object.mode_set({mode: "OBJECT"}, {object: rig});
for (const [name, bone] of [["Body", "Lower"], ["Head", "Upper"]]) {
  const ob = child(name, rig);
  await bulk.vertex_groups({object: name, groups: [{name: bone, indices: new Int32Array([0, 1, 2, 3, 4, 5, 6, 7]), weights: 1}]});
  ob.modifiers.new("Armature", "ARMATURE").object = rig;
}
child("Gizmo", rig).hide_render = true;
const set = D.objects.new("Set", null);
sc.collection.objects.link(set);
child("Rig", set);
child("Desk", set);
const pb = rig.pose.bones.get("Upper");
pb.matrix = Matrix.Translation([1, 0, 0]).matmul(Matrix(rig.data.bones.get("Upper").matrix_local));
vl.update();
"#;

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
    /// Fixture setup through script.run: the binding builds edit-mode bones, vertex groups
    /// and mathutils transforms in place.
    fn script(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code}))["result"].clone()
    }
}

fn pairs(o: &Value) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = o["pairs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            let (a, b) = (p["a"].as_str().unwrap(), p["b"].as_str().unwrap());
            (a.min(b).to_string(), a.max(b).to_string())
        })
        .collect();
    out.sort();
    out
}

fn pair(a: &str, b: &str) -> (String, String) {
    (a.to_string(), b.to_string())
}

#[test]
fn hierarchy_options_on_a_rigged_figure() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut t = T {
        eng: NativeEngine::init_default(false).expect("ba_init failed"),
        handlers: HandlerRegistry::new(),
        specs: SpecRegistry::load_all(),
        state: SessionState::new("teartest-r2-spatial-hierarchy"),
        cfg: BaConfig::default(),
    };
    t.ok("session.reset", json!({}));
    // Camera at y=-20 looking along +Y: camera x = world x, camera y = world z, depth = y + 20;
    // half view 0.36 x 0.2025 at depth 1.
    t.script(
        r#"C.scene.render.resolution_x = 1920;
C.scene.render.resolution_y = 1080;
C.scene.render.resolution_percentage = 100;
const cam = D.cameras.new("Cam");
const ob = D.objects.new("Cam", cam);
ob.location = [0, -20, 0];
ob.rotation_euler = Vector([0, 0, 0]).sub(ob.location).to_track_quat("-Z", "Y").to_euler();
cam.lens = 50;
C.scene.collection.objects.link(ob);
C.scene.camera = ob;
for (const [name, loc, scale] of [
  ["Body", [0, 0, 1], [1, 1, 1]],
  ["Head", [0, 0, 2.5], [1, 1, 1]],
  ["Gizmo", [50, 0, 0], [1, 1, 1]],
  ["Desk", [0, 0, -0.5], [3, 3, 0.6]],
]) {
  await bpy.ops.mesh.primitive_cube_add({size: 2, location: loc});
  const cube = C.view_layer.objects.active;
  cube.name = name;
  cube.scale = scale;
}
return true;"#,
    );
    t.script(RIG);

    // The evaluated figure: Body x -1..1, z 0..2; Head (posed) x 0..2, z 1.5..3.5; y -1..1.
    // Its union is x -1..2, z 0..3.5, nearest depth 19.
    let u = |x: f64, d: f64| 0.5 + x / d / 0.72;
    let v = |z: f64, d: f64| 0.5 + z / d / 0.405;
    let want = [u(-1.0, 19.0), v(0.0, 19.0), u(2.0, 19.0), v(3.5, 19.0)];
    for exact in [false, true] {
        let p = t.ok(
            "camera.project",
            json!({"objects": ["Rig"], "include_children": true, "exact": exact}),
        );
        let row = &p["objects"][0];
        assert_eq!(row["name"], "Rig");
        assert_eq!(row["type"], "ARMATURE");
        assert_eq!(
            row["source"],
            if exact {
                "hierarchy_exact"
            } else {
                "hierarchy_bounds"
            }
        );
        assert_eq!(row["included_count"], 2, "Gizmo is render-hidden: {row}");
        for (i, w) in want.iter().enumerate() {
            close(
                &row["bounds"][i],
                *w,
                1e-4,
                &format!("exact={exact} bounds[{i}]"),
            );
        }
        close(&row["visible_fraction"], 1.0, 1e-9, "visible_fraction");
        assert_eq!(row["cropped"], json!([]));
        close(&row["depth"][0], 19.0, 1e-4, "near depth");
        close(&row["depth"][1], 21.0, 1e-4, "far depth");
        let d = (0.5f64 * 0.5 + 400.0 + 1.75 * 1.75).sqrt();
        close(&row["distance"], d, 1e-4, "distance to the union centre");
    }
    // Without the option the armature's own bounds are projected.
    let own = t.ok("camera.project", json!({"objects": ["Rig"]}));
    assert_eq!(own["objects"][0]["source"], "bounds");
    assert!(own["objects"][0].get("included_count").is_none());
    // A range keeps the hierarchy source and count in its summary row.
    let r = t.ok(
        "camera.project",
        json!({"objects": ["Rig", "Desk"], "include_children": true, "frame_start": 1, "frame_end": 3}),
    );
    assert_eq!(r["objects"][0]["source"], "hierarchy_bounds");
    assert_eq!(r["objects"][0]["included_count"], 2);
    assert_eq!(r["objects"][1]["name"], "Desk");
    assert_eq!(r["objects"][1]["included_count"], 1);
    let e = t
        .call("camera.project", json!({"include_children": true}))
        .unwrap_err();
    assert!(e.message.contains("objects"), "{}", e.message);

    // camera.fit frames the same union.
    let f = t.ok(
        "camera.fit",
        json!({"objects": ["Rig"], "include_children": true}),
    );
    for (i, w) in want.iter().enumerate() {
        close(
            &f["before"]["bounds"][i],
            *w,
            1e-4,
            &format!("fit before bounds[{i}]"),
        );
    }

    // --- scene.overlaps: Body crosses Desk and Head; Head and Desk do not meet.
    let parts = json!(["Body", "Head", "Desk"]);
    let o = t.ok("scene.overlaps", json!({"objects": parts, "exact": true}));
    assert_eq!(pairs(&o), vec![pair("Body", "Desk"), pair("Body", "Head")]);
    assert!(o.get("skipped_same_hierarchy").is_none());
    // Top-level roots: everything sits under Set, so every pair is one hierarchy.
    let o = t.ok(
        "scene.overlaps",
        json!({"objects": parts, "exact": true, "ignore_same_hierarchy": true}),
    );
    assert_eq!(pairs(&o), vec![]);
    assert_eq!(o["skipped_same_hierarchy"], 2);
    // The figure against the desk in one call.
    let o = t.ok(
        "scene.overlaps",
        json!({"objects": ["Rig"], "against": ["Desk"], "include_children": true, "exact": true}),
    );
    assert_eq!(pairs(&o), vec![pair("Body", "Desk")]);
    assert!(o["pairs"][0]["intersecting_tris"].as_u64().unwrap() > 0);
    assert_eq!(o["objects_checked"], 3);
    // Listed objects split the Set hierarchy: the figure's own parts are skipped, the desk is not.
    let o = t.ok(
        "scene.overlaps",
        json!({"objects": ["Rig", "Desk"], "include_children": true, "ignore_same_hierarchy": true, "exact": true}),
    );
    assert_eq!(pairs(&o), vec![pair("Body", "Desk")]);
    assert_eq!(o["skipped_same_hierarchy"], 1);
    // Bounding boxes alone: the same split.
    let o = t.ok(
        "scene.overlaps",
        json!({"objects": ["Rig", "Desk"], "include_children": true, "ignore_same_hierarchy": true}),
    );
    assert_eq!(pairs(&o), vec![pair("Body", "Desk")]);
}

#[test]
fn rig_lint_tracks_the_evaluated_cage_and_only_new_crossings() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut t = T {
        eng: NativeEngine::init_default(false).expect("ba_init failed"),
        handlers: HandlerRegistry::new(),
        specs: SpecRegistry::load_all(),
        state: SessionState::new("rig-lint"),
        cfg: BaConfig::default(),
    };
    t.ok("session.reset", json!({}));
    t.script(
        r#"
const arm=D.armatures.new("Skeleton"), r=D.objects.new("Rig",arm);
C.scene.collection.objects.link(r); C.view_layer.objects.active=r; r.select_set(true);
await bpy.ops.object.mode_set({mode:"EDIT"},{object:r});
for(const name of ["shoulder","elbow","wrist","mid","tip","mask"]) {
    const b=arm.edit_bones.new(name); b.head=[0,0,0]; b.tail=[0,1,0];
    b.use_deform=name!=="mask";
}
await bpy.ops.object.mode_set({mode:"OBJECT"},{object:r});
const m=D.meshes.new("Cage"), o=D.objects.new("Skin",m);
C.scene.collection.objects.link(o);
m.from_pydata([[0,0,0],[4,0,0],[0,4,0],
 [1,.3,-1],[1,.3,1],[1,1,1], [2,.3,2],[2,.3,4],[2,1,4],
 [8,1,0],[8,0,0],[9,0,0], [12,0,3],[12,0,0],[13,0,0]],
 [],[[0,1,2],[3,4,5],[6,7,8],[9,10,11],[12,13,14]]);
await bulk.vertex_groups({object:"Skin",groups:[
 {name:"shoulder",indices:new Int32Array([0,1,2,3,4,5,10,11,13,14]),weights:1},
 {name:"elbow",indices:new Int32Array([6,7,8,9,12]),weights:1}]});
o.modifiers.new("Skinning","ARMATURE").object=r;
C.view_layer.update();
"#,
    );
    let plain = t.ok("scene.lint", json!({}));
    assert_eq!(plain["errors"], 0);
    assert_eq!(plain["warnings"], 0);
    assert_eq!(t.ok("scene.lint", json!({"rig":true})), plain);
    let out = t.script(
        r#"
D.objects.get("Rig").pose.bones.get("elbow").location=[0,0,-3];
C.view_layer.update();
return await ba.scene.lint({rig:true,objects:["Skin"],fail_on:"error"});
"#,
    );
    let get = |out: &Value, kind: &str| {
        out["findings"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["kind"] == kind)
            .unwrap_or_else(|| panic!("Missing {kind}: {out}"))
            .clone()
    };
    assert_eq!(out["ok"], false);
    let crossing = get(&out, "rig_self_intersection");
    assert_eq!(crossing["new_pairs"], 1);
    assert_eq!(crossing["examples"][0]["triangles"], json!([0, 2]));
    assert_eq!(get(&out, "rig_edge_stretch")["bone"], "shoulder");
    close(
        &get(&out, "rig_area_expansion")["ratio"],
        10f64.sqrt(),
        1e-5,
        "expansion",
    );
    assert_eq!(get(&out, "rig_area_collapse")["ratio"], 0.);
    assert_eq!(get(&out, "rig_edge_compression")["severity"], "error");
    let custom=t.ok("scene.lint",json!({"rig":true,"rig_max_edge_strain":4,"rig_max_area_ratio":4,"rig_min_edge_ratio":0,"rig_min_area_ratio":0}));
    assert_eq!(custom["errors"], 1, "{custom}");
    assert_eq!(t.ok("scene.lint", json!({"rig":false})), plain);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base.json");
    t.ok("scene.lint", json!({"rig":true,"save_baseline":path}));
    let unchanged = t.ok("scene.lint", json!({"rig":true,"baseline":path}));
    assert_eq!(unchanged["findings"], json!([]));
    t.script(
        r#"
const r=D.objects.get("Rig"), o=D.objects.get("Skin");
r.scale=[2,1,1];
const wrist=r.pose.bones.get("wrist");
wrist.rotation_mode="XYZ"; wrist.rotation_euler=[0,2,0];
o.vertex_groups.get("shoulder").remove([0]);
await bulk.vertex_groups({object:"Skin",groups:[
 {name:"mask",indices:new Int32Array([0,1]),weights:1},
 ...["wrist","mid","tip","elbow"].map(name=>({name,indices:new Int32Array([1]),weights:.25}))]});
o.modifiers.new("Orphan","ARMATURE");
o.modifiers.new("Subdivision","SUBSURF");
C.view_layer.update();
"#,
    );
    let damaged = t.ok("scene.lint", json!({"objects":["Skin"],"rig":true}));
    for kind in [
        "rig_scale",
        "rig_bind_offset",
        "rig_topology_changed",
        "rig_missing_target",
        "rig_unused_groups",
        "rig_unnormalized",
    ] {
        assert!(get(&damaged, kind)["fix_hint"].is_string());
    }
    assert_eq!(get(&damaged, "rig_twist")["bone"], "wrist");
    assert_eq!(get(&damaged, "rig_unweighted")["vertices"], json!([0]));
    let excess = get(&damaged, "rig_influences");
    assert_eq!(excess["worst_vertex"], 1);
    assert_eq!(excess["influences"], 5);
    assert_eq!(excess["top_groups"][0]["group"], "shoulder");
    let masked = t.script(
        r#"
const m=D.objects.get("Skin").modifiers.get("Skinning");
m.vertex_group="mask";
m.invert_vertex_group=true;
C.view_layer.update();
return await ba.scene.lint({rig:true,objects:["Skin"]});
"#,
    );
    assert!(
        masked["findings"]
            .as_array()
            .unwrap()
            .iter()
            .all(|r| !matches!(
                r["kind"].as_str(),
                Some("rig_unweighted" | "rig_influences" | "rig_unnormalized")
            )),
        "{masked}"
    );
    let bones = t.ok("scene.lint", json!({"objects":["Rig"],"rig":true}));
    assert_eq!(get(&bones, "rig_twist")["bone"], "wrist");
    assert_eq!(bones["errors"], 0);
    assert_eq!(
        t.ok("scene.lint", json!({"rig":true,"top":0,"fail_on":"error"}))["ok"],
        false
    );
}
