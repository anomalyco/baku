//! RS-10 integration tests: snapshots, undo, and the unified datablock diff.
//!
//! snapshot.diff hashes every datablock of the live scene and reports added, removed and changed
//! names (objects and materials by name, every other kind by counts and names), so a transform,
//! a custom property, a driver expression, new keyframes or a material node edit each show up as
//! a changed datablock.
//!
//! Blender may only be initialized once per OS process, so every sub-case runs
//! inside this one test against the same engine, using session.reset between scenes.
//! The scene is built through script.run's bpy binding, so this needs the crate's `script` feature.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, ErrorCode};
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};
use std::path::Path;
use std::time::Instant;

struct Harness {
    eng: NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl Harness {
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

    /// Scene edits through the bpy binding (object.* and material.* are gone).
    fn run(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code}))
    }
}

/// Objects and materials with no change at all, and a summary that says so.
fn assert_clean(diff: &Value) {
    for (kind, names) in [
        ("objects", &diff["objects"]),
        ("materials", &diff["materials"]),
    ] {
        assert_eq!(names["added"], json!([]), "{kind} added: {diff}");
        assert_eq!(names["removed"], json!([]), "{kind} removed: {diff}");
        assert_eq!(names["changed"], json!([]), "{kind} changed: {diff}");
    }
    let kinds = [
        "scenes",
        "lights",
        "cameras",
        "meshes",
        "actions",
        "worlds",
        "collections",
        "armatures",
        "node_trees",
        "other",
    ];
    for kind in kinds {
        let block = &diff["datablocks"][kind];
        assert_eq!(block["added"], json!(0), "{kind} added: {diff}");
        assert_eq!(block["removed"], json!(0), "{kind} removed: {diff}");
        assert_eq!(block["changed"], json!(0), "{kind} changed: {diff}");
    }
    assert_eq!(diff["summary"]["added"], json!(0), "{diff}");
    assert_eq!(diff["summary"]["removed"], json!(0), "{diff}");
    assert_eq!(diff["summary"]["changed"], json!(0), "{diff}");
    assert!(diff["summary"]["unchanged"].as_u64().unwrap() > 0, "{diff}");
}

fn file_name(path: &str) -> String {
    Path::new(path)
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default()
}

/// A neutral 122-object scene: 119 boxes over 58 two-node materials (the first named 'ash' with
/// its Principled node renamed 'Group'), an empty 'Controls' with custom property blink = 0.25,
/// an empty 'DriverHost' with a simple-expression location driver, and a camera.
const BIG_SCENE: &str = r#"const V = [[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]];
const F = [[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]];
const mats = [];
for (let i = 0; i < 58; i++) {
  const mat = D.materials.new(i === 0 ? 'ash' : 'mat' + String(i).padStart(2, '0'));
  mat.use_nodes = true;
  mat.node_tree.nodes.get('Principled BSDF').name = 'Group';
  mats.push(mat);
}
for (let i = 0; i < 119; i++) {
  const name = 'Box' + String(i).padStart(3, '0');
  const me = D.meshes.new(name);
  me.from_pydata(V, [], F);
  me.materials.append(mats[i % 58]);
  const ob = D.objects.new(name, me);
  ob.location = [(i % 11) * 2.5, Math.floor(i / 11) * 2.5, 0];
  C.scene.collection.objects.link(ob);
}
const controls = D.objects.new('Controls', null);
C.scene.collection.objects.link(controls);
controls['blink'] = 0.25;
const host = D.objects.new('DriverHost', null);
C.scene.collection.objects.link(host);
const d = host.driver_add('location', 0);
d.driver.type = 'SCRIPTED';
d.driver.expression = 'floor((frame-1)/2)*1.37';
const cam = D.objects.new('Camera', D.cameras.new('Camera'));
C.scene.collection.objects.link(cam);
C.scene.camera = cam;
return D.objects.length;"#;

#[test]
fn rs10_snapshots_and_datablock_diff() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let engine = NativeEngine::init_default(false).expect("ba_init failed");
    let mut h = Harness {
        eng: engine,
        handlers: HandlerRegistry::new(),
        specs: SpecRegistry::load_all(),
        state: SessionState::new("test-rs10"),
        cfg: BaConfig::default(),
    };

    // The snapshot handlers are registered (dispatch needs registry and spec).
    for name in ["snapshot.save", "snapshot.restore", "snapshot.diff"] {
        assert!(
            h.handlers.names().iter().any(|n| n == name),
            "{name} handler not registered"
        );
    }

    // ------------------------------------------------------------------
    // 1. Toy scene: save, transform/custom-prop/object diff, restore, undo
    // ------------------------------------------------------------------
    h.ok("session.reset", json!({}));
    h.run(
        "C.scene.collection.objects.link(D.objects.new('Alpha', null));         C.scene.collection.objects.link(D.objects.new('Beta', null));         D.objects.get('Alpha').location = [1, 2, 3];         D.objects.get('Alpha')['jaw_open'] = 0.25;         return 1",
    );

    let base = h.ok(
        "snapshot.save",
        json!({"name": "base", "note": "clean blockout"}),
    );
    assert_eq!(base["name"], "base");
    assert_eq!(base["parent"], Value::Null);
    assert_eq!(base["object_count"], 2);
    assert!(base["bytes"].as_u64().unwrap() > 1000);
    assert_eq!(file_name(base["path"].as_str().unwrap()), "base.blend");
    assert!(
        base["path"]
            .as_str()
            .unwrap()
            .starts_with(ba_protocol::scratch_dir().to_str().unwrap())
    );
    let created = base["created_at"].as_str().unwrap();
    assert!(
        created.contains('T') && created.ends_with('Z'),
        "created_at={created}"
    );
    assert_eq!(
        h.ok("session.info", json!({}))["snapshots"][0]["note"],
        "clean blockout"
    );

    let clean = h.ok("snapshot.diff", json!({}));
    assert_eq!(clean["snapshot"], "base");
    assert_clean(&clean);

    h.run(
        "D.objects.get('Alpha').location = [4, 5, 6];         D.objects.get('Alpha')['jaw_open'] = 0.75;         D.objects.remove(D.objects.get('Beta'));         C.scene.collection.objects.link(D.objects.new('Gamma', null));         return 1",
    );
    let second = h.ok("snapshot.save", json!({"name": "second"}));
    assert_eq!(second["parent"], "base");

    let diff = h.ok("snapshot.diff", json!({"name": "base"}));
    assert_eq!(diff["objects"]["added"], json!(["Gamma"]), "{diff}");
    assert_eq!(diff["objects"]["removed"], json!(["Beta"]), "{diff}");
    assert_eq!(diff["objects"]["changed"], json!(["Alpha"]), "{diff}");
    assert_eq!(diff["summary"]["added"], json!(1), "{diff}");
    assert_eq!(diff["summary"]["removed"], json!(1), "{diff}");
    // Two datablocks changed: Alpha, and the Scene itself, whose view-layer membership now
    // lists Gamma instead of Beta. summary totals every kind, the Scene included.
    assert_eq!(
        diff["datablocks"]["scenes"]["changed_names"],
        json!(["Scene"]),
        "{diff}"
    );
    assert_eq!(diff["summary"]["changed"], json!(2), "{diff}");

    // Diffing against the current snapshot is the default and is clean.
    let current = h.ok("snapshot.diff", json!({}));
    assert_eq!(current["snapshot"], "second");
    assert_clean(&current);

    // Undo one step restores base, including the transform and the custom property.
    let undone = h.ok("snapshot.restore", json!({"steps": -1}));
    assert_eq!(undone["name"], "base");
    assert_eq!(undone["object_count"], 2);
    assert!(undone["elapsed_ms"].as_f64().unwrap() >= 0.0);
    let alpha =
        h.run("const ob = D.objects.get('Alpha'); return [ob.location.toArray(), ob['jaw_open']];");
    let restored = &alpha["result"];
    let location = restored[0].as_array().unwrap();
    for (i, want) in [1.0, 2.0, 3.0].iter().enumerate() {
        assert!(
            (location[i].as_f64().unwrap() - want).abs() < 1e-9,
            "location[{i}] after undo: {restored}"
        );
    }
    assert!(
        (restored[1].as_f64().unwrap() - 0.25).abs() < 1e-12,
        "jaw_open after undo: {restored}"
    );
    assert_clean(&h.ok("snapshot.diff", json!({})));

    // base has no parent: another undo is NOT_FOUND.
    assert_eq!(
        h.call("snapshot.restore", json!({"steps": -1}))
            .unwrap_err()
            .code,
        ErrorCode::NotFound
    );

    // Unknown snapshot names are NOT_FOUND.
    assert_eq!(
        h.call("snapshot.diff", json!({"name": "does-not-exist"}))
            .unwrap_err()
            .code,
        ErrorCode::NotFound
    );

    // Snapshot names are sanitized for the .blend filename but kept verbatim.
    let sanitized = h.ok("snapshot.save", json!({"name": "hero/head"}));
    assert_eq!(sanitized["name"], "hero/head");
    assert_eq!(
        file_name(sanitized["path"].as_str().unwrap()),
        "hero_head.blend"
    );
    assert!(Path::new(sanitized["path"].as_str().unwrap()).is_file());

    // Auto names are snap-NNNN and chain their parent.
    h.state.clear_snapshots();
    let auto1 = h.ok("snapshot.save", json!({}));
    assert_eq!(auto1["name"], "snap-0001");
    assert_eq!(auto1["parent"], Value::Null);
    let auto2 = h.ok("snapshot.save", json!({}));
    assert_eq!(auto2["name"], "snap-0002");
    assert_eq!(auto2["parent"], "snap-0001");

    // ------------------------------------------------------------------
    // 2. A generated 122-object scene: the diff must see keyframes, drivers and node edits.
    // ------------------------------------------------------------------
    h.ok("session.reset", json!({"clear_snapshots": true}));
    let built = h.run(BIG_SCENE);
    assert_eq!(built["result"], json!(122), "{built}");
    let big_base = h.ok("snapshot.save", json!({"name": "big-base"}));
    assert_eq!(big_base["object_count"], 122);
    assert!(big_base["bytes"].as_u64().unwrap() > 10_000);

    // Warm up once, then take the best of five clean diffs.
    let _ = h.ok("snapshot.diff", json!({}));
    let mut best_ms = f64::MAX;
    let mut clean = Value::Null;
    for _ in 0..5 {
        let t0 = Instant::now();
        let d = h.ok("snapshot.diff", json!({}));
        best_ms = best_ms.min(t0.elapsed().as_secs_f64() * 1000.0);
        clean = d;
    }
    assert_clean(&clean);
    eprintln!(
        "RS-10 122-object clean diff: {:.3} ms (best of 5, debug={})",
        best_ms,
        cfg!(debug_assertions)
    );

    // 27 new keyframes on an object that had no animation data.
    h.run(
        "const ob = D.objects.get('Box000');         for (let f = 1; f <= 27; f++) ob.keyframe_insert('location', {index: 0, frame: f});         return D.actions.length",
    );
    let diff = h.ok("snapshot.diff", json!({}));
    assert_eq!(diff["objects"]["added"], json!([]), "{diff}");
    assert_eq!(diff["objects"]["removed"], json!([]), "{diff}");
    assert_eq!(
        diff["objects"]["changed"],
        json!(["Box000"]),
        "27 new keyframes must modify exactly one object: {diff}"
    );
    assert!(
        diff["datablocks"]["actions"]["added"].as_u64().unwrap() >= 1,
        "the new action must be reported: {diff}"
    );

    // A custom property on the control object.
    h.ok("snapshot.save", json!({"name": "big-kf"}));
    h.run("D.objects.get('Controls')['blink'] = 0.9; return 1");
    let diff = h.ok("snapshot.diff", json!({}));
    assert_eq!(diff["objects"]["changed"], json!(["Controls"]), "{diff}");
    assert_eq!(diff["materials"]["changed"], json!([]), "{diff}");

    // A driver expression.
    h.ok("snapshot.save", json!({"name": "big-prop"}));
    h.run(
        "const ad = D.objects.get('DriverHost').animation_data;         for (const drv of ad.drivers) drv.driver.expression = 'floor((frame-1)/2)*2.0';         return 1",
    );
    let diff = h.ok("snapshot.diff", json!({}));
    assert_eq!(diff["objects"]["changed"], json!(["DriverHost"]), "{diff}");

    // A material node graph: adding a node and a link must be reported even though no object
    // changed.
    h.ok("snapshot.save", json!({"name": "big-driver"}));
    h.run(
        "const tree = D.materials.get('ash').node_tree;         const node = tree.nodes.new('ShaderNodeValue');         tree.links.new(node.outputs[0], tree.nodes.get('Group').inputs[0]);         return tree.nodes.length",
    );
    let diff = h.ok("snapshot.diff", json!({}));
    assert_eq!(
        diff["objects"]["changed"],
        json!([]),
        "a material-only change must not modify objects: {diff}"
    );
    assert_eq!(diff["materials"]["changed"], json!(["ash"]), "{diff}");

    // Renaming a node keeps the node count but changes the material's datablock hash.
    h.ok("snapshot.save", json!({"name": "big-rename"}));
    h.run("D.materials.get('ash').node_tree.nodes.get('Group').name = 'GroupRenamed'; return 1");
    let diff = h.ok("snapshot.diff", json!({"name": "big-rename"}));
    assert_eq!(diff["materials"]["changed"], json!(["ash"]), "{diff}");
    assert_eq!(
        diff["materials"]["added"],
        json!([]),
        "a rename is no addition: {diff}"
    );

    // Restoring big-base brings back every piece of state in one open.
    let restored = h.ok("snapshot.restore", json!({"name": "big-base"}));
    assert_eq!(restored["object_count"], 122);
    assert_clean(&h.ok("snapshot.diff", json!({})));
    let inspected = h.ok("scene.object_inspect", json!({"name": "Box000"}));
    assert_eq!(
        inspected["fcurves"],
        json!([]),
        "restore left Box000 fcurves: {inspected}"
    );

    h.state.clear_snapshots();
}
