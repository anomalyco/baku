//! The datablock digest and the inspect results carry everything snapshot.diff and scene.inspect
//! document: render visibility, mesh vertex/polygon counts and array-valued custom properties.
//! Edits to any of them show up as a changed datablock; the fields themselves are reported by
//! scene.inspect / scene.object_inspect. GPU-free.
//! The scene is built through script.run's bpy binding, so this needs the crate's `script` feature.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};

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

    /// Edits through the bpy binding (object.set and mesh.from_data are gone).
    fn run(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code}))
    }
}

fn inspect_object<'a>(inspect: &'a Value, name: &str) -> &'a Value {
    inspect["objects"]
        .as_array()
        .and_then(|objs| objs.iter().find(|o| o["name"] == name))
        .unwrap_or_else(|| panic!("object {name} missing from scene.inspect: {inspect}"))
}

#[test]
fn digest_and_inspect_report_visibility_mesh_counts_and_array_props() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut h = Harness {
        eng: NativeEngine::init_default(false).expect("ba_init failed"),
        handlers: HandlerRegistry::new(),
        specs: SpecRegistry::load_all(),
        state: SessionState::new("teartest-fix-shim-digest-render-digest"),
        cfg: BaConfig::default(),
    };
    h.ok("session.reset", json!({}));
    h.run(
        "const me = D.meshes.new('A');\
         me.from_pydata([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], [], [[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]);\
         C.scene.collection.objects.link(D.objects.new('A', me));\
         return 1",
    );
    h.ok("snapshot.save", json!({"name": "s1"}));

    h.run(
        "const ob = D.objects.get('A');\
         ob.hide_render = true;\
         ob['v'] = [1, 2, 3];\
         ob['w'] = [0.5, 1.5];\
         return 1",
    );

    let inspect = h.ok("scene.inspect", json!({"detail": true}));
    let a = inspect_object(&inspect, "A");
    assert_eq!(
        a["custom_props"]["v"],
        json!([1, 2, 3]),
        "scene.inspect: {a}"
    );
    assert_eq!(
        a["custom_props"]["w"],
        json!([0.5, 1.5]),
        "scene.inspect: {a}"
    );

    // Blender keeps the 0-user mesh A in the file until it is purged, and the digest hashes
    // what a save writes: purge, the way bpy's data.orphans_purge does, so the replacement
    // drops A instead of leaving it behind as an orphan.
    h.run(
        "const me = D.meshes.new('A2');\
         me.from_pydata([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [], [[0, 1, 2]]);\
         D.objects.get('A').data = me;\
         D.orphans_purge();\
         return 1",
    );

    let diff = h.ok("snapshot.diff", json!({"name": "s1"}));
    assert_eq!(
        diff["objects"]["changed"],
        json!(["A"]),
        "a visibility, property and mesh edit is one changed object: {diff}"
    );
    assert_eq!(diff["objects"]["added"], json!([]), "diff: {diff}");
    assert!(
        diff["datablocks"]["meshes"]["added_names"]
            .as_array()
            .unwrap()
            .iter()
            .any(|n| n == "A2"),
        "the replacement mesh must be added: {diff}"
    );
    assert!(
        diff["datablocks"]["meshes"]["removed_names"]
            .as_array()
            .unwrap()
            .iter()
            .any(|n| n == "A"),
        "the replaced mesh must be removed: {diff}"
    );

    let detail = h.ok("scene.object_inspect", json!({"name": "A"}));
    assert_eq!(detail["mesh"]["vertices"], json!(3), "mesh: {detail}");
    assert_eq!(detail["mesh"]["polygons"], json!(1), "mesh: {detail}");

    h.run("D.objects.get('A').hide_viewport = true; return 1");
    h.ok("snapshot.save", json!({"name": "s2"}));
    h.run(
        "const ob = D.objects.get('A');\
         ob.hide_viewport = false;\
         ob['v'] = [1, 2, 4];\
         return 1",
    );
    let diff = h.ok("snapshot.diff", json!({"name": "s2"}));
    assert_eq!(
        diff["objects"]["changed"],
        json!(["A"]),
        "a hide_viewport and property edit is one changed object: {diff}"
    );
    assert_eq!(diff["objects"]["added"], json!([]), "diff: {diff}");
    assert_eq!(diff["summary"]["changed"], json!(1), "diff: {diff}");

    let inspect = h.ok("scene.inspect", json!({"detail": true}));
    let a = inspect_object(&inspect, "A");
    assert_eq!(a["custom_props"]["v"], json!([1, 2, 4]), "{a}");
    assert_eq!(a["hide_render"], json!(true), "{a}");
}
