//! snapshot.diff identifies datablocks by name and reports added, removed and changed names:
//! a renamed object or material is one removal plus one addition (the digest has no identity
//! beyond the name), also across snapshot.restore's file reload, and a delete plus a fresh
//! create under the new name reads the same way. GPU-free.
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
    fn ok(&mut self, cmd: &str, params: Value) -> Value {
        self.handlers
            .dispatch(
                cmd,
                &params,
                &mut self.eng,
                &mut self.state,
                &mut self.cfg,
                &self.specs,
            )
            .unwrap_or_else(|e| panic!("{cmd} failed: {e:?}"))
    }

    /// Run setup/edits through the bpy binding (object.* and material.* are gone).
    fn run(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code}))
    }

    fn diff(&mut self, snapshot: &str) -> Value {
        self.ok("snapshot.diff", json!({"name": snapshot}))
    }
}

const BUILD: &str = r#"const V = [[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]];
const F = [[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]];
const me = D.meshes.new('BoxMesh');
me.from_pydata(V, [], F);
const box = D.objects.new('Box', me);
C.scene.collection.objects.link(box);
const marker = D.objects.new('Marker', null);
C.scene.collection.objects.link(marker);
const wood = D.materials.new('Wood');
wood.use_nodes = true;
me.materials.append(wood);
return D.objects.length;"#;

#[test]
fn snapshot_diff_reports_a_rename_as_removed_and_added() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut h = Harness {
        eng: NativeEngine::init_default(false).expect("ba_init failed"),
        handlers: HandlerRegistry::new(),
        specs: SpecRegistry::load_all(),
        state: SessionState::new("teartest-snapshot-diff-renames"),
        cfg: BaConfig::default(),
    };
    h.ok("session.reset", json!({}));
    h.run(BUILD);
    h.ok("snapshot.save", json!({"name": "base"}));

    // Rename only: the old name is removed, the new one added, nothing is "changed".
    h.run("D.objects.get('Box').name = 'Crate'; return 1");
    let diff = h.diff("base");
    assert_eq!(diff["objects"]["removed"], json!(["Box"]), "{diff}");
    assert_eq!(diff["objects"]["added"], json!(["Crate"]), "{diff}");
    assert_eq!(diff["objects"]["changed"], json!([]), "{diff}");
    assert_eq!(diff["summary"]["removed"], json!(1), "{diff}");
    assert_eq!(diff["summary"]["added"], json!(1), "{diff}");

    // Rename + move: still removed + added, with the moved datablock under its new name.
    h.run("D.objects.get('Crate').location = [2, 0, 0]; return 1");
    let diff = h.diff("base");
    assert_eq!(diff["objects"]["removed"], json!(["Box"]), "{diff}");
    assert_eq!(diff["objects"]["added"], json!(["Crate"]), "{diff}");

    // A material rename is a removal plus an addition of that material.
    h.run("D.materials.get('Wood').name = 'Oak'; return 1");
    let diff = h.diff("base");
    assert_eq!(diff["materials"]["removed"], json!(["Wood"]), "{diff}");
    assert_eq!(diff["materials"]["added"], json!(["Oak"]), "{diff}");

    // The same holds across snapshot.restore's file reload.
    h.ok("snapshot.restore", json!({"name": "base"}));
    h.run("D.objects.get('Box').name = 'Crate'; return 1");
    let diff = h.diff("base");
    assert_eq!(diff["objects"]["removed"], json!(["Box"]), "{diff}");
    assert_eq!(diff["objects"]["added"], json!(["Crate"]), "{diff}");

    // An empty (no data) is no different: its rename is removed + added too.
    h.run("D.objects.get('Marker').name = 'Pivot'; return 1");
    let diff = h.diff("base");
    assert_eq!(
        diff["objects"]["removed"],
        json!(["Box", "Marker"]),
        "{diff}"
    );
    assert_eq!(
        diff["objects"]["added"],
        json!(["Crate", "Pivot"]),
        "{diff}"
    );

    // Delete + create under the new name reads identically, as it must: a name is the identity.
    h.ok("snapshot.restore", json!({"name": "base"}));
    h.run(
        "D.objects.remove(D.objects.get('Box'));         const me = D.meshes.new('CrateMesh');         me.from_pydata([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], [], [[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]);         C.scene.collection.objects.link(D.objects.new('Crate', me));         return 1",
    );
    let diff = h.diff("base");
    assert_eq!(diff["objects"]["removed"], json!(["Box"]), "{diff}");
    assert_eq!(diff["objects"]["added"], json!(["Crate"]), "{diff}");

    // Two linked duplicates renamed at once: both are removed + added.
    h.ok("snapshot.restore", json!({"name": "base"}));
    h.run(
        "const src = D.objects.get('Box');         const dup = src.copy();         dup.data = src.data;         dup.name = 'Twin';         C.scene.collection.objects.link(dup);         return 1",
    );
    h.ok("snapshot.save", json!({"name": "twins"}));
    h.run(
        "D.objects.get('Box').name = 'Left';         D.objects.get('Twin').name = 'Right';         return 1",
    );
    let diff = h.diff("twins");
    assert_eq!(diff["objects"]["removed"], json!(["Box", "Twin"]), "{diff}");
    assert_eq!(diff["objects"]["added"], json!(["Left", "Right"]), "{diff}");
}
