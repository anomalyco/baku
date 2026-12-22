//! snapshot.save writes the live scene exactly, including datablocks with zero users, so a restore
//! brings them back; session.save writes what Blender's save does, without them. GPU-free.
//! The scene is built through script.run's bpy binding, so this needs the crate's `script` feature.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};

/// A cube and a material nothing uses, built through the bpy binding (object.create and
/// material.create are gone).
const BUILD: &str = r#"const me = D.meshes.new('A');
me.from_pydata([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], [], [[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]);
const ob = D.objects.new('A', me);
C.scene.collection.objects.link(ob);
D.materials.new('Orphan');
return D.objects.length;"#;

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

    /// Users and fake-user flag of material `name`, or null when it does not exist.
    fn material_users(&mut self, name: &str) -> Value {
        let code = format!(
            "const m = D.materials.get({name:?});
return m === null ? null : [m.users, m.use_fake_user];"
        );
        self.ok("script.run", json!({"code": code}))["result"].clone()
    }

    fn assert_clean_diff(&mut self, snapshot: &str) {
        let diff = self.ok("snapshot.diff", json!({"name": snapshot}));
        assert_eq!(diff["objects"]["added"], json!([]), "diff: {diff}");
        assert_eq!(diff["objects"]["removed"], json!([]), "diff: {diff}");
        assert_eq!(diff["objects"]["changed"], json!([]), "diff: {diff}");
        assert_eq!(diff["materials"]["removed"], json!([]), "diff: {diff}");
        assert_eq!(diff["materials"]["added"], json!([]), "diff: {diff}");
        assert_eq!(diff["summary"]["added"], json!(0), "diff: {diff}");
        assert_eq!(diff["summary"]["removed"], json!(0), "diff: {diff}");
        assert_eq!(diff["summary"]["changed"], json!(0), "diff: {diff}");
    }
}

#[test]
fn snapshots_keep_zero_user_datablocks_and_session_save_drops_them() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut h = Harness {
        eng: NativeEngine::init_default(false).expect("ba_init failed"),
        handlers: HandlerRegistry::new(),
        specs: SpecRegistry::load_all(),
        state: SessionState::new("teartest-fix-shim-digest-render-orphans"),
        cfg: BaConfig::default(),
    };
    h.ok("session.reset", json!({}));
    h.ok("script.run", json!({"code": BUILD}));
    assert_eq!(h.material_users("Orphan"), json!([0, false]));

    h.ok("snapshot.save", json!({"name": "s1"}));
    h.ok(
        "script.run",
        json!({"code": "D.materials.new('Later'); return 1"}),
    );
    h.ok("snapshot.restore", json!({"name": "s1"}));
    assert_eq!(
        h.material_users("Orphan"),
        json!([0, false]),
        "snapshot.restore must bring the zero-user material back unchanged"
    );
    assert_eq!(h.material_users("Later"), Value::Null);
    h.assert_clean_diff("s1");

    let dir = std::env::temp_dir().join(format!("ba_save_orphans_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let blend = dir.join("orphans.blend");
    h.ok(
        "session.save",
        json!({"path": blend.to_string_lossy(), "copy": true}),
    );
    h.ok("session.reset", json!({}));
    h.ok("session.open", json!({"path": blend.to_string_lossy()}));
    assert_eq!(
        h.material_users("Orphan"),
        Value::Null,
        "session.save writes what Blender's save does: not the zero-user material"
    );
    let diff = h.ok("snapshot.diff", json!({"name": "s1"}));
    assert_eq!(
        diff["materials"]["removed"],
        json!(["Orphan"]),
        "diff: {diff}"
    );
    assert_eq!(diff["objects"]["changed"], json!([]), "diff: {diff}");
    let _ = std::fs::remove_dir_all(&dir);
}
