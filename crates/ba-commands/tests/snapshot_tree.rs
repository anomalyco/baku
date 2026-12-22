//! Snapshot tree invariants with the unified snapshot commands: a snapshot's parent is the
//! current snapshot when it was saved, re-using a name keeps its parent, undo walks the parent
//! chain, and defaulting to a missing current snapshot is a state error, not a params error.
//! The scene is built through script.run's bpy binding, so this needs the crate's `script` feature.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, ErrorCode};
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
    fn new(name: &str) -> Self {
        Self {
            eng: NativeEngine::init_default(false).expect("ba_init failed"),
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new(name),
            cfg: BaConfig::default(),
        }
    }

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

    /// (name, current) rows of session.info, in creation order.
    fn rows(&mut self) -> Vec<(String, bool)> {
        self.ok("session.info", json!({}))["snapshots"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| {
                (
                    s["name"].as_str().unwrap().to_string(),
                    s["current"].as_bool().unwrap(),
                )
            })
            .collect()
    }
}

#[test]
fn snapshot_parent_chain_and_no_current_is_state_error() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut h = Harness::new("test-snapshot-tree");

    // No current snapshot: schema-valid params, so INVALID_STATE with a hint.
    for (cmd, params) in [
        ("snapshot.restore", json!({})),
        ("snapshot.diff", json!({})),
    ] {
        let err = h.call(cmd, params).unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidState, "{}", err.message);
        assert!(
            err.fix_hint.as_deref().unwrap().contains("snapshot.save"),
            "{:?}",
            err.fix_hint
        );
    }

    // save s1; save (snap-0001, parent s1); a named snapshot chains the current one.
    h.ok(
        "script.run",
        json!({"code": "C.scene.collection.objects.link(D.objects.new('Alpha', null)); return 1"}),
    );
    h.ok("snapshot.save", json!({"name": "s1"}));
    let auto = h.ok("snapshot.save", json!({}));
    assert_eq!(auto["name"], "snap-0001");
    assert_eq!(auto["parent"], "s1");
    assert_eq!(
        h.rows(),
        vec![("s1".to_string(), false), ("snap-0001".to_string(), true)]
    );

    let s2 = h.ok("snapshot.save", json!({"name": "s2"}));
    assert_eq!(s2["parent"], "snap-0001");
    // Re-using a name overwrites it in place and keeps its parent.
    let resaved = h.ok("snapshot.save", json!({"name": "s2"}));
    assert_eq!(resaved["parent"], "snap-0001");
    assert_eq!(
        h.rows(),
        vec![
            ("s1".to_string(), false),
            ("snap-0001".to_string(), false),
            ("s2".to_string(), true),
        ]
    );

    // Undo walks parents: s2 -> snap-0001 -> s1, then NOT_FOUND.
    let undone = h.ok("snapshot.restore", json!({"steps": -1}));
    assert_eq!(undone["name"], "snap-0001");
    let undone = h.ok("snapshot.restore", json!({"steps": -1}));
    assert_eq!(undone["name"], "s1");
    let err = h
        .call("snapshot.restore", json!({"steps": -1}))
        .unwrap_err();
    assert_eq!(err.code, ErrorCode::NotFound);
    h.ok("snapshot.restore", json!({"name": "s2"}));
    let err = h
        .call("snapshot.restore", json!({"steps": -4}))
        .unwrap_err();
    assert_eq!(err.code, ErrorCode::NotFound);

    // Every parent chain terminates.
    for start in h.state.snapshots.keys() {
        let mut cur = Some(start.clone());
        let mut hops = 0;
        while let Some(c) = cur {
            hops += 1;
            assert!(hops <= h.state.snapshots.len(), "parent cycle from {start}");
            cur = h.state.snapshots.get(&c).and_then(|m| m.parent.clone());
        }
    }

    h.state.clear_snapshots();
    restore_name_is_only_a_snapshot_name(&mut h);
}

/// One Blender per process, so this runs inside the test above.
fn restore_name_is_only_a_snapshot_name(h: &mut Harness) {
    h.ok("snapshot.save", json!({"name": "base"}));
    h.ok("snapshot.save", json!({"name": "edit"}));

    // Undo has one form, steps; names are looked up as names.
    for name in ["-1", "undo", "previous", "prev"] {
        let err = h
            .call("snapshot.restore", json!({"name": name}))
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::NotFound, "{name}: {}", err.message);
    }
    assert_eq!(h.state.current_snapshot.as_deref(), Some("edit"));

    // A snapshot may be called "undo": restoring it by name loads it, not its parent.
    h.ok("snapshot.save", json!({"name": "undo"}));
    h.ok("snapshot.save", json!({"name": "later"}));
    let restored = h.ok("snapshot.restore", json!({"name": "undo"}));
    assert_eq!(restored["name"], "undo");

    // name and steps together are ambiguous.
    let err = h
        .call("snapshot.restore", json!({"name": "base", "steps": -1}))
        .unwrap_err();
    assert_eq!(err.code, ErrorCode::ValidationError);
    assert_eq!(h.state.current_snapshot.as_deref(), Some("undo"));

    h.state.clear_snapshots();
}
