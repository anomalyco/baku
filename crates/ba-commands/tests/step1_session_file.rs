//! session.info's file: the size and modification time of the .blend this session has open,
//! so an agent can tell whether anything saved over it since it last read the scene. Stable
//! while the file does not change, different after another tool writes over it, absent for a
//! session that has no file. GPU-free, on the shared engine.
#![cfg(feature = "script")]

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::shared_engine;
use serde_json::{Value, json};

/// Adds a cube mesh object named `name` through the bpy binding, the only way to make one.
const CUBE_JS: &str = "const me = D.meshes.new(name + 'Me');\nme.from_pydata([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],\n                [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], [],\n               [[0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1], [1, 5, 6, 2],\n                [2, 6, 7, 3], [3, 7, 4, 0]]);\nC.scene.collection.objects.link(D.objects.new(name, me));";

#[test]
fn file_state_follows_the_saved_blend() {
    shared_engine(|eng| {
        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("teartest-session-file-state");
        let mut cfg = BaConfig::default();
        let mut ok = |cmd: &str, params: Value| -> Value {
            handlers
                .dispatch(cmd, &params, eng, &mut state, &mut cfg, &specs)
                .unwrap_or_else(|e| panic!("{cmd} {params} failed: {e:?}"))
        };
        let dir = std::env::temp_dir().join(format!("ba_step1_file_state_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let mine = dir.join("mine.blend");
        let theirs = dir.join("theirs.blend");

        // A session with no file reports no file state.
        ok("session.reset", json!({}));
        assert!(
            ok("session.info", json!({})).get("file").is_none(),
            "an unsaved scene has no file"
        );

        ok(
            "script.run",
            json!({"code": format!("const name = 'Box';\n{CUBE_JS}")}),
        );
        ok("session.save", json!({"path": mine.to_str().unwrap()}));
        let first = ok("session.info", json!({}))["file"].clone();
        assert!(
            first["size"].as_u64().is_some_and(|size| size > 0)
                && first["mtime"].as_f64().is_some(),
            "{first}"
        );
        // Nothing changed, so the file state is the same; reading the scene did not touch it.
        ok("scene.inspect", json!({}));
        assert_eq!(
            ok("session.info", json!({}))["file"],
            first,
            "unchanged file"
        );

        // A bigger scene saved elsewhere, then written over the file this session has open:
        // the session's own scene is untouched, but the file state says the file changed.
        for i in 0..20 {
            ok(
                "script.run",
                json!({"code": format!("const name = 'Extra{i}';\n{CUBE_JS}")}),
            );
        }
        ok("session.save", json!({"path": theirs.to_str().unwrap()}));
        ok("session.open", json!({"path": mine.to_str().unwrap()}));
        let reopened = ok("session.info", json!({}))["file"].clone();
        assert_eq!(reopened["size"], first["size"], "{reopened}");
        std::fs::copy(&theirs, &mine).expect("another tool writes over the open file");
        let changed = ok("session.info", json!({}))["file"].clone();
        assert_ne!(changed, reopened, "{changed} vs {reopened}");
        assert!(
            changed["size"].as_u64() > reopened["size"].as_u64(),
            "{changed} vs {reopened}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    });
}
