//! session.info digest=true: the contact-sheet content digest of the scene. Unchanged scene, same
//! digest; a property change changes the scene hash; a change to one camera changes only that
//! camera's hash. GPU-free, on the shared engine.
//! The scene is built through script.run's bpy binding, so this needs the crate's `script` feature.
#![cfg(feature = "script")]

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::shared_engine;
use serde_json::{Value, json};

/// A cube plus two cameras, built through the bpy binding (object.create is gone).
const BUILD: &str = r#"const V = [[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]];
const F = [[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]];
const me = D.meshes.new('Box');
me.from_pydata(V, [], F);
const box = D.objects.new('Box', me);
C.scene.collection.objects.link(box);
for (const name of ['CamA', 'CamB']) {
  const ob = D.objects.new(name, D.cameras.new(name));
  C.scene.collection.objects.link(ob);
}
return D.objects.length;"#;

#[test]
fn digest_follows_scene_and_camera_changes() {
    shared_engine(|eng| {
        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("teartest-session-digest");
        let mut cfg = BaConfig::default();
        let mut ok = |cmd: &str, params: Value| -> Value {
            handlers
                .dispatch(cmd, &params, eng, &mut state, &mut cfg, &specs)
                .unwrap_or_else(|e| panic!("{cmd} {params} failed: {e:?}"))
        };
        ok("session.reset", json!({}));
        ok("script.run", json!({"code": BUILD}));
        let digest = |ok: &mut dyn FnMut(&str, Value) -> Value| {
            ok("session.info", json!({"digest": true}))["digest"].clone()
        };
        let first = digest(&mut ok);
        assert!(
            first["scene"].as_str().is_some_and(|h| h.len() == 16),
            "{first}"
        );
        assert_eq!(digest(&mut ok), first, "unchanged scene");

        ok(
            "script.run",
            json!({"code": "D.objects.get('Box').location = [0, 0, 2]; return 1"}),
        );
        let moved = digest(&mut ok);
        assert_ne!(moved["scene"], first["scene"]);
        assert_eq!(moved["cameras"], first["cameras"]);

        ok(
            "script.run",
            json!({"code": "D.objects.get('CamA').location = [3, -3, 1]; return 1"}),
        );
        let cam = digest(&mut ok);
        assert_eq!(cam["scene"], moved["scene"], "a camera-only change");
        assert_ne!(cam["cameras"]["CamA"], moved["cameras"]["CamA"]);
        assert_eq!(cam["cameras"]["CamB"], moved["cameras"]["CamB"]);
        // Adding or removing timeline markers (bound or unbound) leaves the digest unchanged.
        ok(
            "script.run",
            json!({"code": "const m = C.scene.timeline_markers.new('Shot1', {frame: 1}); m.camera = D.objects.get('CamA'); return 1"}),
        );
        assert_eq!(
            digest(&mut ok),
            cam,
            "bound marker add must not change digest"
        );
        ok(
            "script.run",
            json!({"code": "C.scene.timeline_markers.new('NoteOnly', {frame: 5}); return 1"}),
        );
        assert_eq!(
            digest(&mut ok),
            cam,
            "unbound marker add must not change digest"
        );
        ok(
            "script.run",
            json!({"code": "C.scene.timeline_markers.remove(C.scene.timeline_markers.get('NoteOnly')); return 1"}),
        );
        assert_eq!(digest(&mut ok), cam, "marker remove must not change digest");

        // Without digest the result has none.
        assert!(ok("session.info", json!({})).get("digest").is_none());
    });
}
