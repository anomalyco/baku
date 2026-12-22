//! A key that stores the F-curve's old value instead of the value the script just set: a frame
//! change (frame_set) or an update (view_layer.update, depsgraph.update) between the write and
//! keyframe_insert evaluates the F-curve over the write, so the keys repeat old values and the
//! animation comes out flat. script.run warns, naming the object, the data_path with its index
//! and the frames; the right order (frame_set, then set, then key; or a key at an explicit frame)
//! and a value held on purpose do not warn. GPU-free, on the shared engine.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::{NativeEngine, shared_engine};
use serde_json::{Value, json};

struct Session<'a> {
    eng: &'a mut NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl<'a> Session<'a> {
    fn new(eng: &'a mut NativeEngine, name: &str) -> Self {
        let mut session = Self {
            eng,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new(name),
            cfg: BaConfig::default(),
        };
        session.run("return 0;");
        session
    }

    /// The whole script.run result: the program made a fresh empty object `name` and ran `body`
    /// with it as `ob`, returning the keyed values of location[2].
    fn keyed(&mut self, name: &str, body: &str) -> Value {
        let code = format!(
            r#"
            for (const o of [...D.objects]) D.objects.remove(o, {{do_unlink: true}});
            for (const a of [...D.actions]) D.actions.remove(a);
            const ob = D.objects.new("{name}", null);
            C.scene.collection.objects.link(ob);
            C.scene.frame_set(1);
            {body}
            const ad = ob.animation_data;
            const curve = ad.action.layers[0].strips[0].channelbag(ad.action_slot).fcurves
                .find("location", {{index: 2}});
            return [...curve.keyframe_points].map((k) => [k.co[0], k.co[1]]);
            "#
        );
        self.run(&code)
    }

    fn run(&mut self, code: &str) -> Value {
        let params = json!({"code": code});
        self.handlers
            .dispatch(
                "script.run",
                &params,
                self.eng,
                &mut self.state,
                &mut self.cfg,
                &self.specs,
            )
            .unwrap_or_else(|e| panic!("script.run failed: {e:?}"))
    }
}

fn warnings(out: &Value) -> Vec<String> {
    out["warnings"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(String::from)
        .collect()
}

/// The trap: set, frame_set, keyframe_insert over four frames. Each frame change after the first
/// key puts the F-curve's value back, so every later key repeats frame 1's value; the run names
/// Object 'Hop' location[2] and frames 2 to 4.
#[test]
fn a_key_after_a_frame_change_that_replaced_the_write_warns() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-keyclob-trap");
        let out = s.keyed(
            "Hop",
            r#"for (let f = 1; f <= 4; f++) {
                ob.location.z = f;
                C.scene.frame_set(f);
                ob.keyframe_insert("location", 2);
            }"#,
        );
        assert_eq!(
            out["result"],
            json!([[1, 1], [2, 1], [3, 1], [4, 1]]),
            "the trap keys frame 1's value everywhere: {out}"
        );
        let named = warnings(&out);
        assert_eq!(named.len(), 1, "{named:?}");
        assert!(
            named[0].starts_with(
                "Object 'Hop' location[2]: keyframe_insert() at frames 2, 3, 4 stored the F-curve's old value"
            ),
            "{named:?}"
        );
        assert!(named[0].contains("(frame 2: set 2, keyed 1)"), "{named:?}");
        assert!(
            named[0].contains(
                "Set the value after frame_set(), or insert the key before changing frames"
            ),
            "{named:?}"
        );
    });
}

/// The same trap through an update instead of a frame change: the key tags the animation, so
/// view_layer.update() evaluates the F-curve over the next write.
#[test]
fn a_key_after_an_update_that_replaced_the_write_warns() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-keyclob-update");
        let out = s.keyed(
            "Lift",
            r#"for (let f = 1; f <= 3; f++) {
                ob.location.z = f * 10;
                C.view_layer.update();
                ob.keyframe_insert("location", 2, f);
            }"#,
        );
        assert_eq!(out["result"], json!([[1, 10], [2, 10], [3, 10]]), "{out}");
        let named = warnings(&out);
        assert_eq!(named.len(), 1, "{named:?}");
        assert!(
            named[0].starts_with("Object 'Lift' location[2]: keyframe_insert() at frames 2, 3 "),
            "{named:?}"
        );
    });
}

/// The right orders key the values the script set and warn about nothing: frame_set, then set,
/// then key; set and key at an explicit frame; set again after the frame change.
#[test]
fn keys_in_the_right_order_do_not_warn() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-keyclob-right");
        for (name, body) in [
            (
                "After",
                r#"for (let f = 1; f <= 4; f++) {
                    C.scene.frame_set(f);
                    ob.location.z = f;
                    ob.keyframe_insert("location", 2);
                }"#,
            ),
            (
                "Explicit",
                r#"for (let f = 1; f <= 4; f++) {
                    ob.location.z = f;
                    ob.keyframe_insert("location", 2, f);
                }"#,
            ),
            (
                "Again",
                r#"for (let f = 1; f <= 4; f++) {
                    ob.location.z = f;
                    C.scene.frame_set(f);
                    ob.location.z = f;
                    ob.keyframe_insert("location", 2);
                }"#,
            ),
        ] {
            let out = s.keyed(name, body);
            assert_eq!(
                out["result"],
                json!([[1, 1], [2, 2], [3, 3], [4, 4]]),
                "{name}: {out}"
            );
            assert_eq!(warnings(&out), Vec::<String>::new(), "{name}: {out}");
        }
    });
}

/// A value held on purpose: the same value set and keyed after each frame change. The F-curve
/// gives back what the script wrote, so nothing was replaced and nothing warns.
#[test]
fn a_deliberate_hold_does_not_warn() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-keyclob-hold");
        let out = s.keyed(
            "Still",
            r#"for (let f = 1; f <= 4; f++) {
                ob.location.z = 5;
                C.scene.frame_set(f);
                ob.keyframe_insert("location", 2);
            }"#,
        );
        assert_eq!(
            out["result"],
            json!([[1, 5], [2, 5], [3, 5], [4, 5]]),
            "{out}"
        );
        assert_eq!(warnings(&out), Vec::<String>::new(), "{out}");
    });
}
