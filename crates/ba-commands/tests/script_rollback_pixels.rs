//! A failed script.run's rollback brings back images exactly as they were before it, unsaved
//! pixel edits included: a dirty image's buffer is not in the pre-run .blend the rollback reopens,
//! so reopening alone would regenerate a generated one blank and clean, and bring a packed one back
//! as it was when packed. A clean packed image's pixels are in that file and come back as they are
//! (with alpha: a packed image without one comes back opaque, as its PNG has it).
#![cfg(feature = "script")]

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError};
use ba_spec::SpecRegistry;
use blender_sys::{BlenderEngine, shared_engine};
use serde_json::{Value, json};

struct Session<'a> {
    eng: &'a BlenderEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl<'a> Session<'a> {
    fn new(eng: &'a BlenderEngine, name: &str) -> Self {
        let mut session = Self {
            eng,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new(name),
            cfg: BaConfig::default(),
        };
        session.call("session.reset", json!({})).expect("reset");
        session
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

    /// The run's whole return value: inline, or in result_file past the inline limit.
    fn run(&mut self, code: &str) -> Value {
        let params = json!({"code": code});
        let out = self
            .call("script.run", params)
            .unwrap_or_else(|e| panic!("{code} failed: {e:?}"));
        match out.get("result_file").and_then(Value::as_str) {
            Some(path) => serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap(),
            None => out["result"].clone(),
        }
    }

    fn fails(&mut self, code: &str) -> CommandError {
        self.call("script.run", json!({"code": code}))
            .expect_err("the run fails")
    }

    /// Every pixel, dirty flag, packed size and source of the named images, with the frame and
    /// the object count.
    fn images(&mut self, names: &[&str]) -> Value {
        self.run(&format!(
            "const state = {{frame: C.scene.frame_current, objects: C.scene.objects.length}};\n\
             for (const name of {}) {{\n\
               const image = D.images[name];\n\
               state[name] = {{pixels: Array.from(image.pixels), dirty: image.is_dirty, \
                 packed: image.packed_file ? image.packed_file.size : null, source: image.source}};\n\
             }}\n\
             return state;",
            json!(names)
        ))
    }
}

/// A byte image G and a float image F, generated and then painted: values no generator gives.
const PAINTED: &str = "const g = D.images.new('G', 4, 4);\n\
    g.pixels.foreach_set(new Float32Array(64).map((_, i) => ((i * 37) % 256) / 255));\n\
    const f = D.images.new('F', 4, 4, false, true);\n\
    f.pixels.foreach_set(new Float32Array(64).map((_, i) => i / 64 + 0.001));\n\
    return null;";

/// Changes other than pixels, then a failure.
const OTHER_THEN_FAIL: &str = "C.scene.frame_current = 7;\n\
    C.scene.collection.objects.link(D.objects.new('x', null));\n\
    throw new Error('spike');";

#[test]
fn a_rolled_back_run_keeps_unsaved_painted_pixels() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-px-other");
        s.run(PAINTED);
        let before = s.images(&["G", "F"]);
        assert_eq!(before["G"]["dirty"], true, "{before}");
        assert_eq!(before["F"]["dirty"], true, "{before}");
        assert_eq!(before["G"]["source"], "GENERATED", "{before}");

        let error = s.fails(OTHER_THEN_FAIL);
        let details = error.details.clone().unwrap_or_default();
        assert_eq!(details["rolled_back"], true, "{error:?}");
        assert!(details.get("pixels_not_restored").is_none(), "{error:?}");
        assert_eq!(s.images(&["G", "F"]), before);
    });
}

#[test]
fn a_rolled_back_run_that_painted_keeps_the_pixels_from_before_it() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-px-painted");
        s.run(PAINTED);
        let before = s.images(&["G", "F"]);

        let error = s.fails(
            "D.images['G'].pixels.foreach_set(new Float32Array(64).fill(0.9));\n\
             D.images['F'].pixels.foreach_set(new Float32Array(64).fill(0.9));\n\
             C.scene.frame_current = 7;\n\
             throw new Error('spike');",
        );
        assert_eq!(
            error.details.clone().unwrap_or_default()["rolled_back"],
            true,
            "{error:?}"
        );
        assert_eq!(s.images(&["G", "F"]), before);
    });
}

#[test]
fn a_rolled_back_run_leaves_a_packed_image_as_it_was() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-px-packed");
        s.run(
            "const p = D.images.new('P', 4, 4, true);\n\
             p.pixels.foreach_set(new Float32Array(64).map((_, i) => ((i * 53) % 256) / 255));\n\
             p.pack();\n\
             return null;",
        );
        let before = s.images(&["P"]);
        assert_eq!(before["P"]["dirty"], false, "{before}");
        assert!(
            before["P"]["packed"].as_u64().is_some_and(|n| n > 0),
            "{before}"
        );

        let error = s.fails(
            "D.images['P'].pixels.foreach_set(new Float32Array(64).fill(0.9));\n\
             C.scene.frame_current = 7;\n\
             throw new Error('spike');",
        );
        assert_eq!(
            error.details.clone().unwrap_or_default()["rolled_back"],
            true,
            "{error:?}"
        );
        assert_eq!(s.images(&["P"]), before);
    });
}

#[test]
fn a_rolled_back_run_keeps_the_pixels_a_packed_image_was_painted_after_packing() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-px-packed-painted");
        s.run(
            "const p = D.images.new('P', 4, 4, true);\n\
             p.pixels.foreach_set(new Float32Array(64).map((_, i) => ((i * 53) % 256) / 255));\n\
             p.pack();\n\
             p.pixels.foreach_set(new Float32Array(64).map((_, i) => ((i * 29) % 256) / 255));\n\
             return null;",
        );
        let before = s.images(&["P"]);
        assert_eq!(before["P"]["dirty"], true, "{before}");
        assert!(
            before["P"]["packed"].as_u64().is_some_and(|n| n > 0),
            "{before}"
        );

        let error = s.fails(
            "D.images['P'].pixels.foreach_set(new Float32Array(64).fill(0.9));\n\
             C.scene.frame_current = 7;\n\
             throw new Error('spike');",
        );
        let details = error.details.clone().unwrap_or_default();
        assert_eq!(details["rolled_back"], true, "{error:?}");
        assert!(details.get("pixels_not_restored").is_none(), "{error:?}");
        assert_eq!(s.images(&["P"]), before);
    });
}

#[test]
fn a_rolled_back_run_without_painted_images_keeps_a_clean_generated_one() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-px-clean");
        s.run("D.images.new('C', 4, 4); return null;");
        let before = s.images(&["C"]);
        assert_eq!(before["C"]["dirty"], false, "{before}");

        s.fails(OTHER_THEN_FAIL);
        assert_eq!(s.images(&["C"]), before);
    });
}
