//! The datablock digest is byte-for-byte over the saved datablocks, so snapshot.diff sees real
//! edits that a rounded, field-by-field digest could lose: two locations that print the same at
//! 6 significant digits, and whole floats that equal their integer spelling. GPU-free.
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

    fn run(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code}))
    }

    /// Diff after moving A from `before` to `after` (x of location), with what Blender holds.
    fn diff_location(&mut self, before: f64, after: f64) -> (Value, f64) {
        self.run(&format!(
            "D.objects.get('A').location = [{before}, 0, 0]; return 1"
        ));
        self.ok("snapshot.save", json!({"name": "s"}));
        self.run(&format!(
            "D.objects.get('A').location = [{after}, 0, 0]; return 1"
        ));
        let x = self.ok(
            "script.run",
            json!({"code": "return D.objects.get('A').location[0]"}),
        )["result"]
            .as_f64()
            .unwrap();
        (self.ok("snapshot.diff", json!({"name": "s"})), x)
    }
}

#[test]
fn digest_reports_edits_below_six_significant_digits() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut h = Harness {
        eng: NativeEngine::init_default(false).expect("ba_init failed"),
        handlers: HandlerRegistry::new(),
        specs: SpecRegistry::load_all(),
        state: SessionState::new("teartest-r2-digestprec"),
        cfg: BaConfig::default(),
    };
    h.ok("session.reset", json!({}));
    h.run(
        "const me = D.meshes.new('A');\
         me.from_pydata([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], [], [[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]);\
         C.scene.collection.objects.link(D.objects.new('A', me));\
         return 1",
    );

    // Both print as 1234.56 / 1.23457 with 6 significant digits; both are real edits.
    for (before, after) in [(1234.561, 1234.564), (1.234567, 1.234575)] {
        let (diff, x) = h.diff_location(before, after);
        assert_eq!(
            diff["objects"]["changed"],
            json!(["A"]),
            "{before} -> {after} not reported: {diff}"
        );
        assert_eq!(diff["summary"]["changed"], json!(1), "{diff}");
        assert!((x - after).abs() < 1e-4, "{before} -> {after}: {x}");
    }

    // A whole float stays equal to its integer spelling.
    let (diff, _) = h.diff_location(3.0, 3.0);
    assert_eq!(diff["summary"]["changed"], json!(0), "{diff}");
    h.run("D.objects.get('A')['n'] = 3; return 1");
    h.ok("snapshot.save", json!({"name": "s"}));
    h.run("D.objects.get('A')['n'] = 3.0; return 1");
    let diff = h.ok("snapshot.diff", json!({"name": "s"}));
    assert_eq!(diff["summary"]["changed"], json!(0), "{diff}");
}
