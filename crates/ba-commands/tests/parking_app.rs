//! `bpy.app` is frozen on the native engine so scripts cannot mutate un-parkable process globals.

use ba_commands::{HandlerRegistry, SessionState, checkpoint};
use ba_protocol::{BaConfig, CommandError};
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
        session.ok("session.reset", json!({}));
        std::fs::create_dir_all(&session.state.scratch_dir).unwrap();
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

    fn ok(&mut self, cmd: &str, params: Value) -> Value {
        self.call(cmd, params.clone())
            .unwrap_or_else(|e| panic!("{cmd} {params} failed: {e:?}"))
    }

    fn run(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({ "code": code }))["result"].clone()
    }
}

#[test]
fn bpy_app_is_frozen_and_session_stays_parkable() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-parking-app");
        let dir = tempfile::tempdir().unwrap();

        assert_eq!(
            s.run("return typeof bpy.app.version_string;"),
            json!("string")
        );

        for write in [
            "bpy.app.version_string = '9.9';",
            "bpy.app.debug_value = 7;",
        ] {
            let refused = s.call("script.run", json!({ "code": write }));
            assert!(
                refused.is_err(),
                "writing a frozen bpy.app member must fail, got {refused:?}"
            );
        }

        let epoch = dir.path().join("epoch");
        std::fs::create_dir_all(&epoch).unwrap();
        let meta = checkpoint::save(&epoch, s.eng, &mut s.state).expect("session stays parkable");
        checkpoint::restore(&epoch, &meta, s.eng, &mut s.state).expect("checkpoint restores");
    });
}
