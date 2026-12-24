//! The registry on the native engine: every command of the spec is served, a failed command
//! leaves the session as it found it, and a program reaches the session's commands, files and
//! journal through `script.run`.

use crate::{CommandContext, HandlerRegistry, SessionState};
use ba_core::dom::{NativeEngine, ResetSpec};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::SpecRegistry;
use serde_json::{Value, json};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);

struct Session {
    engine: NativeEngine,
    state: SessionState,
    config: BaConfig,
    specs: SpecRegistry,
    reg: HandlerRegistry,
    dir: tempfile::TempDir,
}

impl Session {
    /// Blender's factory scene: Cube, Camera and Light.
    fn factory() -> Self {
        let bytes = ResetSpec {
            factory: true,
            ..Default::default()
        }
        .encode()
        .expect("reset scene");
        let id = format!(
            "registry-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        Self {
            engine: NativeEngine::from_bytes(&bytes).expect("native engine"),
            state: SessionState::new(id),
            config: BaConfig::default(),
            specs: SpecRegistry::load_all(),
            reg: HandlerRegistry::new(),
            dir: tempfile::tempdir().expect("temp dir"),
        }
    }

    fn call(&mut self, cmd: &str, params: Value) -> Result<Value, CommandError> {
        self.reg.dispatch(
            cmd,
            &params,
            &mut self.engine,
            &mut self.state,
            &mut self.config,
            &self.specs,
        )
    }

    fn ok(&mut self, cmd: &str, params: Value) -> Value {
        self.call(cmd, params)
            .unwrap_or_else(|e| panic!("{cmd} failed: {:?} {} {:?}", e.code, e.message, e.details))
    }

    fn err(&mut self, cmd: &str, params: Value) -> CommandError {
        match self.call(cmd, params) {
            Ok(value) => panic!("{cmd} succeeded: {value:#}"),
            Err(error) => error,
        }
    }

    fn cube_x(&self) -> f64 {
        let location = crate::shots::rna_value(&self.engine, "data.objects[\"Cube\"].location");
        location.expect("location")[0].as_f64().expect("x")
    }
}

#[test]
fn every_command_of_the_spec_has_a_handler() {
    let specs = SpecRegistry::load_all();
    let handler_names: Vec<String> = HandlerRegistry::new()
        .names()
        .into_iter()
        .filter(|s| !s.starts_with("ext.v2."))
        .collect();
    assert_eq!(handler_names, specs.names());
    for name in crate::handlers::physics::script_functions() {
        assert!(specs.get(name).is_none(), "{name} is a command");
    }
}

fn moved_then_failed(ctx: &mut CommandContext<'_>, _params: &Value) -> Result<Value, CommandError> {
    let cube = ctx
        .engine
        .find(ba_core::dom::Kind::Object, "Cube")
        .expect("Cube");
    ctx.engine
        .set_vec(cube, "location", &[4., 0., 0.])
        .expect("write");
    Err(CommandError::new(ErrorCode::InvalidState, "after the edit"))
}

#[test]
fn a_failed_command_leaves_the_scene_and_the_dirty_flag() {
    let mut s = Session::factory();
    // camera.fit writes the scene, so the registry marks the session dirty before the handler.
    s.reg.register("camera.fit", moved_then_failed);
    let bytes = s.engine.exact_save().to_vec();
    let count = s.state.command_count;
    let error = s.err("camera.fit", json!({}));
    assert_eq!(error.message, "after the edit");
    assert_eq!(s.engine.exact_save(), bytes.as_slice());
    assert!(!s.state.dirty);
    assert_eq!(s.state.command_count, count);
    assert_eq!(s.cube_x(), 0.0);
}

#[test]
fn a_command_writes_through_the_sessions_journal() {
    let mut s = Session::factory();
    let path = s.dir.path().join("scene.glb");
    let path = path.to_string_lossy().into_owned();
    s.ok("export.glb", json!({"path": path}));
    assert!(std::path::Path::new(&path).is_file());
    // Without a restore point nothing is kept.
    assert!(s.state.files.is_empty());
    // A snapshot is a restore point for the files the session writes after it.
    s.ok("snapshot.save", json!({"name": "before"}));
    let point = s.state.latest_file_point().expect("a restore point");
    assert!(!s.state.files.touched_since(point));
    s.ok("export.glb", json!({"path": path}));
    assert!(s.state.files.touched_since(point));
}

#[test]
fn loading_a_scene_stamps_the_files_it_reads() {
    let mut s = Session::factory();
    let library = s.dir.path().join("library.blend");
    let library = library.to_string_lossy().into_owned();
    s.ok("session.save", json!({"path": library}));
    s.ok("session.reset", json!({}));
    assert!(s.state.inputs.library_receipts().is_empty());
    // A linked library is read at the load: its receipt is taken then, so a render of this
    // session verifies the file instead of refusing one it never saw.
    s.ok(
        "asset.load",
        json!({"path": library, "link": true, "datablocks": {"objects": ["Cube"]}}),
    );
    let receipts = s.state.inputs.library_receipts();
    assert_eq!(receipts.len(), 1, "{receipts:?}");
    assert!(receipts.values().all(Option::is_some), "{receipts:?}");
    s.state.inputs.verify_libraries().unwrap();

    // A scene that replaces this one starts from its own files.
    s.ok("session.reset", json!({}));
    assert!(s.state.inputs.library_receipts().is_empty());
    assert!(s.state.inputs.inspection_error().is_none());
}

