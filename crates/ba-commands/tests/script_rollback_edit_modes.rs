//! A failed atomic script.run rolls back to the scene as the session held it, edits that live in
//! an object's mode included: an object left in Edit Mode keeps its edits in its edit data (an edit
//! mesh, edit curve or text) and a dyntopo sculpt in its sculpt BMesh until they are flushed, as
//! Blender's save flushes them. After the rollback the object is in the same mode with the same
//! edits. bpy.app writes are undone too; a run with atomic: false keeps them.
//!
//! Each case compares a twin (the first script, then the read) with the same first script followed
//! by a failing atomic run (the read only after the rollback: reading in the mode would flush).

use ba_commands::{HandlerRegistry, SessionState};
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
    fn new(eng: &'a mut NativeEngine) -> Self {
        Self {
            eng,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new("test-rollback-edit-modes"),
            cfg: BaConfig {
                gpu: ba_protocol::GpuMode::Off,
                cycles_device: "CPU".into(),
                ..BaConfig::default()
            },
        }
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

    fn run(&mut self, code: &str) -> Value {
        self.call("script.run", json!({"code": code}))
            .unwrap_or_else(|e| panic!("{code} failed: {e:?}"))["result"]
            .clone()
    }

    fn fail(&mut self, code: &str, atomic: bool) -> CommandError {
        self.call("script.run", json!({"code": code, "atomic": atomic}))
            .expect_err("the run fails")
    }
}

/// Changes the frame and fails: the rollback reopens the scene saved before it.
const FAIL: &str = "C.scene.frame_current = 2; throw Error('boom');";

/// The twin's read, and the read after `first` and a failed atomic run; also the frame after
/// the rollback (the failing run's change is undone).
fn twin_and_rollback(s: &mut Session<'_>, first: &str, read: &str) -> (Value, Value) {
    s.call("session.reset", json!({})).unwrap();
    s.run(first);
    let twin = s.run(read);
    s.call("session.reset", json!({})).unwrap();
    s.run(first);
    let err = s.fail(FAIL, true);
    let details = err.details.clone().unwrap_or_default();
    assert_eq!(details["rolled_back"], json!(true), "{err:?}");
    assert_eq!(s.run("return C.scene.frame_current;"), json!(1));
    let after = s.run(read);
    (twin, after)
}

#[test]
fn rollback_keeps_an_edit_mesh_and_edit_mode() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let first = "bpy.ops.mesh.primitive_cube_add({}); bpy.ops.object.mode_set({mode: 'EDIT'}); \
                     bpy.ops.mesh.select_all({action: 'SELECT'}); bpy.ops.mesh.subdivide({});";
        let read = "const ob = C.active_object; const mode = ob.mode; \
                    bpy.ops.object.mode_set({mode: 'OBJECT'}); \
                    return {mode, verts: Array.from(ob.data.vertices).map(v => v.co.toArray())};";
        let (twin, after) = twin_and_rollback(&mut s, first, read);
        assert_eq!(twin["mode"], json!("EDIT"));
        assert_eq!(twin["verts"].as_array().unwrap().len(), 26, "{twin}");
        assert_eq!(after, twin);
    });
}

#[test]
fn rollback_keeps_an_edit_curve() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let first = "bpy.ops.curve.primitive_bezier_curve_add({}); bpy.ops.object.mode_set({mode: 'EDIT'}); \
                     bpy.ops.curve.select_all({action: 'SELECT'}); bpy.ops.curve.subdivide({number_cuts: 2});";
        let read = "const ob = C.active_object; const mode = ob.mode; \
                    bpy.ops.object.mode_set({mode: 'OBJECT'}); \
                    return {mode, points: Array.from(ob.data.splines[0].bezier_points).map(p => p.co.toArray())};";
        let (twin, after) = twin_and_rollback(&mut s, first, read);
        assert_eq!(twin["mode"], json!("EDIT"));
        assert_eq!(twin["points"].as_array().unwrap().len(), 4, "{twin}");
        assert_eq!(after, twin);
    });
}

#[test]
fn rollback_keeps_text_typed_in_edit_mode() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let first = "bpy.ops.object.text_add({}); bpy.ops.object.mode_set({mode: 'EDIT'}); \
                     bpy.ops.font.text_insert({text: 'XYZ'});";
        let read = "const ob = C.active_object; const mode = ob.mode; \
                    bpy.ops.object.mode_set({mode: 'OBJECT'}); return {mode, body: ob.data.body};";
        let (twin, after) = twin_and_rollback(&mut s, first, read);
        assert_eq!(twin, json!({"mode": "EDIT", "body": "TextXYZ"}));
        assert_eq!(after, twin);
    });
}

/// Turning dyntopo on triangulates the sculpt BMesh; the mesh holds its quads until a flush.
#[test]
fn rollback_keeps_a_dyntopo_sculpt() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let first = "bpy.ops.mesh.primitive_cube_add({}); bpy.ops.object.mode_set({mode: 'SCULPT'}); \
                     bpy.ops.sculpt.dynamic_topology_toggle({});";
        let read = "const ob = C.active_object; const mode = ob.mode; \
                    const dyntopo = ob.use_dynamic_topology_sculpting; \
                    bpy.ops.object.mode_set({mode: 'OBJECT'}); \
                    return {mode, dyntopo, faces: Array.from(ob.data.polygons).map(p => Array.from(p.vertices))};";
        let (twin, after) = twin_and_rollback(&mut s, first, read);
        assert_eq!(twin["mode"], json!("SCULPT"));
        assert_eq!(twin["dyntopo"], json!(true));
        assert_eq!(twin["faces"].as_array().unwrap().len(), 12, "{twin}");
        assert_eq!(after, twin);
    });
}

#[test]
fn a_failed_atomic_run_undoes_its_bpy_app_writes() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        s.call("session.reset", json!({})).unwrap();
        s.run("bpy.app.debug_value = 3;");
        // A run that touches nothing else: no scene to roll back, the write is undone all the same.
        s.fail("bpy.app.debug_value = 7; throw Error('boom');", true);
        assert_eq!(s.run("return bpy.app.debug_value;"), json!(3));
        // With a scene change too, the first value the run saw comes back.
        s.fail(
            "bpy.app.debug_value = 5; C.scene.frame_current = 4; bpy.app.debug_value = 6; throw Error('boom');",
            true,
        );
        assert_eq!(s.run("return bpy.app.debug_value;"), json!(3));
        // atomic: false keeps what the run did.
        s.fail("bpy.app.debug_value = 9; throw Error('boom');", false);
        assert_eq!(s.run("return bpy.app.debug_value;"), json!(9));
        s.run("bpy.app.debug_value = 0;");
    });
}
