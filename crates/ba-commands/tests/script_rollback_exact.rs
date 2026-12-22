//! A failed script.run is rolled back to exactly the scene the session had before it (objects,
//! camera, frame, file path) whether it threw, ran out of time or was cancelled in a GPU wait,
//! with renders on the way. When the run itself opened, reset or restored the file, or started
//! from an empty scene, the error says what the session holds after the rollback and what the
//! run had loaded.
//!
//! No GPU: renders run Cycles on the CPU; the cancelled run's render queues behind the only slot
//! of the test's own prefix, which the test holds.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::SpecRegistry;
use crate::support::{NativeEngine, shared_engine};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

struct Session<'a> {
    eng: &'a mut NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl<'a> Session<'a> {
    fn new(eng: &'a mut NativeEngine, name: &str, cfg: BaConfig) -> Self {
        let mut session = Self {
            eng,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new(name),
            cfg,
        };
        session.ok("session.reset", json!({}));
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

    fn fails(&mut self, code: &str, params: Value) -> CommandError {
        let mut params = params;
        params["code"] = json!(code);
        self.call("script.run", params).expect_err("the run fails")
    }

    /// Objects, camera, frame and file path of the live scene.
    fn scene(&mut self) -> Value {
        self.ok(
            "script.run",
            json!({"code": "return { objects: C.scene.objects.length, camera: C.scene.camera ? C.scene.camera.name : null, frame: C.scene.frame_current, filepath: D.filepath };"}),
        )["result"]
            .clone()
    }
}

/// A saved file of 40 objects and a camera that renders on the CPU in a moment.
fn many_objects_file(s: &mut Session<'_>, path: &Path) {
    s.ok(
        "script.run",
        json!({"code": "const me = D.meshes.new('m');\nme.from_pydata([[0,0,0],[1,0,0],[0,1,0]], [], [[0,1,2]]);\nfor (let i = 0; i < 40; i++) C.scene.collection.objects.link(D.objects.new('o' + i, me));\nconst cam = D.objects.new('Cam', D.cameras.new('Cam'));\ncam.location = [0, 0, 20];\nC.scene.collection.objects.link(cam);\nC.scene.camera = cam;\nC.scene.render.engine = 'CYCLES';\nC.scene.cycles.samples = 1;\nC.scene.render.resolution_x = 32;\nC.scene.render.resolution_y = 18;\nawait ba.session.save({path: params.path});", "params": {"path": path}}),
    );
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ba-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
}

/// Edits, then renders: what each failing run does before it fails.
fn edits_and_renders(png: &Path) -> String {
    format!(
        "C.scene.frame_current = 7;\nC.scene.collection.objects.link(D.objects.new('Added', null));\nD.objects.remove(D.objects.get('o0'));\nC.scene.camera = null;\nawait ba.render.frame({{path: {:?}, engine: 'CYCLES', camera: 'Cam'}});\n",
        png.to_string_lossy()
    )
}

#[test]
fn a_rolled_back_run_leaves_the_opened_file_exactly() {
    shared_engine(|eng| {
        let dir = temp_dir("rollback-exact");
        let prefix = dir.join("slot");
        let cfg = BaConfig {
            gpu_slots: 1,
            gpu_slots_for_cpu_renders: true,
            gpu_slot_prefix: Some(prefix.clone()),
            gpu_min_free_mib: 0,
            ..BaConfig::default()
        };
        let mut s = Session::new(eng, "teartest-rollback-exact", cfg);
        let blend = dir.join("many.blend");
        many_objects_file(&mut s, &blend);
        s.ok("session.open", json!({"path": blend}));
        let before = s.scene();
        assert_eq!(
            before,
            json!({"objects": 41, "camera": "Cam", "frame": 1, "filepath": blend})
        );
        let png = dir.join("frame.png");
        let work = edits_and_renders(&png);

        // A throw after the edits and a render.
        let error = s.fails(
            &format!("{work}throw new Error('after the render');"),
            json!({}),
        );
        assert_eq!(error.details.unwrap_or_default()["rolled_back"], true);
        assert!(png.is_file(), "the run rendered before it failed");
        assert_eq!(s.scene(), before, "after a throw");

        // Out of time after the edits and a render.
        let error = s.fails(
            &format!("{work}while (true) {{}}"),
            json!({"timeout_ms": 3000}),
        );
        assert_eq!(error.code, ErrorCode::Timeout, "{error:?}");
        assert_eq!(error.details.unwrap_or_default()["rolled_back"], true);
        assert_eq!(s.scene(), before, "after a timeout");

        // Cancelled while its second render waits for the GPU slot the test holds.
        let held = ba_supervisor::gpu_slot::try_acquire(&prefix, 1)
            .expect("slot file")
            .expect("the test holds the only slot");
        let gone = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&gone);
        let queue = ba_supervisor::gpu_slot::queue_dir(&prefix);
        let disconnect = std::thread::spawn(move || {
            // The disconnect comes once the render waits in the slot queue (its ticket is there).
            let deadline = Instant::now() + Duration::from_secs(120);
            let queued = loop {
                if ticket_in(&queue) {
                    break true;
                }
                if Instant::now() > deadline {
                    break false;
                }
                std::thread::sleep(Duration::from_millis(20));
            };
            flag.store(true, Ordering::SeqCst);
            queued
        });
        let error =
            ba_commands::handlers::jobs::with_request_cancel(gone, || s.fails(&work, json!({})));
        let queued = disconnect.join().unwrap();
        drop(held);
        assert!(queued, "the render never queued for the slot: {error:?}");
        assert_eq!(error.code, ErrorCode::JobCancelled, "{error:?}");
        assert_eq!(error.details.unwrap_or_default()["rolled_back"], true);
        assert_eq!(s.scene(), before, "after a cancel");
        let _ = std::fs::remove_dir_all(&dir);
    });
}

#[test]
fn a_rolled_back_run_that_loaded_its_scene_says_what_is_left() {
    shared_engine(|eng| {
        let dir = temp_dir("rollback-says");
        let mut s = Session::new(eng, "teartest-rollback-says", BaConfig::default());
        let blend = dir.join("many.blend");
        many_objects_file(&mut s, &blend);
        s.ok("session.reset", json!({}));
        s.ok(
            "script.run",
            json!({"code": "C.scene.collection.objects.link(D.objects.new('Pre', null));"}),
        );
        let before = s.scene();
        assert_eq!(
            before,
            json!({"objects": 1, "camera": null, "frame": 1, "filepath": ""})
        );
        let left = json!({"filepath": null, "objects": 1, "camera": null});
        let png = dir.join("frame.png");
        let opens = format!(
            "await ba.session.open({{path: params.blend}});\nawait ba.render.frame({{path: {:?}, engine: 'CYCLES'}});\n",
            png.to_string_lossy()
        );
        let params = json!({"params": {"blend": blend}});

        // The run opened the file, rendered it and threw: the session is back on its unsaved
        // scene, and the error says so and names the file the run had opened.
        let error = s.fails(&format!("{opens}throw new Error('x');"), params.clone());
        let details = error.details.clone().unwrap_or_default();
        assert_eq!(details["rolled_back"], true, "{error:?}");
        assert_eq!(details["scene"], left, "{error:?}");
        assert_eq!(
            details["undone"],
            json!({"command": "session.open", "path": blend}),
            "{error:?}"
        );
        assert_eq!(s.scene(), before);

        // The same when it ran out of time.
        let mut timed = params.clone();
        timed["timeout_ms"] = json!(3000);
        let error = s.fails(&format!("{opens}while (true) {{}}"), timed);
        assert_eq!(error.code, ErrorCode::Timeout, "{error:?}");
        let details = error.details.clone().unwrap_or_default();
        assert_eq!(details["scene"], left, "{error:?}");
        assert_eq!(details["undone"]["command"], "session.open", "{error:?}");
        assert_eq!(s.scene(), before);

        // A run that reset the file names that.
        let error = s.fails(
            "await ba.session.reset({});\nthrow new Error('x');",
            json!({}),
        );
        let details = error.details.clone().unwrap_or_default();
        assert_eq!(details["scene"], left, "{error:?}");
        assert_eq!(
            details["undone"],
            json!({"command": "session.reset"}),
            "{error:?}"
        );

        // A run that built its scene from an empty one leaves the empty scene, and says so.
        s.ok("session.reset", json!({}));
        let error = s.fails(
            "const cam = D.objects.new('Cam', D.cameras.new('Cam'));\nC.scene.collection.objects.link(cam);\nC.scene.camera = cam;\nthrow new Error('x');",
            json!({}),
        );
        let details = error.details.clone().unwrap_or_default();
        assert_eq!(
            details["scene"],
            json!({"filepath": null, "objects": 0, "camera": null}),
            "{error:?}"
        );
        assert_eq!(details["undone"], Value::Null, "{error:?}");

        // A run that only edited a scene with objects in it adds nothing: the rollback is the
        // scene the caller already had.
        s.ok("session.open", json!({"path": blend}));
        let error = s.fails(
            "C.scene.frame_current = 5;\nthrow new Error('x');",
            json!({}),
        );
        let details = error.details.clone().unwrap_or_default();
        assert_eq!(details["rolled_back"], true, "{error:?}");
        assert_eq!(details["scene"], Value::Null, "{error:?}");
        let _ = std::fs::remove_dir_all(&dir);
    });
}

/// Whether a request waits in the slot queue `dir` (its ticket file is there).
fn ticket_in(dir: &Path) -> bool {
    std::fs::read_dir(dir).is_ok_and(|entries| {
        entries
            .flatten()
            .any(|entry| entry.file_name().to_string_lossy().ends_with(".ticket"))
    })
}
