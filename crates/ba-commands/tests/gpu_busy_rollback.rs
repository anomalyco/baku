//! A render inside script.run waits for the GPU as long as it takes; only its caller giving up
//! (here the client disconnecting while it waits) ends the wait. The run then did not complete, so its edits are
//! rolled back like any failed run's, and a file it saved before the render is reported in
//! details.saved, still holding the run's state.
//!
//! No GPU: the session renders on the CPU with config.gpu_slots_for_cpu_renders, and the test
//! holds the only slot of its own prefix itself, so the render queues. Run with --test-threads=1.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::{NativeEngine, shared_engine};
use serde_json::json;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

#[test]
fn a_cancelled_gpu_wait_rolls_back_the_run_and_names_the_saved_file() {
    shared_engine(main_test);
}

fn main_test(eng: &mut NativeEngine) {
    let dir = std::env::temp_dir().join(format!("ba-gpu-busy-rollback-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    let prefix = dir.join("slot");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("teartest-gpu-busy-rollback");
    let mut cfg = BaConfig {
        gpu_slots: 1,
        gpu_slots_for_cpu_renders: true,
        gpu_slot_prefix: Some(prefix.clone()),
        gpu_min_free_mib: 0,
        ..BaConfig::default()
    };
    let mut call = |cmd: &str, params: serde_json::Value| {
        handlers.dispatch(cmd, &params, eng, &mut state, &mut cfg, &specs)
    };
    call("session.reset", json!({})).expect("reset");
    // Render admission validates the camera before queuing for a slot.
    call("script.run", json!({"code": "const cam = D.objects.new('Cam', D.cameras.new('Cam')); C.scene.collection.objects.link(cam); C.scene.camera = cam;"})).expect("camera");
    let held = ba_supervisor::gpu_slot::try_acquire(&prefix, 1)
        .expect("slot file")
        .expect("the test holds the only slot");

    let png = dir.join("frame.png");
    let saved = dir.join("round.blend");
    // Nothing ends the wait but the disconnect, made once the render waits in the slot queue (its
    // ticket is there): the run has saved by then, since its calls run in order.
    let gone = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&gone);
    let queue = ba_supervisor::gpu_slot::queue_dir(&prefix);
    let disconnect = std::thread::spawn(move || {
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
    let error = ba_commands::handlers::jobs::with_request_cancel(gone, || {
        call(
            "script.run",
            json!({"code": format!(
                "C.scene.collection.objects.link(D.objects.new('EditBeforeRender', null));\nawait ba.session.save({{path: {:?}}});\nawait ba.render.frame({{path: {:?}, engine: 'CYCLES'}});",
                saved.to_string_lossy(),
                png.to_string_lossy()
            )}),
        )
    })
    .expect_err("the render never got the GPU");
    let queued = disconnect.join().unwrap();
    assert!(queued, "the render never queued for the slot: {error:?}");
    assert_eq!(
        error.code,
        ba_protocol::ErrorCode::JobCancelled,
        "{error:?}"
    );
    let details = error.details.clone().expect("details");
    assert_eq!(details["rolled_back"], true, "{error:?}");
    assert_eq!(details["saved"], json!([saved]), "{error:?}");
    assert!(saved.is_file(), "{} was not written", saved.display());
    drop(held);

    let after = call(
        "script.run",
        json!({"code": "return D.objects.get('EditBeforeRender') === null;"}),
    )
    .expect("probe");
    assert_eq!(
        after["result"], true,
        "the edit before the render was rolled back: {after}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Whether a request waits in the slot queue `dir` (its ticket file is there).
fn ticket_in(dir: &Path) -> bool {
    std::fs::read_dir(dir).is_ok_and(|entries| {
        entries
            .flatten()
            .any(|entry| entry.file_name().to_string_lossy().ends_with(".ticket"))
    })
}
