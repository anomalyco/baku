//! A render inside script.run waits for the GPU as long as it takes; only its caller giving up
//! (here the client disconnecting) ends the wait. The run then did not complete, so its edits are
//! rolled back like any failed run's, and a file it saved before the render is reported in
//! details.saved, still holding the run's state.
//!
//! No GPU: the session renders on the CPU with config.gpu_slots_for_cpu_renders, and the test
//! holds the only slot of its own prefix itself, so the render queues. Run with --test-threads=1.
#![cfg(feature = "script")]

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::{BlenderEngine, shared_engine};
use serde_json::json;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

#[test]
fn a_cancelled_gpu_wait_rolls_back_the_run_and_names_the_saved_file() {
    shared_engine(false, main_test);
}

fn main_test(eng: &BlenderEngine) {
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
    let held = ba_supervisor::gpu_slot::try_acquire(&prefix, 1)
        .expect("slot file")
        .expect("the test holds the only slot");

    let png = dir.join("frame.png");
    let saved = dir.join("round.blend");
    // Nothing ends the wait but the disconnect.
    let gone = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&gone);
    let disconnect = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(1500));
        flag.store(true, Ordering::SeqCst);
    });
    let started = std::time::Instant::now();
    let error = ba_commands::handlers::gpu::with_request_cancel(gone, || {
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
    disconnect.join().unwrap();
    assert!(
        started.elapsed() >= Duration::from_millis(1400),
        "it waited until cancelled"
    );
    assert_eq!(
        error.code,
        ba_protocol::ErrorCode::JobCancelled,
        "{error:?}"
    );
    let details = error.details.clone().expect("details");
    assert_eq!(details["rolled_back"], true, "{error:?}");
    assert_eq!(details["saved"], json!([saved]), "{error:?}");
    drop(held);

    let after = call(
        "script.run",
        json!({"code": "return D.objects.get('EditBeforeRender') === null;", "full_result": true}),
    )
    .expect("probe");
    assert_eq!(
        after["result"], true,
        "the edit before the render was rolled back: {after}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
