//! render.frame's per-call `device` in a GPU session: CPU renders on the CPU without taking a
//! GPU slot or waiting for admission, and the session's and the scene's own Cycles device are
//! restored afterwards. Its own slot prefix, so it never takes the machine's slots.
//!
//! GPU-backed, so #[ignore]d like the RS-11 suite. Run with:
//!
//! cargo test -p ba-commands --test render_device_gpu -- --ignored --test-threads=1

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::json;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// One emissive plane in front of a camera, black world: any render of it is bright.
const SCENE: &str = r#"
const sc = C.scene;
for (const o of [...D.objects]) D.objects.remove(o, {do_unlink: true});
sc.world = sc.world || D.worlds.new("World");
sc.world.use_nodes = true;
sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0;
const me = D.meshes.new("Plane");
me.from_pydata([[-6, -6, 0], [6, -6, 0], [6, 6, 0], [-6, 6, 0]], [], [[0, 1, 2, 3]]);
const ob = D.objects.new("Plane", me);
sc.collection.objects.link(ob);
const mat = D.materials.new("Emit");
const nt = mat.node_tree;
nt.nodes.clear();
const em = nt.nodes.new("ShaderNodeEmission");
em.inputs["Strength"].default_value = 5;
const out = nt.nodes.new("ShaderNodeOutputMaterial");
nt.links.new(em.outputs[0], out.inputs[0]);
me.materials.append(mat);
const cam = D.objects.new("Cam", D.cameras.new("Cam"));
sc.collection.objects.link(cam);
cam.location = [0, 0, 10];
sc.camera = cam;
"#;

/// Every file in the slot queue of `prefix` with its contents. Each request that queues for
/// admission bumps the queue's `seq` counter (its ticket is removed once admitted or gone), so an
/// unchanged snapshot means no request queued in between.
fn queue_files(prefix: &Path) -> Vec<(String, Vec<u8>)> {
    let Ok(entries) = std::fs::read_dir(ba_supervisor::gpu_slot::queue_dir(prefix)) else {
        return Vec::new();
    };
    let mut files: Vec<_> = entries
        .flatten()
        .map(|entry| {
            let contents = std::fs::read(entry.path()).unwrap_or_default();
            (entry.file_name().to_string_lossy().into_owned(), contents)
        })
        .collect();
    files.sort();
    files
}

/// With every GPU slot held, device CPU renders without admission (no slot, no ticket in the
/// queue, done while both slots stay held) where the same call without it queues for them (until
/// its caller gives up), and both devices are restored afterwards.
#[test]
#[ignore = "needs GPU"]
fn a_cpu_render_in_a_gpu_session_needs_no_admission() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut eng = NativeEngine::init_default(true).expect("ba_init failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("teartest-r2-device-cpu");
    let dir = std::env::temp_dir().join(format!("ba_r2_device_cpu_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::On,
        gpu_slots: 2,
        gpu_min_free_mib: 0,
        gpu_slot_prefix: Some(dir.join("gpu-slot")),
        ..BaConfig::default()
    };
    // Resolve the compute device type like a daemon at session start (standing ruling / Bug #3).
    ba_commands::handlers::render::init_cycles_device(&mut eng, &cfg);
    let out = dir.join("frame.png").to_string_lossy().into_owned();
    let mut call = |cmd: &str, params: serde_json::Value| {
        handlers.dispatch(cmd, &params, &mut eng, &mut state, &mut cfg, &specs)
    };
    macro_rules! ok {
        ($cmd:expr, $params:expr) => {
            call($cmd, $params).unwrap_or_else(|e| panic!("{} failed: {e:?}", $cmd))
        };
    }

    ok!("session.reset", json!({"width": 64, "height": 36}));
    ok!("script.run", json!({"code": SCENE}));
    ok!(
        "script.run",
        json!({"code": "const r = C.scene.render;\nr.engine = 'CYCLES';\nC.scene.cycles.samples = 1;\nr.resolution_x = 64;\nr.resolution_y = 36;\nC.scene.cycles.device = 'GPU'"})
    );
    let before = ok!("session.info", json!({}))["gpu"]["cycles_device"].clone();
    let scene_device = ok!(
        "script.run",
        json!({"code": "return C.scene.cycles.device"})
    )["result"]
        .clone();

    let prefix = dir.join("gpu-slot");
    let _one = ba_supervisor::gpu_slot::try_acquire(&prefix, 2)
        .unwrap()
        .expect("slot 1");
    let _two = ba_supervisor::gpu_slot::try_acquire(&prefix, 2)
        .unwrap()
        .expect("slot 2");

    let queue = queue_files(&prefix);
    let cpu = ok!("render.frame", json!({"path": out, "device": "CPU"}));
    assert_eq!(cpu["device"], "CPU", "{cpu}");
    assert!(cpu.get("gpu_slot").is_none(), "no slot taken: {cpu}");
    assert_eq!(
        queue_files(&prefix),
        queue,
        "a CPU render files no admission ticket"
    );
    // It finished while both slots were still ours, so it waited for neither.
    assert!(
        ba_supervisor::gpu_slot::try_acquire(&prefix, 2)
            .unwrap()
            .is_none(),
        "both slots stayed held"
    );
    assert_eq!(cpu["stats"]["is_blank"], false, "{cpu}");

    // Without the override the same render queues for the held slots until its client goes.
    let gone = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&gone);
    let queue_dir = ba_supervisor::gpu_slot::queue_dir(&prefix);
    let disconnect = std::thread::spawn(move || {
        // The client goes once the render waits in the slot queue (its ticket is there).
        let deadline = Instant::now() + Duration::from_secs(120);
        let queued = loop {
            if ticket_in(&queue_dir) {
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
    let busy = ba_commands::handlers::jobs::with_request_cancel(gone, || {
        call("render.frame", json!({"path": out}))
    })
    .unwrap_err();
    assert!(
        disconnect.join().unwrap(),
        "the render never queued: {busy:?}"
    );
    assert_eq!(busy.code, ba_protocol::ErrorCode::JobCancelled, "{busy:?}");
    assert!(
        busy.details.unwrap()["gpu_wait_ms"].is_number(),
        "the wait is reported"
    );
    // The snapshot sees a request that queued.
    assert_ne!(queue_files(&prefix), queue, "the GPU render queued");

    // The override is per call: the session's device and the scene's own are back.
    assert_eq!(
        ok!("session.info", json!({}))["gpu"]["cycles_device"],
        before,
        "the session's Cycles device is restored"
    );
    assert_eq!(
        ok!(
            "script.run",
            json!({"code": "return C.scene.cycles.device"})
        )["result"],
        scene_device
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
