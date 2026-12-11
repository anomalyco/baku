//! An EEVEE render cancelled mid-frame stops at its next sample: stock EEVEE's final-render loop
//! had no break check, so a cancelled frame rendered all its samples. GPU only.

use ba_supervisor::ba_protocol::BaConfig;
use ba_supervisor::{SessionClient, SessionManager};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::time::{Duration, Instant};

struct Tmp(PathBuf);

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Cleanup(SessionManager);

impl Drop for Cleanup {
    fn drop(&mut self) {
        for record in self.0.list_records() {
            let _ = self.0.stop(&record.session_id);
        }
    }
}

fn call(client: &SessionClient, cmd: &str, params: Value) -> Value {
    client
        .call(cmd, params.clone())
        .unwrap_or_else(|e| panic!("{cmd} {params}: {e}"))
}

#[test]
#[ignore = "needs the GPU"]
fn a_cancelled_eevee_render_stops_at_its_next_sample() {
    let root = std::path::Path::new("/tmp").join(format!("ba-eevee-cancel-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let tmp = Tmp(root);
    let config = tmp.0.join("config.json");
    std::fs::write(&config, json!({"gpu": true}).to_string()).unwrap();
    let base = BaConfig {
        cache_dir: Some(tmp.0.join("cache")),
        idle_shutdown_secs: 120,
        ..Default::default()
    };
    let mut manager = SessionManager::new(Some(tmp.0.join("rt")), base);
    manager.set_daemon_launcher(
        ba_supervisor::DaemonLauncher::new(env!("CARGO_BIN_EXE_ba-daemon"))
            .env("BLENDER_AGENT_CONFIG", config.as_os_str()),
    );
    manager.set_init_gpu(true);
    manager.set_boot_timeout(Duration::from_secs(120));
    let _cleanup = Cleanup(manager.clone());
    let a = manager
        .ensure_running("teartest-eevee-cancel")
        .expect("daemon");
    call(
        &a,
        "script.run",
        json!({"code": "const cam = D.cameras.new('c'); const ob = D.objects.new('c', cam);\n\
            C.scene.collection.objects.link(ob); C.scene.camera = ob;\n\
            ob.location = [0, -6, 1]; ob.rotation_euler = [1.4, 0, 0];\n\
            const s = C.scene; s.render.engine = 'BLENDER_EEVEE';\n\
            s.render.resolution_x = 1920; s.render.resolution_y = 1080; return true;"}),
    );
    let out = |name: &str| tmp.0.join(name).to_string_lossy().into_owned();
    let samples = |n: u32| {
        call(
            &a,
            "script.run",
            json!({"code": format!("C.scene.eevee.taa_render_samples = {n}; return true;")}),
        );
    };
    // One sample's time, measured in this run (shaders compiled by the first render).
    let render = |n: u32, name: &str| {
        samples(n);
        let started = Instant::now();
        call(&a, "render.frame", json!({"path": out(name)}));
        started.elapsed()
    };
    render(1, "warm.png");
    let one = render(1, "one.png");
    let many = render(1025, "many.png");
    let sample = many.saturating_sub(one) / 1024;

    samples(1_000_000);
    let job = call(
        &a,
        "render.frame",
        json!({"path": out("endless.png"), "background": true}),
    );
    let id = job["job_id"].as_str().unwrap().to_string();
    // Rendering: admitted (no GPU queue) and running for a few samples' time.
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        let view = call(&a, "job.status", json!({"job_id": id}));
        let queued = !call(&a, "session.ping", json!({}))["gpu_queue"].is_null();
        if view["state"] == "running" && view["stage"] == "running" && !queued {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the render never started: {view}"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    // Well into its samples: past the frame's setup.
    std::thread::sleep((sample * 1000).max(Duration::from_secs(3)));
    let cancelled = Instant::now();
    call(&a, "job.cancel", json!({"job_id": id}));
    let done = call(&a, "job.wait", json!({"job_id": id, "timeout_ms": 120_000}));
    let latency = cancelled.elapsed();
    eprintln!("EEVEE_CANCEL one sample {sample:?}, cancel latency {latency:?}");
    assert_eq!(done["state"], "cancelled", "{done}");
    assert!(
        !std::path::Path::new(&out("endless.png")).exists(),
        "a cancelled frame writes nothing"
    );
    // A few samples' time and the calls' own overhead, not the frame's million samples.
    assert!(
        latency <= sample * 10 + Duration::from_secs(1),
        "cancel latency {latency:?} against one sample {sample:?}"
    );
}
