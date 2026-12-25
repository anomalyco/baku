//! Exercise the camv2 failure with two real renderers and no spare permit.
mod common;
use ba_protocol::BaConfig;
use ba_supervisor::{DaemonLauncher, SessionClient, SessionManager, gpu_slot};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    sync::Barrier,
    time::Duration,
};

const SLOTS: usize = 2;
const AUTHORS: usize = 10;
const FRAMES: i32 = 120;
const IDLE_SECS: u64 = 3600;
struct Cleanup(SessionManager, PathBuf);
impl Drop for Cleanup {
    fn drop(&mut self) {
        for record in self.0.list_records() {
            let _ = self.0.stop(&record.session_id);
        }
        let _ = std::fs::remove_dir_all(&self.1);
    }
}

fn manager(root: &Path, prefix: &Path) -> SessionManager {
    let config = root.join("config.json");
    std::fs::write(
        &config,
        json!({
            "gpu": true,
            "gpu_slots": SLOTS,
            "gpu_min_free_mib": 0,
            "gpu_slot_prefix": prefix.display().to_string(),
            "max_gpu_sessions": SLOTS,
            "idle_shutdown_secs": IDLE_SECS,
        })
        .to_string(),
    )
    .unwrap();
    let base = BaConfig {
        cache_dir: Some(root.join("cache")),
        idle_shutdown_secs: IDLE_SECS,
        gpu_slots: SLOTS,
        gpu_slot_prefix: Some(prefix.to_path_buf()),
        max_gpu_sessions: SLOTS,
        ..Default::default()
    };
    let mut manager = SessionManager::new(Some(root.join("rt")), base);
    manager.set_daemon_launcher(
        DaemonLauncher::new(daemon_bin())
            .env("BAKU_CONFIG", config.as_os_str())
            .env("BAKU_GPU_SLOTS", SLOTS.to_string())
            .env("BAKU_GPU_MIN_FREE_MIB", "0")
            .env("BAKU_GPU_SLOT_PREFIX", prefix.as_os_str())
            .env("HOME", root.join("home").as_os_str())
            .env("XDG_CACHE_HOME", root.join("cache").as_os_str()),
    );
    manager.set_init_gpu(true);
    manager
}

fn slot_prefix(root: &Path) -> PathBuf {
    root.join("slots").join("gpu-slot")
}

fn call(client: &SessionClient, cmd: &str, params: Value) -> Value {
    client
        .call(cmd, params.clone())
        .unwrap_or_else(|e| panic!("{cmd} {params}: {e}"))
}

const SCENE: &str = r#"
bpy.ops.mesh.primitive_cube_add();
C.active_object.name='Prop';
const cam=D.objects.new('Cam',D.cameras.new('Cam'));
const s=C.scene;
s.collection.objects.link(cam);s.camera=cam;cam.location=[0,0,7];
s.render.engine='BLENDER_EEVEE';s.frame_end=120;
s.eevee.taa_render_samples=96;
return cam.name;
"#;

fn author(manager: &SessionManager, root: &Path, i: usize) -> u32 {
    let name = format!("producer-{i}");
    let client = manager.ensure_running(&name).unwrap();
    let info = client.ping().unwrap();
    assert_eq!(info["gpu"]["enabled"], true);
    let pid = info["pid"].as_u64().unwrap() as u32;
    let run = |cmd, p| {
        let result = call(&client, cmd, p);
        common::assert_gpu_free(pid);
        result
    };
    let path = |ext: &str| root.join(format!("{name}.{ext}"));
    run("session.open", json!({"path":root.join("shot.blend")}));
    let edit = run(
        "script.run",
        json!({"code":"D.objects.get('Prop').location.x=params.x;C.scene.render.engine='CYCLES';C.scene.cycles.device='CPU';return C.scene.cycles.device;", "params":{"x":i as f64*0.05}}),
    );
    assert_eq!(edit["result"], "CPU");
    let fit = run(
        "camera.fit",
        json!({"objects":["Prop"],"fill":0.65,"apply":true}),
    );
    assert_eq!(fit["applied"], true, "{fit}");
    run("snapshot.save", json!({"name":"shot"}));
    run("snapshot.restore", json!({"name":"shot"}));
    run("session.save", json!({"path":path("blend")}));
    run(
        "asset.export",
        json!({"format":"GLTF","objects":["Prop"],"path":path("gltf"),"export_animations":false}),
    );
    let frame = run(
        "render.frame",
        json!({"path":path("png"),"samples":2,"width":160,"height":90,"engine":"CYCLES","device":"CPU"}),
    );
    assert_eq!(frame["device"], "CPU");
    assert!(frame["gpu_slot"].is_null());
    for ext in ["png", "blend", "gltf"] {
        assert!(path(ext).metadata().unwrap().len() > 0)
    }
    let after = client.ping().unwrap();
    assert_eq!(after["pid"], pid);
    assert!(after["gpu"]["worker_pid"].is_null());
    pid
}

#[test]
#[ignore = "needs GPU: both render slots occupied by EEVEE sequences"]
fn ten_authors_finish_inside_two_gpu_sequences() {
    let root = common::root("sat");
    std::fs::create_dir_all(root.join("home")).unwrap();
    let prefix = slot_prefix(&root);
    let m = manager(&root, &prefix);
    let cleanup = Cleanup(m.clone(), root.clone());
    let mut pids = vec![];
    let clients = ["slot-a", "slot-b"].map(|name| {
        let c = m.ensure_running(name).unwrap();
        call(&c, "session.reset", json!({}));
        call(&c, "script.run", json!({"code":SCENE}));
        if name == "slot-a" {
            call(&c, "session.save", json!({"path":root.join("shot.blend")}));
        }
        call(
            &c,
            "render.frame",
            json!({"path":root.join(format!("{name}.png")),"width":160,"height":90,"samples":1}),
        );
        let status = c.ping().unwrap();
        pids.push(status["pid"].as_u64().unwrap() as u32);
        pids.push(status["gpu"]["worker_pid"].as_u64().unwrap() as u32);
        c
    });
    let jobs=clients.each_ref().map(|c|{
        let dir=root.join(c.ping().unwrap()["session_id"].as_str().unwrap());
        call(c,"render.sequence",json!({"out_dir":dir,"frame_start":1,"frame_end":FRAMES,"width":480,"height":270,"samples":96,"background":true}))["job_id"].clone()
    });
    let progress = || {
        std::array::from_fn::<_, SLOTS, _>(|i| {
            let job = call(&clients[i], "job.status", json!({"job_id":jobs[i]}));
            assert!(
                matches!(job["state"].as_str(), Some("queued" | "running")),
                "{job}"
            );
            job["frames_done"].as_u64().unwrap_or_default()
        })
    };
    assert!(common::wait_for(Duration::from_secs(120), || progress()
        .iter()
        .all(|&n| n > 0)));
    let taken = || {
        gpu_slot::slot_states(&prefix, SLOTS)
            .into_iter()
            .filter(|s| s.taken)
            .count()
    };
    assert_eq!(taken(), SLOTS);
    let before = progress();
    let start = Barrier::new(AUTHORS);
    let participants = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..AUTHORS)
            .map(|i| {
                let (start, m, root) = (&start, &m, &root);
                scope.spawn(move || {
                    start.wait();
                    author(m, root, i)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });
    let after = progress();
    assert_eq!(taken(), SLOTS);
    assert!(
        (0..SLOTS).all(|i| after[i] > before[i]),
        "{before:?} -> {after:?}"
    );
    eprintln!("10 CPU editors completed 80 operations, GPU frames {before:?} -> {after:?}");
    pids.extend(participants);
    let slots = jobs
        .iter()
        .enumerate()
        .map(|(i, id)| {
            let done = call(
                &clients[i],
                "job.wait",
                json!({"job_id":id,"timeout_ms":120000}),
            );
            assert_eq!(done["state"], "succeeded", "{done}");
            let r = &done["result"];
            assert_eq!(r["frames_rendered"], FRAMES);
            assert_eq!(r["device"], "GPU");
            r["gpu_slot"]["slot"].as_u64().unwrap()
        })
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(slots.len(), SLOTS);
    drop(clients);
    drop(cleanup);
    assert!(common::wait_for(Duration::from_secs(30), || pids
        .iter()
        .copied()
        .all(common::process_gone)));
}

#[allow(dead_code)]
fn daemon_bin() -> std::path::PathBuf {
    std::env::var_os("BAKU_TEST_DAEMON_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_DAEMON_BIN").filter(|v| !v.is_empty()))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_BIN_EXE_ba-daemon")))
}
