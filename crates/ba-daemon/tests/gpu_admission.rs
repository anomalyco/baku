//! GPU admission end to end, GPU-free: two real daemons share one machine-wide GPU slot
//! (config gpu_slots = 1, gpu_slots_for_cpu_renders so their Cycles CPU renders take slots like
//! GPU renders do). A render queues while another process holds the slot, reports gpu_wait_ms,
//! a queued background render is cancellable with job.cancel and gives up at
//! config.gpu_wait_timeout_ms (leaving its daemon idle, not pinned), a synchronous one at that
//! timeout or a shorter default_timeout_ms, with GPU_BUSY details while session.ping still
//! answers, and the slot is free again as soon as a render returns.

use ba_spec::SpecRegistry;
use ba_supervisor::gpu_slot;
use ba_supervisor::{SessionClient, SessionManager, SupervisorError};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const PREFIX: &str = "teartest-gpu-admission";

struct Tmp(PathBuf);

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The pid holding the session's life lock: its running daemon.
fn daemon_pid(manager: &SessionManager, session: &str) -> u32 {
    manager
        .liveness(session)
        .unwrap()
        .pid()
        .expect("a running daemon")
}

/// True while `pid` holds the session's life lock.
#[allow(dead_code)]
fn runs(manager: &SessionManager, session: &str, pid: u32) -> bool {
    manager.liveness(session).unwrap().pid() == Some(pid)
}

/// Waits up to `timeout` until `pid` no longer holds the session's life lock.
#[allow(dead_code)]
fn wait_exit(manager: &SessionManager, session: &str, pid: u32, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    while runs(manager, session, pid) {
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    true
}

struct Cleanup(SessionManager);

impl Drop for Cleanup {
    fn drop(&mut self) {
        for record in self.0.list_records() {
            let _ = self.0.stop(&record.session_id);
        }
    }
}

fn manager(root: &Path, config: Value) -> SessionManager {
    manager_with(root, config, false)
}

fn manager_with(root: &Path, config: Value, gpu: bool) -> SessionManager {
    manager_full(root, config, gpu, 120)
}

fn manager_full(root: &Path, config: Value, gpu: bool, idle_shutdown_secs: u64) -> SessionManager {
    let config_file = root.join("config.json");
    std::fs::write(&config_file, config.to_string()).unwrap();
    let base = ba_supervisor::ba_protocol::BaConfig {
        cache_dir: Some(root.join("cache")),
        idle_shutdown_secs,
        ..Default::default()
    };
    let mut manager = SessionManager::new(Some(root.join("rt")), base);
    // The test's own slots: environment overrides (such as a machine-wide GPU test budget)
    // would win over the config file.
    let launcher = ba_supervisor::DaemonLauncher::new(env!("CARGO_BIN_EXE_ba-daemon"))
        .env("BLENDER_AGENT_CONFIG", config_file.as_os_str())
        .env(
            "BLENDER_AGENT_GPU_SLOTS",
            config["gpu_slots"].as_u64().unwrap_or(2).to_string(),
        )
        .env(
            "BLENDER_AGENT_GPU_MIN_FREE_MIB",
            config["gpu_min_free_mib"].as_u64().unwrap_or(0).to_string(),
        )
        .env(
            "BLENDER_AGENT_GPU_SLOT_PREFIX",
            config["gpu_slot_prefix"].as_str().unwrap_or_default(),
        );
    manager.set_daemon_launcher(if gpu {
        launcher
    } else {
        // Exercise the unknown-probe path on every machine.
        launcher.env("BLENDER_AGENT_GPU_MEMORY_PROBE", "none")
    });
    manager.set_init_gpu(gpu);
    manager.set_boot_timeout(Duration::from_secs(60));
    manager.set_call_timeout(Duration::from_secs(300));
    manager
}

fn call(client: &SessionClient, cmd: &str, params: Value) -> Value {
    let result = client
        .call(cmd, params.clone())
        .unwrap_or_else(|e| panic!("{cmd} {params}: {e}"));
    if let Some(spec) = SpecRegistry::load_all().get(cmd)
        && cmd.starts_with("render.")
        && params.get("background").is_none()
    {
        let errors = ba_spec::validate_params(&result, &spec.result_schema);
        assert!(
            errors.is_empty(),
            "{cmd} result does not match its schema: {errors:?}\n{result}"
        );
    }
    result
}

fn remote_error(result: Result<Value, SupervisorError>) -> ba_supervisor::ba_protocol::ErrorBody {
    match result {
        Err(SupervisorError::Remote(body)) => body,
        other => panic!("expected a daemon error, got {other:?}"),
    }
}

fn job_state(client: &SessionClient, id: &str) -> Value {
    call(client, "job.status", json!({"job_id": id}))
}

/// Cycles' adaptive sampling off, so a frame really renders its samples.
fn no_adaptive() -> String {
    "C.scene.cycles.use_adaptive_sampling = false;\n".to_string()
}

/// Cycles on the CPU at a tiny size; samples set how long one frame takes.
fn scene(samples: u32) -> String {
    format!(
        "const sc = C.scene;\n\
         sc.render.engine = 'CYCLES';\n\
         sc.cycles.samples = {samples};\n\
         sc.cycles.device = 'CPU';\n\
         sc.cycles.use_denoising = false;\n\
         sc.render.resolution_x = 64;\n\
         sc.render.resolution_y = 36;\n\
         sc.render.resolution_percentage = 100;\n\
         sc.frame_start = 1;\n\
         sc.frame_end = 8;\n\
         return true;"
    )
}

#[test]
fn two_daemons_share_one_gpu_slot() {
    // /tmp: socket paths must fit in 100 bytes (macOS's $TMPDIR alone is 53).
    let root =
        std::path::Path::new("/tmp").join(format!("ba-gpu-admission-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let tmp = Tmp(root);
    let prefix = tmp.0.join("slots").join("gpu-slot");
    let manager = manager(
        &tmp.0,
        json!({
            "gpu_slots": 1,
            "gpu_slots_for_cpu_renders": true,
            "gpu_slot_prefix": prefix,
            "gpu_min_free_mib": 1000,
        }),
    );
    let _cleanup = Cleanup(manager.clone());
    let a = manager
        .ensure_running(&format!("{PREFIX}-a"))
        .expect("daemon a");
    let b = manager
        .ensure_running(&format!("{PREFIX}-b"))
        .expect("daemon b");
    call(
        &a,
        "script.run",
        json!({"code": scene(512), "timeout_ms": 120_000}),
    );
    call(
        &b,
        "script.run",
        json!({"code": scene(1), "timeout_ms": 120_000}),
    );
    let out = |name: &str| tmp.0.join(name).to_string_lossy().into_owned();

    // Uncontended: the render takes slot 1 at once and reports it; the probe is unknown, so the
    // VRAM check is skipped with one VRAM_UNKNOWN warning per daemon.
    let first = call(&b, "render.frame", json!({"path": out("b0.png")}));
    assert_eq!(first["gpu_slot"]["slot"], 1, "{first}");
    assert_eq!(first["gpu_slot"]["slots"], 1);
    assert_eq!(first["gpu_slot"]["waited_for"], Value::Null);
    assert_eq!(first["gpu_slot"]["vram_check"], "unknown");
    assert_eq!(
        first["gpu_slot"]["warnings"][0]["code"], "VRAM_UNKNOWN",
        "{first}"
    );
    assert!(first["gpu_wait_ms"].is_number(), "{first}");
    let second = call(&b, "render.frame", json!({"path": out("b1.png")}));
    assert_eq!(
        second["gpu_slot"]["warnings"],
        json!([]),
        "warned once: {second}"
    );
    // Released as soon as the render returned.
    assert!(gpu_slot::try_acquire(&prefix, 1).unwrap().is_some());
    // Commands that do not render take no slot and get no GPU fields.
    let inspect = call(&b, "scene.inspect", json!({}));
    assert!(inspect.get("gpu_wait_ms").is_none());

    // Another process (here the test, like a flock wrapper) holds the slot: a background render
    // queues, and job.cancel stops it before it ever renders.
    let held = gpu_slot::try_acquire(&prefix, 1)
        .unwrap()
        .expect("slot free");
    let job = call(
        &b,
        "render.frame",
        json!({"path": out("queued.png"), "background": true}),
    );
    let id = job["job_id"].as_str().unwrap().to_string();
    std::thread::sleep(Duration::from_millis(600));
    let view = job_state(&b, &id);
    assert_eq!(view["state"], "running", "{view}");
    assert_eq!(view["stage"], "gpu_wait", "{view}");
    assert!(!Path::new(&out("queued.png")).exists());
    call(&b, "job.cancel", json!({"job_id": id}));
    let done = call(&b, "job.wait", json!({"job_id": id, "timeout_ms": 20000}));
    assert_eq!(done["state"], "cancelled", "{done}");
    assert!(!Path::new(&out("queued.png")).exists());

    // A synchronous render gives up at config.default_timeout_ms with TIMEOUT.
    call(
        &b,
        "config.set",
        json!({"default_timeout_ms": 400, "persist": false}),
    );
    let started = Instant::now();
    let error = remote_error(b.call("render.frame", json!({"path": out("timeout.png")})));
    assert_eq!(
        error.code,
        ba_supervisor::ba_protocol::ErrorCode::Timeout,
        "{error:?}"
    );
    assert!(error.message.contains("GPU slot"), "{}", error.message);
    assert!(started.elapsed() >= Duration::from_millis(390));
    call(
        &b,
        "config.set",
        json!({"default_timeout_ms": 600000, "persist": false}),
    );

    // config.gpu_wait_timeout_ms bounds the wait well below default_timeout_ms; the session
    // still answers session.ping on the control plane meanwhile.
    call(
        &b,
        "config.set",
        json!({"gpu_wait_timeout_ms": 1500, "persist": false}),
    );
    let pinger = {
        let b = b.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(500));
            b.call("session.ping", json!({}))
                .expect("ping during the wait");
            Instant::now()
        })
    };
    let started = Instant::now();
    let error = remote_error(b.call("render.frame", json!({"path": out("busy.png")})));
    let render_returned = Instant::now();
    let waited = started.elapsed();
    assert_eq!(
        error.code,
        ba_supervisor::ba_protocol::ErrorCode::Timeout,
        "{error:?}"
    );
    assert!(error.message.starts_with("GPU busy"), "{}", error.message);
    assert!(
        error.message.contains("gpu_wait_timeout_ms"),
        "{}",
        error.message
    );
    let details = error.details.clone().expect("details");
    assert_eq!(details["reason"], "GPU_BUSY", "{details}");
    assert_eq!(details["slots_taken"], 1, "{details}");
    assert!(
        error
            .fix_hint
            .as_deref()
            .unwrap_or("")
            .contains("background: true"),
        "{error:?}"
    );
    assert!(
        waited >= Duration::from_millis(1490) && waited < Duration::from_secs(30),
        "{waited:?}"
    );
    let pinged = pinger.join().unwrap();
    assert!(
        pinged < render_returned,
        "session.ping must be answered while the render waits for the GPU"
    );
    drop(held);

    // Two daemons: a's slow sequence holds the slot; b's render queues until a's is done.
    let job = call(
        &a,
        "render.sequence",
        json!({"out_dir": out("seq-a"), "frame_start": 1, "frame_end": 4, "background": true}),
    );
    let a_id = job["job_id"].as_str().unwrap().to_string();
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let view = job_state(&a, &a_id);
        if view["state"] == "running" && gpu_slot::try_acquire(&prefix, 1).unwrap().is_none() {
            break;
        }
        assert!(Instant::now() < deadline, "a never took the slot: {view}");
        std::thread::sleep(Duration::from_millis(20));
    }
    let queued = call(&b, "render.frame", json!({"path": out("b2.png")}));
    // b could not render until a's frames were done. It may get in while a writes its result:
    // the slot comes back when a's last frame is rendered, not when its command returns.
    assert_eq!(queued["gpu_slot"]["waited_for"], "slot", "{queued}");
    assert!(queued["gpu_wait_ms"].as_f64().unwrap() > 0.0, "{queued}");
    let a_result = call(&a, "job.wait", json!({"job_id": a_id, "timeout_ms": 30000}));
    assert_eq!(a_result["state"], "succeeded", "{a_result}");
    assert_eq!(a_result["result"]["gpu_slot"]["slot"], 1, "{a_result}");
    assert!(gpu_slot::try_acquire(&prefix, 1).unwrap().is_some());
}

/// Two GPU daemons, one slot, the machine's real VRAM probe: a GPU render queues behind the
/// other daemon's, and the uncontended acquire cost (with and without the VRAM check) is printed.
#[test]
#[ignore = "needs the GPU"]
fn gpu_daemons_queue_for_one_slot() {
    // /tmp: socket paths must fit in 100 bytes (macOS's $TMPDIR alone is 53).
    let root =
        std::path::Path::new("/tmp").join(format!("ba-gpu-admission-gpu-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let tmp = Tmp(root);
    let prefix = tmp.0.join("slots").join("gpu-slot");
    let manager = manager_with(
        &tmp.0,
        json!({"gpu_slots": 1, "gpu_slot_prefix": prefix, "gpu_min_free_mib": 1}),
        true,
    );
    let _cleanup = Cleanup(manager.clone());
    let a = manager
        .ensure_running(&format!("{PREFIX}-gpu-a"))
        .expect("daemon a");
    let b = manager
        .ensure_running(&format!("{PREFIX}-gpu-b"))
        .expect("daemon b");
    let out = |name: &str| tmp.0.join(name).to_string_lossy().into_owned();
    let preview = |name: &str| {
        call(
            &b,
            "render.frame",
            json!({"preset": "workbench", "width": 320, "height": 180, "path": out(name)}),
        )
    };

    preview("warm.png");
    let checked = preview("checked.png");
    let probe = ba_supervisor::vram::backend();
    let expected = if probe == ba_supervisor::GpuMemoryBackend::None {
        "unknown"
    } else {
        "ok"
    };
    assert_eq!(checked["gpu_slot"]["vram_check"], expected, "{checked}");
    if expected == "ok" {
        assert!(checked["gpu_slot"]["free_vram_mib"].as_u64().unwrap() > 0);
    }
    call(
        &b,
        "config.set",
        json!({"gpu_min_free_mib": 0, "persist": false}),
    );
    let unchecked = preview("unchecked.png");
    assert_eq!(unchecked["gpu_slot"]["vram_check"], "off", "{unchecked}");
    eprintln!(
        "GPU_ADMISSION_BENCH uncontended gpu_wait_ms: with VRAM check ({}) {} ms, without {} ms; render_ms {}",
        probe.name(),
        checked["gpu_wait_ms"],
        unchecked["gpu_wait_ms"],
        unchecked["render_ms"]
    );

    // a's Cycles GPU sequence holds the slot; b's preview queues until it is done.
    call(
        &a,
        "script.run",
        json!({"code": "const sc = C.scene;
sc.render.engine = 'CYCLES';
sc.cycles.samples = 2048;
sc.cycles.use_denoising = false;
sc.render.resolution_x = 320;
sc.render.resolution_y = 180;
return true;", "timeout_ms": 120_000}),
    );
    let job = call(
        &a,
        "render.sequence",
        json!({"out_dir": out("seq-a"), "frame_start": 1, "frame_end": 6, "background": true}),
    );
    let a_id = job["job_id"].as_str().unwrap().to_string();
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        let view = job_state(&a, &a_id);
        if view["state"] == "running" && gpu_slot::try_acquire(&prefix, 1).unwrap().is_none() {
            break;
        }
        assert!(
            !ba_commands_terminal(&view),
            "a finished before b could queue: {view}"
        );
        assert!(Instant::now() < deadline, "a never took the slot: {view}");
        std::thread::sleep(Duration::from_millis(10));
    }
    let queued = preview("queued.png");
    // As above: b waited for a's frames, and may have got in while a wrote its result.
    assert_eq!(queued["gpu_slot"]["waited_for"], "slot", "{queued}");
    let a_result = call(&a, "job.wait", json!({"job_id": a_id}));
    assert_eq!(a_result["state"], "succeeded", "{a_result}");
    eprintln!(
        "GPU_ADMISSION_BENCH queued preview gpu_wait_ms {} behind a {} ms sequence",
        queued["gpu_wait_ms"], a_result["result"]["elapsed_ms"]
    );
}

/// One request with `gpu_admitted` set, over the raw protocol.
fn call_admitted(client: &SessionClient, cmd: &str, params: Value) -> Value {
    let mut stream = client.open_stream().expect("connect");
    let request = ba_supervisor::ba_protocol::Request::new(cmd, params)
        .with_token(client.token())
        .with_gpu_admitted(true);
    ba_supervisor::ba_protocol::write_frame(&mut stream, &request).unwrap();
    let response: ba_supervisor::ba_protocol::Response =
        ba_supervisor::ba_protocol::read_frame(&mut stream)
            .unwrap()
            .expect("response");
    assert!(response.ok, "{cmd}: {:?}", response.error);
    response.result.unwrap()
}

/// External schedulers: a call that says it is already admitted (Request::gpu_admitted, or
/// BLENDER_AGENT_GPU_ADMITTED in the daemon's own environment) renders while another process
/// holds the only slot and reports mode "external"; the same daemon's unflagged calls still
/// queue. A daemon the CLI auto-starts with the variable set does not inherit it.
#[test]
fn external_admission_is_per_call() {
    // /tmp: socket paths must fit in 100 bytes (macOS's $TMPDIR alone is 53).
    let root =
        std::path::Path::new("/tmp").join(format!("ba-gpu-admission-ext-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let tmp = Tmp(root);
    let prefix = tmp.0.join("slots").join("gpu-slot");
    let config = json!({
        "gpu_slots": 1,
        "gpu_slots_for_cpu_renders": true,
        "gpu_slot_prefix": prefix,
    });
    let manager = manager(&tmp.0, config.clone());
    let _cleanup = Cleanup(manager.clone());
    let out = |name: &str| tmp.0.join(name).to_string_lossy().into_owned();
    let a = manager
        .ensure_running(&format!("{PREFIX}-ext"))
        .expect("daemon");
    call(
        &a,
        "script.run",
        json!({"code": scene(1), "timeout_ms": 120_000}),
    );
    let _held = gpu_slot::try_acquire(&prefix, 1)
        .unwrap()
        .expect("slot free");

    let admitted = call_admitted(&a, "render.frame", json!({"path": out("ext.png")}));
    assert_eq!(admitted["gpu_slot"]["mode"], "external", "{admitted}");
    assert_eq!(admitted["gpu_slot"]["slot"], Value::Null);
    assert_eq!(admitted["gpu_wait_ms"], 0.0);
    let errors = ba_spec::validate_params(
        &admitted,
        &SpecRegistry::load_all()
            .get("render.frame")
            .unwrap()
            .result_schema,
    );
    assert!(errors.is_empty(), "{errors:?}");
    // A background job keeps its request's flag.
    let job = call_admitted(
        &a,
        "render.frame",
        json!({"path": out("ext-job.png"), "background": true}),
    );
    let done = call(
        &a,
        "job.wait",
        json!({"job_id": job["job_id"], "timeout_ms": 30000}),
    );
    assert_eq!(done["state"], "succeeded", "{done}");
    assert_eq!(done["result"]["gpu_slot"]["mode"], "external", "{done}");
    // Admission is per call: the next unflagged call queues for the held slot.
    call(
        &a,
        "config.set",
        json!({"default_timeout_ms": 300, "persist": false}),
    );
    let error = remote_error(a.call("render.frame", json!({"path": out("plain.png")})));
    assert_eq!(
        error.code,
        ba_supervisor::ba_protocol::ErrorCode::Timeout,
        "{error:?}"
    );

    // The variable in the daemon's own environment admits every call of that daemon.
    let config_file = tmp.0.join("config.json");
    let mut env_manager = manager.clone();
    env_manager.set_daemon_launcher(
        ba_supervisor::DaemonLauncher::new(env!("CARGO_BIN_EXE_ba-daemon"))
            .env("BLENDER_AGENT_CONFIG", config_file.as_os_str())
            .env("BLENDER_AGENT_GPU_MEMORY_PROBE", "none")
            .env(ba_supervisor::ba_protocol::ENV_GPU_ADMITTED, "1"),
    );
    let b = env_manager
        .ensure_running(&format!("{PREFIX}-ext-env"))
        .expect("daemon");
    call(
        &b,
        "script.run",
        json!({"code": scene(1), "timeout_ms": 120_000}),
    );
    let env_admitted = call(&b, "render.frame", json!({"path": out("env.png")}));
    assert_eq!(
        env_admitted["gpu_slot"]["mode"], "external",
        "{env_admitted}"
    );

    // The CLI copies the variable into each request; the daemon it auto-starts does not inherit
    // it, so a later call without the variable queues.
    let daemon_bin = PathBuf::from(env!("CARGO_BIN_EXE_ba-daemon"));
    let Some(ba) = daemon_bin
        .parent()
        .map(|d| d.join("ba"))
        .filter(|p| p.is_file())
    else {
        eprintln!("ba CLI not built next to ba-daemon; skipping the CLI part");
        return;
    };
    let cli_rt = tmp.0.join("cli-rt");
    let ba_cmd = |admitted: bool, args: &[&str]| {
        let mut cmd = std::process::Command::new(&ba);
        cmd.arg("--runtime-dir")
            .arg(&cli_rt)
            .args(["--session", &format!("{PREFIX}-ext-cli")])
            .args(args)
            .env("BLENDER_AGENT_DAEMON_BIN", &daemon_bin)
            .env("BLENDER_AGENT_CONFIG", &config_file)
            .env("BLENDER_AGENT_GPU_MEMORY_PROBE", "none")
            .env("BLENDER_AGENT_IDLE_SHUTDOWN_SECS", "120")
            .env("BLENDER_AGENT_GPU_SLOTS", "1")
            .env("BLENDER_AGENT_GPU_MIN_FREE_MIB", "0")
            .env("BLENDER_AGENT_GPU_SLOT_PREFIX", &prefix);
        if admitted {
            cmd.env(ba_supervisor::ba_protocol::ENV_GPU_ADMITTED, "1");
        } else {
            cmd.env_remove(ba_supervisor::ba_protocol::ENV_GPU_ADMITTED);
        }
        let output = cmd.output().expect("run ba");
        let text = if output.status.success() {
            &output.stdout
        } else {
            &output.stderr
        };
        let value: Value =
            serde_json::from_slice(text).unwrap_or_else(|e| panic!("ba {args:?}: {e}: {output:?}"));
        (output.status.success(), value)
    };
    let code = scene(1);
    let (ok, value) = ba_cmd(true, &["script.run", "--code", &code]);
    assert!(ok, "{value}");
    let render_out = out("cli.png");
    let (ok, value) = ba_cmd(true, &["render.frame", "--path", &render_out]);
    assert!(ok, "{value}");
    assert_eq!(value["gpu_slot"]["mode"], "external", "{value}");
    let (ok, _) = ba_cmd(
        false,
        &[
            "config.set",
            "--json",
            r#"{"default_timeout_ms": 300, "persist": false}"#,
        ],
    );
    assert!(ok);
    let plain_out = out("cli-plain.png");
    let (ok, value) = ba_cmd(false, &["render.frame", "--path", &plain_out]);
    assert!(
        !ok,
        "an unflagged call must queue for the held slot: {value}"
    );
    assert_eq!(value["error"]["code"], "TIMEOUT", "{value}");
    let _ = ba_cmd(false, &["daemon", "stop"]);
}

/// No path leaves a slot behind, and a session that renders without the GPU never takes one:
/// a render cancelled while it holds the slot frees it, and a GPU-free session (the default,
/// without gpu_slots_for_cpu_renders) renders with no admission at all.
#[test]
fn a_cancelled_render_frees_its_slot_and_gpu_free_takes_none() {
    // /tmp: socket paths must fit in 100 bytes (macOS's $TMPDIR alone is 53).
    let root =
        std::path::Path::new("/tmp").join(format!("ba-gpu-admission-free-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let tmp = Tmp(root);
    let prefix = tmp.0.join("slots").join("gpu-slot");
    let out = |name: &str| tmp.0.join(name).to_string_lossy().into_owned();
    let manager = manager(
        &tmp.0,
        json!({
            "gpu_slots": 1,
            "gpu_slots_for_cpu_renders": true,
            "gpu_slot_prefix": prefix,
        }),
    );
    let _cleanup = Cleanup(manager.clone());
    let a = manager
        .ensure_running(&format!("{PREFIX}-cancel"))
        .expect("daemon");
    // Adaptive sampling off, so the frame renders long enough to be cancelled mid-render.
    call(
        &a,
        "script.run",
        json!({"code": format!("{}{}", no_adaptive(), scene(8192)), "timeout_ms": 120_000}),
    );
    let job = call(
        &a,
        "render.sequence",
        json!({"out_dir": out("seq"), "frame_start": 1, "frame_end": 4, "background": true}),
    );
    let id = job["job_id"].as_str().unwrap().to_string();
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let view = job_state(&a, &id);
        if view["state"] == "running" && gpu_slot::try_acquire(&prefix, 1).unwrap().is_none() {
            break;
        }
        assert!(
            !ba_commands_terminal(&view),
            "the render finished before it could be cancelled: {view}"
        );
        assert!(
            Instant::now() < deadline,
            "the render never started: {view}"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    call(&a, "job.cancel", json!({"job_id": id}));
    let done = call(&a, "job.wait", json!({"job_id": id, "timeout_ms": 60000}));
    assert_eq!(done["state"], "cancelled", "{done}");
    assert!(
        gpu_slot::try_acquire(&prefix, 1).unwrap().is_some(),
        "a cancelled render leaves no slot held"
    );

    // A GPU-free session renders Cycles on the CPU and takes no slot: its result has no
    // admission fields, and it renders while another process holds every slot.
    let free_root = tmp.0.join("free");
    std::fs::create_dir_all(&free_root).unwrap();
    let free = manager_full(
        &free_root,
        json!({"gpu_slots": 1, "gpu_slot_prefix": prefix}),
        false,
        120,
    );
    let _free_cleanup = Cleanup(free.clone());
    let b = free
        .ensure_running(&format!("{PREFIX}-gpu-free"))
        .expect("GPU-free daemon");
    call(
        &b,
        "script.run",
        json!({"code": scene(1), "timeout_ms": 120_000}),
    );
    let held = gpu_slot::try_acquire(&prefix, 1)
        .unwrap()
        .expect("slot free");
    let frame = call(&b, "render.frame", json!({"path": out("free.png")}));
    assert!(frame.get("gpu_slot").is_none(), "no slot taken: {frame}");
    assert!(frame.get("gpu_wait_ms").is_none(), "no wait: {frame}");
    assert!(Path::new(&out("free.png")).is_file());
    drop(held);
}

/// Two slots, three sessions rendering: each render waits for a slot of a running render, not
/// for the sessions' lifetime, and all three finish. The waits are printed, not asserted.
#[test]
fn renders_queue_one_render_deep_not_one_session_deep() {
    // /tmp: socket paths must fit in 100 bytes (macOS's $TMPDIR alone is 53).
    let root =
        std::path::Path::new("/tmp").join(format!("ba-gpu-admission-three-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let tmp = Tmp(root);
    let prefix = tmp.0.join("slots").join("gpu-slot");
    let manager = manager(
        &tmp.0,
        json!({
            "gpu_slots": 2,
            "gpu_slots_for_cpu_renders": true,
            "gpu_slot_prefix": prefix,
        }),
    );
    let _cleanup = Cleanup(manager.clone());
    let sessions: Vec<SessionClient> = (0..3)
        .map(|index| {
            let client = manager
                .ensure_running(&format!("{PREFIX}-three-{index}"))
                .expect("daemon");
            call(
                &client,
                "script.run",
                json!({"code": format!("{}{}", no_adaptive(), scene(256)), "timeout_ms": 120_000}),
            );
            // Warm: the first render of a session loads kernels, which is not what is measured.
            call(
                &client,
                "render.frame",
                json!({"path": tmp.0.join(format!("warm{index}.png"))}),
            );
            client
        })
        .collect();

    let results: Vec<Value> = std::thread::scope(|scope| {
        let handles: Vec<_> = sessions
            .iter()
            .enumerate()
            .map(|(index, client)| {
                let path = tmp.0.join(format!("three{index}.png"));
                scope.spawn(move || {
                    client
                        .call("render.frame", json!({"path": path}))
                        .expect("render")
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (index, result) in results.iter().enumerate() {
        eprintln!(
            "SLOT_QUEUE session {index}: gpu_wait_ms {} waited_for {} render_ms {} elapsed_ms {}",
            result["gpu_wait_ms"],
            result["gpu_slot"]["waited_for"],
            result["render_ms"],
            result["elapsed_ms"]
        );
        assert_eq!(result["gpu_slot"]["mode"], "slot", "{result}");
    }
    let waited = results
        .iter()
        .filter(|r| r["gpu_slot"]["waited_for"] == "slot")
        .count();
    assert!(waited <= 1, "two slots admit two of the three at once");
    assert!(
        gpu_slot::try_acquire(&prefix, 2).unwrap().is_some(),
        "the slots are free once the renders returned"
    );
}

/// render.frame's per-call device: CPU renders on the CPU, so it takes no GPU slot and never
/// waits for admission - it goes ahead while every slot is held, where the same call without
/// the override gives up with GPU_BUSY.
#[test]
fn a_cpu_render_needs_no_admission() {
    // /tmp: socket paths must fit in 100 bytes (macOS's $TMPDIR alone is 53).
    let root =
        std::path::Path::new("/tmp").join(format!("ba-gpu-admission-cpu-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let tmp = Tmp(root);
    let prefix = tmp.0.join("slots").join("gpu-slot");
    let manager = manager(
        &tmp.0,
        json!({
            "gpu_slots": 1,
            "gpu_slots_for_cpu_renders": true,
            "gpu_slot_prefix": prefix,
            "gpu_wait_timeout_ms": 700,
        }),
    );
    let _cleanup = Cleanup(manager.clone());
    let a = manager
        .ensure_running(&format!("{PREFIX}-cpu"))
        .expect("daemon");
    call(
        &a,
        "script.run",
        json!({"code": scene(1), "timeout_ms": 120_000}),
    );
    let out = |name: &str| tmp.0.join(name).to_string_lossy().into_owned();
    let _held = gpu_slot::try_acquire(&prefix, 1)
        .unwrap()
        .expect("slot free");

    // Without the override the render queues for the held slot and gives up.
    let error = remote_error(a.call("render.frame", json!({"path": out("waited.png")})));
    assert_eq!(
        error.code,
        ba_supervisor::ba_protocol::ErrorCode::Timeout,
        "{error:?}"
    );

    // With device CPU it renders at once, and its result has no GPU admission fields.
    let started = Instant::now();
    let cpu = call(
        &a,
        "render.frame",
        json!({"path": out("cpu.png"), "device": "CPU"}),
    );
    assert_eq!(cpu["device"], "CPU", "{cpu}");
    assert!(cpu.get("gpu_slot").is_none(), "no slot taken: {cpu}");
    assert!(cpu.get("gpu_wait_ms").is_none(), "no wait: {cpu}");
    assert!(
        started.elapsed() < Duration::from_millis(700),
        "a CPU render must not wait for admission: {:?}",
        started.elapsed()
    );
    assert!(Path::new(&out("cpu.png")).is_file());

    // A background job is admitted the same way: no slot, no queueing.
    let job = call(
        &a,
        "render.frame",
        json!({"path": out("cpu-job.png"), "device": "CPU", "background": true}),
    );
    let done = call(
        &a,
        "job.wait",
        json!({"job_id": job["job_id"], "timeout_ms": 30000}),
    );
    assert_eq!(done["state"], "succeeded", "{done}");
    assert!(done["result"].get("gpu_slot").is_none(), "{done}");
}

/// The GPU_BUSY error names the session holding the slot, with its idle time read like
/// `ba daemon list` does, so nobody needs to look for lock files to find out who to ask.
#[test]
fn gpu_busy_error_names_the_holding_session() {
    // /tmp: socket paths must fit in 100 bytes (macOS's $TMPDIR alone is 53).
    let root =
        std::path::Path::new("/tmp").join(format!("ba-gpu-admission-who-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let tmp = Tmp(root);
    let prefix = tmp.0.join("slots").join("gpu-slot");
    let manager = manager(
        &tmp.0,
        json!({
            "gpu_slots": 1,
            "gpu_slots_for_cpu_renders": true,
            "gpu_slot_prefix": prefix,
            "gpu_wait_timeout_ms": 700,
        }),
    );
    let _cleanup = Cleanup(manager.clone());
    let holder_session = format!("{PREFIX}-holder");
    let a = manager.ensure_running(&holder_session).expect("daemon a");
    let b = manager
        .ensure_running(&format!("{PREFIX}-waiter"))
        .expect("daemon b");
    let out = |name: &str| tmp.0.join(name).to_string_lossy().into_owned();
    // Adaptive sampling off, so a's first frame really renders its samples and outlasts b's
    // wait; the job is cancelled below.
    call(
        &a,
        "script.run",
        json!({"code": format!("{}{}", no_adaptive(), scene(4096)), "timeout_ms": 120_000}),
    );
    call(
        &b,
        "script.run",
        json!({"code": scene(1), "timeout_ms": 120_000}),
    );

    let job = call(
        &a,
        "render.sequence",
        json!({"out_dir": out("seq-a"), "frame_start": 1, "frame_end": 8, "background": true}),
    );
    let a_id = job["job_id"].as_str().unwrap().to_string();
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let view = job_state(&a, &a_id);
        if view["state"] == "running" && gpu_slot::try_acquire(&prefix, 1).unwrap().is_none() {
            break;
        }
        assert!(Instant::now() < deadline, "a never took the slot: {view}");
        std::thread::sleep(Duration::from_millis(20));
    }

    let error = remote_error(b.call("render.frame", json!({"path": out("busy.png")})));
    let details = error.details.clone().expect("details");
    let holders = details["holders"].as_array().expect("holders");
    assert_eq!(holders.len(), 1, "{details}");
    let holder = &holders[0];
    assert_eq!(holder["slot"], 1, "{details}");
    assert_eq!(holder["session_id"], holder_session.as_str(), "{details}");
    assert_eq!(
        holder["pid"],
        daemon_pid(&manager, &holder_session),
        "{details}"
    );
    assert!(holder["held_s"].is_number(), "{details}");
    assert!(
        holder["idle_seconds"].is_number(),
        "the holder's idle time comes from its own session.ping: {details}"
    );
    assert_eq!(holder["gpu"]["enabled"], false, "{details}");
    assert!(
        error
            .message
            .contains(&format!("session '{holder_session}'")),
        "{}",
        error.message
    );
    call(&a, "job.cancel", json!({"job_id": a_id}));
    let a_result = call(&a, "job.wait", json!({"job_id": a_id, "timeout_ms": 60000}));
    assert_eq!(a_result["state"], "cancelled", "{a_result}");
}

/// Short enough for a fast test, long enough that a slow host cannot mistake a started
/// daemon for an idle one.
const IDLE_SECS: u64 = 3;

/// A queued background render must give up at config.gpu_wait_timeout_ms instead of waiting
/// for admission forever: the job fails with TIMEOUT / GPU_BUSY naming free vs required VRAM
/// and the taken slots, job.cancel still stops a queued job before that, and the daemon is
/// left idle afterwards, so its idle shutdown fires instead of the job pinning it.
#[test]
fn queued_background_render_gives_up_and_leaves_the_daemon_idle() {
    // /tmp: socket paths must fit in 100 bytes (macOS's $TMPDIR alone is 53).
    let root =
        std::path::Path::new("/tmp").join(format!("ba-gpu-admission-bg-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let tmp = Tmp(root);
    let prefix = tmp.0.join("slots").join("gpu-slot");
    let manager = manager_full(
        &tmp.0,
        json!({
            "gpu_slots": 1,
            "gpu_slots_for_cpu_renders": true,
            "gpu_slot_prefix": prefix,
            "gpu_min_free_mib": 1000,
        }),
        false,
        IDLE_SECS,
    );
    let _cleanup = Cleanup(manager.clone());
    let session = format!("{PREFIX}-bg");
    let a = manager.ensure_running(&session).expect("daemon");
    let pid = daemon_pid(&manager, &session);
    call(
        &a,
        "script.run",
        json!({"code": scene(1), "timeout_ms": 120_000}),
    );
    let out = |name: &str| tmp.0.join(name).to_string_lossy().into_owned();
    let held = gpu_slot::try_acquire(&prefix, 1)
        .unwrap()
        .expect("slot free");

    // job.cancel keeps working: with the default minute-long bound, the job is still queued.
    let job = call(
        &a,
        "render.frame",
        json!({"path": out("cancelled.png"), "background": true}),
    );
    let id = job["job_id"].as_str().unwrap().to_string();
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let view = job_state(&a, &id);
        if view["stage"] == "gpu_wait" {
            break;
        }
        assert!(Instant::now() < deadline, "the job never queued: {view}");
        std::thread::sleep(Duration::from_millis(20));
    }
    call(&a, "job.cancel", json!({"job_id": id}));
    let done = call(&a, "job.wait", json!({"job_id": id, "timeout_ms": 20000}));
    assert_eq!(done["state"], "cancelled", "{done}");

    // Nobody cancels this one: it fails at the bound instead of pinning the daemon.
    call(
        &a,
        "config.set",
        json!({"gpu_wait_timeout_ms": 1200, "persist": false}),
    );
    let job = call(
        &a,
        "render.frame",
        json!({"path": out("queued.png"), "background": true}),
    );
    let id = job["job_id"].as_str().unwrap().to_string();
    let started = Instant::now();
    let done = call(&a, "job.wait", json!({"job_id": id, "timeout_ms": 30000}));
    let waited = started.elapsed();
    assert_eq!(done["state"], "failed", "{done}");
    assert_eq!(done["error"]["code"], "TIMEOUT", "{done}");
    assert!(
        done["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .starts_with("GPU busy"),
        "{done}"
    );
    let details = &done["error"]["details"];
    assert_eq!(details["reason"], "GPU_BUSY", "{details}");
    assert_eq!(details["slots"], 1, "{details}");
    assert_eq!(details["slots_taken"], 1, "{details}");
    assert_eq!(details["min_free_mib"], 1000, "{details}");
    assert_eq!(details["timeout_key"], "gpu_wait_timeout_ms", "{details}");
    let hint = done["error"]["fix_hint"].as_str().unwrap_or_default();
    assert!(hint.contains("Resubmit the job later"), "{hint}");
    assert!(
        waited >= Duration::from_millis(1100) && waited < Duration::from_secs(25),
        "{waited:?}"
    );
    assert!(!Path::new(&out("queued.png")).exists(), "nothing rendered");
    drop(held);

    // The failed job left the session idle: its idle shutdown fires.
    let bound = Duration::from_secs(10 * IDLE_SECS);
    let gone = Instant::now() + bound;
    while runs(&manager, &session, pid) {
        assert!(
            Instant::now() < gone,
            "daemon {pid} still runs {bound:?} after the failed job, with a {IDLE_SECS}s idle limit"
        );
        std::thread::sleep(Duration::from_millis(250));
    }
}

fn ba_commands_terminal(view: &Value) -> bool {
    matches!(
        view["state"].as_str(),
        Some("succeeded" | "failed" | "cancelled")
    )
}
