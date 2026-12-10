//! A GPU-free daemon (gpu = false, the default) never opens the GPU: Workbench/EEVEE
//! renders, `session.ping {"init_gpu": true}` and CUDA/OptiX Cycles devices fail fast with
//! INVALID_STATE, Cycles renders run on the CPU, and the process holds no GPU device.
//! Also covers scene.cycles.device surviving incremental engine and samples changes.

use ba_daemon::ServerOptions;
use ba_protocol::{ErrorCode, Request, Response, read_frame, write_frame};
use serde_json::{Value, json};
use std::fs;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

fn temp_root() -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    // /tmp: socket paths must fit in 100 bytes (macOS's $TMPDIR alone is 53).
    let dir = std::path::Path::new("/tmp").join(format!(
        "ba-gpu-free-render-{}-{}",
        std::process::id(),
        nanos
    ));
    fs::create_dir_all(&dir).expect("create temp root");
    dir
}

fn connect(socket: &Path) -> UnixStream {
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        match UnixStream::connect(socket) {
            Ok(stream) => {
                stream
                    .set_read_timeout(Some(Duration::from_secs(20)))
                    .unwrap();
                return stream;
            }
            Err(error) => {
                assert!(Instant::now() < deadline, "daemon never listened: {error}");
                thread::sleep(Duration::from_millis(25));
            }
        }
    }
}

fn call(stream: &mut UnixStream, cmd: &str, params: Value) -> Response {
    let request = Request {
        id: Some(cmd.to_string()),
        cmd: cmd.to_string(),
        params,
        token: None,
        gpu_admitted: false,
    };
    write_frame(stream, &request).expect("write request");
    let value: Value = read_frame(stream)
        .expect("read response")
        .expect("daemon closed the connection");
    serde_json::from_value(value).expect("response decodes")
}

fn expect_gpu_free_error(stream: &mut UnixStream, cmd: &str, params: Value) -> String {
    let response = call(stream, cmd, params.clone());
    assert!(
        !response.ok,
        "{cmd} {params} must be refused in a GPU-free daemon: {:?}",
        response.result
    );
    let error = response.error.expect("error object");
    assert_eq!(
        error.code,
        ErrorCode::InvalidState,
        "{cmd} {params}: {}",
        error.message
    );
    assert!(
        error.message.contains("gpu = false"),
        "{cmd}: {}",
        error.message
    );
    let hint = error.fix_hint.unwrap_or_default();
    assert!(
        hint.contains("BLENDER_AGENT_GPU=1") && hint.contains("daemon restart"),
        "{cmd}: hint must say how to opt in to the GPU: {hint}"
    );
    hint
}

fn ok(stream: &mut UnixStream, cmd: &str, params: Value) -> Value {
    let response = call(stream, cmd, params.clone());
    assert!(response.ok, "{cmd} {params}: {:?}", response.error);
    response.result.unwrap_or(Value::Null)
}

fn cycles_device(stream: &mut UnixStream) -> String {
    let value = ok(
        stream,
        "script.run",
        json!({"code": "return C.scene.cycles.device;"}),
    );
    value["result"].as_str().unwrap_or_default().to_string()
}

/// GPU devices this process has open: device nodes on Linux (/dev/nvidia*, /dev/dri/*).
#[cfg(target_os = "linux")]
fn open_gpu_devices() -> Vec<String> {
    fs::read_dir("/proc/self/fd")
        .expect("read /proc/self/fd")
        .filter_map(|e| fs::read_link(e.ok()?.path()).ok())
        .map(|p| p.to_string_lossy().into_owned())
        .filter(|p| p.starts_with("/dev/nvidia") || p.starts_with("/dev/dri/"))
        .collect()
}

/// GPU devices this process has open: on macOS the GPU user clients it created
/// (IOGPUDeviceUserClient, what opening an MTLDevice creates).
#[cfg(target_os = "macos")]
fn open_gpu_devices() -> Vec<String> {
    let out = std::process::Command::new("ioreg")
        .args(["-r", "-c", "IOGPUDeviceUserClient", "-l", "-w0"])
        .output()
        .expect("run ioreg");
    assert!(out.status.success(), "ioreg failed");
    let creator = format!("\"IOUserClientCreator\" = \"pid {},", std::process::id());
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|line| line.contains(&creator))
        .map(|line| line.trim().to_string())
        .collect()
}

/// Whether nvidia-smi lists this process as a GPU compute/graphics user (None: no nvidia-smi).
fn listed_by_nvidia_smi() -> Option<bool> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-compute-apps=pid", "--format=csv,noheader"])
        .output()
        .ok()?;
    let pid = std::process::id().to_string();
    let compute = String::from_utf8_lossy(&out.stdout)
        .lines()
        .any(|l| l.trim() == pid);
    let all = std::process::Command::new("nvidia-smi").output().ok()?;
    let graphics = String::from_utf8_lossy(&all.stdout)
        .split_whitespace()
        .any(|w| w == pid);
    Some(compute || graphics)
}

fn client_scenario(socket: &Path, root: &Path) {
    let mut stream = connect(socket);
    ok(
        &mut stream,
        "session.reset",
        json!({"width": 64, "height": 36}),
    );
    ok(
        &mut stream,
        "script.run",
        json!({"code": "const cam = D.objects.new('Cam', D.cameras.new('Cam'));\n\
            C.scene.collection.objects.link(cam);\n\
            cam.location = [4, -4, 3];\n\
            cam.rotation_euler = Vector([0, 0, 0]).sub(cam.location).to_track_quat('-Z', 'Y').to_euler();\n\
            C.scene.camera = cam;\n\
            return true;"}),
    );
    let out = root.join("out.png").to_string_lossy().into_owned();
    let seq = root.join("seq").to_string_lossy().into_owned();

    // Workbench / EEVEE need Vulkan: refused, never lazily initialised.
    for mode in ["workbench", "eevee_fast", "eevee_full"] {
        let hint = expect_gpu_free_error(
            &mut stream,
            "render.frame",
            json!({"preset": mode, "width": 32, "height": 18}),
        );
        assert!(
            hint.starts_with("Retry this call with {\"engine\": \"CYCLES\"}"),
            "the per-call alternative comes before the restart: {hint}"
        );
    }
    expect_gpu_free_error(
        &mut stream,
        "render.frame",
        json!({"engine": "BLENDER_WORKBENCH", "path": out, "width": 32, "height": 18}),
    );
    ok(
        &mut stream,
        "script.run",
        json!({"code": "C.scene.render.engine = 'BLENDER_EEVEE';\nreturn C.scene.render.engine;"}),
    );
    let hint = expect_gpu_free_error(
        &mut stream,
        "render.frame",
        json!({"path": out, "width": 32, "height": 18}),
    );
    assert!(
        hint.starts_with("Retry this call with {\"engine\": \"CYCLES\"}"),
        "render.frame leads with its own GPU-free retry: {hint}"
    );
    // The retry the hint names renders here and leaves the scene's engine alone.
    ok(
        &mut stream,
        "render.frame",
        json!({"path": out, "width": 32, "height": 18, "samples": 1, "engine": "CYCLES"}),
    );
    let engine = ok(
        &mut stream,
        "script.run",
        json!({"code": "return C.scene.render.engine;"}),
    );
    assert_eq!(engine["result"], "BLENDER_EEVEE");
    expect_gpu_free_error(
        &mut stream,
        "render.contact_sheet",
        json!({"frames": [1, 2], "path": out}),
    );
    // Tiling frames already on disk renders nothing, so it works here and takes no GPU slot.
    let sheet_path = root.join("sheet.png");
    let sheet = ok(
        &mut stream,
        "render.contact_sheet",
        json!({"images": [{"path": out, "frame": 7}, {"path": out, "frame": 8}], "path": sheet_path}),
    );
    assert!(sheet_path.exists(), "{sheet}");
    assert_eq!(sheet["frames"], json!([7, 8]));
    assert!(sheet.get("gpu_slot").is_none(), "{sheet}");
    expect_gpu_free_error(
        &mut stream,
        "render.sequence",
        json!({"frame_start": 1, "frame_end": 2, "out_dir": seq}),
    );
    expect_gpu_free_error(&mut stream, "session.ping", json!({"init_gpu": true}));

    // scene.cycles.device is the one spelling, and setting the engine or samples keeps it as
    // the scene has it.
    ok(
        &mut stream,
        "script.run",
        json!({"code": "const sc = C.scene;\nsc.render.engine = 'CYCLES';\nsc.cycles.samples = 2;\nreturn sc.render.engine;"}),
    );
    assert_eq!(cycles_device(&mut stream), "CPU");
    ok(
        &mut stream,
        "script.run",
        json!({"code": "C.scene.cycles.device = 'GPU';\nreturn C.scene.cycles.device;"}),
    );
    ok(
        &mut stream,
        "script.run",
        json!({"code": "C.scene.cycles.samples = 3;\nreturn C.scene.cycles.samples;"}),
    );
    assert_eq!(cycles_device(&mut stream), "GPU");
    ok(
        &mut stream,
        "script.run",
        json!({"code": "C.scene.render.engine = 'CYCLES';\nreturn C.scene.render.engine;"}),
    );
    assert_eq!(cycles_device(&mut stream), "GPU");

    // A GPU device preference is stored but not applied in a GPU-free session.
    ok(
        &mut stream,
        "config.set",
        json!({"cycles_device": "OPTIX", "persist": false}),
    );
    assert_eq!(
        ok(&mut stream, "session.ping", json!({}))["gpu"]["cycles_device"],
        "CPU",
        "a GPU-free session has no compute device whatever the config prefers"
    );

    // Cycles renders run on the CPU even when the scene asks for the GPU.
    ok(
        &mut stream,
        "script.run",
        json!({"code": "C.scene.cycles.device = 'GPU';\nreturn C.scene.cycles.device;"}),
    );
    let frame = ok(
        &mut stream,
        "render.frame",
        json!({"path": out, "width": 32, "height": 18, "samples": 2}),
    );
    assert!(
        Path::new(&out).exists(),
        "Cycles CPU render wrote nothing: {frame}"
    );
    assert_eq!(
        cycles_device(&mut stream),
        "GPU",
        "render must not rewrite the scene device"
    );
    // A CPU-pinned render restores the session's device afterwards: still the CPU, never the
    // stored GPU preference (enumerating its backend opens the GPU).
    ok(
        &mut stream,
        "render.frame",
        json!({"path": out, "width": 32, "height": 18, "samples": 1, "device": "CPU"}),
    );

    let devices = open_gpu_devices();
    assert!(
        devices.is_empty(),
        "GPU-free daemon opened GPU devices: {devices:?}"
    );
    assert_ne!(
        listed_by_nvidia_smi(),
        Some(true),
        "nvidia-smi lists the GPU-free daemon as a GPU user"
    );
}

#[test]
fn gpu_free_daemon_never_touches_the_gpu() {
    let root = temp_root();
    let socket = root.join("ba.sock");
    let config_path = root.join("config.json");

    let client_socket = socket.clone();
    let client_root = root.clone();
    let clients = thread::spawn(move || client_scenario(&client_socket, &client_root));

    let served = ba_daemon::serve_session_with(ServerOptions {
        socket_path: socket.clone(),

        runtime_root: socket.parent().unwrap().to_path_buf(),
        session_id: "teartest-fix-render-gpu-free".to_string(),
        token: None,
        gpu: false,
        idle_shutdown: Some(Duration::from_secs(1)),
        config_path: Some(config_path),
        max_jobs_retained: 16,
        log_level: Some("error".to_string()),
    });

    let client_result = clients.join();
    assert!(
        served.is_ok(),
        "daemon returned an error: {:?}",
        served.err()
    );
    client_result.expect("client scenario failed");
    let _ = fs::remove_dir_all(&root);
}
