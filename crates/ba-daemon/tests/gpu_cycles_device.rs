//! A GPU session reports policy permission and a lazy isolated renderer until its first GPU work;
//! session.ping init_gpu starts that renderer and resolves Cycles' compute device type, so
//! Blender's own `scene.cycles.device` alone decides where a Cycles render runs, `gpu.cycles_device`
//! names the resolved device, `gpu.backend` names the GPU module instead of "lazy", and only
//! renders that use the card are admitted: GPU takes a slot, CPU takes none. The editor process
//! authors on the CPU and never opens a GPU device, even while the renderer does.
//!
//! Machine-generic: when this machine has no usable compute device (no CUDA/OptiX/HIP/oneAPI/
//! Metal), session.ping init_gpu is refused with INVALID_STATE, the session turns the GPU off with
//! a reason, and no Cycles render waits for the card, which is what this checks instead.
//!
//! Run with: cargo test -p ba-daemon --test gpu_cycles_device -- --ignored

use ba_protocol::{ErrorCode, Request, Response, write_frame};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

mod common;

fn temp_root() -> PathBuf {
    common::root("gpu-cycles-device")
}

fn connect(socket: &Path) -> ba_protocol::transport::Stream {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        match ba_protocol::transport::connect(socket) {
            Ok(stream) => {
                stream
                    .set_read_timeout(Some(Duration::from_secs(300)))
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

fn reply(stream: &mut ba_protocol::transport::Stream, cmd: &str, params: Value) -> Response {
    let request = Request {
        id: Some(cmd.to_string()),
        cmd: cmd.to_string(),
        params: params.clone(),
        token: None,
        protocol: ba_protocol::PROTOCOL_VERSION,
        extensions: None,
    };
    write_frame(stream, &request).expect("write request");
    Response::read(stream, &mut |_| {})
        .expect("read response")
        .expect("daemon closed the connection")
}

fn ok(stream: &mut ba_protocol::transport::Stream, cmd: &str, params: Value) -> Value {
    let response = reply(stream, cmd, params.clone());
    assert!(response.ok, "{cmd} {params}: {:?}", response.error);
    response.result.unwrap_or(Value::Null)
}

/// The one gpu block session.ping and session.info share.
fn gpu_state(stream: &mut ba_protocol::transport::Stream) -> Value {
    let ping = ok(stream, "session.ping", json!({}));
    let info = ok(stream, "session.info", json!({}));
    for field in ["enabled", "worker_pid", "backend", "cycles_device"] {
        assert_eq!(ping["gpu"][field], info["gpu"][field], "{field}");
    }
    assert!(ping["gpu"].get("mirror").is_none());
    assert!(ping["gpu"].get("released").is_none());
    info["gpu"].clone()
}

fn editor_pid(stream: &mut ba_protocol::transport::Stream) -> u32 {
    ok(stream, "session.info", json!({}))["pid"]
        .as_u64()
        .expect("the editor's pid") as u32
}

fn assert_editor_has_no_gpu(editor: u32) {
    common::assert_gpu_free(editor);
}

fn assert_worker_has_gpu(worker: u32) {
    match ba_test_support::gpu_devices_open(worker) {
        Ok(devices) => assert!(
            !devices.is_empty(),
            "the isolated renderer {worker} holds no GPU device: {devices:?}"
        ),
        Err(error) => eprintln!("cannot observe renderer {worker}'s GPU devices: {error}"),
    }
}

fn set_scene_device(stream: &mut ba_protocol::transport::Stream, device: &str) {
    ok(
        stream,
        "script.run",
        json!({"code": format!("C.scene.cycles.device = '{device}';\nreturn C.scene.cycles.device;")}),
    );
}

fn cycles_frame(stream: &mut ba_protocol::transport::Stream, path: &Path) -> Value {
    ok(
        stream,
        "render.frame",
        json!({"path": path, "engine": "CYCLES", "width": 64, "height": 36, "samples": 2}),
    )
}

/// Whether a render took a GPU slot, checking the report is complete when it did.
fn took_a_slot(result: &Value) -> bool {
    match result.get("gpu_slot") {
        None | Some(Value::Null) => {
            assert!(
                result.get("gpu_wait_ms").is_none(),
                "no slot, so no wait is reported: {result}"
            );
            false
        }
        Some(slot) => {
            assert!(slot["slot"].is_u64(), "{result}");
            assert!(result["gpu_wait_ms"].is_number(), "{result}");
            true
        }
    }
}

fn client_scenario(socket: &Path, root: &Path) {
    let mut stream = connect(socket);

    // Before any GPU work the editor reports the policy: permission, a lazy isolated renderer,
    // and AUTO or the configured compute device. The editor authors on the CPU.
    let gpu = gpu_state(&mut stream);
    assert_eq!(gpu["enabled"], true, "{gpu}");
    assert_eq!(gpu["backend"], "lazy", "{gpu}");
    assert_eq!(gpu["cycles_device"], "AUTO", "{gpu}");
    assert_eq!(gpu["authoring_enabled"], false, "{gpu}");
    assert!(
        gpu.get("worker_pid").is_some_and(Value::is_null),
        "no renderer yet: {gpu}"
    );

    // session.ping init_gpu starts the isolated renderer and answers with its real GPU state.
    let init = reply(&mut stream, "session.ping", json!({"init_gpu": true}));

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
    // The scene's engine, so render.sequence (which has no engine override) renders Cycles too.
    ok(
        &mut stream,
        "script.run",
        json!({"code": "const sc = C.scene;\n\
            sc.render.engine = 'CYCLES';\n\
            sc.cycles.samples = 2;\n\
            sc.render.resolution_x = 64;\n\
            sc.render.resolution_y = 36;\n\
            return sc.render.engine;"}),
    );

    if !init.ok {
        // No usable compute device or driver: the renderer refuses to start, the session turns
        // the GPU off, and a Cycles render neither takes a slot nor waits for one. That is the
        // whole contract on such a machine.
        let error = init.error.expect("the renderer's refusal");
        assert_eq!(error.code, ErrorCode::InvalidState, "{error:?}");
        let gpu = gpu_state(&mut stream);
        assert_eq!(gpu["enabled"], false, "{gpu}");
        let reason = gpu["reason"].as_str().unwrap_or_default().to_lowercase();
        assert!(
            reason.contains("device") || reason.contains("gpu"),
            "a GPU session without a renderer must say why: {gpu}"
        );
        set_scene_device(&mut stream, "GPU");
        let cpu = cycles_frame(&mut stream, &root.join("f1.png"));
        assert_eq!(cpu["device"], "CPU", "{cpu}");
        assert!(!took_a_slot(&cpu), "{cpu}");
        return;
    }

    let started = init.result.expect("init result")["gpu"].clone();
    assert_eq!(started["enabled"], true, "{started}");
    assert_ne!(
        started["backend"], "lazy",
        "the renderer has started: {started}"
    );
    let device = started["cycles_device"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    assert!(
        !matches!(device.as_str(), "" | "AUTO" | "NONE" | "lazy"),
        "the gpu block must name the renderer's Cycles device: {started}"
    );
    let worker = started["worker_pid"].as_u64().expect("the renderer's pid") as u32;
    let editor = editor_pid(&mut stream);
    assert_ne!(worker, editor, "the renderer is not the editor: {started}");
    assert_editor_has_no_gpu(editor);
    assert_worker_has_gpu(worker);

    // session.info reports the same renderer once it exists (its VRAM is a live measurement).
    let gpu = ok(&mut stream, "session.info", json!({}))["gpu"].clone();
    assert_eq!(gpu["enabled"], true, "{gpu}");
    assert_eq!(gpu["worker_pid"], worker as u64, "{gpu}");
    assert_eq!(gpu["backend"], started["backend"], "{gpu}");
    assert_eq!(gpu["cycles_device"], device.as_str(), "{gpu}");

    // scene.cycles.device = GPU alone renders on the resolved compute device and takes a slot.
    set_scene_device(&mut stream, "GPU");
    let on_gpu = cycles_frame(&mut stream, &root.join("f1.png"));
    assert!(root.join("f1.png").exists(), "{on_gpu}");
    assert_eq!(on_gpu["engine"], "CYCLES", "{on_gpu}");
    assert_eq!(
        on_gpu["device"],
        device.as_str(),
        "the render reports the device the gpu block names: {on_gpu}"
    );
    assert!(took_a_slot(&on_gpu), "{on_gpu}");

    // backend names Blender's GPU module after a render: "lazy" means not initialised, nothing
    // else. The resolved compute device is unchanged by rendering.
    let after = gpu_state(&mut stream);
    assert_ne!(after["backend"], "lazy", "{after}");
    assert_eq!(after["cycles_device"], device.as_str(), "{after}");
    assert_eq!(
        after["worker_pid"], worker as u64,
        "the same renderer: {after}"
    );
    if let Some(usage) = ba_supervisor::vram::process_vram_mib() {
        let held = usage.get(&worker).copied().unwrap_or(0);
        assert!(held > 0, "the renderer {worker} holds no VRAM: {usage:?}");
        assert!(
            after["vram_mib"].as_u64().is_some_and(|mib| mib > 0),
            "gpu.vram_mib is the renderer's VRAM: {after}"
        );
    }

    // Blender's own property is honoured the other way: CPU renders on the CPU, takes no slot
    // and waits for nothing, without changing the session's compute device.
    set_scene_device(&mut stream, "CPU");
    let on_cpu = cycles_frame(&mut stream, &root.join("f2.png"));
    assert_eq!(on_cpu["device"], "CPU", "{on_cpu}");
    assert!(
        !took_a_slot(&on_cpu),
        "a Cycles render on the CPU must not take or wait for a GPU slot: {on_cpu}"
    );
    assert_eq!(
        gpu_state(&mut stream)["cycles_device"],
        device.as_str(),
        "the session's compute device is not the scene's choice of processor"
    );

    // EEVEE in the same scene still renders on the card, so it still takes a slot.
    let eevee = ok(
        &mut stream,
        "render.frame",
        json!({"path": root.join("f3.png"), "engine": "BLENDER_EEVEE", "width": 64, "height": 36, "samples": 1}),
    );
    assert_eq!(eevee["device"], "GPU", "{eevee}");
    assert!(took_a_slot(&eevee), "{eevee}");

    // A rejected device is a configuration error, not a crashed lane.
    if device == "OPTIX" {
        let invalid = reply(
            &mut stream,
            "config.set",
            json!({"cycles_device":"HIP","persist":false}),
        );
        assert!(!invalid.ok, "HIP accepted on OptiX");
        assert!(
            invalid
                .error
                .unwrap()
                .fix_hint
                .unwrap_or_default()
                .contains("apply_engine")
        );
        assert_eq!(gpu_state(&mut stream)["worker_pid"], worker);
        let bad = reply(
            &mut stream,
            "render.frame",
            json!({"camera":"not-a-camera","engine":"BLENDER_EEVEE","path":root.join("bad.png")}),
        );
        assert!(!bad.ok);
        assert_eq!(gpu_state(&mut stream)["worker_pid"], worker);
    }

    // Back to the GPU: the device and its admission come back, and render.sequence agrees.
    set_scene_device(&mut stream, "GPU");
    let again = cycles_frame(&mut stream, &root.join("f4.png"));
    assert_eq!(again["device"], device.as_str(), "{again}");
    assert!(took_a_slot(&again), "{again}");
    let seq = ok(
        &mut stream,
        "render.sequence",
        json!({"out_dir": root.join("seq"), "frame_start": 1, "frame_end": 1, "width": 64, "height": 36, "samples": 2}),
    );
    assert_eq!(seq["device"], device.as_str(), "{seq}");
}

#[test]
#[ignore = "needs the GPU"]
fn a_gpu_session_resolves_reports_and_admits_its_cycles_device() {
    let root = temp_root();
    let socket = root.join("ba.sock");
    let config_path = root.join("config.json");
    // Private slot files and no VRAM gate: this checks which renders ask for admission, not how
    // they share the machine's slots with other sessions.
    fs::write(
        &config_path,
        json!({
            "gpu": true,
            "gpu_slots": 1,
            "gpu_min_free_mib": 0,
            "gpu_slot_prefix": root.join("slot"),
            "cycles_device": "AUTO",
        })
        .to_string(),
    )
    .expect("write config");

    let mut daemon = std::process::Command::new(daemon_bin())
        .args(["--gpu", "--session", "device-check", "--socket"])
        .arg(&socket)
        .env("BAKU_RUNTIME_DIR", &root)
        .env("BAKU_CONFIG", &config_path)
        .env_remove("BAKU_GPU_SLOT_PREFIX")
        .env_remove("BAKU_TOKEN")
        .spawn()
        .unwrap();
    let result = std::panic::catch_unwind(|| client_scenario(&socket, &root));
    if let Ok(mut stream) = ba_protocol::transport::connect(&socket) {
        let _ = write_frame(&mut stream, &Request::new("session.shutdown", json!({})));
    }
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        if let Some(status) = daemon.try_wait().unwrap() {
            assert!(status.success());
            break;
        }
        if Instant::now() >= deadline {
            let _ = daemon.kill();
            let _ = daemon.wait();
            panic!("editor failed to exit");
        }
        thread::sleep(Duration::from_millis(10));
    }
    let _ = fs::remove_dir_all(root);
    if let Err(panic) = result {
        std::panic::resume_unwind(panic);
    }
}

#[allow(dead_code)]
fn daemon_bin() -> std::path::PathBuf {
    std::env::var_os("BAKU_TEST_DAEMON_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_DAEMON_BIN").filter(|v| !v.is_empty()))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_BIN_EXE_ba-daemon")))
}
