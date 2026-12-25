//! Sessions get GPU policy permission by default when the machine has a usable GPU device
//! (config gpu = "auto"), BAKU_GPU and an explicit config gpu win, and session.info /
//! session.ping say why a session has no GPU.
//!
//! The device probe is faked through BAKU_GPU_DEVICE_PROBE, so this runs the same on
//! every machine. The editor authors on the CPU and starts an isolated renderer lazily; nothing
//! here renders, so no renderer exists yet and the reports carry the policy, "lazy" and the
//! configured Cycles device, with authoring_enabled false.

use ba_spec::SpecRegistry;
use ba_supervisor::ba_protocol::BaConfig;
use ba_supervisor::{DaemonLauncher, SessionManager};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

mod common;

struct Tmp(PathBuf);

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn set_env(key: &str, value: Option<&str>) {
    // SAFETY: this binary has one test and it starts no threads of its own; daemons are
    // separate processes that get the environment at spawn.
    unsafe {
        match value {
            Some(value) => std::env::set_var(key, value),
            None => std::env::remove_var(key),
        }
    }
}

/// A manager configured like the ba CLI's: defaults plus environment overrides.
fn manager(root: &Path) -> SessionManager {
    let mut config = BaConfig {
        cache_dir: Some(root.join("cache")),
        idle_shutdown_secs: 120,
        ..BaConfig::default()
    };
    config.apply_env_overrides().unwrap();
    let mut manager = SessionManager::new(Some(root.join("rt")), config);
    // Fake only the session GPU probe. Letting Cycles enumerate the real compute
    // backends here can open a GPU or append an unrelated fallback reason on CPU-only hosts.
    manager.set_daemon_launcher(
        DaemonLauncher::new(daemon_bin()).env("BAKU_CYCLES_DEVICE", "CPU"),
    );
    manager
}

fn gpu_of(manager: &SessionManager, session: &str) -> Value {
    let info = manager
        .call(session, "session.info", json!({}))
        .unwrap_or_else(|e| panic!("session.info: {e}"));
    let spec = SpecRegistry::load_all();
    let errors = ba_spec::validate_params(&info, &spec.get("session.info").unwrap().result_schema);
    assert!(
        errors.is_empty(),
        "session.info result schema: {errors:?}\n{info}"
    );
    let ping = manager.call(session, "session.ping", json!({})).unwrap();
    for field in ["enabled", "worker_pid", "backend", "cycles_device"] {
        assert_eq!(ping["gpu"][field], info["gpu"][field], "{field}");
    }
    assert!(ping["gpu"].get("authoring_enabled").is_none());
    let gpu = info["gpu"].clone();
    assert_eq!(
        gpu["authoring_enabled"], false,
        "the editor never authors on the GPU: {gpu}"
    );
    let device = gpu["cycles_device"].as_str().unwrap_or_default();
    assert!(
        !matches!(device, "" | "NONE" | "lazy"),
        "an uninitialised renderer reports AUTO or the configured device: {gpu}"
    );
    assert!(
        gpu.get("worker_pid").is_some_and(Value::is_null),
        "nothing here rendered, so no renderer exists yet: {gpu}"
    );
    gpu
}

/// A GPU-free policy refuses to start the isolated renderer.
fn init_refused(manager: &SessionManager, session: &str) {
    let error = manager
        .call(session, "session.ping", json!({"init_gpu": true}))
        .expect_err("a GPU-free session must not start a renderer");
    match error {
        ba_supervisor::SupervisorError::Remote(body) => assert_eq!(
            body.code,
            ba_supervisor::ba_protocol::ErrorCode::InvalidState,
            "{session}: {body:?}"
        ),
        other => panic!("{session}: unexpected error: {other:?}"),
    }
}

#[test]
fn gpu_is_on_by_default_when_a_device_exists_and_says_why_not() {
    let root = common::root("gpu-default");
    let tmp = Tmp(root.clone());
    let config_file = root.join("config.json");
    std::fs::write(&config_file, "{}").unwrap();
    set_env("BAKU_CONFIG", Some(config_file.to_str().unwrap()));
    set_env("BAKU_GPU", None);
    set_env("BA_INIT_GPU", None);

    // auto, no usable device: GPU-free, and every GPU report says why.
    set_env("BAKU_GPU_DEVICE_PROBE", Some("none"));
    let m = manager(&root);
    m.start("no-device").unwrap();
    let gpu = gpu_of(&m, "no-device");
    assert_eq!(gpu["enabled"], false, "{gpu}");
    assert_eq!(gpu["backend"], "NONE");
    assert_eq!(gpu["reason"], "config gpu=auto: no usable GPU device");
    init_refused(&m, "no-device");
    m.stop("no-device").unwrap();

    // auto with a device: the GPU, initialised lazily (no backend yet).
    set_env("BAKU_GPU_DEVICE_PROBE", Some("present"));
    let m = manager(&root);
    m.start("device").unwrap();
    let gpu = gpu_of(&m, "device");
    // The probe controls admission, not driver compatibility. On Windows a Vulkan
    // loader may be present while Blender declines every device (older Intel drivers).
    let reason = "config gpu=auto: BAKU_GPU_DEVICE_PROBE=present";
    if cfg!(windows) && gpu["enabled"] == false {
        assert_eq!(gpu["backend"], "NONE", "{gpu}");
        assert_eq!(gpu["cycles_device"], "CPU", "{gpu}");
        assert!(
            gpu["reason"]
                .as_str()
                .unwrap()
                .starts_with(&format!("{reason}; no GPU backend could be initialised")),
            "{gpu}"
        );
    } else {
        assert_eq!(gpu["enabled"], true, "{gpu}");
        assert_eq!(gpu["backend"], "lazy");
        assert_eq!(gpu["reason"], reason);
    }
    m.stop("device").unwrap();

    // The environment wins over auto and a present device.
    set_env("BAKU_GPU", Some("0"));
    let m = manager(&root);
    m.start("env-off").unwrap();
    let gpu = gpu_of(&m, "env-off");
    assert_eq!(gpu["enabled"], false, "{gpu}");
    assert_eq!(gpu["reason"], "env BAKU_GPU=0");
    init_refused(&m, "env-off");
    m.stop("env-off").unwrap();
    set_env("BAKU_GPU", None);

    // The user config file's gpu = false applies when the environment says nothing.
    std::fs::write(&config_file, r#"{"gpu": false}"#).unwrap();
    let m = manager(&root);
    m.start("config-off").unwrap();
    let gpu = gpu_of(&m, "config-off");
    assert_eq!(gpu["enabled"], false, "{gpu}");
    assert_eq!(gpu["reason"], "config gpu=false");
    init_refused(&m, "config-off");
    m.stop("config-off").unwrap();
    drop(tmp);
}

#[allow(dead_code)]
fn daemon_bin() -> std::path::PathBuf {
    std::env::var_os("BAKU_TEST_DAEMON_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_DAEMON_BIN").filter(|v| !v.is_empty()))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_BIN_EXE_ba-daemon")))
}
