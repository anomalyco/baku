//! A full GPU residency domain cannot delay or poison a keyed creation.
use ba_mcp::{SessionClientOptions, logical_call};
use ba_supervisor::SessionManager;
use ba_supervisor::residency::Permit;
use serde_json::json;
use std::path::PathBuf;

mod common;

const SESSION: &str = "cap-retry";
const KEY: &str = "capacity-then-retry";

struct Tmp(PathBuf);

impl Tmp {
    fn new(tag: &str) -> Self {
        Self(common::root(&format!("receipt-{tag}")))
    }
}

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Stops the test's session, even on panic.
struct Cleanup(SessionManager);

impl Drop for Cleanup {
    fn drop(&mut self) {
        let _ = self.0.stop(SESSION);
        for record in self.0.list_records() {
            let _ = self.0.stop(&record.session_id);
        }
    }
}

#[test]
fn a_keyed_editor_needs_no_gpu_permit() {
    let tmp = Tmp::new("capacity");
    let root = tmp.0.join("rt");
    let prefix = tmp.0.join("slots").join("gpu-slot");
    let config = tmp.0.join("config.json");
    std::fs::write(
        &config,
        json!({
            "gpu": true,
            "gpu_slot_prefix": prefix.display().to_string(),
            "max_gpu_sessions": 1,
            "idle_shutdown_secs": 3600,
            "cache_dir": tmp.0.join("cache").display().to_string(),
        })
        .to_string(),
    )
    .unwrap();
    // The supervisor and the worker both read this one host policy and cache dir.
    unsafe {
        std::env::set_var("BAKU_CONFIG", &config);
        std::env::set_var("BAKU_GPU", "1");
        std::env::set_var("BAKU_GPU_SLOT_PREFIX", &prefix);
    }
    let manager = SessionManager::new(
        Some(root.clone()),
        ba_supervisor::ba_protocol::BaConfig::default(),
    );
    let _cleanup = Cleanup(manager.clone());

    // One slot, held by a worker that declined to park: a new worker fails at once.
    let pinned = Permit::acquire_with_prefix(1, &prefix).expect("hold the only slot");
    pinned.decline();
    let options = SessionClientOptions {
        session_id: SESSION.to_string(),
        runtime_dir: Some(root.clone()),
        daemon_bin: Some(daemon_bin()),
        respect_env: false,
        ..SessionClientOptions::default()
    };
    let created = logical_call(options.clone(), "session.reset", json!({}), Some(KEY)).unwrap();
    assert_eq!(created["session"], SESSION);
    let info = logical_call(options.clone(), "session.info", json!({}), None).unwrap();
    assert!(info["gpu"]["worker_pid"].is_null());
    assert_eq!(info["gpu"]["authoring_enabled"], false);
    // Even an explicit device change on a GPU-enabled author must
    // finish without attempting to boot a renderer in this full pool.
    for device in ["CPU", "AUTO"] {
        let configured = logical_call(
            options.clone(),
            "config.set",
            json!({"cycles_device":device,"persist":false}),
            None,
        )
        .unwrap();
        assert_eq!(configured["config"]["cycles_device"], device);
        let current = logical_call(options.clone(), "session.info", json!({}), None).unwrap();
        assert!(current["gpu"]["worker_pid"].is_null());
        assert_eq!(current["gpu"]["cycles_device"], device);
    }
    let original = std::fs::read(&config).unwrap();
    for apply in [true, false] {
        let refused = logical_call(
            options.clone(),
            "config.set",
            json!({"cycles_device":"HIP","persist":true,"apply_engine":apply}),
            None,
        )
        .unwrap_err();
        assert_eq!(refused.code, "INVALID_STATE", "{refused:?}");
        assert_eq!(std::fs::read(&config).unwrap(), original);
    }
    let current = logical_call(options.clone(), "session.info", json!({}), None).unwrap();
    assert!(current["gpu"]["worker_pid"].is_null());
    assert_eq!(current["gpu"]["cycles_device"], "AUTO");
    // The real renderer must answer a failed reservation, not disappear
    // mid-RPC. This never reaches GPU initialization, even on a GPU host.
    let err = logical_call(
        options.clone(),
        "session.ping",
        json!({"init_gpu":true}),
        None,
    )
    .unwrap_err();
    assert_eq!(err.code, "SESSION_CAPACITY", "{err:?}");
    assert_eq!(
        err.details.as_ref().and_then(|d| d["retryable"].as_bool()),
        Some(true)
    );
    let after = logical_call(options.clone(), "session.info", json!({}), None).unwrap();
    assert_eq!(after["pid"], info["pid"]);
    assert!(after["gpu"]["worker_pid"].is_null());
    assert_eq!(after["gpu"]["enabled"], true);
    assert_eq!(
        logical_call(options, "session.reset", json!({}), Some(KEY)).unwrap(),
        created
    );
    assert!(!pinned.requested());
}

#[allow(dead_code)]
fn daemon_bin() -> std::path::PathBuf {
    std::env::var_os("BAKU_TEST_DAEMON_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_DAEMON_BIN").filter(|v| !v.is_empty()))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_BIN_EXE_ba-daemon")))
}
