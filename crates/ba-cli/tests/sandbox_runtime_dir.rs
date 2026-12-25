//! In a sandbox the default runtime folder (~/.baku) may be read-only, or a deep BAKU_RUNTIME_DIR may
//! make a session's socket path too long for the platform. Both errors give the one hint that gets
//! out (BAKU_RUNTIME_DIR, ba_protocol::platform::RUNTIME_DIR_HINT) with their usual code; with a
//! short writable BAKU_RUNTIME_DIR the session starts unless the sandbox also denies socket bind.

#![cfg(unix)]

use ba_protocol::platform::RUNTIME_DIR_HINT;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

/// A temp folder of its own; Drop stops every daemon started in `runtime` and removes it.
struct Scratch {
    dir: PathBuf,
    runtime: Option<PathBuf>,
}

impl Scratch {
    fn new(tag: &str) -> Self {
        let mut root = std::env::temp_dir();
        // Leave room for the scratch name and socket on hosts with a deep TMPDIR.
        if root.as_os_str().len() > 50 {
            root = ba_test_support::test_root();
        }
        let dir = root.join(format!("ba-sbx-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self { dir, runtime: None }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if let Some(runtime) = &self.runtime {
            let _ = Command::new(ba_bin())
                .args(["daemon", "stop", "--all", "--kill"])
                .env("BAKU_RUNTIME_DIR", runtime)
                .output();
        }
        let _ = Command::new("chmod")
            .args(["-R", "u+w"])
            .arg(&self.dir)
            .status();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// `ba --session w-sbx session.ping` with `runtime` as BAKU_RUNTIME_DIR: its JSON reply or error.
fn ping(runtime: &Path, config: &Path) -> Value {
    let output = Command::new(ba_bin())
        .args(["--daemon", "--session", "w-sbx", "session.ping"])
        .env("BAKU_RUNTIME_DIR", runtime)
        .env("BAKU_GPU", "0")
        .env("BAKU_CONFIG", config)
        .output()
        .expect("run ba");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    text.lines()
        .find_map(|line| serde_json::from_str::<Value>(line).ok())
        .unwrap_or_else(|| panic!("no JSON from ba: {text}"))
}

fn assert_runtime_hint(reply: &Value) {
    let error = &reply["error"];
    assert_eq!(error["code"], "CONNECTION_ERROR", "{reply}");
    assert_eq!(error["fix_hint"], RUNTIME_DIR_HINT, "{reply}");
}

#[test]
fn an_unwritable_runtime_dir_names_the_way_out() {
    let s = Scratch::new("ro");
    let read_only = s.dir.join("home");
    std::fs::create_dir_all(&read_only).unwrap();
    assert!(
        Command::new("chmod")
            .arg("555")
            .arg(&read_only)
            .status()
            .unwrap()
            .success()
    );
    if std::fs::write(read_only.join("probe"), b"").is_ok() {
        eprintln!("skipped: this user can write a 0555 folder (root)");
        return;
    }
    let reply = ping(&read_only.join(".baku"), &s.dir.join("config.json"));
    assert_runtime_hint(&reply);
}

#[test]
fn a_runtime_dir_too_deep_for_a_socket_names_the_way_out() {
    let s = Scratch::new("deep");
    let deep = s
        .dir
        .join("d".repeat(40))
        .join("e".repeat(40))
        .join("f".repeat(40));
    let reply = ping(&deep, &s.dir.join("config.json"));
    assert_runtime_hint(&reply);
    assert!(
        reply["error"]["message"]
            .as_str()
            .unwrap()
            .contains("socket path"),
        "{reply}"
    );
}

#[test]
fn a_short_writable_runtime_dir_works() {
    let mut s = Scratch::new("ok");
    let runtime = s.dir.join("rt");
    s.runtime = Some(runtime.clone());
    let reply = ping(&runtime, &s.dir.join("config.json"));
    assert_eq!(reply["pong"], true, "{reply}");
}

/// Exercise the real boot log reader and CLI JSON mapping without requiring a particular
/// GPU, OS error number, or sandbox policy on the host.
fn failed_boot(stage: &str, log: &str) -> Value {
    use std::os::unix::fs::PermissionsExt;
    let s = Scratch::new(stage);
    let daemon = s.dir.join("ba-daemon");
    std::fs::write(
        &daemon,
        "#!/bin/sh\nprintf '%s\\n' \"$BOOT_LOG\" >&2\nexit 1\n",
    )
    .unwrap();
    std::fs::set_permissions(&daemon, std::fs::Permissions::from_mode(0o700)).unwrap();
    let output = Command::new(ba_bin())
        .args(["--session", "w-sbx", "daemon", "start"])
        .env_clear()
        .env("HOME", &s.dir)
        .env("BAKU_RUNTIME_DIR", s.dir.join("rt"))
        .env("BAKU_DAEMON_BIN", daemon)
        .env("BAKU_GPU", "1")
        .env("BOOT_LOG", log)
        .output()
        .unwrap();
    assert!(!output.status.success(), "{output:?}");
    let reply: Value =
        serde_json::from_slice(&output.stderr).unwrap_or_else(|_| panic!("{output:?}"));
    let error = &reply["error"];
    assert_eq!(error["code"], "CONNECTION_ERROR", "{reply}");
    assert_eq!(error["details"]["stage"], stage, "{reply}");
    assert!(error["details"]["pid"].is_number(), "{reply}");
    assert!(error["details"]["log_file"].is_string(), "{reply}");
    error.clone()
}

#[test]
fn denied_socket_bind_takes_precedence_over_an_earlier_metal_warning() {
    let error = failed_boot(
        "socket",
        "[ba-daemon] boot: blender\nNo Metal devices found\n[ba-daemon] boot: socket\ndaemon error: cannot bind /tmp/baku/sockets/w-sbx.sock: Operation not permitted (os error 1)",
    );
    let hint = error["fix_hint"].as_str().unwrap();
    assert!(
        hint.contains("Unix socket") && hint.contains("BAKU_RUNTIME_DIR=/tmp/baku"),
        "{error}"
    );
    assert!(hint.contains("sandbox") && !hint.contains("GPU"), "{error}");
    assert_eq!(error["details"]["cause"], "socket_bind_denied");
    assert!(
        error["message"]
            .as_str()
            .unwrap()
            .contains("Operation not permitted")
    );
}

#[test]
fn unavailable_metal_device_suggests_cpu_instead_of_moving_the_socket() {
    let error = failed_boot(
        "devices",
        "[ba-daemon] boot: devices\ndaemon error: No Metal devices found",
    );
    let hint = error["fix_hint"].as_str().unwrap();
    assert!(
        hint.contains("Metal") && hint.contains("BAKU_GPU=0"),
        "{error}"
    );
    assert!(!hint.contains("BAKU_RUNTIME_DIR"), "{error}");
    assert_eq!(error["details"]["cause"], "gpu_unavailable");
}

#[allow(dead_code)]
fn ba_bin() -> std::path::PathBuf {
    std::env::var_os("BAKU_TEST_BA_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_BIN").filter(|v| !v.is_empty()))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_BIN_EXE_ba")))
}
