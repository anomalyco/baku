//! A daemon whose environment still has blender-agent's `BLENDER_AGENT_*` variables says once,
//! at startup, that they are ignored and what they are called now (`BAKU_*`); nothing reads them.

use std::process::Command;

fn daemon_stderr(env: &[(&str, &str)]) -> String {
    let mut command = Command::new(daemon_bin());
    command.arg("--no-such-flag").env_remove("BAKU_GPU");
    // Only the variables a case sets, whatever the test's own environment has.
    for (name, _) in std::env::vars_os() {
        if name.to_string_lossy().starts_with("BLENDER_AGENT_") {
            command.env_remove(name);
        }
    }
    for (name, value) in env {
        command.env(name, value);
    }
    let output = command.output().expect("run ba-daemon");
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn old_variables_are_named_once_with_their_new_names() {
    let stderr = daemon_stderr(&[
        ("BLENDER_AGENT_GPU", "1"),
        ("BLENDER_AGENT_CACHE_DIR", "/tmp/x"),
    ]);
    let notices: Vec<&str> = stderr.lines().filter(|l| l.contains("ignored")).collect();
    assert_eq!(
        notices,
        vec![
            "[ba-daemon] warning: ignored BLENDER_AGENT_CACHE_DIR, BLENDER_AGENT_GPU: renamed to \
             BAKU_CACHE_DIR, BAKU_GPU"
        ],
        "{stderr}"
    );
}

#[test]
fn without_old_variables_nothing_is_said() {
    let stderr = daemon_stderr(&[]);
    assert!(!stderr.contains("ignored"), "{stderr}");
    assert!(stderr.contains("unknown argument"), "{stderr}");
}

#[allow(dead_code)]
fn daemon_bin() -> std::path::PathBuf {
    std::env::var_os("BAKU_TEST_DAEMON_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_DAEMON_BIN").filter(|v| !v.is_empty()))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_BIN_EXE_ba-daemon")))
}
