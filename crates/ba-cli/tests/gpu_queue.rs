//! Both slots are held with the real supervisor API. A solver must queue
//! before touching wgpu, so this test never needs a graphics adapter.
#![cfg(unix)]

use ba_supervisor::gpu_slot;
use serde_json::Value;
use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};

#[test]
fn solver_and_external_command_share_the_render_queue() {
    let root = ba_test_support::test_root().join(format!("ba-gpu-cli-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let prefix = root.join("slot");
    let command = |session: &str| {
        let mut cmd = Command::new(ba_bin());
        cmd.args(["--session", session])
            .env("BAKU_CONFIG", root.join("config.json"))
            .env("BAKU_GPU_SLOT_PREFIX", &prefix)
            .env("BAKU_GPU_SLOTS", "2")
            .env("BAKU_GPU_MIN_FREE_MIB", "0")
            .env_remove("BA_GPU_SLOT_HELD")
            .stderr(Stdio::piped())
            .stdout(Stdio::piped());
        cmd
    };
    let queued = |session: &str, args: &[&str]| {
        let mut child = command(session).args(args).spawn().unwrap();
        let mut line = String::new();
        BufReader::new(child.stderr.as_mut().unwrap())
            .read_line(&mut line)
            .unwrap();
        let wait: Value = serde_json::from_str(&line).unwrap_or_else(|_| panic!("{line}"));
        assert_eq!(wait["stage"], "gpu_wait");
        child
    };
    let first = gpu_slot::try_acquire_as(&prefix, 2, Some("render-a"), None)
        .unwrap()
        .unwrap();
    let second = gpu_slot::try_acquire_as(&prefix, 2, Some("render-b"), None)
        .unwrap()
        .unwrap();
    let mut solver = queued("solver", &["fluid", "solve", "--frames", "1"]);
    let external = queued(
        "inference",
        &[
            "gpu",
            "run",
            "--",
            "sh",
            "-c",
            r#"test -f "$BA_GPU_SLOT_HELD" && echo "$1" && exit 23"#,
            "sh",
            "--session",
        ],
    );
    let status = command("watch").args(["gpu", "status"]).output().unwrap();
    let report: Value = serde_json::from_slice(&status.stdout).unwrap();
    assert_eq!(report["slots"][0]["holder"]["session"], "render-a");
    assert_eq!(report["slots"][1]["holder"]["session"], "render-b");
    assert_eq!(report["queue"][0]["session"], "solver");
    assert_eq!(report["queue"][1]["session"], "inference");
    solver.kill().unwrap();
    solver.wait().unwrap();
    drop(first);
    let done = external.wait_with_output().unwrap();
    assert_eq!(done.status.code(), Some(23));
    assert_eq!(done.stdout, b"--session\n");
    assert!(gpu_slot::queue_holders(&prefix).unwrap().is_empty());
    drop(second);
    assert!(
        gpu_slot::slot_states(&prefix, 2)
            .iter()
            .all(|slot| !slot.taken)
    );
    std::fs::remove_dir_all(root).unwrap();
}

/// Physics solved inside the CLI process takes a machine slot like a render does, and a
/// script without physics takes none.
#[test]
fn in_process_solves_queue_before_touching_the_gpu() {
    let root = ba_test_support::test_root().join(format!("ba-gpu-solve-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let prefix = root.join("slot");
    let command = |session: &str| {
        let mut cmd = Command::new(ba_bin());
        cmd.args(["--session", session])
            .env("BAKU_CONFIG", root.join("config.json"))
            .env("BAKU_RUNTIME_DIR", root.join("runtime"))
            .env("BAKU_DAEMON_BIN", root.join("no-daemon"))
            .env("BAKU_GPU_SLOT_PREFIX", &prefix)
            .env("BAKU_GPU_SLOTS", "1")
            .env("BAKU_GPU_MIN_FREE_MIB", "0")
            .env_remove("BA_GPU_SLOT_HELD")
            .env_remove("BA_NATIVE")
            .env_remove("BA_DAEMON")
            .stderr(Stdio::piped())
            .stdout(Stdio::piped());
        cmd
    };
    let render = gpu_slot::try_acquire_as(&prefix, 1, Some("render"), None)
        .unwrap()
        .unwrap();
    // Modeling needs no GPU: it finishes while the only slot is taken.
    let modeled = command("rigid")
        .args(["script", "--code", r#"ba.shape.box(0.1).z0(0.6).put("Drop");"#])
        .output()
        .unwrap();
    assert!(
        modeled.status.success() && modeled.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&modeled.stderr)
    );
    let queued = |session: &str, code: &str| {
        let mut child = command(session)
            .args(["script", "--code", code])
            .spawn()
            .unwrap();
        let mut line = String::new();
        BufReader::new(child.stderr.as_mut().unwrap())
            .read_line(&mut line)
            .unwrap();
        let wait: Value = serde_json::from_str(&line).unwrap_or_else(|_| panic!("{line}"));
        assert_eq!(wait["stage"], "gpu_wait", "{wait}");
        assert_eq!(wait["session"], session);
        child
    };
    let cloth = queued(
        "cloth",
        r#"const {plane, cloth} = ba.shape; plane(0.4, 0.4, {segs: 12}).z0(0.24).put("Drape");
           return cloth("Drape", {preset: "linen", frames: 2});"#,
    );
    let rigid = queued(
        "rigid",
        r#"return ba.shape.rigid([{name: "Drop", mass: 1}], {frames: 2, floorZ: 0});"#,
    );
    let status = command("watch").args(["gpu", "status"]).output().unwrap();
    let report: Value = serde_json::from_slice(&status.stdout).unwrap();
    assert_eq!(report["slots"][0]["holder"]["session"], "render");
    assert_eq!(report["queue"][0]["session"], "cloth");
    assert_eq!(report["queue"][1]["session"], "rigid");
    drop(render);
    // Each solve ran once it had the slot. Without a graphics adapter it then says so.
    for solve in [cloth, rigid] {
        let done = solve.wait_with_output().unwrap();
        let stderr = String::from_utf8_lossy(&done.stderr);
        assert!(
            done.status.success() || stderr.contains("wgpu adapter"),
            "{stderr}"
        );
        if done.status.success() {
            let result: Value = serde_json::from_slice(&done.stdout).unwrap();
            assert!(
                result["result"]["engine"]
                    .as_str()
                    .is_some_and(|engine| engine.ends_with("-gpu")),
                "{result}"
            );
        }
    }
    assert!(gpu_slot::queue_holders(&prefix).unwrap().is_empty());
    assert!(
        gpu_slot::slot_states(&prefix, 1)
            .iter()
            .all(|slot| !slot.taken)
    );
    std::fs::remove_dir_all(root).unwrap();
}

#[allow(dead_code)]
fn ba_bin() -> std::path::PathBuf {
    std::env::var_os("BAKU_TEST_BA_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_BIN").filter(|v| !v.is_empty()))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_BIN_EXE_ba")))
}
