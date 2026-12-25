//! Regression tests for dead-PID scratch cleanup, actionable daemon socket-close diagnostics,
//! and the single macOS Metal cold-kernel notice.

use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    thread,
    time::{Duration, Instant},
};

fn dead_pid() -> u32 {
    let mut child = Command::new("sh")
        .arg("-c")
        .arg("exit 0")
        .spawn()
        .expect("spawn short-lived child");
    let pid = child.id();
    let status = child.wait().expect("wait child");
    assert!(status.success());
    pid
}

fn ba_bin() -> PathBuf {
    std::env::var_os("BAKU_TEST_BA_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_BIN").filter(|v| !v.is_empty()))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_ba")))
}

fn find_daemon_beside_ba() -> Option<PathBuf> {
    if let Some(bin) = std::env::var_os("BAKU_TEST_DAEMON_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_DAEMON_BIN").filter(|v| !v.is_empty()))
        .map(PathBuf::from)
    {
        return bin.is_file().then_some(bin);
    }
    let ba = ba_bin();
    let name = format!("ba-daemon{}", std::env::consts::EXE_SUFFIX);
    let dir = ba.parent()?;
    [dir.join(&name), dir.parent()?.join(&name)]
        .into_iter()
        .find(|candidate| candidate.is_file())
}

fn until(mut ready: impl FnMut() -> bool, message: &str) {
    let start = Instant::now();
    while !ready() {
        assert!(start.elapsed() < Duration::from_secs(10), "timeout: {message}");
        thread::sleep(Duration::from_millis(25));
    }
}

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display())))
        .unwrap()
}

#[test]
fn pid_is_alive_distinguishes_live_and_dead_processes() {
    assert!(ba_supervisor::liveness::pid_is_alive(std::process::id()));
    assert!(!ba_supervisor::liveness::pid_is_alive(0));
    let dead = dead_pid();
    assert!(!ba_supervisor::liveness::pid_is_alive(dead), "pid {dead}");
}

#[cfg(target_os = "linux")]
#[test]
fn pid_is_alive_reports_an_unreaped_zombie_as_dead() {
    let mut child = Command::new("sh")
        .arg("-c")
        .arg("exit 0")
        .spawn()
        .unwrap();
    let pid = child.id();
    until(
        || {
            fs::read_to_string(format!("/proc/{pid}/stat"))
                .ok()
                .and_then(|stat| stat.rsplit_once(')').map(|(_, rest)| rest.trim_start().starts_with('Z')))
                .unwrap_or(false)
        },
        "child becomes zombie",
    );
    assert!(!ba_supervisor::liveness::pid_is_alive(pid));
    child.wait().unwrap();
}

#[test]
fn prune_stale_scratch_dirs_removes_only_dead_owned_dirs() {
    let tmp = tempfile::tempdir().unwrap();
    let runtime = tmp.path().join("rt");
    let scratch = runtime.join("scratch");
    fs::create_dir_all(&scratch).unwrap();

    let me = std::process::id();
    let own = scratch.join(format!("film-{me}"));
    fs::create_dir_all(&own).unwrap();
    fs::write(own.join("keep.bin"), b"x").unwrap();

    let dead = dead_pid();
    let stale = scratch.join(format!("film-{dead}"));
    fs::create_dir_all(&stale).unwrap();
    fs::write(stale.join("snap.blend"), b"old").unwrap();

    let unrelated = scratch.join("not-a-scratch");
    fs::create_dir_all(&unrelated).unwrap();

    let mut live = Command::new("sh")
        .arg("-c")
        .arg("sleep 30")
        .spawn()
        .unwrap();
    let live_pid = live.id();
    let live_dir = scratch.join(format!("film-{live_pid}"));
    fs::create_dir_all(&live_dir).unwrap();

    ba_supervisor::liveness::prune_stale_scratch_dirs(&runtime);
    assert!(!stale.exists(), "dead pid scratch dir must be removed");
    assert!(own.exists(), "current process scratch dir must stay");
    assert!(live_dir.exists(), "live pid scratch dir must stay");
    assert!(unrelated.exists(), "unrelated dirs are never touched");

    // A live life-lock holder of another pid protects the session's scratch.
    let lock_path = ba_supervisor::life_lock_path(&runtime, "held");
    let life = ba_supervisor::LifeLock::acquire(&lock_path).unwrap();
    let held_stale = scratch.join(format!("held-{dead}"));
    fs::create_dir_all(&held_stale).unwrap();
    ba_supervisor::liveness::prune_stale_scratch_dirs(&runtime);
    assert!(
        held_stale.exists(),
        "live lock holder of another pid must protect scratch"
    );
    drop(life);
    ba_supervisor::liveness::prune_stale_scratch_dirs(&runtime);
    assert!(
        !held_stale.exists(),
        "scratch cleanup resumes once the holder is gone"
    );

    let _ = live.kill();
    let _ = live.wait();
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn prune_keeps_crash_recovery_scratch_for_recorded_sessions() {
    let tmp = tempfile::tempdir().unwrap();
    let runtime = tmp.path().join("rt");
    let scratch = runtime.join("scratch");
    let sessions = runtime.join("sessions");
    fs::create_dir_all(&scratch).unwrap();
    fs::create_dir_all(&sessions).unwrap();
    let dead = dead_pid();
    let recoverable = scratch.join(format!("film-{dead}"));
    fs::create_dir_all(&recoverable).unwrap();
    fs::write(recoverable.join("snap-0001.blend"), b"snapshot").unwrap();
    fs::write(sessions.join("film.json"), b"{}").unwrap();
    let orphan = scratch.join(format!("other-{dead}"));
    fs::create_dir_all(&orphan).unwrap();

    ba_supervisor::liveness::prune_stale_scratch_dirs(&runtime);
    assert!(recoverable.exists(), "recorded session scratch is for recovery");
    assert!(!orphan.exists(), "unrecorded dead scratch is pruned");

    let _ = fs::remove_file(sessions.join("film.json"));
    ba_supervisor::liveness::prune_stale_scratch_dirs(&runtime);
    assert!(!recoverable.exists());
}

#[test]
fn cli_startup_prunes_stale_scratch_dirs() {
    let tmp = tempfile::tempdir().unwrap();
    let runtime = tmp.path().join("rt");
    let scratch = runtime.join("scratch");
    fs::create_dir_all(&scratch).unwrap();
    let dead = dead_pid();
    let stale = scratch.join(format!("ghost-{dead}"));
    fs::create_dir_all(&stale).unwrap();
    let own = scratch.join(format!("ghost-{}", std::process::id()));
    fs::create_dir_all(&own).unwrap();

    let output = Command::new(ba_bin())
        .arg("--help")
        .env_remove("BA_NATIVE")
        .env_remove("BAKU_SOCKET")
        .env("HOME", tmp.path())
        .env("BAKU_RUNTIME_DIR", &runtime)
        .env("BAKU_GPU", "0")
        .output()
        .unwrap();
    assert!(output.status.success());
    assert!(!stale.exists(), "CLI startup must prune dead scratch dirs");
    assert!(own.exists());
}

#[test]
fn daemon_writes_health_diag_and_clean_or_killed_exit_records() {
    let Some(daemon) = find_daemon_beside_ba() else {
        eprintln!("skipping: ba-daemon binary not built beside ba");
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let runtime = tmp.path().join("rt");
    fs::create_dir_all(&runtime).unwrap();
    let config_path = tmp.path().join("config.json");
    fs::write(
        &config_path,
        r#"{"gpu":false,"tasks":false,"farm":false}"#,
    )
    .unwrap();
    let config = ba_protocol::BaConfig {
        gpu: ba_protocol::GpuMode::Off,
        tasks: false,
        farm: false,
        ..Default::default()
    };

    // Daemon startup also prunes stale scratch dirs.
    let scratch = runtime.join("scratch");
    fs::create_dir_all(&scratch).unwrap();
    let dead = dead_pid();
    let stale = scratch.join(format!("ghost-{dead}"));
    fs::create_dir_all(&stale).unwrap();

    let mut manager =
        ba_supervisor::SessionManager::try_new(Some(runtime.clone()), config.clone()).unwrap();
    manager.set_daemon_program(&daemon);
    manager.daemon = manager
        .daemon
        .env("BAKU_CONFIG", &config_path)
        .env("BAKU_GPU", "0");
    let status = manager.start("diag").unwrap();
    let pid = status.pid.expect("daemon pid");
    assert!(!stale.exists(), "daemon startup must prune dead scratch dirs");

    let logs = runtime.join("logs");
    let diag_path = logs.join("diag.diag.json");
    until(|| diag_path.is_file(), "diag breadcrumb written");
    let diag = read_json(&diag_path);
    assert_eq!(diag["pid"], json!(pid), "{diag}");
    assert_eq!(diag["clean_exit"], false, "{diag}");
    assert!(diag["last_rss_bytes"].as_u64().unwrap() > 0, "{diag}");
    assert!(
        diag["peak_rss_bytes"].as_u64().unwrap() >= diag["last_rss_bytes"].as_u64().unwrap(),
        "{diag}"
    );

    // SIGKILL the daemon while the supervisor's wait thread is alive: it records the signal.
    let killed = ba_supervisor::signal(
        &ba_supervisor::life_lock_path(&runtime, "diag"),
        ba_supervisor::liveness::KILL,
    )
    .unwrap();
    assert!(matches!(killed, ba_supervisor::Signalled::Sent(_)));
    let exit_path = logs.join("diag.exit.json");
    until(|| exit_path.is_file(), "killed daemon exit record written");
    let exit = read_json(&exit_path);
    assert_eq!(exit["pid"], json!(pid), "{exit}");
    assert!(exit["code"].is_null(), "{exit}");
    assert_eq!(exit["signal"], json!(9), "{exit}");
    assert_eq!(exit["oom_hint"], true, "{exit}");
    assert_eq!(read_json(&diag_path)["clean_exit"], false);
    drop(manager);

    // A clean session.shutdown writes clean_exit=true and exit code 0.
    let mut manager =
        ba_supervisor::SessionManager::try_new(Some(runtime.clone()), config).unwrap();
    manager.set_daemon_program(&daemon);
    manager.daemon = manager
        .daemon
        .env("BAKU_CONFIG", &config_path)
        .env("BAKU_GPU", "0");
    let clean_status = manager.start("clean").unwrap();
    let clean_pid = clean_status.pid.expect("clean daemon pid");
    let clean_diag = logs.join("clean.diag.json");
    until(|| clean_diag.is_file(), "clean diag written");
    let outcome = manager.stop_with("clean", false).unwrap();
    assert!(outcome.stopped, "{outcome:?}");
    until(
        || read_json(&clean_diag)["clean_exit"] == true,
        "clean shutdown marks clean_exit",
    );
    let diag = read_json(&clean_diag);
    assert_eq!(diag["pid"], json!(clean_pid), "{diag}");
    assert_eq!(diag["clean_exit"], true, "{diag}");
    let clean_exit = logs.join("clean.exit.json");
    until(|| clean_exit.is_file(), "clean exit record written");
    let exit = read_json(&clean_exit);
    assert_eq!(exit["pid"], json!(clean_pid), "{exit}");
    assert_eq!(exit["code"], json!(0), "{exit}");
    assert!(exit["signal"].is_null(), "{exit}");
    assert_eq!(exit["oom_hint"], false, "{exit}");
}

#[cfg(unix)]
fn fake_socket_no_reply(command: &str) -> Value {
    use std::io::Read;
    use std::os::unix::net::UnixListener;

    let tmp = tempfile::tempdir().unwrap();
    let runtime = tmp.path().join("rt");
    let logs = runtime.join("logs");
    let sockets = runtime.join("sockets");
    fs::create_dir_all(&logs).unwrap();
    fs::create_dir_all(&sockets).unwrap();
    let socket = sockets.join("diagtest.sock");
    let listener = UnixListener::bind(&socket).unwrap();
    let server = thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut len = [0u8; 4];
            if stream.read_exact(&mut len).is_ok() {
                let mut body = vec![0u8; u32::from_be_bytes(len) as usize];
                let _ = stream.read_exact(&mut body);
            }
            // Drop without writing a response.
        }
    });

    let session = "diagtest";
    let last_rss = 4_080_218_931u64; // 3.8 GiB
    let peak_rss = 5_368_709_120u64; // 5.0 GiB
    fs::write(
        logs.join(format!("{session}.diag.json")),
        serde_json::to_vec(&json!({
            "pid": 4242,
            "last_rss_bytes": last_rss,
            "peak_rss_bytes": peak_rss,
            "clean_exit": false
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        logs.join(format!("{session}.exit.json")),
        serde_json::to_vec(&json!({
            "pid": 4242,
            "code": null,
            "signal": 9,
            "oom_hint": true
        }))
        .unwrap(),
    )
    .unwrap();
    let log_path = logs.join(format!("{session}.log"));
    fs::write(
        &log_path,
        "startup line
crash context line
last line before kill
",
    )
    .unwrap();

    let output = Command::new(ba_bin())
        .args([
            "--socket",
            socket.to_str().unwrap(),
            "--session",
            session,
            command,
        ])
        .env_remove("BA_NATIVE")
        .env_remove("BAKU_TOKEN")
        .env("HOME", tmp.path())
        .env("BAKU_RUNTIME_DIR", &runtime)
        .env("BAKU_GPU", "0")
        .output()
        .unwrap();
    server.join().unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    let reply: Value = stderr
        .lines()
        .rev()
        .find_map(|line| serde_json::from_str(line.trim()).ok())
        .unwrap_or_else(|| panic!("no JSON error: {stderr}"));
    let error = &reply["error"];
    assert_eq!(error["code"], "CONNECTION_ERROR", "{reply}");
    let message = error["message"].as_str().unwrap_or_default();
    assert!(
        message.contains("daemon closed the socket before responding"),
        "{message}"
    );
    assert!(message.contains("SIGKILL") && message.contains("likely OOM"), "{message}");
    assert!(message.contains("last RSS 3.8 GiB"), "{message}");
    assert!(message.contains(&log_path.display().to_string()), "{message}");
    let details = &error["details"];
    assert_eq!(details["pid"], json!(4242), "{details}");
    assert_eq!(details["last_rss_bytes"], json!(last_rss), "{details}");
    assert_eq!(details["peak_rss_bytes"], json!(peak_rss), "{details}");
    assert!(details["exit_code"].is_null(), "{details}");
    assert_eq!(details["signal"], json!(9), "{details}");
    assert_eq!(details["oom_suspected"], true, "{details}");
    assert_eq!(details["retried"], false, "{details}");
    assert!(
        details["log_tail"]
            .as_str()
            .unwrap_or_default()
            .contains("crash context line"),
        "{details}"
    );
    assert_eq!(
        details["log_path"],
        json!(log_path.display().to_string()),
        "{details}"
    );
    reply
}

#[cfg(unix)]
#[test]
fn no_reply_adds_actionable_diagnostics_for_mutating_and_read_only_commands() {
    let reset = fake_socket_no_reply("session.reset");
    assert_eq!(reset["error"]["details"]["command"], "session.reset");
    assert!(
        reset["error"]["fix_hint"]
            .as_str()
            .unwrap_or_default()
            .contains("mutating command")
    );
    let info = fake_socket_no_reply("session.info");
    assert_eq!(info["error"]["details"]["command"], "session.info");
}

#[test]
fn metal_kernel_compile_notice_triggers_once_and_dedupes() {
    use ba_commands::handlers::render::{
        METAL_KERNEL_COMPILE_NOTICE, MetalKernelNotice, is_metal_kernel_compile_status,
        metal_kernels_compiled_in,
    };

    let status = "Fra:1 Render kernels loaded (may take a few minutes the first time)";
    assert!(is_metal_kernel_compile_status(status));
    assert!(!is_metal_kernel_compile_status("Fra:1 Saved: frame.png"));
    assert!(METAL_KERNEL_COMPILE_NOTICE.starts_with("[baku] Compiling Cycles Metal kernels"));
    assert!(METAL_KERNEL_COMPILE_NOTICE.contains("cached afterwards"));

    let notice = MetalKernelNotice::new();
    assert!(!notice.is_emitted());
    assert_eq!(notice.observe("unrelated progress"), None);
    assert!(!notice.is_emitted());
    assert_eq!(notice.observe(status), Some(METAL_KERNEL_COMPILE_NOTICE));
    assert!(notice.is_emitted());
    assert_eq!(notice.observe(status), None);
    assert_eq!(notice.observe(status), None);
    assert_eq!(notice.trigger(), None);

    let proactive = MetalKernelNotice::new();
    assert_eq!(proactive.trigger(), Some(METAL_KERNEL_COMPILE_NOTICE));
    assert_eq!(proactive.trigger(), None);

    let tmp = tempfile::tempdir().unwrap();
    let cache = tmp.path();
    assert!(!metal_kernels_compiled_in(cache));
    let generic = cache.join("cycles/kernels/Apple_M4/integrator/PSO_GENERIC");
    fs::create_dir_all(&generic).unwrap();
    assert!(!metal_kernels_compiled_in(cache), "empty PSO dir is cold");
    fs::write(
        generic.join("0123456789abcdef0123456789abcdef.bin"),
        b"MTLBinaryArchive",
    )
    .unwrap();
    assert!(metal_kernels_compiled_in(cache));
}
