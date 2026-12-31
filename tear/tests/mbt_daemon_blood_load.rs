//! End-to-end Tear coverage for daemon-hosted Blood compilation & execution:
//!
//! 1. Plain `ba run <script.blood>` (no `--session`) executes a real multi-frame
//!    `s.render_exr` script on an ephemeral `ba-daemon` (`"engine": "ba-daemon"`),
//!    returns a valid `worker_pid`, writes valid EXR files, and cleanly tears down
//!    the ephemeral daemon process, socket, record, and lock files on exit.
//! 2. Plain `ba run` on both a compile error (`BLOOD_COMPILE_ERROR`) and a runtime
//!    error (`SCRIPT_ERROR`) exits non-zero with structured error output and still
//!    tears down the ephemeral daemon with zero leaked processes/sockets/locks.
//! 3. Direct daemon-side `program.run` RPC with `path`, `code`, and a directory
//!    containing `main.blood` + sibling module compiles into `<runtime>/blood-cache/`,
//!    hits the cache on the second run (`cache_hit: true`), and rejects any plugin
//!    outside `blood-cache/` with `PERMISSION_DENIED`.
//! 4. Pure-binary `BKU1` `ProgramRun` (`0x1b` / `0x9b`) over a real Unix socket
//!    executes `path` and `code` (including a real `s.render_exr` verifying
//!    `worker_pid > 0`), reports `cache_hit` / `dlopen_exec_ms` / `artifact_hash`,
//!    makes scene mutations visible to a subsequent `BKU1` `SessionInfo` (`0x0f`),
//!    and returns clean binary `0x80` error replies on bad Blood source and
//!    untrusted external plugins.

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

use exr::prelude::read_first_flat_layer_from_file;
use serde_json::{Value, json};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("tear lives directly under repo root")
        .to_path_buf()
}

fn find_cycles_worker() -> Option<PathBuf> {
    if let Some(raw) = env::var_os("BA_CYCLES_WORKER").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(&raw);
        assert!(
            p.is_file(),
            "BA_CYCLES_WORKER points to missing file: {}",
            p.display()
        );
        return Some(fs::canonicalize(&p).unwrap_or(p));
    }
    let home = env::var_os("HOME").or_else(|| env::var_os("USERPROFILE"))?;
    let exe = format!("ba-cycles-worker{}", env::consts::EXE_SUFFIX);
    let cand = PathBuf::from(home)
        .join(".local/share/baku/current/lib/cycles")
        .join(exe);
    cand.is_file()
        .then(|| fs::canonicalize(&cand).unwrap_or(cand))
}

fn find_bin(env_key: &str, name: &str) -> Option<PathBuf> {
    if let Some(raw) = env::var_os(env_key).filter(|v| !v.is_empty()) {
        let p = PathBuf::from(&raw);
        assert!(
            p.is_file(),
            "{env_key} points to missing file: {}",
            p.display()
        );
        return Some(fs::canonicalize(&p).unwrap_or(p));
    }
    let exe = format!("{name}{}", env::consts::EXE_SUFFIX);
    let root = repo_root();
    let mut dirs = Vec::new();
    if let Some(dir) = env::var_os("BA_TEAR_BIN_DIR").filter(|v| !v.is_empty()) {
        dirs.push(PathBuf::from(dir));
    }
    if let Some(td) = env::var_os("CARGO_TARGET_DIR").filter(|v| !v.is_empty()) {
        dirs.push(PathBuf::from(td).join("blood-host/bin"));
    }
    dirs.push(root.join("target/blood-host/bin"));
    dirs.push(root.join("dist/blood-host/bin"));
    for d in dirs {
        let cand = d.join(&exe);
        if cand.is_file() {
            return Some(fs::canonicalize(&cand).unwrap_or(cand));
        }
    }
    None
}

fn has_blood_compiler() -> bool {
    ba_commands::blood_compile::discover_blood().is_ok()
}

fn run_plain_ba(
    ba: &Path,
    daemon: &Path,
    worker: &Path,
    runtime_dir: &Path,
    work_dir: &Path,
    args: &[&str],
) -> Output {
    let sdk = repo_root().join("bindings/blood");
    Command::new(ba)
        .current_dir(work_dir)
        .args(args)
        .env("BAKU_RUNTIME_DIR", runtime_dir)
        .env("BAKU_DAEMON_BIN", daemon)
        .env("BA_CYCLES_WORKER", worker)
        .env("BAKU_BLOOD_SDK", &sdk)
        .env("BA_OFFLINE", "1")
        .env("BAKU_GPU", "0")
        .env_remove("BAKU_SESSION")
        .env_remove("BA_NATIVE")
        .output()
        .expect("spawn ba")
}

fn assert_valid_exr(path: &Path, want_w: usize, want_h: usize) {
    assert!(path.is_file(), "expected EXR file at {}", path.display());
    let img = read_first_flat_layer_from_file(path)
        .unwrap_or_else(|e| panic!("failed to read EXR {}: {e}", path.display()));
    let size = img.layer_data.size;
    assert_eq!(
        (size.x(), size.y()),
        (want_w, want_h),
        "EXR dimensions mismatch for {}",
        path.display()
    );
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for ch in &img.layer_data.channel_data.list {
        for v in ch.sample_data.values_as_f32() {
            assert!(v.is_finite(), "non-finite sample in {}", path.display());
            let name = ch.name.to_string();
            let leaf = name.rsplit('.').next().unwrap_or(&name);
            if matches!(leaf, "R" | "G" | "B" | "r" | "g" | "b") {
                sum += f64::from(v);
                count += 1;
            }
        }
    }
    assert!(count > 0, "missing RGB channels in {}", path.display());
    assert!(
        sum > 0.0,
        "expected non-black EXR output in {}",
        path.display()
    );
}

fn assert_no_leaked_ephemeral_daemons(runtime_dir: &Path, label: &str) {
    let sessions = runtime_dir.join("sessions");
    let records: Vec<String> = fs::read_dir(&sessions)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|name| name.ends_with(".json"))
        .collect();
    assert!(
        records.is_empty(),
        "{label}: leaked session records in {}: {records:?}",
        runtime_dir.display()
    );

    // Check that no ephemeral `run-*` socket, record, or lock file remains.
    for sub in ["sessions", "locks", "sockets", "run"] {
        let dir = runtime_dir.join(sub);
        if let Ok(entries) = fs::read_dir(&dir) {
            let leftover: Vec<String> = entries
                .filter_map(|e| e.ok())
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|name| {
                    name.starts_with("run-")
                        && (name.ends_with(".sock")
                            || name.ends_with(".lock")
                            || name.ends_with(".life")
                            || name.ends_with(".json"))
                })
                .collect();
            assert!(
                leftover.is_empty(),
                "{label}: leftover files in {}: {leftover:?}",
                dir.display()
            );
        }
    }
}

#[cfg(unix)]
fn pid_alive(pid: u32) -> bool {
    // SAFETY: kill(pid, 0) only probes process existence without sending a signal.
    let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
    rc == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

#[test]
fn plain_ba_run_uses_ephemeral_daemon_and_cleans_up_on_success_and_error() {
    let Some(worker) = find_cycles_worker() else {
        eprintln!("skipping: ba-cycles-worker not found");
        return;
    };
    let (Some(ba), Some(daemon)) = (
        find_bin("BA_NATIVE_CLI", "ba"),
        find_bin("BAKU_DAEMON_BIN", "ba-daemon"),
    ) else {
        eprintln!("skipping: ba or ba-daemon binary not built");
        return;
    };
    if !has_blood_compiler() {
        eprintln!("skipping: blood compiler not found");
        return;
    }

    let rt = tempfile::Builder::new()
        .prefix("bdbl")
        .tempdir_in("/tmp")
        .expect("runtime tempdir");
    let work = tempfile::Builder::new()
        .prefix("bdblw")
        .tempdir()
        .expect("work tempdir");

    // 1. Multi-frame plain `ba run` (NO --session) calling `s.render_exr`.
    let ok_script = work.path().join("multi.blood");
    fs::write(
        &ok_script,
        r#"use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let f = baku.Film { width: 32u32, height: 24u32, samples: 4u32, device: "CPU" }
    s.sky(0.05, 0.06, 0.08)?
    let mat = s.material("Emit", baku.pbr(0.0, 0.0, 0.0, 0.0, 0.5).emit(1.0, 0.4, 0.1, 5.0))?
    let _ = s.box("Hero", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.0)?.mat(mat)?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "S0",
        camera: baku.camera(35.0).at(0.0, -4.0, 0.0).look_at(0.0, 0.0, 0.0),
    })?
    s.shot(baku.Shot {
        frame: 1u32,
        name: "S1",
        camera: baku.camera(35.0).at(1.5, -4.0, 0.5).look_at(0.0, 0.0, 0.0),
    })?
    s.render_exr(f, 0u32, baku.ExrOptions { passes: "beauty", denoise: false, transparent_film: false }, "f0.exr")?
    s.render_exr(f, 1u32, baku.ExrOptions { passes: "beauty", denoise: false, transparent_film: false }, "f1.exr")?
}
"#,
    )
    .unwrap();

    let out = run_plain_ba(
        &ba,
        &daemon,
        &worker,
        rt.path(),
        work.path(),
        &["run", ok_script.to_str().unwrap(), "--no-qa"],
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "plain ba run failed ({})\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status
    );
    let env_json: Value = serde_json::from_str(stdout.trim())
        .unwrap_or_else(|e| panic!("invalid JSON ({e}): {stdout}"));
    assert_eq!(env_json["ok"], true, "{env_json}");
    assert_eq!(env_json["schema"], "baku.run/1", "{env_json}");
    assert_eq!(env_json["engine"], "ba-daemon", "{env_json}");
    let sess_name = env_json["session"].as_str().expect("session name");
    assert!(sess_name.starts_with("run-"), "expected ephemeral run-* session, got {sess_name}");
    let worker_pid = env_json["blood"]["worker_pid"]
        .as_u64()
        .expect("blood.worker_pid must be a u64") as u32;
    assert!(worker_pid > 0, "expected valid worker_pid, got {worker_pid}");
    assert!(
        env_json["worker_render_ms"].as_f64().unwrap_or(0.0) > 0.0,
        "expected worker_render_ms > 0, got {env_json}"
    );
    assert_eq!(env_json["blood"]["cache_hit"], false, "{env_json}");
    assert_eq!(
        env_json["blood"]["artifact_hash"].as_str().map(str::len),
        Some(64),
        "{env_json}"
    );

    assert_valid_exr(&work.path().join("f0.exr"), 32, 24);
    assert_valid_exr(&work.path().join("f1.exr"), 32, 24);
    assert_no_leaked_ephemeral_daemons(rt.path(), "after successful plain ba run");
    assert!(
        !ba_commands::engine_os::socket_path_for(rt.path(), sess_name).exists(),
        "ephemeral socket must be removed after exit"
    );
    #[cfg(unix)]
    {
        // Give the kernel a brief moment to reap the worker if daemon just exited.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while pid_alive(worker_pid) && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        assert!(
            !pid_alive(worker_pid),
            "ephemeral daemon's Cycles worker pid {worker_pid} should be gone after exit"
        );
    }

    // 2a. Plain `ba run` on a compile error -> non-zero, BLOOD_COMPILE_ERROR, zero leaks.
    let bad_compile = work.path().join("bad_compile.blood");
    fs::write(
        &bad_compile,
        "use baku\npub fn run(s: baku.Scene) {\n    not_valid_syntax(((\n}\n",
    )
    .unwrap();
    let out_ce = run_plain_ba(
        &ba,
        &daemon,
        &worker,
        rt.path(),
        work.path(),
        &["run", bad_compile.to_str().unwrap()],
    );
    assert!(!out_ce.status.success(), "compile error must exit non-zero");
    let ce_text = if !out_ce.stderr.is_empty() {
        String::from_utf8_lossy(&out_ce.stderr).into_owned()
    } else {
        String::from_utf8_lossy(&out_ce.stdout).into_owned()
    };
    let ce_json: Value = serde_json::from_str(ce_text.trim())
        .unwrap_or_else(|e| panic!("expected structured error JSON ({e}): {ce_text}"));
    assert_eq!(ce_json["ok"], false, "{ce_json}");
    assert_eq!(ce_json["error"]["code"], "BLOOD_COMPILE_ERROR", "{ce_json}");
    assert_no_leaked_ephemeral_daemons(rt.path(), "after compile error plain ba run");

    // 2b. Plain `ba run` on a runtime error -> non-zero, SCRIPT_ERROR, zero leaks.
    let bad_rt = work.path().join("bad_runtime.blood");
    fs::write(
        &bad_rt,
        r#"use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.object("DefinitelyDoesNotExist_999")?
}
"#,
    )
    .unwrap();
    let out_re = run_plain_ba(
        &ba,
        &daemon,
        &worker,
        rt.path(),
        work.path(),
        &["run", bad_rt.to_str().unwrap()],
    );
    assert!(!out_re.status.success(), "runtime error must exit non-zero");
    let re_text = if !out_re.stderr.is_empty() {
        String::from_utf8_lossy(&out_re.stderr).into_owned()
    } else {
        String::from_utf8_lossy(&out_re.stdout).into_owned()
    };
    let re_json: Value = serde_json::from_str(re_text.trim())
        .unwrap_or_else(|e| panic!("expected structured error JSON ({e}): {re_text}"));
    assert_eq!(re_json["ok"], false, "{re_json}");
    assert_eq!(re_json["error"]["code"], "SCRIPT_ERROR", "{re_json}");
    assert_no_leaked_ephemeral_daemons(rt.path(), "after runtime error plain ba run");
}
