//! Helpers shared by ba-daemon's integration tests: a short per-test folder and process checks,
//! so the tests run unchanged on Unix and Windows.
//!
//! The daemon's transport is a Unix-domain socket on both, whose path is limited to 107 bytes on
//! Linux and Windows and 103 on macOS. The system temp folder is therefore not used on Unix
//! (macOS's `$TMPDIR` alone is 53 bytes) and names stay short everywhere.

#![allow(dead_code)]

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Names the folders of the tests in this process; short, because a socket path is limited.
static NEXT: AtomicU64 = AtomicU64::new(0);

/// A fresh, empty folder for one test: `/tmp/ba-<tag>-<pid>-<n>` on Unix,
/// `%TEMP%\ba-<tag>-<pid>-<n>` on Windows.
pub fn root(tag: &str) -> PathBuf {
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let base = ba_test_support::test_root();
    let dir = base.join(format!("ba-{tag}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create the test's folder");
    dir
}

pub fn process_gone(pid: u32) -> bool {
    ba_test_support::process_gone(pid)
}

/// Wait up to `timeout` for `done`, sleeping between checks. Returns false on timeout.
pub fn wait_for(timeout: Duration, mut done: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + timeout;
    while !done() {
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    true
}

/// Driver process inspection is available on Linux and macOS. Other
/// platforms still check process separation and the GPU result itself.
pub fn assert_gpu_free(pid: u32) {
    match ba_test_support::gpu_devices_open(pid) {
        Ok(open) => assert!(open.is_empty(), "author {pid} opened GPU devices: {open:?}"),
        Err(e) if e.kind() == std::io::ErrorKind::Unsupported => {}
        Err(e) => panic!("inspect author {pid}: {e}"),
    }
}

/// Resolve the `ba-daemon` binary under test, honoring `BAKU_TEST_DAEMON_BIN`
/// and `BAKU_DAEMON_BIN` before falling back to Cargo's built binary.
pub fn daemon_bin() -> PathBuf {
    external_daemon_bin().unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_ba-daemon")))
}

/// Return an explicitly requested external `ba-daemon` binary, if set.
pub fn external_daemon_bin() -> Option<PathBuf> {
    std::env::var_os("BAKU_TEST_DAEMON_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_DAEMON_BIN").filter(|v| !v.is_empty()))
        .map(PathBuf::from)
}

/// When relocating a dynamic Blood binary (`src_bin` -> `dst_bin`), mirror its
/// sibling `../lib/libba_ffi.{so,dylib}` into `dst_bin`'s `../lib/` (and `lib/`
/// beside `dst_bin` for `$ORIGIN/lib` / `$ORIGIN/../lib` / `@executable_path/../lib`)
/// and preserve `../bindings/blood` if present.
pub fn copy_sibling_blood_runtime(src_bin: &std::path::Path, dst_bin: &std::path::Path) {
    let Ok(src_real) = std::fs::canonicalize(src_bin) else {
        return;
    };
    let Some(src_dir) = src_real.parent() else {
        return;
    };
    let Some(src_prefix) = src_dir.parent() else {
        return;
    };
    let Some(dst_dir) = dst_bin.parent() else {
        return;
    };
    let src_lib_dir = src_prefix.join("lib");
    let mut copied_any = false;
    for name in ["libba_ffi.so", "libba_ffi.dylib"] {
        let src_lib = src_lib_dir.join(name);
        if !src_lib.is_file() {
            continue;
        }
        copied_any = true;
        if let Some(dst_prefix) = dst_dir.parent() {
            let dst_lib_dir = dst_prefix.join("lib");
            std::fs::create_dir_all(&dst_lib_dir).expect("create relocated ../lib");
            let dst_lib = dst_lib_dir.join(name);
            if !dst_lib.exists() {
                std::fs::hard_link(&src_lib, &dst_lib)
                    .or_else(|_| std::fs::copy(&src_lib, &dst_lib).map(|_| ()))
                    .unwrap_or_else(|e| {
                        panic!("stage {} -> {}: {e}", src_lib.display(), dst_lib.display())
                    });
            }
        }
        let beside_lib = dst_dir.join("lib");
        if !beside_lib.exists() && beside_lib.symlink_metadata().is_err() {
            #[cfg(unix)]
            {
                if dst_dir.parent().is_some() {
                    let _ = std::os::unix::fs::symlink("../lib", &beside_lib);
                }
            }
            if !beside_lib.exists() {
                std::fs::create_dir_all(&beside_lib).expect("create relocated bin/lib");
                let dst_lib = beside_lib.join(name);
                std::fs::hard_link(&src_lib, &dst_lib)
                    .or_else(|_| std::fs::copy(&src_lib, &dst_lib).map(|_| ()))
                    .unwrap_or_else(|e| {
                        panic!("stage {} -> {}: {e}", src_lib.display(), dst_lib.display())
                    });
            }
        }
    }
    if copied_any {
        let src_bindings = src_prefix.join("bindings").join("blood");
        if src_bindings.is_dir()
            && let Some(dst_prefix) = dst_dir.parent()
        {
            let dst_bindings_parent = dst_prefix.join("bindings");
            let dst_bindings = dst_bindings_parent.join("blood");
            if !dst_bindings.exists() && dst_bindings.symlink_metadata().is_err() {
                std::fs::create_dir_all(&dst_bindings_parent).expect("create relocated bindings");
                #[cfg(unix)]
                {
                    let _ = std::os::unix::fs::symlink(&src_bindings, &dst_bindings);
                }
            }
        }
    }
}

struct ChildGuard(std::process::Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if matches!(self.0.try_wait(), Ok(None)) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}

/// Spawn an external `ba-daemon` matching `opts`, wait for `READY <socket>`,
/// run `scenario(child_pid)` on a helper thread, and assert a clean exit (0).
pub fn run_external_daemon(
    bin: &std::path::Path,
    opts: &ba_daemon::ServerOptions,
    scenario: impl FnOnce(u32) + Send + 'static,
) {
    use std::process::{Command, Stdio};

    let out_path = opts.runtime_root.join("daemon.out");
    let err_path = opts.runtime_root.join("daemon.err");
    let out_file = std::fs::File::create(&out_path).expect("create daemon stdout log");
    let err_file = std::fs::File::create(&err_path).expect("create daemon stderr log");

    let mut cmd = Command::new(bin);
    cmd.arg("--socket")
        .arg(&opts.socket_path)
        .arg("--session")
        .arg(&opts.session_id);
    if let Some(token) = &opts.token {
        cmd.arg("--token").arg(token);
    }
    if opts.gpu {
        cmd.arg("--gpu");
    } else {
        cmd.arg("--no-gpu");
    }
    if let Some(idle) = opts.idle_shutdown {
        cmd.arg("--idle-shutdown").arg(idle.as_secs().to_string());
    }
    if let Some(config) = &opts.config_path {
        cmd.arg("--config").arg(config);
    }
    cmd.arg("--max-jobs")
        .arg(opts.max_jobs_retained.to_string());
    if let Some(level) = &opts.log_level {
        cmd.arg("--log-level").arg(level);
    }
    cmd.env("BAKU_RUNTIME_DIR", &opts.runtime_root)
        .env_remove("BAKU_GPU")
        .env_remove("BA_INIT_GPU")
        .env_remove("BAKU_TOKEN")
        .env_remove("BAKU_CONFIG")
        .env_remove("BAKU_IDLE_SHUTDOWN_SECS")
        .stdin(Stdio::null())
        .stdout(Stdio::from(out_file))
        .stderr(Stdio::from(err_file));

    let child = cmd
        .spawn()
        .unwrap_or_else(|e| panic!("spawn {}: {e}", bin.display()));
    let pid = child.id();
    let mut guard = ChildGuard(child);

    let ready_line = format!("READY {}", opts.socket_path.display());
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        if let Some(status) = guard.0.try_wait().expect("poll daemon") {
            let stderr = std::fs::read_to_string(&err_path).unwrap_or_default();
            panic!(
                "daemon {} exited before READY with {status}: {stderr}",
                bin.display()
            );
        }
        let stdout = std::fs::read_to_string(&out_path).unwrap_or_default();
        if opts.socket_path.exists() && stdout.contains(&ready_line) {
            break;
        }
        if Instant::now() >= deadline {
            let stderr = std::fs::read_to_string(&err_path).unwrap_or_default();
            panic!(
                "daemon {} never printed {ready_line:?}; stdout={stdout:?} stderr={stderr:?}",
                bin.display()
            );
        }
        std::thread::sleep(Duration::from_millis(25));
    }

    let client_result = std::thread::spawn(move || scenario(pid)).join();
    client_result.expect("client scenario failed");

    let exit_wait = opts
        .idle_shutdown
        .unwrap_or(Duration::from_secs(15))
        .saturating_add(Duration::from_secs(15));
    let exit_deadline = Instant::now() + exit_wait;
    let status = loop {
        if let Some(status) = guard.0.try_wait().expect("wait daemon") {
            break status;
        }
        assert!(
            Instant::now() < exit_deadline,
            "daemon {} did not exit cleanly after shutdown",
            bin.display()
        );
        std::thread::sleep(Duration::from_millis(25));
    };
    assert!(
        status.success(),
        "daemon {} exited with {status}: {}",
        bin.display(),
        std::fs::read_to_string(&err_path).unwrap_or_default()
    );
}
