//! In-process Rust Blender daemon (RS-15).
//!
//! One `ba-daemon` process owns one in-process Blender 5.3 context (initialised on
//! the main thread), serves many local-socket clients, and executes commands through
//! a single main-thread actor. Long work runs as background jobs in a FIFO
//! queue with live per-frame progress and cancellation.
//!
//! # Integration contract
//!
//! * **Spawn** (RS-14 supervisor, RS-16 CLI):
//!   ```text
//!   ba-daemon --socket PATH --session NAME [--token T] [--gpu] [--idle-shutdown SECS]
//!             [--config PATH] [--max-jobs N]
//!   ```
//!   Prints `READY <socket>` once the CPU author is initialised
//!   and the socket is bound (before serving). On Unix the socket directory is created 0700 and
//!   the socket is 0600; on Windows the socket inherits the per-user runtime folder's ACL and the
//!   session token is the authorization check.
//! * **Wire format** (ba-protocol): 4-byte big-endian length + JSON `Request` /
//!   `Response` / `ProgressEvent` frames over one local stream connection
//!   (`ba_protocol::transport`: AF_UNIX on Unix and Windows).
//! * **Auth**: when `--token` (or `BAKU_TOKEN`) is set, every request must carry
//!   the same `token`; otherwise it gets `AUTH_ERROR`.
//! * **Background jobs**: any command's params may add
//!   `{"background": true, "job_name": "..."}`.
//!   The daemon strips those keys, answers `{"job_id": ..., "state": "queued"}`
//!   immediately, and runs the command later on the actor.
//! * **Progress streaming** (RS-16 CLI, RS-17 MCP): `job.wait` with
//!   `"stream_progress": true` first writes retained + live `ProgressEvent` frames
//!   for that job, then the final `Response`. Events carry `job_id` and no `ok` field;
//!   read frames until one has `ok`.
//! * **job.list / job.status / job.cancel** are answered from the thread-safe queue,
//!   never through the actor, so they work while a render is in flight.
//! * **GPU policy**: `--gpu` permits isolated GPU workers. The author always starts
//!   without a graphics context or Cycles compute device unless explicitly started with
//!   `--in-process-gpu`. A render, bake or
//!   `session.ping` with `init_gpu:true` lazily starts a separate renderer.
//!
//! `daemon.selftest` is an internal, spec-less diagnostic job (submit with
//! `"background": true`): it sleeps in steps, publishes progress and honours
//! cancellation, which lets queue/progress/cancel be tested without a GPU.
//! * **Idle shutdown**: with `idle_shutdown_secs > 0` (config, or
//!   `--idle-shutdown`), no client connections and no queued/running jobs, the
//!   actor returns, the engine is dropped (`ba_shutdown`) releasing VRAM, and the
//!   socket file disappears. `--idle-shutdown 0` disables it.
//! * **Unclaimed eager starts**: `BAKU_UNCLAIMED` (`1`, or a number of seconds;
//!   see [`unclaimed_lease_from_env`]) marks a daemon started on spec for a caller that
//!   has not used it yet. Its first authenticated *operation* claims it; liveness probes
//!   (`session.ping`, `job.*`, `config.get`) do not, and `session.ping` reports
//!   `unclaimed` and `lease_expires_in_s`. If none arrives within the lease (90 s by
//!   default) the daemon exits like an idle one. A claimed session, and any queued or running
//!   job, is never ended by the lease; a caller's EOF only closes its connection, never a
//!   session (closing a session it started is the client's decision, DESIGN §2 EOF row).
//! * **Scene-replacing commands**: a top-level `session.open`/`session.reset`, sent or
//!   `background: true`, is refused unrun with `INVALID_STATE` (`details.reason` =
//!   `SESSION_BUSY`) while a job is queued or running: it is never delayed behind that job
//!   and never wipes the scene the job built.
//!
//! All handlers run on the main thread; job control and progress are the only
//! cross-thread surface.

mod actor;
pub mod engine_ops;
#[cfg(feature = "farm")]
pub mod farm;
mod jobs;
mod observe;
pub mod renderer;
mod server;

use ba_commands::NativeEngine;
use ba_commands::handlers::config;
use ba_protocol::transport;
use ba_supervisor::boot::{self, Stage};
use server::{ActorMsg, Shared};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::Duration;

pub use jobs::{
    CancelInfo, DaemonBackend, JobKind, JobOutcome, JobQueue, JobRecord, JobState, NewJob,
};

/// Daemon startup options (all CLI flags map onto this).
#[derive(Debug, Clone)]
pub struct ServerOptions {
    pub socket_path: PathBuf,
    pub session_id: String,
    pub token: Option<String>,
    /// Permit GPU rendering in an isolated worker. Default: CPU-only.
    pub gpu: bool,
    /// Overrides `config.idle_shutdown_secs`; `Some(Duration::ZERO)` disables idle shutdown.
    pub idle_shutdown: Option<Duration>,
    /// Config file to load/persist instead of the user default.
    pub config_path: Option<PathBuf>,
    /// Finished jobs kept for `job.list` / `job.status` before trimming.
    pub max_jobs_retained: usize,
    /// The runtime folder holding the session's life lock and record
    /// (`ba_supervisor::resolve_runtime_root`: BAKU_RUNTIME_DIR, else ~/.baku).
    pub runtime_root: PathBuf,
    /// Optional log level override applied before the config file is loaded.
    pub log_level: Option<String>,
}

impl Default for ServerOptions {
    fn default() -> Self {
        Self {
            socket_path: ba_supervisor::socket_path_for(
                &ba_supervisor::resolve_runtime_root(None),
                "default",
            ),
            session_id: "default".to_string(),
            token: None,
            gpu: false,
            idle_shutdown: None,
            config_path: None,
            max_jobs_retained: 256,
            log_level: None,
            runtime_root: ba_supervisor::resolve_runtime_root(None),
        }
    }
}

/// A runtime-folder operation that failed - the folder isn't writable, as in a sandbox - with the
/// way out.
pub(crate) fn runtime_dir_error(op: &str, path: &Path, error: impl std::fmt::Display) -> String {
    format!(
        "cannot {op} {}: {error}. {}",
        path.display(),
        ba_protocol::platform::RUNTIME_DIR_HINT
    )
}

fn socket_bind_error(path: &Path, error: std::io::Error) -> String {
    let message = format!("cannot bind {}: {error}", path.display());
    if error.kind() == std::io::ErrorKind::PermissionDenied {
        format!("{message}. {}", boot::SOCKET_BIND_DENIED_HINT)
    } else {
        message
    }
}

/// Bind the session's socket. The caller holds the session's life lock, which makes it the owner
/// of the path: whatever a gone daemon left there is removed. On Unix the socket and its folder
/// are made owner-only (0700 / 0600); on Windows the per-user runtime folder's ACL is the outer
/// layer and the session token is the authorization check.
fn bind_socket(path: &Path) -> Result<(transport::Listener, (u64, u64)), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| runtime_dir_error("create", parent, e))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
        }
    }
    match std::fs::remove_file(path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            return Err(format!("cannot remove {}: {}", path.display(), e));
        }
        _ => {}
    }
    let listener = transport::bind(path).map_err(|e| socket_bind_error(path, e))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
            .map_err(|e| format!("cannot chmod {}: {}", path.display(), e))?;
    }
    let identity = file_identity(path).ok_or_else(|| format!("{} vanished", path.display()))?;
    Ok((listener, identity))
}

/// Identity of the file at `path`: Unix device and inode, Windows socket creation
/// and write times (AF_UNIX endpoints cannot be opened as regular files). The daemon
/// re-binds its socket when the identity changes, which tells it the file it bound was removed or
/// replaced.
#[cfg(unix)]
fn file_identity(path: &Path) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(path).ok().map(|m| (m.dev(), m.ino()))
}

#[cfg(windows)]
fn file_identity(path: &Path) -> Option<(u64, u64)> {
    use std::os::windows::fs::MetadataExt;
    let metadata = std::fs::metadata(path).ok()?;
    Some((metadata.creation_time(), metadata.last_write_time()))
}

/// How often the daemon checks that its socket and life lock files are still its own.
const WATCH_TICK: Duration = Duration::from_millis(200);

/// The lease of a session started eagerly for a caller that has not used it yet, when
/// `BAKU_UNCLAIMED=1`.
const MAX_UNCLAIMED_SECS: u64 = 24 * 60 * 60;
pub const UNCLAIMED_LEASE: Duration = Duration::from_secs(90);

/// The eager-start lease from `BAKU_UNCLAIMED`: unset, empty, `0` or false means none (the
/// default); `1`/`true`/`yes`/`on` means [`UNCLAIMED_LEASE`]; a number is that many seconds.
///
/// A caller that starts a worker before anything is known to be needed sets it: the first
/// authenticated operation claims the session, liveness probes do not, and an unclaimed session
/// exits when the lease ends, so a lost reply leaves no worker (and no VRAM) behind.
pub fn unclaimed_lease_from_env() -> Option<Duration> {
    let raw = std::env::var("BAKU_UNCLAIMED").ok()?;
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "0" | "false" | "no" | "off" => None,
        "1" | "true" | "yes" | "on" => Some(UNCLAIMED_LEASE),
        other => match other.parse::<u64>() {
            // At most a day: a typo must not warm a worker forever.
            Ok(secs) if secs > 0 => Some(Duration::from_secs(secs.min(MAX_UNCLAIMED_SECS))),
            _ => {
                eprintln!(
                    "ba-daemon: warning: ignoring BAKU_UNCLAIMED={}; use 1 or a number of seconds",
                    raw.trim()
                );
                None
            }
        },
    }
}

/// Watch the session's two files until `stop` disconnects. A socket file removed or replaced
/// under the daemon is bound again (holding the lock, the daemon owns the path; clients find it
/// only there). A life lock file removed or replaced means every other process now sees the
/// session as gone and may start a successor: the daemon exits at once, deleting nothing (none of
/// the session's paths are its own any more), like a crash.
fn watch_session_files(
    life: Arc<ba_supervisor::LifeLock>,
    socket_path: PathBuf,
    mut identity: (u64, u64),
    accept: Arc<std::sync::Mutex<Option<thread::JoinHandle<()>>>>,
    spawn_accept: impl Fn(transport::Listener) -> thread::JoinHandle<()>,
    stop: mpsc::Receiver<()>,
) {
    while let Err(mpsc::RecvTimeoutError::Timeout) = stop.recv_timeout(WATCH_TICK) {
        if !life.still_at_path() {
            eprintln!(
                "ba-daemon: the session lock file {} was removed or replaced; exiting without touching the session's files",
                life.path().display()
            );
            // SAFETY: _exit ends the process without running destructors or atexit handlers,
            // which would remove files that may now belong to a successor. The C runtime's
            // _exit has the same meaning on Windows (ExitProcess, no atexit).
            unsafe { libc::_exit(3) };
        }
        if file_identity(&socket_path) == Some(identity) {
            continue;
        }
        match bind_socket(&socket_path) {
            Ok((listener, bound)) => {
                identity = bound;
                eprintln!(
                    "ba-daemon: the socket file {} was removed or replaced; bound it again",
                    socket_path.display()
                );
                // The previous accept loop keeps waiting on its unlinked socket; it holds
                // nothing a client can reach and ends with the process.
                let handle = spawn_accept(listener);
                *accept.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle);
            }
            Err(error) => eprintln!("ba-daemon: cannot bind the socket again: {error}"),
        }
    }
}

/// Cache environment installed before Blender starts and inherited by every render worker.
/// `root` is session scratch when `size` is zero or the persistent cache failed.
///
/// Cycles' path_cache_get uses XDG_CACHE_HOME/cycles on Linux and macOS, including Metal binary
/// archives where supported. The shim creates optix/ and cuda/ but only sets their paths if
/// absent: pin both here so inherited paths can't bypass the selected root. NVIDIA's GL driver
/// gets half of the bound (`nvidia_present`; other drivers ignore the variables); with 0 it keeps
/// no cache. Without a bound of its own the driver keeps 1 GiB, shared by every program of the
/// user: once other programs' shaders fill it, ours are evicted and each fresh daemon recompiles
/// them (one measured example: a 58-material contact sheet went from ~0.3 s to ~9 s per frame).
pub fn shader_cache_env(
    root: &Path,
    size: u64,
    nvidia_present: bool,
) -> Vec<(&'static str, std::ffi::OsString)> {
    cache_env(root, size, nvidia_present, |name| {
        std::env::var_os(name).is_some()
    })
}

fn cache_env(
    root: &Path,
    size: u64,
    nvidia_present: bool,
    supplied: impl Fn(&str) -> bool,
) -> Vec<(&'static str, std::ffi::OsString)> {
    use ba_supervisor::ShaderCache;
    let mut env = vec![("XDG_CACHE_HOME", root.as_os_str().to_owned())];
    env.extend(ShaderCache::driver_paths(root).map(|(k, v)| (k, v.into_os_string())));
    let graphics = ShaderCache::driver_budget(size).max(1);
    if size == 0 {
        env.push(("MESA_SHADER_CACHE_DISABLE", "true".into()));
    } else if !supplied("MESA_SHADER_CACHE_MAX_SIZE") {
        // Mesa takes K/M/G, not a raw byte count.
        env.push((
            "MESA_SHADER_CACHE_MAX_SIZE",
            format!("{}K", (graphics / 1024).max(1)).into(),
        ));
    }
    if nvidia_present {
        if size == 0 {
            env.push(("__GL_SHADER_DISK_CACHE", "0".into()));
            env.push(("OPTIX_CACHE_MAXSIZE", "0".into()));
            env.push(("CUDA_CACHE_DISABLE", "1".into()));
        } else {
            env.push(("__GL_SHADER_DISK_CACHE_SIZE", graphics.to_string().into()));
            for name in ["OPTIX_CACHE_MAXSIZE", "CUDA_CACHE_MAXSIZE"] {
                if !supplied(name) {
                    env.push((
                        name,
                        ShaderCache::kernel_budget(size).max(1).to_string().into(),
                    ));
                }
            }
        }
    }
    #[cfg(target_os = "macos")]
    if size == 0 {
        env.push(("CYCLES_METAL_DISABLE_BINARY_ARCHIVES", "1".into()));
    }
    env
}

/// Serve one session on `socket_path` with the classic four-argument API.
///
/// `init_gpu` maps to [`ServerOptions::gpu`]; every other option takes its
/// default (idle timeout from `BaConfig`, user config file).
pub fn serve_session(
    socket_path: &Path,
    session_id: &str,
    token: Option<&str>,
    init_gpu: bool,
) -> Result<(), String> {
    serve_session_with(ServerOptions {
        socket_path: socket_path.to_path_buf(),
        session_id: session_id.to_string(),
        token: token.map(str::to_string),
        gpu: init_gpu,
        ..ServerOptions::default()
    })
}

/// Initialise Blender on this thread (the actor thread) and serve until shutdown.
///
/// Returns `Ok(())` after the engine has been dropped and the socket removed;
/// any initialisation or bind failure is returned as a human-readable message.
pub fn serve_session_with(opts: ServerOptions) -> Result<(), String> {
    serve_with_parking(opts, false)
}

/// Optionally checkpoint at idle timeout even for CPU-only installations.
pub fn serve_with_parking(opts: ServerOptions, park_on_idle: bool) -> Result<(), String> {
    ba_commands::handlers::gpu::mark_daemon_process();
    ba_commands::handlers::jobs::reset_stopping();
    serve_with_setup(opts, park_on_idle, |_| {})
}

/// File name of the standalone Cycles worker executable on this platform.
pub const CYCLES_WORKER_EXE: &str = if cfg!(windows) {
    "ba-cycles-worker.exe"
} else {
    "ba-cycles-worker"
};

/// File name of the bundled side-by-side Blood Cycles worker executable.
pub const BLOOD_CYCLES_WORKER_EXE: &str = if cfg!(windows) {
    "ba-blood-cycles-worker.exe"
} else {
    "ba-blood-cycles-worker"
};

/// Resolved standalone Cycles worker executable and OCIO color-management runtime.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CyclesRuntime {
    /// Canonical path to the Cycles worker executable (may have a custom filename
    /// when configured via `BA_CORE_CYCLES_WORKER` / `BA_CYCLES_WORKER` / `BA_CCL_WORKER`).
    pub worker: PathBuf,
    /// Canonical path to `config.ocio`.
    pub ocio_config: PathBuf,
    /// Runtime directory holding `colormanagement/config.ocio` (or the parent directory
    /// of a standalone `OCIO` file).
    pub runtime_dir: PathBuf,
}

fn is_cycles_runtime_dir(dir: &Path) -> bool {
    let worker = dir.join(CYCLES_WORKER_EXE);
    let ocio = dir.join("colormanagement").join("config.ocio");
    ocio.is_file() && ba_core::cycles_live::is_executable_file(&worker)
}

const CYCLES_WORKER_ENV_VARS: [&str; 3] =
    ["BA_CORE_CYCLES_WORKER", "BA_CYCLES_WORKER", "BA_CCL_WORKER"];

fn bundled_cycles_dirs(exe: &Path) -> Vec<PathBuf> {
    let exe = std::fs::canonicalize(exe).unwrap_or_else(|_| exe.to_path_buf());
    let mut dirs = Vec::new();
    if let Some(exe_dir) = exe.parent() {
        if let Some(prefix) = exe_dir.parent() {
            dirs.push(prefix.join("lib").join("cycles"));
        }
        dirs.push(exe_dir.to_path_buf());
    }
    dirs
}

fn ocio_config_in_dir(dir: &Path) -> Option<(PathBuf, PathBuf)> {
    let ocio = dir.join("colormanagement").join("config.ocio");
    if !ocio.is_file() {
        return None;
    }
    let dir_canon = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let ocio_canon = std::fs::canonicalize(&ocio).unwrap_or(ocio);
    Some((dir_canon, ocio_canon))
}

fn validate_worker_path(worker: &Path) -> Option<PathBuf> {
    let resolved = std::fs::canonicalize(worker).ok()?;
    ba_core::cycles_live::is_executable_file(&resolved).then_some(resolved)
}

fn find_worker_on_path(path_var: Option<std::ffi::OsString>, name: &Path) -> Option<PathBuf> {
    std::env::split_paths(&path_var?)
        .map(|dir| dir.join(name))
        .find(|candidate| ba_core::cycles_live::is_executable_file(candidate))
}

fn home_cycles_dir(var: &impl Fn(&str) -> Option<std::ffi::OsString>) -> Option<PathBuf> {
    let home = var("HOME").or_else(|| var("USERPROFILE"))?;
    (!home.is_empty()).then(|| {
        PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("baku")
            .join("current")
            .join("lib")
            .join("cycles")
    })
}

fn resolve_ocio_fallback(
    bundled: &[PathBuf],
    var: &impl Fn(&str) -> Option<std::ffi::OsString>,
    discover: impl FnOnce() -> Result<PathBuf, String>,
) -> Option<(PathBuf, PathBuf)> {
    if let Some(value) = var("OCIO").filter(|v| !v.is_empty()) {
        let path = PathBuf::from(value);
        if let Ok(ocio_canon) = std::fs::canonicalize(&path)
            && ocio_canon.is_file()
        {
            let runtime_dir = ocio_canon
                .parent()
                .and_then(|parent| {
                    (parent.file_name() == Some(std::ffi::OsStr::new("colormanagement")))
                        .then(|| parent.parent())
                        .flatten()
                })
                .or_else(|| ocio_canon.parent())
                .map(Path::to_path_buf)?;
            return Some((runtime_dir, ocio_canon));
        }
    }
    for dir in bundled {
        if let Some(found) = ocio_config_in_dir(dir) {
            return Some(found);
        }
    }
    if let Ok(installed_worker) = discover()
        && let Ok(resolved) = std::fs::canonicalize(&installed_worker)
        && let Some(parent) = resolved.parent()
        && let Some(found) = ocio_config_in_dir(parent)
    {
        return Some(found);
    }
    if let Some(home_dir) = home_cycles_dir(var)
        && let Some(found) = ocio_config_in_dir(&home_dir)
    {
        return Some(found);
    }
    None
}

fn sibling_blood_worker(worker: &Path) -> Option<PathBuf> {
    if let Some(parent) = worker.parent()
        && let Some(found) = validate_worker_path(&parent.join(BLOOD_CYCLES_WORKER_EXE))
    {
        return Some(found);
    }
    if let Ok(canon) = std::fs::canonicalize(worker)
        && let Some(parent) = canon.parent()
        && let Some(found) = validate_worker_path(&parent.join(BLOOD_CYCLES_WORKER_EXE))
    {
        return Some(found);
    }
    None
}

fn resolve_blood_runtime(
    bundled: &[PathBuf],
    var: &impl Fn(&str) -> Option<std::ffi::OsString>,
    discover: impl FnOnce() -> Result<PathBuf, String>,
    requested_by: &str,
) -> Result<CyclesRuntime, String> {
    let mut discovered_cache: Option<Result<PathBuf, String>> = None;
    let mut discover_once = Some(discover);
    let mut get_discovered = || -> Result<PathBuf, String> {
        if discovered_cache.is_none() {
            let f = discover_once.take().expect("discover called once");
            discovered_cache = Some(f());
        }
        discovered_cache
            .as_ref()
            .expect("discovered_cache set")
            .clone()
    };

    let mut found_worker = bundled
        .iter()
        .find_map(|dir| validate_worker_path(&dir.join(BLOOD_CYCLES_WORKER_EXE)));

    if found_worker.is_none()
        && let Ok(stock) = get_discovered()
    {
        found_worker = sibling_blood_worker(&stock);
    }
    if found_worker.is_none()
        && let Some(on_path) =
            find_worker_on_path(var("PATH"), Path::new(BLOOD_CYCLES_WORKER_EXE))
    {
        found_worker = validate_worker_path(&on_path);
    }
    if found_worker.is_none()
        && let Some(home_dir) = home_cycles_dir(var)
    {
        found_worker = validate_worker_path(&home_dir.join(BLOOD_CYCLES_WORKER_EXE));
    }

    let worker = found_worker.ok_or_else(|| {
        format!(
            "{requested_by} requested the Blood Cycles worker, but {BLOOD_CYCLES_WORKER_EXE} was not found or is not executable in the discovered lib/cycles directory (install a Baku release with {BLOOD_CYCLES_WORKER_EXE} or set BA_CYCLES_WORKER=/path/to/{BLOOD_CYCLES_WORKER_EXE})"
        )
    })?;

    if let Some(parent) = worker.parent()
        && let Some((runtime_dir, ocio_config)) = ocio_config_in_dir(parent)
    {
        return Ok(CyclesRuntime {
            worker,
            ocio_config,
            runtime_dir,
        });
    }
    let (runtime_dir, ocio_config) =
        resolve_ocio_fallback(bundled, var, get_discovered).ok_or_else(|| {
            format!(
                "{requested_by} resolved Blood Cycles worker '{}', which has no colocated colormanagement/config.ocio and no fallback OCIO config was found (set OCIO or install lib/cycles/colormanagement/config.ocio)",
                worker.display()
            )
        })?;
    Ok(CyclesRuntime {
        worker,
        ocio_config,
        runtime_dir,
    })
}

fn cycles_runtime_with(
    bundled: &[PathBuf],
    var: impl Fn(&str) -> Option<std::ffi::OsString>,
    discover: impl FnOnce() -> Result<PathBuf, String>,
) -> Result<CyclesRuntime, String> {
    for key in CYCLES_WORKER_ENV_VARS {
        if let Some(value) = var(key)
            && !value.is_empty()
        {
            if ba_core::cycles_live::is_blood_worker_selector(&value) {
                let requested_by = format!("{key}='{}'", Path::new(&value).display());
                return resolve_blood_runtime(bundled, &var, discover, &requested_by);
            }
            let raw = PathBuf::from(value);
            let candidate = if raw.components().count() == 1 && !raw.exists() {
                find_worker_on_path(var("PATH"), &raw).unwrap_or_else(|| raw.clone())
            } else {
                raw.clone()
            };
            let worker = validate_worker_path(&candidate).ok_or_else(|| {
                format!(
                    "{key} points to '{}', which does not exist or is not an executable file",
                    raw.display()
                )
            })?;
            if let Some(parent) = worker.parent()
                && let Some((runtime_dir, ocio_config)) = ocio_config_in_dir(parent)
            {
                return Ok(CyclesRuntime {
                    worker,
                    ocio_config,
                    runtime_dir,
                });
            }
            let (runtime_dir, ocio_config) =
                resolve_ocio_fallback(bundled, &var, discover).ok_or_else(|| {
                    format!(
                        "{key} points to '{}', which has no colocated colormanagement/config.ocio and no fallback OCIO config was found (set OCIO or install lib/cycles/colormanagement/config.ocio)",
                        raw.display()
                    )
                })?;
            return Ok(CyclesRuntime {
                worker,
                ocio_config,
                runtime_dir,
            });
        }
    }
    if var(ba_core::cycles_live::BLOOD_CYCLES_ENV_VAR)
        .as_deref()
        .is_some_and(ba_core::cycles_live::is_env_truthy)
    {
        return resolve_blood_runtime(
            bundled,
            &var,
            discover,
            ba_core::cycles_live::BLOOD_CYCLES_ENV_VAR,
        );
    }
    if let Ok(discovered) = discover() {
        let worker = validate_worker_path(&discovered).ok_or_else(|| {
            format!(
                "discovered Cycles worker at '{}', which does not exist or is not an executable file",
                discovered.display()
            )
        })?;
        let Some(parent) = worker.parent() else {
            return Err(format!(
                "discovered Cycles worker at '{}' has no parent directory",
                discovered.display()
            ));
        };
        if let Some((runtime_dir, ocio_config)) = ocio_config_in_dir(parent) {
            return Ok(CyclesRuntime {
                worker,
                ocio_config,
                runtime_dir,
            });
        }
        return Err(format!(
            "discovered Cycles worker at '{}', but its directory is missing colormanagement/config.ocio",
            discovered.display()
        ));
    }
    if let Some(home_dir) = home_cycles_dir(&var)
        && is_cycles_runtime_dir(&home_dir)
    {
        let runtime_dir = std::fs::canonicalize(&home_dir).unwrap_or(home_dir);
        let worker = std::fs::canonicalize(runtime_dir.join(CYCLES_WORKER_EXE))
            .unwrap_or_else(|_| runtime_dir.join(CYCLES_WORKER_EXE));
        let ocio_config = runtime_dir.join("colormanagement").join("config.ocio");
        return Ok(CyclesRuntime {
            worker,
            ocio_config,
            runtime_dir,
        });
    }
    Err(format!(
        "Cycles runtime directory not found (expected {CYCLES_WORKER_EXE} and colormanagement/config.ocio); set BA_CYCLES_WORKER"
    ))
}

#[cfg(test)]
fn cycles_runtime_dir_with(
    var: impl Fn(&str) -> Option<std::ffi::OsString>,
    discover: impl FnOnce() -> Result<PathBuf, String>,
) -> Result<PathBuf, String> {
    cycles_runtime_with(&[], var, discover).map(|rt| rt.runtime_dir)
}

/// Locate the Cycles worker executable and OCIO color-management runtime.
///
/// Matches `ba_core::cycles_live` environment precedence (`BA_CORE_CYCLES_WORKER`,
/// `BA_CYCLES_WORKER`, `BA_CCL_WORKER`), accepts any executable file path for an
/// explicit override (failing closed if missing or non-executable), reuses `OCIO`
/// or the installed/bundled `lib/cycles/colormanagement/config.ocio` when no OCIO
/// config is colocated beside a custom worker binary, delegates standard discovery
/// (bundled install dirs, `PATH`, and ancestor `lib/cycles`, `cycles`, and
/// `build/ba-cycles-worker/package`) to `ba_core::cycles_live::discover_installed_worker`,
/// and falls back to `~/.local/share/baku/current/lib/cycles` only when nothing earlier matched.
pub fn cycles_runtime() -> Result<CyclesRuntime, String> {
    let bundled = std::env::current_exe()
        .map(|exe| bundled_cycles_dirs(&exe))
        .unwrap_or_default();
    cycles_runtime_with(
        &bundled,
        |key| std::env::var_os(key),
        || ba_core::cycles_live::discover_installed_worker(&bundled).map_err(|e| e.to_string()),
    )
}

/// Locate the `lib/cycles` directory holding `colormanagement/config.ocio` for the
/// active Cycles worker runtime.
pub fn cycles_runtime_dir() -> Result<PathBuf, String> {
    cycles_runtime().map(|rt| rt.runtime_dir)
}

/// The author and its render worker run in separate processes;
/// each must seed the process-local identity used by render receipts.
pub(crate) fn install_build_identity() {
    let _ = ba_commands::BUILD.set((
        env!("BA_BUILD_VERSION"),
        env!("BA_BUILD_COMMIT"),
        env!("BA_BUILD_DATE"),
    ));
}

/// Let the single-threaded daemon configure its own process after taking
/// ownership of scratch and before Blender starts. Embedders keep their environment.
pub fn serve_with_setup(
    opts: ServerOptions,
    park_on_idle: bool,
    setup: impl FnOnce(&Path),
) -> Result<(), String> {
    serve_with_gpu_mode(opts, park_on_idle, false, setup)
}

/// Explicit look-dev mode trades crash isolation for a local render. The
/// author holds the same residency permit as a worker, including at idle.
pub fn serve_with_gpu_mode(
    opts: ServerOptions,
    park_on_idle: bool,
    in_process_gpu: bool,
    setup: impl FnOnce(&Path),
) -> Result<(), String> {
    ba_protocol::platform::with_runtime_dir(&opts.runtime_root.clone(), || {
        let local = in_process_gpu && opts.gpu;
        serve_in_runtime(opts, park_on_idle, local, setup)
    })
}

pub(crate) fn daemon_diag_path(runtime_root: &Path, session_id: &str) -> PathBuf {
    ba_supervisor::logs_dir(runtime_root).join(format!("{session_id}.diag.json"))
}

pub(crate) fn write_daemon_diag(
    path: &Path,
    pid: u32,
    last_rss: u64,
    peak_rss: u64,
    clean_exit: bool,
) {
    if let Some(parent) = path.parent()
        && std::fs::create_dir_all(parent).is_err()
    {
        return;
    }
    let record = serde_json::json!({
        "pid": pid,
        "last_rss_bytes": last_rss,
        "peak_rss_bytes": peak_rss,
        "clean_exit": clean_exit,
    });
    if let Ok(bytes) = serde_json::to_vec(&record)
        && let Err(error) = ba_supervisor::durable::write_atomic(path, &bytes)
        && error.kind() != std::io::ErrorKind::NotFound
    {
        eprintln!("[baku] could not update {}: {error}", path.display());
    }
}

fn serve_in_runtime(
    opts: ServerOptions,
    park_on_idle: bool,
    local_gpu: bool,
    setup: impl FnOnce(&Path),
) -> Result<(), String> {
    install_build_identity();
    ba_core::perf_ring::global().configure(
        ba_core::perf_ring::PerfRole::Daemon,
        &opts.runtime_root,
        &opts.session_id,
    );
    if let Some(path) = &opts.config_path {
        config::set_config_path_override(Some(path.clone()));
    }
    let socket_path = opts.socket_path.clone();
    // The session's life lock comes first: holding it makes this daemon the session's only one,
    // and the owner of its socket path, record and snapshot dirs. It is released last.
    let lock_path = ba_supervisor::life_lock_path(&opts.runtime_root, &opts.session_id);
    boot::enter(Stage::Lock);
    if let Some(pid) = ba_supervisor::probe(&lock_path).pid() {
        eprintln!(
            "ba-daemon: session '{}' is held by pid {pid}; waiting for it to exit",
            opts.session_id
        );
    }
    let life = Arc::new(
        ba_supervisor::LifeLock::acquire(&lock_path)
            .map_err(|e| runtime_dir_error("lock", &lock_path, e))?,
    );
    // Clean up scratch dirs of dead daemons in this runtime; the current process is skipped and
    // remove_unowned_dir never races a live OwnedDir.
    ba_supervisor::liveness::prune_stale_scratch_dirs(&opts.runtime_root);
    let diag_path = daemon_diag_path(&opts.runtime_root, &opts.session_id);
    let diag_pid = std::process::id();
    let initial_rss = ba_supervisor::residency::memory::rss().unwrap_or(0);
    write_daemon_diag(&diag_path, diag_pid, initial_rss, initial_rss, false);
    let peak_rss = Arc::new(AtomicU64::new(initial_rss));
    let runtime_fs = ba_supervisor::runtime_fs_network(&opts.runtime_root);
    if let Some(fs) = &runtime_fs {
        eprintln!(
            "ba-daemon: warning: the runtime folder {} is on {fs}, a network filesystem; session liveness is a flock there, which needs a local filesystem (set BAKU_RUNTIME_DIR to a local folder)",
            opts.runtime_root.display()
        );
    }
    ba_commands::handlers::session::set_runtime_fs(runtime_fs);

    ba_commands::handlers::gpu::set_reason(if opts.gpu {
        "started with --gpu"
    } else {
        "started without --gpu"
    });
    // The session's scratch dir (the daemon binary's TMPDIR), owned before Blender starts.
    let scratch = ba_commands::state::session_dir(
        &ba_protocol::platform::scratch_dir_in(&opts.runtime_root),
        &opts.session_id,
    );
    let scratch = ba_supervisor::OwnedDir::create(&scratch)
        .map_err(|e| runtime_dir_error("create", &scratch, e))?;
    setup(scratch.path());
    // The process owning the GPU context must also own the permit.
    let (policy, _) = config::load_config();
    policy.validate_host_policy()?;
    let parked_gpu = ba_supervisor::parking::worker_gpu(&opts.runtime_root, &opts.session_id)?;
    let mut restore = ba_supervisor::parking::document(&opts.runtime_root, &opts.session_id)?;
    if restore.is_none() && std::env::var_os("BAKU_REQUIRE_CHECKPOINT").is_some() {
        return Err(
            "SESSION_RESTORE_FAILED: the requested checkpoint is no longer available".into(),
        );
    }
    if let Some((_, meta)) = &restore {
        if meta["build"]["commit"] != env!("BA_BUILD_COMMIT")
            && !(meta["dirty"] == false && meta["upgrade_to"] == env!("BA_BUILD_COMMIT"))
        {
            return Err(
                "SESSION_RESTORE_FAILED: checkpoint needs the original daemon build".into(),
            );
        }
        config::restore_session_overrides(
            serde_json::from_value(meta["overrides"].clone()).map_err(|e| e.to_string())?,
        )?;
    }
    // MAIN THREAD: single-init rule. Every later Blender call happens on this thread.
    boot::enter(Stage::Blender);
    let permit = local_gpu
        .then(|| {
            ba_supervisor::Permit::acquire_with_prefix(
                policy.max_gpu_sessions,
                &ba_supervisor::gpu_slot_prefix(&policy),
            )
        })
        .transpose()?;
    let mut engine =
        NativeEngine::init_default(local_gpu).map_err(|e| format!("ba_init failed: {e}"))?;
    if !local_gpu {
        ba_commands::handlers::gpu::renderer_state(
            serde_json::json!({
                "enabled":opts.gpu,"backend":if opts.gpu{"lazy"}else{"NONE"},
                "cycles_device":if opts.gpu {policy.cycles_device.as_str()}else{"CPU"},
            }),
            None,
        );
        if opts.gpu {
            ba_commands::render_executor::install(Some(Box::new(renderer::Local::new(&opts))));
        }
    }
    boot::enter(Stage::Devices);
    let started = actor::start(&mut engine, &opts);
    if restore.is_none() {
        ba_commands::handlers::session::init_scene_device(&mut engine, &started.0)
            .map_err(|e| e.message)?;
    }

    let queue = Arc::new(JobQueue::new(opts.max_jobs_retained));
    let mut state = ba_commands::SessionState::in_dir(&opts.session_id, scratch);
    // The lifetime flock is already exclusive. Leave the verified payload
    // intact on every failed load or process death up to the ready boundary.
    if let Some((dir, meta)) = &mut restore {
        let retained = |e: String| {
            format!(
                "SESSION_RESTORE_FAILED: {e}; checkpoint retained at {}/scene.blend",
                dir.display()
            )
        };
        for row in meta["job_history"]["jobs"]
            .as_array_mut()
            .ok_or_else(|| retained("missing job records".into()))?
        {
            ba_supervisor::parking::resolve_previews(row, dir, Some(&state.scratch_dir))
                .map_err(retained)?;
        }
        ba_commands::checkpoint::restore(dir, meta, &mut engine, &mut state)
            .and_then(|()| queue.restore(&meta["job_history"]))
            .and_then(|()| state.inputs.rebase(&engine).map_err(|e| e.message))
            .map_err(retained)?;
    }
    boot::enter(Stage::Socket);
    let (listener, identity) = bind_socket(&socket_path)?;
    if restore.is_some() {
        ba_supervisor::parking::resumed(&opts.runtime_root, &opts.session_id)?;
    }
    println!("READY {}", socket_path.display());
    let session_id = opts.session_id.clone();
    // The task system's wake rule "a job I named ended" (config `tasks`, read as it is then).
    let (tasks_root, tasks_session) = (opts.runtime_root.clone(), session_id.clone());
    queue.on_end(Box::new(move |job_id, state| {
        if config::live_config().is_none_or(|(_, config)| config.tasks)
            && let Err(error) = ba_supervisor::tasks::Store::new(&tasks_root).job_ended(
                &tasks_session,
                job_id,
                state,
            )
        {
            eprintln!(
                "ba-daemon: warning: job {job_id} ended unrecorded: {}",
                error.message
            );
        }
    }));
    let unclaimed_lease = unclaimed_lease_from_env();
    if let Some(lease) = unclaimed_lease {
        eprintln!(
            "[ba-daemon] unclaimed start: it exits after {} s unless its first operation claims it",
            lease.as_secs()
        );
    }
    let shared = Arc::new(Shared::new(
        session_id.clone(),
        queue.clone(),
        engine.version(),
        opts.gpu,
        parked_gpu,
        unclaimed_lease,
    ));
    ba_commands::handlers::jobs::install_backend(Arc::new(DaemonBackend::new(queue)));

    let (tx, rx) = mpsc::channel::<ActorMsg>();
    let _ = shared.actor_wake.set(tx.clone());
    let accept_shared = Arc::clone(&shared);
    let accept_tx = tx.clone();
    let accept_opts = Arc::new(opts.clone());
    let spawn_accept = move |listener| {
        let (shared, tx, opts) = (
            Arc::clone(&accept_shared),
            accept_tx.clone(),
            Arc::clone(&accept_opts),
        );
        thread::spawn(move || server::accept_loop(listener, shared, tx, opts))
    };
    let accept = Arc::new(std::sync::Mutex::new(Some(spawn_accept(listener))));
    let (stop_watch, watch_stopped) = mpsc::channel::<()>();
    let watcher = {
        let (life, socket_path, accept) =
            (Arc::clone(&life), socket_path.clone(), Arc::clone(&accept));
        thread::spawn(move || {
            watch_session_files(
                life,
                socket_path,
                identity,
                accept,
                spawn_accept,
                watch_stopped,
            )
        })
    };

    let runtime_root = opts.runtime_root.clone();
    // Lightweight RSS heartbeat for the CLI's actionable daemon socket-close diagnostics.
    let diag_stop = Arc::new(AtomicBool::new(false));
    let diag_heartbeat = {
        let (path, stop, peak) = (
            diag_path.clone(),
            Arc::clone(&diag_stop),
            Arc::clone(&peak_rss),
        );
        thread::Builder::new()
            .name("ba-daemon-diag".into())
            .spawn(move || {
                let mut ticks = 0u32;
                let mut last = ba_supervisor::residency::memory::rss().unwrap_or(0);
                while !stop.load(Ordering::Relaxed) {
                    thread::sleep(Duration::from_millis(100));
                    ticks = ticks.wrapping_add(1);
                    if !ticks.is_multiple_of(10) {
                        continue;
                    }
                    last = ba_supervisor::residency::memory::rss().unwrap_or(last);
                    let mut peak_now = peak.load(Ordering::Relaxed);
                    if last > peak_now {
                        peak_now = last;
                        peak.store(peak_now, Ordering::Relaxed);
                    }
                    write_daemon_diag(&path, diag_pid, last, peak_now, false);
                }
            })
            .ok()
    };
    let result = actor::run(
        engine,
        opts,
        started,
        state,
        Arc::clone(&shared),
        rx,
        park_on_idle,
    );
    if let Some(handle) = diag_heartbeat {
        diag_stop.store(true, Ordering::Relaxed);
        if handle.join().is_err() {
            eprintln!("[baku] diagnostics heartbeat thread panicked");
        }
    }
    let final_rss = ba_supervisor::residency::memory::rss().unwrap_or(0);
    let final_peak = peak_rss.load(Ordering::Relaxed).max(final_rss);
    write_daemon_diag(&diag_path, diag_pid, final_rss, final_peak, result.is_ok());

    drop(permit);
    ba_commands::render_executor::install(None);
    // Stop the watch first, so nothing binds the socket again once it is removed below.
    drop(stop_watch);
    let _ = watcher.join();
    shared.shutdown.store(true, Ordering::SeqCst);
    // Wake the blocking accept() loop immediately without polling.
    let _ = transport::connect(&socket_path);
    server::shutdown_streams(&shared);
    let accept_handle = accept.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(handle) = accept_handle {
        let _ = handle.join();
    }
    ba_commands::handlers::jobs::set_engine_ready(false);
    let _ = std::fs::remove_file(&socket_path);
    // Clean exit (session.shutdown, idle timeout): drop the session's record, then the lock.
    if !shared.parking() && result.is_ok() {
        ba_supervisor::parking::close(&runtime_root, &session_id)?;
        #[cfg(feature = "farm")]
        if shared
            .config
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|cfg| cfg.farm)
        {
            ba_supervisor::farm::rotate(&runtime_root, &session_id).map_err(|e| e.to_string())?;
        }
    }
    ba_supervisor::session::remove_own_record(&runtime_root, &session_id);
    if let Ok(life) = Arc::try_unwrap(life) {
        life.release();
    }
    let _ = ba_core::perf_ring::global().flush(ba_core::perf_ring::FlushTrigger::Shutdown);
    // Drop the park handoff only after the old socket, record and life
    // lock are gone. Requests refused unrun can now resolve the document.
    result.map(drop)
}

/// The line a daemon logs once at startup for the legacy `BLENDER_AGENT_*` variables among
/// `names`: nothing reads them since the rename to Baku, each is now `BAKU_*`. A report,
/// not compatibility: None when there are none.
pub fn renamed_env_notice(names: impl IntoIterator<Item = String>) -> Option<String> {
    const OLD: &str = "BLENDER_AGENT_";
    let mut old: Vec<String> = names.into_iter().filter(|n| n.starts_with(OLD)).collect();
    if old.is_empty() {
        return None;
    }
    old.sort();
    let new: Vec<String> = old.iter().map(|n| n.replacen(OLD, "BAKU_", 1)).collect();
    Some(format!(
        "[ba-daemon] warning: ignored {}: renamed to {}",
        old.join(", "),
        new.join(", ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn socket_bind_denial_explains_sandbox_even_with_a_short_path() {
        let path = Path::new("/tmp/baku/sockets/default.sock");
        for code in [libc::EPERM, libc::EACCES] {
            let error = std::io::Error::from_raw_os_error(code);
            let original = format!("cannot bind {}: {error}", path.display());
            let message = socket_bind_error(path, error);
            assert!(message.contains(&original), "{message}");
            assert!(
                message.contains("Unix socket") && message.contains("sandbox"),
                "{message}"
            );
            assert!(message.contains("BAKU_RUNTIME_DIR=/tmp/baku"), "{message}");
        }
        let conflict = socket_bind_error(path, std::io::ErrorKind::AddrInUse.into());
        assert!(!conflict.contains("sandbox"), "{conflict}");
    }

    #[test]
    fn shader_cache_env_points_every_cache_at_the_root_and_bounds_the_driver() {
        let root = Path::new("/runtime/shader-cache");
        let four_gib = ba_protocol::DEFAULT_SHADER_CACHE_SIZE;
        let env = |size, nvidia| -> std::collections::HashMap<_, _> {
            cache_env(root, size, nvidia, |_| false)
                .into_iter()
                .collect()
        };
        let active = env(four_gib, true);
        assert_eq!(active["XDG_CACHE_HOME"], root);
        assert_eq!(active["OPTIX_CACHE_PATH"], root.join("optix"));
        assert_eq!(active["CUDA_CACHE_PATH"], root.join("cuda"));
        assert_eq!(active["__GL_SHADER_DISK_CACHE_SIZE"], "2147483648");
        assert_eq!(active["__GL_SHADER_DISK_CACHE_PATH"], root.join("nvidia"));
        assert_eq!(active["MESA_SHADER_CACHE_DIR"], root.join("mesa"));
        assert_eq!(active["OPTIX_CACHE_MAXSIZE"], "536870912");
        assert_eq!(active["CUDA_CACHE_MAXSIZE"], "536870912");
        assert_eq!(active["MESA_SHADER_CACHE_MAX_SIZE"], "2097152K");
        let supplied = cache_env(root, four_gib, true, |_| true);
        assert!(!supplied.iter().any(|(k, _)| matches!(
            *k,
            "OPTIX_CACHE_MAXSIZE" | "CUDA_CACHE_MAXSIZE" | "MESA_SHADER_CACHE_MAX_SIZE"
        )));
        // Explicit driver opt-outs must survive a positive Baku budget.
        for key in [
            "CUDA_CACHE_DISABLE",
            "__GL_SHADER_DISK_CACHE",
            "CYCLES_METAL_DISABLE_BINARY_ARCHIVES",
        ] {
            assert!(!active.contains_key(key), "{key}");
        }
        let off = env(0, true);
        assert_eq!(off["__GL_SHADER_DISK_CACHE"], "0");
        assert_eq!(off["OPTIX_CACHE_MAXSIZE"], "0");
        assert_eq!(off["CUDA_CACHE_DISABLE"], "1");
        assert_eq!(off["MESA_SHADER_CACHE_DISABLE"], "true");
        let other = env(four_gib, false);
        assert_eq!(other["XDG_CACHE_HOME"], root);
        assert!(!other.contains_key("__GL_SHADER_DISK_CACHE_SIZE"));
        #[cfg(target_os = "macos")]
        assert_eq!(env(0, false)["CYCLES_METAL_DISABLE_BINARY_ARCHIVES"], "1");
    }

    #[test]
    fn config_default_requests_four_gib_shader_cache() {
        assert_eq!(
            ba_protocol::BaConfig::default().shader_cache_size,
            4 * 1024 * 1024 * 1024
        );
    }

    #[test]
    fn cycles_runtime_dir_requires_worker_and_ocio() {
        let dir =
            std::env::temp_dir().join(format!("ba-cycles-runtime-check-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        assert!(!is_cycles_runtime_dir(&dir));

        let worker = dir.join(CYCLES_WORKER_EXE);
        std::fs::write(&worker, b"worker").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert!(!is_cycles_runtime_dir(&dir));
            std::fs::create_dir(dir.join("colormanagement")).unwrap();
            std::fs::write(dir.join("colormanagement").join("config.ocio"), b"ocio").unwrap();
            assert!(!is_cycles_runtime_dir(&dir));
            std::fs::set_permissions(&worker, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        #[cfg(not(unix))]
        {
            std::fs::create_dir(dir.join("colormanagement")).unwrap();
            std::fs::write(dir.join("colormanagement").join("config.ocio"), b"ocio").unwrap();
        }
        assert!(is_cycles_runtime_dir(&dir));
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn make_runtime(root: &Path, name: &str) -> PathBuf {
        let dir = root.join(name);
        std::fs::create_dir_all(dir.join("colormanagement")).unwrap();
        let worker = dir.join(CYCLES_WORKER_EXE);
        std::fs::write(&worker, b"worker").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&worker, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        std::fs::write(dir.join("colormanagement").join("config.ocio"), b"ocio").unwrap();
        std::fs::canonicalize(&dir).unwrap()
    }

    #[test]
    fn cycles_runtime_dir_env_precedence_and_fail_closed() {
        let root =
            std::env::temp_dir().join(format!("ba-cycles-runtime-order-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let core_dir = make_runtime(&root, "core");
        let cycles_dir = make_runtime(&root, "cycles");
        let ccl_dir = make_runtime(&root, "ccl");
        let pkg_dir = make_runtime(&root, "pkg");
        let home = root.join("home");
        let home_dir = make_runtime(&home, ".local/share/baku/current/lib/cycles");

        let env = |pairs: &[(&str, PathBuf)]| {
            let map: std::collections::HashMap<String, std::ffi::OsString> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), v.as_os_str().to_os_string()))
                .collect();
            move |key: &str| map.get(key).cloned()
        };

        // BA_CORE_CYCLES_WORKER beats BA_CYCLES_WORKER beats BA_CCL_WORKER.
        let found = cycles_runtime_dir_with(
            env(&[
                ("BA_CORE_CYCLES_WORKER", core_dir.join(CYCLES_WORKER_EXE)),
                ("BA_CYCLES_WORKER", cycles_dir.join(CYCLES_WORKER_EXE)),
                ("BA_CCL_WORKER", ccl_dir.join(CYCLES_WORKER_EXE)),
                ("HOME", home.clone()),
            ]),
            || Ok(pkg_dir.join(CYCLES_WORKER_EXE)),
        )
        .unwrap();
        assert_eq!(found, core_dir);

        // Empty BA_CORE_CYCLES_WORKER falls through to BA_CYCLES_WORKER.
        let found = cycles_runtime_dir_with(
            env(&[
                ("BA_CORE_CYCLES_WORKER", PathBuf::new()),
                ("BA_CYCLES_WORKER", cycles_dir.join(CYCLES_WORKER_EXE)),
                ("BA_CCL_WORKER", ccl_dir.join(CYCLES_WORKER_EXE)),
            ]),
            || Ok(pkg_dir.join(CYCLES_WORKER_EXE)),
        )
        .unwrap();
        assert_eq!(found, cycles_dir);

        // Invalid explicit override fails closed; never falls back to lower env or home install.
        let err = cycles_runtime_dir_with(
            env(&[
                ("BA_CORE_CYCLES_WORKER", root.join("missing")),
                ("BA_CYCLES_WORKER", cycles_dir.join(CYCLES_WORKER_EXE)),
                ("HOME", home.clone()),
            ]),
            || Ok(pkg_dir.join(CYCLES_WORKER_EXE)),
        )
        .unwrap_err();
        assert!(err.contains("BA_CORE_CYCLES_WORKER"), "{err}");

        // Discovered package dir beats home install.
        let found = cycles_runtime_dir_with(env(&[("HOME", home.clone())]), || {
            Ok(pkg_dir.join(CYCLES_WORKER_EXE))
        })
        .unwrap();
        assert_eq!(found, pkg_dir);

        // Home install is used when discovery finds nothing.
        let found =
            cycles_runtime_dir_with(env(&[("HOME", home.clone())]), || Err("not found".into()))
                .unwrap();
        assert_eq!(found, home_dir);

        // Bundled dirs check <exe_dir>/../lib/cycles before <exe_dir>.
        let exe = root.join("prefix").join("bin").join("ba-daemon");
        std::fs::create_dir_all(exe.parent().unwrap()).unwrap();
        std::fs::write(&exe, b"daemon").unwrap();
        let bundled = bundled_cycles_dirs(&exe);
        let canon_prefix = std::fs::canonicalize(root.join("prefix")).unwrap();
        assert_eq!(
            bundled,
            vec![
                canon_prefix.join("lib").join("cycles"),
                canon_prefix.join("bin")
            ]
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn custom_worker_path_accepts_any_executable_and_reuses_fallback_ocio() {
        let root = std::env::temp_dir().join(format!(
            "ba-cycles-custom-worker-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let custom_dir = root.join("custom-bin");
        std::fs::create_dir_all(&custom_dir).unwrap();
        let custom_worker = custom_dir.join("alt-cycles-worker");
        std::fs::write(&custom_worker, b"#!/bin/sh\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&custom_worker, std::fs::Permissions::from_mode(0o755))
                .unwrap();
        }
        let canon_custom = std::fs::canonicalize(&custom_worker).unwrap();

        let bundled_dir = make_runtime(&root, "bundled-lib-cycles");
        let pkg_dir = make_runtime(&root, "pkg-lib-cycles");
        let ocio_root = root.join("explicit-ocio");
        let ocio_file = ocio_root.join("colormanagement").join("config.ocio");
        std::fs::create_dir_all(ocio_file.parent().unwrap()).unwrap();
        std::fs::write(&ocio_file, b"ocio-env").unwrap();
        let canon_ocio_root = std::fs::canonicalize(&ocio_root).unwrap();
        let canon_ocio_file = std::fs::canonicalize(&ocio_file).unwrap();

        let env = |pairs: &[(&str, PathBuf)]| {
            let map: std::collections::HashMap<String, std::ffi::OsString> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), v.as_os_str().to_os_string()))
                .collect();
            move |key: &str| map.get(key).cloned()
        };

        // 1. Custom worker without colocated OCIO reuses OCIO env var.
        let rt = cycles_runtime_with(
            std::slice::from_ref(&bundled_dir),
            env(&[
                ("BA_CYCLES_WORKER", custom_worker.clone()),
                ("OCIO", ocio_file.clone()),
            ]),
            || Ok(pkg_dir.join(CYCLES_WORKER_EXE)),
        )
        .unwrap();
        assert_eq!(rt.worker, canon_custom);
        assert_eq!(rt.ocio_config, canon_ocio_file);
        assert_eq!(rt.runtime_dir, canon_ocio_root);

        // 2. Custom worker without colocated OCIO or OCIO env var reuses bundled lib/cycles OCIO.
        let rt = cycles_runtime_with(
            std::slice::from_ref(&bundled_dir),
            env(&[("BA_CYCLES_WORKER", custom_worker.clone())]),
            || Err("not found".into()),
        )
        .unwrap();
        assert_eq!(rt.worker, canon_custom);
        assert_eq!(
            rt.ocio_config,
            bundled_dir.join("colormanagement").join("config.ocio")
        );
        assert_eq!(rt.runtime_dir, bundled_dir);

        // 3. Custom worker without colocated OCIO, OCIO env var, or bundled dir reuses discovered OCIO.
        let rt = cycles_runtime_with(
            &[],
            env(&[("BA_CCL_WORKER", custom_worker.clone())]),
            || Ok(pkg_dir.join(CYCLES_WORKER_EXE)),
        )
        .unwrap();
        assert_eq!(rt.worker, canon_custom);
        assert_eq!(
            rt.ocio_config,
            pkg_dir.join("colormanagement").join("config.ocio")
        );
        assert_eq!(rt.runtime_dir, pkg_dir);

        // 4. Custom worker with no OCIO anywhere fails closed.
        let err = cycles_runtime_with(
            &[],
            env(&[("BA_CYCLES_WORKER", custom_worker.clone())]),
            || Err("not found".into()),
        )
        .unwrap_err();
        assert!(err.contains("BA_CYCLES_WORKER"), "{err}");
        assert!(err.contains("config.ocio"), "{err}");

        // 5. Non-executable custom worker fails closed even when OCIO and bundled runtime exist.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let non_exec = custom_dir.join("non-exec-worker");
            std::fs::write(&non_exec, b"#!/bin/sh\n").unwrap();
            std::fs::set_permissions(&non_exec, std::fs::Permissions::from_mode(0o644)).unwrap();
            let err = cycles_runtime_with(
                std::slice::from_ref(&bundled_dir),
                env(&[
                    ("BA_CYCLES_WORKER", non_exec),
                    ("OCIO", ocio_file.clone()),
                ]),
                || Ok(pkg_dir.join(CYCLES_WORKER_EXE)),
            )
            .unwrap_err();
            assert!(err.contains("BA_CYCLES_WORKER"), "{err}");
        }

        // 6. Custom worker with colocated colormanagement/config.ocio uses its own dir directly.
        let colocated_ocio = custom_dir.join("colormanagement").join("config.ocio");
        std::fs::create_dir_all(colocated_ocio.parent().unwrap()).unwrap();
        std::fs::write(&colocated_ocio, b"ocio-colocated").unwrap();
        assert_eq!(validate_worker_path(&custom_worker), Some(canon_custom.clone()));
        let rt = cycles_runtime_with(
            std::slice::from_ref(&bundled_dir),
            env(&[("BA_CORE_CYCLES_WORKER", custom_worker.clone())]),
            || Ok(pkg_dir.join(CYCLES_WORKER_EXE)),
        )
        .unwrap();
        assert_eq!(rt.worker, canon_custom);
        assert_eq!(rt.ocio_config, std::fs::canonicalize(&colocated_ocio).unwrap());
        assert_eq!(rt.runtime_dir, std::fs::canonicalize(&custom_dir).unwrap());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn cycles_runtime_blood_worker_selector_env_and_precedence() {
        let root = std::env::temp_dir().join(format!(
            "ba-cycles-blood-worker-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let bundled_dir = make_runtime(&root, "bundled-lib-cycles");
        let blood_worker = bundled_dir.join(BLOOD_CYCLES_WORKER_EXE);
        std::fs::write(&blood_worker, b"#!/bin/sh\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&blood_worker, std::fs::Permissions::from_mode(0o755))
                .unwrap();
        }
        let canon_blood = std::fs::canonicalize(&blood_worker).unwrap();
        let canon_stock = std::fs::canonicalize(bundled_dir.join(CYCLES_WORKER_EXE)).unwrap();

        let custom_dir = root.join("custom-bin");
        std::fs::create_dir_all(&custom_dir).unwrap();
        let custom_worker = custom_dir.join("explicit-custom-worker");
        std::fs::write(&custom_worker, b"#!/bin/sh\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&custom_worker, std::fs::Permissions::from_mode(0o755))
                .unwrap();
        }
        let canon_custom = std::fs::canonicalize(&custom_worker).unwrap();

        let env = |pairs: &[(&str, PathBuf)]| {
            let map: std::collections::HashMap<String, std::ffi::OsString> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), v.as_os_str().to_os_string()))
                .collect();
            move |key: &str| map.get(key).cloned()
        };

        // 1. Default unset keeps stock C++ ba-cycles-worker.
        let rt = cycles_runtime_with(
            std::slice::from_ref(&bundled_dir),
            env(&[]),
            || Ok(bundled_dir.join(CYCLES_WORKER_EXE)),
        )
        .unwrap();
        assert_eq!(rt.worker, canon_stock);
        assert_eq!(rt.runtime_dir, bundled_dir);

        // 2. BA_CYCLES_WORKER=blood / blood-cycles (case-insensitive) resolves bundled sibling.
        for selector in ["blood", "BLOOD", "blood-cycles", "Blood-Cycles"] {
            let rt = cycles_runtime_with(
                std::slice::from_ref(&bundled_dir),
                env(&[("BA_CYCLES_WORKER", PathBuf::from(selector))]),
                || Err("not found".into()),
            )
            .unwrap();
            assert_eq!(rt.worker, canon_blood, "selector={selector}");
            assert_eq!(rt.runtime_dir, bundled_dir);
            assert_eq!(
                rt.ocio_config,
                bundled_dir.join("colormanagement").join("config.ocio")
            );
        }

        // 3. BA_BLOOD_CYCLES=1/true/yes/on resolves sibling via discovered lib/cycles dir.
        for truthy in ["1", "true", "yes", "on", "YES"] {
            let rt = cycles_runtime_with(
                &[],
                env(&[("BA_BLOOD_CYCLES", PathBuf::from(truthy))]),
                || Ok(bundled_dir.join(CYCLES_WORKER_EXE)),
            )
            .unwrap();
            assert_eq!(rt.worker, canon_blood, "BA_BLOOD_CYCLES={truthy}");
            assert_eq!(rt.runtime_dir, bundled_dir);
        }

        // 4. Explicit worker path takes precedence over BA_BLOOD_CYCLES=1.
        let rt = cycles_runtime_with(
            std::slice::from_ref(&bundled_dir),
            env(&[
                ("BA_CYCLES_WORKER", custom_worker.clone()),
                ("BA_BLOOD_CYCLES", PathBuf::from("1")),
            ]),
            || Err("not found".into()),
        )
        .unwrap();
        assert_eq!(rt.worker, canon_custom);
        assert_eq!(rt.runtime_dir, bundled_dir);

        // 5. Also resolves sibling in ~/.local/share/baku/current/lib/cycles/.
        let home = root.join("home");
        let home_cycles = make_runtime(&home, ".local/share/baku/current/lib/cycles");
        let home_blood = home_cycles.join(BLOOD_CYCLES_WORKER_EXE);
        std::fs::write(&home_blood, b"#!/bin/sh\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&home_blood, std::fs::Permissions::from_mode(0o755))
                .unwrap();
        }
        let rt = cycles_runtime_with(
            &[],
            env(&[
                ("HOME", home.clone()),
                ("BA_BLOOD_CYCLES", PathBuf::from("1")),
            ]),
            || Err("not found".into()),
        )
        .unwrap();
        assert_eq!(rt.worker, std::fs::canonicalize(&home_blood).unwrap());
        assert_eq!(rt.runtime_dir, home_cycles);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn cycles_runtime_blood_worker_fails_closed_when_missing() {
        let root = std::env::temp_dir().join(format!(
            "ba-cycles-blood-missing-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let bundled_dir = make_runtime(&root, "stock-only-lib-cycles");

        let env = |pairs: &[(&str, PathBuf)]| {
            let map: std::collections::HashMap<String, std::ffi::OsString> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), v.as_os_str().to_os_string()))
                .collect();
            move |key: &str| map.get(key).cloned()
        };

        // Missing ba-blood-cycles-worker fails closed for BA_CYCLES_WORKER=blood.
        let err = cycles_runtime_with(
            std::slice::from_ref(&bundled_dir),
            env(&[("BA_CYCLES_WORKER", PathBuf::from("blood"))]),
            || Ok(bundled_dir.join(CYCLES_WORKER_EXE)),
        )
        .unwrap_err();
        assert!(err.contains("BA_CYCLES_WORKER"), "{err}");
        assert!(err.contains(BLOOD_CYCLES_WORKER_EXE), "{err}");

        // Missing ba-blood-cycles-worker fails closed for BA_BLOOD_CYCLES=1.
        let err = cycles_runtime_with(
            std::slice::from_ref(&bundled_dir),
            env(&[("BA_BLOOD_CYCLES", PathBuf::from("1"))]),
            || Ok(bundled_dir.join(CYCLES_WORKER_EXE)),
        )
        .unwrap_err();
        assert!(err.contains("BA_BLOOD_CYCLES"), "{err}");
        assert!(err.contains(BLOOD_CYCLES_WORKER_EXE), "{err}");

        let _ = std::fs::remove_dir_all(&root);
    }
}
