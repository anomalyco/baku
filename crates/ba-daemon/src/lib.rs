//! In-process Rust Blender daemon (RS-15).
//!
//! One `ba-daemon` process owns one in-process Blender 5.3 context (initialised on
//! the main thread), serves many Unix-socket clients, and executes commands through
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
//!   Prints `READY <socket>` once Blender is initialised, Cycles' compute device is resolved
//!   and the socket is bound (before serving). The socket
//!   directory is created 0700 and the socket is 0600.
//! * **Wire format** (ba-protocol): 4-byte big-endian length + JSON `Request` /
//!   `Response` / `ProgressEvent` frames over one Unix stream connection.
//! * **Auth**: when `--token` (or `BLENDER_AGENT_TOKEN`) is set, every request must carry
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
//! * **GPU when available**: `--gpu` (ba-daemon decides from BLENDER_AGENT_GPU, else config
//!   gpu, auto by default = when a usable GPU device exists). Without it Blender is
//!   initialised with `init_gpu = 0`: no Vulkan device, no OptiX context. With it the GPU
//!   module still initialises lazily, so an idle daemon holds no VRAM. session.info gpu (with
//!   its reason) reports the choice.
//!
//! `daemon.selftest` is an internal, spec-less diagnostic job (submit with
//! `"background": true`): it sleeps in steps, publishes progress and honours
//! cancellation, which lets queue/progress/cancel be tested without a GPU.
//! * **Idle shutdown**: with `idle_shutdown_secs > 0` (config, or
//!   `--idle-shutdown`), no client connections and no queued/running jobs, the
//!   actor returns, the engine is dropped (`ba_shutdown`) releasing VRAM, and the
//!   socket file disappears. `--idle-shutdown 0` disables it.
//!
//! All handlers run on the main thread; job control and progress are the only
//! cross-thread surface.

mod actor;
mod jobs;
mod server;

use ba_commands::handlers::config;
use ba_protocol::transport;
use blender_sys::BlenderEngine;
use server::{ActorMsg, Shared};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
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
    /// Initialise Blender's GPU backend (Vulkan/OptiX). Default: false (VRAM-free).
    pub gpu: bool,
    /// Overrides `config.idle_shutdown_secs`; `Some(Duration::ZERO)` disables idle shutdown.
    pub idle_shutdown: Option<Duration>,
    /// Config file to load/persist instead of the user default.
    pub config_path: Option<PathBuf>,
    /// Finished jobs kept for `job.list` / `job.status` before trimming.
    pub max_jobs_retained: usize,
    /// Optional log level override applied before the config file is loaded.
    pub log_level: Option<String>,
}

impl Default for ServerOptions {
    fn default() -> Self {
        Self {
            socket_path: PathBuf::from("/tmp/ba-default.sock"),
            session_id: "default".to_string(),
            token: None,
            gpu: false,
            idle_shutdown: None,
            config_path: None,
            max_jobs_retained: 256,
            log_level: None,
        }
    }
}

fn prepare_socket_path(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create {}: {}", parent.display(), e))?;
        let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
    }
    if path.exists() {
        match transport::connect(path) {
            Ok(_) => {
                return Err(format!(
                    "another ba-daemon is already listening on {}",
                    path.display()
                ));
            }
            Err(_) => {
                std::fs::remove_file(path)
                    .map_err(|e| format!("cannot remove stale socket {}: {}", path.display(), e))?;
            }
        }
    }
    Ok(())
}

/// NVIDIA's shader disk cache budget variable, read once when the driver loads.
pub const GL_SHADER_CACHE_SIZE_ENV: &str = "__GL_SHADER_DISK_CACHE_SIZE";

/// Value to export as [`GL_SHADER_CACHE_SIZE_ENV`] before Blender loads the GPU driver, or
/// `None` to leave the environment alone.
///
/// The driver default (1 GiB) is shared by every daemon on the machine; once other scenes'
/// shaders fill it, ours are evicted and each fresh daemon recompiles them (one measured
/// example: a 58-material contact sheet went from ~0.3 s to ~9 s per frame). An existing value
/// always wins, `config.gl_shader_cache_size = 0` keeps the driver default, and nothing is
/// exported unless an NVIDIA driver is present (`nvidia_present`; other drivers ignore it).
pub fn gl_shader_cache_size_default(
    current: Option<&std::ffi::OsStr>,
    configured: u64,
    nvidia_present: bool,
) -> Option<String> {
    match current {
        _ if !nvidia_present => None,
        Some(value) if !value.is_empty() => None,
        _ if configured == 0 => None,
        _ => Some(configured.to_string()),
    }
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
    let _ = ba_commands::BUILD.set((env!("BA_BUILD_COMMIT"), env!("BA_BUILD_DATE")));
    if let Some(path) = &opts.config_path {
        config::set_config_path_override(Some(path.clone()));
    }
    let socket_path = opts.socket_path.clone();
    prepare_socket_path(&socket_path)?;

    ba_commands::handlers::gpu::set_reason(if opts.gpu {
        "started with --gpu"
    } else {
        "started without --gpu"
    });
    // MAIN THREAD: single-init rule. Every later Blender call happens on this thread.
    let engine =
        BlenderEngine::init_default(opts.gpu).map_err(|e| format!("ba_init failed: {}", e))?;
    let started = actor::start(&engine, &opts);

    let listener = transport::bind(&socket_path)
        .map_err(|e| format!("cannot bind {}: {}", socket_path.display(), e))?;
    std::fs::set_permissions(&socket_path, std::fs::Permissions::from_mode(0o600))
        .map_err(|e| format!("cannot chmod {}: {}", socket_path.display(), e))?;
    println!("READY {}", socket_path.display());

    let queue = Arc::new(JobQueue::new(opts.max_jobs_retained));
    let session_id = opts.session_id.clone();
    let shared = Arc::new(Shared::new(
        session_id.clone(),
        queue.clone(),
        engine.version(),
        opts.gpu,
    ));
    ba_commands::handlers::jobs::install_backend(Arc::new(DaemonBackend::new(queue)));

    let (tx, rx) = mpsc::channel::<ActorMsg>();
    let accept_shared = Arc::clone(&shared);
    let accept_tx = tx.clone();
    let accept_opts = Arc::new(opts.clone());
    let accept_handle =
        thread::spawn(move || server::accept_loop(listener, accept_shared, accept_tx, accept_opts));

    let result = actor::run(engine, opts, started, Arc::clone(&shared), rx);

    shared.shutdown.store(true, Ordering::SeqCst);
    // Wake the blocking accept() loop immediately without polling.
    let _ = transport::connect(&socket_path);
    server::shutdown_streams(&shared);
    let _ = accept_handle.join();
    ba_commands::handlers::jobs::set_engine_ready(false);
    let _ = std::fs::remove_file(&socket_path);
    // Clean exit (session.shutdown, idle timeout, owner gone): drop this daemon's registry
    // entry, never one a restarted daemon wrote under the same session name. The entry lives
    // in the runtime root this daemon serves, so take it from the socket a supervisor chose
    // (`<root>/sockets/<id>.sock`), falling back to the env/default root a hand-started
    // daemon shares with its clients.
    let runtime_root = runtime_root_from_socket(&socket_path)
        .unwrap_or_else(|| ba_supervisor::resolve_runtime_root(None));
    ba_supervisor::session::remove_own_record(&runtime_root, &session_id, std::process::id());
    result
}

/// The runtime root a daemon's socket names: a supervisor binds `<root>/sockets/<id>.sock`
/// (and sets BLENDER_AGENT_RUNTIME_DIR to the same root). `None` for a socket elsewhere,
/// such as a supervisor's shortened /tmp path or a hand-set `--socket /tmp/x.sock`.
fn runtime_root_from_socket(socket_path: &Path) -> Option<PathBuf> {
    let dir = socket_path.parent()?;
    if !matches!(
        dir.file_name().and_then(|name| name.to_str()),
        Some("sockets" | "sessions")
    ) {
        return None;
    }
    dir.parent().map(Path::to_path_buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn a_socket_under_a_runtime_root_names_that_root() {
        assert_eq!(
            runtime_root_from_socket(Path::new("/custom/sockets/hero.sock")),
            Some(PathBuf::from("/custom"))
        );
        assert_eq!(
            runtime_root_from_socket(Path::new("/rt/blender-agent/sockets/hero.sock")),
            Some(PathBuf::from("/rt/blender-agent"))
        );
        // Not a supervisor layout (shortened path, or a hand-set socket file): no root.
        assert_eq!(
            runtime_root_from_socket(Path::new("/tmp/ba-501/0f2c.sock")),
            None
        );
        assert_eq!(
            runtime_root_from_socket(Path::new("/tmp/ba-default.sock")),
            None
        );
    }

    #[test]
    fn gl_shader_cache_size_defaults_only_when_unset() {
        let four_gib = ba_protocol::DEFAULT_GL_SHADER_CACHE_SIZE;
        assert_eq!(four_gib, 4_294_967_296);
        // Unset (or empty): the configured budget is exported.
        assert_eq!(
            gl_shader_cache_size_default(None, four_gib, true).as_deref(),
            Some("4294967296")
        );
        assert_eq!(
            gl_shader_cache_size_default(Some(OsStr::new("")), four_gib, true).as_deref(),
            Some("4294967296")
        );
        // An existing value is never overridden.
        assert_eq!(
            gl_shader_cache_size_default(Some(OsStr::new("1073741824")), four_gib, true),
            None
        );
        // 0 keeps the driver default.
        assert_eq!(gl_shader_cache_size_default(None, 0, true), None);
        // Without an NVIDIA driver the variable is never exported.
        assert_eq!(gl_shader_cache_size_default(None, four_gib, false), None);
    }

    #[test]
    fn config_default_requests_four_gib_shader_cache() {
        assert_eq!(
            ba_protocol::BaConfig::default().gl_shader_cache_size,
            4 * 1024 * 1024 * 1024
        );
    }
}
