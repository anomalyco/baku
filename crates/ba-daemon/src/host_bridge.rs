//! Host bridge for the pure-Blood `ba-daemon` executable.
//!
//! Owns the dedicated actor thread, `NativeEngine` lifetime, `LifeLock`,
//! diagnostics heartbeat, and `BKU1` / `BKU2` / legacy connection dispatch.
//! Exposed to `crates/ba-host-bridge` as plain Rust functions (zero new JSON).

use crate::server::{self, ActorMsg, InFlight, Shared, Work};
use crate::{
    DaemonBackend, JobQueue, ServerOptions, actor, daemon_diag_path, install_build_identity,
    renderer, runtime_dir_error, unclaimed_lease_from_env, write_daemon_diag,
};
use ba_commands::NativeEngine;
use ba_commands::handlers::config;
use ba_protocol::transport;
use ba_protocol::{PROTOCOL_VERSION, Request};
use ba_supervisor::boot::{self, Stage};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, LazyLock, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub const BOOT_SETUP: u32 = 0;
pub const BOOT_ENGINE: u32 = 1;
pub const BOOT_READY: u32 = 2;

fn parse_bool(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// Daemon version string (`BA_BUILD_VERSION`).
pub fn daemon_version() -> &'static str {
    env!("BA_BUILD_VERSION")
}

/// Daemon build id string (`BA_BUILD_COMMIT`), matching outgoing `Response::build`.
pub fn build_id() -> &'static str {
    server::build()
}

/// Emit a boot-stage marker matching `ba_supervisor::boot::enter`.
pub fn boot_stage(stage: u32) {
    match stage {
        BOOT_SETUP => boot::enter(Stage::Setup),
        BOOT_ENGINE => boot::enter(Stage::Blender),
        BOOT_READY => boot::enter(Stage::Socket),
        _ => {}
    }
}

/// Configure direct `libba_ffi`-linked Blood plugin support for this process.
/// Called ONLY from `crates/ba-host-bridge`, never from statically-linked binaries.
pub fn set_direct_host_info(supported: bool, abi_tag: u64) {
    ba_commands::handlers::blood::set_direct_host_info(supported, abi_tag);
}

/// Return the legacy renamed environment variable warning if any such env var is set.
pub fn renamed_env_notice_current() -> Option<String> {
    let names = std::env::vars_os().filter_map(|(name, _)| name.into_string().ok());
    crate::renamed_env_notice(names)
}

/// Populate `BA_CYCLES_WORKER` and `OCIO` from the discovered `lib/cycles` runtime
/// (including exe-relative `../lib/cycles`), matching `crates/ba-daemon/src/main.rs`.
pub fn seed_cycles_env() -> Result<(), String> {
    let Ok(runtime) = crate::cycles_runtime() else {
        return Ok(());
    };
    let active_worker_var = ["BA_CORE_CYCLES_WORKER", "BA_CYCLES_WORKER", "BA_CCL_WORKER"]
        .into_iter()
        .find_map(|key| {
            std::env::var_os(key)
                .filter(|v| !v.is_empty())
                .map(|v| (key, v))
        });
    let target_worker_var = match active_worker_var {
        None => Some("BA_CYCLES_WORKER"),
        Some((key, val)) if ba_core::cycles_live::is_blood_worker_selector(&val) => Some(key),
        Some(_) => None,
    };
    let need_ocio = std::env::var_os("OCIO").is_none_or(|v| v.is_empty());
    // SAFETY: called at single-threaded process startup before worker threads exist.
    unsafe {
        if let Some(key) = target_worker_var {
            std::env::set_var(key, &runtime.worker);
        }
        if need_ocio {
            std::env::set_var("OCIO", &runtime.ocio_config);
        }
    }
    Ok(())
}

/// Run the farm broker / helper entry point (`--farm-home`, `--farm-worker`, etc.).
pub fn farm_entry(argv: &[String]) -> i32 {
    #[cfg(feature = "farm")]
    {
        ba_core::perf_ring::global().configure(
            ba_core::perf_ring::PerfRole::Farm,
            ba_supervisor::resolve_runtime_root(None),
            "farm",
        );
        let res = if argv.is_empty() {
            crate::farm::entry()
        } else {
            crate::farm::entry_with_args(argv)
        };
        let _ = ba_core::perf_ring::global().flush(ba_core::perf_ring::FlushTrigger::Shutdown);
        if let Err(error) = res {
            eprintln!("ba-daemon: {error:#}");
            return 1;
        }
        0
    }
    #[cfg(not(feature = "farm"))]
    {
        let _ = argv;
        eprintln!("ba-daemon: built without farm support");
        1
    }
}

/// Run the isolated `--render-worker` entry point.
pub fn render_worker() -> i32 {
    if let Err(e) = crate::renderer::serve() {
        eprintln!("render worker: {e}");
        return 1;
    }
    0
}

fn trim_shader_cache(
    cache: &ba_supervisor::ShaderCache,
    size: u64,
) -> Result<(), ba_supervisor::SupervisorError> {
    if size == 0 {
        return Ok(());
    }
    let size = ba_supervisor::ShaderCache::spirv_budget(size);
    let report = cache.trim(size)?;
    if report.removed_entries > 0 {
        eprintln!(
            "shader cache {}: {} bytes over the SPIR-V share of {size}: removed {} entries ({} bytes)",
            cache.root.display(),
            report.bytes_before.saturating_sub(size),
            report.removed_entries,
            report.removed_bytes
        );
    }
    Ok(())
}

fn point_temp_at(dir: &Path) {
    // SAFETY: called during daemon startup before spawning the actor/connection threads.
    unsafe { std::env::set_var("TMPDIR", dir) };
    #[cfg(windows)]
    for name in ["TMP", "TEMP"] {
        // SAFETY: as above.
        unsafe { std::env::set_var(name, dir) };
    }
}

fn configure_cache(
    cache: &ba_supervisor::ShaderCache,
    mut size: u64,
    failure: Option<ba_supervisor::SupervisorError>,
    scratch: &Path,
) {
    let mut reason = failure.map(|e| e.to_string());
    let local = ba_supervisor::ShaderCache {
        root: scratch.join("shader-cache"),
    };
    let root = if size != 0 && reason.is_none() {
        &cache.root
    } else if let Err(error) = local.ensure() {
        let disabled = format!("session shader cache unavailable: {error}; disk caching disabled");
        reason = Some(match reason {
            Some(first) => format!("{first}; {disabled}"),
            None => disabled,
        });
        size = 0;
        scratch
    } else {
        &local.root
    };
    if let Some(reason) = reason {
        eprintln!(
            "shader cache: {reason}; using session scratch {}",
            root.display()
        );
        ba_commands::handlers::session::set_cache_fallback(root, reason);
    } else if ba_supervisor::ShaderCache::driver_paths(root)
        .iter()
        .any(|(key, path)| std::env::var_os(key).is_some_and(|v| v != path.as_os_str()))
    {
        eprintln!(
            "shader cache: overriding launcher cache paths with {}",
            root.display()
        );
    }
    for (name, value) in crate::shader_cache_env(
        root,
        size,
        ba_protocol::platform::gpu_vendor_present(ba_protocol::platform::GpuVendor::Nvidia),
    ) {
        // SAFETY: called during daemon startup before spawning the actor/connection threads.
        unsafe { std::env::set_var(name, value) };
    }
}

struct ActorReady {
    shared: Arc<Shared>,
    tx: Sender<ActorMsg>,
    had_restore: bool,
}

type ActorOutcome = (
    Result<Option<ba_supervisor::FileLock>, String>,
    Option<ba_supervisor::Permit>,
);

/// RAII guard for a pre-spawned connection count slot on `Shared::connections`.
/// Increment happens before `thread::Builder::spawn`; if `spawn` fails, dropping
/// the closure immediately decrements before returning `Err`.
#[cfg(unix)]
struct ConnGuard(Arc<Shared>);

#[cfg(unix)]
impl ConnGuard {
    fn enter(shared: &Arc<Shared>) -> Self {
        shared.connections.fetch_add(1, Ordering::SeqCst);
        Self(Arc::clone(shared))
    }
}

#[cfg(unix)]
impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.0.connections.fetch_sub(1, Ordering::SeqCst);
    }
}

struct LifeState {
    life: Option<Arc<ba_supervisor::LifeLock>>,
    watch_stop: Option<Sender<()>>,
    watch_handle: Option<JoinHandle<()>>,
    resumed_marked: bool,
}

struct DaemonHost {
    opts: Arc<ServerOptions>,
    shared: Arc<Shared>,
    tx: Sender<ActorMsg>,
    had_restore: bool,
    registered: AtomicBool,
    actor_finished: Arc<AtomicBool>,
    teardown_done: Mutex<bool>,
    diag_path: PathBuf,
    diag_pid: AtomicU64,
    peak_rss: Arc<AtomicU64>,
    diag_stop: Arc<AtomicBool>,
    diag_handle: Mutex<Option<JoinHandle<()>>>,
    actor_handle: Mutex<Option<JoinHandle<ActorOutcome>>>,
    life_state: Mutex<LifeState>,
    shader_cache: Option<(ba_supervisor::ShaderCache, u64)>,
}

static HOSTS: LazyLock<Mutex<HashMap<u64, Arc<DaemonHost>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static NEXT_HOST_ID: AtomicU64 = AtomicU64::new(1);

fn get_host(handle: u64) -> Result<Arc<DaemonHost>, String> {
    HOSTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&handle)
        .cloned()
        .ok_or_else(|| format!("unknown or freed daemon handle {handle}"))
}

fn spawn_life_watcher(life: Arc<ba_supervisor::LifeLock>) -> (Sender<()>, JoinHandle<()>) {
    let (stop_tx, stop_rx) = mpsc::channel::<()>();
    let handle = thread::spawn(move || {
        while let Err(mpsc::RecvTimeoutError::Timeout) = stop_rx.recv_timeout(crate::WATCH_TICK) {
            if !life.still_at_path() {
                eprintln!(
                    "ba-daemon: the session lock file {} was removed or replaced; exiting without touching the session's files",
                    life.path().display()
                );
                // SAFETY: matches `watch_session_files` in `lib.rs`; exit without running
                // destructors that might remove files belonging to a successor daemon.
                unsafe { libc::_exit(3) };
            }
        }
    });
    (stop_tx, handle)
}

/// Create a daemon host, initialize `NativeEngine` on a dedicated actor thread,
/// and wait until the engine is ready before returning a handle `>= 1`.
pub fn daemon_new(opts_kv: &[(String, String)]) -> Result<u64, String> {
    let mut opts = ServerOptions {
        token: std::env::var("BAKU_TOKEN")
            .ok()
            .filter(|token| !token.is_empty()),
        ..ServerOptions::default()
    };
    let mut extensions = ba_ext::Policy::default();
    let mut socket: Option<PathBuf> = None;
    let mut in_process_gpu = false;
    let mut park_on_idle = false;
    let mut gpu_opt: Option<bool> = None;
    let mut gpu_reason_opt: Option<String> = None;

    for (k, v) in opts_kv {
        match k.as_str() {
            "socket" if !v.is_empty() => socket = Some(PathBuf::from(v)),
            "session" if !v.is_empty() => opts.session_id = v.clone(),
            "token" => opts.token = Some(v.clone()),
            "has_token" if parse_bool(v) && opts.token.is_none() => {
                opts.token = Some(String::new());
            }
            "gpu" if !v.trim().is_empty() => gpu_opt = Some(parse_bool(v)),
            "gpu_reason" if !v.trim().is_empty() => gpu_reason_opt = Some(v.clone()),
            "in_process_gpu" => in_process_gpu = parse_bool(v),
            "idle_shutdown_secs" | "idle_shutdown" if !v.trim().is_empty() => {
                let secs = v
                    .trim()
                    .parse::<u64>()
                    .map_err(|_| format!("invalid idle_shutdown_secs value '{v}'"))?;
                opts.idle_shutdown = Some(Duration::from_secs(secs));
            }
            "config" if !v.is_empty() => opts.config_path = Some(PathBuf::from(v)),
            "park_on_idle" => park_on_idle = parse_bool(v),
            "max_jobs" if !v.trim().is_empty() => {
                let count = v
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| format!("invalid max_jobs value '{v}'"))?;
                opts.max_jobs_retained = count.max(8);
            }
            "log_level" if !v.is_empty() => opts.log_level = Some(v.clone()),
            "runtime_root" if !v.is_empty() => {
                opts.runtime_root = ba_supervisor::resolve_runtime_root(Some(Path::new(v)));
            }
            "no_default_extensions" | "no_default_exts" => {
                if parse_bool(v) {
                    extensions.defaults_enabled = false;
                }
            }
            "disable_extension" | "disable_ext" if !v.is_empty() => {
                extensions.disable(v).map_err(|e| e.to_string())?;
            }
            _ => {}
        }
    }

    if in_process_gpu {
        if gpu_opt == Some(false) && gpu_reason_opt.as_deref() == Some("--no-gpu") {
            return Err("--in-process-gpu conflicts with --no-gpu".into());
        }
        gpu_opt = Some(true);
        gpu_reason_opt = Some("--in-process-gpu".into());
    }

    extensions.set_process();
    opts.socket_path = socket
        .unwrap_or_else(|| ba_supervisor::socket_path_for(&opts.runtime_root, &opts.session_id));
    if let Err(error) = ba_supervisor::check_socket_path(&opts.socket_path, &opts.runtime_root) {
        return Err(format!("{error}. {}", error.hint()));
    }

    ba_commands::handlers::gpu::mark_daemon_process();
    ba_commands::handlers::jobs::reset_stopping();
    install_build_identity();
    ba_core::perf_ring::global().configure(
        ba_core::perf_ring::PerfRole::Daemon,
        &opts.runtime_root,
        &opts.session_id,
    );

    if let Some(path) = &opts.config_path {
        config::set_config_path_override(Some(path.clone()));
    }
    let (loaded_cfg, _) = config::load_config();
    let gpu_flag = gpu_opt.map(|enabled| {
        let reason = gpu_reason_opt
            .unwrap_or_else(|| if enabled { "--gpu" } else { "--no-gpu" }.to_string());
        (enabled, reason)
    });
    let cli_override = in_process_gpu
        || match &gpu_flag {
            Some((false, flag)) if flag == "--no-gpu" => true,
            Some((true, flag)) if flag == "--gpu" => {
                std::env::var("BAKU_GPU").ok().as_deref() != Some("1")
            }
            _ => false,
        };
    let mut gpu = match gpu_flag {
        Some((enabled, reason)) => ba_protocol::GpuDecision { enabled, reason },
        None => loaded_cfg.gpu_decision(ba_protocol::platform::usable_gpu_device),
    };
    if !cli_override
        && let Ok(reason) = std::env::var(ba_protocol::platform::ENV_GPU_REASON)
        && !reason.trim().is_empty()
    {
        gpu.reason = reason;
    }
    opts.gpu = gpu.enabled;
    ba_commands::handlers::gpu::set_reason(gpu.reason);
    ba_commands::handlers::gpu::remember_session(
        &opts.session_id,
        ba_supervisor::life_lock_path(&opts.runtime_root, &opts.session_id),
    );

    let shader_cache = ba_supervisor::ShaderCache::resolve(&loaded_cfg, &opts.runtime_root);
    let cache_size = loaded_cfg.shader_cache_size;
    let cache_failure = trim_shader_cache(&shader_cache, cache_size).err();
    let persistent_cache = cache_size > 0 && cache_failure.is_none();

    // Acquire the session's life lock before touching scratch or checkpoints,
    // matching `serve_in_runtime`.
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

    let scratch_path = ba_commands::state::session_dir(
        &ba_protocol::platform::scratch_dir_in(&opts.runtime_root),
        &opts.session_id,
    );
    let scratch = ba_supervisor::OwnedDir::create(&scratch_path)
        .map_err(|e| runtime_dir_error("create", &scratch_path, e))?;
    point_temp_at(scratch.path());
    configure_cache(&shader_cache, cache_size, cache_failure, scratch.path());

    let local_gpu = in_process_gpu && opts.gpu;
    let opts_arc = Arc::new(opts.clone());
    let actor_finished = Arc::new(AtomicBool::new(false));
    let actor_finished_thread = Arc::clone(&actor_finished);
    let (ready_tx, ready_rx) = mpsc::channel::<Result<ActorReady, String>>();

    let actor_handle = thread::Builder::new()
        .name("ba-daemon-actor".into())
        .spawn(move || {
            let runtime_root = opts.runtime_root.clone();
            ba_protocol::platform::with_runtime_dir(&runtime_root, move || {
                let init = (|| -> Result<_, String> {
                    let (policy, _) = config::load_config();
                    policy.validate_host_policy()?;
                    let parked_gpu =
                        ba_supervisor::parking::worker_gpu(&opts.runtime_root, &opts.session_id)?;
                    let mut restore =
                        ba_supervisor::parking::document(&opts.runtime_root, &opts.session_id)?;
                    if restore.is_none() && std::env::var_os("BAKU_REQUIRE_CHECKPOINT").is_some() {
                        return Err(
                            "SESSION_RESTORE_FAILED: the requested checkpoint is no longer available"
                                .into(),
                        );
                    }
                    if let Some((_, meta)) = &restore {
                        if meta["build"]["commit"] != env!("BA_BUILD_COMMIT")
                            && !(meta["dirty"] == false
                                && meta["upgrade_to"] == env!("BA_BUILD_COMMIT"))
                        {
                            return Err(
                                "SESSION_RESTORE_FAILED: checkpoint needs the original daemon build"
                                    .into(),
                            );
                        }
                        config::restore_session_overrides(
                            serde_json::from_value(meta["overrides"].clone())
                                .map_err(|e| e.to_string())?,
                        )?;
                    }
                    boot::enter(Stage::Blender);
                    let permit = local_gpu
                        .then(|| {
                            ba_supervisor::Permit::acquire_with_prefix(
                                policy.max_gpu_sessions,
                                &ba_supervisor::gpu_slot_prefix(&policy),
                            )
                        })
                        .transpose()?;
                    let mut engine = NativeEngine::init_default(local_gpu)
                        .map_err(|e| format!("ba_init failed: {e}"))?;
                    if !local_gpu {
                        ba_commands::handlers::gpu::renderer_state(
                            json!({
                                "enabled": opts.gpu,
                                "backend": if opts.gpu { "lazy" } else { "NONE" },
                                "cycles_device": if opts.gpu { policy.cycles_device.as_str() } else { "CPU" },
                            }),
                            None,
                        );
                        if opts.gpu {
                            ba_commands::render_executor::install(Some(Box::new(
                                renderer::Local::new(&opts),
                            )));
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
                    let had_restore = restore.is_some();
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
                            ba_supervisor::parking::resolve_previews(
                                row,
                                dir,
                                Some(&state.scratch_dir),
                            )
                            .map_err(retained)?;
                        }
                        ba_commands::checkpoint::restore(dir, meta, &mut engine, &mut state)
                            .and_then(|()| queue.restore(&meta["job_history"]))
                            .and_then(|()| state.inputs.rebase(&engine).map_err(|e| e.message))
                            .map_err(retained)?;
                    }

                    let (tasks_root, tasks_session) =
                        (opts.runtime_root.clone(), opts.session_id.clone());
                    queue.on_end(Box::new(move |job_id, job_state| {
                        if config::live_config().is_none_or(|(_, cfg)| cfg.tasks)
                            && let Err(error) = ba_supervisor::tasks::Store::new(&tasks_root)
                                .job_ended(&tasks_session, job_id, job_state)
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
                        opts.session_id.clone(),
                        queue.clone(),
                        engine.version(),
                        opts.gpu,
                        parked_gpu,
                        unclaimed_lease,
                    ));
                    shared
                        .producer_generation
                        .store(state.producer_generation(), Ordering::Release);
                    ba_commands::handlers::jobs::install_backend(Arc::new(DaemonBackend::new(
                        queue,
                    )));
                    let (tx, rx) = mpsc::channel::<ActorMsg>();
                    let _ = shared.actor_wake.set(tx.clone());
                    Ok((permit, engine, started, state, shared, tx, rx, had_restore))
                })();

                let (permit, engine, started, state, shared, tx, rx, had_restore) = match init {
                    Ok(v) => v,
                    Err(err) => {
                        actor_finished_thread.store(true, Ordering::SeqCst);
                        let _ = ready_tx.send(Err(err.clone()));
                        return (Err(err), None);
                    }
                };

                if ready_tx
                    .send(Ok(ActorReady {
                        shared: Arc::clone(&shared),
                        tx,
                        had_restore,
                    }))
                    .is_err()
                {
                    actor_finished_thread.store(true, Ordering::SeqCst);
                    drop(permit);
                    ba_commands::render_executor::install(None);
                    return (Ok(None), None);
                }

                let result = actor::run(
                    engine,
                    opts,
                    started,
                    state,
                    Arc::clone(&shared),
                    rx,
                    park_on_idle,
                );
                actor_finished_thread.store(true, Ordering::SeqCst);
                // Signal the Blood accept loop to exit without setting stop_requested
                // or disturbing shared.parking(); teardown() drops permit and
                // uninstalls render_executor after write_daemon_diag, matching lib.rs.
                shared.shutdown.store(true, Ordering::SeqCst);
                (result, permit)
            })
        })
        .map_err(|e| format!("failed to spawn ba-daemon actor thread: {e}"))?;

    let ready = match ready_rx.recv() {
        Ok(Ok(ready)) => ready,
        Ok(Err(err)) => {
            let _ = actor_handle.join();
            if let Ok(life) = Arc::try_unwrap(life) {
                life.release();
            }
            return Err(err);
        }
        Err(_) => {
            let _ = actor_handle.join();
            if let Ok(life) = Arc::try_unwrap(life) {
                life.release();
            }
            return Err("ba-daemon actor thread exited during initialization".into());
        }
    };

    let diag_stop = Arc::new(AtomicBool::new(false));
    let diag_handle = {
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

    let host = Arc::new(DaemonHost {
        opts: opts_arc,
        shared: ready.shared,
        tx: ready.tx,
        had_restore: ready.had_restore,
        registered: AtomicBool::new(false),
        actor_finished,
        teardown_done: Mutex::new(false),
        diag_path,
        diag_pid: AtomicU64::new(u64::from(diag_pid)),
        peak_rss,
        diag_stop,
        diag_handle: Mutex::new(diag_handle),
        actor_handle: Mutex::new(Some(actor_handle)),
        life_state: Mutex::new(LifeState {
            life: Some(life),
            watch_stop: None,
            watch_handle: None,
            resumed_marked: false,
        }),
        shader_cache: persistent_cache.then_some((shader_cache, cache_size)),
    });

    let id = NEXT_HOST_ID.fetch_add(1, Ordering::Relaxed);
    HOSTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(id, host);
    Ok(id)
}

/// Complete session registration once the Blood daemon has bound its socket:
/// ensure the life lock is held, mark any restored checkpoint resumed, refresh
/// the diag record, and start watching the life lock file.
pub fn daemon_register_session(handle: u64, pid: u32) -> Result<(), String> {
    let host = get_host(handle)?;
    let pid = if pid == 0 { std::process::id() } else { pid };
    host.diag_pid.store(u64::from(pid), Ordering::Relaxed);
    let rss = ba_supervisor::residency::memory::rss().unwrap_or(0);
    let peak = host.peak_rss.load(Ordering::Relaxed).max(rss);
    host.peak_rss.store(peak, Ordering::Relaxed);
    write_daemon_diag(&host.diag_path, pid, rss, peak, false);

    let mut state = host.life_state.lock().unwrap_or_else(|e| e.into_inner());
    if state.life.is_none() {
        let lock_path =
            ba_supervisor::life_lock_path(&host.opts.runtime_root, &host.opts.session_id);
        let life = ba_supervisor::LifeLock::acquire(&lock_path)
            .map_err(|e| runtime_dir_error("lock", &lock_path, e))?;
        state.life = Some(Arc::new(life));
    }
    if host.had_restore && !state.resumed_marked {
        ba_supervisor::parking::resumed(&host.opts.runtime_root, &host.opts.session_id)?;
        state.resumed_marked = true;
    }
    if state.watch_handle.is_none()
        && let Some(life) = &state.life
    {
        let (stop_tx, watch_handle) = spawn_life_watcher(Arc::clone(life));
        state.watch_stop = Some(stop_tx);
        state.watch_handle = Some(watch_handle);
    }
    host.registered.store(true, Ordering::SeqCst);
    Ok(())
}

impl DaemonHost {
    /// Ordered, idempotent teardown matching `crates/ba-daemon/src/lib.rs`.
    /// Both `daemon_unregister_session` and `daemon_free` call this so
    /// `actor_handle.join()` always completes before touching the socket,
    /// parking state, session record, or `LifeLock`.
    fn teardown(&self) -> Result<(), String> {
        let mut done = self.teardown_done.lock().unwrap_or_else(|e| e.into_inner());
        if *done {
            return Ok(());
        }
        *done = true;

        let registered = self.registered.load(Ordering::SeqCst);

        // 1. Join the actor thread first (requesting shutdown only if still running).
        let actor_handle = self
            .actor_handle
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        let (clean_exit, handoff, permit) = match actor_handle {
            Some(handle) => {
                if !handle.is_finished() {
                    request_shutdown_inner(self);
                }
                match handle.join() {
                    Ok((Ok(handoff), permit)) => (true, handoff, permit),
                    Ok((Err(_), permit)) => (false, None, permit),
                    Err(_) => (false, None, None),
                }
            }
            None => (false, None, None),
        };

        // 2. Stop and join diag heartbeat, then write final diag record.
        self.diag_stop.store(true, Ordering::Relaxed);
        let diag_handle = self
            .diag_handle
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(handle) = diag_handle
            && handle.join().is_err()
        {
            eprintln!("[baku] diagnostics heartbeat thread panicked");
        }
        if registered {
            let final_rss = ba_supervisor::residency::memory::rss().unwrap_or(0);
            let final_peak = self.peak_rss.load(Ordering::Relaxed).max(final_rss);
            let pid = self.diag_pid.load(Ordering::Relaxed) as u32;
            write_daemon_diag(&self.diag_path, pid, final_rss, final_peak, clean_exit);
        }

        // 3. Release GPU residency permit and uninstall render executor.
        drop(permit);
        ba_commands::render_executor::install(None);

        // 4. Stop the life-lock watcher BEFORE removing the socket file.
        let (watch_stop, watch_handle, life) = {
            let mut state = self.life_state.lock().unwrap_or_else(|e| e.into_inner());
            (
                state.watch_stop.take(),
                state.watch_handle.take(),
                state.life.take(),
            )
        };
        drop(watch_stop);
        if let Some(handle) = watch_handle {
            let _ = handle.join();
        }

        // 5. Close active streams and mark engine not ready.
        self.shared.shutdown.store(true, Ordering::SeqCst);
        server::shutdown_streams(&self.shared);
        ba_commands::handlers::jobs::set_engine_ready(false);

        // 6. Remove socket file only if we actually registered/bound it.
        if registered {
            let _ = std::fs::remove_file(&self.opts.socket_path);
        }

        // 7. Close parking checkpoint (and rotate farm) only on a registered,
        //    non-parking, clean exit. Failed bind or idle park preserves it.
        let mut err: Option<String> = None;
        if registered && !self.shared.parking() && clean_exit {
            if let Err(e) =
                ba_supervisor::parking::close(&self.opts.runtime_root, &self.opts.session_id)
            {
                err = Some(e);
            }
            #[cfg(feature = "farm")]
            if self
                .shared
                .config
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .is_some_and(|cfg| cfg.farm)
                && let Err(e) =
                    ba_supervisor::farm::rotate(&self.opts.runtime_root, &self.opts.session_id)
                && err.is_none()
            {
                err = Some(e.to_string());
            }
        }

        // 8. Remove session record only if registered.
        if registered {
            ba_supervisor::session::remove_own_record(
                &self.opts.runtime_root,
                &self.opts.session_id,
            );
        }

        // 9. Release the session's life lock.
        if let Some(life) = life
            && let Ok(life) = Arc::try_unwrap(life)
        {
            life.release();
        }

        // 10. Flush perf ring, then finally drop the park handoff guard.
        let _ = ba_core::perf_ring::global().flush(ba_core::perf_ring::FlushTrigger::Shutdown);
        drop(handoff);

        if let Some((cache, size)) = &self.shader_cache
            && let Err(error) = trim_shader_cache(cache, *size)
        {
            eprintln!("shader cache {}: {error}", cache.root.display());
        }

        match err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

/// Run the full ordered session teardown (idempotent; joins the actor first).
pub fn daemon_unregister_session(handle: u64) -> Result<(), String> {
    let host = get_host(handle)?;
    host.teardown()
}

pub fn daemon_shutdown_flag(handle: u64) -> bool {
    let Ok(host) = get_host(handle) else {
        return true;
    };
    host.shared.shutdown.load(Ordering::SeqCst) || host.shared.stopping()
}

pub fn daemon_request_shutdown(handle: u64) {
    let Ok(host) = get_host(handle) else {
        return;
    };
    request_shutdown_inner(&host);
}

fn request_shutdown_inner(host: &DaemonHost) {
    if host.actor_finished.load(Ordering::SeqCst) {
        host.shared.shutdown.store(true, Ordering::SeqCst);
        return;
    }
    let committed = host
        .shared
        .upgrade_committed
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let preserve_park = *committed || host.shared.parking();
    if !preserve_park {
        host.shared.stop_requested.store(true, Ordering::SeqCst);
    }
    drop(committed);
    host.shared.shutdown.store(true, Ordering::SeqCst);
    if !preserve_park {
        host.shared.queue.cancel_running();
        ba_commands::handlers::jobs::stop_all();
    }
    let _ = host.tx.send(ActorMsg::Wake);
}

pub fn daemon_active_jobs(handle: u64) -> u64 {
    let Ok(host) = get_host(handle) else {
        return 0;
    };
    (host.shared.queue.pending() + host.shared.queue.running()) as u64
}

pub fn daemon_active_conns(handle: u64) -> u64 {
    let Ok(host) = get_host(handle) else {
        return 0;
    };
    host.shared.connections.load(Ordering::SeqCst) as u64
}

pub fn daemon_idle_secs(handle: u64) -> u64 {
    let Ok(host) = get_host(handle) else {
        return 0;
    };
    if let Some(d) = host.opts.idle_shutdown {
        return d.as_secs();
    }
    host.shared
        .config
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |cfg| cfg.idle_shutdown_secs)
}

pub fn daemon_last_activity_ms_ago(handle: u64) -> u64 {
    let Ok(host) = get_host(handle) else {
        return 0;
    };
    u64::try_from(host.shared.idle_for().as_millis()).unwrap_or(u64::MAX)
}

pub fn daemon_touch_activity(handle: u64) {
    if get_host(handle).is_ok() {
        ba_commands::handlers::session::mark_work();
    }
}

pub fn daemon_unclaimed_expired(handle: u64) -> bool {
    let Ok(host) = get_host(handle) else {
        return false;
    };
    host.shared
        .unclaimed()
        .is_some_and(|deadline| Instant::now() >= deadline)
}

pub fn daemon_producer_gen(handle: u64) -> u64 {
    let Ok(host) = get_host(handle) else {
        return 0;
    };
    host.shared.producer_generation.load(Ordering::Acquire)
}

pub fn daemon_conn_enter(handle: u64) {
    if let Ok(host) = get_host(handle) {
        host.shared.connections.fetch_add(1, Ordering::SeqCst);
    }
}

pub fn daemon_conn_leave(handle: u64) {
    if let Ok(host) = get_host(handle) {
        let _ = host
            .shared
            .connections
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| {
                Some(n.saturating_sub(1))
            });
    }
}

pub fn daemon_life_lock_ok(handle: u64) -> bool {
    let Ok(host) = get_host(handle) else {
        return false;
    };
    let state = host.life_state.lock().unwrap_or_else(|e| e.into_inner());
    state.life.as_ref().is_some_and(|life| life.still_at_path())
}

fn decode_bku1_request(op: u8, id: u32, body: &[u8]) -> Result<ba_ui_rpc::binary::Request, String> {
    let len = u32::try_from(body.len()).map_err(|_| "BKU1 request body exceeds u32::MAX")?;
    let mut header = [op, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    header[4..8].copy_from_slice(&id.to_le_bytes());
    header[8..12].copy_from_slice(&len.to_le_bytes());
    let mut input = header.as_slice().chain(body);
    ba_ui_rpc::binary::Request::read(&mut input, ba_protocol::watch::HEADER)
        .map_err(|e| e.to_string())
}

/// Validate a `BKU1` request envelope/body without dispatching it.
pub fn daemon_bku1_validate(op: u8, id: u32, body: &[u8]) -> Result<(), String> {
    decode_bku1_request(op, id, body).map(|_| ())
}

/// Dispatch an already-authenticated unary `BKU1` request and return the raw
/// `BKU1` reply frame bytes.
pub fn daemon_bku1_dispatch(handle: u64, op: u8, id: u32, body: &[u8]) -> Result<Vec<u8>, String> {
    let host = get_host(handle)?;
    let req = decode_bku1_request(op, id, body)?;
    let (server_end, mut client_end) =
        transport::pair().map_err(|e| format!("socketpair failed: {e}"))?;
    let captured = thread::scope(|scope| -> io::Result<Vec<u8>> {
        let reader = scope.spawn(move || -> io::Result<Vec<u8>> {
            let mut buf = Vec::new();
            client_end.read_to_end(&mut buf)?;
            Ok(buf)
        });
        server::binary_dispatch_call(&server_end, &host.shared, &host.tx, &host.opts, id, req.call);
        drop(server_end);
        reader
            .join()
            .map_err(|_| io::Error::other("BKU1 capture reader panicked"))?
    })
    .map_err(|e| format!("BKU1 dispatch I/O failed: {e}"))?;
    Ok(captured)
}

/// Dispatch an already-authenticated streaming `BKU1` request on `fd`.
/// Takes ownership of `fd` ONLY when returning `Ok(())`.
pub fn daemon_bku1_stream_fd(
    handle: u64,
    fd: i32,
    op: u8,
    id: u32,
    body: &[u8],
) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::fd::FromRawFd;
        if fd < 0 {
            return Err(format!("invalid fd {fd}"));
        }
        let host = get_host(handle)?;
        let req = decode_bku1_request(op, id, body)?;
        let shared = Arc::clone(&host.shared);
        let tx = host.tx.clone();
        let opts = Arc::clone(&host.opts);
        let conn_guard = ConnGuard::enter(&shared);
        thread::Builder::new()
            .name("ba-bku1-stream".into())
            .spawn(move || {
                let _conn_guard = conn_guard;
                // SAFETY: caller transferred ownership of valid open socket `fd` on Ok(()).
                let stream = unsafe { transport::Stream::from_raw_fd(fd) };
                let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
                let tracked = stream.try_clone().ok().map(Arc::new);
                let conn_id = tracked.as_ref().map(|s| {
                    let cid = shared.next_conn.fetch_add(1, Ordering::SeqCst);
                    shared
                        .streams
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(cid, Arc::clone(s));
                    cid
                });
                server::binary_dispatch_call(&stream, &shared, &tx, &opts, id, req.call);
                if let Some(cid) = conn_id {
                    shared
                        .streams
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(&cid);
                }
            })
            .map(|_| ())
            .map_err(|e| format!("failed to spawn BKU1 stream thread: {e}"))
    }
    #[cfg(not(unix))]
    {
        let _ = (handle, fd, op, id, body);
        Err("daemon_bku1_stream_fd is only supported on Unix".into())
    }
}

/// Serve a `BKU2` connection on `fd` (magic already consumed by caller).
/// Takes ownership of `fd` ONLY when returning `Ok(())`.
pub fn daemon_serve_bku2_fd(handle: u64, fd: i32) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::fd::FromRawFd;
        if fd < 0 {
            return Err(format!("invalid fd {fd}"));
        }
        let host = get_host(handle)?;
        let shared = Arc::clone(&host.shared);
        let tx = host.tx.clone();
        let opts = Arc::clone(&host.opts);
        let conn_guard = ConnGuard::enter(&shared);
        thread::Builder::new()
            .name("ba-bku2-conn".into())
            .spawn(move || {
                let _conn_guard = conn_guard;
                // SAFETY: caller transferred ownership of valid open socket `fd` on Ok(()).
                let writer = unsafe { transport::Stream::from_raw_fd(fd) };
                let _ = writer.set_write_timeout(Some(Duration::from_secs(30)));
                let Ok(reader) = writer.try_clone().map(Arc::new) else {
                    return;
                };
                let conn_id = shared.next_conn.fetch_add(1, Ordering::SeqCst);
                shared
                    .streams
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(conn_id, Arc::clone(&reader));
                server::bku2_session::serve_direct(&writer, &reader, &shared, &tx, &opts);
                shared
                    .streams
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&conn_id);
            })
            .map(|_| ())
            .map_err(|e| format!("failed to spawn BKU2 connection thread: {e}"))
    }
    #[cfg(not(unix))]
    {
        let _ = (handle, fd);
        Err("daemon_serve_bku2_fd is only supported on Unix".into())
    }
}

/// Serve a legacy framed connection on `fd`, chaining already-read `preface`
/// bytes ahead of the first frame read. Takes ownership of `fd` ONLY on `Ok(())`.
pub fn daemon_serve_legacy_fd(handle: u64, fd: i32, preface: &[u8]) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::fd::FromRawFd;
        if fd < 0 {
            return Err(format!("invalid fd {fd}"));
        }
        let host = get_host(handle)?;
        let shared = Arc::clone(&host.shared);
        let tx = host.tx.clone();
        let opts = Arc::clone(&host.opts);
        let preface = preface.to_vec();
        let conn_guard = ConnGuard::enter(&shared);
        thread::Builder::new()
            .name("ba-legacy-conn".into())
            .spawn(move || {
                let _conn_guard = conn_guard;
                // SAFETY: caller transferred ownership of valid open socket `fd` on Ok(()).
                let stream = unsafe { transport::Stream::from_raw_fd(fd) };
                server::connection_loop_with_preface(stream, shared, tx, opts, Some(preface), true);
            })
            .map(|_| ())
            .map_err(|e| format!("failed to spawn legacy connection thread: {e}"))
    }
    #[cfg(not(unix))]
    {
        let _ = (handle, fd, preface);
        Err("daemon_serve_legacy_fd is only supported on Unix".into())
    }
}

/// Dispatch `program.run` directly to the daemon actor for a pre-compiled Blood
/// plugin. Returns packed key/value pairs (for BSL1 encoding by the caller).
pub fn daemon_run_blood_direct(
    handle: u64,
    plugin: &str,
    args_kv: &[(String, String)],
    opts_kv: &[(String, String)],
) -> Result<Vec<String>, String> {
    let host = get_host(handle)?;
    let mut params = Map::new();
    params.insert("plugin".into(), Value::String(plugin.to_owned()));
    if !args_kv.is_empty() {
        let encoded: Vec<String> = args_kv.iter().map(|(k, v)| format!("{k}={v}")).collect();
        params.insert("args".into(), json!(encoded));
    }
    let mut inputs = Vec::new();
    for (k, v) in opts_kv {
        match k.as_str() {
            "cwd" | "root" if !v.is_empty() => {
                params.insert("cwd".into(), Value::String(v.clone()));
            }
            "denoise" => {
                params.insert("denoise".into(), Value::Bool(parse_bool(v)));
            }
            "include_qa" | "qa" => {
                params.insert("include_qa".into(), Value::Bool(parse_bool(v)));
            }
            "input" | "in" | "open" if !v.is_empty() => {
                inputs.push(v.clone());
            }
            _ => {}
        }
    }
    if !inputs.is_empty() {
        params.insert("inputs".into(), json!(inputs));
    }

    let req = Request {
        id: Some("blood-direct".into()),
        cmd: "program.run".into(),
        params: Value::Object(params),
        token: host.opts.token.clone(),
        protocol: PROTOCOL_VERSION,
        extensions: None,
    };
    let _in_flight = InFlight::new(&host.shared).map_err(|e| e.message)?;
    if host.shared.stopping() {
        return Err(server::stopping_error().message);
    }
    let admitted = server::admit(&req).map_err(|e| format!("{}: {}", e.code.as_str(), e.message))?;
    let (reply_tx, reply_rx) = mpsc::channel();
    let gone = Arc::new(AtomicBool::new(false));
    {
        let _gate = host.shared.job_gate.lock().unwrap_or_else(|e| e.into_inner());
        host.shared.claim("program.run");
        host.tx
            .send(ActorMsg::Dispatch {
                req: Box::new(req),
                work: Work::Command(admitted.queued()),
                reply: reply_tx,
                gone,
                scene_replace: false,
            })
            .map_err(|_| server::stopping_error().message)?;
    }
    let resp = reply_rx
        .recv()
        .map_err(|_| server::stopping_error().message)?;
    if !resp.ok {
        let msg = resp
            .error
            .map(|e| format!("{}: {}", e.code.as_str(), e.message))
            .unwrap_or_else(|| "program.run failed".into());
        return Err(msg);
    }
    let res = resp.result.unwrap_or(Value::Null);
    let rev = *host
        .shared
        .scene_revision
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut out = vec![
        "ok".into(),
        "1".into(),
        "backend".into(),
        res.get("backend")
            .and_then(Value::as_str)
            .unwrap_or("direct-engine")
            .to_owned(),
        "dlopen_exec_ms".into(),
        res["dlopen_exec_ms"].as_f64().unwrap_or(0.0).to_string(),
        "sync_ms".into(),
        res["sync_ms"].as_f64().unwrap_or(0.0).to_string(),
        "flush_ms".into(),
        res["flush_ms"]
            .as_f64()
            .or_else(|| res["sync_ms"].as_f64())
            .unwrap_or(0.0)
            .to_string(),
        "render_ms".into(),
        res["render_ms"].as_f64().unwrap_or(0.0).to_string(),
        "scene_revision".into(),
        rev.to_string(),
    ];
    if let Some(pid) = res["worker_pid"].as_u64() {
        out.push("worker_pid".into());
        out.push(pid.to_string());
    }
    Ok(out)
}

/// Shut down and release a daemon host cleanly.
pub fn daemon_free(handle: u64) {
    let Some(host) = HOSTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&handle)
    else {
        return;
    };
    if let Err(e) = host.teardown() {
        eprintln!("ba-daemon: cleanup error: {e}");
    }
}
