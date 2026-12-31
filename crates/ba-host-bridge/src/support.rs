//! Shared engine runtime support moved from the retired daemon crate.

use std::path::{Path, PathBuf};
use std::time::Duration;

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
    #[allow(dead_code)]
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
    #[allow(dead_code)]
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
#[allow(dead_code)]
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


/// Per-frame stage labels shared by the farm launcher and renderer stall tracking.
pub(crate) const WAIT_STAGE: &str = "farm_wait";
pub(crate) const RESUME_STAGE: &str = "farm_resume";
