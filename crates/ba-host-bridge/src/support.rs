//! Shared engine runtime support moved from the retired daemon crate.

use ba_commands::engine_os;
use ba_core::engine_abi::cp_hook::{
    self, CP_GPU_SLOT_IDLE_CHECK, CP_GPU_SLOT_IDLE_DROP, CP_GPU_SLOT_IDLE_REG, CP_MEMORY_INFO,
    CP_PERMIT_ACQUIRE, CP_PERMIT_OP, CP_SHADER_CACHE,
};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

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
    /// (`engine_os::resolve_runtime_root`: BAKU_RUNTIME_DIR, else ~/.baku).
    pub runtime_root: PathBuf,
    /// Optional log level override applied before the config file is loaded.
    pub log_level: Option<String>,
}

impl Default for ServerOptions {
    fn default() -> Self {
        Self {
            socket_path: engine_os::socket_path_for(
                &engine_os::resolve_runtime_root(None),
                "default",
            ),
            session_id: "default".to_string(),
            token: None,
            gpu: false,
            idle_shutdown: None,
            config_path: None,
            max_jobs_retained: 256,
            log_level: None,
            runtime_root: engine_os::resolve_runtime_root(None),
        }
    }
}

/// A runtime-folder operation that failed - the folder isn't writable, as in a sandbox - with the
/// way out.
pub(crate) fn runtime_dir_error(op: &str, path: &Path, error: impl std::fmt::Display) -> String {
    format!(
        "cannot {op} {}: {error}. {}",
        path.display(),
        ba_core::engine_abi::platform::RUNTIME_DIR_HINT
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
pub(crate) fn shader_cache_env_info(
    root: &Path,
    size: u64,
    nvidia_present: bool,
    info: &ShaderCacheInfo,
) -> Vec<(&'static str, OsString)> {
    cache_env(root, size, nvidia_present, info, |name| {
        std::env::var_os(name).is_some()
    })
}

fn cache_env(
    root: &Path,
    size: u64,
    nvidia_present: bool,
    info: &ShaderCacheInfo,
    supplied: impl Fn(&str) -> bool,
) -> Vec<(&'static str, OsString)> {
    let mut env = vec![("XDG_CACHE_HOME", root.as_os_str().to_owned())];
    env.extend(info.driver_paths.iter().map(|(k, v)| {
        let key: &'static str = String::leak(k.clone());
        (key, OsString::from(v))
    }));
    let graphics = info.graphics_budget.max(1);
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
                    env.push((name, info.kernel_budget.max(1).to_string().into()));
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
        && let Some(on_path) = find_worker_on_path(var("PATH"), Path::new(BLOOD_CYCLES_WORKER_EXE))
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

// ---------------------------------------------------------------------------
// Control-plane hook helpers (`cp_hook`)
// ---------------------------------------------------------------------------

pub(crate) const VRAM_POLL: Duration = Duration::from_secs(1);

pub(crate) fn wall_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

fn idle_stamp_ms() -> u64 {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let mut last = LAST.load(Ordering::Relaxed);
    loop {
        let next = wall_now_ms().max(last.saturating_add(1));
        match LAST.compare_exchange_weak(last, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return next,
            Err(current) => last = current,
        }
    }
}

pub(crate) fn cp_invoke(op: u32, input: &[u8]) -> Result<(i32, Vec<u8>), String> {
    cp_hook::call(op, input).ok_or_else(|| "control-plane hook is not installed".to_owned())
}

pub(crate) fn cp_ok(op: u32, input: &[u8]) -> Result<Vec<u8>, String> {
    let (rc, out) = cp_invoke(op, input)?;
    if rc == 0 {
        return Ok(out);
    }
    let message = String::from_utf8_lossy(&out).into_owned();
    Err(if message.is_empty() {
        format!("control-plane hook op {op} failed (rc {rc})")
    } else {
        message
    })
}

/// RAII wrapper over the Blood-owned residency permit (`CP_PERMIT_ACQUIRE` / `CP_PERMIT_OP`).
pub(crate) struct PermitGuard {
    handle: u64,
}

impl PermitGuard {
    pub(crate) fn acquire(
        kind: u8,
        limit: usize,
        prefix: &Path,
        author_rss: u64,
    ) -> Result<Self, String> {
        let limit = u32::try_from(limit)
            .map_err(|_| "residency permit limit exceeds u32::MAX".to_owned())?;
        let mut input = Vec::with_capacity(1 + 4 + prefix.as_os_str().len() + 8);
        input.push(kind);
        input.extend_from_slice(&limit.to_le_bytes());
        cp_hook::push_lp(&mut input, prefix.as_os_str().as_encoded_bytes());
        input.extend_from_slice(&author_rss.to_le_bytes());
        let out = cp_ok(CP_PERMIT_ACQUIRE, &input)?;
        if out.len() != 8 {
            return Err("truncated CP_PERMIT_ACQUIRE reply".into());
        }
        let handle = u64::from_le_bytes(out[..8].try_into().unwrap());
        if handle == 0 {
            return Err("residency permit handle is zero".into());
        }
        Ok(Self { handle })
    }

    pub(crate) fn acquire_with_prefix(limit: usize, prefix: &Path) -> Result<Self, String> {
        Self::acquire(0, limit, prefix, 0)
    }

    pub(crate) fn acquire_renderer(
        limit: usize,
        prefix: &Path,
        author_rss: u64,
    ) -> Result<Self, String> {
        Self::acquire(1, limit, prefix, author_rss)
    }

    fn op(&self, sub: u8, rest: &[u8]) -> Result<Vec<u8>, String> {
        let mut input = Vec::with_capacity(8 + 1 + rest.len());
        input.extend_from_slice(&self.handle.to_le_bytes());
        input.push(sub);
        input.extend_from_slice(rest);
        cp_ok(CP_PERMIT_OP, &input)
    }

    pub(crate) fn requested(&self) -> bool {
        match self.op(3, &[]) {
            Ok(out) => out.first().copied().unwrap_or(0) != 0,
            Err(error) => {
                crate::actor_support::log(&format!("residency permit request poll: {error}"));
                false
            }
        }
    }

    pub(crate) fn idle(&self, eligible: bool) {
        let mut rest = Vec::with_capacity(9);
        rest.push(u8::from(eligible));
        rest.extend_from_slice(&idle_stamp_ms().to_le_bytes());
        if let Err(error) = self.op(2, &rest) {
            crate::actor_support::log(&format!("could not publish residency state: {error}"));
        }
    }

    #[allow(dead_code)]
    pub(crate) fn decline(&self) {
        if let Err(error) = self.op(4, &[]) {
            crate::actor_support::log(&format!("residency permit decline: {error}"));
        }
    }

    pub(crate) fn oldest_idle(&self, _limit: usize) -> bool {
        match self.op(5, &[]) {
            Ok(out) => out.first().copied().unwrap_or(0) != 0,
            Err(error) => {
                crate::actor_support::log(&format!("residency oldest idle: {error}"));
                false
            }
        }
    }

    pub(crate) fn contended(&self) -> bool {
        match self.op(9, &[]) {
            Ok(out) => out.first().copied().unwrap_or(0) != 0,
            Err(_) => false,
        }
    }
}

impl Drop for PermitGuard {
    fn drop(&mut self) {
        let mut input = Vec::with_capacity(9);
        input.extend_from_slice(&self.handle.to_le_bytes());
        input.push(1);
        let _ = cp_hook::call(CP_PERMIT_OP, &input);
    }
}

/// RAII wrapper over the Blood-owned idle GPU render-data record.
pub(crate) struct IdleHolderGuard {
    handle: u64,
}

impl IdleHolderGuard {
    pub(crate) fn register(prefix: &Path, last_work_ms: u64) -> Result<Self, String> {
        let mut input = Vec::with_capacity(4 + prefix.as_os_str().len() + 8);
        cp_hook::push_lp(&mut input, prefix.as_os_str().as_encoded_bytes());
        input.extend_from_slice(&last_work_ms.to_le_bytes());
        let out = cp_ok(CP_GPU_SLOT_IDLE_REG, &input)?;
        if out.len() != 8 {
            return Err("truncated CP_GPU_SLOT_IDLE_REG reply".into());
        }
        let handle = u64::from_le_bytes(out[..8].try_into().unwrap());
        if handle == 0 {
            return Err("GPU idle holder handle is zero".into());
        }
        Ok(Self { handle })
    }

    pub(crate) fn set_last_work(&self, ms: u64) {
        let mut input = Vec::with_capacity(8 + 1 + 8);
        input.extend_from_slice(&self.handle.to_le_bytes());
        input.push(2);
        input.extend_from_slice(&ms.to_le_bytes());
        if let Err(error) = cp_ok(CP_GPU_SLOT_IDLE_CHECK, &input) {
            crate::actor_support::log(&format!("update idle render data stamp: {error}"));
        }
    }

    pub(crate) fn longest_idle(&self) -> Result<bool, String> {
        let mut input = Vec::with_capacity(8 + 1);
        input.extend_from_slice(&self.handle.to_le_bytes());
        input.push(1);
        let out = cp_ok(CP_GPU_SLOT_IDLE_CHECK, &input)?;
        Ok(out.first().copied().unwrap_or(0) != 0)
    }
}

impl Drop for IdleHolderGuard {
    fn drop(&mut self) {
        let _ = cp_hook::call(CP_GPU_SLOT_IDLE_DROP, &self.handle.to_le_bytes());
    }
}

pub(crate) fn memory_rss() -> Option<u64> {
    let out = cp_ok(CP_MEMORY_INFO, &[1u8]).ok()?;
    if out.first().copied().unwrap_or(0) == 1 && out.len() >= 9 {
        Some(u64::from_le_bytes(out[1..9].try_into().ok()?))
    } else {
        None
    }
}

#[allow(dead_code)]
pub(crate) fn memory_available() -> Option<u64> {
    let out = cp_ok(CP_MEMORY_INFO, &[2u8]).ok()?;
    if out.first().copied().unwrap_or(0) == 1 && out.len() >= 9 {
        Some(u64::from_le_bytes(out[1..9].try_into().ok()?))
    } else {
        None
    }
}

/// Retire check backed by `CP_MEMORY_INFO` sub 3. `oldest` is only invoked under pressure.
#[allow(dead_code)]
pub(crate) fn memory_retire(oldest: impl FnOnce() -> bool) -> bool {
    let rss = memory_rss().unwrap_or(0);
    let query = |oldest: bool| -> Option<bool> {
        let mut input = Vec::with_capacity(1 + 8 + 1 + 8);
        input.push(3);
        input.extend_from_slice(&rss.to_le_bytes());
        input.push(u8::from(oldest));
        input.extend_from_slice(&0u64.to_le_bytes());
        let out = cp_ok(CP_MEMORY_INFO, &input).ok()?;
        Some(out.first().copied().unwrap_or(0) != 0)
    };
    // Above the floor, res_mem_retire retires iff rss >= 8 GiB and rss > headroom,
    // regardless of oldest; with oldest=false it reports exactly that.
    if query(false).unwrap_or(false) {
        return true;
    }
    // Below the floor, res_mem_retire mirrors the oldest predicate.
    query(true).unwrap_or(false) && oldest()
}

#[cfg(feature = "farm")]
pub(crate) fn farm_publish_recover(root: &Path) -> Result<(), String> {
    let mut input = Vec::with_capacity(1 + 4 + root.as_os_str().len());
    input.push(2);
    cp_hook::push_lp(&mut input, root.as_os_str().as_encoded_bytes());
    cp_ok(cp_hook::CP_FARM_PUBLISH, &input).map(|_| ())
}

pub(crate) fn boot_stage(stage: u32) {
    let _ = cp_hook::call(cp_hook::CP_BOOT_STAGE, &stage.to_le_bytes());
}

pub(crate) fn runtime_fs_network(root: &Path) -> Option<String> {
    let mut input = Vec::with_capacity(4 + root.as_os_str().len());
    cp_hook::push_lp(&mut input, root.as_os_str().as_encoded_bytes());
    let out = cp_ok(cp_hook::CP_RUNTIME_FS_NET, &input).ok()?;
    if out.is_empty() {
        None
    } else {
        String::from_utf8(out).ok().filter(|s| !s.is_empty())
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ShaderCacheInfo {
    pub root: PathBuf,
    pub error: Option<String>,
    pub driver_paths: Vec<(String, String)>,
    pub graphics_budget: u64,
    pub kernel_budget: u64,
}

impl ShaderCacheInfo {
    pub(crate) fn from_budgets(
        root: PathBuf,
        error: Option<String>,
        driver_paths: Vec<(String, String)>,
        size: u64,
    ) -> Self {
        let graphics = size / 2;
        let kernel = size / 8;
        Self {
            root,
            error,
            driver_paths,
            graphics_budget: graphics,
            kernel_budget: kernel,
        }
    }
}

fn default_driver_paths(root: &Path) -> Vec<(String, String)> {
    [
        ("OPTIX_CACHE_PATH", "optix"),
        ("CUDA_CACHE_PATH", "cuda"),
        ("__GL_SHADER_DISK_CACHE_PATH", "nvidia"),
        ("MESA_SHADER_CACHE_DIR", "mesa"),
    ]
    .into_iter()
    .map(|(key, sub)| {
        (
            key.to_owned(),
            root.join(sub).to_string_lossy().into_owned(),
        )
    })
    .collect()
}

fn encode_shader_cache_payload(sub: u8, root: &Path, config_json: &[u8], size: u64) -> Vec<u8> {
    let mut input = Vec::new();
    input.push(sub);
    cp_hook::push_lp(&mut input, root.as_os_str().as_encoded_bytes());
    cp_hook::push_lp(&mut input, config_json);
    input.extend_from_slice(&size.to_le_bytes());
    input
}

fn parse_driver_paths(value: &serde_json::Value) -> Vec<(String, String)> {
    value
        .as_array()
        .map(|items| {
            items
                .iter()
                .filter_map(|pair| {
                    let pair = pair.as_array()?;
                    let key = pair.first()?.as_str()?;
                    let val = pair.get(1)?.as_str()?;
                    Some((key.to_owned(), val.to_owned()))
                })
                .collect()
        })
        .unwrap_or_default()
}

pub(crate) fn shader_cache_resolve(
    runtime_root: &Path,
    config: &ba_core::engine_abi::BaConfig,
) -> ShaderCacheInfo {
    let size = config.shader_cache_size;
    let config_json = serde_json::to_vec(config).unwrap_or_else(|_| b"{}".to_vec());
    let input = encode_shader_cache_payload(1, runtime_root, &config_json, size);
    let parsed = cp_ok(CP_SHADER_CACHE, &input)
        .ok()
        .and_then(|out| serde_json::from_slice::<serde_json::Value>(&out).ok());
    let Some(value) = parsed else {
        return ShaderCacheInfo::from_budgets(
            runtime_root.join("shader-cache"),
            Some("shader cache control-plane hook failed".to_owned()),
            default_driver_paths(runtime_root),
            size,
        );
    };
    let root_str = value
        .get("root")
        .and_then(serde_json::Value::as_str)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            value
                .get("fallback")
                .and_then(serde_json::Value::as_str)
                .filter(|s| !s.is_empty())
        });
    let root = root_str
        .map(PathBuf::from)
        .unwrap_or_else(|| runtime_root.join("shader-cache"));
    let error = value
        .get("error")
        .and_then(serde_json::Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let mut driver_paths = value
        .get("driver_paths")
        .map(parse_driver_paths)
        .unwrap_or_default();
    if driver_paths.is_empty() {
        driver_paths = default_driver_paths(&root);
    }
    let graphics_budget = value
        .get("graphics_budget")
        .and_then(serde_json::Value::as_u64);
    let kernel_budget = value
        .get("kernel_budget")
        .and_then(serde_json::Value::as_u64);
    let spirv_budget = value
        .get("spirv_budget")
        .and_then(serde_json::Value::as_u64);
    match (graphics_budget, kernel_budget, spirv_budget) {
        (Some(g), Some(k), Some(_)) => ShaderCacheInfo {
            root,
            error,
            driver_paths,
            graphics_budget: g,
            kernel_budget: k,
        },
        _ => ShaderCacheInfo {
            error,
            driver_paths,
            ..ShaderCacheInfo::from_budgets(root, None, Vec::new(), size)
        },
    }
}

pub(crate) fn shader_cache_trim(root: &Path, size: u64) -> Result<(), String> {
    let input = encode_shader_cache_payload(2, root, b"", size);
    cp_ok(CP_SHADER_CACHE, &input).map(|_| ())
}

pub(crate) fn shader_cache_driver_paths(root: &Path) -> Result<Vec<(String, String)>, String> {
    let input = encode_shader_cache_payload(3, root, b"", 0);
    let out = cp_ok(CP_SHADER_CACHE, &input)?;
    let value: serde_json::Value =
        serde_json::from_slice(&out).map_err(|e| format!("invalid shader cache reply: {e}"))?;
    Ok(parse_driver_paths(&value))
}

/// Per-frame stage labels shared by the farm launcher and renderer stall tracking.
#[cfg(feature = "farm")]
pub(crate) const WAIT_STAGE: &str = "farm_wait";
#[cfg(feature = "farm")]
pub(crate) const RESUME_STAGE: &str = "farm_resume";
