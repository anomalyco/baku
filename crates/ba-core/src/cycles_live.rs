//! Persistent progressive Cycles worker supervised over stdio.
//!
//! The renderer owns one child process per session, subscribes to the
//! immutable scene store, stages bounded immutable BSG1 snapshot leases and
//! copies validated shared-memory frames into owned buffers. Stale revisions
//! are superseded through the worker's single replaceable pending request.
use crate::{SceneStore, Subscription, shader_limits, viewport::Viewport};
use anyhow::{Context, Result, anyhow, bail};
use ba_scene_graph::Snapshot;
use serde_json::Value;
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    ffi::OsString,
    fs::{self, File},
    io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdout, Command, Stdio},
    sync::{
        Arc, Condvar, Mutex, MutexGuard, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering, fence},
        mpsc::{self, Receiver, TryRecvError},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const MAX_DIMENSION: u32 = 65_536;
const MAX_SAMPLE_COUNT: u32 = 16_777_216;
const HEADER_LEN: usize = 64;
const MAX_OUTPUT_LINE: usize = 64 << 20;
const MAX_STAGED: usize = 16;
const MAX_QUEUED_FRAMES: usize = 2;
const MAX_QUEUED_ERRORS: usize = 8;
const MAX_RESTARTS: usize = 4;
const RESTART_WINDOW: Duration = Duration::from_secs(5);
const RESTART_DELAY: Duration = Duration::from_millis(15);
const SHUTDOWN_GRACE: Duration = Duration::from_millis(300);
const ERROR_GRACE: Duration = Duration::from_millis(250);
const TICK: Duration = Duration::from_millis(2);
const MAX_OUTPUT_EVENTS_PER_TICK: usize = 256;

/// Configuration for one persistent progressive Cycles session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveConfig {
    /// Worker executable. Empty selects discovery through `BA_CYCLES_WORKER`,
    /// `PATH`, the release's `lib/cycles` and build-package locations.
    pub binary: PathBuf,
    pub width: u32,
    pub height: u32,
    /// Strictly increasing sample milestones in 1..=16,777,216.
    pub samples: Vec<u32>,
    /// Cycles device passed as `--device`; defaults to `CPU`.
    pub device: String,
    /// Enable final-frame OpenImageDenoise (`--oidn`). Defaults to `false`
    /// to preserve raw parity for one-shot validation renders.
    pub denoise: bool,
    /// Whether to copy the scene-linear RGBA32F buffer from worker shm.
    /// Defaults to `true`; 8-bit sRGB PNG renders without bloom can set `false`
    /// to skip copying ~15 MiB of unused float pixels per 720p frame.
    pub need_linear: bool,
}

impl LiveConfig {
    #[must_use]
    pub fn new(binary: PathBuf, width: u32, height: u32, samples: Vec<u32>) -> Self {
        Self {
            binary,
            width,
            height,
            samples,
            device: "CPU".to_owned(),
            denoise: false,
            need_linear: true,
        }
    }

    /// Select the Cycles device (for example `CPU`, `METAL` or `OPTIX`).
    #[must_use]
    pub fn with_device(mut self, device: impl Into<String>) -> Self {
        self.device = device.into();
        self
    }

    /// Enable or disable final-frame OpenImageDenoise (`--oidn`).
    #[must_use]
    pub fn with_denoise(mut self, denoise: bool) -> Self {
        self.denoise = denoise;
        self
    }

    /// Enable or disable reading the scene-linear float4 pixel plane from shm.
    #[must_use]
    pub fn with_linear(mut self, need_linear: bool) -> Self {
        self.need_linear = need_linear;
        self
    }
}

/// One validated, owned progressive frame.
#[derive(Debug, Clone, PartialEq)]
pub struct LiveFrame {
    pub revision: u64,
    pub samples_done: u32,
    pub width: u32,
    pub height: u32,
    pub elapsed_ms: f64,
    pub rgba8: Vec<u8>,
    pub linear: Vec<[f32; 4]>,
}

struct Config {
    binary: PathBuf,
    width: u32,
    height: u32,
    samples: Vec<u32>,
    device: String,
    denoise: bool,
}

pub fn executable_name() -> &'static str {
    if cfg!(windows) {
        "ba-cycles-worker.exe"
    } else {
        "ba-cycles-worker"
    }
}

/// File name of the bundled side-by-side Blood Cycles worker executable.
pub fn blood_executable_name() -> &'static str {
    if cfg!(windows) {
        "ba-blood-cycles-worker.exe"
    } else {
        "ba-blood-cycles-worker"
    }
}

/// Opt-in environment toggle selecting the bundled Blood Cycles worker when no
/// explicit worker path overrides it.
pub const BLOOD_CYCLES_ENV_VAR: &str = "BA_BLOOD_CYCLES";

const WORKER_VARIABLES: [&str; 3] = ["BA_CORE_CYCLES_WORKER", "BA_CYCLES_WORKER", "BA_CCL_WORKER"];

/// Return `true` when a worker env value requests the bundled Blood Cycles
/// worker (`"blood"` or `"blood-cycles"`, ASCII case-insensitive).
pub fn is_blood_worker_selector(value: &std::ffi::OsStr) -> bool {
    value.to_str().is_some_and(|raw| {
        let trimmed = raw.trim();
        trimmed.eq_ignore_ascii_case("blood") || trimmed.eq_ignore_ascii_case("blood-cycles")
    })
}

/// Return `true` when a boolean environment value is truthy
/// (`"1"`, `"true"`, `"yes"`, or `"on"`, ASCII case-insensitive).
pub fn is_env_truthy(value: &std::ffi::OsStr) -> bool {
    value.to_str().is_some_and(|raw| {
        let trimmed = raw.trim();
        trimmed.eq_ignore_ascii_case("1")
            || trimmed.eq_ignore_ascii_case("true")
            || trimmed.eq_ignore_ascii_case("yes")
            || trimmed.eq_ignore_ascii_case("on")
    })
}

/// Return `true` if `path` resolves to an existing regular file with execute
/// permission (any execute bit on Unix; regular file on non-Unix).
pub fn is_executable_file(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::metadata(path)
            .is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    {
        path.is_file()
    }
}

fn find_in_path(path: Option<OsString>, name: &Path) -> Option<PathBuf> {
    std::env::split_paths(&path?)
        .map(|dir| dir.join(name))
        .find(|candidate| is_executable_file(candidate))
}

fn discovery_candidates() -> Vec<PathBuf> {
    let name = executable_name();
    let mut roots = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        let exe = std::fs::canonicalize(&exe).unwrap_or(exe);
        let mut cursor = exe.parent();
        for _ in 0..6 {
            if let Some(dir) = cursor {
                roots.push(dir.to_path_buf());
                cursor = dir.parent();
            } else {
                break;
            }
        }
    }
    if let Some(home_cycles) = home_cycles_dir(&|key| std::env::var_os(key)) {
        roots.push(home_cycles);
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd);
    }
    let mut candidates = Vec::new();
    for root in roots {
        for suffix in [
            Path::new("").join(name),
            Path::new("lib/cycles").join(name),
            Path::new("cycles").join(name),
            Path::new("build/ba-cycles-worker/package").join(name),
            Path::new("target/release").join(name),
            Path::new("target/debug").join(name),
        ] {
            let candidate = root.join(suffix);
            if !candidates.contains(&candidate) {
                candidates.push(candidate);
            }
        }
    }
    candidates
}

fn discover_installed(
    bundled: &[PathBuf],
    var: &impl Fn(&str) -> Option<OsString>,
    candidates: impl FnOnce() -> Vec<PathBuf>,
) -> Result<PathBuf> {
    let name = executable_name();
    // The worker a caller ships matches it; one on PATH may be older.
    if let Some(found) = bundled
        .iter()
        .map(|dir| dir.join(name))
        .find(|candidate| is_executable_file(candidate))
    {
        return Ok(found);
    }
    if let Some(found) = find_in_path(var("PATH"), Path::new(name)) {
        return Ok(found);
    }
    if let Some(found) = candidates()
        .into_iter()
        .find(|candidate| is_executable_file(candidate))
    {
        return Ok(found);
    }
    bail!("ba-cycles-worker not found; set BA_CYCLES_WORKER or configure its path");
}

fn sibling_blood_worker(worker: &Path) -> Option<PathBuf> {
    let blood_name = blood_executable_name();
    if let Some(parent) = worker.parent() {
        let candidate = parent.join(blood_name);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    if let Ok(canon) = fs::canonicalize(worker)
        && let Some(parent) = canon.parent()
    {
        let candidate = parent.join(blood_name);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

fn discover_installed_blood(
    bundled: &[PathBuf],
    var: &impl Fn(&str) -> Option<OsString>,
    candidates: impl FnOnce() -> Vec<PathBuf>,
    requested_by: &str,
) -> Result<PathBuf> {
    let blood_name = blood_executable_name();
    if let Some(found) = bundled
        .iter()
        .map(|dir| dir.join(blood_name))
        .find(|candidate| is_executable_file(candidate))
    {
        return Ok(found);
    }
    if let Some(found) = find_in_path(var("PATH"), Path::new(blood_name)) {
        return Ok(found);
    }
    if let Some(stock_on_path) = find_in_path(var("PATH"), Path::new(executable_name()))
        && let Some(found) = sibling_blood_worker(&stock_on_path)
    {
        return Ok(found);
    }
    let candidate_list = candidates();
    for candidate in &candidate_list {
        if let Some(found) = sibling_blood_worker(candidate) {
            return Ok(found);
        }
    }
    if let Some(home_dir) = home_cycles_dir(var) {
        let candidate = home_dir.join(blood_name);
        if is_executable_file(&candidate) {
            return Ok(candidate);
        }
    }
    bail!(
        "{requested_by} requested the Blood Cycles worker, but {blood_name} was not found or is not executable in the discovered lib/cycles directory (install a Baku release with {blood_name} or set BA_CYCLES_WORKER=/path/to/{blood_name})"
    )
}

fn discover(
    bundled: &[PathBuf],
    var: impl Fn(&str) -> Option<OsString>,
    candidates: impl FnOnce() -> Vec<PathBuf>,
) -> Result<PathBuf> {
    for key in WORKER_VARIABLES {
        if let Some(value) = var(key)
            && !value.is_empty()
        {
            if is_blood_worker_selector(&value) {
                let requested_by = format!("{key}='{}'", Path::new(&value).display());
                return discover_installed_blood(bundled, &var, candidates, &requested_by);
            }
            let raw = PathBuf::from(value);
            let resolved = if raw.components().count() == 1 && !raw.exists() {
                find_in_path(var("PATH"), &raw).unwrap_or_else(|| raw.clone())
            } else {
                raw.clone()
            };
            if !is_executable_file(&resolved) {
                bail!(
                    "{key} points to '{}', which does not exist or is not an executable file",
                    raw.display()
                );
            }
            return Ok(resolved);
        }
    }
    if var(BLOOD_CYCLES_ENV_VAR)
        .as_deref()
        .is_some_and(is_env_truthy)
    {
        return discover_installed_blood(bundled, &var, candidates, BLOOD_CYCLES_ENV_VAR);
    }
    discover_installed(bundled, &var, candidates)
}

/// Locate the worker as an empty [`LiveConfig::binary`] does:
/// `BA_CORE_CYCLES_WORKER`, `BA_CYCLES_WORKER` or `BA_CCL_WORKER` (accepting
/// `blood` / `blood-cycles` to resolve the bundled `ba-blood-cycles-worker`
/// or any executable file path, failing closed if missing or non-executable),
/// then `BA_BLOOD_CYCLES=1` (`true`/`yes`/`on`), then `bundled`, `PATH`,
/// and `lib/cycles`, `cycles` and build-package locations around the running
/// executable and the working directory.
///
/// A caller that ships its own worker passes the absolute directories that
/// may hold it in `bundled`. They are searched after the environment
/// overrides and before `PATH`, where an older worker may be installed.
fn with_exe_bundled_dirs(bundled: &[PathBuf]) -> Vec<PathBuf> {
    let mut dirs = bundled.to_vec();
    if let Ok(exe) = std::env::current_exe() {
        let exe = std::fs::canonicalize(&exe).unwrap_or(exe);
        if let Some(bin_dir) = exe.parent() {
            if let Some(prefix) = bin_dir.parent() {
                let lib_cycles = prefix.join("lib").join("cycles");
                if !dirs.contains(&lib_cycles) {
                    dirs.push(lib_cycles);
                }
            }
            let bin = bin_dir.to_path_buf();
            if !dirs.contains(&bin) {
                dirs.push(bin);
            }
        }
    }
    if let Some(home_cycles) = home_cycles_dir(&|key| std::env::var_os(key))
        && !dirs.contains(&home_cycles)
    {
        dirs.push(home_cycles);
    }
    dirs
}

pub fn discover_worker(bundled: &[PathBuf]) -> Result<PathBuf> {
    let dirs = with_exe_bundled_dirs(bundled);
    discover(&dirs, |key| std::env::var_os(key), discovery_candidates)
}

/// Locate an installed/bundled standard Cycles worker without consulting
/// `BA_CORE_CYCLES_WORKER`, `BA_CYCLES_WORKER`, `BA_CCL_WORKER`, or
/// `BA_BLOOD_CYCLES`.
pub fn discover_installed_worker(bundled: &[PathBuf]) -> Result<PathBuf> {
    let dirs = with_exe_bundled_dirs(bundled);
    discover_installed(&dirs, &|key| std::env::var_os(key), discovery_candidates)
}

fn ocio_in_dir(dir: &Path) -> Option<PathBuf> {
    let ocio = dir.join("colormanagement").join("config.ocio");
    ocio.is_file().then_some(ocio)
}

fn home_cycles_dir(var: &impl Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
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

fn bundled_dirs_from_exe() -> Vec<PathBuf> {
    let Ok(exe) = std::env::current_exe() else {
        return Vec::new();
    };
    let exe = fs::canonicalize(&exe).unwrap_or(exe);
    let mut dirs = Vec::new();
    if let Some(exe_dir) = exe.parent() {
        if let Some(prefix) = exe_dir.parent() {
            dirs.push(prefix.join("lib").join("cycles"));
        }
        dirs.push(exe_dir.to_path_buf());
    }
    dirs
}

fn resolve_ocio_with(
    worker: &Path,
    bundled: &[PathBuf],
    var: impl Fn(&str) -> Option<OsString>,
    candidates: impl FnOnce() -> Vec<PathBuf>,
) -> Option<PathBuf> {
    let worker_resolved = fs::canonicalize(worker).unwrap_or_else(|_| worker.to_path_buf());
    if let Some(parent) = worker_resolved.parent()
        && let Some(ocio) = ocio_in_dir(parent)
    {
        return Some(ocio);
    }
    if let Some(ocio) = var("OCIO").filter(|v| !v.is_empty()) {
        let path = PathBuf::from(ocio);
        if path.is_file() {
            return Some(path);
        }
    }
    for dir in bundled {
        if let Some(ocio) = ocio_in_dir(dir) {
            return Some(ocio);
        }
    }
    let candidate_list = candidates();
    if let Ok(installed) = discover_installed(bundled, &var, || candidate_list.clone()) {
        let installed = fs::canonicalize(&installed).unwrap_or(installed);
        if let Some(parent) = installed.parent()
            && let Some(ocio) = ocio_in_dir(parent)
        {
            return Some(ocio);
        }
    }
    for candidate in &candidate_list {
        if let Some(parent) = candidate.parent()
            && let Some(ocio) = ocio_in_dir(parent)
        {
            return Some(ocio);
        }
    }
    if let Some(home_dir) = home_cycles_dir(&var)
        && let Some(ocio) = ocio_in_dir(&home_dir)
    {
        return Some(ocio);
    }
    None
}

/// Locate `colormanagement/config.ocio` for `worker`: first colocated beside
/// `worker`, then the `OCIO` environment variable, then bundled/installed
/// `lib/cycles/colormanagement/config.ocio`.
pub fn resolve_ocio_config(worker: &Path, bundled: &[PathBuf]) -> Option<PathBuf> {
    resolve_ocio_with(
        worker,
        bundled,
        |key| std::env::var_os(key),
        discovery_candidates,
    )
}

pub fn discover_binary(requested: &Path) -> Result<PathBuf> {
    if requested.as_os_str().is_empty() {
        return discover_worker(&bundled_dirs_from_exe());
    }
    if is_blood_worker_selector(requested.as_os_str()) {
        let bundled = bundled_dirs_from_exe();
        let requested_by = format!("Cycles worker '{}'", requested.display());
        return discover_installed_blood(
            &bundled,
            &|key| std::env::var_os(key),
            discovery_candidates,
            &requested_by,
        );
    }
    let resolved = if requested.components().count() == 1 && !requested.exists() {
        find_in_path(std::env::var_os("PATH"), requested).unwrap_or_else(|| requested.to_path_buf())
    } else {
        requested.to_path_buf()
    };
    if !is_executable_file(&resolved) {
        bail!(
            "Cycles worker '{}' does not exist or is not an executable file",
            requested.display()
        );
    }
    Ok(resolved)
}

fn validate_shape(width: u32, height: u32, samples: &[u32]) -> Result<()> {
    if width == 0 || height == 0 || width > MAX_DIMENSION || height > MAX_DIMENSION {
        bail!("the render size is {width} x {height} pixels | fix: set width and height from 1 to {MAX_DIMENSION}");
    }
    let pixels = u64::from(width) * u64::from(height);
    if pixels > i32::MAX as u64 {
        bail!("live frame {width}x{height} exceeds the Cycles dimension product limit");
    }
    let frame_bytes = pixels
        .checked_mul(20)
        .and_then(|value| value.checked_add(HEADER_LEN as u64))
        .ok_or_else(|| anyhow!("live frame size overflow"))?;
    if usize::try_from(frame_bytes).is_err() {
        bail!("live frame {width}x{height} exceeds addressable memory");
    }
    if samples.is_empty() {
        bail!("live render needs at least one progressive sample milestone");
    }
    let mut previous = 0u32;
    for &sample in samples {
        if sample == 0 || sample > MAX_SAMPLE_COUNT || sample <= previous {
            bail!("live sample milestones must be strictly increasing in 1..={MAX_SAMPLE_COUNT}");
        }
        previous = sample;
    }
    Ok(())
}

fn normalized_device(device: &str) -> &str {
    let device = device.trim();
    if device.is_empty() { "CPU" } else { device }
}

fn prepare_config(mut config: LiveConfig) -> Result<Config> {
    validate_shape(config.width, config.height, &config.samples)?;
    config.device = normalized_device(&config.device).to_owned();
    let binary = discover_binary(&config.binary)?;
    Ok(Config {
        binary,
        width: config.width,
        height: config.height,
        samples: config.samples,
        device: config.device,
        denoise: config.denoise,
    })
}

#[derive(Clone, Copy, Default)]
struct WorkerFeatures {
    profile_v2: bool,
    request_id: bool,
    delta_arena: bool,
}

fn worker_features(binary: &Path) -> WorkerFeatures {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, WorkerFeatures>>> = OnceLock::new();
    let key = fs::canonicalize(binary).unwrap_or_else(|_| binary.to_path_buf());
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(found) = cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&key)
        .copied()
    {
        return found;
    }
    let mut features = WorkerFeatures::default();
    if let Ok(output) = Command::new(&key)
        .arg("--features")
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("DYLD_LIBRARY_PATH")
        .output()
        && output.status.success()
    {
        let stdout = String::from_utf8_lossy(&output.stdout);
        if let Some(line) = stdout
            .lines()
            .find_map(|line| line.strip_prefix("features="))
        {
            for feature in line.split(',').map(str::trim) {
                match feature {
                    "profile_v2" => features.profile_v2 = true,
                    "request_id" => features.request_id = true,
                    "delta_arena" => features.delta_arena = true,
                    _ => {}
                }
            }
        }
    }
    cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(key, features);
    features
}

enum SupervisorCmd {
    Render {
        request_id: u64,
        snapshot: Arc<Snapshot>,
        width: u32,
        height: u32,
        samples: Vec<u32>,
        denoise: bool,
        need_linear: bool,
    },
    Reattach(SceneStore),
}

struct SharedState {
    frames: VecDeque<(u64, LiveFrame)>,
    errors: VecDeque<(u64, String)>,
    commands: VecDeque<SupervisorCmd>,
    closed: Option<String>,
    shader_limits: shader_limits::Notices,
}

struct Shared {
    state: Mutex<SharedState>,
    ready: Condvar,
    latest_revision: AtomicU64,
    latest_request_id: AtomicU64,
    next_request_id: AtomicU64,
    worker_pid: AtomicU64,
    stopped: AtomicBool,
}

impl Shared {
    fn new(revision: u64) -> Self {
        Self {
            state: Mutex::new(SharedState {
                frames: VecDeque::new(),
                errors: VecDeque::new(),
                commands: VecDeque::new(),
                closed: None,
                shader_limits: shader_limits::Notices::default(),
            }),
            ready: Condvar::new(),
            latest_revision: AtomicU64::new(revision),
            latest_request_id: AtomicU64::new(0),
            next_request_id: AtomicU64::new(1),
            worker_pid: AtomicU64::new(0),
            stopped: AtomicBool::new(false),
        }
    }

    fn lock(&self) -> MutexGuard<'_, SharedState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn allocate_request_id(&self) -> Result<u64> {
        let request_id = self
            .next_request_id
            .try_update(Ordering::AcqRel, Ordering::Acquire, |next| {
                next.checked_add(1)
            })
            .map_err(|_| anyhow!("live request id exhausted"))?;
        self.latest_request_id
            .fetch_max(request_id, Ordering::AcqRel);
        Ok(request_id)
    }

    fn push_frame(&self, request_id: u64, frame: LiveFrame) {
        let mut state = self.lock();
        state.frames.retain(|(id, _)| *id == request_id);
        if state.frames.len() >= MAX_QUEUED_FRAMES {
            state.frames.pop_front();
        }
        state.frames.push_back((request_id, frame));
        self.ready.notify_all();
    }

    fn push_error(&self, request_id: u64, message: String) {
        let mut state = self.lock();
        if state.errors.len() >= MAX_QUEUED_ERRORS {
            state.errors.pop_front();
        }
        state.errors.push_back((request_id, message));
        self.ready.notify_all();
    }

    fn drain_log(&self, log: &mut WorkerLog) {
        let found = log.drain();
        if !found.is_empty() {
            self.lock().shader_limits.merge(found);
        }
    }

    fn push_command(&self, command: SupervisorCmd) {
        let mut state = self.lock();
        state.commands.push_back(command);
        self.ready.notify_all();
    }

    fn take_commands(&self, out: &mut Vec<SupervisorCmd>) {
        let mut state = self.lock();
        out.extend(state.commands.drain(..));
    }

    fn wait_for_work(&self) {
        let state = self.lock();
        if !state.commands.is_empty()
            || self.stopped.load(Ordering::Acquire)
            || state.closed.is_some()
        {
            return;
        }
        let _ = self
            .ready
            .wait_timeout(state, TICK)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
    }

    fn close(&self, reason: String) {
        let mut state = self.lock();
        state.closed = Some(reason);
        self.ready.notify_all();
    }
}

enum Output {
    Line(String),
    Failure(String),
}

struct WorkerProc {
    child: Child,
    requests: mpsc::SyncSender<Vec<u8>>,
    writer: JoinHandle<()>,
    rx: Receiver<Output>,
    reader: JoinHandle<()>,
    log: WorkerLog,
    scratch: tempfile::TempDir,
}

/// The worker's stderr, in a file of its scratch directory. An inherited fd 2 would stay on
/// whatever file render_console had put there when the worker started, so later renders lost
/// their Cycles messages. A line is in the file before the worker can send the frame it is about,
/// which a pipe and its reader thread would not promise.
struct WorkerLog {
    file: File,
    read: u64,
    partial: Vec<u8>,
}

impl WorkerLog {
    /// Forwarded text the file may hold before it is emptied.
    const KEEP: u64 = if cfg!(test) { 1 << 10 } else { 1 << 20 };

    fn create(dir: &Path) -> io::Result<(Self, File)> {
        let path = dir.join("stderr.log");
        let sink = File::options().create(true).append(true).open(&path)?;
        let file = File::options().read(true).write(true).open(&path)?;
        Ok((
            Self {
                file,
                read: 0,
                partial: Vec::new(),
            },
            sink,
        ))
    }

    /// Forward new text to this process's stderr and return the shader limits it reports.
    fn drain(&mut self) -> shader_limits::Notices {
        let mut notices = shader_limits::Notices::default();
        if self.file.metadata().map_or(0, |m| m.len()) <= self.read {
            return notices;
        }
        let mut text = Vec::new();
        if self.file.seek(SeekFrom::Start(self.read)).is_err()
            || self.file.read_to_end(&mut text).is_err()
        {
            return notices;
        }
        self.read += text.len() as u64;
        let _ = io::stderr().write_all(&text);
        self.partial.extend_from_slice(&text);
        if let Some(end) = self.partial.iter().rposition(|&b| b == b'\n') {
            notices.read(&String::from_utf8_lossy(&self.partial[..end]));
            self.partial.drain(..=end);
        }
        // The worker appends, so it continues at the new end.
        if self.read > Self::KEEP && self.file.set_len(0).is_ok() {
            self.read = 0;
        }
        notices
    }
}

fn read_bounded_line(reader: &mut impl BufRead, out: &mut Vec<u8>) -> io::Result<bool> {
    out.clear();
    let mut any = false;
    loop {
        let buf = reader.fill_buf()?;
        if buf.is_empty() {
            return Ok(any);
        }
        any = true;
        if let Some(pos) = buf.iter().position(|&b| b == b'\n') {
            if out.len() + pos > MAX_OUTPUT_LINE {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "oversized worker notification",
                ));
            }
            out.extend_from_slice(&buf[..pos]);
            reader.consume(pos + 1);
            return Ok(true);
        }
        let len = buf.len();
        if out.len() + len > MAX_OUTPUT_LINE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "oversized worker notification",
            ));
        }
        out.extend_from_slice(buf);
        reader.consume(len);
    }
}

fn reader_loop(stdout: ChildStdout, tx: mpsc::SyncSender<Output>) {
    let mut reader = BufReader::new(stdout);
    let mut buffer = Vec::new();
    loop {
        match read_bounded_line(&mut reader, &mut buffer) {
            Ok(false) => break,
            Ok(true) => {
                if buffer.last() == Some(&b'\r') {
                    buffer.pop();
                }
                match std::str::from_utf8(&buffer) {
                    Ok(line) => {
                        if tx.send(Output::Line(line.to_owned())).is_err() {
                            break;
                        }
                    }
                    Err(_) => {
                        let _ = tx.send(Output::Failure(
                            "worker emitted non-UTF-8 output".to_owned(),
                        ));
                        break;
                    }
                }
            }
            Err(error) => {
                let _ = tx.send(Output::Failure(format!(
                    "reading worker output failed: {error}"
                )));
                break;
            }
        }
    }
}

fn is_linux_slot(path: &Path) -> bool {
    cfg!(target_os = "linux")
        && path.parent() == Some(Path::new("/dev/shm"))
        && path
            .file_name()
            .and_then(|name| name.to_str())
            .and_then(|name| name.strip_prefix("ba-frame-"))
            .is_some_and(|suffix| {
                suffix.len() == 6 && suffix.bytes().all(|b| b.is_ascii_alphanumeric())
            })
}

// Linux workers use /dev/shm rather than TMPDIR. At forced shutdown the
// second slot may already be mapped but not yet have a notification. Only
// consider the live, unreaped child's own mappings, never a directory sweep.
#[cfg(target_os = "linux")]
fn reclaim_mapped_slots(child: &Child) {
    if let Ok(maps) = fs::read_to_string(format!("/proc/{}/maps", child.id())) {
        for path in maps
            .lines()
            .filter_map(|row| row.split_ascii_whitespace().nth(5))
            .map(Path::new)
            .filter(|p| is_linux_slot(p))
        {
            let _ = fs::remove_file(path);
        }
    }
}

impl WorkerProc {
    fn spawn(config: &Config) -> Result<Self> {
        let scratch = tempfile::Builder::new()
            .prefix("ba-cycles-worker-")
            .tempdir()?;
        let (log, stderr) = WorkerLog::create(scratch.path())?;
        let mut command = Command::new(&config.binary);
        command
            .arg("--serve")
            .arg("stdio")
            .arg("--device")
            .arg(&config.device);
        if config.denoise {
            command.arg("--oidn");
        }
        if std::env::var_os("OCIO").is_none_or(|v| v.is_empty()) {
            let bundled = bundled_dirs_from_exe();
            if let Some(ocio) = resolve_ocio_config(&config.binary, &bundled) {
                command.env("OCIO", ocio);
            }
        }
        command
            .env("TMPDIR", scratch.path())
            .env("TEMP", scratch.path())
            .env("TMP", scratch.path())
            .env_remove("LD_LIBRARY_PATH")
            .env_remove("DYLD_LIBRARY_PATH")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(stderr);
        let mut child = command
            .spawn()
            .with_context(|| format!("spawning Cycles worker {}", config.binary.display()))?;
        let Some(mut stdin) = child.stdin.take() else {
            let _ = child.kill();
            let _ = child.wait();
            bail!("Cycles worker has no stdin pipe");
        };
        let Some(stdout) = child.stdout.take() else {
            drop(stdin);
            let _ = child.kill();
            let _ = child.wait();
            bail!("Cycles worker has no stdout pipe");
        };
        let (tx, rx) = mpsc::sync_channel(128);
        let reader = match thread::Builder::new()
            .name("ba-cycles-live-reader".to_owned())
            .spawn(move || reader_loop(stdout, tx))
        {
            Ok(reader) => reader,
            Err(error) => {
                drop(stdin);
                let _ = child.kill();
                let _ = child.wait();
                bail!("spawning Cycles worker reader failed: {error}");
            }
        };
        // Windows pipes can be smaller than a legal control message. A
        // worker stuck in cancellation must never block the thread that
        // owns its kill handle. Bound the queue by the number of file leases.
        let (requests, lines) = mpsc::sync_channel::<Vec<u8>>(MAX_STAGED);
        let writer = match thread::Builder::new()
            .name("ba-cycles-live-writer".into())
            .spawn(move || {
                for line in lines {
                    if stdin.write_all(&line).is_err() {
                        break;
                    }
                }
            }) {
            Ok(writer) => writer,
            Err(error) => {
                drop(rx);
                let _ = child.kill();
                let _ = child.wait();
                let _ = reader.join();
                return Err(error.into());
            }
        };
        Ok(Self {
            child,
            requests,
            writer,
            rx,
            reader,
            log,
            scratch,
        })
    }

    fn stop(mut self, grace: Duration, shared: &Shared) {
        drop(self.requests);
        let deadline = Instant::now() + grace;
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    if Instant::now() >= deadline {
                        #[cfg(target_os = "linux")]
                        reclaim_mapped_slots(&self.child);
                        let _ = self.child.kill();
                        let _ = self.child.wait();
                        break;
                    }
                    thread::sleep(Duration::from_millis(2));
                }
                Err(_) => {
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    break;
                }
            }
        }
        let _ = self.writer.join();
        // Closing stdin drains the last render. Its final notifications
        // may still be buffered on stdout, including after a forced kill.
        for event in self.rx {
            if let Output::Line(line) = event
                && let Ok(WorkerMessage::Frame(frame)) = parse_worker_line(&line)
                && is_linux_slot(Path::new(&frame.shm_path))
            {
                let _ = fs::remove_file(frame.shm_path);
            }
        }
        let _ = self.reader.join();
        shared.drain_log(&mut self.log);
    }
}

// Rebalance a miniature static mesh's local units by a power of
// two in the private view. Translation, world positions and winding persist.
fn unit_scale(m: &ba_scene_graph::Affine) -> f32 {
    let det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8])
        + m[2] * (m[4] * m[9] - m[5] * m[8]);
    let mut d = det.abs();
    let mut scale = 1.;
    while d > 0. && d <= 1e-12 {
        d *= 8.;
        scale *= 2.;
    }
    scale
}

fn canonical_light_id(name: ba_scene_graph::H, ordinal: usize) -> ba_scene_graph::Id {
    let mut h = blake3::Hasher::new();
    h.update(b"ba-cycles-live/light/v1\0");
    h.update(&name);
    h.update(&(ordinal as u64).to_le_bytes());
    let mut lid = [0u8; 16];
    lid[..8].copy_from_slice(&(ordinal as u64).to_be_bytes());
    lid[8..].copy_from_slice(&h.finalize().as_bytes()[..8]);
    if lid == [0u8; 16] {
        lid[15] = 1;
    }
    lid
}

/// Light keys need canonical ordering only when the store's existing key
/// order differs from the owning entity name + transform order. The ordinal
/// encoded into canonical keys yields the same order, so skipping already
/// sorted scenes preserves warm/cold parity.
fn lights_are_canonical(snapshot: &Snapshot) -> bool {
    let root = snapshot.root_record();
    let mut previous: Option<(ba_scene_graph::H, [u32; 12])> = None;
    for id in crate::scene::ids(snapshot, root.lights) {
        let Some(light) = snapshot.light(id) else {
            return false;
        };
        let Some(entity) = snapshot.entity(light.entity) else {
            return false;
        };
        let key = (entity.name, entity.transform.map(f32::to_bits));
        if previous.as_ref().is_some_and(|previous| *previous > key) {
            return false;
        }
        previous = Some(key);
    }
    true
}

/// Entities the Cycles worker needs as actors even when every render ray is
/// off: lights, the active camera, and particle/instance-cloud owners whose
/// pose or visibility comes from an asset. Other `visibility == 0` entities
/// are render-hidden and are omitted from the private render view.
pub(crate) fn render_view_actors(
    snapshot: &Snapshot,
) -> std::collections::HashSet<ba_scene_graph::Id> {
    use crate::scene::ids;
    let root = snapshot.root_record();
    let camera = snapshot.render_settings().camera;
    let active = snapshot
        .camera(camera)
        .map(|_| camera)
        .or_else(|| ids(snapshot, root.cameras).next());
    let mut actors: std::collections::HashSet<_> = ids(snapshot, root.lights)
        .filter_map(|id| snapshot.light(id).map(|light| light.entity))
        .collect();
    if let Some(id) = active
        && let Some(camera) = snapshot.camera(id)
    {
        actors.insert(camera.entity);
    }
    for id in ids(snapshot, root.assets) {
        let Some(data) = snapshot.asset(id) else {
            continue;
        };
        if ((data.starts_with(b"BAPCLD01") || data.starts_with(b"BAPCLD02")) && data.len() >= 24)
            || (data.starts_with(b"BAINST01") && data.len() >= 40)
        {
            let entity: ba_scene_graph::Id = data[8..24].try_into().unwrap();
            actors.insert(entity);
        } else if data.starts_with(b"BAPHAR01") && data.len() >= 24 {
            // Hair assets carry their own visibility override; keep the emitter
            // pose only when its mesh is renderable (zero-triangle proxies would
            // otherwise be rejected as unbound geometry after removal).
            let entity: ba_scene_graph::Id = data[8..24].try_into().unwrap();
            if snapshot.entity(entity).is_some_and(|e| {
                e.geometry != [0; 16]
                    && snapshot
                        .mesh(e.geometry)
                        .is_some_and(|mesh| mesh.triangles != 0)
            }) {
                actors.insert(entity);
            }
        }
    }
    actors
}

/// The editor retains reusable meshes after their last instance is removed.
/// The worker accepts only bound shapes, light actors and (unless it reads
/// profile-v2 snapshots) one active camera. Project that subset on a private
/// pin; never delete reusable data from MVCC.
pub fn render_view(snapshot: &Snapshot) -> Result<std::borrow::Cow<'_, Snapshot>> {
    render_view_with(snapshot, false)
}

fn render_view_with(
    snapshot: &Snapshot,
    strip_profile_v2: bool,
) -> Result<std::borrow::Cow<'_, Snapshot>> {
    render_view_with_cache(snapshot, strip_profile_v2, None)
}

fn render_view_with_cache<'a>(
    snapshot: &'a Snapshot,
    strip_profile_v2: bool,
    mut finite_uv_cache: Option<&mut std::collections::HashSet<ba_scene_graph::H>>,
) -> Result<std::borrow::Cow<'a, Snapshot>> {
    use crate::scene::{entities, ids, rebuild};
    use std::collections::{HashMap, HashSet};
    let root = snapshot.root_record();
    let active = {
        let camera = snapshot.render_settings().camera;
        snapshot
            .camera(camera)
            .map(|_| camera)
            .or_else(|| ids(snapshot, root.cameras).next())
    };
    let actors = render_view_actors(snapshot);
    let mut used = HashMap::new();
    let mut instanced_geoms = HashSet::new();
    let mut instance_cloud_entities = HashSet::new();
    for id in ids(snapshot, root.assets) {
        let Some(data) = snapshot.asset(id) else {
            continue;
        };
        if data.starts_with(b"BAINST01") && data.len() >= 40 {
            let entity: ba_scene_graph::Id = data[8..24].try_into().unwrap();
            let geometry: ba_scene_graph::Id = data[24..40].try_into().unwrap();
            instance_cloud_entities.insert(entity);
            if snapshot
                .mesh(geometry)
                .is_some_and(|mesh| mesh.triangles != 0)
            {
                instanced_geoms.insert(geometry);
                used.insert(geometry, 1.0);
            }
        }
    }
    let mut project = strip_profile_v2 && ids(snapshot, root.cameras).count() > 1;
    let mut strip_cyc_assets = Vec::new();
    if strip_profile_v2 {
        for id in ids(snapshot, root.assets) {
            if snapshot
                .asset(id)
                .is_some_and(|data| data.starts_with(b"BACYC001"))
            {
                project = true;
                strip_cyc_assets.push(id);
            }
        }
    }
    let mut needs_mesh_rewrite = false;
    let mut remove_entities = Vec::new();
    let mut patched_entities = Vec::new();
    for entity in entities(snapshot) {
        if entity.visibility == 0 && !actors.contains(&entity.id) {
            project = true;
            remove_entities.push(entity.id);
            continue;
        }
        // Source BSG1 keeps the prototype mesh ID on a BAINST01 carrier entity
        // for inspection and bounds queries, but the Cycles worker turns any
        // entity with non-zero geometry into an extra ordinary Object at the
        // carrier's origin. Detach the carrier's geometry in the private render
        // view so the worker treats it as a standalone pose actor while keeping
        // the prototype mesh alive via `instanced_geoms`.
        let is_instance_cloud = instance_cloud_entities.contains(&entity.id);
        let clear_parent = entity.parent != [0; 16];
        let clear_geom = is_instance_cloud
            && (entity.geometry != [0; 16] || entity.override_slots != ba_scene_graph::NULL);
        if clear_parent || clear_geom {
            project = true;
            let mut patched = entity.clone();
            patched.parent = [0; 16];
            if is_instance_cloud {
                patched.geometry = [0; 16];
                patched.override_slots = ba_scene_graph::NULL;
            }
            patched_entities.push(patched);
        }
        if !is_instance_cloud && entity.override_slots != ba_scene_graph::NULL {
            project = true;
            needs_mesh_rewrite = true;
        }
        if is_instance_cloud {
            continue;
        }
        if entity.geometry == [0; 16] {
            if !actors.contains(&entity.id) {
                project = true;
                remove_entities.push(entity.id);
            }
        } else if instanced_geoms.contains(&entity.geometry) {
            used.insert(entity.geometry, 1.0);
        } else if let Some(mesh) = snapshot.mesh(entity.geometry).filter(|m| m.triangles != 0) {
            let scale = unit_scale(&entity.transform);
            if scale != 1. {
                project = true;
                needs_mesh_rewrite = true;
            }
            // Leave shared geometry and motion streams in their original space.
            used.entry(entity.geometry)
                .and_modify(|v| *v = 1.)
                .or_insert_with(|| {
                    if !needs_mesh_rewrite && mesh.uv != ba_scene_graph::NULL {
                        let already_ok = finite_uv_cache
                            .as_deref()
                            .is_some_and(|cache| cache.contains(&mesh.uv));
                        if !already_ok {
                            let bad = snapshot.bytes(mesh.uv).is_some_and(|uv| {
                                uv.as_chunks::<4>()
                                    .0
                                    .iter()
                                    .any(|&v| !f32::from_le_bytes(v).is_finite())
                            });
                            if bad {
                                project = true;
                                needs_mesh_rewrite = true;
                            } else if let Some(cache) = finite_uv_cache.as_deref_mut() {
                                cache.insert(mesh.uv);
                            }
                        }
                    }
                    scale
                });
        } else {
            project = true;
            if !actors.contains(&entity.id) {
                remove_entities.push(entity.id);
            }
        }
    }
    let canonical_lights = lights_are_canonical(snapshot);
    let unused_meshes: Vec<_> = ids(snapshot, root.geometry)
        .filter(|id| !used.contains_key(id))
        .collect();
    if !project && unused_meshes.is_empty() && canonical_lights {
        return Ok(std::borrow::Cow::Borrowed(snapshot));
    }
    // Fast incremental projection: when no mesh buffers need rewriting (no
    // override_slots, no miniature unit_scale, no non-finite UVs), patch only
    // lights/cameras/entities/assets without decoding or rehashing all meshes!
    if !needs_mesh_rewrite {
        let mut patch = ba_scene_graph::SnapshotPatch::default();
        let remove_set: HashSet<_> = remove_entities.iter().copied().collect();
        patch.entities_remove = remove_entities;
        for e in patched_entities {
            if !remove_set.contains(&e.id) {
                patch.entities_put.push(e);
            }
        }
        patch.meshes_remove = unused_meshes;
        for cam_id in ids(snapshot, root.cameras) {
            if Some(cam_id) != active {
                patch.cameras_remove.push(cam_id);
            }
        }
        if snapshot.render_settings().camera != active.unwrap_or_default() {
            let mut render = snapshot.render_settings();
            render.camera = active.unwrap_or_default();
            patch.render = Some(render);
        }
        if !canonical_lights {
            let mut light_list: Vec<_> = ids(snapshot, root.lights)
                .filter_map(|id| {
                    let light = snapshot.light(id)?;
                    let ent = snapshot.entity(light.entity)?;
                    let tf: [u32; 12] = ent.transform.map(f32::to_bits);
                    Some((ent.name, tf, light))
                })
                .collect();
            light_list.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let mut new_lights = BTreeMap::new();
            for (ordinal, (name, _, light)) in light_list.into_iter().enumerate() {
                new_lights.insert(canonical_light_id(name, ordinal), light);
            }
            patch.lights_replace = Some(new_lights);
        }
        patch.assets_remove = strip_cyc_assets;
        let view = snapshot
            .patch_incremental(patch)?
            .with_revision(snapshot.revision())?;
        return Ok(std::borrow::Cow::Owned(view));
    }
    let mut scene = rebuild(snapshot)?;
    scene.cameras.retain(|id, _| Some(*id) == active);
    scene.render.camera = active.unwrap_or_default();
    scene.meshes.retain(|id, _| used.contains_key(id));
    scene.entities.retain(|id, e| {
        // BSG1 transforms are already world space.
        e.parent = [0; 16];
        if instance_cloud_entities.contains(id) {
            e.geometry = [0; 16];
            e.override_slots = ba_scene_graph::NULL;
        }
        actors.contains(id) || (e.visibility != 0 && used.contains_key(&e.geometry))
    });
    {
        let ba_scene_graph::Scene {
            entities: scene_entities,
            meshes,
            resources,
            ..
        } = &mut scene;
        let mut override_meshes: HashMap<
            (ba_scene_graph::Id, ba_scene_graph::H),
            ba_scene_graph::Id,
        > = HashMap::new();
        for entity in scene_entities.values_mut() {
            if entity.override_slots == ba_scene_graph::NULL {
                continue;
            }
            let base_id = entity.geometry;
            let slots_hash = entity.override_slots;
            entity.override_slots = ba_scene_graph::NULL;
            if base_id == [0; 16] {
                continue;
            }
            let new_id = if let Some(&id) = override_meshes.get(&(base_id, slots_hash)) {
                id
            } else {
                let Some(base) = meshes.get(&base_id).cloned() else {
                    continue;
                };
                let Some(bytes) = resources.bytes(slots_hash) else {
                    continue;
                };
                let slots: Vec<ba_scene_graph::Id> = bytes.as_chunks::<16>().0.to_vec();
                let mut hasher = blake3::Hasher::new();
                hasher.update(b"ba-cycles-live/override-mesh/v1\0");
                hasher.update(&base_id);
                hasher.update(&slots_hash);
                let mut salt = 0u32;
                let id = loop {
                    let mut h = hasher.clone();
                    h.update(&salt.to_le_bytes());
                    let mut id = [0u8; 16];
                    id.copy_from_slice(&h.finalize().as_bytes()[..16]);
                    if !meshes.contains_key(&id) && !used.contains_key(&id) {
                        break id;
                    }
                    salt = salt.wrapping_add(1);
                };
                let mut copy = base;
                copy.slots = slots;
                meshes.insert(id, copy);
                let scale = used.get(&base_id).copied().unwrap_or(1.0);
                used.insert(id, scale);
                override_meshes.insert((base_id, slots_hash), id);
                id
            };
            entity.geometry = new_id;
        }
    }
    // Explicit UV output links can feed procedural nodes without an
    // Image Texture. Tangent-space normal maps also request the UV layer.
    // Exclude unused layers from this private projection: some authored
    // meshes carry UVs outside the worker's numeric range even though no
    // shader reads them. Keep the source snapshot and its UV seams intact.
    for mesh in scene.meshes.values_mut() {
        if !mesh.uv.is_empty()
            && !mesh.slots.iter().any(|slot| {
                let graph = &scene.materials[slot];
                graph
                    .nodes
                    .values()
                    .any(|node| matches!(node.ty, "image_texture" | "normal_map"))
                    || graph.links.iter().any(|link| link.out == "UV")
            })
        {
            mesh.uv = Vec::new();
        }
    }
    // BAHAIR01 binds to a curve proxy by its exact position slab hash; never
    // rescale a proxy mesh in place or the worker will drop its strand keys.
    let hair_proxy_positions: HashSet<ba_scene_graph::H> = scene
        .assets
        .0
        .values()
        .filter(|data| data.len() >= 40 && data.starts_with(b"BAHAIR01"))
        .map(|data| data[8..40].try_into().unwrap())
        .collect();
    for e in scene.entities.values_mut() {
        if instanced_geoms.contains(&e.geometry) {
            continue;
        }
        let Some(&scale) = used.get(&e.geometry) else {
            continue;
        };
        if scale == 1. || e.motion != ba_scene_graph::NULL {
            continue;
        }
        if !hair_proxy_positions.is_empty()
            && snapshot
                .mesh(e.geometry)
                .is_some_and(|m| hair_proxy_positions.contains(&m.positions))
        {
            continue;
        }
        let mesh = scene.meshes.get_mut(&e.geometry).unwrap();
        if mesh.deform != ba_scene_graph::NULL
            || mesh.slots.iter().any(|id| {
                scene.materials[id]
                    .nodes
                    .values()
                    .any(|n| n.ty.ends_with("_texture") || n.ty == "texture_coordinate")
            })
        {
            continue;
        }
        for p in mesh.positions.iter_mut().flatten() {
            *p /= scale;
        }
        for row in e.transform.as_chunks_mut::<4>().0 {
            for x in &mut row[..3] {
                *x *= scale;
            }
        }
    }
    // Canonicalize light map keys by owning entity name + transform (leaving entity
    // and camera IDs untouched) so warm and cold imports enumerate multiple lights in
    // identical BTreeMap order regardless of document_id.
    if scene.lights.len() > 1 {
        let mut light_list: Vec<_> = scene
            .lights
            .values()
            .filter_map(|light| {
                let ent = scene.entities.get(&light.entity)?;
                let tf: [u32; 12] = ent.transform.map(f32::to_bits);
                Some((ent.name, tf, light.clone()))
            })
            .collect();
        light_list.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut new_lights = std::collections::BTreeMap::new();
        for (ordinal, (name, _, light)) in light_list.into_iter().enumerate() {
            new_lights.insert(canonical_light_id(name, ordinal), light);
        }
        if !new_lights.keys().eq(scene.lights.keys()) {
            scene.lights = new_lights;
        }
    }
    if strip_profile_v2 {
        scene
            .assets
            .0
            .retain(|_, data| !data.starts_with(b"BACYC001"));
    }
    let view = crate::store::retag(scene.build()?, snapshot.revision())?;
    Ok(std::borrow::Cow::Owned(view))
}
pub(crate) struct StagedInput {
    _dir: tempfile::TempDir,
    pub(crate) bsg: PathBuf,
    pub(crate) arena: PathBuf,
    pub(crate) delta_arena: bool,
    delta_base: Option<Arc<std::collections::HashSet<ba_scene_graph::H>>>,
    arena_empty: bool,
    pub(crate) slab_hashes: Arc<std::collections::HashSet<ba_scene_graph::H>>,
}

impl StagedInput {
    pub(crate) fn create(snapshot: &Snapshot) -> Result<Self> {
        Self::create_with_resident(snapshot, false, None, None)
    }

    /// Return `true` when this staged arena can be decoded against the worker's
    /// current resident slab set.
    ///
    /// Full arenas are self-contained and always reusable. A delta arena encodes
    /// strictly `slab_hashes \ delta_base`, so it is valid only while the worker
    /// is idle with `delta_arena` enabled and holds either that exact base set
    /// or, for a 0-byte delta arena, a superset containing every slab in
    /// `slab_hashes`. Reusing a non-empty delta after the worker has already
    /// loaded `slab_hashes` leaves unread bytes that `bsg_reader.cpp` rejects as
    /// `trailing BSG1 data`, and reusing any delta after a worker restart fails
    /// on missing slabs.
    fn matches_resident(
        &self,
        supports_delta: bool,
        worker_idle: bool,
        current_resident: Option<&Arc<std::collections::HashSet<ba_scene_graph::H>>>,
    ) -> bool {
        let Some(base) = &self.delta_base else {
            return true;
        };
        if !supports_delta || !worker_idle {
            return false;
        }
        let Some(current) = current_resident else {
            return false;
        };
        Arc::ptr_eq(base, current)
            || (self.arena_empty
                && (Arc::ptr_eq(&self.slab_hashes, current) || self.slab_hashes.is_subset(current)))
    }

    fn create_with_resident(
        snapshot: &Snapshot,
        strip_profile_v2: bool,
        resident: Option<&Arc<std::collections::HashSet<ba_scene_graph::H>>>,
        finite_uv_cache: Option<&mut std::collections::HashSet<ba_scene_graph::H>>,
    ) -> Result<Self> {
        let snapshot = render_view_with_cache(snapshot, strip_profile_v2, finite_uv_cache)?;
        let descriptor = snapshot.descriptor();
        if descriptor.len() < ba_scene_graph::wire::HEADER {
            bail!(
                "snapshot descriptor length {} out of range",
                descriptor.len()
            );
        }
        let slabs = snapshot.slabs().len();
        if slabs == 0 {
            bail!("snapshot slab count {slabs} out of range");
        }
        let mut arena_len = 0u64;
        for slab in snapshot.slabs() {
            let len = u64::try_from(slab.bytes().len())
                .map_err(|_| anyhow!("snapshot slab too large"))?;
            let rounded = if len == 0 {
                64
            } else {
                len.checked_add(63)
                    .map(|v| v / 64 * 64)
                    .ok_or_else(|| anyhow!("snapshot arena size overflow"))?
            };
            arena_len = arena_len
                .checked_add(rounded)
                .ok_or_else(|| anyhow!("snapshot arena size overflow"))?;
        }
        let dir = tempfile::Builder::new()
            .prefix("ba-cycles-live-")
            .tempdir()
            .context("creating snapshot lease directory")?;
        let bsg = dir.path().join("scene.bsg");
        let arena = dir.path().join("scene.bin");
        fs::write(&bsg, &descriptor).context("writing BSG1 descriptor lease")?;
        let delta_arena = resident.is_some();
        let mut arena_empty = true;
        let mut slab_hashes = std::collections::HashSet::with_capacity(slabs);
        let mut writer =
            io::BufWriter::new(File::create(&arena).context("creating BSG1 arena lease")?);
        let zeros = [0u8; 64];
        for slab in snapshot.slabs() {
            let h = slab.entry.hash;
            slab_hashes.insert(h);
            if resident.is_some_and(|known| known.contains(&h)) {
                continue;
            }
            arena_empty = false;
            let bytes = slab.bytes();
            writer
                .write_all(bytes)
                .context("writing BSG1 arena lease")?;
            let padding = if bytes.is_empty() {
                64
            } else {
                (64 - bytes.len() % 64) % 64
            };
            if padding > 0 {
                writer
                    .write_all(&zeros[..padding])
                    .context("padding BSG1 arena lease")?;
            }
        }
        writer.flush().context("flushing BSG1 arena lease")?;
        drop(writer);
        Ok(Self {
            _dir: dir,
            bsg,
            arena,
            delta_arena,
            delta_base: resident.map(Arc::clone),
            arena_empty,
            slab_hashes: Arc::new(slab_hashes),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn control_line(
        &self,
        request_id: Option<u64>,
        revision: u64,
        width: u32,
        height: u32,
        samples: &[u32],
        denoise: bool,
        denoise_start_sample: u32,
    ) -> Result<Vec<u8>> {
        let bsg = self
            .bsg
            .to_str()
            .ok_or_else(|| anyhow!("snapshot descriptor path is not UTF-8"))?;
        let arena = self
            .arena
            .to_str()
            .ok_or_else(|| anyhow!("snapshot arena path is not UTF-8"))?;
        let mut message = serde_json::json!({
            "revision": revision,
            "bsg_path": bsg,
            "arena_path": arena,
            "width": width,
            "height": height,
            "progressive_samples": samples,
            "denoise_start_sample": denoise_start_sample,
            "cancel_previous": true,
        });
        if let Some(request_id) = request_id {
            message["request_id"] = serde_json::json!(request_id);
            message["denoise"] = serde_json::json!(denoise);
        }
        if self.delta_arena {
            message["delta_arena"] = serde_json::json!(true);
        }
        let line = serde_json::to_string(&message).context("encoding worker control request")?;
        let mut bytes = line.into_bytes();
        bytes.push(b'\n');
        Ok(bytes)
    }
}

struct Notification {
    frame_seq: u64,
    revision: u64,
    request_id: u64,
    samples_done: u32,
    width: u32,
    height: u32,
    denoised: Option<bool>,
    elapsed_ms: f64,
    shm_path: String,
}

enum WorkerMessage {
    Error(String),
    Frame(Notification),
}

fn json_u64(object: &serde_json::Map<String, Value>, key: &str) -> Result<u64, String> {
    object
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("worker notification has invalid {key}"))
}

fn json_u32(object: &serde_json::Map<String, Value>, key: &str) -> Result<u32, String> {
    let value = json_u64(object, key)?;
    u32::try_from(value).map_err(|_| format!("worker notification has out-of-range {key}"))
}

fn parse_worker_line(line: &str) -> Result<WorkerMessage, String> {
    let value: Value =
        serde_json::from_str(line).map_err(|e| format!("invalid worker JSON: {e}"))?;
    let object = value
        .as_object()
        .ok_or_else(|| "worker notification is not an object".to_owned())?;
    if let Some(error) = object.get("error") {
        let message = error
            .as_str()
            .ok_or_else(|| "worker error notification is not a string".to_owned())?;
        return Ok(WorkerMessage::Error(message.to_owned()));
    }
    let denoised = match object.get("denoised") {
        None => None,
        Some(Value::Bool(value)) => Some(*value),
        Some(Value::Number(value)) => match value.as_u64() {
            Some(0) => Some(false),
            Some(1) => Some(true),
            _ => return Err("worker notification has invalid denoised flag".to_owned()),
        },
        _ => return Err("worker notification has invalid denoised flag".to_owned()),
    };
    let elapsed_ms = object
        .get("elapsed_ms")
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite() && *value >= 0.0)
        .ok_or_else(|| "worker notification has invalid elapsed_ms".to_owned())?;
    let shm_path = object
        .get("shm_path")
        .and_then(Value::as_str)
        .filter(|path| !path.is_empty() && path.len() <= 65_536 && !path.contains('\0'))
        .ok_or_else(|| "worker notification has invalid shm_path".to_owned())?
        .to_owned();
    let revision = json_u64(object, "revision")?;
    let request_id = match object.get("request_id") {
        None => revision,
        Some(_) => json_u64(object, "request_id")?,
    };
    Ok(WorkerMessage::Frame(Notification {
        frame_seq: json_u64(object, "frame_seq")?,
        revision,
        request_id,
        samples_done: json_u32(object, "samples_done")?,
        width: json_u32(object, "width")?,
        height: json_u32(object, "height")?,
        denoised,
        elapsed_ms,
        shm_path,
    }))
}

fn le_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn le_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
        bytes[offset + 4],
        bytes[offset + 5],
        bytes[offset + 6],
        bytes[offset + 7],
    ])
}

fn le_f64(bytes: &[u8], offset: usize) -> f64 {
    f64::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
        bytes[offset + 4],
        bytes[offset + 5],
        bytes[offset + 6],
        bytes[offset + 7],
    ])
}

fn read_frame(
    notification: &Notification,
    verify_request_id: Option<u64>,
    need_linear: bool,
) -> Result<Option<LiveFrame>, String> {
    let mut file = match File::open(&notification.shm_path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(format!(
                "opening shm frame {}: {error}",
                notification.shm_path
            ));
        }
    };
    let pixels = u64::from(notification.width) * u64::from(notification.height);
    let expected = pixels
        .checked_mul(20)
        .and_then(|payload| payload.checked_add(HEADER_LEN as u64))
        .ok_or_else(|| "shm frame size overflow".to_owned())?;
    let metadata = file
        .metadata()
        .map_err(|e| format!("reading shm frame metadata: {e}"))?;
    if metadata.len() != expected {
        return Err(format!(
            "shm frame size {} does not match expected {expected}",
            metadata.len()
        ));
    }
    // Do not form an immutable Rust slice over pixels the worker may
    // concurrently overwrite. Only map the protocol's aligned atomic word;
    // copy everything else through the open file handle between acquires.
    let map = memmap2::MmapOptions::new()
        .len(8)
        .map_raw_read_only(&file)
        .map_err(|e| format!("mapping shm frame sequence: {e}"))?;
    let sequence_ptr = map.as_ptr().cast::<AtomicU64>();
    if !(sequence_ptr as usize).is_multiple_of(std::mem::align_of::<AtomicU64>()) {
        return Err("shm frame header is misaligned".to_owned());
    }
    let load_sequence = || {
        // SAFETY: sequence_ptr points into the live read-only mapping, is
        // aligned, and the worker updates frame_seq with release semantics.
        unsafe { (*sequence_ptr).load(Ordering::Acquire) }
    };
    let first = load_sequence();
    if first != notification.frame_seq {
        return Ok(None);
    }
    let mut header = [0u8; HEADER_LEN];
    let pixel_count = usize::try_from(pixels).map_err(|_| "pixel count overflow".to_owned())?;
    let mut rgba8 = vec![0; pixel_count * 4];
    file.read_exact(&mut header)
        .and_then(|()| file.read_exact(&mut rgba8))
        .map_err(|e| format!("reading AgX frame: {e}"))?;
    let linear = if need_linear {
        let mut linear = vec![[0.0f32; 4]; pixel_count];
        // Read directly into the final allocation, still between sequence
        // checks. This buffer is private, never a view into a writable slot.
        // SAFETY: [f32; 4] has no padding, all bit patterns are valid, and
        // the exclusive byte borrow ends before the next use of linear.
        let len = size_of_val(linear.as_slice());
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(linear.as_mut_ptr().cast::<u8>(), len) };
        file.read_exact(bytes)
            .map_err(|e| format!("reading linear frame: {e}"))?;
        #[cfg(target_endian = "big")]
        for value in linear.as_flattened_mut() {
            *value = f32::from_bits(value.to_bits().swap_bytes());
        }
        linear
    } else {
        Vec::new()
    };
    fence(Ordering::SeqCst);
    let second = load_sequence();
    if second != first {
        return Ok(None);
    }
    if le_u64(&header, 0) != notification.frame_seq {
        return Err("shm frame_seq does not match notification".to_owned());
    }
    if le_u64(&header, 8) != notification.revision {
        return Err("shm revision does not match notification".to_owned());
    }
    if le_u32(&header, 16) != notification.samples_done {
        return Err("shm samples_done does not match notification".to_owned());
    }
    if le_u32(&header, 20) != notification.width || le_u32(&header, 24) != notification.height {
        return Err("shm dimensions do not match notification".to_owned());
    }
    let denoised = match le_u32(&header, 28) {
        0 => false,
        1 => true,
        _ => return Err("shm denoised flag is not 0 or 1".to_owned()),
    };
    if notification.denoised.is_some_and(|flag| flag != denoised) {
        return Err("shm denoised flag does not match notification".to_owned());
    }
    let elapsed_ms = le_f64(&header, 32);
    if !elapsed_ms.is_finite() || elapsed_ms < 0.0 {
        return Err("shm elapsed_ms is invalid".to_owned());
    }
    if let Some(expected) = verify_request_id
        && le_u64(&header, 40) != expected
    {
        return Err("shm request_id does not match notification".to_owned());
    }
    let tolerance = 1e-9 * elapsed_ms.abs().max(1.0);
    if (elapsed_ms - notification.elapsed_ms).abs() > tolerance {
        return Err("shm elapsed_ms does not match notification".to_owned());
    }
    if need_linear
        && linear
            .as_flattened()
            .iter()
            .fold(false, |bad, value| bad | !value.is_finite())
    {
        return Err("shm linear framebuffer contains a non-finite value".to_owned());
    }
    Ok(Some(LiveFrame {
        revision: notification.revision,
        samples_done: notification.samples_done,
        width: notification.width,
        height: notification.height,
        elapsed_ms,
        rgba8,
        linear,
    }))
}

struct InFlight {
    orig_revision: u64,
    width: u32,
    height: u32,
    samples: Vec<u32>,
    _denoise: bool,
    need_linear: bool,
    staged: Arc<StagedInput>,
}

#[derive(Clone)]
struct PendingRender {
    request_id: u64,
    snapshot: Arc<Snapshot>,
    width: u32,
    height: u32,
    samples: Vec<u32>,
    denoise: bool,
    need_linear: bool,
}

struct Supervisor {
    store: SceneStore,
    subscription: Subscription,
    config: Config,
    features: WorkerFeatures,
    shared: Arc<Shared>,
    viewport: Viewport,
    worker: Option<WorkerProc>,
    staged: BTreeMap<u64, Arc<StagedInput>>,
    inflight: BTreeMap<u64, InFlight>,
    last_staged: Option<([u8; 32], u64, bool, Arc<StagedInput>)>,
    worker_resident: Option<Arc<std::collections::HashSet<ba_scene_graph::H>>>,
    finite_uv_cache: std::collections::HashSet<ba_scene_graph::H>,
    last_explicit: Option<PendingRender>,
    pending_explicit: VecDeque<PendingRender>,
    pending_subscription: Option<(u64, u64)>,
    explicit_only: bool,
    latest_revision: u64,
    sent_request: Option<u64>,
    superseding: bool,
    last_frame_seq: u64,
    last_delivered: Option<(u64, u32)>,
    seen_shm: Vec<PathBuf>,
    recent_failures: VecDeque<Instant>,
    consecutive_failures: usize,
    rejected: Option<u64>,
    next_spawn: Option<Instant>,
    fatal: bool,
}

impl Supervisor {
    fn new(
        store: SceneStore,
        subscription: Subscription,
        config: Config,
        features: WorkerFeatures,
        shared: Arc<Shared>,
        viewport: Viewport,
        explicit_only: bool,
    ) -> Result<Self> {
        let latest_revision = subscription.cursor();
        let mut supervisor = Self {
            store,
            subscription,
            config,
            features,
            shared,
            viewport,
            worker: None,
            staged: BTreeMap::new(),
            inflight: BTreeMap::new(),
            last_staged: None,
            worker_resident: None,
            finite_uv_cache: std::collections::HashSet::new(),
            last_explicit: None,
            pending_explicit: VecDeque::new(),
            pending_subscription: None,
            explicit_only,
            latest_revision,
            sent_request: None,
            superseding: false,
            last_frame_seq: 0,
            last_delivered: None,
            seen_shm: Vec::new(),
            recent_failures: VecDeque::new(),
            consecutive_failures: 0,
            rejected: None,
            next_spawn: None,
            fatal: false,
        };
        if !explicit_only {
            supervisor.queue_subscription(latest_revision)?;
        }
        Ok(supervisor)
    }

    fn start_worker(&mut self) -> Result<()> {
        let worker = WorkerProc::spawn(&self.config)?;
        let pid = u64::from(worker.child.id());
        self.worker = Some(worker);
        self.shared.worker_pid.store(pid, Ordering::Release);
        self.sent_request = None;
        self.superseding = false;
        self.last_frame_seq = 0;
        self.last_delivered = None;
        self.reset_worker_resident();
        Ok(())
    }

    fn reset_worker_resident(&mut self) {
        self.worker_resident = None;
        if self
            .last_staged
            .as_ref()
            .is_some_and(|(_, _, _, staged)| staged.delta_arena)
        {
            self.last_staged = None;
        }
    }

    fn queue_subscription(&mut self, revision: u64) -> Result<()> {
        let request_id = self.shared.allocate_request_id()?;
        self.pending_subscription = Some((request_id, revision));
        Ok(())
    }

    fn reattach_store(&mut self, store: SceneStore) {
        self.store = store;
        self.subscription = self.store.subscribe("ba-core.cycles-live");
        let head = self.store.head().revision();
        self.latest_revision = head;
        self.shared.latest_revision.store(head, Ordering::Release);
        self.pending_subscription = None;
        self.reset_worker_resident();
        self.last_staged = None;
        if !self.explicit_only
            && let Err(error) = self.queue_subscription(head)
        {
            self.fatal_close(format!("scheduling live render: {error:#}"));
        }
    }

    fn drain_commands(&mut self) {
        let mut commands = Vec::new();
        self.shared.take_commands(&mut commands);
        for command in commands {
            if self.fatal {
                break;
            }
            match command {
                SupervisorCmd::Render {
                    request_id,
                    snapshot,
                    width,
                    height,
                    samples,
                    denoise,
                    need_linear,
                } => self.pending_explicit.push_back(PendingRender {
                    request_id,
                    snapshot,
                    width,
                    height,
                    samples,
                    denoise,
                    need_linear,
                }),
                SupervisorCmd::Reattach(store) => self.reattach_store(store),
            }
        }
    }

    fn poll_store(&mut self) {
        let mut newest = self.latest_revision;
        // A continuous writer must not starve shutdown or stdout draining.
        for _ in 0..MAX_OUTPUT_EVENTS_PER_TICK {
            let Some(delta) = self.subscription.try_recv() else {
                break;
            };
            if delta.revision > newest {
                newest = delta.revision;
            }
        }
        let head = self.store.head().revision();
        if head > newest {
            newest = head;
        }
        if newest > self.latest_revision {
            self.latest_revision = newest;
            self.shared
                .latest_revision
                .fetch_max(newest, Ordering::AcqRel);
            if !self.explicit_only
                && let Err(error) = self.queue_subscription(newest)
            {
                self.fatal_close(format!("scheduling live render: {error:#}"));
            }
        }
    }

    fn release_staged_upto(&mut self, request_id: u64) {
        let old: Vec<u64> = self
            .staged
            .range(..=request_id)
            .map(|(key, _)| *key)
            .collect();
        for key in old {
            self.staged.remove(&key);
        }
    }

    fn track_shm(&mut self, path: &Path) {
        self.seen_shm.retain(|item| item != path && item.exists());
        self.seen_shm.push(path.to_path_buf());
    }

    fn cleanup_shm(&mut self) {
        for path in self.seen_shm.drain(..) {
            let _ = fs::remove_file(path);
        }
    }

    fn stop_and_cleanup(&mut self, grace: Duration) {
        if let Some(worker) = self.worker.take() {
            worker.stop(grace, &self.shared);
        }
        self.shared.worker_pid.store(0, Ordering::Release);
        self.staged.clear();
        self.inflight.clear();
        self.cleanup_shm();
        self.sent_request = None;
        self.superseding = false;
        self.last_frame_seq = 0;
        self.last_delivered = None;
        self.reset_worker_resident();
    }

    fn fatal_close(&mut self, message: String) {
        if self.fatal {
            return;
        }
        self.fatal = true;
        let request_id = self.shared.latest_request_id.load(Ordering::Acquire);
        self.shared.push_error(request_id, message.clone());
        self.shared.close(message);
    }

    fn requeue_after_failure(&mut self) {
        if self.fatal {
            return;
        }
        if !self.explicit_only {
            if let Err(error) = self.queue_subscription(self.latest_revision) {
                self.fatal_close(format!("scheduling live render: {error:#}"));
            }
            return;
        }
        let Some(last) = self.last_explicit.take() else {
            return;
        };
        let latest = self.shared.latest_request_id.load(Ordering::Acquire);
        if last.request_id < latest {
            return;
        }
        self.pending_explicit.push_front(last);
    }

    fn worker_failed(&mut self, reason: String) {
        if self.shared.stopped.load(Ordering::Acquire) {
            return;
        }
        self.stop_and_cleanup(ERROR_GRACE);
        let now = Instant::now();
        self.recent_failures.push_back(now);
        while let Some(&front) = self.recent_failures.front() {
            if now.saturating_duration_since(front) > RESTART_WINDOW {
                self.recent_failures.pop_front();
            } else {
                break;
            }
        }
        self.consecutive_failures += 1;
        if self.consecutive_failures >= MAX_RESTARTS || self.recent_failures.len() >= MAX_RESTARTS {
            let message = format!("Cycles worker failed repeatedly: {reason}");
            self.fatal_close(message);
            return;
        }
        let attempt = self.recent_failures.len() as u32;
        self.next_spawn = Some(now + RESTART_DELAY * attempt);
        self.requeue_after_failure();
    }

    fn report_and_restart(&mut self, message: String) {
        let failed = self
            .sent_request
            .or_else(|| self.inflight.keys().next_back().copied())
            .unwrap_or_else(|| self.shared.latest_request_id.load(Ordering::Acquire));
        self.shared.push_error(failed, message.clone());
        self.worker_failed(message);
    }

    fn drain_log(&mut self) {
        if let Some(worker) = &mut self.worker {
            self.shared.drain_log(&mut worker.log);
        }
    }

    fn poll_output(&mut self) {
        self.drain_log();
        let mut disconnected = false;
        for _ in 0..MAX_OUTPUT_EVENTS_PER_TICK {
            let Some(worker) = &self.worker else { return };
            if self.fatal || self.shared.stopped.load(Ordering::Acquire) {
                return;
            }
            match worker.rx.try_recv() {
                Ok(Output::Line(line)) => {
                    self.drain_log();
                    self.handle_line(&line);
                }
                Ok(Output::Failure(message)) => self.report_and_restart(message),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            }
        }
        if (disconnected || self.worker.as_ref().is_some_and(|w| w.writer.is_finished()))
            && self.worker.is_some()
            && !self.fatal
            && !self.shared.stopped.load(Ordering::Acquire)
        {
            self.worker_failed("worker exited or closed stdout".to_owned());
        }
    }

    fn handle_line(&mut self, line: &str) {
        match parse_worker_line(line) {
            Err(message) => self.report_and_restart(message),
            Ok(WorkerMessage::Error(message)) => {
                // Snapshot errors are deterministic. Do not spin on the same
                // input or exhaust the process crash budget. An untagged
                // error with multiple requests in flight may be stale: retry
                // the newest request alone to disambiguate it.
                if !self.superseding {
                    let failed = self
                        .sent_request
                        .unwrap_or_else(|| self.shared.latest_request_id.load(Ordering::Acquire));
                    self.shared.push_error(failed, message);
                    self.rejected = Some(failed);
                    if self
                        .last_explicit
                        .as_ref()
                        .is_some_and(|pending| pending.request_id == failed)
                    {
                        self.last_explicit = None;
                    }
                    self.stop_and_cleanup(ERROR_GRACE);
                } else {
                    self.stop_and_cleanup(ERROR_GRACE);
                    self.requeue_after_failure();
                }
            }
            Ok(WorkerMessage::Frame(notification)) => self.handle_notification(notification),
        }
    }

    fn handle_notification(&mut self, notification: Notification) {
        if notification.frame_seq == 0 || notification.frame_seq <= self.last_frame_seq {
            self.report_and_restart(format!(
                "non-increasing worker frame sequence {} after {}",
                notification.frame_seq, self.last_frame_seq
            ));
            return;
        }
        self.last_frame_seq = notification.frame_seq;
        let request_id = notification.request_id;
        let latest_request = self.shared.latest_request_id.load(Ordering::Acquire);
        if request_id < latest_request {
            // Stale frame from a request superseded by a newer one.
            self.release_staged_upto(request_id);
            return;
        }
        let Some((orig_revision, width, height, sample_ok, last_sample, need_linear)) =
            self.inflight.get(&request_id).map(|inflight| {
                (
                    inflight.orig_revision,
                    inflight.width,
                    inflight.height,
                    inflight.samples.contains(&notification.samples_done),
                    *inflight.samples.last().unwrap(),
                    inflight.need_linear,
                )
            })
        else {
            self.report_and_restart(format!("worker frame for unknown request {request_id}"));
            return;
        };
        if notification.width != width || notification.height != height {
            self.report_and_restart(format!(
                "worker frame dimensions {}x{} do not match request {}x{}",
                notification.width, notification.height, width, height
            ));
            return;
        }
        if !sample_ok {
            self.report_and_restart(format!(
                "worker reported unrequested sample milestone {}",
                notification.samples_done
            ));
            return;
        }
        // Stream::prepare fully reads the descriptor and arena before
        // session.start(). The first frame acknowledges both input files.
        self.release_staged_upto(request_id);
        if self.sent_request == Some(request_id) {
            self.superseding = false;
            if let Some(inflight) = self.inflight.get(&request_id) {
                self.worker_resident = Some(Arc::clone(&inflight.staged.slab_hashes));
            }
        }
        let shm_path = PathBuf::from(&notification.shm_path);
        let private = self
            .worker
            .as_ref()
            .is_some_and(|worker| shm_path.parent() == Some(worker.scratch.path()));
        // Linux uses /dev/shm regardless of TMPDIR. Only clean up paths
        // matching the worker's exact mkstemp template, never arbitrary paths.
        let linux_slot = is_linux_slot(&shm_path);
        if !private && !linux_slot {
            self.report_and_restart("unexpected worker framebuffer path".to_owned());
            return;
        }
        if linux_slot {
            self.track_shm(&shm_path);
        }
        let latest = self.shared.latest_request_id.load(Ordering::Acquire);
        if request_id < latest {
            return;
        }
        if let Some((last_request, samples)) = self.last_delivered {
            if request_id == last_request && notification.samples_done <= samples {
                return;
            }
            if request_id < last_request {
                return;
            }
        }
        let verify_request_id = self.features.request_id.then_some(request_id);
        match read_frame(&notification, verify_request_id, need_linear) {
            Ok(None) => {}
            Ok(Some(mut frame)) => {
                frame.revision = orig_revision;
                self.last_delivered = Some((request_id, frame.samples_done));
                self.consecutive_failures = 0;
                // Publish a separate encoded snapshot without removing the
                // raw frame from the local recv_timeout queue. Local-only
                // renderers keep the viewport inactive and skip PNG work.
                let converged = frame.samples_done == last_sample;
                if converged
                    && self
                        .last_explicit
                        .as_ref()
                        .is_some_and(|pending| pending.request_id == request_id)
                {
                    self.last_explicit = None;
                }
                if converged || self.viewport.is_active() {
                    self.viewport.stage(&frame, converged);
                }
                self.shared.push_frame(request_id, frame);
            }
            Err(message) => self.report_and_restart(message),
        }
    }

    fn pump_pending(&mut self) {
        if self.worker.is_none() || self.fatal || self.shared.stopped.load(Ordering::Acquire) {
            return;
        }
        if self.staged.len() >= MAX_STAGED {
            return;
        }
        let pending = if let Some(pending) = self.pending_explicit.pop_front() {
            pending
        } else if let Some((request_id, revision)) = self.pending_subscription.take() {
            let snapshot = match self.store.pin(revision) {
                Some(snapshot) if snapshot.revision() == revision => snapshot,
                _ => {
                    self.fatal_close(format!("snapshot revision {revision} is unavailable"));
                    return;
                }
            };
            PendingRender {
                request_id,
                snapshot,
                width: self.config.width,
                height: self.config.height,
                samples: self.config.samples.clone(),
                denoise: self.config.denoise,
                need_linear: true,
            }
        } else {
            return;
        };
        let orig_revision = pending.snapshot.revision();
        let worker_revision = if self.features.request_id {
            orig_revision
        } else {
            pending.request_id
        };
        let root = pending.snapshot.root();
        let strip_profile_v2 = !self.features.profile_v2;
        let worker_idle = self.sent_request.is_none_or(|previous| {
            self.inflight.get(&previous).is_some_and(|inflight| {
                self.last_delivered == Some((previous, *inflight.samples.last().unwrap()))
            })
        });
        let cached = self
            .inflight
            .get(&pending.request_id)
            .map(|previous| &previous.staged)
            .filter(|staged| {
                staged.matches_resident(
                    self.features.delta_arena,
                    worker_idle,
                    self.worker_resident.as_ref(),
                )
            })
            .or_else(|| {
                self.last_staged
                    .as_ref()
                    .filter(|(cached_root, cached_revision, cached_strip, staged)| {
                        *cached_root == root
                            && *cached_revision == worker_revision
                            && *cached_strip == strip_profile_v2
                            && staged.matches_resident(
                                self.features.delta_arena,
                                worker_idle,
                                self.worker_resident.as_ref(),
                            )
                    })
                    .map(|(_, _, _, staged)| staged)
            })
            .map(Arc::clone);
        let staged = if let Some(staged) = cached {
            staged
        } else {
            let retagged;
            let source = if self.features.request_id {
                pending.snapshot.as_ref()
            } else {
                match pending.snapshot.with_revision(pending.request_id) {
                    Ok(snapshot) => {
                        retagged = snapshot;
                        &retagged
                    }
                    Err(error) => {
                        self.fatal_close(format!(
                            "retagging snapshot revision {orig_revision}: {error:#}"
                        ));
                        return;
                    }
                }
            };
            let resident = if self.features.delta_arena && worker_idle {
                self.worker_resident.clone()
            } else {
                // Sending a full arena resets resident state once prepared.
                self.worker_resident = None;
                None
            };
            match StagedInput::create_with_resident(
                source,
                strip_profile_v2,
                resident.as_ref(),
                Some(&mut self.finite_uv_cache),
            ) {
                Ok(staged) => Arc::new(staged),
                Err(error) => {
                    self.fatal_close(format!(
                        "staging snapshot revision {orig_revision}: {error:#}"
                    ));
                    return;
                }
            }
        };
        let request_id_field = self.features.request_id.then_some(pending.request_id);
        let revision_field = if self.features.request_id {
            orig_revision
        } else {
            pending.request_id
        };
        let denoise_start: u32 = if self.features.request_id {
            if pending.denoise { 1 } else { 0 }
        } else if pending.denoise || pending.samples.len() > 1 {
            1
        } else {
            0
        };
        let line = match staged.control_line(
            request_id_field,
            revision_field,
            pending.width,
            pending.height,
            &pending.samples,
            pending.denoise,
            denoise_start,
        ) {
            Ok(line) => line,
            Err(error) => {
                self.fatal_close(format!(
                    "encoding snapshot revision {orig_revision}: {error:#}"
                ));
                return;
            }
        };
        if !self.explicit_only {
            let head = self.store.head().revision();
            if head > self.latest_revision {
                self.latest_revision = head;
                self.shared
                    .latest_revision
                    .fetch_max(head, Ordering::AcqRel);
                if self.pending_subscription.is_none()
                    && let Err(error) = self.queue_subscription(head)
                {
                    self.fatal_close(format!("scheduling live render: {error:#}"));
                    return;
                }
                // Still dispatch the completed lease under continuous edits.
                // Keep the newer revision pending for the next supervisor tick.
            }
        }
        let previous_unfinished = self
            .sent_request
            .and_then(|previous| {
                self.inflight
                    .get(&previous)
                    .map(|inflight| (previous, *inflight.samples.last().unwrap()))
            })
            .is_some_and(|(previous, last)| self.last_delivered != Some((previous, last)));
        self.staged.insert(pending.request_id, Arc::clone(&staged));
        self.inflight.insert(
            pending.request_id,
            InFlight {
                orig_revision,
                width: pending.width,
                height: pending.height,
                samples: pending.samples.clone(),
                _denoise: pending.denoise,
                need_linear: pending.need_linear,
                staged: Arc::clone(&staged),
            },
        );
        self.inflight.retain(|&id, _| id >= pending.request_id);
        self.last_staged = Some((root, worker_revision, strip_profile_v2, Arc::clone(&staged)));
        if self.explicit_only {
            self.last_explicit = Some(pending.clone());
        }
        if self
            .worker
            .as_ref()
            .unwrap()
            .requests
            .try_send(line)
            .is_err()
        {
            self.worker_failed("worker control channel closed".into());
        } else {
            // Even after the first frame has released the old input files
            // its remaining samples can fail while cancellation is pending.
            self.sent_request = Some(pending.request_id);
            self.superseding = previous_unfinished;
            // Resident slabs are unknown again until a frame notification
            // confirms the worker finished Stream::prepare for this request.
            self.worker_resident = None;
        }
    }

    fn run(&mut self) {
        while !self.fatal && !self.shared.stopped.load(Ordering::Acquire) {
            self.drain_commands();
            self.poll_store();
            self.poll_output();
            if self.fatal || self.shared.stopped.load(Ordering::Acquire) {
                break;
            }
            if self.worker.is_none() {
                let latest_request = self.shared.latest_request_id.load(Ordering::Acquire);
                if self.rejected == Some(latest_request) {
                    self.shared.wait_for_work();
                    continue;
                }
                if let Some(deadline) = self.next_spawn {
                    if Instant::now() < deadline {
                        self.shared.wait_for_work();
                        continue;
                    }
                    self.next_spawn = None;
                }
                if let Err(error) = self.start_worker() {
                    self.fatal_close(format!("restarting Cycles worker failed: {error:#}"));
                    break;
                }
            }
            if !self.fatal {
                self.pump_pending();
            }
            self.poll_store();
            if self.fatal || self.shared.stopped.load(Ordering::Acquire) {
                break;
            }
            self.shared.wait_for_work();
        }
        let grace = if self.fatal {
            ERROR_GRACE
        } else {
            SHUTDOWN_GRACE
        };
        self.stop_and_cleanup(grace);
    }
}

/// Live supervisor for one persistent `ba-cycles-worker --serve stdio` child.
pub struct LiveRenderer {
    store: Mutex<SceneStore>,
    shared: Arc<Shared>,
    worker: Mutex<Option<JoinHandle<()>>>,
    config: LiveConfig,
    viewport: Viewport,
    binary: PathBuf,
    features: WorkerFeatures,
    explicit_only: bool,
}

impl LiveRenderer {
    pub fn start(store: &SceneStore, config: LiveConfig) -> Result<Self> {
        Self::start_with_viewport(store, config, Viewport::default())
    }

    pub fn start_idle(store: &SceneStore, config: LiveConfig) -> Result<Self> {
        Self::start_inner(store, config, Viewport::default(), true)
    }

    pub(crate) fn start_with_viewport(
        store: &SceneStore,
        config: LiveConfig,
        viewport: Viewport,
    ) -> Result<Self> {
        Self::start_inner(store, config, viewport, false)
    }

    fn start_inner(
        store: &SceneStore,
        config: LiveConfig,
        viewport: Viewport,
        explicit_only: bool,
    ) -> Result<Self> {
        let requested = config.clone();
        let config = prepare_config(config)?;
        let features = worker_features(&config.binary);
        let binary = config.binary.clone();
        let store_for_supervisor = store.clone();
        let store_for_reader = store.clone();
        let subscription = store_for_supervisor.subscribe("ba-core.cycles-live");
        let initial_revision = subscription.cursor();
        let shared = Arc::new(Shared::new(initial_revision));
        let shared_for_thread = Arc::clone(&shared);
        let viewport_for_thread = viewport.clone();
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), String>>(1);
        let handle = thread::Builder::new()
            .name("ba-cycles-live-supervisor".to_owned())
            .spawn(move || {
                let mut supervisor = match Supervisor::new(
                    store_for_supervisor,
                    subscription,
                    config,
                    features,
                    shared_for_thread,
                    viewport_for_thread,
                    explicit_only,
                ) {
                    Ok(supervisor) => supervisor,
                    Err(error) => {
                        let _ = ready_tx.send(Err(format!("{error:#}")));
                        return;
                    }
                };
                match supervisor.start_worker() {
                    Ok(()) => {
                        if ready_tx.send(Ok(())).is_err() {
                            supervisor.stop_and_cleanup(SHUTDOWN_GRACE);
                            return;
                        }
                    }
                    Err(error) => {
                        let _ = ready_tx.send(Err(format!("{error:#}")));
                        supervisor.stop_and_cleanup(SHUTDOWN_GRACE);
                        return;
                    }
                }
                supervisor.run();
            })
            .context("spawning live Cycles supervisor thread")?;
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                store: Mutex::new(store_for_reader),
                shared,
                worker: Mutex::new(Some(handle)),
                config: requested,
                viewport,
                binary,
                features,
                explicit_only,
            }),
            Ok(Err(message)) => {
                let _ = handle.join();
                Err(anyhow!(message))
            }
            Err(_) => {
                let _ = handle.join();
                Err(anyhow!("live Cycles supervisor failed to start"))
            }
        }
    }

    pub(crate) fn binary(&self) -> &Path {
        &self.binary
    }

    /// Shader limits the worker reported since the last call.
    pub(crate) fn take_shader_limits(&self) -> shader_limits::Notices {
        std::mem::take(&mut self.shared.lock().shader_limits)
    }

    pub(crate) fn is_explicit_only(&self) -> bool {
        self.explicit_only
    }

    pub fn is_closed(&self) -> bool {
        self.shared.stopped.load(Ordering::Acquire) || self.shared.lock().closed.is_some()
    }

    pub fn config(&self) -> &LiveConfig {
        &self.config
    }

    pub fn worker_pid(&self) -> Option<u32> {
        let pid = self.shared.worker_pid.load(Ordering::Acquire);
        if pid == 0 {
            return None;
        }
        u32::try_from(pid).ok()
    }

    pub fn is_compatible(&self, config: &LiveConfig) -> Result<bool> {
        if self.is_closed() {
            return Ok(false);
        }
        let requested = discover_binary(&config.binary)?;
        let requested = fs::canonicalize(&requested).unwrap_or(requested);
        let current = fs::canonicalize(&self.binary).unwrap_or_else(|_| self.binary.clone());
        if requested != current {
            return Ok(false);
        }
        if !normalized_device(&config.device)
            .eq_ignore_ascii_case(normalized_device(&self.config.device))
        {
            return Ok(false);
        }
        Ok(self.features.request_id || config.denoise == self.config.denoise)
    }

    /// Attach a remote viewport consumer. The returned hub is cheap to clone
    /// and shares the renderer's bounded latest slot.
    pub fn viewport(&self) -> Viewport {
        self.viewport.attach()
    }

    /// Submit one explicit render request to the persistent worker.
    pub fn submit_render(
        &self,
        snapshot: Arc<Snapshot>,
        width: u32,
        height: u32,
        samples: Vec<u32>,
        denoise: bool,
    ) -> Result<u64> {
        self.submit_render_with_linear(snapshot, width, height, samples, denoise, true)
    }

    pub fn submit_render_with_linear(
        &self,
        snapshot: Arc<Snapshot>,
        width: u32,
        height: u32,
        samples: Vec<u32>,
        denoise: bool,
        need_linear: bool,
    ) -> Result<u64> {
        if self.is_closed() {
            bail!("live Cycles renderer stopped");
        }
        validate_shape(width, height, &samples)?;
        let request_id = self.shared.allocate_request_id()?;
        self.shared.push_command(SupervisorCmd::Render {
            request_id,
            snapshot,
            width,
            height,
            samples,
            denoise,
            need_linear,
        });
        Ok(request_id)
    }

    /// Point a subscription-mode renderer at a rotated scene store.
    pub fn reattach(&self, store: &SceneStore) {
        *self
            .store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = store.clone();
        self.shared
            .push_command(SupervisorCmd::Reattach(store.clone()));
    }

    /// Stop the underlying session even when other readers still hold an Arc.
    pub fn stop(&self) {
        let mut worker = self.worker.lock().unwrap();
        {
            let _guard = self.shared.lock();
            self.shared.stopped.store(true, Ordering::Release);
            self.shared.ready.notify_all();
        }
        if let Some(handle) = worker.take() {
            let _ = handle.join();
        }
    }

    /// Wait for the next live frame with no wall-clock deadline.
    pub fn recv(&self) -> Result<LiveFrame> {
        self.recv_until(None)
    }

    pub fn recv_timeout(&self, timeout: Duration) -> Result<LiveFrame> {
        self.recv_until(Instant::now().checked_add(timeout))
    }

    fn recv_until(&self, deadline: Option<Instant>) -> Result<LiveFrame> {
        loop {
            let head = self
                .store
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .head()
                .revision();
            self.shared
                .latest_revision
                .fetch_max(head, Ordering::AcqRel);
            let latest = self.shared.latest_revision.load(Ordering::Acquire);
            let latest_request = self.shared.latest_request_id.load(Ordering::Acquire);
            let mut state = self.shared.lock();
            if self.shared.stopped.load(Ordering::Acquire) {
                bail!("live Cycles renderer stopped");
            }
            let latest = latest.max(head);
            while let Some((request_id, frame)) = state.frames.front() {
                if *request_id < latest_request || frame.revision < latest {
                    state.frames.pop_front();
                } else {
                    break;
                }
            }
            while let Some((request_id, _)) = state.errors.front() {
                if *request_id < latest_request {
                    state.errors.pop_front();
                } else {
                    break;
                }
            }
            if let Some((_, message)) = state.errors.pop_front() {
                return Err(anyhow!("live Cycles worker: {message}"));
            }
            if let Some((_, frame)) = state.frames.pop_front() {
                return Ok(frame);
            }
            if let Some(reason) = &state.closed {
                return Err(anyhow!("live Cycles renderer stopped: {reason}"));
            }
            let guard = wait_ready(&self.shared, state, deadline)?;
            drop(guard);
        }
    }

    /// Wait for a specific request's frame with no wall-clock deadline.
    pub fn recv_request(&self, request_id: u64) -> Result<LiveFrame> {
        self.recv_request_until(request_id, None)
    }

    pub fn recv_request_timeout(&self, request_id: u64, timeout: Duration) -> Result<LiveFrame> {
        self.recv_request_until(request_id, Instant::now().checked_add(timeout))
    }

    fn recv_request_until(
        &self,
        request_id: u64,
        deadline: Option<Instant>,
    ) -> Result<LiveFrame> {
        loop {
            let mut state = self.shared.lock();
            if self.shared.stopped.load(Ordering::Acquire) {
                bail!("live Cycles renderer stopped");
            }
            while let Some((id, _)) = state.frames.front() {
                if *id < request_id {
                    state.frames.pop_front();
                } else {
                    break;
                }
            }
            while let Some((id, _)) = state.errors.front() {
                if *id < request_id {
                    state.errors.pop_front();
                } else {
                    break;
                }
            }
            if state
                .errors
                .front()
                .is_some_and(|(id, _)| *id == request_id)
                && let Some((_, message)) = state.errors.pop_front()
            {
                return Err(anyhow!("live Cycles worker: {message}"));
            }
            if let Some(index) = state.frames.iter().position(|(id, _)| *id == request_id)
                && let Some((_, frame)) = state.frames.remove(index)
            {
                return Ok(frame);
            }
            if let Some(reason) = &state.closed {
                return Err(anyhow!("live Cycles renderer stopped: {reason}"));
            }
            let guard = wait_ready(&self.shared, state, deadline)?;
            drop(guard);
        }
    }
}

fn wait_ready<'a>(
    shared: &Shared,
    state: std::sync::MutexGuard<'a, SharedState>,
    deadline: Option<Instant>,
) -> Result<std::sync::MutexGuard<'a, SharedState>> {
    match deadline {
        Some(deadline) => {
            let now = Instant::now();
            if now >= deadline {
                return Err(anyhow!("timed out waiting for live frame"));
            }
            let remaining = deadline.saturating_duration_since(now);
            Ok(shared
                .ready
                .wait_timeout(state, remaining)
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .0)
        }
        None => Ok(shared
            .ready
            .wait(state)
            .unwrap_or_else(std::sync::PoisonError::into_inner)),
    }
}

impl Drop for LiveRenderer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn blend_has_animation(blend: &ba_blend::Blend<'_>) -> bool {
    if blend.ids("AC").next().is_some() {
        return true;
    }
    for code in [
        "SC", "OB", "CA", "LA", "MA", "WO", "ME", "CU", "AR", "KE", "NT",
    ] {
        for id in blend.ids(code) {
            if id.field("adt").is_some() && id.ptr("adt") != 0 {
                return true;
            }
            if let Some(tree) = id.follow("nodetree").filter(|t| t.ty() == "bNodeTree")
                && tree.field("adt").is_some()
                && tree.ptr("adt") != 0
            {
                return true;
            }
        }
    }
    false
}

/// Private stream of authoring snapshots for a warm Cycles worker.
/// Each request advances the worker revision even for identical scenes.
#[derive(Default)]
pub struct StudioRenderer {
    current: Option<(SceneStore, LiveRenderer)>,
    animated: Option<(crate::dom::NativeEngine, LiveConfig)>,
    warnings: Vec<String>,
    material_names: HashMap<ba_scene_graph::Id, String>,
    shader_limits: shader_limits::Ledger,
    shader_warnings: Vec<String>,
}

impl StudioRenderer {
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    pub fn load(&mut self, blend: &Path, config: LiveConfig) -> Result<()> {
        self.load_at(blend, None, config)
    }

    pub fn load_at(
        &mut self,
        blend: &Path,
        first_frame: Option<i32>,
        config: LiveConfig,
    ) -> Result<()> {
        self.animated = None;
        self.shader_warnings.clear();
        if self
            .current
            .as_ref()
            .is_some_and(|(_, r)| r.is_closed() || r.config() != &config)
        {
            self.current = None;
        }
        let parsed = ba_blend::Blend::from_reader(std::fs::File::open(blend)?, usize::MAX)?;
        let saved_frame = parsed
            .ids("GLOB")
            .next()
            .and_then(|g| g.follow("curscene"))
            .filter(|s| s.ty() == "Scene")
            .or_else(|| parsed.ids("SC").next())
            .map_or(1, |s| s.int("r.cfra") as i32);
        let has_anim = blend_has_animation(&parsed);
        drop(parsed);
        if has_anim || first_frame.is_some_and(|f| f != saved_frame) {
            let engine = crate::dom::NativeEngine::open_at(blend, first_frame)?;
            self.warnings = engine.warnings().to_vec();
            self.material_names = engine.material_names();
            let fresh = (*engine.snapshot()).clone();
            if let Some((store, _)) = &mut self.current {
                let base = store.head().revision();
                if store.publish(base, "blend.load", fresh).is_err() {
                    self.current = None;
                }
            }
            if self.current.is_none() {
                let fresh = (*engine.snapshot()).clone();
                let store = SceneStore::new(ba_scene_graph::Scene::default().build()?);
                store.publish(0, "blend.load", fresh)?;
                let renderer = LiveRenderer::start(&store, config.clone())?;
                self.current = Some((store, renderer));
            }
            if has_anim {
                self.animated = Some((engine, config));
            } else {
                self.animated = None;
            }
            return Ok(());
        }
        let loaded = if let Some((store, _)) = &mut self.current {
            // Import against this stream's revision, not a fresh revision
            // zero: returning to a prior edit must not reuse tombstoned IDs.
            crate::blend_bridge::load_blend_to_store(blend, store)?
        } else {
            let mut store = SceneStore::new(ba_scene_graph::Scene::default().build()?);
            let loaded = crate::blend_bridge::load_blend_to_store(blend, &mut store)?;
            let renderer = LiveRenderer::start(&store, config)?;
            self.current = Some((store, renderer));
            loaded
        };
        self.warnings = loaded.sidecar.warnings().to_vec();
        self.material_names = loaded.sidecar.material_names().collect();
        Ok(())
    }

    pub fn next_frame(&mut self, advance: bool) -> Result<LiveFrame> {
        self.next_frame_at(None, advance)
    }

    pub fn next_frame_at(&mut self, frame: Option<i32>, advance: bool) -> Result<LiveFrame> {
        if advance {
            if let (Some((engine, config)), Some(target_frame)) = (&mut self.animated, frame) {
                engine.frame_set(target_frame)?;
                self.warnings = engine.warnings().to_vec();
                let fresh = (*engine.snapshot()).clone();
                let rotate = match &self.current {
                    Some((store, _)) => {
                        let base = store.head().revision();
                        store.publish(base, "render.sequence", fresh).is_err()
                    }
                    None => true,
                };
                if rotate {
                    let fresh = (*engine.snapshot()).clone();
                    let store = SceneStore::new(ba_scene_graph::Scene::default().build()?);
                    store.publish(0, "render.sequence", fresh)?;
                    let renderer = LiveRenderer::start(&store, config.clone())?;
                    self.current = Some((store, renderer));
                }
            } else {
                let (store, _) = self.current.as_mut().context("missing render session")?;
                // Static scene: pin the same resources for the next exposure
                // without another SDNA read or geometry copy.
                store.touch("render.sequence")?;
            }
        }
        let (store, renderer) = self.current.as_mut().context("missing render session")?;
        let revision = store.head().revision();
        let result = renderer.recv();
        if result.is_err() {
            self.current = None;
            self.animated = None;
        }
        let output = result?;
        if output.revision != revision {
            bail!("stale worker output")
        }
        if let Some((store, renderer)) = &self.current {
            self.shader_limits.observe(renderer, &store.head());
            for warning in self
                .shader_limits
                .take_warnings(|| self.material_names.clone())
            {
                if !self.shader_warnings.contains(&warning) {
                    self.shader_warnings.push(warning);
                }
            }
        }
        for warning in &self.shader_warnings {
            if !self.warnings.contains(warning) {
                self.warnings.push(warning.clone());
            }
        }
        Ok(output)
    }

    pub fn snapshot(&self) -> Option<std::sync::Arc<ba_scene_graph::Snapshot>> {
        self.current.as_ref().map(|(store, _)| store.head())
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use anyhow::bail;
    use ba_scene_graph::{CommitRequest, Scene};
    use std::os::unix::fs::PermissionsExt;

    fn store() -> SceneStore {
        SceneStore::new(Scene::default().build().expect("empty BSG1 snapshot"))
    }

    fn script(dir: &Path, body: &str) -> Result<PathBuf> {
        let path = dir.join("fake-worker.py");
        let probe = "import sys\nif \"--features\" in sys.argv:\n    print(\"features=\", flush=True)\n    sys.exit(0)\n";
        fs::write(&path, format!("#!/usr/bin/env python3\n{probe}{body}"))?;
        let mut permissions = fs::metadata(&path)?.permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(&path, permissions)?;
        if Command::new("python3")
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_err()
        {
            bail!("python3 unavailable for fake worker test");
        }
        Ok(path)
    }

    const EMIT: &str = r#"
import json, os, struct, sys, tempfile
def emit(rev, w, h, spp, seq, den):
    path = os.path.join(tempfile.gettempdir(), f"ba-fake-live-{os.getpid()}-{seq}.bin")
    rgba = bytes([(seq * 37 + 11) % 256, 10, 20, 255]) * (w * h)
    linear = struct.pack("<4f", rev + spp / 1000.0, 0.25, 0.5, 1.0) * (w * h)
    header = struct.pack("<QQIIIId", seq, rev, spp, w, h, 1 if den else 0, spp * 1.5) + b"\0" * 24
    with open(path, "wb") as frame:
        frame.write(header + rgba + linear)
    print(json.dumps({"frame_seq": seq, "revision": rev, "samples_done": spp,
        "width": w, "height": h, "denoised": den, "elapsed_ms": spp * 1.5,
        "shm_path": path, "meshes": 0, "shaders": 0, "objects": 0, "camera": 0}), flush=True)
    return path
"#;

    #[test]
    fn worker_log_keeps_split_lines_and_survives_being_emptied() {
        let dir = tempfile::tempdir().unwrap();
        let (mut log, mut sink) = WorkerLog::create(dir.path()).unwrap();
        sink.write_all(b"00:00.01 | WARNING: Maximum number of clos")
            .unwrap();
        assert!(log.drain().is_empty());
        sink.write_all(b"ures exceeded: 96 > 64\n").unwrap();
        assert!(!log.drain().is_empty());
        assert!(log.drain().is_empty());

        let mut filler = vec![b' '; WorkerLog::KEEP as usize];
        filler.push(b'\n');
        sink.write_all(&filler).unwrap();
        assert!(log.drain().is_empty());
        assert_eq!(log.file.metadata().unwrap().len(), 0);
        sink.write_all(b"Shader graph: out of SVM stack space, shader \"shader\" too big.\n")
            .unwrap();
        assert!(!log.drain().is_empty());
    }

    #[test]
    fn discovery_candidates_includes_lib_cycles() {
        let suffix = Path::new("lib/cycles").join(executable_name());
        assert!(
            discovery_candidates()
                .iter()
                .any(|candidate| candidate.ends_with(&suffix)),
            "expected a candidate ending in {}",
            suffix.display()
        );
    }

    #[test]
    fn validates_configuration_before_spawning() {
        let store = store();
        let empty = PathBuf::new();
        assert!(
            LiveRenderer::start(&store, LiveConfig::new(empty.clone(), 0, 8, vec![1])).is_err()
        );
        assert!(
            LiveRenderer::start(&store, LiveConfig::new(empty.clone(), 65_537, 8, vec![1]))
                .is_err()
        );
        assert!(
            LiveRenderer::start(
                &store,
                LiveConfig::new(empty.clone(), 65_536, 65_536, vec![1])
            )
            .is_err()
        );
        assert!(LiveRenderer::start(&store, LiveConfig::new(empty.clone(), 8, 8, vec![])).is_err());
        assert!(
            LiveRenderer::start(&store, LiveConfig::new(empty.clone(), 8, 8, vec![4, 4])).is_err()
        );
        assert!(LiveRenderer::start(&store, LiveConfig::new(empty, 8, 8, vec![0, 1])).is_err());
    }

    #[test]
    fn starts_missing_binary_fails() -> Result<()> {
        let store = store();
        let missing = std::env::temp_dir().join("ba-cycles-live-definitely-missing-worker");
        let result = LiveRenderer::start(&store, LiveConfig::new(missing, 8, 8, vec![1]));
        assert!(result.is_err());
        Ok(())
    }

    #[test]
    fn streams_progressive_validated_frames() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let body = format!(
            "{EMIT}\nlast = []\nseq = 0\nfor line in sys.stdin:\n    req = json.loads(line)\n    assert req[\"cancel_previous\"] is True\n    assert os.path.isfile(req[\"bsg_path\"])\n    assert os.path.isfile(req[\"arena_path\"])\n    data = open(req[\"bsg_path\"], \"rb\").read()\n    assert data[:4] == b\"BSG1\"\n    assert struct.unpack_from(\"<Q\", data, 16)[0] == req[\"revision\"]\n    for path in last:\n        try: os.remove(path)\n        except FileNotFoundError: pass\n    last = []\n    for spp in req[\"progressive_samples\"]:\n        seq += 1\n        last.append(emit(req[\"revision\"], req[\"width\"], req[\"height\"], spp, seq, spp != req[\"progressive_samples\"][-1]))\nfor path in last:\n    try: os.remove(path)\n    except FileNotFoundError: pass\n"
        );
        let worker = script(temp.path(), &body)?;
        let store = store();
        let renderer = LiveRenderer::start(
            &store,
            LiveConfig::new(worker, 8, 6, vec![1, 3]).with_device("CPU"),
        )?;
        let first = renderer.recv_timeout(Duration::from_secs(10))?;
        assert_eq!(first.revision, 0);
        assert_eq!(first.samples_done, 1);
        assert_eq!((first.width, first.height), (8, 6));
        assert_eq!(first.elapsed_ms, 1.5);
        assert_eq!(first.rgba8.len(), 8 * 6 * 4);
        assert_eq!(first.linear.len(), 8 * 6);
        assert_eq!(&first.rgba8[..4], &[48, 10, 20, 255]);
        assert_eq!(first.linear[0], [1.001, 0.25, 0.5, 1.0]);
        let second = renderer.recv_timeout(Duration::from_secs(10))?;
        assert_eq!(second.revision, 0);
        assert_eq!(second.samples_done, 3);
        assert_eq!(second.elapsed_ms, 4.5);
        assert_eq!(&second.rgba8[..4], &[85, 10, 20, 255]);
        assert_eq!(second.linear[0], [1.003, 0.25, 0.5, 1.0]);
        assert!(renderer.recv_timeout(Duration::from_millis(100)).is_err());
        Ok(())
    }

    #[test]
    fn recovers_after_worker_crash_and_reaps_old_worker() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let counter = temp.path().join("launches");
        let body = format!(
            "{EMIT}\nfrom pathlib import Path\ncounter = Path({:?})\nn = int(counter.read_text()) if counter.exists() else 0\ncounter.write_text(str(n + 1))\nif n == 0:\n    sys.stdin.readline()\n    sys.exit(7)\nseq = 0\nfor line in sys.stdin:\n    req = json.loads(line)\n    for spp in req[\"progressive_samples\"]:\n        seq += 1\n        emit(req[\"revision\"], req[\"width\"], req[\"height\"], spp, seq, False)\n",
            counter.to_string_lossy()
        );
        let worker = script(temp.path(), &body)?;
        let store = store();
        let renderer = LiveRenderer::start(&store, LiveConfig::new(worker, 4, 4, vec![1]))?;
        let frame = renderer.recv_timeout(Duration::from_secs(10))?;
        assert_eq!(frame.revision, 0);
        assert_eq!(frame.samples_done, 1);
        assert_eq!(frame.rgba8.len(), 4 * 4 * 4);
        assert_eq!(fs::read_to_string(&counter)?.trim(), "2");
        Ok(())
    }

    #[test]
    fn reports_error_notification_and_restarts() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let counter = temp.path().join("launches");
        let body = format!(
            "{EMIT}\nfrom pathlib import Path\ncounter = Path({:?})\nn = int(counter.read_text()) if counter.exists() else 0\ncounter.write_text(str(n + 1))\nif n == 0:\n    sys.stdin.readline()\n    print(json.dumps({{\"error\": \"boom\"}}), flush=True)\n    sys.stdin.read()\n    sys.exit(1)\nseq = 0\nfor line in sys.stdin:\n    req = json.loads(line)\n    seq += 1\n    emit(req[\"revision\"], req[\"width\"], req[\"height\"], req[\"progressive_samples\"][0], seq, False)\n",
            counter.to_string_lossy()
        );
        let worker = script(temp.path(), &body)?;
        let store = store();
        let renderer = LiveRenderer::start(&store, LiveConfig::new(worker, 4, 4, vec![1]))?;
        let error = renderer.recv_timeout(Duration::from_secs(10)).unwrap_err();
        assert!(error.to_string().contains("boom"), "{error:#}");
        assert!(renderer.recv_timeout(Duration::from_millis(150)).is_err());
        assert_eq!(fs::read_to_string(&counter)?.trim(), "1");
        store.commit(CommitRequest {
            base_revision: 0,
            actor_id: "repair".into(),
            ops: vec![],
        })?;
        let frame = renderer.recv_timeout(Duration::from_secs(10))?;
        assert_eq!(frame.revision, 1);
        Ok(())
    }

    #[test]
    fn drop_kills_stubborn_worker_and_reclaims_shm() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let record = temp.path().join("shm-path");
        let body = format!(
            "{EMIT}
import time
from pathlib import Path
record = Path({:?})
seq = 0
for line in sys.stdin:
    req = json.loads(line)
    seq += 1
    record.write_text(emit(req[\"revision\"], req[\"width\"], req[\"height\"], req[\"progressive_samples\"][0], seq, False))
    while True:
        time.sleep(60)
",
            record.to_string_lossy()
        );
        let worker = script(temp.path(), &body)?;
        let store = store();
        let renderer = LiveRenderer::start(&store, LiveConfig::new(worker, 4, 4, vec![1]))?;
        let first = renderer.recv_timeout(Duration::from_secs(10))?;
        let shm = PathBuf::from(fs::read_to_string(&record)?);
        assert_eq!(&first.rgba8[..4], &[48, 10, 20, 255]);
        assert!(shm.exists(), "expected frame at {}", shm.display());
        let started = Instant::now();
        drop(renderer);
        assert!(started.elapsed() < Duration::from_secs(3));
        assert!(!shm.exists(), "shm frame was not reclaimed");
        Ok(())
    }

    #[test]
    fn session_shutdown_stops_external_renderer_handles() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let worker = script(temp.path(), "import sys\nfor line in sys.stdin: pass\n")?;
        let session = crate::Session::from_store(store());
        let config = LiveConfig::new(worker, 8, 8, vec![1, 2]);
        let first = session.start_cycles(config.clone())?;
        assert!(Arc::ptr_eq(&first, &session.start_cycles(config.clone())?));
        let second = session.start_cycles(LiveConfig {
            samples: vec![1],
            ..config
        })?;
        assert!(first.is_closed());
        assert!(!second.is_closed());
        drop(session);
        assert!(second.is_closed());
        assert!(
            second
                .recv_timeout(Duration::from_secs(5))
                .unwrap_err()
                .to_string()
                .contains("stopped")
        );
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn forced_exit_reclaims_unannounced_linux_mapping() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let record = temp.path().join("slots");
        let body = format!(
            r#"{EMIT}
import mmap, time
from pathlib import Path
req = json.loads(sys.stdin.readline())
path = "/dev/shm/ba-frame-%06d" % (os.getpid() % 1000000)
with open(path, "xb+") as slot:
    slot.truncate(4096)
    mapping = mmap.mmap(slot.fileno(), 4096)
    Path({:?}).write_text(path)
    emit(req["revision"],4,4,1,1,False)
    time.sleep(60)
"#,
            record.to_string_lossy()
        );
        let worker = script(temp.path(), &body)?;
        let renderer = LiveRenderer::start(&store(), LiveConfig::new(worker, 4, 4, vec![1]))?;
        renderer.recv_timeout(Duration::from_secs(10))?;
        let path = PathBuf::from(fs::read_to_string(record)?);
        assert!(path.exists());
        renderer.stop();
        assert!(!path.exists());
        Ok(())
    }

    #[test]
    fn stale_revision_frames_are_discarded() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let body = format!(
            "{EMIT}\nimport time\nseq = 0\nfirst = True\nfor line in sys.stdin:\n    req = json.loads(line)\n    rev = req[\"revision\"]\n    if first:\n        first = False\n        seq += 1\n        emit(rev, req[\"width\"], req[\"height\"], req[\"progressive_samples\"][0], seq, False)\n        time.sleep(0.3)\n        seq += 1\n        emit(rev, req[\"width\"], req[\"height\"], req[\"progressive_samples\"] [-1], seq, False)\n    else:\n        seq += 1\n        emit(rev, req[\"width\"], req[\"height\"], req[\"progressive_samples\"][-1], seq, False)\n"
        );
        let worker = script(temp.path(), &body)?;
        let store = store();
        let renderer = LiveRenderer::start(&store, LiveConfig::new(worker, 4, 4, vec![1, 4]))?;
        let first = renderer.recv_timeout(Duration::from_secs(10))?;
        assert_eq!((first.revision, first.samples_done), (0, 1));
        store.commit(CommitRequest {
            base_revision: 0,
            actor_id: "test".to_owned(),
            ops: vec![],
        })?;
        let latest = renderer.recv_timeout(Duration::from_secs(10))?;
        assert_eq!((latest.revision, latest.samples_done), (1, 4));
        Ok(())
    }
    #[test]
    fn viewport_publishes_without_stealing_local_frames() -> Result<()> {
        use crate::viewport::ViewportFrame;
        let temp = tempfile::tempdir()?;
        let body = format!(
            "{EMIT}\nimport time\nseq = 0\nfor line in sys.stdin:\n    req = json.loads(line)\n    time.sleep(0.2)\n    for spp in req[\"progressive_samples\"]:\n        seq += 1\n        emit(req[\"revision\"], req[\"width\"], req[\"height\"], spp, seq, spp == req[\"progressive_samples\"][-1])\n"
        );
        let worker = script(temp.path(), &body)?;
        let renderer = LiveRenderer::start(&store(), LiveConfig::new(worker, 8, 6, vec![1, 3]))?;
        let viewport = renderer.viewport();
        let first = renderer.recv_timeout(Duration::from_secs(10))?;
        let second = renderer.recv_timeout(Duration::from_secs(10))?;
        assert_eq!((first.revision, first.samples_done), (0, 1));
        assert_eq!((second.revision, second.samples_done), (0, 3));
        let (seq, event) = viewport.latest(0).expect("published viewport frame");
        assert!(seq >= 1);
        let ViewportFrame {
            revision,
            samples,
            width,
            height,
            converged,
            png,
        } = event.as_ref();
        assert_eq!(*revision, 0);
        assert_eq!((*width, *height), (8, 6));
        assert_eq!(*samples, 3);
        assert_eq!(*converged, *samples == 3);
        assert!(png.starts_with(&[137, 80, 78, 71]));
        assert!(viewport.latest(seq).is_none());
        Ok(())
    }

    #[test]
    fn late_subscriber_receives_convergence() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let body = format!(
            "{EMIT}\nfor line in sys.stdin:\n    req = json.loads(line)\n    emit(req[\"revision\"], req[\"width\"], req[\"height\"], req[\"progressive_samples\"][0], 1, False)\n"
        );
        let worker = script(temp.path(), &body)?;
        let renderer = LiveRenderer::start(&store(), LiveConfig::new(worker, 4, 4, vec![1]))?;
        let frame = renderer.recv_timeout(Duration::from_secs(10))?;
        assert_eq!(frame.samples_done, 1);
        let viewport = renderer.viewport();
        assert!(matches!(
            &*viewport.latest(0).unwrap().1,
            crate::viewport::ViewportFrame {
                converged: true,
                ..
            }
        ));
        Ok(())
    }

    #[test]
    fn untagged_failure_during_cancellation_does_not_reject_newer_scene() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let body = format!(
            r#"{EMIT}
req = json.loads(sys.stdin.readline())
if req["revision"] == 1:
    emit(req["revision"], 4, 4, 1, 1, False)
    sys.stdin.readline()
    print(json.dumps({{"error":"old render failed during cancellation"}}),flush=True)
    sys.stdin.read()
else:
    emit(req["revision"], 4, 4, 4, 1, False)
    sys.stdin.read()
"#
        );
        let store = store();
        let worker = script(temp.path(), &body)?;
        let renderer = LiveRenderer::start(&store, LiveConfig::new(worker, 4, 4, vec![1, 4]))?;
        assert_eq!(renderer.recv_timeout(Duration::from_secs(5))?.revision, 0);
        store.commit(CommitRequest {
            base_revision: 0,
            actor_id: "newer".into(),
            ops: vec![],
        })?;
        let frame = renderer.recv_timeout(Duration::from_secs(5))?;
        assert_eq!((frame.revision, frame.samples_done), (1, 4));
        Ok(())
    }

    #[test]
    fn recv_and_recv_request_deliver_frames_and_wake_on_stop() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let body = format!(
            "{EMIT}
seq = 0
for line in sys.stdin:
    req = json.loads(line)
    seq += 1
    emit(req[\"revision\"], req[\"width\"], req[\"height\"], req[\"progressive_samples\"][0], seq, False)
"
        );
        let worker = script(temp.path(), &body)?;
        let store = store();
        let renderer = LiveRenderer::start(&store, LiveConfig::new(worker, 4, 4, vec![1]))?;
        let first = renderer.recv()?;
        assert_eq!(first.revision, 0);
        let request_id = renderer.submit_render(store.head(), 4, 4, vec![1], false)?;
        let requested = renderer.recv_request(request_id)?;
        assert_eq!(requested.revision, 0);
        assert_eq!(requested.samples_done, 1);
        renderer.stop();
        assert!(renderer.recv().is_err());
        Ok(())
    }
}

#[cfg(test)]
mod discovery_tests {
    use super::*;

    fn touch(path: &Path) -> Result<()> {
        fs::create_dir_all(path.parent().context("worker path has no parent")?)?;
        fs::write(path, b"")?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(path, fs::Permissions::from_mode(0o755))?;
        }
        Ok(())
    }

    fn path_only(path: &Path) -> impl Fn(&str) -> Option<OsString> {
        let path = path.as_os_str().to_owned();
        move |key| (key == "PATH").then(|| path.clone())
    }

    #[test]
    fn environment_overrides_precede_a_bundled_worker() -> Result<()> {
        let sdk = tempfile::tempdir()?;
        touch(&sdk.path().join(executable_name()))?;
        let custom = tempfile::tempdir()?;
        let core_worker = custom.path().join("custom-core-cycles-worker");
        let cycles_worker = custom.path().join("custom-cycles-worker");
        let ccl_worker = custom.path().join("custom-ccl-worker");
        touch(&core_worker)?;
        touch(&cycles_worker)?;
        touch(&ccl_worker)?;
        let bundled = [sdk.path().to_path_buf()];
        let var = |key: &str| match key {
            "BA_CORE_CYCLES_WORKER" => Some(core_worker.as_os_str().to_owned()),
            "BA_CYCLES_WORKER" => Some(cycles_worker.as_os_str().to_owned()),
            "BA_CCL_WORKER" => Some(ccl_worker.as_os_str().to_owned()),
            _ => None,
        };
        assert_eq!(discover(&bundled, var, Vec::new)?, core_worker);
        let var = |key: &str| match key {
            "BA_CORE_CYCLES_WORKER" => Some(OsString::new()),
            "BA_CYCLES_WORKER" => Some(cycles_worker.as_os_str().to_owned()),
            "BA_CCL_WORKER" => Some(ccl_worker.as_os_str().to_owned()),
            _ => None,
        };
        assert_eq!(discover(&bundled, var, Vec::new)?, cycles_worker);
        let var = |key: &str| match key {
            "BA_CCL_WORKER" => Some(ccl_worker.as_os_str().to_owned()),
            _ => None,
        };
        assert_eq!(discover(&bundled, var, Vec::new)?, ccl_worker);
        Ok(())
    }

    #[test]
    fn custom_env_worker_fails_closed_when_missing_or_non_executable() -> Result<()> {
        let sdk = tempfile::tempdir()?;
        touch(&sdk.path().join(executable_name()))?;
        let custom = tempfile::tempdir()?;
        let missing = custom.path().join("missing-custom-worker");
        let fallback = custom.path().join("fallback-worker");
        touch(&fallback)?;
        let bundled = [sdk.path().to_path_buf()];

        // Missing explicit override fails closed; never falls through to lower env or bundled.
        let err = discover(
            &bundled,
            |key| match key {
                "BA_CORE_CYCLES_WORKER" => Some(missing.as_os_str().to_owned()),
                "BA_CYCLES_WORKER" => Some(fallback.as_os_str().to_owned()),
                _ => None,
            },
            Vec::new,
        )
        .unwrap_err();
        assert!(err.to_string().contains("BA_CORE_CYCLES_WORKER"), "{err}");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let non_exec = custom.path().join("non-exec-custom-worker");
            fs::write(&non_exec, b"#!/bin/sh\n")?;
            fs::set_permissions(&non_exec, fs::Permissions::from_mode(0o644))?;
            let err = discover(
                &bundled,
                |key| match key {
                    "BA_CYCLES_WORKER" => Some(non_exec.as_os_str().to_owned()),
                    _ => None,
                },
                Vec::new,
            )
            .unwrap_err();
            assert!(err.to_string().contains("BA_CYCLES_WORKER"), "{err}");
        }
        Ok(())
    }

    #[test]
    fn resolve_ocio_falls_back_from_colocated_to_env_and_bundled() -> Result<()> {
        let root = tempfile::tempdir()?;
        let custom_worker = root.path().join("custom/alt-cycles-worker");
        touch(&custom_worker)?;
        let env_ocio = root.path().join("env-ocio/config.ocio");
        fs::create_dir_all(env_ocio.parent().unwrap())?;
        fs::write(&env_ocio, b"ocio-env")?;
        let bundled_dir = root.path().join("bundled/lib/cycles");
        let bundled_ocio = bundled_dir.join("colormanagement/config.ocio");
        fs::create_dir_all(bundled_ocio.parent().unwrap())?;
        fs::write(&bundled_ocio, b"ocio-bundled")?;

        // Without colocated OCIO, OCIO env var takes precedence over bundled.
        let found = resolve_ocio_with(
            &custom_worker,
            std::slice::from_ref(&bundled_dir),
            |key| (key == "OCIO").then(|| env_ocio.as_os_str().to_owned()),
            Vec::new,
        );
        assert_eq!(found, Some(env_ocio.clone()));

        // Without colocated OCIO or OCIO env var, bundled lib/cycles OCIO is reused.
        let found = resolve_ocio_with(
            &custom_worker,
            std::slice::from_ref(&bundled_dir),
            |_| None,
            Vec::new,
        );
        assert_eq!(found, Some(bundled_ocio.clone()));

        // When colocated beside the custom worker, colocated OCIO wins.
        let colocated = custom_worker
            .parent()
            .unwrap()
            .join("colormanagement/config.ocio");
        fs::create_dir_all(colocated.parent().unwrap())?;
        fs::write(&colocated, b"ocio-colocated")?;
        let found = resolve_ocio_with(
            &custom_worker,
            std::slice::from_ref(&bundled_dir),
            |key| (key == "OCIO").then(|| env_ocio.as_os_str().to_owned()),
            Vec::new,
        );
        assert_eq!(found, Some(fs::canonicalize(&colocated)?));
        Ok(())
    }

    #[test]
    fn bundled_worker_precedes_path_and_build_locations() -> Result<()> {
        let name = executable_name();
        let (first, second, path, build) = (
            tempfile::tempdir()?,
            tempfile::tempdir()?,
            tempfile::tempdir()?,
            tempfile::tempdir()?,
        );
        let on_path = path.path().join(name);
        let built = build.path().join(name);
        touch(&on_path)?;
        touch(&built)?;
        let candidates = || vec![built.clone()];
        let var = path_only(path.path());

        // Neither directory holds a worker yet; a directory with its name is
        // not one, and nothing below or beside a bundled directory is searched.
        fs::create_dir_all(first.path().join(name))?;
        touch(&second.path().join("cycles").join(name))?;
        let bundled = [first.path().to_path_buf(), second.path().to_path_buf()];
        assert_eq!(discover(&bundled, &var, candidates)?, on_path);
        assert_eq!(discover(&bundled, |_| None, candidates)?, built);
        assert!(discover(&bundled, |_| None, Vec::new).is_err());

        let in_second = second.path().join(name);
        touch(&in_second)?;
        assert_eq!(discover(&bundled, &var, candidates)?, in_second);
        fs::remove_dir(first.path().join(name))?;
        let in_first = first.path().join(name);
        touch(&in_first)?;
        assert_eq!(discover(&bundled, &var, candidates)?, in_first);
        Ok(())
    }

    #[test]
    fn executable_prefix_is_searched_for_the_bundled_worker() -> Result<()> {
        let exe = std::env::current_exe()?;
        let bin = exe.parent().context("test executable has no directory")?;
        let prefix = bin.parent().context("test executable has no prefix")?;
        let candidates = discovery_candidates();
        for expected in [
            prefix.join("lib/cycles").join(executable_name()),
            bin.join("cycles").join(executable_name()),
        ] {
            assert!(candidates.contains(&expected), "{}", expected.display());
        }
        Ok(())
    }

    #[test]
    fn blood_worker_selector_and_env_toggle_resolve_bundled_sibling() -> Result<()> {
        let sdk = tempfile::tempdir()?;
        let stock = sdk.path().join(executable_name());
        let blood = sdk.path().join(blood_executable_name());
        touch(&stock)?;
        touch(&blood)?;
        let bundled = [sdk.path().to_path_buf()];

        // Default unset still resolves stock C++ ba-cycles-worker.
        assert_eq!(discover(&bundled, |_| None, Vec::new)?, stock);

        // BA_CYCLES_WORKER=blood / blood-cycles (case-insensitive) resolves bundled sibling.
        for selector in ["blood", "BLOOD", "blood-cycles", "Blood-Cycles"] {
            let found = discover(
                &bundled,
                |key| (key == "BA_CYCLES_WORKER").then(|| OsString::from(selector)),
                Vec::new,
            )?;
            assert_eq!(found, blood, "selector={selector}");
        }

        // BA_BLOOD_CYCLES=1/true/yes/on resolves bundled sibling when no worker path overrides it.
        for truthy in ["1", "true", "TRUE", "yes", "on"] {
            let found = discover(
                &bundled,
                |key| (key == BLOOD_CYCLES_ENV_VAR).then(|| OsString::from(truthy)),
                Vec::new,
            )?;
            assert_eq!(found, blood, "BA_BLOOD_CYCLES={truthy}");
        }

        // BA_BLOOD_CYCLES=0 keeps stock worker.
        assert_eq!(
            discover(
                &bundled,
                |key| (key == BLOOD_CYCLES_ENV_VAR).then(|| OsString::from("0")),
                Vec::new,
            )?,
            stock
        );

        // Explicit custom worker path takes precedence over BA_BLOOD_CYCLES=1.
        let custom_dir = tempfile::tempdir()?;
        let custom = custom_dir.path().join("custom-worker");
        touch(&custom)?;
        let found = discover(
            &bundled,
            |key| match key {
                "BA_CYCLES_WORKER" => Some(custom.as_os_str().to_owned()),
                "BA_BLOOD_CYCLES" => Some(OsString::from("1")),
                _ => None,
            },
            Vec::new,
        )?;
        assert_eq!(found, custom);

        // Also resolves sibling via ~/.local/share/baku/current/lib/cycles/ when not in bundled.
        let home = tempfile::tempdir()?;
        let home_blood = home
            .path()
            .join(".local/share/baku/current/lib/cycles")
            .join(blood_executable_name());
        touch(&home_blood)?;
        let found = discover(
            &[],
            |key| match key {
                "HOME" => Some(home.path().as_os_str().to_owned()),
                "BA_CYCLES_WORKER" => Some(OsString::from("blood")),
                _ => None,
            },
            Vec::new,
        )?;
        assert_eq!(found, home_blood);
        Ok(())
    }

    #[test]
    fn blood_worker_fails_closed_when_missing_or_non_executable() -> Result<()> {
        let sdk = tempfile::tempdir()?;
        touch(&sdk.path().join(executable_name()))?;
        let bundled = [sdk.path().to_path_buf()];

        // Missing ba-blood-cycles-worker fails closed even when stock ba-cycles-worker exists.
        let err = discover(
            &bundled,
            |key| (key == "BA_CYCLES_WORKER").then(|| OsString::from("blood")),
            Vec::new,
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("BA_CYCLES_WORKER"), "{msg}");
        assert!(msg.contains(blood_executable_name()), "{msg}");

        let err = discover(
            &bundled,
            |key| (key == BLOOD_CYCLES_ENV_VAR).then(|| OsString::from("1")),
            Vec::new,
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains(BLOOD_CYCLES_ENV_VAR), "{msg}");
        assert!(msg.contains(blood_executable_name()), "{msg}");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let non_exec = sdk.path().join(blood_executable_name());
            fs::write(&non_exec, b"#!/bin/sh\n")?;
            fs::set_permissions(&non_exec, fs::Permissions::from_mode(0o644))?;
            let err = discover(
                &bundled,
                |key| (key == "BA_CYCLES_WORKER").then(|| OsString::from("blood")),
                Vec::new,
            )
            .unwrap_err();
            assert!(err.to_string().contains(blood_executable_name()), "{err}");
        }
        Ok(())
    }
}

#[cfg(test)]
mod projection_tests {
    use super::*;
    use ba_scene_graph::{Entity, MaterialGraph, Mesh, Scene};

    #[test]
    fn miniature_instances_preserve_world_space_on_a_private_pin() -> Result<()> {
        verify_projection(true)
    }

    #[test]
    fn unused_finite_uv_keeps_the_shared_snapshot() -> Result<()> {
        let pin = projection_scene(false).build()?;
        let staged = render_view(&pin)?;
        assert!(matches!(staged, std::borrow::Cow::Borrowed(_)));
        for original in crate::scene::entities(&pin) {
            let actor = staged.entity(original.id).unwrap();
            assert!(staged.mesh_view(actor.geometry).unwrap().uv.is_some());
        }
        Ok(())
    }

    #[test]
    fn hidden_entities_are_dropped_from_render_view() -> Result<()> {
        let mut scene = Scene::default();
        let material = [5u8; 16];
        scene
            .materials
            .insert(material, MaterialGraph::principled([0.8; 3]));
        for (entity_id, mesh_id, visibility) in [
            ([1u8; 16], [3u8; 16], 63u32),
            ([2u8; 16], [4u8; 16], 0u32),
        ] {
            let mut entity = Entity::new(entity_id);
            entity.geometry = mesh_id;
            entity.visibility = visibility;
            scene.entities.insert(entity_id, entity);
            scene.meshes.insert(
                mesh_id,
                Mesh {
                    positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                    indices: vec![[0, 1, 2]],
                    tri_material: vec![0],
                    tri_flags: vec![0],
                    slots: vec![material],
                    ..Default::default()
                },
            );
        }
        let snapshot = scene.build()?;
        let view = render_view(&snapshot)?;
        assert!(view.entity([1u8; 16]).is_some());
        assert!(view.entity([2u8; 16]).is_none());
        assert!(view.mesh([3u8; 16]).is_some());
        assert!(view.mesh([4u8; 16]).is_none());
        Ok(())
    }

    #[test]
    fn instance_cloud_carrier_detaches_geometry_in_render_view() -> Result<()> {
        for force_rewrite in [false, true] {
            let mut scene = Scene::default();
            let material = [5u8; 16];
            scene
                .materials
                .insert(material, MaterialGraph::principled([0.8; 3]));
            let proto_mesh = [3u8; 16];
            scene.meshes.insert(
                proto_mesh,
                Mesh {
                    positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                    indices: vec![[0, 1, 2]],
                    tri_material: vec![0],
                    tri_flags: vec![1],
                    slots: vec![material],
                    ..Default::default()
                },
            );
            let parent_id = [9u8; 16];
            let mut parent = Entity::new(parent_id);
            parent.visibility = 63;
            if force_rewrite {
                let mini_mesh = [7u8; 16];
                scene.meshes.insert(
                    mini_mesh,
                    Mesh {
                        positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                        indices: vec![[0, 1, 2]],
                        tri_material: vec![0],
                        tri_flags: vec![0],
                        slots: vec![material],
                        ..Default::default()
                    },
                );
                parent.geometry = mini_mesh;
                parent.transform = [
                    1e-4, 0., 0., 0., 0., 1e-4, 0., 0., 0., 0., 1e-4, 0.,
                ];
            }
            scene.entities.insert(parent_id, parent);

            let carrier_id = [1u8; 16];
            let mut carrier = Entity::new(carrier_id);
            carrier.parent = parent_id;
            carrier.geometry = proto_mesh;
            carrier.visibility = 63;
            scene.entities.insert(carrier_id, carrier);

            let transforms = [[0.1f32, 0., 0., 2., 0., 0.1, 0., 0., 0., 0., 0.1, 0.]];
            let payload = crate::blend_bridge::pointcloud_instances::encode_bainst01(
                carrier_id,
                proto_mesh,
                &transforms,
                None,
                None,
                None,
                &[],
            )
            .expect("BAINST01 payload");
            scene.assets.0.insert([6u8; 16], payload);

            let snapshot = scene.build()?;
            assert_eq!(snapshot.entity(carrier_id).unwrap().geometry, proto_mesh);
            let view = render_view(&snapshot)?;
            let projected = view.entity(carrier_id).expect("carrier retained as actor");
            assert_eq!(projected.geometry, [0; 16], "force_rewrite={force_rewrite}");
            assert_eq!(projected.parent, [0; 16], "force_rewrite={force_rewrite}");
            assert_eq!(projected.override_slots, ba_scene_graph::NULL);
            assert!(
                view.mesh(proto_mesh).is_some(),
                "prototype mesh kept for BAINST01 (force_rewrite={force_rewrite})"
            );
        }
        Ok(())
    }

    fn projection_scene(miniature: bool) -> Scene {
        let mut scene = Scene::default();
        scene
            .materials
            .insert([3; 16], MaterialGraph::principled([0.8; 3]));
        let mut seed = 0xbde0_367au32;
        for index in 1u32..=1024 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let scale = if miniature {
                (1. + (seed >> 16) as f32 / 65536.) * 1e-6
            } else {
                1.
            };
            let mut shape = [4; 16];
            shape[..4].copy_from_slice(&index.to_le_bytes());
            let mut id = shape;
            id[15] = 5;
            let mut e = Entity::new(id);
            e.geometry = shape;
            e.transform[0] = if seed & 1 == 0 { scale } else { -scale };
            e.transform[5] = scale;
            e.transform[10] = scale;
            e.transform[3] = 0.5;
            scene.entities.insert(id, e);
            scene.meshes.insert(
                shape,
                Mesh {
                    positions: vec![[0., 0., 1.], [1., 0., 1.], [0., 1., 1.]],
                    indices: vec![[0, 1, 2]],
                    slots: vec![[3; 16]],
                    tri_flags: vec![0],
                    tri_material: vec![0],
                    uv: vec![[1e12, 0.]; 3],
                    ..Default::default()
                },
            );
        }
        scene
    }

    fn verify_projection(miniature: bool) -> Result<()> {
        let pin = projection_scene(miniature).build()?;
        let staged = render_view(&pin)?;
        for original in crate::scene::entities(&pin) {
            let actor = staged.entity(original.id).unwrap();
            let source = pin.mesh_view(original.geometry).unwrap();
            let projected = staged.mesh_view(actor.geometry).unwrap();
            assert!(source.uv.is_some() && projected.uv.is_none());
            assert_eq!(unit_scale(&actor.transform), 1.);
            assert_eq!(actor.transform[0].signum(), original.transform[0].signum());
            let world = |e: &Entity, p: [f32; 3]| {
                let [x, y, z] = p;
                let m = e.transform;
                [m[0] * x + m[3], m[5] * y, m[10] * z]
            };
            for i in 0..3 {
                assert_eq!(
                    world(&original, source.position(i).unwrap()),
                    world(&actor, projected.position(i).unwrap())
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod delta_arena_tests {
    use super::*;
    use ba_scene_graph::{H, Scene};
    use std::collections::HashSet;

    fn snapshot_with_seed(seed: u32) -> Snapshot {
        let mut scene = Scene::default();
        scene.render.seed = seed;
        scene.build().expect("build BSG1 snapshot")
    }

    /// Mirror `ba::Store::init` arena consumption in `bsg_reader.cpp` and
    /// return the number of unread trailing bytes (or an error on truncation).
    fn simulate_worker_arena_remainder(
        staged: &StagedInput,
        resident: &HashSet<H>,
    ) -> Result<usize> {
        let descriptor = fs::read(&staged.bsg)?;
        let arena = fs::read(&staged.arena)?;
        let count = u32::from_le_bytes(descriptor[24..28].try_into()?) as usize;
        let mut cursor = 0usize;
        for i in 0..count {
            let off = 128 + i * 64;
            let hash: H = descriptor[off..off + 32].try_into()?;
            let size = u64::from_le_bytes(descriptor[off + 48..off + 56].try_into()?) as usize;
            if staged.delta_arena && resident.contains(&hash) {
                continue;
            }
            if size > arena.len().saturating_sub(cursor) {
                bail!("invalid slab extent");
            }
            cursor += size;
            let padding = if size == 0 { 64 } else { (64 - size % 64) % 64 };
            if cursor < arena.len() {
                if padding > arena.len() - cursor {
                    bail!("truncated slab padding");
                }
                cursor += padding;
            }
        }
        Ok(arena.len() - cursor)
    }

    #[test]
    fn delta_arena_matches_resident_rejects_stale_base_and_restart() -> Result<()> {
        let snap_a = snapshot_with_seed(1);
        let snap_b = snapshot_with_seed(2);
        assert_ne!(snap_a.root(), snap_b.root());

        // Full arena is self-contained and always reusable.
        let full_a = StagedInput::create_with_resident(&snap_a, false, None, None)?;
        assert!(!full_a.delta_arena);
        assert_eq!(
            simulate_worker_arena_remainder(&full_a, &HashSet::new())?,
            0
        );
        let res_a = Arc::clone(&full_a.slab_hashes);
        assert!(full_a.matches_resident(true, true, None));
        assert!(full_a.matches_resident(true, false, Some(&res_a)));
        assert!(full_a.matches_resident(false, false, None));

        // Non-empty delta arena B \ A is valid only while the idle worker holds A.
        let delta_b_from_a = StagedInput::create_with_resident(&snap_b, false, Some(&res_a), None)?;
        assert!(delta_b_from_a.delta_arena);
        assert!(!delta_b_from_a.arena_empty);
        assert!(fs::metadata(&delta_b_from_a.arena)?.len() > 0);
        assert_eq!(simulate_worker_arena_remainder(&delta_b_from_a, &res_a)?, 0);
        assert!(delta_b_from_a.matches_resident(true, true, Some(&res_a)));

        // Once the worker prepares B, re-sending B \ A would leave trailing BSG1 data.
        let res_b = Arc::clone(&delta_b_from_a.slab_hashes);
        assert!(simulate_worker_arena_remainder(&delta_b_from_a, &res_b)? > 0);
        assert!(!delta_b_from_a.matches_resident(true, true, Some(&res_b)));
        // Restarted worker (None), busy worker, or worker lacking delta_arena must reject it.
        assert!(!delta_b_from_a.matches_resident(true, true, None));
        assert!(!delta_b_from_a.matches_resident(true, false, Some(&res_a)));
        assert!(!delta_b_from_a.matches_resident(false, true, Some(&res_a)));

        // Re-staging B against resident B produces a 0-byte delta arena that is
        // valid across subsequent renders (including resolution changes) while
        // the worker still holds B, even via a distinct Arc allocation.
        let delta_b_from_b = StagedInput::create_with_resident(&snap_b, false, Some(&res_b), None)?;
        assert!(delta_b_from_b.delta_arena);
        assert!(delta_b_from_b.arena_empty);
        assert_eq!(fs::metadata(&delta_b_from_b.arena)?.len(), 0);
        assert_eq!(simulate_worker_arena_remainder(&delta_b_from_b, &res_b)?, 0);
        let res_b_copy = Arc::new((*res_b).clone());
        assert!(delta_b_from_b.matches_resident(true, true, Some(&res_b)));
        assert!(delta_b_from_b.matches_resident(true, true, Some(&res_b_copy)));
        assert!(!delta_b_from_b.matches_resident(true, true, Some(&res_a)));
        assert!(!delta_b_from_b.matches_resident(true, true, None));
        assert!(!delta_b_from_b.matches_resident(true, false, Some(&res_b)));
        Ok(())
    }

    #[test]
    fn supervisor_stop_drops_delta_last_staged_and_keeps_full() -> Result<()> {
        let snap_a = snapshot_with_seed(10);
        let snap_b = snapshot_with_seed(20);
        let store = SceneStore::new(snap_a.clone());
        let subscription = store.subscribe("test.delta-arena");
        let shared = Arc::new(Shared::new(subscription.cursor()));
        let config = Config {
            binary: PathBuf::from("ba-cycles-worker"),
            width: 32,
            height: 32,
            samples: vec![1],
            device: "CPU".to_owned(),
            denoise: false,
        };
        let features = WorkerFeatures {
            profile_v2: true,
            request_id: true,
            delta_arena: true,
        };
        let mut sup = Supervisor::new(
            store,
            subscription,
            config,
            features,
            shared,
            Viewport::default(),
            true,
        )?;

        let full_a = Arc::new(StagedInput::create_with_resident(
            &snap_a, false, None, None,
        )?);
        let res_a = Arc::clone(&full_a.slab_hashes);
        sup.worker_resident = Some(Arc::clone(&res_a));
        sup.last_staged = Some((snap_a.root(), snap_a.revision(), false, Arc::clone(&full_a)));
        sup.stop_and_cleanup(Duration::ZERO);
        assert!(sup.worker_resident.is_none());
        assert!(
            sup.last_staged.is_some(),
            "full arena remains reusable after stop"
        );

        let delta_b = Arc::new(StagedInput::create_with_resident(
            &snap_b,
            false,
            Some(&res_a),
            None,
        )?);
        sup.worker_resident = Some(Arc::clone(&delta_b.slab_hashes));
        sup.last_staged = Some((snap_b.root(), snap_b.revision(), false, delta_b));
        sup.stop_and_cleanup(Duration::ZERO);
        assert!(sup.worker_resident.is_none());
        assert!(
            sup.last_staged.is_none(),
            "delta arena must be cleared on stop"
        );
        Ok(())
    }
}
