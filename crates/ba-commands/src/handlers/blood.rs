//! `program.run`: warm-session in-process `dlopen` executor for hot-loaded Blood scripts.
//!
//! Security & transactional invariants:
//! 1. Only shared libraries inside the canonical `<runtime>/blood-cache/<64-hex>.<dll>` directory
//!    are accepted.
//! 2. `ctx.engine.checkpoint()` and `overlay.checkpoint()` are captured before execution.
//! 3. `ba_blood_entry_direct(engine_scene_handle)` (or legacy
//!    `ba_blood_entry(&BA_HOST_API, engine_scene_handle)`) runs inside `catch_unwind` with a RAII
//!    `dlclose` guard and Blood's `blood_thread_enter` / `blood_thread_leave` TLS lifecycle hooks.
//! 4. Any non-`BA_OK` status, Blood runtime trap (`blood_cdylib_last_trap() != 0`), or panic
//!    atomically restores both the engine overlay and `ctx.engine` and surfaces `ba_last_error()`.

use crate::CommandContext;
use crate::native_assets_ops::{NativeContext as AssetContext, files::DirectFiles};
use crate::native_physics_bake_ops::{
    DirectHost, GpuHooks, Host as BakeHost, NativeContext as BakeContext, cycles_bake,
};
use ba_core::{
    SceneStore,
    cycles_live::{LiveConfig, LiveRenderer},
    dom::NativeEngine,
};
use ba_ffi::{BA_HOST_API, BaBloodEntryFn, BaStatus};
use ba_core::engine_abi::{CommandError, ErrorCode, GpuMode};
use serde_json::{Map, Value, json};
use std::{
    ffi::{CStr, CString, c_char},
    fs,
    panic::{AssertUnwindSafe, catch_unwind},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

pub const BLOOD_CACHE_SUBDIR: &str = "blood-cache";
pub const BA_HOTLOAD_OTHER_BUILD: i32 = 100;

static DIRECT_HOST_SUPPORTED: AtomicBool = AtomicBool::new(false);
static DIRECT_HOST_ABI_TAG: AtomicU64 = AtomicU64::new(0);

/// Configure whether this process is hosted by a shared `libba_ffi` library
/// capable of loading `ba_blood_entry_direct` plugins, along with its ABI tag.
pub fn set_direct_host_info(supported: bool, abi_tag: u64) {
    DIRECT_HOST_ABI_TAG.store(abi_tag, Ordering::Release);
    DIRECT_HOST_SUPPORTED.store(supported, Ordering::Release);
}

/// Return `(supported, abi_tag)` for direct `libba_ffi`-linked Blood plugins.
pub fn direct_host_info() -> (bool, u64) {
    let supported = DIRECT_HOST_SUPPORTED.load(Ordering::Acquire);
    let abi_tag = DIRECT_HOST_ABI_TAG.load(Ordering::Acquire);
    (supported, abi_tag)
}

/// Already-`dlopen`'d Blood plugin function pointers supplied by the Blood-owned
/// daemon actor (`ba_eng_run_blood`). The actor owns `dlopen`, `RTLD_NODELETE`
/// caching, and ABI tag verification; Rust executes the entry inside the
/// checkpointed engine/overlay transaction with `catch_unwind` and rollback.
#[derive(Clone, Copy, Debug)]
pub struct PreloadedBloodPlugin {
    pub is_direct: bool,
    pub entry_fn: u64,
    pub thread_enter_fn: u64,
    pub thread_leave_fn: u64,
    pub cdylib_trap_fn: u64,
    pub last_trap_code_fn: u64,
    pub last_trap_msg_fn: u64,
}

thread_local! {
    static PRELOADED_PLUGIN: std::cell::RefCell<Option<(PathBuf, PreloadedBloodPlugin)>> =
        const { std::cell::RefCell::new(None) };
}

/// Install a one-shot preloaded plugin for the next `program.run` matching `plugin_path`
/// on the current thread. Consumed on first use so nested `program.run` calls are unaffected.
///
/// # Safety
/// Every non-zero function pointer in `plugin` must remain valid and mapped for the
/// duration of `f` and match the expected Blood cdylib C ABI.
pub unsafe fn with_preloaded_plugin<T>(
    plugin_path: PathBuf,
    plugin: PreloadedBloodPlugin,
    f: impl FnOnce() -> T,
) -> T {
    struct Restore(Option<(PathBuf, PreloadedBloodPlugin)>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PRELOADED_PLUGIN.with(|slot| *slot.borrow_mut() = self.0.take());
        }
    }
    let _restore =
        Restore(PRELOADED_PLUGIN.with(|slot| slot.borrow_mut().replace((plugin_path, plugin))));
    f()
}

fn take_preloaded_plugin(plugin_path: &Path) -> Option<PreloadedBloodPlugin> {
    PRELOADED_PLUGIN.with(|slot| {
        let mut borrow = slot.borrow_mut();
        let matches = borrow.as_ref().is_some_and(|(expected, _)| {
            expected.as_os_str().is_empty()
                || expected == plugin_path
                || fs::canonicalize(expected).ok().as_deref() == Some(plugin_path)
        });
        if matches {
            borrow.take().map(|(_, p)| p)
        } else {
            None
        }
    })
}

pub struct BloodSceneState {
    pub overlay: ba_ffi::EngineOverlay,
}

/// Flush pending background `.bsnow` writers and persist disk-backed `.bsnow`
/// and `BFLUID01` overlay sources into the active scene's binary
/// `baku_sim_sources` (`BASIMSRC`) ID property.
pub fn persist_sim_sources(
    engine: &mut NativeEngine,
    state: &mut crate::SessionState,
) -> Result<bool, String> {
    let Some(bs) = state.blood_scene.as_mut() else {
        return Ok(false);
    };
    if !bs.overlay.has_snow() && !bs.overlay.has_liquids() {
        return Ok(false);
    }
    ba_ffi::engine_persist_sim_sources(engine, &mut bs.overlay)
}

/// Like [`persist_sim_sources`], relocating/copying any automatically-assigned
/// `.bsnow` cache directory into `dest_blend`'s sibling `blendcache_<stem>/snow`
/// folder so the saved `.blend` remains valid after session shutdown.
pub fn persist_sim_sources_for_save(
    engine: &mut NativeEngine,
    state: &mut crate::SessionState,
    dest_blend: &Path,
    is_copy: bool,
) -> Result<bool, String> {
    let Some(bs) = state.blood_scene.as_mut() else {
        return Ok(false);
    };
    if !bs.overlay.has_snow() && !bs.overlay.has_liquids() {
        return Ok(false);
    }
    ba_ffi::engine_persist_sim_sources_for_save(engine, &mut bs.overlay, dest_blend, is_copy)
}

pub struct BloodRenderer {
    store: SceneStore,
    live: Option<LiveRenderer>,
    shader_limits: ba_core::shader_limits::Ledger,
}

struct BloodBakeHost {
    gpu: bool,
}

impl BakeHost for BloodBakeHost {
    fn resolve(&self, path: &Path, write: bool) -> Result<PathBuf, CommandError> {
        DirectHost::default().resolve(path, write)
    }

    fn gpu_enabled(&self) -> bool {
        self.gpu
    }
}

impl Default for BloodRenderer {
    fn default() -> Self {
        let snap = ba_scene_graph::Scene::default()
            .build()
            .expect("empty BSG1 snapshot");
        Self {
            store: SceneStore::new(snap),
            live: None,
            shader_limits: Default::default(),
        }
    }
}

impl BloodRenderer {
    pub fn worker_pid(&self) -> Option<u32> {
        self.live.as_ref().and_then(LiveRenderer::worker_pid)
    }

    pub fn render_live_frame(
        &mut self,
        snapshot: Arc<ba_scene_graph::Snapshot>,
        width: u32,
        height: u32,
        samples: u32,
        device: &str,
        denoise: bool,
    ) -> anyhow::Result<ba_core::cycles_live::LiveFrame> {
        self.render_live_frame_opts(snapshot, width, height, samples, device, denoise, true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_live_frame_opts(
        &mut self,
        snapshot: Arc<ba_scene_graph::Snapshot>,
        width: u32,
        height: u32,
        samples: u32,
        device: &str,
        denoise: bool,
        need_linear: bool,
    ) -> anyhow::Result<ba_core::cycles_live::LiveFrame> {
        let target = samples.max(1);
        let cfg = LiveConfig::new(PathBuf::new(), width, height, vec![target])
            .with_device(device)
            .with_denoise(denoise)
            .with_linear(need_linear);
        let compatible = self
            .live
            .as_ref()
            .is_some_and(|l| l.is_compatible(&cfg).unwrap_or(false));
        if !compatible {
            self.live = Some(LiveRenderer::start_idle(&self.store, cfg)?);
        }
        let request_id = self.live.as_ref().unwrap().submit_render_with_linear(
            Arc::clone(&snapshot),
            width,
            height,
            vec![target],
            denoise,
            need_linear,
        )?;
        let started = Instant::now();
        let timeout = Duration::from_secs(600);
        let result = {
            let live = self.live.as_ref().unwrap();
            loop {
                if super::jobs::is_cancelled() {
                    break Err(anyhow::anyhow!("The render was cancelled"));
                }
                let left = timeout.saturating_sub(started.elapsed());
                if left.is_zero() {
                    break Err(anyhow::anyhow!("live Cycles frame timed out"));
                }
                match live.recv_request_timeout(request_id, left.min(Duration::from_millis(50))) {
                    Ok(frame) => {
                        if frame.samples_done >= target {
                            break Ok(frame);
                        }
                    }
                    Err(error) if error.to_string() == "timed out waiting for live frame" => {
                        continue;
                    }
                    Err(error) => break Err(error),
                }
            }
        };
        match result {
            Ok(frame) => {
                if let Some(live) = &self.live {
                    self.shader_limits.observe(live, &snapshot);
                }
                Ok(frame)
            }
            Err(err) => {
                let cancelled = err.to_string() == "The render was cancelled";
                if self.live.as_ref().is_some_and(LiveRenderer::is_closed) || !cancelled {
                    self.live.take();
                }
                Err(err)
            }
        }
    }

    pub fn render_snapshot(
        &mut self,
        snapshot: Arc<ba_scene_graph::Snapshot>,
        width: u32,
        height: u32,
        samples: u32,
        device: &str,
        denoise: bool,
    ) -> anyhow::Result<image::RgbaImage> {
        let frame =
            self.render_live_frame_opts(snapshot, width, height, samples, device, denoise, false)?;
        image::RgbaImage::from_raw(frame.width, frame.height, frame.rgba8)
            .ok_or_else(|| anyhow::anyhow!("malformed RGBA8 buffer from live Cycles worker"))
    }
}

pub fn trusted_cache_dir(explicit_runtime: Option<&Path>) -> PathBuf {
    crate::engine_os::resolve_runtime_root(explicit_runtime).join(BLOOD_CACHE_SUBDIR)
}

fn is_valid_blake3_plugin_name(file_name: &str) -> bool {
    let suffix = format!(".{}", std::env::consts::DLL_EXTENSION);
    let Some(stem) = file_name.strip_suffix(&suffix) else {
        return false;
    };
    stem.len() == 64
        && stem
            .bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
}

fn verify_trusted_plugin(
    plugin_raw: &str,
    explicit_runtime: Option<&Path>,
) -> Result<PathBuf, CommandError> {
    let cache_dir = trusted_cache_dir(explicit_runtime);
    let canonical_cache = fs::canonicalize(&cache_dir).map_err(|e| {
        CommandError::new(
            ErrorCode::ValidationError,
            format!(
                "program.run: trusted cache directory '{}' does not exist: {e}",
                cache_dir.display()
            ),
        )
    })?;
    let canonical_plugin = fs::canonicalize(plugin_raw).map_err(|e| {
        CommandError::new(
            ErrorCode::NotFound,
            format!("program.run: compiled plugin '{plugin_raw}' not found: {e}"),
        )
    })?;
    let name = canonical_plugin
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    if canonical_plugin.parent() != Some(canonical_cache.as_path())
        || !is_valid_blake3_plugin_name(name)
        || !canonical_plugin.is_file()
    {
        return Err(CommandError::new(
            ErrorCode::ValidationError,
            format!(
                "PERMISSION_DENIED: program.run refuses plugin '{}' outside trusted '{}'",
                canonical_plugin.display(),
                canonical_cache.display()
            ),
        ));
    }
    Ok(canonical_plugin)
}

pub const BLOOD_COMPILE_ERROR_CODE: &str = "BLOOD_COMPILE_ERROR";

/// Source selector for `program.run`.
#[derive(Debug, Clone, Copy)]
pub enum ProgramSource<'a> {
    /// Path to a `.blood` file or a directory containing `main.blood`.
    Path(&'a str),
    /// Inline Blood source text.
    Code(&'a str),
    /// Pre-compiled shared library strictly inside `<runtime>/blood-cache/<64-hex>.<dll>`.
    Plugin(&'a str),
}

/// Typed zero-JSON request for `BKU1` `0x1b` `ProgramRun`.
#[derive(Debug, Clone)]
pub struct BinaryProgramRunReq {
    /// `0 = path`, `1 = code`, `2 = plugin`.
    pub mode: u8,
    pub program: String,
    pub cwd: String,
    pub inputs: Vec<String>,
    pub args: Vec<(String, String)>,
    pub denoise: bool,
    pub include_qa: bool,
}

/// Typed zero-JSON reply for `BKU1` `0x9b` `ProgramRun`.
#[derive(Debug, Clone)]
pub struct BinaryProgramRunReply {
    pub cache_hit: bool,
    pub compile_ms: f64,
    pub dlopen_exec_ms: f64,
    pub sync_ms: f64,
    pub flush_ms: f64,
    pub worker_render_ms: f64,
    pub worker_pid: u32,
    pub artifact_hash: String,
}

struct ResolvedPlugin {
    plugin_path: PathBuf,
    artifact_hash: String,
    compile_ms: f64,
    cache_hit: bool,
}

fn map_compile_error(err: anyhow::Error) -> CommandError {
    let details = json!({ "blood_code": BLOOD_COMPILE_ERROR_CODE });
    if let Some(te) = err.downcast_ref::<crate::blood_compile::BloodToolchainError>() {
        return CommandError::new(ErrorCode::ScriptError, te.message.clone())
            .with_hint(te.fix_hint.clone())
            .with_details(details);
    }
    if let Some(ce) = err.downcast_ref::<crate::blood_compile::BloodCompileError>() {
        return CommandError::new(ErrorCode::ScriptError, ce.diagnostics.clone())
            .with_hint(ce.fix_hint.clone())
            .with_details(details);
    }
    let msg = format!("{err:#}");
    let hint = crate::blood_compile::compile_error_fix_hint(&msg);
    CommandError::new(ErrorCode::ScriptError, msg)
        .with_hint(hint)
        .with_details(details)
}

fn resolve_program_plugin(
    source: ProgramSource<'_>,
    cwd: Option<&Path>,
    explicit_runtime: Option<&Path>,
) -> Result<ResolvedPlugin, CommandError> {
    match source {
        ProgramSource::Plugin(raw) => {
            let plugin_path = verify_trusted_plugin(raw, explicit_runtime)?;
            let artifact_hash = plugin_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_owned();
            Ok(ResolvedPlugin {
                plugin_path,
                artifact_hash,
                compile_ms: 0.0,
                cache_hit: false,
            })
        }
        ProgramSource::Path(raw) => {
            let candidate = Path::new(raw);
            let resolved_path = if candidate.is_absolute() {
                candidate.to_path_buf()
            } else if let Some(base) = cwd {
                base.join(candidate)
            } else {
                candidate.to_path_buf()
            };
            let is_dir = resolved_path.is_dir();
            let entry = if is_dir {
                resolved_path.join("main.blood")
            } else {
                resolved_path
            };
            let text = fs::read_to_string(&entry).map_err(|e| {
                CommandError::new(
                    ErrorCode::NotFound,
                    format!("cannot read Blood script '{}': {e}", entry.display()),
                )
            })?;
            let modules = crate::blood_compile::collect_local_modules(&entry, is_dir)
                .map_err(|e| CommandError::new(ErrorCode::ValidationError, format!("{e:#}")))?;
            let display_name = if is_dir {
                entry.display().to_string()
            } else {
                raw.to_owned()
            };
            let runtime_root = crate::engine_os::resolve_runtime_root(explicit_runtime);
            let compiled = crate::blood_compile::compile_or_cached_with_modules_in(
                &runtime_root,
                &text,
                &display_name,
                &modules,
                cwd,
            )
            .map_err(map_compile_error)?;
            let plugin_str = compiled.plugin_path.to_str().ok_or_else(|| {
                CommandError::new(
                    ErrorCode::InternalError,
                    "compiled Blood plugin path is not valid UTF-8",
                )
            })?;
            let plugin_path = verify_trusted_plugin(plugin_str, explicit_runtime)?;
            Ok(ResolvedPlugin {
                plugin_path,
                artifact_hash: compiled.artifact_hash,
                compile_ms: compiled.compile_ms,
                cache_hit: compiled.cache_hit,
            })
        }
        ProgramSource::Code(code) => {
            let runtime_root = crate::engine_os::resolve_runtime_root(explicit_runtime);
            let compiled = crate::blood_compile::compile_or_cached_with_modules_in(
                &runtime_root,
                code,
                "<inline>",
                &[],
                cwd,
            )
            .map_err(map_compile_error)?;
            let plugin_str = compiled.plugin_path.to_str().ok_or_else(|| {
                CommandError::new(
                    ErrorCode::InternalError,
                    "compiled Blood plugin path is not valid UTF-8",
                )
            })?;
            let plugin_path = verify_trusted_plugin(plugin_str, explicit_runtime)?;
            Ok(ResolvedPlugin {
                plugin_path,
                artifact_hash: compiled.artifact_hash,
                compile_ms: compiled.compile_ms,
                cache_hit: compiled.cache_hit,
            })
        }
    }
}

pub fn validate(params: &Value) -> Result<Value, CommandError> {
    let obj = params.as_object().ok_or_else(|| {
        CommandError::new(
            ErrorCode::ValidationError,
            "program.run parameters must be a JSON object",
        )
    })?;
    let has_plugin = obj
        .get("plugin")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty());
    let has_code = obj
        .get("code")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.is_empty());
    let has_path = obj
        .get("path")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty());
    if has_plugin && (has_code || has_path) {
        return Err(CommandError::new(
            ErrorCode::ValidationError,
            "program.run accepts either 'plugin' or 'code'/'path', not both",
        ));
    }
    if has_code && has_path {
        return Err(CommandError::new(
            ErrorCode::ValidationError,
            "program.run accepts either 'code' or 'path', not both",
        ));
    }
    if !has_plugin && !has_code && !has_path {
        return Err(CommandError::new(
            ErrorCode::ValidationError,
            "program.run requires one of 'code', 'path', or 'plugin'",
        ));
    }
    for key in obj.keys() {
        if !matches!(
            key.as_str(),
            "plugin"
                | "code"
                | "path"
                | "cwd"
                | "inputs"
                | "args"
                | "denoise"
                | "post_render"
                | "background"
                | "job_name"
                | "include_qa"
        ) {
            return Err(CommandError::new(
                ErrorCode::ValidationError,
                format!("Unknown parameter '{key}' for program.run"),
            ));
        }
    }
    Ok(params.clone())
}

/// Name of the main script in a failure until the `ba` that compiled it fills in its path.
pub const SCRIPT_PLACEHOLDER: &str = "<script>";

/// `file:line:col: call: what failed and why`, plus the text after ` | fix: ` as the hint.
fn describe_script_failure(
    script: &str,
    site: Option<&ba_ffi::FailureSite>,
    error: &str,
) -> (String, Option<String>) {
    let (what, fix) = match error.split_once(" | fix: ") {
        Some((what, fix)) => (what, Some(fix.to_owned())),
        None => (error, None),
    };
    let what = if what.is_empty() {
        "the script stopped with an error that carries no message"
    } else {
        what
    };
    let Some(site) = site else {
        return (format!("{script}: {what}"), fix);
    };
    let place = |(file, line, column): &(Option<String>, u32, u32)| {
        format!("{}:{line}:{column}", file.as_deref().unwrap_or(script))
    };
    let mut message = place(&site.frames[0]);
    if !site.call.is_empty() {
        message.push_str(&format!(": {}", site.call));
    }
    message.push_str(&format!(": {what}"));
    if let Some(caller) = site.frames.get(1) {
        message.push_str(&format!(" (called from {})", place(caller)));
    }
    (message, fix)
}

/// Turn `trap: kind in fn at path:line[: detail]` into `file:line: what stopped the script`.
fn describe_script_trap(script: &str, trap: &str) -> (String, Option<String>) {
    let text = trap.strip_prefix("trap: ").unwrap_or(trap);
    let parsed = text.split_once(" in ").and_then(|(kind, rest)| {
        let (_, place) = rest.split_once(" at ")?;
        let (place, detail) = place.split_once(": ").unwrap_or((place, ""));
        let (path, line) = place.rsplit_once(':')?;
        let file = path.rsplit(['/', '\\']).next()?;
        Some((kind, file, line, detail))
    });
    let Some((kind, file, line, detail)) = parsed else {
        let what = if text.is_empty() { "the script stopped on a runtime trap" } else { text };
        return (format!("{script}: {what}"), None);
    };
    let (what, fix) = match kind {
        "assertion_failed" => (
            "the `assert` on this line is false",
            "correct the scene, or the condition if it asks for the wrong value",
        ),
        "bounds_check" => ("a list was read past its end", "use an index below the list's `len()`"),
        "division_by_zero" => ("an integer was divided by zero", "make the divisor nonzero"),
        "integer_overflow" => (
            "an integer calculation left the range of its type (unsigned values cannot go below 0)",
            "use a wider or signed integer type, or change the calculation",
        ),
        _ => (kind, ""),
    };
    let file = if file == "user_script.blood" { script } else { file };
    let mut message = format!("{file}:{line}: {what}");
    if !detail.is_empty() {
        message.push_str(&format!(": {detail}"));
    }
    (message, (!fix.is_empty()).then(|| fix.to_owned()))
}

struct InvokeOutcome {
    status: i32,
    trapped: i32,
    trap_msg: String,
    ffi_error: String,
    site: Option<ba_ffi::FailureSite>,
    stdout: String,
    panicked: bool,
    entry_invoked: bool,
}

#[cfg(unix)]
fn plugin_file_id(plugin: &Path) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(plugin).ok().map(|m| (m.dev(), m.ino()))
}

#[cfg(windows)]
fn plugin_file_id(plugin: &Path) -> Option<(u64, u64)> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle,
    };
    let file = std::fs::File::open(plugin).ok()?;
    // SAFETY: POD struct zero-initialized before `GetFileInformationByHandle` fills it.
    let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: `file` stays open for the duration of the call.
    if unsafe { GetFileInformationByHandle(file.as_raw_handle() as HANDLE, &mut info) } == 0 {
        return None;
    }
    let idx = (u64::from(info.nFileIndexHigh) << 32) | u64::from(info.nFileIndexLow);
    Some((u64::from(info.dwVolumeSerialNumber), idx))
}

#[cfg(unix)]
fn open_plugin_pinned(plugin: &Path) -> Result<usize, CommandError> {
    use std::os::unix::ffi::OsStrExt;
    let c_path = CString::new(plugin.as_os_str().as_bytes()).map_err(|_| {
        CommandError::new(ErrorCode::ValidationError, "plugin path contains NUL byte")
    })?;
    // Clear stale loader error state on this thread.
    // SAFETY: `dlerror` takes no parameters and returns thread-local state.
    unsafe {
        let _ = libc::dlerror();
    }
    let flags = libc::RTLD_NOW | libc::RTLD_LOCAL | libc::RTLD_NODELETE;
    // SAFETY: `c_path` is a verified canonical shared library path inside `<runtime>/blood-cache`.
    let opened = unsafe { libc::dlopen(c_path.as_ptr(), flags) };
    if opened.is_null() {
        let err = unsafe {
            let p = libc::dlerror();
            if p.is_null() {
                "unknown dlopen failure".to_owned()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        return Err(CommandError::new(
            ErrorCode::InternalError,
            format!("dlopen failed for '{}': {err}", plugin.display()),
        ));
    }
    Ok(opened as usize)
}

#[cfg(windows)]
fn open_plugin_pinned(plugin: &Path) -> Result<usize, CommandError> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::HMODULE;
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_PIN, GetModuleHandleExW,
        LoadLibraryW,
    };
    let mut wide: Vec<u16> = plugin.as_os_str().encode_wide().collect();
    if wide.contains(&0) {
        return Err(CommandError::new(
            ErrorCode::ValidationError,
            "plugin path contains NUL byte",
        ));
    }
    wide.push(0);
    // SAFETY: `wide` is a NUL-terminated verified canonical `.dll` path inside `<runtime>/blood-cache`.
    let opened = unsafe { LoadLibraryW(wide.as_ptr()) };
    if opened.is_null() {
        let err = std::io::Error::last_os_error();
        return Err(CommandError::new(
            ErrorCode::InternalError,
            format!("LoadLibraryW failed for '{}': {err}", plugin.display()),
        ));
    }
    // Pin the module for the process lifetime (Windows counterpart of `RTLD_NODELETE`).
    let mut pinned: HMODULE = std::ptr::null_mut();
    // SAFETY: `opened` is a live module base address in this process.
    unsafe {
        let _ = GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
            opened.cast::<u16>(),
            &mut pinned,
        );
    }
    Ok(opened as usize)
}

#[cfg(unix)]
unsafe fn lookup_plugin_sym(handle: usize, name: &CStr) -> usize {
    // SAFETY: `handle` is a live pinned `dlopen` handle; `name` is NUL-terminated.
    (unsafe { libc::dlsym(handle as *mut std::ffi::c_void, name.as_ptr()) }) as usize
}

#[cfg(windows)]
unsafe fn lookup_plugin_sym(handle: usize, name: &CStr) -> usize {
    use windows_sys::Win32::Foundation::HMODULE;
    use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
    // SAFETY: `handle` is a live pinned `HMODULE`; `name` is NUL-terminated ASCII.
    let proc = unsafe { GetProcAddress(handle as HMODULE, name.as_ptr().cast::<u8>()) };
    proc.map_or(0, |f| f as usize)
}

#[cfg(any(unix, windows))]
fn dlopen_and_invoke(plugin: &Path, scene_handle: u64) -> Result<InvokeOutcome, CommandError> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    // Blood cdylibs register thread-local destructors (e.g. `__blood_arena_thread_dtor`)
    // without unregistering them on unload. Keep images pinned for the process lifetime
    // (`RTLD_NODELETE` on Unix, `GET_MODULE_HANDLE_EX_FLAG_PIN` on Windows) and reuse
    // handles keyed by `(path, dev/volume, ino/file_index)`.
    type PluginKey = (PathBuf, u64, u64);
    static LOADED_PLUGINS: OnceLock<Mutex<HashMap<PluginKey, usize>>> = OnceLock::new();

    let cache_key = plugin_file_id(plugin).map(|(a, b)| (plugin.to_path_buf(), a, b));
    let cached = cache_key.as_ref().and_then(|key| {
        LOADED_PLUGINS
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
            .copied()
    });

    let handle = if let Some(addr) = cached {
        addr
    } else {
        let opened = open_plugin_pinned(plugin)?;
        if let Some(key) = cache_key {
            LOADED_PLUGINS
                .get_or_init(|| Mutex::new(HashMap::new()))
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(key, opened);
        }
        opened
    };

    unsafe fn sym<T: Copy>(handle: usize, name: &CStr) -> Option<T> {
        debug_assert_eq!(size_of::<T>(), size_of::<usize>());
        // SAFETY: `handle` is live and pinned; `name` is a static NUL-terminated C string.
        let raw = unsafe { lookup_plugin_sym(handle, name) };
        if raw == 0 {
            None
        } else {
            // SAFETY: function pointer size matches `usize` on supported 64-bit platforms.
            Some(unsafe { std::mem::transmute_copy::<usize, T>(&raw) })
        }
    }

    type BaBloodEntryDirectFn = unsafe extern "C" fn(u64) -> i32;
    type ThreadEnterFn = unsafe extern "C" fn() -> i32;
    type ThreadLeaveFn = unsafe extern "C" fn();
    type TrapIntFn = unsafe extern "C" fn() -> i32;
    type TrapMsgFn = unsafe extern "C" fn() -> *const c_char;

    enum BloodEntry {
        Direct(BaBloodEntryDirectFn),
        Legacy(BaBloodEntryFn),
    }

    // Prefer the direct entry point (linked straight against libba_ffi, no BaHostApi vtable);
    // fall back to the legacy BaHostApi trampoline entry for older cached/Rust-built plugins.
    let entry = if let Some(direct) =
        // SAFETY: `handle` is a live dlopen handle and the symbol name is a valid C string.
        unsafe { sym::<BaBloodEntryDirectFn>(handle, c"ba_blood_entry_direct") }
    {
        let (supported, expected_tag) = direct_host_info();
        if !supported || expected_tag == 0 {
            return Ok(InvokeOutcome {
                status: BA_HOTLOAD_OTHER_BUILD,
                trapped: 0,
                trap_msg: String::new(),
                ffi_error: "this daemon cannot load scripts compiled by the installed `ba`".to_owned(),
                site: None,
                stdout: String::new(),
                panicked: false,
                entry_invoked: false,
            });
        }
        type DirectAbiTagFn = unsafe extern "C" fn() -> u64;
        // SAFETY: `handle` is a live dlopen handle and the symbol name is a valid C string.
        let tag_fn = unsafe { sym::<DirectAbiTagFn>(handle, c"ba_blood_direct_abi_tag") };
        // SAFETY: `ba_blood_direct_abi_tag` is a pure zero-arg C ABI getter returning a u64 constant.
        let tag_matches = tag_fn.is_some_and(|f| unsafe { f() } == expected_tag);
        if !tag_matches {
            return Ok(InvokeOutcome {
                status: BA_HOTLOAD_OTHER_BUILD,
                trapped: 0,
                trap_msg: String::new(),
                ffi_error: "the script was compiled by a different Baku build than this daemon"
                    .to_owned(),
                site: None,
                stdout: String::new(),
                panicked: false,
                entry_invoked: false,
            });
        }
        BloodEntry::Direct(direct)
    } else if let Some(legacy) =
        // SAFETY: `handle` is a live dlopen handle and the symbol name is a valid C string.
        unsafe { sym::<BaBloodEntryFn>(handle, c"ba_blood_entry") }
    {
        BloodEntry::Legacy(legacy)
    } else {
        return Err(CommandError::new(
            ErrorCode::ValidationError,
            format!(
                "compiled Blood library '{}' does not export 'ba_blood_entry_direct' or 'ba_blood_entry'",
                plugin.display()
            ),
        ));
    };
    let thread_enter: Option<ThreadEnterFn> = unsafe { sym(handle, c"blood_thread_enter") };
    let thread_leave: Option<ThreadLeaveFn> = unsafe { sym(handle, c"blood_thread_leave") };
    let cdylib_trap: Option<TrapIntFn> = unsafe { sym(handle, c"blood_cdylib_last_trap") };
    let last_trap_code: Option<TrapIntFn> = unsafe { sym(handle, c"blood_last_trap_code") };
    let last_trap_msg: Option<TrapMsgFn> = unsafe { sym(handle, c"blood_last_trap_msg") };

    let (is_direct, entry_fn) = match entry {
        BloodEntry::Direct(f) => (true, f as usize as u64),
        BloodEntry::Legacy(f) => (false, f as usize as u64),
    };
    let loaded = PreloadedBloodPlugin {
        is_direct,
        entry_fn,
        thread_enter_fn: thread_enter.map_or(0, |f| f as usize as u64),
        thread_leave_fn: thread_leave.map_or(0, |f| f as usize as u64),
        cdylib_trap_fn: cdylib_trap.map_or(0, |f| f as usize as u64),
        last_trap_code_fn: last_trap_code.map_or(0, |f| f as usize as u64),
        last_trap_msg_fn: last_trap_msg.map_or(0, |f| f as usize as u64),
    };
    // SAFETY: symbols were just resolved from a live `RTLD_NODELETE` dlopen handle.
    unsafe { invoke_preloaded(loaded, scene_handle) }
}

/// Invoke an already-loaded Blood plugin's C ABI entry point inside `catch_unwind`
/// with Blood's TLS enter/leave lifecycle hooks.
///
/// # Safety
/// Every non-zero function pointer in `plugin` must be a live, valid C ABI function
/// matching the Blood cdylib contract, and `scene_handle` must be an active borrowed
/// engine scene handle.
unsafe fn invoke_preloaded(
    plugin: PreloadedBloodPlugin,
    scene_handle: u64,
) -> Result<InvokeOutcome, CommandError> {
    if plugin.entry_fn == 0 {
        return Err(CommandError::new(
            ErrorCode::ValidationError,
            "preloaded Blood plugin entry_fn is null",
        ));
    }
    type BaBloodEntryDirectFn = unsafe extern "C" fn(u64) -> i32;
    type ThreadEnterFn = unsafe extern "C" fn() -> i32;
    type ThreadLeaveFn = unsafe extern "C" fn();
    type TrapIntFn = unsafe extern "C" fn() -> i32;
    type TrapMsgFn = unsafe extern "C" fn() -> *const c_char;

    unsafe fn cast_fn<T: Copy>(addr: u64) -> Option<T> {
        debug_assert_eq!(size_of::<T>(), size_of::<usize>());
        if addr == 0 {
            None
        } else {
            let raw = addr as usize;
            // SAFETY: caller guarantees `addr` is a valid function pointer of type `T`.
            Some(unsafe { std::mem::transmute_copy::<usize, T>(&raw) })
        }
    }

    let thread_enter: Option<ThreadEnterFn> = unsafe { cast_fn(plugin.thread_enter_fn) };
    let thread_leave: Option<ThreadLeaveFn> = unsafe { cast_fn(plugin.thread_leave_fn) };
    let cdylib_trap: Option<TrapIntFn> = unsafe { cast_fn(plugin.cdylib_trap_fn) };
    let last_trap_msg: Option<TrapMsgFn> = unsafe { cast_fn(plugin.last_trap_msg_fn) };

    struct BloodThreadGuard(Option<ThreadLeaveFn>);
    impl Drop for BloodThreadGuard {
        fn drop(&mut self) {
            if let Some(leave) = self.0.take() {
                // SAFETY: paired with `blood_thread_enter` while the image remains mapped.
                unsafe { leave() };
            }
        }
    }

    ba_ffi::clear_last_error();
    if let Some(enter) = thread_enter {
        // SAFETY: initializes Blood's thread-local arena on this host thread.
        unsafe {
            let _ = enter();
        }
    }
    let _tls_guard = BloodThreadGuard(thread_leave);

    let (call, stdout) = super::render_console::capture_stdout(|| {
        catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: `scene_handle` is a valid borrowed engine scene handle while the host context
            // is active. Direct plugins resolve `ba_*` symbols against the already-loaded
            // `libba_ffi`; legacy plugins receive the static `@repr(C)`-matched `BA_HOST_API`.
            let status = if plugin.is_direct {
                let entry_direct: BaBloodEntryDirectFn =
                    unsafe { cast_fn(plugin.entry_fn) }.expect("checked non-zero");
                unsafe { entry_direct(scene_handle) }
            } else {
                let entry_legacy: BaBloodEntryFn =
                    unsafe { cast_fn(plugin.entry_fn) }.expect("checked non-zero");
                unsafe { entry_legacy(&BA_HOST_API, scene_handle) }
            };
            let trapped = cdylib_trap.map_or(0, |f| unsafe { f() });
            let trap_msg = if trapped != 0 {
                last_trap_msg
                    .map(|f| unsafe {
                        let p = f();
                        if p.is_null() {
                            String::new()
                        } else {
                            CStr::from_ptr(p).to_string_lossy().into_owned()
                        }
                    })
                    .unwrap_or_default()
            } else {
                String::new()
            };
            let ffi_error = ba_ffi::last_error_string();
            let site = (status != BaStatus::Ok as i32)
                .then(ba_ffi::last_failure_site)
                .flatten();
            (status, trapped, trap_msg, ffi_error, site)
        }))
    });

    match call {
        Ok((status, trapped, trap_msg, ffi_error, site)) => Ok(InvokeOutcome {
            status,
            trapped,
            trap_msg,
            ffi_error,
            site,
            stdout,
            panicked: false,
            entry_invoked: true,
        }),
        Err(_) => Ok(InvokeOutcome {
            status: BaStatus::Panic as i32,
            trapped: 0,
            trap_msg: String::new(),
            ffi_error: "Baku stopped on an internal bug while the script ran".to_owned(),
            site: None,
            stdout,
            panicked: true,
            entry_invoked: true,
        }),
    }
}

#[cfg(not(any(unix, windows)))]
fn dlopen_and_invoke(_plugin: &Path, _scene_handle: u64) -> Result<InvokeOutcome, CommandError> {
    Err(CommandError::new(
        ErrorCode::InvalidState,
        "program.run hot-loading is currently supported on Linux, macOS, and Windows",
    ))
}

fn strip_factory_cube(engine: &mut NativeEngine) {
    if let Ok(cube) = engine.find(ba_core::dom::Kind::Object, "Cube") {
        let data = engine.ptr(cube, "data").ok().flatten();
        let _ = engine.remove(cube);
        if let Some(mesh) = data {
            let _ = engine.remove(mesh);
        }
    }
}

fn collect_previews(artifacts: &Map<String, Value>) -> Vec<String> {
    let mut previews: Vec<String> = Vec::new();
    let mut push = |path: &str| {
        if !path.is_empty() && !previews.iter().any(|p| p == path) {
            previews.push(path.to_owned());
        }
    };
    if let Some(path) = artifacts
        .get("render")
        .and_then(|v| v.get("path"))
        .and_then(Value::as_str)
    {
        push(path);
    }
    if let Some(path) = artifacts
        .get("contact_sheet")
        .and_then(|v| v.get("path"))
        .and_then(Value::as_str)
    {
        push(path);
    }
    if let Some(files) = artifacts
        .get("sequence")
        .and_then(|v| v.get("files"))
        .and_then(Value::as_array)
    {
        for path in files.iter().filter_map(Value::as_str) {
            push(path);
        }
    }
    previews
}

fn panic_payload_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".to_owned()
    }
}

struct ProgramRunInput<'a> {
    source: ProgramSource<'a>,
    cwd: Option<PathBuf>,
    inputs: &'a [String],
    args: Vec<(String, String)>,
    denoise: bool,
    include_qa: bool,
    post_render: Option<&'a Map<String, Value>>,
}

struct ProgramRunOutput {
    resolved: ResolvedPlugin,
    dlopen_exec_ms: f64,
    sync_ms: f64,
    render_ms: f64,
    worker_render_ms: f64,
    worker_pid: Option<u32>,
    artifacts: Map<String, Value>,
    previews: Vec<String>,
    qa: Value,
    stdout: String,
    warnings: Vec<String>,
}

/// Execute `BKU1` `0x1b` `ProgramRun` on the actor thread without JSON on the wire.
pub fn program_run_binary(
    ctx: &mut CommandContext<'_>,
    req: &BinaryProgramRunReq,
    explicit_runtime: Option<&Path>,
) -> Result<BinaryProgramRunReply, CommandError> {
    let source = match req.mode {
        0 => ProgramSource::Path(&req.program),
        1 => ProgramSource::Code(&req.program),
        2 => ProgramSource::Plugin(&req.program),
        other => {
            return Err(CommandError::new(
                ErrorCode::ValidationError,
                format!("program.run: invalid mode {other} (expected 0=path, 1=code, 2=plugin)"),
            ));
        }
    };
    let cwd = (!req.cwd.is_empty()).then(|| PathBuf::from(&req.cwd));
    let input = ProgramRunInput {
        source,
        cwd,
        inputs: &req.inputs,
        args: req.args.clone(),
        denoise: req.denoise,
        include_qa: req.include_qa,
        post_render: None,
    };
    let out = run_inner(ctx, input, explicit_runtime)?;
    Ok(BinaryProgramRunReply {
        cache_hit: out.resolved.cache_hit,
        compile_ms: out.resolved.compile_ms,
        dlopen_exec_ms: out.dlopen_exec_ms,
        sync_ms: out.sync_ms,
        flush_ms: out.sync_ms,
        worker_render_ms: out.worker_render_ms,
        worker_pid: out.worker_pid.unwrap_or(0),
        artifact_hash: out.resolved.artifact_hash,
    })
}

pub fn handle(ctx: &mut CommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    handle_with_runtime(ctx, params, None)
}

pub fn handle_with_runtime(
    ctx: &mut CommandContext<'_>,
    params: &Value,
    explicit_runtime: Option<&Path>,
) -> Result<Value, CommandError> {
    let source = if let Some(plugin) = params
        .get("plugin")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        ProgramSource::Plugin(plugin)
    } else if let Some(code) = params
        .get("code")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        ProgramSource::Code(code)
    } else if let Some(path) = params
        .get("path")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        ProgramSource::Path(path)
    } else {
        return Err(CommandError::new(
            ErrorCode::ValidationError,
            "program.run requires one of 'code', 'path', or 'plugin'",
        ));
    };
    let cwd = params
        .get("cwd")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let inputs: Vec<String> = params
        .get("inputs")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let mut script_args: Vec<(String, String)> = Vec::new();
    if let Some(raw_args) = params.get("args") {
        if let Some(arr) = raw_args.as_array() {
            for item in arr {
                if let Some(pair) = item.as_array()
                    && pair.len() == 2
                    && let (Some(k), Some(v)) = (pair[0].as_str(), pair[1].as_str())
                {
                    script_args.push((k.to_owned(), v.to_owned()));
                } else if let Some(s) = item.as_str()
                    && let Some((k, v)) = s.split_once('=')
                {
                    script_args.push((k.to_owned(), v.to_owned()));
                }
            }
        } else if let Some(map) = raw_args.as_object() {
            for (k, v) in map {
                let val = match v {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                script_args.push((k.clone(), val));
            }
        }
    }
    let denoise = params
        .get("denoise")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let include_qa = params
        .get("include_qa")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let post_render = params.get("post_render").and_then(Value::as_object);

    let out = run_inner(
        ctx,
        ProgramRunInput {
            source,
            cwd,
            inputs: &inputs,
            args: script_args,
            denoise,
            include_qa,
            post_render,
        },
        explicit_runtime,
    )?;

    let mut res = json!({
        "ok": true,
        "backend": "direct-engine",
        "cache_hit": out.resolved.cache_hit,
        "artifact_hash": out.resolved.artifact_hash,
        "plugin": out.resolved.plugin_path,
        "compile_ms": out.resolved.compile_ms,
        "dlopen_exec_ms": out.dlopen_exec_ms,
        "sync_ms": out.sync_ms,
        "flush_ms": out.sync_ms,
        "render_ms": out.render_ms,
        "worker_render_ms": out.worker_render_ms,
        "worker_pid": out.worker_pid,
        "artifacts": out.artifacts,
        "previews": out.previews,
        "qa": out.qa,
    });
    if !out.stdout.is_empty() {
        res["stdout"] = json!(out.stdout);
    }
    if !out.warnings.is_empty() {
        res["warnings"] = json!(out.warnings);
    }
    Ok(res)
}

fn run_inner(
    ctx: &mut CommandContext<'_>,
    input: ProgramRunInput<'_>,
    explicit_runtime: Option<&Path>,
) -> Result<ProgramRunOutput, CommandError> {
    // Reset ba-daemon's idle shutdown clock on every program.run turn.
    struct WorkClockGuard;
    impl Drop for WorkClockGuard {
        fn drop(&mut self) {
            super::session::work_finished();
        }
    }
    super::session::work_started();
    let _clock_guard = WorkClockGuard;
    // A failed run can leave warnings nobody took.
    ctx.state
        .blood_renderer
        .shader_limits
        .take_warnings(Default::default);

    let ProgramRunInput {
        source,
        cwd,
        inputs,
        args: script_args,
        denoise,
        include_qa,
        post_render,
    } = input;

    // Auto-discover installed native v2 extensions so ba run *.blood scripts can call them immediately.
    if ba_ffi::ext::native_ext_registry().list().is_empty() {
        let project = ctx.state.extensions_project.as_deref().or(cwd.as_deref());
        let _ = super::ext_v2::ensure_discovered(&[], project);
    }

    let script = match &source {
        ProgramSource::Plugin(_) => SCRIPT_PLACEHOLDER.to_owned(),
        ProgramSource::Code(_) => "<inline>".to_owned(),
        ProgramSource::Path(path) if cwd.as_deref().unwrap_or(Path::new("")).join(path).is_dir() => {
            format!("{}/main.blood", path.trim_end_matches('/'))
        }
        ProgramSource::Path(path) => (*path).to_owned(),
    };
    let resolved = resolve_program_plugin(source, cwd.as_deref(), explicit_runtime)?;
    if crate::handlers::jobs::is_cancelled() || crate::handlers::jobs::request_gone() {
        return Err(CommandError::new(
            ErrorCode::JobCancelled,
            "program.run cancelled before execution",
        ));
    }
    let plugin_path = resolved.plugin_path.clone();

    let was_dirty = ctx.state.dirty;
    let user_populated =
        ctx.state.dirty || !ctx.engine.file_path().is_empty() || ctx.state.command_count > 0;

    // Take engine checkpoint BEFORE stripping factory cube or mutating anything, so rollback
    // restores the session bit-for-bit on failure even on the very first run!
    let engine_cp = ctx.engine.checkpoint();

    let had_state = ctx.state.blood_scene.is_some();
    if ctx.state.blood_scene.is_none() {
        ctx.state.blood_scene = Some(BloodSceneState {
            overlay: ba_ffi::EngineOverlay::default(),
        });
    }
    let needs_default_snow_dir = ctx
        .state
        .blood_scene
        .as_ref()
        .is_some_and(|bs| bs.overlay.default_snow_cache_dir().is_none());
    if needs_default_snow_dir {
        let open_path = ctx.engine.file_path();
        let default_dir = if !open_path.is_empty() {
            ba_ffi::sim_persist::blend_snow_cache_dir(Path::new(&open_path))
        } else {
            None
        }
        .unwrap_or_else(|| ctx.state.ensure_auto_snow_cache_dir(ctx.config));
        if let Some(bs) = ctx.state.blood_scene.as_mut() {
            bs.overlay.set_default_snow_cache_dir(Some(default_dir));
        }
    }
    let overlay_cp = ctx
        .state
        .blood_scene
        .as_ref()
        .expect("blood scene state initialized above")
        .overlay
        .checkpoint();

    if !had_state && !user_populated {
        strip_factory_cube(ctx.engine);
        let _ = ctx.engine.rna_set_str("scene.render.engine", "CYCLES");
    }

    let start_doc_gen = ctx.engine.doc_generation();
    let start_authored_rev = ctx.engine.authored_rev();
    let start_frame = ctx.engine.frame();
    let gpu_enabled = !matches!(ctx.config.gpu, GpuMode::Off)
        && super::gpu::state(ctx.engine.gpu_enabled(), true)["enabled"] == true;

    let rollback = |ctx: &mut CommandContext<'_>| -> Option<String> {
        if !had_state {
            ctx.state.blood_scene = None;
        } else if let Some(bs) = ctx.state.blood_scene.as_mut() {
            bs.overlay.restore(&overlay_cp);
        }
        let restore_err = ctx.engine.restore(&engine_cp).err().map(|e| e.to_string());
        ctx.state.dirty = was_dirty;
        crate::set_dirty_override(Some(was_dirty));
        restore_err
    };
    let rollback_details = |restore_err: Option<String>| -> Value {
        let mut details = json!({ "rolled_back": restore_err.is_none() });
        if let Some(err) = restore_err {
            details["restore_error"] = json!(err);
        }
        details
    };

    let mut in_script_worker_render_ms = 0.0f64;
    let mut in_script_render_wall_ms = 0.0f64;
    let t_exec = Instant::now();
    let deferred = catch_unwind(AssertUnwindSafe(|| {
        let engine = &mut *ctx.engine;
        let state = &mut *ctx.state;
        let overlay = &mut state
            .blood_scene
            .as_mut()
            .expect("blood scene state initialized above")
            .overlay;
        let renderer = &mut state.blood_renderer;
        let mut hook = |snap: Arc<ba_scene_graph::Snapshot>,
                        w: u32,
                        h: u32,
                        spp: u32,
                        dev: &str,
                        frame_denoise: bool|
         -> anyhow::Result<ba_ffi::RenderedFrame> {
            let t_hook = Instant::now();
            let frame = renderer.render_live_frame(snap, w, h, spp, dev, frame_denoise)?;
            in_script_worker_render_ms += frame.elapsed_ms;
            in_script_render_wall_ms += t_hook.elapsed().as_secs_f64() * 1000.0;
            Ok(ba_ffi::RenderedFrame {
                width: frame.width,
                height: frame.height,
                rgba8: frame.rgba8,
                linear: frame.linear,
                elapsed_ms: frame.elapsed_ms,
            })
        };
        engine.defer_edit_no_flush(|eng| {
            let mut bake_hook =
                move |engine: &mut NativeEngine, params: &Value| -> anyhow::Result<Value> {
                    let mut host = BloodBakeHost { gpu: gpu_enabled };
                    let mut hooks = GpuHooks::default();
                    let mut context = BakeContext {
                        engine: &mut *engine,
                        host: &mut host,
                        hooks: &mut hooks,
                    };
                    cycles_bake::handle(&mut context, params)
                        .map_err(|error| anyhow::Error::msg(error.message))
                };
            let mut export_hook =
                |engine: &mut NativeEngine, params: &Value| -> anyhow::Result<Value> {
                    let mut files = DirectFiles;
                    let mut context = AssetContext {
                        engine: &mut *engine,
                        files: &mut files,
                    };
                    crate::native_assets_ops::export::asset_export(&mut context, params)
                        .map_err(|error| anyhow::Error::msg(error.message))
                };
            let mut import_hook = |engine: &mut NativeEngine, path: &std::path::Path| {
                crate::native_assets_ops::import::objects(engine, path)
                    .map_err(|error| anyhow::Error::msg(error.message))
            };
            Ok(ba_ffi::with_host_context_full(
                cwd.clone(),
                Some(&mut hook),
                || {
                    ba_ffi::with_host_pipeline_ops(
                        Some(&mut bake_hook as &mut ba_ffi::HostBakeFn),
                        Some(&mut export_hook as &mut ba_ffi::HostExportFn),
                        Some(&mut import_hook as &mut ba_ffi::HostImportFn),
                        || {
                            ba_ffi::with_engine_scene_overlay(eng, overlay, |scene_handle| {
                                // Optional `--in` asset imports execute inside the checkpointed transaction.
                                for inp in inputs {
                                    let lower = inp.to_ascii_lowercase();
                                    let kind =
                                        if lower.ends_with(".glb") || lower.ends_with(".gltf") {
                                            1u32
                                        } else {
                                            0u32
                                        };
                                    let Ok(c_inp) = CString::new(inp.as_str()) else {
                                        return Err(CommandError::new(
                                            ErrorCode::ValidationError,
                                            "input path contains NUL",
                                        ));
                                    };
                                    let mut asset_id = 0u32;
                                    let st = unsafe {
                                        ba_ffi::ba_scene_import(
                                            scene_handle,
                                            c_inp.as_ptr(),
                                            kind,
                                            &mut asset_id,
                                        )
                                    };
                                    if st != BaStatus::Ok {
                                        let msg = ba_ffi::last_error_string();
                                        let (why, fix) = msg.split_once(" | fix: ").unwrap_or((
                                            &msg,
                                            "pass `--in` the path of an existing .blend, .glb or .gltf file",
                                        ));
                                        return Err(CommandError::new(
                                            ErrorCode::ValidationError,
                                            format!("--in '{inp}' was not imported: {why}"),
                                        )
                                        .with_hint(fix));
                                    }
                                }
                                ba_ffi::with_host_args(script_args, || {
                                    if let Some(preloaded) = take_preloaded_plugin(&plugin_path) {
                                        // SAFETY: caller of `with_preloaded_plugin` guarantees the
                                        // function pointers remain mapped and match the C ABI.
                                        unsafe { invoke_preloaded(preloaded, scene_handle) }
                                    } else {
                                        dlopen_and_invoke(&plugin_path, scene_handle)
                                    }
                                })
                            })
                        },
                    )
                },
            ))
        })
    }));
    let (attempt, ffi_edited) = match deferred {
        Ok(Ok(v)) => v,
        Ok(Err(err)) => {
            let restore_err = rollback(ctx);
            return Err(CommandError::new(
                ErrorCode::InternalError,
                format!("failed to stage Blood edits on NativeEngine: {err}"),
            )
            .with_details(rollback_details(restore_err)));
        }
        Err(payload) => {
            let restore_err = rollback(ctx);
            ctx.state.script_touch_epoch = ctx.state.script_touch_epoch.wrapping_add(1);
            let message = panic_payload_message(payload.as_ref());
            return Err(CommandError::new(
                ErrorCode::InternalError,
                format!("Blood script host panicked: {message}"),
            )
            .with_details(rollback_details(restore_err)));
        }
    };
    let dlopen_exec_ms =
        (t_exec.elapsed().as_secs_f64() * 1000.0 - in_script_render_wall_ms).max(0.0);

    let outcome = match attempt {
        Ok(o) => o,
        Err(mut err) => {
            let restore_err = rollback(ctx);
            err.details = Some(rollback_details(restore_err));
            return Err(err);
        }
    };

    if outcome.panicked || outcome.trapped != 0 || outcome.status != BaStatus::Ok as i32 {
        let restore_err = rollback(ctx);
        ctx.state.script_touch_epoch = ctx.state.script_touch_epoch.wrapping_add(1);
        let other_build = outcome.status == BA_HOTLOAD_OTHER_BUILD && !outcome.entry_invoked;
        let (msg, fix) = if outcome.trapped != 0 {
            describe_script_trap(&script, &outcome.trap_msg)
        } else if other_build {
            (outcome.ffi_error.clone(), None)
        } else {
            describe_script_failure(&script, outcome.site.as_ref(), &outcome.ffi_error)
        };
        let fix = match fix {
            Some(fix) if !inputs.is_empty() => Some(format!(
                "{fix}; pass `--in` again, a failed run also undoes its imports"
            )),
            fix => fix,
        };
        let mut details = rollback_details(restore_err);
        if other_build {
            // The CLI recompiles from source when it sees this pair.
            details["status"] = json!(outcome.status);
            details["entry_invoked"] = json!(false);
        }
        if outcome.trapped != 0 {
            details["trapped"] = json!(true);
        }
        if !outcome.stdout.is_empty() {
            details["stdout"] = json!(outcome.stdout);
        }
        let mut err = CommandError::new(ErrorCode::ScriptError, msg).with_details(details);
        if let Some(fix) = fix {
            err = err.with_hint(fix);
        }
        return Err(err);
    }

    if crate::handlers::jobs::is_cancelled() || crate::handlers::jobs::request_gone() {
        let restore_err = rollback(ctx);
        return Err(CommandError::new(
            ErrorCode::JobCancelled,
            "program.run cancelled before commit",
        )
        .with_details(rollback_details(restore_err)));
    }

    // Script succeeded: materialize the fluid/smoke overlay at the target frame before flushing
    // the single incremental evaluation pass preserving EvalCache.
    let post_frame = post_render
        .and_then(|p| p.get("views").or_else(|| p.get("still")))
        .and_then(|v| v.get("frame"))
        .and_then(Value::as_u64)
        .map(|f| f as u32);
    let materialize_frame = post_frame.unwrap_or_else(|| ctx.engine.frame().max(0) as u32);
    let mut materialized = false;
    if let Some(bs) = ctx.state.blood_scene.as_mut()
        && (bs.overlay.has_liquids() || bs.overlay.has_materialized_objects())
    {
        match ba_ffi::engine_materialize_overlay_classified(
            ctx.engine,
            &mut bs.overlay,
            materialize_frame,
        ) {
            Ok(changed) => materialized = changed,
            Err((kind, err)) => {
                let restore_err = rollback(ctx);
                let code = match kind {
                    ba_ffi::OverlayErrorKind::InvalidState => ErrorCode::InvalidState,
                    ba_ffi::OverlayErrorKind::Internal => ErrorCode::InternalError,
                };
                let error = CommandError::new(
                    code,
                    format!(
                        "failed to materialize Blood fluid overlay at frame {materialize_frame}: {err}"
                    ),
                )
                .with_details(rollback_details(restore_err));
                return Err(match kind {
                    ba_ffi::OverlayErrorKind::InvalidState => error.with_hint(
                        "Check that the fluid cache files are intact and that the requested frame is inside the cached sequence range.",
                    ),
                    ba_ffi::OverlayErrorKind::Internal => error,
                });
            }
        }
    }
    if let Some(bs) = ctx.state.blood_scene.as_mut()
        && (bs.overlay.has_snow() || bs.overlay.has_liquids())
    {
        match ba_ffi::engine_persist_sim_sources(ctx.engine, &mut bs.overlay) {
            Ok(changed) => materialized |= changed,
            Err(err) => {
                let restore_err = rollback(ctx);
                return Err(CommandError::new(
                    ErrorCode::InternalError,
                    format!("failed to persist Blood simulation sources: {err}"),
                )
                .with_details(rollback_details(restore_err)));
            }
        }
    }
    let edited = materialized
        || ffi_edited
        || ctx.engine.doc_generation() != start_doc_gen
        || ctx.engine.authored_rev() != start_authored_rev
        || ctx.engine.frame() != start_frame;
    let t_sync = Instant::now();
    if (edited || ctx.engine.is_dirty())
        && let Err(flush_err) = ctx.engine.flush_deferred()
    {
        let restore_err = rollback(ctx);
        return Err(CommandError::new(
            ErrorCode::InternalError,
            format!("failed to flush deferred Blood edits into NativeEngine: {flush_err}"),
        )
        .with_details(rollback_details(restore_err)));
    }
    if crate::handlers::jobs::is_cancelled() || crate::handlers::jobs::request_gone() {
        let restore_err = rollback(ctx);
        return Err(CommandError::new(
            ErrorCode::JobCancelled,
            "program.run cancelled before commit",
        )
        .with_details(rollback_details(restore_err)));
    }
    if edited {
        #[cfg(feature = "farm")]
        ctx.state.clear_remote_scene();
        ctx.state.dirty = true;
        ctx.state.producer_generation = ctx.state.producer_generation.wrapping_add(1);
        ctx.state.script_touch_epoch = ctx.state.script_touch_epoch.wrapping_add(1);
        // Stamp newly linked libraries and imported external files (e.g. from
        // `s.link_asset`, `s.import_asset`, or `--in`) at the load boundary,
        // matching `asset.load` / `asset.import` and `session.open`, so
        // rendering immediately in the same session (local, GPU worker, or
        // farm) succeeds without requiring save + reopen. Existing receipts
        // are preserved untouched so edits to an already-loaded master on disk
        // still fail closed; any scan error is stored in `inspection_error()`
        // to block the next render rather than authoring.
        let _ = ctx.state.inputs.imported(ctx.engine);
    }
    let sync_ms = t_sync.elapsed().as_secs_f64() * 1000.0;
    crate::set_dirty_override(Some(ctx.state.dirty));

    // Optional post-render steps (`--views`, `--render`, `--frames`) on the warm LiveRenderer!
    let mut artifacts = Map::new();
    let mut worker_render_ms = in_script_worker_render_ms;
    let mut post_render_ms = 0.0f64;
    if let Some(post) = post_render {
        let t_render = Instant::now();
        let preview_preset = match post.get("preset").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => match v.as_str() {
                Some("workbench") => Some(ba_core::preview_raster::Preset::Workbench),
                Some("wireframe") => Some(ba_core::preview_raster::Preset::Wireframe),
                _ => {
                    return Err(CommandError::new(
                        ErrorCode::ValidationError,
                        format!(
                            "invalid post_render.preset {v}; expected \"workbench\" or \"wireframe\""
                        ),
                    ));
                }
            },
        };
        let req_device = post.get("device").and_then(Value::as_str).unwrap_or("CPU");
        let resolved_device = if preview_preset.is_some() {
            let upper = req_device.trim().to_ascii_uppercase();
            match upper.as_str() {
                "" | "AUTO" => {
                    let gpu_allowed = ctx.engine.gpu_enabled()
                        || crate::render_executor::enabled()
                        || (!matches!(ctx.config.gpu, GpuMode::Off)
                            && super::gpu::state(false, true)["enabled"] == true);
                    if !gpu_allowed || std::env::var("BAKU_GPU").as_deref() == Ok("0") {
                        "CPU".to_owned()
                    } else {
                        "AUTO".to_owned()
                    }
                }
                "CPU" => "CPU".to_owned(),
                "GPU" | "OPTIX" | "METAL" | "CUDA" | "HIP" | "ONEAPI" => upper,
                _ => {
                    return Err(CommandError::new(
                        ErrorCode::ValidationError,
                        format!(
                            "invalid post_render.device '{req_device}'; expected AUTO, CPU, GPU, OPTIX, or METAL"
                        ),
                    ));
                }
            }
        } else {
            ba_ffi::normalize_render_device(req_device)
                .map_err(|m| CommandError::new(ErrorCode::ValidationError, m))?
        };
        let default_frame = ctx.engine.frame().max(0) as u32;
        let engine = &mut *ctx.engine;
        let state = &mut *ctx.state;
        let overlay = &mut state
            .blood_scene
            .as_mut()
            .expect("blood scene state initialized above")
            .overlay;
        let renderer = &mut state.blood_renderer;
        let mut worker_ms_acc = 0.0f64;
        let mut hook = |snap: Arc<ba_scene_graph::Snapshot>,
                        w: u32,
                        h: u32,
                        spp: u32,
                        dev: &str,
                        _frame_denoise: bool|
         -> anyhow::Result<ba_ffi::RenderedFrame> {
            let frame = renderer.render_live_frame_opts(snap, w, h, spp, dev, denoise, false)?;
            worker_ms_acc += frame.elapsed_ms;
            Ok(ba_ffi::RenderedFrame {
                width: frame.width,
                height: frame.height,
                rgba8: frame.rgba8,
                linear: frame.linear,
                elapsed_ms: frame.elapsed_ms,
            })
        };
        let mut run_post = || {
            ba_ffi::with_host_context_full(
                cwd.clone(),
                Some(&mut hook),
                || -> Result<(), CommandError> {
                    if let Some(views) = post.get("views").and_then(Value::as_object) {
                        let preset = views
                            .get("preset")
                            .and_then(Value::as_str)
                            .unwrap_or("four_angles");
                        let out_path = PathBuf::from(
                            views
                                .get("path")
                                .and_then(Value::as_str)
                                .unwrap_or("contact_sheet.png"),
                        );
                        let width =
                            views.get("width").and_then(Value::as_u64).unwrap_or(480) as u32;
                        let height =
                            views.get("height").and_then(Value::as_u64).unwrap_or(480) as u32;
                        let samples =
                            views.get("samples").and_then(Value::as_u64).unwrap_or(32) as u32;
                        let columns =
                            views.get("columns").and_then(Value::as_u64).unwrap_or(0) as u32;
                        let frame = views
                            .get("frame")
                            .and_then(Value::as_u64)
                            .map_or(default_frame, |f| f as u32);
                        let rulers = views
                            .get("rulers")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        let steps = views.get("steps").and_then(Value::as_u64).unwrap_or(12) as u32;
                        let targets: Vec<String> = views
                            .get("targets")
                            .and_then(Value::as_array)
                            .map(|arr| {
                                arr.iter()
                                    .filter_map(Value::as_str)
                                    .map(str::to_owned)
                                    .collect()
                            })
                            .unwrap_or_default();

                        ba_ffi::engine_render_views(
                            engine,
                            overlay,
                            preset,
                            width,
                            height,
                            samples,
                            columns,
                            &resolved_device,
                            frame,
                            rulers,
                            steps,
                            &targets,
                            &out_path,
                        )
                        .map_err(|m| CommandError::new(ErrorCode::BlenderError, m))?;

                        let stats = ba_imaging::compute_image_stats(&out_path).ok();
                        let (cw, ch) = stats
                            .as_ref()
                            .map_or((width * 2, height * 2), |s| (s.width, s.height));
                        let tiles = match preset {
                            "four_angles" => 4,
                            "six_angles" => 6,
                            "turntable" => steps,
                            _ => 4,
                        };
                        artifacts.insert(
                            "contact_sheet".into(),
                            json!({
                                "path": out_path,
                                "width": cw,
                                "height": ch,
                                "views": preset,
                                "rulers": rulers,
                                "frame": frame,
                                "tiles": tiles,
                                "spp": samples,
                                "device": resolved_device,
                                "denoise": denoise,
                                "is_blank": stats.as_ref().map(|s| s.is_blank),
                                "mean_luma": stats.as_ref().map(|s| s.mean_luma),
                                "clipped_pct": stats.as_ref().map(|s| s.clipped_pct),
                            }),
                        );
                        if stats.as_ref().is_some_and(|s| {
                            s.width > 0
                                && s.height > 0
                                && super::render::is_all_black_luma(
                                    f64::from(s.max_luma),
                                    f64::from(s.mean_luma),
                                )
                        }) && let Some(obj) = artifacts
                            .get_mut("contact_sheet")
                            .and_then(Value::as_object_mut)
                        {
                            obj.insert("warning".into(), json!(super::render::ALL_BLACK_WARNING));
                        }
                    } else if let Some(still) = post.get("still").and_then(Value::as_object) {
                        let out_path = PathBuf::from(
                            still
                                .get("path")
                                .and_then(Value::as_str)
                                .unwrap_or("render.png"),
                        );
                        let width =
                            still.get("width").and_then(Value::as_u64).unwrap_or(960) as u32;
                        let height =
                            still.get("height").and_then(Value::as_u64).unwrap_or(960) as u32;
                        let samples =
                            still.get("samples").and_then(Value::as_u64).unwrap_or(32) as u32;
                        let frame = still
                            .get("frame")
                            .and_then(Value::as_u64)
                            .map_or(default_frame, |f| f as u32);
                        let t_still = Instant::now();
                        ba_ffi::engine_render_still(
                            engine,
                            overlay,
                            width,
                            height,
                            samples,
                            &resolved_device,
                            frame,
                            &out_path,
                        )
                        .map_err(|m| CommandError::new(ErrorCode::BlenderError, m))?;
                        let still_ms =
                            (t_still.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
                        let stats = ba_imaging::compute_image_stats(&out_path).ok();
                        artifacts.insert(
                            "render".into(),
                            json!({
                                "path": out_path,
                                "width": width,
                                "height": height,
                                "samples": samples,
                                "frame": frame,
                                "device": resolved_device,
                                "denoise": denoise,
                                "render_ms": still_ms,
                                "is_blank": stats.as_ref().map(|s| s.is_blank),
                                "mean_luma": stats.as_ref().map(|s| s.mean_luma),
                                "clipped_pct": stats.as_ref().map(|s| s.clipped_pct),
                            }),
                        );
                        if stats.as_ref().is_some_and(|s| {
                            s.width > 0
                                && s.height > 0
                                && super::render::is_all_black_luma(
                                    f64::from(s.max_luma),
                                    f64::from(s.mean_luma),
                                )
                        }) && let Some(obj) =
                            artifacts.get_mut("render").and_then(Value::as_object_mut)
                        {
                            obj.insert("warning".into(), json!(super::render::ALL_BLACK_WARNING));
                        }
                    }

                    if let Some(seq) = post.get("sequence").and_then(Value::as_object) {
                        let out_dir = PathBuf::from(
                            seq.get("out_dir")
                                .and_then(Value::as_str)
                                .unwrap_or("frames"),
                        );
                        fs::create_dir_all(&out_dir).map_err(|e| {
                            CommandError::new(
                                ErrorCode::InternalError,
                                format!("creating '{}': {e}", out_dir.display()),
                            )
                        })?;
                        let frame_nums: Vec<u32> = if let Some(raw_list) = seq.get("frame_list") {
                            let Some(items) = raw_list.as_array() else {
                                return Err(CommandError::new(
                                    ErrorCode::ValidationError,
                                    "post_render.sequence.frame_list must be an array of non-negative frame numbers",
                                ));
                            };
                            let mut out = Vec::with_capacity(items.len());
                            for item in items {
                                let Some(n) = item.as_u64().and_then(|v| u32::try_from(v).ok())
                                else {
                                    return Err(CommandError::new(
                                        ErrorCode::ValidationError,
                                        format!(
                                            "post_render.sequence.frame_list entry {item} is not a non-negative u32 frame number"
                                        ),
                                    ));
                                };
                                out.push(n);
                            }
                            out
                        } else {
                            let count =
                                seq.get("frames").and_then(Value::as_u64).unwrap_or(1) as u32;
                            (1..=count).collect()
                        };
                        let width = seq.get("width").and_then(Value::as_u64).unwrap_or(960) as u32;
                        let height =
                            seq.get("height").and_then(Value::as_u64).unwrap_or(960) as u32;
                        let samples =
                            seq.get("samples").and_then(Value::as_u64).unwrap_or(32) as u32;
                        let mut files = Vec::with_capacity(frame_nums.len());
                        // A file is named after the scene frame it shows.
                        for &f in &frame_nums {
                            let fp = out_dir.join(format!("frame_{f:04}.png"));
                            ba_ffi::engine_render_still(
                                engine,
                                overlay,
                                width,
                                height,
                                samples,
                                &resolved_device,
                                f,
                                &fp,
                            )
                            .map_err(|m| CommandError::new(ErrorCode::BlenderError, m))?;
                            files.push(fp);
                        }
                        artifacts.insert(
                            "sequence".into(),
                            json!({
                                "out_dir": out_dir,
                                "frames": frame_nums.len(),
                                "files": files,
                            }),
                        );
                    }
                    Ok(())
                },
            )
        };
        if preview_preset.is_some() {
            ba_ffi::with_preview_preset(preview_preset, run_post)?;
        } else {
            run_post()?;
        }
        worker_render_ms += worker_ms_acc;
        post_render_ms = t_render.elapsed().as_secs_f64() * 1000.0;
        if let Some(bs) = ctx.state.blood_scene.as_mut()
            && (bs.overlay.has_snow() || bs.overlay.has_liquids())
        {
            let _ =
                ba_ffi::engine_persist_sim_sources(ctx.engine, &mut bs.overlay).map_err(|err| {
                    CommandError::new(
                        ErrorCode::InternalError,
                        format!("failed to flush Blood simulation caches after render: {err}"),
                    )
                })?;
        }
    }
    let render_ms = in_script_render_wall_ms + post_render_ms;
    let qa = if include_qa {
        ba_ffi::engine_qa_summary_with_overlay(
            ctx.engine,
            ctx.state.blood_scene.as_ref().map(|bs| &bs.overlay),
        )
    } else {
        Value::Null
    };
    let worker_pid = ctx.state.blood_renderer.worker_pid();
    let engine = &*ctx.engine;
    let warnings = ctx
        .state
        .blood_renderer
        .shader_limits
        .take_warnings(|| engine.material_names());
    let previews = collect_previews(&artifacts);
    let round2 = |v: f64| (v * 100.0).round() / 100.0;

    Ok(ProgramRunOutput {
        resolved,
        dlopen_exec_ms: round2(dlopen_exec_ms),
        sync_ms: round2(sync_ms),
        render_ms: round2(render_ms),
        worker_render_ms: round2(worker_render_ms),
        worker_pid,
        artifacts,
        previews,
        qa,
        stdout: outcome.stdout,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HandlerRegistry, SessionState};
    use ba_core::engine_abi::BaConfig;
    use crate::spec_abi::SpecRegistry;

    fn run_with(runtime: &Path, params: &Value) -> Result<Value, CommandError> {
        let mut engine = NativeEngine::new().expect("engine");
        let mut state = SessionState::new("blood-unit");
        let mut config = BaConfig::default();
        let specs = SpecRegistry::load_all();
        let names = HandlerRegistry::new().names();
        let mut ctx = CommandContext {
            engine: &mut engine,
            state: &mut state,
            config: &mut config,
            registry: &specs,
            registered_commands: &names,
        };
        handle_with_runtime(&mut ctx, params, Some(runtime))
    }

    #[test]
    fn validate_accepts_exactly_one_of_path_code_or_plugin() {
        assert!(validate(&json!({ "code": "use baku\npub fn run(s: baku.Scene) {}" })).is_ok());
        assert!(validate(&json!({ "path": "/tmp/scene.blood" })).is_ok());
        assert!(validate(&json!({ "plugin": "/tmp/a.so" })).is_ok());

        for bad in [
            json!({}),
            json!({ "code": "" }),
            json!({ "path": "   " }),
            json!({ "plugin": "   " }),
            json!({ "code": "x", "path": "/tmp/a.blood" }),
            json!({ "plugin": "/tmp/a.so", "code": "x" }),
            json!({ "plugin": "/tmp/a.so", "path": "/tmp/a.blood" }),
            json!({ "code": "x", "bogus": 1 }),
        ] {
            let err = validate(&bad).unwrap_err();
            assert_eq!(err.code, ErrorCode::ValidationError, "{bad}");
        }
    }

    #[test]
    fn external_plugin_outside_blood_cache_is_permission_denied() {
        let tmp = tempfile::tempdir().unwrap();
        let rt = tmp.path().join("rt");
        let cache = rt.join(BLOOD_CACHE_SUBDIR);
        fs::create_dir_all(&cache).unwrap();
        let outside = tmp.path().join(format!(
            "{}.{}",
            "a".repeat(64),
            std::env::consts::DLL_EXTENSION
        ));
        fs::write(&outside, b"not-a-dll").unwrap();
        let err = run_with(&rt, &json!({ "plugin": outside })).unwrap_err();
        assert_eq!(err.code, ErrorCode::ValidationError);
        assert!(err.message.contains("PERMISSION_DENIED"), "{}", err.message);
    }

    #[test]
    fn program_run_compiles_code_path_and_dir_with_cache_hit() {
        if crate::blood_compile::discover_blood().is_err() {
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let rt = tmp.path().join("rt");
        let src = "use baku\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let _ = s.box(\"UnitBox\", 1.0, 1.0, 1.0)?\n}\n";

        // 1. Inline code: miss then hit.
        let r1 = run_with(&rt, &json!({ "code": src, "include_qa": false })).unwrap();
        assert_eq!(r1["ok"], true);
        assert_eq!(r1["cache_hit"], false);
        let h1 = r1["artifact_hash"].as_str().unwrap().to_owned();
        assert_eq!(h1.len(), 64);
        assert!(Path::new(r1["plugin"].as_str().unwrap()).is_file());

        let r2 = run_with(&rt, &json!({ "code": src, "include_qa": false })).unwrap();
        assert_eq!(r2["cache_hit"], true);
        assert_eq!(r2["artifact_hash"].as_str(), Some(h1.as_str()));

        // 2. File path (shares exact same cache key as identical code with no sibling modules).
        let file_dir = tmp.path().join("single");
        fs::create_dir_all(&file_dir).unwrap();
        let script = file_dir.join("scene.blood");
        fs::write(&script, src).unwrap();
        let r3 = run_with(&rt, &json!({ "path": script, "include_qa": false })).unwrap();
        assert_eq!(r3["ok"], true);
        assert_eq!(r3["cache_hit"], true);
        assert_eq!(r3["artifact_hash"].as_str(), Some(h1.as_str()));

        // 3. Directory containing main.blood + sibling module.
        let pkg = tmp.path().join("pkg");
        fs::create_dir_all(&pkg).unwrap();
        fs::write(
            pkg.join("helper.blood"),
            "pub fn box_size() -> f32 { 2.0 }\n",
        )
        .unwrap();
        fs::write(
            pkg.join("main.blood"),
            "use baku\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let sz = box_size()\n    let _ = s.box(\"PkgBox\", sz, sz, sz)?\n}\n",
        )
        .unwrap();
        let r4 = run_with(&rt, &json!({ "path": pkg, "include_qa": false })).unwrap();
        assert_eq!(r4["ok"], true);
        assert_eq!(r4["cache_hit"], false);
        let r5 = run_with(&rt, &json!({ "path": pkg, "include_qa": false })).unwrap();
        assert_eq!(r5["cache_hit"], true);
        assert_eq!(r5["artifact_hash"], r4["artifact_hash"]);

        // 4. Compile error preserves BLOOD_COMPILE_ERROR in details.
        let err = run_with(
            &rt,
            &json!({ "code": "use baku\npub fn run(s: baku.Scene) { this_does_not_compile(" }),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::ScriptError);
        assert_eq!(
            err.details.as_ref().and_then(|d| d.get("blood_code")),
            Some(&json!(BLOOD_COMPILE_ERROR_CODE))
        );
    }

    #[test]
    fn program_run_surfaces_ba_error_said_and_keeps_status_only_compat() {
        if crate::blood_compile::discover_blood().is_err() {
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let rt = tmp.path().join("rt");

        // 1. BaError { status, said } with NO `needs { baku.Baku }` or `Stdio`!
        let src = "use baku\n\
            pub fn run(s: baku.Scene) fails { baku.BaError } {\n\
                let _ = s\n\
                fail baku.BaError { status: baku.BA_INVALID_ARGUMENT, said: \"there is no light \\\"sotf\\\"; there are: soft, editorial, dark\" }\n\
            }\n";
        let err = run_with(&rt, &json!({ "code": src, "include_qa": false }))
            .expect_err("BaError with said must fail");
        let expected = "there is no light \"sotf\"; there are: soft, editorial, dark";
        assert_eq!(err.code, ErrorCode::ScriptError);
        assert_eq!(err.message, format!("<inline>: {expected}"), "{err:?}");
        assert_eq!(err.details.expect("details")["rolled_back"], json!(true));

        // 2. Control characters (e.g. ESC/BEL) are stripped by ba_set_last_error.
        let ctrl_src = "use baku\n\
            pub fn run(s: baku.Scene) fails { baku.BaError } {\n\
                let _ = s\n\
                fail baku.BaError { status: baku.BA_INVALID_ARGUMENT, said: \"  bad\\x1b[31m\\x07value  \" }\n\
            }\n";
        let ctrl_err = run_with(&rt, &json!({ "code": ctrl_src, "include_qa": false }))
            .expect_err("BaError with control chars must fail");
        assert_eq!(ctrl_err.message, "<inline>: bad[31mvalue", "{ctrl_err:?}");

        // 3. Existing BaError { status } construction and catch pattern still compile.
        let compat_src = "use baku\n\
            fn boom() fails { baku.BaError } {\n\
                fail baku.BaError { status: baku.BA_INVALID_ARGUMENT }\n\
            }\n\
            pub fn run(s: baku.Scene) fails { baku.BaError } {\n\
                let _ = s\n\
                let code = try { boom()?; 0 } catch { baku.BaError { status } => status }\n\
                if code != baku.BA_INVALID_ARGUMENT {\n\
                    fail baku.BaError { status: baku.BA_ENGINE }\n\
                }\n\
            }\n";
        let ok = run_with(&rt, &json!({ "code": compat_src, "include_qa": false }))
            .expect("legacy BaError { status } script must compile and pass");
        assert_eq!(ok["ok"], true);
    }

    #[test]
    fn program_run_captures_blood_stdout_on_success_and_failure() {
        if crate::blood_compile::discover_blood().is_err() {
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let rt = tmp.path().join("rt");

        let src = "use baku\n\
            pub fn run(s: baku.Scene) needs { std.sys.Stdio } fails { baku.BaError } {\n\
                let _ = s\n\
                std.sys.Stdio.write_out(std.bytes.of_str(\"hello from blood\\n\")) ?? ()\n\
            }\n";
        let res = run_with(&rt, &json!({ "code": src, "include_qa": false }))
            .expect("stdout script must succeed");
        assert_eq!(res["ok"], true);
        assert_eq!(res["stdout"], "hello from blood\n");

        // Silent script omits `stdout`.
        let quiet = "use baku\npub fn run(s: baku.Scene) fails { baku.BaError } { let _ = s }\n";
        let qres = run_with(&rt, &json!({ "code": quiet, "include_qa": false }))
            .expect("quiet script must succeed");
        assert!(qres.get("stdout").is_none(), "got {qres}");

        // Stdout written before a failure is preserved in details.stdout.
        let fail_src = "use baku\n\
            pub fn run(s: baku.Scene) needs { std.sys.Stdio } fails { baku.BaError } {\n\
                let _ = s\n\
                std.sys.Stdio.write_out(std.bytes.of_str(\"before fail\\n\")) ?? ()\n\
                fail baku.BaError { status: baku.BA_INVALID_ARGUMENT, said: \"stopped\" }\n\
            }\n";
        let err = run_with(&rt, &json!({ "code": fail_src, "include_qa": false }))
            .expect_err("failing script must error");
        assert_eq!(
            err.details.as_ref().and_then(|d| d["stdout"].as_str()),
            Some("before fail\n")
        );
        assert_eq!(err.message, "<inline>: stopped");
    }

    #[test]
    fn failed_call_names_its_line_value_and_fix() {
        if crate::blood_compile::discover_blood().is_err() {
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let rt = tmp.path().join("rt");
        let failure = |body: &str| {
            let src = format!(
                "use baku\n\npub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{\n{body}\n}}\n"
            );
            run_with(&rt, &json!({ "code": src, "include_qa": false })).expect_err("must fail")
        };

        let bevel = failure(
            "    let body = s.box(\"Body\", 1.0, 1.0, 1.0)?\n    let _ = body.bevel(-0.02, 3)?",
        );
        assert!(bevel.message.starts_with("<inline>:5:"), "{bevel:?}");
        assert!(bevel.message.contains("'Body'"), "{bevel:?}");
        assert!(bevel.message.contains("-0.02"), "{bevel:?}");
        assert!(bevel.fix_hint.as_ref().is_some_and(|fix| fix.contains("above 0")), "{bevel:?}");

        let helper = failure(
            "    build(s)?\n}\n\nfn build(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let _ = s.box(\"Body\", 1.0, 1.0, 1.0)?\n    let _ = s.object(\"Bodyy\")?",
        );
        assert!(helper.message.starts_with("<inline>:9:"), "{helper:?}");
        assert!(helper.message.contains("(called from <inline>:4:"), "{helper:?}");
        assert!(helper.message.contains("\"Body\""), "{helper:?}");

        for error in [bevel, helper] {
            // `stdout` also holds what tests running beside this one print.
            let details = error.details.expect("details");
            let keys: Vec<_> = details.as_object().unwrap().keys().filter(|key| *key != "stdout").collect();
            assert_eq!(keys, ["rolled_back"], "{details}");
        }

        let trap = failure("    let list = [1.0f32]\n    assert list[s.box(\"B\", 1.0, 1.0, 1.0)?.id.to_u64() + 6] > 3.0");
        assert!(trap.message.starts_with("<inline>:5: a list was read past its end"), "{trap:?}");
        assert!(!trap.message.contains("trap") && trap.fix_hint.is_some(), "{trap:?}");
    }

    #[test]
    fn trap_text_names_the_file_line_and_reason() {
        let (message, fix) = describe_script_trap(
            "multi/main.blood",
            "trap: bounds_check in ba_script:ba_script.chair at ba_script/props.blood:4: index 7 out of bounds for len 2",
        );
        assert_eq!(
            message,
            "props.blood:4: a list was read past its end: index 7 out of bounds for len 2"
        );
        assert!(fix.unwrap().contains("len()"));
        assert_eq!(
            describe_script_trap("a.blood", "stack exhausted").0,
            "a.blood: stack exhausted"
        );
    }

    #[test]
    fn program_run_link_asset_renders_live_without_save_or_reopen() {
        if crate::blood_compile::discover_blood().is_err() {
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let rt = tmp.path().join("rt");
        let work = tmp.path().join("work");
        let assets = work.join("assets");
        let shots = work.join("shots");
        std::fs::create_dir_all(&assets).unwrap();
        std::fs::create_dir_all(&shots).unwrap();
        let master_path = assets.join("master.blend");

        // 1. Author master.blend with a parented Hero hierarchy.
        let master_src = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let blue = s.material("HeroBlue", baku.pbr(0.08, 0.25, 0.9, 0.0, 0.4))?
    let hero = s.box("Hero", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?.mat(blue)?
    let _ = s.box("HeroHead", 0.5, 0.5, 0.5)?.at(0.0, 0.0, 0.75)?.mat(blue)?.parent(hero)?
    s.save_blend_current("master.blend")?
}
"#;
        run_with(
            &rt,
            &json!({
                "code": master_src,
                "cwd": assets.to_str().unwrap(),
                "include_qa": false,
            }),
        )
        .expect("build master.blend");
        assert!(master_path.is_file());

        // 2. Open a fresh in-memory session (never saved or reopened!), link master.blend
        //    via a relative `../assets/master.blend` path, move the override, and render.
        let mut engine = NativeEngine::new().expect("engine");
        let mut state = SessionState::new("blood-link-live-render");
        let mut config = BaConfig::default();
        let specs = SpecRegistry::load_all();
        let reg = HandlerRegistry::new();
        let names = reg.names();

        let shot_src = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.2, 0.22, 0.26)?
    let parts = s.link_asset("../assets/master.blend", "Hero", true)?
    let _ = parts[0].at(0.4, 0.0, 0.5)?
    let _ = s.light(baku.sun(3.0, 0.05).at(2.0, -3.0, 4.0).look_at(0.4, 0.0, 0.6))?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "Main",
        camera: baku.camera(40.0).at(0.4, -4.0, 1.5).look_at(0.4, 0.0, 0.6),
    })?
}
"#;
        {
            let mut ctx = CommandContext {
                engine: &mut engine,
                state: &mut state,
                config: &mut config,
                registry: &specs,
                registered_commands: &names,
            };
            handle_with_runtime(
                &mut ctx,
                &json!({
                    "code": shot_src,
                    "cwd": shots.to_str().unwrap(),
                    "include_qa": false,
                }),
                Some(&rt),
            )
            .expect("link_asset in fresh session");
        }

        // Session is still strictly unsaved in memory.
        assert!(engine.file_path().is_empty(), "shot must remain unsaved");

        // Linked library receipt must be stamped and normalized (no `..` segment).
        let receipts = state.inputs.library_receipts();
        assert_eq!(
            receipts.len(),
            1,
            "expected 1 library receipt, got {receipts:?}"
        );
        assert!(
            receipts
                .get(&master_path)
                .and_then(Option::as_ref)
                .is_some(),
            "expected verified receipt for {}, got {receipts:?}",
            master_path.display()
        );
        state.inputs.verify_libraries().expect("verify_libraries");
        state.inputs.verify_render().expect("verify_render");

        // 3. Immediately dispatch `render.frame` in the SAME session (hits
        //    `render::dispatch` -> `refresh_libraries` -> `verify_libraries`).
        let out_png = shots.join("live.png");
        let render_res = reg.dispatch(
            "render.frame",
            &json!({
                "path": out_png.to_str().unwrap(),
                "preset": "workbench",
                "width": 128,
                "height": 96,
                "frame": 0,
            }),
            &mut engine,
            &mut state,
            &mut config,
            &specs,
        );
        assert!(
            render_res.is_ok(),
            "live render.frame after s.link_asset failed: {:?}",
            render_res.err()
        );
        assert!(engine.file_path().is_empty(), "shot must still be unsaved");
        let stats = ba_imaging::compute_image_stats(&out_png).expect("read rendered PNG");
        assert_eq!((stats.width, stats.height), (128, 96));
        assert!(
            !stats.is_blank && stats.mean_luma > 0.02,
            "blank render: {stats:?}"
        );

        // 4. Modifying master.blend on disk after linking must still fail closed
        //    (and a subsequent program.run must not silently re-bless the changed file).
        let mut bytes = std::fs::read(&master_path).unwrap();
        bytes.push(0);
        std::fs::write(&master_path, &bytes).unwrap();
        {
            let mut ctx = CommandContext {
                engine: &mut engine,
                state: &mut state,
                config: &mut config,
                registry: &specs,
                registered_commands: &names,
            };
            let noop = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } { s.sky(0.25, 0.25, 0.25)? }\n";
            handle_with_runtime(
                &mut ctx,
                &json!({ "code": noop, "cwd": shots.to_str().unwrap(), "include_qa": false }),
                Some(&rt),
            )
            .expect("subsequent edit");
        }
        let err = state
            .inputs
            .verify_libraries()
            .expect_err("modified master must fail closed");
        assert!(
            err.message.contains("linked library changed or missing"),
            "unexpected error: {}",
            err.message
        );
    }
}
