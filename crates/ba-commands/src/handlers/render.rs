//! Fast in-process render handlers (RS-11): configure, frame (scene or preview presets),
//! contact sheet, sequence.
//!
//! Design notes (measured on one 122-object example scene):
//! - Ranges and stepped contact sheets go through **one** `ba_render_anim` call per range
//!   (`RE_RenderAnim` builds the render depsgraph once instead of once per frame).
//! - `render.frame` preview presets: `workbench` (~20 ms), `eevee_fast` (`simplify_subdiv = 0`,
//!   ~283 ms) and `eevee_full` (scene settings, 100% fidelity). Preview modes never touch
//!   `use_shadows` / `use_raytracing`; toggling those on a warm EEVEE scene forces a ~3.3 s
//!   shader recompile.
//! - At 100% scale, stills and sheet tiles come straight from the render result. Only
//!   the fallback still path needs a TARGA_RAW round trip.
//! - Sequences preserve Blender's writer and all its metadata. Eligible frame lists
//!   pipeline compression of the private staging files with subsequent frames.

mod bloom;
mod compositor_io;
mod denoise;
use compositor_io::CpuCompositor;
mod isolate;
pub mod metal_watchdog;
mod pipeline;
pub(super) mod views;
pub mod window;
use super::render_console::{self, run_captured};
use crate::{CommandContext, HandlerRegistry};
use ba_blend::scene::ObjectType;
use ba_core::cycles_live::{self, LiveConfig};
use ba_core::dom::render::RenderOutput;
use ba_core::dom::{Checkpoint, Kind, NativeEngine, ShimError};
use ba_core::preview_raster;
use ba_imaging::sequence::{frame_from_file_name, wildcard_match};
use ba_protocol::{CommandError, ErrorCode};
use serde_json::{Value, json};
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};
use views::{View, ViewCamera};

// Farm integration (render.sequence and render.contact_sheet): the unit primitive and the lane
// that renders this actor's slices. Only compiled with the feature; it does nothing unless the
// session turns `config.farm` on and a client is installed.
#[cfg(feature = "farm")]
pub(crate) mod farm;
#[cfg(feature = "farm")]
pub use farm::{FarmFrameFormat, farm_unit_format, render_farm_unit};

// --------------------------------------------------------------------------- //
// Constants
// --------------------------------------------------------------------------- //

/// `ba_render_frame` / `ba_render_frames` write PNG (and override the scene image format) when
/// this is >= 0. `-1` keeps the format configured through RNA, which we use for TARGA_RAW.
const PNG_COMPRESSION: i32 = 15;
const TGA_FORMAT: &str = "TARGA_RAW";

// Blender's own RNA ranges, so ba never refuses a value Blender accepts.
/// RenderSettings.resolution_x / resolution_y.
const RES_MIN: i32 = 4;
const RES_MAX: i32 = 65536;
/// RenderSettings.resolution_percentage.
const PERCENTAGE_MAX: i32 = 32767;
/// RenderSettings.fps.
const FPS_MAX: i32 = 32767;
/// Blender's MAXFRAME (scene frame_start / frame_end / frame_step).
const MAX_FRAME: i32 = 1_048_574;
/// Cycles' sample limit (1 << 24); EEVEE accepts at least as many.
const SAMPLES_MAX: i32 = 16_777_216;

const ALLOWED_ENGINES: &[&str] = &["BLENDER_EEVEE", "BLENDER_WORKBENCH", "CYCLES"];
/// render.frame's formats: PNG and JPEG are read back for stats and the preview; OPEN_EXR keeps
/// linear float data, its stats and preview come from the render result it was written from.
const ALLOWED_FORMATS: &[&str] = &["PNG", "JPEG", "OPEN_EXR", "OPEN_EXR_MULTILAYER"];
const PREVIEW_MODES: &[&str] = &["workbench", "wireframe", "eevee_fast", "eevee_full"];
/// Render-call simplify_subdiv that turns Simplify off for the call (eevee_full); -1 keeps the
/// scene's own Simplify settings and >= 0 turns it on at that subdivision level.
pub(crate) const SIMPLIFY_OFF: i32 = -2;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

// --------------------------------------------------------------------------- //
// Errors
// --------------------------------------------------------------------------- //

fn map_err(e: ShimError) -> CommandError {
    crate::handlers::session::map_shim_err(e)
}

fn err_hint(e: ShimError, hint: impl Into<String>) -> CommandError {
    map_err(e).with_hint(hint)
}

fn invalid(message: impl Into<String>, hint: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message).with_hint(hint)
}

fn io_err(message: impl Into<String>, hint: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::InternalError, message).with_hint(hint)
}

/// A render that ended because its command was cancelled (job.cancel, its client gone, session
/// shutdown): never retried another way.
fn cancelled_render() -> CommandError {
    CommandError::new(ErrorCode::JobCancelled, "The render was cancelled")
}

/// Append the engine's current lowering warnings (including cache and Python script
/// warnings), keeping each distinct message once.
fn extend_engine_warnings(engine: &NativeEngine, warnings: &mut Vec<String>) {
    for warning in engine.warnings() {
        if !warnings.iter().any(|seen| seen == warning) {
            warnings.push(warning.clone());
        }
    }
    for warning in crate::native_core_ops::session::open::scene_python_script_warnings(engine) {
        if !warnings.iter().any(|seen| seen == &warning) {
            warnings.push(warning);
        }
    }
}

/// Report materials the last Cycles render found over an upstream shader limit.
fn note_shader_limits(eng: &NativeEngine) {
    render_console::note_warnings(&eng.take_shader_limit_warnings());
}

/// The worker or shim returns the device message, "Error: ...\n", or
/// `LiveRenderer`'s "live Cycles worker: ..." prefix. Do not match substrings:
/// a second report may be a permanent error.
fn cold_metal_kernel(message: &str) -> bool {
    let line = message.trim();
    let line = line.strip_prefix("live Cycles worker: ").unwrap_or(line);
    let line = line.strip_prefix("Error: ").unwrap_or(line);
    line.strip_prefix("Metal kernel ")
        .and_then(|s| s.strip_suffix(" was not compiled for this scene"))
        .is_some_and(|name| {
            !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        })
}

/// Retry inside the current render lane, before publishing any output. The
/// second attempt is final, even if the device reports another cold kernel.
pub fn retry_cold_metal<T>(
    metal: bool,
    mut render: impl FnMut() -> Result<T, CommandError>,
) -> Result<T, CommandError> {
    match render() {
        Err(e)
            if metal
                && e.code == ErrorCode::BlenderError
                && cold_metal_kernel(&e.message)
                && !super::jobs::is_cancelled() =>
        {
            eprintln!(
                "[baku] {}; retrying Cycles Metal render once",
                e.message.trim()
            );
            render()
        }
        result => result,
    }
}

fn local_metal(eng: &NativeEngine, engine: Option<&str>) -> bool {
    if !cfg!(target_os = "macos") || !eng.gpu_enabled() {
        return false;
    }
    let state = cycles_device_state(eng);
    state.compute_type == "METAL"
        && state.scene_device == "GPU"
        && state.devices_enabled > 0
        && engine.map_or_else(
            || rna_str(eng, "scene.render.engine").as_deref() == Some("CYCLES"),
            |e| e == "CYCLES",
        )
}

/// Map a render failure, adding an actionable hint for the common "no camera" case.
fn render_err(e: ShimError) -> CommandError {
    if super::jobs::is_cancelled() {
        return cancelled_render();
    }
    let no_camera = e.to_string().to_lowercase().contains("no active camera");
    let mut err = map_err(e);
    if no_camera {
        err = err.with_hint(
            "The scene has no active camera. Open a .blend with a scene camera or configure \
             one first (camera.fit), then render again.",
        );
    }
    err
}

/// How to opt in to the GPU, for errors raised by a GPU-free (`gpu = false`) daemon.
pub const GPU_OPT_IN_HINT: &str = "This session runs GPU-free (session.info gpu.reason says why) and \
     never takes VRAM. Restart it with the GPU when the card is free: BAKU_GPU=1 ba --session \
     <name> daemon restart (ba-daemon --gpu when launching the daemon directly). GPU-free \
     sessions can still render with Cycles on the CPU (engine CYCLES).";

/// The GPU-free refusal of `ensure_render_device` for `cmd`, its hint led by the per-call
/// retry that renders in this session without changing the scene's engine.
fn with_gpu_free_retry(err: CommandError, cmd: &str) -> CommandError {
    if err.code != ErrorCode::InvalidState || err.fix_hint.as_deref() != Some(GPU_OPT_IN_HINT) {
        return err;
    }
    let retry = if cmd == "render.frame" {
        "Retry this call with {\"engine\": \"CYCLES\"} and no preview preset: it renders on the \
         CPU in this session and leaves the scene's engine as it is."
    } else {
        "This command has no GPU-free override; render.frame {\"frame\": <n>, \"engine\": \"CYCLES\"} \
         renders a still on the CPU in this session and leaves the scene's engine as it is \
         "
    };
    err.with_hint(format!("{retry} Or: {GPU_OPT_IN_HINT}"))
}

/// Gate in front of every `ba_render_*` / `render_result_pixels` call: a GPU-free process
/// never opens a GPU device.
///
/// EEVEE needs Vulkan, which the shim would otherwise bring up lazily (and keep for the
/// daemon's lifetime), so it fails fast with `INVALID_STATE`. Workbench previews render on
/// the CPU unless the caller explicitly asked for a GPU preview device. Cycles renders run on
/// the CPU because the process has no compute device type, whatever `scene.cycles.device`
/// says; ba never writes the scene's value.
///
/// It is also where a render takes its GPU slot (see `super::gpu`), held while it renders.
/// A render that does not use the card takes none and waits for none: that is decided here,
/// from [`cycles_uses_gpu`], and said once through `gpu::skip_slot`.
fn missing_cycles_worker_error(detail: &str) -> CommandError {
    let exe = cycles_live::executable_name();
    CommandError::new(
        ErrorCode::InvalidState,
        format!(
            "{detail}. Set BA_CYCLES_WORKER (or BA_CORE_CYCLES_WORKER / BA_CCL_WORKER) or \
             install it at <prefix>/lib/cycles/{exe}."
        ),
    )
    .with_hint(format!(
        "Export BA_CYCLES_WORKER=/path/to/{exe} or place it under <prefix>/lib/cycles/{exe}."
    ))
}

fn discover_cycles_worker() -> Result<PathBuf, CommandError> {
    let path = cycles_live::discover_binary(Path::new(""))
        .map_err(|e| missing_cycles_worker_error(&e.to_string()))?;
    if !path.is_file() {
        return Err(missing_cycles_worker_error(&format!(
            "ba-cycles-worker not found at '{}'",
            path.display()
        )));
    }
    Ok(path)
}

fn ensure_render_device(eng: &NativeEngine, engine: Option<&str>) -> Result<(), CommandError> {
    admit_render(eng, engine)?;
    crate::phases::start();
    Ok(())
}

fn admit_render(eng: &NativeEngine, engine: Option<&str>) -> Result<(), CommandError> {
    let effective = engine
        .map(str::to_string)
        .or_else(|| rna_str(eng, "scene.render.engine"))
        .unwrap_or_default();
    let daemon_gpu_free = !eng.gpu_enabled()
        && !crate::render_executor::enabled()
        && super::gpu::has_daemon_session();
    if effective == "BLENDER_WORKBENCH"
        && (!daemon_gpu_free || PREVIEW_DEVICE.get() != Some(preview_raster::Device::Gpu))
    {
        if !super::gpu::cpu_renders_queue() {
            super::gpu::skip_slot();
        }
        return super::gpu::acquire();
    }
    if eng.gpu_enabled() {
        if cycles_uses_gpu(eng) {
            super::gpu::wait_for_kernels()?;
        } else if !super::gpu::cpu_renders_queue() {
            super::gpu::skip_slot();
        }
        return super::gpu::acquire();
    }
    if effective == "CYCLES"
        || effective.is_empty()
        || (effective == "BLENDER_EEVEE" && !daemon_gpu_free)
    {
        if !super::gpu::cpu_renders_queue() {
            super::gpu::skip_slot();
        }
        return super::gpu::acquire();
    }
    Err(CommandError::new(
        ErrorCode::InvalidState,
        format!(
            "{} renders need the GPU, but this daemon was started without GPU init (gpu = false)",
            effective.as_str()
        ),
    )
    .with_hint(GPU_OPT_IN_HINT))
}

// --------------------------------------------------------------------------- //
// Parameter helpers
// --------------------------------------------------------------------------- //

pub(crate) fn get_i32(params: &Value, key: &str) -> Result<Option<i32>, CommandError> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_i64()
            .and_then(|n| i32::try_from(n).ok())
            .map(Some)
            .ok_or_else(|| {
                invalid(
                    format!("Parameter '{}' must be an integer in the i32 range", key),
                    format!(
                        "Pass '{}' as a JSON integer, e.g. {{\"{}\": 24}}.",
                        key, key
                    ),
                )
            }),
    }
}

#[allow(dead_code)]
fn get_f64(params: &Value, key: &str) -> Result<Option<f64>, CommandError> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_f64().map(Some).ok_or_else(|| {
            invalid(
                format!("Parameter '{}' must be a number", key),
                format!(
                    "Pass '{}' as a JSON number, e.g. {{\"{}\": 1.0}}.",
                    key, key
                ),
            )
        }),
    }
}

pub(crate) fn get_bool(params: &Value, key: &str) -> Result<Option<bool>, CommandError> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_bool().map(Some).ok_or_else(|| {
            invalid(
                format!("Parameter '{}' must be a boolean", key),
                format!("Pass '{}' as true or false.", key),
            )
        }),
    }
}

/// Read the output file path ('path', like session.save and the result's path).
fn get_out_param(params: &Value) -> Result<Option<&str>, CommandError> {
    get_str(params, "path")
}

pub(crate) fn get_str<'a>(params: &'a Value, key: &str) -> Result<Option<&'a str>, CommandError> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_str().map(Some).ok_or_else(|| {
            invalid(
                format!("Parameter '{}' must be a string", key),
                format!("Pass '{}' as a JSON string.", key),
            )
        }),
    }
}

fn check_range(name: &str, value: i32, min: i32, max: i32) -> Result<i32, CommandError> {
    if value < min || value > max {
        return Err(invalid(
            format!(
                "Parameter '{}' must be between {} and {}, got {}",
                name, min, max, value
            ),
            format!("Use a value in the inclusive range {}..={}.", min, max),
        ));
    }
    Ok(value)
}

#[allow(dead_code)]
fn check_frange(name: &str, value: f64, min: f64, max: f64) -> Result<f64, CommandError> {
    if !value.is_finite() || value < min || value > max {
        return Err(invalid(
            format!(
                "Parameter '{}' must be between {} and {}, got {}",
                name, min, max, value
            ),
            format!(
                "Use a finite value in the inclusive range {}..={}.",
                min, max
            ),
        ));
    }
    Ok(value)
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn ms_since(start: Instant) -> f64 {
    round2(start.elapsed().as_secs_f64() * 1000.0)
}

// --------------------------------------------------------------------------- //
// Frame timing (first frame vs steady frames)
// --------------------------------------------------------------------------- //

thread_local! {
    /// Write timestamps of the frames of the multi-frame render running on this thread.
    static FRAME_MARKS: RefCell<Vec<Instant>> = const { RefCell::new(Vec::new()) };
    /// Frame numbers whose native write callback completed during the running sequence chunk.
    static COMPLETED_FRAMES: RefCell<Vec<i32>> = const { RefCell::new(Vec::new()) };
}

/// Cycles device last activated by config.set or render.frame (a preference, not saved in the .blend;
/// later calls inherit it).
static LAST_CYCLES_DEVICE: Mutex<Option<(String, Option<String>)>> = Mutex::new(None);

pub fn last_cycles_device() -> Option<String> {
    Some(LAST_CYCLES_DEVICE.lock().ok()?.as_ref()?.0.clone())
}

/// Why this session's Cycles compute device is the CPU, when it is.
pub fn cycles_device_reason() -> Option<String> {
    LAST_CYCLES_DEVICE.lock().ok()?.as_ref()?.1.clone()
}

static KERNELS_READY: AtomicBool = AtomicBool::new(false);

/// One stderr notice for a cold Cycles Metal kernel compile on this device.
pub const METAL_KERNEL_COMPILE_NOTICE: &str =
    "[baku] Compiling Cycles Metal kernels (first render on this device; cached afterwards)...";

/// Whether a console line is Cycles' first-load kernel compilation status.
pub fn is_metal_kernel_compile_status(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    lower.contains("render kernels loaded") && lower.contains("may take a few minutes")
}

/// Process-local gate so the cold-compile notice is printed once across proactive checks and
/// reactive console/worker-log scans.
#[derive(Debug, Default)]
pub struct MetalKernelNotice {
    emitted: AtomicBool,
}

impl MetalKernelNotice {
    pub const fn new() -> Self {
        Self {
            emitted: AtomicBool::new(false),
        }
    }

    /// Return the notice text only for the first observed compile status line.
    pub fn observe(&self, text: &str) -> Option<&'static str> {
        if !is_metal_kernel_compile_status(text) {
            return None;
        }
        if self.emitted.swap(true, Ordering::AcqRel) {
            None
        } else {
            Some(METAL_KERNEL_COMPILE_NOTICE)
        }
    }

    /// Return the notice text only when the first cold-kernel condition triggers it.
    pub fn trigger(&self) -> Option<&'static str> {
        if self.emitted.swap(true, Ordering::AcqRel) {
            None
        } else {
            Some(METAL_KERNEL_COMPILE_NOTICE)
        }
    }

    pub fn is_emitted(&self) -> bool {
        self.emitted.load(Ordering::Acquire)
    }
}

static METAL_KERNEL_NOTICE: MetalKernelNotice = MetalKernelNotice::new();

/// Print the cold-compile notice once for a matching Cycles status line.
pub fn note_metal_kernel_compile_text(text: &str) -> bool {
    match METAL_KERNEL_NOTICE.observe(text) {
        Some(notice) => {
            eprintln!("{notice}");
            true
        }
        None => false,
    }
}

/// Print the cold-compile notice once for a proactively detected cold Metal cache.
pub fn trigger_metal_kernel_compile_notice() -> bool {
    match METAL_KERNEL_NOTICE.trigger() {
        Some(notice) => {
            eprintln!("{notice}");
            true
        }
        None => false,
    }
}

/// The cache home Cycles uses for its kernel archives (XDG_CACHE_HOME, else Baku's configured
/// cache dir, else ~/.cache).
pub fn cycles_metal_cache_home() -> PathBuf {
    if let Some(value) = std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(value);
    }
    if let Some(value) = std::env::var_os("BAKU_CACHE_DIR").filter(|v| !v.is_empty()) {
        return ba_protocol::platform::expand_home(&value.to_string_lossy());
    }
    if let Some(home) = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .filter(|v| !v.is_empty())
    {
        return PathBuf::from(home).join(".cache");
    }
    ba_protocol::platform::runtime_dir().join("shader-cache")
}

/// Whether `cache_home` (XDG_CACHE_HOME) already contains a compiled Metal `PSO_GENERIC`
/// kernel archive under `cycles/kernels`.
pub fn metal_kernels_compiled_in(cache_home: &Path) -> bool {
    let kernels = cache_home.join("cycles").join("kernels");
    let mut stack = vec![kernels];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            if !kind.is_dir() {
                continue;
            }
            let path = entry.path();
            if entry.file_name() == "PSO_GENERIC" {
                if let Ok(inner) = std::fs::read_dir(&path)
                    && inner
                        .flatten()
                        .any(|file| file.file_type().is_ok_and(|kind| kind.is_file()))
                {
                    return true;
                }
            } else {
                stack.push(path);
            }
        }
    }
    false
}

fn maybe_note_cold_metal_kernels(eng: &NativeEngine, engine: Option<&str>) {
    if !cfg!(target_os = "macos")
        || KERNELS_READY.load(Ordering::Acquire)
        || !local_metal(eng, engine)
        || metal_kernels_compiled_in(&cycles_metal_cache_home())
    {
        return;
    }
    trigger_metal_kernel_compile_notice();
}

/// The render worker's kernel warm-up state: "none", "compiling", "ready" or "failed".
pub fn cycles_kernels_state() -> &'static str {
    if KERNELS_READY.load(Ordering::Acquire) {
        "ready"
    } else {
        "none"
    }
}

fn record_cycles_device(device: &str, why_cpu: Option<String>) {
    if let Ok(mut last) = LAST_CYCLES_DEVICE.lock() {
        *last = Some((device.to_string(), why_cpu));
    }
}

pub(crate) fn clear_last_cycles_device() {
    if let Ok(mut last) = LAST_CYCLES_DEVICE.lock() {
        *last = None;
    }
}

/// The devices a request tries, in order. In a GPU session `AUTO` walks
/// [`ba_protocol::CYCLES_AUTO_ORDER`] and any other name is the only candidate; a GPU-free
/// session resolves every request to CPU without probing (enumerating a GPU backend opens the
/// GPU, and the Cycles add-on's preference is METAL on Apple silicon).
fn device_candidates(device: &str, gpu: bool) -> Vec<String> {
    match (device, gpu) {
        ("AUTO", true) => ba_protocol::CYCLES_AUTO_ORDER
            .iter()
            .map(|d| d.to_string())
            .collect(),
        (other, true) => vec![other.to_string()],
        (_, false) => vec!["CPU".to_string()],
    }
}

/// First candidate `set` accepts, with the shim's device report and the refusals before it.
fn first_usable_device(
    candidates: &[String],
    set: &mut dyn FnMut(&str) -> Result<String, ShimError>,
) -> Result<(String, String, Vec<String>), ShimError> {
    let mut refused = Vec::new();
    let mut last_err = None;
    for candidate in candidates {
        match set(candidate) {
            Ok(raw) => return Ok((candidate.clone(), raw, refused)),
            Err(e) => {
                refused.push(format!("{candidate}: {e}"));
                last_err = Some(e);
            }
        }
    }
    Err(last_err.expect("at least one Cycles device candidate"))
}

/// Activate a Cycles device and return the backend that was activated with the shim's device
/// report. `AUTO` tries [`ba_protocol::CYCLES_AUTO_ORDER`] (GPU backends first) and settles on
/// the first one with a usable device; a GPU-free engine resolves AUTO to CPU without probing.
fn probe_cycles_device(device: &str, gpu: bool) -> Result<String, ShimError> {
    if device == "CPU" {
        return Ok(json!({
            "compute_device_type": "NONE",
            "scene_device": "CPU",
            "gpu_devices_enabled": 0,
        })
        .to_string());
    }
    if !gpu {
        return Err(ShimError::invalid(
            "GPU rendering is disabled for this session",
        ));
    }
    let supported = match device {
        "METAL" => cfg!(target_os = "macos"),
        "OPTIX" | "CUDA" | "HIP" => cfg!(not(target_os = "macos")),
        other => {
            return Err(ShimError::value(format!(
                "Unknown Cycles compute device '{other}'"
            )));
        }
    };
    if !supported {
        return Err(ShimError::unsupported(format!(
            "No Cycles {device} GPU devices available on this platform"
        )));
    }
    Ok(json!({
        "compute_device_type": device,
        "scene_device": "GPU",
        "gpu_devices_enabled": 1,
    })
    .to_string())
}

pub fn activate_cycles_device(
    eng: &mut NativeEngine,
    device: &str,
) -> Result<(String, String), ShimError> {
    let upper = device.to_uppercase();
    let candidates = device_candidates(&upper, eng.gpu_enabled());
    let gpu = eng.gpu_enabled();
    let (chosen, raw, refused) =
        first_usable_device(&candidates, &mut |d| probe_cycles_device(d, gpu))?;
    let why_cpu = (chosen == "CPU" && !refused.is_empty())
        .then(|| format!("no usable Cycles compute device ({})", refused.join("; ")));
    record_cycles_device(&chosen, why_cpu);
    Ok((chosen, raw))
}

pub fn init_cycles_device(eng: &mut NativeEngine, config: &ba_protocol::BaConfig) {
    if !eng.gpu_enabled() {
        let _ = activate_cycles_device(eng, "CPU");
        return;
    }
    if let Err(e) = activate_cycles_device(eng, &config.cycles_device) {
        record_cycles_device(
            "CPU",
            Some(format!(
                "Cycles device '{}' (config.cycles_device) is not usable here: {e}",
                config.cycles_device
            )),
        );
    }
}

pub fn init_scene_device(
    engine: &mut NativeEngine,
    config: &ba_protocol::BaConfig,
) -> Result<(), CommandError> {
    let local_gpu = engine.gpu_enabled() && last_cycles_device().is_some_and(|s| s != "CPU");
    if local_gpu
        || (cfg!(target_os = "macos")
            && crate::render_executor::enabled()
            && matches!(config.cycles_device.as_str(), "AUTO" | "METAL"))
    {
        engine
            .rna_set_str("scene.cycles.device", "GPU")
            .map_err(map_err)?;
    }
    Ok(())
}

pub fn enabled_cycles_devices() -> Result<Value, CommandError> {
    let active = last_cycles_device().unwrap_or_else(|| "CPU".into());
    if active == "CPU" || active == "NONE" {
        Ok(json!({"compute_device_type": "NONE", "devices": []}))
    } else {
        Ok(json!({
            "compute_device_type": active,
            "devices": [format!("{active}_0")],
        }))
    }
}

/// Resolve the stable backend label for [`renderer_identity`].
///
/// `NativeEngine::gpu_info_json` intentionally reports `"lazy"` before the
/// first `LiveRenderer` starts (and the previous worker's device until a new
/// one replaces it). Never hash that transient sentinel into a frame-reuse key.
fn resolve_identity_backend(
    gpu_enabled: bool,
    last_device: Option<&str>,
    reported_backend: Option<&str>,
) -> String {
    if !gpu_enabled {
        return "NONE".to_owned();
    }
    if let Some(chosen) = last_device {
        return if chosen == "CPU" || chosen == "NONE" {
            "CPU".to_owned()
        } else {
            chosen.to_owned()
        };
    }
    match reported_backend {
        Some(b) if !b.is_empty() && b != "lazy" => b.to_owned(),
        _ => "CPU".to_owned(),
    }
}

pub fn renderer_identity(eng: &NativeEngine) -> Result<Value, String> {
    let info: Value = serde_json::from_str(&eng.gpu_info_json().map_err(|e| e.to_string())?)
        .map_err(|e| format!("GPU info: {e}"))?;
    let last = last_cycles_device();
    let backend =
        resolve_identity_backend(eng.gpu_enabled(), last.as_deref(), info["backend"].as_str());
    Ok(json!({
        "gpu": [backend, info["vendor"], info["renderer"], info["version"]],
        "cycles": enabled_cycles_devices().map_err(|e| e.message)?,
        "driver": ba_supervisor::driver::gpu_identity()?,
    }))
}

struct CyclesDeviceState {
    compute_type: String,
    scene_device: String,
    devices_enabled: i64,
}

fn cycles_device_state(eng: &NativeEngine) -> CyclesDeviceState {
    let scene_device = rna_str(eng, "scene.cycles.device").unwrap_or_else(|| "CPU".into());
    let chosen = if eng.gpu_enabled() {
        last_cycles_device().unwrap_or_else(|| "CPU".into())
    } else {
        "CPU".into()
    };
    let (compute_type, devices_enabled) = if chosen == "CPU" || chosen == "NONE" {
        ("NONE".into(), 0)
    } else {
        (chosen, 1)
    };
    CyclesDeviceState {
        compute_type,
        scene_device,
        devices_enabled,
    }
}

pub(crate) fn cycles_uses_gpu(eng: &NativeEngine) -> bool {
    if !eng.gpu_enabled() {
        return false;
    }
    let state = cycles_device_state(eng);
    state.compute_type != "NONE" && state.scene_device == "GPU" && state.devices_enabled > 0
}

fn ensure_cycles_default_device(
    ctx: &mut CommandContext<'_>,
    engine: Option<&str>,
) -> Result<(), CommandError> {
    if !ctx.engine.gpu_enabled() || last_cycles_device().is_some() {
        return Ok(());
    }
    let effective = engine
        .map(str::to_string)
        .or_else(|| rna_str(ctx.engine, "scene.render.engine"));
    if effective.as_deref() != Some("CYCLES") {
        return Ok(());
    }
    if cycles_device_state(ctx.engine).compute_type != "NONE" {
        return Ok(());
    }
    let device = ctx.config.cycles_device.to_uppercase();
    activate_cycles_device(ctx.engine, &device)
        .map(|_| ())
        .map_err(|e| {
            err_hint(
                e,
                format!(
                    "The configured Cycles device {device} (config cycles_device) is not usable                      here. Set config.cycles_device to AUTO or CPU."
                ),
            )
        })
}

/// Engines that already rendered once in this daemon process.
static RENDERED_ENGINES: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());

/// After a render, name the GPU module in the `gpu` block instead of leaving it "lazy": a
/// render has brought it up, so reading it costs nothing. "lazy" then means what it says, that
/// nothing has initialised it yet.
fn note_gpu_backend(eng: &NativeEngine) {
    if !eng.gpu_enabled() || super::gpu::info_known() {
        return;
    }
    if let Ok(raw) = eng.gpu_info_json()
        && let Ok(info) = serde_json::from_str::<Value>(&raw)
    {
        super::gpu::remember_info(&info);
    }
}

/// Record that `engine` rendered; true when it is the first render with it in this process
/// (its time then includes one-off EEVEE shader compilation / Cycles kernel loading).
fn note_engine_render(engine: &str) -> bool {
    RENDERED_ENGINES
        .lock()
        .map(|mut seen| seen.insert(engine.to_string()))
        .unwrap_or(false)
}

thread_local! {
    /// The frames written before the running render call and the whole range's total, set
    /// while a render is split into several calls (render.sequence's chunks): Blender counts
    /// the frames of the call it is in, which would report a chunk's progress as the job's.
    static PROGRESS_SPAN: std::cell::Cell<(i32, i32)> = const { std::cell::Cell::new((0, 0)) };
}

/// Reports whole-range progress while it lives, and restores the previous span after it.
struct ProgressSpan(Option<(i32, i32)>);

impl ProgressSpan {
    /// A range rendered in several calls: `total` frames, none written yet.
    fn of(total: i32) -> Self {
        let previous = PROGRESS_SPAN.replace((0, total));
        Self(Some(previous))
    }

    /// Count a finished call's frames, so the next one continues the range.
    fn advance(&self, done: i32) -> i32 {
        let (written, total) = PROGRESS_SPAN.get();
        let complete = (written + done).min(total);
        PROGRESS_SPAN.set((complete, total));
        complete
    }
}

impl Drop for ProgressSpan {
    fn drop(&mut self) {
        if let Some(previous) = self.0.take() {
            PROGRESS_SPAN.set(previous);
        }
    }
}

/// Progress callback for every multi-frame render: timestamps each written frame, then
/// forwards it to the active job (progress events / cancellation) when there is one, counting
/// the whole range when this render is one call of several.
fn on_timed_frame(frame: i32, frames_done: i32, total_frames: i32, progress: f32) {
    FRAME_MARKS.with(|m| m.borrow_mut().push(Instant::now()));
    COMPLETED_FRAMES.with(|f| f.borrow_mut().push(frame));
    if denoise::replayed(frames_done) {
        if super::jobs::is_cancelled() {
            super::jobs::render_cancel_if_ready();
        }
        return;
    }
    let (frames_done, total_frames, progress) = match PROGRESS_SPAN.get() {
        (written, total) if total > 0 => {
            let done = (written + frames_done).min(total);
            (done, total, done as f32 / total as f32)
        }
        _ => (frames_done, total_frames, progress),
    };
    super::jobs::render_frame_done(frame, frames_done, total_frames, progress);
}

/// Per-frame wall times from the render call start and each frame's write callback. The
/// first interval also holds render setup (depsgraph sync, shader compilation).
fn frame_intervals(start: Instant, marks: &[Instant]) -> Vec<f64> {
    let mut prev = start;
    marks
        .iter()
        .map(|&t| {
            let ms = t.saturating_duration_since(prev).as_secs_f64() * 1000.0;
            prev = t;
            ms
        })
        .collect()
}

/// First-frame vs steady-frame split of one or more render calls (one interval list each).
#[derive(Debug, Clone, Copy, PartialEq)]
struct FrameTiming {
    /// First frame of the first call, including setup and shader compilation.
    first_frame_ms: f64,
    /// Mean of the frames that were not first in their call; None with a single frame.
    steady_frame_ms: Option<f64>,
    /// first_frame_ms - steady_frame_ms (>= 0): one-off warm-up cost of the first frame.
    warmup_ms: Option<f64>,
}

fn frame_timing(calls: &[Vec<f64>]) -> Option<FrameTiming> {
    let first_frame_ms = *calls.iter().find(|c| !c.is_empty())?.first()?;
    let steady: Vec<f64> = calls
        .iter()
        .flat_map(|c| c.iter().skip(1).copied())
        .collect();
    let steady_frame_ms =
        (!steady.is_empty()).then(|| steady.iter().sum::<f64>() / steady.len() as f64);
    Some(FrameTiming {
        first_frame_ms,
        steady_frame_ms,
        warmup_ms: steady_frame_ms.map(|s| (first_frame_ms - s).max(0.0)),
    })
}

fn timing_fields(timing: Option<FrameTiming>) -> (Value, Value, Value) {
    match timing {
        None => (Value::Null, Value::Null, Value::Null),
        Some(t) => (
            json!(round2(t.first_frame_ms)),
            t.steady_frame_ms.map_or(Value::Null, |v| json!(round2(v))),
            t.warmup_ms.map_or(Value::Null, |v| json!(round2(v))),
        ),
    }
}

// --------------------------------------------------------------------------- //
// RNA helpers (all state access goes through the C ABI, no Python)
// --------------------------------------------------------------------------- //

pub(crate) fn rna_i32(eng: &NativeEngine, path: &str) -> Option<i32> {
    eng.rna_get_json(path)
        .ok()
        .and_then(|s| serde_json::from_str::<i64>(&s).ok())
        .and_then(|v| i32::try_from(v).ok())
}

pub(crate) fn rna_f64(eng: &NativeEngine, path: &str) -> Option<f64> {
    eng.rna_get_json(path)
        .ok()
        .and_then(|s| serde_json::from_str::<f64>(&s).ok())
}

pub(crate) fn rna_bool(eng: &NativeEngine, path: &str) -> Option<bool> {
    eng.rna_get_json(path)
        .ok()
        .and_then(|s| serde_json::from_str::<bool>(&s).ok())
}

pub(crate) fn rna_str(eng: &NativeEngine, path: &str) -> Option<String> {
    eng.rna_get_json(path)
        .ok()
        .and_then(|s| serde_json::from_str::<String>(&s).ok())
}

fn object_type(eng: &NativeEngine, name: &str) -> Option<&'static str> {
    let handle = eng.find(Kind::Object, name).ok()?;
    let value = eng.value(handle).ok()?;
    Some(ObjectType::from_raw(value.int("type") as i16).as_str())
}

pub(crate) fn set_format(eng: &mut NativeEngine, format: &str) -> Result<(), CommandError> {
    if !ALLOWED_FORMATS.contains(&format) && format != TGA_FORMAT {
        return Err(invalid(
            format!("Unsupported file_format '{format}'"),
            format!("Use one of: {}.", ALLOWED_FORMATS.join(", ")),
        ));
    }
    eng.rna_set_str("scene.render.image_settings.file_format", format)
        .map_err(map_err)
}

fn set_use_file_extension(eng: &mut NativeEngine, enabled: bool) -> Result<(), CommandError> {
    eng.rna_set_bool("scene.render.use_file_extension", enabled)
        .map_err(map_err)
}

fn current_frame(eng: &NativeEngine) -> i32 {
    eng.frame()
}

pub(crate) fn frame_range(
    eng: &NativeEngine,
    op: crate::render_executor::Operation,
    params: &Value,
) -> Option<(i32, i32)> {
    use crate::render_executor::Operation;
    let int = |k| {
        params
            .get(k)
            .and_then(Value::as_i64)
            .and_then(|v| i32::try_from(v).ok())
    };
    match op {
        Operation::Frame => Some((int("frame").unwrap_or_else(|| current_frame(eng)), 1)),
        Operation::Sequence => Some((
            int("frame_start").or_else(|| rna_i32(eng, "scene.frame_start"))?,
            int("frame_step")
                .or_else(|| rna_i32(eng, "scene.frame_step"))
                .unwrap_or(1)
                .max(1),
        )),
        _ => None,
    }
}

fn film_transparent(eng: &NativeEngine) -> bool {
    rna_bool(eng, "scene.render.film_transparent").unwrap_or(false)
}

thread_local! {
    static WIREFRAME_MODE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static PREVIEW_BEAUTY_EXR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static PREVIEW_DEVICE: std::cell::Cell<Option<preview_raster::Device>> = const { std::cell::Cell::new(None) };
    static LAST_PREVIEW_BACKEND: std::cell::Cell<Option<preview_raster::Backend>> = const { std::cell::Cell::new(None) };
    static DENOISE_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static CAMERA_OVERRIDE_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static LAST_DISPLAY_RGBA: RefCell<Option<(Vec<u8>, u32, u32)>> = const { RefCell::new(None) };
}

struct WireframeGuard(bool);
impl WireframeGuard {
    fn apply(enabled: bool) -> Self {
        Self(WIREFRAME_MODE.replace(enabled))
    }
}
impl Drop for WireframeGuard {
    fn drop(&mut self) {
        WIREFRAME_MODE.set(self.0);
    }
}

struct PreviewBeautyExrGuard(bool);
impl PreviewBeautyExrGuard {
    fn apply(enabled: bool) -> Self {
        Self(PREVIEW_BEAUTY_EXR.replace(enabled))
    }
}
impl Drop for PreviewBeautyExrGuard {
    fn drop(&mut self) {
        PREVIEW_BEAUTY_EXR.set(self.0);
    }
}

struct PreviewDeviceGuard(Option<preview_raster::Device>);
impl PreviewDeviceGuard {
    fn apply(device: Option<preview_raster::Device>) -> Self {
        Self(PREVIEW_DEVICE.replace(device))
    }
}
impl Drop for PreviewDeviceGuard {
    fn drop(&mut self) {
        PREVIEW_DEVICE.set(self.0);
    }
}

struct DenoiseParamGuard(Option<bool>);
impl DenoiseParamGuard {
    fn apply(value: Option<bool>) -> Self {
        Self(DENOISE_OVERRIDE.replace(value))
    }
}
impl Drop for DenoiseParamGuard {
    fn drop(&mut self) {
        DENOISE_OVERRIDE.set(self.0);
    }
}

struct SceneFormatGuard {
    checkpoint: Option<Checkpoint>,
}
impl SceneFormatGuard {
    fn capture(eng: &NativeEngine) -> Self {
        Self {
            checkpoint: Some(eng.checkpoint()),
        }
    }
    fn restore(mut self, eng: &mut NativeEngine) {
        if let Some(cp) = self.checkpoint.take() {
            let _ = eng.restore(&cp);
        }
    }
}

struct FilmOverride {
    checkpoint: Option<Checkpoint>,
}
impl FilmOverride {
    fn apply(eng: &mut NativeEngine, params: &Value) -> Result<Self, CommandError> {
        let checkpoint = match get_bool(params, "film_transparent")? {
            Some(v) if v != film_transparent(eng) => {
                let cp = eng.checkpoint();
                eng.rna_set_bool("scene.render.film_transparent", v)
                    .map_err(|e| err_hint(e, "Could not change film_transparent."))?;
                Some(cp)
            }
            _ => None,
        };
        Ok(Self { checkpoint })
    }
    fn restore(mut self, eng: &mut NativeEngine) {
        if let Some(cp) = self.checkpoint.take() {
            let _ = eng.restore(&cp);
        }
    }
}

struct CameraOverride {
    checkpoint: Option<Checkpoint>,
    active: bool,
}
impl CameraOverride {
    fn apply(eng: &mut NativeEngine, params: &Value) -> Result<Option<Self>, CommandError> {
        let Some(camera) = get_str(params, "camera")? else {
            return Ok(None);
        };
        let hint = "Pass a camera object in 'camera' (scene.inspect lists objects), or omit it to                     render through the scene camera.";
        match object_type(eng, camera) {
            Some("CAMERA") => {}
            Some(kind) => {
                return Err(invalid(
                    format!("Object '{camera}' is a {kind}, not a camera"),
                    hint,
                ));
            }
            None => {
                return Err(CommandError::new(
                    ErrorCode::NotFound,
                    format!("Camera '{camera}' not found"),
                )
                .with_hint(hint)
                .with_details(json!({"camera": camera})));
            }
        }
        Self::through(eng, camera).map(Some)
    }

    fn through(eng: &mut NativeEngine, camera: &str) -> Result<Self, CommandError> {
        let checkpoint = eng.checkpoint();
        set_camera_pointer(eng, "scene.camera", Some(camera))?;
        CAMERA_OVERRIDE_DEPTH.set(CAMERA_OVERRIDE_DEPTH.get().saturating_add(1));
        Ok(Self {
            checkpoint: Some(checkpoint),
            active: true,
        })
    }

    fn release(&mut self) {
        if self.active {
            self.active = false;
            CAMERA_OVERRIDE_DEPTH.set(CAMERA_OVERRIDE_DEPTH.get().saturating_sub(1));
        }
    }

    fn restore(mut self, eng: &mut NativeEngine) {
        self.release();
        if let Some(cp) = self.checkpoint.take() {
            let _ = eng.restore(&cp);
        }
    }
}

impl Drop for CameraOverride {
    fn drop(&mut self) {
        self.release();
    }
}

struct DeviceOverride {
    previous: Option<String>,
    previous_reason: Option<String>,
    previous_gpu: Option<bool>,
    scene_checkpoint: Option<Checkpoint>,
    _preview_device: Option<PreviewDeviceGuard>,
    active: bool,
}
impl DeviceOverride {
    fn apply(
        ctx: &mut CommandContext<'_>,
        params: &Value,
        engine: Option<&str>,
        engine_source: &str,
    ) -> Result<Option<Self>, CommandError> {
        let effective = engine
            .map(str::to_string)
            .or_else(|| rna_str(ctx.engine, "scene.render.engine"))
            .unwrap_or_default();
        let requested = get_str(params, "device")?.map(str::to_uppercase);
        if requested.as_deref().is_none_or(|r| r == "AUTO") {
            // On a lazy-GPU session (`engine.gpu_enabled() == false` while the
            // daemon permits GPU), enable GPU for the duration of a workbench /
            // wireframe render so `Device::Auto` uses `wgpu` instead of
            // silently dropping to CPU.
            if effective == "BLENDER_WORKBENCH"
                && !ctx.engine.gpu_enabled()
                && std::env::var("BAKU_GPU").as_deref() != Ok("0")
                && (crate::render_executor::enabled()
                    || (!matches!(ctx.config.gpu, ba_protocol::GpuMode::Off)
                        && super::gpu::state(false, true)["enabled"] == true))
            {
                ctx.engine.set_gpu_enabled(true);
                return Ok(Some(Self {
                    previous: None,
                    previous_reason: None,
                    previous_gpu: Some(false),
                    scene_checkpoint: None,
                    _preview_device: Some(PreviewDeviceGuard::apply(Some(
                        preview_raster::Device::Auto,
                    ))),
                    active: false,
                }));
            }
            return Ok(None);
        }
        let requested = requested.expect("checked above");
        if !matches!(requested.as_str(), "CPU" | "GPU" | "OPTIX" | "METAL") {
            return Err(invalid(
                format!("Unknown device '{requested}'"),
                "Use AUTO (the scene's device), CPU, GPU, OPTIX, or METAL.",
            ));
        }
        if effective == "BLENDER_WORKBENCH" {
            let preview_dev = match requested.as_str() {
                "CPU" => preview_raster::Device::Cpu,
                _ => preview_raster::Device::Gpu,
            };
            let mut previous_gpu = None;
            if preview_dev == preview_raster::Device::Cpu {
                super::gpu::skip_slot();
            } else if !ctx.engine.gpu_enabled() {
                let lazy_gpu_allowed = crate::render_executor::enabled()
                    || (!matches!(ctx.config.gpu, ba_protocol::GpuMode::Off)
                        && super::gpu::state(false, true)["enabled"] == true);
                if !lazy_gpu_allowed {
                    return Err(CommandError::new(
                        ErrorCode::InvalidState,
                        format!(
                            "device {requested} needs the GPU, but this daemon was started without GPU init (gpu = false)"
                        ),
                    )
                    .with_hint(GPU_OPT_IN_HINT));
                }
                previous_gpu = Some(false);
                ctx.engine.set_gpu_enabled(true);
            }
            return Ok(Some(Self {
                previous: None,
                previous_reason: None,
                previous_gpu,
                scene_checkpoint: None,
                _preview_device: Some(PreviewDeviceGuard::apply(Some(preview_dev))),
                active: false,
            }));
        }
        if effective != "CYCLES" && effective != "BLENDER_EEVEE" {
            return Err(invalid(
                format!(
                    "device {requested} applies to Cycles renders, but this call renders with {} ({engine_source})",
                    if effective.is_empty() {
                        "another engine"
                    } else {
                        effective.as_str()
                    }
                ),
                "Drop device (or pass AUTO), or render with Cycles.",
            ));
        }
        let mut guard = Self {
            previous: last_cycles_device(),
            previous_reason: cycles_device_reason(),
            previous_gpu: None,
            scene_checkpoint: None,
            _preview_device: None,
            active: false,
        };
        if requested == "CPU" {
            activate_cycles_device(ctx.engine, "CPU")
                .map_err(|e| err_hint(e, "Could not pin Cycles to the CPU for this render."))?;
            guard.active = true;
            super::gpu::skip_slot();
        } else {
            if !ctx.engine.gpu_enabled() {
                let lazy_gpu_allowed = crate::render_executor::enabled()
                    || (!matches!(ctx.config.gpu, ba_protocol::GpuMode::Off)
                        && super::gpu::state(false, true)["enabled"] == true);
                if !lazy_gpu_allowed {
                    return Err(CommandError::new(
                        ErrorCode::InvalidState,
                        format!(
                            "device {requested} needs the GPU, but this daemon was started without GPU init (gpu = false)"
                        ),
                    )
                    .with_hint(GPU_OPT_IN_HINT));
                }
                guard.previous_gpu = Some(false);
                ctx.engine.set_gpu_enabled(true);
            }
            let activated = if requested == "GPU" {
                activate_cycles_gpu_device(ctx.engine).map(|_| ())
            } else {
                activate_cycles_device(ctx.engine, &requested)
                    .map(|_| ())
                    .map_err(|e| {
                        CommandError::new(
                            ErrorCode::InvalidState,
                            format!(
                                "device {requested}: no usable Cycles {requested} device here ({e})"
                            ),
                        )
                        .with_hint("Render with device GPU, AUTO, or CPU.")
                    })
            };
            if let Err(err) = activated {
                if let Some(prev_gpu) = guard.previous_gpu.take() {
                    ctx.engine.set_gpu_enabled(prev_gpu);
                }
                return Err(err);
            }
            guard.active = true;
            if rna_str(ctx.engine, "scene.cycles.device").as_deref() != Some("GPU") {
                guard.scene_checkpoint = Some(ctx.engine.checkpoint());
                if let Err(e) = ctx.engine.rna_set_str("scene.cycles.device", "GPU") {
                    if let Some(prev_gpu) = guard.previous_gpu.take() {
                        ctx.engine.set_gpu_enabled(prev_gpu);
                    }
                    return Err(err_hint(e, "Could not have this render use the GPU."));
                }
            }
        }
        Ok(Some(guard))
    }

    fn restore_global(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        match self.previous.take() {
            Some(device) => record_cycles_device(&device, self.previous_reason.take()),
            None => clear_last_cycles_device(),
        }
    }

    fn restore(mut self, eng: &mut NativeEngine) {
        self.restore_global();
        if let Some(cp) = self.scene_checkpoint.take() {
            let _ = eng.restore(&cp);
        }
        if let Some(prev_gpu) = self.previous_gpu.take() {
            eng.set_gpu_enabled(prev_gpu);
        }
    }
}

impl Drop for DeviceOverride {
    fn drop(&mut self) {
        self.restore_global();
    }
}

/// Test-only probe exercising `DeviceOverride::apply` and `restore` in-process.
/// Returns `(gpu_enabled_during, cycles_device_during, gpu_enabled_after)`.
#[cfg(feature = "test-hooks")]
pub fn test_device_override_probe(
    ctx: &mut CommandContext<'_>,
    device: &str,
    engine: Option<&str>,
) -> Result<(bool, Option<String>, bool), CommandError> {
    let guard = DeviceOverride::apply(ctx, &json!({ "device": device }), engine, "test")?;
    let during_gpu = ctx.engine.gpu_enabled();
    let during_dev = rna_str(ctx.engine, "scene.cycles.device");
    if let Some(g) = guard {
        g.restore(ctx.engine);
    }
    Ok((during_gpu, during_dev, ctx.engine.gpu_enabled()))
}

/// Test-only wrapper around `preflight_requested_device`.
#[cfg(all(feature = "test-hooks", feature = "farm"))]
pub fn test_preflight_requested_device(device: &str) -> Result<String, CommandError> {
    preflight_requested_device(&json!({ "device": device }))
}

/// Test-only wrapper around `bin_device_str`.
#[cfg(feature = "test-hooks")]
pub fn test_bin_device_str(tag: u8) -> Result<&'static str, CommandError> {
    bin_device_str(tag)
}

fn activate_cycles_gpu_device(eng: &mut NativeEngine) -> Result<String, CommandError> {
    let mut last = None;
    for candidate in ba_protocol::CYCLES_AUTO_ORDER
        .iter()
        .filter(|device| **device != "CPU")
    {
        match activate_cycles_device(eng, candidate) {
            Ok((device, _)) => return Ok(device),
            Err(e) => last = Some(e),
        }
    }
    let detail = last.map(|e| e.to_string()).unwrap_or_default();
    Err(CommandError::new(
        ErrorCode::InvalidState,
        format!("device GPU: no usable Cycles GPU device here ({detail})"),
    )
    .with_hint(
        "Render with device CPU or AUTO. config.cycles_device (session.info gpu.cycles_device)          names the compute device this machine has.",
    ))
}

fn first_scene_camera(eng: &NativeEngine) -> Result<Option<String>, CommandError> {
    let mut names = Vec::new();
    for handle in eng.items(Kind::Object) {
        let Ok(v) = eng.value(handle) else { continue };
        if matches!(
            ObjectType::from_raw(v.int("type") as i16),
            ObjectType::Camera
        ) {
            names.push(v.id_name().to_owned());
        }
    }
    Ok(names.into_iter().min())
}

fn normalize_engine(raw: &str) -> &str {
    match raw {
        "EEVEE" => "BLENDER_EEVEE",
        other => other,
    }
}

fn frame_engine(requested: Option<&str>, fallback: bool) -> Option<&str> {
    match requested {
        Some(raw) => Some(normalize_engine(raw)),
        None if fallback => Some("CYCLES"),
        engine => engine,
    }
}

#[test]
fn explicit_engines_never_fall_back() {
    for eevee in ["EEVEE", "BLENDER_EEVEE"] {
        assert_eq!(frame_engine(Some(eevee), true), Some("BLENDER_EEVEE"));
    }
    assert_eq!(frame_engine(None, true), Some("CYCLES"));
    assert_eq!(frame_engine(None, false), None);
}

/// The camera a render at `frame` goes through and where it comes from: the `camera` override,
/// the camera-bound marker active at that frame, or scene.camera (null, null without any).
fn camera_used(
    eng: &NativeEngine,
    params: &Value,
    frame: i32,
) -> Result<(Option<String>, Option<&'static str>), CommandError> {
    if let Some(camera) = get_str(params, "camera")? {
        return Ok((Some(camera.to_string()), Some("override")));
    }
    let (shots, _) = crate::shots::scene_shots(eng, frame, frame);
    Ok(match shots.into_iter().next() {
        Some(shot) => (Some(shot.camera), Some("marker")),
        None => {
            let camera = rna_str(eng, "scene.camera");
            let source = camera.is_some().then_some("scene");
            (camera, source)
        }
    })
}

fn set_camera_pointer(
    eng: &mut NativeEngine,
    path: &str,
    camera: Option<&str>,
) -> Result<(), CommandError> {
    let value = camera.map_or(Value::Null, |c| Value::String(c.to_string()));
    eng.rna_set_any_json(path, &value.to_string())
        .map(|_| ())
        .map_err(map_err)
}

// --------------------------------------------------------------------------- //
// Raw render calls through the C ABI
// --------------------------------------------------------------------------- //

type FrameCb = fn(i32, i32, i32, f32);

#[derive(Default, Clone, Copy, Debug)]
struct RenderResult {
    render_ms: f64,
}

#[derive(Default, Clone, Copy, Debug)]
struct AnimResult {
    frame_start: i32,
    frame_end: i32,
    frames_rendered: i32,
}

const CYCLES_RENDER_TIMEOUT: Duration = Duration::MAX;

fn effective_cycles_backend(eng: &NativeEngine) -> String {
    if cycles_uses_gpu(eng) {
        let ct = cycles_device_state(eng).compute_type;
        if ct != "NONE" {
            return ct;
        }
    }
    "CPU".to_owned()
}

/// Build the active scene's full OCIO `DisplayView` (display device, view
/// transform, look, exposure, gamma, white balance, and curve mapping).
fn scene_display_view(eng: &NativeEngine) -> (ba_imaging::view::DisplayView, bool) {
    let cs = eng.scene_color_settings();
    let mut view = ba_imaging::view::DisplayView::with_display(
        &cs.display,
        &cs.view,
        &cs.look,
        cs.exposure,
        cs.gamma,
    )
    .or_else(|_| ba_imaging::view::DisplayView::new("AgX", "None", cs.exposure, cs.gamma))
    .expect("built-in AgX DisplayView");
    let mut wb_active = false;
    if cs.use_white_balance {
        let neutral = (cs.white_balance_temperature - 6500.0).abs() < 1e-3
            && (cs.white_balance_tint - 10.0).abs() < 1e-3;
        if !neutral {
            view = view.with_white_balance(cs.white_balance_temperature, cs.white_balance_tint);
            wb_active = true;
        }
    }
    if cs.use_curve_mapping
        && let Some(bytes) = cs.view_curves_baview01.as_deref()
        && let Ok(curves) = ba_imaging::view::ViewCurves::from_baview01(bytes)
    {
        view = view.with_curves(curves);
    }
    (view, wb_active)
}

fn effective_denoise(eng: &NativeEngine) -> bool {
    if let Some(v) = DENOISE_OVERRIDE.get() {
        return v;
    }
    if let Ok(scene) = eng.active_scene()
        && let Ok(Some(val)) = eng.scene_cycles_setting(scene, "use_denoising")
    {
        return val
            .as_bool()
            .unwrap_or_else(|| val.as_i64().unwrap_or(0) != 0);
    }
    // Stock Blender 5.3 defaults Cycles `use_denoising` to true when unset.
    true
}

fn scene_requests_optix_denoiser(eng: &NativeEngine) -> bool {
    let Ok(scene) = eng.active_scene() else {
        return false;
    };
    if let Ok(Some(raw)) = eng.scene_cycles_setting(scene, "denoiser")
        && (raw.as_i64() == Some(2) || raw.as_str() == Some("OPTIX"))
    {
        return true;
    }
    eng.get_json(scene, "cycles.denoiser")
        .ok()
        .and_then(|v| v.as_str().map(|s| s == "OPTIX"))
        .unwrap_or(false)
}

fn scale_dims(eng: &NativeEngine, width: i32, height: i32, percentage: i32) -> (u32, u32) {
    let rw = if width > 0 {
        width
    } else {
        rna_i32(eng, "scene.render.resolution_x").unwrap_or(1920)
    };
    let rh = if height > 0 {
        height
    } else {
        rna_i32(eng, "scene.render.resolution_y").unwrap_or(1080)
    };
    let pct = if percentage > 0 {
        percentage
    } else {
        rna_i32(eng, "scene.render.resolution_percentage").unwrap_or(100)
    };
    let w = (i64::from(rw) * i64::from(pct) / 100).max(1) as u32;
    let h = (i64::from(rh) * i64::from(pct) / 100).max(1) as u32;
    (w, h)
}

#[allow(clippy::too_many_arguments)]
fn native_render_one(
    eng: &mut NativeEngine,
    engine: Option<&str>,
    frame: Option<i32>,
    width: i32,
    height: i32,
    percentage: i32,
    samples: i32,
    device_override: Option<&str>,
) -> Result<RenderOutput, CommandError> {
    native_render_one_with(
        eng,
        engine,
        frame,
        width,
        height,
        percentage,
        samples,
        -1,
        device_override,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn native_render_one_with(
    eng: &mut NativeEngine,
    engine: Option<&str>,
    frame: Option<i32>,
    width: i32,
    height: i32,
    percentage: i32,
    samples: i32,
    simplify_subdiv: i32,
    device_override: Option<&str>,
    restore_frame: bool,
) -> Result<RenderOutput, CommandError> {
    if super::jobs::is_cancelled() {
        return Err(cancelled_render());
    }
    let effective = engine
        .map(str::to_string)
        .or_else(|| rna_str(eng, "scene.render.engine"))
        .unwrap_or_else(|| "CYCLES".into());
    maybe_note_cold_metal_kernels(eng, engine);
    let (w, h) = scale_dims(eng, width, height, percentage);
    let crop_rect = if rna_bool(eng, "scene.render.use_crop_to_border") == Some(true)
        && let Some(bounds) = window::border(eng)
    {
        let rect = window::render_window([w, h], bounds).map_err(|e| {
            CommandError::new(
                ErrorCode::InvalidState,
                format!("Invalid cropped render border: {e}"),
            )
            .with_hint(
                "Set scene.render.border_min_x/min_y/max_x/max_y to a non-empty sub-rectangle within [0, 1], or disable use_crop_to_border.",
            )
        })?;
        (rect != [0, 0, w, h]).then_some(rect)
    } else {
        None
    };
    let target_frame = frame.unwrap_or_else(|| eng.frame());
    let changed_frame = eng.frame() != target_frame;
    let shot_camera = if CAMERA_OVERRIDE_DEPTH.get() == 0 {
        crate::shots::scene_shots(eng, target_frame, target_frame)
            .0
            .into_iter()
            .next()
            .map(|s| s.camera)
            .filter(|cam| rna_str(eng, "scene.camera").as_deref() != Some(cam.as_str()))
    } else {
        None
    };
    let needs_cp =
        restore_frame && (changed_frame || simplify_subdiv != -1 || shot_camera.is_some());
    let frame_cp = needs_cp.then(|| eng.checkpoint());
    // Batch frame seek, simplify override, shot camera switch, and any deferred
    // GPU denoise override into a single evaluation pass at `target_frame`.
    let setup_result: Result<(), CommandError> = (|| {
        eng.defer_edit_no_flush(|eng| {
            if changed_frame {
                eng.frame_set(target_frame)?;
            }
            if simplify_subdiv != -1 {
                let scene = eng.active_scene()?;
                if simplify_subdiv >= 0 {
                    eng.set_bool(scene, "render.use_simplify", true)?;
                    eng.set_i32(scene, "render.simplify_subdivision_render", simplify_subdiv)?;
                } else {
                    eng.set_bool(scene, "render.use_simplify", false)?;
                }
            }
            Ok(())
        })
        .map_err(render_err)?;
        if let Some(ref cam) = shot_camera {
            let mut cam_err: Option<CommandError> = None;
            let _ = eng.defer_edit_no_flush(|eng| {
                if let Err(err) = set_camera_pointer(eng, "scene.camera", Some(cam)) {
                    cam_err = Some(err);
                }
                Ok(())
            });
            if let Some(err) = cam_err {
                return Err(err);
            }
        }
        // Trigger exactly ONE evaluation flush for all batched setup edits.
        eng.flush_deferred().map_err(render_err)?;
        Ok(())
    })();
    if let Err(err) = setup_result {
        if let Some(cp) = frame_cp {
            let _ = eng.restore(&cp);
        }
        return Err(err);
    }
    let (display_view, wb_active) = scene_display_view(eng);
    let comp_graph = if compositor_io::is_active() {
        eng.scene_compositor()
    } else {
        None
    };
    let mut comp_passes = ba_core::compositor::RenderPasses::default();
    let mut comp_denoised = false;
    let outcome = if effective == "BLENDER_WORKBENCH" {
        let preset = if WIREFRAME_MODE.get() {
            preview_raster::Preset::Wireframe
        } else {
            preview_raster::Preset::Workbench
        };
        let background = if film_transparent(eng) {
            [0, 0, 0, 0]
        } else {
            preview_raster::Settings::default().background
        };
        let settings = preview_raster::Settings {
            width: w as usize,
            height: h as usize,
            preset,
            background,
            ..Default::default()
        };
        let mut dev = PREVIEW_DEVICE.get().unwrap_or(preview_raster::Device::Auto);
        if !eng.gpu_enabled() && dev == preview_raster::Device::Auto {
            dev = preview_raster::Device::Cpu;
        }
        // Only read back the depth buffer when an EXR output may consume it.
        let need_depth = rna_str(eng, "scene.render.image_settings.file_format")
            .is_some_and(|f| f.starts_with("OPEN_EXR"));
        LAST_PREVIEW_BACKEND.set(None);
        let res = eng
            .render_preview_output_opts(settings, dev, need_depth)
            .map_err(render_err);
        if let Ok(ref out) = res {
            LAST_PREVIEW_BACKEND.set(out.preview_backend);
        }
        res
    } else {
        let worker = discover_cycles_worker()?;
        let spp = if samples > 0 {
            samples as u32
        } else if effective == "BLENDER_EEVEE" {
            rna_i32(eng, "scene.eevee.taa_render_samples")
                .filter(|n| *n > 0)
                .unwrap_or(16) as u32
        } else {
            rna_i32(eng, "scene.cycles.samples")
                .filter(|n| *n > 0)
                .unwrap_or(64) as u32
        };
        let spp = spp.clamp(1, 16_777_216);
        let backend = device_override
            .map(str::to_owned)
            .unwrap_or_else(|| effective_cycles_backend(eng));
        let denoise = effective_denoise(eng);
        if denoise && backend != "OPTIX" && scene_requests_optix_denoiser(eng) {
            render_console::note_cycles_denoiser_fallback();
        }
        comp_denoised = denoise;
        let need_linear = bloom::is_active()
            || comp_graph.is_some()
            || wb_active
            || rna_str(eng, "scene.render.image_settings.file_format")
                .is_some_and(|f| f == "OPEN_EXR" || f == "OPEN_EXR_MULTILAYER")
            || rna_str(eng, "scene.render.image_settings.color_depth").as_deref() == Some("16");
        let worker_for_aovs = comp_graph.as_ref().map(|_| worker.clone());
        let config = LiveConfig::new(worker, w, h, vec![spp])
            .with_device(backend.clone())
            .with_denoise(denoise)
            .with_linear(need_linear);
        let token = eng.cancel_token();
        super::jobs::install_render_cancel(move || token.cancel());
        let cancel_check = super::jobs::cancel_check();
        let res = eng
            .render_cycles_output_cancellable(config, CYCLES_RENDER_TIMEOUT, cancel_check, |_| {})
            .map_err(render_err);
        note_shader_limits(eng);
        if res.is_ok() && backend != "CPU" {
            KERNELS_READY.store(true, Ordering::Release);
        }
        if res.is_ok()
            && let Some(ref graph) = comp_graph
            && let Some(ref aov_worker) = worker_for_aovs
        {
            let aovs = graph.required_passes().cycles_aov_names();
            if !aovs.is_empty() {
                match eng.render_cycles_aov_exr(aov_worker, w, h, spp, &backend, denoise, &aovs) {
                    Ok(bytes) => {
                        if let Err(err) = compositor_io::decode_aov_exr_into_passes(
                            &bytes,
                            w as usize,
                            h as usize,
                            crop_rect,
                            &mut comp_passes,
                        ) {
                            render_console::note_warnings(&[err]);
                        }
                    }
                    Err(err) => {
                        render_console::note_warnings(&[format!(
                            "Compositor AOV pass render failed: {err}"
                        )]);
                    }
                }
            }
        }
        res
    };
    if let Some(cp) = frame_cp {
        let _ = eng.restore(&cp);
    }
    let mut outcome = match (outcome, crop_rect) {
        (Ok(out), Some(rect)) => crop_render_output(out, rect),
        (other, _) => other,
    };
    if let Ok(out) = &mut outcome {
        let mut comp_tonemapped = false;
        if let Some(ref graph) = comp_graph {
            let (replaced, warnings) = compositor_io::apply_to_output(
                graph,
                out,
                comp_passes,
                comp_denoised,
                &display_view,
                bloom::is_active(),
            );
            render_console::note_warnings(&warnings);
            comp_tonemapped = replaced && !bloom::is_active();
        }
        if bloom::is_active() {
            bloom::process(out, &display_view);
        } else if !comp_tonemapped
            && wb_active
            && out.linear.len() == (out.width as usize) * (out.height as usize)
        {
            let mut flat: Vec<f32> = Vec::with_capacity(out.linear.len() * 4);
            for px in &out.linear {
                flat.extend_from_slice(px);
            }
            display_view.apply_rgba(&mut flat, true);
            for (i, px) in flat.as_chunks::<4>().0.iter().enumerate() {
                for ch in 0..4 {
                    let v = px[ch];
                    out.rgba[i * 4 + ch] = if v.is_nan() {
                        0
                    } else {
                        (v.clamp(0.0, 1.0) * 255.0).round() as u8
                    };
                }
            }
        }
    }
    outcome
}

fn crop_render_output(
    mut out: RenderOutput,
    [x, y, cw, ch]: [u32; 4],
) -> Result<RenderOutput, CommandError> {
    let out_of_bounds = || {
        CommandError::new(
            ErrorCode::InvalidState,
            format!(
                "Crop window [{x}, {y}, {cw}, {ch}] exceeds rendered image {}x{}",
                out.width, out.height
            ),
        )
    };
    let x_end = x.checked_add(cw).ok_or_else(out_of_bounds)?;
    let y_end = y.checked_add(ch).ok_or_else(out_of_bounds)?;
    if cw == 0 || ch == 0 || x_end > out.width || y_end > out.height {
        return Err(out_of_bounds());
    }
    let full_w = usize::try_from(out.width).map_err(|_| out_of_bounds())?;
    let full_h = usize::try_from(out.height).map_err(|_| out_of_bounds())?;
    let full_pixels = full_w.checked_mul(full_h).ok_or_else(out_of_bounds)?;
    let full_rgba_len = full_pixels.checked_mul(4).ok_or_else(out_of_bounds)?;
    if out.rgba.len() != full_rgba_len {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            format!(
                "Rendered RGBA buffer length {} does not match {}x{} ({full_rgba_len} bytes)",
                out.rgba.len(),
                out.width,
                out.height
            ),
        ));
    }
    let (x, y, cw_u, ch_u) = (
        usize::try_from(x).map_err(|_| out_of_bounds())?,
        usize::try_from(y).map_err(|_| out_of_bounds())?,
        usize::try_from(cw).map_err(|_| out_of_bounds())?,
        usize::try_from(ch).map_err(|_| out_of_bounds())?,
    );
    let crop_pixels = cw_u.checked_mul(ch_u).ok_or_else(out_of_bounds)?;
    let crop_rgba_len = crop_pixels.checked_mul(4).ok_or_else(out_of_bounds)?;
    let row_bytes = cw_u.checked_mul(4).ok_or_else(out_of_bounds)?;
    let mut rgba = Vec::with_capacity(crop_rgba_len);
    for row in y..y + ch_u {
        let start = (row * full_w + x) * 4;
        rgba.extend_from_slice(&out.rgba[start..start + row_bytes]);
    }
    out.rgba = rgba;
    if out.depth.len() == full_pixels {
        let mut depth = Vec::with_capacity(crop_pixels);
        for row in y..y + ch_u {
            let start = row * full_w + x;
            depth.extend_from_slice(&out.depth[start..start + cw_u]);
        }
        out.depth = depth;
    }
    if out.linear.len() == full_pixels {
        let mut linear = Vec::with_capacity(crop_pixels);
        for row in y..y + ch_u {
            let start = row * full_w + x;
            linear.extend_from_slice(&out.linear[start..start + cw_u]);
        }
        out.linear = linear;
    }
    out.width = cw;
    out.height = ch;
    Ok(out)
}

fn srgb_to_linear(u: u8) -> f32 {
    let s = f32::from(u) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

type ExrLayerPass = (String, Vec<(String, Vec<f32>)>);

struct EncodeSettings<'a> {
    format: &'a str,
    color_mode: &'a str,
    color_depth: &'a str,
    jpeg_quality: u8,
    png_compression: i32,
    exr_codec: &'a str,
    /// When `use_border == true && use_crop_to_border == false`, this holds the
    /// `[x, y, cw, ch]` top-left sub-rectangle written as OpenEXR `dataWindow`
    /// inside full-canvas `displayWindow = [0, 0, out.width-1, out.height-1]`.
    uncropped_exr_border: Option<[u32; 4]>,
    display_view: &'a ba_imaging::view::DisplayView,
    extra_exr_passes: &'a [ExrLayerPass],
}

fn slice_linear_rect(linear: &[[f32; 4]], full_w: u32, [x, y, cw, ch]: [u32; 4]) -> Vec<[f32; 4]> {
    let fw = full_w as usize;
    let mut out = Vec::with_capacity((cw as usize) * (ch as usize));
    for row in y as usize..(y + ch) as usize {
        let start = row * fw + x as usize;
        out.extend_from_slice(&linear[start..start + cw as usize]);
    }
    out
}

fn slice_scalar_rect(vals: &[f32], full_w: u32, [x, y, cw, ch]: [u32; 4]) -> Vec<f32> {
    let fw = full_w as usize;
    let mut out = Vec::with_capacity((cw as usize) * (ch as usize));
    for row in y as usize..(y + ch) as usize {
        let start = row * fw + x as usize;
        out.extend_from_slice(&vals[start..start + cw as usize]);
    }
    out
}

fn encode_render_output(
    out: &RenderOutput,
    settings: &EncodeSettings<'_>,
) -> Result<Vec<u8>, CommandError> {
    let (w, h) = (out.width, out.height);
    let count = (w as usize) * (h as usize);
    let channels = match settings.color_mode {
        "BW" => ba_imaging::PngChannels::Grey,
        "RGB" => ba_imaging::PngChannels::Rgb,
        _ => ba_imaging::PngChannels::Rgba,
    };
    match settings.format {
        "PNG" => {
            if settings.color_depth == "16" {
                if out.linear.len() == count {
                    return ba_imaging::encode_png_from_linear16(
                        w,
                        h,
                        &out.linear,
                        settings.display_view,
                        channels,
                        settings.png_compression,
                    )
                    .map_err(|e| io_err(format!("PNG encode: {e}"), ""));
                }
                // Workbench / Wireframe preview buffers have no scene-linear float pass:
                // convert sRGB display bytes into 16-bit PNG directly.
                let mut buf = Vec::new();
                let mut enc = png::Encoder::new(&mut buf, w, h);
                enc.set_depth(png::BitDepth::Sixteen);
                enc.set_compression(if settings.png_compression == 0 {
                    png::Compression::NoCompression
                } else {
                    png::Compression::Fast
                });
                let color_type = match settings.color_mode {
                    "BW" => png::ColorType::Grayscale,
                    "RGB" => png::ColorType::Rgb,
                    _ => png::ColorType::Rgba,
                };
                enc.set_color(color_type);
                let mut writer = enc
                    .write_header()
                    .map_err(|e| io_err(format!("PNG header: {e}"), ""))?;
                let stride = match settings.color_mode {
                    "BW" => 2,
                    "RGB" => 6,
                    _ => 8,
                };
                let mut data = Vec::with_capacity(count * stride);
                for px in out.rgba.as_chunks::<4>().0 {
                    let push16 = |dst: &mut Vec<u8>, v: u8| {
                        dst.extend_from_slice(&(u16::from(v) * 257).to_be_bytes());
                    };
                    match settings.color_mode {
                        "BW" => {
                            let luma = (0.2126 * f32::from(px[0])
                                + 0.7152 * f32::from(px[1])
                                + 0.0722 * f32::from(px[2]))
                            .round()
                            .clamp(0.0, 255.0) as u8;
                            push16(&mut data, luma);
                        }
                        "RGB" => {
                            push16(&mut data, px[0]);
                            push16(&mut data, px[1]);
                            push16(&mut data, px[2]);
                        }
                        _ => {
                            push16(&mut data, px[0]);
                            push16(&mut data, px[1]);
                            push16(&mut data, px[2]);
                            push16(&mut data, px[3]);
                        }
                    }
                }
                writer
                    .write_image_data(&data)
                    .map_err(|e| io_err(format!("PNG encode: {e}"), ""))?;
                drop(writer);
                Ok(buf)
            } else if settings.png_compression == 0 {
                ba_imaging::encode_png_rgba8_uncompressed(w, h, &out.rgba, channels)
                    .map_err(|e| io_err(format!("PNG encode: {e}"), ""))
            } else {
                ba_imaging::encode_png_rgba8(w, h, &out.rgba, channels)
                    .map_err(|e| io_err(format!("PNG encode: {e}"), ""))
            }
        }
        "JPEG" => {
            let mut rgb = Vec::with_capacity(count * 3);
            for px in out.rgba.as_chunks::<4>().0 {
                rgb.extend_from_slice(&px[..3]);
            }
            let mut buf = Vec::new();
            image::codecs::jpeg::JpegEncoder::new_with_quality(
                &mut buf,
                settings.jpeg_quality.clamp(1, 100),
            )
            .encode(&rgb, w, h, image::ExtendedColorType::Rgb8)
            .map_err(|e| io_err(format!("JPEG encode: {e}"), ""))?;
            Ok(buf)
        }
        "OPEN_EXR" | "OPEN_EXR_MULTILAYER" => {
            let preview_beauty = PREVIEW_BEAUTY_EXR.get();
            let full_linear: Vec<[f32; 4]> = if out.linear.len() == count {
                out.linear.clone()
            } else {
                out.rgba
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|px| {
                        let r = srgb_to_linear(px[0]);
                        let g = srgb_to_linear(px[1]);
                        let b = srgb_to_linear(px[2]);
                        let a = f32::from(px[3]) / 255.0;
                        if preview_beauty && a < 1.0 {
                            [r * a, g * a, b * a, a]
                        } else {
                            [r, g, b, a]
                        }
                    })
                    .collect()
            };
            let codec = ba_imaging::ExrCodec::parse(settings.exr_codec).map_err(|e| {
                invalid(
                    e,
                    "Use one of: NONE, RLE, ZIPS, ZIP, PIZ, PXR24, B44, B44A, DWAA, DWAB.",
                )
            })?;
            let depth = ba_imaging::ExrDepth::from_color_depth(settings.color_depth);
            let exr_channels = ba_imaging::ExrChannels::from_color_mode(settings.color_mode);
            let (window, cropped_linear) = if let Some(rect) = settings.uncropped_exr_border {
                let win = ba_imaging::ExrWindow {
                    display_size: [w, h],
                    data_origin: [rect[0] as i32, rect[1] as i32],
                    data_size: [rect[2], rect[3]],
                };
                (win, slice_linear_rect(&full_linear, w, rect))
            } else {
                (ba_imaging::ExrWindow::full(w, h), full_linear)
            };
            if settings.format == "OPEN_EXR_MULTILAYER" || !settings.extra_exr_passes.is_empty() {
                let mut combined_channels: Vec<(&str, Vec<f32>)> = Vec::new();
                match exr_channels {
                    ba_imaging::ExrChannels::Grey => {
                        combined_channels.push((
                            "Y",
                            cropped_linear
                                .iter()
                                .map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2])
                                .collect(),
                        ));
                    }
                    ba_imaging::ExrChannels::Rgb => {
                        combined_channels
                            .push(("R", cropped_linear.iter().map(|p| p[0]).collect()));
                        combined_channels
                            .push(("G", cropped_linear.iter().map(|p| p[1]).collect()));
                        combined_channels
                            .push(("B", cropped_linear.iter().map(|p| p[2]).collect()));
                    }
                    ba_imaging::ExrChannels::Rgba => {
                        combined_channels
                            .push(("R", cropped_linear.iter().map(|p| p[0]).collect()));
                        combined_channels
                            .push(("G", cropped_linear.iter().map(|p| p[1]).collect()));
                        combined_channels
                            .push(("B", cropped_linear.iter().map(|p| p[2]).collect()));
                        combined_channels
                            .push(("A", cropped_linear.iter().map(|p| p[3]).collect()));
                    }
                }
                let mut passes: Vec<ba_imaging::ExrPass<'_>> =
                    Vec::with_capacity(1 + settings.extra_exr_passes.len());
                passes.push(ba_imaging::ExrPass {
                    name: "ViewLayer.Combined",
                    channels: combined_channels,
                });
                for (layer_name, chans) in settings.extra_exr_passes {
                    let sliced: Vec<(&str, Vec<f32>)> = chans
                        .iter()
                        .map(|(ch, vals)| {
                            let data = if let Some(rect) = settings.uncropped_exr_border {
                                slice_scalar_rect(vals, w, rect)
                            } else {
                                vals.clone()
                            };
                            (ch.as_str(), data)
                        })
                        .collect();
                    passes.push(ba_imaging::ExrPass {
                        name: layer_name.as_str(),
                        channels: sliced,
                    });
                }
                ba_imaging::encode_exr_multilayer(&passes, depth, codec, window)
                    .map_err(|e| io_err(format!("EXR encode: {e}"), ""))
            } else if preview_beauty && settings.format == "OPEN_EXR" {
                ba_imaging::encode_exr_beauty(&cropped_linear, depth, codec, window)
                    .map_err(|e| io_err(format!("EXR encode: {e}"), ""))
            } else {
                ba_imaging::encode_exr_single(
                    &cropped_linear,
                    ba_imaging::ExrOptions {
                        depth,
                        channels: exr_channels,
                        codec,
                        window,
                    },
                )
                .map_err(|e| io_err(format!("EXR encode: {e}"), ""))
            }
        }
        other => Err(invalid(
            format!("Unsupported file_format '{other}'"),
            format!("Use one of: {}.", ALLOWED_FORMATS.join(", ")),
        )),
    }
}

/// Inspect the active ViewLayer's `passflag` for non-Combined AOV passes.
fn active_view_layer_aov_passes(eng: &NativeEngine) -> (String, Vec<(&'static str, &'static str)>) {
    let Ok(scene) = eng.active_scene() else {
        return ("ViewLayer".to_owned(), Vec::new());
    };
    let Ok(sc) = eng.value(scene) else {
        return ("ViewLayer".to_owned(), Vec::new());
    };
    let Some(vl) = sc.list("view_layers").next() else {
        return ("ViewLayer".to_owned(), Vec::new());
    };
    let vl_name = {
        let s = vl.string("name");
        if s.is_empty() {
            "ViewLayer".to_owned()
        } else {
            s.to_owned()
        }
    };
    let passflag = vl.int("passflag");
    let mut passes = Vec::new();
    // Blender SCE_PASS_* bitmasks (DNA_scene_enums.h):
    if passflag & (1 << 1) != 0 {
        passes.push(("depth", "Depth"));
    }
    if passflag & (1 << 8) != 0 {
        passes.push(("normal", "Normal"));
    }
    if passflag & (1 << 11) != 0 {
        passes.push(("emission", "Emit"));
    }
    if passflag & (1 << 16) != 0 {
        passes.push(("diffuse_direct", "DiffDir"));
    }
    if passflag & (1 << 18) != 0 {
        passes.push(("albedo", "DiffCol"));
    }
    if passflag & (1 << 19) != 0 {
        passes.push(("glossy_direct", "GlossDir"));
    }
    (vl_name, passes)
}

/// Temporary scene IDProperty (plain comma-separated ASCII, zero JSON) used to
/// carry explicit `passes` overrides into sealed `ba-farm` `.blend` bundles.
pub(super) const BAKU_EXR_PASSES_PROP: &str = "baku_exr_passes";

const SUPPORTED_EXR_PASSES: &str = "beauty, alpha, depth, normal, albedo, emission, diffuse_direct, glossy_direct, transmittance, holdout";

/// Map one user-facing AOV pass name to `(cycles_aov_name, exr_layer_label)`.
/// Returns `Ok(None)` for `"beauty"` / `"combined"` (always emitted as `ViewLayer.Combined`).
fn map_exr_pass(raw: &str) -> Result<Option<(&'static str, &'static str)>, CommandError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "beauty" | "combined" => Ok(None),
        "alpha" => Ok(Some(("alpha", "Alpha"))),
        "depth" | "z" => Ok(Some(("depth", "Depth"))),
        "normal" => Ok(Some(("normal", "Normal"))),
        "albedo" | "diffcol" | "diffuse_color" => Ok(Some(("albedo", "DiffCol"))),
        "emission" | "emit" => Ok(Some(("emission", "Emit"))),
        "diffuse_direct" | "diffdir" => Ok(Some(("diffuse_direct", "DiffDir"))),
        "glossy_direct" | "glossdir" => Ok(Some(("glossy_direct", "GlossDir"))),
        "transmittance" => Ok(Some(("transmittance", "Transmittance"))),
        "holdout" | "matte" => Ok(Some(("holdout", "Holdout"))),
        other => Err(invalid(
            format!("Unsupported EXR pass '{other}'"),
            format!("Use one of: {SUPPORTED_EXR_PASSES}."),
        )),
    }
}

type AovSpec = (&'static str, &'static str);
type ParsedExrPasses = (Vec<String>, Vec<AovSpec>);
type DecodedAovExr = (Option<Vec<[f32; 4]>>, Vec<ExrLayerPass>);

/// Parse and deduplicate an explicit list of pass names into `(canonical_names, extra_aovs)`.
fn parse_exr_pass_list(names: &[String]) -> Result<ParsedExrPasses, CommandError> {
    let mut canonical = BTreeSet::new();
    let mut extra = Vec::new();
    for raw in names {
        match map_exr_pass(raw)? {
            None => {
                canonical.insert("beauty".to_owned());
            }
            Some(pair @ (aov, _)) => {
                canonical.insert(aov.to_owned());
                if !extra.iter().any(|(existing, _)| *existing == aov) {
                    extra.push(pair);
                }
            }
        }
    }
    Ok((canonical.into_iter().collect(), extra))
}

fn get_passes_param(params: &Value) -> Result<Option<ParsedExrPasses>, CommandError> {
    let Some(val) = params.get("passes").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let arr = val.as_array().ok_or_else(|| {
        invalid(
            "'passes' must be an array of pass names",
            format!("Use one of: {SUPPORTED_EXR_PASSES}."),
        )
    })?;
    if arr.is_empty() {
        return Err(invalid(
            "'passes' must not be empty",
            format!("Omit 'passes' or pass one of: {SUPPORTED_EXR_PASSES}."),
        ));
    }
    let mut names = Vec::with_capacity(arr.len());
    for item in arr {
        let s = item.as_str().ok_or_else(|| {
            invalid(
                "'passes' entries must be strings",
                format!("Use one of: {SUPPORTED_EXR_PASSES}."),
            )
        })?;
        names.push(s.to_owned());
    }
    parse_exr_pass_list(&names).map(Some)
}

/// Read explicit `baku_exr_passes` from the active scene if set (for farm workers).
#[cfg(feature = "farm")]
pub(super) fn scene_exr_passes_override(
    eng: &NativeEngine,
) -> Result<Option<Vec<(&'static str, &'static str)>>, CommandError> {
    let Ok(scene) = eng.active_scene() else {
        return Ok(None);
    };
    let Some(raw) = eng
        .idprop_get(scene, BAKU_EXR_PASSES_PROP)
        .ok()
        .and_then(|v| v.as_str().map(str::to_owned))
        .filter(|s| !s.is_empty())
    else {
        return Ok(None);
    };
    let names: Vec<String> = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    if names.is_empty() {
        return Ok(None);
    }
    Ok(Some(parse_exr_pass_list(&names)?.1))
}

fn set_scene_exr_passes_override(
    eng: &mut NativeEngine,
    canonical: &[String],
) -> Result<(), CommandError> {
    if canonical.is_empty() {
        return Ok(());
    }
    let scene = eng.active_scene().map_err(map_err)?;
    eng.idprop_set(
        scene,
        BAKU_EXR_PASSES_PROP,
        Value::String(canonical.join(",")),
    )
    .map_err(map_err)
}

/// Fail fast when a caller specifies an expected active scene name that differs
/// from the session's active scene.
fn check_scene_guard(eng: &NativeEngine, expected: Option<&str>) -> Result<(), CommandError> {
    let Some(want) = expected else {
        return Ok(());
    };
    let active = crate::native_core_ops::session::active_scene_name(eng);
    if active != want {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            format!("Active scene is '{active}', expected '{want}'"),
        )
        .with_hint("Switch the session to the requested scene or open the matching .blend."));
    }
    Ok(())
}

/// Resolve the active view-layer name and non-Combined AOV passes to emit.
pub(super) fn resolve_exr_aov_passes(
    eng: &NativeEngine,
    explicit: Option<&[(&'static str, &'static str)]>,
) -> (String, Vec<(&'static str, &'static str)>) {
    let (vl_name, scene_passes) = active_view_layer_aov_passes(eng);
    match explicit {
        Some(list) => (vl_name, list.to_vec()),
        None => (vl_name, scene_passes),
    }
}

fn linear_to_display_rgba8(
    linear: &[[f32; 4]],
    display_view: &ba_imaging::view::DisplayView,
) -> Vec<u8> {
    let mut flat: Vec<f32> = Vec::with_capacity(linear.len() * 4);
    for px in linear {
        flat.extend_from_slice(px);
    }
    display_view.apply_rgba(&mut flat, true);
    let mut rgba = vec![0u8; linear.len() * 4];
    for (i, px) in flat.as_chunks::<4>().0.iter().enumerate() {
        for ch in 0..4 {
            let v = px[ch];
            rgba[i * 4 + ch] = if v.is_nan() {
                0
            } else {
                (v.clamp(0.0, 1.0) * 255.0).round() as u8
            };
        }
    }
    rgba
}

/// Decode a `ba-cycles-worker --aovs` EXR payload into optional `beauty` linear
/// RGBA pixels plus `extra_exr_passes` layers.
fn decode_cycles_aov_exr(
    aov_bytes: &[u8],
    full_w: u32,
    crop_rect: Option<[u32; 4]>,
    pixel_count: usize,
    vl_name: &str,
    requested: &[(&'static str, &'static str)],
    want_beauty: bool,
) -> Result<DecodedAovExr, CommandError> {
    use exr::prelude::{ReadChannels, ReadLayers};
    let img = exr::prelude::read()
        .no_deep_data()
        .largest_resolution_level()
        .all_channels()
        .first_valid_layer()
        .all_attributes()
        .from_buffered(std::io::Cursor::new(aov_bytes))
        .map_err(|e| io_err(format!("AOV EXR decode: {e}"), ""))?;
    let mut by_pass: std::collections::BTreeMap<String, Vec<(String, Vec<f32>)>> =
        std::collections::BTreeMap::new();
    let mut beauty_r: Option<Vec<f32>> = None;
    let mut beauty_g: Option<Vec<f32>> = None;
    let mut beauty_b: Option<Vec<f32>> = None;
    let mut beauty_a: Option<Vec<f32>> = None;
    for ch in &img.layer_data.channel_data.list {
        let full = ch.name.to_string();
        let vals: Vec<f32> = ch.sample_data.values_as_f32().collect();
        let full_vals = if let Some(rect) = crop_rect {
            slice_scalar_rect(&vals, full_w, rect)
        } else {
            vals
        };
        if full_vals.len() != pixel_count {
            continue;
        }
        if want_beauty {
            match full.as_str() {
                "beauty.R" => {
                    beauty_r = Some(full_vals);
                    continue;
                }
                "beauty.G" => {
                    beauty_g = Some(full_vals);
                    continue;
                }
                "beauty.B" => {
                    beauty_b = Some(full_vals);
                    continue;
                }
                "beauty.A" => {
                    beauty_a = Some(full_vals);
                    continue;
                }
                _ => {}
            }
        }
        if let Some((prefix, suffix)) = full.split_once('.') {
            if let Some((_, layer_label)) = requested.iter().find(|(aov, _)| *aov == prefix) {
                by_pass
                    .entry(format!("{vl_name}.{layer_label}"))
                    .or_default()
                    .push((suffix.to_owned(), full_vals));
            }
        } else if let Some((_, layer_label)) = requested.iter().find(|(aov, _)| *aov == full) {
            let ch_name = if full == "depth" { "Z" } else { "V" };
            by_pass
                .entry(format!("{vl_name}.{layer_label}"))
                .or_default()
                .push((ch_name.to_owned(), full_vals));
        }
    }
    let beauty = if want_beauty {
        let (Some(r), Some(g), Some(b), Some(a)) = (beauty_r, beauty_g, beauty_b, beauty_a) else {
            return Err(io_err(
                "AOV EXR missing beauty.R/G/B/A channels",
                "Ensure ba-cycles-worker supports --aovs beauty.",
            ));
        };
        let mut linear = Vec::with_capacity(pixel_count);
        for i in 0..pixel_count {
            linear.push([r[i], g[i], b[i], a[i]]);
        }
        Some(linear)
    } else {
        None
    };
    Ok((beauty, by_pass.into_iter().collect()))
}

/// Render Cycles beauty + requested AOVs in a SINGLE `ba-cycles-worker --aovs`
/// invocation (avoiding a redundant second path-tracing pass).
#[allow(clippy::too_many_arguments)]
pub(super) fn render_cycles_exr_single_pass(
    eng: &mut NativeEngine,
    frame: i32,
    w: u32,
    h: u32,
    samples: i32,
    simplify_subdiv: i32,
    device_override: Option<&str>,
    restore_frame: bool,
    crop_rect: Option<[u32; 4]>,
    vl_name: &str,
    requested: &[(&'static str, &'static str)],
    display_view: &ba_imaging::view::DisplayView,
) -> Result<(RenderOutput, Vec<ExrLayerPass>), CommandError> {
    let changed_frame = eng.frame() != frame;
    let shot_camera = if CAMERA_OVERRIDE_DEPTH.get() == 0 {
        crate::shots::scene_shots(eng, frame, frame)
            .0
            .into_iter()
            .next()
            .map(|s| s.camera)
            .filter(|cam| rna_str(eng, "scene.camera").as_deref() != Some(cam.as_str()))
    } else {
        None
    };
    let needs_cp =
        restore_frame && (changed_frame || simplify_subdiv != -1 || shot_camera.is_some());
    let frame_cp = needs_cp.then(|| eng.checkpoint());
    let setup: Result<(), CommandError> = (|| {
        eng.defer_edit_no_flush(|eng| {
            if changed_frame {
                eng.frame_set(frame)?;
            }
            if simplify_subdiv != -1 {
                let scene = eng.active_scene()?;
                if simplify_subdiv >= 0 {
                    eng.set_bool(scene, "render.use_simplify", true)?;
                    eng.set_i32(scene, "render.simplify_subdivision_render", simplify_subdiv)?;
                } else {
                    eng.set_bool(scene, "render.use_simplify", false)?;
                }
            }
            Ok(())
        })
        .map_err(render_err)?;
        if let Some(ref cam) = shot_camera {
            let mut cam_err: Option<CommandError> = None;
            let _ = eng.defer_edit_no_flush(|eng| {
                if let Err(err) = set_camera_pointer(eng, "scene.camera", Some(cam)) {
                    cam_err = Some(err);
                }
                Ok(())
            });
            if let Some(err) = cam_err {
                return Err(err);
            }
        }
        eng.flush_deferred().map_err(render_err)?;
        Ok(())
    })();
    if let Err(err) = setup {
        if let Some(cp) = frame_cp {
            let _ = eng.restore(&cp);
        }
        return Err(err);
    }
    let worker = discover_cycles_worker()?;
    let backend = match device_override {
        Some(d) if !d.is_empty() => d.to_owned(),
        _ => effective_cycles_backend(eng),
    };
    let denoise = effective_denoise(eng);
    let spp = if samples > 0 {
        samples as u32
    } else {
        rna_i32(eng, "scene.cycles.samples")
            .filter(|n| *n > 0)
            .unwrap_or(64) as u32
    }
    .clamp(1, 16_777_216);
    let mut aov_names: Vec<&str> = Vec::with_capacity(1 + requested.len());
    aov_names.push("beauty");
    for (aov, _) in requested {
        if *aov != "beauty" {
            aov_names.push(*aov);
        }
    }
    let t0 = Instant::now();
    let aov_res = eng
        .render_cycles_aov_exr(&worker, w, h, spp, &backend, denoise, &aov_names)
        .map_err(render_err);
    let render_ms = ms_since(t0);
    if let Some(cp) = frame_cp {
        let _ = eng.restore(&cp);
    }
    let aov_bytes = aov_res?;
    note_shader_limits(eng);
    if backend != "CPU" {
        KERNELS_READY.store(true, Ordering::Release);
    }
    let (out_w, out_h) = match crop_rect {
        Some([_, _, cw, ch]) => (cw, ch),
        None => (w, h),
    };
    let pixel_count = (out_w as usize) * (out_h as usize);
    let (beauty, extra) = decode_cycles_aov_exr(
        &aov_bytes,
        w,
        crop_rect,
        pixel_count,
        vl_name,
        requested,
        true,
    )?;
    let linear = beauty.expect("want_beauty=true");
    let rgba = linear_to_display_rgba8(&linear, display_view);
    let out = RenderOutput {
        width: out_w,
        height: out_h,
        rgba,
        depth: Vec::new(),
        linear,
        frame,
        revision: eng.authored_rev(),
        samples: spp,
        render_ms,
        elapsed_ms: render_ms,
        engine: "CYCLES".to_owned(),
        preview_backend: None,
    };
    Ok((out, extra))
}

/// Collect `extra_exr_passes` after an already-completed `RenderOutput` (used
/// for non-Cycles engines or when bloom/compositor/white-balance ran on beauty).
#[allow(clippy::too_many_arguments)]
pub(super) fn collect_extra_exr_passes(
    eng: &NativeEngine,
    out: &RenderOutput,
    w: u32,
    h: u32,
    samples: i32,
    crop_rect: Option<[u32; 4]>,
    vl_name: &str,
    requested: &[(&'static str, &'static str)],
    device_override: Option<&str>,
) -> Result<Vec<ExrLayerPass>, CommandError> {
    if requested.is_empty() {
        return Ok(Vec::new());
    }
    let pixel_count = (out.width as usize) * (out.height as usize);
    if out.engine != "CYCLES" {
        let mut extra = Vec::new();
        if requested.iter().any(|(aov, _)| *aov == "depth") && out.depth.len() == pixel_count {
            extra.push((
                format!("{vl_name}.Depth"),
                vec![("Z".to_owned(), out.depth.clone())],
            ));
        }
        return Ok(extra);
    }
    let worker = discover_cycles_worker()?;
    let aov_names: Vec<&str> = requested.iter().map(|(aov, _)| *aov).collect();
    let backend = match device_override {
        Some(d) if !d.is_empty() => d.to_owned(),
        _ => effective_cycles_backend(eng),
    };
    let denoise = effective_denoise(eng);
    let spp = if samples > 0 {
        samples as u32
    } else {
        rna_i32(eng, "scene.cycles.samples")
            .filter(|n| *n > 0)
            .unwrap_or(64) as u32
    }
    .clamp(1, 16_777_216);
    let aov_bytes = eng
        .render_cycles_aov_exr(&worker, w, h, spp, &backend, denoise, &aov_names)
        .map_err(render_err)?;
    note_shader_limits(eng);
    let (_, extra) = decode_cycles_aov_exr(
        &aov_bytes,
        w,
        crop_rect,
        pixel_count,
        vl_name,
        requested,
        false,
    )?;
    Ok(extra)
}

#[allow(clippy::too_many_arguments)]
fn render_frame_raw(
    eng: &mut NativeEngine,
    engine: Option<&str>,
    frame: i32,
    width: i32,
    height: i32,
    percentage: i32,
    samples: i32,
    simplify_subdiv: i32,
    png_compression: i32,
    path: &Path,
    explicit_passes: Option<&[(&'static str, &'static str)]>,
) -> Result<RenderResult, CommandError> {
    ensure_render_device(eng, engine)?;
    let format =
        rna_str(eng, "scene.render.image_settings.file_format").unwrap_or_else(|| "PNG".into());
    let color_mode =
        rna_str(eng, "scene.render.image_settings.color_mode").unwrap_or_else(|| "RGBA".into());
    let color_depth =
        rna_str(eng, "scene.render.image_settings.color_depth").unwrap_or_else(|| "8".into());
    let quality = rna_i32(eng, "scene.render.image_settings.quality").unwrap_or(90) as u8;
    let exr_codec =
        rna_str(eng, "scene.render.image_settings.exr_codec").unwrap_or_else(|| "ZIP".into());
    let compression = if png_compression >= 0 {
        png_compression
    } else {
        rna_i32(eng, "scene.render.image_settings.compression").unwrap_or(15)
    };
    let (w, h) = scale_dims(eng, width, height, percentage);
    let is_exr = matches!(format.as_str(), "OPEN_EXR" | "OPEN_EXR_MULTILAYER");
    let crop = rna_bool(eng, "scene.render.use_crop_to_border") == Some(true);
    let crop_rect = if crop
        && let Some(bounds) = window::border(eng)
        && let Ok(rect) = window::render_window([w, h], bounds)
        && rect != [0, 0, w, h]
    {
        Some(rect)
    } else {
        None
    };
    let uncropped_exr_border = if is_exr
        && !crop
        && let Some(bounds) = window::border(eng)
    {
        let rect = window::render_window([w, h], bounds).map_err(|e| {
            CommandError::new(
                ErrorCode::InvalidState,
                format!("Invalid render border: {e}"),
            )
            .with_hint(
                "Set scene.render.border_min_x/min_y/max_x/max_y to a non-empty sub-rectangle within [0, 1], or disable use_border.",
            )
        })?;
        Some(rect)
    } else {
        None
    };
    let (display_view, wb_active) = scene_display_view(eng);
    let (vl_name, requested) = if is_exr {
        if PREVIEW_BEAUTY_EXR.get()
            && format == "OPEN_EXR"
            && explicit_passes.is_none_or(|list| list.is_empty())
        {
            (String::new(), Vec::new())
        } else {
            resolve_exr_aov_passes(eng, explicit_passes)
        }
    } else {
        (String::new(), Vec::new())
    };
    let effective_engine = engine
        .map(str::to_owned)
        .or_else(|| rna_str(eng, "scene.render.engine"))
        .unwrap_or_default();
    let can_single_pass = is_exr
        && effective_engine == "CYCLES"
        && !requested.is_empty()
        && !bloom::is_active()
        && !(compositor_io::is_active() && eng.has_active_compositor())
        && !wb_active;
    let (out, extra_exr_passes) = if can_single_pass {
        denoise::render(eng, engine, |eng| {
            render_cycles_exr_single_pass(
                eng,
                frame,
                w,
                h,
                samples,
                simplify_subdiv,
                None,
                true,
                crop_rect,
                &vl_name,
                &requested,
                &display_view,
            )
        })?
    } else {
        let out = denoise::render(eng, engine, |eng| {
            native_render_one_with(
                eng,
                engine,
                Some(frame),
                width,
                height,
                percentage,
                samples,
                simplify_subdiv,
                None,
                true,
            )
        })?;
        let extra = if is_exr {
            collect_extra_exr_passes(
                eng, &out, w, h, samples, crop_rect, &vl_name, &requested, None,
            )?
        } else {
            Vec::new()
        };
        (out, extra)
    };
    let bytes = encode_render_output(
        &out,
        &EncodeSettings {
            format: &format,
            color_mode: &color_mode,
            color_depth: &color_depth,
            jpeg_quality: quality,
            png_compression: compression,
            exr_codec: &exr_codec,
            uncropped_exr_border,
            display_view: &display_view,
            extra_exr_passes: &extra_exr_passes,
        },
    )?;
    write_bytes(path, &bytes)?;
    LAST_DISPLAY_RGBA.with(|slot| {
        *slot.borrow_mut() = Some((out.rgba, out.width, out.height));
    });
    Ok(RenderResult {
        render_ms: out.render_ms,
    })
}

#[allow(dead_code)]
fn render_sequence_run(
    eng: &mut NativeEngine,
    frames: &[i32],
    step: i32,
    dims: [i32; 4],
    stage: &Path,
    frame_cb: FrameCb,
    uncached: bool,
) -> Result<(AnimResult, Vec<f64>), CommandError> {
    render_sequence_run_with(
        eng,
        frames,
        step,
        dims,
        stage,
        frame_cb,
        uncached,
        true,
        ba_frames::FrameFormat::Png,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn render_sequence_run_with(
    eng: &mut NativeEngine,
    frames: &[i32],
    _step: i32,
    [width, height, percentage, samples]: [i32; 4],
    stage: &Path,
    frame_cb: FrameCb,
    uncached: bool,
    restore_frame: bool,
    format: ba_frames::FrameFormat,
    explicit_passes: Option<&[(&'static str, &'static str)]>,
) -> Result<(AnimResult, Vec<f64>), CommandError> {
    ensure_render_device(eng, None)?;
    let initial_frame = eng.frame();
    let color_mode =
        rna_str(eng, "scene.render.image_settings.color_mode").unwrap_or_else(|| "RGBA".into());
    let color_depth =
        rna_str(eng, "scene.render.image_settings.color_depth").unwrap_or_else(|| "8".into());
    let exr_codec =
        rna_str(eng, "scene.render.image_settings.exr_codec").unwrap_or_else(|| "ZIP".into());
    let compression = rna_i32(eng, "scene.render.image_settings.compression").unwrap_or(15);
    let (display_view, wb_active) = scene_display_view(eng);
    let (vl_name, requested_aovs) = if format.is_exr() {
        match format {
            ba_frames::FrameFormat::OpenExrMultilayer => {
                resolve_exr_aov_passes(eng, explicit_passes)
            }
            ba_frames::FrameFormat::OpenExr => {
                if let Some(list) = explicit_passes {
                    (active_view_layer_aov_passes(eng).0, list.to_vec())
                } else {
                    (String::new(), Vec::new())
                }
            }
            ba_frames::FrameFormat::Png => (String::new(), Vec::new()),
        }
    } else {
        (String::new(), Vec::new())
    };
    let pipeline_size = (format.is_png()
        && uncached
        && frames.len() > 1
        && frames.first().copied().unwrap_or(-1) >= 0
        && eng.gpu_enabled())
    .then(|| pipeline::eligible(eng, width, height, percentage))
    .flatten();
    FRAME_MARKS.with(|m| m.borrow_mut().clear());
    COMPLETED_FRAMES.with(|f| f.borrow_mut().clear());
    let start = Instant::now();
    let total = frames.len() as i32;
    let effective_engine = rna_str(eng, "scene.render.engine").unwrap_or_else(|| "CYCLES".into());
    let (full_w, full_h) = scale_dims(eng, width, height, percentage);
    let crop = rna_bool(eng, "scene.render.use_crop_to_border") == Some(true);
    let use_crop = crop && window::border(eng).is_some();
    let crop_rect = if crop
        && let Some(bounds) = window::border(eng)
        && let Ok(rect) = window::render_window([full_w, full_h], bounds)
        && rect != [0, 0, full_w, full_h]
    {
        Some(rect)
    } else {
        None
    };
    let can_overlap_eval = !restore_frame
        && frames.len() > 1
        && effective_engine == "CYCLES"
        && requested_aovs.is_empty()
        && !use_crop
        && !bloom::is_active()
        && !(compositor_io::is_active() && eng.has_active_compositor())
        && !wb_active;
    let can_single_pass_aov = format.is_exr()
        && effective_engine == "CYCLES"
        && !requested_aovs.is_empty()
        && !bloom::is_active()
        && !(compositor_io::is_active() && eng.has_active_compositor())
        && !wb_active;
    let seq_checkpoint = (!restore_frame).then(|| eng.checkpoint());
    let render_loop = |eng: &mut NativeEngine,
                       notify: &mut dyn FnMut(i32),
                       png_compression: i32|
     -> Result<i32, CommandError> {
        let mut rendered = 0i32;
        if can_overlap_eval {
            let (w, h) = (full_w, full_h);
            let worker = discover_cycles_worker()?;
            let spp = if samples > 0 {
                samples as u32
            } else {
                rna_i32(eng, "scene.cycles.samples")
                    .filter(|n| *n > 0)
                    .unwrap_or(64) as u32
            }
            .clamp(1, 16_777_216);
            let backend = effective_cycles_backend(eng);
            let denoise = effective_denoise(eng);
            if denoise && backend != "OPTIX" && scene_requests_optix_denoiser(eng) {
                render_console::note_cycles_denoiser_fallback();
            }
            let need_linear = format.is_exr() || color_depth == "16";
            let config = LiveConfig::new(worker, w, h, vec![spp])
                .with_device(backend.clone())
                .with_denoise(denoise)
                .with_linear(need_linear);
            let prepare_frame =
                |eng: &mut NativeEngine,
                 target: i32|
                 -> Result<std::sync::Arc<ba_scene_graph::Snapshot>, CommandError> {
                    let shot_cam = if CAMERA_OVERRIDE_DEPTH.get() == 0 {
                        crate::shots::scene_shots(eng, target, target)
                            .0
                            .into_iter()
                            .next()
                            .map(|s| s.camera)
                            .filter(|c| rna_str(eng, "scene.camera").as_deref() != Some(c.as_str()))
                    } else {
                        None
                    };
                    if eng.frame() != target {
                        eng.defer_edit_no_flush(|e| e.frame_set(target))
                            .map_err(render_err)?;
                    }
                    if let Some(ref cam) = shot_cam {
                        let mut cam_err: Option<CommandError> = None;
                        let _ = eng.defer_edit_no_flush(|e| {
                            if let Err(err) = set_camera_pointer(e, "scene.camera", Some(cam)) {
                                cam_err = Some(err);
                            }
                            Ok(())
                        });
                        if let Some(err) = cam_err {
                            return Err(err);
                        }
                    }
                    eng.flush_deferred().map_err(render_err)?;
                    Ok(eng.snapshot())
                };
            let mut cur_snap = prepare_frame(eng, frames[0])?;
            for (idx, &frame) in frames.iter().enumerate() {
                if super::jobs::is_cancelled() {
                    return Err(cancelled_render());
                }
                let next_frame = frames.get(idx + 1).copied();
                let mut next_snap_res: Option<
                    Result<std::sync::Arc<ba_scene_graph::Snapshot>, CommandError>,
                > = None;
                let token = eng.cancel_token();
                super::jobs::install_render_cancel(move || token.cancel());
                let cancel_check = super::jobs::cancel_check();
                let out = eng
                    .render_cycles_snapshot_overlapping(
                        std::sync::Arc::clone(&cur_snap),
                        config.clone(),
                        CYCLES_RENDER_TIMEOUT,
                        cancel_check,
                        |_| {},
                        |eng| {
                            // Overlap CPU evaluation of frame N+1 with GPU path tracing of frame N!
                            if let Some(nf) = next_frame
                                && !super::jobs::is_cancelled()
                            {
                                next_snap_res = Some(prepare_frame(eng, nf));
                            }
                            Ok(())
                        },
                    )
                    .map_err(render_err)?;
                note_shader_limits(eng);
                if backend != "CPU" {
                    KERNELS_READY.store(true, Ordering::Release);
                }
                let encoded = encode_render_output(
                    &out,
                    &EncodeSettings {
                        format: format.as_str(),
                        color_mode: &color_mode,
                        color_depth: &color_depth,
                        jpeg_quality: 90,
                        png_compression,
                        exr_codec: &exr_codec,
                        uncropped_exr_border: None,
                        display_view: &display_view,
                        extra_exr_passes: &[],
                    },
                )?;
                write_bytes(&ba_frames::path_for(stage, frame, format), &encoded)?;
                notify(frame);
                rendered += 1;
                frame_cb(
                    frame,
                    rendered,
                    total,
                    rendered as f32 / total.max(1) as f32,
                );
                if let Some(res) = next_snap_res {
                    cur_snap = res?;
                }
            }
            return Ok(rendered);
        }
        for &frame in frames {
            if super::jobs::is_cancelled() {
                return Err(cancelled_render());
            }
            let (out, extra) = if can_single_pass_aov {
                render_cycles_exr_single_pass(
                    eng,
                    frame,
                    full_w,
                    full_h,
                    samples,
                    -1,
                    None,
                    restore_frame,
                    crop_rect,
                    &vl_name,
                    &requested_aovs,
                    &display_view,
                )?
            } else {
                let out = native_render_one_with(
                    eng,
                    None,
                    Some(frame),
                    width,
                    height,
                    percentage,
                    samples,
                    -1,
                    None,
                    restore_frame,
                )?;
                let extra = if format.is_exr() && !requested_aovs.is_empty() {
                    collect_extra_exr_passes(
                        eng,
                        &out,
                        full_w,
                        full_h,
                        samples,
                        crop_rect,
                        &vl_name,
                        &requested_aovs,
                        None,
                    )?
                } else {
                    Vec::new()
                };
                (out, extra)
            };
            let encoded = encode_render_output(
                &out,
                &EncodeSettings {
                    format: format.as_str(),
                    color_mode: &color_mode,
                    color_depth: &color_depth,
                    jpeg_quality: 90,
                    png_compression,
                    exr_codec: &exr_codec,
                    uncropped_exr_border: None,
                    display_view: &display_view,
                    extra_exr_passes: &extra,
                },
            )?;
            write_bytes(&ba_frames::path_for(stage, frame, format), &encoded)?;
            notify(frame);
            rendered += 1;
            frame_cb(
                frame,
                rendered,
                total,
                rendered as f32 / total.max(1) as f32,
            );
        }
        Ok(rendered)
    };
    let rendered = match pipeline_size {
        Some(size) => {
            let cancel_tok = eng.cancel_token();
            let cancel = move || cancel_tok.cancel();
            pipeline::run(stage, size, &cancel, |notify| render_loop(eng, notify, 0))??
        }
        None => render_loop(eng, &mut |_| {}, compression)?,
    };
    if let Some(cp) = seq_checkpoint {
        let _ = eng.restore(&cp);
    } else if !restore_frame && eng.frame() != initial_frame {
        let _ = eng.frame_set(initial_frame);
    }
    let marks = FRAME_MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
    Ok((
        AnimResult {
            frame_start: frames.first().copied().unwrap_or(1),
            frame_end: frames.last().copied().unwrap_or(1),
            frames_rendered: rendered,
        },
        frame_intervals(start, &marks),
    ))
}

// --------------------------------------------------------------------------- //
// Paths & temp files
// --------------------------------------------------------------------------- //

fn abs_path(raw: &str) -> PathBuf {
    // Already home-expanded by HandlerRegistry::dispatch.
    let p = PathBuf::from(raw);
    if p.is_absolute() {
        p
    } else {
        std::path::absolute(&p).unwrap_or(p)
    }
}

fn ensure_parent(path: &Path) -> Result<(), CommandError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| {
            io_err(
                format!(
                    "Could not create output directory {}: {}",
                    parent.display(),
                    e
                ),
                "Check that the path is writable and the disk has space.",
            )
        })?;
    }
    Ok(())
}

fn extension_for(format: &str) -> &'static str {
    match format {
        "JPEG" => ".jpg",
        "OPEN_EXR" | "OPEN_EXR_MULTILAYER" => ".exr",
        _ => ".png",
    }
}

fn default_name(stem: &str, frame: i32, format: &str) -> String {
    format!("{}_{:04}{}", stem, frame, extension_for(format))
}

/// Resolve `out` (file or directory, optional extension) to an absolute output file path.
fn resolve_output(
    out: Option<&str>,
    stem: &str,
    frame: i32,
    format: &str,
    default_dir: &Path,
) -> PathBuf {
    let ext = extension_for(format);
    let generated = default_name(stem, frame, format);
    match out {
        None | Some("") => default_dir.join(generated),
        Some(raw) => {
            let path = abs_path(raw);
            let is_dir_hint = raw.ends_with('/') || raw.ends_with('\\');
            if is_dir_hint || path.is_dir() {
                path.join(generated)
            } else if path.extension().is_none() {
                path.with_extension(ext.trim_start_matches('.'))
            } else {
                path
            }
        }
    }
}

fn unique_path(dir: &Path, stem: &str) -> PathBuf {
    let n = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    dir.join(format!("{}-{}-{}-{}", stem, std::process::id(), nanos, n))
}

struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

struct TempDir(PathBuf);

impl TempDir {
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Writes `data` to `path`; a write the OS refuses (a full disk, a file size limit) leaves no
/// empty or truncated file behind, as Blender's image writer does.
fn write_bytes(path: &Path, data: &[u8]) -> Result<(), CommandError> {
    ensure_parent(path)?;
    std::fs::write(path, data).map_err(|e| {
        let _ = std::fs::remove_file(path);
        io_err(
            format!("Could not write {}: {}", path.display(), e),
            "Check that the output directory is writable and has free space.",
        )
    })
}

// --------------------------------------------------------------------------- //
// TGA decoding (TARGA_RAW: 24/32-bit uncompressed; RLE supported as a fallback)
// --------------------------------------------------------------------------- //

#[derive(Clone, Debug)]
pub(crate) struct RgbaImage {
    width: u32,
    height: u32,
    /// Row-major RGBA8, top-down.
    data: Vec<u8>,
}

impl RgbaImage {
    #[cfg(test)]
    fn filled(width: u32, height: u32, color: [u8; 4]) -> Self {
        let mut data = Vec::with_capacity((width as usize) * (height as usize) * 4);
        for _ in 0..(width as usize) * (height as usize) {
            data.extend_from_slice(&color);
        }
        Self {
            width,
            height,
            data,
        }
    }

    #[cfg(test)]
    fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        let i = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        [
            self.data[i],
            self.data[i + 1],
            self.data[i + 2],
            self.data[i + 3],
        ]
    }

    #[cfg(test)]
    fn set_pixel(&mut self, x: u32, y: u32, color: [u8; 4]) {
        let i = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        self.data[i..i + 4].copy_from_slice(&color);
    }

    /// Decode a Blender TARGA/TARGA_RAW raster (24/32-bit, uncompressed or RLE).
    #[cfg(test)]
    fn from_tga(bytes: &[u8]) -> Result<Self, String> {
        ba_imaging::decode_tga(bytes).map(|(width, height, data)| Self {
            width,
            height,
            data,
        })
    }

    /// Only a model-sized PNG can double as the preview. Keep those bytes; stream a
    /// larger frame directly to the file and size the preview from the render result.
    fn write_png(
        &self,
        path: &Path,
        channels: ba_imaging::PngChannels,
    ) -> Result<(u64, Option<Vec<u8>>), CommandError> {
        if self.width.max(self.height) <= ba_imaging::MODEL_IMAGE_MAX_EDGE {
            let png = ba_imaging::encode_png_rgba8(self.width, self.height, &self.data, channels)
                .map_err(|e| {
                CommandError::new(
                    ErrorCode::InternalError,
                    format!("Could not encode PNG: {e}"),
                )
            })?;
            write_bytes(path, &png)?;
            return Ok((png.len() as u64, Some(png)));
        }
        ensure_parent(path)?;
        let bytes =
            ba_imaging::write_png_rgba8(path, self.width, self.height, &self.data, channels)
                .map_err(|e| {
                    io_err(
                        format!("Could not write {}: {e}", path.display()),
                        "Check that the output directory is writable and has free space.",
                    )
                })?;
        Ok((bytes, None))
    }

    /// Luminance statistics of the pixels, as the written PNG reads back.
    fn stats_json(&self, channels: ba_imaging::PngChannels) -> Result<Value, CommandError> {
        let stats = ba_imaging::compute_image_stats_from_pixels(
            self.width,
            self.height,
            &self.data,
            channels,
        )
        .map_err(|e| {
            CommandError::new(
                ErrorCode::InternalError,
                format!("Could not measure the render result: {e}"),
            )
        })?;
        serde_json::to_value(stats).map_err(|e| {
            CommandError::new(
                ErrorCode::InternalError,
                format!("Could not serialise image statistics: {}", e),
            )
        })
    }
}

// --------------------------------------------------------------------------- //
// Contact-sheet composition (5x7 pixel font, dark plate, Rust tiling)
// --------------------------------------------------------------------------- //

const MAX_LABEL_CHARS: usize = 200;

/// Compose decoded contact-sheet tiles (top-down RGBA) into one PNG via ba-imaging, which
/// owns the 5x7 pixel font, label strips and the title header.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn compose_tiles(
    tiles: &[(i32, RgbaImage)],
    labels: &[Option<String>],
    tile_width: u32,
    tile_height: u32,
    cols: u32,
    gutter: u32,
    label_scale: u32,
    label_position: ba_imaging::LabelPosition,
    title: Option<&str>,
    alpha: bool,
    out: &Path,
) -> Result<ba_imaging::ContactSheetInfo, CommandError> {
    compose_tiles_with_layout(
        tiles,
        labels,
        tile_width,
        tile_height,
        cols,
        gutter,
        label_scale,
        label_position,
        title,
        alpha,
        false,
        out,
    )
}

#[allow(clippy::too_many_arguments)]
fn compose_tiles_with_layout(
    tiles: &[(i32, RgbaImage)],
    labels: &[Option<String>],
    tile_width: u32,
    tile_height: u32,
    cols: u32,
    gutter: u32,
    label_scale: u32,
    label_position: ba_imaging::LabelPosition,
    title: Option<&str>,
    alpha: bool,
    hero_top: bool,
    out: &Path,
) -> Result<ba_imaging::ContactSheetInfo, CommandError> {
    if tiles.is_empty() {
        return Err(invalid(
            "No tiles to compose",
            "Select at least one frame for the contact sheet.",
        ));
    }
    if cols == 0 {
        return Err(invalid(
            "The contact sheet has zero columns",
            "Pass cols >= 1 (or omit it to auto-fit a square grid).",
        ));
    }
    let mut rgb_tiles = Vec::with_capacity(tiles.len());
    for (index, (frame, tile)) in tiles.iter().enumerate() {
        if tile.width != tile_width || tile.height != tile_height {
            return Err(CommandError::new(
                ErrorCode::BlenderError,
                format!(
                    "Rendered tile {} has size {}x{}, expected {}x{}",
                    frame, tile.width, tile.height, tile_width, tile_height
                ),
            )
            .with_hint("Keep tile_width/tile_height fixed for every frame in one contact sheet."));
        }
        let rgb: Vec<u8> = tile
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|px| [px[0], px[1], px[2]])
            .collect();
        rgb_tiles.push(ba_imaging::RgbTile {
            width: tile.width,
            height: tile.height,
            rgb,
            frame: *frame as i64,
            label: labels.get(index).cloned().flatten(),
            alpha: alpha.then(|| {
                tile.data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|px| px[3])
                    .collect()
            }),
        });
    }
    let options = ba_imaging::ContactSheetOptions {
        cols: cols as usize,
        border: gutter,
        label_scale,
        cell: Some((tile_width, tile_height)),
        max_pixels: u64::MAX,
        title: title.map(str::to_string),
        label_position,
        alpha,
        hero_top,
        ..ba_imaging::ContactSheetOptions::default()
    };
    ba_imaging::compose_contact_sheet_rgb8(rgb_tiles, &options, out).map_err(|e| {
        CommandError::new(
            ErrorCode::BlenderError,
            format!("Could not compose contact sheet: {e}"),
        )
    })
}

/// Timeline markers as (frame, name), sorted by frame (stable for equal frames).
fn timeline_markers(eng: &NativeEngine) -> Vec<(i32, String)> {
    let mut markers = Vec::new();
    for i in 0..4096 {
        let Some(frame) = rna_i32(eng, &format!("scene.timeline_markers[{i}].frame")) else {
            break;
        };
        let name = rna_str(eng, &format!("scene.timeline_markers[{i}].name")).unwrap_or_default();
        markers.push((frame, name));
    }
    markers.sort_by_key(|m| m.0);
    markers
}

/// Name of the last marker at or before frame (None before the first marker or when the
/// marker is unnamed, so the tile keeps its frame label).
fn marker_label(markers: &[(i32, String)], frame: i32) -> Option<String> {
    markers
        .iter()
        .rev()
        .find(|(f, _)| *f <= frame)
        .map(|(_, name)| name.clone())
        .filter(|name| !name.is_empty())
}

/// Resolve per-tile labels: explicit 'labels' (validated against the tile count), else
/// marker names when 'labels_from_markers' is set, else none (the tile's default label). A tile
/// without a frame (a plain image) has no marker label.
fn resolve_labels(
    params: &Value,
    frames: &[Option<i32>],
    markers: impl FnOnce() -> Vec<(i32, String)>,
) -> Result<Vec<Option<String>>, CommandError> {
    let from_markers = get_bool(params, "labels_from_markers")?.unwrap_or(false);
    match params.get("labels") {
        None | Some(Value::Null) => {}
        Some(value) => {
            let Some(array) = value.as_array() else {
                return Err(invalid(
                    "'labels' must be an array of strings",
                    "Pass one label per rendered frame, e.g. {\"frames\": [1, 2], \"labels\": [\"18mm wide\", \"85mm portrait\"]}.",
                ));
            };
            if array.len() != frames.len() {
                return Err(invalid(
                    format!(
                        "'labels' has {} entries but the contact sheet has {} tiles",
                        array.len(),
                        frames.len(),
                    ),
                    format!(
                        "Pass exactly {} labels, in the same order as 'frames' (or the frames sampled by 'count').",
                        frames.len()
                    ),
                ));
            }
            let mut labels = Vec::with_capacity(array.len());
            for (i, item) in array.iter().enumerate() {
                let Some(s) = item.as_str() else {
                    return Err(invalid(
                        format!("labels[{}] is not a string", i),
                        "Every entry in 'labels' must be a JSON string (use \"\" to keep the frame number).",
                    ));
                };
                if s.chars().count() > MAX_LABEL_CHARS {
                    return Err(invalid(
                        format!(
                            "labels[{}] is longer than {} characters",
                            i, MAX_LABEL_CHARS
                        ),
                        "Shorten the label; long labels are clipped to the tile width anyway.",
                    ));
                }
                labels.push(Some(s.to_string()).filter(|s| !s.is_empty()));
            }
            return Ok(labels);
        }
    }
    if from_markers {
        let markers = markers();
        return Ok(frames
            .iter()
            .map(|f| f.and_then(|f| marker_label(&markers, f)))
            .collect());
    }
    Ok(vec![None; frames.len()])
}

fn gcd(a: i64, b: i64) -> i64 {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TilePlanMode {
    /// One `ba_render_anim` call over a contiguous stepped range.
    Anim,
    /// One `ba_render_anim` call per requested frame (non-uniform lists).
    PerFrame,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct TilePlan {
    mode: TilePlanMode,
    start: i32,
    end: i32,
    step: i32,
    /// Frames actually rendered by the animation call (Anim) or the requested list (PerFrame).
    rendered: Vec<i32>,
}

/// Plan how to render a contact-sheet frame list with as few `RE_RenderAnim` calls as possible.
///
/// Uniform lists map exactly to one stepped range. Non-uniform lists use the gcd of the gaps
/// when the number of extra frames stays small (<= 4x requested), otherwise one call per frame.
/// A frame-list C primitive (`ba_render_frames`) would make every list a single call.
fn plan_tiles(frames: &[i32]) -> TilePlan {
    let mut sorted = frames.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    if sorted.len() <= 1 {
        let f = frames.first().copied().unwrap_or(1);
        return TilePlan {
            mode: TilePlanMode::Anim,
            start: f,
            end: f,
            step: 1,
            rendered: vec![f],
        };
    }
    let delta = |a: i32, b: i32| i64::from(b) - i64::from(a);
    let base_step = delta(sorted[0], sorted[1]);
    let uniform = base_step > 0 && sorted.windows(2).all(|w| delta(w[0], w[1]) == base_step);
    if uniform && let Ok(step) = i32::try_from(base_step) {
        return TilePlan {
            mode: TilePlanMode::Anim,
            start: sorted[0],
            end: *sorted.last().unwrap(),
            step,
            rendered: sorted,
        };
    }

    let mut g = 0i64;
    for pair in sorted.windows(2) {
        g = gcd(g, delta(pair[0], pair[1]));
    }
    let span = delta(sorted[0], *sorted.last().unwrap());
    if g > 0 {
        let rendered_count = span / g + 1;
        if rendered_count <= (sorted.len() as i64) * 4
            && let Ok(step) = i32::try_from(g)
        {
            let mut rendered = Vec::with_capacity(rendered_count as usize);
            let last = i64::from(*sorted.last().unwrap());
            let mut f = i64::from(sorted[0]);
            while f <= last {
                if let Ok(frame) = i32::try_from(f) {
                    rendered.push(frame);
                }
                f += g;
            }
            return TilePlan {
                mode: TilePlanMode::Anim,
                start: sorted[0],
                end: *sorted.last().unwrap(),
                step,
                rendered,
            };
        }
    }

    TilePlan {
        mode: TilePlanMode::PerFrame,
        start: frames[0],
        end: frames[0],
        step: 1,
        rendered: frames.to_vec(),
    }
}

// --------------------------------------------------------------------------- //
// Engine / preview-mode selection
// --------------------------------------------------------------------------- //

const PREVIEW_MAX_EDGE: i32 = 960;

/// Default blocking resolution for `workbench` / `wireframe` presets when
/// explicit `width`/`height` are omitted: preserves the scene's aspect ratio
/// with the longest edge scaled down to `PREVIEW_MAX_EDGE` (e.g. `1920x1080`
/// and `1280x720` both become `960x540`). Smaller scenes keep their own size.
fn preview_default_size(scene_w: i32, scene_h: i32) -> (i32, i32) {
    let w = scene_w.max(RES_MIN);
    let h = scene_h.max(RES_MIN);
    let max_edge = w.max(h);
    if max_edge <= PREVIEW_MAX_EDGE {
        return (w, h);
    }
    let scale = f64::from(PREVIEW_MAX_EDGE) / f64::from(max_edge);
    let out_w = (f64::from(w) * scale).round() as i32;
    let out_h = (f64::from(h) * scale).round() as i32;
    (out_w.max(RES_MIN), out_h.max(RES_MIN))
}

fn mode_engine(mode: &str, simplify_override: Option<i32>) -> Result<(String, i32), CommandError> {
    let (engine, simplify) = match mode {
        "workbench" | "wireframe" => ("BLENDER_WORKBENCH", 0),
        "eevee_fast" => ("BLENDER_EEVEE", 0),
        "eevee_full" => ("BLENDER_EEVEE", SIMPLIFY_OFF),
        other => {
            return Err(invalid(
                format!("Unknown preset '{}'", other),
                format!("Use one of: {}.", PREVIEW_MODES.join(", ")),
            ));
        }
    };
    Ok((engine.to_string(), simplify_override.unwrap_or(simplify)))
}

// --------------------------------------------------------------------------- //
// Frame sampling
// --------------------------------------------------------------------------- //

/// Resolve `frames`, or `count` evenly sampled frames across `frame_start..frame_end`.
fn resolve_frames(
    params: &Value,
    default_start: i32,
    default_end: i32,
) -> Result<Vec<i32>, CommandError> {
    if let Some(value) = params.get("frames") {
        let Some(array) = value.as_array() else {
            return Err(invalid(
                "'frames' must be an array of integers",
                "Pass e.g. {\"frames\": [1, 12, 24, 36]}.",
            ));
        };
        if array.is_empty() {
            return Err(invalid(
                "'frames' must contain at least one frame",
                "Pass at least one integer frame number.",
            ));
        }
        let mut frames = Vec::with_capacity(array.len());
        for (i, item) in array.iter().enumerate() {
            let Some(n) = item.as_i64().and_then(|n| i32::try_from(n).ok()) else {
                return Err(invalid(
                    format!("frames[{}] is not an integer", i),
                    "Every entry in 'frames' must be a JSON integer.",
                ));
            };
            frames.push(n);
        }
        return Ok(frames);
    }

    let count = get_i32(params, "count")?.unwrap_or(1);
    check_range("count", count, 1, i32::MAX)?;
    let start = get_i32(params, "frame_start")?.unwrap_or(default_start);
    let end = get_i32(params, "frame_end")?.unwrap_or(default_end);
    if end < start {
        return Err(invalid(
            format!("frame_end ({}) must be >= frame_start ({})", end, start),
            "Swap the range bounds or leave them unset to use the scene range.",
        ));
    }
    if count == 1 {
        return Ok(vec![start]);
    }
    let span = i64::from(end) - i64::from(start);
    let mut frames = Vec::with_capacity(count as usize);
    for i in 0..count {
        let offset =
            (i128::from(i) * i128::from(span) + i128::from(count - 1) / 2) / i128::from(count - 1);
        let frame = i32::try_from(i64::from(start) + offset as i64).unwrap_or(end);
        if frames.last() != Some(&frame) {
            frames.push(frame);
        }
    }
    Ok(frames)
}

// --------------------------------------------------------------------------- //
// Rendering helpers
// --------------------------------------------------------------------------- //

#[allow(clippy::too_many_arguments)]
fn render_tiles(
    eng: &mut NativeEngine,
    engine: Option<&str>,
    frames: &[i32],
    width: i32,
    height: i32,
    samples: i32,
    simplify_subdiv: i32,
) -> Result<(Vec<RgbaImage>, Vec<f64>), CommandError> {
    denoise::render(eng, engine, |eng| {
        render_tiles_cb_with(
            eng,
            engine,
            frames,
            width,
            height,
            samples,
            simplify_subdiv,
            on_timed_frame,
            false,
        )
    })
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "farm"), allow(dead_code))]
fn render_tiles_cb(
    eng: &mut NativeEngine,
    engine: Option<&str>,
    frames: &[i32],
    width: i32,
    height: i32,
    samples: i32,
    simplify_subdiv: i32,
    frame_cb: FrameCb,
) -> Result<(Vec<RgbaImage>, Vec<f64>), CommandError> {
    render_tiles_cb_with(
        eng,
        engine,
        frames,
        width,
        height,
        samples,
        simplify_subdiv,
        frame_cb,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn render_tiles_cb_with(
    eng: &mut NativeEngine,
    engine: Option<&str>,
    frames: &[i32],
    width: i32,
    height: i32,
    samples: i32,
    simplify_subdiv: i32,
    frame_cb: FrameCb,
    restore_frame: bool,
) -> Result<(Vec<RgbaImage>, Vec<f64>), CommandError> {
    ensure_render_device(eng, engine)?;
    let initial_frame = eng.frame();
    let total = frames.len() as i32;
    let mut images: Vec<RgbaImage> = Vec::with_capacity(frames.len());
    FRAME_MARKS.with(|m| m.borrow_mut().clear());
    COMPLETED_FRAMES.with(|f| f.borrow_mut().clear());
    let start = Instant::now();
    for &frame in frames {
        if super::jobs::is_cancelled() {
            return Err(cancelled_render());
        }
        let out = native_render_one_with(
            eng,
            engine,
            Some(frame),
            width,
            height,
            100,
            samples,
            simplify_subdiv,
            None,
            restore_frame,
        )?;
        images.push(RgbaImage {
            width: out.width,
            height: out.height,
            data: out.rgba,
        });
        let done = images.len() as i32;
        frame_cb(frame, done, total, done as f32 / total.max(1) as f32);
    }
    if !restore_frame && eng.frame() != initial_frame {
        let _ = eng.frame_set(initial_frame);
    }
    let marks = FRAME_MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
    Ok((images, frame_intervals(start, &marks)))
}

fn find_anim_file(dir: &Path, prefix: &str, frame: i32) -> Option<PathBuf> {
    for entry in std::fs::read_dir(dir).ok()?.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        // Match using Path::file_stem so both extensionless ("tile_0001") and
        // extension-bearing ("tile_0001.tga", "tile_0001.png") outputs resolve.
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if let Some(suffix) = stem.strip_prefix(prefix)
            && suffix.parse::<i64>().ok() == Some(frame as i64)
        {
            return Some(path);
        }
    }
    None
}

pub(crate) const ALL_BLACK_WARNING: &str = "all_black: rendered frame is completely black (max_luma == 0); check scene lights, world/sky illumination, camera aim/clipping, and occlusion.";

// Default display dither (intensity 1.0) adds at most 0.0033 before 8-bit rounding, so a
// zero-light black frame can lift a fraction of pixels by one 8-bit step (1/255) while its
// mean luma stays well below half a step. A genuinely lit frame is not this dark on average.
const DITHER_BLACK_MAX_LUMA: f64 = 1.0 / 255.0;
const DITHER_BLACK_MAX_MEAN_LUMA: f64 = 0.5 / 255.0;

pub(crate) fn is_all_black_luma(max_luma: f64, mean_luma: f64) -> bool {
    max_luma <= DITHER_BLACK_MAX_LUMA && mean_luma <= DITHER_BLACK_MAX_MEAN_LUMA
}

pub(crate) fn all_black_warning_from_stats(stats: &Value) -> Option<&'static str> {
    let w = stats.get("width").and_then(Value::as_u64).unwrap_or(0);
    let h = stats.get("height").and_then(Value::as_u64).unwrap_or(0);
    let max_luma = stats.get("max_luma").and_then(Value::as_f64)?;
    let mean_luma = stats
        .get("mean_luma")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    (w > 0 && h > 0 && is_all_black_luma(max_luma, mean_luma)).then_some(ALL_BLACK_WARNING)
}

fn image_stats_json(path: &Path) -> Result<Value, CommandError> {
    let stats = ba_imaging::compute_image_stats(path).map_err(|e| {
        CommandError::new(
            ErrorCode::BlenderError,
            format!("Could not decode rendered image {}: {}", path.display(), e),
        )
        .with_hint("Keep observations as PNG or JPEG so luminance statistics are available.")
    })?;
    serde_json::to_value(stats).map_err(|e| {
        CommandError::new(
            ErrorCode::InternalError,
            format!("Could not serialise image statistics: {}", e),
        )
    })
}

/// Rounded to `digits` decimals, -0 made 0.
fn rounded(v: f64, digits: i32) -> f64 {
    let f = 10f64.powi(digits);
    (v * f).round() / f + 0.0
}

/// render.frame's `reference` result: how the reference was fitted, the global numbers (px to
/// 0.1, scale to 1e-4, degrees to 0.01, luma and RGB to 0.001) and the 4 x 4 grid as row-major
/// columns (shift and edge distance to whole px, a cell's match being accurate to about a
/// quarter pixel; luma difference to 0.01).
fn reference_json(r: &ba_imaging::align::ReferenceComparison) -> Value {
    use ba_imaging::align::{Geometry, Residual};

    let px = |p: [f64; 2]| json!([rounded(p[0], 1), rounded(p[1], 1)]);
    let dist = |d: Option<f64>| d.map(|d| rounded(d, 1));
    let rgb = |c: [f64; 3]| json!(c.map(|v| rounded(v, 3)));
    let c = &r.comparison;
    let g = &c.guide;
    let mut guide = json!({
        "geometry": g.geometry,
        "inliers": g.inliers,
        "target_luma": rounded(c.luma_mean[1], 4),
        "residual": g.residual,
        "mae8": rounded(g.mae8, 2),
    });
    if r.fit.aspect_differs {
        guide["reference_crop"] = json!(r.fit.crop);
    }
    if let Some(overlap) = g.edge_overlap {
        guide["edge_overlap"] = json!(rounded(overlap, 3));
    }
    if g.geometry == Geometry::Offset {
        guide["if_camera"] = json!("camera.fit({reference,render,apply:true})");
        guide["to_ref"] = json!({
            "shift_px": px(c.transform.shift),
            "scale": rounded(c.transform.scale, 4),
            "cw_deg": rounded(c.transform.rotation_deg, 2),
        });
    } else if g.geometry == Geometry::Ambiguous
        && matches!(g.residual, Residual::Mixed | Residual::Coherent)
    {
        guide["if_camera"] = json!("camera.fit({points,apply:true})");
    }
    if let Some(ev) = g.ev_approx {
        guide["to_ref"]["ev_approx"] = json!(rounded(ev, 2));
    }
    if let Some(rgb) = g.cast_rgb8 {
        guide["to_ref"]["cast_rgb8"] = json!(rgb);
    }
    if let Some(contrast) = g.contrast_x {
        guide["to_ref"]["contrast_x"] = json!(rounded(contrast, 2));
    }
    if let Some(pair) = r.detail8 {
        guide["detail8"] = json!(pair.map(|v| rounded(v, 2)));
    }
    if r.detail8.is_some() || g.residual == Residual::Fine {
        guide["check"] = json!("samples vs texture");
    }
    if let Some(hot) = &g.hotspot {
        guide["hotspot"] = json!({
            "crop_px": hot.crop_px,
            "mae8": rounded(hot.mae8, 2),
            "to_ref_rgb8": hot.to_ref_rgb8,
        });
    }
    json!({
        "guide": guide,
        "width": r.fit.source[0],
        "height": r.fit.source[1],
        "crop": r.fit.crop,
        "scale": rounded(r.fit.scale, 4),
        "aspect_differs": r.fit.aspect_differs,
        "global": {
            "shift_px": px(c.transform.shift),
            "scale": rounded(c.transform.scale, 4),
            "rotation_deg": rounded(c.transform.rotation_deg, 2),
            "edge_distance_px": dist(c.edge_distance),
            "luma_mean": {"render": rounded(c.luma_mean[0], 3), "reference": rounded(c.luma_mean[1], 3)},
            "rgb_mean": {"render": rgb(c.rgb_mean[0]), "reference": rgb(c.rgb_mean[1])},
        },
        "regions": {
            "shift_px": c.regions.iter().map(|g| json!([rounded(g.shift[0], 0), rounded(g.shift[1], 0)])).collect::<Vec<_>>(),
            "luma_diff": c.regions.iter().map(|g| rounded(g.luma_diff, 2)).collect::<Vec<_>>(),
            "edge_distance_px": c.regions.iter().map(|g| g.edge_distance.map(|d| rounded(d, 0))).collect::<Vec<_>>(),
        },
    })
}

/// A result's `preview`: the image a model is handed (MCP attaches it).
fn preview_object(path: &Path, mime: &str, width: u32, height: u32, bytes: u64) -> Value {
    json!({
        "path": path.to_string_lossy(),
        "mime": mime,
        "width": width,
        "height": height,
        "bytes": bytes,
    })
}

/// The result's `preview` for the image written at `out`: `bytes`, a `mime` image of `width` x
/// `height`, in the session's scratch directory, named after its content, so a new render has a new
/// path and the same pixels the same one. Each output path keeps only its latest preview (the
/// older ones are removed), so a session holds at most one per path it writes, and they go with
/// the directory when the session ends.
fn preview_file(
    ctx: &CommandContext<'_>,
    out: &Path,
    mime: &str,
    (width, height): (u32, u32),
    bytes: &[u8],
) -> Result<Value, CommandError> {
    let hash = |value: &dyn Fn(&mut std::collections::hash_map::DefaultHasher)| {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        value(&mut hasher);
        std::hash::Hasher::finish(&hasher)
    };
    let slot = format!("preview-{:016x}-", hash(&|h| std::hash::Hash::hash(out, h)));
    let name = format!(
        "{slot}{:016x}.{}",
        hash(&|h| std::hash::Hasher::write(h, bytes)),
        ba_imaging::model_image_extension(mime)
    );
    let path = ctx.state.scratch_dir.join(&name);
    if let Ok(entries) = std::fs::read_dir(&ctx.state.scratch_dir) {
        for entry in entries.flatten() {
            let file = entry.file_name();
            let file = file.to_string_lossy();
            if file.starts_with(&slot) && file != name {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }
    write_bytes(&path, bytes)?;
    Ok(preview_object(
        &path,
        mime,
        width,
        height,
        bytes.len() as u64,
    ))
}

/// The `preview` of the image written at `out`, made into a model image.
fn write_preview(
    ctx: &CommandContext<'_>,
    out: &Path,
    image: Result<ba_imaging::ModelImage, String>,
) -> Result<Value, CommandError> {
    let image = image.map_err(|e| {
        CommandError::new(
            ErrorCode::InternalError,
            format!("Could not make the preview: {e}"),
        )
    })?;
    preview_file(
        ctx,
        out,
        image.mime,
        (image.width, image.height),
        &image.bytes,
    )
}

/// The `preview` of a written JPEG or RGB PNG (`mime`) of `bytes` bytes: its bytes when they reach
/// a model as they are, else a model image of it.
fn preview_of_file(
    ctx: &CommandContext<'_>,
    path: &Path,
    mime: &str,
    bytes: u64,
) -> Result<Value, CommandError> {
    let (width, height) = ba_imaging::image_dimensions(path).map_err(|e| {
        CommandError::new(
            ErrorCode::BlenderError,
            format!("Could not read the written image: {e}"),
        )
    })?;
    if ba_imaging::reaches_model_unchanged(mime, width, height, bytes, false) {
        let written = std::fs::read(path).map_err(|e| {
            io_err(
                format!("Could not read the written image {}: {e}", path.display()),
                "",
            )
        })?;
        return preview_file(ctx, path, mime, (width, height), &written);
    }
    write_preview(ctx, path, ba_imaging::model_image_file(path))
}

/// An error from a private staging path, as the destination it would have been published to: the
/// caller asked for that path, and a refusal that names an internal staging name tells it nothing
/// about the file it asked for.
fn rebase_path_in_error(
    mut error: CommandError,
    staging: &Path,
    destination: &Path,
) -> CommandError {
    let from = staging.to_string_lossy().into_owned();
    let to = destination.to_string_lossy().into_owned();
    fn rebase_value(value: &mut Value, from: &str, to: &str) {
        match value {
            Value::String(text) => *text = text.replace(from, to),
            Value::Array(items) => {
                for item in items {
                    rebase_value(item, from, to);
                }
            }
            Value::Object(fields) => {
                for item in fields.values_mut() {
                    rebase_value(item, from, to);
                }
            }
            _ => {}
        }
    }
    error.message = error.message.replace(&from, &to);
    error.fix_hint = error.fix_hint.map(|hint| hint.replace(&from, &to));
    if let Some(details) = error.details.as_mut() {
        rebase_value(details, &from, &to);
    }
    error
}

// --------------------------------------------------------------------------- //
// render.frame
// --------------------------------------------------------------------------- //

struct FrameFiles {
    frame: i32,
    format: String,
    out: PathBuf,
    reference: Option<PathBuf>,
}

/// PNG is written literally by Rust. Blender's still writer can expand
/// frame markers in JPEG and EXR paths, bypassing our file identity check.
pub fn check_still_path(out: &Path, format: &str) -> Result<(), CommandError> {
    if matches!(format, "JPEG" | "OPEN_EXR" | "OPEN_EXR_MULTILAYER")
        && out.as_os_str().as_encoded_bytes().contains(&b'#')
    {
        return Err(invalid(
            "JPEG and EXR still paths cannot contain '#'.",
            "Use a literal frame number or render.sequence.",
        ));
    }
    Ok(())
}

/// Resolve the actual name, including directory and extension defaults.
/// Check before leasing a renderer and again at the point of use. A file
/// identity check handles symlinks, hard links and case-insensitive paths.
fn frame_files(
    ctx: &CommandContext<'_>,
    params: &Value,
    preview: bool,
) -> Result<FrameFiles, CommandError> {
    let frame = get_i32(params, "frame")?.unwrap_or_else(|| current_frame(ctx.engine));
    let format = match get_str(params, "file_format")? {
        Some(format) => format.to_owned(),
        None if preview => "PNG".into(),
        None => rna_str(ctx.engine, "scene.render.image_settings.file_format")
            .unwrap_or_else(|| "PNG".into()),
    };
    if !ALLOWED_FORMATS.contains(&format.as_str()) {
        return Err(invalid(
            format!("Unsupported file_format '{}'", format),
            format!("Pass file_format, one of: {}.", ALLOWED_FORMATS.join(", ")),
        ));
    }
    let out = resolve_output(
        get_out_param(params)?,
        "frame",
        frame,
        &format,
        &ctx.state.scratch_dir,
    );
    check_still_path(&out, &format)?;
    let reference = get_str(params, "reference")?.map(abs_path);
    if let Some(path) = &reference {
        // Creating a missing `dir` can make `dir/../target` a live alias
        // after the check. Only traverse `..` through existing directories.
        if out
            .ancestors()
            .any(|dir| dir.ends_with("..") && !dir.is_dir())
        {
            return Err(invalid(
                "Cannot check the reference through an unresolved '..' in the output path.",
                "Use a direct path to a different output file.",
            ));
        }
        let missing = |error: String| {
            CommandError::new(ErrorCode::NotFound, format!("reference: {error}"))
                .with_hint("Pass the path of a PNG or JPEG image to compare the render with.")
        };
        if path == &out
            || (out
                .try_exists()
                .map_err(|e| io_err(e.to_string(), "Check the output path."))?
                && ba_supervisor::liveness::locked_at(
                    &std::fs::File::open(path)
                        .map_err(|e| missing(format!("{}: {e}", path.display())))?,
                    &out,
                ))
        {
            return Err(invalid(
                "The render output would overwrite its reference image.",
                "Choose a different output path.",
            ));
        }
        ba_imaging::image_dimensions(path).map_err(missing)?;
    }
    Ok(FrameFiles {
        frame,
        format,
        out,
        reference,
    })
}

fn overlay_active(ctx: &CommandContext<'_>) -> bool {
    ctx.state.blood_scene.as_ref().is_some_and(|bs| {
        bs.overlay.has_liquids()
            || bs.overlay.has_materialized_objects()
            || bs.overlay.has_garments()
    })
}

/// Solve and flush every requested frame of any live Blood `s.snow(...)` or
/// `s.liquid(...)` source into its `.bsnow`/`BFLUID01` cache directory and ensure
/// `BASIMSRC` plus its fake-user materials are recorded on the active scene
/// before rendering, dispatching to the GPU replica worker, or packing for the
/// farm.
pub(crate) fn ensure_live_sim_frames(
    ctx: &mut CommandContext<'_>,
    frames: &[i32],
) -> Result<(), CommandError> {
    if frames.is_empty()
        || !ctx
            .state
            .blood_scene
            .as_ref()
            .is_some_and(|bs| bs.overlay.has_snow() || bs.overlay.has_liquids())
    {
        return Ok(());
    }
    let Some(bs) = ctx.state.blood_scene.as_mut() else {
        return Ok(());
    };
    let changed =
        ba_ffi::engine_ensure_sim_frames(ctx.engine, &mut bs.overlay, frames).map_err(|err| {
            CommandError::new(
                ErrorCode::BlenderError,
                format!("Could not solve/cache Blood simulation frames: {err}"),
            )
        })?;
    if changed {
        ctx.engine.flush_deferred().map_err(render_err)?;
    }
    Ok(())
}

/// Refuse a render that plays the saved document over several frames when a live
/// Blood source could only stand still in it.
pub(crate) fn refuse_unplayable_sims(ctx: &CommandContext<'_>) -> Result<(), CommandError> {
    let what = match ctx.state.blood_scene.as_ref().map(|bs| &bs.overlay) {
        Some(overlay) if overlay.has_garments() => "garments and cloths",
        Some(overlay) if overlay.has_uncacheable_sims() => "rain, smoke or replayed fluid",
        _ => return Ok(()),
    };
    Err(CommandError::new(
        ErrorCode::InvalidState,
        format!(
            "render.sequence and farm renders cannot see the {what} of the session's Blood script"
        ),
    )
    .with_hint("Render on this machine with ba run --frames, or s.render_sequence in the script."))
}

fn requested_sheet_frames(eng: &NativeEngine, params: &Value) -> Result<Vec<i32>, CommandError> {
    let scene_start = rna_i32(eng, "scene.frame_start").unwrap_or(1);
    let scene_end = rna_i32(eng, "scene.frame_end").unwrap_or(250);
    let (chosen, _, _) = sheet_source(eng, params, scene_start, scene_end)?;
    let params = chosen.as_ref().unwrap_or(params);
    match plan_shot_tiles(eng, params, scene_start, scene_end)? {
        Some(plan) => Ok(plan.tiles.iter().map(|t| t.frame).collect()),
        None => resolve_frames(params, scene_start, scene_end),
    }
}

/// Puts the fluids, garments and cloths of a Blood script in place for `frame`. The caller restores
/// the document.
fn stage_overlay(ctx: &mut CommandContext<'_>, frame: i32) -> Result<(), CommandError> {
    if !overlay_active(ctx) {
        return Ok(());
    }
    let Some(bs) = ctx.state.blood_scene.as_mut() else {
        return Ok(());
    };
    let frame = frame.max(0) as u32;
    let failed = |m| CommandError::new(ErrorCode::BlenderError, m);
    let mut changed =
        ba_ffi::engine_materialize_overlay(ctx.engine, &mut bs.overlay, frame).map_err(failed)?;
    changed |= ba_ffi::engine_dress_garments(ctx.engine, &bs.overlay, frame).map_err(failed)?;
    if changed {
        ctx.engine.flush_deferred().map_err(render_err)?;
    }
    Ok(())
}

/// Render one frame at scene or per-call settings, or as a small fast preview (preset). PNG
/// outputs are re-encoded from raw pixels so the preview and stats need no extra render; other
/// formats are written by Blender directly.
pub fn handle_frame(ctx: &mut CommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    #[cfg(feature = "farm")]
    if ctx.state.active_remote_scene(ctx.engine).is_some() {
        return handle_frame_remote_pinned(ctx, params);
    }
    let checkpoint = ctx.engine.checkpoint();
    let prev_overlay_state = ctx
        .state
        .blood_scene
        .as_ref()
        .map(|bs| bs.overlay.save_materialized_state());
    let result = handle_frame_inner(ctx, params);
    let _ = ctx.engine.restore(&checkpoint);
    if let Some(state) = prev_overlay_state
        && let Some(bs) = ctx.state.blood_scene.as_mut()
    {
        bs.overlay.restore_materialized_state(state);
    }
    result
}

fn handle_frame_inner(ctx: &mut CommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    let started = Instant::now();
    let eng: &NativeEngine = ctx.engine;

    check_scene_guard(eng, get_str(params, "scene")?)?;
    let preset = get_str(params, "preset")?.unwrap_or("scene");
    let simplify_override = get_i32(params, "simplify_subdiv")?;
    if let Some(simplify) = simplify_override {
        check_range("simplify_subdiv", simplify, -1, 12)?;
    }
    // A preview preset picks engine and simplify and defaults to a small, cheap render.
    let preview = match preset {
        "scene" => None,
        mode => Some(mode_engine(mode, simplify_override)?),
    };
    if preview.is_some() {
        for key in ["engine", "file_format", "passes"] {
            if params.get(key).is_some() {
                return Err(invalid(
                    format!("'{key}' applies to preset scene only, not '{preset}'"),
                    format!("Drop '{key}', or pass preset scene to override it."),
                ));
            }
        }
    }
    let requested = match &preview {
        Some((engine, _)) => Some(engine.as_str()),
        None => get_str(params, "engine")?,
    };
    // The frame shim already scopes an engine override on every exit. Keep
    // explicit engine/preset requests on the normal device admission path.
    let canonical_req = requested.map(normalize_engine);
    let daemon_gpu_free = !eng.gpu_enabled()
        && !crate::render_executor::enabled()
        && super::gpu::has_daemon_session();
    let fallback = (!daemon_gpu_free && canonical_req == Some("BLENDER_EEVEE"))
        || (canonical_req.is_none()
            && rna_str(eng, "scene.render.engine").as_deref() == Some("BLENDER_EEVEE"));
    let engine = if fallback {
        Some("CYCLES")
    } else {
        frame_engine(requested, false)
    };
    if let Some(e) = engine
        && !ALLOWED_ENGINES.contains(&e)
    {
        return Err(invalid(
            format!("Unknown render engine '{}'", e),
            format!("Use one of: {}.", ALLOWED_ENGINES.join(", ")),
        ));
    }
    let simplify = match &preview {
        Some((_, simplify)) => *simplify,
        None => simplify_override.unwrap_or(-1),
    };
    let samples = match get_i32(params, "samples")? {
        Some(n) => n,
        None if fallback => rna_i32(eng, "scene.eevee.taa_render_samples")
            .filter(|n| *n > 0)
            .unwrap_or(64),
        None if preview.is_some() => 4,
        None => 0,
    };
    if samples != 0 {
        check_range("samples", samples, 1, SAMPLES_MAX)?;
    }

    let raw_scene_w = rna_i32(eng, "scene.render.resolution_x").unwrap_or(1920);
    let raw_scene_h = rna_i32(eng, "scene.render.resolution_y").unwrap_or(1080);
    let (scene_w, scene_h, scene_pct) = match preview {
        Some(_) if matches!(preset, "workbench" | "wireframe") => {
            let (pw, ph) = preview_default_size(raw_scene_w, raw_scene_h);
            (pw, ph, 100)
        }
        Some(_) => (320, 180, 100),
        None => (
            raw_scene_w,
            raw_scene_h,
            rna_i32(eng, "scene.render.resolution_percentage").unwrap_or(100),
        ),
    };
    let width = get_i32(params, "width")?.unwrap_or(scene_w);
    let height = get_i32(params, "height")?.unwrap_or(scene_h);
    check_range("width", width, RES_MIN, RES_MAX)?;
    check_range("height", height, RES_MIN, RES_MAX)?;
    let override_size = params.get("width").is_some() || params.get("height").is_some();
    let percentage =
        get_i32(params, "percentage")?.unwrap_or(if override_size { 100 } else { scene_pct });
    check_range("percentage", percentage, 1, PERCENTAGE_MAX)?;

    let FrameFiles {
        frame,
        format,
        out,
        reference,
    } = frame_files(ctx, params, preview.is_some())?;
    let parsed_passes = get_passes_param(params)?;
    if parsed_passes.is_some() && !matches!(format.as_str(), "OPEN_EXR" | "OPEN_EXR_MULTILAYER") {
        return Err(invalid(
            "'passes' requires file_format OPEN_EXR or OPEN_EXR_MULTILAYER",
            "Pass file_format: \"OPEN_EXR_MULTILAYER\" or omit 'passes'.",
        ));
    }
    let worker = get_str(params, "worker")?;
    let use_farm = get_bool(params, "farm")?.unwrap_or(false);
    let remote_worker = worker.is_some_and(|w| !ba_protocol::farm::is_home(w));
    #[cfg(feature = "farm")]
    let wants_farm = !worker.is_some_and(ba_protocol::farm::is_home)
        && (remote_worker || use_farm || crate::render_plan::skip_home());
    #[cfg(not(feature = "farm"))]
    if remote_worker || use_farm {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            "Farm unavailable. Available workers: home",
        )
        .with_details(json!({"reason":"farm_unavailable","available_workers":["home"]})));
    }
    #[cfg(feature = "farm")]
    let calibration = match get_str(params, "farm_calibration")?.unwrap_or("default") {
        "default" => ba_protocol::farm::Calibration::Default,
        "strict" => ba_protocol::farm::Calibration::Strict,
        "off" => ba_protocol::farm::Calibration::Off,
        _ => {
            return Err(invalid(
                "Unknown farm calibration",
                "Choose default, strict or off.",
            ));
        }
    };
    #[cfg(feature = "farm")]
    let (ext_sources, bake_actors) = farm::parse_ext_options(params)?;
    #[cfg(feature = "farm")]
    let wait_for_worker = !get_bool(params, "no_wait")?.unwrap_or(false);
    #[cfg(feature = "farm")]
    if wants_farm {
        if preview.is_some() {
            return Err(invalid(
                format!("Farm rendering requires preset 'scene', not '{preset}'"),
                "Pass preset 'scene' (the default) with CYCLES, or omit --worker/--farm.",
            ));
        }
        if !matches!(format.as_str(), "PNG" | "OPEN_EXR" | "OPEN_EXR_MULTILAYER") {
            return Err(invalid(
                format!(
                    "Farm rendering supports PNG, OPEN_EXR and OPEN_EXR_MULTILAYER, not {format}"
                ),
                "Pass file_format PNG, OPEN_EXR or OPEN_EXR_MULTILAYER, or omit --worker/--farm.",
            ));
        }
    }
    #[cfg(feature = "farm")]
    let _publication = wants_farm.then(crate::render_plan::PublicationScope::new);
    #[cfg(feature = "farm")]
    let mut farm_report = farm::Report::default();
    #[cfg(feature = "farm")]
    let mut farm_device: Option<String> = None;
    #[cfg(feature = "farm")]
    let mut farm_dispatched = false;
    #[cfg_attr(not(feature = "farm"), allow(unused_mut))]
    let mut rendered_here = true;
    stage_overlay(ctx, frame)?;
    ensure_live_sim_frames(ctx, &[frame])?;
    ensure_cycles_default_device(ctx, engine)?;
    let engine_source = if preview.is_some() {
        format!("preset {preset}")
    } else if params.get("engine").is_some_and(|v| !v.is_null()) {
        "the engine parameter".to_string()
    } else {
        "the scene's engine".to_string()
    };
    LAST_PREVIEW_BACKEND.set(None);
    let device = DeviceOverride::apply(ctx, params, engine, &engine_source)?;
    let _denoise_param = DenoiseParamGuard::apply(get_bool(params, "denoise")?);
    let isolate = isolate::IsolateGuard::apply(ctx.engine, params)?;
    let parsed_view = params
        .get("view")
        .map(|value| View::parse(value, "view"))
        .transpose()?;
    let view = parsed_view
        .as_ref()
        .map(|v| {
            let camera = ViewCamera::new(ctx.engine)?;
            camera.aim(ctx.engine, v)?;
            Ok::<_, CommandError>(camera)
        })
        .transpose()?;
    let (mut camera_name, mut camera_source) = if view.is_some() {
        (None, Some("view"))
    } else {
        camera_used(ctx.engine, params, frame)?
    };
    let auto_camera = camera_source.is_none();
    let camera = if auto_camera {
        let name = first_scene_camera(ctx.engine)?.ok_or_else(|| {
            CommandError::new(ErrorCode::InvalidState, "The scene has no camera")
                .with_hint("Add a camera or pass view:{location:[0,-5,2],target:[0,0,0]}.")
        })?;
        let guard = CameraOverride::through(ctx.engine, &name)?;
        camera_name = Some(name);
        camera_source = Some("override");
        Some(guard)
    } else {
        CameraOverride::apply(ctx.engine, params)?
    };
    let _bloom = bloom::Bloom::apply(params)?;
    let _compositor = CpuCompositor::apply(ctx.engine, engine)?;
    let film = FilmOverride::apply(ctx.engine, params)?;
    let _wireframe = WireframeGuard::apply(preset == "wireframe" || WIREFRAME_MODE.get());
    let channels = match rna_str(ctx.engine, "scene.render.image_settings.color_mode").as_deref() {
        Some("BW") => ba_imaging::PngChannels::Grey,
        Some("RGBA") => ba_imaging::PngChannels::Rgba,
        _ => ba_imaging::PngChannels::Rgb,
    };
    let attach = get_str(params, "attach")?.unwrap_or("full");
    let mut dirs = crate::file_rollback::CreatedDirs::default();
    if let Some(parent) = out.parent() {
        dirs.create(parent).map_err(|error| {
            io_err(
                format!(
                    "Could not create output directory {}: {error}",
                    parent.display()
                ),
                "Check that the path is writable and the disk has space.",
            )
        })?;
    }
    let mut exr_receipt = None;
    let border = window::border(ctx.engine);
    let crop = rna_bool(ctx.engine, "scene.render.use_crop_to_border") == Some(true);
    let mut measured = None;
    // Both native and Rust writers target a private sibling. Only publish
    // after decoding, reference checks, preview preparation and style checks.
    let temp = TempFile(unique_path(
        out.parent().unwrap_or(Path::new(".")),
        ".baku-render",
    ));
    let color_depth = rna_str(ctx.engine, "scene.render.image_settings.color_depth")
        .unwrap_or_else(|| "8".into());
    #[cfg(feature = "farm")]
    let local_fluid = if wants_farm {
        None
    } else {
        super::source::local(ctx.engine, params)?
    };
    #[cfg(feature = "farm")]
    let fluid = local_fluid
        .as_ref()
        .filter(|_| format != "PNG" || color_depth == "16" || engine.is_some_and(|e| e != "CYCLES"))
        .map(|f| f.bind(ctx.engine, frame))
        .transpose()
        .map_err(super::source::error)?;
    let want_cam_sidecar = format == "PNG"
        && !out.starts_with(&ctx.state.scratch_dir)
        && !ba_core::cam_sidecar::is_internal_staging_file(&out);
    let mut pre_cam_sidecar: Option<ba_core::cam_sidecar::CamSidecar> = None;
    let mut pre_model_image: Option<Result<ba_imaging::ModelImage, String>> = None;
    #[cfg(feature = "farm")]
    let farm_outcome = if wants_farm {
        if let Some(target_engine) = engine
            && rna_str(ctx.engine, "scene.render.engine").as_deref() != Some(target_engine)
        {
            ctx.engine
                .rna_set_str("scene.render.engine", target_engine)
                .map_err(|e| {
                    CommandError::new(
                        ErrorCode::BlenderError,
                        format!("Could not set render engine to {target_engine}: {e}"),
                    )
                })?;
        }
        if rna_str(ctx.engine, "scene.render.image_settings.file_format").as_deref()
            != Some(format.as_str())
        {
            set_format(ctx.engine, &format)?;
        }
        if let Some((canonical, _)) = &parsed_passes {
            set_scene_exr_passes_override(ctx.engine, canonical)?;
        }
        persist_live_sim_sources(ctx)?;
        if ba_core::dom::frame_data::has_bindings(ctx.engine.document()) {
            let _ = ba_ffi::actor::record_scene_extensions(ctx.engine);
        }
        let effective_samples = if samples != 0 {
            Some(samples)
        } else {
            rna_i32(ctx.engine, "scene.cycles.samples")
        };
        farm::run_frame(
            ctx,
            frame,
            [width, height, percentage],
            effective_samples,
            worker,
            use_farm,
            wait_for_worker,
            calibration,
            &ext_sources,
            bake_actors,
            &temp.0,
            &mut farm_report,
        )?
    } else {
        None
    };
    #[cfg(not(feature = "farm"))]
    let farm_outcome: Option<()> = None;
    #[cfg(feature = "farm")]
    if wants_farm && farm_outcome.is_none() {
        let reason = farm_report
            .ineligibility
            .as_ref()
            .and_then(|d| d["reason"].as_str())
            .unwrap_or("worker_unavailable");
        return Err(farm::cloud_only_error(reason, None, None));
    }
    let (image, render_ms, bytes, encoded) = if let Some(farm_res) = farm_outcome {
        #[cfg(feature = "farm")]
        {
            farm_dispatched = true;
            farm_device = farm_res.device;
            rendered_here = farm_res.rendered_here;
            super::gpu::release_slot();
            if matches!(format.as_str(), "OPEN_EXR" | "OPEN_EXR_MULTILAYER") {
                let canvas = [width, height]
                    .map(|x| (i64::from(x) * i64::from(percentage) / 100).max(1) as u32);
                exr_receipt =
                    Some(window::receipt(&temp.0, canvas, border, crop).map_err(|e| {
                        io_err(format!("EXR receipt: {e}"), "Check the render border.")
                    })?);
                let decoded = ba_imaging::read_exr_rgba_from_file(&temp.0, None)
                    .map_err(|e| io_err(format!("Could not read the farm EXR: {e}"), ""))?;
                let rgba = decoded.to_srgb8_rgba();
                let (w, h) = (rgba.width(), rgba.height());
                let len = std::fs::metadata(&temp.0)
                    .map_err(|e| io_err(format!("Could not stat {}: {e}", out.display()), ""))?
                    .len();
                (
                    RgbaImage {
                        width: w,
                        height: h,
                        data: rgba.into_raw(),
                    },
                    farm_res.render_ms,
                    len,
                    None,
                )
            } else {
                let png = std::fs::read(&temp.0).map_err(|e| {
                    io_err(
                        format!("Could not read the farm render {}: {e}", out.display()),
                        "",
                    )
                })?;
                let (w, h, data) = ba_imaging::decode_rgba8(&png)
                    .map_err(|e| io_err(format!("Could not decode the farm PNG: {e}"), ""))?;
                let len = png.len() as u64;
                (
                    RgbaImage {
                        width: w,
                        height: h,
                        data,
                    },
                    farm_res.render_ms,
                    len,
                    Some(png),
                )
            }
        }
        #[cfg(not(feature = "farm"))]
        {
            let () = farm_res;
            unreachable!()
        }
    } else if format == "PNG" && color_depth != "16" {
        let mut draw = |eng: &mut NativeEngine| {
            ensure_render_device(eng, engine)?;
            let mut captured = None;
            let out_frame = denoise::render(eng, engine, |eng| {
                let out_frame = native_render_one_with(
                    eng,
                    engine,
                    Some(frame),
                    width,
                    height,
                    percentage,
                    samples,
                    simplify,
                    None,
                    false,
                )?;
                if want_cam_sidecar {
                    captured = capture_frame_cam_sidecar(
                        eng,
                        frame,
                        camera_name.as_deref(),
                        parsed_view.as_ref(),
                        (width, height, percentage),
                        (out_frame.width, out_frame.height),
                        crop.then_some(border).flatten(),
                    );
                }
                Ok(out_frame)
            })?;
            pre_cam_sidecar = captured;
            Ok::<_, CommandError>((
                RgbaImage {
                    width: out_frame.width,
                    height: out_frame.height,
                    data: out_frame.rgba,
                },
                RenderResult {
                    render_ms: out_frame.render_ms,
                },
            ))
        };
        #[cfg(feature = "farm")]
        let (image, res) = match local_fluid.as_ref().filter(|_| fluid.is_none()) {
            Some(local) => local.render(ctx.engine, frame, draw)?,
            None => draw(ctx.engine)?,
        };
        #[cfg(not(feature = "farm"))]
        let (image, res) = draw(ctx.engine)?;
        super::gpu::release_slot();
        // Measure the immutable render buffer while the encoder streams a
        // sibling file. Nothing is published until the writer has joined.
        let preview_edge = if attach == "small" {
            512
        } else {
            ba_imaging::MODEL_IMAGE_MAX_EDGE
        };
        let want_parallel_preview = attach != "none" && reference.is_none();
        let alpha_png = channels == ba_imaging::PngChannels::Rgba;
        let (bytes, png) = std::thread::scope(|scope| {
            let writer = std::thread::Builder::new()
                .name("ba-png".into())
                .spawn_scoped(scope, || image.write_png(&temp.0, channels));
            let preview_job = want_parallel_preview
                .then(|| {
                    std::thread::Builder::new()
                        .name("ba-preview".into())
                        .spawn_scoped(scope, || {
                            ba_imaging::model_image_rgba8_capped(
                                image.width,
                                image.height,
                                &image.data,
                                alpha_png,
                                preview_edge,
                            )
                        })
                        .ok()
                })
                .flatten();
            measured = Some(image.stats_json(channels));
            let png_res = match writer {
                Ok(w) => w.join().map_err(|_| io_err("PNG writer panicked", ""))?,
                Err(_) => image.write_png(&temp.0, channels),
            };
            if let Some(pj) = preview_job
                && let Ok(model_img) = pj.join()
            {
                pre_model_image = Some(model_img);
            }
            png_res
        })
        .map_err(|e| rebase_path_in_error(e, &temp.0, &out))?;
        (image, res.render_ms, bytes, png)
    } else {
        let guard = SceneFormatGuard::capture(ctx.engine);
        set_format(ctx.engine, &format)?;
        set_use_file_extension(ctx.engine, false)?;
        let res = render_frame_raw(
            ctx.engine,
            engine,
            frame,
            width,
            height,
            percentage,
            samples,
            simplify,
            -1,
            &temp.0,
            parsed_passes.as_ref().map(|(_, extra)| extra.as_slice()),
        )
        .map_err(|error| rebase_path_in_error(error, &temp.0, &out))?;
        if matches!(format.as_str(), "OPEN_EXR" | "OPEN_EXR_MULTILAYER") {
            let canvas =
                [width, height].map(|x| (i64::from(x) * i64::from(percentage) / 100).max(1) as u32);
            exr_receipt =
                Some(window::receipt(&temp.0, canvas, border, crop).map_err(|e| {
                    io_err(format!("EXR receipt: {e}"), "Check the render border.")
                })?);
        }
        let display = if matches!(format.as_str(), "OPEN_EXR" | "OPEN_EXR_MULTILAYER" | "PNG") {
            let (rgba, w, h) = LAST_DISPLAY_RGBA
                .with(|slot| slot.borrow_mut().take())
                .ok_or_else(|| io_err("Missing EXR display pixels", ""))?;
            Some(RgbaImage {
                width: w,
                height: h,
                data: rgba,
            })
        } else {
            None
        };
        guard.restore(ctx.engine);
        super::gpu::release_slot();
        let missing = |e| {
            io_err(
                format!("Blender did not write {}: {e}", out.display()),
                "Check that the output directory is writable.",
            )
        };
        if let Some(image) = display {
            let bytes = std::fs::metadata(&temp.0).map_err(missing)?.len();
            (image, res.render_ms, bytes, None)
        } else {
            let jpeg = std::fs::read(&temp.0).map_err(missing)?;
            let (width, height, data) = ba_imaging::decode_rgba8(&jpeg)
                .map_err(|e| io_err(format!("Could not read the render: {e}"), ""))?;
            (
                RgbaImage {
                    width,
                    height,
                    data,
                },
                res.render_ms,
                jpeg.len() as u64,
                Some(jpeg),
            )
        }
    };

    #[cfg(feature = "farm")]
    if let Some(bound) = fluid {
        bound.finish(ctx.engine)?;
    }
    // Always measure against the full display image. Encode only the one
    // picture going back to the caller; a numeric trial makes no preview.
    let (width_px, height_px) = (image.width, image.height);
    let channels = match format.as_str() {
        "JPEG" => ba_imaging::PngChannels::Rgb,
        "OPEN_EXR" | "OPEN_EXR_MULTILAYER" if channels == ba_imaging::PngChannels::Grey => {
            ba_imaging::PngChannels::Rgb
        }
        _ => channels,
    };
    let alpha = channels == ba_imaging::PngChannels::Rgba;
    let stats = measured.unwrap_or_else(|| image.stats_json(channels))?;
    let compared = reference
        .as_deref()
        .map(|path| {
            ba_imaging::align::compare_with_reference(
                width_px,
                height_px,
                &image.data,
                alpha,
                path,
                attach == "full",
            )
            .map_err(|e| {
                CommandError::new(ErrorCode::ValidationError, format!("reference: {e}"))
                    .with_hint("Pass a PNG or JPEG image.")
            })
        })
        .transpose()?;
    let edge = if attach == "small" {
        512
    } else {
        ba_imaging::MODEL_IMAGE_MAX_EDGE
    };
    let mime = if format == "JPEG" {
        "image/jpeg"
    } else {
        "image/png"
    };
    let picture = if attach == "none" {
        None
    } else if let Some(composite) = compared.as_ref().and_then(|r| r.composite.as_ref()) {
        Some(write_preview(
            ctx,
            &out,
            ba_imaging::model_image_rgb8(composite),
        )?)
    } else if let Some(encoded) = encoded
        && width_px.max(height_px) <= edge
        && ba_imaging::reaches_model_unchanged(
            mime,
            width_px,
            height_px,
            bytes,
            alpha && ba_imaging::is_transparent(width_px, height_px, &image.data),
        )
    {
        Some(preview_file(
            ctx,
            &out,
            mime,
            (width_px, height_px),
            &encoded,
        )?)
    } else {
        let model_img = pre_model_image.unwrap_or_else(|| {
            ba_imaging::model_image_rgba8_capped(width_px, height_px, &image.data, alpha, edge)
        });
        Some(write_preview(ctx, &out, model_img)?)
    };
    let engine_name = engine
        .map(str::to_string)
        .unwrap_or_else(|| rna_str(ctx.engine, "scene.render.engine").unwrap_or_default());
    let (device_used, cpu_warning) = {
        let (local_dev, local_warn) =
            render_device_report(ctx.engine, &engine_name, params["device"].as_str());
        #[cfg(feature = "farm")]
        if let Some(remote_dev) = farm_device {
            (remote_dev, None)
        } else {
            (local_dev, local_warn)
        }
        #[cfg(not(feature = "farm"))]
        (local_dev, local_warn)
    };
    let cam_sidecar = if pre_cam_sidecar.is_some() {
        pre_cam_sidecar
    } else if want_cam_sidecar {
        capture_frame_cam_sidecar(
            ctx.engine,
            frame,
            camera_name.as_deref(),
            parsed_view.as_ref(),
            (width, height, percentage),
            (width_px, height_px),
            crop.then_some(border).flatten(),
        )
    } else {
        None
    };
    drop(_wireframe);
    drop(_denoise_param);
    film.restore(ctx.engine);
    let _ = (_compositor, _bloom);
    if let Some(camera) = camera {
        camera.restore(ctx.engine);
    }
    if let Some(view) = view {
        view.restore(ctx.engine);
    }
    if let Some(iso) = isolate {
        iso.restore(ctx.engine);
    }
    if let Some(device) = device {
        device.restore(ctx.engine);
    }
    let first_render_in_session = if rendered_here {
        let first = note_engine_render(&engine_name);
        note_gpu_backend(ctx.engine);
        first
    } else {
        false
    };
    let mut warnings: Vec<String> = Vec::new();
    extend_engine_warnings(ctx.engine, &mut warnings);
    #[cfg(feature = "farm")]
    warnings.extend(farm_report.warnings);
    if let Some(reason) = &cpu_warning
        && !warnings.iter().any(|seen| seen == reason)
    {
        warnings.push(reason.clone());
    }
    if let Some(warn) = all_black_warning_from_stats(&stats) {
        warnings.push(warn.to_owned());
    }

    let mut result = json!({
        "path": out.to_string_lossy(),
        "frame": frame,
        "width": width_px,
        "height": height_px,
        "bytes": bytes,
        "render_ms": round2(render_ms),
        "first_render_in_session": first_render_in_session,
        "elapsed_ms": ms_since(started),
        "file_format": format,
        "preset": preset,
        "engine": engine_name,
        "device": device_used,
        "camera": camera_name,
        "camera_source": camera_source,
        "stats": stats,
        "warnings": warnings,
    });
    if auto_camera {
        result["auto_camera"] = json!(camera_name);
    }
    if fallback {
        result["fallback_engine"] = json!("CYCLES");
    }
    if let Some(Value::Object(fields)) = exr_receipt {
        result.as_object_mut().unwrap().extend(fields);
    }
    if let Some(reason) = cpu_warning {
        result["device_fallback_reason"] = json!(reason);
    }
    if let Some(picture) = picture {
        result["preview"] = picture;
    }
    if let Some(compared) = compared {
        result["reference"] = reference_json(&compared);
    }
    // Samples rendered with: the override (or the preset's 4), else the scene's own.
    let samples_used = match engine_name.as_str() {
        _ if samples != 0 => Some(samples),
        "CYCLES" => rna_i32(ctx.engine, "scene.cycles.samples"),
        "BLENDER_EEVEE" => rna_i32(ctx.engine, "scene.eevee.taa_render_samples"),
        _ => None,
    };
    if let Some(samples) = samples_used {
        result["samples"] = json!(samples);
    }
    if preview.is_some() {
        result["simplify_subdiv"] = if simplify >= 0 {
            json!(simplify)
        } else {
            Value::Null
        };
    }
    if super::jobs::is_cancelled() {
        return Err(cancelled_render());
    }
    ba_protocol::platform::replace_file(&temp.0, &out).map_err(|e| {
        io_err(
            format!(
                "Could not publish the rendered {format} to {}: {e}",
                out.display()
            ),
            "Check that the output directory is writable and has free space.",
        )
    })?;
    dirs.commit();
    #[cfg(feature = "farm")]
    if farm_dispatched {
        let _ = crate::render_plan::published()?;
    }
    if let Some(sidecar) = &cam_sidecar {
        ba_core::cam_sidecar::write_cam_sidecar(&out, sidecar);
    }
    Ok(result)
}

// --------------------------------------------------------------------------- //
// render.contact_sheet
// --------------------------------------------------------------------------- //

/// Render a frame selection into one PNG grid with pixel-font frame labels.
///
/// Uniform and gcd-steppable selections are rendered by ONE `ba_render_anim` call; other
/// selections fall back to one call per frame. Tiles are TARGA_RAW rasters decoded and tiled
/// entirely in Rust.
pub fn handle_contact_sheet(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let started = Instant::now();
    if params.get("images").is_some_and(|v| !v.is_null()) {
        return contact_sheet_from_images(ctx, params, started);
    }
    let checkpoint = ctx.engine.checkpoint();
    let prev_overlay_state = ctx
        .state
        .blood_scene
        .as_ref()
        .map(|bs| bs.overlay.save_materialized_state());
    let result = handle_contact_sheet_scene(ctx, params, started);
    let _ = ctx.engine.restore(&checkpoint);
    if let Some(state) = prev_overlay_state
        && let Some(bs) = ctx.state.blood_scene.as_mut()
    {
        bs.overlay.restore_materialized_state(state);
    }
    result
}

fn handle_contact_sheet_scene(
    ctx: &mut CommandContext<'_>,
    params: &Value,
    started: Instant,
) -> Result<Value, CommandError> {
    let scene_start = rna_i32(ctx.engine, "scene.frame_start").unwrap_or(1);
    let scene_end = rna_i32(ctx.engine, "scene.frame_end").unwrap_or(250);
    let isolation = isolate::IsolateGuard::apply(ctx.engine, params)?;
    let mut implicit;
    let params = if let Some(guard) = &isolation
        && auto_isolate(params)
    {
        implicit = params.clone();
        implicit["targets"] = json!(guard.targets);
        &implicit
    } else {
        params
    };
    let (chosen, source, cameras) = sheet_source(ctx.engine, params, scene_start, scene_end)?;
    let params = chosen.as_ref().unwrap_or(params);
    let shot_plan = plan_shot_tiles(ctx.engine, params, scene_start, scene_end)?;
    if (ctx.state.blood_scene.as_ref())
        .is_some_and(|bs| bs.overlay.has_garments() || bs.overlay.has_snow())
    {
        // Tiles are kept by the document, which does not show what its garments, cloths or snow do.
        ctx.state.shot_tiles = Default::default();
    }
    let frames = match &shot_plan {
        Some(plan) => plan.tiles.iter().map(|t| t.frame).collect(),
        None => resolve_frames(params, scene_start, scene_end)?,
    };
    let mut labels = match &shot_plan {
        Some(plan) if params.get("labels").is_none_or(Value::is_null) => plan.labels(),
        _ => resolve_labels(params, &tile_frames(&frames), || {
            timeline_markers(ctx.engine)
        })?,
    };
    let warmup = get_bool(params, "warmup")?.unwrap_or(false);
    let title = sheet_title(params)?;

    // preset "scene" (the default) renders with the scene's own engine, samples and
    // settings, compositor included, as render.frame does; the others are fast previews.
    let default_mode = if shot_plan.is_some() {
        "eevee_fast"
    } else {
        "scene"
    };
    let mode = get_str(params, "preset")?.unwrap_or(default_mode);
    let (engine, simplify) = if mode == "scene" {
        (None, -1)
    } else if PREVIEW_MODES.contains(&mode) {
        let (engine, simplify) = mode_engine(mode, None)?;
        (Some(engine), simplify)
    } else {
        return Err(invalid(
            format!("Unknown preset '{mode}'"),
            format!("Use scene or one of: {}.", PREVIEW_MODES.join(", ")),
        ));
    };
    let samples = match get_i32(params, "samples")? {
        Some(n) => check_range("samples", n, 1, SAMPLES_MAX)?,
        None if mode == "scene" => 0,
        None => 4,
    };
    let gutter = check_range("gutter", get_i32(params, "gutter")?.unwrap_or(2), 0, 32)? as u32;

    let requested_cols = get_i32(params, "cols")?.unwrap_or(0);
    let auto_cols = match &shot_plan {
        // One row per shot when sampling several frames of each.
        Some(plan) if plan.per_shot > 1 => plan.per_shot.min(32) as i32,
        _ => (frames.len() as f64).sqrt().ceil() as i32,
    };
    let cols = if requested_cols > 0 {
        requested_cols
    } else {
        auto_cols
    };
    let cols = check_range("cols", cols, 1, 32)? as u32;
    let cols = cols.min(frames.len() as u32).max(1);
    let rows = (frames.len() as u32).div_ceil(cols).max(1);
    // Unset tile sizes fill a sheet SHEET_WIDTH wide with tiles of the scene's aspect.
    let tile_width = match get_i32(params, "tile_width")? {
        Some(width) => check_range("tile_width", width, 16, 2048)? as u32,
        None => (SHEET_WIDTH.saturating_sub(gutter * (cols + 1)) / cols).clamp(16, 2048),
    };
    let tile_height = match get_i32(params, "tile_height")? {
        Some(height) => check_range("tile_height", height, 16, 2048)? as u32,
        None => {
            let (x, y) = (
                rna_i32(ctx.engine, "scene.render.resolution_x")
                    .unwrap_or(16)
                    .max(1),
                rna_i32(ctx.engine, "scene.render.resolution_y")
                    .unwrap_or(9)
                    .max(1),
            );
            ((tile_width as f64 * y as f64 / x as f64).round() as u32).clamp(16, 2048)
        }
    };
    let label_position = sheet_label_position(params)?;
    // Tiles nobody sized fit the look budget however many rows the grid has.
    let (tile_width, tile_height) = match asked_for_tile_size(params) {
        true => (tile_width, tile_height),
        false => fit_sheet_tiles(
            cols,
            rows,
            (tile_width, tile_height),
            gutter,
            title,
            sheet_label_scale(params, tile_width, tile_height)?,
            label_position,
        ),
    };
    let label_scale = sheet_label_scale(params, tile_width, tile_height)?;
    let target_views = params["targets"]
        .as_array()
        .map(|names| {
            let aspect = tile_width as f64
                * rna_f64(ctx.engine, "scene.render.pixel_aspect_x").unwrap_or(1.)
                / (tile_height as f64
                    * rna_f64(ctx.engine, "scene.render.pixel_aspect_y").unwrap_or(1.));
            views::targets(
                ctx.engine,
                names,
                &mut labels,
                params["stats_overlay"] == true,
                aspect,
                simplify,
            )
        })
        .transpose()?;
    let views = match target_views {
        Some(v) => Some(v),
        None => params["views"]
            .as_array()
            .map(|entries| {
                entries
                    .iter()
                    .enumerate()
                    .map(|(i, v)| View::parse(v, &format!("views[{i}]")))
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?,
    };
    let views = views.as_deref();
    let out = sheet_out_path(ctx, params)?;

    ensure_cycles_default_device(ctx, engine.as_deref())?;
    let engine_source = if mode == "scene" {
        "the scene's engine".to_string()
    } else {
        format!("preset {mode}")
    };
    // Held until the call ends: every tile renders on the requested device.
    let device_guard = DeviceOverride::apply(ctx, params, engine.as_deref(), &engine_source)?;
    let _compositor = CpuCompositor::apply(ctx.engine, engine.as_deref())?;
    let view_camera = views.map(|_| ViewCamera::new(ctx.engine)).transpose()?;
    let _wireframe = WireframeGuard::apply(mode == "wireframe");
    // With shots, cached tiles are reused and only the others rendered.
    let tile_options = TileOptions {
        engine: engine.as_deref(),
        mode,
        samples,
        simplify,
        tile_width,
        tile_height,
    };
    ensure_live_sim_frames(ctx, &frames)?;
    #[cfg(feature = "farm")]
    let fluid = super::source::local(ctx.engine, params)?;
    #[cfg(feature = "farm")]
    let external = fluid.is_some();
    #[cfg(not(feature = "farm"))]
    let external = false;
    let mut shot_render = match &shot_plan {
        Some(plan) => Some(prepare_shot_render(
            ctx,
            plan,
            &tile_options,
            !external && isolation.is_none() && get_bool(params, "cache")?.unwrap_or(true),
        )),
        None => None,
    };
    let render_frames: Vec<i32> = match &shot_render {
        Some(sr) => sr.missing_frames.clone(),
        None => frames.clone(),
    };
    let plan = plan_tiles(&render_frames);
    let tile_dir = TempDir(unique_path(&ctx.state.scratch_dir, "ba-contact"));
    std::fs::create_dir_all(tile_dir.path()).map_err(|e| {
        io_err(
            format!("Could not create contact-sheet scratch directory: {}", e),
            "Check free space in the session scratch directory.",
        )
    })?;

    // Farm: dispatch only the tiles the cache misses, in grid order, one indivisible frame each.
    // A preview preset, a warm-up render or a per-cell camera override stays local; the
    // composition, labels and cells.json never leave this actor.
    let overlay_active = overlay_active(ctx);
    let worker = get_str(params, "worker")?;
    #[cfg(not(feature = "farm"))]
    if worker.is_some_and(|w| !w.eq_ignore_ascii_case("local") && !w.eq_ignore_ascii_case("home")) {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            "Farm unavailable. Available workers: home",
        )
        .with_details(json!({"reason":"farm_unavailable","available_workers":["home"]})));
    }
    let mut warnings: Vec<String> = Vec::new();
    #[cfg(feature = "farm")]
    let mut farm_report = farm::Report::default();
    #[cfg(feature = "farm")]
    let sheet_remote_worker = worker.is_some_and(|w| !ba_protocol::farm::is_home(w));
    #[cfg(feature = "farm")]
    let sheet_wait_for_worker = !get_bool(params, "no_wait")?.unwrap_or(false);
    #[cfg(feature = "farm")]
    let sheet_skip_home =
        !worker.is_some_and(ba_protocol::farm::is_home) && crate::render_plan::skip_home();
    let fallback_start = denoise::fallbacks();
    #[cfg(feature = "farm")]
    let farm_render = if (ctx.config.farm || sheet_remote_worker)
        && !external
        && views.is_none()
        && isolation.is_none()
        && !overlay_active
    {
        farm::run_sheet(
            ctx,
            mode,
            engine.as_deref(),
            &cameras,
            warmup,
            &render_frames,
            (tile_width, tile_height),
            samples,
            worker,
            sheet_wait_for_worker,
            &mut farm_report,
        )?
    } else {
        None
    };

    // Each tile renders through the pixel path render.frame uses: the result as the scene's
    // writer would save it, without writing a file, so the scene's output format (and the colour
    // space writing it re-derives) is never touched.
    let mut anim_total_ms = 0.0f64;
    let mut anim_frames = 0i32;
    let mut per_frame_times: Vec<f64> = Vec::new();
    let mut rendered_count = 0usize;
    let mut warmup_render_ms: Option<f64> = None;
    // One image per render_frames entry, in order.
    let mut rendered: Vec<RgbaImage> = Vec::with_capacity(render_frames.len());
    // Only a lane that rendered here leaves this process's GPU warm for the next render.
    #[cfg(feature = "farm")]
    let mut farm_active = false;
    #[cfg(feature = "farm")]
    let mut farm_rendered_here = true;

    let mut metadata = Vec::with_capacity(frames.len());
    let size = [tile_width, tile_height];
    let render_result: Result<(), CommandError> = (|| {
        #[cfg(feature = "farm")]
        if let Some(farm) = farm_render {
            let (images, times, local) = farm.into_parts();
            farm_active = true;
            farm_rendered_here = local;
            rendered = images;
            per_frame_times = times;
            anim_total_ms = per_frame_times.iter().sum();
            anim_frames = rendered.len() as i32;
            rendered_count = rendered.len();
            return Ok(());
        }
        if render_frames.is_empty() {
            return Ok(());
        }
        #[cfg(feature = "farm")]
        if sheet_skip_home {
            let reason = if !ctx.config.farm {
                "farm_disabled"
            } else {
                farm_report
                    .ineligibility
                    .as_ref()
                    .and_then(|d| d["reason"].as_str())
                    .unwrap_or("unsupported_sheet")
            };
            return Err(farm::cloud_only_error(
                reason,
                Some("contact sheet could not be dispatched to a cloud worker"),
                None,
            ));
        }
        #[cfg(feature = "farm")]
        if sheet_remote_worker {
            let reason = if !ctx.config.farm {
                "farm_disabled"
            } else {
                farm_report
                    .ineligibility
                    .as_ref()
                    .and_then(|d| d["reason"].as_str())
                    .unwrap_or("unsupported_sheet")
            };
            return Err(farm::worker_error(json!({
                "reason": reason,
                "detail": "contact sheet could not be dispatched to the requested worker",
            })));
        }
        let tiles = |eng: &mut NativeEngine, frames: &[i32]| {
            render_tiles(
                eng,
                engine.as_deref(),
                frames,
                tile_width as i32,
                tile_height as i32,
                samples,
                simplify,
            )
        };
        let mut render = |index: usize, batch: &[i32]| -> Result<(), CommandError> {
            if overlay_active && batch.len() == 1 {
                stage_overlay(ctx, batch[0])?;
            }
            let eng: &mut NativeEngine = ctx.engine;
            #[cfg(feature = "farm")]
            let bound = fluid
                .as_ref()
                .map(|f| f.bind(eng, batch[0]))
                .transpose()
                .map_err(super::source::error)?;
            if super::jobs::is_cancelled() {
                #[cfg(feature = "farm")]
                if let Some(b) = bound {
                    let _ = b.finish(eng);
                }
                return Err(cancelled_render());
            }
            let origin = if let (Some(camera), Some(views)) = (&view_camera, views) {
                let view = &views[index];
                let origin = views::TileOrigin::apply(eng, camera, view)?;
                camera.aim(eng, view)?;
                metadata.push(views::capture(eng, batch[0], None, Some(view), size)?);
                Some(origin)
            } else {
                None
            };
            let through = cameras
                .get(index)
                .map(|name| CameraOverride::through(eng, name))
                .transpose()?;
            if warmup && index == 0 {
                let t0 = Instant::now();
                tiles(eng, &batch[..1])?;
                warmup_render_ms = Some(ms_since(t0));
            }
            let (images, intervals) = tiles(eng, batch)?;
            if let Some(t) = through {
                t.restore(eng);
            }
            if let Some(o) = origin {
                o.restore(eng);
            }
            #[cfg(feature = "farm")]
            if let Some(bound) = bound {
                bound.finish(eng)?;
            }
            rendered.extend(images);
            per_frame_times.extend(intervals);
            Ok(())
        };
        if !external && cameras.is_empty() && views.is_none() && !overlay_active {
            render(0, &render_frames)?;
        } else {
            for (index, frame) in render_frames.iter().enumerate() {
                render(index, std::slice::from_ref(frame))?;
            }
        }
        anim_total_ms = per_frame_times.iter().sum();
        anim_frames = rendered.len() as i32;
        rendered_count = rendered.len();
        Ok(())
    })();
    FRAME_MARKS.with(|m| m.borrow_mut().clear());
    COMPLETED_FRAMES.with(|f| f.borrow_mut().clear());
    drop(_wireframe);
    if let Some(vc) = view_camera {
        vc.restore(ctx.engine);
    }
    if let Err(err) = render_result {
        if let Some(d) = device_guard {
            d.restore(ctx.engine);
        }
        return Err(err);
    }
    super::gpu::release_slot();

    if views.is_none() {
        for (i, &frame) in frames.iter().enumerate() {
            if super::jobs::is_cancelled() {
                if let Some(d) = device_guard {
                    d.restore(ctx.engine);
                }
                return Err(cancelled_render());
            }
            let name = match cameras.get(i) {
                Some(c) => Some(c.clone()),
                None => camera_used(ctx.engine, params, frame)?.0,
            };
            metadata.push(views::capture(
                ctx.engine,
                frame,
                name.as_deref(),
                None,
                size,
            )?);
        }
    }

    let shot_images = match (&shot_plan, &mut shot_render) {
        (Some(plan), Some(sr)) => {
            sr.check_denoiser(fallback_start, denoise::fallbacks());
            let images = finish_shot_tiles(
                &mut ctx.state.shot_tiles,
                plan,
                sr,
                &render_frames,
                &rendered,
            )?;
            rekey_rendered_tiles(ctx, plan, sr, &tile_options, &images);
            Some(images)
        }
        _ => None,
    };

    crate::phases::start(); // A fully cached sheet still composes and encodes.
    let compose_start = Instant::now();
    let tiles: Vec<(i32, RgbaImage)> = match shot_images {
        Some(images) => images,
        None => frames.iter().copied().zip(rendered).collect(),
    };
    let hero_top = params.get("layout").and_then(Value::as_str) == Some("hero_top");
    let info = compose_tiles_with_layout(
        &tiles,
        &labels,
        tile_width,
        tile_height,
        cols,
        gutter,
        label_scale,
        label_position,
        title,
        get_bool(params, "alpha")?.unwrap_or(false),
        hero_top,
        &out,
    )?;
    let (sheet_w_out, sheet_h_out, png_len, sheet_cells) =
        (info.width, info.height, info.bytes, info.cells);
    let compose_ms = ms_since(compose_start);
    let stats = image_stats_json(&out)?;
    let preview = preview_of_file(ctx, &out, "image/png", png_len)?;
    let cells: Vec<Cell> = frames
        .iter()
        .zip(&labels)
        .enumerate()
        .map(|(index, (frame, label))| {
            let shot = shot_plan
                .as_ref()
                .and_then(|plan| plan.tiles.get(index).map(|t| &plan.shots[t.shot]));
            Cell {
                frame: Some(*frame),
                metadata: Some(metadata[index].take()),
                label: label
                    .clone()
                    .unwrap_or_else(|| ba_imaging::frame_label(*frame as i64)),
                shot: shot.map(|s| s.name.clone()),
                camera: shot
                    .map(|s| s.camera.clone())
                    .or_else(|| cameras.get(index).cloned()),
            }
        })
        .collect();
    let cells_path = write_cells(Some(ctx.engine), &out, &cells, &sheet_cells, cols)?;
    if !out.starts_with(&ctx.state.scratch_dir)
        && !ba_core::cam_sidecar::is_internal_staging_file(&out)
    {
        write_sheet_cam_sidecar(
            ctx.engine,
            &out,
            (sheet_w_out, sheet_h_out),
            frames
                .first()
                .copied()
                .unwrap_or_else(|| current_frame(ctx.engine)),
            views.is_some(),
            &cells,
            &sheet_cells,
        );
    }

    let requested = frames.len() as f64;
    // Per-frame times come from the frame-write callbacks; fall back to the call average if
    // Blender reported a different number of frames than were requested.
    let per_frame_ok = per_frame_times.len() == render_frames.len();
    let frame_ms = if anim_frames > 0 {
        anim_total_ms / anim_frames as f64
    } else {
        0.0
    };
    let frame_times: Vec<f64> = if per_frame_ok {
        per_frame_times.iter().map(|v| round2(*v)).collect()
    } else {
        vec![round2(frame_ms); render_frames.len()]
    };
    let timing = if per_frame_ok && !per_frame_times.is_empty() {
        frame_timing(std::slice::from_ref(&per_frame_times))
    } else {
        None
    };
    let (first_frame_ms, steady_frame_ms, warmup_ms) = timing_fields(timing);
    let engine_name = engine
        .clone()
        .unwrap_or_else(|| rna_str(ctx.engine, "scene.render.engine").unwrap_or_default());
    #[cfg(feature = "farm")]
    let home_rendered = !farm_active || farm_rendered_here;
    #[cfg(not(feature = "farm"))]
    let home_rendered = true;
    let first_render_in_session = home_rendered && note_engine_render(&engine_name) && !warmup;
    let (_, cpu_warning) =
        render_device_report(ctx.engine, &engine_name, params["device"].as_str());
    if home_rendered {
        note_gpu_backend(ctx.engine);
    }
    if let Some(d) = device_guard {
        d.restore(ctx.engine);
    }
    let render_mode = match plan.mode {
        TilePlanMode::Anim => "anim",
        TilePlanMode::PerFrame => "anim_per_frame",
    };

    let mut result = json!({
        "path": out.to_string_lossy(),
        "cells": cells_path.to_string_lossy(),
        "source": source,
        "width": sheet_w_out,
        "height": sheet_h_out,
        "cols": cols,
        "rows": rows,
        "frames": frames,
        "frame_ms": round2(frame_ms),
        "frame_times_ms": frame_times,
        "first_frame_ms": first_frame_ms,
        "steady_frame_ms": steady_frame_ms,
        "warmup_ms": warmup_ms,
        "warmup_render_ms": warmup_render_ms,
        "first_render_in_session": first_render_in_session,
        "elapsed_ms": ms_since(started),
        "compose_ms": compose_ms,
        "bytes": png_len,
        "tile_width": tile_width,
        "tile_height": tile_height,
        "label_scale": label_scale,
        "label_position": label_position.as_str(),
        "labels": labels
            .iter()
            .zip(&frames)
            .map(|(l, f)| l.clone().unwrap_or_else(|| ba_imaging::frame_label(*f as i64)))
            .collect::<Vec<_>>(),
        "title": title,
        "render_mode": render_mode,
        "anim_frames_rendered": rendered_count,
        "planned_frames": plan.rendered.len(),
        "engine": engine_name,
        "preset": mode,
        "stats": stats,
        "requested_frames": requested,
        "preview": preview,
    });
    #[cfg(feature = "farm")]
    {
        warnings.extend(farm_report.warnings);
        if let Some(reason) = farm_report.ineligibility {
            result["farm_ineligibility"] = reason;
        }
    }
    if let Some(warning) = cpu_warning {
        result["device_fallback_reason"] = json!(warning);
        warnings.push(warning);
    }
    extend_engine_warnings(ctx.engine, &mut warnings);
    if !warnings.is_empty() {
        result["warnings"] = json!(warnings);
    }
    if let (Some(plan), Some(sr)) = (&shot_plan, &shot_render) {
        result["shots"] = shot_report(plan, sr);
        result["cache"] = cache_report(sr, &ctx.state.shot_tiles);
    }
    Ok(result)
}

/// What a sheet's cell shows, for its cells.json sidecar.
struct Cell {
    /// None for a plain image (no frame number).
    frame: Option<i32>,
    label: String,
    shot: Option<String>,
    camera: Option<String>,
    metadata: Option<Value>,
}

/// Write `<sheet>.cells.json` next to the sheet: per cell its index, row and column, pixel
/// rectangle on the sheet, frame, time in seconds from the scene start, label, shot and camera
/// when it has them, and the luma composing measured on its tile: mean, the share of clipped
/// (luma >= 250/255) and near-black (<= 5/255) pixels, and whether it is blank.
fn write_cells(
    eng: Option<&NativeEngine>,
    sheet: &Path,
    cells: &[Cell],
    composed: &[ba_imaging::CellInfo],
    cols: u32,
) -> Result<PathBuf, CommandError> {
    let fps = eng.and_then(|eng| {
        let fps = rna_f64(eng, "scene.render.fps")?;
        let base = rna_f64(eng, "scene.render.fps_base").unwrap_or(1.0);
        (fps > 0.0 && base > 0.0).then_some(fps / base)
    });
    let start = eng.and_then(|eng| rna_i32(eng, "scene.frame_start"));
    let rows: Vec<Value> = cells
        .iter()
        .zip(composed)
        .enumerate()
        .map(|(index, (cell, composed))| {
            let luma = composed.luma;
            let mut row = json!({
                "index": index,
                "row": index as u32 / cols.max(1),
                "col": index as u32 % cols.max(1),
                "rect": composed.rect,
                "frame": cell.frame,
                "label": cell.label,
                "mean_luma": luma.mean_luma,
                "clipped": luma.clipped,
                "near_black": luma.near_black,
                "blank": luma.blank,
            });
            if let (Some(fps), Some(start), Some(frame)) = (fps, start, cell.frame) {
                row["time"] = json!(round2((frame - start) as f64 / fps));
            }
            if let Some(shot) = &cell.shot {
                row["shot"] = json!(shot);
            }
            if let Some(camera) = &cell.camera {
                row["camera"] = json!(camera);
            }
            if let Some(data) = &cell.metadata {
                // Existing camera/shot rows have a string at camera. Never
                // change its type; disk images have no evaluated pose.
                let key = if cell.camera.is_some() {
                    "camera_metadata"
                } else {
                    "camera"
                };
                row[key] = data.clone();
            }
            row
        })
        .collect();
    let path = sheet.with_extension("cells.json");
    let body = json!({"sheet": sheet.to_string_lossy(), "cells": rows});
    std::fs::write(&path, serde_json::to_vec_pretty(&body).unwrap_or_default()).map_err(|e| {
        io_err(
            format!("Could not write {}: {e}", path.display()),
            "Check free space next to the sheet.",
        )
    })?;
    Ok(path)
}

fn capture_frame_cam_sidecar(
    eng: &mut NativeEngine,
    frame: i32,
    camera_name: Option<&str>,
    parsed_view: Option<&View>,
    (width, height, percentage): (i32, i32, i32),
    (out_w, out_h): (u32, u32),
    crop_border: Option<[f32; 4]>,
) -> Option<ba_core::cam_sidecar::CamSidecar> {
    let (full_w, full_h) = scale_dims(eng, width, height, percentage);
    let crop_subwindow = crop_border
        .and_then(|b| window::render_window([full_w, full_h], b).ok())
        .filter(|r| *r != [0, 0, full_w, full_h])
        .map(|r| ([full_w, full_h], r));
    let meta = views::capture(eng, frame, camera_name, parsed_view, [full_w, full_h]).ok()?;
    let asp_x = rna_f64(eng, "scene.render.pixel_aspect_x").unwrap_or(1.0);
    let asp_y = rna_f64(eng, "scene.render.pixel_aspect_y").unwrap_or(1.0);
    let panel_name = camera_name.unwrap_or(if parsed_view.is_some() {
        "View"
    } else {
        "Camera"
    });
    let panel = ba_core::cam_sidecar::panel_from_metadata_json(
        panel_name,
        &meta,
        [0, 0, out_w, out_h],
        [asp_x, asp_y],
        crop_subwindow,
    )?;
    let scene_path = ba_core::cam_sidecar::normalize_scene_path(&eng.file_path());
    Some(ba_core::cam_sidecar::CamSidecar {
        version: ba_core::cam_sidecar::CAM_SIDECAR_VERSION,
        width: out_w,
        height: out_h,
        scene_path,
        frame,
        panels: vec![panel],
    })
}

fn write_sheet_cam_sidecar(
    eng: &NativeEngine,
    sheet: &Path,
    (sheet_w, sheet_h): (u32, u32),
    frame: i32,
    custom_views: bool,
    cells: &[Cell],
    composed: &[ba_imaging::CellInfo],
) {
    let asp_x = rna_f64(eng, "scene.render.pixel_aspect_x").unwrap_or(1.0);
    let asp_y = rna_f64(eng, "scene.render.pixel_aspect_y").unwrap_or(1.0);
    let default_cam = rna_str(eng, "scene.camera");
    let mut panels = Vec::with_capacity(cells.len());
    for (cell, comp) in cells.iter().zip(composed) {
        let Some(meta) = &cell.metadata else {
            continue;
        };
        let panel_name = if custom_views {
            cell.label.as_str()
        } else {
            cell.camera
                .as_deref()
                .or(default_cam.as_deref())
                .unwrap_or(cell.label.as_str())
        };
        if let Some(panel) = ba_core::cam_sidecar::panel_from_metadata_json(
            panel_name,
            meta,
            comp.rect,
            [asp_x, asp_y],
            None,
        ) {
            panels.push(panel);
        }
    }
    if panels.is_empty() {
        return;
    }
    let scene_path = ba_core::cam_sidecar::normalize_scene_path(&eng.file_path());
    ba_core::cam_sidecar::write_cam_sidecar(
        sheet,
        &ba_core::cam_sidecar::CamSidecar {
            version: ba_core::cam_sidecar::CAM_SIDECAR_VERSION,
            width: sheet_w,
            height: sheet_h,
            scene_path,
            frame,
            panels,
        },
    );
}

/// Sheet width a contact sheet's unset tile sizes fill.
const SHEET_WIDTH: u32 = 1024;

/// The largest image a model reads at full resolution: past it the image is downscaled before
/// it is read, so the extra pixels cost tokens and show nothing. A sheet whose tile size nobody
/// asked for fits inside this; a tile_width or tile_height the caller passes is used exactly,
/// and a final still (render.frame) is never resized.
const LOOK_MAX_WIDTH: u32 = 1536;
const LOOK_MAX_HEIGHT: u32 = 1300;

/// Whether the caller sized the tiles itself, so the sheet is composed exactly as asked.
fn asked_for_tile_size(params: &Value) -> bool {
    ["tile_width", "tile_height"]
        .iter()
        .any(|key| params.get(*key).is_some_and(|v| !v.is_null()))
}

/// Tile size scaled down so the composed sheet fits the look budget: the gutters, the title
/// strip and the label bands take their space first, and the tiles share what is left, with
/// their aspect kept. Unchanged when the sheet already fits.
fn fit_sheet_tiles(
    cols: u32,
    rows: u32,
    (tile_width, tile_height): (u32, u32),
    gutter: u32,
    title: Option<&str>,
    label_scale: u32,
    label_position: ba_imaging::LabelPosition,
) -> (u32, u32) {
    let fixed_height = ba_imaging::title_strip_height(title, label_scale)
        + rows * ba_imaging::label_band_height(label_position, label_scale)
        + (rows + 1) * gutter;
    let avail_width = LOOK_MAX_WIDTH.saturating_sub((cols + 1) * gutter);
    let avail_height = LOOK_MAX_HEIGHT.saturating_sub(fixed_height);
    let (max_tile_w, max_tile_h) = (avail_width / cols.max(1), avail_height / rows.max(1));
    let scale = (max_tile_w as f64 / tile_width.max(1) as f64)
        .min(max_tile_h as f64 / tile_height.max(1) as f64)
        .min(1.0);
    if scale >= 1.0 {
        return (tile_width, tile_height);
    }
    let fit = |v: u32| ((v as f64 * scale).round() as u32).clamp(16, 2048);
    (fit(tile_width), fit(tile_height))
}

/// Frames of an automatic sheet of an animated range without shots or several cameras.
const AUTO_SHEET_FRAMES: i32 = 8;

fn auto_isolate(p: &Value) -> bool {
    p.get("isolate").is_some()
        && !explicit_sheet(p)
        && p.get("frame_start").is_none()
        && p.get("frame_end").is_none()
}

fn explicit_sheet(params: &Value) -> bool {
    [
        "views",
        "targets",
        "shots",
        "per_shot",
        "frames",
        "count",
        "labels_from_markers",
    ]
    .iter()
    .any(|key| params.get(*key).is_some_and(|v| !v.is_null()))
}

// Only implicit shots default to a GPU preview in a CPU Cycles scene.
// Do not build the camera list or choose tiles in the author for routing.
fn sheet_preview(eng: &NativeEngine, p: &Value) -> Result<bool, CommandError> {
    if explicit_sheet(p) || auto_isolate(p) {
        return Ok(get_bool(p, "shots")? == Some(true));
    }
    let start = get_i32(p, "frame_start")?
        .or_else(|| rna_i32(eng, "scene.frame_start"))
        .unwrap_or(1);
    let end = get_i32(p, "frame_end")?
        .or_else(|| rna_i32(eng, "scene.frame_end"))
        .unwrap_or(250);
    Ok(end >= start && !crate::shots::scene_shots(eng, start, end).0.is_empty())
}

/// What a sheet shows. Custom perspectives supply their own frames and labels.
/// Explicit shots, frames, count or labels_from_markers keep their meaning
/// ("shots" / "frames"). Without them the scene decides: its shots when markers have cameras
/// bound, else one tile per camera at the current frame when it has several cameras, else
/// AUTO_SHEET_FRAMES frames sampled across an animated range, else the current frame ("still").
/// Returns the params the sheet runs with (when the choice added some), the source, and the
/// cameras of a per-camera sheet.
fn sheet_source(
    eng: &NativeEngine,
    params: &Value,
    scene_start: i32,
    scene_end: i32,
) -> Result<(Option<Value>, &'static str, Vec<String>), CommandError> {
    if let Some(targets) = params["targets"].as_array() {
        let mut chosen = params.clone();
        chosen["frames"] = json!(vec![current_frame(eng); targets.len()]);
        chosen["labels"] = json!(targets);
        return Ok((Some(chosen), "views", Vec::new()));
    }
    if let Some(views) = params["views"].as_array() {
        let current = current_frame(eng);
        let mut chosen = params.clone();
        chosen["frames"] = Value::Array(
            views
                .iter()
                .map(|v| v.get("frame").cloned().unwrap_or_else(|| json!(current)))
                .collect(),
        );
        chosen["labels"] = Value::Array(
            views
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    v.get("label")
                        .cloned()
                        .unwrap_or_else(|| json!(format!("View {}", i + 1)))
                })
                .collect(),
        );
        return Ok((Some(chosen), "views", Vec::new()));
    }
    if get_bool(params, "shots")? == Some(true) {
        return Ok((None, "shots", Vec::new()));
    }
    if explicit_sheet(params) {
        return Ok((None, "frames", Vec::new()));
    }
    let start = get_i32(params, "frame_start")?.unwrap_or(scene_start);
    let end = get_i32(params, "frame_end")?.unwrap_or(scene_end);
    let with = |key: &str, value: Value| {
        let mut chosen = params.clone();
        chosen[key] = value;
        chosen
    };
    if end >= start && !crate::shots::scene_shots(eng, start, end).0.is_empty() {
        return Ok((Some(with("shots", json!(true))), "shots", Vec::new()));
    }
    let mut cameras: Vec<String> = eng
        .items(Kind::Object)
        .into_iter()
        .filter_map(|h| {
            let v = eng.value(h).ok()?;
            matches!(
                ObjectType::from_raw(v.int("type") as i16),
                ObjectType::Camera
            )
            .then(|| v.id_name().to_owned())
        })
        .collect();
    cameras.sort();
    let current = rna_i32(eng, "scene.frame_current").unwrap_or(start);
    if cameras.len() > 1 {
        let mut chosen = with("frames", json!(vec![current; cameras.len()]));
        if params.get("labels").is_none_or(Value::is_null) {
            chosen["labels"] = json!(cameras);
        }
        return Ok((Some(chosen), "cameras", cameras));
    }
    let animated = end > start && !eng.items(Kind::Action).is_empty();
    if animated {
        return Ok((
            Some(with("count", json!(AUTO_SHEET_FRAMES))),
            "frames",
            Vec::new(),
        ));
    }
    Ok((Some(with("frames", json!([current]))), "still", Vec::new()))
}

/// The optional sheet title, trimmed (None when empty).
fn sheet_title(params: &Value) -> Result<Option<&str>, CommandError> {
    let title = get_str(params, "title")?
        .map(str::trim)
        .filter(|t| !t.is_empty());
    if title.is_some_and(|t| t.chars().count() > MAX_LABEL_CHARS) {
        return Err(invalid(
            format!("'title' is longer than {} characters", MAX_LABEL_CHARS),
            "Shorten the title; it is clipped to the sheet width anyway.",
        ));
    }
    Ok(title)
}

/// label_scale, or the auto scale for the tile size when it is 0 or absent.
fn sheet_label_scale(
    params: &Value,
    tile_width: u32,
    tile_height: u32,
) -> Result<u32, CommandError> {
    let label_override = check_range(
        "label_scale",
        get_i32(params, "label_scale")?.unwrap_or(0),
        0,
        16,
    )? as u32;
    Ok(if label_override > 0 {
        label_override
    } else {
        ba_imaging::auto_label_scale(tile_width, tile_height)
    })
}

fn sheet_label_position(params: &Value) -> Result<ba_imaging::LabelPosition, CommandError> {
    match get_str(params, "label_position")? {
        None => Ok(ba_imaging::LabelPosition::default()),
        Some(raw) => ba_imaging::LabelPosition::parse(raw).ok_or_else(|| {
            invalid(
                format!("Unknown label_position '{raw}'"),
                "Use \"above\" (default), \"over\" (labels on the tile) or \"none\".",
            )
        }),
    }
}

/// The sheet's output PNG path (parent directories created).
fn sheet_out_path(ctx: &CommandContext<'_>, params: &Value) -> Result<PathBuf, CommandError> {
    let out = match get_out_param(params)? {
        None => unique_path(&ctx.state.scratch_dir, "contact").with_extension("png"),
        Some(raw) if raw.ends_with('/') || raw.ends_with('\\') => {
            abs_path(raw).join("contact_sheet.png")
        }
        Some(raw) => {
            let p = abs_path(raw);
            if p.is_dir() {
                p.join("contact_sheet.png")
            } else if p.extension().is_none() {
                p.with_extension("png")
            } else {
                p
            }
        }
    };
    ensure_parent(&out)?;
    Ok(out)
}

// --------------------------------------------------------------------------- //
// Contact sheets from images on disk
// --------------------------------------------------------------------------- //

/// File extensions a directory or pattern source picks up (the formats ba-imaging decodes).
const SHEET_IMAGE_EXTENSIONS: [&str; 3] = ["png", "jpg", "jpeg"];

/// Params that only steer rendering, so they have no meaning with 'images'.
const RENDER_ONLY_SHEET_PARAMS: [&str; 4] = ["preset", "samples", "warmup", "cache"];

/// One existing image to tile: its frame from a {path, frame} row or the digits in its file
/// name, None for a plain image (target.png).
#[derive(Debug, Clone)]
struct SheetImage {
    path: PathBuf,
    frame: Option<i32>,
}

impl SheetImage {
    /// The tile's label when 'labels' gives none: the frame label, else the file name.
    fn default_label(&self) -> String {
        match self.frame {
            Some(frame) => ba_imaging::frame_label(frame as i64),
            None => self
                .path
                .file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned()),
        }
    }
}

/// The frames of `images` for a parameter that picks or labels them by frame (`by`); an image
/// without one is refused, by its place in 'images' and its name.
fn sheet_image_frames(images: &[SheetImage], by: &str) -> Result<Vec<i32>, CommandError> {
    images
        .iter()
        .enumerate()
        .map(|(i, im)| {
            im.frame.ok_or_else(|| {
                invalid(
                    format!(
                        "'{by}' works by frame number and images[{i}] ({}) has none",
                        im.path.display()
                    ),
                    format!("Pass {{\"path\", \"frame\"}} for it, or drop '{by}'."),
                )
            })
        })
        .collect()
}

/// A rendered sheet's frames as tile frames.
fn tile_frames(frames: &[i32]) -> Vec<Option<i32>> {
    frames.iter().copied().map(Some).collect()
}

/// The images 'images' names: a directory or file-name pattern (ordered by frame number,
/// files without one skipped) or a list of paths / {path, frame} rows (kept in order).
fn resolve_sheet_images(value: &Value) -> Result<Vec<SheetImage>, CommandError> {
    let usage = "Pass a directory, a pattern such as \"/renders/frame_*.png\", or a list of paths or {\"path\", \"frame\"} rows (render.sequence frames rows work as-is).";
    match value {
        Value::String(raw) => {
            let path = abs_path(raw);
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let (dir, pattern) = if name.contains(['*', '?']) {
                (
                    path.parent().map(Path::to_path_buf).unwrap_or_default(),
                    Some(name.to_string()),
                )
            } else if path.is_file() {
                let frame = frame_from_file_name(&path);
                return Ok(vec![SheetImage { path, frame }]);
            } else {
                (path.clone(), None)
            };
            let entries = std::fs::read_dir(&dir).map_err(|e| {
                CommandError::new(
                    ErrorCode::NotFound,
                    format!("Could not read image directory {}: {e}", dir.display()),
                )
                .with_hint(usage)
            })?;
            let mut images: Vec<SheetImage> = entries
                .filter_map(|entry| entry.ok().map(|e| e.path()))
                .filter(|p| p.is_file())
                .filter(|p| match &pattern {
                    Some(pattern) => p
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| wildcard_match(pattern, n)),
                    None => p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                        SHEET_IMAGE_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str())
                    }),
                })
                .filter_map(|path| {
                    frame_from_file_name(&path).map(|frame| SheetImage {
                        path,
                        frame: Some(frame),
                    })
                })
                .collect();
            images.sort_by(|a, b| a.frame.cmp(&b.frame).then_with(|| a.path.cmp(&b.path)));
            if images.is_empty() {
                return Err(invalid(
                    format!(
                        "No numbered PNG/JPEG files match '{}'",
                        pattern.map_or_else(
                            || dir.display().to_string(),
                            |p| dir.join(p).display().to_string()
                        )
                    ),
                    "Frame numbers come from the last digits in each file name (frame_0012.png); pass a list of {\"path\", \"frame\"} rows for other names.",
                ));
            }
            Ok(images)
        }
        Value::Array(items) => {
            if items.is_empty() {
                return Err(invalid("'images' must list at least one image", usage));
            }
            let mut images = Vec::with_capacity(items.len());
            for (i, item) in items.iter().enumerate() {
                let (raw, frame) = match item {
                    Value::String(s) => (s.as_str(), None),
                    Value::Object(row) => (
                        {
                            // One spelling for a tile's label: 'labels', aligned with the
                            // images. A label on the row would be read by nothing. A row's
                            // other fields are ignored on purpose, so render.sequence's
                            // frames rows can be passed straight back.
                            if let Some(key) = row
                                .keys()
                                .find(|key| ["label", "labels"].contains(&key.as_str()))
                            {
                                return Err(invalid(
                                    format!(
                                        "images[{i}].{key} is not read: a row is {{path, frame}}"
                                    ),
                                    "Label the tiles with 'labels', one per image in their order.",
                                ));
                            }
                            row.get("path").and_then(Value::as_str).ok_or_else(|| {
                                invalid(format!("images[{i}] has no string 'path'"), usage)
                            })?
                        },
                        match row.get("frame") {
                            None | Some(Value::Null) => None,
                            Some(f) => {
                                Some(f.as_i64().and_then(|f| i32::try_from(f).ok()).ok_or_else(
                                    || {
                                        invalid(
                                            format!("images[{i}].frame is not an integer"),
                                            usage,
                                        )
                                    },
                                )?)
                            }
                        },
                    ),
                    _ => {
                        return Err(invalid(
                            format!("images[{i}] is not a path or {{path, frame}} row"),
                            usage,
                        ));
                    }
                };
                let path = abs_path(raw);
                if !path.is_file() {
                    return Err(CommandError::new(
                        ErrorCode::NotFound,
                        format!("images[{i}]: no file at {}", path.display()),
                    )
                    .with_hint(
                        "Check the path; render.sequence frames rows name the files it wrote.",
                    ));
                }
                let frame = frame.or_else(|| frame_from_file_name(&path));
                images.push(SheetImage { path, frame });
            }
            Ok(images)
        }
        _ => Err(invalid("'images' must be a string or an array", usage)),
    }
}

/// Pick the images to tile: those of 'frames' (in that order), 'count' evenly spaced, or
/// all of them, after limiting to frame_start..frame_end when given.
fn select_sheet_images(
    params: &Value,
    images: Vec<SheetImage>,
) -> Result<Vec<SheetImage>, CommandError> {
    let start = get_i32(params, "frame_start")?;
    let end = get_i32(params, "frame_end")?;
    if start.is_some() || end.is_some() {
        sheet_image_frames(
            &images,
            if start.is_some() {
                "frame_start"
            } else {
                "frame_end"
            },
        )?;
    }
    let images: Vec<SheetImage> = images
        .into_iter()
        .filter(|im| {
            im.frame
                .is_none_or(|f| start.is_none_or(|s| f >= s) && end.is_none_or(|e| f <= e))
        })
        .collect();
    if images.is_empty() {
        return Err(invalid(
            "No image falls in frame_start..frame_end",
            "Widen the range or leave it unset.",
        ));
    }
    if params.get("frames").is_some_and(|v| !v.is_null()) {
        let have = sheet_image_frames(&images, "frames")?;
        let frames = resolve_frames(params, 0, 0)?;
        let missing: Vec<i32> = frames
            .iter()
            .copied()
            .filter(|f| !have.contains(f))
            .collect();
        if !missing.is_empty() {
            return Err(invalid(
                format!(
                    "No image for frames {missing:?} (images cover frames {}..{})",
                    have[0],
                    have[have.len() - 1]
                ),
                "Pick frames the images have, or use count to sample them evenly.",
            ));
        }
        return Ok(frames
            .iter()
            .filter_map(|f| images.iter().find(|im| im.frame == Some(*f)).cloned())
            .collect());
    }
    if let Some(count) = get_i32(params, "count")? {
        let count = check_range("count", count, 1, i32::MAX)? as usize;
        if count >= images.len() {
            return Ok(images);
        }
        let n = images.len();
        let mut picked: Vec<usize> = Vec::with_capacity(count);
        for i in 0..count {
            let index = if count == 1 {
                0
            } else {
                (i * (n - 1) + (count - 1) / 2) / (count - 1)
            };
            if picked.last() != Some(&index) {
                picked.push(index);
            }
        }
        return Ok(picked.into_iter().map(|i| images[i].clone()).collect());
    }
    Ok(images)
}

/// Tile size for existing images: tile_width x tile_height, a missing side following the
/// first image's aspect ratio (tile_width defaults to 320).
fn sheet_image_tile_size(params: &Value, first: &Path) -> Result<(u32, u32), CommandError> {
    let width = get_i32(params, "tile_width")?;
    let height = get_i32(params, "tile_height")?;
    let (iw, ih) = ba_imaging::image_dimensions(first).map_err(|e| {
        invalid(
            format!("Could not read an image: {e}"),
            "Pass PNG or JPEG files.",
        )
    })?;
    let aspect = iw.max(1) as f64 / ih.max(1) as f64;
    let derived = |v: f64| (v.round() as i32).clamp(16, 2048);
    let (w, h) = match (width, height) {
        (Some(w), Some(h)) => (w, h),
        (None, Some(h)) => (derived(h as f64 * aspect), h),
        (w, None) => {
            let w = w.unwrap_or(320);
            (w, derived(w as f64 / aspect))
        }
    };
    Ok((
        check_range("tile_width", w, 16, 2048)? as u32,
        check_range("tile_height", h, 16, 2048)? as u32,
    ))
}

/// render.contact_sheet with 'images': tile existing files without rendering, so it takes no
/// GPU slot and works in GPU-free sessions.
/// An image file fitted to a sheet cell: (width, height, RGB, and its alpha when `alpha`).
type SheetTile = (u32, u32, Vec<u8>, Option<Vec<u8>>);

fn fit_sheet_image(path: &Path, width: u32, height: u32, alpha: bool) -> Result<SheetTile, String> {
    if !alpha {
        let image = ba_imaging::fit_image_rgb8(path, width, height)?;
        return Ok((image.width(), image.height(), image.into_raw(), None));
    }
    let image = ba_imaging::fit_image_rgba8(path, width, height)?;
    let pixels = image.as_raw().as_chunks::<4>().0;
    let rgb = pixels.iter().flat_map(|px| [px[0], px[1], px[2]]).collect();
    let alpha = pixels.iter().map(|px| px[3]).collect();
    Ok((image.width(), image.height(), rgb, Some(alpha)))
}

fn contact_sheet_from_images(
    ctx: &mut CommandContext<'_>,
    params: &Value,
    started: Instant,
) -> Result<Value, CommandError> {
    for key in RENDER_ONLY_SHEET_PARAMS {
        if params.get(key).is_some_and(|v| !v.is_null()) {
            return Err(invalid(
                format!(
                    "'{key}' only applies when the sheet renders; it has no effect with 'images'"
                ),
                format!("Drop '{key}', or drop 'images' to render the frames."),
            ));
        }
    }
    let eng: &NativeEngine = ctx.engine;
    let all = resolve_sheet_images(&params["images"])?;
    let mut warnings: Vec<String> = Vec::new();
    // With shots, each shot tile shows the image nearest its frame within the shot.
    let scene_start = rna_i32(eng, "scene.frame_start").unwrap_or(1);
    let scene_end = rna_i32(eng, "scene.frame_end").unwrap_or(250);
    let (images, shot_labels, shot_meta) =
        match plan_shot_tiles(eng, params, scene_start, scene_end)? {
            Some(plan) => {
                let frames = sheet_image_frames(&all, "shots")?;
                let mut picked = Vec::new();
                let mut labels = Vec::new();
                let mut meta: Vec<(Option<String>, Option<String>)> = Vec::new();
                for (tile, label) in plan.tiles.iter().zip(plan.labels()) {
                    let shot = &plan.shots[tile.shot];
                    let nearest = all
                        .iter()
                        .zip(&frames)
                        .filter(|(_, f)| **f >= shot.start && **f <= shot.end)
                        .min_by_key(|(_, f)| (**f - tile.frame).abs())
                        .map(|(im, _)| im);
                    match nearest {
                        Some(im)
                            if picked.last().is_none_or(|p: &SheetImage| p.path != im.path) =>
                        {
                            picked.push(im.clone());
                            labels.push(label);
                            meta.push((
                                Some(shot.name.clone()),
                                (!shot.camera.is_empty()).then(|| shot.camera.clone()),
                            ));
                        }
                        Some(_) => {}
                        None => warnings.push(format!(
                            "No image in shot '{}' (frames {}..{}); it has no tile.",
                            shot.name, shot.start, shot.end
                        )),
                    }
                }
                if picked.is_empty() {
                    return Err(invalid(
                        "No image falls in any shot",
                        "Check the shots (scene.inspect) and the frame numbers of the images.",
                    ));
                }
                (picked, Some(labels), Some(meta))
            }
            None => (select_sheet_images(params, all)?, None, None),
        };
    let frames: Vec<Option<i32>> = images.iter().map(|im| im.frame).collect();
    let labels = match shot_labels {
        Some(labels) if params.get("labels").is_none_or(Value::is_null) => labels,
        _ => {
            if params.get("labels").is_none_or(Value::is_null)
                && get_bool(params, "labels_from_markers")?.unwrap_or(false)
            {
                sheet_image_frames(&images, "labels_from_markers")?;
            }
            resolve_labels(params, &frames, || timeline_markers(eng))?
        }
    };
    let labels: Vec<String> = labels
        .into_iter()
        .zip(&images)
        .map(|(label, image)| label.unwrap_or_else(|| image.default_label()))
        .collect();
    let title = sheet_title(params)?;
    let (tile_width, tile_height) = sheet_image_tile_size(params, &images[0].path)?;
    let gutter = check_range("gutter", get_i32(params, "gutter")?.unwrap_or(2), 0, 32)? as u32;
    let auto_cols = (frames.len() as f64).sqrt().ceil() as i32;
    let cols = match get_i32(params, "cols")?.unwrap_or(0) {
        n if n > 0 => n,
        _ => auto_cols,
    };
    let cols = (check_range("cols", cols, 1, 32)? as u32)
        .min(frames.len() as u32)
        .max(1);
    let rows = (frames.len() as u32).div_ceil(cols).max(1);
    let label_position = sheet_label_position(params)?;
    // Tiles nobody sized fit the look budget however many rows the grid has.
    let (tile_width, tile_height) = match asked_for_tile_size(params) {
        true => (tile_width, tile_height),
        false => fit_sheet_tiles(
            cols,
            rows,
            (tile_width, tile_height),
            gutter,
            title,
            sheet_label_scale(params, tile_width, tile_height)?,
            label_position,
        ),
    };
    let label_scale = sheet_label_scale(params, tile_width, tile_height)?;
    let out = sheet_out_path(ctx, params)?;

    let alpha = get_bool(params, "alpha")?.unwrap_or(false);
    crate::phases::start();
    let compose_start = Instant::now();
    // Decoding dominates; spread it over the cores.
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(images.len());
    let chunk = images.len().div_ceil(threads);
    let decoded: Vec<Result<_, String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = images
            .chunks(chunk)
            .map(|part| {
                scope.spawn(move || {
                    part.iter()
                        .map(|im| fit_sheet_image(&im.path, tile_width, tile_height, alpha))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap_or_default())
            .collect()
    });
    let mut tiles = Vec::with_capacity(images.len());
    for ((image, label), frame) in decoded.into_iter().zip(&labels).zip(&frames) {
        let image = image.map_err(|e| {
            invalid(
                format!("Could not read an image: {e}"),
                "Pass PNG or JPEG files.",
            )
        })?;
        let (width, height, rgb, alpha) = image;
        tiles.push(ba_imaging::RgbTile {
            width,
            height,
            rgb,
            frame: frame.unwrap_or_default() as i64,
            label: Some(label.clone()),
            alpha,
        });
    }
    let hero_top = params.get("layout").and_then(Value::as_str) == Some("hero_top");
    let options = ba_imaging::ContactSheetOptions {
        cols: cols as usize,
        border: gutter,
        label_scale,
        cell: Some((tile_width, tile_height)),
        max_pixels: u64::MAX,
        title: title.map(str::to_string),
        label_position,
        alpha,
        hero_top,
        ..ba_imaging::ContactSheetOptions::default()
    };
    let info = ba_imaging::compose_contact_sheet_rgb8(tiles, &options, &out).map_err(|e| {
        io_err(
            format!("Could not compose contact sheet: {e}"),
            "Check that the output directory is writable.",
        )
    })?;
    let compose_ms = ms_since(compose_start);
    let stats = image_stats_json(&out)?;
    let preview = preview_of_file(ctx, &out, "image/png", info.bytes)?;
    let cells: Vec<Cell> = labels
        .iter()
        .zip(&frames)
        .enumerate()
        .map(|(idx, (label, frame))| {
            let (shot, camera) = shot_meta
                .as_ref()
                .and_then(|m| m.get(idx))
                .cloned()
                .unwrap_or((None, None));
            Cell {
                frame: *frame,
                label: label.clone(),
                shot,
                camera,
                metadata: None,
            }
        })
        .collect();
    let cells_path = write_cells(Some(eng), &out, &cells, &info.cells, cols)?;
    let mut result = json!({
        "path": out.to_string_lossy(),
        "cells": cells_path.to_string_lossy(),
        "width": info.width,
        "height": info.height,
        "cols": cols,
        "rows": rows,
        "frames": frames,
        "images": images.iter().map(|im| im.path.to_string_lossy()).collect::<Vec<_>>(),
        "elapsed_ms": ms_since(started),
        "compose_ms": compose_ms,
        "bytes": info.bytes,
        "tile_width": tile_width,
        "tile_height": tile_height,
        "label_scale": label_scale,
        "label_position": label_position.as_str(),
        "labels": labels,
        "title": title,
        "requested_frames": frames.len() as f64,
        "stats": stats,
        "preview": preview,
    });
    if !warnings.is_empty() {
        result["warnings"] = json!(warnings);
    }
    Ok(result)
}

// --------------------------------------------------------------------------- //
// Per-shot contact sheets
// --------------------------------------------------------------------------- //

/// Most frames sampled per shot.
const MAX_PER_SHOT: i32 = 64;

struct ShotTile {
    /// Index into ShotTilePlan::shots.
    shot: usize,
    frame: i32,
}

struct ShotTilePlan {
    shots: Vec<crate::shots::Shot>,
    tiles: Vec<ShotTile>,
    per_shot: usize,
}

impl ShotTilePlan {
    /// "shot / camera" per tile, plus the frame when a shot has several tiles.
    fn labels(&self) -> Vec<Option<String>> {
        self.tiles
            .iter()
            .map(|t| {
                let shot = &self.shots[t.shot];
                Some(if self.per_shot > 1 {
                    format!("{} / {} / {}", shot.name, shot.camera, t.frame)
                } else {
                    format!("{} / {}", shot.name, shot.camera)
                })
            })
            .collect()
    }
}

/// The shot tiles to render when 'shots' is true (None otherwise).
fn plan_shot_tiles(
    eng: &NativeEngine,
    params: &Value,
    scene_start: i32,
    scene_end: i32,
) -> Result<Option<ShotTilePlan>, CommandError> {
    let per_shot = get_i32(params, "per_shot")?;
    if !get_bool(params, "shots")?.unwrap_or(false) {
        if per_shot.is_some() {
            return Err(invalid(
                "'per_shot' needs shots=true",
                "Pass {\"shots\": true, \"per_shot\": 3} for three frames of every shot.",
            ));
        }
        return Ok(None);
    }
    for key in ["frames", "count", "labels_from_markers"] {
        if params.get(key).is_some_and(|v| !v.is_null()) {
            return Err(invalid(
                format!("'{key}' cannot be combined with shots=true"),
                "With shots the tiles come from the timeline's camera-bound markers; use per_shot for more frames per shot and frame_start/frame_end to limit the range.",
            ));
        }
    }
    let per_shot = check_range("per_shot", per_shot.unwrap_or(1), 1, MAX_PER_SHOT)? as usize;
    let start = get_i32(params, "frame_start")?.unwrap_or(scene_start);
    let end = get_i32(params, "frame_end")?.unwrap_or(scene_end);
    if end < start {
        return Err(invalid(
            format!("frame_end ({}) must be >= frame_start ({})", end, start),
            "Swap the range bounds or leave them unset to use the scene range.",
        ));
    }
    let (shots, skipped) = crate::shots::scene_shots(eng, start, end);
    if shots.is_empty() {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            format!("No shots in frames {start}..{end}: no timeline marker has a renderable camera bound"),
        )
        .with_hint("Markers exist only in the scene: bind a camera to a timeline marker from ba run / program.run; scene.inspect lists the objects and cameras.")
        .with_details(json!({"skipped_markers": skipped.len()})));
    }
    let mut tiles = Vec::new();
    for (index, shot) in shots.iter().enumerate() {
        for frame in crate::shots::shot_frames(shot, per_shot) {
            tiles.push(ShotTile { shot: index, frame });
        }
    }
    Ok(Some(ShotTilePlan {
        shots,
        tiles,
        per_shot,
    }))
}

/// Render options that decide a tile's pixels besides the scene.
struct TileOptions<'a> {
    engine: Option<&'a str>,
    mode: &'a str,
    samples: i32,
    simplify: i32,
    tile_width: u32,
    tile_height: u32,
}

struct ShotRender {
    /// Cache key per tile, None when the cache is off for this call.
    keys: Vec<Option<u64>>,
    /// Tiles taken from the cache, in grid order.
    cached: Vec<Option<RgbaImage>>,
    /// Frames this call renders, in grid order.
    missing_frames: Vec<i32>,
    /// Why the cache was not used, if it was not.
    cache_off: Option<String>,
    digest_ms: f64,
    /// Shot cameras with their own digest (edits to them keep other shots' tiles).
    isolated_cameras: Vec<String>,
}

impl ShotRender {
    fn check_denoiser(&mut self, before: u64, after: u64) {
        if before != after {
            // Block both the immediate inserts and the settled-scene rekey.
            self.keys.fill(None);
            self.cache_off = Some("CPU denoising retry".into());
        }
    }
}

#[test]
fn fallback_tiles_do_not_fill_gpu_keys() {
    let mut sr = ShotRender {
        keys: vec![Some(7)],
        cached: vec![None],
        missing_frames: vec![1],
        cache_off: None,
        digest_ms: 0.,
        isolated_cameras: vec![],
    };
    sr.check_denoiser(0, 1);
    let mut cache = crate::shots::TileCache::default();
    let plan = ShotTilePlan {
        shots: vec![],
        tiles: vec![ShotTile { shot: 0, frame: 1 }],
        per_shot: 1,
    };
    let image = RgbaImage {
        width: 1,
        height: 1,
        data: vec![1, 2, 3, 255],
    };
    let tiles = finish_shot_tiles(&mut cache, &plan, &mut sr, &[1], &[image]).unwrap();
    assert_eq!(tiles[0].1.data, [1, 2, 3, 255]);
    assert!(cache.is_empty());
    assert!(sr.cache_off.is_some());
}

/// Cache key of every tile of the plan in the scene's current state.
fn shot_tile_keys(
    ctx: &CommandContext<'_>,
    plan: &ShotTilePlan,
    opts: &TileOptions<'_>,
) -> Result<(Vec<u64>, crate::blend_digest::SceneDigest), String> {
    let eng: &NativeEngine = ctx.engine;
    let mut cameras: Vec<String> = plan.shots.iter().map(|s| s.camera.clone()).collect();
    cameras.sort();
    cameras.dedup();
    let digest = crate::shots::scene_digest(eng, &cameras)?;
    if let Some(why) = &digest.uncacheable {
        return Err(why.clone());
    }
    let st = cycles_device_state(eng);
    let device = format!(
        "{}:{}:{}",
        st.compute_type, st.scene_device, st.devices_enabled
    );
    // Farm-eligible tiles have a closed dependency set. Never bless a
    // metadata-only external-file hit before the exporter can refuse it.
    #[cfg(feature = "farm")]
    let farm_cache = ctx.config.farm
        && opts.mode == "scene"
        && crate::render_plan::available(&ctx.state.session_id);
    #[cfg(not(feature = "farm"))]
    let farm_cache = false;
    let files = if farm_cache {
        #[cfg(feature = "farm")]
        crate::render_export::eligible(eng).map_err(str::to_owned)?;
        crate::shots::tile_key(&("baku/render/1", render_device_report(eng, "CYCLES", None).0))
    } else {
        crate::shots::tile_key(&(
            crate::shots::external_files_stamp(eng),
            ctx.state.inputs.library_receipts(),
        ))
    };
    let keys = plan
        .tiles
        .iter()
        .map(|tile| {
            let camera = &plan.shots[tile.shot].camera;
            let cam = digest.cameras.get(camera).map(|c| (c.isolated, c.local));
            crate::shots::tile_key(&(
                digest.global,
                cam,
                camera,
                tile.frame,
                (opts.engine, opts.mode, opts.samples, opts.simplify),
                (opts.tile_width, opts.tile_height),
                (&device, eng.gpu_enabled(), files),
            ))
        })
        .collect();
    Ok((keys, digest))
}

/// Digest the scene and look every tile up in the session's tile cache.
fn prepare_shot_render(
    ctx: &mut CommandContext<'_>,
    plan: &ShotTilePlan,
    opts: &TileOptions<'_>,
    use_cache: bool,
) -> ShotRender {
    let started = Instant::now();
    let digest = if use_cache {
        shot_tile_keys(ctx, plan, opts)
    } else {
        Err("cache=false".to_string())
    };
    let mut sr = ShotRender {
        keys: vec![None; plan.tiles.len()],
        cached: vec![None; plan.tiles.len()],
        missing_frames: Vec::new(),
        cache_off: None,
        digest_ms: 0.0,
        isolated_cameras: Vec::new(),
    };
    match digest {
        Err(why) => sr.cache_off = Some(why),
        Ok((keys, digest)) => {
            for (i, key) in keys.into_iter().enumerate() {
                sr.keys[i] = Some(key);
                sr.cached[i] = ctx.state.shot_tiles.get(key).map(|t| RgbaImage {
                    width: t.width,
                    height: t.height,
                    data: t.rgba,
                });
            }
            sr.isolated_cameras = digest
                .cameras
                .iter()
                .filter(|(_, c)| c.isolated)
                .map(|(name, _)| name.clone())
                .collect();
        }
    }
    sr.digest_ms = round2(ms_since(started));
    sr.missing_frames = plan
        .tiles
        .iter()
        .zip(&sr.cached)
        .filter(|(_, c)| c.is_none())
        .map(|(t, _)| t.frame)
        .collect();
    sr
}

/// Decode the tiles rendered by this call, cache them, and return every tile in grid order.
fn finish_shot_tiles(
    cache: &mut crate::shots::TileCache,
    plan: &ShotTilePlan,
    sr: &mut ShotRender,
    render_frames: &[i32],
    rendered: &[RgbaImage],
) -> Result<Vec<(i32, RgbaImage)>, CommandError> {
    let mut out = Vec::with_capacity(plan.tiles.len());
    for (i, tile) in plan.tiles.iter().enumerate() {
        let image = match sr.cached[i].clone() {
            Some(image) => image,
            None => {
                let image = render_frames
                    .iter()
                    .position(|f| *f == tile.frame)
                    .and_then(|k| rendered.get(k))
                    .cloned()
                    .ok_or_else(|| {
                        CommandError::new(
                            ErrorCode::BlenderError,
                            format!("Render finished but frame {} has no tile", tile.frame),
                        )
                    })?;
                if let Some(key) = sr.keys[i] {
                    cache.insert(
                        key,
                        crate::shots::CachedTile {
                            width: image.width,
                            height: image.height,
                            rgba: image.data.clone(),
                        },
                    );
                }
                image
            }
        };
        out.push((tile.frame, image));
    }
    Ok(out)
}

/// After rendering: a render can settle scene data it reads (e.g. fill in default colour
/// space names), so the scene the next call digests may differ from the one these tiles were
/// keyed on. File the tiles rendered by this call under the settled state's keys too.
fn rekey_rendered_tiles(
    ctx: &mut CommandContext<'_>,
    plan: &ShotTilePlan,
    sr: &mut ShotRender,
    opts: &TileOptions<'_>,
    images: &[(i32, RgbaImage)],
) {
    if sr.cache_off.is_some() || sr.missing_frames.is_empty() {
        return;
    }
    let started = Instant::now();
    if let Ok((keys, _)) = shot_tile_keys(ctx, plan, opts) {
        for (i, key) in keys.into_iter().enumerate() {
            if sr.cached[i].is_none() && sr.keys[i] != Some(key) {
                let image = &images[i].1;
                ctx.state.shot_tiles.insert(
                    key,
                    crate::shots::CachedTile {
                        width: image.width,
                        height: image.height,
                        rgba: image.data.clone(),
                    },
                );
            }
        }
    }
    sr.digest_ms = round2(sr.digest_ms + ms_since(started));
}

fn shot_report(plan: &ShotTilePlan, sr: &ShotRender) -> Value {
    let shots: Vec<Value> = plan
        .shots
        .iter()
        .enumerate()
        .map(|(index, shot)| {
            let mut reused = Vec::new();
            let mut rendered = Vec::new();
            for (tile, cached) in plan.tiles.iter().zip(&sr.cached) {
                if tile.shot == index {
                    if cached.is_some() {
                        reused.push(tile.frame);
                    } else {
                        rendered.push(tile.frame);
                    }
                }
            }
            let mut v = shot.to_json();
            v["reused_frames"] = json!(reused);
            v["rendered_frames"] = json!(rendered);
            v
        })
        .collect();
    json!(shots)
}

fn cache_report(sr: &ShotRender, cache: &crate::shots::TileCache) -> Value {
    let reused = sr.cached.iter().filter(|c| c.is_some()).count();
    json!({
        "enabled": sr.cache_off.is_none(),
        "reason": sr.cache_off,
        "tiles_reused": reused,
        "tiles_rendered": sr.cached.len() - reused,
        "digest_ms": sr.digest_ms,
        "isolated_cameras": sr.isolated_cameras,
        "entries": cache.len(),
        "bytes": cache.bytes(),
    })
}

// --------------------------------------------------------------------------- //
// render.sequence
// --------------------------------------------------------------------------- //

fn frame_png_path(out_dir: &Path, frame: i32) -> PathBuf {
    ba_frames::path(out_dir, frame)
}

/// The sequence's frame rate as scene.render gives it, (fps, fps_base): the fps param, else the
/// scene's. The movie writer makes 23.976 (24 / 1.001) exactly 24000/1001.
fn frame_rate(eng: &NativeEngine, params: &Value) -> Result<(i32, f32), CommandError> {
    if let Some(fps) = get_i32(params, "fps")? {
        return Ok((check_range("fps", fps, 1, FPS_MAX)?, 1.0));
    }
    let fps = rna_i32(eng, "scene.render.fps").unwrap_or(24).max(1);
    let base = rna_f64(eng, "scene.render.fps_base").unwrap_or(1.0) as f32;
    Ok((fps, base))
}

/// The stage a GPU render reports as it starts its MP4 encode, which reports nothing until it
/// returns: a renderer's stall clock stops until the next stage.
pub const ENCODE_STAGE: &str = "encode";
pub const PUBLISH_STAGE: &str = "publish";
/// The stage reported when the encode returned, restarting the stall clock.
pub const ENCODED_STAGE: &str = "encoded";
pub const CACHE_HIT_STAGE: &str = "cache_hit";

/// Encode the frames into `video` through the library's FFmpeg (Blender's movie writer, as stock
/// writes FFMPEG output): H.264 at CRF 20, yuv420p, at the scene's rate `fps / fps_base`. With
/// `audio`, the file is its sound as AAC from the first frame, padded with silence or cut to last
/// exactly as long as the frames; no loudness change. `size` is the frames' size; an odd width or
/// height loses its last column or top row.
fn encode_mp4(
    out_dir: &Path,
    frames: &[i32],
    size: [i32; 2],
    rate: (i32, f32),
    audio: Option<&Path>,
    video: &Path,
) -> Result<(), CommandError> {
    if let Some(audio_path) = audio
        && !audio_path.is_file()
    {
        return Err(CommandError::new(
            ErrorCode::NotFound,
            format!("Audio file not found: {}", audio_path.display()),
        )
        .with_hint("Pass an existing audio file path."));
    }
    ensure_parent(video)?;
    let movie_err = |e: anyhow::Error| {
        CommandError::new(ErrorCode::BlenderError, format!("encode_mp4: {e:#}"))
            .with_hint("Check that the output path is writable and media codecs are installed.")
    };
    let even_w = ((size[0].max(2) as u32) & !1).max(2);
    let even_h = ((size[1].max(2) as u32) & !1).max(2);
    let (fps, fps_base) = rate;
    let num = (f64::from(fps.max(1)) * 1000.0).round() as u32;
    let den = (f64::from(fps_base.max(1e-3)) * 1000.0).round().max(1.0) as u32;
    let video_rate = ba_edit::time::Rate::new(num, den).map_err(movie_err)?;
    let spec = ba_edit::codec::Video {
        rate: video_rate,
        size: [even_w, even_h],
        hdr: false,
        crf: 20,
    };
    let mut segments = Vec::new();
    for chunk in frames.chunks(48) {
        let packets = ba_edit::codec::picture(spec, chunk.len(), |i| {
            let path = frame_png_path(out_dir, chunk[i]);
            let mut rgb = image::open(&path)
                .map_err(|e| anyhow::anyhow!("read {}: {e}", path.display()))?
                .to_rgb8();
            if rgb.width() != even_w || rgb.height() != even_h {
                rgb = image::imageops::crop_imm(
                    &rgb,
                    0,
                    0,
                    even_w.min(rgb.width()),
                    even_h.min(rgb.height()),
                )
                .to_image();
            }
            Ok(rgb)
        })
        .map_err(movie_err)?;
        segments.push(packets);
    }
    let samples = video_rate.sample(frames.len() as i64).map_err(movie_err)?;
    let target_len = (samples.max(1) as usize) * 2;
    let mut pcm = match audio {
        Some(audio_path) => ba_edit::decode_audio_48k_stereo(audio_path).map_err(movie_err)?,
        None => Vec::new(),
    };
    pcm.resize(target_len, 0.0);
    let audio_packets = ba_edit::codec::audio(&pcm).map_err(movie_err)?;
    let abs_video = std::path::absolute(video).map_err(|e| movie_err(e.into()))?;
    ba_edit::codec::mux(&abs_video, spec, &segments, &audio_packets, samples).map_err(movie_err)?;
    Ok(())
}
#[cfg(feature = "test-hooks")]
pub static SEQUENCE_FREEZES: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Default)]
struct SequenceFreezeOpts<'a> {
    format: ba_frames::FrameFormat,
    camera: Option<&'a str>,
    passes: &'a [String],
    film_transparent: Option<bool>,
    sim_manifest: Option<[u8; 32]>,
    engine: Option<&'a str>,
    preset: Option<&'a str>,
}

/// Entire, canonical evaluated take. Do this on the actual rendering actor,
/// after the device override. Unsealed inputs must never authorize a hit.
#[allow(dead_code)]
fn freeze_sequence(
    ctx: &mut CommandContext<'_>,
    size: [u32; 2],
    resolution: [i32; 3],
    samples: Option<i32>,
    device: &str,
    sealed: Option<&[u8]>,
) -> anyhow::Result<ba_frames::Frozen> {
    freeze_sequence_with(
        ctx,
        size,
        resolution,
        samples,
        device,
        sealed,
        SequenceFreezeOpts::default(),
    )
}

#[allow(clippy::too_many_arguments)]
fn freeze_sequence_with(
    ctx: &mut CommandContext<'_>,
    size: [u32; 2],
    resolution: [i32; 3],
    samples: Option<i32>,
    device: &str,
    sealed: Option<&[u8]>,
    opts: SequenceFreezeOpts<'_>,
) -> anyhow::Result<ba_frames::Frozen> {
    #[cfg(feature = "test-hooks")]
    SEQUENCE_FREEZES.fetch_add(1, Ordering::Relaxed);
    let build = crate::BUILD
        .get()
        .filter(|(version, commit, date)| {
            [*version, *commit, *date]
                .iter()
                .all(|s| !s.trim().is_empty() && *s != "unknown")
        })
        .ok_or_else(|| anyhow::anyhow!("missing Baku build identity"))?;
    if sealed.is_none() {
        crate::render_flush::prepare(ctx.engine)?;
    }
    ctx.state.inputs.refresh(ctx.engine)?;
    ctx.state.inputs.verify_render()?;
    anyhow::ensure!(
        ctx.state.inputs.is_empty(),
        "external inputs are not sealed; pack them to reuse frames"
    );
    anyhow::ensure!(
        !crate::render_bake::dirty_pixels()?,
        "unsaved pixel buffers"
    );
    let ocio = sequence_color()?;
    anyhow::ensure!(
        !rna_bool(ctx.engine, "scene.render.use_stamp").unwrap_or(true),
        "render stamp may include wall time"
    );
    let active =
        rna_str(ctx.engine, "scene.name").ok_or_else(|| anyhow::anyhow!("no active scene"))?;
    // A farm take already has a bounded, inspected exact copy. Derive
    // the same Frozen identity from precisely the bytes workers receive.
    // Otherwise reuse SessionState::digest_cache so an unchanged .blend is
    // saved and hashed at most once per edit.
    let base_scene = match sealed {
        Some(bytes) => {
            if let Some(cam) = opts.camera {
                crate::blend_digest::sequence_camera_digests(bytes)
                    .map_err(anyhow::Error::msg)?
                    .for_camera(cam)
            } else {
                crate::blend_digest::sequence_digest(bytes).map_err(anyhow::Error::msg)?
            }
        }
        None => {
            let stamp = crate::state::DigestStamp::of(ctx.state, ctx.engine);
            if let Some(cam) = opts.camera {
                if let Some((cs, ref digests)) = ctx.state.digest_cache.sequence_cameras
                    && cs == stamp
                {
                    ctx.state.digest_cache.hits += 1;
                    digests.for_camera(cam)
                } else {
                    let digests =
                        crate::blend_digest::sequence_camera_digests_doc(ctx.engine.document())
                            .map_err(anyhow::Error::msg)?;
                    let out = digests.for_camera(cam);
                    ctx.state.digest_cache.sequence_cameras = Some((stamp, digests));
                    ctx.state.digest_cache.misses += 1;
                    out
                }
            } else if let Some((cs, digest)) = ctx.state.digest_cache.sequence
                && cs == stamp
            {
                ctx.state.digest_cache.hits += 1;
                digest
            } else {
                let digest = crate::blend_digest::sequence_digest_doc(ctx.engine.document())
                    .map_err(anyhow::Error::msg)?;
                ctx.state.digest_cache.sequence = Some((stamp, digest));
                ctx.state.digest_cache.misses += 1;
                digest
            }
        }
    };
    let scene = match opts.sim_manifest {
        Some(ref sim) => crate::blend_digest::fold_sim_manifest(base_scene, sim),
        None => base_scene,
    };
    let eng: &NativeEngine = ctx.engine;
    // Software graphics and CPU renders need a machine identity too. Never
    // initialize a graphics context or NVML just to fingerprint a CPU job.
    let cpu = ba_supervisor::cpu::identity().map_err(anyhow::Error::msg)?;
    let renderer = if eng.gpu_enabled() && device != "CPU" {
        renderer_identity(eng).map_err(anyhow::Error::msg)?
    } else {
        json!({"driver":ba_supervisor::driver::identity().map_err(anyhow::Error::msg)?})
    };
    let is_legacy = opts.format.is_png()
        && opts.camera.is_none()
        && opts.passes.is_empty()
        && opts.film_transparent.is_none()
        && opts.sim_manifest.is_none()
        && opts.preset.is_none();
    if is_legacy {
        let cohort = (
            // v1 could contain mixed-profile farm frames with calibration disabled.
            "sequence-machine:v2",
            build,
            eng.version(),
            env!("CARGO_PKG_VERSION"),
            ocio,
            device,
            cpu,
            renderer,
            std::env::consts::OS,
            std::env::consts::ARCH,
            PNG_COMPRESSION,
        );
        // Match the settings, not only the raster: a driver can distinguish
        // 1920 at 50 percent from 960 at 100 percent.
        return ba_frames::Frozen::new(size, &(scene, active, resolution, samples), &cohort);
    }
    // Extended / EXR proof: packed little-endian binary SHA-256 (zero JSON).
    let mut sh = ba_frames::KeyHasher::new("scene:bin:v2");
    sh.bytes(&scene)
        .str(&active)
        .i32(resolution[0])
        .i32(resolution[1])
        .i32(resolution[2])
        .opt_i32(samples)
        .opt_bool(opts.film_transparent);
    if let Some(ref sim) = opts.sim_manifest {
        sh.u8(1).bytes(sim);
    } else {
        sh.u8(0);
    }
    if opts.engine.is_some() || opts.preset.is_some() {
        sh.opt_str(opts.engine).opt_str(opts.preset);
    }
    let mut rh = ba_frames::KeyHasher::new("renderer:bin:v2");
    rh.str("sequence-machine:v2")
        .str(build.0)
        .str(build.1)
        .str(build.2)
        .str(&eng.version())
        .str(env!("CARGO_PKG_VERSION"))
        .str(&ocio)
        .str(device)
        .str(&format!("{cpu:?}"))
        .str(&renderer.to_string())
        .str(std::env::consts::OS)
        .str(std::env::consts::ARCH)
        .i32(PNG_COMPRESSION);
    Ok(
        ba_frames::Frozen::from_digests(size, sh.finish_hex(), rh.finish_hex())
            .with_format(opts.format)
            .with_camera(opts.camera.map(str::to_owned))
            .with_passes(opts.passes.iter().cloned()),
    )
}

/// Blender sets OCIO to the installed profile at initialization. Fingerprint
/// its tables once per loaded, immutable SDK. A custom search path may refer
/// to arbitrary outside LUTs, so that case stays on the cold path.
fn sequence_color() -> anyhow::Result<String> {
    let mut vars: std::collections::BTreeMap<String, Vec<u8>> = std::env::vars_os()
        .filter_map(|(k, v)| {
            let k = k.to_str()?;
            (k == "OCIO" || k.starts_with("OCIO_"))
                .then(|| (k.to_owned(), v.as_encoded_bytes().to_vec()))
        })
        .collect();
    if let Some(ocio) = std::env::var_os("OCIO").filter(|v| !v.is_empty()) {
        let hash = ba_frames::file_hash(Path::new(&ocio))?;
        vars.insert("OCIO_SHA256".into(), hash.into_bytes());
    }
    ba_frames::key("color:native-agx:v1", &vars)
}

fn sequence_error(error: anyhow::Error) -> CommandError {
    match error.downcast::<CommandError>() {
        Ok(cmd) => cmd,
        Err(err) => CommandError::new(
            ErrorCode::BlenderError,
            format!("Sequence verification: {err:#}"),
        ),
    }
}

/// AUTO follows the scene and the available backend. Explain CPU results
/// without attributing a deliberate CPU override to a missing GPU.
fn render_device_report(
    eng: &NativeEngine,
    engine: &str,
    requested: Option<&str>,
) -> (String, Option<String>) {
    if engine == "BLENDER_WORKBENCH" {
        if let Some(backend) = LAST_PREVIEW_BACKEND.get() {
            return match backend {
                preview_raster::Backend::Gpu => ("GPU".into(), None),
                preview_raster::Backend::Cpu => ("CPU".into(), None),
            };
        }
        if requested.is_some_and(|d| d.eq_ignore_ascii_case("CPU")) {
            return ("CPU".into(), None);
        }
        let gpu_ok = eng.gpu_enabled() && preview_raster::gpu_available();
        return (if gpu_ok { "GPU" } else { "CPU" }.into(), None);
    }
    if engine != "CYCLES" && engine != "BLENDER_EEVEE" {
        return ("CPU".into(), None);
    }
    if requested.is_some_and(|d| d.eq_ignore_ascii_case("CPU")) {
        return ("CPU".into(), None);
    }
    let state = cycles_device_state(eng);
    let card = eng.gpu_enabled() && state.compute_type != "NONE" && state.devices_enabled > 0;
    if card && state.scene_device == "GPU" {
        return (state.compute_type, None);
    }
    // An ordinary CPU scene in a CPU session, with no device request, is intentional.
    let gpu_session = eng.gpu_enabled() || crate::render_executor::enabled();
    if !gpu_session && requested.is_none() && state.scene_device == "CPU" {
        return ("CPU".into(), None);
    }
    let reason = if !gpu_session {
        "GPU rendering is disabled in this session"
    } else if state.scene_device == "CPU" {
        "scene.cycles.device is 'CPU'; pass device GPU to request a GPU for one call"
    } else if state.compute_type == "NONE" {
        "no Cycles GPU backend is active"
    } else {
        "no Cycles GPU devices are enabled"
    };
    (
        "CPU".into(),
        Some(format!("Cycles AUTO rendered on the CPU because {reason}.")),
    )
}

/// Render selected frames to `frame_####.png`, one frame list per run, optional MP4.
pub fn handle_sequence(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    render_console::run_with_chunks(|console| render_sequence(ctx, params, console))
}

/// Adaptive default sequence chunk size (auto-sized from frame count; the farm
/// scheduler further adapts per-lease slices from active workers and measured
/// frame throughput). Never exposed as a user/agent CLI or MCP knob.
fn auto_sequence_chunk_size(frame_count: usize) -> usize {
    match frame_count {
        0..=1 => 1,
        2..=8 => 4,
        9..=32 => 10,
        _ => 16,
    }
}

fn reject_chunk_size_param(params: &Value) -> Result<(), CommandError> {
    if params.get("chunk_size").is_some_and(|v| !v.is_null()) {
        return Err(invalid(
            "chunk_size is no longer a public parameter",
            "Omit --chunk_size / chunk_size; Baku auto-sizes sequence and farm chunks adaptively.",
        ));
    }
    Ok(())
}

/// Fail-fast farm eligibility preflight for `ba render.sequence --provider ...`,
/// invoked by the CLI BEFORE provisioning cloud pods so ineligible scenes never
/// bill provider capacity.
#[cfg(feature = "farm")]
pub fn preflight_farm_sequence(
    ctx: &mut CommandContext<'_>,
    params: &Value,
    require_gpu: bool,
) -> Result<Value, CommandError> {
    preflight_farm_sequence_with_mode(ctx, params, require_gpu, false)
}

#[cfg(feature = "farm")]
pub fn preflight_farm_sequence_with_mode(
    ctx: &mut CommandContext<'_>,
    params: &Value,
    require_gpu: bool,
    cloud_only: bool,
) -> Result<Value, CommandError> {
    preflight_farm_sequence_with_targets(ctx, params, require_gpu, cloud_only, &[])
}

#[cfg(feature = "farm")]
pub fn preflight_farm_sequence_with_targets(
    ctx: &mut CommandContext<'_>,
    params: &Value,
    require_gpu: bool,
    cloud_only: bool,
    extra_targets: &[String],
) -> Result<Value, CommandError> {
    if let Some(pin) = ctx.state.active_remote_scene(ctx.engine).cloned() {
        return preflight_farm_sequence_remote_pinned(
            ctx,
            params,
            require_gpu,
            cloud_only,
            extra_targets,
            &pin,
        );
    }
    let checkpoint = ctx.engine.checkpoint();
    let prev_overlay = ctx
        .state
        .blood_scene
        .as_ref()
        .map(|bs| bs.overlay.save_materialized_state());
    let result = preflight_farm_sequence_inner(ctx, params, require_gpu, cloud_only, extra_targets);
    let _ = ctx.engine.restore(&checkpoint);
    if let Some(state) = prev_overlay
        && let Some(bs) = ctx.state.blood_scene.as_mut()
    {
        bs.overlay.restore_materialized_state(state);
    }
    result
}

#[cfg(feature = "farm")]
fn estimate_scene_upload_bytes(eng: &NativeEngine) -> u64 {
    let mut total = eng.document().serialized_len() as u64;
    let open_path = eng.file_path();
    if !open_path.is_empty()
        && let Ok(meta) = std::fs::metadata(&open_path)
    {
        total = total.max(meta.len());
    }
    if let Ok(raw) = eng.external_paths_json()
        && let Ok(paths) = serde_json::from_str::<Vec<std::path::PathBuf>>(&raw)
    {
        let mut seen = std::collections::BTreeSet::new();
        if !open_path.is_empty()
            && let Ok(canon) = std::fs::canonicalize(&open_path)
        {
            seen.insert(canon);
        }
        for path in paths {
            let key = std::fs::canonicalize(&path).unwrap_or(path);
            if seen.insert(key.clone())
                && let Ok(meta) = std::fs::metadata(&key)
                && meta.is_file()
            {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

#[cfg(feature = "farm")]
pub fn estimate_local_render_seconds(
    frame_count: usize,
    dims: [u32; 2],
    samples: u32,
    device: ba_protocol::farm::Device,
) -> f64 {
    if frame_count == 0 {
        return 0.0;
    }
    let pixels = f64::from(dims[0]) * f64::from(dims[1]);
    let spp = f64::from(samples.max(1));
    let (samples_per_sec, per_frame_floor_s, warmup_s) = if device == ba_protocol::farm::Device::Cpu
    {
        (25_000_000.0, 0.15, 0.5)
    } else {
        (350_000_000.0, 0.35, 1.5)
    };
    let per_frame_s = (pixels * spp / samples_per_sec) + per_frame_floor_s;
    warmup_s + (frame_count as f64) * per_frame_s
}

#[cfg(feature = "farm")]
fn preflight_farm_sequence_inner(
    ctx: &mut CommandContext<'_>,
    params: &Value,
    require_gpu: bool,
    cloud_only: bool,
    extra_targets: &[String],
) -> Result<Value, CommandError> {
    if rna_str(ctx.engine, "scene.camera.name")
        .unwrap_or_default()
        .is_empty()
    {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            "Farm preflight refused render (missing_camera): scene has no active camera",
        )
        .with_hint("Set scene.camera before rendering on the farm.")
        .with_details(json!({"reason": "missing_camera"})));
    }
    let (frames, _step) = sequence_frames(ctx.engine, params)?;
    let out_dir_raw = get_str(params, "out_dir")?.unwrap_or("");
    if out_dir_raw.is_empty() {
        return Err(invalid(
            "'out_dir' is required for render.sequence",
            "Pass e.g. {\"out_dir\": \"/tmp/shot\"} to receive frame_####.png files.",
        ));
    }
    let out_dir = abs_path(out_dir_raw);
    if out_dir.exists() && !out_dir.is_dir() {
        return Err(invalid(
            format!("'out_dir' is not a directory: {}", out_dir.display()),
            "Pass a directory path for out_dir.",
        ));
    }
    match get_str(params, "audio")? {
        None => {}
        Some(_) if get_str(params, "encode_mp4")?.is_none_or(str::is_empty) => {
            return Err(invalid(
                "'audio' is muxed into the encode_mp4 video, which is not requested",
                "Pass encode_mp4 too, e.g. {\"encode_mp4\": \"shot.mp4\", \"audio\": \"music.wav\"}.",
            ));
        }
        Some(raw) => {
            let path = abs_path(raw);
            if !path.is_file() {
                return Err(CommandError::new(
                    ErrorCode::NotFound,
                    format!("Audio file not found: {}", path.display()),
                )
                .with_hint("Pass an existing audio file (WAV, FLAC, MP3, AAC, ...)."));
            }
        }
    }
    reject_chunk_size_param(params)?;
    let width = get_i32(params, "width")?.unwrap_or(0);
    let height = get_i32(params, "height")?.unwrap_or(0);
    let percentage = get_i32(params, "percentage")?.unwrap_or(0);
    let samples = get_i32(params, "samples")?.unwrap_or(0);
    if width != 0 {
        check_range("width", width, RES_MIN, RES_MAX)?;
    }
    if height != 0 {
        check_range("height", height, RES_MIN, RES_MAX)?;
    }
    if percentage != 0 {
        check_range("percentage", percentage, 1, PERCENTAGE_MAX)?;
    }
    if samples != 0 {
        check_range("samples", samples, 1, SAMPLES_MAX)?;
    }
    let _engine_override = apply_sequence_engine_override(ctx.engine, params)?;
    refuse_unplayable_sims(ctx)?;
    ensure_live_sim_frames(ctx, &frames)?;
    persist_live_sim_sources(ctx)?;
    let (guard, selected_device) = if !ctx.engine.gpu_enabled() && crate::render_executor::enabled()
    {
        (None, Some(preflight_renderer_device(ctx, params)?))
    } else {
        ensure_cycles_default_device(ctx, None)?;
        (
            DeviceOverride::apply(ctx, params, None, "the scene's engine")?,
            None,
        )
    };
    let _bloom = bloom::Bloom::apply(params)?;
    let _compositor = CpuCompositor::apply(ctx.engine, None)?;
    let engine_name = rna_str(ctx.engine, "scene.render.engine").unwrap_or_default();
    let or_scene = |value: i32, path: &str, default: i32| {
        if value != 0 {
            value
        } else {
            rna_i32(ctx.engine, path).unwrap_or(default)
        }
    };
    let resolution = [
        or_scene(width, "scene.render.resolution_x", 1920),
        or_scene(height, "scene.render.resolution_y", 1080),
        or_scene(percentage, "scene.render.resolution_percentage", 100),
    ];
    let effective_samples = match engine_name.as_str() {
        "CYCLES" => Some(or_scene(samples, "scene.cycles.samples", 0)),
        "BLENDER_EEVEE" => Some(or_scene(samples, "scene.eevee.taa_render_samples", 0)),
        _ => None,
    };
    let (ext_sources, bake_actors) = match farm::parse_ext_options(params) {
        Ok(v) => v,
        Err(e) => {
            if let Some(g) = guard {
                g.restore(ctx.engine);
            }
            return Err(e);
        }
    };
    let preflight = farm::preflight_sequence(
        ctx,
        &frames,
        resolution,
        effective_samples,
        require_gpu,
        cloud_only,
        selected_device,
        &ext_sources,
        bake_actors,
        extra_targets,
    );
    if let Some(g) = guard {
        g.restore(ctx.engine);
    }
    let (warnings, local_device, dims, recipe_samples) = preflight?;
    let overwrite = get_bool(params, "overwrite")?.unwrap_or(true);
    let pending_frames = if overwrite || !out_dir.is_dir() {
        frames.len()
    } else {
        frames
            .iter()
            .filter(|&&f| !frame_png_path(&out_dir, f).is_file())
            .count()
    };
    let estimated_scene_bytes = estimate_scene_upload_bytes(ctx.engine);
    let estimated_local_render_s =
        estimate_local_render_seconds(pending_frames, dims, recipe_samples, local_device);
    Ok(json!({
        "eligible": true,
        "warnings": warnings,
        "estimated_scene_bytes": estimated_scene_bytes,
        "frame_count": pending_frames,
        "local_device": local_device.backend(),
        "estimated_local_render_s": (estimated_local_render_s * 1000.0).round() / 1000.0,
    }))
}

/// Resolve and validate the per-call Cycles device in an isolated renderer session.
///
/// The authoring daemon deliberately owns no GPU context when a separate renderer process holds
/// it. Applying DeviceOverride there would read the author's absent GPU and refuse a request
/// the renderer can satisfy. Instead, probe the real renderer (initialising its isolated GPU)
/// and ask it for the active Cycles backend. Explicit device GPU resolves through the same
/// backend order as activate_cycles_gpu_device and restores the session preference afterwards.
#[cfg(feature = "farm")]
fn preflight_renderer_device(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<ba_protocol::farm::Device, CommandError> {
    let requested = preflight_requested_device(params)?;
    let engine = rna_str(ctx.engine, "scene.render.engine").unwrap_or_default();
    if engine != "CYCLES" {
        if let Some(g) = DeviceOverride::apply(ctx, params, None, "the scene's engine")? {
            g.restore(ctx.engine);
        }
        return Ok(ba_protocol::farm::Device::Cpu);
    }
    let scene_device =
        rna_str(ctx.engine, "scene.cycles.device").unwrap_or_else(|| "CPU".to_owned());
    if !preflight_requests_gpu(&requested, &scene_device) {
        return Ok(ba_protocol::farm::Device::Cpu);
    }
    let status = crate::render_executor::farm_device(ctx.config, requested == "GPU")?;
    let chosen = active_renderer_gpu(&status);
    if requested != "GPU" {
        return Ok(chosen.unwrap_or(ba_protocol::farm::Device::Cpu));
    }
    chosen.ok_or_else(|| {
        CommandError::new(
            ErrorCode::InvalidState,
            "device GPU: the isolated renderer has no usable Cycles GPU",
        )
        .with_hint("Use a session with an active Cycles GPU backend before renting cloud workers.")
    })
}

#[cfg(feature = "farm")]
fn preflight_requested_device(params: &Value) -> Result<String, CommandError> {
    let Some(raw) = get_str(params, "device")? else {
        return Ok("AUTO".to_owned());
    };
    let requested = raw.to_uppercase();
    if !matches!(
        requested.as_str(),
        "AUTO" | "CPU" | "GPU" | "OPTIX" | "METAL"
    ) {
        return Err(invalid(
            format!("Unknown device '{requested}'"),
            "Use AUTO (the scene's device), CPU, GPU, OPTIX, or METAL.",
        ));
    }
    Ok(requested)
}

#[cfg(feature = "farm")]
fn preflight_requests_gpu(requested: &str, scene_device: &str) -> bool {
    match requested {
        "CPU" => false,
        "GPU" => true,
        _ => scene_device.eq_ignore_ascii_case("GPU"),
    }
}

#[cfg(feature = "farm")]
fn active_renderer_gpu(state: &Value) -> Option<ba_protocol::farm::Device> {
    if state.get("enabled") != Some(&Value::Bool(true)) {
        return None;
    }
    state
        .get("cycles_device")
        .and_then(Value::as_str)
        .and_then(ba_protocol::farm::Device::from_backend)
        .filter(|device| *device != ba_protocol::farm::Device::Cpu)
}

fn sequence_frames(eng: &NativeEngine, params: &Value) -> Result<(Vec<i32>, i32), CommandError> {
    let scene_start = rna_i32(eng, "scene.frame_start").unwrap_or(1);
    let scene_end = rna_i32(eng, "scene.frame_end").unwrap_or(250);
    resolved_sequence_frames(scene_start, scene_end, params)
}

fn resolved_sequence_frames(
    scene_start: i32,
    scene_end: i32,
    params: &Value,
) -> Result<(Vec<i32>, i32), CommandError> {
    if let Some(raw) = params.get("frames").filter(|v| !v.is_null()) {
        for key in ["frame_start", "frame_end", "frame_step"] {
            if params.get(key).is_some_and(|v| !v.is_null()) {
                return Err(invalid(
                    format!("'frames' cannot be combined with '{key}'"),
                    "Pass either a sparse 'frames' list or frame_start/frame_end/frame_step.",
                ));
            }
        }
        let arr = raw.as_array().ok_or_else(|| {
            invalid(
                "'frames' must be an array of integers",
                "Pass e.g. {\"frames\": [1, 5, 12]}.",
            )
        })?;
        if arr.is_empty() {
            return Err(invalid(
                "'frames' must not be empty",
                "Pass at least one frame number.",
            ));
        }
        let mut set = BTreeSet::new();
        for item in arr {
            let n = item
                .as_i64()
                .and_then(|v| i32::try_from(v).ok())
                .ok_or_else(|| {
                    invalid(
                        "'frames' entries must be integers",
                        "Pass e.g. {\"frames\": [1, 5, 12]}.",
                    )
                })?;
            check_range("frames", n, -MAX_FRAME, MAX_FRAME)?;
            set.insert(n);
        }
        return Ok((set.into_iter().collect(), 1));
    }
    let frame_start = get_i32(params, "frame_start")?.unwrap_or(scene_start);
    let frame_end = get_i32(params, "frame_end")?.unwrap_or(scene_end);
    check_range("frame_start", frame_start, -MAX_FRAME, MAX_FRAME)?;
    check_range("frame_end", frame_end, -MAX_FRAME, MAX_FRAME)?;
    if frame_end < frame_start {
        return Err(invalid(
            format!(
                "frame_end ({}) must be >= frame_start ({})",
                frame_end, frame_start
            ),
            "Swap the range bounds or leave them unset to use the scene range.",
        ));
    }
    let step = check_range(
        "frame_step",
        get_i32(params, "frame_step")?.unwrap_or(1),
        1,
        MAX_FRAME,
    )?;
    let count = ((frame_end - frame_start) / step + 1) as usize;
    if count == 0 {
        return Err(invalid(
            "The frame range selects no frames",
            "Widen frame_start..frame_end or lower step.",
        ));
    }
    let frames: Vec<i32> = (0..count).map(|i| frame_start + i as i32 * step).collect();
    Ok((frames, step))
}

fn parse_sequence_format(params: &Value) -> Result<ba_frames::FrameFormat, CommandError> {
    match get_str(params, "file_format")? {
        None => Ok(ba_frames::FrameFormat::Png),
        Some(raw) => ba_frames::FrameFormat::parse(raw).map_err(|_| {
            invalid(
                format!("Unsupported file_format '{raw}'"),
                "Use one of: PNG, OPEN_EXR, OPEN_EXR_MULTILAYER.",
            )
        }),
    }
}

/// Typed summary of one `render.sequence` execution (used by `BKU1` binary RPC).
#[derive(Debug, Clone)]
struct SequenceOutcome {
    sequence_digest: String,
    cached_count: u32,
    rendered_count: u32,
    frames: Vec<BinaryRenderedFrame>,
}

/// One frame entry in [`BinaryRenderSequenceReply`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinaryRenderedFrame {
    pub frame: i32,
    pub path: String,
    pub cached: bool,
}

/// Typed request for `BKU1` `0x10` `RenderFrame`.
#[derive(Debug, Clone)]
pub struct BinaryRenderFrameReq {
    pub frame: i32,
    pub width: u32,
    pub height: u32,
    pub percentage: u32,
    pub samples: u32,
    pub engine: u8,
    pub device: u8,
    pub file_format: u8,
    pub film_transparent: bool,
    pub camera: Option<String>,
    pub scene: Option<String>,
    pub passes: Vec<String>,
    pub path: Option<String>,
    pub use_cache: bool,
}

/// Typed reply for `BKU1` `0x90` `RenderFrame`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinaryRenderFrameReply {
    pub path: String,
    pub frame: i32,
    pub width: u32,
    pub height: u32,
    pub file_format: u8,
    pub bytes: u64,
    pub producer_generation: u64,
    pub cached: bool,
}

/// Typed request for `BKU1` `0x1a` `RenderSequence`.
#[derive(Debug, Clone)]
pub struct BinaryRenderSequenceReq {
    pub start: Option<i32>,
    pub end: Option<i32>,
    pub step: Option<i32>,
    pub frames: Vec<i32>,
    pub width: u32,
    pub height: u32,
    pub percentage: u32,
    pub samples: u32,
    pub engine: u8,
    pub device: u8,
    pub file_format: u8,
    pub film_transparent: bool,
    pub camera: Option<String>,
    pub scene: Option<String>,
    pub passes: Vec<String>,
    pub output_dir: Option<String>,
    pub use_cache: bool,
}

/// Typed reply for `BKU1` `0x9a` `RenderSequence`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinaryRenderSequenceReply {
    pub sequence_digest: String,
    pub producer_generation: u64,
    pub cached_count: u32,
    pub rendered_count: u32,
    pub frames: Vec<BinaryRenderedFrame>,
}

fn bin_engine(tag: u8) -> Result<(&'static str, bool), CommandError> {
    match tag {
        0 => Ok(("CYCLES", false)),
        1 => Ok(("BLENDER_EEVEE", false)),
        2 => Ok(("BLENDER_WORKBENCH", false)),
        3 => Ok(("BLENDER_WORKBENCH", true)),
        _ => Err(invalid(
            format!("Unknown binary engine tag {tag}"),
            "Use 0 (CYCLES), 1 (EEVEE), 2 (BLENDER_WORKBENCH), or 3 (WIREFRAME).",
        )),
    }
}

fn bin_preview_device(tag: u8) -> preview_raster::Device {
    match tag {
        0 => preview_raster::Device::Auto,
        1 => preview_raster::Device::Cpu,
        _ => preview_raster::Device::Gpu,
    }
}

fn bin_device_str(tag: u8) -> Result<&'static str, CommandError> {
    match tag {
        0 => Ok("AUTO"),
        1 => Ok("CPU"),
        2 => Ok("GPU"),
        3 => Ok("OPTIX"),
        4 => Ok("METAL"),
        _ => Err(invalid(
            format!("Unknown binary device tag {tag}"),
            "Use 0 (AUTO), 1 (CPU), 2 (GPU), 3 (OPTIX), or 4 (METAL).",
        )),
    }
}

fn bin_format(tag: u8) -> Result<ba_frames::FrameFormat, CommandError> {
    ba_frames::FrameFormat::from_tag(tag).map_err(|_| {
        invalid(
            format!("Unknown binary file_format tag {tag}"),
            "Use 0 (PNG), 1 (OPEN_EXR), or 2 (OPEN_EXR_MULTILAYER).",
        )
    })
}

/// Execute `BKU1` `0x1a` `RenderSequence` on the actor thread without mutating
/// the session or bumping `producer_generation`.
pub fn render_sequence_binary(
    ctx: &mut CommandContext<'_>,
    req: &BinaryRenderSequenceReq,
) -> Result<BinaryRenderSequenceReply, CommandError> {
    #[cfg(feature = "farm")]
    let remote_pinned = ctx.state.active_remote_scene(ctx.engine).is_some();
    #[cfg(not(feature = "farm"))]
    let remote_pinned = false;
    if !remote_pinned {
        check_scene_guard(ctx.engine, req.scene.as_deref())?;
    }
    let (engine_name, wireframe) = bin_engine(req.engine)?;
    let device_name = bin_device_str(req.device)?;
    let format = bin_format(req.file_format)?;
    let is_preview = matches!(req.engine, 2 | 3);
    let _wireframe = WireframeGuard::apply(wireframe);
    let _preview_beauty_exr = PreviewBeautyExrGuard::apply(is_preview);
    let _preview_device =
        PreviewDeviceGuard::apply(is_preview.then(|| bin_preview_device(req.device)));
    let out_dir = match &req.output_dir {
        Some(dir) => PathBuf::from(dir),
        None => unique_path(&ctx.state.scratch_dir, "bin-seq"),
    };
    let mut map = serde_json::Map::new();
    map.insert(
        "out_dir".into(),
        Value::String(out_dir.to_string_lossy().into_owned()),
    );
    map.insert(
        "file_format".into(),
        Value::String(format.as_str().to_owned()),
    );
    map.insert("device".into(), Value::String(device_name.to_owned()));
    map.insert("film_transparent".into(), Value::Bool(req.film_transparent));
    if !req.frames.is_empty() {
        map.insert(
            "frames".into(),
            Value::Array(req.frames.iter().map(|&f| json!(f)).collect()),
        );
    } else {
        if let Some(s) = req.start {
            map.insert("frame_start".into(), json!(s));
        }
        if let Some(e) = req.end {
            map.insert("frame_end".into(), json!(e));
        }
        if let Some(st) = req.step {
            map.insert("frame_step".into(), json!(st));
        }
    }
    if req.width > 0 {
        map.insert("width".into(), json!(req.width));
    }
    if req.height > 0 {
        map.insert("height".into(), json!(req.height));
    }
    if req.percentage > 0 {
        map.insert("percentage".into(), json!(req.percentage));
    }
    if req.samples > 0 {
        map.insert("samples".into(), json!(req.samples));
    }
    if let Some(ref cam) = req.camera {
        map.insert("camera".into(), Value::String(cam.clone()));
    }
    if let Some(ref sc) = req.scene {
        map.insert("scene".into(), Value::String(sc.clone()));
    }
    if !req.passes.is_empty() {
        map.insert(
            "passes".into(),
            Value::Array(req.passes.iter().cloned().map(Value::String).collect()),
        );
    }
    let params = Value::Object(map);
    let mut outcome_slot: Option<SequenceOutcome> = None;
    let res = if remote_pinned {
        render_console::run_with_chunks(|console| {
            let (val, outcome) = render_sequence_inner(ctx, &params, console, req.use_cache)?;
            outcome_slot = Some(outcome);
            Ok(val)
        })
    } else {
        let checkpoint = ctx.engine.checkpoint();
        let cur_engine = rna_str(ctx.engine, "scene.render.engine").unwrap_or_default();
        if cur_engine != engine_name
            && let Err(e) = ctx.engine.rna_set_str("scene.render.engine", engine_name)
        {
            let _ = ctx.engine.restore(&checkpoint);
            return Err(map_err(e));
        }
        let res = render_console::run_with_chunks(|console| {
            let (val, outcome) = render_sequence_inner(ctx, &params, console, req.use_cache)?;
            outcome_slot = Some(outcome);
            Ok(val)
        });
        let _ = ctx.engine.restore(&checkpoint);
        res
    };
    res?;
    let outcome = outcome_slot
        .ok_or_else(|| CommandError::new(ErrorCode::InternalError, "missing sequence outcome"))?;
    Ok(BinaryRenderSequenceReply {
        sequence_digest: outcome.sequence_digest,
        producer_generation: ctx.state.producer_generation,
        cached_count: outcome.cached_count,
        rendered_count: outcome.rendered_count,
        frames: outcome.frames,
    })
}

/// Execute `BKU1` `0x10` `RenderFrame` on the actor thread. When `use_cache` is
/// true and `BAKU_FRAME_STORE` is set, resolves through the persistent
/// `ba-frames` cache so repeated requests return `cached: true` with 0 renders.
pub fn render_frame_binary(
    ctx: &mut CommandContext<'_>,
    req: &BinaryRenderFrameReq,
) -> Result<BinaryRenderFrameReply, CommandError> {
    #[cfg(feature = "farm")]
    let remote_pinned = ctx.state.active_remote_scene(ctx.engine).is_some();
    #[cfg(not(feature = "farm"))]
    let remote_pinned = false;
    if !remote_pinned {
        check_scene_guard(ctx.engine, req.scene.as_deref())?;
    }
    let (engine_name, wireframe) = bin_engine(req.engine)?;
    let device_name = bin_device_str(req.device)?;
    let format = bin_format(req.file_format)?;
    let is_preview = matches!(req.engine, 2 | 3);
    let _wireframe = WireframeGuard::apply(wireframe);
    let _preview_beauty_exr = PreviewBeautyExrGuard::apply(is_preview);
    let _preview_device =
        PreviewDeviceGuard::apply(is_preview.then(|| bin_preview_device(req.device)));
    if !remote_pinned && req.use_cache && ba_frames::Store::from_env().is_some() {
        let cache_dir = || {
            ctx.state
                .scratch_dir
                .join("bin-frame-cache")
                .join(format!("engine-{}", req.engine))
        };
        let out_dir = match &req.path {
            Some(p) => {
                let abs = abs_path(p);
                if abs.is_dir() { abs } else { cache_dir() }
            }
            None => cache_dir(),
        };
        let seq_req = BinaryRenderSequenceReq {
            start: None,
            end: None,
            step: None,
            frames: vec![req.frame],
            width: req.width,
            height: req.height,
            percentage: req.percentage,
            samples: req.samples,
            engine: req.engine,
            device: req.device,
            file_format: req.file_format,
            film_transparent: req.film_transparent,
            camera: req.camera.clone(),
            scene: req.scene.clone(),
            passes: req.passes.clone(),
            output_dir: Some(out_dir.to_string_lossy().into_owned()),
            use_cache: true,
        };
        let seq = render_sequence_binary(ctx, &seq_req)?;
        let entry =
            seq.frames.into_iter().next().ok_or_else(|| {
                CommandError::new(ErrorCode::InternalError, "missing rendered frame")
            })?;
        let mut final_path = PathBuf::from(&entry.path);
        if let Some(ref requested) = req.path {
            let dst = abs_path(requested);
            if !dst.is_dir() && dst != final_path {
                ensure_parent(&dst)?;
                let data = std::fs::read(&final_path)
                    .map_err(|e| io_err(format!("Read cached frame: {e}"), ""))?;
                ba_frames::atomic(&dst, &data)
                    .map_err(|e| io_err(format!("Write frame {}: {e}", dst.display()), ""))?;
                final_path = dst;
            }
        }
        let bytes = std::fs::metadata(&final_path)
            .map_err(|e| io_err(format!("Stat frame {}: {e}", final_path.display()), ""))?
            .len();
        let (w, h) = scale_dims(
            ctx.engine,
            req.width as i32,
            req.height as i32,
            req.percentage as i32,
        );
        return Ok(BinaryRenderFrameReply {
            path: final_path.to_string_lossy().into_owned(),
            frame: req.frame,
            width: w,
            height: h,
            file_format: req.file_format,
            bytes,
            producer_generation: ctx.state.producer_generation,
            cached: entry.cached,
        });
    }
    let mut map = serde_json::Map::new();
    map.insert("frame".into(), json!(req.frame));
    map.insert("engine".into(), Value::String(engine_name.to_owned()));
    map.insert("device".into(), Value::String(device_name.to_owned()));
    map.insert(
        "file_format".into(),
        Value::String(format.as_str().to_owned()),
    );
    map.insert("film_transparent".into(), Value::Bool(req.film_transparent));
    map.insert("attach".into(), Value::String("none".to_owned()));
    if req.width > 0 {
        map.insert("width".into(), json!(req.width));
    }
    if req.height > 0 {
        map.insert("height".into(), json!(req.height));
    }
    if req.percentage > 0 {
        map.insert("percentage".into(), json!(req.percentage));
    }
    if req.samples > 0 {
        map.insert("samples".into(), json!(req.samples));
    }
    if let Some(ref cam) = req.camera {
        map.insert("camera".into(), Value::String(cam.clone()));
    }
    if let Some(ref sc) = req.scene {
        map.insert("scene".into(), Value::String(sc.clone()));
    }
    if !req.passes.is_empty() {
        map.insert(
            "passes".into(),
            Value::Array(req.passes.iter().cloned().map(Value::String).collect()),
        );
    }
    if let Some(ref p) = req.path {
        map.insert("path".into(), Value::String(p.clone()));
    }
    let res = handle_frame(ctx, &Value::Object(map))?;
    let path = res["path"].as_str().unwrap_or_default().to_owned();
    let width = res["width"].as_u64().unwrap_or(0) as u32;
    let height = res["height"].as_u64().unwrap_or(0) as u32;
    let bytes = res["bytes"]
        .as_u64()
        .or_else(|| std::fs::metadata(&path).ok().map(|m| m.len()))
        .unwrap_or(0);
    Ok(BinaryRenderFrameReply {
        path,
        frame: req.frame,
        width,
        height,
        file_format: req.file_format,
        bytes,
        producer_generation: ctx.state.producer_generation,
        cached: false,
    })
}

fn apply_sequence_engine_override(
    eng: &mut NativeEngine,
    params: &Value,
) -> Result<Option<&'static str>, CommandError> {
    let Some(raw) = get_str(params, "engine")? else {
        return Ok(None);
    };
    let canonical = normalize_engine(raw);
    let Some(&matched) = ALLOWED_ENGINES.iter().find(|&&e| e == canonical) else {
        return Err(invalid(
            format!("Unsupported render engine '{raw}'"),
            format!("Use one of: {}.", ALLOWED_ENGINES.join(", ")),
        ));
    };
    if rna_str(eng, "scene.render.engine").as_deref() != Some(matched) {
        eng.rna_set_str("scene.render.engine", matched)
            .map_err(|e| {
                CommandError::new(
                    ErrorCode::BlenderError,
                    format!("Could not set render engine to {matched}: {e}"),
                )
            })?;
    }
    Ok(Some(matched))
}

#[cfg(feature = "farm")]
pub(crate) fn persist_live_sim_sources(ctx: &mut CommandContext<'_>) -> Result<(), CommandError> {
    super::blood::persist_sim_sources(ctx.engine, ctx.state).map_err(|err| {
        CommandError::new(
            ErrorCode::InternalError,
            format!("Could not persist Blood simulation sources: {err}"),
        )
    })?;
    Ok(())
}

fn render_sequence(
    ctx: &mut CommandContext<'_>,
    params: &Value,
    console: &mut render_console::Console,
) -> Result<Value, CommandError> {
    #[cfg(feature = "farm")]
    if ctx.state.active_remote_scene(ctx.engine).is_some() {
        return render_sequence_inner(ctx, params, console, true).map(|(v, _)| v);
    }
    refuse_unplayable_sims(ctx)?;
    let checkpoint = ctx.engine.checkpoint();
    let prev_overlay = ctx
        .state
        .blood_scene
        .as_ref()
        .map(|bs| bs.overlay.save_materialized_state());
    let result = render_sequence_inner(ctx, params, console, true).map(|(v, _)| v);
    let _ = ctx.engine.restore(&checkpoint);
    if let Some(state) = prev_overlay
        && let Some(bs) = ctx.state.blood_scene.as_mut()
    {
        bs.overlay.restore_materialized_state(state);
    }
    result
}

#[cfg(feature = "farm")]
fn frame_rate_remote(
    params: &Value,
    meta_fps: f32,
) -> Result<(i32, f32), CommandError> {
    if let Some(fps) = get_i32(params, "fps")? {
        return Ok((check_range("fps", fps, 1, FPS_MAX)?, 1.0));
    }
    let rate = if meta_fps.is_finite() && meta_fps > 0.0 {
        meta_fps
    } else {
        24.0
    };
    let fps = rate.round().max(1.0) as i32;
    let base = if rate > 0.0 { fps as f32 / rate } else { 1.0 };
    Ok((fps, base))
}

#[cfg(feature = "farm")]
fn reject_remote_passes(params: &Value, pin: &ba_protocol::farm::remote_run::RemoteScenePin) -> Result<bool, CommandError> {
    let parsed = get_passes_param(params)?;
    if parsed.is_some() {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            format!(
                "Pinned remote scene '{}': 'passes' is baked into the sealed remote scene and cannot be overridden here.",
                pin.manifest_hex()
            ),
        )
        .with_hint(
            "Re-run the scene with `ba run ... --cloud-only --passes ...` (or a warm edit `ba run - --session S ... --passes ...`) so the sealed remote scene carries the requested AOV passes.",
        )
        .with_details(json!({"reason": "remote_passes_override"})));
    }
    Ok(true)
}

#[cfg(feature = "farm")]
fn frame_files_remote(
    ctx: &CommandContext<'_>,
    params: &Value,
    pin: &ba_protocol::farm::remote_run::RemoteScenePin,
) -> Result<FrameFiles, CommandError> {
    let frame = get_i32(params, "frame")?.unwrap_or(pin.meta.frame_start);
    check_range("frame", frame, -MAX_FRAME, MAX_FRAME)?;
    crate::handlers::render::farm::validate_remote_frames(pin, &[frame])?;
    let format = crate::handlers::render::farm::remote_file_format(params, pin)?;
    let format = format.as_str().to_owned();
    if !ALLOWED_FORMATS.contains(&format.as_str()) {
        return Err(invalid(
            format!("Unsupported file_format '{format}'"),
            format!("Pass file_format, one of: {}.", ALLOWED_FORMATS.join(", ")),
        ));
    }
    let out = resolve_output(
        get_out_param(params)?,
        "frame",
        frame,
        &format,
        &ctx.state.scratch_dir,
    );
    check_still_path(&out, &format)?;
    let reference = get_str(params, "reference")?.map(abs_path);
    if let Some(path) = &reference {
        if out
            .ancestors()
            .any(|dir| dir.ends_with("..") && !dir.is_dir())
        {
            return Err(invalid(
                "Cannot check the reference through an unresolved '..' in the output path.",
                "Use a direct path to a different output file.",
            ));
        }
        let missing = |error: String| {
            CommandError::new(ErrorCode::NotFound, format!("reference: {error}"))
                .with_hint("Pass the path of a PNG or JPEG image to compare the render with.")
        };
        if path == &out
            || (out
                .try_exists()
                .map_err(|e| io_err(e.to_string(), "Check the output path."))?
                && ba_supervisor::liveness::locked_at(
                    &std::fs::File::open(path)
                        .map_err(|e| missing(format!("{}: {e}", path.display())))?,
                    &out,
                ))
        {
            return Err(invalid(
                "The render output would overwrite its reference image.",
                "Choose a different output path.",
            ));
        }
        ba_imaging::image_dimensions(path).map_err(missing)?;
    }
    Ok(FrameFiles {
        frame,
        format,
        out,
        reference,
    })
}

#[cfg(feature = "farm")]
fn render_sequence_remote(
    ctx: &mut CommandContext<'_>,
    params: &Value,
    _console: &mut render_console::Console,
    pin: ba_protocol::farm::remote_run::RemoteScenePin,
) -> Result<(Value, SequenceOutcome), CommandError> {
    let started = Instant::now();
    let format = farm::remote_file_format(params, &pin)?;
    let _film_transparent = farm::remote_film_transparent(params, &pin)?;
    let _ = reject_remote_passes(params, &pin)?;
    if format.is_exr() && get_str(params, "encode_mp4")?.is_some_and(|s| !s.is_empty()) {
        return Err(invalid(
            "'encode_mp4' requires file_format PNG",
            "Omit encode_mp4 when rendering OPEN_EXR or OPEN_EXR_MULTILAYER plates.",
        ));
    }
    if let Some(cam) = get_str(params, "camera")? {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            format!(
                "Camera override '{cam}' is not supported for a pinned remote scene; the sealed scene renders through its own camera."
            ),
        )
        .with_hint("Set scene.camera in `ba run ... --cloud-only` before sealing the remote scene."));
    }
    let (frames, step) =
        resolved_sequence_frames(pin.meta.frame_start, pin.meta.frame_end, params)?;
    farm::validate_remote_frames(&pin, &frames)?;
    let out_dir_raw = get_str(params, "out_dir")?.unwrap_or("");
    if out_dir_raw.is_empty() {
        return Err(invalid(
            "'out_dir' is required for render.sequence",
            "Pass e.g. {\"out_dir\": \"/tmp/shot\"} to receive frame_####.png files.",
        ));
    }
    let out_dir = abs_path(out_dir_raw);
    let audio = match get_str(params, "audio")? {
        None => None,
        Some(_) if get_str(params, "encode_mp4")?.is_none_or(str::is_empty) => {
            return Err(invalid(
                "'audio' is muxed into the encode_mp4 video, which is not requested",
                "Pass encode_mp4 too, e.g. {\"encode_mp4\": \"shot.mp4\", \"audio\": \"music.wav\"}.",
            ));
        }
        Some(raw) => {
            let path = abs_path(raw);
            if !path.is_file() {
                return Err(CommandError::new(
                    ErrorCode::NotFound,
                    format!("Audio file not found: {}", path.display()),
                )
                .with_hint("Pass an existing audio file (WAV, FLAC, MP3, AAC, ...)."));
            }
            Some(path)
        }
    };
    std::fs::create_dir_all(&out_dir).map_err(|e| {
        io_err(
            format!(
                "Could not create output directory {}: {}",
                out_dir.display(),
                e
            ),
            "Check that the path is writable.",
        )
    })?;
    reject_chunk_size_param(params)?;
    let chunk_size = auto_sequence_chunk_size(frames.len());
    let mut warnings: Vec<String> = pin.meta.warnings.clone();
    let width_param = get_i32(params, "width")?.unwrap_or(0);
    let height_param = get_i32(params, "height")?.unwrap_or(0);
    let percentage_param = get_i32(params, "percentage")?.unwrap_or(0);
    let samples_param = get_i32(params, "samples")?.unwrap_or(0);
    if width_param != 0 {
        check_range("width", width_param, RES_MIN, RES_MAX)?;
    }
    if height_param != 0 {
        check_range("height", height_param, RES_MIN, RES_MAX)?;
    }
    if percentage_param != 0 {
        check_range("percentage", percentage_param, 1, PERCENTAGE_MAX)?;
    }
    if samples_param != 0 {
        check_range("samples", samples_param, 1, SAMPLES_MAX)?;
    }
    let resolution = [
        if width_param != 0 {
            width_param
        } else {
            i32::try_from(pin.meta.width).unwrap_or(1920)
        },
        if height_param != 0 {
            height_param
        } else {
            i32::try_from(pin.meta.height).unwrap_or(1080)
        },
        if percentage_param != 0 {
            percentage_param
        } else {
            i32::try_from(pin.meta.percentage).unwrap_or(100)
        },
    ];
    let effective_samples = Some(if samples_param != 0 {
        samples_param
    } else {
        i32::try_from(pin.meta.samples).unwrap_or(1).max(1)
    });
    let engine_name = pin.meta.engine.clone();
    let device = pin.meta.device.backend().to_owned();
    let scale = |v: i32| (i64::from(v) * i64::from(resolution[2]) / 100).max(1) as u32;
    let size = Some([scale(resolution[0]), scale(resolution[1])]);
    let mut farm_report = farm::Report::default();
    let calibration = match get_str(params, "farm_calibration")?.unwrap_or("default") {
        "default" => ba_protocol::farm::Calibration::Default,
        "strict" => ba_protocol::farm::Calibration::Strict,
        "off" => ba_protocol::farm::Calibration::Off,
        _ => {
            return Err(invalid(
                "Unknown farm calibration",
                "Choose default, strict or off.",
            ));
        }
    };
    let worker = get_str(params, "worker")?;
    let (ext_sources, bake_actors) = farm::parse_ext_options(params)?;
    let wait_for_worker = !get_bool(params, "no_wait")?.unwrap_or(false);
    let mut farm = farm::prepare_sequence(
        ctx,
        &frames,
        resolution,
        effective_samples,
        audio.as_deref(),
        worker,
        wait_for_worker,
        &ext_sources,
        bake_actors,
        &mut farm_report,
    )?
    .ok_or_else(|| farm::remote_only_local_error(&ctx.state.session_id, &pin))?;

    farm.set_live_out_dir(&out_dir);
    farm.dispatch(
        ctx.engine,
        frames.clone(),
        chunk_size,
        calibration,
        &mut farm_report,
    )?;
    let source = farm.directory().to_path_buf();
    let mut chunks = Vec::new();
    let mut chunk_intervals = Vec::new();
    let mut total_frames = 0i32;
    let span = ProgressSpan::of(frames.len() as i32);
    let mut render = |run: &[i32], stage: &Path| -> anyhow::Result<ba_frames::Provenance> {
        if super::jobs::is_cancelled() {
            return Err(cancelled_render().into());
        }
        if let Some(intervals) = farm.supply(run, stage)? {
            chunks.push(json!({
                "frame_start": run[0], "frame_end": run[run.len()-1],
                "frame_count": run.len(), "elapsed_ms": round2(intervals.iter().sum()),
                "first_frame_ms": intervals.first().map(|v| round2(*v)),
            }));
            chunk_intervals.push(intervals);
            span.advance(run.len() as i32);
            total_frames += run.len() as i32;
            return Ok(farm.provenance);
        }
        Err(CommandError::new(
            ErrorCode::InternalError,
            "Pinned remote scene produced no frames",
        )
        .into())
    };
    let progress = |event: ba_frames::Event<'_>| -> anyhow::Result<()> {
        use super::jobs;
        use ba_frames::Event;
        match event {
            Event::Hit(_) => {}
            Event::Pending(missing) => {
                if let Some(job) = jobs::current_scope() {
                    job.pending_frames(missing);
                }
            }
            Event::Rendered => super::gpu::release_slot(),
            Event::Verified(_) => jobs::stage("stats"),
        }
        if jobs::is_cancelled() {
            return Err(cancelled_render().into());
        }
        Ok(())
    };
    let stats = ba_frames::render_once_with_format(
        &source,
        size,
        format,
        &frames,
        step,
        chunk_size,
        |run, stage| render(run, stage).map(|_| ()),
        progress,
    )
    .map_err(sequence_error)?;
    drop(span);
    super::gpu::release_slot();
    let first_render_in_session = false;
    let (first_frame_ms, steady_frame_ms, warmup_ms) = timing_fields(frame_timing(&chunk_intervals));
    let frame_rows: Vec<_> = frames
        .iter()
        .zip(stats)
        .map(|(&frame, s)| {
            json!({
                "frame":frame, "path":ba_frames::path_for(&out_dir,frame,format).to_string_lossy(),
                "mean_luma":s.mean_luma, "clipped_pct":s.clipped_pct, "is_blank":s.is_blank,
            })
        })
        .collect();
    let video_path = match get_str(params, "encode_mp4")? {
        None => Value::Null,
        Some(raw) => {
            if raw.is_empty() {
                Value::Null
            } else {
                let requested = PathBuf::from(raw);
                let video = if requested.is_absolute() {
                    requested
                } else {
                    out_dir.join(requested)
                };
                crate::phases::start();
                let rate = frame_rate_remote(params, pin.meta.fps)?;
                let size = [
                    resolution[0] * resolution[2] / 100,
                    resolution[1] * resolution[2] / 100,
                ];
                ensure_parent(&video)?;
                let target = source.join("video.mp4");
                super::jobs::stage(ENCODE_STAGE);
                let encoded = encode_mp4(
                    &source,
                    &frames,
                    size,
                    rate,
                    farm.audio.as_deref(),
                    &target,
                );
                super::jobs::stage(ENCODED_STAGE);
                encoded?;
                json!(video.to_string_lossy())
            }
        }
    };
    let device_used = if let Some(worker) = &farm.worker {
        worker.device.backend().to_owned()
    } else if farm.mixed {
        "MIXED".to_owned()
    } else if let Some(remote) = farm.remote_device {
        remote.backend().to_owned()
    } else {
        device
    };
    warnings.extend(farm_report.warnings);
    if let Some(detail) = farm.publish(&frames, &out_dir, video_path.as_str())?
        && detail["reason"] == "worker_render_failed"
    {
        farm_report.ineligibility = Some(detail);
    }
    let mut result = json!({
        "out_dir": out_dir.to_string_lossy(),
        "frames_rendered": total_frames,
        "frame_count": frames.len(),
        "frames": frame_rows,
        "chunks": chunks,
        "chunk_size": chunk_size,
        "engine": engine_name,
        "samples": effective_samples,
        "resolution": resolution,
        "device": device_used,
        "first_frame_ms": first_frame_ms,
        "steady_frame_ms": steady_frame_ms,
        "warmup_ms": warmup_ms,
        "first_render_in_session": first_render_in_session,
        "elapsed_ms": ms_since(started),
        "video_path": video_path,
        "warnings": warnings,
    });
    if format.is_exr() {
        result["file_format"] = json!(format.as_str());
    }
    result["frame_reuse"] = json!({"enabled": false, "reason": "remote_pinned_scene"});
    if let Some(reason) = farm_report.ineligibility {
        result["farm_ineligibility"] = reason;
    }
    let outcome_frames: Vec<BinaryRenderedFrame> = frames
        .iter()
        .map(|&f| BinaryRenderedFrame {
            frame: f,
            path: ba_frames::path_for(&out_dir, f, format)
                .to_string_lossy()
                .into_owned(),
            cached: false,
        })
        .collect();
    Ok((
        result,
        SequenceOutcome {
            sequence_digest: pin.manifest_hex(),
            cached_count: 0,
            rendered_count: total_frames.max(0) as u32,
            frames: outcome_frames,
        },
    ))
}

#[cfg(feature = "farm")]
fn handle_frame_remote_pinned(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let started = Instant::now();
    let pin = ctx
        .state
        .active_remote_scene(ctx.engine)
        .cloned()
        .ok_or_else(|| {
            CommandError::new(
                ErrorCode::InvalidState,
                "The session no longer holds a pinned remote scene",
            )
        })?;
    let preset = get_str(params, "preset")?.unwrap_or("scene");
    if preset != "scene" {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            format!("Pinned remote scene does not support preview preset '{preset}'"),
        )
        .with_hint("Render with preset scene (the default), or re-run with --pull-scene for local previews."));
    }
    if let Some(simplify) = get_i32(params, "simplify_subdiv")? {
        check_range("simplify_subdiv", simplify, -1, 12)?;
    }
    if let Some(raw_engine) = get_str(params, "engine")? {
        let canonical = normalize_engine(raw_engine);
        let Some(&matched) = ALLOWED_ENGINES.iter().find(|&&e| e == canonical) else {
            return Err(invalid(
                format!("Unsupported render engine '{raw_engine}'"),
                format!("Use one of: {}.", ALLOWED_ENGINES.join(", ")),
            ));
        };
        if matched != pin.meta.engine {
            return Err(CommandError::new(
                ErrorCode::InvalidState,
                format!(
                    "Pinned remote scene was sealed with engine {}, not '{raw_engine}': engine is baked into the sealed remote scene.",
                    pin.meta.engine
                ),
            )
            .with_hint("Re-run `ba run ... --cloud-only --engine <ENGINE>` to re-seal the remote scene, or omit --engine."));
        }
    }
    let default_samples = i32::try_from(pin.meta.samples).unwrap_or(1).max(1);
    let samples = match get_i32(params, "samples")? {
        Some(n) if n != 0 => {
            check_range("samples", n, 1, SAMPLES_MAX)?;
            n
        }
        _ => default_samples,
    };
    let width = get_i32(params, "width")?
        .unwrap_or_else(|| i32::try_from(pin.meta.width).unwrap_or(1920));
    let height = get_i32(params, "height")?
        .unwrap_or_else(|| i32::try_from(pin.meta.height).unwrap_or(1080));
    check_range("width", width, RES_MIN, RES_MAX)?;
    check_range("height", height, RES_MIN, RES_MAX)?;
    let percentage = get_i32(params, "percentage")?
        .unwrap_or_else(|| i32::try_from(pin.meta.percentage).unwrap_or(100));
    check_range("percentage", percentage, 1, PERCENTAGE_MAX)?;
    let _ = farm::remote_film_transparent(params, &pin)?;
    let _ = reject_remote_passes(params, &pin)?;
    let FrameFiles {
        frame,
        format,
        out,
        reference,
    } = frame_files_remote(ctx, params, &pin)?;
    if !matches!(
        format.as_str(),
        "PNG" | "OPEN_EXR" | "OPEN_EXR_MULTILAYER"
    ) {
        return Err(invalid(
            format!("Farm rendering supports PNG, OPEN_EXR and OPEN_EXR_MULTILAYER, not {format}"),
            "Re-seal the remote scene with PNG, OPEN_EXR or OPEN_EXR_MULTILAYER output.",
        ));
    }
    let worker = get_str(params, "worker")?;
    let use_farm = get_bool(params, "farm")?.unwrap_or(false);
    let skip_home = crate::render_plan::skip_home();
    if worker.is_some_and(ba_protocol::farm::is_home) {
        return Err(farm::remote_only_local_error(&ctx.state.session_id, &pin));
    }
    if worker.is_none() && !skip_home && !use_farm && !ctx.config.farm {
        return Err(farm::remote_only_local_error(&ctx.state.session_id, &pin));
    }
    let calibration = match get_str(params, "farm_calibration")?.unwrap_or("default") {
        "default" => ba_protocol::farm::Calibration::Default,
        "strict" => ba_protocol::farm::Calibration::Strict,
        "off" => ba_protocol::farm::Calibration::Off,
        _ => {
            return Err(invalid(
                "Unknown farm calibration",
                "Choose default, strict or off.",
            ));
        }
    };
    let (ext_sources, bake_actors) = farm::parse_ext_options(params)?;
    let wait_for_worker = !get_bool(params, "no_wait")?.unwrap_or(false);
    let _publication = crate::render_plan::PublicationScope::new();
    let mut farm_report = farm::Report::default();
    let attach = get_str(params, "attach")?.unwrap_or("full");
    let mut dirs = crate::file_rollback::CreatedDirs::default();
    if let Some(parent) = out.parent() {
        dirs.create(parent).map_err(|error| {
            io_err(
                format!(
                    "Could not create output directory {}: {error}",
                    parent.display()
                ),
                "Check that the path is writable and the disk has space.",
            )
        })?;
    }
    let temp = TempFile(unique_path(
        out.parent().unwrap_or(Path::new(".")),
        ".baku-render",
    ));
    let farm_outcome = farm::run_frame(
        ctx,
        frame,
        [width, height, percentage],
        Some(samples),
        worker,
        use_farm,
        wait_for_worker,
        calibration,
        &ext_sources,
        bake_actors,
        &temp.0,
        &mut farm_report,
    )?;
    let Some(farm_res) = farm_outcome else {
        return Err(farm::remote_only_local_error(&ctx.state.session_id, &pin));
    };
    super::gpu::release_slot();
    let (image, bytes) = if matches!(format.as_str(), "OPEN_EXR" | "OPEN_EXR_MULTILAYER") {
        let decoded = ba_imaging::read_exr_rgba_from_file(&temp.0, None)
            .map_err(|e| io_err(format!("Could not read the farm EXR: {e}"), ""))?;
        let rgba = decoded.to_srgb8_rgba();
        let (w, h) = (rgba.width(), rgba.height());
        let len = std::fs::metadata(&temp.0)
            .map_err(|e| io_err(format!("Could not stat {}: {e}", out.display()), ""))?
            .len();
        (
            RgbaImage {
                width: w,
                height: h,
                data: rgba.into_raw(),
            },
            len,
        )
    } else {
        let png = std::fs::read(&temp.0)
            .map_err(|e| io_err(format!("Could not read the farm render {}: {e}", out.display()), ""))?;
        let (w, h, data) = ba_imaging::decode_rgba8(&png)
            .map_err(|e| io_err(format!("Could not decode the farm PNG: {e}"), ""))?;
        let len = png.len() as u64;
        (
            RgbaImage {
                width: w,
                height: h,
                data,
            },
            len,
        )
    };
    let mut channels = match pin.meta.color_mode.as_str() {
        "BW" => ba_imaging::PngChannels::Grey,
        "RGBA" => ba_imaging::PngChannels::Rgba,
        _ => ba_imaging::PngChannels::Rgb,
    };
    if matches!(format.as_str(), "OPEN_EXR" | "OPEN_EXR_MULTILAYER")
        && channels == ba_imaging::PngChannels::Grey
    {
        channels = ba_imaging::PngChannels::Rgb;
    }
    let alpha = channels == ba_imaging::PngChannels::Rgba;
    let stats = image.stats_json(channels)?;
    let compared = reference
        .as_deref()
        .map(|path| {
            ba_imaging::align::compare_with_reference(
                image.width,
                image.height,
                &image.data,
                alpha,
                path,
                attach == "full",
            )
            .map_err(|e| {
                CommandError::new(ErrorCode::ValidationError, format!("reference: {e}"))
                    .with_hint("Pass a PNG or JPEG image.")
            })
        })
        .transpose()?;
    let edge = if attach == "small" {
        512
    } else {
        ba_imaging::MODEL_IMAGE_MAX_EDGE
    };
    let picture = if attach == "none" {
        None
    } else if let Some(composite) = compared.as_ref().and_then(|r| r.composite.as_ref()) {
        Some(write_preview(
            ctx,
            &out,
            ba_imaging::model_image_rgb8(composite),
        )?)
    } else {
        let model_img = ba_imaging::model_image_rgba8_capped(
            image.width,
            image.height,
            &image.data,
            alpha,
            edge,
        );
        Some(write_preview(ctx, &out, model_img)?)
    };
    let device_used = farm_res
        .device
        .unwrap_or_else(|| pin.meta.device.backend().to_owned());
    let mut warnings: Vec<String> = pin.meta.warnings.clone();
    warnings.extend(farm_report.warnings);
    if let Some(warn) = all_black_warning_from_stats(&stats) {
        warnings.push(warn.to_owned());
    }
    let mut result = json!({
        "path": out.to_string_lossy(),
        "frame": frame,
        "width": image.width,
        "height": image.height,
        "bytes": bytes,
        "render_ms": round2(farm_res.render_ms),
        "first_render_in_session": false,
        "elapsed_ms": ms_since(started),
        "file_format": format,
        "preset": preset,
        "engine": pin.meta.engine.clone(),
        "device": device_used,
        "camera": Value::Null,
        "camera_source": Value::Null,
        "stats": stats,
        "warnings": warnings,
        "samples": samples,
    });
    if let Some(compared) = compared {
        result["reference"] = reference_json(&compared);
    }
    if let Some(picture) = picture {
        result["preview"] = picture;
    }
    if super::jobs::is_cancelled() {
        return Err(cancelled_render());
    }
    ba_protocol::platform::replace_file(&temp.0, &out).map_err(|e| {
        io_err(
            format!(
                "Could not publish the rendered {format} to {}: {e}",
                out.display()
            ),
            "Check that the output directory is writable and has free space.",
        )
    })?;
    dirs.commit();
    let _ = crate::render_plan::published()?;
    Ok(result)
}

#[cfg(feature = "farm")]
fn preflight_farm_sequence_remote_pinned(
    ctx: &mut CommandContext<'_>,
    params: &Value,
    require_gpu: bool,
    cloud_only: bool,
    extra_targets: &[String],
    pin: &ba_protocol::farm::remote_run::RemoteScenePin,
) -> Result<Value, CommandError> {
    let (frames, _step) =
        resolved_sequence_frames(pin.meta.frame_start, pin.meta.frame_end, params)?;
    farm::validate_remote_frames(pin, &frames)?;
    let out_dir_raw = get_str(params, "out_dir")?.unwrap_or("");
    if out_dir_raw.is_empty() {
        return Err(invalid(
            "'out_dir' is required for render.sequence",
            "Pass e.g. {\"out_dir\": \"/tmp/shot\"} to receive frame_####.png files.",
        ));
    }
    let out_dir = abs_path(out_dir_raw);
    if out_dir.exists() && !out_dir.is_dir() {
        return Err(invalid(
            format!("'out_dir' is not a directory: {}", out_dir.display()),
            "Pass a directory path for out_dir.",
        ));
    }
    match get_str(params, "audio")? {
        None => {}
        Some(_) if get_str(params, "encode_mp4")?.is_none_or(str::is_empty) => {
            return Err(invalid(
                "'audio' is muxed into the encode_mp4 video, which is not requested",
                "Pass encode_mp4 too, e.g. {\"encode_mp4\": \"shot.mp4\", \"audio\": \"music.wav\"}.",
            ));
        }
        Some(raw) => {
            let path = abs_path(raw);
            if !path.is_file() {
                return Err(CommandError::new(
                    ErrorCode::NotFound,
                    format!("Audio file not found: {}", path.display()),
                )
                .with_hint("Pass an existing audio file (WAV, FLAC, MP3, AAC, ...)."));
            }
        }
    }
    reject_chunk_size_param(params)?;
    let _ = farm::remote_file_format(params, pin)?;
    let _ = farm::remote_film_transparent(params, pin)?;
    let _ = reject_remote_passes(params, pin)?;
    let width = get_i32(params, "width")?.unwrap_or(0);
    let height = get_i32(params, "height")?.unwrap_or(0);
    let percentage = get_i32(params, "percentage")?.unwrap_or(0);
    let samples = get_i32(params, "samples")?.unwrap_or(0);
    if width != 0 {
        check_range("width", width, RES_MIN, RES_MAX)?;
    }
    if height != 0 {
        check_range("height", height, RES_MIN, RES_MAX)?;
    }
    if percentage != 0 {
        check_range("percentage", percentage, 1, PERCENTAGE_MAX)?;
    }
    if samples != 0 {
        check_range("samples", samples, 1, SAMPLES_MAX)?;
    }
    let resolution = [
        if width != 0 {
            width
        } else {
            i32::try_from(pin.meta.width).unwrap_or(1920)
        },
        if height != 0 {
            height
        } else {
            i32::try_from(pin.meta.height).unwrap_or(1080)
        },
        if percentage != 0 {
            percentage
        } else {
            i32::try_from(pin.meta.percentage).unwrap_or(100)
        },
    ];
    let effective_samples = Some(if samples != 0 {
        samples
    } else {
        i32::try_from(pin.meta.samples).unwrap_or(1).max(1)
    });
    let (ext_sources, bake_actors) = farm::parse_ext_options(params)?;
    let (warnings, local_device, dims, recipe_samples) = farm::preflight_sequence(
        ctx,
        &frames,
        resolution,
        effective_samples,
        require_gpu,
        cloud_only,
        None,
        &ext_sources,
        bake_actors,
        extra_targets,
    )?;
    let overwrite = get_bool(params, "overwrite")?.unwrap_or(true);
    let pending_frames = if overwrite || !out_dir.is_dir() {
        frames.len()
    } else {
        frames
            .iter()
            .filter(|&&f| !frame_png_path(&out_dir, f).is_file())
            .count()
    };
    let estimated_local_render_s =
        estimate_local_render_seconds(pending_frames, dims, recipe_samples, local_device);
    Ok(json!({
        "eligible": true,
        "warnings": warnings,
        "estimated_scene_bytes": 0u64,
        "frame_count": pending_frames,
        "local_device": local_device.backend(),
        "estimated_local_render_s": (estimated_local_render_s * 1000.0).round() / 1000.0,
    }))
}
fn render_sequence_inner(
    ctx: &mut CommandContext<'_>,
    params: &Value,
    console: &mut render_console::Console,
    use_cache: bool,
) -> Result<(Value, SequenceOutcome), CommandError> {
    let started = Instant::now();
    #[cfg(feature = "farm")]
    let _publication = crate::render_plan::PublicationScope::new();
    #[cfg(feature = "farm")]
    if let Some(pin) = ctx.state.active_remote_scene(ctx.engine).cloned() {
        return render_sequence_remote(ctx, params, console, pin);
    }

    check_scene_guard(ctx.engine, get_str(params, "scene")?)?;
    let format = parse_sequence_format(params)?;
    let parsed_passes = get_passes_param(params)?;
    if parsed_passes.is_some() && !format.is_exr() {
        return Err(invalid(
            "'passes' requires file_format OPEN_EXR or OPEN_EXR_MULTILAYER",
            "Pass file_format: \"OPEN_EXR_MULTILAYER\" or omit 'passes'.",
        ));
    }
    if format.is_exr() && get_str(params, "encode_mp4")?.is_some_and(|s| !s.is_empty()) {
        return Err(invalid(
            "'encode_mp4' requires file_format PNG",
            "Omit encode_mp4 when rendering OPEN_EXR or OPEN_EXR_MULTILAYER plates.",
        ));
    }
    let requested_camera = get_str(params, "camera")?.map(str::to_owned);
    if let Some(ref cam) = requested_camera {
        let hint = "Pass a camera object in 'camera' (scene.inspect lists objects), or omit it to render through the scene camera.";
        match object_type(ctx.engine, cam) {
            Some("CAMERA") => {}
            Some(kind) => {
                return Err(invalid(
                    format!("Object '{cam}' is a {kind}, not a camera"),
                    hint,
                ));
            }
            None => {
                return Err(CommandError::new(
                    ErrorCode::NotFound,
                    format!("Camera '{cam}' not found"),
                )
                .with_hint(hint)
                .with_details(json!({"camera": cam})));
            }
        }
    }
    let film_transparent_opt = get_bool(params, "film_transparent")?;
    let canonical_passes: Vec<String> = parsed_passes
        .as_ref()
        .map(|(c, _)| c.clone())
        .unwrap_or_default();
    let explicit_aovs = parsed_passes.as_ref().map(|(_, e)| e.as_slice());

    let (frames, step) = sequence_frames(ctx.engine, params)?;

    let out_dir_raw = get_str(params, "out_dir")?.unwrap_or("");
    if out_dir_raw.is_empty() {
        return Err(invalid(
            "'out_dir' is required for render.sequence",
            "Pass e.g. {\"out_dir\": \"/tmp/shot\"} to receive frame_####.png files.",
        ));
    }
    let out_dir = abs_path(out_dir_raw);
    // Checked before rendering: audio is muxed into encode_mp4's video.
    let audio = match get_str(params, "audio")? {
        None => None,
        Some(_) if get_str(params, "encode_mp4")?.is_none_or(str::is_empty) => {
            return Err(invalid(
                "'audio' is muxed into the encode_mp4 video, which is not requested",
                "Pass encode_mp4 too, e.g. {\"encode_mp4\": \"shot.mp4\", \"audio\": \"music.wav\"}.",
            ));
        }
        Some(raw) => {
            let path = abs_path(raw);
            if !path.is_file() {
                return Err(CommandError::new(
                    ErrorCode::NotFound,
                    format!("Audio file not found: {}", path.display()),
                )
                .with_hint("Pass an existing audio file (WAV, FLAC, MP3, AAC, ...)."));
            }
            Some(path)
        }
    };
    std::fs::create_dir_all(&out_dir).map_err(|e| {
        io_err(
            format!(
                "Could not create output directory {}: {}",
                out_dir.display(),
                e
            ),
            "Check that the path is writable.",
        )
    })?;

    reject_chunk_size_param(params)?;
    let chunk_size = auto_sequence_chunk_size(frames.len());
    let mut warnings: Vec<String> = Vec::new();

    let width = get_i32(params, "width")?.unwrap_or(0);
    let height = get_i32(params, "height")?.unwrap_or(0);
    let percentage = get_i32(params, "percentage")?.unwrap_or(0);
    let samples = get_i32(params, "samples")?.unwrap_or(0);
    if width != 0 {
        check_range("width", width, RES_MIN, RES_MAX)?;
    }
    if height != 0 {
        check_range("height", height, RES_MIN, RES_MAX)?;
    }
    if percentage != 0 {
        check_range("percentage", percentage, 1, PERCENTAGE_MAX)?;
    }
    if samples != 0 {
        check_range("samples", samples, 1, SAMPLES_MAX)?;
    }
    // Sequences default to the scene's own engine and Simplify; engine, samples and size may be overridden.
    let _engine_override = apply_sequence_engine_override(ctx.engine, params)?;
    ensure_live_sim_frames(ctx, &frames)?;
    #[cfg(feature = "farm")]
    persist_live_sim_sources(ctx)?;
    ensure_cycles_default_device(ctx, None)?;
    // Held until the call ends: every chunk, and every worker's slice, renders on the
    // requested device (the result's device says which).
    LAST_PREVIEW_BACKEND.set(None);
    let device_guard = DeviceOverride::apply(ctx, params, None, "the scene's engine")?;
    let _denoise_param = DenoiseParamGuard::apply(get_bool(params, "denoise")?);
    let _bloom = bloom::Bloom::apply(params)?;
    let _compositor = CpuCompositor::apply(ctx.engine, None)?;

    let engine_name = rna_str(ctx.engine, "scene.render.engine").unwrap_or_default();
    let or_scene = |value: i32, path: &str, default: i32| {
        if value != 0 {
            value
        } else {
            rna_i32(ctx.engine, path).unwrap_or(default)
        }
    };
    let resolution = [
        or_scene(width, "scene.render.resolution_x", 1920),
        or_scene(height, "scene.render.resolution_y", 1080),
        or_scene(percentage, "scene.render.resolution_percentage", 100),
    ];
    let effective_samples = match engine_name.as_str() {
        "CYCLES" => Some(or_scene(samples, "scene.cycles.samples", 0)),
        "BLENDER_EEVEE" => Some(or_scene(samples, "scene.eevee.taa_render_samples", 0)),
        _ => None,
    };
    let (device, cpu_warning) =
        render_device_report(ctx.engine, &engine_name, params["device"].as_str());
    warnings.extend(cpu_warning.iter().cloned());
    extend_engine_warnings(ctx.engine, &mut warnings);
    let scale = |v: i32| (i64::from(v) * i64::from(resolution[2]) / 100).max(1) as u32;
    let crop = rna_bool(ctx.engine, "scene.render.use_border") == Some(true)
        && rna_bool(ctx.engine, "scene.render.use_crop_to_border") == Some(true);
    let size = (!crop).then(|| [scale(resolution[0]), scale(resolution[1])]);
    #[cfg(feature = "farm")]
    let mut farm_report = farm::Report::default();
    #[cfg(feature = "farm")]
    let calibration = match get_str(params, "farm_calibration")?.unwrap_or("default") {
        "default" => ba_protocol::farm::Calibration::Default,
        "strict" => ba_protocol::farm::Calibration::Strict,
        "off" => ba_protocol::farm::Calibration::Off,
        _ => {
            return Err(invalid(
                "Unknown farm calibration",
                "Choose default, strict or off.",
            ));
        }
    };
    let worker = get_str(params, "worker")?;
    #[cfg(not(feature = "farm"))]
    if worker.is_some_and(|w| !w.eq_ignore_ascii_case("local") && !w.eq_ignore_ascii_case("home")) {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            "Farm unavailable. Available workers: home",
        )
        .with_details(json!({"reason":"farm_unavailable","available_workers":["home"]})));
    }
    // Discover local fluid caches and compute a sealed binary manifest digest
    // when every track has a validated on-disk manifest (before applying
    // temporary render overrides so the SessionState digest cache stays warm).
    #[cfg(feature = "farm")]
    let local_fluids_probe = if !ctx.config.farm && worker.is_none() {
        crate::render_export::fluids::Local::discover(ctx.engine).map_err(|e| {
            invalid(
                format!("Baku Fluid playback: {e:#}"),
                "Check the saved scene and its relative sequence directory.",
            )
        })?
    } else {
        None
    };
    // Apply temporary overrides to the scene before sealing for the farm; for
    // purely local runs, freeze first so repeated calls hit DigestCache.
    #[cfg(feature = "farm")]
    let remote_worker = worker.is_some_and(|w| !ba_protocol::farm::is_home(w));
    #[cfg(feature = "farm")]
    let seq_skip_home =
        !worker.is_some_and(ba_protocol::farm::is_home) && crate::render_plan::skip_home();
    #[cfg(feature = "farm")]
    let wants_farm = ctx.config.farm || worker.is_some() || seq_skip_home;
    #[cfg(not(feature = "farm"))]
    let wants_farm = false;
    let mut pre_camera_guard: Option<CameraOverride> = None;
    let mut pre_film_guard: Option<FilmOverride> = None;
    if wants_farm {
        if rna_str(ctx.engine, "scene.render.image_settings.file_format").as_deref()
            != Some(format.as_str())
        {
            set_format(ctx.engine, format.as_str())?;
        }
        if !canonical_passes.is_empty() {
            set_scene_exr_passes_override(ctx.engine, &canonical_passes)?;
        }
        pre_camera_guard = CameraOverride::apply(ctx.engine, params)?;
        pre_film_guard = Some(FilmOverride::apply(ctx.engine, params)?);
    }
    #[cfg(feature = "farm")]
    let (ext_sources, bake_actors) = farm::parse_ext_options(params)?;
    #[cfg(feature = "farm")]
    let wait_for_worker = !get_bool(params, "no_wait")?.unwrap_or(false);
    #[cfg(feature = "farm")]
    if ba_core::dom::frame_data::has_bindings(ctx.engine.document()) {
        let _ = ba_ffi::actor::record_scene_extensions(ctx.engine);
    }
    #[cfg(feature = "farm")]
    let mut farm = farm::prepare_sequence(
        ctx,
        &frames,
        resolution,
        effective_samples,
        audio.as_deref(),
        worker,
        wait_for_worker,
        &ext_sources,
        bake_actors,
        &mut farm_report,
    )?;
    #[cfg(feature = "farm")]
    let local_fluids = if farm.is_none() {
        if local_fluids_probe.is_some() {
            local_fluids_probe
        } else {
            crate::render_export::fluids::Local::discover(ctx.engine).map_err(|e| {
                invalid(
                    format!("Baku Fluid playback: {e:#}"),
                    "Check the saved scene and its relative sequence directory.",
                )
            })?
        }
    } else {
        None
    };
    #[cfg(feature = "farm")]
    let external = local_fluids.is_some()
        || farm.as_ref().is_some_and(|f| match &f.scene {
            farm::SequenceScene::Local(bundle) => bundle.external(),
            farm::SequenceScene::Remote(pin) => pin.meta.has_sim_bundle,
        });
    #[cfg(not(feature = "farm"))]
    let external = false;
    #[cfg(feature = "farm")]
    let sim_manifest = if farm.is_none() {
        local_fluids.as_ref().and_then(|lf| lf.manifest_digest())
    } else {
        None
    };
    #[cfg(not(feature = "farm"))]
    let sim_manifest: Option<[u8; 32]> = None;
    let unsealed_external = external && sim_manifest.is_none();
    // The local writer binds one sample at a time, while the broker
    // projects the exact set of samples needed by each physical lease.
    #[cfg(feature = "farm")]
    let farm_chunk_size = chunk_size;
    // Local external fluid playback binds one sample at a time; cloud-only /
    // remote-seeded farm runs never render locally and project delta sim-slices
    // adaptively across multi-frame leases.
    #[cfg(feature = "farm")]
    let remote_only_farm = seq_skip_home
        || farm
            .as_ref()
            .is_some_and(|f| matches!(&f.scene, farm::SequenceScene::Remote(_)));
    #[cfg(feature = "farm")]
    let chunk_size = if external && !remote_only_farm {
        1
    } else {
        chunk_size
    };
    #[cfg(not(feature = "farm"))]
    let chunk_size = if external { 1 } else { chunk_size };
    #[cfg(feature = "farm")]
    let sealed = farm.as_ref().and_then(|f| match &f.scene {
        farm::SequenceScene::Local(bundle) => Some(bundle.blend()),
        farm::SequenceScene::Remote(_) => None,
    });
    #[cfg(not(feature = "farm"))]
    let sealed = None;
    // An explicit lane promises newly rendered pixels, even on a full cache hit.
    let store = if !use_cache || unsealed_external || worker.is_some() {
        None
    } else {
        ba_frames::Store::from_env()
    };
    let mut cache_off = match (&store, size) {
        _ if !use_cache => Some("cache_disabled".to_owned()),
        _ if worker.is_some() => Some("single_worker".to_owned()),
        _ if unsealed_external => Some("external_fluid".to_owned()),
        (None, _) => Some("frame_store_disabled".to_owned()),
        (_, None) => Some("cropped_border".to_owned()),
        _ => None,
    };
    let freeze_preset = if WIREFRAME_MODE.get() {
        Some("wireframe")
    } else if engine_name == "BLENDER_WORKBENCH" {
        Some("workbench")
    } else {
        None
    };
    let freeze_opts = SequenceFreezeOpts {
        format,
        camera: requested_camera.as_deref(),
        passes: &canonical_passes,
        film_transparent: film_transparent_opt,
        sim_manifest,
        engine: (!engine_name.is_empty()).then_some(engine_name.as_str()),
        preset: freeze_preset,
    };
    let cache = store.zip(size).and_then(|(store, size)| {
        match freeze_sequence_with(
            ctx,
            size,
            resolution,
            effective_samples,
            &device,
            sealed,
            freeze_opts,
        ) {
            Ok(proof) => Some((store, proof)),
            Err(e) => {
                cache_off = Some(format!("{e:#}"));
                warnings.push(format!("No frame reuse: {e:#}"));
                None
            }
        }
    });
    let sequence_digest_hex = cache
        .as_ref()
        .map(|(_, p)| p.scene.clone())
        .unwrap_or_default();
    if !wants_farm {
        if format.is_exr()
            && rna_str(ctx.engine, "scene.render.image_settings.file_format").as_deref()
                != Some(format.as_str())
        {
            set_format(ctx.engine, format.as_str())?;
        }
        pre_camera_guard = CameraOverride::apply(ctx.engine, params)?;
        pre_film_guard = Some(FilmOverride::apply(ctx.engine, params)?);
    }

    // Both sources go through ba_frames. On a distributed take keep the
    // verified files private until the actor can publish the whole result.
    #[cfg(feature = "farm")]
    let delivery = farm.as_ref().map(|f| f.directory().to_owned());
    #[cfg(feature = "farm")]
    let source = delivery.as_deref().unwrap_or(&out_dir);
    #[cfg(not(feature = "farm"))]
    let source = out_dir.as_path();
    #[cfg(feature = "farm")]
    let pending = std::cell::Cell::new((farm.is_some() && cache.is_none()).then(|| frames.clone()));
    let mut chunks = Vec::new();
    let mut chunk_intervals = Vec::new();
    let mut total_frames = 0;
    let span = ProgressSpan::of(frames.len() as i32);
    // A Frozen proof can be repaired in singleton runs. Keep exactly the
    // same native writer for every run in that proof and for farm units.
    let uncached = cache.is_none();
    let scratch_dir = ctx.state.scratch_dir.clone();
    let is_replica = ctx.state.render_replica;
    let resume_active =
        format.is_png() && is_replica && metal_watchdog::active_tile_cap().is_some();
    let mut completed_in_stage = BTreeSet::new();
    let mut render = |run: &[i32], stage: &Path| -> anyhow::Result<ba_frames::Provenance> {
        let eng: &mut NativeEngine = ctx.engine;
        if super::jobs::is_cancelled() {
            return Err(cancelled_render().into());
        }
        #[cfg(feature = "farm")]
        if let Some(farm) = &mut farm {
            if let Some(missing) = pending.take() {
                farm.set_live_out_dir(&out_dir);
                farm.dispatch(eng, missing, farm_chunk_size, calibration, &mut farm_report)?;
            }
            if let Some(intervals) = farm.supply(run, stage)? {
                chunks.push(json!({
                    "frame_start": run[0], "frame_end": run[run.len()-1],
                    "frame_count":run.len(), "elapsed_ms":round2(intervals.iter().sum()),
                    "first_frame_ms": intervals.first().map(|v|round2(*v)),
                }));
                chunk_intervals.push(intervals);
                span.advance(run.len() as i32);
                total_frames += run.len() as i32;
                return Ok(farm.provenance);
            }
        }
        #[cfg(feature = "farm")]
        if seq_skip_home {
            let reason = farm_report
                .ineligibility
                .as_ref()
                .and_then(|d| d["reason"].as_str())
                .unwrap_or("no_compatible_worker");
            return Err(farm::cloud_only_error(reason, None, None).into());
        }
        #[cfg(feature = "farm")]
        if remote_worker {
            let detail = farm_report
                .ineligibility
                .clone()
                .unwrap_or_else(|| json!({"reason": "worker_unavailable"}));
            return Err(farm::worker_error(detail).into());
        }
        let mut resumed_count = 0i32;
        let mut remaining_owned: Option<Vec<i32>> = None;
        if resume_active {
            let mut pending_frames = Vec::new();
            for &f in run {
                if metal_watchdog::take_resumed_frame(&scratch_dir, stage, f) {
                    completed_in_stage.insert(f);
                    resumed_count += 1;
                } else {
                    pending_frames.push(f);
                }
            }
            if resumed_count > 0 {
                span.advance(resumed_count);
                total_frames += resumed_count;
            }
            if pending_frames.is_empty() {
                chunks.push(json!({
                    "frame_start": run[0],
                    "frame_end": run[run.len() - 1],
                    "frame_count": run.len(),
                    "elapsed_ms": 0.0,
                    "first_frame_ms": Value::Null,
                }));
                return Ok(ba_frames::Provenance::Exact);
            }
            if pending_frames.len() < run.len() {
                remaining_owned = Some(pending_frames);
            }
        }
        let target_run: &[i32] = remaining_owned.as_deref().unwrap_or(run);
        let sub_runs: Vec<&[i32]> = if remaining_owned.is_some() {
            ba_frames::runs(target_run, step, target_run.len()).collect()
        } else {
            vec![target_run]
        };
        let before = denoise::fallbacks();
        for sub_run in sub_runs {
            #[cfg(feature = "farm")]
            let bound = match (&farm, &local_fluids) {
                (Some(f), _) => match &f.scene {
                    farm::SequenceScene::Local(bundle) => {
                        Some(bundle.bind(eng, sub_run[0], stage)?)
                    }
                    farm::SequenceScene::Remote(_) => None,
                },
                _ => None,
            };
            let t0 = Instant::now();
            COMPLETED_FRAMES.with(|f| f.borrow_mut().clear());
            let mut native_ok = false;
            let rendered = console
                .chunk(sub_run, step, || {
                    let mut draw = |eng: &mut NativeEngine| {
                        denoise::render(eng, None, |eng| {
                            let res = render_sequence_run_with(
                                eng,
                                sub_run,
                                step,
                                [width, height, percentage, samples],
                                stage,
                                on_timed_frame,
                                uncached,
                                false,
                                format,
                                explicit_aovs,
                            );
                            if res.is_ok() {
                                native_ok = true;
                            }
                            res
                        })
                    };
                    #[cfg(feature = "farm")]
                    if let Some(local) = &local_fluids {
                        debug_assert_eq!(sub_run.len(), 1);
                        return local.render(eng, sub_run[0], draw);
                    }
                    draw(eng)
                })
                .map_err(|mut error| {
                    // Native write failures should identify the public frame, not a
                    // transient staging file which has already been cleaned up.
                    error.message = error.message.replace(
                        stage.to_string_lossy().as_ref(),
                        out_dir.to_string_lossy().as_ref(),
                    );
                    error
                });
            let finished = COMPLETED_FRAMES.with(|f| std::mem::take(&mut *f.borrow_mut()));
            let (res, intervals) = match rendered {
                Ok(ok) => {
                    // Fail immediately before ba_frames commits to BAKU_FRAME_STORE or
                    // out_dir if stderr recorded a Metal watchdog reset despite BA_OK.
                    if !super::jobs::is_cancelled() && console.last_chunk_has_metal_watchdog() {
                        if is_replica {
                            // Do not preserve any frame from this tainted sub_run; only
                            // earlier verified chunks remain in completed_in_stage.
                            metal_watchdog::save_completed_frames(
                                &scratch_dir,
                                stage,
                                &completed_in_stage,
                            );
                        }
                        return Err(metal_watchdog::tag_error(
                            CommandError::new(
                                ErrorCode::BlenderError,
                                "macOS Metal GPU command buffer error during sequence chunk",
                            ),
                            &[],
                        )
                        .into());
                    }
                    ok
                }
                Err(error) => {
                    if is_replica
                        && !super::jobs::is_cancelled()
                        && (metal_watchdog::is_metal_watchdog_error(&error)
                            || console.last_chunk_has_metal_watchdog())
                    {
                        // Only preserve frames strictly written before an aborted native
                        // frame and never CPU-denoised (Provenance::Mixed) frames.
                        if !native_ok
                            && finished.len() < sub_run.len()
                            && before == denoise::fallbacks()
                        {
                            completed_in_stage.extend(finished);
                        }
                        metal_watchdog::save_completed_frames(
                            &scratch_dir,
                            stage,
                            &completed_in_stage,
                        );
                    }
                    return Err(error.into());
                }
            };
            #[cfg(feature = "farm")]
            if let Some(bound) = bound {
                bound.finish(eng)?;
            }
            if is_replica && before == denoise::fallbacks() {
                completed_in_stage.extend(sub_run.iter().copied());
            }
            chunks.push(json!({
                "frame_start": res.frame_start,
                "frame_end": res.frame_end,
                "frame_count": res.frames_rendered,
                "elapsed_ms": ms_since(t0),
                "first_frame_ms": intervals.first().map(|v| round2(*v)),
            }));
            chunk_intervals.push(intervals);
            span.advance(res.frames_rendered);
            total_frames += res.frames_rendered;
        }
        // Blender's sign padding for negative frame numbers differs by build.
        for &f in run {
            let dst = ba_frames::path_for(stage, f, format);
            if !dst.exists()
                && format.is_png()
                && let Some(src) = find_anim_file(stage, "frame_", f)
            {
                std::fs::rename(src, &dst).map_err(|e| {
                    CommandError::new(
                        ErrorCode::BlenderError,
                        format!("Renaming rendered frame {f}: {e}"),
                    )
                })?;
            }
            if !dst.is_file() {
                return Err(CommandError::new(ErrorCode::BlenderError, format!(
                    "Blender returned success but emitted no {} for frame {f} ({}). Check the renderer log and scene output settings.",
                    format.as_str(),
                    ba_frames::path_for(&out_dir, f, format).display()
                )).into());
            }
        }
        Ok(if before == denoise::fallbacks() {
            ba_frames::Provenance::Exact
        } else {
            // A CPU-denoised repair must never populate a GPU frame key.
            ba_frames::Provenance::Mixed
        })
    };
    let hit_frames = std::cell::RefCell::new(BTreeSet::new());
    let progress = |event: ba_frames::Event<'_>| -> anyhow::Result<()> {
        use super::jobs;
        use ba_frames::Event;
        match event {
            Event::Hit(frame) => {
                hit_frames.borrow_mut().insert(frame);
                let done = span.advance(1);
                if let Some(job) = jobs::current_scope() {
                    let total = frames.len() as i32;
                    job.record_frame_stage(
                        frame,
                        done,
                        total,
                        done as f32 / total as f32,
                        CACHE_HIT_STAGE,
                    );
                }
                jobs::stage("stats");
            }
            Event::Pending(missing) => {
                #[cfg(feature = "farm")]
                if delivery.is_some() {
                    pending.set(Some(missing.to_vec()));
                }
                if let Some(job) = jobs::current_scope() {
                    job.pending_frames(missing);
                }
            }
            Event::Rendered => super::gpu::release_slot(),
            Event::Verified(_) => jobs::stage("stats"),
        }
        if jobs::is_cancelled() {
            return Err(cancelled_render().into());
        }
        Ok(())
    };
    let stats = match cache {
        Some((store, proof)) => store
            .resolve_with_provenance(
                &proof,
                &frames,
                step,
                chunk_size,
                Some(source),
                render,
                progress,
            )
            .map_err(sequence_error)?
            .0
            .frames
            .into_iter()
            .map(|r| r.stats)
            .collect(),
        None => ba_frames::render_once_with_format(
            source,
            size,
            format,
            &frames,
            step,
            chunk_size,
            |run, stage| render(run, stage).map(|_| ()),
            progress,
        )
        .map_err(sequence_error)?,
    };
    drop(span);
    super::gpu::release_slot();
    #[cfg(feature = "farm")]
    let rendered_here = farm.as_ref().is_none_or(|f| f.rendered_here);
    #[cfg(not(feature = "farm"))]
    let rendered_here = true;
    let first_render_in_session =
        total_frames > 0 && rendered_here && note_engine_render(&engine_name);
    if rendered_here {
        note_gpu_backend(ctx.engine);
    }
    let (first_frame_ms, steady_frame_ms, warmup_ms) =
        timing_fields(frame_timing(&chunk_intervals));
    let frame_rows: Vec<_> = frames
        .iter()
        .zip(stats)
        .map(|(&frame, s)| {
            json!({
                "frame":frame, "path":ba_frames::path_for(&out_dir,frame,format).to_string_lossy(),
                "mean_luma":s.mean_luma, "clipped_pct":s.clipped_pct, "is_blank":s.is_blank,
            })
        })
        .collect();

    let video_path = match get_str(params, "encode_mp4")? {
        None => Value::Null,
        Some(raw) => {
            if raw.is_empty() {
                Value::Null
            } else {
                let requested = PathBuf::from(raw);
                let video = if requested.is_absolute() {
                    requested
                } else {
                    out_dir.join(requested)
                };
                crate::phases::start(); // Even a fully cached sequence can encode video.
                let rate = frame_rate(ctx.engine, params)?;
                let size = [
                    resolution[0] * resolution[2] / 100,
                    resolution[1] * resolution[2] / 100,
                ];
                // Nothing inside the encode reports progress: it is not timed (stall clock off).
                #[cfg(feature = "farm")]
                let (target, soundtrack) = if let Some(f) = &farm {
                    ensure_parent(&video)?;
                    (source.join("video.mp4"), f.audio.as_deref())
                } else {
                    (video.clone(), audio.as_deref())
                };
                #[cfg(not(feature = "farm"))]
                let (target, soundtrack) = (video.clone(), audio.as_deref());
                super::jobs::stage(ENCODE_STAGE);
                let encoded = encode_mp4(source, &frames, size, rate, soundtrack, &target);
                super::jobs::stage(ENCODED_STAGE);
                encoded?;
                json!(video.to_string_lossy())
            }
        }
    };

    let device = if engine_name == "BLENDER_WORKBENCH"
        && let Some(backend) = LAST_PREVIEW_BACKEND.get()
    {
        match backend {
            preview_raster::Backend::Gpu => "GPU".to_owned(),
            preview_raster::Backend::Cpu => "CPU".to_owned(),
        }
    } else {
        device
    };
    #[cfg(feature = "farm")]
    let device = match farm {
        Some(f) => {
            if let Some(detail) = f.publish(&frames, &out_dir, video_path.as_str())?
                && detail["reason"] == "worker_render_failed"
            {
                farm_report.ineligibility = Some(detail);
            }
            if let Some(worker) = f.worker {
                worker.device.backend().to_owned()
            } else if f.mixed {
                "MIXED".to_owned()
            } else if let Some(remote) = f.remote_device {
                remote.backend().to_owned()
            } else {
                device
            }
        }
        None => {
            farm::clear_resume_sidecar(&out_dir);
            device
        }
    };

    #[cfg(feature = "farm")]
    warnings.extend(farm_report.warnings);
    if let Some(g) = pre_film_guard {
        g.restore(ctx.engine);
    }
    if let Some(g) = pre_camera_guard {
        g.restore(ctx.engine);
    }
    if let Some(g) = device_guard {
        g.restore(ctx.engine);
    }
    #[cfg(feature = "farm")]
    let reported_chunk_size = if !rendered_here {
        farm_chunk_size
    } else {
        chunk_size
    };
    #[cfg(not(feature = "farm"))]
    let reported_chunk_size = chunk_size;
    let mut result = json!({
        "out_dir": out_dir.to_string_lossy(),
        "frames_rendered": total_frames,
        "frame_count": frames.len(),
        "frames": frame_rows,
        "chunks": chunks,
        "chunk_size": reported_chunk_size,
        "engine": engine_name,
        "samples": effective_samples,
        "resolution": resolution,
        "device": device,
        "first_frame_ms": first_frame_ms,
        "steady_frame_ms": steady_frame_ms,
        "warmup_ms": warmup_ms,
        "first_render_in_session": first_render_in_session,
        "elapsed_ms": ms_since(started),
        "video_path": video_path,
        "warnings": warnings,
    });
    if let Some(reason) = cpu_warning {
        result["device_fallback_reason"] = json!(reason);
    }
    if format.is_exr() {
        result["file_format"] = json!(format.as_str());
    }
    result["frame_reuse"] = json!({"enabled":cache_off.is_none(), "reason":cache_off});
    #[cfg(feature = "farm")]
    if let Some(reason) = farm_report.ineligibility {
        result["farm_ineligibility"] = reason;
    }
    let hits = hit_frames.into_inner();
    let outcome_frames: Vec<BinaryRenderedFrame> = frames
        .iter()
        .map(|&f| BinaryRenderedFrame {
            frame: f,
            path: ba_frames::path_for(&out_dir, f, format)
                .to_string_lossy()
                .into_owned(),
            cached: hits.contains(&f),
        })
        .collect();
    let cached_count = hits.len() as u32;
    let rendered_count = total_frames.max(0) as u32;
    Ok((
        result,
        SequenceOutcome {
            sequence_digest: sequence_digest_hex,
            cached_count,
            rendered_count,
            frames: outcome_frames,
        },
    ))
}

// --------------------------------------------------------------------------- //
// Registration
// --------------------------------------------------------------------------- //

/// Use the renderer's own shot/stride selection for source preflight.
fn source_frames(
    eng: &NativeEngine,
    p: &Value,
    op: crate::render_executor::Operation,
) -> Result<Vec<i32>, CommandError> {
    use crate::render_executor::Operation;
    let start = rna_i32(eng, "scene.frame_start").unwrap_or(1);
    let end = rna_i32(eng, "scene.frame_end").unwrap_or(250);
    match op {
        Operation::Sheet => {
            let (chosen, _, _) = sheet_source(eng, p, start, end)?;
            let p = chosen.as_ref().unwrap_or(p);
            if let Some(plan) = plan_shot_tiles(eng, p, start, end)? {
                return Ok(plan.tiles.iter().map(|t| t.frame).collect());
            }
            resolve_frames(p, start, end)
        }
        Operation::Sequence => sequence_frames(eng, p).map(|(frames, _)| frames),
        _ => Ok(vec![
            get_i32(p, "frame")?.unwrap_or_else(|| current_frame(eng)),
        ]),
    }
}

/// Apply strictness once in the submitting session. The GPU worker returns its
/// ordinary result: a completed but degraded image is not a failed worker.
fn dispatch(
    ctx: &mut CommandContext<'_>,
    p: &Value,
    op: crate::render_executor::Operation,
    local: crate::HandlerFn,
) -> Result<Value, CommandError> {
    use crate::render_executor::Operation;
    #[cfg(feature = "farm")]
    if ctx.state.active_remote_scene(ctx.engine).is_some() {
        if p["strict_warnings"] == true {
            let mut request = p.clone();
            request["strict_warnings"] = json!(false);
            let result = dispatch_render(ctx, &request, op, local)?;
            return render_console::strict(result, p);
        }
        return dispatch_render(ctx, p, op, local);
    }
    let author =
        !ctx.state.render_replica && !(matches!(op, Operation::Sheet) && !p["images"].is_null());
    let source = if author {
        ctx.state.inputs.refresh_libraries(ctx.engine)?;
        let source = super::source::Render::before(ctx, p, |eng| source_frames(eng, p, op))?;
        if source.is_none() {
            ctx.state.inputs.verify_libraries()?;
        }
        source
    } else {
        None
    };
    // Lock a project delivery before dispatch (including GPU/farm work).
    // Only the author, after publication and strict warning checks, seals it.
    let delivery = match op {
        _ if ctx.state.render_replica => None,
        Operation::Sequence => p["out_dir"]
            .as_str()
            .and_then(|s| ba_edit::render_lock(&abs_path(s))),
        Operation::Frame if p["path"].is_string() => {
            let preview = p["preset"].as_str().is_some_and(|s| s != "scene");
            frame_files(ctx, p, preview)
                .ok()
                .and_then(|files| ba_edit::frame_lock(&files.out))
        }
        _ => None,
    };
    let mut result = if p["strict_warnings"] == true {
        let mut request = p.clone();
        request["strict_warnings"] = json!(false);
        let result = dispatch_render(ctx, &request, op, local)?;
        render_console::strict(result, p)?
    } else {
        dispatch_render(ctx, p, op, local)?
    };
    if author && source.is_none() {
        ctx.state.inputs.verify_libraries()?;
    }
    if let Some(source) = source {
        let complete = matches!(op, Operation::Sequence)
            && !ctx.state.dirty
            && p["frames"].is_null()
            && p["frame_step"].as_i64().unwrap_or(1) == 1
            && p["frame_start"]
                .as_i64()
                .is_none_or(|n| Some(n as i32) == rna_i32(ctx.engine, "scene.frame_start"))
            && p["frame_end"]
                .as_i64()
                .is_none_or(|n| Some(n as i32) == rna_i32(ctx.engine, "scene.frame_end"));
        source.finish(&mut result, complete)?;
    }
    if delivery.is_some() {
        let degraded =
            result.get("stale_scene").is_some() || result.get("source_warnings").is_some();
        if let Some(output) = result[if matches!(op, Operation::Sequence) {
            "out_dir"
        } else {
            "path"
        }]
        .as_str()
        {
            ba_edit::mark_delivery(Path::new(output), degraded).map_err(super::source::error)?;
        }
        if degraded {
            return Ok(result);
        }
        let take = match op {
            Operation::Frame => result["path"]
                .as_str()
                .and_then(|s| ba_edit::register_render(Path::new(s), &[])),
            Operation::Sequence if p["frame_step"].as_i64().unwrap_or(1) == 1 => {
                let first = p["frame_start"]
                    .as_i64()
                    .map(|n| n as i32)
                    .or_else(|| rna_i32(ctx.engine, "scene.frame_start"))
                    .unwrap_or(1);
                let count = result["frame_count"].as_u64().unwrap_or(0) as i32;
                let frames: Vec<_> = (first..first + count).collect();
                result["out_dir"]
                    .as_str()
                    .and_then(|s| ba_edit::register_render(Path::new(s), &frames))
            }
            _ => None,
        };
        if let Some(take) = take {
            result["edit_take"] = take;
        }
    }
    Ok(result)
}

/// True when a render invocation executes exclusively on remote/cloud farm
/// workers and must not hold the local `foreground` demand lock (which would
/// otherwise cause a co-located inbound worker to yield with `local_priority`).
#[cfg(feature = "farm")]
fn is_remote_only_render(op: crate::render_executor::Operation, p: &Value) -> bool {
    use crate::render_executor::Operation;
    let worker = p.get("worker").and_then(Value::as_str);
    if worker.is_some_and(ba_protocol::farm::is_home) {
        return false;
    }
    let remote_worker = worker.is_some();
    let cloud_only = p
        .get("cloud_only")
        .and_then(Value::as_bool)
        .unwrap_or(false)
        || p.get("_cloud_only")
            .and_then(Value::as_bool)
            .unwrap_or(false);
    let skip_home = crate::render_plan::skip_home();
    match op {
        Operation::Frame => {
            let use_farm = p.get("farm").and_then(Value::as_bool).unwrap_or(false);
            remote_worker || use_farm || cloud_only || skip_home
        }
        Operation::Sequence | Operation::Sheet => remote_worker || cloud_only || skip_home,
        Operation::Preview | Operation::Bake | Operation::BakeImage => false,
    }
}

/// Choose a process without enumerating devices in the editor. Explicit
/// CPU and a CPU Cycles scene stay local. File-only sheets need no engine.
fn dispatch_render(
    ctx: &mut CommandContext<'_>,
    p: &Value,
    op: crate::render_executor::Operation,
    local: crate::HandlerFn,
) -> Result<Value, CommandError> {
    use crate::render_executor::{self, Operation};
    views::validate(p)?;
    let _render = super::gpu::render_clock(Instant::now());
    #[cfg(feature = "farm")]
    if !ctx.config.farm
        && crate::render_plan::skip_home()
        && !p
            .get("worker")
            .and_then(Value::as_str)
            .is_some_and(ba_protocol::farm::is_home)
    {
        return Err(farm::cloud_only_error("farm_disabled", None, None));
    }
    #[cfg(feature = "farm")]
    let remote_pinned = ctx.state.active_remote_scene(ctx.engine).is_some();
    #[cfg(feature = "farm")]
    let remote_only = remote_pinned || is_remote_only_render(op, p);
    #[cfg(not(feature = "farm"))]
    let remote_only = false;
    #[cfg(feature = "farm")]
    if remote_pinned {
        return preserve_subframe(ctx.engine, |eng| {
            let mut inner = CommandContext {
                engine: eng,
                state: ctx.state,
                config: ctx.config,
                registry: ctx.registry,
                registered_commands: ctx.registered_commands,
            };
            local(&mut inner, p)
        });
    }
    #[cfg(feature = "farm")]
    let _demand = if ctx.config.farm && !remote_only {
        ba_supervisor::farm::foreground().ok()
    } else {
        None
    };
    if render_executor::enabled() && !(matches!(op, Operation::Sheet) && !p["images"].is_null()) {
        let preset = p["preset"].as_str();
        let preview = preset.is_some_and(|v| v != "scene");
        let effective_engine = p["engine"]
            .as_str()
            .map(str::to_owned)
            .or_else(|| rna_str(ctx.engine, "scene.render.engine"));
        let cycles = !preview && effective_engine.as_deref() == Some("CYCLES");
        let requested_device = p["device"].as_str().unwrap_or("AUTO").to_uppercase();
        let workbench_or_wire = matches!(preset, Some("workbench" | "wireframe"))
            || (!preview && effective_engine.as_deref() == Some("BLENDER_WORKBENCH"));
        let cpu = (workbench_or_wire && requested_device == "CPU")
            || (cycles
                && match requested_device.as_str() {
                    "CPU" => true,
                    "GPU" | "OPTIX" | "METAL" => false,
                    _ => {
                        ctx.config.cycles_device == "CPU"
                            || cycles_device_state(ctx.engine).scene_device != "GPU"
                    }
                });
        // Remote-only renders (--worker <remote>, --farm, --cloud-only) must
        // never spawn a local render-worker replica, acquire a local GPU slot,
        // or probe Home's GPU hardware. Resolve the logical Cycles backend in
        // memory on the author so GPU scenes seal with the right recipe device,
        // then always restore the author's prior GPU state on exit.
        if remote_only {
            let prev_gpu = ctx.engine.gpu_enabled();
            let prev_dev = last_cycles_device();
            let prev_reason = cycles_device_reason();
            if cycles && !cpu {
                ctx.engine.set_gpu_enabled(true);
                if prev_dev.as_deref().is_none_or(|d| d == "CPU")
                    && !ctx.config.cycles_device.eq_ignore_ascii_case("CPU")
                {
                    let _ = activate_cycles_device(ctx.engine, &ctx.config.cycles_device);
                }
            }
            let result = preserve_subframe(ctx.engine, |eng| {
                let mut inner = CommandContext {
                    engine: eng,
                    state: ctx.state,
                    config: ctx.config,
                    registry: ctx.registry,
                    registered_commands: ctx.registered_commands,
                };
                local(&mut inner, p)
            });
            match prev_dev {
                Some(device) => record_cycles_device(&device, prev_reason),
                None => clear_last_cycles_device(),
            }
            ctx.engine.set_gpu_enabled(prev_gpu);
            return result;
        }
        let is_sheet_preview = matches!(op, Operation::Sheet)
            && p["preset"].is_null()
            && sheet_preview(ctx.engine, p)?;
        if !cpu || is_sheet_preview {
            let is_farm_sequence =
                cfg!(feature = "farm") && ctx.config.farm && matches!(op, Operation::Sequence);
            let direct_cycles = cycles
                && !cpu
                && !is_sheet_preview
                && !is_farm_sequence
                && render_executor::supports_direct_cycles();
            let run_direct = |ctx: &mut CommandContext<'_>, p: &Value| {
                render_executor::dispatch_direct_cycles(ctx, op, p, |ctx, p| {
                    preserve_subframe(ctx.engine, |eng| {
                        let mut inner = CommandContext {
                            engine: eng,
                            state: ctx.state,
                            config: ctx.config,
                            registry: ctx.registry,
                            registered_commands: ctx.registered_commands,
                        };
                        local(&mut inner, p)
                    })
                })
            };
            let overlay_active = overlay_active(ctx);
            if matches!(op, Operation::Frame)
                && (p["reference"].is_string()
                    || p["path"].as_str().is_some_and(|s| s.contains('#')))
            {
                frame_files(ctx, p, preview)?;
            }
            if ctx
                .state
                .blood_scene
                .as_ref()
                .is_some_and(|bs| bs.overlay.has_snow() || bs.overlay.has_liquids())
            {
                match op {
                    Operation::Frame => {
                        let target_f = p
                            .get("frame")
                            .and_then(Value::as_i64)
                            .map(|f| f as i32)
                            .unwrap_or_else(|| current_frame(ctx.engine));
                        ensure_live_sim_frames(ctx, &[target_f])?;
                    }
                    Operation::Sheet => {
                        let frames = requested_sheet_frames(ctx.engine, p)?;
                        ensure_live_sim_frames(ctx, &frames)?;
                    }
                    Operation::Sequence => {
                        let (frames, _) = sequence_frames(ctx.engine, p)?;
                        ensure_live_sim_frames(ctx, &frames)?;
                    }
                    Operation::Preview => {
                        let target_f = current_frame(ctx.engine);
                        ensure_live_sim_frames(ctx, &[target_f])?;
                    }
                    Operation::Bake | Operation::BakeImage => {}
                }
            }
            if overlay_active && matches!(op, Operation::Frame) {
                let target_f = p
                    .get("frame")
                    .and_then(Value::as_i64)
                    .map(|f| f as i32)
                    .unwrap_or_else(|| ctx.engine.frame());
                let cp = ctx.engine.checkpoint();
                let prev_state = ctx
                    .state
                    .blood_scene
                    .as_ref()
                    .map(|bs| bs.overlay.save_materialized_state());
                let res = (|| {
                    stage_overlay(ctx, target_f)?;
                    if direct_cycles {
                        run_direct(ctx, p)
                    } else {
                        render_executor::dispatch(ctx, op, p)
                    }
                })();
                let _ = ctx.engine.restore(&cp);
                if let Some(state) = prev_state
                    && let Some(bs) = ctx.state.blood_scene.as_mut()
                {
                    bs.overlay.restore_materialized_state(state);
                }
                return res;
            }
            if !overlay_active {
                return if direct_cycles {
                    run_direct(ctx, p)
                } else {
                    render_executor::dispatch(ctx, op, p)
                };
            }
        }
    }
    preserve_subframe(ctx.engine, |eng| {
        let mut inner = CommandContext {
            engine: eng,
            state: ctx.state,
            config: ctx.config,
            registry: ctx.registry,
            registered_commands: ctx.registered_commands,
        };
        local(&mut inner, p)
    })
}

fn preserve_subframe<T>(
    eng: &mut NativeEngine,
    render: impl FnOnce(&mut NativeEngine) -> Result<T, CommandError>,
) -> Result<T, CommandError> {
    let subframe = rna_f64(eng, "scene.frame_subframe").filter(|v| *v != 0.0);
    let result = render(eng);
    if let Some(old) = subframe
        && rna_f64(eng, "scene.frame_subframe") != Some(old)
    {
        let frame = eng.frame();
        let _ = eng.frame_set_subframe(frame, old as f32);
    }
    result
}

pub fn register(reg: &mut HandlerRegistry) {
    reg.register("render.frame", |ctx, p| {
        dispatch(
            ctx,
            p,
            crate::render_executor::Operation::Frame,
            |ctx, p| run_captured(|| handle_frame(ctx, p)),
        )
        .map_err(|e| with_gpu_free_retry(e, "render.frame"))
    });
    reg.register("render.contact_sheet", |ctx, p| {
        dispatch(
            ctx,
            p,
            crate::render_executor::Operation::Sheet,
            |ctx, p| run_captured(|| handle_contact_sheet(ctx, p)),
        )
        .map_err(|e| with_gpu_free_retry(e, "render.contact_sheet"))
    });
    reg.register("render.sequence", |ctx, p| {
        dispatch(
            ctx,
            p,
            crate::render_executor::Operation::Sequence,
            handle_sequence,
        )
        .map_err(|e| with_gpu_free_retry(e, "render.sequence"))
    });
}

// Round up to the next available Workbench multisample preset.
#[allow(dead_code)]
fn workbench_aa(samples: u8) -> &'static str {
    match samples {
        1 => "OFF",
        2..=5 => "5",
        6..=8 => "8",
        9..=11 => "11",
        _ => "16",
    }
}

/// Private in-memory preview. No paths, scene scripts, compositor outputs,
/// frame changes, render farm delegation, or disk fallback.
pub fn watch_preview(
    eng: &mut NativeEngine,
    config: &ba_protocol::BaConfig,
    samples: u8,
) -> Result<Vec<u8>, CommandError> {
    watch_preview_options(eng, config, samples, &Value::Null)
}

pub fn watch_preview_rgba8(
    eng: &mut NativeEngine,
    config: &ba_protocol::BaConfig,
    samples: u8,
    params: &Value,
) -> Result<(u32, u32, Vec<u8>), CommandError> {
    let width = params["width"].as_u64().unwrap_or(640);
    let height = params["height"].as_u64().unwrap_or(360);
    if !(4..=2048).contains(&width) || !(4..=2048).contains(&height) || width * height > 1_000_000 {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            "invalid preview dimensions",
        ));
    }
    if !(1..=16).contains(&samples) {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            "preview unavailable: samples must be 1..=16",
        ));
    }
    let mut raw_out: Option<(u32, u32, Vec<u8>)> = None;
    let checkpoint = eng.checkpoint();
    let run = super::gpu::run_command(super::gpu::settings(config, eng.gpu_enabled()), || {
        let safe = eng
            .active_scene()
            .ok()
            .and_then(|h| eng.value(h).ok())
            .is_some_and(|scene| {
                if scene.ptr("compositing_node_group") != 0
                    || ba_core::compositor::scene_has_active_compositor(scene)
                {
                    return false;
                }
                if scene.int("r.scemode") & 1 != 0
                    && let Some(ed) = scene.follow("ed")
                    && ed.list("seqbase").next().is_some()
                {
                    return false;
                }
                true
            });
        if !safe {
            return Err(CommandError::new(
                ErrorCode::InvalidState,
                "preview unavailable for sequencer or compositor scenes",
            ));
        }
        let engine = rna_str(eng, "scene.render.engine")
            .filter(|engine| ALLOWED_ENGINES.contains(&engine.as_str()))
            .ok_or_else(|| {
                CommandError::new(ErrorCode::InvalidState, "unsupported preview engine")
            })?;
        ensure_render_device(eng, Some(&engine))?;
        let mut tile_cap = metal_watchdog::TileCapGuard::apply(eng, Some(&engine))?;
        let camera = CameraOverride::apply(eng, params)?;
        let res = preserve_subframe(eng, |eng| {
            let draw = |eng: &mut NativeEngine| {
                native_render_one(
                    eng,
                    Some(&engine),
                    None,
                    width as i32,
                    height as i32,
                    100,
                    if engine == "BLENDER_WORKBENCH" {
                        0
                    } else {
                        i32::from(samples)
                    },
                    None,
                )
            };
            let is_metal = local_metal(eng, Some(&engine));
            let mut run_draw = || {
                #[cfg(feature = "farm")]
                {
                    let local = super::source::local(eng, params)?;
                    let frame = current_frame(eng);
                    match local {
                        Some(local) => local.render(eng, frame, draw),
                        None => draw(eng),
                    }
                }
                #[cfg(not(feature = "farm"))]
                {
                    draw(eng)
                }
            };
            if is_metal {
                let (res, log) = render_console::attempt(run_draw);
                render_console::copy_to_console(&log);
                metal_watchdog::annotate_from_log(res, &log)
            } else {
                run_draw()
            }
        });
        if let Some(cam) = camera {
            cam.restore(eng);
        }
        if let Some(ref mut cap) = tile_cap {
            let _ = cap.restore(eng);
        }
        let out = res?;
        raw_out = Some((out.width, out.height, out.rgba));
        Ok(Value::Null)
    });
    let _ = eng.restore(&checkpoint);
    run?;
    raw_out.ok_or_else(|| CommandError::new(ErrorCode::InternalError, "missing preview buffer"))
}

pub fn watch_preview_options(
    eng: &mut NativeEngine,
    config: &ba_protocol::BaConfig,
    samples: u8,
    params: &Value,
) -> Result<Vec<u8>, CommandError> {
    let (w, h, rgba) = watch_preview_rgba8(eng, config, samples, params)?;
    ba_imaging::encode_png_rgba8(w, h, &rgba, ba_imaging::PngChannels::Rgba)
        .map_err(|e| CommandError::new(ErrorCode::InternalError, e))
}

// --------------------------------------------------------------------------- //
// Unit tests (pure helpers only; Blender-backed tests live in tests/rs11_render_fast.rs)
// --------------------------------------------------------------------------- //

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("ba-rs11-unit-{}-{}", std::process::id(), name));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn tga_24bit_bottom_up_decodes_flipped_and_converted() {
        // 2x2, bottom-up origin (descriptor 0), BGR order.
        let mut bytes = vec![0u8; 18];
        bytes[2] = 2;
        bytes[12] = 2;
        bytes[14] = 2;
        bytes[16] = 24;
        bytes[17] = 0;
        // bottom row: blue, green ; top row: red, white
        bytes.extend_from_slice(&[255, 0, 0, 0, 255, 0]);
        bytes.extend_from_slice(&[0, 0, 255, 255, 255, 255]);
        let img = RgbaImage::from_tga(&bytes).unwrap();
        assert_eq!((img.width, img.height), (2, 2));
        assert_eq!(img.pixel(0, 0), [255, 0, 0, 255]);
        assert_eq!(img.pixel(1, 0), [255, 255, 255, 255]);
        assert_eq!(img.pixel(0, 1), [0, 0, 255, 255]);
    }

    #[test]
    fn tga_32bit_top_down_rle() {
        let mut bytes = vec![0u8; 18];
        bytes[2] = 10;
        bytes[12] = 2;
        bytes[14] = 2;
        bytes[16] = 32;
        bytes[17] = 0x28; // top-down + 8 alpha bits
        bytes.extend_from_slice(&[0x81, 0, 0, 255, 128]);
        bytes.extend_from_slice(&[0x01, 255, 0, 0, 255, 0, 255, 0, 200]);
        let img = RgbaImage::from_tga(&bytes).unwrap();
        assert_eq!((img.width, img.height), (2, 2));
        assert_eq!(img.pixel(0, 0), [255, 0, 0, 128]);
        assert_eq!(img.pixel(1, 0), [255, 0, 0, 128]);
        assert_eq!(img.pixel(0, 1), [0, 0, 255, 255]);
        assert_eq!(img.pixel(1, 1), [0, 255, 0, 200]);
    }

    #[test]
    fn png_encoder_is_readable_by_ba_imaging() {
        let dir = temp_dir("png");
        let mut img = RgbaImage::filled(7, 5, [0, 0, 0, 255]);
        img.set_pixel(3, 2, [255, 128, 0, 255]);
        let path = dir.join("test.png");
        let (bytes, _) = img.write_png(&path, ba_imaging::PngChannels::Rgb).unwrap();
        let png = std::fs::read(&path).unwrap();
        assert_eq!(bytes, png.len() as u64);
        assert_eq!(&png[..8], &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        let stats = ba_imaging::compute_image_stats(&path).unwrap();
        assert_eq!((stats.width, stats.height), (7, 5));
        assert!(!stats.is_blank);
        assert!(stats.mean_luma > 0.0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn png_encoder_rgba_roundtrip() {
        let dir = temp_dir("png_rgba");
        let mut img = RgbaImage::filled(3, 2, [10, 20, 30, 128]);
        img.set_pixel(1, 1, [200, 100, 50, 255]);
        let path = dir.join("rgba.png");
        img.write_png(&path, ba_imaging::PngChannels::Rgba).unwrap();
        let stats = ba_imaging::compute_image_stats(&path).unwrap();
        assert_eq!((stats.width, stats.height), (3, 2));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn anim_file_discovery_handles_use_file_extension_on_and_off() {
        let dir = std::env::temp_dir().join(format!("ba_anim_ext_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let no_ext = dir.join("tile_0001");
        std::fs::write(&no_ext, b"tga").unwrap();
        assert_eq!(find_anim_file(&dir, "tile_", 1).unwrap(), no_ext);

        let with_png = dir.join("tile_0002.png");
        let with_tga = dir.join("tile_0003.tga");
        let seq_png = dir.join("frame_0012.png");
        std::fs::write(&with_png, b"png").unwrap();
        std::fs::write(&with_tga, b"tga").unwrap();
        std::fs::write(&seq_png, b"png").unwrap();

        assert_eq!(find_anim_file(&dir, "tile_", 2).unwrap(), with_png);
        assert_eq!(find_anim_file(&dir, "tile_", 3).unwrap(), with_tga);
        assert_eq!(find_anim_file(&dir, "frame_", 12).unwrap(), seq_png);
        assert!(find_anim_file(&dir, "tile_", 99).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn frame_sampling_is_evenly_spaced_and_deduplicated() {
        let params = json!({"count": 4, "frame_start": 1, "frame_end": 7});
        let frames = resolve_frames(&params, 1, 250).unwrap();
        assert_eq!(frames, vec![1, 3, 5, 7]);

        let params = json!({"count": 3, "frame_start": 1, "frame_end": 2});
        let frames = resolve_frames(&params, 1, 250).unwrap();
        assert_eq!(frames, vec![1, 2]);

        let params = json!({"frames": [9, 3, 6]});
        assert_eq!(resolve_frames(&params, 1, 250).unwrap(), vec![9, 3, 6]);

        assert!(resolve_frames(&json!({"frame_start": 8, "frame_end": 2}), 1, 250).is_err());
        assert!(resolve_frames(&json!({"frames": []}), 1, 250).is_err());
    }

    #[test]
    fn tile_planning_uses_one_anim_call_for_uniform_and_gcd_lists() {
        let uniform = plan_tiles(&[1, 3, 5, 7]);
        assert_eq!(uniform.mode, TilePlanMode::Anim);
        assert_eq!((uniform.start, uniform.end, uniform.step), (1, 7, 2));

        let gcd_plan = plan_tiles(&[1, 2, 4]);
        assert_eq!(gcd_plan.mode, TilePlanMode::Anim);
        assert_eq!((gcd_plan.start, gcd_plan.end, gcd_plan.step), (1, 4, 1));
        assert_eq!(gcd_plan.rendered, vec![1, 2, 3, 4]);

        // gcd 99 makes [1, 100] a single two-frame stepped range.
        let two = plan_tiles(&[1, 100]);
        assert_eq!(two.mode, TilePlanMode::Anim);
        assert_eq!((two.start, two.end, two.step), (1, 100, 99));

        // gcd 1 over a wide sparse list would render 101 frames; fall back to per-frame.
        let sparse = plan_tiles(&[1, 100, 101]);
        assert_eq!(sparse.mode, TilePlanMode::PerFrame);

        let single = plan_tiles(&[42]);
        assert_eq!(single.mode, TilePlanMode::Anim);
        assert_eq!((single.start, single.end), (42, 42));
    }

    fn read_png(path: &Path) -> image::RgbImage {
        image::open(path).unwrap().to_rgb8()
    }

    #[test]
    fn contact_sheet_layout_and_labels() {
        let dir = temp_dir("sheet_layout");
        let out = dir.join("sheet.png");
        let a = RgbaImage::filled(40, 30, [40, 50, 60, 255]);
        let b = RgbaImage::filled(40, 30, [70, 80, 90, 255]);
        let info = compose_tiles(
            &[(1, a), (12, b)],
            &[None, None],
            40,
            30,
            2,
            1,
            1,
            ba_imaging::LabelPosition::Over,
            None,
            false,
            &out,
        )
        .unwrap();
        assert_eq!((info.width, info.height), (83, 32));
        let sheet = read_png(&out);
        assert_eq!(sheet.get_pixel(0, 0).0, ba_imaging::DEFAULT_BACKGROUND);
        assert_eq!(sheet.get_pixel(30, 25).0, [40, 50, 60]);
        assert_eq!(sheet.get_pixel(72, 25).0, [70, 80, 90]);
        let label = ba_imaging::DEFAULT_LABEL_COLOR;
        let has_label = (1..12).any(|y| (1..30).any(|x| sheet.get_pixel(x, y).0 == label));
        assert!(has_label);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn contact_sheet_custom_labels_and_title() {
        let dir = temp_dir("sheet_labels");
        let out = dir.join("sheet.png");
        let tiles: Vec<(i32, RgbaImage)> = (1..=2)
            .map(|f| (f, RgbaImage::filled(480, 270, [200, 200, 200, 255])))
            .collect();
        let labels = [Some("18mm wide".to_string()), None];
        let info = compose_tiles(
            &tiles,
            &labels,
            480,
            270,
            2,
            2,
            6,
            ba_imaging::LabelPosition::Over,
            Some("Lens sweep"),
            false,
            &out,
        )
        .unwrap();
        assert_eq!((info.width, info.height), (966, 66 + 274));
        let sheet = read_png(&out);
        let plate = ba_imaging::DEFAULT_LABEL_PLATE;
        // Title header and the custom label's full-width strip are solid dark plate.
        assert_eq!(sheet.get_pixel(5, 5).0, plate);
        assert_eq!(sheet.get_pixel(2 + 478, 66 + 2 + 3).0, plate);
        // The frame-number tile keeps its compact plate.
        assert_eq!(sheet.get_pixel(484 + 470, 66 + 2 + 3).0, [200, 200, 200]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sheet_image_frame_numbers_and_patterns() {
        let frame = |name: &str| frame_from_file_name(Path::new(name));
        assert_eq!(frame("/r/frame_0012.png"), Some(12));
        assert_eq!(frame("shot2_f0007.jpg"), Some(7));
        assert_eq!(frame("0003.png"), Some(3));
        assert_eq!(frame("cover.png"), None);
        assert!(wildcard_match("frame_*.png", "frame_0001.png"));
        assert!(wildcard_match("f?_*", "f1_x"));
        assert!(wildcard_match("*", ""));
        assert!(!wildcard_match("frame_*.png", "frame_0001.jpg"));
        assert!(!wildcard_match("a*b*c", "a_b_d"));
    }

    #[test]
    fn contact_sheet_label_resolution_and_validation() {
        let frames = tile_frames(&[1, 2, 3]);
        let none = || -> Vec<(i32, String)> { panic!("markers must not be read") };
        assert_eq!(
            resolve_labels(&json!({}), &frames, none).unwrap(),
            vec![None, None, None]
        );
        assert_eq!(
            resolve_labels(&json!({"labels": ["18mm wide", "", "85mm"]}), &frames, none).unwrap(),
            vec![Some("18mm wide".into()), None, Some("85mm".into())]
        );
        let err = resolve_labels(&json!({"labels": ["a", "b"]}), &frames, none).unwrap_err();
        assert_eq!(err.code, ErrorCode::ValidationError);
        assert!(err.message.contains("2 entries"), "{}", err.message);
        assert!(err.fix_hint.as_deref().unwrap_or("").contains("exactly 3"));
        assert!(resolve_labels(&json!({"labels": [1, 2, 3]}), &frames, none).is_err());
        assert!(resolve_labels(&json!({"labels": "x"}), &frames, none).is_err());

        // Explicit labels win over markers; markers label by "at or before".
        let markers = || {
            vec![
                (2, "35mm".to_string()),
                (5, String::new()),
                (10, "85mm portrait".to_string()),
            ]
        };
        let both = json!({"labels": ["x", "y", "z"], "labels_from_markers": true});
        assert_eq!(
            resolve_labels(&both, &frames, none).unwrap()[0],
            Some("x".into())
        );
        let from = json!({"labels_from_markers": true});
        assert_eq!(
            resolve_labels(&from, &tile_frames(&[1, 2, 4, 6, 12]), markers).unwrap(),
            vec![
                None,
                Some("35mm".into()),
                Some("35mm".into()),
                None,
                Some("85mm portrait".into())
            ]
        );
    }

    #[test]
    fn output_path_resolution_handles_dirs_and_extensions() {
        let dir = std::env::temp_dir().join("ba-rs11-out");
        let renders = dir.join("renders");
        let as_dir = format!("{}/", renders.display());
        let hero = renders.join("hero");
        let hero_png = renders.join("hero.png");
        assert_eq!(
            resolve_output(None, "preview", 7, "PNG", &dir),
            dir.join("preview_0007.png")
        );
        assert_eq!(
            resolve_output(Some(&as_dir), "frame", 3, "PNG", &dir),
            renders.join("frame_0003.png")
        );
        assert_eq!(
            resolve_output(Some(hero.to_str().unwrap()), "frame", 3, "JPEG", &dir),
            renders.join("hero.jpg")
        );
        assert_eq!(
            resolve_output(Some(hero_png.to_str().unwrap()), "frame", 3, "PNG", &dir),
            hero_png
        );
    }

    #[test]
    fn preset_mapping_matches_measured_fast_paths() {
        assert_eq!(
            mode_engine("workbench", None).unwrap(),
            ("BLENDER_WORKBENCH".into(), 0)
        );
        assert_eq!(
            mode_engine("eevee_fast", None).unwrap(),
            ("BLENDER_EEVEE".into(), 0)
        );
        assert_eq!(
            mode_engine("eevee_full", None).unwrap(),
            ("BLENDER_EEVEE".into(), SIMPLIFY_OFF)
        );
        assert!(mode_engine("beauty", None).is_err());
    }

    #[test]
    fn auto_walks_the_documented_device_preference_order() {
        assert_eq!(
            device_candidates("AUTO", true),
            ["OPTIX", "CUDA", "HIP", "ONEAPI", "METAL", "CPU"]
        );
        // A GPU-free session never probes GPU backends, and a named device is the only try.
        assert_eq!(device_candidates("AUTO", false), ["CPU"]);
        assert_eq!(device_candidates("METAL", false), ["CPU"]);
        assert_eq!(device_candidates("OPTIX", false), ["CPU"]);
        assert_eq!(device_candidates("CUDA", true), ["CUDA"]);
        assert_eq!(device_candidates("CPU", true), ["CPU"]);
    }

    #[test]
    fn the_first_usable_device_of_the_order_wins_and_refusals_are_kept() {
        let candidates = device_candidates("AUTO", true);
        let accept = |names: &'static [&'static str]| {
            move |device: &str| -> Result<String, ShimError> {
                if names.contains(&device) {
                    Ok(format!("{{\"compute_device_type\":\"{device}\"}}"))
                } else {
                    Err(ShimError::unsupported(format!(
                        "No Cycles {device} GPU devices available"
                    )))
                }
            }
        };
        // Only CUDA present: OPTIX is tried first and skipped.
        let (chosen, raw, refused) =
            first_usable_device(&candidates, &mut accept(&["CUDA", "CPU"])).unwrap();
        assert_eq!(chosen, "CUDA");
        assert!(raw.contains("CUDA"), "{raw}");
        assert_eq!(refused.len(), 1, "{refused:?}");
        assert!(refused[0].starts_with("OPTIX: "), "{refused:?}");

        // Both NVIDIA backends present: OPTIX, the first of the order.
        let (chosen, _, refused) =
            first_usable_device(&candidates, &mut accept(&["OPTIX", "CUDA", "CPU"])).unwrap();
        assert_eq!(chosen, "OPTIX");
        assert!(refused.is_empty());

        // No GPU backend at all: the CPU, with every refusal to report as the reason.
        let (chosen, _, refused) = first_usable_device(&candidates, &mut accept(&["CPU"])).unwrap();
        assert_eq!(chosen, "CPU");
        assert_eq!(refused.len(), candidates.len() - 1, "{refused:?}");

        // Nothing usable at all: the last error, not a silent CPU fallback.
        let error = first_usable_device(&candidates, &mut accept(&[])).unwrap_err();
        assert!(error.to_string().contains("CPU"), "{error}");
    }

    #[test]
    fn sequence_chunks_carry_range_and_step() {
        let frames: Vec<i32> = (1..=7).step_by(2).collect();
        let chunks = |size| ba_frames::runs(&frames, 2, size).collect::<Vec<_>>();
        assert_eq!(chunks(3), [&[1, 3, 5][..], &[7]]);
        assert_eq!(chunks(10), [&[1, 3, 5, 7][..]]);
        assert_eq!(chunks(1), [&[1], &[3], &[5], &[7]]);
    }

    #[test]
    fn frame_intervals_split_first_frame_from_steady_frames() {
        use std::time::Duration;
        let start = Instant::now();
        let ms = Duration::from_millis;
        let marks = [start + ms(5000), start + ms(5300), start + ms(5610)];
        let iv = frame_intervals(start, &marks);
        assert_eq!(iv.len(), 3);
        assert!((iv[0] - 5000.0).abs() < 0.01 && (iv[1] - 300.0).abs() < 0.01);
        assert!((iv[2] - 310.0).abs() < 0.01);

        let t = frame_timing(&[iv]).unwrap();
        assert!((t.first_frame_ms - 5000.0).abs() < 0.01);
        assert!((t.steady_frame_ms.unwrap() - 305.0).abs() < 0.01);
        assert!((t.warmup_ms.unwrap() - 4695.0).abs() < 0.01);
        let (first, steady, warm) = timing_fields(Some(t));
        assert_eq!(
            (first, steady, warm),
            (json!(5000.0), json!(305.0), json!(4695.0))
        );
    }

    #[test]
    fn frame_timing_handles_chunks_single_frames_and_no_frames() {
        // Each chunk's first frame repeats setup, so only non-first frames count as steady.
        let t = frame_timing(&[vec![900.0, 100.0, 110.0], vec![400.0, 90.0]]).unwrap();
        assert_eq!(t.first_frame_ms, 900.0);
        assert_eq!(t.steady_frame_ms, Some(100.0));
        assert_eq!(t.warmup_ms, Some(800.0));

        let single = frame_timing(&[vec![250.0]]).unwrap();
        assert_eq!((single.steady_frame_ms, single.warmup_ms), (None, None));
        assert_eq!(
            timing_fields(Some(single)),
            (json!(250.0), Value::Null, Value::Null)
        );

        // A first frame faster than the steady mean never reports negative warm-up.
        let warm = frame_timing(&[vec![80.0, 100.0]]).unwrap();
        assert_eq!(warm.warmup_ms, Some(0.0));

        assert!(frame_timing(&[]).is_none());
        assert!(frame_timing(&[vec![]]).is_none());
        assert_eq!(timing_fields(None), (Value::Null, Value::Null, Value::Null));
    }

    #[test]
    fn first_render_in_session_is_per_engine() {
        assert!(note_engine_render("TEST_ENGINE_A"));
        assert!(!note_engine_render("TEST_ENGINE_A"));
        assert!(note_engine_render("TEST_ENGINE_B"));
    }

    fn gradient_tile(width: u32, height: u32, tint: u8) -> RgbaImage {
        let mut img = RgbaImage::filled(width, height, [0, 0, 0, 255]);
        for y in 0..height {
            for x in 0..width {
                img.set_pixel(
                    x,
                    y,
                    [
                        (x * 255 / width.max(1)) as u8,
                        (y * 255 / height.max(1)) as u8,
                        tint,
                        255,
                    ],
                );
            }
        }
        img
    }

    /// Six 320x180 tiles. No Blender/GPU is involved: this exercises the exact Rust tiling
    /// path used by render.contact_sheet and validates the produced PNG through ba-imaging.
    #[test]
    fn six_tile_320x180_contact_sheet_composes() {
        let tiles: Vec<(i32, RgbaImage)> = (0..6)
            .map(|i| (1 + i * 2, gradient_tile(320, 180, (i * 40) as u8)))
            .collect();
        let dir = temp_dir("sheet_bench");
        let path = dir.join("sheet.png");
        let labels = vec![None; tiles.len()];
        // Best of three runs for the printed timing.
        let mut elapsed_ms = f64::INFINITY;
        let mut info = None;
        for _ in 0..3 {
            let started = Instant::now();
            let composed = compose_tiles(
                &tiles,
                &labels,
                320,
                180,
                3,
                2,
                4,
                ba_imaging::LabelPosition::Over,
                None,
                false,
                &path,
            )
            .unwrap();
            elapsed_ms = elapsed_ms.min(started.elapsed().as_secs_f64() * 1000.0);
            info = Some(composed);
        }
        let info = info.unwrap();

        assert_eq!((info.width, info.height), (968, 366));
        let png_len = info.bytes;
        let stats = image_stats_json(&path).unwrap();
        assert_eq!(stats["width"], 968);
        assert_eq!(stats["height"], 366);
        assert_eq!(stats["is_blank"], false);
        eprintln!(
            "RS11_BENCH contact_sheet_6x320x180 compose+encode_ms={:.2} png_bytes={}",
            elapsed_ms, png_len
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// CPU-only in-process checks: the scene-format guard and parameter validation.
    /// Deliberately performs NO render (the GPU is reserved for training).
    #[test]
    fn format_guard_and_param_validation_without_rendering() {
        let mut eng = NativeEngine::new().unwrap();
        check_format_and_params(&mut eng);
    }

    fn check_format_and_params(eng: &mut NativeEngine) {
        use crate::SessionState;
        use ba_protocol::BaConfig;
        use ba_spec::SpecRegistry;

        eng.file_reset(320, 180, 4, 24).expect("file_reset failed");
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("rs11-cpu-config");
        let mut cfg = BaConfig::default();
        let no_cmds: &[String] = &[];
        set_format(eng, "PNG").expect("PNG format");
        eng.rna_set_str("scene.render.image_settings.color_mode", "RGB")
            .unwrap();
        set_use_file_extension(eng, true).unwrap();
        assert_eq!(
            set_format(eng, "GIF").unwrap_err().code,
            ErrorCode::ValidationError
        );
        assert_eq!(
            rna_str(eng, "scene.render.image_settings.file_format").as_deref(),
            Some("PNG")
        );
        {
            let guard = SceneFormatGuard::capture(eng);
            set_format(eng, TGA_FORMAT).unwrap();
            eng.rna_set_str("scene.render.image_settings.color_mode", "RGBA")
                .unwrap();
            set_use_file_extension(eng, false).unwrap();
            assert_eq!(
                rna_str(eng, "scene.render.image_settings.file_format").as_deref(),
                Some("TARGA_RAW")
            );
            assert_eq!(
                rna_bool(eng, "scene.render.use_file_extension"),
                Some(false)
            );
            guard.restore(eng);
        }
        assert_eq!(
            rna_str(eng, "scene.render.image_settings.file_format").as_deref(),
            Some("PNG")
        );
        assert_eq!(
            rna_str(eng, "scene.render.image_settings.color_mode").as_deref(),
            Some("RGB")
        );
        assert_eq!(rna_bool(eng, "scene.render.use_file_extension"), Some(true));

        let mut ctx = CommandContext {
            engine: eng,
            state: &mut state,
            config: &mut cfg,
            registry: &specs,
            registered_commands: no_cmds,
        };

        // Validation rejects bad input before any render call is reached.
        assert_eq!(
            handle_frame(&mut ctx, &json!({"preset": "cinematic"}))
                .unwrap_err()
                .code,
            ErrorCode::ValidationError
        );
        assert_eq!(
            handle_frame(
                &mut ctx,
                &json!({"preset": "workbench", "file_format": "JPEG"})
            )
            .unwrap_err()
            .code,
            ErrorCode::ValidationError
        );
        assert_eq!(
            handle_frame(&mut ctx, &json!({"file_format": "GIF"}))
                .unwrap_err()
                .code,
            ErrorCode::ValidationError
        );
        assert_eq!(
            handle_contact_sheet(&mut ctx, &json!({"tile_width": 4}))
                .unwrap_err()
                .code,
            ErrorCode::ValidationError
        );
        assert_eq!(
            handle_contact_sheet(&mut ctx, &json!({"frames": [1, 2], "cols": 99}))
                .unwrap_err()
                .code,
            ErrorCode::ValidationError
        );
        assert_eq!(
            handle_sequence(
                &mut ctx,
                &json!({"frame_start": 9, "frame_end": 2, "out_dir": "/tmp/opencode/never"})
            )
            .unwrap_err()
            .code,
            ErrorCode::ValidationError
        );
        assert_eq!(
            handle_sequence(&mut ctx, &json!({"frame_start": 1, "frame_end": 2}))
                .unwrap_err()
                .code,
            ErrorCode::ValidationError
        );

        // No render was performed: the scene's current frame and format are untouched.
        assert_eq!(rna_i32(eng, "scene.frame_current"), Some(1));
        assert_eq!(
            rna_str(eng, "scene.render.image_settings.file_format").as_deref(),
            Some("PNG")
        );
    }

    #[cfg(feature = "farm")]
    #[test]
    fn preflight_device_selection_distinguishes_auto_cpu_and_gpu_requests() {
        assert!(!preflight_requests_gpu("CPU", "GPU"));
        assert!(preflight_requests_gpu("GPU", "CPU"));
        assert!(preflight_requests_gpu("AUTO", "GPU"));
        assert!(!preflight_requests_gpu("AUTO", "CPU"));
        assert_eq!(preflight_requested_device(&json!({})).unwrap(), "AUTO");
        assert_eq!(
            preflight_requested_device(&json!({"device": "gpu"})).unwrap(),
            "GPU"
        );
        assert!(preflight_requested_device(&json!({"device": "cpu"})).is_ok());
        assert_eq!(
            preflight_requested_device(&json!({"device": "VULKAN"}))
                .unwrap_err()
                .code,
            ErrorCode::ValidationError
        );
    }

    #[cfg(feature = "farm")]
    #[test]
    fn isolated_renderer_gpu_state_accepts_only_active_gpu_backends() {
        for (backend, expected) in [
            ("OPTIX", Some(ba_protocol::farm::Device::Optix)),
            ("METAL", Some(ba_protocol::farm::Device::Metal)),
            ("CUDA", Some(ba_protocol::farm::Device::Cuda)),
        ] {
            let state = json!({"enabled": true, "cycles_device": backend});
            assert_eq!(active_renderer_gpu(&state), expected, "{backend}");
        }
        for state in [
            json!({"enabled": true, "cycles_device": "CPU"}),
            json!({"enabled": true, "cycles_device": "NONE"}),
            json!({"enabled": true, "cycles_device": "AUTO"}),
            json!({"enabled": true, "cycles_device": "lazy"}),
            json!({"enabled": false, "cycles_device": "OPTIX"}),
            json!({"enabled": true}),
        ] {
            assert_eq!(active_renderer_gpu(&state), None, "{state}");
        }
    }

    #[test]
    fn device_override_drop_restores_last_cycles_device_without_restore_call() {
        let mut eng = NativeEngine::init_default(true).unwrap();
        let mut state = crate::SessionState::new("dev-override-drop");
        let mut cfg = ba_protocol::BaConfig::default();
        let specs = ba_spec::SpecRegistry::load_all();
        let mut ctx = CommandContext {
            engine: &mut eng,
            state: &mut state,
            config: &mut cfg,
            registry: &specs,
            registered_commands: &[],
        };
        let saved = (last_cycles_device(), cycles_device_reason());
        // Case 1: previously set GPU device is restored on drop.
        let gpu_name = if cfg!(target_os = "macos") {
            "METAL"
        } else {
            "OPTIX"
        };
        record_cycles_device(gpu_name, Some("prior".into()));
        {
            let _guard =
                DeviceOverride::apply(&mut ctx, &json!({"device": "CPU"}), Some("CYCLES"), "test")
                    .unwrap()
                    .unwrap();
            assert_eq!(last_cycles_device().as_deref(), Some("CPU"));
        }
        assert_eq!(last_cycles_device().as_deref(), Some(gpu_name));
        assert_eq!(cycles_device_reason().as_deref(), Some("prior"));

        // Case 2: previously unset state clears back to None on drop.
        clear_last_cycles_device();
        {
            let _guard =
                DeviceOverride::apply(&mut ctx, &json!({"device": "CPU"}), Some("CYCLES"), "test")
                    .unwrap()
                    .unwrap();
            assert_eq!(last_cycles_device().as_deref(), Some("CPU"));
        }
        assert_eq!(last_cycles_device(), None);

        match saved.0 {
            Some(d) => record_cycles_device(&d, saved.1),
            None => clear_last_cycles_device(),
        }
    }

    #[test]
    fn device_override_allows_explicit_gpu_on_lazy_gpu_daemon_and_rejects_gpu_off() {
        let mut eng = NativeEngine::init_default(false).unwrap();
        let mut state = crate::SessionState::new("lazy-gpu-test");
        let mut cfg = ba_protocol::BaConfig {
            gpu: ba_protocol::GpuMode::Off,
            ..Default::default()
        };
        let specs = ba_spec::SpecRegistry::load_all();
        let saved = (last_cycles_device(), cycles_device_reason());
        {
            let mut ctx = CommandContext {
                engine: &mut eng,
                state: &mut state,
                config: &mut cfg,
                registry: &specs,
                registered_commands: &[],
            };
            // Explicit --no-gpu / GpuMode::Off must still reject GPU.
            let err =
                DeviceOverride::apply(&mut ctx, &json!({"device": "GPU"}), Some("CYCLES"), "test")
                    .err()
                    .expect("GpuMode::Off must reject device GPU");
            assert_eq!(err.code, ErrorCode::InvalidState);
            assert!(err.message.contains("gpu = false"), "{}", err.message);
        }

        // Lazy GPU daemon: engine.gpu_enabled() is false, renderer_state reports enabled: true.
        cfg.gpu = ba_protocol::GpuMode::On;
        crate::handlers::gpu::renderer_state(
            json!({"enabled": true, "backend": "lazy", "cycles_device": "AUTO"}),
            None,
        );
        let backend = if cfg!(target_os = "macos") {
            "METAL"
        } else {
            "OPTIX"
        };
        for req in ["GPU", backend] {
            let mut ctx = CommandContext {
                engine: &mut eng,
                state: &mut state,
                config: &mut cfg,
                registry: &specs,
                registered_commands: &[],
            };
            let guard =
                DeviceOverride::apply(&mut ctx, &json!({"device": req}), Some("CYCLES"), "test")
                    .unwrap_or_else(|e| panic!("lazy GPU must accept device {req}: {}", e.message))
                    .expect("guard");
            assert!(ctx.engine.gpu_enabled());
            assert_eq!(
                rna_str(ctx.engine, "scene.cycles.device").as_deref(),
                Some("GPU")
            );
            guard.restore(ctx.engine);
            assert!(!ctx.engine.gpu_enabled(), "restore resets lazy flag");
        }
        // Reset renderer_state so sibling tests see disabled state.
        crate::handlers::gpu::renderer_state(
            json!({"enabled": false, "backend": "NONE", "cycles_device": "CPU"}),
            None,
        );
        match saved.0 {
            Some(d) => record_cycles_device(&d, saved.1),
            None => clear_last_cycles_device(),
        }
    }

    #[test]
    fn workbench_preview_accepts_cpu_and_rejects_explicit_gpu_when_gpu_off() {
        let mut eng = NativeEngine::init_default(false).unwrap();
        let mut state = crate::SessionState::new("workbench-device-test");
        let mut cfg = ba_protocol::BaConfig {
            gpu: ba_protocol::GpuMode::Off,
            ..Default::default()
        };
        let specs = ba_spec::SpecRegistry::load_all();
        let mut ctx = CommandContext {
            engine: &mut eng,
            state: &mut state,
            config: &mut cfg,
            registry: &specs,
            registered_commands: &[],
        };
        assert!(
            DeviceOverride::apply(&mut ctx, &json!({}), Some("BLENDER_WORKBENCH"), "test")
                .unwrap()
                .is_none()
        );
        assert!(!ctx.engine.gpu_enabled());
        {
            let guard = DeviceOverride::apply(
                &mut ctx,
                &json!({"device": "CPU"}),
                Some("BLENDER_WORKBENCH"),
                "test",
            )
            .unwrap()
            .expect("CPU guard");
            assert_eq!(PREVIEW_DEVICE.get(), Some(preview_raster::Device::Cpu));
            drop(guard);
        }
        assert_eq!(PREVIEW_DEVICE.get(), None);
        let err = DeviceOverride::apply(
            &mut ctx,
            &json!({"device": "GPU"}),
            Some("BLENDER_WORKBENCH"),
            "test",
        )
        .err()
        .expect("GPU workbench on GpuMode::Off must be rejected");
        assert_eq!(err.code, ErrorCode::InvalidState);
        assert_eq!(err.fix_hint.as_deref(), Some(GPU_OPT_IN_HINT));
        assert!(!ctx.engine.gpu_enabled());
    }

    #[test]
    fn encode_16bit_png_and_exr_options_preserve_full_precision_and_windows() {
        let view = ba_imaging::view::DisplayView::new("Raw", "None", 0.0, 1.0).unwrap();
        let w = 512u32;
        let h = 2u32;
        let mut linear = Vec::with_capacity((w * h) as usize);
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for _y in 0..h {
            for x in 0..w {
                let v = x as f32 / (w - 1) as f32;
                linear.push([v, v * 0.5, 1.0 - v, 1.0]);
                rgba.extend_from_slice(&[(v * 255.0).round() as u8, 0, 0, 255]);
            }
        }
        let out = RenderOutput {
            width: w,
            height: h,
            rgba,
            depth: vec![2.5; (w * h) as usize],
            linear,
            frame: 1,
            revision: 1,
            samples: 1,
            render_ms: 0.0,
            elapsed_ms: 0.0,
            engine: "CYCLES".into(),
            preview_backend: None,
        };

        // True 16-bit PNG encodes directly from float linear pixels (> 256 levels).
        let png16 = encode_render_output(
            &out,
            &EncodeSettings {
                format: "PNG",
                color_mode: "RGB",
                color_depth: "16",
                jpeg_quality: 90,
                png_compression: 15,
                exr_codec: "ZIP",
                uncropped_exr_border: None,
                display_view: &view,
                extra_exr_passes: &[],
            },
        )
        .unwrap();
        let mut reader = png::Decoder::new(std::io::Cursor::new(&png16))
            .read_info()
            .unwrap();
        assert_eq!(reader.info().bit_depth, png::BitDepth::Sixteen);
        let mut raw = vec![0u8; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut raw).unwrap();
        let reds: std::collections::BTreeSet<u16> = raw[..info.buffer_size()]
            .as_chunks::<2>()
            .0
            .iter()
            .step_by(3)
            .map(|b| u16::from_be_bytes(*b))
            .collect();
        assert!(reds.len() > 400, "got only {} levels", reds.len());
        assert!(reds.iter().any(|&v| v % 257 != 0));

        // 16-bit HALF RGB EXR with PIZ codec and uncropped border dataWindow.
        let exr_bytes = encode_render_output(
            &out,
            &EncodeSettings {
                format: "OPEN_EXR",
                color_mode: "RGB",
                color_depth: "16",
                jpeg_quality: 90,
                png_compression: 15,
                exr_codec: "PIZ",
                uncropped_exr_border: Some([10, 0, 100, 2]),
                display_view: &view,
                extra_exr_passes: &[],
            },
        )
        .unwrap();
        let meta =
            exr::prelude::MetaData::read_from_buffered(std::io::Cursor::new(&exr_bytes), false)
                .unwrap();
        let hdr = &meta.headers[0];
        assert_eq!(hdr.compression, exr::prelude::Compression::PIZ);
        let ch_names: Vec<_> = hdr
            .channels
            .list
            .iter()
            .map(|c| c.name.to_string())
            .collect();
        assert_eq!(ch_names, vec!["B", "G", "R"]);
        assert!(
            hdr.channels
                .list
                .iter()
                .all(|c| c.sample_type == exr::prelude::SampleType::F16)
        );
        let disp = hdr.shared_attributes.display_window;
        let data = hdr.data_window();
        assert_eq!(
            [
                disp.position.x(),
                disp.position.y(),
                disp.max().x(),
                disp.max().y()
            ],
            [0, 0, 511, 1]
        );
        assert_eq!(
            [
                data.position.x(),
                data.position.y(),
                data.max().x(),
                data.max().y()
            ],
            [10, 0, 109, 1]
        );
    }

    #[test]
    fn render_frame_simplify_subdiv_changes_rendered_geometry_and_restores_scene() {
        let (mut eng, mut state, mut cfg, specs, reg, dir) = factory_render_session();
        let cube = eng.find(ba_core::dom::Kind::Object, "Cube").unwrap();
        let subsurf = eng.create_modifier(cube, "SUBSURF", "Subsurf").unwrap();
        eng.set_i32(subsurf, "render_levels", 2).unwrap();
        eng.set_i32(subsurf, "levels", 2).unwrap();
        eng.rna_set_str("scene.render.engine", "BLENDER_WORKBENCH")
            .unwrap();
        let p0 = dir.path().join("s0.png");
        let p2 = dir.path().join("s2.png");
        // Direct per-call simplify_subdiv override (0 vs 2) restores scene state.
        let mut ctx = CommandContext {
            engine: &mut eng,
            state: &mut state,
            config: &mut cfg,
            registry: &specs,
            registered_commands: &[],
        };
        let r0 = handle_frame(
            &mut ctx,
            &json!({
                "path": p0,
                "preset": "wireframe",
                "width": 64,
                "height": 64,
                "simplify_subdiv": 0,
                "attach": "none"
            }),
        )
        .unwrap();
        let r2 = handle_frame(
            &mut ctx,
            &json!({
                "path": p2,
                "preset": "wireframe",
                "width": 64,
                "height": 64,
                "simplify_subdiv": 2,
                "attach": "none"
            }),
        )
        .unwrap();
        assert_eq!(r0["simplify_subdiv"], 0);
        assert_eq!(r2["simplify_subdiv"], 2);
        assert_ne!(
            std::fs::read(&p0).unwrap(),
            std::fs::read(&p2).unwrap(),
            "simplify_subdiv=0 vs 2 must produce visibly different wireframe renders"
        );
        // Scene's own simplify setting was restored cleanly.
        assert_eq!(rna_bool(&eng, "scene.render.use_simplify"), Some(false));

        // Also verify spec-validated render.frame honors scene.render.use_simplify + simplify_subdivision_render.
        let scene = eng.active_scene().unwrap();
        eng.set_bool(scene, "render.use_simplify", true).unwrap();
        eng.set_i32(scene, "render.simplify_subdivision_render", 0)
            .unwrap();
        let ps0 = dir.path().join("scene_s0.png");
        reg.dispatch(
            "render.frame",
            &json!({
                "path": ps0,
                "preset": "scene",
                "width": 64,
                "height": 64,
                "attach": "none"
            }),
            &mut eng,
            &mut state,
            &mut cfg,
            &specs,
        )
        .unwrap();
        eng.set_i32(scene, "render.simplify_subdivision_render", 2)
            .unwrap();
        let ps2 = dir.path().join("scene_s2.png");
        reg.dispatch(
            "render.frame",
            &json!({
                "path": ps2,
                "preset": "scene",
                "width": 64,
                "height": 64,
                "attach": "none"
            }),
            &mut eng,
            &mut state,
            &mut cfg,
            &specs,
        )
        .unwrap();
        assert_ne!(
            std::fs::read(&ps0).unwrap(),
            std::fs::read(&ps2).unwrap(),
            "scene.render.use_simplify + simplify_subdivision_render must affect render.frame output"
        );
    }

    #[test]
    fn effective_denoise_defaults_true_on_unset_stock_scene() {
        let mut eng = NativeEngine::init_default(false).unwrap();
        assert!(
            effective_denoise(&eng),
            "unset cycles.use_denoising must default to true (stock Blender 5.3)"
        );
        let scene = eng.active_scene().unwrap();
        eng.set_bool(scene, "cycles.use_denoising", false).unwrap();
        assert!(!effective_denoise(&eng));
    }

    #[test]
    fn uncropped_render_border_writes_exr_data_window_inside_display_window() {
        let (mut eng, mut state, mut cfg, specs, reg, dir) = factory_render_session();
        eng.rna_set_str("scene.render.engine", "BLENDER_WORKBENCH")
            .unwrap();
        eng.rna_set_bool("scene.render.use_border", true).unwrap();
        eng.rna_set_bool("scene.render.use_crop_to_border", false)
            .unwrap();
        eng.rna_set_f64("scene.render.border_min_x", 0.25).unwrap();
        eng.rna_set_f64("scene.render.border_max_x", 0.75).unwrap();
        eng.rna_set_f64("scene.render.border_min_y", 0.25).unwrap();
        eng.rna_set_f64("scene.render.border_max_y", 0.75).unwrap();
        eng.rna_set_str("scene.render.image_settings.color_depth", "16")
            .unwrap();
        eng.rna_set_str("scene.render.image_settings.color_mode", "RGB")
            .unwrap();
        eng.rna_set_str("scene.render.image_settings.exr_codec", "ZIPS")
            .unwrap();

        let exr_path = dir.path().join("uncropped.exr");
        let res = reg
            .dispatch(
                "render.frame",
                &json!({
                    "path": exr_path,
                    "file_format": "OPEN_EXR",
                    "width": 64,
                    "height": 48,
                    "attach": "none"
                }),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert_eq!(res["displayWindow"], json!([0, 0, 63, 47]), "{res}");
        assert_eq!(res["dataWindow"], json!([16, 12, 47, 35]), "{res}");
        assert_eq!(res["render_window"], json!([16, 12, 32, 24]), "{res}");
        let meta = exr::prelude::MetaData::read_from_file(&exr_path, false).unwrap();
        let hdr = &meta.headers[0];
        assert_eq!(hdr.compression, exr::prelude::Compression::ZIP1);
        assert_eq!(hdr.channels.list.len(), 3);
        assert!(
            hdr.channels
                .list
                .iter()
                .all(|c| c.sample_type == exr::prelude::SampleType::F16)
        );
    }

    #[test]
    fn cropped_render_border_crops_exr_and_png_and_rejects_empty_border() {
        let (mut eng, mut state, mut cfg, specs, reg, dir) = factory_render_session();
        eng.rna_set_bool("scene.render.use_border", true).unwrap();
        eng.rna_set_bool("scene.render.use_crop_to_border", true)
            .unwrap();
        eng.rna_set_f64("scene.render.border_min_x", 0.25).unwrap();
        eng.rna_set_f64("scene.render.border_max_x", 0.75).unwrap();
        eng.rna_set_f64("scene.render.border_min_y", 0.25).unwrap();
        eng.rna_set_f64("scene.render.border_max_y", 0.75).unwrap();

        let exr_path = dir.path().join("crop.exr");
        let exr = reg
            .dispatch(
                "render.frame",
                &json!({
                    "path": exr_path,
                    "file_format": "OPEN_EXR",
                    "width": 64,
                    "height": 48,
                    "attach": "none"
                }),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert_eq!(exr["width"], 32);
        assert_eq!(exr["height"], 24);
        assert_eq!(exr["render_window"], json!([16, 12, 32, 24]));
        assert!(exr["sha256"].is_string());

        let png_path = dir.path().join("crop.png");
        let png = reg
            .dispatch(
                "render.frame",
                &json!({
                    "path": png_path,
                    "file_format": "PNG",
                    "width": 64,
                    "height": 48,
                    "attach": "none"
                }),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert_eq!(png["width"], 32);
        assert_eq!(png["height"], 24);

        // Inverted/empty border is refused up front with InvalidState and a hint.
        eng.rna_set_f64("scene.render.border_min_x", 0.8).unwrap();
        eng.rna_set_f64("scene.render.border_max_x", 0.2).unwrap();
        let err = reg
            .dispatch(
                "render.frame",
                &json!({
                    "path": dir.path().join("bad.exr"),
                    "file_format": "OPEN_EXR",
                    "width": 64,
                    "height": 48,
                    "attach": "none"
                }),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidState);
        assert!(err.fix_hint.is_some());
    }

    #[test]
    fn timeline_marker_switches_camera_for_frame_and_sequence_unless_overridden() {
        let (mut eng, mut state, mut cfg, specs, reg, dir) = factory_render_session();
        // Add a second camera pointing far away so its rendered pixels differ from Camera (sees Cube).
        let cam_data = eng.create(Kind::Camera, "AwayCam").unwrap();
        let cam_obj = eng.create_object("AwayCam", Some(cam_data)).unwrap();
        eng.set_vec(cam_obj, "location", &[500.0, 500.0, 500.0])
            .unwrap();
        // Keep the default Camera as scene.camera.
        assert_eq!(rna_str(&eng, "scene.camera").as_deref(), Some("Camera"));
        let mut eng = crate::native_core_ops::camera::project::fixtures::with_markers(
            &eng,
            &[(1, "ShotA", Some("Camera")), (5, "ShotB", Some("AwayCam"))],
        );

        let f1_path = dir.path().join("f1.png");
        let f1 = reg
            .dispatch(
                "render.frame",
                &json!({"path": f1_path, "frame": 1, "preset": "workbench", "width": 32, "height": 24, "attach": "none"}),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert_eq!(f1["camera"], "Camera");
        assert_eq!(f1["camera_source"], "marker");
        let f1_bytes = std::fs::read(&f1_path).unwrap();

        // At frame 5, scene.camera is still "Camera", yet the marker binds AwayCam.
        let f5_path = dir.path().join("f5.png");
        let f5 = reg
            .dispatch(
                "render.frame",
                &json!({"path": f5_path, "frame": 5, "preset": "workbench", "width": 32, "height": 24, "attach": "none"}),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert_eq!(f5["camera"], "AwayCam");
        assert_eq!(f5["camera_source"], "marker");
        assert_eq!(rna_str(&eng, "scene.camera").as_deref(), Some("Camera"));
        let f5_bytes = std::fs::read(&f5_path).unwrap();
        assert_ne!(
            f1_bytes, f5_bytes,
            "marker at frame 5 must render through AwayCam"
        );

        // Explicit per-call camera override suppresses the marker.
        let ov_path = dir.path().join("ov.png");
        let ov = reg
            .dispatch(
                "render.frame",
                &json!({"path": ov_path, "frame": 5, "camera": "Camera", "preset": "workbench", "width": 32, "height": 24, "attach": "none"}),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert_eq!(ov["camera"], "Camera");
        assert_eq!(ov["camera_source"], "override");
        assert_eq!(std::fs::read(&ov_path).unwrap(), f1_bytes);

        // render.sequence also switches cameras at frame 5.
        let seq_dir = dir.path().join("seq");
        reg.dispatch(
            "render.sequence",
            &json!({"out_dir": seq_dir, "frame_start": 4, "frame_end": 5, "width": 32, "height": 24}),
            &mut eng,
            &mut state,
            &mut cfg,
            &specs,
        )
        .unwrap();
        assert_ne!(
            std::fs::read(seq_dir.join("frame_0004.png")).unwrap(),
            std::fs::read(seq_dir.join("frame_0005.png")).unwrap()
        );
        assert_eq!(rna_str(&eng, "scene.camera").as_deref(), Some("Camera"));
        assert_eq!(CAMERA_OVERRIDE_DEPTH.get(), 0);
    }

    #[test]
    fn missing_cycles_worker_error_names_env_and_prefix_path() {
        let exe = cycles_live::executable_name();
        let err = missing_cycles_worker_error("ba-cycles-worker not found");
        assert_eq!(err.code, ErrorCode::InvalidState);
        assert!(err.message.contains("BA_CYCLES_WORKER"), "{}", err.message);
        assert!(
            err.message.contains(&format!("<prefix>/lib/cycles/{exe}")),
            "{}",
            err.message
        );
    }

    type NativeSession = (
        NativeEngine,
        crate::SessionState,
        ba_protocol::BaConfig,
        ba_spec::SpecRegistry,
        crate::HandlerRegistry,
        tempfile::TempDir,
    );

    fn factory_render_session() -> NativeSession {
        let bytes = ba_core::dom::ResetSpec {
            width: 64,
            height: 48,
            samples: 1,
            fps: 24,
            factory: true,
        }
        .encode()
        .unwrap();
        let mut eng = NativeEngine::from_bytes(&bytes).unwrap();
        eng.rna_set_str("scene.render.engine", "BLENDER_WORKBENCH")
            .unwrap();
        let state = crate::SessionState::new(format!(
            "render-native-test-{}",
            TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let cfg = ba_protocol::BaConfig::default();
        let specs = ba_spec::SpecRegistry::load_all();
        let reg = crate::HandlerRegistry::new();
        let dir = tempfile::tempdir().unwrap();
        (eng, state, cfg, specs, reg, dir)
    }

    #[test]
    fn native_render_frame_workbench_wireframe_and_formats() {
        let (mut eng, mut state, mut cfg, specs, reg, dir) = factory_render_session();
        let before = eng.exact_save().to_vec();

        let wb_path = dir.path().join("wb.png");
        let wb = reg
            .dispatch(
                "render.frame",
                &json!({"path": wb_path, "preset": "workbench", "width": 64, "height": 48, "attach": "none"}),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert_eq!(wb["width"], 64);
        assert_eq!(wb["height"], 48);
        assert_eq!(wb["preset"], "workbench");
        assert!(wb_path.is_file());
        let wb_bytes = std::fs::read(&wb_path).unwrap();

        let wf_path = dir.path().join("wf.png");
        let wf = reg
            .dispatch(
                "render.frame",
                &json!({"path": wf_path, "preset": "wireframe", "width": 64, "height": 48, "attach": "none"}),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert_eq!(wf["preset"], "wireframe");
        assert_ne!(std::fs::read(&wf_path).unwrap(), wb_bytes);

        let jpg_path = dir.path().join("out.jpg");
        let jpg = reg
            .dispatch(
                "render.frame",
                &json!({"path": jpg_path, "file_format": "JPEG", "width": 32, "height": 24, "attach": "none"}),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert_eq!(jpg["file_format"], "JPEG");
        assert_eq!(jpg["width"], 32);
        assert_eq!(&std::fs::read(&jpg_path).unwrap()[..2], &[0xFF, 0xD8]);

        let exr_path = dir.path().join("out.exr");
        let exr = reg
            .dispatch(
                "render.frame",
                &json!({"path": exr_path, "file_format": "OPEN_EXR", "width": 32, "height": 24, "attach": "none"}),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert_eq!(exr["file_format"], "OPEN_EXR");
        assert!(exr["sha256"].is_string());
        assert_eq!(exr["render_window"], json!([0, 0, 32, 24]));

        let iso_path = dir.path().join("iso.png");
        let _ = reg
            .dispatch(
                "render.frame",
                &json!({
                    "path": iso_path,
                    "preset": "workbench",
                    "width": 32,
                    "height": 24,
                    "film_transparent": true,
                    "isolate": ["Cube"],
                    "view": {"location": [0, -5, 2], "target": [0, 0, 0]},
                    "attach": "none"
                }),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert!(iso_path.is_file());
        assert_eq!(eng.exact_save(), before.as_slice());
        assert!(!state.dirty);
    }

    #[test]
    fn native_render_contact_sheet_scene_and_images() {
        let (mut eng, mut state, mut cfg, specs, reg, dir) = factory_render_session();
        let sheet_path = dir.path().join("scene_sheet.png");
        let out = reg
            .dispatch(
                "render.contact_sheet",
                &json!({
                    "path": sheet_path,
                    "preset": "workbench",
                    "frames": [1, 2],
                    "tile_width": 32,
                    "tile_height": 24
                }),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert_eq!(out["frames"], json!([1, 2]));
        assert!(sheet_path.is_file());
        assert!(Path::new(out["cells"].as_str().unwrap()).is_file());

        let f1 = dir.path().join("a.png");
        let f2 = dir.path().join("b.png");
        let tile = gradient_tile(32, 24, 120);
        tile.write_png(&f1, ba_imaging::PngChannels::Rgb).unwrap();
        tile.write_png(&f2, ba_imaging::PngChannels::Rgb).unwrap();
        let img_sheet = dir.path().join("img_sheet.png");
        let img_out = reg
            .dispatch(
                "render.contact_sheet",
                &json!({"path": img_sheet, "images": [f1, f2]}),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert_eq!(img_out["cols"], 2);
        assert!(img_sheet.is_file());
    }

    #[test]
    fn native_render_sequence_workbench() {
        let (mut eng, mut state, mut cfg, specs, reg, dir) = factory_render_session();
        let out_dir = dir.path().join("seq");
        let res = reg
            .dispatch(
                "render.sequence",
                &json!({
                    "out_dir": out_dir,
                    "frame_start": 1,
                    "frame_end": 3,
                    "width": 32,
                    "height": 24,
                    "detail": true
                }),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert_eq!(res["frames_rendered"], 3);
        assert_eq!(res["engine"], "BLENDER_WORKBENCH");
        for f in 1..=3 {
            assert!(out_dir.join(format!("frame_{f:04}.png")).is_file());
        }
    }

    #[test]
    fn warm_session_render_sequence_twice_keeps_frame_one() {
        let (mut eng, mut state, mut cfg, specs, reg, dir) = factory_render_session();
        let cube = eng.find(ba_core::dom::Kind::Object, "Cube").unwrap();
        eng.rna_set_any_json("objects['Cube'].location", "[0.0, 0.0, 0.0]")
            .unwrap();
        eng.keyframe_insert(cube, "location", -1, Some(1.0))
            .unwrap();
        eng.rna_set_any_json("objects['Cube'].location", "[50.0, 0.0, 0.0]")
            .unwrap();
        eng.keyframe_insert(cube, "location", -1, Some(3.0))
            .unwrap();
        eng.frame_set(1).unwrap();
        eng.flush_deferred().unwrap();

        let blend_path = dir.path().join("anim.blend");
        eng.file_save(&blend_path, false, false).unwrap();

        let mut run_seq = |eng: &mut NativeEngine, name: &str| -> (Vec<u8>, Vec<u8>) {
            let out_dir = dir.path().join(name);
            let res = reg
                .dispatch(
                    "render.sequence",
                    &json!({
                        "out_dir": out_dir,
                        "frame_start": 1,
                        "frame_end": 3,
                        "width": 64,
                        "height": 48,
                        "detail": true
                    }),
                    eng,
                    &mut state,
                    &mut cfg,
                    &specs,
                )
                .unwrap();
            assert_eq!(res["frames_rendered"], 3);
            let f1 = std::fs::read(out_dir.join("frame_0001.png")).unwrap();
            let f3 = std::fs::read(out_dir.join("frame_0003.png")).unwrap();
            (f1, f3)
        };

        let (run1_f1, run1_f3) = run_seq(&mut eng, "run1");
        assert_ne!(run1_f1, run1_f3, "frame 1 and frame 3 must visibly differ");

        // Second `render.sequence` on the same warm session after checkpoint restore.
        let (run2_f1, run2_f3) = run_seq(&mut eng, "run2");
        assert_eq!(run2_f1, run1_f1, "run2 frame 1 must match run1 frame 1");
        assert_ne!(run2_f1, run1_f3, "run2 frame 1 must not be run1 frame 3");
        assert_eq!(run2_f3, run1_f3);

        // Warm daemon-replica reload path: step incrementally to frame 3 without
        // restoring, then reload the frame-1 `.blend` copy sharing `EvalCache`.
        eng.frame_set(3).unwrap();
        eng.flush_deferred().unwrap();
        assert_eq!(eng.snapshot().root_record().frame, 3);
        eng.file_open_copy_with_home(&blend_path, Some(&blend_path))
            .unwrap();
        assert_eq!(eng.frame(), 1);
        let (run3_f1, _) = run_seq(&mut eng, "run3");
        assert_eq!(
            run3_f1, run1_f1,
            "reloaded warm session frame 1 must match run1 frame 1, not frame 3"
        );
    }

    #[test]
    fn native_render_sequence_verified_cache() {
        let _ = crate::BUILD.set(("0.0.1-test", "deadbeef", "2026-01-01"));
        let (mut eng, mut state, mut cfg, specs, _reg, dir) = factory_render_session();
        let store_dir = dir.path().join("store");
        let out_dir = dir.path().join("out");
        let no_cmds: &[String] = &[];
        let mut ctx = CommandContext {
            engine: &mut eng,
            state: &mut state,
            config: &mut cfg,
            registry: &specs,
            registered_commands: no_cmds,
        };
        let proof = freeze_sequence(&mut ctx, [32, 24], [32, 24, 100], None, "CPU", None).unwrap();
        let store = ba_frames::Store::new(&store_dir);
        let (_, first) = store
            .resolve(&proof, &[1, 2], 1, 10, Some(&out_dir), |run, stage| {
                render_sequence_run(
                    ctx.engine,
                    run,
                    1,
                    [32, 24, 100, 0],
                    stage,
                    on_timed_frame,
                    false,
                )
                .map(|_| ())
                .map_err(|e| anyhow::anyhow!(e.message))
            })
            .unwrap();
        assert_eq!((first.rendered, first.hit_verified), (2, 0));

        let (_, second) = store
            .resolve(&proof, &[1, 2], 1, 10, Some(&out_dir), |_, _| {
                anyhow::bail!("cache hit should not re-render")
            })
            .unwrap();
        assert_eq!((second.rendered, second.hit_verified), (0, 2));
    }

    #[test]
    fn renderer_identity_never_hashes_lazy_and_matches_cold_to_warm() {
        assert_eq!(
            resolve_identity_backend(false, Some("OPTIX"), Some("NONE")),
            "NONE"
        );
        assert_eq!(
            resolve_identity_backend(true, Some("OPTIX"), Some("lazy")),
            "OPTIX"
        );
        assert_eq!(
            resolve_identity_backend(true, Some("OPTIX"), Some("OPTIX")),
            "OPTIX"
        );
        assert_eq!(
            resolve_identity_backend(true, Some("OPTIX"), Some("CPU")),
            "OPTIX"
        );
        assert_eq!(
            resolve_identity_backend(true, Some("CUDA"), Some("OPTIX")),
            "CUDA"
        );
        assert_eq!(
            resolve_identity_backend(true, Some("CPU"), Some("OPTIX")),
            "CPU"
        );
        assert_eq!(
            resolve_identity_backend(true, Some("NONE"), Some("lazy")),
            "CPU"
        );
        assert_eq!(resolve_identity_backend(true, None, Some("lazy")), "CPU");
        assert_eq!(resolve_identity_backend(true, None, Some("METAL")), "METAL");

        // Run in a fresh subprocess so NVML's OnceLock and LAST_CYCLES_DEVICE
        // are completely cold and isolated from parallel tests.
        let exe = std::env::current_exe().expect("current_exe");
        let out = std::process::Command::new(exe)
            .args([
                "--ignored",
                "renderer_identity_cold_warm_sentinel",
                "--test-threads=1",
            ])
            .output()
            .expect("spawn renderer_identity sentinel");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success() && stdout.contains("1 passed"),
            "sentinel failed: status={:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
            out.status
        );
    }

    #[test]
    #[ignore = "sentinel: only run by renderer_identity_never_hashes_lazy_and_matches_cold_to_warm"]
    fn renderer_identity_cold_warm_sentinel() {
        let _ = crate::BUILD.set(("0.0.1-test", "deadbeef", "2026-01-01"));
        let (mut eng, mut state, mut cfg, specs, _reg, _dir) = factory_render_session();
        let gpu_name = if cfg!(target_os = "macos") {
            "METAL"
        } else {
            "OPTIX"
        };
        eng.set_gpu_enabled(true);
        activate_cycles_device(&mut eng, gpu_name).expect("activate GPU device");
        eng.rna_set_str("scene.cycles.device", "GPU")
            .expect("set scene.cycles.device");

        // Cold engine still reports "lazy" in gpu_info_json (session contract).
        let cold_info: Value = serde_json::from_str(&eng.gpu_info_json().unwrap()).unwrap();
        assert_eq!(cold_info["backend"], "lazy");

        let no_cmds: &[String] = &[];
        let mut ctx = CommandContext {
            engine: &mut eng,
            state: &mut state,
            config: &mut cfg,
            registry: &specs,
            registered_commands: no_cmds,
        };
        let cold_id = renderer_identity(ctx.engine).expect("cold renderer_identity");
        assert_eq!(cold_id["gpu"][0], gpu_name);
        let cold_frozen =
            freeze_sequence(&mut ctx, [32, 24], [32, 24, 100], Some(4), gpu_name, None)
                .expect("cold freeze_sequence");

        // Second call (after NVML is loaded) must match byte-for-byte.
        let warm_id = renderer_identity(ctx.engine).expect("warm renderer_identity");
        assert_eq!(cold_id.to_string(), warm_id.to_string());
        let warm_frozen =
            freeze_sequence(&mut ctx, [32, 24], [32, 24, 100], Some(4), gpu_name, None)
                .expect("warm freeze_sequence");
        assert_eq!(cold_frozen.renderer, warm_frozen.renderer);

        // If a Cycles worker is installed, also start a LiveRenderer so
        // gpu_info_json transitions from "lazy" to gpu_name and re-check.
        if let Ok(worker) = discover_cycles_worker() {
            let live_cfg = LiveConfig::new(worker, 32, 24, vec![1]).with_device(gpu_name);
            if ctx.engine.live_renderer(live_cfg).is_ok() {
                let after_info: Value =
                    serde_json::from_str(&ctx.engine.gpu_info_json().unwrap()).unwrap();
                assert_eq!(after_info["backend"], gpu_name);
                let live_id = renderer_identity(ctx.engine).expect("live renderer_identity");
                assert_eq!(cold_id.to_string(), live_id.to_string());
                let live_frozen =
                    freeze_sequence(&mut ctx, [32, 24], [32, 24, 100], Some(4), gpu_name, None)
                        .expect("live freeze_sequence");
                assert_eq!(cold_frozen.renderer, live_frozen.renderer);
            }
        }
    }

    #[test]
    fn exr_sequence_cache_isolates_cameras_and_supports_sparse_frames() {
        let _ = crate::BUILD.set(("0.0.1-test", "deadbeef", "2026-01-01"));
        let (mut eng, mut state, mut cfg, specs, _reg, dir) = factory_render_session();
        let cam_a_data = eng.create(Kind::Camera, "Cam_A_Data").unwrap();
        eng.create_object("Cam_A", Some(cam_a_data)).unwrap();
        let cam_b_data = eng.create(Kind::Camera, "Cam_B_Data").unwrap();
        eng.create_object("Cam_B", Some(cam_b_data)).unwrap();
        eng.rna_set_f32_array("D.objects[\"Cam_A\"].location", &[0.0, -5.0, 2.0])
            .unwrap();
        eng.rna_set_f32_array("D.objects[\"Cam_B\"].location", &[5.0, 0.0, 2.0])
            .unwrap();
        let store = ba_frames::Store::new(dir.path().join("store"));
        let out_a = dir.path().join("out_a");
        let out_b = dir.path().join("out_b");
        let no_cmds: &[String] = &[];
        let mut ctx = CommandContext {
            engine: &mut eng,
            state: &mut state,
            config: &mut cfg,
            registry: &specs,
            registered_commands: no_cmds,
        };

        let freeze_cam = |ctx: &mut CommandContext<'_>,
                          cam: &str,
                          fmt: ba_frames::FrameFormat,
                          passes: &[String]| {
            freeze_sequence_with(
                ctx,
                [32, 24],
                [32, 24, 100],
                None,
                "CPU",
                None,
                SequenceFreezeOpts {
                    format: fmt,
                    camera: Some(cam),
                    passes,
                    film_transparent: None,
                    sim_manifest: None,
                    ..Default::default()
                },
            )
            .unwrap()
        };

        let proof_a1 = freeze_cam(&mut ctx, "Cam_A", ba_frames::FrameFormat::OpenExr, &[]);
        let hits_before = ctx.state.digest_cache.hits;
        let proof_b1 = freeze_cam(&mut ctx, "Cam_B", ba_frames::FrameFormat::OpenExr, &[]);
        // Second camera reuses the cached SequenceCameraDigests without re-hashing the .blend.
        assert_eq!(ctx.state.digest_cache.hits, hits_before + 1);
        assert_ne!(
            proof_a1.frame_key(1).unwrap(),
            proof_b1.frame_key(1).unwrap()
        );

        let render_exr =
            |eng: &mut NativeEngine, run: &[i32], stage: &Path, fmt: ba_frames::FrameFormat| {
                render_sequence_run_with(
                    eng,
                    run,
                    1,
                    [32, 24, 100, 0],
                    stage,
                    on_timed_frame,
                    false,
                    true,
                    fmt,
                    None,
                )
                .map(|_| ())
                .map_err(|e| anyhow::anyhow!(e.message))
            };

        // Sparse frames [1, 4] for Cam_A and Cam_B.
        let (_, ra1) = store
            .resolve(&proof_a1, &[1, 4], 1, 10, Some(&out_a), |run, stage| {
                render_exr(ctx.engine, run, stage, ba_frames::FrameFormat::OpenExr)
            })
            .unwrap();
        assert_eq!((ra1.rendered, ra1.hit_verified), (2, 0));
        assert_eq!(ra1.runs, vec![[1, 1, 1], [4, 4, 1]]);
        let (_, rb1) = store
            .resolve(&proof_b1, &[1, 4], 1, 10, Some(&out_b), |run, stage| {
                render_exr(ctx.engine, run, stage, ba_frames::FrameFormat::OpenExr)
            })
            .unwrap();
        assert_eq!((rb1.rendered, rb1.hit_verified), (2, 0));

        // Verify emitted EXR carries colorInteropID and Rec.709/D65 chromaticities.
        let exr_bytes = std::fs::read(out_a.join("frame_0001.exr")).unwrap();
        let meta =
            exr::prelude::MetaData::read_from_buffered(std::io::Cursor::new(&exr_bytes), true)
                .unwrap();
        assert_eq!(
            meta.headers[0].shared_attributes.chromaticities,
            Some(ba_imaging::rec709_chromaticities())
        );
        assert_eq!(
            meta.headers[0]
                .own_attributes
                .other
                .get(&exr::prelude::Text::from(ba_imaging::COLOR_INTEROP_ID_ATTR)),
            Some(&exr::prelude::AttributeValue::Text(
                exr::prelude::Text::from(ba_imaging::LIN_REC709_SCENE)
            ))
        );

        // Expand Cam_B sparse set to [1, 2, 4]: only frame 2 renders.
        let (_, rb_expand) = store
            .resolve(&proof_b1, &[1, 2, 4], 1, 10, Some(&out_b), |run, stage| {
                assert_eq!(run, &[2]);
                render_exr(ctx.engine, run, stage, ba_frames::FrameFormat::OpenExr)
            })
            .unwrap();
        assert_eq!((rb_expand.rendered, rb_expand.hit_verified), (1, 2));

        // Edit ONLY Cam_A -> Cam_B must remain a 100% cache hit, Cam_A must invalidate!
        ctx.engine
            .rna_set_f32_array("D.objects[\"Cam_A\"].location", &[0.0, -9.0, 4.0])
            .unwrap();
        ctx.state.producer_generation = ctx.state.producer_generation.wrapping_add(1);

        let proof_a2 = freeze_cam(&mut ctx, "Cam_A", ba_frames::FrameFormat::OpenExr, &[]);
        let proof_b2 = freeze_cam(&mut ctx, "Cam_B", ba_frames::FrameFormat::OpenExr, &[]);
        assert_ne!(
            proof_a2.frame_key(1).unwrap(),
            proof_a1.frame_key(1).unwrap()
        );
        assert_eq!(
            proof_b2.frame_key(1).unwrap(),
            proof_b1.frame_key(1).unwrap()
        );

        let (_, rb_hit) = store
            .resolve(&proof_b2, &[1, 2, 4], 1, 10, Some(&out_b), |_, _| {
                anyhow::bail!("editing Cam_A must NOT invalidate Cam_B")
            })
            .unwrap();
        assert_eq!((rb_hit.rendered, rb_hit.hit_verified), (0, 3));

        let (_, ra_miss) = store
            .resolve(&proof_a2, &[1, 4], 1, 10, Some(&out_a), |run, stage| {
                render_exr(ctx.engine, run, stage, ba_frames::FrameFormat::OpenExr)
            })
            .unwrap();
        assert_eq!((ra_miss.rendered, ra_miss.hit_verified), (2, 0));

        // OPEN_EXR_MULTILAYER with passes also caches and hits cleanly with binary sidecars.
        let passes = vec!["depth".to_owned()];
        let proof_ml = freeze_cam(
            &mut ctx,
            "Cam_B",
            ba_frames::FrameFormat::OpenExrMultilayer,
            &passes,
        );
        let out_ml = dir.path().join("out_ml");
        let (_, rml1) = store
            .resolve(&proof_ml, &[1], 1, 10, Some(&out_ml), |run, stage| {
                render_sequence_run_with(
                    ctx.engine,
                    run,
                    1,
                    [32, 24, 100, 0],
                    stage,
                    on_timed_frame,
                    false,
                    true,
                    ba_frames::FrameFormat::OpenExrMultilayer,
                    Some(&[("depth", "Depth")]),
                )
                .map(|_| ())
                .map_err(|e| anyhow::anyhow!(e.message))
            })
            .unwrap();
        assert_eq!((rml1.rendered, rml1.hit_verified), (1, 0));
        assert!(out_ml.join(ba_frames::binary::MANIFEST_FILE).is_file());
        assert!(!out_ml.join("frames.json").exists());
        let (_, rml2) = store
            .resolve(&proof_ml, &[1], 1, 10, Some(&out_ml), |_, _| {
                anyhow::bail!("multilayer EXR should hit cache")
            })
            .unwrap();
        assert_eq!((rml2.rendered, rml2.hit_verified), (0, 1));

        // Sim-cache manifest digest folds into the Frozen key when present.
        let sim1 = freeze_sequence_with(
            &mut ctx,
            [32, 24],
            [32, 24, 100],
            None,
            "CPU",
            None,
            SequenceFreezeOpts {
                format: ba_frames::FrameFormat::OpenExr,
                camera: Some("Cam_B"),
                passes: &[],
                film_transparent: None,
                sim_manifest: Some([1u8; 32]),
                ..Default::default()
            },
        )
        .unwrap();
        let sim2 = freeze_sequence_with(
            &mut ctx,
            [32, 24],
            [32, 24, 100],
            None,
            "CPU",
            None,
            SequenceFreezeOpts {
                format: ba_frames::FrameFormat::OpenExr,
                camera: Some("Cam_B"),
                passes: &[],
                film_transparent: None,
                sim_manifest: Some([2u8; 32]),
                ..Default::default()
            },
        )
        .unwrap();
        assert_ne!(sim1.frame_key(1).unwrap(), proof_b2.frame_key(1).unwrap());
        assert_ne!(sim1.frame_key(1).unwrap(), sim2.frame_key(1).unwrap());
    }

    #[test]
    fn render_frame_scene_guard_and_multilayer_exr_do_not_bump_generation() {
        let (mut eng, mut state, mut cfg, specs, _reg, dir) = factory_render_session();
        let gen0 = state.producer_generation();
        let no_cmds: &[String] = &[];
        let mut ctx = CommandContext {
            engine: &mut eng,
            state: &mut state,
            config: &mut cfg,
            registry: &specs,
            registered_commands: no_cmds,
        };
        let err = handle_frame(
            &mut ctx,
            &json!({"scene": "WrongScene", "width": 16, "height": 16, "attach": "none"}),
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidState);
        assert!(err.message.contains("WrongScene"));

        let out = dir.path().join("ml.exr");
        let res = handle_frame(
            &mut ctx,
            &json!({
                "scene": "Scene",
                "path": out,
                "file_format": "OPEN_EXR_MULTILAYER",
                "passes": ["beauty", "depth"],
                "width": 16,
                "height": 16,
                "attach": "none"
            }),
        )
        .unwrap();
        assert_eq!(res["file_format"], "OPEN_EXR_MULTILAYER");
        assert!(out.is_file());
        let info =
            ba_imaging::verify_exr(&std::fs::read(&out).unwrap(), Some([16, 16]), |_| {}).unwrap();
        assert!(info.has_named_layers);
        assert!(info.layers.iter().any(|l| l.ends_with("Combined")));
        assert_eq!(ctx.state.producer_generation(), gen0);

        // render.sequence with sparse frames + OPEN_EXR + camera also leaves generation unchanged.
        let seq_dir = dir.path().join("seq_exr");
        let seq = handle_sequence(
            &mut ctx,
            &json!({
                "out_dir": seq_dir,
                "frames": [5, 2, 5],
                "file_format": "OPEN_EXR",
                "camera": "Camera",
                "width": 16,
                "height": 16,
            }),
        )
        .unwrap();
        assert_eq!(seq["frame_count"], 2);
        assert_eq!(seq["file_format"], "OPEN_EXR");
        assert!(seq_dir.join("frame_0002.exr").is_file());
        assert!(seq_dir.join("frame_0005.exr").is_file());
        assert!(!seq_dir.join("frame_0003.exr").exists());
        assert_eq!(ctx.state.producer_generation(), gen0);
    }

    #[test]
    fn native_render_cycles_and_eevee_fallback() {
        if std::env::var_os("BA_CYCLES_WORKER").is_none() {
            return;
        }
        let (mut eng, mut state, mut cfg, specs, reg, dir) = factory_render_session();
        let cyc_path = dir.path().join("cycles.png");
        let cyc = reg
            .dispatch(
                "render.frame",
                &json!({
                    "path": cyc_path,
                    "engine": "CYCLES",
                    "device": "CPU",
                    "width": 32,
                    "height": 24,
                    "samples": 2,
                    "attach": "none"
                }),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert_eq!(cyc["engine"], "CYCLES");
        assert_eq!(cyc["device"], "CPU");
        assert_eq!(cyc["samples"], 2);
        assert!(cyc.get("fallback_engine").is_none());
        assert!(cyc_path.is_file());

        let eevee_path = dir.path().join("eevee.png");
        let eevee = reg
            .dispatch(
                "render.frame",
                &json!({
                    "path": eevee_path,
                    "engine": "BLENDER_EEVEE",
                    "device": "CPU",
                    "width": 16,
                    "height": 16,
                    "samples": 1,
                    "attach": "none"
                }),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert_eq!(eevee["engine"], "CYCLES");
        assert_eq!(eevee["fallback_engine"], "CYCLES");
        assert!(eevee_path.is_file());
    }

    #[test]
    fn workbench_preset_defaults_to_readable_aspect_preserving_resolution_and_reports_device() {
        assert_eq!(preview_default_size(1920, 1080), (960, 540));
        assert_eq!(preview_default_size(1280, 720), (960, 540));
        assert_eq!(preview_default_size(1080, 1920), (540, 960));
        assert_eq!(preview_default_size(1024, 1024), (960, 960));
        assert_eq!(preview_default_size(640, 480), (640, 480));

        let (mut eng, mut state, mut cfg, specs, reg, dir) = factory_render_session();
        let scene = eng.active_scene().unwrap();
        eng.set_i32(scene, "render.resolution_x", 1280).unwrap();
        eng.set_i32(scene, "render.resolution_y", 720).unwrap();

        // 1. Default resolution on 1280x720 scene (no width/height) is 960x540, not 320x180.
        let wb_cpu_path = dir.path().join("wb_cpu.png");
        let wb_cpu = reg
            .dispatch(
                "render.frame",
                &json!({
                    "path": wb_cpu_path,
                    "preset": "workbench",
                    "device": "CPU",
                    "attach": "none"
                }),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .expect("workbench CPU render");
        assert_eq!(wb_cpu["width"], 960);
        assert_eq!(wb_cpu["height"], 540);
        assert_eq!(wb_cpu["device"], "CPU");

        // 2. Wireframe also defaults to 960x540 on a 1920x1080 scene.
        eng.set_i32(scene, "render.resolution_x", 1920).unwrap();
        eng.set_i32(scene, "render.resolution_y", 1080).unwrap();
        let wf_path = dir.path().join("wf.png");
        let wf = reg
            .dispatch(
                "render.frame",
                &json!({
                    "path": wf_path,
                    "preset": "wireframe",
                    "device": "CPU",
                    "attach": "none"
                }),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .expect("wireframe CPU render");
        assert_eq!(wf["width"], 960);
        assert_eq!(wf["height"], 540);
        assert_eq!(wf["device"], "CPU");

        // 3. Explicit width/height override is respected.
        let wb_custom_path = dir.path().join("wb_custom.png");
        let wb_custom = reg
            .dispatch(
                "render.frame",
                &json!({
                    "path": wb_custom_path,
                    "preset": "workbench",
                    "device": "CPU",
                    "width": 256,
                    "height": 144,
                    "attach": "none"
                }),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .expect("workbench explicit size");
        assert_eq!(wb_custom["width"], 256);
        assert_eq!(wb_custom["height"], 144);

        // 4. When a real wgpu GPU adapter is available, workbench uses it and reports "GPU"
        //    (both with explicit `--device GPU` and with omitted `device` on a GPU-enabled session).
        if preview_raster::gpu_available() {
            eng.set_gpu_enabled(true);
            cfg.gpu = ba_protocol::GpuMode::On;
            let wb_gpu_path = dir.path().join("wb_gpu.png");
            let wb_gpu = reg
                .dispatch(
                    "render.frame",
                    &json!({
                        "path": wb_gpu_path,
                        "preset": "workbench",
                        "device": "GPU",
                        "width": 128,
                        "height": 72,
                        "attach": "none"
                    }),
                    &mut eng,
                    &mut state,
                    &mut cfg,
                    &specs,
                )
                .expect("workbench GPU render");
            assert_eq!(wb_gpu["device"], "GPU");

            let wb_auto_path = dir.path().join("wb_auto.png");
            let wb_auto = reg
                .dispatch(
                    "render.frame",
                    &json!({
                        "path": wb_auto_path,
                        "preset": "workbench",
                        "width": 128,
                        "height": 72,
                        "attach": "none"
                    }),
                    &mut eng,
                    &mut state,
                    &mut cfg,
                    &specs,
                )
                .expect("workbench AUTO render");
            assert_eq!(wb_auto["device"], "GPU");

            // Explicit CPU on a GPU-enabled session still reports "CPU" (no stale "GPU").
            let wb_cpu2_path = dir.path().join("wb_cpu2.png");
            let wb_cpu2 = reg
                .dispatch(
                    "render.frame",
                    &json!({
                        "path": wb_cpu2_path,
                        "preset": "workbench",
                        "device": "CPU",
                        "width": 128,
                        "height": 72,
                        "attach": "none"
                    }),
                    &mut eng,
                    &mut state,
                    &mut cfg,
                    &specs,
                )
                .expect("workbench CPU after GPU");
            assert_eq!(wb_cpu2["device"], "CPU");
        }
    }

    #[test]
    fn cold_metal_kernel_recognizes_live_worker_prefix_without_substring_matches() {
        assert!(cold_metal_kernel(
            "Metal kernel shader_eval_volume_density was not compiled for this scene"
        ));
        assert!(cold_metal_kernel(
            "Error: Metal kernel shader_eval_volume_density was not compiled for this scene\n"
        ));
        assert!(cold_metal_kernel(
            "live Cycles worker: Metal kernel shader_eval_volume_density was not compiled for this scene"
        ));
        assert!(!cold_metal_kernel(
            "live Cycles worker: Metal kernel shader_eval_volume_density was not compiled for this scene\nError: device lost"
        ));
        assert!(!cold_metal_kernel(
            "live Cycles worker: Metal kernel  was not compiled for this scene"
        ));
    }

    #[cfg(feature = "farm")]
    #[test]
    fn dispatch_render_skips_foreground_lock_for_remote_only() {
        let dir = tempfile::tempdir().unwrap();
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--ignored",
                "dispatch_render_foreground_lock_sentinel",
                "--test-threads=1",
            ])
            .env(ba_protocol::platform::ENV_RUNTIME_DIR, dir.path())
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success() && stdout.contains("1 passed"),
            "sentinel failed: status={:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
            out.status
        );
    }

    #[cfg(feature = "farm")]
    #[test]
    #[ignore = "sentinel: only run by dispatch_render_skips_foreground_lock_for_remote_only"]
    fn dispatch_render_foreground_lock_sentinel() {
        use crate::render_executor::Operation;
        use ba_protocol::farm::{FarmClient, Outcome, RenderLane, RunSpec};

        struct SkipHomeClient(bool);
        impl FarmClient for SkipHomeClient {
            fn skip_home(&self) -> bool {
                self.0
            }
            fn available(&self, _session: &str) -> bool {
                true
            }
            fn local_only(&self, _session: &str, _reason: &'static str) {}
            fn run(
                &self,
                _spec: &RunSpec,
                _scene: &[u8],
                _lane: &mut dyn RenderLane,
            ) -> Result<Outcome, CommandError> {
                Ok(Outcome::Local("unused"))
            }
        }

        fn probe_local_priority(
            _ctx: &mut CommandContext<'_>,
            _p: &Value,
        ) -> Result<Value, CommandError> {
            let root = ba_protocol::platform::runtime_dir();
            let monitor = ba_supervisor::farm::demand_file(&root).expect("demand_file");
            Ok(json!({ "locked": ba_supervisor::farm::local_priority(&monitor) }))
        }

        let root = ba_protocol::platform::runtime_dir();
        let monitor = ba_supervisor::farm::demand_file(&root).expect("demand_file");
        assert!(!ba_supervisor::farm::local_priority(&monitor));

        let mut eng = NativeEngine::new().unwrap();
        let mut state = crate::SessionState::new("fg-lock-test");
        let mut cfg = ba_protocol::BaConfig {
            farm: true,
            ..Default::default()
        };
        let specs = ba_spec::SpecRegistry::load_all();
        let mut ctx = CommandContext {
            engine: &mut eng,
            state: &mut state,
            config: &mut cfg,
            registry: &specs,
            registered_commands: &[],
        };

        let cases: &[(Operation, Value, bool, &str)] = &[
            (Operation::Frame, json!({}), true, "local frame"),
            (
                Operation::Frame,
                json!({"worker": "home"}),
                true,
                "frame pinned to home",
            ),
            (
                Operation::Frame,
                json!({"worker": "local"}),
                true,
                "frame pinned to local",
            ),
            (Operation::Sequence, json!({}), true, "hybrid farm sequence"),
            (Operation::Sheet, json!({}), true, "hybrid contact sheet"),
            (Operation::Preview, json!({}), true, "local preview"),
            (
                Operation::Frame,
                json!({"worker": "peer-a"}),
                false,
                "frame pinned to remote worker",
            ),
            (
                Operation::Frame,
                json!({"farm": true}),
                false,
                "frame auto-selected remote farm",
            ),
            (
                Operation::Sequence,
                json!({"worker": "peer-a"}),
                false,
                "sequence pinned to remote worker",
            ),
            (
                Operation::Sequence,
                json!({"cloud_only": true}),
                false,
                "sequence cloud_only",
            ),
            (
                Operation::Sequence,
                json!({"_cloud_only": true}),
                false,
                "sequence _cloud_only",
            ),
            (
                Operation::Sheet,
                json!({"worker": "peer-a"}),
                false,
                "sheet pinned to remote worker",
            ),
        ];

        for (op, params, expected_locked, label) in cases {
            let res = dispatch_render(&mut ctx, params, *op, probe_local_priority).expect(label);
            assert_eq!(res["locked"], *expected_locked, "{label}");
            assert!(
                !ba_supervisor::farm::local_priority(&monitor),
                "{label} must release foreground lock on return"
            );
        }

        // Active `skip_home` permit (e.g. `--cloud-only`) skips local foreground demand
        // unless explicitly pinned to `home`.
        crate::render_plan::install(Some(Box::new(SkipHomeClient(true))));
        for op in [Operation::Frame, Operation::Sequence, Operation::Sheet] {
            let res = dispatch_render(&mut ctx, &json!({}), op, probe_local_priority).unwrap();
            assert_eq!(res["locked"], false, "skip_home {op:?}");
        }
        let home_res = dispatch_render(
            &mut ctx,
            &json!({"worker": "home"}),
            Operation::Frame,
            probe_local_priority,
        )
        .unwrap();
        assert_eq!(
            home_res["locked"], true,
            "skip_home overridden by worker=home"
        );
        crate::render_plan::install(None);
    }

    #[test]
    fn all_black_warning_fires_only_for_zero_max_luma_images() {
        let dir = tempfile::tempdir().unwrap();
        let black_path = dir.path().join("black.png");
        image::RgbaImage::from_pixel(8, 8, image::Rgba([0, 0, 0, 255]))
            .save(&black_path)
            .unwrap();
        let black_stats = image_stats_json(&black_path).unwrap();
        assert_eq!(black_stats["max_luma"], 0.0);
        assert_eq!(
            all_black_warning_from_stats(&black_stats),
            Some(ALL_BLACK_WARNING)
        );

        let dim_path = dir.path().join("dim.png");
        image::RgbaImage::from_pixel(8, 8, image::Rgba([4, 0, 0, 255]))
            .save(&dim_path)
            .unwrap();
        let dim_stats = image_stats_json(&dim_path).unwrap();
        assert!(dim_stats["max_luma"].as_f64().unwrap() > 0.0);
        assert_eq!(all_black_warning_from_stats(&dim_stats), None);

        // Missing or zero-sized stats must not falsely warn.
        assert_eq!(
            all_black_warning_from_stats(&json!({"width": 0, "height": 0, "max_luma": 0.0})),
            None
        );
        assert_eq!(all_black_warning_from_stats(&json!({})), None);
    }
}
