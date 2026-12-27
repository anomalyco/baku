//! Console capture for render commands.
//!
//! Blender reports GPU allocation failures and EEVEE render errors only on the console: the
//! Vulkan backend logs failed buffer allocations with CLOG on stderr, and EEVEE prints its info
//! text ("Error: Could not allocate shadow atlas. Most likely out of GPU memory.", "Error: Shadow
//! buffer full ...") with printf on stdout, keeping only a generic message in the render result
//! that the shim never reads. Such a render still returns success with a wrong image (missing
//! lights, shadows or geometry). Render handlers therefore run with fds 1 and 2 redirected to an
//! unlinked scratch file (Unix and Windows: Blender writes through the C runtime on both);
//! afterwards the text is copied to the daemon log unchanged and the known
//! lines become result warnings. Severe diagnostics include a frame or chunk and a fix;
//! strict_warnings turns these into BLENDER_ERROR after publication. GPU memory exhaustion
//! is always a BLENDER_ERROR. A render that failed
//! because the GPU ran out of memory (Cycles: "Out of memory in CUDA queue enqueue ...") gets the
//! same out-of-memory hint and details instead of the generic BLENDER_ERROR hint.

use ba_protocol::platform::OwnerOnly;
use ba_protocol::{CommandError, ErrorCode};
use serde_json::{Value, json};
use std::fs::{File, OpenOptions};
use std::io::Write;
#[cfg(unix)]
use std::io::{Read, Seek, SeekFrom};
#[cfg(unix)]
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicU64, Ordering};

/// Lines that mean an allocation failed, so the frame is certainly incomplete.
const OUT_OF_MEMORY_MARKERS: &[&str] = &[
    "out of GPU memory",
    "out of memory issue",
    "VK_ERROR_OUT_OF_DEVICE_MEMORY",
    "VK_ERROR_OUT_OF_HOST_MEMORY",
    "VK_ERROR_DEVICE_LOST",
    "Unable to allocate",
    "Could not allocate",
    "could not be allocated",
    "allocation failed",
    "texture could not be created",
    "Not enough memory",
    "Out of memory",
];

/// EEVEE errors that degrade the frame without an allocation failure.
fn degradation_hint(line: &str) -> Option<&'static str> {
    const SHADOW_HINT: &str = "Shadows may be missing. Increase EEVEE's Shadow Pool Size (scene.eevee.shadow_pool_size) if VRAM permits, or reduce the number of shadow-casting lights, then render again.";
    const UPDATE_HINT: &str =
        "Reduce the number of shadow-casting lights or moving shadow casters, then render again.";
    const FIXES: &[(&str, &str)] = &[
        ("Shadow buffer full", SHADOW_HINT),
        ("Too many shadow updates", UPDATE_HINT),
        ("Reached max shadow updates", UPDATE_HINT),
        (
            "Too many lights",
            "Disable or combine lights to fit EEVEE's light limit, then render again.",
        ),
        (
            "Too many AOVs",
            "Remove unused AOVs from the view layer, then render again.",
        ),
        (
            "Too many irradiance grids",
            "Reduce the number of irradiance volume probes and rebake indirect lighting.",
        ),
        (
            "Malformed irradiance grid data",
            "Clear and rebake the irradiance volume probes before rendering again.",
        ),
    ];
    FIXES
        .iter()
        .find_map(|(marker, hint)| line.contains(marker).then_some(*hint))
}

/// At most this many distinct console lines are reported per call.
const MAX_MESSAGES: usize = 20;

const OUT_OF_MEMORY_HINT: &str = "The GPU ran out of memory during the render, so lights, shadows or geometry may be missing. Wait for other GPU jobs to finish or lower resolution, samples, shadow resolution or volume quality, then render again. Do not use this image.";

const FAILED_OUT_OF_MEMORY_HINT: &str = "The GPU ran out of memory (details.free_vram_mib; other processes count). Wait for other GPU jobs to finish, lower resolution or samples, or render Cycles on the CPU (<engine> device CPU or config.cycles_device CPU).";

/// A failed render's message names a memory failure (Cycles also says "Error: out of memory"
/// or "System is out of GPU memory").
pub(super) fn is_out_of_memory(text: &str) -> bool {
    OUT_OF_MEMORY_MARKERS.iter().any(|m| text.contains(m))
        || text.to_ascii_lowercase().contains("out of memory")
}

/// A render that failed because the GPU ran out of memory: the specific hint, the console
/// lines and the card's current memory replace the generic BLENDER_ERROR hint.
fn failed_out_of_memory(error: CommandError, report: &ConsoleReport) -> CommandError {
    let mut details = match error.details.clone() {
        Some(Value::Object(map)) => map,
        _ => serde_json::Map::new(),
    };
    if error.code != ErrorCode::BlenderError
        || details.contains_key("gpu_out_of_memory")
        || !(is_out_of_memory(&error.message) || !report.out_of_memory.is_empty())
    {
        return error;
    }
    let memory = ba_supervisor::vram::query_gpu_memory();
    details.insert("gpu_out_of_memory".into(), json!(true));
    details.insert("gpu_messages".into(), json!(report.out_of_memory));
    details.insert("free_vram_mib".into(), json!(memory.map(|m| m.free_mib)));
    details.insert("total_vram_mib".into(), json!(memory.map(|m| m.total_mib)));
    CommandError {
        fix_hint: Some(FAILED_OUT_OF_MEMORY_HINT.into()),
        details: Some(Value::Object(details)),
        ..error
    }
}

/// GPU / EEVEE problems found in the console output of one render command.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct ConsoleReport {
    pub out_of_memory: Vec<String>,
    pub metal_watchdog: Vec<String>,
    pub permanent_gpu_fault: bool,
    pub degraded: Vec<String>,
    degraded_warnings: Vec<Value>,
    truncated: bool,
}

impl ConsoleReport {
    fn is_empty(&self) -> bool {
        self.out_of_memory.is_empty()
            && self.metal_watchdog.is_empty()
            && self.degraded.is_empty()
    }

    /// Deduplicate plain warnings across the command, but keep the same diagnostic
    /// in two different chunks: both ranges need review.
    fn read(&mut self, text: &str, affected: Option<Affected>) {
        let first = self.degraded_warnings.len();
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
            if super::render::is_metal_kernel_compile_status(line) {
                super::render::note_metal_kernel_compile_text(line);
                continue;
            }
            let bucket = if OUT_OF_MEMORY_MARKERS.iter().any(|m| line.contains(m)) {
                self.permanent_gpu_fault = true;
                &mut self.out_of_memory
            } else if super::render::metal_watchdog::is_permanent_gpu_fault(line) {
                self.permanent_gpu_fault = true;
                if line.contains("OutOfMemory") || line.contains("Insufficient Memory") {
                    &mut self.out_of_memory
                } else {
                    continue;
                }
            } else if super::render::metal_watchdog::is_metal_watchdog_text(line) {
                &mut self.metal_watchdog
            } else if let Some(hint) = degradation_hint(line) {
                if let Some(scope) = affected
                    && !self.degraded_warnings[first..]
                        .iter()
                        .any(|w| w["message"] == line)
                {
                    if self.degraded_warnings.len() < MAX_MESSAGES {
                        self.degraded_warnings.push(scope.warning(line, hint));
                    } else {
                        self.truncated = true;
                    }
                }
                &mut self.degraded
            } else {
                continue;
            };
            if bucket.len() < MAX_MESSAGES && !bucket.iter().any(|seen| seen == line) {
                bucket.push(line.to_string());
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Affected {
    Frame(i64),
    Chunk { start: i32, end: i32, step: i32 },
}

impl Affected {
    fn warning(self, message: &str, fix_hint: &str) -> Value {
        match self {
            Self::Frame(frame) => json!({ "frame":frame, "message":message, "fix_hint":fix_hint }),
            Self::Chunk { start, end, step } => json!({
                "frame_start":start, "frame_end":end, "frame_step":step,
                "message":message, "fix_hint":fix_hint,
            }),
        }
    }
}

/// Tag a failed render with `details.metal_watchdog = true` when macOS Metal
/// reported an interactivity watchdog or collateral GPU recovery error (never
/// overriding an OOM or permanent GPU page fault).
fn failed_metal_watchdog(error: CommandError, report: &ConsoleReport) -> CommandError {
    let oom_tagged = error
        .details
        .as_ref()
        .and_then(|d| d.get("gpu_out_of_memory"))
        .and_then(Value::as_bool)
        == Some(true);
    if error.code != ErrorCode::BlenderError
        || oom_tagged
        || report.permanent_gpu_fault
        || !report.out_of_memory.is_empty()
        || super::render::metal_watchdog::is_permanent_gpu_fault(&error.message)
        || !(super::render::metal_watchdog::is_metal_watchdog_error(&error)
            || !report.metal_watchdog.is_empty())
    {
        return error;
    }
    super::render::metal_watchdog::tag_error(error, &report.metal_watchdog)
}

/// Merge a console report into a render result: degraded lines become warnings, allocation
/// failures turn a success into a BLENDER_ERROR that still carries the result in details.
pub(crate) fn apply(
    result: Result<Value, CommandError>,
    report: ConsoleReport,
) -> Result<Value, CommandError> {
    let result = result.map_err(|error| {
        let error = failed_out_of_memory(error, &report);
        failed_metal_watchdog(error, &report)
    });
    if report.is_empty() {
        return result;
    }
    let mut out = result?;
    if !report.metal_watchdog.is_empty()
        && !report.permanent_gpu_fault
        && report.out_of_memory.is_empty()
        && !super::jobs::is_cancelled()
    {
        return Err(super::render::metal_watchdog::tag_error(
            CommandError::new(
                ErrorCode::BlenderError,
                format!(
                    "macOS Metal GPU command buffer error during the render: {}",
                    report.metal_watchdog[0]
                ),
            ),
            &report.metal_watchdog,
        ));
    }
    let mut lines: Vec<String> = report
        .out_of_memory
        .iter()
        .chain(&report.degraded)
        .map(|line| format!("Blender reported during the render: {line}"))
        .collect();
    if !report.degraded_warnings.is_empty() {
        out["degraded_warnings"] = Value::Array(report.degraded_warnings);
    }
    if report.truncated {
        lines.push(format!("Only the first {MAX_MESSAGES} degraded warnings are listed. Check the daemon log for further affected chunks."));
    }
    if let Some(Value::Array(existing)) = out.get_mut("warnings") {
        existing.extend(lines.drain(..).map(Value::String));
    } else if let Some(obj) = out.as_object_mut() {
        obj.insert("warnings".into(), json!(lines));
    }
    if report.out_of_memory.is_empty() {
        return Ok(out);
    }
    Err(CommandError::new(
        ErrorCode::BlenderError,
        format!(
            "GPU memory allocation failed during the render; the image is likely wrong: {}",
            report.out_of_memory[0]
        ),
    )
    .with_hint(OUT_OF_MEMORY_HINT)
    .with_details(json!({
        "gpu_out_of_memory": true,
        "gpu_messages": report.out_of_memory,
        "degraded_messages": report.degraded,
        "result": out,
    })))
}

/// Enforce policy on the finished result, after staging files have been published.
/// Only severe console diagnostics count, never e.g. a CPU fallback or a cache miss.
pub fn strict(mut result: Value, params: &Value) -> Result<Value, CommandError> {
    let Some(first) = result["degraded_warnings"]
        .as_array()
        .and_then(|rows| rows.first())
    else {
        return Ok(result);
    };
    let location = match first.get("frame") {
        Some(frame) => format!("frame {frame}"),
        None => format!(
            "chunk {}..{} (step {})",
            first["frame_start"], first["frame_end"], first["frame_step"]
        ),
    };
    let error = CommandError::new(
        ErrorCode::BlenderError,
        format!(
            "Render degraded at {location} (strict_warnings); files were written: {}",
            first["message"].as_str().unwrap_or_default()
        ),
    )
    .with_hint(first["fix_hint"].as_str().unwrap_or_default());
    if result.get("out_dir").is_some() && !crate::compact::wants_detail(params) {
        crate::compact::compact("render.sequence", params, &mut result);
    }
    let mut details =
        json!({"strict_warnings":true, "degraded_warnings":result["degraded_warnings"]});
    details["result"] = result;
    Err(error.with_details(details))
}

/// Record byte boundaries in the same capture file, not "Fra:" lines: EEVEE's
/// buffered printf can arrive after the next progress line. A run may be only
/// part of the requested range when ba_frames is repairing cache misses.
pub(super) struct Console {
    capture: Option<Capture>,
    chunks: Vec<(std::ops::Range<usize>, Affected)>,
}

impl Console {
    pub(super) fn chunk<T>(&mut self, run: &[i32], step: i32, render: impl FnOnce() -> T) -> T {
        let Some(capture) = &self.capture else {
            return render();
        };
        let start = capture.position();
        let result = render();
        if let (Some(from), Some(to)) = (start, capture.position()) {
            self.chunks.push((
                from..to,
                Affected::Chunk {
                    start: run[0],
                    end: run[run.len() - 1],
                    step,
                },
            ));
        }
        result
    }

    /// Inspect only the latest chunk's captured bytes on an error path so
    /// `render.sequence` can preserve already-completed frames before staging
    /// drops when Metal watchdog text appeared on stderr.
    pub(super) fn last_chunk_has_metal_watchdog(&self) -> bool {
        let Some((range, _)) = self.chunks.last() else {
            return false;
        };
        let Some(capture) = &self.capture else {
            return false;
        };
        let Some(bytes) = capture.slice(range.clone()) else {
            return false;
        };
        let text = String::from_utf8_lossy(&bytes);
        !super::render::metal_watchdog::is_permanent_gpu_fault(&text)
            && super::render::metal_watchdog::is_metal_watchdog_text(&text)
    }
}

static CAPTURE_OWNER: (
    std::sync::Mutex<(Option<std::thread::ThreadId>, usize)>,
    std::sync::Condvar,
) = (std::sync::Mutex::new((None, 0)), std::sync::Condvar::new());

/// Reentrant cross-thread lock guarding process-wide stdout/stderr redirection
/// so concurrent renders cannot interleave `dup2` restore order.
struct CaptureLock;

impl CaptureLock {
    fn acquire() -> Self {
        let me = std::thread::current().id();
        let mut guard = CAPTURE_OWNER.0.lock().unwrap_or_else(|e| e.into_inner());
        while guard.0.is_some() && guard.0 != Some(me) {
            guard = CAPTURE_OWNER
                .1
                .wait(guard)
                .unwrap_or_else(|e| e.into_inner());
        }
        guard.0 = Some(me);
        guard.1 += 1;
        Self
    }
}

impl Drop for CaptureLock {
    fn drop(&mut self) {
        let mut guard = CAPTURE_OWNER.0.lock().unwrap_or_else(|e| e.into_inner());
        guard.1 = guard.1.saturating_sub(1);
        if guard.1 == 0 {
            guard.0 = None;
            CAPTURE_OWNER.1.notify_all();
        }
    }
}

static CYCLES_DENOISER_CHANGES: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static COMPOSITOR_WARNINGS: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Record non-fatal compositor warnings so `run_with_chunks` attaches them to
/// the render response's `warnings` array.
pub(super) fn note_compositor_warnings(warnings: &[String]) {
    if warnings.is_empty() {
        return;
    }
    COMPOSITOR_WARNINGS.with(|slot| {
        let mut buf = slot.borrow_mut();
        for w in warnings {
            if !buf.contains(w) {
                buf.push(w.clone());
            }
        }
    });
}

/// Record that Cycles fell back from OPTIX denoising to OPENIMAGEDENOISE on a
/// non-OPTIX backend so `run_with_chunks` attaches Blender's standard warning.
pub(super) fn note_cycles_denoiser_fallback() {
    CYCLES_DENOISER_CHANGES.fetch_add(1, Ordering::Relaxed);
}

pub(super) fn cycles_denoiser_changes() -> u64 {
    CYCLES_DENOISER_CHANGES.load(Ordering::Relaxed)
}

pub(super) fn run_with_chunks(
    f: impl FnOnce(&mut Console) -> Result<Value, CommandError>,
) -> Result<Value, CommandError> {
    let _lock = CaptureLock::acquire();
    let mut console = Console {
        capture: Capture::start(),
        chunks: Vec::new(),
    };
    let denoiser_changes = cycles_denoiser_changes();
    COMPOSITOR_WARNINGS.with(|slot| slot.borrow_mut().clear());
    let mut result = f(&mut console);
    let comp_warnings = COMPOSITOR_WARNINGS.with(|slot| std::mem::take(&mut *slot.borrow_mut()));
    if !comp_warnings.is_empty()
        && let Ok(out) = &mut result
    {
        if let Some(Value::Array(existing)) = out.get_mut("warnings") {
            for w in &comp_warnings {
                if !existing.iter().any(|v| v.as_str() == Some(w.as_str())) {
                    existing.push(json!(w));
                }
            }
        } else if let Some(obj) = out.as_object_mut() {
            obj.insert("warnings".into(), json!(comp_warnings));
        }
    }
    if cycles_denoiser_changes() != denoiser_changes
        && let Ok(out) = &mut result
    {
        let warning = "Cycles used OPENIMAGEDENOISE for this render because OPTIX denoising requires the OPTIX backend.";
        if let Some(Value::Array(existing)) = out.get_mut("warnings") {
            if !existing.iter().any(|v| v.as_str() == Some(warning)) {
                existing.push(json!(warning));
            }
        } else if let Some(obj) = out.as_object_mut() {
            obj.insert("warnings".into(), json!([warning]));
        }
    }
    let bytes = console.capture.map(Capture::finish).unwrap_or_default();
    let mut report = ConsoleReport::default();
    let mut pos = 0;
    for (range, scope) in console.chunks {
        // A short read should never turn a best-effort diagnostic into a panic.
        if range.start < pos || range.end < range.start || range.end > bytes.len() {
            break;
        }
        report.read(&String::from_utf8_lossy(&bytes[pos..range.start]), None);
        report.read(&String::from_utf8_lossy(&bytes[range.clone()]), Some(scope));
        pos = range.end;
    }
    let frame = result
        .as_ref()
        .ok()
        .and_then(|out| out["frame"].as_i64())
        .map(Affected::Frame);
    report.read(&String::from_utf8_lossy(&bytes[pos..]), frame);
    apply(result, report)
}

/// Run a still or sheet with the console captured. Public so the isolated
/// `tests/render_console_capture.rs` binary can exercise the fd redirection.
pub fn run_captured(
    f: impl FnOnce() -> Result<Value, CommandError>,
) -> Result<Value, CommandError> {
    run_with_chunks(|_| f())
}

/// fds 1 and 2 pointed at a scratch file; restored on finish or drop.
///
/// Blender writes its console text through the C runtime, so the capture is at the CRT's fds 1
/// and 2: `dup`/`dup2` on Unix, `_dup`/`_dup2` on Windows (both reached through libc).
#[cfg(unix)]
struct Capture {
    file: File,
    saved: [libc::c_int; 2],
}

#[cfg(windows)]
struct Capture {
    /// The scratch file as a CRT descriptor, kept for reading the text back.
    fd: libc::c_int,
    saved: [libc::c_int; 2],
}

/// A read-write file in the scratch folder ([`ba_protocol::scratch_dir`]), unlinked as soon as it
/// is open, so nothing is left behind whatever happens to the daemon.
fn scratch_file() -> std::io::Result<File> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = ba_protocol::scratch_dir();
    std::fs::create_dir_all(&dir)?;
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let path = dir.join(format!("render-console-{}-{n}", std::process::id()));
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .owner_only()
        .open(&path)?;
    std::fs::remove_file(&path)?;
    Ok(file)
}

#[cfg(unix)]
impl Capture {
    fn start() -> Option<Self> {
        Self::start_fds(&[(0, 1), (1, 2)])
    }

    fn start_stdout() -> Option<Self> {
        Self::start_fds(&[(0, 1)])
    }

    fn start_fds(targets: &[(usize, libc::c_int)]) -> Option<Self> {
        flush_all();
        let mut capture = Self {
            file: scratch_file().ok()?,
            saved: [-1, -1],
        };
        for &(slot, target) in targets {
            let saved = unsafe { libc::dup(target) };
            if saved < 0 {
                return None;
            }
            capture.saved[slot] = saved;
            if unsafe { libc::dup2(capture.file.as_raw_fd(), target) } < 0 {
                return None;
            }
        }
        Some(capture)
    }

    /// Restore the console and return the captured text.
    fn take(mut self) -> Vec<u8> {
        restore(&mut self.saved);
        let mut bytes = Vec::new();
        if self.file.seek(SeekFrom::Start(0)).is_ok() {
            let _ = self.file.read_to_end(&mut bytes);
        }
        bytes
    }
}

#[cfg(windows)]
impl Capture {
    fn start() -> Option<Self> {
        Self::start_fds(&[(0, 1), (1, 2)])
    }

    fn start_stdout() -> Option<Self> {
        Self::start_fds(&[(0, 1)])
    }

    fn start_fds(targets: &[(usize, libc::c_int)]) -> Option<Self> {
        use std::os::windows::io::{FromRawHandle, IntoRawHandle};
        flush_all();
        let raw = scratch_file().ok()?.into_raw_handle();
        // The CRT owns the handle from here; it closes it with the descriptor.
        let fd =
            unsafe { libc::open_osfhandle(raw as libc::intptr_t, libc::O_RDWR | libc::O_BINARY) };
        if fd < 0 {
            // The CRT did not take it: closing the raw handle is still ours.
            unsafe { drop(std::os::windows::io::OwnedHandle::from_raw_handle(raw)) };
            return None;
        }
        let mut capture = Self {
            fd,
            saved: [-1, -1],
        };
        for &(slot, target) in targets {
            let saved = unsafe { libc::dup(target) };
            if saved < 0 {
                return None;
            }
            capture.saved[slot] = saved;
            if unsafe { libc::dup2(capture.fd, target) } < 0 {
                return None;
            }
        }
        Some(capture)
    }

    /// Restore the console and return the captured text.
    fn take(mut self) -> Vec<u8> {
        restore(&mut self.saved);
        let mut bytes = Vec::new();
        if unsafe { libc::lseek64(self.fd, 0, libc::SEEK_SET) } >= 0 {
            let mut chunk = [0u8; 8192];
            loop {
                let read = unsafe {
                    libc::read(
                        self.fd,
                        chunk.as_mut_ptr().cast(),
                        chunk.len() as libc::c_uint,
                    )
                };
                if read <= 0 {
                    break;
                }
                bytes.extend_from_slice(&chunk[..read as usize]);
            }
        }
        bytes
    }
}

/// Keep the initial draw's diagnostics separate until the caller knows whether it
/// needs a CPU denoise retry. Otherwise an OOM in a discarded draw poisons a valid frame.
pub(super) fn attempt<T>(draw: impl FnOnce() -> T) -> (T, Vec<u8>) {
    let _lock = CaptureLock::acquire();
    let capture = Capture::start();
    let result = draw();
    (result, capture.map(Capture::take).unwrap_or_default())
}

/// Capture only stdout (fd 1) while `f` executes, leaving stderr untouched for
/// daemon logging. Shares the reentrant [`CaptureLock`] with render capture so
/// concurrent `dup2` restores never interleave.
pub(super) fn capture_stdout<T>(f: impl FnOnce() -> T) -> (T, String) {
    let _lock = CaptureLock::acquire();
    let capture = Capture::start_stdout();
    let result = f();
    let bytes = capture.map(Capture::take).unwrap_or_default();
    (result, String::from_utf8_lossy(&bytes).into_owned())
}

impl Capture {
    fn finish(self) -> Vec<u8> {
        let bytes = self.take();
        copy_to_console(&bytes);
        bytes
    }

    fn position(&self) -> Option<usize> {
        flush_all();
        #[cfg(unix)]
        let offset = self.file.metadata().ok()?.len();
        #[cfg(windows)]
        let offset = unsafe { libc::lseek64(self.fd, 0, libc::SEEK_CUR) };
        usize::try_from(offset).ok()
    }

    fn slice(&self, range: std::ops::Range<usize>) -> Option<Vec<u8>> {
        if range.end <= range.start {
            return Some(Vec::new());
        }
        // Cap read to 1 MiB on error paths to keep memory strictly bounded.
        let len = (range.end - range.start).min(1024 * 1024);
        let start = range.end - len;
        flush_all();
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            let mut buf = vec![0u8; len];
            let mut filled = 0;
            while filled < len {
                match self.file.read_at(&mut buf[filled..], (start + filled) as u64) {
                    Ok(0) => break,
                    Ok(n) => filled += n,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => return None,
                }
            }
            buf.truncate(filled);
            Some(buf)
        }
        #[cfg(windows)]
        {
            let cur = unsafe { libc::lseek64(self.fd, 0, libc::SEEK_CUR) };
            if cur < 0 || unsafe { libc::lseek64(self.fd, start as i64, libc::SEEK_SET) } < 0 {
                return None;
            }
            let mut buf = vec![0u8; len];
            let mut filled = 0;
            while filled < len {
                let n = unsafe {
                    libc::read(
                        self.fd,
                        buf[filled..].as_mut_ptr().cast(),
                        (len - filled) as libc::c_uint,
                    )
                };
                if n <= 0 {
                    break;
                }
                filled += n as usize;
            }
            let _ = unsafe { libc::lseek64(self.fd, cur, libc::SEEK_SET) };
            buf.truncate(filled);
            Some(buf)
        }
    }
}

/// Put fds 1 and 2 back and close the descriptors saved for them.
fn restore(saved: &mut [libc::c_int; 2]) {
    flush_all();
    for (slot, target) in [1, 2].into_iter().enumerate() {
        let saved = std::mem::replace(&mut saved[slot], -1);
        if saved >= 0 {
            unsafe {
                libc::dup2(saved, target);
                libc::close(saved);
            }
        }
    }
}

/// The captured text goes to the console (the daemon's stderr) unchanged, as Blender wrote it.
pub(super) fn copy_to_console(bytes: &[u8]) {
    let mut stderr = std::io::stderr();
    let _ = stderr.write_all(bytes);
    let _ = stderr.flush();
}

#[cfg(unix)]
impl Drop for Capture {
    fn drop(&mut self) {
        restore(&mut self.saved);
    }
}

#[cfg(windows)]
impl Drop for Capture {
    fn drop(&mut self) {
        restore(&mut self.saved);
        if self.fd >= 0 {
            unsafe { libc::close(self.fd) };
            self.fd = -1;
        }
    }
}

/// Flush Rust's and C's stdio buffers so nothing crosses the redirection boundary.
fn flush_all() {
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    unsafe {
        libc::fflush(std::ptr::null_mut());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scan(text: &str) -> ConsoleReport {
        let mut report = ConsoleReport::default();
        report.read(text, Some(Affected::Frame(263)));
        report
    }

    const EEVEE_SHADOW_OOM: &str = "Fra:263 Mem:812.00M | Rendering 24 / 24 samples\n\
        Error: Could not allocate shadow atlas. Most likely out of GPU memory.\n\
        Error: Shadow buffer full, may result in missing shadows and lower performance. (4096 / 4096)\n";

    #[test]
    fn scan_splits_allocation_failures_from_degraded_frames() {
        let report = scan(&format!(
            "{EEVEE_SHADOW_OOM}ERROR (gpu.vulkan): Unable to allocate uniform buffer [x]. Most likely an out of memory issue.\n\
             Error: Could not allocate shadow atlas. Most likely out of GPU memory.\n"
        ));
        assert_eq!(
            report.out_of_memory,
            vec![
                "Error: Could not allocate shadow atlas. Most likely out of GPU memory.",
                "ERROR (gpu.vulkan): Unable to allocate uniform buffer [x]. Most likely an out of memory issue.",
            ]
        );
        assert_eq!(report.degraded.len(), 1);
        assert!(report.degraded[0].starts_with("Error: Shadow buffer full"));
        assert!(scan("Fra:1 Saved: '/tmp/a.png'\nRendered 24 samples\n").is_empty());
    }

    #[test]
    fn out_of_memory_turns_success_into_error_with_result() {
        let ok = Ok(json!({"path": "/tmp/f.png", "warnings": []}));
        let err = apply(ok, scan(EEVEE_SHADOW_OOM)).unwrap_err();
        assert_eq!(err.code, ErrorCode::BlenderError);
        assert!(err.message.contains("shadow atlas"), "{}", err.message);
        let details = err.details.unwrap();
        assert_eq!(details["gpu_out_of_memory"], true);
        assert_eq!(details["result"]["degraded_warnings"][0]["frame"], 263);
        assert_eq!(details["result"]["path"], "/tmp/f.png");
        assert_eq!(details["result"]["warnings"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn metal_watchdog_console_lines_tag_errors_and_fail_corrupt_success() {
        let log = r#"04:44.862 cycles | ERROR Command buffer not completed. status = 5. (PSO_GENERIC.integrator_queued_shadow_paths_array): Error Domain=MTLCommandBufferErrorDomain Code=1 "Impacting Interactivity (0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity)""#;
        let report = scan(log);
        assert_eq!(report.metal_watchdog.len(), 1);
        assert!(report.out_of_memory.is_empty());

        let tagged = apply(
            Err(CommandError::new(
                ErrorCode::BlenderError,
                "Error preprocessing guiding passes.",
            )),
            scan(log),
        )
        .unwrap_err();
        assert!(super::super::render::metal_watchdog::is_metal_watchdog_error(
            &tagged
        ));
        assert_eq!(tagged.details.as_ref().unwrap()["metal_watchdog"], true);

        let failed_ok = apply(Ok(json!({"path": "/tmp/f.png"})), scan(log)).unwrap_err();
        assert_eq!(failed_ok.code, ErrorCode::BlenderError);
        assert!(super::super::render::metal_watchdog::is_metal_watchdog_error(
            &failed_ok
        ));

        // OOM + collateral InnocentVictim must stay OOM and NEVER get metal_watchdog.
        let oom_and_victim = format!(
            "Command buffer not completed. status = 5. Error Domain=MTLCommandBufferErrorDomain Code=8 \"Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)\"\n{log}"
        );
        let oom_err = apply(
            Err(CommandError::new(
                ErrorCode::BlenderError,
                "Command buffer failed",
            )),
            scan(&oom_and_victim),
        )
        .unwrap_err();
        assert_eq!(oom_err.details.as_ref().unwrap()["gpu_out_of_memory"], true);
        assert!(!super::super::render::metal_watchdog::is_metal_watchdog_error(&oom_err));
    }
    #[test]
    fn failed_gpu_out_of_memory_gets_a_specific_hint() {
        let failed = Err(CommandError::new(
            ErrorCode::BlenderError,
            "Error: Out of memory in CUDA queue enqueue (integrator_shade_surface)\n",
        ));
        let err = apply(failed, ConsoleReport::default()).unwrap_err();
        assert_eq!(err.code, ErrorCode::BlenderError);
        let hint = err.fix_hint.unwrap();
        assert!(hint.contains("lower resolution or samples"), "{hint}");
        assert!(hint.contains("config.cycles_device CPU"), "{hint}");
        let details = err.details.unwrap();
        assert_eq!(details["gpu_out_of_memory"], true);
        assert!(details.get("free_vram_mib").is_some(), "{details}");
        let lower = apply(
            Err(CommandError::new(
                ErrorCode::BlenderError,
                "Error: out of memory",
            )),
            ConsoleReport::default(),
        )
        .unwrap_err();
        assert!(
            lower
                .fix_hint
                .unwrap()
                .contains("lower resolution or samples")
        );

        // Other failures and already-classified ones keep their hint.
        let other = apply(
            Err(CommandError::new(ErrorCode::BlenderError, "No camera")),
            ConsoleReport::default(),
        )
        .unwrap_err();
        assert!(other.fix_hint.is_none());
        let forwarded = CommandError::new(ErrorCode::BlenderError, "Out of memory")
            .with_hint("worker hint")
            .with_details(json!({"gpu_out_of_memory": true, "worker": 1}));
        let kept = apply(Err(forwarded), ConsoleReport::default()).unwrap_err();
        assert_eq!(kept.fix_hint.as_deref(), Some("worker hint"));
    }

    #[test]
    fn strict_ignores_ordinary_warnings_and_preserves_worker_compaction() {
        let params = json!({"strict_warnings":true, "out_dir":"/frames"});
        let mut out = json!({"warnings":["CPU fallback"],"out_dir":"/frames","frames":[{"frame":3, "is_blank":true}],"chunks":[]});
        assert_eq!(strict(out.clone(), &params).unwrap(), out);
        let mut report = ConsoleReport::default();
        report.read(
            "Error: Too many AOVs",
            Some(Affected::Chunk {
                start: 3,
                end: 3,
                step: 1,
            }),
        );
        out = apply(Ok(out), report).unwrap();
        crate::compact::compact(
            "render.sequence",
            &json!({"strict_warnings":false,"out_dir":"/frames"}),
            &mut out,
        );
        let err = strict(out, &params).unwrap_err();
        assert!(err.message.contains("chunk 3..3"));
        let result = &err.details.unwrap()["result"];
        assert_eq!(result["blank_frames"], json!([3]));
        assert_eq!(result["more"]["params"]["strict_warnings"], true);
        assert_eq!(result["warnings"][0], "CPU fallback");
    }

    #[test]
    fn repeated_warnings_are_bounded_and_say_when_more_chunks_were_affected() {
        let mut report = ConsoleReport::default();
        for frame in 0..=MAX_MESSAGES as i32 {
            report.read(
                "Shadow buffer full",
                Some(Affected::Chunk {
                    start: frame,
                    end: frame,
                    step: 1,
                }),
            );
        }
        let out = apply(Ok(json!({})), report).unwrap();
        assert_eq!(
            out["degraded_warnings"].as_array().unwrap().len(),
            MAX_MESSAGES
        );
        let warnings = out["warnings"].as_array().unwrap();
        assert_eq!(warnings.len(), 2);
        assert!(
            warnings[1]
                .as_str()
                .unwrap()
                .contains("further affected chunks")
        );
    }

    #[test]
    fn degraded_lines_become_warnings() {
        let ok = Ok(json!({"path": "/tmp/f.png"}));
        let out = apply(ok, scan("Error: Too many lights in the scene.\n")).unwrap();
        assert_eq!(
            out["warnings"],
            json!(["Blender reported during the render: Error: Too many lights in the scene."])
        );
        let clean = apply(Ok(json!({"a": 1})), scan("nothing\n")).unwrap();
        assert_eq!(clean, json!({"a": 1}));
    }

    #[test]
    fn optix_to_oidn_fallback_attaches_warning() {
        let out = run_captured(|| {
            note_cycles_denoiser_fallback();
            Ok(json!({"path": "/tmp/f.png", "warnings": []}))
        })
        .unwrap();
        let warnings = out["warnings"].as_array().unwrap();
        assert!(
            warnings
                .iter()
                .any(|w| w.as_str().unwrap_or("").contains("OPENIMAGEDENOISE")),
            "{out}"
        );
    }
}
