//! GPU admission for commands: a command that renders on the GPU takes one machine-wide GPU
//! slot (a machine-wide queue shared with Blood) at its first render and releases it when the command ends.
//!
//! `HandlerRegistry::dispatch` and the daemon's control path wrap every command in
//! [`run_command`]. Render entry points (the raw render calls in render.rs, the GPU shader
//! operators, bake) call [`acquire`]. One slot covers all of one
//! command's renders - the frames of a sequence or a contact sheet share it instead of
//! queueing one by one - and the render commands give it back with [`release_slot`] as soon as
//! their last frame is rendered, so the encode, the image statistics and the files are written
//! without it. It does nothing outside a
//! command, in a GPU-free daemon (unless config.gpu_slots_for_cpu_renders), with
//! config.gpu_slots = 0, when the command already holds its slot, or after [`skip_slot`] (a
//! render.* call with `device`: CPU renders on the CPU and needs no admission).
//!
//! The GPU process owns both its lifetime residency permit and its much
//! shorter render admission. A CPU author never reserves either for it.
//!
//! Waiting is a machine-wide fair queue (`the admission hook`): first come first served within a
//! priority (config.gpu_priority by session), with no deadline. A wait ends when the render is
//! admitted or its command is cancelled ([`cmd_jobs::is_cancelled`]: job.cancel for a background
//! job, the client disconnecting for a synchronous request, or daemon shutdown); that fails it
//! with JOB_CANCELLED. While it waits, its place in the
//! queue and the slots' holders are logged on each change, shown as the job's stage gpu_wait
//! and, for any request, as `gpu_queue` in session.ping ([`waiting`]). The cap
//! (config.gpu_slots) and VRAM headroom (config.gpu_min_free_mib) are read again while waiting.
//!
//! VRAM headroom holds after admission: each render reserves what it may still allocate, the
//! daemon's expected peak ([`expected_peak_mib`]: the highest process VRAM a render here
//! reached, else [`DEFAULT_PEAK_MIB`]) minus what the process already holds, and a render is
//! admitted only while free VRAM minus every reservation minus its own stays at or above
//! config.gpu_min_free_mib (`the admission hook`). While it renders, a sampler lowers the
//! reservation as the process allocates and raises the stored peak. Idle daemons reserve
//! nothing; what they hold is already missing from the card's free VRAM. A session's pool
//! workers are separate processes and are not sampled.
//! After a GPU render the daemon keeps its render data for the next one ([`holds_render_data`]).
//! An idle renderer can release caches for a waiting request ([`vram_pressure`]) or to relieve
//! host memory pressure. ba-daemon decides when, this module reports
//! it ([`note_release`]: `released` in [`state`]).
//! A synchronous request that waits holds the session's actor meanwhile (config.set and scene
//! commands queue behind it; session.ping and config.get still answer). Results of commands that
//! took a slot get `gpu_wait_ms` and a `gpu_slot` object.

use super::jobs as cmd_jobs;
use ba_core::engine_abi::{BaConfig, CommandError, ErrorCode};
use crate::engine_os::vram;
use ba_core::engine_abi::cp_hook::{self, CP_GPU_SLOT_CANCEL, CP_GPU_SLOT_ENQUEUE, CP_GPU_SLOT_POLL, CP_GPU_SLOT_RELEASE, CP_GPU_SLOT_RESERVE_UPDATE, CP_GPU_SLOT_STATES, CP_GPU_SLOT_VRAM_PRESSURE, CP_SESSION_PROBE};
use std::io;
use serde_json::{Map, Value, json};
use std::cell::RefCell;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// GPU module info (backend, vendor, renderer) once session.ping init_gpu has read it.
static GPU_INFO: OnceLock<Value> = OnceLock::new();

/// Keep the GPU module info session.ping init_gpu read, for later [`state`] reports.
pub fn remember_info(info: &Value) {
    let _ = GPU_INFO.set(info.clone());
}

/// Whether the GPU module info has been read, so `backend` can name it.
pub fn info_known() -> bool {
    GPU_INFO.get().is_some()
}

/// This daemon's session id, written into the GPU slot it holds so other processes can name
/// it (ba-daemon sets it at start; in-process library use leaves it unset).
static SESSION: OnceLock<String> = OnceLock::new();

/// The author's session, including when this process holds a GPU replica.
#[cfg(feature = "farm")]
pub fn owner_session() -> Option<&'static str> {
    SESSION.get().map(String::as_str)
}

/// This daemon's life lock, named beside the session in the slot it holds.
static LIFE_LOCK: OnceLock<std::path::PathBuf> = OnceLock::new();

/// Record the session id GPU slots are held under and its daemon's life lock; the first call
/// wins.
pub fn remember_session(session_id: impl Into<String>, life_lock: std::path::PathBuf) {
    let _ = SESSION.set(session_id.into());
    let _ = LIFE_LOCK.set(life_lock);
}

static DAEMON_PROCESS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Mark this process as a `ba-daemon` session host.
pub fn mark_daemon_process() {
    DAEMON_PROCESS.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// True when this process is a `ba-daemon` session (as opposed to an in-process library caller).
pub fn has_daemon_session() -> bool {
    DAEMON_PROCESS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Why this daemon has the GPU or not (config, environment, device probe), set once at start.
static REASON: OnceLock<String> = OnceLock::new();

/// Why GPU initialisation failed, once it did.
static INIT_ERROR: OnceLock<String> = OnceLock::new();

/// Record why this daemon has the GPU or not; the first call wins (ba-daemon's decision over
/// an embedder's default).
pub fn set_reason(reason: impl Into<String>) {
    let _ = REASON.set(reason.into());
}

/// Record a failed GPU initialisation for later [`state`] reports (in reason when the daemon then runs
/// GPU-free).
pub fn remember_init_error(message: impl Into<String>) {
    let _ = INIT_ERROR.set(message.into());
}

/// Author-side capability and the last measured state of the separate
/// renderer. Even status calls must not initialize NVML on an editor.
static RENDERER: Mutex<Option<Value>> = Mutex::new(None);

pub fn renderer_state(mut state: Value, pid: Option<u32>) {
    // The renderer's identity keys task recipes (render_executor::identity), not this report.
    if let Some(map) = state.as_object_mut() {
        map.remove("identity");
    }
    state["worker_pid"] = json!(pid);
    state["authoring_enabled"] = json!(false);
    if !state["reason"].is_string() {
        state["reason"] = json!(REASON.get());
    }
    *RENDERER.lock().unwrap() = Some(state);
}

pub fn state(enabled: bool, compact: bool) -> Value {
    if let Some(mut state) = RENDERER.lock().unwrap_or_else(|e| e.into_inner()).clone() {
        if compact && let Some(map) = state.as_object_mut() {
            map.retain(|k, _| {
                matches!(
                    k.as_str(),
                    "enabled"
                        | "backend"
                        | "renderer"
                        | "cycles_device"
                        | "cycles_kernels"
                        | "worker_pid"
                ) || (k == "reason" && !enabled)
            });
        }
        return state;
    }
    let cycles_device = super::render::last_cycles_device().unwrap_or_else(|| "CPU".into());
    let mut reason = REASON.get().cloned();
    if enabled && let Some(why) = super::render::cycles_device_reason() {
        reason = Some(match reason {
            Some(before) => format!("{before}; {why}"),
            None => why,
        });
    }
    if !enabled {
        if let Some(error) = INIT_ERROR.get() {
            reason = Some(match reason {
                Some(before) => format!("{before}; {error}"),
                None => error.clone(),
            });
        }
        let mut out = json!({"enabled": false, "backend": "NONE", "cycles_device": "CPU"});
        if let Some(reason) = reason {
            out["reason"] = json!(reason);
        }
        return out;
    }
    if let Some(error) = INIT_ERROR.get() {
        return json!({
            "enabled": true,
            "backend": "failed",
            "cycles_device": cycles_device,
            "reason": format!("init failed: {error}"),
        });
    }
    let mut out = Map::new();
    out.insert("enabled".into(), json!(true));
    out.insert("cycles_device".into(), json!(cycles_device));
    let kernels = super::render::cycles_kernels_state();
    if kernels != "none" {
        out.insert("cycles_kernels".into(), json!(kernels));
    }
    if !compact && let Some(reason) = reason {
        out.insert("reason".into(), json!(reason));
    }
    if !compact && let Some(released) = RELEASED.lock().unwrap_or_else(|e| e.into_inner()).clone() {
        out.insert("released".into(), released);
    }
    let Some(Value::Object(info)) = GPU_INFO.get() else {
        out.insert("backend".into(), json!("lazy"));
        return Value::Object(out);
    };
    for (key, value) in info {
        if !compact || key == "backend" || key == "renderer" {
            out.insert(key.clone(), value.clone());
        }
    }
    if !compact && let Some(mib) = own_vram_mib() {
        out.insert("vram_mib".into(), json!(mib));
    }
    Value::Object(out)
}

/// GPU admission settings of one command (None from [`settings`] = no admission).
#[derive(Debug, Clone)]
pub struct Settings {
    slots: usize,
    min_free_mib: u64,
    prefix: PathBuf,
    /// This session's admission priority (config.gpu_priority).
    priority: i32,
    /// config.gpu_slots_for_cpu_renders: renders that stay on the CPU queue like GPU ones.
    cpu_renders: bool,
    /// Free VRAM probe (MiB).
    probe: fn() -> Option<u64>,
    /// This process's VRAM (MiB), for its reservation and stored peak.
    used: fn() -> Option<u64>,
}

/// Admission settings for a command in this daemon, or None when its renders take no slot.
pub fn settings(config: &BaConfig, gpu_engine: bool) -> Option<Settings> {
    settings_for(config, gpu_engine, false)
}

/// [`settings`] for a daemon that is (`pool_worker`) or is not a pool worker: workers render
/// under their session's slot.
pub fn settings_for(config: &BaConfig, gpu_engine: bool, pool_worker: bool) -> Option<Settings> {
    if pool_worker || config.gpu_slots == 0 || !(gpu_engine || config.gpu_slots_for_cpu_renders) {
        return None;
    }
    Some(Settings {
        slots: config.gpu_slots,
        min_free_mib: config.gpu_min_free_mib,
        prefix: crate::engine_os::gpu_slot_prefix(config),
        priority: SESSION
            .get()
            .map_or(0, |session| config.gpu_priority_of(session)),
        cpu_renders: config.gpu_slots_for_cpu_renders,
        probe: system_free_mib,
        used: own_vram_mib,
    })
}

/// The process VRAM (MiB) a render in this daemon is expected to reach before any render here
/// was measured. Measured on an NVIDIA card (driver 620): a 1080p EEVEE scene
/// peaked at 1549 MiB and a heavier one at 2615 MiB in one daemon, and production daemons held
/// 2-3 GB after rendering; 3000 covers them.
pub const DEFAULT_PEAK_MIB: u64 = 3000;

/// How often a holder reads its own VRAM while it renders (one NVML process-list call).
const SAMPLE_EVERY: Duration = Duration::from_millis(250);

/// The highest process VRAM (MiB) this daemon reached while holding a slot; 0 = none measured.
/// The highest rather than the latest: Blender keeps a daemon's textures, shaders and batch
/// caches between renders, and a lighter render after a heavy one would make the latest
/// undersize the next heavy one; a daemon whose GPU caches were freed allocates up to its old
/// peak again.
static PEAK_MIB: AtomicU64 = AtomicU64::new(0);

/// The process VRAM the next render here is expected to reach (MiB).
pub fn expected_peak_mib() -> u64 {
    match PEAK_MIB.load(Ordering::SeqCst) {
        0 => DEFAULT_PEAK_MIB,
        peak => peak,
    }
}

/// This process's VRAM on every GPU (MiB), including a directly managed
/// `ba-cycles-worker` child when recorded in `RENDERER`: 0 when NVML lists it
/// nowhere, None without NVML.
fn own_vram_mib() -> Option<u64> {
    let self_pid = std::process::id();
    let worker_pid = RENDERER
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|s| s["worker_pid"].as_u64())
        .and_then(|p| u32::try_from(p).ok())
        .filter(|&p| p != self_pid);
    crate::engine_os::vram::process_vram_mib().map(|by_pid| {
        let own = by_pid.get(&self_pid).copied().unwrap_or(0);
        let child = worker_pid
            .and_then(|pid| by_pid.get(&pid).copied())
            .unwrap_or(0);
        own.saturating_add(child)
    })
}

fn system_free_mib() -> Option<u64> {
    vram::query_gpu_memory().map(|m| m.free_mib)
}

/// Outcome of the free-VRAM check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VramCheck {
    Off,
    Ok,
    Unknown,
}

impl VramCheck {
    fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Ok => "ok",
            Self::Unknown => "unknown",
        }
    }
}

/// What a request waited for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WaitReason {
    Slot,
    Vram,
}

impl WaitReason {
    fn as_str(self) -> &'static str {
        match self {
            Self::Slot => "slot",
            Self::Vram => "vram",
        }
    }
}

/// An admitted request's VRAM reservation handle.
struct Reservation {
    res_handle: u64,
}

impl Reservation {
    fn update(&self, outstanding_mib: u64) {
        if self.res_handle == 0 {
            return;
        }
        let mut input = Vec::with_capacity(16);
        input.extend_from_slice(&self.res_handle.to_le_bytes());
        input.extend_from_slice(&outstanding_mib.to_le_bytes());
        let _ = cp_hook::call(CP_GPU_SLOT_RESERVE_UPDATE, &input);
    }
}

/// A granted slot plus how it was granted. Dropping it releases the slot in Blood.
struct Admission {
    slot_handle: u64,
    index: usize,
    path: PathBuf,
    slots: usize,
    waited: Duration,
    waited_for: Option<WaitReason>,
    free_mib: Option<u64>,
    others_reserved_mib: Option<u64>,
    vram_check: VramCheck,
    reservation: Option<Arc<Reservation>>,
}

impl Drop for Admission {
    fn drop(&mut self) {
        if self.slot_handle != 0 {
            let _ = cp_hook::call(CP_GPU_SLOT_RELEASE, &self.slot_handle.to_le_bytes());
        }
    }
}

/// One waiting position in the GPU queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Waiting {
    reason: WaitReason,
    position: usize,
    queued: usize,
}

#[derive(Debug)]
enum AcquireError {
    Cancelled {
        waited: Duration,
        waiting_for: WaitReason,
    },
    Io(io::Error),
}

fn push_lp(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(bytes);
}

fn read_lp<'a>(bytes: &'a [u8], pos: &mut usize) -> Option<&'a [u8]> {
    let head = bytes.get(*pos..pos.checked_add(4)?)?;
    let len = u32::from_le_bytes(head.try_into().ok()?) as usize;
    let start = pos.checked_add(4)?;
    let end = start.checked_add(len)?;
    let data = bytes.get(start..end)?;
    *pos = end;
    Some(data)
}

fn out_text(out: &[u8]) -> String {
    String::from_utf8_lossy(out).into_owned()
}

/// While the slot is held, read this process's VRAM every [`SAMPLE_EVERY`]: raise the stored
/// peak and lower the reservation to what the render may still allocate. One last reading after
/// release catches a render shorter than a sample. Ends when the reservation is dropped.
fn sample_while_held(
    reservation: std::sync::Weak<Reservation>,
    peak: u64,
    used: fn() -> Option<u64>,
) {
    let spawned = std::thread::Builder::new()
        .name("gpu-vram-sampler".into())
        .spawn(move || {
            loop {
                std::thread::sleep(SAMPLE_EVERY);
                let held = reservation.upgrade();
                if let Some(mib) = used() {
                    PEAK_MIB.fetch_max(mib, Ordering::SeqCst);
                    if let Some(held) = &held {
                        held.update(peak.saturating_sub(mib));
                    }
                }
                if held.is_none() {
                    return;
                }
            }
        });
    if let Err(error) = spawned {
        eprintln!("[baku] warning: no VRAM sampler for this render: {error}");
    }
}

/// One wait in progress: the thread waiting, when it started, and its last place in the queue
/// ({position, queued, waiting_for, priority, holders}).
struct Wait {
    thread: std::thread::ThreadId,
    started: std::time::Instant,
    row: Value,
}

impl Wait {
    /// The row with `waited_ms` as of now: the place changes only now and then, the time always.
    fn now(&self) -> Value {
        let mut row = self.row.clone();
        row["waited_ms"] = json!(self.started.elapsed().as_millis() as u64);
        row
    }
}

/// The waits in progress in this process, for session.ping and job views while the actor waits
/// (a daemon has one actor thread, so one at most).
static WAITING: Mutex<Vec<Wait>> = Mutex::new(Vec::new());

/// The GPU wait this daemon is in right now ([`WAITING`]), with `waited_ms` up to date.
pub fn waiting() -> Option<Value> {
    let waits = WAITING.lock().unwrap_or_else(|e| e.into_inner());
    waits.first().map(Wait::now)
}

/// The current GPU queue wait row for status snapshots (null when not waiting).
pub fn queue_status() -> Value {
    waiting().unwrap_or(Value::Null)
}

/// Publish (or with None, end) the current thread's wait, which began at `started`.
fn set_waiting(started: std::time::Instant, row: Option<Value>) {
    let thread = std::thread::current().id();
    let mut waits = WAITING.lock().unwrap_or_else(|e| e.into_inner());
    waits.retain(|wait| wait.thread != thread);
    if let Some(row) = row {
        waits.push(Wait {
            thread,
            started,
            row,
        });
    }
}


struct Scope {
    settings: Option<Settings>,
    held: Option<Admission>,
    waited: Duration,
    kernel_compile: Duration,
    report: Option<Map<String, Value>>,
}

thread_local! {
    static SCOPE: RefCell<Option<Scope>> = const { RefCell::new(None) };
}

static VRAM_UNKNOWN_WARNED: AtomicBool = AtomicBool::new(false);

/// A GPU render was admitted here since the daemon last gave its render data back.
static HOLDS_RENDER_DATA: AtomicBool = AtomicBool::new(false);

/// The last time this daemon gave its GPU render data back, for [`state`].
static RELEASED: Mutex<Option<Value>> = Mutex::new(None);

/// Whether this daemon keeps GPU render data from an earlier render (until it gives it back).
pub fn holds_render_data() -> bool {
    HOLDS_RENDER_DATA.load(Ordering::SeqCst)
}

pub fn last_release() -> Value {
    RELEASED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .unwrap_or(Value::Null)
}

/// The most VRAM (MiB) a request waiting for VRAM in this daemon's GPU queue still misses, by
/// the admission test itself (`CP_GPU_SLOT_VRAM_PRESSURE`); None when nobody waits for VRAM, the
/// daemon takes no GPU slots, or the card cannot be read.
pub fn vram_pressure(config: &BaConfig) -> Option<u64> {
    let settings = settings(config, true)?;
    let (has_free, free) = if settings.min_free_mib > 0 {
        match (settings.probe)() {
            Some(value) => (1u8, value),
            None => (0u8, 0u64),
        }
    } else {
        (0u8, 0u64)
    };
    let mut input = Vec::new();
    push_lp(&mut input, settings.prefix.as_os_str().as_encoded_bytes());
    input.extend_from_slice(&settings.min_free_mib.to_le_bytes());
    input.push(has_free);
    input.extend_from_slice(&free.to_le_bytes());
    #[cfg(any(test, feature = "test-hooks"))]
    crate::test_cp_hook::ensure();
    let (rc, out) = cp_hook::call(CP_GPU_SLOT_VRAM_PRESSURE, &input)?;
    if rc != 0 {
        return None;
    }
    if out.len() >= 8 {
        let value = u64::from_le_bytes(out[0..8].try_into().ok()?);
        return (value > 0).then_some(value);
    }
    out.first().is_some_and(|&b| b != 0).then_some(1)
}

/// Record that this daemon gave its render data back: `freed_mib` of VRAM (None when it
/// cannot be measured) in `elapsed_ms`, while a request waited for `missing_mib`.
pub fn note_release(freed_mib: Option<u64>, elapsed_ms: f64, missing_mib: u64) {
    HOLDS_RENDER_DATA.store(false, Ordering::SeqCst);
    let at_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64);
    *RELEASED.lock().unwrap_or_else(|e| e.into_inner()) = Some(json!({
        "at_ms": at_ms,
        "freed_mib": freed_mib,
        "elapsed_ms": (elapsed_ms * 100.0).round() / 100.0,
        "missing_mib": missing_mib,
    }));
}

/// This process's VRAM (MiB): 0 when NVML lists it nowhere, None without NVML.
pub fn process_vram_mib() -> Option<u64> {
    own_vram_mib()
}

/// Only one clock runs at a time. A slot or compilation wait interrupts
/// the enclosing render clock so the summary never counts time twice.
#[derive(Clone, Copy, PartialEq, Eq)]
enum WaitKind {
    Render,
    Slot,
    Kernels,
}

#[derive(Default, Clone, Copy)]
struct WaitTimes {
    rendering: bool,
    renders: Duration,
    slots: Duration,
    kernels: Duration,
    active: Option<(WaitKind, Instant)>,
}

impl WaitTimes {
    fn finish(&mut self, now: Instant) {
        if let Some((kind, start)) = self.active.take() {
            let elapsed = now.saturating_duration_since(start);
            match kind {
                WaitKind::Render => self.renders += elapsed,
                WaitKind::Slot => self.slots += elapsed,
                WaitKind::Kernels => self.kernels += elapsed,
            }
        }
    }
}

/// The watcher and actor see the same clock, including an in-progress wait.
#[derive(Default)]
pub struct AdmissionWait(Mutex<WaitTimes>);

impl AdmissionWait {
    fn snapshot(&self) -> WaitTimes {
        let mut times = *self.0.lock().unwrap_or_else(|e| e.into_inner());
        times.finish(Instant::now());
        times
    }

    pub fn total(&self) -> Duration {
        let times = self.snapshot();
        times.slots + times.kernels + times.renders
    }

    pub fn slot_wait(&self) -> Duration {
        self.snapshot().slots
    }

    pub fn kernel_compile(&self) -> Duration {
        self.snapshot().kernels
    }

    fn set(&self, active: Option<(WaitKind, Instant)>) {
        let mut times = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let now = active.map_or_else(Instant::now, |(_, start)| start);
        times.finish(now);
        times.active = active.or_else(|| times.rendering.then_some((WaitKind::Render, now)));
    }

    pub fn render_time(&self) -> Duration {
        self.snapshot().renders
    }

    pub fn is_active(&self) -> bool {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active
            .is_some()
    }
}

/// Pause only the script budget, including during a blocking local render
/// or renderer IPC. Cancellation and the renderer's watchdog remain live.
pub(super) struct RenderClock(Option<std::sync::Arc<AdmissionWait>>);

pub(super) fn render_clock(start: Instant) -> RenderClock {
    let meter = METER.with_borrow(|m| m.clone()).filter(|meter| {
        let mut times = meter.0.lock().unwrap_or_else(|e| e.into_inner());
        if times.rendering {
            return false;
        }
        times.rendering = true;
        times.active = Some((WaitKind::Render, start));
        true
    });
    RenderClock(meter)
}

impl Drop for RenderClock {
    fn drop(&mut self) {
        if let Some(meter) = &self.0 {
            let mut times = meter.0.lock().unwrap_or_else(|e| e.into_inner());
            times.finish(Instant::now());
            times.rendering = false;
        }
    }
}

thread_local! {
    /// The meter of the run on this thread, if any ([`with_admission_wait`]).
    static METER: RefCell<Option<std::sync::Arc<AdmissionWait>>> = const { RefCell::new(None) };
}

pub const KERNEL_COMPILE: &str = "kernel_compile";

/// Propagate a render lane's wait to the author's script budget. Only slot
/// waits have a queue position. Drop clears both on cancellation or IPC loss.
#[derive(Default)]
pub struct RendererWait(Option<(WaitKind, Instant)>);

impl RendererWait {
    pub fn update(&mut self, row: Option<Value>) {
        self.progress("", row);
    }

    pub fn progress(&mut self, stage: &str, row: Option<Value>) {
        self.progress_at(stage, row, Instant::now());
    }

    pub(super) fn progress_at(&mut self, stage: &str, row: Option<Value>, now: Instant) {
        let kind = if stage == KERNEL_COMPILE {
            Some(WaitKind::Kernels)
        } else {
            row.as_ref().map(|_| WaitKind::Slot)
        };
        if self.0.map(|(kind, _)| kind) != kind {
            if let Some((WaitKind::Slot, start)) = self.0 {
                set_waiting(start, None);
            }
            self.0 = kind.map(|kind| (kind, now));
            METER.with_borrow(|meter| {
                if let Some(meter) = meter {
                    meter.set(self.0);
                }
            });
        }
        if let Some((WaitKind::Slot, start)) = self.0 {
            set_waiting(start, row);
        }
    }
}
impl Drop for RendererWait {
    fn drop(&mut self) {
        self.update(None)
    }
}

/// Metal warms asynchronously. Wait before taking a slot, while its state
/// still distinguishes compilation from real frame work. A failed warm-up
/// leaves the ordinary render path responsible for reporting device errors.
pub(super) fn wait_for_kernels() -> Result<(), CommandError> {
    if super::render::cycles_kernels_state() != "compiling" {
        return Ok(());
    }
    let start = std::time::Instant::now();
    let mut wait = RendererWait::default();
    wait.progress_at(KERNEL_COMPILE, None, start);
    cmd_jobs::stage(KERNEL_COMPILE);
    while super::render::cycles_kernels_state() == "compiling" {
        if cmd_jobs::is_cancelled() {
            return Err(CommandError::new(
                ErrorCode::JobCancelled,
                "Cancelled waiting for Cycles kernels",
            ));
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    drop(wait);
    let waited = start.elapsed();
    crate::phases::wait(waited, true);
    SCOPE.with_borrow_mut(|scope| {
        if let Some(scope) = scope {
            scope.kernel_compile += waited;
        }
    });
    cmd_jobs::stage("running");
    Ok(())
}

/// Run `f` with `meter` counting this thread's GPU admission waits.
pub fn with_admission_wait<T>(meter: std::sync::Arc<AdmissionWait>, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<std::sync::Arc<AdmissionWait>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            METER.with(|m| *m.borrow_mut() = self.0.take());
        }
    }
    let _restore = Restore(METER.with(|m| m.borrow_mut().replace(meter)));
    f()
}

/// Clears the scope even if the handler panics.
struct ScopeGuard;

impl Drop for ScopeGuard {
    fn drop(&mut self) {
        SCOPE.with(|s| s.borrow_mut().take());
    }
}

/// Run one command with GPU admission. The slot the command took (if any) is released when
/// `f` returns, and an object result gets `gpu_wait_ms` and `gpu_slot`. Nested calls run
/// inside the outer command's scope.
pub fn run_command(
    settings: Option<Settings>,
    f: impl FnOnce() -> Result<Value, CommandError>,
) -> Result<Value, CommandError> {
    if SCOPE.with(|s| s.borrow().is_some()) {
        return f();
    }
    SCOPE.with(|s| {
        *s.borrow_mut() = Some(Scope {
            settings,
            held: None,
            waited: Duration::ZERO,
            kernel_compile: Duration::ZERO,
            report: None,
        })
    });
    let guard = ScopeGuard;
    let mut result = f();
    let scope = SCOPE.with(|s| s.borrow_mut().take());
    drop(guard);
    let Some(mut scope) = scope else {
        return result;
    };
    drop(scope.held.take());
    if let Ok(Value::Object(map)) = &mut result {
        let ms = |duration: Duration| json!((duration.as_secs_f64() * 1e6).round() / 1000.0);
        if !scope.kernel_compile.is_zero() {
            map.insert("kernel_compile_ms".into(), ms(scope.kernel_compile));
        }
        if let Some(report) = scope.report {
            map.insert("gpu_wait_ms".into(), ms(scope.waited));
            map.insert("gpu_slot".into(), Value::Object(report));
        }
    }
    result
}

/// Ensure GPU slot admission settings are active for `f`, including when an
/// outer `run_command` scope was opened on a CPU-author `NativeEngine`
/// (`settings: None`) before routing a local Cycles render directly to its
/// isolated `ba-cycles-worker` child. Restores the outer scope's prior
/// `settings` on exit while keeping any acquired slot report so the outer
/// `run_command` emits `gpu_wait_ms` and `gpu_slot`.
pub fn run_with_gpu_settings(
    settings: Option<Settings>,
    f: impl FnOnce() -> Result<Value, CommandError>,
) -> Result<Value, CommandError> {
    let installed = SCOPE.with(|s| {
        let mut borrow = s.borrow_mut();
        let scope = borrow.as_mut()?;
        if scope.settings.is_none() {
            scope.settings = settings.clone();
            Some(true)
        } else {
            Some(false)
        }
    });
    match installed {
        None => run_command(settings, f),
        Some(false) => f(),
        Some(true) => {
            struct Restore;
            impl Drop for Restore {
                fn drop(&mut self) {
                    SCOPE.with(|s| {
                        if let Some(scope) = s.borrow_mut().as_mut() {
                            scope.settings = None;
                        }
                    });
                }
            }
            let _restore = Restore;
            f()
        }
    }
}

/// This command's renders do not use the GPU, so they take no slot and never queue for
/// admission, and the result carries no gpu_slot. The one place for that rule: call it from
/// wherever it is decided that the rendering runs on the CPU (render.* `device`: CPU, a Cycles
/// render whose compute device is the CPU, in a GPU session or because there is none). A slot
/// already in hand is kept until the command ends.
pub fn skip_slot() {
    SCOPE.with(|s| {
        if let Some(scope) = s.borrow_mut().as_mut() {
            scope.settings = None;
        }
    });
}

/// Whether this machine asks renders that stay on the CPU to queue for a GPU slot like the
/// GPU ones (config.gpu_slots_for_cpu_renders). A caller that decided to render on the CPU
/// asks this before [`skip_slot`], so the setting keeps its meaning; a per-call `device`: CPU
/// overrides it, because that parameter promises not to wait.
pub fn cpu_renders_queue() -> bool {
    SCOPE.with(|s| {
        s.borrow()
            .as_ref()
            .and_then(|scope| scope.settings.as_ref())
            .is_some_and(|settings| settings.cpu_renders)
    })
}

/// Give the command's GPU slot back now: its rendering is done, so the result's encode, stats
/// and files are written without holding the GPU. The result still reports the slot it had and
/// how long it queued. Call it after the command's last render; another render after it queues
/// for admission again.
pub fn release_slot() {
    SCOPE.with(|s| {
        if let Some(scope) = s.borrow_mut().as_mut() {
            drop(scope.held.take());
        }
    });
}

/// Take a GPU slot for the rest of the current command, queueing until one is free.
pub fn acquire() -> Result<(), CommandError> {
    let pending = SCOPE.with(|s| match s.borrow().as_ref() {
        // A slot in hand covers the command's renders until [`release_slot`]. A render after a
        // release queues again rather than rendering unadmitted.
        Some(scope) if scope.held.is_none() => scope.settings.clone(),
        _ => None,
    });
    acquire_with(pending)
}

/// The editor can be CPU-only while the script invokes a wgpu solver.
/// Borrow an existing slot, or release our own before a subsequent render
/// dispatches to a separate process (which must acquire its own slot).
pub(super) struct SolverSlot(bool);

impl Drop for SolverSlot {
    fn drop(&mut self) {
        if self.0 {
            release_slot();
        }
    }
}

pub(super) fn solver_slot(config: &BaConfig) -> Result<SolverSlot, CommandError> {
    if SCOPE.with(|s| {
        s.borrow()
            .as_ref()
            .is_some_and(|scope| scope.held.is_some())
    }) {
        return Ok(SolverSlot(false));
    }
    acquire_with(settings(config, true))?;
    Ok(SolverSlot(true))
}

fn slot_handle_request(settings: &Settings) -> Result<u64, AcquireError> {
    let expected_mib = expected_peak_mib().saturating_sub((settings.used)().unwrap_or(0));
    let request = json!({
        "slots": settings.slots,
        "min_free_mib": settings.min_free_mib,
        "prefix": settings.prefix.to_string_lossy(),
        "holder": SESSION.get().cloned(),
        "holder_lock": LIFE_LOCK.get().map(|p| crate::engine_os::display_path(p)),
        "priority": settings.priority,
        "expected_mib": expected_mib,
        "refresh_ms": 0u64,
    });
    let input = serde_json::to_vec(&request)
        .map_err(|e| AcquireError::Io(io::Error::other(e.to_string())))?;
    let Some((rc, out)) = cp_hook::call(CP_GPU_SLOT_ENQUEUE, &input) else {
        return Err(AcquireError::Io(io::Error::other("GPU slot hook unavailable")));
    };
    if rc != 0 {
        return Err(AcquireError::Io(io::Error::other(out_text(&out))));
    }
    let bytes: [u8; 8] = out
        .get(0..8)
        .and_then(|b| b.try_into().ok())
        .ok_or_else(|| AcquireError::Io(io::Error::other("malformed GPU slot enqueue reply")))?;
    Ok(u64::from_le_bytes(bytes))
}

struct Waiter {
    handle: u64,
    active: bool,
}

impl Waiter {
    fn consume(&mut self) {
        self.active = false;
    }
}

impl Drop for Waiter {
    fn drop(&mut self) {
        if self.active && self.handle != 0 {
            let _ = cp_hook::call(CP_GPU_SLOT_CANCEL, &self.handle.to_le_bytes());
        }
    }
}

fn acquire_via_hook(
    settings: &Settings,
    mut on_wait: impl FnMut(Waiting),
) -> Result<Admission, AcquireError> {
    let started = Instant::now();
    let handle = slot_handle_request(settings)?;
    let mut waiter = Waiter {
        handle,
        active: true,
    };
    let mut waiting_for: Option<WaitReason> = None;
    let mut last: Option<Waiting> = None;
    loop {
        if cmd_jobs::is_cancelled() {
            return Err(AcquireError::Cancelled {
                waited: started.elapsed(),
                waiting_for: waiting_for.unwrap_or(WaitReason::Slot),
            });
        }
        let (has_free, free) = if settings.min_free_mib > 0 {
            match (settings.probe)() {
                Some(value) => (1u8, value),
                None => (0u8, 0u64),
            }
        } else {
            (0u8, 0u64)
        };
        let mut input = Vec::with_capacity(17);
        input.extend_from_slice(&waiter.handle.to_le_bytes());
        input.push(has_free);
        input.extend_from_slice(&free.to_le_bytes());
        let (rc, out) = cp_hook::call(CP_GPU_SLOT_POLL, &input)
            .ok_or_else(|| AcquireError::Io(io::Error::other("GPU slot hook unavailable")))?;
        if rc != 0 {
            return Err(AcquireError::Io(io::Error::other(out_text(&out))));
        }
        let Some((&tag, rest)) = out.split_first() else {
            return Err(AcquireError::Io(io::Error::other(
                "malformed GPU slot poll reply",
            )));
        };
        let mut pos = 0usize;
        let payload = read_lp(rest, &mut pos)
            .ok_or_else(|| AcquireError::Io(io::Error::other("malformed GPU slot poll payload")))?;
        let value: Value = serde_json::from_slice(payload)
            .map_err(|e| AcquireError::Io(io::Error::other(e.to_string())))?;
        match tag {
            0 => {
                let reason = match value.get("reason").and_then(Value::as_str) {
                    Some("vram") => WaitReason::Vram,
                    _ => WaitReason::Slot,
                };
                let waiting = Waiting {
                    reason,
                    position: value.get("position").and_then(Value::as_u64).unwrap_or(1) as usize,
                    queued: value.get("queued").and_then(Value::as_u64).unwrap_or(1) as usize,
                };
                waiting_for = Some(waiting.reason);
                if last != Some(waiting) {
                    last = Some(waiting);
                    on_wait(waiting);
                }
                let sleep_ms = value
                    .get("sleep_ms")
                    .and_then(Value::as_u64)
                    .unwrap_or(20)
                    .clamp(20, 100);
                let end = Instant::now() + Duration::from_millis(sleep_ms);
                while Instant::now() < end {
                    if cmd_jobs::is_cancelled() {
                        break;
                    }
                    let left = end.saturating_duration_since(Instant::now());
                    std::thread::sleep(left.min(Duration::from_millis(20)));
                }
            }
            1 => {
                waiter.consume();
                let slot_handle = value.get("slot_handle").and_then(Value::as_u64).unwrap_or(0);
                let res_handle = value.get("res_handle").and_then(Value::as_u64).unwrap_or(0);
                let index = value.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let path = PathBuf::from(value.get("path").and_then(Value::as_str).unwrap_or(""));
                let slots = value
                    .get("slots")
                    .and_then(Value::as_u64)
                    .unwrap_or(settings.slots as u64) as usize;
                let waited_for = match value.get("waited_for").and_then(Value::as_str) {
                    Some("slot") => Some(WaitReason::Slot),
                    Some("vram") => Some(WaitReason::Vram),
                    _ => None,
                };
                let free_mib = value.get("free_mib").and_then(Value::as_u64);
                let vram_check = match value.get("vram_check").and_then(Value::as_str) {
                    Some("ok") => VramCheck::Ok,
                    Some("unknown") => VramCheck::Unknown,
                    _ => VramCheck::Off,
                };
                let others_reserved_mib = value.get("others_reserved_mib").and_then(Value::as_u64);
                let has_reservation = value
                    .get("has_reservation")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                    && res_handle != 0;
                let reservation = has_reservation.then(|| {
                    Arc::new(Reservation {
                        res_handle,
                    })
                });
                return Ok(Admission {
                    slot_handle,
                    index,
                    path,
                    slots,
                    waited: started.elapsed(),
                    waited_for,
                    free_mib,
                    others_reserved_mib,
                    vram_check,
                    reservation,
                });
            }
            _ => {
                return Err(AcquireError::Io(io::Error::other(
                    "unknown GPU slot poll reply tag",
                )));
            }
        }
    }
}

fn acquire_with(pending: Option<Settings>) -> Result<(), CommandError> {
    let Some(settings) = pending else {
        return Ok(());
    };
    #[cfg(any(test, feature = "test-hooks"))]
    crate::test_cp_hook::ensure();
    if !cp_hook::is_installed() {
        return Ok(());
    }
    let expected_mib = expected_peak_mib().saturating_sub((settings.used)().unwrap_or(0));
    let peak = expected_peak_mib();
    let started = std::time::Instant::now();
    let meter = METER.with(|m| m.borrow().clone());
    if let Some(meter) = &meter {
        meter.set(Some((WaitKind::Slot, started)));
    }
    let mut waited = false;
    let mut wait_rows = WaitSink {
        started,
        settings: &settings,
        waited: &mut waited,
    };
    let result = acquire_via_hook(&settings, |waiting| wait_rows.on_wait(waiting));
    if let Some(meter) = &meter {
        meter.set(None);
    }
    set_waiting(started, None);
    let admission = match result {
        Ok(admission) => {
            if waited {
                cmd_jobs::stage("running");
            }
            admission
        }
        Err(error) => return Err(acquire_error(error, &settings)),
    };
    let mut warnings = Vec::new();
    if admission.vram_check == VramCheck::Unknown
        && !VRAM_UNKNOWN_WARNED.swap(true, Ordering::SeqCst)
    {
        let message = format!(
            "Free VRAM could not be measured (GPU memory probe: {}; only NVIDIA via NVML is supported), so gpu_min_free_mib ({} MiB) is not checked before renders; GPU slots still apply.",
            vram::backend().name(),
            settings.min_free_mib
        );
        eprintln!("[baku] warning: {message}");
        warnings.push(json!({"code": "VRAM_UNKNOWN", "message": message}));
    }
    let report = json!({
        "slot": admission.index,
        "slots": admission.slots,
        "lock": admission.path,
        "waited_for": admission.waited_for.map(|r| r.as_str()),
        "min_free_mib": settings.min_free_mib,
        "free_vram_mib": admission.free_mib,
        "reserved_mib": admission.reservation.as_ref().map(|_| expected_mib),
        "others_reserved_mib": admission.others_reserved_mib,
        "vram_check": admission.vram_check.as_str(),
        "warnings": warnings,
    });
    if let Some(reservation) = &admission.reservation {
        sample_while_held(Arc::downgrade(reservation), peak, settings.used);
    }
    HOLDS_RENDER_DATA.store(true, Ordering::SeqCst);
    crate::phases::wait(admission.waited, false);
    SCOPE.with(|s| {
        if let Some(scope) = s.borrow_mut().as_mut() {
            scope.waited += admission.waited;
            if let Value::Object(report) = report {
                scope.report = Some(report);
            }
            scope.held = Some(admission);
        }
    });
    Ok(())
}

struct WaitSink<'a> {
    started: std::time::Instant,
    settings: &'a Settings,
    waited: &'a mut bool,
}

impl WaitSink<'_> {
    fn on_wait(&mut self, waiting: Waiting) {
        set_waiting(self.started, Some(note_wait(waiting, self.settings)));
        cmd_jobs::stage("gpu_wait");
        *self.waited = true;
    }
}

/// Who holds the GPU slots right now, for the waiting log and gpu_queue.
fn holders(settings: &Settings, probe_sessions: bool) -> Vec<Value> {
    let own = SESSION.get().map(String::as_str);
    #[cfg(any(test, feature = "test-hooks"))]
    crate::test_cp_hook::ensure();
    let states = if cp_hook::is_installed() {
        let mut input = Vec::new();
        push_lp(&mut input, settings.prefix.as_os_str().as_encoded_bytes());
        input.extend_from_slice(&(settings.slots as u32).to_le_bytes());
        cp_hook::call(CP_GPU_SLOT_STATES, &input)
            .and_then(|(rc, out)| (rc == 0).then(|| serde_json::from_slice::<Value>(&out).ok()).flatten())
    } else {
        None
    };
    let Some(Value::Array(states)) = states else {
        return Vec::new();
    };
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64());
    let mut rows: Vec<Map<String, Value>> = states
        .iter()
        .filter_map(|state| {
            let taken = state
                .get("taken")
                .and_then(Value::as_bool)
                .or_else(|| state.get("held").and_then(Value::as_bool))
                .unwrap_or(false);
            if !taken {
                return None;
            }
            let mut row = Map::new();
            let index = state.get("index").and_then(Value::as_u64).unwrap_or(0);
            row.insert("slot".into(), json!(index));
            let holder = state.get("holder").filter(|v| !v.is_null());
            let holder_obj = holder.filter(|v| v.is_object());
            let pid = holder_obj
                .and_then(|h| h.get("pid"))
                .or_else(|| state.get("pid"))
                .and_then(Value::as_u64)
                .or_else(|| holder.and_then(Value::as_u64));
            if let Some(pid) = pid {
                row.insert("pid".into(), json!(pid));
            }
            let held_s = holder_obj
                .and_then(|h| h.get("held_s"))
                .or_else(|| state.get("held_s"))
                .and_then(Value::as_u64)
                .or_else(|| {
                    let started_at = holder_obj
                        .and_then(|h| h.get("started_at"))
                        .or_else(|| state.get("started_at"))
                        .and_then(Value::as_f64)?;
                    Some((now - started_at).max(0.0).floor() as u64)
                });
            if let Some(held) = held_s {
                row.insert("held_s".into(), json!(held));
            }
            let session = holder_obj
                .and_then(|h| h.get("session"))
                .or_else(|| state.get("session"))
                .and_then(Value::as_str)
                .map(str::to_owned)
                .or_else(|| holder.and_then(Value::as_str).map(str::to_owned));
            if let Some(session) = session {
                row.insert("session_id".into(), json!(session));
                if Some(session.as_str()) == own {
                    row.insert("self".into(), json!(true));
                }
            }
            Some(row)
        })
        .collect();
    if probe_sessions {
        let names: Vec<(usize, String)> = rows
            .iter()
            .enumerate()
            .filter(|(_, row)| !row.contains_key("self"))
            .filter_map(|(index, row)| Some((index, row.get("session_id")?.as_str()?.to_string())))
            .collect();
        for (index, status) in probe_holders(&names) {
            let row = &mut rows[index];
            if let Some(idle) = status.idle_seconds {
                row.insert("idle_seconds".into(), json!(idle));
            }
            if let Some(gpu) = status.gpu {
                row.insert("gpu".into(), gpu);
            }
        }
    }
    rows.into_iter().map(Value::Object).collect()
}

/// Longest a holder's session probe may take.
const HOLDER_PROBE: Duration = Duration::from_millis(300);

struct HolderStatus {
    idle_seconds: Option<f64>,
    gpu: Option<Value>,
}

/// Each holder's idle seconds and GPU state, probed through the supervisor hook.
fn probe_holders(names: &[(usize, String)]) -> Vec<(usize, HolderStatus)> {
    #[cfg(any(test, feature = "test-hooks"))]
    crate::test_cp_hook::ensure();
    if names.is_empty() || !cp_hook::is_installed() {
        return Vec::new();
    }
    let root = ba_core::engine_abi::platform::runtime_dir();
    let timeout_ms = HOLDER_PROBE.as_millis() as u64;
    std::thread::scope(|scope| {
        let probes: Vec<_> = names
            .iter()
            .map(|(index, session)| {
                let root = &root;
                scope.spawn(move || {
                    let mut input = Vec::new();
                    push_lp(&mut input, root.as_os_str().as_encoded_bytes());
                    push_lp(&mut input, session.as_bytes());
                    input.extend_from_slice(&timeout_ms.to_le_bytes());
                    let (rc, out) = cp_hook::call(CP_SESSION_PROBE, &input)?;
                    if rc != 0 {
                        return None;
                    }
                    let (&tag, rest) = out.split_first()?;
                    if tag != 1 {
                        return None;
                    }
                    let mut pos = 0usize;
                    let payload = read_lp(rest, &mut pos)?;
                    let value: Value = serde_json::from_slice(payload).ok()?;
                    Some((
                        *index,
                        HolderStatus {
                            idle_seconds: value.get("idle_seconds").and_then(Value::as_f64),
                            gpu: value.get("gpu").filter(|v| !v.is_null()).cloned(),
                        },
                    ))
                })
            })
            .collect();
        probes
            .into_iter()
            .filter_map(|probe| probe.join().ok().flatten())
            .collect()
    })
}

/// holders in one line for a message.
fn holders_text(rows: &[Value]) -> String {
    let parts: Vec<String> = rows
        .iter()
        .map(|row| {
            let mut text = format!("slot {}", row["slot"]);
            if let Some(session) = row.get("session_id").and_then(Value::as_str) {
                text.push_str(&format!(" session '{session}'"));
            }
            let mut facts = Vec::new();
            if let Some(pid) = row.get("pid") {
                facts.push(format!("pid {pid}"));
            }
            if let Some(held) = row.get("held_s") {
                facts.push(format!("held {held} s"));
            }
            if let Some(idle) = row.get("idle_seconds") {
                facts.push(format!("idle {idle} s"));
            }
            if facts.is_empty() {
                facts.push("holder unknown".into());
            }
            format!("{text} ({})", facts.join(", "))
        })
        .collect();
    parts.join("; ")
}

/// Log where a waiting render stands and who holds the slots.
fn note_wait(waiting: Waiting, settings: &Settings) -> Value {
    let held = holders(settings, false);
    let who = if held.is_empty() {
        "no holder recorded".to_string()
    } else {
        holders_text(&held)
    };
    let place = match waiting.reason {
        WaitReason::Slot => format!(
            "queued for a GPU slot at {} of {} (priority {}, cap {})",
            waiting.position, waiting.queued, settings.priority, settings.slots
        ),
        WaitReason::Vram => format!(
            "first in the queue at {} of {}, waiting until {} MiB of VRAM stay free beyond the running renders' reservations (config.gpu_min_free_mib)",
            waiting.position, waiting.queued, settings.min_free_mib
        ),
    };
    eprintln!(
        "[baku] {place}, until admitted or cancelled ({}-<n>.lock): {who}",
        settings.prefix.display()
    );
    json!({
        "waiting_for": waiting.reason.as_str(),
        "position": waiting.position,
        "queued": waiting.queued,
        "priority": settings.priority,
        "holders": held,
    })
}

fn acquire_error(error: AcquireError, settings: &Settings) -> CommandError {
    let prefix = settings.prefix.display();
    match error {
        AcquireError::Cancelled {
            waited,
            waiting_for,
        } => {
            let by = if cmd_jobs::request_gone() {
                "the client disconnected"
            } else if cmd_jobs::stopping() {
                "the daemon is shutting down"
            } else {
                "job.cancel"
            };
            CommandError::new(
                ErrorCode::JobCancelled,
                format!(
                    "Cancelled ({by}) while waiting {} ms for a GPU {}",
                    waited.as_millis(),
                    waiting_for.as_str()
                ),
            )
            .with_details(json!({
                "gpu_wait_ms": waited.as_millis() as u64,
                "waiting_for": waiting_for.as_str(),
                "cancelled_by": by,
            }))
        }
        AcquireError::Io(error) => CommandError::new(
            ErrorCode::InternalError,
            format!("Cannot lock a GPU slot or queue file under {prefix}: {error}"),
        )
        .with_hint("Check that config.gpu_slot_prefix points into a writable directory."),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_state_says_whether_the_session_has_the_gpu() {
        assert_eq!(
            state(false, true),
            json!({"enabled": false, "backend": "NONE", "cycles_device": "CPU"})
        );
        assert_eq!(
            state(true, false),
            json!({"enabled": true, "backend": "lazy", "cycles_device": "CPU"})
        );
        set_reason("config gpu=false");
        assert_eq!(
            state(false, true),
            json!({"enabled": false, "backend": "NONE", "cycles_device": "CPU", "reason": "config gpu=false"})
        );
        remember_info(
            &json!({"backend": "VULKAN", "vendor": "V", "renderer": "R", "version": "1"}),
        );
        assert_eq!(
            state(true, true),
            json!({"enabled": true, "backend": "VULKAN", "renderer": "R", "cycles_device": "CPU"})
        );
        assert_eq!(state(true, false)["vendor"], "V");
        assert_eq!(state(false, false)["backend"], "NONE");
        assert!(info_known());
    }

    #[test]
    fn settings_follow_config_and_gpu_mode() {
        let config = BaConfig::default();
        assert_eq!(config.gpu_slots, 2);
        assert!(
            settings_for(&config, false, false).is_none(),
            "GPU-free renders take no slot"
        );
        let gpu = settings_for(&config, true, false).expect("GPU session takes slots");
        assert_eq!(gpu.slots, 2);
        assert_eq!(gpu.prefix, crate::engine_os::default_gpu_slot_prefix());
        assert!(
            settings_for(&config, true, true).is_none(),
            "pool workers render under their session's slot"
        );
        let cpu = BaConfig {
            gpu_slots_for_cpu_renders: true,
            gpu_slot_prefix: Some(PathBuf::from("/x/slot")),
            ..BaConfig::default()
        };
        assert_eq!(
            settings_for(&cpu, false, false).unwrap().prefix,
            PathBuf::from("/x/slot")
        );
        let off = BaConfig {
            gpu_slots: 0,
            ..BaConfig::default()
        };
        assert!(settings_for(&off, true, false).is_none());
    }

    #[test]
    fn acquire_outside_a_command_is_a_no_op() {
        acquire().unwrap();
    }

    #[test]
    fn commands_without_renders_get_no_gpu_fields() {
        let config = BaConfig {
            gpu_slots: 1,
            gpu_slot_prefix: Some(PathBuf::from("/x/no-render-slot")),
            ..BaConfig::default()
        };
        let settings = settings(&config, true);
        let result = run_command(settings, || Ok(json!({"ok": 1}))).unwrap();
        assert_eq!(result, json!({"ok": 1}));
    }

    #[test]
    fn the_session_priority_comes_from_the_config_map() {
        let config = BaConfig {
            gpu_priority: [
                ("film-*".to_string(), 10),
                ("film-a".to_string(), 3),
                ("p*".to_string(), -5),
            ]
            .into_iter()
            .collect(),
            ..BaConfig::default()
        };
        assert_eq!(config.gpu_priority_of("film-b"), 10);
        assert_eq!(config.gpu_priority_of("film-a"), 3);
        assert_eq!(config.gpu_priority_of("pbench"), -5);
        assert_eq!(config.gpu_priority_of("other"), 0);
    }
}
