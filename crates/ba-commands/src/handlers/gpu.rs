//! GPU admission for commands: a command that renders on the GPU takes one machine-wide GPU
//! slot (`ba_supervisor::gpu_slot`) at its first render and releases it when the command ends.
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
//! A session's worker pool counts as one GPU job: the session holds its slot while its workers
//! render, and a script's bpy.ops render takes one too.
//! no slot of their own. How many workers start is limited by the pool's VRAM guard.
//!
//! External schedulers: a call made while an outside scheduler already holds GPU admission for
//! it (`Request::gpu_admitted`, which clients copy from BLENDER_AGENT_GPU_ADMITTED, or that
//! variable in the daemon's own environment) takes no slot; its result reports
//! `gpu_slot.mode = "external"`. Admission is per call: a daemon auto-started by such a client
//! does not inherit the variable, so its later unwrapped calls queue for slots as usual.
//!
//! Waiting is always bounded by config.gpu_wait_timeout_ms (0 = wait until cancelled), for a
//! synchronous request capped by default_timeout_ms as well; it also honours job.cancel
//! (background jobs) and daemon shutdown ([`interrupt_waits`]). A wait that runs out fails
//! the request or the job with TIMEOUT, details.reason GPU_BUSY and details.holders: the
//! sessions holding the slots, with their idle time, as `ba daemon list` reports them.
//! A synchronous request that waits holds the session's actor meanwhile (config.set and scene
//! commands queue behind it; session.ping and config.get still answer); a background job that
//! gives up leaves its daemon idle, so it can shut down on its own. Results of commands that
//! took a slot get `gpu_wait_ms` and a `gpu_slot` object.

use super::jobs as cmd_jobs;
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_supervisor::gpu_slot::{self, AcquireError, Admission, SlotRequest, VramCheck};
use serde_json::{Map, Value, json};
use std::cell::RefCell;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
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

/// This daemon's life lock, named beside the session in the slot it holds.
static LIFE_LOCK: OnceLock<std::path::PathBuf> = OnceLock::new();

/// Record the session id GPU slots are held under and its daemon's life lock; the first call
/// wins.
pub fn remember_session(session_id: impl Into<String>, life_lock: std::path::PathBuf) {
    let _ = SESSION.set(session_id.into());
    let _ = LIFE_LOCK.set(life_lock);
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

/// Record a failed GPU initialisation for later [`state`] reports.
pub fn remember_init_error(message: impl Into<String>) {
    let _ = INIT_ERROR.set(message.into());
}

/// The session's GPU state: enabled (the daemon initialised the GPU, --gpu / config.gpu),
/// backend (NONE when GPU-free, "lazy" only while Blender's GPU module has not been read yet,
/// "failed" when init_gpu could not initialise it, then as Blender reports it with vendor and
/// renderer) and cycles_device, the Cycles compute device type this session renders with (CPU
/// when it has none, which costs only CPU time and takes no GPU slot). reason says why (always
/// when there is no usable GPU or no compute device). `compact` keeps enabled, backend,
/// renderer, cycles_device and a GPU-free reason.
pub fn state(enabled: bool, compact: bool) -> Value {
    let cycles_device = super::render::last_cycles_device().unwrap_or_else(|| "CPU".into());
    let mut reason = REASON.get().cloned();
    if enabled && let Some(why) = super::render::cycles_device_reason() {
        reason = Some(match reason {
            Some(before) => format!("{before}; {why}"),
            None => why,
        });
    }
    if !enabled {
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
    let kernels = blender_sys::cycles_kernels_state();
    if kernels != "none" {
        out.insert("cycles_kernels".into(), json!(kernels));
    }
    if !compact && let Some(reason) = reason {
        out.insert("reason".into(), json!(reason));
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
    Value::Object(out)
}

/// GPU admission settings of one command (None from [`settings`] = no admission).
#[derive(Debug, Clone)]
pub struct Settings {
    slots: usize,
    min_free_mib: u64,
    prefix: PathBuf,
    /// Longest wait of a synchronous request (None = no limit) and the config key that set it.
    timeout: Option<(Duration, &'static str)>,
    /// Longest wait of a background job (None = no limit) and the config key that set it.
    job_timeout: Option<(Duration, &'static str)>,
    /// An external scheduler admitted this call: take no slot.
    external: bool,
    /// config.gpu_slots_for_cpu_renders: renders that stay on the CPU queue like GPU ones.
    cpu_renders: bool,
    /// Free VRAM probe (MiB).
    probe: fn() -> Option<u64>,
}

/// Admission settings for a command in this daemon, or None when its renders take no slot.
pub fn settings(config: &BaConfig, gpu_engine: bool) -> Option<Settings> {
    settings_for(config, gpu_engine, false).map(|mut s| {
        s.external = externally_admitted();
        s
    })
}

thread_local! {
    static CALL_ADMITTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the current call was admitted by an external scheduler: the request said so
/// ([`with_admitted`]) or this daemon's own environment sets BLENDER_AGENT_GPU_ADMITTED.
fn externally_admitted() -> bool {
    static DAEMON_ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    CALL_ADMITTED.with(|c| c.get()) || *DAEMON_ENV.get_or_init(ba_protocol::env_gpu_admitted)
}

/// Run `f` (one request or job) with its `Request::gpu_admitted` flag.
pub fn with_admitted<T>(admitted: bool, f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            CALL_ADMITTED.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(CALL_ADMITTED.with(|c| c.replace(admitted)));
    f()
}

/// [`settings`] for a daemon that is (`pool_worker`) or is not a pool worker: workers render
/// under their session's slot.
pub fn settings_for(config: &BaConfig, gpu_engine: bool, pool_worker: bool) -> Option<Settings> {
    if pool_worker || config.gpu_slots == 0 || !(gpu_engine || config.gpu_slots_for_cpu_renders) {
        return None;
    }
    let prefix = match &config.gpu_slot_prefix {
        Some(path) => ba_protocol::platform::expand_home(&path.to_string_lossy()),
        None => ba_supervisor::default_gpu_slot_prefix(),
    };
    Some(Settings {
        slots: config.gpu_slots,
        min_free_mib: config.gpu_min_free_mib,
        prefix,
        timeout: sync_wait_bound(config),
        job_timeout: job_wait_bound(config),
        external: false,
        cpu_renders: config.gpu_slots_for_cpu_renders,
        probe: gpu_slot::system_free_mib,
    })
}

/// The shorter of config.gpu_wait_timeout_ms and config.default_timeout_ms (0 = unset).
fn sync_wait_bound(config: &BaConfig) -> Option<(Duration, &'static str)> {
    [
        (config.gpu_wait_timeout_ms, "gpu_wait_timeout_ms"),
        (config.default_timeout_ms, "default_timeout_ms"),
    ]
    .into_iter()
    .filter(|(ms, _)| *ms > 0)
    .min_by_key(|(ms, _)| *ms)
    .map(|(ms, key)| (Duration::from_millis(ms), key))
}

/// A background job's bound: config.gpu_wait_timeout_ms only (0 = wait until job.cancel).
/// default_timeout_ms bounds a request waiting on a socket, which a queued job is not.
fn job_wait_bound(config: &BaConfig) -> Option<(Duration, &'static str)> {
    (config.gpu_wait_timeout_ms > 0).then(|| {
        (
            Duration::from_millis(config.gpu_wait_timeout_ms),
            "gpu_wait_timeout_ms",
        )
    })
}

struct Scope {
    settings: Option<Settings>,
    held: Option<Admission>,
    waited: Duration,
    report: Option<Map<String, Value>>,
    /// An external scheduler admitted this call: it needs no slot at all.
    external_admitted: bool,
}

thread_local! {
    static SCOPE: RefCell<Option<Scope>> = const { RefCell::new(None) };
}

static INTERRUPTED: AtomicBool = AtomicBool::new(false);
static VRAM_UNKNOWN_WARNED: AtomicBool = AtomicBool::new(false);

/// Stop every GPU slot wait in this process (daemon shutdown); waiting commands fail with
/// JOB_CANCELLED.
pub fn interrupt_waits() {
    INTERRUPTED.store(true, Ordering::SeqCst);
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
            report: None,
            external_admitted: false,
        })
    });
    let guard = ScopeGuard;
    let result = f();
    let scope = SCOPE.with(|s| s.borrow_mut().take());
    drop(guard);
    let Some(mut scope) = scope else {
        return result;
    };
    drop(scope.held.take());
    match (result, scope.report) {
        (Ok(Value::Object(mut map)), Some(report)) => {
            let wait_ms = (scope.waited.as_secs_f64() * 1e6).round() / 1000.0;
            map.insert("gpu_wait_ms".into(), json!(wait_ms));
            map.insert("gpu_slot".into(), Value::Object(report));
            Ok(Value::Object(map))
        }
        (result, _) => result,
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
        // A slot in hand covers the command's renders until [`release_slot`]; an external
        // admission covers the whole call. A render after a release queues again rather than
        // rendering unadmitted.
        Some(scope) if scope.held.is_none() && !scope.external_admitted => scope.settings.clone(),
        _ => None,
    });
    let Some(settings) = pending else {
        return Ok(());
    };
    if settings.external {
        let report = json!({
            "mode": "external",
            "slot": null,
            "slots": settings.slots,
            "lock": null,
            "waited_for": null,
            "min_free_mib": settings.min_free_mib,
            "free_vram_mib": null,
            "vram_check": "off",
            "warnings": [],
        });
        SCOPE.with(|s| {
            if let (Some(scope), Value::Object(report)) = (s.borrow_mut().as_mut(), report) {
                scope.report = Some(report);
                scope.external_admitted = true;
            }
        });
        return Ok(());
    }
    let mut request = SlotRequest::new(settings.slots, settings.min_free_mib, &settings.prefix);
    request.holder = SESSION.get().cloned();
    request.holder_lock = LIFE_LOCK.get().cloned();
    // A background job gets its own bound, so a job that cannot be admitted fails instead of
    // pinning its daemon; a synchronous request gives up at its (possibly shorter) timeout.
    let in_job = cmd_jobs::current_scope().is_some();
    let bound = if in_job {
        settings.job_timeout
    } else {
        settings.timeout
    };
    request.deadline = bound.map(|(t, _)| Instant::now() + t);
    let mut probe = settings.probe;
    let result = gpu_slot::acquire(
        &request,
        &mut probe,
        || cmd_jobs::is_cancelled() || INTERRUPTED.load(Ordering::SeqCst),
        |reason| {
            cmd_jobs::stage("gpu_wait");
            note_wait(reason, &settings);
        },
    );
    let admission = match result {
        Ok(admission) => admission,
        Err(error) => return Err(acquire_error(error, &settings, bound, in_job)),
    };
    let mut warnings = Vec::new();
    if admission.vram_check == VramCheck::Unknown
        && !VRAM_UNKNOWN_WARNED.swap(true, Ordering::SeqCst)
    {
        let message = format!(
            "Free VRAM could not be measured (GPU memory probe: {}; only NVIDIA via nvidia-smi is supported), so gpu_min_free_mib ({} MiB) is not checked before renders; GPU slots still apply.",
            ba_supervisor::vram::backend().name(),
            settings.min_free_mib
        );
        eprintln!("[blender-agent] warning: {message}");
        warnings.push(json!({"code": "VRAM_UNKNOWN", "message": message}));
    }
    let report = json!({
        "mode": "slot",
        "slot": admission.slot.index,
        "slots": admission.slots,
        "lock": admission.slot.path,
        "waited_for": admission.waited_for.map(|r| r.as_str()),
        "min_free_mib": settings.min_free_mib,
        "free_vram_mib": admission.free_mib,
        "vram_check": admission.vram_check.as_str(),
        "warnings": warnings,
    });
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

/// Who holds the GPU slots right now, for the GPU_BUSY error and the waiting log: one row per
/// taken slot with the holding session and, read like `ba daemon list` does, how long it has
/// been idle and its GPU state. Best effort and cheap: a holder that left no record (an flock
/// wrapper) is reported as a taken slot alone, and a session whose record or probe cannot be
/// read keeps only what was readable. With `probe_sessions` it also asks each holding session
/// for its idle time and GPU state; the probes run together and give up at
/// [`HOLDER_PROBE`], so a failing render's error costs one of them at worst. The log written
/// when a wait starts probes nobody.
fn holders(settings: &Settings, probe_sessions: bool) -> Vec<Value> {
    let own = SESSION.get().map(String::as_str);
    let mut rows: Vec<Map<String, Value>> = gpu_slot::slot_states(&settings.prefix, settings.slots)
        .into_iter()
        .filter(|state| state.taken)
        .map(|state| {
            let mut row = Map::new();
            row.insert("slot".into(), json!(state.index));
            if let Some(holder) = state.holder {
                row.insert("pid".into(), json!(holder.pid));
                if let Some(held) = holder.held_s {
                    row.insert("held_s".into(), json!(held));
                }
                if let Some(session) = &holder.session {
                    row.insert("session_id".into(), json!(session));
                    if Some(session.as_str()) == own {
                        row.insert("self".into(), json!(true));
                    }
                }
            }
            row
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

/// Longest a holder's `session.ping` probe may take. A session answers it on the control plane
/// even while it renders, so a slow one is a session worth leaving out rather than waiting for.
const HOLDER_PROBE: Duration = Duration::from_millis(300);

/// Each holder's `ba daemon status` line, probed in parallel; sessions this runtime directory
/// does not know, and ones that do not answer in time, are left out.
fn probe_holders(names: &[(usize, String)]) -> Vec<(usize, ba_supervisor::SessionStatus)> {
    if names.is_empty() {
        return Vec::new();
    }
    let manager = ba_supervisor::SessionManager::new(None, BaConfig::default());
    std::thread::scope(|scope| {
        let probes: Vec<_> = names
            .iter()
            .map(|(index, session)| {
                let manager = &manager;
                scope.spawn(move || {
                    manager.read_record(session)?;
                    let status = manager.status_within(session, HOLDER_PROBE).ok()?;
                    Some((*index, status))
                })
            })
            .collect();
        probes
            .into_iter()
            .filter_map(|probe| probe.join().ok().flatten())
            .collect()
    })
}

/// [`holders`] in one line for a message: "slot 1 session 'shots' (pid 12, held 94 s, idle 0 s)".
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

/// Log what a render is waiting for and who holds the slots, so the daemon log says it
/// without anyone having to look for lock files.
fn note_wait(reason: gpu_slot::WaitReason, settings: &Settings) {
    let held = holders(settings, false);
    let who = if held.is_empty() {
        "no holder recorded".to_string()
    } else {
        holders_text(&held)
    };
    let bound = match (
        cmd_jobs::current_scope().is_some(),
        settings.job_timeout,
        settings.timeout,
    ) {
        (true, Some((t, key)), _) | (false, _, Some((t, key))) => {
            format!("up to {} ms (config.{key})", t.as_millis())
        }
        (true, None, _) => "until job.cancel".to_string(),
        (false, _, None) => "unbounded".to_string(),
    };
    eprintln!(
        "[blender-agent] waiting {bound} for a GPU {} ({} slots, {}-<n>.lock): {who}",
        reason.as_str(),
        settings.slots,
        settings.prefix.display()
    );
}

fn acquire_error(
    error: AcquireError,
    settings: &Settings,
    bound: Option<(Duration, &'static str)>,
    in_job: bool,
) -> CommandError {
    let prefix = settings.prefix.display();
    match error {
        AcquireError::Cancelled {
            waited,
            waiting_for,
        } => CommandError::new(
            ErrorCode::JobCancelled,
            format!(
                "Cancelled while waiting {} ms for a GPU {}",
                waited.as_millis(),
                waiting_for.as_str()
            ),
        )
        .with_details(json!({
            "gpu_wait_ms": waited.as_millis() as u64,
            "waiting_for": waiting_for.as_str(),
        })),
        AcquireError::TimedOut {
            waited,
            waiting_for,
            free_mib,
        } => {
            let vram = waiting_for == gpu_slot::WaitReason::Vram;
            let held = holders(settings, true);
            let why = match free_mib {
                Some(free) if vram => format!(
                    "free VRAM stayed at {free} MiB, below the required {} MiB (config.gpu_min_free_mib)",
                    settings.min_free_mib
                ),
                _ => format!(
                    "all {} GPU slots ({prefix}-<n>.lock) stayed taken by other renders",
                    settings.slots
                ),
            };
            let who = if held.is_empty() {
                String::new()
            } else {
                format!("; held by {}", holders_text(&held))
            };
            let key = bound.map_or("gpu_wait_timeout_ms", |(_, key)| key);
            let lower = if vram {
                " Lower config.gpu_min_free_mib (persist: false) if this render needs less VRAM."
            } else {
                ""
            };
            let retry = if in_job {
                "Other processes hold the GPU. Resubmit the job later, or raise \
                 config.gpu_wait_timeout_ms (0 = queue until job.cancel) if it may wait longer."
            } else {
                "Other processes hold the GPU. Retry later, or resend with background: true and \
                 job.wait (a job queues in stage gpu_wait up to the same \
                 config.gpu_wait_timeout_ms, 0 = until job.cancel) and keep working in another \
                 session."
            };
            CommandError::new(
                ErrorCode::Timeout,
                format!(
                    "GPU busy: no GPU admission within {} ms (config.{key}): {why}{who}",
                    waited.as_millis()
                ),
            )
            .with_hint(format!("{retry}{lower} A GPU-free session (gpu false) renders Cycles on the CPU without admission."))
            .with_details(json!({
                "reason": "GPU_BUSY",
                "gpu_wait_ms": waited.as_millis() as u64,
                "waiting_for": waiting_for.as_str(),
                "slots": settings.slots,
                "slots_taken": if vram { Value::Null } else { json!(settings.slots) },
                "lock_prefix": settings.prefix,
                "min_free_mib": settings.min_free_mib,
                "free_vram_mib": free_mib,
                "timeout_key": key,
                "holders": held,
            }))
        }
        AcquireError::Io(error) => CommandError::new(
            ErrorCode::InternalError,
            format!("Cannot lock a GPU slot file {prefix}-<n>.lock: {error}"),
        )
        .with_hint("Check that config.gpu_slot_prefix points into a writable directory."),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_state_says_whether_the_session_has_the_gpu() {
        // Nothing resolved in this unit test process: a session without a compute device
        // renders Cycles on the CPU, and that is what is reported.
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
        // Once the GPU module has been read, backend names it instead of "lazy".
        assert!(info_known());
    }

    #[test]
    fn skipping_admission_takes_no_slot_and_the_cpu_setting_decides_who_asks() {
        // skip_slot states that this command's rendering takes no GPU slot and waits for none.
        let (settings, _tmp) = test_settings("skip-default", 1, 1000);
        let prefix = settings.prefix.clone();
        let result = run_command(Some(settings), || {
            skip_slot();
            acquire()?;
            assert!(
                gpu_slot::try_acquire(&prefix, 1).unwrap().is_some(),
                "no slot was taken"
            );
            Ok(json!({"path": "/x.png"}))
        })
        .unwrap();
        assert_eq!(result, json!({"path": "/x.png"}), "{result}");

        // A slot already in hand is kept until the command ends.
        let (settings, _tmp2) = test_settings("skip-after-hold", 1, 1000);
        let prefix = settings.prefix.clone();
        run_command(Some(settings), || {
            acquire()?;
            skip_slot();
            assert!(
                gpu_slot::try_acquire(&prefix, 1).unwrap().is_none(),
                "the slot it took is held to the end of the command"
            );
            Ok(json!({}))
        })
        .unwrap();

        // config.gpu_slots_for_cpu_renders asks CPU renders to queue like GPU ones, so a
        // caller that only noticed the rendering is on the CPU asks first and leaves it alone.
        let (settings, _tmp3) = test_settings("skip-cpu-queue", 1, 1000);
        let queued = run_command(
            Some(Settings {
                cpu_renders: true,
                ..settings
            }),
            || {
                assert!(cpu_renders_queue(), "the setting is visible to the caller");
                acquire()?;
                Ok(json!({}))
            },
        )
        .unwrap();
        assert_eq!(queued["gpu_slot"]["mode"], "slot", "{queued}");
        // Without it, nobody is asked to queue.
        let (settings, _tmp4) = test_settings("skip-cpu-noqueue", 1, 1000);
        run_command(Some(settings), || {
            assert!(!cpu_renders_queue());
            Ok(json!({}))
        })
        .unwrap();
    }

    /// The test's slot directory, removed when the test ends (also on panic), so the suite
    /// leaves nothing behind in the temp directory.
    struct Tmp(PathBuf);

    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn test_settings(tag: &str, slots: usize, timeout_ms: u64) -> (Settings, Tmp) {
        let dir = std::env::temp_dir().join(format!(
            "ba-gpu-admission-unit-{}-{tag}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let settings = Settings {
            slots,
            min_free_mib: 0,
            prefix: dir.join("slot"),
            timeout: Some((Duration::from_millis(timeout_ms), "gpu_wait_timeout_ms")),
            job_timeout: Some((Duration::from_millis(timeout_ms), "gpu_wait_timeout_ms")),
            external: false,
            cpu_renders: false,
            probe: || None,
        };
        (settings, Tmp(dir))
    }

    #[test]
    fn externally_admitted_calls_take_no_slot() {
        let (base, _dir) = test_settings("external", 1, 100);
        let s = Settings {
            external: true,
            ..base
        };
        let prefix = s.prefix.clone();
        let _other = gpu_slot::try_acquire(&prefix, 1).unwrap().unwrap();
        let result = run_command(Some(s), || {
            acquire()?;
            acquire()?;
            Ok(json!({}))
        })
        .unwrap();
        assert_eq!(result["gpu_slot"]["mode"], "external", "{result}");
        assert_eq!(result["gpu_slot"]["slot"], Value::Null);
        assert_eq!(result["gpu_wait_ms"], 0.0);
    }

    #[test]
    fn with_admitted_scopes_the_request_flag() {
        assert!(!CALL_ADMITTED.with(|c| c.get()));
        with_admitted(true, || {
            assert!(externally_admitted());
            with_admitted(false, || assert!(!CALL_ADMITTED.with(|c| c.get())));
            assert!(CALL_ADMITTED.with(|c| c.get()));
        });
        assert!(!CALL_ADMITTED.with(|c| c.get()));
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
        assert_eq!(gpu.prefix, ba_supervisor::default_gpu_slot_prefix());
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
    fn command_holds_one_slot_until_it_ends_and_reports_it() {
        let (s, _dir) = test_settings("holds", 1, 1000);
        let prefix = s.prefix.clone();
        let result = run_command(Some(s), || {
            acquire()?;
            acquire()?; // already held: no second slot, no wait
            assert!(
                gpu_slot::try_acquire(&prefix, 1).unwrap().is_none(),
                "the slot is held during the command"
            );
            Ok(json!({"path": "/x.png"}))
        })
        .unwrap();
        assert_eq!(result["path"], "/x.png");
        assert_eq!(result["gpu_slot"]["mode"], "slot");
        assert_eq!(result["gpu_slot"]["slot"], 1);
        assert_eq!(result["gpu_slot"]["slots"], 1);
        assert_eq!(result["gpu_slot"]["vram_check"], "off");
        assert_eq!(result["gpu_slot"]["waited_for"], Value::Null);
        assert!(result["gpu_wait_ms"].is_number());
        assert!(
            gpu_slot::try_acquire(&prefix, 1).unwrap().is_some(),
            "released when the command ended"
        );
    }

    /// The slot is given back after the command's last render, so the result's encode, stats
    /// and files are written without it; a render after that queues for admission again.
    #[test]
    fn release_slot_hands_it_back_before_the_command_ends() {
        let (s, _dir) = test_settings("release", 1, 1000);
        let prefix = s.prefix.clone();
        let result = run_command(Some(s), || {
            acquire()?;
            assert!(gpu_slot::try_acquire(&prefix, 1).unwrap().is_none());
            super::release_slot();
            assert!(
                gpu_slot::try_acquire(&prefix, 1).unwrap().is_some(),
                "free while the result is written"
            );
            // A later render in the same command takes a slot again.
            acquire()?;
            assert!(gpu_slot::try_acquire(&prefix, 1).unwrap().is_none());
            Ok(json!({}))
        })
        .unwrap();
        assert_eq!(result["gpu_slot"]["slot"], 1, "{result}");
        assert!(gpu_slot::try_acquire(&prefix, 1).unwrap().is_some());
    }

    /// Nothing leaks a slot: a failing command, and one whose handler panics, both give it back.
    #[test]
    fn a_failed_or_panicking_command_leaves_no_slot_held() {
        let (s, _dir) = test_settings("failure", 1, 1000);
        let prefix = s.prefix.clone();
        let error = run_command(Some(s.clone()), || {
            acquire()?;
            Err(CommandError::new(ErrorCode::BlenderError, "render failed"))
        })
        .unwrap_err();
        assert_eq!(error.code, ErrorCode::BlenderError);
        assert!(
            gpu_slot::try_acquire(&prefix, 1).unwrap().is_some(),
            "a failed render holds nothing"
        );
        let panicked = std::panic::catch_unwind(|| {
            run_command(Some(s), || {
                acquire()?;
                panic!("render blew up");
            })
        });
        assert!(panicked.is_err());
        assert!(
            gpu_slot::try_acquire(&prefix, 1).unwrap().is_some(),
            "a panicking render holds nothing"
        );
    }

    #[test]
    fn commands_without_renders_get_no_gpu_fields() {
        let (s, _dir) = test_settings("no-render", 1, 1000);
        let result = run_command(Some(s), || Ok(json!({"ok": 1}))).unwrap();
        assert_eq!(result, json!({"ok": 1}));
    }

    #[test]
    fn synchronous_wait_times_out_with_a_clear_error() {
        let (s, _dir) = test_settings("timeout", 1, 150);
        let _other = gpu_slot::try_acquire(&s.prefix, 1).unwrap().unwrap();
        let started = Instant::now();
        let error = run_command(Some(s), || {
            acquire()?;
            Ok(json!({}))
        })
        .unwrap_err();
        assert!(started.elapsed() >= Duration::from_millis(140));
        assert_eq!(error.code, ErrorCode::Timeout, "{}", error.message);
        assert!(error.message.starts_with("GPU busy"), "{}", error.message);
        assert!(
            error.message.contains("gpu_wait_timeout_ms"),
            "{}",
            error.message
        );
        let details = error.details.expect("details");
        assert_eq!(details["reason"], "GPU_BUSY");
        assert_eq!(details["waiting_for"], "slot");
        assert_eq!(
            (details["slots"].clone(), details["slots_taken"].clone()),
            (json!(1), json!(1))
        );
    }

    /// The GPU_BUSY error names who holds the slots, so nobody has to go looking for lock
    /// files to find out.
    #[test]
    fn the_busy_error_names_the_holding_session() {
        let (s, _dir) = test_settings("holders", 2, 150);
        let _one = gpu_slot::try_acquire_as(&s.prefix, 2, Some("shots-a"), None)
            .unwrap()
            .unwrap();
        let _two = gpu_slot::try_acquire(&s.prefix, 2).unwrap().unwrap();
        let error = run_command(Some(s), || {
            acquire()?;
            Ok(json!({}))
        })
        .unwrap_err();
        assert!(
            error.message.contains("held by slot 1 session 'shots-a'"),
            "{}",
            error.message
        );
        let holders = error.details.expect("details")["holders"].clone();
        assert_eq!(holders[0]["slot"], 1, "{holders}");
        assert_eq!(holders[0]["session_id"], "shots-a", "{holders}");
        assert_eq!(holders[0]["pid"], std::process::id(), "{holders}");
        assert!(holders[0]["held_s"].is_number(), "{holders}");
        // The second slot is held by a process that recorded no session (an flock wrapper).
        assert_eq!(holders[1]["slot"], 2, "{holders}");
        assert_eq!(holders[1]["session_id"], Value::Null, "{holders}");
    }

    #[test]
    fn vram_wait_is_bounded_and_names_free_vs_required() {
        let (base, _dir) = test_settings("vram", 2, 300);
        let s = Settings {
            min_free_mib: 4000,
            probe: || Some(1500),
            ..base
        };
        let started = Instant::now();
        let error = run_command(Some(s), || {
            acquire()?;
            Ok(json!({}))
        })
        .unwrap_err();
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "bounded by the 300 ms wait"
        );
        assert_eq!(error.code, ErrorCode::Timeout);
        assert!(error.message.contains("1500 MiB"), "{}", error.message);
        assert!(error.message.contains("4000 MiB"), "{}", error.message);
        let hint = error.fix_hint.clone().unwrap_or_default();
        assert!(hint.contains("background: true"), "{hint}");
        assert!(hint.contains("gpu_min_free_mib"), "{hint}");
        let details = error.details.unwrap();
        assert_eq!(details["reason"], "GPU_BUSY");
        assert_eq!(details["waiting_for"], "vram");
        assert_eq!(details["free_vram_mib"], 1500);
        assert_eq!(details["min_free_mib"], 4000);
    }

    #[test]
    fn sync_wait_bound_is_the_shorter_configured_timeout() {
        let bound = |gpu_wait_timeout_ms, default_timeout_ms| {
            sync_wait_bound(&BaConfig {
                gpu_wait_timeout_ms,
                default_timeout_ms,
                ..BaConfig::default()
            })
        };
        assert_eq!(
            sync_wait_bound(&BaConfig::default()),
            Some((Duration::from_millis(60_000), "gpu_wait_timeout_ms"))
        );
        assert_eq!(
            bound(60_000, 5_000),
            Some((Duration::from_millis(5_000), "default_timeout_ms"))
        );
        assert_eq!(
            bound(0, 600_000),
            Some((Duration::from_millis(600_000), "default_timeout_ms"))
        );
        assert_eq!(bound(0, 0), None);
    }

    #[test]
    fn job_wait_bound_is_gpu_wait_timeout_ms_alone() {
        let bound = |gpu_wait_timeout_ms, default_timeout_ms| {
            job_wait_bound(&BaConfig {
                gpu_wait_timeout_ms,
                default_timeout_ms,
                ..BaConfig::default()
            })
        };
        assert_eq!(
            job_wait_bound(&BaConfig::default()),
            Some((Duration::from_millis(60_000), "gpu_wait_timeout_ms"))
        );
        assert_eq!(
            bound(60_000, 5_000),
            Some((Duration::from_millis(60_000), "gpu_wait_timeout_ms")),
            "a queued job waits on no socket, so default_timeout_ms does not bound it"
        );
        assert_eq!(bound(0, 600_000), None, "0 = queue until job.cancel");
    }

    /// A queued background job gives up at config.gpu_wait_timeout_ms instead of waiting
    /// forever, so its daemon ends up idle rather than pinned in stage gpu_wait.
    #[test]
    fn queued_job_gives_up_at_its_bound() {
        let (s, _dir) = test_settings("job-timeout", 1, 150);
        let _other = gpu_slot::try_acquire(&s.prefix, 1).unwrap().unwrap();
        let scope = std::sync::Arc::new(cmd_jobs::JobScope::new(
            "job-1",
            std::sync::Arc::new(AtomicBool::new(false)),
            |_| {},
        ));
        let started = Instant::now();
        let error = cmd_jobs::with_job_scope(scope, || {
            run_command(Some(s), || {
                acquire()?;
                Ok(json!({}))
            })
        })
        .unwrap_err();
        assert!(started.elapsed() >= Duration::from_millis(140));
        assert!(started.elapsed() < Duration::from_secs(10), "bounded");
        assert_eq!(error.code, ErrorCode::Timeout, "{}", error.message);
        assert!(error.message.starts_with("GPU busy"), "{}", error.message);
        assert!(
            error.message.contains("gpu_wait_timeout_ms"),
            "{}",
            error.message
        );
        let hint = error.fix_hint.clone().unwrap_or_default();
        assert!(hint.contains("Resubmit the job later"), "{hint}");
        assert!(!hint.contains("background: true"), "already a job: {hint}");
        let details = error.details.expect("details");
        assert_eq!(details["reason"], "GPU_BUSY");
        assert_eq!(details["slots_taken"], 1);
    }

    #[test]
    fn queued_job_is_cancelled_by_its_scope() {
        let (base, _dir) = test_settings("cancel", 1, 1);
        let s = Settings {
            // gpu_wait_timeout_ms 0: the job queues until cancelled.
            job_timeout: None,
            ..base
        };
        let _other = gpu_slot::try_acquire(&s.prefix, 1).unwrap().unwrap();
        let flag = std::sync::Arc::new(AtomicBool::new(false));
        // The job is cancelled 250 ms into its wait (from its gpu_wait stage), so the reported
        // wait covers those 250 ms however the threads are scheduled.
        let (waiting, wait_began) = std::sync::mpsc::channel();
        let waiting = std::sync::Mutex::new(waiting);
        let scope = std::sync::Arc::new(cmd_jobs::JobScope::new(
            "job-1",
            std::sync::Arc::clone(&flag),
            move |event| {
                if event.stage == "gpu_wait" {
                    let _ = waiting.lock().unwrap().send(());
                }
            },
        ));
        let f = std::sync::Arc::clone(&flag);
        let canceller = std::thread::spawn(move || {
            wait_began.recv().unwrap();
            std::thread::sleep(Duration::from_millis(250));
            f.store(true, Ordering::SeqCst);
        });
        // A job ignores the 1 ms synchronous timeout and, unbounded, waits until cancelled.
        let error = cmd_jobs::with_job_scope(scope, || {
            run_command(Some(s), || {
                acquire()?;
                Ok(json!({}))
            })
        })
        .unwrap_err();
        canceller.join().unwrap();
        assert_eq!(error.code, ErrorCode::JobCancelled, "{}", error.message);
        assert!(error.details.unwrap()["gpu_wait_ms"].as_u64().unwrap() >= 200);
    }
}
