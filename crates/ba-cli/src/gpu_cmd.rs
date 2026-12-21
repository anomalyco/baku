//! Local commands share the same priority queue and lock prefix as daemon renders.
use ba_cli::{args::Globals, error::CliError};
use ba_protocol::BaConfig;
use ba_supervisor::gpu_slot::{self, Admission, SlotRequest};
use serde_json::{Value, json};

fn config() -> Result<BaConfig, CliError> {
    BaConfig::load().map_err(|e| CliError::validation(e.to_string()))
}

fn prefix(globals: &Globals, cfg: &BaConfig) -> std::path::PathBuf {
    let root = ba_supervisor::resolve_runtime_root(globals.runtime_dir.as_deref());
    ba_supervisor::paths::gpu_slot_prefix_in(cfg, &root)
}

pub fn acquire(globals: &Globals, workload: &str) -> Result<Option<Admission>, CliError> {
    let cfg = config()?;
    if cfg.gpu_slots == 0 {
        return Ok(None);
    }
    if std::env::var_os("BA_GPU_SLOT_HELD").is_some_and(|s| !s.is_empty()) {
        return Err(CliError::validation(
            "Nested GPU reservation: run Baku directly outside gpu run",
        ));
    }
    let session = if globals.has_explicit_session() {
        globals.session_name()
    } else {
        workload.into()
    };
    let request = SlotRequest {
        priority: cfg.gpu_priority_of(&session),
        holder: Some(session.clone()),
        ..SlotRequest::new(cfg.gpu_slots, cfg.gpu_min_free_mib, prefix(globals, &cfg))
    };
    let mut last_state: Option<(&'static str, usize, std::time::Instant)> = None;
    let waiting = |w: gpu_slot::Waiting| {
        let now = std::time::Instant::now();
        let reason = w.reason.as_str();
        let emit = match last_state {
            None => true,
            Some((r, pos, t)) => r != reason || pos != w.position || now.duration_since(t) >= std::time::Duration::from_secs(5),
        };
        if emit {
            last_state = Some((reason, w.position, now));
            let event = json!({
                "stage": "gpu_wait", "session": session, "waiting_for": reason,
                "position": w.position, "queued": w.queued
            });
            eprintln!("{event}");
        }
    };
    gpu_slot::acquire(&request, &mut gpu_slot::system_free_mib, || false, waiting)
        .map(Some)
        .map_err(|e| CliError::new("GPU_BUSY", e.to_string()))
}

/// A slot for a solver that runs inside this process: scripted physics and the solve
/// commands. None when slots are unlimited, and when this process or the `ba gpu run`
/// that started it already holds one.
pub fn enter(globals: &Globals, workload: &str) -> Result<Option<Admission>, CliError> {
    if std::env::var_os("BA_GPU_SLOT_HELD").is_some_and(|s| !s.is_empty()) {
        return Ok(None);
    }
    let cfg = config()?;
    let own = std::process::id();
    if gpu_slot::slot_states(&prefix(globals, &cfg), cfg.gpu_slots)
        .iter()
        .any(|slot| slot.holder.as_ref().is_some_and(|h| h.pid == own))
    {
        return Ok(None);
    }
    acquire(globals, workload)
}

pub fn wait_ms(admission: &Option<Admission>) -> f64 {
    admission
        .as_ref()
        .map_or(0., |a| a.waited.as_secs_f64() * 1000.)
}

fn holder(h: Option<gpu_slot::Holder>) -> Value {
    h.map(|h| json!({"session":h.session,"pid":h.pid,"elapsed_s":h.held_s}))
        .unwrap_or(Value::Null)
}

fn execute(globals: &Globals, args: &[String]) -> Result<i32, CliError> {
    match args {
        [cmd] if cmd == "status" => {
            let cfg = config()?;
            let prefix = prefix(globals, &cfg);
            let slots: Vec<_> = gpu_slot::slot_states(&prefix, cfg.gpu_slots)
                .into_iter()
                .map(|slot| {
                    json!({"slot":slot.index, "taken":slot.taken, "holder":holder(slot.holder)})
                })
                .collect();
            let queue: Vec<_> = gpu_slot::queue_holders(&prefix)
                .map_err(|e| CliError::internal(e.to_string()))?
                .into_iter()
                .map(holder)
                .collect();
            crate::output::print_json(&json!({"slots":slots,"queue":queue}), globals.pretty);
            Ok(0)
        }
        [cmd, sep, program, rest @ ..] if cmd == "run" && sep == "--" => {
            if std::path::Path::new(program)
                .file_stem()
                .is_some_and(|s| s == "ba" || s == "ba-daemon")
            {
                return Err(CliError::validation(
                    "Run Baku directly: renders and fluid solves already take a GPU slot",
                ));
            }
            let admission = acquire(globals, "external")?;
            let path = admission
                .as_ref()
                .map(|a| a.slot.path.clone())
                .unwrap_or_default();
            eprintln!(
                "{}",
                json!({"stage":"running","gpu_wait_ms":wait_ms(&admission),"slot":admission.as_ref().map(|a|a.slot.index)})
            );
            let status = std::process::Command::new(program)
                .args(rest)
                .env("BA_GPU_SLOT_HELD", path)
                .status()
                .map_err(|e| CliError::internal(format!("Cannot run {program}: {e}")))?;
            Ok(status.code().unwrap_or(1))
        }
        _ => Err(CliError::parse(
            "Usage: ba gpu status | ba gpu run -- PROGRAM [ARG...]",
        )),
    }
}

pub fn run(globals: &Globals, args: &[String]) -> i32 {
    execute(globals, args).unwrap_or_else(|e| {
        crate::output::print_error(&e, globals.pretty);
        e.exit
    })
}
