//! `script.run` with `post`: the program runs and commits, then its steps run in this same
//! call, each a command of the session. A step never queues a job or interprets a program.
//!
//! This host runs the steps that write no file for the caller: `inspect` and `checkpoint`. The
//! steps that publish a file (`save`, `preview`, `log`) are refused before the program runs,
//! so a request that names one changes nothing.

use super::budget::{Budget, round3, with_budget};
use super::{CommandHost, MAX_RESULT_BYTES, ScriptOrigin, Session, vm};
use ba_protocol::{CommandError, ErrorCode};
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The steps in the order they run, each with its command.
const STEPS: [(&str, &str); 2] = [
    ("inspect", "scene.inspect"),
    ("checkpoint", "snapshot.save"),
];

/// The steps that publish a file for the caller, which this host does not run yet.
const PUBLISHING: [&str; 3] = ["save", "preview", "log"];

fn invalid(message: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message)
}

/// One step: its name, its command and its parameters.
struct Step {
    key: &'static str,
    command: &'static str,
    args: Value,
}

/// The steps `post` names, as the calls they make, each admitted before the program's first
/// write.
fn admit(session: &Session<'_>, post: &Value) -> Result<Vec<Step>, CommandError> {
    let commands: &dyn CommandHost = &*session.commands;
    let Some(given) = post.as_object().filter(|given| !given.is_empty()) else {
        return Err(invalid("post: expected an object of at least one step"));
    };
    if let Some(unknown) = given.keys().find(|key| {
        !PUBLISHING.contains(&key.as_str()) && !STEPS.iter().any(|(step, _)| step == key)
    }) {
        return Err(invalid(format!(
            "post.{unknown}: unknown step; steps are inspect, save, preview, checkpoint and log"
        )));
    }
    if let Some(key) = PUBLISHING.iter().find(|key| given.contains_key(**key)) {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            format!("post.{key}: this host publishes no file after a run yet; nothing was run"),
        )
        .with_hint(
            "Drop the step and call ba.session.save or ba.render.frame from the program, or run it as its own command after the run.",
        ));
    }
    let mut steps: Vec<Step> = Vec::new();
    for (key, command) in STEPS {
        let Some(value) = post.get(key) else {
            continue;
        };
        let args = match key {
            "checkpoint" if value.as_str().is_none_or(|name| name.trim().is_empty()) => {
                return Err(invalid(
                    "post.checkpoint: expected a non-blank snapshot name",
                ));
            }
            "checkpoint" => json!({"name": value}),
            _ if !value.is_object() => {
                return Err(invalid(format!(
                    "post.{key}: expected {command}'s parameters"
                )));
            }
            _ => value.clone(),
        };
        if ba_spec::job_options::JOB_OPTION_KEYS
            .iter()
            .any(|k| args.get(*k).is_some())
        {
            return Err(invalid(format!(
                "post.{key} runs in this call; drop background and job_name"
            )));
        }
        commands.admit(command, &args).map_err(|mut error| {
            error.message = format!("post.{key}: {}", error.message);
            error
        })?;
        steps.push(Step { key, command, args });
    }
    Ok(steps)
}

pub(super) fn handle_run(session: &mut Session<'_>, params: &Value) -> Result<Value, CommandError> {
    let origin = if params.get("text").and_then(Value::as_str).is_some() {
        ScriptOrigin::BlendText
    } else {
        ScriptOrigin::Caller
    };
    if params["rollback"] == true && (params["atomic"] == false || params.get("post").is_some()) {
        return Err(invalid(
            "script.run rollback:true requires atomic:true (the default) and cannot run post steps",
        ));
    }
    let Some(post) = params.get("post") else {
        return vm::run(session, params, origin);
    };
    if origin.is_file_carried() {
        return Err(CommandError::new(
            ErrorCode::ScriptError,
            format!(
                "PERMISSION_DENIED: {} script may not use script.run post steps",
                origin.as_str()
            ),
        ));
    }
    let steps = admit(session, post)?;
    let (budget_ms, budget_from) = super::budget(params, session.config);
    // The process's one-time work, as it is for the program: not the steps' time.
    super::modules::compile_builtins();
    let start = Instant::now();
    // The program has committed and produced its result: a failed step can be retried without
    // repeating the edit.
    let mut out = vm::run(session, params, origin)?;
    // The steps run on what is left of the program's budget, a render's time left out of it as
    // it was for the program.
    let waited = out["summary"]["gpu_wait_ms"].as_f64().unwrap_or_default();
    let budget = Arc::new(Budget::resumed(
        budget_ms,
        budget_from,
        start,
        Duration::from_secs_f64(waited.max(0.) / 1000.),
    ));
    // Post steps share the program's result budget, and its inline size when the program's
    // result stayed inline.
    let program_bytes = out["result_bytes"]
        .as_u64()
        .unwrap_or_else(|| out["result"].to_string().len() as u64);
    let remaining = super::max_result_mb(params)
        .saturating_mul(1 << 20)
        .saturating_sub(program_bytes);
    let inline = if out.get("result_file").is_some() {
        MAX_RESULT_BYTES
    } else {
        MAX_RESULT_BYTES.saturating_sub(usize::try_from(program_bytes).unwrap_or(usize::MAX))
    };
    let mut receipt = json!({});
    let mut completed: Vec<&str> = Vec::new();
    let mut last = "post";
    for Step { key, command, args } in steps {
        last = key;
        let step_start = Instant::now();
        let waited_before = budget.waited();
        let result = if session.cancel.as_ref().is_some_and(|check| check()) {
            Err(CommandError::new(
                ErrorCode::JobCancelled,
                "Post step cancelled",
            ))
        } else if budget.spent() {
            Err(CommandError::new(
                ErrorCode::Timeout,
                "Script budget spent before post step",
            ))
        } else {
            with_budget(Arc::clone(&budget), || {
                session.commands.dispatch(session.engine, command, args)
            })
        };
        match result {
            Ok(mut value) => {
                completed.push(key);
                if key == "checkpoint"
                    && let Some(fields) = value.as_object_mut()
                {
                    fields.retain(|k, _| matches!(k.as_str(), "name" | "bytes" | "parent"));
                }
                receipt[key] = value;
                if receipt.to_string().len() as u64 <= remaining {
                    continue;
                }
                if let Some(fields) = receipt.as_object_mut() {
                    fields.remove(key);
                }
                receipt["error"] = json!({
                    "code": ErrorCode::ScriptError,
                    "message": "Post result exceeds max_result_mb; the edit and completed steps stand.",
                    "details": {"completed": completed},
                    "fix_hint": "Request less detail or raise max_result_mb.",
                });
            }
            Err(error) => receipt["error"] = json!(error.to_body()),
        }
        let error = &mut receipt["error"];
        error["failed"] = json!(key);
        error["elapsed_ms"] = json!(round3(step_start.elapsed().as_secs_f64() * 1000.));
        let waiting = budget.waited().saturating_sub(waited_before);
        error["gpu_wait_ms"] = json!(round3(waiting.as_secs_f64() * 1000.));
        break;
    }
    // The receipt is bounded like the result: over the run's cap it is a short status, over the
    // inline size it goes to its own file, an error's too.
    let bytes = receipt.to_string();
    if bytes.len() as u64 > remaining {
        receipt = json!({"error": {
            "code": ErrorCode::ScriptError,
            "failed": last,
            "message": "Post result exceeds max_result_mb; the edit and completed steps stand.",
            "details": {"completed": completed},
        }});
    } else if bytes.len() > inline {
        let path = session
            .scratch_dir
            .join(format!("script-post-{}.json", session.command_count));
        receipt = match std::fs::write(&path, &bytes) {
            Ok(()) => {
                let mut file = json!({"result_file": path, "result_bytes": bytes.len()});
                if let Some(error) = receipt.get("error") {
                    file["error"] = json!({
                        "failed": error["failed"],
                        "code": error["code"],
                        "message": "See post.result_file for the full step error.",
                        "elapsed_ms": error["elapsed_ms"],
                        "gpu_wait_ms": error["gpu_wait_ms"],
                        "details": {"completed": completed},
                    });
                }
                file
            }
            Err(error) => json!({"error": {
                "code": ErrorCode::InternalError,
                "failed": last,
                "message": format!("Cannot write post result: {error}; the edit stands."),
                "details": {"completed": completed},
            }}),
        };
    }
    out["post"] = receipt;
    Ok(out)
}
