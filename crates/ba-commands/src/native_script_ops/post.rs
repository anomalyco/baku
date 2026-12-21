//! `script.run` with `post`: the program runs and commits, then its steps run in this same
//! call, each a command of the session. A step never queues a job or interprets a program.

use super::budget::round3;
use super::{CommandHost, MAX_RESULT_BYTES, ScriptOrigin, Session, vm};
use ba_protocol::{CommandError, ErrorCode};
use serde_json::{Value, json};
use std::time::{Duration, Instant};

/// The steps in the order they run, each with its command.
const STEPS: [(&str, &str); 4] = [
    ("inspect", "scene.inspect"),
    ("save", "session.save"),
    ("preview", "render.frame"),
    ("checkpoint", "snapshot.save"),
];

fn invalid(message: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message)
}

/// The steps `post` names, as the calls they make, each admitted before the program's first
/// write.
fn admit(
    commands: &dyn CommandHost,
    post: &Value,
) -> Result<Vec<(&'static str, &'static str, Value)>, CommandError> {
    let Some(given) = post.as_object() else {
        return Err(invalid("post: expected an object of steps"));
    };
    if let Some(unknown) = given
        .keys()
        .find(|key| *key != "log" && !STEPS.iter().any(|(step, _)| step == key))
    {
        return Err(invalid(format!(
            "post.{unknown}: unknown step; steps are inspect, save, preview, checkpoint and log"
        )));
    }
    if given.contains_key("log") {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            "post.log: this session keeps no take log for the native script host yet",
        )
        .with_hint("Drop post.log; write the row yourself with fs.write under the run's root."));
    }
    let mut steps = Vec::new();
    for (key, command) in STEPS {
        let Some(value) = post.get(key) else {
            continue;
        };
        let args = match key {
            "save" => json!({"path": value, "copy": true}),
            "checkpoint" if value.as_str().is_some_and(|name| name.trim().is_empty()) => {
                return Err(invalid(
                    "post.checkpoint: expected a non-blank snapshot name",
                ));
            }
            "checkpoint" => json!({"name": value}),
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
        steps.push((key, command, args));
    }
    Ok(steps)
}

/// A take already reports its files, image and guide. Keep actual changes without repeating
/// zero counters.
fn compact_edit(out: &mut Value) {
    let Some(changed) = out.get_mut("changed").and_then(Value::as_object_mut) else {
        return;
    };
    let counts = |v: &mut Value| {
        if let Some(row) = v.as_object_mut() {
            row.retain(|_, v| v.as_u64() != Some(0));
        }
    };
    for (key, value) in changed.iter_mut() {
        if key == "datablocks" {
            if let Some(kinds) = value.as_object_mut() {
                kinds.values_mut().for_each(counts);
            }
        } else {
            counts(value);
        }
    }
    changed.retain(|_, value| value.as_object().is_none_or(|row| !row.is_empty()));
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
    let steps = admit(&*session.commands, post)?;
    let budget = Duration::from_millis(super::timeout_ms(params, session.config));
    let start = Instant::now();
    // The program has committed and produced its result: a failed step can be retried without
    // repeating the edit.
    let mut out = vm::run(session, params, origin)?;
    let saves = steps.iter().any(|(key, ..)| *key == "save");
    if saves && params["detail"] != true {
        compact_edit(&mut out);
    }
    // Post steps share the program's result budget.
    let program_bytes = out["result_bytes"]
        .as_u64()
        .unwrap_or_else(|| out["result"].to_string().len() as u64);
    let remaining = (super::max_result_mb(params) << 20).saturating_sub(program_bytes);
    let mut receipt = json!({});
    let mut completed: Vec<&str> = Vec::new();
    for (key, command, args) in steps {
        let step_start = Instant::now();
        let result = if session.cancel.as_ref().is_some_and(|check| check()) {
            Err(CommandError::new(
                ErrorCode::JobCancelled,
                "Post step cancelled",
            ))
        } else if start.elapsed() >= budget {
            Err(CommandError::new(
                ErrorCode::Timeout,
                "Script budget spent before post step",
            ))
        } else {
            session.commands.dispatch(session.engine, command, args)
        };
        match result {
            Ok(mut value) => {
                completed.push(key);
                if matches!(key, "save" | "preview") {
                    for (list, path) in [
                        ("previews", &value["preview"]["path"]),
                        ("files", &value["path"]),
                    ] {
                        if path.is_string() {
                            if out[list].is_null() {
                                out[list] = json!([]);
                            }
                            if let Some(paths) = out[list].as_array_mut()
                                && !paths.contains(path)
                            {
                                paths.push(path.clone());
                            }
                        }
                    }
                }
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
        receipt["error"]["failed"] = json!(key);
        receipt["error"]["elapsed_ms"] = json!(round3(step_start.elapsed().as_secs_f64() * 1000.));
        break;
    }
    if completed.contains(&"save") && receipt.get("error").is_some() {
        let error = &mut receipt["error"];
        if error["details"].is_object() || error["details"].is_null() {
            error["details"]["completed"] = json!(completed);
        }
        let hint = error["fix_hint"].as_str().unwrap_or_default();
        let next = "The copy is saved. Retry only missing steps; use a new name for another save.";
        error["fix_hint"] = json!(format!("{hint} {next}").trim_start());
    }
    // A receipt too large to return inline goes to its own file, beside the program's result.
    let bytes = receipt.to_string();
    if bytes.len() > MAX_RESULT_BYTES && receipt.get("error").is_none() {
        let path = session
            .scratch_dir
            .join(format!("script-post-{}.json", session.command_count));
        receipt = match std::fs::write(&path, &bytes) {
            Ok(()) => json!({"result_file": path, "result_bytes": bytes.len()}),
            Err(error) => json!({"error": {
                "code": ErrorCode::InternalError,
                "message": format!("Cannot write post result: {error}; the edit stands."),
                "details": {"completed": completed},
            }}),
        };
    }
    out["post"] = receipt;
    Ok(out)
}
