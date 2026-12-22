//! `script.run` with `post`: the program runs and commits, then its steps run in this same
//! call, each a command of the session. A step never queues a job or interprets a program.
//!
//! `inspect` and `checkpoint` are `scene.inspect` and `snapshot.save`. `save` is a
//! `session.save` of a fresh copy, `preview` a `render.frame`, and `log` one row appended to a
//! JSONL file under the run's root when every other step succeeded. Every step is admitted and
//! every destination checked before the program's first write, so a request with a bad step
//! changes nothing; a step that fails afterwards is reported in the receipt, and the edit and
//! the steps before it stand.

use super::budget::{Budget, round3, with_budget};
use super::post_files::{Log, Output, keep_review};
use super::{CommandHost, MAX_RESULT_BYTES, ScriptOrigin, Session, vm};
use ba_protocol::{CommandError, ErrorCode};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The steps in the order they run, each with its command. `log` runs last and is no command.
const STEPS: [(&str, &str); 4] = [
    ("inspect", "scene.inspect"),
    ("save", "session.save"),
    ("preview", "render.frame"),
    ("checkpoint", "snapshot.save"),
];

fn invalid(message: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message)
}

/// One step: its name, its command, its parameters and the file it publishes.
struct Step {
    key: &'static str,
    command: &'static str,
    args: Value,
    output: Option<Output>,
}

/// What `post` asks for, admitted.
struct Admitted {
    steps: Vec<Step>,
    log: Option<Log>,
    /// The copy `save` publishes.
    blend: Option<PathBuf>,
    /// The run publishes new files (a save or a log row), so its preview is one of them.
    new_outputs: bool,
    /// script.run's root, expanded.
    root: Option<String>,
}

/// The steps `post` names, as the calls they make, each admitted before the program's first
/// write.
fn admit(session: &Session<'_>, params: &Value, post: &Value) -> Result<Admitted, CommandError> {
    let commands: &dyn CommandHost = &*session.commands;
    let Some(given) = post.as_object().filter(|given| !given.is_empty()) else {
        return Err(invalid("post: expected an object of at least one step"));
    };
    if let Some(unknown) = given
        .keys()
        .find(|key| *key != "log" && !STEPS.iter().any(|(step, _)| step == key))
    {
        return Err(invalid(format!(
            "post.{unknown}: unknown step; steps are inspect, save, preview, checkpoint and log"
        )));
    }
    // `//` and `~` are read against the file open before the run: the program may switch files.
    let file = session.engine.file_path();
    let root = match params.get("root").and_then(Value::as_str) {
        Some(root) => Some(crate::expand_path(root, &file)?),
        None => None,
    };
    let new_outputs = given.contains_key("save") || given.contains_key("log");
    let logged = given.contains_key("log");
    let mut steps: Vec<Step> = Vec::new();
    let mut blend: Option<PathBuf> = None;
    let mut image: Option<PathBuf> = None;
    for (key, command) in STEPS {
        let Some(value) = post.get(key) else {
            continue;
        };
        let at_step = |mut error: CommandError| {
            error.message = format!("post.{key}: {}", error.message);
            error
        };
        let mut args = match key {
            "save" => match value.as_str() {
                Some(path) => {
                    json!({"path": crate::expand_path(path, &file).map_err(at_step)?, "copy": true})
                }
                None => return Err(invalid("post.save: expected a new .blend path")),
            },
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
        crate::expand_path_params(command, &mut args, &file).map_err(at_step)?;
        let output = if new_outputs && matches!(key, "save" | "preview") {
            // One new view per take, measured on the full image.
            if key == "preview" && blend.is_some() && args.get("attach").is_none() {
                args["attach"] = json!("small");
            }
            let output = Output::prepare(
                key,
                &mut args,
                blend.as_deref(),
                root.as_deref(),
                logged,
                session.scratch_dir,
            )
            .map_err(at_step)?;
            if key == "save" {
                blend = Some(output.path.clone());
            } else {
                image = Some(output.path.clone());
            }
            Some(output)
        } else {
            // A preview that is not staged is rendered straight to the path it names.
            if key == "preview" {
                super::post_files::rendered_in_place(
                    session.engine,
                    &args,
                    root.as_deref(),
                    session.scratch_dir,
                )
                .map_err(at_step)?;
            }
            None
        };
        commands.admit(command, &args).map_err(at_step)?;
        steps.push(Step {
            key,
            command,
            args,
            output,
        });
    }
    let log = match post.get("log") {
        Some(log) => Some(
            Log::prepare(
                log,
                root.as_deref(),
                session.config.script_max_source_bytes,
                session.scratch_dir,
                blend.as_deref(),
                image.as_deref(),
            )
            .map_err(|mut error| {
                error.message = format!("post.log: {}", error.message);
                error
            })?,
        ),
        None => None,
    };
    Ok(Admitted {
        steps,
        log,
        blend,
        new_outputs,
        root,
    })
}

/// A take reports its files, its image and its guide already: what changed stays, without the
/// zero counters and the advisory prose.
fn compact_edit(out: &mut Value) {
    if let Some(changed) = out.get_mut("changed").and_then(Value::as_object_mut) {
        let counts = |v: &mut Value| {
            if let Some(row) = v.as_object_mut() {
                row.retain(|_, v| v.as_u64() != Some(0));
            }
        };
        for (key, value) in &mut *changed {
            if key == "datablocks" {
                if let Some(kinds) = value.as_object_mut() {
                    kinds.values_mut().for_each(counts);
                }
            } else {
                counts(value);
            }
        }
        crate::compact::drop_unset(changed, &["objects", "materials", "datablocks"]);
    }
    if let Some(top) = out
        .pointer_mut("/problems/top")
        .and_then(Value::as_array_mut)
    {
        for issue in top {
            if issue["severity"] == "info"
                && issue.get("fix_hint").is_none()
                && let Some(fields) = issue.as_object_mut()
            {
                fields.remove("message");
            }
        }
    }
}

/// The program's own previews are trials once the take has its image: they stay listed, and
/// one warning names them instead of each being attached.
fn omit_trial_attachments(out: &mut Value) -> usize {
    let Some(trials) = out["previews"].as_array().filter(|a| !a.is_empty()) else {
        return 0;
    };
    let count = trials.len();
    const MAX_NAMED: usize = 5;
    let names = trials
        .iter()
        .take(MAX_NAMED)
        .filter_map(Value::as_str)
        .collect::<Vec<_>>()
        .join(", ");
    let more = if count > MAX_NAMED {
        format!(", +{} more in previews", count - MAX_NAMED)
    } else {
        String::new()
    };
    let warning = format!(
        "Trial previews not attached ({count}): {names}{more}. Read the files or use detail:true to include trials."
    );
    if let Some(warnings) = out["warnings"].as_array_mut() {
        warnings.push(json!(warning));
    } else {
        out["warnings"] = json!([warning]);
    }
    count
}

/// Every float of a step's statistics at five decimals.
fn round_floats(value: &mut Value) {
    match value {
        Value::Number(number) if number.is_f64() => {
            let rounded = number
                .as_f64()
                .filter(|f| f.is_finite())
                .map(|f| (f * 100_000.0).round() / 100_000.0);
            // A negative zero is zero.
            *value = match rounded {
                Some(f) => json!(if f == 0.0 { 0.0 } else { f }),
                None => Value::Null,
            };
        }
        Value::Array(items) => items.iter_mut().for_each(round_floats),
        Value::Object(map) => map.values_mut().for_each(round_floats),
        _ => {}
    }
}

/// The facts of a preview a take keeps.
const PREVIEW_FIELDS: [&str; 22] = [
    "frame",
    "camera",
    "samples",
    "bytes",
    "stats",
    "reference",
    "warnings",
    "source_warnings",
    "stale_scene",
    "canonical_path",
    "auto_baked",
    "auto_bake_skipped",
    "stale_dependencies",
    "problems",
    "trials_omitted",
    "elapsed_ms",
    "queue_wait_ms",
    "eval_ms",
    "exec_ms",
    "render_ms",
    "gpu_wait_ms",
    "kernel_compile_ms",
];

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
    let Admitted {
        steps,
        log,
        blend,
        new_outputs,
        root,
    } = admit(session, params, post)?;
    let (budget_ms, budget_from) = super::budget(params, session.config);
    // The process's one-time work, as it is for the program: not the steps' time.
    super::modules::compile_builtins();
    let start = Instant::now();
    // The program has committed and produced its result: a failed step can be retried without
    // repeating the edit.
    let mut out = vm::run(session, params, origin)?;
    let compact_take = blend.is_some() && params["detail"] != true;
    if compact_take {
        compact_edit(&mut out);
    }
    // The steps run on what is left of the program's budget, a render's time left out of it as
    // it was for the program.
    let waited = out["summary"]["gpu_wait_ms"].as_f64().unwrap_or_default()
        + out["summary"]["render_ms"].as_f64().unwrap_or_default();
    let budget = Arc::new(Budget::resumed(
        budget_ms,
        budget_from,
        start,
        Duration::from_secs_f64(waited.max(0.) / 1000.),
    ));
    // Post steps share the program's result budget, and its inline size when the program's
    // result stayed inline. The receipt has its own file, so result_file is the return value
    // alone, after a step's error too.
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
    let cancel = session.cancel.clone();
    let cancelled_now = move || cancel.as_ref().is_some_and(|check| check());
    let before_step = |budget: &Budget| {
        if cancelled_now() {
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
            Ok(())
        }
    };
    let ms = |duration: Duration| round3(duration.as_secs_f64() * 1000.);
    let mut receipt = json!({});
    let mut completed: Vec<&str> = Vec::new();
    let mut trials_omitted = 0;
    let mut last = "post";
    for Step {
        key,
        command,
        args,
        output,
    } in steps
    {
        last = key;
        let step_start = Instant::now();
        let waited_before = budget.waited();
        let result = before_step(&budget).and_then(|()| {
            with_budget(Arc::clone(&budget), || {
                let Some(output) = output else {
                    // The program may have changed the frame, the format or what the path
                    // leads to: the file is checked again where it is written.
                    if key == "preview" {
                        super::post_files::rendered_in_place(
                            session.engine,
                            &args,
                            root.as_deref(),
                            session.scratch_dir,
                        )?;
                    }
                    return session.commands.dispatch(session.engine, command, args);
                };
                let published = output.begin().and_then(|()| {
                    if key == "save" {
                        session.commands.save_copy(
                            session.engine,
                            args,
                            &output.path,
                            &mut |value| output.link(value, &cancelled_now),
                        )
                    } else {
                        let value = session.commands.dispatch(session.engine, command, args)?;
                        if let Some(slot) = session.commands.review_slot() {
                            keep_review(slot, session.scratch_dir, &value);
                        }
                        output.link(value, &cancelled_now)
                    }
                });
                output.end();
                published
            })
        });
        match result {
            Ok(mut value) => {
                completed.push(key);
                // One image is attached; every path stays listed, in call order.
                if key == "preview" && compact_take && value["preview"]["path"].is_string() {
                    trials_omitted = omit_trial_attachments(&mut out);
                    if trials_omitted > 0 {
                        value["trials_omitted"] = json!(trials_omitted);
                    }
                }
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
                                && (list != "files" || paths.len() < vm::MAX_FILES || new_outputs)
                                && !paths.contains(path)
                            {
                                paths.push(path.clone());
                            }
                        }
                    }
                }
                if key == "preview" && compact_take {
                    if let Some(reference) =
                        value.get_mut("reference").and_then(Value::as_object_mut)
                        && reference.contains_key("guide")
                    {
                        reference.retain(|key, _| key == "guide");
                    }
                    if let Some(stats) = value.get_mut("stats").and_then(Value::as_object_mut) {
                        stats.retain(|key, _| {
                            matches!(
                                key.as_str(),
                                "width" | "height" | "mean_luma" | "clipped_pct" | "is_blank"
                            )
                        });
                        crate::compact::drop_unset(stats, &["is_blank"]);
                    }
                    if value.get("stats").is_some() {
                        round_floats(&mut value["stats"]);
                    }
                    if let Some(fields) = value.as_object_mut() {
                        crate::compact::drop_unset(
                            fields,
                            &["warnings", "first_render_in_session"],
                        );
                    }
                }
                // What evaluates this edit stays. The image and the output paths are in the
                // run's lists already, and a snapshot's backing file is the session's own.
                if let Some(fields) = value.as_object_mut() {
                    match key {
                        "checkpoint" => {
                            fields.retain(|k, _| matches!(k.as_str(), "name" | "bytes" | "parent"))
                        }
                        "preview" => fields.retain(|k, _| {
                            PREVIEW_FIELDS.contains(&k.as_str()) || k == "first_render_in_session"
                        }),
                        _ => {}
                    }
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
        error["elapsed_ms"] = json!(ms(step_start.elapsed()));
        error["gpu_wait_ms"] = json!(ms(budget.waited().saturating_sub(waited_before)));
        break;
    }
    // A log row is the last thing published. Its acknowledgement is counted in the receipt's
    // size now, and the row is appended only once a receipt that needed a file has one.
    let bytes = receipt.to_string();
    let mut size = bytes.len();
    let log = log.filter(|_| receipt.get("error").is_none()).map(|log| {
        last = "log";
        let confirmation = log.receipt();
        size +=
            "\"log\":".len() + confirmation.to_string().len() + usize::from(!completed.is_empty());
        (log, confirmation)
    });
    if (size > inline && (!completed.is_empty() || receipt.get("error").is_some()))
        || size as u64 > remaining
    {
        let path = session
            .scratch_dir
            .join(format!("script-post-{}.json", session.command_count));
        let status = |code: ErrorCode, message: String| {
            json!({"error": {
                "code": code,
                "failed": last,
                "message": message,
                "details": {"completed": completed},
                "elapsed_ms": ms(start.elapsed()),
                "gpu_wait_ms": ms(budget.waited()),
            }})
        };
        // A large error is under the cap as well: the status is short even when the program's
        // result alone used the budget.
        if size as u64 > remaining {
            receipt = status(
                ErrorCode::ScriptError,
                "Post result exceeds max_result_mb; the edit and completed steps stand.".into(),
            );
        } else if let Err(error) = std::fs::write(&path, &bytes) {
            receipt = status(
                ErrorCode::InternalError,
                format!("Cannot write post result: {error}; the edit stands."),
            );
        } else {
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
            receipt = file;
        }
    }
    if let Some((log, confirmation)) = log
        && receipt.get("error").is_none()
    {
        let step_start = Instant::now();
        match before_step(&budget).and_then(|()| log.append(&cancelled_now)) {
            Ok(()) => receipt["log"] = confirmation,
            Err(error) => {
                receipt["error"] = json!(error.to_body());
                let error = &mut receipt["error"];
                error["failed"] = json!("log");
                error["elapsed_ms"] = json!(ms(step_start.elapsed()));
                error["gpu_wait_ms"] = json!(0);
            }
        }
    }
    // Which image is attached is said even when the receipt went to a file or the log failed.
    if trials_omitted != 0 && receipt["preview"].is_null() {
        receipt["preview"]["trials_omitted"] = json!(trials_omitted);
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
    out["post"] = receipt;
    Ok(out)
}
