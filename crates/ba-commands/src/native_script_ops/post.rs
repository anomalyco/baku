//! `script.run` with `post`: the program runs and commits, then its steps run in this same
//! call, each a command of the session. A step never queues a job or interprets a program.
//!
//! A step that writes a file names a new one. Its path is pinned before the program runs (the
//! program may switch files), no link may stand in it, and it is checked again when the step
//! runs, so a take never replaces a file that was there.

use super::budget::{Budget, round3, with_budget};
use super::fs::real_path;
use super::{CommandHost, MAX_RESULT_BYTES, ScriptOrigin, Session, vm};
use ba_protocol::{CommandError, ErrorCode};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::Arc;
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

fn at(path: &Path, problem: impl std::fmt::Display) -> CommandError {
    invalid(format!("{}: {problem}", path.display()))
}

/// The file a step will write, with its folder resolved now: `//` against the file open before
/// the program runs, and every link in the folder followed. The file itself is never resolved:
/// a link there, even a dangling one, is refused.
fn destination(raw: &str, blend: &str, root: Option<&Path>) -> Result<PathBuf, CommandError> {
    let path = PathBuf::from(crate::expand_path(raw, blend)?);
    if !path.is_absolute() {
        return Err(at(
            &path,
            "expected an absolute path, or // beside the open file",
        ));
    }
    let (Some(parent), Some(leaf)) = (path.parent(), path.file_name()) else {
        return Err(at(&path, "expected a file name"));
    };
    let Some(folder) = real_path(parent) else {
        return Err(at(&path, "the folder does not resolve"));
    };
    let pinned = folder.join(leaf);
    // An output addressed inside the program's root must not follow a redirect out of it.
    if let Some(root) = root
        && path.starts_with(root)
        && !pinned.starts_with(root)
    {
        return Err(at(&path, "post path resolves outside the script root"));
    }
    Ok(pinned)
}

/// A pinned path must be new: no file there, and no link in any folder above it.
fn fresh(path: &Path) -> Result<(), CommandError> {
    for part in path.ancestors() {
        match std::fs::symlink_metadata(part) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(at(part, e)),
            Ok(meta) if meta.is_symlink() => return Err(at(part, "symlinks are refused")),
            Ok(_) if part == path => return Err(at(path, "already exists; choose a new path")),
            Ok(meta) if meta.is_dir() => {}
            Ok(_) => return Err(at(part, "expected a regular file under a directory")),
        }
    }
    Ok(())
}

/// The session's scratch folder holds its own files: results, previews, kept file states and
/// snapshots. A step does not write among them.
fn outside_scratch(path: &Path, scratch: &Path) -> Result<(), CommandError> {
    let Some(scratch) = real_path(scratch) else {
        return Ok(());
    };
    if let Ok(rest) = path.strip_prefix(&scratch) {
        let name = rest
            .iter()
            .next()
            .unwrap_or_default()
            .to_string_lossy()
            .to_ascii_lowercase();
        if name.starts_with("script-")
            || name.starts_with("preview-")
            || name.starts_with('.')
            || name == "shader-cache"
            || name == crate::file_rollback::STORE_DIR
            || name.ends_with(".blend")
        {
            return Err(at(
                path,
                "choose a path outside the session's private scratch files",
            ));
        }
    }
    Ok(())
}

/// One step: its name, its command, its parameters and the new file it writes, if any.
struct Step {
    key: &'static str,
    command: &'static str,
    args: Value,
    output: Option<PathBuf>,
}

/// The steps `post` names, as the calls they make, each admitted before the program's first
/// write.
fn admit(session: &Session<'_>, params: &Value, post: &Value) -> Result<Vec<Step>, CommandError> {
    let commands: &dyn CommandHost = &*session.commands;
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
            "post.log: this host keeps no take log yet",
        )
        .with_hint("Drop post.log; write the row yourself with fs.write under the run's root."));
    }
    let blend = session.engine.file_path();
    let root = match params.get("root").and_then(Value::as_str) {
        Some(root) => Some(super::fs::Jail::root_param(root).map_err(invalid)?),
        None => None,
    };
    let pin = |key: &str, raw: &str| -> Result<PathBuf, CommandError> {
        let path = destination(raw, &blend, root.as_deref())
            .and_then(|path| fresh(&path).map(|()| path))
            .and_then(|path| outside_scratch(&path, session.scratch_dir).map(|()| path));
        path.map_err(|mut error| {
            error.message = format!("post.{key}: {}", error.message);
            error
        })
    };
    let mut steps: Vec<Step> = Vec::new();
    let mut saved: Option<PathBuf> = None;
    for (key, command) in STEPS {
        let Some(value) = post.get(key) else {
            continue;
        };
        let mut output = None;
        let args = match key {
            "save" => {
                let Some(raw) = value.as_str() else {
                    return Err(invalid("post.save: expected the path of a new .blend"));
                };
                let path = pin(key, raw)?;
                saved = Some(path.clone());
                output = Some(path.clone());
                json!({"path": path, "copy": true})
            }
            "preview" => {
                let mut args = value.clone();
                if !args.is_object() {
                    return Err(invalid("post.preview: expected render.frame's parameters"));
                }
                let path = match (args.get("path").and_then(Value::as_str), &saved) {
                    (Some(raw), _) => Some(pin(key, raw)?),
                    // One new view beside the take it shows.
                    (None, Some(saved)) => {
                        let beside = saved.with_extension("png");
                        Some(pin(key, &beside.to_string_lossy())?)
                    }
                    (None, None) => None,
                };
                if let Some(path) = path {
                    if saved.as_ref() == Some(&path) {
                        return Err(invalid(format!(
                            "Conflicting post paths: {} names both the save and the preview",
                            path.display()
                        )));
                    }
                    args["path"] = json!(path);
                    if saved.is_some() && args.get("attach").is_none() {
                        args["attach"] = json!("small");
                    }
                    output = Some(path);
                }
                args
            }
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
        steps.push(Step {
            key,
            command,
            args,
            output,
        });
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
                kinds.retain(|_, row| row.as_object().is_none_or(|row| !row.is_empty()));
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
    let steps = admit(session, params, post)?;
    let (budget_ms, budget_from) = super::budget(params, session.config);
    let start = Instant::now();
    // The program has committed and produced its result: a failed step can be retried without
    // repeating the edit.
    let mut out = vm::run(session, params, origin)?;
    let saves = steps.iter().any(|step| step.key == "save");
    if saves && params["detail"] != true {
        compact_edit(&mut out);
    }
    // The steps run on what is left of the program's budget, a render's time left out of it as
    // it was for the program.
    let waited = out["summary"]["gpu_wait_ms"].as_f64().unwrap_or_default();
    let budget = Arc::new(Budget::resumed(
        budget_ms,
        budget_from,
        start,
        Duration::from_secs_f64(waited.max(0.) / 1000.),
    ));
    // Post steps share the program's result budget.
    let program_bytes = out["result_bytes"]
        .as_u64()
        .unwrap_or_else(|| out["result"].to_string().len() as u64);
    let remaining = super::max_result_mb(params)
        .saturating_mul(1 << 20)
        .saturating_sub(program_bytes);
    let mut receipt = json!({});
    let mut completed: Vec<&str> = Vec::new();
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
            // A name taken while the program ran is not replaced either.
            let free = output.as_deref().map_or(Ok(()), |path| {
                fresh(path).map_err(|mut error| {
                    error.message = format!("post.{key}: {}", error.message);
                    error
                })
            });
            free.and_then(|()| {
                with_budget(Arc::clone(&budget), || {
                    session.commands.dispatch(session.engine, command, args)
                })
            })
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
    } else if bytes.len() > MAX_RESULT_BYTES {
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
