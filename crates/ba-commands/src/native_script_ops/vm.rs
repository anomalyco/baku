//! One run of a program: prepare its source and imports, run it in the confined VM on this
//! thread against the document engine, then commit what it did or put everything back.

use super::budget::{Budget, round3, with_budget};
use super::fs::Jail;
use super::modules::{self, STUB, STUB_LINES};
use super::origin::{PERMISSION_DENIED, Policy, ScriptOrigin, denied};
use super::rna::{command_thrown, not_serving};
use super::scope::{Refs, Run, Stats, enter, with_run};
use super::{CancelCheck, MAX_RESULT_BYTES, Session};
use crate::handlers::script_modules::{Roots, SourceLimits, Stats as ImportStats};
use crate::native_core_ops::mesh::buffers::with_columns;
use ba_protocol::{CommandError, ErrorCode};
use psychoscript::{
    DiagnosticKind, HostError, HostFunction, HostValue, LimitNames, Limits, Outcome,
    ProgramOptions, Returned, RunOutcome, Runtime, Suspender, TypedArray, TypedKind,
};
use psychoscript_std::modules::ModuleError;
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// ba results nest deeper than the VM's default (scene graphs, node trees).
const MAX_VALUE_DEPTH: usize = 128;
/// The steps a program a file carries may take: a compute-only loop that never awaits the host
/// stops here even if the watcher's suspend is refused.
const FILE_SCRIPT_MAX_STEPS: u64 = 100_000_000;
/// The longest the run's watcher sleeps between cancellation checks, and the shortest.
const WATCH_SLICE: Duration = Duration::from_millis(5);
const WATCH_FLOOR: Duration = Duration::from_millis(1);
/// The most files and previews a run's result lists.
pub(super) const MAX_FILES: usize = 20;

/// A position the VM reports in the stub-prefixed source, as the program's own.
pub(super) fn program_location((line, column): (u32, u32)) -> (u32, u32) {
    (line.saturating_sub(STUB_LINES).max(1), column)
}

/// How the result is shaped and how errors name the program.
struct Shape {
    inline_result: bool,
    detail: bool,
    result_file: PathBuf,
    program: String,
    program_param: &'static str,
    roots: Roots,
    discard_result: bool,
    origin: ScriptOrigin,
    commands: Vec<String>,
}

fn invalid(message: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message)
}

/// Absolute paths are explicit source files, independent of fs permissions. A relative path
/// resolves within the supplied root.
fn entry_path(path: &str, root: Option<&Path>) -> Result<PathBuf, CommandError> {
    let refused = |message: String| {
        let message = message.replace("fs.script ", "path ");
        invalid(format!("script.run: {message}"))
            .with_hint("Pass an absolute program path, or a relative path under root.")
    };
    if let Some(root) = root.filter(|_| !Path::new(path).is_absolute()) {
        let resolved = Jail::new(Some(root.to_path_buf()), Vec::new(), u64::MAX)
            .resolve("script", path, false)
            .map_err(refused)?;
        if !resolved.is_file() {
            return Err(refused(format!(
                "path {} is not a file",
                resolved.display()
            )));
        }
        return Ok(std::fs::canonicalize(&resolved).unwrap_or(resolved));
    }
    let given = PathBuf::from(path);
    given
        .is_absolute()
        .then(|| std::fs::canonicalize(&given).ok())
        .flatten()
        .filter(|p| p.is_file())
        .ok_or_else(|| {
            refused(format!(
                "path {} is not an absolute path to a readable file",
                given.display()
            ))
        })
}

/// The source of the program file, read only after its size is checked.
fn read_source_file(path: &Path, max_source: usize) -> Result<String, CommandError> {
    use std::io::Read;
    let unreadable = |error: std::io::Error| {
        invalid(format!(
            "script.run: path '{}' is not readable: {error}",
            path.display()
        ))
        .with_hint("Pass a readable UTF-8 .js file.")
    };
    let too_big = |bytes: Option<u64>| {
        let size = bytes.map_or(String::new(), |bytes| format!(" {bytes} bytes,"));
        invalid(format!(
            "script.run: the program is{size} over config.script_max_source_bytes {max_source}"
        ))
        .with_hint("Raise config.script_max_source_bytes, or split the program into modules (module_paths).")
        .with_details(json!({"bytes": bytes, "script_max_source_bytes": max_source}))
    };
    let meta = std::fs::metadata(path).map_err(unreadable)?;
    if !meta.is_file() {
        return Err(invalid(format!(
            "script.run: path '{}' is not a file",
            path.display()
        ))
        .with_hint("Pass the path of a .js file."));
    }
    if meta.len() > max_source as u64 {
        return Err(too_big(Some(meta.len())));
    }
    let file = std::fs::File::open(path).map_err(unreadable)?;
    // One byte over the cap: a file that grew since the stat is still refused.
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    file.take(max_source as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(unreadable)?;
    if bytes.len() > max_source {
        return Err(too_big(None));
    }
    String::from_utf8(bytes).map_err(|_| {
        invalid(format!(
            "script.run: path '{}' is not UTF-8 text",
            path.display()
        ))
        .with_hint("A program is UTF-8 JavaScript; save it as UTF-8 without a byte-order mark.")
    })
}

fn module_roots(
    params: &Value,
    config: &ba_protocol::BaConfig,
    blend: &str,
) -> Result<Roots, CommandError> {
    // `//` and `~` are expanded as the root's are; `//` taken as written would be the
    // filesystem's root.
    let expand = |raw: &str| -> Result<PathBuf, CommandError> {
        let path = crate::expand_path(raw, blend)?;
        if path.starts_with("//") && !cfg!(windows) {
            return Err(invalid(format!(
                "script.run: module path '{raw}' is relative to the open .blend and was not expanded"
            )));
        }
        Ok(PathBuf::from(path))
    };
    let not_paths = || invalid("script.run: module_paths: expected an array of directory paths");
    let paths: Vec<PathBuf> = match params.get("module_paths") {
        None | Some(Value::Null) => config
            .script_module_paths
            .iter()
            .map(|path| expand(&path.to_string_lossy()))
            .collect::<Result<_, _>>()?,
        Some(Value::Array(list)) => list
            .iter()
            .map(|entry| expand(entry.as_str().ok_or_else(not_paths)?))
            .collect::<Result<_, _>>()?,
        Some(_) => return Err(not_paths()),
    };
    Roots::new(&paths).map_err(|message| {
        invalid(format!("script.run: {message}")).with_hint(
            "module_paths (or config.script_module_paths) must name existing directories.",
        )
    })
}

/// (file, line, column) of a stack line: `at f (file:1:2)` or `at file:1:2`.
fn frame_location(line: &str) -> Option<(String, u32, u32)> {
    let rest = line.trim().strip_prefix("at ")?;
    let inner = match (rest.rfind('('), rest.strip_suffix(')')) {
        (Some(open), Some(body)) => &body[open + 1..],
        _ => rest.rsplit(' ').next()?,
    };
    let mut parts = inner.rsplitn(3, ':');
    let column = parts.next()?.parse().ok()?;
    let line = parts.next()?.parse().ok()?;
    let file = parts.next()?.to_string();
    (!file.is_empty()).then_some((file, line, column))
}

fn program_site(file: &str, line: u32, column: u32, shape: &Shape) -> (String, u32, u32) {
    if file == "<program>" {
        let (line, column) = program_location((line, column));
        (shape.program.clone(), line, column)
    } else {
        (shape.roots.display(file), line, column)
    }
}

/// A stack line with its frame as the program knows it; None for a builtin's frame.
fn program_frame(line: &str, shape: &Shape) -> Option<String> {
    let Some((file, at, column)) = frame_location(line) else {
        return Some(line.to_string());
    };
    if modules::builtin_frame(&file) {
        return None;
    }
    let raw = format!("{file}:{at}:{column}");
    let (file, at, column) = program_site(&file, at, column, shape);
    Some(line.replacen(&raw, &format!("{file}:{at}:{column}"), 1))
}

/// Where an error happened, as the program knows it: the innermost frame that is not a
/// builtin's, or, for an error without frames (a syntax error), its place in the program.
fn error_site(
    message: &str,
    location: Option<(u32, u32)>,
    shape: &Shape,
) -> Option<(String, u32, u32)> {
    let frames: Vec<_> = message.lines().filter_map(frame_location).collect();
    if frames.is_empty() {
        return location.map(|(line, column)| program_site("<program>", line, column, shape));
    }
    frames
        .into_iter()
        .find(|(file, ..)| !modules::builtin_frame(file))
        .map(|(file, line, column)| program_site(&file, line, column, shape))
}

/// A program whose imports could not be prepared. `details.param` is the input to fix.
fn prepare_error(error: ModuleError, shape: &Shape) -> CommandError {
    let program_param = shape.program_param;
    match error {
        ModuleError::Parse { name, diagnostic } | ModuleError::Compile { name, diagnostic } => {
            let (file, location, param) = if name == "<program>" {
                let location = diagnostic.location.map(program_location);
                (shape.program.clone(), location, program_param)
            } else {
                (
                    shape.roots.display(&name),
                    diagnostic.location,
                    "module_paths",
                )
            };
            let message = diagnostic.message_lossy();
            let first = message.lines().next().unwrap_or("").trim();
            let mut details = json!({"kind": diagnostic.kind.name(), "file": file, "param": param});
            let at = match location {
                Some((line, column)) => {
                    details["line"] = json!(line);
                    details["column"] = json!(column);
                    format!("{file}:{line}:{column}")
                }
                None => file,
            };
            let hint = match location {
                Some(_) => diagnostic.suggestions_lossy().into_iter().next(),
                None => Some("config.script_max_source_bytes caps the program and each module; raise it or split the module.".to_string()),
            };
            let error = invalid(format!("{at}: {first}")).with_details(details);
            match hint {
                Some(hint) => error.with_hint(hint),
                None => error,
            }
        }
        ModuleError::Load {
            referrer,
            specifier,
            message,
        } => {
            let message = if message.contains(&format!("'{specifier}'")) {
                message
            } else {
                format!("import '{specifier}': {message}")
            };
            let (by, param) = match referrer {
                Some(referrer) => (
                    format!(" (imported by {})", shape.roots.display(&referrer)),
                    "module_paths",
                ),
                None => (String::new(), program_param),
            };
            invalid(format!("script.run: {message}{by}"))
            .with_details(json!({"import": specifier, "param": param}))
            .with_hint("Imports load \"bpy\", \"mathutils\", \"bpy_extras.object_utils\" and files under module_paths (or config.script_module_paths): import './x.js' or 'dir/x.js', never an absolute path or one leaving them.")
        }
        other => CommandError::new(ErrorCode::InternalError, format!("script.run: {other}")),
    }
}

/// Match the VM's or the binding's diagnostic, not a word somewhere in the program.
fn repair_hint(first: &str) -> Option<String> {
    let hint = match first {
        msg if msg.starts_with("TypeError: ") && msg.ends_with(".toArray is not a function.") => {
            "Use Array.from(D.objects) for a collection, or [v.x, v.y, v.z] for a 3D vector."
        }
        msg if msg.starts_with("TypeError: Cannot read properties of null") => {
            "Check the reference before use. A collection lookup returns null on a miss; scene.inspect lists object names."
        }
        msg if msg.contains("collections are changed through their functions") => {
            "Use the collection method, e.g. C.scene.collection.objects.link(ob) after D.objects.new(name, data)."
        }
        msg if msg.starts_with("StructRNA has been removed") => {
            "Get a fresh handle after removal or a file change, e.g. D.objects.get(name)."
        }
        msg if msg.starts_with("bpy.ops.") && msg.contains(": Unknown operator argument '") => {
            let (op, _) = msg.strip_prefix("bpy.ops.")?.split_once(':')?;
            return Some(format!(
                "Check this operator's parameters: await ba.schema.describe({{id:'{op}', kind:'operator'}})."
            ));
        }
        _ => return None,
    };
    Some(hint.into())
}

/// For "ba.x.y is not a function": why a program a .blend carries cannot call a real command,
/// or the closest ba command name.
fn name_hint(message: &str, shape: &Shape) -> Option<String> {
    let first = message.lines().next()?;
    let start = first.find("ba.")?;
    let name: String = first[start + 3..]
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '.')
        .collect();
    let name = name.trim_end_matches('.');
    if !first.contains("is not a function") || name.is_empty() {
        return None;
    }
    if !shape.origin.permits_command(name) && shape.commands.iter().any(|cmd| cmd == name) {
        return Some(format!(
            "{PERMISSION_DENIED}: ba.{name} is outside the closed profile of a program carried in a .blend, which reads and edits the open scene in memory and has no configuration, session lifecycle, file, render, bake or snapshot authority. Send the program with script.run code or path for the session's full authority."
        ));
    }
    let best = shape
        .commands
        .iter()
        .map(|cmd| (ba_spec::edit_distance(cmd, name), cmd))
        .min()?;
    (best.0 <= 3).then(|| {
        format!(
            "No command ba.{name}; did you mean ba.{}? ba describe {} lists its parameters.",
            best.1, best.1
        )
    })
}

/// What the run reports of the files and previews a command's result names.
fn collect(run: &mut Run<'_>, cmd: &str, value: &Value) {
    if let Some(warnings) = value.get("warnings").and_then(Value::as_array) {
        for warning in warnings.iter().filter_map(Value::as_str) {
            let line = format!("{cmd}: {warning}");
            if run.warnings.len() < 20 && !run.warnings.contains(&line) {
                run.warnings.push(line);
            }
        }
    }
    if let Some(path) = value["preview"]["path"].as_str()
        && !run.previews.iter().any(|f| f == path)
    {
        run.previews.push(path.to_string());
    }
    // A call whose path is an input or internal scratch, not a file it wrote for the caller.
    const NOT_WRITTEN: [&str; 9] = [
        "image.stats",
        "image.diff",
        "session.open",
        "snapshot.save",
        "snapshot.restore",
        "asset.library",
        "asset.import",
        "asset.load",
        "asset.catalog",
    ];
    if NOT_WRITTEN.contains(&cmd) {
        return;
    }
    let mut add = |path: &str| {
        if run.files.len() < MAX_FILES && !run.files.iter().any(|f| f == path) {
            run.files.push(path.to_owned());
        }
    };
    if cmd.starts_with("texture.") || cmd == "bake.maps" {
        let key = if cmd == "bake.maps" { "paths" } else { "files" };
        for path in value[key].as_array().into_iter().flatten() {
            if let Some(path) = path.as_str() {
                add(path);
            }
        }
    }
    const FILES: [&str; 7] = [".glb", ".png", ".jpg", ".jpeg", ".exr", ".mp4", ".blend"];
    for key in ["path", "out_path", "mp4", "video", "video_path"] {
        if let Some(path) = value.get(key).and_then(Value::as_str)
            && FILES
                .iter()
                .any(|ext| path.to_ascii_lowercase().ends_with(ext))
        {
            add(path);
        }
    }
}

/// One ba call from the program: the authority boundary below JavaScript. A program the .blend
/// carries reaches only the commands of its closed profile, whatever name it reaches them by.
fn dispatch(run: &mut Run<'_>, cmd: &str, params: Value) -> Result<Value, CommandError> {
    if let Some(error) = run.policy.command_refusal(cmd) {
        return Err(error);
    }
    if run.policy.confined() {
        let origin = run.policy.origin;
        let given = |keys: &[&str]| {
            keys.iter()
                .any(|key| params.get(*key).is_some_and(|value| !value.is_null()))
        };
        if cmd == "mesh.compare" && given(&["heatmap_out"]) {
            return Err(denied(
                "write a mesh heatmap",
                origin,
                "a file program can compare in memory only",
            ));
        }
        if cmd == "scene.lint" && given(&["baseline", "save_baseline", "crops"]) {
            return Err(denied(
                "read or write lint files",
                origin,
                "a program carried in a .blend can lint in memory only",
            ));
        }
        if cmd == "camera.fit" && given(&["reference", "image", "images"]) {
            return Err(denied(
                "fit the camera to an image",
                origin,
                "camera.fit with an image reads that file; a program carried in a .blend edits the scene in memory and has no file access",
            ));
        }
    }
    // A background job is a client's handle on a call, not something a program can wait on.
    if params.get("background") == Some(&Value::Bool(true)) {
        return Err(invalid(
            "background: true is only supported on top-level CLI/MCP calls, not inside script.run",
        )
        .with_hint(format!(
            "Run 'ba {cmd} --background true' at the top level (or the MCP tool with background: true), then job.wait for the result; a call inside script.run always runs synchronously, so drop background here."
        )));
    }
    if run.commands.writes_scene(cmd, &params) {
        run.touched = true;
        run.wrote = true;
    }
    let is_copy_save = cmd == "session.save" && params.get("copy") == Some(&Value::Bool(true));
    let result = run.commands.dispatch(run.engine, cmd, params);
    if let Ok(value) = &result {
        // A command that saves or replaces the open file changes what the session holds, the
        // file's path and generation included: a failed run puts that back and says so.
        if matches!(
            cmd,
            "session.save" | "session.open" | "snapshot.restore" | "session.reset"
        ) {
            run.touched = true;
        }
        match cmd {
            "session.save" => {
                if !is_copy_save {
                    run.clean = run.engine.checkpoint();
                }
                if let Some(path) = value["path"].as_str()
                    && !run.saved.iter().any(|saved| saved == path)
                {
                    run.saved.push(path.to_owned());
                }
            }
            "session.open" => {
                run.clean = run.engine.checkpoint();
                run.replaced = Some(json!({"command": cmd, "path": value["path"]}));
            }
            "snapshot.restore" => {
                run.replaced = Some(json!({"command": cmd, "name": value["name"]}));
            }
            "session.reset" => {
                run.clean = run.engine.checkpoint();
                run.replaced = Some(json!({"command": cmd}));
            }
            _ => {}
        }
    }
    result
}

/// The scene a rollback put back and the sentence that says so, when the run replaced the open
/// document or began with an empty one.
fn rolled_back_to(run: &Run<'_>) -> Option<(Value, String)> {
    let engine = &*run.engine;
    let scene = engine.active_scene().ok();
    let objects = scene
        .and_then(|scene| engine.collection_items(scene, "objects").ok())
        .map_or(0, |objects| objects.len());
    if run.replaced.is_none() && objects != 0 {
        return None;
    }
    let camera = scene
        .and_then(|scene| engine.ptr(scene, "camera").ok().flatten())
        .and_then(|camera| engine.value(camera).ok())
        .map(|camera| camera.id_name().to_owned());
    let path = engine.file_path();
    let shown = match &camera {
        Some(name) => format!("camera '{name}'"),
        None => "no camera".into(),
    };
    let counted = match objects {
        1 => "1 object".to_string(),
        n => format!("{n} objects"),
    };
    let held = if path.is_empty() {
        format!("an unsaved scene ({counted}, {shown})")
    } else {
        format!("{path} ({counted}, {shown})")
    };
    let mut sentence = format!("The scene was rolled back to before the run: {held}.");
    if let Some(replaced) = &run.replaced {
        let command = replaced["command"].as_str().unwrap_or_default();
        sentence.push_str(
            &match (replaced["path"].as_str(), replaced["name"].as_str()) {
                (Some(loaded), _) => format!(" The run's {command} of {loaded} was undone."),
                (_, Some(name)) => format!(" The run's {command} of '{name}' was undone."),
                _ => format!(" The run's {command} was undone."),
            },
        );
    }
    let scene = json!({
        "filepath": (!path.is_empty()).then_some(path),
        "objects": objects,
        "camera": camera,
    });
    Some((scene, sentence))
}

/// A command as a function of the program: it runs at the call, in order, and the program gets
/// a promise of its result.
fn command_fn(cmd: String) -> HostFunction {
    HostFunction::new(move |args, call| {
        let location = call.location().map(program_location);
        let result = with_run(|run| {
            if run.cancelled() {
                return Err(CommandError::new(
                    ErrorCode::JobCancelled,
                    "script.run cancelled",
                ));
            }
            let started = Instant::now();
            let params = match args.first() {
                None | Some(HostValue::Undefined | HostValue::Null) => Ok((json!({}), None)),
                // The vertex columns go to the command typed, beside its JSON.
                Some(value) if cmd == "mesh.from_buffers" => {
                    super::columns::split(value).map(|(params, columns)| (params, Some(columns)))
                }
                // A typed array reaches any other command as an array of its numbers.
                Some(value) => super::rna::to_json(value).map(|params| (params, None)),
            }
            .map_err(|error| invalid(format!("Invalid parameters for '{cmd}': {}", error.message)));
            let result = params.and_then(|(params, columns)| match columns {
                Some(columns) => with_columns(columns, || dispatch(run, &cmd, params)),
                None => dispatch(run, &cmd, params),
            });
            run.stats.record(&cmd, &result, location, started);
            if let Ok(value) = &result {
                collect(run, &cmd, value);
            }
            result
        });
        let value = match result {
            Some(Ok(value)) => Ok(HostValue::from_json(&value)),
            Some(Err(error)) if error.code == ErrorCode::JobCancelled => Err(HostValue::Interrupt),
            Some(Err(error)) => Err(command_thrown(&cmd, &error)),
            None => Err(not_serving(&cmd)),
        };
        Returned::Pending(Box::pin(std::future::ready(value)))
    })
}

/// The `ba` namespace: `ba.<group>.<cmd>` for every command of the sorted list under `prefix`.
fn namespace(prefix: &str, commands: &[String]) -> HostValue {
    let mut keys: Vec<&str> = commands
        .iter()
        .filter_map(|name| name.strip_prefix(prefix)?.split('.').next())
        .collect();
    keys.dedup();
    HostValue::Object(
        keys.into_iter()
            .map(|key| {
                let name = format!("{prefix}{key}");
                let value = if commands.binary_search(&name).is_ok() {
                    HostValue::Function(command_fn(name))
                } else {
                    namespace(&format!("{name}."), commands)
                };
                (key.into(), value)
            })
            .collect(),
    )
}

/// A failed fs call as the Error the program catches.
fn fs_thrown(run: &mut Run<'_>, op: &str, error: CommandError) -> HostValue {
    let error = if error.fix_hint.is_some() {
        error
    } else {
        error.with_hint(
            "fs reads and writes UTF-8 text or binary data under script.run root (module paths read only); fs.list, fs.exists and fs.stat work for any file. Paths are relative to the root, or absolute inside it.",
        )
    };
    let mut thrown = HostError::new(error.message.clone())
        .with_field("code", error.code.as_str())
        .with_field("command", format!("fs.{op}"))
        .with_field("retryable", error.code.is_retryable())
        .with_field("fix_hint", error.fix_hint.clone().unwrap_or_default());
    if let Some(details) = &error.details {
        thrown = thrown.with_field("details", HostValue::from_json(details));
    }
    run.stats.last_error = Some((error.message.clone(), error));
    HostValue::Error(Box::new(thrown))
}

fn fs_call(
    op: &'static str,
    body: fn(&mut Run<'_>, &[HostValue]) -> Result<HostValue, CommandError>,
) -> HostValue {
    HostValue::Function(HostFunction::new(move |args, _| {
        let outcome = with_run(|run| {
            if run.cancelled() {
                return Err(HostValue::Interrupt);
            }
            body(run, &args).map_err(|error| fs_thrown(run, op, error))
        });
        outcome.unwrap_or_else(|| Err(not_serving(&format!("fs.{op}"))))
    }))
}

fn fs_path(op: &str, args: &[HostValue], default: Option<&str>) -> Result<String, CommandError> {
    match args.first() {
        Some(HostValue::String(path)) => Ok(path.to_string_lossy().into_owned()),
        None | Some(HostValue::Undefined) if default.is_some() => {
            Ok(default.unwrap_or_default().to_owned())
        }
        _ => Err(invalid(format!("fs.{op}(path): path is a string"))),
    }
}

/// fs.write and fs.write_bytes: confined to the root, journaled for the run's rollback.
fn fs_write(
    run: &mut Run<'_>,
    op: &str,
    path: &str,
    data: &[u8],
) -> Result<HostValue, CommandError> {
    let jail = Arc::clone(&run.jail);
    let mut tracked = None;
    let files = run.commands.files();
    let result = jail.write(op, path, data, &mut |full| {
        tracked = files.before_write(full)?;
        Ok(())
    });
    if let Some(key) = &tracked {
        files.after_write(key);
    }
    let full = result?.to_string_lossy().into_owned();
    if !run.files.contains(&full) {
        run.files.push(full.clone());
    }
    Ok(HostValue::from(full))
}

/// The `fs` global.
fn fs_object() -> HostValue {
    HostValue::object([
        (
            "read",
            fs_call("read", |run, args| {
                let path = fs_path("read", args, None)?;
                run.jail.read(&path).map(HostValue::from)
            }),
        ),
        (
            "write",
            fs_call("write", |run, args| {
                let path = fs_path("write", args, None)?;
                let Some(HostValue::String(text)) = args.get(1) else {
                    return Err(invalid(format!(
                        "fs.write('{path}', text): text is a string; JSON.stringify data first"
                    )));
                };
                let text = text.to_string_lossy();
                fs_write(run, "write", &path, text.as_bytes())
            }),
        ),
        (
            "read_bytes",
            fs_call("read_bytes", |run, args| {
                let path = fs_path("read_bytes", args, None)?;
                let bad = |message: &str| invalid(format!("fs.read_bytes '{path}': {message}"));
                let (mut offset, mut length) = (0, None);
                match args.get(1) {
                    None | Some(HostValue::Undefined) => {}
                    Some(HostValue::Object(options)) => {
                        for (name, value) in options {
                            let n = match value {
                                HostValue::Undefined => continue,
                                HostValue::Number(n)
                                    if (0.0..=9_007_199_254_740_991.).contains(n)
                                        && n.fract() == 0. =>
                                {
                                    *n as u64
                                }
                                _ => {
                                    return Err(bad(
                                        "offset and length must be non-negative safe integers",
                                    ));
                                }
                            };
                            match name.to_string_lossy().as_ref() {
                                "offset" => offset = n,
                                "length" => length = Some(n),
                                _ => return Err(bad("expected only offset and length")),
                            }
                        }
                    }
                    _ => return Err(bad("expected an options object with offset and/or length")),
                }
                let bytes = run.jail.read_bytes(
                    "read_bytes",
                    &path,
                    offset,
                    length,
                    run.max_array_length,
                    run.max_heap_bytes,
                )?;
                Ok(HostValue::TypedArray(
                    TypedArray::new(TypedKind::U8, bytes).expect("byte array"),
                ))
            }),
        ),
        (
            "write_bytes",
            fs_call("write_bytes", |run, args| {
                let path = fs_path("write_bytes", args, None)?;
                let data = match args.get(1) {
                    Some(HostValue::TypedArray(array)) => array.to_vec(),
                    Some(HostValue::Bytes(bytes) | HostValue::Buffer(bytes)) => bytes.clone(),
                    _ => {
                        return Err(invalid(format!(
                            "fs.write_bytes('{path}', data): expected an ArrayBuffer or typed array view"
                        )));
                    }
                };
                fs_write(run, "write_bytes", &path, &data)
            }),
        ),
        (
            "list",
            fs_call("list", |run, args| {
                let path = fs_path("list", args, Some("."))?;
                run.jail
                    .list(&path)
                    .map(|names| HostValue::from_json(&json!(names)))
            }),
        ),
        (
            "exists",
            fs_call("exists", |run, args| {
                let path = fs_path("exists", args, None)?;
                run.jail.exists(&path).map(HostValue::Bool)
            }),
        ),
        (
            "stat",
            fs_call("stat", |run, args| {
                let path = fs_path("stat", args, None)?;
                run.jail
                    .stat(&path)
                    .map(|value| HostValue::from_json(&value))
            }),
        ),
    ])
}

struct WatchTask {
    cancel: Option<CancelCheck>,
    budget: Arc<Budget>,
    suspender: Suspender,
    state: Arc<(std::sync::Mutex<u8>, std::sync::Condvar)>,
}

struct WatchWorker {
    tx: mpsc::Sender<WatchTask>,
}

impl WatchWorker {
    fn spawn_new() -> Result<Self, CommandError> {
        let (tx, rx) = mpsc::channel::<WatchTask>();
        std::thread::Builder::new()
            .name("ba-script-watch".into())
            .spawn(move || {
                while let Ok(task) = rx.recv() {
                    let (lock, cvar) = &*task.state;
                    loop {
                        let wait = task
                            .budget
                            .remaining()
                            .unwrap_or(Duration::ZERO)
                            .clamp(WATCH_FLOOR, WATCH_SLICE);
                        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                        if *guard != 0 {
                            break;
                        }
                        let (guard, _) = cvar
                            .wait_timeout(guard, wait)
                            .unwrap_or_else(|e| e.into_inner());
                        if *guard != 0 {
                            break;
                        }
                        drop(guard);
                        let due =
                            task.budget.spent() || task.cancel.as_ref().is_some_and(|check| check());
                        if due && task.suspender.suspend(None).is_ok() {
                            break;
                        }
                    }
                    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    *guard = 2;
                    cvar.notify_all();
                }
            })
            .map_err(|error| {
                CommandError::new(
                    ErrorCode::InternalError,
                    format!("script.run: could not start the run's watcher: {error}"),
                )
                .with_hint("A run that could not be interrupted is not started; retry.")
            })?;
        Ok(Self { tx })
    }
}

/// Stops the run at its next step once it is cancelled or its budget is spent. The program
/// computes on the session's thread, so only another thread can interrupt it.
struct Watch {
    state: Arc<(std::sync::Mutex<u8>, std::sync::Condvar)>,
}

impl Watch {
    fn start(
        cancel: Option<CancelCheck>,
        budget: Arc<Budget>,
        suspender: Suspender,
    ) -> Result<Self, CommandError> {
        thread_local! {
            static WORKER: std::cell::RefCell<Option<WatchWorker>> = const { std::cell::RefCell::new(None) };
        }
        let state = Arc::new((std::sync::Mutex::new(0u8), std::sync::Condvar::new()));
        WORKER.with(|slot| -> Result<(), CommandError> {
            let mut opt = slot.borrow_mut();
            if opt.is_none() {
                *opt = Some(WatchWorker::spawn_new()?);
            }
            let send_res = opt.as_ref().unwrap().tx.send(WatchTask {
                cancel: cancel.clone(),
                budget: Arc::clone(&budget),
                suspender: suspender.clone(),
                state: Arc::clone(&state),
            });
            if send_res.is_err() {
                let fresh = WatchWorker::spawn_new()?;
                fresh
                    .tx
                    .send(WatchTask {
                        cancel,
                        budget,
                        suspender,
                        state: Arc::clone(&state),
                    })
                    .map_err(|error| {
                        CommandError::new(
                            ErrorCode::InternalError,
                            format!("script.run: could not start the run's watcher: {error}"),
                        )
                    })?;
                *opt = Some(fresh);
            }
            Ok(())
        })?;
        Ok(Self { state })
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.state;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        if *guard == 0 {
            *guard = 1;
            cvar.notify_all();
        }
        while *guard != 2 {
            guard = cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }
}

fn execute(
    compiled: &psychoscript::Compiled,
    modules: &psychoscript_std::modules::Modules,
    data: Value,
    limits: Limits,
    commands: &[String],
    extensions: Option<(ba_ext::Registry, Option<PathBuf>)>,
    (cancel, budget): (Option<CancelCheck>, Arc<Budget>),
) -> Result<Option<Outcome>, CommandError> {
    // A program the .blend carries has neither ba.extensions nor the spec lookups.
    let file_carried = extensions.is_none();
    let ext_project = extensions.as_ref().and_then(|(r, _)| r.project.clone());
    let ext = match extensions {
        Some((registry, unbound)) => super::extensions::object(registry, unbound),
        None => HostValue::Undefined,
    };
    let bulk = super::bulk::object();
    let mut ba = namespace("", commands);
    // Also ba.bulk: programs look for everything under ba.
    if let HostValue::Object(entries) = &mut ba {
        entries.retain(|(key, _)| *key != "bulk" && *key != "describe" && *key != "search");
        entries.push(("bulk".into(), bulk.clone()));
        if !file_carried {
            entries.push(("ext".into(), super::extensions::native_ext_object(ext_project)));
        }
        if !file_carried {
            entries.push(("describe".into(), super::describe::describe()));
            entries.push(("search".into(), super::describe::search()));
        }
    }
    let rna = super::rna::functions();
    let fs = fs_object();
    let program = Runtime::make()
        .globals(move |_| {
            [
                ("ba", ba.clone()),
                ("bulk", bulk.clone()),
                ("params", HostValue::from_json(&data)),
                ("__rna", rna.clone()),
                ("fs", fs.clone()),
                ("__ext", ext.clone()),
            ]
        })
        .extension(modules.clone())
        .limits(limits)
        .offload(false)
        .program_lines(compiled.line_offset() + STUB_LINES + 1, u32::MAX)
        .program(compiled, &ProgramOptions::new());
    let _watch = Watch::start(cancel, Arc::clone(&budget), program.suspender())?;
    let admission = budget.admission();
    crate::handlers::gpu::with_admission_wait(admission, || {
        with_budget(budget, || match program.run_resumable() {
            Ok(RunOutcome::Done(outcome)) => Ok(Some(outcome)),
            // Stopped by the watcher or interrupted by a host call: the budget or a cancel says why.
            Ok(RunOutcome::Suspended(_)) | Err(_) => Ok(None),
        })
    })
}

fn fmt_clobber_num(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1.0e15 {
        format!("{}", v as i64)
    } else {
        format!("{:.6}", v)
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    }
}

struct ClobberGroup {
    id: String,
    path: String,
    idx: i32,
    rows: Vec<(f64, f64, f64)>,
}

fn clobber_warnings(events: &[(String, String, i32, f64, f64, f64)]) -> Vec<String> {
    let mut groups: Vec<ClobberGroup> = Vec::new();
    for (id, path, idx, frame, set_v, keyed_v) in events {
        if let Some(g) = groups
            .iter_mut()
            .find(|g| g.id == *id && g.path == *path && g.idx == *idx)
        {
            g.rows.push((*frame, *set_v, *keyed_v));
        } else {
            groups.push(ClobberGroup {
                id: id.clone(),
                path: path.clone(),
                idx: *idx,
                rows: vec![(*frame, *set_v, *keyed_v)],
            });
        }
    }
    groups
        .into_iter()
        .map(|ClobberGroup { id, path, idx, rows }| {
            let prop = if idx >= 0 {
                format!("{path}[{idx}]")
            } else {
                path
            };
            let frames_word = if rows.len() == 1 { "frame" } else { "frames" };
            let frame_list = rows
                .iter()
                .map(|(f, _, _)| fmt_clobber_num(*f))
                .collect::<Vec<_>>()
                .join(", ");
            let (f0, s0, k0) = rows[0];
            format!(
                "{id} {prop}: keyframe_insert() at {frames_word} {frame_list} stored the F-curve's old value (frame {}: set {}, keyed {}). Set the value after frame_set(), or insert the key before changing frames.",
                fmt_clobber_num(f0),
                fmt_clobber_num(s0),
                fmt_clobber_num(k0),
            )
        })
        .collect()
}

/// One warning per property the program left overwritten that an F-curve still animates.
fn animated_write_warnings(entries: &[Value]) -> Vec<String> {
    let mut props: Vec<(&str, &str, &str, Vec<i64>)> = Vec::new();
    for entry in entries {
        let id = entry["id"].as_str().unwrap_or_default();
        let path = entry["data_path"].as_str().unwrap_or_default();
        let action = entry["action"].as_str().unwrap_or_default();
        let index = entry["index"].as_i64().unwrap_or(-1);
        match props
            .iter_mut()
            .find(|p| p.0 == id && p.1 == path && p.2 == action)
        {
            Some(prop) => prop.3.push(index),
            None => props.push((id, path, action, vec![index])),
        }
    }
    props
        .into_iter()
        .map(|(id, path, action, indices)| {
            let elements: Vec<String> = indices
                .iter()
                .filter(|&&i| i >= 0)
                .map(i64::to_string)
                .collect();
            let elements = if elements.is_empty() {
                String::new()
            } else {
                format!("[{}]", elements.join(", "))
            };
            format!(
                "{id} {path}{elements} (action '{action}'): an F-curve animates it; the written value holds until the next frame change evaluates the F-curve again (keyframe_insert() keeps it)"
            )
        })
        .collect()
}

struct Finished<'a> {
    stats: Stats,
    imports: ImportStats,
    warnings: &'a [String],
    files: &'a [String],
    previews: &'a [String],
    started: Instant,
    prep: Duration,
    gpu_wait: Duration,
    render: Duration,
}

/// The run's result, or the error of a program that threw.
fn finish(outcome: Outcome, done: Finished<'_>, shape: &Shape) -> Result<Value, CommandError> {
    let Finished {
        stats,
        imports,
        warnings,
        files,
        previews,
        started,
        prep,
        gpu_wait,
        render,
    } = done;
    let logs: Vec<String> = outcome.log_lines();
    let errors: u64 = stats.commands.values().map(|c| c.1).sum();
    let summary = |elapsed: Duration| {
        json!({
            "calls": stats.count,
            "errors": errors,
            "logs": logs.len(),
            "elapsed_ms": round3(elapsed.as_secs_f64() * 1000.0),
            "prep_ms": round3(prep.as_secs_f64() * 1000.0),
            "gpu_wait_ms": round3(gpu_wait.as_secs_f64() * 1000.0),
            "render_ms": round3(render.as_secs_f64() * 1000.0),
        })
    };
    let detail = || {
        let mut commands = Map::new();
        for (name, (count, errors, ms)) in &stats.commands {
            commands.insert(
                name.clone(),
                json!({"count": count, "errors": errors, "elapsed_ms": round3(*ms)}),
            );
        }
        let mut d = json!({
            "logs": logs,
            "calls": {"count": stats.count, "elapsed_ms": round3(stats.ms), "commands": commands},
        });
        if imports.loaded > 0 {
            d["modules"] = json!({"loaded": imports.loaded, "cache_hits": imports.cache_hits, "compile_ms": round3(imports.compile_ms)});
        }
        d
    };
    match outcome.json() {
        Ok(result) => {
            let mut value = json!({"truncated": outcome.truncated});
            let text = result.to_string();
            // The result is the whole value, inline or in a file, never part of it.
            if shape.inline_result || text.len() <= MAX_RESULT_BYTES {
                value["result"] = result;
            } else if shape.discard_result {
                value["result"] = Value::Null;
                value["result_bytes"] = json!(text.len());
                value["result_discarded"] = json!(true);
            } else {
                std::fs::write(&shape.result_file, &text).map_err(|e| {
                    CommandError::new(
                        ErrorCode::InternalError,
                        format!(
                            "Could not write the result to {}: {e}",
                            shape.result_file.display()
                        ),
                    )
                    .with_hint("Check free space in the session scratch directory.")
                })?;
                value["result"] = Value::Null;
                value["result_file"] = json!(shape.result_file.to_string_lossy());
                value["result_bytes"] = json!(text.len());
            }
            if !warnings.is_empty() {
                value["warnings"] = json!(warnings);
            }
            if !files.is_empty() {
                value["files"] = json!(files);
            }
            if !previews.is_empty() {
                value["previews"] = json!(previews);
            }
            if let Some(first) = &stats.first_error {
                value["first_error"] = first.clone();
            }
            if shape.detail {
                value["detail"] = detail();
            }
            value["summary"] = summary(started.elapsed());
            Ok(value)
        }
        Err(diagnostic) => {
            let message = diagnostic.message_lossy();
            let first = message.lines().next().unwrap_or("").trim();
            let raw = first.strip_prefix("Error: ").unwrap_or(first);
            // An uncaught failure of a ba, bulk or fs call keeps that call's code and hint.
            let from_command = stats
                .last_error
                .as_ref()
                .filter(|(exact, _)| raw == exact.as_str())
                .map(|(_, error)| error);
            let (code, hint) = match (&diagnostic.kind, from_command) {
                (_, Some(error)) => (error.code, error.fix_hint.clone()),
                (DiagnosticKind::ParseError | DiagnosticKind::UnsupportedSyntax, _) => (
                    ErrorCode::ValidationError,
                    diagnostic.suggestions_lossy().into_iter().next(),
                ),
                _ => (ErrorCode::ScriptError, None),
            };
            let hint = hint
                .or_else(|| name_hint(&message, shape))
                .or_else(|| repair_hint(raw));
            let site = error_site(&message, diagnostic.location, shape);
            let hint = match (&diagnostic.kind, hint) {
                (_, Some(hint)) => Some(hint),
                (DiagnosticKind::ObjectLimitExceeded, None) => Some(
                    "Keep bulk data in typed arrays (one object each): use bulk.mesh_upload for geometry, material_indices, uvs and colors; write other per-loop data with foreach_set."
                        .to_string(),
                ),
                (
                    DiagnosticKind::MemoryLimitExceeded
                    | DiagnosticKind::StringLimitExceeded
                    | DiagnosticKind::ResultLimitExceeded,
                    None,
                ) => None,
                (_, None) if site.is_none() && code == ErrorCode::ScriptError => Some(
                    "The failure has no line in the program; details carry its logs and calls."
                        .to_string(),
                ),
                (_, None) => None,
            };
            let at = match &site {
                Some((file, line, column)) => format!("{file}:{line}:{column}"),
                None => shape.program.clone(),
            };
            let mut details = json!({"kind": diagnostic.kind.name()});
            if let Some(command) = from_command.and_then(|e| e.details.as_ref()) {
                for key in ["code", "capability", "origin", "ext_code"] {
                    if let Some(value) = command.get(key) {
                        details[key] = value.clone();
                    }
                }
            }
            if details.get("ext_code").is_none()
                && let Some((prefix, _)) = raw.split_once(':')
                && prefix.starts_with("EXT_")
                && prefix.bytes().all(|b| b.is_ascii_uppercase() || b == b'_')
            {
                details["ext_code"] = json!(prefix);
            }
            if let Some((file, line, column)) = &site {
                details["file"] = json!(file);
                details["line"] = json!(line);
                details["column"] = json!(column);
            }
            if let Some(first) = &stats.first_error {
                details["first_error"] = first.clone();
            }
            let stack: Vec<String> = message
                .lines()
                .skip(1)
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .filter_map(|l| program_frame(l, shape))
                .collect();
            if !stack.is_empty() {
                details["stack"] = json!(stack);
            }
            if !logs.is_empty() {
                details["logs_tail"] = json!(logs[logs.len().saturating_sub(5)..]);
            }
            if shape.detail {
                details["detail"] = detail();
            }
            details["summary"] = summary(started.elapsed());
            let mut error = CommandError::new(code, format!("{at}: {first}")).with_details(details);
            if let Some(hint) = hint {
                error = error.with_hint(hint);
            }
            Err(error)
        }
    }
}

/// The empty `changed` block of a run that touched the document and left every data-block as
/// it was.
fn unchanged() -> Value {
    let none = json!({"added": 0, "removed": 0, "changed": 0});
    json!({"objects": none, "materials": none})
}

pub(super) fn run(
    session: &mut Session<'_>,
    params: &Value,
    origin: ScriptOrigin,
) -> Result<Value, CommandError> {
    // One program at a time on a thread: a second VM would take the first one's place.
    if super::in_script() {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            "script.run cannot start inside a running program",
        )
        .with_hint("Call the commands the inner program would call from this one."));
    }
    // The builtin modules are compiled once per process: host work that is no run's, done
    // before the clock starts.
    modules::compile_builtins();
    let started = Instant::now();
    let config = session.config;
    let data = params.get("params").cloned().unwrap_or_else(|| json!({}));
    let max_source = config.script_max_source_bytes as usize;
    // A Text data-block is the file's program, whoever asked for it; a registered block gets
    // nothing from the request at all.
    let origin = match origin {
        ScriptOrigin::Caller if params.get("text").and_then(Value::as_str).is_some() => {
            ScriptOrigin::BlendText
        }
        origin => origin,
    };
    if params["rollback"] == true && params["atomic"] == false {
        return Err(invalid(
            "script.run rollback:true requires atomic:true (the default)",
        ));
    }
    let root_param = match origin {
        ScriptOrigin::BlendAutoRun => None,
        _ => params.get("root").and_then(Value::as_str),
    };
    // `//` and `~` are the caller's shorthands, read against the file open before the run.
    let blend = session.engine.file_path();
    let root = match root_param {
        Some(path) => {
            let path = crate::expand_path(path, &blend)?;
            Some(Jail::root_param(&path).map_err(|message| {
                invalid(format!("script.run: {message}"))
                    .with_hint("root is the existing directory fs reads and writes under.")
            })?)
        }
        None => None,
    };
    // A program the .blend carries never inherits the caller's module roots.
    let mut roots = if origin.is_file_carried() {
        Roots::default()
    } else {
        module_roots(params, config, &blend)?
    };
    let code_param = params.get("code").and_then(Value::as_str);
    let path_param = params.get("path").and_then(Value::as_str);
    let text_name = params.get("text").and_then(Value::as_str);
    let ways: Vec<&str> = [
        code_param.map(|_| "code"),
        path_param.map(|_| "path"),
        text_name.map(|_| "text"),
    ]
    .into_iter()
    .flatten()
    .collect();
    if ways.len() > 1 {
        let mut given = Vec::new();
        if code_param.is_some() {
            given.push("code".to_string());
        }
        if let Some(path) = path_param {
            given.push(format!("path '{path}'"));
        }
        if let Some(name) = text_name {
            given.push(format!("text '{name}'"));
        }
        let list = match ways.as_slice() {
            [a, b] => format!("{a} and {b}"),
            [a, b, c] => format!("{a}, {b} and {c}"),
            _ => ways.join(", "),
        };
        let word = if ways.len() == 2 { "both" } else { "all" };
        return Err(invalid(format!(
            "script.run: {list} {word} given ({})",
            given.join(" and ")
        ))
        .with_hint(
            "Pass the program one way: code with the source, path with its file, or text with the name of a Text datablock in the open .blend.",
        ));
    }
    // A program the .blend carries is a Text block or the source its opener read from one: a
    // path would give it a folder to import from.
    if origin.is_file_carried() && path_param.is_some() {
        return Err(invalid(
            "script.run: a program the .blend carries is not read from a path",
        ));
    }
    let entry = match path_param {
        Some(path) => Some(entry_path(
            &crate::expand_path(path, &blend)?,
            root.as_deref(),
        )?),
        None => None,
    };
    let (code, program, program_param) = match (code_param, &entry, text_name) {
        (Some(code), None, None) => (code.to_string(), "<program>".to_string(), "code"),
        (None, Some(path), None) => (
            read_source_file(path, max_source)?,
            path.to_string_lossy().into_owned(),
            "path",
        ),
        (None, None, Some(name)) => {
            let block = super::texts::get(session.engine, name, max_source).map_err(|message| {
                if message.contains("bytes of source") {
                    invalid(format!(
                        "script.run: Text datablock '{name}' is over config.script_max_source_bytes {max_source}"
                    ))
                    .with_hint(
                        "Raise config.script_max_source_bytes, or split the program into modules (module_paths).",
                    )
                    .with_details(json!({"text": name, "script_max_source_bytes": max_source}))
                } else {
                    CommandError::new(
                        ErrorCode::InternalError,
                        format!("script.run: reading bpy.data.texts failed: {message}"),
                    )
                }
            })?;
            let Some(block) = block else {
                return Err(CommandError::new(
                    ErrorCode::NotFound,
                    format!("script.run: no Text datablock named '{name}' in bpy.data.texts"),
                )
                .with_hint(
                    "text names a Text datablock of the open .blend; D.texts lists them, and session.open opens the file.",
                ));
            };
            (block.source, block.name, "text")
        }
        _ => {
            return Err(invalid("script.run: no program: pass code, path or text").with_hint(
                "code carries the source; path names its file (ba script FILE sends it); text names a Text datablock in the open .blend.",
            ));
        }
    };
    if code.len() > max_source {
        return Err(invalid(format!(
            "script.run: the program is {} bytes, over config.script_max_source_bytes {max_source}",
            code.len()
        ))
        .with_hint("Raise config.script_max_source_bytes, or split the program into modules (module_paths).")
        .with_details(json!({"bytes": code.len(), "script_max_source_bytes": max_source})));
    }
    // The block's own name when a file's run_scripts names it.
    let (program, program_param) = match params.get("program_name").and_then(Value::as_str) {
        Some(name) => (name.to_string(), "text"),
        None => (program, program_param),
    };
    // The entry directory authorizes imports only: fs.read never inherits it.
    let fs_modules = roots.0.clone();
    if let Some(dir) = entry.as_deref().and_then(Path::parent)
        && !roots.0.iter().any(|root| root == dir)
    {
        roots.0.push(dir.to_path_buf());
    }
    // Extensions are the session's: a lockfile under the program's root (a cloned repository,
    // a downloaded folder) binds nothing.
    let ext_project = session.commands.extensions_project();
    let unbound_lockfile =
        super::extensions::unbound_lockfile(ext_project.as_deref(), root.as_deref());
    let extensions = ba_ext::Registry::new(ext_project.clone(), params)
        .map_err(|error| super::extensions::command_error(&error))?;
    let source = format!("{STUB}\n{code}");
    let stub_bytes = source.len() - code.len();
    let (module_system, imports) = modules::system(
        &roots,
        entry.as_deref(),
        SourceLimits {
            entry: max_source + stub_bytes,
            module: max_source,
        },
        &extensions,
        unbound_lockfile.as_deref(),
        origin,
    );
    // Every command the session serves, except those that would recurse or need the socket, and
    // except what this origin may not run.
    let mut all_commands = session.commands.commands();
    all_commands.sort();
    all_commands.dedup();
    let commands: Vec<String> = all_commands
        .iter()
        .filter(|name| {
            *name != "script.run" && *name != "script.run_blood" && !name.starts_with("job.")
        })
        .filter(|name| origin.permits_command(name))
        .cloned()
        .collect();
    let shape = Shape {
        inline_result: params["inline_result"] == true,
        detail: params
            .get("detail")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        result_file: session
            .scratch_dir
            .join(format!("script-result-{}.json", session.command_count)),
        program,
        program_param,
        roots: roots.clone(),
        discard_result: params
            .get("discard_result")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        origin,
        commands: all_commands,
    };
    // The program's imports are found and compiled before it runs; their errors are the
    // program's, as a syntax error is. A .ts or .mts program is erased to JavaScript here.
    let typescript = params["typescript"]
        .as_bool()
        .unwrap_or_else(|| entry.as_deref().is_some_and(modules::is_typescript));
    let can_cache = !typescript && !code.contains("import") && !code.contains("export");
    type CompileKey = (
        [u8; 32],
        Option<u64>,
        Option<usize>,
        Option<usize>,
        Option<u64>,
        Option<usize>,
    );
    thread_local! {
        static COMPILED_CACHE: std::cell::RefCell<Vec<(CompileKey, std::rc::Rc<psychoscript::Compiled>)>> =
            std::cell::RefCell::new(Vec::with_capacity(64));
    }
    let cache_key: Option<CompileKey> = can_cache.then(|| {
        let mut h = blake3::Hasher::new();
        h.update(source.as_bytes());
        (
            *h.finalize().as_bytes(),
            origin.is_file_carried().then_some(FILE_SCRIPT_MAX_STEPS),
            Some(super::max_objects(params) as usize),
            Some(super::max_strings(params) as usize),
            Some(super::max_heap_mb(params).saturating_mul(1 << 20)),
            Some(super::max_result_mb(params).saturating_mul(1 << 20) as usize),
        )
    });
    let cached_compiled = cache_key.and_then(|key| {
        COMPILED_CACHE.with(|slot| {
            slot.borrow()
                .iter()
                .find(|(k, _)| *k == key)
                .map(|(_, c)| std::rc::Rc::clone(c))
        })
    });
    let (limits, compiled): (Limits, std::rc::Rc<psychoscript::Compiled>) =
        if let Some(compiled) = cached_compiled {
            let limits = Limits {
                max_heap_bytes: Some(super::max_heap_mb(params).saturating_mul(1 << 20)),
                max_objects: Some(super::max_objects(params) as usize),
                max_strings: Some(super::max_strings(params) as usize),
                max_array_length: Some(super::max_array_length(params) as usize),
                max_output_bytes: Some(super::max_output_bytes(params) as usize),
                max_result_bytes: Some(
                    super::max_result_mb(params).saturating_mul(1 << 20) as usize
                ),
                max_value_depth: Some(MAX_VALUE_DEPTH),
                max_source_bytes: Some(max_source.max(source.len())),
                max_steps: origin.is_file_carried().then_some(FILE_SCRIPT_MAX_STEPS),
                names: LimitNames {
                    max_objects: Some("max_objects"),
                    max_strings: Some("max_strings"),
                    max_heap_bytes: Some("max_heap_mb"),
                    max_result_bytes: Some("max_result_mb"),
                },
                ..Limits::default()
            };
            (limits, compiled)
        } else {
            let prepared = module_system
                .prepare_entry(&source, "<program>", typescript)
                .map_err(|error| prepare_error(error, &shape))?;
            let limits = Limits {
                max_heap_bytes: Some(super::max_heap_mb(params).saturating_mul(1 << 20)),
                max_objects: Some(super::max_objects(params) as usize),
                max_strings: Some(super::max_strings(params) as usize),
                max_array_length: Some(super::max_array_length(params) as usize),
                max_output_bytes: Some(super::max_output_bytes(params) as usize),
                max_result_bytes: Some(
                    super::max_result_mb(params).saturating_mul(1 << 20) as usize
                ),
                max_value_depth: Some(MAX_VALUE_DEPTH),
                max_source_bytes: Some(max_source.max(prepared.code().len())),
                // A file's program gets a step ceiling as well as the wall clock.
                max_steps: origin.is_file_carried().then_some(FILE_SCRIPT_MAX_STEPS),
                names: LimitNames {
                    max_objects: Some("max_objects"),
                    max_strings: Some("max_strings"),
                    max_heap_bytes: Some("max_heap_mb"),
                    max_result_bytes: Some("max_result_mb"),
                },
                ..Limits::default()
            };
            let compiled = std::rc::Rc::new(
                prepared
                    .compile(&Runtime::make().limits(limits))
                    .map_err(|diagnostic| {
                        prepare_error(
                            ModuleError::Compile {
                                name: "<program>".into(),
                                diagnostic,
                            },
                            &shape,
                        )
                    })?,
            );
            if let Some(key) = cache_key {
                COMPILED_CACHE.with(|slot| {
                    let mut list = slot.borrow_mut();
                    if list.len() >= 64 {
                        list.remove(0);
                    }
                    list.push((key, std::rc::Rc::clone(&compiled)));
                });
            }
            (limits, compiled)
        };
    let prep = started.elapsed();
    let (budget_ms, budget_from) = super::budget(params, config);
    let budget = Arc::new(Budget::new(budget_ms, budget_from, started));
    // A block the file registers always runs whole or not at all.
    let atomic = origin == ScriptOrigin::BlendAutoRun
        || params
            .get("atomic")
            .and_then(Value::as_bool)
            .unwrap_or(true);
    let rollback = params["rollback"] == true;
    let jail = Arc::new(
        Jail::new(root.clone(), fs_modules, max_source as u64).with_extensions(ext_project),
    );
    // What an earlier command left pending is not this run's to report or to bring back.
    session.engine.clear_animated_writes();
    // An atomic run is a restore point: the document as it is now, and the journal's position
    // for the files it writes.
    let checkpoint = session.engine.checkpoint();
    session.commands.files().begin(atomic);
    let mut run = Run {
        engine: &mut *session.engine,
        commands: &mut *session.commands,
        cancel: session.cancel.clone(),
        budget: Arc::clone(&budget),
        policy: Policy {
            origin,
            rollback,
            root,
        },
        jail,
        refs: Refs::default(),
        stats: Stats::default(),
        warnings: Vec::new(),
        files: Vec::new(),
        previews: Vec::new(),
        touched: false,
        wrote: false,
        saved: Vec::new(),
        operators: Vec::new(),
        replaced: None,
        max_array_length: limits.max_array_length.unwrap_or(usize::MAX) as u64,
        max_heap_bytes: limits.max_heap_bytes.unwrap_or(u64::MAX),
        asset_pins: Default::default(),
        held: Default::default(),
        flushed: Default::default(),
        clean: checkpoint.clone(),
        modes: Default::default(),
        held_values: Default::default(),
        clobbered: Default::default(),
        clobber_events: Default::default(),
    };
    let cancel = run.cancel.clone();
    let active_jail = Arc::clone(&run.jail);
    let outcome = enter(&mut run, || {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            super::scope::with_jail(active_jail, || {
                ba_ext::assets::with_offline(params["offline_assets"] == true, || {
                    execute(
                        &compiled,
                        &module_system,
                        data,
                        limits,
                        &commands,
                        // A program the .blend carries has no ba.extensions.
                        (!origin.is_file_carried()).then_some((extensions, unbound_lockfile)),
                        (cancel, Arc::clone(&budget)),
                    )
                })
            })
        }))
    });
    let mut animated = run.engine.take_animated_writes();
    animated.retain(|entry| !run.flushed.values().flatten().any(|own| own == entry));
    run.warnings.extend(clobber_warnings(&run.clobber_events));
    run.warnings.extend(animated_write_warnings(&animated));
    let stats = std::mem::take(&mut run.stats);
    let (calls, errors) = (
        stats.count,
        stats.commands.values().map(|c| c.1).sum::<u64>(),
    );
    let cancelled = || CommandError::new(ErrorCode::JobCancelled, "script.run cancelled");
    let is_cancelled = run.cancel.as_ref().is_some_and(|check| check());
    let timed_out = || budget.timed_out(&shape.program, calls, errors);
    let result = match outcome {
        Ok(Ok(Some(outcome))) if outcome.result.is_err() && budget.spent() => Err(timed_out()),
        Ok(Ok(Some(outcome))) if outcome.result.is_err() && is_cancelled => Err(cancelled()),
        // A program that returned but used more than its budget is a timeout: a synchronous
        // host call can overrun the deadline without the watcher seeing it.
        Ok(Ok(Some(_))) if budget.spent() => Err(timed_out()),
        // Nor does a cancelled run commit because its program reached its end first.
        Ok(Ok(Some(_))) if is_cancelled => Err(cancelled()),
        Ok(Ok(Some(outcome))) => finish(
            outcome,
            Finished {
                stats,
                imports: imports.stats(),
                warnings: &run.warnings,
                files: &run.files,
                previews: &run.previews,
                started,
                prep,
                gpu_wait: budget.gpu_wait(),
                render: budget.render_time(),
            },
            &shape,
        ),
        Ok(Ok(None)) if budget.spent() => Err(timed_out()),
        Ok(Ok(None)) => Err(cancelled()),
        Ok(Err(error)) => Err(error),
        Err(_) => Err(CommandError::new(
            ErrorCode::InternalError,
            "the script VM panicked; the session is unaffected",
        )),
    };
    let result = after_run(&mut run, &checkpoint, result, atomic, rollback);
    run.commands.files().end();
    result
}

/// Commit a run that succeeded, or put back what one that did not changed: the files first (the
/// document reads them as they were), then the document.
fn after_run(
    run: &mut Run<'_>,
    checkpoint: &ba_core::dom::Checkpoint,
    result: Result<Value, CommandError>,
    atomic: bool,
    rollback: bool,
) -> Result<Value, CommandError> {
    let changed = |run: &Run<'_>| {
        super::changes::describe(checkpoint.document(), run.engine.document(), 10)
            .unwrap_or_else(unchanged)
    };
    let result = match result {
        Ok(mut value) if !rollback => {
            // What the document holds now says whether the run changed it: a write that was
            // refused changed nothing.
            if run.wrote || run.engine.diff(checkpoint).authored_changed {
                value["changed"] = changed(run);
            }
            return Ok(value);
        }
        other => other,
    };
    let mut failures = Vec::new();
    let files = run.commands.files().rollback().unwrap_or_else(|error| {
        failures.push(error.message);
        Default::default()
    });
    // A file put back can change what the document evaluates to without changing its bytes.
    let restoring = atomic
        && (run.touched
            || run.engine.diff(checkpoint).authored_changed
            || run.engine.snapshot().root() != checkpoint.snapshot().root());
    let mut rolled = restoring;
    if restoring && let Err(error) = run.engine.restore(checkpoint) {
        rolled = false;
        failures.push(error.message);
    }
    let mut error = match result {
        Ok(mut value)
            if failures.is_empty()
                && files.not_restored.is_empty()
                && files.changed_outside.is_empty()
                && files.kept_new.is_empty() =>
        {
            // The files of a probe were temporary, not outputs to collect.
            if let Some(receipt) = value.as_object_mut() {
                receipt.remove("files");
            }
            return Ok(value);
        }
        Ok(_) => CommandError::new(
            ErrorCode::InvalidState,
            "script.run rollback incomplete; see details for unrestored state",
        ),
        Err(error) => error,
    };
    let details = error.details.get_or_insert_with(|| json!({}));
    if !failures.is_empty() {
        details["restore_errors"] = json!(failures);
    }
    if !files.is_empty() {
        details["files"] = files.to_json();
    }
    if restoring {
        details["rolled_back"] = json!(rolled);
        if rolled {
            // The run replaced the open document, or began with an empty one: say what is back.
            let sentence = match rolled_back_to(run) {
                Some((scene, sentence)) => {
                    details["scene"] = scene;
                    if let Some(replaced) = &run.replaced {
                        details["undone"] = replaced.clone();
                    }
                    sentence
                }
                None => "The scene was rolled back to before the run.".to_string(),
            };
            error.fix_hint = Some(match error.fix_hint.take() {
                Some(hint) => format!("{hint} {sentence}"),
                None => sentence,
            });
        }
    }
    if restoring && rolled {
        let details = error.details.get_or_insert_with(|| json!({}));
        // Rolling back reverts the live scene, not what the run saved.
        if !run.saved.is_empty() {
            details["saved"] = json!(run.saved);
            let hint = error.fix_hint.get_or_insert_default();
            hint.push_str(&format!(
                " Saved during the run, still holding its state: {}.",
                run.saved.join(", ")
            ));
        }
    }
    // Kept changes (atomic: false, or a rollback that failed).
    if !rolled && run.touched {
        error.details.get_or_insert_with(|| json!({}))["changed"] = changed(run);
    }
    Err(error)
}
