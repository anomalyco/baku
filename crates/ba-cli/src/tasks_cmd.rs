//! `ba task` (alias `tasks`), `ba put`, `ba wait` and `ba status` (config `tasks`): flags to the
//! params of `ba_supervisor::tasks`, which the MCP tools task, put, wait and status share.

use crate::error::CliError;
use crate::output as out;
use ba_cli::args::Globals;
use ba_protocol::{BaConfig, CommandError};
use ba_supervisor::tasks::{self, Store};
use serde_json::{Map, Value, json};

const USAGE: &str = "Usage:
  ba task add \"<title>\" --as ROLE [--origin TEXT | --origin-file FILE] [--deliver NAME.blend|NAME.glb] [--parent tN] [--to ROLE] [--needs tN...]
  ba task add-batch --as ROLE [--origin TEXT | --origin-file FILE] [--deliver NAME.blend|NAME.glb] [--parent tN] [--to ROLE] [--needs tN...] < tasks.json
      stdin is a JSON array of task objects: [{\"title\":\"...\",\"to\":\"...\",\"needs\":[\"tN\"]}]
      flags are defaults for objects that omit that field; all items are validated and appended atomically.
      Use @0, @1, ... in needs or parent for items relative to this batch; tN stays absolute.
  ba task show tN
  ba task ready
  ba task claim tN --as WORKER [--seconds 900]
  ba task heartbeat tN --as WORKER --lease N [--seconds 900]
  ba task submit tN PATH --as WORKER --lease N
  ba task review tN --as CREATOR --receipt N
  ba task reopen tN --as CREATOR --receipt N --reason TEXT
  ba --session NAME task assemble tN... [--link]
  ba task set tN --as ROLE [--to ROLE] [--state open|doing|blocked|review|done|cancelled] [--needs tN...]
  ba task note tN --as ROLE \"<text>\"
  ba put NAME PATH --as ROLE [--from NAME...] [--task tN]
  ba --session NAME put NAME PATH --as ROLE --from NAME... --recipe SPEC [--record KEY] [--task tN]
  ba wait --as ROLE [--job SESSION:JOB_ID] [--timeout_ms N]
  ba status";
const BATCH_HINT: &str = "Pipe a JSON array on stdin, e.g. printf '[{\"title\":\"cut shot 1\",\"to\":\"ink\"}]' | ba task add-batch --as director.";

/// The words this module answers, when config `tasks` is on.
pub fn is_tasks_word(word: &str) -> bool {
    matches!(word, "task" | "tasks" | "put" | "wait" | "status")
}

/// Read host policy once, only for the task system's words.
pub fn config() -> Result<BaConfig, CliError> {
    BaConfig::load().map_err(|e| CliError::validation(e.to_string()))
}

fn command_error(error: CommandError) -> CliError {
    let mut cli = CliError::new(error.code.as_str(), error.message);
    if let Some(hint) = error.fix_hint {
        cli = cli.with_hint(hint);
    }
    if let Some(details) = error.details {
        cli = cli.with_details(details);
    }
    cli
}

/// `tokens` as positionals plus flags; `--needs`/`--from` take every value up to the next flag.
fn split(tokens: &[String], flags: &[&str]) -> Result<(Vec<String>, Map<String, Value>), CliError> {
    let mut positionals = Vec::new();
    let mut params = Map::new();
    let mut i = 0;
    while i < tokens.len() {
        let token = &tokens[i];
        if token == "--" {
            positionals.extend(tokens[i + 1..].iter().cloned());
            break;
        }
        let Some(flag) = token.strip_prefix("--") else {
            positionals.push(token.clone());
            i += 1;
            continue;
        };
        let (name, inline) = match flag.split_once('=') {
            Some((name, value)) => (name, Some(value.to_string())),
            None => (flag, None),
        };
        if !flags.contains(&name) {
            return Err(CliError::parse(format!("unknown flag '--{name}'")).with_hint(USAGE));
        }
        if matches!(name, "needs" | "from") {
            let mut values: Vec<Value> = inline.into_iter().map(Value::String).collect();
            i += 1;
            while i < tokens.len() && !tokens[i].starts_with("--") {
                values.push(json!(tokens[i]));
                i += 1;
            }
            if values.is_empty() {
                return Err(
                    CliError::parse(format!("--{name} needs at least one value")).with_hint(USAGE),
                );
            }
            if let Some(Value::Array(existing)) = params.get_mut(name) {
                existing.extend(values);
            } else {
                params.insert(name.to_string(), Value::Array(values));
            }
            continue;
        }
        let value = match inline {
            Some(value) => value,
            None => {
                i += 1;
                tokens.get(i).cloned().ok_or_else(|| {
                    CliError::parse(format!("--{name} needs a value")).with_hint(USAGE)
                })?
            }
        };
        let value = match name {
            "seconds" | "lease" | "receipt" | "timeout_ms" => json!(value.parse::<u64>().map_err(
                |_| CliError::validation(format!("--{name} takes a whole number, not '{value}'"))
            )?),
            "origin-file" => {
                // cmd.exe does not expand ~; the CLI does so every platform reads it alike.
                let file = ba_protocol::platform::expand_home(&value);
                let text = std::fs::read_to_string(&file)
                    .map_err(|e| {
                        CliError::validation(format!("--origin-file {}: {e}", file.display()))
                            .with_hint(
                                "Pass a readable file path, or put a short origin inline with --origin TEXT.",
                            )
                    })?;
                params.insert("origin".into(), json!(text));
                i += 1;
                continue;
            }
            _ => json!(value),
        };
        params.insert(name.to_string(), value);
        i += 1;
    }
    Ok((positionals, params))
}

fn positional(positionals: &[String], index: usize, what: &str) -> Result<Value, CliError> {
    positionals
        .get(index)
        .map(|p| json!(p))
        .ok_or_else(|| CliError::parse(format!("missing {what}")).with_hint(USAGE))
}

fn too_many(positionals: &[String], expected: usize) -> Result<(), CliError> {
    match positionals.get(expected) {
        Some(extra) => {
            Err(CliError::parse(format!("unexpected argument '{extra}'")).with_hint(USAGE))
        }
        None => Ok(()),
    }
}

/// Parse stdin for `add-batch`, merging CLI flags as defaults into each task object.
fn parse_batch(input: &str, params: &Map<String, Value>) -> Result<Vec<Value>, CliError> {
    if input.trim().is_empty() {
        return Err(CliError::validation(
            "add-batch stdin was empty: expected a JSON array of task objects",
        )
        .with_hint(BATCH_HINT));
    }
    let value: Value = serde_json::from_str(input).map_err(|e| {
        CliError::validation(format!(
            "add-batch stdin: expected a JSON array of task objects: {e}"
        ))
        .with_hint(BATCH_HINT)
    })?;
    let items = value.as_array().ok_or_else(|| {
        CliError::validation("add-batch stdin: expected a JSON array of task objects")
            .with_hint(BATCH_HINT)
    })?;
    let defaults: Vec<(&String, &Value)> = params
        .iter()
        .filter(|(key, _)| {
            matches!(
                key.as_str(),
                "origin" | "parent" | "to" | "needs" | "deliver"
            )
        })
        .collect();
    let mut tasks = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let mut object = item.as_object().cloned().ok_or_else(|| {
            CliError::validation(format!(
                "params.tasks[{index}]: expected a JSON task object"
            ))
            .with_hint(BATCH_HINT)
        })?;
        for (key, value) in &defaults {
            if object.get(*key).is_none_or(Value::is_null) {
                object.insert((*key).clone(), (*value).clone());
            }
        }
        tasks.push(Value::Object(object));
    }
    Ok(tasks)
}

fn run_inner(
    globals: &Globals,
    word: &str,
    tokens: &[String],
    config: &BaConfig,
) -> Result<Value, CliError> {
    if tokens.iter().any(|t| t == "--help" || t == "-h") {
        return Ok(json!({"usage": USAGE}));
    }
    let root = ba_supervisor::resolve_runtime_root(globals.runtime_dir.as_deref());
    let store = Store::new(&root);
    match word {
        "task" | "tasks" => {
            let (op, rest) = tokens
                .split_first()
                .ok_or_else(|| CliError::parse("ba task needs a verb").with_hint(USAGE))?;
            if op == "show" {
                too_many(rest, 1)?;
                return store
                    .card(
                        rest.first()
                            .ok_or_else(|| CliError::parse("missing task id").with_hint(USAGE))?,
                    )
                    .map_err(command_error);
            }
            if op == "ready" {
                too_many(rest, 0)?;
                return store.ready().map_err(command_error);
            }
            if op == "assemble" {
                let session = globals.session.as_deref().ok_or_else(|| {
                    CliError::validation("assemble requires --session NAME").with_hint(USAGE)
                })?;
                let link = rest.iter().any(|s| s == "--link");
                let ids: Vec<_> = rest.iter().filter(|s| *s != "--link").cloned().collect();
                if ids.is_empty() {
                    return Err(CliError::parse("assemble needs task ids").with_hint(USAGE));
                }
                let assets = store.manifest(&ids).map_err(command_error)?;
                if link && assets.iter().any(|a| a["glb"] == true) {
                    return Err(CliError::validation("link requires .blend collections"));
                }
                crate::native::handoff_core_session_to_daemon(
                    globals,
                    session,
                    "task.assemble: requires ba-daemon",
                )?;
                return crate::session::call_logical(
                    globals,
                    session,
                    "script.run",
                    &json!({"code":ASSEMBLE,"atomic":true,"params":{"assets":assets,"link":link}}),
                    None,
                );
            }
            let (positionals, mut params) = match op.as_str() {
                "claim" => split(rest, &["as", "seconds"])?,
                "heartbeat" => split(rest, &["as", "seconds", "lease"])?,
                "submit" => split(rest, &["as", "lease"])?,
                "review" => split(rest, &["as", "receipt"])?,
                "reopen" => split(rest, &["as", "receipt", "reason"])?,

                "add" | "add-batch" => split(
                    rest,
                    &[
                        "as",
                        "origin",
                        "origin-file",
                        "deliver",
                        "parent",
                        "to",
                        "needs",
                    ],
                )?,
                "set" => split(rest, &["as", "to", "state", "needs"])?,
                "note" => split(rest, &["as"])?,
                other => {
                    return Err(
                        CliError::parse(format!("unknown task verb '{other}'")).with_hint(USAGE)
                    );
                }
            };
            params.insert("op".into(), json!(op));
            match op.as_str() {
                "add" => {
                    params.insert("title".into(), positional(&positionals, 0, "the title")?);
                    too_many(&positionals, 1)?;
                }
                "add-batch" => {
                    too_many(&positionals, 0)?;
                    let input = std::io::read_to_string(std::io::stdin()).map_err(|e| {
                        CliError::validation(format!("cannot read add-batch JSON from stdin: {e}"))
                            .with_hint(BATCH_HINT)
                    })?;
                    let tasks = parse_batch(&input, &params)?;
                    let mut request = Map::new();
                    request.insert("op".into(), json!("add-batch"));
                    request.insert(
                        "as".into(),
                        params.get("as").cloned().unwrap_or(Value::Null),
                    );
                    request.insert("tasks".into(), Value::Array(tasks));
                    return store.task(&Value::Object(request)).map_err(command_error);
                }
                "submit" => {
                    params.insert("id".into(), positional(&positionals, 0, "the task id")?);
                    params.insert(
                        "path".into(),
                        positional(&positionals, 1, "the deliverable path")?,
                    );
                    too_many(&positionals, 2)?;
                }
                "claim" | "heartbeat" | "review" | "reopen" | "set" => {
                    params.insert("id".into(), positional(&positionals, 0, "the task id")?);
                    too_many(&positionals, 1)?;
                }
                _ => {
                    params.insert("id".into(), positional(&positionals, 0, "the task id")?);
                    params.insert(
                        "text".into(),
                        positional(&positionals, 1, "the note's text")?,
                    );
                    too_many(&positionals, 2)?;
                }
            }
            store.task(&Value::Object(params)).map_err(command_error)
        }
        "put" => {
            let (positionals, mut params) =
                split(tokens, &["as", "from", "task", "recipe", "record"])?;
            params.insert(
                "name".into(),
                positional(&positionals, 0, "the artifact name")?,
            );
            // `put` canonicalizes the path in the supervisor; expand ~ first because cmd.exe
            // does not, and keep the rest relative to the caller's directory as on Unix.
            let path = positional(&positionals, 1, "the path")?;
            let path = path.as_str().unwrap_or_default();
            params.insert(
                "path".into(),
                json!(
                    ba_protocol::platform::expand_home(path)
                        .display()
                        .to_string()
                ),
            );
            too_many(&positionals, 2)?;
            let producer = if params.contains_key("recipe") {
                let session = globals.session.as_deref().ok_or_else(|| {
                    CliError::validation(
                        "put --recipe requires --session NAME for the running producer",
                    )
                })?;
                crate::native::handoff_core_session_to_daemon(
                    globals,
                    session,
                    "put --recipe: producer session.info requires ba-daemon",
                )?;
                let attach = Globals {
                    no_start: true,
                    ..globals.clone()
                };
                let info = crate::session::call_logical(
                    &attach,
                    session,
                    "session.info",
                    &json!({"producer":true}),
                    None,
                )?;
                if info["session_id"] != session {
                    return Err(CliError::validation(
                        "The connected producer does not match --session",
                    ));
                }
                Some(tasks::Producer::from_info(&info).map_err(command_error)?)
            } else {
                None
            };
            store
                .put(&Value::Object(params), producer.as_ref())
                .map_err(command_error)
        }
        "wait" => {
            let (positionals, params) = split(tokens, &["as", "job", "timeout_ms"])?;
            too_many(&positionals, 0)?;
            store
                .wait(&Value::Object(params), &mut || {})
                .map_err(command_error)
        }
        _ => {
            let (positionals, _) = split(tokens, &[])?;
            too_many(&positionals, 0)?;
            #[cfg(feature = "farm")]
            if !config.tasks && config.farm {
                return Ok(json!({"farm": ba_supervisor::farm::snapshot(&root, true)}));
            }
            tasks::status(&root, config).map_err(command_error)
        }
    }
}

/// Plain status also describes the selected engine. Preserve the task
/// board and farm lanes without replacing any daemon device information.
pub fn augment_status(g: &Globals, info: &mut Value) -> Result<(), CliError> {
    let config = config()?;
    let enabled = config.tasks;
    #[cfg(feature = "farm")]
    let enabled = enabled || config.farm;
    if enabled && let Value::Object(fields) = run_inner(g, "status", &[], &config)? {
        for (key, value) in fields {
            if let (Some(existing), Some(extra)) = (
                info.get_mut(&key).and_then(Value::as_object_mut),
                value.as_object(),
            ) {
                for (name, v) in extra {
                    existing.entry(name).or_insert_with(|| v.clone());
                }
            } else if info.get(&key).is_none() {
                info[key] = value;
            }
        }
    }
    Ok(())
}

/// Run `ba <word> ...` and return the exit status.
pub fn run(globals: &Globals, word: &str, tokens: &[String], config: &BaConfig) -> i32 {
    match run_inner(globals, word, tokens, config) {
        Ok(value) => {
            out::print_json(&value, globals.pretty);
            0
        }
        Err(error) => {
            out::print_error(&error, globals.pretty);
            error.exit
        }
    }
}

// One atomic scene edit. No agent-provided strings are interpolated into code.
const ASSEMBLE: &str = r#"
for (const a of params.assets) {
    const path = a.submission.path;
    if (D.collections.get(a.name)) throw Error("collection already present: " + a.name);
    if (a.glb) {
        const before = new Set(Array.from(C.scene.objects, o => o.name));
        const root = D.collections.new(a.name);
        C.scene.collection.children.link(root);
        await ba.asset.import({path});
        for (const o of Array.from(C.scene.objects)) {
            if (before.has(o.name)) continue;
            for (const old of Array.from(o.users_collection)) old.objects.unlink(o);
            root.objects.link(o);
        }
        if (!root.objects.length) throw Error("empty model: " + a.name);
    } else {
        const got = D.libraries.load(path, {collections:[a.name], link:params.link});
        const root = got.collections[0];
        if (!root) throw Error("missing collection: " + a.name);
        C.scene.collection.children.link(root);
    }
}
C.view_layer.update();
return params.assets;
"#;
