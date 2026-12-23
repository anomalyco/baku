//! Local CLI commands for Baku's generic extension host:
//!   ba extension install <dir|archive> [--project DIR] [--grant e1,e2,...]
//!   ba extension list --query <q> [--limit 1..3] [--project DIR]
//!   ba extension describe <id|ext:selector> [--operation OP] [--full] [--project DIR]
//!   ba extension verify [--project DIR]
//!   ba extension remove <id> [--project DIR]

use crate::args::Globals;
use crate::error::CliError;
use crate::output;
use std::path::PathBuf;

const USAGE: &str = "Usage: ba extension <install|fetch|list|describe|verify|remove|enable|disable> ... (see `ba extension --help`)";

pub fn run(globals: &Globals, args: &[String]) -> i32 {
    let Some((sub, rest)) = args.split_first() else {
        let error = CliError::parse(
            "ba extension needs a subcommand: install, fetch, list, describe, verify, remove, enable or disable",
        )
        .with_hint(USAGE);
        output::print_error(&error, globals.pretty);
        return error.exit;
    };

    let result = match sub.as_str() {
        "enable" | "disable" => toggle(rest, sub == "enable"),
        "install" => run_install(rest),
        "fetch" => run_fetch(rest),
        "list" => run_list(rest),
        "native-list" => run_native_v2_rpc(globals, "ext.v2.list", serde_json::json!({})),
        "call" => run_native_v2_call(globals, rest),
        "state-get" => run_native_v2_state_get(globals, rest),
        "state-set" => run_native_v2_state_set(globals, rest),
        "describe" => run_describe(rest),
        "verify" => run_verify(rest),
        "remove" => run_remove(rest),
        other => {
            Err(CliError::parse(format!("unknown extension subcommand '{other}'")).with_hint(USAGE))
        }
    };

    match result {
        Ok(value) => {
            output::print_json(&value, globals.pretty);
            0
        }
        Err(error) => {
            output::print_error(&error, globals.pretty);
            error.exit
        }
    }
}

fn resolve_project(explicit: Option<PathBuf>) -> Result<PathBuf, CliError> {
    if let Some(p) = explicit {
        return Ok(p);
    }
    if let Some(env_p) = ba_ext::env_extensions_project() {
        return Ok(env_p);
    }
    std::env::current_dir().map_err(|e| {
        CliError::internal(format!("failed to determine current directory: {e}"))
            .with_hint("Pass --project <DIR> explicitly.")
    })
}

fn take_flag_value(args: &[String], i: &mut usize, flag: &str) -> Result<String, CliError> {
    let token = &args[*i];
    if let Some((_, val)) = token.split_once('=') {
        *i += 1;
        return Ok(val.to_string());
    }
    let val = args
        .get(*i + 1)
        .ok_or_else(|| CliError::parse(format!("{flag} expects a value")).with_hint(USAGE))?;
    *i += 2;
    Ok(val.clone())
}

pub fn run_install(args: &[String]) -> Result<serde_json::Value, CliError> {
    let mut source: Option<PathBuf> = None;
    let mut project: Option<PathBuf> = None;
    let mut fetch = false;
    let mut grants: Option<Vec<String>> = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--project" || a.starts_with("--project=") {
            project = Some(PathBuf::from(take_flag_value(args, &mut i, "--project")?));
        } else if a == "--fetch-assets" {
            fetch = true;
            i += 1;
        } else if a == "--grant" || a.starts_with("--grant=") {
            let raw = take_flag_value(args, &mut i, "--grant")?;
            let list = grants.get_or_insert_with(Vec::new);
            for part in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                list.push(part.to_string());
            }
        } else if a == "--json" {
            i += 1;
        } else if a.starts_with('-') {
            return Err(
                CliError::parse(format!("unknown flag '{a}' for 'ba extension install'"))
                    .with_hint(
                        "Usage: ba extension install <dir|archive> [--project DIR] [--grant e1,e2]",
                    ),
            );
        } else if source.is_none() {
            source = Some(PathBuf::from(a));
            i += 1;
        } else {
            return Err(CliError::parse(format!(
                "unexpected argument '{a}' for 'ba extension install'"
            )));
        }
    }
    let source = source.ok_or_else(|| {
        CliError::parse("ba extension install requires <dir|archive>")
            .with_hint("Usage: ba extension install <dir|archive> [--project DIR]")
    })?;
    let project_dir = resolve_project(project)?;
    let mut assets = vec![];
    let receipt =
        ba_ext::lock::install_with(&project_dir, &source, grants.as_deref(), |manifest| {
            if fetch {
                assets = ba_ext::assets::stage_assets(&project_dir, manifest)?;
            }
            Ok(())
        })
        .map_err(ext_to_cli)?;
    let mut receipt =
        serde_json::to_value(receipt).map_err(|e| CliError::internal(e.to_string()))?;
    if fetch {
        receipt["assets"] = assets.into();
    }
    Ok(receipt)
}

fn toggle(args: &[String], enabled: bool) -> Result<serde_json::Value, CliError> {
    let mut project = None;
    let mut target = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if (a == "--project" || a.starts_with("--project=")) && project.is_none() {
            project = Some(PathBuf::from(take_flag_value(args, &mut i, "--project")?));
        } else if a == "--json" {
            i += 1;
        } else if target.is_none() {
            target = Some(a);
            i += 1;
        } else {
            return Err(CliError::parse(USAGE));
        }
    }
    let target = target.ok_or_else(|| CliError::parse("expected ID or --all-defaults"))?;
    ba_ext::set_enabled(
        project.as_deref(),
        (target != "--all-defaults").then_some(target),
        enabled,
    )
    .map_err(ext_to_cli)
}

pub fn run_list(args: &[String]) -> Result<serde_json::Value, CliError> {
    let mut query: Option<String> = None;
    let mut limit: usize = ba_ext::MAX_SEARCH_LIMIT;
    let mut project: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--query" || a.starts_with("--query=") || a == "-q" {
            query = Some(take_flag_value(args, &mut i, "--query")?);
        } else if a == "--limit" || a.starts_with("--limit=") {
            let raw = take_flag_value(args, &mut i, "--limit")?;
            limit = raw.parse::<usize>().map_err(|_| {
                CliError::validation(format!("--limit must be an integer 1..=3, got '{raw}'"))
            })?;
        } else if a == "--project" || a.starts_with("--project=") {
            project = Some(PathBuf::from(take_flag_value(args, &mut i, "--project")?));
        } else if a == "--json" {
            i += 1;
        } else if a.starts_with('-') {
            return Err(
                CliError::parse(format!("unknown flag '{a}' for 'ba extension list'")).with_hint(
                    "Usage: ba extension list --query <q> [--limit 1..3] [--project DIR]",
                ),
            );
        } else {
            return Err(CliError::parse(format!(
                "unexpected positional argument '{a}' for 'ba extension list'"
            ))
            .with_hint("Pass search terms with --query <q>."));
        }
    }
    let registry = ba_ext::Registry::new(Some(resolve_project(project)?), &serde_json::Value::Null)
        .map_err(ext_to_cli)?;
    let Some(query) = query else {
        return registry.list().map_err(ext_to_cli);
    };
    let reply = registry.search(&query, limit).map_err(ext_to_cli)?;
    serde_json::to_value(reply).map_err(|e| CliError::internal(e.to_string()))
}

fn run_describe(args: &[String]) -> Result<serde_json::Value, CliError> {
    let mut target: Option<String> = None;
    let mut operation: Option<String> = None;
    let mut full = false;
    let mut project: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--operation"
            || a.starts_with("--operation=")
            || a == "--op"
            || a.starts_with("--op=")
        {
            operation = Some(take_flag_value(args, &mut i, "--operation")?);
        } else if a == "--project" || a.starts_with("--project=") {
            project = Some(PathBuf::from(take_flag_value(args, &mut i, "--project")?));
        } else if a == "--full" {
            full = true;
            i += 1;
        } else if a == "--json" {
            i += 1;
        } else if a.starts_with('-') {
            return Err(CliError::parse(format!(
                "unknown flag '{a}' for 'ba extension describe'"
            )));
        } else if target.is_none() {
            target = Some(a.to_string());
            i += 1;
        } else {
            return Err(CliError::parse(format!(
                "unexpected argument '{a}' for 'ba extension describe'"
            )));
        }
    }
    let target = target.ok_or_else(|| {
        CliError::parse("ba extension describe requires <id|ext:selector>")
            .with_hint("Usage: ba extension describe <id|ext:selector> [--operation OP] [--full] [--project DIR]")
    })?;
    ba_ext::Registry::new(Some(resolve_project(project)?), &serde_json::Value::Null)
        .and_then(|registry| registry.describe(&target, operation.as_deref(), full))
        .map_err(ext_to_cli)
}

fn run_verify(args: &[String]) -> Result<serde_json::Value, CliError> {
    let mut project: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--project" || a.starts_with("--project=") {
            project = Some(PathBuf::from(take_flag_value(args, &mut i, "--project")?));
        } else if a == "--json" {
            i += 1;
        } else {
            return Err(CliError::parse(format!(
                "unexpected argument '{a}' for 'ba extension verify'"
            ))
            .with_hint("Usage: ba extension verify [--project DIR]"));
        }
    }
    let project_dir = resolve_project(project)?;
    let receipt = ba_ext::verify_project(&project_dir).map_err(ext_to_cli)?;
    let mut result =
        serde_json::to_value(receipt).map_err(|e| CliError::internal(e.to_string()))?;
    result["defaults_verified"] = ba_ext::Registry::verify_defaults()
        .map_err(ext_to_cli)?
        .into();
    Ok(result)
}

pub fn run_remove(args: &[String]) -> Result<serde_json::Value, CliError> {
    let mut id: Option<String> = None;
    let mut project: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--project" || a.starts_with("--project=") {
            project = Some(PathBuf::from(take_flag_value(args, &mut i, "--project")?));
        } else if a == "--json" {
            i += 1;
        } else if a.starts_with('-') {
            return Err(CliError::parse(format!(
                "unknown flag '{a}' for 'ba extension remove'"
            )));
        } else if id.is_none() {
            id = Some(a.to_string());
            i += 1;
        } else {
            return Err(CliError::parse(format!(
                "unexpected argument '{a}' for 'ba extension remove'"
            )));
        }
    }
    let id = id.ok_or_else(|| {
        CliError::parse("ba extension remove requires <id>")
            .with_hint("Usage: ba extension remove <id> [--project DIR]")
    })?;
    let project_dir = resolve_project(project)?;
    let receipt = ba_ext::remove(&project_dir, &id).map_err(ext_to_cli)?;
    serde_json::to_value(receipt).map_err(|e| CliError::internal(e.to_string()))
}

fn ext_to_cli(err: ba_ext::ExtError) -> CliError {
    let mut cli =
        CliError::new(err.code.as_str(), err.message.clone()).with_details(err.details_with_code());
    if let Some(ref hint) = err.fix_hint {
        cli = cli.with_hint(hint.clone());
    }
    cli.exit = match err.code {
        ba_ext::ExtErrorCode::QueryRequired
        | ba_ext::ExtErrorCode::ValidationError
        | ba_ext::ExtErrorCode::InvalidManifest
        | ba_ext::ExtErrorCode::CardOversized
        | ba_ext::ExtErrorCode::ArchiveError => ba_mcp::result::EXIT_USAGE,
        ba_ext::ExtErrorCode::ExtNotInstalled | ba_ext::ExtErrorCode::PackMissing => {
            ba_mcp::result::EXIT_NOT_FOUND
        }
        ba_ext::ExtErrorCode::ExtDisabled
        | ba_ext::ExtErrorCode::IndexChanged
        | ba_ext::ExtErrorCode::AbiMismatch
        | ba_ext::ExtErrorCode::HashMismatch
        | ba_ext::ExtErrorCode::CapabilityMissing
        | ba_ext::ExtErrorCode::TopologyMismatch
        | ba_ext::ExtErrorCode::RevisionConflict
        | ba_ext::ExtErrorCode::UnverifiedSegment
        | ba_ext::ExtErrorCode::PathEscape
        | ba_ext::ExtErrorCode::UndeclaredImport
        | ba_ext::ExtErrorCode::LockError => ba_mcp::result::EXIT_STATE,
        ba_ext::ExtErrorCode::IoError => ba_mcp::result::EXIT_FAILURE,
    };
    cli
}

fn run_fetch(args: &[String]) -> Result<serde_json::Value, CliError> {
    let mut project = None;
    let mut id = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if (a == "--project" || a.starts_with("--project=")) && project.is_none() {
            project = Some(PathBuf::from(take_flag_value(args, &mut i, "--project")?));
        } else if a == "--json" {
            i += 1
        } else if !a.starts_with('-') && id.is_none() {
            id = Some(a);
            i += 1
        } else {
            return Err(CliError::parse("Usage: ba ext fetch [ID] [--project DIR]"));
        }
    }
    ba_ext::assets::fetch_assets(&resolve_project(project)?, id).map_err(ext_to_cli)
}

fn run_native_v2_rpc(
    globals: &Globals,
    cmd: &str,
    params: serde_json::Value,
) -> Result<serde_json::Value, CliError> {
    crate::run_cmd::daemon_exchange(globals, cmd, params)
}

fn read_binary_flag(args: &[String]) -> Result<serde_json::Value, CliError> {
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--hex" || a.starts_with("--hex=") {
            let v = take_flag_value(args, &mut i, "--hex")?;
            return Ok(serde_json::Value::String(format!("hex:{v}")));
        }
        if a == "--b64" || a.starts_with("--b64=") {
            let v = take_flag_value(args, &mut i, "--b64")?;
            return Ok(serde_json::Value::String(v));
        }
        if a == "--file" || a.starts_with("--file=") {
            let path = take_flag_value(args, &mut i, "--file")?;
            let bytes = std::fs::read(&path)
                .map_err(|e| CliError::internal(format!("reading '{path}': {e}")))?;
            let mut hex = String::with_capacity(4 + bytes.len() * 2);
            hex.push_str("hex:");
            for b in bytes {
                use std::fmt::Write as _;
                let _ = write!(&mut hex, "{b:02x}");
            }
            return Ok(serde_json::Value::String(hex));
        }
        i += 1;
    }
    Ok(serde_json::Value::Null)
}

fn run_native_v2_call(globals: &Globals, args: &[String]) -> Result<serde_json::Value, CliError> {
    let op = args
        .first()
        .filter(|s| !s.starts_with('-'))
        .ok_or_else(|| {
            CliError::parse(
                "Usage: ba ext call <op> [--hex <HEX> | --b64 <B64> | --file <PATH>]",
            )
        })?;
    let bytes = read_binary_flag(&args[1..])?;
    run_native_v2_rpc(
        globals,
        "ext.v2.call",
        serde_json::json!({ "op": op, "bytes": bytes }),
    )
}

fn run_native_v2_state_get(
    globals: &Globals,
    args: &[String],
) -> Result<serde_json::Value, CliError> {
    let (entity, slot_id) = match args {
        [slot] => ("", slot.as_str()),
        [ent, slot, ..] => (ent.as_str(), slot.as_str()),
        _ => {
            return Err(CliError::parse(
                "Usage: ba ext state-get [entity] <slot_id>",
            ));
        }
    };
    run_native_v2_rpc(
        globals,
        "ext.v2.state_get",
        serde_json::json!({ "entity": entity, "slot_id": slot_id }),
    )
}

fn run_native_v2_state_set(
    globals: &Globals,
    args: &[String],
) -> Result<serde_json::Value, CliError> {
    if args.len() < 2 {
        return Err(CliError::parse(
            "Usage: ba ext state-set <entity> <slot_id> [--hex <HEX> | --b64 <B64> | --file <PATH>]",
        ));
    }
    let entity = &args[0];
    let slot_id = &args[1];
    let bytes = read_binary_flag(&args[2..])?;
    run_native_v2_rpc(
        globals,
        "ext.v2.state_set",
        serde_json::json!({ "entity": entity, "slot_id": slot_id, "bytes": bytes }),
    )
}
