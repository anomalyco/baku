//! CLI commands for Baku's generic native extension host (`ba-ext` v2):
//!   ba ext native-list
//!   ba ext call <op> [--hex <HEX> | --b64 <B64> | --file <PATH>]
//!   ba ext state-get [entity] <slot_id>
//!   ba ext state-set <entity> <slot_id> [--hex <HEX> | --b64 <B64> | --file <PATH>]

use crate::args::Globals;
use crate::error::CliError;
use crate::output;

const USAGE: &str =
    "Usage: ba ext <native-list|call|state-get|state-set> ... (see `ba ext --help`)";

pub fn run(globals: &Globals, args: &[String]) -> i32 {
    let Some((sub, rest)) = args.split_first() else {
        let error = CliError::parse(
            "ba ext needs a subcommand: native-list, call, state-get or state-set",
        )
        .with_hint(USAGE);
        output::print_error(&error, globals.pretty);
        return error.exit;
    };

    let result = match sub.as_str() {
        "native-list" => run_native_v2_rpc(globals, "ext.v2.list", serde_json::json!({})),
        "call" => run_native_v2_call(globals, rest),
        "state-get" => run_native_v2_state_get(globals, rest),
        "state-set" => run_native_v2_state_set(globals, rest),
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

fn run_native_v2_rpc(
    globals: &Globals,
    cmd: &str,
    params: serde_json::Value,
) -> Result<serde_json::Value, CliError> {
    crate::client::daemon_exchange(globals, cmd, params)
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
