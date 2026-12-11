//! Ultra-fast native Rust CLI "ba" (links only libc: no libblender_agent.so DT_NEEDED).
//!
//! Responsibilities:
//!   * typed flag coercion from the ba-spec registry
//!   * commands / describe / search from the local registry
//!   * daemon start/stop/status/restart/list (named sessions)
//!   * job passthrough aliases
//!   * mcp stdio handoff

mod client;
mod output;
mod registry_cmds;
mod session;

use ba_cli::args::{self, Globals, Invocation, McpArgs};
use ba_cli::{error, params};
use ba_protocol::Request;
use error::CliError;
use output as out;
use serde_json::Value;

fn main() {
    std::process::exit(run());
}

fn run() -> i32 {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let parsed = match args::parse(&argv) {
        Ok(parsed) => parsed,
        Err(error) => {
            out::print_error(&error, false);
            return error.exit;
        }
    };
    let globals = parsed.globals;
    match parsed.invocation {
        Invocation::Help => registry_cmds::help(&globals),
        Invocation::SubHelp(text) => {
            out::print_text(text);
            0
        }
        Invocation::Version => {
            out::print_text(&format!(
                "ba {} ({} {})\n",
                env!("CARGO_PKG_VERSION"),
                env!("BA_BUILD_COMMIT"),
                env!("BA_BUILD_DATE")
            ));
            0
        }
        Invocation::Guide => {
            out::print_text(&ba_spec::guide::guide());
            0
        }
        Invocation::Describe(list) => registry_cmds::describe(&globals, &list),
        Invocation::Commands(list) => registry_cmds::commands(&globals, &list),
        Invocation::Search(list) => registry_cmds::search(&globals, &list),
        Invocation::Daemon(list) => run_daemon(&globals, &list),
        Invocation::Mcp(args) => run_mcp(&globals, args),
        Invocation::Run { cmd, args } => run_command(&globals, &cmd, &args),
    }
}

fn run_command(globals: &Globals, command: &str, tokens: &[String]) -> i32 {
    if tokens
        .iter()
        .any(|token| token == "--help" || token == "-h")
    {
        return registry_cmds::describe(globals, &[command.to_string()]);
    }

    let Some(spec) = ba_spec::SpecRegistry::find_command(command) else {
        let error = registry_cmds::unknown_command(command);
        out::print_error(&error, globals.pretty);
        return error.exit;
    };

    let params = match params::coerce_params(&spec, tokens) {
        Ok(params) => params,
        Err(error) => {
            out::print_error(&error, globals.pretty);
            return error.exit;
        }
    };

    let mut resolved = match session::resolve_for_call(globals) {
        Ok(resolved) => resolved,
        Err(error) => {
            out::print_error(&error, globals.pretty);
            return error.exit;
        }
    };

    // A daemon on another wire version (one too old to send keepalives, say) is not used.
    if globals.socket.is_none()
        && !matches!(command, "session.ping" | "session.shutdown")
        && let Err(error) = session::check_protocol(globals, &resolved)
    {
        out::print_error(&error, globals.pretty);
        return error.exit;
    }

    // Named sessions the CLI may start get one recovery through the supervisor.
    let can_start = globals.socket.is_none() && !globals.no_start;
    let mut recovered = false;
    let mut connection = match client::Client::connect(&resolved.socket_path) {
        Ok(connection) => connection,
        Err(_first_err) if can_start => {
            recovered = true;
            match recover_session(globals) {
                Ok((fresh, conn)) => {
                    resolved = fresh;
                    conn
                }
                Err(error) => {
                    out::print_error(&error, globals.pretty);
                    return error.exit;
                }
            }
        }
        Err(error) => {
            let error = error.with_details(serde_json::json!({
                "session": resolved.session_id,
                "socket": resolved.socket_path.display().to_string(),
                "pid": resolved.pid,
            }));
            out::print_error(&error, globals.pretty);
            return error.exit;
        }
    };
    let request = |session: &session::Session| Request {
        id: Some("cli".to_string()),
        cmd: command.to_string(),
        params: params.clone(),
        token: session.token.clone(),
        protocol: ba_protocol::PROTOCOL_VERSION,
    };
    let mut result = connection.exchange(&request(&resolved));
    // A connection that drops before the first reply means the daemon died (e.g. it was
    // just killed and its exiting threads still held the listener). A request that was
    // never fully written can't have run, so it is retried on the recovered session; one
    // the daemon may have read is retried only for non-mutating commands, so a mutation
    // never runs twice. A daemon gone silent is treated the same: recovery replaces it.
    // A daemon shutting down refuses it unrun (SESSION_STOPPING): the recovered session is a
    // fresh daemon, started once the old one has exited.
    let retry = match &result {
        Err(client::CallError::Unsent(_)) => true,
        Err(client::CallError::NoReply(_) | client::CallError::Silent(_)) => !spec.mutating,
        Ok(response) => response.error_code() == Some(ba_protocol::ErrorCode::SessionStopping),
        Err(client::CallError::Failed(_)) => false,
    };
    // Done with this connection: recovery, or the wait for a shut-down daemon's exit, may need
    // the daemon to answer on a connection of its own.
    drop(connection);
    if retry && can_start && !recovered {
        match recover_session(globals) {
            Ok((fresh, mut connection)) => {
                resolved = fresh;
                result = connection.exchange(&request(&resolved));
            }
            Err(error) => {
                out::print_error(&error, globals.pretty);
                return error.exit;
            }
        }
    }
    match result {
        Ok(response) if response.ok => {
            let build = response.build.clone();
            let mut value = response.result.unwrap_or(Value::Null);
            if command == "session.shutdown" && globals.socket.is_none() {
                session::Paths::resolve(globals.runtime_dir.as_deref())
                    .manager()
                    .await_shutdown_exit(&mut value, &resolved.session_id);
            }
            let mut value = attach_recovery(value, resolved.recovery.take());
            out::attach_daemon_stale(&mut value, build.as_deref(), &resolved.session_id);
            out::print_json(&value, globals.pretty);
            // A check that ran and failed (scene.validate with errors).
            if value.get("ok") == Some(&Value::Bool(false)) {
                ba_mcp::result::EXIT_CHECK_FAILED
            } else {
                0
            }
        }
        Ok(response) => {
            out::print_response_error(&response, &resolved.session_id, globals.pretty);
            response
                .error
                .as_ref()
                .map(|error| ba_mcp::result::exit_code(error.code.as_str()))
                .unwrap_or(ba_mcp::result::EXIT_FAILURE)
        }
        Err(client::CallError::NoReply(error)) if spec.mutating => {
            let error = error
                .with_hint(
                    "The daemon dropped the connection after receiving this mutating command, so it may or may not have run; it was not retried. The next ba command restarts the session and restores the last snapshot: check the scene (scene.inspect, session.info) before repeating it.",
                )
                .with_details(serde_json::json!({
                    "session": resolved.session_id,
                    "command": command,
                    "retried": false,
                }))
                .with_retryable(false);
            out::print_error(&error, globals.pretty);
            error.exit
        }
        Err(client::CallError::Silent(error)) => {
            let error = error
                .with_hint(if spec.mutating {
                    "It may or may not have run this mutating command, so it was not retried. The next ba command replaces the daemon and restores the last snapshot: check the scene (scene.inspect, session.info) before repeating it."
                } else {
                    "Its replacement did not answer either; check \"ba daemon status\" and the daemon log."
                })
                .with_details(serde_json::json!({
                    "session": resolved.session_id,
                    "pid": resolved.pid,
                    "command": command,
                    "silent_ms": ba_protocol::SILENCE_LIMIT.as_millis() as u64,
                }))
                .with_retryable(false);
            out::print_error(&error, globals.pretty);
            error.exit
        }
        Err(error) => {
            let error = error.into_error();
            out::print_error(&error, globals.pretty);
            error.exit
        }
    }
}

/// Start or recover the named session through the supervisor (restoring the last
/// snapshot after a crash) and connect to it.
fn recover_session(globals: &Globals) -> Result<(session::Session, client::Client), CliError> {
    let paths = session::Paths::resolve(globals.runtime_dir.as_deref());
    let mut fresh = session::ensure_session_slow(&paths, &globals.session_name())?;
    if let Some(tok) = &globals.token {
        fresh.token = Some(tok.clone());
    }
    match client::Client::connect(&fresh.socket_path) {
        Ok(conn) => Ok((fresh, conn)),
        Err(error) => Err(error.with_details(serde_json::json!({
            "session": fresh.session_id,
            "socket": fresh.socket_path.display().to_string(),
            "pid": fresh.pid,
        }))),
    }
}

/// Mark a result produced right after a crash recovery, like SessionManager::call.
fn attach_recovery(result: Value, recovery: Option<Value>) -> Value {
    let Some(recovery) = recovery else {
        return result;
    };
    let mut map = match result {
        Value::Object(map) => map,
        other => {
            let mut map = serde_json::Map::new();
            map.insert("result".to_string(), other);
            map
        }
    };
    map.insert("_recovered".to_string(), Value::Bool(true));
    map.insert("_recovery".to_string(), recovery);
    Value::Object(map)
}

fn run_daemon(globals: &Globals, args: &[String]) -> i32 {
    let paths = session::Paths::resolve(globals.runtime_dir.as_deref());
    let mut operation: Option<String> = None;
    let mut name: Option<String> = None;
    let mut all = false;
    let mut kill = false;
    for arg in args {
        if arg == "--json" {
            continue;
        }
        if arg == "--all" {
            all = true;
            continue;
        }
        if arg == "--kill" {
            kill = true;
            continue;
        }
        if arg.starts_with('-') {
            let error = CliError::parse(format!("unknown flag '{arg}' for daemon")).with_hint(
                "Usage: ba daemon <start|stop|status|restart|list> [NAME] [--session NAME] [--all] [--kill]",
            );
            out::print_error(&error, globals.pretty);
            return error.exit;
        }
        if operation.is_none() {
            operation = Some(arg.clone());
        } else if name.is_none() {
            name = Some(arg.clone());
        } else {
            let error = CliError::parse(format!("unexpected argument '{arg}' for daemon"));
            out::print_error(&error, globals.pretty);
            return error.exit;
        }
    }
    let Some(operation) = operation else {
        let error = CliError::parse("ba daemon needs one of start, stop, status, restart, list")
            .with_hint("Example: ba daemon start --session hero");
        out::print_error(&error, globals.pretty);
        return error.exit;
    };

    if let (Some(pos), Some(flag)) = (&name, &globals.session)
        && pos != flag
    {
        let error = CliError::parse(format!(
            "conflicting session names: positional '{pos}' vs --session '{flag}'"
        ))
        .with_hint("Specify the session name once (either positional or via --session).");
        out::print_error(&error, globals.pretty);
        return error.exit;
    }

    if all {
        if operation != "stop" {
            let error = CliError::parse(format!(
                "--all is only supported for 'ba daemon stop', not '{operation}'"
            ));
            out::print_error(&error, globals.pretty);
            return error.exit;
        }
        if name.is_some() || globals.session.is_some() {
            let error = CliError::parse("cannot combine --all with a specific session name")
                .with_hint("Use 'ba daemon stop --all' to stop every running session.");
            out::print_error(&error, globals.pretty);
            return error.exit;
        }
    }

    if kill && operation != "stop" {
        let error = CliError::parse(format!(
            "--kill is only supported for 'ba daemon stop', not '{operation}'"
        ));
        out::print_error(&error, globals.pretty);
        return error.exit;
    }

    let explicit_session = name.is_some() || globals.has_explicit_session();
    let name = name.unwrap_or_else(|| globals.session_name());
    let how = session::StopWait { kill };

    let result: Result<Value, CliError> = match operation.as_str() {
        "list" => Ok(session::list_sessions(&paths)),
        "start" => session::ensure_session(&paths, &name, true)
            .and_then(|_| session::session_status(&paths, &name)),
        "status" => session::session_status(&paths, &name),
        "stop" if all => session::stop_all_sessions(&paths, how),
        "stop" if !explicit_session => session::stop_default_or_hint(&paths, how),
        "stop" => session::stop_session(&paths, &name, how),
        "restart" => session::stop_session(&paths, &name, session::StopWait { kill: true })
            .and_then(|_| {
                session::ensure_session(&paths, &name, true)
                    .and_then(|_| session::session_status(&paths, &name))
            }),
        other => Err(
            CliError::parse(format!("unknown daemon operation '{other}'"))
                .with_hint("Use start, stop, status, restart or list."),
        ),
    };
    match result {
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

fn run_mcp(globals: &Globals, args: McpArgs) -> i32 {
    let session = globals.session_name();
    // SAFETY: the CLI is single-threaded here and has not spawned any threads;
    // these variables are the documented handoff to ba-mcp (RS-17).
    unsafe {
        std::env::set_var("BLENDER_AGENT_SESSION", &session);
        if let Some(runtime_dir) = &globals.runtime_dir {
            std::env::set_var("BLENDER_AGENT_RUNTIME_DIR", runtime_dir);
        }
    }
    ba_mcp::run_mcp_stdio(&session, !args.no_output_schema)
}
