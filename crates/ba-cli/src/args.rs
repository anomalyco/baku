//! Global flag parsing and command dispatch table.
//!
//! Global flags (`--session`, `--socket`, `--token`, `--runtime-dir`,
//! `--timeout`, `--pretty`/`-p`, `--no-start`) may appear **anywhere** on the
//! command line before `--`, for example:
//!   * `ba --session hero session.ping`
//!   * `ba session.ping --session hero`
//!   * `ba daemon stop --session hero`
//!   * `ba --session hero daemon stop`
//!
//! Precedence & conflict rules:
//!   * Tokens after `--` are passed verbatim to the command and are never
//!     interpreted as global flags.
//!   * Values immediately following `--json`, `--params`, `--file`, or `-f`
//!     are consumed verbatim as that flag's value.
//!   * Repeating a single-valued global flag with conflicting values (e.g.
//!     `--session a daemon stop --session b`) fails with `PARSE_ERROR`.
//!   * None of the 83 registered commands declare a top-level parameter named
//!     after a global flag; if a command ever needs a literal parameter with a
//!     matching name, pass it via `--json '{...}'` or after `--`.
//!   * `--params` is an alias of `--json` except on commands that declare a
//!     parameter named `params` (script.run, custom properties),
//!     where it is that parameter's typed flag; see `params.rs`.

use crate::error::CliError;
use std::path::PathBuf;
use std::time::Duration;

pub const DEFAULT_TIMEOUT_MS: u64 = 600_000;

#[derive(Debug, Clone)]
pub struct Globals {
    pub session: Option<String>,
    pub socket: Option<PathBuf>,
    pub token: Option<String>,
    pub runtime_dir: Option<PathBuf>,
    pub pretty: bool,
    pub no_start: bool,
    pub timeout_ms: u64,
    /// Tracks whether `--timeout` was explicitly passed (for conflict checks).
    timeout_explicit: bool,
}

impl Default for Globals {
    fn default() -> Self {
        Self {
            session: None,
            socket: None,
            token: None,
            runtime_dir: None,
            pretty: false,
            no_start: false,
            timeout_ms: env_timeout_ms(),
            timeout_explicit: false,
        }
    }
}

impl Globals {
    /// Precedence: --session, then $BLENDER_AGENT_SESSION, then "default".
    pub fn session_name(&self) -> String {
        self.session
            .clone()
            .or_else(|| {
                std::env::var("BLENDER_AGENT_SESSION")
                    .ok()
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or_else(|| "default".to_string())
    }

    /// True when the caller explicitly selected a session via `--session` or
    /// `$BLENDER_AGENT_SESSION`.
    pub fn has_explicit_session(&self) -> bool {
        self.session.is_some()
            || std::env::var("BLENDER_AGENT_SESSION")
                .ok()
                .is_some_and(|s| !s.is_empty())
    }

    #[allow(dead_code)]
    pub fn token_from_env(&self) -> Option<String> {
        std::env::var("BLENDER_AGENT_TOKEN")
            .ok()
            .filter(|s| !s.is_empty())
    }

    pub fn timeout(&self) -> Duration {
        Duration::from_millis(self.timeout_ms.max(1))
    }

    /// The timeout when `--timeout` was passed on this command line.
    pub fn explicit_timeout(&self) -> Option<Duration> {
        self.timeout_explicit.then(|| self.timeout())
    }

    /// Socket timeout for one request.
    ///
    /// `job.wait` legitimately blocks for its own `timeout_ms` (default 600 s,
    /// maximum 24 h) and only then replies with `timed_out: true`, so the
    /// client must outlast that deadline instead of cutting the call short at
    /// the generic request timeout. The extra grace covers the reply round trip.
    pub fn timeout_for(&self, command: &str, params: &serde_json::Value) -> Duration {
        let base = self.timeout();
        // script.run bounds itself by its own timeout_ms.
        if command == "script.run"
            && let Some(ms) = params.get("timeout_ms").and_then(serde_json::Value::as_u64)
        {
            return base.max(Duration::from_millis(ms.min(86_400_000)) + Duration::from_secs(5));
        }
        if command != "job.wait" {
            return base;
        }
        // Mirrors ba-commands' wait_timeout_from_params (default 600 s).
        let wait_ms = params
            .get("timeout_ms")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(DEFAULT_TIMEOUT_MS as f64)
            .clamp(0.0, 86_400_000.0) as u64;
        base.max(Duration::from_millis(wait_ms) + Duration::from_secs(5))
    }
}

#[derive(Debug, Clone)]
pub enum Invocation {
    Help,
    /// "ba <subcommand> --help": that subcommand's usage.
    SubHelp(&'static str),
    Version,
    Guide,
    /// "ba describe" / "ba help" (no argument means help).
    Describe(Vec<String>),
    Commands(Vec<String>),
    Search(Vec<String>),
    Daemon(Vec<String>),
    Mcp(McpArgs),
    Run {
        cmd: String,
        args: Vec<String>,
    },
}

/// "ba mcp" flags (it serves stdio).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct McpArgs {
    /// Leave each tool's outputSchema out of tools/list.
    pub no_output_schema: bool,
}

const MCP_USAGE: &str = "Usage: ba mcp [--session NAME] [--runtime-dir PATH] [--no-output-schema]";

fn parse_mcp_args(rest: &[String]) -> Result<McpArgs, CliError> {
    let mut args = McpArgs::default();
    for arg in rest {
        match arg.as_str() {
            "--no-output-schema" => args.no_output_schema = true,
            _ => {
                return Err(
                    CliError::parse(format!("unexpected argument '{arg}' for mcp"))
                        .with_hint(MCP_USAGE),
                );
            }
        }
    }
    Ok(args)
}

#[derive(Debug, Clone)]
pub struct Parsed {
    pub globals: Globals,
    pub invocation: Invocation,
}

const VALUE_GLOBALS: &[&str] = &["session", "socket", "token", "runtime-dir", "timeout"];
const BOOL_GLOBALS: &[&str] = &["pretty", "no-start"];

fn is_global_name(name: &str) -> bool {
    VALUE_GLOBALS.contains(&name) || BOOL_GLOBALS.contains(&name)
}

pub fn parse(argv: &[String]) -> Result<Parsed, CliError> {
    let mut globals = Globals::default();
    let mut command: Option<String> = None;
    let mut rest: Vec<String> = Vec::new();
    let mut i = 0;

    while i < argv.len() {
        let arg = &argv[i];

        // Everything after "--" goes verbatim to the command.
        if arg == "--" {
            if command.is_some() {
                rest.push("--".to_string());
                rest.extend(argv[i + 1..].iter().cloned());
            } else if let Some(cmd) = argv.get(i + 1) {
                command = Some(cmd.clone());
                rest.extend(argv[i + 2..].iter().cloned());
            }
            break;
        }

        // Before the command, -h/--help and -V/--version short-circuit.
        if command.is_none() && (arg == "-h" || arg == "--help") {
            return Ok(Parsed {
                globals,
                invocation: Invocation::Help,
            });
        }
        if command.is_none() && (arg == "-V" || arg == "--version") {
            return Ok(Parsed {
                globals,
                invocation: Invocation::Version,
            });
        }

        // Handle --name=value global flags anywhere before "--".
        if let Some((name, value)) = split_global(arg) {
            if is_global_name(name) {
                apply_global(&mut globals, name, Some(value))?;
                i += 1;
                continue;
            }
            if command.is_none() {
                return Err(CliError::parse(format!("unknown global flag '--{name}'"))
                    .with_hint("See ba --help for supported global flags."));
            }
            rest.push(arg.clone());
            i += 1;
            continue;
        }

        // Handle standalone global flags anywhere before "--".
        match arg.as_str() {
            "--pretty" | "-p" => {
                globals.pretty = true;
                i += 1;
                continue;
            }
            "--no-start" => {
                globals.no_start = true;
                i += 1;
                continue;
            }
            "--session" | "--socket" | "--token" | "--runtime-dir" | "--timeout" => {
                let value = argv.get(i + 1).ok_or_else(|| {
                    CliError::parse(format!("{arg} expects a value"))
                        .with_hint("Example: ba --session hero session.ping")
                })?;
                apply_global(&mut globals, &arg[2..], Some(value.clone()))?;
                i += 2;
                continue;
            }
            _ => {}
        }

        if command.is_none() {
            if arg.starts_with('-') && arg != "-" {
                return Err(CliError::parse(format!("unknown global flag '{arg}'"))
                    .with_hint("See ba --help for supported global flags."));
            }
            command = Some(arg.clone());
            i += 1;
            continue;
        }

        // Keep payload-bearing command flags paired with their value so a raw
        // JSON payload or path is never scanned as a global flag.
        if matches!(arg.as_str(), "--json" | "--params" | "--file" | "-f") {
            rest.push(arg.clone());
            if let Some(next) = argv.get(i + 1) {
                rest.push(next.clone());
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }

        rest.push(arg.clone());
        i += 1;
    }

    let Some(command) = command else {
        return Ok(Parsed {
            globals,
            invocation: Invocation::Help,
        });
    };

    let wants_help = rest
        .iter()
        .take_while(|arg| *arg != "--")
        .any(|arg| arg == "-h" || arg == "--help");
    if wants_help && let Some(text) = subcommand_help(&command, rest.first()) {
        return Ok(Parsed {
            globals,
            invocation: Invocation::SubHelp(text),
        });
    }

    let invocation = match command.as_str() {
        "commands" => Invocation::Commands(rest),
        "describe" => Invocation::Describe(rest),
        "help" => {
            if !rest.is_empty() {
                eprintln!(
                    "[ba] warning: ba help <command> is deprecated; use ba describe <command> instead"
                );
            }
            Invocation::Describe(rest)
        }
        "guide" => Invocation::Guide,
        "search" => Invocation::Search(rest),
        "daemon" => Invocation::Daemon(rest),
        "script" => script_invocation(rest)?,
        "mcp" => Invocation::Mcp(parse_mcp_args(&rest)?),
        "version" => Invocation::Version,
        "job" => {
            let (sub, tail) = rest.split_first().ok_or_else(|| {
                CliError::parse(format!("'ba {command}' needs a subcommand"))
                    .with_hint(format!("Example: ba {command} list."))
            })?;
            eprintln!(
                "[ba] warning: ba {command} {sub} is deprecated; use ba {command}.{sub} instead"
            );
            Invocation::Run {
                cmd: format!("{command}.{sub}"),
                args: tail.to_vec(),
            }
        }
        other => Invocation::Run {
            cmd: other.to_string(),
            args: rest,
        },
    };
    Ok(Parsed {
        globals,
        invocation,
    })
}

/// Usage of the CLI's own subcommands for --help. Registry commands (including
/// "ba job list --help") print their describe text instead, so they return None.
fn subcommand_help(command: &str, first: Option<&String>) -> Option<&'static str> {
    let bare = first.is_none_or(|arg| arg.starts_with('-'));
    Some(match command {
        "mcp" => concat!(
            "Usage: ba mcp [--session NAME] [--no-output-schema]\n\n",
            "Serve the command registry as MCP tools over stdio (scene.inspect -> scene_inspect,\n",
            "plus ba_describe and ba_session_use, which switches the session this server drives).\n",
            "The session's daemon starts on first use, with the GPU when the machine has one\n",
            "(BLENDER_AGENT_GPU=1/0 forces it). Keep the outputSchemas for code mode;\n",
            "--no-output-schema halves tools/list for direct-MCP clients.\n"
        ),
        "daemon" => concat!(
            "Usage: ba daemon <start|stop|status|restart|list> [NAME] [--session NAME] [--all]\n\n",
            "Manage session daemons: start, stop, restart or report one session (NAME or\n",
            "--session, default \"default\"), list every session, or stop them all with --all.\n"
        ),
        "script" => concat!(
            "Usage: ba script <FILE | -> [--params OBJ] [--module_paths DIR:DIR] [--root DIR]\n",
            "                 [--timeout_ms N]\n\n",
            "Run a JavaScript file (or stdin) with script.run in the session's daemon and\n",
            "print its result; ba describe script.run --full shows the program's globals. FILE's\n",
            "relative imports resolve next to it and errors name it. --module_paths takes a\n",
            "path list like BLENDER_AGENT_SCRIPT_MODULE_PATHS (or a JSON array); relative\n",
            "paths are made absolute.\n"
        ),
        "guide" => {
            "Usage: ba guide\n\nPrint the guide: what to use when, the workflow, errors, jobs and sessions.\n"
        }
        "commands" => {
            "Usage: ba commands [--full] [--json] [--category NAME]\n\nList each category with its commands; --full adds every summary (or every spec with --json).\n"
        }
        "describe" | "help" => {
            "Usage: ba describe <command> [--full] [--json]\n       ba describe --errors [--json]\n\nPrint a command's signature (parameters with types, units and defaults, result keys)\nand one example; --full adds the full description, parameter texts, result schema and\nevery example. --errors lists every error code with its meaning, fix and retryability.\n"
        }
        "search" => {
            "Usage: ba search <term> [--json]\n\nFind commands whose name, summary or description matches.\n"
        }
        "job" if bare => concat!(
            "Usage: ba job <list|status|wait|cancel> [--param value ...]\n\n",
            "Deprecated shorthand (use ba job.<sub>) for job.list, job.status, job.wait and job.cancel; ba describe job.wait\n",
            "shows a subcommand's parameters.\n"
        ),
        _ => return None,
    })
}

/// "ba script FILE|-": script.run with the program read from FILE or stdin; other flags
/// pass through (--params, --timeout_ms, ...). Without a positional it is plain script.run.
fn script_invocation(rest: Vec<String>) -> Result<Invocation, CliError> {
    let mut args = Vec::with_capacity(rest.len() + 1);
    let mut source = None;
    let mut tokens = rest.into_iter().peekable();
    while let Some(token) = tokens.next() {
        if source.is_none() && (token == "-" || !token.starts_with('-')) {
            source = Some(token);
        } else if let Some(key) = path_flag(&token) {
            // Directories for the daemon, which has its own working directory.
            let value = match token.split_once('=') {
                Some((_, value)) => Some(value.to_string()),
                None => tokens.next(),
            };
            let Some(value) = value else {
                return Err(CliError::validation(format!("--{key} needs a value")));
            };
            args.push(format!("--{key}={}", path_value(key, &value)?));
        } else {
            // A flag takes the next token as its value, unless that is the program
            // (a bare boolean flag before the file or -).
            let program_next = |next: &String| {
                source.is_none() && (next == "-" || std::path::Path::new(next).is_file())
            };
            let pairs = token.starts_with("--") && !token.contains('=');
            args.push(token);
            if pairs && let Some(value) = tokens.next_if(|next| !program_next(next)) {
                args.push(value);
            }
        }
    }
    if let Some(source) = source {
        // A file is the daemon's to read (script.run path), so one place reads it; stdin has
        // no file, so its program goes as code.
        if source == "-" {
            let mut code = String::new();
            std::io::Read::read_to_string(&mut std::io::stdin(), &mut code).map_err(|error| {
                CliError::validation(format!("failed to read the script from stdin: {error}"))
            })?;
            args.insert(0, format!("--code={code}"));
        } else {
            let path = absolute(&source);
            let path = std::fs::canonicalize(&path).unwrap_or(path);
            args.insert(0, format!("--path={}", path.display()));
        }
    }
    Ok(Invocation::Run {
        cmd: "script.run".to_string(),
        args,
    })
}

/// script.run's directory flags: --module_paths and --root.
fn path_flag(token: &str) -> Option<&'static str> {
    match token.split_once('=').map_or(token, |(name, _)| name) {
        "--module_paths" => Some("module_paths"),
        "--root" => Some("root"),
        _ => None,
    }
}

/// --root DIR, or --module_paths as a path list (the platform separator) or a JSON array,
/// with relative paths made absolute.
fn path_value(key: &str, value: &str) -> Result<String, CliError> {
    if key == "root" {
        return Ok(absolute(value).display().to_string());
    }
    let list: Vec<String> = if value.trim_start().starts_with('[') {
        serde_json::from_str(value).map_err(|error| {
            CliError::validation(format!("--module_paths: {error}"))
                .with_hint("Pass a path list (a:b) or a JSON array of strings.")
        })?
    } else {
        std::env::split_paths(value)
            .filter(|path| !path.as_os_str().is_empty())
            .map(|path| path.to_string_lossy().into_owned())
            .collect()
    };
    let list: Vec<String> = list
        .iter()
        .map(|path| absolute(path).display().to_string())
        .collect();
    Ok(serde_json::to_string(&list).unwrap_or_default())
}

fn absolute(path: &str) -> std::path::PathBuf {
    let path = ba_protocol::platform::expand_home(path);
    if path.is_absolute() {
        path
    } else {
        std::env::current_dir()
            .map(|dir| dir.join(&path))
            .unwrap_or(path)
    }
}

fn split_global(arg: &str) -> Option<(&str, String)> {
    let body = arg.strip_prefix("--")?;
    let (name, value) = body.split_once('=')?;
    if name.is_empty() {
        return None;
    }
    Some((name, value.to_string()))
}

fn check_conflict(flag: &str, existing: Option<&str>, incoming: &str) -> Result<(), CliError> {
    if let Some(prev) = existing
        && prev != incoming
    {
        return Err(CliError::parse(format!(
            "conflicting --{flag} values: '{prev}' vs '{incoming}'"
        ))
        .with_hint(format!("Pass --{flag} only once.")));
    }
    Ok(())
}

fn apply_global(globals: &mut Globals, name: &str, value: Option<String>) -> Result<(), CliError> {
    let value = value.unwrap_or_default();
    match name {
        "session" => {
            let clean = non_empty(name, value)?;
            check_conflict("session", globals.session.as_deref(), &clean)?;
            globals.session = Some(clean);
        }
        "socket" => {
            let clean = non_empty(name, value)?;
            let existing = globals
                .socket
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned());
            check_conflict("socket", existing.as_deref(), &clean)?;
            globals.socket = Some(PathBuf::from(clean));
        }
        "token" => {
            check_conflict("token", globals.token.as_deref(), &value)?;
            globals.token = Some(value);
        }
        "runtime-dir" => {
            let clean = non_empty(name, value)?;
            let existing = globals
                .runtime_dir
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned());
            check_conflict("runtime-dir", existing.as_deref(), &clean)?;
            globals.runtime_dir = Some(PathBuf::from(clean));
        }
        "timeout" => {
            let parsed = parse_timeout(&value)?;
            if globals.timeout_explicit && globals.timeout_ms != parsed {
                return Err(CliError::parse(format!(
                    "conflicting --timeout values: {}ms vs {}ms",
                    globals.timeout_ms, parsed
                ))
                .with_hint("Pass --timeout only once."));
            }
            globals.timeout_ms = parsed;
            globals.timeout_explicit = true;
        }
        "pretty" => {
            globals.pretty = parse_bool(&value).ok_or_else(|| {
                CliError::parse(format!("--pretty expects true/false, got '{value}'")).with_hint(
                    "Use a bare --pretty, or --pretty=true|false (also 1/0, yes/no, on/off).",
                )
            })?;
        }
        "no-start" => {
            globals.no_start = parse_bool(&value).ok_or_else(|| {
                CliError::parse(format!("--no-start expects true/false, got '{value}'")).with_hint(
                    "Use a bare --no-start, or --no-start=true|false (also 1/0, yes/no, on/off).",
                )
            })?;
        }
        other => {
            return Err(CliError::parse(format!("unknown global flag '--{other}'"))
                .with_hint("See ba --help for global flags."));
        }
    }
    Ok(())
}

fn non_empty(flag: &str, value: String) -> Result<String, CliError> {
    if value.is_empty() {
        let example = match flag {
            "session" => "--session hero",
            "socket" => "--socket /path/to/daemon.sock",
            _ => "--runtime-dir /path/to/runtime",
        };
        Err(
            CliError::parse(format!("--{flag} must not be empty")).with_hint(format!(
                "Pass a value, e.g. {example}, or leave --{flag} out."
            )),
        )
    } else {
        Ok(value)
    }
}

fn parse_bool(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn parse_timeout(raw: &str) -> Result<u64, CliError> {
    let text = raw.trim();
    let (number, multiplier) = if let Some(rest) = text.strip_suffix("ms") {
        (rest, 1.0_f64)
    } else if let Some(rest) = text.strip_suffix('s') {
        (rest, 1000.0_f64)
    } else {
        (text, 1.0_f64)
    };
    let value: f64 = number.parse().map_err(|_| {
        CliError::parse(format!("invalid --timeout '{raw}'"))
            .with_hint("Use milliseconds (600000) or a suffix (600s, 50ms).")
    })?;
    if !value.is_finite() || value <= 0.0 {
        return Err(
            CliError::parse(format!("--timeout must be positive, got '{raw}'")).with_hint(
                "Use a positive duration in milliseconds (600000) or with a suffix (600s, 50ms).",
            ),
        );
    }
    Ok((value * multiplier).round() as u64)
}

fn env_timeout_ms() -> u64 {
    let parse_pos = |s: String| s.trim().parse::<u64>().ok().filter(|v| *v > 0);
    std::env::var("BLENDER_AGENT_TIMEOUT_MS")
        .ok()
        .and_then(parse_pos)
        .or_else(|| {
            std::env::var("BLENDER_AGENT_DEFAULT_TIMEOUT_MS")
                .ok()
                .and_then(parse_pos)
        })
        .or_else(|| {
            let legacy = std::env::var("BA_TIMEOUT_MS").ok()?;
            let val = parse_pos(legacy)?;
            eprintln!(
                "[ba] warning: BA_TIMEOUT_MS is deprecated; use BLENDER_AGENT_TIMEOUT_MS instead"
            );
            Some(val)
        })
        .unwrap_or(DEFAULT_TIMEOUT_MS)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed_for(argv: &[&str]) -> Parsed {
        let argv: Vec<String> = argv.iter().map(|s| s.to_string()).collect();
        parse(&argv).expect("parse")
    }

    fn err_for(argv: &[&str]) -> CliError {
        let argv: Vec<String> = argv.iter().map(|s| s.to_string()).collect();
        parse(&argv).expect_err("expected parse error")
    }

    #[test]
    fn parses_globals_before_command() {
        let parsed = parsed_for(&[
            "--session",
            "hero",
            "--socket",
            "/tmp/x.sock",
            "--pretty",
            "--timeout",
            "2s",
            "session.ping",
        ]);
        assert_eq!(parsed.globals.session.as_deref(), Some("hero"));
        assert_eq!(
            parsed.globals.socket.as_deref(),
            Some(std::path::Path::new("/tmp/x.sock"))
        );
        assert!(parsed.globals.pretty);
        assert_eq!(parsed.globals.timeout_ms, 2000);
        match parsed.invocation {
            Invocation::Run { cmd, args } => {
                assert_eq!(cmd, "session.ping");
                assert!(args.is_empty());
            }
            other => panic!("unexpected invocation: {other:?}"),
        }
    }

    #[test]
    fn parses_globals_after_subcommands_and_commands() {
        // daemon stop --session v
        let p = parsed_for(&["daemon", "stop", "--session", "v", "--pretty"]);
        assert_eq!(p.globals.session.as_deref(), Some("v"));
        assert!(p.globals.pretty);
        match p.invocation {
            Invocation::Daemon(args) => assert_eq!(args, vec!["stop"]),
            other => panic!("unexpected: {other:?}"),
        }

        // daemon --session v stop
        let p2 = parsed_for(&["daemon", "--session", "v", "stop"]);
        assert_eq!(p2.globals.session.as_deref(), Some("v"));
        match p2.invocation {
            Invocation::Daemon(args) => assert_eq!(args, vec!["stop"]),
            other => panic!("unexpected: {other:?}"),
        }

        // normal command with globals interspersed after command flags
        let p3 = parsed_for(&[
            "object.create",
            "--type",
            "cube",
            "--session",
            "demo",
            "--no-start",
            "--timeout=5s",
        ]);
        assert_eq!(p3.globals.session.as_deref(), Some("demo"));
        assert!(p3.globals.no_start);
        assert_eq!(p3.globals.timeout_ms, 5000);
        match p3.invocation {
            Invocation::Run { cmd, args } => {
                assert_eq!(cmd, "object.create");
                assert_eq!(args, vec!["--type", "cube"]);
            }
            other => panic!("unexpected: {other:?}"),
        }

        // job / mcp with trailing globals
        let pj = parsed_for(&["job", "list", "--session", "s1"]);
        assert_eq!(pj.globals.session.as_deref(), Some("s1"));
        assert!(matches!(pj.invocation, Invocation::Run { ref cmd, .. } if cmd == "job.list"));

        let pm = parsed_for(&["mcp", "--session", "m1", "--runtime-dir", "/tmp/rt"]);
        assert_eq!(pm.globals.session.as_deref(), Some("m1"));
        assert!(matches!(pm.invocation, Invocation::Mcp(ref a) if a == &McpArgs::default()));

        let flag = parse_mcp_args(&["--no-output-schema".to_string()]).unwrap();
        assert!(flag.no_output_schema);
        assert!(parse_mcp_args(&["--no-output-schema=1".to_string()]).is_err());
        assert!(parse_mcp_args(&["--listen".to_string()]).is_err());
        assert!(parse_mcp_args(&["--bogus".to_string()]).is_err());
    }

    #[test]
    fn double_dash_stops_global_extraction() {
        let p = parsed_for(&["session.ping", "--", "--session", "literal"]);
        assert_eq!(p.globals.session, None);
        match p.invocation {
            Invocation::Run { cmd, args } => {
                assert_eq!(cmd, "session.ping");
                assert_eq!(args, vec!["--", "--session", "literal"]);
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[test]
    fn rejects_conflicting_global_flags() {
        let err = err_for(&["--session", "a", "daemon", "stop", "--session", "b"]);
        assert_eq!(err.code, "PARSE_ERROR");
        assert!(err.message.contains("conflicting --session"));

        // Identical duplicate is allowed.
        let ok = parsed_for(&["--session", "a", "daemon", "stop", "--session", "a"]);
        assert_eq!(ok.globals.session.as_deref(), Some("a"));
    }

    #[test]
    fn equals_style_and_help() {
        let parsed = parsed_for(&["--session=hero", "--runtime-dir=/tmp/rt", "session.info"]);
        assert_eq!(parsed.globals.session.as_deref(), Some("hero"));
        assert_eq!(
            parsed.globals.runtime_dir.as_deref(),
            Some(std::path::Path::new("/tmp/rt"))
        );
        assert!(matches!(
            parsed_for(&["--help"]).invocation,
            Invocation::Help
        ));
        assert!(matches!(parsed_for(&[]).invocation, Invocation::Help));
    }

    #[test]
    fn translates_job_aliases() {
        match parsed_for(&["job", "wait", "--job-id", "j1"]).invocation {
            Invocation::Run { cmd, args } => {
                assert_eq!(cmd, "job.wait");
                assert_eq!(args, vec!["--job-id".to_string(), "j1".to_string()]);
            }
            other => panic!("unexpected invocation: {other:?}"),
        }
        let err = parse(&["job".to_string()]).expect_err("missing subcommand");
        assert_eq!(err.code, "PARSE_ERROR");
        assert_eq!(err.exit, 2);
    }

    #[test]
    fn rejects_unknown_global_flag() {
        let err = parse(&["--nope".to_string(), "session.ping".to_string()]).expect_err("unknown");
        assert_eq!(err.exit, 2);
    }

    #[test]
    fn job_wait_client_timeout_covers_its_deadline() {
        let globals = Globals::default();
        assert_eq!(globals.timeout(), Duration::from_millis(DEFAULT_TIMEOUT_MS));
        // Ordinary commands keep the request timeout.
        assert_eq!(
            globals.timeout_for("job.list", &serde_json::json!({})),
            globals.timeout()
        );
        // A wait longer than the request timeout gets its own deadline + grace.
        assert_eq!(
            globals.timeout_for("job.wait", &serde_json::json!({"timeout_ms": 1_200_000})),
            Duration::from_secs(1205)
        );
        assert_eq!(
            globals.timeout_for("job.wait", &serde_json::json!({"timeout_ms": 900_000})),
            Duration::from_millis(900_000) + Duration::from_secs(5)
        );
        // The documented default (600 s) is covered as well.
        assert_eq!(
            globals.timeout_for("job.wait", &serde_json::json!({})),
            Duration::from_secs(605)
        );
        // Shorter waits never shrink the user's request timeout.
        assert_eq!(
            globals.timeout_for("job.wait", &serde_json::json!({"timeout_ms": 0})),
            globals.timeout()
        );
    }

    #[test]
    fn script_sends_the_file_as_path_and_passes_flags() {
        let path = std::env::temp_dir().join(format!("ba-script-args-{}.js", std::process::id()));
        std::fs::write(&path, "return 1 + 1 // a=b").unwrap();
        let file = path.to_string_lossy().to_string();
        let parsed = parsed_for(&["script", &file, "--timeout_ms", "50"]);
        let flag_first = parsed_for(&["script", "--background", &file]);
        let with_paths = parsed_for(&["script", &file, "--module_paths", "/k1:rel/k2", "--root=r"]);
        let path_flag = format!("--path={}", std::fs::canonicalize(&path).unwrap().display());
        std::fs::remove_file(&path).ok();
        let cwd = std::env::current_dir().unwrap();
        match with_paths.invocation {
            Invocation::Run { args, .. } => {
                assert_eq!(
                    args[1..],
                    [
                        format!(
                            "--module_paths={}",
                            serde_json::json!(["/k1", cwd.join("rel/k2")])
                        ),
                        format!("--root={}", cwd.join("r").display()),
                    ]
                );
            }
            other => panic!("expected script.run, got {other:?}"),
        }
        match flag_first.invocation {
            Invocation::Run { args, .. } => {
                // The daemon reads the file: only its path is sent.
                assert_eq!(args, vec![&path_flag, "--background"]);
            }
            other => panic!("expected script.run, got {other:?}"),
        }
        match parsed.invocation {
            Invocation::Run { cmd, args } => {
                assert_eq!(cmd, "script.run");
                assert_eq!(args, vec![&path_flag, "--timeout_ms", "50"]);
            }
            other => panic!("expected script.run, got {other:?}"),
        }
        match parsed_for(&["script", "--code", "return 2"]).invocation {
            Invocation::Run { cmd, args } => {
                assert_eq!(cmd, "script.run");
                assert_eq!(args, vec!["--code", "return 2"]);
            }
            other => panic!("expected script.run, got {other:?}"),
        }
    }
}
