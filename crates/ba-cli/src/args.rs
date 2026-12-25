//! Global flag parsing and command dispatch table.
//!
//! Global flags (`--session`, `--socket`, `--token`, `--runtime-dir`,
//! `--pretty`/`-p`, `--no-start`, `--request-key`) may appear **anywhere** on the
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
//!     parameter named `params` (custom properties),
//!     where it is that parameter's typed flag; see `params.rs`.

use crate::error::CliError;
use serde_json::Value;
use std::path::PathBuf;

#[derive(Debug, Clone, Default)]
pub struct Globals {
    pub session: Option<String>,
    pub socket: Option<PathBuf>,
    pub token: Option<String>,
    pub runtime_dir: Option<PathBuf>,
    /// One stable key for a retried session.open/session.reset (`--request-key`).
    pub request_key: Option<String>,
    /// Override `idle_shutdown_secs` when starting a session daemon (`--idle-shutdown SECS`, `0` disables).
    pub idle_shutdown_secs: Option<u64>,
    pub pretty: bool,
    pub no_start: bool,
    pub native: bool,
    pub native_strict: bool,
    /// Serve the session from ba-daemon instead of in process (`--daemon`).
    pub daemon: bool,
    pub extensions: ba_ext::Policy,
}

impl Globals {
    /// Precedence: --session, then $BAKU_SESSION, then "default".
    pub fn session_name(&self) -> String {
        self.session
            .clone()
            .or_else(|| std::env::var("BAKU_SESSION").ok().filter(|s| !s.is_empty()))
            .unwrap_or_else(|| "default".to_string())
    }

    /// True when the caller explicitly selected a session via `--session` or
    /// `$BAKU_SESSION`.
    pub fn has_explicit_session(&self) -> bool {
        self.session.is_some()
            || std::env::var("BAKU_SESSION")
                .ok()
                .is_some_and(|s| !s.is_empty())
    }

    #[allow(dead_code)]
    pub fn token_from_env(&self) -> Option<String> {
        std::env::var("BAKU_TOKEN").ok().filter(|s| !s.is_empty())
    }
}

#[derive(Debug, Clone)]
pub enum Invocation {
    Help,
    /// "ba <subcommand> --help": that subcommand's usage.
    SubHelp(&'static str),
    Version,
    Guide,
    Update(Vec<String>),
    Changelog(Vec<String>),
    /// Command descriptions and guide topic lookups.
    Describe(Vec<String>),
    Commands(Vec<String>),
    Search(Vec<String>),
    Daemon(Vec<String>),
    /// "ba session.list": the logical view (live and pending) of this runtime root.
    SessionList(Vec<String>),
    Observe(Vec<String>),
    /// "ba extension <install|fetch|list|describe|verify|remove>": generic extension host CLI.
    Extension(Vec<String>),
    /// "ba fluid <presets|solve|bench>": the standalone pure-Rust + WGSL GPU fluid CLI,
    /// answered locally so it never needs a daemon.
    Fluid(Vec<String>),
    ClothPresets,
    SoftbodyPresets,
    /// "ba worker": the render-farm pairing verbs (feature `farm`),
    /// answered before registry dispatch because they are not `ba-spec` commands.
    #[cfg(feature = "farm")]
    Worker(Vec<String>),
    Mcp(McpArgs),
    RunScript(Vec<String>),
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
    /// Bind one local `edit` tool to this existing project directory.
    pub edit: Option<PathBuf>,
    /// Optional project directory for local read-only extension search and verified import.
    pub extensions: Option<PathBuf>,
}

const MCP_USAGE: &str = "Usage: ba mcp [--session NAME] [--runtime-dir PATH] [--edit DIR] [--extensions DIR] [--no-output-schema]";

/// Usage of ba bake: one material map of a scene object to an image file.
/// Distinct from bake.maps, the high-to-low projection baker.
pub const BAKE_USAGE: &str = "Usage: ba bake --object NAME --path FILE.png|.exr [OPTIONS]\n\nBake one map of a scene object's material to an image (Cycles bake through ba-cycles-worker).\n  --object NAME           object to bake\n  --path FILE             output image path (.png or .exr)\n  --type TYPE             COMBINED (default), DIFFUSE, GLOSSY, TRANSMISSION, AO, SHADOW, EMIT,\n                          ENVIRONMENT, NORMAL, ROUGHNESS, UV or POSITION\n  --resolution N          square image size in pixels (default 1024; up to 16384)\n  --width N               image width in pixels (up to 16384)\n  --height N              image height in pixels (up to 16384)\n  --samples N             samples per pixel (default 16)\n  --margin N              margin around UV islands in pixels (default 16)\n  --margin-type TYPE      EXTEND or ADJACENT_FACES (default ADJACENT_FACES)\n  --device DEVICE         AUTO (default), GPU, CPU, METAL, OPTIX, CUDA, HIP or ONEAPI\n  --pass-filter CSV       comma-separated passes: DIRECT,INDIRECT,COLOR,DIFFUSE,GLOSSY,TRANSMISSION,EMIT\n  --pass-direct BOOL      include direct lighting (--no-pass-direct to omit)\n  --pass-indirect BOOL    include indirect lighting (--no-pass-indirect to omit)\n  --pass-color BOOL       multiply by surface color (--no-pass-color to omit)\n  --normal-space SPACE    TANGENT (default), OBJECT or WORLD (NORMAL bakes)\n  --normal-r AXIS         swizzle for red: POS_X, POS_Y, POS_Z, NEG_X, NEG_Y or NEG_Z\n  --normal-g AXIS         swizzle for green: POS_X, POS_Y, POS_Z, NEG_X, NEG_Y or NEG_Z\n  --normal-b AXIS         swizzle for blue: POS_X, POS_Y, POS_Z, NEG_X, NEG_Y or NEG_Z\n  --normal-swizzle AXES   comma-separated swizzle, e.g. POS_X,NEG_Y,POS_Z\n  --material-slots CSV    material slot indices to bake (e.g. 0,1)\n  --selected-to-active    bake from source objects onto this object (high-to-low)\n  --sources CSV           source objects for --selected-to-active (alias --high)\n  --use-cage BOOL         cast rays through a cage mesh (default false)\n  --cage-object NAME      cage mesh object for --use-cage\n  --cage-extrusion N      cage extrusion distance (default 0.1)\n  --max-ray-distance N    maximum ray distance for selected-to-active and cage rays\n  --uv-map NAME           target UV layer to bake into (defaults to active UV)\n  --format FORMAT         auto (default), exr32, png16 or png8\n  --image-name NAME       output image name\n  --frame N               frame to evaluate before baking\n  --unwrap true           unwrap first; only for meshes missing UVs\n  --uv JSON_PAIRS         supply one [u,v] pair per triangle corner instead\n\nExamples:\n  ba bake --object Hero --path hero_ao.png --type AO\n  ba bake --object Hero --path hero_lightmap.exr --type COMBINED --samples 128 --resolution 1024 --margin 16 --margin-type ADJACENT_FACES --device GPU\n  ba bake --object Hero --path hero_normal.png --type NORMAL --selected-to-active --sources High --cage-object Cage --cage-extrusion 0.05 --normal-space TANGENT --normal-swizzle POS_X,NEG_Y,POS_Z --format png8\n";

/// Normalize flag spellings for `ba bake`, `ba bake.cycles` and `ba bake.snow` before typed
/// coercion.
///
/// Kebab-case flags become the canonical snake_case parameter names. For `bake` and
/// `bake.cycles` (`cycles_bake`), ergonomic aliases are rewritten too: `--no-pass-direct`,
/// `--no-pass-indirect` and `--no-pass-color` become `--pass_*=false`;
/// `--selected-to-active` becomes `--use_selected_to_active`; and `--sources` or `--high`
/// becomes `--source_objects`. Comma-separated values for `--source_objects`,
/// `--material_slots` and `--pass_filter` become JSON arrays because `params::coerce_params`
/// reads array flags as JSON.
pub fn normalize_bake_tokens(tokens: &[String], cycles_bake: bool) -> Vec<String> {
    let mut normalized = Vec::with_capacity(tokens.len());
    let mut index = 0;
    while index < tokens.len() {
        let token = &tokens[index];
        if token == "--" {
            normalized.extend(tokens[index..].iter().cloned());
            break;
        }
        let Some(rest) = token.strip_prefix("--") else {
            normalized.push(token.clone());
            index += 1;
            continue;
        };
        let (raw_name, inline) = match rest.split_once('=') {
            Some((name, value)) => (name, Some(value)),
            None => (rest, None),
        };
        let mut name = raw_name.replace('-', "_");
        if cycles_bake {
            match name.as_str() {
                "no_pass_direct" if inline.is_none() => {
                    normalized.push("--pass_direct=false".to_owned());
                    index += 1;
                    continue;
                }
                "no_pass_indirect" if inline.is_none() => {
                    normalized.push("--pass_indirect=false".to_owned());
                    index += 1;
                    continue;
                }
                "no_pass_color" if inline.is_none() => {
                    normalized.push("--pass_color=false".to_owned());
                    index += 1;
                    continue;
                }
                "selected_to_active" => name = "use_selected_to_active".to_owned(),
                "sources" | "high" => name = "source_objects".to_owned(),
                _ => {}
            }
        }
        if matches!(
            name.as_str(),
            "source_objects" | "material_slots" | "pass_filter"
        ) {
            let next = if inline.is_none() {
                tokens
                    .get(index + 1)
                    .filter(|next| !next.starts_with("--"))
            } else {
                None
            };
            let raw = inline.or(next.map(String::as_str));
            if let Some(raw) = raw
                && !raw.trim_start().starts_with('[')
            {
                normalized.push(format!("--{name}={}", csv_array_value(&name, raw)));
                index += if inline.is_none() { 2 } else { 1 };
                continue;
            }
        }
        match inline {
            Some(value) => normalized.push(format!("--{name}={value}")),
            None => normalized.push(format!("--{name}")),
        }
        index += 1;
    }
    normalized
}

/// Read a comma-separated flag value as a JSON array: integer arrays for `material_slots`,
/// string arrays for object names and pass names. Text starting with `[` is left to JSON.
fn csv_array_value(name: &str, raw: &str) -> String {
    let parts: Vec<&str> = raw
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .collect();
    if name == "material_slots"
        && let Some(numbers) = parts
            .iter()
            .map(|part| part.parse::<i64>().ok().map(Value::from))
            .collect::<Option<Vec<_>>>()
    {
        return Value::Array(numbers).to_string();
    }
    let strings: Vec<Value> = parts
        .into_iter()
        .map(|part| Value::String(part.to_owned()))
        .collect();
    Value::Array(strings).to_string()
}

/// Usage of "ba rigid <presets|solve>": the rigid-body solve verbs route to rigid.solve and
/// rigid.presets through the session daemon.
pub const RIGID_USAGE: &str = "Usage: ba rigid <presets|solve> [OPTIONS]\n\nRigid-body solve: same as bake.physics with kind forced to RIGIDBODY (alias RIGID_BODY), to_keyframes true by default.\n  presets                                      list solver quality presets (preview, balanced, quality)\n  solve [--objects NAMES] [--frame_start N] [--frame_end N] [--frame_step N]\n        [--solver AUTO|BULLET|GPU] [--rigid_preset preview|balanced|quality]\n        [--to_keyframes true|false] [--overwrite true|false]\n\nExamples:\n  ba rigid presets\n  ba rigid solve --frame_start 1 --frame_end 48 --solver GPU --rigid_preset preview\n";

/// Usage of `ba worker` (feature `farm`): pairing verbs answered before registry dispatch.
/// The ticket itself is never a command-line value, so none of these forms takes one.
#[cfg(feature = "farm")]
pub const WORKER_USAGE: &str = "Usage:
  ba worker join                     print this worker's public id, then read one ticket (hidden tty)
  ba worker join -                   the same, reading one bounded ticket line from stdin
  ba worker join --token --ephemeral
                                     run a disposable foreground worker until disconnected;
                                     read BAKU_JOIN_TOKEN or one bounded line from a private pipe
  ba [--session NAME] worker invite [--lifetime SECONDS]
                                     write one single-use cloud ticket to a private stdout pipe;
                                     lifetime 1-86400 seconds (default 3600), redeem within 5 min;
                                     stderr shows the public id for render.sequence --invite or revoke
  ba [--session NAME] worker host <worker-id>
                                     authorize NAME (default: the selected session) on a worker;
                                     print its ticket, or nothing when the worker is already trusted
  ba [--session NAME] worker unhost <worker-id>
                                     remove the named render grant, which survives session shutdown
  ba worker revoke <id>              revoke an invite or remove every grant to that worker

A worker or home id is 64 hex characters; an invite id is 32. Never put a ticket in argv or logs.
Cloud invites require relay enabled in farm-policy.json (or loopback in an isolated test).
The ba-daemon installed beside this ba performs the operation, in this runtime folder
(--runtime-dir, BAKU_RUNTIME_DIR, ~/.baku).
";

pub fn parse_mcp_args(rest: &[String]) -> Result<McpArgs, CliError> {
    let mut args = McpArgs::default();
    let mut i = 0;
    while let Some(arg) = rest.get(i) {
        match arg.as_str() {
            "--no-output-schema" => {
                args.no_output_schema = true;
                i += 1;
            }
            "--edit" => {
                let value = rest.get(i + 1).ok_or_else(|| {
                    CliError::parse("--edit needs a project directory").with_hint(MCP_USAGE)
                })?;
                set_edit(&mut args, value)?;
                i += 2;
            }
            "--extensions" => {
                let val = rest.get(i + 1).ok_or_else(|| {
                    CliError::parse("--extensions expects a directory path").with_hint(MCP_USAGE)
                })?;
                args.extensions = Some(absolute(val));
                i += 2;
            }
            other => {
                if let Some(val) = other.strip_prefix("--extensions=") {
                    if val.is_empty() {
                        return Err(CliError::parse("--extensions expects a directory path")
                            .with_hint(MCP_USAGE));
                    }
                    args.extensions = Some(absolute(val));
                } else if let Some(value) = other.strip_prefix("--edit=") {
                    set_edit(&mut args, value)?;
                } else {
                    return Err(
                        CliError::parse(format!("unexpected argument '{arg}' for mcp"))
                            .with_hint(MCP_USAGE),
                    );
                }
                i += 1;
            }
        }
    }
    Ok(args)
}

/// One `--edit` binding: `~` expanded and made absolute (existence is checked where the
/// process binds it), and never a flag's own spelling in the value's place.
fn set_edit(args: &mut McpArgs, value: &str) -> Result<(), CliError> {
    let value = value.trim();
    if value.is_empty() || value.starts_with('-') {
        return Err(
            CliError::parse("--edit needs a project directory, not a flag").with_hint(MCP_USAGE),
        );
    }
    let path = absolute(value);
    if let Some(previous) = &args.edit
        && previous != &path
    {
        return Err(CliError::parse(format!(
            "conflicting --edit values: '{}' vs '{value}'",
            previous.display()
        ))
        .with_hint("Bind one project directory: pass --edit once."));
    }
    args.edit = Some(path);
    Ok(())
}

#[derive(Debug, Clone)]
pub struct Parsed {
    /// Original command before alias expansion, if present.
    pub command: Option<String>,
    pub globals: Globals,
    pub invocation: Invocation,
}

const VALUE_GLOBALS: &[&str] = &[
    "session",
    "socket",
    "token",
    "runtime-dir",
    "request-key",
    "idle-shutdown",
    "disable-extension",
];
const BOOL_GLOBALS: &[&str] = &[
    "pretty",
    "no-start",
    "no-default-extensions",
    "daemon",
    "legacy-blender",
];

fn is_global_name(name: &str) -> bool {
    VALUE_GLOBALS.contains(&name) || BOOL_GLOBALS.contains(&name)
}

fn env_enabled(name: &str) -> bool {
    std::env::var(name).as_deref() == Ok("1")
}

fn check_backend_conflict(globals: &Globals) -> Result<(), CliError> {
    if globals.daemon && (globals.native || globals.native_strict) {
        return Err(CliError::parse(
            "cannot combine --daemon with --native or --native-strict",
        )
        .with_hint(
            "Choose one host (BA_DAEMON=1 conflicts with BA_NATIVE=1); omit both for the default.",
        ));
    }
    Ok(())
}

pub fn parse(argv: &[String]) -> Result<Parsed, CliError> {
    let mut globals = Globals {
        native: env_enabled("BA_NATIVE"),
        // BA_LEGACY_BLENDER and --legacy-blender are the deprecated spellings.
        daemon: env_enabled("BA_DAEMON") || env_enabled("BA_LEGACY_BLENDER"),
        ..Globals::default()
    };
    check_backend_conflict(&globals)?;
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
                command: None,
                globals,
                invocation: Invocation::Help,
            });
        }
        if command.is_none() && (arg == "-V" || arg == "--version") {
            return Ok(Parsed {
                command: None,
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
                return Err(misplaced_flag(arg, &argv[i + 1..]));
            }
            rest.push(arg.clone());
            i += 1;
            continue;
        }

        // Handle standalone global flags anywhere before "--".
        match arg.as_str() {
            // This exact worker switch takes NO value. In particular, never
            // reinterpret an argv token as a one-use cloud invitation.
            #[cfg(feature = "farm")]
            "--token"
                if command.as_deref() == Some("worker")
                    && rest == ["join"]
                    && argv.get(i + 1).is_some_and(|v| v == "--ephemeral") =>
            {
                rest.push(arg.clone());
                i += 1;
                continue;
            }
            "--pretty" | "-p" => {
                globals.pretty = true;
                i += 1;
                continue;
            }
            "--no-default-extensions" => {
                globals.extensions.defaults_enabled = false;
                i += 1;
                continue;
            }
            "--native" | "--native-strict" => {
                globals.native = true;
                globals.native_strict |= arg == "--native-strict";
                check_backend_conflict(&globals)?;
                i += 1;
                continue;
            }
            "--daemon" | "--legacy-blender" => {
                globals.daemon = true;
                check_backend_conflict(&globals)?;
                i += 1;
                continue;
            }
            "--no-start" => {
                globals.no_start = true;
                i += 1;
                continue;
            }
            "--session"
            | "--socket"
            | "--token"
            | "--runtime-dir"
            | "--request-key"
            | "--idle-shutdown"
            | "--disable-extension" => {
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
                return Err(misplaced_flag(arg, &argv[i + 1..]));
            }
            command = Some(arg.clone());
            i += 1;
            continue;
        }

        // Keep payload-bearing command flags paired with their value so a raw
        // JSON payload or path is never scanned as a global flag.
        let json_switch = matches!(
            command.as_deref(),
            Some("changelog" | "update" | "session.list")
        ) || (command.as_deref() == Some("session")
            && rest.first().is_some_and(|s| s == "list"));
        if matches!(arg.as_str(), "--params" | "--file" | "-f") || (arg == "--json" && !json_switch)
        {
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
            command: None,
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
            command: Some(command),
            globals,
            invocation: Invocation::SubHelp(text),
        });
    }

    if globals.socket.is_some()
        && rest.iter().any(|v| v == "--all")
        && (command == "session.shutdown"
            || (command == "session" && rest.first().is_some_and(|v| v == "stop")))
    {
        return Err(CliError::parse("cannot combine --socket and --all"));
    }
    let invocation = match command.as_str() {
        "commands" => Invocation::Commands(rest),
        "guide" if rest.is_empty() => Invocation::Guide,
        "guide" | "help" | "describe" => Invocation::Describe(rest),
        "update" => Invocation::Update(rest),
        "changelog" => Invocation::Changelog(rest),
        "search" => Invocation::Search(rest),
        "daemon" => Invocation::Daemon(rest),
        "session"
            if rest
                .first()
                .is_some_and(|s| matches!(s.as_str(), "list" | "watch" | "preview")) =>
        {
            Invocation::Observe(rest)
        }
        "session.list" if rest.iter().any(|a| a == "--peer") => {
            Invocation::Observe(std::iter::once("list".into()).chain(rest).collect())
        }
        "session" if rest.first().is_some_and(|s| s == "stop") => Invocation::Daemon(rest),
        "session.shutdown" if rest.first().is_some_and(|s| s == "--all") => {
            Invocation::Daemon(std::iter::once("stop".into()).chain(rest).collect())
        }
        "session.list" => Invocation::SessionList(rest),
        "extension" | "ext" => Invocation::Extension(rest),
        "cloth" | "cloth.solve" | "cloth.presets" => {
            let sub = if command == "cloth" {
                if rest.is_empty() {
                    String::new()
                } else {
                    rest.remove(0)
                }
            } else {
                command[6..].to_string()
            };
            match sub.as_str() {
                "presets" if rest.is_empty() => Invocation::ClothPresets,
                "solve" => {
                    rest.extend([
                        "--kind".into(),
                        "CLOTH".into(),
                        "--solver".into(),
                        "GPU".into(),
                    ]);
                    Invocation::Run {
                        cmd: "bake.physics".into(),
                        args: rest,
                    }
                }
                _ => {
                    return Err(CliError::parse(
                        "Usage: ba cloth presets | solve [--objects '[\"Coat\"]'] [--gpu_cloth '{\"preset\":\"denim\"}']",
                    ));
                }
            }
        }
        "softbody" | "softbody.solve" | "softbody.presets" => {
            let sub = if command == "softbody" {
                if rest.is_empty() {
                    String::new()
                } else {
                    rest.remove(0)
                }
            } else {
                command[9..].to_string()
            };
            match sub.as_str() {
                "presets" if rest.is_empty() => Invocation::SoftbodyPresets,
                "solve" => {
                    rest.extend(["--kind".into(), "SOFT_BODY".into()]);
                    if !rest
                        .iter()
                        .any(|a| a == "--solver" || a.starts_with("--solver="))
                    {
                        rest.extend(["--solver".into(), "AUTO".into()]);
                    }
                    Invocation::Run {
                        cmd: "bake.physics".into(),
                        args: rest,
                    }
                }
                _ => {
                    return Err(CliError::parse(
                        "Usage: ba softbody presets | solve [--objects '[\"Blob\"]'] [--gpu_softbody '{\"preset\":\"flesh\"}'] [--solver AUTO|GPU|BLENDER]",
                    ));
                }
            }
        }
        "bake" => Invocation::Run {
            cmd: "bake".into(),
            args: rest,
        },
        "fluid" => Invocation::Fluid(rest),
        "rigid" => match rest.first().map(String::as_str) {
            None => Invocation::SubHelp(RIGID_USAGE),
            Some("solve") => Invocation::Run {
                cmd: "rigid.solve".into(),
                args: rest[1..].to_vec(),
            },
            Some("presets") => Invocation::Run {
                cmd: "rigid.presets".into(),
                args: rest[1..].to_vec(),
            },
            Some(_) => Invocation::Run {
                cmd: "rigid".into(),
                args: rest,
            },
        },
        #[cfg(feature = "farm")]
        "worker" => Invocation::Worker(rest),
        "run" => Invocation::RunScript(rest),
        "mcp" => Invocation::Mcp(parse_mcp_args(&rest)?),
        "version" => Invocation::Version,
        "mesh"
            if rest.first().is_some_and(|s| {
                matches!(
                    s.as_str(),
                    "from_buffers"
                        | "compare"
                        | "evaluate"
                        | "inspect"
                        | "remesh"
                        | "boolean"
                        | "decimate"
                )
            }) =>
        {
            Invocation::Run {
                cmd: format!("mesh.{}", rest[0]),
                args: rest[1..].to_vec(),
            }
        }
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
        command: Some(command),
        globals,
        invocation,
    })
}

/// The error for `flag`, not a global flag, given before the command name; `after` is the rest of
/// the command line. A parameter of the command that follows is named as such, with the one place
/// it goes: after the command name.
fn misplaced_flag(flag: &str, after: &[String]) -> CliError {
    let name = flag.trim_start_matches('-');
    let name = name.split_once('=').map_or(name, |(name, _)| name);
    // The command: the first word that names one (flag values, the misplaced one's included,
    // are skipped).
    let command_of = |word: &str| ba_spec::SpecRegistry::find_command(word).map(|_| word.to_string());
    let found = after
        .iter()
        .take_while(|word| *word != "--")
        .find_map(|word| command_of(word).map(|cmd| (word.as_str(), cmd)));
    let unknown = CliError::parse(format!("unknown global flag '{flag}'")).with_hint(
        "See ba --help for the global flags; a command's parameters go after the command name.",
    );
    let Some((word, cmd)) = found else {
        return unknown;
    };
    let is_param = ba_spec::SpecRegistry::find_command(&cmd)
        .is_some_and(|spec| spec.params_schema["properties"].get(name).is_some());
    if !is_param {
        return unknown;
    }
    CliError::parse(format!(
        "'--{name}' is a parameter of {cmd}, not a global flag: it goes after the command name"
    ))
    .with_hint(format!(
        "ba [global flags] {word} --{name} <value> ...: a command's parameters follow it; global flags (--session, --pretty, ...) may go anywhere."
    ))
    .with_details(serde_json::json!({"flag": format!("--{name}"), "command": cmd}))
}

/// Usage of the CLI's own subcommands for --help. Registry commands (including
/// "ba job list --help") print their describe text instead, so they return None.
pub fn subcommand_help(command: &str, first: Option<&String>) -> Option<&'static str> {
    if command == "session"
        && first.is_some_and(|s| matches!(s.as_str(), "list" | "watch" | "preview"))
    {
        return Some(
            "ba session list [--peer PEER] [--json]\nba session watch [--peer PEER] SESSION [--interval-ms 100] [--once] [--format binary|json]\nba session preview --peer PEER SESSION --out LOCAL.png [--samples 4]\n",
        );
    }
    let bare = first.is_none_or(|arg| arg.starts_with('-'));
    Some(match command {
        "changelog" => concat!(
            "Usage: ba changelog [--json]       current release (latest on dev); --json works with any form\n",
            "       ba changelog --since VER    releases newer than VER, newest first\n",
            "       ba changelog --version VER  show one release\n",
            "       ba changelog --check VER    fail if release notes are missing\n",
            "       ba changelog --all | --list all notes or just versions, newest first\n"
        ),
        "update" => concat!(
            "Usage: ba update [--channel stable|dev] [--check | --force] [--notes] [--prefix DIR] [--install-dir DIR]\n",
            "Verify the signed release checksums and install the latest build for this platform.\n",
            "--check verifies metadata and reports versions without writing files. --force reinstalls the same version.\n",
            "--notes includes the new changelog entries in the JSON receipt. --json is optional.\n",
            "Channel: --channel, BAKU_CHANNEL, install.json, then stable. Paths override BAKU_PREFIX and BAKU_INSTALL.\n",
            "The previous version stays available to running sessions. Restart clients to reload the bundled skill.\n"
        ),
        "extension" | "ext" => concat!(
            "Usage: ba ext <install|list|describe|verify|remove|enable|disable> [OPTIONS]\n\n",
            "Manage verified, BLAKE3-locked Baku extensions for a project:\n",
            "  install <dir|archive> [--project DIR] [--grant e1,e2] [--fetch-assets]  verify & lock a package\n",
            "  fetch [ID] [--project DIR]                             stage verified remote assets\n",
            "  list [--project DIR]                                   origin, enabled and shadow status\n",
            "  enable|disable ID|--all-defaults [--project DIR]        persist user or project policy\n",
            "  list --query <q> [--limit 1..3] [--project DIR]        1-turn ranked search (max 3)\n",
            "  describe <id|ext:sel> [--operation OP] [--full]        inspect one operation schema\n",
            "  verify [--project DIR]                                 re-verify lock, blobs & index\n",
            "  remove <id> [--project DIR]                            remove from lock & re-index\n"
        ),
        "gpu" => {
            "Usage: ba gpu status | ba [--session NAME] gpu run -- PROGRAM [ARG...]\nRun an external GPU workload in the host queue. Baku renders and fluid solves already queue.\n"
        }
        "rigid" => RIGID_USAGE,
        "bake" => BAKE_USAGE,
        "fluid.solve" | "ba.fluid.solve" => concat!(
            "ba fluid solve --scene blood --frames 24 --out-dir /tmp/fluid\n",
            "  Standalone GPU simulation; prints JSON. Choose --preset, --recipe JSON, --res,\n",
            "  --format bfluid|ply|obj|vdb or --no-mesh. See ba fluid presets and ba fluid --help.\n",
            "  Runs in the session and can publish the surface into the scene. For collider,\n",
            "  wetting and cache options see ba describe bake.physics --full.\n\n",
            "Rain: pinned puddle and glass droplets (world metres):\n",
            "  await ba.fluid.solve({scenario:'rain',frames:8,playback:'keyed',output_object:'Rain',\n",
            "    rain:{preset:'heavy_downpour',show_streaks:false,\n",
            "      puddle:{preset:'asphalt_puddle',center:[0,-1],radius:[1.5,1],road_z:0},\n",
            "      surface_drops:{preset:'glass_rain',origin:[-1,2,0.5],width_m:2,height_m:1.5,\n",
            "        count:4000,sliding:500}}});\n",
            "  ba fluid solve --scene rain --frames 8 --rain '{\"show_streaks\":false,\"surface_drops\":{\"preset\":\"glass_rain\"}}' --out-dir rain-cache\n",
            "  Use a new or empty directory. Pass just the inner rain object to --rain.\n",
            "  ba fluid presets lists rain_presets, receiver_presets.puddles and receiver_presets.surface_drops.\n",
            "  Use either or both receivers. show_streaks:false hides airborne streaks but keeps impacts and beads.\n",
            "  puddle replaces shallow_water. Set center:[x,y], radius:[rx,ry] and road_z in metres.\n",
            "  loop_frames:8..240 repeats only the puddle waves. Seek layer 'shallow_water'.\n",
            "  surface_drops replaces thin_film. Seek layer 'surface_drops'. count includes sliding;\n",
            "  min_mm and max_mm are footprint radii. mist:0..1 adds condensation cleared by trails.\n",
            "  From the bottom-left origin, tangent_u and tangent_v default to +X and +Z; wind:[0,3]\n",
            "  blows into the front (-Y). Use curvature (signed radians about V) or a sampled chart:\n",
            "  {resolution:[nx,ny],points:[[x,y,z],...]} in world metres, U fastest, max 65x65.\n",
            "  For macro, use a small shot patch and subdivisions:48. For Cycles shadow caustics,\n",
            "  name both caustic_light and caustic_receiver (a separate diffuse backing).\n",
            "  Set glass_contact:true only against solid refractive glass; leave false for a transparent proxy.\n\n",
            "Terrain example (metres):\n",
            "  await ba.fluid.solve({preset:'water',frames:48,fps:24,layers:['shallow_water'],\n",
            "    sequence_dir:'sheet',playback:'none',shallow_water:{resolution:[128,128],\n",
            "      origin_xy:[0,0],size_xy:[4,4],surface_z:0,base_depth_m:0.002,drag_rate:1,\n",
            "      capillary:{yield_pa:0,pool:{center:[2,2],radii:[1,1],depth_m:0.0015}}}})\n",
            "  shallow_water.bed or capillary.bed: one signed offset per cell, row-major,\n",
            "    from surface_z - base_depth_m. Initial depth = max(base_depth_m - bed, 0).\n",
            "    Set local_depth_m for a bed-following film (0 starts dry) and combine with\n",
            "    pool:{center,radii,depth_m} to add a localized pool on top of a dry slope.\n",
            "  shallow_water.sinks: [{center:[x,y],radius_m,rate_m_s?}] for street gullies/drains\n",
            "    (omit rate_m_s for full drain each step; finite rate drains up to rate_m_s*dt).\n",
            "  shallow_water.warmup_steps (alias settle_steps, 0..=2048): fast-forward GPU steps\n",
            "    before frame 1 without writing intermediate outputs.\n",
            "  shallow_water.capillary: sigma_n_m, density_kg_m3, viscosity, yield_pa, damping_s,\n",
            "    driver (keyed box), grout:{spacing,offset,width_m,depth_m}, and\n",
            "    drops:[{frame,center:[x,y],radius_m,impulse_m_s,volume_ml}] (same frame OK).\n",
            "  shallow_water.rain or capillary.rain: {rate_mm_hr|total_depth_mm,drop_radius_m,\n",
            "    seed,start_frame,end_frame}; frames are one-based and inclusive. total_depth_mm\n",
            "    distributes a storm evenly across start_frame..=end_frame (or warmup_steps).\n",
            "  shallow_water.textures: {out_dir,format:'png'|'exr'} writes raw depth, wetness,\n",
            "    flow, flow_accum (cumulative sum(h*|u|*dt) m^2) and maps.<fmt>.json (listed in\n",
            "    result.textures).\n",
            "  wetting.bake_uv: {out_dir,format,resolution:8..4096,object|receiver|collider}\n",
            "    auto-binds a UV-mapped scene mesh (or sticky mesh collider / corner_uvs):\n",
            "    // Create UV plane 'Wall' facing -X at x=0.55, then bake UV wetness maps:\n",
            "    await ba.fluid.solve({scenario:'wall_splat_rivulets',frames:24,playback:'none',\n",
            "      wetting:{bake_uv:{out_dir:'wet_uv',format:'png',resolution:256,object:'Wall'}}});\n"
        ),
        "cloth" => {
            "Usage: ba cloth presets | solve [bake.physics options]. See ba describe cloth.solve and ba describe bake.physics.\n"
        }
        "softbody" => {
            "Usage: ba softbody presets | solve [bake.physics options]. See ba describe softbody.solve and ba describe bake.physics.\n"
        }
        "fluid" => concat!(
            "Usage: ba fluid <presets|solve|bench> [OPTIONS]\n\n",
            "Run the standalone pure-Rust + WGSL GPU fluid solver: no daemon, no Python.\n",
            "For a release, build the visible set first. In ba.fluid.solve use <=25 mm cells, one head,\n",
            "  a sealed lintel/jamb and matching collider keyframes:[{frame:12,translation:[0,0,0]},\n",
            "  {frame:35,translation:[1,0,0]}]. Check every opening frame with scene.overlaps exact:true.\n",
            "  Mark walls, doors or props sticky:true. receivers:\"auto\" (default) catches wet trails on\n",
            "  all faces, including shaft returns. Explicit box-face lists override it; [] disables it.\n",
            "  Read ba describe bake.physics --full for wetting, meshing.surface_scale:2 and timing.\n",
            "  presets                                     list scenarios, liquid/gas/adhesion/rain presets (no GPU)\n",
            "  solve --scene rain --out-dir DIR [--preset NAME] [--rain JSON] [--particles P] [--frames F] [--frame-start N]\n",
            "  solve [--scene SCENARIO] [--preset NAME] [--recipe JSON] [--res N|x,y,z] [--frames F]\n",
            "        [--particles P] [--out-dir DIR] [--format bfluid|ply|obj|vdb] [--no-mesh]\n",
            "        [--layers liquid,spray,wetting,thin_film,shallow_water,vdb] [--thin-film] [--shallow-water] [--receivers auto|none]\n",
            "        [--frame-start N] [--preroll N] [--stride N] [--surface-scale 1|2] [--allow-coarse]\n",
            "  Default --surface-scale 2 uses sparse half-pitch sheets. --allow-coarse permits >25 mm preview cells.\n",
            "                                              simulate a scenario, print a JSON summary\n",
            "  bench [--scene blood|fireball] [--res N] [--frames F] [--particles P] [--no-mesh]\n",
            "                                              run the canonical GPU benchmark (JSON BenchReport)\n\n",
            "Rain: bake a pinned puddle and glass droplets to a new or empty directory:\n",
            "  ba fluid solve --scene rain --preset heavy_downpour --frames 8 --rain '{\"show_streaks\":false,\"puddle\":{\"preset\":\"asphalt_puddle\",\"radius\":[1.5,1]},\"surface_drops\":{\"preset\":\"glass_rain\"}}' --out-dir rain-cache\n",
            "  Writes rain.json and samples. Frame numbers are absolute, starting at 1.\n",
            "  Default preset: steady_rain. --particles sets drops (1..=250000); rate_mm_hr sets intensity.\n",
            "  Supply preset and drops once, via flags or --rain JSON. Other keys include camera and canopies.\n",
            "  Use either or both receivers. show_streaks:false keeps impacts and beads while hiding airborne streaks.\n",
            "  Use puddle (radius:[rx,ry] in metres) or shallow_water; surface_drops or thin_film.\n",
            "  ba fluid presets lists rain_presets, receiver_presets.puddles and receiver_presets.surface_drops.\n",
            "  See ba describe fluid.solve for placement and script examples.\n\n",
            "Liquid recipes                 kg/m³    Pa·s     N/m     IOR    appearance\n",
            "  water                         1000    0.001    .072   1.333   clear, mobile\n",
            "  blood (= arterial_blood)      1060    0.0045   .058   1.380   garnet body, ruby thin sheets\n",
            "  thick_blood                   1080    0.35     .064   1.380   slow, clinging crimson\n",
            "  slime                         1080    0.68     .052   1.395   translucent green gel\n",
            "  goo (= ooze)                  1250    2.5      .080   1.420   dense green paste\n",
            "  honey                         1420    6        .068   1.490   clear amber ropes\n",
            "  oil                            895    0.077    .031   1.465   glossy gold film\n",
            "  milk                          1030    0.002    .048   1.345   scattering ivory\n",
            "  mercury                      13534    0.00153  .485      —   reflective, non-foaming\n",
            "  custom                        raw physics, meshing and optics; also omit preset on raw input\n",
            "\n",
            "  ba fluid solve --scene blood_spray --preset blood --recipe '{\"viscosity\":0.012,\"optics\":{\"roughness\":0.031}}'\n",
            "  Nested adhesion, whitewater, foam, meshing and optics patches inherit all omitted values.\n",
            "  ba fluid presets prints every setting. Use optics.absorption:[r,g,b] in m⁻¹, micro_ripple_scale in m.\n",
            "  V5: ba.fluid.solve supports emitters[].phase:{preset:\"honey\",viscosity:1.2,color:[1,0.5,0.05]}.\n",
            "  mixing_rate (s⁻¹) controls blending; 0 preserves ribbons. foam:{edge_affinity:2,dissolve_rate_s:0.8}.\n",
            "  4M slots, 12 surface markers/cell, 3–4 cell Narrow-Band FLIP collar at ≥1M slots.\n",
            "  --recipe '{\"narrow_band\":true}' forces it. --particles 10000000 expands the budget.\n",
            "  Half-pitch extraction defaults to 3 SDF passes and 2 Taubin pairs; check surface_scale for fallback.\n",
            "  Sheets: shallow_water or thin_film with resolution:[512,512] and capillary:{pool,grout,driver,drops}.\n",
            "  Use ba describe bake.physics --full for a keyed blade, pinning and independent waves up to 1024².\n",
            "\n",
            "High-level scenarios (pick one first — automatically couples the right 3D + 2D solvers):\n",
            "  wall_splat_rivulets  1 blood impact + sticky wall + 2D GPU thin-film rivulets (zero popcorn)\n",
            "  lake_splash          1 water plunge + 2D GPU shallow-water waves/wakes\n",
            "  swamp_plunge         1 viscous murky plunge + 2D GPU shallow-water damped wake\n",
            "  blood_spray          1 directional arterial spray + whitewater mist + Spatial PCA sheets\n",
            "  fireball             sparse 8^3-brick combustion fireball + smoke -> OpenVDB (.vdb)\n",
            "  smoke_plume          rising turbulent smoke plume -> OpenVDB (.vdb)\n\n",
            "Animated layers: ba fluid solve --scene wall_splat_rivulets --frames 24 --out-dir /tmp/splat\n",
            "  Writes sequence.json + all enabled layers; --layers selects a comma-separated subset.\n",
            "  .bfluid = Baku Fluid, the generic binary fluid cache. Liquid: frame_0001.bfluid; spray: spray_0001.bfluid.\n",
            "  Water, beer, espresso, honey and blood use the same format. Smoke/fire volumes: frame_0001.vdb.\n",
            "  Farm: set a mesh's baku_fluid_sequence_dir to //take and baku_fluid_layer to liquid, spray, wetting, thin_film or shallow_water.\n",
            "  Local and farm: optional baku_fluid_frames JSON string (e.g. [1,4,7,8,9]) maps scene frames 1..N to solver frames before cache stride.\n",
            "  wetting_0001.ba_mseq: local contact trails on sticky colliders; --receivers none disables.\n",
            "  thin_film_0001.ba_mseq: closed wall mesh with thickness (m) + wet_mask;\n",
            "  shallow_water_0001.ba_mseq: displaced wave grid with height (m) + foam crest mask.\n",
            "  --format obj|ply adds per-layer mesh files. --thin-film / --shallow-water attach a grid.\n",
            "  --preroll warms up before frame 1 (or --frame-start); --stride holds samples without skipping physics.\n",
            "  In a session: ba.fluid.import_sequence({sequence_dir:'/tmp/splat'}) then ba.render.sequence(...).\n",
            "  Native Cycles Beer-Lambert materials are automatic; materials:{liquid:'Custom'} or auto_material:false.\n",
            "  Seek: ba.fluid.load_sequence_frame({object:'Wet',sequence_dir:'/tmp/splat',layer:'thin_film',frame:8}).\n\n",
            "Authoring rules (enforced fail-closed with fix_hint):\n",
            "  1) Use ONE clean connected emitter (or a scenario preset) — NEVER stack overlapping spheres.\n",
            "  2) Every emitter must start strictly OUTSIDE solid colliders (never inside a wall).\n",
            "Defaults: solve blood, 24 frames, 128^3, 200000 particles; bench blood, 100 frames.\n",
            "Only solve and bench initialize the GPU; presets and help never touch the GPU.\n"
        ),
        "mcp" => concat!(
            "Usage: ba mcp [--session NAME] [--edit DIR] [--extensions DIR] [--no-output-schema]\n\n",
            "Serve the command registry as MCP tools over stdio (scene.inspect -> scene_inspect,\n",
            "plus ba_describe). Stateless MCP: session_open/session_reset without a session\n",
            "returns a new id. Pass session on subsequent calls; session_list lists ids.\n",
            "Legacy MCP: --session selects the initial session, ba_session_use switches it.\n",
            "The session's daemon starts on first use, with the GPU when the machine has one\n",
            "(BAKU_GPU=1/0 forces it). Keep the outputSchemas for code mode;\n",
            "--no-output-schema omits result schemas from tools/list.\n",
            "--edit DIR adds one local, session-less edit tool bound to the canonical existing\n",
            "project directory (the catalog is unchanged without it); ba_describe edit shows\n",
            "its project, transaction, history, build and review actions.\n"
        ),
        "daemon" => concat!(
            "Usage: ba daemon <start|stop|status|restart|list> [NAME] [--session NAME] [--all]\n\n",
            "Manage session daemons: start, stop, restart or report one session (NAME or\n",
            "--session, default \"default\"), list every session, or stop them all with --all.\n"
        ),
        "session.list" => concat!(
            "Usage: ba session.list [--pretty]\n\n",
            "List the running, starting, pending and parked session ids of this runtime root as JSON\n",
            "(always; --json is accepted for symmetry), without starting a daemon or pinging a\n",
            "session. 'ba daemon list' stays the physical view: pids, sockets and stale records.\n"
        ),
        #[cfg(feature = "farm")]
        "worker" => WORKER_USAGE,
        "guide" | "help" => concat!(
            "Usage: ba guide [TOPIC|CMD]\n       ba help [TOPIC|CMD]\n\n",
            "Print the full reference, one topic (e.g. physics or \"The loop\"),\n",
            "or a command description (e.g. render.sequence).\n"
        ),
        "commands" => {
            "Usage: ba commands [--full] [--json] [--category NAME]\n\nList each category with its commands; --full adds every summary (or every spec with --json).\n"
        }
        "describe" => {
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

/// `path` with `~` expanded and made absolute, without requiring it to exist. On Windows this
/// resolves drive-relative names (`C:foo`), forward slashes and UNC paths as Windows does.
fn absolute(path: &str) -> std::path::PathBuf {
    let path = ba_protocol::platform::expand_home(path);
    if path.is_absolute() {
        path
    } else {
        std::path::absolute(&path).unwrap_or(path)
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
            // cmd.exe does not expand ~; the CLI does so every platform reads it alike.
            globals.socket = Some(ba_protocol::platform::expand_home(&clean));
        }
        "token" => {
            if globals.token.as_ref().is_some_and(|prev| prev != &value) {
                return Err(CliError::parse("conflicting --token values")
                    .with_hint("Pass --token only once."));
            }
            globals.token = Some(value);
        }
        "request-key" => {
            let clean = non_empty(name, value)?;
            check_conflict("request-key", globals.request_key.as_deref(), &clean)?;
            validate_request_key(&clean)?;
            globals.request_key = Some(clean);
        }
        "runtime-dir" => {
            let clean = non_empty(name, value)?;
            let existing = globals
                .runtime_dir
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned());
            check_conflict("runtime-dir", existing.as_deref(), &clean)?;
            globals.runtime_dir = Some(ba_protocol::platform::expand_home(&clean));
        }
        "idle-shutdown" => {
            let clean = non_empty(name, value)?;
            let existing = globals.idle_shutdown_secs.map(|v| v.to_string());
            check_conflict("idle-shutdown", existing.as_deref(), &clean)?;
            let secs = clean.parse::<u64>().map_err(|_| {
                CliError::parse(format!(
                    "--idle-shutdown expects non-negative seconds, got '{clean}'"
                ))
                .with_hint("Pass --idle-shutdown 0 to disable idle shutdown.")
            })?;
            globals.idle_shutdown_secs = Some(secs);
        }
        "disable-extension" => globals
            .extensions
            .disable(&value)
            .map_err(|e| CliError::parse(e.message))?,
        "no-default-extensions" => {
            globals.extensions.defaults_enabled =
                !parse_bool(&value).ok_or_else(|| CliError::parse("expected true or false"))?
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
        "daemon" | "legacy-blender" => {
            globals.daemon = parse_bool(&value).ok_or_else(|| {
                CliError::parse(format!("--daemon expects true/false, got '{value}'")).with_hint(
                    "Use a bare --daemon, or --daemon=true|false (also 1/0, yes/no, on/off).",
                )
            })?;
            check_backend_conflict(globals)?;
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
            "request-key" => "--request-key open-shot04-1",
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

/// Operation keys are 1..MAX_KEY_BYTES printable ASCII characters, the receipt store's rule,
/// so a bad one fails before any receipt or daemon work.
fn validate_request_key(key: &str) -> Result<(), CliError> {
    let max = ba_supervisor::receipt::MAX_KEY_BYTES;
    if key.len() <= max && key.bytes().all(|byte| byte.is_ascii_graphic()) {
        return Ok(());
    }
    Err(CliError::validation(format!(
        "--request-key must be 1-{max} printable ASCII characters"
    ))
    .with_hint(
        "Use one stable key per logical open/reset attempt, e.g. --request-key open-shot04-1.",
    ))
}

fn parse_bool(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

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
            "session.ping",
        ]);
        assert_eq!(parsed.globals.session.as_deref(), Some("hero"));
        assert_eq!(
            parsed.globals.socket.as_deref(),
            Some(std::path::Path::new("/tmp/x.sock"))
        );
        assert!(parsed.globals.pretty);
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
        ]);
        assert_eq!(p3.globals.session.as_deref(), Some("demo"));
        assert!(p3.globals.no_start);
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

        // --edit binds one existing project directory; without it the default is unchanged.
        assert_eq!(parse_mcp_args(&[]).unwrap(), McpArgs::default());
        assert_eq_edit(&parse_mcp_args(&["--edit".to_string(), "/p".to_string()]));
        assert_eq_edit(&parse_mcp_args(&["--edit=/p".to_string()]));
        assert!(
            parse_mcp_args(&[
                "--edit".to_string(),
                "/p".to_string(),
                "--edit".to_string(),
                "/p".to_string()
            ])
            .is_ok(),
            "an identical duplicate is allowed"
        );
        for bad in [
            vec!["--edit".to_string()],
            vec!["--edit=".to_string()],
            vec!["--edit".to_string(), "--no-output-schema".to_string()],
            vec![
                "--edit".to_string(),
                "/p".to_string(),
                "--edit".to_string(),
                "/q".to_string(),
            ],
        ] {
            assert!(parse_mcp_args(&bad).is_err(), "{bad:?}");
        }
        let pm = parsed_for(&["mcp", "--edit", "/p"]);
        assert!(pm.globals.session.is_none());
        match pm.invocation {
            Invocation::Mcp(args) => {
                let path = args.edit.as_deref().expect("--edit");
                // Component-wise: Windows normalises the leading '/' to the current drive.
                assert!(path.is_absolute() && path.ends_with("p"), "{path:?}");
                assert!(!args.no_output_schema);
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    /// The parsed `--edit` value is the absolute form of /p.
    fn assert_eq_edit(parsed: &Result<McpArgs, CliError>) {
        let path = parsed.as_ref().unwrap().edit.as_deref().expect("--edit");
        assert!(path.is_absolute() && path.ends_with("p"), "{path:?}");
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

        let error = err_for(&["--token", "sensitive", "--token", "other", "session.ping"]);
        assert!(!error.to_value().to_string().contains("sensitive"));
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
    fn describe_and_help_retain_their_command_after_global_flags() {
        for command in ["describe", "help"] {
            let parsed = parsed_for(&["--session", "guide", command, "--pretty"]);
            assert_eq!(parsed.command.as_deref(), Some(command));
            assert!(matches!(parsed.invocation, Invocation::Describe(args) if args.is_empty()));
        }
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
    fn parses_request_key_and_session_list() {
        let list = parsed_for(&["session.list", "--json"]);
        assert!(
            matches!(list.invocation, Invocation::SessionList(ref args) if args == &["--json"])
        );
        let keyed = parsed_for(&["--request-key", "open-1", "session.reset", "--width", "320"]);
        assert_eq!(keyed.globals.request_key.as_deref(), Some("open-1"));
        assert!(
            matches!(keyed.invocation, Invocation::Run { ref cmd, .. } if cmd == "session.reset")
        );
        let err = err_for(&["--request-key", "a", "session.reset", "--request-key", "b"]);
        assert!(
            err.message.contains("conflicting --request-key"),
            "{}",
            err.message
        );
        assert_eq!(
            err_for(&["--request-key", "", "session.reset"]).code,
            "PARSE_ERROR"
        );
        assert_eq!(
            err_for(&["--request-key", "caf\u{e9}", "session.reset"]).code,
            "VALIDATION_ERROR"
        );
        assert!(matches!(
            parsed_for(&["session.list", "--help"]).invocation,
            Invocation::SubHelp(_)
        ));
    }

    #[test]
    fn rejects_unknown_global_flag() {
        let err = parse(&["--nope".to_string(), "session.ping".to_string()]).expect_err("unknown");
        assert_eq!(err.exit, 2);
    }



    /// Windows spellings are values, never flags: a drive letter starts with a letter, and a
    /// backslash-separated path must not be split or normalised on a Unix host either.
    #[test]
    fn windows_style_paths_are_taken_whole() {
        let socket = r"C:\Users\baku test\AppData\Local\baku\sessions\default.sock";
        let parsed = parsed_for(&["--socket", socket, "--no-start", "session.ping"]);
        assert_eq!(parsed.globals.socket.as_deref(), Some(Path::new(socket)));
        assert!(parsed.globals.no_start);
        let runtime = r"\\server\share\baku runtime";
        let parsed = parsed_for(&["--runtime-dir", runtime, "session.info"]);
        assert_eq!(
            parsed.globals.runtime_dir.as_deref(),
            Some(Path::new(runtime))
        );
    }

    #[test]
    fn home_relative_global_paths_are_expanded() {
        let Some(home) = ba_protocol::platform::home_dir() else {
            return;
        };
        let parsed = parsed_for(&["--runtime-dir", "~/rt", "session.info"]);
        let runtime = home.join("rt");
        assert_eq!(
            parsed.globals.runtime_dir.as_deref(),
            Some(runtime.as_path())
        );
        let parsed = parsed_for(&["--socket", "~/.baku/s.sock", "session.info"]);
        let socket = home.join(".baku/s.sock");
        assert_eq!(parsed.globals.socket.as_deref(), Some(socket.as_path()));
    }

    #[cfg(windows)]
    #[test]
    fn windows_module_path_lists_use_semicolons() {
        let value = path_value("module_paths", r"C:\kit;D:\more").unwrap();
        let paths: Vec<String> = serde_json::from_str(&value).unwrap();
        assert_eq!(paths, [r"C:\kit", r"D:\more"].map(str::to_string).to_vec());
    }

    /// `ba worker ...` is its own invocation, so its verbs never reach the registry or take a
    /// command's typed flags; its usage is the CLI's own text.
    #[cfg(feature = "farm")]
    #[test]
    fn worker_verbs_are_read_before_registry_dispatch() {
        let parsed = parsed_for(&["worker", "join", "-"]);
        match parsed.invocation {
            Invocation::Worker(args) => assert_eq!(args, vec!["join", "-"]),
            other => panic!("expected worker, got {other:?}"),
        }
        let parsed = parsed_for(&["--session", "film", "worker", "host", "abc"]);
        assert_eq!(parsed.globals.session.as_deref(), Some("film"));
        assert!(matches!(parsed.invocation, Invocation::Worker(ref a) if a == &["host", "abc"]));

        match parsed_for(&["worker", "--help"]).invocation {
            Invocation::SubHelp(text) => assert!(text.contains("ba worker join")),
            other => panic!("expected worker help, got {other:?}"),
        }
        // Under feature `farm` the word stays reserved: no registry command may swallow it.
        assert!(ba_spec::SpecRegistry::find_command("worker").is_none());
    }

    #[cfg(feature = "farm")]
    #[test]
    fn token_is_a_switch_only_for_a_disposable_join() {
        let p = parsed_for(&["worker", "join", "--token", "--ephemeral"]);
        assert!(p.globals.token.is_none());
        assert!(
            matches!(p.invocation, Invocation::Worker(a) if a == ["join", "--token", "--ephemeral"])
        );
        for args in [
            &["session.ping", "--token", "--ephemeral"][..],
            &["worker", "host", "--token", "--ephemeral"],
        ] {
            assert_eq!(
                parsed_for(args).globals.token.as_deref(),
                Some("--ephemeral")
            );
        }
    }

    #[cfg(not(feature = "farm"))]
    #[test]
    fn worker_is_unknown_without_the_farm_feature() {
        let parsed = parsed_for(&["worker", "join"]);
        assert!(matches!(parsed.invocation, Invocation::Run { ref cmd, .. } if cmd == "worker"));
    }

    /// "ba rigid ..." routes solve/presets to their registry commands; bare and --help stay
    /// local usage, and the bare word adds no registry command.
    #[test]
    fn rigid_verbs_route_to_registry_commands() {
        match parsed_for(&["rigid", "presets"]).invocation {
            Invocation::Run { cmd, args } => {
                assert_eq!(cmd, "rigid.presets");
                assert!(args.is_empty());
            }
            other => panic!("expected rigid.presets, got {other:?}"),
        }
        let solve = [
            "solve",
            "--frame_start",
            "1",
            "--frame_end",
            "48",
            "--solver",
            "GPU",
            "--rigid_preset",
            "preview",
        ];
        let mut argv = vec!["rigid"];
        argv.extend_from_slice(&solve);
        match parsed_for(&argv).invocation {
            Invocation::Run { cmd, args } => {
                assert_eq!(cmd, "rigid.solve");
                let expected: Vec<String> = solve[1..].iter().map(|s| s.to_string()).collect();
                assert_eq!(args, expected);
            }
            other => panic!("expected rigid.solve, got {other:?}"),
        }
        match parsed_for(&["rigid"]).invocation {
            Invocation::SubHelp(text) => assert!(text.contains("Usage: ba rigid")),
            other => panic!("expected rigid usage, got {other:?}"),
        }
        for help in [&["rigid", "--help"][..], &["rigid", "solve", "--help"][..]] {
            match parsed_for(help).invocation {
                Invocation::SubHelp(text) => assert!(text.contains("Usage: ba rigid")),
                other => panic!("expected rigid help, got {other:?}"),
            }
        }
        assert!(ba_spec::SpecRegistry::find_command("rigid").is_none());
    }

    /// "ba fluid ..." is its own invocation, so its verbs never reach registry dispatch: the
    /// word adds no command, and its usage is the CLI's own text.
    #[test]
    fn fluid_verbs_are_read_before_registry_dispatch() {
        match parsed_for(&["fluid", "presets"]).invocation {
            Invocation::Fluid(args) => assert_eq!(args, vec!["presets"]),
            other => panic!("expected fluid, got {other:?}"),
        }
        let solve = [
            "solve",
            "--scene",
            "blood",
            "--preset",
            "arterial_blood",
            "--res",
            "96x64x96",
            "--frames",
            "2",
            "--particles",
            "1000",
            "--out-dir",
            "/tmp/fluid-out",
            "--format",
            "ply",
            "--no-mesh",
        ];
        let mut argv = vec!["fluid"];
        argv.extend_from_slice(&solve);
        let parsed = parsed_for(&argv);
        match parsed.invocation {
            Invocation::Fluid(args) => assert_eq!(args, solve),
            other => panic!("expected fluid solve, got {other:?}"),
        }
        // Global flags may still stand anywhere while the fluid verbs stay verbatim.
        let parsed = parsed_for(&["--pretty", "fluid", "bench", "--scene", "fireball"]);
        assert!(parsed.globals.pretty);
        assert!(
            matches!(parsed.invocation, Invocation::Fluid(ref args) if args == &["bench", "--scene", "fireball"])
        );

        for help in [&["fluid", "--help"][..], &["fluid", "solve", "--help"][..]] {
            match parsed_for(help).invocation {
                Invocation::SubHelp(text) => {
                    assert!(text.contains("Usage: ba fluid"));
                    assert!(text.contains("  presets"));
                    assert!(text.contains("  solve"));
                    assert!(text.contains("  bench"));
                }
                other => panic!("expected fluid help, got {other:?}"),
            }
        }
        // No registry command is named "fluid": the MCP catalog gains nothing.
        assert!(ba_spec::SpecRegistry::find_command("fluid").is_none());
    }

    #[test]
    fn daemon_flag_conflicts_with_native() {
        // --legacy-blender is the deprecated spelling of --daemon.
        for flag in [
            "--daemon",
            "--daemon=true",
            "--legacy-blender",
            "--legacy-blender=1",
        ] {
            let parsed = parsed_for(&[flag, "commands"]);
            assert!(parsed.globals.daemon, "{flag}");
            assert!(!parsed.globals.native);
        }
        assert!(!parsed_for(&["--daemon=false", "commands"]).globals.daemon);

        for argv in [
            &["--daemon", "--native", "commands"][..],
            &["--native", "--daemon", "commands"][..],
            &["--daemon", "--native-strict", "commands"][..],
            &["--legacy-blender", "--native", "commands"][..],
            &["--native", "--legacy-blender=true", "commands"][..],
        ] {
            let err = err_for(argv);
            assert_eq!(err.code, "PARSE_ERROR");
            assert!(err.message.contains("--daemon"), "{}", err.message);
        }
    }

    #[test]
    fn bake_alias_is_not_bake_maps() {
        match parsed_for(&["bake", "--object", "Hero", "--path", "hero.png"]).invocation {
            Invocation::Run { cmd, args } => {
                assert_eq!(cmd, "bake");
                assert_eq!(args, vec!["--object", "Hero", "--path", "hero.png"]);
            }
            other => panic!("unexpected: {other:?}"),
        }
        match parsed_for(&["bake.maps", "--low", "L"]).invocation {
            Invocation::Run { cmd, args } => {
                assert_eq!(cmd, "bake.maps");
                assert_eq!(args, vec!["--low", "L"]);
            }
            other => panic!("unexpected: {other:?}"),
        }
        match parsed_for(&["bake", "--help"]).invocation {
            Invocation::SubHelp(text) => assert!(text.contains("--unwrap true")),
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[test]
    fn bake_usage_documents_blender_bake_types_and_options() {
        for needle in [
            "COMBINED",
            "DIFFUSE",
            "GLOSSY",
            "TRANSMISSION",
            "AO",
            "SHADOW",
            "EMIT",
            "ENVIRONMENT",
            "NORMAL",
            "ROUGHNESS",
            "UV",
            "POSITION",
            "--pass-filter",
            "--resolution",
            "--width",
            "--height",
            "--samples",
            "--margin",
            "--margin-type",
            "ADJACENT_FACES",
            "--normal-space",
            "--normal-swizzle",
            "--normal-r",
            "--normal-g",
            "--normal-b",
            "--device",
            "--material-slots",
            "--selected-to-active",
            "--sources",
            "--use-cage",
            "--cage-object",
            "--cage-extrusion",
            "--max-ray-distance",
            "--uv-map",
            "--format",
            "png8",
            "--image-name",
            "--frame",
            "--unwrap true",
            "--uv",
        ] {
            assert!(BAKE_USAGE.contains(needle), "missing {needle}");
        }
    }

    #[test]
    fn bake_flag_normalization_rewrites_aliases_and_csv_arrays() {
        let tokens: Vec<String> = [
            "--object",
            "Hero",
            "--pass-filter",
            "DIRECT,INDIRECT",
            "--no-pass-direct",
            "--no-pass-indirect",
            "--no-pass-color",
            "--selected-to-active",
            "--selected-to-active=false",
            "--sources",
            "High,HighDetail",
            "--high=Alt",
            "--material-slots",
            "0,1",
            "--margin-type",
            "ADJACENT_FACES",
            "--normal-space",
            "TANGENT",
            "--normal-swizzle",
            "POS_X,NEG_Y,POS_Z",
            "--cage-extrusion",
            "0.05",
            "--cage-object",
            "Cage",
            "--format",
            "png8",
        ]
        .iter()
        .map(|token| (*token).to_owned())
        .collect();
        let normalized = normalize_bake_tokens(&tokens, true);
        assert_eq!(
            normalized,
            vec![
                "--object",
                "Hero",
                "--pass_filter=[\"DIRECT\",\"INDIRECT\"]",
                "--pass_direct=false",
                "--pass_indirect=false",
                "--pass_color=false",
                "--use_selected_to_active",
                "--use_selected_to_active=false",
                "--source_objects=[\"High\",\"HighDetail\"]",
                "--source_objects=[\"Alt\"]",
                "--material_slots=[0,1]",
                "--margin_type",
                "ADJACENT_FACES",
                "--normal_space",
                "TANGENT",
                "--normal_swizzle",
                "POS_X,NEG_Y,POS_Z",
                "--cage_extrusion",
                "0.05",
                "--cage_object",
                "Cage",
                "--format",
                "png8",
            ]
        );
        // JSON arrays pass through untouched.
        let json = normalize_bake_tokens(
            &["--sources".to_owned(), "[\"A\",\"B\"]".to_owned()],
            true,
        );
        assert_eq!(json, vec!["--source_objects", "[\"A\",\"B\"]"]);
        // bake.snow gets kebab-case normalization only, without bake.cycles aliases.
        let snow = normalize_bake_tokens(
            &[
                "--output-dir".to_owned(),
                "snow".to_owned(),
                "--high".to_owned(),
                "X".to_owned(),
            ],
            false,
        );
        assert_eq!(snow, vec!["--output_dir", "snow", "--high", "X"]);
    }

    #[cfg(windows)]
    #[test]
    fn windows_drive_relative_paths_are_made_absolute() {
        let path = absolute(r"C:shots\main.js");
        assert!(path.is_absolute(), "{path:?}");
        assert!(path.to_string_lossy().ends_with(r"shots\main.js"));
    }
}
