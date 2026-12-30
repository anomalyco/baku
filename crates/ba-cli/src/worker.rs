//! `ba worker`: the CLI half of render-farm pairing.
//!
//! The CLI owns no farm state. The installed sibling `ba-daemon` handles administration
//! and runs disposable workers. Even a cloud ticket supplied via BAKU_JOIN_TOKEN reaches
//! the daemon only through a private pipe. An error never echoes what was pasted.

use crate::error::CliError;
use crate::output as out;
use ba_cli::args::{Globals, WORKER_USAGE};
use std::io::{IsTerminal, Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};

/// A ticket is one line of at most 8 KiB (plan §3); a longer one is refused before the daemon
/// sees any of it.
const MAX_TICKET_BYTES: usize = 8192;

/// Public IDs are raw random bytes in hex: 128-bit invite IDs and 256-bit worker/home IDs.
const INVITE_ID_HEX: usize = 32;
const PUBLIC_ID_HEX: usize = 64;

/// The daemon that answers `--farm-admin`: always the binary installed beside this `ba`.
const DAEMON_PROGRAM: &str = if cfg!(windows) {
    "ba-daemon.exe"
} else {
    "ba-daemon"
};

/// Run `ba worker ...` and return the process exit status.
pub fn run(globals: &Globals, tokens: &[String]) -> i32 {
    match execute(globals, tokens) {
        Ok(code) => code,
        Err(error) => {
            out::print_error(&error, globals.pretty);
            error.exit
        }
    }
}

fn execute(globals: &Globals, tokens: &[String]) -> Result<i32, CliError> {
    match parse(tokens, globals)? {
        Verb::Join { pipe } => join(globals, pipe),
        Verb::Ephemeral => ephemeral(globals),
        Verb::Invite { session, lifetime } => invite(globals, &session, lifetime),
        Verb::Host { session, worker } => host(globals, &session, &worker),
        Verb::Unhost { session, worker } => {
            Admin::locate(globals)?.capture_ok(
                &["unhost", &session, &worker],
                "ba-daemon --farm-admin unhost",
            )?;
            out::print_text(&format!("unhosted {worker} from {session}\n"));
            Ok(0)
        }
        Verb::Revoke { id } => revoke(globals, &id),
    }
}

#[derive(Debug)]
enum Verb {
    /// `join` (hidden terminal ticket) or `join -` (one ticket line on stdin).
    Join {
        pipe: bool,
    },
    Ephemeral,
    Invite {
        session: String,
        lifetime: u64,
    },
    Host {
        session: String,
        worker: String,
    },
    Unhost {
        session: String,
        worker: String,
    },
    Revoke {
        id: String,
    },
}

fn parse(tokens: &[String], globals: &Globals) -> Result<Verb, CliError> {
    if globals.token.is_some() {
        return Err(
            CliError::parse("worker never takes a token value in argv").with_hint(WORKER_USAGE)
        );
    }
    let Some((verb, rest)) = tokens.split_first() else {
        return Err(
            CliError::parse("ba worker needs join, invite, host, unhost or revoke")
                .with_hint(WORKER_USAGE),
        );
    };
    match verb.as_str() {
        "join" => match rest {
            [] => Ok(Verb::Join { pipe: false }),
            [only] if only == "-" => Ok(Verb::Join { pipe: true }),
            [token, ephemeral] if token == "--token" && ephemeral == "--ephemeral" => {
                Ok(Verb::Ephemeral)
            }
            // Never echo an argument: a ticket pasted in the wrong place would otherwise land
            // in an error, and an error may reach a log where argv must not.
            [_] => Err(
                CliError::parse("worker join accepts '-' or '--token --ephemeral'")
                    .with_hint(WORKER_USAGE),
            ),
            [_, ..] => {
                Err(CliError::parse("too many arguments for worker join").with_hint(WORKER_USAGE))
            }
        },
        "invite" => {
            let lifetime = match rest {
                [] => 0,
                [flag, seconds] if flag == "--lifetime" => seconds
                    .parse::<u64>()
                    .ok()
                    .ok_or_else(|| {
                        CliError::validation(
                            "invite lifetime must be 0 (unbounded) or a positive integer in seconds",
                        )
                    })?,
                _ => {
                    return Err(
                        CliError::parse("worker invite accepts only --lifetime SECONDS")
                            .with_hint(WORKER_USAGE),
                    );
                }
            };
            let session = globals.session_name();
            validate_session(&session)?;
            Ok(Verb::Invite { session, lifetime })
        }
        "host" | "unhost" => {
            let mut positionals: Vec<&String> = Vec::new();
            for token in rest {
                if token.starts_with('-') {
                    return Err(CliError::parse(
                        "worker host takes a session name and a worker id, not flags",
                    )
                    .with_hint(WORKER_USAGE));
                }
                positionals.push(token);
            }
            let (session, worker) = match positionals.as_slice() {
                [worker] => (globals.session_name(), (*worker).clone()),
                [session, worker] => {
                    if globals.has_explicit_session() {
                        return Err(CliError::parse(
                            "the session is named twice: --session and the first argument",
                        )
                        .with_hint("Name it once: ba --session NAME worker host <worker-id>."));
                    }
                    ((*session).clone(), (*worker).clone())
                }
                [] => {
                    return Err(
                        CliError::parse("ba worker host needs a worker id").with_hint(WORKER_USAGE)
                    );
                }
                [_, _, ..] => {
                    return Err(CliError::parse(
                        "worker host takes at most a session name and a worker id",
                    )
                    .with_hint(WORKER_USAGE));
                }
            };
            validate_session(&session)?;
            let worker = full_id(&worker, "worker id", &[PUBLIC_ID_HEX])?;
            Ok(if verb == "unhost" {
                Verb::Unhost { session, worker }
            } else {
                Verb::Host { session, worker }
            })
        }
        "revoke" => match rest {
            [id] if !id.starts_with('-') => Ok(Verb::Revoke {
                id: full_id(id, "id", &[PUBLIC_ID_HEX, INVITE_ID_HEX])?,
            }),
            [] => Err(CliError::parse("ba worker revoke needs an id").with_hint(WORKER_USAGE)),
            _ => Err(CliError::parse(
                "worker revoke takes exactly one id (a worker or an invite id)",
            )
            .with_hint(WORKER_USAGE)),
        },
        // Not a verb either: with a ticket pasted where the verb goes, it stays unread.
        _ => Err(CliError::parse(
            "unknown worker verb; expected join, invite, host, unhost or revoke",
        )
        .with_hint(WORKER_USAGE)),
    }
}

/// A full public ID in lowercase hex of one of `lengths`; unique prefixes are for MCP, and the
/// local CLI takes the whole id so a grant can never name the wrong machine.
fn full_id(raw: &str, what: &str, lengths: &[usize]) -> Result<String, CliError> {
    let id = raw.trim();
    let wanted = lengths
        .iter()
        .map(|length| length.to_string())
        .collect::<Vec<_>>()
        .join(" or ");
    if lengths.contains(&id.len()) && id.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Ok(id.to_ascii_lowercase());
    }
    Err(
        CliError::validation(format!("{what} must be {wanted} hex characters"))
            .with_hint(WORKER_USAGE),
    )
}

fn validate_session(session: &str) -> Result<(), CliError> {
    // The value stays out of the message: what is not a session id may be a pasted ticket.
    ba_supervisor::validate_session_id(session).map_err(|_| {
        CliError::validation("invalid session id").with_hint(
            "A session id is 1-64 letters, digits, '.', '_' or '-', starting with a letter or digit.",
        )
    })
}

/// Validate one ticket line: nonempty printable ASCII of at most 8 KiB. A ticket is never
/// echoed in an error, and a rejected one never reaches the daemon.
fn ticket_text(raw: &str) -> Result<String, CliError> {
    let ticket = raw.strip_suffix('\r').unwrap_or(raw);
    if ticket.len() > MAX_TICKET_BYTES {
        return Err(ticket_too_long());
    }
    if ticket.is_empty() {
        return Err(CliError::validation("no ticket was given").with_hint(
            "Copy the ticket that 'ba worker host' printed, or write one line to a private pipe for 'ba worker join -'.",
        ));
    }
    if !ticket.bytes().all(|byte| (0x21..=0x7e).contains(&byte)) {
        return Err(CliError::validation(
            "the ticket has characters a ticket never contains (it is one line of printable ASCII)",
        )
        .with_hint(
            "Copy the ticket exactly; a newline, space or non-ASCII character means the input is not a ticket.",
        ));
    }
    Ok(ticket.to_string())
}

fn ticket_too_long() -> CliError {
    CliError::validation(format!(
        "the ticket is longer than {MAX_TICKET_BYTES} bytes"
    ))
    .with_hint("Copy only the one line 'ba worker host' printed; a ticket is smaller than 8 KiB.")
}

/// One bounded line from `input`, the private pipe of `ba worker join -`. Bytes after the
/// newline are ignored: that pipe carries the ticket, not a request stream.
fn read_piped_ticket(input: &mut impl Read) -> Result<String, CliError> {
    let mut line = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        match input.read(&mut byte) {
            Ok(0) => break,
            Ok(_) => {
                if byte[0] == b'\n' {
                    break;
                }
                if line.len() == MAX_TICKET_BYTES {
                    return Err(ticket_too_long());
                }
                line.push(byte[0]);
            }
            Err(error) => {
                return Err(CliError::validation(format!(
                    "cannot read the ticket from stdin: {error}"
                ))
                .with_hint("Write one ticket line to the pipe carrying stdin."));
            }
        }
    }
    let text = std::str::from_utf8(&line).map_err(|_| {
        CliError::validation("the ticket on stdin is not text")
            .with_hint("Write the ticket as one line of printable ASCII.")
    })?;
    ticket_text(text)
}

fn cloud_ticket(text: &str) -> bool {
    text.len() <= MAX_TICKET_BYTES
        && text.strip_prefix("bkt1_").is_some_and(|body| {
            !body.is_empty()
                && body.len().is_multiple_of(2)
                && body
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        })
}

fn ephemeral(globals: &Globals) -> Result<i32, CliError> {
    let ticket = match std::env::var_os("BAKU_JOIN_TOKEN") {
        Some(value) => {
            // SAFETY: the CLI dispatches this local verb on the initial thread,
            // before any client, extension, runtime or other thread starts.
            unsafe { std::env::remove_var("BAKU_JOIN_TOKEN") };
            value
                .into_string()
                .map_err(|_| CliError::validation("invalid cloud ticket"))?
        }
        None if std::io::stdin().is_terminal() => {
            return Err(CliError::validation(
                "provide BAKU_JOIN_TOKEN or a private stdin pipe for the cloud ticket",
            ));
        }
        None => read_piped_ticket(&mut std::io::stdin().lock())?,
    };
    if !cloud_ticket(&ticket) {
        return Err(CliError::validation("invalid cloud ticket"));
    }
    Admin::locate(globals)?.foreground(ticket)
}

#[cfg(unix)]
fn stdout_pipe() -> bool {
    use std::os::{fd::AsFd, unix::fs::FileTypeExt};
    std::io::stdout()
        .as_fd()
        .try_clone_to_owned()
        .and_then(|fd| std::fs::File::from(fd).metadata())
        .is_ok_and(|m| m.file_type().is_fifo())
}

#[cfg(windows)]
fn stdout_pipe() -> bool {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{FILE_TYPE_PIPE, GetFileType};
    // SAFETY: the standard output handle is borrowed for this call only.
    unsafe { GetFileType(std::io::stdout().as_raw_handle()) == FILE_TYPE_PIPE }
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Invitation {
    id: String,
    token: String,
}

fn invitation(bytes: &[u8]) -> Result<Invitation, CliError> {
    serde_json::from_slice::<Invitation>(bytes)
        .ok()
        .filter(|r| {
            r.id.len() == INVITE_ID_HEX
                && r.id
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
                && cloud_ticket(&r.token)
        })
        .ok_or_else(|| CliError::new("DAEMON_ERROR", "invalid cloud invitation reply"))
}

fn invite(globals: &Globals, session: &str, lifetime: u64) -> Result<i32, CliError> {
    if globals.socket.is_some() || std::env::var_os("BAKU_SOCKET").is_some() {
        return Err(CliError::validation(
            "cloud invitations require a named local session",
        ));
    }
    if !stdout_pipe() {
        return Err(CliError::validation(
            "worker invite requires a private stdout pipe",
        ));
    }
    let admin = Admin::locate(globals)?;
    let output = admin.capture(&["invite", session, &lifetime.to_string()])?;
    if !output.status.success() {
        return Err(CliError::new("DAEMON_ERROR", "cannot issue cloud invitation")
            .with_hint("Check the broker and enable relay in farm-policy.json (loopback for isolated tests)."));
    }
    let reply = invitation(&output.stdout)?;
    eprintln!("invite {} (public render selector)", reply.id);
    let mut out = std::io::stdout().lock();
    if writeln!(out, "{}", reply.token)
        .and_then(|()| out.flush())
        .is_err()
    {
        let _ = admin.capture(&["revoke", &reply.id]);
        return Err(CliError::connection("cannot deliver cloud ticket"));
    }
    Ok(0)
}

fn join(globals: &Globals, pipe: bool) -> Result<i32, CliError> {
    let admin = Admin::locate(globals)?;
    let id = worker_id(&admin)?;
    // The public ID goes to stderr before anything is read: home needs it for 'worker host'.
    eprintln!("{}", id.hex);
    if pipe {
        if std::io::stdin().is_terminal() {
            return Err(CliError::validation(
                "'join -' reads its ticket from stdin, and stdin is this terminal",
            )
            .with_hint(
                "Run 'ba worker join' for a hidden terminal prompt, or pipe one ticket line into 'ba worker join -'.",
            ));
        }
        let ticket = read_piped_ticket(&mut std::io::stdin().lock())?;
        // Paired or not, the daemon decides: a revoked/reissued ticket for the same home
        // re-pairs here, and trust refuses a ticket that names a different home.
        return admin.handoff(&["join"], Some(ticket.as_bytes()));
    }
    if id.paired {
        eprintln!("[ba] this worker is already paired; resuming the pinned home.");
        return admin.handoff(&["resume"], None);
    }
    if !std::io::stdin().is_terminal() {
        return Err(CliError::validation(
            "'ba worker join' prompts on the terminal, but stdin is not one",
        )
        .with_hint(
            "Use 'ba worker join -' and write one ticket line to its stdin from a private pipe.",
        ));
    }
    let typed = rpassword::prompt_password("Ticket from home (input hidden): ").map_err(|error| {
        CliError::validation(format!("cannot read the ticket from the terminal: {error}"))
            .with_hint(
                "Use 'ba worker join -' and write one ticket line to its stdin from a private pipe.",
            )
    })?;
    let ticket = ticket_text(&typed)?;
    admin.handoff(&["join"], Some(ticket.as_bytes()))
}

fn host(globals: &Globals, session: &str, worker: &str) -> Result<i32, CliError> {
    // Said once, here, at the grant: this is what the operator is authorizing.
    eprintln!(
        "[ba] granting '{session}' render access to worker {worker} shares that session's whole exact copy with that machine, including linked libraries and assets under BAKU_FARM_ASSET_ROOT or the detected shot project, packed media, embedded texts, unused datablocks and source-path strings. This named render grant survives session shutdown until unhost or revoke. Grant only machines you control, and keep separate sessions for separate trust groups."
    );
    let admin = Admin::locate(globals)?;
    let output = admin.capture_ok(&["host", session, worker], "ba-daemon --farm-admin host")?;
    // stdout is the ticket and nothing else (empty for an already-trusted worker); the daemon
    // puts the public invite id and its expiry on stderr, which is passed through untouched.
    write_stdout(&output.stdout);
    write_stderr(&output.stderr);
    if output.stdout.is_empty() {
        eprintln!(
            "[ba] {worker} was already trusted for session '{session}': no ticket to hand over."
        );
    }
    Ok(0)
}

fn revoke(globals: &Globals, id: &str) -> Result<i32, CliError> {
    let admin = Admin::locate(globals)?;
    admin.capture_ok(&["revoke", id], "ba-daemon --farm-admin revoke")?;
    out::print_text(&format!("revoked {id}\n"));
    Ok(0)
}

/// Write `bytes` to stdout, treating a closed pipe as success like the CLI's other output.
fn write_stdout(bytes: &[u8]) {
    let stdout = std::io::stdout();
    let mut lock = stdout.lock();
    if lock.write_all(bytes).is_ok() {
        let _ = lock.flush();
    }
}

/// Write `bytes` to stderr as they came, so the daemon's invite id and expiry stay separate.
fn write_stderr(bytes: &[u8]) {
    let stderr = std::io::stderr();
    let mut lock = stderr.lock();
    let _ = lock.write_all(bytes);
    let _ = lock.flush();
}

#[derive(Debug)]
struct WorkerId {
    hex: String,
    paired: bool,
}

/// `ba-daemon --farm-admin id`: this worker's public ID and whether it already has a home.
fn worker_id(admin: &Admin) -> Result<WorkerId, CliError> {
    let output = admin.capture_ok(&["id"], "ba-daemon --farm-admin id")?;
    let text = String::from_utf8(output.stdout)
        .map_err(|_| CliError::internal("ba-daemon --farm-admin id printed non-UTF-8 output"))?;
    let mut words = text.split_whitespace();
    let hex = words.next().unwrap_or_default();
    let paired = match words.next() {
        None => false,
        Some("paired") => true,
        Some(_) => return Err(unexpected_id()),
    };
    if words.next().is_some()
        || hex.len() != PUBLIC_ID_HEX
        || !hex.bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        return Err(unexpected_id());
    }
    Ok(WorkerId {
        hex: hex.to_ascii_lowercase(),
        paired,
    })
}

fn unexpected_id() -> CliError {
    CliError::new("DAEMON_ERROR", "ba-daemon did not report a worker id")
        .with_hint("Install a ba-daemon that matches this ba: it must support '--farm-admin id'.")
}

/// The installed daemon beside this `ba`, run in one runtime root. The farm store is the
/// daemon's to write, so every admin operation is a child process, never this process.
struct Admin {
    program: PathBuf,
    /// `--runtime-dir` when the caller chose one, to hand the child the root it cannot inherit.
    /// Otherwise `None`: an inherited `BAKU_RUNTIME_DIR` passes through and the daemon picks
    /// its own normal runtime, which is what a provisioning service needs.
    root: Option<PathBuf>,
}

/// Continuously drain the worker's stderr pipe and return the full, unredacted,
/// untruncated multi-line output (including paths, errors and stack traces).
fn worker_diagnostic(mut stderr: impl Read) -> String {
    let mut buf = Vec::new();
    let _ = stderr.read_to_end(&mut buf);
    let text = String::from_utf8_lossy(&buf);
    text.trim_start_matches('\n')
        .trim_end_matches(['\n', '\r', ' ', '\t'])
        .to_owned()
}

impl Admin {
    fn locate(globals: &Globals) -> Result<Self, CliError> {
        let exe = std::env::current_exe().map_err(|error| {
            CliError::internal(format!("cannot locate this ba binary: {error}"))
        })?;
        let exe = std::fs::canonicalize(&exe).unwrap_or(exe);
        let dir = exe.parent().ok_or_else(|| {
            CliError::internal(format!("this ba binary {} has no folder", exe.display()))
        })?;
        let program = dir.join(DAEMON_PROGRAM);
        if !program.is_file() {
            return Err(CliError::not_found(format!(
                "no {DAEMON_PROGRAM} beside {}",
                exe.display()
            ))
            .with_hint(
                "Install ba-daemon in the same folder as ba: ba worker never searches PATH or the working directory.",
            ));
        }
        Ok(Self {
            program,
            // Only `--runtime-dir` is new information for the child; an inherited
            // BAKU_RUNTIME_DIR reaches it already, and setting nothing leaves a provisioning
            // service free to let the daemon pick its normal runtime.
            root: globals
                .runtime_dir
                .as_deref()
                .map(|dir| ba_supervisor::resolve_runtime_root(Some(dir))),
        })
    }

    /// The child's command: `--farm-admin` and its verb, with the explicit root only.
    fn command(&self, args: &[&str]) -> Command {
        let mut command = Command::new(&self.program);
        command
            .arg("--farm-admin")
            .args(args)
            .env_remove("BAKU_JOIN_TOKEN")
            .env_remove("BAKU_TOKEN");
        for (name, _) in std::env::vars_os() {
            let key = name.to_string_lossy().to_ascii_uppercase();
            if key.starts_with("BAKU_") && key.ends_with("_API_KEY") {
                command.env_remove(name);
            }
        }
        // Only `host` may start a Home broker; forward captured local cloud
        // keys so Home can broker paired LAN-peer cloud renders without
        // copying secrets to peers. Worker commands never receive keys.
        if args.first() == Some(&"host") {
            crate::cloud::apply_captured_keys(&mut command);
        }
        if std::env::var_os("RUST_BACKTRACE").is_none() {
            command.env("RUST_BACKTRACE", "1");
        }
        if let Some(root) = &self.root {
            command.env("BAKU_RUNTIME_DIR", root);
        }
        command
    }

    /// The provider may inject arbitrary credentials. Carry only the local
    /// configuration, scratch and platform settings needed by the broker.
    fn disposable(&self) -> Command {
        let mut cmd = Command::new(&self.program);
        ba_protocol::platform::suppress_console_window(&mut cmd);
        cmd.args(["--farm-worker", "--ephemeral"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .env_clear();
        for name in [
            "BAKU_RUNTIME_DIR",
            "BAKU_STATE_DIR",
            "BAKU_CONFIG",
            "BAKU_GPU",
            "BAKU_GPU_SLOT_PREFIX",
            "BAKU_CYCLES_DEVICE",
            "BAKU_FARM_CACHE_GB",
            "BAKU_SHARED_CACHE_DIR",
            "BA_CYCLES_WORKER",
            "BLOOD",
            "BLOOD_CACHE_DIR",
            "LIBRARY_PATH",
            "PATH",
            "XDG_CONFIG_HOME",
            "XDG_STATE_HOME",
            "XDG_CACHE_HOME",
            "HOME",
            #[cfg(unix)]
            "TMPDIR",
            #[cfg(windows)]
            "USERPROFILE",
            #[cfg(windows)]
            "LOCALAPPDATA",
            #[cfg(windows)]
            "APPDATA",
            #[cfg(windows)]
            "SystemRoot",
            #[cfg(windows)]
            "WINDIR",
            #[cfg(windows)]
            "TEMP",
            #[cfg(windows)]
            "TMP",
        ] {
            if let Some(value) = std::env::var_os(name) {
                cmd.env(name, value);
            }
        }
        cmd.env(
            "RUST_BACKTRACE",
            std::env::var_os("RUST_BACKTRACE").unwrap_or_else(|| "1".into()),
        );
        if let Some(root) = &self.root {
            cmd.env("BAKU_RUNTIME_DIR", root);
        }
        cmd
    }

    fn foreground(&self, ticket: String) -> Result<i32, CliError> {
        let mut child = self.disposable().spawn().map_err(|e| self.cannot_run(&e))?;
        let stderr = child.stderr.take().expect("piped worker stderr");
        let reader = std::thread::spawn(move || worker_diagnostic(stderr));
        // Hold the write end outside Child: wait() closes Child::stdin. EOF
        // is how the worker notices a killed CLI, even on Windows.
        let mut pipe = child.stdin.take().expect("piped worker stdin");
        let sent = writeln!(pipe, "{ticket}");
        drop(ticket);
        if sent.is_err() {
            let _ = child.kill();
        }
        let status = child.wait().map_err(|_| {
            let _ = child.kill();
            let _ = child.wait();
            CliError::internal("cannot wait for cloud worker")
        })?;
        let detail = reader.join().unwrap_or_default();
        if sent.is_err() || !status.success() {
            let message = if detail.is_empty() {
                format!("cloud worker failed ({status})")
            } else {
                format!("cloud worker failed ({status}): {detail}")
            };
            return Err(CliError::connection(message));
        }
        Ok(0)
    }

    /// Run one short admin operation, capturing its stdout (the invite, or the id line) and its
    /// stderr (the public invite id and expiry, or the failure).
    fn capture(&self, args: &[&str]) -> Result<std::process::Output, CliError> {
        let mut cmd = self.command(args);
        ba_protocol::platform::suppress_console_window(&mut cmd);
        cmd.stdin(Stdio::null())
            .output()
            .map_err(|error| self.cannot_run(&error))
    }

    fn capture_ok(&self, args: &[&str], what: &str) -> Result<std::process::Output, CliError> {
        let output = self.capture(args)?;
        if output.status.success() {
            return Ok(output);
        }
        let mut detail = String::from_utf8_lossy(&output.stderr).trim().to_string();
        if detail.chars().count() > 2000 {
            detail = detail.chars().take(2000).collect();
        }
        let status = match output.status.code() {
            Some(code) => format!("ba-daemon exit {code}"),
            None => "ba-daemon was terminated".to_string(),
        };
        let message = if detail.is_empty() {
            format!("{what} failed ({status})")
        } else {
            format!("{what} failed ({status}): {detail}")
        };
        Err(CliError::new("DAEMON_ERROR", message).with_hint(
            "Check the daemon log; ba worker runs the installed ba-daemon beside ba, in this runtime folder.",
        ))
    }

    /// Run the long-lived admin operation (`join`/`resume`) in the foreground: only a ticket,
    /// when given, goes through the child's private stdin pipe.
    fn handoff(&self, args: &[&str], ticket: Option<&[u8]>) -> Result<i32, CliError> {
        let mut child = self
            .command(args)
            .stdin(if ticket.is_some() {
                Stdio::piped()
            } else {
                Stdio::null()
            })
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|error| self.cannot_run(&error))?;
        if let Some(ticket) = ticket {
            let mut stdin = child
                .stdin
                .take()
                .ok_or_else(|| CliError::internal("the daemon's stdin pipe is missing"))?;
            // A daemon that exits before reading (already paired, bad state) closes the pipe:
            // its own stderr says why, so the wait below reports that rather than this write.
            let _ = stdin.write_all(ticket);
            let _ = stdin.write_all(b"\n");
            let _ = stdin.flush();
            drop(stdin);
        }
        let status = child.wait().map_err(|error| {
            CliError::internal(format!(
                "cannot wait for {}: {error}",
                self.program.display()
            ))
        })?;
        Ok(status.code().unwrap_or(1))
    }

    fn cannot_run(&self, error: &std::io::Error) -> CliError {
        CliError::connection(format!(
            "cannot run {}: {error}",
            self.program.display()
        ))
        .with_hint(
            "Install ba-daemon in the same folder as ba: ba worker never searches PATH or the working directory.",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WORKER_ID: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const INVITE_ID: &str = "0123456789abcdef0123456789abcdef";

    fn strings(args: &[&str]) -> Vec<String> {
        args.iter().map(|arg| arg.to_string()).collect()
    }

    fn globals(session: Option<&str>) -> Globals {
        Globals {
            session: session.map(str::to_string),
            ..Globals::default()
        }
    }

    #[test]
    fn join_requires_an_explicit_input_mode() {
        match parse(&strings(&["join"]), &globals(None)).unwrap() {
            Verb::Join { pipe: false } => {}
            other => panic!("unexpected verb: {other:?}"),
        }
        match parse(&strings(&["join", "-"]), &globals(None)).unwrap() {
            Verb::Join { pipe: true } => {}
            other => panic!("unexpected verb: {other:?}"),
        }
        assert!(matches!(
            parse(
                &strings(&["join", "--token", "--ephemeral"]),
                &globals(None)
            )
            .unwrap(),
            Verb::Ephemeral
        ));
        for bad in [
            strings(&["join", "ticket"]),
            strings(&["join", "-", "more"]),
            strings(&["join", "--ticket", "x"]),
            strings(&["join", "--token"]),
            strings(&["join", "--ephemeral"]),
            strings(&["join", "--token", "--ephemeral", "extra"]),
        ] {
            assert_eq!(parse(&bad, &globals(None)).unwrap_err().code, "PARSE_ERROR");
        }
    }

    #[test]
    fn cloud_invites_are_session_scoped_and_bounded() {
        for (args, expected) in [
            (&["invite"][..], 0),
            (&["invite", "--lifetime", "0"], 0),
            (&["invite", "--lifetime", "1"], 1),
            (&["invite", "--lifetime", "86400"], 86400),
            (&["invite", "--lifetime", "604800"], 604800),
        ] {
            let verb = parse(&strings(args), &globals(Some("shot"))).unwrap();
            assert!(
                matches!(verb, Verb::Invite { session, lifetime } if session == "shot" && lifetime == expected)
            );
        }
        for invalid in ["-1", "1h", "18446744073709551616"] {
            assert!(parse(&strings(&["invite", "--lifetime", invalid]), &globals(None)).is_err());
        }
        assert!(parse(&strings(&["invite"]), &globals(Some("../shot"))).is_err());
    }

    #[test]
    fn an_argv_bearer_never_selects_a_persistent_join_or_reaches_an_error() {
        for argv in [
            &["worker", "join", "--token", "bkt1_1234"][..],
            &["worker", "join", "--token=bkt1_1234", "--ephemeral"],
            &["worker", "join", "--token", "--ephemeral", "bkt1_1234"],
            &["worker", "invite", "--lifetime", "bkt1_1234"],
        ] {
            let parsed = ba_cli::args::parse(&strings(argv)).unwrap();
            let ba_cli::args::Invocation::Worker(args) = parsed.invocation else {
                panic!("not a worker invocation")
            };
            let error = parse(&args, &parsed.globals).unwrap_err();
            assert!(!error.to_value().to_string().contains("bkt1_1234"));
        }
    }

    #[test]
    fn cloud_ticket_output_is_validated_before_forwarding() {
        let reply = |token: &str| {
            invitation(
                &serde_json::to_vec(&serde_json::json!({"id": INVITE_ID, "token": token})).unwrap(),
            )
        };
        assert!(reply("bkt1_a0").is_ok());
        for invalid in ["", "bakuwrk1.abc", "bkt1_", "bkt1_a0\nextra", "bkt1_zz"] {
            assert!(reply(invalid).is_err());
        }
        assert!(!cloud_ticket(&format!(
            "bkt1_{}",
            "a".repeat(MAX_TICKET_BYTES)
        )));
    }

    #[test]
    fn host_takes_the_selected_session_and_one_full_worker_id() {
        match parse(&strings(&["host", WORKER_ID]), &globals(Some("film"))).unwrap() {
            Verb::Host { session, worker } => {
                assert_eq!(session, "film");
                assert_eq!(worker, WORKER_ID);
            }
            other => panic!("unexpected verb: {other:?}"),
        }
        // No --session: the default session is the one granted.
        match parse(&strings(&["host", WORKER_ID]), &globals(None)).unwrap() {
            Verb::Host { session, .. } => assert_eq!(session, globals(None).session_name()),
            other => panic!("unexpected verb: {other:?}"),
        }
        // The whole id, in either case on input.
        let upper = WORKER_ID.to_ascii_uppercase();
        match parse(&strings(&["host", &upper]), &globals(None)).unwrap() {
            Verb::Host { worker, .. } => assert_eq!(worker, WORKER_ID),
            other => panic!("unexpected verb: {other:?}"),
        }
        // A first positional may name the session instead, unless --session also did.
        if !globals(None).has_explicit_session() {
            match parse(&strings(&["host", "film", WORKER_ID]), &globals(None)).unwrap() {
                Verb::Host { session, worker } => {
                    assert_eq!(session, "film");
                    assert_eq!(worker, WORKER_ID);
                }
                other => panic!("unexpected verb: {other:?}"),
            }
        }
        let twice = parse(
            &strings(&["host", "film", WORKER_ID]),
            &globals(Some("film")),
        )
        .unwrap_err();
        assert_eq!(twice.code, "PARSE_ERROR");
    }

    #[test]
    fn host_refuses_absent_short_or_malformed_ids() {
        assert_eq!(
            parse(&strings(&["host"]), &globals(None)).unwrap_err().code,
            "PARSE_ERROR"
        );
        for bad in [
            &WORKER_ID[..63],
            &WORKER_ID[..32],
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdeg",
            "  ",
        ] {
            let error = parse(&strings(&["host", bad]), &globals(None)).unwrap_err();
            assert_eq!(error.code, "VALIDATION_ERROR", "{bad:?}");
        }
        // A bad session or an extra positional fails before any daemon runs.
        let error = parse(&strings(&["host", "bad name", WORKER_ID]), &globals(None)).unwrap_err();
        assert_eq!(error.code, "VALIDATION_ERROR");
        let error = parse(
            &strings(&["host", "film", WORKER_ID, "extra"]),
            &globals(None),
        )
        .unwrap_err();
        assert_eq!(error.code, "PARSE_ERROR");
        assert!(!error.to_value().to_string().contains(WORKER_ID));
    }

    #[test]
    fn revoke_takes_a_worker_or_invite_id_only() {
        for id in [WORKER_ID, INVITE_ID] {
            match parse(&strings(&["revoke", id]), &globals(None)).unwrap() {
                Verb::Revoke { id: value } => assert_eq!(value, id),
                other => panic!("unexpected verb: {other:?}"),
            }
        }
        for bad in [&WORKER_ID[..63], &INVITE_ID[..31], "not-hex", "-abc"] {
            let error = parse(&strings(&["revoke", bad]), &globals(None)).unwrap_err();
            assert!(matches!(error.code, "PARSE_ERROR" | "VALIDATION_ERROR"));
        }
        assert_eq!(
            parse(&strings(&["revoke"]), &globals(None))
                .unwrap_err()
                .code,
            "PARSE_ERROR"
        );
        assert_eq!(
            parse(&strings(&["delete", WORKER_ID]), &globals(None))
                .unwrap_err()
                .code,
            "PARSE_ERROR"
        );
    }

    /// A ticket pasted where a verb, an id, a session or an extra argument goes is not echoed:
    /// its bytes must not appear in the error the CLI writes.
    #[test]
    fn a_pasted_ticket_is_never_echoed() {
        const PASTED: &str = "bakuwrk1.SECRET-TICKET-9f8e7d6c5b4a";
        let cases = [
            strings(&[PASTED]),
            strings(&[PASTED, "join"]),
            strings(&["join", PASTED]),
            strings(&["join", "-", PASTED]),
            strings(&["host", PASTED, PASTED, PASTED]),
            strings(&["host", "--secret", PASTED]),
            strings(&["revoke", PASTED, PASTED]),
        ];
        for tokens in cases {
            let error = parse(&tokens, &globals(None)).unwrap_err();
            let body = error.to_value().to_string();
            assert!(!body.contains(PASTED), "{tokens:?} echoed: {body}");
        }
        // Not even a pasted ticket used as an invalid session name is quoted.
        let bad_session = format!("{PASTED} x");
        let error =
            parse(&strings(&["host", &bad_session, WORKER_ID]), &globals(None)).unwrap_err();
        assert_eq!(error.code, "VALIDATION_ERROR");
        assert!(!error.to_value().to_string().contains(PASTED));
    }

    /// `--runtime-dir` is handed to the daemon; otherwise nothing is forced, so an inherited
    /// BAKU_RUNTIME_DIR (or the daemon's own normal runtime) stands.
    #[test]
    fn only_an_explicit_runtime_root_is_forwarded() {
        let explicit = Admin {
            program: PathBuf::from("ba-daemon"),
            root: Some(PathBuf::from("/rt/worker")),
        };
        let command = explicit.command(&["id"]);
        let env: Vec<(String, Option<String>)> = command
            .get_envs()
            .filter(|(_, value)| value.is_some())
            .map(|(name, value)| {
                (
                    name.to_string_lossy().into_owned(),
                    value.map(|value| value.to_string_lossy().into_owned()),
                )
            })
            .collect();
        let mut expected = vec![(
            "BAKU_RUNTIME_DIR".to_string(),
            Some("/rt/worker".to_string()),
        )];
        if std::env::var_os("RUST_BACKTRACE").is_none() {
            expected.push(("RUST_BACKTRACE".to_string(), Some("1".to_string())));
        }
        assert_eq!(env, expected);
        let inherited = Admin {
            program: PathBuf::from("ba-daemon"),
            root: None,
        };
        assert!(
            inherited
                .command(&["id"])
                .get_envs()
                .all(|(name, value)| value.is_none() || name == "RUST_BACKTRACE")
        );
    }

    #[test]
    fn tickets_are_one_bounded_printable_line() {
        assert_eq!(
            ticket_text("bakuwrk1.ABC-def_9").unwrap(),
            "bakuwrk1.ABC-def_9"
        );
        assert_eq!(ticket_text("bakuwrk1.ABC\r").unwrap(), "bakuwrk1.ABC");
        let longest = "a".repeat(MAX_TICKET_BYTES);
        assert_eq!(ticket_text(&longest).unwrap().len(), MAX_TICKET_BYTES);
        let too_long = "a".repeat(MAX_TICKET_BYTES + 1);
        for bad in [
            String::new(),
            too_long,
            "two words".to_string(),
            "line\nbreak".to_string(),
            "nön-ascii".to_string(),
        ] {
            let error = ticket_text(&bad).unwrap_err();
            assert_eq!(error.code, "VALIDATION_ERROR");
            // Never echo the input: an error may reach a log where argv does not.
            assert!(!error.message.contains(&bad) || bad.is_empty());
        }
    }

    #[test]
    fn a_piped_ticket_is_one_bounded_line() {
        let mut input = std::io::Cursor::new(b"ticket-1\nignored\n".to_vec());
        assert_eq!(read_piped_ticket(&mut input).unwrap(), "ticket-1");
        let mut input = std::io::Cursor::new(b"ticket-2".to_vec());
        assert_eq!(read_piped_ticket(&mut input).unwrap(), "ticket-2");
        let mut input = std::io::Cursor::new(b"ticket-3\r\n".to_vec());
        assert_eq!(read_piped_ticket(&mut input).unwrap(), "ticket-3");
        let mut input = std::io::Cursor::new(Vec::new());
        assert_eq!(
            read_piped_ticket(&mut input).unwrap_err().code,
            "VALIDATION_ERROR"
        );
        let mut input = std::io::Cursor::new("a".repeat(MAX_TICKET_BYTES + 1).into_bytes());
        assert_eq!(
            read_piped_ticket(&mut input).unwrap_err().code,
            "VALIDATION_ERROR"
        );
    }

    #[cfg(unix)]
    fn fake_daemon(name: &str, body: &str) -> (PathBuf, PathBuf) {
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir().join(format!("ba-worker-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let program = dir.join("ba-daemon");
        std::fs::write(&program, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
        (dir, program)
    }

    #[test]
    fn worker_diagnostic_preserves_full_multiline_stderr_and_backtrace() {
        let long_line = "x".repeat(10_000);
        let log = format!(
            concat!(
                "ba-daemon: render child exited with status 89 (cycles_render_failed); stderr tail:\n",
                "    0: CUDA error at /in/scene.blend: unexpected token in shader\n",
                "Stack backtrace:\n",
                "   0: ba_daemon::farm::child::serve\n",
                "             at crates/ba-daemon/src/farm/child.rs:585:10\n",
                "{}\n",
                "ba-daemon: shutting down worker\n",
            ),
            long_line
        );
        let msg = worker_diagnostic(log.as_bytes());
        assert_eq!(msg, log.trim_end_matches('\n'));
        assert!(!msg.contains("[redacted]"));
    }

    #[cfg(unix)]
    #[test]
    fn disposable_failure_drains_and_surfaces_full_stderr() {
        let (dir, program) = fake_daemon(
            "failed",
            r#"IFS= read -r _ticket
i=0
while [ "$i" -lt 4096 ]; do echo "line-$i: /in/scene.blend detail" >&2; i=$((i + 1)); done
echo "GPU probe failed: CUDA_ERROR_OUT_OF_MEMORY" >&2
exit 1"#,
        );
        let error = Admin {
            program,
            root: Some(dir.clone()),
        }
        .foreground("bkt1_deadbeef".into())
        .unwrap_err();
        assert!(error.message.contains("line-0: /in/scene.blend detail"));
        assert!(error.message.contains("line-4095: /in/scene.blend detail"));
        assert!(
            error
                .message
                .contains("GPU probe failed: CUDA_ERROR_OUT_OF_MEMORY")
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[cfg(unix)]
    #[test]
    fn disposable_worker_gets_only_the_private_pipe_and_runtime_settings() {
        let (dir, program) = fake_daemon(
            "disposable",
            r#"test "$#" = 2 && test "$1" = --farm-worker && test "$2" = --ephemeral || exit 1
test -z "${BAKU_JOIN_TOKEN+x}${BAKU_TOKEN+x}${BAKU_MOCK_API_KEY+x}${SSH_AUTH_SOCK+x}" || exit 2
test -n "$BAKU_RUNTIME_DIR" || exit 3
test -n "$PATH" || exit 4
IFS= read -r ticket && test "$ticket" = bkt1_1234"#,
        );
        let admin = Admin {
            program,
            root: Some(dir.clone()),
        };
        assert_eq!(admin.foreground("bkt1_1234".into()).unwrap(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn disposable_worker_forwards_toolchain_env_and_strips_secrets() {
        const SENTINEL: &str = "BA_TEST_DISPOSABLE_TOOLCHAIN_CHILD";
        if std::env::var_os(SENTINEL).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "worker::tests::disposable_worker_forwards_toolchain_env_and_strips_secrets",
                    "--nocapture",
                ])
                .env(SENTINEL, "1")
                .env("PATH", "/opt/baku/bin:/opt/blood:/usr/bin:/bin")
                .env("BLOOD", "/opt/blood/blood")
                .env("BLOOD_CACHE_DIR", "/var/lib/baku/blood-cache")
                .env("LIBRARY_PATH", "/opt/baku/lib")
                .env("BA_CYCLES_WORKER", "/opt/baku/lib/cycles/ba-cycles-worker")
                .env("BAKU_JOIN_TOKEN", "bkt1_secret")
                .env("BAKU_TOKEN", "tok_secret")
                .env("BAKU_MOCK_API_KEY", "key_secret")
                .env("SSH_AUTH_SOCK", "/tmp/ssh.sock")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let (dir, program) = fake_daemon(
            "disposable-toolchain",
            r#"test "$PATH" = "/opt/baku/bin:/opt/blood:/usr/bin:/bin" || exit 10
test "$BLOOD" = "/opt/blood/blood" || exit 11
test "$BLOOD_CACHE_DIR" = "/var/lib/baku/blood-cache" || exit 12
test "$LIBRARY_PATH" = "/opt/baku/lib" || exit 13
test "$BA_CYCLES_WORKER" = "/opt/baku/lib/cycles/ba-cycles-worker" || exit 14
test -z "${BAKU_JOIN_TOKEN+x}${BAKU_TOKEN+x}${BAKU_MOCK_API_KEY+x}${SSH_AUTH_SOCK+x}" || exit 15
IFS= read -r ticket && test "$ticket" = bkt1_1234"#,
        );
        let admin = Admin {
            program,
            root: Some(dir.clone()),
        };
        assert_eq!(admin.foreground("bkt1_1234".into()).unwrap(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn a_ticket_moves_on_the_daemons_private_stdin_pipe() {
        let (dir, program) = fake_daemon(
            "handoff",
            r#"dir=$(dirname "$0")
printf '%s\n' "$@" > "$dir/argv"
printf '%s' "${BAKU_RUNTIME_DIR-}" > "$dir/root"
cat > "$dir/stdin""#,
        );
        let root = std::env::temp_dir().join("ba-worker-runtime");
        let admin = Admin {
            program,
            root: Some(root.clone()),
        };
        assert_eq!(admin.handoff(&["join"], Some(b"SECRET-TICKET")).unwrap(), 0);

        let argv = std::fs::read_to_string(dir.join("argv")).unwrap();
        assert_eq!(argv.lines().collect::<Vec<_>>(), ["--farm-admin", "join"]);
        assert!(!argv.contains("SECRET-TICKET"));
        assert_eq!(
            std::fs::read_to_string(dir.join("stdin")).unwrap(),
            "SECRET-TICKET\n"
        );
        assert_eq!(
            std::fs::read_to_string(dir.join("root")).unwrap(),
            root.display().to_string()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn host_runs_the_admin_form_with_its_session_and_worker_id() {
        let (dir, program) = fake_daemon(
            "host",
            r#"dir=$(dirname "$0")
printf '%s\n' "$@" > "$dir/argv"
printf '%s' 'bakuwrk1.ticket'"#,
        );
        let admin = Admin {
            program,
            root: Some(std::env::temp_dir()),
        };
        let output = admin.capture(&["host", "film", WORKER_ID]).unwrap();
        assert_eq!(output.stdout, b"bakuwrk1.ticket");
        assert_eq!(
            std::fs::read_to_string(dir.join("argv"))
                .unwrap()
                .lines()
                .collect::<Vec<_>>(),
            ["--farm-admin", "host", "film", WORKER_ID]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn the_worker_id_line_is_read_strictly() {
        for (name, body, paired) in [
            ("unpaired", format!("printf '%s\\n' '{WORKER_ID}'"), false),
            (
                "paired",
                format!("printf '%s\\n' '{WORKER_ID} paired'"),
                true,
            ),
        ] {
            let (dir, program) = fake_daemon(name, &body);
            let admin = Admin {
                program,
                root: Some(std::env::temp_dir()),
            };
            let id = worker_id(&admin).unwrap();
            assert_eq!(id.hex, WORKER_ID);
            assert_eq!(id.paired, paired);
            let _ = std::fs::remove_dir_all(&dir);
        }
        for (name, body) in [
            ("short", "printf '%s' 'abc'".to_string()),
            ("words", format!("printf '%s\\n' '{WORKER_ID} maybe'")),
            ("empty", "true".to_string()),
        ] {
            let (dir, program) = fake_daemon(name, &body);
            let admin = Admin {
                program,
                root: Some(std::env::temp_dir()),
            };
            assert_eq!(worker_id(&admin).unwrap_err().code, "DAEMON_ERROR");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_daemon_failure_keeps_its_own_words() {
        let (dir, program) = fake_daemon("failure", "echo 'farm state is unreadable' >&2\nexit 3");
        let admin = Admin {
            program,
            root: Some(std::env::temp_dir()),
        };
        let error = admin
            .capture_ok(&["revoke", WORKER_ID], "ba-daemon --farm-admin revoke")
            .unwrap_err();
        assert_eq!(error.code, "DAEMON_ERROR");
        assert!(
            error.message.contains("farm state is unreadable"),
            "{}",
            error.message
        );
        assert!(error.message.contains("exit 3"), "{}", error.message);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
