//! Thin blocking local-socket client over the length-prefixed JSON framing.

use crate::error::CliError;
use ba_protocol::transport::{self, Stream};
use ba_protocol::{Request, Response, silence_limit, write_frame};
use serde_json::Value;
use std::io;
use std::path::Path;
use std::time::Duration;

pub struct Client {
    stream: Stream,
}

impl Client {
    pub fn connect(path: &Path) -> Result<Self, CliError> {
        let stream = transport::connect(path).map_err(|error| {
            CliError::connection(format!(
                "cannot connect to daemon socket {}: {error}",
                path.display()
            ))
            .with_hint(
                "Start it with \"ba daemon start\" (or drop --socket so the CLI auto-starts one).",
            )
            .with_details(serde_json::json!({ "socket": path.display().to_string() }))
        })?;
        Ok(Self { stream })
    }

    pub fn call(&mut self, request: &Request) -> Result<Response, CliError> {
        self.exchange(request).map_err(CallError::into_error)
    }

    /// Like call, but tells apart a request that never reached the daemon from one whose
    /// connection dropped, or whose daemon went silent, before any reply.
    pub fn exchange(&mut self, request: &Request) -> Result<Response, CallError> {
        self.exchange_within(request, silence_limit())
    }

    /// [`Self::exchange`], taking the daemon for stopped after `silence` without a frame.
    fn exchange_within(
        &mut self,
        request: &Request,
        silence: Duration,
    ) -> Result<Response, CallError> {
        let _ = self.stream.set_read_timeout(Some(silence));
        let _ = self.stream.set_write_timeout(Some(silence));
        if let Err(error) = write_frame(&mut self.stream, request) {
            return Err(match error.kind() {
                io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut => {
                    CallError::Silent(silent(silence, false))
                }
                _ => CallError::Unsent(io_error(error)),
            });
        }
        let mut reader = Heard {
            stream: &mut self.stream,
            any: false,
        };
        let read = Response::read(&mut reader, &mut |_| {});
        let heard = reader.any;
        match read {
            Ok(Some(response)) => Ok(response),
            Ok(None) => Err(CallError::NoReply(
                CliError::connection("daemon closed the socket before responding")
                    .with_hint("It probably crashed; retry, or run \"ba daemon restart\"."),
            )),
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::ConnectionReset
                        | io::ErrorKind::ConnectionAborted
                        | io::ErrorKind::BrokenPipe
                        | io::ErrorKind::UnexpectedEof
                ) =>
            {
                Err(CallError::NoReply(CliError::connection(format!(
                    "daemon closed the socket before responding ({error})"
                ))))
            }
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) =>
            {
                Err(CallError::Silent(silent(silence, heard)))
            }
            Err(error) => Err(CallError::Failed(io_error(error))),
        }
    }
}

/// The reply stream, noting whether the daemon sent anything (a keepalive counts).
struct Heard<'a> {
    stream: &'a mut Stream,
    any: bool,
}

impl io::Read for Heard<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.stream.read(buf)?;
        self.any |= n > 0;
        Ok(n)
    }
}

/// Why a request on a connection failed.
pub enum CallError {
    /// Writing the request failed: the daemon never read a whole frame, so it
    /// never ran the command.
    Unsent(CliError),
    /// The request was written but the connection was reset or closed before any
    /// reply: the daemon may or may not have run it.
    NoReply(CliError),
    /// The daemon sent nothing for [`silence_limit`], not even a keepalive: it stopped (hung,
    /// killed, or the socket is half-dead). The command may or may not have run.
    Silent(CliError),
    /// Anything else (malformed replies).
    Failed(CliError),
}

impl CallError {
    pub fn into_error(self) -> CliError {
        match self {
            Self::Unsent(error)
            | Self::NoReply(error)
            | Self::Silent(error)
            | Self::Failed(error) => error,
        }
    }
}

/// The daemon sent no frame for `silence`; `heard`: it had sent keepalives on this request.
fn silent(silence: Duration, heard: bool) -> CliError {
    let when = if heard {
        "after sending keepalives"
    } else {
        "without a keepalive"
    };
    CliError::connection(format!(
        "the daemon stopped responding: nothing for {} s {when}",
        silence.as_secs()
    ))
    .with_details(serde_json::json!({ "silent_ms": silence.as_millis() as u64 }))
}

fn io_error(error: io::Error) -> CliError {
    CliError::connection(format!("socket I/O error: {error}"))
}

/// True when something is listening on the socket right now.
#[allow(dead_code)]
pub fn probe(path: &Path) -> bool {
    transport::connect(path).is_ok()
}

/// One short-lived health probe. Returns true only for an ok response.
#[allow(dead_code)]
pub fn ping_once(socket: &Path, token: Option<&str>, timeout: Duration) -> bool {
    let Ok(stream) = transport::connect(socket) else {
        return false;
    };
    let mut client = Client { stream };
    let request = Request {
        id: Some("probe".to_string()),
        cmd: "session.ping".to_string(),
        params: Value::Object(serde_json::Map::new()),
        token: token.map(|value| value.to_string()),
        protocol: ba_protocol::PROTOCOL_VERSION,
        extensions: None,
    };
    matches!(client.exchange_within(&request, timeout), Ok(response) if response.ok)
}

/// Connect, send one request, read one response, disconnect.
#[allow(dead_code)]
pub fn call_once(
    socket: &Path,
    token: Option<&str>,
    cmd: &str,
    params: Value,
) -> Result<Response, CliError> {
    let mut client = Client::connect(socket)?;
    let request = Request {
        id: Some("cli".to_string()),
        cmd: cmd.to_string(),
        params,
        token: token.map(|value| value.to_string()),
        protocol: ba_protocol::PROTOCOL_VERSION,
        extensions: None,
    };
    client.call(&request)
}

/// `BA_HOTLOAD_OTHER_BUILD` in `bindings/blood/hotload/hotload_shim.c`.
const HOTLOAD_OTHER_BUILD: i32 = 100;

/// A script is compiled for the host table of this `ba`, so a session of another build cannot
/// run it. Most often no `ba-daemon` lies beside `ba` and an installed one was started instead.
fn explain_other_build(mut error: CliError, daemon: Option<&str>, session: &str) -> CliError {
    let beside = std::env::current_exe().ok().map(|exe| {
        let exe = std::fs::canonicalize(&exe).unwrap_or(exe);
        exe.with_file_name(format!("ba-daemon{}", std::env::consts::EXE_SUFFIX))
    });
    error.message = format!(
        "session '{session}' runs on Baku build {}, but this ba is build {} and compiles scripts for its own build only",
        daemon.unwrap_or("unknown"),
        crate::output::cli_build(),
    );
    error.with_hint(match beside.filter(|path| !path.is_file()) {
        Some(missing) => format!(
            "There is no {}, so ba started an installed ba-daemon. Copy the ba-daemon of the same build there, then run: ba daemon restart --session {session}",
            missing.display()
        ),
        None => format!(
            "Restart the session on this build (save first): ba daemon restart --session {session}"
        ),
    })
}

/// Resolve (and optionally auto-start) the target daemon session and exchange one RPC.
pub(crate) fn daemon_exchange(
    globals: &crate::args::Globals,
    cmd: &str,
    params: Value,
) -> std::result::Result<Value, CliError> {
    let start = crate::session::Start::for_command(cmd, globals.no_start);
    let mut resolved = crate::session::resolve_for_call(globals, start)?;
    if globals.socket.is_none() {
        crate::session::check_protocol(globals, &resolved)?;
    }
    let can_start = globals.socket.is_none() && start.can_start();
    let mut conn = match Client::connect(&resolved.socket_path) {
        Ok(c) => c,
        Err(_) if can_start => {
            let paths = crate::session::Paths::from_globals(globals);
            let mut fresh = crate::session::ensure_session_slow(&paths, &globals.session_name())?;
            if let Some(tok) = &globals.token {
                fresh.token = Some(tok.clone());
            }
            let c = Client::connect(&fresh.socket_path)?;
            resolved = fresh;
            c
        }
        Err(e) => return Err(e),
    };
    let ext_dir = ba_ext::env_extensions_project().map(|p| p.display().to_string());
    let req = Request {
        id: Some("cli-blood".into()),
        cmd: cmd.to_owned(),
        params,
        token: resolved.token.clone(),
        protocol: ba_protocol::PROTOCOL_VERSION,
        extensions: ext_dir,
    };
    let resp = conn.exchange(&req).map_err(|e| e.into_error())?;
    if resp.ok {
        Ok(resp.result.unwrap_or(Value::Null))
    } else if let Some(err) = resp.error {
        let code = if err
            .details
            .as_ref()
            .is_some_and(|d| d["blood_code"] == "BLOOD_COMPILE_ERROR")
        {
            "BLOOD_COMPILE_ERROR"
        } else {
            err.code.as_str()
        };
        let mut ce = CliError::new(code, err.message);
        if let Some(hint) = err.fix_hint {
            ce = ce.with_hint(hint);
        }
        let other_build = err.details.as_ref().is_some_and(|d| d["status"] == HOTLOAD_OTHER_BUILD);
        if let Some(details) = err.details {
            ce = ce.with_details(details);
        }
        if other_build {
            ce = explain_other_build(ce, resp.build.as_deref(), &globals.session_name());
        }
        Err(ce)
    } else {
        Err(CliError::internal("daemon returned error without body"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_session_of_another_build_is_named_with_the_way_out() {
        let error = CliError::new("SCRIPT_ERROR", "Blood script failed with BA_ERROR (100)");
        let error = explain_other_build(error, Some("0.7.4 (abc)"), "shot");
        assert!(error.message.contains("session 'shot' runs on Baku build 0.7.4 (abc)"));
        assert!(error.message.contains(crate::output::cli_build()));
        let hint = error.fix_hint.unwrap();
        assert!(hint.contains("ba daemon restart --session shot"), "{hint}");
    }
}