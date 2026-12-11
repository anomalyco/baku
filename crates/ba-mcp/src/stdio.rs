//! Process-level stdio entry point used by 'ba mcp'.

use crate::client::{SessionClient, SessionClientOptions};
use crate::server::McpServer;
use std::io;
use std::path::PathBuf;

/// Run the MCP server on stdin/stdout until EOF and return a process exit code.
///
/// The session comes from the argument, then BAKU_SESSION. An explicit
/// BAKU_SOCKET attaches to an existing daemon; otherwise a daemon may
/// be started (BAKU_MCP_AUTOSTART=0 disables that). ba_session_use switches this
/// process to another session, attached or started the same way.
/// `output_schema` lists each tool's outputSchema (see [`McpServer::set_output_schema`]).
pub fn run_mcp_stdio(session_id: &str, output_schema: bool) -> i32 {
    let session = session_name(session_id);
    let debug = env_flag("BAKU_MCP_DEBUG").unwrap_or(false);
    let options = session_client_options(&session);
    let mut server = McpServer::new(Box::new(SessionClient::new(options.clone())));
    server.set_output_schema(output_schema);
    server.enable_session_use(
        &session,
        Box::new(move |name| {
            // An explicit BAKU_SOCKET/TOKEN is the starting session's daemon; other
            // sessions resolve by name and auto-start like the default does.
            let mut other = SessionClientOptions {
                session_id: name.to_string(),
                autostart: env_flag("BAKU_MCP_AUTOSTART").unwrap_or(true),
                ..options.clone()
            };
            if other.socket_path.take().is_some() {
                other.token = None;
            }
            Box::new(SessionClient::new(other))
        }),
    );

    // Progress notifications go out between the call's request and its response, on the same
    // stdout (its lock is reentrant: serve holds it on this thread).
    server.set_progress_sink(Some(Box::new(|notification| {
        let mut out = io::stdout().lock();
        if serde_json::to_writer(&mut out, &notification).is_ok() {
            let _ = io::Write::write_all(&mut out, b"\n");
            let _ = io::Write::flush(&mut out);
        }
    })));
    let stdin = io::stdin();
    let stdout = io::stdout();
    let result = server.serve(stdin.lock(), &mut stdout.lock(), None);
    server.close();

    match result {
        Ok(handled) => {
            if debug {
                eprintln!(
                    "[{}/{}] MCP session '{}' closed after {} message(s)",
                    crate::server::SERVER_NAME,
                    crate::server::SERVER_VERSION,
                    session,
                    handled
                );
            }
            0
        }
        Err(error) => {
            eprintln!("[baku-mcp] stdio transport error: {error}");
            1
        }
    }
}

/// The session from the argument, then BAKU_SESSION, then "default".
pub(crate) fn session_name(session_id: &str) -> String {
    if session_id.trim().is_empty() {
        std::env::var("BAKU_SESSION").unwrap_or_else(|_| "default".to_string())
    } else {
        session_id.to_string()
    }
}

/// Daemon client options from the BAKU_* environment, shared by the
/// stdio transport.
pub(crate) fn session_client_options(session: &str) -> SessionClientOptions {
    let runtime_dir = std::env::var_os("BAKU_RUNTIME_DIR").map(PathBuf::from);
    let socket_path = std::env::var_os("BAKU_SOCKET").map(PathBuf::from);
    let token = std::env::var_os("BAKU_TOKEN").map(|value| value.to_string_lossy().into_owned());
    let autostart = env_flag("BAKU_MCP_AUTOSTART").unwrap_or(socket_path.is_none());

    SessionClientOptions {
        session_id: session.to_string(),
        runtime_dir,
        socket_path,
        token,
        autostart,
        ..SessionClientOptions::default()
    }
}

pub(crate) fn env_flag(name: &str) -> Option<bool> {
    let raw = std::env::var(name).ok()?;
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}
