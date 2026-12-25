//! Output helpers. Broken pipes (`ba ... | head`) are treated as success, never panics.

use crate::error::{CliError, complete_error_body};
use ba_protocol::Response;
use serde_json::Value;
use std::io::Write;

fn write_value<W: Write>(out: &mut W, value: &Value, pretty: bool) {
    let result = if pretty {
        serde_json::to_writer_pretty(&mut *out, value)
    } else {
        serde_json::to_writer(&mut *out, value)
    };
    if result.is_ok() {
        let _ = out.write_all(b"\n");
    }
    let _ = out.flush();
}

/// Print a JSON value to stdout (one trailing newline).
pub fn print_json(value: &Value, pretty: bool) {
    let stdout = std::io::stdout();
    let mut lock = stdout.lock();
    write_value(&mut lock, value, pretty);
}

/// Print a raw text block to stdout.
pub fn print_text(text: &str) {
    let stdout = std::io::stdout();
    let mut lock = stdout.lock();
    if lock.write_all(text.as_bytes()).is_ok() {
        let _ = lock.flush();
    }
}

pub(crate) fn print_stderr_value(value: &Value, pretty: bool) {
    let stderr = std::io::stderr();
    let mut lock = stderr.lock();
    write_value(&mut lock, value, pretty);
}

/// Print a CLI-originated error as `{"ok": false, "error": ...}` on stderr.
pub fn print_error(error: &CliError, pretty: bool) {
    print_stderr_value(&error.to_value(), pretty);
}

/// The build this CLI was compiled from; a daemon answering with another one is reported.
pub fn cli_build() -> &'static str {
    env!("BA_BUILD_COMMIT")
}

/// Adds `daemon_stale` to a JSON object when the daemon's build is not this CLI's. Only an
/// object changes; the exit status never does, so a stale daemon never blocks a call.
pub fn attach_daemon_stale(value: &mut Value, daemon: Option<&str>, session: &str) {
    ba_mcp::result::attach_daemon_stale(value, daemon, cli_build(), session);
}

/// Print a daemon response (typically a failure) on stderr.
pub fn print_response_error(response: &Response, session: &str, pretty: bool) {
    print_stderr_value(&response_value(response, session), pretty);
}

/// A daemon response as JSON, its error body completed like a CLI error's.
pub fn response_value(response: &Response, session: &str) -> Value {
    let mut value = serde_json::to_value(response).unwrap_or(Value::Null);
    // The build is wire metadata; its mismatch is what clients report as daemon_stale.
    if let Some(object) = value.as_object_mut() {
        object.remove("build");
    }
    if let Some(body) = value.get_mut("error").and_then(Value::as_object_mut) {
        complete_error_body(body);
    }
    attach_daemon_stale(&mut value, response.build.as_deref(), session);
    value
}
