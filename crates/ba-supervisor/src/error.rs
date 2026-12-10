//! Error type for session supervision, daemon spawning and worker pools (RS-14).

use ba_protocol::error::ErrorBody;
use ba_protocol::{CommandError, ErrorCode};
use std::io;

pub type Result<T> = std::result::Result<T, SupervisorError>;

/// Errors produced by the supervisor. Every variant carries enough context for
/// an agent to fix the problem without reading the daemon log first.
#[derive(Debug)]
pub enum SupervisorError {
    /// Session name failed the portable identifier rules.
    InvalidSessionId { session_id: String },
    /// Filesystem / socket I/O failure with the operation that failed.
    Io { context: String, source: io::Error },
    /// The daemon answered with a ba_protocol error body.
    Remote(ErrorBody),
    /// No ba-daemon executable could be located.
    DaemonNotFound { searched: Vec<String> },
    /// The daemon exited before it ever answered session.ping.
    DaemonExited { pid: Option<u32>, log_tail: String },
    /// The daemon did not become ready inside the boot timeout.
    BootTimeout { seconds: f64, log_tail: String },
    /// The session registry disappeared between two operations.
    NotRegistered { session_id: String },
    /// The session's daemon holds its lock (it runs) but cannot be reached or ended.
    Unreachable {
        session_id: String,
        pid: Option<u32>,
        reason: String,
    },
    /// Recovery after a mid-command connection loss also failed.
    RecoveryFailed { command: String, original: String },
    /// Invalid argument supplied by the caller.
    InvalidArgument(String),
    /// A worker thread panicked (or another unexpected internal state).
    Internal(String),
}

impl SupervisorError {
    pub(crate) fn io(context: impl Into<String>, source: io::Error) -> Self {
        Self::Io {
            context: context.into(),
            source,
        }
    }

    /// True when the error means the socket connection itself broke, so a
    /// crash-recovery respawn is worthwhile. Protocol-level errors (a daemon
    /// that answered ok:false) are not retried.
    pub fn is_connection_error(&self) -> bool {
        matches!(self, Self::Io { .. })
    }

    /// Short, actionable hint mirroring CommandError::fix_hint.
    pub fn hint(&self) -> &'static str {
        match self {
            Self::InvalidSessionId { .. } => {
                "Use 1-64 characters from [A-Za-z0-9._-], starting with a letter or digit."
            }
            Self::Io { .. } => "Check that the runtime directory exists and is writable (0700).",
            Self::Remote(_) => "The daemon rejected the command; inspect the error details.",
            Self::DaemonNotFound { .. } => {
                "Build the workspace (cargo build -p ba-daemon) or set BLENDER_AGENT_DAEMON_BIN to the ba-daemon binary."
            }
            Self::DaemonExited { .. } => {
                "Read the daemon log tail; usually a missing libblender_agent.so or an early Blender init failure."
            }
            Self::BootTimeout { .. } => {
                "Increase the boot timeout, or check the daemon log for Blender/GPU initialization stalls."
            }
            Self::NotRegistered { .. } => {
                "Retry; the session state file was removed while starting."
            }
            Self::RecoveryFailed { .. } => {
                "The daemon crashed twice. Check the session log before retrying the command."
            }
            Self::Unreachable { .. } => {
                "Retry shortly (a daemon re-binds a removed socket file), or end it with 'ba daemon stop --session <name> --kill'."
            }
            Self::InvalidArgument(_) => "Fix the argument value and retry.",
            Self::Internal(_) => "Retry; if it persists, report the supervisor log line.",
        }
    }

    /// A ba_protocol error body, when this is a remote command failure.
    pub fn error_body(&self) -> Option<&ErrorBody> {
        match self {
            Self::Remote(body) => Some(body),
            _ => None,
        }
    }

    /// Convert to the wire-level error body used by job/pool handlers.
    pub fn to_body(&self) -> ErrorBody {
        if let Self::Remote(body) = self {
            return body.clone();
        }
        let code = match self {
            Self::InvalidSessionId { .. } | Self::InvalidArgument(_) => ErrorCode::ValidationError,
            Self::DaemonNotFound { .. } | Self::NotRegistered { .. } => ErrorCode::NotFound,
            Self::DaemonExited { .. }
            | Self::BootTimeout { .. }
            | Self::RecoveryFailed { .. }
            | Self::Unreachable { .. } => ErrorCode::InvalidState,
            Self::Io { .. } | Self::Internal(_) | Self::Remote(_) => ErrorCode::InternalError,
        };
        CommandError::new(code, self.to_string())
            .with_hint(self.hint())
            .to_body()
    }
}

impl std::fmt::Display for SupervisorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidSessionId { session_id } => {
                write!(f, "invalid session id {session_id:?}")
            }
            Self::Io { context, source } => write!(f, "{context}: {source}"),
            Self::Remote(body) => write!(f, "[{:?}] {}", body.code, body.message),
            Self::DaemonNotFound { searched } => write!(
                f,
                "could not locate the ba-daemon executable (searched: {})",
                if searched.is_empty() {
                    "nothing".to_string()
                } else {
                    searched.join(", ")
                }
            ),
            Self::DaemonExited { pid, log_tail } => write!(
                f,
                "ba-daemon exited before becoming ready (pid {}){}",
                pid.map(|p| p.to_string())
                    .unwrap_or_else(|| "unknown".into()),
                tail_suffix(log_tail)
            ),
            Self::BootTimeout { seconds, log_tail } => write!(
                f,
                "ba-daemon did not become ready within {seconds:.1}s{}",
                tail_suffix(log_tail)
            ),
            Self::NotRegistered { session_id } => {
                write!(f, "session {session_id:?} was not registered after start")
            }
            Self::RecoveryFailed { command, original } => write!(
                f,
                "daemon crashed again while recovering command {command:?} (original: {original})"
            ),
            Self::Unreachable {
                session_id,
                pid,
                reason,
            } => write!(
                f,
                "session {session_id:?} is running (pid {}) but unreachable: {reason}",
                pid.map(|p| p.to_string())
                    .unwrap_or_else(|| "unknown".into()),
            ),
            Self::InvalidArgument(msg) => f.write_str(msg),
            Self::Internal(msg) => f.write_str(msg),
        }
    }
}

fn tail_suffix(log_tail: &str) -> String {
    if log_tail.trim().is_empty() {
        String::new()
    } else {
        format!("; log tail: {log_tail}")
    }
}

impl std::error::Error for SupervisorError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

impl From<ErrorBody> for SupervisorError {
    fn from(body: ErrorBody) -> Self {
        Self::Remote(body)
    }
}
