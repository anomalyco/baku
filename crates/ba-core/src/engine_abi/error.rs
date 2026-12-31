//! Stable error codes and agent-friendly error payloads.
//!
//! Every error crossing the wire carries a code, a human-readable message and
//! (unless the caller supplied a more specific one) a default fix hint telling
//! the agent what to try next.

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use serde::de::value::MapAccessDeserializer;
use serde::de::{MapAccess, Visitor};
use std::fmt;
use std::marker::PhantomData;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ErrorCode {
    AuthError,
    ParseError,
    UnknownCommand,
    ValidationError,
    NotFound,
    InvalidState,
    DriverUnsafe,
    BlenderError,
    JobCancelled,
    SessionStopping,
    SessionCapacity,
    Timeout,
    ScriptError,
    InternalError,
}

/// CLI exit statuses ([`ErrorCode::exit_code`]).
pub const EXIT_FAILURE: i32 = 1;
pub const EXIT_USAGE: i32 = 2;
pub const EXIT_NOT_FOUND: i32 = 3;
pub const EXIT_STATE: i32 = 5;
pub const EXIT_CHECK_FAILED: i32 = 6;

impl ErrorCode {
    /// Every code, in declaration order.
    pub const ALL: [ErrorCode; 14] = [
        Self::AuthError,
        Self::ParseError,
        Self::UnknownCommand,
        Self::ValidationError,
        Self::NotFound,
        Self::InvalidState,
        Self::DriverUnsafe,
        Self::BlenderError,
        Self::JobCancelled,
        Self::SessionStopping,
        Self::SessionCapacity,
        Self::Timeout,
        Self::ScriptError,
        Self::InternalError,
    ];

    /// Wire representation (matches the serde rename).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AuthError => "AUTH_ERROR",
            Self::ParseError => "PARSE_ERROR",
            Self::UnknownCommand => "UNKNOWN_COMMAND",
            Self::ValidationError => "VALIDATION_ERROR",
            Self::NotFound => "NOT_FOUND",
            Self::InvalidState => "INVALID_STATE",
            Self::DriverUnsafe => "DRIVER_UNSAFE",
            Self::BlenderError => "BLENDER_ERROR",
            Self::JobCancelled => "JOB_CANCELLED",
            Self::SessionStopping => "SESSION_STOPPING",
            Self::SessionCapacity => "SESSION_CAPACITY",
            Self::Timeout => "TIMEOUT",
            Self::ScriptError => "SCRIPT_ERROR",
            Self::InternalError => "INTERNAL_ERROR",
        }
    }

    /// A concise, actionable default hint for this error class.
    pub fn fix_hint(self) -> &'static str {
        match self {
            Self::AuthError => {
                "Set BAKU_TOKEN to the daemon token, or start a daemon without a token."
            }
            Self::ParseError => {
                "Send exactly one 4-byte big-endian length-prefixed UTF-8 JSON frame (at most 32 MiB)."
            }
            Self::UnknownCommand => {
                "Run 'ba commands' to list commands or 'ba search <term>' to find one by description."
            }
            Self::ValidationError => {
                "Run 'ba describe <command>' to inspect required fields, types and examples."
            }
            Self::NotFound => {
                "Check the name or path with 'ba scene.inspect' or 'ba session.info', then retry."
            }
            Self::InvalidState => {
                "Reset the session with 'ba session.reset' or satisfy the command's stated preconditions."
            }
            Self::DriverUnsafe => {
                "Rewrite the expression as a simple expression Blender's native evaluator \
                 accepts (numbers, driver variables, + - * /, and its functions such as sin, \
                 min, max); this build has no Python interpreter, so no option enables Python \
                 driver expressions."
            }
            Self::BlenderError => {
                "Inspect the daemon log and retry; simplify the scene if Blender reports a crash or OOM."
            }
            Self::JobCancelled => "Start a new job; a cancelled job cannot be resumed.",
            Self::SessionStopping => {
                "Send it again: ba and MCP do so themselves on a fresh daemon once the old one has exited."
            }
            Self::SessionCapacity => {
                "Finish a job or save and close a session you own before trying again."
            }
            Self::Timeout => {
                "Increase timeout_ms, or split the work into smaller frame ranges or batches."
            }
            Self::ScriptError => {
                "Correct the call named in the message and run again; a failed run leaves the scene as it was."
            }
            Self::InternalError => {
                "Retry once; if it persists, report the command name and daemon log excerpt."
            }
        }
    }

    /// The ba CLI's exit status for this code: 2 usage (bad parameters, unknown command,
    /// malformed request, token), 3 not found, 5 state (the scene or session doesn't allow it
    /// now, cancelled), 1 anything else. 0 is success and 6 a check that ran and failed (a
    /// result with ok: false, such as scene.validate with errors).
    pub fn exit_code(self) -> i32 {
        match self {
            Self::ParseError | Self::ValidationError | Self::UnknownCommand | Self::AuthError => {
                EXIT_USAGE
            }
            Self::NotFound => EXIT_NOT_FOUND,
            Self::InvalidState
            | Self::DriverUnsafe
            | Self::JobCancelled
            | Self::SessionStopping => EXIT_STATE,
            Self::SessionCapacity
            | Self::BlenderError
            | Self::Timeout
            | Self::ScriptError
            | Self::InternalError => EXIT_FAILURE,
        }
    }

    /// Whether retrying the same request may succeed without changing inputs.
    pub fn is_retryable(self) -> bool {
        matches!(
            self,
            Self::Timeout
                | Self::InternalError
                | Self::BlenderError
                | Self::SessionStopping
                | Self::SessionCapacity
        )
    }
}

impl std::fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ErrorBody {
    pub code: ErrorCode,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fix_hint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub details: Option<Value>,
}

/// Mirror of `ErrorBody` for field parsing; `Deserialize` only accepts a JSON
/// object, not serde's struct-from-array form.
#[derive(Deserialize)]
struct ErrorBodyRepr {
    code: ErrorCode,
    message: String,
    #[serde(default)]
    fix_hint: Option<String>,
    #[serde(default)]
    details: Option<Value>,
}

impl From<ErrorBodyRepr> for ErrorBody {
    fn from(repr: ErrorBodyRepr) -> Self {
        Self {
            code: repr.code,
            message: repr.message,
            fix_hint: repr.fix_hint,
            details: repr.details,
        }
    }
}

impl<'de> Deserialize<'de> for ErrorBody {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserialize_object::<D, Self, ErrorBodyRepr>(deserializer, "error body")
    }
}

impl ErrorBody {
    pub fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            fix_hint: None,
            details: None,
        }
    }

    pub fn with_hint(mut self, hint: impl Into<String>) -> Self {
        self.fix_hint = Some(hint.into());
        self
    }

    pub fn with_details(mut self, details: Value) -> Self {
        self.details = Some(details);
        self
    }

    /// The explicit hint if present, otherwise the code's default hint.
    pub fn effective_fix_hint(&self) -> &str {
        self.fix_hint
            .as_deref()
            .unwrap_or_else(|| self.code.fix_hint())
    }
}

#[derive(Debug, Clone, thiserror::Error)]
#[error("[{code:?}] {message}")]
pub struct CommandError {
    pub code: ErrorCode,
    pub message: String,
    pub fix_hint: Option<String>,
    pub details: Option<Value>,
}

impl CommandError {
    pub fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            fix_hint: None,
            details: None,
        }
    }

    pub fn with_hint(mut self, hint: impl Into<String>) -> Self {
        self.fix_hint = Some(hint.into());
        self
    }

    /// Alias for with_hint, named after the wire field.
    pub fn with_fix_hint(self, hint: impl Into<String>) -> Self {
        self.with_hint(hint)
    }

    pub fn with_details(mut self, details: Value) -> Self {
        self.details = Some(details);
        self
    }

    /// Convert to the wire body, filling in the code's default hint when the
    /// handler did not provide a more specific one.
    pub fn to_body(&self) -> ErrorBody {
        ErrorBody {
            code: self.code,
            message: self.message.clone(),
            fix_hint: Some(
                self.fix_hint
                    .clone()
                    .unwrap_or_else(|| self.code.fix_hint().to_string()),
            ),
            details: self.details.clone(),
        }
    }
}

pub(super) fn deserialize_object<'de, D, T, R>(
    deserializer: D,
    what: &'static str,
) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    R: Deserialize<'de> + Into<T>,
{
    struct ObjectVisitor<T, R> {
        what: &'static str,
        value: PhantomData<fn() -> (T, R)>,
    }

    impl<'de, T, R> Visitor<'de> for ObjectVisitor<T, R>
    where
        R: Deserialize<'de> + Into<T>,
    {
        type Value = T;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(formatter, "a JSON object ({})", self.what)
        }

        fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
            R::deserialize(MapAccessDeserializer::new(map)).map(Into::into)
        }
    }

    deserializer.deserialize_map(ObjectVisitor::<T, R> {
        what,
        value: PhantomData,
    })
}
