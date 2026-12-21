//! Sanitized, structured diagnostics for a failed local render child.
//!
//! The local launcher owns the raw child status and stderr tail. Only this
//! closed vocabulary may cross the worker/home trust boundary, so a remote
//! worker can never inject arbitrary text, secrets or host paths into broker
//! status, receipts or CLI errors.

use crate::wire::Reason;
use std::fmt::Write as _;

/// Maximum retained stderr lines in one diagnostic.
pub const MAX_STDERR_LINES: usize = 4;
/// Maximum retained tokens in one stderr line.
pub const MAX_STDERR_TOKENS_PER_LINE: usize = 16;
/// Maximum raw bytes inspected from the end of a stderr tail.
const MAX_STDERR_INPUT_BYTES: usize = 4 * 1024;

// One-based, append-only wire dictionary. Unknown words cannot carry
// arbitrary worker text, even if a peer fabricates a diagnostic packet.
const WORDS: &[&str] = &[
    "CUDA",
    "OptiX",
    "HIP",
    "oneAPI",
    "Metal",
    "Cycles",
    "Blender",
    "GPU",
    "error",
    "warning",
    "fatal",
    "failed",
    "failure",
    "out",
    "of",
    "memory",
    "out of memory",
    "device",
    "lost",
    "driver",
    "kernel",
    "shader",
    "texture",
    "timeout",
    "aborted",
    "assertion",
    "exception",
    "traceback",
    "invalid",
    "denied",
    "permission",
    "access",
    "unable",
    "cannot",
    "not",
    "found",
    "missing",
    "file",
    "scene",
    "render",
    "frame",
    "sample",
    "compile",
    "load",
    "open",
    "save",
    "read",
    "write",
    "crash",
    "signal",
    "terminated",
    "exited",
    "segmentation fault",
    "illegal",
    "launch",
    "no",
    "available",
    "unsupported",
    "initialization",
    "backend",
    "[path]",
    "[redacted]",
];
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RenderStderrToken(u8);
impl RenderStderrToken {
    pub fn code(self) -> u8 {
        self.0
    }
    pub fn from_code(code: u8) -> Option<Self> {
        (code != 0 && usize::from(code) <= WORDS.len()).then_some(Self(code))
    }
    fn label(self) -> &'static str {
        WORDS[usize::from(self.0) - 1]
    }
    fn parse(word: &str) -> Self {
        if word.contains(['/', '\\']) {
            return Self(61);
        }
        WORDS
            .iter()
            .position(|entry| entry.eq_ignore_ascii_case(word))
            .map_or(Self(62), |i| Self((i + 1) as u8))
    }
}

/// Structured termination status plus bounded, strictly redacted stderr tail.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct RenderChildDiagnostic {
    exit_code: Option<u32>,
    signal: Option<u8>,
    stderr_lines: Vec<Vec<RenderStderrToken>>,
}

impl RenderChildDiagnostic {
    /// Build a sanitized diagnostic from a local child status and raw tail.
    ///
    /// Only the last few lines and a closed token vocabulary are retained.
    /// Paths, network locations, credentials and unknown words never survive
    /// as text; invalid and control bytes are discarded. A valid signal takes
    /// precedence over an exit code, and negative/oversized statuses collapse
    /// to an abnormal termination.
    pub fn new(exit_code: Option<i32>, signal: Option<i32>, stderr_tail: impl AsRef<[u8]>) -> Self {
        let signal = signal
            .and_then(|value| u8::try_from(value).ok())
            .filter(|value| (1..=127).contains(value));
        let exit_code = if signal.is_some() {
            None
        } else {
            exit_code.map(|code| code as u32)
        };
        let stderr_lines = sanitize_stderr_tail(stderr_tail.as_ref());
        Self {
            exit_code,
            signal,
            stderr_lines,
        }
    }

    /// True when no termination detail or stderr token was captured.
    pub fn is_empty(&self) -> bool {
        self.exit_code.is_none() && self.signal.is_none() && self.stderr_lines.is_empty()
    }

    /// Bounded process exit code, when the child exited normally.
    pub fn exit_code(&self) -> Option<u32> {
        self.exit_code
    }

    /// Bounded terminating signal number, when available.
    pub fn signal(&self) -> Option<u8> {
        self.signal
    }

    /// Bounded sanitized stderr lines.
    pub fn stderr_lines(&self) -> &[Vec<RenderStderrToken>] {
        &self.stderr_lines
    }

    /// Safe deterministic one-line summary for ineligibility.detail and logs.
    pub fn detail(&self) -> String {
        let mut out = String::new();
        match (self.exit_code, self.signal) {
            (_, Some(signal)) => match signal_name(signal) {
                Some(name) => {
                    let _ = write!(out, "render child killed by signal {signal} ({name})");
                }
                None => {
                    let _ = write!(out, "render child killed by signal {signal}");
                }
            },
            (Some(code), None) => {
                let _ = write!(
                    out,
                    "render child exited with status {code} ({})",
                    exit_label(code)
                );
            }
            (None, None) => out.push_str("render child status unavailable"),
        }
        if !self.stderr_lines.is_empty() {
            out.push_str("; stderr tail: ");
            for (line_index, line) in self.stderr_lines.iter().enumerate() {
                if line_index > 0 {
                    out.push_str(" | ");
                }
                for (token_index, token) in line.iter().enumerate() {
                    if token_index > 0 {
                        out.push(' ');
                    }
                    out.push_str(token.label());
                }
            }
        }
        out
    }

    pub(crate) fn is_valid(&self) -> bool {
        valid_parts(self.exit_code, self.signal, &self.stderr_lines)
    }

    pub(crate) fn parts(&self) -> (Option<u32>, Option<u8>, &[Vec<RenderStderrToken>]) {
        (self.exit_code, self.signal, &self.stderr_lines)
    }

    pub(crate) fn from_wire(
        exit_code: Option<u32>,
        signal: Option<u8>,
        stderr_lines: Vec<Vec<RenderStderrToken>>,
    ) -> Option<Self> {
        valid_parts(exit_code, signal, &stderr_lines).then_some(Self {
            exit_code,
            signal,
            stderr_lines,
        })
    }
}

impl std::fmt::Display for RenderChildDiagnostic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.detail())
    }
}

fn valid_parts(
    exit_code: Option<u32>,
    signal: Option<u8>,
    stderr_lines: &[Vec<RenderStderrToken>],
) -> bool {
    if exit_code.is_some() && signal.is_some() {
        return false;
    }
    if let Some(signal) = signal
        && !(1..=127).contains(&signal)
    {
        return false;
    }
    if stderr_lines.len() > MAX_STDERR_LINES {
        return false;
    }
    stderr_lines
        .iter()
        .all(|line| !line.is_empty() && line.len() <= MAX_STDERR_TOKENS_PER_LINE)
}

fn exit_label(code: u32) -> &'static str {
    u8::try_from(code)
        .ok()
        .and_then(Reason::from_code)
        .and_then(Reason::render_failure)
        .map_or("failed", |(name, _)| name)
}

#[cfg(unix)]
fn signal_name(signal: u8) -> Option<&'static str> {
    let signal = i32::from(signal);
    match signal {
        libc::SIGILL => Some("SIGILL"),
        libc::SIGABRT => Some("SIGABRT"),
        libc::SIGBUS => Some("SIGBUS"),
        libc::SIGFPE => Some("SIGFPE"),
        libc::SIGKILL => Some("SIGKILL"),
        libc::SIGSEGV => Some("SIGSEGV"),
        libc::SIGPIPE => Some("SIGPIPE"),
        libc::SIGTERM => Some("SIGTERM"),
        libc::SIGXCPU => Some("SIGXCPU"),
        libc::SIGXFSZ => Some("SIGXFSZ"),
        libc::SIGSYS => Some("SIGSYS"),
        _ => None,
    }
}

#[cfg(not(unix))]
fn signal_name(_signal: u8) -> Option<&'static str> {
    None
}

fn sanitize_stderr_tail(raw: &[u8]) -> Vec<Vec<RenderStderrToken>> {
    let bytes = &raw[raw.len().saturating_sub(MAX_STDERR_INPUT_BYTES)..];
    let text = String::from_utf8_lossy(bytes);
    let mut lines = text
        .lines()
        .rev()
        .filter(|l| !l.trim().is_empty())
        .take(MAX_STDERR_LINES)
        .map(|line| {
            let mut tokens = Vec::new();
            for word in line
                .split_whitespace()
                .flat_map(|s| s.split('_'))
                .filter(|s| !s.is_empty())
            {
                let token =
                    RenderStderrToken::parse(word.trim_matches(|c: char| ":,;()[]".contains(c)));
                if token.0 != 62 || tokens.last() != Some(&token) {
                    tokens.push(token);
                }
                if tokens.len() == MAX_STDERR_TOKENS_PER_LINE {
                    break;
                }
            }
            tokens
        })
        .filter(|v| !v.is_empty())
        .collect::<Vec<_>>();
    lines.reverse();
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagnostic_keeps_signal_and_sanitizes_tail() {
        let raw = b"CUDA error: out of memory at /asset/hidden/film/private.blend opaque-value\nunrecognized-content\nOPTIX_ERROR_LAUNCH_FAILED\nunknownword opaque-shh";
        let diagnostic = RenderChildDiagnostic::new(None, Some(11), raw);
        assert_eq!(diagnostic.signal(), Some(11));
        assert_eq!(diagnostic.exit_code(), None);
        assert!(!diagnostic.is_empty());
        let detail = diagnostic.detail();
        assert!(detail.contains("signal 11"), "{detail}");
        assert!(detail.contains("CUDA error out of memory"), "{detail}");
        assert!(detail.contains("OptiX error launch failed"), "{detail}");
        for forbidden in [
            "hidden",
            "private.blend",
            "opaque-value",
            "unrecognized-content",
            "unknownword",
            "shh",
            "/asset/",
        ] {
            assert!(!detail.contains(forbidden), "leaked {forbidden}: {detail}");
        }
        // The closed vocabulary keeps scratch details out of the wire body.
        let encoded: Vec<u8> = diagnostic
            .stderr_lines()
            .iter()
            .flatten()
            .map(|token| token.code())
            .collect();
        assert!(
            encoded
                .iter()
                .all(|&code| RenderStderrToken::from_code(code).is_some())
        );
    }

    #[test]
    fn diagnostic_is_bounded_by_lines_tokens_and_input() {
        let mut raw = Vec::new();
        for index in 0..20 {
            raw.extend_from_slice(
                format!("line {index} cuda error {}\n", "x".repeat(200)).as_bytes(),
            );
        }
        let diagnostic = RenderChildDiagnostic::new(Some(1), None, raw);
        assert_eq!(diagnostic.exit_code(), Some(1));
        assert_eq!(diagnostic.stderr_lines().len(), MAX_STDERR_LINES);
        assert!(
            diagnostic
                .stderr_lines()
                .iter()
                .all(|line| !line.is_empty() && line.len() <= MAX_STDERR_TOKENS_PER_LINE)
        );
        assert!(
            diagnostic.detail().len() <= 1024,
            "{}",
            diagnostic.detail().len()
        );

        let long = "a".repeat(100_000);
        let another = RenderChildDiagnostic::new(None, Some(128), long.as_bytes());
        assert_eq!(another.signal(), None);
        assert!(!another.is_empty());
        assert_eq!(
            another.detail(),
            "render child status unavailable; stderr tail: [redacted]"
        );
    }

    #[test]
    fn diagnostic_status_labels_and_wire_validation() {
        let empty = RenderChildDiagnostic::new(None, None, b"");
        assert!(empty.is_empty());
        assert_eq!(empty.detail(), "render child status unavailable");

        let exit = RenderChildDiagnostic::new(Some(88), None, b"");
        assert_eq!(exit.exit_code(), Some(88));
        assert_eq!(
            exit.detail(),
            "render child exited with status 88 (cycles_kernel_failed)"
        );

        let signal = RenderChildDiagnostic::new(Some(1), Some(11), b"");
        assert_eq!(signal.exit_code(), None);
        assert_eq!(signal.signal(), Some(11));
        #[cfg(unix)]
        assert_eq!(
            signal.detail(),
            "render child killed by signal 11 (SIGSEGV)"
        );

        assert!(RenderChildDiagnostic::from_wire(None, Some(11), vec![]).is_some());
        assert!(RenderChildDiagnostic::from_wire(Some(1), Some(11), vec![]).is_none());
        assert!(RenderChildDiagnostic::from_wire(None, Some(0), vec![]).is_none());
        assert!(RenderChildDiagnostic::from_wire(None, Some(128), vec![]).is_none());
        assert!(RenderChildDiagnostic::from_wire(Some(1), None, vec![vec![]]).is_none());
        assert!(
            RenderChildDiagnostic::from_wire(
                Some(1),
                None,
                vec![vec![RenderStderrToken(9); MAX_STDERR_TOKENS_PER_LINE + 1]]
            )
            .is_none()
        );
        assert!(
            RenderChildDiagnostic::from_wire(
                Some(1),
                None,
                vec![vec![RenderStderrToken(9)]; MAX_STDERR_LINES + 1]
            )
            .is_none()
        );
    }
}
