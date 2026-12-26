//! Structured diagnostics for a failed local render child.
//!
//! Preserves the child's termination status and full, unredacted, untruncated
//! multi-line stderr (including paths, error messages and stack traces).

use crate::wire::Reason;
use std::fmt::Write as _;

/// Structured termination status plus full, unredacted stderr output.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct RenderChildDiagnostic {
    exit_code: Option<u32>,
    signal: Option<u8>,
    stderr: String,
}

impl RenderChildDiagnostic {
    /// Build a diagnostic from a local child status and raw stderr bytes.
    ///
    /// Preserves the complete UTF-8 stderr text verbatim (including newlines,
    /// tabs, indentation, paths, URLs and stack traces). Only non-whitespace
    /// control characters (such as NUL or terminal escape bytes) are stripped.
    /// A valid signal takes precedence over an exit code.
    pub fn new(exit_code: Option<i32>, signal: Option<i32>, stderr_tail: impl AsRef<[u8]>) -> Self {
        let signal = signal
            .and_then(|value| u8::try_from(value).ok())
            .filter(|value| (1..=127).contains(value));
        let exit_code = if signal.is_some() {
            None
        } else {
            exit_code.map(|code| code as u32)
        };
        let stderr = normalize_stderr(stderr_tail.as_ref());
        Self {
            exit_code,
            signal,
            stderr,
        }
    }

    /// True when no termination detail or stderr text was captured.
    pub fn is_empty(&self) -> bool {
        self.exit_code.is_none() && self.signal.is_none() && self.stderr.is_empty()
    }

    /// Process exit code, when the child exited normally.
    pub fn exit_code(&self) -> Option<u32> {
        self.exit_code
    }

    /// Terminating signal number, when available.
    pub fn signal(&self) -> Option<u8> {
        self.signal
    }

    /// Full captured stderr text.
    pub fn stderr(&self) -> &str {
        &self.stderr
    }

    /// Full diagnostic summary (including multi-line stderr and stack traces)
    /// for `ineligibility.detail` and logs.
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
        if !self.stderr.is_empty() {
            if self.stderr.contains('\n') {
                out.push_str("; stderr tail:\n");
            } else {
                out.push_str("; stderr tail: ");
            }
            out.push_str(&self.stderr);
        }
        out
    }

    pub(crate) fn is_valid(&self) -> bool {
        valid_parts(self.exit_code, self.signal)
    }

    pub(crate) fn parts(&self) -> (Option<u32>, Option<u8>, &str) {
        (self.exit_code, self.signal, &self.stderr)
    }

    pub(crate) fn from_wire(
        exit_code: Option<u32>,
        signal: Option<u8>,
        stderr: String,
    ) -> Option<Self> {
        valid_parts(exit_code, signal).then_some(Self {
            exit_code,
            signal,
            stderr,
        })
    }
}

impl std::fmt::Display for RenderChildDiagnostic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.detail())
    }
}

fn valid_parts(exit_code: Option<u32>, signal: Option<u8>) -> bool {
    if exit_code.is_some() && signal.is_some() {
        return false;
    }
    if let Some(signal) = signal
        && !(1..=127).contains(&signal)
    {
        return false;
    }
    true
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

fn normalize_stderr(raw: &[u8]) -> String {
    let text = String::from_utf8_lossy(raw);
    let cleaned: String = text
        .chars()
        .filter(|&c| c == '\n' || c == '\t' || !c.is_control())
        .collect();
    cleaned
        .trim_start_matches('\n')
        .trim_end_matches(['\n', ' ', '\t'])
        .to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagnostic_preserves_full_multiline_stderr_paths_and_backtrace() {
        let raw = concat!(
            "ba-daemon: Cycles failed to render the requested frame\n",
            "\n",
            "Caused by:\n",
            "    0: farm render failed: CUDA error: out of memory at /in/scene.blend (OPTIX_ERROR_LAUNCH_FAILED)\n",
            "    1: Permission denied (os error 13) opening /jobs/tmp/ba-cycles-worker-42/arena.bin\n",
            "\n",
            "Stack backtrace:\n",
            "   0: ba_daemon::farm::child::serve\n",
            "             at crates/ba-daemon/src/farm/child.rs:585:10\n",
            "   1: std::rt::lang_start_internal\n",
        );
        let diagnostic = RenderChildDiagnostic::new(None, Some(11), raw.as_bytes());
        assert_eq!(diagnostic.signal(), Some(11));
        assert_eq!(diagnostic.exit_code(), None);
        assert!(!diagnostic.is_empty());
        assert_eq!(diagnostic.stderr(), raw.trim_end_matches('\n'));
        let detail = diagnostic.detail();
        assert!(detail.contains("signal 11"), "{detail}");
        assert!(detail.contains(raw.trim_end_matches('\n')), "{detail}");
        assert!(!detail.contains("[redacted]"), "{detail}");
        assert!(!detail.contains("[path]"), "{detail}");
    }

    #[test]
    fn diagnostic_does_not_truncate_large_stderr() {
        let mut raw = String::new();
        for index in 0..200 {
            raw.push_str(&format!("line {index}: cuda error {}\n", "x".repeat(200)));
        }
        let diagnostic = RenderChildDiagnostic::new(Some(89), None, raw.as_bytes());
        assert_eq!(diagnostic.exit_code(), Some(89));
        assert_eq!(diagnostic.stderr(), raw.trim_end_matches('\n'));
        assert!(diagnostic.detail().contains("line 0: cuda error"));
        assert!(diagnostic.detail().contains("line 199: cuda error"));

        let long = "a".repeat(100_000);
        let another = RenderChildDiagnostic::new(None, Some(128), long.as_bytes());
        assert_eq!(another.signal(), None);
        assert!(!another.is_empty());
        assert_eq!(another.stderr().len(), 100_000);
        assert_eq!(
            another.detail(),
            format!("render child status unavailable; stderr tail: {long}")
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

        assert!(RenderChildDiagnostic::from_wire(None, Some(11), String::new()).is_some());
        assert!(RenderChildDiagnostic::from_wire(Some(1), Some(11), String::new()).is_none());
        assert!(RenderChildDiagnostic::from_wire(None, Some(0), String::new()).is_none());
        assert!(RenderChildDiagnostic::from_wire(None, Some(128), String::new()).is_none());
        assert!(
            RenderChildDiagnostic::from_wire(Some(89), None, "full\n\ttrace".into()).is_some()
        );
    }
}
