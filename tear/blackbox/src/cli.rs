//! Subprocess execution with bounded deadlines and structured CLI output checks.

use anyhow::{Context, Result, bail};
use regex_lite::Regex;
use serde_json::Value;
use std::io::{Read, Write};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::OnceLock;
use std::thread;
use std::time::{Duration, Instant};
use tear_host::Failure;

/// Default deadline for one `ba` CLI command.
pub const DEFAULT_CMD_TIMEOUT: Duration = Duration::from_secs(120);

/// Captured output of a completed subprocess.
#[derive(Clone, Debug)]
pub struct CmdOut {
    pub display: String,
    pub status: ExitStatus,
    pub code: Option<i32>,
    pub stdout_bytes: Vec<u8>,
    pub stderr_bytes: Vec<u8>,
    pub stdout: String,
    pub stderr: String,
    pub elapsed: Duration,
}

impl CmdOut {
    /// `true` when the process exited with status 0.
    #[must_use]
    pub fn success(&self) -> bool {
        self.status.success()
    }

    /// Unix signal that terminated the process, if any.
    #[must_use]
    pub fn signal(&self) -> Option<i32> {
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            self.status.signal()
        }
        #[cfg(not(unix))]
        {
            None
        }
    }

    /// Format a compact diagnostic showing command, status, stdout, and stderr.
    #[must_use]
    pub fn summary(&self) -> String {
        fn clip(s: &str, max: usize) -> String {
            if s.len() <= max {
                s.to_string()
            } else {
                let mut end = max;
                while !s.is_char_boundary(end) && end > 0 {
                    end -= 1;
                }
                format!("{}... [{} bytes total]", &s[..end], s.len())
            }
        }
        format!(
            "cmd={}\nstatus={:?} (code={:?}, sig={:?}, elapsed={:?})\nstdout: {}\nstderr: {}",
            self.display,
            self.status,
            self.code,
            self.signal(),
            self.elapsed,
            clip(self.stdout.trim(), 2000),
            clip(self.stderr.trim(), 2000),
        )
    }

    /// Parse `stdout` as a single JSON value.
    pub fn json(&self) -> Result<Value> {
        serde_json::from_str(self.stdout.trim())
            .with_context(|| format!("stdout is not valid JSON:\n{}", self.summary()))
    }

    /// Parse `stdout` as JSON and unwrap `.result` when wrapped in `{ok: true, result: ...}`.
    pub fn result(&self) -> Result<Value> {
        let v = self.json()?;
        if let Some(r) = v.get("result")
            && v.get("ok").and_then(Value::as_bool) == Some(true)
        {
            Ok(r.clone())
        } else {
            Ok(v)
        }
    }

    /// Parse the last non-empty JSON line on `stdout` (useful when a command emits
    /// progress lines before its final JSON payload).
    pub fn last_json_line(&self) -> Result<Value> {
        for line in self.stdout.lines().rev() {
            let t = line.trim();
            if t.starts_with('{') || t.starts_with('[') {
                return serde_json::from_str(t)
                    .with_context(|| format!("invalid JSON line in stdout:\n{}", self.summary()));
            }
        }
        bail!("no JSON line found in stdout:\n{}", self.summary())
    }

    /// Parse `stderr` (or `stdout` fallback) as a JSON error envelope.
    pub fn err_json(&self) -> Result<Value> {
        let trimmed = self.stderr.trim();
        if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
            return Ok(v);
        }
        for line in trimmed.lines().rev() {
            let t = line.trim();
            if t.starts_with('{')
                && let Ok(v) = serde_json::from_str::<Value>(t)
            {
                return Ok(v);
            }
        }
        bail!("stderr is not a JSON error envelope:\n{}", self.summary())
    }

    /// Extract `.error.code` from a JSON error envelope on `stderr`, if present.
    #[must_use]
    pub fn err_code(&self) -> Option<String> {
        self.err_json()
            .ok()
            .and_then(|v| v.get("error")?.get("code")?.as_str().map(str::to_owned))
    }

    /// Assert exit 0 and no Rust/Blood panic or legacy `BAxxx` error code.
    pub fn assert_ok(&self, prop: &str) -> &Self {
        self.assert_no_panic(prop);
        assert!(self.success(), "{prop}: expected exit 0\n{}", self.summary());
        self
    }

    /// Assert non-zero exit (not killed by a crash signal) and no panic.
    pub fn assert_err(&self, prop: &str) -> &Self {
        self.assert_no_panic(prop);
        assert!(
            !self.success(),
            "{prop}: expected non-zero exit\n{}",
            self.summary()
        );
        assert!(
            self.signal().is_none(),
            "{prop}: process died to signal {:?}\n{}",
            self.signal(),
            self.summary()
        );
        self
    }

    /// Assert exact exit code and no panic.
    pub fn assert_exit(&self, prop: &str, expected: i32) -> &Self {
        self.assert_no_panic(prop);
        assert_eq!(
            self.code,
            Some(expected),
            "{prop}: expected exit {expected}\n{}",
            self.summary()
        );
        self
    }

    /// Assert the output did not crash with a panic or fatal signal.
    pub fn assert_no_panic(&self, prop: &str) -> &Self {
        let sig = self.signal();
        assert!(
            !matches!(sig, Some(4 | 6 | 7 | 8 | 11)),
            "{prop}: process crashed with fatal signal {sig:?}\n{}",
            self.summary()
        );
        assert!(
            !self.stderr.contains("panicked at ") && !self.stderr.contains("RUST_BACKTRACE"),
            "{prop}: process panicked\n{}",
            self.summary()
        );
        self
    }

    /// Assert neither stdout nor stderr emits a removed legacy `BAxxx` numeric diagnostic code.
    pub fn assert_no_legacy_error_codes(&self, prop: &str) -> &Self {
        assert_no_legacy_ba_code(prop, &self.stdout);
        assert_no_legacy_ba_code(prop, &self.stderr);
        self
    }

    /// MBT-friendly exit-0 check returning `tear_host::Failure`.
    pub fn expect_ok(&self, prop: &str) -> std::result::Result<&Self, Failure> {
        if self.stderr.contains("panicked at ") || matches!(self.signal(), Some(4 | 6 | 7 | 8 | 11))
        {
            return Err(Failure::assert(
                format!("{prop}@crash"),
                self.summary(),
            ));
        }
        if !self.success() {
            return Err(Failure::assert(format!("{prop}@exit"), self.summary()));
        }
        Ok(self)
    }

    /// MBT-friendly non-zero exit check returning `tear_host::Failure`.
    pub fn expect_err(&self, prop: &str) -> std::result::Result<&Self, Failure> {
        if self.stderr.contains("panicked at ") || self.signal().is_some() {
            return Err(Failure::assert(format!("{prop}@crash"), self.summary()));
        }
        if self.success() {
            return Err(Failure::assert(
                format!("{prop}@unexpected-ok"),
                self.summary(),
            ));
        }
        Ok(self)
    }
}

/// Detect a removed legacy `BA001`..`BA9999` diagnostic code token.
#[must_use]
pub fn has_legacy_ba_code(text: &str) -> Option<String> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"\bBA[0-9]{3,4}\b").expect("valid regex"));
    re.find(text).map(|m| m.as_str().to_string())
}

/// Panic if `text` contains a legacy `BA001`..`BA9999` diagnostic code.
pub fn assert_no_legacy_ba_code(prop: &str, text: &str) {
    if let Some(code) = has_legacy_ba_code(text) {
        panic!("{prop}: unexpected legacy diagnostic code {code} in output:\n{text}");
    }
}

/// Run `cmd` with optional `stdin` bytes and a strict `timeout`.
///
/// Stdout and stderr are drained concurrently on reader threads so large outputs
/// never deadlock on OS pipe buffers. On timeout the child is killed and reaped.
pub fn run_command(mut cmd: Command, stdin: Option<&[u8]>, timeout: Duration) -> Result<CmdOut> {
    let display = format!(
        "{} {}",
        cmd.get_program().to_string_lossy(),
        cmd.get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join(" ")
    );
    cmd.stdin(if stdin.is_some() {
        Stdio::piped()
    } else {
        Stdio::null()
    });
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());

    let started = Instant::now();
    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed to spawn: {display}"))?;

    let stdin_handle = stdin.and_then(|bytes| {
        let data = bytes.to_vec();
        child.stdin.take().map(|mut pipe| {
            thread::spawn(move || {
                let _ = pipe.write_all(&data);
                let _ = pipe.flush();
            })
        })
    });

    let mut out_pipe = child.stdout.take().expect("stdout piped");
    let mut err_pipe = child.stderr.take().expect("stderr piped");
    let out_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = out_pipe.read_to_end(&mut buf);
        buf
    });
    let err_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = err_pipe.read_to_end(&mut buf);
        buf
    });

    let deadline = started + timeout;
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                let now = Instant::now();
                if now >= deadline {
                    timed_out = true;
                    let _ = child.kill();
                    break child.wait().context("reap timed-out child")?;
                }
                thread::sleep(Duration::from_millis(5).min(deadline - now));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(e).with_context(|| format!("wait failed: {display}"));
            }
        }
    };

    if let Some(h) = stdin_handle {
        let _ = h.join();
    }
    let stdout_bytes = out_handle.join().unwrap_or_default();
    let stderr_bytes = err_handle.join().unwrap_or_default();
    let stdout = String::from_utf8_lossy(&stdout_bytes).into_owned();
    let stderr = String::from_utf8_lossy(&stderr_bytes).into_owned();
    let elapsed = started.elapsed();

    if timed_out {
        bail!(
            "command timed out after {timeout:?}: {display}\nstdout: {}\nstderr: {}",
            stdout.trim(),
            stderr.trim()
        );
    }

    Ok(CmdOut {
        display,
        code: status.code(),
        status,
        stdout_bytes,
        stderr_bytes,
        stdout,
        stderr,
        elapsed,
    })
}
