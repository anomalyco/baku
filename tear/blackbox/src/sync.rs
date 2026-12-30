//! Readiness synchronization helpers bounded by explicit deadlines.

use anyhow::{Result, bail};
use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

/// Poll `cond` until it returns `true` or `timeout` elapses.
pub fn wait_until<F>(timeout: Duration, poll: Duration, desc: &str, mut cond: F) -> Result<()>
where
    F: FnMut() -> bool,
{
    let deadline = Instant::now() + timeout;
    let step = poll.max(Duration::from_millis(2));
    loop {
        if cond() {
            return Ok(());
        }
        let now = Instant::now();
        if now >= deadline {
            bail!("timed out after {timeout:?} waiting for {desc}");
        }
        std::thread::sleep(step.min(deadline - now));
    }
}

/// Poll `cond` until it returns `Some(T)` or `timeout` elapses.
pub fn wait_until_some<T, F>(
    timeout: Duration,
    poll: Duration,
    desc: &str,
    mut cond: F,
) -> Result<T>
where
    F: FnMut() -> Option<T>,
{
    let deadline = Instant::now() + timeout;
    let step = poll.max(Duration::from_millis(2));
    loop {
        if let Some(val) = cond() {
            return Ok(val);
        }
        let now = Instant::now();
        if now >= deadline {
            bail!("timed out after {timeout:?} waiting for {desc}");
        }
        std::thread::sleep(step.min(deadline - now));
    }
}

/// Wait until `path` exists as a regular file with `len > 0`.
pub fn wait_file_nonempty(path: &Path, timeout: Duration) -> Result<u64> {
    let desc = format!("non-empty file {}", path.display());
    wait_until_some(timeout, Duration::from_millis(10), &desc, || {
        fs::metadata(path)
            .ok()
            .filter(|m| m.is_file() && m.len() > 0)
            .map(|m| m.len())
    })
}

/// Wait until `path` no longer exists (including dangling symlinks/sockets).
pub fn wait_path_gone(path: &Path, timeout: Duration) -> Result<()> {
    let desc = format!("removal of {}", path.display());
    wait_until(timeout, Duration::from_millis(10), &desc, || {
        fs::symlink_metadata(path).is_err()
    })
}

/// Wait until a Unix domain socket at `path` exists and accepts a connection.
#[cfg(unix)]
pub fn wait_socket(path: &Path, timeout: Duration) -> Result<()> {
    let desc = format!("listening socket {}", path.display());
    wait_until(timeout, Duration::from_millis(10), &desc, || {
        std::os::unix::net::UnixStream::connect(path).is_ok()
    })
}
