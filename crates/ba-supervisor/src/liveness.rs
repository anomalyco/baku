//! Session liveness from kernel-held ownership, the one way ba decides whether a daemon runs.
//!
//! A daemon holds an exclusive lock on its session's lock file (`<runtime>/sessions/<id>.lock`)
//! for its whole life. **Alive** means a lock is held on the file currently at that path; **gone**
//! means none is. The kernel releases the lock when the holder exits, however it exits (a crash or
//! a kill included). No PID is guessed at: the PID the holder writes into the file is read only
//! while the lock is held, and is signalled only through [`signal`].
//!
//! - Unix: `flock(2)` on the whole file. flock rather than fcntl: fcntl locks belong to the
//!   process (closing any descriptor of the file drops them, and a process cannot probe its own
//!   lock), flock locks to the open file description, with the same semantics on Linux and macOS.
//! - Windows: an exclusive `LockFileEx` byte-range lock on one byte 1 GiB into the file, which the
//!   system releases when the holder's handle closes (a crash or `TerminateProcess` included).
//!   The lock sits past the holder record, not on it: Windows byte-range locks are mandatory, so
//!   locking the record would hide the PID and process creation time from the probes that read
//!   them. [`signal`] opens that PID, checks it is the process the record names (creation time, so
//!   a reused PID is never hit), and terminates it.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[cfg(unix)]
mod unix;
#[cfg(unix)]
pub use unix::{
    LifeLock, OwnedDir, close_in_forked_children, dir_owned, forget_in_forked_children, locked_at,
    probe, remove_unowned_dir, signal,
};

#[cfg(windows)]
mod windows;
#[cfg(windows)]
pub use windows::{
    LifeLock, OwnedDir, dir_owned, link_count, locked_at, probe, remove_unowned_dir, signal,
};
#[cfg(windows)]
pub(crate) use windows::{cpu_time, lock_range, unlock_range};

/// How often [`wait_gone`] looks again.
const POLL: Duration = Duration::from_millis(10);

/// The signal [`signal`] sends first: SIGTERM on Unix, `TerminateProcess` on Windows.
#[cfg(unix)]
pub const TERM: i32 = libc::SIGTERM;
/// The signal that always ends the holder: SIGKILL on Unix, `TerminateProcess` on Windows.
#[cfg(unix)]
pub const KILL: i32 = libc::SIGKILL;
/// Windows has no signals: the first and the forced ending are both `TerminateProcess` (graceful
/// shutdown is `session.shutdown` on the socket, which the caller asks for before signalling).
#[cfg(windows)]
pub const TERM: i32 = 15;
#[cfg(windows)]
pub const KILL: i32 = 9;

/// The lock file of a session's daemon.
/// Where daemons and their renderers write logs: `<runtime>/logs`.
pub fn logs_dir(runtime_root: &Path) -> PathBuf {
    runtime_root.join("logs")
}

/// Whether `pid` names a live process. On Linux a zombie (`Z`) is not alive.
#[cfg(unix)]
pub fn pid_is_alive(pid: u32) -> bool {
    if pid == 0 || pid > i32::MAX as u32 {
        return false;
    }
    // SAFETY: kill(pid, 0) only checks permission and existence; no signal is sent.
    let result = unsafe { libc::kill(pid as libc::pid_t, 0) };
    if result != 0 {
        let error = std::io::Error::last_os_error();
        if error.raw_os_error() != Some(libc::EPERM) {
            return false;
        }
    }
    #[cfg(target_os = "linux")]
    {
        match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
            Ok(stat) => {
                // `pid (comm) state ...`; comm may contain spaces or parentheses, so split at
                // the last ')'. A zombie has exited and only its parent's wait keeps the pid.
                if let Some((_, rest)) = stat.rsplit_once(')')
                    && rest.trim_start().starts_with('Z')
                {
                    return false;
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                // Gone, unless this host has no procfs mounted at all.
                if Path::new("/proc/self/stat").exists() {
                    return false;
                }
            }
            Err(_) => {}
        }
    }
    true
}

/// Whether `pid` names a live process.
#[cfg(windows)]
pub fn pid_is_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    use windows_sys::Win32::Foundation::{
        CloseHandle, ERROR_ACCESS_DENIED, GetLastError, STILL_ACTIVE,
    };
    use windows_sys::Win32::System::Threading::{
        GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
    };
    // SAFETY: OpenProcess opens a query handle to the pid and returns null on failure.
    let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if handle.is_null() {
        // SAFETY: GetLastError reads this thread's last error.
        return unsafe { GetLastError() } == ERROR_ACCESS_DENIED;
    }
    let mut code: u32 = 0;
    // SAFETY: handle is valid and code is a writable u32 for the call.
    let ok = unsafe { GetExitCodeProcess(handle, &mut code) } != 0;
    // SAFETY: handle was opened above and is closed once here.
    unsafe { CloseHandle(handle) };
    ok && code == STILL_ACTIVE as u32
}

/// Remove `<session>-<pid>` scratch directories left behind by dead processes.
///
/// Never touches this process's own scratch, a directory whose pid is alive, a session whose
/// life lock is held by a different pid, or a directory still owned by a live process
/// ([remove_unowned_dir] takes the owner lock before deleting).
pub fn prune_stale_scratch_dirs(runtime_root: &Path) {
    let scratch = ba_protocol::platform::scratch_dir_in(runtime_root);
    let Ok(entries) = std::fs::read_dir(&scratch) else {
        return;
    };
    let me = std::process::id();
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if !file_type.is_dir() {
            continue;
        }
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        let Some((session, pid_text)) = name.rsplit_once('-') else {
            continue;
        };
        if session.is_empty()
            || pid_text.is_empty()
            || !pid_text.bytes().all(|b| b.is_ascii_digit())
            || crate::paths::validate_session_id(session).is_err()
        {
            continue;
        }
        let Ok(pid) = pid_text.parse::<u32>() else {
            continue;
        };
        if pid == 0 || pid == me || pid_is_alive(pid) {
            continue;
        }
        if let Liveness::Alive(Some(holder)) = probe(&life_lock_path(runtime_root, session))
            && holder.pid != pid
        {
            continue;
        }
        // A crashed daemon's record stays until its supervisor recovers the session from the
        // newest snapshot in this directory. Leave that directory for cleanup_files.
        if runtime_root
            .join("sessions")
            .join(format!("{session}.json"))
            .is_file()
        {
            continue;
        }
        remove_unowned_dir(&entry.path());
    }
}

pub fn life_lock_path(runtime_root: &Path, session_id: &str) -> PathBuf {
    runtime_root
        .join("sessions")
        .join(format!("{session_id}.lock"))
}

/// What the holder wrote into its lock file after locking it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Holder {
    pub pid: u32,
    pub started_at: f64,
    /// Windows: the process's creation time (FILETIME ticks), so a reused PID is never signalled.
    /// Unix: `None`, because a pidfd identifies the process without a guess.
    pub process_created_at: Option<u64>,
}

/// A session's daemon as its lock file says.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Liveness {
    /// Nobody holds a lock on the file at the path (or there is no file).
    Gone,
    /// Someone holds it; `None` while the holder has not written its record yet.
    Alive(Option<Holder>),
}

impl Liveness {
    pub fn is_alive(&self) -> bool {
        matches!(self, Self::Alive(_))
    }

    pub fn pid(&self) -> Option<u32> {
        match self {
            Self::Alive(Some(holder)) => Some(holder.pid),
            _ => None,
        }
    }
}

/// What [`signal`] did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Signalled {
    /// Nobody holds the lock: nothing was signalled.
    Gone,
    /// The holder has not written its pid yet, or changed while we looked: nothing was signalled.
    Unknown,
    /// The holder got the signal.
    Sent(Holder),
}

/// Wait until the lock at `path` is released, up to `deadline`. True when it was.
pub fn wait_gone(path: &Path, deadline: Instant) -> bool {
    loop {
        if !probe(path).is_alive() {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(POLL);
    }
}

/// The holder record in a lock file, from its JSON text.
pub(crate) fn parse_holder(text: &str) -> Option<Holder> {
    let value: serde_json::Value = serde_json::from_str(text).ok()?;
    Some(Holder {
        pid: u32::try_from(value.get("pid")?.as_u64()?).ok()?,
        started_at: value.get("started_at")?.as_f64()?,
        process_created_at: value.get("process_created_at").and_then(|v| v.as_u64()),
    })
}
