//! Pure-OS lock, socket-path, process-liveness, GPU-slot, and watchdog helpers.
//!
//! Implements the documented on-disk `flock(2)` conventions without importing
//! any internal Baku crate. Cleanup functions ONLY ever signal PIDs holding a
//! lock file inside the caller's own isolated runtime directory (verified via
//! `flock` + JSON holder record or `/proc/locks` device/inode match).

use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::os::fd::AsRawFd;
#[cfg(target_os = "linux")]
use std::os::unix::fs::MetadataExt;
#[cfg(unix)]
use std::os::unix::process::CommandExt;

/// Unix socket path cutoff used by Baku's session naming contract.
pub const MAX_SOCKET_PATH_BYTES: usize = 100;

/// FNV-1a 64-bit hash (matches Baku's socket-path and `BAMESH01` checksums).
#[must_use]
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    fnv1a64_update(0xcbf2_9ce4_8422_2325, bytes)
}

/// Continue an FNV-1a 64-bit hash over `bytes`.
#[must_use]
pub fn fnv1a64_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Session socket path: `<root>/sockets/<id>.sock`, or `<root>/s/<fnv64>.sock`
/// when the plain path exceeds [`MAX_SOCKET_PATH_BYTES`].
#[must_use]
pub fn socket_path_for(root: &Path, session_id: &str) -> PathBuf {
    let candidate = root.join("sockets").join(format!("{session_id}.sock"));
    if candidate.as_os_str().as_encoded_bytes().len() <= MAX_SOCKET_PATH_BYTES {
        return candidate;
    }
    let mut key = Vec::new();
    key.extend_from_slice(root.as_os_str().as_encoded_bytes());
    key.push(0);
    key.extend_from_slice(session_id.as_bytes());
    root.join("s").join(format!("{:016x}.sock", fnv1a64(&key)))
}

/// Session life-lock path: `<root>/sessions/<id>.lock`.
#[must_use]
pub fn life_lock_path(root: &Path, session_id: &str) -> PathBuf {
    root.join("sessions").join(format!("{session_id}.lock"))
}

/// Session record path: `<root>/sessions/<id>.json`.
#[must_use]
pub fn session_record_path(root: &Path, session_id: &str) -> PathBuf {
    root.join("sessions").join(format!("{session_id}.json"))
}

/// Effective UID on Unix (0 elsewhere).
#[must_use]
pub fn effective_uid() -> u32 {
    #[cfg(unix)]
    {
        // SAFETY: geteuid(2) takes no arguments and cannot fail.
        unsafe { libc::geteuid() }
    }
    #[cfg(not(unix))]
    {
        0
    }
}

/// `true` if `pid` currently exists and is not a zombie.
#[must_use]
pub fn process_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(stat) = fs::read_to_string(format!("/proc/{pid}/stat"))
            && let Some(after) = stat.rsplit_once(')').map(|(_, r)| r.trim_start())
            && after.starts_with('Z')
        {
            return false;
        }
    }
    #[cfg(target_os = "macos")]
    {
        let Ok(raw) = i32::try_from(pid) else {
            return false;
        };
        // SAFETY: `proc_bsdinfo` is a plain C struct valid when zero-initialized.
        let mut info: libc::proc_bsdinfo = unsafe { std::mem::zeroed() };
        let expected = std::mem::size_of::<libc::proc_bsdinfo>() as libc::c_int;
        // SAFETY: queries BSD process info for `raw` into a writable buffer of `expected` bytes.
        let got = unsafe {
            libc::proc_pidinfo(
                raw,
                libc::PROC_PIDTBSDINFO,
                0,
                (&raw mut info).cast::<libc::c_void>(),
                expected,
            )
        };
        if got <= 0 {
            // On macOS, proc_pidinfo(PROC_PIDTBSDINFO) returns 0 with ESRCH for
            // both exited and zombie processes, and EPERM for other-UID processes.
            return std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM);
        }
        if got == expected && info.pbi_status == libc::SZOMB {
            return false;
        }
    }
    #[cfg(unix)]
    {
        let Ok(raw) = i32::try_from(pid) else {
            return false;
        };
        // SAFETY: kill(pid, 0) checks existence without delivering a signal.
        let rc = unsafe { libc::kill(raw, 0) };
        rc == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
    }
    #[cfg(not(unix))]
    {
        let _ = pid;
        false
    }
}

/// Send a Unix signal to an exact PID. Returns `true` if delivered.
#[cfg(unix)]
pub fn send_signal(pid: u32, sig: i32) -> bool {
    let Ok(raw) = i32::try_from(pid) else {
        return false;
    };
    if raw <= 1 || pid == std::process::id() {
        return false;
    }
    // SAFETY: sends `sig` to a single positive PID (> 1, never self).
    unsafe { libc::kill(raw, sig) == 0 }
}

/// Try to acquire a non-blocking exclusive `flock` on `file`.
#[cfg(unix)]
pub fn try_flock_exclusive(file: &File) -> bool {
    // SAFETY: valid open fd owned by `file`.
    unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) == 0 }
}

/// Acquire a blocking exclusive `flock` on `file`.
#[cfg(unix)]
pub fn flock_exclusive(file: &File) -> std::io::Result<()> {
    loop {
        // SAFETY: valid open fd owned by `file`.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) } == 0 {
            return Ok(());
        }
        let err = std::io::Error::last_os_error();
        if err.kind() != std::io::ErrorKind::Interrupted {
            return Err(err);
        }
    }
}

/// Acquire a non-blocking shared `flock` on `file`.
#[cfg(unix)]
pub fn try_flock_shared(file: &File) -> bool {
    // SAFETY: valid open fd owned by `file`.
    unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_SH | libc::LOCK_NB) == 0 }
}

/// `true` if another open file description currently holds an `flock` on `path`.
#[must_use]
pub fn is_flock_held(path: &Path) -> bool {
    let Ok(file) = OpenOptions::new().read(true).open(path) else {
        return false;
    };
    #[cfg(unix)]
    {
        if try_flock_exclusive(&file) {
            // SAFETY: release the probe lock immediately.
            unsafe {
                libc::flock(file.as_raw_fd(), libc::LOCK_UN);
            }
            false
        } else {
            let errno = std::io::Error::last_os_error().raw_os_error();
            errno == Some(libc::EWOULDBLOCK) || errno == Some(libc::EAGAIN)
        }
    }
    #[cfg(not(unix))]
    {
        matches!(file.try_lock(), Err(fs::TryLockError::WouldBlock))
    }
}

/// Parse a PID from a lock file body (`{"pid": 123, ...}` or plain decimal).
fn parse_pid_from_file(path: &Path) -> Option<u32> {
    let text = fs::read_to_string(path).ok()?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed) {
        return v.get("pid").and_then(|p| p.as_u64()).and_then(|p| u32::try_from(p).ok());
    }
    trimmed.parse::<u32>().ok()
}

/// Find PIDs holding an advisory lock on `path` via `/proc/locks` (Linux).
#[cfg(target_os = "linux")]
fn proc_locks_pids(path: &Path) -> Vec<u32> {
    let Ok(meta) = fs::metadata(path) else {
        return Vec::new();
    };
    let dev = meta.dev();
    // SAFETY: pure bit-extraction helpers on dev_t.
    let maj = libc::major(dev);
    let min = libc::minor(dev);
    let ino = meta.ino();
    let Ok(locks) = fs::read_to_string("/proc/locks") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in locks.lines() {
        let cols: Vec<&str> = line.split_whitespace().collect();
        // Format: `1: FLOCK ADVISORY WRITE <pid> <maj_hex>:<min_hex>:<ino_dec> 0 EOF`
        // (or `1: -> FLOCK ...` for blocked waiters, which we skip).
        if cols.len() < 6 || cols[1] == "->" {
            continue;
        }
        let Ok(pid) = cols[4].parse::<u32>() else {
            continue;
        };
        let mut parts = cols[5].split(':');
        let (Some(pmaj), Some(pmin), Some(pino)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        if u32::from_str_radix(pmaj, 16).ok() == Some(maj)
            && u32::from_str_radix(pmin, 16).ok() == Some(min)
            && pino.parse::<u64>().ok() == Some(ino)
            && pid != std::process::id()
        {
            out.push(pid);
        }
    }
    out
}

/// Verify on Linux that `pid` actually has `path` (by dev+ino) open in `/proc/<pid>/fd`
/// so a stale/reused PID from a lock file is never signalled.
#[cfg(target_os = "linux")]
fn pid_owns_inode(pid: u32, path: &Path) -> bool {
    let Ok(target) = fs::metadata(path) else {
        return false;
    };
    let Ok(entries) = fs::read_dir(format!("/proc/{pid}/fd")) else {
        return false;
    };
    for entry in entries.flatten() {
        if let Ok(m) = fs::metadata(entry.path())
            && m.dev() == target.dev()
            && m.ino() == target.ino()
        {
            return true;
        }
    }
    false
}

/// Find same-UID PIDs holding `path` open on macOS via `lsof` (needed for
/// zero-byte `flock(2)` files such as `broker.lock`, which have no PID body).
#[cfg(target_os = "macos")]
fn macos_open_file_pids(path: &Path) -> Vec<u32> {
    let target = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let lsof = if Path::new("/usr/sbin/lsof").is_file() {
        "/usr/sbin/lsof"
    } else {
        "lsof"
    };
    let uid = effective_uid().to_string();
    let Ok(out) = Command::new(lsof)
        .args(["-nP", "-a", "-u", &uid, "-t", "--"])
        .arg(&target)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
    else {
        return Vec::new();
    };
    let me = std::process::id();
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|line| line.trim().parse::<u32>().ok())
        .filter(|&pid| pid > 1 && pid != me)
        .collect()
}

/// Return all live PIDs currently holding a lock on `path` (excluding self).
#[must_use]
pub fn lock_holder_pids(path: &Path) -> Vec<u32> {
    if !is_flock_held(path) {
        return Vec::new();
    }
    #[cfg(target_os = "macos")]
    let macos_open = macos_open_file_pids(path);
    let mut pids = BTreeSet::new();
    if let Some(pid) = parse_pid_from_file(path)
        && pid != std::process::id()
        && process_alive(pid)
    {
        #[cfg(target_os = "linux")]
        let verified = pid_owns_inode(pid, path);
        #[cfg(target_os = "macos")]
        let verified = macos_open.contains(&pid);
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        let verified = true;
        if verified {
            pids.insert(pid);
        }
    }
    #[cfg(target_os = "linux")]
    {
        for pid in proc_locks_pids(path) {
            if process_alive(pid) {
                pids.insert(pid);
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        if is_flock_held(path) {
            for pid in macos_open {
                if process_alive(pid) {
                    pids.insert(pid);
                }
            }
        }
    }
    pids.into_iter().collect()
}

/// Return the single holder PID of a session life-lock, if held.
#[must_use]
pub fn lock_holder_pid(path: &Path) -> Option<u32> {
    lock_holder_pids(path).into_iter().next()
}

/// Send `sig` to every verified holder of `path`. Returns the PIDs signalled.
#[cfg(unix)]
pub fn signal_lock_holders(path: &Path, sig: i32) -> Vec<u32> {
    let mut sent = Vec::new();
    for pid in lock_holder_pids(path) {
        if send_signal(pid, sig) {
            sent.push(pid);
        }
    }
    sent
}

/// Wait until `path` is no longer `flock`-held, up to `timeout`.
pub fn wait_lock_gone(path: &Path, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        if !is_flock_held(path) {
            return true;
        }
        let now = Instant::now();
        if now >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(10).min(deadline - now));
    }
}

/// Collect all `*.lock` files belonging to sessions or farm brokers under `runtime_root`.
fn runtime_lock_files(runtime_root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for sub in ["sessions", "farm"] {
        let dir = runtime_root.join(sub);
        if let Ok(entries) = fs::read_dir(dir) {
            for e in entries.flatten() {
                let p = e.path();
                if p.extension().and_then(|s| s.to_str()) == Some("lock") {
                    out.push(p);
                }
            }
        }
    }
    out
}

/// Find any live same-UID process whose `BAKU_RUNTIME_DIR` equals `runtime_root`
/// (catches orphaned render-worker/render-child subprocesses after a broker kill,
/// while strictly never matching any other runtime root or the user's live daemons).
#[must_use]
#[cfg(target_os = "linux")]
pub fn pids_with_runtime_env(runtime_root: &Path) -> Vec<u32> {
    if runtime_root.as_os_str().is_empty() {
        return Vec::new();
    }
    let Ok(canon) = fs::canonicalize(runtime_root) else {
        return Vec::new();
    };
    let needle = format!("BAKU_RUNTIME_DIR={}", canon.display());
    let raw_needle = format!("BAKU_RUNTIME_DIR={}", runtime_root.display());
    let needle_bytes = needle.as_bytes();
    let raw_bytes = raw_needle.as_bytes();
    let me = std::process::id();
    let my_uid = effective_uid();
    let Ok(proc_dir) = fs::read_dir("/proc") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in proc_dir.flatten() {
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        let Ok(pid) = name.parse::<u32>() else {
            continue;
        };
        if pid <= 1 || pid == me {
            continue;
        }
        let Ok(meta) = fs::metadata(entry.path()) else {
            continue;
        };
        if meta.uid() != my_uid {
            continue;
        }
        let Ok(env_bytes) = fs::read(entry.path().join("environ")) else {
            continue;
        };
        if env_bytes
            .split(|&b| b == 0)
            .any(|kv| kv == needle_bytes || kv == raw_bytes)
            && process_alive(pid)
        {
            out.push(pid);
        }
    }
    out
}

/// Check whether `pid`'s NUL-delimited `KERN_PROCARGS2` environment contains an
/// exact entry matching `needle` or `raw_needle`.
#[cfg(target_os = "macos")]
fn macos_pid_has_env(pid: i32, buf: &mut [u8], needle: &[u8], raw_needle: &[u8]) -> bool {
    let mut mib = [libc::CTL_KERN, libc::KERN_PROCARGS2, pid];
    let mut size = buf.len();
    // SAFETY: valid 3-element MIB and writable byte buffer of `size` bytes.
    let rc = unsafe {
        libc::sysctl(
            mib.as_mut_ptr(),
            3,
            buf.as_mut_ptr().cast::<libc::c_void>(),
            &raw mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || size < std::mem::size_of::<libc::c_int>() {
        return false;
    }
    let data = &buf[..size.min(buf.len())];
    let argc = i32::from_ne_bytes([data[0], data[1], data[2], data[3]]);
    if argc < 0 {
        return false;
    }
    let mut pos = 4;
    // Skip exec_path and its trailing NUL padding.
    while pos < data.len() && data[pos] != 0 {
        pos += 1;
    }
    while pos < data.len() && data[pos] == 0 {
        pos += 1;
    }
    // Skip `argc` NUL-terminated argv strings.
    let mut skipped = 0i32;
    while pos < data.len() && skipped < argc {
        if data[pos] == 0 {
            skipped += 1;
        }
        pos += 1;
    }
    if skipped < argc || pos >= data.len() {
        return false;
    }
    // Inspect exact NUL-terminated `KEY=VALUE` envp entries.
    for entry in data[pos..].split(|&b| b == 0) {
        if entry.is_empty() {
            continue;
        }
        if entry == needle || entry == raw_needle {
            return true;
        }
    }
    false
}

/// Find any live same-UID process whose `BAKU_RUNTIME_DIR` equals `runtime_root`
/// (macOS `proc_listpids(PROC_UID_ONLY)` + `KERN_PROCARGS2` counterpart to Linux `/proc`).
#[must_use]
#[cfg(target_os = "macos")]
pub fn pids_with_runtime_env(runtime_root: &Path) -> Vec<u32> {
    if runtime_root.as_os_str().is_empty() {
        return Vec::new();
    }
    let Ok(canon) = fs::canonicalize(runtime_root) else {
        return Vec::new();
    };
    let needle = format!("BAKU_RUNTIME_DIR={}", canon.display());
    let raw_needle = format!("BAKU_RUNTIME_DIR={}", runtime_root.display());
    let my_uid = effective_uid();
    let mut argmax_mib = [libc::CTL_KERN, libc::KERN_ARGMAX];
    let mut argmax: libc::c_int = 0;
    let mut argmax_len = std::mem::size_of::<libc::c_int>();
    // SAFETY: queries integer `KERN_ARGMAX` into a valid `c_int`.
    let argmax_rc = unsafe {
        libc::sysctl(
            argmax_mib.as_mut_ptr(),
            2,
            (&raw mut argmax).cast::<libc::c_void>(),
            &raw mut argmax_len,
            std::ptr::null_mut(),
            0,
        )
    };
    let argmax = if argmax_rc == 0 && argmax > 0 {
        (argmax as usize).min(4 * 1024 * 1024)
    } else {
        1024 * 1024
    };

    // `PROC_UID_ONLY` from macOS `<sys/proc_info.h>`.
    const PROC_UID_ONLY: u32 = 4;
    // SAFETY: passing null buffer returns required byte size for `PROC_UID_ONLY`.
    let need_bytes =
        unsafe { libc::proc_listpids(PROC_UID_ONLY, my_uid, std::ptr::null_mut(), 0) };
    if need_bytes <= 0 {
        return Vec::new();
    }
    let cap = (need_bytes as usize / std::mem::size_of::<libc::pid_t>()) + 64;
    let mut pids = vec![0 as libc::pid_t; cap];
    let buf_bytes = (cap * std::mem::size_of::<libc::pid_t>()) as libc::c_int;
    // SAFETY: writable buffer of `buf_bytes` bytes for `proc_listpids`.
    let got_bytes = unsafe {
        libc::proc_listpids(
            PROC_UID_ONLY,
            my_uid,
            pids.as_mut_ptr().cast::<libc::c_void>(),
            buf_bytes,
        )
    };
    if got_bytes <= 0 {
        return Vec::new();
    }
    let count = (got_bytes as usize / std::mem::size_of::<libc::pid_t>()).min(pids.len());
    let me = std::process::id();
    let mut arg_buf = vec![0u8; argmax];
    let mut out = Vec::new();
    for &raw_pid in &pids[..count] {
        if raw_pid <= 1 {
            continue;
        }
        let Ok(pid) = u32::try_from(raw_pid) else {
            continue;
        };
        if pid == me || !process_alive(pid) {
            continue;
        }
        if macos_pid_has_env(raw_pid, &mut arg_buf, needle.as_bytes(), raw_needle.as_bytes()) {
            out.push(pid);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Fallback when neither Linux `/proc` nor macOS `sysctl` is available.
#[must_use]
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub fn pids_with_runtime_env(_runtime_root: &Path) -> Vec<u32> {
    Vec::new()
}

/// Terminate every daemon/broker/child belonging strictly to `runtime_root`.
pub fn kill_pids_for_runtime(runtime_root: &Path) {
    #[cfg(unix)]
    {
        if !runtime_root.is_dir() {
            return;
        }
        let locks = runtime_lock_files(runtime_root);
        let mut signalled = BTreeSet::new();
        for lock in &locks {
            for pid in signal_lock_holders(lock, libc::SIGTERM) {
                // Wake any SIGSTOP-frozen broker so it can act on SIGTERM.
                let _ = send_signal(pid, libc::SIGCONT);
                signalled.insert(pid);
            }
        }
        if !signalled.is_empty() {
            let deadline = Instant::now() + Duration::from_millis(400);
            while Instant::now() < deadline && locks.iter().any(|l| is_flock_held(l)) {
                std::thread::sleep(Duration::from_millis(10));
            }
            for lock in &locks {
                let _ = signal_lock_holders(lock, libc::SIGKILL);
            }
            for lock in &locks {
                let _ = wait_lock_gone(lock, Duration::from_secs(2));
            }
        }
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            let leftovers = pids_with_runtime_env(runtime_root);
            for &pid in &leftovers {
                let _ = send_signal(pid, libc::SIGKILL);
            }
            if !leftovers.is_empty() {
                let deadline = Instant::now() + Duration::from_secs(2);
                while Instant::now() < deadline && leftovers.iter().any(|&p| process_alive(p)) {
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = runtime_root;
    }
}

/// External-process GPU slot holder implementing Baku's documented `flock(2)`
/// ticket-queue protocol (`<prefix>-queue/{seq,admit.lock,*.ticket}` and
/// `<prefix>-<n>.lock`) with zero internal crate imports.
pub struct GpuSlotGuard {
    _slot_file: File,
    pub path: PathBuf,
}

/// Acquire one GPU slot under `prefix` (checking `1..=slots`).
#[cfg(unix)]
pub fn acquire_gpu_slot(prefix: &Path, slots: usize) -> std::io::Result<GpuSlotGuard> {
    let slots = slots.max(1);
    let prefix_str = prefix.to_string_lossy();
    let queue_dir = PathBuf::from(format!("{prefix_str}-queue"));
    fs::create_dir_all(&queue_dir)?;

    // (1)-(2) Increment sequence number under seq lock.
    let seq_path = queue_dir.join("seq");
    let mut seq_file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&seq_path)?;
    flock_exclusive(&seq_file)?;
    let mut text = String::new();
    seq_file.read_to_string(&mut text)?;
    let seq = text.trim().parse::<u64>().unwrap_or(0).saturating_add(1);
    seq_file.set_len(0)?;
    seq_file.seek(SeekFrom::Start(0))?;
    write!(seq_file, "{seq}")?;
    drop(seq_file);

    // (3) Create and lock our ticket under admit.lock, then rename into place.
    let admit_path = queue_dir.join("admit.lock");
    let admit_file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&admit_path)?;
    flock_exclusive(&admit_file)?;
    let tmp_name = format!(".new-{}-{seq}", std::process::id());
    let ticket_name = format!("100-{seq:020}.ticket");
    let tmp_path = queue_dir.join(&tmp_name);
    let ticket_path = queue_dir.join(&ticket_name);
    let ticket_file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&tmp_path)?;
    flock_exclusive(&ticket_file)?;
    fs::rename(&tmp_path, &ticket_path)?;
    // SAFETY: release admit lock before polling loop.
    unsafe {
        libc::flock(admit_file.as_raw_fd(), libc::LOCK_UN);
    }

    // (4) Poll under admit.lock until ahead < free_slots.
    loop {
        flock_exclusive(&admit_file)?;
        let mut names = Vec::new();
        if let Ok(entries) = fs::read_dir(&queue_dir) {
            for e in entries.flatten() {
                let n = e.file_name().to_string_lossy().into_owned();
                if n.ends_with(".ticket") || n.starts_with(".new-") {
                    names.push(n);
                }
            }
        }
        names.sort();
        let mut ahead = 0usize;
        for n in &names {
            if n == &ticket_name {
                continue;
            }
            let p = queue_dir.join(n);
            if let Ok(f) = OpenOptions::new().read(true).write(true).open(&p) {
                if try_flock_exclusive(&f) {
                    let _ = fs::remove_file(&p);
                } else if n.as_str() < ticket_name.as_str() {
                    ahead += 1;
                }
            }
        }

        let mut free: Vec<(PathBuf, File)> = Vec::new();
        for n in 1..=slots {
            let sp = PathBuf::from(format!("{prefix_str}-{n}.lock"));
            if let Ok(f) = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(&sp)
                && try_flock_exclusive(&f)
            {
                free.push((sp, f));
            }
        }

        if !free.is_empty() && (ahead == 0 || ahead < free.len()) {
            let (path, mut chosen) = free.remove(0);
            drop(free);
            let _ = chosen.set_len(0);
            let _ = chosen.seek(SeekFrom::Start(0));
            let _ = write!(
                chosen,
                "{{\"pid\":{},\"holder\":\"ba-tear-bb-gpu\"}}",
                std::process::id()
            );
            let _ = fs::remove_file(&ticket_path);
            drop(ticket_file);
            drop(admit_file);
            return Ok(GpuSlotGuard {
                _slot_file: chosen,
                path,
            });
        }
        drop(free);
        // SAFETY: unlock admit.lock while waiting.
        unsafe {
            libc::flock(admit_file.as_raw_fd(), libc::LOCK_UN);
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Run `command` while holding one machine-wide GPU slot, giving child trials
/// their own private `BA_TEAR_GPU_SLOT_PREFIX`.
pub fn hold_gpu_slot(command: &[String]) -> i32 {
    let Some((program, args)) = command.split_first() else {
        eprintln!("usage: ba-tear-bb --hold-gpu-slot <command> [args...]");
        return 2;
    };
    let prefix = std::env::var_os("BAKU_GPU_SLOT_PREFIX")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let rt = std::env::var_os("BAKU_RUNTIME_DIR")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
                .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".baku")))
                .unwrap_or_else(std::env::temp_dir);
            rt.join("gpu-slot")
        });
    let slots = std::env::var("BAKU_GPU_SLOTS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(1);
    let tmp_base = std::env::var_os("BA_TEAR_TMPDIR")
        .or_else(|| std::env::var_os("TMPDIR"))
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let run_dir = tmp_base.join(format!("ba-tear-bb-gpu-{}", std::process::id()));
    if let Err(e) = fs::create_dir_all(&run_dir) {
        eprintln!("ba-tear-bb: {}: {e}", run_dir.display());
        return 1;
    }

    let started = Instant::now();
    #[cfg(unix)]
    let guard = if slots == 0 {
        None
    } else {
        match acquire_gpu_slot(&prefix, slots) {
            Ok(g) => Some(g),
            Err(e) => {
                eprintln!("ba-tear-bb: acquire GPU slot {}: {e}", prefix.display());
                let _ = fs::remove_dir_all(&run_dir);
                return 1;
            }
        }
    };
    #[cfg(not(unix))]
    let guard: Option<GpuSlotGuard> = None;

    eprintln!(
        "ba-tear-bb: holding GPU slot {} after {:.2}s",
        guard
            .as_ref()
            .map_or_else(|| "none".into(), |g| g.path.display().to_string()),
        started.elapsed().as_secs_f64()
    );

    let status = Command::new(program)
        .args(args)
        .env("BA_TEAR_GPU_SLOT_PREFIX", run_dir.join("gpu-slot"))
        .status();
    drop(guard);
    let _ = fs::remove_dir_all(&run_dir);
    match status {
        Ok(st) => st.code().unwrap_or(1),
        Err(e) => {
            eprintln!("ba-tear-bb: {program}: {e}");
            127
        }
    }
}

/// Directory storing locked sandbox-marker files so the watchdog can reap any
/// sandbox left behind if `tear` SIGKILLs the host process group.
#[must_use]
pub fn watchdog_registry_dir() -> PathBuf {
    let base = std::env::var_os("BA_TEAR_TMPDIR")
        .or_else(|| std::env::var_os("TMPDIR"))
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    base.join(format!(".babb-reg-{}", effective_uid()))
}

/// Held marker file recording a live sandbox's `runtime_root` and `root`.
/// Released automatically by the kernel if the owning process is SIGKILLed.
pub struct TrialGuard {
    marker_path: PathBuf,
    _file: File,
}

impl TrialGuard {
    pub fn register(id: &str, runtime_root: &Path, root: &Path) -> Option<Self> {
        let dir = watchdog_registry_dir();
        fs::create_dir_all(&dir).ok()?;
        let marker_path = dir.join(format!("{id}.guard"));
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&marker_path)
            .ok()?;
        #[cfg(unix)]
        if !try_flock_exclusive(&file) {
            return None;
        }
        let _ = writeln!(file, "{}", runtime_root.display());
        let _ = writeln!(file, "{}", root.display());
        let _ = file.flush();
        Some(Self {
            marker_path,
            _file: file,
        })
    }
}

impl Drop for TrialGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.marker_path);
    }
}

/// Sweep any orphaned sandboxes whose `.guard` file is no longer locked.
pub fn sweep_orphaned_trials() {
    let dir = watchdog_registry_dir();
    let Ok(entries) = fs::read_dir(&dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("guard") {
            continue;
        }
        let Ok(mut file) = OpenOptions::new().read(true).write(true).open(&path) else {
            continue;
        };
        #[cfg(unix)]
        if !try_flock_exclusive(&file) {
            continue;
        }
        let mut text = String::new();
        if file.read_to_string(&mut text).is_ok() {
            let mut lines = text.lines();
            if let Some(rt) = lines.next().filter(|s| !s.is_empty()) {
                let rt_path = PathBuf::from(rt);
                kill_pids_for_runtime(&rt_path);
                if !crate::env::keep_tmp() {
                    let _ = fs::remove_dir_all(&rt_path);
                }
            }
            if let Some(root) = lines.next().filter(|s| !s.is_empty())
                && !crate::env::keep_tmp()
            {
                let _ = fs::remove_dir_all(root);
            }
        }
        let _ = fs::remove_file(&path);
    }
}

static WATCHDOG: OnceLock<std::io::PipeWriter> = OnceLock::new();

/// Spawn a detached watchdog that sweeps orphaned sandboxes if this host dies.
pub fn start_trial_watchdog() {
    let Ok((reader, writer)) = std::io::pipe() else {
        return;
    };
    let Ok(exe) = std::env::current_exe() else {
        return;
    };
    let mut cmd = Command::new(exe);
    cmd.arg("--trial-watchdog")
        .stdin(reader)
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(unix)]
    cmd.process_group(0);
    if cmd.spawn().is_ok() {
        let _ = WATCHDOG.set(writer);
    }
}

/// Entry point for `ba-tear-bb --trial-watchdog`.
pub fn run_trial_watchdog() {
    let _ = std::io::copy(&mut std::io::stdin(), &mut std::io::sink());
    sweep_orphaned_trials();
}
