//! Minimal stateless OS and hardware helpers used by the engine handlers.
//!
//! Everything here is a pure boundary shim: path/atomic-file helpers, owner-locked scratch
//! directories, socket path rules, lock-file identity checks, VRAM/CPU/driver probes. All
//! control-plane policy (sessions, queues, parking, service) lives in Blood.

use ba_core::engine_abi::BaConfig;
use ba_core::engine_abi::platform;
use std::fmt;
use std::io;
use std::path::{Path, PathBuf};

/// Maximum session identifier length.
pub const SESSION_ID_MAX_LEN: usize = 64;

/// Keep the existing Unix cutoff: changing it changes the names of live session sockets.
pub const MAX_SOCKET_PATH_BYTES: usize = if cfg!(windows) { 107 } else { 100 };

/// Error from a session-id or socket-path check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OsError {
    message: String,
    hint: &'static str,
}

impl OsError {
    fn new(message: impl Into<String>, hint: &'static str) -> Self {
        Self {
            message: message.into(),
            hint,
        }
    }

    /// Short, actionable hint mirroring CommandError::fix_hint.
    pub fn hint(&self) -> &'static str {
        self.hint
    }
}

impl fmt::Display for OsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for OsError {}

pub mod durable {
    //! Small owner-only files published by the engine.
    use ba_core::engine_abi::platform::{OwnerOnly, replace_file};
    #[cfg(unix)]
    use std::fs::File;
    use std::fs::{self, OpenOptions};
    use std::io::{self, Write};
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    pub fn now_secs() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs()
    }

    #[cfg(unix)]
    pub fn sync_dir(dir: &Path) -> io::Result<()> {
        let file = File::open(dir)?;
        match file.sync_all() {
            // Some local filesystems do not implement fsync for directories.
            Err(e) if matches!(e.raw_os_error(), Some(libc::EINVAL | libc::ENOTSUP)) => Ok(()),
            result => result,
        }
    }

    /// Windows has no portable directory fsync; NTFS journals the rename itself.
    #[cfg(not(unix))]
    pub fn sync_dir(_dir: &Path) -> io::Result<()> {
        Ok(())
    }

    fn parent(path: &Path) -> &Path {
        path.parent()
            .filter(|d| !d.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
    }

    /// The caller establishes the parent directory and holds any serialization
    /// lock. Never truncate a file in place, or change a user's directory mode.
    pub fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
        publish(path, bytes)?;
        sync_dir(parent(path))
    }

    fn publish(path: &Path, bytes: &[u8]) -> io::Result<()> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = parent(path);
        let (tmp, mut file) = loop {
            let tmp = dir.join(format!(
                ".ba-write-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .owner_only()
                .open(&tmp)
            {
                Ok(f) => break (tmp, f),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        };
        let publish = file
            .write_all(bytes)
            .and_then(|()| file.sync_all())
            .and_then(|()| replace_file(&tmp, path));
        if let Err(error) = publish {
            if let Err(cleanup) = fs::remove_file(&tmp) {
                return Err(io::Error::new(
                    error.kind(),
                    format!("{error}; removing {}: {cleanup}", tmp.display()),
                ));
            }
            return Err(error);
        }
        Ok(())
    }
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn path_bytes_len(path: &Path) -> usize {
    path.as_os_str().as_encoded_bytes().len()
}

/// Resolve the runtime root: an explicit argument used exactly as given, else
/// the platform runtime directory.
pub fn resolve_runtime_root(explicit: Option<&Path>) -> PathBuf {
    if let Some(path) = explicit {
        return std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    }
    platform::runtime_dir()
}

/// Effective user id, used for per-user runtime and socket directories.
#[cfg(unix)]
pub fn effective_uid() -> u32 {
    // SAFETY: geteuid(2) takes no arguments and cannot fail.
    unsafe { libc::geteuid() }
}

#[cfg(not(unix))]
pub fn effective_uid() -> u32 {
    0
}

/// Validate a session identifier before it becomes a filename.
pub fn validate_session_id(session_id: &str) -> Result<(), OsError> {
    let valid_len = !session_id.is_empty() && session_id.len() <= SESSION_ID_MAX_LEN;
    let mut chars = session_id.chars();
    let valid_first = chars
        .next()
        .map(|c| c.is_ascii_alphanumeric())
        .unwrap_or(false);
    let valid_rest = session_id
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'));
    if valid_len && valid_first && valid_rest {
        Ok(())
    } else {
        Err(OsError::new(
            format!("invalid session id {session_id:?}"),
            "Use 1-64 characters from [A-Za-z0-9._-], starting with a letter or digit.",
        ))
    }
}

/// Default GPU slot lock prefix under the platform runtime directory.
pub fn default_gpu_slot_prefix() -> PathBuf {
    platform::runtime_dir().join("gpu-slot")
}

/// The GPU slot lock prefix config gives: config.gpu_slot_prefix (~ expanded), else
/// default_gpu_slot_prefix.
pub fn gpu_slot_prefix(config: &BaConfig) -> PathBuf {
    match &config.gpu_slot_prefix {
        Some(path) => platform::expand_home(&path.to_string_lossy()),
        None => platform::runtime_dir().join("gpu-slot"),
    }
}

/// The lock file of a session's daemon.
pub fn life_lock_path(runtime_root: &Path, session_id: &str) -> PathBuf {
    runtime_root
        .join("sessions")
        .join(format!("{session_id}.lock"))
}

/// Where daemons and their renderers write logs: <runtime>/logs.
pub fn logs_dir(runtime_root: &Path) -> PathBuf {
    runtime_root.join("logs")
}

/// The session's socket: <root>/sockets/<id>.sock, or <root>/s/<hash>.sock when
/// that exceeds the socket path limit.
pub fn socket_path_for(root: &Path, session_id: &str) -> PathBuf {
    let candidate = root.join("sockets").join(format!("{session_id}.sock"));
    if path_bytes_len(&candidate) <= MAX_SOCKET_PATH_BYTES {
        return candidate;
    }
    let mut key = Vec::new();
    key.extend_from_slice(root.as_os_str().as_encoded_bytes());
    key.push(0);
    key.extend_from_slice(session_id.as_bytes());
    root.join("s").join(format!("{:016x}.sock", fnv1a64(&key)))
}

/// Refuse a socket path the platform's transport cannot bind.
pub fn check_socket_path(path: &Path, runtime_root: &Path) -> Result<(), OsError> {
    #[cfg(windows)]
    {
        if path.to_str().is_none() {
            return Err(OsError::new(
                format!(
                    "the socket path {} is not valid UTF-8, which Windows AF_UNIX requires",
                    path.display()
                ),
                platform::RUNTIME_DIR_HINT,
            ));
        }
    }
    if path_bytes_len(path) > MAX_SOCKET_PATH_BYTES {
        return Err(OsError::new(
            platform::socket_path_too_long(path, MAX_SOCKET_PATH_BYTES, runtime_root),
            platform::RUNTIME_DIR_HINT,
        ));
    }
    Ok(())
}

/// A path as text to show and store: on Windows, without the \\?\ prefix
/// canonicalize adds, which is not a path users type or other tools accept.
pub fn display_path(path: &Path) -> String {
    let text = path.display().to_string();
    #[cfg(windows)]
    {
        if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
            return format!(r"\\{rest}");
        }
        if let Some(rest) = text.strip_prefix(r"\\?\") {
            return rest.to_string();
        }
    }
    text
}

/// A session's lock file state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Liveness {
    /// Nobody holds a lock on the file at the path (or there is no file).
    Gone,
    /// Someone holds it; the holder's pid when readable.
    Alive(Option<u32>),
}

impl Liveness {
    pub fn is_alive(&self) -> bool {
        matches!(self, Self::Alive(_))
    }

    pub fn pid(&self) -> Option<u32> {
        match self {
            Self::Alive(pid) => *pid,
            Self::Gone => None,
        }
    }
}

/// Whether a daemon holds the lock on the life lock file at path, and who.
pub fn probe_life_lock_alive(path: &Path) -> Liveness {
    liveness::probe(path)
}

/// True when file is the file at path now (same identity).
pub fn locked_at(file: &std::fs::File, path: &Path) -> bool {
    liveness::locked_at(file, path)
}

/// A scratch dir owned by this process for as long as the value lives.
#[derive(Debug)]
pub struct OwnedDir {
    inner: liveness::OwnedDir,
}

impl OwnedDir {
    /// Create the dir (or take over one a gone owner left) and lock it.
    pub fn create(path: &Path) -> io::Result<Self> {
        Ok(Self {
            inner: liveness::OwnedDir::create(path)?,
        })
    }

    pub fn path(&self) -> &Path {
        self.inner.path()
    }
}

/// Remove the dir at path unless a live process owns it. True when it was removed.
pub fn remove_unowned_dir(path: &Path) -> bool {
    liveness::remove_unowned_dir(path)
}

mod liveness {
    use super::Liveness;
    use std::path::Path;

    #[cfg(unix)]
    mod imp {
        use super::super::Liveness;
        use std::fs::File;
        use std::io::{self, Read};
        use std::os::fd::{AsRawFd, RawFd};
        use std::os::unix::fs::MetadataExt;
        use std::path::{Path, PathBuf};
        use std::sync::Once;
        use std::sync::atomic::{AtomicI32, Ordering};

        pub fn probe(path: &Path) -> Liveness {
            loop {
                let file = match File::open(path) {
                    Ok(file) => file,
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {
                        return Liveness::Gone;
                    }
                    Err(_) => return Liveness::Alive(None),
                };
                let held = match try_flock(&file, libc::LOCK_SH | libc::LOCK_NB) {
                    Ok(true) => {
                        let _ = flock(&file, libc::LOCK_UN);
                        false
                    }
                    Ok(false) => true,
                    Err(_) => return Liveness::Alive(None),
                };
                let holder = if held { read_holder(&file) } else { None };
                match std::fs::metadata(path) {
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {
                        return Liveness::Gone;
                    }
                    Ok(_) if !locked_at(&file, path) => continue,
                    _ => {}
                }
                return if held {
                    Liveness::Alive(holder)
                } else {
                    Liveness::Gone
                };
            }
        }

        pub fn locked_at(file: &File, path: &Path) -> bool {
            match (file.metadata(), std::fs::metadata(path)) {
                (Ok(held), Ok(at_path)) => held.dev() == at_path.dev() && held.ino() == at_path.ino(),
                _ => false,
            }
        }

        #[derive(Debug)]
        pub struct OwnedDir {
            file: File,
            path: PathBuf,
        }

        impl OwnedDir {
            pub fn create(path: &Path) -> io::Result<Self> {
                loop {
                    std::fs::create_dir_all(path)?;
                    let file = match File::open(path) {
                        Ok(file) => file,
                        Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                        Err(error) => return Err(error),
                    };
                    flock(&file, libc::LOCK_EX)?;
                    if !locked_at(&file, path) {
                        continue;
                    }
                    close_in_forked_children(file.as_raw_fd());
                    return Ok(Self {
                        file,
                        path: path.to_path_buf(),
                    });
                }
            }

            pub fn path(&self) -> &Path {
                &self.path
            }
        }

        impl Drop for OwnedDir {
            fn drop(&mut self) {
                if locked_at(&self.file, &self.path) {
                    let _ = std::fs::remove_dir_all(&self.path);
                }
                forget_in_forked_children(self.file.as_raw_fd());
            }
        }

        pub fn remove_unowned_dir(path: &Path) -> bool {
            let Ok(file) = File::open(path) else {
                return false;
            };
            if !matches!(try_flock(&file, libc::LOCK_EX | libc::LOCK_NB), Ok(true))
                || !locked_at(&file, path)
            {
                return false;
            }
            std::fs::remove_dir_all(path).is_ok()
        }

        fn read_holder(file: &File) -> Option<u32> {
            let mut text = String::new();
            let mut handle = file;
            handle.read_to_string(&mut text).ok()?;
            let value: serde_json::Value = serde_json::from_str(text.trim()).ok()?;
            let pid = value.get("pid")?.as_u64()?;
            u32::try_from(pid).ok()
        }

        fn flock(file: &File, op: i32) -> io::Result<()> {
            loop {
                // SAFETY: flock(2) on a descriptor we own.
                if unsafe { libc::flock(file.as_raw_fd(), op) } == 0 {
                    return Ok(());
                }
                let error = io::Error::last_os_error();
                if error.raw_os_error() != Some(libc::EINTR) {
                    return Err(error);
                }
            }
        }

        fn try_flock(file: &File, op: i32) -> io::Result<bool> {
            match flock(file, op) {
                Ok(()) => Ok(true),
                Err(error) if error.raw_os_error() == Some(libc::EWOULDBLOCK) => Ok(false),
                Err(error) => Err(error),
            }
        }

        const NO_FD: i32 = -1;
        static FORK_CLOSE: [AtomicI32; 16] = [const { AtomicI32::new(NO_FD) }; 16];
        static ATFORK: Once = Once::new();

        extern "C" fn close_registered_in_child() {
            for slot in &FORK_CLOSE {
                let fd = slot.load(Ordering::SeqCst);
                if fd != NO_FD {
                    // SAFETY: async-signal-safe close of a descriptor inherited from the parent.
                    unsafe { libc::close(fd) };
                }
            }
        }

        fn close_in_forked_children(fd: RawFd) {
            ATFORK.call_once(|| {
                // SAFETY: registers a handler that only reads atomics and calls close(2).
                unsafe { libc::pthread_atfork(None, None, Some(close_registered_in_child)) };
            });
            for slot in &FORK_CLOSE {
                if slot
                    .compare_exchange(NO_FD, fd, Ordering::SeqCst, Ordering::SeqCst)
                    .is_ok()
                {
                    return;
                }
            }
        }

        fn forget_in_forked_children(fd: RawFd) {
            for slot in &FORK_CLOSE {
                let _ = slot.compare_exchange(fd, NO_FD, Ordering::SeqCst, Ordering::SeqCst);
            }
        }
    }

    #[cfg(windows)]
    mod imp {
        use super::super::Liveness;
        use std::fs::{File, OpenOptions};
        use std::io::{self, Read, Seek, SeekFrom};
        use std::os::windows::io::AsRawHandle;
        use std::path::{Path, PathBuf};
        use windows_sys::Win32::Foundation::{CloseHandle, ERROR_LOCK_VIOLATION, HANDLE};
        use windows_sys::Win32::Storage::FileSystem::{
            BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle, LOCKFILE_EXCLUSIVE_LOCK,
            LOCKFILE_FAIL_IMMEDIATELY, LockFileEx, UnlockFileEx,
        };
        use windows_sys::Win32::System::IO::OVERLAPPED;

        const LOCK_OFFSET: u32 = 0x4000_0000;
        const LOCK_LENGTH: u32 = 1;
        const OWNER_FILE: &str = ".ba-owner.lock";

        pub fn probe(path: &Path) -> Liveness {
            loop {
                let file = match OpenOptions::new().read(true).open(path) {
                    Ok(file) => file,
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {
                        return Liveness::Gone;
                    }
                    Err(_) => return Liveness::Alive(None),
                };
                let held = match lock_range(&file, false, false) {
                    Ok(true) => {
                        unlock_range(&file);
                        false
                    }
                    Ok(false) => true,
                    Err(_) => return Liveness::Alive(None),
                };
                let holder = if held { read_holder(&file) } else { None };
                match std::fs::metadata(path) {
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {
                        return Liveness::Gone;
                    }
                    Ok(_) if !locked_at(&file, path) => continue,
                    _ => {}
                }
                return if held {
                    Liveness::Alive(holder)
                } else {
                    Liveness::Gone
                };
            }
        }

        pub fn locked_at(file: &File, path: &Path) -> bool {
            let Ok(at_path) = File::open(path) else {
                return false;
            };
            match (file_id(file), file_id(&at_path)) {
                (Some(held), Some(at_path)) => held == at_path,
                _ => false,
            }
        }

        #[derive(Debug)]
        pub struct OwnedDir {
            file: File,
            path: PathBuf,
        }

        impl OwnedDir {
            pub fn create(path: &Path) -> io::Result<Self> {
                loop {
                    std::fs::create_dir_all(path)?;
                    let sentinel = owner_file(path);
                    let file = match OpenOptions::new()
                        .read(true)
                        .write(true)
                        .create(true)
                        .truncate(false)
                        .open(&sentinel)
                    {
                        Ok(file) => file,
                        Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                        Err(error) => return Err(error),
                    };
                    if !lock_range(&file, true, true)? {
                        continue;
                    }
                    if !locked_at(&file, &sentinel) {
                        continue;
                    }
                    return Ok(Self {
                        file,
                        path: path.to_path_buf(),
                    });
                }
            }

            pub fn path(&self) -> &Path {
                &self.path
            }
        }

        impl Drop for OwnedDir {
            fn drop(&mut self) {
                if locked_at(&self.file, &owner_file(&self.path)) {
                    let _ = std::fs::remove_dir_all(&self.path);
                }
            }
        }

        pub fn remove_unowned_dir(path: &Path) -> bool {
            let sentinel = owner_file(path);
            match OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(&sentinel)
            {
                Ok(file) => {
                    if !matches!(lock_range(&file, true, false), Ok(true))
                        || !locked_at(&file, &sentinel)
                    {
                        return false;
                    }
                    std::fs::remove_dir_all(path).is_ok()
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => {
                    std::fs::remove_dir(path).is_ok()
                }
                Err(_) => false,
            }
        }

        fn owner_file(path: &Path) -> PathBuf {
            path.join(OWNER_FILE)
        }

        fn read_holder(file: &File) -> Option<u32> {
            let mut text = String::new();
            let mut handle = file;
            handle.seek(SeekFrom::Start(0)).ok()?;
            handle.read_to_string(&mut text).ok()?;
            let value: serde_json::Value = serde_json::from_str(text.trim()).ok()?;
            u32::try_from(value.get("pid")?.as_u64()?).ok()
        }

        fn range() -> OVERLAPPED {
            let mut range = OVERLAPPED::default();
            range.Anonymous.Anonymous.Offset = LOCK_OFFSET;
            range
        }

        fn lock_range(file: &File, exclusive: bool, wait: bool) -> io::Result<bool> {
            let mut flags = 0;
            if exclusive {
                flags |= LOCKFILE_EXCLUSIVE_LOCK;
            }
            if !wait {
                flags |= LOCKFILE_FAIL_IMMEDIATELY;
            }
            let mut overlapped = range();
            // SAFETY: handle and range are valid for the call.
            let locked = unsafe {
                LockFileEx(
                    file.as_raw_handle() as HANDLE,
                    flags,
                    0,
                    LOCK_LENGTH,
                    0,
                    &mut overlapped,
                )
            };
            if locked != 0 {
                return Ok(true);
            }
            let error = io::Error::last_os_error();
            match error.raw_os_error() {
                Some(code) if !wait && code == ERROR_LOCK_VIOLATION as i32 => Ok(false),
                _ => Err(error),
            }
        }

        pub fn unlock_range(file: &File) {
            let mut overlapped = range();
            // SAFETY: the handle and range are the ones lock_range used.
            unsafe {
                UnlockFileEx(
                    file.as_raw_handle() as HANDLE,
                    0,
                    LOCK_LENGTH,
                    0,
                    &mut overlapped,
                );
            }
        }

        fn file_info(file: &File) -> io::Result<BY_HANDLE_FILE_INFORMATION> {
            let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: handle is open and info is a valid out pointer.
            if unsafe { GetFileInformationByHandle(file.as_raw_handle() as HANDLE, &mut info) } == 0
            {
                return Err(io::Error::last_os_error());
            }
            Ok(info)
        }

        fn file_id(file: &File) -> Option<(u32, u64)> {
            let info = file_info(file).ok()?;
            let index = (u64::from(info.nFileIndexHigh) << 32) | u64::from(info.nFileIndexLow);
            Some((info.dwVolumeSerialNumber, index))
        }
    }

    #[cfg(not(any(unix, windows)))]
    mod imp {
        use super::super::Liveness;
        use std::fs::File;
        use std::io;
        use std::path::{Path, PathBuf};

        pub fn probe(_path: &Path) -> Liveness {
            Liveness::Gone
        }

        pub fn locked_at(_file: &File, _path: &Path) -> bool {
            false
        }

        #[derive(Debug)]
        pub struct OwnedDir {
            path: PathBuf,
        }

        impl OwnedDir {
            pub fn create(path: &Path) -> io::Result<Self> {
                std::fs::create_dir_all(path)?;
                Ok(Self {
                    path: path.to_path_buf(),
                })
            }

            pub fn path(&self) -> &Path {
                &self.path
            }
        }

        impl Drop for OwnedDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.path);
            }
        }

        pub fn remove_unowned_dir(path: &Path) -> bool {
            std::fs::remove_dir_all(path).is_ok()
        }
    }

    pub use imp::locked_at;
    pub use imp::OwnedDir;

    pub fn probe(path: &Path) -> Liveness {
        imp::probe(path)
    }

    pub fn remove_unowned_dir(path: &Path) -> bool {
        imp::remove_unowned_dir(path)
    }
}

pub mod vram {
    //! VRAM and host-memory readings through NVML.
    use super::platform;
    use std::collections::HashMap;
    use std::ffi::{CStr, c_char, c_int, c_uint, c_ulonglong, c_void};
    use std::sync::OnceLock;

    /// Environment variable that turns VRAM readings off: none.
    pub const ENV_GPU_MEMORY_PROBE: &str = "BAKU_GPU_MEMORY_PROBE";

    /// Where GPU memory readings come from.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Backend {
        /// NVML (NVIDIA driver present and its library loads).
        Nvml,
        /// No supported probe on this machine: every reading is unknown.
        None,
    }

    /// Old name kept for callers that spell the backend out.
    pub type GpuMemoryBackend = Backend;

    impl Backend {
        pub fn name(self) -> &'static str {
            match self {
                Self::Nvml => "nvml",
                Self::None => "none",
            }
        }
    }

    /// The backend for this machine, chosen once per process.
    pub fn backend() -> Backend {
        if nvml().is_some() {
            Backend::Nvml
        } else {
            Backend::None
        }
    }

    type Device = *mut c_void;
    type Ret = c_int;

    #[repr(C)]
    #[derive(Default)]
    struct Memory {
        total: c_ulonglong,
        free: c_ulonglong,
        used: c_ulonglong,
    }

    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct ProcessInfo {
        pid: c_uint,
        used_gpu_memory: c_ulonglong,
        gpu_instance_id: c_uint,
        compute_instance_id: c_uint,
    }

    const NVML_SUCCESS: Ret = 0;
    const NVML_ERROR_INSUFFICIENT_SIZE: Ret = 7;
    const NOT_AVAILABLE: c_ulonglong = c_ulonglong::MAX;
    const MIB: c_ulonglong = 1024 * 1024;

    type ProcessQuery = unsafe extern "C" fn(Device, *mut c_uint, *mut ProcessInfo) -> Ret;

    struct Nvml {
        device_count: unsafe extern "C" fn(*mut c_uint) -> Ret,
        device_by_index: unsafe extern "C" fn(c_uint, *mut Device) -> Ret,
        memory_info: unsafe extern "C" fn(Device, *mut Memory) -> Ret,
        graphics_processes: Option<ProcessQuery>,
        compute_processes: Option<ProcessQuery>,
        driver_version: Option<unsafe extern "C" fn(*mut c_char, c_uint) -> Ret>,
        cuda_driver_version: Option<unsafe extern "C" fn(*mut c_int) -> Ret>,
    }

    // SAFETY: NVML is thread-safe; the struct holds only function pointers into the loaded library.
    unsafe impl Send for Nvml {}
    unsafe impl Sync for Nvml {}

    fn load_nvml() -> Option<Nvml> {
        #[cfg(windows)]
        unsafe fn symbol<T: Copy>(lib: *mut c_void, name: &[u8]) -> Option<T> {
            use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
            let ptr = unsafe { GetProcAddress(lib, name.as_ptr()) }?;
            // SAFETY: T is the function pointer type of the named symbol.
            Some(unsafe { std::mem::transmute_copy(&ptr) })
        }
        #[cfg(unix)]
        unsafe fn symbol<T: Copy>(lib: *mut c_void, name: &[u8]) -> Option<T> {
            let ptr = unsafe { libc::dlsym(lib, name.as_ptr() as *const std::ffi::c_char) };
            // SAFETY: T is the function pointer type of the named symbol.
            (!ptr.is_null()).then(|| unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
        }
        #[cfg(windows)]
        let lib = {
            use windows_sys::Win32::System::LibraryLoader::{
                LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
            };
            let handle = unsafe {
                LoadLibraryExW(
                    windows_sys::w!("nvml.dll"),
                    std::ptr::null_mut(),
                    LOAD_LIBRARY_SEARCH_SYSTEM32,
                )
            };
            if handle.is_null() {
                return None;
            }
            handle
        };
        #[cfg(unix)]
        let lib = [&b"libnvidia-ml.so.1\0"[..], &b"libnvidia-ml.so\0"[..]]
            .into_iter()
            .map(|name| unsafe {
                libc::dlopen(
                    name.as_ptr() as *const std::ffi::c_char,
                    libc::RTLD_NOW | libc::RTLD_LOCAL,
                )
            })
            .find(|lib| !lib.is_null())?;
        #[cfg(not(any(unix, windows)))]
        let lib = {
            let _ = ();
            return None;
        };
        unsafe {
            let init: unsafe extern "C" fn() -> Ret = symbol(lib, b"nvmlInit_v2\0")?;
            if init() != NVML_SUCCESS {
                return None;
            }
            Some(Nvml {
                device_count: symbol(lib, b"nvmlDeviceGetCount_v2\0")?,
                device_by_index: symbol(lib, b"nvmlDeviceGetHandleByIndex_v2\0")?,
                memory_info: symbol(lib, b"nvmlDeviceGetMemoryInfo\0")?,
                graphics_processes: symbol(lib, b"nvmlDeviceGetGraphicsRunningProcesses_v3\0"),
                compute_processes: symbol(lib, b"nvmlDeviceGetComputeRunningProcesses_v3\0"),
                driver_version: symbol(lib, b"nvmlSystemGetDriverVersion\0"),
                cuda_driver_version: symbol(lib, b"nvmlSystemGetCudaDriverVersion_v2\0")
                    .or_else(|| symbol(lib, b"nvmlSystemGetCudaDriverVersion\0")),
            })
        }
    }

    fn nvml() -> Option<&'static Nvml> {
        static NVML: OnceLock<Option<Nvml>> = OnceLock::new();
        NVML.get_or_init(|| {
            let wanted = std::env::var(ENV_GPU_MEMORY_PROBE).ok();
            match wanted.as_deref().map(str::trim) {
                Some("none") => None,
                _ if platform::nvidia_driver_present() => load_nvml(),
                _ => None,
            }
        })
        .as_ref()
    }

    fn device(nvml: &Nvml, index: c_uint) -> Option<Device> {
        let mut handle: Device = std::ptr::null_mut();
        (unsafe { (nvml.device_by_index)(index, &mut handle) } == NVML_SUCCESS).then_some(handle)
    }

    /// VRAM kept free on top of the workers' estimate (other processes, render spikes).
    pub const VRAM_HEADROOM_MIB: u64 = 1024;

    /// Smallest per-worker estimate: a Blender process with a GPU context and a scene.
    pub const MIN_WORKER_VRAM_MIB: u64 = 512;

    /// Whole-card memory of the first GPU, in MiB.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct GpuMemory {
        pub total_mib: u64,
        pub used_mib: u64,
        pub free_mib: u64,
    }

    /// Memory of the first GPU, or None when the backend cannot measure it.
    pub fn query_gpu_memory() -> Option<GpuMemory> {
        memory_on(nvml()?, 0)
    }

    fn memory_on(nvml: &Nvml, index: u32) -> Option<GpuMemory> {
        let handle = device(nvml, index)?;
        let mut memory = Memory::default();
        if unsafe { (nvml.memory_info)(handle, &mut memory) } != NVML_SUCCESS {
            return None;
        }
        Some(GpuMemory {
            total_mib: memory.total / MIB,
            used_mib: memory.used / MIB,
            free_mib: memory.free / MIB,
        })
    }

    fn processes(query: ProcessQuery, handle: Device) -> Option<Vec<ProcessInfo>> {
        let mut infos = vec![ProcessInfo::default(); 64];
        loop {
            let mut count = infos.len() as c_uint;
            match unsafe { query(handle, &mut count, infos.as_mut_ptr()) } {
                NVML_SUCCESS => {
                    infos.truncate(count as usize);
                    return Some(infos);
                }
                NVML_ERROR_INSUFFICIENT_SIZE => {
                    infos.resize(count as usize + 16, ProcessInfo::default())
                }
                _ => return None,
            }
        }
    }

    /// VRAM in MiB per process (graphics and compute) on every GPU, or None when unknown.
    pub fn process_vram_mib() -> Option<HashMap<u32, u64>> {
        let nvml = nvml()?;
        let mut count: c_uint = 0;
        if unsafe { (nvml.device_count)(&mut count) } != NVML_SUCCESS {
            return None;
        }
        let mut out = HashMap::new();
        for index in 0..count {
            let Some(handle) = device(nvml, index) else {
                continue;
            };
            let mut on_device: HashMap<u32, u64> = HashMap::new();
            for query in [nvml.graphics_processes, nvml.compute_processes]
                .into_iter()
                .flatten()
            {
                for info in processes(query, handle).unwrap_or_default() {
                    if info.used_gpu_memory == NOT_AVAILABLE {
                        continue;
                    }
                    let mib = info.used_gpu_memory / MIB;
                    let entry = on_device.entry(info.pid).or_insert(0);
                    *entry = (*entry).max(mib);
                }
            }
            for (pid, mib) in on_device {
                *out.entry(pid).or_insert(0) += mib;
            }
        }
        Some(out)
    }

    /// The NVIDIA driver's version string and CUDA driver API version, as NVML reports them.
    pub fn nvidia_driver() -> Option<(Option<String>, Option<i32>)> {
        let nvml = nvml()?;
        let driver = nvml.driver_version.and_then(|query| {
            let mut buf = [0 as c_char; 96];
            (unsafe { query(buf.as_mut_ptr(), buf.len() as c_uint) } == NVML_SUCCESS).then(|| {
                // SAFETY: NVML writes a NUL-terminated string into the buffer on success.
                unsafe { CStr::from_ptr(buf.as_ptr()) }
                    .to_string_lossy()
                    .into_owned()
            })
        });
        let cuda = nvml.cuda_driver_version.and_then(|query| {
            let mut version: c_int = 0;
            (unsafe { query(&mut version) } == NVML_SUCCESS).then_some(version)
        });
        Some((driver, cuda))
    }

    /// Unified or host memory shortfall, separate from discrete VRAM admission.
    pub fn host_pressure_mib() -> Option<u64> {
        if std::env::var(ENV_GPU_MEMORY_PROBE).is_ok_and(|v| v.trim() == "none") {
            return None;
        }
        let headroom = host_headroom()?;
        let shortfall = u64::try_from(i128::from(VRAM_HEADROOM_MIB * MIB) - headroom).ok()?;
        (shortfall != 0).then(|| shortfall.div_ceil(MIB))
    }

    fn host_headroom() -> Option<i128> {
        let (total, available) = system_memory()?;
        let floor = std::env::var("BAKU_RENDERER_MIN_FREE_MIB")
            .ok()
            .and_then(|s| s.parse::<u64>().ok()?.checked_mul(MIB))
            .unwrap_or_else(|| (8192 * MIB).max(total / 100 * 15));
        Some(i128::from(available) - i128::from(floor))
    }

    #[cfg(target_os = "linux")]
    fn system_memory() -> Option<(u64, u64)> {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let bytes = |key: &str| {
            text.lines()
                .find_map(|line| line.strip_prefix(key))?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()?
                .checked_mul(1024)
        };
        Some((bytes("MemTotal:")?, bytes("MemAvailable:")?))
    }

    #[cfg(target_os = "macos")]
    fn system_memory() -> Option<(u64, u64)> {
        static HOST: OnceLock<libc::mach_port_t> = OnceLock::new();
        // SAFETY: the VM_INFO64 count is in integer_t units for this exact structure.
        unsafe {
            unsafe extern "C" {
                fn mach_host_self() -> libc::mach_port_t;
            }
            let host = *HOST.get_or_init(|| mach_host_self());
            let mut vm: libc::vm_statistics64 = std::mem::zeroed();
            let mut count = libc::HOST_VM_INFO64_COUNT;
            if libc::host_statistics64(
                host,
                libc::HOST_VM_INFO64,
                (&raw mut vm).cast(),
                &mut count,
            ) != 0
            {
                return None;
            }
            let page = u64::try_from(libc::sysconf(libc::_SC_PAGESIZE)).ok()?;
            let total = u64::try_from(libc::sysconf(libc::_SC_PHYS_PAGES)).ok()?;
            let available = u64::from(vm.free_count) + u64::from(vm.inactive_count);
            Some((total.checked_mul(page)?, available.checked_mul(page)?))
        }
    }

    #[cfg(windows)]
    fn system_memory() -> Option<(u64, u64)> {
        use windows_sys::Win32::System::SystemInformation::{
            GlobalMemoryStatusEx, MEMORYSTATUSEX,
        };
        let mut info = MEMORYSTATUSEX {
            dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
            ..Default::default()
        };
        // SAFETY: dwLength matches the writable structure.
        (unsafe { GlobalMemoryStatusEx(&mut info) } != 0)
            .then_some((info.ullTotalPhys, info.ullAvailPhys))
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    fn system_memory() -> Option<(u64, u64)> {
        None
    }
}

pub mod cpu {
    //! Stable render inputs, not host names, processor indices, clock rates or load.
    use serde_json::{Value, json};

    #[cfg(target_os = "linux")]
    pub fn identity() -> Result<Value, String> {
        let text = std::fs::read_to_string("/proc/cpuinfo")
            .map_err(|e| format!("read CPU identity: {e}"))?;
        linux(&text)
    }

    #[cfg(target_os = "linux")]
    fn linux(text: &str) -> Result<Value, String> {
        let mut ids = std::collections::BTreeSet::new();
        for core in text.trim().split("\n\n") {
            let mut id = std::collections::BTreeMap::new();
            for (key, value) in core.lines().filter_map(|s| s.split_once(':')) {
                let key = key.trim();
                let value = value.trim();
                if matches!(
                    key,
                    "vendor_id"
                        | "cpu family"
                        | "model"
                        | "model name"
                        | "stepping"
                        | "microcode"
                        | "flags"
                        | "CPU implementer"
                        | "CPU architecture"
                        | "CPU variant"
                        | "CPU part"
                        | "CPU revision"
                        | "Features"
                ) && !value.is_empty()
                {
                    id.insert(key, value);
                }
            }
            if id.is_empty() {
                continue;
            }
            if !(id.contains_key("model name") || id.contains_key("CPU part"))
                || !(id.contains_key("flags") || id.contains_key("Features"))
            {
                return Err("incomplete CPU model or ISA".into());
            }
            ids.insert(id);
        }
        if ids.is_empty() {
            return Err("unknown CPU model".into());
        }
        Ok(json!(ids))
    }

    #[cfg(all(not(target_os = "linux"), target_arch = "x86_64"))]
    pub fn identity() -> Result<Value, String> {
        use std::arch::x86_64::{__cpuid, __cpuid_count};
        let vendor = __cpuid(0);
        let one = __cpuid(1);
        let seven = __cpuid_count(7, 0);
        let mut brand = Vec::new();
        if __cpuid(0x80000000).eax >= 0x80000004 {
            for i in 0x80000002..=0x80000004 {
                let r = __cpuid(i);
                brand.extend([r.eax, r.ebx, r.ecx, r.edx]);
            }
        }
        Ok(json!({
            "vendor": [vendor.ebx, vendor.ecx, vendor.edx],
            "model": one.eax,
            "brand": brand,
            "isa": [one.ecx, one.edx, seven.ebx, seven.ecx, seven.edx],
            "avx2": std::is_x86_feature_detected!("avx2"),
            "avx512": std::is_x86_feature_detected!("avx512f")
        }))
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub fn identity() -> Result<Value, String> {
        let mut model = [0u8; 256];
        let mut n = model.len();
        // SAFETY: NUL-terminated name, bounded output, no input/new value.
        if unsafe {
            libc::sysctlbyname(
                c"machdep.cpu.brand_string".as_ptr(),
                model.as_mut_ptr().cast(),
                &mut n,
                std::ptr::null_mut(),
                0,
            )
        } != 0
            || n <= 1
        {
            return Err("unknown Apple CPU model".into());
        }
        Ok(json!({
            "model": &model[..n],
            "neon": std::arch::is_aarch64_feature_detected!("neon"),
            "fp16": std::arch::is_aarch64_feature_detected!("fp16"),
            "dotprod": std::arch::is_aarch64_feature_detected!("dotprod")
        }))
    }

    #[cfg(not(any(
        target_os = "linux",
        target_arch = "x86_64",
        all(target_os = "macos", target_arch = "aarch64")
    )))]
    pub fn identity() -> Result<Value, String> {
        Err("CPU identity unavailable on this platform".into())
    }
}

pub mod driver {
    //! The GPU driver and compute runtimes this process renders with.
    use super::vram;
    use ba_core::engine_abi::platform;
    use serde_json::{Value, json};
    #[cfg(target_os = "linux")]
    use std::path::{Path, PathBuf};

    #[cfg(target_os = "linux")]
    const RUNTIMES: &[&str] = &[
        "libcuda.so",
        "libnvoptix.so",
        "libnvidia-",
        "libamdhip64.so",
        "libhsa-runtime64.so",
        "libamd_comgr.so",
        "libze_",
        "libsycl.so",
        "libEGL_mesa.so",
        "libGLX_mesa.so",
        "libgallium",
        "libvulkan",
        "libLLVM",
    ];

    /// The installed NVIDIA driver, compute/software graphics runtimes and OS build.
    pub fn identity() -> Result<Value, String> {
        Ok(json!({
            "nvidia": if platform::nvidia_driver_present() {
                json!({"module": kernel_module()?})
            } else { Value::Null },
            "runtimes": runtimes()?,
            "os": os_build()?,
        }))
    }

    /// Include the live driver's API versions when the process owns a GPU.
    pub fn gpu_identity() -> Result<Value, String> {
        let nvidia = platform::nvidia_driver_present()
            .then(|| vram::nvidia_driver().unwrap_or_default());
        let mut id = identity()?;
        if let Some((driver, cuda)) = nvidia
            && !id["nvidia"].is_null()
        {
            id["nvidia"]["driver"] = json!(driver);
            id["nvidia"]["cuda"] = json!(cuda);
        }
        Ok(id)
    }

    #[cfg(target_os = "linux")]
    fn kernel_module() -> Result<String, String> {
        let path = "/proc/driver/nvidia/version";
        let text = std::fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
        text.lines()
            .next()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .ok_or_else(|| "empty NVIDIA kernel module version".to_string())
    }

    #[cfg(windows)]
    fn kernel_module() -> Result<String, String> {
        let root = std::env::var_os("SystemRoot").ok_or("missing SystemRoot")?;
        let path = std::path::PathBuf::from(root)
            .join("System32")
            .join("nvapi64.dll");
        let mut hash = blake3::Hasher::new();
        hash.update_reader(
            std::fs::File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?,
        )
        .map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(hash.finalize().to_hex().to_string())
    }

    #[cfg(not(any(target_os = "linux", windows)))]
    fn kernel_module() -> Result<String, String> {
        Err("unknown NVIDIA driver identity".into())
    }

    #[cfg(target_os = "linux")]
    fn runtimes() -> Result<Value, String> {
        let maps = std::fs::read_to_string("/proc/self/maps")
            .map_err(|e| format!("read /proc/self/maps: {e}"))?;
        let mut out = Vec::new();
        for path in runtime_paths(&maps) {
            let meta = std::fs::metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let modified = meta
                .modified()
                .and_then(|t| {
                    t.duration_since(std::time::UNIX_EPOCH)
                        .map_err(std::io::Error::other)
                })
                .map_err(|e| format!("{}: {e}", path.display()))?;
            out.push(json!([path, meta.len(), modified.as_nanos().to_string()]));
        }
        Ok(Value::Array(out))
    }

    #[cfg(not(target_os = "linux"))]
    fn runtimes() -> Result<Value, String> {
        Ok(Value::Array(Vec::new()))
    }

    #[cfg(target_os = "linux")]
    fn runtime_paths(maps: &str) -> Vec<PathBuf> {
        let mut paths: Vec<PathBuf> = maps
            .lines()
            .filter_map(|line| line.split_whitespace().nth(5))
            .map(Path::new)
            .filter(|path| {
                path.is_absolute()
                    && path.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                        n.ends_with("_dri.so") || RUNTIMES.iter().any(|r| n.starts_with(r))
                    })
            })
            .map(Path::to_path_buf)
            .collect();
        paths.sort();
        paths.dedup();
        paths
    }

    #[cfg(target_os = "macos")]
    fn os_build() -> Result<Value, String> {
        let path = "/System/Library/CoreServices/SystemVersion.plist";
        std::fs::read_to_string(path)
            .map(Value::String)
            .map_err(|e| format!("read {path}: {e}"))
    }

    #[cfg(not(target_os = "macos"))]
    fn os_build() -> Result<Value, String> {
        Ok(Value::Null)
    }
}
