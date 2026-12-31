//! The kernel owns liveness. Never unlink the lock inode, never steal a lock
//! based on a PID (reuse, namespaces, another host). The separate atomic JSON
//! receipt stays readable on Windows, where the lock itself is mandatory.
use super::{Scene, checked, lock, read};
use anyhow::{Result, bail};
use serde_json::{Value, json};
use std::{
    fs::{File, TryLockError},
    path::{Path, PathBuf},
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Debug)]
pub struct EditLease {
    file: File,
    receipt: PathBuf,
}

impl Drop for EditLease {
    fn drop(&mut self) {
        // Still exclusive. A crash here just leaves metadata for the next
        // owner to replace. Never delete a successor's record after unlock.
        if locked_at(&self.file, &self.receipt.with_extension("lock")) {
            let _ = std::fs::remove_file(&self.receipt);
        }
        #[cfg(unix)]
        forget_in_forked_children(std::os::fd::AsRawFd::as_raw_fd(&self.file));
        let _ = self.file.unlock();
    }
}

#[derive(Debug)]
pub struct CheckedOut(pub Value);

impl std::fmt::Display for CheckedOut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let info = &self.0;
        write!(
            f,
            "Shot '{}' is currently checked out for editing by session '{}' (pid {}). Pass read_only: true to inspect/render concurrently, work on a different shot, or wait for that session to close.",
            info["shot"].as_str().unwrap_or("?"),
            info["session_name"].as_str().unwrap_or("?"),
            info["pid"]
        )
    }
}
impl std::error::Error for CheckedOut {}

// Probe a local PID for diagnostics only. A live but recycled PID cannot
// keep a crashed writer's lease alive, nor can a failed probe revoke one.
#[cfg(unix)]
fn alive(pid: u32) -> Option<bool> {
    let pid = libc::pid_t::try_from(pid).ok().filter(|&pid| pid > 0)?;
    // SAFETY: signal zero only checks for the existence of this process.
    if unsafe { libc::kill(pid, 0) } == 0 {
        return Some(true);
    }
    match std::io::Error::last_os_error().raw_os_error()? {
        libc::EPERM => Some(true),
        libc::ESRCH => Some(false),
        _ => None,
    }
}

#[cfg(windows)]
fn alive(pid: u32) -> Option<bool> {
    use windows_sys::Win32::{
        Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT},
        System::Threading::{OpenProcess, PROCESS_SYNCHRONIZE, WaitForSingleObject},
    };
    // SAFETY: the handle is checked, used for a zero-duration wait and closed once.
    unsafe {
        let handle = OpenProcess(PROCESS_SYNCHRONIZE, 0, pid);
        if handle.is_null() {
            return None;
        }
        let status = WaitForSingleObject(handle, 0);
        CloseHandle(handle);
        match status {
            WAIT_TIMEOUT => Some(true),
            WAIT_OBJECT_0 => Some(false),
            _ => None,
        }
    }
}

impl Scene {
    /// Check and reserve in one lineage transaction. A superseded literal
    /// path is an implicit comparison; it must never evict or block a writer.
    pub fn checkout(
        &self,
        session: &str,
        current: Option<&Arc<EditLease>>,
        read_only: bool,
    ) -> Result<(Value, Option<Arc<EditLease>>)> {
        self.checkout_loaded(session, current, read_only, None)
    }

    pub fn checkout_loaded(
        &self,
        session: &str,
        current: Option<&Arc<EditLease>>,
        read_only: bool,
        loaded: Option<&str>,
    ) -> Result<(Value, Option<Arc<EditLease>>)> {
        let _guard = lock(&self.project)?;
        let index = read(&self.project)?;
        // Fail on a busy shot before hashing a potentially huge scene or its caches.
        let historical = index.get(&self.shot).is_some_and(|s| {
            s.current.path != self.name || loaded.is_some_and(|h| h != s.current.blake3)
        });
        let mut lease = (!read_only && !historical)
            .then(|| self.reserve(session, current))
            .transpose()?;
        let mut report = self.inspect(&index, loaded, None)?;
        if read_only
            || report.get("stale_scene").is_some()
            || loaded.is_some_and(|h| report["blake3"] != h)
        {
            report["read_only"] = json!(true);
            lease = None;
        }
        Ok((report, lease))
    }

    // Caller holds lineage.lock, so competing opens cannot see a half-published owner.
    pub(super) fn reserve(
        &self,
        session: &str,
        current: Option<&Arc<EditLease>>,
    ) -> Result<Arc<EditLease>> {
        let key = blake3::hash(self.shot.to_ascii_lowercase().as_bytes());
        let stem = format!(".baku-edit/leases/{key}");
        let receipt = checked(&self.project, &format!("{stem}.json"))?;
        let path = checked(&self.project, &format!("{stem}.lock"))?;
        if let Some(owner) = current.filter(|owner| {
            owner.receipt == receipt && locked_at(&owner.file, &path)
        }) {
            return Ok(Arc::clone(owner));
        }
        std::fs::create_dir_all(path.parent().unwrap())?;
        let file = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;
        match file.try_lock() {
            Ok(()) => (),
            Err(TryLockError::WouldBlock) => {
                // The previous owner may have closed between try_lock and read.
                let mut owner = self
                    .project
                    .read_local(&receipt, 65536)
                    .ok()
                    .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
                    .unwrap_or_else(|| json!({"shot":self.shot}));
                if let Ok(host) = hostname::get()
                    && owner["host"] == host.to_string_lossy().as_ref()
                    && let Some(pid) = owner["pid"].as_u64().and_then(|v| u32::try_from(v).ok())
                {
                    owner["pid_alive"] = json!(alive(pid));
                }
                match file.try_lock() {
                    Ok(()) => (),
                    Err(TryLockError::WouldBlock) => bail!(CheckedOut(owner)),
                    Err(TryLockError::Error(e)) => return Err(e.into()),
                }
            }
            Err(TryLockError::Error(e)) => return Err(e.into()),
        }
        #[cfg(unix)]
        close_in_forked_children(std::os::fd::AsRawFd::as_raw_fd(&file));
        let lease = Arc::new(EditLease { file, receipt });
        ba_data_abi::frames::json(
            &lease.receipt,
            &json!({
                "session_id":session, "session_name":session, "pid":std::process::id(),
                "host":hostname::get()?.to_string_lossy(), "shot":self.shot, "path":self.path(),
                "acquired_at_unix_ms":SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis()
            }),
        )?;
        Ok(lease)
    }
}

/// True when `file` is the file at `path` now (same device and inode).
#[cfg(unix)]
fn locked_at(file: &File, path: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    match (file.metadata(), std::fs::metadata(path)) {
        (Ok(held), Ok(at_path)) => held.dev() == at_path.dev() && held.ino() == at_path.ino(),
        _ => false,
    }
}

#[cfg(windows)]
fn file_id(file: &File) -> Option<(u32, u64)> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle,
    };
    // SAFETY: a plain old data struct, zeroed before the call fills it.
    let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: the handle is open and info is a valid out pointer.
    if unsafe { GetFileInformationByHandle(file.as_raw_handle() as _, &mut info) } == 0 {
        return None;
    }
    let index = (u64::from(info.nFileIndexHigh) << 32) | u64::from(info.nFileIndexLow);
    Some((info.dwVolumeSerialNumber, index))
}

/// True when `file` is the file at `path` now (same volume and file index).
#[cfg(windows)]
fn locked_at(file: &File, path: &Path) -> bool {
    let Ok(at_path) = File::open(path) else {
        return false;
    };
    match (file_id(file), file_id(&at_path)) {
        (Some(held), Some(at_path)) => held == at_path,
        _ => false,
    }
}

// -- descriptors a forked child must not keep ------------------------------------------------
//
// A child forked without exec shares the parent's open file descriptions, and with them its
// flocks, for as long as it lives (O_CLOEXEC only acts at exec). The descriptors registered here
// are closed in every forked child by a pthread_atfork handler: close drops only the child's
// reference, so the parent keeps its lock. A fixed table of atomics, so the handler (which runs
// in the child of a possibly multi-threaded parent) takes no lock and allocates nothing.
#[cfg(unix)]
const NO_FD: i32 = -1;
#[cfg(unix)]
static FORK_CLOSE: [std::sync::atomic::AtomicI32; 16] =
    [const { std::sync::atomic::AtomicI32::new(NO_FD) }; 16];
#[cfg(unix)]
static ATFORK: std::sync::Once = std::sync::Once::new();

#[cfg(unix)]
extern "C" fn close_registered_in_child() {
    use std::sync::atomic::Ordering;
    for slot in &FORK_CLOSE {
        let fd = slot.load(Ordering::SeqCst);
        if fd != NO_FD {
            // SAFETY: async-signal-safe close of a descriptor inherited from the parent.
            unsafe { libc::close(fd) };
        }
    }
}

/// Close `fd` in every child this process forks from now on (until `forget_in_forked_children`).
#[cfg(unix)]
fn close_in_forked_children(fd: std::os::fd::RawFd) {
    use std::sync::atomic::Ordering;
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

/// Stop closing `fd` in forked children; call before closing it.
#[cfg(unix)]
fn forget_in_forked_children(fd: std::os::fd::RawFd) {
    use std::sync::atomic::Ordering;
    for slot in &FORK_CLOSE {
        let _ = slot.compare_exchange(fd, NO_FD, Ordering::SeqCst, Ordering::SeqCst);
    }
}
