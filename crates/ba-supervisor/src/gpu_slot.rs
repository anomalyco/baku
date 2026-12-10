//! Machine-wide GPU admission: a fixed number of GPU slots shared by every process on the
//! machine, plus an optional free-VRAM gate.
//!
//! Slot `n` (1..=slots) is an exclusive advisory lock on the file `<prefix>-<n>.lock`. A
//! process holds one slot only while it uses the GPU and releases it right after; when every
//! slot is taken it polls until one frees up. Locks belong to the open file, so a crashed or
//! killed process never leaks a slot, and the files are opened with O_CLOEXEC, so spawned
//! children do not inherit them.
//!
//! The files are compatible with wrappers that run `flock` on `<prefix>-<n>.lock` (such as a
//! `gpu-slot.sh` script): with the same prefix and slot count, both count against one budget.
//!
//! A lock taken on a file that was replaced between open and lock is dropped and taken again
//! (fstat == stat by device and inode).
//!
//! A holder writes who it is into its lock file ([`Holder`]) and clears it on release, so a
//! process that cannot get in can name the holders ([`slot_states`]) instead of sending anyone
//! looking for lock files. A wrapper's slot has no record, and neither has one whose holder was
//! killed; both are reported as taken by an unknown process.
//!
//! With `min_free_mib > 0`, a process that got a slot also waits (holding it, like the
//! wrappers) until the card reports at least that much free VRAM. Readings come from
//! [`crate::vram`]; where the probe is unknown (no supported backend) the check is skipped and
//! reported as [`VramCheck::Unknown`].
//!
//! Unix uses flock(2); other platforms use std's `File::try_lock`.

use std::fs::{File, OpenOptions};
use std::io;
use std::io::Write;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Default poll interval while every slot is taken: short, because it is what a queued render
/// adds on top of the render it waits for (one flock attempt per slot is a syscall).
pub const SLOT_POLL: Duration = Duration::from_millis(20);

/// Default interval between VRAM readings while free VRAM is below the minimum (each
/// reading may start a probe process such as `nvidia-smi`).
pub const VRAM_POLL: Duration = Duration::from_secs(1);

/// What to acquire and how long to wait.
#[derive(Debug, Clone)]
pub struct SlotRequest {
    /// Number of slots on the machine (lock files `<prefix>-1.lock` ..= `<prefix>-<slots>.lock`).
    pub slots: usize,
    /// Wait until the card has at least this much free VRAM (0 = no VRAM check).
    pub min_free_mib: u64,
    /// Lock file prefix.
    pub prefix: PathBuf,
    pub slot_poll: Duration,
    pub vram_poll: Duration,
    /// Give up at this instant (None = wait until cancelled).
    pub deadline: Option<Instant>,
    /// Session id written into the slot's lock file while it is held, so waiting processes can
    /// name the holder (None = only this process's pid).
    pub holder: Option<String>,
    /// The holding daemon's life lock, written beside the session so a reader can tell whether
    /// the holder still runs.
    pub holder_lock: Option<PathBuf>,
}

impl SlotRequest {
    pub fn new(slots: usize, min_free_mib: u64, prefix: impl Into<PathBuf>) -> Self {
        Self {
            slots,
            min_free_mib,
            prefix: prefix.into(),
            slot_poll: SLOT_POLL,
            vram_poll: VRAM_POLL,
            deadline: None,
            holder: None,
            holder_lock: None,
        }
    }
}

/// Lock file of slot `index` (1-based) for `prefix`.
pub fn lock_path(prefix: &Path, index: usize) -> PathBuf {
    let mut name = prefix.as_os_str().to_owned();
    name.push(format!("-{index}.lock"));
    PathBuf::from(name)
}

/// Free VRAM readings in MiB; None when they cannot be measured.
pub trait FreeVram {
    fn free_mib(&mut self) -> Option<u64>;
}

impl<F: FnMut() -> Option<u64>> FreeVram for F {
    fn free_mib(&mut self) -> Option<u64> {
        self()
    }
}

/// The machine's probe ([`crate::vram::query_gpu_memory`]).
pub fn system_free_mib() -> Option<u64> {
    crate::vram::query_gpu_memory().map(|m| m.free_mib)
}

/// One held slot. Dropping it releases the slot.
#[derive(Debug)]
pub struct GpuSlot {
    file: File,
    /// 1-based slot number.
    pub index: usize,
    pub path: PathBuf,
}

impl Drop for GpuSlot {
    fn drop(&mut self) {
        // Clear the holder record first: the next holder writes its own, and a reader must
        // never see a released slot's.
        let _ = self.file.set_len(0);
        crate::liveness::forget_in_forked_children(self.file.as_raw_fd());
        unlock(&self.file);
    }
}

/// Who holds a slot, as its lock file records it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Holder {
    /// The holding session, when it named one.
    pub session: Option<String>,
    pub pid: u32,
    /// Seconds it has held the slot (None when the clock reading failed).
    pub held_s: Option<u64>,
}

/// One slot as another process sees it from outside.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotState {
    /// 1-based slot number.
    pub index: usize,
    pub taken: bool,
    /// The holder of a taken slot, when its record is readable and its process still alive.
    pub holder: Option<Holder>,
}

/// Outcome of the free-VRAM check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VramCheck {
    /// min_free_mib is 0.
    Off,
    /// Free VRAM reached min_free_mib.
    Ok,
    /// The probe cannot measure this GPU; nothing was checked.
    Unknown,
}

impl VramCheck {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Ok => "ok",
            Self::Unknown => "unknown",
        }
    }
}

/// What a request waited for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitReason {
    /// Every slot was taken.
    Slot,
    /// A slot was free but free VRAM was below min_free_mib.
    Vram,
}

impl WaitReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Slot => "slot",
            Self::Vram => "vram",
        }
    }
}

/// A granted slot plus how it was granted.
#[derive(Debug)]
pub struct Admission {
    pub slot: GpuSlot,
    pub slots: usize,
    pub waited: Duration,
    /// The last thing it waited for (None = granted immediately).
    pub waited_for: Option<WaitReason>,
    /// Last free VRAM reading (None when not checked or unknown).
    pub free_mib: Option<u64>,
    pub vram_check: VramCheck,
}

/// Why no slot was granted.
#[derive(Debug)]
pub enum AcquireError {
    Cancelled {
        waited: Duration,
        waiting_for: WaitReason,
    },
    TimedOut {
        waited: Duration,
        waiting_for: WaitReason,
        free_mib: Option<u64>,
    },
    Io(io::Error),
}

impl std::fmt::Display for AcquireError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cancelled { waiting_for, .. } => {
                write!(
                    f,
                    "cancelled while waiting for a GPU {}",
                    waiting_for.as_str()
                )
            }
            Self::TimedOut {
                waited,
                waiting_for,
                ..
            } => write!(
                f,
                "no GPU {} after {} ms",
                waiting_for.as_str(),
                waited.as_millis()
            ),
            Self::Io(error) => write!(f, "GPU slot lock failed: {error}"),
        }
    }
}

impl std::error::Error for AcquireError {}

fn open_lock_file(path: &Path) -> io::Result<File> {
    match OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
    {
        // A lock file another user created (shared prefix): a read-only descriptor locks too.
        Err(error) if error.kind() == io::ErrorKind::PermissionDenied => {
            OpenOptions::new().read(true).open(path)
        }
        other => other,
    }
}

#[cfg(unix)]
fn try_lock(file: &File) -> io::Result<bool> {
    loop {
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
            return Ok(true);
        }
        let error = io::Error::last_os_error();
        match error.raw_os_error() {
            Some(libc::EINTR) => continue,
            Some(code) if code == libc::EWOULDBLOCK => return Ok(false),
            _ => return Err(error),
        }
    }
}

#[cfg(not(unix))]
fn try_lock(file: &File) -> io::Result<bool> {
    match file.try_lock() {
        Ok(()) => Ok(true),
        Err(std::fs::TryLockError::WouldBlock) => Ok(false),
        Err(std::fs::TryLockError::Error(error)) => Err(error),
    }
}

#[cfg(unix)]
fn unlock(file: &File) {
    unsafe {
        libc::flock(file.as_raw_fd(), libc::LOCK_UN);
    }
}

#[cfg(not(unix))]
fn unlock(file: &File) {
    let _ = file.unlock();
}

/// Lock slot file `path` if it is free, on the file at the path: a lock taken on a file that
/// was replaced between open and lock (device and inode differ) is dropped and taken again.
fn lock_slot(path: &Path) -> io::Result<Option<File>> {
    loop {
        let file = open_lock_file(path)?;
        if !try_lock(&file)? {
            return Ok(None);
        }
        if crate::liveness::locked_at(&file, path) {
            return Ok(Some(file));
        }
        unlock(&file);
    }
}

/// Write who holds the slot into its lock file; a read-only lock file (another user's) keeps
/// no record.
fn write_holder(file: &File, session: Option<&str>, lock: Option<&Path>) {
    let since = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let mut record = serde_json::json!({
        "session": session,
        "pid": std::process::id(),
        "since": since,
    });
    if let Some(lock) = lock {
        record["lock"] = serde_json::json!(lock);
    }
    let mut handle = file;
    let _ = handle.set_len(0);
    let _ = handle.write_all(record.to_string().as_bytes());
    let _ = handle.flush();
}

/// Who holds the lock file, from the record write_holder left; None when there is none, it
/// does not parse, or it names a session daemon that no longer holds its life lock (a killed
/// holder leaves its record behind, and a wrapper's flock writes none).
fn read_holder(path: &Path) -> Option<Holder> {
    let text = std::fs::read_to_string(path).ok()?;
    let record: serde_json::Value = serde_json::from_str(text.trim()).ok()?;
    let pid = u32::try_from(record.get("pid")?.as_u64()?).ok()?;
    if let Some(lock) = record.get("lock").and_then(serde_json::Value::as_str)
        && crate::liveness::probe(Path::new(lock)).pid() != Some(pid)
    {
        return None;
    }
    let now = SystemTime::now().duration_since(UNIX_EPOCH).ok()?.as_secs();
    Some(Holder {
        session: record
            .get("session")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string),
        pid,
        held_s: record
            .get("since")
            .and_then(serde_json::Value::as_u64)
            .map(|since| now.saturating_sub(since)),
    })
}

/// What each slot of `prefix` looks like right now: taken or free, and who holds a taken one.
/// Best effort, for error messages and logs: a slot an flock wrapper holds, or one whose
/// holder was killed, is taken with no holder.
pub fn slot_states(prefix: &Path, slots: usize) -> Vec<SlotState> {
    (1..=slots)
        .map(|index| {
            let path = lock_path(prefix, index);
            // Locking it ourselves would make it look taken to everyone else for an instant,
            // so probe and release at once.
            let taken = match open_lock_file(&path).map(|file| (try_lock(&file), file)) {
                Ok((Ok(true), file)) => {
                    unlock(&file);
                    false
                }
                Ok((Ok(false), _)) => true,
                Ok((Err(_), _)) | Err(_) => false,
            };
            SlotState {
                index,
                taken,
                holder: taken.then(|| read_holder(&path)).flatten(),
            }
        })
        .collect()
}

/// Take the first free slot of `prefix`-1..=`slots` without waiting.
pub fn try_acquire(prefix: &Path, slots: usize) -> io::Result<Option<GpuSlot>> {
    try_acquire_as(prefix, slots, None, None)
}

/// [`try_acquire`], recording `session` (and its daemon's life `lock`) as the slot's holder.
pub fn try_acquire_as(
    prefix: &Path,
    slots: usize,
    session: Option<&str>,
    lock: Option<&Path>,
) -> io::Result<Option<GpuSlot>> {
    if let Some(parent) = prefix.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    for index in 1..=slots {
        let path = lock_path(prefix, index);
        if let Some(file) = lock_slot(&path)? {
            write_holder(&file, session, lock);
            crate::liveness::close_in_forked_children(file.as_raw_fd());
            return Ok(Some(GpuSlot { file, index, path }));
        }
    }
    Ok(None)
}

/// Sleep for `limit` (cut short by the deadline), checking `stop` every `step`.
/// Returns true when stopped.
fn nap(
    limit: Duration,
    step: Duration,
    deadline: Option<Instant>,
    stop: &mut impl FnMut() -> bool,
) -> bool {
    let until = Instant::now() + limit;
    let until = deadline.map_or(until, |d| d.min(until));
    loop {
        if stop() {
            return true;
        }
        let now = Instant::now();
        if now >= until {
            return false;
        }
        std::thread::sleep(step.min(until - now).max(Duration::from_millis(1)));
    }
}

/// Wait for a slot (and, with `min_free_mib`, for free VRAM), checking `cancelled` at least
/// every `slot_poll`. `on_wait` runs each time the request starts waiting for another
/// reason, for logs and progress.
pub fn acquire(
    request: &SlotRequest,
    probe: &mut dyn FreeVram,
    mut cancelled: impl FnMut() -> bool,
    mut on_wait: impl FnMut(WaitReason),
) -> Result<Admission, AcquireError> {
    let started = Instant::now();
    let mut waiting_for: Option<WaitReason> = None;
    let mut last_free = None;
    let mut note = |reason: WaitReason, waiting_for: &mut Option<WaitReason>| {
        if *waiting_for != Some(reason) {
            *waiting_for = Some(reason);
            on_wait(reason);
        }
    };
    let granted = |slot, waited_for, free_mib, vram_check| Admission {
        slot,
        slots: request.slots,
        waited: started.elapsed(),
        waited_for,
        free_mib,
        vram_check,
    };
    loop {
        if let Some(slot) = try_acquire_as(
            &request.prefix,
            request.slots,
            request.holder.as_deref(),
            request.holder_lock.as_deref(),
        )
        .map_err(AcquireError::Io)?
        {
            if request.min_free_mib == 0 {
                return Ok(granted(slot, waiting_for, None, VramCheck::Off));
            }
            loop {
                let Some(free) = probe.free_mib() else {
                    return Ok(granted(slot, waiting_for, None, VramCheck::Unknown));
                };
                last_free = Some(free);
                if free >= request.min_free_mib {
                    return Ok(granted(slot, waiting_for, Some(free), VramCheck::Ok));
                }
                note(WaitReason::Vram, &mut waiting_for);
                if let Some(error) =
                    stop_reason(request, started, waiting_for, last_free, &mut cancelled)
                {
                    return Err(error);
                }
                nap(
                    request.vram_poll,
                    request.slot_poll,
                    request.deadline,
                    &mut cancelled,
                );
            }
        }
        note(WaitReason::Slot, &mut waiting_for);
        if let Some(error) = stop_reason(request, started, waiting_for, last_free, &mut cancelled) {
            return Err(error);
        }
        nap(
            request.slot_poll,
            request.slot_poll,
            request.deadline,
            &mut cancelled,
        );
    }
}

fn stop_reason(
    request: &SlotRequest,
    started: Instant,
    waiting_for: Option<WaitReason>,
    free_mib: Option<u64>,
    cancelled: &mut impl FnMut() -> bool,
) -> Option<AcquireError> {
    let waiting_for = waiting_for.unwrap_or(WaitReason::Slot);
    if cancelled() {
        return Some(AcquireError::Cancelled {
            waited: started.elapsed(),
            waiting_for,
        });
    }
    if request.deadline.is_some_and(|d| Instant::now() >= d) {
        return Some(AcquireError::TimedOut {
            waited: started.elapsed(),
            waiting_for,
            free_mib,
        });
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};

    /// A slot prefix in its own temporary directory, removed when the test ends (also on
    /// panic), so the suite leaves nothing behind in the temp directory.
    struct Prefix {
        dir: PathBuf,
        path: PathBuf,
    }

    impl Prefix {
        fn new(tag: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("ba-gpu-slot-unit-{}-{tag}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let path = dir.join("slot");
            Self { dir, path }
        }
    }

    impl std::ops::Deref for Prefix {
        type Target = Path;

        fn deref(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for Prefix {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn prefix(tag: &str) -> Prefix {
        Prefix::new(tag)
    }

    fn fast(slots: usize, min_free_mib: u64, prefix: &Path) -> SlotRequest {
        SlotRequest {
            slot_poll: Duration::from_millis(5),
            vram_poll: Duration::from_millis(10),
            ..SlotRequest::new(slots, min_free_mib, prefix)
        }
    }

    fn no_vram() -> impl FnMut() -> Option<u64> {
        || None
    }

    /// Every test's slot prefix goes with the test, so repeated runs of the suite leave
    /// nothing behind in the temp directory (640 stale directories had accumulated).
    #[test]
    fn slot_prefix_directories_do_not_outlive_the_test() {
        let dir = {
            let prefix = prefix("cleanup");
            let _slot = try_acquire(&prefix, 1).unwrap().expect("slot 1");
            assert!(lock_path(&prefix, 1).is_file());
            prefix.dir.clone()
        };
        assert!(!dir.exists(), "{} outlived its test", dir.display());
    }

    #[test]
    fn slot_states_name_the_holder_and_clear_on_release() {
        let prefix = prefix("states");
        let free = slot_states(&prefix, 2);
        assert!(
            free.iter().all(|s| !s.taken && s.holder.is_none()),
            "{free:?}"
        );
        let held = try_acquire_as(&prefix, 2, Some("shots"), None)
            .unwrap()
            .expect("slot 1");
        let anon = try_acquire(&prefix, 2).unwrap().expect("slot 2");
        let states = slot_states(&prefix, 2);
        assert!(states[0].taken && states[1].taken, "{states:?}");
        let holder = states[0].holder.clone().expect("holder of slot 1");
        assert_eq!(holder.session.as_deref(), Some("shots"));
        assert_eq!(holder.pid, std::process::id());
        assert!(holder.held_s.unwrap() < 60, "{holder:?}");
        // A wrapper's flock leaves no session, only the pid of whoever locked it.
        let anon_holder = states[1].holder.clone().expect("holder of slot 2");
        assert_eq!(anon_holder.session, None);
        assert_eq!(anon_holder.pid, std::process::id());
        drop(held);
        drop(anon);
        let after = slot_states(&prefix, 2);
        assert!(
            after.iter().all(|s| !s.taken && s.holder.is_none()),
            "a released slot keeps no holder record: {after:?}"
        );
    }

    /// A daemon killed while holding a slot leaves its record behind; a later holder that writes
    /// none (a wrapper's flock) must not be reported as that daemon.
    #[test]
    fn a_holder_whose_daemon_released_its_life_lock_is_not_named() {
        let prefix = prefix("gone-holder");
        let life_path = prefix.dir.join("daemon.lock");
        let life = crate::LifeLock::acquire(&life_path).unwrap();
        let held = try_acquire_as(&prefix, 1, Some("gone"), Some(&life_path))
            .unwrap()
            .expect("slot 1");
        let named = slot_states(&prefix, 1)[0].holder.clone().expect("holder");
        assert_eq!(named.session.as_deref(), Some("gone"));
        drop(life);
        // Released once no other reference remains (a process another test thread is spawning
        // shares it until its exec).
        assert!(crate::liveness::wait_gone(
            &life_path,
            Instant::now() + Duration::from_secs(5)
        ));
        let states = slot_states(&prefix, 1);
        assert!(states[0].taken && states[0].holder.is_none(), "{states:?}");
        drop(held);
    }

    #[test]
    fn lock_paths_match_flock_wrappers() {
        assert_eq!(
            lock_path(Path::new("/tmp/csk-gpu-slot"), 2),
            PathBuf::from("/tmp/csk-gpu-slot-2.lock")
        );
    }

    #[test]
    fn slots_are_exclusive_and_released_on_drop() {
        let prefix = prefix("exclusive");
        let first = try_acquire(&prefix, 2).unwrap().expect("slot 1");
        let second = try_acquire(&prefix, 2).unwrap().expect("slot 2");
        assert_eq!((first.index, second.index), (1, 2));
        assert!(
            try_acquire(&prefix, 2).unwrap().is_none(),
            "both slots are taken"
        );
        drop(first);
        let again = try_acquire(&prefix, 2)
            .unwrap()
            .expect("slot 1 is free again");
        assert_eq!(again.index, 1);
        assert!(again.path.ends_with("slot-1.lock"));
    }

    #[test]
    fn uncontended_acquire_skips_vram_when_off() {
        let prefix = prefix("off");
        let mut probe = || -> Option<u64> { panic!("min_free_mib 0 must not probe") };
        let admission = acquire(&fast(1, 0, &prefix), &mut probe, || false, |_| {}).unwrap();
        assert_eq!(admission.vram_check, VramCheck::Off);
        assert_eq!(admission.waited_for, None);
        assert_eq!(admission.slot.index, 1);
    }

    #[test]
    fn unknown_probe_grants_without_check() {
        let prefix = prefix("unknown");
        let admission = acquire(&fast(1, 4000, &prefix), &mut no_vram(), || false, |_| {}).unwrap();
        assert_eq!(admission.vram_check, VramCheck::Unknown);
        assert_eq!(admission.free_mib, None);
    }

    #[test]
    fn waits_for_free_vram_while_holding_the_slot() {
        let prefix = prefix("vram");
        let readings = std::cell::Cell::new(0u32);
        let mut probe = || {
            readings.set(readings.get() + 1);
            Some(if readings.get() < 3 { 1000 } else { 6000 })
        };
        let mut reasons = Vec::new();
        let admission = acquire(
            &fast(1, 4000, &prefix),
            &mut probe,
            || false,
            |r| reasons.push(r),
        )
        .unwrap();
        assert_eq!(admission.vram_check, VramCheck::Ok);
        assert_eq!(admission.free_mib, Some(6000));
        assert_eq!(admission.waited_for, Some(WaitReason::Vram));
        assert_eq!(reasons, vec![WaitReason::Vram]);
        assert_eq!(readings.get(), 3);
    }

    #[test]
    fn queued_request_gets_the_slot_when_it_frees() {
        let prefix = prefix("queue");
        let held = try_acquire(&prefix, 1).unwrap().unwrap();
        let (tx, rx) = mpsc::channel();
        let p = prefix.to_path_buf();
        let waiter = std::thread::spawn(move || {
            let mut reasons = Vec::new();
            let admission = acquire(
                &fast(1, 0, &p),
                &mut no_vram(),
                || false,
                |r| {
                    reasons.push(r);
                    let _ = tx.send(());
                },
            )
            .unwrap();
            (
                admission.slot.index,
                admission.waited,
                admission.waited_for,
                reasons,
            )
        });
        rx.recv_timeout(Duration::from_secs(5))
            .expect("waiter queued");
        std::thread::sleep(Duration::from_millis(50));
        drop(held);
        let (index, waited, waited_for, reasons) = waiter.join().unwrap();
        assert_eq!(index, 1);
        assert!(waited >= Duration::from_millis(50), "{waited:?}");
        assert_eq!(waited_for, Some(WaitReason::Slot));
        assert_eq!(reasons, vec![WaitReason::Slot]);
    }

    #[test]
    fn queued_request_is_cancellable() {
        let prefix = prefix("cancel");
        let _held = try_acquire(&prefix, 1).unwrap().unwrap();
        let flag = Arc::new(AtomicBool::new(false));
        let f = Arc::clone(&flag);
        let p = prefix.to_path_buf();
        let waiter = std::thread::spawn(move || {
            acquire(
                &fast(1, 0, &p),
                &mut no_vram(),
                || f.load(Ordering::SeqCst),
                |_| {},
            )
        });
        std::thread::sleep(Duration::from_millis(30));
        flag.store(true, Ordering::SeqCst);
        match waiter.join().unwrap() {
            Err(AcquireError::Cancelled { waiting_for, .. }) => {
                assert_eq!(waiting_for, WaitReason::Slot)
            }
            other => panic!("expected Cancelled, got {other:?}"),
        }
    }

    #[test]
    fn deadline_times_out_on_slot_and_on_vram() {
        let prefix = prefix("deadline");
        let held = try_acquire(&prefix, 1).unwrap().unwrap();
        let mut request = fast(1, 0, &prefix);
        request.deadline = Some(Instant::now() + Duration::from_millis(40));
        match acquire(&request, &mut no_vram(), || false, |_| {}) {
            Err(AcquireError::TimedOut {
                waiting_for,
                waited,
                ..
            }) => {
                assert_eq!(waiting_for, WaitReason::Slot);
                assert!(waited >= Duration::from_millis(35), "{waited:?}");
            }
            other => panic!("expected TimedOut, got {other:?}"),
        }
        drop(held);
        let mut request = fast(1, 4000, &prefix);
        request.deadline = Some(Instant::now() + Duration::from_millis(40));
        let mut low = || Some(100u64);
        match acquire(&request, &mut low, || false, |_| {}) {
            Err(AcquireError::TimedOut {
                waiting_for,
                free_mib,
                ..
            }) => {
                assert_eq!(waiting_for, WaitReason::Vram);
                assert_eq!(free_mib, Some(100));
            }
            other => panic!("expected TimedOut, got {other:?}"),
        }
        // The slot held during the VRAM wait was released with the error.
        assert!(try_acquire(&prefix, 1).unwrap().is_some());
    }

    #[test]
    fn interoperates_with_the_flock_command() {
        let available = std::process::Command::new("flock")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success());
        if !available {
            return; // util-linux flock(1) not installed
        }
        let prefix = prefix("flock-cli");
        let held = try_acquire(&prefix, 1).unwrap().unwrap();
        let busy = std::process::Command::new("flock")
            .args(["-n", held.path.to_str().unwrap(), "true"])
            .status()
            .unwrap();
        assert!(!busy.success(), "flock(1) must see our slot as taken");
        drop(held);
        let free = std::process::Command::new("flock")
            .args(["-n", lock_path(&prefix, 1).to_str().unwrap(), "true"])
            .status()
            .unwrap();
        assert!(free.success(), "flock(1) must get the released slot");
        // And the other way round: a slot flock(1) holds is taken for us.
        let mut child = std::process::Command::new("flock")
            .args([lock_path(&prefix, 1).to_str().unwrap(), "sleep", "5"])
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while try_acquire(&prefix, 1).unwrap().is_some() {
            assert!(Instant::now() < deadline, "flock(1) never took the slot");
            std::thread::sleep(Duration::from_millis(10));
        }
        let _ = child.kill();
        let _ = child.wait();
    }
}
