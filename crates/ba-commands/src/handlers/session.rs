//! The session's idle clock and the facts the daemon records about itself for `session.info`.
//! The session commands themselves are `crate::native_core_ops::session`.

pub use crate::native_core_ops::session::{
    BinarySessionInfo, active_scene_name, cached_sequence_digest, capture_status_snapshot,
    saved_file_state, session_info_binary,
};

use serde_json::{Value, json};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

/// Milliseconds on [`clock`] when this session last finished work for a client.
static LAST_WORK_MS: AtomicU64 = AtomicU64::new(0);

/// Threads running work for a client right now (the actor's command or job). A
/// client asking meanwhile is told the session is not idle: a render that has been
/// running for minutes is not an idle session holding the GPU.
static WORKING: Mutex<Vec<ThreadId>> = Mutex::new(Vec::new());

fn clock() -> &'static Instant {
    static CLOCK: OnceLock<Instant> = OnceLock::new();
    CLOCK.get_or_init(Instant::now)
}

fn now_ms() -> u64 {
    clock().elapsed().as_millis() as u64
}

/// Note that the session last finished work for a client: a command ran on the actor
/// or a job finished. The daemon's idle shutdown and `idle_seconds` measure from here.
///
/// Liveness and monitoring calls are deliberately not work: `session.ping`,
/// `config.get` and `job.*` are answered on the control plane and
/// never reach this, so polling `ba daemon status` / `ba daemon list` neither keeps
/// an unused session (and its VRAM) alive nor reports it as freshly used.
pub fn mark_work() {
    LAST_WORK_MS.store(now_ms(), Ordering::SeqCst);
}

/// Work started on this thread: a command or a job. `idle_seconds` reads 0 for as
/// long as it runs, and after it finishes the idle window starts at that moment.
pub fn work_started() {
    WORKING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(std::thread::current().id());
}

/// The work `work_started` announced on this thread finished.
pub fn work_finished() {
    mark_work();
    let me = std::thread::current().id();
    let mut working = WORKING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(index) = working.iter().position(|id| *id == me) {
        working.remove(index);
    }
}

fn busy_elsewhere() -> bool {
    let me = std::thread::current().id();
    WORKING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|id| *id != me)
}

/// Whether a command or job is running on a thread other than the caller's.
pub fn working() -> bool {
    busy_elsewhere()
}

/// How long this session has been idle: no command and no job since then, and 0 while
/// one is running (the thread running it reports the gap before it, so `session.info`
/// still answers how long it had been unused).
pub fn idle_for() -> Duration {
    if busy_elsewhere() {
        return Duration::ZERO;
    }
    Duration::from_millis(now_ms().saturating_sub(LAST_WORK_MS.load(Ordering::SeqCst)))
}

/// [`idle_for`] in seconds, rounded like `uptime_s`.
pub fn idle_seconds() -> f64 {
    (idle_for().as_secs_f64() * 1000.0).round() / 1000.0
}

/// The network filesystem the daemon's runtime folder is on, when it is one (set at start).
static RUNTIME_FS: OnceLock<Option<String>> = OnceLock::new();

/// Record the network filesystem the runtime folder is on (None: a local one), for session.info.
pub fn set_runtime_fs(fs: Option<String>) {
    let _ = RUNTIME_FS.set(fs);
}

/// The network filesystem [`set_runtime_fs`] recorded, if it recorded one.
pub fn runtime_fs() -> Option<&'static str> {
    RUNTIME_FS.get().and_then(|fs| fs.as_deref())
}

// The cache belongs to the author, not the last renderer to report GPU state.
static CACHE_FALLBACK: OnceLock<Value> = OnceLock::new();

/// Record that the cache moved to `root` and why, for session.info.
pub fn set_cache_fallback(root: &Path, reason: String) {
    let _ = CACHE_FALLBACK.set(json!({"root":root,"reason":reason}));
}

/// What [`set_cache_fallback`] recorded: `{root, reason}`.
pub fn cache_fallback() -> Option<&'static Value> {
    CACHE_FALLBACK.get()
}

/// Map a native engine error to the protocol error type.
pub fn map_shim_err(e: ba_core::dom::ShimError) -> ba_core::engine_abi::CommandError {
    e.command_error()
}

/// Point the fresh scene's Cycles device at the GPU when this session has one
/// ready or a lazy Metal renderer is configured on macOS.
pub fn init_scene_device(
    engine: &mut ba_core::dom::NativeEngine,
    config: &ba_core::engine_abi::BaConfig,
) -> Result<(), ba_core::engine_abi::CommandError> {
    super::render::init_scene_device(engine, config)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn work_on_another_thread_reads_as_not_idle() {
        std::thread::scope(|scope| {
            let (started, ready) = std::sync::mpsc::channel();
            let (finish, done) = std::sync::mpsc::channel::<()>();
            scope.spawn(move || {
                work_started();
                started.send(()).unwrap();
                let _ = done.recv();
                work_finished();
            });
            ready.recv().unwrap();
            assert!(working());
            assert_eq!(idle_for(), Duration::ZERO);
            finish.send(()).unwrap();
        });
        assert!(idle_seconds() >= 0.0);
    }
}
