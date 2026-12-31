//! Cross-language engine -> pure-Blood GPU solver hook.
//!
//! The Blood supervisor installs one process-wide C ABI callback through
//! `ba_eng_install_gpu_hook`. Rust engine code calls it synchronously with
//! packed little-endian BGPU v1 payloads and receives the callback's output
//! buffer.

use std::cell::Cell;
use std::sync::{Condvar, Mutex, PoisonError};

pub use super::cp_hook::WriteOutFn;

/// GPU solver hook callback ABI.
pub type GpuHookFn = unsafe extern "C" fn(
    ctx: u64,
    op: u32,
    in_ptr: *const u8,
    in_len: usize,
    write_out: WriteOutFn,
    write_ctx: u64,
) -> i32;

pub const GPU_NOOP: u32 = 0;
pub const GPU_RELEASE_IDLE: u32 = 1;
pub const GPU_PROBE: u32 = 2;
pub const GPU_BAKE_RUN: u32 = 10;
pub const GPU_BAKE_VALIDATE: u32 = 11;
pub const GPU_REMESH_RUN: u32 = 20;
pub const GPU_REMESH_ADAPTIVE: u32 = 21;
pub const GPU_REMESH_BOOLEAN: u32 = 22;
pub const GPU_REMESH_DECIMATE: u32 = 23;
pub const GPU_REMESH_CHECK_CLOSED: u32 = 24;
pub const GPU_REMESH_VALIDATE: u32 = 25;
pub const GPU_REMESH_REPAIR: u32 = 26;
pub const GPU_REMESH_CHAMFER: u32 = 27;
pub const GPU_RIGID_ESTIMATE: u32 = 30;
pub const GPU_RIGID_SOLVE: u32 = 31;
pub const GPU_RIGID_CONVEX_HULL: u32 = 32;

pub const RC_OK: i32 = 0;
pub const RC_ERR: i32 = 1;
pub const RC_NO_GPU: i32 = 2;
pub const RC_INTERNAL: i32 = -1;

pub mod bake;
mod loader;
pub mod remesh;
pub mod rigid;
mod wire;

struct HookState {
    cb: Option<(GpuHookFn, u64)>,
    in_flight: usize,
    draining: usize,
}

static HOOK: Mutex<HookState> = Mutex::new(HookState {
    cb: None,
    in_flight: 0,
    draining: 0,
});
static HOOK_COND: Condvar = Condvar::new();

thread_local! {
    static LOCAL_DEPTH: Cell<usize> = const { Cell::new(0) };
}

struct CallGuard;

impl Drop for CallGuard {
    fn drop(&mut self) {
        LOCAL_DEPTH.with(|depth| depth.set(depth.get().saturating_sub(1)));
        let mut state = HOOK.lock().unwrap_or_else(PoisonError::into_inner);
        state.in_flight = state.in_flight.saturating_sub(1);
        if state.draining > 0 {
            HOOK_COND.notify_all();
        }
    }
}

/// Install or clear the GPU solver callback. Waits for in-flight calls on
/// other threads before returning so the old callback can be retired safely.
///
/// # Safety
/// When `Some((cb, ctx))` is supplied, `cb` must be a valid, thread-safe,
/// non-unwinding C-ABI `GpuHookFn` and `ctx` must satisfy `cb`'s preconditions
/// and remain valid for concurrent calls until a subsequent `install` returns
/// `Ok(())`. `cb` may only invoke `write_out` synchronously with valid
/// readable slices. This function must not be called from inside an active
/// callback: doing so returns `Err` without modifying the installed hook.
pub unsafe fn install(cb: Option<(GpuHookFn, u64)>) -> Result<(), &'static str> {
    if LOCAL_DEPTH.with(Cell::get) > 0 {
        return Err("cannot install or clear GPU solver hook from inside an active callback");
    }
    let mut state = HOOK.lock().unwrap_or_else(PoisonError::into_inner);
    state.cb = cb;
    if state.in_flight > 0 {
        state.draining = state.draining.saturating_add(1);
        while state.in_flight > 0 {
            state = HOOK_COND.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
        state.draining = state.draining.saturating_sub(1);
        if state.draining == 0 {
            HOOK_COND.notify_all();
        }
    }
    Ok(())
}

/// Install the callback only when no hook is already present.
///
/// # Safety
/// `cb` must carry the same validity, thread-safety, non-unwinding and
/// lifetime guarantees described on [`install`].
pub(crate) unsafe fn install_if_absent(cb: (GpuHookFn, u64)) -> bool {
    let mut state = HOOK.lock().unwrap_or_else(PoisonError::into_inner);
    if state.cb.is_none() {
        state.cb = Some(cb);
        true
    } else {
        false
    }
}

/// Whether a GPU solver callback is currently installed.
pub fn is_installed() -> bool {
    HOOK.lock().unwrap_or_else(PoisonError::into_inner).cb.is_some()
}

unsafe extern "C" fn write_out_vec(write_ctx: u64, ptr: *const u8, len: usize) {
    if write_ctx == 0 || len == 0 || ptr.is_null() || len > isize::MAX as usize {
        return;
    }
    // SAFETY: `write_ctx` points to a stack-local `Vec<u8>` owned exclusively by
    // `call` for the synchronous duration of the callback, and `ptr..ptr+len`
    // is readable per the callback ABI.
    unsafe {
        let dst = &mut *(write_ctx as usize as *mut Vec<u8>);
        let src = std::slice::from_raw_parts(ptr, len);
        dst.extend_from_slice(src);
    }
}

/// Invoke the installed GPU solver hook. Returns `None` when no callback is installed.
pub fn call(op: u32, input: &[u8]) -> Option<(i32, Vec<u8>)> {
    let (cb, ctx) = {
        let mut state = HOOK.lock().unwrap_or_else(PoisonError::into_inner);
        let local = LOCAL_DEPTH.with(Cell::get);
        if local == 0 {
            while state.draining > 0 {
                state = HOOK_COND.wait(state).unwrap_or_else(PoisonError::into_inner);
            }
        }
        let hook = state.cb?;
        state.in_flight = state.in_flight.saturating_add(1);
        hook
    };
    LOCAL_DEPTH.with(|depth| depth.set(depth.get().saturating_add(1)));
    let _guard = CallGuard;
    let mut out = Vec::new();
    let out_ptr = (&mut out as *mut Vec<u8>) as usize as u64;
    let in_ptr = if input.is_empty() {
        std::ptr::null()
    } else {
        input.as_ptr()
    };
    // SAFETY: the installed callback must be a valid C ABI function pointer that
    // stays live until uninstalled; `in_ptr` covers `input.len()` bytes and
    // `out` lives until the call returns.
    let rc = unsafe { cb(ctx, op, in_ptr, input.len(), write_out_vec, out_ptr) };
    Some((rc, out))
}

/// Error returned when no GPU adapter is available for a solver request.
#[derive(Debug, Clone)]
pub struct GpuUnavailable(pub String);

impl std::fmt::Display for GpuUnavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for GpuUnavailable {}

/// Capability summary returned by `GPU_PROBE`.
#[derive(Debug, Clone)]
pub struct ProbeInfo {
    pub available: bool,
    pub backend: u8,
    pub max_buffer_size: u64,
    pub max_storage_buffers: u32,
    pub max_wg_storage: u32,
    pub max_wg_invocations: u32,
    pub max_wg_per_dim: u32,
    pub adapter: String,
}

/// Ensure a GPU solver hook is installed.
///
/// An already-installed host hook is always preserved. Otherwise the loader
/// tries the configured hook library, a sibling `ba_gpu` library beside this
/// image, and finally (in tests / `test-hooks`) builds the Blood cdylib.
pub fn ensure() -> anyhow::Result<()> {
    if is_installed() {
        return Ok(());
    }
    loader::ensure_loaded().map_err(|err| anyhow::anyhow!("{err}"))?;
    if is_installed() {
        return Ok(());
    }
    Err(anyhow::anyhow!("GPU solver hook is not installed"))
}

pub(crate) fn invoke(op: u32, input: &[u8]) -> anyhow::Result<Vec<u8>> {
    if !is_installed() {
        ensure()?;
    }
    let (rc, out) =
        call(op, input).ok_or_else(|| anyhow::anyhow!("GPU solver hook is not installed"))?;
    let message = || String::from_utf8_lossy(&out).into_owned();
    match rc {
        RC_OK => Ok(out),
        RC_NO_GPU => Err(GpuUnavailable(message()).into()),
        _ => Err(anyhow::anyhow!(message())),
    }
}

/// Ask the installed hook to release idle GPU resources. Does not load a hook.
pub fn release_idle() {
    if is_installed() {
        let _ = call(GPU_RELEASE_IDLE, &[]);
    }
}

/// Query adapter capabilities through the installed hook.
pub fn probe() -> anyhow::Result<ProbeInfo> {
    let out = invoke(GPU_PROBE, &[])?;
    let mut reader = wire::Reader::new_with_header(&out)?;
    let available = reader.read_bool()?;
    let backend = reader.read_u8()?;
    let max_buffer_size = reader.read_u64()?;
    let max_storage_buffers = reader.read_u32()?;
    let max_wg_storage = reader.read_u32()?;
    let max_wg_invocations = reader.read_u32()?;
    let max_wg_per_dim = reader.read_u32()?;
    let adapter = reader.read_str()?;
    reader.finish()?;
    Ok(ProbeInfo {
        available,
        backend,
        max_buffer_size,
        max_storage_buffers,
        max_wg_storage,
        max_wg_invocations,
        max_wg_per_dim,
        adapter,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::thread;

    static TEST_SERIAL: Mutex<()> = Mutex::new(());

    fn wait_for_draining(done: &mpsc::Receiver<()>) {
        loop {
            match done.try_recv() {
                Ok(()) => panic!("hook install returned while a call was still in flight"),
                Err(mpsc::TryRecvError::Disconnected) => {
                    panic!("hook install thread exited before completing")
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
            let state = HOOK.lock().unwrap_or_else(PoisonError::into_inner);
            if state.draining > 0 {
                return;
            }
            drop(state);
            thread::yield_now();
        }
    }

    #[test]
    fn install_none_waits_for_in_flight_call() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        struct BlockState {
            entered: mpsc::Sender<()>,
            release: Mutex<mpsc::Receiver<()>>,
        }
        unsafe extern "C" fn block_cb(
            ctx: u64,
            _op: u32,
            _in_ptr: *const u8,
            _in_len: usize,
            _write_out: WriteOutFn,
            _write_ctx: u64,
        ) -> i32 {
            // SAFETY: `ctx` is the address of `BlockState` in the calling test
            // frame, which outlives this synchronous callback.
            let state = unsafe { &*(ctx as usize as *const BlockState) };
            let _ = state.entered.send(());
            state
                .release
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .recv()
                .unwrap();
            RC_OK
        }
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let state = BlockState {
            entered: entered_tx,
            release: Mutex::new(release_rx),
        };
        let state_addr = (&state as *const BlockState) as usize as u64;
        unsafe { install(Some((block_cb, state_addr))).unwrap() };
        thread::scope(|scope| {
            let call_thread = scope.spawn(|| call(0, &[]));
            entered_rx.recv().unwrap();
            let (done_tx, done_rx) = mpsc::channel();
            let install_thread = scope.spawn(move || {
                unsafe { install(None).unwrap() };
                let _ = done_tx.send(());
            });
            wait_for_draining(&done_rx);
            let _ = release_tx.send(());
            install_thread.join().unwrap();
            let joined = call_thread.join().unwrap();
            assert_eq!(joined.map(|(rc, _)| rc), Some(RC_OK));
        });
        assert!(!is_installed());
        let state = HOOK.lock().unwrap_or_else(PoisonError::into_inner);
        assert_eq!(state.in_flight, 0);
    }

    #[test]
    fn reentrant_call_bypasses_draining_and_does_not_deadlock() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        struct OuterState {
            entered: mpsc::Sender<()>,
            proceed: Mutex<mpsc::Receiver<()>>,
            inner_ok: AtomicBool,
        }
        unsafe extern "C" fn inner_cb(
            ctx: u64,
            _op: u32,
            _in_ptr: *const u8,
            _in_len: usize,
            _write_out: WriteOutFn,
            _write_ctx: u64,
        ) -> i32 {
            // SAFETY: `ctx` is the address of an `AtomicUsize` in the calling
            // test frame, which outlives this synchronous callback.
            let counter = unsafe { &*(ctx as usize as *const AtomicUsize) };
            counter.fetch_add(1, Ordering::SeqCst);
            RC_OK
        }
        unsafe extern "C" fn outer_cb(
            ctx: u64,
            _op: u32,
            _in_ptr: *const u8,
            _in_len: usize,
            _write_out: WriteOutFn,
            _write_ctx: u64,
        ) -> i32 {
            // SAFETY: `ctx` is the address of `OuterState` in the calling test
            // frame, which outlives this synchronous callback.
            let state = unsafe { &*(ctx as usize as *const OuterState) };
            let _ = state.entered.send(());
            state
                .proceed
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .recv()
                .unwrap();
            let ok = call(0, &[]).is_some_and(|(rc, _)| rc == RC_OK);
            state.inner_ok.store(ok, Ordering::SeqCst);
            RC_OK
        }
        let (entered_tx, entered_rx) = mpsc::channel();
        let (proceed_tx, proceed_rx) = mpsc::channel();
        let outer = OuterState {
            entered: entered_tx,
            proceed: Mutex::new(proceed_rx),
            inner_ok: AtomicBool::new(false),
        };
        let inner_calls = AtomicUsize::new(0);
        let outer_addr = (&outer as *const OuterState) as usize as u64;
        unsafe { install(Some((outer_cb, outer_addr))).unwrap() };
        thread::scope(|scope| {
            let call_thread = scope.spawn(|| call(0, &[]));
            entered_rx.recv().unwrap();
            let inner_addr = (&inner_calls as *const AtomicUsize) as usize as u64;
            let (done_tx, done_rx) = mpsc::channel();
            let install_thread = scope.spawn(move || {
                unsafe { install(Some((inner_cb, inner_addr))).unwrap() };
                let _ = done_tx.send(());
            });
            wait_for_draining(&done_rx);
            let _ = proceed_tx.send(());
            install_thread.join().unwrap();
            let joined = call_thread.join().unwrap();
            assert_eq!(joined.map(|(rc, _)| rc), Some(RC_OK));
        });
        assert!(outer.inner_ok.load(Ordering::SeqCst));
        assert_eq!(inner_calls.load(Ordering::SeqCst), 1);
        assert!(is_installed());
        unsafe { install(None).unwrap() };
    }

    #[test]
    fn concurrent_callbacks_calling_install_both_fail_without_deadlock() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        struct InstallAttemptState {
            both_active: std::sync::Barrier,
            results: Mutex<Vec<Result<(), &'static str>>>,
        }
        unsafe extern "C" fn attempt_cb(
            ctx: u64,
            _op: u32,
            _in_ptr: *const u8,
            _in_len: usize,
            _write_out: WriteOutFn,
            _write_ctx: u64,
        ) -> i32 {
            // SAFETY: `ctx` is the address of `InstallAttemptState` in the calling
            // test frame, which outlives this synchronous callback.
            let state = unsafe { &*(ctx as usize as *const InstallAttemptState) };
            state.both_active.wait();
            // SAFETY: clearing the hook is always a valid request; the callback
            // itself is what must not be reinstalled here.
            let result = unsafe { install(None) };
            state
                .results
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(result);
            RC_OK
        }
        let state = InstallAttemptState {
            both_active: std::sync::Barrier::new(2),
            results: Mutex::new(Vec::new()),
        };
        let state_addr = (&state as *const InstallAttemptState) as usize as u64;
        unsafe { install(Some((attempt_cb, state_addr))).unwrap() };
        thread::scope(|scope| {
            let first = scope.spawn(|| call(0, &[]));
            let second = scope.spawn(|| call(0, &[]));
            assert_eq!(first.join().unwrap().map(|(rc, _)| rc), Some(RC_OK));
            assert_eq!(second.join().unwrap().map(|(rc, _)| rc), Some(RC_OK));
        });
        let results = state
            .results
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        assert_eq!(results.len(), 2);
        for result in results.iter() {
            assert!(result.is_err());
        }
        drop(results);
        assert!(is_installed());
        unsafe { install(None).unwrap() };
        assert!(!is_installed());
    }
}
