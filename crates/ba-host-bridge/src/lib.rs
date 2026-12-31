//! Unified shared engine library (`libba_host_ffi` -> staged as `libba_ffi.{so,dylib}`).
//!
//! Re-exports the entire `ba-ffi` C ABI alongside the 19 stateless, packed-LE
//! binary `extern "C"` entrypoints declared in `blood/ba_bridge/bridge.blood`.
//! Every entry point wraps its body in `catch_unwind` so no panic can cross FFI.

#![deny(unsafe_op_in_unsafe_fn)]

// Re-export every public item (including all `#[unsafe(no_mangle)]` C ABI
// functions) from `ba-ffi` so rustc's cdylib export list keeps them visible.
pub use ba_ffi::*;

pub(crate) mod actor_support;
pub(crate) mod bku2_ext;
pub(crate) mod bku2_session;
mod common;
pub(crate) mod engine_ops;
mod engine_tools;
#[cfg(feature = "farm")]
pub(crate) mod farm_client;
#[cfg(feature = "farm")]
pub(crate) mod farm_engine;
#[cfg(feature = "farm")]
pub(crate) mod gpu_probe;
mod renderer;
#[cfg(feature = "farm")]
pub(crate) mod service_ops;
pub(crate) mod support;
mod wire_min;

use std::cell::RefCell;
use std::panic::{AssertUnwindSafe, catch_unwind};
pub(crate) use support::{
    ServerOptions, cycles_runtime, install_build_identity, runtime_dir_error,
};

thread_local! {
    static TLS_OUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static TLS_ERR: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn clear_tls() {
    let _ = TLS_OUT.try_with(|b| b.borrow_mut().clear());
    let _ = TLS_ERR.try_with(|b| b.borrow_mut().clear());
}

pub(crate) fn set_out(bytes: impl AsRef<[u8]>) {
    let data = bytes.as_ref();
    let _ = TLS_OUT.try_with(|b| {
        let mut buf = b.borrow_mut();
        buf.clear();
        buf.extend_from_slice(data);
    });
}

pub(crate) fn set_out_vec(bytes: Vec<u8>) {
    let _ = TLS_OUT.try_with(|b| {
        *b.borrow_mut() = bytes;
    });
}

pub(crate) fn set_err(msg: impl AsRef<[u8]>) {
    let data = msg.as_ref();
    let _ = TLS_ERR.try_with(|b| {
        let mut buf = b.borrow_mut();
        buf.clear();
        buf.extend_from_slice(data);
    });
}

pub(crate) fn set_err_vec(bytes: Vec<u8>) {
    let _ = TLS_ERR.try_with(|b| {
        *b.borrow_mut() = bytes;
    });
}

fn record_panic(payload: Box<dyn std::any::Any + Send>) {
    if let Err(nested) = catch_unwind(AssertUnwindSafe(|| {
        let msg = if let Some(s) = payload.downcast_ref::<&str>() {
            format!("bridge panic: {s}")
        } else if let Some(s) = payload.downcast_ref::<String>() {
            format!("bridge panic: {s}")
        } else {
            "bridge panic".to_owned()
        };
        set_err(msg);
        drop(payload);
    })) {
        std::mem::forget(nested);
    }
}

pub(crate) fn guard_i32(f: impl FnOnce() -> i32) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            -1
        }
    }
}

pub(crate) fn guard_u64(f: impl FnOnce() -> u64) -> u64 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(val) => val,
        Err(payload) => {
            record_panic(payload);
            0
        }
    }
}

pub(crate) fn guard_unit(f: impl FnOnce()) {
    if let Err(payload) = catch_unwind(AssertUnwindSafe(f)) {
        record_panic(payload);
    }
}

/// Convert a Blood `[u8]` `(ptr, len)` pair into a Rust slice.
/// Treats `(null, 0)` (and any `len == 0`) as `&[]`.
///
/// # Safety
/// When `len > 0`, `ptr` must be non-null and readable for `len` bytes.
pub(crate) unsafe fn bytes_arg<'a>(ptr: *const u8, len: usize) -> Result<&'a [u8], String> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err("null slice pointer with non-zero length".into());
    }
    if len > isize::MAX as usize {
        return Err("slice length overflow".into());
    }
    // SAFETY: checked non-null and `len <= isize::MAX`; caller guarantees readability.
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

/// Read one `len: u32 LE` length-prefixed slice and return `(item, rest)`.
pub(crate) fn read_lp(data: &[u8]) -> Result<(&[u8], &[u8]), String> {
    if data.len() < 4 {
        return Err("truncated length-prefixed item header".into());
    }
    let len = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
    let end = 4usize
        .checked_add(len)
        .ok_or("length-prefixed item overflow")?;
    if end > data.len() {
        return Err("truncated length-prefixed item payload".into());
    }
    Ok((&data[4..end], &data[end..]))
}

/// Encode items in packed little-endian BSL1 format:
/// `count: u32 LE`, then `count` items of `(len: u32 LE, bytes: [u8; len])`.
pub(crate) fn encode_bsl<I, S>(items: I) -> Result<Vec<u8>, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<[u8]>,
{
    let mut out = Vec::new();
    out.extend_from_slice(&0u32.to_le_bytes());
    let mut count: u32 = 0;
    for item in items {
        let bytes = item.as_ref();
        let len = u32::try_from(bytes.len()).map_err(|_| "BSL1 item exceeds u32::MAX")?;
        count = count
            .checked_add(1)
            .ok_or_else(|| "BSL1 item count exceeds u32::MAX".to_owned())?;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(bytes);
    }
    out[..4].copy_from_slice(&count.to_le_bytes());
    Ok(out)
}

/// Decode a BSL1 prefix into UTF-8 strings and return the trailing bytes.
pub(crate) fn decode_bsl_prefix(data: &[u8]) -> Result<(Vec<String>, &[u8]), String> {
    if data.is_empty() {
        return Ok((Vec::new(), &[]));
    }
    if data.len() < 4 {
        return Err("truncated BSL1 header".into());
    }
    let count = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
    let mut pos = 4usize;
    let mut out = Vec::with_capacity(count.min((data.len() - 4) / 4));
    for _ in 0..count {
        let end_len = pos.checked_add(4).ok_or("BSL1 offset overflow")?;
        if end_len > data.len() {
            return Err("truncated BSL1 item length".into());
        }
        let len = u32::from_le_bytes(data[pos..end_len].try_into().unwrap()) as usize;
        pos = end_len;
        let end_data = pos.checked_add(len).ok_or("BSL1 item length overflow")?;
        if end_data > data.len() {
            return Err("truncated BSL1 item payload".into());
        }
        let s = std::str::from_utf8(&data[pos..end_data])
            .map_err(|e| format!("invalid UTF-8 in BSL1 item: {e}"))?;
        out.push(s.to_owned());
        pos = end_data;
    }
    Ok((out, &data[pos..]))
}

/// Decode a BSL1 buffer into UTF-8 strings. An empty buffer decodes to `vec![]`.
pub(crate) fn decode_bsl(data: &[u8]) -> Result<Vec<String>, String> {
    decode_bsl_prefix(data).map(|(items, _)| items)
}

/// Decode a BSL1 key/value map (`2*N` items `[k0, v0, k1, v1, ...]`).
pub(crate) fn decode_bsl_kv(data: &[u8]) -> Result<Vec<(String, String)>, String> {
    let items = decode_bsl(data)?;
    if !items.len().is_multiple_of(2) {
        return Err(format!(
            "BSL1 key/value map must have an even item count, got {}",
            items.len()
        ));
    }
    let mut iter = items.into_iter();
    let mut pairs = Vec::with_capacity(iter.len() / 2);
    while let (Some(k), Some(v)) = (iter.next(), iter.next()) {
        pairs.push((k, v));
    }
    Ok(pairs)
}

fn finish_res(res: Result<Vec<u8>, String>) -> i32 {
    clear_tls();
    match res {
        Ok(out) => {
            set_out_vec(out);
            0
        }
        Err(e) => {
            set_err(e);
            -1
        }
    }
}

fn finish_reply(res: Result<engine_ops::OpReply, String>) -> i32 {
    clear_tls();
    match res {
        Ok(reply) => {
            set_out_vec(reply.out);
            reply.rc
        }
        Err(e) => {
            set_err(e);
            -1
        }
    }
}

// ---------------------------------------------------------------------------
// 1..4: Thread-local output / error buffer readers
// ---------------------------------------------------------------------------

/// Return the byte length of the calling thread's output buffer.
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_eng_out_len() -> u64 {
    guard_u64(|| TLS_OUT.try_with(|b| b.borrow().len() as u64).unwrap_or(0))
}

/// Copy up to `dst_len` bytes from the calling thread's output buffer into `dst_ptr`.
///
/// # Safety
/// When `dst_len > 0`, `dst_ptr` must be non-null and writable for `dst_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_eng_out_copy(dst_ptr: *mut u8, dst_len: usize) -> u64 {
    guard_u64(|| {
        if dst_len == 0 || dst_ptr.is_null() || dst_len > isize::MAX as usize {
            return 0;
        }
        TLS_OUT
            .try_with(|b| {
                let src = b.borrow();
                let n = src.len().min(dst_len);
                if n > 0 {
                    // SAFETY: `dst_ptr` is non-null, `n <= dst_len <= isize::MAX`,
                    // and `src` is a distinct TLS allocation.
                    let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr, n) };
                    dst.copy_from_slice(&src[..n]);
                }
                n as u64
            })
            .unwrap_or(0)
    })
}

/// Return the byte length of the calling thread's error buffer.
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_eng_err_len() -> u64 {
    guard_u64(|| TLS_ERR.try_with(|b| b.borrow().len() as u64).unwrap_or(0))
}

/// Copy up to `dst_len` bytes from the calling thread's error buffer into `dst_ptr`.
///
/// # Safety
/// When `dst_len > 0`, `dst_ptr` must be non-null and writable for `dst_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_eng_err_copy(dst_ptr: *mut u8, dst_len: usize) -> u64 {
    guard_u64(|| {
        if dst_len == 0 || dst_ptr.is_null() || dst_len > isize::MAX as usize {
            return 0;
        }
        TLS_ERR
            .try_with(|b| {
                let src = b.borrow();
                let n = src.len().min(dst_len);
                if n > 0 {
                    // SAFETY: `dst_ptr` is non-null, `n <= dst_len <= isize::MAX`,
                    // and `src` is a distinct TLS allocation.
                    let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr, n) };
                    dst.copy_from_slice(&src[..n]);
                }
                n as u64
            })
            .unwrap_or(0)
    })
}

// ---------------------------------------------------------------------------
// 5..14: Opaque EngineBox (main-thread-owned by Blood actor ONLY)
// ---------------------------------------------------------------------------

/// Create a new opaque `EngineBox` on the calling main thread.
///
/// # Safety
/// Must be called on the single main thread before spawning worker threads.
/// When `opts_len > 0`, `opts_ptr` must be non-null and readable for `opts_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_eng_new(opts_ptr: *const u8, opts_len: usize) -> u64 {
    guard_u64(|| {
        clear_tls();
        let kv = match unsafe { bytes_arg(opts_ptr, opts_len) }.and_then(decode_bsl_kv) {
            Ok(v) => v,
            Err(e) => {
                set_err(e);
                return 0;
            }
        };
        match engine_ops::eng_new(&kv, common::direct_abi_tag()) {
            Ok((handle, out)) => {
                set_out_vec(out);
                handle
            }
            Err(e) => {
                set_err(e);
                0
            }
        }
    })
}

/// Destroy an `EngineBox` created by `ba_eng_new`.
///
/// # Safety
/// `eng` must be `0` or a live handle returned by `ba_eng_new`, called on the owning main thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_eng_free(eng: u64) {
    guard_unit(|| {
        clear_tls();
        // SAFETY: caller transfers sole ownership of `eng`.
        unsafe { engine_ops::eng_free(eng) };
    })
}

/// Execute one synchronous command / panel / invoke / set_frame / farm_preflight on `eng`.
///
/// # Safety
/// `eng` must be a live `EngineBox` on the main thread; non-empty `(req_ptr, req_len)`
/// must be readable; non-zero `cancel_ptr` must be a live 4-byte-aligned `_Atomic uint32_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_eng_exec_cmd(
    eng: u64,
    req_ptr: *const u8,
    req_len: usize,
    cancel_ptr: u64,
) -> i32 {
    guard_i32(|| {
        clear_tls();
        let req = match unsafe { bytes_arg(req_ptr, req_len) } {
            Ok(b) => b,
            Err(e) => {
                set_err(e);
                return -1;
            }
        };
        // SAFETY: forwarded from caller preconditions.
        finish_res(unsafe { engine_ops::eng_exec_cmd(eng, req, cancel_ptr) })
    })
}

/// Execute one queued background job on `eng`.
///
/// # Safety
/// `eng` must be a live `EngineBox` on the main thread; non-empty `(job_ptr, job_len)`
/// must be readable; non-zero `cancel_ptr` and `progress_cb` must remain valid for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_eng_exec_job(
    eng: u64,
    job_ptr: *const u8,
    job_len: usize,
    cancel_ptr: u64,
    progress_cb: u64,
    progress_ctx: u64,
) -> i32 {
    guard_i32(|| {
        clear_tls();
        let job = match unsafe { bytes_arg(job_ptr, job_len) } {
            Ok(b) => b,
            Err(e) => {
                set_err(e);
                return -1;
            }
        };
        // SAFETY: forwarded from caller preconditions.
        finish_res(unsafe {
            engine_ops::eng_exec_job(eng, job, cancel_ptr, progress_cb, progress_ctx)
        })
    })
}

/// Execute one already-authenticated `BKU1` call on `eng`.
///
/// # Safety
/// `eng` must be a live `EngineBox` on the main thread; non-empty `(body_ptr, body_len)`
/// must be readable; non-zero `cancel_ptr` must be a live 4-byte-aligned `_Atomic uint32_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_eng_exec_bku1(
    eng: u64,
    op: u8,
    id: u32,
    body_ptr: *const u8,
    body_len: usize,
    cancel_ptr: u64,
) -> i32 {
    guard_i32(|| {
        clear_tls();
        let body = match unsafe { bytes_arg(body_ptr, body_len) } {
            Ok(b) => b,
            Err(e) => {
                set_err(e);
                return -1;
            }
        };
        // SAFETY: forwarded from caller preconditions.
        finish_res(unsafe { engine_ops::eng_exec_bku1(eng, op, id, body, cancel_ptr) })
    })
}

/// Execute one engine-side `BKU2` request on `eng`.
///
/// # Safety
/// `eng` must be a live `EngineBox` on the main thread; non-empty `(payload_ptr, payload_len)`
/// must be readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_eng_exec_bku2(
    eng: u64,
    kind: u32,
    payload_ptr: *const u8,
    payload_len: usize,
) -> i32 {
    guard_i32(|| {
        clear_tls();
        let payload = match unsafe { bytes_arg(payload_ptr, payload_len) } {
            Ok(b) => b,
            Err(e) => {
                set_err(e);
                return -1;
            }
        };
        // SAFETY: forwarded from caller preconditions.
        finish_reply(unsafe { engine_ops::eng_exec_bku2(eng, kind, payload) })
    })
}

/// Capture one observer sample on `eng`. Returns `0` on success, `1` on error (TLS `err` set).
///
/// # Safety
/// `eng` must be a live `EngineBox` on the main thread; non-empty `(read_ptr, read_len)`
/// must be readable; non-zero `cancel_ptr` must be a live 4-byte-aligned `_Atomic uint32_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_eng_observe(
    eng: u64,
    read_ptr: *const u8,
    read_len: usize,
    revision: u64,
    cancel_ptr: u64,
) -> i32 {
    guard_i32(|| {
        clear_tls();
        let read_bin = match unsafe { bytes_arg(read_ptr, read_len) } {
            Ok(b) => b,
            Err(e) => {
                set_err(e);
                return 1;
            }
        };
        // SAFETY: forwarded from caller preconditions.
        match unsafe { engine_ops::eng_observe(eng, read_bin, revision, cancel_ptr) } {
            Ok(out) => {
                set_out_vec(out);
                0
            }
            Err(e) => {
                set_err(e);
                1
            }
        }
    })
}

/// Execute an already-`dlopen`'d Blood plugin inside a checkpointed engine/overlay transaction.
///
/// # Safety
/// `eng` must be a live `EngineBox` on the main thread; non-empty `(plugin_ptr, plugin_len)`
/// must be readable; all non-zero function pointers inside `plugin_bin` must remain mapped.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_eng_run_blood(
    eng: u64,
    plugin_ptr: *const u8,
    plugin_len: usize,
) -> i32 {
    guard_i32(|| {
        clear_tls();
        let plugin_bin = match unsafe { bytes_arg(plugin_ptr, plugin_len) } {
            Ok(b) => b,
            Err(e) => {
                set_err(e);
                return -1;
            }
        };
        // SAFETY: forwarded from caller preconditions.
        finish_res(unsafe { engine_ops::eng_run_blood(eng, plugin_bin) })
    })
}

/// Run `render_executor::tick()` and `refresh_config()` on `eng`.
///
/// # Safety
/// `eng` must be a live `EngineBox` on the main thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_eng_tick(eng: u64) -> i32 {
    guard_i32(|| {
        clear_tls();
        // SAFETY: forwarded from caller preconditions.
        finish_res(unsafe { engine_ops::eng_tick(eng) })
    })
}

/// Execute a checkpoint/parking operation (`CKPT_*`).
///
/// # Safety
/// For `CKPT_RESTORE` and `CKPT_SAVE_COMMIT`, `eng` must be a live `EngineBox` on the main thread.
/// Non-empty `(args_ptr, args_len)` must be readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_eng_checkpoint(
    eng: u64,
    op: u32,
    args_ptr: *const u8,
    args_len: usize,
) -> i32 {
    guard_i32(|| {
        clear_tls();
        let args = match unsafe { bytes_arg(args_ptr, args_len) } {
            Ok(b) => b,
            Err(e) => {
                set_err(e);
                return -1;
            }
        };
        // SAFETY: forwarded from caller preconditions.
        finish_res(unsafe { engine_ops::eng_checkpoint(eng, op, args) })
    })
}

// ---------------------------------------------------------------------------
// 15..19: Stateless thread-safe helpers
// ---------------------------------------------------------------------------

/// Install or uninstall Blood-owned `job_cb` and `render_cb` callbacks.
///
/// # Safety
/// Non-zero `job_cb` and `render_cb` must be valid, thread-safe C ABI function pointers
/// matching `engine_ops::HookCb` that remain live until uninstalled.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_eng_install_hooks(job_cb: u64, render_cb: u64, ctx: u64) {
    guard_unit(|| {
        // SAFETY: forwarded from caller preconditions.
        unsafe { engine_ops::install_hooks(job_cb, render_cb, ctx) };
    })
}

/// Cancel the in-flight render (or everything when `stop_all != 0`).
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_eng_cancel_render(stop_all: u32) {
    guard_unit(|| {
        engine_ops::cancel_render(stop_all != 0);
    })
}

/// Stateless, thread-safe runtime metadata and utility helper (`RT_*`).
///
/// # Safety
/// Non-empty `(payload_ptr, payload_len)` must be readable. `RT_SEED_CYCLES_ENV`
/// must be called while the process is single-threaded.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_eng_runtime(
    op: u32,
    payload_ptr: *const u8,
    payload_len: usize,
) -> i32 {
    guard_i32(|| {
        clear_tls();
        let payload = match unsafe { bytes_arg(payload_ptr, payload_len) } {
            Ok(b) => b,
            Err(e) => {
                set_err(e);
                return -1;
            }
        };
        common::runtime_dispatch(op, payload)
    })
}

/// Run the isolated `--render-worker` child loop on the inherited socketpair (fd 0).
///
/// # Safety
/// Must be called on the main thread of a freshly spawned `--render-worker` process.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_eng_render_worker() -> i32 {
    guard_i32(|| {
        clear_tls();
        match engine_ops::render_worker() {
            Ok(()) => 0,
            Err(e) => {
                set_err(e);
                1
            }
        }
    })
}

// ---------------------------------------------------------------------------
// 19: Control-plane hook installation (Blood supervisor <-> engine cp_hook)
// ---------------------------------------------------------------------------

/// Install (or clear, when `cp_cb == 0`) the Blood control-plane callback.
///
/// # Safety
/// Non-zero `cp_cb` must be a valid, thread-safe C ABI function pointer matching
/// `ba_core::engine_abi::cp_hook::CpHookFn` that remains live until uninstalled.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_eng_install_cp_hook(cp_cb: u64, ctx: u64) {
    guard_unit(|| {
        let hook = if cp_cb == 0 {
            None
        } else {
            // SAFETY: caller guarantees `cp_cb` is a valid `CpHookFn`.
            let cb: ba_core::engine_abi::cp_hook::CpHookFn = unsafe {
                std::mem::transmute_copy::<usize, ba_core::engine_abi::cp_hook::CpHookFn>(
                    &(cp_cb as usize),
                )
            };
            Some((cb, ctx))
        };
        ba_core::engine_abi::cp_hook::install(hook);
    });
}

/// Install (or clear, when `gpu_cb == 0`) the Blood GPU callback.
///
/// # Safety
/// Non-zero `gpu_cb` must be a valid, thread-safe, non-unwinding C ABI function
/// pointer matching `ba_core::engine_abi::gpu_hook::GpuHookFn` that remains live
/// until uninstalled. `ctx` must satisfy the callback's preconditions and remain
/// valid for concurrent callback invocations until a subsequent installation.
/// Must not be called from inside an active GPU hook callback.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_eng_install_gpu_hook(gpu_cb: u64, ctx: u64) {
    guard_unit(|| {
        let hook = if gpu_cb == 0 {
            None
        } else {
            // SAFETY: caller guarantees `gpu_cb` is a valid `GpuHookFn`.
            let cb: ba_core::engine_abi::gpu_hook::GpuHookFn = unsafe {
                std::mem::transmute_copy::<usize, ba_core::engine_abi::gpu_hook::GpuHookFn>(
                    &(gpu_cb as usize),
                )
            };
            Some((cb, ctx))
        };
        // SAFETY: forwarded from caller preconditions.
        match unsafe { ba_core::engine_abi::gpu_hook::install(hook) } {
            Ok(()) => {}
            Err(msg) => set_err(msg),
        }
    });
}
