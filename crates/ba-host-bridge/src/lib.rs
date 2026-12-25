//! Unified shared engine library (`libba_host_ffi` -> staged as `libba_ffi.{so,dylib}`).
//!
//! Re-exports the entire `ba-ffi` C ABI alongside the zero-JSON `ba_bridge_*`
//! C ABI consumed by pure-Blood `ba` and `ba-daemon` (`blood/ba_bridge/bridge.blood`).
//! Every entry point wraps its body in `catch_unwind` so no panic can cross FFI.

#![deny(unsafe_op_in_unsafe_fn)]

// Re-export every public item (including all `#[unsafe(no_mangle)]` C ABI
// functions) from `ba-ffi` so rustc's cdylib export list keeps them visible.
pub use ba_ffi::*;

mod cli;
mod common;
mod daemon;

pub use cli::*;
pub use common::*;
pub use daemon::*;

use std::cell::RefCell;
use std::panic::{AssertUnwindSafe, catch_unwind};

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

pub(crate) fn guard_i64(f: impl FnOnce() -> i64) -> i64 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(val) => val,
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

/// Convert a Blood `[u8]` `(ptr, len)` pair into a UTF-8 `&str`.
///
/// # Safety
/// When `len > 0`, `ptr` must be non-null and readable for `len` bytes.
pub(crate) unsafe fn str_arg<'a>(ptr: *const u8, len: usize) -> Result<&'a str, String> {
    let bytes = unsafe { bytes_arg(ptr, len) }?;
    std::str::from_utf8(bytes).map_err(|e| format!("invalid UTF-8 argument: {e}"))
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

/// Decode a BSL1 buffer into UTF-8 strings. An empty buffer decodes to `vec![]`.
pub(crate) fn decode_bsl(data: &[u8]) -> Result<Vec<String>, String> {
    if data.is_empty() {
        return Ok(Vec::new());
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
    Ok(out)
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

/// Return the byte length of the calling thread's output buffer.
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_out_len() -> u64 {
    guard_u64(|| {
        TLS_OUT
            .try_with(|b| b.borrow().len() as u64)
            .unwrap_or(0)
    })
}

/// Copy up to `dst_len` bytes from the calling thread's output buffer into `dst_ptr`.
///
/// # Safety
/// When `dst_len > 0`, `dst_ptr` must be non-null and writable for `dst_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_out_copy(dst_ptr: *mut u8, dst_len: usize) -> u64 {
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
pub unsafe extern "C" fn ba_bridge_err_len() -> u64 {
    guard_u64(|| {
        TLS_ERR
            .try_with(|b| b.borrow().len() as u64)
            .unwrap_or(0)
    })
}

/// Copy up to `dst_len` bytes from the calling thread's error buffer into `dst_ptr`.
///
/// # Safety
/// When `dst_len > 0`, `dst_ptr` must be non-null and writable for `dst_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_err_copy(dst_ptr: *mut u8, dst_len: usize) -> u64 {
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
