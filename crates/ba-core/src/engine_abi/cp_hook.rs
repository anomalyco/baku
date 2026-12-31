//! Cross-language engine -> pure-Blood control-plane hook.
//!
//! The Blood supervisor installs one process-wide C ABI callback through
//! `ba_eng_install_cp_hook`. Rust engine code calls it synchronously with
//! packed little-endian payloads and receives the callback's output buffer.

use std::sync::{PoisonError, RwLock};

/// Callback the hook uses to append output bytes.
pub type WriteOutFn = unsafe extern "C" fn(write_ctx: u64, ptr: *const u8, len: usize);

/// Control-plane hook callback ABI.
pub type CpHookFn = unsafe extern "C" fn(
    ctx: u64,
    op: u32,
    in_ptr: *const u8,
    in_len: usize,
    write_out: WriteOutFn,
    write_ctx: u64,
) -> i32;

pub const CP_NOOP: u32 = 0;
pub const CP_SPEC_ADMIT: u32 = 1;
pub const CP_SPEC_VALIDATE_SCHEMA: u32 = 2;
pub const CP_SPEC_VALIDATE_BMESH_OP: u32 = 3;
pub const CP_SPEC_WRITES_SCENE: u32 = 4;
pub const CP_SPEC_CHECK_RESULT: u32 = 5;
pub const CP_SPEC_ADMIT_DESCRIBABLE: u32 = 6;
pub const CP_GPU_SLOT_ENQUEUE: u32 = 10;
pub const CP_GPU_SLOT_POLL: u32 = 11;
pub const CP_GPU_SLOT_CANCEL: u32 = 12;
pub const CP_GPU_SLOT_RELEASE: u32 = 13;
pub const CP_GPU_SLOT_RESERVE_UPDATE: u32 = 14;
pub const CP_GPU_SLOT_STATES: u32 = 15;
pub const CP_GPU_SLOT_VRAM_PRESSURE: u32 = 16;
pub const CP_GPU_SLOT_IDLE_REG: u32 = 17;
pub const CP_GPU_SLOT_IDLE_DROP: u32 = 18;
pub const CP_GPU_SLOT_IDLE_CHECK: u32 = 19;
pub const CP_GPU_GATE_ENTER: u32 = 20;
pub const CP_PERMIT_ACQUIRE: u32 = 21;
pub const CP_PERMIT_OP: u32 = 22;
pub const CP_SESSION_PROBE: u32 = 23;
pub const CP_PARK_QUERY: u32 = 24;
pub const CP_PARK_BEGIN: u32 = 25;
pub const CP_PARK_FINISH: u32 = 26;
pub const CP_PARK_ABORT: u32 = 27;
pub const CP_PARK_PREVIEWS: u32 = 28;
pub const CP_SHADER_CACHE: u32 = 29;
pub const CP_FARM_FOREGROUND: u32 = 30;
pub const CP_FARM_PUBLISH: u32 = 31;
pub const CP_TASKS_PRODUCER: u32 = 32;
pub const CP_BOOT_STAGE: u32 = 33;
pub const CP_RUNTIME_FS_NET: u32 = 34;
pub const CP_MEMORY_INFO: u32 = 35;

static HOOK: RwLock<Option<(CpHookFn, u64)>> = RwLock::new(None);

/// Install or clear the control-plane callback.
pub fn install(cb: Option<(CpHookFn, u64)>) {
    *HOOK.write().unwrap_or_else(PoisonError::into_inner) = cb;
}

/// Whether a control-plane callback is currently installed.
pub fn is_installed() -> bool {
    HOOK.read()
        .unwrap_or_else(PoisonError::into_inner)
        .is_some()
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

/// Invoke the installed control-plane hook. Returns `None` when no callback is installed.
pub fn call(op: u32, input: &[u8]) -> Option<(i32, Vec<u8>)> {
    let hook = *HOOK.read().unwrap_or_else(PoisonError::into_inner);
    let (cb, ctx) = hook?;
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

/// Append one `len: u32 LE + bytes` length-prefixed item.
pub fn push_lp(out: &mut Vec<u8>, bytes: &[u8]) {
    let len = u32::try_from(bytes.len()).expect("lp slice exceeds u32::MAX");
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(bytes);
}

/// Append one `len: u32 LE + UTF-8 bytes` length-prefixed string.
pub fn push_lp_str(out: &mut Vec<u8>, value: &str) {
    push_lp(out, value.as_bytes());
}

/// Read one `len: u32 LE` length-prefixed slice and return `(item, rest)`.
pub fn read_lp(data: &[u8]) -> Result<(&[u8], &[u8]), String> {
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
pub fn encode_bsl<I, S>(items: I) -> Result<Vec<u8>, String>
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
pub fn decode_bsl_prefix(data: &[u8]) -> Result<(Vec<String>, &[u8]), String> {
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
pub fn decode_bsl(data: &[u8]) -> Result<Vec<String>, String> {
    decode_bsl_prefix(data).map(|(items, _)| items)
}
