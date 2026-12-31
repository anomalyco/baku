//! Cross-language engine -> pure-Blood GPU solver hook.
//!
//! The Blood supervisor installs one process-wide C ABI callback through
//! `ba_eng_install_gpu_hook`. Rust engine code calls it synchronously with
//! packed little-endian BGPU v1 payloads and receives the callback's output
//! buffer.

use std::sync::{PoisonError, RwLock};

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
#[cfg(any(test, feature = "test-hooks"))]
mod loader;
pub mod remesh;
pub mod rigid;
mod wire;

static HOOK: RwLock<Option<(GpuHookFn, u64)>> = RwLock::new(None);

/// Install or clear the GPU solver callback.
pub fn install(cb: Option<(GpuHookFn, u64)>) {
    *HOOK.write().unwrap_or_else(PoisonError::into_inner) = cb;
}

/// Whether a GPU solver callback is currently installed.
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

/// Invoke the installed GPU solver hook. Returns `None` when no callback is installed.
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

/// Ensure a GPU solver hook is installed, loading the test cdylib when the
/// `test-hooks` feature (or unit tests) is active.
pub fn ensure() -> anyhow::Result<()> {
    if is_installed() {
        return Ok(());
    }
    #[cfg(any(test, feature = "test-hooks"))]
    {
        loader::ensure_loaded().map_err(|err| anyhow::anyhow!("{err}"))?;
    }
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
