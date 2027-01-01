//! Cross-language engine -> pure-Blood `ba_data` hook.
//!
//! In `ba` and `ba-daemon`, the pure-Blood host installs `ba_data_dispatch_cb`
//! at startup via `ba_eng_install_data_hook`. In standalone `libba_ffi` builds:
//! - With `feature = "static-data"` (Linux/macOS SDK), `libba_data.a` is linked
//!   directly (with `--rt-prefix badata`).
//! - Otherwise (Windows SDK and standalone `cargo test`), `ensure()` loads
//!   `BAKU_DATA_LIB` / `BAKU_TEST_DATA_HOOK`, a sibling `libba_data.{so,dylib}`
//!   or `ba_data.dll` beside the current module/executable, or builds and caches
//!   `blood/ba-data --emit cdylib --rt-prefix badata` under the Cargo target dir.

use std::cell::Cell;
use std::ffi::CStr;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Once, PoisonError, RwLock};
use std::time::{Duration, UNIX_EPOCH};

/// Callback the pure-Blood hook invokes (0, 1, or many times) to emit output bytes.
pub(crate) type WriteOutFn = unsafe extern "C" fn(write_ctx: u64, ptr: *const u8, len: usize);

/// Callback invoked from pure-Blood `ba_data` back into Rust for synchronous
/// caller-supplied closures (library providers, render/notify, etc.).
#[allow(dead_code)]
pub(crate) type RustCbFn = unsafe extern "C" fn(
    cb_ctx: u64,
    kind: u32,
    in_ptr: *const u8,
    in_len: usize,
    out_fn: WriteOutFn,
    out_ctx: u64,
) -> i32;

/// Zero-copy `ba_data` dispatch C ABI.
pub type DataHookFn = unsafe extern "C" fn(
    ctx: u64,
    op: u32,
    in_ptr: *const u8,
    in_len: usize,
    aux1_ptr: *const u8,
    aux1_len: usize,
    aux2_ptr: *const u8,
    aux2_len: usize,
    write_fp: u64,
    write_ctx: u64,
) -> i32;

#[allow(dead_code)]
pub(crate) const OP_NOOP: u32 = 0x0000;
#[allow(dead_code)]
pub(crate) const OP_SET_IMAGING_CBS: u32 = 0x0001;

type InitFn = unsafe extern "C" fn() -> u64;
type ThreadEnterFn = unsafe extern "C" fn() -> i32;
type TrapCodeFn = unsafe extern "C" fn() -> i32;
type TrapMsgFn = unsafe extern "C" fn() -> *const std::ffi::c_char;

static HOOK: RwLock<Option<(DataHookFn, u64)>> = RwLock::new(None);
static INSTALLED: AtomicBool = AtomicBool::new(false);
static INIT: Once = Once::new();
#[cfg(feature = "frames")]
static IMAGING_REGISTERED: AtomicBool = AtomicBool::new(false);
#[cfg(feature = "frames")]
static IMAGING_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
static THREAD_ENTER: AtomicUsize = AtomicUsize::new(0);
static TRAP_CODE: AtomicUsize = AtomicUsize::new(0);
static TRAP_MSG: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static ENTERED: Cell<bool> = const { Cell::new(false) };
}

#[cfg(feature = "static-data")]
unsafe extern "C" {
    fn ba_data_hook_init() -> u64;
    fn badata_thread_enter() -> i32;
    fn badata_last_trap_code() -> i32;
    fn badata_last_trap_msg() -> *const std::ffi::c_char;
}

/// Install or clear the process-wide `ba_data` callback.
///
/// # Safety
///
/// When `cb` is `Some`, it must be a valid `ba_data` dispatcher adhering to
/// the `DataHookFn` ABI that remains valid for as long as it is installed.
/// Callers must not replace or clear an installed hook while any `ba-data-abi`
/// handle or borrowed slice is alive.
pub unsafe fn install(cb: Option<(DataHookFn, u64)>) {
    let is_some = cb.is_some();
    {
        let mut hook = HOOK.write().unwrap_or_else(PoisonError::into_inner);
        *hook = cb;
        #[cfg(feature = "frames")]
        IMAGING_REGISTERED.store(false, Ordering::Release);
        INSTALLED.store(is_some, Ordering::Release);
    }
    #[cfg(feature = "frames")]
    if is_some {
        register_imaging_cbs();
    }
}

/// Whether a `ba_data` callback is currently installed.
#[inline]
pub fn is_installed() -> bool {
    INSTALLED.load(Ordering::Acquire)
}

#[cfg(feature = "frames")]
pub(crate) fn register_imaging_cbs() {
    if IMAGING_REGISTERED.load(Ordering::Acquire) {
        return;
    }
    let _guard = IMAGING_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    if IMAGING_REGISTERED.load(Ordering::Acquire) {
        return;
    }
    let (exr_fp, png_fp) = crate::frames::imaging_cb_addrs();
    let mut buf = [0u8; 16];
    buf[..8].copy_from_slice(&exr_fp.to_le_bytes());
    buf[8..16].copy_from_slice(&png_fp.to_le_bytes());
    let (rc, _) = call_installed(OP_SET_IMAGING_CBS, &buf, &[], &[]);
    if rc == 0 {
        IMAGING_REGISTERED.store(true, Ordering::Release);
    }
}

unsafe extern "C" fn dispatch_with_rt(
    ctx: u64,
    op: u32,
    in_ptr: *const u8,
    in_len: usize,
    aux1_ptr: *const u8,
    aux1_len: usize,
    aux2_ptr: *const u8,
    aux2_len: usize,
    write_fp: u64,
    write_ctx: u64,
) -> i32 {
    ENTERED.with(|flag| {
        if !flag.get() {
            let enter = THREAD_ENTER.load(Ordering::Acquire);
            if enter != 0 {
                // SAFETY: resolved from the linked/loaded `ba_data` library.
                let f: ThreadEnterFn = unsafe { std::mem::transmute(enter) };
                let _ = unsafe { f() };
            }
            flag.set(true);
        }
    });
    let raw = ctx as usize;
    if raw == 0 {
        return -1;
    }
    // SAFETY: `ctx` is the `DataHookFn` returned by `ba_data_hook_init`.
    let tramp: DataHookFn = unsafe { std::mem::transmute(raw) };
    let rc = unsafe {
        tramp(
            0, op, in_ptr, in_len, aux1_ptr, aux1_len, aux2_ptr, aux2_len, write_fp, write_ctx,
        )
    };
    let tc_addr = TRAP_CODE.load(Ordering::Acquire);
    if tc_addr != 0 {
        // SAFETY: resolved from the linked/loaded `ba_data` library.
        let tc: TrapCodeFn = unsafe { std::mem::transmute(tc_addr) };
        let code = unsafe { tc() };
        if code != 0 {
            let tm_addr = TRAP_MSG.load(Ordering::Acquire);
            let msg = if tm_addr != 0 {
                // SAFETY: resolved from the linked/loaded `ba_data` library.
                let tm: TrapMsgFn = unsafe { std::mem::transmute(tm_addr) };
                let p = unsafe { tm() };
                if p.is_null() {
                    format!("blood ba_data trapped (op=0x{op:04x}, code={code})")
                } else {
                    let s = unsafe { CStr::from_ptr(p) }.to_string_lossy();
                    format!("blood ba_data trapped (op=0x{op:04x}, code={code}): {s}")
                }
            } else {
                format!("blood ba_data trapped (op=0x{op:04x}, code={code})")
            };
            if write_fp != 0 {
                // SAFETY: caller supplied a valid `WriteOutFn`.
                let wf: WriteOutFn = unsafe { std::mem::transmute(write_fp as usize) };
                unsafe { wf(write_ctx, msg.as_ptr(), msg.len()) };
            }
            return -1;
        }
    }
    rc
}

/// Ensure the pure-Blood `ba_data` hook is installed for this process.
pub fn ensure() {
    if is_installed() {
        #[cfg(feature = "frames")]
        if !IMAGING_REGISTERED.load(Ordering::Acquire) {
            register_imaging_cbs();
        }
        return;
    }
    INIT.call_once(|| {
        if is_installed() {
            return;
        }
        if let Err(err) = install_once() {
            eprintln!("[ba-data-abi] {err}");
        }
    });
    #[cfg(feature = "frames")]
    if is_installed() && !IMAGING_REGISTERED.load(Ordering::Acquire) {
        register_imaging_cbs();
    }
}

#[inline]
fn slice_ptr(s: &[u8]) -> (*const u8, usize) {
    if s.is_empty() {
        (std::ptr::null(), 0)
    } else {
        (s.as_ptr(), s.len())
    }
}

unsafe extern "C" fn write_out_vec(write_ctx: u64, ptr: *const u8, len: usize) {
    if write_ctx == 0 || len == 0 || ptr.is_null() || len > isize::MAX as usize {
        return;
    }
    // SAFETY: `write_ctx` points to a stack-local `Vec<u8>` owned exclusively by the caller.
    unsafe {
        let dst = &mut *(write_ctx as usize as *mut Vec<u8>);
        dst.extend_from_slice(std::slice::from_raw_parts(ptr, len));
    }
}

struct FixedSink<'a> {
    buf: &'a mut [u8],
    len: usize,
    overflow: Vec<u8>,
}

unsafe extern "C" fn write_out_fixed(write_ctx: u64, ptr: *const u8, len: usize) {
    if write_ctx == 0 || len == 0 || ptr.is_null() || len > isize::MAX as usize {
        return;
    }
    // SAFETY: `write_ctx` points to a stack-local `FixedSink` owned exclusively by the caller.
    unsafe {
        let sink = &mut *(write_ctx as usize as *mut FixedSink<'_>);
        let src = std::slice::from_raw_parts(ptr, len);
        if sink.overflow.is_empty() && sink.len.checked_add(len).is_some_and(|n| n <= sink.buf.len())
        {
            sink.buf[sink.len..sink.len + len].copy_from_slice(src);
            sink.len += len;
        } else {
            if sink.overflow.is_empty() && sink.len > 0 {
                sink.overflow.extend_from_slice(&sink.buf[..sink.len]);
            }
            sink.overflow.extend_from_slice(src);
        }
    }
}

struct StreamSink<'a> {
    writer: &'a mut dyn Write,
    err: Option<std::io::Error>,
    panic: Option<Box<dyn std::any::Any + Send>>,
}

unsafe extern "C" fn write_out_stream(write_ctx: u64, ptr: *const u8, len: usize) {
    if write_ctx == 0 || len == 0 || ptr.is_null() || len > isize::MAX as usize {
        return;
    }
    // SAFETY: `write_ctx` points to a stack-local `StreamSink` owned exclusively by the caller.
    unsafe {
        let sink = &mut *(write_ctx as usize as *mut StreamSink<'_>);
        if sink.err.is_some() || sink.panic.is_some() {
            return;
        }
        let src = std::slice::from_raw_parts(ptr, len);
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sink.writer.write_all(src)))
        {
            Ok(Ok(())) => {}
            Ok(Err(e)) => sink.err = Some(e),
            Err(payload) => sink.panic = Some(payload),
        }
    }
}

fn get_hook() -> Option<(DataHookFn, u64)> {
    *HOOK.read().unwrap_or_else(PoisonError::into_inner)
}

fn call_installed(op: u32, input: &[u8], aux1: &[u8], aux2: &[u8]) -> (i32, Vec<u8>) {
    let Some((cb, ctx)) = get_hook() else {
        return (-1, b"pure-Blood ba_data hook is not installed".to_vec());
    };
    let mut out = Vec::new();
    let out_ptr = (&mut out as *mut Vec<u8>) as usize as u64;
    let (ip, il) = slice_ptr(input);
    let (a1p, a1l) = slice_ptr(aux1);
    let (a2p, a2l) = slice_ptr(aux2);
    // SAFETY: `cb` is a live `DataHookFn`; slices are valid for the synchronous call.
    let rc = unsafe {
        cb(
            ctx,
            op,
            ip,
            il,
            a1p,
            a1l,
            a2p,
            a2l,
            write_out_vec as *const () as usize as u64,
            out_ptr,
        )
    };
    (rc, out)
}

/// Invoke `ba_data` with `input` and up to two zero-copy read-only auxiliary slices.
pub(crate) fn call(op: u32, input: &[u8], aux1: &[u8], aux2: &[u8]) -> (i32, Vec<u8>) {
    ensure();
    call_installed(op, input, aux1, aux2)
}

/// Invoke `ba_data` into a caller-supplied stack buffer, allocating only on overflow.
#[allow(dead_code)]
pub(crate) fn call_small<const N: usize>(
    op: u32,
    input: &[u8],
    aux1: &[u8],
    buf: &mut [u8; N],
) -> (i32, usize, Vec<u8>) {
    ensure();
    let Some((cb, ctx)) = get_hook() else {
        return (-1, 0, b"pure-Blood ba_data hook is not installed".to_vec());
    };
    let mut sink = FixedSink {
        buf: buf.as_mut_slice(),
        len: 0,
        overflow: Vec::new(),
    };
    let sink_ptr = (&mut sink as *mut FixedSink<'_>) as usize as u64;
    let (ip, il) = slice_ptr(input);
    let (a1p, a1l) = slice_ptr(aux1);
    // SAFETY: `cb` is a live `DataHookFn`; slices and `sink` outlive the call.
    let rc = unsafe {
        cb(
            ctx,
            op,
            ip,
            il,
            a1p,
            a1l,
            std::ptr::null(),
            0,
            write_out_fixed as *const () as usize as u64,
            sink_ptr,
        )
    };
    (rc, sink.len, sink.overflow)
}

/// Invoke `ba_data`, streaming output chunks directly into `writer` without buffering.
pub(crate) fn call_stream(
    op: u32,
    input: &[u8],
    aux1: &[u8],
    writer: &mut dyn Write,
) -> Result<i32, std::io::Error> {
    ensure();
    let Some((cb, ctx)) = get_hook() else {
        return Err(std::io::Error::other(
            "pure-Blood ba_data hook is not installed",
        ));
    };
    let mut sink = StreamSink {
        writer,
        err: None,
        panic: None,
    };
    let sink_ptr = (&mut sink as *mut StreamSink<'_>) as usize as u64;
    let (ip, il) = slice_ptr(input);
    let (a1p, a1l) = slice_ptr(aux1);
    // SAFETY: `cb` is a live `DataHookFn`; slices and `sink` outlive the call.
    let rc = unsafe {
        cb(
            ctx,
            op,
            ip,
            il,
            a1p,
            a1l,
            std::ptr::null(),
            0,
            write_out_stream as *const () as usize as u64,
            sink_ptr,
        )
    };
    if let Some(payload) = sink.panic {
        std::panic::resume_unwind(payload);
    }
    if let Some(err) = sink.err {
        return Err(err);
    }
    Ok(rc)
}

/// Parse a tagged domain error (`tag: u8` + UTF-8 message) from a `rc == 1` response.
pub(crate) fn split_err(rc: i32, out: &[u8]) -> (u8, String) {
    if rc == 1 && !out.is_empty() {
        (out[0], String::from_utf8_lossy(&out[1..]).into_owned())
    } else {
        (255, String::from_utf8_lossy(out).into_owned())
    }
}

fn install_once() -> Result<(), String> {
    #[cfg(feature = "static-data")]
    {
        THREAD_ENTER.store(badata_thread_enter as *const () as usize, Ordering::Release);
        TRAP_CODE.store(badata_last_trap_code as *const () as usize, Ordering::Release);
        TRAP_MSG.store(badata_last_trap_msg as *const () as usize, Ordering::Release);
        // SAFETY: linked directly from `libba_data.a`.
        let _ = unsafe { badata_thread_enter() };
        ENTERED.with(|f| f.set(true));
        let tramp = unsafe { ba_data_hook_init() };
        if tramp == 0 {
            return Err("ba_data_hook_init returned 0".to_owned());
        }
        // SAFETY: `dispatch_with_rt` is a valid dispatcher for the trampoline returned by `ba_data_hook_init`.
        unsafe {
            install(Some((dispatch_with_rt, tramp)));
        }
        return Ok(());
    }
    #[cfg(not(feature = "static-data"))]
    {
        let path = locate_or_build_cdylib()?;
        let (init_addr, enter_addr, tc_addr, tm_addr) = load_symbols(&path)?;
        THREAD_ENTER.store(enter_addr, Ordering::Release);
        TRAP_CODE.store(tc_addr, Ordering::Release);
        TRAP_MSG.store(tm_addr, Ordering::Release);
        if enter_addr != 0 {
            // SAFETY: resolved from the loaded `ba_data` cdylib.
            let enter: ThreadEnterFn = unsafe { std::mem::transmute(enter_addr) };
            let _ = unsafe { enter() };
            ENTERED.with(|f| f.set(true));
        }
        // SAFETY: resolved from the loaded `ba_data` cdylib.
        let init: InitFn = unsafe { std::mem::transmute(init_addr) };
        let tramp = unsafe { init() };
        if tramp == 0 {
            return Err("ba_data_hook_init returned 0".to_owned());
        }
        // SAFETY: `dispatch_with_rt` is a valid dispatcher for the trampoline returned by `ba_data_hook_init`.
        unsafe {
            install(Some((dispatch_with_rt, tramp)));
        }
        Ok(())
    }
}

#[cfg(not(feature = "static-data"))]
fn lib_filename() -> &'static str {
    if cfg!(windows) {
        "ba_data.dll"
    } else if cfg!(target_os = "macos") {
        "libba_data.dylib"
    } else {
        "libba_data.so"
    }
}

#[cfg(not(feature = "static-data"))]
fn current_module_dir() -> Option<PathBuf> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
        let addr = current_module_dir as *const () as *const libc::c_void;
        // SAFETY: `addr` is a function inside this module.
        if unsafe { libc::dladdr(addr, &mut info) } != 0 && !info.dli_fname.is_null() {
            let bytes = unsafe { CStr::from_ptr(info.dli_fname) }.to_bytes();
            let p = Path::new(std::ffi::OsStr::from_bytes(bytes));
            return p.parent().map(Path::to_path_buf);
        }
        None
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStringExt;
        use windows_sys::Win32::System::LibraryLoader::{
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
            GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW, GetModuleHandleExW,
        };
        let mut hmod = std::ptr::null_mut();
        let addr = current_module_dir as *const () as *const u16;
        let ok = unsafe {
            GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                    | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                addr,
                &mut hmod,
            )
        };
        if ok == 0 || hmod.is_null() {
            return None;
        }
        let mut cap = 260usize;
        loop {
            let mut buf = vec![0u16; cap];
            let n = unsafe { GetModuleFileNameW(hmod, buf.as_mut_ptr(), cap as u32) } as usize;
            if n == 0 {
                return None;
            }
            if n < cap {
                let p = PathBuf::from(std::ffi::OsString::from_wide(&buf[..n]));
                return p.parent().map(Path::to_path_buf);
            }
            cap = cap.checked_mul(2)?;
        }
    }
}

#[cfg(not(feature = "static-data"))]
fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("ba-data-abi sits at crates/ba-data-abi")
        .to_path_buf()
}

#[cfg(not(feature = "static-data"))]
fn pinned_blood_version(root: &Path) -> String {
    let text = fs::read_to_string(root.join("tools/blood-toolchain.toml")).unwrap_or_default();
    for line in text.lines() {
        if let Some(rest) = line.trim().strip_prefix("version = \"")
            && let Some(ver) = rest.strip_suffix('"')
        {
            return ver.to_owned();
        }
    }
    "0.0.28".to_owned()
}

#[cfg(not(feature = "static-data"))]
fn find_blood(root: &Path) -> PathBuf {
    for var in ["BAKU_BLOOD", "BLOOD", "BA_BLOOD_BIN"] {
        if let Some(v) = std::env::var_os(var).filter(|v| !v.is_empty()) {
            let p = PathBuf::from(v);
            if p.is_file() {
                return p;
            }
        }
    }
    let ver = pinned_blood_version(root);
    let exe = if cfg!(windows) { "blood.exe" } else { "blood" };
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        let home = PathBuf::from(home);
        for cand in [
            home.join(format!(".local/share/blood-{ver}/{exe}")),
            home.join(format!(".blood/toolchains/v{ver}/{exe}")),
            home.join(format!(".local/bin/{exe}")),
        ] {
            if cand.is_file() {
                return cand;
            }
        }
    }
    if cfg!(windows)
        && let Some(local) = std::env::var_os("LOCALAPPDATA")
    {
        let cand = PathBuf::from(local).join("Programs/Blood/bin/blood.exe");
        if cand.is_file() {
            return cand;
        }
    }
    PathBuf::from(exe)
}

#[cfg(not(feature = "static-data"))]
fn target_root(root: &Path) -> PathBuf {
    if let Some(dir) = std::env::var_os("CARGO_TARGET_DIR").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(dir);
        if p.is_relative() {
            return std::path::absolute(&p).unwrap_or(p);
        }
        return p;
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors() {
            if anc
                .file_name()
                .is_some_and(|n| n == "debug" || n == "release")
                && let Some(parent) = anc.parent()
            {
                return parent.to_path_buf();
            }
        }
    }
    root.join("target")
}

#[cfg(not(feature = "static-data"))]
fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.file_name().is_some_and(|n| n == "testdata") {
            continue;
        }
        if p.is_dir() {
            collect_files(&p, out);
        } else if p.is_file() {
            out.push(p);
        }
    }
}

#[cfg(not(feature = "static-data"))]
fn source_stamp(root: &Path) -> String {
    let mut hasher = blake3::Hasher::new();
    let mut files = Vec::new();
    for rel in [
        "blood/ba-data",
        "blood/ba-blend",
        "blood/ba-scene-graph",
        "blood/ba-frames",
        "blood/ba-ext",
    ] {
        collect_files(&root.join(rel), &mut files);
    }
    for rel in ["package.lock", "workspace.blood", "tools/blood-toolchain.toml"] {
        let p = root.join(rel);
        if p.is_file() {
            files.push(p);
        }
    }
    files.sort();
    for p in files {
        hasher.update(p.as_os_str().as_encoded_bytes());
        if let Ok(meta) = fs::metadata(&p) {
            hasher.update(&meta.len().to_le_bytes());
            let ns = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or(0u128, |d| d.as_nanos());
            hasher.update(&ns.to_le_bytes());
        }
    }
    hasher.finalize().to_hex().to_string()
}

#[cfg(not(feature = "static-data"))]
fn mkdir_private(dir: &Path) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

#[cfg(not(feature = "static-data"))]
fn acquire_build_lock(path: &Path) -> Result<fs::File, String> {
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .map_err(|e| format!("open lock {}: {e}", path.display()))?;
    // Blocking OS advisory lock: automatically released by the kernel if the
    // builder crashes, with no arbitrary wall-clock timeout.
    file.lock()
        .map_err(|e| format!("lock {}: {e}", path.display()))?;
    Ok(file)
}

#[cfg(not(feature = "static-data"))]
fn locate_or_build_cdylib() -> Result<PathBuf, String> {
    for var in ["BAKU_DATA_LIB", "BAKU_TEST_DATA_HOOK"] {
        if let Some(explicit) = std::env::var_os(var).filter(|v| !v.is_empty()) {
            let p = PathBuf::from(explicit);
            if p.is_file() {
                return Ok(p);
            }
            return Err(format!("{var} does not exist: {}", p.display()));
        }
    }
    let name = lib_filename();
    if let Some(dir) = current_module_dir() {
        let cand = dir.join(name);
        if cand.is_file() {
            return Ok(cand);
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        for cand in [dir.join(name), dir.join("../lib").join(name)] {
            if cand.is_file() {
                return Ok(cand);
            }
        }
    }
    let root = repo_root();
    if !root.join("blood/ba-data/package.blood").is_file() {
        return Err(format!(
            "cannot locate {name} beside module/executable and no source tree at {}",
            root.display()
        ));
    }
    let out_dir = target_root(&root).join("blood-data-hook");
    mkdir_private(&out_dir)?;
    let lib_path = out_dir.join(name);
    let stamp_path = out_dir.join("stamp");
    let want = source_stamp(&root);
    if lib_path.is_file() && fs::read_to_string(&stamp_path).ok().as_deref() == Some(want.as_str())
    {
        return Ok(lib_path);
    }
    let _lock = acquire_build_lock(&out_dir.join("build.lock"))?;
    let want = source_stamp(&root);
    if lib_path.is_file() && fs::read_to_string(&stamp_path).ok().as_deref() == Some(want.as_str())
    {
        return Ok(lib_path);
    }
    let db_dir = out_dir.join("db");
    mkdir_private(&db_dir)?;
    let mut blood = find_blood(&root);
    if blood.is_relative() && blood.components().count() > 1 {
        blood = std::path::absolute(&blood).unwrap_or(blood);
    }
    let tmp_lib = out_dir.join(format!("{name}.tmp.{}", std::process::id()));
    let mode = if cfg!(debug_assertions) {
        "--dev"
    } else {
        "--release"
    };
    let mut cmd = Command::new(&blood);
    cmd.current_dir(&root)
        .arg("--db")
        .arg(&db_dir)
        .arg("--no-color")
        .arg("build")
        .arg("blood/ba-data")
        .arg(mode)
        .arg("--emit")
        .arg("cdylib")
        .arg("--rt-prefix")
        .arg("badata")
        .arg("-o")
        .arg(&tmp_lib)
        .env("BLOOD_DB", &db_dir);
    let out = cmd
        .output()
        .map_err(|e| format!("spawn {}: {e}", blood.display()))?;
    if !out.status.success() {
        let _ = fs::remove_file(&tmp_lib);
        return Err(format!(
            "blood build blood/ba-data --emit cdylib failed ({}): {}{}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        ));
    }
    // On Windows a concurrently loaded DLL may transiently resist rename; retry once after unlink.
    if let Err(first) = fs::rename(&tmp_lib, &lib_path) {
        let _ = fs::remove_file(&lib_path);
        std::thread::sleep(Duration::from_millis(20));
        if let Err(e) = fs::rename(&tmp_lib, &lib_path) {
            let _ = fs::remove_file(&tmp_lib);
            return Err(format!("rename {}: {first} / {e}", lib_path.display()));
        }
    }
    let _ = fs::write(&stamp_path, &want);
    Ok(lib_path)
}

#[cfg(all(unix, not(feature = "static-data")))]
fn load_symbols(path: &Path) -> Result<(usize, usize, usize, usize), String> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let c_path = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| format!("NUL byte in path {}", path.display()))?;
    // SAFETY: loading the pinned pure-Blood `ba_data` cdylib permanently for the process.
    let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    if handle.is_null() {
        let err = unsafe {
            let p = libc::dlerror();
            if p.is_null() {
                "dlopen failed".to_owned()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        return Err(format!("dlopen {}: {err}", path.display()));
    }
    let sym = |name: &CStr| -> usize { unsafe { libc::dlsym(handle, name.as_ptr()) as usize } };
    let init = sym(c"ba_data_hook_init");
    if init == 0 {
        return Err(format!("missing ba_data_hook_init in {}", path.display()));
    }
    let enter = {
        let p = sym(c"badata_thread_enter");
        if p != 0 { p } else { sym(c"blood_thread_enter") }
    };
    let tc = {
        let p = sym(c"badata_last_trap_code");
        if p != 0 { p } else { sym(c"blood_last_trap_code") }
    };
    let tm = {
        let p = sym(c"badata_last_trap_msg");
        if p != 0 { p } else { sym(c"blood_last_trap_msg") }
    };
    Ok((init, enter, tc, tm))
}

#[cfg(all(windows, not(feature = "static-data")))]
fn load_symbols(path: &Path) -> Result<(usize, usize, usize, usize), String> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW,
    };
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
    // SAFETY: NUL-terminated UTF-16 path; handle kept loaded for the process lifetime.
    let handle = unsafe {
        LoadLibraryExW(
            wide.as_ptr(),
            std::ptr::null_mut(),
            LOAD_WITH_ALTERED_SEARCH_PATH,
        )
    };
    if handle.is_null() {
        return Err(format!(
            "LoadLibraryExW {}: {}",
            path.display(),
            std::io::Error::last_os_error()
        ));
    }
    let sym = |name: &CStr| -> usize {
        unsafe { GetProcAddress(handle, name.as_ptr().cast::<u8>()) }
            .map_or(0, |f| f as usize)
    };
    let init = sym(c"ba_data_hook_init");
    if init == 0 {
        return Err(format!("missing ba_data_hook_init in {}", path.display()));
    }
    let enter = {
        let p = sym(c"badata_thread_enter");
        if p != 0 { p } else { sym(c"blood_thread_enter") }
    };
    let tc = {
        let p = sym(c"badata_last_trap_code");
        if p != 0 { p } else { sym(c"blood_last_trap_code") }
    };
    let tm = {
        let p = sym(c"badata_last_trap_msg");
        if p != 0 { p } else { sym(c"blood_last_trap_msg") }
    };
    Ok((init, enter, tc, tm))
}