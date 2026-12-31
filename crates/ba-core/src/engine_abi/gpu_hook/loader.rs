//! Loader for the pure-Blood blood/ba-gpu solver hook cdylib.
//!
//! Production builds always try the configured hook library and a sibling
//! ba_gpu library beside this image. Tests and the test-hooks feature may also
//! build the cdylib from source.

use super::{GpuHookFn, WriteOutFn};
use std::cell::Cell;
use std::ffi::CStr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

#[cfg(any(test, feature = "test-hooks"))]
use std::fs::{File, OpenOptions};
#[cfg(any(test, feature = "test-hooks"))]
use std::process::Command;

type InitFn = unsafe extern "C" fn() -> u64;
type SetThreadHooksFn = unsafe extern "C" fn(u64, u64, u64, u64);
type ThreadEnterFn = unsafe extern "C" fn() -> i32;
type TrapCodeFn = unsafe extern "C" fn() -> i32;
type TrapMsgFn = unsafe extern "C" fn() -> *const std::ffi::c_char;

static THREAD_ENTER: AtomicUsize = AtomicUsize::new(0);
static TRAP_CODE: AtomicUsize = AtomicUsize::new(0);
static TRAP_MSG: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static ENTERED: Cell<bool> = const { Cell::new(false) };
}

fn ensure_thread_entered() {
    ENTERED.with(|flag| {
        if !flag.get() {
            let enter = THREAD_ENTER.load(Ordering::Acquire);
            if enter != 0 {
                // SAFETY: resolved from the pinned ba_gpu cdylib which is never unloaded.
                let f: ThreadEnterFn = unsafe { std::mem::transmute(enter) };
                let _ = unsafe { f() };
            }
            flag.set(true);
        }
    });
}

unsafe extern "C" fn dispatch_with_thread_enter(
    ctx: u64,
    op: u32,
    in_ptr: *const u8,
    in_len: usize,
    write_out: WriteOutFn,
    write_ctx: u64,
) -> i32 {
    ensure_thread_entered();
    let raw = ctx as usize;
    if raw == 0 {
        return -1;
    }
    // SAFETY: ctx is the trampoline returned by ba_gpu_hook_init from a
    // permanently loaded cdylib.
    let tramp: GpuHookFn = unsafe { std::mem::transmute(raw) };
    let rc = unsafe { tramp(0, op, in_ptr, in_len, write_out, write_ctx) };
    let tc_addr = TRAP_CODE.load(Ordering::Acquire);
    if tc_addr != 0 {
        // SAFETY: resolved from the pinned ba_gpu cdylib.
        let tc: TrapCodeFn = unsafe { std::mem::transmute(tc_addr) };
        let code = unsafe { tc() };
        if code != 0 {
            let tm_addr = TRAP_MSG.load(Ordering::Acquire);
            let msg = if tm_addr != 0 {
                // SAFETY: resolved from the pinned ba_gpu cdylib.
                let tm: TrapMsgFn = unsafe { std::mem::transmute(tm_addr) };
                let p = unsafe { tm() };
                if p.is_null() {
                    format!("blood gpu_hook trapped (op={op}, code={code})")
                } else {
                    // SAFETY: Blood returns a thread-local NUL-terminated message string.
                    let s = unsafe { CStr::from_ptr(p) }.to_string_lossy();
                    format!("blood gpu_hook trapped (op={op}, code={code}): {s}")
                }
            } else {
                format!("blood gpu_hook trapped (op={op}, code={code})")
            };
            unsafe { write_out(write_ctx, msg.as_ptr(), msg.len()) };
            return -1;
        }
    }
    rc
}

static ENSURE_LOCK: Mutex<()> = Mutex::new(());

fn env_path_nonempty(var: &str) -> Option<PathBuf> {
    std::env::var_os(var)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

fn absolute_path(path: &Path) -> Result<PathBuf, String> {
    std::path::absolute(path).map_err(|err| format!("resolve {}: {err}", path.display()))
}

/// Ensure the pure-Blood GPU solver hook is installed for this process.
pub(super) fn ensure_loaded() -> Result<(), String> {
    if super::is_installed() {
        return Ok(());
    }
    let _guard = ENSURE_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if super::is_installed() {
        return Ok(());
    }
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(path) = env_path_nonempty("BAKU_TEST_GPU_HOOK") {
        let path = absolute_path(&path)?;
        if !path.is_file() {
            return Err(format!(
                "BAKU_TEST_GPU_HOOK does not exist: {}",
                path.display()
            ));
        }
        return install_library(&path);
    }
    if let Some(path) = env_path_nonempty("BAKU_GPU_HOOK_LIB") {
        let path = absolute_path(&path)?;
        if !path.is_file() {
            return Err(format!(
                "BAKU_GPU_HOOK_LIB does not exist: {}",
                path.display()
            ));
        }
        return install_library(&path);
    }
    if let Some(path) = sibling_hook_path()
        && path.is_file()
    {
        return install_library(&path);
    }
    #[cfg(any(test, feature = "test-hooks"))]
    {
        let lib = build_or_reuse_cdylib()?;
        install_library(&lib)
    }
    #[cfg(not(any(test, feature = "test-hooks")))]
    {
        Err("GPU solver hook is not installed".to_owned())
    }
}

#[cfg(any(unix, windows))]
static ANCHOR: u8 = 0;

fn hook_library_name() -> &'static str {
    if cfg!(windows) {
        "ba_gpu.dll"
    } else if cfg!(target_os = "macos") {
        "libba_gpu.dylib"
    } else {
        "libba_gpu.so"
    }
}

fn sibling_hook_path() -> Option<PathBuf> {
    let library = module_path()?;
    let dir = library.parent()?;
    Some(dir.join(hook_library_name()))
}

/// The absolute path of the file that holds this code, or nothing when the
/// platform cannot name it reliably.
#[cfg(unix)]
fn module_path() -> Option<PathBuf> {
    use std::ffi::{OsStr, c_int, c_void};
    use std::os::unix::ffi::OsStrExt;
    use std::ptr;
    #[repr(C)]
    struct DlInfo {
        fname: *const std::ffi::c_char,
        fbase: *mut c_void,
        sname: *const std::ffi::c_char,
        saddr: *mut c_void,
    }
    unsafe extern "C" {
        fn dladdr(addr: *const c_void, info: *mut DlInfo) -> c_int;
    }
    let mut info = DlInfo {
        fname: ptr::null(),
        fbase: ptr::null_mut(),
        sname: ptr::null(),
        saddr: ptr::null_mut(),
    };
    // SAFETY: dladdr compares the address with the loaded images without
    // reading through it, and writes only the four pointers of info.
    let found = unsafe { dladdr((&raw const ANCHOR).cast(), &raw mut info) };
    if found == 0 || info.fname.is_null() {
        return None;
    }
    // SAFETY: on success fname is the loader's NUL-terminated path of the
    // image holding ANCHOR. That image is running this code, so it stays
    // mapped while the bytes are copied.
    let name = unsafe { CStr::from_ptr(info.fname) };
    let path = PathBuf::from(OsStr::from_bytes(name.to_bytes()));
    if path.is_absolute() {
        return Some(path);
    }
    // The loader repeats a relative name as it was given: a relative library
    // search path, or argv[0] for a program that links this crate statically.
    // The working directory may have changed since, and argv[0] need not be a
    // path at all. Only the kernel still knows which file was mapped.
    mapped_file((&raw const ANCHOR).addr())
}

/// The file mapped at address, from /proc/self/maps:
/// start-end perms offset dev inode   /absolute/path.
#[cfg(target_os = "linux")]
fn mapped_file(address: usize) -> Option<PathBuf> {
    let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
    maps.lines().find_map(|line| {
        let mut fields = line.splitn(6, ' ');
        let (start, end) = fields.next()?.split_once('-')?;
        let start = usize::from_str_radix(start, 16).ok()?;
        let end = usize::from_str_radix(end, 16).ok()?;
        let path = fields.nth(4)?.trim_start();
        ((start..end).contains(&address) && path.starts_with('/')).then(|| PathBuf::from(path))
    })
}

#[cfg(all(unix, not(target_os = "linux")))]
fn mapped_file(_address: usize) -> Option<PathBuf> {
    None
}

#[cfg(windows)]
fn module_path() -> Option<PathBuf> {
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStringExt;
    use std::ptr;
    use windows_sys::Win32::Foundation::HMODULE;
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleFileNameW, GetModuleHandleExW,
    };
    let mut module: HMODULE = ptr::null_mut();
    // SAFETY: with FROM_ADDRESS the name is an address to look up, never read
    // as a string. The handle is not retained: this module is running.
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            (&raw const ANCHOR).cast(),
            &raw mut module,
        )
    };
    if found == 0 {
        return None;
    }
    // Windows paths end at 32,767 UTF-16 units; a full buffer was truncated.
    let mut name = vec![0u16; 260];
    loop {
        let size = u32::try_from(name.len()).ok()?;
        // SAFETY: name holds size writable units and module is the handle of
        // the running module.
        let written = unsafe { GetModuleFileNameW(module, name.as_mut_ptr(), size) } as usize;
        if written == 0 {
            return None;
        }
        if written < name.len() {
            name.truncate(written);
            let path = PathBuf::from(OsString::from_wide(&name));
            return path.is_absolute().then_some(path);
        }
        if name.len() > 32_767 {
            return None;
        }
        name.resize(name.len() * 2, 0);
    }
}

#[cfg(not(any(unix, windows)))]
fn module_path() -> Option<PathBuf> {
    None
}

struct Symbols {
    init: usize,
    set_thread_hooks: usize,
    enter: usize,
    leave: usize,
    trap_code: usize,
    trap_msg: usize,
}

#[cfg(unix)]
fn load_symbols(path: &Path) -> Result<Symbols, String> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let c_path = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| format!("NUL byte in {}", path.display()))?;
    let flags = libc::RTLD_NOW | libc::RTLD_LOCAL | libc::RTLD_NODELETE;
    // SAFETY: valid NUL-terminated path to the compiled ba_gpu cdylib.
    let handle = unsafe { libc::dlopen(c_path.as_ptr(), flags) };
    if handle.is_null() {
        // SAFETY: dlerror returns a thread-local NUL-terminated string or NULL.
        let err = unsafe {
            let p = libc::dlerror();
            if p.is_null() {
                "unknown dlopen error".to_owned()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        return Err(format!("dlopen {}: {err}", path.display()));
    }
    let sym = |name: &CStr| -> usize {
        // SAFETY: handle is a live RTLD_NODELETE handle; name is NUL-terminated.
        unsafe { libc::dlsym(handle, name.as_ptr()) as usize }
    };
    let init = sym(c"ba_gpu_hook_init");
    if init == 0 {
        return Err(format!("missing ba_gpu_hook_init in {}", path.display()));
    }
    Ok(Symbols {
        init,
        set_thread_hooks: sym(c"ba_gpu_set_thread_hooks"),
        enter: sym(c"blood_thread_enter"),
        leave: sym(c"blood_thread_leave"),
        trap_code: sym(c"blood_last_trap_code"),
        trap_msg: sym(c"blood_last_trap_msg"),
    })
}

#[cfg(windows)]
fn load_symbols(path: &Path) -> Result<Symbols, String> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
    // SAFETY: valid NUL-terminated UTF-16 path; intentionally kept loaded for process lifetime.
    let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
    if handle.is_null() {
        return Err(format!("LoadLibraryW failed for {}", path.display()));
    }
    let sym = |name: &CStr| -> usize {
        // SAFETY: handle is a live module handle; name is NUL-terminated ASCII.
        unsafe { GetProcAddress(handle, name.as_ptr().cast::<u8>()).map_or(0, |f| f as usize) }
    };
    let init = sym(c"ba_gpu_hook_init");
    if init == 0 {
        return Err(format!("missing ba_gpu_hook_init in {}", path.display()));
    }
    Ok(Symbols {
        init,
        set_thread_hooks: sym(c"ba_gpu_set_thread_hooks"),
        enter: sym(c"blood_thread_enter"),
        leave: sym(c"blood_thread_leave"),
        trap_code: sym(c"blood_last_trap_code"),
        trap_msg: sym(c"blood_last_trap_msg"),
    })
}

fn install_library(path: &Path) -> Result<(), String> {
    let syms = load_symbols(path)?;
    THREAD_ENTER.store(syms.enter, Ordering::Release);
    TRAP_CODE.store(syms.trap_code, Ordering::Release);
    TRAP_MSG.store(syms.trap_msg, Ordering::Release);
    ensure_thread_entered();
    if syms.set_thread_hooks != 0 {
        // SAFETY: resolved from the pinned ba_gpu cdylib.
        let f: SetThreadHooksFn = unsafe { std::mem::transmute(syms.set_thread_hooks) };
        unsafe {
            f(
                syms.enter as u64,
                syms.leave as u64,
                syms.trap_code as u64,
                syms.trap_msg as u64,
            );
        }
    }
    // SAFETY: resolved from the pinned ba_gpu cdylib.
    let init: InitFn = unsafe { std::mem::transmute(syms.init) };
    let tramp = unsafe { init() };
    if tramp == 0 {
        return Err("ba_gpu_hook_init returned 0".to_owned());
    }
    // A concurrent ba_eng_install_gpu_hook wins over this load.
    // SAFETY: `dispatch_with_thread_enter` is a valid non-unwinding C ABI
    // `GpuHookFn`, and `tramp` is the trampoline returned by `ba_gpu_hook_init`
    // from a cdylib that stays loaded for the process lifetime.
    if !unsafe { super::install_if_absent((dispatch_with_thread_enter, tramp)) } {
        return Ok(());
    }
    Ok(())
}

#[cfg(any(test, feature = "test-hooks"))]
fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("ba-core sits at crates/ba-core")
        .to_path_buf()
}

#[cfg(any(test, feature = "test-hooks"))]
fn pinned_blood_version(root: &Path) -> String {
    let text = std::fs::read_to_string(root.join("tools/blood-toolchain.toml")).unwrap_or_default();
    for line in text.lines() {
        if let Some(rest) = line.trim().strip_prefix("version = \"")
            && let Some(ver) = rest.strip_suffix('"')
        {
            return ver.to_owned();
        }
    }
    "0.0.28".to_owned()
}

#[cfg(any(test, feature = "test-hooks"))]
fn resolve_relative_executable(path: &Path) -> Result<PathBuf, String> {
    let has_separator = path
        .parent()
        .is_some_and(|parent| !parent.as_os_str().is_empty());
    if path.is_relative() && has_separator {
        absolute_path(path)
    } else {
        Ok(path.to_path_buf())
    }
}

#[cfg(any(test, feature = "test-hooks"))]
fn find_blood(root: &Path) -> Result<PathBuf, String> {
    for var in ["BAKU_BLOOD", "BLOOD", "BA_BLOOD_BIN"] {
        if let Some(v) = std::env::var_os(var).filter(|v| !v.is_empty()) {
            let p = resolve_relative_executable(Path::new(&v))?;
            if p.is_file() {
                return Ok(p);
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
                return Ok(cand);
            }
        }
    }
    Ok(PathBuf::from(exe))
}

#[cfg(any(test, feature = "test-hooks"))]
fn target_root(root: &Path) -> Result<PathBuf, String> {
    if let Some(dir) = std::env::var_os("CARGO_TARGET_DIR").filter(|v| !v.is_empty()) {
        return absolute_path(Path::new(&dir));
    }
    if let Ok(exe) = std::env::current_exe() {
        let exe = absolute_path(&exe)?;
        for anc in exe.ancestors() {
            if anc
                .file_name()
                .is_some_and(|n| n == "debug" || n == "release")
                && let Some(parent) = anc.parent()
            {
                return Ok(parent.to_path_buf());
            }
        }
    }
    absolute_path(&root.join("target"))
}

#[cfg(any(test, feature = "test-hooks"))]
fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_files(&p, out);
        } else if p.is_file() {
            out.push(p);
        }
    }
}

#[cfg(any(test, feature = "test-hooks"))]
fn source_stamp(root: &Path, blood: &Path, profile: &str) -> Result<String, String> {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"profile:");
    hasher.update(profile.as_bytes());
    hasher.update(b"\0");
    let mut files = Vec::new();
    for rel in [
        "blood/ba-gpu",
        "blood/ba-bake-gpu",
        "blood/ba-remesh-gpu",
        "blood/ba-rigid-gpu",
    ] {
        collect_files(&root.join(rel), &mut files);
    }
    for rel in [
        "package.lock",
        "workspace.blood",
        "tools/blood-toolchain.toml",
    ] {
        let p = root.join(rel);
        if p.is_file() {
            files.push(p);
        }
    }
    files.sort();
    for p in files {
        let rel = p.strip_prefix(root).unwrap_or(&p);
        hasher.update(rel.as_os_str().as_encoded_bytes());
        let bytes = std::fs::read(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
        hasher.update(&u64::try_from(bytes.len()).unwrap_or(u64::MAX).to_le_bytes());
        hasher.update(&bytes);
    }
    let out = Command::new(blood)
        .arg("--version")
        .output()
        .map_err(|e| format!("spawn {} --version: {e}", blood.display()))?;
    if !out.status.success() {
        return Err(format!(
            "{} --version failed ({}): {}{}",
            blood.display(),
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        ));
    }
    hasher.update(&out.stdout);
    hasher.update(&out.stderr);
    Ok(hasher.finalize().to_hex().to_string())
}

#[cfg(any(test, feature = "test-hooks"))]
fn mkdir_private(dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

#[cfg(any(test, feature = "test-hooks"))]
fn stamped_library_name(stamp: &str) -> Result<String, String> {
    let short = stamp
        .get(..32)
        .ok_or_else(|| format!("BLAKE3 stamp too short: {} chars", stamp.len()))?;
    if cfg!(windows) {
        Ok(format!("ba_gpu-{short}.dll"))
    } else if cfg!(target_os = "macos") {
        Ok(format!("libba_gpu-{short}.dylib"))
    } else {
        Ok(format!("libba_gpu-{short}.so"))
    }
}

#[cfg(any(test, feature = "test-hooks"))]
struct FileLock {
    file: File,
}

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for FileLock {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            // SAFETY: the descriptor is open and this guard holds the advisory lock.
            unsafe {
                libc::flock(self.file.as_raw_fd(), libc::LOCK_UN);
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            use windows_sys::Win32::Foundation::HANDLE;
            use windows_sys::Win32::Storage::FileSystem::UnlockFileEx;
            use windows_sys::Win32::System::IO::OVERLAPPED;
            let mut overlapped = OVERLAPPED::default();
            // SAFETY: the handle and range match the lock acquired in acquire_build_lock.
            unsafe {
                UnlockFileEx(
                    self.file.as_raw_handle() as HANDLE,
                    0,
                    u32::MAX,
                    u32::MAX,
                    &mut overlapped,
                );
            }
        }
    }
}

#[cfg(any(test, feature = "test-hooks"))]
fn acquire_build_lock(path: &Path) -> Result<FileLock, String> {
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)
        .map_err(|e| format!("open lock {}: {e}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        loop {
            // SAFETY: the descriptor is open and LOCK_EX blocks until acquired.
            let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
            if rc == 0 {
                break;
            }
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(format!("flock {}: {err}", path.display()));
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::HANDLE;
        use windows_sys::Win32::Storage::FileSystem::{LOCKFILE_EXCLUSIVE_LOCK, LockFileEx};
        use windows_sys::Win32::System::IO::OVERLAPPED;
        let mut overlapped = OVERLAPPED::default();
        // SAFETY: handle and OVERLAPPED are valid; without FAIL_IMMEDIATELY this blocks.
        let ok = unsafe {
            LockFileEx(
                file.as_raw_handle() as HANDLE,
                LOCKFILE_EXCLUSIVE_LOCK,
                0,
                u32::MAX,
                u32::MAX,
                &mut overlapped,
            )
        };
        if ok == 0 {
            return Err(format!(
                "LockFileEx {}: {}",
                path.display(),
                std::io::Error::last_os_error()
            ));
        }
    }
    Ok(FileLock { file })
}

#[cfg(any(test, feature = "test-hooks"))]
fn replace_file(from: &Path, to: &Path) -> Result<(), String> {
    #[cfg(not(windows))]
    {
        std::fs::rename(from, to)
            .map_err(|e| format!("rename {} -> {}: {e}", from.display(), to.display()))
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Storage::FileSystem::{
            MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH, MoveFileExW,
        };
        let from_w: Vec<u16> = from.as_os_str().encode_wide().chain(Some(0)).collect();
        let to_w: Vec<u16> = to.as_os_str().encode_wide().chain(Some(0)).collect();
        // SAFETY: both paths are valid NUL-terminated UTF-16 strings.
        let ok = unsafe {
            MoveFileExW(
                from_w.as_ptr(),
                to_w.as_ptr(),
                MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
            )
        };
        if ok == 0 {
            return Err(format!(
                "MoveFileExW {} -> {}: {}",
                from.display(),
                to.display(),
                std::io::Error::last_os_error()
            ));
        }
        Ok(())
    }
}

#[cfg(any(test, feature = "test-hooks"))]
fn build_or_reuse_cdylib() -> Result<PathBuf, String> {
    let root = repo_root();
    let blood = find_blood(&root)?;
    let dev = std::env::var("BAKU_TEST_GPU_HOOK_DEV")
        .map(|v| v == "1")
        .unwrap_or(false);
    let profile = if dev { "dev" } else { "release" };
    let out_dir = absolute_path(&target_root(&root)?.join("blood-gpu-hook"))?;
    mkdir_private(&out_dir)?;
    let want = source_stamp(&root, &blood, profile)?;
    let lib_path = out_dir.join(stamped_library_name(&want)?);
    if lib_path.is_file() {
        return Ok(lib_path);
    }
    let _lock = acquire_build_lock(&out_dir.join("build.lock"))?;
    let want = source_stamp(&root, &blood, profile)?;
    let stamped_name = stamped_library_name(&want)?;
    let lib_path = out_dir.join(stamped_name.as_str());
    if lib_path.is_file() {
        return Ok(lib_path);
    }
    let db_dir = out_dir.join("db");
    mkdir_private(&db_dir)?;
    static TEMP_COUNTER: AtomicUsize = AtomicUsize::new(0);
    let unique = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_lib = out_dir.join(format!(
        "{stamped_name}.tmp.{}.{}",
        std::process::id(),
        unique
    ));
    let mut cmd = Command::new(&blood);
    cmd.current_dir(&root)
        .arg("--db")
        .arg(&db_dir)
        .arg("--no-color")
        .arg("build")
        .arg("blood/ba-gpu");
    if dev {
        cmd.arg("--dev");
    } else {
        cmd.arg("--release");
    }
    cmd.arg("--emit")
        .arg("cdylib")
        .arg("-o")
        .arg(&tmp_lib)
        .env("BLOOD_DB", &db_dir);
    let out = cmd
        .output()
        .map_err(|e| format!("spawn {}: {e}", blood.display()))?;
    if !out.status.success() {
        let _ = std::fs::remove_file(&tmp_lib);
        return Err(format!(
            "blood build blood/ba-gpu --emit cdylib failed ({}): {}{}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        ));
    }
    replace_file(&tmp_lib, &lib_path)?;
    Ok(lib_path)
}
