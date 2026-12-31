//! Test-only loader for the pure-Blood `blood/ba-gpu` solver hook cdylib.

use super::{GpuHookFn, WriteOutFn};
use std::cell::Cell;
use std::ffi::CStr;
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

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
                // SAFETY: resolved from the pinned `ba_gpu` cdylib which is never unloaded.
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
    // SAFETY: `ctx` is the trampoline returned by `ba_gpu_hook_init` from a
    // permanently loaded cdylib.
    let tramp: GpuHookFn = unsafe { std::mem::transmute(raw) };
    let rc = unsafe { tramp(0, op, in_ptr, in_len, write_out, write_ctx) };
    let tc_addr = TRAP_CODE.load(Ordering::Acquire);
    if tc_addr != 0 {
        // SAFETY: resolved from the pinned `ba_gpu` cdylib.
        let tc: TrapCodeFn = unsafe { std::mem::transmute(tc_addr) };
        let code = unsafe { tc() };
        if code != 0 {
            let tm_addr = TRAP_MSG.load(Ordering::Acquire);
            let msg = if tm_addr != 0 {
                // SAFETY: resolved from the pinned `ba_gpu` cdylib.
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

static LOADED: OnceLock<Result<(), String>> = OnceLock::new();

/// Ensure the real pure-Blood GPU solver hook is installed for this test process.
pub(super) fn ensure_loaded() -> Result<(), String> {
    if super::is_installed() {
        return Ok(());
    }
    LOADED.get_or_init(install_once).clone()
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("ba-core sits at crates/ba-core")
        .to_path_buf()
}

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
    PathBuf::from(exe)
}

fn target_root(root: &Path) -> PathBuf {
    if let Some(dir) = std::env::var_os("CARGO_TARGET_DIR").filter(|v| !v.is_empty()) {
        return PathBuf::from(dir);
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

fn source_stamp(root: &Path, blood: &Path) -> Result<String, String> {
    let mut hasher = blake3::Hasher::new();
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

fn mkdir_private(dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

struct FileLock {
    file: File,
}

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
            // SAFETY: the handle and range match the lock acquired in `acquire_build_lock`.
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
    // SAFETY: valid NUL-terminated path to the compiled `ba_gpu` cdylib.
    let handle = unsafe { libc::dlopen(c_path.as_ptr(), flags) };
    if handle.is_null() {
        // SAFETY: `dlerror` returns a thread-local NUL-terminated string or NULL.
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
        // SAFETY: `handle` is a live `RTLD_NODELETE` handle; `name` is NUL-terminated.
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
        // SAFETY: `handle` is a live module handle; `name` is NUL-terminated ASCII.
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

fn build_or_reuse_cdylib() -> Result<PathBuf, String> {
    if let Some(explicit) = std::env::var_os("BAKU_TEST_GPU_HOOK").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Ok(p);
        }
        return Err(format!(
            "BAKU_TEST_GPU_HOOK does not exist: {}",
            p.display()
        ));
    }
    let root = repo_root();
    let out_dir = target_root(&root).join("blood-gpu-hook");
    mkdir_private(&out_dir)?;
    let lib_name = if cfg!(windows) {
        "ba_gpu.dll"
    } else if cfg!(target_os = "macos") {
        "libba_gpu.dylib"
    } else {
        "libba_gpu.so"
    };
    let lib_path = out_dir.join(lib_name);
    let stamp_path = out_dir.join("stamp");
    let blood = find_blood(&root);
    let want = source_stamp(&root, &blood)?;
    if lib_path.is_file()
        && std::fs::read_to_string(&stamp_path).ok().as_deref() == Some(want.as_str())
    {
        return Ok(lib_path);
    }
    let _lock = acquire_build_lock(&out_dir.join("build.lock"))?;
    let want = source_stamp(&root, &blood)?;
    if lib_path.is_file()
        && std::fs::read_to_string(&stamp_path).ok().as_deref() == Some(want.as_str())
    {
        return Ok(lib_path);
    }
    let db_dir = out_dir.join("db");
    mkdir_private(&db_dir)?;
    static TEMP_COUNTER: AtomicUsize = AtomicUsize::new(0);
    let unique = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_lib = out_dir.join(format!("{lib_name}.tmp.{}.{}", std::process::id(), unique));
    let dev = std::env::var("BAKU_TEST_GPU_HOOK_DEV")
        .map(|v| v == "1")
        .unwrap_or(false);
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
    let stamp_tmp = out_dir.join(format!("stamp.tmp.{}.{}", std::process::id(), unique));
    std::fs::write(&stamp_tmp, &want).map_err(|e| format!("write {}: {e}", stamp_tmp.display()))?;
    replace_file(&stamp_tmp, &stamp_path)?;
    Ok(lib_path)
}

fn install_once() -> Result<(), String> {
    if super::is_installed() {
        return Ok(());
    }
    let lib_path = build_or_reuse_cdylib()?;
    let syms = load_symbols(&lib_path)?;
    THREAD_ENTER.store(syms.enter, Ordering::Release);
    TRAP_CODE.store(syms.trap_code, Ordering::Release);
    TRAP_MSG.store(syms.trap_msg, Ordering::Release);
    ensure_thread_entered();
    if syms.set_thread_hooks != 0 {
        // SAFETY: resolved from the pinned `ba_gpu` cdylib.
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
    // SAFETY: resolved from the pinned `ba_gpu` cdylib.
    let init: InitFn = unsafe { std::mem::transmute(syms.init) };
    let tramp = unsafe { init() };
    if tramp == 0 {
        return Err("ba_gpu_hook_init returned 0".to_owned());
    }
    super::install(Some((dispatch_with_thread_enter, tramp)));
    Ok(())
}
