//! Test-only loader for the real pure-Blood `ba_supervisor` control-plane hook.
//!
//! Standalone `cargo test` binaries for `ba-commands` do not boot through `ba`
//! or `ba-daemon`, so they install the actual `blood/ba-supervisor` cdylib once
//! per process instead of duplicating any schema or queue logic in Rust.

use ba_core::engine_abi::cp_hook::{self, CpHookFn, WriteOutFn};
use std::cell::Cell;
use std::ffi::CStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Once;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, UNIX_EPOCH};

type InitFn = unsafe extern "C" fn() -> u64;
type ThreadEnterFn = unsafe extern "C" fn() -> i32;
type TrapCodeFn = unsafe extern "C" fn() -> i32;
type TrapMsgFn = unsafe extern "C" fn() -> *const std::ffi::c_char;

static INIT: Once = Once::new();
static THREAD_ENTER: AtomicUsize = AtomicUsize::new(0);
static TRAP_CODE: AtomicUsize = AtomicUsize::new(0);
static TRAP_MSG: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static ENTERED: Cell<bool> = const { Cell::new(false) };
}

unsafe extern "C" fn dispatch_with_thread_enter(
    ctx: u64,
    op: u32,
    in_ptr: *const u8,
    in_len: usize,
    write_out: WriteOutFn,
    write_ctx: u64,
) -> i32 {
    ENTERED.with(|flag| {
        if !flag.get() {
            let enter = THREAD_ENTER.load(Ordering::Acquire);
            if enter != 0 {
                // SAFETY: resolved from the pinned `ba_supervisor` cdylib.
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
    // SAFETY: `ctx` is the `CpHookFn` trampoline returned by `ba_sup_cp_hook_init`
    // from a permanently loaded cdylib.
    let tramp: CpHookFn = unsafe { std::mem::transmute(raw) };
    let rc = unsafe { tramp(0, op, in_ptr, in_len, write_out, write_ctx) };
    let tc_addr = TRAP_CODE.load(Ordering::Acquire);
    if tc_addr != 0 {
        // SAFETY: resolved from the pinned `ba_supervisor` cdylib.
        let tc: TrapCodeFn = unsafe { std::mem::transmute(tc_addr) };
        let code = unsafe { tc() };
        if code != 0 {
            let tm_addr = TRAP_MSG.load(Ordering::Acquire);
            let msg = if tm_addr != 0 {
                // SAFETY: resolved from the pinned `ba_supervisor` cdylib.
                let tm: TrapMsgFn = unsafe { std::mem::transmute(tm_addr) };
                let p = unsafe { tm() };
                if p.is_null() {
                    format!("blood cp_hook trapped (op={op}, code={code})")
                } else {
                    let s = unsafe { CStr::from_ptr(p) }.to_string_lossy();
                    format!("blood cp_hook trapped (op={op}, code={code}): {s}")
                }
            } else {
                format!("blood cp_hook trapped (op={op}, code={code})")
            };
            unsafe { write_out(write_ctx, msg.as_ptr(), msg.len()) };
            return -1;
        }
    }
    rc
}

/// Ensure the real pure-Blood `cp_hook` is installed for this test process.
pub fn ensure() {
    if cp_hook::is_installed() {
        return;
    }
    INIT.call_once(|| {
        if cp_hook::is_installed() {
            return;
        }
        if let Err(err) = install_once() {
            eprintln!("[ba-commands test_cp_hook] {err}");
        }
    });
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("ba-commands sits at crates/ba-commands")
        .to_path_buf()
}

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

fn source_stamp(root: &Path) -> String {
    let mut hasher = blake3::Hasher::new();
    let mut files = Vec::new();
    for rel in [
        "blood/ba-supervisor",
        "blood/ba-spec",
        "blood/ba-protocol",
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

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else {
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

fn mkdir_private(dir: &Path) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

struct DirLock(PathBuf);
impl Drop for DirLock {
    fn drop(&mut self) {
        let _ = fs::remove_dir(&self.0);
    }
}

fn acquire_dir_lock(path: &Path) -> Result<DirLock, String> {
    let start = std::time::Instant::now();
    loop {
        match fs::create_dir(path) {
            Ok(()) => return Ok(DirLock(path.to_path_buf())),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                if start.elapsed() > Duration::from_secs(300) {
                    return Err(format!("timed out waiting for {}", path.display()));
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            Err(e) => return Err(format!("lock {}: {e}", path.display())),
        }
    }
}

fn build_or_reuse_cdylib() -> Result<PathBuf, String> {
    if let Some(explicit) = std::env::var_os("BAKU_TEST_CP_HOOK").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Ok(p);
        }
        return Err(format!("BAKU_TEST_CP_HOOK does not exist: {}", p.display()));
    }
    let root = repo_root();
    let out_dir = target_root(&root).join("blood-cp-hook");
    mkdir_private(&out_dir)?;
    let lib_name = if cfg!(windows) {
        "ba_sup_cp.dll"
    } else if cfg!(target_os = "macos") {
        "libba_sup_cp.dylib"
    } else {
        "libba_sup_cp.so"
    };
    let lib_path = out_dir.join(lib_name);
    let stamp_path = out_dir.join("stamp");
    let want = source_stamp(&root);
    if lib_path.is_file() && fs::read_to_string(&stamp_path).ok().as_deref() == Some(want.as_str())
    {
        return Ok(lib_path);
    }
    let _lock = acquire_dir_lock(&out_dir.join("build.lock"))?;
    let want = source_stamp(&root);
    if lib_path.is_file() && fs::read_to_string(&stamp_path).ok().as_deref() == Some(want.as_str())
    {
        return Ok(lib_path);
    }
    let db_dir = out_dir.join("db");
    mkdir_private(&db_dir)?;
    let blood = find_blood(&root);
    let tmp_lib = out_dir.join(format!("{lib_name}.tmp.{}", std::process::id()));
    let mut cmd = Command::new(&blood);
    cmd.current_dir(&root)
        .arg("--db")
        .arg(&db_dir)
        .arg("--no-color")
        .arg("build")
        .arg("blood/ba-supervisor")
        .arg("--dev")
        .arg("--emit")
        .arg("cdylib")
        .arg("-o")
        .arg(&tmp_lib)
        .env("BLOOD_DB", &db_dir);
    let out = cmd
        .output()
        .map_err(|e| format!("spawn {}: {e}", blood.display()))?;
    if !out.status.success() {
        let _ = fs::remove_file(&tmp_lib);
        return Err(format!(
            "blood build blood/ba-supervisor --emit cdylib failed ({}): {}{}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        ));
    }
    fs::rename(&tmp_lib, &lib_path)
        .map_err(|e| format!("rename {}: {e}", lib_path.display()))?;
    let _ = fs::write(&stamp_path, &want);
    Ok(lib_path)
}

#[cfg(unix)]
fn load_symbols(path: &Path) -> Result<(usize, usize, usize, usize), String> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let c_path = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| format!("NUL byte in {}", path.display()))?;
    let flags = libc::RTLD_NOW | libc::RTLD_LOCAL | libc::RTLD_NODELETE;
    // SAFETY: valid NUL-terminated path to the compiled `ba_supervisor` cdylib.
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
    let init = sym(c"ba_sup_cp_hook_init");
    if init == 0 {
        return Err(format!("missing ba_sup_cp_hook_init in {}", path.display()));
    }
    Ok((
        init,
        sym(c"blood_thread_enter"),
        sym(c"blood_last_trap_code"),
        sym(c"blood_last_trap_msg"),
    ))
}

#[cfg(windows)]
fn load_symbols(path: &Path) -> Result<(usize, usize, usize, usize), String> {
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
    let init = sym(c"ba_sup_cp_hook_init");
    if init == 0 {
        return Err(format!("missing ba_sup_cp_hook_init in {}", path.display()));
    }
    Ok((
        init,
        sym(c"blood_thread_enter"),
        sym(c"blood_last_trap_code"),
        sym(c"blood_last_trap_msg"),
    ))
}

fn install_once() -> Result<(), String> {
    let lib_path = build_or_reuse_cdylib()?;
    let (init_addr, enter_addr, tc_addr, tm_addr) = load_symbols(&lib_path)?;
    THREAD_ENTER.store(enter_addr, Ordering::Release);
    TRAP_CODE.store(tc_addr, Ordering::Release);
    TRAP_MSG.store(tm_addr, Ordering::Release);
    if enter_addr != 0 {
        // SAFETY: resolved from the pinned `ba_supervisor` cdylib.
        let f: ThreadEnterFn = unsafe { std::mem::transmute(enter_addr) };
        let _ = unsafe { f() };
    }
    ENTERED.with(|flag| flag.set(true));
    // SAFETY: resolved from the pinned `ba_supervisor` cdylib.
    let init: InitFn = unsafe { std::mem::transmute(init_addr) };
    let tramp = unsafe { init() };
    if tramp == 0 {
        return Err("ba_sup_cp_hook_init returned 0".to_owned());
    }
    cp_hook::install(Some((dispatch_with_thread_enter, tramp)));
    Ok(())
}