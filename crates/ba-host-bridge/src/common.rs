//! Common C ABI bridge helpers: version, paths, hashing, locks, SDK pack,
//! extension discovery, subprocess execution, monotonic clock, and OS/arch.

use crate::{
    bytes_arg, clear_tls, decode_bsl, decode_bsl_kv, encode_bsl, guard_i32, guard_i64, guard_u64,
    guard_unit, set_err, set_err_vec, set_out, set_out_vec, str_arg,
};
use std::collections::HashMap;
use std::fs::{self, File};
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};
use std::time::{Instant, UNIX_EPOCH};

static FILE_LOCKS: LazyLock<Mutex<HashMap<i64, File>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static NEXT_LOCK_ID: AtomicI64 = AtomicI64::new(1);
static MONO_EPOCH: OnceLock<Instant> = OnceLock::new();

pub(crate) fn monotonic_ns_now() -> u64 {
    let epoch = MONO_EPOCH.get_or_init(Instant::now);
    u64::try_from(epoch.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// Write `"ba <ver> (<commit> <date>)\n"` to TLS out.
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_version() -> i32 {
    guard_i32(|| {
        clear_tls();
        set_out(ba_cli::host_bridge::version_string());
        0
    })
}

/// Write `BA_BUILD_VERSION` (matching `ba-daemon`) to TLS out.
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_daemon_version() -> i32 {
    guard_i32(|| {
        clear_tls();
        set_out(ba_daemon::host_bridge::daemon_version());
        0
    })
}

/// Write `ba-daemon`'s build id (`BA_BUILD_COMMIT`) to TLS out.
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_build_id() -> i32 {
    guard_i32(|| {
        clear_tls();
        set_out(ba_daemon::host_bridge::build_id());
        0
    })
}

/// Write `std::env::current_exe()` as UTF-8 to TLS out.
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_current_exe() -> i32 {
    guard_i32(|| {
        clear_tls();
        match std::env::current_exe() {
            Ok(p) => {
                set_out(p.to_string_lossy().as_bytes());
                0
            }
            Err(e) => {
                set_err(e.to_string());
                1
            }
        }
    })
}

/// Write `std::env::current_dir()` as UTF-8 to TLS out.
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_current_dir() -> i32 {
    guard_i32(|| {
        clear_tls();
        match std::env::current_dir() {
            Ok(p) => {
                set_out(p.to_string_lossy().as_bytes());
                0
            }
            Err(e) => {
                set_err(e.to_string());
                1
            }
        }
    })
}

/// Canonicalize `path` and write the UTF-8 result to TLS out.
///
/// # Safety
/// When `path_len > 0`, `path_ptr` must be non-null and readable for `path_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_canonicalize(path_ptr: *const u8, path_len: usize) -> i32 {
    guard_i32(|| {
        clear_tls();
        let path = match unsafe { str_arg(path_ptr, path_len) } {
            Ok(s) => s,
            Err(e) => {
                set_err(e);
                return 1;
            }
        };
        match fs::canonicalize(path) {
            Ok(p) => {
                set_out(p.to_string_lossy().as_bytes());
                0
            }
            Err(e) => {
                set_err(e.to_string());
                1
            }
        }
    })
}

/// Write the 64-char lowercase hex BLAKE3 digest of `data` to TLS out.
///
/// # Safety
/// When `data_len > 0`, `data_ptr` must be non-null and readable for `data_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_blake3_hex(data_ptr: *const u8, data_len: usize) -> i32 {
    guard_i32(|| {
        clear_tls();
        let data = match unsafe { bytes_arg(data_ptr, data_len) } {
            Ok(b) => b,
            Err(e) => {
                set_err(e);
                return 1;
            }
        };
        let hex = blake3::hash(data).to_hex();
        set_out(hex.as_bytes());
        0
    })
}

/// Write `"<size>|<mtime_ns>"` (or `"0|0"` if missing) to TLS out.
/// Returns `0` if the file exists, `1` if missing/unreadable.
///
/// # Safety
/// When `path_len > 0`, `path_ptr` must be non-null and readable for `path_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_file_stamp(path_ptr: *const u8, path_len: usize) -> i32 {
    guard_i32(|| {
        clear_tls();
        let path = match unsafe { str_arg(path_ptr, path_len) } {
            Ok(s) => s,
            Err(e) => {
                set_out("0|0");
                set_err(e);
                return 1;
            }
        };
        match fs::metadata(path) {
            Ok(meta) => {
                let mtime_ns = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map_or(0, |d| d.as_nanos());
                set_out(format!("{}|{mtime_ns}", meta.len()));
                0
            }
            Err(_) => {
                set_out("0|0");
                1
            }
        }
    })
}

/// Return `1` if `path` is an executable regular file, `0` otherwise.
///
/// # Safety
/// When `path_len > 0`, `path_ptr` must be non-null and readable for `path_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_is_executable(path_ptr: *const u8, path_len: usize) -> i32 {
    guard_i32(|| {
        let Ok(path) = (unsafe { str_arg(path_ptr, path_len) }) else {
            return 0;
        };
        let p = Path::new(path);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            i32::from(
                p.metadata()
                    .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0),
            )
        }
        #[cfg(not(unix))]
        {
            i32::from(p.is_file())
        }
    })
}

/// Resolve the Baku runtime root and write it as UTF-8 to TLS out.
///
/// # Safety
/// When `len > 0`, `ptr` must be non-null and readable for `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_resolve_runtime_root(ptr: *const u8, len: usize) -> i32 {
    guard_i32(|| {
        clear_tls();
        let raw = match unsafe { str_arg(ptr, len) } {
            Ok(s) => s,
            Err(e) => {
                set_err(e);
                return 1;
            }
        };
        let root = ba_supervisor::resolve_runtime_root(if raw.is_empty() {
            None
        } else {
            Some(Path::new(raw))
        });
        set_out(root.to_string_lossy().as_bytes());
        0
    })
}

/// Compute the session socket path for `(root, session)` and write it to TLS out.
///
/// # Safety
/// Each non-empty `(ptr, len)` pair must be non-null and readable for `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_socket_path_for(
    root_ptr: *const u8,
    root_len: usize,
    session_ptr: *const u8,
    session_len: usize,
) -> i32 {
    guard_i32(|| {
        clear_tls();
        let (root, session) = match (
            unsafe { str_arg(root_ptr, root_len) },
            unsafe { str_arg(session_ptr, session_len) },
        ) {
            (Ok(r), Ok(s)) => (r, s),
            (Err(e), _) | (_, Err(e)) => {
                set_err(e);
                return 1;
            }
        };
        let path = ba_supervisor::socket_path_for(Path::new(root), session);
        set_out(path.to_string_lossy().as_bytes());
        0
    })
}

/// Prune stale scratch directories left by dead daemons in `root`.
///
/// # Safety
/// When `root_len > 0`, `root_ptr` must be non-null and readable for `root_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_prune_stale_scratch(
    root_ptr: *const u8,
    root_len: usize,
) -> i32 {
    guard_i32(|| {
        clear_tls();
        let root = match unsafe { str_arg(root_ptr, root_len) } {
            Ok(s) => s,
            Err(e) => {
                set_err(e);
                return 1;
            }
        };
        ba_supervisor::liveness::prune_stale_scratch_dirs(Path::new(root));
        0
    })
}

/// Populate `BA_CYCLES_WORKER` and `OCIO` from the discovered `lib/cycles` runtime.
///
/// # Safety
/// Must be called while the process is single-threaded (mutates process environment).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_seed_cycles_env() -> i32 {
    guard_i32(|| {
        clear_tls();
        match ba_daemon::host_bridge::seed_cycles_env() {
            Ok(()) => 0,
            Err(e) => {
                set_err(e);
                1
            }
        }
    })
}

/// Acquire an exclusive advisory lock on `path`, returning a handle `>= 1` or `-1`.
///
/// # Safety
/// When `path_len > 0`, `path_ptr` must be non-null and readable for `path_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_file_lock_acquire(path_ptr: *const u8, path_len: usize) -> i64 {
    guard_i64(|| {
        clear_tls();
        let path = match unsafe { str_arg(path_ptr, path_len) } {
            Ok(s) => Path::new(s),
            Err(e) => {
                set_err(e);
                return -1;
            }
        };
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
            && let Err(e) = fs::create_dir_all(parent)
        {
            set_err(e.to_string());
            return -1;
        }
        let file = match File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
        {
            Ok(f) => f,
            Err(e) => {
                set_err(e.to_string());
                return -1;
            }
        };
        if let Err(e) = file.lock() {
            set_err(e.to_string());
            return -1;
        }
        let id = NEXT_LOCK_ID.fetch_add(1, Ordering::Relaxed);
        if id < 1 {
            set_err("file lock handle space exhausted");
            return -1;
        }
        FILE_LOCKS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id, file);
        id
    })
}

/// Release a file lock handle returned by `ba_bridge_file_lock_acquire`.
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_file_lock_release(handle: i64) {
    guard_unit(|| {
        if handle < 1 {
            return;
        }
        let file = FILE_LOCKS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&handle);
        drop(file);
    })
}

/// Write packed BSL1 `(filename, content)` pairs for all bundled Blood SDK files
/// (matching `ba-cli::blood_compile::SDK_BLOOD_FILES`; no `hotload_shim.c`,
/// `hotload.blood`, or `baku.h`) to TLS out.
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_sdk_files_pack() -> i32 {
    guard_i32(|| {
        clear_tls();
        let files = ba_cli::host_bridge::sdk_blood_files();
        let iter = files.iter().flat_map(|(name, content)| [*name, *content]);
        match encode_bsl(iter) {
            Ok(buf) => {
                set_out_vec(buf);
                0
            }
            Err(e) => {
                set_err(e);
                1
            }
        }
    })
}

/// Discover installed Blood extension packages and write BSL1
/// `(package_name, package_dir)` pairs to TLS out.
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_discover_blood_exts() -> i32 {
    guard_i32(|| {
        clear_tls();
        let cwd = std::env::current_dir().ok();
        let (manifests, _errors) = ba_ext::native_v2::discover_manifests(&[], cwd.as_deref());
        let mut pkgs: Vec<_> = manifests
            .into_iter()
            .filter_map(|m| m.blood_package)
            .collect();
        pkgs.sort_by(|a, b| a.package_name.cmp(&b.package_name));
        pkgs.dedup_by(|a, b| a.package_name == b.package_name);
        let mut items = Vec::with_capacity(pkgs.len() * 2);
        for pkg in pkgs {
            items.push(pkg.package_name);
            items.push(pkg.package_dir.to_string_lossy().into_owned());
        }
        match encode_bsl(&items) {
            Ok(buf) => {
                set_out_vec(buf);
                0
            }
            Err(e) => {
                set_err(e);
                1
            }
        }
    })
}

/// Run a subprocess `argv[0]` with `argv[1..]`, optional `cwd`, and optional
/// `env_bsl` key/value pairs. Writes stdout to TLS out and stderr to TLS err.
/// Returns the exit code, or `-1` on spawn/argument error.
///
/// # Safety
/// Each non-empty `(ptr, len)` pair must be non-null and readable for `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_run_process(
    argv_ptr: *const u8,
    argv_len: usize,
    cwd_ptr: *const u8,
    cwd_len: usize,
    env_ptr: *const u8,
    env_len: usize,
) -> i32 {
    guard_i32(|| {
        clear_tls();
        let argv_bytes = match unsafe { bytes_arg(argv_ptr, argv_len) } {
            Ok(b) => b,
            Err(e) => {
                set_err(e);
                return -1;
            }
        };
        let argv = match decode_bsl(argv_bytes) {
            Ok(v) if !v.is_empty() => v,
            Ok(_) => {
                set_err("run_process requires non-empty argv");
                return -1;
            }
            Err(e) => {
                set_err(e);
                return -1;
            }
        };
        let cwd = match unsafe { str_arg(cwd_ptr, cwd_len) } {
            Ok(s) => s,
            Err(e) => {
                set_err(e);
                return -1;
            }
        };
        let env_bytes = match unsafe { bytes_arg(env_ptr, env_len) } {
            Ok(b) => b,
            Err(e) => {
                set_err(e);
                return -1;
            }
        };
        let env_kv = match decode_bsl_kv(env_bytes) {
            Ok(v) => v,
            Err(e) => {
                set_err(e);
                return -1;
            }
        };
        let mut cmd = Command::new(&argv[0]);
        cmd.args(&argv[1..]);
        if !cwd.is_empty() {
            cmd.current_dir(cwd);
        }
        for (k, v) in env_kv {
            cmd.env(k, v);
        }
        match cmd.output() {
            Ok(output) => {
                set_out_vec(output.stdout);
                set_err_vec(output.stderr);
                output.status.code().unwrap_or(-1)
            }
            Err(e) => {
                set_err(e.to_string());
                -1
            }
        }
    })
}

/// Return monotonic nanoseconds elapsed since the first call.
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_monotonic_ns() -> u64 {
    guard_u64(monotonic_ns_now)
}

/// Write BSL1 `[OS, ARCH, DLL_EXTENSION, EXE_SUFFIX]` to TLS out.
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_os_arch() -> i32 {
    guard_i32(|| {
        clear_tls();
        let items = [
            std::env::consts::OS,
            std::env::consts::ARCH,
            std::env::consts::DLL_EXTENSION,
            std::env::consts::EXE_SUFFIX,
        ];
        match encode_bsl(items) {
            Ok(buf) => {
                set_out_vec(buf);
                0
            }
            Err(e) => {
                set_err(e);
                1
            }
        }
    })
}

/// Compute the cached non-zero 64-bit ABI tag for direct `libba_ffi`-linked Blood plugins.
pub fn direct_abi_tag() -> u64 {
    static TAG: OnceLock<u64> = OnceLock::new();
    *TAG.get_or_init(|| {
        let mut h = blake3::Hasher::new();
        h.update(b"baku-direct-abi/v1\0");
        h.update(&ba_ffi::BA_HOST_API.abi_version.to_le_bytes());
        h.update(&ba_ffi::BA_HOST_API.struct_size.to_le_bytes());
        h.update(env!("BA_BUILD_VERSION").as_bytes());
        h.update(b"\0");
        h.update(env!("BA_BUILD_COMMIT").as_bytes());
        h.update(b"\0");
        h.update(include_bytes!("../../ba-ffi/include/baku.h"));
        let digest = h.finalize();
        let raw = u64::from_le_bytes(digest.as_bytes()[0..8].try_into().unwrap());
        if raw == 0 { 1 } else { raw }
    })
}

/// Return the 64-bit ABI tag for direct `libba_ffi`-linked Blood plugins.
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_direct_abi_tag() -> u64 {
    guard_u64(direct_abi_tag)
}

/// Write 20 packed LE bytes (`flags=1: u32, abi_version: u32, struct_size: u32, abi_tag: u64`)
/// to TLS out.
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_direct_abi_info() -> i32 {
    guard_i32(|| {
        clear_tls();
        let mut buf = [0u8; 20];
        buf[0..4].copy_from_slice(&1u32.to_le_bytes());
        buf[4..8].copy_from_slice(&ba_ffi::BA_HOST_API.abi_version.to_le_bytes());
        buf[8..12].copy_from_slice(&ba_ffi::BA_HOST_API.struct_size.to_le_bytes());
        buf[12..20].copy_from_slice(&direct_abi_tag().to_le_bytes());
        set_out(buf);
        0
    })
}
