//! Stateless runtime metadata, path, hashing, file-lock, SDK pack, extension
//! discovery, subprocess, monotonic clock, and ABI-tag helpers (`RT_*`).

use crate::{
    decode_bsl, decode_bsl_kv, decode_bsl_prefix, encode_bsl, read_lp, set_err, set_err_vec,
    set_out, set_out_vec,
};
use crate::engine_ops;
use std::collections::HashMap;
use std::fs::{self, File};
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};
use std::time::{Instant, UNIX_EPOCH};

const RT_VERSION: u32 = 1;
const RT_DAEMON_VERSION: u32 = 2;
const RT_BUILD_ID: u32 = 3;
const RT_DIRECT_ABI_TAG: u32 = 4;
const RT_DIRECT_ABI_INFO: u32 = 5;
const RT_RESOLVE_RUNTIME_ROOT: u32 = 6;
const RT_SOCKET_PATH_FOR: u32 = 7;
const RT_LIFE_LOCK_PATH: u32 = 8;
const RT_PRUNE_STALE_SCRATCH: u32 = 9;
const RT_SEED_CYCLES_ENV: u32 = 10;
const RT_BOOT_STAGE: u32 = 12;
const RT_RUNTIME_FS_NETWORK: u32 = 13;
const RT_SESSION_REMOVE_OWN: u32 = 14;
const RT_TASKS_JOB_ENDED: u32 = 15;
const RT_WRITE_DIAG: u32 = 16;
const RT_PERF_RING_CONFIG: u32 = 17;
const RT_PERF_RING_FLUSH: u32 = 18;
const RT_BLAKE3_HEX: u32 = 19;
const RT_SDK_FILES_PACK: u32 = 20;
const RT_DISCOVER_BLOOD_EXTS: u32 = 21;
const RT_CURRENT_EXE: u32 = 22;
const RT_CURRENT_DIR: u32 = 23;
const RT_CANONICALIZE: u32 = 24;
const RT_FILE_STAMP: u32 = 25;
const RT_IS_EXECUTABLE: u32 = 26;
const RT_OS_ARCH: u32 = 27;
const RT_MONOTONIC_NS: u32 = 28;
const RT_RUN_PROCESS: u32 = 29;
const RT_FILE_LOCK_ACQUIRE: u32 = 30;
const RT_FILE_LOCK_RELEASE: u32 = 31;
const RT_SESSION_REGISTER: u32 = 32;
const RT_SET_ENGINE_READY: u32 = 33;
const RT_CURRENT_RSS: u32 = 34;
const RT_VALIDATE_SESSION_ID: u32 = 35;
const RT_LIFE_LOCK_RECORD: u32 = 36;
const RT_MARK_WORK: u32 = 37;
const RT_WORK_IDLE_MS: u32 = 38;

static FILE_LOCKS: LazyLock<Mutex<HashMap<i64, File>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static NEXT_LOCK_ID: AtomicI64 = AtomicI64::new(1);
static MONO_EPOCH: OnceLock<Instant> = OnceLock::new();

pub(crate) fn monotonic_ns_now() -> u64 {
    let epoch = MONO_EPOCH.get_or_init(Instant::now);
    u64::try_from(epoch.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// Compute the cached non-zero 64-bit ABI tag for direct `libba_ffi`-linked Blood plugins.
pub(crate) fn direct_abi_tag() -> u64 {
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

fn as_utf8(bytes: &[u8]) -> Result<&str, String> {
    std::str::from_utf8(bytes).map_err(|e| format!("invalid UTF-8 argument: {e}"))
}

fn root_session(payload: &[u8]) -> Result<(String, String), String> {
    let items = decode_bsl(payload)?;
    if items.len() < 2 {
        return Err(format!(
            "expected BSL1 [root, session], got {} items",
            items.len()
        ));
    }
    Ok((items[0].clone(), items[1].clone()))
}

fn read_u32(payload: &[u8]) -> Result<u32, String> {
    if payload.len() < 4 {
        return Err("expected u32 LE payload".into());
    }
    Ok(u32::from_le_bytes(payload[0..4].try_into().unwrap()))
}

pub(crate) fn runtime_dispatch(op: u32, payload: &[u8]) -> i32 {
    match op {
        RT_VERSION => {
            set_out(ba_cli::host_bridge::version_string());
            0
        }
        RT_DAEMON_VERSION => {
            set_out(engine_ops::daemon_version());
            0
        }
        RT_BUILD_ID => {
            set_out(engine_ops::build_id());
            0
        }
        RT_DIRECT_ABI_TAG => {
            set_out(direct_abi_tag().to_le_bytes());
            0
        }
        RT_DIRECT_ABI_INFO => {
            // Exact 20-byte HostCaps body (matches PR #554 & ba-cli::host_bridge::cli_probe_direct_host):
            // flags: u32 LE, abi_version: u32 LE, struct_size: u32 LE, abi_tag: u64 LE.
            let mut buf = [0u8; 20];
            buf[0..4].copy_from_slice(&1u32.to_le_bytes());
            buf[4..8].copy_from_slice(&ba_ffi::BA_HOST_API.abi_version.to_le_bytes());
            buf[8..12].copy_from_slice(&ba_ffi::BA_HOST_API.struct_size.to_le_bytes());
            buf[12..20].copy_from_slice(&direct_abi_tag().to_le_bytes());
            set_out(buf);
            0
        }
        RT_RESOLVE_RUNTIME_ROOT => match as_utf8(payload) {
            Ok(raw) => {
                let root = ba_supervisor::resolve_runtime_root(if raw.is_empty() {
                    None
                } else {
                    Some(Path::new(raw))
                });
                set_out(root.to_string_lossy().as_bytes());
                0
            }
            Err(e) => {
                set_err(e);
                1
            }
        },
        RT_SOCKET_PATH_FOR => match root_session(payload) {
            Ok((root, session)) => {
                let path = ba_supervisor::socket_path_for(Path::new(&root), &session);
                set_out(path.to_string_lossy().as_bytes());
                0
            }
            Err(e) => {
                set_err(e);
                1
            }
        },
        RT_LIFE_LOCK_PATH => match root_session(payload) {
            Ok((root, session)) => {
                let path = ba_supervisor::life_lock_path(Path::new(&root), &session);
                set_out(path.to_string_lossy().as_bytes());
                0
            }
            Err(e) => {
                set_err(e);
                1
            }
        },
        RT_PRUNE_STALE_SCRATCH => match as_utf8(payload) {
            Ok(root) => {
                ba_supervisor::liveness::prune_stale_scratch_dirs(Path::new(root));
                0
            }
            Err(e) => {
                set_err(e);
                1
            }
        },
        RT_SEED_CYCLES_ENV => match engine_ops::seed_cycles_env() {
            Ok(()) => 0,
            Err(e) => {
                set_err(e);
                1
            }
        },
        RT_BOOT_STAGE => match read_u32(payload) {
            Ok(stage) => {
                engine_ops::boot_stage(stage);
                0
            }
            Err(e) => {
                set_err(e);
                -1
            }
        },
        RT_RUNTIME_FS_NETWORK => match as_utf8(payload) {
            Ok(root) => {
                if let Some(fs_name) = ba_supervisor::runtime_fs_network(Path::new(root)) {
                    set_out(fs_name);
                }
                0
            }
            Err(e) => {
                set_err(e);
                1
            }
        },
        RT_SESSION_REMOVE_OWN => match root_session(payload) {
            Ok((root, session)) => {
                ba_supervisor::session::remove_own_record(Path::new(&root), &session);
                0
            }
            Err(e) => {
                set_err(e);
                1
            }
        },
        RT_TASKS_JOB_ENDED => match decode_bsl(payload) {
            Ok(items) if items.len() >= 4 => {
                match engine_ops::tasks_job_ended(
                    Path::new(&items[0]),
                    &items[1],
                    &items[2],
                    &items[3],
                ) {
                    Ok(()) => 0,
                    Err(e) => {
                        set_err(e);
                        1
                    }
                }
            }
            Ok(items) => {
                set_err(format!(
                    "expected BSL1 [root, session, job_id, state], got {}",
                    items.len()
                ));
                -1
            }
            Err(e) => {
                set_err(e);
                -1
            }
        },
        RT_WRITE_DIAG => {
            let (items, rest) = match decode_bsl_prefix(payload) {
                Ok(v) => v,
                Err(e) => {
                    set_err(e);
                    return -1;
                }
            };
            if items.len() < 2 || rest.len() < 4 + 8 + 8 + 1 {
                set_err("truncated RT_WRITE_DIAG payload");
                return -1;
            }
            let pid = u32::from_le_bytes(rest[0..4].try_into().unwrap());
            let last_rss = u64::from_le_bytes(rest[4..12].try_into().unwrap());
            let peak_rss = u64::from_le_bytes(rest[12..20].try_into().unwrap());
            let clean_exit = rest[20] != 0;
            engine_ops::write_diag(
                Path::new(&items[0]),
                &items[1],
                pid,
                last_rss,
                peak_rss,
                clean_exit,
            );
            0
        }
        RT_PERF_RING_CONFIG => match root_session(payload) {
            Ok((root, session)) => {
                engine_ops::perf_ring_config(Path::new(&root), &session);
                0
            }
            Err(e) => {
                set_err(e);
                -1
            }
        },
        RT_PERF_RING_FLUSH => {
            let trigger = if payload.len() >= 4 {
                u32::from_le_bytes(payload[0..4].try_into().unwrap())
            } else {
                0
            };
            match engine_ops::perf_ring_flush(trigger) {
                Ok(Some(path)) => {
                    set_out(path.to_string_lossy().as_bytes());
                    0
                }
                Ok(None) => {
                    set_out(b"");
                    0
                }
                Err(e) => {
                    set_err(e);
                    -1
                }
            }
        }
        RT_BLAKE3_HEX => {
            let hex = blake3::hash(payload).to_hex();
            set_out(hex.as_bytes());
            0
        }
        RT_SDK_FILES_PACK => {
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
        }
        RT_DISCOVER_BLOOD_EXTS => {
            let cwd = if payload.is_empty() {
                std::env::current_dir().ok()
            } else {
                match as_utf8(payload) {
                    Ok(s) => Some(Path::new(s).to_path_buf()),
                    Err(e) => {
                        set_err(e);
                        return 1;
                    }
                }
            };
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
        }
        RT_CURRENT_EXE => match std::env::current_exe() {
            Ok(p) => {
                set_out(p.to_string_lossy().as_bytes());
                0
            }
            Err(e) => {
                set_err(e.to_string());
                1
            }
        },
        RT_CURRENT_DIR => match std::env::current_dir() {
            Ok(p) => {
                set_out(p.to_string_lossy().as_bytes());
                0
            }
            Err(e) => {
                set_err(e.to_string());
                1
            }
        },
        RT_CANONICALIZE => match as_utf8(payload).and_then(|p| {
            fs::canonicalize(p).map_err(|e| e.to_string())
        }) {
            Ok(p) => {
                set_out(p.to_string_lossy().as_bytes());
                0
            }
            Err(e) => {
                set_err(e);
                1
            }
        },
        RT_FILE_STAMP => {
            let path = match as_utf8(payload) {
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
        }
        RT_IS_EXECUTABLE => {
            let Ok(path) = as_utf8(payload) else {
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
        }
        RT_OS_ARCH => {
            // Exact PR #554 format: BSL1 [OS, ARCH, DLL_EXTENSION, EXE_SUFFIX].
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
        }
        RT_MONOTONIC_NS => {
            set_out(monotonic_ns_now().to_le_bytes());
            0
        }
        RT_RUN_PROCESS => run_process(payload),
        RT_FILE_LOCK_ACQUIRE => file_lock_acquire(payload),
        RT_FILE_LOCK_RELEASE => {
            if payload.len() < 8 {
                set_err("expected i64 LE lock handle");
                return -1;
            }
            let handle = i64::from_le_bytes(payload[0..8].try_into().unwrap());
            if handle >= 1 {
                let file = FILE_LOCKS
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&handle);
                drop(file);
            }
            0
        }
        RT_SESSION_REGISTER => {
            // The supervisor writes the session record; the daemon only validates
            // the session id and socket path (matching `ba-daemon/src/lib.rs`).
            match decode_bsl(payload) {
                Ok(items) if items.len() >= 3 => {
                    if let Err(e) = ba_supervisor::validate_session_id(&items[1]) {
                        set_err(e.to_string());
                        return -1;
                    }
                    if !items[2].is_empty()
                        && let Err(e) = ba_supervisor::check_socket_path(
                            Path::new(&items[2]),
                            Path::new(&items[0]),
                        )
                    {
                        set_err(format!("{e}. {}", e.hint()));
                        return -1;
                    }
                    0
                }
                Ok(_) => 0,
                Err(e) => {
                    set_err(e);
                    -1
                }
            }
        }
        RT_SET_ENGINE_READY => {
            let ready = payload.first().copied().unwrap_or(0) != 0;
            engine_ops::set_engine_ready(ready);
            0
        }
        RT_CURRENT_RSS => {
            let rss = ba_supervisor::residency::memory::rss().unwrap_or(0);
            set_out(rss.to_le_bytes());
            0
        }
        RT_VALIDATE_SESSION_ID => match as_utf8(payload) {
            Ok(session) => match ba_supervisor::validate_session_id(session) {
                Ok(()) => 0,
                Err(e) => {
                    set_err(e.to_string());
                    -1
                }
            },
            Err(e) => {
                set_err(e);
                -1
            }
        },
        RT_LIFE_LOCK_RECORD => match read_u32(payload) {
            Ok(pid) => {
                set_out_vec(engine_ops::life_lock_record(pid));
                0
            }
            Err(e) => {
                set_err(e);
                -1
            }
        },
        RT_MARK_WORK => {
            engine_ops::mark_work();
            0
        }
        RT_WORK_IDLE_MS => {
            set_out(engine_ops::work_idle_ms().to_le_bytes());
            0
        }
        #[cfg(feature = "farm")]
        40 => crate::farm_engine::render_child_op(payload),
        #[cfg(feature = "farm")]
        41 => crate::farm_engine::remote_run_op(payload),
        #[cfg(feature = "farm")]
        42 => crate::farm_engine::remote_edit_op(payload),
        #[cfg(feature = "farm")]
        43 => crate::gpu_probe::gpu_probe_op(payload),
        #[cfg(feature = "farm")]
        44 => crate::farm_engine::verify_exr_op(payload),
        #[cfg(feature = "farm")]
        45 => crate::service_ops::farm_paths_op(payload),
        #[cfg(feature = "farm")]
        46 => crate::service_ops::service_op(payload),
        #[cfg(feature = "farm")]
        47 => crate::service_ops::gpu_slot_op(payload),
        #[cfg(feature = "farm")]
        48 => crate::service_ops::cli_cloud_rpc_op(payload),
        #[cfg(feature = "farm")]
        49 => crate::service_ops::cloud_mock_env_op(payload),
        #[cfg(not(feature = "farm"))]
        40..=48 => {
            set_err("farm feature is not enabled in this build");
            -1
        }
        #[cfg(not(feature = "farm"))]
        49 => {
            let _ = payload;
            0
        }
        other => {
            set_err(format!("unknown runtime op {other}"));
            -1
        }
    }
}

fn run_process(payload: &[u8]) -> i32 {
    // Input: lp(argv_bsl) + lp(cwd) + lp(env_bsl).
    // Output (exact PR #554): rc = exit code, TLS out = stdout, TLS err = stderr.
    let parsed = (|| -> Result<_, String> {
        let (argv_raw, rest) = read_lp(payload)?;
        let (cwd_raw, rest) = read_lp(rest)?;
        let (env_raw, _) = read_lp(rest)?;
        let argv = decode_bsl(argv_raw)?;
        if argv.is_empty() {
            return Err("run_process requires non-empty argv".into());
        }
        let cwd = as_utf8(cwd_raw)?;
        let env_kv = decode_bsl_kv(env_raw)?;
        Ok((argv, cwd, env_kv))
    })();
    let (argv, cwd, env_kv) = match parsed {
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
    let user_set_blood_cache =
        std::env::var_os("BLOOD_CACHE_DIR").is_some_and(|v| !v.is_empty());
    for (k, v) in env_kv {
        if k == "BLOOD_DB" && v.is_empty() {
            cmd.env_remove(&k);
            continue;
        }
        if k == "BLOOD_CACHE_DIR" && !v.is_empty() && !user_set_blood_cache {
            let dir = std::path::Path::new(&v);
            let _ = std::fs::create_dir_all(dir);
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
            }
        }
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
}

fn file_lock_acquire(payload: &[u8]) -> i32 {
    let path = match as_utf8(payload) {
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
    set_out(id.to_le_bytes());
    0
}