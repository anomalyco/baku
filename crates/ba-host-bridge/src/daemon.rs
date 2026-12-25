//! Daemon host C ABI bridge entry points for pure-Blood `ba-daemon`.

use crate::{
    bytes_arg, clear_tls, decode_bsl, decode_bsl_kv, encode_bsl, guard_i32, guard_u64, guard_unit,
    set_err, set_out, set_out_vec, str_arg,
};
use ba_daemon::host_bridge as dh;

/// Run the farm broker / helper entry point.
///
/// # Safety
/// When `argv_len > 0`, `argv_ptr` must be non-null and readable for `argv_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_daemon_farm_entry(
    argv_ptr: *const u8,
    argv_len: usize,
) -> i32 {
    guard_i32(|| {
        clear_tls();
        let bytes = match unsafe { bytes_arg(argv_ptr, argv_len) } {
            Ok(b) => b,
            Err(e) => {
                set_err(e);
                return 1;
            }
        };
        let argv = match decode_bsl(bytes) {
            Ok(v) => v,
            Err(e) => {
                set_err(e);
                return 1;
            }
        };
        dh::farm_entry(&argv)
    })
}

/// Run the isolated `--render-worker` entry point.
///
/// # Safety
/// Safe to call at daemon process startup via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_daemon_render_worker() -> i32 {
    guard_i32(|| {
        clear_tls();
        dh::render_worker()
    })
}

/// Emit a boot-stage marker (`0` = setup, `1` = engine, `2` = ready/socket).
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_daemon_boot_stage(stage: u32) {
    guard_unit(|| dh::boot_stage(stage))
}

/// Write any legacy renamed environment variable warning to TLS out (empty if none).
/// Returns `0` on success.
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_daemon_renamed_env_notice() -> i32 {
    guard_i32(|| {
        clear_tls();
        if let Some(notice) = dh::renamed_env_notice_current() {
            set_out(notice);
        }
        0
    })
}

/// Create a daemon host and initialize `NativeEngine` on its dedicated actor
/// thread. Returns a handle `>= 1`, or `0` on failure (with TLS err set).
///
/// # Safety
/// When `opts_len > 0`, `opts_ptr` must be non-null and readable for `opts_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_daemon_new(opts_ptr: *const u8, opts_len: usize) -> u64 {
    guard_u64(|| {
        clear_tls();
        let bytes = match unsafe { bytes_arg(opts_ptr, opts_len) } {
            Ok(b) => b,
            Err(e) => {
                set_err(e);
                return 0;
            }
        };
        let kv = match decode_bsl_kv(bytes) {
            Ok(v) => v,
            Err(e) => {
                set_err(e);
                return 0;
            }
        };
        dh::set_direct_host_info(true, crate::common::direct_abi_tag());
        match dh::daemon_new(&kv) {
            Ok(handle) => handle,
            Err(e) => {
                set_err(e);
                0
            }
        }
    })
}

/// Complete session registration (life lock, checkpoint resume, diag, watcher).
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_daemon_register_session(handle: u64, pid: u32) -> i32 {
    guard_i32(|| {
        clear_tls();
        match dh::daemon_register_session(handle, pid) {
            Ok(()) => 0,
            Err(e) => {
                set_err(e);
                1
            }
        }
    })
}

/// Unregister the session (remove socket/record, release life lock).
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_daemon_unregister_session(handle: u64) -> i32 {
    guard_i32(|| {
        clear_tls();
        match dh::daemon_unregister_session(handle) {
            Ok(()) => 0,
            Err(e) => {
                set_err(e);
                1
            }
        }
    })
}

/// Return `1` if the daemon is shutting down or stopping, `0` otherwise.
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_daemon_shutdown_flag(handle: u64) -> i32 {
    guard_i32(|| i32::from(dh::daemon_shutdown_flag(handle)))
}

/// Request daemon shutdown and wake the actor thread.
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_daemon_request_shutdown(handle: u64) {
    guard_unit(|| dh::daemon_request_shutdown(handle))
}

/// Return the number of queued + running jobs.
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_daemon_active_jobs(handle: u64) -> u64 {
    guard_u64(|| dh::daemon_active_jobs(handle))
}

/// Return the number of active tracked connections.
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_daemon_active_conns(handle: u64) -> u64 {
    guard_u64(|| dh::daemon_active_conns(handle))
}

/// Return the configured idle shutdown timeout in seconds (`0` = disabled).
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_daemon_idle_secs(handle: u64) -> u64 {
    guard_u64(|| dh::daemon_idle_secs(handle))
}

/// Return milliseconds elapsed since the last recorded work activity.
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_daemon_last_activity_ms_ago(handle: u64) -> u64 {
    guard_u64(|| dh::daemon_last_activity_ms_ago(handle))
}

/// Reset the daemon's idle activity clock to now.
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_daemon_touch_activity(handle: u64) {
    guard_unit(|| dh::daemon_touch_activity(handle))
}

/// Return `1` if an unclaimed eager-start lease has expired, `0` otherwise.
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_daemon_unclaimed_expired(handle: u64) -> i32 {
    guard_i32(|| i32::from(dh::daemon_unclaimed_expired(handle)))
}

/// Return the daemon's scene mutation / producer generation counter.
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_daemon_producer_gen(handle: u64) -> u64 {
    guard_u64(|| dh::daemon_producer_gen(handle))
}

/// Increment the daemon's active connection count without touching idle activity.
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_daemon_conn_enter(handle: u64) {
    guard_unit(|| dh::daemon_conn_enter(handle))
}

/// Decrement the daemon's active connection count without touching idle activity.
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_daemon_conn_leave(handle: u64) {
    guard_unit(|| dh::daemon_conn_leave(handle))
}

/// Return `1` if the daemon's session life lock is still held at its path, `0` otherwise.
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_daemon_life_lock_ok(handle: u64) -> i32 {
    guard_i32(|| i32::from(dh::daemon_life_lock_ok(handle)))
}

/// Validate a `BKU1` request envelope/body without dispatching it.
/// Returns `0` on success, or `1` with the verbatim decode error in TLS err.
///
/// # Safety
/// When `body_len > 0`, `body_ptr` must be non-null and readable for `body_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_daemon_bku1_validate(
    op: u8,
    id: u32,
    body_ptr: *const u8,
    body_len: usize,
) -> i32 {
    guard_i32(|| {
        clear_tls();
        let body = match unsafe { bytes_arg(body_ptr, body_len) } {
            Ok(b) => b,
            Err(e) => {
                set_err(e);
                return 1;
            }
        };
        match dh::daemon_bku1_validate(op, id, body) {
            Ok(()) => 0,
            Err(e) => {
                set_err(e);
                1
            }
        }
    })
}

/// Dispatch an already-authenticated unary `BKU1` request and write the raw
/// `BKU1` reply frame bytes to TLS out.
///
/// # Safety
/// When `body_len > 0`, `body_ptr` must be non-null and readable for `body_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_daemon_bku1_dispatch(
    handle: u64,
    op: u8,
    id: u32,
    body_ptr: *const u8,
    body_len: usize,
) -> i32 {
    guard_i32(|| {
        clear_tls();
        let body = match unsafe { bytes_arg(body_ptr, body_len) } {
            Ok(b) => b,
            Err(e) => {
                set_err(e);
                return 1;
            }
        };
        match dh::daemon_bku1_dispatch(handle, op, id, body) {
            Ok(reply) => {
                set_out_vec(reply);
                0
            }
            Err(e) => {
                set_err(e);
                1
            }
        }
    })
}

/// Dispatch an already-authenticated streaming `BKU1` request on `fd`.
/// Takes ownership of `fd` only when returning `0`.
///
/// # Safety
/// `fd` must be a valid open Unix socket descriptor when returning `0` (ownership
/// transfers to the spawned thread). When `body_len > 0`, `body_ptr` must be
/// non-null and readable for `body_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_daemon_bku1_stream_fd(
    handle: u64,
    fd: i32,
    op: u8,
    id: u32,
    body_ptr: *const u8,
    body_len: usize,
) -> i32 {
    guard_i32(|| {
        clear_tls();
        let body = match unsafe { bytes_arg(body_ptr, body_len) } {
            Ok(b) => b,
            Err(e) => {
                set_err(e);
                return 1;
            }
        };
        match dh::daemon_bku1_stream_fd(handle, fd, op, id, body) {
            Ok(()) => 0,
            Err(e) => {
                set_err(e);
                1
            }
        }
    })
}

/// Serve a `BKU2` connection on `fd` (magic already consumed).
/// Takes ownership of `fd` only when returning `0`.
///
/// # Safety
/// `fd` must be a valid open Unix socket descriptor; ownership transfers on `0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_daemon_serve_bku2_fd(handle: u64, fd: i32) -> i32 {
    guard_i32(|| {
        clear_tls();
        match dh::daemon_serve_bku2_fd(handle, fd) {
            Ok(()) => 0,
            Err(e) => {
                set_err(e);
                1
            }
        }
    })
}

/// Serve a legacy framed connection on `fd` with `preface` chained ahead of reads.
/// Takes ownership of `fd` only when returning `0`.
///
/// # Safety
/// `fd` must be a valid open Unix socket descriptor; ownership transfers on `0`.
/// When `preface_len > 0`, `preface_ptr` must be non-null and readable for `preface_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_daemon_serve_legacy_fd(
    handle: u64,
    fd: i32,
    preface_ptr: *const u8,
    preface_len: usize,
) -> i32 {
    guard_i32(|| {
        clear_tls();
        let preface = match unsafe { bytes_arg(preface_ptr, preface_len) } {
            Ok(b) => b,
            Err(e) => {
                set_err(e);
                return 1;
            }
        };
        match dh::daemon_serve_legacy_fd(handle, fd, preface) {
            Ok(()) => 0,
            Err(e) => {
                set_err(e);
                1
            }
        }
    })
}

/// Dispatch `program.run` directly to the daemon actor for a compiled Blood
/// plugin. Writes BSL1 key/value status pairs to TLS out on success.
///
/// # Safety
/// Each non-empty `(ptr, len)` pair must be non-null and readable for `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_daemon_run_blood_direct(
    handle: u64,
    plugin_ptr: *const u8,
    plugin_len: usize,
    args_ptr: *const u8,
    args_len: usize,
    opts_ptr: *const u8,
    opts_len: usize,
) -> i32 {
    guard_i32(|| {
        clear_tls();
        let plugin = match unsafe { str_arg(plugin_ptr, plugin_len) } {
            Ok(s) => s,
            Err(e) => {
                set_err(e);
                return 1;
            }
        };
        let args_kv = match unsafe { bytes_arg(args_ptr, args_len) }.and_then(decode_bsl_kv) {
            Ok(v) => v,
            Err(e) => {
                set_err(e);
                return 1;
            }
        };
        let opts_kv = match unsafe { bytes_arg(opts_ptr, opts_len) }.and_then(decode_bsl_kv) {
            Ok(v) => v,
            Err(e) => {
                set_err(e);
                return 1;
            }
        };
        match dh::daemon_run_blood_direct(handle, plugin, &args_kv, &opts_kv)
            .and_then(|items| encode_bsl(&items))
        {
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

/// Shut down and release a daemon host cleanly.
///
/// # Safety
/// Safe to call from any thread via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_daemon_free(handle: u64) {
    guard_unit(|| dh::daemon_free(handle))
}
