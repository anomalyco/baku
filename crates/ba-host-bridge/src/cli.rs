//! CLI C ABI bridge entry points for pure-Blood `ba`.

use crate::{
    bytes_arg, clear_tls, decode_bsl, decode_bsl_kv, encode_bsl, guard_i32, guard_unit, set_err,
    set_out_vec, str_arg,
};
use ba_cli::args::Globals;
use ba_cli::host_bridge as ch;

unsafe fn parse_globals_arg(ptr: *const u8, len: usize) -> Result<Globals, String> {
    let bytes = unsafe { bytes_arg(ptr, len) }?;
    let kv = decode_bsl_kv(bytes)?;
    ch::parse_globals(&kv)
}

unsafe fn parse_args_arg(ptr: *const u8, len: usize) -> Result<Vec<String>, String> {
    let bytes = unsafe { bytes_arg(ptr, len) }?;
    decode_bsl(bytes)
}

/// Capture cloud provider keys from the environment before dispatch.
///
/// # Safety
/// Should be called at single-threaded CLI startup via the C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_cli_capture_cloud_keys() {
    guard_unit(ch::capture_cloud_keys)
}

/// Apply per-process CLI initialization (extension policy, scratch prune, GPU gate).
///
/// # Safety
/// When `globals_len > 0`, `globals_ptr` must be non-null and readable for `globals_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_cli_init(globals_ptr: *const u8, globals_len: usize) -> i32 {
    guard_i32(|| {
        clear_tls();
        let globals = match unsafe { parse_globals_arg(globals_ptr, globals_len) } {
            Ok(g) => g,
            Err(e) => {
                set_err(e);
                return 2;
            }
        };
        ch::cli_init(&globals);
        0
    })
}

/// Dispatch local registry / help / preset verbs (`0..=8`).
///
/// # Safety
/// Each non-empty `(ptr, len)` pair must be non-null and readable for `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_cli_registry(
    verb: u32,
    globals_ptr: *const u8,
    globals_len: usize,
    args_ptr: *const u8,
    args_len: usize,
) -> i32 {
    guard_i32(|| {
        clear_tls();
        let globals = match unsafe { parse_globals_arg(globals_ptr, globals_len) } {
            Ok(g) => g,
            Err(e) => {
                set_err(e);
                return 2;
            }
        };
        let args = match unsafe { parse_args_arg(args_ptr, args_len) } {
            Ok(a) => a,
            Err(e) => {
                set_err(e);
                return 2;
            }
        };
        match ch::cli_registry(verb, &globals, &args) {
            Ok(code) => code,
            Err(e) => {
                set_err(e);
                2
            }
        }
    })
}

/// Run `ba edit ...`.
///
/// # Safety
/// Each non-empty `(ptr, len)` pair must be non-null and readable for `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_cli_edit_exec(
    globals_ptr: *const u8,
    globals_len: usize,
    args_ptr: *const u8,
    args_len: usize,
) -> i32 {
    guard_i32(|| {
        clear_tls();
        let globals = match unsafe { parse_globals_arg(globals_ptr, globals_len) } {
            Ok(g) => g,
            Err(e) => {
                set_err(e);
                return 2;
            }
        };
        let args = match unsafe { parse_args_arg(args_ptr, args_len) } {
            Ok(a) => a,
            Err(e) => {
                set_err(e);
                return 2;
            }
        };
        ch::cli_edit_exec(&globals, &args)
    })
}

/// Dispatch a built-in CLI subcommand (`daemon`, `session_list`, `observe`, etc.).
///
/// # Safety
/// Each non-empty `(ptr, len)` pair must be non-null and readable for `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_cli_subcmd(
    verb_ptr: *const u8,
    verb_len: usize,
    globals_ptr: *const u8,
    globals_len: usize,
    args_ptr: *const u8,
    args_len: usize,
) -> i32 {
    guard_i32(|| {
        clear_tls();
        let verb = match unsafe { str_arg(verb_ptr, verb_len) } {
            Ok(s) => s,
            Err(e) => {
                set_err(e);
                return 2;
            }
        };
        let globals = match unsafe { parse_globals_arg(globals_ptr, globals_len) } {
            Ok(g) => g,
            Err(e) => {
                set_err(e);
                return 2;
            }
        };
        let args = match unsafe { parse_args_arg(args_ptr, args_len) } {
            Ok(a) => a,
            Err(e) => {
                set_err(e);
                return 2;
            }
        };
        match ch::cli_subcmd(verb, &globals, &args) {
            Ok(code) => code,
            Err(e) => {
                set_err(e);
                2
            }
        }
    })
}

/// Run a registered `ba-spec` command (or `status` / `lint` / `bake`).
///
/// # Safety
/// Each non-empty `(ptr, len)` pair must be non-null and readable for `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_cli_run_command(
    cmd_ptr: *const u8,
    cmd_len: usize,
    globals_ptr: *const u8,
    globals_len: usize,
    args_ptr: *const u8,
    args_len: usize,
) -> i32 {
    guard_i32(|| {
        clear_tls();
        let cmd = match unsafe { str_arg(cmd_ptr, cmd_len) } {
            Ok(s) => s,
            Err(e) => {
                set_err(e);
                return 2;
            }
        };
        let globals = match unsafe { parse_globals_arg(globals_ptr, globals_len) } {
            Ok(g) => g,
            Err(e) => {
                set_err(e);
                return 2;
            }
        };
        let args = match unsafe { parse_args_arg(args_ptr, args_len) } {
            Ok(a) => a,
            Err(e) => {
                set_err(e);
                return 2;
            }
        };
        ch::run_command(&globals, cmd, &args)
    })
}

/// Execute a pre-compiled Blood plugin with `run_cmd.rs`'s exact daemon/ephemeral
/// exchange and output/error formatting.
///
/// # Safety
/// Each non-empty `(ptr, len)` pair must be non-null and readable for `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_cli_program_run_rpc(
    globals_ptr: *const u8,
    globals_len: usize,
    req_ptr: *const u8,
    req_len: usize,
) -> i32 {
    guard_i32(|| {
        clear_tls();
        let globals = match unsafe { parse_globals_arg(globals_ptr, globals_len) } {
            Ok(g) => g,
            Err(e) => {
                set_err(e);
                return 2;
            }
        };
        let req_kv = match unsafe { bytes_arg(req_ptr, req_len) }.and_then(decode_bsl_kv) {
            Ok(v) => v,
            Err(e) => {
                set_err(e);
                return 2;
            }
        };
        let mut req_kv = req_kv;
        if let Some((_, raw)) = req_kv.iter().find(|(k, _)| k == "start_ns")
            && let Ok(start_ns) = raw.trim().parse::<u64>()
        {
            let elapsed_ns = crate::common::monotonic_ns_now().saturating_sub(start_ns);
            req_kv.push(("_elapsed_before_ns".to_owned(), elapsed_ns.to_string()));
        }
        ch::cli_program_run_rpc(&globals, &req_kv)
    })
}

/// Resolve (and auto-start unless `--no-start`) the daemon session, writing
/// BSL1 `[socket_path, token, session_id]` to TLS out.
///
/// # Safety
/// When `globals_len > 0`, `globals_ptr` must be non-null and readable for `globals_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_cli_ensure_daemon(
    globals_ptr: *const u8,
    globals_len: usize,
) -> i32 {
    guard_i32(|| {
        clear_tls();
        let globals = match unsafe { parse_globals_arg(globals_ptr, globals_len) } {
            Ok(g) => g,
            Err(e) => {
                set_err(e);
                return 2;
            }
        };
        match ch::cli_ensure_daemon(&globals) {
            Ok((sock, token, session_id)) => match encode_bsl([sock, token, session_id]) {
                Ok(buf) => {
                    set_out_vec(buf);
                    0
                }
                Err(e) => {
                    set_err(e);
                    1
                }
            },
            Err((code, msg)) => {
                set_err(msg);
                if code == 0 { 1 } else { code }
            }
        }
    })
}

/// Print a protocol-shaped CLI error to stderr and return the exit code.
///
/// # Safety
/// Each non-empty `(ptr, len)` pair must be non-null and readable for `len` bytes.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_cli_print_error(
    code_ptr: *const u8,
    code_len: usize,
    msg_ptr: *const u8,
    msg_len: usize,
    hint_ptr: *const u8,
    hint_len: usize,
    exit_code: i32,
    pretty: u32,
) -> i32 {
    guard_i32(|| {
        let code = unsafe { str_arg(code_ptr, code_len) }.unwrap_or("INTERNAL_ERROR");
        let msg = unsafe { str_arg(msg_ptr, msg_len) }.unwrap_or("");
        let hint = unsafe { str_arg(hint_ptr, hint_len) }.unwrap_or("");
        ch::cli_print_error(code, msg, hint, exit_code, pretty != 0)
    })
}

/// Return `1` if `cmd` is handled by `diff_cmd`, `0` otherwise.
///
/// # Safety
/// When `cmd_len > 0`, `cmd_ptr` must be non-null and readable for `cmd_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_cli_is_diff_cmd(cmd_ptr: *const u8, cmd_len: usize) -> i32 {
    guard_i32(|| {
        let Ok(cmd) = (unsafe { str_arg(cmd_ptr, cmd_len) }) else {
            return 0;
        };
        i32::from(ch::cli_is_diff_cmd(cmd))
    })
}

/// Return `1` if `cmd` is a task-system command word, `0` otherwise.
///
/// # Safety
/// When `cmd_len > 0`, `cmd_ptr` must be non-null and readable for `cmd_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_cli_is_tasks_word(cmd_ptr: *const u8, cmd_len: usize) -> i32 {
    guard_i32(|| {
        let Ok(cmd) = (unsafe { str_arg(cmd_ptr, cmd_len) }) else {
            return 0;
        };
        i32::from(ch::cli_is_tasks_word(cmd))
    })
}

/// Return `1` if `args_bsl` selects cloud/farm rendering for `render.sequence`, `0` otherwise.
///
/// # Safety
/// When `args_len > 0`, `args_ptr` must be non-null and readable for `args_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bridge_cli_cloud_selected(
    args_ptr: *const u8,
    args_len: usize,
) -> i32 {
    guard_i32(|| {
        let Ok(args) = (unsafe { parse_args_arg(args_ptr, args_len) }) else {
            return 0;
        };
        i32::from(ch::cli_cloud_selected(&args))
    })
}
