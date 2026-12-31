//! Stateless CLI dispatch (`ba_cli_dispatch`, opcodes `1..=16`) for pure-Blood `ba`.

use crate::{decode_bsl, decode_bsl_kv, encode_bsl, read_lp, set_err, set_out, set_out_vec};
use ba_cli::args::Globals;
use ba_cli::host_bridge as ch;
use std::path::Path;

const CLI_CAPTURE_CLOUD_KEYS: u32 = 1;
const CLI_INIT: u32 = 2;
const CLI_REGISTRY: u32 = 3;
const CLI_EDIT_EXEC: u32 = 4;
const CLI_SUBCMD: u32 = 5;
const CLI_RUN_COMMAND: u32 = 6;
const CLI_PROGRAM_RUN_RPC: u32 = 7;
const CLI_ENSURE_DAEMON: u32 = 8;
const CLI_PRINT_ERROR: u32 = 9;
const CLI_IS_DIFF_CMD: u32 = 10;
const CLI_IS_TASKS_WORD: u32 = 11;
const CLI_CLOUD_SELECTED: u32 = 12;
const CLI_PROBE_DIRECT_HOST: u32 = 13;
const CLI_COMPILE_LEGACY_BLOOD: u32 = 14;
const CLI_COERCE_PROGRAM_RUN: u32 = 15;
const CLI_MISPLACED_FLAG: u32 = 16;

pub(crate) fn parse_globals(bytes: &[u8]) -> Result<Globals, String> {
    let kv = decode_bsl_kv(bytes)?;
    ch::parse_globals(&kv)
}

fn as_utf8(bytes: &[u8]) -> Result<&str, String> {
    std::str::from_utf8(bytes).map_err(|e| format!("invalid UTF-8 argument: {e}"))
}

pub(crate) fn dispatch(op: u32, globals_raw: &[u8], args_raw: &[u8]) -> i32 {
    match op {
        CLI_CAPTURE_CLOUD_KEYS => {
            ch::capture_cloud_keys();
            0
        }
        CLI_INIT => {
            let globals = match parse_globals(globals_raw) {
                Ok(g) => g,
                Err(e) => {
                    set_err(e);
                    return 2;
                }
            };
            crate::engine_ops::set_direct_host_info(true, crate::common::direct_abi_tag());
            ch::cli_init(&globals);
            0
        }
        CLI_REGISTRY => {
            if args_raw.len() < 4 {
                set_err("CLI_REGISTRY requires verb: u32 LE prefix");
                return 2;
            }
            let verb = u32::from_le_bytes(args_raw[0..4].try_into().unwrap());
            let globals = match parse_globals(globals_raw) {
                Ok(g) => g,
                Err(e) => {
                    set_err(e);
                    return 2;
                }
            };
            let args = match decode_bsl(&args_raw[4..]) {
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
        }
        CLI_EDIT_EXEC => {
            let globals = match parse_globals(globals_raw) {
                Ok(g) => g,
                Err(e) => {
                    set_err(e);
                    return 2;
                }
            };
            let args = match decode_bsl(args_raw) {
                Ok(a) => a,
                Err(e) => {
                    set_err(e);
                    return 2;
                }
            };
            ch::cli_edit_exec(&globals, &args)
        }
        CLI_SUBCMD => {
            let (verb, inner) = match read_lp(args_raw)
                .and_then(|(v, rest)| Ok((as_utf8(v)?, decode_bsl(rest)?)))
            {
                Ok(v) => v,
                Err(e) => {
                    set_err(e);
                    return 2;
                }
            };
            let globals = match parse_globals(globals_raw) {
                Ok(g) => g,
                Err(e) => {
                    set_err(e);
                    return 2;
                }
            };
            match ch::cli_subcmd(verb, &globals, &inner) {
                Ok(code) => code,
                Err(e) => {
                    set_err(e);
                    2
                }
            }
        }
        CLI_RUN_COMMAND => {
            let (cmd, inner) = match read_lp(args_raw)
                .and_then(|(c, rest)| Ok((as_utf8(c)?, decode_bsl(rest)?)))
            {
                Ok(v) => v,
                Err(e) => {
                    set_err(e);
                    return 2;
                }
            };
            let globals = match parse_globals(globals_raw) {
                Ok(g) => g,
                Err(e) => {
                    set_err(e);
                    return 2;
                }
            };
            ch::run_command(&globals, cmd, &inner)
        }
        CLI_PROGRAM_RUN_RPC => {
            let globals = match parse_globals(globals_raw) {
                Ok(g) => g,
                Err(e) => {
                    set_err(e);
                    return 2;
                }
            };
            let mut req_kv = match decode_bsl_kv(args_raw) {
                Ok(v) => v,
                Err(e) => {
                    set_err(e);
                    return 2;
                }
            };
            if let Some((_, raw)) = req_kv.iter().find(|(k, _)| k == "start_ns")
                && let Ok(start_ns) = raw.trim().parse::<u64>()
            {
                let elapsed_ns = crate::common::monotonic_ns_now().saturating_sub(start_ns);
                req_kv.push(("_elapsed_before_ns".to_owned(), elapsed_ns.to_string()));
            }
            crate::engine_ops::set_direct_host_info(true, crate::common::direct_abi_tag());
            ch::cli_program_run_rpc(&globals, &req_kv)
        }
        CLI_ENSURE_DAEMON => {
            let globals = match parse_globals(globals_raw) {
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
        }
        CLI_PRINT_ERROR => {
            let items = decode_bsl(args_raw).unwrap_or_default();
            let code = items
                .first()
                .map(String::as_str)
                .unwrap_or("INTERNAL_ERROR");
            let msg = items.get(1).map(String::as_str).unwrap_or("");
            let hint = items.get(2).map(String::as_str).unwrap_or("");
            let exit_code = items
                .get(3)
                .and_then(|s| s.trim().parse::<i32>().ok())
                .unwrap_or(1);
            let pretty = items
                .get(4)
                .is_some_and(|s| matches!(s.trim(), "1" | "true"));
            ch::cli_print_error(code, msg, hint, exit_code, pretty)
        }
        CLI_IS_DIFF_CMD => {
            let Ok(cmd) = as_utf8(args_raw) else {
                return 0;
            };
            i32::from(ch::cli_is_diff_cmd(cmd))
        }
        CLI_IS_TASKS_WORD => {
            let Ok(cmd) = as_utf8(args_raw) else {
                return 0;
            };
            i32::from(ch::cli_is_tasks_word(cmd))
        }
        CLI_CLOUD_SELECTED => {
            let Ok(args) = decode_bsl(args_raw) else {
                return 0;
            };
            i32::from(ch::cli_cloud_selected(&args))
        }
        CLI_PROBE_DIRECT_HOST => {
            let Ok(globals) = parse_globals(globals_raw) else {
                return 2;
            };
            match ch::cli_probe_direct_host(&globals) {
                ch::DirectHostProbe::Direct(tag) => {
                    set_out(tag.to_le_bytes());
                    1
                }
                ch::DirectHostProbe::Legacy => 0,
                ch::DirectHostProbe::Unavailable => 2,
                ch::DirectHostProbe::AuthError(code) => {
                    set_err(code);
                    -1
                }
            }
        }
        CLI_COMPILE_LEGACY_BLOOD => {
            let parsed = (|| -> Result<_, String> {
                let (root, rest) = read_lp(args_raw)?;
                let (src, rest) = read_lp(rest)?;
                let (name, rest) = read_lp(rest)?;
                let (mods, rest) = read_lp(rest)?;
                let project_cwd = if rest.is_empty() {
                    None
                } else {
                    let (cwd_bytes, _) = read_lp(rest)?;
                    let s = as_utf8(cwd_bytes)?;
                    (!s.is_empty()).then_some(s)
                };
                Ok((
                    as_utf8(root)?,
                    as_utf8(src)?,
                    as_utf8(name)?,
                    decode_bsl_kv(mods)?,
                    project_cwd,
                ))
            })();
            let (root, source, display_name, modules, project_cwd) = match parsed {
                Ok(v) => v,
                Err(e) => {
                    set_err(e);
                    return 3;
                }
            };
            match ch::cli_compile_legacy_blood(
                Path::new(root),
                source,
                display_name,
                &modules,
                project_cwd.map(Path::new),
            ) {
                ch::LegacyCompileOutcome::Ok {
                    plugin_path,
                    artifact_hash,
                    compile_ms,
                    cache_hit,
                } => {
                    let hit = if cache_hit { "1" } else { "0" };
                    match encode_bsl([
                        plugin_path.as_str(),
                        artifact_hash.as_str(),
                        compile_ms.as_str(),
                        hit,
                    ]) {
                        Ok(buf) => {
                            set_out_vec(buf);
                            0
                        }
                        Err(e) => {
                            set_err(e);
                            3
                        }
                    }
                }
                ch::LegacyCompileOutcome::CompileError(diag) => {
                    set_err(diag);
                    1
                }
                ch::LegacyCompileOutcome::ToolchainError { message, fix_hint } => {
                    if let Ok(buf) = encode_bsl([message.as_str(), fix_hint.as_str()]) {
                        set_out_vec(buf);
                    }
                    set_err(message);
                    2
                }
                ch::LegacyCompileOutcome::OtherError(msg) => {
                    set_err(msg);
                    3
                }
            }
        }
        CLI_COERCE_PROGRAM_RUN => {
            let globals = match parse_globals(globals_raw) {
                Ok(g) => g,
                Err(e) => {
                    set_err(e);
                    return 2;
                }
            };
            let args = match decode_bsl(args_raw) {
                Ok(a) => a,
                Err(e) => {
                    set_err(e);
                    return 2;
                }
            };
            match ch::cli_coerce_program_run(&globals, &args) {
                ch::CoerceProgramRunOutcome::Ok(items) => match encode_bsl(&items) {
                    Ok(buf) => {
                        set_out_vec(buf);
                        0
                    }
                    Err(e) => {
                        set_err(e);
                        1
                    }
                },
                ch::CoerceProgramRunOutcome::HelpPrinted => -100,
                ch::CoerceProgramRunOutcome::ErrorPrinted(code) => code,
            }
        }
        CLI_MISPLACED_FLAG => {
            let items = match decode_bsl(args_raw) {
                Ok(v) => v,
                Err(e) => {
                    set_err(e);
                    return 2;
                }
            };
            let flag = items.first().map(String::as_str).unwrap_or("");
            let after = if items.len() > 1 { &items[1..] } else { &[] };
            ch::cli_misplaced_flag(flag, after)
        }
        other => {
            set_err(format!("unknown CLI dispatch op {other}"));
            -1
        }
    }
}