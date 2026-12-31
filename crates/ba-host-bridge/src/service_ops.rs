//! Path, service, GPU slot, CLI cloud RPC and mock-env bridge operations
//! (opcodes 45..49). Thin wrappers over the supervisor and CLI helpers.

use crate::{decode_bsl, decode_bsl_kv, read_lp, set_err, set_out, set_out_vec};
use ba_protocol::BaConfig;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};

const FP_PATHS: u8 = 1;
const FP_SOCKETS: u8 = 2;
const FP_GENERATION_GET: u8 = 3;
const FP_GENERATION_GRANT: u8 = 4;
const FP_GENERATION_ROTATE: u8 = 5;
const FP_PRIVATE_DIR: u8 = 6;

const SV_INSTALL: u8 = 1;
const SV_UNINSTALL: u8 = 2;
const SV_STATUS: u8 = 3;
const SV_EXIT_CONSTANTS: u8 = 4;
const SV_UPGRADE_CHECK: u8 = 5;
const SV_UPGRADE_WATCH: u8 = 6;
const SV_UPGRADE_PUBLISH: u8 = 7;
const SV_UPGRADE_WAIT: u8 = 8;

const GS_OPEN: u8 = 1;
const GS_CLOSE: u8 = 2;
const GS_BUSY: u8 = 3;
const GS_PRESSURE: u8 = 4;
const GS_ACQUIRE: u8 = 5;
const GS_RELEASE: u8 = 6;
const GS_SLOT_INFO: u8 = 7;
const GS_LOCAL_PRIORITY: u8 = 8;
const GS_PREFIX: u8 = 9;

const CC_RENDER: u8 = 1;
const CC_REMOTE_RUN: u8 = 2;
const CC_PREFLIGHT_FIELDS: u8 = 3;
const CC_REMOTE_RUN_CMD: u8 = 4;

const EXIT_STOPPED: i32 = 0;
const EXIT_REPLACE: i32 = 75;

fn read_u8<'a>(payload: &'a [u8], what: &str) -> Result<(u8, &'a [u8]), String> {
    let Some((&first, rest)) = payload.split_first() else {
        return Err(format!("truncated {what} field in farm service payload"));
    };
    Ok((first, rest))
}

fn read_u64(payload: &[u8]) -> Result<(u64, &[u8]), String> {
    if payload.len() < 8 {
        return Err("truncated u64 field in farm service payload".into());
    }
    Ok((
        u64::from_le_bytes(payload[0..8].try_into().unwrap()),
        &payload[8..],
    ))
}

fn read_u32(payload: &[u8]) -> Result<(u32, &[u8]), String> {
    if payload.len() < 4 {
        return Err("truncated u32 field in farm service payload".into());
    }
    Ok((
        u32::from_le_bytes(payload[0..4].try_into().unwrap()),
        &payload[4..],
    ))
}

fn read_str<'a>(payload: &'a [u8], what: &str) -> Result<(String, &'a [u8]), String> {
    let (raw, rest) = read_lp(payload)
        .map_err(|e| format!("invalid {what} field in farm service payload: {e}"))?;
    let text = std::str::from_utf8(raw)
        .map_err(|e| format!("{what} is not valid UTF-8: {e}"))?
        .to_owned();
    Ok((text, rest))
}

fn read_bool<'a>(payload: &'a [u8], what: &str) -> Result<(bool, &'a [u8]), String> {
    let (raw, rest) = read_u8(payload, what)?;
    match raw {
        0 => Ok((false, rest)),
        1 => Ok((true, rest)),
        other => Err(format!("invalid {what} flag {other}: expected 0 or 1")),
    }
}

fn push_lp(out: &mut Vec<u8>, value: &str) -> Result<(), String> {
    let len = u32::try_from(value.len()).map_err(|_| "path string too long".to_owned())?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(value.as_bytes());
    Ok(())
}

fn push_lp_path(out: &mut Vec<u8>, path: &Path) -> Result<(), String> {
    push_lp(out, &path.to_string_lossy())
}

// ---------------------------------------------------------------------------
// Opcode 45: farm paths
// ---------------------------------------------------------------------------

pub(crate) fn farm_paths_op(payload: &[u8]) -> i32 {
    match run_farm_paths(payload) {
        Ok(code) => code,
        Err(message) => {
            set_err(message);
            -1
        }
    }
}

fn run_farm_paths(payload: &[u8]) -> Result<i32, String> {
    let (sub, rest) = read_u8(payload, "farm paths subopcode")?;
    match sub {
        FP_PATHS => farm_paths_paths(rest),
        FP_SOCKETS => farm_paths_sockets(rest),
        FP_GENERATION_GET => farm_paths_generation_get(rest),
        FP_GENERATION_GRANT => farm_paths_generation_grant(rest),
        FP_GENERATION_ROTATE => farm_paths_generation_rotate(rest),
        FP_PRIVATE_DIR => farm_paths_private_dir(rest),
        other => Err(format!("unknown farm paths subopcode {other}")),
    }
}

fn validate_state_dir(state_parent: &Path, farm_state: &Path) -> Result<(), String> {
    if !state_parent.is_absolute() {
        return Err(format!(
            "farm state directory {} is not absolute",
            state_parent.display()
        ));
    }
    if state_parent.is_symlink() || farm_state.is_symlink() {
        return Err(format!(
            "farm state directory {} must not be a symbolic link",
            farm_state.display()
        ));
    }
    if let Some(fs) = ba_supervisor::runtime_fs_network(farm_state) {
        return Err(format!(
            "the farm state directory {} must be on a local filesystem, but it is on {fs}",
            farm_state.display()
        ));
    }
    Ok(())
}

fn validate_trust_base(dir: &Path) -> Result<(), String> {
    if !dir.is_absolute() || dir == std::env::temp_dir().join("baku") || dir.is_symlink() {
        return Err(format!(
            "farm configuration base {} must be a private, non-symlink local directory",
            dir.display()
        ));
    }
    Ok(())
}

fn absolute_config_file() -> Result<PathBuf, String> {
    let path = ba_commands::handlers::config::config_path();
    if path.is_absolute() {
        Ok(path)
    } else {
        std::path::absolute(&path)
            .map_err(|e| format!("cannot resolve config path {}: {e}", path.display()))
    }
}

fn farm_paths_paths(rest: &[u8]) -> Result<i32, String> {
    let (runtime_input, rest) = read_str(rest, "runtime_root")?;
    if !rest.is_empty() {
        return Err("trailing bytes after farm paths payload".into());
    }
    let runtime_root = ba_supervisor::resolve_runtime_root(if runtime_input.is_empty() {
        None
    } else {
        Some(Path::new(&runtime_input))
    });
    let state_parent = ba_protocol::platform::state_dir();
    let farm_state = state_parent.join("farm");
    validate_state_dir(&state_parent, &farm_state)?;
    let trust_base = ba_protocol::platform::config_dir();
    validate_trust_base(&trust_base)?;
    let config_file = absolute_config_file()?;
    let scope = crate::farm_client::scope_for(&runtime_root)?;
    let names_dir = farm_state.join(format!("names-{}", hex_lower(&scope)));
    let mut out = Vec::new();
    push_lp_path(&mut out, &runtime_root)?;
    push_lp_path(&mut out, &state_parent)?;
    push_lp_path(&mut out, &farm_state)?;
    push_lp_path(&mut out, &trust_base)?;
    push_lp_path(&mut out, &config_file)?;
    push_lp_path(&mut out, &names_dir)?;
    out.extend_from_slice(&scope);
    set_out_vec(out);
    Ok(0)
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(char::from(HEX[usize::from(byte >> 4)]));
        out.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    out
}

fn farm_paths_sockets(rest: &[u8]) -> Result<i32, String> {
    let (root, rest) = read_str(rest, "runtime_root")?;
    if !rest.is_empty() {
        return Err("trailing bytes after farm sockets payload".into());
    }
    let root = Path::new(&root);
    let admin = ba_supervisor::farm::admin_path(root);
    let home_admin = ba_supervisor::farm::role_admin_path(root, "home");
    let worker_admin = ba_supervisor::farm::role_admin_path(root, "worker");
    let session = ba_supervisor::farm::session_path(root);
    let cloud_forward = ba_supervisor::farm::cloud_forward_path(root);
    let watch = ba_supervisor::farm::watch_path(root);
    let control = ba_supervisor::farm::control_path(root);
    let private = ba_supervisor::farm::private_dir(root).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for path in [
        &admin,
        &home_admin,
        &worker_admin,
        &session,
        &cloud_forward,
        &watch,
        &control,
        &private,
    ] {
        push_lp_path(&mut out, path)?;
    }
    set_out_vec(out);
    Ok(0)
}

fn read_root_session(rest: &[u8]) -> Result<(PathBuf, String), String> {
    let (runtime_root, rest) = read_str(rest, "runtime_root")?;
    let (session, rest) = read_str(rest, "session")?;
    if !rest.is_empty() {
        return Err("trailing bytes after farm generation payload".into());
    }
    Ok((PathBuf::from(runtime_root), session))
}

fn farm_paths_generation_get(rest: &[u8]) -> Result<i32, String> {
    let (root, session) = read_root_session(rest)?;
    let generation = ba_supervisor::farm::generation(&root, &session).map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(17);
    match generation {
        Some(generation) => {
            out.push(1u8);
            out.extend_from_slice(&generation);
        }
        None => out.push(0u8),
    }
    set_out_vec(out);
    Ok(0)
}

fn farm_paths_generation_grant(rest: &[u8]) -> Result<i32, String> {
    let (root, session) = read_root_session(rest)?;
    let generation = ba_supervisor::farm::grant(&root, &session).map_err(|e| e.to_string())?;
    set_out_vec(generation.to_vec());
    Ok(0)
}

fn farm_paths_generation_rotate(rest: &[u8]) -> Result<i32, String> {
    let (root, session) = read_root_session(rest)?;
    ba_supervisor::farm::rotate(&root, &session).map_err(|e| e.to_string())?;
    set_out(b"");
    Ok(0)
}

fn farm_paths_private_dir(rest: &[u8]) -> Result<i32, String> {
    let (root, rest) = read_str(rest, "runtime_root")?;
    if !rest.is_empty() {
        return Err("trailing bytes after farm private_dir payload".into());
    }
    let dir = ba_supervisor::farm::private_dir(Path::new(&root)).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    push_lp_path(&mut out, &dir)?;
    set_out_vec(out);
    Ok(0)
}

// ---------------------------------------------------------------------------
// Opcode 46: service and upgrade
// ---------------------------------------------------------------------------

pub(crate) fn service_op(payload: &[u8]) -> i32 {
    match run_service(payload) {
        Ok(code) => code,
        Err(message) => {
            set_err(message);
            -1
        }
    }
}

fn run_service(payload: &[u8]) -> Result<i32, String> {
    let (sub, rest) = read_u8(payload, "service subopcode")?;
    match sub {
        SV_INSTALL => {
            let (exe, rest) = read_str(rest, "exe")?;
            let (role, rest) = read_str(rest, "role")?;
            if !rest.is_empty() {
                return Err("trailing bytes after service install payload".into());
            }
            ba_supervisor::farm::service::install(Path::new(&exe), &role)
                .map_err(|e| e.to_string())?;
            set_out(b"");
            Ok(0)
        }
        SV_UNINSTALL => {
            let (role, rest) = read_str(rest, "role")?;
            if !rest.is_empty() {
                return Err("trailing bytes after service uninstall payload".into());
            }
            ba_supervisor::farm::service::uninstall(&role).map_err(|e| e.to_string())?;
            set_out(b"");
            Ok(0)
        }
        SV_STATUS => {
            let (role, rest) = read_str(rest, "role")?;
            if !rest.is_empty() {
                return Err("trailing bytes after service status payload".into());
            }
            let installed = ba_supervisor::farm::service::status(&role)
                .map_err(|e| e.to_string())?;
            set_out_vec(vec![u8::from(installed)]);
            Ok(0)
        }
        SV_EXIT_CONSTANTS => {
            if !rest.is_empty() {
                return Err("trailing bytes after service exit constants payload".into());
            }
            let mut out = Vec::with_capacity(8);
            out.extend_from_slice(&EXIT_STOPPED.to_le_bytes());
            out.extend_from_slice(&EXIT_REPLACE.to_le_bytes());
            set_out_vec(out);
            Ok(0)
        }
        SV_UPGRADE_CHECK => {
            if !rest.is_empty() {
                return Err("trailing bytes after upgrade check payload".into());
            }
            let broker = ba_supervisor::farm::upgrade::Broker::running()
                .map_err(|e| e.to_string())?;
            let mut out = Vec::new();
            match broker.replacement() {
                Some(path) => {
                    out.push(1u8);
                    push_lp_path(&mut out, &path)?;
                }
                None => out.push(0u8),
            }
            set_out_vec(out);
            Ok(0)
        }
        SV_UPGRADE_WATCH => {
            let (root, rest) = read_str(rest, "runtime_root")?;
            if !rest.is_empty() {
                return Err("trailing bytes after upgrade watch payload".into());
            }
            let broker = ba_supervisor::farm::upgrade::watch(Path::new(&root))
                .map_err(|e| e.to_string())?;
            let mut out = Vec::new();
            match broker {
                Some(broker) => {
                    let value = serde_json::to_value(&broker).map_err(|e| e.to_string())?;
                    let exe = value
                        .get("exe")
                        .and_then(serde_json::Value::as_str)
                        .ok_or_else(|| "upgrade broker record has no executable path".to_owned())?;
                    let draining = value
                        .get("draining")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false);
                    out.push(1u8);
                    push_lp(&mut out, exe)?;
                    out.push(u8::from(draining));
                }
                None => out.push(0u8),
            }
            set_out_vec(out);
            Ok(0)
        }
        SV_UPGRADE_PUBLISH => {
            let (root, rest) = read_str(rest, "runtime_root")?;
            let (draining, rest) = read_bool(rest, "draining")?;
            if !rest.is_empty() {
                return Err("trailing bytes after upgrade publish payload".into());
            }
            let broker = ba_supervisor::farm::upgrade::Broker::running()
                .map_err(|e| e.to_string())?;
            broker
                .publish(Path::new(&root), draining)
                .map_err(|e| e.to_string())?;
            set_out(b"");
            Ok(0)
        }
        SV_UPGRADE_WAIT => {
            let (root, rest) = read_str(rest, "runtime_root")?;
            let (install, rest) = read_str(rest, "install_root")?;
            if !rest.is_empty() {
                return Err("trailing bytes after upgrade wait payload".into());
            }
            let broker = ba_supervisor::farm::upgrade::Broker::running()
                .map_err(|e| e.to_string())?;
            let code = match broker.wait_for_update(Path::new(&root), Path::new(&install)) {
                Ok(true) => 0u8,
                Ok(false) => 1u8,
                Err("draining active render") => 2u8,
                Err(_) => 3u8,
            };
            set_out_vec(vec![code]);
            Ok(0)
        }
        other => Err(format!("unknown service subopcode {other}")),
    }
}

// ---------------------------------------------------------------------------
// Opcode 47: GPU slot admission
// ---------------------------------------------------------------------------

static SLOT_CONFIGS: LazyLock<Mutex<HashMap<u64, BaConfig>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static SLOT_HANDLES: LazyLock<Mutex<HashMap<u64, ba_supervisor::gpu_slot::FarmSlot>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static NEXT_CFG_HANDLE: AtomicU64 = AtomicU64::new(1);
static NEXT_SLOT_HANDLE: AtomicU64 = AtomicU64::new(1);

fn next_handle(counter: &AtomicU64) -> u64 {
    let value = counter.fetch_add(1, Ordering::Relaxed);
    if value == 0 { 1 } else { value }
}

pub(crate) fn gpu_slot_op(payload: &[u8]) -> i32 {
    match run_gpu_slot(payload) {
        Ok(code) => code,
        Err(message) => {
            set_err(message);
            -1
        }
    }
}

fn config_for(handle: u64) -> Result<BaConfig, String> {
    SLOT_CONFIGS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&handle)
        .cloned()
        .ok_or_else(|| format!("unknown GPU config handle {handle}"))
}

fn run_gpu_slot(payload: &[u8]) -> Result<i32, String> {
    let (sub, rest) = read_u8(payload, "GPU slot subopcode")?;
    match sub {
        GS_OPEN => {
            let (config_path, rest) = read_str(rest, "config_path")?;
            if !rest.is_empty() {
                return Err("trailing bytes after GPU config open payload".into());
            }
            let config = if config_path.is_empty() {
                BaConfig::load().map_err(|e| e.to_string())?
            } else {
                BaConfig::load_from(Path::new(&config_path)).map_err(|e| e.to_string())?
            };
            let handle = next_handle(&NEXT_CFG_HANDLE);
            SLOT_CONFIGS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(handle, config);
            set_out_vec(handle.to_le_bytes().to_vec());
            Ok(0)
        }
        GS_CLOSE => {
            let (handle, rest) = read_u64(rest)?;
            if !rest.is_empty() {
                return Err("trailing bytes after GPU config close payload".into());
            }
            SLOT_CONFIGS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&handle);
            set_out(b"");
            Ok(0)
        }
        GS_BUSY => {
            let (handle, rest) = read_u64(rest)?;
            let (gpu, rest) = read_bool(rest, "gpu")?;
            if !rest.is_empty() {
                return Err("trailing bytes after GPU busy payload".into());
            }
            let config = config_for(handle)?;
            let busy = ba_supervisor::gpu_slot::farm_busy(&config, gpu);
            set_out_vec(vec![u8::from(busy)]);
            Ok(0)
        }
        GS_PRESSURE => {
            let (handle, rest) = read_u64(rest)?;
            let (gpu, rest) = read_bool(rest, "gpu")?;
            if !rest.is_empty() {
                return Err("trailing bytes after GPU pressure payload".into());
            }
            let config = config_for(handle)?;
            let pressure = ba_supervisor::gpu_slot::farm_pressure(&config, gpu);
            set_out_vec(vec![u8::from(pressure)]);
            Ok(0)
        }
        GS_ACQUIRE => {
            let (handle, rest) = read_u64(rest)?;
            let (gpu, rest) = read_bool(rest, "gpu")?;
            let (child_pid, rest) = read_u32(rest)?;
            if !rest.is_empty() {
                return Err("trailing bytes after GPU acquire payload".into());
            }
            let config = config_for(handle)?;
            let slot = ba_supervisor::gpu_slot::farm_try_acquire(&config, gpu, child_pid)?;
            let mut out = Vec::new();
            match slot {
                Some(slot) => {
                    let slot_handle = next_handle(&NEXT_SLOT_HANDLE);
                    SLOT_HANDLES
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(slot_handle, slot);
                    out.push(1u8);
                    out.extend_from_slice(&slot_handle.to_le_bytes());
                }
                None => out.push(0u8),
            }
            set_out_vec(out);
            Ok(0)
        }
        GS_RELEASE => {
            let (slot_handle, rest) = read_u64(rest)?;
            if !rest.is_empty() {
                return Err("trailing bytes after GPU release payload".into());
            }
            let removed = SLOT_HANDLES
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&slot_handle)
                .is_some();
            if !removed {
                return Err(format!("unknown GPU slot handle {slot_handle}"));
            }
            set_out(b"");
            Ok(0)
        }
        GS_SLOT_INFO => {
            let (slot_handle, rest) = read_u64(rest)?;
            if !rest.is_empty() {
                return Err("trailing bytes after GPU slot info payload".into());
            }
            let slots = SLOT_HANDLES.lock().unwrap_or_else(|e| e.into_inner());
            let Some(slot) = slots.get(&slot_handle) else {
                return Err(format!("unknown GPU slot handle {slot_handle}"));
            };
            let mut out = Vec::with_capacity(11);
            out.push(1u8);
            let index = u32::try_from(slot.slot_index().unwrap_or(0)).unwrap_or(u32::MAX);
            out.extend_from_slice(&index.to_le_bytes());
            out.push(u8::from(slot.is_bypass()));
            out.push(u8::from(slot.holds_vram_reservation()));
            out.extend_from_slice(&slot.child_pid().to_le_bytes());
            set_out_vec(out);
            Ok(0)
        }
        GS_LOCAL_PRIORITY => {
            let (root, rest) = read_str(rest, "runtime_root")?;
            if !rest.is_empty() {
                return Err("trailing bytes after GPU local_priority payload".into());
            }
            let file = ba_supervisor::farm::demand_file(Path::new(&root))
                .map_err(|e| e.to_string())?;
            let priority = ba_supervisor::farm::local_priority(&file);
            set_out_vec(vec![u8::from(priority)]);
            Ok(0)
        }
        GS_PREFIX => {
            let (handle, rest) = read_u64(rest)?;
            if !rest.is_empty() {
                return Err("trailing bytes after GPU prefix payload".into());
            }
            let config = config_for(handle)?;
            let prefix = ba_supervisor::gpu_slot_prefix(&config);
            let mut out = Vec::new();
            push_lp_path(&mut out, &prefix)?;
            set_out_vec(out);
            Ok(0)
        }
        other => Err(format!("unknown GPU slot subopcode {other}")),
    }
}

// ---------------------------------------------------------------------------
// Opcode 48: CLI cloud RPC helpers
// ---------------------------------------------------------------------------

pub(crate) fn cli_cloud_rpc_op(payload: &[u8]) -> i32 {
    match run_cli_cloud_rpc(payload) {
        Ok(code) => code,
        Err(message) => {
            set_err(message);
            -1
        }
    }
}

fn run_cli_cloud_rpc(payload: &[u8]) -> Result<i32, String> {
    let (sub, rest) = read_u8(payload, "CLI cloud RPC subopcode")?;
    match sub {
        CC_RENDER => {
            let (globals_bsl, rest) = read_lp(rest)
                .map_err(|e| format!("invalid globals_bsl field: {e}"))?;
            let (command, rest) =
                read_str(rest, "command").map_err(|e| format!("CLI cloud RPC: {e}"))?;
            let (args_bsl, rest) =
                read_lp(rest).map_err(|e| format!("invalid args_bsl field: {e}"))?;
            let (request_id, rest) = read_str(rest, "request_id")?;
            if !rest.is_empty() {
                return Err("trailing bytes after CLI cloud RPC render payload".into());
            }
            let globals = crate::cli::parse_globals(globals_bsl)?;
            let tokens = decode_bsl(args_bsl)?;
            Ok(ba_cli::host_bridge::cli_render_with_id(
                &globals,
                &command,
                &tokens,
                &request_id,
            ))
        }
        CC_REMOTE_RUN => {
            let (globals_bsl, rest) = read_lp(rest)
                .map_err(|e| format!("invalid globals_bsl field: {e}"))?;
            let (request_id, rest) = read_str(rest, "request_id")?;
            let (call_bytes, rest) = read_lp(rest)
                .map_err(|e| format!("invalid remote_run_bku1_call_bytes field: {e}"))?;
            if !rest.is_empty() {
                return Err("trailing bytes after CLI cloud RPC remote-run payload".into());
            }
            let globals = crate::cli::parse_globals(globals_bsl)?;
            Ok(ba_cli::host_bridge::cli_remote_run_with_permit(
                &globals,
                &request_id,
                call_bytes,
            ))
        }
        CC_PREFLIGHT_FIELDS => {
            let (globals_bsl, rest) = read_lp(rest)
                .map_err(|e| format!("invalid globals_bsl field: {e}"))?;
            let (params_bsl, rest) = read_lp(rest)
                .map_err(|e| format!("invalid preflight_params_bsl field: {e}"))?;
            if !rest.is_empty() {
                return Err("trailing bytes after CLI cloud RPC preflight payload".into());
            }
            let globals = crate::cli::parse_globals(globals_bsl)?;
            let params = decode_bsl_kv(params_bsl)?;
            let packed = ba_cli::host_bridge::cli_preflight_fields(&globals, &params);
            set_out_vec(packed);
            Ok(0)
        }
        CC_REMOTE_RUN_CMD => {
            let (globals_bsl, rest) = read_lp(rest)
                .map_err(|e| format!("invalid globals_bsl field: {e}"))?;
            let (args_bsl, rest) = read_lp(rest)
                .map_err(|e| format!("invalid args_bsl field: {e}"))?;
            if !rest.is_empty() {
                return Err("trailing bytes after CLI cloud RPC remote-run-cmd payload".into());
            }
            let globals = crate::cli::parse_globals(globals_bsl)?;
            let tokens = decode_bsl(args_bsl)?;
            Ok(ba_cli::host_bridge::cli_remote_run_cmd(&globals, &tokens))
        }
        other => Err(format!("unknown CLI cloud RPC subopcode {other}")),
    }
}

// ---------------------------------------------------------------------------
// Opcode 49: test-hooks mock environment seam
// ---------------------------------------------------------------------------

pub(crate) fn cloud_mock_env_op(payload: &[u8]) -> i32 {
    if !payload.is_empty() {
        set_err("cloud mock env expects an empty payload");
        return -1;
    }
    #[cfg(feature = "test-hooks")]
    {
        if let Some(raw) = std::env::var_os("BAKU_FARM_MOCK_HTTP") {
            let value = raw.to_string_lossy().into_owned();
            let name = "BAKU_FARM_MOCK_HTTP";
            match crate::encode_bsl([name, value.as_str()]) {
                Ok(buf) => set_out_vec(buf),
                Err(message) => {
                    set_err(message);
                    return -1;
                }
            }
        } else {
            set_out(b"");
        }
    }
    #[cfg(not(feature = "test-hooks"))]
    {
        set_out(b"");
    }
    0
}