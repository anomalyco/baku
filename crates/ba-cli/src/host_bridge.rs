//! Shared CLI dispatch and host bridge for the pure-Blood `ba` executable.
//!
//! Both `crates/ba-cli/src/main.rs` (the Rust `ba` binary) and
//! `crates/ba-host-bridge` (the shared `libba_ffi` cdylib consumed by pure-Blood
//! `ba`) call into this module so command behavior, output formatting, error
//! bodies, and exit codes stay identical without duplicating CLI logic.

use crate::args::{self, Globals, Invocation, McpArgs};
use crate::error::{CliError, complete_error_body};
use crate::output as out;
use crate::{
    blood_compile, changelog, client, diag_cmd, diff_cmd, edit, extension_cmd, fluid_cmd, gpu_cmd,
    image, native, observe, output, params, registry_cmds, run_cmd, session, tasks_cmd, texture,
    update,
};
#[cfg(feature = "farm")]
use crate::{cloud, worker};
use ba_protocol::Request;
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

static COERCED_PROGRAM_RUNS: LazyLock<Mutex<HashMap<u64, Value>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static NEXT_COERCED_ID: AtomicU64 = AtomicU64::new(1);

#[cfg(unix)]
static SIGNAL_ABORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(unix)]
unsafe extern "C" fn cli_signal_abort_handler(_signal: libc::c_int) {
    SIGNAL_ABORTED.store(true, std::sync::atomic::Ordering::SeqCst);
}

/// Run one blocking CLI RPC with SIGINT/SIGTERM turning into an interrupted
/// read so the caller can drop leases and release cloud resources synchronously.
#[cfg(unix)]
fn with_signal_abort<T>(f: impl FnOnce() -> T) -> T {
    SIGNAL_ABORTED.store(false, std::sync::atomic::Ordering::SeqCst);
    unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = cli_signal_abort_handler as *const () as libc::sighandler_t;
        libc::sigemptyset(&mut action.sa_mask);
        action.sa_flags = 0;
        let mut old_int: libc::sigaction = std::mem::zeroed();
        let mut old_term: libc::sigaction = std::mem::zeroed();
        libc::sigaction(libc::SIGINT, &action, &mut old_int);
        libc::sigaction(libc::SIGTERM, &action, &mut old_term);
        let out = f();
        libc::sigaction(libc::SIGINT, &old_int, std::ptr::null_mut());
        libc::sigaction(libc::SIGTERM, &old_term, std::ptr::null_mut());
        out
    }
}

#[cfg(not(unix))]
fn with_signal_abort<T>(f: impl FnOnce() -> T) -> T {
    f()
}

fn cli_signal_aborted() -> bool {
    #[cfg(unix)]
    {
        SIGNAL_ABORTED.load(std::sync::atomic::Ordering::SeqCst)
    }
    #[cfg(not(unix))]
    {
        false
    }
}

pub const REG_HELP: u32 = 0;
pub const REG_COMMANDS: u32 = 1;
pub const REG_DESCRIBE: u32 = 2;
pub const REG_SEARCH: u32 = 3;
pub const REG_GUIDE: u32 = 4;
pub const REG_LINT_HELP: u32 = 5;
pub const REG_BAKE_HELP: u32 = 6;
pub const REG_CLOTH_PRESETS: u32 = 7;
pub const REG_SOFTBODY_PRESETS: u32 = 8;

/// Bundled Blood SDK `.blood` files (no `hotload_shim.c`, `hotload.blood`, or `baku.h`).
pub fn sdk_blood_files() -> &'static [(&'static str, &'static str)] {
    blood_compile::SDK_BLOOD_FILES
}

/// Exact version line printed by `ba --version`.
pub fn version_string() -> &'static str {
    concat!(
        "ba ",
        env!("BA_BUILD_VERSION"),
        " (",
        env!("BA_BUILD_COMMIT"),
        " ",
        env!("BA_BUILD_DATE"),
        ")\n"
    )
}

fn parse_bool(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// Parse `Globals` from BSL1 key/value pairs.
pub fn parse_globals(kv: &[(String, String)]) -> Result<Globals, String> {
    let mut g = Globals::default();
    for (k, v) in kv {
        match k.as_str() {
            "session" if !v.is_empty() => g.session = Some(v.clone()),
            "socket" if !v.is_empty() => g.socket = Some(PathBuf::from(v)),
            "token" => g.token = Some(v.clone()),
            "has_token" if parse_bool(v) && g.token.is_none() => {
                g.token = Some(String::new());
            }
            "runtime_dir" if !v.is_empty() => g.runtime_dir = Some(PathBuf::from(v)),
            "request_key" if !v.is_empty() => g.request_key = Some(v.clone()),
            "idle_shutdown_secs" | "idle_shutdown" if !v.trim().is_empty() => {
                let secs = v
                    .trim()
                    .parse::<u64>()
                    .map_err(|_| format!("invalid idle_shutdown_secs '{v}'"))?;
                g.idle_shutdown_secs = Some(secs);
            }
            "pretty" => g.pretty = parse_bool(v),
            "no_start" => g.no_start = parse_bool(v),
            "native" => g.native = parse_bool(v),
            "native_strict" => g.native_strict = parse_bool(v),
            "daemon" => g.daemon = parse_bool(v),
            // Optional/reserved keys not represented on `args::Globals`.
            "quiet" | "timeout_secs" | "gpu" | "raw_globals" => {}
            _ => {}
        }
    }
    Ok(g)
}

/// Capture cloud provider keys from the environment before dispatch.
pub fn capture_cloud_keys() {
    #[cfg(feature = "farm")]
    cloud::capture_keys();
}

/// Apply per-process CLI initialization matching `dispatch()` in `main.rs`.
pub fn cli_init(globals: &Globals) {
    ba_supervisor::liveness::prune_stale_scratch_dirs(&session::runtime_root(globals));
    let gate = globals.clone();
    ba_core::dom::gpu_gate::install(move |workload| {
        gpu_cmd::enter(&gate, workload)
            .map(|slot| slot.map(|slot| Box::new(slot) as ba_core::dom::gpu_gate::Guard))
            .map_err(|e| anyhow::anyhow!("{}: {}", e.code, e.message))
    });
}

/// Dispatch local registry / help / preset verbs (`REG_*` constants `0..=8`).
pub fn cli_registry(verb: u32, globals: &Globals, args: &[String]) -> Result<i32, String> {
    let code = match verb {
        REG_HELP => registry_cmds::help(),
        REG_COMMANDS => registry_cmds::commands(globals, args),
        REG_DESCRIBE => {
            if diff_cmd::matches_describe(args) {
                diff_cmd::describe(globals, args)
            } else {
                registry_cmds::describe(globals, args)
            }
        }
        REG_SEARCH => registry_cmds::search(globals, args),
        REG_GUIDE => registry_cmds::guide(globals, args),
        REG_LINT_HELP => {
            out::print_text(include_str!("lint_help.txt"));
            0
        }
        REG_BAKE_HELP => {
            out::print_text(args::BAKE_USAGE);
            0
        }
        REG_CLOTH_PRESETS => {
            output::print_json(&json!(ba_cloth_gpu::PRESETS), globals.pretty);
            0
        }
        REG_SOFTBODY_PRESETS => {
            output::print_json(&json!(ba_cloth_gpu::softbody::PRESETS), globals.pretty);
            0
        }
        other => return Err(format!("unknown registry verb {other}")),
    };
    Ok(code)
}

/// Run `ba edit ...`.
pub fn cli_edit_exec(globals: &Globals, args: &[String]) -> i32 {
    edit::run(globals, args)
}

fn run_tasks_word(globals: &Globals, cmd: &str, args: &[String]) -> i32 {
    match tasks_cmd::config() {
        Ok(config) if config.tasks => tasks_cmd::run(globals, cmd, args, &config),
        #[cfg(feature = "farm")]
        Ok(config) if config.farm && cmd == "status" && args.is_empty() => {
            tasks_cmd::run(globals, cmd, args, &config)
        }
        Ok(_) => run_command(globals, cmd, args),
        Err(error) => {
            out::print_error(&error, globals.pretty);
            error.exit
        }
    }
}

/// Dispatch built-in CLI subcommands.
pub fn cli_subcmd(verb: &str, globals: &Globals, args: &[String]) -> Result<i32, String> {
    let code = match verb {
        "daemon" => run_daemon(globals, args),
        "session_list" | "session.list" => run_session_list(globals, args),
        "observe" => observe::run(globals, args),
        "extension" => extension_cmd::run(globals, args),
        "fluid" => fluid_cmd::run(globals, args),
        "worker" => {
            #[cfg(feature = "farm")]
            {
                worker::run(globals, args)
            }
            #[cfg(not(feature = "farm"))]
            {
                let err = CliError::unknown_command("worker (built without farm support)");
                out::print_error(&err, globals.pretty);
                err.exit
            }
        }
        "farm" => {
            #[cfg(feature = "farm")]
            {
                cloud::run(globals, args)
            }
            #[cfg(not(feature = "farm"))]
            {
                let err = CliError::unknown_command("farm (built without farm support)");
                out::print_error(&err, globals.pretty);
                err.exit
            }
        }
        "farm_sequence" => {
            #[cfg(feature = "farm")]
            {
                cloud::sequence(globals, args)
            }
            #[cfg(not(feature = "farm"))]
            {
                let err = CliError::unknown_command("farm_sequence (built without farm support)");
                out::print_error(&err, globals.pretty);
                err.exit
            }
        }
        "farm_frame" => {
            #[cfg(feature = "farm")]
            {
                cloud::frame(globals, args)
            }
            #[cfg(not(feature = "farm"))]
            {
                let err = CliError::unknown_command("farm_frame (built without farm support)");
                out::print_error(&err, globals.pretty);
                err.exit
            }
        }
        "run" => run_cmd::run(globals, args),
        "mcp" => match args::parse_mcp_args(args) {
            Ok(mcp_args) => run_mcp(globals, mcp_args),
            Err(error) => {
                out::print_error(&error, globals.pretty);
                error.exit
            }
        },
        "diag" => diag_cmd::run(globals, args),
        "gpu" => gpu_cmd::run(globals, args),
        "edit" => edit::run(globals, args),
        "diff" => {
            if let Some((first, rest)) = args.split_first()
                && diff_cmd::handles(first)
            {
                diff_cmd::run(globals, first, rest)
            } else {
                diff_cmd::run(globals, "diff", args)
            }
        }
        "image" => image::run(globals, args),
        "texture" => texture::run(globals, args),
        "tasks" => {
            let Some((cmd, rest)) = args.split_first() else {
                return Err("tasks subcommand requires a command word".into());
            };
            run_tasks_word(globals, cmd, rest)
        }
        "update" => update::run(globals, args),
        "changelog" => changelog::run(globals, args),
        "cycles_serve" | "__cycles_serve" => {
            let Some(binary) = args.first() else {
                return Err("cycles_serve requires a binary path".into());
            };
            i32::from(native::warm::serve(Path::new(binary)).is_err())
        }
        other if diff_cmd::handles(other) => diff_cmd::run(globals, other, args),
        other if tasks_cmd::is_tasks_word(other) => run_tasks_word(globals, other, args),
        other => return Err(format!("unknown CLI subcommand '{other}'")),
    };
    Ok(code)
}

/// Execute a pre-compiled Blood plugin using `run_cmd.rs`'s exact daemon/ephemeral
/// exchange and output/error formatting.
pub fn cli_program_run_rpc(globals: &Globals, req_kv: &[(String, String)]) -> i32 {
    let t_all = Instant::now();
    let mut opts = run_cmd::Opts::default();
    let mut plugin = String::new();
    let mut artifact_hash = String::new();
    let mut compile_ms = 0.0f64;
    let mut cache_hit = false;
    let mut mode = String::from("run");
    let mut compile_error: Option<String> = None;
    let mut compile_hint: Option<String> = None;
    let mut pending_arg_k: Option<String> = None;
    let mut width: Option<u32> = None;
    let mut height: Option<u32> = None;
    let mut frame_width: Option<u32> = None;
    let mut frame_height: Option<u32> = None;
    let mut cwd_override: Option<PathBuf> = None;
    let mut needs_gpu = false;
    let mut explicit_plugin: Option<bool> = None;
    let mut has_denoise = false;
    let mut has_include_qa = false;
    let mut elapsed_before_ns: Option<u64> = None;
    let mut coerced_handle: Option<u64> = None;
    let mut fallback_path: Option<PathBuf> = None;
    let mut fallback_code: Option<String> = None;
    let mut expected_abi_tag: Option<u64> = None;

    let fail_parse = |msg: String| -> i32 {
        let err = CliError::validation(msg);
        out::print_error(&err, globals.pretty);
        err.exit
    };

    for (k, v) in req_kv {
        match k.as_str() {
            "plugin" => plugin = v.clone(),
            "artifact_hash" => artifact_hash = v.clone(),
            "compile_ms" if !v.trim().is_empty() => {
                compile_ms = v.trim().parse::<f64>().unwrap_or(0.0);
            }
            "cache_hit" => cache_hit = parse_bool(v),
            "mode" if !v.is_empty() => mode = v.clone(),
            "compile_error" if !v.is_empty() => compile_error = Some(v.clone()),
            "compile_hint" | "fix_hint" if !v.is_empty() => compile_hint = Some(v.clone()),
            "arg" if !v.is_empty() => match run_cmd::parse_script_kv(v) {
                Ok(pair) => opts.script_args.push(pair),
                Err(e) => return fail_parse(format!("{e:#}")),
            },
            "arg_k" => pending_arg_k = Some(v.clone()),
            "arg_v" => {
                if let Some(key) = pending_arg_k.take() {
                    opts.script_args.push((key, v.clone()));
                }
            }
            "input" | "in" | "open" if !v.is_empty() => opts.inputs.push(PathBuf::from(v)),
            "root" if !v.is_empty() => opts.root = Some(PathBuf::from(v)),
            "cwd" if !v.is_empty() => cwd_override = Some(PathBuf::from(v)),
            "render" | "sheet" | "still" if !v.is_empty() => opts.render = Some(PathBuf::from(v)),
            "preview" => opts.preview = parse_bool(v),
            "preset" if !v.trim().is_empty() => match run_cmd::parse_preset(v) {
                Ok(p) => opts.preset = Some(p),
                Err(e) => return fail_parse(format!("{e:#}")),
            },
            "views" if !v.is_empty() => opts.views = Some(v.clone()),
            "rulers" => opts.rulers = parse_bool(v),
            "frame" | "at" | "at_frame" if !v.trim().is_empty() => {
                match run_cmd::parse_frame_arg(v.trim()) {
                    Ok(f) => opts.at_frame = Some(f),
                    Err(e) => return fail_parse(format!("{e:#}")),
                }
            }
            "target" if !v.is_empty() => opts.targets.push(v.clone()),
            "steps" if !v.trim().is_empty() => match run_cmd::positive("--steps", v) {
                Ok(n) => opts.steps = n,
                Err(e) => return fail_parse(format!("{e:#}")),
            },
            "columns" if !v.trim().is_empty() => match run_cmd::whole("--columns", v) {
                Ok(n) => opts.columns = n,
                Err(e) => return fail_parse(format!("{e:#}")),
            },
            "size" if !v.trim().is_empty() => match run_cmd::parse_size(v.trim()) {
                Ok(wh) => opts.size = Some(wh),
                Err(e) => return fail_parse(format!("{e:#}")),
            },
            "width" if !v.trim().is_empty() => match run_cmd::positive("--width", v) {
                Ok(n) => width = Some(n),
                Err(e) => return fail_parse(format!("{e:#}")),
            },
            "height" if !v.trim().is_empty() => match run_cmd::positive("--height", v) {
                Ok(n) => height = Some(n),
                Err(e) => return fail_parse(format!("{e:#}")),
            },
            "samples" | "spp" if !v.trim().is_empty() => match run_cmd::whole("--spp", v) {
                Ok(n) => opts.spp = Some(n),
                Err(e) => return fail_parse(format!("{e:#}")),
            },
            "device" if !v.trim().is_empty() => match run_cmd::parse_device(v) {
                Ok(d) => {
                    opts.device = d;
                    opts.device_explicit = true;
                }
                Err(e) => return fail_parse(format!("{e:#}")),
            },
            "denoise" => {
                opts.denoise = parse_bool(v);
                has_denoise = true;
            }
            "out" | "out_glb" if !v.is_empty() => opts.out_glb = Some(PathBuf::from(v)),
            "save" | "save_blend" if !v.is_empty() => opts.save_blend = Some(PathBuf::from(v)),
            "frames" if !v.trim().is_empty() => match run_cmd::whole("--frames", v) {
                Ok(n) => opts.frames = Some(n),
                Err(e) => return fail_parse(format!("{e:#}")),
            },
            "frame_size" if !v.trim().is_empty() => match run_cmd::parse_size(v.trim()) {
                Ok(wh) => opts.frame_size = Some(wh),
                Err(e) => return fail_parse(format!("{e:#}")),
            },
            "frame_width" if !v.trim().is_empty() => {
                frame_width = v.trim().parse::<u32>().ok().filter(|&n| n > 0);
            }
            "frame_height" if !v.trim().is_empty() => {
                frame_height = v.trim().parse::<u32>().ok().filter(|&n| n > 0);
            }
            "frame_spp" | "frame_samples" if !v.trim().is_empty() => match run_cmd::whole("--frame-spp", v) {
                Ok(n) => opts.frame_spp = Some(n),
                Err(e) => return fail_parse(format!("{e:#}")),
            },
            "out_dir" if !v.is_empty() => opts.out_dir = Some(PathBuf::from(v)),
            "qa" | "include_qa" => {
                opts.qa = parse_bool(v);
                has_include_qa = true;
            }
            "needs_gpu" => needs_gpu = parse_bool(v),
            "has_plugin" => explicit_plugin = Some(parse_bool(v)),
            "_elapsed_before_ns" => elapsed_before_ns = v.trim().parse::<u64>().ok(),
            "coerced_handle" if !v.trim().is_empty() => {
                coerced_handle = v.trim().parse::<u64>().ok();
            }
            "fallback_path" if !v.is_empty() => fallback_path = Some(PathBuf::from(v)),
            "fallback_code" if !v.is_empty() => fallback_code = Some(v.clone()),
            "abi_tag" if !v.trim().is_empty() => {
                expected_abi_tag = v.trim().parse::<u64>().ok();
            }
            "display_name" => opts.script = v.clone(),
            "reset" => opts.reset = v == "1" || v.eq_ignore_ascii_case("true"),
            // Accepted metadata keys not forwarded as unknown `program.run` params.
            "start_ns" | "direct" | "engine" | "camera" | "keep_cube" | "timeout_ms" => {}
            _ => {}
        }
    }

    let fallback = fallback_path
        .map(run_cmd::FallbackSource::Path)
        .or_else(|| fallback_code.map(run_cmd::FallbackSource::Code));

    let coerced_value = coerced_handle.and_then(|h| {
        COERCED_PROGRAM_RUNS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&h)
    });

    if let Some(msg) = compile_error {
        let hint = compile_hint
            .filter(|h| !h.trim().is_empty())
            .unwrap_or_else(|| blood_compile::compile_error_fix_hint(&msg));
        let err = CliError::new("BLOOD_COMPILE_ERROR", msg).with_hint(hint);
        out::print_error(&err, globals.pretty);
        return err.exit;
    }

    if let Some(h) = coerced_handle {
        let Some(Value::Object(map)) = coerced_value else {
            return fail_parse(format!("unknown or already-consumed coerced_handle {h}"));
        };
        let proc_cwd = match std::env::current_dir() {
            Ok(d) => d,
            Err(e) => {
                let err = CliError::internal(e.to_string());
                out::print_error(&err, globals.pretty);
                return err.exit;
            }
        };
        let cwd = match cwd_override {
            Some(p) if p.is_absolute() => p,
            Some(p) => proc_cwd.join(p),
            None => proc_cwd,
        };
        let map_has_plugin = map
            .get("plugin")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty());
        let has_plugin = explicit_plugin.unwrap_or(map_has_plugin);
        let plugin_val = if !plugin.is_empty() {
            json!(plugin)
        } else if let Some(p) = map.get("plugin").filter(|v| v.as_str().is_some_and(|s| !s.is_empty())) {
            p.clone()
        } else {
            return fail_parse("program.run requires non-empty 'plugin'".into());
        };
        return run_cmd::exec_program_run_with_plugin(
            globals,
            &cwd,
            &map,
            plugin_val,
            has_plugin,
            compile_ms,
            cache_hit,
            fallback.as_ref(),
            expected_abi_tag,
        );
    }

    if plugin.is_empty() {
        return fail_parse("program.run requires non-empty 'plugin'".into());
    }

    if opts.size.is_none()
        && (width.is_some() || height.is_some())
    {
        let def = if opts.preview { 400 } else { 960 };
        let w = width.or(height).unwrap_or(def);
        let h = height.or(width).unwrap_or(def);
        opts.size = Some((w, h));
    }
    if opts.frame_size.is_none()
        && let (Some(fw), Some(fh)) = (frame_width, frame_height)
    {
        opts.frame_size = Some((fw, fh));
    }

    let proc_cwd = match std::env::current_dir() {
        Ok(d) => d,
        Err(e) => {
            let err = CliError::internal(e.to_string());
            out::print_error(&err, globals.pretty);
            return err.exit;
        }
    };
    let cwd = match cwd_override {
        Some(p) if p.is_absolute() => p,
        Some(p) => proc_cwd.join(p),
        None => proc_cwd,
    };

    if mode == "program.run" {
        let abs = |p: &Path| {
            if p.is_absolute() {
                p.to_path_buf()
            } else {
                cwd.join(p)
            }
        };
        let work_cwd = opts.root.as_deref().map(abs).unwrap_or_else(|| cwd.clone());
        let mut req_params = Map::new();
        req_params.insert("plugin".into(), json!(plugin));
        req_params.insert("cwd".into(), json!(work_cwd));
        if has_denoise {
            req_params.insert("denoise".into(), json!(opts.denoise));
        }
        if has_include_qa {
            req_params.insert("include_qa".into(), json!(opts.qa));
        }
        if !opts.inputs.is_empty() {
            let abs_inputs: Vec<String> = opts
                .inputs
                .iter()
                .map(|p| abs(p).display().to_string())
                .collect();
            req_params.insert("inputs".into(), json!(abs_inputs));
        }
        if !opts.script_args.is_empty() {
            let encoded: Vec<String> = opts
                .script_args
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            req_params.insert("args".into(), json!(encoded));
        }
        if opts.render.is_some() || opts.views.is_some() {
            let mut post_render = Map::new();
            post_render.insert("device".into(), json!(opts.effective_device()));
            if let Some(ref render_preset) = opts.preset {
                post_render.insert("preset".into(), json!(render_preset));
            }
            let spp = opts.spp.unwrap_or(32);
            let (w, h) = opts.size.unwrap_or((960, 960));
            if let Some(ref preset) = opts.views {
                let out_sheet = opts
                    .render
                    .as_deref()
                    .map(abs)
                    .unwrap_or_else(|| cwd.join("contact_sheet.png"));
                let mut vmap = Map::new();
                vmap.insert("preset".into(), json!(preset));
                vmap.insert("path".into(), json!(out_sheet));
                vmap.insert("width".into(), json!(w));
                vmap.insert("height".into(), json!(h));
                vmap.insert("samples".into(), json!(spp));
                vmap.insert("columns".into(), json!(opts.columns));
                vmap.insert("rulers".into(), json!(opts.rulers));
                vmap.insert("steps".into(), json!(opts.steps));
                vmap.insert("targets".into(), json!(opts.targets));
                if let Some(f) = opts.at_frame {
                    vmap.insert("frame".into(), json!(f));
                }
                post_render.insert("views".into(), Value::Object(vmap));
            } else if let Some(ref still) = opts.render {
                post_render.insert(
                    "still".into(),
                    json!({
                        "path": abs(still),
                        "width": w,
                        "height": h,
                        "samples": spp,
                    }),
                );
            }
            req_params.insert("post_render".into(), Value::Object(post_render));
        }
        let has_plugin = match explicit_plugin {
            Some(has) => has,
            None => artifact_hash.is_empty() && compile_ms <= 0.0 && !cache_hit,
        };
        return run_cmd::exec_program_run_with_plugin(
            globals,
            &cwd,
            &req_params,
            json!(plugin),
            has_plugin,
            compile_ms,
            cache_hit,
            fallback.as_ref(),
            expected_abi_tag,
        );
    }

    let compiled = blood_compile::CompiledBlood {
        plugin_path: PathBuf::from(plugin),
        artifact_hash,
        compile_ms,
        cache_hit,
    };
    let t_start = elapsed_before_ns
        .and_then(|ns| t_all.checked_sub(std::time::Duration::from_nanos(ns)))
        .unwrap_or(t_all);
    match run_cmd::exec_compiled_blood(
        globals,
        &cwd,
        opts,
        compiled,
        fallback.as_ref(),
        expected_abi_tag,
        needs_gpu,
        t_start,
    ) {
        Ok(val) => {
            output::print_json(&val, globals.pretty);
            0
        }
        Err(e) => {
            output::print_error(&e, globals.pretty);
            e.exit
        }
    }
}

/// Resolve (and auto-start unless `--no-start`) the target daemon session.
/// Returns `(socket_path, token, session_id)`.
pub fn cli_ensure_daemon(globals: &Globals) -> Result<(String, String, String), (i32, String)> {
    let start = if globals.no_start {
        session::Start::Disabled
    } else {
        session::Start::Auto
    };
    let resolved = session::resolve_for_call(globals, start).map_err(|e| (e.exit, e.message))?;
    Ok((
        resolved.socket_path.to_string_lossy().into_owned(),
        resolved.token.unwrap_or_default(),
        resolved.session_id,
    ))
}

/// Print a protocol-shaped CLI error to stderr without leaking dynamic code strings.
pub fn cli_print_error(code: &str, message: &str, hint: &str, exit_code: i32, pretty: bool) -> i32 {
    let mut message = message;
    let mut details: Option<Value> = None;
    if let Some((head, tail)) = message.split_once(" | details: ")
        && let Ok(value) = serde_json::from_str::<Value>(tail.trim())
    {
        details = Some(value);
        message = head;
    }
    let (message, fix) = message.split_once(" | fix: ").unwrap_or((message, ""));
    let hint = if hint.is_empty() { fix } else { hint };
    let mut body = Map::new();
    body.insert("code".to_string(), Value::String(code.to_string()));
    body.insert("message".to_string(), Value::String(message.to_string()));
    if !hint.is_empty() {
        body.insert("fix_hint".to_string(), Value::String(hint.to_string()));
    }
    if let Some(details) = details {
        body.insert("details".to_string(), details);
    }
    complete_error_body(&mut body);
    let value = json!({ "ok": false, "error": Value::Object(body) });
    out::print_stderr_value(&value, pretty);
    if exit_code > 0 {
        exit_code
    } else {
        ba_mcp::result::exit_code(code)
    }
}

/// Print the parse error for a non-global flag placed before the command name,
/// naming the command and parameter in `details` when `flag` belongs to a later command.
pub fn cli_misplaced_flag(flag: &str, after: &[String]) -> i32 {
    let error = args::misplaced_flag(flag, after);
    out::print_error(&error, false);
    error.exit
}

pub fn cli_is_diff_cmd(cmd: &str) -> bool {
    diff_cmd::handles(cmd)
}

pub fn cli_is_tasks_word(cmd: &str) -> bool {
    tasks_cmd::is_tasks_word(cmd)
}

pub fn cli_cloud_selected(args: &[String]) -> bool {
    #[cfg(feature = "farm")]
    {
        cloud::selected(args)
    }
    #[cfg(not(feature = "farm"))]
    {
        let _ = args;
        false
    }
}

/// Result of probing a daemon for direct `libba_ffi` Blood plugin support (`BKU1` op `0x1f`).
pub enum DirectHostProbe {
    /// Daemon supports direct plugins with the returned 64-bit ABI tag (return `1`).
    Direct(u64),
    /// Daemon does not support direct plugins; fall back to legacy hotload (return `0`).
    Legacy,
    /// Daemon is not running / unreachable (return `2`).
    Unavailable,
    /// Daemon rejected authentication with `AUTH_ERROR` or `PERMISSION_DENIED` (return `-1`).
    AuthError(String),
}

/// Probe the target daemon via `BKU1` op `0x1f` without printing errors.
pub fn cli_probe_direct_host(globals: &Globals) -> DirectHostProbe {
    let start = if globals.no_start {
        session::Start::Disabled
    } else {
        session::Start::Auto
    };
    let Ok(resolved) = session::resolve_for_call(globals, start) else {
        return DirectHostProbe::Unavailable;
    };
    let Ok(mut stream) = ba_protocol::transport::connect(&resolved.socket_path) else {
        return DirectHostProbe::Unavailable;
    };
    let timeout = Some(Duration::from_secs(5));
    let _ = stream.set_read_timeout(timeout);
    let _ = stream.set_write_timeout(timeout);

    let (flags, body_len) = match &resolved.token {
        Some(tok) => match u32::try_from(tok.len()).ok().and_then(|n| n.checked_add(4)) {
            Some(total) => (1u8, total),
            None => return DirectHostProbe::Unavailable,
        },
        None => (0u8, 0u32),
    };
    let mut frame = Vec::with_capacity(16 + body_len as usize);
    frame.extend_from_slice(b"BKU1");
    frame.extend_from_slice(&[0x1f, flags, 0, 0]);
    frame.extend_from_slice(&1u32.to_le_bytes());
    frame.extend_from_slice(&body_len.to_le_bytes());
    if let Some(tok) = &resolved.token {
        frame.extend_from_slice(&(tok.len() as u32).to_le_bytes());
        frame.extend_from_slice(tok.as_bytes());
    }
    if stream.write_all(&frame).is_err() || stream.flush().is_err() {
        return DirectHostProbe::Unavailable;
    }

    loop {
        let mut hdr = [0u8; 12];
        if stream.read_exact(&mut hdr).is_err() {
            return DirectHostProbe::Unavailable;
        }
        let op = hdr[0];
        let len = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
        if len > ba_protocol::watch::HEADER {
            return DirectHostProbe::Legacy;
        }
        let mut body = vec![0u8; len];
        if len > 0 && stream.read_exact(&mut body).is_err() {
            return DirectHostProbe::Unavailable;
        }
        if op == 0x81 {
            continue;
        }
        if op == 0x9f && body.len() == 20 {
            let resp_flags = u32::from_le_bytes(body[0..4].try_into().unwrap());
            let abi_tag = u64::from_le_bytes(body[12..20].try_into().unwrap());
            return if (resp_flags & 1) != 0 {
                DirectHostProbe::Direct(abi_tag)
            } else {
                DirectHostProbe::Legacy
            };
        }
        if op == 0x80 && body.len() >= 4 {
            let code_len = u32::from_le_bytes(body[0..4].try_into().unwrap()) as usize;
            if let Some(end) = 4usize.checked_add(code_len)
                && end <= body.len()
                && let Ok(code) = std::str::from_utf8(&body[4..end])
                && matches!(code, "AUTH_ERROR" | "PERMISSION_DENIED")
            {
                return DirectHostProbe::AuthError(code.to_owned());
            }
        }
        return DirectHostProbe::Legacy;
    }
}

/// Outcome of compiling a Blood script via the legacy `BaHostApi` hotload compiler.
pub enum LegacyCompileOutcome {
    Ok {
        plugin_path: String,
        artifact_hash: String,
        compile_ms: String,
        cache_hit: bool,
    },
    CompileError(String),
    ToolchainError {
        message: String,
        fix_hint: String,
    },
    OtherError(String),
}

pub fn cli_compile_legacy_blood(
    runtime_root: &Path,
    source: &str,
    display_name: &str,
    modules: &[(String, String)],
    project_cwd: Option<&Path>,
) -> LegacyCompileOutcome {
    match blood_compile::compile_or_cached_with_modules_in(
        runtime_root,
        source,
        display_name,
        modules,
        project_cwd,
    ) {
        Ok(c) => LegacyCompileOutcome::Ok {
            plugin_path: c.plugin_path.to_string_lossy().into_owned(),
            artifact_hash: c.artifact_hash,
            compile_ms: format!("{:.2}", c.compile_ms),
            cache_hit: c.cache_hit,
        },
        Err(err) => {
            if let Some(ce) = err.downcast_ref::<blood_compile::BloodCompileError>() {
                LegacyCompileOutcome::CompileError(ce.diagnostics.clone())
            } else if let Some(te) = err.downcast_ref::<blood_compile::BloodToolchainError>() {
                LegacyCompileOutcome::ToolchainError {
                    message: te.message.clone(),
                    fix_hint: te.fix_hint.clone(),
                }
            } else {
                LegacyCompileOutcome::CompileError(format!("{err:#}"))
            }
        }
    }
}

/// Outcome of coercing `ba program.run` tokens through `ba-spec` + `params::coerce_params`.
pub enum CoerceProgramRunOutcome {
    /// Coerced and stored under `handle`; returns BSL1 k/v items (return `0`).
    Ok(Vec<String>),
    /// `--help` / `-h` was printed (return `-100`).
    HelpPrinted,
    /// Error was already printed to stderr with this exit code (`> 0`).
    ErrorPrinted(i32),
}

pub fn cli_coerce_program_run(globals: &Globals, tokens: &[String]) -> CoerceProgramRunOutcome {
    if tokens.iter().any(|t| t == "--help" || t == "-h") {
        let _ = registry_cmds::describe(globals, &["program.run".to_string()]);
        return CoerceProgramRunOutcome::HelpPrinted;
    }
    let Some(spec) = ba_spec::SpecRegistry::find_command("program.run") else {
        let err = registry_cmds::unknown_command("program.run");
        out::print_error(&err, globals.pretty);
        return CoerceProgramRunOutcome::ErrorPrinted(err.exit.max(1));
    };
    let mut coerced = match params::coerce_params(&spec, tokens) {
        Ok(v) => v,
        Err(err) => {
            out::print_error(&err, globals.pretty);
            return CoerceProgramRunOutcome::ErrorPrinted(err.exit.max(1));
        }
    };
    ba_spec::coerce_params(&mut coerced, &spec.params_schema);

    let Some(map) = coerced.as_object() else {
        let err = CliError::validation("program.run parameters must be a JSON object");
        out::print_error(&err, globals.pretty);
        return CoerceProgramRunOutcome::ErrorPrinted(err.exit.max(1));
    };
    let plugin = map.get("plugin").and_then(Value::as_str).unwrap_or("");
    let code = map.get("code").and_then(Value::as_str).unwrap_or("");
    let path = map.get("path").and_then(Value::as_str).unwrap_or("");
    let has_plugin = !plugin.is_empty();
    let has_code = !code.is_empty();
    let has_path = !path.is_empty();
    if has_plugin && (has_code || has_path) {
        let err = CliError::validation("program.run accepts either plugin or code/path, not both");
        out::print_error(&err, globals.pretty);
        return CoerceProgramRunOutcome::ErrorPrinted(err.exit.max(1));
    }
    if has_code && has_path {
        let err = CliError::validation("program.run accepts either code or path, not both");
        out::print_error(&err, globals.pretty);
        return CoerceProgramRunOutcome::ErrorPrinted(err.exit.max(1));
    }
    if !has_plugin && !has_code && !has_path {
        let err = CliError::validation("program.run requires one of code, path or plugin");
        out::print_error(&err, globals.pretty);
        return CoerceProgramRunOutcome::ErrorPrinted(err.exit.max(1));
    }
    let root = map.get("root").and_then(Value::as_str).unwrap_or("");
    let cwd = map.get("cwd").and_then(Value::as_str).unwrap_or("");

    let handle = NEXT_COERCED_ID.fetch_add(1, Ordering::Relaxed);
    let items = vec![
        "handle".to_owned(),
        handle.to_string(),
        "has_code".to_owned(),
        if has_code { "1" } else { "0" }.to_owned(),
        "code".to_owned(),
        code.to_owned(),
        "has_path".to_owned(),
        if has_path { "1" } else { "0" }.to_owned(),
        "path".to_owned(),
        path.to_owned(),
        "has_plugin".to_owned(),
        if has_plugin { "1" } else { "0" }.to_owned(),
        "plugin".to_owned(),
        plugin.to_owned(),
        "root".to_owned(),
        root.to_owned(),
        "cwd".to_owned(),
        cwd.to_owned(),
    ];
    COERCED_PROGRAM_RUNS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(handle, coerced);
    CoerceProgramRunOutcome::Ok(items)
}

pub fn run_argv() -> i32 {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if let [cmd, binary] = argv.as_slice()
        && cmd == "__cycles_serve"
    {
        return i32::from(native::warm::serve(std::path::Path::new(binary)).is_err());
    }
    // A bare version probe needs only the compiled-in release string.
    if matches!(argv.as_slice(), [arg] if matches!(arg.as_str(), "-V" | "--version" | "version")) {
        return version();
    }
    dispatch(&argv)
}

fn version() -> i32 {
    out::print_text(concat!(
        "ba ",
        env!("BA_BUILD_VERSION"),
        " (",
        env!("BA_BUILD_COMMIT"),
        " ",
        env!("BA_BUILD_DATE"),
        ")\n"
    ));
    0
}

fn dispatch(argv: &[String]) -> i32 {
    let parsed = match args::parse(argv) {
        Ok(parsed) => parsed,
        Err(error) => {
            out::print_error(&error, false);
            return error.exit;
        }
    };
    let globals = parsed.globals;
    // Remove scratch dirs left by dead daemons in this runtime; live owners and the current
    // process are never touched.
    ba_supervisor::liveness::prune_stale_scratch_dirs(&session::runtime_root(&globals));
    // Physics solved in this process queues for the machine's GPU like a daemon render.
    let gate = globals.clone();
    ba_core::dom::gpu_gate::install(move |workload| {
        gpu_cmd::enter(&gate, workload)
            .map(|slot| slot.map(|slot| Box::new(slot) as ba_core::dom::gpu_gate::Guard))
            .map_err(|e| anyhow::anyhow!("{}: {}", e.code, e.message))
    });
    // An operation key belongs to one creation command, never to a local view or admin call.
    if globals.request_key.is_some() && !matches!(&parsed.invocation, Invocation::Run { .. }) {
        let error = CliError::validation(
            "--request-key applies to session.open and session.reset",
        )
        .with_hint(
            "Pass it with the command it identifies, e.g. ba --request-key open-1 --session shot04 session.reset.",
        );
        out::print_error(&error, globals.pretty);
        return error.exit;
    }
    // Daemon administration, farm and task aliases bypass run_command.
    // Strict mode must not start a service through any of those shortcuts.
    if globals.native_strict {
        let service = match &parsed.invocation {
            Invocation::Daemon(_) | Invocation::Mcp(_) | Invocation::Observe(_) => true,
            #[cfg(feature = "farm")]
            Invocation::Worker(_) => true,
            Invocation::Run { cmd, args } => {
                cmd == "farm"
                    || (tasks_cmd::is_tasks_word(cmd) && !(cmd == "status" && args.is_empty()))
            }
            _ => false,
        };
        if service {
            let error = CliError::new(
                "FallbackRequired",
                "FallbackRequired: service command requires ba-daemon",
            )
            .with_details(serde_json::json!({"reason":"service command requires ba-daemon"}));
            out::print_error(&error, globals.pretty);
            return error.exit;
        }
    }
    match parsed.invocation {
        Invocation::Help => registry_cmds::help(),
        Invocation::SubHelp(text) => {
            out::print_text(text);
            0
        }
        Invocation::Version => version(),
        Invocation::Update(args) => update::run(&globals, &args),
        Invocation::Changelog(args) => changelog::run(&globals, &args),
        Invocation::Guide => registry_cmds::guide(&globals, &[]),
        Invocation::Describe(list) if parsed.command.as_deref() == Some("describe") => {
            if diff_cmd::matches_describe(&list) {
                return diff_cmd::describe(&globals, &list);
            }
            registry_cmds::describe(&globals, &list)
        }
        Invocation::Describe(list) => registry_cmds::guide(&globals, &list),
        Invocation::Commands(list) => registry_cmds::commands(&globals, &list),
        Invocation::Search(list) => registry_cmds::search(&globals, &list),
        Invocation::Daemon(list) => run_daemon(&globals, &list),
        Invocation::SessionList(list) => run_session_list(&globals, &list),
        Invocation::Observe(args) => observe::run(&globals, &args),
        Invocation::Extension(list) => extension_cmd::run(&globals, &list),
        Invocation::ClothPresets => {
            output::print_json(&serde_json::json!(ba_cloth_gpu::PRESETS), globals.pretty);
            0
        }
        Invocation::SoftbodyPresets => {
            output::print_json(
                &serde_json::json!(ba_cloth_gpu::softbody::PRESETS),
                globals.pretty,
            );
            0
        }
        Invocation::Fluid(list) => fluid_cmd::run(&globals, &list),
        #[cfg(feature = "farm")]
        Invocation::Worker(list) => worker::run(&globals, &list),
        #[cfg(feature = "farm")]
        Invocation::Run { cmd, args } if cmd == "farm" => cloud::run(&globals, &args),
        #[cfg(feature = "farm")]
        Invocation::Run { cmd, args }
            if !globals.native_strict && cmd == "render.sequence" && cloud::selected(&args) =>
        {
            cloud::sequence(&globals, &args)
        }
        #[cfg(feature = "farm")]
        Invocation::Run { cmd, args }
            if !globals.native_strict && cmd == "render.frame" && cloud::selected(&args) =>
        {
            cloud::frame(&globals, &args)
        }
        Invocation::Mcp(args) => run_mcp(&globals, args),
        Invocation::RunScript(args) => run_cmd::run(&globals, &args),
        Invocation::Run { cmd, args } if cmd == "diag" => diag_cmd::run(&globals, &args),
        Invocation::Run { cmd, args } if cmd == "gpu" => gpu_cmd::run(&globals, &args),
        Invocation::Run { cmd, args } if cmd == "edit" => edit::run(&globals, &args),
        Invocation::Run { cmd, args } if diff_cmd::handles(&cmd) => {
            diff_cmd::run(&globals, &cmd, &args)
        }
        Invocation::Run { cmd, args } if cmd == "image" => image::run(&globals, &args),
        Invocation::Run { cmd, args } if cmd == "texture" => texture::run(&globals, &args),
        Invocation::Run { cmd, args } if cmd == "status" && args.is_empty() => {
            run_command(&globals, "status", &[])
        }
        // The task system's words exist only while config `tasks` is on (plus the farm view of
        // `status` when config `farm` is); the config is read for them alone.
        Invocation::Run { cmd, args } if tasks_cmd::is_tasks_word(&cmd) => {
            match tasks_cmd::config() {
                Ok(config) if config.tasks => tasks_cmd::run(&globals, &cmd, &args, &config),
                #[cfg(feature = "farm")]
                Ok(config) if config.farm && cmd == "status" && args.is_empty() => {
                    tasks_cmd::run(&globals, &cmd, &args, &config)
                }
                Ok(_) => run_command(&globals, &cmd, &args),
                Err(error) => {
                    out::print_error(&error, globals.pretty);
                    error.exit
                }
            }
        }
        Invocation::Run { cmd, args } => run_command(&globals, &cmd, &args),
    }
}

pub fn run_command(globals: &Globals, command: &str, tokens: &[String]) -> i32 {
    let status = command == "status" && tokens.is_empty();
    let command = if status {
        "session.info"
    } else if command == "lint" {
        "scene.lint"
    } else {
        command
    };
    if tokens
        .iter()
        .any(|token| token == "--help" || token == "-h")
    {
        if command == "scene.lint" {
            out::print_text(include_str!("lint_help.txt"));
            return 0;
        }
        if command == "bake" {
            out::print_text(args::BAKE_USAGE);
            return 0;
        }
        return registry_cmds::describe(globals, &[command.to_string()]);
    }

    let spec = if command == "bake" {
        Some(native::bake_spec())
    } else {
        ba_spec::SpecRegistry::find_command(command)
    };
    let Some(spec) = spec else {
        let error = registry_cmds::unknown_command(command);
        out::print_error(&error, globals.pretty);
        return error.exit;
    };

    // The bake commands accept kebab-case flags as well as the canonical snake_case
    // parameter names (--uv-map, --pass-filter, --width, ...). bake and bake.cycles also
    // accept the ergonomic aliases (--sources/--high, --selected-to-active, --no-pass-*).
    let normalized;
    let tokens = if matches!(command, "bake" | "bake.cycles" | "bake.snow") {
        normalized = args::normalize_bake_tokens(
            tokens,
            matches!(command, "bake" | "bake.cycles"),
        );
        normalized.as_slice()
    } else {
        tokens
    };
    let mut params = match params::coerce_params(&spec, tokens) {
        Ok(params) => params,
        Err(error) => {
            out::print_error(&error, globals.pretty);
            return error.exit;
        }
    };

    // A bare shot ID belongs to the caller's project, even with a warm daemon.
    if matches!(command, "session.open" | "session.save")
        && let Some(id) = params["path"].as_str()
        && !id.starts_with(['~', '/'])
        && !std::path::Path::new(id).is_absolute()
        && let Ok(path) = std::path::absolute(id)
        && path.ancestors().skip(1).any(|dir| {
            dir.join("project.json").is_file() || dir.join("edit/project.json").is_file()
        })
    {
        params["path"] = Value::String(path.to_string_lossy().into_owned());
    }
    if matches!(
        command,
        "render.frame" | "render.sequence" | "render.contact_sheet"
    ) && std::env::var_os("BAKU_NO_AUTO_BAKE").is_some_and(|v| v == "1")
    {
        params["auto_bake"] = Value::Bool(false);
    }
    // Relative lint files belong to the invoking shell, even with a long-lived daemon.
    if command == "scene.lint" {
        for key in ["baseline", "save_baseline", "crops"] {
            if let Some(path) = params[key].as_str()
                && !path.starts_with(['~', '/'])
                && let Ok(absolute) = std::path::absolute(path)
            {
                params[key] = Value::String(absolute.to_string_lossy().into_owned());
            }
        }
    }

    // Normalize the same unambiguous scalar strings as the daemon.
    ba_spec::coerce_params(&mut params, &spec.params_schema);
    if command == "spatial.lasso" {
        for key in ["image", "cam_meta", "scene", "out_crop"] {
            if let Some(path) = params[key].as_str() {
                if path.starts_with('~') {
                    params[key] = serde_json::json!(ba_protocol::platform::expand_home(path));
                } else if !path.starts_with("//")
                    && !std::path::Path::new(path).is_absolute()
                    && let Ok(absolute) = std::path::absolute(path)
                {
                    params[key] = Value::String(absolute.to_string_lossy().into_owned());
                }
            }
        }
    }
    if matches!(
        command,
        "session.open" | "session.save" | "export.glb" | "render.frame" | "render.sequence"
    ) {
        for key in ["path", "out_dir"] {
            if let Some(path) = params[key].as_str()
                && path.starts_with('~')
            {
                params[key] = serde_json::json!(ba_protocol::platform::expand_home(path));
            }
        }
    }
    if matches!(command, "bake" | "bake.cycles" | "bake.snow") {
        for key in ["path", "out_dir", "output_dir", "cache_dir"] {
            if let Some(path) = params[key].as_str()
                && path.starts_with('~')
            {
                params[key] = serde_json::json!(ba_protocol::platform::expand_home(path));
            }
        }
    }
    // Files are measured here, like `ba image stats|diff`: no session is involved.
    if matches!(command, "image.stats" | "image.diff" | "image.resize") {
        return image::run_command(globals, command, &params);
    }
    if command == "program.run" {
        return run_cmd::exec_program_run_command(globals, &params);
    }
    if matches!(command, "bake" | "bake.cycles")
        && let Some(path) = params["path"].as_str()
        && !path.is_empty()
        && !path.starts_with("//")
        && !std::path::Path::new(path).is_absolute()
        && let Ok(absolute) = std::path::absolute(path)
    {
        params["path"] = Value::String(absolute.to_string_lossy().into_owned());
    }
    if command == "bake.snow" {
        for key in ["output_dir", "cache_dir"] {
            if let Some(path) = params[key].as_str()
                && !path.is_empty()
                && !path.starts_with("//")
                && !std::path::Path::new(path).is_absolute()
                && let Ok(absolute) = std::path::absolute(path)
            {
                params[key] = Value::String(absolute.to_string_lossy().into_owned());
            }
        }
    }
    let wire_cmd = if command == "bake" { "bake.cycles" } else { command };
    native::dispatch(globals, wire_cmd, &params, status, || {
        daemon_command(globals, wire_cmd, params.clone(), &spec, status)
    })
}

fn daemon_command(
    globals: &Globals,
    command: &str,
    params: Value,
    spec: &ba_spec::CommandSpec,
    status: bool,
) -> i32 {
    let annotate = |value: &mut Value| -> Result<(), CliError> {
        if status {
            let owner = session::resolve_for_call(globals, session::Start::Disabled)?;
            native::daemon_status(globals, value, &owner)
                .map_err(|e| CliError::connection(e.to_string()))?;
        } else if command == "session.info" {
            native::daemon_info(value);
        }
        Ok(())
    };
    // Read-only `ba status` must never wake or restore a parked checkpoint (for example
    // an older build's checkpoint left behind after an upgrade), and must still report
    // live farm, task, and GPU status when the session is evicted or (for plain
    // `ba status`) when `default` is absent.
    if status && globals.socket.is_none() {
        let root = session::runtime_root(globals);
        let name = globals.session_name();
        match session::offline_status(globals, &root, &name) {
            Ok(Some(value)) => {
                out::print_json(&value, globals.pretty);
                return 0;
            }
            Ok(None) => {}
            Err(error) => {
                out::print_error(&error, globals.pretty);
                return error.exit;
            }
        }
    }
    // One keyed creation, or a command on a session still pending its reset, goes through the
    // shared logical path; every other call keeps the CLI's direct daemon flow.
    match session::logical_dispatch(globals, command, &params) {
        Ok(Some(mut value)) => {
            if let Err(e) = annotate(&mut value) {
                out::print_error(&e, globals.pretty);
                return e.exit;
            }
            out::print_json(&value, globals.pretty);
            return if value.get("ok") == Some(&Value::Bool(false)) {
                ba_mcp::result::EXIT_CHECK_FAILED
            } else {
                0
            };
        }
        Ok(None) => {}
        Err(error) => {
            out::print_error(&error, globals.pretty);
            return error.exit;
        }
    }

    let start = session::Start::for_command(command, globals.no_start);
    let mut resolved = match session::resolve_for_call(globals, start) {
        Ok(resolved) => resolved,
        Err(error) => {
            out::print_error(&error, globals.pretty);
            return error.exit;
        }
    };

    // A daemon on another wire version (one too old to send keepalives, say) is not used.
    if globals.socket.is_none()
        && !matches!(command, "session.ping" | "session.shutdown")
        && let Err(error) = session::check_protocol(globals, &resolved)
    {
        out::print_error(&error, globals.pretty);
        return error.exit;
    }

    // Named sessions the CLI may start (or recover, once already resolved) get one recovery
    // through the supervisor.
    let can_start = globals.socket.is_none() && start.can_recover();
    let mut recovered = false;
    let mut connection = match client::Client::connect(&resolved.socket_path) {
        Ok(connection) => connection,
        Err(_first_err) if can_start => {
            recovered = true;
            match recover_session(globals) {
                Ok((fresh, conn)) => {
                    resolved = fresh;
                    conn
                }
                Err(error) => {
                    out::print_error(&error, globals.pretty);
                    return error.exit;
                }
            }
        }
        Err(error) => {
            // Attach-only commands never replace a session: one that just exited is gone.
            if let Some(reason) = start.attach_reason() {
                let error = session::attach_error(&resolved.session_id, reason);
                out::print_error(&error, globals.pretty);
                return error.exit;
            }
            let error = error.with_details(serde_json::json!({
                "session": resolved.session_id,
                "socket": resolved.socket_path.display().to_string(),
                "pid": resolved.pid,
            }));
            out::print_error(&error, globals.pretty);
            return error.exit;
        }
    };
    let restarted = can_start
        && !recovered
        && !status
        && command != "session.ping"
        && session::park_stale(&resolved);
    let wire_cmd = if status { "session.status" } else { command };
    let request_for = |session: &session::Session, cmd_name: &str| Request {
        id: Some("cli".to_string()),
        cmd: cmd_name.to_string(),
        params: params.clone(),
        token: session.token.clone(),
        protocol: ba_protocol::PROTOCOL_VERSION,
        extensions: None,
    };
    let request = |session: &session::Session| request_for(session, wire_cmd);
    // A clean upgrade and a concurrent idle park both hand off an
    // unexecuted command. Resume through the same logical session path.
    let mut result = (!restarted).then(|| connection.exchange(&request(&resolved)));
    if status
        && matches!(
            &result,
            Some(Ok(resp)) if resp.error_code() == Some(ba_protocol::ErrorCode::UnknownCommand)
        )
    {
        result = Some(connection.exchange(&request_for(&resolved, command)));
    }
    if restarted
        || (can_start
            && matches!(&result, Some(Ok(response)) if response.error.as_ref().is_some_and(|e|
            e.code==ba_protocol::ErrorCode::InvalidState && ba_supervisor::parking::refused(e.details.as_ref()))))
    {
        drop(connection);
        let name = &resolved.session_id;
        let root = session::runtime_root(globals);
        if status && globals.socket.is_none() {
            match ba_supervisor::parking::after_park(&root, name)
                .map_err(CliError::internal)
                .and_then(|_| session::offline_status(globals, &root, name))
            {
                Ok(Some(value)) => {
                    out::print_json(&value, globals.pretty);
                    return 0;
                }
                Ok(None) => {}
                Err(e) => {
                    out::print_error(&e, globals.pretty);
                    return e.exit;
                }
            }
        }
        let retried = ba_supervisor::parking::after_park(&root, name)
            .map_err(CliError::internal)
            .and_then(|_| session::call_logical(globals, name, command, &params, None));
        return match retried {
            Ok(mut value) => {
                if let Err(e) = annotate(&mut value) {
                    out::print_error(&e, globals.pretty);
                    return e.exit;
                }
                if restarted && let Some(obj) = value.as_object_mut() {
                    obj.insert("_restarted_stale_daemon".into(), Value::Bool(true));
                }
                out::print_json(&value, globals.pretty);
                if value["ok"] == false {
                    ba_mcp::result::EXIT_CHECK_FAILED
                } else {
                    0
                }
            }
            Err(e) => {
                out::print_error(&e, globals.pretty);
                e.exit
            }
        };
    }
    let mut result = result.expect("only an upgrade skips the first exchange");
    // A connection that drops before the first reply means the daemon died (e.g. it was
    // just killed and its exiting threads still held the listener). A request that was
    // never fully written can't have run, so it is retried on the recovered session; one
    // the daemon may have read is retried only for non-mutating commands, so a mutation
    // never runs twice. A daemon gone silent is treated the same: recovery replaces it.
    // A daemon shutting down refuses it unrun (SESSION_STOPPING): the recovered session is a
    // fresh daemon, started once the old one has exited.
    let retry = match &result {
        Err(client::CallError::Unsent(_)) => true,
        Err(client::CallError::NoReply(_) | client::CallError::Silent(_)) => !spec.mutating,
        Ok(response) => response.error_code() == Some(ba_protocol::ErrorCode::SessionStopping),
        Err(client::CallError::Failed(_)) => false,
    };
    let retry_attempted = retry && can_start && !recovered;
    // Done with this connection: recovery, or the wait for a shut-down daemon's exit, may need
    // the daemon to answer on a connection of its own.
    drop(connection);
    if retry_attempted {
        match recover_session(globals) {
            Ok((fresh, mut connection)) => {
                resolved = fresh;
                result = connection.exchange(&request(&resolved));
            }
            Err(error) => {
                out::print_error(&error, globals.pretty);
                return error.exit;
            }
        }
    }
    match result {
        Ok(response) if response.ok => {
            let build = response.build.clone();
            let mut value = response.result.unwrap_or(Value::Null);
            if status && let Err(e) = native::daemon_status(globals, &mut value, &resolved) {
                let error = CliError::connection(e.to_string());
                out::print_error(&error, globals.pretty);
                return error.exit;
            }
            if !status && command == "session.info" {
                native::daemon_info(&mut value);
            }
            if command == "session.shutdown" && globals.socket.is_none() {
                let paths = session::Paths::resolve(globals.runtime_dir.as_deref());
                paths
                    .manager()
                    .await_shutdown_exit(&mut value, &resolved.session_id);
                // The session is gone: tombstone its operation keys, so a retried open/reset
                // key cannot replay a scene from the generation that just closed.
                if let Err(error) = session::tombstone(&paths, &resolved.session_id) {
                    out::print_error(&error, globals.pretty);
                    return error.exit;
                }
            }
            let mut value = attach_recovery(value, resolved.recovery.take());
            out::attach_daemon_stale(&mut value, build.as_deref(), &resolved.session_id);
            out::print_json(&value, globals.pretty);
            // A check that ran and failed (scene.validate with errors).
            if value.get("ok") == Some(&Value::Bool(false)) {
                ba_mcp::result::EXIT_CHECK_FAILED
            } else {
                0
            }
        }
        Ok(response) => {
            out::print_response_error(&response, &resolved.session_id, globals.pretty);
            response
                .error
                .as_ref()
                .map(|error| ba_mcp::result::exit_code(error.code.as_str()))
                .unwrap_or(ba_mcp::result::EXIT_FAILURE)
        }
        Err(client::CallError::NoReply(error)) if spec.mutating => {
            let error = error
                .with_hint(
                    "The daemon dropped the connection after receiving this mutating command, so it may or may not have run; it was not retried. The next ba command restarts the session and restores the last snapshot: check the scene (scene.inspect, session.info) before repeating it.",
                )
                .with_retryable(false);
            let error = enrich_no_reply(
                error,
                globals,
                &resolved,
                serde_json::json!({
                    "session": resolved.session_id,
                    "command": command,
                    "retried": false,
                }),
            );
            out::print_error(&error, globals.pretty);
            error.exit
        }
        Err(client::CallError::NoReply(error)) => {
            let error = enrich_no_reply(
                error,
                globals,
                &resolved,
                serde_json::json!({
                    "session": resolved.session_id,
                    "command": command,
                    "retried": retry_attempted,
                }),
            );
            out::print_error(&error, globals.pretty);
            error.exit
        }
        Err(client::CallError::Silent(error)) => {
            let error = error
                .with_hint(if spec.mutating {
                    "It may or may not have run this mutating command, so it was not retried. The next ba command replaces the daemon and restores the last snapshot: check the scene (scene.inspect, session.info) before repeating it."
                } else {
                    "Its replacement did not answer either; check \"ba daemon status\" and the daemon log."
                })
                .with_details(serde_json::json!({
                    "session": resolved.session_id,
                    "pid": resolved.pid,
                    "command": command,
                    "silent_ms": ba_protocol::silence_limit().as_millis() as u64,
                }))
                .with_retryable(false);
            out::print_error(&error, globals.pretty);
            error.exit
        }
        Err(error) => {
            let error = error.into_error();
            out::print_error(&error, globals.pretty);
            error.exit
        }
    }
}

/// Append actionable daemon health/exit breadcrumbs to a socket-close error while keeping the
/// original message, and expose the structured fields in `details`.
fn enrich_no_reply(
    mut error: CliError,
    globals: &Globals,
    session: &session::Session,
    extra: Value,
) -> CliError {
    let root = session::runtime_root(globals);
    let logs = ba_supervisor::logs_dir(&root);
    let diag_path = logs.join(format!("{}.diag.json", session.session_id));
    let exit_path = logs.join(format!("{}.exit.json", session.session_id));
    let log_path = logs.join(format!("{}.log", session.session_id));
    let diag = read_json_best_effort(&diag_path).unwrap_or(Value::Null);
    let exit = read_json_best_effort(&exit_path).unwrap_or(Value::Null);
    let pid = exit["pid"]
        .as_u64()
        .or_else(|| diag["pid"].as_u64())
        .or_else(|| session.pid.map(u64::from));
    let last_rss = diag["last_rss_bytes"].as_u64();
    let peak_rss = diag["peak_rss_bytes"].as_u64();
    let exit_code = exit["code"].as_i64();
    let signal = exit["signal"].as_i64();
    let oom_suspected = exit["oom_hint"].as_bool() == Some(true) || signal == Some(9);
    let log_tail = tail_log(&log_path, 2048);

    let mut parts: Vec<String> = Vec::new();
    if let Some(pid) = pid {
        if signal == Some(9) {
            parts.push(format!(
                "daemon pid {pid} killed by SIGKILL / signal 9 — likely OOM"
            ));
        } else if let Some(signal) = signal {
            parts.push(format!("daemon pid {pid} killed by signal {signal}"));
        } else if let Some(code) = exit_code {
            parts.push(format!("daemon pid {pid} exited with code {code}"));
        } else if diag["clean_exit"].as_bool() == Some(true) {
            parts.push(format!("daemon pid {pid} exited cleanly"));
        } else if u32::try_from(pid).is_ok_and(ba_supervisor::liveness::pid_is_alive) {
            parts.push(format!(
                "daemon pid {pid} is still alive; closed connection before replying"
            ));
        } else {
            parts.push(format!("daemon pid {pid} exited before replying"));
        }
    } else {
        parts.push("daemon exited before replying".to_string());
    }
    if let Some(bytes) = last_rss {
        parts.push(format!("last RSS {}", format_bytes(bytes)));
    }
    if let Some(bytes) = peak_rss
        && Some(bytes) != last_rss
    {
        parts.push(format!("peak RSS {}", format_bytes(bytes)));
    }
    parts.push(format!("see {}", log_path.display()));
    error.message = format!("{} ({})", error.message, parts.join("; "));

    let mut details = match error.details.take() {
        Some(Value::Object(map)) => map,
        _ => serde_json::Map::new(),
    };
    if let Value::Object(map) = extra {
        for (key, value) in map {
            details.insert(key, value);
        }
    }
    for (key, value) in [
        ("pid", pid.map(Value::from).unwrap_or(Value::Null)),
        (
            "last_rss_bytes",
            last_rss.map(Value::from).unwrap_or(Value::Null),
        ),
        (
            "peak_rss_bytes",
            peak_rss.map(Value::from).unwrap_or(Value::Null),
        ),
        (
            "exit_code",
            exit_code.map(Value::from).unwrap_or(Value::Null),
        ),
        ("signal", signal.map(Value::from).unwrap_or(Value::Null)),
        ("oom_suspected", Value::Bool(oom_suspected)),
        (
            "log_tail",
            log_tail.map(Value::String).unwrap_or(Value::Null),
        ),
        (
            "log_path",
            Value::String(log_path.display().to_string()),
        ),
    ] {
        details.insert(key.to_string(), value);
    }
    error.details = Some(Value::Object(details));
    error
}

fn read_json_best_effort(path: &std::path::Path) -> Option<Value> {
    let bytes = std::fs::read(path).ok()?;
    serde_json::from_slice(&bytes).ok()
}

fn tail_log(path: &std::path::Path, limit: usize) -> Option<String> {
    let bytes = std::fs::read(path).ok()?;
    let start = bytes.len().saturating_sub(limit);
    let text = String::from_utf8_lossy(&bytes[start..]);
    let text = if start > 0 {
        text.split_once('\n').map_or("", |(_, rest)| rest)
    } else {
        &text
    };
    let trimmed = text.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

fn format_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

/// Start or recover the named session through the supervisor (restoring the last
/// snapshot after a crash) and connect to it.
fn recover_session(globals: &Globals) -> Result<(session::Session, client::Client), CliError> {
    let paths = session::Paths::from_globals(globals);
    let mut fresh = session::ensure_session_slow(&paths, &globals.session_name())?;
    if let Some(tok) = &globals.token {
        fresh.token = Some(tok.clone());
    }
    match client::Client::connect(&fresh.socket_path) {
        Ok(conn) => Ok((fresh, conn)),
        Err(error) => Err(error.with_details(serde_json::json!({
            "session": fresh.session_id,
            "socket": fresh.socket_path.display().to_string(),
            "pid": fresh.pid,
        }))),
    }
}

/// Mark a result produced right after a crash recovery, like SessionManager::call.
pub(crate) fn attach_recovery(result: Value, recovery: Option<Value>) -> Value {
    let Some(recovery) = recovery else {
        return result;
    };
    let mut map = match result {
        Value::Object(map) => map,
        other => {
            let mut map = serde_json::Map::new();
            map.insert("result".to_string(), other);
            map
        }
    };
    map.insert("_recovered".to_string(), Value::Bool(true));
    map.insert("_recovery".to_string(), recovery);
    Value::Object(map)
}

/// `ba session.list [--json]`: the logical view of this runtime root.
pub(crate) fn run_session_list(globals: &Globals, args: &[String]) -> i32 {
    let mut pretty = globals.pretty;
    for arg in args {
        match arg.as_str() {
            "--json" => {}
            "--pretty" | "-p" => pretty = true,
            other => {
                let error = CliError::parse(format!("unknown argument '{other}' for session.list"))
                    .with_hint("Usage: ba session.list [--pretty]");
                out::print_error(&error, globals.pretty);
                return error.exit;
            }
        }
    }
    match session::list_logical(globals).and_then(|v| native::list(globals, v)) {
        Ok(value) => {
            out::print_json(&value, pretty);
            0
        }
        Err(error) => {
            out::print_error(&error, globals.pretty);
            error.exit
        }
    }
}

fn run_daemon(globals: &Globals, args: &[String]) -> i32 {
    let paths = session::Paths::from_globals(globals);
    let mut operation: Option<String> = None;
    let mut name: Option<String> = None;
    let mut all = false;
    let mut kill = false;
    for arg in args {
        if arg == "--json" {
            continue;
        }
        if arg == "--all" {
            all = true;
            continue;
        }
        if arg == "--kill" {
            kill = true;
            continue;
        }
        if arg.starts_with('-') {
            let error = CliError::parse(format!("unknown flag '{arg}' for daemon")).with_hint(
                "Usage: ba daemon <start|stop|status|restart|list> [NAME] [--session NAME] [--all] [--kill]",
            );
            out::print_error(&error, globals.pretty);
            return error.exit;
        }
        if operation.is_none() {
            operation = Some(arg.clone());
        } else if name.is_none() {
            name = Some(arg.clone());
        } else {
            let error = CliError::parse(format!("unexpected argument '{arg}' for daemon"));
            out::print_error(&error, globals.pretty);
            return error.exit;
        }
    }
    let Some(operation) = operation else {
        let error = CliError::parse("ba daemon needs one of start, stop, status, restart, list")
            .with_hint("Example: ba daemon start --session hero");
        out::print_error(&error, globals.pretty);
        return error.exit;
    };

    if let (Some(pos), Some(flag)) = (&name, &globals.session)
        && pos != flag
    {
        let error = CliError::parse(format!(
            "conflicting session names: positional '{pos}' vs --session '{flag}'"
        ))
        .with_hint("Specify the session name once (either positional or via --session).");
        out::print_error(&error, globals.pretty);
        return error.exit;
    }

    if all {
        if operation != "stop" {
            let error = CliError::parse(format!(
                "--all is only supported for 'ba daemon stop', not '{operation}'"
            ));
            out::print_error(&error, globals.pretty);
            return error.exit;
        }
        if name.is_some() || globals.session.is_some() {
            let error = CliError::parse("cannot combine --all with a specific session name")
                .with_hint("Use 'ba daemon stop --all' to stop every running session.");
            out::print_error(&error, globals.pretty);
            return error.exit;
        }
    }

    if kill && operation != "stop" {
        let error = CliError::parse(format!(
            "--kill is only supported for 'ba daemon stop', not '{operation}'"
        ));
        out::print_error(&error, globals.pretty);
        return error.exit;
    }

    let explicit_session = name.is_some() || globals.has_explicit_session();
    let name = name.unwrap_or_else(|| globals.session_name());
    let how = session::StopWait { kill };

    // A restart stops before it starts, so refusing a generated handle afterwards would already
    // have destroyed it. Refuse before stopping: generated ids are attach-only.
    if operation == "restart" {
        match session::generated_name(&paths, &name) {
            Ok(true) => {
                let error = session::generated_error(&name);
                out::print_error(&error, globals.pretty);
                return error.exit;
            }
            Ok(false) => {}
            Err(error) => {
                out::print_error(&error, globals.pretty);
                return error.exit;
            }
        }
    }

    let local = match native::admin(globals, &operation, &name, all) {
        Ok(local) => local,
        Err(e) => {
            out::print_error(&e, globals.pretty);
            return e.exit;
        }
    };
    let result: Result<Value, CliError> = match operation.as_str() {
        "list" => Ok(session::list_sessions(&paths)),
        "start" => session::ensure_session(&paths, &name, session::Start::Auto)
            .and_then(|_| session::session_status(&paths, &name)),
        "status" => session::session_status(&paths, &name),
        "stop" if all => session::stop_all_sessions(&paths, how),
        "stop" if !explicit_session => session::stop_default_or_hint(&paths, how),
        "stop" => session::stop_session(&paths, &name, how),
        "restart" => session::stop_session(&paths, &name, session::StopWait { kill: true })
            .and_then(|_| {
                session::ensure_session(&paths, &name, session::Start::Auto)
                    .and_then(|_| session::session_status(&paths, &name))
            }),
        other => Err(
            CliError::parse(format!("unknown daemon operation '{other}'"))
                .with_hint("Use start, stop, status, restart or list."),
        ),
    };
    match result {
        Ok(mut value) => {
            if operation == "stop"
                && let Err(e) = native::after_stop(globals, &name, all)
            {
                out::print_error(&e, globals.pretty);
                return e.exit;
            }
            if !local.is_empty() {
                if all {
                    value["stopped_count"] = serde_json::json!(
                        value["stopped_count"].as_u64().unwrap_or(0) + local.len() as u64
                    );
                    if let Some(sessions) = value["sessions"].as_array_mut() {
                        sessions.extend(local.into_iter().map(|id|serde_json::json!({"session_id":id,"stopped":true,"engine":"ba-core"})));
                    }
                } else {
                    value =
                        serde_json::json!({"session_id":name,"stopped":true,"engine":"ba-core"});
                }
            }
            out::print_json(&value, globals.pretty);
            0
        }
        Err(error) => {
            out::print_error(&error, globals.pretty);
            error.exit
        }
    }
}

fn run_mcp(globals: &Globals, args: McpArgs) -> i32 {
    let session = globals.session_name();
    // One canonical binding for the process, resolved before the editor is reachable, so a
    // typo fails at startup instead of on the first edit call. The project path is passed
    // in memory, never through the environment.
    let edit = match args.edit.as_deref().map(canonical_project) {
        None => None,
        Some(Ok(project)) => Some(project),
        Some(Err(error)) => {
            out::print_error(&error, globals.pretty);
            return error.exit;
        }
    };
    // SAFETY: the CLI is single-threaded here and has not spawned any threads;
    // these variables are the documented handoff to ba-mcp (RS-17).
    unsafe {
        std::env::set_var("BAKU_SESSION", &session);
        if let Some(runtime_dir) = &globals.runtime_dir {
            std::env::set_var("BAKU_RUNTIME_DIR", runtime_dir);
        }
    }
    ba_mcp::run_mcp_stdio_with_options(ba_mcp::StdioOptions {
        session_id: session,
        output_schema: !args.no_output_schema,
        edit,
        extensions: args.extensions,
    })
}

/// The canonical existing directory `--edit` names: symlinks resolved, so the binding is
/// stable for every later call of this process.
fn canonical_project(path: &std::path::Path) -> Result<std::path::PathBuf, CliError> {
    let canonical = std::fs::canonicalize(path).map_err(|error| {
        CliError::validation(format!(
            "--edit {} is not an existing project directory: {error}",
            path.display()
        ))
        .with_hint("Pass the project directory or project.json.")
    })?;
    if canonical.file_name().is_some_and(|n| n == "project.json") && canonical.is_file() {
        return Ok(canonical.parent().unwrap().to_owned());
    }
    if !canonical.is_dir() {
        return Err(CliError::validation(format!(
            "--edit {} is not a directory",
            canonical.display()
        ))
        .with_hint("Pass the project directory or project.json."));
    }
    Ok(canonical)
}

/// Render a permit-carrying render.sequence / render.frame request.
///
/// Uses the same CLI parameter coercion as [run_command], but sends the
/// request directly to the active session with Request.id = request_id
/// (the cloud permit prefix). No cloud pool logic runs here.
pub fn cli_render_with_id(
    globals: &Globals,
    command: &str,
    tokens: &[String],
    request_id: &str,
) -> i32 {
    if tokens
        .iter()
        .any(|token| token == "--help" || token == "-h")
    {
        return registry_cmds::describe(globals, &[command.to_string()]);
    }
    let Some(spec) = ba_spec::SpecRegistry::find_command(command) else {
        let error = registry_cmds::unknown_command(command);
        out::print_error(&error, globals.pretty);
        return error.exit;
    };
    let mut params = match params::coerce_params(&spec, tokens) {
        Ok(params) => params,
        Err(error) => {
            out::print_error(&error, globals.pretty);
            return error.exit;
        }
    };
    if matches!(
        command,
        "render.frame" | "render.sequence" | "render.contact_sheet"
    ) && std::env::var_os("BAKU_NO_AUTO_BAKE").is_some_and(|v| v == "1")
    {
        params["auto_bake"] = Value::Bool(false);
    }
    ba_spec::coerce_params(&mut params, &spec.params_schema);
    for key in ["path", "out_dir"] {
        if let Some(path) = params[key].as_str()
            && path.starts_with('~')
        {
            params[key] = serde_json::json!(ba_protocol::platform::expand_home(path));
        }
    }
    if command == "render.frame"
        && let Some(obj) = params.as_object_mut()
    {
        obj.insert("farm".to_owned(), Value::Bool(true));
    }
    if let Err(error) = session::logical_dispatch(globals, "session.info", &json!({})) {
        out::print_error(&error, globals.pretty);
        return error.exit;
    }
    if let Err(error) = native::handoff_to_daemon_if_native(
        globals,
        &format!("{command} on cloud farm requires ba-daemon"),
    ) {
        out::print_error(&error, globals.pretty);
        return error.exit;
    }
    let sess = match session::resolve_for_call(
        globals,
        session::Start::for_command(command, globals.no_start),
    ) {
        Ok(sess) => sess,
        Err(error) => {
            out::print_error(&error, globals.pretty);
            return error.exit;
        }
    };
    if let Err(error) = session::check_protocol(globals, &sess) {
        out::print_error(&error, globals.pretty);
        return error.exit;
    }
    let req = Request {
        id: Some(request_id.to_owned()),
        cmd: command.to_owned(),
        params,
        token: sess.token.clone(),
        protocol: ba_protocol::PROTOCOL_VERSION,
        extensions: None,
    };
    let response = with_signal_abort(|| {
        client::Client::connect(&sess.socket_path)
            .and_then(|mut connection| connection.call(&req))
    });
    if cli_signal_aborted() {
        let error = CliError::connection("render interrupted by signal");
        out::print_error(&error, globals.pretty);
        return error.exit;
    }
    match response {
        Ok(r) if r.ok => {
            let mut value = attach_recovery(r.result.unwrap_or(Value::Null), sess.recovery);
            out::attach_daemon_stale(&mut value, r.build.as_deref(), &sess.session_id);
            out::print_json(&value, globals.pretty);
            if value["ok"] == false {
                ba_mcp::result::EXIT_CHECK_FAILED
            } else {
                0
            }
        }
        Ok(r) => {
            out::print_response_error(&r, &sess.session_id, globals.pretty);
            r.error
                .as_ref()
                .map(|error| ba_mcp::result::exit_code(error.code.as_str()))
                .unwrap_or(ba_mcp::result::EXIT_FAILURE)
        }
        Err(error) => {
            out::print_error(&error, globals.pretty);
            error.exit
        }
    }
}

#[cfg(feature = "farm")]
fn cli_lp_str<'a>(data: &'a [u8], what: &str) -> Result<(&'a str, &'a [u8]), CliError> {
    if data.len() < 4 {
        return Err(CliError::validation(format!(
            "remote-run call is truncated before {what}"
        )));
    }
    let len = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
    let end = 4usize.checked_add(len).ok_or_else(|| {
        CliError::validation(format!("remote-run call {what} length overflow"))
    })?;
    if end > data.len() {
        return Err(CliError::validation(format!(
            "remote-run call is truncated inside {what}"
        )));
    }
    let text = std::str::from_utf8(&data[4..end])
        .map_err(|e| CliError::validation(format!("remote-run call {what} is not UTF-8: {e}")))?;
    Ok((text, &data[end..]))
}

fn cli_static_code(code: &str) -> &'static str {
    for candidate in ba_protocol::ErrorCode::ALL {
        if candidate.as_str() == code {
            return candidate.as_str();
        }
    }
    match code {
        "BLOOD_COMPILE_ERROR" => "BLOOD_COMPILE_ERROR",
        "IO_ERROR" => "IO_ERROR",
        "UNSUPPORTED" => "INVALID_STATE",
        _ => "INTERNAL_ERROR",
    }
}

/// Round-trip one BKU1 RemoteRun call with the permit field set to
/// request_id. The packed call carries session, worker, bundle_path and
/// result_path as four length-prefixed UTF-8 strings.
pub fn cli_remote_run_with_permit(globals: &Globals, request_id: &str, call_bytes: &[u8]) -> i32 {
    #[cfg(feature = "farm")]
    {
        use ba_ui_rpc::binary::{Call, Response as BinResp};
        let parsed = (|| -> Result<(String, String, String, String), CliError> {
            let (session, rest) = cli_lp_str(call_bytes, "session")?;
            let (worker, rest) = cli_lp_str(rest, "worker")?;
            let (bundle_path, rest) = cli_lp_str(rest, "bundle_path")?;
            let (result_path, rest) = cli_lp_str(rest, "result_path")?;
            if !rest.is_empty() {
                return Err(CliError::validation(
                    "remote-run call has trailing bytes after result_path",
                ));
            }
            Ok((
                session.to_owned(),
                worker.to_owned(),
                bundle_path.to_owned(),
                result_path.to_owned(),
            ))
        })();
        let (session, worker, bundle_path, result_path) = match parsed {
            Ok(values) => values,
            Err(error) => {
                out::print_error(&error, globals.pretty);
                return error.exit;
            }
        };
        let call = Call::RemoteRun {
            session,
            permit: request_id.to_owned(),
            worker,
            bundle_path,
            result_path,
        };
        match with_signal_abort(|| crate::cloud::bku1_session_call(globals, &call)) {
            Ok(BinResp::RemoteRun { .. }) => 0,
            Ok(BinResp::Error {
                code,
                message,
                fix_hint,
            }) => {
                let mut error = CliError::new(cli_static_code(&code), message);
                if !fix_hint.is_empty() {
                    error = error.with_hint(fix_hint);
                }
                out::print_error(&error, globals.pretty);
                error.exit
            }
            Ok(other) => {
                let error = CliError::internal(format!(
                    "unexpected BKU1 reply for RemoteRun: 0x{:02x}",
                    other.op()
                ));
                out::print_error(&error, globals.pretty);
                error.exit
            }
            Err(error) => {
                let error = CliError::internal(format!("{error:#}"));
                out::print_error(&error, globals.pretty);
                error.exit
            }
        }
    }
    #[cfg(not(feature = "farm"))]
    {
        let _ = (globals, request_id, call_bytes);
        let error = CliError::validation("remote run requires farm support enabled in this build");
        out::print_error(&error, globals.pretty);
        error.exit
    }
}

fn cli_push_lp(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u32).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

#[allow(clippy::too_many_arguments)]
fn cli_pack_preflight_full(
    scene_bytes: u64,
    local_s: f32,
    frame_count: u64,
    local_device: &str,
    error_code: &str,
    error_message: &str,
    fix_hint: &str,
    reason: &str,
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&scene_bytes.to_le_bytes());
    out.extend_from_slice(&local_s.to_le_bytes());
    out.extend_from_slice(&frame_count.to_le_bytes());
    cli_push_lp(&mut out, local_device);
    cli_push_lp(&mut out, error_code);
    cli_push_lp(&mut out, error_message);
    cli_push_lp(&mut out, fix_hint);
    cli_push_lp(&mut out, reason);
    out
}

fn cli_pack_preflight(
    scene_bytes: u64,
    local_s: f32,
    frame_count: u64,
    local_device: &str,
    error_code: &str,
    error_message: &str,
) -> Vec<u8> {
    cli_pack_preflight_full(
        scene_bytes,
        local_s,
        frame_count,
        local_device,
        error_code,
        error_message,
        "",
        "",
    )
}

/// Build the packed ETA-guard fields from a render.farm_preflight RPC.
///
/// Malformed transport failures are reported in the error_code / error_message
/// fields so the caller can print its normal CLI error.
pub fn cli_preflight_fields(globals: &Globals, params_kv: &[(String, String)]) -> Vec<u8> {
    let mut tokens = Vec::new();
    let mut specials = Vec::new();
    for (key, value) in params_kv {
        if key.starts_with('_') {
            specials.push((key.clone(), value.clone()));
        } else {
            tokens.push(format!("--{key}"));
            tokens.push(value.clone());
        }
    }
    let Some(spec) = ba_spec::SpecRegistry::find_command("render.sequence") else {
        return cli_pack_preflight(
            0,
            0.0,
            0,
            "",
            "INTERNAL_ERROR",
            "render.sequence spec is unavailable",
        );
    };
    let mut params = match params::coerce_params(&spec, &tokens) {
        Ok(params) => params,
        Err(error) => {
            return cli_pack_preflight(0, 0.0, 0, "", error.code, &error.message);
        }
    };
    ba_spec::coerce_params(&mut params, &spec.params_schema);
    if let Some(obj) = params.as_object_mut() {
        for (key, value) in specials {
            let parsed = if key == "_cloud_target" {
                Value::String(value)
            } else {
                match value.trim().to_ascii_lowercase().as_str() {
                    "1" | "true" | "yes" | "on" => Value::Bool(true),
                    "0" | "false" | "no" | "off" => Value::Bool(false),
                    _ => Value::String(value),
                }
            };
            obj.insert(key, parsed);
        }
    }
    if let Err(error) = session::logical_dispatch(globals, "session.info", &json!({})) {
        return cli_pack_preflight(0, 0.0, 0, "", error.code, &error.message);
    }
    if let Err(error) =
        native::handoff_to_daemon_if_native(globals, "cloud farm preflight requires ba-daemon")
    {
        return cli_pack_preflight(0, 0.0, 0, "", error.code, &error.message);
    }
    let sess = match session::resolve_for_call(
        globals,
        session::Start::for_command("render.sequence", globals.no_start),
    ) {
        Ok(sess) => sess,
        Err(error) => {
            return cli_pack_preflight(0, 0.0, 0, "", error.code, &error.message);
        }
    };
    if let Err(error) = session::check_protocol(globals, &sess) {
        return cli_pack_preflight(0, 0.0, 0, "", error.code, &error.message);
    }
    let req = Request {
        id: None,
        cmd: "render.farm_preflight".to_owned(),
        params,
        token: sess.token.clone(),
        protocol: ba_protocol::PROTOCOL_VERSION,
        extensions: None,
    };
    let response =
        client::Client::connect(&sess.socket_path).and_then(|mut connection| connection.call(&req));
    match response {
        Ok(r) if r.ok => {
            let result = r.result.unwrap_or(Value::Null);
            let scene_bytes = result["estimated_scene_bytes"].as_u64().unwrap_or(0);
            let local_s = result["estimated_local_render_s"].as_f64().unwrap_or(0.0) as f32;
            let frame_count = result["frame_count"].as_u64().unwrap_or(0);
            let local_device = result["local_device"].as_str().unwrap_or("");
            cli_pack_preflight(
                scene_bytes,
                local_s,
                frame_count,
                local_device,
                "",
                "",
            )
        }
        Ok(r) => {
            let (code, message, hint, reason) = match r.error {
                Some(error) => {
                    let reason = error
                        .details
                        .as_ref()
                        .and_then(|details| details.get("reason"))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    (
                        cli_static_code(error.code.as_str()).to_owned(),
                        error.message,
                        error.fix_hint.unwrap_or_default(),
                        reason,
                    )
                }
                None => (
                    "INTERNAL_ERROR".to_owned(),
                    "render.farm_preflight failed".to_owned(),
                    String::new(),
                    String::new(),
                ),
            };
            cli_pack_preflight_full(0, 0.0, 0, "", &code, &message, &hint, &reason)
        }
        Err(error) => cli_pack_preflight(0, 0.0, 0, "", error.code, &error.message),
    }
}

/// Run the full cloud-aware ba run command path (same as run_cmd::run).
pub fn cli_remote_run_cmd(globals: &Globals, tokens: &[String]) -> i32 {
    let rc = with_signal_abort(|| run_cmd::run(globals, tokens));
    if cli_signal_aborted() && rc == 0 {
        let error = CliError::connection("remote run interrupted by signal");
        out::print_error(&error, globals.pretty);
        return error.exit;
    }
    rc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enrich_no_reply_distinguishes_live_and_dead_pid() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let globals = Globals {
            runtime_dir: Some(tmp.path().to_path_buf()),
            ..Globals::default()
        };
        let make_session = |pid: u32| session::Session {
            session_id: "s1".to_string(),
            socket_path: tmp.path().join("s1.sock"),
            token: None,
            pid: Some(pid),
            recovery: None,
        };

        let live_pid = std::process::id();
        let live_err = enrich_no_reply(
            CliError::connection("daemon closed the socket before responding"),
            &globals,
            &make_session(live_pid),
            Value::Null,
        );
        assert!(
            live_err
                .message
                .contains(&format!("daemon pid {live_pid} is still alive; closed connection before replying")),
            "unexpected live message: {}",
            live_err.message
        );
        assert!(
            !live_err.message.contains("exited before replying"),
            "live pid must not claim it exited: {}",
            live_err.message
        );

        let dead_err = enrich_no_reply(
            CliError::connection("daemon closed the socket before responding"),
            &globals,
            &make_session(0),
            Value::Null,
        );
        assert!(
            dead_err.message.contains("daemon pid 0 exited before replying"),
            "unexpected dead message: {}",
            dead_err.message
        );
    }
}
