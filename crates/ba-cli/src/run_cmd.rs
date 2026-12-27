//! Single-command transactional `ba run <program.blood|->` and `ba program.run` workflow.
//! Compiles Blood 0.0.23 programs into `<runtime>/blood-cache/` and executes them in-place
//! on `ba-daemon`'s warm `NativeEngine` via `BaHostApi`.

use crate::{blood_compile, client, error::CliError, native, output, session};
use anyhow::{Context, Result, bail, ensure};
use ba_cli::args::Globals;
use serde_json::{Map, Value, json};
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
    time::Instant,
};

pub(crate) struct Opts {
    pub(crate) script: String,
    pub(crate) blood: bool,
    pub(crate) inputs: Vec<PathBuf>,
    pub(crate) root: Option<PathBuf>,
    pub(crate) script_args: Vec<(String, String)>,
    pub(crate) render: Option<PathBuf>,
    pub(crate) preview: bool,
    pub(crate) preset: Option<String>,
    pub(crate) views: Option<String>,
    pub(crate) rulers: bool,
    pub(crate) at_frame: Option<u32>,
    pub(crate) targets: Vec<String>,
    pub(crate) steps: u32,
    pub(crate) columns: u32,
    pub(crate) size: Option<(u32, u32)>,
    pub(crate) spp: Option<u32>,
    pub(crate) device: String,
    pub(crate) device_explicit: bool,
    pub(crate) denoise: bool,
    pub(crate) out_glb: Option<PathBuf>,
    pub(crate) save_blend: Option<PathBuf>,
    pub(crate) frames: Option<u32>,
    pub(crate) frame_size: Option<(u32, u32)>,
    pub(crate) frame_spp: Option<u32>,
    pub(crate) out_dir: Option<PathBuf>,
    pub(crate) qa: bool,
    pub(crate) reset: bool,
}

impl Default for Opts {
    fn default() -> Self {
        Self {
            script: String::new(),
            blood: false,
            inputs: Vec::new(),
            root: None,
            script_args: Vec::new(),
            render: None,
            preview: false,
            preset: None,
            views: None,
            rulers: false,
            at_frame: None,
            targets: Vec::new(),
            steps: 12,
            columns: 0,
            size: None,
            spp: None,
            device: "CPU".into(),
            device_explicit: false,
            denoise: true,
            out_glb: None,
            save_blend: None,
            frames: None,
            frame_size: None,
            frame_spp: None,
            out_dir: None,
            qa: true,
            reset: false,
        }
    }
}

pub(crate) fn parse_size(s: &str) -> Result<(u32, u32)> {
    let (w, h) = s
        .split_once('x')
        .or_else(|| s.split_once('X'))
        .context("error[BA404]: --size expects WxH (e.g. 960x960)")?;
    let w: u32 = w.parse().context("error[BA404]: invalid width in --size")?;
    let h: u32 = h.parse().context("error[BA404]: invalid height in --size")?;
    ensure!(w > 0 && h > 0, "error[BA404]: --size must be positive");
    Ok((w, h))
}

pub(crate) fn parse_frame_arg(s: &str) -> Result<u32> {
    let digits = s.strip_prefix('f').or_else(|| s.strip_prefix('F')).unwrap_or(s);
    digits
        .parse::<u32>()
        .context("error[BA404]: --at/--frame expects a non-negative frame integer (e.g. 6 or f6)")
}

pub(crate) fn parse_preset(s: &str) -> Result<String> {
    let p = s.trim().to_ascii_lowercase();
    ensure!(
        matches!(p.as_str(), "workbench" | "wireframe"),
        "error[BA404]: --preset expects workbench or wireframe"
    );
    Ok(p)
}

impl Opts {
    pub(crate) fn is_fast_preset(&self) -> bool {
        matches!(self.preset.as_deref(), Some("workbench" | "wireframe"))
    }

    pub(crate) fn effective_device(&self) -> &str {
        if self.is_fast_preset() && !self.device_explicit {
            "AUTO"
        } else {
            &self.device
        }
    }

    fn device_needs_gpu_slot(&self) -> bool {
        let dev = self.effective_device();
        if dev == "CPU" {
            return false;
        }
        if self.is_fast_preset()
            && (!self.device_explicit || dev == "AUTO")
            && std::env::var("BAKU_GPU").as_deref() == Ok("0")
        {
            return false;
        }
        true
    }
}

pub(crate) use blood_compile::parse_script_kv;
use blood_compile::parse_trailing_script_args;

fn parse_opts(args: &[String]) -> Result<Opts> {
    let mut opts = Opts {
        script: String::new(),
        blood: false,
        inputs: Vec::new(),
        root: None,
        script_args: Vec::new(),
        render: None,
        preview: false,
        preset: None,
        views: None,
        rulers: false,
        at_frame: None,
        targets: Vec::new(),
        steps: 12,
        columns: 0,
        size: None,
        spp: None,
        device: "CPU".into(),
        device_explicit: false,
        denoise: true,
        out_glb: None,
        save_blend: None,
        frames: None,
        frame_size: None,
        frame_spp: None,
        out_dir: None,
        qa: true,
        reset: false,
    };
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |i: &mut usize, flag: &str| -> Result<String> {
            *i += 1;
            args.get(*i)
                .cloned()
                .with_context(|| format!("error[BA404]: {flag} expects a value"))
        };
        match a {
            "-h" | "--help" => bail!("{}", crate::shape_guide::lookup("run").unwrap_or_default()),
            "--blood" => opts.blood = true,
            "--rulers" => opts.rulers = true,
            "--at" | "--frame" => opts.at_frame = Some(parse_frame_arg(&next(&mut i, a)?)?),
            "--target" => opts.targets.push(next(&mut i, "--target")?),
            "--steps" => {
                let v = next(&mut i, "--steps")?;
                let n: u32 = v.parse().context("error[BA404]: --steps expects a positive integer")?;
                ensure!(n > 0, "error[BA404]: --steps must be positive");
                opts.steps = n;
            }
            "--columns" => {
                let v = next(&mut i, "--columns")?;
                let n: u32 = v.parse().context("error[BA404]: --columns expects a positive integer")?;
                ensure!(n > 0, "error[BA404]: --columns must be positive");
                opts.columns = n;
            }
            "--in" | "--open" => opts.inputs.push(PathBuf::from(next(&mut i, a)?)),
            "--root" => opts.root = Some(PathBuf::from(next(&mut i, "--root")?)),
            "--arg" | "--set" => {
                let kv = next(&mut i, a)?;
                opts.script_args.push(parse_script_kv(&kv)?);
            }
            "--" => {
                parse_trailing_script_args(&args[i + 1..], &mut opts.script_args)?;
                break;
            }
            "--render" | "--sheet" | "--still" => {
                opts.render = Some(PathBuf::from(next(&mut i, a)?))
            }
            "--preview" => opts.preview = true,
            "--preset" => opts.preset = Some(parse_preset(&next(&mut i, "--preset")?)?),
            other if other.starts_with("--preset=") => {
                opts.preset = Some(parse_preset(&other["--preset=".len()..])?);
            }
            "--views" => opts.views = Some(next(&mut i, "--views")?),
            "--size" => opts.size = Some(parse_size(&next(&mut i, "--size")?)?),
            "--spp" | "--samples" => {
                let v = next(&mut i, a)?;
                opts.spp = Some(v.parse().context("error[BA404]: --spp expects an integer")?);
            }
            "--device" => {
                let d = next(&mut i, "--device")?.to_ascii_uppercase();
                ensure!(
                    matches!(d.as_str(), "CPU" | "GPU" | "AUTO" | "OPTIX" | "METAL"),
                    "error[BA404]: --device expects CPU, GPU, AUTO, OPTIX, or METAL"
                );
                opts.device = d;
                opts.device_explicit = true;
            }
            "--denoise" => opts.denoise = true,
            "--no-denoise" => opts.denoise = false,
            "--out" => opts.out_glb = Some(PathBuf::from(next(&mut i, "--out")?)),
            "--save" => opts.save_blend = Some(PathBuf::from(next(&mut i, "--save")?)),
            "--frames" => {
                let v = next(&mut i, "--frames")?;
                opts.frames = Some(v.parse().context("error[BA404]: --frames expects an integer")?);
            }
            "--frame-size" => opts.frame_size = Some(parse_size(&next(&mut i, "--frame-size")?)?),
            "--frame-spp" => {
                let v = next(&mut i, "--frame-spp")?;
                opts.frame_spp =
                    Some(v.parse().context("error[BA404]: --frame-spp expects an integer")?);
            }
            "--out-dir" => opts.out_dir = Some(PathBuf::from(next(&mut i, "--out-dir")?)),
            "--no-qa" => opts.qa = false,
            "--reset" => opts.reset = true,
            "--qa" | "--strict" | "--json" => {}
            other if other != "-" && other.starts_with('-') => {
                bail!(
                    "error[BA404]: unknown flag '{other}' for `ba run`\n  help: run `ba guide run` for valid flags"
                );
            }
            pos => {
                ensure!(
                    opts.script.is_empty(),
                    "error[BA404]: unexpected extra argument '{pos}'"
                );
                opts.script = pos.to_owned();
            }
        }
        i += 1;
    }
    ensure!(
        !opts.script.is_empty() || !opts.inputs.is_empty(),
        "error[BA404]: missing script path (or `-` for stdin / `--in file.blend`)\n  fix:  ba run scene.blood --render hero.png"
    );
    Ok(opts)
}

fn abs_path(cwd: &Path, p: &Path) -> PathBuf {
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        cwd.join(p)
    }
}

use client::daemon_exchange;

const EPHEMERAL_IDLE_SHUTDOWN_SECS: u64 = 60;

static EPHEMERAL_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// RAII guard that owns an ephemeral `ba-daemon` session created for a plain
/// `ba run` / `ba program.run` invocation (no `--session` / `--socket` / `--daemon`).
///
/// On drop (both success and error paths), cleanly stops the daemon via
/// `session.shutdown` (with SIGTERM/SIGKILL fallback if wedged) and removes its
/// socket, record, and lock files so zero daemons or stale sockets leak.
struct EphemeralDaemonGuard {
    paths: session::Paths,
    session_name: String,
}

impl EphemeralDaemonGuard {
    fn prepare(globals: &Globals) -> (Globals, Self) {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.subsec_nanos());
        let seq = EPHEMERAL_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let session_name = format!("run-{}-{nanos:x}-{seq}", std::process::id());
        let mut scoped = globals.clone();
        scoped.session = Some(session_name.clone());
        scoped.idle_shutdown_secs = Some(
            globals
                .idle_shutdown_secs
                .unwrap_or(EPHEMERAL_IDLE_SHUTDOWN_SECS),
        );
        scoped.no_start = false;
        let paths = session::Paths::from_globals(&scoped);
        (scoped, Self { paths, session_name })
    }
}

impl Drop for EphemeralDaemonGuard {
    fn drop(&mut self) {
        let mgr = self.paths.manager();
        let life_lock = mgr.life_lock_path(&self.session_name).ok();
        let exited = match mgr.stop_with(&self.session_name, true) {
            Ok(outcome) if !outcome.was_running || outcome.stopped => true,
            _ => life_lock
                .as_deref()
                .is_some_and(|p| !ba_supervisor::probe(p).is_alive()),
        };
        if !exited {
            return;
        }
        let _ = session::tombstone(&self.paths, &self.session_name);
        if let Some(p) = life_lock {
            let _ = fs::remove_file(p);
        }
        if let Ok(p) = mgr.lock_path(&self.session_name) {
            let _ = fs::remove_file(p);
        }
        let sock = ba_supervisor::socket_path_for(&self.paths.runtime_root(), &self.session_name);
        let _ = fs::remove_file(sock);
    }
}

fn source_needs_gpu(device: &str, source: &str) -> bool {
    device != "CPU"
        || source.contains(".blood_jet(")
        || source.contains(".jet(")
        || source.contains(".blood_rain(")
        || source.contains(".rain(")
        || source.contains(".vdb_smoke(")
        || source.contains(".cloth(")
        || source.contains(".soft_body(")
        || source.contains(".hair(")
        || source.contains(".hair_groom(")
        || source.contains(".hair_groom_ex(")
        || source.contains(".hair_settle(")
        || source.contains(".hair_settle_ex(")
        || source.contains(".fur_children(")
        || source.contains(".rigid(")
}

fn exec_blood(globals: &Globals, opts: Opts) -> std::result::Result<Value, CliError> {
    let t_all = Instant::now();
    let cwd = std::env::current_dir().map_err(|e| CliError::internal(e.to_string()))?;

    let mut req_params = Map::new();
    let (source_for_gpu_hint, display_name, entry_for_modules) = if opts.script.is_empty() {
        let code = "use baku\npub fn run(s: baku.Scene) {\n    let _ = s\n}\n".to_owned();
        req_params.insert("code".into(), json!(code));
        (code, "<inline>".to_owned(), None)
    } else if opts.script == "-" {
        let mut buf = String::new();
        std::io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| CliError::validation(format!("cannot read stdin: {e}")))?;
        req_params.insert("code".into(), json!(buf));
        (buf, "<stdin>".to_owned(), None)
    } else {
        let raw_path = abs_path(&cwd, Path::new(&opts.script));
        let is_dir = raw_path.is_dir();
        let entry = if is_dir {
            raw_path.join("main.blood")
        } else {
            raw_path.clone()
        };
        let text = fs::read_to_string(&entry).map_err(|e| {
            CliError::not_found(format!(
                "cannot read Blood script '{}': {e}",
                entry.display()
            ))
        })?;
        let display = entry.display().to_string();
        req_params.insert("path".into(), json!(raw_path));
        (text, display, Some((entry, is_dir)))
    };

    // When spawning an ephemeral daemon (which inherits this process's extension
    // environment), fail fast on uninstalled `use <ext>;` imports before starting
    // a daemon or acquiring a GPU slot.
    let use_existing_daemon =
        globals.has_explicit_session() || globals.socket.is_some() || globals.daemon;
    if !use_existing_daemon {
        let work_cwd = opts
            .root
            .as_deref()
            .map(|r| abs_path(&cwd, r))
            .unwrap_or_else(|| cwd.clone());
        let modules = match &entry_for_modules {
            Some((entry, is_dir)) => {
                blood_compile::collect_local_modules(entry, *is_dir).unwrap_or_default()
            }
            None => Vec::new(),
        };
        if let Some(ce) = blood_compile::check_missing_extension_imports_in(
            &source_for_gpu_hint,
            &display_name,
            &modules,
            Some(&work_cwd),
        ) {
            return Err(CliError::new("BLOOD_COMPILE_ERROR", ce.diagnostics).with_hint(ce.fix_hint));
        }
    }

    let needs_gpu = opts.device_needs_gpu_slot() || source_needs_gpu("CPU", &source_for_gpu_hint);
    exec_blood_inner(globals, &cwd, opts, req_params, None, None, None, needs_gpu, t_all)
}

/// Source to retry on an ephemeral `ba-daemon` when a pre-compiled direct plugin
/// is rejected with `BA_HOTLOAD_OTHER_BUILD` (for example, `BAKU_DAEMON_BIN`
/// points to a static Rust `ba-daemon`).
pub(crate) enum FallbackSource {
    Path(PathBuf),
    Code(String),
}

fn is_hotload_other_build(err: &CliError) -> bool {
    err.details.as_ref().is_some_and(|d| {
        d.get("status").and_then(Value::as_i64) == Some(100)
            && d.get("entry_invoked").and_then(Value::as_bool) == Some(false)
    })
}

fn is_untrusted_plugin_root(err: &CliError) -> bool {
    err.code == "VALIDATION_ERROR"
        && (err
            .message
            .contains("PERMISSION_DENIED: program.run refuses plugin")
            || err.message.contains("trusted cache directory"))
}

fn apply_fallback_source(params: &mut Map<String, Value>, cwd: &Path, fb: &FallbackSource) {
    params.remove("plugin");
    match fb {
        FallbackSource::Path(p) => {
            params.insert("path".into(), json!(abs_path(cwd, p)));
        }
        FallbackSource::Code(c) => {
            params.insert("code".into(), json!(c));
        }
    }
}

fn exchange_program_run_with_fallback(
    scoped_globals: &Globals,
    cwd: &Path,
    mut req_params: Map<String, Value>,
    allow_fallback: bool,
    fallback: Option<&FallbackSource>,
    expected_abi_tag: Option<u64>,
) -> std::result::Result<(Value, bool), CliError> {
    if allow_fallback && let Some(fb) = fallback {
        use crate::host_bridge::{DirectHostProbe, cli_probe_direct_host};
        let needs_source_fallback = match cli_probe_direct_host(scoped_globals) {
            DirectHostProbe::Legacy => true,
            DirectHostProbe::Direct(tag) => {
                expected_abi_tag.is_some_and(|exp| exp != 0 && tag != exp)
            }
            DirectHostProbe::Unavailable | DirectHostProbe::AuthError(_) => false,
        };
        if needs_source_fallback {
            apply_fallback_source(&mut req_params, cwd, fb);
            let res = daemon_exchange(scoped_globals, "program.run", Value::Object(req_params))?;
            return Ok((res, true));
        }
    }
    let allow_socket_fallback = scoped_globals.socket.is_some() && fallback.is_some();
    let retry_params = if (allow_fallback || allow_socket_fallback) && fallback.is_some() {
        Some(req_params.clone())
    } else {
        None
    };
    match daemon_exchange(scoped_globals, "program.run", Value::Object(req_params)) {
        Ok(res) => Ok((res, false)),
        Err(err) => {
            let should_retry = (allow_fallback && is_hotload_other_build(&err))
                || (allow_socket_fallback && is_untrusted_plugin_root(&err));
            if should_retry && let (Some(mut retry), Some(fb)) = (retry_params, fallback) {
                apply_fallback_source(&mut retry, cwd, fb);
                let res = daemon_exchange(scoped_globals, "program.run", Value::Object(retry))?;
                Ok((res, true))
            } else {
                Err(err)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_compiled_blood(
    globals: &Globals,
    cwd: &Path,
    opts: Opts,
    compiled: blood_compile::CompiledBlood,
    fallback: Option<&FallbackSource>,
    expected_abi_tag: Option<u64>,
    source_needs_gpu: bool,
    t_all: Instant,
) -> std::result::Result<Value, CliError> {
    let mut req_params = Map::new();
    req_params.insert("plugin".into(), json!(compiled.plugin_path));
    let needs_gpu = opts.device_needs_gpu_slot() || source_needs_gpu;
    exec_blood_inner(
        globals,
        cwd,
        opts,
        req_params,
        Some(&compiled),
        fallback,
        expected_abi_tag,
        needs_gpu,
        t_all,
    )
}

#[allow(clippy::too_many_arguments)]
fn exec_blood_inner(
    globals: &Globals,
    cwd: &Path,
    opts: Opts,
    mut req_params: Map<String, Value>,
    precompiled: Option<&blood_compile::CompiledBlood>,
    fallback: Option<&FallbackSource>,
    expected_abi_tag: Option<u64>,
    needs_gpu: bool,
    t_all: Instant,
) -> std::result::Result<Value, CliError> {
    let cwd = cwd.to_path_buf();
    let work_cwd = opts
        .root
        .as_deref()
        .map(|r| abs_path(&cwd, r))
        .unwrap_or_else(|| cwd.clone());
    let abs_inputs: Vec<String> = opts
        .inputs
        .iter()
        .map(|inp| abs_path(&cwd, inp).display().to_string())
        .collect();

    let spp = opts.spp.unwrap_or(if opts.preview { 8 } else { 32 });
    let (w, h) = opts
        .size
        .unwrap_or(if opts.preview { (400, 400) } else { (960, 960) });
    let abs_render = opts.render.as_deref().map(|p| abs_path(&cwd, p));
    let abs_out_dir = opts.out_dir.as_deref().map(|p| abs_path(&cwd, p));
    let abs_glb = opts.out_glb.as_deref().map(|p| abs_path(&cwd, p));
    let abs_blend = opts.save_blend.as_deref().map(|p| abs_path(&cwd, p));

    let mut post_render = Map::new();
    if opts.views.is_some() || abs_render.is_some() || opts.frames.is_some() {
        post_render.insert("device".into(), json!(opts.effective_device()));
        if let Some(ref render_preset) = opts.preset {
            post_render.insert("preset".into(), json!(render_preset));
        }
        if let Some(ref preset) = opts.views {
            let (tw, th) = opts
                .size
                .unwrap_or(if opts.preview { (320, 320) } else { (480, 480) });
            let out_sheet = abs_render
                .clone()
                .unwrap_or_else(|| cwd.join("contact_sheet.png"));
            let mut vmap = Map::new();
            vmap.insert("preset".into(), json!(preset));
            vmap.insert("path".into(), json!(out_sheet));
            vmap.insert("width".into(), json!(tw));
            vmap.insert("height".into(), json!(th));
            vmap.insert("samples".into(), json!(spp));
            vmap.insert("columns".into(), json!(opts.columns));
            vmap.insert("rulers".into(), json!(opts.rulers));
            vmap.insert("steps".into(), json!(opts.steps));
            vmap.insert("targets".into(), json!(opts.targets));
            if let Some(f) = opts.at_frame {
                vmap.insert("frame".into(), json!(f));
            }
            post_render.insert("views".into(), Value::Object(vmap));
        } else if let Some(ref still_path) = abs_render {
            let mut smap = Map::new();
            smap.insert("path".into(), json!(still_path));
            smap.insert("width".into(), json!(w));
            smap.insert("height".into(), json!(h));
            smap.insert("samples".into(), json!(spp));
            if let Some(f) = opts.at_frame {
                smap.insert("frame".into(), json!(f));
            }
            post_render.insert("still".into(), Value::Object(smap));
        }
        if let Some(frames) = opts.frames {
            let (fw, fh) = opts.frame_size.unwrap_or((w, h));
            let fspp = opts.frame_spp.unwrap_or(spp);
            let out_dir = abs_out_dir.unwrap_or_else(|| cwd.join("frames"));
            post_render.insert(
                "sequence".into(),
                json!({
                    "out_dir": out_dir,
                    "frames": frames,
                    "width": fw,
                    "height": fh,
                    "samples": fspp,
                }),
            );
        }
    }

    req_params.insert("cwd".into(), json!(work_cwd));
    req_params.insert("denoise".into(), json!(opts.denoise));
    req_params.insert("include_qa".into(), json!(opts.qa));
    if !abs_inputs.is_empty() {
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
    if !post_render.is_empty() {
        req_params.insert("post_render".into(), Value::Object(post_render));
    }

    let use_existing_daemon =
        globals.has_explicit_session() || globals.socket.is_some() || globals.daemon;
    let round2 = |v: f64| (v * 100.0).round() / 100.0;

    // Always execute Blood plugins inside `ba-daemon` (never in-process inside `bin/ba`,
    // which intentionally lacks `disable-library-validation` on notarized macOS builds).
    let (scoped_globals, _ephemeral_guard, _gpu_guard) = if use_existing_daemon {
        if globals.socket.is_none() {
            let session_name = globals.session_name();
            native::handoff_core_session_to_daemon(
                globals,
                &session_name,
                "Blood hot-load requires warm ba-daemon",
            )?;
        }
        (globals.clone(), None, None)
    } else {
        let slot_already_held =
            std::env::var_os("BA_GPU_SLOT_HELD").is_some_and(|s| !s.is_empty());
        let gpu_guard = if needs_gpu && !slot_already_held {
            crate::gpu_cmd::acquire(globals, "ba-run-blood")?
        } else {
            None
        };
        let (scoped, guard) = EphemeralDaemonGuard::prepare(globals);
        (scoped, Some(guard), gpu_guard)
    };

    let session_name = scoped_globals.session_name();
    if opts.reset && use_existing_daemon {
        daemon_exchange(&scoped_globals, "session.reset", json!({}))?;
    }
    let (mut daemon_res, used_fallback) = exchange_program_run_with_fallback(
        &scoped_globals,
        &cwd,
        req_params,
        !use_existing_daemon,
        fallback,
        expected_abi_tag,
    )?;
    let t_export = Instant::now();
    if let Some(ref glb) = abs_glb {
        daemon_exchange(&scoped_globals, "export.glb", json!({ "path": glb }))?;
        let bytes = fs::metadata(glb).map(|m| m.len()).unwrap_or(0);
        daemon_res["artifacts"]["glb"] = json!({ "path": glb, "bytes": bytes });
    }
    if let Some(ref blend) = abs_blend {
        daemon_exchange(&scoped_globals, "session.save", json!({ "path": blend }))?;
        let bytes = fs::metadata(blend).map(|m| m.len()).unwrap_or(0);
        daemon_res["artifacts"]["blend"] = json!({ "path": blend, "bytes": bytes });
    }
    let export_ms = round2(t_export.elapsed().as_secs_f64() * 1000.0);
    let (cache_hit, artifact_hash, plugin, compile_ms) =
        if let Some(c) = precompiled.filter(|_| !used_fallback) {
        (
            c.cache_hit,
            json!(c.artifact_hash),
            json!(c.plugin_path),
            c.compile_ms,
        )
    } else {
        (
            daemon_res["cache_hit"].as_bool().unwrap_or(false),
            daemon_res
                .get("artifact_hash")
                .cloned()
                .unwrap_or_else(|| json!("")),
            daemon_res
                .get("plugin")
                .cloned()
                .unwrap_or_else(|| json!("")),
            daemon_res["compile_ms"].as_f64().unwrap_or(0.0),
        )
    };
    let dlopen_exec_ms = daemon_res["dlopen_exec_ms"].as_f64().unwrap_or(0.0);
    let sync_ms = daemon_res["sync_ms"].as_f64().unwrap_or(0.0);
    let flush_ms = daemon_res["flush_ms"].as_f64().unwrap_or(sync_ms);
    let render_ms = daemon_res["render_ms"].as_f64().unwrap_or(0.0);
    let mut env = json!({
        "ok": true,
        "schema": "baku.run/1",
        "engine": "ba-daemon",
        "backend": daemon_res.get("backend").cloned().unwrap_or(json!("direct-engine")),
        "language": "blood",
        "session": session_name,
        "libbaku_loaded": false,
        "flush_ms": flush_ms,
        "blood": {
            "cache_hit": cache_hit,
            "artifact_hash": artifact_hash,
            "plugin": plugin,
            "compile_ms": compile_ms,
            "dlopen_exec_ms": dlopen_exec_ms,
            "sync_ms": sync_ms,
            "worker_pid": daemon_res["worker_pid"],
        },
        "elapsed_ms": {
            "compile": compile_ms,
            "script": dlopen_exec_ms,
            "sync": sync_ms,
            "render": render_ms,
            "export": export_ms,
            "total": round2(t_all.elapsed().as_secs_f64() * 1000.0),
        },
        "artifacts": daemon_res["artifacts"],
    });
    if let Some(worker_render_ms) = daemon_res
        .get("worker_render_ms")
        .filter(|value| !value.is_null())
        .cloned()
    {
        env["worker_render_ms"] = worker_render_ms;
    }
    if opts.qa && !daemon_res["qa"].is_null() {
        env["qa"] = daemon_res["qa"].take();
    }
    if let Some(previews) = daemon_res
        .get("previews")
        .and_then(Value::as_array)
        .filter(|previews| !previews.is_empty())
        .cloned()
    {
        env["previews"] = Value::Array(previews);
    }
    if let Some(stdout) = daemon_res
        .get("stdout")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        env["stdout"] = json!(stdout);
    }
    Ok(env)
}

pub(crate) fn exec_program_run_command(globals: &Globals, params: &Value) -> i32 {
    let cwd = match std::env::current_dir() {
        Ok(d) => d,
        Err(e) => {
            let err = CliError::internal(e.to_string());
            output::print_error(&err, globals.pretty);
            return err.exit;
        }
    };
    let Some(map) = params.as_object() else {
        let err = CliError::validation("program.run parameters must be a JSON object");
        output::print_error(&err, globals.pretty);
        return err.exit;
    };
    let has_plugin = map.get("plugin").and_then(Value::as_str).is_some_and(|s| !s.is_empty());
    let has_code = map.get("code").and_then(Value::as_str).is_some_and(|s| !s.is_empty());
    let has_path = map.get("path").and_then(Value::as_str).is_some_and(|s| !s.is_empty());
    if has_plugin && (has_code || has_path) {
        let err = CliError::validation("program.run accepts either plugin or code/path, not both");
        output::print_error(&err, globals.pretty);
        return err.exit;
    }
    if has_code && has_path {
        let err = CliError::validation("program.run accepts either code or path, not both");
        output::print_error(&err, globals.pretty);
        return err.exit;
    }
    if !has_plugin && !has_code && !has_path {
        let err = CliError::validation("program.run requires one of code, path or plugin");
        output::print_error(&err, globals.pretty);
        return err.exit;
    }

    let mut req_params = Map::new();
    if has_plugin {
        req_params.insert("plugin".into(), map["plugin"].clone());
    } else if has_code {
        req_params.insert("code".into(), map["code"].clone());
    } else {
        let raw_path = map["path"].as_str().unwrap();
        req_params.insert("path".into(), json!(abs_path(&cwd, Path::new(raw_path))));
    }
    exec_program_run_inner(globals, &cwd, map, req_params, None, None, None)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_program_run_with_plugin(
    globals: &Globals,
    cwd: &Path,
    map: &Map<String, Value>,
    plugin: Value,
    has_plugin: bool,
    compile_ms: f64,
    cache_hit: bool,
    fallback: Option<&FallbackSource>,
    expected_abi_tag: Option<u64>,
) -> i32 {
    let mut req_params = Map::new();
    req_params.insert("plugin".into(), plugin);
    let override_meta = (!has_plugin).then_some((compile_ms, cache_hit));
    let map_fallback = if !has_plugin && fallback.is_none() {
        if let Some(p) = map
            .get("path")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            Some(FallbackSource::Path(PathBuf::from(p)))
        } else {
            map.get("code")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(|c| FallbackSource::Code(c.to_owned()))
        }
    } else {
        None
    };
    let effective_fallback = if has_plugin {
        None
    } else {
        fallback.or(map_fallback.as_ref())
    };
    exec_program_run_inner(
        globals,
        cwd,
        map,
        req_params,
        override_meta,
        effective_fallback,
        if has_plugin { None } else { expected_abi_tag },
    )
}

fn exec_program_run_inner(
    globals: &Globals,
    cwd: &Path,
    map: &Map<String, Value>,
    mut req_params: Map<String, Value>,
    override_meta: Option<(f64, bool)>,
    fallback: Option<&FallbackSource>,
    expected_abi_tag: Option<u64>,
) -> i32 {
    let cwd = cwd.to_path_buf();

    let work_cwd = map
        .get("cwd")
        .or_else(|| map.get("root"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(|s| abs_path(&cwd, Path::new(s)))
        .unwrap_or_else(|| cwd.clone());
    req_params.insert("cwd".into(), json!(work_cwd));
    if let Some(denoise) = map.get("denoise") {
        req_params.insert("denoise".into(), denoise.clone());
    }
    if let Some(include_qa) = map.get("include_qa") {
        req_params.insert("include_qa".into(), include_qa.clone());
    }
    if let Some(args) = map.get("args") {
        req_params.insert("args".into(), args.clone());
    }
    if let Some(inputs) = map.get("inputs").and_then(Value::as_array) {
        let abs_inputs: Vec<String> = inputs
            .iter()
            .filter_map(Value::as_str)
            .map(|s| abs_path(&cwd, Path::new(s)).display().to_string())
            .collect();
        if !abs_inputs.is_empty() {
            req_params.insert("inputs".into(), json!(abs_inputs));
        }
    }
    if let Some(args) = map.get("args") {
        req_params.insert("args".into(), args.clone());
    }
    if let Some(post_render) = map.get("post_render") {
        req_params.insert("post_render".into(), post_render.clone());
    } else if map.get("render").is_some() || map.get("views").is_some() {
        let mut post_render = Map::new();
        let device = map.get("device").and_then(Value::as_str).unwrap_or("CPU");
        post_render.insert("device".into(), json!(device));
        let spp = map.get("spp").and_then(Value::as_u64).unwrap_or(32) as u32;
        let (w, h) = match map.get("size").and_then(Value::as_str) {
            Some(sz) => match parse_size(sz) {
                Ok(wh) => wh,
                Err(e) => {
                    let err = CliError::validation(format!("{e:#}"));
                    output::print_error(&err, globals.pretty);
                    return err.exit;
                }
            },
            None => (960, 960),
        };
        if let Some(preset) = map.get("views").and_then(Value::as_str) {
            let out_sheet = map
                .get("render")
                .and_then(Value::as_str)
                .map(|p| abs_path(&cwd, Path::new(p)))
                .unwrap_or_else(|| cwd.join("contact_sheet.png"));
            post_render.insert(
                "views".into(),
                json!({
                    "preset": preset,
                    "path": out_sheet,
                    "width": w,
                    "height": h,
                    "samples": spp,
                }),
            );
        } else if let Some(still) = map.get("render").and_then(Value::as_str) {
            post_render.insert(
                "still".into(),
                json!({
                    "path": abs_path(&cwd, Path::new(still)),
                    "width": w,
                    "height": h,
                    "samples": spp,
                }),
            );
        }
        req_params.insert("post_render".into(), Value::Object(post_render));
    }

    let use_existing_daemon =
        globals.has_explicit_session() || globals.socket.is_some() || globals.daemon;
    let (scoped_globals, _ephemeral_guard) = if use_existing_daemon {
        (globals.clone(), None)
    } else {
        let (scoped, guard) = EphemeralDaemonGuard::prepare(globals);
        (scoped, Some(guard))
    };

    match exchange_program_run_with_fallback(
        &scoped_globals,
        &cwd,
        req_params,
        !use_existing_daemon,
        fallback,
        expected_abi_tag,
    ) {
        Ok((mut res, used_fallback)) => {
            if !used_fallback && let Some((compile_ms, cache_hit)) = override_meta {
                res["compile_ms"] = json!(compile_ms);
                res["cache_hit"] = json!(cache_hit);
            }
            output::print_json(&res, globals.pretty);
            0
        }
        Err(e) => {
            output::print_error(&e, globals.pretty);
            e.exit
        }
    }
}

pub fn run(globals: &Globals, args: &[String]) -> i32 {
    let opts = match parse_opts(args) {
        Ok(o) => o,
        Err(err) => {
            let msg = format!("{err:#}");
            if msg.starts_with("ba run") {
                output::print_text(&msg);
                return 0;
            }
            let e = CliError::new("SHAPE_ERROR", msg);
            output::print_error(&e, globals.pretty);
            return e.exit;
        }
    };

    match exec_blood(globals, opts) {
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
