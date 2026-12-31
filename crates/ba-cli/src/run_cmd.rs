//! Single-command transactional `ba run <program.blood|->` and `ba program.run` workflow.
//! Compiles Blood 0.0.26 programs into `<runtime>/blood-cache/` and executes them in-place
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
    pub(crate) frame_list: Vec<i32>,
    pub(crate) frame_start: Option<i32>,
    pub(crate) frame_end: Option<i32>,
    pub(crate) width: Option<u32>,
    pub(crate) height: Option<u32>,
    pub(crate) file_format: Option<String>,
    pub(crate) film_transparent: Option<bool>,
    pub(crate) frame_size: Option<(u32, u32)>,
    pub(crate) frame_spp: Option<u32>,
    pub(crate) out_dir: Option<PathBuf>,
    pub(crate) worker: Option<String>,
    pub(crate) remote_run: bool,
    pub(crate) pull_scene: Option<PathBuf>,
    pub(crate) ext_sources: Vec<String>,
    pub(crate) bake_actors: bool,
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
            frame_list: Vec::new(),
            frame_start: None,
            frame_end: None,
            width: None,
            height: None,
            file_format: None,
            film_transparent: None,
            frame_size: None,
            frame_spp: None,
            out_dir: None,
            worker: None,
            remote_run: false,
            pull_scene: None,
            ext_sources: Vec::new(),
            bake_actors: false,
            qa: true,
            reset: false,
        }
    }
}

/// Every flag `ba run` takes, as listed to a caller who used another one.
const RUN_FLAGS: &str = "--render, --preview, --preset, --views, --size, --spp, --device, --denoise, --no-denoise, --at, --target, --steps, --columns, --rulers, --frames, --frame-size, --frame-spp, --out-dir, --out, --save, --in, --root, --arg, --reset";

pub(crate) fn parse_size(s: &str) -> Result<(u32, u32)> {
    s.split_once(['x', 'X'])
        .and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)))
        .filter(|&(w, h): &(u32, u32)| w > 0 && h > 0)
        .with_context(|| format!("the render size is '{s}' | fix: pass width x height in pixels, such as 960x540"))
}

/// The whole number given to `flag`.
pub(crate) fn whole<T: std::str::FromStr>(flag: &str, raw: &str) -> Result<T> {
    let raw = raw.trim();
    raw.parse()
        .ok()
        .with_context(|| format!("{flag} is '{raw}' | fix: pass a whole number, such as {flag} 24"))
}

/// The whole number above 0 given to `flag`.
pub(crate) fn positive(flag: &str, raw: &str) -> Result<u32> {
    let raw = raw.trim();
    raw.parse()
        .ok()
        .filter(|&n| n > 0)
        .with_context(|| format!("{flag} is '{raw}' | fix: pass a whole number above 0, such as {flag} 12"))
}

pub(crate) fn parse_frame_arg(s: &str) -> Result<u32> {
    let digits = s.strip_prefix('f').or_else(|| s.strip_prefix('F')).unwrap_or(s);
    digits
        .parse::<u32>()
        .ok()
        .with_context(|| format!("--at is '{s}' | fix: pass a frame number of 0 or more, such as --at 6"))
}

pub(crate) fn parse_device(s: &str) -> Result<String> {
    let d = s.trim().to_ascii_uppercase();
    ensure!(
        matches!(d.as_str(), "CPU" | "GPU" | "AUTO" | "OPTIX" | "METAL"),
        "--device is '{s}' | fix: pass CPU, GPU, AUTO, OPTIX or METAL"
    );
    Ok(d)
}

pub(crate) fn parse_preset(s: &str) -> Result<String> {
    let p = s.trim().to_ascii_lowercase();
    ensure!(
        matches!(p.as_str(), "workbench" | "wireframe"),
        "--preset is '{s}' | fix: pass workbench or wireframe"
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
        frame_list: Vec::new(),
        frame_start: None,
        frame_end: None,
        width: None,
        height: None,
        file_format: None,
        film_transparent: None,
        frame_size: None,
        frame_spp: None,
        out_dir: None,
        worker: None,
        remote_run: false,
        pull_scene: None,
        ext_sources: Vec::new(),
        bake_actors: false,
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
                .with_context(|| format!("{flag} has no value | fix: write the value after it, or leave {flag} out"))
        };
        match a {
            "-h" | "--help" => bail!("{}", crate::shape_guide::lookup("run").unwrap_or_default()),
            "--blood" => opts.blood = true,
            "--rulers" => opts.rulers = true,
            "--at" | "--frame" => opts.at_frame = Some(parse_frame_arg(&next(&mut i, a)?)?),
            "--target" => opts.targets.push(next(&mut i, "--target")?),
            "--steps" => {
                let v = next(&mut i, "--steps")?;
                opts.steps = positive("--steps", &v)?;
            }
            "--columns" => {
                let v = next(&mut i, "--columns")?;
                opts.columns = positive("--columns", &v)?;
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
                opts.spp = Some(whole("--spp", &v)?);
            }
            "--device" => {
                opts.device = parse_device(&next(&mut i, "--device")?)?;
                opts.device_explicit = true;
            }
            "--denoise" => opts.denoise = true,
            "--no-denoise" => opts.denoise = false,
            "--out" => opts.out_glb = Some(PathBuf::from(next(&mut i, "--out")?)),
            "--save" => opts.save_blend = Some(PathBuf::from(next(&mut i, "--save")?)),
            "--frames" => {
                let v = next(&mut i, "--frames")?;
                #[cfg(feature = "farm")]
                parse_frames_spec(&v, &mut opts)?;
                #[cfg(not(feature = "farm"))]
                {
                    opts.frames = Some(whole("--frames", &v)?);
                }
            }
            other if other.starts_with("--frames=") => {
                let v = &other["--frames=".len()..];
                #[cfg(feature = "farm")]
                parse_frames_spec(v, &mut opts)?;
                #[cfg(not(feature = "farm"))]
                {
                    opts.frames = Some(whole("--frames", &v)?);
                }
            }
            "--frame_start" | "--frame-start" => {
                let v = next(&mut i, a)?;
                opts.frame_start = Some(whole("--frame_start", &v)?);
            }
            other if other.starts_with("--frame_start=") || other.starts_with("--frame-start=") => {
                let v = other.split_once('=').unwrap().1;
                opts.frame_start = Some(whole("--frame_start", v)?);
            }
            "--frame_end" | "--frame-end" => {
                let v = next(&mut i, a)?;
                opts.frame_end = Some(whole("--frame_end", &v)?);
            }
            other if other.starts_with("--frame_end=") || other.starts_with("--frame-end=") => {
                let v = other.split_once('=').unwrap().1;
                opts.frame_end = Some(whole("--frame_end", v)?);
            }
            "--width" => {
                let v = next(&mut i, a)?;
                opts.width = Some(positive("--width", &v)?);
            }
            other if other.starts_with("--width=") => {
                opts.width = Some(positive("--width", &other["--width=".len()..])?);
            }
            "--height" => {
                let v = next(&mut i, a)?;
                opts.height = Some(positive("--height", &v)?);
            }
            other if other.starts_with("--height=") => {
                opts.height = Some(positive("--height", &other["--height=".len()..])?);
            }
            "--file_format" | "--file-format" => {
                opts.file_format = Some(next(&mut i, a)?.to_ascii_uppercase());
            }
            other if other.starts_with("--file_format=") || other.starts_with("--file-format=") => {
                opts.file_format = Some(other.split_once('=').unwrap().1.to_ascii_uppercase());
            }
            "--film_transparent" | "--film-transparent" => {
                if let Some(peek) = args.get(i + 1)
                    && matches!(peek.to_ascii_lowercase().as_str(), "true" | "false" | "1" | "0" | "yes" | "no" | "on" | "off")
                {
                    i += 1;
                    opts.film_transparent = Some(matches!(peek.to_ascii_lowercase().as_str(), "true" | "1" | "yes" | "on"));
                } else {
                    opts.film_transparent = Some(true);
                }
            }
            other if other.starts_with("--film_transparent=") || other.starts_with("--film-transparent=") => {
                let v = other.split_once('=').unwrap().1;
                #[cfg(feature = "farm")]
                {
                    opts.film_transparent = Some(parse_bool_flag(v, "--film_transparent")?);
                }
                #[cfg(not(feature = "farm"))]
                {
                    opts.film_transparent = Some(matches!(v.to_ascii_lowercase().as_str(), "true" | "1" | "yes" | "on"));
                }
            }
            "--frame-size" => opts.frame_size = Some(parse_size(&next(&mut i, "--frame-size")?)?),
            "--frame-spp" => {
                let v = next(&mut i, "--frame-spp")?;
                opts.frame_spp =
                    Some(whole("--frame-spp", &v)?);
            }
            "--out-dir" | "--out_dir" => opts.out_dir = Some(PathBuf::from(next(&mut i, a)?)),
            other if other.starts_with("--out-dir=") || other.starts_with("--out_dir=") => {
                opts.out_dir = Some(PathBuf::from(other.split_once('=').unwrap().1));
            }
            "--worker" => opts.worker = Some(next(&mut i, a)?),
            other if other.starts_with("--worker=") => {
                opts.worker = Some(other["--worker=".len()..].to_owned());
            }
            "--remote-run" => opts.remote_run = true,
            "--pull-scene" => opts.pull_scene = Some(PathBuf::from(next(&mut i, a)?)),
            other if other.starts_with("--pull-scene=") => {
                opts.pull_scene = Some(PathBuf::from(&other["--pull-scene=".len()..]));
            }
            "--ext-source" => opts.ext_sources.push(next(&mut i, a)?),
            other if other.starts_with("--ext-source=") => {
                opts.ext_sources.push(other["--ext-source=".len()..].to_owned());
            }
            "--bake-actors" => opts.bake_actors = true,
            "--no-qa" => opts.qa = false,
            "--reset" => opts.reset = true,
            "--qa" | "--strict" | "--json" => {}
            other if other != "-" && other.starts_with('-') => {
                bail!(
                    "`ba run` has no flag '{other}' | fix: use one of {RUN_FLAGS}"
                );
            }
            pos => {
                ensure!(
                    opts.script.is_empty(),
                    "'{pos}' is a second script; `ba run` already has '{}' | fix: run one script at a time, and pass values to it as --arg name=value",
                    opts.script
                );
                opts.script = pos.to_owned();
            }
        }
        i += 1;
    }
    ensure!(
        !opts.script.is_empty() || !opts.inputs.is_empty(),
        "no script was given | fix: name one, such as `ba run scene.blood --render hero.png`, or use `-` for stdin or `--in file.blend`"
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
        Self::prepare_with_default_idle(globals, EPHEMERAL_IDLE_SHUTDOWN_SECS)
    }

    /// Prepare an ephemeral local session daemon for remote/cloud `ba run`,
    /// disabling idle auto-shutdown by default (`0`) so slow cloud pod
    /// provisioning / preset fallback (>60 s) never races the local daemon.
    /// `Drop` always stops and cleans up the daemon when `ba run` finishes.
    fn prepare_remote(globals: &Globals) -> (Globals, Self) {
        Self::prepare_with_default_idle(globals, 0)
    }

    fn prepare_with_default_idle(globals: &Globals, default_idle_secs: u64) -> (Globals, Self) {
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
                .unwrap_or(default_idle_secs),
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
        if buf.is_empty() {
            return Err(CliError::validation("cannot read stdin: empty input")
                .with_hint("Pass a Blood script on stdin, such as `ba run - < scene.blood`."));
        }
        req_params.insert("code".into(), json!(buf));
        (buf, "<inline>".to_owned(), None)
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

/// `script` names a precompiled program in errors; its plugin does not carry the name.
fn exchange_program_run_with_fallback(
    script: &str,
    scoped_globals: &Globals,
    cwd: &Path,
    mut req_params: Map<String, Value>,
    allow_fallback: bool,
    fallback: Option<&FallbackSource>,
    expected_abi_tag: Option<u64>,
) -> std::result::Result<(Value, bool), CliError> {
    let run = |params| {
        daemon_exchange(scoped_globals, "program.run", Value::Object(params)).map_err(|mut err| {
            let place = format!("{}:", ba_commands::handlers::blood::SCRIPT_PLACEHOLDER);
            err.message = err.message.replace(&place, &format!("{script}:"));
            err
        })
    };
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
            let res = run(req_params)?;
            return Ok((res, true));
        }
    }
    let allow_socket_fallback = scoped_globals.socket.is_some() && fallback.is_some();
    let retry_params = if (allow_fallback || allow_socket_fallback) && fallback.is_some() {
        Some(req_params.clone())
    } else {
        None
    };
    match run(req_params) {
        Ok(res) => Ok((res, false)),
        Err(err) => {
            let should_retry = (allow_fallback && is_hotload_other_build(&err))
                || (allow_socket_fallback && is_untrusted_plugin_root(&err));
            if should_retry && let (Some(mut retry), Some(fb)) = (retry_params, fallback) {
                apply_fallback_source(&mut retry, cwd, fb);
                let res = run(retry)?;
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
        &opts.script,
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
    if let Some(warnings) = daemon_res.get("warnings") {
        env["warnings"] = warnings.clone();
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

    let script = match fallback {
        Some(FallbackSource::Path(path)) => path.display().to_string(),
        _ => "<inline>".to_owned(),
    };
    match exchange_program_run_with_fallback(
        &script,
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

#[cfg(feature = "farm")]
fn parse_frames_spec(raw: &str, opts: &mut Opts) -> Result<()> {
    if let Ok(n) = raw.parse::<u32>() {
        opts.frames = Some(n);
        return Ok(());
    }
    let mut list = Vec::new();
    for part in raw.split(',') {
        let p = part.trim();
        ensure!(!p.is_empty(), "--frames is '{raw}' | fix: pass a count such as 24, a range such as 1..48, or a list such as 1,12,24");
        if let Some((a, b)) = p.split_once("..=").or_else(|| p.split_once("..")) {
            let start: i32 = a
                .trim()
                .parse()
                .with_context(|| format!("--frames has '{a}' where a frame number belongs | fix: write a range as 1..48"))?;
            let end: i32 = b
                .trim()
                .parse()
                .with_context(|| format!("--frames has '{b}' where a frame number belongs | fix: write a range as 1..48"))?;
            ensure!(
                start <= end,
                "--frames runs from {start} back to {end} | fix: write the first frame first, such as {end}..{start}"
            );
            list.extend(start..=end);
        } else {
            let f: i32 = p
                .parse()
                .with_context(|| format!("--frames has '{p}' where a frame number belongs | fix: write a list as 1,12,24"))?;
            list.push(f);
        }
    }
    ensure!(!list.is_empty(), "--frames is empty | fix: pass a count such as 24 or a range such as 1..48");
    opts.frame_list = list;
    Ok(())
}

#[cfg(feature = "farm")]
fn parse_bool_flag(raw: &str, flag: &str) -> Result<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => bail!("{flag} is '{raw}' | fix: pass true or false"),
    }
}

#[cfg(feature = "farm")]
fn requested_remote_frames(opts: &Opts) -> Result<(Vec<i32>, bool)> {
    if !opts.frame_list.is_empty() {
        return Ok((opts.frame_list.clone(), true));
    }
    if opts.frame_start.is_some() || opts.frame_end.is_some() {
        let start = opts.frame_start.unwrap_or(1);
        let end = opts.frame_end.unwrap_or(start);
        ensure!(
            start <= end,
            "--frame_start is {start} but --frame_end is {end} | fix: pass an end at or after the start"
        );
        return Ok(((start..=end).collect(), true));
    }
    if let Some(n) = opts.frames {
        let end = i32::try_from(n)
            .ok()
            .filter(|&n| n > 0)
            .with_context(|| format!("--frames is {n} | fix: pass a count above 0, such as 24"))?;
        return Ok(((1..=end).collect(), true));
    }
    if opts.render.is_some() {
        let f = opts.at_frame.map(|v| v as i32).unwrap_or(1);
        return Ok((vec![f], false));
    }
    Ok((Vec::new(), false))
}

#[cfg(feature = "farm")]
fn exec_remote_blood(
    globals: &Globals,
    opts: Opts,
    cloud_args: Option<crate::cloud::RunCloudArgs>,
) -> std::result::Result<Value, CliError> {
    use ba_commands::remote_bundle::{PackInput, pack_input_bundle};
    use ba_protocol::farm::{
        ext::{ExtRunSpec, parse_ext_source_flag},
        remote_run::{RemoteRunResult, RemoteRunSpec},
    };
    use ba_ui_rpc::binary::{Call, Response as BinResp};

    let t_all = Instant::now();
    let cwd = std::env::current_dir()
        .map_err(|e| CliError::new("IO_ERROR", format!("cannot read current directory: {e}")))?;
    let work_cwd = opts
        .root
        .as_deref()
        .map(|r| abs_path(&cwd, r))
        .unwrap_or_else(|| cwd.clone());

    if cloud_args.is_some() && opts.worker.is_some() {
        return Err(CliError::validation(
            "cannot combine --worker with cloud --provider/--invite; cloud runs select a pod automatically",
        ));
    }
    if opts.views.is_some() {
        return Err(CliError::validation(
            "--views is not supported with remote/cloud-only `ba run`; use --render or --frames/--frame_start/--frame_end",
        ));
    }
    if opts.out_glb.is_some() {
        return Err(CliError::validation(
            "--out (.glb) is not supported with remote/cloud-only `ba run`; pass --pull-scene <path> to download the baked .blend",
        ));
    }
    if opts.save_blend.is_some() {
        return Err(CliError::validation(
            "use --pull-scene <path> instead of --save on remote/cloud-only `ba run` to explicitly download the baked .blend to Home",
        ));
    }
    if let Some(ref ca) = cloud_args
        && ca.is_dry_run()
    {
        return ca
            .estimate(globals)
            .map_err(|e| CliError::validation(format!("{e:#}")));
    }

    let (pack_frames, has_frame_range) = requested_remote_frames(&opts)
        .map_err(|e| CliError::validation(format!("{e:#}")))?;
    let explicit_session = globals.has_explicit_session();
    let wants_still = opts.render.is_some();
    let wants_sequence = opts.out_dir.is_some()
        || opts.frames.is_some()
        || (!explicit_session && has_frame_range);
    let wants_render = wants_sequence || wants_still;

    let inline_code: Option<String> = if opts.script.is_empty() {
        Some("use baku\npub fn run(s: baku.Scene) {\n    let _ = s\n}\n".to_owned())
    } else if opts.script == "-" {
        let mut src = String::new();
        std::io::stdin()
            .read_to_string(&mut src)
            .map_err(|e| CliError::new("IO_ERROR", format!("reading stdin: {e}")))?;
        Some(src)
    } else {
        None
    };

    let mut ext_sources = Vec::with_capacity(opts.ext_sources.len());
    for raw in &opts.ext_sources {
        ext_sources.push(parse_ext_source_flag(raw).map_err(CliError::validation)?);
    }

    let (scoped_globals, _ephemeral_guard) = if explicit_session {
        (globals.clone(), None)
    } else {
        let (sg, guard) = EphemeralDaemonGuard::prepare_remote(globals);
        (sg, Some(guard))
    };

    // Wake/start the local session daemon (metadata-only; never runs the Blood script).
    session::logical_dispatch(&scoped_globals, "session.info", &json!({}))?;
    native::handoff_to_daemon_if_native(&scoped_globals, "remote `ba run` requires ba-daemon")?;
    let sess = session::resolve_for_call(
        &scoped_globals,
        session::Start::for_command("program.run", scoped_globals.no_start),
    )?;
    session::check_protocol(&scoped_globals, &sess)?;

    let existing_pin = if explicit_session && !opts.reset {
        crate::cloud::query_remote_scene_info(&scoped_globals)
    } else {
        None
    };
    let preferred_seeder = existing_pin
        .as_ref()
        .and_then(crate::cloud::pinned_seeder_bytes);
    let require_preferred_seeder = preferred_seeder.is_some() && !opts.reset;

    let eff_width = opts
        .width
        .or_else(|| opts.frame_size.map(|(w, _)| w))
        .or_else(|| opts.size.map(|(w, _)| w))
        .or_else(|| opts.preview.then_some(400));
    let eff_height = opts
        .height
        .or_else(|| opts.frame_size.map(|(_, h)| h))
        .or_else(|| opts.size.map(|(_, h)| h))
        .or_else(|| opts.preview.then_some(400));
    let eff_samples = opts
        .frame_spp
        .or(opts.spp)
        .or_else(|| opts.preview.then_some(8));

    let spec = RemoteRunSpec {
        session_id: sess.session_id.clone(),
        keep_session: explicit_session,
        reset: opts.reset,
        args: opts.script_args.clone(),
        denoise: opts.denoise,
        include_qa: opts.qa,
        bake_actors: opts.bake_actors,
        frames: pack_frames,
        width: eff_width,
        height: eff_height,
        samples: eff_samples,
        file_format: opts.file_format.clone(),
        film_transparent: opts.film_transparent,
        engine: Some("CYCLES".to_owned()),
        preferred_seeder,
        require_preferred_seeder,
        provider: cloud_args
            .as_ref()
            .map(|c| c.provider_name().to_owned())
            .unwrap_or_default(),
        preset: cloud_args
            .as_ref()
            .map(|c| c.preset_name().to_owned())
            .unwrap_or_default(),
        volume_id: cloud_args
            .as_ref()
            .map(|c| c.volume_id().to_owned())
            .unwrap_or_default(),
        extensions: ExtRunSpec {
            required: Vec::new(),
            sources: ext_sources,
            bake_actors: opts.bake_actors,
        },
        ..Default::default()
    };

    // Pack the BRRB0001 input bundle before renting any cloud pods (fail fast).
    let tmp_dir = tempfile::tempdir()
        .map_err(|e| CliError::new("IO_ERROR", format!("creating temp bundle dir: {e}")))?;
    let bundle_path = tmp_dir.path().join("input.brrb");
    let result_path = tmp_dir.path().join("result.brrr");
    let asset_root = opts
        .root
        .as_deref()
        .map(|r| abs_path(&cwd, r))
        .or_else(|| {
            std::env::var_os("BAKU_FARM_ASSET_ROOT")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        });
    let packed = pack_input_bundle(PackInput {
        script: &opts.script,
        inline_code: inline_code.as_deref(),
        work_cwd: &work_cwd,
        asset_root: asset_root.as_deref(),
        inputs: &opts.inputs,
        spec,
        out_path: &bundle_path,
    })
    .map_err(|e| {
        let mut ce = CliError::new(e.code.as_str(), e.message);
        if let Some(h) = e.fix_hint {
            ce = ce.with_hint(h);
        }
        ce
    })?;

    // Two-step build-only `--session` runs keep Pod 0 warm by default (`retire_on_drop = false`).
    let retire_on_drop = wants_render || !explicit_session;
    let mut cloud_handle = match &cloud_args {
        Some(ca) => Some(
            ca.acquire(&scoped_globals, retire_on_drop)
                .map_err(|e| CliError::new("INVALID_STATE", format!("{e:#}")))?,
        ),
        None => None,
    };

    let has_followup = opts.pull_scene.is_some() || wants_render;
    let run_permit = match (&cloud_handle, &cloud_args) {
        (Some(h), Some(ca)) => h
            .mint_permit(
                &scoped_globals,
                if has_followup {
                    ca.keep_warm_for_intermediate()
                } else {
                    None
                },
            )
            .map_err(|e| CliError::new("INVALID_STATE", format!("{e:#}")))?,
        _ => String::new(),
    };

    let worker_sel = opts.worker.clone().unwrap_or_default();
    let call = Call::RemoteRun {
        session: sess.session_id.clone(),
        permit: run_permit,
        worker: worker_sel.clone(),
        bundle_path: bundle_path.to_string_lossy().into_owned(),
        result_path: result_path.to_string_lossy().into_owned(),
    };
    let progress_guard = RemoteRunProgress::start(&scoped_globals);
    let remote_resp = crate::cloud::bku1_session_call(&scoped_globals, &call);
    drop(progress_guard);
    match remote_resp.map_err(|e| CliError::new("INTERNAL_ERROR", format!("{e:#}")))?
    {
        BinResp::RemoteRun { .. } => {}
        BinResp::Error {
            code,
            message,
            fix_hint,
        } => {
            let mut ce = CliError::new(static_error_code(&code), message);
            if !fix_hint.is_empty() {
                ce = ce.with_hint(fix_hint);
            }
            return Err(ce);
        }
        other => {
            return Err(CliError::new(
                "INTERNAL_ERROR",
                format!("unexpected BKU1 reply for RemoteRun: 0x{:02x}", other.op()),
            ));
        }
    }

    let result_raw = fs::read(&result_path)
        .map_err(|e| CliError::new("IO_ERROR", format!("reading remote-run result: {e}")))?;
    let result = RemoteRunResult::decode_le(&result_raw)
        .map_err(|e| CliError::new("INTERNAL_ERROR", format!("decoding BRRR0001 result: {e}")))?;
    let ok = match result {
        RemoteRunResult::Ok(ok) => *ok,
        RemoteRunResult::Err(err) => {
            let mut ce = CliError::new(static_error_code(&err.error_code), err.message);
            if !err.hint.is_empty() {
                ce = ce.with_hint(err.hint);
            }
            if !err.stdout.is_empty() {
                ce = ce.with_details(json!({ "stdout": err.stdout }));
            }
            return Err(ce);
        }
    };

    let mut pulled_scene: Option<Value> = None;
    let mut home_bake_bytes_recv: u64 = 0;
    if let Some(ref dest) = opts.pull_scene {
        let abs_dest = abs_path(&cwd, dest);
        let pull_permit = match (&cloud_handle, &cloud_args) {
            (Some(h), Some(ca)) => h
                .mint_permit(
                    &scoped_globals,
                    if wants_render {
                        ca.keep_warm_for_intermediate()
                    } else {
                        None
                    },
                )
                .map_err(|e| CliError::new("INVALID_STATE", format!("{e:#}")))?,
            _ => String::new(),
        };
        let pull_call = Call::PullScene {
            session: sess.session_id.clone(),
            permit: pull_permit,
            dest_path: abs_dest.to_string_lossy().into_owned(),
        };
        match crate::cloud::bku1_session_call(&scoped_globals, &pull_call)
            .map_err(|e| CliError::new("INTERNAL_ERROR", format!("{e:#}")))?
        {
            BinResp::PullScene { bytes, sha256_hex } => {
                home_bake_bytes_recv = bytes;
                pulled_scene = Some(json!({
                    "path": abs_dest.to_string_lossy(),
                    "bytes": bytes,
                    "sha256": sha256_hex,
                }));
            }
            BinResp::Error {
                code,
                message,
                fix_hint,
            } => {
                let mut ce = CliError::new(static_error_code(&code), message);
                if !fix_hint.is_empty() {
                    ce = ce.with_hint(fix_hint);
                }
                return Err(ce);
            }
            other => {
                return Err(CliError::new(
                    "INTERNAL_ERROR",
                    format!("unexpected BKU1 reply for PullScene: 0x{:02x}", other.op()),
                ));
            }
        }
    }

    let mut render_still_val: Option<Value> = None;
    let mut render_seq_val: Option<Value> = None;

    if let Some(ref still_path) = opts.render {
        let abs_still = abs_path(&cwd, still_path);
        let mut params = Map::new();
        params.insert("path".into(), json!(abs_still.to_string_lossy()));
        params.insert("farm".into(), json!(true));
        if let Some(f) = opts.at_frame {
            params.insert("frame".into(), json!(f as i32));
        }
        if let Some(w) = eff_width {
            params.insert("width".into(), json!(w));
        }
        if let Some(h) = eff_height {
            params.insert("height".into(), json!(h));
        }
        if let Some(s) = eff_samples {
            params.insert("samples".into(), json!(s));
        }
        if let Some(ref fmt) = opts.file_format {
            params.insert("file_format".into(), json!(fmt));
        }
        if let Some(ft) = opts.film_transparent {
            params.insert("film_transparent".into(), json!(ft));
        }
        if opts.device_explicit {
            params.insert("device".into(), json!(opts.device));
        }
        if !worker_sel.is_empty() {
            params.insert("worker".into(), json!(worker_sel));
        }
        let req_id = match (&cloud_handle, &cloud_args) {
            (Some(h), Some(ca)) => Some(
                h.mint_permit(
                    &scoped_globals,
                    if wants_sequence || opts.out_dir.is_some() {
                        ca.keep_warm_for_intermediate()
                    } else {
                        None
                    },
                )
                .map_err(|e| CliError::new("INVALID_STATE", format!("{e:#}")))?,
            ),
            _ => None,
        };
        let req = ba_protocol::Request {
            id: req_id,
            cmd: "render.frame".to_owned(),
            params: Value::Object(params),
            token: sess.token.clone(),
            protocol: ba_protocol::PROTOCOL_VERSION,
            extensions: None,
        };
        let resp = client::Client::connect(&sess.socket_path).and_then(|mut c| c.call(&req))?;
        if !resp.ok {
            return Err(response_to_cli_error(resp, "remote render.frame failed"));
        }
        render_still_val = resp.result;
    }

    if wants_sequence || (opts.out_dir.is_some() && !wants_still) {
        let out_dir = opts
            .out_dir
            .as_deref()
            .map(|d| abs_path(&cwd, d))
            .unwrap_or_else(|| cwd.join("frames"));
        let mut params = Map::new();
        params.insert("out_dir".into(), json!(out_dir.to_string_lossy()));
        if !opts.frame_list.is_empty() {
            params.insert("frames".into(), json!(opts.frame_list));
        } else if opts.frame_start.is_some() || opts.frame_end.is_some() {
            if let Some(a) = opts.frame_start {
                params.insert("frame_start".into(), json!(a));
            }
            if let Some(b) = opts.frame_end {
                params.insert("frame_end".into(), json!(b));
            }
        } else if let Some(n) = opts.frames {
            params.insert("frame_start".into(), json!(1));
            params.insert("frame_end".into(), json!(n as i32));
        }
        if let Some(w) = eff_width {
            params.insert("width".into(), json!(w));
        }
        if let Some(h) = eff_height {
            params.insert("height".into(), json!(h));
        }
        if let Some(s) = eff_samples {
            params.insert("samples".into(), json!(s));
        }
        if let Some(ref fmt) = opts.file_format {
            params.insert("file_format".into(), json!(fmt));
        }
        if let Some(ft) = opts.film_transparent {
            params.insert("film_transparent".into(), json!(ft));
        }
        if opts.device_explicit {
            params.insert("device".into(), json!(opts.device));
        }
        if !worker_sel.is_empty() {
            params.insert("worker".into(), json!(worker_sel));
        }
        if let Some(h) = cloud_handle.as_mut() {
            h.scale_out(&scoped_globals, retire_on_drop);
        }
        let req_id = match &cloud_handle {
            Some(h) => Some(
                h.mint_permit(&scoped_globals, None)
                    .map_err(|e| CliError::new("INVALID_STATE", format!("{e:#}")))?,
            ),
            None => None,
        };
        let req = ba_protocol::Request {
            id: req_id,
            cmd: "render.sequence".to_owned(),
            params: Value::Object(params),
            token: sess.token.clone(),
            protocol: ba_protocol::PROTOCOL_VERSION,
            extensions: None,
        };
        let resp = client::Client::connect(&sess.socket_path).and_then(|mut c| c.call(&req))?;
        if !resp.ok {
            return Err(response_to_cli_error(resp, "remote render.sequence failed"));
        }
        render_seq_val = resp.result;
    }

    drop(cloud_handle);

    let pin = &ok.pin;
    let mut out = json!({
        "schema": "baku.run/1",
        "ok": true,
        "remote": true,
        "session": sess.session_id,
        "seeder": pin.seeder_hex(),
        "manifest_sha256": pin.manifest_hex(),
        "scene_sha256": pin.raw_scene_hex(),
        "logical_bytes": pin.logical_bytes,
        "raw_scene_bytes": pin.meta.raw_scene_len,
        "blend_bytes": pin.meta.blend_bytes,
        "sim_bytes": pin.meta.sim_bytes,
        "has_sim_bundle": pin.meta.has_sim_bundle,
        "shared_volume": pin.shared_volume,
        "input_bundle_bytes": packed.bundle_bytes,
        "input_file_count": packed.file_count,
        "input_bytes_uploaded": pin.input_bytes_uploaded,
        "input_cache_hit_bytes": pin.input_cache_hit_bytes,
        "cas_new_bytes": pin.cas_new_bytes,
        "cas_reused_bytes": pin.cas_reused_bytes,
        "home_bake_bytes_sent": 0u64,
        "home_bake_bytes_recv": home_bake_bytes_recv,
        "artifact_hash": ok.artifact_hash,
        "cache_hit": ok.cache_hit,
        "compile_ms": ok.compile_ms,
        "exec_ms": ok.exec_ms,
        "pack_ms": ok.pack_ms,
        "total_ms": t_all.elapsed().as_millis() as u64,
        "stdout": ok.stdout,
    });
    if !ok.qa_summary.is_empty() {
        out["qa_summary"] = json!(ok.qa_summary);
    }
    if !pin.meta.warnings.is_empty() {
        out["warnings"] = json!(pin.meta.warnings);
    }
    if let Some(p) = pulled_scene {
        out["pulled_scene"] = p;
    }
    if let Some(r) = render_still_val {
        out["render"] = r;
    }
    if let Some(s) = render_seq_val {
        out["sequence"] = s;
    }
    Ok(out)
}

#[cfg(feature = "farm")]
struct RemoteRunProgress {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

#[cfg(feature = "farm")]
impl RemoteRunProgress {
    fn start(g: &Globals) -> Self {
        use std::io::IsTerminal;
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };
        let stop = Arc::new(AtomicBool::new(false));
        if !std::io::stderr().is_terminal() {
            return Self { stop, handle: None };
        }
        let root = session::runtime_root(g);
        let flag = stop.clone();
        let started = Instant::now();
        let handle = std::thread::spawn(move || {
            let mut last_stage = String::new();
            while !flag.load(Ordering::Acquire) {
                if let Some(snap) = ba_supervisor::farm::snapshot(&root, true)
                    && let Some(workers) = snap["workers"].as_array()
                    && let Some(w) = workers.iter().find(|w| {
                        w["id"] != "home"
                            && w["state"].as_str().is_some_and(|st| {
                                st == "staging"
                                    || ba_protocol::farm::remote_run::RemoteRunStage::is_active_worker_state(st)
                            })
                    })
                    && let Some(stage) = w["state"].as_str()
                    && stage != last_stage
                {
                    last_stage = stage.to_owned();
                    let uploaded_mb = w["input_bytes_sent"].as_u64().unwrap_or(0) / (1024 * 1024);
                    eprintln!(
                        "[ba] remote_run stage={stage} elapsed={}s uploaded={uploaded_mb}MB",
                        started.elapsed().as_secs()
                    );
                }
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
        });
        Self {
            stop,
            handle: Some(handle),
        }
    }
}

#[cfg(feature = "farm")]
impl Drop for RemoteRunProgress {
    fn drop(&mut self) {
        self.stop
            .store(true, std::sync::atomic::Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(feature = "farm")]
fn static_error_code(code: &str) -> &'static str {
    for c in ba_protocol::ErrorCode::ALL {
        if c.as_str() == code {
            return c.as_str();
        }
    }
    match code {
        "BLOOD_COMPILE_ERROR" => "BLOOD_COMPILE_ERROR",
        "IO_ERROR" => "IO_ERROR",
        "UNSUPPORTED" => "INVALID_STATE",
        _ => "INTERNAL_ERROR",
    }
}

#[cfg(feature = "farm")]
fn response_to_cli_error(resp: ba_protocol::Response, fallback: &str) -> CliError {
    if let Some(body) = resp.error {
        let mut ce = CliError::new(body.code.as_str(), body.message);
        if let Some(h) = body.fix_hint {
            ce = ce.with_hint(h);
        }
        if let Some(d) = body.details {
            ce = ce.with_details(d);
        }
        ce
    } else {
        CliError::new("INTERNAL_ERROR", fallback)
    }
}

pub fn run(globals: &Globals, args: &[String]) -> i32 {
    if args
        .iter()
        .take_while(|a| a.as_str() != "--")
        .any(|a| a == "-h" || a == "--help")
        && let Some(doc) = crate::shape_guide::lookup("run")
    {
        output::print_text(&doc);
        return 0;
    }
    #[cfg(feature = "farm")]
    let (cloud_args, rest_args) = match crate::cloud::split_run_flags(globals, args, true) {
        Ok(pair) => pair,
        Err(err) => {
            let e = CliError::validation(format!("{err:#}"));
            output::print_error(&e, globals.pretty);
            return e.exit;
        }
    };
    #[cfg(not(feature = "farm"))]
    let rest_args = args.to_vec();

    let opts = match parse_opts(&rest_args) {
        Ok(o) => o,
        Err(err) => {
            let msg = format!("{err:#}");
            if msg.starts_with("ba run") || msg.starts_with("run — ") {
                output::print_text(&msg);
                return 0;
            }
            let e = CliError::validation(msg);
            output::print_error(&e, globals.pretty);
            return e.exit;
        }
    };

    #[cfg(feature = "farm")]
    {
        let remote_worker = opts
            .worker
            .as_deref()
            .is_some_and(|w| !ba_protocol::farm::is_home(w));
        let cloud_only = cloud_args.as_ref().is_some_and(|c| c.cloud_only);
        let wants_remote = cloud_only || opts.remote_run || remote_worker;
        if wants_remote {
            return match exec_remote_blood(globals, opts, cloud_args) {
                Ok(val) => {
                    output::print_json(&val, globals.pretty);
                    0
                }
                Err(e) => {
                    output::print_error(&e, globals.pretty);
                    e.exit
                }
            };
        }
        if opts.pull_scene.is_some() {
            let e = CliError::validation(
                "--pull-scene applies to remote runs (--cloud-only, --remote-run, or --worker <NAME|ID>); use --save for local runs",
            );
            output::print_error(&e, globals.pretty);
            return e.exit;
        }
        if cloud_args.is_some() {
            let e = CliError::validation(
                "pass --cloud-only (or --remote-run) to compile and bake on a cloud pod, or run `ba run` locally into --session S and then `ba --session S render.sequence --provider ...` for mixed Home+cloud rendering",
            );
            output::print_error(&e, globals.pretty);
            return e.exit;
        }
    }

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remote_ephemeral_daemon_disables_idle_shutdown_while_local_defaults_to_60s() {
        let tmp = tempfile::tempdir().unwrap();
        let mut globals = Globals {
            runtime_dir: Some(tmp.path().to_path_buf()),
            ..Globals::default()
        };

        let (local_scoped, local_guard) = EphemeralDaemonGuard::prepare(&globals);
        assert_eq!(
            local_scoped.idle_shutdown_secs,
            Some(EPHEMERAL_IDLE_SHUTDOWN_SECS)
        );
        drop(local_guard);

        let (remote_scoped, remote_guard) = EphemeralDaemonGuard::prepare_remote(&globals);
        assert_eq!(
            remote_scoped.idle_shutdown_secs,
            Some(0),
            "remote/cloud ephemeral daemon must disable 60s idle auto-exit during pod provisioning"
        );
        drop(remote_guard);

        // Explicit user --idle-shutdown override is still respected.
        globals.idle_shutdown_secs = Some(900);
        let (override_scoped, override_guard) = EphemeralDaemonGuard::prepare_remote(&globals);
        assert_eq!(override_scoped.idle_shutdown_secs, Some(900));
        drop(override_guard);
    }
}
