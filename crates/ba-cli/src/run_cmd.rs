//! Single-command transactional `ba run <program.blood|->` and `ba program.run` workflow.
//! Compiles Blood 0.0.20 programs into `<runtime>/blood-cache/` and executes them in-place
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
    pub(crate) views: Option<String>,
    pub(crate) rulers: bool,
    pub(crate) at_frame: Option<u32>,
    pub(crate) targets: Vec<String>,
    pub(crate) steps: u32,
    pub(crate) columns: u32,
    pub(crate) size: Option<(u32, u32)>,
    pub(crate) spp: Option<u32>,
    pub(crate) device: String,
    pub(crate) denoise: bool,
    pub(crate) out_glb: Option<PathBuf>,
    pub(crate) save_blend: Option<PathBuf>,
    pub(crate) frames: Option<u32>,
    pub(crate) frame_size: Option<(u32, u32)>,
    pub(crate) frame_spp: Option<u32>,
    pub(crate) out_dir: Option<PathBuf>,
    pub(crate) qa: bool,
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
            views: None,
            rulers: false,
            at_frame: None,
            targets: Vec::new(),
            steps: 12,
            columns: 0,
            size: None,
            spp: None,
            device: "CPU".into(),
            denoise: true,
            out_glb: None,
            save_blend: None,
            frames: None,
            frame_size: None,
            frame_spp: None,
            out_dir: None,
            qa: true,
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

pub(crate) fn parse_script_kv(raw: &str) -> Result<(String, String)> {
    let (k, v) = raw
        .split_once('=')
        .with_context(|| format!("error[BA404]: expected key=value argument, got '{raw}'"))?;
    let key = k.trim();
    ensure!(!key.is_empty(), "error[BA404]: argument key cannot be empty");
    Ok((key.to_owned(), v.to_owned()))
}

fn parse_trailing_script_args(tokens: &[String], out: &mut Vec<(String, String)>) -> Result<()> {
    let mut i = 0;
    while i < tokens.len() {
        let tok = tokens[i].as_str();
        if let Some(rest) = tok.strip_prefix("--") {
            if let Some((k, v)) = rest.split_once('=') {
                ensure!(!k.is_empty(), "error[BA404]: argument key cannot be empty");
                out.push((k.to_owned(), v.to_owned()));
            } else {
                ensure!(!rest.is_empty(), "error[BA404]: empty '--' script argument");
                let next_is_val = tokens.get(i + 1).is_some_and(|n| !n.starts_with("--"));
                if next_is_val {
                    i += 1;
                    out.push((rest.to_owned(), tokens[i].clone()));
                } else {
                    out.push((rest.to_owned(), "true".to_owned()));
                }
            }
        } else {
            out.push(parse_script_kv(tok)?);
        }
        i += 1;
    }
    Ok(())
}

fn parse_opts(args: &[String]) -> Result<Opts> {
    let mut opts = Opts {
        script: String::new(),
        blood: false,
        inputs: Vec::new(),
        root: None,
        script_args: Vec::new(),
        render: None,
        preview: false,
        views: None,
        rulers: false,
        at_frame: None,
        targets: Vec::new(),
        steps: 12,
        columns: 0,
        size: None,
        spp: None,
        device: "CPU".into(),
        denoise: true,
        out_glb: None,
        save_blend: None,
        frames: None,
        frame_size: None,
        frame_spp: None,
        out_dir: None,
        qa: true,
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

fn exec_blood(globals: &Globals, opts: Opts) -> std::result::Result<Value, CliError> {
    let t_all = Instant::now();
    let cwd = std::env::current_dir().map_err(|e| CliError::internal(e.to_string()))?;

    let (source, display_name, modules) = if opts.script.is_empty() {
        (
            "use baku\npub fn run(s: baku.Scene) {\n    let _ = s\n}\n".to_owned(),
            "<empty>".to_owned(),
            Vec::new(),
        )
    } else if opts.script == "-" {
        let mut buf = String::new();
        std::io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| CliError::validation(format!("cannot read stdin: {e}")))?;
        (buf, "<stdin>".to_owned(), Vec::new())
    } else {
        let raw_path = PathBuf::from(&opts.script);
        let is_dir = raw_path.is_dir();
        let entry = if is_dir {
            raw_path.join("main.blood")
        } else {
            raw_path
        };
        let text = fs::read_to_string(&entry).map_err(|e| {
            CliError::not_found(format!("cannot read Blood script '{}': {e}", entry.display()))
        })?;
        let mods = blood_compile::collect_local_modules(&entry, is_dir)
            .map_err(|e| CliError::validation(format!("{e:#}")))?;
        let disp = if is_dir {
            entry.display().to_string()
        } else {
            opts.script.clone()
        };
        (text, disp, mods)
    };

    let runtime_root = session::runtime_root(globals);
    let compiled = match blood_compile::compile_or_cached_with_modules(
        &runtime_root,
        &source,
        &display_name,
        &modules,
    ) {
        Ok(c) => c,
        Err(err) => {
            if let Some(te) = err.downcast_ref::<blood_compile::BloodToolchainError>() {
                return Err(
                    CliError::new("BLOOD_COMPILE_ERROR", te.message.clone())
                        .with_hint(te.fix_hint.clone()),
                );
            }
            if let Some(ce) = err.downcast_ref::<blood_compile::BloodCompileError>() {
                return Err(CliError::new("BLOOD_COMPILE_ERROR", ce.diagnostics.clone()));
            }
            return Err(CliError::new("BLOOD_COMPILE_ERROR", format!("{err:#}")));
        }
    };

    let source_needs_gpu = source.contains(".blood_jet(")
        || source.contains(".jet(")
        || source.contains(".blood_rain(")
        || source.contains(".rain(")
        || source.contains(".vdb_smoke(")
        || source.contains(".cloth(")
        || source.contains(".soft_body(")
        || source.contains(".hair(")
        || source.contains(".rigid(");
    exec_compiled_blood(globals, &cwd, opts, compiled, source_needs_gpu, t_all)
}

pub(crate) fn exec_compiled_blood(
    globals: &Globals,
    cwd: &Path,
    opts: Opts,
    compiled: blood_compile::CompiledBlood,
    source_needs_gpu: bool,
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
        post_render.insert("device".into(), json!(opts.device));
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

    let mut req_params = Map::new();
    req_params.insert("plugin".into(), json!(compiled.plugin_path));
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
    let req_value = Value::Object(req_params);

    let use_daemon = globals.has_explicit_session() || globals.socket.is_some() || globals.daemon;
    let round2 = |v: f64| (v * 100.0).round() / 100.0;

    if use_daemon {
        let session_name = globals.session_name();
        if globals.socket.is_none() {
            native::handoff_core_session_to_daemon(
                globals,
                &session_name,
                "Blood hot-load requires warm ba-daemon",
            )?;
        }
        let mut daemon_res = daemon_exchange(globals, "program.run", req_value)?;
        let t_export = Instant::now();
        if let Some(ref glb) = abs_glb {
            daemon_exchange(globals, "export.glb", json!({ "path": glb }))?;
            let bytes = fs::metadata(glb).map(|m| m.len()).unwrap_or(0);
            daemon_res["artifacts"]["glb"] = json!({ "path": glb, "bytes": bytes });
        }
        if let Some(ref blend) = abs_blend {
            daemon_exchange(globals, "session.save", json!({ "path": blend }))?;
            let bytes = fs::metadata(blend).map(|m| m.len()).unwrap_or(0);
            daemon_res["artifacts"]["blend"] = json!({ "path": blend, "bytes": bytes });
        }
        let export_ms = round2(t_export.elapsed().as_secs_f64() * 1000.0);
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
                "cache_hit": compiled.cache_hit,
                "artifact_hash": compiled.artifact_hash,
                "plugin": compiled.plugin_path,
                "compile_ms": compiled.compile_ms,
                "dlopen_exec_ms": dlopen_exec_ms,
                "sync_ms": sync_ms,
                "worker_pid": daemon_res["worker_pid"],
            },
            "elapsed_ms": {
                "compile": compiled.compile_ms,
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
        Ok(env)
    } else {
        let slot_already_held =
            std::env::var_os("BA_GPU_SLOT_HELD").is_some_and(|s| !s.is_empty());
        let needs_gpu = opts.device != "CPU" || source_needs_gpu;
        let _gpu_guard = if needs_gpu && !slot_already_held {
            crate::gpu_cmd::acquire(globals, "ba-run-blood")?
        } else {
            None
        };
        let mut res = ba_commands::handlers::blood::execute_ephemeral(
            globals.runtime_dir.as_deref(),
            &req_value,
            abs_glb.as_deref(),
            abs_blend.as_deref(),
        )
        .map_err(|e| {
            let mut ce = CliError::new(e.code.as_str(), e.message);
            if let Some(h) = e.fix_hint {
                ce = ce.with_hint(h);
            }
            if let Some(d) = e.details {
                ce = ce.with_details(d);
            }
            ce
        })?;
        let dlopen_exec_ms = res["dlopen_exec_ms"].as_f64().unwrap_or(0.0);
        let sync_ms = res["sync_ms"].as_f64().unwrap_or(0.0);
        let flush_ms = res["flush_ms"].as_f64().unwrap_or(sync_ms);
        let render_ms = res["render_ms"].as_f64().unwrap_or(0.0);
        let export_ms = res["export_ms"].as_f64().unwrap_or(0.0);
        let mut env = json!({
            "ok": true,
            "schema": "baku.run/1",
            "engine": "ba-core",
            "backend": res.get("backend").cloned().unwrap_or(json!("direct-engine")),
            "language": "blood",
            "libbaku_loaded": false,
            "flush_ms": flush_ms,
            "blood": {
                "cache_hit": compiled.cache_hit,
                "artifact_hash": compiled.artifact_hash,
                "plugin": compiled.plugin_path,
                "compile_ms": compiled.compile_ms,
                "dlopen_exec_ms": dlopen_exec_ms,
                "sync_ms": sync_ms,
                "worker_pid": res["worker_pid"],
            },
            "elapsed_ms": {
                "compile": compiled.compile_ms,
                "script": dlopen_exec_ms,
                "sync": sync_ms,
                "render": render_ms,
                "export": export_ms,
                "total": round2(t_all.elapsed().as_secs_f64() * 1000.0),
            },
            "artifacts": res["artifacts"],
        });
        if let Some(worker_render_ms) = res
            .get("worker_render_ms")
            .filter(|value| !value.is_null())
            .cloned()
        {
            env["worker_render_ms"] = worker_render_ms;
        }
        if opts.qa && !res["qa"].is_null() {
            env["qa"] = res["qa"].take();
        }
        if let Some(previews) = res
            .get("previews")
            .and_then(Value::as_array)
            .filter(|previews| !previews.is_empty())
            .cloned()
        {
            env["previews"] = Value::Array(previews);
        }
        Ok(env)
    }
}

pub(crate) fn exec_program_run_command(globals: &Globals, params: &Value) -> i32 {
    let t_all = Instant::now();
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

    let (plugin_val, compile_ms, cache_hit) = if has_plugin {
        (map["plugin"].clone(), 0.0, false)
    } else {
        let (source, display_name) = if let Some(code) = map.get("code").and_then(Value::as_str) {
            (code.to_owned(), "<inline>".to_owned())
        } else {
            let raw_path = map["path"].as_str().unwrap();
            let p = PathBuf::from(raw_path);
            match fs::read_to_string(&p) {
                Ok(text) => (text, raw_path.to_owned()),
                Err(e) => {
                    let err = CliError::not_found(format!(
                        "cannot read Blood program '{}': {e}",
                        p.display()
                    ));
                    output::print_error(&err, globals.pretty);
                    return err.exit;
                }
            }
        };
        let runtime_root = session::runtime_root(globals);
        let compiled = match blood_compile::compile_or_cached(&runtime_root, &source, &display_name) {
            Ok(c) => c,
            Err(err) => {
                let ce = if let Some(te) = err.downcast_ref::<blood_compile::BloodToolchainError>() {
                    CliError::new("BLOOD_COMPILE_ERROR", te.message.clone())
                        .with_hint(te.fix_hint.clone())
                } else if let Some(b) = err.downcast_ref::<blood_compile::BloodCompileError>() {
                    CliError::new("BLOOD_COMPILE_ERROR", b.diagnostics.clone())
                } else {
                    CliError::new("BLOOD_COMPILE_ERROR", format!("{err:#}"))
                };
                output::print_error(&ce, globals.pretty);
                return ce.exit;
            }
        };
        (
            json!(compiled.plugin_path),
            compiled.compile_ms,
            compiled.cache_hit,
        )
    };
    let _ = t_all;
    exec_program_run_with_plugin(
        globals,
        &cwd,
        map,
        plugin_val,
        has_plugin,
        compile_ms,
        cache_hit,
    )
}

pub(crate) fn exec_program_run_with_plugin(
    globals: &Globals,
    cwd: &Path,
    map: &Map<String, Value>,
    plugin: Value,
    has_plugin: bool,
    compile_ms: f64,
    cache_hit: bool,
) -> i32 {
    let cwd = cwd.to_path_buf();
    let mut req_params = Map::new();
    req_params.insert("plugin".into(), plugin);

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

    match daemon_exchange(globals, "program.run", Value::Object(req_params)) {
        Ok(mut res) => {
            if !has_plugin {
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
