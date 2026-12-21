//! A named session has exactly one owner. Hold the routing lock across a
//! native transaction or migration, including the triggering daemon call.
//! The script host takes its own writer.lock inside this critical section.
mod document;
mod frame;
mod ops;
mod script;
pub(crate) mod warm;

use crate::{client, error::CliError, output, session};
use anyhow::{Context, Result, ensure};
use ba_cli::args::Globals;
use ba_core::route::{self, Capabilities, Requirement, Route};
use ba_native_script::FallbackRequired;
use ba_protocol::Request;
use ba_supervisor::{logical, parking};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
};

fn fallback(reason: impl Into<String>) -> anyhow::Error {
    FallbackRequired {
        reason: reason.into(),
    }
    .into()
}

fn worker() -> Result<Option<PathBuf>> {
    let exe = format!("ba-cycles-worker{}", std::env::consts::EXE_SUFFIX);
    let path = std::env::var_os("PATH").unwrap_or_default();
    // An installed package keeps the worker in lib/cycles, next to its bin directory.
    let beside = std::env::current_exe().and_then(fs::canonicalize).ok();
    let installed = std::env::home_dir().map(|p| p.join(".local/share/baku/current"));
    let candidate = [
        std::env::var_os("BA_CYCLES_WORKER").map(PathBuf::from),
        beside.as_ref().map(|p| p.with_file_name(&exe)),
        beside
            .as_ref()
            .and_then(|p| Some(p.parent()?.parent()?.join("lib/cycles").join(&exe))),
        installed.as_ref().map(|p| p.join("bin").join(&exe)),
        installed.as_ref().map(|p| p.join("lib/cycles").join(&exe)),
    ]
    .into_iter()
    .flatten()
    .chain(
        std::env::split_paths(&path)
            .filter(|dir| dir.is_absolute())
            .map(|dir| dir.join(&exe)),
    )
    .find(|p| {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            p.metadata()
                .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
        }
        #[cfg(not(unix))]
        p.is_file()
    })
    .and_then(|p| fs::canonicalize(p).ok());
    if let Some(binary) = &candidate {
        let probe = std::process::Command::new(binary)
            .args(["--version", "--features"])
            .output()
            .with_context(|| format!("probing {}", binary.display()))?;
        let stdout = String::from_utf8_lossy(&probe.stdout);
        let features = stdout
            .lines()
            .find_map(|line| line.strip_prefix("features="))
            .unwrap_or_default();
        ensure!(
            probe.status.success()
                && ["aovs", "bake", "serve"]
                    .iter()
                    .all(|key| features.split(',').any(|v| v == *key)),
            "incompatible ba-cycles-worker at {}: expected --version --features with aovs,bake,serve; update the worker or set BA_CYCLES_WORKER",
            binary.display()
        );
    }
    Ok(candidate)
}

fn worker_status() -> Value {
    match worker() {
        Ok(Some(path)) => json!({"available":true,"path":path,"mode":"serve"}),
        Ok(None) => json!({"available":false,"path":null,"mode":"unavailable"}),
        Err(e) => {
            json!({"available":false,"path":null,"mode":"unavailable","error":format!("{e:#}")})
        }
    }
}

// This is a CLI-only lightmap job. bake.maps is a different (high-to-low
// projection) operation; never reinterpret one as the other on fallback.
pub fn run_script(dir: &Path, p: &Value) -> Result<Value> {
    let _guard = lock(dir)?;
    script::run(dir, p)
}

pub fn run_render(dir: &Path, cmd: &str, p: &Value) -> Result<Value> {
    let _guard = lock(dir)?;
    let binary = worker()?.context(
        "error[BA403]: ba-cycles-worker not found | help: install ba-cycles-worker or set BA_CYCLES_WORKER=/path/to/ba-cycles-worker",
    )?;
    let (blend, params, camera) = document::render_job(dir, cmd, p)?;
    warm::run(dir, &binary, &blend, cmd, params, camera)
}

pub fn run_export(dir: &Path, cmd: &str, path: &Path) -> Result<Value> {
    let _guard = lock(dir)?;
    if cmd == "session.save" {
        document::save(dir, &json!({ "path": path }))
    } else {
        ba_native_script::execute(dir, "export.glb", &json!({ "path": path }))
    }
}

pub fn run_stop(dir: &Path) {
    warm::stop(dir);
}

pub fn bake_spec() -> ba_spec::CommandSpec {
    let mut spec = ba_spec::SpecRegistry::find_command("bake.maps").unwrap();
    spec.name = "bake".into();
    spec.params_schema = json!({
        "type":"object","additionalProperties":false,"required":["object","path"],
        "properties":{
            "object":{"type":"string","minLength":1},
            "path":{"type":"string","minLength":1},
            "type":{"type":"string","enum":["COMBINED","DIFFUSE","EMIT","AO","NORMAL"]},
            "resolution":{"type":"integer","minimum":1,"maximum":4096},
            "samples":{"type":"integer","minimum":1,"maximum":65536},
            "margin":{"type":"integer","minimum":0,"maximum":16384},
            "device":{"type":"string","enum":["CPU","METAL","OPTIX"]},
            "uv":{"type":"array","items":{"type":"array","minItems":2,"maxItems":2,"items":{"type":"number"}}},
            "unwrap":{"type":"boolean"}
        }
    });
    spec
}

fn execute(dir: &Path, cmd: &str, p: &Value) -> Result<Value> {
    if p["background"] == true || p.get("job_name").is_some() {
        return Err(fallback(format!(
            "{cmd}: background jobs require ba-daemon"
        )));
    }
    if matches!(cmd, "session.save" | "session.open")
        && let Some(path) = p["path"].as_str()
        && !matches!(ba_edit::lineage::Scene::find(Path::new(path)), Ok(None))
    {
        return Err(fallback(
            "edit project requires scene checkout and lineage validation",
        ));
    }
    let mut request = Request::new(cmd, p.clone());
    request.extensions = ba_ext::env_extensions_project().map(|p| p.display().to_string());
    let verified = match cmd {
        "session.info" | "session.ping" | "session.reset" => Requirement::Lifecycle,
        "session.open" | "session.save" => Requirement::NativeDocument,
        "session.shutdown" | "cloth.presets" | "fluid.presets" => Requirement::Control,
        "script.run" => Requirement::PureScript,
        "mesh.boolean" => Requirement::SampledGeometry,
        "mesh.from_buffers" | "mesh.compare" => Requirement::MeshStack,
        "mesh.inspect" | "scene.lint" | "scene.inspect" | "scene.object_inspect"
        | "scene.validate" | "scene.overlaps" | "spatial.clearance" | "camera.fit"
        | "camera.project" => Requirement::EvaluatedScene,
        "snapshot.save" | "snapshot.diff" | "snapshot.restore" | "snapshot.list" => {
            Requirement::NativeSnapshot
        }
        "asset.import" => Requirement::AssetReader,
        "export.glb" => Requirement::AssetWriter,
        "render.frame" | "render.sequence" | "render.contact_sheet" => Requirement::CyclesJob,
        "cloth.solve" | "fluid.solve" | "rigid.solve" => Requirement::NativeSolver,
        "bake" => Requirement::NativeBake,
        _ => return Err(fallback(format!("{cmd} requires ba-daemon"))),
    };
    let skip_classify = matches!(
        cmd,
        "bake" | "snapshot.list" | "fluid.solve" | "fluid.presets" | "cloth.presets"
    );
    if !skip_classify
        && let Route::CompilerFallback { reason } = route::classify(
            &request,
            &Capabilities {
                verified: Some(verified),
            },
        )?
    {
        return Err(fallback(format!("{cmd} requires {reason:?}")));
    }
    match cmd {
        "session.info" | "session.ping" => {
            if p.as_object().is_none_or(|m| !m.is_empty()) {
                return Err(fallback(format!("{cmd} options require ba-daemon")));
            }
            let mut info = ba_native_script::execute(dir, cmd, p)?;
            if cmd == "session.ping" {
                info["pong"] = json!(true);
            }
            info["cycles_worker"] = worker_status();
            info["protocol"] = json!(ba_protocol::PROTOCOL_VERSION);
            info["stopping"] = json!(false);
            let settings = document::settings(dir)?;
            info["filepath"] = json!(settings["filepath"].as_str().unwrap_or(""));
            info["dirty"] = json!(
                settings["clean_revision"].as_u64().unwrap_or(0)
                    != info["revision"].as_u64().unwrap_or(0)
            );
            Ok(info)
        }
        "session.open" => document::open(dir, p),
        "session.save" => document::save(dir, p),
        "session.reset" => document::reset(dir, p),
        "session.shutdown" => {
            warm::stop(dir);
            document::close(dir)?;
            Ok(json!({"bye":true,"exited":true}))
        }
        "scene.lint" => {
            for (key, value) in p.as_object().context("missing lint parameters")? {
                match key.as_str() {
                    "top" | "profile" | "include_static" | "near_gap_mm" | "fail_on" => (),
                    "frames" if value == 1 || value == "1" || *value == json!([1]) => (),
                    _ => {
                        return Err(fallback(format!(
                            "scene.lint option {key} requires Blender evaluation"
                        )));
                    }
                }
            }
            let blend = document::checkpoint(dir)?;
            ba_core::lint::lint(&blend, p)
        }
        "bake" => {
            let binary = worker()?.ok_or_else(|| fallback("ba-cycles-worker is not installed"))?;
            let blend = document::checkpoint(dir)?;
            ba_core::lightmap::bake(&binary, &blend, p)
        }
        "render.frame" | "render.sequence" => {
            let binary = worker()?.ok_or_else(|| fallback("ba-cycles-worker is not installed"))?;
            let (blend, params, camera) = document::render_job(dir, cmd, p)?;
            let mut value = warm::run(dir, &binary, &blend, cmd, params, camera)?;
            if cmd == "render.sequence"
                && p["detail"] != true
                && let Some(more) = value.get_mut("more")
            {
                let mut detail_params = p.clone();
                detail_params["detail"] = json!(true);
                more["params"] = detail_params;
            }
            Ok(value)
        }
        "scene.inspect" | "scene.object_inspect" | "scene.validate" | "scene.overlaps"
        | "spatial.clearance" | "mesh.compare" | "camera.fit" | "camera.project"
        | "snapshot.save" | "snapshot.diff" | "snapshot.restore" | "snapshot.list"
        | "render.contact_sheet" | "asset.import" | "cloth.presets" | "fluid.presets"
        | "cloth.solve" | "fluid.solve" | "rigid.solve" => ops::dispatch(dir, cmd, p),
        "script.run" => script::run(dir, p),
        _ => ba_native_script::execute(dir, cmd, p),
    }
}

fn directory(g: &Globals) -> PathBuf {
    session::runtime_root(g)
        .join("native")
        .join(format!("session-{}", g.session_name()))
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = tempfile::NamedTempFile::new_in(path.parent().context("missing parent")?)?;
    file.write_all(bytes)?;
    file.as_file().sync_all()?;
    file.persist(path)?;
    Ok(())
}

fn lock(dir: &Path) -> Result<File> {
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.recursive(true).create(dir)?;
    let guard = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir.join("routing.lock"))?;
    guard.lock()?;
    Ok(guard)
}

fn reserved(g: &Globals) -> Result<bool> {
    let root = session::runtime_root(g);
    let name = g.session_name();
    let manager = session::Paths::resolve(g.runtime_dir.as_deref()).manager();
    Ok(manager.read_record(&name).is_some()
        || manager.liveness(&name)?.is_alive()
        || logical::generated(&root, &name).map_err(anyhow::Error::msg)?
        || logical::pending(&root, &name)
            .map_err(anyhow::Error::msg)?
            .is_some()
        || parking::is_parked(&root, &name).map_err(anyhow::Error::msg)?
        || parking::expiry(&root, &name)
            .map_err(anyhow::Error::msg)?
            .is_some())
}

// A failed migration leaves the last native revision authoritative. Never
// retry a possibly executed user mutation or replay a stale .blend on a
// later call after the daemon has become authoritative.
fn handoff(g: &Globals, dir: &Path, reason: &str) -> Result<()> {
    ensure!(
        !g.no_start,
        "--no-start prevents starting ba-daemon for this handoff"
    );
    let name = g.session_name();
    let checkpoint = document::checkpoint(dir)?;
    let mut state = document::selection(dir)?;
    // Use the original clean save only when it is byte-for-byte the
    // checkpoint. Otherwise retain the private copy for the life of the
    // transferred session; never overwrite an edited project file.
    let source = state["settings"]["filepath"].as_str().map(Path::new);
    let clean = state["settings"]["clean_revision"] == state["revision"];
    let path = if let Some(original) = source
        && clean
        && original.is_file()
        && ba_core::studio::equivalent(original, &checkpoint).unwrap_or(false)
    {
        original.to_owned()
    } else {
        let path = dir.join("handoff.blend");
        checkpoint.persist(&path)?;
        path
    };
    let mut manager = session::Paths::resolve(g.runtime_dir.as_deref()).manager();
    ensure!(
        !reserved(g)?,
        "a separate daemon owns {name}; refusing to overwrite its scene"
    );
    if name != ba_supervisor::DEFAULT_SESSION {
        manager.daemon = manager.daemon.env("BAKU_AUTO_SESSION", &name);
    }
    if cfg!(target_os = "macos")
        && state["settings"]["filepath"].is_null()
        && matches!(manager.config.cycles_device.as_str(), "AUTO" | "METAL")
        && std::env::var("BAKU_GPU").as_deref() != Ok("0")
    {
        state["use_gpu"] = json!(true);
    }
    let outcome = manager.ensure_running_outcome(&name)?;
    ensure!(
        outcome.started && outcome.recovery.is_none(),
        "refusing to replace an existing daemon scene"
    );
    let client = outcome.client;
    let transfer = || -> Result<()> {
        ensure!(
            client.ping()?["protocol"] == ba_protocol::PROTOCOL_VERSION,
            "incompatible daemon protocol"
        );
        client.call("session.open", json!({"path":path,"run_scripts":false}))?;
        let restored = client.call(
            "script.run",
            json!({"code":document::RESTORE_SELECTION,"params":state}),
        )?;
        ensure!(
            restored["result"] == state["entities"],
            "checkpoint object count changed"
        );
        remember(g, dir, reason)
    };
    if let Err(error) = transfer() {
        let _ = manager.close_if_own(&name, client.token());
        return Err(error);
    }
    warm::stop(dir);
    document::retire(dir)?;
    Ok(())
}

/// Called only for `ba status` (not every `session.info` RPC).
pub fn daemon_status(g: &Globals, value: &mut Value, resolved: &session::Session) -> Result<()> {
    let mut request = Request::new("scene.inspect", json!({}));
    request.token.clone_from(&resolved.token);
    let scene = client::Client::connect(&resolved.socket_path)
        .and_then(|mut c| c.call(&request))
        .map_err(|e| anyhow::anyhow!(e.message))?
        .result
        .context("missing daemon scene counts")?;
    crate::tasks_cmd::augment_status(g, value).map_err(|e| anyhow::anyhow!(e.message))?;
    value["entities"] = scene["objects_total"].clone();
    value["engine"] = json!("ba-daemon");
    value["libbaku_loaded"] = json!(true);
    value["cycles_worker"] = worker_status();
    value["revision"] = value["command_count"].clone();
    value["subscribers"] = json!(0);
    if g.socket.is_none()
        && let Some(reason) = reason(g)?
    {
        value["fallback_reason"] = json!(reason);
    }
    Ok(())
}

// A name may be reused by another CLI or MCP after shutdown. Bind
// diagnostics to the supervisor generation, never to the name alone.
fn generation(g: &Globals) -> Option<u64> {
    session::Paths::resolve(g.runtime_dir.as_deref())
        .manager()
        .read_record(&g.session_name())
        .map(|r| r.started_at.to_bits())
}

fn remember(g: &Globals, dir: &Path, reason: &str) -> Result<()> {
    write_atomic(
        &dir.join("daemon.reason"),
        &serde_json::to_vec(&json!({"generation":generation(g),"reason":reason}))?,
    )
}

fn reason(g: &Globals) -> Result<Option<String>> {
    let marker = directory(g).join("daemon.reason");
    if !marker.try_exists()? {
        return Ok(None);
    }
    let saved: Value = serde_json::from_slice(&fs::read(marker)?)?;
    if generation(g).is_some_and(|id| Some(id) == saved["generation"].as_u64()) {
        Ok(saved["reason"].as_str().map(str::to_owned))
    } else {
        Ok(None)
    }
}

fn forget(dir: &Path) -> Result<()> {
    for file in ["handoff.blend", "daemon.reason"] {
        let file = dir.join(file);
        if file.try_exists()? {
            fs::remove_file(file)?;
        }
    }
    Ok(())
}

pub fn after_stop(g: &Globals, name: &str, all: bool) -> Result<(), CliError> {
    let clean = || -> Result<()> {
        let root = session::runtime_root(g).join("native");
        if !root.try_exists()? {
            return Ok(());
        }
        for entry in fs::read_dir(root)? {
            let entry = entry?;
            if !entry.file_type()?.is_dir() || !entry.path().join("daemon.reason").is_file() {
                continue;
            }
            let file = entry.file_name();
            let Some(id) = file.to_str().and_then(|s| s.strip_prefix("session-")) else {
                continue;
            };
            if (!all && name != id) || ba_supervisor::validate_session_id(id).is_err() {
                continue;
            }
            let mut selected = g.clone();
            selected.session = Some(id.to_owned());
            let _guard = lock(&entry.path())?;
            if !reserved(&selected)? {
                forget(&entry.path())?;
            }
        }
        Ok(())
    };
    clean().map_err(|e| CliError::internal(e.to_string()))
}

fn route(
    g: &Globals,
    cmd: &str,
    p: &Value,
    status: bool,
    daemon: impl FnOnce() -> i32,
) -> Result<i32> {
    let legacy = |reason: &str| {
        if g.native_strict {
            return Err(fallback(reason));
        }
        Ok(daemon())
    };
    let name = g.session_name();
    if g.socket.is_some() || g.token.is_some() || ba_supervisor::validate_session_id(&name).is_err()
    {
        return legacy("explicit daemon connection or invalid session name");
    }
    let dir = directory(g);
    if !dir.exists()
        && (g.no_start && !g.native || cmd == "session.shutdown" || cmd.starts_with("job."))
    {
        return legacy("no active native session");
    }
    // Unsupported opens must not create a new document or touch a daemon
    // in strict mode.
    if g.native_strict && cmd == "session.open" && !document::can_open(p) {
        return legacy("session.open requires NativeDocument");
    }
    if g.request_key.is_some() && !matches!(cmd, "session.open" | "session.reset") {
        return legacy("--request-key only applies to session.open and session.reset");
    }
    if !dir.join("daemon.reason").exists()
        && !active(&dir)
        && !reserved(g)?
        && !g.legacy_blender
        && !status
        && !g.native
        && cmd == "session.ping"
    {
        return legacy("daemon metadata probe");
    }
    if (status || (cmd == "session.info" && (g.native || !g.no_start)))
        && !dir.join("daemon.reason").exists()
        && !g.legacy_blender
        && !active(&dir)
        && !reserved(g)?
    {
        let scratch = tempfile::tempdir()?;
        let mut info = match execute(scratch.path(), cmd, p) {
            // A digest or producer fingerprint needs the
            // daemon. A disposable probe has no document to transfer first.
            Err(e) if !status && !g.native_strict && e.is::<FallbackRequired>() => {
                return legacy(&e.to_string());
            }
            result => result?,
        };
        info["session_id"] = json!(name);
        if status {
            crate::tasks_cmd::augment_status(g, &mut info)
                .map_err(|e| anyhow::anyhow!(e.message))?;
        } else {
            metadata(scratch.path(), cmd, &mut info)?;
        }
        output::print_json(&info, g.pretty);
        return Ok(0);
    }
    let guard = match lock(&dir) {
        Ok(guard) => guard,
        Err(e) => {
            let error = CliError::connection(format!(
                "cannot lock native session at {}: {e}",
                dir.display()
            ))
            .with_hint(ba_protocol::platform::RUNTIME_DIR_HINT);
            output::print_error(&error, g.pretty);
            return Ok(error.exit);
        }
    };
    let marker = dir.join("daemon.reason");
    let mut migrated = marker.try_exists()?;
    let native = active(&dir);
    let owned = reserved(g)?;
    // A daemon stopped via the administrative CLI or MCP has no live,
    // parked, pending or recoverable record. Its reason belongs to the
    // previous generation, never to a new session reusing the same name.
    if migrated && !native && (!owned || (generation(g).is_some() && reason(g)?.is_none())) {
        forget(&dir)?;
        migrated = false;
    }
    if owned && (migrated || !native) {
        if cmd != "session.shutdown" {
            // Long daemon jobs and their cancellation must remain concurrent.
            drop(guard);
            return legacy("session belongs to ba-daemon");
        }
        let exit = legacy("session belongs to ba-daemon")?;
        if exit == 0 && migrated && !reserved(g)? {
            forget(&dir)?;
        }
        return Ok(exit);
    }
    if owned && native && cmd != "session.shutdown" {
        anyhow::bail!(
            "both a native document and a daemon own {name}; use a fixed socket for the daemon or close it before editing"
        );
    }
    if migrated && native {
        anyhow::bail!("incomplete session handoff; refusing to replay an obsolete checkpoint");
    }
    if cmd.starts_with("job.")
        || (cmd == "session.shutdown" && !native)
        || (g.no_start && !g.native && !native)
    {
        return legacy("attach-only daemon command");
    }
    if !native
        && logical::reserve_name(&session::runtime_root(g), &name).map_err(anyhow::Error::msg)?
    {
        return legacy("reserved generated session");
    }
    if !g.native_strict
        && !g.legacy_blender
        && cmd == "session.open"
        && let Some(path) = p["path"].as_str()
        && path.to_ascii_lowercase().ends_with(".blend")
        && !Path::new(path).try_exists()?
    {
        let error = CliError::not_found(format!("Blend file not found: {path}"));
        output::print_error(&error, g.pretty);
        return Ok(error.exit);
    }
    let result = if g.legacy_blender {
        Err(fallback("legacy Blender explicitly selected"))
    } else if g.request_key.is_some() {
        Err(fallback("keyed session creation requires ba-daemon"))
    } else {
        execute(&dir, cmd, p)
    };
    match result {
        Ok(mut value) => {
            if !status && cmd != "session.shutdown" {
                metadata(&dir, cmd, &mut value)?;
            }
            if matches!(cmd, "session.info" | "session.ping" | "session.shutdown") {
                value["session_id"] = json!(name);
            }
            if status {
                crate::tasks_cmd::augment_status(g, &mut value)
                    .map_err(|e| anyhow::anyhow!(e.message))?;
            }
            output::print_json(&value, g.pretty);
            Ok(if value["ok"] == false {
                ba_mcp::result::EXIT_CHECK_FAILED
            } else {
                0
            })
        }
        Err(e) => {
            let Some(f) = e.downcast_ref::<FallbackRequired>() else {
                return Err(e);
            };
            if g.native_strict {
                return Err(e);
            }
            let reason = format!("{cmd}: {}", f.reason);
            if g.native {
                eprintln!("ba: {reason}. Using ba-daemon.");
            }
            if native && g.no_start {
                let error = CliError::connection(format!("{reason}; --no-start prevents handoff"));
                output::print_error(&error, g.pretty);
                return Ok(error.exit);
            }
            if native {
                handoff(g, &dir, &reason).context("could not transfer native session")?;
            }
            let exit = legacy(&reason)?;
            if cmd == "session.shutdown" && exit == 0 {
                if !reserved(g)? {
                    forget(&dir)?;
                }
            } else if !marker.try_exists()? && reserved(g)? {
                remember(g, &dir, &reason)?;
            }
            Ok(exit)
        }
    }
}

pub fn dispatch(
    g: &Globals,
    cmd: &str,
    p: &Value,
    status: bool,
    daemon: impl FnOnce() -> i32,
) -> i32 {
    match route(g, cmd, p, status, daemon) {
        Ok(exit) => exit,
        Err(error) => {
            if error.is::<ba_supervisor::SupervisorError>() {
                let mapped = session::map_sup_err(
                    error.downcast::<ba_supervisor::SupervisorError>().unwrap(),
                );
                output::print_error(&mapped, g.pretty);
                return mapped.exit;
            }
            let error = match error.downcast_ref::<FallbackRequired>() {
                Some(f) => CliError::new("FallbackRequired", error.to_string())
                    .with_details(json!({"reason":f.reason})),
                None => CliError::new(
                    if cmd == "script.run" {
                        "SCRIPT_ERROR"
                    } else {
                        "VALIDATION_ERROR"
                    },
                    format!("{error:#}"),
                ),
            };
            output::print_error(&error, g.pretty);
            error.exit
        }
    }
}

fn active(dir: &Path) -> bool {
    ["scene.bin", "active", "renderer.json"]
        .iter()
        .any(|file| dir.join(file).is_file())
}

fn sessions(g: &Globals) -> Result<Vec<String>> {
    let root = session::runtime_root(g).join("native");
    if !root.try_exists()? {
        return Ok(vec![]);
    }
    let mut names = Vec::new();
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        if entry.file_type()?.is_dir()
            && let Some(name) = entry
                .file_name()
                .to_str()
                .and_then(|s| s.strip_prefix("session-"))
            && ba_supervisor::validate_session_id(name).is_ok()
            && active(&entry.path())
            && !entry.path().join("daemon.reason").exists()
        {
            names.push(name.to_owned());
        }
    }
    names.sort();
    Ok(names)
}

pub fn list(g: &Globals, mut view: Value) -> Result<Value, CliError> {
    if g.socket.is_none() {
        for name in sessions(g).map_err(|e| CliError::internal(e.to_string()))? {
            if let Some(names) = view["sessions"].as_array_mut() {
                if names.iter().any(|n| n == &name) {
                    continue;
                }
                names.push(json!(name));
            }
            if let Some(entries) = view["entries"].as_array_mut() {
                entries.push(json!({"session":name,"state":"running","engine":"ba-core"}));
            }
        }
    }
    Ok(view)
}

pub fn admin(g: &Globals, operation: &str, name: &str, all: bool) -> Result<Vec<String>, CliError> {
    if !matches!(operation, "stop" | "start" | "restart") {
        return Ok(vec![]);
    }
    let names = if all {
        sessions(g).map_err(|e| CliError::internal(e.to_string()))?
    } else {
        vec![name.to_owned()]
    };
    let mut closed = vec![];
    for name in names {
        if ba_supervisor::validate_session_id(&name).is_err() {
            continue;
        }
        let mut selected = g.clone();
        selected.session = Some(name.clone());
        let dir = directory(&selected);
        if !dir.exists() {
            continue;
        }
        let _guard = lock(&dir).map_err(|e| CliError::connection(e.to_string()))?;
        if !active(&dir) || dir.join("daemon.reason").exists() {
            continue;
        }
        if operation != "stop" {
            return Err(CliError::new(
                "INVALID_STATE",
                format!(
                    "{name} has a native document; use --legacy-blender with the next command to transfer it first"
                ),
            ));
        }
        warm::stop(&dir);
        document::close(&dir).map_err(|e| CliError::internal(e.to_string()))?;
        closed.push(name);
    }
    Ok(closed)
}

// The process is one-shot, but command accounting belongs to the named
// document. Keep volatile fields out of the stable `ba status` projection.
fn metadata(dir: &Path, cmd: &str, value: &mut Value) -> Result<()> {
    let path = dir.join("active");
    let mut counts = if path.try_exists()? {
        serde_json::from_slice::<Value>(&fs::read(&path)?)?
    } else {
        json!({})
    };
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_secs_f64();
    let started = counts["started"].as_f64().unwrap_or(now);
    let last = counts["last"].as_f64().unwrap_or(now);
    let n = counts["count"].as_u64().unwrap_or_default();
    if matches!(cmd, "session.info" | "session.ping") {
        value["uptime_s"] = json!((now - started).max(0.));
        value["idle_seconds"] = json!((now - last).max(0.));
        value["pid"] = json!(std::process::id());
        value["blender_version"] = json!("");
        value["gpu"] = json!({"enabled":value["cycles_worker"]["available"] == true && std::env::var("BAKU_GPU").as_deref()!=Ok("0"),"authoring_enabled":false,"backend":"lazy","cycles_device":"CPU","worker_pid":null});
        if cmd == "session.info" {
            let commands = ba_spec::SpecRegistry::load_all().names();
            value["registered_commands"] = json!(commands.len());
            value["commands"] = json!(commands);
            value["command_count"] = json!(n);
            value["snapshots"] = json!([]);
            value["snapshots_count"] = json!(0);
            value["current_snapshot"] = Value::Null;
            value["build"] = json!({"version":env!("BA_BUILD_VERSION"),"commit":env!("BA_BUILD_COMMIT"),"date":env!("BA_BUILD_DATE"),"lib":"","lib_patch":null});
        }
    }
    counts["started"] = json!(started);
    if cmd != "session.ping" {
        counts["last"] = json!(now);
        counts["count"] = json!(n + 1);
    }
    write_atomic(&path, &serde_json::to_vec(&counts)?)
}
