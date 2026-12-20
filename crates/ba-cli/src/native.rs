//! A named session has exactly one owner. Hold the routing lock across a
//! native transaction or migration, including the triggering daemon call.
//! The script host takes its own writer.lock inside this critical section.
mod document;
mod frame;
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

fn worker() -> Option<PathBuf> {
    let exe = format!("ba-cycles-worker{}", std::env::consts::EXE_SUFFIX);
    [
        std::env::var_os("BA_CYCLES_WORKER").map(PathBuf::from),
        std::env::current_exe().ok().map(|p| p.with_file_name(&exe)),
        std::env::home_dir().map(|p| p.join(".local/share/baku/current/bin").join(&exe)),
    ]
    .into_iter()
    .flatten()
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
    .and_then(|p| std::path::absolute(p).ok())
}

fn worker_status() -> Value {
    let path = worker();
    json!({"available":path.is_some(),"path":path,"mode":if path.is_some() {"serve"} else {"unavailable"}})
}

// This is a CLI-only lightmap job. bake.maps is a different (high-to-low
// projection) operation; never reinterpret one as the other on fallback.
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
    let mut request = Request::new(cmd, p.clone());
    request.extensions = ba_ext::env_extensions_project().map(|p| p.display().to_string());
    let verified = match cmd {
        "session.info" | "session.ping" | "session.reset" => Requirement::Lifecycle,
        "session.open" | "session.save" => Requirement::NativeDocument,
        "session.shutdown" => Requirement::Control,
        "script.run" => Requirement::PureScript,
        "mesh.boolean" => Requirement::SampledGeometry,
        "mesh.from_buffers" => Requirement::MeshStack,
        "mesh.inspect" | "scene.lint" => Requirement::EvaluatedScene,
        "export.glb" => Requirement::AssetWriter,
        "render.frame" | "render.sequence" => Requirement::CyclesJob,
        "bake" => Requirement::NativeBake,
        _ => return Err(fallback(format!("{cmd} requires ba-daemon"))),
    };
    if cmd != "bake"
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
        "render.frame" | "render.sequence" | "bake" => {
            let binary = worker().ok_or_else(|| fallback("ba-cycles-worker is not installed"))?;
            let blend = document::checkpoint(dir)?;
            if cmd == "bake" {
                ba_core::lightmap::bake(&binary, &blend, p)
            } else {
                warm::run(dir, &binary, &blend, cmd, document::render_params(dir, p)?)
            }
        }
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
    let state = document::selection(dir)?;
    let mut manager = session::Paths::resolve(g.runtime_dir.as_deref()).manager();
    ensure!(
        !reserved(g)?,
        "a separate daemon owns {name}; refusing to overwrite its scene"
    );
    if name != ba_supervisor::DEFAULT_SESSION {
        manager.daemon = manager.daemon.env("BAKU_AUTO_SESSION", &name);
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
        client.call(
            "session.open",
            json!({"path":checkpoint.to_path_buf(),"run_scripts":false}),
        )?;
        let restored = client.call(
            "script.run",
            json!({"code":document::RESTORE_SELECTION,"params":state}),
        )?;
        ensure!(
            restored["result"] == state["entities"],
            "checkpoint object count changed"
        );
        write_atomic(&dir.join("daemon.reason"), reason.as_bytes())
    };
    if let Err(error) = transfer() {
        let _ = manager.close_if_own(&name, client.token());
        return Err(error);
    }
    warm::stop(dir);
    fs::remove_file(dir.join("scene.bin"))?;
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
        && let Ok(reason) = fs::read_to_string(directory(g).join("daemon.reason"))
    {
        value["fallback_reason"] = json!(reason);
    }
    Ok(())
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
    let scene = dir.join("scene.bin");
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
    let migrated = marker.try_exists()?;
    let native = scene.try_exists()?;
    let owned = reserved(g)?;
    // A daemon stopped via the administrative CLI or MCP has no live,
    // parked, pending or recoverable record. Its reason belongs to the
    // previous generation, never to a new session reusing the same name.
    if migrated && !owned && !native {
        fs::remove_file(&marker)?;
    }
    if owned && (migrated || !native) {
        if cmd != "session.shutdown" {
            // Long daemon jobs and their cancellation must remain concurrent.
            drop(guard);
            return legacy("session belongs to ba-daemon");
        }
        let exit = legacy("session belongs to ba-daemon")?;
        if exit == 0 && migrated {
            fs::remove_file(marker)?;
        }
        return Ok(exit);
    }
    if migrated && native {
        anyhow::bail!("incomplete session handoff; refusing to replay an obsolete checkpoint");
    }
    if cmd.starts_with("job.")
        || (cmd == "session.shutdown" && !scene.try_exists()?)
        || (g.no_start && !g.native && !scene.try_exists()?)
    {
        return legacy("attach-only daemon command");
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
            eprintln!("ba: {reason}. Using ba-daemon.");
            if native {
                handoff(g, &dir, &reason).context("could not transfer native session")?;
            }
            let exit = legacy(&reason)?;
            if cmd == "session.shutdown" && exit == 0 {
                if marker.try_exists()? {
                    fs::remove_file(marker)?;
                }
            } else if !marker.try_exists()? && reserved(g)? {
                write_atomic(&marker, reason.as_bytes())?;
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
