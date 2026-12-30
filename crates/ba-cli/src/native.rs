//! Worker binary discovery, Cycles device selection, standalone lasso fast-path, and
//! daemon status/info helpers for `ba-cli`.
mod frame;
pub(crate) mod warm;

use crate::{client, error::CliError, output, session};
use anyhow::{Context, Result};
use ba_cli::args::Globals;
use ba_protocol::Request;
use serde_json::{Value, json};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

#[derive(Debug)]
pub struct FallbackRequired {
    pub reason: String,
}

impl std::fmt::Display for FallbackRequired {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FallbackRequired: {}", self.reason)
    }
}

impl std::error::Error for FallbackRequired {}

pub(crate) fn fallback(reason: impl Into<String>) -> anyhow::Error {
    FallbackRequired {
        reason: reason.into(),
    }
    .into()
}

pub(crate) fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = tempfile::NamedTempFile::new_in(path.parent().context("missing parent")?)?;
    file.write_all(bytes)?;
    file.as_file().sync_all()?;
    file.persist(path)?;
    Ok(())
}

fn worker() -> Result<Option<PathBuf>> {
    let exe = format!("ba-cycles-worker{}", std::env::consts::EXE_SUFFIX);
    let path = std::env::var_os("PATH").unwrap_or_default();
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
        probe_worker_binary(binary)?;
    }
    Ok(candidate)
}

fn worker_probe_cache_file() -> PathBuf {
    std::env::var_os("BAKU_RUNTIME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(ba_protocol::platform::runtime_dir)
        .join("cycles-worker-probe.json")
}

fn worker_stamp(binary: &Path) -> Option<(u64, String)> {
    let meta = match fs::metadata(binary) {
        Ok(meta) => meta,
        Err(error) => {
            eprintln!(
                "ba: warning: could not read metadata for {}: {error}",
                binary.display()
            );
            return None;
        }
    };
    let time = match meta.modified() {
        Ok(time) => time,
        Err(error) => {
            eprintln!(
                "ba: warning: could not read modification time for {}: {error}",
                binary.display()
            );
            return None;
        }
    };
    let mtime = match time.duration_since(std::time::UNIX_EPOCH) {
        Ok(duration) => duration.as_nanos().to_string(),
        Err(error) => {
            eprintln!(
                "ba: warning: worker {} timestamp precedes the Unix epoch: {error}",
                binary.display()
            );
            return None;
        }
    };
    Some((meta.len(), mtime))
}

fn read_worker_cache(binary: &Path) -> Option<Value> {
    let (size, mtime) = worker_stamp(binary)?;
    let cache_file = worker_probe_cache_file();
    let raw = match fs::read(&cache_file) {
        Ok(raw) => raw,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return None,
        Err(error) => {
            eprintln!(
                "ba: warning: could not read {}: {error}",
                cache_file.display()
            );
            return None;
        }
    };
    let cached: Value = match serde_json::from_slice(&raw) {
        Ok(cached) => cached,
        Err(error) => {
            eprintln!(
                "ba: warning: ignoring invalid {}: {error}",
                cache_file.display()
            );
            return None;
        }
    };
    let path_str = binary.to_string_lossy();
    (cached["path"].as_str() == Some(path_str.as_ref())
        && cached["size"].as_u64() == Some(size)
        && cached["mtime_ns"].as_str() == Some(mtime.as_str()))
    .then_some(cached)
}

fn cached_worker_devices(binary: &Path) -> Option<Vec<String>> {
    let cached = read_worker_cache(binary)?;
    let entries = cached.get("devices")?.as_array()?;
    let mut devices = Vec::with_capacity(entries.len());
    for entry in entries {
        let device = entry.as_str()?;
        devices.push(device.to_ascii_uppercase());
    }
    (!devices.is_empty()).then_some(devices)
}

fn detect_worker_devices(binary: &Path) -> Vec<String> {
    let mut cmd = std::process::Command::new(binary);
    ba_protocol::platform::suppress_console_window(&mut cmd);
    let output = match cmd.arg("--list-devices").output() {
        Ok(output) => output,
        Err(error) => {
            eprintln!(
                "ba: warning: could not run {} --list-devices: {error}; assuming CPU",
                binary.display()
            );
            return vec!["CPU".to_owned()];
        }
    };
    if !output.status.success() {
        return vec!["CPU".to_owned()];
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let devices: Vec<String> = match stdout
        .lines()
        .find_map(|line| line.trim().strip_prefix("devices="))
    {
        Some(list) => list
            .split(',')
            .map(str::trim)
            .filter(|device| !device.is_empty())
            .map(str::to_ascii_uppercase)
            .collect(),
        None => Vec::new(),
    };
    if devices.is_empty() {
        vec!["CPU".to_owned()]
    } else {
        devices
    }
}

/// Cycles backends the worker binary reports through --list-devices.
pub(crate) fn worker_devices(binary: &Path) -> Vec<String> {
    if let Some(devices) = cached_worker_devices(binary) {
        return devices;
    }
    if let Err(error) = probe_worker_binary(binary) {
        eprintln!(
            "ba: warning: could not probe {} for Cycles devices: {error:#}; using CPU",
            binary.display()
        );
    }
    cached_worker_devices(binary).unwrap_or_else(|| detect_worker_devices(binary))
}

/// Resolves AUTO/GPU (or an omitted device) to the best worker backend
/// available on this platform, keeping explicit selections unchanged.
pub(crate) fn resolve_cycles_device(binary: &Path, requested: Option<&str>) -> String {
    let requested = requested
        .map(str::trim)
        .unwrap_or("AUTO")
        .to_ascii_uppercase();
    match requested.as_str() {
        "CPU" => return "CPU".to_owned(),
        "METAL" | "OPTIX" | "CUDA" | "HIP" | "ONEAPI" => return requested,
        "AUTO" | "GPU" | "" => {}
        _ => {
            return requested;
        }
    }
    if std::env::var("BAKU_GPU").as_deref() == Ok("0") {
        return "CPU".to_owned();
    }
    let available = worker_devices(binary);
    let priority: &[&str] = if cfg!(target_os = "macos") {
        &["METAL"]
    } else {
        &["OPTIX", "CUDA", "HIP", "ONEAPI"]
    };
    for backend in priority {
        if available
            .iter()
            .any(|device| device.eq_ignore_ascii_case(backend))
        {
            return (*backend).to_owned();
        }
    }
    "CPU".to_owned()
}

fn probe_worker_binary(binary: &Path) -> Result<()> {
    let cache_file = worker_probe_cache_file();
    let path_str = binary.to_string_lossy();
    if let Some(cached) = read_worker_cache(binary)
        && cached
            .get("devices")
            .and_then(Value::as_array)
            .is_some_and(|devices| !devices.is_empty())
    {
        if cached["ok"] == true {
            return Ok(());
        }
        if let Some(err) = cached["error"].as_str() {
            anyhow::bail!("{err}");
        }
    }
    let mut probe_cmd = std::process::Command::new(binary);
    ba_protocol::platform::suppress_console_window(&mut probe_cmd);
    let probe = probe_cmd
        .args(["--version", "--features"])
        .output()
        .with_context(|| format!("probing {}", binary.display()));
    let (verdict, devices): (Result<(), String>, Vec<String>) = match probe {
        Ok(out) => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let features = stdout
                .lines()
                .find_map(|line| line.strip_prefix("features="))
                .unwrap_or_default();
            if out.status.success()
                && ["aovs", "bake", "serve"]
                    .iter()
                    .all(|key| features.split(',').any(|v| v == *key))
            {
                (Ok(()), detect_worker_devices(binary))
            } else {
                (
                    Err(format!(
                        "incompatible ba-cycles-worker at {}: expected --version --features with aovs,bake,serve; update the worker or set BA_CYCLES_WORKER",
                        binary.display()
                    )),
                    vec!["CPU".to_owned()],
                )
            }
        }
        Err(e) => (Err(format!("{e:#}")), vec!["CPU".to_owned()]),
    };
    if let Some((size, mtime)) = worker_stamp(binary)
        && cache_file.parent().is_some_and(Path::is_dir)
    {
        let record = match &verdict {
            Ok(()) => {
                json!({"path": path_str, "size": size, "mtime_ns": mtime, "ok": true, "devices": &devices})
            }
            Err(err) => {
                json!({"path": path_str, "size": size, "mtime_ns": mtime, "ok": false, "error": err, "devices": &devices})
            }
        };
        match serde_json::to_vec(&record)
            .map_err(anyhow::Error::from)
            .and_then(|bytes| write_atomic(&cache_file, &bytes))
        {
            Ok(()) => {}
            Err(error) => eprintln!(
                "ba: warning: could not write {}: {error:#}",
                cache_file.display()
            ),
        }
    }
    verdict.map_err(anyhow::Error::msg)
}

pub(crate) fn worker_status() -> Value {
    match worker() {
        Ok(Some(path)) => json!({"available":true,"path":path,"mode":"serve"}),
        Ok(None) => json!({"available":false,"path":null,"mode":"unavailable"}),
        Err(e) => {
            json!({"available":false,"path":null,"mode":"unavailable","error":format!("{e:#}")})
        }
    }
}

pub fn bake_spec() -> ba_spec::CommandSpec {
    let mut spec = ba_spec::SpecRegistry::find_command("bake.cycles")
        .expect("bake.cycles spec");
    spec.name = "bake".into();
    spec
}

/// Whether the daemon loaded an external engine library.
fn library_loaded(info: &Value) -> bool {
    match info.get("build") {
        Some(build) => {
            build["lib"].as_str().is_none_or(|lib| !lib.is_empty()) || !build["lib_patch"].is_null()
        }
        None => info["libbaku_loaded"] != false,
    }
}

pub fn daemon_info(value: &mut Value) {
    if value.is_object() {
        value["libbaku_loaded"] = json!(library_loaded(value));
    }
}

pub fn daemon_status(g: &Globals, value: &mut Value, resolved: &session::Session) -> Result<()> {
    if value.get("entities").is_none() {
        let mut request = Request::new("scene.inspect", json!({}));
        request.token.clone_from(&resolved.token);
        let scene = client::Client::connect(&resolved.socket_path)
            .and_then(|mut c| c.call(&request))
            .map_err(|e| anyhow::anyhow!(e.message))?
            .result
            .context("missing daemon scene counts")?;
        value["entities"] = scene["objects_total"].clone();
    }
    crate::tasks_cmd::augment_status(g, value).map_err(|e| anyhow::anyhow!(e.message))?;
    value["engine"] = json!("ba-daemon");
    value["libbaku_loaded"] = json!(library_loaded(value));
    value["cycles_worker"] = worker_status();
    value["revision"] = value["command_count"].clone();
    value["subscribers"] = json!(0);
    Ok(())
}

pub fn handoff_core_session_to_daemon(
    _g: &Globals,
    _session_name: &str,
    _reason: &str,
) -> Result<(), CliError> {
    Ok(())
}

#[cfg(feature = "farm")]
pub(crate) fn handoff_to_daemon_if_native(
    _g: &Globals,
    _reason: &str,
) -> Result<(), CliError> {
    Ok(())
}

pub fn list(_g: &Globals, view: Value) -> Result<Value, CliError> {
    Ok(view)
}

pub fn admin(_g: &Globals, _operation: &str, _name: &str, _all: bool) -> Result<Vec<String>, CliError> {
    Ok(vec![])
}

pub fn after_stop(_g: &Globals, _name: &str, _all: bool) -> Result<(), CliError> {
    Ok(())
}

pub fn dispatch(
    g: &Globals,
    cmd: &str,
    p: &Value,
    _status: bool,
    daemon: impl FnOnce() -> i32,
) -> i32 {
    let standalone_lasso = cmd == "spatial.lasso" && !g.daemon && g.request_key.is_none() && {
        if p["scene"].as_str().is_some_and(|s| !s.trim().is_empty()) {
            true
        } else if !g.has_explicit_session() {
            let sidecar_has_scene = |path: &Path| -> bool {
                std::fs::read(path)
                    .ok()
                    .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
                    .and_then(|v| {
                        v.get("scene_path")
                            .and_then(Value::as_str)
                            .map(|s| !s.trim().is_empty())
                    })
                    .unwrap_or(false)
            };
            match p.get("cam_meta") {
                Some(Value::Object(map)) => map
                    .get("scene_path")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.trim().is_empty()),
                Some(Value::String(s)) if !s.trim().is_empty() => sidecar_has_scene(Path::new(s)),
                _ => p["image"]
                    .as_str()
                    .and_then(|img| ba_core::cam_sidecar::discover_cam_sidecar(Path::new(img)))
                    .is_some_and(|sc| sidecar_has_scene(&sc)),
            }
        } else {
            false
        }
    };
    if standalone_lasso {
        return match ba_core::lasso::run_standalone_lasso(p, None) {
            Ok(value) => {
                output::print_json(&value, g.pretty);
                0
            }
            Err(err) => {
                let mut cli_err = CliError::new(err.code.as_str(), err.message);
                if let Some(hint) = err.fix_hint {
                    cli_err = cli_err.with_hint(hint);
                }
                if let Some(details) = err.details {
                    cli_err = cli_err.with_details(details);
                }
                output::print_error(&cli_err, g.pretty);
                cli_err.exit
            }
        };
    }
    if g.native_strict {
        let reason = format!("{cmd} requires ba-daemon");
        let error = CliError::new("FallbackRequired", format!("FallbackRequired: {reason}"))
            .with_details(json!({"reason": reason}));
        output::print_error(&error, g.pretty);
        return error.exit;
    }
    daemon()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| (*item).to_string()).collect()
    }

    #[test]
    fn bake_spec_accepts_all_bake_types_and_541_flags() {
        let spec = bake_spec();
        assert_eq!(spec.name, "bake");
        for ty in [
            "COMBINED",
            "DIFFUSE",
            "GLOSSY",
            "TRANSMISSION",
            "AO",
            "SHADOW",
            "EMIT",
            "ENVIRONMENT",
            "NORMAL",
            "ROUGHNESS",
            "UV",
            "POSITION",
        ] {
            let params = ba_cli::params::coerce_params(
                &spec,
                &tokens(&["--object", "Hero", "--path", "hero.exr", "--type", ty]),
            )
            .unwrap_or_else(|error| panic!("{ty}: {}", error.message));
            assert_eq!(params["type"], ty);
        }
        let raw = tokens(&[
            "--object",
            "Hero",
            "--path",
            "hero_lightmap.png",
            "--type",
            "POSITION",
            "--resolution",
            "2048",
            "--width",
            "4096",
            "--height",
            "2048",
            "--samples",
            "64",
            "--margin",
            "16",
            "--margin-type",
            "ADJACENT_FACES",
            "--normal-space",
            "TANGENT",
            "--normal-r",
            "POS_X",
            "--normal-g",
            "NEG_Y",
            "--normal-b",
            "POS_Z",
            "--normal-swizzle",
            "POS_X,NEG_Y,POS_Z",
            "--material-slots",
            "0,1",
            "--pass-filter",
            "DIRECT,INDIRECT,COLOR,DIFFUSE,GLOSSY,TRANSMISSION,EMIT",
            "--selected-to-active",
            "--sources",
            "High,HighDetail",
            "--use-cage",
            "--cage-object",
            "Cage",
            "--cage-extrusion",
            "0.05",
            "--max-ray-distance",
            "0.2",
            "--uv-map",
            "UVMap",
            "--format",
            "png8",
            "--image-name",
            "hero_lightmap",
            "--frame",
            "1",
            "--device",
            "CPU",
        ]);
        let normalized = ba_cli::args::normalize_bake_tokens(&raw, true);
        let params = ba_cli::params::coerce_params(&spec, &normalized)
            .unwrap_or_else(|error| panic!("541 bake flags: {}", error.message));
        assert_eq!(params["type"], "POSITION");
        assert_eq!(params["width"], 4096);
        assert_eq!(params["height"], 2048);
        assert_eq!(params["margin"], 16);
        assert_eq!(params["margin_type"], "ADJACENT_FACES");
        assert_eq!(params["normal_space"], "TANGENT");
        assert_eq!(params["normal_r"], "POS_X");
        assert_eq!(params["normal_g"], "NEG_Y");
        assert_eq!(params["normal_b"], "POS_Z");
        assert_eq!(params["normal_swizzle"], "POS_X,NEG_Y,POS_Z");
        assert_eq!(params["material_slots"], serde_json::json!([0, 1]));
        assert_eq!(
            params["pass_filter"],
            serde_json::json!([
                "DIRECT",
                "INDIRECT",
                "COLOR",
                "DIFFUSE",
                "GLOSSY",
                "TRANSMISSION",
                "EMIT"
            ])
        );
        assert_eq!(
            params["use_selected_to_active"],
            serde_json::json!(true)
        );
        assert_eq!(
            params["source_objects"],
            serde_json::json!(["High", "HighDetail"])
        );
        assert_eq!(params["use_cage"], serde_json::json!(true));
        assert_eq!(params["cage_object"], "Cage");
        assert_eq!(params["cage_extrusion"], 0.05);
        assert_eq!(params["max_ray_distance"], 0.2);
        assert_eq!(params["uv_map"], "UVMap");
        assert_eq!(params["format"], "png8");
        assert_eq!(params["image_name"], "hero_lightmap");
        assert_eq!(params["frame"], 1);
        assert_eq!(params["device"], "CPU");
    }
}