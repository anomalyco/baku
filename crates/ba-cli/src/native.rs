//! A named session has exactly one owner, recorded in its store. Hold the
//! routing lock across an in-process transaction or a move to ba-daemon,
//! including the daemon call that triggered it. The script host takes its
//! own writer.lock inside this critical section.
mod document;
mod frame;
mod ops;
mod script;
mod spatial;
mod store;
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
    let output = match std::process::Command::new(binary)
        .arg("--list-devices")
        .output()
    {
        Ok(output) => output,
        Err(error) => {
            eprintln!(
                "ba: warning: could not run {} --list-devices: {error}; assuming CPU",
                binary.display()
            );
            return vec!["CPU".to_owned()];
        }
    };
    // Older workers do not implement --list-devices (and may exit non-zero or
    // print nothing); they only run on CPU unless a device is named explicitly.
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
    let probe = std::process::Command::new(binary)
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

fn worker_status() -> Value {
    match worker() {
        Ok(Some(path)) => json!({"available":true,"path":path,"mode":"serve"}),
        Ok(None) => json!({"available":false,"path":null,"mode":"unavailable"}),
        Err(e) => {
            json!({"available":false,"path":null,"mode":"unavailable","error":format!("{e:#}")})
        }
    }
}

const NO_WORKER: &str =
    "no ba-cycles-worker is installed for the CLI; the render requires ba-daemon";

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
            "type":{"type":"string","enum":["COMBINED","DIFFUSE","GLOSSY","TRANSMISSION","EMIT","NORMAL","AO","ROUGHNESS","SHADOW","UV","ENVIRONMENT"]},
            "resolution":{"type":"integer","minimum":1,"maximum":4096},
            "width":{"type":"integer","minimum":1,"maximum":16384},
            "height":{"type":"integer","minimum":1,"maximum":16384},
            "samples":{"type":"integer","minimum":1,"maximum":65536},
            "margin":{"type":"integer","minimum":0,"maximum":16384},
            "device":{"type":"string","enum":["AUTO","GPU","CPU","METAL","OPTIX","CUDA","HIP","ONEAPI"]},
            "pass_filter":{"anyOf":[{"type":"string"},{"type":"array","items":{"type":"string","enum":["DIRECT","INDIRECT","COLOR"]}}]},
            "pass_direct":{"type":"boolean"},
            "pass_indirect":{"type":"boolean"},
            "pass_color":{"type":"boolean"},
            "uv_map":{"type":"string","minLength":1},
            "uv_layer":{"type":"string","minLength":1},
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
            "an edit project requires ba-daemon for scene checkout and lineage validation",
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
        "mesh.inspect"
        | "scene.lint"
        | "scene.inspect"
        | "scene.object_inspect"
        | "scene.validate"
        | "scene.overlaps"
        | "spatial.clearance"
        | "spatial.lasso"
        | "camera.fit"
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
        return Err(fallback(format!("{cmd} requires ba-daemon ({reason:?})")));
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
                            "scene.lint option {key} requires ba-daemon"
                        )));
                    }
                }
            }
            let blend = document::checkpoint(dir)?;
            ba_core::lint::lint(&blend, p)
        }
        "bake" => {
            let binary = worker()?.ok_or_else(|| fallback(NO_WORKER))?;
            let blend = document::checkpoint(dir)?;
            let mut params = p.clone();
            let requested = params["device"].as_str().map(str::to_owned);
            if requested.as_deref().is_none_or(|device| {
                matches!(
                    device.trim().to_ascii_uppercase().as_str(),
                    "AUTO" | "GPU" | ""
                )
            }) {
                params["device"] = json!(resolve_cycles_device(&binary, requested.as_deref()));
            }
            ba_core::lightmap::bake(&binary, &blend, &params)
        }
        "render.frame" | "render.sequence" => {
            let binary = worker()?.ok_or_else(|| fallback(NO_WORKER))?;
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
        "scene.inspect"
        | "scene.object_inspect"
        | "scene.validate"
        | "scene.overlaps"
        | "spatial.clearance"
        | "spatial.lasso"
        | "mesh.compare"
        | "camera.fit"
        | "camera.project"
        | "snapshot.save"
        | "snapshot.diff"
        | "snapshot.restore"
        | "snapshot.list"
        | "render.contact_sheet"
        | "asset.import"
        | "cloth.presets"
        | "fluid.presets"
        | "cloth.solve"
        | "fluid.solve"
        | "rigid.solve" => ops::dispatch(dir, cmd, p),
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

fn status_snapshot_path(dir: &Path) -> PathBuf {
    let name = dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("session");
    dir.parent()
        .unwrap_or(dir)
        .join(format!(".{name}.status.json"))
}

struct ActiveStatusGuard(PathBuf);

impl Drop for ActiveStatusGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn try_lock(dir: &Path) -> Result<Option<File>> {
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
    match guard.try_lock() {
        Ok(()) => Ok(Some(guard)),
        Err(fs::TryLockError::WouldBlock) => Ok(None),
        Err(fs::TryLockError::Error(e)) => Err(e.into()),
    }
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

fn write_active_core_status(
    dir: &Path,
    session_name: &str,
    running_cmd: &str,
) -> Option<ActiveStatusGuard> {
    let mut info = execute(dir, "session.info", &json!({})).ok()?;
    let _ = metadata_readonly(dir, &mut info);
    info["session_id"] = json!(session_name);
    info["idle_seconds"] = json!(0.0);
    info["running"] = json!({ "command": running_cmd });
    let snap = status_snapshot_path(dir);
    let bytes = serde_json::to_vec(&info).ok()?;
    write_atomic(&snap, &bytes).ok()?;
    Some(ActiveStatusGuard(snap))
}

fn iso_utc(epoch: f64) -> String {
    let secs = epoch.floor() as i64;
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        year,
        month,
        day,
        sod / 3_600,
        (sod % 3_600) / 60,
        sod % 60
    )
}

fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = mp + if mp < 10 { 3 } else { -9 };
    let year = year + i64::from(month <= 2);
    (year, month as u32, day as u32)
}

fn native_snapshot_rows(dir: &Path) -> Result<(Vec<Value>, Option<String>)> {
    let listed = execute(dir, "snapshot.list", &json!({}))?;
    let names: Vec<String> = listed["snapshots"]
        .as_array()
        .context("snapshot.list result is missing its snapshots array")?
        .iter()
        .map(|entry| {
            entry
                .as_str()
                .map(str::to_owned)
                .context("snapshot.list returned a non-string snapshot name")
        })
        .collect::<Result<_>>()?;
    let live_path = dir.join("scene.bin");
    let live = match fs::read(&live_path) {
        Ok(bytes) => Some(bytes),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => {
            return Err(error).with_context(|| format!("reading {}", live_path.display()));
        }
    };
    let snap_dir = dir.join("snapshots");
    let mut rows = Vec::with_capacity(names.len());
    for name in names {
        let summary_path = snap_dir.join(format!("{name}.json"));
        let summary_bytes = fs::read(&summary_path)
            .with_context(|| format!("reading snapshot summary {}", summary_path.display()))?;
        let summary: Value = serde_json::from_slice(&summary_bytes)
            .with_context(|| format!("parsing snapshot summary {}", summary_path.display()))?;
        let json_meta = fs::metadata(&summary_path)
            .with_context(|| format!("reading metadata {}", summary_path.display()))?;
        let modified = json_meta
            .modified()
            .with_context(|| format!("reading modification time {}", summary_path.display()))?;
        let since_epoch = modified
            .duration_since(std::time::UNIX_EPOCH)
            .with_context(|| format!("snapshot {name} time precedes the Unix epoch"))?;
        let bin_path = snap_dir.join(format!("{name}.bin"));
        let bin_meta = match fs::metadata(&bin_path) {
            Ok(meta) => Some(meta),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
            Err(error) => {
                return Err(error)
                    .with_context(|| format!("reading metadata {}", bin_path.display()));
            }
        };
        let bytes = bin_meta.as_ref().map_or(json_meta.len(), |meta| meta.len());
        let matches_live = match (&live, &bin_meta) {
            (Some(live), Some(meta)) if meta.len() == live.len() as u64 => {
                let bin = fs::read(&bin_path)
                    .with_context(|| format!("reading snapshot {}", bin_path.display()))?;
                bin == *live
            }
            _ => false,
        };
        let object_count = summary["parts"]
            .as_object()
            .map_or(0, |parts| parts.len() as u64);
        rows.push((
            since_epoch.as_nanos(),
            name,
            iso_utc(since_epoch.as_secs_f64()),
            bytes,
            object_count,
            matches_live,
        ));
    }
    rows.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let current = rows
        .iter()
        .rev()
        .find(|row| row.5)
        .or_else(|| rows.last())
        .map(|row| row.1.clone());
    let snapshots = rows
        .into_iter()
        .map(|(_, name, created_at, bytes, object_count, _)| {
            let current_row = current.as_deref() == Some(name.as_str());
            json!({
                "name": name,
                "note": Value::Null,
                "created_at": created_at,
                "bytes": bytes,
                "object_count": object_count,
                "current": current_row,
            })
        })
        .collect();
    Ok((snapshots, current))
}

fn session_gpu(value: &Value) -> Value {
    let gpu_allowed = std::env::var("BAKU_GPU").as_deref() != Ok("0");
    let cycles_device = if gpu_allowed {
        match worker() {
            Ok(Some(binary)) => resolve_cycles_device(&binary, Some("AUTO")),
            Ok(None) => "CPU".to_owned(),
            Err(error) => {
                eprintln!(
                    "ba: warning: cannot probe ba-cycles-worker for the session's Cycles device: {error:#}"
                );
                "CPU".to_owned()
            }
        }
    } else {
        "CPU".to_owned()
    };
    json!({
        "enabled": value["cycles_worker"]["available"] == true && gpu_allowed,
        "authoring_enabled": false,
        "backend": "lazy",
        "cycles_device": cycles_device,
        "worker_pid": null
    })
}

fn session_base_metadata(value: &mut Value) -> Result<()> {
    value["blender_version"] = json!("5.3.0");
    let gpu = session_gpu(value);
    value["gpu"] = gpu;
    Ok(())
}

fn session_snapshot_metadata(dir: &Path, value: &mut Value) {
    match native_snapshot_rows(dir) {
        Ok((snapshots, current)) => {
            value["snapshots_count"] = json!(snapshots.len());
            value["snapshots"] = json!(snapshots);
            value["current_snapshot"] = json!(current);
        }
        Err(error) => {
            value["snapshots"] = json!([]);
            value["snapshots_count"] = json!(0);
            value["current_snapshot"] = Value::Null;
            eprintln!(
                "ba: warning: could not list snapshots for {}: {error:#}",
                dir.display()
            );
        }
    }
}

fn metadata_readonly(dir: &Path, value: &mut Value) -> Result<()> {
    let counts = store::accounting(dir)?;
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_secs_f64();
    let started = counts["started"].as_f64().unwrap_or(now);
    let last = counts["last"].as_f64().unwrap_or(now);
    let n = counts["count"].as_u64().unwrap_or_default();
    value["uptime_s"] = json!((now - started).max(0.));
    value["idle_seconds"] = json!((now - last).max(0.));
    value["pid"] = json!(std::process::id());
    session_base_metadata(value)?;
    let commands = ba_spec::SpecRegistry::load_all().names();
    value["registered_commands"] = json!(commands.len());
    value["commands"] = json!(commands);
    value["command_count"] = json!(n);
    session_snapshot_metadata(dir, value);
    value["build"] = json!({
        "version": env!("BA_BUILD_VERSION"),
        "commit": env!("BA_BUILD_COMMIT"),
        "date": env!("BA_BUILD_DATE"),
        "lib": "",
        "lib_patch": null
    });
    Ok(())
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

// The daemon is started on this store's document, and becomes the owner in
// one step: the owner record. A failure before it leaves the in-process
// document authoritative and no daemon behind; after it, that document is
// obsolete. Never retry a possibly executed user mutation or replay a stale
// checkpoint on a later call.
fn move_to_daemon(g: &Globals, dir: &Path, reason: &str) -> Result<()> {
    ensure!(
        !g.no_start,
        "--no-start prevents starting ba-daemon for this session"
    );
    let name = g.session_name();
    let checkpoint = document::checkpoint(dir)?;
    let mut state = document::selection(dir)?;
    // Use the original clean save only when it is byte-for-byte the
    // checkpoint. Otherwise the checkpoint is the store's document for the
    // life of the daemon's session; never overwrite an edited project file.
    let source = state["settings"]["filepath"].as_str().map(Path::new);
    let clean = state["settings"]["clean_revision"] == state["revision"];
    let stored = dir.join(store::DOCUMENT);
    let path = if let Some(original) = source
        && clean
        && original.is_file()
        && ba_core::studio::equivalent(original, &checkpoint).unwrap_or(false)
    {
        original.to_owned()
    } else {
        checkpoint.persist(&stored)?;
        stored.clone()
    };
    let mut manager = session::Paths::from_globals(g).manager();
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
    let start = || -> Result<()> {
        ensure!(
            !reserved(g)?,
            "a separate daemon owns {name}; refusing to overwrite its scene"
        );
        let outcome = manager.ensure_running_outcome(&name)?;
        ensure!(
            outcome.started && outcome.recovery.is_none(),
            "refusing to replace an existing daemon scene"
        );
        let client = outcome.client;
        let open = || -> Result<()> {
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
            store::assign(
                dir,
                &store::Daemon {
                    generation: generation(g),
                    reason: reason.to_owned(),
                    document: Some(path.clone()),
                },
            )
        };
        open().inspect_err(|_| {
            let _ = manager.close_if_own(&name, client.token());
        })
    };
    if let Err(error) = start() {
        if stored.try_exists()? {
            fs::remove_file(&stored)?;
        }
        return Err(error);
    }
    retire(dir)
}

/// Moves an in-process session to ba-daemon before a daemon-only operation,
/// preserving the exact in-process scene and the store's owner record.
pub fn handoff_core_session_to_daemon(
    g: &Globals,
    session_name: &str,
    reason: &str,
) -> Result<(), CliError> {
    let mut selected = g.clone();
    selected.session = Some(session_name.to_owned());
    selected.no_start = false;
    let dir = directory(&selected);
    if !dir.exists() {
        return Ok(());
    }
    let _guard = lock(&dir).map_err(|e| CliError::connection(e.to_string()))?;
    let owner = store::owner(&dir).map_err(|e| CliError::internal(e.to_string()))?;
    if owner != store::Owner::Core {
        return Ok(());
    }
    if g.native_strict {
        return Err(CliError::validation(format!(
            "--native-strict forbids moving session '{session_name}' to ba-daemon: {reason}"
        )));
    }
    if g.no_start {
        return Err(CliError::connection(format!(
            "{reason}; --no-start prevents starting ba-daemon"
        )));
    }
    move_to_daemon(&selected, &dir, reason).map_err(|e| CliError::internal(format!("{e:#}")))?;
    Ok(())
}

// What a move left of the in-process document once the daemon owns the session.
fn retire(dir: &Path) -> Result<()> {
    warm::stop(dir);
    document::retire(dir)
}

/// Whether the daemon loaded an engine library, from the build record of its own
/// `session.info`: a daemon on the native engine reports none.
fn library_loaded(info: &Value) -> bool {
    match info.get("build") {
        Some(build) => {
            build["lib"].as_str().is_none_or(|lib| !lib.is_empty()) || !build["lib_patch"].is_null()
        }
        None => info["libbaku_loaded"] != false,
    }
}

/// A daemon-served `session.info` says which engine answered, like the in-process one.
pub fn daemon_info(value: &mut Value) {
    if value.is_object() {
        value["libbaku_loaded"] = json!(library_loaded(value));
    }
}

/// Called only for `ba status` (not every `session.info` RPC).
/// When answered via the non-blocking `session.status` snapshot fast-path,
/// `entities` is already included so no scene-plane `scene.inspect` RPC is sent.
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

fn reason(g: &Globals) -> Result<Option<String>> {
    let store::Owner::Daemon(daemon) = store::owner(&directory(g))? else {
        return Ok(None);
    };
    Ok(generation(g)
        .is_some_and(|id| Some(id) == daemon.generation)
        .then_some(daemon.reason))
}

pub fn after_stop(g: &Globals, name: &str, all: bool) -> Result<(), CliError> {
    let clean = || -> Result<()> {
        let root = session::runtime_root(g).join("native");
        if !root.try_exists()? {
            return Ok(());
        }
        for entry in fs::read_dir(root)? {
            let entry = entry?;
            if !entry.file_type()?.is_dir() {
                continue;
            }
            let file = entry.file_name();
            let Some(id) = file.to_str().and_then(|s| s.strip_prefix("session-")) else {
                continue;
            };
            if (!all && name != id) || ba_supervisor::validate_session_id(id).is_err() {
                continue;
            }
            let moved = |dir: &Path| -> Result<bool> {
                Ok(matches!(store::owner(dir)?, store::Owner::Daemon(_)))
            };
            // A store served in this process may be busy for long: leave it alone.
            if !moved(&entry.path())? {
                continue;
            }
            let mut selected = g.clone();
            selected.session = Some(id.to_owned());
            let _guard = lock(&entry.path())?;
            if moved(&entry.path())? && !reserved(&selected)? {
                retire(&entry.path())?;
                store::release(&entry.path())?;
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
    let serve = |reason: &str| {
        if g.native_strict {
            return Err(fallback(reason));
        }
        Ok(daemon())
    };
    let name = g.session_name();
    if g.socket.is_some() || g.token.is_some() || ba_supervisor::validate_session_id(&name).is_err()
    {
        return serve("an explicit daemon connection or this session name requires ba-daemon");
    }
    let dir = directory(g);
    let standalone_lasso = cmd == "spatial.lasso" && !g.daemon && g.request_key.is_none() && {
        if p["scene"].as_str().is_some_and(|s| !s.trim().is_empty()) {
            true
        } else if !g.has_explicit_session() {
            let sidecar_has_scene = |path: &Path| -> bool {
                std::fs::read(path)
                    .ok()
                    .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
                    .and_then(|v| v.get("scene_path").and_then(Value::as_str).map(|s| !s.trim().is_empty()))
                    .unwrap_or(false)
            };
            let from_meta = match p.get("cam_meta") {
                Some(Value::Object(map)) => map
                    .get("scene_path")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.trim().is_empty()),
                Some(Value::String(s)) if !s.trim().is_empty() => sidecar_has_scene(Path::new(s)),
                _ => p["image"]
                    .as_str()
                    .and_then(|img| ba_core::cam_sidecar::discover_cam_sidecar(Path::new(img)))
                    .is_some_and(|sc| sidecar_has_scene(&sc)),
            };
            from_meta || (store::owner(&dir)? == store::Owner::None && !reserved(g)?)
        } else {
            store::owner(&dir)? == store::Owner::None && !reserved(g)?
        }
    };
    if standalone_lasso {
        return match ba_core::lasso::run_standalone_lasso(p, None) {
            Ok(value) => {
                output::print_json(&value, g.pretty);
                Ok(0)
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
                Ok(cli_err.exit)
            }
        };
    }
    if !dir.exists()
        && (g.no_start && !g.native || cmd == "session.shutdown" || cmd.starts_with("job."))
    {
        return serve("no in-process session; this command requires ba-daemon");
    }
    // Unsupported opens must not create a new document or touch a daemon
    // in strict mode.
    if g.native_strict && cmd == "session.open" && !document::can_open(p) {
        return serve("session.open requires ba-daemon (NativeDocument)");
    }
    if g.request_key.is_some() && !matches!(cmd, "session.open" | "session.reset") {
        return serve("--request-key only applies to session.open and session.reset");
    }
    let unowned =
        || -> Result<bool> { Ok(store::owner(&dir)? == store::Owner::None && !reserved(g)?) };
    if !g.daemon && !status && !g.native && cmd == "session.ping" && unowned()? {
        return serve("a daemon metadata probe requires ba-daemon");
    }
    if (status || (cmd == "session.info" && (g.native || !g.no_start))) && !g.daemon && unowned()? {
        let scratch = tempfile::tempdir()?;
        let mut info = match execute(scratch.path(), cmd, p) {
            // A digest or producer fingerprint needs the
            // daemon. A disposable probe has no document to move first.
            Err(e) if !status && !g.native_strict && e.is::<FallbackRequired>() => {
                return serve(&e.to_string());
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
    // Non-blocking fast-path for `ba --session <name> status` while another
    // foreground command holds `routing.lock` (either an in-process `ba-core`
    // render or a command transitioning to `ba-daemon`).
    let guard = if status {
        match try_lock(&dir) {
            Ok(Some(guard)) => guard,
            Ok(None) => {
                if reserved(g)? && store::owner(&dir)? != store::Owner::Core {
                    return serve("the session is served by ba-daemon");
                }
                let snap_path = status_snapshot_path(&dir);
                if let Ok(raw) = fs::read(&snap_path)
                    && let Ok(mut info) = serde_json::from_slice::<Value>(&raw)
                {
                    info["session_id"] = json!(name);
                    crate::tasks_cmd::augment_status(g, &mut info)
                        .map_err(|e| anyhow::anyhow!(e.message))?;
                    output::print_json(&info, g.pretty);
                    return Ok(0);
                }
                if reserved(g)? {
                    return serve("the session is served by ba-daemon");
                }
                lock(&dir)?
            }
            Err(e) => {
                let error = CliError::connection(format!(
                    "cannot lock the session store at {}: {e}",
                    dir.display()
                ))
                .with_hint(ba_protocol::platform::RUNTIME_DIR_HINT);
                output::print_error(&error, g.pretty);
                return Ok(error.exit);
            }
        }
    } else {
        match lock(&dir) {
            Ok(guard) => guard,
            Err(e) => {
                let error = CliError::connection(format!(
                    "cannot lock the session store at {}: {e}",
                    dir.display()
                ))
                .with_hint(ba_protocol::platform::RUNTIME_DIR_HINT);
                output::print_error(&error, g.pretty);
                return Ok(error.exit);
            }
        }
    };
    let owned = reserved(g)?;
    let owner = match store::owner(&dir)? {
        store::Owner::Daemon(mut daemon) => {
            // The record decides. Whatever an interrupted move left of the
            // in-process document is obsolete and is never served again.
            retire(&dir)?;
            if !owned {
                // A daemon stopped via the administrative CLI or MCP has no
                // live, parked, pending or recoverable record: its ownership
                // ended, and with it the document it served.
                store::release(&dir)?;
                store::Owner::None
            } else {
                // A parked session resumes in a new daemon process, which
                // still serves this store's document. Follow it.
                if let Some(id) = generation(g)
                    && Some(id) != daemon.generation
                {
                    daemon.generation = Some(id);
                    store::assign(&dir, &daemon)?;
                }
                store::Owner::Daemon(daemon)
            }
        }
        owner => owner,
    };
    let moved = matches!(owner, store::Owner::Daemon(_));
    let native = owner == store::Owner::Core;
    if owned && !native {
        if cmd != "session.shutdown" {
            // Long daemon jobs and their cancellation must remain concurrent.
            drop(guard);
            return serve("the session is served by ba-daemon");
        }
        let exit = serve("the session is served by ba-daemon")?;
        if exit == 0 && moved && !reserved(g)? {
            store::release(&dir)?;
        }
        return Ok(exit);
    }
    if owned && cmd != "session.shutdown" {
        anyhow::bail!(
            "both an in-process document and a daemon own {name}; use a fixed socket for the daemon or close it before editing"
        );
    }
    if cmd.starts_with("job.")
        || (cmd == "session.shutdown" && !native)
        || (g.no_start && !g.native && !native)
    {
        return serve("an attach-only command requires ba-daemon");
    }
    if !native
        && logical::reserve_name(&session::runtime_root(g), &name).map_err(anyhow::Error::msg)?
    {
        return serve("a reserved generated session requires ba-daemon");
    }
    if !g.native_strict
        && !g.daemon
        && cmd == "session.open"
        && let Some(path) = p["path"].as_str()
        && path.to_ascii_lowercase().ends_with(".blend")
        && !Path::new(path).try_exists()?
    {
        let error = CliError::not_found(format!("Blend file not found: {path}"));
        output::print_error(&error, g.pretty);
        return Ok(error.exit);
    }
    let _active_status = if native
        && !g.daemon
        && g.request_key.is_none()
        && matches!(
            cmd,
            "render.sequence" | "render.frame" | "render.contact_sheet" | "bake"
        ) {
        write_active_core_status(&dir, &name, cmd)
    } else {
        None
    };
    let result = if g.daemon {
        Err(fallback("ba-daemon explicitly selected"))
    } else if g.request_key.is_some() {
        Err(fallback("keyed session creation requires ba-daemon"))
    } else {
        execute(&dir, cmd, p)
    };
    drop(_active_status);
    match result {
        Ok(mut value) => {
            if !status && cmd != "session.shutdown" {
                metadata(&dir, cmd, &mut value)?;
                crate::macro_cmd::record_native_journal(g, cmd, p);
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
            if g.native {
                eprintln!("ba: {cmd}: {}. Using ba-daemon.", f.reason);
            }
            let reason = format!("{cmd}: {}", needs_daemon(&f.reason));
            if native && g.no_start {
                let error = CliError::connection(format!(
                    "{reason}; --no-start prevents starting ba-daemon"
                ));
                output::print_error(&error, g.pretty);
                return Ok(error.exit);
            }
            if native {
                move_to_daemon(g, &dir, &reason)
                    .context("could not move the session to ba-daemon")?;
                if cmd != "session.shutdown" {
                    // Release routing.lock once ba-daemon owns the session so
                    // concurrent status/job probes never block on a long render.
                    drop(guard);
                    return serve(&reason);
                }
            }
            let exit = serve(&reason)?;
            if cmd == "session.shutdown" && exit == 0 {
                if !reserved(g)? {
                    store::release(&dir)?;
                }
            } else if !matches!(store::owner(&dir)?, store::Owner::Daemon(_)) && reserved(g)? {
                // The session started on the daemon: there was no document to move.
                store::assign(
                    &dir,
                    &store::Daemon {
                        generation: generation(g),
                        reason,
                        document: None,
                    },
                )?;
            }
            Ok(exit)
        }
    }
}

/// Move an in-process native document to ba-daemon before a code path that bypasses
/// `dispatch` (the cloud render flow). Mirrors `route`'s ownership normalization under
/// `routing.lock` and drops the lock before returning so status probes never block on a
/// long daemon operation. With `--no-start`, a Core document is left alone so the caller's
/// `Start::for_command` reports the usual `--no-start` connection error.
pub(crate) fn handoff_to_daemon_if_native(g: &Globals, reason: &str) -> Result<(), CliError> {
    if g.no_start {
        return Ok(());
    }
    let dir = directory(g);
    let guard = lock(&dir).map_err(|e| {
        CliError::connection(format!(
            "cannot lock the session store at {}: {e}",
            dir.display()
        ))
        .with_hint(ba_protocol::platform::RUNTIME_DIR_HINT)
    })?;
    let result = (|| -> Result<()> {
        let owned = reserved(g)?;
        match store::owner(&dir)? {
            store::Owner::Daemon(mut daemon) => {
                retire(&dir)?;
                if !owned {
                    store::release(&dir)?;
                } else if let Some(id) = generation(g)
                    && Some(id) != daemon.generation
                {
                    daemon.generation = Some(id);
                    store::assign(&dir, &daemon)?;
                }
            }
            store::Owner::Core => {
                if owned {
                    anyhow::bail!(
                        "both an in-process document and a daemon own {}; use a fixed socket for the daemon or close it before editing",
                        g.session_name()
                    );
                }
                move_to_daemon(g, &dir, reason)?;
            }
            store::Owner::None => {}
        }
        Ok(())
    })();
    drop(guard);
    result.map_err(|error| match error.downcast::<ba_supervisor::SupervisorError>() {
        Ok(error) => session::map_sup_err(error),
        Err(error) => {
            let message = format!("{error:#}");
            if message.contains("both an in-process document and a daemon own") {
                CliError::new("INVALID_STATE", message)
            } else {
                CliError::validation(message)
            }
        }
    })
}

// Every reason names what the in-process host does not serve. Say who does.
fn needs_daemon(reason: &str) -> String {
    if reason.contains("ba-daemon") {
        reason.to_owned()
    } else {
        format!("{reason} requires ba-daemon")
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
                Some(f) => {
                    let reason = needs_daemon(&f.reason);
                    CliError::new("FallbackRequired", format!("FallbackRequired: {reason}"))
                        .with_details(json!({"reason":reason}))
                }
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
            && store::owner(&entry.path())? == store::Owner::Core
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
        let owner = store::owner(&dir).map_err(|e| CliError::internal(e.to_string()))?;
        if owner != store::Owner::Core {
            continue;
        }
        if operation != "stop" {
            return Err(CliError::new(
                "INVALID_STATE",
                format!("{name} is served in this process, not by a daemon"),
            )
            .with_hint(
                "Pass --daemon with the next command to move the session to ba-daemon first.",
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
    let mut counts = store::accounting(dir)?;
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
        session_base_metadata(value)?;
        if cmd == "session.info" {
            let commands = ba_spec::SpecRegistry::load_all().names();
            value["registered_commands"] = json!(commands.len());
            value["commands"] = json!(commands);
            value["command_count"] = json!(n);
            session_snapshot_metadata(dir, value);
            value["build"] = json!({"version":env!("BA_BUILD_VERSION"),"commit":env!("BA_BUILD_COMMIT"),"date":env!("BA_BUILD_DATE"),"lib":"","lib_patch":null});
        }
    }
    counts["started"] = json!(started);
    if cmd != "session.ping" {
        counts["last"] = json!(now);
        counts["count"] = json!(n + 1);
    }
    store::account(dir, counts)
}
