//! session.ping, session.info, session.reset, session.open, session.save and session.shutdown:
//! the session's liveness, identity and file.

pub(crate) mod open;
mod save;
mod source;
mod unused;


use super::support::{bool_param, i64_param, invalid_state, round, shim, validation};
use super::{NativeCommandContext, NativeRegistry};
use ba_core::dom::NativeEngine;
use ba_core::engine_abi::{BaConfig, CommandError, ErrorCode};
use serde_json::{Map, Value, json};
use std::path::PathBuf;

/// Render capability as session.ping and session.info report it: what the daemon recorded
/// (`crate::handlers::gpu`), which is why the session has the GPU or not, a failed
/// initialisation, and the measured state of a separate renderer once it reported one. With the
/// GPU the session initialises no GPU module itself, so the backend stays lazy for as long as
/// GPU rendering is permitted, and the Cycles device is the configured one until a renderer of
/// this session resolved it.
fn gpu_state(engine: &NativeEngine, config: &BaConfig) -> Value {
    let mut state = crate::handlers::gpu::state(engine.gpu_enabled(), false);
    // A renderer's own report names its worker, and a render that ran names its device.
    if !engine.gpu_enabled()
        || state.get("worker_pid").is_some()
        || crate::handlers::render::last_cycles_device().is_some()
    {
        return state;
    }
    let resolved = engine
        .gpu_info_json()
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|info| info["device"].as_str().map(str::to_string));
    state["cycles_device"] = json!(resolved.unwrap_or_else(|| config.cycles_device.clone()));
    state
}

fn uptime_s(ctx: &NativeCommandContext<'_>) -> f64 {
    round(ctx.state.started_at.elapsed().as_secs_f64(), 3)
}

fn handle_ping(ctx: &mut NativeCommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    if bool_param(params, "init_gpu", false) {
        if ctx.engine.gpu_enabled() {
            // The renderer starts with the session's first GPU render; what there is to report
            // before that is whether the engine can say what it would use.
            ctx.engine.gpu_info_json().map_err(shim)?;
        } else if crate::render_executor::enabled() {
            crate::render_executor::probe(ctx.config)?;
        } else {
            return Err(invalid_state(
                "init_gpu needs the GPU, but this daemon was started without GPU init (gpu = false)",
            )
            .with_hint(crate::handlers::render::GPU_OPT_IN_HINT));
        }
    }
    Ok(json!({
        "pong": true,
        "session_id": ctx.state.session_id,
        "blender_version": ctx.engine.version(),
        "uptime_s": uptime_s(ctx),
        "idle_seconds": crate::handlers::session::idle_seconds(),
        "gpu": gpu_state(ctx.engine, ctx.config),
        "stopping": crate::handlers::jobs::stopping(),
        "protocol": ba_core::engine_abi::PROTOCOL_VERSION,
    }))
}

/// Daemon version, commit and date. No library is loaded, so none is named.
fn build_info() -> Value {
    let (version, commit, date) = crate::BUILD
        .get()
        .copied()
        .unwrap_or(("unknown", "unknown", "unknown"));
    json!({
        "version": version,
        "commit": commit,
        "date": date,
        "lib": "",
        "lib_patch": Value::Null,
    })
}

/// Size and modification time of the .blend the session has open, read with one stat and
/// without touching the scene: a caller compares them with what it saw to tell whether anything
/// saved over the file since. None when the session has no file or the path is gone.
pub fn saved_file_state(path: &str) -> Option<Value> {
    if path.is_empty() {
        return None;
    }
    let meta = std::fs::metadata(path).ok()?;
    let mtime = meta
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_secs_f64();
    Some(json!({"size": meta.len(), "mtime": round(mtime, 6)}))
}

/// The scene's camera objects by name: the cameras the content digest may hash on their own.
fn camera_names(engine: &NativeEngine) -> Result<Vec<String>, CommandError> {
    let raw = engine.scene_inspect_json().map_err(shim)?;
    let report: Value = serde_json::from_str(&raw).map_err(|e| {
        CommandError::new(
            ErrorCode::InternalError,
            format!("scene.inspect returned invalid JSON: {e}"),
        )
    })?;
    Ok(report["objects"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|object| object["type"] == "CAMERA")
        .filter_map(|object| object["name"].as_str().map(str::to_string))
        .collect())
}

/// Active scene datablock name in O(1) with zero save, hash, or JSON work.
pub fn active_scene_name(engine: &NativeEngine) -> String {
    engine
        .active_scene()
        .ok()
        .and_then(|h| engine.value(h).ok())
        .map(|v| {
            let raw = v.string("id.name");
            raw.strip_prefix("SC").unwrap_or(raw).to_owned()
        })
        .unwrap_or_default()
}

/// Typed, zero-JSON result of the `BKU1` `0x0f` `SessionInfo` opcode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinarySessionInfo {
    pub session_id: String,
    pub pid: u32,
    pub producer_generation: u64,
    pub scene: String,
    pub filepath: String,
    pub dirty: bool,
    pub sequence_digest: Option<String>,
}

/// Compute (or return from `SessionState::digest_cache`) the persistent SHA-256
/// sequence digest for the live scene, optionally isolated to `camera`.
pub fn cached_sequence_digest(
    engine: &NativeEngine,
    state: &mut crate::SessionState,
    camera: Option<&str>,
) -> Result<[u8; 32], String> {
    let stamp = crate::state::DigestStamp::of(state, engine);
    if let Some(cam) = camera {
        if let Some((cached_stamp, ref digests)) = state.digest_cache.sequence_cameras
            && cached_stamp == stamp
        {
            state.digest_cache.hits += 1;
            return Ok(digests.for_camera(cam));
        }
        let digests =
            crate::blend_digest::sequence_camera_digests_doc(engine.document())?;
        let out = digests.for_camera(cam);
        state.digest_cache.sequence_cameras = Some((stamp, digests));
        state.digest_cache.misses += 1;
        return Ok(out);
    }
    if let Some((cached_stamp, digest)) = state.digest_cache.sequence
        && cached_stamp == stamp
    {
        state.digest_cache.hits += 1;
        return Ok(digest);
    }
    let digest = crate::blend_digest::sequence_digest_doc(engine.document())?;
    state.digest_cache.sequence = Some((stamp, digest));
    state.digest_cache.misses += 1;
    Ok(digest)
}

/// Serve `BKU1` `0x0f` `SessionInfo` directly with zero JSON.
pub fn session_info_binary(
    engine: &NativeEngine,
    state: &mut crate::SessionState,
    want_digest: bool,
    camera: Option<&str>,
) -> Result<BinarySessionInfo, CommandError> {
    if let Some(cam) = camera {
        let handle = engine.find(ba_core::dom::Kind::Object, cam).map_err(|_| {
            CommandError::new(ErrorCode::NotFound, format!("Camera '{cam}' not found"))
        })?;
        let val = engine.value(handle).map_err(shim)?;
        let kind = ba_blend::scene::ObjectType::from_raw(val.int("type") as i16).as_str();
        if kind != "CAMERA" {
            return Err(validation(format!(
                "Object '{cam}' is a {kind}, not a camera"
            )));
        }
    }
    let sequence_digest = if want_digest {
        super::snapshot::require_digestible(engine)?;
        cached_sequence_digest(engine, state, camera)
            .ok()
            .map(|d| crate::blend_digest::hex32(&d))
    } else {
        None
    };
    Ok(BinarySessionInfo {
        session_id: state.session_id.clone(),
        pid: std::process::id(),
        producer_generation: state.producer_generation,
        scene: active_scene_name(engine),
        filepath: engine.file_path(),
        dirty: state.dirty,
        sequence_digest,
    })
}

/// The contact-sheet tile cache's content digest of the scene (`crate::blend_digest`): one hash
/// for the scene and one per camera digested on its own, as 16 hex digits.
fn scene_digest(
    engine: &NativeEngine,
    state: &mut crate::SessionState,
) -> Result<Value, CommandError> {
    super::snapshot::require_digestible(engine)?;
    let stamp = crate::state::DigestStamp::of(state, engine);
    let digest = if let Some((cached_stamp, ref cached)) = state.digest_cache.scene
        && cached_stamp == stamp
    {
        state.digest_cache.hits += 1;
        cached.clone()
    } else {
        let cameras = camera_names(engine)?;
        let computed = crate::blend_digest::digest_blend_doc(engine.document(), &cameras)
            .map_err(|message| CommandError::new(ErrorCode::BlenderError, message))?;
        state.digest_cache.scene = Some((stamp, computed.clone()));
        state.digest_cache.misses += 1;
        computed
    };
    let cameras: Map<String, Value> = digest
        .cameras
        .iter()
        .filter(|(_, camera)| camera.isolated)
        .map(|(name, camera)| (name.clone(), json!(format!("{:016x}", camera.local))))
        .collect();
    Ok(json!({"scene": format!("{:016x}", digest.global), "cameras": cameras}))
}

/// The fingerprint a task recipe keys on: the scene, its files, the configuration and build,
/// and the session's render class. No renderer has run for this session, so `gpu` hashes the
/// class.
fn producer(
    ctx: &mut NativeCommandContext<'_>,
    info: &Value,
    filepath: &str,
) -> Result<Value, CommandError> {
    super::snapshot::require_digestible(ctx.engine)?;
    let stamp = crate::state::DigestStamp::of(ctx.state, ctx.engine);
    let digest = if let Some((cached_stamp, cached)) = ctx.state.digest_cache.producer
        && cached_stamp == stamp
    {
        ctx.state.digest_cache.hits += 1;
        cached
    } else {
        let computed = crate::blend_digest::producer_digest_doc(ctx.engine.document())
            .map_err(invalid_state)?;
        ctx.state.digest_cache.producer = Some((stamp, computed));
        ctx.state.digest_cache.misses += 1;
        computed
    };
    let raw = ctx.engine.external_paths_json().map_err(shim)?;
    let paths: Vec<PathBuf> = serde_json::from_str(&raw).map_err(|e| {
        CommandError::new(
            ErrorCode::BlenderError,
            format!("Cannot enumerate dependencies: {e}"),
        )
    })?;
    let gpu = match crate::render_executor::identity() {
        Some(Some(v)) => {
            if let Some(err) = v.get("error").and_then(Value::as_str) {
                return Err(invalid_state(format!(
                    "Cannot identify renderer for recipe: {err}"
                )));
            }
            v
        }
        Some(None) => json!("gpu session, nothing rendered on a GPU yet"),
        None if ctx.engine.gpu_enabled() => json!("gpu session, nothing rendered on a GPU yet"),
        None => json!("cpu session"),
    };
    let context = json!([
        digest,
        info["build"],
        Value::Null,
        info["blender_version"],
        filepath,
        ctx.config
    ]);
    let mut producer = capture_producer(
        &context,
        &gpu,
        ctx.state.producer_generation,
        paths,
    )?;
    // Readable, so a caller can tell why a recipe key changed: what `gpu` hashes.
    producer["renderer"] = gpu;
    Ok(producer)
}

fn push_lp(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(bytes);
}

fn capture_producer(
    context: &Value,
    gpu: &Value,
    generation: u64,
    paths: Vec<PathBuf>,
) -> Result<Value, CommandError> {
    use ba_core::engine_abi::cp_hook::{self, CP_TASKS_PRODUCER};
    #[cfg(any(test, feature = "test-hooks"))]
    crate::test_cp_hook::ensure();
    if !cp_hook::is_installed() {
        return Ok(json!({"content": "", "gpu": "", "fence": ""}));
    }
    let mut path_strings = Vec::with_capacity(paths.len());
    for path in &paths {
        let Some(text) = path.to_str() else {
            return Err(CommandError::new(
                ErrorCode::ValidationError,
                "Cannot resolve an external dependency; use a plain put",
            ));
        };
        path_strings.push(text.to_owned());
    }
    let mut input = Vec::new();
    push_lp(
        &mut input,
        &serde_json::to_vec(context).unwrap_or_else(|_| b"null".to_vec()),
    );
    push_lp(
        &mut input,
        &serde_json::to_vec(gpu).unwrap_or_else(|_| b"null".to_vec()),
    );
    input.extend_from_slice(&generation.to_le_bytes());
    let mut bsl = Vec::new();
    bsl.extend_from_slice(&(path_strings.len() as u32).to_le_bytes());
    for text in &path_strings {
        push_lp(&mut bsl, text.as_bytes());
    }
    push_lp(&mut input, &bsl);
    match cp_hook::call(CP_TASKS_PRODUCER, &input) {
        Some((0, out)) => serde_json::from_slice::<Value>(&out).map_err(|e| {
            CommandError::new(
                ErrorCode::InternalError,
                format!("invalid producer reply: {e}"),
            )
        }),
        Some((_, out)) => Err(CommandError::new(
            ErrorCode::ValidationError,
            String::from_utf8_lossy(&out).into_owned(),
        )),
        None => Ok(json!({"content": "", "gpu": "", "fence": ""})),
    }
}

/// Build a scene-consistent status snapshot on the actor thread so out-of-band
/// `ba --session <name> status` queries can be served immediately from `Shared`
/// while a long foreground render occupies the actor.
pub fn capture_status_snapshot(
    engine: &NativeEngine,
    state: &crate::SessionState,
    config: &BaConfig,
    registered_commands: &[String],
    cached_entities: Option<u64>,
) -> (Value, u64) {
    let entities = cached_entities.unwrap_or_else(|| {
        engine
            .scene_inspect_json()
            .ok()
            .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
            .and_then(|v| v["objects_total"].as_u64())
            .unwrap_or(0)
    });
    let filepath = engine.file_path();
    let mut info = json!({
        "session_id": state.session_id,
        "pid": std::process::id(),
        "blender_version": engine.version(),
        "libbaku_loaded": false,
        "uptime_s": round(state.started_at.elapsed().as_secs_f64(), 3),
        "idle_seconds": crate::handlers::session::idle_seconds(),
        "gpu": gpu_state(engine, config),
        "command_count": state.command_count,
        "producer_generation": state.producer_generation,
        "scene": active_scene_name(engine),
        "registered_commands": registered_commands.len(),
        "commands": registered_commands,
        "dirty": state.dirty,
        "filepath": filepath,
        "current_snapshot": state.current_snapshot,
        "snapshots_count": state.snapshots.len(),
        "snapshots": super::snapshot::snapshot_rows(state),
        "build": build_info(),
        "entities": entities,
    });
    if let Some(cache) = crate::handlers::session::cache_fallback() {
        info["gpu"]["cache_fallback"] = cache.clone();
    }
    if state.access.read_only {
        info["read_only"] = json!(true);
    }
    if let Some(error) = state.inputs.inspection_error() {
        info["gpu"]["input_error"] = json!(error);
    }
    if let Some(fs) = crate::handlers::session::runtime_fs() {
        info["runtime_fs"] = json!(fs);
    }
    (info, entities)
}

fn handle_info(ctx: &mut NativeCommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    // The document's path is the only place the session's file lives: nothing caches a copy
    // that could drift from it.
    let filepath = ctx.engine.file_path();
    let mut info = json!({
        "session_id": ctx.state.session_id,
        "pid": std::process::id(),
        "blender_version": ctx.engine.version(),
        "libbaku_loaded": false,
        "uptime_s": uptime_s(ctx),
        "idle_seconds": crate::handlers::session::idle_seconds(),
        "gpu": gpu_state(ctx.engine, ctx.config),
        "command_count": ctx.state.command_count,
        "producer_generation": ctx.state.producer_generation,
        "scene": active_scene_name(ctx.engine),
        "registered_commands": ctx.registered_commands.len(),
        "commands": ctx.registered_commands,
        "dirty": ctx.state.dirty,
        "filepath": filepath,
        "current_snapshot": ctx.state.current_snapshot,
        "snapshots_count": ctx.state.snapshots.len(),
        "snapshots": super::snapshot::snapshot_rows(ctx.state),
        "build": build_info(),
    });
    if let Some(cache) = crate::handlers::session::cache_fallback() {
        info["gpu"]["cache_fallback"] = cache.clone();
    }
    if ctx.state.access.read_only {
        info["read_only"] = json!(true);
    }
    if let Some(error) = ctx.state.inputs.inspection_error() {
        info["gpu"]["input_error"] = json!(error);
    }
    if let Some(file) = saved_file_state(&filepath) {
        info["file"] = file;
    }
    // Reported, never blocking: session liveness is a lock file in the runtime folder, which
    // a network filesystem only emulates.
    if let Some(fs) = crate::handlers::session::runtime_fs() {
        info["runtime_fs"] = json!(fs);
    }
    if bool_param(params, "digest", false) {
        info["digest"] = scene_digest(ctx.engine, ctx.state)?;
    }
    if bool_param(params, "producer", false) {
        info["producer"] = producer(ctx, &info, &filepath)?;
    }
    Ok(info)
}

/// One of a reset's integers, read as admission admits it (an integral float is an integer)
/// and checked as given: a value past the engine's integer width must not wrap into range.
fn reset_integer(
    params: &Value,
    key: &str,
    default: i32,
    min: i64,
    max: i64,
) -> Result<i32, CommandError> {
    if params.get(key).is_none_or(Value::is_null) {
        return Ok(default);
    }
    i64_param(params, key)
        .filter(|value| (min..=max).contains(value))
        .and_then(|value| i32::try_from(value).ok())
        .ok_or_else(|| validation(format!("{key} must be an integer between {min} and {max}")))
}

fn handle_reset(ctx: &mut NativeCommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    // The same ResetSpec a pending reset describes, so a reset reply does not depend on whether
    // a daemon produced it.
    let defaults = crate::spec_abi::ResetSpec::default();
    let reset = crate::spec_abi::ResetSpec {
        width: reset_integer(params, "width", defaults.width, 4, 65_536)?,
        height: reset_integer(params, "height", defaults.height, 4, 65_536)?,
        samples: reset_integer(params, "samples", defaults.samples, 1, 16_777_216)?,
        fps: reset_integer(params, "fps", defaults.fps, 1, 32_767)?,
        clear_snapshots: bool_param(params, "clear_snapshots", defaults.clear_snapshots),
    };
    // The scene is replaced first: everything after it cannot fail, and the snapshots are
    // only deleted once the reset stands.
    ctx.engine
        .file_reset(reset.width, reset.height, reset.samples, reset.fps)
        .map_err(shim)?;
    crate::render_executor::reset();
    ba_core::engine_abi::gpu_hook::release_idle();
    ba_eval_gpu::release_idle();
    ba_core::preview_raster::release_idle();
    ctx.state.metal_tile_cap = None;
    ctx.state.digest_cache = Default::default();
    ctx.state.replica_sync = None;
    ctx.state.blood_scene = None;
    ctx.state.loaded_source = None;
    ctx.state.access = Default::default();
    #[cfg(feature = "farm")]
    ctx.state.clear_remote_scene();
    // The external files of the scene that is gone are no inputs of the new one.
    ctx.state.inputs = Default::default();
    if reset.clear_snapshots {
        ctx.state.clear_snapshots();
    }
    ctx.state.dirty = false;
    // A reset is a complete outcome, not a partial one: the registry must not put back the dirty
    // flag of the scene it replaced.
    crate::set_dirty_override(Some(false));
    Ok(reset.result())
}

fn handle_shutdown(
    ctx: &mut NativeCommandContext<'_>,
    _params: &Value,
) -> Result<Value, CommandError> {
    ctx.state.shutdown_requested = true;
    ctx.state.access.lease = None;
    Ok(json!({"bye": true, "session_id": ctx.state.session_id, "pid": std::process::id()}))
}

pub fn register(reg: &mut NativeRegistry) {
    reg.register("session.ping", handle_ping);
    reg.register("session.info", handle_info);
    reg.register("session.reset", handle_reset);
    reg.register("session.open", open::handle_open);
    reg.register("session.save", save::handle_save);
    reg.register("session.shutdown", handle_shutdown);
}

#[cfg(test)]
mod tests {
    use super::super::COMMANDS;
    use super::super::testkit::Harness;
    use super::*;
    use ba_core::dom::Kind;

    /// A harness whose engine may render on a GPU.
    fn gpu_harness() -> Harness {
        let mut h = Harness::factory();
        h.engine = NativeEngine::init_default(true).expect("engine");
        h
    }

    #[test]
    fn ping_answers_without_reading_the_scene() {
        let mut h = Harness::factory();
        let pong = h.ok("session.ping", json!({}));
        assert_eq!(pong["pong"], true);
        assert_eq!(pong["session_id"], json!(h.state.session_id));
        assert_eq!(pong["blender_version"], "5.3.0");
        assert_eq!(pong["protocol"], ba_core::engine_abi::PROTOCOL_VERSION);
        assert_eq!(pong["stopping"], false);
        assert_eq!(pong["gpu"]["enabled"], false);
        assert_eq!(pong["gpu"]["backend"], "NONE");
        assert_eq!(pong["gpu"]["cycles_device"], "CPU");
        assert!(pong["uptime_s"].as_f64().unwrap() >= 0.0);
        assert!(!h.state.dirty);
    }

    /// A handler run on the harness without the registry's admission.
    fn direct(
        h: &mut Harness,
        handler: super::super::NativeHandlerFn,
        params: Value,
    ) -> Result<Value, CommandError> {
        let names = h.reg.names();
        let mut ctx = NativeCommandContext {
            engine: &mut h.engine,
            state: &mut h.state,
            config: &mut h.config,
            registry: &h.specs,
            registered_commands: &names,
        };
        handler(&mut ctx, &params)
    }

    #[test]
    fn a_session_without_the_gpu_says_why() {
        // Recorded once per process, by the daemon at start; the first record wins.
        crate::handlers::gpu::set_reason("config gpu=false");
        let mut h = Harness::factory();
        for cmd in ["session.ping", "session.info"] {
            let gpu = h.ok(cmd, json!({}))["gpu"].clone();
            assert_eq!(gpu["enabled"], false, "{cmd}");
            let reason = gpu["reason"].as_str().expect("the recorded reason");
            assert!(reason.starts_with("config gpu=false"), "{cmd}: {reason}");
        }
    }

    #[test]
    fn reset_reads_integers_as_they_are_admitted() {
        let mut h = Harness::factory();
        let reset = h.ok(
            "session.reset",
            json!({"width": 640.0, "height": 3.6e2, "samples": 4.0, "fps": 3e1}),
        );
        assert_eq!(
            reset,
            json!({"object_count": 0, "engine": "BLENDER_EEVEE", "resolution": [640, 360, 100], "fps": 30})
        );
        let scene = h.engine.value(h.engine.active_scene().unwrap()).unwrap();
        assert_eq!(scene.int("r.xsch"), 640);
        assert_eq!(scene.int("r.ysch"), 360);
        assert_eq!(scene.int("r.frs_sec"), 30);
        assert_eq!(scene.int("eevee.taa_render_samples"), 4);
    }
    #[test]
    fn reset_checks_its_integers_as_given() {
        let mut h = Harness::factory();
        let before = h.engine.document().as_bytes().to_vec();
        for params in [
            // Past 32 bits these would wrap into range.
            json!({"width": (1i64 << 32) + 640}),
            json!({"fps": (1i64 << 32) + 24}),
            json!({"samples": i64::MIN}),
            json!({"height": 3}),
            json!({"height": 360.5}),
            json!({"width": "640"}),
        ] {
            let error = direct(&mut h, handle_reset, params.clone()).expect_err("refused");
            assert_eq!(error.code, ErrorCode::ValidationError, "{params}");
            assert_eq!(h.engine.document().as_bytes(), before, "{params}");
        }
        let reset = direct(&mut h, handle_reset, json!({"width": 65_536, "fps": null})).unwrap();
        assert_eq!(reset["resolution"], json!([65_536, 1080, 100]));
        crate::set_dirty_override(None);
    }

    #[test]
    fn a_new_scene_forgets_the_inputs_of_the_one_it_replaces() {
        let mut h = Harness::factory();
        let path = h.path("scene.blend");
        h.ok("session.save", json!({"path": path}));
        let texture = std::path::Path::new("/textures/wood.png");
        h.state.inputs.loaded(texture);
        assert!(!h.state.inputs.is_empty());
        h.ok("session.reset", json!({}));
        assert!(h.state.inputs.is_empty(), "reset");

        h.state.inputs.loaded(texture);
        h.ok("session.open", json!({"path": path}));
        assert!(h.state.inputs.is_empty(), "open");

        // An open that fails keeps them: the scene they belong to is still the session's.
        h.state.inputs.loaded(texture);
        h.err("session.open", json!({"path": h.path("missing.blend")}));
        assert!(!h.state.inputs.is_empty());
    }
    #[test]
    fn init_gpu_needs_a_gpu_session() {
        // LAST_CYCLES_DEVICE is process-global; run in a child process so parallel render tests
        // cannot pin a resolved device before this test reads config.cycles_device.
        const CHILD: &str = "BAKU_INIT_GPU_TEST";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .env(CHILD, "1")
                .args([
                    "--exact",
                    "native_core_ops::session::tests::init_gpu_needs_a_gpu_session",
                ])
                .status()
                .unwrap();
            assert!(status.success(), "{status}");
            return;
        }
        let mut h = Harness::factory();
        let refused = h.err("session.ping", json!({"init_gpu": true}));
        assert_eq!(refused.code, ErrorCode::InvalidState);
        assert_eq!(
            refused.fix_hint.as_deref(),
            Some(crate::handlers::render::GPU_OPT_IN_HINT)
        );
        assert_eq!(
            h.ok("session.ping", json!({"init_gpu": false}))["pong"],
            true
        );

        let mut gpu = gpu_harness();
        gpu.config.cycles_device = "METAL".into();
        let pong = gpu.ok("session.ping", json!({"init_gpu": true}));
        // The rest is the process's, recorded once: another test may have recorded a reason
        // or a GPU module's info.
        assert_eq!(pong["gpu"]["enabled"], true);
        assert_eq!(pong["gpu"]["cycles_device"], "METAL");
        assert!(pong["gpu"]["backend"].is_string(), "{pong}");
        assert_eq!(gpu.ok("session.info", json!({}))["gpu"], pong["gpu"]);
    }

    #[test]
    fn info_reports_what_the_daemon_recorded_about_itself() {
        // The records are the process's and set once: made in a process of this test's own,
        // so no other test reads them.
        const CHILD: &str = "BAKU_SESSION_FACTS_TEST";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .env(CHILD, "1")
                .args([
                    "--exact",
                    "native_core_ops::session::tests::info_reports_what_the_daemon_recorded_about_itself",
                ])
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let mut gpu = gpu_harness();
        gpu.config.cycles_device = "METAL".into();
        let before = gpu.ok("session.info", json!({}));
        // Nothing recorded: the session's own view, lazy until a renderer starts.
        assert_eq!(
            before["gpu"],
            json!({"enabled": true, "backend": "lazy", "cycles_device": "METAL"})
        );
        assert!(before["gpu"].get("cache_fallback").is_none(), "{before}");
        assert!(before.get("runtime_fs").is_none(), "{before}");

        crate::handlers::gpu::set_reason("auto: a usable GPU device was found");
        crate::handlers::session::set_runtime_fs(Some("nfs".into()));
        crate::handlers::session::set_cache_fallback(
            std::path::Path::new("/var/tmp/baku-cache"),
            "the cache folder is read-only".into(),
        );
        let info = gpu.ok("session.info", json!({}));
        assert_eq!(info["gpu"]["enabled"], true);
        assert_eq!(info["gpu"]["reason"], "auto: a usable GPU device was found");
        assert_eq!(
            info["gpu"]["cache_fallback"],
            json!({"root": "/var/tmp/baku-cache", "reason": "the cache folder is read-only"})
        );
        assert_eq!(info["runtime_fs"], "nfs");
        // A ping says why too; the cache and the runtime folder are session.info's.
        let pong = gpu.ok("session.ping", json!({}));
        assert_eq!(pong["gpu"]["reason"], info["gpu"]["reason"]);
        assert!(pong["gpu"].get("cache_fallback").is_none(), "{pong}");

        // A separate renderer's measured state replaces the session's own view.
        crate::handlers::gpu::renderer_state(
            json!({"enabled": true, "backend": "METAL", "cycles_device": "METAL"}),
            Some(4242),
        );
        let info = gpu.ok("session.info", json!({}));
        assert_eq!(info["gpu"]["backend"], "METAL");
        assert_eq!(info["gpu"]["worker_pid"], 4242);
        assert_eq!(info["gpu"]["reason"], "auto: a usable GPU device was found");
    }

    #[test]
    fn info_describes_the_session_and_its_build() {
        let mut h = Harness::factory();
        h.ok("session.ping", json!({}));
        let info = h.ok("session.info", json!({}));
        assert_eq!(info["libbaku_loaded"], false);
        assert_eq!(info["build"]["lib"], "");
        assert_eq!(info["build"]["lib_patch"], Value::Null);
        assert_eq!(info["blender_version"], "5.3.0");
        assert_eq!(info["pid"], std::process::id());
        assert_eq!(info["session_id"], json!(h.state.session_id));
        assert_eq!(info["command_count"], 1);
        assert_eq!(info["dirty"], false);
        assert_eq!(info["filepath"], "");
        assert!(
            info.get("file").is_none(),
            "a scene without a file has no file state"
        );
        assert!(info.get("digest").is_none() && info.get("producer").is_none());
        assert_eq!(info["current_snapshot"], Value::Null);
        assert_eq!(info["snapshots"], json!([]));

        let commands: Vec<&str> = info["commands"]
            .as_array()
            .unwrap()
            .iter()
            .map(|name| name.as_str().unwrap())
            .collect();
        assert_eq!(info["registered_commands"], commands.len());
        assert_eq!(commands, h.reg.names());
        for owned in COMMANDS.iter().take(13) {
            assert!(commands.contains(owned), "{owned} is not registered");
        }
    }

    #[test]
    fn info_follows_the_file_the_dirty_flag_and_the_snapshots() {
        let mut h = Harness::factory();
        let path = h.path("scene.blend");
        let saved = h.ok("session.save", json!({"path": path}));
        h.ok("snapshot.save", json!({"name": "base", "note": "first"}));
        h.ok("snapshot.save", json!({}));
        h.state.dirty = true;
        h.state.access.read_only = true;

        let info = h.ok("session.info", json!({}));
        assert_eq!(info["filepath"], json!(path));
        assert_eq!(info["file"]["size"], saved["bytes"]);
        assert!(info["file"]["mtime"].as_f64().unwrap() > 1.0e9);
        assert_eq!(info["dirty"], true);
        assert_eq!(info["read_only"], true);
        assert_eq!(info["current_snapshot"], "snap-0001");
        assert_eq!(info["snapshots_count"], 2);
        let rows = info["snapshots"].as_array().unwrap();
        assert_eq!(rows[0]["name"], "base");
        assert_eq!(rows[0]["note"], "first");
        assert_eq!(rows[0]["current"], false);
        assert_eq!(rows[1]["current"], true);
        assert_eq!(rows[1]["object_count"], 3);

        // The file state is the file's, not the session's: gone with the file.
        std::fs::remove_file(&path).unwrap();
        assert!(h.ok("session.info", json!({})).get("file").is_none());
    }

    #[test]
    fn the_digest_follows_what_reaches_a_render() {
        let mut h = Harness::factory();
        let first = h.ok("session.info", json!({"digest": true}))["digest"].clone();
        assert_eq!(first["scene"].as_str().unwrap().len(), 16);
        assert!(first["cameras"].is_object());
        assert_eq!(
            h.ok("session.info", json!({"digest": true}))["digest"],
            first
        );

        // Neither the file's path nor the current frame is scene content.
        h.ok("session.save", json!({"path": h.path("moved.blend")}));
        h.engine.frame_set(12).unwrap();
        assert_eq!(
            h.ok("session.info", json!({"digest": true}))["digest"],
            first
        );

        h.engine
            .rna_set_f32_array("D.objects[\"Cube\"].location", &[0.0, 0.0, 2.0])
            .unwrap();
        let moved = h.ok("session.info", json!({"digest": true}))["digest"].clone();
        assert_ne!(moved["scene"], first["scene"]);

        let mut empty = Harness::empty();
        let none = empty.ok("session.info", json!({"digest": true}))["digest"].clone();
        assert_eq!(none["cameras"], json!({}));
        assert_ne!(none["scene"], first["scene"]);
    }

    #[test]
    fn a_digest_of_an_old_format_document_is_refused_by_its_format() {
        let mut h = Harness::factory();
        h.engine =
            NativeEngine::from_bytes(&super::super::snapshot::old_format_blend(4, false)).unwrap();
        let info = h.ok("session.info", json!({}));
        assert_eq!(info["blender_version"], "5.3.0");
        for params in [json!({"digest": true}), json!({"producer": true})] {
            let refused = h.err("session.info", params.clone());
            assert_eq!(refused.code, ErrorCode::InvalidState, "{params}");
            assert!(
                refused.message.contains("32-bit little-endian"),
                "{params}: {}",
                refused.message
            );
        }
    }
    #[test]
    fn the_producer_fingerprints_scene_config_and_class() {
        let mut h = Harness::factory();
        let first = h.ok("session.info", json!({"producer": true}))["producer"].clone();
        assert_eq!(first["renderer"], "cpu session");
        for key in ["content", "gpu", "fence"] {
            assert_eq!(first[key].as_str().unwrap().len(), 64, "{key}");
        }
        assert_eq!(
            h.ok("session.info", json!({"producer": true}))["producer"],
            first
        );

        // A scene edit changes the content; the registry's generation fences a scene write.
        h.engine
            .rna_set_f32_array("D.objects[\"Cube\"].location", &[3.0, 0.0, 0.0])
            .unwrap();
        let edited = h.ok("session.info", json!({"producer": true}))["producer"].clone();
        assert_ne!(edited["content"], first["content"]);
        assert_eq!(edited["gpu"], first["gpu"]);
        assert_eq!(edited["fence"], first["fence"]);
        h.ok(
            "session.save",
            json!({"path": h.path("fenced.blend"), "copy": true}),
        );
        let fenced = h.ok("session.info", json!({"producer": true}))["producer"].clone();
        assert_ne!(fenced["fence"], edited["fence"]);
        assert_eq!(fenced["content"], edited["content"]);

        // The configuration is part of the content too.
        h.ok("config.set", json!({"default_engine": "CYCLES"}));
        let configured = h.ok("session.info", json!({"producer": true}))["producer"].clone();
        assert_ne!(configured["content"], fenced["content"]);

        let mut gpu = gpu_harness();
        let class = gpu.ok("session.info", json!({"producer": true}))["producer"].clone();
        assert_eq!(
            class["renderer"],
            "gpu session, nothing rendered on a GPU yet"
        );
        assert_ne!(class["gpu"], first["gpu"]);
    }

    #[test]
    fn reset_starts_an_empty_scene_with_the_given_settings() {
        let mut h = Harness::factory();
        let path = h.path("scene.blend");
        h.ok("session.save", json!({"path": path}));
        h.ok("snapshot.save", json!({"name": "kept"}));
        h.state.dirty = true;
        h.state.access.read_only = true;

        let reset = h.ok(
            "session.reset",
            json!({"width": 640, "height": 360, "samples": 4, "fps": 30}),
        );
        assert_eq!(
            reset,
            json!({"object_count": 0, "engine": "BLENDER_EEVEE", "resolution": [640, 360, 100], "fps": 30})
        );
        assert_eq!(h.engine.document().ids("OB").count(), 0);
        assert_eq!(h.engine.file_path(), "");
        assert!(!h.state.dirty);
        assert!(!h.state.access.read_only);
        let scene: Value = serde_json::from_str(&h.engine.scene_inspect_json().unwrap()).unwrap();
        assert_eq!(scene["resolution"], json!([640, 360, 100]));
        assert_eq!(scene["fps"], 30);
        assert_eq!(scene["engine"], "BLENDER_EEVEE");
        let samples = h
            .engine
            .value(h.engine.active_scene().unwrap())
            .unwrap()
            .int("eevee.taa_render_samples");
        assert_eq!(samples, 4);

        // Snapshots survive a reset unless it clears them.
        let snapshot = h.state.snapshots["kept"].path.clone();
        assert!(snapshot.is_file());
        assert_eq!(h.state.current_snapshot.as_deref(), Some("kept"));
        let defaults = h.ok("session.reset", json!({"clear_snapshots": true}));
        assert_eq!(defaults["resolution"], json!([1920, 1080, 100]));
        assert_eq!(defaults["fps"], 24);
        assert!(h.state.snapshots.is_empty());
        assert!(h.state.current_snapshot.is_none());
        assert!(!snapshot.exists());

        for params in [
            json!({"width": 3}),
            json!({"fps": 0}),
            json!({"samples": 0}),
        ] {
            assert_eq!(
                h.err("session.reset", params).code,
                ErrorCode::ValidationError
            );
        }
    }

    #[test]
    fn save_reset_open_reproduces_the_scene() {
        let mut h = Harness::factory();
        let mesh = h.engine.create(Kind::Mesh, "Extra").unwrap();
        h.engine.create_object("Extra", Some(mesh)).unwrap();
        h.state.dirty = true;
        let path = h.path("round/trip.blend");
        h.ok("session.save", json!({"path": path}));
        let before = h.ok("session.info", json!({"digest": true}));
        assert_eq!(before["dirty"], false);

        h.ok("session.reset", json!({}));
        let empty = h.ok("session.info", json!({"digest": true}));
        assert_ne!(empty["digest"], before["digest"]);
        assert_eq!(empty["filepath"], "");

        let opened = h.ok("session.open", json!({"path": path}));
        assert_eq!(opened["object_count"], 4);
        let after = h.ok("session.info", json!({"digest": true}));
        assert_eq!(after["digest"], before["digest"]);
        assert_eq!(after["filepath"], before["filepath"]);
        assert_eq!(after["file"], before["file"]);
        assert_eq!(after["dirty"], false);
    }

    #[test]
    fn shutdown_asks_the_daemon_to_stop() {
        let mut h = Harness::factory();
        h.state.dirty = true;
        let bye = h.ok("session.shutdown", json!({}));
        assert_eq!(
            bye,
            json!({"bye": true, "session_id": h.state.session_id, "pid": std::process::id()})
        );
        assert!(h.state.shutdown_requested);
        assert!(h.state.dirty, "stopping saves nothing and discards nothing");
    }

    #[test]
    fn info_exposes_producer_generation_scene_and_caches_digests() {
        let mut h = Harness::factory();
        let a = h.ok("session.info", json!({}));
        let gen0 = a["producer_generation"].as_u64().expect("producer_generation");
        assert_eq!(gen0, h.state.producer_generation());
        assert_eq!(a["scene"], "Scene");
        assert_eq!((h.state.digest_cache.hits, h.state.digest_cache.misses), (0, 0));

        // Read-only calls never bump producer_generation.
        let b = h.ok("session.info", json!({"digest": true}));
        assert_eq!(b["producer_generation"].as_u64(), Some(gen0));
        assert_eq!((h.state.digest_cache.hits, h.state.digest_cache.misses), (0, 1));
        let c = h.ok("session.info", json!({"digest": true}));
        assert_eq!(c["digest"], b["digest"]);
        assert_eq!(c["producer_generation"].as_u64(), Some(gen0));
        assert_eq!((h.state.digest_cache.hits, h.state.digest_cache.misses), (1, 1));

        // producer_digest is also cached across unchanged generations.
        let p1 = h.ok("session.info", json!({"producer": true}))["producer"].clone();
        let p2 = h.ok("session.info", json!({"producer": true}))["producer"].clone();
        assert_eq!(p1, p2);
        assert_eq!((h.state.digest_cache.hits, h.state.digest_cache.misses), (2, 2));

        // Binary session_info_binary caches sequence_digest and returns zero-JSON typed info.
        let s1 = session_info_binary(&h.engine, &mut h.state, true, None).unwrap();
        let s2 = session_info_binary(&h.engine, &mut h.state, true, None).unwrap();
        assert_eq!(s1, s2);
        assert_eq!(s1.scene, "Scene");
        assert_eq!(s1.producer_generation, gen0);
        assert_eq!(s1.sequence_digest.as_ref().map(String::len), Some(64));
        assert_eq!((h.state.digest_cache.hits, h.state.digest_cache.misses), (3, 3));

        // A mutating command bumps producer_generation and invalidates the cache.
        h.ok("session.reset", json!({}));
        let after = h.ok("session.info", json!({"digest": true}));
        assert_ne!(after["producer_generation"].as_u64(), Some(gen0));
        assert_ne!(after["digest"], b["digest"]);
    }
}
