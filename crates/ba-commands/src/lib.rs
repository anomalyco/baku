//! In-process Rust command handlers for Baku.
//! Every handler executes on Blender main thread with direct FFI access to BlenderEngine.

pub mod blend_digest;
pub mod checkpoint;
pub mod compact;
pub mod eligibility;
pub mod eval;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod external;
pub mod file_rollback;
pub mod handlers;
pub mod mirror;
pub mod phases;
pub mod render_bake;
pub mod render_executor;
#[cfg(feature = "farm")]
pub mod render_export;
pub mod render_flush;
pub mod render_inputs;
#[cfg(feature = "farm")]
pub mod render_plan;
pub mod shots;
pub mod state;

use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::{SpecRegistry, check, coerce_params};
use blender_sys::BlenderEngine;
use serde_json::Value;
use std::collections::BTreeMap;

pub use state::SessionState;

/// The daemon binary's build identity (version, git commit, build date), set once at startup;
/// session.info reports it ("unknown" when unset, e.g. in-process tests).
pub static BUILD: std::sync::OnceLock<(&'static str, &'static str, &'static str)> =
    std::sync::OnceLock::new();

pub struct CommandContext<'a> {
    pub engine: &'a BlenderEngine,
    pub state: &'a mut SessionState,
    pub config: &'a mut BaConfig,
    pub registry: &'a SpecRegistry,
    pub registered_commands: &'a [String],
}

pub type HandlerFn = fn(&mut CommandContext<'_>, &Value) -> Result<Value, CommandError>;

thread_local! {
    /// The dirty flag the command running on this thread leaves, when its handler says so: see
    /// [`set_dirty_override`]. Cleared before every command and taken by its outcome.
    static DIRTY_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Set the dirty flag this command leaves, over the pre-command snapshot and the spec's
/// scene-write rule: for a handler whose partial outcome commits — `session.open run_scripts`
/// rolls the whole open back and restores the flag it found, a plain `session.open` leaves the
/// new file clean whatever the old session was — so the registry never reports a scene the
/// handler did not leave.
pub fn set_dirty_override(dirty: Option<bool>) {
    DIRTY_OVERRIDE.with(|cell| cell.set(dirty));
}

/// The override [`set_dirty_override`] set, taken so a later command starts from none.
fn take_dirty_override() -> Option<bool> {
    DIRTY_OVERRIDE.with(|cell| cell.replace(None))
}

/// The Freestyle style-module failure recorded for the render in progress, if any. The render
/// handlers fail before publishing; a GPU render lane reads it here too, so a failure that happened
/// inside the worker's engine is reported to the author instead of its last frame counting as a
/// successful render.
pub fn freestyle_script_error() -> Option<String> {
    ba_freestyle::last_script_error()
}

pub struct HandlerRegistry {
    handlers: BTreeMap<String, HandlerFn>,
    names: Vec<String>,
}

/// A request [`HandlerRegistry::admit`] accepted: its command has a handler and its params, read
/// as the spec's types, match the spec. Only `admit` makes one, so whatever runs one
/// ([`HandlerRegistry::run`]) needs no validation of its own.
#[derive(Debug, Clone)]
pub struct Admitted {
    cmd: String,
    /// Coerced to the spec's types, job-submission keys removed.
    params: Value,
    queued_at: Option<std::time::Instant>,
}

impl Admitted {
    /// Only daemon submissions join the actor queue. Direct dispatch, renderer replicas
    /// and prevalidated script post steps never wait for that actor.
    pub fn queued(mut self) -> Self {
        self.queued_at = Some(std::time::Instant::now());
        self
    }

    pub fn cmd(&self) -> &str {
        &self.cmd
    }

    /// Session RPCs carry the whole (bounded) script result in their frame.
    /// Set only after schema admission, never by an untrusted script parameter.
    pub fn inline_script_result(mut self) -> Self {
        debug_assert_eq!(self.cmd, "script.run");
        self.params["inline_result"] = Value::Bool(true);
        self
    }

    pub fn params(&self) -> &Value {
        &self.params
    }
}

impl HandlerRegistry {
    pub fn new() -> Self {
        ba_freestyle::register_hooks();
        let mut reg = Self {
            handlers: BTreeMap::new(),
            names: Vec::new(),
        };
        handlers::register_all(&mut reg);
        reg
    }

    pub fn register(&mut self, name: &str, f: HandlerFn) {
        self.handlers.insert(name.to_string(), f);
        self.names = self.handlers.keys().cloned().collect();
    }

    pub fn names(&self) -> Vec<String> {
        self.names.clone()
    }

    /// [`admit`](Self::admit), then [`run`](Self::run).
    pub fn dispatch(
        &self,
        cmd: &str,
        params: &Value,
        engine: &BlenderEngine,
        state: &mut SessionState,
        config: &mut BaConfig,
        specs: &SpecRegistry,
    ) -> Result<Value, CommandError> {
        let admitted = self.admit(cmd, params, specs)?;
        self.run(&admitted, engine, state, config, specs)
    }

    /// Everything that decides whether a request can run without the engine: the command is
    /// known and has a handler, and its params match the spec. The daemon calls it as a request
    /// arrives, before queueing it, so a bad request is answered at once whatever the queue holds.
    pub fn admit(
        &self,
        cmd: &str,
        params: &Value,
        specs: &SpecRegistry,
    ) -> Result<Admitted, CommandError> {
        let spec = specs.get(cmd).ok_or_else(|| {
            CommandError::new(
                ErrorCode::UnknownCommand,
                format!("Unknown command '{}'", cmd),
            )
            .with_hint("Run `ba commands` or `ba search <term>` to list available commands.")
        })?;
        if !self.handlers.contains_key(cmd) {
            return Err(CommandError::new(
                ErrorCode::UnknownCommand,
                format!("Handler not registered for '{}'", cmd),
            ));
        }

        let mut clean_params = if params.is_null() {
            serde_json::json!({})
        } else {
            params.clone()
        };
        if cmd == "render.frame" {
            // Direct in-process dispatch bypasses the server's alias pass.
            ba_spec::deprecated::canonicalize(cmd, &mut clean_params)
                .map_err(|message| CommandError::new(ErrorCode::ValidationError, message))?;
        }
        coerce_params(&mut clean_params, &spec.params_schema);
        if let Err(invalid) = check(cmd, &clean_params, &spec.params_schema) {
            return Err(
                CommandError::new(ErrorCode::ValidationError, invalid.message)
                    .with_hint(invalid.hint)
                    .with_details(invalid.details),
            );
        }
        // Job-submission keys are the daemon's; the handler sees only its own params.
        let (_, params) = handlers::jobs::extract_job_options(&clean_params);
        Ok(Admitted {
            cmd: cmd.to_string(),
            params,
            queued_at: None,
        })
    }

    /// Runs an admitted request on the engine: path expansion, the pending-evaluation flush
    /// (every command but the ones that pass it), then the handler.
    pub fn run(
        &self,
        admitted: &Admitted,
        engine: &BlenderEngine,
        state: &mut SessionState,
        config: &mut BaConfig,
        specs: &SpecRegistry,
    ) -> Result<Value, CommandError> {
        // A render's elapsed_ms is the whole call: the editor's sync and dispatch too.
        let started = std::time::Instant::now();
        let cmd = admitted.cmd();
        // The scene decides whether its Freestyle style scripts may run, and the session state
        // carries that bit: a fresh session's scene is the caller's own (trusted), a file's styles
        // are trusted only when session.open's run_scripts opted in, and a checkpoint resumes the
        // bit it recorded. Deriving the engine's bit from the state before every command means no
        // path — a plain open, a failed open, a rollback, a snapshot or a parked session — can
        // leave a grant behind that the current scene never had.
        engine.freestyle_set_allow_scripts(state.freestyle_scripts_trusted);
        let spec = specs.get(cmd).expect("admitted commands have a spec");
        let handler = self.handlers[cmd];
        let mut clean_params = admitted.params.clone();
        // A leading `~` or `//` is resolved here, once, for every command that takes a path.
        let path = engine.file_path();
        if state.command_count == 0
            && path.is_empty()
            && !state.render_replica
            && (matches!(cmd, "render.frame" | "render.sequence")
                || (cmd == "render.contact_sheet" && clean_params["images"].is_null()))
            && std::env::var("BAKU_AUTO_SESSION").as_deref() == Ok(state.session_id.as_str())
        {
            return Err(CommandError::new(
                ErrorCode::InvalidState,
                format!(
                    "Session '{}' started fresh with no open scene (previous daemon may have timed out or exited). Run session.open first.",
                    state.session_id
                ),
            ));
        }
        expand_path_params(cmd, &mut clean_params, &path)?;

        if !eval::passes(cmd) {
            eval::flush(engine, state)?;
        }
        let gpu = handlers::gpu::settings(config, engine.gpu_enabled());
        let prev_dirty = state.dirty;
        // script.run marks the session dirty itself when the program writes (prepare before the
        // first change, rna::end for the binding's writes, bulk.mesh_upload and bulk.vertex_groups):
        // a program that only reads leaves the flag as it found it.
        // session.save, session.open and session.reset own their dirty flags too.
        let script = cmd == "script.run";
        let manages_dirty = matches!(
            cmd,
            "script.run" | "session.save" | "session.open" | "session.reset"
        );
        if spec.writes_scene(&clean_params) && !manages_dirty {
            state.dirty = true;
        }
        let simple_fit = cmd == "camera.fit"
            && !["points", "reference", "frames"]
                .iter()
                .any(|k| clean_params.get(k).is_some());
        let fit_guard =
            (simple_fit && state.mirror.active()).then(|| mirror::RenderState::capture(engine));
        // A save that changes nothing a render reads keeps the acknowledged base: pending
        // patches stay pending (mirror::save_keeps_base). Any other save fences.
        let keeps_base = cmd == "session.save"
            && state.mirror.active()
            && mirror::save_keeps_base(engine, &clean_params);
        let save_guard =
            keeps_base.then(|| (mirror::RenderState::capture(engine), engine.file_path()));
        if !simple_fit
            && !keeps_base
            && !matches!(cmd, "script.run" | "mesh.bmesh_ops" | "config.set")
            && (spec.writes_scene(&clean_params)
                || matches!(
                    cmd,
                    "session.save"
                        | "session.open"
                        | "session.reset"
                        | "snapshot.restore"
                        | "asset.load"
                ))
        {
            state.mirror.invalidate();
        }
        let mut ctx = CommandContext {
            engine,
            state,
            config,
            registry: specs,
            registered_commands: &self.names,
        };
        set_dirty_override(None);
        let timing = ba_spec::specs::PHASE_COMMANDS
            .contains(&cmd)
            .then(phases::Scope::begin);
        let result = handlers::gpu::run_command(gpu, || handler(&mut ctx, &clean_params));
        let clock = timing.map(phases::Scope::finish);
        if spec.writes_scene(&clean_params)
            && (!script || !result.as_ref().is_ok_and(|v| v.get("changed").is_none()))
        {
            ctx.state.producer_generation = ctx.state.producer_generation.wrapping_add(1);
        }
        match result {
            Ok(mut val) => {
                if let Some(dirty) = take_dirty_override() {
                    ctx.state.dirty = dirty;
                }
                if let Some(guard) = fit_guard
                    && guard != mirror::RenderState::capture(engine)
                {
                    ctx.state.mirror.invalidate();
                }
                if let Some((render, file)) = save_guard
                    && (render != mirror::RenderState::capture(engine)
                        || file != engine.file_path())
                {
                    ctx.state.mirror.invalidate();
                }
                if let Some(clock) = clock {
                    let now = std::time::Instant::now();
                    let total = now.saturating_duration_since(started);
                    if let Some(elapsed) = val.get_mut("elapsed_ms") {
                        let ms = total.as_secs_f64() * 1000.0;
                        *elapsed = Value::from((ms * 100.0).round() / 100.0);
                    }
                    let queued =
                        started.saturating_duration_since(admitted.queued_at.unwrap_or(started));
                    clock.report(&mut val, queued, total, now);
                }
                // CPU Cycles also exports farm inputs and can hold a stale
                // master in memory. Record the same receipts at load time.
                {
                    let sources = &mut ctx.state.inputs;
                    let inspection = match cmd {
                        "session.open" | "session.reset" | "snapshot.restore" => {
                            sources.rebase(engine)
                        }
                        "asset.load" | "asset.import" => sources.imported(engine),
                        "session.save" if render_executor::enabled() => sources.refresh(engine),
                        _ => Ok(()),
                    };
                    // Unavailable disk inputs block the next GPU call, never authoring.
                    if let Err(err) = inspection
                        && render_executor::enabled()
                    {
                        val["render_input_error"] = Value::String(err.message);
                    }
                }
                ctx.state.command_count += 1;
                if ba_spec::accepts_detail(spec) && !compact::wants_detail(&clean_params) {
                    compact::compact(cmd, &clean_params, &mut val);
                }
                Ok(val)
            }
            Err(e) => {
                if simple_fit || keeps_base || cmd == "mesh.bmesh_ops" {
                    ctx.state.mirror.invalidate();
                }
                // A handler that committed a partial outcome says what the flag is now: restoring
                // the pre-command one would report a scene it did not leave (a failed open's new
                // file marked clean, or an unrelated file marked dirty).
                ctx.state.dirty = take_dirty_override().unwrap_or(prev_dirty);
                Err(e)
            }
        }
    }
}

impl Default for HandlerRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// Every command parameter that names a filesystem path: the one list `~` expansion walks,
/// so no handler expands a path of its own.
///
/// A dot descends one level (script.run's post.save). Post previews go through render.frame.
/// `render.contact_sheet`'s `images` is a string, an array of strings or an array of
/// `{path, frame}` rows; `script.run`'s `module_paths` and `config.set`'s
/// `script_module_paths` are arrays of directories. All are expanded item by item.
///
/// Script `fs` paths are deliberately absent: `script_fs` keeps them confined to the run's
/// root and module paths, where `~` is just a file name.
pub const PATH_PARAMS: &[(&str, &str)] = &[
    ("asset.catalog", "path"),
    ("asset.export", "path"),
    ("asset.import", "path"),
    ("asset.library", "path"),
    ("asset.load", "path"),
    ("bake.maps", "directory"),
    ("camera.fit", "reference"),
    ("camera.fit", "render"),
    ("config.set", "cache_dir"),
    ("config.set", "gpu_slot_prefix"),
    ("config.set", "script_module_paths"),
    ("export.glb", "path"),
    ("image.stats", "path"),
    ("image.stats", "paths"),
    ("image.stats", "mask"),
    ("image.diff", "a"),
    ("image.diff", "b"),
    ("image.diff", "sequence"),
    ("image.diff", "actual"),
    ("image.diff", "reference"),
    ("image.diff", "mask"),
    ("image.diff", "reference_mask"),
    ("image.diff", "crop_out"),
    ("image.diff", "heatmap_out"),
    ("image.save", "path"),
    ("render.contact_sheet", "images"),
    ("render.contact_sheet", "path"),
    ("render.frame", "path"),
    ("render.frame", "reference"),
    ("render.frame", "aov_dir"),
    ("render.sequence", "aov_dir"),
    ("render.sequence", "audio"),
    ("render.sequence", "encode_mp4"),
    ("render.sequence", "out_dir"),
    ("scene.lint", "baseline"),
    ("scene.lint", "save_baseline"),
    ("scene.lint", "crops"),
    ("script.run", "module_paths"),
    ("script.run", "path"),
    ("script.run", "post.save"),
    ("script.run", "root"),
    ("session.open", "path"),
    ("session.save", "path"),
    ("texture.delight", "image"),
    ("texture.delight", "out"),
    ("texture.extract", "image"),
    ("texture.extract", "out"),
    ("mesh.compare", "heatmap_out"),
    ("texture.project", "mesh"),
    ("texture.project", "mask"),
    ("texture.project", "views"),
    ("texture.project", "out"),
];

/// Expand one path the way Blender reads it: a leading `~` or `~/` against the home directory,
/// then a leading `//` against the open (or saved) .blend file's directory, lexically normalized.
/// `~user/...` and a `~` anywhere else are left as written.
pub fn expand_path(raw: &str, blend_file: &str) -> Result<String, CommandError> {
    let mut path = raw.to_string();
    if (path == "~" || path.starts_with("~/") || (cfg!(windows) && path.starts_with("~\\")))
        && let Some(text) = ba_protocol::platform::expand_home(&path).to_str()
    {
        path = text.to_string();
    }
    if let Some(rest) = path.strip_prefix("//") {
        if blend_file.is_empty() {
            return Err(CommandError::new(
                ErrorCode::InvalidState,
                format!(
                    "Cannot resolve Blender-relative path '{raw}': no .blend file is open or saved yet"
                ),
            ));
        }
        // Blender's "//" is the .blend's directory; BLI_path_abs normalizes it the same way.
        let parent = std::path::Path::new(blend_file)
            .parent()
            .unwrap_or_else(|| std::path::Path::new(""));
        let joined = normalize_path(&parent.join(rest));
        path = joined.to_string_lossy().into_owned();
    }
    Ok(path)
}

/// Resolve `.` and `..` lexically, as Blender does for a `//` path: no filesystem access, so a
/// symlink is never followed. `..` at a root (or after another `..`) stays put.
fn normalize_path(path: &std::path::Path) -> std::path::PathBuf {
    use std::path::Component;
    let mut out = std::path::PathBuf::new();
    for part in path.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => {
                let last = out.components().next_back();
                match last {
                    Some(Component::Normal(_)) => {
                        out.pop();
                    }
                    Some(Component::RootDir) | Some(Component::Prefix(_)) => {}
                    _ => out.push(".."),
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Expand a leading `~` (and, when `blend_file` is given, `//`) in a string value.
fn expand_string_in_place(value: &mut Value, blend_file: Option<&str>) -> Result<(), CommandError> {
    let Some(raw) = value.as_str() else {
        return Ok(());
    };
    let home = raw == "~" || raw.starts_with("~/") || (cfg!(windows) && raw.starts_with("~\\"));
    let relative = raw.starts_with("//") && blend_file.is_some();
    if !home && !relative {
        return Ok(());
    }
    let expanded = expand_path(raw, blend_file.unwrap_or_default())?;
    *value = Value::String(expanded);
    Ok(())
}

/// Expand a path parameter: a string, an array of strings and (for images) an array of
/// `{path, frame}` rows, each item on its own.
fn expand_value_in_place(value: &mut Value, blend_file: Option<&str>) -> Result<(), CommandError> {
    match value {
        Value::String(_) => expand_string_in_place(value, blend_file),
        Value::Array(items) => {
            for item in items.iter_mut() {
                match item {
                    Value::String(_) => expand_string_in_place(item, blend_file)?,
                    Value::Object(_) => {
                        if let Some(path) = item.get_mut("path") {
                            expand_string_in_place(path, blend_file)?;
                        }
                    }
                    _ => {}
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Expand the `~` (and `//`, except for `config.set`'s machine-global paths) of every path
/// parameter of `cmd` (see [`PATH_PARAMS`]). Called by [`HandlerRegistry::dispatch`] before the
/// handler, and by the daemon's control-plane `config.set`, which the actor runs without going
/// through dispatch.
pub fn expand_path_params(
    cmd: &str,
    params: &mut Value,
    blend_file: &str,
) -> Result<(), CommandError> {
    let Some(map) = params.as_object_mut() else {
        return Ok(());
    };
    // config holds machine-wide paths, not paths inside the open .blend: "//" stays as written.
    // Keep the caller's Blender-relative spelling when the library is stored,
    // even though the loader needs an absolute filename to open it.
    if cmd == "asset.load"
        && map.get("link") == Some(&Value::Bool(true))
        && map
            .get("path")
            .and_then(Value::as_str)
            .is_some_and(|s| s.starts_with("//"))
    {
        map.entry("relative").or_insert(Value::Bool(true));
    }
    let blend = (cmd != "config.set").then_some(blend_file);
    for &(name, key) in PATH_PARAMS {
        if name != cmd {
            continue;
        }
        let value = match key.split_once('.') {
            Some((outer, inner)) => map.get_mut(outer).and_then(|v| v.get_mut(inner)),
            None => map.get_mut(key),
        };
        if let Some(value) = value {
            expand_value_in_place(value, blend)?;
        }
    }
    Ok(())
}
