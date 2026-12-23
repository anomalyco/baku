//! session.open: replace the scene with a .blend, optionally running the file's registered
//! text blocks as one transaction with the open.

use super::super::NativeCommandContext;
use super::super::support::{bool_param, invalid_state, not_found, shim, str_param};
use super::source;
use crate::handlers::script::MAX_AUTORUN_BLOCKS;
use ba_core::dom::{Checkpoint, NativeEngine};
use ba_protocol::CommandError;
use serde_json::{Value, json};
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::OnceLock;

/// Text.flags bit of a block Blender would register (use_module).
const TXT_ISSCRIPT: i64 = 1 << 4;

/// Runs a file's registered text blocks, named in datablock order, in the session that just
/// opened the file, and returns the names of the blocks it ran. The first failure is the
/// error, with the blocks that did run in `details.scripts_ran`.
pub type TextScriptRunner =
    fn(&mut NativeCommandContext<'_>, &[String]) -> Result<Vec<String>, CommandError>;

static TEXT_SCRIPT_RUNNER: OnceLock<TextScriptRunner> = OnceLock::new();

/// Install the runner `session.open run_scripts` hands a file's registered blocks to. The first
/// call wins.
pub fn set_text_script_runner(runner: TextScriptRunner) {
    let _ = TEXT_SCRIPT_RUNNER.set(runner);
}

thread_local! {
    static OPEN_REQUEST: RefCell<Option<Value>> = const { RefCell::new(None) };
}

/// The `session.open` request whose registered blocks are running on this thread: where a
/// [`TextScriptRunner`] reads the options that are its own (offline_assets,
/// no_default_extensions, disable_extension). None outside a runner.
pub fn open_request() -> Option<Value> {
    OPEN_REQUEST.with(|request| request.borrow().clone())
}

/// Publishes the request for the runner's time, and takes it back however the runner ends.
struct RequestScope(Option<Value>);

impl RequestScope {
    fn enter(request: &Value) -> Self {
        Self(OPEN_REQUEST.with(|slot| slot.replace(Some(request.clone()))))
    }
}

impl Drop for RequestScope {
    fn drop(&mut self) {
        OPEN_REQUEST.with(|slot| *slot.borrow_mut() = self.0.take());
    }
}

/// The session as it was before a `session.open run_scripts` replaced it.
struct PriorSession {
    checkpoint: Checkpoint,
    filepath: String,
    dirty: bool,
}

/// The objects in the whole document (bpy.data.objects), as a plain open reports them.
fn object_count(engine: &NativeEngine) -> usize {
    engine.document().ids("OB").count()
}

fn looks_like_python_text(name: &str, body: &str) -> bool {
    if name.ends_with(".py") {
        return true;
    }
    body.contains("bpy.app.handlers")
        || body.contains("import bpy")
        || body.contains("from bpy ")
        || body.lines().any(|line| {
            let trimmed = line.trim_start();
            trimmed.starts_with("def ")
                || trimmed.starts_with("import ")
                || trimmed.starts_with("from ")
        })
}

/// Warnings for Python auto-execute scripts (`use_module`) or `bpy.app.handlers`
/// text datablocks that Baku cannot execute (no CPython interpreter).
pub(crate) fn scene_python_script_warnings(engine: &NativeEngine) -> Vec<String> {
    let mut out = Vec::new();
    for handle in engine.items(ba_core::dom::Kind::Text) {
        let Ok(value) = engine.value(handle) else {
            continue;
        };
        let name = value.id_name().to_owned();
        let use_module = value.int("flags") & TXT_ISSCRIPT != 0;
        let body = engine.text_string(handle).unwrap_or_default();
        let has_handlers = body.contains("bpy.app.handlers");
        if has_handlers {
            out.push(format!(
                "Text datablock '{name}' references bpy.app.handlers: Baku has no CPython interpreter and does not execute Python frame/render handlers; scripted animation will not update across frames."
            ));
        } else if use_module && looks_like_python_text(&name, &body) {
            out.push(format!(
                "Text datablock '{name}' is marked Register (use_module) with Python source: Baku has no CPython interpreter and will not auto-execute Python scripts."
            ));
        }
    }
    out
}

/// Warnings surfaced on `session.open` for unsupported/missing mesh caches and
/// Python auto-execute / `bpy.app.handlers` text blocks.
fn scene_open_warnings(engine: &NativeEngine) -> Vec<String> {
    let mut warnings = Vec::new();
    for warning in engine.warnings() {
        if (warning.contains("MESH_SEQUENCE_CACHE")
            || warning.contains("MESH_CACHE")
            || warning.contains("unresolved saved cache"))
            && !warnings.iter().any(|seen| seen == warning)
        {
            warnings.push(warning.clone());
        }
    }
    for warning in scene_python_script_warnings(engine) {
        if !warnings.iter().any(|seen| seen == &warning) {
            warnings.push(warning);
        }
    }
    warnings
}

/// The names of the Text blocks the file registers (use_module), in datablock order. Two blocks
/// with one name cannot be told apart, so none is run.
fn registered_blocks(engine: &NativeEngine) -> Result<Vec<String>, String> {
    let texts: Vec<_> = engine.document().ids("TX").collect();
    if texts.len() > MAX_AUTORUN_BLOCKS {
        return Err(format!(
            "the file carries {} Text data-blocks, over the {MAX_AUTORUN_BLOCKS} a session.open runs",
            texts.len()
        ));
    }
    let mut names = BTreeSet::new();
    let mut registered = Vec::new();
    for text in texts {
        let name = text.id_name().to_string();
        if !names.insert(name.clone()) {
            return Err(format!(
                "two Text data-blocks are named '{name}'; a file's scripts cannot be told apart by name, so none is run"
            ));
        }
        if text.int("flags") & TXT_ISSCRIPT != 0 {
            registered.push(name);
        }
    }
    Ok(registered)
}

/// Run the open file's registered blocks through `runner`.
fn run_blocks(
    ctx: &mut NativeCommandContext<'_>,
    params: &Value,
    runner: Option<TextScriptRunner>,
) -> Result<Vec<String>, CommandError> {
    let blocks = registered_blocks(ctx.engine).map_err(|message| {
        invalid_state(format!(
            "session.open: reading bpy.data.texts failed: {message}"
        ))
        .with_hint(format!(
            "run_scripts runs the file's registered Text data-blocks, so they must be readable: at most {MAX_AUTORUN_BLOCKS} of them, with distinct names. Open the file without run_scripts to keep its scene and skip its programs."
        ))
    })?;
    if blocks.is_empty() {
        return Ok(Vec::new());
    }
    let Some(runner) = runner else {
        return Err(invalid_state(format!(
            "session.open run_scripts: the file registers {} text block(s) and this session has no Psychoscript runner for them",
            blocks.len()
        ))
        .with_hint("Open the file without run_scripts to keep its scene and skip its programs.")
        .with_details(json!({"scripts": blocks, "scripts_ran": []})));
    };
    let _scope = RequestScope::enter(params);
    runner(ctx, &blocks)
}

pub(super) fn handle_open(
    ctx: &mut NativeCommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    open_with(ctx, params, TEXT_SCRIPT_RUNNER.get().copied())
}

/// session.open with `runner` for the file's registered blocks.
fn open_with(
    ctx: &mut NativeCommandContext<'_>,
    params: &Value,
    runner: Option<TextScriptRunner>,
) -> Result<Value, CommandError> {
    // Already home-expanded by the registry.
    let path = str_param(params, "path").unwrap_or("");
    let (resolved, report, access) =
        source::open(ctx, path, bool_param(params, "read_only", false))?;
    let path = resolved.as_str();
    // The session's file is absolute, so what the scene names relative to it resolves the
    // same from anywhere; the result names the path as it was given.
    let file = source::absolute(Path::new(path))?;
    if !file.exists() {
        return Err(not_found(format!(
            "Blend file not found: {}",
            file.display()
        )));
    }
    // The open is one transaction: with run_scripts, the session as it is now is kept first, so
    // a block that fails leaves it exactly as it was (its file, its dirty flag, its objects)
    // instead of a different file marked clean.
    let prior = bool_param(params, "run_scripts", false).then(|| PriorSession {
        checkpoint: ctx.engine.checkpoint(),
        filepath: ctx.engine.file_path(),
        dirty: ctx.state.dirty,
    });
    // Opening executes nothing: a file's text blocks run only through run_scripts, below.
    let objects = ctx.engine.file_open(&file).map_err(shim)?;
    ctx.state.dirty = false;
    let mut result = json!({"path": path, "object_count": objects, "dirty": false});
    let open_warnings = scene_open_warnings(ctx.engine);
    if !open_warnings.is_empty() {
        result["warnings"] = json!(open_warnings);
    }
    source::attach(&mut result, report);
    let old_access = std::mem::replace(&mut ctx.state.access, access);
    let old_source = ctx.state.loaded_source.take();
    let old_metal_tile_cap = ctx.state.metal_tile_cap.take();
    let old_replica_sync = ctx.state.replica_sync.take();
    let old_blood_scene = ctx.state.blood_scene.take();
    // The external files the replaced scene read are no inputs of this one.
    let old_inputs = std::mem::take(&mut ctx.state.inputs);
    source::loaded(ctx, &result);
    let Some(prior) = prior else {
        // A plain open: the file is loaded, nothing ran, and the session is clean whatever the
        // one it replaced was. Retire any warm out-of-process renderer so stale Cycles scene,
        // shader, mesh, and attribute state cannot survive across documents.
        crate::render_executor::reset();
        crate::set_dirty_override(Some(false));
        return Ok(result);
    };
    match run_blocks(ctx, params, runner) {
        Ok(ran) => {
            // From the live scene after the blocks, not from what the open returned: a block may
            // have added objects, or saved the file under another path.
            crate::render_executor::reset();
            let filepath = ctx.engine.file_path();
            let dirty = ctx.state.dirty;
            result["scripts_ran"] = json!(ran);
            result["object_count"] = json!(object_count(ctx.engine));
            result["filepath"] = json!((!filepath.is_empty()).then_some(filepath));
            result["dirty"] = json!(dirty);
            crate::set_dirty_override(Some(dirty));
            Ok(result)
        }
        Err(error) => {
            let error = rollback_open(ctx, prior, error, &result);
            if error
                .details
                .as_ref()
                .is_some_and(|details| details["rolled_back"] == true)
            {
                ctx.state.access = old_access;
                ctx.state.loaded_source = old_source;
                ctx.state.metal_tile_cap = old_metal_tile_cap;
                ctx.state.replica_sync = old_replica_sync;
                ctx.state.blood_scene = old_blood_scene;
                ctx.state.inputs = old_inputs;
            } else {
                crate::render_executor::reset();
            }
            Err(error)
        }
    }
}

/// A failed `session.open run_scripts`: the whole prior session comes back (its file, its dirty
/// flag and its objects), or, when that restore itself fails, the error says precisely what the
/// open left behind, so a caller never reads a half-open file as its old session.
fn rollback_open(
    ctx: &mut NativeCommandContext<'_>,
    prior: PriorSession,
    mut error: CommandError,
    opened: &Value,
) -> CommandError {
    let mut details = error
        .details
        .take()
        .filter(Value::is_object)
        .unwrap_or_else(|| json!({}));
    match ctx.engine.restore(&prior.checkpoint) {
        Ok(()) => {
            ctx.state.dirty = prior.dirty;
            crate::set_dirty_override(Some(prior.dirty));
            details["rolled_back"] = json!(true);
            details["scene"] = json!({
                "filepath": (!prior.filepath.is_empty()).then_some(prior.filepath.as_str()),
                "dirty": prior.dirty,
                "objects": object_count(ctx.engine),
            });
            error.fix_hint = Some(match error.fix_hint.take() {
                Some(hint) => format!(
                    "{hint} The session was rolled back: {} is open again, as it was before the open.",
                    if prior.filepath.is_empty() {
                        "an unsaved scene"
                    } else {
                        prior.filepath.as_str()
                    }
                ),
                None => "The session was rolled back to before the open.".to_string(),
            });
        }
        Err(failure) => {
            // The open committed and the prior session could not be brought back: say exactly
            // what is open now, and keep the prior scene on disk for the caller to recover.
            let filepath = ctx.engine.file_path();
            details["committed"] = json!(true);
            details["filepath"] = json!((!filepath.is_empty()).then_some(filepath));
            details["object_count"] = json!(object_count(ctx.engine));
            details["dirty"] = json!(ctx.state.dirty);
            details["restore_error"] = json!(failure.message);
            details["opened"] = opened.clone();
            if details.get("scripts_ran").is_none() {
                details["scripts_ran"] = json!([]);
            }
            let copy = ctx.state.scratch_dir.join(format!(
                "session-open-prior-{}.blend",
                ctx.state.command_count
            ));
            let recovery = match std::fs::write(&copy, prior.checkpoint.exact_save()) {
                Ok(()) => {
                    details["recovery_file"] = json!(copy.to_string_lossy());
                    format!(
                        " The scene before the open is kept at {} (details.recovery_file): open it with session.open to recover it.",
                        copy.display()
                    )
                }
                Err(_) => String::new(),
            };
            let committed = format!(
                "The open committed and the session could not be restored: the scene is now what the open loaded, and the blocks before the failure already ran.{recovery}"
            );
            error.fix_hint = Some(match error.fix_hint.take() {
                Some(hint) => format!("{hint} {committed}"),
                None => committed,
            });
            crate::set_dirty_override(Some(true));
        }
    }
    error.details = Some(details);
    error
}

#[cfg(test)]
mod tests {
    use super::super::super::testkit::Harness;
    use super::*;
    use ba_core::dom::Kind;
    use ba_protocol::ErrorCode;

    /// A saved factory scene with one registered and one plain text block per name given.
    fn scene_with_texts(h: &mut Harness, registered: &[&str], plain: &[&str]) -> String {
        for (names, register) in [(registered, true), (plain, false)] {
            for name in names {
                let text = h.engine.create_text(name, "D.objects").expect("text");
                h.engine
                    .set_json(text, "use_module", json!(register))
                    .expect("use_module");
            }
        }
        let path = h.path("scripted.blend");
        h.ok("session.save", json!({"path": path}));
        h.ok("session.reset", json!({}));
        path
    }

    /// A runner that adds one object per block, as a block that edits the scene would.
    fn adding_runner(
        ctx: &mut NativeCommandContext<'_>,
        blocks: &[String],
    ) -> Result<Vec<String>, CommandError> {
        for block in blocks {
            ctx.engine
                .create_object(&format!("from {block}"), None)
                .map_err(shim)?;
            ctx.state.dirty = true;
        }
        Ok(blocks.to_vec())
    }

    /// A runner whose second block fails after the first one edited the scene.
    fn failing_runner(
        ctx: &mut NativeCommandContext<'_>,
        blocks: &[String],
    ) -> Result<Vec<String>, CommandError> {
        ctx.engine.create_object("half done", None).map_err(shim)?;
        ctx.state.dirty = true;
        Err(
            CommandError::new(ErrorCode::ScriptError, format!("'{}' threw", blocks[1]))
                .with_hint("Fix the block.")
                .with_details(json!({"text": blocks[1], "scripts_ran": [blocks[0]]})),
        )
    }

    /// Which options the runner saw, as the names it "ran".
    fn reporting_runner(
        _ctx: &mut NativeCommandContext<'_>,
        _blocks: &[String],
    ) -> Result<Vec<String>, CommandError> {
        let request = open_request().expect("the open's request");
        Ok(vec![format!(
            "offline={} bundled={} disabled={}",
            request["offline_assets"],
            request["no_default_extensions"],
            request["disable_extension"]
        )])
    }

    fn open_adding(
        ctx: &mut NativeCommandContext<'_>,
        params: &Value,
    ) -> Result<Value, CommandError> {
        open_with(ctx, params, Some(adding_runner))
    }

    fn open_failing(
        ctx: &mut NativeCommandContext<'_>,
        params: &Value,
    ) -> Result<Value, CommandError> {
        open_with(ctx, params, Some(failing_runner))
    }

    fn open_reporting(
        ctx: &mut NativeCommandContext<'_>,
        params: &Value,
    ) -> Result<Value, CommandError> {
        open_with(ctx, params, Some(reporting_runner))
    }

    fn open_without_runner(
        ctx: &mut NativeCommandContext<'_>,
        params: &Value,
    ) -> Result<Value, CommandError> {
        open_with(ctx, params, None)
    }

    #[test]
    fn open_replaces_the_scene_and_is_clean() {
        let mut h = Harness::factory();
        let path = h.path("scene.blend");
        h.ok("session.save", json!({"path": path}));
        let digest = h.ok("session.info", json!({"digest": true}))["digest"].clone();
        let saved = h.engine.document().as_bytes().to_vec();

        let reset = h.ok("session.reset", json!({}));
        assert_eq!(reset["object_count"], 0);
        assert_eq!(h.engine.file_path(), "");
        h.state.dirty = true;

        let opened = h.ok("session.open", json!({"path": path}));
        assert_eq!(
            opened,
            json!({"path": path, "object_count": 3, "dirty": false})
        );
        assert_eq!(h.engine.file_path(), path);
        assert!(
            !h.state.dirty,
            "an opened file is clean whatever it replaced"
        );
        assert_eq!(h.engine.document().as_bytes(), saved);
        let info = h.ok("session.info", json!({"digest": true}));
        assert_eq!(info["digest"], digest);
        assert_eq!(info["filepath"], json!(path));
        assert_eq!(info["dirty"], false);
    }

    #[test]
    fn a_missing_or_corrupt_file_leaves_the_session() {
        let mut h = Harness::factory();
        let home = h.path("home.blend");
        h.ok("session.save", json!({"path": home}));
        h.engine
            .rna_set_f32_array("D.objects[\"Cube\"].location", &[1.0, 2.0, 3.0])
            .unwrap();
        h.state.dirty = true;
        let before = h.engine.document().as_bytes().to_vec();

        let missing = h.path("missing.blend");
        let corrupt = h.path("corrupt.blend");
        std::fs::write(&corrupt, b"BLENDER17-01v0503 but nothing else").unwrap();
        for (path, code) in [
            (&missing, ErrorCode::NotFound),
            (&corrupt, ErrorCode::BlenderError),
        ] {
            for run_scripts in [false, true] {
                let error = h.err(
                    "session.open",
                    json!({"path": path, "run_scripts": run_scripts}),
                );
                assert_eq!(error.code, code, "{path}: {}", error.message);
                assert_eq!(h.engine.document().as_bytes(), before, "{path}");
                assert_eq!(h.engine.file_path(), home, "{path}");
                assert!(h.state.dirty, "{path}");
            }
        }
        let error = h.err("session.open", json!({"path": missing}));
        assert!(error.message.contains(&missing), "{}", error.message);
        for params in [json!({}), json!({"path": ""})] {
            assert_eq!(
                h.err("session.open", params).code,
                ErrorCode::ValidationError
            );
        }
    }

    #[test]
    fn read_only_opens_without_taking_the_scene() {
        let mut h = Harness::factory();
        let path = h.path("scene.blend");
        h.ok("session.save", json!({"path": path}));
        let opened = h.ok("session.open", json!({"path": path, "read_only": true}));
        assert_eq!(opened["read_only"], true);
        assert!(h.state.access.read_only);
        assert_eq!(h.ok("session.info", json!({}))["read_only"], true);
        let refused = h.err("session.save", json!({"path": path}));
        assert_eq!(refused.code, ErrorCode::InvalidState);
        // Opened again for editing, the session saves.
        let opened = h.ok("session.open", json!({"path": path}));
        assert!(opened.get("read_only").is_none());
        h.ok("session.save", json!({"path": path}));

        // A render replica never takes a scene for editing.
        h.state.render_replica = true;
        let replica = h.ok("session.open", json!({"path": path}));
        assert_eq!(replica["read_only"], true);
    }

    #[test]
    fn run_scripts_without_registered_blocks_runs_nothing() {
        let mut h = Harness::factory();
        let path = scene_with_texts(&mut h, &[], &["notes"]);
        h.reg.register("session.open", open_without_runner);
        let opened = h.ok("session.open", json!({"path": path, "run_scripts": true}));
        assert_eq!(opened["scripts_ran"], json!([]));
        assert_eq!(opened["object_count"], 3);
        assert_eq!(opened["filepath"], json!(path));
        assert_eq!(opened["dirty"], false);
        assert!(!h.state.dirty);
    }

    #[test]
    fn run_scripts_without_a_runner_fails_closed() {
        let mut h = Harness::factory();
        let path = scene_with_texts(&mut h, &["boot"], &[]);
        let home = h.path("home.blend");
        h.ok("session.save", json!({"path": home}));
        h.state.dirty = true;
        let before = h.engine.document().as_bytes().to_vec();
        h.reg.register("session.open", open_without_runner);

        let error = h.err("session.open", json!({"path": path, "run_scripts": true}));
        assert_eq!(error.code, ErrorCode::InvalidState);
        let details = error.details.unwrap();
        assert_eq!(details["rolled_back"], true);
        assert_eq!(details["scripts"], json!(["boot"]));
        assert_eq!(details["scripts_ran"], json!([]));
        assert!(error.fix_hint.unwrap().contains("without run_scripts"));
        assert_eq!(h.engine.document().as_bytes(), before);
        assert_eq!(h.engine.file_path(), home);
        assert!(h.state.dirty);
        // Without run_scripts the same file opens, and its blocks stay text.
        let opened = h.ok("session.open", json!({"path": path}));
        assert!(opened.get("scripts_ran").is_none());
    }

    #[test]
    fn run_scripts_runs_the_registered_blocks_in_order() {
        let mut h = Harness::factory();
        let path = scene_with_texts(&mut h, &["b_second", "a_first"], &["notes"]);
        let expected = registered_blocks(&{
            let mut probe = Harness::empty();
            probe.ok("session.open", json!({"path": path}));
            probe.engine
        })
        .unwrap();
        assert_eq!(expected.len(), 2);
        assert!(!expected.contains(&"notes".to_string()));

        h.reg.register("session.open", open_adding);
        let opened = h.ok("session.open", json!({"path": path, "run_scripts": true}));
        assert_eq!(opened["scripts_ran"], json!(expected));
        assert_eq!(opened["object_count"], 5, "read after the blocks ran");
        assert_eq!(opened["dirty"], true);
        assert_eq!(opened["filepath"], json!(path));
        assert!(
            h.state.dirty,
            "a block that edits the scene leaves it dirty"
        );
        assert!(h.engine.find(Kind::Object, "from a_first").is_ok());
        assert!(open_request().is_none(), "the request ends with the runner");
    }

    #[test]
    fn a_failing_block_rolls_the_whole_open_back() {
        let mut h = Harness::factory();
        let path = scene_with_texts(&mut h, &["one", "two"], &[]);
        // The session the open replaces: an edited, saved-elsewhere scene.
        let home = h.path("home.blend");
        h.engine.create_object("mine", None).unwrap();
        h.ok("session.save", json!({"path": home}));
        h.engine.create_object("unsaved", None).unwrap();
        h.state.dirty = true;
        h.state.access.stale = Some("/kept/access.blend".into());
        h.state.inputs.loaded(Path::new("/textures/wood.png"));
        let before = h.engine.document().as_bytes().to_vec();
        let commands = h.state.command_count;

        h.reg.register("session.open", open_failing);
        let error = h.err("session.open", json!({"path": path, "run_scripts": true}));
        assert_eq!(error.code, ErrorCode::ScriptError);
        let details = error.details.unwrap();
        assert_eq!(details["rolled_back"], true);
        assert_eq!(details["scripts_ran"].as_array().unwrap().len(), 1);
        assert_eq!(
            details["scene"],
            json!({"filepath": home, "dirty": true, "objects": 2})
        );
        let hint = error.fix_hint.unwrap();
        assert!(
            hint.starts_with("Fix the block. The session was rolled back"),
            "{hint}"
        );
        assert!(hint.contains(&home), "{hint}");

        assert_eq!(h.engine.document().as_bytes(), before);
        assert_eq!(h.engine.file_path(), home);
        assert!(h.state.dirty);
        assert_eq!(
            h.state.access.stale.as_deref(),
            Some(Path::new("/kept/access.blend"))
        );
        assert_eq!(
            h.state.command_count, commands,
            "a failed command is not counted"
        );
        assert!(h.engine.find(Kind::Object, "half done").is_err());
        assert!(
            !h.state.inputs.is_empty(),
            "the prior scene's inputs are back"
        );

        // A clean prior session comes back clean, and one without a file without one.
        let mut clean = Harness::factory();
        let before = clean.engine.document().as_bytes().to_vec();
        clean.reg.register("session.open", open_failing);
        let error = clean.err("session.open", json!({"path": path, "run_scripts": true}));
        let details = error.details.unwrap();
        assert_eq!(details["scene"]["filepath"], Value::Null);
        assert!(
            error
                .fix_hint
                .unwrap()
                .contains("an unsaved scene is open again")
        );
        assert_eq!(clean.engine.document().as_bytes(), before);
        assert_eq!(clean.engine.file_path(), "");
        assert!(!clean.state.dirty);
    }

    #[test]
    fn the_runner_reads_the_opens_own_options() {
        let mut h = Harness::factory();
        let path = scene_with_texts(&mut h, &["boot"], &[]);
        h.reg.register("session.open", open_reporting);
        let opened = h.ok(
            "session.open",
            json!({
                "path": path,
                "run_scripts": true,
                "offline_assets": true,
                "no_default_extensions": true,
                "disable_extension": ["a.b"],
            }),
        );
        assert_eq!(
            opened["scripts_ran"],
            json!(["offline=true bundled=true disabled=[\"a.b\"]"])
        );
        // The options are the runner's: a plain open takes them and runs nothing.
        let plain = h.ok(
            "session.open",
            json!({"path": path, "offline_assets": true, "disable_extension": []}),
        );
        assert!(plain.get("scripts_ran").is_none());
    }

    #[test]
    fn too_many_text_blocks_are_refused() {
        let mut h = Harness::empty();
        for index in 0..=MAX_AUTORUN_BLOCKS {
            h.engine.create_text(&format!("t{index:03}"), "").unwrap();
        }
        let error = registered_blocks(&h.engine).unwrap_err();
        assert!(error.contains("over the 64"), "{error}");
    }
}
