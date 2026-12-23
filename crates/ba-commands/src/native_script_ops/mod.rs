//! script.run on the document engine: a confined JavaScript program (Psychoscript) that reads
//! and edits the open .blend through `ba_core::dom::NativeEngine`, with no other engine behind it.
//!
//! The program runs on the calling thread for its whole duration, so its host functions are
//! direct calls: `D` and `C` (bpy's data and context) reach the document in place, `bulk.*` moves
//! mesh and vertex-group columns as typed arrays, `fs.*` reads and writes under one root, and
//! `ba.<group>.<cmd>(...)` goes to the session through [`CommandHost`], the one hook a session
//! plugs its command handlers into.
//!
//! A run is atomic unless it says otherwise: a program that throws, is cancelled or runs out of
//! budget leaves the document and every file it wrote as they were, and `rollback: true` runs a
//! program as a probe that never commits.
//!
//! Where the program came from decides what it may reach ([`ScriptOrigin`]): a caller's own
//! program has the session's authority, while a program a .blend carries gets a closed profile
//! of in-memory scene editing, enforced at the host boundary below JavaScript.
//!
//! `post` runs the session's commands once the program committed: `inspect`, `checkpoint`,
//! and the steps that publish a file for the caller, `save` (a fresh copy of the scene),
//! `preview` (its image) and `log` (one row of a JSONL file under the root). Every step is
//! admitted and every destination checked before the program's first write; a step that fails
//! afterwards is reported in the receipt, and the edit and what was published before it stand.
//!
//! Extensions are the session's ([`CommandHost::extensions_project`]): `ext:` imports and
//! `ba.extensions` load code verified against that project's lockfile, never against a
//! lockfile under the program's root, and a program a .blend carries has none. The operator
//! table is also a module, `import "bl_ops"`, whose `call` and `poll` go through the same
//! checks as `bpy.ops`. `ba.mesh.from_buffers` hands its typed arrays to the command typed,
//! beside its JSON.
//!
//! Deleting an object (`bpy.ops.object.delete`, `D.objects.remove`) unlinks its users as
//! Blender does: a child's parent, a constraint's target, a modifier's object, a camera slot
//! and a driver's variable let go of it. A property an F-curve or a driver the engine
//! evaluates animates reads as the scene's frame has it, as `matrix_world` does; what the
//! program wrote reads as written until the frame changes, and a key inserted after a frame
//! change stores the animated value.
//!
//! What this host does not do yet is refused where it is asked for, never done by halves:
//!
//! - `fs.write` through a hard link; removing a mesh attribute (`attributes.remove`); node
//!   groups other than shader trees; a driver's variables; options of `D.images.new` past
//!   its size; data functions that read or write a file (`D.images.load`, `Image.save`, ...).
//! - The operators whose body is a file reader or writer of the session (BVH, SVG, UV
//!   layout, FBX, glTF, the Cycles file tools): each is named in `host_io`'s table, where
//!   its entry point is bound, and refused until it is.
//! - Operators of the `bl_ops` table whose body needs what the document engine does not
//!   hold yet: edit mode and its selection, pose mode and bone data, the sequencer, rigid
//!   bodies, particle and fluid systems, grease pencil, Freestyle, geometry node groups, the
//!   3D cursor, the clipboard, a custom property's UI data and an action's slots. Such an
//!   operator's poll is false or its body throws at the first thing it cannot reach, and the
//!   document is as it was.
//!
//! And three things it does more coarsely than Blender: `changed` counts a data-block whose
//! stored records differ, a value-preserving rewrite included; a write to one element of a
//! vector on a record a data-block owns (a node socket, a modifier) is checked against drivers
//! and keys as a write of the whole vector; and `Mesh.materials` lists the materials in use,
//! where `Object.material_slots` keeps an empty slot's place.
//!
//! An operator whose body is JavaScript (the `bl_ops` table) is checked against the run's
//! policy before it runs, as a courtesy with a clear error: its body reaches the document only
//! through `D` and `C`, and it is their host functions that hold the boundary.

#[cfg(feature = "script")]
mod changes;
pub mod fs;
mod origin;
pub mod texts;

#[cfg(feature = "script")]
mod budget;
#[cfg(feature = "script")]
mod bulk;
#[cfg(feature = "script")]
mod columns;
#[cfg(feature = "script")]
mod describe;
#[cfg(feature = "script")]
mod extensions;
#[cfg(feature = "script")]
mod host_io;
#[cfg(feature = "script")]
mod modules;
#[cfg(feature = "script")]
mod node_types;
#[cfg(feature = "script")]
mod ops;
#[cfg(feature = "script")]
mod post;
#[cfg(feature = "script")]
mod post_files;
#[cfg(feature = "script")]
mod rna;
#[cfg(feature = "script")]
mod scope;
#[cfg(all(test, feature = "script"))]
mod tests;
#[cfg(feature = "script")]
mod vm;

pub use origin::{
    FILE_SCRIPT_ALLOWED_ROOTS, FILE_SCRIPT_DENIED_ROOTS, PERMISSION_DENIED, Policy, ScriptOrigin,
    canonical_operator, denied,
};

#[cfg(feature = "script")]
pub use budget::{budget_expired, outside_budget};
pub use fs::{FileTracking, RunFiles};
#[cfg(feature = "script")]
pub use host_io::{HostIo, HostIoCall};
#[cfg(feature = "script")]
pub use scope::{active_jail, in_script};

use ba_core::dom::NativeEngine;
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Whether the run should stop: its job was cancelled, its client left or the daemon is going
/// down. Called from the run's watcher thread as well as the session's.
pub type CancelCheck = Arc<dyn Fn() -> bool + Send + Sync>;

/// The session's commands, as a program reaches them: `await ba.<group>.<cmd>({...})`, and the
/// steps of `post`.
///
/// `dispatch` is the same path a request from a client takes (deprecated names, validation
/// against the command's spec, the handler), without the socket. It is called on the thread the
/// program runs on, in the order the program calls, and may change or replace the document.
pub trait CommandHost {
    /// Every command the session serves, by name. `script.run`, `job.*` and what the program's
    /// origin may not run are left out of its `ba` namespace here.
    fn commands(&self) -> Vec<String>;

    /// Whether the call may change the document (the command's `scene_write` for these
    /// parameters). A run of calls that cannot reports no change.
    fn writes_scene(&self, _cmd: &str, _params: &Value) -> bool {
        true
    }

    /// Check a call without running it, so `post` can refuse a bad step before the program's
    /// first write.
    fn admit(&self, _cmd: &str, _params: &Value) -> Result<(), CommandError> {
        Ok(())
    }

    /// Run one command against the document. A command that reads or writes files does so under
    /// [`active_jail`] when the program has file roots, and journals its tracked writes in
    /// [`Self::files`], so the run's rollback covers them.
    fn dispatch(
        &mut self,
        engine: &mut NativeEngine,
        cmd: &str,
        params: Value,
    ) -> Result<Value, CommandError>;

    /// The session's file journal. The program's `fs.write` goes through it, and so do the
    /// tracked writes of the commands it calls.
    fn files(&mut self) -> &mut dyn FileTracking;

    /// `post.save`: a `session.save` of a copy, after the run committed. `params.path` is a
    /// private name beside `published`, and `publish` checks the file the save wrote, links it
    /// to `published` and gives the save's result naming it. A session that records where its
    /// files come from reserves `published` before the save, as it does for a save to that
    /// path, and records the copy once `publish` returned; the save itself must not move the
    /// session to the private name.
    fn save_copy(
        &mut self,
        engine: &mut NativeEngine,
        params: Value,
        published: &Path,
        publish: &mut dyn FnMut(Value) -> Result<Value, CommandError>,
    ) -> Result<Value, CommandError> {
        let _ = published;
        let value = self.dispatch(engine, "session.save", params)?;
        publish(value)
    }

    /// The project directory the session bound extensions to (`--extensions`,
    /// `BAKU_EXTENSIONS` or the user's configuration), whose lockfile pins what an `ext:`
    /// import loads. A program's root never binds one.
    fn extensions_project(&self) -> Option<PathBuf> {
        None
    }

    /// Where the session keeps the path of the one review image a posted take left in its
    /// scratch directory: `post.preview` puts the new one there and removes the one before it.
    /// None keeps every such image.
    fn review_slot(&mut self) -> Option<&mut Option<PathBuf>> {
        None
    }

    /// Whether the session holds unsaved edits (`D.is_dirty`), when tracked by the host.
    fn is_dirty(&self, _engine: &NativeEngine) -> Option<bool> {
        None
    }

    /// Stamp newly imported external media files at load time before later script writes.
    fn media_imported(&mut self, _engine: &NativeEngine, _path: Option<&Path>) {}

    /// Re-stamp reloaded external media (e.g. `Image.reload()`).
    fn media_reloaded(&mut self, _engine: &NativeEngine, _path: Option<&Path>) {}
}

/// A session that serves no command: `D`, `C`, `bulk` and `fs` alone.
pub struct NoCommands {
    files: RunFiles,
}

impl NoCommands {
    /// `scratch_dir` holds what the files a failed run wrote are put back from.
    pub fn new(scratch_dir: &Path, config: &BaConfig) -> Self {
        Self {
            files: RunFiles::new(scratch_dir, config.file_rollback_max_bytes),
        }
    }
}

impl CommandHost for NoCommands {
    fn files(&mut self) -> &mut dyn FileTracking {
        &mut self.files
    }

    fn commands(&self) -> Vec<String> {
        Vec::new()
    }

    fn dispatch(
        &mut self,
        _engine: &mut NativeEngine,
        cmd: &str,
        _params: Value,
    ) -> Result<Value, CommandError> {
        Err(CommandError::new(
            ErrorCode::InvalidState,
            format!("{cmd}: this session serves no commands to a program"),
        ))
    }
}

/// What a run works on: the document, the session's settings and file journal, and its commands.
pub struct Session<'a> {
    pub engine: &'a mut NativeEngine,
    pub config: &'a BaConfig,
    /// Where a large result is written.
    pub scratch_dir: &'a Path,
    /// The session's command counter, which names this run's result file.
    pub command_count: u64,
    pub commands: &'a mut dyn CommandHost,
    pub cancel: Option<CancelCheck>,
}

/// The largest wall clock one `session.open`'s `run_scripts` may take, all blocks together.
pub const MAX_AUTORUN_MS: u64 = 300_000;

/// The most Text data-blocks a file's `run_scripts` runs, the most source bytes one of them may
/// hold and the most they may hold together.
pub const MAX_AUTORUN_BLOCKS: usize = 64;
pub const MAX_AUTORUN_BLOCK_SOURCE_BYTES: usize = 4 << 20;
pub const MAX_AUTORUN_SOURCE_BYTES: usize = 16 << 20;

/// The most bytes of a run's compact JSON return value its result holds; a larger one is written
/// to a file in the session's scratch dir instead.
pub const MAX_RESULT_BYTES: usize = 32 << 10;

/// The program's budget: timeout_ms, else config.default_timeout_ms.
pub fn timeout_ms(params: &Value, config: &BaConfig) -> u64 {
    budget(params, config).0
}

/// The program's budget in ms and the setting it comes from.
pub fn budget(params: &Value, config: &BaConfig) -> (u64, &'static str) {
    match params.get("timeout_ms").and_then(Value::as_u64) {
        Some(ms) => (ms.max(1), "timeout_ms"),
        None => (
            config.default_timeout_ms.max(1),
            "config.default_timeout_ms",
        ),
    }
}

/// The cap on the program's reachable memory in MiB.
pub fn max_heap_mb(params: &Value) -> u64 {
    params
        .get("max_heap_mb")
        .and_then(Value::as_u64)
        .unwrap_or(4096)
        .max(1)
}

/// The cap on the JSON of the program's result in MiB.
pub fn max_result_mb(params: &Value) -> u64 {
    params
        .get("max_result_mb")
        .and_then(Value::as_u64)
        .unwrap_or(64)
        .max(1)
}

/// The cap on the objects the program holds live at once.
pub fn max_objects(params: &Value) -> u64 {
    engine_cap(params, "max_objects", 20_000_000)
}

/// The cap on the strings the program holds live at once.
pub fn max_strings(params: &Value) -> u64 {
    engine_cap(params, "max_strings", 24_000_000)
}

/// The cap on an array's length (and, times 8, an ArrayBuffer's bytes).
pub fn max_array_length(params: &Value) -> u64 {
    engine_cap(params, "max_array_length", 67_108_864)
}

fn engine_cap(params: &Value, key: &str, default: u64) -> u64 {
    params
        .get(key)
        .and_then(Value::as_u64)
        .unwrap_or(default)
        .clamp(1, u64::from(u32::MAX))
}

/// The cap on the bytes of logs kept.
pub fn max_output_bytes(params: &Value) -> u64 {
    params
        .get("max_output_bytes")
        .and_then(Value::as_u64)
        .unwrap_or(4 << 20)
        .max(1)
}

/// Whether this build runs Psychoscript at all.
pub fn scripts_available() -> bool {
    cfg!(feature = "script")
}

#[cfg(not(feature = "script"))]
pub fn in_script() -> bool {
    false
}

/// The JavaScript every run carries, by module id: the builtin modules and the program's first
/// line ("<program>").
#[cfg(feature = "script")]
pub fn js_sources() -> Vec<(&'static str, String)> {
    modules::sources()
        .iter()
        .map(|(id, source)| (*id, source.clone()))
        .chain([("<program>", modules::STUB.to_string())])
        .collect()
}

/// `script.run`: run the program `params` names (code, path or text), then its `post` steps.
#[cfg(feature = "script")]
pub fn handle_run(session: &mut Session<'_>, params: &Value) -> Result<Value, CommandError> {
    post::handle_run(session, params)
}

/// Run one program from `origin` without post steps.
#[cfg(feature = "script")]
pub fn run(
    session: &mut Session<'_>,
    params: &Value,
    origin: ScriptOrigin,
) -> Result<Value, CommandError> {
    vm::run(session, params, origin)
}

#[cfg(not(feature = "script"))]
pub fn handle_run(_session: &mut Session<'_>, _params: &Value) -> Result<Value, CommandError> {
    Err(CommandError::new(
        ErrorCode::InvalidState,
        "script.run is not built into this ba-daemon (built with --no-default-features)",
    )
    .with_hint("Rebuild ba-daemon with its default features to run scripts."))
}

/// `session.open`'s `run_scripts`: every Text data-block the file registers runs in the confined
/// VM, in bpy.data.texts order, each atomic and with the default caps (no root, no module paths:
/// nothing comes from the file but the source). Returns the names run, in order.
///
/// The blocks are read before the first one runs, so a block that renames, replaces or removes a
/// later one cannot change what runs. The run stops if a block replaces the file or the request
/// is cancelled; the first failure stops it, with that block's name in the error and the blocks
/// that did run in `details.scripts_ran`.
#[cfg(feature = "script")]
pub fn run_text_scripts(
    session: &mut Session<'_>,
    request: &Value,
) -> Result<Vec<String>, CommandError> {
    use serde_json::json;
    use std::time::{Duration, Instant};

    fn with_autorun_details(error: CommandError, name: &str, ran: &[String]) -> CommandError {
        let mut details = error.details.clone().unwrap_or_else(|| json!({}));
        if let Value::Object(map) = &mut details {
            map.insert("text".into(), json!(name));
            map.insert("scripts_ran".into(), json!(ran));
            map.insert("origin".into(), json!(ScriptOrigin::BlendAutoRun.as_str()));
        }
        CommandError {
            details: Some(details),
            ..error
        }
    }
    fn out_of_time(elapsed: Duration, message: String) -> CommandError {
        CommandError::new(ErrorCode::Timeout, message)
            .with_hint(
                "A file's programs share one wall clock per session.open; run the rest with script.run text after opening the file, or open it without run_scripts.",
            )
            .with_details(json!({
                "kind": "TimeoutExceeded",
                "timeout_ms": MAX_AUTORUN_MS,
                "elapsed_ms": (elapsed.as_secs_f64() * 1000.0).round(),
            }))
    }

    if in_script() {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            "session.open: run_scripts cannot start inside a running program",
        ));
    }
    // The clock starts before the blocks are read: that work is the file's too.
    let started = Instant::now();
    let blocks = texts::registered(
        session.engine,
        MAX_AUTORUN_BLOCKS,
        MAX_AUTORUN_BLOCK_SOURCE_BYTES,
        MAX_AUTORUN_SOURCE_BYTES,
    )
    .map_err(|message| {
        CommandError::new(
            ErrorCode::InvalidState,
            format!("session.open: reading bpy.data.texts failed: {message}"),
        )
        .with_hint(
            "run_scripts runs the file's registered Text data-blocks, so they must be readable: at most MAX_AUTORUN_BLOCKS of them, one block at most MAX_AUTORUN_BLOCK_SOURCE_BYTES and all together at most MAX_AUTORUN_SOURCE_BYTES, with distinct names. Open the file without run_scripts to keep its scene and skip its programs.",
        )
    })?;
    let (frozen_ms, frozen_from) = budget(&json!({}), session.config);
    let total = Duration::from_millis(MAX_AUTORUN_MS);
    let generation = session.engine.file_generation();
    let replaced = || {
        CommandError::new(
            ErrorCode::InvalidState,
            "session.open: the file was replaced by a Text block during run_scripts; the session is not the file that was opened",
        )
        .with_hint(
            "A file's registered programs run against the file that was opened, in order: one that opens, resets or restores another file ends the run.",
        )
    };
    let mut ran: Vec<String> = Vec::new();
    for block in &blocks {
        if session.cancel.as_ref().is_some_and(|check| check()) {
            let error = CommandError::new(
                ErrorCode::JobCancelled,
                format!(
                    "session.open: run_scripts was cancelled before '{}' ran",
                    block.name
                ),
            );
            return Err(with_autorun_details(error, &block.name, &ran));
        }
        let elapsed = started.elapsed();
        if elapsed >= total {
            let error = out_of_time(
                elapsed,
                format!(
                    "session.open: run_scripts took its whole {MAX_AUTORUN_MS} ms budget before '{}' ran ({} block(s) ran)",
                    block.name,
                    ran.len()
                ),
            );
            return Err(with_autorun_details(error, &block.name, &ran));
        }
        if session.engine.file_generation() != generation {
            return Err(with_autorun_details(replaced(), &block.name, &ran));
        }
        let remaining = (total - elapsed).as_millis().max(1) as u64;
        // Nothing comes from the file or the config: no root, no module paths, the default
        // caps. The result is discarded, so no block writes a file for a payload nobody sees.
        let params = json!({
            "code": block.source,
            "atomic": true,
            "module_paths": [],
            "timeout_ms": frozen_ms.min(remaining),
            "timeout_source": frozen_from,
            "discard_result": true,
            "program_name": block.name,
            "offline_assets": request["offline_assets"],
        });
        if let Err(error) = vm::run(session, &params, ScriptOrigin::BlendAutoRun) {
            return Err(with_autorun_details(error, &block.name, &ran));
        }
        ran.push(block.name.clone());
    }
    // The last block is not exempt: a program that ran to its end can still have replaced the
    // file or used the whole clock.
    let last = ran.last().map(String::as_str).unwrap_or("");
    if session.engine.file_generation() != generation {
        return Err(with_autorun_details(replaced(), last, &ran));
    }
    let elapsed = started.elapsed();
    if elapsed >= total {
        let error = out_of_time(
            elapsed,
            format!(
                "session.open: run_scripts took its whole {MAX_AUTORUN_MS} ms budget ({} block(s) ran)",
                ran.len()
            ),
        );
        return Err(with_autorun_details(error, last, &ran));
    }
    Ok(ran)
}

/// Without the VM there is nothing to run a file's scripts with.
#[cfg(not(feature = "script"))]
pub fn run_text_scripts(
    _session: &mut Session<'_>,
    _request: &Value,
) -> Result<Vec<String>, CommandError> {
    Err(CommandError::new(
        ErrorCode::InvalidState,
        "session.open run_scripts needs script.run's confined VM, and this ba-daemon was built without it (--no-default-features)",
    )
    .with_hint("Rebuild ba-daemon with its default features to run a file's Psychoscript text blocks."))
}
