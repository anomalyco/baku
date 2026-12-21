//! Bake and GPU physics commands over the native scene engine.
//!
//! Every handler here reads and writes one `ba_core::dom::NativeEngine` document and runs its
//! solver in a workspace GPU crate. Nothing in this module loads the Blender library, so the
//! command registry can adopt these handlers without changing a command's contract.
//!
//! A command that fails leaves the document as it found it: [`dispatch`] runs the handler in a
//! transaction and publishes only a successful result.
#![forbid(unsafe_code)]

pub mod bake;
pub mod bake_geometry;
pub mod bake_maps;
pub mod cloth;
pub mod cycles_bake;
pub mod fluid;
pub mod gpu_hook;
pub(crate) mod registry;
pub mod rigid;
pub(crate) mod scene;
pub(crate) mod sdna;
pub mod softbody;
pub(crate) mod xform;

pub use ba_core::dom::{Handle, Kind, NativeEngine, ResetSpec};
pub use gpu_hook::GpuHooks;

use ba_protocol::{CommandError, ErrorCode};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// Services the session supplies to a native command: where files may be written, the rollback
/// journal, GPU admission and the standalone render worker.
pub trait Host {
    /// The absolute path a command may read (`write: false`) or replace (`write: true`).
    fn resolve(&self, path: &Path, write: bool) -> Result<PathBuf, CommandError>;
    /// Called once before a file is created or replaced, so a rollback can restore it.
    fn before_write(&mut self, _path: &Path) -> Result<(), CommandError> {
        Ok(())
    }
    /// Called after a file announced with [`Host::before_write`] was published.
    fn after_write(&mut self, _path: &Path) {}
    /// Whether this session may use a GPU at all.
    fn gpu_enabled(&self) -> bool {
        true
    }
    /// Hold a solver slot until the returned guard is dropped.
    fn gpu_slot(&mut self) -> Result<Box<dyn std::any::Any>, CommandError> {
        Ok(Box::new(()))
    }
    /// The standalone Cycles worker executable, when the session knows where it is.
    fn cycles_worker(&self) -> Option<PathBuf> {
        None
    }
    /// True once the running job was cancelled.
    fn cancelled(&self) -> bool {
        false
    }
}

/// A host without a session: paths resolve against `root` (or the working directory), and
/// with a root nothing outside it is read or written.
#[derive(Clone, Debug, Default)]
pub struct DirectHost {
    pub root: Option<PathBuf>,
    pub cycles_worker: Option<PathBuf>,
}

impl DirectHost {
    pub fn rooted(root: impl Into<PathBuf>) -> Self {
        Self {
            root: Some(root.into()),
            cycles_worker: None,
        }
    }
}

fn lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for part in path.components() {
        match part {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if !out.pop() {
                    out.push("..");
                }
            }
            other => out.push(other),
        }
    }
    out
}

impl Host for DirectHost {
    fn resolve(&self, path: &Path, write: bool) -> Result<PathBuf, CommandError> {
        let invalid = |message: String| {
            CommandError::new(ErrorCode::ValidationError, message)
                .with_hint("Pass a path inside the command's root directory.")
        };
        let Some(root) = &self.root else {
            return std::path::absolute(path)
                .map(|path| lexical(&path))
                .map_err(|error| invalid(format!("Invalid path '{}': {error}", path.display())));
        };
        let root = lexical(
            &std::path::absolute(root)
                .map_err(|error| invalid(format!("Invalid root '{}': {error}", root.display())))?,
        );
        let full = lexical(&root.join(path));
        let _ = write;
        if !full.starts_with(&root) {
            return Err(invalid(format!(
                "'{}' is outside the root '{}'",
                path.display(),
                root.display()
            )));
        }
        Ok(full)
    }
    fn cycles_worker(&self) -> Option<PathBuf> {
        self.cycles_worker.clone()
    }
}

/// What one native command runs against.
pub struct NativeContext<'a> {
    pub engine: &'a mut NativeEngine,
    pub host: &'a mut dyn Host,
    /// Resident `ba-eval-gpu` stacks, kept by object name so a document reload can restore them.
    pub hooks: &'a mut GpuHooks,
}

pub type NativeHandler = fn(&mut NativeContext<'_>, &Value) -> Result<Value, CommandError>;

/// Registry commands and script functions, by the names `ba-spec` gives them. `bake` is the
/// Cycles UV bake the `object.bake` operator runs.
pub const COMMANDS: &[(&str, NativeHandler)] = &[
    ("bake", cycles_bake::handle),
    ("bake.clear", bake::handle_clear),
    ("bake.maps", bake_maps::handle),
    ("bake.physics", bake::handle_physics),
    ("cloth.presets", cloth::handle_presets),
    ("cloth.solve", cloth::handle_solve),
    ("fluid.import_sequence", fluid::handle_import_sequence),
    (
        "fluid.load_sequence_frame",
        fluid::handle_load_sequence_frame,
    ),
    ("fluid.presets", fluid::handle_presets),
    ("fluid.solve", fluid::handle_solve),
    ("rigid.presets", rigid::handle_presets),
    ("rigid.solve", rigid::handle_solve),
    ("softbody.presets", softbody::handle_presets),
    ("softbody.solve", softbody::handle_solve),
];

pub fn handler(name: &str) -> Option<NativeHandler> {
    COMMANDS
        .iter()
        .find(|(command, _)| *command == name)
        .map(|(_, handler)| *handler)
}

/// Run one command. On an error the document, its evaluated graph and its resident GPU stacks
/// stay as they were before the call; files a handler published are the host's to roll back
/// through its journal.
pub fn dispatch(
    ctx: &mut NativeContext<'_>,
    name: &str,
    params: &Value,
) -> Result<Value, CommandError> {
    let handler = handler(name).ok_or_else(|| {
        CommandError::new(
            ErrorCode::UnknownCommand,
            format!("'{name}' is not a native bake or physics command"),
        )
    })?;
    let hooks = ctx.hooks.clone();
    let host = &mut *ctx.host;
    let installed = &mut *ctx.hooks;
    let mut outcome = None;
    // The handler works on a private copy; subscribers see the document change once, or not
    // at all.
    let committed = ctx.engine.transaction(|engine| {
        let mut staged = NativeContext {
            engine,
            host,
            hooks: installed,
        };
        let result = handler(&mut staged, params);
        let failed = result.is_err();
        outcome = Some(result);
        if failed {
            Err(ba_core::dom::ShimError::invalid("command failed"))
        } else {
            Ok(())
        }
    });
    match outcome {
        Some(Err(error)) => {
            *ctx.hooks = hooks;
            Err(error)
        }
        Some(Ok(value)) => committed
            .map(|()| value)
            .map_err(|error| scene::shim("publishing the command's changes", error)),
        None => Err(scene::internal("The command did not run")),
    }
}

/// `message` as a validation error with a fix hint.
pub(crate) fn invalid(message: impl Into<String>, hint: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message).with_hint(hint)
}

/// `message` as a state error with a fix hint.
pub(crate) fn state(message: impl Into<String>, hint: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::InvalidState, message).with_hint(hint)
}

pub(crate) fn round_ms(ms: f64) -> f64 {
    (ms * 1000.0).round() / 1000.0
}

/// Fixtures and checks for this module's tests and its property suite.
#[cfg(any(test, feature = "test-hooks"))]
pub mod testing;
