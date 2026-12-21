//! The asset, library, image and texture commands of `native_assets_ops`, run with the
//! session's files: a path a command reads or writes is confined to the running program's
//! roots when a program with roots made the call, and every file a command replaces is kept
//! in the session's journal first, so a snapshot restore or a failed atomic run puts it back.

use crate::native_assets_ops::files::{DirectFiles, FileHost, Output};
use crate::native_assets_ops::{self, NativeContext};
use crate::{CommandContext, HandlerFn, HandlerRegistry, SessionState};
use ba_protocol::{CommandError, ErrorCode};
use serde_json::Value;
use std::path::{Path, PathBuf};

const ROOT_HINT: &str =
    "In a script, pass root and keep outputs inside it. Module paths are read-only.";

fn refused(message: impl ToString) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message.to_string()).with_hint(ROOT_HINT)
}

/// The roots of the program running on this thread, when it has any: without a root or a
/// module path the program has the session's own reach.
#[cfg(feature = "script")]
pub(super) fn program_roots() -> Option<std::sync::Arc<crate::native_script_ops::fs::Jail>> {
    crate::native_script_ops::active_jail()
        .filter(|jail| jail.root.is_some() || !jail.modules.is_empty())
}

/// The path a command may read under the running program's roots, or None outside one.
pub(super) fn confined_source(path: &Path) -> Option<Result<PathBuf, CommandError>> {
    #[cfg(feature = "script")]
    if let Some(jail) = program_roots() {
        return Some(match path.to_str() {
            Some(raw) => jail.resolve("command", raw, false).map_err(refused),
            None => Err(refused("invalid path")),
        });
    }
    let _ = path;
    None
}

/// The file a command may replace under the running program's roots, or None outside one.
pub(super) fn confined_destination(path: &Path) -> Option<Result<PathBuf, CommandError>> {
    #[cfg(feature = "script")]
    if let Some(jail) = program_roots() {
        return Some(match path.to_str() {
            Some(raw) => jail
                .destination("command", raw)
                .map_err(|error| CommandError {
                    fix_hint: error.fix_hint.or_else(|| Some(ROOT_HINT.into())),
                    ..error
                }),
            None => Err(refused("invalid path")),
        });
    }
    let _ = path;
    None
}

/// The session as a native command's file authority.
struct SessionFiles<'a> {
    state: &'a mut SessionState,
    /// The most bytes of replaced files the journal keeps (config.file_rollback_max_bytes).
    cap: u64,
    direct: DirectFiles,
}

impl FileHost for SessionFiles<'_> {
    fn locate(&self, path: &Path) -> Result<PathBuf, CommandError> {
        #[cfg(feature = "script")]
        if let Some(jail) = program_roots() {
            let raw = path.to_str().ok_or_else(|| refused("invalid path"))?;
            return jail.resolve("command", raw, true).map_err(refused);
        }
        self.direct.locate(path)
    }

    fn source(&self, path: &Path) -> Result<PathBuf, CommandError> {
        match confined_source(path) {
            Some(confined) => confined,
            None => self.direct.source(path),
        }
    }

    fn read(&self, path: &Path) -> Result<Vec<u8>, CommandError> {
        match confined_source(path) {
            Some(confined) => self.direct.read(&confined?),
            None => self.direct.read(path),
        }
    }

    fn destination(&self, path: &Path) -> Result<PathBuf, CommandError> {
        let destination = match confined_destination(path) {
            Some(confined) => self.direct.destination(&confined?)?,
            None => self.direct.destination(path)?,
        };
        // Writing a file with a second name in place would change that one too.
        if crate::file_rollback::file_identity(&destination).is_some_and(|(_, _, names)| names > 1)
        {
            return Err(refused(format!(
                "'{}' has more than one name (a hard link)",
                destination.display()
            )));
        }
        Ok(destination)
    }

    fn publish(&mut self, outputs: Vec<Output>) -> Result<(), CommandError> {
        let mut tracked = Vec::new();
        let mut kept = Ok(());
        for output in &outputs {
            match self.state.before_file_write(&output.path, self.cap) {
                Ok(key) => tracked.extend(key),
                Err(error) => {
                    kept = Err(error);
                    break;
                }
            }
        }
        let result = kept.and_then(|()| self.direct.publish(outputs));
        for key in &tracked {
            self.state.after_file_write(key);
        }
        result
    }
}

/// Run one of `native_assets_ops`'s commands with the session's files. The registry already
/// expanded the paths.
fn run(ctx: &mut CommandContext<'_>, name: &str, params: &Value) -> Result<Value, CommandError> {
    let handler = native_assets_ops::handler(name).ok_or_else(|| {
        CommandError::new(
            ErrorCode::UnknownCommand,
            format!("Handler not registered for '{name}'"),
        )
    })?;
    let mut files = SessionFiles {
        state: &mut *ctx.state,
        cap: ctx.config.file_rollback_max_bytes,
        direct: DirectFiles,
    };
    let mut native = NativeContext {
        engine: &mut *ctx.engine,
        files: &mut files,
    };
    handler(&mut native, params)
}

macro_rules! command {
    ($name:literal) => {{
        fn handle(ctx: &mut CommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
            run(ctx, $name, params)
        }
        ($name, handle as HandlerFn)
    }};
}

/// One handler per command of [`native_assets_ops::HANDLERS`].
const COMMANDS: &[(&str, HandlerFn)] = &[
    command!("asset.catalog"),
    command!("asset.export"),
    command!("asset.import"),
    command!("asset.library"),
    command!("asset.load"),
    command!("export.glb"),
    command!("image.diff"),
    command!("image.save"),
    command!("image.stats"),
    command!("texture.delight"),
    command!("texture.extract"),
    command!("texture.project"),
];

pub fn register(reg: &mut HandlerRegistry) {
    for (name, handler) in COMMANDS {
        reg.register(name, *handler);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_native_asset_command_is_registered() {
        let mut served: Vec<&str> = COMMANDS.iter().map(|(name, _)| *name).collect();
        let mut native: Vec<&str> = native_assets_ops::HANDLERS
            .iter()
            .map(|(name, _)| *name)
            .collect();
        served.sort_unstable();
        native.sort_unstable();
        assert_eq!(served, native);
    }
}
