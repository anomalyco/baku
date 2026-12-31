//! The asset, library, image and texture commands of `native_assets_ops`, run with the
//! session's files: every file a command replaces is kept in the session's journal first,
//! so a snapshot restore puts it back.

use crate::native_assets_ops::files::{DirectFiles, FileHost, Output};
use crate::native_assets_ops::{self, NativeContext};
use crate::{CommandContext, HandlerFn, HandlerRegistry, SessionState};
use ba_core::engine_abi::{CommandError, ErrorCode};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// Where the files a command replaces are kept for a rollback.
pub(crate) enum Journal<'a> {
    /// The session's journal, keeping at most this many bytes
    /// (config.file_rollback_max_bytes).
    Session(&'a mut SessionState, u64),
}

impl Journal<'_> {
    fn before_write(&mut self, path: &Path) -> Result<Option<PathBuf>, CommandError> {
        match self {
            Journal::Session(state, cap) => state.before_file_write(path, *cap),
        }
    }

    fn after_write(&mut self, key: &Path) {
        match self {
            Journal::Session(state, _) => state.after_file_write(key),
        }
    }

    fn position(&self) -> u64 {
        match self {
            Journal::Session(state, _) => state.files.next_seq(),
        }
    }

    fn abandon_since(&mut self, position: u64) {
        match self {
            Journal::Session(state, _) => {
                let store = state.file_store();
                state.files.abandon_since(&store, position);
            }
        }
    }
}

/// The session as a native command's file authority.
pub(crate) struct SessionFiles<'a> {
    journal: Journal<'a>,
    direct: DirectFiles,
}

impl<'a> SessionFiles<'a> {
    pub(crate) fn new(journal: Journal<'a>) -> Self {
        Self {
            journal,
            direct: DirectFiles,
        }
    }
}

impl FileHost for SessionFiles<'_> {
    fn locate(&self, path: &Path) -> Result<PathBuf, CommandError> {
        self.direct.locate(path)
    }

    fn source(&self, path: &Path) -> Result<PathBuf, CommandError> {
        self.direct.source(path)
    }

    fn read(&self, path: &Path) -> Result<Vec<u8>, CommandError> {
        self.direct.read(path)
    }

    fn destination(&self, path: &Path) -> Result<PathBuf, CommandError> {
        self.direct.destination(path)
    }

    fn publish(&mut self, outputs: Vec<Output>) -> Result<(), CommandError> {
        let position = self.journal.position();
        let temp_batch = if outputs.len() > 1 {
            let Journal::Session(state, _) = &mut self.journal;
            if state.file_run.is_none() {
                state.file_run = Some(position);
                true
            } else {
                false
            }
        } else {
            false
        };
        let mut tracked = Vec::new();
        let mut kept = Ok(());
        for output in &outputs {
            match self.journal.before_write(&output.path) {
                Ok(key) => tracked.extend(key),
                Err(error) => {
                    kept = Err(error);
                    break;
                }
            }
        }
        let result = kept.and_then(|()| self.direct.publish(outputs));
        match &result {
            Ok(()) => {
                for key in &tracked {
                    self.journal.after_write(key);
                }
            }
            Err(_) => self.journal.abandon_since(position),
        }
        if temp_batch {
            let Journal::Session(state, _) = &mut self.journal;
            state.file_run = None;
            if result.is_ok() && state.latest_file_point().is_none() {
                let store = state.file_store();
                state.files.abandon_since(&store, position);
            }
        }
        result
    }
}

fn run(ctx: &mut CommandContext<'_>, name: &str, params: &Value) -> Result<Value, CommandError> {
    let handler = native_assets_ops::handler(name).ok_or_else(|| {
        CommandError::new(
            ErrorCode::UnknownCommand,
            format!("Handler not registered for '{name}'"),
        )
    })?;
    let mut files = SessionFiles::new(Journal::Session(
        &mut *ctx.state,
        ctx.config.file_rollback_max_bytes,
    ));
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

const COMMANDS: &[(&str, HandlerFn)] = &[
    command!("asset.catalog"),
    command!("asset.export"),
    command!("asset.import"),
    command!("asset.library"),
    command!("asset.load"),
    command!("export.glb"),
    command!("image.diff"),
    command!("image.resize"),
    command!("image.save"),
    command!("image.stats"),
    command!("texture.delight"),
    command!("texture.extract"),
    command!("texture.project"),
];

pub fn register(reg: &mut HandlerRegistry) {
    for &(name, handler) in COMMANDS {
        reg.register(name, handler);
    }
}