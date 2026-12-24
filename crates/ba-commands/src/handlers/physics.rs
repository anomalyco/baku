//! The bake and rigid-body commands of `native_physics_bake_ops`, run with what the session
//! supplies them: where their files may go, the rollback journal, GPU admission, cancellation
//! and the resident GPU stacks. The module's other entries (`cloth.solve`, `fluid.solve`, ...)
//! are functions of a program and reach it through [`run`] from `script.run`.

use super::{gpu, jobs};
use crate::native_physics_bake_ops::{self as native, DirectHost, Host, NativeContext};
use crate::{CommandContext, HandlerFn, HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError, ErrorCode, GpuMode};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// The session as a native command's host.
struct SessionHost<'a> {
    state: &'a mut SessionState,
    config: &'a BaConfig,
    /// Whether the session, or its renderer, has a GPU.
    gpu: bool,
    /// The journal key of every write announced and not yet finished, by its path.
    tracked: Vec<(PathBuf, PathBuf)>,
    /// The journal keys of the writes that finished.
    finished: Vec<PathBuf>,
}

impl Host for SessionHost<'_> {
    fn resolve(&self, path: &Path, write: bool) -> Result<PathBuf, CommandError> {
        DirectHost::default().resolve(path, write)
    }

    fn before_write(&mut self, path: &Path) -> Result<(), CommandError> {
        let key = self
            .state
            .before_file_write(path, self.config.file_rollback_max_bytes)?;
        if let Some(key) = key {
            self.tracked.push((path.to_owned(), key));
        }
        Ok(())
    }

    fn after_write(&mut self, path: &Path) {
        if let Some(at) = self.tracked.iter().position(|(written, _)| written == path) {
            let (_, key) = self.tracked.swap_remove(at);
            self.finished.push(key);
        }
    }

    fn gpu_enabled(&self) -> bool {
        self.gpu
    }

    fn gpu_slot(&mut self) -> Result<Box<dyn std::any::Any>, CommandError> {
        Ok(Box::new(gpu::solver_slot(self.config)?))
    }

    fn cancelled(&self) -> bool {
        jobs::is_cancelled()
    }
}

/// Run one entry of `native_physics_bake_ops::COMMANDS` in the session.
pub(super) fn run(
    ctx: &mut CommandContext<'_>,
    name: &str,
    params: &Value,
) -> Result<Value, CommandError> {
    let gpu = !matches!(ctx.config.gpu, GpuMode::Off)
        && gpu::state(ctx.engine.gpu_enabled(), true)["enabled"] == true;
    // The stacks leave the session for the call, so the host can hold the rest of it.
    let mut hooks = std::mem::take(&mut ctx.state.gpu_hooks);
    let position = ctx.state.files.next_seq();
    let mut host = SessionHost {
        state: &mut *ctx.state,
        config: &*ctx.config,
        gpu,
        tracked: Vec::new(),
        finished: Vec::new(),
    };
    let result = native::dispatch(
        &mut NativeContext {
            engine: &mut *ctx.engine,
            host: &mut host,
            hooks: &mut hooks,
        },
        name,
        params,
    );
    // What the files hold is the session's once the command stands: a write it announced and
    // never finished is over all the same. A command that failed put its files back, and
    // what it left changed is journaled as its write.
    let SessionHost {
        state,
        tracked,
        finished,
        ..
    } = host;
    if result.is_ok() {
        for key in finished.iter().chain(tracked.iter().map(|(_, key)| key)) {
            state.after_file_write(key);
        }
    } else {
        let store = state.file_store();
        state.files.abandon_since(&store, position);
    }
    ctx.state.gpu_hooks = hooks;
    result
}

macro_rules! command {
    ($name:literal) => {{
        fn handle(ctx: &mut CommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
            run(ctx, $name, params)
        }
        ($name, handle as HandlerFn)
    }};
}

/// `bake.snow`: use the session's Blood snow overlay when a snow index is named without a
/// cache directory, and the cached-frame path otherwise.
fn handle_bake_snow(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    if params.get("snow_index").is_some() && params.get("cache_dir").is_none() {
        run_snow_overlay(ctx, params)
    } else {
        run(ctx, "bake.snow", params)
    }
}

fn run_snow_overlay(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let CommandContext {
        engine,
        state,
        config,
        ..
    } = ctx;
    let Some(mut blood) = state.blood_scene.take() else {
        return Err(
            CommandError::new(
                ErrorCode::InvalidState,
                "bake.snow with snow_index needs a Blood snow scene overlay in this session",
            )
            .with_hint(
                "Run a Blood program that solves snow in this session, or pass cache_dir to bake cached snow frames.",
            ),
        );
    };
    let gpu = !matches!(config.gpu, GpuMode::Off)
        && gpu::state(engine.gpu_enabled(), true)["enabled"] == true;
    let position = state.files.next_seq();
    let overlay_checkpoint = blood.overlay.checkpoint();
    let mut host = SessionHost {
        state,
        config,
        gpu,
        tracked: Vec::new(),
        finished: Vec::new(),
    };
    let mut outcome = None;
    let committed = engine.transaction(|engine| {
        let result = native::snow_bake::handle_with_overlay(
            engine,
            &mut blood.overlay,
            &mut host,
            params,
        );
        let failed = result.is_err();
        outcome = Some(result);
        if failed {
            Err(ba_core::dom::ShimError::invalid("command failed"))
        } else {
            Ok(())
        }
    });
    let result = match outcome {
        Some(Err(error)) => {
            blood.overlay.restore(&overlay_checkpoint);
            Err(error)
        }
        Some(Ok(value)) => match committed {
            Ok(()) => Ok(value),
            Err(error) => {
                blood.overlay.restore(&overlay_checkpoint);
                Err(native::scene::shim(
                    "publishing the snow bake's changes",
                    error,
                ))
            }
        },
        None => {
            blood.overlay.restore(&overlay_checkpoint);
            Err(native::scene::internal("The snow bake command did not run"))
        }
    };
    let SessionHost {
        state,
        tracked,
        finished,
        ..
    } = host;
    if result.is_ok() {
        for key in finished.iter().chain(tracked.iter().map(|(_, key)| key)) {
            state.after_file_write(key);
        }
    } else {
        let store = state.file_store();
        state.files.abandon_since(&store, position);
    }
    state.blood_scene = Some(blood);
    result
}

/// The entries of `native_physics_bake_ops::COMMANDS` that are commands of the session.
const COMMANDS: &[(&str, HandlerFn)] = &[
    command!("bake.clear"),
    command!("bake.cycles"),
    command!("bake.maps"),
    command!("bake.physics"),
    ("bake.snow", handle_bake_snow as HandlerFn),
    command!("rigid.presets"),
    command!("rigid.solve"),
    command!("snow.solve"),
];

/// The entries a program calls as functions: `ba.cloth.solve(...)`, `ba.fluid.solve(...)`.
/// `bake` is not one: it is the body of an operator, and as `ba.bake` it would stand where
/// the `ba.bake.*` commands are.
#[cfg(test)]
pub(crate) fn script_functions() -> impl Iterator<Item = &'static str> {
    native::COMMANDS
        .iter()
        .map(|(name, _)| *name)
        .filter(|name| name.contains('.'))
        .filter(|name| !COMMANDS.iter().any(|(command, _)| command == name))
}

pub fn register(reg: &mut HandlerRegistry) {
    for (name, handler) in COMMANDS {
        reg.register(name, *handler);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_native_entry_is_a_command_or_a_script_function() {
        let specs = ba_spec::SpecRegistry::load_all();
        for (name, _) in COMMANDS {
            assert!(native::handler(name).is_some(), "{name}");
            assert!(specs.get(name).is_some(), "{name}");
        }
        for name in script_functions() {
            assert!(specs.get(name).is_none(), "{name} is a command");
            // A function never takes the place of a group of commands.
            assert!(
                !specs
                    .names()
                    .iter()
                    .any(|cmd| cmd.starts_with(&format!("{name}."))),
                "{name} hides its commands"
            );
        }
    }
}
