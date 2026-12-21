//! Bake and GPU physics commands over the native scene engine.
//!
//! Every handler here reads and writes one `ba_core::dom::NativeEngine` document and runs its
//! solver in a workspace GPU crate. Nothing in this module loads the Blender library, so the
//! command registry can adopt these handlers without changing a command's contract.
//!
//! A command that fails leaves the document as it found it: [`dispatch`] runs the handler in a
//! transaction and publishes only a successful result.
//!
//! The pre-cutover host is the script-enabled daemon. In the script-free host, importing
//! the DOM adds a second error conversion to the old file publication closure.
#![cfg(feature = "script")]
#![forbid(unsafe_code)]

pub mod bake;
pub mod bake_geometry;
pub mod bake_maps;
pub mod cloth;
pub mod cycles_bake;
pub mod fluid;
pub mod gpu_hook;
pub mod hair;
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
    /// Called once before a file is created, replaced or deleted, so a rollback can restore it.
    fn before_write(&mut self, _path: &Path) -> Result<(), CommandError> {
        Ok(())
    }
    /// Called once the attempt announced with [`Host::before_write`] has ended, whether or not
    /// it changed the file.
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

/// `path` without `.` and `..` components; `..` never climbs above the root of the path.
fn lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for part in path.components() {
        match part {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                let at_root = matches!(
                    out.components().next_back(),
                    None | Some(std::path::Component::RootDir | std::path::Component::Prefix(_))
                );
                if !at_root {
                    out.pop();
                }
            }
            other => out.push(other),
        }
    }
    out
}

/// `path` with every symbolic link in it followed: its deepest existing ancestor made
/// canonical, the components that do not exist yet appended, and a link in the last place
/// followed even when its target is missing.
pub(crate) fn physical(path: &Path) -> std::io::Result<PathBuf> {
    let mut path = path.to_owned();
    'follow: for _ in 0..32 {
        let mut missing = Vec::new();
        let mut existing = path.clone();
        loop {
            let error = match std::fs::canonicalize(&existing) {
                Ok(mut resolved) => {
                    resolved.extend(missing.iter().rev());
                    return Ok(resolved);
                }
                Err(error)
                    if matches!(
                        error.kind(),
                        std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
                    ) =>
                {
                    error
                }
                Err(error) => return Err(error),
            };
            let (Some(parent), Some(name)) = (
                existing.parent().map(Path::to_owned),
                existing.file_name().map(std::ffi::OsStr::to_owned),
            ) else {
                return Err(error);
            };
            // A link whose target is missing still exists as a link: follow it by hand.
            if let Ok(target) = std::fs::read_link(&existing) {
                let mut next = lexical(&std::fs::canonicalize(&parent)?.join(target));
                next.extend(missing.iter().rev());
                path = next;
                continue 'follow;
            }
            missing.push(name);
            existing = parent;
        }
    }
    Err(std::io::Error::other("too many levels of symbolic links"))
}

impl Host for DirectHost {
    fn resolve(&self, path: &Path, _write: bool) -> Result<PathBuf, CommandError> {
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
        let outside = || {
            invalid(format!(
                "'{}' is outside the root '{}'",
                path.display(),
                root.display()
            ))
        };
        let full = lexical(&root.join(path));
        // Confinement is decided on the files the names lead to, not on the names: a link
        // inside the root must not reach outside it, and a root named through a link still
        // holds the paths the document reports.
        let real_root = physical(&root).map_err(|_| outside())?;
        let real = physical(&full).map_err(|_| outside())?;
        let Ok(inside) = real.strip_prefix(&real_root) else {
            return Err(outside());
        };
        // Keep the caller's spelling of the root unless a link redirected the path.
        let spelled = full
            .strip_prefix(&root)
            .ok()
            .or_else(|| full.strip_prefix(&real_root).ok());
        Ok(match spelled {
            Some(relative) if relative == inside => root.join(relative),
            _ => real,
        })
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
    ("hair.solve", hair::handle_solve),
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
    run(ctx, handler, params)
}

/// Run `handler` in a transaction on the engine and a copy of the stack registry.
fn run(
    ctx: &mut NativeContext<'_>,
    handler: NativeHandler,
    params: &Value,
) -> Result<Value, CommandError> {
    let host = &mut *ctx.host;
    // The handler changes a copy of the stack registry; it replaces the session's only once
    // the document it belongs to was published.
    let mut installed = ctx.hooks.clone();
    let mut outcome = None;
    // The handler works on a private copy; subscribers see the document change once, or not
    // at all.
    let committed = ctx.engine.transaction(|engine| {
        let mut staged = NativeContext {
            engine,
            host,
            hooks: &mut installed,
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
        Some(Err(error)) => Err(error),
        Some(Ok(value)) => {
            committed.map_err(|error| scene::shim("publishing the command's changes", error))?;
            *ctx.hooks = installed;
            Ok(value)
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parent_components_never_climb_above_the_root() {
        assert_eq!(lexical(Path::new("/a/../../b/./c")), PathBuf::from("/b/c"));
        assert_eq!(lexical(Path::new("/../x")), PathBuf::from("/x"));
        assert_eq!(lexical(Path::new("/a/b/..")), PathBuf::from("/a"));
    }

    #[test]
    fn a_rooted_host_refuses_what_its_root_does_not_hold() {
        let root = tempfile::tempdir().unwrap();
        let host = DirectHost::rooted(root.path());
        for write in [false, true] {
            assert_eq!(
                host.resolve(Path::new("maps/out.png"), write).unwrap(),
                root.path().join("maps/out.png")
            );
            assert_eq!(
                host.resolve(&root.path().join("a/../b.txt"), write)
                    .unwrap(),
                root.path().join("b.txt")
            );
            for outside in ["../x", "a/../../x", "/"] {
                let error = host.resolve(Path::new(outside), write).unwrap_err();
                assert_eq!(error.code, ErrorCode::ValidationError, "{outside}");
            }
            let sibling = root.path().parent().unwrap().join("elsewhere.txt");
            assert!(host.resolve(&sibling, write).is_err());
        }
        // Without a root a path only becomes absolute.
        let free = DirectHost::default();
        assert!(
            free.resolve(Path::new("x/../y"), true)
                .unwrap()
                .ends_with("y")
        );
    }

    #[cfg(unix)]
    #[test]
    fn links_are_followed_before_a_path_is_judged() {
        use std::os::unix::fs::symlink;
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let host = DirectHost::rooted(root.path());
        symlink(outside.path(), root.path().join("escape")).unwrap();
        symlink(outside.path().join("missing"), root.path().join("dangling")).unwrap();
        std::fs::create_dir(root.path().join("real")).unwrap();
        symlink(root.path().join("real"), root.path().join("alias")).unwrap();
        for write in [false, true] {
            for path in [
                "escape",
                "escape/file.png",
                "escape/new/file.png",
                "dangling",
            ] {
                assert!(host.resolve(Path::new(path), write).is_err(), "{path}");
            }
            // A link that stays inside the root resolves to the file it leads to.
            let inside = host.resolve(Path::new("alias/file.png"), write).unwrap();
            assert_eq!(
                inside,
                std::fs::canonicalize(root.path())
                    .unwrap()
                    .join("real/file.png")
            );
        }
        // A root named through a link holds the paths its real folder holds.
        let named = outside.path().join("root");
        symlink(root.path(), &named).unwrap();
        let through = DirectHost::rooted(&named);
        let real = std::fs::canonicalize(root.path())
            .unwrap()
            .join("doc.blend");
        assert_eq!(
            through.resolve(&real, true).unwrap(),
            named.join("doc.blend")
        );
        assert_eq!(
            through.resolve(Path::new("doc.blend"), true).unwrap(),
            named.join("doc.blend")
        );
    }

    fn lift(distance: f32) -> gpu_hook::StackFn {
        gpu_hook::fixed(vec![ba_eval_gpu::Modifier::Displace {
            axis: Some([0., 0., 1.]),
            distance,
        }])
    }

    fn installs_then_fails(ctx: &mut NativeContext<'_>, _: &Value) -> Result<Value, CommandError> {
        ctx.hooks
            .install(ctx.engine, "Cube", lift(0.5), gpu_hook::DEFAULT_BUDGET)?;
        Err(state("refused", "nothing"))
    }

    fn installs(ctx: &mut NativeContext<'_>, _: &Value) -> Result<Value, CommandError> {
        ctx.hooks
            .install(ctx.engine, "Cube", lift(0.5), gpu_hook::DEFAULT_BUDGET)?;
        Ok(Value::Null)
    }

    #[test]
    fn a_failed_command_keeps_neither_its_edits_nor_its_stacks() {
        if !testing::gpu() {
            return;
        }
        let mut session = testing::Session::new(testing::factory());
        let rest = session
            .engine
            .evaluated_mesh_named("Cube")
            .unwrap()
            .positions;
        let bytes = session.engine.exact_save().to_vec();
        let run = |handler: NativeHandler, session: &mut testing::Session| {
            let mut ctx = NativeContext {
                engine: &mut session.engine,
                host: &mut session.host,
                hooks: &mut session.hooks,
            };
            run(&mut ctx, handler, &Value::Null)
        };
        assert!(run(installs_then_fails, &mut session).is_err());
        assert!(!session.hooks.is_installed("Cube"));
        assert_eq!(session.engine.exact_save(), bytes);
        assert_eq!(
            session
                .engine
                .evaluated_mesh_named("Cube")
                .unwrap()
                .positions,
            rest
        );
        run(installs, &mut session).unwrap();
        assert!(session.hooks.is_installed("Cube"));
        assert_ne!(
            session
                .engine
                .evaluated_mesh_named("Cube")
                .unwrap()
                .positions,
            rest
        );
    }
}
