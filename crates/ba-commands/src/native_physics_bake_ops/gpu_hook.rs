//! Resident `ba-eval-gpu` stacks on the native engine.
//!
//! The engine evaluates an object's authored modifiers itself. A host stack runs after them, on
//! the GPU, every time the document is evaluated: the engine calls the hook with the evaluated
//! mesh and the frame, and publishes the result with the rest of that frame. A failing stack
//! leaves the previous evaluation in place.

use super::scene;
use ba_core::dom::{
    Kind, NativeEngine,
    eval::{EvaluatedMesh, StackHook},
};
use ba_eval_gpu::Modifier;
use ba_protocol::{CommandError, ErrorCode};
use std::{collections::BTreeMap, sync::Arc};

type Result<T> = std::result::Result<T, CommandError>;

/// The modifiers to run at a frame. Pose-dependent stacks return different data per frame.
pub type StackFn = Arc<dyn Fn(i32) -> Vec<Modifier> + Send + Sync>;

/// Combined GPU buffer budget of one stack, in bytes.
pub const DEFAULT_BUDGET: u64 = ba_eval_gpu::DEFAULT_BUDGET;

#[derive(Clone)]
struct Installed {
    object: ba_core::dom::Handle,
    stack: StackFn,
    budget: u64,
}

/// The stacks this session installed, by object name.
#[derive(Clone, Default)]
pub struct GpuHooks {
    installed: BTreeMap<String, Installed>,
}

impl std::fmt::Debug for GpuHooks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_set().entries(self.installed.keys()).finish()
    }
}

/// The same modifiers at every frame.
pub fn fixed(stack: Vec<Modifier>) -> StackFn {
    Arc::new(move |_| stack.clone())
}

/// The engine hook for a stack: `native_eval_gpu!` binds it to `ba-eval-gpu`.
pub fn hook(stack: StackFn, budget: u64) -> StackHook {
    Arc::new(ba_core::native_eval_gpu!(move |frame| stack(frame), budget))
}

fn failed(object: &str, error: ba_core::dom::ShimError) -> CommandError {
    // A stack the GPU rejected is a state of this scene and machine, not a bad request.
    let code = match error.protocol_code() {
        ErrorCode::NotFound => ErrorCode::NotFound,
        _ => ErrorCode::InvalidState,
    };
    CommandError::new(code, format!("GPU stack on '{object}': {error}"))
        .with_hint("Check that a GPU adapter is available and the stack fits the mesh.")
}

impl GpuHooks {
    /// Follow renames by live handle, never by the old name which another object may take.
    pub(crate) fn refresh(&mut self, engine: &NativeEngine) {
        self.installed = std::mem::take(&mut self.installed)
            .into_values()
            .filter_map(|installed| {
                let name = scene::name(engine, installed.object).ok()?;
                (scene::object_type(engine, installed.object).ok()?.as_str() == "MESH")
                    .then_some((name, installed))
            })
            .collect();
    }

    // A fixed-size SDNA edit preserves block addresses but reissues handles.
    pub(crate) fn rebind(&mut self, engine: &NativeEngine) {
        let objects = engine.items(Kind::Object);
        self.installed.retain(|_, installed| {
            let Some(&handle) = objects.iter().find(|h| h.old() == installed.object.old()) else {
                return false;
            };
            installed.object = handle;
            true
        });
        self.refresh(engine);
    }

    /// Attach `stack` to the mesh object `object`, replacing a stack it already has. The stack
    /// is evaluated once here; when that fails nothing changes.
    pub fn install(
        &mut self,
        engine: &mut NativeEngine,
        object: &str,
        stack: StackFn,
        budget: u64,
    ) -> Result<()> {
        self.refresh(engine);
        scene::evaluated_mesh(engine, object)?;
        let handle = scene::object(engine, object)?;
        engine
            .set_gpu_stack(handle, Some(hook(stack.clone(), budget)))
            .map_err(|error| failed(object, error))?;
        self.installed.insert(
            object.to_owned(),
            Installed {
                object: handle,
                stack,
                budget,
            },
        );
        Ok(())
    }

    /// Detach the stack of `object`. Returns whether it had one.
    pub fn uninstall(&mut self, engine: &mut NativeEngine, object: &str) -> Result<bool> {
        self.refresh(engine);
        if !self.installed.contains_key(object) {
            return Ok(false);
        }
        // The object may be gone already; its stack went with it.
        if let Ok(handle) = engine.find(Kind::Object, object) {
            engine
                .set_gpu_stack(handle, None)
                .map_err(|error| failed(object, error))?;
        }
        self.installed.remove(object);
        Ok(true)
    }

    /// Rebind after reopening this document. Never transfer a stack to an unrelated
    /// namesake when the object it belonged to has gone.
    pub fn reinstall(&mut self, engine: &mut NativeEngine) -> Result<()> {
        let mut next = self.clone();
        next.rebind(engine);
        next.attach(engine)?;
        *self = next;
        Ok(())
    }

    fn attach(&self, engine: &mut NativeEngine) -> Result<()> {
        let checkpoint = engine.checkpoint();
        for (object, installed) in &self.installed {
            let Ok(handle) = engine.find(Kind::Object, object) else {
                continue;
            };
            if handle.old() != installed.object.old()
                || scene::object_type(engine, handle).as_deref().ok() != Some("MESH")
            {
                continue;
            }
            let attached = engine.set_gpu_stack(
                handle,
                Some(hook(installed.stack.clone(), installed.budget)),
            );
            if let Err(error) = attached {
                // All of the stacks or none: do not leave the earlier ones attached.
                engine
                    .restore(&checkpoint)
                    .map_err(|restore| failed(object, restore))?;
                return Err(failed(object, error));
            }
        }
        Ok(())
    }

    pub fn is_installed(&self, object: &str) -> bool {
        self.installed.contains_key(object)
    }

    /// Names of the objects with a stack, sorted.
    pub fn objects(&self) -> Vec<String> {
        self.installed.keys().cloned().collect()
    }
}

/// Evaluate `stack` on `object` once, without attaching it: the mesh the stack would publish at
/// the current frame.
pub fn evaluate_once(
    engine: &NativeEngine,
    object: &str,
    stack: StackFn,
    budget: u64,
) -> Result<EvaluatedMesh> {
    let entity = scene::evaluated_mesh(engine, object)?.entity;
    let hook = hook(stack, budget);
    let derived = engine
        .evaluate_mesh_with_gpu(entity, hook.as_ref())
        .map_err(|error| failed(object, error))?;
    ba_core::dom::eval::evaluated_mesh(&derived, entity).map_err(|error| failed(object, error))
}

#[cfg(test)]
mod tests {
    use super::super::testing;
    use super::*;

    fn displace(distance: f32) -> StackFn {
        fixed(vec![Modifier::Displace {
            axis: Some([0.0, 0.0, 1.0]),
            distance,
        }])
    }

    fn top(mesh: &EvaluatedMesh) -> f32 {
        mesh.positions.iter().map(|p| p[2]).fold(f32::MIN, f32::max)
    }

    #[test]
    fn an_installed_stack_is_resident_and_removable() {
        if !testing::gpu() {
            return;
        }
        let mut engine = testing::factory();
        let mut hooks = GpuHooks::default();
        let rest = scene::evaluated_mesh(&engine, "Cube").unwrap();
        hooks
            .install(&mut engine, "Cube", displace(0.25), DEFAULT_BUDGET)
            .unwrap();
        assert!(hooks.is_installed("Cube"));
        let moved = scene::evaluated_mesh(&engine, "Cube").unwrap();
        assert!((top(&moved) - top(&rest) - 0.25).abs() < 1e-5);
        assert_eq!(moved.triangles, rest.triangles);
        // The stack follows edits and frame changes: it is part of every evaluation.
        engine.frame_set(12).unwrap();
        let later = scene::evaluated_mesh(&engine, "Cube").unwrap();
        assert_eq!(later.positions, moved.positions);
        let once = evaluate_once(&engine, "Cube", displace(0.5), DEFAULT_BUDGET).unwrap();
        assert!((top(&once) - top(&moved) - 0.5).abs() < 1e-5);
        assert_eq!(
            scene::evaluated_mesh(&engine, "Cube").unwrap().positions,
            moved.positions
        );
        assert!(hooks.uninstall(&mut engine, "Cube").unwrap());
        assert!(!hooks.uninstall(&mut engine, "Cube").unwrap());
        assert_eq!(
            scene::evaluated_mesh(&engine, "Cube").unwrap().positions,
            rest.positions
        );
    }

    #[test]
    fn a_stack_needs_a_mesh_object_and_reinstalls_after_a_reload() {
        let mut engine = testing::factory();
        let mut hooks = GpuHooks::default();
        assert_eq!(
            hooks
                .install(&mut engine, "Camera", displace(1.0), DEFAULT_BUDGET)
                .unwrap_err()
                .code,
            ErrorCode::InvalidState
        );
        assert_eq!(
            hooks
                .install(&mut engine, "Missing", displace(1.0), DEFAULT_BUDGET)
                .unwrap_err()
                .code,
            ErrorCode::NotFound
        );
        assert!(hooks.objects().is_empty());
        if !testing::gpu() {
            return;
        }
        hooks
            .install(&mut engine, "Cube", displace(0.125), DEFAULT_BUDGET)
            .unwrap();
        let moved = scene::evaluated_mesh(&engine, "Cube").unwrap();
        let mut reloaded = NativeEngine::from_bytes(engine.exact_save()).unwrap();
        let rest = scene::evaluated_mesh(&reloaded, "Cube").unwrap();
        assert_ne!(rest.positions, moved.positions);
        hooks.reinstall(&mut reloaded).unwrap();
        assert_eq!(
            scene::evaluated_mesh(&reloaded, "Cube").unwrap().positions,
            moved.positions
        );
    }
}
