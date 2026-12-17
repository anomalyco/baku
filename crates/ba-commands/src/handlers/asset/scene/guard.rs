//! One RAII transaction over the scene state both native exporters borrow.
//!
//! [`SceneRestoreGuard`] captures the frame and subframe, the interaction mode, the active object,
//! the selection and the animation data blocks whose action or NLA state is swapped.
//! [`MeshScope`] owns the temporary evaluated mesh and the modifier toggles of one mesh read.
//! Both restore through an explicit fallible `finish`, and both restore in `Drop` as well, so an
//! unwind cannot leave a disabled modifier or a temporary mesh behind either.

use super::animation;
use super::rna::R;
use super::{Handles, Result};
use blender_sys::BlenderEngine;

/// Modes with a live edit/sculpt/paint buffer that Blender can flush and resume.
pub(crate) fn switchable(mode: &str) -> bool {
    matches!(
        mode,
        "EDIT" | "SCULPT" | "WEIGHT_PAINT" | "VERTEX_PAINT" | "TEXTURE_PAINT"
    )
}

/// Never retain an RNA object handle over an upload or a deletion. A new
/// object with the same name is not the object whose mode we borrowed.
pub(crate) struct ObjectModeGuard<'a> {
    engine: &'a BlenderEngine,
    original: Option<Interaction>,
    _handles: Handles,
}

struct Interaction {
    active: Option<i32>,
    owner: i32,
    mode: String,
    selected: std::collections::BTreeSet<i32>,
}

impl<'a> ObjectModeGuard<'a> {
    pub(crate) fn enter(engine: &'a BlenderEngine, target: Option<&str>) -> Result<Self> {
        let mut guard = Self {
            engine,
            original: None,
            _handles: Handles::acquire()?,
        };
        let layer = R::context()?.ptr("view_layer")?.ptr("objects")?;
        let active = layer.opt("active")?;
        let mut owner = active.filter(|ob| ob.string("mode").is_ok_and(|mode| switchable(&mode)));
        // RNA can make another object active without ending an edit
        // session. Check the target's shared Mesh before raw writes.
        if owner.is_none()
            && let Some(name) = target
            && let Some(ob) = layer.named(name)?
        {
            if switchable(&ob.string("mode")?) {
                owner = Some(ob);
            } else if ob.string("type")? == "MESH" && ob.ptr("data")?.boolean("is_editmode")? {
                let mesh = ob.ptr("data")?.int("session_uid")?;
                for candidate in layer.items()? {
                    if candidate.string("mode")? == "EDIT"
                        && candidate.string("type")? == "MESH"
                        && candidate.ptr("data")?.int("session_uid")? == mesh
                    {
                        owner = Some(candidate);
                        break;
                    }
                }
            }
        }
        let Some(owner) = owner else { return Ok(guard) };
        let mut selected = std::collections::BTreeSet::new();
        for ob in layer.items()? {
            if ob.call_bool("select_get")? {
                selected.insert(ob.int("session_uid")?);
            }
        }
        if !owner.call_bool("visible_get")? {
            return Err("Cannot switch a hidden object's mode".into());
        }
        let mode = owner.string("mode")?;
        let owner_id = owner.int("session_uid")?;
        let active = active.map(|ob| ob.int("session_uid")).transpose()?;
        guard.original = Some(Interaction {
            active,
            owner: owner_id,
            mode,
            selected,
        });
        if active != Some(owner_id) {
            layer.set_ptr("active", Some(owner))?;
        }
        if !engine.op_poll("object.mode_set").map_err(|e| e.message)? {
            return Err("Cannot switch the active object's mode in this view layer".into());
        }
        super::set_mode(engine, "OBJECT")?;
        Ok(guard)
    }

    pub(crate) fn restore(&mut self) -> Result<()> {
        let Some(saved) = &self.original else {
            return Ok(());
        };
        let layer = R::context()?.ptr("view_layer")?.ptr("objects")?;
        let mut active = None;
        let mut owner = None;
        // Restore the selection *before* Edit Mode: every selected mesh
        // would otherwise join the original object's BMesh session.
        for ob in layer.items()? {
            let id = ob.int("session_uid")?;
            if Some(id) == saved.active {
                active = Some(ob);
            }
            if id == saved.owner {
                owner = Some(ob);
            }
            let want = saved.selected.contains(&id);
            if ob.call_bool("select_get")? != want {
                ob.exec("select_set", &[super::rna::Arg::Bool(want)])?;
            }
        }
        if let Some(ob) = owner
            && ob.string("mode")? == "OBJECT"
        {
            layer.set_ptr("active", Some(ob))?;
            if self
                .engine
                .op_poll("object.mode_set")
                .map_err(|e| e.message)?
            {
                super::set_mode(self.engine, &saved.mode)?;
            }
        }
        if saved.active != Some(saved.owner) || owner.is_none() {
            layer.set_ptr("active", active)?;
        }
        self.original = None;
        Ok(())
    }
}

impl Drop for ObjectModeGuard<'_> {
    fn drop(&mut self) {
        if let Err(error) = self.restore() {
            eprintln!("Cannot restore object mode: {error}");
        }
    }
}

#[test]
fn only_flush_live_edit_buffers() {
    for mode in [
        "EDIT",
        "SCULPT",
        "WEIGHT_PAINT",
        "VERTEX_PAINT",
        "TEXTURE_PAINT",
    ] {
        assert!(switchable(mode));
    }
    for mode in ["POSE", "OBJECT", "SCULPT_CURVES", ""] {
        assert!(!switchable(mode));
    }
}

/// A temporary mesh an exporter must clear before restoring modifiers.
struct TempMesh {
    owner: R,
}

/// The temporary geometry and modifier state of one evaluated-mesh read.
pub struct MeshScope {
    modifiers: Vec<R>,
    mesh: Option<TempMesh>,
    finished: bool,
}

impl MeshScope {
    pub fn new() -> Self {
        Self {
            modifiers: Vec::new(),
            mesh: None,
            finished: false,
        }
    }

    /// Switch a modifier's viewport evaluation off, remembering to switch it back on.
    pub fn disable_modifier(&mut self, modifier: R) -> Result<()> {
        if modifier.boolean("show_viewport")? {
            modifier.set_bool("show_viewport", false)?;
            self.modifiers.push(modifier);
        }
        Ok(())
    }

    /// Remember the owner of a temporary mesh (`to_mesh`) so it is cleared before restoring.
    pub fn temporary_mesh(&mut self, owner: R) {
        self.mesh = Some(TempMesh { owner });
    }

    /// Clear the temporary mesh and re-enable the modifiers, reporting the first failure after
    /// attempting every restoration.
    pub fn finish(mut self) -> Result<()> {
        self.finished = true;
        self.restore()
    }

    fn restore(&mut self) -> Result<()> {
        let mut result: Result<()> = Ok(());
        let mut keep = |error: Result<()>| {
            if result.is_ok() {
                result = error;
            }
        };
        if let Some(mesh) = self.mesh.take() {
            keep(mesh.owner.invoke("to_mesh_clear").map(|_| ()));
        }
        for modifier in self.modifiers.drain(..).rev() {
            keep(modifier.set_bool("show_viewport", true));
        }
        result
    }
}

impl Default for MeshScope {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for MeshScope {
    fn drop(&mut self) {
        if !self.finished && (self.mesh.is_some() || !self.modifiers.is_empty()) {
            let _ = self.restore();
        }
    }
}

/// State an exporter borrows from the user's scene, restored as one transaction.
pub struct SceneRestoreGuard<'a> {
    scene: R,
    frame: i32,
    subframe: f32,
    mode: String,
    active: Option<R>,
    selection: Vec<R>,
    animation: Vec<animation::Saved>,
    /// Keeps the RNA handle table alive for as long as the guard owns state in it.
    _handles: Option<Handles>,
    /// A typed borrow of the engine, so `Drop` cannot outlive it or invent a lifetime.
    engine: &'a BlenderEngine,
    finished: bool,
}

impl<'a> SceneRestoreGuard<'a> {
    /// Capture the scene state a caller is about to change. `initial_frame` moves to that frame
    /// when given.
    pub fn capture(engine: &'a BlenderEngine, initial_frame: Option<i32>) -> Result<Self> {
        let handles = Handles::acquire()?;
        let context = R::context()?;
        let scene = context.ptr("scene")?;
        let layer = context.ptr("view_layer")?.ptr("objects")?;
        let active = layer.opt("active")?;
        let selection = layer
            .items()?
            .into_iter()
            .filter(|ob| ob.call_bool("select_get").unwrap_or(false))
            .collect::<Vec<_>>();
        let guard = Self {
            scene,
            frame: scene.int("frame_current")?,
            subframe: scene.num("frame_subframe")?,
            mode: context.string("mode").unwrap_or_else(|_| "OBJECT".into()),
            active,
            selection,
            animation: vec![],
            _handles: Some(handles),
            engine,
            finished: false,
        };
        if let Some(frame) = initial_frame {
            guard
                .scene
                .frame_set(frame, 0.)
                .map_err(|error| error.to_string())?;
        }
        Ok(guard)
    }

    pub fn scene(&self) -> R {
        self.scene
    }

    /// Adopt animation state captured by [`animation::Saved`]; it is restored by `finish`.
    pub fn adopt_animation(&mut self, saved: Vec<animation::Saved>) {
        self.animation.extend(saved);
    }

    /// Restore everything this guard changed, however little it changed.
    ///
    /// Every step is attempted and the failures are combined, so a caller can report them
    /// instead of losing all but the first.
    pub fn finish(mut self) -> Result<()> {
        self.finished = true;
        self.restore()
    }

    fn restore(&mut self) -> Result<()> {
        let mut errors: Vec<String> = Vec::new();
        let mut keep = |result: Result<()>| {
            if let Err(error) = result {
                errors.push(error);
            }
        };
        keep(animation::Restore::new(std::mem::take(&mut self.animation)).finish());
        // The active object is restored first: a mode switch acts on it, so switching mode
        // before reactivating would apply the old mode to whichever object the export last
        // activated. The selection follows, then the frame, so the depsgraph update at the end
        // evaluates the final state.
        if let Ok(context) = R::context() {
            let layer = context
                .ptr("view_layer")
                .and_then(|layer| layer.ptr("objects"));
            if let Ok(layer) = &layer {
                keep(layer.set_ptr("active", self.active));
            }
            if !self.mode.is_empty() {
                let current = context.string("mode").unwrap_or_else(|_| "OBJECT".into());
                if self.mode != current {
                    keep(super::set_mode(self.engine, &self.mode));
                }
            }
            if let Ok(layer) = &layer {
                let wanted: Vec<u64> = self.selection.iter().map(|ob| ob.0.to_bits()).collect();
                // Objects the export selected that the user had not selected are deselected
                // before the originals are reselected; reselecting alone left them selected.
                if let Ok(items) = layer.items() {
                    for ob in items {
                        if wanted.contains(&ob.0.to_bits()) {
                            continue;
                        }
                        if ob.call_bool("select_get").unwrap_or(false) {
                            keep(
                                ob.exec("select_set", &[super::rna::Arg::Bool(false)])
                                    .map(|_| ()),
                            );
                        }
                    }
                }
                for ob in &self.selection {
                    keep(
                        ob.exec("select_set", &[super::rna::Arg::Bool(true)])
                            .map(|_| ()),
                    );
                }
            }
        }
        // The frame is restored even when nothing else changed: `export_current_frame: false`
        // moves it to 0 before anything is gathered.
        keep(
            self.scene
                .frame_set(self.frame, self.subframe)
                .map_err(|error| error.to_string()),
        );
        keep(
            self.engine
                .depsgraph_update()
                .map_err(|error| error.message),
        );
        match errors.len() {
            0 => Ok(()),
            1 => Err(errors.pop().unwrap()),
            _ => Err(errors.join("; ")),
        }
    }
}

impl Drop for SceneRestoreGuard<'_> {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        let _ = self.restore();
    }
}
