//! The operators whose body is the session's own file reader or writer rather than a script:
//! BVH, SVG and UV-layout files, FBX and glTF scenes, and the Cycles file tools. `bpy.ops`
//! sends each here once the run's policy let it through; the table below is where a reader or
//! writer is bound to its operator.

use super::fs::{FileTracking, Jail};
use ba_core::dom::NativeEngine;
use ba_protocol::{CommandError, ErrorCode};
use serde_json::{Map, Value};

/// What a bound entry point is given: the document, the run's file roots and journal, and
/// the operator's arguments as it was called with them.
pub struct HostIoCall<'a> {
    pub engine: &'a mut NativeEngine,
    pub jail: &'a Jail,
    pub files: &'a mut dyn FileTracking,
    pub kwargs: &'a Map<String, Value>,
}

/// An entry point: it reads and writes under the jail, journals what it writes, and returns
/// the operator's result (`{"status": "FINISHED", ...}`).
pub type HostIo = fn(&mut HostIoCall<'_>) -> Result<Value, CommandError>;

/// One operator: its id, the entry point that serves it, and what a program can call until
/// that is bound.
pub(super) struct Binding {
    pub(super) op: &'static str,
    pub(super) entry: &'static str,
    pub(super) bound: Option<HostIo>,
    pub(super) meanwhile: &'static str,
}

const fn unbound(op: &'static str, entry: &'static str, meanwhile: &'static str) -> Binding {
    Binding {
        op,
        entry,
        bound: None,
        meanwhile,
    }
}

/// Every host-dispatched operator of the `bl_ops` table. To serve one, set its `bound`.
pub(super) const HOST_IO_BINDINGS: &[Binding] = &[
    unbound(
        "import_anim.bvh",
        "native_assets_ops::bvh::import",
        "Build the armature and its keys with D and keyframe_insert.",
    ),
    unbound(
        "export_anim.bvh",
        "native_assets_ops::bvh::export",
        "Write the file with fs.write from the armature's bones and keys.",
    ),
    unbound(
        "import_curve.svg",
        "native_assets_ops::svg::import",
        "Read the file with fs.read and build the curves with D.",
    ),
    unbound(
        "uv.export_layout",
        "native_assets_ops::uv_layout::export",
        "Read the UV map with bulk.mesh_read and write the layout with fs.write.",
    ),
    unbound(
        "import_scene.fbx",
        "native_assets_ops::fbx",
        "Call ba.asset.import with the file's path.",
    ),
    unbound(
        "export_scene.fbx",
        "native_assets_ops::fbx",
        "Call ba.asset.export with the file's path.",
    ),
    unbound(
        "import_scene.gltf",
        "native_assets_ops::gltf",
        "Call ba.asset.import with the file's path.",
    ),
    unbound(
        "export_scene.gltf",
        "native_assets_ops::gltf",
        "Call ba.export.glb with the file's path.",
    ),
    unbound(
        "cycles.denoise_animation",
        "the render commands",
        "Denoise with ba.render.frame or ba.render.sequence.",
    ),
    unbound(
        "cycles.merge_images",
        "the render commands",
        "Render the passes in one ba.render.frame call.",
    ),
    unbound(
        "cycles.use_shading_nodes",
        "the material commands",
        "Set material.use_nodes = true on the material.",
    ),
];

/// The binding of a host-dispatched operator, by its canonical id.
pub(super) fn binding(op: &str) -> Option<&'static Binding> {
    HOST_IO_BINDINGS.iter().find(|binding| binding.op == op)
}

impl Binding {
    /// Run the operator, or say that nothing serves it yet.
    pub(super) fn run(&self, call: &mut HostIoCall<'_>) -> Result<Value, CommandError> {
        match self.bound {
            Some(entry) => entry(call),
            None => Err(CommandError::new(
                ErrorCode::InvalidState,
                format!(
                    "bpy.ops.{} is not available: its body ({}) is not bound to this host yet",
                    self.op, self.entry
                ),
            )
            .with_hint(self.meanwhile)),
        }
    }
}
