//! mesh.bmesh_ops, mesh.boolean, mesh.remesh, mesh.decimate, mesh.sculpt_strokes,
//! mesh.from_buffers, mesh.inspect, mesh.compare and mesh.evaluate.

pub mod bmesh_ops;
pub mod boolean;
pub mod buffers;
pub mod compare;
pub mod decimate;
pub mod evaluate;
pub mod inspect;
pub mod remesh;
pub mod sculpt;

use super::NativeRegistry;

pub fn register(reg: &mut NativeRegistry) {
    bmesh_ops::register(reg);
    boolean::register(reg);
    remesh::register(reg);
    decimate::register(reg);
    sculpt::register(reg);
    buffers::register(reg);
    inspect::register(reg);
    compare::register(reg);
    evaluate::register(reg);
}
