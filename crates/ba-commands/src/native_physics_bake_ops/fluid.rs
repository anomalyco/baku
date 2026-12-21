//! GPU fluids: `fluid.solve`, `fluid.presets`, `fluid.import_sequence`,
//! `fluid.load_sequence_frame` and `bake.physics` with kind FLUID.

use super::{NativeContext, bake::PhysicsRequest};
use ba_protocol::CommandError;
use serde_json::Value;

pub fn handle_presets(
    _ctx: &mut NativeContext<'_>,
    _params: &Value,
) -> Result<Value, CommandError> {
    Err(super::state("fluid.presets is not available", "Pending."))
}

pub fn handle_solve(_ctx: &mut NativeContext<'_>, _params: &Value) -> Result<Value, CommandError> {
    Err(super::state("fluid.solve is not available", "Pending."))
}

pub fn handle_import_sequence(
    _ctx: &mut NativeContext<'_>,
    _params: &Value,
) -> Result<Value, CommandError> {
    Err(super::state(
        "fluid.import_sequence is not available",
        "Pending.",
    ))
}

pub fn handle_load_sequence_frame(
    _ctx: &mut NativeContext<'_>,
    _params: &Value,
) -> Result<Value, CommandError> {
    Err(super::state(
        "fluid.load_sequence_frame is not available",
        "Pending.",
    ))
}

/// Bake a GPU fluid for `request`; `gpu_fluid` is the request's `gpu_fluid` object.
pub(crate) fn bake(
    _ctx: &mut NativeContext<'_>,
    _request: &PhysicsRequest,
    _gpu_fluid: &Value,
) -> Result<Value, CommandError> {
    Err(super::state("GPU fluid is not available", "Pending."))
}
