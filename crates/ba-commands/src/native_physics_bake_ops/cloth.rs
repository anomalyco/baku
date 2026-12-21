//! GPU cloth: `cloth.solve`, `cloth.presets` and `bake.physics` with kind CLOTH.

use super::{NativeContext, bake::PhysicsRequest};
use ba_protocol::CommandError;
use serde_json::Value;

pub fn handle_presets(
    _ctx: &mut NativeContext<'_>,
    _params: &Value,
) -> Result<Value, CommandError> {
    Ok(serde_json::json!(ba_cloth_gpu::PRESETS))
}

pub fn handle_solve(_ctx: &mut NativeContext<'_>, _params: &Value) -> Result<Value, CommandError> {
    Err(super::state("cloth.solve is not available", "Pending."))
}

/// Why the GPU solver cannot bake these objects, or `None` when it can.
pub(crate) fn unsupported(
    _ctx: &NativeContext<'_>,
    _objects: &[String],
) -> Result<Option<String>, CommandError> {
    Ok(Some("pending".into()))
}

/// Bake cloth for `request`; `options` is the request's `gpu_cloth` object or null.
pub(crate) fn bake(
    _ctx: &mut NativeContext<'_>,
    _request: &PhysicsRequest,
    _options: &Value,
) -> Result<Value, CommandError> {
    Err(super::state("GPU cloth is not available", "Pending."))
}
