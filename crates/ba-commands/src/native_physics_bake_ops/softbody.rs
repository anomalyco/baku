//! GPU soft bodies: `softbody.solve`, `softbody.presets` and `bake.physics` with kind SOFT_BODY.

use super::{NativeContext, bake::PhysicsRequest};
use ba_protocol::CommandError;
use serde_json::Value;

pub fn handle_presets(
    _ctx: &mut NativeContext<'_>,
    _params: &Value,
) -> Result<Value, CommandError> {
    Ok(serde_json::json!(ba_cloth_gpu::softbody::PRESETS))
}

pub fn handle_solve(_ctx: &mut NativeContext<'_>, _params: &Value) -> Result<Value, CommandError> {
    Err(super::state("softbody.solve is not available", "Pending."))
}

/// Why the GPU solver cannot bake these objects, or `None` when it can.
pub(crate) fn unsupported(
    _ctx: &NativeContext<'_>,
    _objects: &[String],
) -> Result<Option<String>, CommandError> {
    Ok(Some("pending".into()))
}

/// Bake soft bodies for `request`; `options` is the request's `gpu_softbody` object or null.
pub(crate) fn bake(
    _ctx: &mut NativeContext<'_>,
    _request: &PhysicsRequest,
    _options: &Value,
) -> Result<Value, CommandError> {
    Err(super::state("GPU soft body is not available", "Pending."))
}
