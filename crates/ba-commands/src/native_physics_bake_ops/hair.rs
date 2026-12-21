//! GPU hair guides: `bake.physics` with kind PARTICLE.

use super::{NativeContext, bake::PhysicsRequest};
use ba_protocol::CommandError;
use serde_json::Value;

/// Why the GPU solver cannot bake these objects, or `None` when it can.
pub(crate) fn unsupported(
    _ctx: &NativeContext<'_>,
    _objects: &[String],
) -> Result<Option<String>, CommandError> {
    Ok(Some("pending".into()))
}

/// Bake hair guides for `request`.
pub(crate) fn bake(
    _ctx: &mut NativeContext<'_>,
    _request: &PhysicsRequest,
) -> Result<Value, CommandError> {
    Err(super::state("GPU hair is not available", "Pending."))
}
