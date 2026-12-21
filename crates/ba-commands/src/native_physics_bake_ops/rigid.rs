//! GPU rigid bodies: `rigid.solve`, `rigid.presets` and `bake.physics` with kind RIGIDBODY.

use super::NativeContext;
use ba_protocol::CommandError;
use serde_json::Value;

pub fn handle_presets(
    _ctx: &mut NativeContext<'_>,
    _params: &Value,
) -> Result<Value, CommandError> {
    Ok(serde_json::json!({"presets": ["preview", "balanced", "quality"]}))
}

pub fn handle_solve(_ctx: &mut NativeContext<'_>, _params: &Value) -> Result<Value, CommandError> {
    Err(super::state("rigid.solve is not available", "Pending."))
}
