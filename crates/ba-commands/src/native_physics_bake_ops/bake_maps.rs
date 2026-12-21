//! GPU UV-space map baking: `bake.maps`.

use super::NativeContext;
use ba_protocol::CommandError;
use serde_json::Value;

pub fn handle(_ctx: &mut NativeContext<'_>, _params: &Value) -> Result<Value, CommandError> {
    Err(super::state("bake.maps is not available", "Pending."))
}
