//! Physics bakes and cache clearing: `bake.physics` and `bake.clear`.

use super::NativeContext;
use ba_protocol::CommandError;
use serde_json::Value;

/// What `bake.physics` asks one solver for, after validation.
#[derive(Clone, Debug)]
pub(crate) struct PhysicsRequest {
    /// Object filter from the request; empty means every object.
    pub objects: Vec<String>,
    pub frame_start: i64,
    /// Last frame, inclusive.
    pub frame_end: i64,
    pub frame_step: i64,
    pub overwrite: bool,
}

impl PhysicsRequest {
    /// Sampled frames: frame_start, then every frame_step up to frame_end.
    pub(crate) fn frames(&self) -> Vec<i64> {
        (self.frame_start..=self.frame_end)
            .step_by(self.frame_step.max(1) as usize)
            .collect()
    }
}

pub fn handle_physics(
    _ctx: &mut NativeContext<'_>,
    _params: &Value,
) -> Result<Value, CommandError> {
    Err(super::state("bake.physics is not available", "Pending."))
}

pub fn handle_clear(_ctx: &mut NativeContext<'_>, _params: &Value) -> Result<Value, CommandError> {
    Err(super::state("bake.clear is not available", "Pending."))
}
