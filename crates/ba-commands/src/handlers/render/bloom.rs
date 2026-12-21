//! Temporary bloom compositor guard.
//!
//! The standalone Cycles worker does not evaluate Blender compositor glare
//! graphs, so `bloom: false` / omitted is a no-op and requesting `bloom` fails
//! loudly with a clear fix hint rather than silently ignoring the option.
use ba_protocol::{CommandError, ErrorCode};
use serde_json::Value;

pub(super) struct Bloom;

impl Bloom {
    pub(super) fn apply(params: &Value) -> Result<Option<Self>, CommandError> {
        match params.get("bloom") {
            None | Some(Value::Null) | Some(Value::Bool(false)) => Ok(None),
            Some(_) => Err(CommandError::new(
                ErrorCode::InvalidState,
                "Compositor bloom is not supported by the standalone native render worker",
            )
            .with_hint("Pass bloom:false or apply bloom as a post-process on the rendered image.")),
        }
    }
}