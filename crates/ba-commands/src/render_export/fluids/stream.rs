//! External GPU streaming fast path for `.bfluid` inputs.
//!
//! Because `NativeEngine` delegates rendering to the standalone
//! `ba-cycles-worker`, this fast path currently returns `Ok(None)` so `Local`
//! falls back to uploading the validated frame geometry directly.
use super::*;

#[cfg(feature = "test-hooks")]
pub(super) static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

impl Local {
    pub(super) fn try_render<T>(
        &self,
        _engine: &mut NativeEngine,
        _frame: i32,
        _draw: &mut impl FnMut(&mut NativeEngine) -> Result<T, ba_core::engine_abi::CommandError>,
    ) -> Result<Option<T>, ba_core::engine_abi::CommandError> {
        Ok(None)
    }
}