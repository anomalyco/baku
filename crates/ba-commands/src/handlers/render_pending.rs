//! The render commands while their handlers are being moved onto the standalone Cycles
//! worker: `render.frame`, `render.sequence` and `render.contact_sheet` are registered, so
//! admission and the command list stay whole, and refused until the worker-backed handlers
//! replace this file.

use crate::{CommandContext, HandlerRegistry};
use ba_protocol::{CommandError, ErrorCode};
use serde_json::Value;

/// The hint on a request that needs the GPU in a session started without it.
pub const GPU_OPT_IN_HINT: &str = "This session runs GPU-free (session.info gpu.reason says why) and \
     never takes VRAM. Restart it with the GPU when the card is free: BAKU_GPU=1 ba --session \
     <name> daemon restart (ba-daemon --gpu when launching the daemon directly). GPU-free \
     sessions can still render with Cycles on the CPU (engine CYCLES).";

/// The Cycles compute device the session's last render resolved, once one did.
pub fn last_cycles_device() -> Option<String> {
    None
}

/// Why this session's Cycles compute device is the CPU, when it is.
pub fn cycles_device_reason() -> Option<String> {
    None
}

/// The render worker's kernel warm-up: "none", "compiling", "ready" or "failed".
pub fn cycles_kernels_state() -> &'static str {
    "none"
}

fn refuse(_ctx: &mut CommandContext<'_>, _params: &Value) -> Result<Value, CommandError> {
    Err(CommandError::new(
        ErrorCode::InvalidState,
        "Rendering is not available in this build: its commands are not connected to the render worker",
    )
    .with_hint("Use a build whose render commands run on ba-cycles-worker."))
}

pub fn register(reg: &mut HandlerRegistry) {
    reg.register("render.frame", refuse);
    reg.register("render.sequence", refuse);
    reg.register("render.contact_sheet", refuse);
}
