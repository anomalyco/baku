//! What the session supplies around the native command modules: the configuration file, job
//! control, GPU admission, the idle clock, and the adapters that give `native_assets_ops`,
//! `native_physics_bake_ops` and `native_script_ops` the session's files and commands.

#[cfg(feature = "script")]
pub(crate) mod asset_operators;
pub mod assets;
pub mod config;
pub mod gpu;
pub mod jobs;
pub mod physics;
mod render_pending;
pub mod scene;
pub mod script;
#[cfg(feature = "script")]
pub mod script_modules;
pub mod session;
#[cfg(test)]
mod spec_defaults;

/// What the render handlers export to the rest of the crate.
pub mod render {
    pub use super::render_pending::{
        GPU_OPT_IN_HINT, cycles_device_reason, cycles_kernels_state, last_cycles_device,
    };
}

use crate::HandlerRegistry;

pub fn register_all(reg: &mut HandlerRegistry) {
    for (name, handler) in crate::native_core_ops::NativeRegistry::new().handlers() {
        reg.register(name, handler);
    }
    assets::register(reg);
    physics::register(reg);
    script::register(reg);
    jobs::register(reg);
    render_pending::register(reg);
}
