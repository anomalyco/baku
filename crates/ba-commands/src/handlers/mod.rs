//! What the session supplies around the native command modules: the configuration file, job
//! control, GPU admission, the idle clock, and the adapters that give `native_assets_ops`
//! and `native_physics_bake_ops` the session's files and commands.

pub mod anim_studio;
pub mod assets;
pub mod blood;
pub mod config;
pub mod ext_v2;
pub mod gpu;
pub mod jobs;
pub mod mocap;
pub mod physics;
pub mod playback;
pub mod render;
pub mod render_console;
#[cfg(feature = "farm")]
pub mod remote_run;
pub mod scene;
pub mod session;
mod source;

/// Test-only entry point calling `handlers::source::local` directly.
#[cfg(all(feature = "farm", feature = "test-hooks"))]
pub fn test_source_local(
    engine: &ba_core::dom::NativeEngine,
    params: &serde_json::Value,
) -> Result<Option<crate::render_export::fluids::Local>, ba_protocol::CommandError> {
    source::local(engine, params)
}
#[cfg(test)]
mod spec_defaults;
pub mod watch;

use crate::HandlerRegistry;

pub fn register_all(reg: &mut HandlerRegistry) {
    for (name, handler) in crate::native_core_ops::NativeRegistry::new().handlers() {
        reg.register(name, handler);
    }
    assets::register(reg);
    anim_studio::register(reg);
    ext_v2::register(reg);
    physics::register(reg);
    reg.register("program.run", blood::handle);
    jobs::register(reg);
    mocap::register(reg);
    render::register(reg);
}
