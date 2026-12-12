//! Native Rust registration of the Cycles render engine, all its RNA property groups,
//! device preferences, render passes, session lifecycle, and blend-file version migrations.
//!
//! Replaces `intern/cycles/blender/addon/{__init__,engine,properties,version_update}.py`
//! with zero embedded Python involvement.

mod engine;
pub(crate) mod ffi;
mod properties;
mod version_update;

use std::ffi::c_char;

/// Install the startup and exit hooks so Blender registers Cycles from Rust inside
/// `WM_init` (at the exact point stock loads `addons_core/cycles`) and tears Cycles
/// down during `ba_shutdown`.
pub(crate) fn install_hooks() {
    unsafe {
        ffi::ba_set_startup_hook(Some(on_startup));
        ffi::ba_set_exit_hook(Some(on_exit));
    }
}

extern "C" fn on_startup() {
    let mut cycles_dir = [0 as c_char; 4096];
    let mut user_dir = [0 as c_char; 4096];
    unsafe {
        ffi::ba_resource_paths(
            cycles_dir.as_mut_ptr(),
            cycles_dir.len() as i32,
            user_dir.as_mut_ptr(),
            user_dir.len() as i32,
        );
        ffi::ba_ccl_init(
            cycles_dir.as_ptr(),
            user_dir.as_ptr(),
            ffi::ba_is_background(),
        );
    }

    properties::register();
    engine::register();
    version_update::register();
}

extern "C" fn on_exit() {
    engine::free_all_sessions();
    unsafe {
        ffi::ba_ccl_exit();
    }
}
