//! Python-free Freestyle stylization engine for Baku:
//! - Parameter Editor (`FREESTYLE_CONTROL_EDITOR_MODE`) implemented in native Rust;
//! - Custom style modules (`FREESTYLE_CONTROL_SCRIPT_MODE`) executed in Psychoscript.

mod constants;
mod editor;
mod modifiers;
mod predicates;
mod script;

use blender_sys::freestyle::{ba_freestyle_last_stroke_count, ba_freestyle_register_hooks};
use libc::{c_char, c_void};
use std::ffi::CStr;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Once;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static REGISTER_ONCE: Once = Once::new();
static LAST_STROKE_GEN_US: AtomicU64 = AtomicU64::new(0);

/// Register the native Rust Parameter Editor and Psychoscript style-module hooks with `libbaku`.
/// Safe to call multiple times; registers once per process.
pub fn register_hooks() {
    REGISTER_ONCE.call_once(|| unsafe {
        ba_freestyle_register_hooks(Some(editor_trampoline), Some(script_trampoline));
    });
}

/// Stroke count produced by the most recent Freestyle pass (for tests & tear invariants).
pub fn last_stroke_count() -> i32 {
    unsafe { ba_freestyle_last_stroke_count() }
}

/// Duration in microseconds of the most recent Rust/Psychoscript stroke-generation callback.
pub fn last_stroke_gen_us() -> u64 {
    LAST_STROKE_GEN_US.load(Ordering::Relaxed)
}

/// Clear any prior Freestyle style module error before starting a new render.
pub fn clear_script_error() {
    script::clear_error();
}

/// Last error message from a Psychoscript Freestyle style module (for diagnostics & tests).
pub fn last_script_error() -> Option<String> {
    script::last_error()
}

unsafe extern "C" fn editor_trampoline(
    scene: *const c_void,
    vl_name: *const c_char,
    ls_name: *const c_char,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let t0 = Instant::now();
        let rc = editor::process_lineset(scene, vl_name, ls_name);
        LAST_STROKE_GEN_US.store(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        rc
    }))
    .unwrap_or_else(|_| {
        eprintln!("Freestyle: panic caught in native Rust parameter editor");
        1
    })
}

unsafe extern "C" fn script_trampoline(
    scene: *const c_void,
    vl_name: *const c_char,
    name: *const c_char,
    source_utf8: *const c_char,
    filepath: *const c_char,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let to_str = |p: *const c_char| -> &str {
            if p.is_null() {
                ""
            } else {
                unsafe { CStr::from_ptr(p) }.to_str().unwrap_or("")
            }
        };
        script::run_script_module(
            scene,
            to_str(vl_name),
            to_str(name),
            to_str(source_utf8),
            to_str(filepath),
        )
    }))
    .unwrap_or_else(|_| {
        script::set_error("panic caught in Psychoscript style module".to_owned());
        1
    })
}
