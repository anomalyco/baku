//! Python-free fluid simulation driver for Baku: runs Blender's Mantaflow orchestration
//! in Psychoscript, calling Mantaflow's compiled C++ TBB/OpenVDB kernels through the
//! stateless `ba_manta_*` C bridge.

pub mod ffi;
mod host;
mod session;

use ffi::BaFluidDriver;
use libc::{c_char, c_float, c_void};
use session::FluidSession;
use std::collections::HashMap;
use std::ffi::CStr;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Mutex, OnceLock};

fn sessions() -> &'static Mutex<HashMap<i32, FluidSession>> {
    static SESSIONS: OnceLock<Mutex<HashMap<i32, FluidSession>>> = OnceLock::new();
    SESSIONS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Number of active fluid solver sessions (for soak/leak verification).
pub fn live_solver_count() -> usize {
    sessions().lock().unwrap_or_else(|p| p.into_inner()).len()
}

/// Number of active native Mantaflow object handles (for soak/leak verification).
pub fn live_handle_count() -> usize {
    host::live_handle_count()
}

fn cstr_lossy(p: *const c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(p).to_string_lossy().into_owned() }
    }
}

unsafe extern "C" fn cb_create_solver(
    solver_id: i32,
    manta_opaque: *const c_void,
    fmd_opaque: *const c_void,
    debug_level: i32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let cfg = match unsafe { ffi::read_domain_config(manta_opaque, fmd_opaque) } {
            Ok(c) => c,
            Err(e) => {
                eprintln!("[ba-fluid] create_solver config error: {e}");
                return 0;
            }
        };
        match FluidSession::new(solver_id, &cfg, debug_level) {
            Ok(sess) => {
                let mut map = sessions().lock().unwrap_or_else(|p| p.into_inner());
                map.insert(solver_id, sess);
                1
            }
            Err(e) => {
                eprintln!("[ba-fluid] create_solver failed: {e}");
                0
            }
        }
    }))
    .unwrap_or(0)
}

unsafe extern "C" fn cb_destroy_solver(solver_id: i32) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let removed = {
            let mut map = sessions().lock().unwrap_or_else(|p| p.into_inner());
            map.remove(&solver_id)
        };
        drop(removed);
    }));
}

unsafe extern "C" fn cb_init_component(
    solver_id: i32,
    component: i32,
    manta_opaque: *const c_void,
    fmd_opaque: *const c_void,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let cfg = match unsafe { ffi::read_domain_config(manta_opaque, fmd_opaque) } {
            Ok(c) => c,
            Err(e) => {
                eprintln!("[ba-fluid] init_component config error: {e}");
                return 0;
            }
        };
        let mut map = sessions().lock().unwrap_or_else(|p| p.into_inner());
        let Some(sess) = map.get_mut(&solver_id) else {
            return 0;
        };
        match sess.init_component(component, &cfg) {
            Ok(()) => 1,
            Err(e) => {
                eprintln!("[ba-fluid] init_component({component}) error: {e}");
                0
            }
        }
    }))
    .unwrap_or(0)
}

unsafe extern "C" fn cb_update_variables(
    solver_id: i32,
    manta_opaque: *const c_void,
    fmd_opaque: *const c_void,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let cfg = match unsafe { ffi::read_domain_config(manta_opaque, fmd_opaque) } {
            Ok(c) => c,
            Err(e) => {
                eprintln!("[ba-fluid] update_variables config error: {e}");
                return 0;
            }
        };
        let mut map = sessions().lock().unwrap_or_else(|p| p.into_inner());
        let Some(sess) = map.get_mut(&solver_id) else {
            return 0;
        };
        match sess.update_variables(&cfg) {
            Ok(()) => 1,
            Err(e) => {
                eprintln!("[ba-fluid] update_variables error: {e}");
                0
            }
        }
    }))
    .unwrap_or(0)
}

unsafe extern "C" fn cb_adapt_timestep(solver_id: i32) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let mut map = sessions().lock().unwrap_or_else(|p| p.into_inner());
        let Some(sess) = map.get_mut(&solver_id) else {
            return 0;
        };
        match sess.adapt_timestep() {
            Ok(()) => 1,
            Err(e) => {
                eprintln!("[ba-fluid] adapt_timestep error: {e}");
                0
            }
        }
    }))
    .unwrap_or(0)
}

unsafe extern "C" fn cb_get_frame(solver_id: i32) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let mut map = sessions().lock().unwrap_or_else(|p| p.into_inner());
        map.get_mut(&solver_id).map(|s| s.get_frame()).unwrap_or(0)
    }))
    .unwrap_or(0)
}

unsafe extern "C" fn cb_get_timestep(solver_id: i32) -> c_float {
    catch_unwind(AssertUnwindSafe(|| {
        let mut map = sessions().lock().unwrap_or_else(|p| p.into_inner());
        map.get_mut(&solver_id)
            .map(|s| s.get_timestep())
            .unwrap_or(0.1)
    }))
    .unwrap_or(0.1)
}

unsafe extern "C" fn cb_bake(
    solver_id: i32,
    op_kind: i32,
    dir: *const c_char,
    frame: i32,
    vol_fmt: *const c_char,
    mesh_fmt: *const c_char,
    resumable: i32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let dir_s = cstr_lossy(dir);
        let vol_s = cstr_lossy(vol_fmt);
        let mesh_s = cstr_lossy(mesh_fmt);
        let mut map = sessions().lock().unwrap_or_else(|p| p.into_inner());
        let Some(sess) = map.get_mut(&solver_id) else {
            return 0;
        };
        match sess.bake(op_kind, &dir_s, frame, &vol_s, &mesh_s, resumable != 0) {
            Ok(()) => 1,
            Err(e) => {
                eprintln!("[ba-fluid] bake error: {e}");
                0
            }
        }
    }))
    .unwrap_or(0)
}

unsafe extern "C" fn cb_write_cache(
    solver_id: i32,
    op_kind: i32,
    dir: *const c_char,
    frame: i32,
    vol_fmt: *const c_char,
    resumable: i32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let dir_s = cstr_lossy(dir);
        let vol_s = cstr_lossy(vol_fmt);
        let mut map = sessions().lock().unwrap_or_else(|p| p.into_inner());
        let Some(sess) = map.get_mut(&solver_id) else {
            return 0;
        };
        match sess.write_cache(op_kind, &dir_s, frame, &vol_s, resumable != 0) {
            Ok(()) => 1,
            Err(e) => {
                eprintln!("[ba-fluid] write_cache error: {e}");
                0
            }
        }
    }))
    .unwrap_or(0)
}

unsafe extern "C" fn cb_read_cache(
    solver_id: i32,
    op_kind: i32,
    dir: *const c_char,
    frame: i32,
    vol_fmt: *const c_char,
    mesh_fmt: *const c_char,
    resumable: i32,
    source_domain: i32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let dir_s = cstr_lossy(dir);
        let vol_s = cstr_lossy(vol_fmt);
        let mesh_s = cstr_lossy(mesh_fmt);
        let mut map = sessions().lock().unwrap_or_else(|p| p.into_inner());
        let Some(sess) = map.get_mut(&solver_id) else {
            return 0;
        };
        match sess.read_cache(
            op_kind,
            &dir_s,
            frame,
            &vol_s,
            &mesh_s,
            resumable != 0,
            source_domain != 0,
        ) {
            Ok(()) => 1,
            Err(e) => {
                eprintln!("[ba-fluid] read_cache error: {e}");
                0
            }
        }
    }))
    .unwrap_or(0)
}

unsafe extern "C" fn cb_update_pointers(
    solver_id: i32,
    manta_opaque: *mut c_void,
    fmd_opaque: *const c_void,
    flush: i32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if flush != 0 {
            let zero = ffi::BaFluidPointers::default();
            unsafe { ffi::ba_manta_apply_pointers(manta_opaque, &zero) };
            return 1;
        }
        let cfg = match unsafe { ffi::read_domain_config(manta_opaque, fmd_opaque) } {
            Ok(c) => c,
            Err(e) => {
                eprintln!("[ba-fluid] update_pointers config error: {e}");
                return 0;
            }
        };
        let mut map = sessions().lock().unwrap_or_else(|p| p.into_inner());
        let Some(sess) = map.get_mut(&solver_id) else {
            return 0;
        };
        match sess.resolve_pointers(&cfg) {
            Ok(ptrs) => {
                let rc = unsafe { ffi::ba_manta_apply_pointers(manta_opaque, &ptrs) };
                if rc == ffi::BA_OK { 1 } else { 0 }
            }
            Err(e) => {
                eprintln!("[ba-fluid] update_pointers error: {e}");
                0
            }
        }
    }))
    .unwrap_or(0)
}

static DRIVER: BaFluidDriver = BaFluidDriver {
    create_solver: Some(cb_create_solver),
    destroy_solver: Some(cb_destroy_solver),
    init_component: Some(cb_init_component),
    update_variables: Some(cb_update_variables),
    adapt_timestep: Some(cb_adapt_timestep),
    get_frame: Some(cb_get_frame),
    get_timestep: Some(cb_get_timestep),
    bake: Some(cb_bake),
    write_cache: Some(cb_write_cache),
    read_cache: Some(cb_read_cache),
    update_pointers: Some(cb_update_pointers),
};

/// Register the Psychoscript fluid solver driver with `libbaku`.
pub fn register() {
    unsafe {
        ffi::ba_fluid_register_driver(&DRIVER);
    }
}

/// Unregister the driver and drop any remaining fluid solver sessions cleanly.
pub fn unregister() {
    let drained: Vec<FluidSession> = {
        let mut map = sessions().lock().unwrap_or_else(|p| p.into_inner());
        map.drain().map(|(_, v)| v).collect()
    };
    drop(drained);
    unsafe {
        ffi::ba_fluid_register_driver(std::ptr::null());
    }
}
