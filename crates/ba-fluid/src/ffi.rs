//! Raw C ABI declarations matching `manta_fluid_driver.h` and `ba_shim.h`.

#![allow(non_camel_case_types)]

use libc::{c_char, c_double, c_float, c_int, c_void};

pub const BA_OK: i32 = 0;

pub const BA_MANTA_NONE: i32 = 0;
pub const BA_MANTA_BOOL: i32 = 1;
pub const BA_MANTA_INT: i32 = 2;
pub const BA_MANTA_FLOAT: i32 = 3;
pub const BA_MANTA_STRING: i32 = 4;
pub const BA_MANTA_VEC3: i32 = 5;
pub const BA_MANTA_VEC4: i32 = 6;
pub const BA_MANTA_HANDLE: i32 = 7;
pub const BA_MANTA_TYPE: i32 = 8;
pub const BA_MANTA_HANDLE_LIST: i32 = 9;
pub const BA_MANTA_FLOAT_LIST: i32 = 10;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaMantaVal {
    pub tag: i32,
    pub len: u32,
    pub i: i64,
    pub f: c_double,
    pub vec: [c_float; 4],
    pub handle: u64,
    pub str: *const c_char,
    pub handles: *const u64,
    pub floats: *const c_float,
}

impl Default for BaMantaVal {
    fn default() -> Self {
        Self {
            tag: BA_MANTA_NONE,
            len: 0,
            i: 0,
            f: 0.0,
            vec: [0.0; 4],
            handle: 0,
            str: std::ptr::null(),
            handles: std::ptr::null(),
            floats: std::ptr::null(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaMantaKwArg {
    pub name: *const c_char,
    pub val: BaMantaVal,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct BaFluidPointers {
    pub flags: u64,
    pub phi_in: u64,
    pub phi_static_in: u64,
    pub velocity_x: u64,
    pub velocity_y: u64,
    pub velocity_z: u64,
    pub force_x: u64,
    pub force_y: u64,
    pub force_z: u64,
    pub pressure: u64,

    pub phi_out_in: u64,
    pub phi_out_static_in: u64,

    pub phi_obs_in: u64,
    pub phi_obs_static_in: u64,
    pub ob_velocity_x: u64,
    pub ob_velocity_y: u64,
    pub ob_velocity_z: u64,
    pub num_obstacle: u64,

    pub phi_guide_in: u64,
    pub guide_velocity_x: u64,
    pub guide_velocity_y: u64,
    pub guide_velocity_z: u64,
    pub num_guide: u64,

    pub in_velocity_x: u64,
    pub in_velocity_y: u64,
    pub in_velocity_z: u64,

    pub density: u64,
    pub density_in: u64,
    pub shadow: u64,
    pub emission_in: u64,
    pub heat: u64,
    pub heat_in: u64,
    pub flame: u64,
    pub fuel: u64,
    pub react: u64,
    pub fuel_in: u64,
    pub react_in: u64,
    pub color_r: u64,
    pub color_g: u64,
    pub color_b: u64,
    pub color_r_in: u64,
    pub color_g_in: u64,
    pub color_b_in: u64,

    pub density_high: u64,
    pub texture_u: u64,
    pub texture_v: u64,
    pub texture_w: u64,
    pub texture_u2: u64,
    pub texture_v2: u64,
    pub texture_w2: u64,
    pub flame_high: u64,
    pub fuel_high: u64,
    pub react_high: u64,
    pub color_r_high: u64,
    pub color_g_high: u64,
    pub color_b_high: u64,

    pub phi: u64,
    pub flip_particle_data: u64,
    pub flip_particle_velocity: u64,

    pub mesh_nodes: u64,
    pub mesh_triangles: u64,
    pub mesh_velocities: u64,

    pub particle_data: u64,
    pub particle_velocity: u64,
    pub particle_life: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaFluidDriver {
    pub create_solver: Option<
        unsafe extern "C" fn(
            solver_id: i32,
            manta_opaque: *const c_void,
            fmd_opaque: *const c_void,
            debug_level: i32,
        ) -> i32,
    >,
    pub destroy_solver: Option<unsafe extern "C" fn(solver_id: i32)>,
    pub init_component: Option<
        unsafe extern "C" fn(
            solver_id: i32,
            component: i32,
            manta_opaque: *const c_void,
            fmd_opaque: *const c_void,
        ) -> i32,
    >,
    pub update_variables: Option<
        unsafe extern "C" fn(
            solver_id: i32,
            manta_opaque: *const c_void,
            fmd_opaque: *const c_void,
        ) -> i32,
    >,
    pub adapt_timestep: Option<unsafe extern "C" fn(solver_id: i32) -> i32>,
    pub get_frame: Option<unsafe extern "C" fn(solver_id: i32) -> i32>,
    pub get_timestep: Option<unsafe extern "C" fn(solver_id: i32) -> c_float>,
    pub bake: Option<
        unsafe extern "C" fn(
            solver_id: i32,
            op_kind: i32,
            dir: *const c_char,
            frame: i32,
            vol_fmt: *const c_char,
            mesh_fmt: *const c_char,
            resumable: i32,
        ) -> i32,
    >,
    pub write_cache: Option<
        unsafe extern "C" fn(
            solver_id: i32,
            op_kind: i32,
            dir: *const c_char,
            frame: i32,
            vol_fmt: *const c_char,
            resumable: i32,
        ) -> i32,
    >,
    pub read_cache: Option<
        unsafe extern "C" fn(
            solver_id: i32,
            op_kind: i32,
            dir: *const c_char,
            frame: i32,
            vol_fmt: *const c_char,
            mesh_fmt: *const c_char,
            resumable: i32,
            source_domain: i32,
        ) -> i32,
    >,
    pub update_pointers: Option<
        unsafe extern "C" fn(
            solver_id: i32,
            manta_opaque: *mut c_void,
            fmd_opaque: *const c_void,
            flush: i32,
        ) -> i32,
    >,
}

unsafe extern "C" {
    pub fn ba_last_error() -> *const c_char;
    pub fn ba_free_string(s: *mut c_char);
    pub fn ba_fluid_register_driver(driver: *const BaFluidDriver) -> c_int;
    pub fn ba_manta_call_fn(
        fn_name: *const c_char,
        pos: *const BaMantaVal,
        n_pos: u32,
        kw: *const BaMantaKwArg,
        n_kw: u32,
        out_ret: *mut BaMantaVal,
    ) -> c_int;
    pub fn ba_manta_construct(
        class_name: *const c_char,
        pos: *const BaMantaVal,
        n_pos: u32,
        kw: *const BaMantaKwArg,
        n_kw: u32,
        out_handle: *mut u64,
    ) -> c_int;
    pub fn ba_manta_call_method(
        handle: u64,
        method_name: *const c_char,
        pos: *const BaMantaVal,
        n_pos: u32,
        kw: *const BaMantaKwArg,
        n_kw: u32,
        out_ret: *mut BaMantaVal,
    ) -> c_int;
    pub fn ba_manta_get_prop(
        handle: u64,
        prop_name: *const c_char,
        out_ret: *mut BaMantaVal,
    ) -> c_int;
    pub fn ba_manta_set_prop(
        handle: u64,
        prop_name: *const c_char,
        val: *const BaMantaVal,
    ) -> c_int;
    pub fn ba_manta_data_ptr(handle: u64, kind: i32, out_ptr: *mut u64) -> c_int;
    pub fn ba_manta_release(handle: u64);
    pub fn ba_manta_val_free(val: *mut BaMantaVal);
    pub fn ba_manta_read_domain_config(
        manta_opaque: *const c_void,
        fmd_opaque: *const c_void,
        out_json: *mut *mut c_char,
    ) -> c_int;
    pub fn ba_manta_apply_pointers(
        manta_opaque: *mut c_void,
        ptrs: *const BaFluidPointers,
    ) -> c_int;
}

pub fn last_error() -> String {
    unsafe {
        let p = ba_last_error();
        if p.is_null() {
            "unknown Mantaflow bridge error".to_string()
        } else {
            std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

/// # Safety
/// `manta_opaque` and `fmd_opaque` must be valid Blender `MANTA` and `FluidModifierData` pointers.
pub unsafe fn read_domain_config(
    manta_opaque: *const c_void,
    fmd_opaque: *const c_void,
) -> Result<String, String> {
    let mut out: *mut c_char = std::ptr::null_mut();
    let rc = unsafe { ba_manta_read_domain_config(manta_opaque, fmd_opaque, &mut out) };
    if rc != BA_OK {
        return Err(last_error());
    }
    if out.is_null() {
        return Err("ba_manta_read_domain_config returned null".to_string());
    }
    let s = unsafe {
        let owned = std::ffi::CStr::from_ptr(out).to_string_lossy().into_owned();
        ba_free_string(out);
        owned
    };
    Ok(s)
}
