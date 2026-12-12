//! Cycles `RenderEngine` registration, per-engine `BlenderSession` lifetime management,
//! render/bake/preview callbacks, and render-pass registration.

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::{Mutex, OnceLock};

use super::ffi::{self, BaRenderEngineDesc, BaRnaPtr};

static SESSIONS: OnceLock<Mutex<HashMap<usize, usize>>> = OnceLock::new();

fn sessions() -> &'static Mutex<HashMap<usize, usize>> {
    SESSIONS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn get_session(engine: *mut c_void) -> Option<*mut c_void> {
    let guard = sessions().lock().unwrap_or_else(|p| p.into_inner());
    guard.get(&(engine as usize)).map(|&p| p as *mut c_void)
}

fn set_session(engine: *mut c_void, session: *mut c_void) {
    let mut guard = sessions().lock().unwrap_or_else(|p| p.into_inner());
    let old = guard.insert(engine as usize, session as usize);
    drop(guard);
    if let Some(old_ptr) = old
        && old_ptr != 0
        && old_ptr != session as usize
    {
        unsafe { ffi::ba_ccl_session_free(old_ptr as *mut c_void) };
    }
}

fn take_session(engine: *mut c_void) -> Option<*mut c_void> {
    let mut guard = sessions().lock().unwrap_or_else(|p| p.into_inner());
    guard.remove(&(engine as usize)).map(|p| p as *mut c_void)
}

pub(super) fn free_all_sessions() {
    let drained: Vec<usize> = {
        let mut guard = sessions().lock().unwrap_or_else(|p| p.into_inner());
        guard.drain().map(|(_, v)| v).collect()
    };
    for ptr in drained {
        if ptr != 0 {
            unsafe { ffi::ba_ccl_session_free(ptr as *mut c_void) };
        }
    }
}

pub(super) fn register() {
    let desc = BaRenderEngineDesc {
        idname: c"CYCLES".as_ptr(),
        name: c"Cycles".as_ptr(),
        flag: ffi::RE_USE_SHADING_NODES_CUSTOM
            | ffi::RE_USE_EEVEE_VIEWPORT
            | ffi::RE_USE_PREVIEW
            | ffi::RE_USE_SPHERICAL_STEREO
            | ffi::RE_USE_CUSTOM_FREESTYLE,
        update: Some(engine_update),
        render: Some(engine_render),
        render_frame_finish: Some(engine_render_frame_finish),
        draw: Some(engine_draw),
        bake: Some(engine_bake),
        view_update: None,
        view_draw: None,
        view_pause: Some(engine_view_pause),
        view_resume: Some(engine_view_resume),
        update_script_node: Some(engine_update_script_node),
        update_render_passes: Some(engine_update_render_passes),
        update_custom_camera: Some(engine_update_custom_camera),
        free: Some(engine_free),
    };
    unsafe {
        ffi::ba_engine_register(&desc);
    }
}

extern "C" fn engine_update(engine: *mut c_void, bmain: *mut c_void, depsgraph: *mut c_void) {
    let scene = unsafe { ffi::ba_depsgraph_scene(depsgraph) };

    let session = match get_session(engine) {
        Some(s) => s,
        None => {
            let mut preview_osl = 0i32;
            if unsafe { ffi::ba_engine_is_preview(engine) } != 0 && !scene.is_null() {
                let mut sptr = BaRnaPtr::default();
                let mut cscene = BaRnaPtr::default();
                unsafe {
                    ffi::ba_rnaptr_id(scene, &mut sptr);
                    if ffi::ba_rnaptr_get_ptr(&sptr, c"cycles".as_ptr(), &mut cscene) != 0 {
                        preview_osl = ffi::ba_rnaptr_get_bool(&cscene, c"shading_system".as_ptr());
                    }
                }
            }
            let s = unsafe {
                ffi::ba_ccl_session_create_offline(
                    engine,
                    ffi::ba_userpref_ptr(),
                    bmain,
                    preview_osl,
                )
            };
            set_session(engine, s);
            s
        }
    };

    unsafe {
        if ffi::ba_userpref_cycles_debug() != 0 {
            ffi::ba_ccl_debug_flags_sync(scene);
        } else {
            ffi::ba_ccl_debug_flags_reset();
        }
        ffi::ba_ccl_session_reset(session, bmain, depsgraph);
    }
}

extern "C" fn engine_render(engine: *mut c_void, depsgraph: *mut c_void) {
    if let Some(session) = get_session(engine) {
        unsafe { ffi::ba_ccl_session_render(session, depsgraph) };
    }
}

extern "C" fn engine_render_frame_finish(engine: *mut c_void) {
    if let Some(session) = get_session(engine) {
        unsafe { ffi::ba_ccl_session_render_frame_finish(session) };
    }
}

extern "C" fn engine_draw(_engine: *mut c_void, _context: *const c_void, _depsgraph: *mut c_void) {
    // Headless Baku has no SpaceImage draw callback.
}

extern "C" fn engine_bake(
    engine: *mut c_void,
    depsgraph: *mut c_void,
    object: *mut c_void,
    pass_type: i32,
    pass_filter: i32,
    width: i32,
    height: i32,
) {
    if let Some(session) = get_session(engine) {
        unsafe {
            let pass_name = ffi::ba_bake_pass_type_name(pass_type);
            ffi::ba_ccl_session_bake(
                session,
                depsgraph,
                object,
                pass_name,
                pass_filter,
                width,
                height,
            );
        }
    }
}

extern "C" fn engine_view_pause(engine: *mut c_void, _context: *const c_void) {
    if let Some(session) = get_session(engine) {
        unsafe { ffi::ba_ccl_session_view_pause(session, 1) };
    }
}

extern "C" fn engine_view_resume(engine: *mut c_void, _context: *const c_void) {
    if let Some(session) = get_session(engine) {
        unsafe { ffi::ba_ccl_session_view_pause(session, 0) };
    }
}

extern "C" fn engine_free(engine: *mut c_void) {
    if let Some(session) = take_session(engine) {
        unsafe { ffi::ba_ccl_session_free(session) };
    }
}

extern "C" fn engine_update_script_node(
    engine: *mut c_void,
    _ntree: *mut c_void,
    _node: *mut c_void,
) {
    let flags = unsafe { ffi::ba_ccl_build_flags() };
    if (flags & ffi::BA_CCL_BUILD_OSL) == 0 {
        unsafe {
            ffi::ba_engine_report(
                engine,
                ffi::RPT_ERROR,
                c"OSL support disabled in this build".as_ptr(),
            );
        }
    }
}

extern "C" fn engine_update_custom_camera(engine: *mut c_void, _cam: *mut c_void) {
    let flags = unsafe { ffi::ba_ccl_build_flags() };
    if (flags & ffi::BA_CCL_BUILD_OSL) == 0 {
        unsafe {
            ffi::ba_engine_report(
                engine,
                ffi::RPT_ERROR,
                c"OSL support disabled in this build".as_ptr(),
            );
        }
    }
}

/// Exact port of `intern/cycles/blender/addon/engine.py:list_render_passes` and `register_passes`.
extern "C" fn engine_update_render_passes(
    engine: *mut c_void,
    scene: *mut c_void,
    view_layer: *mut c_void,
) {
    if engine.is_null() || scene.is_null() || view_layer.is_null() {
        return;
    }

    let mut sptr = BaRnaPtr::default();
    let mut cscene = BaRnaPtr::default();
    let mut srender = BaRnaPtr::default();
    let mut vlptr = BaRnaPtr::default();
    let mut crl = BaRnaPtr::default();

    unsafe {
        ffi::ba_rnaptr_id(scene, &mut sptr);
        ffi::ba_rnaptr_get_ptr(&sptr, c"cycles".as_ptr(), &mut cscene);
        ffi::ba_rnaptr_get_ptr(&sptr, c"render".as_ptr(), &mut srender);
        let vl_srna = ffi::ba_rna_find_struct(c"ViewLayer".as_ptr());
        ffi::ba_rnaptr_discrete(vl_srna, view_layer, &mut vlptr);
        ffi::ba_rnaptr_get_ptr(&vlptr, c"cycles".as_ptr(), &mut crl);
    }

    let reg = |name: &CStr, chanid: &CStr, sock: i32| {
        let channels = chanid.to_bytes().len() as i32;
        unsafe {
            ffi::ba_engine_register_pass(
                engine,
                scene,
                view_layer,
                name.as_ptr(),
                channels,
                chanid.as_ptr(),
                sock,
            );
        }
    };

    let b =
        |ptr: &BaRnaPtr, prop: &CStr| unsafe { ffi::ba_rnaptr_get_bool(ptr, prop.as_ptr()) != 0 };

    // Combined pass.
    reg(c"Combined", c"RGBA", ffi::SOCK_RGBA);

    // Data passes.
    if b(&vlptr, c"use_pass_z") {
        reg(c"Depth", c"Z", ffi::SOCK_FLOAT);
    }
    if b(&vlptr, c"use_pass_mist") {
        reg(c"Mist", c"Z", ffi::SOCK_FLOAT);
    }
    if b(&vlptr, c"use_pass_position") {
        reg(c"Position", c"XYZ", ffi::SOCK_VECTOR);
    }
    if b(&vlptr, c"use_pass_normal") {
        reg(c"Normal", c"XYZ", ffi::SOCK_VECTOR);
    }
    if b(&vlptr, c"use_pass_vector") {
        reg(c"Vector", c"XYZW", ffi::SOCK_VECTOR);
    }
    if b(&vlptr, c"use_pass_uv") {
        reg(c"UV", c"UVA", ffi::SOCK_VECTOR);
    }
    if b(&vlptr, c"use_pass_object_index") {
        reg(c"Object Index", c"X", ffi::SOCK_FLOAT);
    }
    if b(&vlptr, c"use_pass_material_index") {
        reg(c"Material Index", c"X", ffi::SOCK_FLOAT);
    }

    // Light passes.
    if b(&vlptr, c"use_pass_diffuse_direct") {
        reg(c"Diffuse Direct", c"RGB", ffi::SOCK_RGBA);
    }
    if b(&vlptr, c"use_pass_diffuse_indirect") {
        reg(c"Diffuse Indirect", c"RGB", ffi::SOCK_RGBA);
    }
    if b(&vlptr, c"use_pass_diffuse_color") {
        reg(c"Diffuse Color", c"RGB", ffi::SOCK_RGBA);
    }
    if b(&vlptr, c"use_pass_glossy_direct") {
        reg(c"Glossy Direct", c"RGB", ffi::SOCK_RGBA);
    }
    if b(&vlptr, c"use_pass_glossy_indirect") {
        reg(c"Glossy Indirect", c"RGB", ffi::SOCK_RGBA);
    }
    if b(&vlptr, c"use_pass_glossy_color") {
        reg(c"Glossy Color", c"RGB", ffi::SOCK_RGBA);
    }
    if b(&vlptr, c"use_pass_transmission_direct") {
        reg(c"Transmission Direct", c"RGB", ffi::SOCK_RGBA);
    }
    if b(&vlptr, c"use_pass_transmission_indirect") {
        reg(c"Transmission Indirect", c"RGB", ffi::SOCK_RGBA);
    }
    if b(&vlptr, c"use_pass_transmission_color") {
        reg(c"Transmission Color", c"RGB", ffi::SOCK_RGBA);
    }
    if b(&crl, c"use_pass_volume_direct") {
        reg(c"Volume Direct", c"RGB", ffi::SOCK_RGBA);
    }
    if b(&crl, c"use_pass_volume_indirect") {
        reg(c"Volume Indirect", c"RGB", ffi::SOCK_RGBA);
    }
    if b(&crl, c"use_pass_volume_scatter") {
        reg(c"Volume Scatter", c"RGB", ffi::SOCK_RGBA);
    }
    if b(&crl, c"use_pass_volume_transmit") {
        reg(c"Volume Transmit", c"RGB", ffi::SOCK_RGBA);
    }
    if b(&crl, c"use_pass_volume_majorant") {
        reg(c"Volume Majorant", c"Z", ffi::SOCK_FLOAT);
    }
    if b(&vlptr, c"use_pass_emit") {
        reg(c"Emission", c"RGB", ffi::SOCK_RGBA);
    }
    if b(&vlptr, c"use_pass_environment") {
        reg(c"Environment", c"RGB", ffi::SOCK_RGBA);
    }
    if b(&vlptr, c"use_pass_ambient_occlusion") {
        reg(c"Ambient Occlusion", c"RGB", ffi::SOCK_RGBA);
    }
    if b(&crl, c"use_pass_shadow_catcher") {
        reg(c"Shadow Catcher", c"RGB", ffi::SOCK_RGBA);
    }

    // Debug passes.
    if b(&crl, c"pass_debug_sample_count") {
        reg(c"Debug Sample Count", c"X", ffi::SOCK_FLOAT);
    }
    if b(&crl, c"pass_render_time") {
        // Only yield the pass if rendering on CPU (enum 0 == 'CPU')
        if unsafe { ffi::ba_rnaptr_get_enum(&cscene, c"device".as_ptr()) } == 0 {
            reg(c"Render Time", c"X", ffi::SOCK_FLOAT);
        }
    }

    // Cryptomatte passes.
    let raw_depth = unsafe { ffi::ba_rnaptr_get_int(&vlptr, c"pass_cryptomatte_depth".as_ptr()) };
    let crypto_depth = (raw_depth.clamp(0, 16) + 1) / 2;
    let reg_crypto = |prefix: &str| {
        for i in 0..crypto_depth {
            if let Ok(name) = CString::new(format!("{prefix}{i:02}")) {
                reg(&name, c"rgba", ffi::SOCK_RGBA);
            }
        }
    };
    if b(&vlptr, c"use_pass_cryptomatte_object") {
        reg_crypto("CryptoObject");
    }
    if b(&vlptr, c"use_pass_cryptomatte_material") {
        reg_crypto("CryptoMaterial");
    }
    if b(&vlptr, c"use_pass_cryptomatte_asset") {
        reg_crypto("CryptoAsset");
    }

    // Denoising passes.
    if b(&cscene, c"use_denoising") && b(&crl, c"use_denoising") {
        reg(c"Noisy Image", c"RGBA", ffi::SOCK_RGBA);
        if b(&crl, c"use_pass_shadow_catcher") {
            reg(c"Noisy Shadow Catcher", c"RGB", ffi::SOCK_RGBA);
        }
    }
    if b(&crl, c"denoising_store_passes") {
        reg(c"Denoising Albedo", c"RGB", ffi::SOCK_RGBA);
        reg(c"Denoising Specular Albedo", c"RGB", ffi::SOCK_RGBA);
        reg(c"Denoising Normal", c"XYZ", ffi::SOCK_VECTOR);
        reg(c"Denoising Roughness", c"X", ffi::SOCK_FLOAT);
        reg(c"Denoising Depth", c"Z", ffi::SOCK_FLOAT);
        if b(&crl, c"denoising_store_motion_passes")
            && !(b(&srender, c"use_motion_blur") && b(&vlptr, c"use_motion_blur"))
        {
            reg(c"Denoising Backward Motion", c"XYZ", ffi::SOCK_VECTOR);
            reg(c"Denoising Specular Motion", c"XYZ", ffi::SOCK_VECTOR);
        }
    }

    // Custom AOV passes.
    struct PassCtx {
        engine: *mut c_void,
        scene: *mut c_void,
        view_layer: *mut c_void,
    }
    let mut ctx = PassCtx {
        engine,
        scene,
        view_layer,
    };

    extern "C" fn on_aov(item: *const BaRnaPtr, ud: *mut c_void) {
        unsafe {
            if ffi::ba_rnaptr_get_bool(item, c"is_valid".as_ptr()) == 0 {
                return;
            }
            let ctx = &*(ud as *const PassCtx);
            let mut name_buf = [0 as c_char; 256];
            ffi::ba_rnaptr_get_str(item, c"name".as_ptr(), name_buf.as_mut_ptr(), 256);
            // DNA_layer_types.h: AOV_TYPE_VALUE=0, AOV_TYPE_COLOR=1
            let aov_type = ffi::ba_rnaptr_get_enum(item, c"type".as_ptr());
            if aov_type == 0 {
                ffi::ba_engine_register_pass(
                    ctx.engine,
                    ctx.scene,
                    ctx.view_layer,
                    name_buf.as_ptr(),
                    1,
                    c"X".as_ptr(),
                    ffi::SOCK_FLOAT,
                );
            } else {
                ffi::ba_engine_register_pass(
                    ctx.engine,
                    ctx.scene,
                    ctx.view_layer,
                    name_buf.as_ptr(),
                    4,
                    c"RGBA".as_ptr(),
                    ffi::SOCK_RGBA,
                );
            }
        }
    }

    extern "C" fn on_lightgroup(item: *const BaRnaPtr, ud: *mut c_void) {
        unsafe {
            let ctx = &*(ud as *const PassCtx);
            let mut name_buf = [0 as c_char; 256];
            ffi::ba_rnaptr_get_str(item, c"name".as_ptr(), name_buf.as_mut_ptr(), 256);
            let lg = CStr::from_ptr(name_buf.as_ptr()).to_string_lossy();
            if let Ok(full) = CString::new(format!("Combined_{lg}")) {
                ffi::ba_engine_register_pass(
                    ctx.engine,
                    ctx.scene,
                    ctx.view_layer,
                    full.as_ptr(),
                    3,
                    c"RGB".as_ptr(),
                    ffi::SOCK_RGBA,
                );
            }
        }
    }

    unsafe {
        ffi::ba_rnaptr_coll_foreach(
            &vlptr,
            c"aovs".as_ptr(),
            on_aov,
            &mut ctx as *mut PassCtx as *mut c_void,
        );
        ffi::ba_rnaptr_coll_foreach(
            &vlptr,
            c"lightgroups".as_ptr(),
            on_lightgroup,
            &mut ctx as *mut PassCtx as *mut c_void,
        );
    }

    // Path guiding debug passes.
    if (unsafe { ffi::ba_ccl_build_flags() } & ffi::BA_CCL_BUILD_DEBUG) != 0
        && b(&cscene, c"use_guiding")
    {
        reg(c"Guiding Color", c"RGB", ffi::SOCK_RGBA);
        reg(c"Guiding Probability", c"X", ffi::SOCK_FLOAT);
        reg(c"Guiding Average Roughness", c"X", ffi::SOCK_FLOAT);
    }
}
