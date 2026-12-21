//! Cycles `RenderEngine` registration, per-engine `BlenderSession` lifetime management,
//! render/bake/preview callbacks, and render-pass registration.
//!
//! Every callback installed here is reached from Blender's C++ as an `extern "C"` function: a
//! Rust panic must never unwind out of it (that is undefined behaviour, an abort in practice), so
//! each body runs inside `catch_unwind` and a panic becomes a logged, reported error.
//!
//! An engine's session lives in a per-engine lease (`Arc<Mutex<Option<Arc<SessionHandle>>>>`)
//! that the process map hands out: the map lock is released immediately, the cloned lease pins the
//! session for the whole callback, and `free` takes the session out of the lease, so the Cycles
//! session is destroyed exactly once, when the last callback using it returns.

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex, OnceLock};

use super::ffi::{self, BaRenderEngineDesc, BaRnaPtr};
/// Run a callback body, turning a Rust panic into a logged error instead of an unwind into
/// Blender's C++ (undefined behaviour, an abort in practice).
fn guarded<T: Default>(what: &str, body: impl FnOnce() -> T) -> T {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)) {
        Ok(value) => value,
        Err(payload) => {
            let detail = payload
                .downcast_ref::<&str>()
                .map(|text| (*text).to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic".to_string());
            eprintln!("ba: Cycles {what} panicked: {detail}");
            T::default()
        }
    }
}

/// One `ccl::BlenderSession`, owned by the engine that created it. Dropping it frees the
/// Cycles session, so it has to outlive every callback that uses the raw pointer.
struct SessionHandle {
    raw: *mut c_void,
}

// SAFETY: the raw pointer is only used by Cycles' own C entry points, which Blender calls on its
// main thread. The handle is shared to keep it alive, never to move the session between threads.
unsafe impl Send for SessionHandle {}
unsafe impl Sync for SessionHandle {}

impl SessionHandle {
    fn raw(&self) -> *mut c_void {
        self.raw
    }
}

impl Drop for SessionHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ffi::ba_ccl_session_free(self.raw) };
        }
    }
}

/// The session slot of one engine. Held by the process map and cloned per callback.
type Lease = Arc<Mutex<Option<Arc<SessionHandle>>>>;

static SESSIONS: OnceLock<Mutex<HashMap<usize, Lease>>> = OnceLock::new();

fn sessions() -> &'static Mutex<HashMap<usize, Lease>> {
    SESSIONS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The lease of `engine`, created on first use. The map lock is held for this lookup only.
fn lease_of(engine: *mut c_void) -> Lease {
    let mut guard = sessions().lock().unwrap_or_else(|p| p.into_inner());
    guard
        .entry(engine as usize)
        .or_insert_with(|| Arc::new(Mutex::new(None)))
        .clone()
}

/// The session pinned by `lease`, or `None` while the engine has none yet.
fn session_of(lease: &Lease) -> Option<Arc<SessionHandle>> {
    lease.lock().unwrap_or_else(|p| p.into_inner()).clone()
}

/// The session of `lease`, created by `create` when there is none. Returns the pinned
/// handle; a null session from `create` is a failure and leaves the slot empty.
fn session_or_create(
    lease: &Lease,
    create: impl FnOnce() -> *mut c_void,
) -> Option<Arc<SessionHandle>> {
    let mut guard = lease.lock().unwrap_or_else(|p| p.into_inner());
    if guard.is_none() {
        let raw = create();
        if raw.is_null() {
            return None;
        }
        *guard = Some(Arc::new(SessionHandle { raw }));
    }
    guard.clone()
}

/// Remove the lease of `engine` and take its session, if any: the caller then holds the one
/// reference that destroys the Cycles session once no other callback holds it.
fn take_session(engine: *mut c_void) -> Option<Arc<SessionHandle>> {
    let lease = {
        let mut guard = sessions().lock().unwrap_or_else(|p| p.into_inner());
        guard.remove(&(engine as usize))
    };
    let lease = lease?;
    lease.lock().unwrap_or_else(|p| p.into_inner()).take()
}

/// Destroy every session still alive (engine exit).
pub(super) fn free_all_sessions() {
    let drained: Vec<Lease> = {
        let mut guard = sessions().lock().unwrap_or_else(|p| p.into_inner());
        guard.drain().map(|(_, lease)| lease).collect()
    };
    for lease in drained {
        let taken = lease.lock().unwrap_or_else(|p| p.into_inner()).take();
        drop(taken);
    }
}

/// Run one engine callback body, turning a Rust panic into a logged engine report instead of an
/// unwind into Blender's C++.
fn guard(what: &str, engine: *mut c_void, body: impl FnOnce()) {
    let Err(payload) = catch_unwind(AssertUnwindSafe(body)) else {
        return;
    };
    let detail = payload
        .downcast_ref::<&str>()
        .map(|text| (*text).to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".to_string());
    let message = format!("Cycles {what} panicked: {detail}");
    eprintln!("ba: {message}");
    report(engine, &message);
}

/// Report an error to the render engine that is running (a no-op without one).
fn report(engine: *mut c_void, message: &str) {
    if engine.is_null() {
        return;
    }
    if let Ok(text) = CString::new(message) {
        unsafe { ffi::ba_engine_report(engine, ffi::RPT_ERROR, text.as_ptr()) };
    }
}

/// Report the failure a void `ba_ccl_*` call left behind, if any: a session render, reset or bake
/// that threw has no return value to carry it, so the bridge leaves the message on the thread
/// (`ba_ccl_last_error`) and this reports it to the engine instead of losing it. Called right after
/// the call, on the same thread.
fn report_ccl_failure(engine: *mut c_void, what: &str) {
    let message = unsafe { ffi::ba_ccl_last_error() };
    if message.is_null() {
        return;
    }
    let detail = unsafe { CStr::from_ptr(message) }
        .to_string_lossy()
        .into_owned();
    report(engine, &format!("Cycles {what} failed: {detail}"));
}

/// Take the error message of a `ba_ccl_*` call (`char **out_err`, freed with
/// `ba_free_string`).
unsafe fn take_ccl_error(err: *mut c_char) -> Option<String> {
    if err.is_null() {
        return None;
    }
    let message = unsafe { CStr::from_ptr(err) }
        .to_string_lossy()
        .into_owned();
    unsafe { crate::ba_free_string(err) };
    Some(message)
}

pub(super) fn register() {
    let desc = BaRenderEngineDesc {
        idname: c"CYCLES".as_ptr(),
        name: c"Cycles".as_ptr(),
        flag: ffi::RE_USE_SHADING_NODES_CUSTOM
            | ffi::RE_USE_EEVEE_VIEWPORT
            | ffi::RE_USE_PREVIEW
            | ffi::RE_USE_SPHERICAL_STEREO,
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

/// Read the evaluated scene's device and the enabled preferences, not the OS,
/// graphics API or the device originally requested by the submitting host.
fn active_backend(cycles: &BaRnaPtr) -> &'static str {
    use super::version_update::{collect_entry, compute_device_type_identifier, find_cycles_prefs};

    if unsafe { ffi::ba_rnaptr_get_enum(cycles, c"device".as_ptr()) } == 0 {
        return "CPU";
    }
    let Some(prefs) = find_cycles_prefs() else {
        return "CPU";
    };
    let kind = unsafe { ffi::ba_rnaptr_get_enum(&prefs, c"compute_device_type".as_ptr()) };
    let Some(backend) = compute_device_type_identifier(kind) else {
        return "CPU";
    };
    let mut devices = Vec::<BaRnaPtr>::new();
    unsafe {
        ffi::ba_rnaptr_coll_foreach(
            &prefs,
            c"devices".as_ptr(),
            collect_entry,
            std::ptr::from_mut(&mut devices).cast(),
        );
    }
    if devices.iter().any(|entry| unsafe {
        ffi::ba_rnaptr_get_enum(entry, c"type".as_ptr()) == kind
            && ffi::ba_rnaptr_get_bool(entry, c"use".as_ptr()) != 0
    }) {
        backend
    } else {
        "CPU"
    }
}

static DENOISER_CHANGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Process-local count for render receipts, including callbacks on Blender threads.
pub fn cycles_denoiser_changes() -> u64 {
    DENOISER_CHANGES.load(std::sync::atomic::Ordering::Relaxed)
}

// Raw RNA values matter: the dynamic enum omits OPTIX on a Metal host.
const OPTIX_DENOISER: i32 = 2;
const OIDN_DENOISER: i32 = 4;

fn needs_oidn(enabled: bool, denoiser: i32, backend: impl FnOnce() -> &'static str) -> bool {
    enabled && denoiser == OPTIX_DENOISER && backend() != "OPTIX"
}

/// Only the depsgraph's evaluated copy is consumed by Cycles. Leave the original
/// scene (including the bytes used for farm export and future saves) untouched.
fn adapt_denoiser(scene: *mut c_void) {
    if scene.is_null() {
        return;
    }
    let mut ptr = BaRnaPtr::default();
    let mut cycles = BaRnaPtr::default();
    unsafe {
        ffi::ba_rnaptr_id(scene, &mut ptr);
        if ffi::ba_rnaptr_get_ptr(&ptr, c"cycles".as_ptr(), &mut cycles) == 0 {
            return;
        }
        let enabled = ffi::ba_rnaptr_get_bool(&cycles, c"use_denoising".as_ptr()) != 0;
        let denoiser = ffi::ba_rnaptr_get_enum(&cycles, c"denoiser".as_ptr());
        if needs_oidn(enabled, denoiser, || active_backend(&cycles)) {
            ffi::ba_rnaptr_set_enum(&mut cycles, c"denoiser".as_ptr(), OIDN_DENOISER);
            DENOISER_CHANGES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

#[test]
fn only_enabled_optix_on_an_incompatible_backend_changes() {
    for backend in ["CPU", "METAL", "HIP", "ONEAPI", "CUDA", "OPTIX"] {
        assert_eq!(needs_oidn(true, 2, || backend), backend != "OPTIX");
        assert!(!needs_oidn(false, 2, || backend));
        for other in [0, 4, 8] {
            assert!(!needs_oidn(true, other, || backend));
        }
    }
}

extern "C" fn engine_update(engine: *mut c_void, bmain: *mut c_void, depsgraph: *mut c_void) {
    guard("update", engine, || {
        let scene = unsafe { ffi::ba_depsgraph_scene(depsgraph) };
        adapt_denoiser(scene);
        let lease = lease_of(engine);
        let session = session_or_create(&lease, || {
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
            unsafe {
                ffi::ba_ccl_session_create_offline(
                    engine,
                    ffi::ba_userpref_ptr(),
                    bmain,
                    preview_osl,
                )
            }
        });
        let Some(session) = session else {
            report(engine, "Cycles could not create a render session");
            return;
        };

        unsafe {
            if ffi::ba_userpref_cycles_debug() != 0 {
                ffi::ba_ccl_debug_flags_sync(scene);
            } else {
                ffi::ba_ccl_debug_flags_reset();
            }
            ffi::ba_ccl_session_reset(session.raw(), bmain, depsgraph);
        }
        report_ccl_failure(engine, "session reset");
    });
}

extern "C" fn engine_render(engine: *mut c_void, depsgraph: *mut c_void) {
    guard("render", engine, || {
        if let Some(session) = session_of(&lease_of(engine)) {
            unsafe { ffi::ba_ccl_session_render(session.raw(), depsgraph) };
            report_ccl_failure(engine, "session render");
        }
    });
}

extern "C" fn engine_render_frame_finish(engine: *mut c_void) {
    guard("render_frame_finish", engine, || {
        if let Some(session) = session_of(&lease_of(engine)) {
            unsafe { ffi::ba_ccl_session_render_frame_finish(session.raw()) };
        }
    });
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
    guard("bake", engine, || {
        if let Some(session) = session_of(&lease_of(engine)) {
            unsafe {
                let pass_name = ffi::ba_bake_pass_type_name(pass_type);
                ffi::ba_ccl_session_bake(
                    session.raw(),
                    depsgraph,
                    object,
                    pass_name,
                    pass_filter,
                    width,
                    height,
                );
            }
            report_ccl_failure(engine, "session bake");
        }
    });
}

extern "C" fn engine_view_pause(engine: *mut c_void, _context: *const c_void) {
    guard("view_pause", engine, || {
        if let Some(session) = session_of(&lease_of(engine)) {
            unsafe { ffi::ba_ccl_session_view_pause(session.raw(), 1) };
        }
    });
}

extern "C" fn engine_view_resume(engine: *mut c_void, _context: *const c_void) {
    guard("view_resume", engine, || {
        if let Some(session) = session_of(&lease_of(engine)) {
            unsafe { ffi::ba_ccl_session_view_pause(session.raw(), 0) };
        }
    });
}

extern "C" fn engine_free(engine: *mut c_void) {
    guard("free", engine, || {
        /* Taking the lease out of the map and dropping the last handle frees the Cycles session
         * exactly once, after any callback still holding it has returned. */
        drop(take_session(engine));
    });
}

/// `ShaderNodeScript` update: compile the node's OSL script and synchronize its sockets, the
/// job the add-on's `osl.update_script_node` does (`node_edit.cc` calls it through this
/// callback). Errors go to the engine's report list so the render still happens and the user can
/// see why the node was not updated.
extern "C" fn engine_update_script_node(
    engine: *mut c_void,
    ntree: *mut c_void,
    node: *mut c_void,
) {
    guard("update_script_node", engine, || {
        if unsafe { ffi::ba_ccl_build_flags() } & ffi::BA_CCL_BUILD_OSL == 0 {
            report(engine, "OSL support disabled in this build");
            return;
        }
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc =
            unsafe { ffi::ba_ccl_osl_update_node(std::ptr::null_mut(), ntree, node, &mut err) };
        let message = unsafe { take_ccl_error(err) };
        if rc != 0 {
            report(
                engine,
                &message.unwrap_or_else(|| "OSL script node update failed".to_string()),
            );
        }
    });
}

/// Custom (OSL) camera update: compile the camera's script, store its bytecode and refresh the
/// `cycles_custom` parameters, as `osl.update_custom_camera_shader` does.
extern "C" fn engine_update_custom_camera(engine: *mut c_void, cam: *mut c_void) {
    guard("update_custom_camera", engine, || {
        if unsafe { ffi::ba_ccl_build_flags() } & ffi::BA_CCL_BUILD_OSL == 0 {
            report(engine, "OSL support disabled in this build");
            return;
        }
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc =
            unsafe { ffi::ba_ccl_osl_update_custom_camera(std::ptr::null_mut(), cam, &mut err) };
        let message = unsafe { take_ccl_error(err) };
        if rc != 0 {
            report(
                engine,
                &message.unwrap_or_else(|| "custom camera update failed".to_string()),
            );
        }
    });
}

extern "C" fn engine_update_render_passes(
    engine: *mut c_void,
    scene: *mut c_void,
    view_layer: *mut c_void,
) {
    guard("update_render_passes", engine, || {
        register_render_passes(engine, scene, view_layer);
    });
}

/// The pass list of `engine.py:list_render_passes`, run inside the callback's panic guard.
fn register_render_passes(engine: *mut c_void, scene: *mut c_void, view_layer: *mut c_void) {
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
        guarded("render pass aov", || unsafe {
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
        });
    }

    extern "C" fn on_lightgroup(item: *const BaRnaPtr, ud: *mut c_void) {
        guarded("render pass light group", || unsafe {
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
        });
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
