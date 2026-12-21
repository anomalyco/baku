#![allow(dead_code)]

use std::ffi::{c_char, c_int, c_void};

pub type BaVoidCb = extern "C" fn();
pub type BaVersionUpdateCb = extern "C" fn(bmain: *mut c_void);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaEnumItem {
    pub value: i32,
    pub identifier: *const c_char,
    pub icon: i32,
    pub name: *const c_char,
    pub description: *const c_char,
}

unsafe impl Send for BaEnumItem {}
unsafe impl Sync for BaEnumItem {}

impl BaEnumItem {
    pub const SENTINEL: Self = Self {
        value: 0,
        identifier: std::ptr::null(),
        icon: 0,
        name: std::ptr::null(),
        description: std::ptr::null(),
    };
}

pub type BaEnumItemsFn = extern "C" fn(
    ctx: *mut c_void,
    ptr: *mut c_void,
    prop: *mut c_void,
    r_free: *mut u8,
) -> *const BaEnumItem;

pub type BaPropUpdateFn = extern "C" fn(ctx: *mut c_void, ptr: *mut c_void, prop: *mut c_void);

#[repr(C)]
pub struct BaRenderEngineDesc {
    pub idname: *const c_char,
    pub name: *const c_char,
    pub flag: i32,
    pub update:
        Option<extern "C" fn(engine: *mut c_void, bmain: *mut c_void, depsgraph: *mut c_void)>,
    pub render: Option<extern "C" fn(engine: *mut c_void, depsgraph: *mut c_void)>,
    pub render_frame_finish: Option<extern "C" fn(engine: *mut c_void)>,
    pub draw:
        Option<extern "C" fn(engine: *mut c_void, context: *const c_void, depsgraph: *mut c_void)>,
    pub bake: Option<
        extern "C" fn(
            engine: *mut c_void,
            depsgraph: *mut c_void,
            object: *mut c_void,
            pass_type: i32,
            pass_filter: i32,
            width: i32,
            height: i32,
        ),
    >,
    pub view_update:
        Option<extern "C" fn(engine: *mut c_void, context: *const c_void, depsgraph: *mut c_void)>,
    pub view_draw:
        Option<extern "C" fn(engine: *mut c_void, context: *const c_void, depsgraph: *mut c_void)>,
    pub view_pause: Option<extern "C" fn(engine: *mut c_void, context: *const c_void)>,
    pub view_resume: Option<extern "C" fn(engine: *mut c_void, context: *const c_void)>,
    pub update_script_node:
        Option<extern "C" fn(engine: *mut c_void, ntree: *mut c_void, node: *mut c_void)>,
    pub update_render_passes:
        Option<extern "C" fn(engine: *mut c_void, scene: *mut c_void, view_layer: *mut c_void)>,
    pub update_custom_camera: Option<extern "C" fn(engine: *mut c_void, cam: *mut c_void)>,
    pub free: Option<extern "C" fn(engine: *mut c_void)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaRnaPtr {
    pub owner_id: *mut c_void,
    pub rna_type: *mut c_void,
    pub data: *mut c_void,
}

impl Default for BaRnaPtr {
    fn default() -> Self {
        Self {
            owner_id: std::ptr::null_mut(),
            rna_type: std::ptr::null_mut(),
            data: std::ptr::null_mut(),
        }
    }
}

pub type BaRnaPtrItemCb = extern "C" fn(item: *const BaRnaPtr, ud: *mut c_void);
pub type BaIdPropAovCb = extern "C" fn(name: *const c_char, aov_type: i32, ud: *mut c_void);
pub type BaIdCb = extern "C" fn(id: *mut c_void, ud: *mut c_void);

/// One device of a Cycles backend: id, name and type (the add-on's preferences list them so).
pub type BaCclDeviceCb =
    extern "C" fn(id: *const c_char, name: *const c_char, kind: *const c_char, ud: *mut c_void);

pub const BA_CCL_BUILD_OSL: u32 = 1 << 0;
pub const BA_CCL_BUILD_GUIDING: u32 = 1 << 1;
pub const BA_CCL_BUILD_EMBREE: u32 = 1 << 2;
pub const BA_CCL_BUILD_EMBREE_GPU: u32 = 1 << 3;
pub const BA_CCL_BUILD_OIDN: u32 = 1 << 4;
pub const BA_CCL_BUILD_DLSS: u32 = 1 << 5;
pub const BA_CCL_BUILD_DEBUG: u32 = 1 << 6;

pub const BA_CCL_DEV_CUDA: u32 = 1 << 0;
pub const BA_CCL_DEV_OPTIX: u32 = 1 << 1;
pub const BA_CCL_DEV_HIP: u32 = 1 << 2;
pub const BA_CCL_DEV_METAL: u32 = 1 << 3;
pub const BA_CCL_DEV_ONEAPI: u32 = 1 << 4;
pub const BA_CCL_DEV_HIPRT: u32 = 1 << 5;

/* RenderEngineTypeFlag (RE_engine.h) */
pub const RE_USE_PREVIEW: i32 = 1 << 1;
pub const RE_USE_EEVEE_VIEWPORT: i32 = 1 << 3;
pub const RE_USE_SHADING_NODES_CUSTOM: i32 = 1 << 4;
pub const RE_USE_SPHERICAL_STEREO: i32 = 1 << 5;

/* eNodeSocketDatatype (DNA_node_types.h) */
pub const SOCK_FLOAT: i32 = 0;
pub const SOCK_VECTOR: i32 = 1;
pub const SOCK_RGBA: i32 = 2;

/* RPT_ERROR (DNA_windowmanager_types.h) */
pub const RPT_ERROR: i32 = 1 << 4;

/* Blender ID codes (MAKE_ID2): little-endian two-char codes */
pub const ID_SCE: i32 = ((b'C' as i32) << 8) | (b'S' as i32); // "SC"
pub const ID_LA: i32 = ((b'A' as i32) << 8) | (b'L' as i32); // "LA"
pub const ID_WO: i32 = ((b'O' as i32) << 8) | (b'W' as i32); // "WO"
pub const ID_MA: i32 = ((b'A' as i32) << 8) | (b'M' as i32); // "MA"

unsafe extern "C" {
    pub fn ba_set_startup_hook(fn_: Option<BaVoidCb>);
    pub fn ba_set_exit_hook(fn_: Option<BaVoidCb>);

    pub fn ba_rna_find_struct(identifier: *const c_char) -> *mut c_void;
    pub fn ba_rna_def_struct(
        identifier: *const c_char,
        base_srna: *mut c_void,
        name: *const c_char,
        desc: *const c_char,
    ) -> *mut c_void;
    pub fn ba_rna_def_bool(
        srna: *mut c_void,
        id: *const c_char,
        def: i32,
        name: *const c_char,
        desc: *const c_char,
        subtype: i32,
    ) -> *mut c_void;
    pub fn ba_rna_def_bool_array(
        srna: *mut c_void,
        id: *const c_char,
        len: i32,
        defs: *const u8,
        name: *const c_char,
        desc: *const c_char,
        subtype: i32,
    ) -> *mut c_void;
    pub fn ba_rna_def_int(
        srna: *mut c_void,
        id: *const c_char,
        def: i32,
        hmin: i32,
        hmax: i32,
        smin: i32,
        smax: i32,
        step: i32,
        name: *const c_char,
        desc: *const c_char,
        subtype: i32,
    ) -> *mut c_void;
    pub fn ba_rna_def_int_array(
        srna: *mut c_void,
        id: *const c_char,
        len: i32,
        defs: *const i32,
        hmin: i32,
        hmax: i32,
        smin: i32,
        smax: i32,
        step: i32,
        name: *const c_char,
        desc: *const c_char,
        subtype: i32,
    ) -> *mut c_void;
    pub fn ba_rna_def_float(
        srna: *mut c_void,
        id: *const c_char,
        def: f32,
        hmin: f64,
        hmax: f64,
        smin: f64,
        smax: f64,
        step: f64,
        prec: i32,
        name: *const c_char,
        desc: *const c_char,
        subtype: i32,
    ) -> *mut c_void;
    pub fn ba_rna_def_float_array(
        srna: *mut c_void,
        id: *const c_char,
        len: i32,
        defs: *const f32,
        hmin: f64,
        hmax: f64,
        smin: f64,
        smax: f64,
        step: f64,
        prec: i32,
        name: *const c_char,
        desc: *const c_char,
        subtype: i32,
    ) -> *mut c_void;
    pub fn ba_rna_def_string(
        srna: *mut c_void,
        id: *const c_char,
        def: *const c_char,
        maxlen: i32,
        name: *const c_char,
        desc: *const c_char,
        subtype: i32,
    ) -> *mut c_void;
    pub fn ba_rna_def_enum(
        srna: *mut c_void,
        id: *const c_char,
        items: *const BaEnumItem,
        def: i32,
        name: *const c_char,
        desc: *const c_char,
        is_flag: i32,
    ) -> *mut c_void;
    pub fn ba_rna_def_enum_dynamic(
        srna: *mut c_void,
        id: *const c_char,
        def: i32,
        items_fn: Option<BaEnumItemsFn>,
        name: *const c_char,
        desc: *const c_char,
        is_flag: i32,
    ) -> *mut c_void;
    pub fn ba_rna_def_pointer(
        srna: *mut c_void,
        id: *const c_char,
        ptype_srna: *mut c_void,
        name: *const c_char,
        desc: *const c_char,
    ) -> *mut c_void;
    pub fn ba_rna_def_pointer_poll_camera(prop: *mut c_void);
    pub fn ba_rna_def_collection(
        srna: *mut c_void,
        id: *const c_char,
        ptype_srna: *mut c_void,
        name: *const c_char,
        desc: *const c_char,
    ) -> *mut c_void;
    pub fn ba_rna_prop_set_flags(
        prop: *mut c_void,
        add_flags: u32,
        clear_flags: u32,
        add_override: u32,
        clear_override: u32,
    );
    pub fn ba_rna_prop_set_translation_context(prop: *mut c_void, ctx: *const c_char);
    pub fn ba_rna_prop_set_update(prop: *mut c_void, fn_: Option<BaPropUpdateFn>);
    pub fn ba_rna_prop_finalize(srna: *mut c_void, prop: *mut c_void);
    pub fn ba_rna_def_struct_name_prop(srna: *mut c_void, prop: *mut c_void);

    pub fn ba_addon_register_prefs(idname: *const c_char, struct_id: *const c_char) -> *mut c_void;
    pub fn ba_engine_register(desc: *const BaRenderEngineDesc) -> *mut c_void;
    pub fn ba_engine_register_pass(
        engine: *mut c_void,
        scene: *mut c_void,
        view_layer: *mut c_void,
        name: *const c_char,
        channels: i32,
        chanid: *const c_char,
        socket_type: i32,
    );
    pub fn ba_engine_is_preview(engine: *mut c_void) -> i32;
    pub fn ba_engine_report(engine: *mut c_void, rtype: i32, msg: *const c_char);

    pub fn ba_userpref_ptr() -> *mut c_void;
    pub fn ba_userpref_cycles_debug() -> i32;
    pub fn ba_is_background() -> i32;
    pub fn ba_resource_paths(
        out_cycles_dir: *mut c_char,
        cycles_len: i32,
        out_user_dir: *mut c_char,
        user_len: i32,
    );
    pub fn ba_bake_pass_type_name(pass_type: i32) -> *const c_char;
    pub fn ba_depsgraph_scene(depsgraph: *mut c_void) -> *mut c_void;
    pub fn ba_ctx_update_render_passes(ctx: *mut c_void);
    pub fn ba_ctx_update_render_engine(ctx: *mut c_void);
    pub fn ba_ctx_update_world(ctx: *mut c_void);
    pub fn ba_callback_add_version_update(fn_: Option<BaVersionUpdateCb>);

    pub fn ba_rnaptr_id(id: *mut c_void, out: *mut BaRnaPtr);
    pub fn ba_rnaptr_discrete(srna: *mut c_void, data: *mut c_void, out: *mut BaRnaPtr);
    pub fn ba_rnaptr_get_ptr(ptr: *const BaRnaPtr, prop: *const c_char, out: *mut BaRnaPtr) -> i32;
    pub fn ba_rnaptr_get_bool(ptr: *const BaRnaPtr, prop: *const c_char) -> i32;
    pub fn ba_rnaptr_set_bool(ptr: *mut BaRnaPtr, prop: *const c_char, v: i32);
    pub fn ba_rnaptr_get_int(ptr: *const BaRnaPtr, prop: *const c_char) -> i32;
    pub fn ba_rnaptr_set_int(ptr: *mut BaRnaPtr, prop: *const c_char, v: i32);
    pub fn ba_rnaptr_get_float(ptr: *const BaRnaPtr, prop: *const c_char) -> f32;
    pub fn ba_rnaptr_set_float(ptr: *mut BaRnaPtr, prop: *const c_char, v: f32);
    pub fn ba_rnaptr_get_enum(ptr: *const BaRnaPtr, prop: *const c_char) -> i32;
    pub fn ba_rnaptr_set_enum(ptr: *mut BaRnaPtr, prop: *const c_char, v: i32);
    pub fn ba_rnaptr_get_str(
        ptr: *const BaRnaPtr,
        prop: *const c_char,
        buf: *mut c_char,
        len: i32,
    ) -> i32;
    pub fn ba_rnaptr_set_str(ptr: *mut BaRnaPtr, prop: *const c_char, val: *const c_char);
    pub fn ba_rnaptr_is_set(ptr: *const BaRnaPtr, prop: *const c_char) -> i32;
    pub fn ba_rnaptr_idprop_int(
        ptr: *const BaRnaPtr,
        name: *const c_char,
        fallback: i32,
        out_found: *mut i32,
    ) -> i32;
    pub fn ba_rnaptr_idprop_set_int(ptr: *mut BaRnaPtr, name: *const c_char, val: i32);
    pub fn ba_rnaptr_idprop_float(
        ptr: *const BaRnaPtr,
        name: *const c_char,
        fallback: f32,
        out_found: *mut i32,
    ) -> f32;
    pub fn ba_rnaptr_coll_foreach(
        ptr: *const BaRnaPtr,
        prop: *const c_char,
        cb: BaRnaPtrItemCb,
        ud: *mut c_void,
    );
    pub fn ba_rnaptr_coll_add(
        ptr: *mut BaRnaPtr,
        prop: *const c_char,
        out_item: *mut BaRnaPtr,
    ) -> i32;
    pub fn ba_rnaptr_idprop_aovs_foreach(
        ptr: *const BaRnaPtr,
        name: *const c_char,
        cb: BaIdPropAovCb,
        ud: *mut c_void,
    );
    pub fn ba_main_info(
        bmain: *mut c_void,
        out_is_saved: *mut i32,
        out_ver: *mut i32,
        out_subver: *mut i32,
    );
    pub fn ba_userpref_version(out_ver: *mut i32, out_subver: *mut i32);
    pub fn ba_id_version(
        bmain: *mut c_void,
        id: *mut c_void,
        out_ver: *mut i32,
        out_subver: *mut i32,
    );
    pub fn ba_main_foreach_id(bmain: *mut c_void, id_code: i32, cb: BaIdCb, ud: *mut c_void);

    pub fn ba_ccl_init(path: *const c_char, user_path: *const c_char, headless: c_int);
    pub fn ba_ccl_exit();
    pub fn ba_ccl_session_create_offline(
        engine: *mut c_void,
        userpref: *mut c_void,
        bmain: *mut c_void,
        preview_osl: c_int,
    ) -> *mut c_void;
    pub fn ba_ccl_session_create_viewport(
        engine: *mut c_void,
        userpref: *mut c_void,
        bmain: *mut c_void,
        screen: *mut c_void,
        v3d: *mut c_void,
        region: *mut c_void,
    ) -> *mut c_void;
    pub fn ba_ccl_session_free(session: *mut c_void);
    pub fn ba_ccl_session_reset(session: *mut c_void, bmain: *mut c_void, depsgraph: *mut c_void);
    pub fn ba_ccl_session_render(session: *mut c_void, depsgraph: *mut c_void);
    pub fn ba_ccl_session_render_frame_finish(session: *mut c_void);
    pub fn ba_ccl_session_bake(
        session: *mut c_void,
        depsgraph: *mut c_void,
        object: *mut c_void,
        pass_type: *const c_char,
        pass_filter: c_int,
        width: c_int,
        height: c_int,
    );
    pub fn ba_ccl_session_sync(session: *mut c_void, depsgraph: *mut c_void);
    pub fn ba_ccl_session_draw(session: *mut c_void, screen: *mut c_void, space_image: *mut c_void);
    pub fn ba_ccl_session_view_draw(session: *mut c_void);
    pub fn ba_ccl_session_view_pause(session: *mut c_void, pause: c_int);
    pub fn ba_ccl_debug_flags_sync(scene: *mut c_void);
    pub fn ba_ccl_debug_flags_reset();
    pub fn ba_ccl_device_types_mask() -> u32;
    pub fn ba_ccl_has_device_type(type_name: *const c_char) -> c_int;
    pub fn ba_ccl_build_flags() -> u32;
    /// The failure the last `ba_ccl_*` call on this thread left behind, nullptr when it succeeded:
    /// the only error channel the void entry points (session render/reset/bake) have.
    pub fn ba_ccl_last_error() -> *const c_char;
    pub fn ba_ccl_clear_last_error();
    pub fn ba_ccl_osl_compile(inputfile: *const c_char, outputfile: *const c_char) -> c_int;
    /// Compile a `ShaderNodeScript`'s OSL script and synchronize its sockets. 0 on success, else
    /// 1 with *out_err set (freed with ba_free_string). `bmain` may be null (the bridge uses the
    /// global main database then).
    pub fn ba_ccl_osl_update_node(
        bmain: *mut c_void,
        ntree: *mut c_void,
        node: *mut c_void,
        out_err: *mut *mut c_char,
    ) -> c_int;
    /// Compile a custom (OSL) camera's script, store its bytecode and refresh its parameters.
    pub fn ba_ccl_osl_update_custom_camera(
        bmain: *mut c_void,
        cam: *mut c_void,
        out_err: *mut *mut c_char,
    ) -> c_int;
    /// Denoise one rendered image (frame_end < frame_start) or a frame range of a sequence.
    /// radius/strength/feature_strength/relative_pca must be neutral: this build's denoisers take
    /// no such tuning, and the call fails explicitly otherwise.
    pub fn ba_ccl_denoise(
        bmain: *mut c_void,
        input_filepath: *const c_char,
        output_filepath: *const c_char,
        frame_start: i32,
        frame_end: i32,
        radius: i32,
        strength: f32,
        feature_strength: f32,
        relative_pca: i32,
        out_err: *mut *mut c_char,
    ) -> c_int;
    /// Merge multi-layer OpenEXR renders of different sample ranges into one image.
    pub fn ba_ccl_merge(
        input_filepaths: *const *const c_char,
        input_count: i32,
        output_filepath: *const c_char,
        out_err: *mut *mut c_char,
    ) -> c_int;
    /// Enumerate one backend's devices (CPU included), as the add-on's device list has them.
    pub fn ba_ccl_foreach_device(device_type: *const c_char, cb: BaCclDeviceCb, ud: *mut c_void);
    pub fn ba_ccl_enable_print_stats();
    pub fn ba_ccl_set_device_override(override_str: *const c_char) -> c_int;
}
