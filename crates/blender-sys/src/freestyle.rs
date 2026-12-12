//! Raw FFI declarations for `ba_shim_freestyle.h` (stateless C ABI adapter over Blender's C++
//! Freestyle core, zero Python).

#![allow(non_camel_case_types)]

use libc::{c_char, c_double, c_float, c_void};

pub type BaFrsEditorFn = Option<
    unsafe extern "C" fn(
        scene: *const c_void,
        view_layer_name: *const c_char,
        lineset_name: *const c_char,
    ) -> i32,
>;

pub type BaFrsScriptFn = Option<
    unsafe extern "C" fn(
        scene: *const c_void,
        view_layer_name: *const c_char,
        name: *const c_char,
        source_utf8: *const c_char,
        filepath: *const c_char,
    ) -> i32,
>;

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct BaFrsLineSetPod {
    pub flags: i32,
    pub selection: i32,
    pub qi: i32,
    pub qi_start: i32,
    pub qi_end: i32,
    pub edge_types: i32,
    pub exclude_edge_types: i32,
    pub has_collection: i32,
    pub has_linestyle: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BaFrsLineStylePod {
    pub r: c_float,
    pub g: c_float,
    pub b: c_float,
    pub alpha: c_float,
    pub thickness: c_float,
    pub thickness_position: i32,
    pub thickness_ratio: c_float,
    pub flag: i32,
    pub caps: i32,
    pub chaining: i32,
    pub rounds: u32,
    pub split_length: c_float,
    pub min_angle: c_float,
    pub max_angle: c_float,
    pub min_length: c_float,
    pub max_length: c_float,
    pub chain_count: u32,
    pub split_dash: [u16; 3],
    pub split_gap: [u16; 3],
    pub dash: [u16; 3],
    pub gap: [u16; 3],
    pub sort_key: i32,
    pub integration_type: i32,
    pub texstep: c_float,
    pub use_nodes: i32,
    pub nodetree: *const c_void,
    pub camera_is_persp: i32,
    pub camera_inv_world: [c_float; 16],
}

impl Default for BaFrsLineStylePod {
    fn default() -> Self {
        Self {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            alpha: 1.0,
            thickness: 3.0,
            thickness_position: 1,
            thickness_ratio: 0.5,
            flag: 0,
            caps: 1,
            chaining: 1,
            rounds: 3,
            split_length: 100.0,
            min_angle: 0.0,
            max_angle: 0.0,
            min_length: 0.0,
            max_length: 10000.0,
            chain_count: 10,
            split_dash: [0; 3],
            split_gap: [0; 3],
            dash: [0; 3],
            gap: [0; 3],
            sort_key: 1,
            integration_type: 1,
            texstep: 1.0,
            use_nodes: 0,
            nodetree: std::ptr::null(),
            camera_is_persp: 1,
            camera_inv_world: [0.0; 16],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BaFrsModifierPod {
    pub kind: i32,
    pub mod_type: i32,
    pub blend: i32,
    pub flags: i32,
    pub influence: c_float,
    pub f: [c_float; 8],
    pub i: [i32; 6],
    pub has_target: i32,
    pub target_cam_loc: [c_float; 3],
    pub color_ramp: *const c_void,
    pub curve: *mut c_void,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct BaFrsMaterialPod {
    pub line: [c_float; 4],
    pub diffuse: [c_float; 4],
    pub specular: [c_float; 4],
    pub shininess: c_float,
    pub priority: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BaFrsFEdgePod {
    pub is_smooth: i32,
    pub nature: u32,
    pub normal_left: [c_double; 3],
    pub normal_right: [c_double; 3],
    pub face_mark_left: i32,
    pub face_mark_right: i32,
    pub mat_idx_left: u32,
    pub mat_idx_right: u32,
    pub pt_a_2d: [c_double; 2],
    pub pt_b_2d: [c_double; 2],
    pub next_fedge: *mut c_void,
    pub viewedge: *mut c_void,
}

impl Default for BaFrsFEdgePod {
    fn default() -> Self {
        Self {
            is_smooth: 0,
            nature: 0,
            normal_left: [0.0; 3],
            normal_right: [0.0; 3],
            face_mark_left: 0,
            face_mark_right: 0,
            mat_idx_left: 0,
            mat_idx_right: 0,
            pt_a_2d: [0.0; 2],
            pt_b_2d: [0.0; 2],
            next_fedge: std::ptr::null_mut(),
            viewedge: std::ptr::null_mut(),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BaFrsViewEdgePod {
    pub id_first: u32,
    pub id_second: u32,
    pub nature: u32,
    pub time_stamp: u32,
    pub chaining_time_stamp: u32,
    pub qi: i32,
    pub length_2d: c_double,
    pub first_fedge: *mut c_void,
    pub last_fedge: *mut c_void,
    pub first_vv: *mut c_void,
    pub last_vv: *mut c_void,
    pub shape_name: *const c_char,
    pub shape_lib_path: *const c_char,
}

impl Default for BaFrsViewEdgePod {
    fn default() -> Self {
        Self {
            id_first: 0,
            id_second: 0,
            nature: 0,
            time_stamp: 0,
            chaining_time_stamp: 0,
            qi: 0,
            length_2d: 0.0,
            first_fedge: std::ptr::null_mut(),
            last_fedge: std::ptr::null_mut(),
            first_vv: std::ptr::null_mut(),
            last_vv: std::ptr::null_mut(),
            shape_name: std::ptr::null(),
            shape_lib_path: std::ptr::null(),
        }
    }
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct BaFrsI0DState {
    pub is_begin: i32,
    pub is_end: i32,
    pub at_last: i32,
    pub t: c_float,
    pub u: c_float,
    pub nature: u32,
    pub pt2d: [c_double; 2],
    pub pt3d: [c_double; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BaFrsStrokeVertPod {
    pub pt2d: [c_double; 2],
    pub pt3d: [c_double; 3],
    pub u: c_float,
    pub curv_abscissa: c_float,
    pub stroke_len: c_float,
    pub t2d: c_float,
    pub nature: u32,
    pub color: [c_float; 3],
    pub alpha: c_float,
    pub thickness: [c_float; 2],
    pub visible: i32,
    pub has_kr: i32,
    pub kr: c_double,
    pub fedge: *mut c_void,
}

impl Default for BaFrsStrokeVertPod {
    fn default() -> Self {
        Self {
            pt2d: [0.0; 2],
            pt3d: [0.0; 3],
            u: 0.0,
            curv_abscissa: 0.0,
            stroke_len: 0.0,
            t2d: 0.0,
            nature: 0,
            color: [0.0; 3],
            alpha: 1.0,
            thickness: [0.0; 2],
            visible: 1,
            has_kr: 0,
            kr: 0.0,
            fedge: std::ptr::null_mut(),
        }
    }
}

unsafe extern "C" {
    pub fn ba_freestyle_register_hooks(editor_fn: BaFrsEditorFn, script_fn: BaFrsScriptFn);
    pub fn ba_freestyle_last_stroke_count() -> i32;
    pub fn ba_freestyle_debug_enabled() -> i32;

    pub fn ba_frs_read_lineset(
        scene: *const c_void,
        vl_name: *const c_char,
        ls_name: *const c_char,
        out_ls: *mut BaFrsLineSetPod,
        out_style: *mut BaFrsLineStylePod,
    ) -> i32;
    pub fn ba_frs_lineset_collection_names(
        scene: *const c_void,
        vl_name: *const c_char,
        ls_name: *const c_char,
        cb: unsafe extern "C" fn(*const c_char, *mut c_void),
        ctx: *mut c_void,
    );
    pub fn ba_frs_linestyle_modifiers(
        scene: *const c_void,
        vl_name: *const c_char,
        ls_name: *const c_char,
        kind: i32,
        cb: unsafe extern "C" fn(*const BaFrsModifierPod, *mut c_void),
        ctx: *mut c_void,
    );
    pub fn ba_frs_colorband_eval(
        color_ramp: *const c_void,
        t: c_float,
        out_rgba: *mut c_float,
    ) -> i32;
    pub fn ba_frs_ramp_blend(
        blend_type: i32,
        col1: *mut c_float,
        fac: c_float,
        col2: *const c_float,
    );
    pub fn ba_frs_curvemapping_eval(curve: *mut c_void, curve_idx: i32, t: c_float) -> c_float;

    pub fn ba_frs_up0d_cb(
        fn_ptr: unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32,
        ctx: *mut c_void,
    ) -> *mut c_void;
    pub fn ba_frs_up0d_free(p: *mut c_void);

    pub fn ba_frs_up1d_cb(
        fn_ptr: unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32,
        ctx: *mut c_void,
    ) -> *mut c_void;
    pub fn ba_frs_up1d_native(kind: i32, arg_i: i32, args_d: *const c_double) -> *mut c_void;
    pub fn ba_frs_up1d_eval(p: *mut c_void, i1d: *mut c_void) -> i32;
    pub fn ba_frs_up1d_free(p: *mut c_void);

    pub fn ba_frs_bp1d_cb(
        fn_ptr: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) -> i32,
        ctx: *mut c_void,
    ) -> *mut c_void;
    pub fn ba_frs_bp1d_native(kind: i32) -> *mut c_void;
    pub fn ba_frs_bp1d_eval(p: *mut c_void, a: *mut c_void, b: *mut c_void) -> i32;
    pub fn ba_frs_bp1d_free(p: *mut c_void);

    pub fn ba_frs_uf0d_cb(
        fn_ptr: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_double) -> i32,
        ctx: *mut c_void,
    ) -> *mut c_void;
    pub fn ba_frs_uf0d_free(p: *mut c_void);

    pub fn ba_frs_chain_it_cb(
        stay_sel: i32,
        stay_unvis: i32,
        init_fn: Option<unsafe extern "C" fn(*mut c_void) -> i32>,
        traverse_fn: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) -> *mut c_void,
        ctx: *mut c_void,
    ) -> *mut c_void;
    pub fn ba_frs_chain_it_silhouette(stay_sel: i32) -> *mut c_void;
    pub fn ba_frs_chain_it_predicate(
        up1d: *mut c_void,
        bp1d: *mut c_void,
        stay_sel: i32,
        stay_unvis: i32,
    ) -> *mut c_void;
    pub fn ba_frs_chain_it_free(p: *mut c_void);
    pub fn ba_frs_chain_it_current_edge(c_it: *mut c_void) -> *mut c_void;
    pub fn ba_frs_chain_it_next_vertex(c_it: *mut c_void) -> *mut c_void;

    pub fn ba_frs_shader_cb(
        shade_fn: unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32,
        ctx: *mut c_void,
    ) -> *mut c_void;
    pub fn ba_frs_shader_native(
        kind: i32,
        fargs: *const c_double,
        iargs: *const i32,
        ptr: *const c_void,
    ) -> *mut c_void;
    pub fn ba_frs_shader_free(p: *mut c_void);

    pub fn ba_frs_op_select(up1d: *mut c_void) -> i32;
    pub fn ba_frs_op_chain(c_it: *mut c_void, up1d: *mut c_void) -> i32;
    pub fn ba_frs_op_bidirectional_chain(c_it: *mut c_void, up1d_or_null: *mut c_void) -> i32;
    pub fn ba_frs_op_sequential_split1(up0d: *mut c_void, sampling: c_float) -> i32;
    pub fn ba_frs_op_sequential_split2(
        start_up0d: *mut c_void,
        stop_up0d: *mut c_void,
        sampling: c_float,
    ) -> i32;
    pub fn ba_frs_op_recursive_split(
        uf0d: *mut c_void,
        up0d_or_null: *mut c_void,
        up1d: *mut c_void,
        sampling: c_float,
    ) -> i32;
    pub fn ba_frs_op_sort(bp1d: *mut c_void) -> i32;
    pub fn ba_frs_op_create(up1d: *mut c_void, shaders: *const *mut c_void, n_shaders: i32) -> i32;
    pub fn ba_frs_op_strokes_size() -> u32;
    pub fn ba_frs_op_chains_size() -> u32;
    pub fn ba_frs_op_viewedges_size() -> u32;
    pub fn ba_frs_op_reset(remove_strokes: i32);

    pub fn ba_frs_cf_time_stamp() -> u32;
    pub fn ba_frs_cf_canvas_width() -> u32;
    pub fn ba_frs_cf_canvas_height() -> u32;
    pub fn ba_frs_cf_border(out_minmax: *mut c_double);
    pub fn ba_frs_cf_read_complete_vm(level: i32, x: u32, y: u32) -> c_float;
    pub fn ba_frs_cf_read_directional_vm(orient: i32, level: i32, x: u32, y: u32) -> c_float;

    pub fn ba_frs_i1d_info(
        i1d: *mut c_void,
        out_len2d: *mut c_double,
        out_nature: *mut u32,
        out_id1: *mut u32,
        out_id2: *mut u32,
        out_is_ve: *mut i32,
    ) -> i32;
    pub fn ba_frs_ve_read(i1d: *mut c_void, out: *mut BaFrsViewEdgePod) -> i32;
    pub fn ba_frs_fedge_read(fe: *mut c_void, out: *mut BaFrsFEdgePod) -> i32;
    pub fn ba_frs_fedge_material(fe: *mut c_void, side: i32, out: *mut BaFrsMaterialPod) -> i32;
    pub fn ba_frs_f1d_eval(i1d: *mut c_void, kind: i32, integ: i32) -> c_double;
    pub fn ba_frs_vv_is_tvertex(vv: *mut c_void) -> i32;
    pub fn ba_frs_tvertex_mate(vv: *mut c_void, ve: *mut c_void) -> *mut c_void;
    pub fn ba_frs_adj_collect(
        adj_it: *mut c_void,
        out_ves: *mut *mut c_void,
        out_inc: *mut i32,
        cap: i32,
    ) -> i32;

    pub fn ba_frs_it0d_state(it0d: *mut c_void, out: *mut BaFrsI0DState);
    pub fn ba_frs_it0d_fedge_offset(it0d: *mut c_void, off_a: i32, off_b: i32) -> *mut c_void;
    pub fn ba_frs_f0d_eval(
        it0d: *mut c_void,
        kind: i32,
        param: c_double,
        out_v: *mut c_double,
    ) -> c_double;

    pub fn ba_frs_stroke_len(stroke: *mut c_void) -> i32;
    pub fn ba_frs_stroke_length_2d(stroke: *mut c_void) -> c_double;
    pub fn ba_frs_stroke_get_vert(
        stroke: *mut c_void,
        idx: i32,
        out: *mut BaFrsStrokeVertPod,
    ) -> i32;
    pub fn ba_frs_stroke_set_point(stroke: *mut c_void, idx: i32, x: c_double, y: c_double);
    pub fn ba_frs_stroke_set_attr(
        stroke: *mut c_void,
        idx: i32,
        color: *const c_float,
        alpha: c_float,
        thickness: *const c_float,
        visible: i32,
    );
    pub fn ba_frs_stroke_resample_n(stroke: *mut c_void, n: i32) -> i32;
    pub fn ba_frs_stroke_resample_step(stroke: *mut c_void, step: c_float) -> i32;
    pub fn ba_frs_stroke_update_length(stroke: *mut c_void);
    pub fn ba_frs_stroke_remove_at(stroke: *mut c_void, idx: i32);
    pub fn ba_frs_stroke_vert_orient2d(stroke: *mut c_void, idx: i32, out_dir: *mut c_double);
    pub fn ba_frs_stroke_vert_normal2d(stroke: *mut c_void, idx: i32, out_dir: *mut c_double);
    pub fn ba_frs_stroke_vert_f0d(
        stroke: *mut c_void,
        idx: i32,
        kind: i32,
        param: c_double,
    ) -> c_double;

    pub fn ba_frs_noise_new(seed: i64) -> *mut c_void;
    pub fn ba_frs_noise_free(n: *mut c_void);
    pub fn ba_frs_noise_turb1(
        n: *mut c_void,
        v: c_float,
        freq: c_float,
        amp: c_float,
        oct: u32,
    ) -> c_float;
    pub fn ba_frs_noise_turb2(
        n: *mut c_void,
        x: c_float,
        y: c_float,
        freq: c_float,
        amp: c_float,
        oct: u32,
    ) -> c_float;
    pub fn ba_frs_noise_turb3(
        n: *mut c_void,
        x: c_float,
        y: c_float,
        z: c_float,
        freq: c_float,
        amp: c_float,
        oct: u32,
    ) -> c_float;
    pub fn ba_frs_pseudonoise_smooth(n: *mut c_void, v: c_double, oct: u32) -> c_double;
    pub fn ba_frs_randgen_drand48(seed_or_0: u32) -> c_double;
}
