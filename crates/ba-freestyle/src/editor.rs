//! Native Rust 1:1 port of `scripts/freestyle/modules/parameter_editor.py:process()`.

use crate::constants::*;
use crate::modifiers::*;
use crate::predicates::*;
use blender_sys::freestyle::*;
use libc::{c_char, c_void};
use std::cell::RefCell;
use std::collections::HashSet;
use std::ffi::CStr;
use std::rc::Rc;

fn extract_pattern(dash: [u16; 3], gap: [u16; 3]) -> Vec<u16> {
    let mut pat = Vec::new();
    for k in 0..3 {
        if dash[k] > 0 && gap[k] > 0 {
            pat.push(dash[k]);
            pat.push(gap[k]);
        }
    }
    pat
}

unsafe extern "C" fn collect_name_cb(name: *const c_char, ctx: *mut c_void) {
    if name.is_null() {
        return;
    }
    let set = unsafe { &mut *(ctx as *mut HashSet<String>) };
    if let Ok(s) = unsafe { CStr::from_ptr(name) }.to_str() {
        set.insert(s.to_owned());
    }
}

unsafe extern "C" fn collect_mod_cb(pod: *const BaFrsModifierPod, ctx: *mut c_void) {
    if pod.is_null() {
        return;
    }
    let vec = unsafe { &mut *(ctx as *mut Vec<BaFrsModifierPod>) };
    vec.push(unsafe { *pod });
}

fn read_modifiers(
    scene: *const c_void,
    vl_name: *const c_char,
    ls_name: *const c_char,
    kind: i32,
) -> Vec<BaFrsModifierPod> {
    let mut mods = Vec::new();
    unsafe {
        ba_frs_linestyle_modifiers(
            scene,
            vl_name,
            ls_name,
            kind,
            collect_mod_cb,
            (&mut mods as *mut Vec<BaFrsModifierPod>).cast(),
        );
    }
    mods
}

pub fn process_lineset(
    scene: *const c_void,
    vl_name: *const c_char,
    ls_name: *const c_char,
) -> i32 {
    let mut ls = BaFrsLineSetPod::default();
    let mut st = BaFrsLineStylePod::default();
    if unsafe { ba_frs_read_lineset(scene, vl_name, ls_name, &mut ls, &mut st) } == 0 {
        return 1;
    }
    if ls.has_linestyle == 0 {
        return 0;
    }

    // 1. Build selection predicate tree
    let mut selection_criteria: Vec<Pred1D> = Vec::new();

    if (ls.selection & FREESTYLE_SEL_VISIBILITY) != 0 {
        match ls.qi {
            FREESTYLE_QI_VISIBLE => {
                selection_criteria.push(Pred1D::Native(NativeUP1D::new_native(4, 0, None)));
            }
            FREESTYLE_QI_HIDDEN => {
                selection_criteria.push(Pred1D::Not(Box::new(Pred1D::Native(
                    NativeUP1D::new_native(4, 0, None),
                ))));
            }
            FREESTYLE_QI_RANGE => {
                selection_criteria.push(Pred1D::QiRange {
                    start: ls.qi_start,
                    end: ls.qi_end,
                });
            }
            _ => {}
        }
    }

    if (ls.selection & FREESTYLE_SEL_EDGE_TYPES) != 0 {
        let mut et_criteria: Vec<Pred1D> = Vec::new();
        let add_et = |list: &mut Vec<Pred1D>, bit: i32, pred: Pred1D| {
            if (ls.edge_types & bit) != 0 {
                if (ls.exclude_edge_types & bit) != 0 {
                    list.push(Pred1D::Not(Box::new(pred)));
                } else {
                    list.push(pred);
                }
            }
        };
        add_et(
            &mut et_criteria,
            FREESTYLE_FE_SILHOUETTE,
            Pred1D::Nature(NATURE_SILHOUETTE),
        );
        add_et(
            &mut et_criteria,
            FREESTYLE_FE_BORDER,
            Pred1D::Nature(NATURE_BORDER),
        );
        add_et(
            &mut et_criteria,
            FREESTYLE_FE_CREASE,
            Pred1D::Nature(NATURE_CREASE),
        );
        add_et(
            &mut et_criteria,
            FREESTYLE_FE_RIDGE_VALLEY,
            Pred1D::Nature(NATURE_RIDGE),
        );
        add_et(
            &mut et_criteria,
            FREESTYLE_FE_SUGGESTIVE_CONTOUR,
            Pred1D::Nature(NATURE_SUGGESTIVE_CONTOUR),
        );
        add_et(
            &mut et_criteria,
            FREESTYLE_FE_MATERIAL_BOUNDARY,
            Pred1D::Nature(NATURE_MATERIAL_BOUNDARY),
        );
        add_et(
            &mut et_criteria,
            FREESTYLE_FE_EDGE_MARK,
            Pred1D::Nature(NATURE_EDGE_MARK),
        );
        add_et(
            &mut et_criteria,
            FREESTYLE_FE_CONTOUR,
            Pred1D::Native(NativeUP1D::new_native(2, 0, None)),
        );
        add_et(
            &mut et_criteria,
            FREESTYLE_FE_EXTERNAL_CONTOUR,
            Pred1D::Native(NativeUP1D::new_native(3, 0, None)),
        );

        if !et_criteria.is_empty() {
            let mut combined = if (ls.flags & FREESTYLE_LINESET_FE_AND) != 0 {
                Pred1D::And(et_criteria)
            } else {
                Pred1D::Or(et_criteria)
            };
            if (ls.flags & FREESTYLE_LINESET_FE_NOT) != 0 {
                combined = Pred1D::Not(Box::new(combined));
            }
            selection_criteria.push(combined);
        }
    }

    if (ls.selection & FREESTYLE_SEL_FACE_MARK) != 0 {
        let mut fm = Pred1D::FaceMark {
            both: (ls.flags & FREESTYLE_LINESET_FM_BOTH) != 0,
        };
        if (ls.flags & FREESTYLE_LINESET_FM_NOT) != 0 {
            fm = Pred1D::Not(Box::new(fm));
        }
        selection_criteria.push(fm);
    }

    if (ls.selection & FREESTYLE_SEL_GROUP) != 0 && ls.has_collection != 0 {
        let mut names = HashSet::new();
        unsafe {
            ba_frs_lineset_collection_names(
                scene,
                vl_name,
                ls_name,
                collect_name_cb,
                (&mut names as *mut HashSet<String>).cast(),
            );
        }
        selection_criteria.push(Pred1D::ObjectNames {
            names,
            negative: (ls.flags & FREESTYLE_LINESET_GR_NOT) != 0,
        });
    }

    if (ls.selection & FREESTYLE_SEL_IMAGE_BORDER) != 0 {
        let mut border = [0.0f64; 4];
        unsafe { ba_frs_cf_border(border.as_mut_ptr()) };
        selection_criteria.push(Pred1D::Native(NativeUP1D::new_native(5, 0, Some(border))));
    }

    let sel_pred = if selection_criteria.is_empty() {
        Pred1D::True
    } else {
        Pred1D::And(selection_criteria)
    };
    let sel_up1d = CallbackUP1D::new(sel_pred);
    if unsafe { ba_frs_op_select(sel_up1d.raw()) } < 0 {
        return 1;
    }

    // 2. Chaining
    let use_chaining = (st.flag & LS_NO_CHAINING) == 0;
    let use_same_object = (st.flag & LS_SAME_OBJECT) != 0;

    // Build negated stopping predicate referencing `sel_up1d.raw()`
    let not_sel_raw = unsafe { ba_frs_up1d_cb(not_raw_up1d_trampoline, sel_up1d.raw()) };
    struct RawUP1DGuard(*mut c_void);
    impl Drop for RawUP1DGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { ba_frs_up1d_free(self.0) };
            }
        }
    }
    let _not_sel_guard = RawUP1DGuard(not_sel_raw);

    if use_chaining {
        if st.chaining == LS_CHAINING_PLAIN {
            if use_same_object {
                let it = unsafe { ba_frs_chain_it_silhouette(1) };
                let rc = unsafe { ba_frs_op_bidirectional_chain(it, not_sel_raw) };
                unsafe { ba_frs_chain_it_free(it) };
                if rc < 0 {
                    return 1;
                }
            } else {
                let true_bp = unsafe { ba_frs_bp1d_native(0) };
                let it = unsafe { ba_frs_chain_it_predicate(sel_up1d.raw(), true_bp, 1, 1) };
                let rc = unsafe { ba_frs_op_bidirectional_chain(it, not_sel_raw) };
                unsafe {
                    ba_frs_chain_it_free(it);
                    ba_frs_bp1d_free(true_bp);
                }
                if rc < 0 {
                    return 1;
                }
            }
        } else if st.chaining == LS_CHAINING_SKETCHY {
            let it = SketchyChainIter::new(use_same_object, st.rounds);
            let rc = unsafe { ba_frs_op_bidirectional_chain(it.raw(), std::ptr::null_mut()) };
            if rc < 0 {
                return 1;
            }
        }
    } else {
        let false_up = unsafe { ba_frs_up1d_native(1, 0, std::ptr::null()) };
        let false_bp = unsafe { ba_frs_bp1d_native(1) };
        let it = unsafe { ba_frs_chain_it_predicate(false_up, false_bp, 1, 1) };
        let rc = unsafe { ba_frs_op_chain(it, not_sel_raw) };
        unsafe {
            ba_frs_chain_it_free(it);
            ba_frs_bp1d_free(false_bp);
            ba_frs_up1d_free(false_up);
        }
        if rc < 0 {
            return 1;
        }
    }

    // 3. Splitting
    if (st.flag & LS_MATERIAL_BOUNDARY) != 0 {
        let up = CallbackUP0D::new(Pred0D::MaterialBoundary);
        if unsafe { ba_frs_op_sequential_split1(up.raw(), 0.0) } < 0 {
            return 1;
        }
    }
    let use_amin = (st.flag & LS_MIN_2D_ANGLE) != 0;
    let use_amax = (st.flag & LS_MAX_2D_ANGLE) != 0;
    if use_amin || use_amax {
        let up = CallbackUP0D::new(Pred0D::Curvature2DAngle {
            min: if use_amin {
                Some(f64::from(st.min_angle))
            } else {
                None
            },
            max: if use_amax {
                Some(f64::from(st.max_angle))
            } else {
                None
            },
        });
        if unsafe { ba_frs_op_sequential_split1(up.raw(), 0.0) } < 0 {
            return 1;
        }
    }
    if (st.flag & LS_SPLIT_LENGTH) != 0 {
        let up = CallbackUP0D::new(Pred0D::Length2DThreshold {
            limit: f64::from(st.split_length),
            last_t: RefCell::new(0.0),
        });
        if unsafe { ba_frs_op_sequential_split1(up.raw(), 1.0) } < 0 {
            return 1;
        }
    }
    if (st.flag & LS_SPLIT_PATTERN) != 0 {
        let pat = extract_pattern(st.split_dash, st.split_gap);
        if !pat.is_empty() {
            let ctrl = Rc::new(RefCell::new(SplitPatternController::new(&pat, 1.0)));
            let start_up = CallbackUP0D::new(Pred0D::SplitPatternStart(Rc::clone(&ctrl)));
            let stop_up = CallbackUP0D::new(Pred0D::SplitPatternStop(ctrl));
            if unsafe { ba_frs_op_sequential_split2(start_up.raw(), stop_up.raw(), 1.0) } < 0 {
                return 1;
            }
        }
    }

    // 4. Sorting
    if (st.flag & LS_NO_SORTING) == 0 {
        let bp = CallbackSortBP1D::new(SortBP1D {
            sort_key: st.sort_key,
            integ: dna_integration_to_cpp(st.integration_type),
            reverse: (st.flag & LS_REVERSE_ORDER) != 0,
        });
        if unsafe { ba_frs_op_sort(bp.raw()) } < 0 {
            return 1;
        }
    }

    // 5. Chain selection
    let use_lmin = (st.flag & LS_MIN_2D_LENGTH) != 0;
    let use_lmax = (st.flag & LS_MAX_2D_LENGTH) != 0;
    if use_lmin || use_lmax {
        let up = CallbackUP1D::new(Pred1D::LengthThreshold {
            min: if use_lmin {
                Some(f64::from(st.min_length))
            } else {
                None
            },
            max: if use_lmax {
                Some(f64::from(st.max_length))
            } else {
                None
            },
        });
        if unsafe { ba_frs_op_select(up.raw()) } < 0 {
            return 1;
        }
    }
    if (st.flag & LS_CHAIN_COUNT) != 0 {
        let up = CallbackUP1D::new(Pred1D::NFirst {
            limit: st.chain_count,
            count: RefCell::new(0),
        });
        if unsafe { ba_frs_op_select(up.raw()) } < 0 {
            return 1;
        }
    }

    // 6. Build shaders list
    let persp = st.camera_is_persp != 0;
    let mut shaders: Vec<ShaderHandle> = Vec::new();

    // Geometry modifiers
    for m in read_modifiers(scene, vl_name, ls_name, 3) {
        let zf = [0.0f64; 8];
        let zi = [0i32; 4];
        match m.mod_type {
            LS_MODIFIER_SAMPLING => {
                let mut f = zf;
                f[0] = f64::from(m.f[0]);
                shaders.push(ShaderHandle::native(5, f, zi, std::ptr::null()));
            }
            LS_MODIFIER_BEZIER_CURVE => {
                let mut f = zf;
                f[0] = f64::from(m.f[0]);
                shaders.push(ShaderHandle::native(6, f, zi, std::ptr::null()));
            }
            LS_MODIFIER_SIMPLIFICATION => {
                shaders.push(ShaderHandle::rust(RustShader::Simplification {
                    tolerance: f64::from(m.f[0]),
                }));
            }
            LS_MODIFIER_SINUS_DISPLACEMENT => {
                let wl = f64::from(m.f[0]);
                let amp = f64::from(m.f[1]);
                let phase = f64::from(m.f[2]);
                let phase_rad = if wl != 0.0 {
                    phase / wl * 2.0 * std::f64::consts::PI
                } else {
                    0.0
                };
                shaders.push(ShaderHandle::rust(RustShader::SinusDisplacement {
                    wavelength: wl,
                    amplitude: amp,
                    phase_rad,
                }));
            }
            LS_MODIFIER_SPATIAL_NOISE => {
                let mut f = zf;
                f[0] = f64::from(m.f[0]);
                f[1] = f64::from(m.f[1]);
                let ia = [
                    m.i[0],
                    if (m.flags & LS_MODIFIER_SPATIAL_NOISE_SMOOTH) != 0 {
                        1
                    } else {
                        0
                    },
                    if (m.flags & LS_MODIFIER_SPATIAL_NOISE_PURERANDOM) != 0 {
                        1
                    } else {
                        0
                    },
                    0,
                ];
                shaders.push(ShaderHandle::native(7, f, ia, std::ptr::null()));
            }
            LS_MODIFIER_PERLIN_NOISE_1D => {
                shaders.push(ShaderHandle::rust(RustShader::perlin_1d(
                    m.f[0],
                    m.f[1],
                    m.i[0].max(0) as u32,
                    f64::from(m.f[2]),
                    m.i[1],
                )));
            }
            LS_MODIFIER_PERLIN_NOISE_2D => {
                shaders.push(ShaderHandle::rust(RustShader::perlin_2d(
                    m.f[0],
                    m.f[1],
                    m.i[0].max(0) as u32,
                    f64::from(m.f[2]),
                    m.i[1],
                )));
            }
            LS_MODIFIER_BACKBONE_STRETCHER => {
                let mut f = zf;
                f[0] = f64::from(m.f[0]);
                shaders.push(ShaderHandle::native(8, f, zi, std::ptr::null()));
            }
            LS_MODIFIER_TIP_REMOVER => {
                let mut f = zf;
                f[0] = f64::from(m.f[0]);
                shaders.push(ShaderHandle::native(9, f, zi, std::ptr::null()));
            }
            LS_MODIFIER_POLYGONIZATION => {
                let mut f = zf;
                f[0] = f64::from(m.f[0]);
                shaders.push(ShaderHandle::native(10, f, zi, std::ptr::null()));
            }
            LS_MODIFIER_GUIDING_LINES => {
                let mut f = zf;
                f[0] = f64::from(m.f[0]);
                shaders.push(ShaderHandle::native(11, f, zi, std::ptr::null()));
            }
            LS_MODIFIER_BLUEPRINT => {
                if (m.flags & LS_MODIFIER_BLUEPRINT_CIRCLES) != 0 {
                    shaders.push(ShaderHandle::rust(RustShader::BlueprintCircles {
                        turns: m.i[0],
                        rand_r: m.i[1],
                        rand_c: m.i[2],
                    }));
                } else if (m.flags & LS_MODIFIER_BLUEPRINT_ELLIPSES) != 0 {
                    shaders.push(ShaderHandle::rust(RustShader::BlueprintEllipses {
                        turns: m.i[0],
                        rand_r: m.i[1],
                        rand_c: m.i[2],
                    }));
                } else if (m.flags & LS_MODIFIER_BLUEPRINT_SQUARES) != 0 {
                    shaders.push(ShaderHandle::rust(RustShader::BlueprintSquares {
                        turns: m.i[0],
                        bb_len: f64::from(m.f[0]),
                        bb_rand: m.i[3],
                    }));
                }
            }
            LS_MODIFIER_2D_OFFSET => {
                shaders.push(ShaderHandle::rust(RustShader::Offset2D {
                    start: f64::from(m.f[0]),
                    end: f64::from(m.f[1]),
                    xy: [f64::from(m.f[2]), f64::from(m.f[3])],
                }));
            }
            LS_MODIFIER_2D_TRANSFORM => {
                let ang = f64::from(m.f[2]);
                shaders.push(ShaderHandle::rust(RustShader::Transform2D {
                    pivot: m.i[0],
                    scale: [f64::from(m.f[0]), f64::from(m.f[1])],
                    cos_t: ang.cos(),
                    sin_t: ang.sin(),
                    pivot_u: f64::from(m.f[3]),
                    pivot_xy: [f64::from(m.f[4]), f64::from(m.f[5])],
                }));
            }
            _ => {}
        }
    }

    // Base color, alpha, thickness
    let thickness_position =
        if !use_chaining || (st.chaining == LS_CHAINING_PLAIN && use_same_object) {
            st.thickness_position
        } else {
            LS_THICKNESS_CENTER
        };
    shaders.push(ShaderHandle::native(
        0,
        [
            f64::from(st.r),
            f64::from(st.g),
            f64::from(st.b),
            f64::from(st.alpha),
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        [0; 4],
        std::ptr::null(),
    ));
    shaders.push(ShaderHandle::rust(RustShader::base_thickness(
        f64::from(st.thickness),
        thickness_position,
        f64::from(st.thickness_ratio),
        persp,
    )));

    // Color modifiers
    for m in read_modifiers(scene, vl_name, ls_name, 0) {
        if m.mod_type == LS_MODIFIER_DISTANCE_FROM_OBJECT && m.has_target == 0 {
            continue;
        }
        shaders.push(ShaderHandle::rust(RustShader::color_mod(m)));
    }
    // Alpha modifiers
    for m in read_modifiers(scene, vl_name, ls_name, 1) {
        if m.mod_type == LS_MODIFIER_DISTANCE_FROM_OBJECT && m.has_target == 0 {
            continue;
        }
        shaders.push(ShaderHandle::rust(RustShader::alpha_mod(m)));
    }
    // Thickness modifiers
    for m in read_modifiers(scene, vl_name, ls_name, 2) {
        if m.mod_type == LS_MODIFIER_DISTANCE_FROM_OBJECT && m.has_target == 0 {
            continue;
        }
        shaders.push(ShaderHandle::rust(RustShader::thickness_mod(
            m,
            persp,
            thickness_position,
            f64::from(st.thickness_ratio),
        )));
    }

    // Textures (LineStyle Shader NodeTree)
    if st.use_nodes != 0 && !st.nodetree.is_null() {
        shaders.push(ShaderHandle::native(14, [0.0; 8], [0; 4], st.nodetree));
        let mut f = [0.0; 8];
        f[0] = f64::from(st.texstep);
        shaders.push(ShaderHandle::native(15, f, [0; 4], std::ptr::null()));
    }

    // Stroke caps
    if st.caps == LS_CAPS_ROUND {
        shaders.push(ShaderHandle::rust(RustShader::RoundCap));
    } else if st.caps == LS_CAPS_SQUARE {
        shaders.push(ShaderHandle::rust(RustShader::SquareCap));
    }

    // Dashed line
    if (st.flag & LS_DASHED_LINE) != 0 {
        let pat = extract_pattern(st.dash, st.gap);
        if !pat.is_empty() {
            let pat_f: Vec<f64> = pat.into_iter().map(f64::from).collect();
            shaders.push(ShaderHandle::rust(RustShader::DashedLine {
                pattern: pat_f,
            }));
        }
    }

    // 7. Create strokes
    let true_up = NativeUP1D::new_native(0, 0, None);
    let raw_shaders: Vec<*mut c_void> = shaders.iter().map(|s| s.raw()).collect();
    let rc = unsafe {
        ba_frs_op_create(
            true_up.raw(),
            raw_shaders.as_ptr(),
            raw_shaders.len() as i32,
        )
    };
    if rc < 0 { 1 } else { 0 }
}

unsafe extern "C" fn not_raw_up1d_trampoline(ctx: *mut c_void, i1d: *mut c_void) -> i32 {
    let r = unsafe { ba_frs_up1d_eval(ctx, i1d) };
    if r < 0 {
        -1
    } else if r == 0 {
        1
    } else {
        0
    }
}
