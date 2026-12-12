//! All 39 Freestyle Parameter Editor modifiers, base shaders, caps, and dashed lines
//! (native Rust 1:1 port of `parameter_editor.py` and `freestyle/shaders.py`).

use crate::constants::*;
use blender_sys::freestyle::*;
use libc::c_void;
use std::f64::consts::PI;
use std::sync::atomic::{AtomicI64, Ordering};

/// Sentinel alpha passed to `ba_frs_stroke_set_attr` to mean "leave alpha unchanged".
const KEEP_ALPHA: f32 = -1e30;

// Global seed counter matching `parameter_editor.py`'s `_seed = Seed()`.
static AUTO_SEED: AtomicI64 = AtomicI64::new(-1);

pub fn next_seed(seed: i32) -> i64 {
    if seed >= 0 {
        return i64::from(seed);
    }
    const T_MAX: i64 = 1 << 15;
    let cur = AUTO_SEED.load(Ordering::Relaxed);
    let base = if cur < 0 {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let init = secs % T_MAX;
        let _ = AUTO_SEED.compare_exchange(-1, init, Ordering::Relaxed, Ordering::Relaxed);
        AUTO_SEED.load(Ordering::Relaxed)
    } else {
        cur
    };
    let next = (base + 1) % T_MAX;
    AUTO_SEED.store(next, Ordering::Relaxed);
    next
}

#[inline]
pub fn bound_f64(lo: f64, x: f64, hi: f64) -> f64 {
    if x <= lo {
        lo
    } else if x >= hi {
        hi
    } else {
        x
    }
}

#[inline]
fn rgb_to_bw(r: f32, g: f32, b: f32) -> f64 {
    0.35 * f64::from(r) + 0.45 * f64::from(g) + 0.2 * f64::from(b)
}

#[inline]
fn bounded_delta(min: f64, max: f64) -> f64 {
    (max - min).abs()
}

#[inline]
fn bounded_interp(min: f64, max: f64, val: f64) -> f64 {
    let delta = bounded_delta(min, max);
    if delta == 0.0 {
        return 0.0;
    }
    1.0 - bound_f64(0.0, (max - val) / delta, 1.0)
}

#[inline]
fn scalar_blend(blend_type: i32, influence: f64, mut v1: f64, v2: f64) -> f64 {
    let fac = influence;
    let facm = 1.0 - fac;
    match blend_type {
        LS_VALUE_BLEND => v1 = facm * v1 + fac * v2,
        LS_VALUE_ADD => v1 += fac * v2,
        LS_VALUE_MULT => v1 *= facm + fac * v2,
        LS_VALUE_SUB => v1 -= fac * v2,
        LS_VALUE_DIV => {
            if v2 != 0.0 {
                v1 = facm * v1 + fac * v1 / v2;
            }
        }
        LS_VALUE_DIFF => v1 = facm * v1 + fac * (v1 - v2).abs(),
        LS_VALUE_MIN => v1 = (fac * v2).min(v1),
        LS_VALUE_MAX => v1 = (fac * v2).max(v1),
        _ => {}
    }
    v1
}

#[inline]
fn eval_mapping(flags: i32, curve: *mut c_void, t: f64) -> f64 {
    if (flags & LS_MODIFIER_USE_CURVE) != 0 && !curve.is_null() {
        f64::from(unsafe { ba_frs_curvemapping_eval(curve, 0, t as f32) })
    } else if (flags & LS_MODIFIER_INVERT) != 0 {
        1.0 - t
    } else {
        t
    }
}

#[inline]
fn eval_color_ramp(color_ramp: *const c_void, t: f64) -> [f32; 3] {
    let mut rgba = [0.0f32; 4];
    if !color_ramp.is_null() {
        unsafe { ba_frs_colorband_eval(color_ramp, t as f32, rgba.as_mut_ptr()) };
    }
    [rgba[0], rgba[1], rgba[2]]
}

#[inline]
fn blend_ramp_color(blend_type: i32, mut a: [f32; 3], influence: f32, b: [f32; 3]) -> [f32; 3] {
    unsafe { ba_frs_ramp_blend(blend_type, a.as_mut_ptr(), influence, b.as_ptr()) };
    a
}

fn read_verts(stroke: *mut c_void) -> Vec<BaFrsStrokeVertPod> {
    let n = unsafe { ba_frs_stroke_len(stroke) };
    let mut out = Vec::with_capacity(n.max(0) as usize);
    for i in 0..n {
        let mut v = BaFrsStrokeVertPod::default();
        if unsafe { ba_frs_stroke_get_vert(stroke, i, &mut v) } != 0 {
            out.push(v);
        }
    }
    out
}

fn vec2_len(dx: f64, dy: f64) -> f64 {
    (dx * dx + dy * dy).sqrt()
}

/// Exact port of Blender's `normalize_vn_vn` used by `mathutils.Vector.normalized()`.
#[inline]
fn mathutils_vec2_norm(dx: f32, dy: f32) -> [f32; 2] {
    let d2 = f64::from(dx) * f64::from(dx) + f64::from(dy) * f64::from(dy);
    if d2 > 1.0e-35 {
        let inv = 1.0f32 / (d2.sqrt() as f32);
        [dx * inv, dy * inv]
    } else {
        [0.0f32, 0.0f32]
    }
}

/// Exact port of Blender's `Vector_length_get` (`sqrt(dot_vn_vn)`).
#[inline]
fn mathutils_vec2_len(dx: f32, dy: f32) -> f64 {
    (f64::from(dx * dx) + f64::from(dy * dy)).sqrt()
}

fn stroke_normals(verts: &[BaFrsStrokeVertPod]) -> Vec<[f64; 2]> {
    let n = verts.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        if n <= 1 {
            out.push([0.0, 0.0]);
            continue;
        }
        let (a, b) = if i == 0 {
            (verts[0].pt2d, verts[1].pt2d)
        } else if i == n - 1 {
            (verts[n - 2].pt2d, verts[n - 1].pt2d)
        } else {
            (verts[i - 1].pt2d, verts[i + 1].pt2d)
        };
        let dx = (b[0] as f32) - (a[0] as f32);
        let dy = (b[1] as f32) - (a[1] as f32);
        // ortho_v2_v2: (-dy, dx), then mathutils.Vector.normalized()
        let nrm = mathutils_vec2_norm(-dy, dx);
        out.push([f64::from(nrm[0]), f64::from(nrm[1])]);
    }
    out
}

/// Exact port of `freestyle/utils.py:iter_t2d_along_stroke`.
fn t2d_along_stroke(verts: &[BaFrsStrokeVertPod], total: f64) -> Vec<f64> {
    let n = verts.len();
    let mut out = Vec::with_capacity(n);
    if n == 0 {
        return out;
    }
    out.push(0.0);
    let mut dist = 0.0;
    for i in 1..n {
        dist += vec2_len(
            verts[i].pt2d[0] - verts[i - 1].pt2d[0],
            verts[i].pt2d[1] - verts[i - 1].pt2d[1],
        );
        out.push(if total != 0.0 {
            (dist / total).min(1.0)
        } else {
            0.0
        });
    }
    out
}

fn dist_from_camera_t(v: &BaFrsStrokeVertPod, rmin: f64, rmax: f64) -> f64 {
    let d = (v.pt3d[0] * v.pt3d[0] + v.pt3d[1] * v.pt3d[1] + v.pt3d[2] * v.pt3d[2]).sqrt();
    let norm = bounded_delta(rmin, rmax);
    if rmin < d && d < rmax {
        if norm != 0.0 { (d - rmin) / norm } else { 0.0 }
    } else if rmin > d {
        0.0
    } else {
        1.0
    }
}

fn dist_from_object_t(v: &BaFrsStrokeVertPod, loc: [f64; 3], rmin: f64, rmax: f64) -> f64 {
    let dx = v.pt3d[0] - loc[0];
    let dy = v.pt3d[1] - loc[1];
    let dz = v.pt3d[2] - loc[2];
    let d = (dx * dx + dy * dy + dz * dz).sqrt();
    let norm = bounded_delta(rmin, rmax);
    if rmin < d && d < rmax {
        if norm != 0.0 { (d - rmin) / norm } else { 0.0 }
    } else if d < rmin {
        0.0
    } else {
        1.0
    }
}

fn material_scalar(m: &BaFrsMaterialPod, attr: i32) -> f64 {
    match attr {
        LS_MAT_LINE => rgb_to_bw(m.line[0], m.line[1], m.line[2]),
        LS_MAT_DIFF => rgb_to_bw(m.diffuse[0], m.diffuse[1], m.diffuse[2]),
        LS_MAT_SPEC => rgb_to_bw(m.specular[0], m.specular[1], m.specular[2]),
        LS_MAT_LINE_R => f64::from(m.line[0]),
        LS_MAT_LINE_G => f64::from(m.line[1]),
        LS_MAT_LINE_B => f64::from(m.line[2]),
        LS_MAT_LINE_A => f64::from(m.line[3]),
        LS_MAT_DIFF_R => f64::from(m.diffuse[0]),
        LS_MAT_DIFF_G => f64::from(m.diffuse[1]),
        LS_MAT_DIFF_B => f64::from(m.diffuse[2]),
        LS_MAT_ALPHA => f64::from(m.diffuse[3]),
        LS_MAT_SPEC_R => f64::from(m.specular[0]),
        LS_MAT_SPEC_G => f64::from(m.specular[1]),
        LS_MAT_SPEC_B => f64::from(m.specular[2]),
        LS_MAT_SPEC_HARD => f64::from(m.shininess),
        _ => 0.0,
    }
}

fn crease_angle_opt(v: &BaFrsStrokeVertPod) -> Option<f64> {
    if v.fedge.is_null() {
        return None;
    }
    let mut fe = BaFrsFEdgePod::default();
    if unsafe { ba_frs_fedge_read(v.fedge, &mut fe) } == 0 {
        return None;
    }
    if fe.is_smooth != 0 || (fe.nature & NATURE_CREASE) == 0 {
        return None;
    }
    let dot = fe.normal_left[0] * fe.normal_right[0]
        + fe.normal_left[1] * fe.normal_right[1]
        + fe.normal_left[2] * fe.normal_right[2];
    Some(bound_f64(-1.0, -dot, 1.0).acos())
}

fn set_thickness_with_orientation(
    stroke: *mut c_void,
    idx: i32,
    v: &BaFrsStrokeVertPod,
    persp_camera: bool,
    mut outer: f64,
    mut inner: f64,
) {
    if !v.fedge.is_null() {
        let mut fe = BaFrsFEdgePod::default();
        if unsafe { ba_frs_fedge_read(v.fedge, &mut fe) } != 0 {
            if (fe.nature & NATURE_BORDER) != 0 {
                let n = fe.normal_left;
                let dir = if persp_camera {
                    let len =
                        (v.pt3d[0] * v.pt3d[0] + v.pt3d[1] * v.pt3d[1] + v.pt3d[2] * v.pt3d[2])
                            .sqrt();
                    if len != 0.0 {
                        (-v.pt3d[0] / len) * n[0]
                            + (-v.pt3d[1] / len) * n[1]
                            + (-v.pt3d[2] / len) * n[2]
                    } else {
                        0.0
                    }
                } else {
                    n[2]
                };
                if dir < 0.0 {
                    std::mem::swap(&mut outer, &mut inner);
                }
            } else if (fe.nature & NATURE_SILHOUETTE) != 0 {
                if fe.is_smooth != 0 {
                    std::mem::swap(&mut outer, &mut inner);
                }
            } else {
                let half = (outer + inner) * 0.5;
                outer = half;
                inner = half;
            }
        }
    }
    let th = [outer as f32, inner as f32];
    unsafe {
        ba_frs_stroke_set_attr(stroke, idx, std::ptr::null(), KEEP_ALPHA, th.as_ptr(), -1);
    }
}

#[allow(clippy::too_many_arguments)]
fn blend_thickness_sym(
    stroke: *mut c_void,
    idx: i32,
    v: &BaFrsStrokeVertPod,
    persp: bool,
    position: i32,
    ratio: f64,
    blend_type: i32,
    influence: f64,
    val: f64,
) {
    let old_sum = f64::from(v.thickness[0]) + f64::from(v.thickness[1]);
    let b = scalar_blend(blend_type, influence, old_sum, val);
    let (outer, inner) = match position {
        LS_THICKNESS_CENTER => (b * 0.5, b * 0.5),
        LS_THICKNESS_INSIDE => (0.0, b),
        LS_THICKNESS_OUTSIDE => (b, 0.0),
        LS_THICKNESS_RELATIVE => (b * ratio, b - b * ratio),
        _ => (b * 0.5, b * 0.5),
    };
    set_thickness_with_orientation(stroke, idx, v, persp, outer, inner);
}

#[allow(clippy::too_many_arguments)]
fn blend_thickness_asym(
    stroke: *mut c_void,
    idx: i32,
    v: &BaFrsStrokeVertPod,
    persp: bool,
    blend_type: i32,
    influence: f64,
    right: f64,
    left: f64,
) {
    let mut r = scalar_blend(blend_type, influence, f64::from(v.thickness[0]), right);
    let mut l = scalar_blend(blend_type, influence, f64::from(v.thickness[1]), left);
    if !v.fedge.is_null() {
        let mut fe = BaFrsFEdgePod::default();
        if unsafe { ba_frs_fedge_read(v.fedge, &mut fe) } != 0 {
            if (fe.nature & NATURE_BORDER) != 0 {
                let n = fe.normal_left;
                let dir = if persp {
                    let len =
                        (v.pt3d[0] * v.pt3d[0] + v.pt3d[1] * v.pt3d[1] + v.pt3d[2] * v.pt3d[2])
                            .sqrt();
                    if len != 0.0 {
                        (-v.pt3d[0] / len) * n[0]
                            + (-v.pt3d[1] / len) * n[1]
                            + (-v.pt3d[2] / len) * n[2]
                    } else {
                        0.0
                    }
                } else {
                    n[2]
                };
                if dir < 0.0 {
                    std::mem::swap(&mut r, &mut l);
                }
            } else if (fe.nature & NATURE_SILHOUETTE) != 0 && fe.is_smooth != 0 {
                std::mem::swap(&mut r, &mut l);
            }
        }
    }
    let th = [r as f32, l as f32];
    unsafe {
        ba_frs_stroke_set_attr(stroke, idx, std::ptr::null(), KEEP_ALPHA, th.as_ptr(), -1);
    }
}

/// RAII wrapper for a `BaNoisePair*`.
pub struct NoiseHandle(*mut c_void);

impl NoiseHandle {
    fn new(seed: i64) -> Self {
        Self(unsafe { ba_frs_noise_new(seed) })
    }
}

impl Drop for NoiseHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { ba_frs_noise_free(self.0) };
        }
    }
}

fn eval_noise_pair(
    n1: &NoiseHandle,
    n2: &NoiseHandle,
    verts: &[BaFrsStrokeVertPod],
    len2d: f64,
    period: f64,
    seed: i32,
) -> Vec<(f64, f64)> {
    let s = f64::from(seed);
    let scale = if period != 0.0 && s != 0.0 {
        1.0 / period / s
    } else {
        0.0
    };
    let r1 = unsafe { ba_frs_randgen_drand48(512) };
    let r2 = unsafe { ba_frs_randgen_drand48(0) };
    let init_u1 = len2d * s + r1 * s;
    let init_u2 = len2d * s + r2 * s;
    verts
        .iter()
        .map(|v| {
            let a = unsafe {
                ba_frs_pseudonoise_smooth(n1.0, scale * f64::from(v.curv_abscissa) + init_u1, 2)
            };
            let b = unsafe {
                ba_frs_pseudonoise_smooth(n2.0, scale * f64::from(v.curv_abscissa) + init_u2, 2)
            };
            (a, b)
        })
        .collect()
}

// --------------------------------------------------------------------------- //
// Douglas-Peucker Simplification (exact port of freestyle/utils.py:simplify)
// --------------------------------------------------------------------------- //

fn sq_seg_dist(p: [f64; 2], p1: [f64; 2], p2: [f64; 2]) -> f64 {
    let mut x = p1[0];
    let mut y = p1[1];
    let mut dx = p2[0] - x;
    let mut dy = p2[1] - y;
    if dx != 0.0 || dy != 0.0 {
        let t = ((p[0] - x) * dx + (p[1] - y) * dy) / (dx * dx + dy * dy);
        if t > 1.0 {
            x = p2[0];
            y = p2[1];
        } else if t > 0.0 {
            x += dx * t;
            y += dy * t;
        }
    }
    dx = p[0] - x;
    dy = p[1] - y;
    dx * dx + dy * dy
}

fn simplify_dp(points: &[[f64; 2]], tolerance: f64) -> Vec<[f64; 2]> {
    let len = points.len();
    if len <= 2 {
        return points.to_vec();
    }
    let sq_tol = tolerance * tolerance;
    let mut markers = vec![false; len];
    markers[0] = true;
    markers[len - 1] = true;
    let mut stack = vec![(0usize, len - 1)];
    while let Some((first, last)) = stack.pop() {
        let mut max_sq = 0.0;
        let mut index = first;
        for i in first..last {
            let d = sq_seg_dist(points[i], points[first], points[last]);
            if d > max_sq {
                index = i;
                max_sq = d;
            }
        }
        if max_sq > sq_tol {
            markers[index] = true;
            stack.push((first, index));
            stack.push((index, last));
        }
    }
    points
        .iter()
        .zip(markers)
        .filter_map(|(&p, keep)| if keep { Some(p) } else { None })
        .collect()
}

fn randint_inclusive(bound: i32) -> i32 {
    if bound <= 0 {
        return 0;
    }
    let span = (2 * bound + 1) as f64;
    let r = unsafe { ba_frs_randgen_drand48(0) };
    ((r * span).floor() as i32 - bound).clamp(-bound, bound)
}

// --------------------------------------------------------------------------- //
// Rust Shader Variants & RAII Owner
// --------------------------------------------------------------------------- //

pub enum RustShader {
    BaseThickness {
        outer: f64,
        inner: f64,
        persp: bool,
    },
    ColorMod {
        pod: BaFrsModifierPod,
        n1: Option<NoiseHandle>,
        n2: Option<NoiseHandle>,
    },
    AlphaMod {
        pod: BaFrsModifierPod,
        n1: Option<NoiseHandle>,
        n2: Option<NoiseHandle>,
    },
    ThicknessMod {
        pod: BaFrsModifierPod,
        persp: bool,
        position: i32,
        ratio: f64,
        n1: Option<NoiseHandle>,
        n2: Option<NoiseHandle>,
    },
    Simplification {
        tolerance: f64,
    },
    SinusDisplacement {
        wavelength: f64,
        amplitude: f64,
        phase_rad: f64,
    },
    PerlinNoise1D {
        noise: NoiseHandle,
        freq: f32,
        amp: f32,
        oct: u32,
        dir: [f64; 2],
    },
    PerlinNoise2D {
        noise: NoiseHandle,
        freq: f32,
        amp: f32,
        oct: u32,
        dir: [f64; 2],
    },
    Offset2D {
        start: f64,
        end: f64,
        xy: [f64; 2],
    },
    Transform2D {
        pivot: i32,
        scale: [f64; 2],
        cos_t: f64,
        sin_t: f64,
        pivot_u: f64,
        pivot_xy: [f64; 2],
    },
    BlueprintCircles {
        turns: i32,
        rand_r: i32,
        rand_c: i32,
    },
    BlueprintEllipses {
        turns: i32,
        rand_r: i32,
        rand_c: i32,
    },
    BlueprintSquares {
        turns: i32,
        bb_len: f64,
        bb_rand: i32,
    },
    RoundCap,
    SquareCap,
    DashedLine {
        pattern: Vec<f64>,
    },
}

impl RustShader {
    pub fn base_thickness(thickness: f64, position: i32, ratio: f64, persp: bool) -> Self {
        let (outer, inner) = match position {
            LS_THICKNESS_CENTER => (thickness * 0.5, thickness - thickness * 0.5),
            LS_THICKNESS_INSIDE => (0.0, thickness),
            LS_THICKNESS_OUTSIDE => (thickness, 0.0),
            LS_THICKNESS_RELATIVE => (thickness * ratio, thickness - thickness * ratio),
            _ => (thickness * 0.5, thickness - thickness * 0.5),
        };
        RustShader::BaseThickness {
            outer,
            inner,
            persp,
        }
    }

    pub fn color_mod(pod: BaFrsModifierPod) -> Self {
        let (n1, n2) = if pod.mod_type == LS_MODIFIER_NOISE {
            (Some(NoiseHandle::new(-1)), Some(NoiseHandle::new(-1)))
        } else {
            (None, None)
        };
        RustShader::ColorMod { pod, n1, n2 }
    }

    pub fn alpha_mod(pod: BaFrsModifierPod) -> Self {
        let (n1, n2) = if pod.mod_type == LS_MODIFIER_NOISE {
            (Some(NoiseHandle::new(-1)), Some(NoiseHandle::new(-1)))
        } else {
            (None, None)
        };
        RustShader::AlphaMod { pod, n1, n2 }
    }

    pub fn thickness_mod(pod: BaFrsModifierPod, persp: bool, position: i32, ratio: f64) -> Self {
        let (n1, n2) = if pod.mod_type == LS_MODIFIER_NOISE {
            (Some(NoiseHandle::new(-1)), Some(NoiseHandle::new(-1)))
        } else {
            (None, None)
        };
        RustShader::ThicknessMod {
            pod,
            persp,
            position,
            ratio,
            n1,
            n2,
        }
    }

    pub fn perlin_1d(freq: f32, amp: f32, oct: u32, angle: f64, seed: i32) -> Self {
        RustShader::PerlinNoise1D {
            noise: NoiseHandle::new(next_seed(seed)),
            freq,
            amp,
            oct,
            dir: [angle.cos(), angle.sin()],
        }
    }

    pub fn perlin_2d(freq: f32, amp: f32, oct: u32, angle: f64, seed: i32) -> Self {
        RustShader::PerlinNoise2D {
            noise: NoiseHandle::new(next_seed(seed)),
            freq,
            amp,
            oct,
            dir: [angle.cos(), angle.sin()],
        }
    }

    pub fn shade(&self, stroke: *mut c_void) {
        match self {
            RustShader::BaseThickness {
                outer,
                inner,
                persp,
            } => {
                let verts = read_verts(stroke);
                for (i, v) in verts.iter().enumerate() {
                    set_thickness_with_orientation(stroke, i as i32, v, *persp, *outer, *inner);
                }
            }
            RustShader::ColorMod { pod, n1, n2 } => shade_color_mod(stroke, pod, n1, n2),
            RustShader::AlphaMod { pod, n1, n2 } => shade_alpha_mod(stroke, pod, n1, n2),
            RustShader::ThicknessMod {
                pod,
                persp,
                position,
                ratio,
                n1,
                n2,
            } => shade_thickness_mod(stroke, pod, *persp, *position, *ratio, n1, n2),
            RustShader::Simplification { tolerance } => {
                let verts = read_verts(stroke);
                if verts.is_empty() {
                    return;
                }
                let pts: Vec<[f64; 2]> = verts.iter().map(|v| v.pt2d).collect();
                let simp = simplify_dp(&pts, *tolerance);
                for (i, p) in simp.iter().enumerate() {
                    unsafe {
                        ba_frs_stroke_set_point(
                            stroke,
                            i as i32,
                            f64::from(p[0] as f32),
                            f64::from(p[1] as f32),
                        );
                    }
                }
                // Match stock Blender's BPy_StrokeVertexIterator quirk in SimplificationShader
                // (parameter_editor.py:587-593): when zip(it, simp) finishes with simp.len() ==
                // verts.len(), StrokeVertexIterator stops at atLast() (not end()) and tuple(it)
                // resets at_start=true, removing the last vertex.
                let remove_from = if simp.len() == verts.len() {
                    verts.len() - 1
                } else {
                    simp.len()
                };
                for i in (remove_from..verts.len()).rev() {
                    unsafe { ba_frs_stroke_remove_at(stroke, i as i32) };
                }
            }
            RustShader::SinusDisplacement {
                wavelength,
                amplitude,
                phase_rad,
            } => {
                if *wavelength == 0.0 {
                    return;
                }
                let verts = read_verts(stroke);
                let normals = stroke_normals(&verts);
                let coeff = (1.0 / *wavelength) * 2.0 * PI;
                let mut dist = 0.0;
                for i in 0..verts.len() {
                    if i > 0 {
                        let dx = (verts[i - 1].pt2d[0] as f32) - (verts[i].pt2d[0] as f32);
                        let dy = (verts[i - 1].pt2d[1] as f32) - (verts[i].pt2d[1] as f32);
                        dist += mathutils_vec2_len(dx, dy);
                    }
                    let c = (dist * coeff + *phase_rad).cos();
                    let n_x = (normals[i][0] as f32) * (*amplitude as f32) * (c as f32);
                    let n_y = (normals[i][1] as f32) * (*amplitude as f32) * (c as f32);
                    let nx = (verts[i].pt2d[0] as f32) + n_x;
                    let ny = (verts[i].pt2d[1] as f32) + n_y;
                    unsafe {
                        ba_frs_stroke_set_point(stroke, i as i32, f64::from(nx), f64::from(ny))
                    };
                }
                unsafe { ba_frs_stroke_update_length(stroke) };
            }
            RustShader::PerlinNoise1D {
                noise,
                freq,
                amp,
                oct,
                dir,
            } => {
                let len = unsafe { ba_frs_stroke_length_2d(stroke) };
                let verts = read_verts(stroke);
                for (i, v) in verts.iter().enumerate() {
                    let arg = (len * f64::from(v.u)) as f32;
                    let nres =
                        f64::from(unsafe { ba_frs_noise_turb1(noise.0, arg, *freq, *amp, *oct) });
                    unsafe {
                        ba_frs_stroke_set_point(
                            stroke,
                            i as i32,
                            v.pt2d[0] + nres * dir[0],
                            v.pt2d[1] + nres * dir[1],
                        );
                    }
                }
                unsafe { ba_frs_stroke_update_length(stroke) };
            }
            RustShader::PerlinNoise2D {
                noise,
                freq,
                amp,
                oct,
                dir,
            } => {
                let verts = read_verts(stroke);
                for (i, v) in verts.iter().enumerate() {
                    let nres = f64::from(unsafe {
                        ba_frs_noise_turb2(
                            noise.0,
                            v.pt2d[0] as f32,
                            v.pt2d[1] as f32,
                            *freq,
                            *amp,
                            *oct,
                        )
                    });
                    unsafe {
                        ba_frs_stroke_set_point(
                            stroke,
                            i as i32,
                            v.pt2d[0] + nres * dir[0],
                            v.pt2d[1] + nres * dir[1],
                        );
                    }
                }
                unsafe { ba_frs_stroke_update_length(stroke) };
            }
            RustShader::Offset2D { start, end, xy } => {
                let verts = read_verts(stroke);
                let normals = stroke_normals(&verts);
                for (i, v) in verts.iter().enumerate() {
                    let a = *start + f64::from(v.u) * (*end - *start);
                    let nx = v.pt2d[0] + normals[i][0] * a + xy[0];
                    let ny = v.pt2d[1] + normals[i][1] * a + xy[1];
                    unsafe { ba_frs_stroke_set_point(stroke, i as i32, nx, ny) };
                }
                unsafe { ba_frs_stroke_update_length(stroke) };
            }
            RustShader::Transform2D {
                pivot,
                scale,
                cos_t,
                sin_t,
                pivot_u,
                pivot_xy,
            } => {
                let verts = read_verts(stroke);
                let n = verts.len();
                if n == 0 {
                    return;
                }
                let piv = match *pivot {
                    LS_PIVOT_START => verts[0].pt2d,
                    LS_PIVOT_END => verts[n - 1].pt2d,
                    LS_PIVOT_CENTER => {
                        let (mut sx, mut sy) = (0.0, 0.0);
                        for v in &verts {
                            sx += v.pt2d[0];
                            sy += v.pt2d[1];
                        }
                        let inv = 1.0 / (n as f64);
                        [sx * inv, sy * inv]
                    }
                    LS_PIVOT_ABSOLUTE => *pivot_xy,
                    LS_PIVOT_PARAM => {
                        if *pivot_u < f64::from(verts[0].u) || n < 2 {
                            verts[0].pt2d
                        } else {
                            let mut prev = &verts[0];
                            let mut cur = &verts[1];
                            for i in 1..n {
                                prev = &verts[i - 1];
                                cur = &verts[i];
                                if *pivot_u < f64::from(cur.u) {
                                    break;
                                }
                            }
                            let du = f64::from(cur.u) - *pivot_u;
                            [
                                cur.pt2d[0] + du * (prev.pt2d[0] - cur.pt2d[0]),
                                cur.pt2d[1] + du * (prev.pt2d[1] - cur.pt2d[1]),
                            ]
                        }
                    }
                    _ => verts[0].pt2d,
                };
                for (i, v) in verts.iter().enumerate() {
                    let px = (v.pt2d[0] - piv[0]) * scale[0];
                    let py = (v.pt2d[1] - piv[1]) * scale[1];
                    let rx = px * cos_t - py * sin_t + piv[0];
                    let ry = px * sin_t + py * cos_t + piv[1];
                    unsafe { ba_frs_stroke_set_point(stroke, i as i32, rx, ry) };
                }
                unsafe { ba_frs_stroke_update_length(stroke) };
            }
            RustShader::BlueprintCircles {
                turns,
                rand_r,
                rand_c,
            } => shade_blueprint_circles(stroke, *turns, *rand_r, *rand_c),
            RustShader::BlueprintEllipses {
                turns,
                rand_r,
                rand_c,
            } => shade_blueprint_ellipses(stroke, *turns, *rand_r, *rand_c),
            RustShader::BlueprintSquares {
                turns,
                bb_len,
                bb_rand,
            } => shade_blueprint_squares(stroke, *turns, *bb_len, *bb_rand),
            RustShader::RoundCap => shade_round_cap(stroke),
            RustShader::SquareCap => shade_square_cap(stroke),
            RustShader::DashedLine { pattern } => shade_dashed_line(stroke, pattern),
        }
    }
}

fn shade_color_mod(
    stroke: *mut c_void,
    pod: &BaFrsModifierPod,
    n1: &Option<NoiseHandle>,
    n2: &Option<NoiseHandle>,
) {
    let verts = read_verts(stroke);
    if verts.is_empty() {
        return;
    }
    let len2d = unsafe { ba_frs_stroke_length_2d(stroke) };
    let apply_t = |i: usize, v: &BaFrsStrokeVertPod, t: f64| {
        let b = eval_color_ramp(pod.color_ramp, t);
        let c = blend_ramp_color(pod.blend, v.color, pod.influence, b);
        unsafe {
            ba_frs_stroke_set_attr(
                stroke,
                i as i32,
                c.as_ptr(),
                KEEP_ALPHA,
                std::ptr::null(),
                -1,
            );
        }
    };
    match pod.mod_type {
        LS_MODIFIER_ALONG_STROKE => {
            for (i, (v, t)) in verts
                .iter()
                .zip(t2d_along_stroke(&verts, len2d))
                .enumerate()
            {
                apply_t(i, v, t);
            }
        }
        LS_MODIFIER_DISTANCE_FROM_CAMERA => {
            let (rmin, rmax) = (f64::from(pod.f[0]), f64::from(pod.f[1]));
            for (i, v) in verts.iter().enumerate() {
                apply_t(i, v, dist_from_camera_t(v, rmin, rmax));
            }
        }
        LS_MODIFIER_DISTANCE_FROM_OBJECT => {
            if pod.has_target == 0 {
                return;
            }
            let loc = [
                f64::from(pod.target_cam_loc[0]),
                f64::from(pod.target_cam_loc[1]),
                f64::from(pod.target_cam_loc[2]),
            ];
            let (rmin, rmax) = (f64::from(pod.f[0]), f64::from(pod.f[1]));
            for (i, v) in verts.iter().enumerate() {
                apply_t(i, v, dist_from_object_t(v, loc, rmin, rmax));
            }
        }
        LS_MODIFIER_MATERIAL => {
            let attr = pod.i[0];
            let use_ramp = (pod.flags & LS_MODIFIER_USE_RAMP) != 0;
            let direct = !use_ramp && matches!(attr, LS_MAT_DIFF | LS_MAT_SPEC | LS_MAT_LINE);
            for (i, v) in verts.iter().enumerate() {
                if v.fedge.is_null() {
                    continue;
                }
                let mut m = BaFrsMaterialPod::default();
                if unsafe { ba_frs_fedge_material(v.fedge, 0, &mut m) } == 0 {
                    continue;
                }
                if direct {
                    let b = match attr {
                        LS_MAT_LINE => [m.line[0], m.line[1], m.line[2]],
                        LS_MAT_DIFF => [m.diffuse[0], m.diffuse[1], m.diffuse[2]],
                        _ => [m.specular[0], m.specular[1], m.specular[2]],
                    };
                    let c = blend_ramp_color(pod.blend, v.color, pod.influence, b);
                    unsafe {
                        ba_frs_stroke_set_attr(
                            stroke,
                            i as i32,
                            c.as_ptr(),
                            KEEP_ALPHA,
                            std::ptr::null(),
                            -1,
                        );
                    }
                } else {
                    apply_t(i, v, material_scalar(&m, attr));
                }
            }
        }
        LS_MODIFIER_TANGENT => {
            let normals = stroke_normals(&verts);
            for (i, (v, n)) in verts.iter().zip(normals.iter()).enumerate() {
                let angle = n[1].atan2(n[0]).abs();
                apply_t(i, v, angle / PI);
            }
        }
        LS_MODIFIER_NOISE => {
            if let (Some(h1), Some(h2)) = (n1, n2) {
                let vals = eval_noise_pair(h1, h2, &verts, len2d, f64::from(pod.f[1]), pod.i[0]);
                for (i, (v, (a, b))) in verts.iter().zip(vals).enumerate() {
                    apply_t(i, v, (a + b).abs());
                }
            }
        }
        LS_MODIFIER_CREASE_ANGLE => {
            let (amin, amax) = (f64::from(pod.f[0]), f64::from(pod.f[1]));
            for (i, v) in verts.iter().enumerate() {
                if let Some(ang) = crease_angle_opt(v) {
                    apply_t(i, v, bounded_interp(amin, amax, ang));
                }
            }
        }
        LS_MODIFIER_CURVATURE_3D => {
            let (cmin, cmax) = (f64::from(pod.f[0]), f64::from(pod.f[1]));
            for (i, v) in verts.iter().enumerate() {
                let t = if v.has_kr != 0 {
                    bounded_interp(cmin, cmax, v.kr.abs())
                } else {
                    0.0
                };
                apply_t(i, v, t);
            }
        }
        _ => {}
    }
}

fn shade_alpha_mod(
    stroke: *mut c_void,
    pod: &BaFrsModifierPod,
    n1: &Option<NoiseHandle>,
    n2: &Option<NoiseHandle>,
) {
    let verts = read_verts(stroke);
    if verts.is_empty() {
        return;
    }
    let len2d = unsafe { ba_frs_stroke_length_2d(stroke) };
    let infl = f64::from(pod.influence);
    let apply_t = |i: usize, v: &BaFrsStrokeVertPod, t: f64| {
        let mapped = eval_mapping(pod.flags, pod.curve, t);
        let a = scalar_blend(pod.blend, infl, f64::from(v.alpha), mapped) as f32;
        unsafe {
            ba_frs_stroke_set_attr(stroke, i as i32, std::ptr::null(), a, std::ptr::null(), -1);
        }
    };
    match pod.mod_type {
        LS_MODIFIER_ALONG_STROKE => {
            for (i, (v, t)) in verts
                .iter()
                .zip(t2d_along_stroke(&verts, len2d))
                .enumerate()
            {
                apply_t(i, v, t);
            }
        }
        LS_MODIFIER_DISTANCE_FROM_CAMERA => {
            let (rmin, rmax) = (f64::from(pod.f[0]), f64::from(pod.f[1]));
            for (i, v) in verts.iter().enumerate() {
                apply_t(i, v, dist_from_camera_t(v, rmin, rmax));
            }
        }
        LS_MODIFIER_DISTANCE_FROM_OBJECT => {
            if pod.has_target == 0 {
                return;
            }
            let loc = [
                f64::from(pod.target_cam_loc[0]),
                f64::from(pod.target_cam_loc[1]),
                f64::from(pod.target_cam_loc[2]),
            ];
            let (rmin, rmax) = (f64::from(pod.f[0]), f64::from(pod.f[1]));
            for (i, v) in verts.iter().enumerate() {
                apply_t(i, v, dist_from_object_t(v, loc, rmin, rmax));
            }
        }
        LS_MODIFIER_MATERIAL => {
            let attr = pod.i[0];
            for (i, v) in verts.iter().enumerate() {
                if v.fedge.is_null() {
                    continue;
                }
                let mut m = BaFrsMaterialPod::default();
                if unsafe { ba_frs_fedge_material(v.fedge, 0, &mut m) } != 0 {
                    apply_t(i, v, material_scalar(&m, attr));
                }
            }
        }
        LS_MODIFIER_TANGENT => {
            let normals = stroke_normals(&verts);
            for (i, (v, n)) in verts.iter().zip(normals.iter()).enumerate() {
                apply_t(i, v, n[1].atan2(n[0]).abs() / PI);
            }
        }
        LS_MODIFIER_NOISE => {
            if let (Some(h1), Some(h2)) = (n1, n2) {
                let vals = eval_noise_pair(h1, h2, &verts, len2d, f64::from(pod.f[1]), pod.i[0]);
                for (i, (v, (a, b))) in verts.iter().zip(vals).enumerate() {
                    apply_t(i, v, (a + b).abs());
                }
            }
        }
        LS_MODIFIER_CREASE_ANGLE => {
            let (amin, amax) = (f64::from(pod.f[0]), f64::from(pod.f[1]));
            for (i, v) in verts.iter().enumerate() {
                if let Some(ang) = crease_angle_opt(v) {
                    apply_t(i, v, bounded_interp(amin, amax, ang));
                }
            }
        }
        LS_MODIFIER_CURVATURE_3D => {
            let (cmin, cmax) = (f64::from(pod.f[0]), f64::from(pod.f[1]));
            for (i, v) in verts.iter().enumerate() {
                let t = if v.has_kr != 0 {
                    bounded_interp(cmin, cmax, v.kr.abs())
                } else {
                    0.0
                };
                apply_t(i, v, t);
            }
        }
        _ => {}
    }
}

fn shade_thickness_mod(
    stroke: *mut c_void,
    pod: &BaFrsModifierPod,
    persp: bool,
    position: i32,
    ratio: f64,
    n1: &Option<NoiseHandle>,
    n2: &Option<NoiseHandle>,
) {
    let verts = read_verts(stroke);
    if verts.is_empty() {
        return;
    }
    let len2d = unsafe { ba_frs_stroke_length_2d(stroke) };
    let infl = f64::from(pod.influence);
    let vmin = f64::from(pod.f[2]);
    let vmax = f64::from(pod.f[3]);
    let vdelta = bounded_delta(vmin, vmax);
    let apply_t = |i: usize, v: &BaFrsStrokeVertPod, t: f64| {
        let mapped = eval_mapping(pod.flags, pod.curve, t);
        let b = vmin + mapped * vdelta;
        blend_thickness_sym(
            stroke, i as i32, v, persp, position, ratio, pod.blend, infl, b,
        );
    };
    match pod.mod_type {
        LS_MODIFIER_ALONG_STROKE => {
            for (i, (v, t)) in verts
                .iter()
                .zip(t2d_along_stroke(&verts, len2d))
                .enumerate()
            {
                apply_t(i, v, t);
            }
        }
        LS_MODIFIER_DISTANCE_FROM_CAMERA => {
            let (rmin, rmax) = (f64::from(pod.f[0]), f64::from(pod.f[1]));
            for (i, v) in verts.iter().enumerate() {
                apply_t(i, v, dist_from_camera_t(v, rmin, rmax));
            }
        }
        LS_MODIFIER_DISTANCE_FROM_OBJECT => {
            if pod.has_target == 0 {
                return;
            }
            let loc = [
                f64::from(pod.target_cam_loc[0]),
                f64::from(pod.target_cam_loc[1]),
                f64::from(pod.target_cam_loc[2]),
            ];
            let (rmin, rmax) = (f64::from(pod.f[0]), f64::from(pod.f[1]));
            for (i, v) in verts.iter().enumerate() {
                apply_t(i, v, dist_from_object_t(v, loc, rmin, rmax));
            }
        }
        LS_MODIFIER_MATERIAL => {
            let attr = pod.i[0];
            for (i, v) in verts.iter().enumerate() {
                if v.fedge.is_null() {
                    continue;
                }
                let mut m = BaFrsMaterialPod::default();
                if unsafe { ba_frs_fedge_material(v.fedge, 0, &mut m) } != 0 {
                    apply_t(i, v, material_scalar(&m, attr));
                }
            }
        }
        LS_MODIFIER_CALLIGRAPHY => {
            let ang = f64::from(pod.f[0]);
            let orient = [ang.cos(), ang.sin()];
            for (i, v) in verts.iter().enumerate() {
                let mut dir = [0.0f64; 2];
                unsafe { ba_frs_stroke_vert_orient2d(stroke, i as i32, dir.as_mut_ptr()) };
                let l = vec2_len(dir[0], dir[1]);
                let b = if l != 0.0 {
                    let dx = dir[0] / l;
                    let dy = dir[1] / l;
                    let fac = (-dy * orient[0] + dx * orient[1]).abs();
                    vmin + fac * vdelta
                } else {
                    vmin
                };
                blend_thickness_sym(
                    stroke, i as i32, v, persp, position, ratio, pod.blend, infl, b,
                );
            }
        }
        LS_MODIFIER_TANGENT => {
            let normals = stroke_normals(&verts);
            for (i, (v, n)) in verts.iter().zip(normals.iter()).enumerate() {
                apply_t(i, v, n[1].atan2(n[0]).abs() / PI);
            }
        }
        LS_MODIFIER_NOISE => {
            if let (Some(h1), Some(h2)) = (n1, n2) {
                let amp = f64::from(pod.f[0]);
                let asym = (pod.flags & LS_THICKNESS_ASYMMETRIC) != 0;
                let vals = eval_noise_pair(h1, h2, &verts, len2d, f64::from(pod.f[1]), pod.i[0]);
                for (i, (v, (nv1, nv2))) in verts.iter().zip(vals).enumerate() {
                    let r = f64::from(v.thickness[0]) + nv2 * amp;
                    let l = f64::from(v.thickness[1]) + nv1 * amp;
                    if asym {
                        blend_thickness_asym(stroke, i as i32, v, persp, pod.blend, infl, r, l);
                    } else {
                        blend_thickness_sym(
                            stroke,
                            i as i32,
                            v,
                            persp,
                            position,
                            ratio,
                            pod.blend,
                            infl,
                            r + l,
                        );
                    }
                }
            }
        }
        LS_MODIFIER_CREASE_ANGLE => {
            let (amin, amax) = (f64::from(pod.f[0]), f64::from(pod.f[1]));
            for (i, v) in verts.iter().enumerate() {
                if let Some(ang) = crease_angle_opt(v) {
                    apply_t(i, v, bounded_interp(amin, amax, ang));
                }
            }
        }
        LS_MODIFIER_CURVATURE_3D => {
            let (cmin, cmax) = (f64::from(pod.f[0]), f64::from(pod.f[1]));
            for (i, v) in verts.iter().enumerate() {
                let t = if v.has_kr != 0 {
                    bounded_interp(cmin, cmax, v.kr.abs())
                } else {
                    0.0
                };
                apply_t(i, v, t);
            }
        }
        _ => {}
    }
}

fn bbox_of_verts(verts: &[BaFrsStrokeVertPod]) -> ([f64; 2], [f64; 2]) {
    let mut min = [f64::INFINITY; 2];
    let mut max = [f64::NEG_INFINITY; 2];
    for v in verts {
        min[0] = min[0].min(v.pt2d[0]);
        min[1] = min[1].min(v.pt2d[1]);
        max[0] = max[0].max(v.pt2d[0]);
        max[1] = max[1].max(v.pt2d[1]);
    }
    (min, max)
}

fn shade_blueprint_circles(stroke: *mut c_void, turns: i32, rand_r: i32, rand_c: i32) {
    let verts = read_verts(stroke);
    if verts.is_empty() || turns <= 0 {
        return;
    }
    let (p_min, p_max) = bbox_of_verts(&verts);
    unsafe { ba_frs_stroke_resample_n(stroke, 32 * turns) };
    let total = unsafe { ba_frs_stroke_len(stroke) };
    let sv_nb = total / turns;
    if sv_nb <= 1 {
        return;
    }
    let mut center = [(p_min[0] + p_max[0]) * 0.5, (p_min[1] + p_max[1]) * 0.5];
    let mut radius = ((center[0] - p_min[0]) + (center[1] - p_min[1])) * 0.5;
    let mut idx = 0i32;
    for _ in 0..turns {
        let prev_r = radius;
        let prev_c = center;
        radius += f64::from(randint_inclusive(rand_r));
        center[0] += f64::from(randint_inclusive(rand_c));
        center[1] += f64::from(randint_inclusive(rand_c));
        for i in 0..sv_nb {
            if idx >= total {
                break;
            }
            let phase = (i as f64) / ((sv_nb - 1) as f64);
            let ang = 2.0 * PI * phase;
            let r = prev_r + (radius - prev_r) * phase;
            let cx = prev_c[0] + (center[0] - prev_c[0]) * phase;
            let cy = prev_c[1] + (center[1] - prev_c[1]) * phase;
            unsafe {
                ba_frs_stroke_set_point(stroke, idx, cx + r * ang.cos(), cy + r * ang.sin());
            }
            idx += 1;
        }
    }
    if idx < total {
        for rm in ((idx + 1)..total).rev() {
            unsafe { ba_frs_stroke_remove_at(stroke, rm) };
        }
    }
    unsafe { ba_frs_stroke_update_length(stroke) };
}

fn shade_blueprint_ellipses(stroke: *mut c_void, turns: i32, rand_r: i32, rand_c: i32) {
    let verts = read_verts(stroke);
    if verts.is_empty() || turns <= 0 {
        return;
    }
    let (p_min, p_max) = bbox_of_verts(&verts);
    unsafe { ba_frs_stroke_resample_n(stroke, 32 * turns) };
    let total = unsafe { ba_frs_stroke_len(stroke) };
    let sv_nb = total / turns;
    if sv_nb <= 1 {
        return;
    }
    let mut center = [(p_min[0] + p_max[0]) * 0.5, (p_min[1] + p_max[1]) * 0.5];
    let mut radius = [center[0] - p_min[0], center[1] - p_min[1]];
    let mut idx = 0i32;
    for _ in 0..turns {
        let prev_r = radius;
        let prev_c = center;
        radius[0] += f64::from(randint_inclusive(rand_r));
        radius[1] += f64::from(randint_inclusive(rand_r));
        center[0] += f64::from(randint_inclusive(rand_c));
        center[1] += f64::from(randint_inclusive(rand_c));
        for i in 0..sv_nb {
            if idx >= total {
                break;
            }
            let phase = (i as f64) / ((sv_nb - 1) as f64);
            let ang = 2.0 * PI * phase;
            let rx = prev_r[0] + (radius[0] - prev_r[0]) * phase;
            let ry = prev_r[1] + (radius[1] - prev_r[1]) * phase;
            let cx = prev_c[0] + (center[0] - prev_c[0]) * phase;
            let cy = prev_c[1] + (center[1] - prev_c[1]) * phase;
            unsafe {
                ba_frs_stroke_set_point(stroke, idx, cx + rx * ang.cos(), cy + ry * ang.sin());
            }
            idx += 1;
        }
    }
    if idx < total {
        for rm in ((idx + 1)..total).rev() {
            unsafe { ba_frs_stroke_remove_at(stroke, rm) };
        }
    }
    unsafe { ba_frs_stroke_update_length(stroke) };
}

fn shade_blueprint_squares(stroke: *mut c_void, turns: i32, bb_len: f64, bb_rand: i32) {
    let verts = read_verts(stroke);
    if verts.is_empty() || turns <= 0 {
        return;
    }
    let (p_min, p_max) = bbox_of_verts(&verts);
    unsafe { ba_frs_stroke_resample_n(stroke, 32 * turns) };
    let total = unsafe { ba_frs_stroke_len(stroke) };
    let num_seg = total / turns;
    let f = num_seg / 4;
    if f <= 1 {
        return;
    }
    let (first, second, third, fourth) = (f, f * 2, f * 3, num_seg);
    let mut pts = [
        [p_min[0] - bb_len, p_min[1]],
        [p_max[0] + bb_len, p_min[1]],
        [p_max[0], p_min[1] - bb_len],
        [p_max[0], p_max[1] + bb_len],
        [p_max[0] + bb_len, p_max[1]],
        [p_min[0] - bb_len, p_max[1]],
        [p_min[0], p_max[1] + bb_len],
        [p_min[0], p_min[1] - bb_len],
    ];
    if bb_rand != 0 {
        let r_big = bb_rand;
        let r_sml = bb_rand / 2;
        for (k, p) in pts.iter_mut().enumerate() {
            let (rx, ry) = if matches!(k, 0 | 1 | 4 | 5) {
                (randint_inclusive(r_big), randint_inclusive(r_sml))
            } else {
                (randint_inclusive(r_sml), randint_inclusive(r_big))
            };
            p[0] += f64::from(rx);
            p[1] += f64::from(ry);
        }
    }
    let vecs = [
        [pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]],
        [pts[3][0] - pts[2][0], pts[3][1] - pts[2][1]],
        [pts[5][0] - pts[4][0], pts[5][1] - pts[4][1]],
        [pts[7][0] - pts[6][0], pts[7][1] - pts[6][1]],
    ];
    let mut idx = 0i32;
    let mut to_remove = Vec::new();
    for _ in 0..turns {
        for i in 0..num_seg {
            if idx >= total {
                break;
            }
            let (px, py, vis) = if i < first {
                let t = (i as f64) / ((first - 1) as f64);
                (
                    pts[0][0] + vecs[0][0] * t,
                    pts[0][1] + vecs[0][1] * t,
                    i != first - 1,
                )
            } else if i < second {
                let t = ((i - first) as f64) / ((second - first - 1) as f64);
                (
                    pts[2][0] + vecs[1][0] * t,
                    pts[2][1] + vecs[1][1] * t,
                    i != second - 1,
                )
            } else if i < third {
                let t = ((i - second) as f64) / ((third - second - 1) as f64);
                (
                    pts[4][0] + vecs[2][0] * t,
                    pts[4][1] + vecs[2][1] * t,
                    i != third - 1,
                )
            } else if i < fourth {
                let t = ((i - third) as f64) / ((fourth - third - 1) as f64);
                (
                    pts[6][0] + vecs[3][0] * t,
                    pts[6][1] + vecs[3][1] * t,
                    i != fourth - 1,
                )
            } else {
                to_remove.push(idx);
                idx += 1;
                continue;
            };
            unsafe {
                ba_frs_stroke_set_point(stroke, idx, px, py);
                ba_frs_stroke_set_attr(
                    stroke,
                    idx,
                    std::ptr::null(),
                    KEEP_ALPHA,
                    std::ptr::null(),
                    if vis { 1 } else { 0 },
                );
            }
            idx += 1;
        }
    }
    if idx < total {
        for rm in (idx + 1)..total {
            to_remove.push(rm);
        }
        to_remove.sort_unstable();
        for &rm in to_remove.iter().rev() {
            unsafe { ba_frs_stroke_remove_at(stroke, rm) };
        }
    }
    unsafe { ba_frs_stroke_update_length(stroke) };
}

fn filtered_stroke_verts(verts: &[BaFrsStrokeVertPod]) -> Vec<BaFrsStrokeVertPod> {
    if verts.is_empty() {
        return Vec::new();
    }
    let mut out = vec![verts[0]];
    for i in 1..verts.len() {
        let d = vec2_len(
            verts[i - 1].pt2d[0] - verts[i].pt2d[0],
            verts[i - 1].pt2d[1] - verts[i].pt2d[1],
        );
        if d > 1e-6 {
            out.push(verts[i]);
        }
    }
    out
}

fn shade_round_cap(stroke: *mut c_void) {
    let raw_verts = read_verts(stroke);
    if raw_verts.len() < 2 {
        return;
    }
    let buffer = filtered_stroke_verts(&raw_verts);
    let nverts = buffer.len() as i32;
    if nverts < 2 {
        return;
    }
    let th_beg = f64::from(raw_verts[0].thickness[0]) + f64::from(raw_verts[0].thickness[1]);
    let nverts_beg = 5i32.max(th_beg as i32);
    let last_raw = &raw_verts[raw_verts.len() - 1];
    let th_end = f64::from(last_raw.thickness[0]) + f64::from(last_raw.thickness[1]);
    let nverts_end = 5i32.max(th_end as i32);
    let total = nverts + nverts_beg + nverts_end;
    unsafe { ba_frs_stroke_resample_n(stroke, total) };
    let actual_len = unsafe { ba_frs_stroke_len(stroke) };
    if actual_len < total {
        return;
    }
    for (i, v) in buffer.iter().enumerate() {
        let idx = nverts_beg + i as i32;
        unsafe {
            ba_frs_stroke_set_point(
                stroke,
                idx,
                f64::from(v.pt2d[0] as f32),
                f64::from(v.pt2d[1] as f32),
            );
            ba_frs_stroke_set_attr(
                stroke,
                idx,
                v.color.as_ptr(),
                v.alpha,
                v.thickness.as_ptr(),
                v.visible,
            );
        }
    }
    // Beginning cap (matching mathutils.Vector normalize_vn_vn arithmetic in freestyle/shaders.py:1349)
    let p = [buffer[0].pt2d[0] as f32, buffer[0].pt2d[1] as f32];
    let q = [buffer[1].pt2d[0] as f32, buffer[1].pt2d[1] as f32];
    let dx = p[0] - q[0];
    let dy = p[1] - q[1];
    let d2 = f64::from(dx) * f64::from(dx) + f64::from(dy) * f64::from(dy);
    let d_beg = if d2 > 1.0e-35 {
        let inv = 1.0f32 / (d2.sqrt() as f32);
        [(dx * inv) * (th_beg as f32), (dy * inv) * (th_beg as f32)]
    } else {
        [0.0f32; 2]
    };
    let inv_beg = 1.0 / f64::from(nverts_beg);
    let attr0 = &buffer[0];
    for step in 0..nverts_beg {
        let t = nverts_beg - step;
        let x = ((t + 1) as f64 * inv_beg).clamp(0.0, 1.0);
        let r = (1.0 - x * x).sqrt();
        let th = [
            (f64::from(attr0.thickness[0]) * r) as f32,
            (f64::from(attr0.thickness[1]) * r) as f32,
        ];
        let px = p[0] + (d_beg[0] * (t as f32)) * (inv_beg as f32);
        let py = p[1] + (d_beg[1] * (t as f32)) * (inv_beg as f32);
        unsafe {
            ba_frs_stroke_set_point(stroke, step, f64::from(px), f64::from(py));
            ba_frs_stroke_set_attr(
                stroke,
                step,
                attr0.color.as_ptr(),
                attr0.alpha,
                th.as_ptr(),
                attr0.visible,
            );
        }
    }
    // End cap
    let p_end = [
        buffer[buffer.len() - 1].pt2d[0] as f32,
        buffer[buffer.len() - 1].pt2d[1] as f32,
    ];
    let q_end = [
        buffer[buffer.len() - 2].pt2d[0] as f32,
        buffer[buffer.len() - 2].pt2d[1] as f32,
    ];
    let dxe = p_end[0] - q_end[0];
    let dye = p_end[1] - q_end[1];
    let d2e = f64::from(dxe) * f64::from(dxe) + f64::from(dye) * f64::from(dye);
    let d_end = if d2e > 1.0e-35 {
        let inv = 1.0f32 / (d2e.sqrt() as f32);
        [(dxe * inv) * (th_end as f32), (dye * inv) * (th_end as f32)]
    } else {
        [0.0f32; 2]
    };
    let inv_end = 1.0 / f64::from(nverts_end);
    let attr_e = &buffer[buffer.len() - 1];
    for step in 0..nverts_end {
        let t = nverts_end - step;
        let idx = actual_len - 1 - step;
        let x = ((t + 1) as f64 * inv_end).clamp(0.0, 1.0);
        let r = (1.0 - x * x).sqrt();
        let th = [
            (f64::from(attr_e.thickness[0]) * r) as f32,
            (f64::from(attr_e.thickness[1]) * r) as f32,
        ];
        let px = p_end[0] + (d_end[0] * (t as f32)) * (inv_end as f32);
        let py = p_end[1] + (d_end[1] * (t as f32)) * (inv_end as f32);
        unsafe {
            ba_frs_stroke_set_point(stroke, idx, f64::from(px), f64::from(py));
            ba_frs_stroke_set_attr(
                stroke,
                idx,
                attr_e.color.as_ptr(),
                attr_e.alpha,
                th.as_ptr(),
                attr_e.visible,
            );
        }
    }
    unsafe { ba_frs_stroke_update_length(stroke) };
}

fn shade_square_cap(stroke: *mut c_void) {
    let raw_verts = read_verts(stroke);
    if raw_verts.len() < 2 {
        return;
    }
    let buffer = filtered_stroke_verts(&raw_verts);
    let nverts = buffer.len() as i32;
    if nverts < 2 {
        return;
    }
    let caplen_beg =
        (f64::from(raw_verts[0].thickness[0]) + f64::from(raw_verts[0].thickness[1])) * 0.5;
    let last_raw = &raw_verts[raw_verts.len() - 1];
    let caplen_end = (f64::from(last_raw.thickness[0]) + f64::from(last_raw.thickness[1])) * 0.5;
    let total = nverts + 2;
    unsafe { ba_frs_stroke_resample_n(stroke, total) };
    let actual_len = unsafe { ba_frs_stroke_len(stroke) };
    if actual_len < total {
        return;
    }
    for (i, v) in buffer.iter().enumerate() {
        let idx = 1 + i as i32;
        unsafe {
            ba_frs_stroke_set_point(
                stroke,
                idx,
                f64::from(v.pt2d[0] as f32),
                f64::from(v.pt2d[1] as f32),
            );
            ba_frs_stroke_set_attr(
                stroke,
                idx,
                v.color.as_ptr(),
                v.alpha,
                v.thickness.as_ptr(),
                v.visible,
            );
        }
    }
    let mut s0 = BaFrsStrokeVertPod::default();
    let mut s_end = BaFrsStrokeVertPod::default();
    unsafe {
        ba_frs_stroke_get_vert(stroke, 0, &mut s0);
        ba_frs_stroke_get_vert(stroke, actual_len - 1, &mut s_end);
    }
    let dx0 = (buffer[0].pt2d[0] as f32) - (buffer[1].pt2d[0] as f32);
    let dy0 = (buffer[0].pt2d[1] as f32) - (buffer[1].pt2d[1] as f32);
    let d2_0 = f64::from(dx0) * f64::from(dx0) + f64::from(dy0) * f64::from(dy0);
    let (off0_x, off0_y) = if d2_0 > 1.0e-35 {
        let inv = 1.0f32 / (d2_0.sqrt() as f32);
        (
            (dx0 * inv) * (caplen_beg as f32),
            (dy0 * inv) * (caplen_beg as f32),
        )
    } else {
        (0.0f32, 0.0f32)
    };
    let attr0 = &buffer[0];
    unsafe {
        ba_frs_stroke_set_point(
            stroke,
            0,
            f64::from((s0.pt2d[0] as f32) + off0_x),
            f64::from((s0.pt2d[1] as f32) + off0_y),
        );
        ba_frs_stroke_set_attr(
            stroke,
            0,
            attr0.color.as_ptr(),
            attr0.alpha,
            attr0.thickness.as_ptr(),
            attr0.visible,
        );
    }
    let last = buffer.len() - 1;
    let dxe = (buffer[last].pt2d[0] as f32) - (buffer[last - 1].pt2d[0] as f32);
    let dye = (buffer[last].pt2d[1] as f32) - (buffer[last - 1].pt2d[1] as f32);
    let d2_e = f64::from(dxe) * f64::from(dxe) + f64::from(dye) * f64::from(dye);
    let (offe_x, offe_y) = if d2_e > 1.0e-35 {
        let inv = 1.0f32 / (d2_e.sqrt() as f32);
        (
            (dxe * inv) * (caplen_end as f32),
            (dye * inv) * (caplen_end as f32),
        )
    } else {
        (0.0f32, 0.0f32)
    };
    let attre = &buffer[last];
    unsafe {
        ba_frs_stroke_set_point(
            stroke,
            actual_len - 1,
            f64::from((s_end.pt2d[0] as f32) + offe_x),
            f64::from((s_end.pt2d[1] as f32) + offe_y),
        );
        ba_frs_stroke_set_attr(
            stroke,
            actual_len - 1,
            attre.color.as_ptr(),
            attre.alpha,
            attre.thickness.as_ptr(),
            attre.visible,
        );
    }
    unsafe { ba_frs_stroke_update_length(stroke) };
}

fn shade_dashed_line(stroke: *mut c_void, pattern: &[f64]) {
    if pattern.is_empty() {
        return;
    }
    let sampling = 1.0f64;
    unsafe { ba_frs_stroke_resample_step(stroke, sampling as f32) };
    let verts = read_verts(stroke);
    let mut start = 0.0f64;
    let mut visible = true;
    let mut pat_idx = 0usize;
    let mut cur_pat = pattern[0];
    for (i, v) in verts.iter().enumerate() {
        let pos = f64::from(v.curv_abscissa);
        if pos - start + sampling > cur_pat {
            start = pos;
            pat_idx = (pat_idx + 1) % pattern.len();
            cur_pat = pattern[pat_idx];
            visible = !visible;
        }
        if !visible {
            unsafe {
                ba_frs_stroke_set_attr(
                    stroke,
                    i as i32,
                    std::ptr::null(),
                    KEEP_ALPHA,
                    std::ptr::null(),
                    0,
                );
            }
        }
    }
}

/// Owned stroke shader handle (either a C++ native shader or a Rust callback shader).
pub enum ShaderHandle {
    Native(*mut c_void),
    Rust {
        raw: *mut c_void,
        _boxed: Box<RustShader>,
    },
}

impl ShaderHandle {
    pub fn native(kind: i32, fargs: [f64; 8], iargs: [i32; 4], ptr: *const c_void) -> Self {
        let raw = unsafe { ba_frs_shader_native(kind, fargs.as_ptr(), iargs.as_ptr(), ptr) };
        ShaderHandle::Native(raw)
    }

    pub fn rust(shader: RustShader) -> Self {
        let mut boxed = Box::new(shader);
        let ctx: *mut RustShader = &mut *boxed;
        let raw = unsafe { ba_frs_shader_cb(rust_shader_trampoline, ctx.cast()) };
        ShaderHandle::Rust { raw, _boxed: boxed }
    }

    pub fn raw(&self) -> *mut c_void {
        match self {
            ShaderHandle::Native(p) => *p,
            ShaderHandle::Rust { raw, .. } => *raw,
        }
    }
}

impl Drop for ShaderHandle {
    fn drop(&mut self) {
        let p = self.raw();
        if !p.is_null() {
            unsafe { ba_frs_shader_free(p) };
        }
    }
}

unsafe extern "C" fn rust_shader_trampoline(ctx: *mut c_void, stroke: *mut c_void) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let sh = unsafe { &*(ctx as *const RustShader) };
        sh.shade(stroke);
        0
    }))
    .unwrap_or(-1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_blend_all_modes() {
        assert!((scalar_blend(LS_VALUE_BLEND, 0.5, 2.0, 6.0) - 4.0).abs() < 1e-12);
        assert!((scalar_blend(LS_VALUE_ADD, 0.5, 2.0, 6.0) - 5.0).abs() < 1e-12);
        assert!((scalar_blend(LS_VALUE_MULT, 0.5, 2.0, 6.0) - 7.0).abs() < 1e-12);
        assert!((scalar_blend(LS_VALUE_SUB, 0.5, 6.0, 2.0) - 5.0).abs() < 1e-12);
        assert!((scalar_blend(LS_VALUE_DIV, 0.5, 8.0, 2.0) - 6.0).abs() < 1e-12);
        assert!((scalar_blend(LS_VALUE_DIV, 0.5, 8.0, 0.0) - 8.0).abs() < 1e-12);
        assert!((scalar_blend(LS_VALUE_DIFF, 0.5, 2.0, 6.0) - 3.0).abs() < 1e-12);
        assert!((scalar_blend(LS_VALUE_MIN, 0.5, 4.0, 6.0) - 3.0).abs() < 1e-12);
        assert!((scalar_blend(LS_VALUE_MAX, 0.5, 2.0, 6.0) - 3.0).abs() < 1e-12);
    }

    #[test]
    fn douglas_peucker_matches_stock() {
        let pts = [[0.0, 0.0], [1.0, 0.05], [2.0, 0.0], [3.0, 2.0], [4.0, 0.0]];
        let simp = simplify_dp(&pts, 0.1);
        assert_eq!(simp, vec![[0.0, 0.0], [2.0, 0.0], [3.0, 2.0], [4.0, 0.0]]);
    }

    #[test]
    fn bounded_interp_clamps() {
        assert!((bounded_interp(2.0, 6.0, 0.0) - 0.0).abs() < 1e-12);
        assert!((bounded_interp(2.0, 6.0, 4.0) - 0.5).abs() < 1e-12);
        assert!((bounded_interp(2.0, 6.0, 9.0) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn normals_follow_ortho_v2_sign() {
        let v0 = BaFrsStrokeVertPod {
            pt2d: [0.0, 0.0],
            ..Default::default()
        };
        let v1 = BaFrsStrokeVertPod {
            pt2d: [10.0, 0.0],
            ..Default::default()
        };
        let norms = stroke_normals(&[v0, v1]);
        assert!((norms[0][0] - 0.0).abs() < 1e-12);
        assert!((norms[0][1] - 1.0).abs() < 1e-12);
    }
}
