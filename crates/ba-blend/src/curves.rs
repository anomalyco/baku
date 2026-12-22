//! Native tessellation of legacy Curve data-blocks (Poly, Bezier and NURBS splines).
//!
//! Geometry follows Blender's legacy curve evaluator: splines are sampled at
//! their U resolution, non-beveled curves become loose polylines, and beveled or
//! extruded curves sweep the round bevel profile along the sampled path.

use crate::mesh::{Float2Attribute, Mesh, MeshDomain};
use crate::{Blend, Endian, Value};
use std::collections::HashMap;
use std::sync::Arc;

const CU_3D: i64 = 1 << 0;
const CU_FRONT: i64 = 1 << 1;
const CU_BACK: i64 = 1 << 2;
const CU_PATH_RADIUS: i64 = 1 << 12;
const CU_FILL_CAPS: i64 = 1 << 14;

const CU_NURB_CYCLIC: i64 = 1 << 0;
const CU_NURB_ENDPOINT: i64 = 1 << 1;
const CU_NURB_BEZIER: i64 = 1 << 2;

const CU_SMOOTH: i64 = 1 << 0;

const CU_TWIST_MINIMUM: i64 = 3;
const CU_TWIST_TANGENT: i64 = 4;

const CU_BEV_MODE_ROUND: i64 = 0;
const CU_BEVFAC_MAP_RESOLU: i64 = 0;
const CU_BEVFAC_MAP_SEGMENT: i64 = 1;
const CU_BEVFAC_MAP_SPLINE: i64 = 2;
const CU_POLY: i64 = 0;
const CU_BEZIER: i64 = 1;
const CU_NURBS: i64 = 4;
const HD_VECT: i64 = 2;

const DL_FRONT_CURVE: u32 = 1 << 0;
const DL_BACK_CURVE: u32 = 1 << 1;
const DL_CYCL_U: u32 = 1 << 2;
const DL_CYCL_V: u32 = 1 << 3;
const DL_REVERSED: u32 = 1 << 4;

/// Tessellate the legacy Curve data-block `old` into an owned polygon mesh.
/// Returns None when `old` is not a Curve or the result would exceed safety bounds.
pub fn tessellate(file: &Blend<'_>, old: u64) -> Option<Mesh> {
    let cu = file.get(old)?;
    if cu.ty() != "Curve" {
        return None;
    }
    let cu_flag = int_field(cu, &["flag"], 0);
    let cu_3d = cu_flag & CU_3D != 0;
    let extrude = float_field(cu, &["extrude", "ext1"], 0.0);
    let bevel = float_field(cu, &["bevel_radius", "bevel_depth", "ext2"], 0.0);
    let offset = float_field(cu, &["offset", "width"], 1.0);
    let bevel_mode = int_field(cu, &["bevel_mode"], CU_BEV_MODE_ROUND);
    let bevresol = i32::try_from(int_field(cu, &["bevresol"], 4).max(0)).ok()?;
    let resolu_ren = int_field(cu, &["resolu_ren"], 0);
    let twist_mode = int_field(cu, &["twist_mode"], CU_TWIST_MINIMUM);
    let twist_smooth = float_field(cu, &["twist_smooth"], 0.0);
    let do_radius = cu_flag & (CU_PATH_RADIUS | CU_3D) != 0 || extrude != 0.0 || bevel != 0.0;
    let file_ver = (
        file.header().version,
        file.ids("GLOB")
            .next()
            .map_or(0, |g| int_field(g, &["subversionfile"], 0)),
    );
    let (mut bevfac1, mut bevfac2) = if cu.field("bevfac2").is_some() {
        (
            float_field(cu, &["bevfac1"], 0.0).clamp(0.0, 1.0),
            float_field(cu, &["bevfac2"], 1.0).clamp(0.0, 1.0),
        )
    } else {
        (0.0, 1.0)
    };
    if file_ver < (263, 4) && bevfac2 == 0.0 {
        bevfac1 = 0.0;
        bevfac2 = 1.0;
    }
    let bevfac1_mapping = int_field(cu, &["bevfac1_mapping"], CU_BEVFAC_MAP_RESOLU);
    let bevfac2_mapping = int_field(cu, &["bevfac2_mapping"], CU_BEVFAC_MAP_RESOLU);

    let bevel_shapes = if bevel_mode == CU_BEV_MODE_ROUND {
        make_bevel_shapes(extrude, bevel, bevresol, cu_flag)
    } else {
        Vec::new()
    };

    let mut nurbs = Vec::new();
    for n in cu.list("nurb") {
        if let Some(spec) = read_nurb(n, resolu_ren) {
            nurbs.push(spec);
        }
    }
    if nurbs.is_empty() {
        return Some(Mesh::default());
    }

    let mut disp = Vec::new();
    let is_filled_2d = !cu_3d && (cu_flag & (CU_FRONT | CU_BACK)) != 0;

    if bevel_shapes.is_empty() && offset == 1.0 {
        for spec in &nurbs {
            if let Some(dl) = wire_displist(spec)? {
                disp.push(dl);
            }
        }
    } else if bevel_shapes.is_empty() {
        // Width correction only: offset the sampled path along its 2D cosine.
        for spec in &nurbs {
            let Some(Some((mut bl, cyclic))) =
                make_bev_list(spec, cu_3d, do_radius, twist_mode, twist_smooth)
            else {
                continue;
            };
            if bl.is_empty() {
                continue;
            }
            orient_2d_or_3d(
                &mut bl,
                cyclic,
                cu_3d,
                twist_mode,
                twist_smooth,
                spec.resolution,
            );
            let widfac = offset - 1.0;
            let mut verts = Vec::with_capacity(bl.len());
            for p in &bl {
                verts.push([
                    p.vec[0] + widfac * p.sina,
                    p.vec[1] + widfac * p.cosa,
                    p.vec[2],
                ]);
            }
            let kind = if cyclic { Kind::Poly } else { Kind::Segm };
            let dl = DispList {
                kind,
                verts,
                parts: 1,
                nr: bl.len(),
                flags: if cyclic {
                    0
                } else {
                    DL_FRONT_CURVE | DL_BACK_CURVE
                },
                col: spec.mat_nr,
                rt: spec.flag,
                tris: Vec::new(),
            };
            disp.push(dl);
        }
    } else {
        let mut bevel_lists: Vec<(usize, Vec<BevPoint>, bool)> = Vec::new();
        for (idx, spec) in nurbs.iter().enumerate() {
            let Some(Some((bl, cyclic))) =
                make_bev_list(spec, cu_3d, do_radius, twist_mode, twist_smooth)
            else {
                continue;
            };
            if !bl.is_empty() {
                bevel_lists.push((idx, bl, cyclic));
            }
        }
        let reversed_flags = if cu_3d {
            vec![false; bevel_lists.len()]
        } else {
            apply_2d_winding(&mut bevel_lists, &nurbs)
        };
        for (list_idx, (nurb_idx, mut bl, cyclic)) in bevel_lists.into_iter().enumerate() {
            let spec = &nurbs[nurb_idx];
            let reversed = reversed_flags.get(list_idx).copied().unwrap_or(false);
            orient_2d_or_3d(
                &mut bl,
                cyclic,
                cu_3d,
                twist_mode,
                twist_smooth,
                spec.resolution,
            );
            let widfac = offset - 1.0;
            let (start, first_blend, steps, last_blend) = if cyclic {
                (0usize, 1.0f32, bl.len(), 1.0f32)
            } else {
                if (bevfac2 - bevfac1).abs() < f32::EPSILON {
                    continue;
                }
                calc_bevfac_mapping(
                    &bl,
                    spec,
                    bevfac1,
                    bevfac2,
                    bevfac1_mapping,
                    bevfac2_mapping,
                )
            };
            let nr = bl.len();
            for shape in &bevel_shapes {
                let prof_n = shape.pts.len();
                if prof_n == 0 || steps == 0 {
                    continue;
                }
                let total = steps.checked_mul(prof_n)?;
                i32::try_from(total).ok()?;
                let mut verts = Vec::new();
                verts.try_reserve_exact(total).ok()?;
                for a in 0..steps {
                    let i = start + a;
                    let p = &bl[i];
                    let radius_factor = p.radius;
                    let (nbevp, bev_blend) = if a == 0 && i + 1 < nr {
                        (Some(&bl[i + 1]), 1.0 - first_blend)
                    } else if a + 1 == steps && i > 0 {
                        (Some(&bl[i - 1]), 1.0 - last_blend)
                    } else {
                        (None, 0.0)
                    };
                    let base_vec = match nbevp {
                        Some(nb) => [
                            p.vec[0] + (nb.vec[0] - p.vec[0]) * bev_blend,
                            p.vec[1] + (nb.vec[1] - p.vec[1]) * bev_blend,
                            p.vec[2] + (nb.vec[2] - p.vec[2]) * bev_blend,
                        ],
                        None => p.vec,
                    };
                    if cu_3d {
                        let q = match nbevp {
                            Some(nb) => qt_slerp(p.quat, nb.quat, bev_blend),
                            None => p.quat,
                        };
                        for fp in &shape.pts {
                            let v = qt_mul_vec(q, [fp[1] + widfac, fp[2], 0.0]);
                            verts.push([
                                base_vec[0] + radius_factor * v[0],
                                base_vec[1] + radius_factor * v[1],
                                base_vec[2] + radius_factor * v[2],
                            ]);
                        }
                    } else {
                        let (sina, cosa) = match nbevp {
                            Some(nb) => (
                                nb.sina * bev_blend + p.sina * (1.0 - bev_blend),
                                nb.cosa * bev_blend + p.cosa * (1.0 - bev_blend),
                            ),
                            None => (p.sina, p.cosa),
                        };
                        for fp in &shape.pts {
                            let r = radius_factor * (widfac + fp[1]);
                            verts.push([
                                base_vec[0] + r * sina,
                                base_vec[1] + r * cosa,
                                base_vec[2] + radius_factor * fp[2],
                            ]);
                        }
                    }
                }
                let mut flags = shape.flags & (DL_FRONT_CURVE | DL_BACK_CURVE);
                if shape.poly {
                    flags |= DL_CYCL_U;
                }
                if cyclic && steps > 2 {
                    flags |= DL_CYCL_V;
                }
                if reversed {
                    flags |= DL_REVERSED;
                }
                let mut tris = Vec::new();
                // A round profile is convex. Share the end rings with the
                // caps rather than duplicating their vertices in a second
                // display list. Opposite end rings have opposite winding.
                if cu_flag & CU_FILL_CAPS != 0 && shape.poly && !cyclic && steps >= 2 {
                    let top = ((steps - 1) * prof_n) as i32;
                    for i in 1..prof_n as i32 - 1 {
                        tris.push([0, i + 1, i]);
                        tris.push([top, top + i, top + i + 1]);
                    }
                }
                let dl = DispList {
                    kind: Kind::Surf,
                    verts,
                    parts: steps,
                    nr: prof_n,
                    flags,
                    col: spec.mat_nr,
                    rt: spec.flag,
                    tris,
                };
                disp.push(dl);
            }
        }
    }

    if is_filled_2d {
        fill_2d_disp(&mut disp, cu_flag)?;
    }

    disp_to_mesh(disp).map(|mut mesh| {
        if cu.field("totcol").is_some() {
            let last = cu
                .int("totcol")
                .saturating_sub(1)
                .clamp(0, i64::from(i32::MAX)) as i32;
            for index in &mut mesh.material_indices {
                *index = (*index).clamp(0, last);
            }
        }
        mesh.old = old;
        mesh
    })
}

// ---------------------------------------------------------------------------
// Data parsing
// ---------------------------------------------------------------------------

fn int_field(v: Value<'_>, names: &[&str], default: i64) -> i64 {
    for &name in names {
        if v.field(name).is_some() {
            return v.int(name);
        }
    }
    default
}

fn float_field(v: Value<'_>, names: &[&str], default: f32) -> f32 {
    for &name in names {
        if v.field(name).is_some() {
            return v.float(name);
        }
    }
    default
}

fn read_f32(endian: Endian, bytes: &[u8], index: usize) -> Option<f32> {
    let start = index.checked_mul(4)?;
    let chunk: [u8; 4] = bytes.get(start..start + 4)?.try_into().ok()?;
    Some(endian.f32(chunk))
}

#[derive(Clone, Copy, Default)]
struct BPointData {
    vec: [f32; 4],
    tilt: f32,
    radius: f32,
}

#[derive(Clone, Copy, Default)]
struct BezData {
    vec: [[f32; 3]; 3],
    tilt: f32,
    radius: f32,
    h1: i64,
    h2: i64,
}

#[derive(Clone)]
enum NurbKind {
    Poly(Vec<BPointData>),
    Bezier(Vec<BezData>),
    Nurbs {
        points: Vec<BPointData>,
        order: i32,
        knots: Vec<f32>,
    },
}

#[derive(Clone)]
struct NurbSpec {
    kind: NurbKind,
    pntsu: usize,
    resolution: i32,
    mat_nr: i32,
    flag: i64,
    cyclic: bool,
    tilt_interp: i64,
    radius_interp: i64,
    charidx: i32,
}

fn read_nurb(n: Value<'_>, resolu_ren: i64) -> Option<NurbSpec> {
    let ty = int_field(n, &["type"], -1);
    let pntsu = int_field(n, &["pntsu"], 0);
    let pntsv = int_field(n, &["pntsv"], 1);
    if pntsu < 2 || (pntsv > 1 && ty == CU_NURBS) {
        return None;
    }
    let pntsu = usize::try_from(pntsu).ok()?;
    let flagu = int_field(n, &["flagu"], 0);
    let cyclic = flagu & CU_NURB_CYCLIC != 0;
    let mat_nr = int_field(n, &["mat_nr"], 0).clamp(-32768, 32767) as i32;
    let mat_nr = mat_nr.max(0);
    let flag = int_field(n, &["flag"], 0);
    let tilt_interp = int_field(n, &["tilt_interp"], 0);
    let radius_interp = int_field(n, &["radius_interp"], 0);
    let charidx = int_field(n, &["charidx"], 0).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
    let mut resolu = int_field(n, &["resolu"], 12);
    if resolu_ren != 0 {
        resolu = resolu_ren;
    }
    if resolu <= 0 {
        return None;
    }
    let orderu = int_field(n, &["orderu"], 0);

    let kind = match ty {
        CU_POLY => {
            let mut pts = Vec::new();
            pts.try_reserve_exact(pntsu).ok()?;
            for v in n.array("bp").take(pntsu) {
                let vec = v.floats::<4>("vec");
                if vec.iter().any(|x| !x.is_finite()) {
                    return None;
                }
                pts.push(BPointData {
                    vec,
                    tilt: float_field(v, &["tilt", "alfa"], 0.),
                    radius: v.float("radius"),
                });
            }
            if pts.len() != pntsu {
                return None;
            }
            NurbKind::Poly(pts)
        }
        CU_BEZIER => {
            let mut pts = Vec::new();
            pts.try_reserve_exact(pntsu).ok()?;
            for v in n.array("bezt").take(pntsu) {
                let raw = v.floats::<9>("vec");
                if raw.iter().any(|x| !x.is_finite()) {
                    return None;
                }
                pts.push(BezData {
                    vec: [
                        [raw[0], raw[1], raw[2]],
                        [raw[3], raw[4], raw[5]],
                        [raw[6], raw[7], raw[8]],
                    ],
                    tilt: float_field(v, &["tilt", "alfa"], 0.),
                    radius: v.float("radius"),
                    h1: v.int("h1"),
                    h2: v.int("h2"),
                });
            }
            if pts.len() != pntsu {
                return None;
            }
            NurbKind::Bezier(pts)
        }
        CU_NURBS => {
            let order = orderu;
            if !(2..=64).contains(&order) || pntsu < order as usize {
                return None;
            }
            let order = order as i32;
            if flagu & CU_NURB_BEZIER != 0 {
                if cyclic {
                    let rem = pntsu % (order as usize - 1);
                    if rem != 0 {
                        return None;
                    }
                } else if flagu & CU_NURB_ENDPOINT == 0 && pntsu <= order as usize {
                    return None;
                }
            }
            let mut pts = Vec::new();
            pts.try_reserve_exact(pntsu).ok()?;
            for v in n.array("bp").take(pntsu) {
                let vec = v.floats::<4>("vec");
                if vec.iter().any(|x| !x.is_finite()) {
                    return None;
                }
                pts.push(BPointData {
                    vec,
                    tilt: float_field(v, &["tilt", "alfa"], 0.),
                    radius: v.float("radius"),
                });
            }
            if pts.len() != pntsu {
                return None;
            }
            let knot_count = pntsu.checked_add(order as usize)?.checked_add(if cyclic {
                order as usize - 1
            } else {
                0
            })?;
            let mut knots = vec![0.0f32; knot_count + 1];
            let mut loaded = false;
            if let Some(data) = n.data("knotsu")
                && data.len() >= knot_count * 4
            {
                loaded = true;
                for (i, slot) in knots.iter_mut().take(knot_count).enumerate() {
                    *slot = read_f32(n.header().endian, data, i)?;
                }
            }
            if !loaded {
                calc_knots(&mut knots, pntsu, order, flagu);
            }
            NurbKind::Nurbs {
                points: pts,
                order,
                knots,
            }
        }
        _ => return None,
    };
    Some(NurbSpec {
        kind,
        pntsu,
        resolution: i32::try_from(resolu).ok()?,
        mat_nr,
        flag,
        cyclic,
        tilt_interp,
        radius_interp,
        charidx,
    })
}

fn calc_knots(knots: &mut [f32], pnts: usize, order: i32, flag: i64) {
    let cyclic = flag & CU_NURB_CYCLIC != 0;
    let bezier = flag & CU_NURB_BEZIER != 0;
    let endpoint = flag & CU_NURB_ENDPOINT != 0;
    let order_i = order;
    let repeat_inner = if bezier { order_i - 1 } else { 1 };
    let head = if endpoint {
        order_i - if cyclic { 1 } else { 0 }
    } else if bezier {
        2.min(repeat_inner)
    } else {
        1
    };
    let tail = if cyclic {
        2 * order_i - 1
    } else if endpoint {
        order_i
    } else {
        0
    };
    let knot_count = pnts + order_i as usize + if cyclic { order_i as usize - 1 } else { 0 };
    if knots.len() <= knot_count {
        return;
    }
    let mut r = head;
    let mut current = 0.0f32;
    let offset = if endpoint && cyclic { 1 } else { 0 };
    if offset != 0 {
        knots[0] = current;
        current += 1.0;
    }
    let start = offset as usize;
    let count = knot_count.saturating_sub(tail as usize + offset as usize);
    for knot in &mut knots[start..start + count] {
        *knot = current;
        r -= 1;
        if r == 0 {
            current += 1.0;
            r = repeat_inner;
        }
    }
    let tail_index = knot_count.saturating_sub(tail as usize);
    for i in 0..tail as usize {
        if tail_index + i < knot_count && i < knots.len() {
            knots[tail_index + i] = current + (knots[i] - knots[0]);
        }
    }
}

// ---------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------

fn our_forward_diff(q0: f32, q1: f32, q2: f32, q3: f32, it: usize) -> Vec<f32> {
    let f = it as f32;
    let rt0 = q0;
    let rt1 = 3.0 * (q1 - q0) / f;
    let f2 = f * f;
    let rt2 = 3.0 * (q0 - 2.0 * q1 + q2) / f2;
    let f3 = f2 * f;
    let rt3 = (q3 - q0 + 3.0 * (q1 - q2)) / f3;
    let mut c0 = rt0;
    let mut c1 = rt1 + rt2 + rt3;
    let mut c2 = 2.0 * rt2 + 6.0 * rt3;
    let c3 = 6.0 * rt3;
    let mut out = Vec::with_capacity(it + 1);
    for _ in 0..=it {
        out.push(c0);
        c0 += c1;
        c1 += c2;
        c2 += c3;
    }
    out
}

fn forward_diff_vec(
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    d: [f32; 3],
    it: usize,
) -> Vec<[f32; 3]> {
    let xs = our_forward_diff(a[0], b[0], c[0], d[0], it);
    let ys = our_forward_diff(a[1], b[1], c[1], d[1], it);
    let zs = our_forward_diff(a[2], b[2], c[2], d[2], it);
    (0..xs.len()).map(|i| [xs[i], ys[i], zs[i]]).collect()
}

fn key_weights(t: f32, ty: i64) -> [f32; 4] {
    match ty {
        1 => {
            let t2 = t * t;
            let t3 = t2 * t;
            let fc = 0.71;
            [
                -fc * t3 + 2.0 * fc * t2 - fc * t,
                (2.0 - fc) * t3 + (fc - 3.0) * t2 + 1.0,
                (fc - 2.0) * t3 + (3.0 - 2.0 * fc) * t2 + fc * t,
                fc * t3 - fc * t2,
            ]
        }
        2 => {
            let t2 = t * t;
            let t3 = t2 * t;
            [
                -0.16666666 * t3 + 0.5 * t2 - 0.5 * t + 0.16666666,
                0.5 * t3 - t2 + 0.666_666_7,
                -0.5 * t3 + 0.5 * t2 + 0.5 * t + 0.16666666,
                0.16666666 * t3,
            ]
        }
        _ => [0.0, -t + 1.0, t, 0.0],
    }
}

fn bez_tilt_radius(
    pts: &[BezData],
    prev: usize,
    curr: usize,
    spec: &NurbSpec,
    resolu: usize,
    do_tilt: bool,
    do_radius: bool,
) -> Vec<(f32, f32)> {
    let (cyclic, tilt_interp, radius_interp) = (spec.cyclic, spec.tilt_interp, spec.radius_interp);
    let last = pts.len() - 1;
    let pprev = if prev == 0 {
        if cyclic { last } else { prev }
    } else {
        prev - 1
    };
    let next = if curr == last {
        if cyclic { 0 } else { curr }
    } else {
        curr + 1
    };
    let p0 = pts[pprev];
    let p1 = pts[prev];
    let p2 = pts[curr];
    let p3 = pts[next];
    let mut out = Vec::with_capacity(resolu);
    let dfac = 1.0 / resolu as f32;
    let mut fac = 0.0f32;
    for _ in 0..resolu {
        let tilt = if do_tilt {
            let val = if tilt_interp == 3 {
                p1.tilt + (p2.tilt - p1.tilt) * (3.0 * fac * fac - 2.0 * fac * fac * fac)
            } else {
                let w = key_weights(fac, tilt_interp);
                w[0] * p0.tilt + w[1] * p1.tilt + w[2] * p2.tilt + w[3] * p3.tilt
            };
            if val.is_finite() { val } else { p1.tilt }
        } else {
            0.0
        };
        let radius = if do_radius {
            let val = if radius_interp == 3 {
                p1.radius + (p2.radius - p1.radius) * (3.0 * fac * fac - 2.0 * fac * fac * fac)
            } else {
                let w = key_weights(fac, radius_interp);
                w[0] * p0.radius + w[1] * p1.radius + w[2] * p2.radius + w[3] * p3.radius
            };
            if val.is_finite() { val } else { p1.radius }
        } else {
            0.0
        };
        out.push((tilt, radius));
        fac += dfac;
    }
    out
}

fn basis_nurb(
    t: f32,
    order: usize,
    pnts: usize,
    knots: &[f32],
    basis: &mut [f32],
) -> (usize, usize) {
    let orderpluspnts = order + pnts;
    let opp2 = orderpluspnts - 1;
    let mut t = t;
    if t < knots[0] {
        t = knots[0];
    } else if t > knots[opp2] {
        t = knots[opp2];
    }
    let o2 = order + 1;
    let mut i1 = 0usize;
    let mut i2 = 0usize;
    basis[..opp2].fill(0.);
    let mut i = 0usize;
    while i < opp2 {
        if knots[i] != knots[i + 1] && t >= knots[i] && t <= knots[i + 1] {
            basis[i] = 1.0;
            i1 = i.saturating_sub(o2);
            i2 = i;
            i += 1;
            while i < opp2 {
                basis[i] = 0.0;
                i += 1;
            }
            break;
        }
        basis[i] = 0.0;
        i += 1;
    }
    if i < basis.len() {
        basis[i] = 0.0;
    }
    for j in 2..=order {
        if i2 + j >= orderpluspnts {
            i2 = opp2 - j;
        }
        if i1 > i2 {
            continue;
        }
        for k in i1..=i2 {
            let d = if basis[k] != 0.0 && k + j - 1 < knots.len() && knots[k + j - 1] != knots[k] {
                ((t - knots[k]) * basis[k]) / (knots[k + j - 1] - knots[k])
            } else {
                0.0
            };
            let e = if basis[k + 1] != 0.0 && k + j < knots.len() && knots[k + j] != knots[k + 1] {
                ((knots[k + j] - t) * basis[k + 1]) / (knots[k + j] - knots[k + 1])
            } else {
                0.0
            };
            basis[k] = d + e;
        }
    }
    let mut start = usize::MAX;
    let mut end = 0usize;
    for (k, &value) in basis.iter().enumerate().take(i2 + 1).skip(i1) {
        if value > 0.0 {
            end = k;
            if start == usize::MAX {
                start = k;
            }
        }
    }
    (start, end)
}

fn nurb_make_curve(spec: &NurbSpec, resolu: usize) -> Option<Vec<BevPoint>> {
    let NurbKind::Nurbs {
        points,
        order,
        knots,
    } = &spec.kind
    else {
        return None;
    };
    let pntsu = points.len();
    let order_u = *order as usize;
    if order_u < 2 || order_u > pntsu || knots.len() < pntsu + order_u {
        return None;
    }
    let cyclic = spec.cyclic;
    let segcount = if cyclic { pntsu } else { pntsu - 1 };
    let total = resolu.checked_mul(segcount)?;
    if total == 0 || i32::try_from(total).is_err() {
        return None;
    }
    let ustart = knots[order_u - 1];
    let uend = if cyclic {
        knots.get(pntsu + order_u - 1).copied()?
    } else {
        knots.get(pntsu).copied()?
    };
    let denom = (total as f32) - if cyclic { 0.0 } else { 1.0 };
    if denom == 0.0 {
        return None;
    }
    let ustep = (uend - ustart) / denom;
    let cycl = if cyclic { order_u - 1 } else { 0 };
    let pnts_param = pntsu + cycl;
    let mut basis = vec![0.0f32; knots.len() + 1];
    let mut out = Vec::new();
    out.try_reserve_exact(total).ok()?;
    let mut u = ustart;
    for _ in 0..total {
        let (istart, iend) = basis_nurb(u, order_u, pnts_param, knots, &mut basis);
        let mut weights: Vec<(usize, f32)> = Vec::new();
        weights.try_reserve(iend.saturating_sub(istart) + 1).ok()?;
        let mut sumdiv = 0.0f32;
        if iend >= istart {
            for (idx, &value) in basis.iter().enumerate().take(iend + 1).skip(istart) {
                let bp_idx = idx % pntsu;
                let bp = points.get(bp_idx)?;
                let w = value * bp.vec[3];
                weights.push((idx, w));
                sumdiv += w;
            }
        }
        if sumdiv != 0.0 && (sumdiv - 1.0).abs() > 1e-6 {
            for (_, w) in &mut weights {
                *w /= sumdiv;
            }
        }
        let mut coord = [0.0f32; 3];
        let mut tilt = 0.0f32;
        let mut radius = 0.0f32;
        for (idx, w) in weights {
            if w == 0.0 {
                continue;
            }
            let bp_idx = idx % pntsu;
            let bp = points.get(bp_idx)?;
            coord[0] += w * bp.vec[0];
            coord[1] += w * bp.vec[1];
            coord[2] += w * bp.vec[2];
            tilt += w * bp.tilt;
            radius += w * bp.radius;
        }
        if coord.iter().any(|x| !x.is_finite()) {
            return None;
        }
        out.push(BevPoint {
            vec: coord,
            tilt,
            radius,
            ..Default::default()
        });
        u += ustep;
    }
    Some(out)
}

fn bezier_bev_list(
    spec: &NurbSpec,
    resolu: usize,
    do_tilt: bool,
    do_radius: bool,
) -> Option<Vec<BevPoint>> {
    let NurbKind::Bezier(pts) = &spec.kind else {
        return None;
    };
    let n = pts.len();
    let cyclic = spec.cyclic;
    let segcount = if cyclic { n } else { n - 1 };
    let mut out = Vec::new();
    out.try_reserve(segcount.saturating_mul(resolu)).ok()?;
    let prev0 = if cyclic { n - 1 } else { 0 };
    let initial_dir = v_norm(v_sub(pts[prev0].vec[2], pts[prev0].vec[1]));
    let mut prev = prev0;
    let mut curr = if cyclic { 0 } else { 1 };
    for _ in 0..segcount {
        let a = pts[prev];
        let b = pts[curr];
        if a.h2 == HD_VECT && b.h1 == HD_VECT {
            out.push(BevPoint {
                vec: a.vec[1],
                tilt: if do_tilt { a.tilt } else { 0.0 },
                radius: if do_radius { a.radius } else { 0.0 },
                ..Default::default()
            });
        } else {
            let sampled = forward_diff_vec(a.vec[1], a.vec[2], b.vec[0], b.vec[1], resolu);
            let tr = bez_tilt_radius(pts, prev, curr, spec, resolu, do_tilt, do_radius);
            for i in 0..resolu {
                out.push(BevPoint {
                    vec: sampled[i],
                    tilt: tr[i].0,
                    radius: tr[i].1,
                    ..Default::default()
                });
            }
        }
        prev = curr;
        curr += 1;
        if curr >= n {
            curr = 0;
        }
    }
    if !cyclic {
        let last = pts[n - 1];
        out.push(BevPoint {
            vec: last.vec[1],
            tilt: if do_tilt { last.tilt } else { 0.0 },
            radius: if do_radius { last.radius } else { 0.0 },
            ..Default::default()
        });
        if let Some(first) = out.first_mut() {
            first.dir = initial_dir;
        }
        if let Some(end) = out.last_mut() {
            end.dir = v_norm(v_sub(last.vec[1], last.vec[0]));
        }
    }
    Some(out)
}

fn make_bev_list(
    spec: &NurbSpec,
    cu_3d: bool,
    do_radius: bool,
    twist_mode: i64,
    _twist_smooth: f32,
) -> Option<Option<(Vec<BevPoint>, bool)>> {
    let resolu = spec.resolution as usize;
    let cyclic = spec.cyclic;
    let mut points = match &spec.kind {
        NurbKind::Poly(pts) => {
            let mut v = Vec::new();
            v.try_reserve_exact(pts.len()).ok()?;
            for bp in pts {
                v.push(BevPoint {
                    vec: [bp.vec[0], bp.vec[1], bp.vec[2]],
                    tilt: bp.tilt,
                    radius: if do_radius { bp.radius } else { 0.0 },
                    ..Default::default()
                });
            }
            if !cyclic && v.len() >= 2 {
                v[0].dir = v_norm(v_sub(v[1].vec, v[0].vec));
                let n = v.len();
                v[n - 1].dir = v_norm(v_sub(v[n - 1].vec, v[n - 2].vec));
            }
            v
        }
        NurbKind::Bezier(_) => bezier_bev_list(spec, resolu, cu_3d, do_radius)?,
        NurbKind::Nurbs { .. } => {
            let mut v = nurb_make_curve(spec, resolu)?;
            if !cyclic && v.len() >= 2 {
                let c: Vec<[f32; 3]> = match &spec.kind {
                    NurbKind::Nurbs { points, .. } => points
                        .iter()
                        .map(|p| [p.vec[0], p.vec[1], p.vec[2]])
                        .collect(),
                    _ => Vec::new(),
                };
                if c.len() >= 2 {
                    v[0].dir = v_norm(v_sub(c[1], c[0]));
                    let n = c.len();
                    v.last_mut()?.dir = v_norm(v_sub(c[n - 1], c[n - 2]));
                }
            }
            v
        }
    };

    if let NurbKind::Bezier(pts) = &spec.kind {
        if !cyclic && !points.is_empty() {
            points[0].dir = v_norm(v_sub(pts[0].vec[2], pts[0].vec[1]));
        }
        if twist_mode == CU_TWIST_TANGENT {
            let mut prev = if cyclic { pts.len() - 1 } else { 0 };
            let mut curr = if cyclic { 0 } else { 1 };
            let segcount = if cyclic { pts.len() } else { pts.len() - 1 };
            let mut cursor = 0usize;
            for _ in 0..segcount {
                let a = pts[prev];
                let b = pts[curr];
                if a.h2 == HD_VECT && b.h1 == HD_VECT {
                    cursor += 1;
                } else {
                    for aidx in 0..resolu {
                        let t = aidx as f32 / resolu as f32;
                        if let Some(p) = points.get_mut(cursor) {
                            for d in 0..3 {
                                p.tan[d] = (-6.0 * t + 6.0) * a.vec[1][d]
                                    + (18.0 * t - 12.0) * a.vec[2][d]
                                    + (-18.0 * t + 6.0) * b.vec[0][d]
                                    + (6.0 * t) * b.vec[1][d];
                            }
                            p.tan = v_norm(p.tan);
                        }
                        cursor += 1;
                    }
                }
                prev = curr;
                curr += 1;
                if curr >= pts.len() {
                    curr = 0;
                }
            }
        }
    }

    if points.is_empty() {
        return Some(None);
    }
    let threshold = 1e-5 / resolu as f32;
    let n = points.len();
    if cyclic {
        let mut p0 = n - 1;
        for p1 in 0..n {
            if (points[p0].vec[0] - points[p1].vec[0]).abs() <= threshold
                && (points[p0].vec[1] - points[p1].vec[1]).abs() <= threshold
                && (points[p0].vec[2] - points[p1].vec[2]).abs() <= threshold
            {
                points[p0].dupe = true;
            }
            p0 = p1;
        }
    } else {
        for i in 0..n.saturating_sub(1) {
            if (points[i].vec[0] - points[i + 1].vec[0]).abs() <= threshold
                && (points[i].vec[1] - points[i + 1].vec[1]).abs() <= threshold
                && (points[i].vec[2] - points[i + 1].vec[2]).abs() <= threshold
            {
                points[i].dupe = true;
            }
        }
    }
    points.retain(|p| !p.dupe);
    if points.is_empty() {
        return Some(None);
    }
    Some(Some((points, cyclic)))
}

fn wire_displist(spec: &NurbSpec) -> Option<Option<DispList>> {
    let resolu = spec.resolution as usize;
    let cyclic = spec.cyclic;
    match &spec.kind {
        NurbKind::Poly(pts) => {
            let mut verts = Vec::with_capacity(pts.len());
            for p in pts {
                verts.push([p.vec[0], p.vec[1], p.vec[2]]);
            }
            let kind = if cyclic && pts.len() != 2 {
                Kind::Poly
            } else {
                Kind::Segm
            };
            Some(Some(DispList {
                kind,
                verts,
                parts: 1,
                nr: pts.len(),
                flags: 0,
                col: spec.mat_nr,
                rt: 0,
                tris: Vec::new(),
            }))
        }
        NurbKind::Bezier(pts) => {
            let n = pts.len();
            let mut samples_len = 0usize;
            for i in 1..n {
                let prev = pts[i - 1];
                let cur = pts[i];
                if prev.h2 == HD_VECT && cur.h1 == HD_VECT {
                    samples_len = samples_len.checked_add(1)?;
                } else {
                    samples_len = samples_len.checked_add(resolu)?;
                }
            }
            if cyclic {
                if pts[0].h1 == HD_VECT && pts[n - 1].h2 == HD_VECT {
                    samples_len = samples_len.checked_add(1)?;
                } else {
                    samples_len = samples_len.checked_add(resolu)?;
                }
            } else {
                samples_len = samples_len.checked_add(1)?;
            }
            let use_cyclic_sample = cyclic && samples_len != 2;
            let mut verts = Vec::new();
            verts.try_reserve_exact(samples_len).ok()?;
            for i in 1..n {
                let prev = pts[i - 1];
                let cur = pts[i];
                if prev.h2 == HD_VECT && cur.h1 == HD_VECT {
                    verts.push(prev.vec[1]);
                } else {
                    let s =
                        forward_diff_vec(prev.vec[1], prev.vec[2], cur.vec[0], cur.vec[1], resolu);
                    verts.extend_from_slice(&s[..resolu]);
                }
            }
            if cyclic {
                if pts[0].h1 == HD_VECT && pts[n - 1].h2 == HD_VECT {
                    verts.push(pts[n - 1].vec[1]);
                } else {
                    let s = forward_diff_vec(
                        pts[n - 1].vec[1],
                        pts[n - 1].vec[2],
                        pts[0].vec[0],
                        pts[0].vec[1],
                        resolu,
                    );
                    verts.extend_from_slice(&s[..resolu]);
                }
            } else {
                verts.push(pts[n - 1].vec[1]);
            }
            let nr = verts.len();
            Some(Some(DispList {
                kind: if use_cyclic_sample {
                    Kind::Poly
                } else {
                    Kind::Segm
                },
                verts,
                parts: 1,
                nr,
                flags: 0,
                col: spec.mat_nr,
                rt: 0,
                tris: Vec::new(),
            }))
        }
        NurbKind::Nurbs { .. } => {
            let segcount = if cyclic { spec.pntsu } else { spec.pntsu - 1 };
            let len = resolu.checked_mul(segcount)?;
            if len == 0 || i32::try_from(len).is_err() {
                return None;
            }
            let curve = nurb_make_curve(spec, resolu)?;
            let verts: Vec<[f32; 3]> = curve.into_iter().map(|p| p.vec).collect();
            let nr = verts.len();
            Some(Some(DispList {
                kind: if cyclic { Kind::Poly } else { Kind::Segm },
                verts,
                parts: 1,
                nr,
                flags: 0,
                col: spec.mat_nr,
                rt: 0,
                tris: Vec::new(),
            }))
        }
    }
}

// ---------------------------------------------------------------------------
// Bevel profile and orientation
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum FillType {
    Back,
    Front,
    Half,
    Full,
}

struct BevelShape {
    pts: Vec<[f32; 3]>,
    poly: bool,
    flags: u32,
}

fn make_bevel_shapes(extrude: f32, bevel: f32, bevresol: i32, cu_flag: i64) -> Vec<BevelShape> {
    let use_extrude = extrude != 0.0;
    let use_bevel = bevel != 0.0;
    let fill = if cu_flag & (CU_FRONT | CU_BACK) == 0 {
        FillType::Full
    } else if cu_flag & CU_FRONT != 0 && cu_flag & CU_BACK != 0 {
        FillType::Half
    } else if cu_flag & CU_FRONT != 0 {
        FillType::Front
    } else {
        FillType::Back
    };
    if use_extrude && !use_bevel {
        return vec![BevelShape {
            pts: vec![[0.0, 0.0, -extrude], [0.0, 0.0, extrude]],
            poly: false,
            flags: DL_FRONT_CURVE | DL_BACK_CURVE,
        }];
    }
    if !use_extrude && !use_bevel {
        return Vec::new();
    }
    if !use_extrude && matches!(fill, FillType::Full) {
        let nr = 4 + 2 * bevresol as usize;
        let dangle = 2.0 * std::f32::consts::PI / nr as f32;
        let mut angle = -(nr as f32 - 1.0) * dangle;
        let mut pts = Vec::with_capacity(nr);
        for _ in 0..nr {
            pts.push([0.0, angle.cos() * bevel, angle.sin() * bevel]);
            angle += dangle;
        }
        return vec![BevelShape {
            pts,
            poly: true,
            flags: DL_BACK_CURVE,
        }];
    }
    let qn = bevresol as usize + 1;
    let dangle = std::f32::consts::FRAC_PI_2 / qn as f32;
    let mut qx = Vec::with_capacity(qn);
    let mut qy = Vec::with_capacity(qn);
    let mut angle = 0.0f32;
    for _ in 0..qn {
        qx.push(angle.cos() * bevel);
        qy.push(angle.sin() * bevel);
        angle += dangle;
    }
    let nr = match fill {
        FillType::Full => 4 * bevresol as usize + if use_extrude { 6 } else { 4 },
        FillType::Half => 2 * (bevresol as usize + 1) + if use_extrude { 2 } else { 1 },
        FillType::Front | FillType::Back => {
            if use_extrude {
                bevresol as usize + 3
            } else {
                bevresol as usize + 2
            }
        }
    };
    let mut pts = Vec::with_capacity(nr);
    if matches!(fill, FillType::Back | FillType::Half | FillType::Full) {
        pts.push([0.0, 0.0, -extrude - bevel]);
        for i in (0..qn).rev() {
            pts.push([0.0, qx[i], -qy[i] - extrude]);
        }
    }
    if use_extrude && matches!(fill, FillType::Front | FillType::Back) {
        pts.push([
            0.0,
            bevel,
            if matches!(fill, FillType::Front) {
                -extrude
            } else {
                extrude
            },
        ]);
    }
    if matches!(fill, FillType::Front | FillType::Half | FillType::Full) {
        let start = if !use_extrude && matches!(fill, FillType::Half | FillType::Full) {
            1
        } else {
            0
        };
        for i in start..qn {
            pts.push([0.0, qx[i], qy[i] + extrude]);
        }
        pts.push([0.0, 0.0, extrude + bevel]);
    }
    if matches!(fill, FillType::Full) {
        for i in (1..qn).rev() {
            pts.push([0.0, -qx[i], qy[i] + extrude]);
        }
        if use_extrude {
            pts.push([0.0, -bevel, extrude]);
        }
        for i in 0..qn {
            pts.push([0.0, -qx[i], -qy[i] - extrude]);
        }
    }
    let flags = match fill {
        FillType::Full | FillType::Half => DL_FRONT_CURVE | DL_BACK_CURVE,
        FillType::Front => DL_FRONT_CURVE,
        FillType::Back => DL_BACK_CURVE,
    };
    let poly = matches!(fill, FillType::Full);
    vec![BevelShape { pts, poly, flags }]
}

#[derive(Clone, Copy)]
struct BevPoint {
    vec: [f32; 3],
    tilt: f32,
    radius: f32,
    sina: f32,
    cosa: f32,
    dir: [f32; 3],
    tan: [f32; 3],
    quat: [f32; 4],
    dupe: bool,
}

impl Default for BevPoint {
    fn default() -> Self {
        Self {
            vec: [0.0; 3],
            tilt: 0.0,
            radius: 0.0,
            sina: 0.0,
            cosa: 0.0,
            dir: [0.0; 3],
            tan: [0.0; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
            dupe: false,
        }
    }
}

fn v_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn v_add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn v_mul(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn v_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn v_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn v_len(a: [f32; 3]) -> f32 {
    v_dot(a, a).sqrt()
}
fn v_norm(a: [f32; 3]) -> [f32; 3] {
    let l = v_len(a);
    if l > 0.0 { v_mul(a, 1.0 / l) } else { [0.0; 3] }
}
fn v_is_zero(a: [f32; 3]) -> bool {
    a[0] == 0.0 && a[1] == 0.0 && a[2] == 0.0
}
fn v_angle(a: [f32; 3], b: [f32; 3]) -> f32 {
    if v_is_zero(a) || v_is_zero(b) {
        return 0.0;
    }
    v_dot(a, b).clamp(-1.0, 1.0).acos()
}
fn bisect(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let d1 = v_norm(v_sub(b, a));
    let d2 = v_norm(v_sub(c, b));
    v_norm(v_add(d1, d2))
}

fn qt_unit() -> [f32; 4] {
    [1.0, 0.0, 0.0, 0.0]
}
fn qt_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] + a[2] * b[0] + a[3] * b[1] - a[1] * b[3],
        a[0] * b[3] + a[3] * b[0] + a[1] * b[2] - a[2] * b[1],
    ]
}
fn qt_mul_vec(q: [f32; 4], r: [f32; 3]) -> [f32; 3] {
    let t0 = -q[1] * r[0] - q[2] * r[1] - q[3] * r[2];
    let t1 = q[0] * r[0] + q[2] * r[2] - q[3] * r[1];
    let t2 = q[0] * r[1] + q[3] * r[0] - q[1] * r[2];
    let r2 = q[0] * r[2] + q[1] * r[1] - q[2] * r[0];
    let o1 = t0 * -q[1] + t1 * q[0] - t2 * q[3] + r2 * q[2];
    let o2 = t0 * -q[2] + t2 * q[0] - r2 * q[1] + t1 * q[3];
    let o3 = t0 * -q[3] + r2 * q[0] - t1 * q[2] + t2 * q[1];
    [o1, o2, o3]
}
fn qt_slerp(q1: [f32; 4], mut q2: [f32; 4], t: f32) -> [f32; 4] {
    if t <= 0.0 {
        return q1;
    }
    if t >= 1.0 {
        return q2;
    }
    let mut dot = q1[0] * q2[0] + q1[1] * q2[1] + q1[2] * q2[2] + q1[3] * q2[3];
    if dot < 0.0 {
        dot = -dot;
        q2 = [-q2[0], -q2[1], -q2[2], -q2[3]];
    }
    if dot < 0.9995 {
        let angle = dot.clamp(-1.0, 1.0).acos();
        let sin_a = angle.sin();
        if sin_a > 1e-7 {
            let w1 = ((1.0 - t) * angle).sin() / sin_a;
            let w2 = (t * angle).sin() / sin_a;
            return [
                w1 * q1[0] + w2 * q2[0],
                w1 * q1[1] + w2 * q2[1],
                w1 * q1[2] + w2 * q2[2],
                w1 * q1[3] + w2 * q2[3],
            ];
        }
    }
    qt_normalize([
        q1[0] + t * (q2[0] - q1[0]),
        q1[1] + t * (q2[1] - q1[1]),
        q1[2] + t * (q2[2] - q1[2]),
        q1[3] + t * (q2[3] - q1[3]),
    ])
}

fn calc_bevfac_spline_mapping(bl: &[BevPoint], bevfac: f32, spline_length: f32) -> (usize, f32) {
    let nr = bl.len();
    if nr <= 1 || spline_length <= 0.0 {
        return (0, 0.0);
    }
    let len_target = bevfac * spline_length;
    let mut len = 0.0f32;
    let mut i = 0usize;
    while i + 1 < nr {
        let off = v_len(v_sub(bl[i + 1].vec, bl[i].vec));
        let len_next = len + off;
        if len_next > len_target {
            let blend = if off > 0.0 {
                (len_target - len) / off
            } else {
                0.0
            };
            return (i, blend);
        }
        len = len_next;
        i += 1;
    }
    (nr - 1, 0.0)
}

fn calc_bevfac_segment_mapping(
    bl: &[BevPoint],
    seglen: &[f32],
    segbevcount: &[usize],
    bevfac: f32,
    spline_length: f32,
) -> (usize, f32) {
    let nr = bl.len();
    if nr <= 1 || spline_length <= 0.0 {
        return (0, 0.0);
    }
    let mut normsum = 0.0f32;
    let mut bevcount = 0usize;
    let bev_fl = bevfac * (nr - 1) as f32;
    let mut r_bev = (bev_fl as usize).min(nr - 1);
    let mut r_blend = (bev_fl - r_bev as f32).clamp(0.0, 1.0);
    for (&sl, &sc) in seglen.iter().zip(segbevcount) {
        if bevcount >= nr - 1 {
            break;
        }
        let normlen = sl / spline_length;
        if normsum + normlen > bevfac && normlen > 0.0 {
            let fl = bevcount as f32 + (bevfac - normsum) / normlen * sc as f32;
            r_bev = (fl as usize).min(nr - 1);
            r_blend = (fl - r_bev as f32).clamp(0.0, 1.0);
            break;
        }
        normsum += normlen;
        bevcount += sc;
    }
    (r_bev, r_blend)
}

fn calc_bevfac_mapping(
    bl: &[BevPoint],
    spec: &NurbSpec,
    bevfac1: f32,
    bevfac2: f32,
    map1: i64,
    map2: i64,
) -> (usize, f32, usize, f32) {
    let nr = bl.len();
    if nr <= 1 || (bevfac1.min(bevfac2) == 0.0 && bevfac1.max(bevfac2) == 1.0) {
        return (0, 1.0, nr, 1.0);
    }
    let need_len = matches!(map1, CU_BEVFAC_MAP_SEGMENT | CU_BEVFAC_MAP_SPLINE)
        || matches!(map2, CU_BEVFAC_MAP_SEGMENT | CU_BEVFAC_MAP_SPLINE);
    let mut segbevcount = Vec::new();
    let mut seglen = Vec::new();
    let mut total_length = 0.0f32;
    if need_len {
        let segs = spec.pntsu.saturating_sub(1).max(1);
        let resolu = (spec.resolution as usize).max(1);
        let steps_total = nr - 1;
        match &spec.kind {
            NurbKind::Poly(_) => {
                segbevcount.resize(steps_total, 1);
            }
            NurbKind::Bezier(pts) => {
                let mut rem = steps_total;
                for s in 0..pts.len().saturating_sub(1) {
                    let want = if pts[s].h2 == HD_VECT && pts[s + 1].h1 == HD_VECT {
                        1
                    } else {
                        resolu
                    };
                    let c = want.min(rem);
                    segbevcount.push(c);
                    rem = rem.saturating_sub(c);
                }
                if rem > 0
                    && let Some(last) = segbevcount.last_mut()
                {
                    *last += rem;
                }
            }
            NurbKind::Nurbs { .. } => {
                let mut rem = steps_total;
                for s in 0..segs {
                    let c = if s + 1 == segs { rem } else { resolu.min(rem) };
                    segbevcount.push(c);
                    rem = rem.saturating_sub(c);
                }
            }
        }
        let mut cursor = 0usize;
        for &sc in &segbevcount {
            let mut sl = 0.0f32;
            for k in 0..sc {
                if cursor + k + 1 < nr {
                    sl += v_len(v_sub(bl[cursor + k + 1].vec, bl[cursor + k].vec));
                }
            }
            cursor += sc;
            seglen.push(sl);
            total_length += sl;
        }
    }

    let (mut start, mut first_blend) = match map1 {
        CU_BEVFAC_MAP_SEGMENT => {
            let (s, b) =
                calc_bevfac_segment_mapping(bl, &seglen, &segbevcount, bevfac1, total_length);
            (s, 1.0 - b)
        }
        CU_BEVFAC_MAP_SPLINE => {
            let (s, b) = calc_bevfac_spline_mapping(bl, bevfac1, total_length);
            (s, 1.0 - b)
        }
        _ => {
            let start_fl = bevfac1 * (nr - 1) as f32;
            let s = (start_fl as usize).min(nr - 1);
            (s, 1.0 - (start_fl - s as f32))
        }
    };
    let (mut end, mut last_blend) = match map2 {
        CU_BEVFAC_MAP_SEGMENT => {
            calc_bevfac_segment_mapping(bl, &seglen, &segbevcount, bevfac2, total_length)
        }
        CU_BEVFAC_MAP_SPLINE => calc_bevfac_spline_mapping(bl, bevfac2, total_length),
        _ => {
            let end_fl = bevfac2 * (nr - 1) as f32;
            let e = (end_fl as usize).min(nr - 1);
            (e, end_fl - e as f32)
        }
    };
    if end < start || (end == start && last_blend < 1.0 - first_blend) {
        std::mem::swap(&mut start, &mut end);
        let tmpf = last_blend;
        last_blend = 1.0 - first_blend;
        first_blend = 1.0 - tmpf;
    }
    let mut steps = end + 2 - start;
    if start + steps > nr {
        steps = nr - start;
        last_blend = 1.0;
    }
    (start, first_blend, steps, last_blend)
}

fn qt_normalize(q: [f32; 4]) -> [f32; 4] {
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if l > 0.0 {
        [q[0] / l, q[1] / l, q[2] / l, q[3] / l]
    } else {
        qt_unit()
    }
}
fn qt_axis_angle(axis: [f32; 3], angle: f32) -> [f32; 4] {
    let l = v_len(axis);
    if l == 0.0 {
        return qt_unit();
    }
    let n = v_mul(axis, 1.0 / l);
    let phi = 0.5 * angle;
    let s = phi.sin();
    [phi.cos(), n[0] * s, n[1] * s, n[2] * s]
}
fn qt_to_mat3(q: [f32; 4]) -> [[f32; 3]; 3] {
    let q0 = std::f32::consts::SQRT_2 * q[0];
    let q1 = std::f32::consts::SQRT_2 * q[1];
    let q2 = std::f32::consts::SQRT_2 * q[2];
    let q3 = std::f32::consts::SQRT_2 * q[3];
    let qda = q0 * q1;
    let qdb = q0 * q2;
    let qdc = q0 * q3;
    let qaa = q1 * q1;
    let qab = q1 * q2;
    let qac = q1 * q3;
    let qbb = q2 * q2;
    let qbc = q2 * q3;
    let qcc = q3 * q3;
    [
        [1.0 - qbb - qcc, qdc + qab, -qdb + qac],
        [-qdc + qab, 1.0 - qaa - qcc, qda + qbc],
        [qdb + qac, -qda + qbc, 1.0 - qaa - qbb],
    ]
}
fn qt_interp(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    let mut cosom = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    let quat = if cosom < 0.0 {
        cosom = -cosom;
        [-a[0], -a[1], -a[2], -a[3]]
    } else {
        a
    };
    let (w0, w1) = if cosom.abs() < 1.0 - 1e-4 {
        let omega = cosom.clamp(-1.0, 1.0).acos();
        let sinom = omega.sin();
        (((1.0 - t) * omega).sin() / sinom, (t * omega).sin() / sinom)
    } else {
        (1.0 - t, t)
    };
    [
        w0 * quat[0] + w1 * b[0],
        w0 * quat[1] + w1 * b[1],
        w0 * quat[2] + w1 * b[2],
        w0 * quat[3] + w1 * b[3],
    ]
}
fn qt_vec_to_quat_zup(vec: [f32; 3]) -> [f32; 4] {
    let eps = 1e-4f32;
    let len = v_len(vec);
    if len == 0.0 {
        return qt_unit();
    }
    let tvec = vec;
    let mut nor = [-tvec[1], tvec[0], 0.0];
    if tvec[0].abs() + tvec[1].abs() < eps {
        nor = [1.0, 0.0, 0.0];
    }
    let co = (tvec[2] / len).clamp(-1.0, 1.0);
    let nor = v_norm(nor);
    let phi = 0.5 * co.acos();
    let q = [
        phi.cos(),
        nor[0] * phi.sin(),
        nor[1] * phi.sin(),
        nor[2] * phi.sin(),
    ];
    let m = qt_to_mat3(q);
    let angle = -0.5 * (-m[2][0]).atan2(-m[2][1]);
    let c = angle.cos();
    let s = angle.sin() / len;
    let q2 = [c, tvec[0] * s, tvec[1] * s, tvec[2] * s];
    qt_normalize(qt_mul(q2, q))
}

fn calc_bevel_sin_cos(x1: f32, y1: f32, x2: f32, y2: f32) -> (f32, f32) {
    let mut t01 = (x1 * x1 + y1 * y1).sqrt();
    let mut t02 = (x2 * x2 + y2 * y2).sqrt();
    if t01 == 0.0 {
        t01 = 1.0;
    }
    if t02 == 0.0 {
        t02 = 1.0;
    }
    let x1 = x1 / t01;
    let y1 = y1 / t01;
    let x2 = x2 / t02;
    let y2 = y2 / t02;
    let dot = x1 * x2 + y1 * y2;
    let mut half = if dot.abs() >= 1.0 {
        std::f32::consts::FRAC_PI_2
    } else {
        dot.clamp(-1.0, 1.0).acos() / 2.0
    };
    half = half.sin();
    if half == 0.0 {
        half = 1.0;
    }
    let x3 = x1 - x2;
    let y3 = y1 - y2;
    let (x3, y3) = if x3 == 0.0 && y3 == 0.0 {
        (y1, -x1)
    } else {
        let l = (x3 * x3 + y3 * y3).sqrt();
        (x3 / l, y3 / l)
    };
    (-y3 / half, x3 / half)
}

fn orient_2d_or_3d(
    bl: &mut [BevPoint],
    cyclic: bool,
    cu_3d: bool,
    twist_mode: i64,
    twist_smooth: f32,
    resolu: i32,
) {
    let n = bl.len();
    if n == 0 {
        return;
    }
    if cu_3d {
        if n < 2 {
            bl[0].quat = qt_unit();
        } else if n == 2 {
            make_bevel_list_segment_3d(bl);
        } else {
            let smooth_iter = ((resolu as f32) * twist_smooth).trunc() as i64;
            let smooth_iter = smooth_iter.max(0) as usize;
            make_bevel_list_3d(bl, cyclic, smooth_iter, twist_mode);
        }
    } else if n < 2 {
        bl[0].quat = qt_unit();
    } else if n == 2 {
        make_bevel_list_segment_2d(bl);
    } else {
        make_bevel_list_2d(bl, cyclic);
    }
}

fn make_bevel_list_segment_3d(bl: &mut [BevPoint]) {
    let dir = v_norm(v_sub(bl[1].vec, bl[0].vec));
    bl[1].dir = dir;
    bl[1].quat = qt_normalize(qt_mul(
        qt_axis_angle(dir, bl[1].tilt),
        qt_vec_to_quat_zup(dir),
    ));
    bl[0].dir = dir;
    bl[0].quat = qt_normalize(qt_mul(
        qt_axis_angle(dir, bl[0].tilt),
        qt_vec_to_quat_zup(dir),
    ));
}

fn make_bevel_list_segment_2d(bl: &mut [BevPoint]) {
    let x1 = bl[1].vec[0] - bl[0].vec[0];
    let y1 = bl[1].vec[1] - bl[0].vec[1];
    let (sina, cosa) = calc_bevel_sin_cos(x1, y1, -x1, -y1);
    bl[1].sina = sina;
    bl[1].cosa = cosa;
    bl[0].sina = sina;
    bl[0].cosa = cosa;
    make_bevel_list_segment_3d(bl);
}

fn make_bevel_list_2d(bl: &mut [BevPoint], cyclic: bool) {
    let n = bl.len();
    if cyclic {
        let mut i0 = n - 1;
        let mut i1 = 0usize;
        let mut i2 = 1usize;
        for _ in 0..n {
            let x1 = bl[i1].vec[0] - bl[i0].vec[0];
            let x2 = bl[i1].vec[0] - bl[i2].vec[0];
            let y1 = bl[i1].vec[1] - bl[i0].vec[1];
            let y2 = bl[i1].vec[1] - bl[i2].vec[1];
            let (s, c) = calc_bevel_sin_cos(x1, y1, x2, y2);
            bl[i1].sina = s;
            bl[i1].cosa = c;
            bl[i1].dir = bisect(bl[i0].vec, bl[i1].vec, bl[i2].vec);
            bl[i1].quat = qt_vec_to_quat_zup(bl[i1].dir);
            i0 = i1;
            i1 = i2;
            i2 = (i2 + 1) % n;
        }
    } else {
        for i in 1..n - 1 {
            let x1 = bl[i].vec[0] - bl[i - 1].vec[0];
            let x2 = bl[i].vec[0] - bl[i + 1].vec[0];
            let y1 = bl[i].vec[1] - bl[i - 1].vec[1];
            let y2 = bl[i].vec[1] - bl[i + 1].vec[1];
            let (s, c) = calc_bevel_sin_cos(x1, y1, x2, y2);
            bl[i].sina = s;
            bl[i].cosa = c;
            bl[i].dir = bisect(bl[i - 1].vec, bl[i].vec, bl[i + 1].vec);
            bl[i].quat = qt_vec_to_quat_zup(bl[i].dir);
        }
        for idx in [0usize, n - 1] {
            let angle = bl[idx].dir[0].atan2(bl[idx].dir[1]) - std::f32::consts::FRAC_PI_2;
            bl[idx].sina = angle.sin();
            bl[idx].cosa = angle.cos();
            bl[idx].quat = qt_vec_to_quat_zup(bl[idx].dir);
        }
    }
}

fn bevel_list_calc_bisect(bl: &mut [BevPoint], cyclic: bool) {
    let n = bl.len();
    if n < 2 {
        return;
    }
    if cyclic {
        let mut i2 = 0usize;
        let mut i1 = n - 1;
        let mut i0 = i1 - 1;
        for _ in 0..n {
            bl[i1].dir = bisect(bl[i0].vec, bl[i1].vec, bl[i2].vec);
            i0 = i1;
            i1 = i2;
            i2 = (i2 + 1) % n;
        }
    } else {
        for i in 1..n - 1 {
            bl[i].dir = bisect(bl[i - 1].vec, bl[i].vec, bl[i + 1].vec);
        }
        if v_is_zero(bl[0].dir) {
            let d = v_norm(v_sub(bl[1].vec, bl[0].vec));
            bl[0].dir = if v_len(d) == 0.0 { bl[1].dir } else { d };
        }
        if v_is_zero(bl[n - 1].dir) {
            let d = v_norm(v_sub(bl[n - 1].vec, bl[n - 2].vec));
            bl[n - 1].dir = if v_len(d) == 0.0 { bl[n - 2].dir } else { d };
        }
    }
}

fn minimum_twist_between(curr: &mut BevPoint, prev: &BevPoint) {
    let angle = v_angle(prev.dir, curr.dir);
    if angle > 0.0 {
        let cross = v_cross(prev.dir, curr.dir);
        let q = qt_axis_angle(cross, angle);
        curr.quat = qt_mul(q, prev.quat);
    } else {
        curr.quat = prev.quat;
    }
}

fn make_bevel_list_3d_zup(bl: &mut [BevPoint], cyclic: bool) {
    bevel_list_calc_bisect(bl, cyclic);
    for p in bl.iter_mut() {
        p.quat = qt_vec_to_quat_zup(p.dir);
    }
}

fn make_bevel_list_3d_minimum_twist(bl: &mut [BevPoint], cyclic: bool) {
    let n = bl.len();
    if n == 0 {
        return;
    }
    bevel_list_calc_bisect(bl, cyclic);
    let nr_init = n as i64 - if cyclic { 1 } else { 2 };
    let mut i2 = 0usize;
    let mut i1 = n - 1;
    let mut i0 = if n >= 2 { i1 - 1 } else { 0 };
    let mut rem = n as i64;
    while rem > 0 {
        rem -= 1;
        if rem >= nr_init {
            bl[i1].quat = qt_vec_to_quat_zup(bl[i1].dir);
        } else {
            let prev = bl[i0];
            minimum_twist_between(&mut bl[i1], &prev);
        }
        i0 = i1;
        i1 = i2;
        i2 = (i2 + 1) % n;
    }
    if cyclic {
        let first = n - 1;
        let last = first - 1;
        let mut vec_1 = qt_mul_vec(bl[first].quat, [0.0, 1.0, 0.0]);
        let mut vec_2 = qt_mul_vec(bl[last].quat, [0.0, 1.0, 0.0]);
        vec_1 = v_norm(vec_1);
        vec_2 = v_norm(vec_2);
        let mut cross_tmp = v_cross(bl[last].dir, bl[first].dir);
        let mut angle = v_angle(bl[first].dir, bl[last].dir);
        let q = qt_axis_angle(cross_tmp, angle);
        vec_2 = qt_mul_vec(q, vec_2);
        angle = v_angle(vec_1, vec_2);
        cross_tmp = v_norm(v_cross(vec_1, vec_2));
        if v_angle(bl[first].dir, cross_tmp) < std::f32::consts::FRAC_PI_2 {
            angle = -angle;
        }
        let mut i2 = 0usize;
        let mut i1 = n - 1;
        let mut rem = n as i64;
        while rem > 0 {
            rem -= 1;
            let ang_fac = angle * (1.0 - (rem as f32 / n as f32));
            let q = qt_axis_angle(bl[i1].dir, ang_fac);
            bl[i1].quat = qt_mul(q, bl[i1].quat);
            i1 = i2;
            i2 = (i2 + 1) % n;
        }
    } else if n >= 2 {
        let second = bl[1];
        minimum_twist_between(&mut bl[0], &second);
        let last = n - 1;
        let prev = bl[last - 1];
        minimum_twist_between(&mut bl[last], &prev);
    }
}

fn normal_tri_v3(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    v_norm(v_cross(v_sub(b, a), v_sub(c, a)))
}

fn tri_to_quat(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 4] {
    let vec = normal_tri_v3(a, b, c);
    let mut n = [vec[1], -vec[0], 0.0];
    let l = v_len(n);
    if l > 0.0 {
        n = v_mul(n, 1.0 / l);
    }
    if n[0] == 0.0 && n[1] == 0.0 {
        n[0] = 1.0;
    }
    let angle = -0.5 * vec[2].clamp(-1.0, 1.0).acos();
    let co = angle.cos();
    let si = angle.sin();
    let q1 = [co, n[0] * si, n[1] * si, 0.0];
    let mat = qt_to_mat3(q1);
    let v = v_sub(b, a);
    let mut tv = [0.0f32; 3];
    for row in 0..3 {
        tv[row] = mat[0][row] * v[0] + mat[1][row] * v[1] + mat[2][row] * v[2];
    }
    tv[2] = 0.0;
    let tv = v_norm(tv);
    let angle = 0.5 * tv[1].atan2(tv[0]);
    let q2 = [angle.cos(), 0.0, 0.0, angle.sin()];
    qt_mul(q1, q2)
}

fn make_bevel_list_3d_tangent(bl: &mut [BevPoint], cyclic: bool) {
    let n = bl.len();
    if n == 0 {
        return;
    }
    bevel_list_calc_bisect(bl, cyclic);
    let mut i2 = 0usize;
    let mut i1 = n - 1;
    let mut i0 = if n >= 2 { i1 - 1 } else { 0 };
    for _ in 0..n {
        if v_angle(bl[i0].tan, bl[i1].tan) > std::f32::consts::FRAC_PI_2 {
            bl[i1].tan = v_mul(bl[i1].tan, -1.0);
        }
        i0 = i1;
        i1 = i2;
        i2 = (i2 + 1) % n;
    }
    for p in bl.iter_mut() {
        let cross = v_cross(p.tan, p.dir);
        p.tan = v_norm(v_cross(cross, p.dir));
    }
    let zero = [0.0f32; 3];
    for p in bl.iter_mut() {
        let mut cross_tmp = v_cross(p.tan, p.dir);
        cross_tmp = v_norm(cross_tmp);
        p.quat = tri_to_quat(zero, cross_tmp, p.tan);
    }
}

fn bevel_list_smooth(bl: &mut [BevPoint], cyclic: bool, smooth_iter: usize) {
    let n = bl.len();
    if n < 3 || smooth_iter == 0 {
        return;
    }
    let zaxis = [0.0f32, 0.0, 1.0];
    for _ in 0..smooth_iter {
        if cyclic {
            let i0 = n - 2;
            let mut i1 = n - 1;
            let mut i2 = 0usize;
            let mut left = bl[i0].quat;
            for _ in 0..n {
                let mut q = qt_normalize(qt_interp(left, bl[i2].quat, 0.5));
                let axis = qt_mul_vec(q, zaxis);
                let cross = v_cross(axis, bl[i1].dir);
                let q2 = qt_normalize(qt_axis_angle(cross, v_angle(axis, bl[i1].dir)));
                left = bl[i1].quat;
                q = qt_mul(q2, q);
                bl[i1].quat = qt_normalize(qt_interp(bl[i1].quat, q, 0.5));
                i1 = i2;
                i2 = (i2 + 1) % n;
            }
        } else {
            let mut left = bl[0].quat;
            for i in 1..n - 1 {
                let mut q = qt_normalize(qt_interp(left, bl[i + 1].quat, 0.5));
                let axis = qt_mul_vec(q, zaxis);
                let cross = v_cross(axis, bl[i].dir);
                let q2 = qt_normalize(qt_axis_angle(cross, v_angle(axis, bl[i].dir)));
                left = bl[i].quat;
                q = qt_mul(q2, q);
                bl[i].quat = qt_normalize(qt_interp(bl[i].quat, q, 0.5));
            }
        }
    }
}

fn bevel_list_apply_tilt(bl: &mut [BevPoint]) {
    for p in bl.iter_mut() {
        let q = qt_axis_angle(p.dir, p.tilt);
        p.quat = qt_normalize(qt_mul(q, p.quat));
    }
}

fn make_bevel_list_3d(bl: &mut [BevPoint], cyclic: bool, smooth_iter: usize, twist_mode: i64) {
    match twist_mode {
        CU_TWIST_TANGENT => make_bevel_list_3d_tangent(bl, cyclic),
        CU_TWIST_MINIMUM => make_bevel_list_3d_minimum_twist(bl, cyclic),
        _ => make_bevel_list_3d_zup(bl, cyclic),
    }
    if smooth_iter != 0 {
        bevel_list_smooth(bl, cyclic, smooth_iter);
    }
    bevel_list_apply_tilt(bl);
}

// ---------------------------------------------------------------------------
// Cyclic 2D winding reversal and hole detection
// ---------------------------------------------------------------------------

fn leftmost_info(points: &[BevPoint]) -> (f32, i32) {
    let n = points.len();
    if n < 2 {
        return (0.0, 0);
    }
    let mut min = points[0].vec[0];
    let mut idx = 0usize;
    for (i, p) in points.iter().enumerate() {
        if min > p.vec[0] {
            min = p.vec[0];
            idx = i;
        }
    }
    let p1 = points[idx].vec;
    let p0 = points[if idx == 0 { n - 1 } else { idx - 1 }].vec;
    let p2 = points[if idx == n - 1 { 0 } else { idx + 1 }].vec;
    let inp = (p1[0] - p0[0]) * (p0[1] - p2[1]) + (p0[1] - p1[1]) * (p0[0] - p2[0]);
    (min, if inp > 0.0 { 1 } else { 0 })
}

// Half-open ray crossing: count each vertex only once, even when the
// probe lies on the same horizontal line. No arbitrary ray length.
fn bevel_inside(outer: &[BevPoint], hole: &[BevPoint]) -> bool {
    let Some(p) = hole.first() else {
        return false;
    };
    let [x, y, _] = p.vec;
    let mut inside = false;
    for (a, b) in outer.iter().zip(outer.iter().cycle().skip(1)) {
        let [x0, y0, _] = a.vec;
        let [x1, y1, _] = b.vec;
        if (y0 > y) != (y1 > y) && x < x0 + (y - y0) * (x1 - x0) / (y1 - y0) {
            inside = !inside;
        }
    }
    inside
}

fn apply_2d_winding(lists: &mut [(usize, Vec<BevPoint>, bool)], nurbs: &[NurbSpec]) -> Vec<bool> {
    let mut out = vec![false; lists.len()];
    let mut poly_idx: Vec<usize> = Vec::new();
    for (i, (_, bl, cyclic)) in lists.iter().enumerate() {
        if *cyclic && !bl.is_empty() {
            poly_idx.push(i);
        }
    }
    if poly_idx.is_empty() {
        return out;
    }
    let mut info: Vec<(f32, usize, i32, i32, bool)> = Vec::new();
    for &li in &poly_idx {
        let (min, dir) = leftmost_info(&lists[li].1);
        let charidx = nurbs[lists[li].0].charidx;
        info.push((min, li, dir, charidx, false));
    }
    info.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    for a in 1..info.len() {
        for b in (0..a).rev() {
            if info[b].3 == info[a].3 {
                let outer = &lists[info[b].1].1;
                let hole = &lists[info[a].1].1;
                if bevel_inside(outer, hole) {
                    info[a].4 = !info[b].4;
                    break;
                }
            }
        }
    }
    for &(_, li, dir, _, hole) in &info {
        if hole == (dir != 0) {
            out[li] = true;
            let bl = &mut lists[li].1;
            let n = bl.len();
            for i in 0..n / 2 {
                bl.swap(i, n - 1 - i);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Displist conversion and fill
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Segm,
    Poly,
    Surf,
    Index3,
}

struct DispList {
    kind: Kind,
    verts: Vec<[f32; 3]>,
    parts: usize,
    nr: usize,
    flags: u32,
    col: i32,
    rt: i64,
    tris: Vec<[i32; 3]>,
}

fn ear_clip(verts: &[[f32; 3]]) -> Option<Vec<[i32; 3]>> {
    let n = verts.len();
    if n < 3 {
        return Some(Vec::new());
    }
    i32::try_from(n).ok()?;
    let mut normal = [0.0f32; 3];
    for i in 0..n {
        let a = verts[i];
        let b = verts[(i + 1) % n];
        normal[0] += (a[1] - b[1]) * (a[2] + b[2]);
        normal[1] += (a[2] - b[2]) * (a[0] + b[0]);
        normal[2] += (a[0] - b[0]) * (a[1] + b[1]);
    }
    let axis = if normal[0].abs() >= normal[1].abs() && normal[0].abs() >= normal[2].abs() {
        0
    } else if normal[1].abs() >= normal[2].abs() {
        1
    } else {
        2
    };
    let proj = |p: [f32; 3]| -> [f32; 2] {
        match axis {
            0 => [p[1], p[2]],
            1 => [p[2], p[0]],
            _ => [p[0], p[1]],
        }
    };
    let pts: Vec<[f32; 2]> = verts.iter().map(|&p| proj(p)).collect();
    let mut area = 0.0f32;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        area += a[0] * b[1] - b[0] * a[1];
    }
    let mut order: Vec<usize> = (0..n).collect();
    if area < 0.0 {
        order.reverse();
    }
    let mut tris = Vec::new();
    tris.try_reserve_exact(n.saturating_sub(2)).ok()?;
    while order.len() > 3 {
        let m = order.len();
        let mut found = false;
        for i in 0..m {
            let ia = order[(i + m - 1) % m];
            let ib = order[i];
            let ic = order[(i + 1) % m];
            let a = pts[ia];
            let b = pts[ib];
            let c = pts[ic];
            let cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            if cross <= 0.0 {
                continue;
            }
            let mut inside = false;
            for &ip in &order {
                if ip == ia || ip == ib || ip == ic {
                    continue;
                }
                let p = pts[ip];
                let d1 = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
                let d2 = (c[0] - b[0]) * (p[1] - b[1]) - (c[1] - b[1]) * (p[0] - b[0]);
                let d3 = (a[0] - c[0]) * (p[1] - c[1]) - (a[1] - c[1]) * (p[0] - c[0]);
                if d1 >= 0.0 && d2 >= 0.0 && d3 >= 0.0 {
                    inside = true;
                    break;
                }
            }
            if !inside {
                tris.push([ia as i32, ib as i32, ic as i32]);
                order.remove(i);
                found = true;
                break;
            }
        }
        if !found {
            for i in 1..order.len().saturating_sub(1) {
                tris.push([order[0] as i32, order[i] as i32, order[i + 1] as i32]);
            }
            order.clear();
            break;
        }
    }
    if order.len() == 3 {
        tris.push([order[0] as i32, order[1] as i32, order[2] as i32]);
    }
    Some(tris)
}

fn fill_2d_disp(disp: &mut Vec<DispList>, cu_flag: i64) -> Option<()> {
    let mut front_caps: Vec<DispList> = Vec::new();
    let mut back_caps: Vec<DispList> = Vec::new();
    if disp.first().map(|d| d.kind) == Some(Kind::Surf) {
        for d in disp.iter() {
            if d.kind != Kind::Surf || d.flags & DL_CYCL_V == 0 || d.flags & DL_CYCL_U != 0 {
                continue;
            }
            if cu_flag & CU_BACK != 0 && d.flags & DL_BACK_CURVE != 0 {
                let mut verts = Vec::with_capacity(d.parts);
                for a in 0..d.parts {
                    if let Some(v) = d.verts.get(a * d.nr) {
                        verts.push(*v);
                    }
                }
                let t = triangulate_disp_raw(&verts, d.col, d.rt, true)?;
                back_caps.push(t);
            }
            if cu_flag & CU_FRONT != 0 && d.flags & DL_FRONT_CURVE != 0 {
                let mut verts = Vec::with_capacity(d.parts);
                for a in 0..d.parts {
                    if let Some(v) = d.verts.get(a * d.nr + d.nr.saturating_sub(1)) {
                        verts.push(*v);
                    }
                }
                let t = triangulate_disp_raw(&verts, d.col, d.rt, false)?;
                front_caps.push(t);
            }
        }
    }
    let mut filled: Vec<DispList> = Vec::new();
    for d in disp.iter() {
        if d.kind != Kind::Poly || d.nr < 3 {
            continue;
        }
        let t = triangulate_disp_raw(&d.verts, d.col, d.rt, false)?;
        filled.push(t);
    }
    disp.retain(|d| d.kind != Kind::Poly || d.nr < 3);
    front_caps.append(&mut back_caps);
    front_caps.append(&mut filled);
    front_caps.append(disp);
    *disp = front_caps;
    Some(())
}

fn triangulate_disp_raw(verts: &[[f32; 3]], col: i32, rt: i64, flip: bool) -> Option<DispList> {
    let mut tris = ear_clip(verts)?;
    if flip {
        for t in &mut tris {
            t.swap(1, 2);
        }
    }
    Some(DispList {
        kind: Kind::Index3,
        verts: verts.to_vec(),
        parts: tris.len(),
        nr: verts.len(),
        flags: 0,
        col,
        rt,
        tris,
    })
}

fn disp_to_mesh(disp: Vec<DispList>) -> Option<Mesh> {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut face_offsets: Vec<i32> = vec![0];
    let mut corner_verts: Vec<i32> = Vec::new();
    let mut material_indices: Vec<i32> = Vec::new();
    let mut sharp_face: Vec<bool> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut raw_edges: Vec<[i32; 2]> = Vec::new();

    let to_i32 = |v: usize| -> Option<i32> { i32::try_from(v).ok() };
    for dl in &disp {
        to_i32(positions.len().checked_add(dl.verts.len())?)?;
        let is_smooth = dl.rt & CU_SMOOTH != 0;
        match dl.kind {
            Kind::Segm => {
                let start = positions.len();
                positions.extend_from_slice(&dl.verts);
                for a in 0..dl.parts {
                    let ofs = a * dl.nr;
                    for b in 1..dl.nr {
                        raw_edges.push([to_i32(start + ofs + b - 1)?, to_i32(start + ofs + b)?]);
                    }
                }
            }
            Kind::Poly => {
                let start = positions.len();
                positions.extend_from_slice(&dl.verts);
                for a in 0..dl.parts {
                    let ofs = a * dl.nr;
                    for b in 0..dl.nr {
                        let v1 = start + ofs + b;
                        let v2 = if b == dl.nr - 1 {
                            start + ofs
                        } else {
                            start + ofs + b + 1
                        };
                        raw_edges.push([to_i32(v1)?, to_i32(v2)?]);
                    }
                }
            }
            Kind::Index3 => {
                let start = positions.len();
                positions.extend_from_slice(&dl.verts);
                for tri in &dl.tris {
                    let a = start + tri[0] as usize;
                    let b = start + tri[1] as usize;
                    let c = start + tri[2] as usize;
                    corner_verts.push(to_i32(a)?);
                    corner_verts.push(to_i32(b)?);
                    corner_verts.push(to_i32(c)?);
                    face_offsets.push(to_i32(corner_verts.len())?);
                    material_indices.push(dl.col);
                    sharp_face.push(!is_smooth);
                    let denom = dl.nr.saturating_sub(1).max(1) as f32;
                    for &v in &[a, b, c] {
                        let local = (v - start) as f32;
                        uvs.push([local / denom, 0.0]);
                    }
                }
            }
            Kind::Surf => {
                if dl.parts == 0 || dl.nr == 0 {
                    continue;
                }
                let start = positions.len();
                positions.extend_from_slice(&dl.verts);
                for tri in &dl.tris {
                    for &index in tri {
                        corner_verts.push(to_i32(start + index as usize)?);
                        let coordinate = (index as usize % dl.nr) as f32 / dl.nr as f32;
                        uvs.push([coordinate, f32::from(index as usize >= dl.nr)]);
                    }
                    face_offsets.push(to_i32(corner_verts.len())?);
                    material_indices.push(dl.col);
                    sharp_face.push(true);
                }
                let cyc_u = dl.flags & DL_CYCL_U != 0;
                let cyc_v = dl.flags & DL_CYCL_V != 0;
                for a in 0..dl.parts {
                    if !cyc_v && a == dl.parts - 1 {
                        break;
                    }
                    let nr = dl.nr;
                    let (mut p1, mut p2, mut p3, mut p4, b0) = if cyc_u {
                        let p1 = start + nr * a;
                        let p2 = p1 + nr - 1;
                        (p1, p2, p1 + nr, p2 + nr, 0usize)
                    } else {
                        let p2 = start + nr * a;
                        let p1 = p2 + 1;
                        let p3 = p1 + nr;
                        let p4 = p2 + nr;
                        (p1, p2, p3, p4, 1usize)
                    };
                    if cyc_v && a == dl.parts - 1 {
                        p3 -= dl.parts * nr;
                        p4 -= dl.parts * nr;
                    }
                    let mut b = b0;
                    while b < nr {
                        let corners = [p1, p3, p4, p2];
                        if corners
                            .iter()
                            .any(|&c| c < start || c >= start + dl.verts.len())
                        {
                            return None;
                        }
                        for &c in &corners {
                            corner_verts.push(to_i32(c)?);
                        }
                        face_offsets.push(to_i32(corner_verts.len())?);
                        material_indices.push(dl.col);
                        sharp_face.push(!is_smooth);
                        let mut orco_u = nr.saturating_sub(1);
                        let mut orco_v = dl.parts.saturating_sub(1);
                        if cyc_u {
                            orco_u += 1;
                            if cyc_v {
                                orco_v += 1;
                            }
                        } else if cyc_v {
                            orco_v += 1;
                        }
                        let denom_u = orco_u.max(1) as f32;
                        let denom_v = orco_v.max(1) as f32;
                        for (i, &c) in corners.iter().enumerate() {
                            let v = c - start;
                            let mut u = (v / nr) as f32 / denom_v;
                            let mut vv = (v % nr) as f32 / denom_u;
                            if (i == 1 || i == 2) && u == 0.0 {
                                u = 1.0;
                            }
                            if (i == 0 || i == 1) && vv == 0.0 {
                                vv = 1.0;
                            }
                            uvs.push([u, vv]);
                        }
                        p4 = p3;
                        p3 += 1;
                        p2 = p1;
                        p1 += 1;
                        b += 1;
                    }
                }
            }
        }
    }

    if positions.iter().any(|p| p.iter().any(|x| !x.is_finite()))
        || uvs.iter().any(|p| p.iter().any(|x| !x.is_finite()))
    {
        return None;
    }
    if positions.len() > i32::MAX as usize {
        return None;
    }

    let mut edges: Vec<[i32; 2]> = Vec::new();
    let mut edge_map: HashMap<(i32, i32), i32> = HashMap::new();
    let mut corner_edges: Vec<i32> = vec![0; corner_verts.len()];
    let face_count = face_offsets.len() - 1;
    if face_count > 0 {
        for f in 0..face_count {
            let s = face_offsets[f] as usize;
            let e = face_offsets[f + 1] as usize;
            for c in s..e {
                let a = corner_verts[c];
                let b = corner_verts[if c + 1 == e { s } else { c + 1 }];
                let key = if a < b { (a, b) } else { (b, a) };
                let idx = if let Some(&idx) = edge_map.get(&key) {
                    idx
                } else {
                    let idx = to_i32(edges.len())?;
                    edges.push([key.0, key.1]);
                    edge_map.insert(key, idx);
                    idx
                };
                corner_edges[c] = idx;
            }
        }
    }
    {
        for &e in &raw_edges {
            let key = if e[0] < e[1] {
                (e[0], e[1])
            } else {
                (e[1], e[0])
            };
            if let std::collections::hash_map::Entry::Vacant(slot) = edge_map.entry(key) {
                let idx = to_i32(edges.len())?;
                edges.push([key.0, key.1]);
                slot.insert(idx);
            }
        }
    }

    let normals = compute_normals(&positions, &corner_verts, &face_offsets);
    let uv_arc: Arc<[[f32; 2]]> = if uvs.is_empty() {
        Arc::from(Vec::<[f32; 2]>::new())
    } else {
        Arc::from(uvs)
    };
    let uv_maps = if face_count > 0 {
        vec![Float2Attribute {
            name: "UVMap".to_string(),
            domain: MeshDomain::Corner,
            values: uv_arc.clone(),
        }]
    } else {
        Vec::new()
    };
    Some(Mesh {
        old: 0,
        name: String::new(),
        positions,
        edges,
        corner_verts,
        corner_edges,
        face_offsets,
        uvs: uv_arc.clone(),
        float2_attributes: if face_count > 0 {
            vec![Float2Attribute {
                name: "UVMap".to_string(),
                domain: MeshDomain::Corner,
                values: uv_arc,
            }]
        } else {
            Vec::new()
        },
        uv_maps,
        material_indices,
        sharp_face,
        sharp_edge: Vec::new(),
        vertex_groups: Vec::new(),
        weights: Vec::new(),
        custom_normals: None,
        normals,
        colors: Vec::new(),
    })
}

fn compute_normals(positions: &[[f32; 3]], corners: &[i32], offsets: &[i32]) -> Vec<[f32; 3]> {
    let mut sums = vec![[0.0f32; 3]; positions.len()];
    let mut used = vec![false; positions.len()];
    for pair in offsets.windows(2) {
        let start = pair[0] as usize;
        let verts = corners.get(start..pair[1] as usize).unwrap_or(&[]);
        if verts.len() < 3 {
            continue;
        }
        let mut n = [0.0f32; 3];
        let mut a = match positions.get(verts[verts.len() - 1] as usize) {
            Some(&p) => p,
            None => continue,
        };
        for &vi in verts {
            let Some(&b) = positions.get(vi as usize) else {
                continue;
            };
            n[0] += (a[1] - b[1]) * (a[2] + b[2]);
            n[1] += (a[2] - b[2]) * (a[0] + b[0]);
            n[2] += (a[0] - b[0]) * (a[1] + b[1]);
            a = b;
        }
        let d = v_dot(n, n);
        let normal = if d > 1e-35 {
            v_mul(n, 1.0 / d.sqrt())
        } else {
            [0.0, 0.0, 1.0]
        };
        for (i, &vi) in verts.iter().enumerate() {
            let idx = vi as usize;
            let Some(&p) = positions.get(idx) else {
                continue;
            };
            let Some(&prev) = positions.get(verts[(i + verts.len() - 1) % verts.len()] as usize)
            else {
                continue;
            };
            let Some(&next) = positions.get(verts[(i + 1) % verts.len()] as usize) else {
                continue;
            };
            let aa = v_norm(v_sub(prev, p));
            let bb = v_norm(v_sub(next, p));
            let angle = v_dot(aa, bb).clamp(-1.0, 1.0).acos();
            used[idx] = true;
            for k in 0..3 {
                sums[idx][k] += normal[k] * angle;
            }
        }
    }
    for (i, sum) in sums.iter_mut().enumerate() {
        *sum = v_norm(if used[i] { *sum } else { positions[i] });
    }
    sums
}

/// Arc-length table for Array fit and Curve deformation. Blender's path
/// cache uses the first spline; the render and viewport resolutions can
/// differ. Rotation samples use Blender's WXYZ convention.
pub struct DeformPath {
    points: Vec<BevPoint>,
    ends: Vec<f32>,
    cyclic: bool,
    pub stretch: bool,
    pub bounds_off: bool,
    radius: bool,
}

impl DeformPath {
    pub fn read(file: &Blend<'_>, object: u64) -> Option<Self> {
        let ob = file.get(object)?;
        let cu = ob.follow("data")?;
        if ob.ty() != "Object"
            || ob.int("type") != 2
            || cu.ty() != "Curve"
            || cu.ptr("key") != 0
            || cu.ptr("adt") != 0
            || ob.list("modifiers").next().is_some()
        {
            return None;
        }
        let flags = cu.int("flag");
        let render_resolution = if file.evaluation() == crate::scene::InstanceMode::Render {
            cu.int("resolu_ren")
        } else {
            0
        };
        let n = cu.list("nurb").next()?;
        let spec = read_nurb(n, render_resolution)?;
        let smooth = cu.float("twist_smooth");
        if !smooth.is_finite() {
            return None;
        }
        let twist = int_field(cu, &["twist_mode"], CU_TWIST_MINIMUM);
        let three = flags & CU_3D != 0;
        let (mut points, cyclic) = make_bev_list(&spec, three, true, twist, smooth)??;
        if points.len() < 2 {
            return None;
        }
        orient_2d_or_3d(&mut points, cyclic, three, twist, smooth, spec.resolution);
        let segments = points.len() - usize::from(!cyclic);
        let mut ends = Vec::with_capacity(segments);
        let mut length = 0.;
        for i in 0..segments {
            let d = v_len(v_sub(points[(i + 1) % points.len()].vec, points[i].vec));
            let next = length + d;
            if !next.is_finite() || next <= length {
                return None;
            }
            ends.push(next);
            length = next;
        }
        Some(Self {
            points,
            ends,
            cyclic,
            stretch: flags & (1 << 7) != 0,
            bounds_off: flags & (1 << 6) != 0,
            radius: flags & CU_PATH_RADIUS != 0,
        })
    }

    pub fn length(&self) -> f32 {
        *self.ends.last().unwrap()
    }

    pub fn sample(&self, mut t: f32) -> Option<([f32; 3], [f32; 4], f32)> {
        if !t.is_finite() {
            return None;
        }
        if self.cyclic {
            t = t.rem_euclid(1.);
        }
        let distance = t * self.length();
        let i = self
            .ends
            .partition_point(|&v| v < distance)
            .min(self.ends.len() - 1);
        let prev = if i == 0 { 0. } else { self.ends[i - 1] };
        let u = (distance - prev) / (self.ends[i] - prev);
        let a = &self.points[i];
        let b = &self.points[(i + 1) % self.points.len()];
        let point = v_add(v_mul(a.vec, 1. - u), v_mul(b.vec, u));
        let clamped = u.clamp(0., 1.);
        let radius = if self.radius {
            a.radius * (1. - clamped) + b.radius * clamped
        } else {
            1.
        };
        let quat = qt_normalize(qt_interp(a.quat, b.quat, clamped));
        Some((point, quat, radius))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tilt_rotates_one_end_and_closed_bisectors_follow_the_ring() -> crate::Result<()> {
        let mut file = Blend::parse(include_bytes!("../tests/instances.blend"))?;
        let cu = file.ids("CU").next().unwrap();
        let id = cu.old();
        let p = cu.list("nurb").next().unwrap().array("bp").next().unwrap();
        let addr = p.old();
        let tilt = p
            .field("alfa")
            .or_else(|| p.field("tilt"))
            .unwrap()
            .offset();
        let original = tessellate(&file, id).unwrap();
        file.patch_in(id, addr, tilt, &[std::f32::consts::FRAC_PI_2])?;
        let rotated = tessellate(&file, id).unwrap();
        let half = rotated.positions.len() / 2;
        for (&a, &b) in original.positions[..half].iter().zip(&rotated.positions) {
            assert!(v_len(v_sub([-a[1], a[0], a[2]], b)) < 1e-5);
        }
        assert_eq!(original.positions[half..], rotated.positions[half..]);

        let mut square =
            [[1., 1., 0.], [-1., 1., 0.], [-1., -1., 0.], [1., -1., 0.]].map(|vec| BevPoint {
                vec,
                ..Default::default()
            });
        bevel_list_calc_bisect(&mut square, true);
        for point in square {
            assert!(v_dot(point.vec, point.dir).abs() < 1e-6);
            assert!(v_cross(point.vec, point.dir)[2] > 1.);
        }
        Ok(())
    }

    #[test]
    fn extruded_front_and_back_faces_point_outward() {
        let points = [[0., 1.], [1., 1.], [1., 0.], [0., 0.]];
        let verts = points
            .into_iter()
            .flat_map(|[x, y]| [[x, y, -0.2], [x, y, 0.2]])
            .collect();
        let mut list = vec![DispList {
            kind: Kind::Surf,
            verts,
            parts: 4,
            nr: 2,
            flags: DL_FRONT_CURVE | DL_BACK_CURVE | DL_CYCL_V,
            col: 0,
            rt: 0,
            tris: vec![],
        }];
        fill_2d_disp(&mut list, CU_FRONT | CU_BACK).unwrap();
        let mesh = disp_to_mesh(list).unwrap();
        assert_eq!(mesh.face_count(), 8);
        assert!(mesh.positions[0][2] > 0.);
        for f in 0..mesh.face_count() {
            let face = mesh.face_verts(f).unwrap();
            let [a, b, c] = [0, 1, 2].map(|i| mesh.positions[face[i] as usize]);
            let n = v_cross(v_sub(b, a), v_sub(c, a));
            assert!(v_dot(n, v_sub(a, [0.5, 0.5, 0.])) > 0.);
        }
    }

    #[test]
    fn closed_profile_reuses_rings_and_preserves_winding() -> crate::Result<()> {
        let mut file = Blend::parse(include_bytes!("../tests/instances.blend"))?;
        let curve = file.ids("CU").next().unwrap();
        let old = curve.old();
        let flag = curve.field("flag").unwrap();
        let offset = flag.offset();
        let size = flag.bytes().len();
        let bits = curve.int("flag") | CU_FILL_CAPS;
        file.data_mut(old)?[offset..offset + size].copy_from_slice(&bits.to_le_bytes()[..size]);
        let mesh = tessellate(&file, old).unwrap();
        let mut directed = std::collections::HashSet::new();
        let mut volume = 0.;
        for i in 0..mesh.face_count() {
            let face = mesh.face_verts(i).unwrap();
            for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
                assert!(directed.insert((a, b)));
            }
            for j in 1..face.len() - 1 {
                let [a, b, c] = [0, j, j + 1].map(|k| mesh.positions[face[k] as usize]);
                volume += v_dot(a, v_cross(b, c)) / 6.;
            }
        }
        assert!(directed.iter().all(|&(a, b)| directed.contains(&(b, a))));
        assert!((0.3..0.4).contains(&volume));
        Ok(())
    }

    #[test]
    fn rational_quadratic_quarter_circle_and_bezier_endpoint() {
        let points = [
            [1., 0., 0., 1.],
            [1., 1., 0., std::f32::consts::FRAC_1_SQRT_2],
            [0., 1., 0., 1.],
        ]
        .map(|vec| BPointData {
            vec,
            radius: 1.,
            tilt: 0.,
        });
        let mut knots = [0.; 7];
        calc_knots(&mut knots, 3, 3, CU_NURB_ENDPOINT);
        let spec = NurbSpec {
            kind: NurbKind::Nurbs {
                points: points.to_vec(),
                order: 3,
                knots: knots.to_vec(),
            },
            pntsu: 3,
            resolution: 16,
            mat_nr: 0,
            flag: 0,
            cyclic: false,
            tilt_interp: 0,
            radius_interp: 0,
            charidx: 0,
        };
        let samples = nurb_make_curve(&spec, 16).unwrap();
        assert_eq!(samples.len(), 32);
        for p in samples {
            assert!((v_len(p.vec) - 1.).abs() < 1e-5);
        }
        let samples = forward_diff_vec([0.; 3], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.], 16);
        assert!(v_len(v_sub(samples[8], [0.75, 0.5, 0.])) < 1e-5);
    }
}
