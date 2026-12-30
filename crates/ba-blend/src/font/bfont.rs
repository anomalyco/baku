//! Text layout, curve sampling and 2D fill/extrude with the built-in font.
//!
//! Mirrors Blender 5.3's legacy FONT evaluator for the built-in <builtin>
//! VFont: glyph splines from [super::builtin], f32 text layout, cyclic Bezier
//! sampling with resolution_u, polygon cap triangulation and the
//! extruded side grid, with per-loop UV coordinates.

use super::builtin::{self, Glyph, Point, Spline};
use super::{point_in_ring, signed_area, triangulate_group};
use crate::mesh::{Float2Attribute, Mesh, MeshDomain};
use std::collections::HashMap;
use std::sync::Arc;

const CU_3D: i64 = 1 << 0;
const CU_FRONT: i64 = 1 << 1;
const CU_BACK: i64 = 1 << 2;
const HD_VECT: bool = true;

struct Layout {
    size: f32,
    extrude: f32,
    widfac: f32,
    resolu: usize,
    spacing: f32,
    wordspace: f32,
    spacemode: i64,
    align_y: i64,
    xof: f32,
    yof: f32,
    flag: i64,
}

fn curve_text<'a>(curve: crate::Value<'a>) -> Option<&'a [u8]> {
    let str_ptr = curve.data("str")?;
    let len = usize::try_from(curve.int("len_bytes").max(curve.int("len"))).ok()?;
    let raw = if len == 0 {
        let n = str_ptr
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(str_ptr.len());
        str_ptr.get(..n)?
    } else {
        str_ptr.get(..len)?
    };
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    raw.get(..end)
}

fn read_layout(curve: crate::Value<'_>) -> Option<Layout> {
    let bevel = curve
        .field("bevel_radius")
        .or_else(|| curve.field("ext2"))
        .map_or(0.0, |f| f.float(""));
    if !bevel.is_finite() || bevel != 0.0 {
        return None;
    }
    let extrude = curve
        .field("extrude")
        .or_else(|| curve.field("ext1"))
        .map_or(0.0, |f| f.float(""));
    if !extrude.is_finite() || extrude < 0.0 {
        return None;
    }
    let widfac = curve
        .field("offset")
        .or_else(|| curve.field("width"))
        .map_or(1.0, |f| f.float(""))
        - 1.0;
    if !widfac.is_finite() {
        return None;
    }
    let size = curve.field("fsize").map_or(1.0, |_| curve.float("fsize"));
    if !size.is_finite() || size <= 0.0 {
        return None;
    }
    let spacing = curve
        .field("spacing")
        .map_or(1.0, |_| curve.float("spacing"));
    if !spacing.is_finite() || spacing < 0.0 {
        return None;
    }
    let wordspace = curve
        .field("wordspace")
        .map_or(1.0, |_| curve.float("wordspace"));
    if !wordspace.is_finite() || wordspace < 0.0 {
        return None;
    }
    let spacemode = curve
        .field("spacemode")
        .map_or(0, |_| curve.int("spacemode"));
    if !(0..=4).contains(&spacemode) {
        return None;
    }
    let align_y = curve.field("align_y").map_or(1, |_| curve.int("align_y"));
    if !(0..=4).contains(&align_y) {
        return None;
    }
    let xof = curve.field("xof").map_or(0.0, |_| curve.float("xof"));
    let yof = curve.field("yof").map_or(0.0, |_| curve.float("yof"));
    if !xof.is_finite() || !yof.is_finite() {
        return None;
    }
    let flag = curve.field("flag").map_or(6, |_| curve.int("flag"));
    if flag & CU_3D != 0 {
        return None;
    }
    let mut resolu = curve.field("resolu").map_or(12, |_| curve.int("resolu"));
    if resolu <= 0 {
        resolu = 12;
    }
    Some(Layout {
        size,
        extrude,
        widfac,
        resolu: usize::try_from(resolu).ok()?,
        spacing,
        wordspace,
        spacemode,
        align_y,
        xof,
        yof,
        flag,
    })
}

fn forward_diff(q0: f32, q1: f32, q2: f32, q3: f32, it: usize, out: &mut Vec<f32>) {
    let mut f = it as f32;
    let rt0 = q0;
    let rt1 = 3.0 * (q1 - q0) / f;
    f *= f;
    let rt2 = 3.0 * (q0 - 2.0 * q1 + q2) / f;
    f *= it as f32;
    let rt3 = (q3 - q0 + 3.0 * (q1 - q2)) / f;
    let mut c0 = rt0;
    let mut c1 = rt1 + rt2 + rt3;
    let mut c2 = 2.0 * rt2 + 6.0 * rt3;
    let c3 = 6.0 * rt3;
    for _ in 0..it {
        out.push(c0);
        c0 += c1;
        c1 += c2;
        c2 += c3;
    }
}

fn sample_curve(
    spline: &Spline,
    resolu: usize,
    off_x: f32,
    off_y: f32,
    size: f32,
    out: &mut Vec<[f32; 2]>,
) -> Option<()> {
    let pts = &spline.points;
    let n = pts.len();
    if n < 2 {
        return None;
    }
    let tf = |p: Point| -> ([f32; 2], [f32; 2], [f32; 2]) {
        (
            [(p.co[0] + off_x) * size, (p.co[1] + off_y) * size],
            [(p.hr[0] + off_x) * size, (p.hr[1] + off_y) * size],
            [(p.hl[0] + off_x) * size, (p.hl[1] + off_y) * size],
        )
    };
    let co: Vec<[f32; 2]> = (0..n).map(|i| tf(pts[i]).0).collect();
    let hr: Vec<[f32; 2]> = (0..n).map(|i| tf(pts[i]).1).collect();
    let hl: Vec<[f32; 2]> = (0..n).map(|i| tf(pts[i]).2).collect();
    let mut tmp_x = Vec::new();
    tmp_x.try_reserve_exact(resolu).ok()?;
    let mut tmp_y = Vec::new();
    tmp_y.try_reserve_exact(resolu).ok()?;
    let mut push_bez = |a0: [f32; 2],
                        a1: [f32; 2],
                        a2: [f32; 2],
                        a3: [f32; 2],
                        out: &mut Vec<[f32; 2]>|
     -> Option<()> {
        tmp_x.clear();
        tmp_y.clear();
        forward_diff(a0[0], a1[0], a2[0], a3[0], resolu, &mut tmp_x);
        forward_diff(a0[1], a1[1], a2[1], a3[1], resolu, &mut tmp_y);
        for i in 0..resolu {
            out.push([tmp_x[i], tmp_y[i]]);
        }
        Some(())
    };
    // BKE_curve_bevelList_make() samples cyclic Beziers starting with the
    // closing segment (last -> first), then each segment in order.
    let mut prev = n - 1;
    let mut cur = 0usize;
    for _ in 0..n {
        if pts[prev].vr == HD_VECT && pts[cur].vl == HD_VECT {
            out.push(co[prev]);
        } else {
            push_bez(co[prev], hr[prev], hl[cur], co[cur], out)?;
        }
        prev = cur;
        cur += 1;
        if cur >= n {
            cur = 0;
        }
    }
    Some(())
}

fn bevel_prepare(contours: &mut [Vec<[f32; 2]>], resolu: usize) -> Option<()> {
    let threshold = 1e-5f32 / resolu as f32;
    let close = |a: [f32; 2], b: [f32; 2]| -> bool {
        (a[0] - b[0]).abs() <= threshold && (a[1] - b[1]).abs() <= threshold
    };
    // STEP 2: mark near-duplicate points, then rebuild each cyclic list.
    for pts in contours.iter_mut() {
        let n = pts.len();
        if n < 2 {
            continue;
        }
        let mut dupe = vec![false; n];
        let mut prev = n - 1;
        let mut cur = 0usize;
        for _ in 0..n - 1 {
            if close(pts[prev], pts[cur]) {
                dupe[prev] = true;
            }
            prev = cur;
            cur += 1;
            if cur >= n {
                cur = 0;
            }
        }
        if dupe.iter().any(|&d| d) {
            let kept: Vec<[f32; 2]> = pts
                .iter()
                .enumerate()
                .filter_map(|(i, &p)| (!dupe[i]).then_some(p))
                .collect();
            if kept.len() < 3 {
                return None;
            }
            *pts = kept;
        }
    }
    // STEP 3: turning direction and hole parity per glyph.
    let n = contours.len();
    let mut left = vec![0.0f32; n];
    let mut dir = vec![0u8; n];
    for (i, pts) in contours.iter().enumerate() {
        let mut min = pts[0][0];
        let mut min_i = 0usize;
        for (j, p) in pts.iter().enumerate() {
            if min > p[0] {
                min = p[0];
                min_i = j;
            }
        }
        left[i] = min;
        let nr = pts.len();
        let p1 = pts[min_i];
        let p0 = pts[(min_i + nr - 1) % nr];
        let p2 = pts[(min_i + 1) % nr];
        let inp = (p1[0] - p0[0]) * (p0[1] - p2[1]) + (p0[1] - p1[1]) * (p0[0] - p2[0]);
        dir[i] = if inp > 0.0 { 1 } else { 0 };
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| left[a].total_cmp(&left[b]));
    let mut hole = vec![0u8; n];
    for oi in 1..n {
        let i = order[oi];
        // Contours are per-character; the caller has already separated them,
        // so every earlier contour here belongs to the same character.
        let sample = contours[i][0];
        for oj in (0..oi).rev() {
            let j = order[oj];
            let ring: Vec<[f64; 2]> = contours[j]
                .iter()
                .map(|p| [f64::from(p[0]), f64::from(p[1])])
                .collect();
            if point_in_ring([f64::from(sample[0]), f64::from(sample[1])], &ring) == Some(true) {
                hole[i] = 1 - hole[j];
                break;
            }
        }
    }
    for i in 0..n {
        if hole[i] == dir[i] {
            contours[i].reverse();
        }
    }
    Some(())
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
    let half = if dot.abs() >= 1.0 {
        std::f32::consts::FRAC_PI_2
    } else {
        dot.clamp(-1.0, 1.0).acos() * 0.5
    };
    let mut denom = half.sin();
    if denom == 0.0 {
        denom = 1.0;
    }
    let mut x3 = x1 - x2;
    let mut y3 = y1 - y2;
    if x3 == 0.0 && y3 == 0.0 {
        x3 = y1;
        y3 = -x1;
    } else {
        let len = (x3 * x3 + y3 * y3).sqrt();
        x3 /= len;
        y3 /= len;
    }
    (-y3 / denom, x3 / denom)
}

fn seg_intersection_2d(a0: [f32; 2], a1: [f32; 2], b0: [f32; 2], b1: [f32; 2]) -> Option<[f32; 2]> {
    let dax = a1[0] - a0[0];
    let day = a1[1] - a0[1];
    let dbx = b1[0] - b0[0];
    let dby = b1[1] - b0[1];
    let denom = dax * dby - day * dbx;
    if denom.abs() <= 1e-12 {
        return None;
    }
    let rx = b0[0] - a0[0];
    let ry = b0[1] - a0[1];
    let t = (rx * dby - ry * dbx) / denom;
    let u = (rx * day - ry * dax) / denom;
    if (-0.05..=1.05).contains(&t) && (-0.05..=1.05).contains(&u) {
        let p = [a0[0] + t * dax, a0[1] + t * day];
        (p[0].is_finite() && p[1].is_finite()).then_some(p)
    } else {
        None
    }
}

fn apply_curve_offset(contours: &mut [Vec<[f32; 2]>], widfac: f32) -> Option<()> {
    if widfac == 0.0 {
        return Some(());
    }
    for pts in contours.iter_mut() {
        let nr = pts.len();
        if nr < 3 {
            return None;
        }
        let orig = pts.clone();
        let mut shifted = Vec::with_capacity(nr);
        for k in 0..nr {
            let p0 = orig[(k + nr - 1) % nr];
            let p1 = orig[k];
            let p2 = orig[(k + 1) % nr];
            let (sina, cosa) =
                calc_bevel_sin_cos(p1[0] - p0[0], p1[1] - p0[1], p1[0] - p2[0], p1[1] - p2[1]);
            let q = [p1[0] + widfac * sina, p1[1] + widfac * cosa];
            if !q[0].is_finite() || !q[1].is_finite() {
                return None;
            }
            shifted.push(q);
        }
        // Collapse local retrograde miter bow-ties at narrow concave crotches.
        let mut orig_cur = orig;
        for _ in 0..nr {
            let m = shifted.len();
            if m < 5 || orig_cur.len() != m {
                break;
            }
            let mut collapsed = false;
            for k in 0..m {
                let next = (k + 1) % m;
                let odx = orig_cur[next][0] - orig_cur[k][0];
                let ody = orig_cur[next][1] - orig_cur[k][1];
                let sdx = shifted[next][0] - shifted[k][0];
                let sdy = shifted[next][1] - shifted[k][1];
                if odx * sdx + ody * sdy < 0.0 {
                    let prev = (k + m - 1) % m;
                    let next2 = (k + 2) % m;
                    let hit = seg_intersection_2d(
                        shifted[prev],
                        shifted[k],
                        shifted[next],
                        shifted[next2],
                    )
                    .unwrap_or([
                        0.5 * (shifted[k][0] + shifted[next][0]),
                        0.5 * (shifted[k][1] + shifted[next][1]),
                    ]);
                    let mid_orig = [
                        0.5 * (orig_cur[k][0] + orig_cur[next][0]),
                        0.5 * (orig_cur[k][1] + orig_cur[next][1]),
                    ];
                    shifted[k] = hit;
                    orig_cur[k] = mid_orig;
                    shifted.remove(next);
                    orig_cur.remove(next);
                    collapsed = true;
                    break;
                }
            }
            if !collapsed {
                break;
            }
        }
        if shifted.len() < 3 {
            return None;
        }
        *pts = shifted;
    }
    Some(())
}

/// Relaxed ear-clipping fallback for a single offset glyph ring whose miter
/// dilation leaves a mild self-overlap pinch (such as lowercase 'm').
fn clip_offset_ring(ring_ids: &[usize], points: &[[f64; 2]]) -> Option<Vec<[usize; 3]>> {
    if ring_ids.len() < 3 {
        return None;
    }
    let orient2d = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| -> f64 {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    let in_tri = |p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]| -> bool {
        let eps = 1e-9;
        orient2d(a, b, p) >= -eps && orient2d(b, c, p) >= -eps && orient2d(c, a, p) >= -eps
    };
    let mut ring: Vec<usize> = ring_ids.to_vec();
    let mut tris = Vec::with_capacity(ring.len() - 2);
    let mut cursor = 0usize;
    while ring.len() > 3 {
        let n = ring.len();
        let mut strict_ear = None;
        let mut best_convex: Option<(usize, usize, f64)> = None;
        for step in 0..n {
            let j = (cursor + step) % n;
            let ia = ring[(j + n - 1) % n];
            let ib = ring[j];
            let ic = ring[(j + 1) % n];
            let (a, b, c) = (points[ia], points[ib], points[ic]);
            let area2 = orient2d(a, b, c);
            if area2 <= 1e-9 {
                continue;
            }
            let mut blockers = 0usize;
            for &q in &ring {
                if q == ia || q == ib || q == ic {
                    continue;
                }
                if in_tri(points[q], a, b, c) {
                    blockers += 1;
                }
            }
            if blockers == 0 {
                strict_ear = Some((j, [ia, ib, ic]));
                break;
            }
            if best_convex.is_none_or(|(_, b_cnt, b_area)| {
                blockers < b_cnt || (blockers == b_cnt && area2 < b_area)
            }) {
                best_convex = Some((j, blockers, area2));
            }
        }
        if let Some((j, tri)) = strict_ear {
            tris.push(tri);
            ring.remove(j);
            cursor = j % ring.len();
        } else if let Some((j, _, _)) = best_convex {
            let ia = ring[(j + n - 1) % n];
            let ib = ring[j];
            let ic = ring[(j + 1) % n];
            tris.push([ia, ib, ic]);
            ring.remove(j);
            cursor = j % ring.len();
        } else {
            // Only degenerate/inverted pinch vertices remain; drop the smallest-magnitude corner.
            let j = (0..n)
                .min_by(|&x, &y| {
                    let ax = orient2d(
                        points[ring[(x + n - 1) % n]],
                        points[ring[x]],
                        points[ring[(x + 1) % n]],
                    )
                    .abs();
                    let ay = orient2d(
                        points[ring[(y + n - 1) % n]],
                        points[ring[y]],
                        points[ring[(y + 1) % n]],
                    )
                    .abs();
                    ax.total_cmp(&ay)
                })
                .unwrap_or(0);
            ring.remove(j);
            cursor = j % ring.len();
        }
    }
    if orient2d(points[ring[0]], points[ring[1]], points[ring[2]]) > 1e-9 {
        tris.push([ring[0], ring[1], ring[2]]);
    }
    (!tris.is_empty()).then_some(tris)
}

struct CharCaps {
    contours: Vec<Vec<[f32; 2]>>,
}

fn triangulate_char(contours: &[Vec<[f32; 2]>], size: f32) -> Option<Vec<[usize; 3]>> {
    let count = contours.len();
    if count == 0 {
        return Some(Vec::new());
    }
    // The shared ear clipper uses absolute tolerances in font units.
    // Undo layout translation and scale only for geometric predicates;
    // preserve the exact sampled coordinates in the resulting mesh.
    let origin = contours.first()?.first()?.map(f64::from);
    let units = 1000. / f64::from(size);
    let mut points: Vec<[f64; 2]> = Vec::new();
    let mut ids: Vec<Vec<usize>> = Vec::with_capacity(count);
    let mut areas = Vec::with_capacity(count);
    for c in contours {
        if c.len() < 3 {
            return None;
        }
        let first = points.len();
        let mut ring = Vec::with_capacity(c.len());
        for &p in c {
            if !p[0].is_finite() || !p[1].is_finite() {
                return None;
            }
            let id = points.len();
            points.push(std::array::from_fn(|i| {
                (f64::from(p[i]) - origin[i]) * units
            }));
            ring.push(id);
        }
        areas.push(signed_area(&points[first..]));
        ids.push(ring);
    }
    let mut depths = vec![0usize; count];
    let mut parents: Vec<Option<usize>> = vec![None; count];
    for i in 0..count {
        let sample = points[ids[i][0]];
        let mut parent: Option<(usize, f64)> = None;
        let mut depth = 0usize;
        for j in 0..count {
            if i == j {
                continue;
            }
            let ring: Vec<[f64; 2]> = ids[j].iter().map(|&k| points[k]).collect();
            if point_in_ring(sample, &ring)? {
                let area = areas[j].abs();
                if area <= areas[i].abs() {
                    return None;
                }
                depth += 1;
                if parent.is_none_or(|(_, best)| area < best) {
                    parent = Some((j, area));
                }
            }
        }
        depths[i] = depth;
        parents[i] = parent.map(|(j, _)| j);
    }
    let mut oriented: Vec<Vec<usize>> = Vec::with_capacity(count);
    for i in 0..count {
        let want_positive = depths[i].is_multiple_of(2);
        let mut ring = ids[i].clone();
        if (areas[i] > 0.0) != want_positive {
            ring.reverse();
        }
        oriented.push(ring);
    }
    let mut triangles = Vec::new();
    for i in 0..count {
        if !depths[i].is_multiple_of(2) {
            continue;
        }
        let mut holes: Vec<Vec<usize>> = Vec::new();
        for j in 0..count {
            if parents[j] == Some(i) {
                holes.push(oriented[j].clone());
            }
        }
        let tris = match triangulate_group(&oriented[i], &holes, &points) {
            Some(t) => t,
            None if holes.is_empty() => clip_offset_ring(&oriented[i], &points)?,
            None => return None,
        };
        triangles.extend_from_slice(&tris);
    }
    Some(triangles)
}

pub fn tessellate(curve: crate::Value<'_>) -> Option<Mesh> {
    let text_bytes = curve_text(curve)?;
    let text = std::str::from_utf8(text_bytes).ok()?;
    if text.is_empty() {
        return None;
    }
    for ch in text.chars() {
        if ch.is_control() || ch == '\t' || ch == '\r' || ch == '\n' {
            return None;
        }
    }
    build(text, read_layout(curve)?)
}

fn build(text: &str, lay: Layout) -> Option<Mesh> {
    let size = lay.size;
    let cu_offset_x = if size != 0.0 { lay.xof / size } else { 0.0 };
    let cu_offset_y = if size != 0.0 { lay.yof / size } else { 0.0 };

    // X layout in em units, matching vfont_to_curve().
    let xtrax_contract = lay.spacing < 1.0;
    let xtrax = if xtrax_contract {
        lay.spacing - 1.0
    } else {
        0.5 * lay.spacing - 0.5
    };
    let mut char_offsets: Vec<([f32; 2], &Glyph)> = Vec::with_capacity(text.chars().count());
    let mut offset_x = cu_offset_x;
    let offset_y = cu_offset_y;
    for ch in text.chars() {
        let glyph = builtin::glyph(ch as u32)?;
        let twidth = glyph.advance;
        let start_x = offset_x;
        char_offsets.push(([start_x, offset_y], glyph));
        let wsfac = if ch == ' ' { lay.wordspace } else { 1.0 };
        let extra = if xtrax_contract {
            xtrax * twidth
        } else {
            xtrax
        };
        offset_x += twidth * wsfac + extra;
        if !offset_x.is_finite() {
            return None;
        }
    }
    // At the line terminator the glyph width is zero. Contracted
    // spacing is proportional to width; positive tracking is constant
    // and must be removed once before centering/right justification.
    let total_offset = offset_x - xtrax.max(0.);
    let shift_x = match lay.spacemode {
        0 => 0.0,
        1 => (cu_offset_x - total_offset) * 0.5,
        2 => cu_offset_x - total_offset,
        _ => return None,
    };
    let yoff = match lay.align_y {
        0 | 3 => 0.0,
        1 => -builtin::ASCENT,
        2 => builtin::EM * 0.5 - builtin::ASCENT,
        4 => builtin::EM - builtin::ASCENT,
        _ => return None,
    };
    for (off, _) in &mut char_offsets {
        off[0] += shift_x;
        off[1] += yoff;
        if !off[0].is_finite() || !off[1].is_finite() {
            return None;
        }
    }

    // Sample glyph contours in character order (side walls follow this order).
    let mut chars: Vec<CharCaps> = Vec::new();
    for (off, glyph) in &char_offsets {
        let mut caps = CharCaps {
            contours: Vec::new(),
        };
        for spline in &glyph.splines {
            let mut pts = Vec::new();
            sample_curve(spline, lay.resolu, off[0], off[1], size, &mut pts)?;
            if pts.is_empty() {
                return None;
            }
            caps.contours.push(pts);
        }
        bevel_prepare(&mut caps.contours, lay.resolu)?;
        apply_curve_offset(&mut caps.contours, lay.widfac)?;
        chars.push(caps);
    }
    let fill_front = lay.flag & CU_FRONT != 0;
    let fill_back = lay.flag & CU_BACK != 0;
    let extrude = lay.extrude;
    let extruded = extrude != 0.0;

    // Build the evaluated mesh in Blender's displist order:
    // caps (front z=+, back z=-, characters reversed), then side walls.
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut faces: Vec<(Vec<i32>, bool)> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut face_mats: Vec<i32> = Vec::new();
    let mut face_sharp: Vec<bool> = Vec::new();

    let mut cap_z = Vec::new();
    if fill_front {
        cap_z.push(if extruded { extrude } else { 0.0 });
    }
    if fill_back && (extruded || !fill_front) {
        cap_z.push(if extruded { -extrude } else { 0.0 });
    }
    if cap_z.is_empty() && !extruded {
        return None;
    }
    for &z in &cap_z {
        for charidx in (0..chars.len()).rev() {
            let cap = &chars[charidx];
            if cap.contours.is_empty() {
                continue;
            }
            let local_start = positions.len();
            for contour in &cap.contours {
                for p in contour {
                    let x = p[0];
                    let y = p[1];
                    if !x.is_finite() || !y.is_finite() {
                        return None;
                    }
                    positions.push([x, y, z]);
                }
            }
            let local_count = positions.len() - local_start;
            if local_count < 3 {
                continue;
            }
            let tris = triangulate_char(&cap.contours, size)?;
            for [a, b, c] in tris {
                if a >= local_count || b >= local_count || c >= local_count {
                    return None;
                }
                let ia = i32::try_from(local_start + a).ok()?;
                let ib = i32::try_from(local_start + b).ok()?;
                let ic = i32::try_from(local_start + c).ok()?;
                let ordered = if z >= 0.0 { [ia, ib, ic] } else { [ia, ic, ib] };
                faces.push((vec![ordered[0], ordered[1], ordered[2]], true));
                face_mats.push(0);
                face_sharp.push(true);
                let denom = local_count.saturating_sub(1).max(1) as f32;
                for &v in &ordered {
                    let local = (v as usize - local_start) as f32;
                    uvs.push([local / denom, 0.0]);
                }
            }
        }
    }

    // Side wall grid: one DL_SURF per contour, rows = sampled points, 2 verts
    // per row ordered [z=-extrude, z=+extrude].
    if extruded {
        for contour in chars.iter().flat_map(|glyph| &glyph.contours) {
            let n = contour.len();
            if n < 2 {
                return None;
            }
            let start = positions.len();
            let added = n.checked_mul(2)?;
            i32::try_from(start.checked_add(added)?).ok()?;
            positions.try_reserve(added).ok()?;
            for p in contour {
                positions.push([p[0], p[1], -extrude]);
                positions.push([p[0], p[1], extrude]);
            }
            for row in 0..n {
                let next = (row + 1) % n;
                let p2 = (start + row * 2) as i32;
                let p1 = p2 + 1;
                let p4 = (start + next * 2) as i32;
                let p3 = p4 + 1;
                faces.push((vec![p1, p3, p4, p2], false));
                face_mats.push(0);
                face_sharp.push(false);
                let parts = n as f32;
                let local = [row * 2 + 1, next * 2 + 1, next * 2, row * 2];
                let mut uvs_face = Vec::with_capacity(4);
                for (i, &v) in local.iter().enumerate() {
                    let mut u = (v / 2) as f32 / parts;
                    let mut vv = (v % 2) as f32;
                    if (i == 1 || i == 2) && u == 0.0 {
                        u = 1.0;
                    }
                    if (i == 0 || i == 1) && vv == 0.0 {
                        vv = 1.0;
                    }
                    uvs_face.push([u, vv]);
                }
                uvs.extend_from_slice(&uvs_face);
            }
        }
    }

    if positions.is_empty() || faces.is_empty() {
        return None;
    }

    let face_count = faces.len();
    let mut corner_verts: Vec<i32> = Vec::new();
    let mut corner_edges: Vec<i32> = Vec::new();
    let mut face_offsets: Vec<i32> = Vec::with_capacity(face_count + 1);
    face_offsets.push(0);
    let mut edge_lookup: HashMap<(u32, u32), i32> = HashMap::new();
    let mut edges: Vec<[i32; 2]> = Vec::new();
    for (verts, _) in &faces {
        let n = verts.len();
        for k in 0..n {
            let a = verts[k];
            let b = verts[(k + 1) % n];
            corner_verts.push(a);
            let key = if a < b {
                (a as u32, b as u32)
            } else {
                (b as u32, a as u32)
            };
            let edge = if let Some(&idx) = edge_lookup.get(&key) {
                idx
            } else {
                let idx = i32::try_from(edges.len()).ok()?;
                edges.push([key.0 as i32, key.1 as i32]);
                edge_lookup.insert(key, idx);
                idx
            };
            corner_edges.push(edge);
        }
        face_offsets.push(i32::try_from(corner_verts.len()).ok()?);
    }

    // Side quads can have very different widths. Weight by corner
    // angle, as on ordinary meshes, rather than by the area of the wall.
    let normals =
        crate::mesh::vertex_normals(&positions, &corner_verts, &face_offsets, None).ok()?;

    let edge_count = edges.len();
    let uv_arc: Arc<[[f32; 2]]> = Arc::from(uvs);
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
        uvs: uv_arc,
        uv_maps,
        float2_attributes: Vec::new(),
        material_indices: face_mats,
        sharp_face: face_sharp,
        sharp_edge: vec![false; edge_count],
        vertex_groups: Vec::new(),
        weights: Vec::new(),
        custom_normals: None,
        normals,
        colors: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn label() -> Layout {
        Layout {
            size: 1.,
            extrude: 0.02,
            widfac: 0.,
            resolu: 12,
            spacing: 1.,
            wordspace: 1.,
            spacemode: 0,
            align_y: 0,
            xof: 0.,
            yof: 0.,
            flag: CU_FRONT | CU_BACK,
        }
    }

    /// Samples of the contours of `ch`: one per straight side, `resolu` per curve.
    fn samples(ch: char, resolu: usize) -> usize {
        let glyph = builtin::glyph(ch as u32).unwrap();
        let of = |points: &[Point]| {
            (0..points.len())
                .map(|i| {
                    let next = points[(i + 1) % points.len()];
                    if points[i].vr && next.vl { 1 } else { resolu }
                })
                .sum::<usize>()
        };
        glyph.splines.iter().map(|s| of(&s.points)).sum()
    }

    #[test]
    fn tracking_does_not_add_a_trailing_space_and_walls_bisect_the_corner() {
        let width = builtin::glyph('L' as u32).unwrap().advance;
        let left = build("L", label()).unwrap().positions[0][0];
        for (spacemode, spacing, shift) in [
            (1, 1.5, -0.5 * width),
            (2, 1.5, -width),
            (1, 0.8, -0.4 * width),
            (0, 1., 0.),
        ] {
            let mesh = build(
                "L",
                Layout {
                    spacemode,
                    spacing,
                    ..label()
                },
            )
            .unwrap();
            assert!((mesh.positions[0][0] - left - shift).abs() < 1e-6);
            let caps = 2 * samples('L', 12);
            assert_eq!(mesh.positions.len(), 2 * caps);
            for &[nx, ny, nz] in &mesh.normals[caps..] {
                assert!((nx.abs() - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
                assert!((nx.abs() - ny.abs()).abs() < 1e-6 && nz == 0.);
            }
        }
    }

    #[test]
    fn fine_side_walls_keep_every_sample() {
        let mesh = build(
            "O",
            Layout {
                resolu: 1025,
                flag: 0,
                ..label()
            },
        )
        .unwrap();
        let rows = samples('O', 1025);
        assert!(rows >= 16 * 1025);
        assert_eq!(mesh.positions.len(), 2 * rows);
        assert_eq!(mesh.face_count(), rows);
        assert_eq!(mesh.corner_verts.len(), mesh.uvs.len());
    }

    #[test]
    fn small_and_finely_sampled_curves_keep_both_caps() {
        // Contours and, among them, holes of each character.
        for (ch, size, resolu, contours, holes) in [
            ('.', 0.01, 12, 1, 0),
            ('!', 0.01, 12, 2, 0),
            ('i', 0.01, 12, 2, 0),
            ('j', 0.01, 12, 2, 0),
            ('S', 0.01, 12, 1, 0),
            ('8', 0.01, 12, 3, 2),
            ('S', 1., 64, 1, 0),
        ] {
            let mesh = build(
                &ch.to_string(),
                Layout {
                    size,
                    resolu,
                    ..label()
                },
            )
            .unwrap();
            let n = samples(ch, resolu);
            assert_eq!(mesh.positions.len(), 4 * n, "{ch}");
            // A ring of k points fills with k - 2 triangles; bridging a hole adds two.
            let cap = n - 2 * (contours - holes) + 2 * holes;
            let triangles = mesh.corner_verts.len() - 2 * mesh.face_count();
            assert_eq!(triangles, 2 * cap + 2 * n, "{ch}");
        }
    }

    #[test]
    fn every_printable_character_fills_its_outline() {
        assert!(builtin::glyph(31).is_none() && builtin::glyph(127).is_none());
        let space = builtin::glyph(' ' as u32).unwrap();
        assert!(space.splines.is_empty() && space.advance > 0.);
        for ch in '!'..='~' {
            let advance = builtin::glyph(ch as u32).unwrap().advance;
            assert!((0.2..1.1).contains(&advance), "{ch}: advance {advance}");
            let flat = Layout {
                extrude: 0.,
                flag: CU_FRONT,
                ..label()
            };
            let mesh = build(&ch.to_string(), flat).unwrap();
            for p in &mesh.positions {
                assert!((-0.1..1.1).contains(&p[0]), "{ch}: {p:?}");
                assert!((-0.3..0.9).contains(&p[1]), "{ch}: {p:?}");
            }
            let corner = |i: usize| mesh.positions[mesh.corner_verts[i] as usize];
            let mut filled = 0.;
            for t in 0..mesh.face_count() {
                let [a, b, c] = [corner(3 * t), corner(3 * t + 1), corner(3 * t + 2)];
                let area = 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]));
                assert!(area > -1e-6, "{ch}: flipped triangle {t}");
                filled += area;
            }
            // Boundary edges belong to one triangle; summed they enclose the outline.
            let mut sides = HashMap::new();
            for t in 0..mesh.face_count() {
                for k in 0..3 {
                    let (a, b) = (
                        mesh.corner_verts[3 * t + k],
                        mesh.corner_verts[3 * t + (k + 1) % 3],
                    );
                    *sides.entry((a, b)).or_insert(0) += 1;
                }
            }
            let mut outline = 0.;
            let mut open = 0;
            for (&(a, b), &count) in &sides {
                assert_eq!(count, 1, "{ch}: overlapping triangles");
                if !sides.contains_key(&(b, a)) {
                    let (p, q) = (mesh.positions[a as usize], mesh.positions[b as usize]);
                    outline += 0.5 * (p[0] * q[1] - q[0] * p[1]);
                    open += 1;
                }
            }
            assert_eq!(open, samples(ch, 12), "{ch}: boundary is not the outline");
            assert!(filled > 0.003 && filled < 0.5, "{ch}: area {filled}");
            assert!((filled - outline).abs() < 1e-4, "{ch}: {filled} {outline}");
        }
    }

    #[test]
    fn thickened_characters_gain_area_at_every_resolution() {
        let area = |ch: char, resolu, widfac| {
            let flat = Layout {
                extrude: 0.,
                flag: CU_FRONT,
                resolu,
                widfac,
                ..label()
            };
            let mesh = build(&ch.to_string(), flat)
                .unwrap_or_else(|| panic!("{ch} at resolution {resolu} and offset {widfac}"));
            let corner = |i: usize| mesh.positions[mesh.corner_verts[i] as usize];
            (0..mesh.face_count())
                .map(|t| {
                    let [a, b, c] = [corner(3 * t), corner(3 * t + 1), corner(3 * t + 2)];
                    0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
                })
                .sum::<f32>()
        };
        for ch in '!'..='~' {
            for resolu in [1, 12, 64] {
                let (plain, thick) = (area(ch, resolu, 0.), area(ch, resolu, 0.003));
                assert!(thick > plain, "{ch} at {resolu}: {plain} to {thick}");
            }
        }
    }
}
