//! Blender built-in Bfont text layout, curve sampling and 2D fill/extrude.
//!
//! Mirrors Blender 5.3's legacy FONT evaluator for the built-in <builtin>
//! VFont: glyph splines from [super::builtin], f32 text layout, cyclic Bezier
//! sampling with resolution_u, polygon cap triangulation and the
//! extruded side grid, with per-loop UV coordinates.

use super::builtin::{self, Glyph, Point, Spline};
use super::{
    Budget, MAX_CHARS, MAX_FACES, MAX_TEXT_BYTES, MAX_VERTICES, point_in_ring, signed_area,
    triangulate_group,
};
use crate::mesh::{Float2Attribute, Mesh, MeshDomain};
use std::collections::HashMap;
use std::sync::Arc;

const MAX_RESOLUTION: usize = 1024;
const CU_3D: i64 = 1 << 0;
const CU_FRONT: i64 = 1 << 1;
const CU_BACK: i64 = 1 << 2;
const HD_VECT: bool = true;

struct Layout {
    size: f32,
    extrude: f32,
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
    if len > MAX_TEXT_BYTES {
        return None;
    }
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
    let bevel = curve.field("ext2").map_or(0.0, |_| curve.float("ext2"));
    if !bevel.is_finite() || bevel != 0.0 {
        return None;
    }
    let extrude = curve.field("ext1").map_or(0.0, |_| curve.float("ext1"));
    if !extrude.is_finite() || extrude < 0.0 {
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
    if resolu > MAX_RESOLUTION as i64 {
        return None;
    }
    Some(Layout {
        size,
        extrude,
        resolu: resolu as usize,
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
    budget: &mut Budget,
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
    budget.work(n * resolu)?;
    let mut tmp_x = Vec::with_capacity(resolu);
    let mut tmp_y = Vec::with_capacity(resolu);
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
            if out.len() >= MAX_VERTICES {
                return None;
            }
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
            if out.len() >= MAX_VERTICES {
                return None;
            }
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

fn bevel_prepare(contours: &mut [Vec<[f32; 2]>], resolu: usize, budget: &mut Budget) -> Option<()> {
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
            budget.work(ring.len())?;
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

struct Contour {
    points: Vec<[f32; 2]>,
}

struct CharCaps {
    contours: Vec<Vec<[f32; 2]>>,
}

fn triangulate_char(
    contours: &[Vec<[f32; 2]>],
    size: f32,
    budget: &mut Budget,
) -> Option<Vec<[usize; 3]>> {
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
            budget.work(ids[j].len())?;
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
        let tris = triangulate_group(&oriented[i], &holes, &points, budget)?;
        triangles.extend_from_slice(&tris);
    }
    Some(triangles)
}

pub fn tessellate(curve: crate::Value<'_>) -> Option<Mesh> {
    let text_bytes = curve_text(curve)?;
    let text = std::str::from_utf8(text_bytes).ok()?;
    if text.is_empty() || text.chars().count() > MAX_CHARS {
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
    let mut budget = Budget::new();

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
    let mut contours: Vec<Contour> = Vec::new();
    let mut chars: Vec<CharCaps> = Vec::new();
    for (off, glyph) in &char_offsets {
        let mut caps = CharCaps {
            contours: Vec::new(),
        };
        for spline in &glyph.splines {
            let mut pts = Vec::new();
            sample_curve(
                spline,
                lay.resolu,
                off[0],
                off[1],
                size,
                &mut pts,
                &mut budget,
            )?;
            if pts.is_empty() {
                return None;
            }
            if caps.contours.len().checked_add(1)? > 4096 {
                return None;
            }
            budget.points(pts.len())?;
            caps.contours.push(pts);
        }
        bevel_prepare(&mut caps.contours, lay.resolu, &mut budget)?;
        for c in &caps.contours {
            contours.push(Contour { points: c.clone() });
        }
        chars.push(caps);
    }
    if contours.is_empty() {
        return None;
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
            let mut local_count = 0usize;
            for contour in &cap.contours {
                for p in contour {
                    let x = p[0];
                    let y = p[1];
                    if !x.is_finite() || !y.is_finite() {
                        return None;
                    }
                    if positions.len() >= MAX_VERTICES {
                        return None;
                    }
                    positions.push([x, y, z]);
                    local_count += 1;
                }
            }
            if local_count < 3 {
                continue;
            }
            let tris = triangulate_char(&cap.contours, size, &mut budget)?;
            for [a, b, c] in tris {
                if a >= local_count || b >= local_count || c >= local_count {
                    return None;
                }
                let ia = (local_start + a) as i32;
                let ib = (local_start + b) as i32;
                let ic = (local_start + c) as i32;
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
            if faces.len() > MAX_FACES {
                return None;
            }
        }
    }

    // Side wall grid: one DL_SURF per contour, rows = sampled points, 2 verts
    // per row ordered [z=-extrude, z=+extrude].
    if extruded {
        for contour in &contours {
            let n = contour.points.len();
            if n < 2 {
                return None;
            }
            let start = positions.len();
            if start.checked_add(n * 2)? > MAX_VERTICES {
                return None;
            }
            for p in &contour.points {
                positions.push([p[0], p[1], -extrude]);
                positions.push([p[0], p[1], extrude]);
            }
            if faces.len().checked_add(n)? > MAX_FACES {
                return None;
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
                let idx = edges.len() as i32;
                edges.push([key.0 as i32, key.1 as i32]);
                edge_lookup.insert(key, idx);
                idx
            };
            corner_edges.push(edge);
        }
        face_offsets.push(corner_verts.len() as i32);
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

    // Independently evaluated with Blender 5.3.1, default Bfont.
    #[test]
    fn tracking_does_not_add_a_trailing_space_and_walls_bisect_the_corner() {
        for (spacemode, spacing, x) in [
            (1, 1.5, 0.235),
            (2, 1.5, -0.01),
            (1, 0.8, 0.284),
            (0, 1., 0.48),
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
            assert!((mesh.positions[0][0] - x).abs() < 1e-6);
            let [nx, ny, nz] = mesh.normals[12];
            assert!((nx - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
            assert!((nx - ny).abs() < 1e-6 && nz == 0.);
        }
    }

    #[test]
    fn small_and_finely_sampled_curves_keep_both_caps() {
        for (text, size, resolu, verts, tris) in [
            (".", 0.01, 12, 192, 188),
            ("!", 0.01, 12, 488, 480),
            ("i", 0.01, 12, 208, 200),
            ("j", 0.01, 12, 304, 296),
            ("S", 0.01, 12, 488, 484),
            (".", 1., 256, 4096, 4092),
        ] {
            let mesh = build(
                text,
                Layout {
                    size,
                    resolu,
                    ..label()
                },
            )
            .unwrap();
            assert_eq!(mesh.positions.len(), verts);
            assert_eq!(mesh.corner_verts.len() - 2 * mesh.face_count(), tris);
        }
    }
}
