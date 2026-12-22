//! Blender vertex normal evaluation (angle weighted and Weighted Normal modes)
//! plus normal displacement.

use crate::{Mesh, Pass};
use anyhow::{Result, bail};

const HEADER_WORDS: usize = 7;
const INC_ENTRY_WORDS: usize = 3;
const SHADER: &str = include_str!("normals.wgsl");

const KIND_STANDARD: u32 = 0;
const KIND_WEIGHTED: u32 = 1;
const KIND_DISPLACE: u32 = 2;

const HDR_KIND: usize = 0;
const HDR_MODE: usize = 1;
const HDR_WEIGHT: usize = 2;
const HDR_THRESHOLD: usize = 3;
const HDR_DISTANCE: usize = 4;
const HDR_INC_OFFSETS: usize = 5;
const HDR_INC_ENTRIES: usize = 6;

pub(super) fn validate_weighted(weight: u32, threshold: f32, mode: u32) -> Result<()> {
    if !(1..=100).contains(&weight) {
        bail!("normals: weighted normal weight {weight} is outside Blender's 1..=100 range");
    }
    if mode > 2 {
        bail!("normals: unsupported weighted normal mode {mode}");
    }
    if !threshold.is_finite() || threshold < 0.0 {
        bail!("normals: weighted normal threshold must be finite and non-negative");
    }
    Ok(())
}

/// Build the vertex normal pass.
///
/// `None` computes Blender's standard angle-weighted vertex normals.
/// `Some((weight, threshold, mode))` computes the Weighted Normal modifier with
/// all faces smooth and no sharp edges (the modifier defaults: weight 50,
/// threshold 0.01, mode 0 FACE_AREA; modes 1 CORNER_ANGLE and 2
/// FACE_AREA_WITH_ANGLE).
pub(crate) fn build(mesh: &Mesh, weighted: Option<(u32, f32, u32)>) -> Result<Pass> {
    let (kind, mode, weight_bits, threshold_bits) = match weighted {
        None => (KIND_STANDARD, 0u32, 0u32, 0u32),
        Some((weight, threshold, mode)) => {
            validate_weighted(weight, threshold, mode)?;
            (
                KIND_WEIGHTED,
                mode,
                weight_factor(weight).to_bits(),
                threshold.to_bits(),
            )
        }
    };
    let data = pack(mesh, kind, mode, weight_bits, threshold_bits, 0)?;
    Ok(Pass {
        shader: SHADER,
        data,
        count: mesh.positions.len(),
        repeats: 1,
    })
}

/// Displace every vertex along its standard Blender vertex normal.
pub(crate) fn displace(mesh: &Mesh, distance: f32) -> Result<Pass> {
    if !distance.is_finite() {
        bail!("normals: displacement distance must be finite");
    }
    let data = pack(mesh, KIND_DISPLACE, 0, 0, 0, distance.to_bits())?;
    Ok(Pass {
        shader: SHADER,
        data,
        count: mesh.positions.len(),
        repeats: 1,
    })
}

// Blender WeightedNormalModifierData.weight (1..100) conversion from
// MOD_weighted_normal.cc `modify_mesh`.
fn weight_factor(weight: u32) -> f32 {
    let mut factor = weight as f32 / 50.0;
    if weight == 100 {
        factor = 32767.0;
    } else if weight == 1 {
        factor = 1.0 / 32767.0;
    } else if (factor - 1.0) * 25.0 > 1.0 {
        factor = (factor - 1.0) * 25.0;
    }
    factor
}

fn validate_mesh(mesh: &Mesh) -> Result<()> {
    let verts = mesh.positions.len();
    if verts > u32::MAX as usize {
        bail!("normals: vertex count exceeds u32 addressing");
    }
    for (vi, p) in mesh.positions.iter().enumerate() {
        if !p.iter().all(|c| c.is_finite()) {
            bail!("normals: vertex {vi} position is not finite");
        }
    }
    if mesh.faces.len() > u32::MAX as usize {
        bail!("normals: face count exceeds u32 addressing");
    }
    let mut corners_total: usize = 0;
    for (fi, face) in mesh.faces.iter().enumerate() {
        if face.len() < 3 {
            bail!("normals: face {fi} has fewer than 3 corners");
        }
        u32::try_from(face.len())
            .map_err(|_| anyhow::anyhow!("normals: face {fi} has too many corners"))?;
        corners_total = corners_total
            .checked_add(face.len())
            .ok_or_else(|| anyhow::anyhow!("normals: corner count overflow"))?;
        for (ci, &v) in face.iter().enumerate() {
            if v as usize >= verts {
                bail!("normals: face {fi} corner {ci} references vertex {v} out of range");
            }
        }
    }
    if corners_total > u32::MAX as usize {
        bail!("normals: corner count exceeds u32 addressing");
    }
    Ok(())
}

fn pack(
    mesh: &Mesh,
    kind: u32,
    mode: u32,
    weight_bits: u32,
    threshold_bits: u32,
    distance_bits: u32,
) -> Result<Vec<u32>> {
    validate_mesh(mesh)?;

    let nverts = mesh.positions.len();
    let mut counts = vec![0u32; nverts];
    let mut total_corners: usize = 0;
    for face in &mesh.faces {
        for &v in face {
            total_corners += 1;
            let c = &mut counts[v as usize];
            *c = c
                .checked_add(1)
                .ok_or_else(|| anyhow::anyhow!("normals: vertex incidence overflow"))?;
        }
    }

    // Weighted ranks rescan a fan; keep pathological valences off the device.
    if kind == KIND_WEIGHTED && counts.iter().any(|&count| count > 256) {
        bail!("weighted-normal fan exceeds 256 incident corners");
    }
    let mut offsets = vec![0u32; nverts + 1];
    let mut running = 0u32;
    for v in 0..nverts {
        offsets[v] = running;
        running = running
            .checked_add(counts[v])
            .ok_or_else(|| anyhow::anyhow!("normals: incidence offset overflow"))?;
    }
    offsets[nverts] = running;

    let mut face_ids = vec![0u32; total_corners];
    let mut corner_ids = vec![0u32; total_corners];
    let mut cursor = offsets[..nverts].to_vec();
    let mut face_rel_starts = Vec::with_capacity(mesh.faces.len());
    let mut face_lens = Vec::with_capacity(mesh.faces.len());
    let mut corners = Vec::with_capacity(total_corners);

    for (fi, face) in mesh.faces.iter().enumerate() {
        face_rel_starts.push(
            u32::try_from(corners.len())
                .map_err(|_| anyhow::anyhow!("normals: face corner offset overflow"))?,
        );
        face_lens.push(
            u32::try_from(face.len())
                .map_err(|_| anyhow::anyhow!("normals: face corner count overflow"))?,
        );
        for (ci, &v) in face.iter().enumerate() {
            corners.push(v);
            let slot = cursor[v as usize] as usize;
            face_ids[slot] = fi as u32;
            corner_ids[slot] = ci as u32;
            cursor[v as usize] += 1;
        }
    }

    let inc_offsets_off = HEADER_WORDS;
    let inc_offsets_len = nverts
        .checked_add(1)
        .ok_or_else(|| anyhow::anyhow!("normals: vertex count overflow"))?;
    let inc_entries_off = inc_offsets_off
        .checked_add(inc_offsets_len)
        .ok_or_else(|| anyhow::anyhow!("normals: packed layout overflow"))?;
    let entry_words = total_corners
        .checked_mul(INC_ENTRY_WORDS)
        .ok_or_else(|| anyhow::anyhow!("normals: incidence data overflow"))?;
    let face_corners_off = inc_entries_off
        .checked_add(entry_words)
        .ok_or_else(|| anyhow::anyhow!("normals: packed layout overflow"))?;
    let total_words = face_corners_off
        .checked_add(total_corners)
        .ok_or_else(|| anyhow::anyhow!("normals: packed layout overflow"))?;
    if total_words > u32::MAX as usize {
        bail!("normals: packed data exceeds u32 addressing");
    }

    let as_u32 = |n: usize, what: &str| -> Result<u32> {
        u32::try_from(n).map_err(|_| anyhow::anyhow!("normals: {what} exceeds u32 addressing"))
    };

    let mut data = vec![0u32; total_words];
    data[HDR_KIND] = kind;
    data[HDR_MODE] = mode;
    data[HDR_WEIGHT] = weight_bits;
    data[HDR_THRESHOLD] = threshold_bits;
    data[HDR_DISTANCE] = distance_bits;
    data[HDR_INC_OFFSETS] = as_u32(inc_offsets_off, "incidence offset table")?;
    data[HDR_INC_ENTRIES] = as_u32(inc_entries_off, "incidence entry table")?;

    for (v, &off) in offsets.iter().enumerate() {
        data[inc_offsets_off + v] = off;
    }
    for j in 0..total_corners {
        let fi = face_ids[j] as usize;
        let e = inc_entries_off + INC_ENTRY_WORDS * j;
        let face_start = face_corners_off + face_rel_starts[fi] as usize;
        data[e] = as_u32(face_start, "face vertex start")?;
        data[e + 1] = face_lens[fi];
        data[e + 2] = corner_ids[j];
    }
    for (i, &v) in corners.iter().enumerate() {
        data[face_corners_off + i] = v;
    }
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    type V3 = [f32; 3];

    fn mesh(positions: Vec<V3>, faces: Vec<Vec<u32>>) -> Mesh {
        Mesh {
            positions,
            faces,
            edges: Vec::new(),
        }
    }

    fn sub(a: V3, b: V3) -> V3 {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }
    fn add(a: V3, b: V3) -> V3 {
        [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
    }
    fn mul(a: V3, s: f32) -> V3 {
        [a[0] * s, a[1] * s, a[2] * s]
    }
    fn dot(a: V3, b: V3) -> f32 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }
    fn len(a: V3) -> f32 {
        dot(a, a).sqrt()
    }
    fn cross(a: V3, b: V3) -> V3 {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    }
    fn norm_math(v: V3) -> V3 {
        let d = dot(v, v);
        if d > 1.0e-35 {
            mul(v, 1.0 / d.sqrt())
        } else {
            [0.0; 3]
        }
    }
    fn norm_v3(v: V3) -> V3 {
        let d = dot(v, v);
        if d > 1.0e-35 {
            mul(v, 1.0 / d.sqrt())
        } else {
            [0.0; 3]
        }
    }
    fn safe_acos_approx(x: f32) -> f32 {
        let fx = x.abs();
        let m = if fx < 1.0 { 1.0 - (1.0 - fx) } else { 1.0 };
        let a = (1.0 - m).sqrt()
            * (std::f32::consts::FRAC_PI_2
                + m * (-0.213_300_99 + m * (0.077_980_48 + m * -0.02164095)));
        if x < 0.0 { std::f32::consts::PI - a } else { a }
    }
    fn safe_asin(x: f32) -> f32 {
        x.clamp(-1.0, 1.0).asin()
    }
    fn angle_normalized(a: V3, b: V3) -> f32 {
        let pi = std::f32::consts::PI;
        if dot(a, b) >= 0.0 {
            2.0 * safe_asin(len(sub(a, b)) / 2.0)
        } else {
            pi - 2.0 * safe_asin(len(add(a, b)) / 2.0)
        }
    }
    fn data_face_newell(data: &[u32], pos: &[V3], base: usize, fstart: usize, flen: usize) -> V3 {
        let pt = |k: usize| pos[base + data[fstart + k] as usize];
        let mut n = [0.0f32; 3];
        let mut prev = pt(flen - 1);
        for k in 0..flen {
            let curr = pt(k);
            n[0] += (prev[1] - curr[1]) * (prev[2] + curr[2]);
            n[1] += (prev[2] - curr[2]) * (prev[0] + curr[0]);
            n[2] += (prev[0] - curr[0]) * (prev[1] + curr[1]);
            prev = curr;
        }
        n
    }
    fn data_face_normal(data: &[u32], pos: &[V3], base: usize, fstart: usize, flen: usize) -> V3 {
        let n = data_face_newell(data, pos, base, fstart, flen);
        let d = dot(n, n);
        if d > 1.0e-35 {
            mul(n, 1.0 / d.sqrt())
        } else {
            [0.0, 0.0, 1.0]
        }
    }
    fn data_face_area(data: &[u32], pos: &[V3], base: usize, fstart: usize, flen: usize) -> f32 {
        if flen == 3 {
            let v1 = pos[base + data[fstart] as usize];
            let v2 = pos[base + data[fstart + 1] as usize];
            let v3 = pos[base + data[fstart + 2] as usize];
            let n1 = sub(v1, v2);
            let n2 = sub(v2, v3);
            len(cross(n1, n2)) * 0.5
        } else {
            len(data_face_newell(data, pos, base, fstart, flen)) * 0.5
        }
    }

    // Direct port of the WGSL evaluator reading the packed pass data. `base` is
    // the position offset for the evaluated frame.
    fn packed_eval(data: &[u32], pos: &[V3], base: usize, vi: usize) -> V3 {
        let point = |i: usize| pos[base + i];
        let data_at = |k: usize| data[k];
        let rf = |k: usize| f32::from_bits(data[k]);
        let offsets_off = data[HDR_INC_OFFSETS] as usize;
        let entries_off = data[HDR_INC_ENTRIES] as usize;
        let std_normal = |vert: usize| -> V3 {
            let p = point(vert);
            let oi = offsets_off + vert;
            let start = data_at(oi) as usize;
            let end = data_at(oi + 1) as usize;
            if start == end {
                return norm_math(p);
            }
            let mut acc = [0.0f32; 3];
            for k in start..end {
                let e = entries_off + INC_ENTRY_WORDS * k;
                let fstart = data_at(e) as usize;
                let flen = data_at(e + 1) as usize;
                let cidx = data_at(e + 2) as usize;
                let fnorm = data_face_normal(data, pos, base, fstart, flen);
                let pidx = (cidx + flen - 1) % flen;
                let nidx = (cidx + 1) % flen;
                let pvert = data_at(fstart + pidx) as usize;
                let nvert = data_at(fstart + nidx) as usize;
                let dp = norm_math(sub(point(pvert), p));
                let dn = norm_math(sub(point(nvert), p));
                let factor = safe_acos_approx(dot(dp, dn));
                acc = add(acc, mul(fnorm, factor));
            }
            norm_math(acc)
        };
        let corner_value = |fstart: usize, flen: usize, cidx: usize, mode: u32| -> f32 {
            if mode == 0 {
                return data_face_area(data, pos, base, fstart, flen);
            }
            let pidx = (cidx + flen - 1) % flen;
            let nidx = (cidx + 1) % flen;
            let pv = point(data_at(fstart + pidx) as usize);
            let cv = point(data_at(fstart + cidx) as usize);
            let nv = point(data_at(fstart + nidx) as usize);
            let dir_prev = norm_v3(sub(pv, cv));
            let dir_next = norm_v3(sub(cv, nv));
            let val = std::f32::consts::PI - angle_normalized(dir_prev, dir_next);
            if mode == 1 {
                val
            } else if mode == 2 {
                val * data_face_area(data, pos, base, fstart, flen)
            } else {
                0.0
            }
        };
        let weighted = |vert: usize| -> V3 {
            let oi = offsets_off + vert;
            let start = data_at(oi) as usize;
            let end = data_at(oi + 1) as usize;
            if start == end {
                return norm_math(point(vert));
            }
            let mode = data[HDR_MODE];
            let weight = rf(HDR_WEIGHT);
            let thresh = rf(HDR_THRESHOLD);
            let mut acc = [0.0f32; 3];
            let mut item_curr_val = 0.0f32;
            let mut loops_num = 0u32;
            let mut have_last = false;
            let mut last_val = 0.0f32;
            let mut last_idx = 0usize;
            for _ in 0..(end - start) {
                let mut have_best = false;
                let mut best_val = 0.0f32;
                let mut best_idx = start;
                for k in start..end {
                    let e = entries_off + INC_ENTRY_WORDS * k;
                    let fstart = data_at(e) as usize;
                    let flen = data_at(e + 1) as usize;
                    let cidx = data_at(e + 2) as usize;
                    let val = corner_value(fstart, flen, cidx, mode);
                    if have_last && !(val < last_val || (val == last_val && k > last_idx)) {
                        continue;
                    }
                    if !have_best || val > best_val || (val == best_val && k < best_idx) {
                        have_best = true;
                        best_val = val;
                        best_idx = k;
                    }
                }
                if !have_best {
                    break;
                }
                let be = entries_off + INC_ENTRY_WORDS * best_idx;
                let b_fstart = data_at(be) as usize;
                let b_flen = data_at(be + 1) as usize;
                let fnorm = data_face_normal(data, pos, base, b_fstart, b_flen);
                if item_curr_val == 0.0 {
                    item_curr_val = best_val;
                }
                if (item_curr_val - best_val).abs() > thresh {
                    loops_num += 1;
                    item_curr_val = best_val;
                }
                let inv_weight = 1.0 / weight.powf(loops_num as f32);
                acc = add(acc, mul(fnorm, best_val * inv_weight));
                have_last = true;
                last_val = best_val;
                last_idx = best_idx;
            }
            let d = dot(acc, acc);
            if d > 1.0e-35 {
                let l = d.sqrt();
                if l < 1.0e-6 {
                    return [0.0; 3];
                }
                mul(acc, 1.0 / l)
            } else {
                [0.0; 3]
            }
        };

        match data[HDR_KIND] {
            KIND_STANDARD => std_normal(vi),
            KIND_WEIGHTED => weighted(vi),
            KIND_DISPLACE => add(point(vi), mul(std_normal(vi), rf(HDR_DISTANCE))),
            _ => [0.0; 3],
        }
    }

    fn mesh_face_newell(m: &Mesh, fi: usize) -> V3 {
        let face = &m.faces[fi];
        let mut n = [0.0f32; 3];
        let mut prev = m.positions[face[face.len() - 1] as usize];
        for &vi in face {
            let curr = m.positions[vi as usize];
            n[0] += (prev[1] - curr[1]) * (prev[2] + curr[2]);
            n[1] += (prev[2] - curr[2]) * (prev[0] + curr[0]);
            n[2] += (prev[0] - curr[0]) * (prev[1] + curr[1]);
            prev = curr;
        }
        n
    }
    fn mesh_face_normal(m: &Mesh, fi: usize) -> V3 {
        let n = mesh_face_newell(m, fi);
        let d = dot(n, n);
        if d > 1.0e-35 {
            mul(n, 1.0 / d.sqrt())
        } else {
            [0.0, 0.0, 1.0]
        }
    }
    fn mesh_face_area(m: &Mesh, fi: usize) -> f32 {
        let face = &m.faces[fi];
        if face.len() == 3 {
            let v1 = m.positions[face[0] as usize];
            let v2 = m.positions[face[1] as usize];
            let v3 = m.positions[face[2] as usize];
            len(cross(sub(v1, v2), sub(v2, v3))) * 0.5
        } else {
            len(mesh_face_newell(m, fi)) * 0.5
        }
    }
    fn ref_corner_val(m: &Mesh, fi: usize, ci: usize, mode: u32) -> f32 {
        if mode == 0 {
            return mesh_face_area(m, fi);
        }
        let face = &m.faces[fi];
        let flen = face.len();
        let pv = m.positions[face[(ci + flen - 1) % flen] as usize];
        let cv = m.positions[face[ci] as usize];
        let nv = m.positions[face[(ci + 1) % flen] as usize];
        let dir_prev = norm_v3(sub(pv, cv));
        let dir_next = norm_v3(sub(cv, nv));
        let val = std::f32::consts::PI - angle_normalized(dir_prev, dir_next);
        if mode == 1 {
            val
        } else {
            val * mesh_face_area(m, fi)
        }
    }
    fn ref_standard(m: &Mesh) -> Vec<V3> {
        let mut out = Vec::with_capacity(m.positions.len());
        for vi in 0..m.positions.len() {
            let p = m.positions[vi];
            let mut acc = [0.0f32; 3];
            let mut touched = false;
            for (fi, face) in m.faces.iter().enumerate() {
                for (ci, &fv) in face.iter().enumerate() {
                    if fv as usize != vi {
                        continue;
                    }
                    touched = true;
                    let flen = face.len();
                    let pv = m.positions[face[(ci + flen - 1) % flen] as usize];
                    let nv = m.positions[face[(ci + 1) % flen] as usize];
                    let dp = norm_math(sub(pv, p));
                    let dn = norm_math(sub(nv, p));
                    let factor = safe_acos_approx(dot(dp, dn));
                    acc = add(acc, mul(mesh_face_normal(m, fi), factor));
                }
            }
            out.push(if touched {
                norm_math(acc)
            } else {
                norm_math(p)
            });
        }
        out
    }
    fn ref_weighted(m: &Mesh, weight: u32, thresh: f32, mode: u32) -> Vec<V3> {
        let w = weight_factor(weight);
        let mut out = Vec::with_capacity(m.positions.len());
        for vi in 0..m.positions.len() {
            let mut entries = Vec::new();
            for (fi, face) in m.faces.iter().enumerate() {
                for (ci, &fv) in face.iter().enumerate() {
                    if fv as usize == vi {
                        entries.push((ref_corner_val(m, fi, ci, mode), fi, ci));
                    }
                }
            }
            entries.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
            });
            let mut acc = [0.0f32; 3];
            let mut curr = 0.0f32;
            let mut loops = 0u32;
            for (val, fi, _) in entries {
                if curr == 0.0 {
                    curr = val;
                }
                if (curr - val).abs() > thresh {
                    loops += 1;
                    curr = val;
                }
                let fnorm = mesh_face_normal(m, fi);
                acc = add(acc, mul(fnorm, val / w.powi(loops as i32)));
            }
            let d = dot(acc, acc);
            if d > 1.0e-35 {
                let l = d.sqrt();
                out.push(if l < 1.0e-6 {
                    [0.0; 3]
                } else {
                    mul(acc, 1.0 / l)
                });
            } else {
                out.push([0.0; 3]);
            }
        }
        out
    }

    fn close(a: V3, b: V3, tol: f32) -> bool {
        (a[0] - b[0]).abs() <= tol && (a[1] - b[1]).abs() <= tol && (a[2] - b[2]).abs() <= tol
    }

    fn cube_mesh() -> Mesh {
        let positions = vec![
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ];
        let faces = vec![
            vec![0, 3, 2, 1],
            vec![4, 5, 6, 7],
            vec![0, 1, 5, 4],
            vec![2, 3, 7, 6],
            vec![0, 4, 7, 3],
            vec![1, 2, 6, 5],
        ];
        mesh(positions, faces)
    }

    #[test]
    fn standard_normals_triangle_and_isolated_vertex() {
        let m = mesh(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [2.0, 0.0, 0.0],
            ],
            vec![vec![0, 1, 2]],
        );
        let pass = build(&m, None).unwrap();
        assert_eq!(pass.count, 4);
        assert_eq!(pass.repeats, 1);
        for v in 0..3 {
            assert!(close(
                packed_eval(&pass.data, &m.positions, 0, v),
                [0.0, 0.0, 1.0],
                1e-6
            ));
        }
        assert!(close(
            packed_eval(&pass.data, &m.positions, 0, 3),
            [1.0, 0.0, 0.0],
            1e-6
        ));
    }

    #[test]
    fn weighted_normals_cube_and_triangle() {
        let cube = cube_mesh();
        for mode in 0..=2 {
            for weight in [1u32, 50, 53, 100] {
                let pass = build(&cube, Some((weight, 0.01, mode))).unwrap();
                for v in 0..cube.positions.len() {
                    let p = cube.positions[v];
                    let expected = norm_math(p);
                    let got = packed_eval(&pass.data, &cube.positions, 0, v);
                    assert!(
                        close(got, expected, 2e-5),
                        "cube mode {mode} weight {weight} v{v}: {got:?} != {expected:?}"
                    );
                }
            }
        }
        let tri = mesh(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![vec![0, 1, 2]],
        );
        for mode in 0..=2 {
            let pass = build(&tri, Some((50, 0.01, mode))).unwrap();
            for v in 0..3 {
                assert!(close(
                    packed_eval(&pass.data, &tri.positions, 0, v),
                    [0.0, 0.0, 1.0],
                    1e-6
                ));
            }
        }
    }

    #[test]
    fn displace_uses_standard_normals() {
        let m = mesh(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [2.0, 0.0, 0.0],
            ],
            vec![vec![0, 1, 2]],
        );
        let pass = displace(&m, 0.5).unwrap();
        assert_eq!(pass.count, 4);
        assert_eq!(pass.repeats, 1);
        assert_eq!(pass.data[HDR_KIND], KIND_DISPLACE);
        assert_eq!(f32::from_bits(pass.data[HDR_DISTANCE]), 0.5);
        assert!(close(
            packed_eval(&pass.data, &m.positions, 0, 0),
            [0.0, 0.0, 0.5],
            1e-6
        ));
        assert!(close(
            packed_eval(&pass.data, &m.positions, 0, 1),
            [1.0, 0.0, 0.5],
            1e-6
        ));
        assert!(close(
            packed_eval(&pass.data, &m.positions, 0, 3),
            [2.5, 0.0, 0.0],
            1e-6
        ));
        // Negative distance and a non-zero frame base offset.
        let pass = displace(&m, -0.25).unwrap();
        let mut frames = m.positions.clone();
        frames.extend(m.positions.iter().map(|p| [p[0] + 10.0, p[1], p[2]]));
        assert!(close(
            packed_eval(&pass.data, &frames, m.positions.len(), 0),
            [10.0, 0.0, -0.25],
            1e-6
        ));
    }

    #[test]
    fn weight_conversion_matches_blender() {
        assert!((weight_factor(50) - 1.0).abs() < 1e-7);
        assert!((weight_factor(100) - 32767.0).abs() < 1e-3);
        assert!((weight_factor(1) - 1.0 / 32767.0).abs() < 1e-9);
        assert!((weight_factor(49) - 0.98).abs() < 1e-6);
        assert!((weight_factor(53) - 1.5).abs() < 1e-5);
        let m = cube_mesh();
        let pass = build(&m, Some((53, 0.01, 0))).unwrap();
        assert!((f32::from_bits(pass.data[HDR_WEIGHT]) - 1.5).abs() < 1e-5);
        assert_eq!(f32::from_bits(pass.data[HDR_THRESHOLD]), 0.01);
        assert_eq!(pass.data[HDR_MODE], 0);
    }

    #[test]
    fn nonuniform_mesh_matches_formula_weights() {
        // Open pyramid-like fan with unequal face areas and corner angles.
        let positions = vec![
            [0.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [1.0, 1.0, 0.1],
            [0.0, 0.3, 1.0],
            [0.2, 2.0, 0.3],
        ];
        let faces = vec![
            vec![0, 1, 2],
            vec![0, 2, 3],
            vec![0, 3, 4, 1],
            vec![1, 4, 3, 2],
        ];
        let m = mesh(positions, faces);
        // Every vertex touched, normals unit length for all weighting modes.
        for weighted in [
            None,
            Some((50, 0.01, 0)),
            Some((50, 0.01, 1)),
            Some((50, 0.01, 2)),
            Some((90, 0.02, 2)),
            Some((10, 0.0, 1)),
        ] {
            let pass = build(&m, weighted).unwrap();
            let want = match weighted {
                None => ref_standard(&m),
                Some((weight, threshold, mode)) => ref_weighted(&m, weight, threshold, mode),
            };
            for (v, &expected) in want.iter().enumerate() {
                let got = packed_eval(&pass.data, &m.positions, 0, v);
                assert!((len(got) - 1.0).abs() < 1e-4, "{weighted:?} v{v}: {got:?}");
                assert!(
                    close(got, expected, 2e-4),
                    "{weighted:?} v{v}: {got:?} != {:?}",
                    expected
                );
            }
        }
    }

    #[test]
    fn pass_packs_header_and_incidence_layout() {
        let m = cube_mesh();
        let pass = build(&m, Some((50, 0.01, 2))).unwrap();
        assert!(pass.shader.contains("fn evaluate("));
        assert!(!pass.shader.contains("@group"));
        assert!(!pass.shader.contains("@compute"));
        assert!(!pass.shader.contains("@binding"));
        assert_eq!(pass.count, 8);
        assert_eq!(pass.repeats, 1);
        assert_eq!(pass.data[HDR_KIND], KIND_WEIGHTED);
        assert_eq!(pass.data[HDR_MODE], 2);
        assert_eq!(pass.data[HDR_INC_OFFSETS], HEADER_WORDS as u32);
        let off_off = pass.data[HDR_INC_OFFSETS] as usize;
        let ent_off = pass.data[HDR_INC_ENTRIES] as usize;
        assert_eq!(off_off, HEADER_WORDS);
        assert_eq!(ent_off, HEADER_WORDS + 9);
        for v in 0..=8 {
            let a = pass.data[off_off + v];
            let b = pass.data[off_off + v + 1];
            if v < 8 {
                assert_eq!(b - a, 3);
            }
        }
        assert_eq!(pass.data[off_off + 8], 24);
        assert_eq!(pass.data.len(), ent_off + 3 * 24 + 24);
        // Face 0 is [0,3,2,1]; vertex 0 has incident faces 0,2,4 in face order.
        let inc0 = pass.data[off_off] as usize;
        let mut starts = Vec::new();
        for k in inc0..inc0 + 3 {
            let e = ent_off + 3 * k;
            let fstart = pass.data[e] as usize;
            let flen = pass.data[e + 1] as usize;
            let cidx = pass.data[e + 2] as usize;
            assert_eq!(flen, 4);
            assert_eq!(pass.data[fstart + cidx], 0);
            starts.push((fstart, cidx));
        }
        assert_eq!(starts[0], (ent_off + 72, 0));
        assert_eq!(starts[1], (ent_off + 72 + 8, 0));
        assert_eq!(starts[2], (ent_off + 72 + 16, 0));
    }

    #[test]
    fn empty_mesh_and_isolated_weighted_vertex() {
        let empty = mesh(Vec::new(), Vec::new());
        let pass = build(&empty, None).unwrap();
        assert_eq!(pass.count, 0);
        assert_eq!(pass.data.len(), HEADER_WORDS + 1);
        let pass = displace(&empty, 1.0).unwrap();
        assert_eq!(pass.count, 0);

        let m = mesh(vec![[0.0, 0.0, 2.0]], Vec::new());
        let pass = build(&m, Some((50, 0.01, 0))).unwrap();
        assert!(close(
            packed_eval(&pass.data, &m.positions, 0, 0),
            [0.0, 0.0, 1.0],
            1e-6
        ));
    }

    #[test]
    fn build_rejects_unsupported_inputs() {
        let good = mesh(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![vec![0, 1, 2]],
        );
        assert!(build(&good, Some((0, 0.01, 0))).is_err());
        assert!(build(&good, Some((101, 0.01, 0))).is_err());
        assert!(build(&good, Some((50, 0.01, 3))).is_err());
        assert!(build(&good, Some((50, -1.0, 0))).is_err());
        assert!(build(&good, Some((50, f32::NAN, 0))).is_err());
        assert!(build(&good, Some((50, f32::INFINITY, 0))).is_err());
        assert!(displace(&good, f32::NAN).is_err());
        assert!(displace(&good, f32::INFINITY).is_err());

        let bad_face_len = mesh(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], vec![vec![0, 1]]);
        assert!(build(&bad_face_len, None).is_err());
        let bad_index = mesh(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![vec![0, 1, 3]],
        );
        assert!(build(&bad_index, None).is_err());
        let repeated = mesh(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![vec![0, 1, 1]],
        );
        let repeated_pass = build(&repeated, None).unwrap();
        for v in 0..repeated.positions.len() {
            assert!(packed_eval(&repeated_pass.data, &repeated.positions, 0, v)
                .iter()
                .all(|value| value.is_finite()));
        }
        let bad_pos = mesh(
            vec![[0.0, f32::NAN, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![vec![0, 1, 2]],
        );
        assert!(build(&bad_pos, None).is_err());
    }
}
