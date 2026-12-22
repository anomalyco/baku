//! Polygon-aware spatial/semantic box-modeling and semi-sharp Catmull-Clark subdivision.
//! Never requires raw vertex/face indices: faces and edges are selected semantically or spatially.

use super::{check_size, count, diag, flag, num, orient, point, positive};
use crate::Geometry;
use anyhow::{Context, Result, bail, ensure};
use glam::{DMat3, DVec2, DVec3, Vec3};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

#[inline]
pub(crate) fn edge_key(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct PolyMesh {
    pub(crate) positions: Vec<[f32; 3]>,
    pub(crate) faces: Vec<Vec<u32>>,
    pub(crate) creases: BTreeMap<(u32, u32), f32>,
    pub(crate) last_inner: Vec<usize>,
    pub(crate) last_sides: Vec<usize>,
}

/// Newell outward unit normal and centroid in f64.
pub(crate) fn face_normal_center(positions: &[[f32; 3]], face: &[u32]) -> (DVec3, DVec3) {
    if face.is_empty() {
        return (DVec3::Z, DVec3::ZERO);
    }
    let mut c = DVec3::ZERO;
    for &v in face {
        c += Vec3::from_array(positions[v as usize]).as_dvec3();
    }
    c /= face.len() as f64;
    let mut n = DVec3::ZERO;
    for i in 0..face.len() {
        let p0 = Vec3::from_array(positions[face[i] as usize]).as_dvec3() - c;
        let p1 = Vec3::from_array(positions[face[(i + 1) % face.len()] as usize]).as_dvec3() - c;
        n += p0.cross(p1);
    }
    (n.normalize_or_zero(), c)
}

pub(crate) fn face_area(positions: &[[f32; 3]], face: &[u32]) -> f64 {
    if face.len() < 3 {
        return 0.0;
    }
    let c = face
        .iter()
        .map(|&v| Vec3::from_array(positions[v as usize]).as_dvec3())
        .sum::<DVec3>()
        / (face.len() as f64);
    let mut n = DVec3::ZERO;
    for i in 0..face.len() {
        let p0 = Vec3::from_array(positions[face[i] as usize]).as_dvec3() - c;
        let p1 = Vec3::from_array(positions[face[(i + 1) % face.len()] as usize]).as_dvec3() - c;
        n += p0.cross(p1);
    }
    0.5 * n.length()
}

fn plane_basis(n: DVec3) -> (DVec3, DVec3) {
    let ref_axis = if n.z.abs() < 0.9 { DVec3::Z } else { DVec3::X };
    let u = ref_axis.cross(n).normalize_or_zero();
    let v = n.cross(u).normalize_or_zero();
    (u, v)
}

fn is_strictly_convex_quad(positions: &[[f32; 3]], q: &[u32; 4], n: DVec3) -> bool {
    if q[0] == q[1] || q[0] == q[2] || q[0] == q[3] || q[1] == q[2] || q[1] == q[3] || q[2] == q[3] {
        return false;
    }
    for i in 0..4 {
        let p_prev = Vec3::from_array(positions[q[(i + 3) % 4] as usize]).as_dvec3();
        let p_cur = Vec3::from_array(positions[q[i] as usize]).as_dvec3();
        let p_next = Vec3::from_array(positions[q[(i + 1) % 4] as usize]).as_dvec3();
        let e1 = (p_cur - p_prev).normalize_or_zero();
        let e2 = (p_next - p_cur).normalize_or_zero();
        // Require strictly positive turn (> ~3 degrees) so collinear/reflex merges don't create degenerate corners.
        if e1.cross(e2).dot(n) <= 0.05 {
            return false;
        }
    }
    true
}

impl PolyMesh {
    pub(crate) fn bbox(&self) -> (Vec3, Vec3) {
        self.positions.iter().map(|&p| Vec3::from_array(p)).fold(
            (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
            |(lo, hi), p| (lo.min(p), hi.max(p)),
        )
    }

    /// Reconstruct clean quad/triangle polygons from a triangle mesh by pairing coplanar
    /// triangles along their longest shared uncreased diagonal.
    pub(crate) fn from_geometry(g: &Geometry, creases: &BTreeMap<(u32, u32), f32>) -> Self {
        let nt = g.indices.len();
        let mut tri_normals = Vec::with_capacity(nt);
        for t in &g.indices {
            let [a, b, c] = t.map(|i| Vec3::from_array(g.positions[i as usize]).as_dvec3());
            tri_normals.push((b - a).cross(c - a).normalize_or_zero());
        }
        // Map undirected edge -> incident (tri_idx, local_edge_idx 0..3)
        let mut edge_tris: BTreeMap<(u32, u32), Vec<(usize, usize)>> = BTreeMap::new();
        for (ti, t) in g.indices.iter().enumerate() {
            for k in 0..3 {
                let u = t[k];
                let v = t[(k + 1) % 3];
                edge_tris.entry(edge_key(u, v)).or_default().push((ti, k));
            }
        }
        type QuadCand = (f64, (u32, u32), usize, usize, usize, usize);
        let mut candidates: Vec<QuadCand> = Vec::new();
        for (&ek, inc) in &edge_tris {
            if inc.len() != 2 {
                continue;
            }
            if creases.get(&ek).copied().unwrap_or(0.0) > 1e-6 {
                continue;
            }
            let (t0, k0) = inc[0];
            let (t1, k1) = inc[1];
            // Must have opposite orientation across shared edge
            let f0 = g.indices[t0];
            let f1 = g.indices[t1];
            if f0[k0] != f1[(k1 + 1) % 3] || f0[(k0 + 1) % 3] != f1[k1] {
                continue;
            }
            let n0 = tri_normals[t0];
            let n1 = tri_normals[t1];
            if n0.length_squared() < 0.5 || n1.length_squared() < 0.5 || n0.dot(n1) < 0.99985 {
                continue;
            }
            let pa = Vec3::from_array(g.positions[ek.0 as usize]).as_dvec3();
            let pb = Vec3::from_array(g.positions[ek.1 as usize]).as_dvec3();
            let len2 = (pb - pa).length_squared();
            candidates.push((len2, ek, t0, k0, t1, k1));
        }
        // Deterministic sort: longest diagonal first, then edge key.
        candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let mut paired = vec![false; nt];
        let mut quad_for: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
        for (_, _, t0, k0, t1, k1) in candidates {
            if paired[t0] || paired[t1] {
                continue;
            }
            let f0 = g.indices[t0];
            let f1 = g.indices[t1];
            // f0 = [u, v, opp0] when rotated to k0: f0[k0]=u, f0[(k0+1)%3]=v, f0[(k0+2)%3]=opp0
            // f1 has f1[k1]=v, f1[(k1+1)%3]=u, f1[(k1+2)%3]=opp1
            // Merged CCW loop: [opp0, u, opp1, v]
            let u = f0[k0];
            let v = f0[(k0 + 1) % 3];
            let opp0 = f0[(k0 + 2) % 3];
            let opp1 = f1[(k1 + 2) % 3];
            let q = [opp0, u, opp1, v];
            if is_strictly_convex_quad(&g.positions, &q, tri_normals[t0]) {
                paired[t0] = true;
                paired[t1] = true;
                quad_for.insert(t0.min(t1), q.to_vec());
            }
        }
        let mut faces = Vec::with_capacity(nt - quad_for.len());
        for (ti, &is_paired) in paired.iter().enumerate() {
            if let Some(q) = quad_for.remove(&ti) {
                faces.push(q);
            } else if !is_paired {
                faces.push(g.indices[ti].to_vec());
            }
        }
        Self {
            positions: g.positions.clone(),
            faces,
            creases: creases.clone(),
            last_inner: Vec::new(),
            last_sides: Vec::new(),
        }
    }

    /// Compact out any unreferenced vertices while remapping faces and creases cleanly.
    pub(crate) fn compact(&mut self) {
        let mut used = vec![false; self.positions.len()];
        for f in &self.faces {
            for &v in f {
                if (v as usize) < used.len() {
                    used[v as usize] = true;
                }
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut remap = vec![u32::MAX; self.positions.len()];
        let mut new_pos = Vec::with_capacity(self.positions.len());
        for (i, &u) in used.iter().enumerate() {
            if u {
                remap[i] = new_pos.len() as u32;
                new_pos.push(self.positions[i]);
            }
        }
        for f in &mut self.faces {
            for v in f.iter_mut() {
                *v = remap[*v as usize];
            }
        }
        let mut new_creases = BTreeMap::new();
        for (&(a, b), &w) in &self.creases {
            if (a as usize) < remap.len() && (b as usize) < remap.len() {
                let na = remap[a as usize];
                let nb = remap[b as usize];
                if na != u32::MAX && nb != u32::MAX && na != nb && w > 0.0 {
                    new_creases.insert(edge_key(na, nb), w);
                }
            }
        }
        self.positions = new_pos;
        self.creases = new_creases;
    }

    /// Convert polygons to triangles with X-symmetry-invariant quad diagonal selection
    /// and planar ear-clipping for general n-gons.
    pub(crate) fn to_geometry(&self) -> Result<Geometry> {
        let mut tri_est = 0usize;
        for f in &self.faces {
            if f.len() >= 3 {
                tri_est = tri_est
                    .checked_add(f.len() - 2)
                    .context("error[BA302]: polygon triangle count overflow")?;
            }
        }
        check_size(self.positions.len(), tri_est)?;
        let mut indices = Vec::with_capacity(tri_est);
        for f in &self.faces {
            match f.len() {
                0..=2 => continue,
                3 => {
                    if f[0] != f[1] && f[1] != f[2] && f[0] != f[2] {
                        indices.push([f[0], f[1], f[2]]);
                    }
                }
                4 => {
                    let [a, b, c, d] = [f[0], f[1], f[2], f[3]];
                    let pa = Vec3::from_array(self.positions[a as usize]).as_dvec3();
                    let pb = Vec3::from_array(self.positions[b as usize]).as_dvec3();
                    let pc = Vec3::from_array(self.positions[c as usize]).as_dvec3();
                    let pd = Vec3::from_array(self.positions[d as usize]).as_dvec3();
                    let (n, _) = face_normal_center(&self.positions, f);
                    let ac_ok = (pb - pa).cross(pc - pa).dot(n) > 0.0
                        && (pd - pc).cross(pa - pc).dot(n) > 0.0;
                    let bd_ok = (pc - pb).cross(pd - pb).dot(n) > 0.0
                        && (pa - pd).cross(pb - pd).dot(n) > 0.0;
                    let split_ac = match (ac_ok, bd_ok) {
                        (true, false) => true,
                        (false, true) => false,
                        _ => {
                            let lac = (pc - pa).length_squared();
                            let lbd = (pd - pb).length_squared();
                            let scale = lac.max(lbd).max(1e-18);
                            if (lac - lbd).abs() > 1e-6 * scale {
                                lac < lbd
                            } else {
                                // X-symmetry-invariant tie-breaker: |u.x| + |v.x| is identical under x -> -x!
                                let sx_ac = pa.x.abs() + pc.x.abs();
                                let sx_bd = pb.x.abs() + pd.x.abs();
                                if (sx_ac - sx_bd).abs() > 1e-7 {
                                    sx_ac < sx_bd
                                } else {
                                    let sy_ac = pa.y + pc.y;
                                    let sy_bd = pb.y + pd.y;
                                    if (sy_ac - sy_bd).abs() > 1e-7 {
                                        sy_ac < sy_bd
                                    } else {
                                        (pa.z + pc.z) <= (pb.z + pd.z)
                                    }
                                }
                            }
                        }
                    };
                    if split_ac {
                        indices.push([a, b, c]);
                        indices.push([a, c, d]);
                    } else {
                        indices.push([a, b, d]);
                        indices.push([b, c, d]);
                    }
                }
                _ => {
                    ear_clip_polygon(&self.positions, f, &mut indices);
                }
            }
        }
        Ok(Geometry {
            positions: self.positions.clone(),
            indices,
        })
    }
}

fn ear_clip_polygon(positions: &[[f32; 3]], face: &[u32], out: &mut Vec<[u32; 3]>) {
    let (n, c) = face_normal_center(positions, face);
    let (u, v) = plane_basis(n);
    let pts2d: Vec<DVec2> = face
        .iter()
        .map(|&idx| {
            let p = Vec3::from_array(positions[idx as usize]).as_dvec3() - c;
            DVec2::new(p.dot(u), p.dot(v))
        })
        .collect();
    let mut poly: Vec<usize> = (0..face.len()).collect();
    let cross2 = |a: DVec2, b: DVec2, c: DVec2| (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    let in_tri = |p: DVec2, a: DVec2, b: DVec2, c: DVec2| {
        let c0 = cross2(a, b, p);
        let c1 = cross2(b, c, p);
        let c2 = cross2(c, a, p);
        c0 >= -1e-11 && c1 >= -1e-11 && c2 >= -1e-11
    };
    let mut guard = poly.len() * poly.len() + 4;
    while poly.len() > 3 && guard > 0 {
        guard -= 1;
        let m = poly.len();
        let mut best: Option<(usize, f64)> = None;
        for i in 0..m {
            let ia = poly[(i + m - 1) % m];
            let ib = poly[i];
            let ic = poly[(i + 1) % m];
            let (a, b, c) = (pts2d[ia], pts2d[ib], pts2d[ic]);
            let area2 = cross2(a, b, c);
            if area2 <= 1e-14 {
                continue;
            }
            let empty = poly.iter().all(|&ik| {
                ik == ia || ik == ib || ik == ic || !in_tri(pts2d[ik], a, b, c)
            });
            if empty {
                let perim2 = (b - a).length_squared() + (c - b).length_squared() + (a - c).length_squared();
                let qual = area2 / perim2.max(1e-18);
                if best.is_none_or(|(_, bq)| qual > bq) {
                    best = Some((i, qual));
                }
            }
        }
        let idx = best.map(|(i, _)| i).unwrap_or(0);
        let ia = poly[(idx + m - 1) % m];
        let ib = poly[idx];
        let ic = poly[(idx + 1) % m];
        if face[ia] != face[ib] && face[ib] != face[ic] && face[ia] != face[ic] {
            out.push([face[ia], face[ib], face[ic]]);
        }
        poly.remove(idx);
    }
    if poly.len() == 3 {
        let (a, b, c) = (face[poly[0]], face[poly[1]], face[poly[2]]);
        if a != b && b != c && a != c {
            out.push([a, b, c]);
        }
    }
}

// --- Distance helpers for spatial selectors ---

fn seg_point_dist_sq(a: DVec3, b: DVec3, p: DVec3) -> f64 {
    let ab = b - a;
    let den = ab.length_squared();
    let t = if den > 1e-24 { ((p - a).dot(ab) / den).clamp(0.0, 1.0) } else { 0.0 };
    (a + ab * t - p).length_squared()
}

fn polyline_point_dist_sq(path: &[DVec3], p: DVec3) -> f64 {
    match path.len() {
        0 => f64::INFINITY,
        1 => (path[0] - p).length_squared(),
        _ => path
            .windows(2)
            .map(|w| seg_point_dist_sq(w[0], w[1], p))
            .fold(f64::INFINITY, f64::min),
    }
}

fn seg_seg_dist_sq(p1: DVec3, q1: DVec3, p2: DVec3, q2: DVec3) -> f64 {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.length_squared();
    let e = d2.length_squared();
    let f = d2.dot(r);
    if a <= 1e-24 && e <= 1e-24 {
        return r.length_squared();
    }
    let (s, t) = if a <= 1e-24 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= 1e-24 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s = if denom != 0.0 { ((b * f - c * e) / denom).clamp(0.0, 1.0) } else { 0.0 };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };
    (p1 + d1 * s - (p2 + d2 * t)).length_squared()
}

fn parse_path(v: &Value, label: &str) -> Result<Vec<DVec3>> {
    let arr = v
        .as_array()
        .filter(|a| !a.is_empty())
        .ok_or_else(|| diag::err("BA307", format!("{label} must be a non-empty array of [x,y,z] points"), Some(&v.to_string()), "", None))?;
    arr.iter().map(|p| Ok(point(p, label)?.as_dvec3())).collect()
}

fn side_dir(name: &str) -> Option<(DVec3, bool)> {
    // Second bool = extremal cap preference (e.g. "top" prefers the top cap, "+z" matches all +Z faces)
    match name {
        "top" => Some((DVec3::Z, true)),
        "+z" | "z" => Some((DVec3::Z, false)),
        "bottom" => Some((DVec3::NEG_Z, true)),
        "-z" => Some((DVec3::NEG_Z, false)),
        "front" => Some((DVec3::NEG_Y, true)),
        "-y" => Some((DVec3::NEG_Y, false)),
        "back" => Some((DVec3::Y, true)),
        "+y" | "y" => Some((DVec3::Y, false)),
        "right" => Some((DVec3::X, true)),
        "+x" | "x" => Some((DVec3::X, false)),
        "left" => Some((DVec3::NEG_X, true)),
        "-x" => Some((DVec3::NEG_X, false)),
        _ => None,
    }
}

fn parse_range(v: &Value, label: &str) -> Result<(f64, f64)> {
    let arr = v
        .as_array()
        .filter(|a| a.len() == 2)
        .ok_or_else(|| diag::err("BA307", format!("{label} range must be [min, max]"), Some(&v.to_string()), "", None))?;
    let a = num(&arr[0], label)? as f64;
    let b = num(&arr[1], label)? as f64;
    Ok((a.min(b), a.max(b)))
}

// --- Face selection ---

pub(crate) fn select_faces(mesh: &PolyMesh, selector: &Value) -> Result<Vec<usize>> {
    if mesh.faces.is_empty() {
        return Ok(Vec::new());
    }
    if let Some(arr) = selector.as_array() {
        // Check if someone passed a raw point [x, y, z] directly as selector -> nearest face!
        if arr.len() == 3 && arr.iter().all(Value::is_number) {
            return select_faces(mesh, &json!({ "near": selector }));
        }
        let mut union = BTreeSet::new();
        for item in arr {
            for idx in select_faces(mesh, item)? {
                union.insert(idx);
            }
        }
        return Ok(union.into_iter().collect());
    }

    let nf = mesh.faces.len();
    let f_info: Vec<(DVec3, DVec3)> = mesh
        .faces
        .iter()
        .map(|f| face_normal_center(&mesh.positions, f))
        .collect();
    let (lo, hi) = mesh.bbox();
    let span = (hi - lo).as_dvec3();

    if let Some(s) = selector.as_str() {
        let key = s.trim().to_ascii_lowercase();
        match key.as_str() {
            "all" | "*" => return Ok((0..nf).collect()),
            "inner" | "inset" | "cap" | "last" => {
                if !mesh.last_inner.is_empty() {
                    return Ok(mesh.last_inner.iter().copied().filter(|&i| i < nf).collect());
                }
                bail!("error[BA307]: selector '{s}' requires a preceding extrudeFaces or insetFaces");
            }
            "sides" | "walls" => {
                if !mesh.last_sides.is_empty() {
                    return Ok(mesh.last_sides.iter().copied().filter(|&i| i < nf).collect());
                }
                bail!("error[BA307]: selector '{s}' requires a preceding extrudeFaces or insetFaces");
            }
            "boundary" | "open" => {
                let bset = boundary_edge_set(mesh);
                return Ok((0..nf)
                    .filter(|&fi| {
                        let f = &mesh.faces[fi];
                        (0..f.len()).any(|k| bset.contains(&edge_key(f[k], f[(k + 1) % f.len()])))
                    })
                    .collect());
            }
            other => {
                if let Some((dir, extremal)) = side_dir(other) {
                    let aligned: Vec<(usize, f64)> = (0..nf)
                        .filter_map(|fi| {
                            let (n, c) = f_info[fi];
                            (n.dot(dir) >= 0.55).then_some((fi, c.dot(dir)))
                        })
                        .collect();
                    if aligned.is_empty() {
                        return Ok(Vec::new());
                    }
                    if !extremal {
                        return Ok(aligned.into_iter().map(|(fi, _)| fi).collect());
                    }
                    let max_p = aligned.iter().map(|&(_, p)| p).fold(f64::NEG_INFINITY, f64::max);
                    let axis_span = dir.abs().dot(span).max(1e-6);
                    let tol = 0.08 * axis_span;
                    return Ok(aligned
                        .into_iter()
                        .filter(|&(_, p)| p >= max_p - tol)
                        .map(|(fi, _)| fi)
                        .collect());
                }
                return Err(diag::unknown(
                    "BA307",
                    "face selector",
                    other,
                    &["top", "bottom", "front", "back", "left", "right", "+x", "-x", "+y", "-y", "+z", "-z", "inner", "sides", "boundary", "all"],
                    |h| format!("\"{h}\""),
                ));
            }
        }
    }

    let obj = selector.as_object().ok_or_else(|| {
        diag::err(
            "BA307",
            "face selector must be a string (e.g. \"top\", \"front\") or predicate ({ near, radius }, { box }, { normal, dot })",
            Some(&selector.to_string()),
            "",
            None,
        )
    })?;

    if let Some(inner) = obj.get("selector") {
        return select_faces(mesh, inner);
    }

    let mut candidates: Vec<usize> = if let Some(side) = obj.get("side").and_then(Value::as_str) {
        select_faces(mesh, &json!(side))?
    } else {
        (0..nf).collect()
    };

    if let Some(norm_v) = obj.get("normal").or_else(|| obj.get("dir")) {
        let dir = if let Some(s) = norm_v.as_str() {
            side_dir(&s.to_ascii_lowercase())
                .map(|(d, _)| d)
                .ok_or_else(|| anyhow::anyhow!("error[BA307]: invalid normal direction '{s}'"))?
        } else {
            point(norm_v, "normal")?.as_dvec3().normalize_or_zero()
        };
        let min_dot = obj
            .get("dot")
            .or_else(|| obj.get("minDot"))
            .map(|v| num(v, "dot"))
            .transpose()?
            .unwrap_or(0.7) as f64;
        candidates.retain(|&fi| f_info[fi].0.dot(dir) >= min_dot);
    }

    if let Some(box_v) = obj.get("box") {
        let pair = box_v
            .as_array()
            .filter(|a| a.len() == 2)
            .ok_or_else(|| anyhow::anyhow!("error[BA307]: selector 'box' must be [[minX,minY,minZ], [maxX,maxY,maxZ]]"))?;
        let p0 = point(&pair[0], "box[0]")?.as_dvec3();
        let p1 = point(&pair[1], "box[1]")?.as_dvec3();
        let (blo, bhi) = (p0.min(p1), p0.max(p1));
        candidates.retain(|&fi| {
            let c = f_info[fi].1;
            c.x >= blo.x && c.x <= bhi.x && c.y >= blo.y && c.y <= bhi.y && c.z >= blo.z && c.z <= bhi.z
        });
    }
    for (ax_idx, ax_key) in [(0, "x"), (1, "y"), (2, "z")] {
        if let Some(rv) = obj.get(ax_key) {
            let (rlo, rhi) = parse_range(rv, ax_key)?;
            candidates.retain(|&fi| {
                let v = f_info[fi].1[ax_idx];
                v >= rlo && v <= rhi
            });
        }
    }

    if let Some(plane_v) = obj.get("plane") {
        let pobj = plane_v.as_object().context("error[BA307]: plane selector must be { normal, at, dist?, side? }")?;
        let nv = pobj.get("normal").or_else(|| pobj.get("n")).context("error[BA307]: plane selector requires 'normal'")?;
        let n = if let Some(s) = nv.as_str() {
            side_dir(&s.to_ascii_lowercase()).map(|(d, _)| d).context("error[BA307]: invalid plane normal")?
        } else {
            point(nv, "plane.normal")?.as_dvec3().normalize_or_zero()
        };
        let d0 = match pobj.get("at") {
            None | Some(Value::Null) => 0.0,
            Some(v) if v.is_number() => num(v, "plane.at")? as f64,
            Some(v) => point(v, "plane.at")?.as_dvec3().dot(n),
        };
        if let Some(side_s) = pobj.get("side").and_then(Value::as_str) {
            let plus = side_s != "-" && side_s != "neg" && side_s != "negative";
            candidates.retain(|&fi| {
                let s = f_info[fi].1.dot(n) - d0;
                if plus { s >= -1e-6 } else { s <= 1e-6 }
            });
        } else {
            let tol = pobj
                .get("dist")
                .or_else(|| pobj.get("tol"))
                .map(|v| positive(v, "plane.dist"))
                .transpose()?
                .unwrap_or((span.max_element() as f32 * 0.05).max(1e-3)) as f64;
            candidates.retain(|&fi| (f_info[fi].1.dot(n) - d0).abs() <= tol);
        }
    }

    if let Some(b_v) = obj.get("boundary")
        && flag(b_v, false, "boundary")?
    {
        let bset = boundary_edge_set(mesh);
        candidates.retain(|&fi| {
            let f = &mesh.faces[fi];
            (0..f.len()).any(|k| bset.contains(&edge_key(f[k], f[(k + 1) % f.len()])))
        });
    }

    if let Some(along_v) = obj.get("along").or_else(|| obj.get("path")) {
        let path = parse_path(along_v, "along")?;
        let r = obj
            .get("radius")
            .or_else(|| obj.get("r"))
            .map(|v| positive(v, "radius"))
            .transpose()?
            .unwrap_or((span.max_element() as f32 * 0.08).max(0.01)) as f64;
        let r2 = r * r;
        candidates.retain(|&fi| polyline_point_dist_sq(&path, f_info[fi].1) <= r2);
    }

    if let Some(near_v) = obj.get("near").or_else(|| obj.get("at")).or_else(|| obj.get("point")) {
        let p = point(near_v, "near")?.as_dvec3();
        let rad_opt = obj
            .get("radius")
            .or_else(|| obj.get("r"))
            .filter(|v| !v.is_null())
            .map(|v| positive(v, "radius"))
            .transpose()?;
        let face_dist2 = |fi: usize| -> f64 {
            let c_d2 = (f_info[fi].1 - p).length_squared();
            let f = &mesh.faces[fi];
            let mut best = c_d2;
            for k in 0..f.len() {
                let a = Vec3::from_array(mesh.positions[f[k] as usize]).as_dvec3();
                let b = Vec3::from_array(mesh.positions[f[(k + 1) % f.len()] as usize]).as_dvec3();
                best = best.min(seg_point_dist_sq(a, b, p));
            }
            best
        };
        if let Some(r) = rad_opt {
            let r2 = (r as f64) * (r as f64);
            candidates.retain(|&fi| face_dist2(fi) <= r2);
        } else {
            let k = count(obj.get("count").unwrap_or(&Value::Null), 1, 1, usize::MAX, "count")?;
            let mut scored: Vec<(f64, usize)> = candidates.into_iter().map(|fi| (face_dist2(fi), fi)).collect();
            scored.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            candidates = scored.into_iter().take(k).map(|(_, fi)| fi).collect();
            candidates.sort_unstable();
        }
    }

    Ok(candidates)
}

fn boundary_edge_set(mesh: &PolyMesh) -> BTreeSet<(u32, u32)> {
    let mut counts: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    for f in &mesh.faces {
        for k in 0..f.len() {
            *counts.entry(edge_key(f[k], f[(k + 1) % f.len()])).or_default() += 1;
        }
    }
    counts
        .into_iter()
        .filter_map(|(ek, c)| (c == 1).then_some(ek))
        .collect()
}

// --- Edge selection ---

struct EdgeMeta {
    key: (u32, u32),
    faces: Vec<usize>,
    dir_ok: bool,
}

fn collect_edges(mesh: &PolyMesh) -> Vec<EdgeMeta> {
    let mut map: BTreeMap<(u32, u32), (Vec<usize>, Vec<bool>)> = BTreeMap::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        for k in 0..f.len() {
            let u = f[k];
            let v = f[(k + 1) % f.len()];
            if u == v {
                continue;
            }
            let ek = edge_key(u, v);
            let entry = map.entry(ek).or_default();
            entry.0.push(fi);
            entry.1.push(u < v);
        }
    }
    map.into_iter()
        .map(|(key, (faces, dirs))| {
            let dir_ok = faces.len() == 2 && dirs[0] != dirs[1];
            EdgeMeta { key, faces, dir_ok }
        })
        .collect()
}

pub(crate) fn select_edges(mesh: &PolyMesh, selector: &Value) -> Result<Vec<(u32, u32)>> {
    if mesh.faces.is_empty() {
        return Ok(Vec::new());
    }
    if let Some(arr) = selector.as_array() {
        if arr.len() == 3 && arr.iter().all(Value::is_number) {
            return select_edges(mesh, &json!({ "near": selector }));
        }
        let mut union = BTreeSet::new();
        for item in arr {
            for ek in select_edges(mesh, item)? {
                union.insert(ek);
            }
        }
        return Ok(union.into_iter().collect());
    }

    let edges = collect_edges(mesh);
    let f_info: Vec<(DVec3, DVec3)> = mesh
        .faces
        .iter()
        .map(|f| face_normal_center(&mesh.positions, f))
        .collect();
    let (lo, hi) = mesh.bbox();
    let center = ((lo + hi) * 0.5).as_dvec3();
    let span = (hi - lo).as_dvec3();

    let is_sharp = |em: &EdgeMeta, cos_thresh: f64| -> bool {
        if em.faces.len() != 2 || !em.dir_ok {
            return true;
        }
        f_info[em.faces[0]].0.dot(f_info[em.faces[1]].0) <= cos_thresh
    };
    let is_convex = |em: &EdgeMeta| -> bool {
        if em.faces.len() != 2 || !em.dir_ok {
            return false;
        }
        let f0 = &mesh.faces[em.faces[0]];
        for k in 0..f0.len() {
            let u = f0[k];
            let v = f0[(k + 1) % f0.len()];
            if edge_key(u, v) == em.key {
                let pa = Vec3::from_array(mesh.positions[u as usize]).as_dvec3();
                let pb = Vec3::from_array(mesh.positions[v as usize]).as_dvec3();
                let dir = (pb - pa).normalize_or_zero();
                let n0 = f_info[em.faces[0]].0;
                let n1 = f_info[em.faces[1]].0;
                return n0.dot(n1) <= 0.999 && n0.cross(n1).dot(dir) > 0.0;
            }
        }
        false
    };
    let is_concave = |em: &EdgeMeta| -> bool {
        if em.faces.len() != 2 || !em.dir_ok {
            return false;
        }
        let f0 = &mesh.faces[em.faces[0]];
        for k in 0..f0.len() {
            let u = f0[k];
            let v = f0[(k + 1) % f0.len()];
            if edge_key(u, v) == em.key {
                let pa = Vec3::from_array(mesh.positions[u as usize]).as_dvec3();
                let pb = Vec3::from_array(mesh.positions[v as usize]).as_dvec3();
                let dir = (pb - pa).normalize_or_zero();
                let n0 = f_info[em.faces[0]].0;
                let n1 = f_info[em.faces[1]].0;
                return n0.dot(n1) <= 0.999 && n0.cross(n1).dot(dir) < 0.0;
            }
        }
        false
    };

    let face_perimeter_edges = |face_indices: &[usize]| -> Vec<(u32, u32)> {
        let fset: BTreeSet<usize> = face_indices.iter().copied().collect();
        edges
            .iter()
            .filter(|em| {
                let in_cnt = em.faces.iter().filter(|fi| fset.contains(fi)).count();
                in_cnt == 1
            })
            .map(|em| em.key)
            .collect()
    };

    if let Some(s) = selector.as_str() {
        let key = s.trim().to_ascii_lowercase();
        let cos30 = 30.0_f64.to_radians().cos();
        match key.as_str() {
            "all" | "*" => return Ok(edges.into_iter().map(|e| e.key).collect()),
            "sharp" | "feature" => return Ok(edges.into_iter().filter(|e| is_sharp(e, cos30)).map(|e| e.key).collect()),
            "convex" => return Ok(edges.into_iter().filter(|e| is_convex(e)).map(|e| e.key).collect()),
            "concave" => return Ok(edges.into_iter().filter(|e| is_concave(e)).map(|e| e.key).collect()),
            "boundary" | "open" => return Ok(edges.into_iter().filter(|e| e.faces.len() == 1).map(|e| e.key).collect()),
            "vertical" => {
                return Ok(edges
                    .into_iter()
                    .filter(|e| {
                        let pa = Vec3::from_array(mesh.positions[e.key.0 as usize]).as_dvec3();
                        let pb = Vec3::from_array(mesh.positions[e.key.1 as usize]).as_dvec3();
                        (pb - pa).normalize_or_zero().z.abs() >= 0.85
                    })
                    .map(|e| e.key)
                    .collect());
            }
            "horizontal" | "rim" => {
                return Ok(edges
                    .into_iter()
                    .filter(|e| {
                        let pa = Vec3::from_array(mesh.positions[e.key.0 as usize]).as_dvec3();
                        let pb = Vec3::from_array(mesh.positions[e.key.1 as usize]).as_dvec3();
                        (pb - pa).normalize_or_zero().z.abs() <= 0.25 && is_sharp(e, cos30)
                    })
                    .map(|e| e.key)
                    .collect());
            }
            "outer_rim" => {
                return Ok(edges
                    .into_iter()
                    .filter(|e| {
                        let pa = Vec3::from_array(mesh.positions[e.key.0 as usize]).as_dvec3();
                        let pb = Vec3::from_array(mesh.positions[e.key.1 as usize]).as_dvec3();
                        let mid = (pa + pb) * 0.5 - center;
                        let horiz = (pb - pa).normalize_or_zero().z.abs() <= 0.25;
                        let n_sum: DVec3 = e.faces.iter().map(|&fi| f_info[fi].0).sum();
                        horiz && is_sharp(e, cos30) && n_sum.truncate().dot(mid.truncate()) > 0.0
                    })
                    .map(|e| e.key)
                    .collect());
            }
            "inner" | "inset" | "cap" | "last" => {
                if mesh.last_inner.is_empty() {
                    bail!("error[BA306]: edge selector '{s}' requires a preceding extrudeFaces or insetFaces");
                }
                return Ok(face_perimeter_edges(&mesh.last_inner));
            }
            other => {
                let side_name = other.strip_suffix("_rim").unwrap_or(other);
                if side_dir(side_name).is_some() {
                    let f_sel = select_faces(mesh, &json!(side_name))?;
                    let perim = face_perimeter_edges(&f_sel);
                    if !perim.is_empty() {
                        return Ok(perim);
                    }
                    // Fallback: all edges of matching faces
                    let fset: BTreeSet<usize> = f_sel.into_iter().collect();
                    return Ok(edges
                        .into_iter()
                        .filter(|e| e.faces.iter().any(|fi| fset.contains(fi)))
                        .map(|e| e.key)
                        .collect());
                }
                return Err(diag::unknown(
                    "BA306",
                    "edge selector",
                    other,
                    &[
                        "all", "sharp", "convex", "concave", "boundary", "vertical", "horizontal",
                        "rim", "outer_rim", "top_rim", "bottom_rim", "front_rim", "back_rim",
                        "left_rim", "right_rim", "top", "bottom", "front", "back", "left", "right",
                        "+x", "-x", "+y", "-y", "+z", "-z", "inner",
                    ],
                    |h| format!("\"{h}\""),
                ));
            }
        }
    }

    let obj = selector.as_object().ok_or_else(|| {
        diag::err(
            "BA306",
            "edge selector must be a string (e.g. \"top_rim\", \"sharp\") or predicate ({ near, radius }, { along, radius }, { box })",
            Some(&selector.to_string()),
            "",
            None,
        )
    })?;

    if let Some(inner) = obj.get("selector") {
        return select_edges(mesh, inner);
    }

    let mut candidates: Vec<&EdgeMeta> = edges.iter().collect();

    if let Some(side) = obj.get("side").and_then(Value::as_str) {
        let base_set: BTreeSet<(u32, u32)> = select_edges(mesh, &json!(side))?.into_iter().collect();
        candidates.retain(|e| base_set.contains(&e.key));
    }

    if let Some(b_v) = obj.get("boundary")
        && flag(b_v, false, "boundary")?
    {
        candidates.retain(|e| e.faces.len() == 1);
    }

    if let Some(ang_v) = obj.get("angle").or_else(|| obj.get("minAngle")) {
        let deg = num(ang_v, "minAngle")? as f64;
        let cos_t = deg.clamp(0.0, 180.0).to_radians().cos();
        candidates.retain(|e| is_sharp(e, cos_t));
    }

    if let Some(sh_v) = obj.get("sharp")
        && flag(sh_v, false, "sharp")?
    {
        let cos30 = 30.0_f64.to_radians().cos();
        candidates.retain(|e| is_sharp(e, cos30));
    }

    if let Some(norm_v) = obj.get("normal").or_else(|| obj.get("dir")) {
        let dir = if let Some(s) = norm_v.as_str() {
            side_dir(&s.to_ascii_lowercase())
                .map(|(d, _)| d)
                .context("error[BA306]: invalid normal direction")?
        } else {
            point(norm_v, "normal")?.as_dvec3().normalize_or_zero()
        };
        let min_dot = obj
            .get("dot")
            .or_else(|| obj.get("minDot"))
            .map(|v| num(v, "dot"))
            .transpose()?
            .unwrap_or(0.65) as f64;
        candidates.retain(|e| {
            let avg_n = e
                .faces
                .iter()
                .map(|&fi| f_info[fi].0)
                .sum::<DVec3>()
                .normalize_or_zero();
            avg_n.dot(dir) >= min_dot
        });
    }

    if let Some(ax_s) = obj.get("axis").and_then(Value::as_str) {
        let ax = match ax_s {
            "x" | "X" => 0,
            "y" | "Y" => 1,
            "z" | "Z" => 2,
            other => return Err(diag::unknown("BA302", "axis", other, &["x", "y", "z"], |h| format!("\"{h}\""))),
        };
        if let Some(at_v) = obj.get("at") {
            let at = num(at_v, "at")? as f64;
            let tol = obj
                .get("tol")
                .or_else(|| obj.get("dist"))
                .map(|v| positive(v, "tol"))
                .transpose()?
                .unwrap_or((span[ax] as f32 * 0.03).max(1e-4)) as f64;
            candidates.retain(|e| {
                let pa = mesh.positions[e.key.0 as usize][ax] as f64;
                let pb = mesh.positions[e.key.1 as usize][ax] as f64;
                (pa - at).abs() <= tol && (pb - at).abs() <= tol
            });
        } else {
            candidates.retain(|e| {
                let pa = Vec3::from_array(mesh.positions[e.key.0 as usize]).as_dvec3();
                let pb = Vec3::from_array(mesh.positions[e.key.1 as usize]).as_dvec3();
                (pb - pa).normalize_or_zero()[ax].abs() >= 0.85
            });
        }
    }

    if let Some(box_v) = obj.get("box") {
        let pair = box_v
            .as_array()
            .filter(|a| a.len() == 2)
            .context("error[BA306]: selector 'box' must be [[minX,minY,minZ], [maxX,maxY,maxZ]]")?;
        let p0 = point(&pair[0], "box[0]")?.as_dvec3();
        let p1 = point(&pair[1], "box[1]")?.as_dvec3();
        let (blo, bhi) = (p0.min(p1), p0.max(p1));
        candidates.retain(|e| {
            let pa = Vec3::from_array(mesh.positions[e.key.0 as usize]).as_dvec3();
            let pb = Vec3::from_array(mesh.positions[e.key.1 as usize]).as_dvec3();
            let mid = (pa + pb) * 0.5;
            mid.x >= blo.x && mid.x <= bhi.x && mid.y >= blo.y && mid.y <= bhi.y && mid.z >= blo.z && mid.z <= bhi.z
        });
    }
    for (ax_idx, ax_key) in [(0, "x"), (1, "y"), (2, "z")] {
        if let Some(rv) = obj.get(ax_key) {
            let (rlo, rhi) = parse_range(rv, ax_key)?;
            candidates.retain(|e| {
                let pa = mesh.positions[e.key.0 as usize][ax_idx] as f64;
                let pb = mesh.positions[e.key.1 as usize][ax_idx] as f64;
                let mid = 0.5 * (pa + pb);
                mid >= rlo && mid <= rhi
            });
        }
    }

    if let Some(plane_v) = obj.get("plane") {
        let pobj = plane_v.as_object().context("error[BA306]: plane selector must be { normal, at, dist? }")?;
        let nv = pobj.get("normal").or_else(|| pobj.get("n")).context("error[BA306]: plane selector requires 'normal'")?;
        let n = if let Some(s) = nv.as_str() {
            side_dir(&s.to_ascii_lowercase()).map(|(d, _)| d).context("error[BA306]: invalid plane normal")?
        } else {
            point(nv, "plane.normal")?.as_dvec3().normalize_or_zero()
        };
        let d0 = match pobj.get("at") {
            None | Some(Value::Null) => 0.0,
            Some(v) if v.is_number() => num(v, "plane.at")? as f64,
            Some(v) => point(v, "plane.at")?.as_dvec3().dot(n),
        };
        let tol = pobj
            .get("dist")
            .or_else(|| pobj.get("tol"))
            .map(|v| positive(v, "plane.dist"))
            .transpose()?
            .unwrap_or((span.max_element() as f32 * 0.03).max(1e-4)) as f64;
        candidates.retain(|e| {
            let pa = Vec3::from_array(mesh.positions[e.key.0 as usize]).as_dvec3();
            let pb = Vec3::from_array(mesh.positions[e.key.1 as usize]).as_dvec3();
            (pa.dot(n) - d0).abs() <= tol && (pb.dot(n) - d0).abs() <= tol
        });
    }

    if let Some(along_v) = obj.get("along").or_else(|| obj.get("path")) {
        let path = parse_path(along_v, "along")?;
        let r = obj
            .get("radius")
            .or_else(|| obj.get("r"))
            .map(|v| positive(v, "radius"))
            .transpose()?
            .unwrap_or((span.max_element() as f32 * 0.06).max(0.008)) as f64;
        let r2 = r * r;
        candidates.retain(|e| {
            let pa = Vec3::from_array(mesh.positions[e.key.0 as usize]).as_dvec3();
            let pb = Vec3::from_array(mesh.positions[e.key.1 as usize]).as_dvec3();
            if path.len() == 1 {
                seg_point_dist_sq(pa, pb, path[0]) <= r2
            } else {
                path.windows(2).any(|w| seg_seg_dist_sq(pa, pb, w[0], w[1]) <= r2)
            }
        });
    }

    if let Some(near_v) = obj.get("near").or_else(|| obj.get("at")).or_else(|| obj.get("point")) {
        let p = point(near_v, "near")?.as_dvec3();
        let rad_opt = obj
            .get("radius")
            .or_else(|| obj.get("r"))
            .filter(|v| !v.is_null())
            .map(|v| positive(v, "radius"))
            .transpose()?;
        let edge_d2 = |e: &EdgeMeta| {
            let pa = Vec3::from_array(mesh.positions[e.key.0 as usize]).as_dvec3();
            let pb = Vec3::from_array(mesh.positions[e.key.1 as usize]).as_dvec3();
            seg_point_dist_sq(pa, pb, p)
        };
        if let Some(r) = rad_opt {
            let r2 = (r as f64) * (r as f64);
            candidates.retain(|e| edge_d2(e) <= r2);
        } else {
            let k = count(obj.get("count").unwrap_or(&Value::Null), 1, 1, usize::MAX, "count")?;
            let mut scored: Vec<(f64, (u32, u32))> = candidates.into_iter().map(|e| (edge_d2(e), e.key)).collect();
            scored.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let mut out: Vec<(u32, u32)> = scored.into_iter().take(k).map(|(_, ek)| ek).collect();
            out.sort_unstable();
            return Ok(out);
        }
    }

    Ok(candidates.into_iter().map(|e| e.key).collect())
}

pub(crate) fn inspect_faces(mesh: &PolyMesh, selector: &Value) -> Result<Value> {
    let sel = select_faces(mesh, selector)?;
    if sel.is_empty() {
        return Ok(json!({ "count": 0, "center": null, "normal": null, "area": 0.0, "bbox": null }));
    }
    let mut area_sum = 0.0;
    let mut c_sum = DVec3::ZERO;
    let mut n_sum = DVec3::ZERO;
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    for &fi in &sel {
        let f = &mesh.faces[fi];
        let (n, c) = face_normal_center(&mesh.positions, f);
        let a = face_area(&mesh.positions, f).max(1e-12);
        area_sum += a;
        c_sum += c * a;
        n_sum += n * a;
        for &v in f {
            let p = Vec3::from_array(mesh.positions[v as usize]);
            lo = lo.min(p);
            hi = hi.max(p);
        }
    }
    let center = (c_sum / area_sum).as_vec3();
    let normal = n_sum.normalize_or_zero().as_vec3();
    Ok(json!({
        "count": sel.len(),
        "center": center.to_array(),
        "normal": normal.to_array(),
        "area": area_sum,
        "bbox": { "min": lo.to_array(), "max": hi.to_array() },
    }))
}

pub(crate) fn inspect_edges(mesh: &PolyMesh, selector: &Value) -> Result<Value> {
    let sel = select_edges(mesh, selector)?;
    if sel.is_empty() {
        return Ok(json!({ "count": 0, "center": null, "length": 0.0, "bbox": null }));
    }
    let mut len_sum = 0.0;
    let mut c_sum = DVec3::ZERO;
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    for &(u, v) in &sel {
        let pa = Vec3::from_array(mesh.positions[u as usize]);
        let pb = Vec3::from_array(mesh.positions[v as usize]);
        lo = lo.min(pa).min(pb);
        hi = hi.max(pa).max(pb);
        let l = (pb.as_dvec3() - pa.as_dvec3()).length();
        let w = l.max(1e-12);
        len_sum += l;
        c_sum += ((pa.as_dvec3() + pb.as_dvec3()) * 0.5) * w;
    }
    let center = if len_sum > 0.0 {
        (c_sum / len_sum).as_vec3()
    } else {
        (lo + hi) * 0.5
    };
    Ok(json!({
        "count": sel.len(),
        "center": center.to_array(),
        "length": len_sum,
        "bbox": { "min": lo.to_array(), "max": hi.to_array() },
    }))
}

// --- Connected face clusters ---

fn group_selected_faces(mesh: &PolyMesh, selected: &[usize], individual: bool) -> Vec<Vec<usize>> {
    if individual {
        return selected.iter().map(|&fi| vec![fi]).collect();
    }
    let sel_set: BTreeSet<usize> = selected.iter().copied().collect();
    let mut edge_to_sel: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
    for &fi in &sel_set {
        let f = &mesh.faces[fi];
        for k in 0..f.len() {
            edge_to_sel
                .entry(edge_key(f[k], f[(k + 1) % f.len()]))
                .or_default()
                .push(fi);
        }
    }
    let mut visited = BTreeSet::new();
    let mut clusters = Vec::new();
    for &start in &sel_set {
        if !visited.insert(start) {
            continue;
        }
        let mut comp = Vec::new();
        let mut q = VecDeque::from([start]);
        while let Some(cur) = q.pop_front() {
            comp.push(cur);
            let f = &mesh.faces[cur];
            for k in 0..f.len() {
                if let Some(nbrs) = edge_to_sel.get(&edge_key(f[k], f[(k + 1) % f.len()])) {
                    for &nb in nbrs {
                        if visited.insert(nb) {
                            q.push_back(nb);
                        }
                    }
                }
            }
        }
        comp.sort_unstable();
        clusters.push(comp);
    }
    clusters
}

fn parse_scale3(v: Option<&Value>) -> Result<DVec3> {
    let Some(v) = v.filter(|x| !x.is_null()) else {
        return Ok(DVec3::ONE);
    };
    if let Some(s) = v.as_f64() {
        ensure!(s.is_finite() && s > 0.0, "error[BA302]: scale must be a positive finite number");
        return Ok(DVec3::splat(s));
    }
    if let Some(arr) = v.as_array() {
        if arr.len() == 3 {
            let sx = positive(&arr[0], "scale[0]")? as f64;
            let sy = positive(&arr[1], "scale[1]")? as f64;
            let sz = positive(&arr[2], "scale[2]")? as f64;
            return Ok(DVec3::new(sx, sy, sz));
        } else if arr.len() == 2 {
            // Tangent-plane [su, sv] handled separately if needed, or XY
            let sx = positive(&arr[0], "scale[0]")? as f64;
            let sy = positive(&arr[1], "scale[1]")? as f64;
            return Ok(DVec3::new(sx, sy, 1.0));
        }
    }
    bail!("error[BA302]: scale must be a positive number or [sx, sy, sz]");
}

// --- 1. Extrude faces ---

pub(crate) fn extrude_faces(mesh: &mut PolyMesh, selector: &Value, dist: f32, opts: &Value) -> Result<()> {
    ensure!(dist.is_finite(), "error[BA302]: extrudeFaces dist must be finite");
    if let Some(ins_v) = opts.get("inset").filter(|v| !v.is_null()) {
        let ins = num(ins_v, "inset")?;
        ensure!(ins >= 0.0, "error[BA302]: extrudeFaces inset must be non-negative");
        if ins > 0.0 {
            let individual = flag(opts.get("individual").unwrap_or(&Value::Null), false, "individual")?;
            inset_faces(mesh, selector, ins, &json!({ "depth": 0.0, "individual": individual }))?;
            let mut rest = opts.clone();
            if let Some(m) = rest.as_object_mut() {
                m.remove("inset");
            }
            return extrude_faces(mesh, &json!("inner"), dist, &rest);
        }
    }

    let selected = select_faces(mesh, selector)?;
    if selected.is_empty() {
        let (lo, hi) = mesh.bbox();
        bail!(
            "error[BA307]: extrudeFaces selector matched 0 faces (mesh bbox min={:.4?}, max={:.4?})",
            lo.to_array(),
            hi.to_array()
        );
    }

    let individual = flag(opts.get("individual").unwrap_or(&Value::Null), false, "individual")?;
    let scale = parse_scale3(opts.get("scale"))?;
    let offset = match opts.get("offset").filter(|v| !v.is_null()) {
        Some(v) => point(v, "offset")?.as_dvec3(),
        None => DVec3::ZERO,
    };

    // If all faces of the mesh are selected and !individual, displace outward along averaged vertex normals.
    if !individual && selected.len() == mesh.faces.len() {
        let mut v_norm = vec![DVec3::ZERO; mesh.positions.len()];
        let mut center = DVec3::ZERO;
        for f in &mesh.faces {
            let (n, _) = face_normal_center(&mesh.positions, f);
            let a = face_area(&mesh.positions, f).max(1e-12);
            for &v in f {
                v_norm[v as usize] += n * a;
            }
        }
        if !mesh.positions.is_empty() {
            center = mesh
                .positions
                .iter()
                .map(|&p| Vec3::from_array(p).as_dvec3())
                .sum::<DVec3>()
                / (mesh.positions.len() as f64);
        }
        for (i, pos) in mesh.positions.iter_mut().enumerate() {
            let p = Vec3::from_array(*pos).as_dvec3();
            let vn = v_norm[i].normalize_or_zero();
            let scaled = center + (p - center) * scale;
            let q = scaled + vn * (dist as f64) + offset;
            *pos = q.as_vec3().to_array();
        }
        mesh.last_inner = (0..mesh.faces.len()).collect();
        mesh.last_sides.clear();
        return Ok(());
    }

    let clusters = group_selected_faces(mesh, &selected, individual);
    let mut new_inner = Vec::new();
    let mut new_sides = Vec::new();

    for cluster in clusters {
        // Directed half-edges inside this cluster; an edge (u -> v) is on the cluster boundary
        // iff (v -> u) does NOT belong to another face in `cset`.
        let mut half_edges = BTreeSet::new();
        let mut area_sum = 0.0;
        let mut n_sum = DVec3::ZERO;
        let mut c_sum = DVec3::ZERO;
        let mut cluster_verts = BTreeSet::new();

        for &fi in &cluster {
            let f = &mesh.faces[fi];
            let (n, c) = face_normal_center(&mesh.positions, f);
            let a = face_area(&mesh.positions, f).max(1e-12);
            area_sum += a;
            n_sum += n * a;
            c_sum += c * a;
            for k in 0..f.len() {
                let u = f[k];
                let v = f[(k + 1) % f.len()];
                half_edges.insert((u, v));
                cluster_verts.insert(u);
            }
        }
        let avg_n = n_sum.normalize_or_zero();
        let centroid = c_sum / area_sum.max(1e-18);

        let mut boundary_hes = Vec::new();
        for &fi in &cluster {
            let f = &mesh.faces[fi];
            for k in 0..f.len() {
                let u = f[k];
                let v = f[(k + 1) % f.len()];
                if !half_edges.contains(&(v, u)) {
                    boundary_hes.push((u, v));
                }
            }
        }

        // Duplicate all cluster vertices to extruded positions
        let mut dup_map: BTreeMap<u32, u32> = BTreeMap::new();
        for &v in &cluster_verts {
            let p = Vec3::from_array(mesh.positions[v as usize]).as_dvec3();
            // Scale in tangent plane + normal space around cluster centroid
            let rel = p - centroid;
            let scaled = if (scale.x - scale.y).abs() < 1e-9 && (scale.y - scale.z).abs() < 1e-9 {
                let n_comp = avg_n * rel.dot(avg_n);
                let t_comp = rel - n_comp;
                centroid + t_comp * scale.x + n_comp
            } else {
                centroid + rel * scale
            };
            let q = scaled + avg_n * (dist as f64) + offset;
            let nv = mesh.positions.len() as u32;
            mesh.positions.push(q.as_vec3().to_array());
            dup_map.insert(v, nv);
        }

        // Remap creases internal to / on boundary of cluster
        for &(u, v) in &half_edges {
            if let Some(&w) = mesh.creases.get(&edge_key(u, v))
                && w > 0.0
            {
                let nu = dup_map[&u];
                let nv = dup_map[&v];
                mesh.creases.insert(edge_key(nu, nv), w);
            }
        }

        // Update cluster faces to extruded vertices
        for &fi in &cluster {
            for v in &mut mesh.faces[fi] {
                *v = dup_map[v];
            }
            new_inner.push(fi);
        }

        // Bridge boundary half-edges with quads [u, v, v', u']
        for (u, v) in boundary_hes {
            let nu = dup_map[&u];
            let nv = dup_map[&v];
            let side_idx = mesh.faces.len();
            mesh.faces.push(vec![u, v, nv, nu]);
            new_sides.push(side_idx);
        }
    }

    mesh.compact();
    mesh.last_inner = new_inner;
    mesh.last_sides = new_sides;
    Ok(())
}

// --- 2. Inset faces ---

pub(crate) fn inset_faces(mesh: &mut PolyMesh, selector: &Value, thickness: f32, opts: &Value) -> Result<()> {
    ensure!(
        thickness.is_finite() && thickness > 0.0,
        "error[BA302]: insetFaces thickness must be a positive finite number"
    );
    let depth = opts
        .get("depth")
        .filter(|v| !v.is_null())
        .map(|v| num(v, "depth"))
        .transpose()?
        .unwrap_or(0.0) as f64;
    let individual = flag(opts.get("individual").unwrap_or(&Value::Null), false, "individual")?;

    let selected = select_faces(mesh, selector)?;
    if selected.is_empty() {
        let (lo, hi) = mesh.bbox();
        bail!(
            "error[BA307]: insetFaces selector matched 0 faces (mesh bbox min={:.4?}, max={:.4?})",
            lo.to_array(),
            hi.to_array()
        );
    }

    let clusters = group_selected_faces(mesh, &selected, individual);
    let mut new_inner = Vec::new();
    let mut new_sides = Vec::new();

    for cluster in clusters {
        let mut half_edges: BTreeMap<(u32, u32), usize> = BTreeMap::new();
        let mut area_sum = 0.0;
        let mut n_sum = DVec3::ZERO;
        let mut c_sum = DVec3::ZERO;
        let mut cluster_verts = BTreeSet::new();

        for &fi in &cluster {
            let f = &mesh.faces[fi];
            let (n, c) = face_normal_center(&mesh.positions, f);
            let a = face_area(&mesh.positions, f).max(1e-12);
            area_sum += a;
            n_sum += n * a;
            c_sum += c * a;
            for k in 0..f.len() {
                let u = f[k];
                let v = f[(k + 1) % f.len()];
                half_edges.insert((u, v), fi);
                cluster_verts.insert(u);
            }
        }
        let avg_n = n_sum.normalize_or_zero();
        let centroid = c_sum / area_sum.max(1e-18);

        let mut boundary_hes: Vec<(u32, u32, usize)> = Vec::new();
        for (&(u, v), &fi) in &half_edges {
            if !half_edges.contains_key(&(v, u)) {
                boundary_hes.push((u, v, fi));
            }
        }
        if boundary_hes.is_empty() {
            // Whole closed shell selected without individual: fall back to individual face inset!
            return inset_faces(mesh, selector, thickness, &json!({ "depth": depth, "individual": true }));
        }

        // Clamp thickness safely to 44% of local cluster radius so vertices never cross/invert
        let mut min_span = f64::INFINITY;
        for &(u, v, _) in &boundary_hes {
            let pa = Vec3::from_array(mesh.positions[u as usize]).as_dvec3();
            let pb = Vec3::from_array(mesh.positions[v as usize]).as_dvec3();
            // Project onto tangent plane around centroid
            let ra = (pa - centroid) - avg_n * (pa - centroid).dot(avg_n);
            let rb = (pb - centroid) - avg_n * (pb - centroid).dot(avg_n);
            let d_line = seg_point_dist_sq(ra, rb, DVec3::ZERO).sqrt();
            if d_line > 1e-9 {
                min_span = min_span.min(d_line);
            }
        }
        let max_safe_t = if min_span.is_finite() { min_span * 0.82 } else { thickness as f64 };
        let eff_t = (thickness as f64).min(max_safe_t);
        let contract_ratio = if min_span.is_finite() && min_span > 1e-9 {
            (1.0 - eff_t / min_span).clamp(0.08, 1.0)
        } else {
            1.0
        };

        // Incoming and outgoing boundary half-edges per boundary vertex
        let mut incoming: BTreeMap<u32, Vec<(u32, usize)>> = BTreeMap::new();
        let mut outgoing: BTreeMap<u32, Vec<(u32, usize)>> = BTreeMap::new();
        for &(u, v, fi) in &boundary_hes {
            outgoing.entry(u).or_default().push((v, fi));
            incoming.entry(v).or_default().push((u, fi));
        }

        let mut dup_map: BTreeMap<u32, u32> = BTreeMap::new();
        for &v in &cluster_verts {
            let pv = Vec3::from_array(mesh.positions[v as usize]).as_dvec3();
            let q = if let (Some(inc), Some(out)) = (incoming.get(&v), outgoing.get(&v))
                && inc.len() == 1
                && out.len() == 1
            {
                let (u_prev, fi_prev) = inc[0];
                let (w_next, fi_next) = out[0];
                let p_prev = Vec3::from_array(mesh.positions[u_prev as usize]).as_dvec3();
                let p_next = Vec3::from_array(mesh.positions[w_next as usize]).as_dvec3();
                let (n1, _) = face_normal_center(&mesh.positions, &mesh.faces[fi_prev]);
                let (n2, _) = face_normal_center(&mesh.positions, &mesh.faces[fi_next]);
                let e1 = (pv - p_prev).normalize_or_zero();
                let e2 = (p_next - pv).normalize_or_zero();
                // Inward tangent perpendicular to boundary edge in each face plane
                let t1 = n1.cross(e1).normalize_or_zero();
                let t2 = n2.cross(e2).normalize_or_zero();
                let denom = (1.0 + t1.dot(t2)).max(0.25);
                let mut miter = (t1 + t2) / denom;
                let mlen = miter.length();
                if mlen > 2.4 {
                    miter *= 2.4 / mlen;
                }
                let mut offset_vec = miter * eff_t;
                // Also guard against crossing centroid
                let to_c = (centroid - pv) - avg_n * (centroid - pv).dot(avg_n);
                let to_c_len = to_c.length();
                if to_c_len > 1e-9 && offset_vec.length() > to_c_len * 0.88 {
                    offset_vec = offset_vec.normalize_or_zero() * (to_c_len * 0.88);
                }
                pv + offset_vec + avg_n * depth
            } else {
                // Interior vertex or multi-loop pinch vertex: contract proportionally toward centroid + depth
                let rel = pv - centroid;
                let n_comp = avg_n * rel.dot(avg_n);
                let t_comp = rel - n_comp;
                centroid + t_comp * contract_ratio + n_comp + avg_n * depth
            };
            let nv = mesh.positions.len() as u32;
            mesh.positions.push(q.as_vec3().to_array());
            dup_map.insert(v, nv);
        }

        for &fi in &cluster {
            for v in &mut mesh.faces[fi] {
                *v = dup_map[v];
            }
            new_inner.push(fi);
        }

        for (u, v, _) in boundary_hes {
            let nu = dup_map[&u];
            let nv = dup_map[&v];
            let side_idx = mesh.faces.len();
            mesh.faces.push(vec![u, v, nv, nu]);
            new_sides.push(side_idx);
        }
    }

    mesh.compact();
    mesh.last_inner = new_inner;
    mesh.last_sides = new_sides;
    Ok(())
}

// --- 3. Plane slice & Loop Cut ---

/// Slice all polygons in `mesh` cleanly by plane `n . P = d`, returning the IDs of all vertices lying on the plane.
pub(crate) fn slice_by_plane(mesh: &mut PolyMesh, n: DVec3, d: f64, snap_eps: f64) -> Vec<u32> {
    let n = n.normalize_or_zero();
    if n.length_squared() < 0.5 {
        return Vec::new();
    }
    let mut dists: Vec<f64> = mesh
        .positions
        .iter()
        .map(|&p| Vec3::from_array(p).as_dvec3().dot(n) - d)
        .collect();
    let mut on_plane_set = BTreeSet::new();
    for (vi, s) in dists.iter_mut().enumerate() {
        if s.abs() <= snap_eps {
            let p = Vec3::from_array(mesh.positions[vi]).as_dvec3();
            let snapped = p - n * (*s);
            mesh.positions[vi] = snapped.as_vec3().to_array();
            *s = 0.0;
            on_plane_set.insert(vi as u32);
        }
    }

    let mut split_cache: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    let old_faces = std::mem::take(&mut mesh.faces);
    let mut next_faces = Vec::with_capacity(old_faces.len() + 16);

    for face in old_faces {
        if face.len() < 3 {
            continue;
        }
        let has_pos = face.iter().any(|&v| dists[v as usize] > 0.0);
        let has_neg = face.iter().any(|&v| dists[v as usize] < 0.0);
        if !has_pos || !has_neg {
            next_faces.push(face);
            continue;
        }
        // Build expanded polygon inserting split vertices on straddling edges
        let mut exp_v = Vec::with_capacity(face.len() + 2);
        let mut exp_s = Vec::with_capacity(face.len() + 2);
        for k in 0..face.len() {
            let u = face[k];
            let v = face[(k + 1) % face.len()];
            let su = dists[u as usize];
            let sv = dists[v as usize];
            exp_v.push(u);
            exp_s.push(su);
            if (su > 0.0 && sv < 0.0) || (su < 0.0 && sv > 0.0) {
                let ek = edge_key(u, v);
                let mid = *split_cache.entry(ek).or_insert_with(|| {
                    let pa = Vec3::from_array(mesh.positions[ek.0 as usize]).as_dvec3();
                    let pb = Vec3::from_array(mesh.positions[ek.1 as usize]).as_dvec3();
                    let sa = dists[ek.0 as usize];
                    let sb = dists[ek.1 as usize];
                    let t = (-sa / (sb - sa)).clamp(0.0, 1.0);
                    let q = pa + (pb - pa) * t;
                    let id = mesh.positions.len() as u32;
                    mesh.positions.push(q.as_vec3().to_array());
                    dists.push(0.0);
                    if let Some(&cw) = mesh.creases.get(&ek)
                        && cw > 0.0
                    {
                        mesh.creases.insert(edge_key(ek.0, id), cw);
                        mesh.creases.insert(edge_key(id, ek.1), cw);
                    }
                    id
                });
                on_plane_set.insert(mid);
                exp_v.push(mid);
                exp_s.push(0.0);
            }
        }
        // Partition convex/planar polygon into neg (s <= 0) and pos (s >= 0) halves
        let mut f_pos = Vec::new();
        let mut f_neg = Vec::new();
        for (&v, &s) in exp_v.iter().zip(exp_s.iter()) {
            if s >= 0.0 && f_pos.last() != Some(&v) {
                f_pos.push(v);
            }
            if s <= 0.0 && f_neg.last() != Some(&v) {
                f_neg.push(v);
            }
        }
        if f_pos.len() >= 2 && f_pos.first() == f_pos.last() {
            f_pos.pop();
        }
        if f_neg.len() >= 2 && f_neg.first() == f_neg.last() {
            f_neg.pop();
        }
        if f_neg.len() >= 3 {
            next_faces.push(f_neg);
        }
        if f_pos.len() >= 3 {
            next_faces.push(f_pos);
        }
    }
    mesh.faces = next_faces;
    on_plane_set.into_iter().collect()
}

pub(crate) fn loop_cut(mesh: &mut PolyMesh, axis_or_plane: &Value, pos: &Value, opts: &Value) -> Result<()> {
    let (lo, hi) = mesh.bbox();
    let diag_len = (hi - lo).length().max(1e-5) as f64;
    let snap_eps = 1e-6 * diag_len;

    let mut cuts = count(opts.get("cuts").unwrap_or(&Value::Null), 1, 1, 256, "cuts")?;
    let mut smooth = opts
        .get("smooth")
        .filter(|v| !v.is_null())
        .map(|v| num(v, "smooth"))
        .transpose()?
        .unwrap_or(0.0) as f64;

    let n = if let Some(s) = axis_or_plane.as_str() {
        match s.trim().to_ascii_lowercase().as_str() {
            "x" | "+x" | "-x" => DVec3::X,
            "y" | "+y" | "-y" => DVec3::Y,
            "z" | "+z" | "-z" => DVec3::Z,
            other => return Err(diag::unknown("BA302", "loopCut axis", other, &["x", "y", "z"], |h| format!("\"{h}\""))),
        }
    } else if let Some(obj) = axis_or_plane.as_object() {
        if let Some(c) = obj.get("cuts") {
            cuts = count(c, cuts, 1, 256, "cuts")?;
        }
        if let Some(sm) = obj.get("smooth").filter(|v| !v.is_null()) {
            smooth = num(sm, "smooth")? as f64;
        }
        let nv = obj.get("normal").or_else(|| obj.get("n")).or_else(|| obj.get("axis")).context("error[BA302]: loopCut plane object requires 'normal' or 'axis'")?;
        if let Some(s) = nv.as_str() {
            side_dir(&s.to_ascii_lowercase())
                .map(|(d, _)| d)
                .context("error[BA302]: invalid loopCut axis")?
        } else {
            point(nv, "loopCut.normal")?.as_dvec3().normalize_or_zero()
        }
    } else if axis_or_plane.is_array() {
        point(axis_or_plane, "loopCut.normal")?.as_dvec3().normalize_or_zero()
    } else {
        bail!("error[BA302]: loopCut expects an axis ('x'|'y'|'z') or plane ({{ normal: [nx,ny,nz], at }})");
    };
    ensure!(n.length_squared() > 0.5, "error[BA302]: loopCut plane normal must be non-zero");

    // Determine plane offsets d_list along normal `n`
    let mut min_p = f64::INFINITY;
    let mut max_p = f64::NEG_INFINITY;
    for &p in &mesh.positions {
        let proj = Vec3::from_array(p).as_dvec3().dot(n);
        min_p = min_p.min(proj);
        max_p = max_p.max(proj);
    }

    let pos_val = if pos.is_null() {
        axis_or_plane.as_object().and_then(|o| o.get("at")).unwrap_or(&Value::Null)
    } else {
        pos
    };

    let d_list: Vec<f64> = if pos_val.is_null() {
        (1..=cuts)
            .map(|i| min_p + (max_p - min_p) * (i as f64) / ((cuts + 1) as f64))
            .collect()
    } else if let Some(arr) = pos_val.as_array() {
        if arr.len() == 3
            && arr.iter().all(Value::is_number)
            && !axis_or_plane.is_string()
        {
            vec![point(pos_val, "loopCut.at")?.as_dvec3().dot(n)]
        } else {
            let mut out = Vec::with_capacity(arr.len());
            for v in arr {
                out.push(num(v, "loopCut pos")? as f64);
            }
            out
        }
    } else {
        let d0 = num(pos_val, "loopCut pos")? as f64;
        if cuts <= 1 {
            vec![d0]
        } else {
            // Spread `cuts` planes symmetrically around d0 within 40% of span
            let half_band = ((max_p - min_p) * 0.25).min((d0 - min_p).abs() * 0.8).min((max_p - d0).abs() * 0.8);
            (0..cuts)
                .map(|i| d0 - half_band + 2.0 * half_band * (i as f64) / ((cuts - 1) as f64))
                .collect()
        }
    };

    let mut cut_verts = BTreeSet::new();
    for d in d_list {
        for v in slice_by_plane(mesh, n, d, snap_eps) {
            cut_verts.insert(v);
        }
    }

    if smooth.abs() > 1e-6 && !cut_verts.is_empty() {
        let mut v_norm = vec![DVec3::ZERO; mesh.positions.len()];
        let mut v_elen = vec![(0.0f64, 0usize); mesh.positions.len()];
        for f in &mesh.faces {
            let (fnorm, _) = face_normal_center(&mesh.positions, f);
            for k in 0..f.len() {
                let u = f[k] as usize;
                let v = f[(k + 1) % f.len()] as usize;
                v_norm[u] += fnorm;
                let l = (Vec3::from_array(mesh.positions[v]).as_dvec3()
                    - Vec3::from_array(mesh.positions[u]).as_dvec3())
                .length();
                v_elen[u].0 += l;
                v_elen[u].1 += 1;
            }
        }
        for v in cut_verts {
            let vi = v as usize;
            let vn = v_norm[vi].normalize_or_zero();
            // Project normal displacement onto slice plane so loop stays straight
            let tangent_n = (vn - n * vn.dot(n)).normalize_or_zero();
            let avg_e = if v_elen[vi].1 > 0 { v_elen[vi].0 / v_elen[vi].1 as f64 } else { 0.0 };
            let delta = tangent_n * (smooth * avg_e * 0.25);
            let p = Vec3::from_array(mesh.positions[vi]).as_dvec3() + delta;
            mesh.positions[vi] = p.as_vec3().to_array();
        }
    }

    Ok(())
}

// --- 4. Edge Crease ---

pub(crate) fn set_crease(mesh: &mut PolyMesh, selector: &Value, weight: f32) -> Result<usize> {
    ensure!(
        weight.is_finite() && (0.0..=1.0).contains(&weight),
        "error[BA302]: crease weight must be in 0.0..=1.0 (got {weight})"
    );
    let edges = select_edges(mesh, selector)?;
    if edges.is_empty() {
        let (lo, hi) = mesh.bbox();
        bail!(
            "error[BA306]: crease selector matched 0 edges (mesh bbox min={:.4?}, max={:.4?})",
            lo.to_array(),
            hi.to_array()
        );
    }
    let count = edges.len();
    for ek in edges {
        if weight <= 1e-6 {
            mesh.creases.remove(&ek);
        } else {
            mesh.creases.insert(ek, weight);
        }
    }
    Ok(count)
}

// --- 5. Selective Edge Bevel ---

pub(crate) fn bevel_edges(mesh: &mut PolyMesh, selector: &Value, width: f32, opts: &Value) -> Result<()> {
    ensure!(
        width.is_finite() && width > 0.0,
        "error[BA302]: bevelEdges width must be a positive finite number"
    );
    let segs = count(opts.get("segs").or_else(|| opts.get("segments")).unwrap_or(&Value::Null), 1, 1, 32, "segs")?;
    let sel_edges: BTreeSet<(u32, u32)> = select_edges(mesh, selector)?.into_iter().collect();
    if sel_edges.is_empty() {
        let (lo, hi) = mesh.bbox();
        bail!(
            "error[BA306]: bevelEdges selector matched 0 edges (mesh bbox min={:.4?}, max={:.4?})",
            lo.to_array(),
            hi.to_array()
        );
    }

    // Clamp bevel width safely against 42% of the shortest edge incident to any beveled vertex
    let mut min_inc_len = f64::INFINITY;
    let mut active_verts = BTreeSet::new();
    for &(u, v) in &sel_edges {
        active_verts.insert(u);
        active_verts.insert(v);
    }
    for f in &mesh.faces {
        for k in 0..f.len() {
            let u = f[k];
            let v = f[(k + 1) % f.len()];
            if active_verts.contains(&u) || active_verts.contains(&v) {
                let pa = Vec3::from_array(mesh.positions[u as usize]).as_dvec3();
                let pb = Vec3::from_array(mesh.positions[v as usize]).as_dvec3();
                let l = (pb - pa).length();
                if l > 1e-9 {
                    min_inc_len = min_inc_len.min(l);
                }
            }
        }
    }
    let w = (width as f64).min(if min_inc_len.is_finite() { min_inc_len * 0.42 } else { width as f64 });

    let nv = mesh.positions.len();
    let nf = mesh.faces.len();
    let f_normals: Vec<DVec3> = mesh
        .faces
        .iter()
        .map(|f| face_normal_center(&mesh.positions, f).0)
        .collect();

    // Build half-edge incidence and manifold adjacency across unselected edges
    // A corner is (fi, k) representing vertex `mesh.faces[fi][k]`, with incoming edge from k-1 and outgoing edge to k+1.
    let mut corner_linear: Vec<(usize, usize)> = Vec::new();
    let mut corner_idx_map: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    // Directed edge (u, v) -> (fi, k) where f[k]=u, f[(k+1)%len]=v
    let mut he_owner: BTreeMap<(u32, u32), (usize, usize)> = BTreeMap::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        for k in 0..f.len() {
            let cid = corner_linear.len();
            corner_linear.push((fi, k));
            corner_idx_map.insert((fi, k), cid);
            let u = f[k];
            let v = f[(k + 1) % f.len()];
            ensure!(
                he_owner.insert((u, v), (fi, k)).is_none(),
                "error[BA306]: bevelEdges requires consistently oriented manifold faces"
            );
        }
    }

    // Union-find corners around each vertex across UNSELECTED manifold edges
    let nc = corner_linear.len();
    let mut parent: Vec<usize> = (0..nc).collect();
    let find = |parent: &mut [usize], mut x: usize| -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    };
    let union = |parent: &mut [usize], a: usize, b: usize| {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra != rb {
            parent[ra] = rb;
        }
    };

    for (&(u, v), &(fi0, k0)) in &he_owner {
        if u > v || sel_edges.contains(&edge_key(u, v)) {
            continue;
        }
        if let Some(&(fi1, k1)) = he_owner.get(&(v, u)) {
            let n0 = mesh.faces[fi0].len();
            let n1 = mesh.faces[fi1].len();
            // Corner at u: (fi0, k0) and (fi1, (k1 + 1) % n1)
            let cu0 = corner_idx_map[&(fi0, k0)];
            let cu1 = corner_idx_map[&(fi1, (k1 + 1) % n1)];
            union(&mut parent, cu0, cu1);
            // Corner at v: (fi0, (k0 + 1) % n0) and (fi1, k1)
            let cv0 = corner_idx_map[&(fi0, (k0 + 1) % n0)];
            let cv1 = corner_idx_map[&(fi1, k1)];
            union(&mut parent, cv0, cv1);
        }
    }
    for c in 0..nc {
        let r = find(&mut parent, c);
        parent[c] = r;
    }

    // Count incident selected edges per vertex
    let mut vert_sel_deg = vec![0usize; nv];
    for &(u, v) in &sel_edges {
        vert_sel_deg[u as usize] += 1;
        vert_sel_deg[v as usize] += 1;
    }

    // Special handling for open-chain endpoint vertices (vert_sel_deg[v] == 1):
    // When only 1 selected edge meets at v, all corners around v merged into 1 fan.
    // Instead, split the two corners immediately flanking the selected edge so the bevel doesn't collapse!
    for &(u, v) in &sel_edges {
        let Some(&(fi_l, k_l)) = he_owner.get(&(u, v)) else { continue };
        let Some(&(fi_r, k_r)) = he_owner.get(&(v, u)) else { continue };
        let nl = mesh.faces[fi_l].len();
        let nr = mesh.faces[fi_r].len();
        // At endpoint u (where fi_l has u at k_l, fi_r has u at (k_r+1)%nr):
        if vert_sel_deg[u as usize] == 1 {
            let c_l = corner_idx_map[&(fi_l, k_l)];
            let c_r = corner_idx_map[&(fi_r, (k_r + 1) % nr)];
            parent[c_l] = c_l;
            parent[c_r] = c_r;
        }
        // At endpoint v (where fi_l has v at (k_l+1)%nl, fi_r has v at k_r):
        if vert_sel_deg[v as usize] == 1 {
            let c_l = corner_idx_map[&(fi_l, (k_l + 1) % nl)];
            let c_r = corner_idx_map[&(fi_r, k_r)];
            parent[c_l] = c_l;
            parent[c_r] = c_r;
        }
    }

    // Compute new position for each corner-fan root!
    // Group all corners belonging to each root
    let mut fan_corners: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
    for (cid, &(fi, k)) in corner_linear.iter().enumerate() {
        fan_corners.entry(parent[cid]).or_default().push((fi, k));
    }

    let mut new_positions: Vec<[f32; 3]> = Vec::with_capacity(fan_corners.len() + sel_edges.len() * segs * 2);
    let mut fan_vert_id: BTreeMap<usize, u32> = BTreeMap::new();

    for (&root_cid, corners) in &fan_corners {
        let (fi0, k0) = corners[0];
        let v = mesh.faces[fi0][k0];
        let pv = Vec3::from_array(mesh.positions[v as usize]).as_dvec3();
        if vert_sel_deg[v as usize] == 0 {
            let id = new_positions.len() as u32;
            new_positions.push(pv.as_vec3().to_array());
            fan_vert_id.insert(root_cid, id);
            continue;
        }
        // Find all selected boundary edges bounding this fan at vertex v, and inward tangent directions
        let mut mat = DMat3::ZERO;
        let mut rhs = DVec3::ZERO;
        let mut inward_sum = DVec3::ZERO;
        let mut inward_cnt = 0usize;
        for &(fi, k) in corners {
            let f = &mesh.faces[fi];
            let fn_len = f.len();
            let vp = f[(k + fn_len - 1) % fn_len];
            let vn = f[(k + 1) % fn_len];
            let fnorm = f_normals[fi];
            // Keep vertex on this face's plane: fnorm . delta = 0
            mat += DMat3::from_cols(fnorm * fnorm.x, fnorm * fnorm.y, fnorm * fnorm.z);

            if sel_edges.contains(&edge_key(vp, v)) {
                let ep = (pv - Vec3::from_array(mesh.positions[vp as usize]).as_dvec3()).normalize_or_zero();
                // Inward normal to edge (vp -> v) inside face fi
                let t_in = fnorm.cross(ep).normalize_or_zero();
                mat += DMat3::from_cols(t_in * t_in.x, t_in * t_in.y, t_in * t_in.z);
                rhs += t_in * w;
                inward_sum += t_in;
                inward_cnt += 1;
            }
            if sel_edges.contains(&edge_key(v, vn)) {
                let en = (Vec3::from_array(mesh.positions[vn as usize]).as_dvec3() - pv).normalize_or_zero();
                // Inward normal to edge (v -> vn) inside face fi
                let t_in = fnorm.cross(en).normalize_or_zero();
                mat += DMat3::from_cols(t_in * t_in.x, t_in * t_in.y, t_in * t_in.z);
                rhs += t_in * w;
                inward_sum += t_in;
                inward_cnt += 1;
            }
        }
        let delta = if inward_cnt > 0 {
            let solved = (mat + DMat3::IDENTITY * 1e-6).inverse() * rhs;
            let max_d = w * 2.2;
            if solved.is_finite() && solved.length() <= max_d {
                solved
            } else {
                inward_sum.normalize_or_zero() * w
            }
        } else {
            DVec3::ZERO
        };
        let id = new_positions.len() as u32;
        new_positions.push((pv + delta).as_vec3().to_array());
        fan_vert_id.insert(root_cid, id);
    }

    // Build inset original faces (for an open-end vertex with deg==1, insert both split vertices into the end-cap face!)
    let mut out_faces: Vec<Vec<u32>> = Vec::with_capacity(nf + sel_edges.len() * segs + active_verts.len());
    for (fi, f) in mesh.faces.iter().enumerate() {
        let m = f.len();
        let mut poly = Vec::with_capacity(m + 2);
        for k in 0..m {
            let v = f[k];
            let cid = corner_idx_map[&(fi, k)];
            let vid = fan_vert_id[&parent[cid]];
            // If vertex v has vert_sel_deg == 1 and neither incident edge of fi at k is selected,
            // fi is the side face wrapping around the open bevel endpoint! Replace corner v with [v_right, ..., v_left] via cap()!
            let vp = f[(k + m - 1) % m];
            let vn = f[(k + 1) % m];
            if vert_sel_deg[v as usize] == 1
                && !sel_edges.contains(&edge_key(vp, v))
                && !sel_edges.contains(&edge_key(v, vn))
            {
                // Walk across the two unselected edges at v to find the two split fan vertices!
                // Incoming he (vp, v) in fi pairs with (v, vp) in neighbor right; outgoing (v, vn) pairs with (vn, v) in neighbor left.
                if let (Some(&(fr, kr)), Some(&(fl, kl))) = (he_owner.get(&(v, vp)), he_owner.get(&(vn, v))) {
                    let nl = mesh.faces[fl].len();
                    let vr_id = fan_vert_id[&parent[corner_idx_map[&(fr, kr)]]];
                    let vl_id = fan_vert_id[&parent[corner_idx_map[&(fl, (kl + 1) % nl)]]];
                    if vr_id != vl_id {
                        poly.push(vr_id);
                        poly.push(vl_id);
                        continue;
                    }
                }
            }
            if poly.last() != Some(&vid) {
                poly.push(vid);
            }
        }
        if poly.len() >= 2 && poly.first() == poly.last() {
            poly.pop();
        }
        if poly.len() >= 3 {
            out_faces.push(poly);
        }
    }

    // Shared arc vertices at endpoints so k=2 rims have seamless multi-segment fillets!
    let mut arc_cache: BTreeMap<(u32, u32, usize), u32> = BTreeMap::new();
    for &(u_raw, v_raw) in &sel_edges {
        // Find canonical directed half-edge (u -> v)
        let (u, v) = if he_owner.contains_key(&(u_raw, v_raw)) {
            (u_raw, v_raw)
        } else {
            (v_raw, u_raw)
        };
        let Some(&(fi_l, k_l)) = he_owner.get(&(u, v)) else { continue };
        let Some(&(fi_r, k_r)) = he_owner.get(&(v, u)) else { continue };
        let nl = mesh.faces[fi_l].len();
        let nr = mesh.faces[fi_r].len();

        let u_l = fan_vert_id[&parent[corner_idx_map[&(fi_l, k_l)]]];
        let v_l = fan_vert_id[&parent[corner_idx_map[&(fi_l, (k_l + 1) % nl)]]];
        let v_r = fan_vert_id[&parent[corner_idx_map[&(fi_r, k_r)]]];
        let u_r = fan_vert_id[&parent[corner_idx_map[&(fi_r, (k_r + 1) % nr)]]];

        let n_avg = (f_normals[fi_l] + f_normals[fi_r]).normalize_or_zero();
        let pu_orig = Vec3::from_array(mesh.positions[u as usize]).as_dvec3();
        let pv_orig = Vec3::from_array(mesh.positions[v as usize]).as_dvec3();
        let e_dir = (pv_orig - pu_orig).normalize_or_zero();
        let sign = if f_normals[fi_l].cross(f_normals[fi_r]).dot(e_dir) >= 0.0 { 1.0 } else { -1.0 };

        let mut make_arc = |a_id: u32, b_id: u32, orig_p: DVec3, step: usize| -> u32 {
            if step == 0 || a_id == b_id {
                return a_id;
            }
            if step == segs {
                return b_id;
            }
            let key = if a_id < b_id {
                (a_id, b_id, step)
            } else {
                (b_id, a_id, segs - step)
            };
            *arc_cache.entry(key).or_insert_with(|| {
                let pa = Vec3::from_array(new_positions[a_id as usize]).as_dvec3();
                let pb = Vec3::from_array(new_positions[b_id as usize]).as_dvec3();
                let t = step as f64 / segs as f64;
                let lin = pa.lerp(pb, t);
                let mid = (pa + pb) * 0.5;
                // Quarter-circle bulge toward original corner along outward/inward bisector
                let bulge_vec = if sign > 0.0 {
                    (orig_p - mid).dot(n_avg).max(0.0) * n_avg
                } else {
                    (orig_p - mid).dot(n_avg).min(0.0) * n_avg
                };
                let profile = (std::f64::consts::PI * t).sin() * 0.41421356;
                let q = lin + bulge_vec * profile;
                let id = new_positions.len() as u32;
                new_positions.push(q.as_vec3().to_array());
                id
            })
        };

        // In fi_l, original edge was (u -> v), replaced by (u_l -> v_l), so bevel strip needs
        // opposite half-edge (v_l -> u_l) on the left and (u_r -> v_r) on the right!
        // Quad strip: [v_row[s], u_row[s], u_row[s+1], v_row[s+1]]
        let mut prev_u = u_l;
        let mut prev_v = v_l;
        for s in 1..=segs {
            let cur_u = make_arc(u_l, u_r, pu_orig, s);
            let cur_v = make_arc(v_l, v_r, pv_orig, s);
            let mut quad = Vec::with_capacity(4);
            for id in [prev_v, prev_u, cur_u, cur_v] {
                if quad.last() != Some(&id) {
                    quad.push(id);
                }
            }
            if quad.len() >= 2 && quad.first() == quad.last() {
                quad.pop();
            }
            if quad.len() >= 3 {
                out_faces.push(quad);
            }
            prev_u = cur_u;
            prev_v = cur_v;
        }
    }

    // Close any remaining corner loops (e.g. vertices where >= 3 selected edges meet, or segs > 1 open ends)
    close_corner_holes(&mut out_faces)?;

    mesh.positions = new_positions;
    mesh.faces = out_faces;
    mesh.creases.clear();
    mesh.compact();
    Ok(())
}

fn close_corner_holes(faces: &mut Vec<Vec<u32>>) -> Result<()> {
    let mut unmatched: BTreeSet<(u32, u32)> = BTreeSet::new();
    for f in faces.iter() {
        for k in 0..f.len() {
            let a = f[k];
            let b = f[(k + 1) % f.len()];
            if a == b {
                continue;
            }
            if !unmatched.remove(&(b, a)) {
                unmatched.insert((a, b));
            }
        }
    }
    if unmatched.is_empty() {
        return Ok(());
    }
    // Each unmatched half-edge (a -> b) requires a cap half-edge (b -> a)!
    let mut next_map: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for (a, b) in unmatched {
        next_map.entry(b).or_default().push(a);
    }
    while let Some((&start, _)) = next_map.iter().find(|(_, v)| !v.is_empty()) {
        let mut loop_verts = Vec::new();
        let mut cur = start;
        let mut steps = 0usize;
        loop {
            steps += 1;
            if steps > 4096 {
                break;
            }
            loop_verts.push(cur);
            let Some(list) = next_map.get_mut(&cur) else { break };
            let Some(nxt) = list.pop() else { break };
            if list.is_empty() {
                next_map.remove(&cur);
            }
            if nxt == start {
                break;
            }
            cur = nxt;
        }
        if loop_verts.len() >= 3 {
            faces.push(loop_verts);
        }
    }
    Ok(())
}

// --- 6. Watertight MirrorX & Symmetrize ---

pub(crate) fn mirror_axis(mesh: &mut PolyMesh, ax: usize, opts: &Value) -> Result<()> {
    ensure!(ax < 3, "error[BA302]: invalid mirror axis");
    let about = opts
        .get("about")
        .filter(|v| !v.is_null())
        .map(|v| num(v, "about"))
        .transpose()?
        .unwrap_or(0.0) as f64;
    let clip = flag(opts.get("clip").unwrap_or(&Value::Null), true, "clip")?;
    let merge_tol = match opts.get("merge") {
        None | Some(Value::Null) | Some(Value::Bool(true)) => 1e-4,
        Some(Value::Bool(false)) => 0.0,
        Some(v) => {
            let t = num(v, "merge")? as f64;
            ensure!(t >= 0.0, "error[BA302]: mirror merge threshold must be non-negative");
            t
        }
    };

    let (lo, hi) = mesh.bbox();
    let from_plus = match opts.get("from").or_else(|| opts.get("side")).and_then(Value::as_str) {
        Some("-" | "neg" | "negative" | "left") => false,
        Some("+" | "pos" | "positive" | "right") => true,
        None => {
            // Auto-detect if geometry lies strictly on negative side; otherwise mirror + -> -
            !((hi[ax] as f64) <= about + merge_tol && (lo[ax] as f64) < about - merge_tol)
        }
        Some(other) => return Err(diag::unknown("BA302", "mirror side", other, &["+", "-"], |h| format!("\"{h}\""))),
    };

    let mut n = DVec3::ZERO;
    n[ax] = if from_plus { 1.0 } else { -1.0 };
    let d = about * n[ax];

    // Check if disjoint from plane
    let min_signed = mesh
        .positions
        .iter()
        .map(|&p| Vec3::from_array(p).as_dvec3().dot(n) - d)
        .fold(f64::INFINITY, f64::min);

    if min_signed > merge_tol || !clip {
        // Disjoint (or unclipped): keep original + reflected copy
        let base_v = mesh.positions.len() as u32;
        for i in 0..mesh.positions.len() {
            let mut p = mesh.positions[i];
            p[ax] = (2.0 * about - p[ax] as f64) as f32;
            mesh.positions.push(p);
        }
        let orig_f = mesh.faces.len();
        for fi in 0..orig_f {
            let mut rf: Vec<u32> = mesh.faces[fi].iter().rev().map(|&v| v + base_v).collect();
            mesh.faces.push(std::mem::take(&mut rf));
        }
        let old_creases: Vec<((u32, u32), f32)> = mesh.creases.iter().map(|(&k, &w)| (k, w)).collect();
        for ((u, v), w) in old_creases {
            mesh.creases.insert(edge_key(u + base_v, v + base_v), w);
        }
        return Ok(());
    }

    // Clipped & welded centerline mirror:
    // 1. Slice polygons cleanly at symmetry plane, snapping vertices within merge_tol onto plane
    slice_by_plane(mesh, n, d, merge_tol.max(1e-6));

    // 2. Keep only faces strictly on the active side (centroid signed distance > 1e-7),
    //    automatically dropping any internal partition face lying flat on the symmetry plane!
    let mut kept_faces = Vec::new();
    for f in std::mem::take(&mut mesh.faces) {
        if f.len() < 3 {
            continue;
        }
        let all_ge = f.iter().all(|&v| {
            let s = Vec3::from_array(mesh.positions[v as usize]).as_dvec3().dot(n) - d;
            s >= -1e-6
        });
        let any_strict = f.iter().any(|&v| {
            let s = Vec3::from_array(mesh.positions[v as usize]).as_dvec3().dot(n) - d;
            s > 1e-6
        });
        if all_ge && any_strict {
            kept_faces.push(f);
        }
    }
    ensure!(
        !kept_faces.is_empty(),
        "error[BA303]: mirrorX left no geometry on active side"
    );
    mesh.faces = kept_faces;
    mesh.compact();

    // 3. Reflect across plane, sharing exact vertex IDs for centerline vertices!
    let orig_nv = mesh.positions.len();
    let mut mirror_v = vec![0u32; orig_nv];
    for (vi, mv_slot) in mirror_v.iter_mut().enumerate().take(orig_nv) {
        let p = mesh.positions[vi];
        if (p[ax] as f64 - about).abs() <= 1e-6 {
            mesh.positions[vi][ax] = about as f32;
            *mv_slot = vi as u32;
        } else {
            let mut mp = p;
            mp[ax] = (2.0 * about - p[ax] as f64) as f32;
            let id = mesh.positions.len() as u32;
            mesh.positions.push(mp);
            *mv_slot = id;
        }
    }

    let orig_nf = mesh.faces.len();
    for fi in 0..orig_nf {
        let rf: Vec<u32> = mesh.faces[fi]
            .iter()
            .rev()
            .map(|&v| mirror_v[v as usize])
            .collect();
        mesh.faces.push(rf);
    }

    let old_creases: Vec<((u32, u32), f32)> = mesh.creases.iter().map(|(&k, &w)| (k, w)).collect();
    for ((u, v), w) in old_creases {
        let mu = mirror_v[u as usize];
        let mv = mirror_v[v as usize];
        if mu != mv {
            mesh.creases.insert(edge_key(mu, mv), w);
        }
    }

    mesh.last_inner.clear();
    mesh.last_sides.clear();
    Ok(())
}

// --- 7. Semi-Sharp OpenSubdiv / DeRose Catmull-Clark Subdivision ---

const INF_SHARP: f64 = 1e6;

pub(crate) fn subdiv_catmull_clark(mesh: &PolyMesh, levels: u32) -> Result<PolyMesh> {
    ensure!(levels <= 8, "error[BA302]: subdiv levels must be in 0..=8");
    if levels == 0 || mesh.faces.is_empty() {
        return Ok(mesh.clone());
    }

    let mut cur_pos: Vec<DVec3> = mesh
        .positions
        .iter()
        .map(|&p| Vec3::from_array(p).as_dvec3())
        .collect();
    let mut cur_faces: Vec<Vec<u32>> = mesh.faces.clone();
    // Scale 0..1 weight into OpenSubdiv multi-level sharpness:
    // weight >= 1.0 => infinite sharpness across all levels;
    // 0 < weight < 1 => weight * levels (decays by 1.0 per level, yielding exact semi-sharp fillets!)
    let mut cur_sharp: BTreeMap<(u32, u32), f64> = mesh
        .creases
        .iter()
        .filter_map(|(&ek, &w)| {
            if w <= 1e-6 {
                None
            } else if w >= 1.0 - 1e-5 {
                Some((ek, INF_SHARP))
            } else {
                Some((ek, (w as f64) * (levels as f64)))
            }
        })
        .collect();

    for _lvl in 0..levels {
        let nv = cur_pos.len();
        let nf = cur_faces.len();

        // Pre-check next size overflow
        let next_faces_cnt = cur_faces
            .iter()
            .try_fold(0usize, |acc, f| acc.checked_add(f.len()))
            .context("error[BA302]: subdiv face count overflow")?;
        check_size(
            nv.checked_add(nf)
                .and_then(|x| x.checked_add(next_faces_cnt))
                .context("error[BA302]: subdiv vertex count overflow")?,
            next_faces_cnt.checked_mul(2).context("error[BA302]: subdiv triangle count overflow")?,
        )?;

        // 1. Face centroids
        let mut face_pts = Vec::with_capacity(nf);
        for f in &cur_faces {
            let sum: DVec3 = f.iter().map(|&v| cur_pos[v as usize]).sum();
            face_pts.push(sum / (f.len() as f64));
        }

        // 2. Edge table & incidence
        // EdgeInfo: (u, v, incident_faces, consistent_manifold, sharpness)
        let mut edge_map: BTreeMap<(u32, u32), usize> = BTreeMap::new();
        struct ERec {
            u: u32,
            v: u32,
            faces: Vec<usize>,
            dirs: Vec<bool>,
            sharp: f64,
        }
        let mut edges: Vec<ERec> = Vec::new();
        let mut vert_edges: Vec<Vec<usize>> = vec![Vec::new(); nv];
        let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); nv];

        for (fi, f) in cur_faces.iter().enumerate() {
            for k in 0..f.len() {
                let a = f[k];
                let b = f[(k + 1) % f.len()];
                vert_faces[a as usize].push(fi);
                let ek = edge_key(a, b);
                let ei = *edge_map.entry(ek).or_insert_with(|| {
                    let id = edges.len();
                    let s = cur_sharp.get(&ek).copied().unwrap_or(0.0);
                    edges.push(ERec {
                        u: ek.0,
                        v: ek.1,
                        faces: Vec::with_capacity(2),
                        dirs: Vec::with_capacity(2),
                        sharp: s,
                    });
                    vert_edges[ek.0 as usize].push(id);
                    vert_edges[ek.1 as usize].push(id);
                    id
                });
                edges[ei].faces.push(fi);
                edges[ei].dirs.push(a < b);
            }
        }

        let ne = edges.len();
        let is_manifold_2 = |e: &ERec| e.faces.len() == 2 && e.dirs[0] != e.dirs[1];

        // 3. Edge points
        let mut edge_pts = Vec::with_capacity(ne);
        for e in &edges {
            let mid = (cur_pos[e.u as usize] + cur_pos[e.v as usize]) * 0.5;
            if !is_manifold_2(e) {
                edge_pts.push(mid);
            } else {
                let smooth_ep = (cur_pos[e.u as usize]
                    + cur_pos[e.v as usize]
                    + face_pts[e.faces[0]]
                    + face_pts[e.faces[1]])
                    * 0.25;
                let alpha = e.sharp.clamp(0.0, 1.0);
                edge_pts.push(smooth_ep.lerp(mid, alpha));
            }
        }

        // 4. Vertex points (DeRose / OpenSubdiv semi-sharp crease + corner + dart + smooth rules)
        let mut next_pos = Vec::with_capacity(nv + ne + nf);
        for vi in 0..nv {
            let pv = cur_pos[vi];
            let inc_e = &vert_edges[vi];
            let inc_f = &vert_faces[vi];
            if inc_e.is_empty() || inc_f.is_empty() {
                next_pos.push(pv);
                continue;
            }

            // Boundary / non-manifold edges act as infinitely sharp
            let mut boundary_nbrs = Vec::new();
            let mut sharp_nbrs: Vec<(u32, f64)> = Vec::new();
            for &ei in inc_e {
                let e = &edges[ei];
                let nbr = if e.u == vi as u32 { e.v } else { e.u };
                if !is_manifold_2(e) {
                    boundary_nbrs.push(nbr);
                    sharp_nbrs.push((nbr, INF_SHARP));
                } else if e.sharp > 0.0 {
                    sharp_nbrs.push((nbr, e.sharp));
                }
            }

            if !boundary_nbrs.is_empty() {
                if boundary_nbrs.len() == 2 && sharp_nbrs.len() == 2 {
                    let p0 = cur_pos[boundary_nbrs[0] as usize];
                    let p1 = cur_pos[boundary_nbrs[1] as usize];
                    next_pos.push(pv * 0.75 + (p0 + p1) * 0.125);
                } else {
                    next_pos.push(pv);
                }
                continue;
            }

            // Smooth Catmull-Clark stencil: ((n - 3) P + F_avg + 2 R_avg) / n
            let n = inc_e.len() as f64;
            let f_avg = inc_f.iter().map(|&fi| face_pts[fi]).sum::<DVec3>() / (inc_f.len() as f64);
            let r_avg = inc_e
                .iter()
                .map(|&ei| (cur_pos[edges[ei].u as usize] + cur_pos[edges[ei].v as usize]) * 0.5)
                .sum::<DVec3>()
                / n;
            let v_smooth = (pv * (n - 3.0) + f_avg + r_avg * 2.0) / n;

            match sharp_nbrs.len() {
                0 | 1 => {
                    // 0 = smooth, 1 = DeRose dart (smooth vertex rule!)
                    next_pos.push(v_smooth);
                }
                2 => {
                    let (u0, s0) = sharp_nbrs[0];
                    let (u1, s1) = sharp_nbrs[1];
                    let v_crease = pv * 0.75 + (cur_pos[u0 as usize] + cur_pos[u1 as usize]) * 0.125;
                    let avg_s = if s0 >= INF_SHARP * 0.5 && s1 >= INF_SHARP * 0.5 {
                        1.0
                    } else {
                        ((s0.min(1.0) + s1.min(1.0)) * 0.5).clamp(0.0, 1.0)
                    };
                    next_pos.push(v_smooth.lerp(v_crease, avg_s));
                }
                _ => {
                    let avg_s = sharp_nbrs.iter().map(|&(_, s)| s.min(1.0)).sum::<f64>()
                        / (sharp_nbrs.len() as f64);
                    next_pos.push(v_smooth.lerp(pv, avg_s.clamp(0.0, 1.0)));
                }
            }
        }

        let edge_base = next_pos.len() as u32;
        next_pos.extend_from_slice(&edge_pts);
        let face_base = next_pos.len() as u32;
        next_pos.extend_from_slice(&face_pts);

        // 5. Child edge sharpnesses & new quad faces
        let mut next_sharp = BTreeMap::new();
        for (ei, e) in edges.iter().enumerate() {
            if e.sharp > 1.0 {
                let child_s = if e.sharp >= INF_SHARP * 0.5 {
                    INF_SHARP
                } else {
                    (e.sharp - 1.0).max(0.0)
                };
                if child_s > 0.0 {
                    let ep_id = edge_base + ei as u32;
                    next_sharp.insert(edge_key(e.u, ep_id), child_s);
                    next_sharp.insert(edge_key(ep_id, e.v), child_s);
                }
            }
        }

        let mut next_faces = Vec::with_capacity(next_faces_cnt);
        for (fi, f) in cur_faces.iter().enumerate() {
            let m = f.len();
            let fp_id = face_base + fi as u32;
            for k in 0..m {
                let v_prev = f[(k + m - 1) % m];
                let v_cur = f[k];
                let v_next = f[(k + 1) % m];
                let ep_prev = edge_base + edge_map[&edge_key(v_prev, v_cur)] as u32;
                let ep_next = edge_base + edge_map[&edge_key(v_cur, v_next)] as u32;
                next_faces.push(vec![v_cur, ep_next, fp_id, ep_prev]);
            }
        }

        cur_pos = next_pos;
        cur_faces = next_faces;
        cur_sharp = next_sharp;
    }

    let out_creases = cur_sharp
        .into_iter()
        .filter_map(|(ek, s)| {
            if s <= 1e-6 {
                None
            } else if s >= INF_SHARP * 0.5 {
                Some((ek, 1.0))
            } else {
                Some((ek, (s / levels as f64).clamp(0.0, 1.0) as f32))
            }
        })
        .collect();

    Ok(PolyMesh {
        positions: cur_pos.into_iter().map(|p| p.as_vec3().to_array()).collect(),
        faces: cur_faces,
        creases: out_creases,
        last_inner: Vec::new(),
        last_sides: Vec::new(),
    })
}

#[allow(dead_code)]
pub(crate) fn ensure_oriented(g: &mut Geometry) {
    orient(g);
}