//! Native Blender 5.3 Curves and Hair Grooming Geometry Nodes.
//!
//! Stores curves in Blender's `CurvesGeometry` layout (flat control-point
//! arrays + `curve_offsets`, per-curve type/cyclic/resolution/normal_mode,
//! per-point radius/tilt/handles/custom_normal, and generic point/curve
//! attributes), and lowers cleanly to Baku's hair/strand render-proxy mesh.

use super::gn_volume::build_edges_from_faces;
use super::mesh_nodes::{Attr, Data, Domain, Geo, Kind, Storage};
use anyhow::{Result, bail, ensure};
use ba_blend::{Blend, mesh::Mesh as BlendMesh};
use glam::{Mat3, Mat4, Quat, Vec3};
use rayon::prelude::*;
use std::collections::HashMap;
use std::f32::consts::TAU;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub(super) enum CurveType {
    CatmullRom = 0,
    #[default]
    Poly = 1,
    Bezier = 2,
    Nurbs = 3,
}

impl CurveType {
    pub(super) fn from_i64(v: i64) -> Self {
        match v {
            0 => Self::CatmullRom,
            1 => Self::Poly,
            2 => Self::Bezier,
            3 => Self::Nurbs,
            _ => Self::Poly,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub(super) enum NormalMode {
    #[default]
    MinimumTwist = 0,
    ZUp = 1,
    Free = 2,
}

impl NormalMode {
    pub(super) fn from_i32(v: i32) -> Self {
        match v {
            1 => Self::ZUp,
            2 => Self::Free,
            _ => Self::MinimumTwist,
        }
    }
}

/// Native `CurvesGeometry` component inside `Geo`.
#[derive(Clone, Default, Debug, PartialEq)]
pub(super) struct CurvesGeo {
    pub positions: Vec<[f32; 3]>,
    /// Length is `curve_count + 1` (or empty when `curve_count == 0`).
    pub curve_offsets: Vec<usize>,
    pub curve_types: Vec<CurveType>,
    pub cyclic: Vec<bool>,
    pub resolution: Vec<i32>,
    pub radii: Vec<f32>,
    pub tilts: Vec<f32>,
    /// Optional Bezier handles (same len as `positions` when non-empty).
    pub handle_left: Vec<[f32; 3]>,
    pub handle_right: Vec<[f32; 3]>,
    pub normal_modes: Vec<NormalMode>,
    /// Optional per-point custom normal (used when `NormalMode::Free`).
    pub custom_normals: Vec<[f32; 3]>,
    /// Optional per-curve root UV coordinate on `surface_object`.
    pub surface_uv_coords: Vec<[f32; 2]>,
    pub surface_object: u64,
    pub surface_uv_map: String,
    /// Generic attributes on `Domain::Point` and `Domain::Curve`.
    pub attrs: Vec<Attr>,
}

/// Evaluated polyline representation of a single spline.
#[derive(Clone, Debug)]
pub(super) struct EvalSpline {
    pub positions: Vec<Vec3>,
    pub radii: Vec<f32>,
    pub tilts: Vec<f32>,
    pub custom_normals: Vec<Vec3>,
    pub tangents: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    /// Cumulative arc length at each evaluated point (plus closing segment if cyclic).
    pub lengths: Vec<f32>,
    pub total_length: f32,
    pub cyclic: bool,
    /// For each evaluated point, `(src_a, src_b, t)` in control-point indices for attribute interpolation.
    pub src_map: Vec<(usize, usize, f32)>,
}

impl CurvesGeo {
    pub(super) fn curve_count(&self) -> usize {
        self.curve_offsets.len().saturating_sub(1)
    }

    pub(super) fn point_count(&self) -> usize {
        self.positions.len()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.curve_count() == 0 || self.positions.is_empty()
    }

    pub(super) fn range(&self, c: usize) -> std::ops::Range<usize> {
        self.curve_offsets[c]..self.curve_offsets[c + 1]
    }

    pub(super) fn check(&self) -> Result<()> {
        let nc = self.curve_count();
        let np = self.positions.len();
        if nc == 0 {
            ensure!(np == 0, "curve points without curve offsets");
            return Ok(());
        }
        ensure!(
            self.curve_offsets[0] == 0
                && *self.curve_offsets.last().unwrap_or(&0) == np
                && self.curve_offsets.windows(2).all(|w| w[0] <= w[1]),
            "invalid curve offsets"
        );
        ensure!(
            self.curve_types.len() == nc
                && self.cyclic.len() == nc
                && self.resolution.len() == nc
                && self.normal_modes.len() == nc,
            "invalid per-curve array lengths"
        );
        ensure!(
            self.radii.len() == np
                && self.tilts.len() == np
                && (self.handle_left.is_empty() || self.handle_left.len() == np)
                && (self.handle_right.is_empty() || self.handle_right.len() == np)
                && (self.custom_normals.is_empty() || self.custom_normals.len() == np)
                && (self.surface_uv_coords.is_empty() || self.surface_uv_coords.len() == nc),
            "invalid per-point curve array lengths"
        );
        for a in &self.attrs {
            let expected = match a.domain {
                Domain::Point => np,
                Domain::Curve => nc,
                _ => bail!("invalid curve attribute domain"),
            };
            ensure!(a.data.len() == expected, "invalid curve attribute length");
        }
        Ok(())
    }

    pub(super) fn attr(&self, name: &str) -> Option<&Attr> {
        self.attrs.iter().find(|a| a.name == name)
    }

    pub(super) fn set_attr(&mut self, name: &str, domain: Domain, data: Data, storage: Storage) {
        if let Some(a) = self.attrs.iter_mut().find(|a| a.name == name) {
            a.domain = domain;
            a.data = data;
            a.storage = storage;
        } else {
            self.attrs.push(Attr {
                name: name.to_owned(),
                domain,
                data,
                storage,
            });
        }
    }

    pub(super) fn ensure_handles(&mut self) {
        let np = self.positions.len();
        if self.handle_left.len() == np && self.handle_right.len() == np {
            return;
        }
        self.handle_left = self.positions.clone();
        self.handle_right = self.positions.clone();
        for c in 0..self.curve_count() {
            let r = self.range(c);
            let n = r.len();
            if n < 2 {
                continue;
            }
            let cyc = self.cyclic[c];
            for i in 0..n {
                let p = Vec3::from_array(self.positions[r.start + i]);
                let prev = if i > 0 {
                    Vec3::from_array(self.positions[r.start + i - 1])
                } else if cyc {
                    Vec3::from_array(self.positions[r.end - 1])
                } else {
                    p - (Vec3::from_array(self.positions[r.start + 1]) - p)
                };
                let next = if i + 1 < n {
                    Vec3::from_array(self.positions[r.start + i + 1])
                } else if cyc {
                    Vec3::from_array(self.positions[r.start])
                } else {
                    p + (p - Vec3::from_array(self.positions[r.end - 2]))
                };
                // Auto handle: tangent parallel to (next - prev), scaled by 1/3 chord.
                let dir = (next - prev).normalize_or_zero();
                let dl = (p - prev).length() / 3.0;
                let dr = (next - p).length() / 3.0;
                self.handle_left[r.start + i] = (p - dir * dl).to_array();
                self.handle_right[r.start + i] = (p + dir * dr).to_array();
            }
        }
    }

    pub(super) fn point_to_curve_map(&self) -> Vec<(usize, usize)> {
        let mut out = vec![(0, 0); self.positions.len()];
        for c in 0..self.curve_count() {
            let r = self.range(c);
            for (local, p) in r.enumerate() {
                out[p] = (c, local);
            }
        }
        out
    }

    pub(super) fn evaluate_all(&self) -> Vec<EvalSpline> {
        let nc = self.curve_count();
        if nc >= 64 {
            (0..nc).into_par_iter().map(|c| self.evaluate_spline(c)).collect()
        } else {
            (0..nc).map(|c| self.evaluate_spline(c)).collect()
        }
    }

    pub(super) fn evaluate_spline(&self, c: usize) -> EvalSpline {
        let r = self.range(c);
        let n = r.len();
        let cyc = self.cyclic[c] && n >= 3;
        let ty = self.curve_types[c];
        let res = self.resolution[c].max(1) as usize;
        let has_cn = self.custom_normals.len() == self.positions.len();
        let get_cn = |idx: usize| -> Vec3 {
            if has_cn {
                Vec3::from_array(self.custom_normals[idx])
            } else {
                Vec3::Z
            }
        };

        let mut positions = Vec::new();
        let mut radii = Vec::new();
        let mut tilts = Vec::new();
        let mut custom_normals = Vec::new();
        let mut src_map = Vec::new();

        if n == 0 {
            return EvalSpline {
                positions,
                radii,
                tilts,
                custom_normals,
                tangents: Vec::new(),
                normals: Vec::new(),
                lengths: Vec::new(),
                total_length: 0.0,
                cyclic: false,
                src_map,
            };
        }
        if n == 1 || ty == CurveType::Poly || res == 1 {
            for i in r {
                positions.push(Vec3::from_array(self.positions[i]));
                radii.push(self.radii[i]);
                tilts.push(self.tilts[i]);
                custom_normals.push(get_cn(i));
                src_map.push((i, i, 0.0));
            }
        } else {
            let segs = if cyc { n } else { n - 1 };
            match ty {
                CurveType::CatmullRom => {
                    let pt = |k: isize| -> Vec3 {
                        if cyc {
                            let idx = k.rem_euclid(n as isize) as usize;
                            Vec3::from_array(self.positions[r.start + idx])
                        } else if k < 0 {
                            let p0 = Vec3::from_array(self.positions[r.start]);
                            let p1 = Vec3::from_array(self.positions[r.start + 1]);
                            2.0 * p0 - p1
                        } else if k as usize >= n {
                            let pn = Vec3::from_array(self.positions[r.end - 1]);
                            let pm = Vec3::from_array(self.positions[r.end - 2]);
                            2.0 * pn - pm
                        } else {
                            Vec3::from_array(self.positions[r.start + k as usize])
                        }
                    };
                    for s in 0..segs {
                        let p0 = pt(s as isize - 1);
                        let p1 = pt(s as isize);
                        let p2 = pt(s as isize + 1);
                        let p3 = pt(s as isize + 2);
                        let ia = r.start + s;
                        let ib = r.start + (s + 1) % n;
                        for j in 0..res {
                            let t = j as f32 / res as f32;
                            let t2 = t * t;
                            let t3 = t2 * t;
                            let pos = 0.5
                                * ((2.0 * p1)
                                    + (-p0 + p2) * t
                                    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                                    + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
                            positions.push(pos);
                            radii.push(self.radii[ia] + (self.radii[ib] - self.radii[ia]) * t);
                            tilts.push(self.tilts[ia] + (self.tilts[ib] - self.tilts[ia]) * t);
                            custom_normals.push(get_cn(ia).lerp(get_cn(ib), t));
                            src_map.push((ia, ib, t));
                        }
                    }
                    if !cyc {
                        let last = r.end - 1;
                        positions.push(Vec3::from_array(self.positions[last]));
                        radii.push(self.radii[last]);
                        tilts.push(self.tilts[last]);
                        custom_normals.push(get_cn(last));
                        src_map.push((last, last, 0.0));
                    }
                }
                CurveType::Bezier => {
                    let has_h = self.handle_left.len() == self.positions.len()
                        && self.handle_right.len() == self.positions.len();
                    for s in 0..segs {
                        let ia = r.start + s;
                        let ib = r.start + (s + 1) % n;
                        let p0 = Vec3::from_array(self.positions[ia]);
                        let p3 = Vec3::from_array(self.positions[ib]);
                        let p1 = if has_h {
                            Vec3::from_array(self.handle_right[ia])
                        } else {
                            p0.lerp(p3, 1.0 / 3.0)
                        };
                        let p2 = if has_h {
                            Vec3::from_array(self.handle_left[ib])
                        } else {
                            p0.lerp(p3, 2.0 / 3.0)
                        };
                        for j in 0..res {
                            let t = j as f32 / res as f32;
                            let mt = 1.0 - t;
                            let pos = mt * mt * mt * p0
                                + 3.0 * mt * mt * t * p1
                                + 3.0 * mt * t * t * p2
                                + t * t * t * p3;
                            positions.push(pos);
                            radii.push(self.radii[ia] + (self.radii[ib] - self.radii[ia]) * t);
                            tilts.push(self.tilts[ia] + (self.tilts[ib] - self.tilts[ia]) * t);
                            custom_normals.push(get_cn(ia).lerp(get_cn(ib), t));
                            src_map.push((ia, ib, t));
                        }
                    }
                    if !cyc {
                        let last = r.end - 1;
                        positions.push(Vec3::from_array(self.positions[last]));
                        radii.push(self.radii[last]);
                        tilts.push(self.tilts[last]);
                        custom_normals.push(get_cn(last));
                        src_map.push((last, last, 0.0));
                    }
                }
                CurveType::Nurbs => {
                    // Clamped uniform B-spline of order min(4, n) (or periodic if cyclic).
                    let order = n.min(4);
                    let deg = order - 1;
                    let total_samples = if cyc { n * res } else { (n - 1) * res + 1 };
                    let mut knots = Vec::new();
                    if cyc {
                        let m = n + deg;
                        for k in 0..=(m + order) {
                            knots.push(k as f32);
                        }
                        let u0 = deg as f32;
                        let u1 = (n + deg) as f32;
                        for s in 0..total_samples {
                            let u = u0 + (u1 - u0) * (s as f32 / total_samples as f32);
                            let (pos, rad, tlt, cn, dom_i) =
                                eval_bspline_point(self, r.start, n, deg, &knots, u, true, &get_cn);
                            positions.push(pos);
                            radii.push(rad);
                            tilts.push(tlt);
                            custom_normals.push(cn);
                            src_map.push((r.start + dom_i, r.start + dom_i, 0.0));
                        }
                    } else {
                        knots.extend(std::iter::repeat_n(0.0, order));
                        let inner = n - order;
                        for k in 1..=inner {
                            knots.push(k as f32);
                        }
                        let max_k = (inner + 1) as f32;
                        knots.extend(std::iter::repeat_n(max_k, order));
                        for s in 0..total_samples {
                            let u = if total_samples == 1 {
                                0.0
                            } else {
                                max_k * (s as f32 / (total_samples - 1) as f32)
                            };
                            let (pos, rad, tlt, cn, dom_i) = eval_bspline_point(
                                self, r.start, n, deg, &knots, u, false, &get_cn,
                            );
                            positions.push(pos);
                            radii.push(rad);
                            tilts.push(tlt);
                            custom_normals.push(cn);
                            src_map.push((r.start + dom_i, r.start + dom_i, 0.0));
                        }
                    }
                }
                CurveType::Poly => unreachable!(),
            }
        }

        let (lengths, total_length) = compute_lengths(&positions, cyc);
        let tangents = compute_tangents(&positions, cyc);
        let normals = compute_normals(
            &tangents,
            &tilts,
            &custom_normals,
            self.normal_modes[c],
            cyc,
        );
        EvalSpline {
            positions,
            radii,
            tilts,
            custom_normals,
            tangents,
            normals,
            lengths,
            total_length,
            cyclic: cyc,
            src_map,
        }
    }

    /// Control-point-domain tangents (matching `GeometryNodeInputTangent`).
    pub(super) fn point_tangents(&self) -> Vec<[f32; 3]> {
        let mut out = vec![[0.0, 0.0, 1.0]; self.positions.len()];
        for c in 0..self.curve_count() {
            let r = self.range(c);
            let pts: Vec<Vec3> = r.clone().map(|i| Vec3::from_array(self.positions[i])).collect();
            let ts = compute_tangents(&pts, self.cyclic[c] && pts.len() >= 3);
            for (local, t) in ts.into_iter().enumerate() {
                out[r.start + local] = t.to_array();
            }
        }
        out
    }

    /// Control-point-domain normals (matching `GeometryNodeInputNormal` on curves).
    pub(super) fn point_normals(&self) -> Vec<[f32; 3]> {
        let mut out = vec![[0.0, 0.0, 1.0]; self.positions.len()];
        let has_cn = self.custom_normals.len() == self.positions.len();
        for c in 0..self.curve_count() {
            let r = self.range(c);
            let pts: Vec<Vec3> = r.clone().map(|i| Vec3::from_array(self.positions[i])).collect();
            let cyc = self.cyclic[c] && pts.len() >= 3;
            let ts = compute_tangents(&pts, cyc);
            let cns: Vec<Vec3> = if has_cn {
                r.clone().map(|i| Vec3::from_array(self.custom_normals[i])).collect()
            } else {
                vec![Vec3::Z; pts.len()]
            };
            let ns = compute_normals(&ts, &self.tilts[r.clone()], &cns, self.normal_modes[c], cyc);
            for (local, n) in ns.into_iter().enumerate() {
                out[r.start + local] = n.to_array();
            }
        }
        out
    }

    /// `SplineParameter` on the point domain: `(factor, length, index_in_spline)`.
    pub(super) fn spline_parameters(&self) -> (Vec<f32>, Vec<f32>, Vec<i32>) {
        let np = self.positions.len();
        let mut factors = vec![0.0f32; np];
        let mut lengths = vec![0.0f32; np];
        let mut indices = vec![0i32; np];
        for c in 0..self.curve_count() {
            let r = self.range(c);
            let n = r.len();
            if n == 0 {
                continue;
            }
            let cyc = self.cyclic[c] && n >= 3;
            let mut acc = 0.0f32;
            for i in 0..n {
                if i > 0 {
                    let a = Vec3::from_array(self.positions[r.start + i - 1]);
                    let b = Vec3::from_array(self.positions[r.start + i]);
                    acc += (b - a).length();
                }
                lengths[r.start + i] = acc;
                indices[r.start + i] = i as i32;
            }
            let total = if cyc {
                let a = Vec3::from_array(self.positions[r.end - 1]);
                let b = Vec3::from_array(self.positions[r.start]);
                acc + (b - a).length()
            } else {
                acc
            };
            if total > 1e-12 {
                let inv = 1.0 / total;
                for i in 0..n {
                    factors[r.start + i] = (lengths[r.start + i] * inv).clamp(0.0, 1.0);
                }
            } else if n > 1 {
                let denom = if cyc { n as f32 } else { (n - 1) as f32 };
                for i in 0..n {
                    factors[r.start + i] = i as f32 / denom;
                }
            }
        }
        (factors, lengths, indices)
    }

    /// `SplineLength` on the curve domain: `(length, point_count)`.
    pub(super) fn spline_lengths(&self) -> (Vec<f32>, Vec<i32>) {
        let evals = self.evaluate_all();
        let lengths = evals.iter().map(|e| e.total_length).collect();
        let counts = (0..self.curve_count())
            .map(|c| self.range(c).len() as i32)
            .collect();
        (lengths, counts)
    }

    /// `EndpointSelection` on the point domain.
    pub(super) fn endpoint_selection(&self, start_sizes: &[i32], end_sizes: &[i32]) -> Vec<bool> {
        let mut out = vec![false; self.positions.len()];
        for c in 0..self.curve_count() {
            let r = self.range(c);
            let n = r.len();
            for i in 0..n {
                let p = r.start + i;
                let s = start_sizes.get(p).copied().unwrap_or(1).max(0) as usize;
                let e = end_sizes.get(p).copied().unwrap_or(1).max(0) as usize;
                if i < s || i + e >= n {
                    out[p] = true;
                }
            }
        }
        out
    }

    pub(super) fn transform(&mut self, mat: Mat4) {
        let lin = Mat3::from_mat4(mat);
        let nmat = if lin.determinant().abs() > 1e-12 {
            lin.inverse().transpose()
        } else {
            lin
        };
        for p in &mut self.positions {
            *p = mat.transform_point3(Vec3::from_array(*p)).to_array();
        }
        for h in &mut self.handle_left {
            *h = mat.transform_point3(Vec3::from_array(*h)).to_array();
        }
        for h in &mut self.handle_right {
            *h = mat.transform_point3(Vec3::from_array(*h)).to_array();
        }
        for n in &mut self.custom_normals {
            *n = (nmat * Vec3::from_array(*n)).normalize_or_zero().to_array();
        }
    }

    pub(super) fn extract_curves(&self, keep: &[bool]) -> Self {
        let mut out = CurvesGeo {
            surface_object: self.surface_object,
            surface_uv_map: self.surface_uv_map.clone(),
            ..Default::default()
        };
        let has_h = self.handle_left.len() == self.positions.len()
            && self.handle_right.len() == self.positions.len();
        let has_cn = self.custom_normals.len() == self.positions.len();
        let has_uv = self.surface_uv_coords.len() == self.curve_count();
        let mut pt_idx = Vec::new();
        let mut cv_idx = Vec::new();
        out.curve_offsets.push(0);
        for (c, &k) in keep.iter().enumerate().take(self.curve_count()) {
            if !k {
                continue;
            }
            cv_idx.push(c);
            let r = self.range(c);
            for p in r {
                pt_idx.push(p);
                out.positions.push(self.positions[p]);
                out.radii.push(self.radii[p]);
                out.tilts.push(self.tilts[p]);
                if has_h {
                    out.handle_left.push(self.handle_left[p]);
                    out.handle_right.push(self.handle_right[p]);
                }
                if has_cn {
                    out.custom_normals.push(self.custom_normals[p]);
                }
            }
            out.curve_offsets.push(out.positions.len());
            out.curve_types.push(self.curve_types[c]);
            out.cyclic.push(self.cyclic[c]);
            out.resolution.push(self.resolution[c]);
            out.normal_modes.push(self.normal_modes[c]);
            if has_uv {
                out.surface_uv_coords.push(self.surface_uv_coords[c]);
            }
        }
        if cv_idx.is_empty() {
            out.curve_offsets.clear();
            return out;
        }
        for a in &self.attrs {
            let data = match a.domain {
                Domain::Point => a.data.gather(&pt_idx),
                Domain::Curve => a.data.gather(&cv_idx),
                _ => continue,
            };
            out.attrs.push(Attr {
                name: a.name.clone(),
                domain: a.domain,
                data,
                storage: Storage::Array,
            });
        }
        out
    }

    pub(super) fn join(parts: &[&CurvesGeo]) -> Self {
        let non_empty: Vec<&CurvesGeo> = parts.iter().copied().filter(|c| !c.is_empty()).collect();
        if non_empty.is_empty() {
            return CurvesGeo::default();
        }
        let any_h = non_empty.iter().any(|c| !c.handle_left.is_empty());
        let any_cn = non_empty.iter().any(|c| !c.custom_normals.is_empty());
        let any_uv = non_empty.iter().any(|c| !c.surface_uv_coords.is_empty());
        let mut out = CurvesGeo {
            surface_object: non_empty
                .iter()
                .map(|c| c.surface_object)
                .find(|&id| id != 0)
                .unwrap_or(0),
            surface_uv_map: non_empty
                .iter()
                .map(|c| c.surface_uv_map.as_str())
                .find(|s| !s.is_empty())
                .unwrap_or("")
                .to_owned(),
            ..Default::default()
        };
        out.curve_offsets.push(0);
        let mut attr_specs: Vec<(String, Domain, Kind)> = Vec::new();
        for c in &non_empty {
            for a in &c.attrs {
                if let Some(spec) = attr_specs.iter_mut().find(|s| s.0 == a.name) {
                    spec.2 = spec.2.max(a.data.kind());
                } else {
                    attr_specs.push((a.name.clone(), a.domain, a.data.kind()));
                }
            }
            let base = out.positions.len();
            out.positions.extend_from_slice(&c.positions);
            out.radii.extend_from_slice(&c.radii);
            out.tilts.extend_from_slice(&c.tilts);
            if any_h {
                if c.handle_left.len() == c.positions.len() {
                    out.handle_left.extend_from_slice(&c.handle_left);
                    out.handle_right.extend_from_slice(&c.handle_right);
                } else {
                    out.handle_left.extend_from_slice(&c.positions);
                    out.handle_right.extend_from_slice(&c.positions);
                }
            }
            if any_cn {
                if c.custom_normals.len() == c.positions.len() {
                    out.custom_normals.extend_from_slice(&c.custom_normals);
                } else {
                    out.custom_normals
                        .extend(std::iter::repeat_n([0.0, 0.0, 1.0], c.positions.len()));
                }
            }
            for &off in &c.curve_offsets[1..] {
                out.curve_offsets.push(base + off);
            }
            out.curve_types.extend_from_slice(&c.curve_types);
            out.cyclic.extend_from_slice(&c.cyclic);
            out.resolution.extend_from_slice(&c.resolution);
            out.normal_modes.extend_from_slice(&c.normal_modes);
            if any_uv {
                if c.surface_uv_coords.len() == c.curve_count() {
                    out.surface_uv_coords.extend_from_slice(&c.surface_uv_coords);
                } else {
                    out.surface_uv_coords
                        .extend(std::iter::repeat_n([0.0, 0.0], c.curve_count()));
                }
            }
        }
        for (name, domain, kind) in attr_specs {
            let mut col = Data::zeros(kind, 0);
            for c in &non_empty {
                let n = match domain {
                    Domain::Point => c.point_count(),
                    _ => c.curve_count(),
                };
                let chunk = match c.attr(&name) {
                    Some(a) if a.domain == domain => a.data.convert(kind),
                    _ => Data::zeros(kind, n),
                };
                col.extend_from(&chunk);
            }
            out.attrs.push(Attr {
                name,
                domain,
                data: col,
                storage: Storage::Array,
            });
        }
        out
    }

    /// Lower to a 6-sided uncapped tube `BlendMesh` matching `ba_blend::strands::render_proxy`
    /// so GN-generated curves/hair render directly in Baku's pipeline.
    pub(super) fn to_render_proxy_mesh(&self) -> BlendMesh {
        const SIDES: usize = 6;
        let evals = self.evaluate_all();
        let mut positions = Vec::new();
        let mut corner_verts = Vec::new();
        let mut face_offsets = vec![0i32];
        for sp in &evals {
            let n = sp.positions.len();
            if n < 2 {
                continue;
            }
            let base = positions.len() as i32;
            for i in 0..n {
                let p = sp.positions[i];
                let t = sp.tangents[i];
                let nrm = sp.normals[i];
                let bin = t.cross(nrm).normalize_or_zero();
                let rad = sp.radii[i].max(0.0);
                for s in 0..SIDES {
                    let ang = (s as f32 / SIDES as f32) * TAU;
                    let (sa, ca) = ang.sin_cos();
                    let v = p + (nrm * ca + bin * sa) * rad;
                    positions.push(v.to_array());
                }
            }
            let segs = if sp.cyclic { n } else { n - 1 };
            for i in 0..segs {
                let r0 = base + (i * SIDES) as i32;
                let r1 = base + (((i + 1) % n) * SIDES) as i32;
                for s in 0..SIDES {
                    let sn = (s + 1) % SIDES;
                    corner_verts.extend_from_slice(&[
                        r0 + s as i32,
                        r1 + s as i32,
                        r1 + sn as i32,
                        r0 + sn as i32,
                    ]);
                    face_offsets.push(corner_verts.len() as i32);
                }
            }
        }
        let (edges, corner_edges) = build_edges_from_faces(&corner_verts, &face_offsets);
        let faces = face_offsets.len().saturating_sub(1);
        BlendMesh {
            positions,
            edges,
            corner_verts,
            corner_edges,
            face_offsets,
            material_indices: vec![0; faces],
            sharp_face: vec![false; faces],
            ..BlendMesh::default()
        }
    }

    /// Read a Blender 5.0+ `Curves` (`CV`) datablock into `CurvesGeo`.
    #[allow(dead_code)]
    pub(super) fn from_blend_curves(file: &Blend<'_>, cv_old: u64) -> Option<Self> {
        let cv = file.get(cv_old).filter(|v| v.ty() == "Curves")?;
        let geom = cv.field("geometry")?;
        let point_num = usize::try_from(geom.int("point_num")).ok()?;
        let curve_num = usize::try_from(geom.int("curve_num")).ok()?;
        if point_num == 0 || curve_num == 0 {
            return Some(CurvesGeo::default());
        }
        let endian = file.header().endian;
        let off_bytes = geom.data("curve_offsets")?;
        if off_bytes.len() < (curve_num + 1) * 4 {
            return None;
        }
        let mut curve_offsets = Vec::with_capacity(curve_num + 1);
        for i in 0..=curve_num {
            let v = endian.u32(off_bytes[i * 4..i * 4 + 4].try_into().ok()?) as i32;
            curve_offsets.push(usize::try_from(v).ok()?);
        }
        let mut positions = vec![[0.0f32; 3]; point_num];
        let mut radii = vec![0.01f32; point_num];
        let mut tilts = vec![0.0f32; point_num];
        let mut curve_types = vec![CurveType::CatmullRom; curve_num];
        let mut cyclic = vec![false; curve_num];
        let mut resolution = vec![12i32; curve_num];
        let mut normal_modes = vec![NormalMode::MinimumTwist; curve_num];
        let mut handle_left = Vec::new();
        let mut handle_right = Vec::new();
        let mut custom_normals = Vec::new();
        let mut surface_uv_coords = Vec::new();

        if let Some(storage) = geom.field("attribute_storage") {
            let count = usize::try_from(storage.int("dna_attributes_num").max(0)).unwrap_or(0);
            for attr in storage.array("dna_attributes").take(count) {
                let name = attr.string("name");
                let st = attr.int("storage_type");
                if st != 0 {
                    continue;
                }
                let Some(arr) = attr.follow("data") else { continue };
                let Some(bytes) = arr.data("data") else { continue };
                let read_f32 = |b: &[u8], i: usize| -> f32 {
                    f32::from_bits(endian.u32(b[i * 4..i * 4 + 4].try_into().unwrap()))
                };
                match name {
                    "position" if bytes.len() >= point_num * 12 => {
                        for (i, p) in positions.iter_mut().enumerate() {
                            *p = [read_f32(bytes, i * 3), read_f32(bytes, i * 3 + 1), read_f32(bytes, i * 3 + 2)];
                        }
                    }
                    "radius" if bytes.len() >= point_num * 4 => {
                        for (i, r) in radii.iter_mut().enumerate() {
                            *r = read_f32(bytes, i);
                        }
                    }
                    "tilt" if bytes.len() >= point_num * 4 => {
                        for (i, t) in tilts.iter_mut().enumerate() {
                            *t = read_f32(bytes, i);
                        }
                    }
                    "handle_left" if bytes.len() >= point_num * 12 => {
                        handle_left = (0..point_num)
                            .map(|i| [read_f32(bytes, i * 3), read_f32(bytes, i * 3 + 1), read_f32(bytes, i * 3 + 2)])
                            .collect();
                    }
                    "handle_right" if bytes.len() >= point_num * 12 => {
                        handle_right = (0..point_num)
                            .map(|i| [read_f32(bytes, i * 3), read_f32(bytes, i * 3 + 1), read_f32(bytes, i * 3 + 2)])
                            .collect();
                    }
                    "custom_normal" if bytes.len() >= point_num * 12 => {
                        custom_normals = (0..point_num)
                            .map(|i| [read_f32(bytes, i * 3), read_f32(bytes, i * 3 + 1), read_f32(bytes, i * 3 + 2)])
                            .collect();
                    }
                    "curve_type" if bytes.len() >= curve_num => {
                        for (i, ct) in curve_types.iter_mut().enumerate() {
                            *ct = CurveType::from_i64(bytes[i] as i64);
                        }
                    }
                    "cyclic" if bytes.len() >= curve_num => {
                        for (i, cy) in cyclic.iter_mut().enumerate() {
                            *cy = bytes[i] != 0;
                        }
                    }
                    "resolution" if bytes.len() >= curve_num * 4 => {
                        for (i, rs) in resolution.iter_mut().enumerate() {
                            *rs = (endian.u32(bytes[i * 4..i * 4 + 4].try_into().unwrap()) as i32).max(1);
                        }
                    }
                    "normal_mode" if bytes.len() >= curve_num => {
                        for (i, nm) in normal_modes.iter_mut().enumerate() {
                            *nm = NormalMode::from_i32(bytes[i] as i32);
                        }
                    }
                    "surface_uv_coordinate" if bytes.len() >= curve_num * 8 => {
                        surface_uv_coords = (0..curve_num)
                            .map(|i| [read_f32(bytes, i * 2), read_f32(bytes, i * 2 + 1)])
                            .collect();
                    }
                    _ => {}
                }
            }
        }
        let surface_object = cv.ptr("surface");
        let surface_uv_map = cv.string("surface_uv_map").to_owned();
        let out = CurvesGeo {
            positions,
            curve_offsets,
            curve_types,
            cyclic,
            resolution,
            radii,
            tilts,
            handle_left,
            handle_right,
            normal_modes,
            custom_normals,
            surface_uv_coords,
            surface_object,
            surface_uv_map,
            attrs: Vec::new(),
        };
        out.check().ok()?;
        Some(out)
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_bspline_point(
    curves: &CurvesGeo,
    base: usize,
    n: usize,
    deg: usize,
    knots: &[f32],
    u: f32,
    cyclic: bool,
    get_cn: &impl Fn(usize) -> Vec3,
) -> (Vec3, f32, f32, Vec3, usize) {
    let count = if cyclic { n + deg } else { n };
    // Cox-de Boor basis
    let mut b = vec![0.0f32; count];
    let last_u = knots[count];
    if !cyclic && u >= last_u {
        b[count - 1] = 1.0;
    } else {
        for i in 0..count {
            if u >= knots[i] && u < knots[i + 1] {
                b[i] = 1.0;
            }
        }
        for d in 1..=deg {
            let mut next = vec![0.0f32; count];
            for i in 0..count {
                let d1 = knots[i + d] - knots[i];
                let d2 = knots[i + d + 1] - knots[i + 1];
                let t1 = if d1 > 1e-12 {
                    (u - knots[i]) / d1 * b[i]
                } else {
                    0.0
                };
                let t2 = if d2 > 1e-12 && i + 1 < count {
                    (knots[i + d + 1] - u) / d2 * b[i + 1]
                } else {
                    0.0
                };
                next[i] = t1 + t2;
            }
            b = next;
        }
    }
    let mut pos = Vec3::ZERO;
    let mut rad = 0.0f32;
    let mut tlt = 0.0f32;
    let mut cn = Vec3::ZERO;
    let mut best_w = -1.0f32;
    let mut best_i = 0usize;
    for (i, &w) in b.iter().enumerate() {
        if w <= 0.0 {
            continue;
        }
        let ci = i % n;
        let idx = base + ci;
        pos += Vec3::from_array(curves.positions[idx]) * w;
        rad += curves.radii[idx] * w;
        tlt += curves.tilts[idx] * w;
        cn += get_cn(idx) * w;
        if w > best_w {
            best_w = w;
            best_i = ci;
        }
    }
    (pos, rad, tlt, cn, best_i)
}

fn compute_lengths(pts: &[Vec3], cyclic: bool) -> (Vec<f32>, f32) {
    let n = pts.len();
    if n == 0 {
        return (Vec::new(), 0.0);
    }
    let mut lengths = Vec::with_capacity(n + usize::from(cyclic));
    lengths.push(0.0);
    let mut acc = 0.0f32;
    for i in 1..n {
        acc += (pts[i] - pts[i - 1]).length();
        lengths.push(acc);
    }
    if cyclic && n >= 2 {
        acc += (pts[0] - pts[n - 1]).length();
        lengths.push(acc);
    }
    (lengths, acc)
}

fn compute_tangents(pts: &[Vec3], cyclic: bool) -> Vec<Vec3> {
    let n = pts.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![Vec3::Z];
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let t = if i == 0 && !cyclic {
            (pts[1] - pts[0]).normalize_or_zero()
        } else if i + 1 == n && !cyclic {
            (pts[n - 1] - pts[n - 2]).normalize_or_zero()
        } else {
            let prev = pts[(i + n - 1) % n];
            let next = pts[(i + 1) % n];
            let d0 = (pts[i] - prev).normalize_or_zero();
            let d1 = (next - pts[i]).normalize_or_zero();
            let sum = d0 + d1;
            if sum.length_squared() > 1e-12 {
                sum.normalize()
            } else {
                d1
            }
        };
        out.push(if t.length_squared() > 1e-12 { t } else { Vec3::Z });
    }
    out
}

/// Blender's `vec_to_quat` / `calculate_normals_minimum_twist`, `z_up`, and `free`.
fn compute_normals(
    tangents: &[Vec3],
    tilts: &[f32],
    custom_normals: &[Vec3],
    mode: NormalMode,
    cyclic: bool,
) -> Vec<Vec3> {
    let n = tangents.len();
    if n == 0 {
        return Vec::new();
    }
    let mut normals = Vec::with_capacity(n);
    match mode {
        NormalMode::ZUp => {
            for &t in tangents {
                // Blender's Z-up: normalize(cross(Z, t)) projected to XY
                let mut nrm = Vec3::new(-t.y, t.x, 0.0);
                if nrm.length_squared() < 1e-12 {
                    nrm = Vec3::X;
                } else {
                    nrm = nrm.normalize();
                }
                normals.push(nrm);
            }
        }
        NormalMode::Free => {
            for (i, &t) in tangents.iter().enumerate() {
                let cn = custom_normals.get(i).copied().unwrap_or(Vec3::Z);
                let proj = cn - t * cn.dot(t);
                let nrm = if proj.length_squared() > 1e-12 {
                    proj.normalize()
                } else {
                    initial_normal(t)
                };
                normals.push(nrm);
            }
        }
        NormalMode::MinimumTwist => {
            let mut cur = initial_normal(tangents[0]);
            normals.push(cur);
            for i in 1..n {
                let q = Quat::from_rotation_arc(tangents[i - 1], tangents[i]);
                cur = (q * cur).normalize_or_zero();
                if cur.length_squared() < 1e-12 {
                    cur = initial_normal(tangents[i]);
                }
                normals.push(cur);
            }
            if cyclic && n >= 3 {
                // Distribute closing twist evenly around the loop (Blender `calculate_normals_minimum_twist`).
                let q_close = Quat::from_rotation_arc(tangents[n - 1], tangents[0]);
                let last_on_first = (q_close * normals[n - 1]).normalize_or_zero();
                let first = normals[0];
                let cos_a = first.dot(last_on_first).clamp(-1.0, 1.0);
                let sin_a = last_on_first.cross(first).dot(tangents[0]);
                let angle = sin_a.atan2(cos_a);
                if angle.abs() > 1e-6 {
                    for i in 1..n {
                        let frac = i as f32 / n as f32;
                        normals[i] = Quat::from_axis_angle(tangents[i], angle * frac) * normals[i];
                    }
                }
            }
        }
    }
    for i in 0..n {
        let tilt = tilts.get(i).copied().unwrap_or(0.0);
        if tilt != 0.0 {
            normals[i] = (Quat::from_axis_angle(tangents[i], tilt) * normals[i]).normalize_or_zero();
        }
    }
    normals
}

fn initial_normal(t: Vec3) -> Vec3 {
    // Match Blender's `calculate_normal_from_tangent` (rotate +X/+Y away from Z-aligned tangent).
    let q = Quat::from_rotation_arc(Vec3::Z, t.normalize_or(Vec3::Z));
    let n = q * Vec3::X;
    if n.length_squared() > 1e-12 {
        n.normalize()
    } else {
        Vec3::X
    }
}

fn single_poly(positions: Vec<[f32; 3]>, cyclic: bool) -> CurvesGeo {
    let n = positions.len();
    if n == 0 {
        return CurvesGeo::default();
    }
    CurvesGeo {
        positions,
        curve_offsets: vec![0, n],
        curve_types: vec![CurveType::Poly],
        cyclic: vec![cyclic],
        resolution: vec![12],
        radii: vec![1.0; n],
        tilts: vec![0.0; n],
        normal_modes: vec![NormalMode::MinimumTwist],
        ..Default::default()
    }
}

/// `GeometryNodeCurvePrimitiveLine`. `mode`: 0 = POINTS, 1 = DIRECTION.
pub(super) fn curve_line(
    mode: i64,
    start: [f32; 3],
    end: [f32; 3],
    direction: [f32; 3],
    length: f32,
) -> CurvesGeo {
    let p1 = if mode == 1 {
        let d = Vec3::from_array(direction).normalize_or_zero();
        (Vec3::from_array(start) + d * length).to_array()
    } else {
        end
    };
    single_poly(vec![start, p1], false)
}

/// `GeometryNodeCurvePrimitiveCircle`. `mode`: 0 = POINTS, 1 = RADIUS.
pub(super) fn curve_circle(
    mode: i64,
    resolution: i32,
    radius: f32,
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
) -> (CurvesGeo, [f32; 3]) {
    let res = resolution.max(3) as usize;
    if mode == 0 {
        let a = Vec3::from_array(p1);
        let b = Vec3::from_array(p2);
        let c = Vec3::from_array(p3);
        let ab = b - a;
        let ac = c - a;
        let n = ab.cross(ac);
        let n2 = n.length_squared();
        if n2 < 1e-12 {
            return (CurvesGeo::default(), [0.0; 3]);
        }
        let center = a + (n.cross(ab) * ac.length_squared() + ac.cross(n) * ab.length_squared()) / (2.0 * n2);
        let r_vec = a - center;
        let rad = r_vec.length();
        let u = r_vec.normalize_or(Vec3::X);
        let v = n.normalize().cross(u).normalize_or(Vec3::Y);
        let mut pts = Vec::with_capacity(res);
        for i in 0..res {
            let ang = (i as f32 / res as f32) * TAU;
            let (sa, ca) = ang.sin_cos();
            pts.push((center + (u * ca + v * sa) * rad).to_array());
        }
        (single_poly(pts, true), center.to_array())
    } else {
        let mut pts = Vec::with_capacity(res);
        for i in 0..res {
            let ang = (i as f32 / res as f32) * TAU;
            let (sa, ca) = ang.sin_cos();
            pts.push([ca * radius, sa * radius, 0.0]);
        }
        (single_poly(pts, true), [0.0; 3])
    }
}

/// `GeometryNodeCurveStar`: a cyclic poly spline alternating between an outer
/// and an inner circle (Blender `node_geo_curve_primitive_star.cc`). Outer
/// points have even indices; `outer` names an optional bool point attribute
/// that marks them, for the node's "Outer Points" output.
pub(super) fn curve_star(
    points: i32,
    inner_radius: f32,
    outer_radius: f32,
    twist: f32,
    outer: Option<&str>,
) -> CurvesGeo {
    let points = points.max(3) as usize;
    let (inner_radius, outer_radius) = (inner_radius.max(0.0), outer_radius.max(0.0));
    let theta_step = TAU / points as f32;
    let mut positions = Vec::with_capacity(points * 2);
    for i in 0..points {
        let a = theta_step * i as f32;
        positions.push([outer_radius * a.cos(), outer_radius * a.sin(), 0.0]);
        let b = a + theta_step * 0.5 + twist;
        positions.push([inner_radius * b.cos(), inner_radius * b.sin(), 0.0]);
    }
    let mut curves = single_poly(positions, true);
    if let Some(name) = outer {
        curves.attrs.push(Attr {
            name: name.to_string(),
            domain: Domain::Point,
            data: Data::Bool((0..points * 2).map(|i| i % 2 == 0).collect()),
            storage: Storage::Array,
        });
    }
    curves
}

/// `GeometryNodeCurvePrimitiveBezierSegment`. `mode`: 0 = POSITION, 1 = OFFSET.
pub(super) fn curve_bezier_segment(
    mode: i64,
    resolution: i32,
    start: [f32; 3],
    start_handle: [f32; 3],
    end_handle: [f32; 3],
    end: [f32; 3],
) -> CurvesGeo {
    let s = Vec3::from_array(start);
    let e = Vec3::from_array(end);
    let (sh, eh) = if mode == 1 {
        (
            (s + Vec3::from_array(start_handle)).to_array(),
            (e + Vec3::from_array(end_handle)).to_array(),
        )
    } else {
        (start_handle, end_handle)
    };
    let s_left = (2.0 * s - Vec3::from_array(sh)).to_array();
    let e_right = (2.0 * e - Vec3::from_array(eh)).to_array();
    CurvesGeo {
        positions: vec![start, end],
        curve_offsets: vec![0, 2],
        curve_types: vec![CurveType::Bezier],
        cyclic: vec![false],
        resolution: vec![resolution.max(1)],
        radii: vec![1.0, 1.0],
        tilts: vec![0.0, 0.0],
        handle_left: vec![s_left, eh],
        handle_right: vec![sh, e_right],
        normal_modes: vec![NormalMode::MinimumTwist],
        ..Default::default()
    }
}

/// `GeometryNodeCurveQuadraticBezier`.
pub(super) fn curve_quadratic_bezier(
    resolution: i32,
    start: [f32; 3],
    middle: [f32; 3],
    end: [f32; 3],
) -> CurvesGeo {
    let res = resolution.max(3) as usize;
    let p0 = Vec3::from_array(start);
    let p1 = Vec3::from_array(middle);
    let p2 = Vec3::from_array(end);
    let mut pts = Vec::with_capacity(res + 1);
    for i in 0..=res {
        let t = i as f32 / res as f32;
        let mt = 1.0 - t;
        pts.push((mt * mt * p0 + 2.0 * mt * t * p1 + t * t * p2).to_array());
    }
    single_poly(pts, false)
}

fn lerp_data_samples(src: &Data, samples: &[(usize, usize, f32)]) -> Data {
    match src {
        Data::Bool(v) => Data::Bool(
            samples
                .iter()
                .map(|&(a, b, t)| if t < 0.5 { v[a] } else { v[b] })
                .collect(),
        ),
        Data::Int(v) => Data::Int(
            samples
                .iter()
                .map(|&(a, b, t)| (v[a] as f32 + (v[b] as f32 - v[a] as f32) * t).round() as i32)
                .collect(),
        ),
        Data::Float(v) => Data::Float(
            samples
                .iter()
                .map(|&(a, b, t)| v[a] + (v[b] - v[a]) * t)
                .collect(),
        ),
        Data::Vector(v) => Data::Vector(
            samples
                .iter()
                .map(|&(a, b, t)| {
                    [
                        v[a][0] + (v[b][0] - v[a][0]) * t,
                        v[a][1] + (v[b][1] - v[a][1]) * t,
                        v[a][2] + (v[b][2] - v[a][2]) * t,
                    ]
                })
                .collect(),
        ),
        Data::Color(v) => Data::Color(
            samples
                .iter()
                .map(|&(a, b, t)| {
                    [
                        v[a][0] + (v[b][0] - v[a][0]) * t,
                        v[a][1] + (v[b][1] - v[a][1]) * t,
                        v[a][2] + (v[b][2] - v[a][2]) * t,
                        v[a][3] + (v[b][3] - v[a][3]) * t,
                    ]
                })
                .collect(),
        ),
    }
}

/// Sample an `EvalSpline` at arc length `s` in `[0, total_length]`.
/// Returns `(pos, radius, tilt, tangent, normal, custom_normal, (src_a, src_b, t))`.
#[allow(clippy::type_complexity)]
pub(super) fn sample_eval_at_length(
    sp: &EvalSpline,
    s: f32,
) -> (Vec3, f32, f32, Vec3, Vec3, Vec3, (usize, usize, f32)) {
    let n = sp.positions.len();
    if n == 0 {
        return (Vec3::ZERO, 0.0, 0.0, Vec3::Z, Vec3::X, Vec3::Z, (0, 0, 0.0));
    }
    if n == 1 || sp.total_length <= 1e-12 {
        return (
            sp.positions[0],
            sp.radii[0],
            sp.tilts[0],
            sp.tangents[0],
            sp.normals[0],
            sp.custom_normals[0],
            sp.src_map[0],
        );
    }
    let s = s.clamp(0.0, sp.total_length);
    let seg_count = if sp.cyclic { n } else { n - 1 };
    let idx = sp
        .lengths
        .partition_point(|&l| l < s)
        .saturating_sub(1)
        .min(seg_count - 1);
    let l0 = sp.lengths[idx];
    let l1 = sp.lengths[idx + 1];
    let t = if l1 > l0 + 1e-12 {
        ((s - l0) / (l1 - l0)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let i0 = idx;
    let i1 = (idx + 1) % n;
    let pos = sp.positions[i0].lerp(sp.positions[i1], t);
    let rad = sp.radii[i0] + (sp.radii[i1] - sp.radii[i0]) * t;
    let tlt = sp.tilts[i0] + (sp.tilts[i1] - sp.tilts[i0]) * t;
    let tan = sp.tangents[i0].lerp(sp.tangents[i1], t).normalize_or(sp.tangents[i0]);
    let nrm = sp.normals[i0].lerp(sp.normals[i1], t).normalize_or(sp.normals[i0]);
    let cn = sp.custom_normals[i0].lerp(sp.custom_normals[i1], t);
    let sm = (sp.src_map[i0].0, sp.src_map[i1].0, t);
    (pos, rad, tlt, tan, nrm, cn, sm)
}

/// `GeometryNodeResampleCurve`. `mode`: 0 = COUNT, 1 = LENGTH, 2 = EVALUATED.
pub(super) fn resample_curve(
    curves: &CurvesGeo,
    selection: &[bool],
    mode: i32,
    counts: &[i32],
    lengths: &[f32],
    keep_last_segment: bool,
) -> CurvesGeo {
    if curves.is_empty() {
        return CurvesGeo::default();
    }
    let evals = curves.evaluate_all();
    let has_cn = !curves.custom_normals.is_empty();
    let mut out = CurvesGeo {
        surface_object: curves.surface_object,
        surface_uv_map: curves.surface_uv_map.clone(),
        surface_uv_coords: curves.surface_uv_coords.clone(),
        ..Default::default()
    };
    out.curve_offsets.push(0);
    let mut all_samples = Vec::new();
    for (c, sp) in evals.iter().enumerate() {
        let sel = selection.get(c).copied().unwrap_or(true);
        if !sel {
            let r = curves.range(c);
            for p in r {
                out.positions.push(curves.positions[p]);
                out.radii.push(curves.radii[p]);
                out.tilts.push(curves.tilts[p]);
                if has_cn {
                    out.custom_normals.push(curves.custom_normals[p]);
                }
                all_samples.push((p, p, 0.0));
            }
            out.curve_offsets.push(out.positions.len());
            out.curve_types.push(curves.curve_types[c]);
            out.cyclic.push(curves.cyclic[c]);
            out.resolution.push(curves.resolution[c]);
            out.normal_modes.push(curves.normal_modes[c]);
            continue;
        }
        match mode {
            // EVALUATED
            2 => {
                for i in 0..sp.positions.len() {
                    out.positions.push(sp.positions[i].to_array());
                    out.radii.push(sp.radii[i]);
                    out.tilts.push(sp.tilts[i]);
                    if has_cn {
                        out.custom_normals.push(sp.custom_normals[i].to_array());
                    }
                    all_samples.push(sp.src_map[i]);
                }
            }
            // COUNT (0) or LENGTH (1)
            _ => {
                let target_n = if mode == 0 {
                    counts.get(c).copied().unwrap_or(10).max(1) as usize
                } else {
                    let seg_len = lengths.get(c).copied().unwrap_or(0.1).max(1e-5);
                    if sp.total_length <= 1e-8 {
                        1
                    } else if sp.cyclic {
                        (sp.total_length / seg_len).round().max(3.0) as usize
                    } else if keep_last_segment {
                        (sp.total_length / seg_len).floor() as usize + 2
                    } else {
                        (sp.total_length / seg_len).round().max(1.0) as usize + 1
                    }
                };
                if mode == 1 && !sp.cyclic && keep_last_segment && sp.total_length > 1e-8 {
                    let seg_len = lengths.get(c).copied().unwrap_or(0.1).max(1e-5);
                    let mut s = 0.0f32;
                    while s < sp.total_length - 1e-6 {
                        let (p, rad, tlt, _, _, cn, sm) = sample_eval_at_length(sp, s);
                        out.positions.push(p.to_array());
                        out.radii.push(rad);
                        out.tilts.push(tlt);
                        if has_cn {
                            out.custom_normals.push(cn.to_array());
                        }
                        all_samples.push(sm);
                        s += seg_len;
                    }
                    let (p, rad, tlt, _, _, cn, sm) = sample_eval_at_length(sp, sp.total_length);
                    out.positions.push(p.to_array());
                    out.radii.push(rad);
                    out.tilts.push(tlt);
                    if has_cn {
                        out.custom_normals.push(cn.to_array());
                    }
                    all_samples.push(sm);
                } else {
                    let denom = if sp.cyclic {
                        target_n as f32
                    } else {
                        (target_n.saturating_sub(1)).max(1) as f32
                    };
                    for i in 0..target_n {
                        let s = if target_n == 1 {
                            0.0
                        } else {
                            sp.total_length * (i as f32 / denom)
                        };
                        let (p, rad, tlt, _, _, cn, sm) = sample_eval_at_length(sp, s);
                        out.positions.push(p.to_array());
                        out.radii.push(rad);
                        out.tilts.push(tlt);
                        if has_cn {
                            out.custom_normals.push(cn.to_array());
                        }
                        all_samples.push(sm);
                    }
                }
            }
        }
        out.curve_offsets.push(out.positions.len());
        out.curve_types.push(CurveType::Poly);
        out.cyclic.push(sp.cyclic);
        out.resolution.push(curves.resolution[c]);
        out.normal_modes.push(curves.normal_modes[c]);
    }
    for a in &curves.attrs {
        let data = match a.domain {
            Domain::Point => lerp_data_samples(&a.data, &all_samples),
            Domain::Curve => a.data.clone(),
            _ => continue,
        };
        out.attrs.push(Attr {
            name: a.name.clone(),
            domain: a.domain,
            data,
            storage: Storage::Array,
        });
    }
    out
}

/// `GeometryNodeTrimCurve`. `mode`: 0 = FACTOR, 1 = LENGTH.
pub(super) fn trim_curve(
    curves: &CurvesGeo,
    selection: &[bool],
    mode: i64,
    starts: &[f32],
    ends: &[f32],
) -> CurvesGeo {
    if curves.is_empty() {
        return CurvesGeo::default();
    }
    let evals = curves.evaluate_all();
    let has_cn = !curves.custom_normals.is_empty();
    let mut out = CurvesGeo {
        surface_object: curves.surface_object,
        surface_uv_map: curves.surface_uv_map.clone(),
        surface_uv_coords: curves.surface_uv_coords.clone(),
        ..Default::default()
    };
    out.curve_offsets.push(0);
    let mut all_samples = Vec::new();
    for (c, sp) in evals.iter().enumerate() {
        let sel = selection.get(c).copied().unwrap_or(true);
        if !sel || sp.positions.is_empty() {
            for p in curves.range(c) {
                out.positions.push(curves.positions[p]);
                out.radii.push(curves.radii[p]);
                out.tilts.push(curves.tilts[p]);
                if has_cn {
                    out.custom_normals.push(curves.custom_normals[p]);
                }
                all_samples.push((p, p, 0.0));
            }
            out.curve_offsets.push(out.positions.len());
            out.curve_types.push(curves.curve_types[c]);
            out.cyclic.push(curves.cyclic[c]);
            out.resolution.push(curves.resolution[c]);
            out.normal_modes.push(curves.normal_modes[c]);
            continue;
        }
        let raw_s = starts.get(c).copied().unwrap_or(0.0);
        let raw_e = ends.get(c).copied().unwrap_or(1.0);
        let (s0, s1) = if mode == 0 {
            let a = raw_s.clamp(0.0, 1.0) * sp.total_length;
            let b = raw_e.clamp(0.0, 1.0) * sp.total_length;
            (a.min(b), b)
        } else {
            let a = raw_s.clamp(0.0, sp.total_length);
            let b = raw_e.clamp(0.0, sp.total_length);
            (a.min(b), b)
        };
        if (s1 - s0) <= 1e-7 {
            let (p, rad, tlt, _, _, cn, sm) = sample_eval_at_length(sp, s0);
            out.positions.push(p.to_array());
            out.radii.push(rad);
            out.tilts.push(tlt);
            if has_cn {
                out.custom_normals.push(cn.to_array());
            }
            all_samples.push(sm);
        } else {
            let (p, rad, tlt, _, _, cn, sm) = sample_eval_at_length(sp, s0);
            out.positions.push(p.to_array());
            out.radii.push(rad);
            out.tilts.push(tlt);
            if has_cn {
                out.custom_normals.push(cn.to_array());
            }
            all_samples.push(sm);
            for i in 1..sp.positions.len() {
                let l = sp.lengths[i];
                if l > s0 + 1e-6 && l < s1 - 1e-6 {
                    out.positions.push(sp.positions[i].to_array());
                    out.radii.push(sp.radii[i]);
                    out.tilts.push(sp.tilts[i]);
                    if has_cn {
                        out.custom_normals.push(sp.custom_normals[i].to_array());
                    }
                    all_samples.push(sp.src_map[i]);
                }
            }
            let (p, rad, tlt, _, _, cn, sm) = sample_eval_at_length(sp, s1);
            out.positions.push(p.to_array());
            out.radii.push(rad);
            out.tilts.push(tlt);
            if has_cn {
                out.custom_normals.push(cn.to_array());
            }
            all_samples.push(sm);
        }
        out.curve_offsets.push(out.positions.len());
        out.curve_types.push(CurveType::Poly);
        out.cyclic.push(false);
        out.resolution.push(curves.resolution[c]);
        out.normal_modes.push(curves.normal_modes[c]);
    }
    for a in &curves.attrs {
        let data = match a.domain {
            Domain::Point => lerp_data_samples(&a.data, &all_samples),
            Domain::Curve => a.data.clone(),
            _ => continue,
        };
        out.attrs.push(Attr {
            name: a.name.clone(),
            domain: a.domain,
            data,
            storage: Storage::Array,
        });
    }
    out
}

/// `GeometryNodeReverseCurve`.
pub(super) fn reverse_curve(curves: &mut CurvesGeo, selection: &[bool]) {
    let has_h = curves.handle_left.len() == curves.positions.len()
        && curves.handle_right.len() == curves.positions.len();
    let has_cn = curves.custom_normals.len() == curves.positions.len();
    let mut order: Vec<usize> = (0..curves.positions.len()).collect();
    for c in 0..curves.curve_count() {
        if !selection.get(c).copied().unwrap_or(true) {
            continue;
        }
        let r = curves.range(c);
        curves.positions[r.clone()].reverse();
        curves.radii[r.clone()].reverse();
        curves.tilts[r.clone()].reverse();
        if has_cn {
            curves.custom_normals[r.clone()].reverse();
        }
        if has_h {
            curves.handle_left[r.clone()].reverse();
            curves.handle_right[r.clone()].reverse();
            for i in r.clone() {
                std::mem::swap(&mut curves.handle_left[i], &mut curves.handle_right[i]);
            }
        }
        order[r].reverse();
    }
    for a in &mut curves.attrs {
        if a.domain == Domain::Point {
            a.data = a.data.gather(&order);
        }
    }
}

/// `GeometryNodeSubdivideCurve`.
pub(super) fn subdivide_curve(curves: &CurvesGeo, cuts: &[i32]) -> CurvesGeo {
    if curves.is_empty() {
        return CurvesGeo::default();
    }
    let has_cn = !curves.custom_normals.is_empty();
    let mut out = CurvesGeo {
        surface_object: curves.surface_object,
        surface_uv_map: curves.surface_uv_map.clone(),
        surface_uv_coords: curves.surface_uv_coords.clone(),
        ..Default::default()
    };
    out.curve_offsets.push(0);
    let mut samples = Vec::new();
    for c in 0..curves.curve_count() {
        let r = curves.range(c);
        let n = r.len();
        let cyc = curves.cyclic[c] && n >= 2;
        if n < 2 {
            for p in r {
                out.positions.push(curves.positions[p]);
                out.radii.push(curves.radii[p]);
                out.tilts.push(curves.tilts[p]);
                if has_cn {
                    out.custom_normals.push(curves.custom_normals[p]);
                }
                samples.push((p, p, 0.0));
            }
        } else {
            let segs = if cyc { n } else { n - 1 };
            for s in 0..segs {
                let ia = r.start + s;
                let ib = r.start + (s + 1) % n;
                let k = cuts.get(ia).copied().unwrap_or(1).max(0) as usize;
                let steps = k + 1;
                let pa = Vec3::from_array(curves.positions[ia]);
                let pb = Vec3::from_array(curves.positions[ib]);
                for j in 0..steps {
                    let t = j as f32 / steps as f32;
                    out.positions.push(pa.lerp(pb, t).to_array());
                    out.radii
                        .push(curves.radii[ia] + (curves.radii[ib] - curves.radii[ia]) * t);
                    out.tilts
                        .push(curves.tilts[ia] + (curves.tilts[ib] - curves.tilts[ia]) * t);
                    if has_cn {
                        let ca = Vec3::from_array(curves.custom_normals[ia]);
                        let cb = Vec3::from_array(curves.custom_normals[ib]);
                        out.custom_normals.push(ca.lerp(cb, t).to_array());
                    }
                    samples.push((ia, ib, t));
                }
            }
            if !cyc {
                let last = r.end - 1;
                out.positions.push(curves.positions[last]);
                out.radii.push(curves.radii[last]);
                out.tilts.push(curves.tilts[last]);
                if has_cn {
                    out.custom_normals.push(curves.custom_normals[last]);
                }
                samples.push((last, last, 0.0));
            }
        }
        out.curve_offsets.push(out.positions.len());
        out.curve_types.push(CurveType::Poly);
        out.cyclic.push(curves.cyclic[c]);
        out.resolution.push(curves.resolution[c]);
        out.normal_modes.push(curves.normal_modes[c]);
    }
    for a in &curves.attrs {
        let data = match a.domain {
            Domain::Point => lerp_data_samples(&a.data, &samples),
            Domain::Curve => a.data.clone(),
            _ => continue,
        };
        out.attrs.push(Attr {
            name: a.name.clone(),
            domain: a.domain,
            data,
            storage: Storage::Array,
        });
    }
    out
}

/// `GeometryNodeCurveToMesh` (Blender 5.3).
///
/// Without a profile curve, converts evaluated splines into an edge-only mesh.
/// With a profile curve, sweeps every profile spline along every main spline,
/// scaling by `scales` (evaluated per main control point), optionally filling
/// caps on open main splines with cyclic profile splines, and optionally
/// applying miter scaling.
pub(super) fn curve_to_mesh(
    main: &CurvesGeo,
    profile: Option<&CurvesGeo>,
    scales: &[f32],
    fill_caps: bool,
    miter_scale: bool,
    miter_limit: f32,
    budget: &mut usize,
) -> Result<Geo> {
    if main.is_empty() {
        return Ok(Geo::default());
    }
    let main_evals = main.evaluate_all();
    let Some(prof) = profile.filter(|p| !p.is_empty()) else {
        // Edge-only mesh.
        let mut positions = Vec::new();
        let mut edges = Vec::new();
        let mut src_samples = Vec::new();
        for sp in &main_evals {
            let n = sp.positions.len();
            if n == 0 {
                continue;
            }
            let base = positions.len() as i32;
            for i in 0..n {
                positions.push(sp.positions[i].to_array());
                src_samples.push(sp.src_map[i]);
            }
            let segs = if sp.cyclic { n } else { n - 1 };
            for i in 0..segs {
                edges.push([base + i as i32, base + ((i + 1) % n) as i32]);
            }
        }
        super::charge(budget, positions.len().max(edges.len()))?;
        let mut attrs = Vec::new();
        for a in &main.attrs {
            if a.domain == Domain::Point {
                attrs.push(Attr {
                    name: a.name.clone(),
                    domain: Domain::Point,
                    data: lerp_data_samples(&a.data, &src_samples),
                    storage: Storage::Array,
                });
            }
        }
        let geo = Geo {
            positions,
            edges,
            attrs,
            complete: true,
            ..Geo::default()
        };
        geo.check()?;
        return Ok(geo);
    };

    let prof_evals = prof.evaluate_all();
    let mut positions = Vec::new();
    let mut corner_verts = Vec::new();
    let mut face_offsets = vec![0i32];
    let mut loose_edges = Vec::new();
    let mut main_samples = Vec::new();
    let mut main_curve_of_vert = Vec::new();

    for (mc, msp) in main_evals.iter().enumerate() {
        let mn = msp.positions.len();
        if mn == 0 {
            continue;
        }
        for psp in &prof_evals {
            let pn = psp.positions.len();
            if pn == 0 {
                continue;
            }
            super::charge(budget, mn * pn)?;
            let base = positions.len() as i32;
            for i in 0..mn {
                let mp = msp.positions[i];
                let tan = msp.tangents[i];
                let nrm = msp.normals[i];
                let bin = tan.cross(nrm).normalize_or_zero();
                let (sa, sb, st) = msp.src_map[i];
                let s0 = scales.get(sa).copied().unwrap_or(1.0);
                let s1 = scales.get(sb).copied().unwrap_or(1.0);
                let mut sc = s0 + (s1 - s0) * st;
                if miter_scale && mn >= 3 && (msp.cyclic || (i > 0 && i + 1 < mn)) {
                    let prev = msp.positions[(i + mn - 1) % mn];
                    let next = msp.positions[(i + 1) % mn];
                    let d0 = (mp - prev).normalize_or_zero();
                    let d1 = (next - mp).normalize_or_zero();
                    let cos_half = ((1.0 + d0.dot(d1).clamp(-1.0, 1.0)) * 0.5).sqrt();
                    let angle = d0.dot(d1).clamp(-1.0, 1.0).acos();
                    if angle <= miter_limit && cos_half > 0.1 {
                        sc /= cos_half;
                    }
                }
                for &ppos in &psp.positions {
                    let pp = ppos * sc;
                    // Blender's curve_to_mesh frame: x -> normal, y -> -binormal (or cross(tangent, normal)), z -> tangent
                    let wp = mp + nrm * pp.x + bin * pp.y + tan * pp.z;
                    positions.push(wp.to_array());
                    main_samples.push((sa, sb, st));
                    main_curve_of_vert.push(mc);
                }
            }
            if mn == 1 || pn == 1 {
                if pn == 1 && mn >= 2 {
                    let msegs = if msp.cyclic { mn } else { mn - 1 };
                    for i in 0..msegs {
                        loose_edges.push([base + i as i32, base + ((i + 1) % mn) as i32]);
                    }
                } else if mn == 1 && pn >= 2 {
                    let psegs = if psp.cyclic { pn } else { pn - 1 };
                    for j in 0..psegs {
                        loose_edges.push([base + j as i32, base + ((j + 1) % pn) as i32]);
                    }
                }
                continue;
            }
            let msegs = if msp.cyclic { mn } else { mn - 1 };
            let psegs = if psp.cyclic { pn } else { pn - 1 };
            for i in 0..msegs {
                let r0 = base + (i * pn) as i32;
                let r1 = base + (((i + 1) % mn) * pn) as i32;
                for j in 0..psegs {
                    let jn = (j + 1) % pn;
                    corner_verts.extend_from_slice(&[
                        r0 + j as i32,
                        r0 + jn as i32,
                        r1 + jn as i32,
                        r1 + j as i32,
                    ]);
                    face_offsets.push(corner_verts.len() as i32);
                }
            }
            if fill_caps && !msp.cyclic && psp.cyclic && pn >= 3 {
                // Start cap (reversed winding to face -tangent)
                for j in (0..pn).rev() {
                    corner_verts.push(base + j as i32);
                }
                face_offsets.push(corner_verts.len() as i32);
                // End cap (forward winding to face +tangent)
                let last_r = base + ((mn - 1) * pn) as i32;
                for j in 0..pn {
                    corner_verts.push(last_r + j as i32);
                }
                face_offsets.push(corner_verts.len() as i32);
            }
        }
    }

    let (mut edges, corner_edges) = if corner_verts.is_empty() {
        (Vec::new(), Vec::new())
    } else {
        build_edges_from_faces(&corner_verts, &face_offsets)
    };
    edges.extend(loose_edges);
    let mut attrs = Vec::new();
    for a in &main.attrs {
        let data = match a.domain {
            Domain::Point => lerp_data_samples(&a.data, &main_samples),
            Domain::Curve => a.data.gather(&main_curve_of_vert),
            _ => continue,
        };
        attrs.push(Attr {
            name: a.name.clone(),
            domain: Domain::Point,
            data,
            storage: Storage::Array,
        });
    }
    let geo = Geo {
        positions,
        edges,
        corner_verts: corner_verts.clone(),
        corner_edges,
        face_offsets: if corner_verts.is_empty() {
            Vec::new()
        } else {
            face_offsets
        },
        attrs,
        complete: true,
        ..Geo::default()
    };
    geo.check()?;
    Ok(geo)
}

/// `GeometryNodeMeshToCurve`. `mode`: 0 = EDGES, 1 = FACES.
pub(super) fn mesh_to_curve(geo: &Geo, mode: i32, selection: &[bool]) -> CurvesGeo {
    if geo.positions.is_empty() {
        return CurvesGeo::default();
    }
    let mut out = CurvesGeo::default();
    let mut src_verts = Vec::new();
    out.curve_offsets.push(0);

    if mode == 1 {
        // FACES: each selected face becomes a cyclic poly spline.
        for f in 0..geo.face_count() {
            if !selection.get(f).copied().unwrap_or(true) {
                continue;
            }
            let r = geo.face(f);
            if r.len() < 3 {
                continue;
            }
            for c in r {
                let v = geo.corner_verts[c] as usize;
                out.positions.push(geo.positions[v]);
                src_verts.push(v);
            }
            out.curve_offsets.push(out.positions.len());
            out.curve_types.push(CurveType::Poly);
            out.cyclic.push(true);
            out.resolution.push(12);
            out.normal_modes.push(NormalMode::MinimumTwist);
        }
    } else {
        // EDGES: chain selected edges into maximal open/cyclic polylines.
        let nv = geo.positions.len();
        let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nv]; // (edge_idx, other_vert)
        let mut used = vec![true; geo.edges.len()];
        for (e, &[a, b]) in geo.edges.iter().enumerate() {
            if selection.get(e).copied().unwrap_or(true) && a != b {
                used[e] = false;
                adj[a as usize].push((e, b as usize));
                adj[b as usize].push((e, a as usize));
            }
        }
        let walk = |start_v: usize,
                    first_e: usize,
                    next_v: usize,
                    used: &mut [bool],
                    adj: &[Vec<(usize, usize)>]|
         -> (Vec<usize>, bool) {
            used[first_e] = true;
            let mut chain = vec![start_v, next_v];
            let mut cur = next_v;
            loop {
                if cur == start_v {
                    chain.pop();
                    return (chain, true);
                }
                if adj[cur].len() != 2 {
                    return (chain, false);
                }
                let Some(&(ne, nv_idx)) = adj[cur].iter().find(|&&(e, _)| !used[e]) else {
                    return (chain, false);
                };
                used[ne] = true;
                chain.push(nv_idx);
                cur = nv_idx;
            }
        };
        // First start from endpoints / junctions (degree != 2).
        for v in 0..nv {
            if adj[v].len() == 2 {
                continue;
            }
            for &(e, other) in &adj[v] {
                if used[e] {
                    continue;
                }
                let (chain, cyc) = walk(v, e, other, &mut used, &adj);
                for &vi in &chain {
                    out.positions.push(geo.positions[vi]);
                    src_verts.push(vi);
                }
                out.curve_offsets.push(out.positions.len());
                out.curve_types.push(CurveType::Poly);
                out.cyclic.push(cyc);
                out.resolution.push(12);
                out.normal_modes.push(NormalMode::MinimumTwist);
            }
        }
        // Remaining unused edges form closed loops (all degree 2).
        for (e, &[a, b]) in geo.edges.iter().enumerate() {
            if used[e] {
                continue;
            }
            let (chain, cyc) = walk(a as usize, e, b as usize, &mut used, &adj);
            for &vi in &chain {
                out.positions.push(geo.positions[vi]);
                src_verts.push(vi);
            }
            out.curve_offsets.push(out.positions.len());
            out.curve_types.push(CurveType::Poly);
            out.cyclic.push(cyc);
            out.resolution.push(12);
            out.normal_modes.push(NormalMode::MinimumTwist);
        }
    }

    if out.positions.is_empty() {
        return CurvesGeo::default();
    }
    let np = out.positions.len();
    out.radii = vec![1.0; np];
    out.tilts = vec![0.0; np];
    for a in &geo.attrs {
        if a.domain == Domain::Point && !a.name.starts_with(".ba_custom_normal") {
            out.attrs.push(Attr {
                name: a.name.clone(),
                domain: Domain::Point,
                data: a.data.gather(&src_verts),
                storage: Storage::Array,
            });
        }
    }
    out
}

/// `GeometryNodeCurveToPoints`. `mode`: 0 = COUNT, 1 = LENGTH, 2 = EVALUATED.
pub(super) fn curve_to_points(
    curves: &CurvesGeo,
    mode: i32,
    counts: &[i32],
    lengths: &[f32],
    anon_prefix: &str,
) -> Geo {
    let sel = vec![true; curves.curve_count()];
    let resampled = resample_curve(curves, &sel, mode, counts, lengths, true);
    if resampled.is_empty() {
        return Geo::default();
    }
    let tangents = resampled.point_tangents();
    let normals = resampled.point_normals();
    let mut attrs = Vec::new();
    for a in resampled.attrs {
        if a.domain == Domain::Point {
            attrs.push(a);
        }
    }
    attrs.push(Attr {
        name: "radius".into(),
        domain: Domain::Point,
        data: Data::Float(resampled.radii),
        storage: Storage::Array,
    });
    attrs.push(Attr {
        name: format!("{anon_prefix}Tangent"),
        domain: Domain::Point,
        data: Data::Vector(tangents),
        storage: Storage::Array,
    });
    attrs.push(Attr {
        name: format!("{anon_prefix}Normal"),
        domain: Domain::Point,
        data: Data::Vector(normals),
        storage: Storage::Array,
    });
    Geo {
        positions: resampled.positions,
        cloud: true,
        attrs,
        complete: true,
        ..Geo::default()
    }
}

/// `GeometryNodeFillCurve` (2D XY projection; `mode`: 0 = Triangles, 1 = N-gons).
pub(super) fn fill_curve(curves: &CurvesGeo, mode: i32) -> Result<Geo> {
    if curves.is_empty() {
        return Ok(Geo::default());
    }
    let evals = curves.evaluate_all();
    let mut positions = Vec::new();
    let mut corner_verts = Vec::new();
    let mut face_offsets = vec![0i32];
    let mut tris = Vec::new();
    for sp in &evals {
        let n = sp.positions.len();
        if n < 3 {
            continue;
        }
        let base = positions.len() as i32;
        for p in &sp.positions {
            positions.push([p.x, p.y, 0.0]);
        }
        if mode == 1 {
            for i in 0..n {
                corner_verts.push(base + i as i32);
            }
            face_offsets.push(corner_verts.len() as i32);
        } else {
            crate::triangulate::triangles(
                n,
                |i| [sp.positions[i].x, sp.positions[i].y, 0.0],
                &mut tris,
            )?;
            for &[a, b, c] in &tris {
                corner_verts.extend_from_slice(&[
                    base + a as i32,
                    base + b as i32,
                    base + c as i32,
                ]);
                face_offsets.push(corner_verts.len() as i32);
            }
        }
    }
    if corner_verts.is_empty() {
        return Ok(Geo::default());
    }
    let (edges, corner_edges) = build_edges_from_faces(&corner_verts, &face_offsets);
    let geo = Geo {
        positions,
        edges,
        corner_verts,
        corner_edges,
        face_offsets,
        complete: true,
        ..Geo::default()
    };
    geo.check()?;
    Ok(geo)
}

/// `GeometryNodePointsToCurves`.
pub(super) fn points_to_curves(
    positions: &[[f32; 3]],
    group_ids: &[i32],
    weights: &[f32],
) -> CurvesGeo {
    if positions.is_empty() {
        return CurvesGeo::default();
    }
    let mut groups: HashMap<i32, Vec<usize>> = HashMap::new();
    let mut order = Vec::new();
    for i in 0..positions.len() {
        let g = group_ids.get(i).copied().unwrap_or(0);
        let entry = groups.entry(g).or_insert_with(|| {
            order.push(g);
            Vec::new()
        });
        entry.push(i);
    }
    order.sort_unstable();
    let mut out = CurvesGeo::default();
    out.curve_offsets.push(0);
    for g in order {
        let mut idxs = groups.remove(&g).unwrap();
        idxs.sort_by(|&a, &b| {
            let wa = weights.get(a).copied().unwrap_or(0.0);
            let wb = weights.get(b).copied().unwrap_or(0.0);
            wa.total_cmp(&wb).then_with(|| a.cmp(&b))
        });
        for i in idxs {
            out.positions.push(positions[i]);
        }
        out.curve_offsets.push(out.positions.len());
        out.curve_types.push(CurveType::Poly);
        out.cyclic.push(false);
        out.resolution.push(12);
        out.normal_modes.push(NormalMode::MinimumTwist);
    }
    let np = out.positions.len();
    out.radii = vec![0.01; np];
    out.tilts = vec![0.0; np];
    out
}

/// `GeometryNodeInterpolateCurves` (hair grooming).
///
/// Interpolates new curves rooted at `points` from the `max_neighbors` closest
/// guide-curve roots sharing the same group ID, rotating guide offsets from
/// `guide_up` to `point_up`.
#[allow(clippy::too_many_arguments)]
pub(super) fn interpolate_curves(
    guides: &CurvesGeo,
    guide_up: &[[f32; 3]],
    guide_groups: &[i32],
    points: &[[f32; 3]],
    point_up: &[[f32; 3]],
    point_groups: &[i32],
    max_neighbors: i32,
    closest_index_name: &str,
    closest_weight_name: &str,
) -> CurvesGeo {
    let ng = guides.curve_count();
    let np_out = points.len();
    if ng == 0 || np_out == 0 || max_neighbors <= 0 {
        return CurvesGeo::default();
    }
    let k = (max_neighbors as usize).min(ng);
    let guide_evals = guides.evaluate_all();
    let guide_roots: Vec<Vec3> = (0..ng)
        .map(|c| {
            let r = guides.range(c);
            if r.is_empty() {
                Vec3::ZERO
            } else {
                Vec3::from_array(guides.positions[r.start])
            }
        })
        .collect();
    let mut by_group: HashMap<i32, Vec<usize>> = HashMap::new();
    for c in 0..ng {
        by_group
            .entry(guide_groups.get(c).copied().unwrap_or(0))
            .or_default()
            .push(c);
    }

    // Parallel per-output-strand interpolation.
    type StrandOut = (Vec<[f32; 3]>, Vec<f32>, Vec<f32>, i32, f32);
    let strands: Vec<Option<StrandOut>> = (0..np_out)
        .into_par_iter()
        .map(|pi| {
            let grp = point_groups.get(pi).copied().unwrap_or(0);
            let candidates = by_group.get(&grp)?;
            if candidates.is_empty() {
                return None;
            }
            let root = Vec3::from_array(points[pi]);
            let p_up = Vec3::from_array(point_up.get(pi).copied().unwrap_or([0.0, 0.0, 1.0]))
                .normalize_or(Vec3::Z);
            let mut dists: Vec<(f32, usize)> = candidates
                .iter()
                .map(|&gc| ((guide_roots[gc] - root).length_squared(), gc))
                .collect();
            let take = k.min(dists.len());
            if take < dists.len() {
                dists.select_nth_unstable_by(take, |a, b| a.0.total_cmp(&b.0));
                dists.truncate(take);
            }
            dists.sort_by(|a, b| a.0.total_cmp(&b.0));
            let closest_gc = dists[0].1;
            let sample_count = guides.range(closest_gc).len().max(2);

            // Inverse-distance weights (exact match when coincident).
            let mut weights = Vec::with_capacity(take);
            if dists[0].0 <= 1e-12 {
                weights.push((closest_gc, 1.0f32));
            } else {
                let mut wsum = 0.0f32;
                for &(d2, gc) in &dists {
                    let w = 1.0 / d2.max(1e-12);
                    weights.push((gc, w));
                    wsum += w;
                }
                let inv = 1.0 / wsum.max(1e-12);
                for (_, w) in &mut weights {
                    *w *= inv;
                }
            }
            let closest_w = weights[0].1;
            let rots: Vec<Quat> = weights
                .iter()
                .map(|&(gc, _)| {
                    let g_up =
                        Vec3::from_array(guide_up.get(gc).copied().unwrap_or([0.0, 0.0, 1.0]))
                            .normalize_or(Vec3::Z);
                    Quat::from_rotation_arc(g_up, p_up)
                })
                .collect();

            let mut pts = Vec::with_capacity(sample_count);
            let mut rads = Vec::with_capacity(sample_count);
            let mut tlts = Vec::with_capacity(sample_count);
            for s in 0..sample_count {
                let frac = s as f32 / (sample_count - 1) as f32;
                let mut offset = Vec3::ZERO;
                let mut rad = 0.0f32;
                let mut tlt = 0.0f32;
                for (wi, &(gc, w)) in weights.iter().enumerate() {
                    let sp = &guide_evals[gc];
                    let (gp, gr, gt, _, _, _, _) =
                        sample_eval_at_length(sp, frac * sp.total_length);
                    offset += (rots[wi] * (gp - guide_roots[gc])) * w;
                    rad += gr * w;
                    tlt += gt * w;
                }
                pts.push((root + offset).to_array());
                rads.push(rad);
                tlts.push(tlt);
            }
            Some((pts, rads, tlts, closest_gc as i32, closest_w))
        })
        .collect();

    let mut out = CurvesGeo {
        surface_object: guides.surface_object,
        surface_uv_map: guides.surface_uv_map.clone(),
        ..Default::default()
    };
    out.curve_offsets.push(0);
    let mut closest_idx = Vec::new();
    let mut closest_wt = Vec::new();
    for (pts, rads, tlts, ci, cw) in strands.into_iter().flatten() {
        out.positions.extend(pts);
        out.radii.extend(rads);
        out.tilts.extend(tlts);
        out.curve_offsets.push(out.positions.len());
        out.curve_types.push(CurveType::CatmullRom);
        out.cyclic.push(false);
        out.resolution.push(12);
        out.normal_modes.push(NormalMode::MinimumTwist);
        closest_idx.push(ci);
        closest_wt.push(cw);
    }
    if out.curve_count() == 0 {
        return CurvesGeo::default();
    }
    out.attrs.push(Attr {
        name: closest_index_name.to_owned(),
        domain: Domain::Curve,
        data: Data::Int(closest_idx),
        storage: Storage::Array,
    });
    out.attrs.push(Attr {
        name: closest_weight_name.to_owned(),
        domain: Domain::Curve,
        data: Data::Float(closest_wt),
        storage: Storage::Array,
    });
    out
}

/// `GeometryNodeDeformCurvesOnSurface`: transports each curve from the rest
/// surface triangle frame (looked up by `surface_uv_coordinate` in `uv_map`)
/// to the deformed surface triangle frame.
pub(super) fn deform_curves_on_surface(
    curves: &mut CurvesGeo,
    rest_positions: &[[f32; 3]],
    deformed_positions: &[[f32; 3]],
    corner_verts: &[i32],
    face_offsets: &[i32],
    corner_uvs: &[[f32; 2]],
) {
    if curves.is_empty()
        || curves.surface_uv_coords.len() != curves.curve_count()
        || rest_positions.len() != deformed_positions.len()
        || corner_uvs.len() != corner_verts.len()
    {
        return;
    }
    // Collect UV triangles (fan triangulation of each face).
    let mut tris: Vec<[usize; 3]> = Vec::with_capacity(face_offsets.len() * 2);
    for w in face_offsets.windows(2) {
        let s = w[0] as usize;
        let e = w[1] as usize;
        for i in (s + 1)..e.saturating_sub(1) {
            tris.push([s, i, i + 1]);
        }
    }
    if tris.is_empty() {
        return;
    }
    let tri_frame = |pos: &[[f32; 3]], cs: [usize; 3], bary: [f32; 3]| -> (Vec3, Mat3) {
        let p0 = Vec3::from_array(pos[corner_verts[cs[0]] as usize]);
        let p1 = Vec3::from_array(pos[corner_verts[cs[1]] as usize]);
        let p2 = Vec3::from_array(pos[corner_verts[cs[2]] as usize]);
        let origin = p0 * bary[0] + p1 * bary[1] + p2 * bary[2];
        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let n = e1.cross(e2).normalize_or(Vec3::Z);
        let t = e1.normalize_or(Vec3::X);
        let b = n.cross(t).normalize_or(Vec3::Y);
        (origin, Mat3::from_cols(t, b, n))
    };
    let has_h = curves.handle_left.len() == curves.positions.len()
        && curves.handle_right.len() == curves.positions.len();
    for c in 0..curves.curve_count() {
        let uv = curves.surface_uv_coords[c];
        let mut found = None;
        for &cs in &tris {
            let a = corner_uvs[cs[0]];
            let b = corner_uvs[cs[1]];
            let d = corner_uvs[cs[2]];
            let v0 = [b[0] - a[0], b[1] - a[1]];
            let v1 = [d[0] - a[0], d[1] - a[1]];
            let v2 = [uv[0] - a[0], uv[1] - a[1]];
            let denom = v0[0] * v1[1] - v1[0] * v0[1];
            if denom.abs() < 1e-12 {
                continue;
            }
            let inv = 1.0 / denom;
            let u = (v2[0] * v1[1] - v1[0] * v2[1]) * inv;
            let v = (v0[0] * v2[1] - v2[0] * v0[1]) * inv;
            let w = 1.0 - u - v;
            if u >= -1e-4 && v >= -1e-4 && w >= -1e-4 {
                found = Some((cs, [w, u, v]));
                break;
            }
        }
        let Some((cs, bary)) = found else { continue };
        let (r_orig, r_mat) = tri_frame(rest_positions, cs, bary);
        let (d_orig, d_mat) = tri_frame(deformed_positions, cs, bary);
        let rot = d_mat * r_mat.transpose();
        for p in curves.range(c) {
            let wp = Vec3::from_array(curves.positions[p]);
            curves.positions[p] = (d_orig + rot * (wp - r_orig)).to_array();
            if has_h {
                let hl = Vec3::from_array(curves.handle_left[p]);
                let hr = Vec3::from_array(curves.handle_right[p]);
                curves.handle_left[p] = (d_orig + rot * (hl - r_orig)).to_array();
                curves.handle_right[p] = (d_orig + rot * (hr - r_orig)).to_array();
            }
        }
    }
}