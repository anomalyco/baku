//! Fixed-topology deforming triangle-mesh colliders, exact substep sampling,
//! angle-weighted pseudonormals, and zero-allocation BVH refitting.
//!
//! Between consecutive snapshots `(f0, x0)` and `(f1, x1)` at fractional frame
//! `t = f0 + alpha * (f1 - f0)` (`alpha in [0, 1]`):
//! - `x_i(t) = (1 - alpha) * x0_i + alpha * x1_i`
//! - `v_i = (x1_i - x0_i) / ((f1 - f0) * frame_dt)`
//! - `v_surf = b0 * v_a + b1 * v_b + b2 * v_c` on the closest triangle.
//!
//! Because linear vertex interpolation is convex, every triangle at every
//! `alpha in [0, 1]` stays strictly inside `AABB(x0) U AABB(x1)`. A single
//! per-frame swept-AABB refit of the fixed-topology preorder BVH therefore
//! supports exact substep queries for the entire frame with zero per-substep
//! allocations.

use std::collections::HashMap;

use glam::Vec3;
use serde::{Deserialize, Serialize};

use super::{
    Feature, MAX_WORLD_COORD, MIN_TRI_AREA2_REL, NORMAL_EPS2, SDF_FAR, add, angle_between, cross,
    dot, edge_key, len, len_sq, mesh_bvh, normalize_or, packed, scale, sub,
};
use crate::error::{FluidError, FluidResult};
use crate::transform::DomainTransform;
use crate::types::GpuColliderPrim;

/// Float count of the header written by [`DeformingBvh::pack_snow_slot`].
pub const SNOW_DEFORM_HEADER_FLOATS: usize = 16;

/// Float count per compact endpoint-AABB record in [`DeformingBvh::pack_snow_slot`].
const SNOW_DEFORM_BOUNDS_FLOATS: usize = 16;

/// Float count per triangle payload record in [`DeformingBvh::pack_snow_slot`].
const SNOW_DEFORM_TRI_FLOATS: usize = 32;

/// Total float count per BVH node written by [`DeformingBvh::pack_snow_slot`]
/// (16-float SoA endpoint-AABB record + 32-float triangle payload record).
pub const SNOW_DEFORM_NODE_FLOATS: usize = SNOW_DEFORM_BOUNDS_FLOATS + SNOW_DEFORM_TRI_FLOATS;

/// One world-space vertex-position snapshot of a fixed-topology deforming mesh.
///
/// The pose at integer `frame` is the END of the step producing `frame`,
/// matching [`super::ColliderKeyframe`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeformingMeshFrame {
    /// Source frame index (must be strictly increasing across a mesh).
    pub frame: i32,
    /// World-space vertex positions (metres).
    #[serde(with = "packed")]
    pub vertices: Vec<[f32; 3]>,
}

/// Fixed-topology triangle mesh whose vertex positions deform across frames.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeformingMeshData {
    /// Fixed triangle index triples into every snapshot's `vertices`.
    #[serde(with = "packed")]
    pub triangles: Vec<[u32; 3]>,
    /// Strictly increasing frame snapshots, all sharing the same vertex count.
    pub frames: Vec<DeformingMeshFrame>,
}

impl DeformingMeshData {
    /// Creates a deforming mesh from fixed topology and per-frame snapshots.
    pub fn new(triangles: Vec<[u32; 3]>, frames: Vec<DeformingMeshFrame>) -> Self {
        Self { triangles, frames }
    }

    /// Number of vertices per frame (0 when `frames` is empty).
    #[inline]
    pub fn vertex_count(&self) -> usize {
        self.frames.first().map_or(0, |f| f.vertices.len())
    }

    /// True when more than one frame snapshot is present.
    #[inline]
    pub fn is_animated(&self) -> bool {
        self.frames.len() > 1
    }

    /// Re-express every frame snapshot in a domain-local frame.
    pub fn transformed_to_local(&self, xf: &DomainTransform) -> Self {
        if xf.is_identity() {
            return self.clone();
        }
        Self {
            triangles: self.triangles.clone(),
            frames: self
                .frames
                .iter()
                .map(|frame| DeformingMeshFrame {
                    frame: frame.frame,
                    vertices: frame
                        .vertices
                        .iter()
                        .map(|v| xf.point_world_to_local(*v))
                        .collect(),
                })
                .collect(),
        }
    }

    /// Strictly validates topology, vertex counts, finiteness, and frame order.
    pub fn validate(&self) -> FluidResult<()> {
        if self.frames.is_empty() {
            return Err(FluidError::InvalidGeometry(
                "deforming mesh has no frame snapshots".to_string(),
            ));
        }
        let vertex_count = self.frames[0].vertices.len();
        if vertex_count == 0 {
            return Err(FluidError::InvalidGeometry(
                "deforming mesh has no vertices".to_string(),
            ));
        }
        if self.triangles.is_empty() {
            return Err(FluidError::InvalidGeometry(
                "deforming mesh has no triangles".to_string(),
            ));
        }
        if vertex_count > u32::MAX as usize {
            return Err(FluidError::InvalidGeometry(
                "deforming mesh vertex count exceeds 32-bit index range".to_string(),
            ));
        }
        if self.triangles.len() > u32::MAX as usize {
            return Err(FluidError::InvalidGeometry(
                "deforming mesh triangle count exceeds 32-bit index range".to_string(),
            ));
        }

        let mut prev_frame: Option<i32> = None;
        for (fi, snap) in self.frames.iter().enumerate() {
            if let Some(prev) = prev_frame
                && prev >= snap.frame
            {
                return Err(FluidError::InvalidGeometry(format!(
                    "deforming mesh frames must be strictly increasing (frame {} after {prev})",
                    snap.frame
                )));
            }
            prev_frame = Some(snap.frame);
            if snap.vertices.len() != vertex_count {
                return Err(FluidError::InvalidGeometry(format!(
                    "deforming mesh frame {} (index {fi}) has {} vertices, expected {vertex_count}",
                    snap.frame,
                    snap.vertices.len()
                )));
            }
            for (vi, v) in snap.vertices.iter().enumerate() {
                for (axis, c) in v.iter().enumerate() {
                    if !c.is_finite() {
                        return Err(FluidError::InvalidGeometry(format!(
                            "deforming mesh frame {} vertex[{vi}][{axis}] is not finite",
                            snap.frame
                        )));
                    }
                    if c.abs() > MAX_WORLD_COORD {
                        return Err(FluidError::InvalidGeometry(format!(
                            "deforming mesh frame {} vertex[{vi}][{axis}]={c} exceeds +/-{MAX_WORLD_COORD} m",
                            snap.frame
                        )));
                    }
                }
            }
        }

        for (ti, tri) in self.triangles.iter().enumerate() {
            for (corner, &idx) in tri.iter().enumerate() {
                if idx as usize >= vertex_count {
                    return Err(FluidError::InvalidGeometry(format!(
                        "deforming mesh triangle[{ti}][{corner}]={idx} is out of bounds (vertices: {vertex_count})"
                    )));
                }
            }
        }

        let first = &self.frames[0].vertices;
        let has_valid = self.triangles.iter().any(|tri| {
            if tri[0] == tri[1] || tri[1] == tri[2] || tri[0] == tri[2] {
                return false;
            }
            let a = first[tri[0] as usize];
            let b = first[tri[1] as usize];
            let c = first[tri[2] as usize];
            let ab = sub(b, a);
            let ac = sub(c, a);
            let area2 = len(cross(ab, ac));
            let scale2 = len_sq(ab).max(len_sq(ac)).max(len_sq(sub(c, b)));
            area2.is_finite() && area2 > MIN_TRI_AREA2_REL * scale2
        });
        if !has_valid {
            return Err(FluidError::InvalidGeometry(
                "deforming mesh has no non-degenerate triangles in its initial frame".to_string(),
            ));
        }
        Ok(())
    }

    /// Returns `(i0, i1, alpha, span_frames)` for fractional `frame`.
    ///
    /// Matches [`super::Collider::pose`]: holds outside the authored range, and
    /// at an interior keyframe the derivative belongs to the interval just
    /// completed (`i0 = k - 1, i1 = k, alpha = 1.0`).
    pub fn interval(&self, frame: f64) -> (usize, usize, f32, f32) {
        let n = self.frames.len();
        if n <= 1 {
            return (0, 0, 0.0, 0.0);
        }
        let end = self.frames.partition_point(|s| f64::from(s.frame) < frame);
        if end == 0 {
            return (0, 0, 0.0, 0.0);
        }
        if end >= n {
            return (n - 1, n - 1, 0.0, 0.0);
        }
        let i0 = end - 1;
        let i1 = end;
        let f0 = f64::from(self.frames[i0].frame);
        let f1 = f64::from(self.frames[i1].frame);
        let span = f1 - f0;
        let alpha = ((frame - f0) / span).clamp(0.0, 1.0) as f32;
        (i0, i1, alpha, span as f32)
    }

    /// Writes exact linearly interpolated vertex positions at `frame` into `out`.
    pub fn sample_positions_into(&self, frame: f64, out: &mut Vec<[f32; 3]>) {
        if self.frames.is_empty() {
            out.clear();
            return;
        }
        let (i0, i1, alpha, _) = self.interval(frame);
        let v0 = &self.frames[i0].vertices;
        out.clear();
        out.reserve(v0.len());
        if i0 == i1 || alpha <= 0.0 {
            out.extend_from_slice(v0);
            return;
        }
        let v1 = &self.frames[i1].vertices;
        if alpha >= 1.0 {
            out.extend_from_slice(v1);
            return;
        }
        let w0 = 1.0 - alpha;
        for (a, b) in v0.iter().zip(v1.iter()) {
            out.push([
                w0 * a[0] + alpha * b[0],
                w0 * a[1] + alpha * b[1],
                w0 * a[2] + alpha * b[2],
            ]);
        }
    }

    /// Writes exact interpolated positions and per-vertex velocities (m/s) at
    /// `frame` into `positions` and `velocities`.
    pub fn sample_into(
        &self,
        frame: f64,
        frame_dt: f32,
        positions: &mut Vec<[f32; 3]>,
        velocities: &mut Vec<[f32; 3]>,
    ) {
        if self.frames.is_empty() {
            positions.clear();
            velocities.clear();
            return;
        }
        let (i0, i1, alpha, span) = self.interval(frame);
        let v0 = &self.frames[i0].vertices;
        let n = v0.len();
        positions.clear();
        positions.reserve(n);
        velocities.clear();
        velocities.reserve(n);
        if i0 == i1 || span <= 0.0 || !frame_dt.is_finite() || frame_dt <= 0.0 {
            positions.extend_from_slice(v0);
            velocities.resize(n, [0.0; 3]);
            return;
        }
        let v1 = &self.frames[i1].vertices;
        let w0 = 1.0 - alpha;
        let inv_dt = 1.0 / (span * frame_dt);
        for (a, b) in v0.iter().zip(v1.iter()) {
            positions.push([
                w0 * a[0] + alpha * b[0],
                w0 * a[1] + alpha * b[1],
                w0 * a[2] + alpha * b[2],
            ]);
            velocities.push([
                (b[0] - a[0]) * inv_dt,
                (b[1] - a[1]) * inv_dt,
                (b[2] - a[2]) * inv_dt,
            ]);
        }
    }

    /// Samples the start (`end_frame - 1`) and end (`end_frame`) vertex
    /// positions of the frame step ending at `end_frame`.
    pub fn step_endpoints(&self, end_frame: u32, x0: &mut Vec<[f32; 3]>, x1: &mut Vec<[f32; 3]>) {
        let f1 = f64::from(end_frame);
        let f0 = if end_frame == 0 { 0.0 } else { f1 - 1.0 };
        self.sample_positions_into(f0, x0);
        self.sample_positions_into(f1, x1);
    }

    /// Maximum vertex speed (m/s) in the interval containing `frame`.
    pub fn max_speed(&self, frame: f64, frame_dt: f32) -> f32 {
        if self.frames.len() < 2 || !frame_dt.is_finite() || frame_dt <= 0.0 {
            return 0.0;
        }
        let (i0, i1, _, span) = self.interval(frame);
        if i0 == i1 || span <= 0.0 {
            return 0.0;
        }
        let max_d2 = self.frames[i0]
            .vertices
            .iter()
            .zip(&self.frames[i1].vertices)
            .map(|(a, b)| len_sq(sub(*b, *a)))
            .fold(0.0_f32, f32::max);
        max_d2.sqrt() / (span * frame_dt)
    }

    /// Maximum vertex displacement (metres) across `[start_frame, start_frame + 1]`.
    pub fn max_displacement_in_step(&self, start_frame: u32) -> f32 {
        if self.frames.len() < 2 {
            return 0.0;
        }
        let f0 = f64::from(start_frame);
        let f1 = f0 + 1.0;
        // Fast path: exact consecutive integer snapshots.
        let (a0, a1, alpha0, _) = self.interval(f0);
        let (b0, b1, alpha1, _) = self.interval(f1);
        if a0 == b0 && a1 == b1 {
            if a0 == a1 {
                return 0.0;
            }
            let dalpha = (alpha1 - alpha0).abs();
            let max_d2 = self.frames[a0]
                .vertices
                .iter()
                .zip(&self.frames[a1].vertices)
                .map(|(p, q)| len_sq(sub(*q, *p)))
                .fold(0.0_f32, f32::max);
            return max_d2.sqrt() * dalpha;
        }
        let mut x0 = Vec::new();
        let mut x1 = Vec::new();
        self.sample_positions_into(f0, &mut x0);
        self.sample_positions_into(f1, &mut x1);
        x0.iter()
            .zip(&x1)
            .map(|(p, q)| len_sq(sub(*q, *p)))
            .fold(0.0_f32, f32::max)
            .sqrt()
    }

    /// Maximum vertex displacement (metres) across `[start_frame, start_frame + 1]`
    /// restricted to triangles whose swept AABB intersects `[dom_min - pad, dom_max + pad]`.
    pub fn max_displacement_in_domain(
        &self,
        start_frame: u32,
        dom_min: [f32; 3],
        dom_max: [f32; 3],
        pad: f32,
    ) -> f32 {
        if self.frames.len() < 2 || self.triangles.is_empty() {
            return 0.0;
        }
        let dlo = Vec3::from(dom_min) - Vec3::splat(pad.max(0.0));
        let dhi = Vec3::from(dom_max) + Vec3::splat(pad.max(0.0));
        let f0 = f64::from(start_frame);
        let f1 = f0 + 1.0;
        let (a0, a1, alpha0, _) = self.interval(f0);
        let (b0, b1, alpha1, _) = self.interval(f1);
        let fast = a0 == b0 && a1 == b1;
        if fast && a0 == a1 {
            return 0.0;
        }
        let (x0_slice, x1_slice, scale_alpha);
        let mut x0_buf = Vec::new();
        let mut x1_buf = Vec::new();
        if fast {
            x0_slice = self.frames[a0].vertices.as_slice();
            x1_slice = self.frames[a1].vertices.as_slice();
            scale_alpha = (alpha1 - alpha0).abs();
        } else {
            self.sample_positions_into(f0, &mut x0_buf);
            self.sample_positions_into(f1, &mut x1_buf);
            x0_slice = x0_buf.as_slice();
            x1_slice = x1_buf.as_slice();
            scale_alpha = 1.0;
        }
        let mut max_d2 = 0.0_f32;
        for tri in &self.triangles {
            let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let va0 = Vec3::from(x0_slice[ia]);
            let vb0 = Vec3::from(x0_slice[ib]);
            let vc0 = Vec3::from(x0_slice[ic]);
            let va1 = Vec3::from(x1_slice[ia]);
            let vb1 = Vec3::from(x1_slice[ib]);
            let vc1 = Vec3::from(x1_slice[ic]);
            let lo = va0.min(vb0).min(vc0).min(va1).min(vb1).min(vc1);
            let hi = va0.max(vb0).max(vc0).max(va1).max(vb1).max(vc1);
            if hi.cmplt(dlo).any() || lo.cmpgt(dhi).any() {
                continue;
            }
            max_d2 = max_d2
                .max((va1 - va0).length_squared())
                .max((vb1 - vb0).length_squared())
                .max((vc1 - vc0).length_squared());
        }
        max_d2.sqrt() * scale_alpha
    }

    /// Axis-aligned bounding box at `frame`.
    pub fn bounds_at(&self, frame: f64) -> ([f32; 3], [f32; 3]) {
        if self.frames.is_empty() {
            return ([0.0; 3], [0.0; 3]);
        }
        let (i0, i1, alpha, _) = self.interval(frame);
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        if i0 == i1 || alpha <= 0.0 {
            for v in &self.frames[i0].vertices {
                let p = Vec3::from(*v);
                lo = lo.min(p);
                hi = hi.max(p);
            }
        } else if alpha >= 1.0 {
            for v in &self.frames[i1].vertices {
                let p = Vec3::from(*v);
                lo = lo.min(p);
                hi = hi.max(p);
            }
        } else {
            for (a, b) in self.frames[i0]
                .vertices
                .iter()
                .zip(&self.frames[i1].vertices)
            {
                let p = Vec3::from(*a).lerp(Vec3::from(*b), alpha);
                lo = lo.min(p);
                hi = hi.max(p);
            }
        }
        (lo.to_array(), hi.to_array())
    }

    /// Swept axis-aligned bounding box covering all authored snapshots.
    pub fn total_bounds(&self) -> ([f32; 3], [f32; 3]) {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for snap in &self.frames {
            for v in &snap.vertices {
                let p = Vec3::from(*v);
                lo = lo.min(p);
                hi = hi.max(p);
            }
        }
        if !lo.is_finite() {
            return ([0.0; 3], [0.0; 3]);
        }
        (lo.to_array(), hi.to_array())
    }

    /// True if any undirected edge does not have an even (2-manifold) count of
    /// incident triangles, i.e. the mesh has boundary edges and is an open sheet.
    pub fn is_open(&self) -> bool {
        let mut counts: HashMap<u64, u32> = HashMap::with_capacity(self.triangles.len() * 2);
        for tri in &self.triangles {
            if tri[0] == tri[1] || tri[1] == tri[2] || tri[0] == tri[2] {
                continue;
            }
            for (u, v) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                *counts.entry(edge_key(u, v)).or_insert(0) += 1;
            }
        }
        counts.is_empty() || counts.values().any(|&c| c != 2)
    }

    /// Exact CPU reference query returning `(outward_normal, signed_distance, surface_velocity)`
    /// at fractional `frame`, using angle-weighted pseudonormals and barycentric
    /// velocity interpolation on the closest triangle.
    pub fn evaluate_sdf_and_velocity(
        &self,
        p: [f32; 3],
        frame: f64,
        frame_dt: f32,
    ) -> ([f32; 3], f32, [f32; 3]) {
        let mut pos = Vec::new();
        let mut vel = Vec::new();
        self.sample_into(frame, frame_dt, &mut pos, &mut vel);
        if pos.is_empty() || self.triangles.is_empty() {
            return ([0.0, 0.0, 1.0], SDF_FAR, [0.0; 3]);
        }
        let mut face_n = vec![[0.0f32; 3]; self.triangles.len()];
        let mut vert_n = vec![[0.0f32; 3]; pos.len()];
        let mut edge_n: HashMap<u64, [f32; 3]> = HashMap::with_capacity(self.triangles.len() * 2);
        for (ti, tri) in self.triangles.iter().enumerate() {
            if tri[0] == tri[1] || tri[1] == tri[2] || tri[0] == tri[2] {
                continue;
            }
            let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let (a, b, c) = (pos[ia], pos[ib], pos[ic]);
            let ab = sub(b, a);
            let ac = sub(c, a);
            let raw = cross(ab, ac);
            let area2 = len(raw);
            let scale2 = len_sq(ab).max(len_sq(ac)).max(len_sq(sub(c, b)));
            if !area2.is_finite() || area2 <= MIN_TRI_AREA2_REL * scale2 {
                continue;
            }
            let n = scale(raw, 1.0 / area2);
            face_n[ti] = n;
            let ang_a = angle_between(ab, ac);
            let ang_b = angle_between(sub(a, b), sub(c, b));
            let ang_c = angle_between(sub(a, c), sub(b, c));
            vert_n[ia] = add(vert_n[ia], scale(n, ang_a));
            vert_n[ib] = add(vert_n[ib], scale(n, ang_b));
            vert_n[ic] = add(vert_n[ic], scale(n, ang_c));
            for (u, v) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                let e = edge_n.entry(edge_key(u, v)).or_insert([0.0; 3]);
                *e = add(*e, n);
            }
        }

        let mut best_d2 = f32::INFINITY;
        let mut best_delta = [0.0; 3];
        let mut best_bary = [1.0, 0.0, 0.0];
        let mut best_feat = Feature::Face;
        let mut best_tri = usize::MAX;
        for (ti, tri) in self.triangles.iter().enumerate() {
            if len_sq(face_n[ti]) <= NORMAL_EPS2 {
                continue;
            }
            let a = pos[tri[0] as usize];
            let b = pos[tri[1] as usize];
            let c = pos[tri[2] as usize];
            let (q, bary, feat) = closest_point_barycentric(p, a, b, c);
            let d = sub(p, q);
            let d2 = len_sq(d);
            if d2 < best_d2 {
                best_d2 = d2;
                best_delta = d;
                best_bary = bary;
                best_feat = feat;
                best_tri = ti;
            }
        }
        if best_tri == usize::MAX {
            return ([0.0, 0.0, 1.0], SDF_FAR, [0.0; 3]);
        }
        let tri = self.triangles[best_tri];
        let fn_best = face_n[best_tri];
        let pseudo = match best_feat {
            Feature::Face => fn_best,
            Feature::Vertex(k) => normalize_or(vert_n[tri[k.min(2)] as usize], fn_best),
            Feature::Edge(k) => {
                let (u, v) = match k {
                    0 => (tri[0], tri[1]),
                    1 => (tri[1], tri[2]),
                    _ => (tri[2], tri[0]),
                };
                let en = edge_n.get(&edge_key(u, v)).copied().unwrap_or(fn_best);
                normalize_or(en, fn_best)
            }
        };
        let dist = best_d2.sqrt();
        let side = if dot(best_delta, pseudo) < 0.0 {
            -1.0
        } else {
            1.0
        };
        let normal = if dist > 1.0e-7 {
            normalize_or(scale(best_delta, side), pseudo)
        } else {
            normalize_or(pseudo, [0.0, 0.0, 1.0])
        };
        let va = vel[tri[0] as usize];
        let vb = vel[tri[1] as usize];
        let vc = vel[tri[2] as usize];
        let v_surf = [
            best_bary[0] * va[0] + best_bary[1] * vb[0] + best_bary[2] * vc[0],
            best_bary[0] * va[1] + best_bary[1] * vb[1] + best_bary[2] * vc[1],
            best_bary[0] * va[2] + best_bary[1] * vb[2] + best_bary[2] * vc[2],
        ];
        (normal, side * dist, v_surf)
    }

    /// Feeds the packed little-endian representation of this mesh into `hasher`.
    pub fn hash_into(&self, hasher: &mut blake3::Hasher) {
        hasher.update(&(self.triangles.len() as u64).to_le_bytes());
        hasher.update(&(self.frames.len() as u64).to_le_bytes());
        #[cfg(target_endian = "little")]
        hasher.update(bytemuck::cast_slice(&self.triangles));
        #[cfg(not(target_endian = "little"))]
        for t in &self.triangles {
            for i in t {
                hasher.update(&i.to_le_bytes());
            }
        }
        for snap in &self.frames {
            hasher.update(&snap.frame.to_le_bytes());
            hasher.update(&(snap.vertices.len() as u64).to_le_bytes());
            #[cfg(target_endian = "little")]
            hasher.update(bytemuck::cast_slice(&snap.vertices));
            #[cfg(not(target_endian = "little"))]
            for v in &snap.vertices {
                for c in v {
                    hasher.update(&c.to_le_bytes());
                }
            }
        }
    }
}

/// Exact closest point on triangle `(a, b, c)` using Voronoi regions, returning
/// `(closest_point, barycentric_weights, feature)`.
fn closest_point_barycentric(
    p: [f32; 3],
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
) -> ([f32; 3], [f32; 3], Feature) {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0], Feature::Vertex(0));
    }

    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0], Feature::Vertex(1));
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        let v = if denom > 0.0 { d1 / denom } else { 0.0 };
        return (add(a, scale(ab, v)), [1.0 - v, v, 0.0], Feature::Edge(0));
    }

    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0], Feature::Vertex(2));
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        let w = if denom > 0.0 { d2 / denom } else { 0.0 };
        return (add(a, scale(ac, w)), [1.0 - w, 0.0, w], Feature::Edge(2));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = (d4 - d3) + (d5 - d6);
        let w = if denom > 0.0 { (d4 - d3) / denom } else { 0.0 };
        return (
            add(b, scale(sub(c, b), w)),
            [0.0, 1.0 - w, w],
            Feature::Edge(1),
        );
    }

    let sum = va + vb + vc;
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    let v = vb * inv;
    let w = vc * inv;
    let u = 1.0 - v - w;
    let q = add(a, add(scale(ab, v), scale(ac, w)));
    (q, [u, v, w], Feature::Face)
}

/// Packs a unit direction into signed 3 x 10-bit integer fields (matching
/// `vertex_pseudo` in `collider_sdf.wgsl` and `collider.wgsl`).
#[inline]
pub fn pack_normal_10(n: [f32; 3]) -> u32 {
    let u = normalize_or(n, [0.0, 0.0, 1.0]);
    let [x, y, z] = u.map(|v| (v.clamp(-1.0, 1.0) * 511.0).round() as i32 as u32 & 1023);
    x | (y << 10) | (z << 20)
}

/// Reusable fixed-topology preorder BVH and pseudonormal scratchpad for a
/// [`DeformingMeshData`].
///
/// Built once when a collider is registered; [`Self::refit_step`] updates swept
/// AABBs and exact angle-weighted vertex/edge pseudonormals in `O(T)` with zero
/// heap allocations.
#[derive(Debug, Clone)]
pub struct DeformingBvh {
    /// Kept triangles (no repeated vertex indices), in preorder BVH order,
    /// indexed into the compact active vertex set (`0..x0.len()`).
    tri_verts: Vec<[u32; 3]>,
    /// Original triangle index for each BVH node.
    tri_orig: Vec<u32>,
    /// Preorder subtree end (exclusive, in `0..=node_count`).
    node_end: Vec<u32>,
    /// Unique undirected edge index for each of the 3 edges `(ab, bc, ca)` of each node.
    tri_edges: Vec<[u32; 3]>,
    /// When domain culling reduced the active vertex set, maps compact vertex
    /// index `0..k` to original `DeformingMeshData` vertex index. `None` means
    /// identity (`0..vcount`).
    active_verts: Option<Vec<u32>>,
    edge_count: usize,
    is_open: bool,
    // Reusable per-frame scratch buffers (never reallocated after `new`).
    x0: Vec<[f32; 3]>,
    x1: Vec<[f32; 3]>,
    lo0: Vec<Vec3>,
    hi0: Vec<Vec3>,
    lo1: Vec<Vec3>,
    hi1: Vec<Vec3>,
    face_n0: Vec<[f32; 3]>,
    face_n1: Vec<[f32; 3]>,
    tri_ang0: Vec<[f32; 3]>,
    tri_ang1: Vec<[f32; 3]>,
    vert_n0: Vec<[f32; 3]>,
    vert_n1: Vec<[f32; 3]>,
    edge_n0: Vec<[f32; 3]>,
    edge_n1: Vec<[f32; 3]>,
    degen: Vec<bool>,
    ok0: Vec<bool>,
    ok1: Vec<bool>,
    last_end_frame: Option<u32>,
    last_interval: Option<(usize, usize)>,
    inv_frame_dt: f32,
    max_disp: f32,
    max_speed: f32,
    swept_lo: [f32; 3],
    swept_hi: [f32; 3],
}

fn mesh_is_open_fast(triangles: &[[u32; 3]]) -> bool {
    let mut keys: Vec<u64> = Vec::with_capacity(triangles.len() * 3);
    for tri in triangles {
        if tri[0] == tri[1] || tri[1] == tri[2] || tri[0] == tri[2] {
            continue;
        }
        keys.push(edge_key(tri[0], tri[1]));
        keys.push(edge_key(tri[1], tri[2]));
        keys.push(edge_key(tri[2], tri[0]));
    }
    if keys.is_empty() {
        return true;
    }
    keys.sort_unstable();
    let mut i = 0usize;
    while i < keys.len() {
        let k = keys[i];
        let mut j = i + 1;
        while j < keys.len() && keys[j] == k {
            j += 1;
        }
        if j - i != 2 {
            return true;
        }
        i = j;
    }
    false
}

impl DeformingBvh {
    /// Builds the fixed-topology BVH skeleton and edge adjacency from `mesh`.
    pub fn new(mesh: &DeformingMeshData) -> FluidResult<Self> {
        Self::new_in_domain(mesh, None)
    }

    /// Builds a fixed-topology BVH skeleton from `mesh`, optionally culling
    /// triangles whose swept AABB across all snapshots never intersects
    /// `[domain_min - pad, domain_max + pad]`.
    ///
    /// Keeps the 1-ring vertex neighbors of every intersecting triangle so
    /// angle-weighted vertex and edge pseudonormals inside the domain remain
    /// exact, and computes `is_open` from the full unculled topology.
    pub fn new_in_domain(
        mesh: &DeformingMeshData,
        domain: Option<([f32; 3], [f32; 3], f32)>,
    ) -> FluidResult<Self> {
        mesh.validate()?;
        let vcount = mesh.vertex_count();
        let is_open = mesh_is_open_fast(&mesh.triangles);

        let (kept_tris, kept_orig, active_verts, bvh_verts) = if let Some((dmin, dmax, pad)) =
            domain
        {
            let dlo = Vec3::from(dmin) - Vec3::splat(pad.max(0.0));
            let dhi = Vec3::from(dmax) + Vec3::splat(pad.max(0.0));
            let mut v_lo = vec![Vec3::splat(f32::INFINITY); vcount];
            let mut v_hi = vec![Vec3::splat(f32::NEG_INFINITY); vcount];
            for snap in &mesh.frames {
                for (vi, v) in snap.vertices.iter().enumerate() {
                    let p = Vec3::from(*v);
                    v_lo[vi] = v_lo[vi].min(p);
                    v_hi[vi] = v_hi[vi].max(p);
                }
            }
            let mut primary_vert = vec![false; vcount];
            let mut tri_primary = vec![false; mesh.triangles.len()];
            let mut any_primary = false;
            for (i, &tri) in mesh.triangles.iter().enumerate() {
                if tri[0] == tri[1] || tri[1] == tri[2] || tri[0] == tri[2] {
                    continue;
                }
                let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                let tlo = v_lo[ia].min(v_lo[ib]).min(v_lo[ic]);
                let thi = v_hi[ia].max(v_hi[ib]).max(v_hi[ic]);
                if thi.cmplt(dlo).any() || tlo.cmpgt(dhi).any() {
                    continue;
                }
                tri_primary[i] = true;
                primary_vert[ia] = true;
                primary_vert[ib] = true;
                primary_vert[ic] = true;
                any_primary = true;
            }
            if !any_primary {
                return Ok(Self::empty(is_open));
            }
            // Include 1-ring vertex-adjacent triangles so boundary pseudonormals are exact.
            let mut remap = vec![u32::MAX; vcount];
            let mut active = Vec::new();
            let mut ktris = Vec::new();
            let mut korig = Vec::new();
            for (i, &tri) in mesh.triangles.iter().enumerate() {
                if tri[0] == tri[1] || tri[1] == tri[2] || tri[0] == tri[2] {
                    continue;
                }
                let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if !(tri_primary[i] || primary_vert[ia] || primary_vert[ib] || primary_vert[ic]) {
                    continue;
                }
                let mut rtri = [0u32; 3];
                for (k, &vi) in tri.iter().enumerate() {
                    let slot = &mut remap[vi as usize];
                    if *slot == u32::MAX {
                        *slot = active.len() as u32;
                        active.push(vi);
                    }
                    rtri[k] = *slot;
                }
                ktris.push(rtri);
                korig.push(i as u32);
            }
            if active.len() == vcount && ktris.len() == mesh.triangles.len() {
                // Nothing culled: keep identity mapping with zero indirection.
                let mut orig_tris = Vec::with_capacity(ktris.len());
                for &ti in &korig {
                    orig_tris.push(mesh.triangles[ti as usize]);
                }
                (orig_tris, korig, None, Vec::new())
            } else {
                let f0 = &mesh.frames[0].vertices;
                let bv: Vec<[f32; 3]> = active.iter().map(|&vi| f0[vi as usize]).collect();
                (ktris, korig, Some(active), bv)
            }
        } else {
            let mut ktris = Vec::with_capacity(mesh.triangles.len());
            let mut korig = Vec::with_capacity(mesh.triangles.len());
            for (i, &tri) in mesh.triangles.iter().enumerate() {
                if tri[0] == tri[1] || tri[1] == tri[2] || tri[0] == tri[2] {
                    continue;
                }
                ktris.push(tri);
                korig.push(i as u32);
            }
            if ktris.is_empty() {
                return Err(FluidError::InvalidGeometry(
                    "deforming mesh has no valid triangles".to_string(),
                ));
            }
            (ktris, korig, None, Vec::new())
        };

        let init_verts = if bvh_verts.is_empty() {
            mesh.frames[0].vertices.as_slice()
        } else {
            bvh_verts.as_slice()
        };
        let active_vcount = init_verts.len();
        let nodes = mesh_bvh(init_verts, &kept_tris);
        let n = nodes.len();
        let mut tri_verts = Vec::with_capacity(n);
        let mut tri_orig = Vec::with_capacity(n);
        let mut node_end = Vec::with_capacity(n);
        let mut raw_edges: Vec<(u64, u32, u8)> = Vec::with_capacity(n * 3);

        for (ni, node) in nodes.iter().enumerate() {
            let k = node.tri as usize;
            let tri = kept_tris[k];
            tri_verts.push(tri);
            tri_orig.push(kept_orig[k]);
            node_end.push(node.end);
            raw_edges.push((edge_key(tri[0], tri[1]), ni as u32, 0));
            raw_edges.push((edge_key(tri[1], tri[2]), ni as u32, 1));
            raw_edges.push((edge_key(tri[2], tri[0]), ni as u32, 2));
        }
        raw_edges.sort_unstable_by_key(|&(key, _, _)| key);
        let mut tri_edges = vec![[0u32; 3]; n];
        let mut next_edge = 0u32;
        let mut idx = 0usize;
        while idx < raw_edges.len() {
            let key = raw_edges[idx].0;
            let eid = next_edge;
            next_edge += 1;
            while idx < raw_edges.len() && raw_edges[idx].0 == key {
                let (_, ni, slot) = raw_edges[idx];
                tri_edges[ni as usize][slot as usize] = eid;
                idx += 1;
            }
        }
        let edge_count = next_edge as usize;

        Ok(Self {
            tri_verts,
            tri_orig,
            node_end,
            tri_edges,
            active_verts,
            edge_count,
            is_open,
            x0: Vec::with_capacity(active_vcount),
            x1: Vec::with_capacity(active_vcount),
            lo0: vec![Vec3::ZERO; n],
            hi0: vec![Vec3::ZERO; n],
            lo1: vec![Vec3::ZERO; n],
            hi1: vec![Vec3::ZERO; n],
            face_n0: vec![[0.0; 3]; n],
            face_n1: vec![[0.0; 3]; n],
            tri_ang0: vec![[0.0; 3]; n],
            tri_ang1: vec![[0.0; 3]; n],
            vert_n0: vec![[0.0; 3]; active_vcount],
            vert_n1: vec![[0.0; 3]; active_vcount],
            edge_n0: vec![[0.0; 3]; edge_count],
            edge_n1: vec![[0.0; 3]; edge_count],
            degen: vec![false; n],
            ok0: vec![false; n],
            ok1: vec![false; n],
            last_end_frame: None,
            last_interval: None,
            inv_frame_dt: 0.0,
            max_disp: 0.0,
            max_speed: 0.0,
            swept_lo: [0.0; 3],
            swept_hi: [0.0; 3],
        })
    }

    fn empty(is_open: bool) -> Self {
        Self {
            tri_verts: Vec::new(),
            tri_orig: Vec::new(),
            node_end: Vec::new(),
            tri_edges: Vec::new(),
            active_verts: Some(Vec::new()),
            edge_count: 0,
            is_open,
            x0: Vec::new(),
            x1: Vec::new(),
            lo0: Vec::new(),
            hi0: Vec::new(),
            lo1: Vec::new(),
            hi1: Vec::new(),
            face_n0: Vec::new(),
            face_n1: Vec::new(),
            tri_ang0: Vec::new(),
            tri_ang1: Vec::new(),
            vert_n0: Vec::new(),
            vert_n1: Vec::new(),
            edge_n0: Vec::new(),
            edge_n1: Vec::new(),
            degen: Vec::new(),
            ok0: Vec::new(),
            ok1: Vec::new(),
            last_end_frame: None,
            last_interval: None,
            inv_frame_dt: 0.0,
            max_disp: 0.0,
            max_speed: 0.0,
            swept_lo: [0.0; 3],
            swept_hi: [0.0; 3],
        }
    }

    /// True when domain culling left no triangles inside the active region.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tri_verts.is_empty()
    }

    /// Number of BVH nodes (one per kept non-collapsed-index triangle).
    #[inline]
    pub fn node_count(&self) -> usize {
        self.tri_verts.len()
    }

    /// True when the mesh has boundary / non-2-manifold edges.
    #[inline]
    pub fn is_open(&self) -> bool {
        self.is_open
    }

    /// Swept world-space AABB for the most recently refitted frame step.
    #[inline]
    pub fn swept_bounds(&self) -> ([f32; 3], [f32; 3]) {
        (self.swept_lo, self.swept_hi)
    }

    /// Maximum vertex displacement (metres) across the refitted frame step.
    #[inline]
    pub fn max_displacement(&self) -> f32 {
        self.max_disp
    }

    /// Maximum vertex speed (m/s) across the refitted frame step.
    #[inline]
    pub fn max_speed(&self) -> f32 {
        self.max_speed
    }

    /// Sampled vertex positions at the start of the refitted step (`end_frame - 1`).
    #[inline]
    pub fn x0(&self) -> &[[f32; 3]] {
        &self.x0
    }

    /// Sampled vertex positions at the end of the refitted step (`end_frame`).
    #[inline]
    pub fn x1(&self) -> &[[f32; 3]] {
        &self.x1
    }

    fn gather_positions_at(
        active_verts: Option<&[u32]>,
        mesh: &DeformingMeshData,
        frame: f64,
        out: &mut Vec<[f32; 3]>,
    ) {
        let Some(active) = active_verts else {
            mesh.sample_positions_into(frame, out);
            return;
        };
        out.clear();
        if mesh.frames.is_empty() || active.is_empty() {
            return;
        }
        let (i0, i1, alpha, _) = mesh.interval(frame);
        let v0 = &mesh.frames[i0].vertices;
        if i0 == i1 || alpha <= 0.0 {
            for &vi in active {
                out.push(v0[vi as usize]);
            }
            return;
        }
        let v1 = &mesh.frames[i1].vertices;
        if alpha >= 1.0 {
            for &vi in active {
                out.push(v1[vi as usize]);
            }
            return;
        }
        let w0 = 1.0 - alpha;
        for &vi in active {
            let a = v0[vi as usize];
            let b = v1[vi as usize];
            out.push([
                w0 * a[0] + alpha * b[0],
                w0 * a[1] + alpha * b[1],
                w0 * a[2] + alpha * b[2],
            ]);
        }
    }

    fn gather_snapshot(
        active_verts: Option<&[u32]>,
        mesh: &DeformingMeshData,
        snap_idx: usize,
        out: &mut Vec<[f32; 3]>,
    ) {
        let src = &mesh.frames[snap_idx].vertices;
        out.clear();
        match active_verts {
            None => out.extend_from_slice(src),
            Some(active) => {
                for &vi in active {
                    out.push(src[vi as usize]);
                }
            }
        }
    }

    /// Refits swept AABBs and angle-weighted pseudonormals in-place for the
    /// exact snapshot interval `[i0, i1]` (matching [`DeformingMeshData::interval`]).
    pub fn refit_interval(
        &mut self,
        mesh: &DeformingMeshData,
        i0: usize,
        i1: usize,
        interval_dt: f32,
    ) {
        if self.tri_verts.is_empty() {
            self.last_interval = Some((i0, i1));
            self.last_end_frame = None;
            return;
        }
        if self.last_interval == Some((i0, i1)) {
            return;
        }
        let sequential = self.last_interval.is_some_and(|(_, prev_i1)| prev_i1 == i0);
        if sequential {
            std::mem::swap(&mut self.x0, &mut self.x1);
            std::mem::swap(&mut self.lo0, &mut self.lo1);
            std::mem::swap(&mut self.hi0, &mut self.hi1);
            std::mem::swap(&mut self.face_n0, &mut self.face_n1);
            std::mem::swap(&mut self.vert_n0, &mut self.vert_n1);
            std::mem::swap(&mut self.edge_n0, &mut self.edge_n1);
            std::mem::swap(&mut self.ok0, &mut self.ok1);
            Self::gather_snapshot(self.active_verts.as_deref(), mesh, i1, &mut self.x1);
        } else {
            Self::gather_snapshot(self.active_verts.as_deref(), mesh, i0, &mut self.x0);
            Self::gather_snapshot(self.active_verts.as_deref(), mesh, i1, &mut self.x1);
        }
        self.last_interval = Some((i0, i1));
        self.last_end_frame = None;
        self.refit_loaded(sequential, interval_dt);
    }

    /// Refits swept AABBs and angle-weighted pseudonormals in-place for the
    /// frame step `[end_frame - 1, end_frame]` with zero heap allocations.
    pub fn refit_step(&mut self, mesh: &DeformingMeshData, end_frame: u32, frame_dt: f32) {
        if self.tri_verts.is_empty() {
            self.last_end_frame = Some(end_frame);
            self.last_interval = None;
            return;
        }
        let sequential = end_frame > 0 && self.last_end_frame == Some(end_frame - 1);
        if sequential {
            std::mem::swap(&mut self.x0, &mut self.x1);
            std::mem::swap(&mut self.lo0, &mut self.lo1);
            std::mem::swap(&mut self.hi0, &mut self.hi1);
            std::mem::swap(&mut self.face_n0, &mut self.face_n1);
            std::mem::swap(&mut self.vert_n0, &mut self.vert_n1);
            std::mem::swap(&mut self.edge_n0, &mut self.edge_n1);
            std::mem::swap(&mut self.ok0, &mut self.ok1);
            Self::gather_positions_at(
                self.active_verts.as_deref(),
                mesh,
                f64::from(end_frame),
                &mut self.x1,
            );
        } else {
            let f1 = f64::from(end_frame);
            let f0 = if end_frame == 0 { 0.0 } else { f1 - 1.0 };
            Self::gather_positions_at(self.active_verts.as_deref(), mesh, f0, &mut self.x0);
            Self::gather_positions_at(self.active_verts.as_deref(), mesh, f1, &mut self.x1);
        }
        self.last_end_frame = Some(end_frame);
        self.last_interval = None;
        self.refit_loaded(sequential, frame_dt);
    }

    fn refit_loaded(&mut self, sequential: bool, frame_dt: f32) {
        let inv_dt = if frame_dt.is_finite() && frame_dt > 0.0 {
            1.0 / frame_dt
        } else {
            0.0
        };
        self.inv_frame_dt = inv_dt;

        let mut max_d2 = 0.0_f32;
        for (a, b) in self.x0.iter().zip(&self.x1) {
            let d2 = len_sq(sub(*b, *a));
            if d2 > max_d2 {
                max_d2 = d2;
            }
        }
        self.max_disp = max_d2.sqrt();
        self.max_speed = self.max_disp * inv_dt;

        if !sequential {
            self.vert_n0.fill([0.0; 3]);
            self.edge_n0.fill([0.0; 3]);
        }
        self.vert_n1.fill([0.0; 3]);
        self.edge_n1.fill([0.0; 3]);
        debug_assert_eq!(self.edge_n0.len(), self.edge_count);

        let n = self.tri_verts.len();
        const PAR_MIN: usize = 24_576;
        if n >= PAR_MIN {
            let threads = std::thread::available_parallelism()
                .map(|t| t.get().min(8))
                .unwrap_or(1)
                .min(n / 8192)
                .max(1);
            let chunk = n.div_ceil(threads);
            let tri_verts = &self.tri_verts;
            let x0 = &self.x0;
            let x1 = &self.x1;
            std::thread::scope(|scope| {
                let mut lo0_rest = self.lo0.as_mut_slice();
                let mut hi0_rest = self.hi0.as_mut_slice();
                let mut lo1_rest = self.lo1.as_mut_slice();
                let mut hi1_rest = self.hi1.as_mut_slice();
                let mut fn0_rest = self.face_n0.as_mut_slice();
                let mut fn1_rest = self.face_n1.as_mut_slice();
                let mut ang0_rest = self.tri_ang0.as_mut_slice();
                let mut ang1_rest = self.tri_ang1.as_mut_slice();
                let mut ok0_rest = self.ok0.as_mut_slice();
                let mut ok1_rest = self.ok1.as_mut_slice();
                let mut degen_rest = self.degen.as_mut_slice();
                let mut start = 0usize;
                while start < n {
                    let len = (n - start).min(chunk);
                    let tris = &tri_verts[start..start + len];
                    let (lo0_c, lo0_r) = lo0_rest.split_at_mut(len);
                    let (hi0_c, hi0_r) = hi0_rest.split_at_mut(len);
                    let (lo1_c, lo1_r) = lo1_rest.split_at_mut(len);
                    let (hi1_c, hi1_r) = hi1_rest.split_at_mut(len);
                    let (fn0_c, fn0_r) = fn0_rest.split_at_mut(len);
                    let (fn1_c, fn1_r) = fn1_rest.split_at_mut(len);
                    let (ang0_c, ang0_r) = ang0_rest.split_at_mut(len);
                    let (ang1_c, ang1_r) = ang1_rest.split_at_mut(len);
                    let (ok0_c, ok0_r) = ok0_rest.split_at_mut(len);
                    let (ok1_c, ok1_r) = ok1_rest.split_at_mut(len);
                    let (degen_c, degen_r) = degen_rest.split_at_mut(len);
                    lo0_rest = lo0_r;
                    hi0_rest = hi0_r;
                    lo1_rest = lo1_r;
                    hi1_rest = hi1_r;
                    fn0_rest = fn0_r;
                    fn1_rest = fn1_r;
                    ang0_rest = ang0_r;
                    ang1_rest = ang1_r;
                    ok0_rest = ok0_r;
                    ok1_rest = ok1_r;
                    degen_rest = degen_r;
                    scope.spawn(move || {
                        for i in 0..len {
                            let tri = tris[i];
                            let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                            let (a1, b1, c1) = (x1[ia], x1[ib], x1[ic]);
                            let va1 = Vec3::from(a1);
                            let vb1 = Vec3::from(b1);
                            let vc1 = Vec3::from(c1);
                            lo1_c[i] = va1.min(vb1).min(vc1);
                            hi1_c[i] = va1.max(vb1).max(vc1);
                            if !sequential {
                                let (a0, b0, c0) = (x0[ia], x0[ib], x0[ic]);
                                let va0 = Vec3::from(a0);
                                let vb0 = Vec3::from(b0);
                                let vc0 = Vec3::from(c0);
                                lo0_c[i] = va0.min(vb0).min(vc0);
                                hi0_c[i] = va0.max(vb0).max(vc0);
                                let (ok, n0, angs) = compute_face_and_angles(a0, b0, c0);
                                ok0_c[i] = ok;
                                fn0_c[i] = n0;
                                ang0_c[i] = angs;
                            }
                            let (ok1, n1, angs1) = compute_face_and_angles(a1, b1, c1);
                            ok1_c[i] = ok1;
                            fn1_c[i] = n1;
                            ang1_c[i] = angs1;
                            let ok0 = ok0_c[i];
                            if !ok0 && ok1 {
                                fn0_c[i] = fn1_c[i];
                            } else if ok0 && !ok1 {
                                fn1_c[i] = fn0_c[i];
                            }
                            degen_c[i] = !ok0 && !ok1;
                        }
                    });
                    start += len;
                }
            });
            // Scatter-add precomputed angle-weighted normals sequentially (L1-hot, deterministic).
            if !sequential {
                for i in 0..n {
                    if self.ok0[i] {
                        let tri = self.tri_verts[i];
                        let eids = self.tri_edges[i];
                        let n0 = self.face_n0[i];
                        let ang = self.tri_ang0[i];
                        let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                        self.vert_n0[ia] = add(self.vert_n0[ia], scale(n0, ang[0]));
                        self.vert_n0[ib] = add(self.vert_n0[ib], scale(n0, ang[1]));
                        self.vert_n0[ic] = add(self.vert_n0[ic], scale(n0, ang[2]));
                        for &eid in &eids {
                            let e = &mut self.edge_n0[eid as usize];
                            *e = add(*e, n0);
                        }
                    }
                }
            }
            for i in 0..n {
                if self.ok1[i] {
                    let tri = self.tri_verts[i];
                    let eids = self.tri_edges[i];
                    let n1 = self.face_n1[i];
                    let ang = self.tri_ang1[i];
                    let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                    self.vert_n1[ia] = add(self.vert_n1[ia], scale(n1, ang[0]));
                    self.vert_n1[ib] = add(self.vert_n1[ib], scale(n1, ang[1]));
                    self.vert_n1[ic] = add(self.vert_n1[ic], scale(n1, ang[2]));
                    for &eid in &eids {
                        let e = &mut self.edge_n1[eid as usize];
                        *e = add(*e, n1);
                    }
                }
            }
        } else {
            for i in 0..n {
                let tri = self.tri_verts[i];
                let eids = self.tri_edges[i];
                let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);

                let (a0, b0, c0) = (self.x0[ia], self.x0[ib], self.x0[ic]);
                let (a1, b1, c1) = (self.x1[ia], self.x1[ib], self.x1[ic]);

                let va1 = Vec3::from(a1);
                let vb1 = Vec3::from(b1);
                let vc1 = Vec3::from(c1);
                self.lo1[i] = va1.min(vb1).min(vc1);
                self.hi1[i] = va1.max(vb1).max(vc1);
                if !sequential {
                    let va0 = Vec3::from(a0);
                    let vb0 = Vec3::from(b0);
                    let vc0 = Vec3::from(c0);
                    self.lo0[i] = va0.min(vb0).min(vc0);
                    self.hi0[i] = va0.max(vb0).max(vc0);
                }

                let ok0 = if sequential {
                    self.ok0[i]
                } else {
                    let ok = accum_pseudo(
                        a0,
                        b0,
                        c0,
                        [ia, ib, ic],
                        eids,
                        &mut self.face_n0[i],
                        &mut self.vert_n0,
                        &mut self.edge_n0,
                    );
                    self.ok0[i] = ok;
                    ok
                };
                let ok1 = accum_pseudo(
                    a1,
                    b1,
                    c1,
                    [ia, ib, ic],
                    eids,
                    &mut self.face_n1[i],
                    &mut self.vert_n1,
                    &mut self.edge_n1,
                );
                self.ok1[i] = ok1;
                if !ok0 && ok1 {
                    self.face_n0[i] = self.face_n1[i];
                } else if ok0 && !ok1 {
                    self.face_n1[i] = self.face_n0[i];
                }
                self.degen[i] = !ok0 && !ok1;
            }
        }

        // Bottom-up refit in reverse preorder: each node's left child is `i + 1`
        // (when `i + 1 < end`) and right child is `node_end[i + 1]` (when `< end`).
        // On sequential steps `lo0`/`hi0` were already refitted on the previous step.
        if !sequential {
            for i in (0..n).rev() {
                let end = self.node_end[i] as usize;
                let left = i + 1;
                if left < end {
                    self.lo0[i] = self.lo0[i].min(self.lo0[left]);
                    self.hi0[i] = self.hi0[i].max(self.hi0[left]);
                    self.lo1[i] = self.lo1[i].min(self.lo1[left]);
                    self.hi1[i] = self.hi1[i].max(self.hi1[left]);
                    let right = self.node_end[left] as usize;
                    if right < end {
                        self.lo0[i] = self.lo0[i].min(self.lo0[right]);
                        self.hi0[i] = self.hi0[i].max(self.hi0[right]);
                        self.lo1[i] = self.lo1[i].min(self.lo1[right]);
                        self.hi1[i] = self.hi1[i].max(self.hi1[right]);
                    }
                }
            }
        } else {
            for i in (0..n).rev() {
                let end = self.node_end[i] as usize;
                let left = i + 1;
                if left < end {
                    self.lo1[i] = self.lo1[i].min(self.lo1[left]);
                    self.hi1[i] = self.hi1[i].max(self.hi1[left]);
                    let right = self.node_end[left] as usize;
                    if right < end {
                        self.lo1[i] = self.lo1[i].min(self.lo1[right]);
                        self.hi1[i] = self.hi1[i].max(self.hi1[right]);
                    }
                }
            }
        }
        self.swept_lo = self.lo0[0].min(self.lo1[0]).to_array();
        self.swept_hi = self.hi0[0].max(self.hi1[0]).to_array();
    }

    /// Exact `O(log T)` BVH-accelerated signed distance and outward normal query
    /// at interpolated fraction `alpha in [0, 1]` of the currently refitted
    /// interval, with zero heap allocations.
    pub fn evaluate_sdf_at(&self, p: [f32; 3], alpha: f32) -> ([f32; 3], f32) {
        let n = self.tri_verts.len();
        if n == 0 {
            return ([0.0, 0.0, 1.0], SDF_FAR);
        }
        let a_clamped = alpha.clamp(0.0, 1.0);
        let w0 = 1.0 - a_clamped;
        let pv = Vec3::from(p);

        // Seed tight upper bound by descending greedily toward the nearer child.
        let mut uk = 0usize;
        loop {
            let uend = self.node_end[uk] as usize;
            let left = uk + 1;
            if left >= uend {
                break;
            }
            uk = left;
            let right = self.node_end[left] as usize;
            if right < uend {
                let l_lo = self.lo0[left].lerp(self.lo1[left], a_clamped);
                let l_hi = self.hi0[left].lerp(self.hi1[left], a_clamped);
                let r_lo = self.lo0[right].lerp(self.lo1[right], a_clamped);
                let r_hi = self.hi0[right].lerp(self.hi1[right], a_clamped);
                let da = pv - pv.clamp(l_lo, l_hi);
                let db = pv - pv.clamp(r_lo, r_hi);
                if db.length_squared() < da.length_squared() {
                    uk = right;
                }
            }
        }
        let mut best2 = f32::INFINITY;
        if !self.degen[uk] {
            let ia = self.tri_verts[uk][0] as usize;
            let va0 = self.x0[ia];
            let va1 = self.x1[ia];
            let ua = [
                w0 * va0[0] + a_clamped * va1[0],
                w0 * va0[1] + a_clamped * va1[1],
                w0 * va0[2] + a_clamped * va1[2],
            ];
            best2 = len_sq(sub(p, ua)) * 1.0001 + 1e-12;
        }

        let mut best_i = usize::MAX;
        let mut best_delta = [0.0f32; 3];
        let mut best_feat = Feature::Face;
        let mut k = 0usize;
        while k < n {
            let lo = self.lo0[k].lerp(self.lo1[k], a_clamped);
            let hi = self.hi0[k].lerp(self.hi1[k], a_clamped);
            let eps = 1.0e-6 * (Vec3::ONE + lo.abs().max(hi.abs()));
            let dbox = pv - pv.clamp(lo - eps, hi + eps);
            if dbox.length_squared() >= best2 {
                k = self.node_end[k] as usize;
                continue;
            }
            let cur = k;
            k += 1;
            if self.degen[cur] {
                continue;
            }
            let tri = self.tri_verts[cur];
            let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let a = lerp3(self.x0[ia], self.x1[ia], w0, a_clamped);
            let b = lerp3(self.x0[ib], self.x1[ib], w0, a_clamped);
            let c = lerp3(self.x0[ic], self.x1[ic], w0, a_clamped);
            let (q, _, feat) = closest_point_barycentric(p, a, b, c);
            let d = sub(p, q);
            let d2 = len_sq(d);
            if d2 < best2 {
                best2 = d2;
                best_i = cur;
                best_delta = d;
                best_feat = feat;
            }
        }
        if best_i == usize::MAX {
            return ([0.0, 0.0, 1.0], SDF_FAR);
        }
        let tri = self.tri_verts[best_i];
        let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let a = lerp3(self.x0[ia], self.x1[ia], w0, a_clamped);
        let b = lerp3(self.x0[ib], self.x1[ib], w0, a_clamped);
        let c = lerp3(self.x0[ic], self.x1[ic], w0, a_clamped);
        let face_n = normalize_or(cross(sub(b, a), sub(c, a)), [0.0, 0.0, 1.0]);
        let fn0 = self.face_n0[best_i];
        let fn1 = self.face_n1[best_i];
        let pseudo = match best_feat {
            Feature::Face => face_n,
            Feature::Vertex(slot) => {
                let vi = tri[slot.min(2)] as usize;
                let p0 = normalize_or(self.vert_n0[vi], fn0);
                let p1 = normalize_or(self.vert_n1[vi], fn1);
                normalize_or(lerp3(p0, p1, w0, a_clamped), face_n)
            }
            Feature::Edge(slot) => {
                let eid = self.tri_edges[best_i][slot.min(2)] as usize;
                let e0 = normalize_or(self.edge_n0[eid], fn0);
                let e1 = normalize_or(self.edge_n1[eid], fn1);
                normalize_or(lerp3(e0, e1, w0, a_clamped), face_n)
            }
        };
        let dist = best2.sqrt();
        let side = if dot(best_delta, pseudo) < 0.0 {
            -1.0
        } else {
            1.0
        };
        let normal = if dist > 1.0e-7 {
            normalize_or(scale(best_delta, side), pseudo)
        } else {
            normalize_or(pseudo, [0.0, 0.0, 1.0])
        };
        (normal, side * dist)
    }

    #[inline]
    fn write_fluid_node(&self, i: usize, base: u32, dst: &mut [GpuColliderPrim]) {
        let tri = self.tri_verts[i];
        let eids = self.tri_edges[i];
        let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let fn0 = self.face_n0[i];
        let fn1 = self.face_n1[i];

        let vp0_0 = pack_normal_10(normalize_or(self.vert_n0[ia], fn0));
        let vp1_0 = pack_normal_10(normalize_or(self.vert_n0[ib], fn0));
        let vp2_0 = pack_normal_10(normalize_or(self.vert_n0[ic], fn0));
        let vp0_1 = pack_normal_10(normalize_or(self.vert_n1[ia], fn1));
        let vp1_1 = pack_normal_10(normalize_or(self.vert_n1[ib], fn1));
        let vp2_1 = pack_normal_10(normalize_or(self.vert_n1[ic], fn1));

        let e0_0 = normalize_or(self.edge_n0[eids[0] as usize], fn0);
        let e1_0 = normalize_or(self.edge_n0[eids[1] as usize], fn0);
        let e2_0 = normalize_or(self.edge_n0[eids[2] as usize], fn0);
        let e0_1 = normalize_or(self.edge_n1[eids[0] as usize], fn1);
        let e1_1 = normalize_or(self.edge_n1[eids[1] as usize], fn1);
        let e2_1 = normalize_or(self.edge_n1[eids[2] as usize], fn1);

        let (a0, b0, c0) = (self.x0[ia], self.x0[ib], self.x0[ic]);
        let (a1, b1, c1) = (self.x1[ia], self.x1[ib], self.x1[ic]);
        let end_slot = base + self.node_end[i] * 2;
        let flags = u32::from(self.degen[i]);

        dst[0] = GpuColliderPrim {
            kind_flags: [end_slot, vp0_0, vp1_0, vp2_0],
            p0: self.lo0[i].extend(e2_0[0]).to_array(),
            p1: self.hi0[i].extend(e2_0[1]).to_array(),
            vel_lin: [a0[0], a0[1], a0[2], 0.0],
            vel_ang_adh: [b0[0], b0[1], b0[2], 0.0],
            rotation: [c0[0], c0[1], c0[2], e2_0[2]],
            pivot: [e0_0[0], e0_0[1], e0_0[2], 0.0],
            translation: [e1_0[0], e1_0[1], e1_0[2], 0.0],
        };
        dst[1] = GpuColliderPrim {
            kind_flags: [flags, vp0_1, vp1_1, vp2_1],
            p0: [e0_1[0], e0_1[1], e0_1[2], e2_1[0]],
            p1: [e1_1[0], e1_1[1], e1_1[2], e2_1[1]],
            vel_lin: [a1[0], a1[1], a1[2], 0.0],
            vel_ang_adh: [b1[0], b1[1], b1[2], 0.0],
            rotation: [c1[0], c1[1], c1[2], e2_1[2]],
            pivot: self.lo1[i].extend(0.0).to_array(),
            translation: self.hi1[i].extend(0.0).to_array(),
        };
    }

    /// Packs `2 * node_count` [`GpuColliderPrim`] records for `collider_sdf.wgsl`
    /// (`kind == 6u`) starting at primitive slot `base`.
    pub fn pack_fluid_nodes(&self, base: u32, out: &mut Vec<GpuColliderPrim>) {
        let n = self.tri_verts.len();
        out.clear();
        if n == 0 {
            return;
        }
        out.resize(n * 2, GpuColliderPrim::default());
        const PAR_MIN: usize = 24_576;
        if n >= PAR_MIN {
            let threads = std::thread::available_parallelism()
                .map(|t| t.get().min(8))
                .unwrap_or(1)
                .min(n / 8192)
                .max(1);
            let nodes_per = n.div_ceil(threads);
            std::thread::scope(|scope| {
                for (ci, chunk) in out.chunks_mut(nodes_per * 2).enumerate() {
                    let start = ci * nodes_per;
                    let me = &*self;
                    scope.spawn(move || {
                        let count = chunk.len() / 2;
                        for j in 0..count {
                            me.write_fluid_node(start + j, base, &mut chunk[j * 2..j * 2 + 2]);
                        }
                    });
                }
            });
        } else {
            for i in 0..n {
                self.write_fluid_node(i, base, &mut out[i * 2..i * 2 + 2]);
            }
        }
    }

    /// Number of `f32` words needed in `ba-snow-gpu`'s `lattice` buffer for one
    /// frame-interval header + BVH slot (excluding any optional narrow-band SDF).
    #[inline]
    pub fn snow_slot_floats(&self) -> usize {
        SNOW_DEFORM_HEADER_FLOATS + self.tri_verts.len() * SNOW_DEFORM_NODE_FLOATS
    }

    #[inline]
    fn write_snow_node(&self, i: usize, bounds_dst: &mut [f32], tri_dst: &mut [f32]) {
        let bits = f32::from_bits;
        let tri = self.tri_verts[i];
        let eids = self.tri_edges[i];
        let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let fn0 = self.face_n0[i];
        let fn1 = self.face_n1[i];
        let (a0, b0, c0) = (self.x0[ia], self.x0[ib], self.x0[ic]);
        let (a1, b1, c1) = (self.x1[ia], self.x1[ib], self.x1[ic]);
        let lo0 = self.lo0[i];
        let hi0 = self.hi0[i];
        let lo1 = self.lo1[i];
        let hi1 = self.hi1[i];
        let vp0_0 = pack_normal_10(normalize_or(self.vert_n0[ia], fn0));
        let vp1_0 = pack_normal_10(normalize_or(self.vert_n0[ib], fn0));
        let vp2_0 = pack_normal_10(normalize_or(self.vert_n0[ic], fn0));
        let vp0_1 = pack_normal_10(normalize_or(self.vert_n1[ia], fn1));
        let vp1_1 = pack_normal_10(normalize_or(self.vert_n1[ib], fn1));
        let vp2_1 = pack_normal_10(normalize_or(self.vert_n1[ic], fn1));
        let ep0_0 = pack_normal_10(normalize_or(self.edge_n0[eids[0] as usize], fn0));
        let ep1_0 = pack_normal_10(normalize_or(self.edge_n0[eids[1] as usize], fn0));
        let ep2_0 = pack_normal_10(normalize_or(self.edge_n0[eids[2] as usize], fn0));
        let ep0_1 = pack_normal_10(normalize_or(self.edge_n1[eids[0] as usize], fn1));
        let ep1_1 = pack_normal_10(normalize_or(self.edge_n1[eids[1] as usize], fn1));
        let ep2_1 = pack_normal_10(normalize_or(self.edge_n1[eids[2] as usize], fn1));
        bounds_dst.copy_from_slice(&[
            lo0.x,
            lo0.y,
            lo0.z,
            bits(self.node_end[i]),
            hi0.x,
            hi0.y,
            hi0.z,
            bits(u32::from(self.degen[i])),
            lo1.x,
            lo1.y,
            lo1.z,
            0.0,
            hi1.x,
            hi1.y,
            hi1.z,
            0.0,
        ]);
        tri_dst.copy_from_slice(&[
            a0[0],
            a0[1],
            a0[2],
            bits(vp0_0),
            b0[0],
            b0[1],
            b0[2],
            bits(vp1_0),
            c0[0],
            c0[1],
            c0[2],
            bits(vp2_0),
            a1[0],
            a1[1],
            a1[2],
            bits(vp0_1),
            b1[0],
            b1[1],
            b1[2],
            bits(vp1_1),
            c1[0],
            c1[1],
            c1[2],
            bits(vp2_1),
            bits(ep0_0),
            bits(ep1_0),
            bits(ep2_0),
            bits(ep0_1),
            bits(ep1_1),
            bits(ep2_1),
            bits(self.tri_orig[i]),
            self.max_disp,
        ]);
    }

    /// Packs the 16-float header, `16 * node_count` compact endpoint-AABB
    /// floats, and `32 * node_count` triangle payload floats for
    /// `ba-snow-gpu/shaders/collider.wgsl` (`kind == 6u`).
    pub fn pack_snow_slot(
        &self,
        shell: f32,
        sdf_offset: u32,
        sdf_dims: [u32; 3],
        sdf_voxel: f32,
        out: &mut Vec<f32>,
    ) {
        let n = self.tri_verts.len();
        out.clear();
        out.resize(self.snow_slot_floats(), 0.0);
        let bits = f32::from_bits;
        let flags = u32::from(self.is_open);
        out[..SNOW_DEFORM_HEADER_FLOATS].copy_from_slice(&[
            self.swept_lo[0],
            self.swept_lo[1],
            self.swept_lo[2],
            self.inv_frame_dt,
            self.swept_hi[0],
            self.swept_hi[1],
            self.swept_hi[2],
            self.max_speed,
            bits(n as u32),
            bits(flags),
            shell,
            bits(sdf_offset),
            bits(sdf_dims[0]),
            bits(sdf_dims[1]),
            bits(sdf_dims[2]),
            sdf_voxel,
        ]);
        let body = &mut out[SNOW_DEFORM_HEADER_FLOATS..];
        let (bounds, tris) = body.split_at_mut(n * SNOW_DEFORM_BOUNDS_FLOATS);
        const PAR_MIN: usize = 24_576;
        if n >= PAR_MIN {
            let threads = std::thread::available_parallelism()
                .map(|t| t.get().min(8))
                .unwrap_or(1)
                .min(n / 8192)
                .max(1);
            let nodes_per = n.div_ceil(threads);
            std::thread::scope(|scope| {
                for (ci, (b_chunk, t_chunk)) in bounds
                    .chunks_mut(nodes_per * SNOW_DEFORM_BOUNDS_FLOATS)
                    .zip(tris.chunks_mut(nodes_per * SNOW_DEFORM_TRI_FLOATS))
                    .enumerate()
                {
                    let start = ci * nodes_per;
                    let me = &*self;
                    scope.spawn(move || {
                        let count = b_chunk.len() / SNOW_DEFORM_BOUNDS_FLOATS;
                        for j in 0..count {
                            let bo = j * SNOW_DEFORM_BOUNDS_FLOATS;
                            let to = j * SNOW_DEFORM_TRI_FLOATS;
                            me.write_snow_node(
                                start + j,
                                &mut b_chunk[bo..bo + SNOW_DEFORM_BOUNDS_FLOATS],
                                &mut t_chunk[to..to + SNOW_DEFORM_TRI_FLOATS],
                            );
                        }
                    });
                }
            });
        } else {
            for i in 0..n {
                let bo = i * SNOW_DEFORM_BOUNDS_FLOATS;
                let to = i * SNOW_DEFORM_TRI_FLOATS;
                self.write_snow_node(
                    i,
                    &mut bounds[bo..bo + SNOW_DEFORM_BOUNDS_FLOATS],
                    &mut tris[to..to + SNOW_DEFORM_TRI_FLOATS],
                );
            }
        }
    }
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], w0: f32, w1: f32) -> [f32; 3] {
    [
        w0 * a[0] + w1 * b[0],
        w0 * a[1] + w1 * b[1],
        w0 * a[2] + w1 * b[2],
    ]
}

#[inline]
fn compute_face_and_angles(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> (bool, [f32; 3], [f32; 3]) {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let raw = cross(ab, ac);
    let area2 = len(raw);
    let scale2 = len_sq(ab).max(len_sq(ac)).max(len_sq(sub(c, b)));
    if !area2.is_finite() || area2 <= MIN_TRI_AREA2_REL * scale2 {
        return (false, [0.0; 3], [0.0; 3]);
    }
    let n = scale(raw, 1.0 / area2);
    let ang_a = angle_between(ab, ac);
    let ang_b = angle_between(sub(a, b), sub(c, b));
    let ang_c = angle_between(sub(a, c), sub(b, c));
    (true, n, [ang_a, ang_b, ang_c])
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn accum_pseudo(
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    [ia, ib, ic]: [usize; 3],
    eids: [u32; 3],
    face_out: &mut [f32; 3],
    vert_n: &mut [[f32; 3]],
    edge_n: &mut [[f32; 3]],
) -> bool {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let raw = cross(ab, ac);
    let area2 = len(raw);
    let scale2 = len_sq(ab).max(len_sq(ac)).max(len_sq(sub(c, b)));
    if !area2.is_finite() || area2 <= MIN_TRI_AREA2_REL * scale2 {
        *face_out = [0.0; 3];
        return false;
    }
    let n = scale(raw, 1.0 / area2);
    *face_out = n;
    let ang_a = angle_between(ab, ac);
    let ang_b = angle_between(sub(a, b), sub(c, b));
    let ang_c = angle_between(sub(a, c), sub(b, c));
    vert_n[ia] = add(vert_n[ia], scale(n, ang_a));
    vert_n[ib] = add(vert_n[ib], scale(n, ang_b));
    vert_n[ic] = add(vert_n[ic], scale(n, ang_c));
    for &eid in &eids {
        let e = &mut edge_n[eid as usize];
        *e = add(*e, n);
    }
    true
}
