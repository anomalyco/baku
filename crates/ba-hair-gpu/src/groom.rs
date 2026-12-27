//! Variable-length CSR groom representation, deforming-mesh root binding,
//! XPBD-Cosserat simulation settings, and shared CPU/GPU packed layouts.

use crate::collider::{
    BVH_NONE, Colliders, MeshCollider, closest_point_triangle, query_contact, safe_unit,
};
use crate::{Error, transport};
use bytemuck::{Pod, Zeroable};
use glam::{DQuat, DVec3, Mat3, Quat, Vec3};

/// Number of normalized arc-length bins used for Eulerian clump-center attraction.
pub const CLUMP_BINS: usize = 8;
/// Fixed-point scale for deterministic `atomic<i32>` Eulerian grid accumulation.
pub(crate) const GRID_MASS_SCALE: f32 = 1024.0;
pub(crate) const GRID_POS_SCALE: f32 = 1024.0;
pub(crate) const GRID_VEL_SCALE: f32 = 256.0;
/// Fixed-point scale for deterministic `atomic<i32>` Jacobi capsule-capsule contact deltas.
pub(crate) const CONTACT_DELTA_SCALE: f32 = 64_000_000.0;
/// Fixed-point scale for barycentric-weighted Jacobi contact accumulation.
pub(crate) const CONTACT_WEIGHT_SCALE: f32 = 1024.0;
/// Number of Jacobi segment-segment contact passes per substep when `self_contact` is enabled.
pub(crate) const CONTACT_ITERS: u32 = 12;
pub(crate) const DIAG_WORDS: usize = 12;

/// Rigid-body attachment frame (fast special case for head/prop-mounted hair).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidFrame {
    pub origin: [f32; 3],
    /// Unit quaternion `[x, y, z, w]`.
    pub rotation: [f32; 4],
}

impl Default for RigidFrame {
    fn default() -> Self {
        Self {
            origin: [0.0; 3],
            rotation: Quat::IDENTITY.to_array(),
        }
    }
}

impl RigidFrame {
    pub fn validate(&self) -> Result<(), Error> {
        let q = Quat::from_array(self.rotation);
        if !self.origin.iter().all(|v| v.is_finite())
            || !q.is_finite()
            || (q.length_squared() - 1.0).abs() > 1e-2
        {
            return Err(Error::Invalid("invalid rigid frame"));
        }
        Ok(())
    }

    pub fn quat(&self) -> Quat {
        Quat::from_array(self.rotation).normalize()
    }

    pub fn world_point(&self, local: [f32; 3]) -> [f32; 3] {
        (self.quat() * Vec3::from(local) + Vec3::from(self.origin)).to_array()
    }

    pub fn local_point(&self, world: [f32; 3]) -> [f32; 3] {
        (self.quat().conjugate() * (Vec3::from(world) - Vec3::from(self.origin))).to_array()
    }
}

/// Deforming triangle mesh used for strand-root attachment (scalp, skinned
/// creature body, garment collar) and child-strand scattering.
#[derive(Clone, Debug)]
pub struct SkinMesh {
    pub positions: Vec<[f32; 3]>,
    /// Optional previous-frame vertex positions for skin velocity. Empty = stationary.
    pub prev_positions: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    /// Optional per-vertex UV coordinates for tangent-frame stability and Cycles UV propagation.
    pub uvs: Vec<[f32; 2]>,
}

impl SkinMesh {
    pub fn new(positions: Vec<[f32; 3]>, triangles: Vec<[u32; 3]>) -> Result<Self, Error> {
        let m = Self {
            positions,
            prev_positions: Vec::new(),
            triangles,
            uvs: Vec::new(),
        };
        m.validate()?;
        Ok(m)
    }

    pub fn with_uvs(mut self, uvs: Vec<[f32; 2]>) -> Result<Self, Error> {
        self.uvs = uvs;
        self.validate()?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), Error> {
        if self.positions.is_empty() || self.triangles.is_empty() {
            return Err(Error::Invalid("skin mesh must have vertices and triangles"));
        }
        if !self.prev_positions.is_empty() && self.prev_positions.len() != self.positions.len() {
            return Err(Error::Invalid("skin mesh prev_positions length mismatch"));
        }
        if !self.uvs.is_empty() && self.uvs.len() != self.positions.len() {
            return Err(Error::Invalid("skin mesh uvs length mismatch"));
        }
        if self
            .positions
            .iter()
            .chain(&self.prev_positions)
            .flatten()
            .any(|v| !v.is_finite())
            || self.uvs.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(Error::Invalid("non-finite skin mesh attribute"));
        }
        let n = self.positions.len();
        for &[a, b, c] in &self.triangles {
            if (a as usize) >= n || (b as usize) >= n || (c as usize) >= n {
                return Err(Error::Invalid("skin mesh triangle index out of bounds"));
            }
        }
        Ok(())
    }

    /// Shift `positions` into `prev_positions` and install deformed `next` vertices.
    pub fn advance_positions(&mut self, next: &[[f32; 3]]) -> Result<(), Error> {
        if next.len() != self.positions.len() || next.iter().flatten().any(|v| !v.is_finite()) {
            return Err(Error::Invalid("invalid deformed skin mesh positions"));
        }
        self.prev_positions.clear();
        self.prev_positions.extend_from_slice(&self.positions);
        self.positions.copy_from_slice(next);
        Ok(())
    }

    /// Orthonormal Darboux tangent frame `[T, B, N]` of triangle `tri_idx` for a given vertex slice.
    pub fn triangle_frame_in(&self, verts: &[[f32; 3]], tri_idx: usize) -> (Vec3, Quat) {
        let [i0, i1, i2] = self.triangles[tri_idx];
        let p0 = Vec3::from(verts[i0 as usize]);
        let p1 = Vec3::from(verts[i1 as usize]);
        let p2 = Vec3::from(verts[i2 as usize]);
        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let n = safe_unit(e1.cross(e2), Vec3::Z);
        let mut t = Vec3::ZERO;
        if !self.uvs.is_empty() {
            let uv0 = self.uvs[i0 as usize];
            let uv1 = self.uvs[i1 as usize];
            let uv2 = self.uvs[i2 as usize];
            let du1 = uv1[0] - uv0[0];
            let dv1 = uv1[1] - uv0[1];
            let du2 = uv2[0] - uv0[0];
            let dv2 = uv2[1] - uv0[1];
            let det = du1 * dv2 - du2 * dv1;
            if det.abs() > 1e-10 {
                let raw = (e1 * dv2 - e2 * dv1) / det;
                t = raw - n * raw.dot(n);
            }
        }
        if t.length_squared() < 1e-14 {
            t = e1 - n * e1.dot(n);
        }
        if t.length_squared() < 1e-14 {
            t = e2 - n * e2.dot(n);
        }
        let t = if t.length_squared() > 1e-14 {
            t.normalize()
        } else {
            let alt = if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
            (alt - n * alt.dot(n)).normalize()
        };
        let b = n.cross(t).normalize();
        let q = Quat::from_mat3(&Mat3::from_cols(t, b, n)).normalize();
        (n, q)
    }

    /// Evaluate `(position, tangent_frame)` at barycentric `(u, v)` (`w = 1 - u - v`).
    pub fn eval_bary_in(&self, verts: &[[f32; 3]], tri_idx: usize, u: f32, v: f32) -> (Vec3, Quat) {
        let [i0, i1, i2] = self.triangles[tri_idx];
        let w = 1.0 - u - v;
        let p = Vec3::from(verts[i0 as usize]) * w
            + Vec3::from(verts[i1 as usize]) * u
            + Vec3::from(verts[i2 as usize]) * v;
        let (_, q) = self.triangle_frame_in(verts, tri_idx);
        (p, q)
    }

    /// Evaluate interpolated UV at `(tri_idx, u, v)` (returns `[0, 0]` if no UVs are set).
    pub fn eval_uv(&self, tri_idx: usize, u: f32, v: f32) -> [f32; 2] {
        if self.uvs.is_empty() {
            return [0.0, 0.0];
        }
        let [i0, i1, i2] = self.triangles[tri_idx];
        let w = 1.0 - u - v;
        let a = self.uvs[i0 as usize];
        let b = self.uvs[i1 as usize];
        let c = self.uvs[i2 as usize];
        [
            w * a[0] + u * b[0] + v * c[0],
            w * a[1] + u * b[1] + v * c[1],
        ]
    }
}

/// Barycentric attachment of a strand root to a deforming triangle mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceBinding {
    pub tri_idx: u32,
    /// Barycentric `(u, v)` with `w = 1 - u - v`, `p = w*v0 + u*v1 + v*v2`.
    pub bary: [f32; 2],
    /// Signed offset along the triangle normal at bind time (metres).
    pub normal_offset: f32,
    /// Local quaternion `[x, y, z, w]` mapping skin triangle tangent frame to the
    /// strand's rest root Darboux frame (`q_skin_rest^* * q_root_rest`).
    pub rest_tangent_frame: [f32; 4],
}

impl SurfaceBinding {
    /// Evaluate `(world_pos, world_root_frame)` on the given vertex array of `skin`.
    pub fn eval_in(&self, skin: &SkinMesh, verts: &[[f32; 3]]) -> (Vec3, Quat) {
        let (p, q_skin) = skin.eval_bary_in(verts, self.tri_idx as usize, self.bary[0], self.bary[1]);
        let n = q_skin * Vec3::Z;
        let q_rel = Quat::from_array(self.rest_tangent_frame).normalize();
        (p + n * self.normal_offset, (q_skin * q_rel).normalize())
    }

    /// Evaluate `(world_pos, world_root_frame, skin_velocity)` on `skin`.
    pub fn eval(&self, skin: &SkinMesh, dt: f32) -> (Vec3, Quat, Vec3) {
        let (p1, q1) = self.eval_in(skin, &skin.positions);
        let vel = if skin.prev_positions.is_empty() || dt <= 0.0 {
            Vec3::ZERO
        } else {
            let (p0, _) = self.eval_in(skin, &skin.prev_positions);
            (p1 - p0) / dt
        };
        (p1, q1, vel)
    }
}

/// Per-strand root attachment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RootBinding {
    /// Attached to the single [`RigidFrame`] passed in [`StepInput`].
    Rigid {
        local_pos: [f32; 3],
        /// Rest root frame relative to the rigid frame (`[x, y, z, w]`).
        rest_frame: [f32; 4],
    },
    /// Attached to a triangle of a deforming [`SkinMesh`].
    Surface(SurfaceBinding),
}

/// Variable-length CSR groom of hair and/or fur guide strands.
/// Zero arbitrary caps on strand count or segment count (each strand needs `>= 2` points).
#[derive(Clone, Debug)]
pub struct Groom {
    /// CSR offsets of length `strand_count + 1`, starting at `0` and ending at `points.len()`.
    pub offsets: Vec<u32>,
    /// Rest-pose 3D points (in rigid-local space for `Rigid` bindings, or world space at bind time).
    pub points: Vec<[f32; 3]>,
    /// Per-point radius in metres (supports root-to-tip taper).
    pub radii: Vec<f32>,
    /// Optional per-edge intrinsic axial roll in radians (length `edge_count()` or empty).
    pub roll: Vec<f32>,
    /// Per-strand root binding (length `strand_count()`).
    pub bindings: Vec<RootBinding>,
    /// Optional per-strand clump group ID (length `strand_count()` or empty).
    pub clump_ids: Vec<u32>,
    /// Optional per-strand parting region ID (length `strand_count()` or empty).
    pub part_ids: Vec<u32>,
    /// Optional per-strand bend/twist/root stiffness multiplier (length `strand_count()` or empty).
    pub stiffness_scale: Vec<f32>,
    /// Optional per-strand physical fibre multiplicity for drag & density (empty = 1.0).
    pub population: Vec<f32>,
    /// Optional per-edge intrinsic zero-gravity Darboux rotation vector (radians, in the
    /// preceding edge's material frame; length `edge_count()` or empty). Populated by
    /// [`Groom::rest_shape_from_styled`] for exact inverse-gravity equilibrium.
    pub rest_darboux: Vec<[f32; 3]>,
}

impl Groom {
    /// Construct a groom with rigid-frame root bindings and a uniform root-to-tip radius taper.
    pub fn new(
        offsets: Vec<u32>,
        points: Vec<[f32; 3]>,
        radii: Vec<f32>,
    ) -> Result<Self, Error> {
        let mut g = Self {
            offsets,
            points,
            radii,
            roll: Vec::new(),
            bindings: Vec::new(),
            clump_ids: Vec::new(),
            part_ids: Vec::new(),
            stiffness_scale: Vec::new(),
            population: Vec::new(),
            rest_darboux: Vec::new(),
        };
        g.validate_topology()?;
        g.bindings = (0..g.strand_count())
            .map(|s| {
                let start = g.offsets[s] as usize;
                let p0 = Vec3::from(g.points[start]);
                let p1 = Vec3::from(g.points[start + 1]);
                let t0 = safe_unit(p1 - p0, Vec3::NEG_Z);
                let q0 = transport(Quat::IDENTITY, t0);
                RootBinding::Rigid {
                    local_pos: p0.to_array(),
                    rest_frame: q0.to_array(),
                }
            })
            .collect();
        g.validate()?;
        Ok(g)
    }

    /// Construct a groom from a slice of variable-length strands with tapered radii.
    pub fn from_strands(
        strands: &[Vec<[f32; 3]>],
        root_radius: f32,
        tip_radius: f32,
    ) -> Result<Self, Error> {
        let mut offsets = Vec::with_capacity(strands.len() + 1);
        let mut points = Vec::new();
        let mut radii = Vec::new();
        offsets.push(0);
        for s in strands {
            let n = s.len();
            if n < 2 {
                return Err(Error::Invalid("each strand needs at least 2 points"));
            }
            for (i, &p) in s.iter().enumerate() {
                let u = i as f32 / (n - 1) as f32;
                points.push(p);
                radii.push(root_radius + (tip_radius - root_radius) * u);
            }
            let end = u32::try_from(points.len())
                .map_err(|_| Error::Invalid("groom point count overflow"))?;
            offsets.push(end);
        }
        Self::new(offsets, points, radii)
    }

    pub fn strand_count(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    pub fn point_count(&self) -> usize {
        self.points.len()
    }

    pub fn edge_count(&self) -> usize {
        self.points.len().saturating_sub(self.strand_count())
    }

    pub fn strand_points(&self, s: usize) -> &[[f32; 3]] {
        &self.points[self.offsets[s] as usize..self.offsets[s + 1] as usize]
    }

    pub fn max_strand_len(&self) -> usize {
        self.offsets
            .windows(2)
            .map(|w| (w[1] - w[0]) as usize)
            .max()
            .unwrap_or(0)
    }

    pub fn has_surface_bindings(&self) -> bool {
        self.bindings
            .iter()
            .any(|b| matches!(b, RootBinding::Surface(_)))
    }

    fn validate_topology(&self) -> Result<(), Error> {
        if self.offsets.len() < 2 || self.offsets[0] != 0 {
            return Err(Error::Invalid("groom offsets must start at 0 with >= 1 strand"));
        }
        if *self.offsets.last().unwrap() as usize != self.points.len() {
            return Err(Error::Invalid("groom offsets tail must equal point count"));
        }
        if self.radii.len() != self.points.len() {
            return Err(Error::Invalid("groom radii length must equal point count"));
        }
        if self.points.iter().flatten().any(|v| !v.is_finite()) {
            return Err(Error::Invalid("non-finite groom point"));
        }
        if self.radii.iter().any(|&r| !r.is_finite() || r <= 0.0) {
            return Err(Error::Invalid("groom radii must be finite and positive"));
        }
        for w in self.offsets.windows(2) {
            if w[1] < w[0] || w[1] - w[0] < 2 {
                return Err(Error::Invalid("each strand needs at least 2 points"));
            }
            let pts = &self.points[w[0] as usize..w[1] as usize];
            for e in pts.windows(2) {
                let d = Vec3::from(e[1]).distance(Vec3::from(e[0]));
                if !d.is_finite() || d <= 1e-7 {
                    return Err(Error::Invalid("degenerate zero-length strand segment"));
                }
            }
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<(), Error> {
        self.validate_topology()?;
        let ns = self.strand_count();
        if self.bindings.len() != ns {
            return Err(Error::Invalid("groom bindings length mismatch"));
        }
        for b in &self.bindings {
            match b {
                RootBinding::Rigid {
                    local_pos,
                    rest_frame,
                } => {
                    let q = Quat::from_array(*rest_frame);
                    if !local_pos.iter().all(|v| v.is_finite())
                        || !q.is_finite()
                        || (q.length_squared() - 1.0).abs() > 1e-2
                    {
                        return Err(Error::Invalid("invalid rigid root binding"));
                    }
                }
                RootBinding::Surface(sb) => {
                    let q = Quat::from_array(sb.rest_tangent_frame);
                    if !sb.bary.iter().all(|v| v.is_finite())
                        || !sb.normal_offset.is_finite()
                        || !q.is_finite()
                        || (q.length_squared() - 1.0).abs() > 1e-2
                    {
                        return Err(Error::Invalid("invalid surface root binding"));
                    }
                }
            }
        }
        if !self.roll.is_empty()
            && (self.roll.len() != self.edge_count() || self.roll.iter().any(|r| !r.is_finite()))
        {
            return Err(Error::Invalid("invalid groom roll array"));
        }
        if !self.clump_ids.is_empty() && self.clump_ids.len() != ns {
            return Err(Error::Invalid("groom clump_ids length mismatch"));
        }
        if !self.part_ids.is_empty() && self.part_ids.len() != ns {
            return Err(Error::Invalid("groom part_ids length mismatch"));
        }
        if !self.stiffness_scale.is_empty()
            && (self.stiffness_scale.len() != ns
                || self.stiffness_scale.iter().any(|&v| !v.is_finite() || v < 0.0))
        {
            return Err(Error::Invalid("invalid groom stiffness_scale"));
        }
        if !self.population.is_empty()
            && (self.population.len() != ns
                || self.population.iter().any(|&v| !v.is_finite() || v <= 0.0))
        {
            return Err(Error::Invalid("invalid groom population"));
        }
        if !self.rest_darboux.is_empty()
            && (self.rest_darboux.len() != self.edge_count()
                || self.rest_darboux.iter().flatten().any(|v| !v.is_finite()))
        {
            return Err(Error::Invalid("invalid groom rest_darboux"));
        }
        Ok(())
    }

    /// Compute and store the exact intrinsic zero-gravity Darboux rotation vectors
    /// `theta0 = theta_styled - C^{-1} (q_{e-1}^* M_gravity)` by backward moment
    /// integration from tip to root, so that the styled pose is in exact static
    /// equilibrium under `settings.gravity` (both bending and twist).
    pub fn rest_shape_from_styled(
        &mut self,
        settings: &GroomSettings,
        initial_rigid: RigidFrame,
        initial_skin: Option<&SkinMesh>,
    ) -> Result<(), Error> {
        self.rest_shape_from_styled_inner(settings, initial_rigid, initial_skin, None)
    }

    /// Contact-aware inverse-gravity rest shape: solves for unilateral (pushing-only,
    /// `lambda_i >= 0`) support forces at styled nodes resting on `colliders` (e.g.
    /// shoulders, collar, scalp) that minimize the complementary bending+twist energy
    /// `0.5 * sum_e M_e^T C_e^{-1} M_e`, keeping the styled pose in exact static
    /// equilibrium without inventing huge rest-bend spikes where a surface carried the hair.
    pub fn rest_shape_from_styled_supported(
        &mut self,
        settings: &GroomSettings,
        initial_rigid: RigidFrame,
        initial_skin: Option<&SkinMesh>,
        colliders: &Colliders,
    ) -> Result<(), Error> {
        colliders.validate()?;
        let col = if colliders.is_empty() {
            None
        } else {
            Some(colliders)
        };
        self.rest_shape_from_styled_inner(settings, initial_rigid, initial_skin, col)
    }

    fn rest_shape_from_styled_inner(
        &mut self,
        settings: &GroomSettings,
        initial_rigid: RigidFrame,
        initial_skin: Option<&SkinMesh>,
        colliders: Option<&Colliders>,
    ) -> Result<(), Error> {
        let mut cfg = *settings;
        cfg.gravity_compensation = true;
        self.rest_darboux.clear();
        let (compiled, _) =
            compile_groom_with_colliders(self, &cfg, initial_rigid, initial_skin, colliders)?;
        let mut out = Vec::with_capacity(self.edge_count());
        for st in &compiled.strands {
            let start = st.offset as usize;
            let len = st.len as usize;
            for e in 0..len - 1 {
                let o = compiled.rest[start + e].omega0;
                out.push([o[0], o[1], o[2]]);
            }
        }
        self.rest_darboux = out;
        Ok(())
    }

    /// Bind every strand root to its closest triangle on `skin` (BVH-accelerated),
    /// recording `(tri_idx, bary_u, bary_v, normal_offset, rest_tangent_frame)`.
    pub fn bind_to_mesh(&mut self, skin: &SkinMesh) -> Result<(), Error> {
        skin.validate()?;
        let accel = MeshCollider::new(skin.positions.clone(), skin.triangles.clone(), true)?;
        let ns = self.strand_count();
        let mut bindings = Vec::with_capacity(ns);
        for s in 0..ns {
            let start = self.offsets[s] as usize;
            let root = Vec3::from(self.points[start]);
            let next = Vec3::from(self.points[start + 1]);
            let (tri_idx, u, v, closest) = find_closest_triangle(&accel, root);
            let (n, q_skin) = skin.triangle_frame_in(&skin.positions, tri_idx as usize);
            let normal_offset = (root - closest).dot(n);
            let t0 = safe_unit(next - root, n);
            let q_root = transport(q_skin, t0);
            let q_rel = (q_skin.conjugate() * q_root).normalize();
            bindings.push(RootBinding::Surface(SurfaceBinding {
                tri_idx,
                bary: [u, v],
                normal_offset,
                rest_tangent_frame: q_rel.to_array(),
            }));
        }
        self.bindings = bindings;
        Ok(())
    }
}

fn aabb_dist2(lo: [f32; 3], hi: [f32; 3], p: Vec3) -> f32 {
    let dx = (lo[0] - p.x).max(0.0).max(p.x - hi[0]);
    let dy = (lo[1] - p.y).max(0.0).max(p.y - hi[1]);
    let dz = (lo[2] - p.z).max(0.0).max(p.z - hi[2]);
    dx * dx + dy * dy + dz * dz
}

fn find_closest_triangle(accel: &MeshCollider, p: Vec3) -> (u32, f32, f32, Vec3) {
    let mut best_d2 = f32::INFINITY;
    let mut best = (0u32, 0.0f32, 0.0f32, Vec3::ZERO);
    let mut idx = 0u32;
    while idx != BVH_NONE {
        let node = &accel.nodes[idx as usize];
        if aabb_dist2(node.lo, node.hi, p) >= best_d2 {
            idx = node.escape;
            continue;
        }
        if node.tri == BVH_NONE {
            idx += 1;
            continue;
        }
        let ti = node.tri;
        idx = node.escape;
        let [i0, i1, i2] = accel.triangles[ti as usize];
        let a = Vec3::from(accel.positions[i0 as usize]);
        let b = Vec3::from(accel.positions[i1 as usize]);
        let c = Vec3::from(accel.positions[i2 as usize]);
        let (q, _w, u, v) = closest_point_triangle(p, a, b, c);
        let d2 = p.distance_squared(q);
        if d2 < best_d2 {
            best_d2 = d2;
            best = (ti, u, v, q);
        }
    }
    best
}

/// Eulerian 3D spatial-hash strand-strand interaction (FLIP/MPM-style coupling).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InteractionParams {
    /// Spatial hash cell size in metres.
    pub cell_size: f32,
    /// Power-of-two bucket count; `0` auto-sizes from groom point count.
    pub grid_buckets: u32,
    /// Volume preservation / density-gradient repulsion acceleration scale (m/s² per unit excess).
    pub repulsion: f32,
    /// Local density threshold (in population-weighted points per cell) before repulsion acts.
    pub target_density: f32,
    /// Inter-strand velocity friction / PIC blending rate (s⁻¹).
    pub friction: f32,
    /// Attraction rate (s⁻²) toward the same `clump_id` centroid along normalized arc length.
    pub clump: f32,
    /// Wet/snow cohesion: short-range attraction toward local cell center of mass (s⁻²).
    pub cohesion: f32,
    /// Enable solid segment-segment (capsule-capsule) unilateral non-penetration contact
    /// with swept crossing prevention and static/kinetic Coulomb friction.
    pub self_contact: bool,
    /// Minimum effective capsule contact radius in metres for `self_contact` (`0.0` uses
    /// each point's physical `radius`; `> 0.0` uses `radius.max(contact_radius)` for
    /// guide-bundle thickness without stiffening `EI`).
    pub contact_radius: f32,
}

impl Default for InteractionParams {
    fn default() -> Self {
        Self {
            cell_size: 0.015,
            grid_buckets: 0,
            repulsion: 0.0,
            target_density: 1.0,
            friction: 0.0,
            clump: 0.0,
            cohesion: 0.0,
            self_contact: false,
            contact_radius: 0.0,
        }
    }
}

impl InteractionParams {
    pub fn has_eulerian(&self) -> bool {
        self.repulsion > 0.0 || self.friction > 0.0 || self.clump > 0.0 || self.cohesion > 0.0
    }

    pub fn is_active(&self) -> bool {
        self.has_eulerian() || self.self_contact
    }

    pub fn resolved_buckets(&self, point_count: usize) -> u32 {
        if self.grid_buckets > 0 {
            self.grid_buckets.max(64).next_power_of_two()
        } else {
            let want = point_count.saturating_mul(2).max(4096);
            u32::try_from(want)
                .unwrap_or(1 << 22)
                .next_power_of_two()
                .max(4096)
        }
    }

    pub fn validate(&self) -> Result<(), Error> {
        if !self.cell_size.is_finite()
            || self.cell_size <= 1e-5
            || !self.repulsion.is_finite()
            || self.repulsion < 0.0
            || !self.target_density.is_finite()
            || self.target_density < 0.0
            || !self.friction.is_finite()
            || self.friction < 0.0
            || !self.clump.is_finite()
            || self.clump < 0.0
            || !self.cohesion.is_finite()
            || self.cohesion < 0.0
            || !self.contact_radius.is_finite()
            || self.contact_radius < 0.0
        {
            return Err(Error::Invalid("invalid strand interaction parameters"));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ForceFieldKind {
    Directional = 0,
    Point = 1,
    Vortex = 2,
}

/// External force field evaluated in world space (acceleration in m/s²).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForceField {
    pub kind: ForceFieldKind,
    pub position: [f32; 3],
    pub direction: [f32; 3],
    pub strength: f32,
    /// Falloff radius in metres; `0.0` means unbounded.
    pub radius: f32,
}

impl ForceField {
    pub fn validate(&self) -> Result<(), Error> {
        if self.position.iter().chain(&self.direction).any(|v| !v.is_finite())
            || !self.strength.is_finite()
            || !self.radius.is_finite()
            || self.radius < 0.0
        {
            return Err(Error::Invalid("invalid force field"));
        }
        Ok(())
    }

    pub fn eval(&self, p: Vec3) -> Vec3 {
        let pos = Vec3::from(self.position);
        let dir = safe_unit(Vec3::from(self.direction), Vec3::Z);
        let d = p - pos;
        let dist = d.length();
        let falloff = if self.radius > 0.0 {
            (1.0 - dist / self.radius).max(0.0)
        } else {
            1.0
        };
        if falloff <= 0.0 {
            return Vec3::ZERO;
        }
        match self.kind {
            ForceFieldKind::Directional => dir * (self.strength * falloff),
            ForceFieldKind::Point => {
                let r = safe_unit(-d, Vec3::ZERO);
                r * (self.strength * falloff)
            }
            ForceFieldKind::Vortex => {
                let tang = safe_unit(dir.cross(d), Vec3::ZERO);
                tang * (self.strength * falloff)
            }
        }
    }
}

/// XPBD-Cosserat hair & fur simulation settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroomSettings {
    pub fps: f32,
    pub substeps: u32,
    pub iterations: u32,
    pub gravity: [f32; 3],
    pub wind: [f32; 3],
    /// 3D divergence-free curl-noise wind amplitude (m/s).
    pub wind_turbulence: f32,
    /// Spatial frequency of curl-noise wind (1/m).
    pub wind_frequency: f32,
    /// Temporal speed of curl-noise wind (rad/s).
    pub wind_speed: f32,
    /// XPBD Cosserat Darboux bend compliance (`0` = maximally stiff, larger = softer).
    pub bend_compliance: f32,
    /// XPBD Cosserat Darboux twist compliance (`0` = maximally stiff, larger = softer).
    pub twist_compliance: f32,
    /// Root-normal / groomed growth-direction angular stiffness in `[0, 1]`.
    /// `0` = free swivel, `1` = stiffly aligned to the local skin/rigid tangent frame.
    pub root_stiffness: f32,
    /// Tip-to-root stiffness ratio (`<= 1` gives stiff roots and supple tips).
    pub stiffness_taper: f32,
    /// Linear viscous velocity damping rate (s⁻¹).
    pub damping: f32,
    /// Angular viscous damping rate (s⁻¹).
    pub angular_damping: f32,
    /// Air density (kg/m³).
    pub air_density: f32,
    /// Anisotropic drag coefficient normal to the strand tangent.
    pub normal_drag: f32,
    /// Anisotropic drag coefficient parallel to the strand tangent.
    pub tangent_drag: f32,
    /// Fibre mass density (kg/m³).
    pub density: f32,
    /// Extra collision margin added to each point's strand radius (m).
    pub margin: f32,
    /// Static Coulomb friction coefficient.
    pub static_friction: f32,
    /// Kinetic Coulomb friction coefficient (`<= static_friction`).
    pub kinetic_friction: f32,
    /// Physical fibre Young's modulus `E` in Pascals (e.g. `3e9` for human keratin hair;
    /// `EI = E * pi * r^4 / 4`). When `0.0`, derived cleanly from `bend_compliance`
    /// such that the default `bend_compliance = 2e-3` equals `3.0e9` Pa.
    pub young_modulus: f32,
    /// Fibre Poisson's ratio in `[0, 0.5)` (`GJ = EI / (1 + poisson)`).
    pub poisson: f32,
    /// When `true`, compute exact inverse-gravity intrinsic Darboux curvature from the
    /// styled rest pose so curls and haircuts hold equilibrium under `styled_gravity`.
    pub gravity_compensation: bool,
    /// Gravity vector (m/s²) in the **rest-pose styling frame** (the frame of
    /// [`Groom::points`]: rigid-local for [`RootBinding::Rigid`], or bind-pose world for
    /// [`RootBinding::Surface`]) used when `gravity_compensation` is `true`.
    ///
    /// `[0.0, 0.0, 0.0]` (default) uses standard rest-pose `-Z` gravity with magnitude
    /// `|gravity|` (or `9.80665` m/s² when `gravity == [0, 0, 0]`), so inverse-gravity
    /// curvature is computed once in the styling frame and never re-zeroed when the
    /// head/body rotates. If [`Groom::points`] are already pre-rotated into a tilted
    /// world pose with an identity rigid frame, pass `R_head * [0, 0, -g]`.
    pub styled_gravity: [f32; 3],
    /// Strand-strand Eulerian + capsule-capsule contact interaction parameters.
    pub interaction: InteractionParams,
}

impl Default for GroomSettings {
    fn default() -> Self {
        Self {
            fps: 24.0,
            substeps: 8,
            iterations: 6,
            gravity: [0.0, 0.0, -9.81],
            wind: [0.0; 3],
            wind_turbulence: 0.0,
            wind_frequency: 2.5,
            wind_speed: 3.0,
            bend_compliance: 2e-3,
            twist_compliance: 2e-3,
            root_stiffness: 0.35,
            stiffness_taper: 0.35,
            damping: 1.5,
            angular_damping: 2.5,
            air_density: 1.2,
            normal_drag: 1.2,
            tangent_drag: 0.06,
            density: 1300.0,
            margin: 0.001,
            static_friction: 0.35,
            kinetic_friction: 0.22,
            young_modulus: 0.0,
            poisson: 0.35,
            gravity_compensation: false,
            styled_gravity: [0.0; 3],
            interaction: InteractionParams::default(),
        }
    }
}

/// Map a legacy dimensionless `bend_compliance` / `twist_compliance` to an effective
/// Young's modulus (Pa) so default `2e-3` corresponds to `3.0 GPa` human keratin.
#[inline]
fn compliance_to_young(compliance: f32) -> f64 {
    if compliance <= 0.0 {
        3.0e12
    } else {
        (6.0e6 / f64::from(compliance)).min(3.0e12)
    }
}

impl GroomSettings {
    /// Effective bending Young's modulus in Pascals.
    #[inline]
    pub fn effective_young_bend(&self) -> f64 {
        if self.young_modulus > 0.0 {
            f64::from(self.young_modulus)
        } else {
            compliance_to_young(self.bend_compliance)
        }
    }

    /// Effective torsional Young's modulus in Pascals (`GJ = E_t * I / (1 + poisson)`).
    #[inline]
    pub fn effective_young_twist(&self) -> f64 {
        if self.young_modulus > 0.0 {
            f64::from(self.young_modulus)
        } else {
            compliance_to_young(self.twist_compliance)
        }
    }

    /// Resolved gravity vector (m/s²) in the rest-pose styling frame used by
    /// inverse-gravity compensation.
    #[inline]
    pub fn effective_styled_gravity(&self) -> [f32; 3] {
        if self.styled_gravity != [0.0, 0.0, 0.0] {
            self.styled_gravity
        } else {
            let g_mag = Vec3::from(self.gravity).length();
            [0.0, 0.0, if g_mag > 0.0 { -g_mag } else { -9.80665 }]
        }
    }

    pub fn validate(&self) -> Result<(), Error> {
        if !self.fps.is_finite()
            || self.fps <= 0.0
            || self.substeps == 0
            || self.iterations == 0
            || self
                .gravity
                .iter()
                .chain(&self.styled_gravity)
                .chain(&self.wind)
                .any(|v| !v.is_finite())
            || !self.wind_turbulence.is_finite()
            || self.wind_turbulence < 0.0
            || !self.wind_frequency.is_finite()
            || self.wind_frequency < 0.0
            || !self.wind_speed.is_finite()
            || !self.bend_compliance.is_finite()
            || self.bend_compliance < 0.0
            || !self.twist_compliance.is_finite()
            || self.twist_compliance < 0.0
            || !self.root_stiffness.is_finite()
            || !(0.0..=1.0).contains(&self.root_stiffness)
            || !self.stiffness_taper.is_finite()
            || self.stiffness_taper < 0.0
            || !self.damping.is_finite()
            || self.damping < 0.0
            || !self.angular_damping.is_finite()
            || self.angular_damping < 0.0
            || !self.air_density.is_finite()
            || self.air_density < 0.0
            || !self.normal_drag.is_finite()
            || self.normal_drag < 0.0
            || !self.tangent_drag.is_finite()
            || self.tangent_drag < 0.0
            || !self.density.is_finite()
            || self.density <= 0.0
            || !self.margin.is_finite()
            || self.margin < 0.0
            || !self.static_friction.is_finite()
            || self.static_friction < 0.0
            || !self.kinetic_friction.is_finite()
            || self.kinetic_friction < 0.0
            || self.kinetic_friction > self.static_friction + 1e-6
            || !self.young_modulus.is_finite()
            || self.young_modulus < 0.0
            || !self.poisson.is_finite()
            || !(0.0..0.5).contains(&self.poisson)
        {
            return Err(Error::Invalid("invalid groom simulation settings"));
        }
        self.interaction.validate()
    }
}

/// Per-frame inputs to [`crate::CpuGroomSolver::step`] and [`crate::GroomSolver::step`].
#[derive(Clone, Debug)]
pub struct StepInput<'a> {
    /// Current rigid frame (used for strands with [`RootBinding::Rigid`]).
    pub rigid: RigidFrame,
    /// Current deforming skin mesh (required if any strand has [`RootBinding::Surface`]).
    pub skin: Option<&'a SkinMesh>,
    /// World-space colliders for this frame.
    pub colliders: &'a Colliders,
    /// Optional external force fields.
    pub force_fields: &'a [ForceField],
    /// Optional wind override for this frame (`None` uses `GroomSettings::wind`).
    pub wind: Option<[f32; 3]>,
    /// Optional per-strand world-space root pose overrides (length `strand_count` or empty).
    /// When non-empty, supersedes `rigid` and `skin` bindings for this step (used e.g. by
    /// `Character.bake` when each guide root follows an evaluated actor curve directly).
    pub root_frames: &'a [RigidFrame],
}

impl<'a> StepInput<'a> {
    pub fn new(colliders: &'a Colliders) -> Self {
        Self {
            rigid: RigidFrame::default(),
            skin: None,
            colliders,
            force_fields: &[],
            wind: None,
            root_frames: &[],
        }
    }
}

/// Parameters for the one-shot quasi-static equilibrium settler.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SettleParams {
    pub max_steps: u32,
    pub substeps: u32,
    pub iterations: u32,
    pub dt: f32,
    /// Heavy viscous damping rate (s⁻¹) for quasi-static settling.
    pub damping: f32,
    /// Stop once peak per-step particle displacement falls below this value (metres).
    pub tolerance: f32,
    /// Zero velocities between steps (pure quasi-static / kinetic-damped descent) for
    /// monotone energy decay and zero overshoot.
    pub velocity_reset: bool,
}

impl Default for SettleParams {
    fn default() -> Self {
        Self {
            max_steps: 1000,
            substeps: 4,
            iterations: 8,
            dt: 1.0 / 30.0,
            damping: 10.0,
            tolerance: 3e-5,
            velocity_reset: false,
        }
    }
}

impl SettleParams {
    pub fn validate(&self) -> Result<(), Error> {
        if self.max_steps == 0
            || self.substeps == 0
            || self.iterations == 0
            || !self.dt.is_finite()
            || self.dt <= 0.0
            || !self.damping.is_finite()
            || self.damping < 0.0
            || !self.tolerance.is_finite()
            || self.tolerance <= 0.0
        {
            return Err(Error::Invalid("invalid settle parameters"));
        }
        Ok(())
    }
}

/// Per-frame diagnostics emitted by both CPU and GPU groom solvers.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GroomDiagnostics {
    pub peak_strain: f32,
    pub max_penetration: f32,
    pub max_disp: f32,
    pub max_speed: f32,
    pub contacts: u32,
    pub elapsed_ms: f64,
}

/// Simulated frame output (world-space CSR points and edge orientations).
#[derive(Clone, Debug)]
pub struct GroomFrame {
    pub points: Vec<[f32; 3]>,
    pub velocities: Vec<[f32; 3]>,
    pub orientations: Vec<[f32; 4]>,
    pub diagnostics: GroomDiagnostics,
}

/// Result of one-shot static equilibrium settling.
#[derive(Clone, Debug)]
pub struct SettleReport {
    pub points: Vec<[f32; 3]>,
    pub orientations: Vec<[f32; 4]>,
    pub steps: u32,
    pub converged: bool,
    pub max_disp: f32,
    pub peak_strain: f32,
    pub max_penetration: f32,
    /// Gravitational potential energy recorded after each step (CPU) or initial/final (GPU).
    pub energy_history: Vec<f64>,
    pub elapsed_ms: f64,
}

// ---------------------------------------------------------------------------
// Shared packed CPU/GPU representations
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct GpuStrand {
    pub offset: u32,
    pub len: u32,
    pub clump_id: u32,
    pub part_id: u32,
    pub stiffness_scale: f32,
    pub population: f32,
    /// Reference edge length (metres) used to keep Implicit ABA dimensionless & well-conditioned.
    pub l_ref: f32,
    pub pad1: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct GpuRest {
    /// For point `i > 0`: rest length of edge `(i-1, i)`. For `i == 0`: `0.0`.
    pub rest_len: f32,
    pub radius: f32,
    /// Normalized inverse mass (0 for pinned root `i == 0`).
    pub inv_mass: f32,
    /// Normalized arc-length coordinate `u` in `[0, 1]`.
    pub u: f32,
    /// For edge `e` (stored at `start + e`): intrinsic zero-gravity Darboux rotation
    /// vector `theta0 = log(q_{e-1}^* * q_e)` (radians, in `q_{e-1}`'s frame) in `xyz`;
    /// `w = 0`. May exceed `pi` when gravity-compensated for soft long curls.
    pub omega0: [f32; 4],
    /// `x` = `k_b / (m_ref * l_ref^2)` [s^-2], `y` = `k_t / (m_ref * l_ref^2)` [s^-2],
    /// `z` = `m_i / m_ref` (0 at root), `w` = `I_rot / (m_ref * l_ref^2)`.
    pub stiff: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct GpuParticle {
    /// World position `xyz`, `w` = strand index (as `f32::from_bits`) for scatter.
    pub pos: [f32; 4],
    /// Substep-start position `xyz`, `w` = 0 (enables arbitrary strand length with zero cap).
    pub prev_pos: [f32; 4],
    /// World velocity `xyz` (reused as contact normal + flag during constraint solve).
    pub vel: [f32; 4],
    /// Edge orientation quaternion `xyzw` (for `i < len - 1`; last edge at tip).
    pub quat: [f32; 4],
    /// Substep-start edge orientation quaternion `xyzw`.
    pub prev_quat: [f32; 4],
    /// Edge angular velocity `xyz` (reused as contact surface velocity during solve).
    pub ang_vel: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct GpuRoot {
    pub prev_pos: [f32; 4],
    pub curr_pos: [f32; 4],
    pub prev_q: [f32; 4],
    pub curr_q: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct GpuParams {
    /// `xyz` = gravity, `w` = substep `h`.
    pub gravity_h: [f32; 4],
    /// `xyz` = wind, `w` = sim_time.
    pub wind_t: [f32; 4],
    /// `x` = turbulence, `y` = frequency, `z` = speed, `w` = inv_frame_dt.
    pub turb: [f32; 4],
    /// `x` = bend_compliance, `y` = twist_compliance, `z` = root_stiffness, `w` = stiffness_taper.
    pub cosserat: [f32; 4],
    /// `x` = lin_damp_factor, `y` = ang_damp_factor, `z` = drag_coeff_normal, `w` = drag_coeff_tangent.
    pub drag: [f32; 4],
    /// `x` = margin, `y` = mu_s, `z` = mu_k, `w` = max_pen_depth.
    pub contact: [f32; 4],
    /// `x` = cell_size, `y` = repulsion, `z` = target_density, `w` = inter_friction_blend.
    pub interact0: [f32; 4],
    /// `x` = clump, `y` = cohesion, `z` = t0, `w` = t1.
    pub interact1: [f32; 4],
    /// `xyz` = groom_center (for bounded fixed-point clump accumulation), `w` = ftl_vel_scale.
    pub center_ftl: [f32; 4],
    /// `x` = strand_count, `y` = point_count, `z` = iterations, `w` = flags (bit0=interact, bit1=vel_reset, bit2=has_mesh, bit3=record_disp).
    pub counts: [u32; 4],
    /// `x` = sphere_count, `y` = capsule_count, `z` = field_count, `w` = grid_buckets.
    pub prim_counts: [u32; 4],
    /// `x` = cap_off_v4, `y` = field_off_v4, `z` = tri_off_v4, `w` = vert_off_v4.
    pub offsets: [u32; 4],
    /// `x` = clump_count, `y` = clump_off_i32, `z` = diag_off_i32, `w` = dispatch_x.
    pub layout: [u32; 4],
    /// `x` = scatter_dispatch_x, `y` = substep_idx, `z` = substeps, `w` = max_steps.
    pub dispatch: [u32; 4],
    /// `x` = contact_cell_size, `y` = contact_radius, `z` = 0, `w` = 0.
    pub self_col: [f32; 4],
    /// `x` = seg_head_off_i32, `y` = seg_next_off_i32, `z` = seg_acc_off_i32, `w` = 0.
    pub self_layout: [u32; 4],
}

pub(crate) struct CompiledGroom {
    pub strands: Vec<GpuStrand>,
    pub rest: Vec<GpuRest>,
    pub particles: Vec<GpuParticle>,
    pub clump_count: u32,
    pub center: Vec3,
    pub point_masses: Vec<f64>,
    pub max_edge_len: f32,
    pub max_radius: f32,
}

#[inline]
fn dqlog(q: DQuat) -> DVec3 {
    let q = if q.w < 0.0 { -q } else { q };
    let v = DVec3::new(q.x, q.y, q.z);
    let sn = v.length();
    if sn < 1e-12 {
        v * 2.0
    } else {
        v * (2.0 * sn.atan2(q.w) / sn)
    }
}

/// Compute physical per-joint `(k_b, k_t)` in N·m/rad and per-node masses in kg (all in `f64`).
pub(crate) fn compute_strand_mechanics(
    radii: &[f32],
    lens: &[f32],
    stiff_scale: f32,
    settings: &GroomSettings,
) -> (Vec<f64>, Vec<(f64, f64)>, f64, f64) {
    let len = radii.len();
    let n_edges = len - 1;
    let rho = f64::from(settings.density);
    let e_bend = settings.effective_young_bend();
    let e_twist = settings.effective_young_twist();
    let inv_one_plus_nu = 1.0 / (1.0 + f64::from(settings.poisson));
    let pi = std::f64::consts::PI;
    let scale = f64::from(stiff_scale);
    let taper_end = f64::from(settings.stiffness_taper);
    let root_s = f64::from(settings.root_stiffness).clamp(0.0, 1.0);

    let total_l: f64 = lens.iter().map(|&l| f64::from(l)).sum();
    let l_ref = (total_l / n_edges as f64).max(1e-6);
    let r_ref = f64::from(radii[0]).max(1e-6);
    let m_ref = (pi * r_ref * r_ref * l_ref * rho).max(1e-30);

    let mut masses = Vec::with_capacity(len);
    for i in 0..len {
        let r = f64::from(radii[i]);
        let l_prev = if i > 0 { f64::from(lens[i - 1]) } else { 0.0 };
        let l_next = if i + 1 < len { f64::from(lens[i]) } else { 0.0 };
        let seg_len = 0.5 * (l_prev + l_next);
        masses.push((pi * r * r * seg_len * rho).max(1e-30));
    }

    let mut joints = Vec::with_capacity(n_edges);
    for e in 0..n_edges {
        let r = f64::from(radii[e]);
        let u = e as f64 / n_edges as f64;
        let taper = (1.0 + (taper_end - 1.0) * u).max(1e-4) * scale;
        let i_area = pi * r * r * r * r * 0.25;
        let ei = e_bend * i_area * taper;
        let gj = e_twist * i_area * inv_one_plus_nu * taper;
        if e == 0 {
            let l0 = f64::from(lens[0]).max(1e-9);
            let kb = root_s * (2.0 * ei / l0);
            let kt = root_s * (2.0 * gj / l0);
            joints.push((kb, kt));
        } else {
            let l_bar = (0.5 * (f64::from(lens[e - 1]) + f64::from(lens[e]))).max(1e-9);
            joints.push((ei / l_bar, gj / l_bar));
        }
    }
    (masses, joints, m_ref, l_ref)
}

/// Compute per-node Castigliano cantilever bending stiffness divided by nodal mass
/// (`k_cant_i / m_i`, in `s^-2`) for implicit-step effective-mass weighting in
/// strand-strand contact (`m_eff = m_i * (1 + h^2 * k_cant_i / m_i)`).
fn compute_cantilever_k_over_m(lens: &[f32], masses: &[f64], joints: &[(f64, f64)]) -> Vec<f32> {
    let len = masses.len();
    let mut out = vec![0.0f32; len];
    let mut s_cur = 0.0f64;
    let mut sum0 = 0.0f64;
    let mut sum1 = 0.0f64;
    let mut sum2 = 0.0f64;
    let mut free = false;
    for e in 0..len - 1 {
        let kb = joints[e].0;
        if kb <= 1e-30 {
            free = true;
        } else if !free {
            let inv_k = 1.0 / kb;
            sum0 += inv_k;
            sum1 += s_cur * inv_k;
            sum2 += s_cur * s_cur * inv_k;
        }
        s_cur += f64::from(lens[e]);
        if !free {
            let c = (s_cur * s_cur * sum0 - 2.0 * s_cur * sum1 + sum2).max(1e-30);
            let k_over_m = (1.0 / (c * masses[e + 1])).clamp(0.0, 1e20);
            out[e + 1] = k_over_m as f32;
        }
    }
    out
}

/// Solve for unilateral (`lambda_c >= 0`) support forces at styled nodes resting on
/// `colliders` that minimize `0.5 * sum_e M_e(lambda)^T C_e^{-1} M_e(lambda)`, and
/// add their reaction moments into `grav_moments`.
#[allow(clippy::too_many_arguments)]
fn apply_support_reactions(
    wpts: &[Vec3],
    radii: &[f32],
    margin: f32,
    root_q: Quat,
    quats: &[Quat],
    joints: &[(f64, f64)],
    colliders: &Colliders,
    styled_grav: DVec3,
    grav_moments: &mut [DVec3],
) {
    let n_edges = joints.len();
    let up = (-styled_grav).normalize_or_zero();
    // Collect styled nodes touching a collider (<= 3 mm) or lying in a layered groom
    // above an upward-facing supporting surface such as a shoulder/collar (<= 20 mm).
    let mut contacts: Vec<(usize, DVec3)> = Vec::new();
    for i in 1..=n_edges {
        let clear = radii[i] + margin;
        let p = wpts[i];
        let hit = query_contact(colliders, p, p, clear, 1.0, 1.0, 0.0);
        if hit.normal.length_squared() > 0.5 {
            let n = hit.normal.as_dvec3().normalize();
            if hit.gap <= 0.003 || (hit.gap <= 0.020 && n.dot(up) > 0.15) {
                contacts.push((i, n));
            }
        }
    }
    let nc = contacts.len();
    if nc == 0 {
        return;
    }

    // Build weighted Jacobian rows: for each joint e, J_{e, c} = C_e^{-1/2} (q_{e-1}^* ((x_i - x_e) x n_i))
    // and rhs r_e = C_e^{-1/2} (q_{e-1}^* M_grav,e).
    let mut h_mat = vec![0.0f64; nc * nc];
    let mut c_vec = vec![0.0f64; nc];
    let mut col_j = vec![DVec3::ZERO; nc];
    for e in 0..n_edges {
        let (kb, kt) = joints[e];
        let wb = if kb > 1e-30 { 1.0 / kb } else { 0.0 };
        let wt = if kt > 1e-30 { 1.0 / kt } else { 0.0 };
        if wb == 0.0 && wt == 0.0 {
            continue;
        }
        let qp = if e == 0 { root_q } else { quats[e - 1] };
        let qp_inv = DQuat::from_xyzw(
            f64::from(qp.x),
            f64::from(qp.y),
            f64::from(qp.z),
            f64::from(qp.w),
        )
        .normalize()
        .conjugate();
        let xe = wpts[e].as_dvec3();
        let mg = qp_inv * grav_moments[e];
        let swb = wb.sqrt();
        let swt = wt.sqrt();
        let re = DVec3::new(mg.x * swb, mg.y * swb, mg.z * swt);
        for (ci, &(ni, nrm)) in contacts.iter().enumerate() {
            if ni > e {
                let m = qp_inv * (wpts[ni].as_dvec3() - xe).cross(nrm);
                let j = DVec3::new(m.x * swb, m.y * swb, m.z * swt);
                col_j[ci] = j;
                c_vec[ci] += j.dot(re);
            } else {
                col_j[ci] = DVec3::ZERO;
            }
        }
        for a in 0..nc {
            let ja = col_j[a];
            if ja == DVec3::ZERO {
                continue;
            }
            let row = a * nc;
            for b in a..nc {
                let v = ja.dot(col_j[b]);
                h_mat[row + b] += v;
                if b != a {
                    h_mat[b * nc + a] += v;
                }
            }
        }
    }

    // Tiny Tikhonov regularization for strict convexity when contacts are redundant,
    // scaled by the trace so it is completely unit-invariant.
    let mut max_diag = 0.0f64;
    for i in 0..nc {
        max_diag = max_diag.max(h_mat[i * nc + i]);
    }
    if max_diag <= 0.0 {
        return;
    }
    let reg = max_diag * 1e-10;
    for i in 0..nc {
        h_mat[i * nc + i] += reg;
    }

    // Projected Gauss-Seidel for min_{lambda >= 0} 0.5 lambda^T H lambda + c^T lambda.
    let mut lambda = vec![0.0f64; nc];
    for _ in 0..400 {
        let mut max_delta = 0.0f64;
        let mut max_val = 0.0f64;
        for i in 0..nc {
            let row = &h_mat[i * nc..(i + 1) * nc];
            let diag = row[i];
            if diag <= 0.0 {
                continue;
            }
            let mut sum = c_vec[i];
            for (j, &lj) in lambda.iter().enumerate() {
                if j != i {
                    sum += row[j] * lj;
                }
            }
            let next = (-sum / diag).max(0.0);
            max_delta = max_delta.max((next - lambda[i]).abs());
            max_val = max_val.max(next);
            lambda[i] = next;
        }
        if max_delta <= 1e-10 * max_val.max(1e-30) {
            break;
        }
    }

    // Add the unilateral support reaction moments in O(N) via backward sweep.
    let mut node_f = vec![DVec3::ZERO; n_edges + 1];
    for (ci, &(ni, nrm)) in contacts.iter().enumerate() {
        if lambda[ci] > 0.0 {
            node_f[ni] += nrm * lambda[ci];
        }
    }
    let mut cum_f = DVec3::ZERO;
    let mut cum_m = DVec3::ZERO;
    for e in (0..n_edges).rev() {
        cum_f += node_f[e + 1];
        let edge_vec = wpts[e + 1].as_dvec3() - wpts[e].as_dvec3();
        cum_m += edge_vec.cross(cum_f);
        grav_moments[e] += cum_m;
    }
}

/// Recompute `GpuRest::stiff` and `omega0[3]` (`k_cant / m`) in place when
/// `GroomSettings` stiffness parameters change.
pub(crate) fn recompute_rest_stiff(
    strands: &[GpuStrand],
    rest: &mut [GpuRest],
    settings: &GroomSettings,
) {
    for st in strands {
        let start = st.offset as usize;
        let len = st.len as usize;
        let radii: Vec<f32> = (0..len).map(|i| rest[start + i].radius).collect();
        let lens: Vec<f32> = (1..len).map(|i| rest[start + i].rest_len).collect();
        let (masses, joints, m_ref, l_ref) =
            compute_strand_mechanics(&radii, &lens, st.stiffness_scale, settings);
        let k_over_m = compute_cantilever_k_over_m(&lens, &masses, &joints);
        let denom = m_ref * l_ref * l_ref;
        for i in 0..len {
            let m_norm = if i == 0 { 0.0 } else { masses[i] / m_ref };
            let (kb_n, kt_n, i_rot_n) = if i < len - 1 {
                let (kb, kt) = joints[i];
                let r = f64::from(radii[i]);
                let m_edge = masses[i + 1] / m_ref;
                let ir = (0.5 * (r / l_ref) * (r / l_ref) * m_edge).max(1e-6);
                (kb / denom, kt / denom, ir)
            } else {
                (0.0, 0.0, 1e-6)
            };
            rest[start + i].stiff = [kb_n as f32, kt_n as f32, m_norm as f32, i_rot_n as f32];
            rest[start + i].omega0[3] = k_over_m[i];
        }
    }
}

pub(crate) fn compile_groom(
    groom: &Groom,
    settings: &GroomSettings,
    initial_rigid: RigidFrame,
    initial_skin: Option<&SkinMesh>,
) -> Result<(CompiledGroom, Vec<(Vec3, Quat)>), Error> {
    compile_groom_with_colliders(groom, settings, initial_rigid, initial_skin, None)
}

pub(crate) fn compile_groom_with_colliders(
    groom: &Groom,
    settings: &GroomSettings,
    initial_rigid: RigidFrame,
    initial_skin: Option<&SkinMesh>,
    support_colliders: Option<&Colliders>,
) -> Result<(CompiledGroom, Vec<(Vec3, Quat)>), Error> {
    groom.validate()?;
    settings.validate()?;
    initial_rigid.validate()?;
    if groom.has_surface_bindings() {
        let skin = initial_skin.ok_or(Error::Invalid(
            "groom has surface bindings but no skin mesh was supplied",
        ))?;
        skin.validate()?;
        for b in &groom.bindings {
            if let RootBinding::Surface(sb) = b
                && (sb.tri_idx as usize) >= skin.triangles.len()
            {
                return Err(Error::Invalid("surface binding tri_idx out of bounds"));
            }
        }
    }

    let ns = groom.strand_count();
    let np = groom.point_count();
    let mut strands = Vec::with_capacity(ns);
    let mut rest = Vec::with_capacity(np);
    let mut particles = Vec::with_capacity(np);
    let mut point_masses = Vec::with_capacity(np);
    let mut roots = Vec::with_capacity(ns);
    let mut max_clump = 0u32;
    let mut edge_cursor = 0usize;
    let mut sum_pos = Vec3::ZERO;
    let mut max_edge_len = 0.0f32;
    let mut max_radius = 0.0f32;
    let mut global_m_ref = 0.0f64;
    let sg = settings.effective_styled_gravity();
    let styled_grav_d = DVec3::new(f64::from(sg[0]), f64::from(sg[1]), f64::from(sg[2]));

    let q_rigid = initial_rigid.quat();
    let q_rigid_d = DQuat::from_xyzw(
        f64::from(q_rigid.x),
        f64::from(q_rigid.y),
        f64::from(q_rigid.z),
        f64::from(q_rigid.w),
    )
    .normalize();
    let o_rigid = Vec3::from(initial_rigid.origin);

    for s in 0..ns {
        let start = groom.offsets[s] as usize;
        let end = groom.offsets[s + 1] as usize;
        let len = end - start;
        let clump_id = groom.clump_ids.get(s).copied().unwrap_or(0);
        if !groom.clump_ids.is_empty() {
            max_clump = max_clump.max(clump_id.saturating_add(1));
        }
        let part_id = groom.part_ids.get(s).copied().unwrap_or(0);
        let stiff = groom.stiffness_scale.get(s).copied().unwrap_or(1.0);
        let pop = groom.population.get(s).copied().unwrap_or(1.0);

        let strand_slot = strands.len();
        strands.push(GpuStrand {
            offset: start as u32,
            len: len as u32,
            clump_id,
            part_id,
            stiffness_scale: stiff,
            population: pop,
            l_ref: 1.0,
            pad1: 0.0,
        });

        let (root_pos, root_q, is_rigid) = match groom.bindings[s] {
            RootBinding::Rigid {
                local_pos,
                rest_frame,
            } => {
                let p = q_rigid * Vec3::from(local_pos) + o_rigid;
                let q = (q_rigid * Quat::from_array(rest_frame).normalize()).normalize();
                (p, q, true)
            }
            RootBinding::Surface(sb) => {
                let skin = initial_skin.unwrap();
                let (p, q) = sb.eval_in(skin, &skin.positions);
                (p, q, false)
            }
        };
        roots.push((root_pos, root_q));

        // Compute world-space initial points and rest edge lengths.
        let mut wpts = Vec::with_capacity(len);
        let local_root = Vec3::from(groom.points[start]);
        for i in 0..len {
            let p = Vec3::from(groom.points[start + i]);
            let wp = if is_rigid {
                q_rigid * p + o_rigid
            } else {
                // Keep rest strand anchored on its evaluated skin root.
                root_pos + (p - local_root)
            };
            sum_pos += wp;
            wpts.push(wp);
        }

        let mut lens = Vec::with_capacity(len - 1);
        for i in 0..len - 1 {
            lens.push(wpts[i + 1].distance(wpts[i]));
        }

        // Compute rest edge material frames (parallel transport + optional intrinsic roll).
        let mut quats = Vec::with_capacity(len - 1);
        let mut prev_q = root_q;
        for i in 0..len - 1 {
            let t = safe_unit(wpts[i + 1] - wpts[i], prev_q * Vec3::Z);
            let roll = groom.roll.get(edge_cursor + i).copied().unwrap_or(0.0);
            let q = (transport(prev_q, t) * Quat::from_rotation_z(roll)).normalize();
            quats.push(q);
            prev_q = q;
        }
        let n_edges = len - 1;
        for &l in &lens {
            max_edge_len = max_edge_len.max(l);
        }
        let strand_radii = &groom.radii[start..end];
        for &r in strand_radii {
            max_radius = max_radius.max(r);
        }
        let (masses, joints, m_ref, l_ref) =
            compute_strand_mechanics(strand_radii, &lens, stiff, settings);
        let k_over_m = compute_cantilever_k_over_m(&lens, &masses, &joints);
        if global_m_ref == 0.0 {
            global_m_ref = m_ref;
        }
        strands[strand_slot].l_ref = l_ref as f32;
        strands[strand_slot].pad1 = ((m_ref / global_m_ref) as f32).max(1e-20);
        let denom = m_ref * l_ref * l_ref;

        // Exact backward moment integration for inverse-gravity rest shape (in f64),
        // evaluated in the rest-pose styling frame so tilting initial_rigid never
        // re-zeros the intrinsic zero-gravity Darboux curvature.
        let mut grav_moments = vec![DVec3::ZERO; n_edges];
        if settings.gravity_compensation && groom.rest_darboux.is_empty() {
            let strand_grav_d = if is_rigid {
                q_rigid_d * styled_grav_d
            } else {
                styled_grav_d
            };
            let mut cum_force = DVec3::ZERO;
            let mut cum_moment = DVec3::ZERO;
            for e in (0..n_edges).rev() {
                cum_force += strand_grav_d * masses[e + 1];
                let edge_vec = wpts[e + 1].as_dvec3() - wpts[e].as_dvec3();
                cum_moment += edge_vec.cross(cum_force);
                grav_moments[e] = cum_moment;
            }
            if let Some(col) = support_colliders {
                apply_support_reactions(
                    &wpts,
                    strand_radii,
                    settings.margin,
                    root_q,
                    &quats,
                    &joints,
                    col,
                    strand_grav_d,
                    &mut grav_moments,
                );
            }
        }

        let edge_base = edge_cursor;
        edge_cursor += n_edges;

        for i in 0..len {
            let r = groom.radii[start + i];
            let l_prev = if i > 0 { lens[i - 1] } else { 0.0 };
            let mass = masses[i];
            point_masses.push(mass);
            let m_norm = if i == 0 { 0.0 } else { mass / m_ref };
            let inv_mass = if i == 0 {
                0.0
            } else {
                ((m_ref / mass) as f32).clamp(1e-3, 1e3)
            };
            let u = i as f32 / n_edges as f32;

            let (omega0, stiff_v) = if i < n_edges {
                let (kb, kt) = joints[i];
                let theta0 = if !groom.rest_darboux.is_empty() {
                    groom.rest_darboux[edge_base + i]
                } else {
                    let qp = if i == 0 { root_q } else { quats[i - 1] };
                    let qp_d = DQuat::from_xyzw(
                        f64::from(qp.x),
                        f64::from(qp.y),
                        f64::from(qp.z),
                        f64::from(qp.w),
                    )
                    .normalize();
                    let qc = quats[i];
                    let qc_d = DQuat::from_xyzw(
                        f64::from(qc.x),
                        f64::from(qc.y),
                        f64::from(qc.z),
                        f64::from(qc.w),
                    )
                    .normalize();
                    let mut th = dqlog(qp_d.conjugate() * qc_d);
                    if settings.gravity_compensation {
                        let m_loc = qp_d.conjugate() * grav_moments[i];
                        if kb > 1e-30 {
                            th.x -= m_loc.x / kb;
                            th.y -= m_loc.y / kb;
                        }
                        if kt > 1e-30 {
                            th.z -= m_loc.z / kt;
                        }
                    }
                    [th.x as f32, th.y as f32, th.z as f32]
                };
                let rd = f64::from(r);
                let m_edge = masses[i + 1] / m_ref;
                let ir = (0.5 * (rd / l_ref) * (rd / l_ref) * m_edge).max(1e-6);
                (
                    [theta0[0], theta0[1], theta0[2], k_over_m[i]],
                    [
                        (kb / denom) as f32,
                        (kt / denom) as f32,
                        m_norm as f32,
                        ir as f32,
                    ],
                )
            } else {
                ([0.0, 0.0, 0.0, k_over_m[i]], [0.0, 0.0, m_norm as f32, 1e-6])
            };

            rest.push(GpuRest {
                rest_len: l_prev,
                radius: r,
                inv_mass,
                u,
                omega0,
                stiff: stiff_v,
            });

            let q = if i < len - 1 {
                quats[i]
            } else {
                *quats.last().unwrap()
            };
            let pos = [wpts[i].x, wpts[i].y, wpts[i].z, f32::from_bits(s as u32)];
            let qa = q.to_array();
            particles.push(GpuParticle {
                pos,
                prev_pos: pos,
                vel: [0.0; 4],
                quat: qa,
                prev_quat: qa,
                ang_vel: [0.0; 4],
            });
        }
    }

    let center = if np > 0 {
        sum_pos / np as f32
    } else {
        Vec3::ZERO
    };
    Ok((
        CompiledGroom {
            strands,
            rest,
            particles,
            clump_count: max_clump.max(1),
            center,
            point_masses,
            max_edge_len,
            max_radius,
        },
        roots,
    ))
}

pub(crate) type RootPose = (Vec3, Quat);

pub(crate) fn eval_roots(
    bindings: &[RootBinding],
    rigid: RigidFrame,
    skin: Option<&SkinMesh>,
    root_frames: &[RigidFrame],
    prev: &[RootPose],
) -> Result<(Vec<GpuRoot>, Vec<RootPose>), Error> {
    rigid.validate()?;
    if !root_frames.is_empty() && root_frames.len() != bindings.len() {
        return Err(Error::Invalid("root_frames length must match strand count"));
    }
    let q_rigid = rigid.quat();
    let o_rigid = Vec3::from(rigid.origin);
    let mut gpu = Vec::with_capacity(bindings.len());
    let mut curr = Vec::with_capacity(bindings.len());
    for (i, b) in bindings.iter().enumerate() {
        let (p1, mut q1) = if !root_frames.is_empty() {
            let rf = root_frames[i];
            rf.validate()?;
            (Vec3::from(rf.origin), rf.quat())
        } else {
            match *b {
                RootBinding::Rigid {
                    local_pos,
                    rest_frame,
                } => (
                    q_rigid * Vec3::from(local_pos) + o_rigid,
                    (q_rigid * Quat::from_array(rest_frame).normalize()).normalize(),
                ),
                RootBinding::Surface(sb) => {
                    let skin = skin.ok_or(Error::Invalid(
                        "groom has surface bindings but no skin mesh was supplied",
                    ))?;
                    if (sb.tri_idx as usize) >= skin.triangles.len() {
                        return Err(Error::Invalid("surface binding tri_idx out of bounds"));
                    }
                    sb.eval_in(skin, &skin.positions)
                }
            }
        };
        let (p0, q0) = prev[i];
        if q0.dot(q1) < 0.0 {
            q1 = -q1;
        }
        gpu.push(GpuRoot {
            prev_pos: [p0.x, p0.y, p0.z, 0.0],
            curr_pos: [p1.x, p1.y, p1.z, 0.0],
            prev_q: q0.to_array(),
            curr_q: q1.to_array(),
        });
        curr.push((p1, q1));
    }
    Ok((gpu, curr))
}

/// Deterministic 3D spatial hash matching `shaders/groom.wgsl`.
#[inline]
pub(crate) fn hash_cell(ix: i32, iy: i32, iz: i32, mask: u32) -> usize {
    let hx = (ix as u32).wrapping_mul(73_856_093);
    let hy = (iy as u32).wrapping_mul(19_349_663);
    let hz = (iz as u32).wrapping_mul(83_492_791);
    ((hx ^ hy ^ hz) & mask) as usize
}

/// Smooth, analytic, strictly divergence-free 3D curl-noise wind field
/// (identical in Rust and WGSL, zero lookup tables).
#[inline]
pub fn curl_noise_3d(p: Vec3, phase: f32) -> Vec3 {
    let x = p.x;
    let y = p.y;
    let z = p.z;
    // Vector potential Psi = (sin(y + t)*cos(z*1.3 - t*0.7),
    //                         sin(z + t*0.9)*cos(x*1.3 + t*0.5),
    //                         sin(x - t*0.8)*cos(y*1.3 + t*0.6))
    // curl(Psi) is analytically divergence-free.
    let dpsi_z_dy = -1.3 * (x - phase * 0.8).sin() * (y * 1.3 + phase * 0.6).sin();
    let dpsi_y_dz = (z + phase * 0.9).cos() * (x * 1.3 + phase * 0.5).cos();
    let dpsi_x_dz = -1.3 * (y + phase).sin() * (z * 1.3 - phase * 0.7).sin();
    let dpsi_z_dx = (x - phase * 0.8).cos() * (y * 1.3 + phase * 0.6).cos();
    let dpsi_y_dx = -1.3 * (z + phase * 0.9).sin() * (x * 1.3 + phase * 0.5).sin();
    let dpsi_x_dy = (y + phase).cos() * (z * 1.3 - phase * 0.7).cos();
    Vec3::new(
        dpsi_z_dy - dpsi_y_dz,
        dpsi_x_dz - dpsi_z_dx,
        dpsi_y_dx - dpsi_x_dy,
    ) * 0.5
}

pub(crate) fn pack_prims(
    colliders: &Colliders,
    fields: &[ForceField],
) -> (Vec<[f32; 4]>, u32, u32) {
    let mut out = Vec::with_capacity(
        (colliders.spheres.len() * 2 + colliders.capsules.len() * 4 + fields.len() * 2).max(1),
    );
    for s in &colliders.spheres {
        out.push([s.prev_center[0], s.prev_center[1], s.prev_center[2], s.radius]);
        out.push([s.center[0], s.center[1], s.center[2], s.radius]);
    }
    let cap_off = out.len() as u32;
    for c in &colliders.capsules {
        out.push([c.prev_a[0], c.prev_a[1], c.prev_a[2], c.radius]);
        out.push([c.prev_b[0], c.prev_b[1], c.prev_b[2], 0.0]);
        out.push([c.a[0], c.a[1], c.a[2], c.radius]);
        out.push([c.b[0], c.b[1], c.b[2], 0.0]);
    }
    let field_off = out.len() as u32;
    for f in fields {
        out.push([f.position[0], f.position[1], f.position[2], f.strength]);
        out.push([
            f.direction[0],
            f.direction[1],
            f.direction[2],
            f32::from_bits(f.kind as u32),
        ]);
        out.push([f.radius, 0.0, 0.0, 0.0]);
    }
    if out.is_empty() {
        out.push([0.0; 4]);
    }
    (out, cap_off, field_off)
}