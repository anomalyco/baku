//! Generic, deterministic CPU solver for rods, chains, straps, attached light
//! rigid bodies, joints, and multi-layer animated mesh contact.
//!
//! Per substep: implicit Euler + Newton with backtracking line search + banded
//! `f64` Cholesky (`A = L L^T`).
//! - Stretch uses the full geometric Hessian (including the transverse tension
//!   term `T / L * (I - t t^T)`), SPD-projected only in compression.
//! - Closed loops (and open rods whose two ends share a dynamic body) are
//!   reordered `0, n-1, 1, n-2, ...` so the system stays strictly banded.
//! - Attached dynamic rigid bodies are solved simultaneously in the same banded
//!   system (6 DOFs: translation + incremental rotation), with point, hinge
//!   (optional angle limits), and weld joints.
//! - Friction uses a lagged `C^1` Coulomb potential inside the Newton solve.
//! - Colliders use a time-interpolated BVH (frame-start & frame-end AABBs),
//!   shared across all rods/islands and refitted once per frame.

mod band;
mod bvh;
mod contact;
pub mod solid;

pub use solid::{SolidError, SolidProps, invert_symmetric_3x3, signed_volume, solid_props};

use band::BandMatrix;
use bvh::{ClosestHit, ColliderBvh};
use contact::{
    Contact, ContactQuery, friction_energy, friction_grad_hess, nearest_capsule_chain_points,
    normal_energy, normal_grad_hess, outer3, query_point_contacts,
};
use glam::{DMat3, DQuat, DVec3};
use std::collections::{HashSet, VecDeque};
use std::ops::Range;
use std::time::Instant;
use thiserror::Error;

pub const LINK_WORLD: u32 = 0;
pub const LINK_NODE: u32 = 1;
pub const LINK_BODY: u32 = 2;
pub const LINK_SURFACE: u32 = 3;

pub const JOINT_POINT: u32 = 0;
pub const JOINT_HINGE: u32 = 1;
pub const JOINT_WELD: u32 = 2;
pub const JOINT_CONE: u32 = 3;

/// Static-to-sliding friction velocity threshold (m/s).
const FRICTION_EPS_V: f64 = 1e-4;
/// Default substeps when `LinksStep::substeps == 0`.
const DEFAULT_SUBSTEPS: u32 = 12;
/// Maximum Newton iterations per substep.
const MAX_NEWTON: usize = 8;
/// Maximum settle steps when `LinksStep::settle == 1`.
const DEFAULT_SETTLE_STEPS: u32 = 120;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum LinksError {
    #[error("{0}")]
    Invalid(String),
}

fn err(msg: impl Into<String>) -> LinksError {
    LinksError::Invalid(msg.into())
}

/// Rod descriptor (`BaLinksRod`, 64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LinksRod {
    pub first: u32,
    pub count: u32,
    pub closed: u32,
    pub collide: u32,
    pub radius: f32,
    pub half_width: f32,
    /// Slit-bridging sphere radius (m); `0` defaults to `radius`.
    pub bridge: f32,
    /// Linear mass density (kg/m).
    pub kg_m: f32,
    /// Axial stiffness `EA` (N).
    pub stretch_n: f32,
    /// Bending stiffness `EI` (N m²), edgewise when `bend_flat > 0`.
    pub bend: f32,
    /// Flatwise bending stiffness `EI` (N m²) along the node frame normal; `0` uses `bend`.
    pub bend_flat: f32,
    /// Torsional stiffness (N m²); controls frame alignment responsiveness.
    pub twist: f32,
    /// `[static, kinetic]` friction coefficients (combined via geometric mean with collider).
    pub friction: [f32; 2],
    /// Linear velocity damping rate (1/s).
    pub damping: f32,
    /// Layer index: rod stays outside colliders with `col.layer <= layer` and inside higher ones.
    pub layer: i32,
}

/// Rigid body descriptor (`BaLinksBody`, 80 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LinksBody {
    pub mass: f32,
    /// Center of mass in body-local space (m).
    pub com: [f32; 3],
    /// Symmetric inertia tensor about `com` in body-local space: `[ixx, iyy, izz, ixy, ixz, iyz]`.
    pub inertia: [f32; 6],
    /// Slice into `body_points` (body-local contact sample points).
    pub first_point: u32,
    pub point_count: u32,
    pub collide: u32,
    pub layer: i32,
    pub friction: [f32; 2],
    /// `[linear, angular]` damping rates (1/s).
    pub damping: [f32; 2],
    /// Contact radius around each `body_point` (or around `com` when `point_count == 0`).
    pub radius: f32,
    /// Non-zero for a kinematic (fixed/posed) body.
    pub kinematic: u32,
}

/// Joint descriptor (`BaLinksJoint`, 84 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LinksJoint {
    pub kind: u32,
    pub a_kind: u32,
    pub a: u32,
    pub b_kind: u32,
    pub b: u32,
    /// Local anchor (or barycentric `[u, v, w]` for `LINK_SURFACE`).
    pub a_at: [f32; 3],
    pub b_at: [f32; 3],
    pub a_axis: [f32; 3],
    pub b_axis: [f32; 3],
    /// Hinge angle limits `[min, max]` (radians). Active when `limit[0] < limit[1]`.
    pub limit: [f32; 2],
    /// Compliance (m/N); `0` is rigid.
    pub compliance: f32,
    /// Joint damping (N s/m for linear, N m s/rad for hinge angle).
    pub damping: f32,
}

/// Named body-body contact pair (`BaLinksPair`, 16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinksPair {
    pub a: u32,
    pub b: u32,
    /// `[static, kinetic]` friction coefficients for this pair.
    pub friction: [f32; 2],
}

/// Animated triangle-mesh collider descriptor (`BaLinksCollider`, 40 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LinksCollider {
    pub first_vertex: u32,
    pub vertex_count: u32,
    pub first_triangle: u32,
    pub triangle_count: u32,
    /// Group bitmask used when `face_groups == u32::MAX`.
    pub group: u32,
    pub layer: i32,
    pub thickness: f32,
    pub friction: f32,
    /// One-sided recovery depth (m); `0` uses a sensible default.
    pub depth: f32,
    /// First index into `face_groups`, or `u32::MAX` to use `group` for all faces.
    pub face_groups: u32,
}

/// Step parameters (`BaLinksStep`, 40 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinksStep {
    pub struct_size: u32,
    pub substeps: u32,
    /// `0` = normal dynamic step; `1` = solve to rest (up to 120 steps); `>1` = up to `settle` steps.
    pub settle: u32,
    pub dt: f32,
    pub gravity: [f32; 3],
    pub wind: [f32; 3],
}

impl Default for LinksStep {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            substeps: DEFAULT_SUBSTEPS,
            settle: 0,
            dt: 1.0 / 24.0,
            gravity: [0.0, 0.0, -9.81],
            wind: [0.0; 3],
        }
    }
}

/// Step diagnostics (`BaLinksStats`, 32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LinksStats {
    pub struct_size: u32,
    pub substeps: u32,
    pub solves: u32,
    pub contacts: u32,
    /// Maximum relative edge stretch `max(0, (L - L0) / L0)`.
    pub stretch: f32,
    /// Maximum remaining contact penetration (m).
    pub penetration: f32,
    /// Maximum node or body COM speed (m/s).
    pub speed: f32,
    /// Wall-clock step time (ms).
    pub ms: f32,
}

const _: () = assert!(size_of::<LinksRod>() == 64);
const _: () = assert!(size_of::<LinksBody>() == 80);
const _: () = assert!(size_of::<LinksJoint>() == 84);
const _: () = assert!(size_of::<LinksPair>() == 16);
const _: () = assert!(size_of::<LinksCollider>() == 40);
const _: () = assert!(size_of::<LinksStep>() == 40);
const _: () = assert!(size_of::<LinksStats>() == 32);

#[derive(Clone, Copy, Debug)]
struct Edge {
    /// Global node indices.
    a: usize,
    b: usize,
    rest: f64,
    k: f64,
}

#[derive(Clone, Copy, Debug)]
struct BendStencil {
    a: usize,
    b: usize,
    c: usize,
    l0: f64,
    l1: f64,
    bend: f64,
    bend_flat: f64,
}

#[derive(Clone, Copy, Debug)]
struct JointData {
    desc: LinksJoint,
    /// Rest reference vector perpendicular to `a_axis` in A's local frame (for hinge angle).
    ref_a: DVec3,
    /// Rest reference vector perpendicular to `b_axis` in B's local frame (for hinge angle).
    ref_b: DVec3,
    /// Rest relative rotation `q_a0^{-1} * q_b0` (for weld).
    q_rel0: DQuat,
    /// Normalized local axes (if non-zero).
    axis_a: DVec3,
    axis_b: DVec3,
    /// For `WELD` between a kinematic/body endpoint and a rod node, optional neighbor node
    /// for tangent alignment.
    node_tangent_nb: Option<(usize, f64)>,
}

#[derive(Clone, Copy, Debug)]
struct BodyState {
    /// World-space center of mass.
    com_pos: DVec3,
    rot: DQuat,
    vel: DVec3,
    omega: DVec3,
    /// Local COM offset from body origin.
    local_com: DVec3,
    mass: f64,
    inertia_local: DMat3,
    kinematic: bool,
    desc: LinksBody,
}

impl BodyState {
    #[inline]
    fn origin(&self) -> DVec3 {
        self.com_pos - self.rot * self.local_com
    }
    #[inline]
    fn set_pose(&mut self, origin: DVec3, rot: DQuat) {
        self.rot = rot;
        self.com_pos = origin + rot * self.local_com;
        self.vel = DVec3::ZERO;
        self.omega = DVec3::ZERO;
    }
    #[inline]
    fn world_inertia(&self, q: DQuat) -> DMat3 {
        let r = DMat3::from_quat(q);
        r * self.inertia_local * r.transpose()
    }
}

#[derive(Clone, Copy, Debug)]
struct NodeMeta {
    rod: usize,
    mass: f64,
    length: f64,
}

#[derive(Clone, Copy, Debug)]
struct ActiveNodeContact {
    local_node: usize,
    contact: Contact,
}

#[derive(Clone, Copy, Debug)]
struct ActiveBodyContact {
    local_body: usize,
    pt_slot: usize,
    /// Body-local offset from COM.
    local_r: DVec3,
    contact: Contact,
}

#[derive(Clone, Copy, Debug)]
struct ActivePairContact {
    /// Index into `Island::pairs`.
    slot: usize,
    /// Local island body index, or `usize::MAX` for a kinematic body.
    local_a: usize,
    local_b: usize,
    global_a: usize,
    global_b: usize,
    /// Body-local offsets from COM of the nearest centerline points.
    ra: DVec3,
    rb: DVec3,
    /// Unit normal from B's nearest point toward A's nearest point.
    normal: DVec3,
    clearance: f64,
    mu_s: f64,
    mu_k: f64,
    lambda_n: f64,
    stiffness: f64,
    /// Diagonal Hessian block scale per body (mass-weighted so omitting the
    /// off-diagonal pair block still moves both bodies with conserved momentum).
    hess_a: f64,
    hess_b: f64,
}

/// One independent connected component of rods and dynamic bodies.
#[derive(Clone, Debug)]
struct Island {
    /// Global node indices in this island.
    nodes: Vec<usize>,
    /// Global dynamic body indices in this island.
    bodies: Vec<usize>,
    /// Global rod indices in this island.
    rods: Vec<usize>,
    /// Edges with local node indices `(la, lb)`.
    edges: Vec<(usize, usize, f64, f64)>,
    /// Bend stencils with local node indices `(la, lb, lc, l0, l1, bend, bend_flat)`.
    bends: Vec<(usize, usize, usize, f64, f64, f64, f64)>,
    /// Joints touching this island (indices into `Links::joints`).
    joints: Vec<usize>,
    /// DOF offset of each local node (3 scalars).
    node_dof: Vec<usize>,
    /// DOF offset of each local body (6 scalars: 3 pos, 3 rot).
    body_dof: Vec<usize>,
    total_dofs: usize,
    bw: usize,
    /// Map from global node -> local node (only used at build time; stored as parallel vec in `Links`).
    max_stretch_k: f64,
    total_mass: f64,
    min_mass: f64,
    /// Reusable solver scratch.
    mat: BandMatrix,
    rhs: Vec<f64>,
    grad: Vec<f64>,
    x: Vec<DVec3>,
    x_prev: Vec<DVec3>,
    x_try: Vec<DVec3>,
    v: Vec<DVec3>,
    q_node: Vec<DQuat>,
    bx: Vec<DVec3>,
    bx_prev: Vec<DVec3>,
    bx_try: Vec<DVec3>,
    bq: Vec<DQuat>,
    bq_prev: Vec<DQuat>,
    bq_try: Vec<DQuat>,
    bdtheta: Vec<DVec3>,
    bdtheta_try: Vec<DVec3>,
    bv: Vec<DVec3>,
    bw_ang: Vec<DVec3>,
    node_contacts: Vec<ActiveNodeContact>,
    body_contacts: Vec<ActiveBodyContact>,
    /// Global pair indices whose endpoints touch this island.
    pairs: Vec<usize>,
    pair_contacts: Vec<ActivePairContact>,
    pair_lambda: Vec<f64>,
    scratch_hits: Vec<ClosestHit>,
    scratch_contacts: Vec<Contact>,
    /// Per `(local_node * num_colliders + ci)` cached BVH hint, bridge out dir, lagged lambda_n.
    node_hints: Vec<u32>,
    node_out: Vec<DVec3>,
    node_safe: Vec<f64>,
    node_lambda: Vec<f64>,
    /// Per `(local_body_pt * num_colliders + ci)` cached BVH hint, out dir, lagged lambda_n.
    body_pt_offsets: Vec<usize>,
    body_hints: Vec<u32>,
    body_out: Vec<DVec3>,
    body_safe: Vec<f64>,
    body_lambda: Vec<f64>,
    /// Previous-substep joint linear error for damping.
    joint_prev_c: Vec<DVec3>,
}

/// Shared read-only context passed to each island during a step.
struct StepCtx<'a> {
    rods: &'a [LinksRod],
    node_meta: &'a [NodeMeta],
    bodies: &'a [BodyState],
    body_points: &'a [[f32; 3]],
    joints: &'a [JointData],
    pairs: &'a [LinksPair],
    colliders: &'a [LinksCollider],
    bvhs: &'a [ColliderBvh],
    triangles: &'a [[u32; 3]],
    verts0: &'a [[f32; 3]],
    verts1: &'a [[f32; 3]],
    targets0: &'a [[f32; 12]],
    targets1: &'a [[f32; 12]],
    node_to_local: &'a [usize],
    body_to_local: &'a [usize],
    gravity: DVec3,
    wind: DVec3,
    extra_damping: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct IslandStats {
    solves: u32,
    contacts: u32,
    max_stretch: f64,
    max_pen: f64,
    max_speed: f64,
    max_disp: f64,
}

/// Stateful, deterministic rod/body/joint/contact solver.
pub struct Links {
    node_count: usize,
    rods: Vec<LinksRod>,
    node_meta: Vec<NodeMeta>,
    node_pos: Vec<DVec3>,
    node_vel: Vec<DVec3>,
    node_quat: Vec<DQuat>,
    bodies: Vec<BodyState>,
    body_points: Vec<[f32; 3]>,
    joints: Vec<JointData>,
    pairs: Vec<LinksPair>,
    node_owner: Vec<usize>,
    all_edges: Vec<Edge>,
    rod_edge_ranges: Vec<Range<usize>>,
    all_bends: Vec<BendStencil>,
    rod_bend_ranges: Vec<Range<usize>>,
    colliders: Vec<LinksCollider>,
    bvhs: Vec<ColliderBvh>,
    triangles: Vec<[u32; 3]>,
    required_verts: usize,
    prev_verts: Vec<[f32; 3]>,
    prev_targets: Vec<[f32; 12]>,
    has_prev_frame: bool,
    islands: Vec<Island>,
    node_to_local: Vec<usize>,
    body_to_local: Vec<usize>,
}

impl Links {
    /// Construct a new solver from rest-pose nodes, rods, bodies, joints, and collider topology.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        nodes: &[[f32; 3]],
        rods: &[LinksRod],
        bodies: &[LinksBody],
        body_points: &[[f32; 3]],
        joints: &[LinksJoint],
        colliders: &[LinksCollider],
        triangles: &[[u32; 3]],
        face_groups: &[u32],
    ) -> Result<Self, LinksError> {
        for (i, p) in nodes.iter().enumerate() {
            if p.iter().any(|v| !v.is_finite()) {
                return Err(err(format!("node {i} is not finite")));
            }
        }
        for (i, p) in body_points.iter().enumerate() {
            if p.iter().any(|v| !v.is_finite()) {
                return Err(err(format!("body_point {i} is not finite")));
            }
        }

        let node_count = nodes.len();
        let node_pos: Vec<DVec3> = nodes
            .iter()
            .map(|p| DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64))
            .collect();

        // Validate rods and build edges, bend stencils, and node masses.
        let mut node_owner = vec![usize::MAX; node_count];
        let mut node_meta = vec![
            NodeMeta {
                rod: usize::MAX,
                mass: 0.0,
                length: 0.0,
            };
            node_count
        ];
        let mut all_edges = Vec::new();
        let mut all_bends = Vec::new();
        let mut rod_edge_ranges = Vec::with_capacity(rods.len());
        let mut rod_bend_ranges = Vec::with_capacity(rods.len());

        for (ri, r) in rods.iter().enumerate() {
            let first = r.first as usize;
            let count = r.count as usize;
            let end = first
                .checked_add(count)
                .ok_or_else(|| err(format!("rod {ri} range overflow")))?;
            if end > node_count {
                return Err(err(format!("rod {ri} node range {first}..{end} out of bounds")));
            }
            let closed = r.closed != 0;
            let min_count = if closed { 3 } else { 2 };
            if count < min_count {
                return Err(err(format!("rod {ri} needs at least {min_count} nodes")));
            }
            if !r.radius.is_finite()
                || r.radius < 0.0
                || !r.half_width.is_finite()
                || r.half_width < 0.0
                || !r.bridge.is_finite()
                || r.bridge < 0.0
                || !r.kg_m.is_finite()
                || r.kg_m <= 0.0
                || !r.stretch_n.is_finite()
                || r.stretch_n <= 0.0
                || !r.bend.is_finite()
                || r.bend < 0.0
                || !r.bend_flat.is_finite()
                || r.bend_flat < 0.0
                || !r.twist.is_finite()
                || r.twist < 0.0
                || !r.damping.is_finite()
                || r.damping < 0.0
                || r.friction.iter().any(|&f| !f.is_finite() || f < 0.0)
            {
                return Err(err(format!("rod {ri} has invalid physical parameters")));
            }
            for (ni, owner) in node_owner[first..end].iter_mut().enumerate() {
                if *owner != usize::MAX {
                    return Err(err(format!("node {} belongs to two rods", first + ni)));
                }
                *owner = ri;
                node_meta[first + ni].rod = ri;
            }
            let e_start = all_edges.len();
            let edge_count = if closed { count } else { count - 1 };
            let mut seg_lens = Vec::with_capacity(edge_count);
            for k in 0..edge_count {
                let a = first + k;
                let b = first + (k + 1) % count;
                let rest = (node_pos[b] - node_pos[a]).length();
                if !rest.is_finite() || rest <= 1e-12 {
                    return Err(err(format!("rod {ri} segment {k} has zero length")));
                }
                let half_m = 0.5 * (r.kg_m as f64) * rest;
                node_meta[a].mass += half_m;
                node_meta[b].mass += half_m;
                node_meta[a].length += 0.5 * rest;
                node_meta[b].length += 0.5 * rest;
                all_edges.push(Edge {
                    a,
                    b,
                    rest,
                    k: (r.stretch_n as f64) / rest,
                });
                seg_lens.push(rest);
            }
            rod_edge_ranges.push(e_start..all_edges.len());

            let b_start = all_bends.len();
            let bend = r.bend as f64;
            let bend_flat = if r.bend_flat > 0.0 {
                r.bend_flat as f64
            } else {
                bend
            };
            if (bend > 0.0 || bend_flat > 0.0) && count >= 3 {
                if closed {
                    for k in 0..count {
                        let prev = (k + count - 1) % count;
                        let next = (k + 1) % count;
                        all_bends.push(BendStencil {
                            a: first + prev,
                            b: first + k,
                            c: first + next,
                            l0: seg_lens[prev],
                            l1: seg_lens[k],
                            bend,
                            bend_flat,
                        });
                    }
                } else {
                    for k in 1..count - 1 {
                        all_bends.push(BendStencil {
                            a: first + k - 1,
                            b: first + k,
                            c: first + k + 1,
                            l0: seg_lens[k - 1],
                            l1: seg_lens[k],
                            bend,
                            bend_flat,
                        });
                    }
                }
            }
            rod_bend_ranges.push(b_start..all_bends.len());
        }
        // Any orphan node not in a rod gets a small fallback mass if referenced? Reject orphans.
        if let Some(i) = node_owner.iter().position(|&o| o == usize::MAX) {
            return Err(err(format!("node {i} does not belong to any rod")));
        }

        // Validate bodies.
        let mut body_states = Vec::with_capacity(bodies.len());
        for (bi, b) in bodies.iter().enumerate() {
            let fp = b.first_point as usize;
            let pc = b.point_count as usize;
            if fp.checked_add(pc).is_none_or(|e| e > body_points.len()) {
                return Err(err(format!("body {bi} point range out of bounds")));
            }
            if b.com.iter().any(|v| !v.is_finite())
                || b.inertia.iter().any(|v| !v.is_finite())
                || !b.mass.is_finite()
                || b.mass < 0.0
                || !b.radius.is_finite()
                || b.radius < 0.0
                || b.friction.iter().any(|&f| !f.is_finite() || f < 0.0)
                || b.damping.iter().any(|&d| !d.is_finite() || d < 0.0)
            {
                return Err(err(format!("body {bi} has invalid parameters")));
            }
            let kinematic = b.kinematic != 0 || b.mass == 0.0;
            let inertia_local = if kinematic {
                DMat3::IDENTITY
            } else {
                let [ixx, iyy, izz, ixy, ixz, iyz] = b.inertia.map(|v| v as f64);
                let m = DMat3::from_cols(
                    DVec3::new(ixx, ixy, ixz),
                    DVec3::new(ixy, iyy, iyz),
                    DVec3::new(ixz, iyz, izz),
                );
                let det = m.determinant();
                if ixx <= 0.0 || iyy <= 0.0 || izz <= 0.0 || !det.is_finite() || det <= 0.0 {
                    // If caller left inertia all zeros, synthesize a small sphere inertia from radius.
                    if b.inertia == [0.0; 6] {
                        let r = (b.radius as f64).max(1e-3);
                        let i_val = 0.4 * (b.mass as f64) * r * r;
                        DMat3::from_diagonal(DVec3::splat(i_val))
                    } else {
                        return Err(err(format!(
                            "body {bi} inertia tensor must be positive-definite"
                        )));
                    }
                } else {
                    m
                }
            };
            let local_com = DVec3::new(b.com[0] as f64, b.com[1] as f64, b.com[2] as f64);
            body_states.push(BodyState {
                com_pos: local_com,
                rot: DQuat::IDENTITY,
                vel: DVec3::ZERO,
                omega: DVec3::ZERO,
                local_com,
                mass: b.mass as f64,
                inertia_local,
                kinematic,
                desc: *b,
            });
        }

        // Validate colliders and construct BVH shells (topology built on first step's vertices).
        let mut required_verts = 0usize;
        let mut bvhs = Vec::with_capacity(colliders.len());
        for (ci, c) in colliders.iter().enumerate() {
            let fv = c.first_vertex as usize;
            let vc = c.vertex_count as usize;
            let ve = fv
                .checked_add(vc)
                .ok_or_else(|| err(format!("collider {ci} vertex range overflow")))?;
            let ft = c.first_triangle as usize;
            let tc = c.triangle_count as usize;
            let te = ft
                .checked_add(tc)
                .ok_or_else(|| err(format!("collider {ci} triangle range overflow")))?;
            if te > triangles.len() {
                return Err(err(format!("collider {ci} triangle range out of bounds")));
            }
            if !c.thickness.is_finite()
                || c.thickness < 0.0
                || !c.friction.is_finite()
                || c.friction < 0.0
                || !c.depth.is_finite()
                || c.depth < 0.0
            {
                return Err(err(format!("collider {ci} has invalid parameters")));
            }
            let fg = if c.face_groups == u32::MAX {
                None
            } else {
                let fs = c.face_groups as usize;
                let fe = fs
                    .checked_add(tc)
                    .ok_or_else(|| err(format!("collider {ci} face_groups overflow")))?;
                if fe > face_groups.len() {
                    return Err(err(format!("collider {ci} face_groups out of bounds")));
                }
                Some(&face_groups[fs..fe])
            };
            let slice = &triangles[ft..te];
            for (ti, tri) in slice.iter().enumerate() {
                for &v in tri {
                    let vi = v as usize;
                    if vi < fv || vi >= ve {
                        return Err(err(format!(
                            "collider {ci} triangle {ti} vertex {vi} outside {fv}..{ve}"
                        )));
                    }
                }
            }
            required_verts = required_verts.max(ve);
            bvhs.push(ColliderBvh::new(fv, vc, slice, c.group, fg));
        }

        // Validate joints.
        let mut joint_data = Vec::with_capacity(joints.len());
        for (ji, j) in joints.iter().enumerate() {
            if j.kind > JOINT_CONE {
                return Err(err(format!("joint {ji} has unknown kind {}", j.kind)));
            }
            if j.kind == JOINT_CONE && (j.limit[0] < 0.0 || j.limit[1] < 0.0) {
                return Err(err(format!("joint {ji} cone limits must be non-negative")));
            }
            if !j.compliance.is_finite()
                || j.compliance < 0.0
                || !j.damping.is_finite()
                || j.damping < 0.0
                || j.a_at.iter().any(|v| !v.is_finite())
                || j.b_at.iter().any(|v| !v.is_finite())
                || j.a_axis.iter().any(|v| !v.is_finite())
                || j.b_axis.iter().any(|v| !v.is_finite())
                || j.limit.iter().any(|v| !v.is_finite())
            {
                return Err(err(format!("joint {ji} has invalid parameters")));
            }
            for (kind, idx) in [(j.a_kind, j.a), (j.b_kind, j.b)] {
                match kind {
                    LINK_WORLD => {}
                    LINK_NODE => {
                        if (idx as usize) >= node_count {
                            return Err(err(format!("joint {ji} node {idx} out of bounds")));
                        }
                    }
                    LINK_BODY => {
                        if (idx as usize) >= bodies.len() {
                            return Err(err(format!("joint {ji} body {idx} out of bounds")));
                        }
                    }
                    LINK_SURFACE => {
                        if (idx as usize) >= triangles.len() {
                            return Err(err(format!("joint {ji} triangle {idx} out of bounds")));
                        }
                        for &v in &triangles[idx as usize] {
                            required_verts = required_verts.max(v as usize + 1);
                        }
                    }
                    _ => return Err(err(format!("joint {ji} has unknown endpoint kind {kind}"))),
                }
            }
            let axis_a = DVec3::new(j.a_axis[0] as f64, j.a_axis[1] as f64, j.a_axis[2] as f64)
                .try_normalize()
                .unwrap_or(DVec3::Z);
            let axis_b = DVec3::new(j.b_axis[0] as f64, j.b_axis[1] as f64, j.b_axis[2] as f64)
                .try_normalize()
                .unwrap_or(axis_a);
            let ref_a = any_perp(axis_a);
            // Align ref_b with ref_a in the rest pose (identity body/world frames).
            let ref_b = (ref_a - axis_b * ref_a.dot(axis_b))
                .try_normalize()
                .unwrap_or_else(|| any_perp(axis_b));
            let node_tangent_nb = if j.kind == JOINT_WELD {
                let raw_a = DVec3::new(j.a_axis[0] as f64, j.a_axis[1] as f64, j.a_axis[2] as f64);
                let raw_b = DVec3::new(j.b_axis[0] as f64, j.b_axis[1] as f64, j.b_axis[2] as f64);
                let find_nb = |ni: usize| -> Option<(usize, f64)> {
                    let r = &rods[node_owner[ni]];
                    let first = r.first as usize;
                    let count = r.count as usize;
                    let nb = if ni == first {
                        first + 1
                    } else if ni + 1 == first + count {
                        ni - 1
                    } else {
                        return None;
                    };
                    Some((nb, (node_pos[nb] - node_pos[ni]).length()))
                };
                if j.b_kind == LINK_NODE && j.a_kind != LINK_NODE && raw_a.length_squared() > 1e-12
                {
                    find_nb(j.b as usize)
                } else if j.a_kind == LINK_NODE
                    && j.b_kind != LINK_NODE
                    && raw_b.length_squared() > 1e-12
                {
                    find_nb(j.a as usize)
                } else {
                    None
                }
            } else {
                None
            };
            joint_data.push(JointData {
                desc: *j,
                ref_a,
                ref_b,
                q_rel0: DQuat::IDENTITY,
                axis_a,
                axis_b,
                node_tangent_nb,
            });
        }

        let node_quat = compute_initial_frames(&node_pos, rods);

        // Partition rods and dynamic bodies into connected islands.
        let (islands, node_to_local, body_to_local) = build_islands(
            rods,
            &node_owner,
            &node_meta,
            &node_pos,
            &node_quat,
            &all_edges,
            &rod_edge_ranges,
            &all_bends,
            &rod_bend_ranges,
            &body_states,
            &joint_data,
            &[],
            colliders.len(),
        );

        Ok(Self {
            node_count,
            rods: rods.to_vec(),
            node_meta,
            node_pos,
            node_vel: vec![DVec3::ZERO; node_count],
            node_quat,
            bodies: body_states,
            body_points: body_points.to_vec(),
            joints: joint_data,
            pairs: Vec::new(),
            node_owner,
            all_edges,
            rod_edge_ranges,
            all_bends,
            rod_bend_ranges,
            colliders: colliders.to_vec(),
            bvhs,
            triangles: triangles.to_vec(),
            required_verts,
            prev_verts: Vec::new(),
            prev_targets: Vec::new(),
            has_prev_frame: false,
            islands,
            node_to_local,
            body_to_local,
        })
    }

    pub fn node_count(&self) -> usize {
        self.node_count
    }

    pub fn body_count(&self) -> usize {
        self.bodies.len()
    }

    /// Set body linear (COM) and angular speeds in world space: `[vx,vy,vz, wx,wy,wz]`
    /// per body (m/s, rad/s). Kinematic bodies are skipped.
    pub fn speed(&mut self, speeds: &[[f32; 6]]) -> Result<(), LinksError> {
        if speeds.len() != self.bodies.len() {
            return Err(err(format!(
                "expected {} body speeds, got {}",
                self.bodies.len(),
                speeds.len()
            )));
        }
        for (i, s) in speeds.iter().enumerate() {
            if s.iter().any(|v| !v.is_finite()) {
                return Err(err(format!("speed body {i} is not finite")));
            }
        }
        for (b, s) in self.bodies.iter_mut().zip(speeds) {
            if b.kinematic {
                continue;
            }
            b.vel = DVec3::new(s[0] as f64, s[1] as f64, s[2] as f64);
            b.omega = DVec3::new(s[3] as f64, s[4] as f64, s[5] as f64);
        }
        for isl in &mut self.islands {
            for (li, &gi) in isl.bodies.iter().enumerate() {
                let s = &speeds[gi];
                isl.bv[li] = DVec3::new(s[0] as f64, s[1] as f64, s[2] as f64);
                isl.bw_ang[li] = DVec3::new(s[3] as f64, s[4] as f64, s[5] as f64);
            }
        }
        Ok(())
    }

    /// Replace the named body-body contact pairs, merging their islands so paired
    /// bodies are solved together. Only the diagonal Hessian blocks of each body
    /// are assembled; the off-diagonal pair block is omitted to keep the band narrow.
    pub fn set_pairs(&mut self, pairs: &[LinksPair]) -> Result<(), LinksError> {
        let nb = self.bodies.len();
        let mut seen = HashSet::with_capacity(pairs.len());
        for (i, p) in pairs.iter().enumerate() {
            if p.a as usize >= nb || p.b as usize >= nb {
                return Err(err(format!("pair {i} body index out of bounds")));
            }
            if p.a == p.b {
                return Err(err(format!("pair {i} references body {} twice", p.a)));
            }
            if p.friction.iter().any(|&f| !f.is_finite() || f < 0.0) {
                return Err(err(format!("pair {i} has invalid friction")));
            }
            let key = if p.a < p.b { (p.a, p.b) } else { (p.b, p.a) };
            if !seen.insert(key) {
                return Err(err(format!("pair {i} duplicates bodies {}-{}", key.0, key.1)));
            }
        }
        if pairs == self.pairs.as_slice() {
            return Ok(());
        }
        self.pairs = pairs.to_vec();
        self.rebuild_islands();
        Ok(())
    }

    fn rebuild_islands(&mut self) {
        let (islands, node_to_local, body_to_local) = build_islands(
            &self.rods,
            &self.node_owner,
            &self.node_meta,
            &self.node_pos,
            &self.node_quat,
            &self.all_edges,
            &self.rod_edge_ranges,
            &self.all_bends,
            &self.rod_bend_ranges,
            &self.bodies,
            &self.joints,
            &self.pairs,
            self.colliders.len(),
        );
        self.islands = islands;
        self.node_to_local = node_to_local;
        self.body_to_local = body_to_local;
        for isl in &mut self.islands {
            for (li, &gi) in isl.nodes.iter().enumerate() {
                isl.v[li] = self.node_vel[gi];
            }
            for (li, &gi) in isl.bodies.iter().enumerate() {
                isl.bv[li] = self.bodies[gi].vel;
                isl.bw_ang[li] = self.bodies[gi].omega;
            }
        }
    }

    /// Set node positions and body poses (`xyz + xyzw` of body origin) at rest,
    /// clearing ALL velocity, contact, and frame-interpolation history so that a
    /// subsequent `step` (especially with `settle != 0`) is strictly history-free.
    /// Joint rest frames and axes are defined by `new`, not reset by `pose`.
    pub fn pose(&mut self, nodes: &[[f32; 3]], poses: &[[f32; 7]]) -> Result<(), LinksError> {
        if nodes.len() != self.node_count {
            return Err(err(format!(
                "expected {} nodes, got {}",
                self.node_count,
                nodes.len()
            )));
        }
        if poses.len() != self.bodies.len() {
            return Err(err(format!(
                "expected {} body poses, got {}",
                self.bodies.len(),
                poses.len()
            )));
        }
        for (i, p) in nodes.iter().enumerate() {
            if p.iter().any(|v| !v.is_finite()) {
                return Err(err(format!("pose node {i} is not finite")));
            }
        }
        for (i, p) in poses.iter().enumerate() {
            if p.iter().any(|v| !v.is_finite()) {
                return Err(err(format!("pose body {i} is not finite")));
            }
            let q = DQuat::from_xyzw(p[3] as f64, p[4] as f64, p[5] as f64, p[6] as f64);
            if q.length_squared() < 1e-20 {
                return Err(err(format!("pose body {i} has zero quaternion")));
            }
        }
        for (dst, src) in self.node_pos.iter_mut().zip(nodes) {
            *dst = DVec3::new(src[0] as f64, src[1] as f64, src[2] as f64);
        }
        self.node_vel.fill(DVec3::ZERO);
        self.node_quat = compute_initial_frames(&self.node_pos, &self.rods);
        for (b, p) in self.bodies.iter_mut().zip(poses) {
            let origin = DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64);
            let q = DQuat::from_xyzw(p[3] as f64, p[4] as f64, p[5] as f64, p[6] as f64)
                .normalize();
            b.set_pose(origin, q);
        }
        // Reset all history in every island and in frame interpolation.
        self.has_prev_frame = false;
        self.prev_verts.clear();
        self.prev_targets.clear();
        for isl in &mut self.islands {
            for (li, &gi) in isl.nodes.iter().enumerate() {
                isl.x[li] = self.node_pos[gi];
                isl.x_prev[li] = self.node_pos[gi];
                isl.v[li] = DVec3::ZERO;
                isl.q_node[li] = self.node_quat[gi];
            }
            for (li, &gi) in isl.bodies.iter().enumerate() {
                let b = &self.bodies[gi];
                isl.bx[li] = b.com_pos;
                isl.bx_prev[li] = b.com_pos;
                isl.bq[li] = b.rot;
                isl.bq_prev[li] = b.rot;
                isl.bdtheta[li] = DVec3::ZERO;
                isl.bv[li] = DVec3::ZERO;
                isl.bw_ang[li] = DVec3::ZERO;
            }
            isl.node_hints.fill(u32::MAX);
            isl.node_out.fill(DVec3::ZERO);
            isl.node_safe.fill(0.0);
            isl.node_lambda.fill(0.0);
            isl.body_hints.fill(u32::MAX);
            isl.body_out.fill(DVec3::ZERO);
            isl.body_safe.fill(0.0);
            isl.body_lambda.fill(0.0);
            isl.pair_lambda.fill(0.0);
            isl.pair_contacts.clear();
            isl.joint_prev_c.fill(DVec3::ZERO);
        }
        Ok(())
    }

    /// Advance one frame (or solve to static rest when `step.settle != 0`).
    pub fn step(
        &mut self,
        step: &LinksStep,
        vertices: &[[f32; 3]],
        targets: &[[f32; 12]],
    ) -> Result<LinksStats, LinksError> {
        let t0 = Instant::now();
        if !step.dt.is_finite() || step.dt <= 0.0 {
            return Err(err("step dt must be finite and positive"));
        }
        if step.gravity.iter().any(|v| !v.is_finite()) || step.wind.iter().any(|v| !v.is_finite()) {
            return Err(err("step gravity/wind must be finite"));
        }
        if vertices.len() < self.required_verts {
            return Err(err(format!(
                "expected at least {} collider vertices, got {}",
                self.required_verts,
                vertices.len()
            )));
        }
        if self.required_verts > 0 {
            let mut acc = 0.0f32;
            for v in &vertices[..self.required_verts] {
                acc += v[0] * 0.0 + v[1] * 0.0 + v[2] * 0.0;
            }
            if !acc.is_finite() {
                let i = vertices[..self.required_verts]
                    .iter()
                    .position(|v| v.iter().any(|c| !c.is_finite()))
                    .unwrap_or(0);
                return Err(err(format!("collider vertex {i} is not finite")));
            }
        }
        for (i, m) in targets.iter().enumerate() {
            if m.iter().any(|c| !c.is_finite()) {
                return Err(err(format!("target {i} is not finite")));
            }
        }
        if !targets.is_empty() {
            for (ji, j) in self.joints.iter().enumerate() {
                for (kind, idx) in [(j.desc.a_kind, j.desc.a), (j.desc.b_kind, j.desc.b)] {
                    if kind == LINK_WORLD && idx != u32::MAX && (idx as usize) >= targets.len() {
                        return Err(err(format!(
                            "joint {ji} world target {idx} out of bounds ({})",
                            targets.len()
                        )));
                    }
                }
            }
        }

        let settling = step.settle != 0;
        let static_frame = settling || !self.has_prev_frame || self.prev_verts.len() != vertices.len();
        if static_frame {
            self.prev_verts.clear();
            self.prev_verts.extend_from_slice(vertices);
            self.prev_targets.clear();
            self.prev_targets.extend_from_slice(targets);
        } else if self.prev_targets.len() != targets.len() {
            self.prev_targets.clear();
            self.prev_targets.extend_from_slice(targets);
        }

        // Refit shared collider BVHs once per frame.
        for bvh in &mut self.bvhs {
            bvh.update_frame(&self.prev_verts, vertices, static_frame);
        }

        let substeps = if step.substeps == 0 {
            DEFAULT_SUBSTEPS
        } else {
            step.substeps
        };
        let gravity = DVec3::new(
            step.gravity[0] as f64,
            step.gravity[1] as f64,
            step.gravity[2] as f64,
        );
        let wind = DVec3::new(step.wind[0] as f64, step.wind[1] as f64, step.wind[2] as f64);

        if settling {
            // Clear velocities and lagged contact forces so settle is strictly history-free.
            for isl in &mut self.islands {
                isl.v.fill(DVec3::ZERO);
                isl.bv.fill(DVec3::ZERO);
                isl.bw_ang.fill(DVec3::ZERO);
                isl.node_safe.fill(0.0);
                isl.body_safe.fill(0.0);
                isl.node_lambda.fill(0.0);
                isl.body_lambda.fill(0.0);
                isl.pair_lambda.fill(0.0);
                isl.joint_prev_c.fill(DVec3::ZERO);
            }
        }

        let total_substeps = if settling {
            if step.settle == 1 {
                DEFAULT_SETTLE_STEPS
            } else {
                step.settle
            }
        } else {
            substeps
        };
        let dt_sub = if settling {
            (step.dt as f64 / (substeps.min(8) as f64)).clamp(0.002, 0.015)
        } else {
            step.dt as f64 / substeps as f64
        };
        let extra_damping = if settling { 6.0 } else { 0.0 };

        let ctx = StepCtx {
            rods: &self.rods,
            node_meta: &self.node_meta,
            bodies: &self.bodies,
            body_points: &self.body_points,
            joints: &self.joints,
            pairs: &self.pairs,
            colliders: &self.colliders,
            bvhs: &self.bvhs,
            triangles: &self.triangles,
            verts0: &self.prev_verts,
            verts1: vertices,
            targets0: &self.prev_targets,
            targets1: targets,
            node_to_local: &self.node_to_local,
            body_to_local: &self.body_to_local,
            gravity,
            wind,
            extra_damping,
        };

        let mut agg = IslandStats::default();
        let mut ran_substeps = 0u32;

        // Parallelize across independent islands when there is enough work to amortize threads.
        // Each island mutates strictly its own state, so results are bit-identical regardless of thread count.
        let run_parallel = self.islands.len() >= 4 && self.node_count >= 128;
        if run_parallel {
            let mut per_island = vec![(IslandStats::default(), 0u32); self.islands.len()];
            std::thread::scope(|scope| {
                let n_threads = std::thread::available_parallelism()
                    .map_or(1, |n| n.get())
                    .min(self.islands.len());
                let chunk = self.islands.len().div_ceil(n_threads);
                for (isl_chunk, st_chunk) in self
                    .islands
                    .chunks_mut(chunk)
                    .zip(per_island.chunks_mut(chunk))
                {
                    let ctx_ref = &ctx;
                    scope.spawn(move || {
                        for (isl, st) in isl_chunk.iter_mut().zip(st_chunk.iter_mut()) {
                            *st = isl.run_frame(ctx_ref, total_substeps, dt_sub, settling);
                        }
                    });
                }
            });
            for (st, ran) in per_island {
                merge_stats(&mut agg, st);
                ran_substeps = ran_substeps.max(ran);
            }
        } else {
            for isl in &mut self.islands {
                let (st, ran) = isl.run_frame(&ctx, total_substeps, dt_sub, settling);
                merge_stats(&mut agg, st);
                ran_substeps = ran_substeps.max(ran);
            }
        }

        // Copy island states back to flat public arrays.
        for isl in &self.islands {
            for (li, &gi) in isl.nodes.iter().enumerate() {
                self.node_pos[gi] = isl.x[li];
                self.node_vel[gi] = isl.v[li];
                self.node_quat[gi] = isl.q_node[li];
            }
            for (li, &gi) in isl.bodies.iter().enumerate() {
                let b = &mut self.bodies[gi];
                b.com_pos = isl.bx[li];
                b.rot = isl.bq[li];
                b.vel = isl.bv[li];
                b.omega = isl.bw_ang[li];
            }
        }

        self.prev_verts.clear();
        self.prev_verts.extend_from_slice(vertices);
        self.prev_targets.clear();
        self.prev_targets.extend_from_slice(targets);
        self.has_prev_frame = true;

        Ok(LinksStats {
            struct_size: size_of::<LinksStats>() as u32,
            substeps: ran_substeps,
            solves: agg.solves,
            contacts: agg.contacts,
            stretch: agg.max_stretch as f32,
            penetration: agg.max_pen as f32,
            speed: agg.max_speed as f32,
            ms: t0.elapsed().as_secs_f64() as f32 * 1000.0,
        })
    }

    /// Read current node positions, node frame quaternions (`xyzw`, where `z` = tangent,
    /// `y` = outward normal, `x` = across), and body origin poses (`xyz + xyzw`).
    pub fn read(
        &self,
        nodes: Option<&mut [[f32; 3]]>,
        node_quats: Option<&mut [[f32; 4]]>,
        poses: Option<&mut [[f32; 7]]>,
    ) -> Result<(), LinksError> {
        if let Some(out) = nodes {
            if out.len() != self.node_count {
                return Err(err(format!(
                    "expected {} nodes, got {}",
                    self.node_count,
                    out.len()
                )));
            }
            for (dst, &p) in out.iter_mut().zip(&self.node_pos) {
                *dst = [p.x as f32, p.y as f32, p.z as f32];
            }
        }
        if let Some(out) = node_quats {
            if out.len() != self.node_count {
                return Err(err(format!(
                    "expected {} node_quats, got {}",
                    self.node_count,
                    out.len()
                )));
            }
            for (dst, &q) in out.iter_mut().zip(&self.node_quat) {
                *dst = [q.x as f32, q.y as f32, q.z as f32, q.w as f32];
            }
        }
        if let Some(out) = poses {
            if out.len() != self.bodies.len() {
                return Err(err(format!(
                    "expected {} poses, got {}",
                    self.bodies.len(),
                    out.len()
                )));
            }
            for (dst, b) in out.iter_mut().zip(&self.bodies) {
                let o = b.origin();
                let q = b.rot;
                *dst = [
                    o.x as f32, o.y as f32, o.z as f32, q.x as f32, q.y as f32, q.z as f32,
                    q.w as f32,
                ];
            }
        }
        Ok(())
    }
}

fn merge_stats(dst: &mut IslandStats, src: IslandStats) {
    dst.solves += src.solves;
    dst.contacts += src.contacts;
    dst.max_stretch = dst.max_stretch.max(src.max_stretch);
    dst.max_pen = dst.max_pen.max(src.max_pen);
    dst.max_speed = dst.max_speed.max(src.max_speed);
    dst.max_disp = dst.max_disp.max(src.max_disp);
}

impl Island {
    fn run_frame(
        &mut self,
        ctx: &StepCtx<'_>,
        substeps: u32,
        h: f64,
        settling: bool,
    ) -> (IslandStats, u32) {
        let mut stats = IslandStats::default();
        if self.total_dofs == 0 {
            return (stats, 0);
        }
        let mut ran = 0u32;
        let mut prev_ke = 0.0f64;
        for s in 0..substeps {
            let (alpha0, alpha1) = if settling {
                (1.0f32, 1.0f32)
            } else {
                (
                    s as f32 / substeps as f32,
                    (s + 1) as f32 / substeps as f32,
                )
            };
            let st = self.run_substep(ctx, h, alpha0, alpha1, settling);
            stats.solves += st.solves;
            stats.contacts = st.contacts;
            stats.max_pen = st.max_pen;
            stats.max_disp = st.max_disp;
            ran += 1;

            if settling {
                // Kinetic damping: whenever total kinetic energy peaks and turns down,
                // zero velocities to drain oscillations in minimal steps.
                let mut ke = 0.0f64;
                for (li, &gi) in self.nodes.iter().enumerate() {
                    ke += 0.5 * ctx.node_meta[gi].mass * self.v[li].length_squared();
                }
                for (li, &gi) in self.bodies.iter().enumerate() {
                    let b = &ctx.bodies[gi];
                    ke += 0.5 * b.mass * self.bv[li].length_squared();
                    let iw = b.world_inertia(self.bq[li]);
                    ke += 0.5 * self.bw_ang[li].dot(iw * self.bw_ang[li]);
                }
                if s > 0 && ke < prev_ke * 0.999 {
                    self.v.fill(DVec3::ZERO);
                    self.bv.fill(DVec3::ZERO);
                    self.bw_ang.fill(DVec3::ZERO);
                    prev_ke = 0.0;
                } else {
                    prev_ke = ke;
                }
                if s >= 4 && st.max_disp < 1e-7 {
                    break;
                }
            }
        }

        if settling {
            self.v.fill(DVec3::ZERO);
            self.bv.fill(DVec3::ZERO);
            self.bw_ang.fill(DVec3::ZERO);
        }

        // Update parallel-transport node frames along each rod in this island.
        self.update_node_frames(ctx);

        // Compute final stretch and speed diagnostics.
        let mut max_stretch = 0.0f64;
        for &(la, lb, rest, _) in &self.edges {
            let l = (self.x[lb] - self.x[la]).length();
            let sr = (l - rest) / rest;
            if sr > max_stretch {
                max_stretch = sr;
            }
        }
        let mut max_speed = 0.0f64;
        for &v in &self.v {
            max_speed = max_speed.max(v.length());
        }
        for &v in &self.bv {
            max_speed = max_speed.max(v.length());
        }
        stats.max_stretch = max_stretch;
        stats.max_speed = max_speed;
        (stats, ran)
    }

    fn run_substep(
        &mut self,
        ctx: &StepCtx<'_>,
        h: f64,
        alpha0: f32,
        alpha1: f32,
        settling: bool,
    ) -> IslandStats {
        let inv_h = 1.0 / h;
        let inv_h2 = inv_h * inv_h;
        let eps_u = (FRICTION_EPS_V * h).max(1e-9);

        // Save start-of-substep state and compute inertial warm-start guess.
        self.x_prev.copy_from_slice(&self.x);
        self.bx_prev.copy_from_slice(&self.bx);
        self.bq_prev.copy_from_slice(&self.bq);

        for (li, &gi) in self.nodes.iter().enumerate() {
            let rod = &ctx.rods[ctx.node_meta[gi].rod];
            let damp = rod.damping as f64 + ctx.extra_damping;
            let decay = 1.0 / (1.0 + damp * h);
            let v_pred = (self.v[li] + ctx.gravity * h) * decay;
            self.x[li] = self.x_prev[li] + v_pred * h;
        }
        for (li, &gi) in self.bodies.iter().enumerate() {
            let b = &ctx.bodies[gi];
            let dl = b.desc.damping[0] as f64 + ctx.extra_damping;
            let da = b.desc.damping[1] as f64 + ctx.extra_damping;
            let v_pred = (self.bv[li] + ctx.gravity * h) / (1.0 + dl * h);
            let w_pred = self.bw_ang[li] / (1.0 + da * h);
            self.bx[li] = self.bx_prev[li] + v_pred * h;
            let dth = w_pred * h;
            self.bdtheta[li] = dth;
            self.bq[li] = (quat_exp(dth) * self.bq_prev[li]).normalize();
        }

        // Record start-of-substep joint linear error for damping.
        for (lji, &gji) in self.joints.iter().enumerate() {
            let (pa, pb) = self.joint_points_at(
                ctx,
                &ctx.joints[gji],
                &self.x_prev,
                &self.bx_prev,
                &self.bq_prev,
                alpha0,
            );
            self.joint_prev_c[lji] = pa - pb;
        }

        // Detect contacts once per substep (with speculative margin).
        self.detect_contacts(ctx, h, alpha0, alpha1);

        // If any contact is newly active with zero lagged normal force, seed it after iter 0.
        let mut solves = 0u32;
        let max_iters = if settling { 6 } else { MAX_NEWTON };
        let tol = if settling { 1e-7 } else { (5e-4 * h).clamp(1e-7, 2e-6) };
        let mut reseeded_friction = false;
        let mut redetected = false;

        for iter in 0..max_iters {
            let e0 = self.assemble(ctx, h, alpha1, eps_u);
            self.rhs.clear();
            self.rhs.extend(self.grad.iter().map(|&g| -g));
            if !self.mat.factor_and_solve(&mut self.rhs) {
                let mut ok = false;
                let mut shift = 0.0f64;
                for attempt in 0..8 {
                    self.assemble(ctx, h, alpha1, eps_u);
                    if attempt == 0 {
                        let md = self.mat.max_diag();
                        if !md.is_finite() || md <= 0.0 {
                            break;
                        }
                        shift = (md * 1e-12).max(1e-18);
                    }
                    self.mat.add_diag_shift(shift);
                    self.rhs.clear();
                    self.rhs.extend(self.grad.iter().map(|&g| -g));
                    if self.mat.factor_and_solve(&mut self.rhs) {
                        ok = true;
                        break;
                    }
                    shift *= 10.0;
                }
                if !ok {
                    break;
                }
            }
            solves += 1;

            // Directional derivative g · dx (must be negative for descent).
            let mut dir_deriv = 0.0f64;
            let mut max_step = 0.0f64;
            for (&g, &dx) in self.grad.iter().zip(&self.rhs) {
                dir_deriv += g * dx;
                let a = dx.abs();
                if a > max_step {
                    max_step = a;
                }
            }
            if max_step < tol {
                // On the first iteration, if we had newly-penetrating contacts with zero
                // lagged friction, update lambda_n once and do one more solve.
                if !reseeded_friction && self.seed_new_friction(ctx) {
                    reseeded_friction = true;
                    continue;
                }
                break;
            }

            // Backtracking Armijo line search on the incremental potential.
            let mut alpha = 1.0f64;
            // Clamp huge single-step rotations so quat_exp stays in the linear regime.
            for (li, &dof) in self.body_dof.iter().enumerate() {
                let _ = li;
                let dth = DVec3::new(self.rhs[dof + 3], self.rhs[dof + 4], self.rhs[dof + 5]);
                let ang = dth.length();
                if ang > 0.5 {
                    alpha = alpha.min(0.5 / ang);
                }
            }
            let mut accepted = false;
            let c1 = 1e-4;
            let target_slope = if dir_deriv < 0.0 {
                c1 * dir_deriv
            } else {
                0.0
            };
            for _ in 0..16 {
                self.apply_trial(alpha);
                let e_try = self.energy_trial(ctx, h, alpha1, eps_u);
                if e_try.is_finite()
                    && (e_try <= e0 + alpha * target_slope + 1e-12 * e0.abs().max(1.0))
                {
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !accepted {
                break;
            }
            self.x.copy_from_slice(&self.x_try);
            self.bx.copy_from_slice(&self.bx_try);
            self.bq.copy_from_slice(&self.bq_try);
            self.bdtheta.copy_from_slice(&self.bdtheta_try);

            // Seed lagged friction once ONLY after normal contact has settled (never from
            // an unconverged huge initial penetration, and never re-project every pass).
            if !reseeded_friction && max_step * alpha < 1e-4 && self.seed_new_friction(ctx) {
                reseeded_friction = true;
                continue;
            }
            // If a node jumped far during the first Newton step (e.g. fast collider or stiff pull),
            // refresh the contact set once.
            if iter == 1
                && !redetected
                && (!ctx.colliders.is_empty() || !self.pairs.is_empty())
                && max_step * alpha > 0.005
            {
                redetected = true;
                self.detect_contacts(ctx, h, alpha0, alpha1);
            }
            if max_step * alpha < tol && (iter >= 1 || !reseeded_friction) {
                break;
            }
        }

        // Update lagged normal forces for the NEXT substep and measure remaining penetration.
        let nc = ctx.colliders.len();
        self.node_lambda.fill(0.0);
        self.body_lambda.fill(0.0);
        self.pair_lambda.fill(0.0);
        let mut max_pen = 0.0f64;
        let mut active_contacts = 0u32;
        for ac in &self.node_contacts {
            let gap = (self.x[ac.local_node] - ac.contact.point).dot(ac.contact.normal)
                - ac.contact.clearance;
            if gap < 0.0 {
                let pen = -gap;
                if pen > max_pen {
                    max_pen = pen;
                }
                self.node_lambda[ac.local_node * nc + ac.contact.collider] +=
                    ac.contact.stiffness * pen;
                active_contacts += 1;
            }
        }
        for ac in &self.body_contacts {
            let p = self.bx[ac.local_body] + self.bq[ac.local_body] * ac.local_r;
            let gap = (p - ac.contact.point).dot(ac.contact.normal) - ac.contact.clearance;
            if gap < 0.0 {
                let pen = -gap;
                if pen > max_pen {
                    max_pen = pen;
                }
                self.body_lambda[ac.pt_slot * nc + ac.contact.collider] += ac.contact.stiffness * pen;
                active_contacts += 1;
            }
        }
        for ac in &self.pair_contacts {
            let pa = if ac.local_a != usize::MAX {
                self.bx[ac.local_a] + self.bq[ac.local_a] * ac.ra
            } else {
                let b = &ctx.bodies[ac.global_a];
                b.com_pos + b.rot * ac.ra
            };
            let pb = if ac.local_b != usize::MAX {
                self.bx[ac.local_b] + self.bq[ac.local_b] * ac.rb
            } else {
                let b = &ctx.bodies[ac.global_b];
                b.com_pos + b.rot * ac.rb
            };
            let gap = (pa - pb).dot(ac.normal) - ac.clearance;
            if gap < 0.0 {
                let pen = -gap;
                if pen > max_pen {
                    max_pen = pen;
                }
                self.pair_lambda[ac.slot] = ac.stiffness * pen;
                active_contacts += 1;
            }
        }

        // Update velocities from converged positions (implicit Euler).
        let mut max_disp = 0.0f64;
        for li in 0..self.nodes.len() {
            let dx = self.x[li] - self.x_prev[li];
            let dl = dx.length();
            max_disp = max_disp.max(dl);
            self.v[li] = dx * inv_h;
            for s in &mut self.node_safe[li * nc..(li + 1) * nc] {
                *s = (*s - dl).max(0.0);
            }
        }
        for li in 0..self.bodies.len() {
            let dx = self.bx[li] - self.bx_prev[li];
            max_disp = max_disp.max(dx.length()).max(self.bdtheta[li].length());
            self.bv[li] = dx * inv_h;
            self.bw_ang[li] = self.bdtheta[li] * inv_h;
        }
        self.body_safe.fill(0.0);
        let _ = inv_h2;

        IslandStats {
            solves,
            contacts: active_contacts,
            max_stretch: 0.0,
            max_pen,
            max_speed: 0.0,
            max_disp,
        }
    }

    fn seed_new_friction(&mut self, ctx: &StepCtx<'_>) -> bool {
        let mut changed = false;
        for ac in &mut self.node_contacts {
            if ac.contact.mu_s > 0.0 && ac.contact.lambda_n == 0.0 {
                let gap = (self.x[ac.local_node] - ac.contact.point).dot(ac.contact.normal)
                    - ac.contact.clearance;
                if gap < 0.0 {
                    ac.contact.lambda_n = ac.contact.stiffness * (-gap);
                    changed = true;
                }
            }
        }
        for ac in &mut self.body_contacts {
            if ac.contact.mu_s > 0.0 && ac.contact.lambda_n == 0.0 {
                let p = self.bx[ac.local_body] + self.bq[ac.local_body] * ac.local_r;
                let gap = (p - ac.contact.point).dot(ac.contact.normal) - ac.contact.clearance;
                if gap < 0.0 {
                    ac.contact.lambda_n = ac.contact.stiffness * (-gap);
                    changed = true;
                }
            }
        }
        for ac in &mut self.pair_contacts {
            if ac.mu_s > 0.0 && ac.lambda_n == 0.0 {
                let pa = if ac.local_a != usize::MAX {
                    self.bx[ac.local_a] + self.bq[ac.local_a] * ac.ra
                } else {
                    let b = &ctx.bodies[ac.global_a];
                    b.com_pos + b.rot * ac.ra
                };
                let pb = if ac.local_b != usize::MAX {
                    self.bx[ac.local_b] + self.bq[ac.local_b] * ac.rb
                } else {
                    let b = &ctx.bodies[ac.global_b];
                    b.com_pos + b.rot * ac.rb
                };
                let gap = (pa - pb).dot(ac.normal) - ac.clearance;
                if gap < 0.0 {
                    ac.lambda_n = ac.stiffness * (-gap);
                    changed = true;
                }
            }
        }
        changed
    }

    fn detect_contacts(&mut self, ctx: &StepCtx<'_>, h: f64, alpha0: f32, alpha1: f32) {
        self.node_contacts.clear();
        self.body_contacts.clear();
        self.pair_contacts.clear();
        self.detect_pair_contacts(ctx, h);
        let nc = ctx.colliders.len();
        if nc == 0 {
            return;
        }
        let inv_h2 = 1.0 / (h * h);
        for (li, &gi) in self.nodes.iter().enumerate() {
            let meta = ctx.node_meta[gi];
            let rod = &ctx.rods[meta.rod];
            if rod.collide == 0 {
                continue;
            }
            let radius = rod.radius as f64;
            let bridge = if rod.bridge > 0.0 {
                rod.bridge as f64
            } else {
                radius
            };
            // Contact stiffness: stiff enough for <0.1 mm penetration under heavy loads & 5 m/s impacts,
            // while remaining well-conditioned in f64.
            let k_c = (1e4 * meta.mass * inv_h2).clamp(1e5, 1e7);
            let margin = (self.x[li] - self.x_prev[li]).length().max(radius * 0.5).max(1e-3);
            let q = ContactQuery {
                x: self.x[li],
                x_prev: self.x_prev[li],
                radius,
                bridge,
                layer: rod.layer,
                collide_mask: rod.collide,
                friction: rod.friction,
                stiffness: k_c,
                alpha0,
                alpha1,
                margin,
            };
            let range = li * nc..(li + 1) * nc;
            self.scratch_contacts.clear();
            query_point_contacts(
                &q,
                ctx.colliders,
                ctx.bvhs,
                ctx.verts0,
                ctx.verts1,
                &mut self.node_hints[range.clone()],
                &mut self.node_out[range.clone()],
                &mut self.node_safe[range.clone()],
                &self.node_lambda[range],
                &mut self.scratch_hits,
                &mut self.scratch_contacts,
            );
            for &c in &self.scratch_contacts {
                self.node_contacts.push(ActiveNodeContact {
                    local_node: li,
                    contact: c,
                });
            }
        }

        for (li, &gi) in self.bodies.iter().enumerate() {
            let b = &ctx.bodies[gi];
            if b.desc.collide == 0 {
                continue;
            }
            let radius = b.desc.radius as f64;
            let k_c = (1e4 * b.mass * inv_h2).clamp(1e5, 1e9);
            let fp = b.desc.first_point as usize;
            let pc = b.desc.point_count as usize;
            let pt_base = self.body_pt_offsets[li];
            let count = pc.max(1);
            for k in 0..count {
                let local_r = if pc == 0 {
                    DVec3::ZERO
                } else {
                    let p = ctx.body_points[fp + k];
                    DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64) - b.local_com
                };
                let wp = self.bx[li] + self.bq[li] * local_r;
                let wp_prev = self.bx_prev[li] + self.bq_prev[li] * local_r;
                let margin = (wp - wp_prev).length().max(radius * 0.5).max(1e-3);
                let q = ContactQuery {
                    x: wp,
                    x_prev: wp_prev,
                    radius,
                    bridge: radius,
                    layer: b.desc.layer,
                    collide_mask: b.desc.collide,
                    friction: b.desc.friction,
                    stiffness: k_c,
                    alpha0,
                    alpha1,
                    margin,
                };
                let slot = pt_base + k;
                let range = slot * nc..(slot + 1) * nc;
                self.scratch_contacts.clear();
                query_point_contacts(
                    &q,
                    ctx.colliders,
                    ctx.bvhs,
                    ctx.verts0,
                    ctx.verts1,
                    &mut self.body_hints[range.clone()],
                    &mut self.body_out[range.clone()],
                    &mut self.body_safe[range.clone()],
                    &self.body_lambda[range],
                    &mut self.scratch_hits,
                    &mut self.scratch_contacts,
                );
                for &c in &self.scratch_contacts {
                    self.body_contacts.push(ActiveBodyContact {
                        local_body: li,
                        pt_slot: slot,
                        local_r,
                        contact: c,
                    });
                }
            }
        }
    }

    fn detect_pair_contacts(&mut self, ctx: &StepCtx<'_>, h: f64) {
        let inv_h2 = 1.0 / (h * h);
        for (slot, &gpi) in self.pairs.iter().enumerate() {
            let pair = &ctx.pairs[gpi];
            let ga = pair.a as usize;
            let gb = pair.b as usize;
            let ba = &ctx.bodies[ga];
            let bb = &ctx.bodies[gb];
            let la = ctx.body_to_local[ga];
            let lb = ctx.body_to_local[gb];
            if la == usize::MAX && lb == usize::MAX {
                continue;
            }
            let (bx_a, bq_a, bx_a_prev, bq_a_prev) = if la != usize::MAX {
                (
                    self.bx[la],
                    self.bq[la],
                    self.bx_prev[la],
                    self.bq_prev[la],
                )
            } else {
                (ba.com_pos, ba.rot, ba.com_pos, ba.rot)
            };
            let (bx_b, bq_b, bx_b_prev, bq_b_prev) = if lb != usize::MAX {
                (
                    self.bx[lb],
                    self.bq[lb],
                    self.bx_prev[lb],
                    self.bq_prev[lb],
                )
            } else {
                (bb.com_pos, bb.rot, bb.com_pos, bb.rot)
            };
            let collect = |b: &BodyState,
                           bx: DVec3,
                           bq: DQuat,
                           bx_prev: DVec3,
                           bq_prev: DQuat|
             -> (Vec<DVec3>, f64) {
                let pc = b.desc.point_count as usize;
                let fp = b.desc.first_point as usize;
                let count = pc.max(1);
                let mut pts = Vec::with_capacity(count);
                let mut max_disp = 0.0f64;
                for k in 0..count {
                    let local_r = if pc == 0 {
                        DVec3::ZERO
                    } else {
                        let p = ctx.body_points[fp + k];
                        DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64) - b.local_com
                    };
                    let wp = bx + bq * local_r;
                    let wp_prev = bx_prev + bq_prev * local_r;
                    max_disp = max_disp.max((wp - wp_prev).length());
                    pts.push(wp);
                }
                (pts, max_disp)
            };
            let (pts_a, disp_a) = collect(ba, bx_a, bq_a, bx_a_prev, bq_a_prev);
            let (pts_b, disp_b) = collect(bb, bx_b, bq_b, bx_b_prev, bq_b_prev);
            let Some((wa, wb, dist)) = nearest_capsule_chain_points(&pts_a, &pts_b) else {
                continue;
            };
            let radius_a = ba.desc.radius as f64;
            let radius_b = bb.desc.radius as f64;
            let clearance = radius_a + radius_b;
            let gap = dist - clearance;
            let margin =
                disp_a + disp_b + (radius_a.max(radius_b) * 0.5).max(1e-3);
            if gap > margin {
                continue;
            }
            let normal = if dist > 1e-12 {
                (wa - wb) / dist
            } else {
                (bx_a - bx_b).try_normalize().unwrap_or(DVec3::Z)
            };
            let ra = bq_a.conjugate() * (wa - bx_a);
            let rb = bq_b.conjugate() * (wb - bx_b);
            let (m_eff, scale_a, scale_b) = match (la != usize::MAX, lb != usize::MAX) {
                (true, true) => {
                    let ma = ba.mass;
                    let mb = bb.mass;
                    if ma + mb > 1e-12 {
                        let me = ma * mb / (ma + mb);
                        (me, ma / me, mb / me)
                    } else {
                        (0.0, 0.0, 0.0)
                    }
                }
                (true, false) => (ba.mass, 1.0, 0.0),
                (false, true) => (bb.mass, 0.0, 1.0),
                (false, false) => continue,
            };
            if m_eff <= 0.0 {
                continue;
            }
            let k_c = (1e4 * m_eff * inv_h2).clamp(1e5, 1e9);
            let mu_s = pair.friction[0] as f64;
            let mu_k = if pair.friction[1] > 0.0 {
                pair.friction[1] as f64
            } else {
                mu_s
            };
            let lagged = self.pair_lambda[slot];
            self.pair_contacts.push(ActivePairContact {
                slot,
                local_a: la,
                local_b: lb,
                global_a: ga,
                global_b: gb,
                ra,
                rb,
                normal,
                clearance,
                mu_s,
                mu_k,
                lambda_n: lagged,
                stiffness: k_c,
                hess_a: scale_a,
                hess_b: scale_b,
            });
        }
    }

    fn apply_trial(&mut self, alpha: f64) {
        for (li, &dof) in self.node_dof.iter().enumerate() {
            let dx = DVec3::new(self.rhs[dof], self.rhs[dof + 1], self.rhs[dof + 2]);
            self.x_try[li] = self.x[li] + dx * alpha;
        }
        for (li, &dof) in self.body_dof.iter().enumerate() {
            let dx = DVec3::new(self.rhs[dof], self.rhs[dof + 1], self.rhs[dof + 2]);
            let dth = DVec3::new(self.rhs[dof + 3], self.rhs[dof + 4], self.rhs[dof + 5]);
            self.bx_try[li] = self.bx[li] + dx * alpha;
            let step_th = dth * alpha;
            self.bq_try[li] = (quat_exp(step_th) * self.bq[li]).normalize();
            self.bdtheta_try[li] = quat_log(self.bq_try[li] * self.bq_prev[li].conjugate());
        }
    }

    #[inline]
    fn joint_stiffness(&self, j: &LinksJoint, inv_h2: f64) -> (f64, f64) {
        let base_lin = (self.max_stretch_k * 1e2)
            .max(self.total_mass * inv_h2 * 1e5)
            .max(1e6);
        let cap = (self.min_mass * inv_h2 * 1e10).max(1e8);
        let k_rigid = base_lin.min(cap).max(1e6);
        let k_lin = if j.compliance > 0.0 {
            (1.0 / (j.compliance as f64)).min(k_rigid)
        } else {
            k_rigid
        };
        let k_ang = if j.compliance > 0.0 {
            (1.0 / (j.compliance as f64)).min(k_rigid)
        } else {
            (self.total_mass * inv_h2 * 1e4).clamp(1e5, 1e9)
        };
        (k_lin, k_ang)
    }

    #[allow(clippy::too_many_arguments)]
    fn endpoint_pose(
        &self,
        ctx: &StepCtx<'_>,
        kind: u32,
        idx: u32,
        at: [f32; 3],
        xs: &[DVec3],
        bxs: &[DVec3],
        bqs: &[DQuat],
        alpha: f32,
    ) -> (DVec3, DQuat, DVec3) {
        let at_v = DVec3::new(at[0] as f64, at[1] as f64, at[2] as f64);
        match kind {
            LINK_WORLD => {
                let (t, q) = sample_target(ctx.targets0, ctx.targets1, idx, alpha);
                (t + q * at_v, q, DVec3::ZERO)
            }
            LINK_NODE => {
                let li = ctx.node_to_local[idx as usize];
                (xs[li], DQuat::IDENTITY, DVec3::ZERO)
            }
            LINK_BODY => {
                let b = &ctx.bodies[idx as usize];
                if b.kinematic {
                    let r = b.rot * (at_v - b.local_com);
                    (b.com_pos + r, b.rot, DVec3::ZERO)
                } else {
                    let li = ctx.body_to_local[idx as usize];
                    let q = bqs[li];
                    let r = q * (at_v - b.local_com);
                    (bxs[li] + r, q, r)
                }
            }
            LINK_SURFACE => {
                let tri = ctx.triangles[idx as usize];
                let s = 1.0 - alpha as f64;
                let a = alpha as f64;
                let vp = |vi: u32| -> DVec3 {
                    let p0 = ctx.verts0[vi as usize];
                    let p1 = ctx.verts1[vi as usize];
                    DVec3::new(
                        p0[0] as f64 * s + p1[0] as f64 * a,
                        p0[1] as f64 * s + p1[1] as f64 * a,
                        p0[2] as f64 * s + p1[2] as f64 * a,
                    )
                };
                let v0 = vp(tri[0]);
                let v1 = vp(tri[1]);
                let v2 = vp(tri[2]);
                let p = v0 * at_v.x + v1 * at_v.y + v2 * at_v.z;
                let e1 = (v1 - v0).try_normalize().unwrap_or(DVec3::X);
                let n = (v1 - v0).cross(v2 - v0).try_normalize().unwrap_or(DVec3::Z);
                let e2 = n.cross(e1).normalize_or_zero();
                let q = DQuat::from_mat3(&DMat3::from_cols(e1, e2, n));
                (p, q, DVec3::ZERO)
            }
            _ => (DVec3::ZERO, DQuat::IDENTITY, DVec3::ZERO),
        }
    }

    fn joint_points_at(
        &self,
        ctx: &StepCtx<'_>,
        jd: &JointData,
        xs: &[DVec3],
        bxs: &[DVec3],
        bqs: &[DQuat],
        alpha: f32,
    ) -> (DVec3, DVec3) {
        let j = &jd.desc;
        let (pa, _, _) = self.endpoint_pose(ctx, j.a_kind, j.a, j.a_at, xs, bxs, bqs, alpha);
        let (pb, _, _) = self.endpoint_pose(ctx, j.b_kind, j.b, j.b_at, xs, bxs, bqs, alpha);
        (pa, pb)
    }

    /// Assemble incremental potential energy, gradient, and SPD banded Hessian at `(x, bx, bq)`.
    fn assemble(&mut self, ctx: &StepCtx<'_>, h: f64, alpha1: f32, eps_u: f64) -> f64 {
        let inv_h = 1.0 / h;
        let inv_h2 = inv_h * inv_h;
        self.mat.reset(self.total_dofs, self.bw);
        self.grad.clear();
        self.grad.resize(self.total_dofs, 0.0);
        let mut energy = 0.0f64;

        // 1. Node inertia, damping, gravity, wind.
        let has_wind = ctx.wind.length_squared() > 0.0;
        for (li, &gi) in self.nodes.iter().enumerate() {
            let meta = ctx.node_meta[gi];
            let rod = &ctx.rods[meta.rod];
            let m = meta.mass;
            let damp = rod.damping as f64 + ctx.extra_damping;
            let dx = self.x[li] - self.x_prev[li];
            let res = dx - self.v[li] * h;
            let mut f_ext = ctx.gravity * m;
            if has_wind {
                let v_rel = ctx.wind - self.v[li];
                let width = (2.0 * (rod.radius.max(rod.half_width) as f64)).max(1e-4);
                f_ext += v_rel * (0.5 * 1.225 * width * meta.length * v_rel.length());
            }
            energy += 0.5 * m * inv_h2 * res.length_squared()
                + 0.5 * m * damp * inv_h * dx.length_squared()
                - f_ext.dot(dx);
            let g = res * (m * inv_h2) + dx * (m * damp * inv_h) - f_ext;
            let dof = self.node_dof[li];
            add_vec3(&mut self.grad, dof, g);
            let diag = m * (inv_h2 + damp * inv_h);
            self.mat.add_diag3(dof, DMat3::from_diagonal(DVec3::splat(diag)));
        }

        // 2. Body inertia, damping, gravity, gyroscopic torque.
        for (li, &gi) in self.bodies.iter().enumerate() {
            let b = &ctx.bodies[gi];
            let m = b.mass;
            let dl = b.desc.damping[0] as f64 + ctx.extra_damping;
            let da = b.desc.damping[1] as f64 + ctx.extra_damping;
            let dx = self.bx[li] - self.bx_prev[li];
            let res = dx - self.bv[li] * h;
            let f_ext = ctx.gravity * m;
            energy += 0.5 * m * inv_h2 * res.length_squared()
                + 0.5 * m * dl * inv_h * dx.length_squared()
                - f_ext.dot(dx);
            let dof = self.body_dof[li];
            add_vec3(
                &mut self.grad,
                dof,
                res * (m * inv_h2) + dx * (m * dl * inv_h) - f_ext,
            );
            self.mat.add_diag3(
                dof,
                DMat3::from_diagonal(DVec3::splat(m * (inv_h2 + dl * inv_h))),
            );

            let iw = b.world_inertia(self.bq[li]);
            let dth = self.bdtheta[li];
            let rth = dth - self.bw_ang[li] * h;
            energy += 0.5 * inv_h2 * rth.dot(iw * rth) + 0.5 * da * inv_h * dth.dot(iw * dth);
            let gyro = dth.cross(iw * dth) * inv_h2;
            let g_th = (iw * rth) * inv_h2 + (iw * dth) * (da * inv_h) + gyro;
            add_vec3(&mut self.grad, dof + 3, g_th);
            self.mat.add_diag3(dof + 3, iw * (inv_h2 + da * inv_h));
        }

        // 3. Rod stretch with FULL geometric Hessian (tension term across edge).
        for &(la, lb, rest, k) in &self.edges {
            let d = self.x[lb] - self.x[la];
            let len = d.length();
            if len <= 1e-15 {
                continue;
            }
            let t = d / len;
            let dl = len - rest;
            energy += 0.5 * k * dl * dl;
            let g = t * (k * dl);
            let tt = outer3(t, t);
            // Exact Hessian: k * t t^T + (T / L) * (I - t t^T), SPD-projected when T < 0.
            let c_perp = (k * (1.0 - rest / len)).max(0.0);
            let hess = tt * k + (DMat3::IDENTITY - tt) * c_perp;
            let da = self.node_dof[la];
            let db = self.node_dof[lb];
            add_vec3(&mut self.grad, da, -g);
            add_vec3(&mut self.grad, db, g);
            self.mat.add_diag3(da, hess);
            self.mat.add_diag3(db, hess);
            self.mat.add_sym_block3(da, db, -hess);
        }

        // 4. Rod bending (isotropic or anisotropic flatwise/edgewise).
        for &(la, lb, lc, l0, l1, bend, bend_flat) in &self.bends {
            let l_bar = 0.5 * (l0 + l1);
            let inv_lb = 1.0 / l_bar;
            let w = [1.0 / l0, -(1.0 / l0 + 1.0 / l1), 1.0 / l1];
            let c = self.x[la] * w[0] + self.x[lb] * w[1] + self.x[lc] * w[2];
            let b_mat = if (bend_flat - bend).abs() > 1e-15 {
                let n = self.q_node[lb] * DVec3::Y;
                let nn = outer3(n, n);
                (nn * bend_flat + (DMat3::IDENTITY - nn) * bend) * inv_lb
            } else {
                DMat3::from_diagonal(DVec3::splat(bend * inv_lb))
            };
            let bc = b_mat * c;
            energy += 0.5 * c.dot(bc);
            let dofs = [self.node_dof[la], self.node_dof[lb], self.node_dof[lc]];
            for i in 0..3 {
                add_vec3(&mut self.grad, dofs[i], bc * w[i]);
                self.mat.add_diag3(dofs[i], b_mat * (w[i] * w[i]));
                for j in (i + 1)..3 {
                    self.mat.add_sym_block3(dofs[i], dofs[j], b_mat * (w[i] * w[j]));
                }
            }
        }

        // 5. Joints (POINT, HINGE + limits, WELD, CONE + swing/twist limits).
        for (lji, &gji) in self.joints.iter().enumerate() {
            let jd = &ctx.joints[gji];
            let j = &jd.desc;
            let (k_lin, k_ang) = self.joint_stiffness(j, inv_h2);
            let d_lin = (j.damping as f64) * inv_h;
            let (pa, qa, ra) = self.endpoint_pose(
                ctx, j.a_kind, j.a, j.a_at, &self.x, &self.bx, &self.bq, alpha1,
            );
            let (pb, qb, rb) = self.endpoint_pose(
                ctx, j.b_kind, j.b, j.b_at, &self.x, &self.bx, &self.bq, alpha1,
            );
            let c = pa - pb;
            let dc = c - self.joint_prev_c[lji];
            energy += 0.5 * k_lin * c.length_squared() + 0.5 * d_lin * dc.length_squared();
            let f = c * k_lin + dc * d_lin;
            let k_eff = k_lin + d_lin;
            let da = self.endpoint_dofs(ctx, j.a_kind, j.a);
            let db = self.endpoint_dofs(ctx, j.b_kind, j.b);
            add_point_constraint(&mut self.mat, &mut self.grad, da, ra, db, rb, f, k_eff);

            if j.kind == JOINT_HINGE {
                let ua = (qa * jd.axis_a).normalize_or_zero();
                let ub = (qb * jd.axis_b).normalize_or_zero();
                // Align ub with ua (2 DOFs perpendicular to ua).
                let q_align = DQuat::from_rotation_arc(ua, ub);
                let c_rot = quat_log(q_align); // ~ ua x ub; delta(c_rot) ~ P * (dth_b - dth_a)
                let p_perp = DMat3::IDENTITY - outer3(ua, ua);
                energy += 0.5 * k_ang * c_rot.length_squared();
                add_rot_constraint(
                    &mut self.mat,
                    &mut self.grad,
                    da.1,
                    db.1,
                    c_rot * k_ang,
                    p_perp * k_ang,
                );

                // Hinge angle limits (active when limit[0] < limit[1]).
                let lo = j.limit[0] as f64;
                let hi = j.limit[1] as f64;
                if lo < hi {
                    let phi = hinge_angle(qa, qb, ua, jd.ref_a, jd.ref_b);
                    let viol = if phi < lo {
                        phi - lo
                    } else if phi > hi {
                        phi - hi
                    } else {
                        0.0
                    };
                    if viol != 0.0 {
                        energy += 0.5 * k_ang * viol * viol;
                        let uu = outer3(ua, ua) * k_ang;
                        add_rot_constraint(
                            &mut self.mat,
                            &mut self.grad,
                            da.1,
                            db.1,
                            ua * (k_ang * viol),
                            uu,
                        );
                    }
                }
                // Hinge angular damping along axis.
                if j.damping > 0.0 {
                    let dth_a = da.1.map_or(DVec3::ZERO, |_| {
                        self.bdtheta[ctx.body_to_local[j.a as usize]]
                    });
                    let dth_b = db.1.map_or(DVec3::ZERO, |_| {
                        self.bdtheta[ctx.body_to_local[j.b as usize]]
                    });
                    let dphi = ua.dot(dth_b - dth_a);
                    let kd = (j.damping as f64) * inv_h;
                    energy += 0.5 * kd * dphi * dphi;
                    add_rot_constraint(
                        &mut self.mat,
                        &mut self.grad,
                        da.1,
                        db.1,
                        ua * (kd * dphi),
                        outer3(ua, ua) * kd,
                    );
                }
            } else if j.kind == JOINT_CONE {
                let ua = (qa * jd.axis_a).normalize_or_zero();
                let ub = (qb * jd.axis_b).normalize_or_zero();
                let max_swing = j.limit[0] as f64;
                if max_swing < std::f64::consts::PI {
                    let theta = ua.dot(ub).clamp(-1.0, 1.0).acos();
                    if theta > max_swing {
                        let viol = theta - max_swing;
                        energy += 0.5 * k_ang * viol * viol;
                        let n = ua
                            .cross(ub)
                            .try_normalize()
                            .unwrap_or_else(|| any_perp(ua));
                        add_rot_constraint(
                            &mut self.mat,
                            &mut self.grad,
                            da.1,
                            db.1,
                            n * (k_ang * viol),
                            outer3(n, n) * k_ang,
                        );
                    }
                }
                let max_twist = j.limit[1] as f64;
                if max_twist < std::f64::consts::PI {
                    let (phi, g_twist) = cone_twist_angle_grad(qa, qb, jd.axis_a);
                    let viol = if phi > max_twist {
                        phi - max_twist
                    } else if phi < -max_twist {
                        phi + max_twist
                    } else {
                        0.0
                    };
                    if viol != 0.0 {
                        energy += 0.5 * k_ang * viol * viol;
                        add_rot_constraint(
                            &mut self.mat,
                            &mut self.grad,
                            da.1,
                            db.1,
                            g_twist * (k_ang * viol),
                            outer3(g_twist, g_twist) * k_ang,
                        );
                    }
                }
            } else if j.kind == JOINT_WELD {
                if da.1.is_some() || db.1.is_some() {
                    let q_target = qa * jd.q_rel0;
                    let c_rot = quat_log(qb * q_target.conjugate());
                    energy += 0.5 * k_ang * c_rot.length_squared();
                    add_rot_constraint(
                        &mut self.mat,
                        &mut self.grad,
                        da.1,
                        db.1,
                        c_rot * k_ang,
                        DMat3::from_diagonal(DVec3::splat(k_ang)),
                    );
                } else if let Some((nb_g, seg_len)) = jd.node_tangent_nb {
                    // Cantilever tangent pin for a rod endpoint welded to world/surface.
                    let (root_p, dir) = if j.b_kind == LINK_NODE {
                        (pa, (qa * jd.axis_a).normalize_or_zero())
                    } else {
                        (pb, (qb * jd.axis_b).normalize_or_zero())
                    };
                    let nb_l = ctx.node_to_local[nb_g];
                    let target = root_p + dir * seg_len;
                    let err_v = self.x[nb_l] - target;
                    let k_t = (self.max_stretch_k * 0.1).max(1e3).min(k_lin);
                    energy += 0.5 * k_t * err_v.length_squared();
                    let dof = self.node_dof[nb_l];
                    add_vec3(&mut self.grad, dof, err_v * k_t);
                    self.mat.add_diag3(dof, DMat3::from_diagonal(DVec3::splat(k_t)));
                }
            }
        }

        // 6. Node contacts (normal + lagged Coulomb friction).
        for ac in &self.node_contacts {
            let li = ac.local_node;
            let dof = self.node_dof[li];
            let x = self.x[li];
            if let Some((g, hm, pen)) = normal_grad_hess(&ac.contact, x) {
                energy += 0.5 * ac.contact.stiffness * pen * pen;
                add_vec3(&mut self.grad, dof, g);
                self.mat.add_diag3(dof, hm);
            }
            let f_drive = -DVec3::new(self.grad[dof], self.grad[dof + 1], self.grad[dof + 2]);
            if let Some((gf, hf)) = friction_grad_hess(&ac.contact, x, self.x_prev[li], eps_u, f_drive) {
                energy += friction_energy(&ac.contact, x, self.x_prev[li], eps_u);
                add_vec3(&mut self.grad, dof, gf);
                self.mat.add_diag3(dof, hf);
            }
        }

        // 7. Body contacts (normal + lagged Coulomb friction).
        for ac in &self.body_contacts {
            let li = ac.local_body;
            let dof = self.body_dof[li];
            let r = self.bq[li] * ac.local_r;
            let p = self.bx[li] + r;
            let p_prev = self.bx_prev[li] + self.bq_prev[li] * ac.local_r;
            let s = skew(r); // dp = dx - [r]_x dth = dx + s^T dth
            if let Some((g, hm, pen)) = normal_grad_hess(&ac.contact, p) {
                energy += 0.5 * ac.contact.stiffness * pen * pen;
                add_body_point_gh(&mut self.mat, &mut self.grad, dof, s, g, hm);
            }
            let f_drive = -DVec3::new(self.grad[dof], self.grad[dof + 1], self.grad[dof + 2]);
            if let Some((gf, hf)) = friction_grad_hess(&ac.contact, p, p_prev, eps_u, f_drive) {
                energy += friction_energy(&ac.contact, p, p_prev, eps_u);
                add_body_point_gh(&mut self.mat, &mut self.grad, dof, s, gf, hf);
            }
        }

        // 8. Pair contacts (normal + lagged Coulomb friction), diagonal Hessian blocks only.
        for ac in &self.pair_contacts {
            let pa = if ac.local_a != usize::MAX {
                self.bx[ac.local_a] + self.bq[ac.local_a] * ac.ra
            } else {
                let b = &ctx.bodies[ac.global_a];
                b.com_pos + b.rot * ac.ra
            };
            let pb = if ac.local_b != usize::MAX {
                self.bx[ac.local_b] + self.bq[ac.local_b] * ac.rb
            } else {
                let b = &ctx.bodies[ac.global_b];
                b.com_pos + b.rot * ac.rb
            };
            let pa_prev = if ac.local_a != usize::MAX {
                self.bx_prev[ac.local_a] + self.bq_prev[ac.local_a] * ac.ra
            } else {
                let b = &ctx.bodies[ac.global_a];
                b.com_pos + b.rot * ac.ra
            };
            let pb_prev = if ac.local_b != usize::MAX {
                self.bx_prev[ac.local_b] + self.bq_prev[ac.local_b] * ac.rb
            } else {
                let b = &ctx.bodies[ac.global_b];
                b.com_pos + b.rot * ac.rb
            };
            let r_rel = pa - pb;
            let gap = r_rel.dot(ac.normal) - ac.clearance;
            if gap < 0.0 {
                energy += 0.5 * ac.stiffness * gap * gap;
                let g = ac.normal * (ac.stiffness * gap);
                let hm = outer3(ac.normal, ac.normal);
                if ac.local_a != usize::MAX {
                    let ra = self.bq[ac.local_a] * ac.ra;
                    let sa = skew(ra);
                    let dof = self.body_dof[ac.local_a];
                    add_body_point_gh(
                        &mut self.mat,
                        &mut self.grad,
                        dof,
                        sa,
                        g,
                        hm * (ac.stiffness * ac.hess_a),
                    );
                }
                if ac.local_b != usize::MAX {
                    let rb = self.bq[ac.local_b] * ac.rb;
                    let sb = skew(rb);
                    let dof = self.body_dof[ac.local_b];
                    add_body_point_gh(
                        &mut self.mat,
                        &mut self.grad,
                        dof,
                        sb,
                        -g,
                        hm * (ac.stiffness * ac.hess_b),
                    );
                }
            }
            let syn = Contact {
                point: DVec3::ZERO,
                normal: ac.normal,
                clearance: 0.0,
                disp: DVec3::ZERO,
                mu_s: ac.mu_s,
                mu_k: ac.mu_k,
                lambda_n: ac.lambda_n,
                collider: 0,
                tri: 0,
                stiffness: ac.stiffness,
            };
            let ga = if ac.local_a != usize::MAX {
                let d = self.body_dof[ac.local_a];
                DVec3::new(self.grad[d], self.grad[d + 1], self.grad[d + 2])
            } else {
                DVec3::ZERO
            };
            let gb = if ac.local_b != usize::MAX {
                let d = self.body_dof[ac.local_b];
                DVec3::new(self.grad[d], self.grad[d + 1], self.grad[d + 2])
            } else {
                DVec3::ZERO
            };
            let f_drive = -(ga - gb);
            let r_prev = pa_prev - pb_prev;
            if let Some((gf, hf)) = friction_grad_hess(&syn, r_rel, r_prev, eps_u, f_drive) {
                energy += friction_energy(&syn, r_rel, r_prev, eps_u);
                if ac.local_a != usize::MAX {
                    let ra = self.bq[ac.local_a] * ac.ra;
                    let sa = skew(ra);
                    let dof = self.body_dof[ac.local_a];
                    add_body_point_gh(
                        &mut self.mat,
                        &mut self.grad,
                        dof,
                        sa,
                        gf,
                        hf * ac.hess_a,
                    );
                }
                if ac.local_b != usize::MAX {
                    let rb = self.bq[ac.local_b] * ac.rb;
                    let sb = skew(rb);
                    let dof = self.body_dof[ac.local_b];
                    add_body_point_gh(
                        &mut self.mat,
                        &mut self.grad,
                        dof,
                        sb,
                        -gf,
                        hf * ac.hess_b,
                    );
                }
            }
        }

        energy
    }

    /// Evaluate incremental potential energy at the trial state `(x_try, bx_try, bq_try)`.
    fn energy_trial(&self, ctx: &StepCtx<'_>, h: f64, alpha1: f32, eps_u: f64) -> f64 {
        let inv_h = 1.0 / h;
        let inv_h2 = inv_h * inv_h;
        let mut energy = 0.0f64;

        let has_wind = ctx.wind.length_squared() > 0.0;
        for (li, &gi) in self.nodes.iter().enumerate() {
            let meta = ctx.node_meta[gi];
            let rod = &ctx.rods[meta.rod];
            let m = meta.mass;
            let damp = rod.damping as f64 + ctx.extra_damping;
            let dx = self.x_try[li] - self.x_prev[li];
            let res = dx - self.v[li] * h;
            let mut f_ext = ctx.gravity * m;
            if has_wind {
                let v_rel = ctx.wind - self.v[li];
                let width = (2.0 * (rod.radius.max(rod.half_width) as f64)).max(1e-4);
                f_ext += v_rel * (0.5 * 1.225 * width * meta.length * v_rel.length());
            }
            energy += 0.5 * m * inv_h2 * res.length_squared()
                + 0.5 * m * damp * inv_h * dx.length_squared()
                - f_ext.dot(dx);
        }
        for (li, &gi) in self.bodies.iter().enumerate() {
            let b = &ctx.bodies[gi];
            let m = b.mass;
            let dl = b.desc.damping[0] as f64 + ctx.extra_damping;
            let da = b.desc.damping[1] as f64 + ctx.extra_damping;
            let dx = self.bx_try[li] - self.bx_prev[li];
            let res = dx - self.bv[li] * h;
            energy += 0.5 * m * inv_h2 * res.length_squared()
                + 0.5 * m * dl * inv_h * dx.length_squared()
                - (ctx.gravity * m).dot(dx);
            let iw = b.world_inertia(self.bq_try[li]);
            let dth = self.bdtheta_try[li];
            let rth = dth - self.bw_ang[li] * h;
            energy += 0.5 * inv_h2 * rth.dot(iw * rth) + 0.5 * da * inv_h * dth.dot(iw * dth);
        }
        for &(la, lb, rest, k) in &self.edges {
            let dl = (self.x_try[lb] - self.x_try[la]).length() - rest;
            energy += 0.5 * k * dl * dl;
        }
        for &(la, lb, lc, l0, l1, bend, bend_flat) in &self.bends {
            let inv_lb = 2.0 / (l0 + l1);
            let c = self.x_try[la] / l0
                - self.x_try[lb] * (1.0 / l0 + 1.0 / l1)
                + self.x_try[lc] / l1;
            if (bend_flat - bend).abs() > 1e-15 {
                let n = self.q_node[lb] * DVec3::Y;
                let cn = c.dot(n);
                let ct2 = (c.length_squared() - cn * cn).max(0.0);
                energy += 0.5 * inv_lb * (bend_flat * cn * cn + bend * ct2);
            } else {
                energy += 0.5 * inv_lb * bend * c.length_squared();
            }
        }
        for (lji, &gji) in self.joints.iter().enumerate() {
            let jd = &ctx.joints[gji];
            let j = &jd.desc;
            let (k_lin, k_ang) = self.joint_stiffness(j, inv_h2);
            let d_lin = (j.damping as f64) * inv_h;
            let (pa, qa, _) = self.endpoint_pose(
                ctx, j.a_kind, j.a, j.a_at, &self.x_try, &self.bx_try, &self.bq_try, alpha1,
            );
            let (pb, qb, _) = self.endpoint_pose(
                ctx, j.b_kind, j.b, j.b_at, &self.x_try, &self.bx_try, &self.bq_try, alpha1,
            );
            let c = pa - pb;
            let dc = c - self.joint_prev_c[lji];
            energy += 0.5 * k_lin * c.length_squared() + 0.5 * d_lin * dc.length_squared();
            if j.kind == JOINT_HINGE {
                let ua = (qa * jd.axis_a).normalize_or_zero();
                let ub = (qb * jd.axis_b).normalize_or_zero();
                let c_rot = quat_log(DQuat::from_rotation_arc(ua, ub));
                energy += 0.5 * k_ang * c_rot.length_squared();
                let lo = j.limit[0] as f64;
                let hi = j.limit[1] as f64;
                if lo < hi {
                    let phi = hinge_angle(qa, qb, ua, jd.ref_a, jd.ref_b);
                    let viol = if phi < lo {
                        phi - lo
                    } else if phi > hi {
                        phi - hi
                    } else {
                        0.0
                    };
                    energy += 0.5 * k_ang * viol * viol;
                }
                if j.damping > 0.0 {
                    let da = self.endpoint_dofs(ctx, j.a_kind, j.a);
                    let db = self.endpoint_dofs(ctx, j.b_kind, j.b);
                    let dth_a = da.1.map_or(DVec3::ZERO, |_| {
                        self.bdtheta_try[ctx.body_to_local[j.a as usize]]
                    });
                    let dth_b = db.1.map_or(DVec3::ZERO, |_| {
                        self.bdtheta_try[ctx.body_to_local[j.b as usize]]
                    });
                    let dphi = ua.dot(dth_b - dth_a);
                    energy += 0.5 * (j.damping as f64) * inv_h * dphi * dphi;
                }
            } else if j.kind == JOINT_CONE {
                let ua = (qa * jd.axis_a).normalize_or_zero();
                let ub = (qb * jd.axis_b).normalize_or_zero();
                let max_swing = j.limit[0] as f64;
                if max_swing < std::f64::consts::PI {
                    let theta = ua.dot(ub).clamp(-1.0, 1.0).acos();
                    if theta > max_swing {
                        let viol = theta - max_swing;
                        energy += 0.5 * k_ang * viol * viol;
                    }
                }
                let max_twist = j.limit[1] as f64;
                if max_twist < std::f64::consts::PI {
                    let phi = cone_twist_angle(qa, qb, jd.axis_a);
                    let viol = if phi > max_twist {
                        phi - max_twist
                    } else if phi < -max_twist {
                        phi + max_twist
                    } else {
                        0.0
                    };
                    energy += 0.5 * k_ang * viol * viol;
                }
            } else if j.kind == JOINT_WELD {
                let da = self.endpoint_dofs(ctx, j.a_kind, j.a);
                let db = self.endpoint_dofs(ctx, j.b_kind, j.b);
                if da.1.is_some() || db.1.is_some() {
                    let c_rot = quat_log(qb * (qa * jd.q_rel0).conjugate());
                    energy += 0.5 * k_ang * c_rot.length_squared();
                } else if let Some((nb_g, seg_len)) = jd.node_tangent_nb {
                    let (root_p, dir) = if j.b_kind == LINK_NODE {
                        (pa, (qa * jd.axis_a).normalize_or_zero())
                    } else {
                        (pb, (qb * jd.axis_b).normalize_or_zero())
                    };
                    let nb_l = ctx.node_to_local[nb_g];
                    let err_v = self.x_try[nb_l] - (root_p + dir * seg_len);
                    let k_t = (self.max_stretch_k * 0.1).max(1e3).min(k_lin);
                    energy += 0.5 * k_t * err_v.length_squared();
                }
            }
        }
        for ac in &self.node_contacts {
            let li = ac.local_node;
            energy += normal_energy(&ac.contact, self.x_try[li]);
            energy += friction_energy(&ac.contact, self.x_try[li], self.x_prev[li], eps_u);
        }
        for ac in &self.body_contacts {
            let li = ac.local_body;
            let p = self.bx_try[li] + self.bq_try[li] * ac.local_r;
            let p_prev = self.bx_prev[li] + self.bq_prev[li] * ac.local_r;
            energy += normal_energy(&ac.contact, p);
            energy += friction_energy(&ac.contact, p, p_prev, eps_u);
        }
        for ac in &self.pair_contacts {
            let pa = if ac.local_a != usize::MAX {
                self.bx_try[ac.local_a] + self.bq_try[ac.local_a] * ac.ra
            } else {
                let b = &ctx.bodies[ac.global_a];
                b.com_pos + b.rot * ac.ra
            };
            let pb = if ac.local_b != usize::MAX {
                self.bx_try[ac.local_b] + self.bq_try[ac.local_b] * ac.rb
            } else {
                let b = &ctx.bodies[ac.global_b];
                b.com_pos + b.rot * ac.rb
            };
            let pa_prev = if ac.local_a != usize::MAX {
                self.bx_prev[ac.local_a] + self.bq_prev[ac.local_a] * ac.ra
            } else {
                let b = &ctx.bodies[ac.global_a];
                b.com_pos + b.rot * ac.ra
            };
            let pb_prev = if ac.local_b != usize::MAX {
                self.bx_prev[ac.local_b] + self.bq_prev[ac.local_b] * ac.rb
            } else {
                let b = &ctx.bodies[ac.global_b];
                b.com_pos + b.rot * ac.rb
            };
            let r_rel = pa - pb;
            let gap = r_rel.dot(ac.normal) - ac.clearance;
            if gap < 0.0 {
                energy += 0.5 * ac.stiffness * gap * gap;
            }
            let syn = Contact {
                point: DVec3::ZERO,
                normal: ac.normal,
                clearance: 0.0,
                disp: DVec3::ZERO,
                mu_s: ac.mu_s,
                mu_k: ac.mu_k,
                lambda_n: ac.lambda_n,
                collider: 0,
                tri: 0,
                stiffness: ac.stiffness,
            };
            let r_prev = pa_prev - pb_prev;
            energy += friction_energy(&syn, r_rel, r_prev, eps_u);
        }
        energy
    }

    #[inline]
    fn endpoint_dofs(&self, ctx: &StepCtx<'_>, kind: u32, idx: u32) -> (Option<usize>, Option<usize>) {
        match kind {
            LINK_NODE => (Some(self.node_dof[ctx.node_to_local[idx as usize]]), None),
            LINK_BODY => {
                if ctx.bodies[idx as usize].kinematic {
                    (None, None)
                } else {
                    let d = self.body_dof[ctx.body_to_local[idx as usize]];
                    (Some(d), Some(d + 3))
                }
            }
            _ => (None, None),
        }
    }

    fn update_node_frames(&mut self, ctx: &StepCtx<'_>) {
        for &ri in &self.rods {
            let rod = &ctx.rods[ri];
            let first = rod.first as usize;
            let count = rod.count as usize;
            let closed = rod.closed != 0;
            let tangent_at = |k: usize| -> DVec3 {
                let (a, b) = if closed {
                    ((k + count - 1) % count, (k + 1) % count)
                } else if k == 0 {
                    (0, 1)
                } else if k + 1 == count {
                    (count - 2, count - 1)
                } else {
                    (k - 1, k + 1)
                };
                let la = ctx.node_to_local[first + a];
                let lb = ctx.node_to_local[first + b];
                (self.x[lb] - self.x[la])
                    .try_normalize()
                    .unwrap_or(DVec3::Z)
            };
            let l0 = ctx.node_to_local[first];
            let mut prev_t = (self.q_node[l0] * DVec3::Z).normalize_or(DVec3::Z);
            let mut prev_n = (self.q_node[l0] * DVec3::Y).normalize_or(DVec3::Y);
            let align_rate = if rod.half_width > 0.0 {
                1.0 / (1.0 + (rod.twist as f64) * 100.0)
            } else {
                0.0
            };
            for k in 0..count {
                let lk = ctx.node_to_local[first + k];
                let t = tangent_at(k);
                let rot = DQuat::from_rotation_arc(prev_t, t);
                let mut n = rot * prev_n;
                if align_rate > 0.0 {
                    // Gently turn the flat normal toward any active contact normal on this node.
                    let mut cn = DVec3::ZERO;
                    for ac in &self.node_contacts {
                        if ac.local_node == lk {
                            cn += ac.contact.normal;
                        }
                    }
                    let cn_perp = cn - t * cn.dot(t);
                    if let Some(u) = cn_perp.try_normalize() {
                        n = (n * (1.0 - align_rate) + u * align_rate).normalize_or(n);
                    }
                }
                n = (n - t * n.dot(t)).try_normalize().unwrap_or_else(|| any_perp(t));
                let x_axis = n.cross(t).normalize_or_zero();
                self.q_node[lk] = DQuat::from_mat3(&DMat3::from_cols(x_axis, n, t)).normalize();
                prev_t = t;
                prev_n = n;
            }
        }
    }
}

#[inline]
fn add_vec3(g: &mut [f64], dof: usize, v: DVec3) {
    g[dof] += v.x;
    g[dof + 1] += v.y;
    g[dof + 2] += v.z;
}

/// Skew-symmetric matrix `[r]_x` such that `[r]_x * v = r × v`.
#[inline]
fn skew(r: DVec3) -> DMat3 {
    DMat3::from_cols(
        DVec3::new(0.0, r.z, -r.y),
        DVec3::new(-r.z, 0.0, r.x),
        DVec3::new(r.y, -r.x, 0.0),
    )
}

#[inline]
fn add_body_point_gh(
    mat: &mut BandMatrix,
    grad: &mut [f64],
    dof: usize,
    s: DMat3,
    g: DVec3,
    h: DMat3,
) {
    // dp = dx - s * dth  =>  J = [I, -s], J^T = [I; s] (since s^T = -s).
    add_vec3(grad, dof, g);
    add_vec3(grad, dof + 3, s * g);
    mat.add_diag3(dof, h);
    let sh = s * h;
    mat.add_sym_block3(dof + 3, dof, sh);
    mat.add_diag3(dof + 3, sh * (-s));
}

/// Add gradient and Gauss-Newton Hessian for `c = (x_a + r_a) - (x_b + r_b)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn add_point_constraint(
    mat: &mut BandMatrix,
    grad: &mut [f64],
    da: (Option<usize>, Option<usize>),
    ra: DVec3,
    db: (Option<usize>, Option<usize>),
    rb: DVec3,
    f: DVec3,
    k: f64,
) {
    let ki = DMat3::from_diagonal(DVec3::splat(k));
    let sa = skew(ra); // J_a_rot = -sa, J_a_rot^T = sa
    let sb = skew(rb); // J_b_rot = +sb, J_b_rot^T = -sb
    if let Some(xa) = da.0 {
        add_vec3(grad, xa, f);
        mat.add_diag3(xa, ki);
    }
    if let Some(ta) = da.1 {
        add_vec3(grad, ta, sa * f);
        mat.add_diag3(ta, (sa * (-sa)) * k);
        if let Some(xa) = da.0 {
            mat.add_sym_block3(ta, xa, sa * k);
        }
    }
    if let Some(xb) = db.0 {
        add_vec3(grad, xb, -f);
        mat.add_diag3(xb, ki);
        if let Some(xa) = da.0 {
            mat.add_sym_block3(xa, xb, -ki);
        }
        if let Some(ta) = da.1 {
            mat.add_sym_block3(ta, xb, (-sa) * k);
        }
    }
    if let Some(tb) = db.1 {
        add_vec3(grad, tb, -(sb * f));
        mat.add_diag3(tb, (sb * (-sb)) * k);
        if let Some(xb) = db.0 {
            mat.add_sym_block3(tb, xb, sb * k);
        }
        if let Some(xa) = da.0 {
            mat.add_sym_block3(tb, xa, (-sb) * k);
        }
        if let Some(ta) = da.1 {
            mat.add_sym_block3(ta, tb, (sa * sb) * k);
        }
    }
}

/// Add gradient and Hessian for a rotational constraint with `dc = dth_b - dth_a`.
#[inline]
fn add_rot_constraint(
    mat: &mut BandMatrix,
    grad: &mut [f64],
    ta: Option<usize>,
    tb: Option<usize>,
    g: DVec3,
    h: DMat3,
) {
    if let Some(a) = ta {
        add_vec3(grad, a, -g);
        mat.add_diag3(a, h);
    }
    if let Some(b) = tb {
        add_vec3(grad, b, g);
        mat.add_diag3(b, h);
    }
    if let (Some(a), Some(b)) = (ta, tb) {
        mat.add_sym_block3(a, b, -h);
    }
}

#[inline]
fn hinge_angle(qa: DQuat, qb: DQuat, ua: DVec3, ref_a: DVec3, ref_b: DVec3) -> f64 {
    let ra = qa * ref_a;
    let rb = qb * ref_b;
    let rb_p = (rb - ua * rb.dot(ua)).normalize_or(ra);
    let sin_p = ra.cross(rb_p).dot(ua);
    let cos_p = ra.dot(rb_p);
    sin_p.atan2(cos_p)
}

/// Twist angle of the relative rotation `qa^{-1} qb` about `axis_a` via
/// swing-twist decomposition (radians, shortest signed representation).
#[inline]
fn cone_twist_angle(qa: DQuat, qb: DQuat, axis_a: DVec3) -> f64 {
    let mut q = (qa.conjugate() * qb).normalize();
    if q.w < 0.0 {
        q = -q;
    }
    let p = DVec3::new(q.x, q.y, q.z).dot(axis_a);
    2.0 * p.atan2(q.w)
}

/// Twist angle plus its exact world-space gradient with respect to relative
/// incremental rotation `dth_b - dth_a`.
#[inline]
fn cone_twist_angle_grad(qa: DQuat, qb: DQuat, axis_a: DVec3) -> (f64, DVec3) {
    let mut q = (qa.conjugate() * qb).normalize();
    if q.w < 0.0 {
        q = -q;
    }
    let v = DVec3::new(q.x, q.y, q.z);
    let w = q.w;
    let p = v.dot(axis_a);
    let phi = 2.0 * p.atan2(w);
    let s = v - axis_a * p;
    let d = w * w + p * p;
    let g_local = if d > 1e-24 {
        axis_a + (s * p + s.cross(axis_a) * w) / d
    } else {
        axis_a
    };
    (phi, qa * g_local)
}

#[inline]
fn quat_exp(v: DVec3) -> DQuat {
    let ang = v.length();
    if ang < 1e-10 {
        DQuat::from_xyzw(0.5 * v.x, 0.5 * v.y, 0.5 * v.z, 1.0).normalize()
    } else {
        DQuat::from_axis_angle(v / ang, ang)
    }
}

#[inline]
fn quat_log(mut q: DQuat) -> DVec3 {
    if q.w < 0.0 {
        q = -q;
    }
    let v = DVec3::new(q.x, q.y, q.z);
    let sin_half = v.length();
    if sin_half < 1e-10 {
        v * 2.0
    } else {
        let half = sin_half.atan2(q.w);
        v * (2.0 * half / sin_half)
    }
}

#[inline]
fn any_perp(u: DVec3) -> DVec3 {
    let c = if u.x.abs() < 0.8 { DVec3::X } else { DVec3::Y };
    u.cross(c).normalize()
}

fn mat3x4_to_tq(m: &[f32; 12]) -> (DVec3, DQuat) {
    let rot = DMat3::from_cols(
        DVec3::new(m[0] as f64, m[4] as f64, m[8] as f64),
        DVec3::new(m[1] as f64, m[5] as f64, m[9] as f64),
        DVec3::new(m[2] as f64, m[6] as f64, m[10] as f64),
    );
    let t = DVec3::new(m[3] as f64, m[7] as f64, m[11] as f64);
    let q = DQuat::from_mat3(&rot).normalize();
    (t, if q.is_finite() { q } else { DQuat::IDENTITY })
}

fn sample_target(
    t0: &[[f32; 12]],
    t1: &[[f32; 12]],
    idx: u32,
    alpha: f32,
) -> (DVec3, DQuat) {
    if idx == u32::MAX || t1.is_empty() {
        return (DVec3::ZERO, DQuat::IDENTITY);
    }
    let i = idx as usize;
    let (p1, q1) = mat3x4_to_tq(&t1[i]);
    if alpha >= 1.0 || t0.len() <= i {
        return (p1, q1);
    }
    let (p0, q0) = mat3x4_to_tq(&t0[i]);
    let a = alpha as f64;
    (p0.lerp(p1, a), q0.slerp(q1, a))
}

fn compute_initial_frames(pos: &[DVec3], rods: &[LinksRod]) -> Vec<DQuat> {
    let mut out = vec![DQuat::IDENTITY; pos.len()];
    for r in rods {
        let first = r.first as usize;
        let count = r.count as usize;
        let closed = r.closed != 0;
        let tangent_at = |k: usize| -> DVec3 {
            let (a, b) = if closed {
                ((k + count - 1) % count, (k + 1) % count)
            } else if k == 0 {
                (0, 1)
            } else if k + 1 == count {
                (count - 2, count - 1)
            } else {
                (k - 1, k + 1)
            };
            (pos[first + b] - pos[first + a])
                .try_normalize()
                .unwrap_or(DVec3::Z)
        };
        let mut prev_t = tangent_at(0);
        let mut prev_n = any_perp(prev_t);
        for k in 0..count {
            let t = tangent_at(k);
            let n = (DQuat::from_rotation_arc(prev_t, t) * prev_n)
                .reject_from(t)
                .try_normalize()
                .unwrap_or_else(|| any_perp(t));
            let x = n.cross(t).normalize_or_zero();
            out[first + k] = DQuat::from_mat3(&DMat3::from_cols(x, n, t)).normalize();
            prev_t = t;
            prev_n = n;
        }
    }
    out
}

/// Build connected islands and assign low-bandwidth DOF orderings:
/// - Single open rod (no shared-end body): `0, 1, 2, ..., n-1`.
/// - Single closed rod (or open rod whose two ends share a body): `0, n-1, 1, n-2, ...`
///   (rotated for closed loops so an attached body sits at slot 0!).
/// - General multi-rod / multi-body island: deterministic Reverse Cuthill-McKee (RCM).
#[allow(clippy::too_many_arguments)]
fn build_islands(
    rods: &[LinksRod],
    node_owner: &[usize],
    node_meta: &[NodeMeta],
    node_pos: &[DVec3],
    node_quat: &[DQuat],
    all_edges: &[Edge],
    rod_edge_ranges: &[std::ops::Range<usize>],
    all_bends: &[BendStencil],
    rod_bend_ranges: &[std::ops::Range<usize>],
    bodies: &[BodyState],
    joints: &[JointData],
    pairs: &[LinksPair],
    num_colliders: usize,
) -> (Vec<Island>, Vec<usize>, Vec<usize>) {
    let nr = rods.len();
    let nb = bodies.len();
    let total = nr + nb;
    let mut parent: Vec<usize> = (0..total).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let union = |p: &mut [usize], a: usize, b: usize| {
        let ra = find(p, a);
        let rb = find(p, b);
        if ra != rb {
            if ra < rb {
                p[rb] = ra;
            } else {
                p[ra] = rb;
            }
        }
    };
    let ep_entity = |kind: u32, idx: u32| -> Option<usize> {
        match kind {
            LINK_NODE => Some(node_owner[idx as usize]),
            LINK_BODY if !bodies[idx as usize].kinematic => Some(nr + idx as usize),
            _ => None,
        }
    };
    for jd in joints {
        if let (Some(a), Some(b)) = (
            ep_entity(jd.desc.a_kind, jd.desc.a),
            ep_entity(jd.desc.b_kind, jd.desc.b),
        ) {
            union(&mut parent, a, b);
        }
    }
    let body_entity = |bi: u32| -> Option<usize> {
        let i = bi as usize;
        if bodies[i].kinematic {
            None
        } else {
            Some(nr + i)
        }
    };
    for p in pairs {
        if let (Some(a), Some(b)) = (body_entity(p.a), body_entity(p.b)) {
            union(&mut parent, a, b);
        }
    }

    let mut comp_id = vec![usize::MAX; total];
    let mut comp_rods: Vec<Vec<usize>> = Vec::new();
    let mut comp_bodies: Vec<Vec<usize>> = Vec::new();
    let mut comp_joints: Vec<Vec<usize>> = Vec::new();
    let mut comp_pairs: Vec<Vec<usize>> = Vec::new();
    for ri in 0..nr {
        let r = find(&mut parent, ri);
        if comp_id[r] == usize::MAX {
            comp_id[r] = comp_rods.len();
            comp_rods.push(Vec::new());
            comp_bodies.push(Vec::new());
            comp_joints.push(Vec::new());
            comp_pairs.push(Vec::new());
        }
        comp_rods[comp_id[r]].push(ri);
    }
    for (bi, b) in bodies.iter().enumerate() {
        if b.kinematic {
            continue;
        }
        let r = find(&mut parent, nr + bi);
        if comp_id[r] == usize::MAX {
            comp_id[r] = comp_rods.len();
            comp_rods.push(Vec::new());
            comp_bodies.push(Vec::new());
            comp_joints.push(Vec::new());
            comp_pairs.push(Vec::new());
        }
        comp_bodies[comp_id[r]].push(bi);
    }
    for (ji, jd) in joints.iter().enumerate() {
        let e = ep_entity(jd.desc.a_kind, jd.desc.a)
            .or_else(|| ep_entity(jd.desc.b_kind, jd.desc.b));
        if let Some(ent) = e {
            let r = find(&mut parent, ent);
            comp_joints[comp_id[r]].push(ji);
        }
    }
    for (pi, p) in pairs.iter().enumerate() {
        let e = body_entity(p.a).or_else(|| body_entity(p.b));
        if let Some(ent) = e {
            let r = find(&mut parent, ent);
            if comp_id[r] != usize::MAX {
                comp_pairs[comp_id[r]].push(pi);
            }
        }
    }

    let mut node_to_local = vec![usize::MAX; node_pos.len()];
    let mut body_to_local = vec![usize::MAX; nb];
    let mut islands = Vec::with_capacity(comp_rods.len());

    for ci in 0..comp_rods.len() {
        let i_rods = std::mem::take(&mut comp_rods[ci]);
        let i_bodies = std::mem::take(&mut comp_bodies[ci]);
        let i_joints = std::mem::take(&mut comp_joints[ci]);
        let i_pairs = std::mem::take(&mut comp_pairs[ci]);
        let npairs = i_pairs.len();

        let mut i_nodes = Vec::new();
        for &ri in &i_rods {
            let first = rods[ri].first as usize;
            let count = rods[ri].count as usize;
            for (gi, slot) in node_to_local.iter_mut().enumerate().skip(first).take(count) {
                *slot = i_nodes.len();
                i_nodes.push(gi);
            }
        }
        for (li, &bi) in i_bodies.iter().enumerate() {
            body_to_local[bi] = li;
        }

        let mut edges = Vec::new();
        let mut bends = Vec::new();
        let mut max_stretch_k = 0.0f64;
        for &ri in &i_rods {
            for e in &all_edges[rod_edge_ranges[ri].clone()] {
                edges.push((node_to_local[e.a], node_to_local[e.b], e.rest, e.k));
                max_stretch_k = max_stretch_k.max(e.k);
            }
            for b in &all_bends[rod_bend_ranges[ri].clone()] {
                bends.push((
                    node_to_local[b.a],
                    node_to_local[b.b],
                    node_to_local[b.c],
                    b.l0,
                    b.l1,
                    b.bend,
                    b.bend_flat,
                ));
            }
        }

        let nn = i_nodes.len();
        let nbd = i_bodies.len();
        let mut node_dof = vec![0usize; nn];
        let mut body_dof = vec![0usize; nbd];

        // Choose block ordering (0..nn are nodes of size 3, nn..nn+nbd are bodies of size 6).
        let block_order: Vec<usize> = if i_rods.len() == 1 && nbd <= 1 {
            let r = &rods[i_rods[0]];
            let closed = r.closed != 0;
            let mut attached = Vec::new();
            if nbd == 1 {
                let gb = i_bodies[0];
                for &ji in &i_joints {
                    let j = &joints[ji].desc;
                    if j.a_kind == LINK_BODY && j.a as usize == gb && j.b_kind == LINK_NODE {
                        attached.push(node_to_local[j.b as usize]);
                    } else if j.b_kind == LINK_BODY && j.b as usize == gb && j.a_kind == LINK_NODE {
                        attached.push(node_to_local[j.a as usize]);
                    }
                }
                attached.sort_unstable();
                attached.dedup();
            }
            let two_ends_on_body = !closed
                && attached.len() >= 2
                && attached.contains(&0)
                && attached.contains(&(nn - 1));
            let mut order = Vec::with_capacity(nn + nbd);
            if closed {
                // Rotate so the first attached node (if any) is at slot 0.
                let shift = attached.first().copied().unwrap_or(0);
                if nbd == 1 {
                    order.push(nn);
                }
                let mut lo = 0usize;
                let mut hi = nn - 1;
                while lo <= hi {
                    order.push((lo + shift) % nn);
                    if lo < hi {
                        order.push((hi + shift) % nn);
                    }
                    lo += 1;
                    if hi == 0 {
                        break;
                    }
                    hi -= 1;
                }
            } else if two_ends_on_body {
                order.push(nn);
                let mut lo = 0usize;
                let mut hi = nn - 1;
                while lo <= hi {
                    order.push(lo);
                    if lo < hi {
                        order.push(hi);
                    }
                    lo += 1;
                    if hi == 0 {
                        break;
                    }
                    hi -= 1;
                }
            } else {
                let insert_at = attached.first().copied();
                if nbd == 1 && insert_at == Some(0) {
                    order.push(nn);
                }
                for k in 0..nn {
                    order.push(k);
                    if nbd == 1 && insert_at == Some(k) && k != 0 {
                        order.push(nn);
                    }
                }
                if nbd == 1 && insert_at.is_none() {
                    order.push(nn);
                }
            }
            order
        } else {
            rcm_order(nn, nbd, &edges, &bends, &i_joints, joints, &node_to_local, &body_to_local, bodies)
        };

        let mut cursor = 0usize;
        for blk in block_order {
            if blk < nn {
                node_dof[blk] = cursor;
                cursor += 3;
            } else {
                body_dof[blk - nn] = cursor;
                cursor += 6;
            }
        }
        let total_dofs = cursor;

        // Compute exact scalar half-bandwidth.
        let mut bw = if nbd > 0 { 5 } else { 2 };
        let span = |a: usize, sa: usize, b: usize, sb: usize| -> usize {
            let lo = a.min(b);
            let hi = (a + sa - 1).max(b + sb - 1);
            hi - lo
        };
        for &(la, lb, _, _) in &edges {
            bw = bw.max(span(node_dof[la], 3, node_dof[lb], 3));
        }
        for &(la, lb, lc, _, _, _, _) in &bends {
            bw = bw
                .max(span(node_dof[la], 3, node_dof[lb], 3))
                .max(span(node_dof[lb], 3, node_dof[lc], 3))
                .max(span(node_dof[la], 3, node_dof[lc], 3));
        }
        for &ji in &i_joints {
            let j = &joints[ji].desc;
            let ep = |kind: u32, idx: u32| -> Option<(usize, usize)> {
                match kind {
                    LINK_NODE => Some((node_dof[node_to_local[idx as usize]], 3)),
                    LINK_BODY if !bodies[idx as usize].kinematic => {
                        Some((body_dof[body_to_local[idx as usize]], 6))
                    }
                    _ => None,
                }
            };
            if let (Some((da, sa)), Some((db, sb))) = (ep(j.a_kind, j.a), ep(j.b_kind, j.b)) {
                bw = bw.max(span(da, sa, db, sb));
            }
        }
        bw = bw.min(total_dofs.saturating_sub(1));

        let mut total_mass = 0.0f64;
        let mut min_mass = f64::INFINITY;
        let x: Vec<DVec3> = i_nodes.iter().map(|&gi| node_pos[gi]).collect();
        let q_node: Vec<DQuat> = i_nodes.iter().map(|&gi| node_quat[gi]).collect();
        for &gi in &i_nodes {
            let m = node_meta[gi].mass;
            total_mass += m;
            min_mass = min_mass.min(m);
        }
        let mut bx = Vec::with_capacity(nbd);
        let mut bq = Vec::with_capacity(nbd);
        let mut body_pt_offsets = Vec::with_capacity(nbd);
        let mut total_bpts = 0usize;
        for &bi in &i_bodies {
            let b = &bodies[bi];
            total_mass += b.mass;
            min_mass = min_mass.min(b.mass);
            bx.push(b.com_pos);
            bq.push(b.rot);
            body_pt_offsets.push(total_bpts);
            total_bpts += (b.desc.point_count as usize).max(1);
        }
        if !min_mass.is_finite() {
            min_mass = 1e-3;
        }

        islands.push(Island {
            nodes: i_nodes,
            bodies: i_bodies,
            rods: i_rods,
            edges,
            bends,
            joint_prev_c: vec![DVec3::ZERO; i_joints.len()],
            joints: i_joints,
            node_dof,
            body_dof,
            total_dofs,
            bw,
            max_stretch_k,
            total_mass,
            min_mass,
            mat: BandMatrix::default(),
            rhs: Vec::with_capacity(total_dofs),
            grad: Vec::with_capacity(total_dofs),
            x_prev: x.clone(),
            x_try: x.clone(),
            x,
            v: vec![DVec3::ZERO; nn],
            q_node,
            bx_prev: bx.clone(),
            bx_try: bx.clone(),
            bx,
            bq_prev: bq.clone(),
            bq_try: bq.clone(),
            bq,
            bdtheta: vec![DVec3::ZERO; nbd],
            bdtheta_try: vec![DVec3::ZERO; nbd],
            bv: vec![DVec3::ZERO; nbd],
            bw_ang: vec![DVec3::ZERO; nbd],
            node_contacts: Vec::new(),
            body_contacts: Vec::new(),
            pairs: i_pairs,
            pair_contacts: Vec::new(),
            pair_lambda: vec![0.0; npairs],
            scratch_hits: Vec::new(),
            scratch_contacts: Vec::new(),
            node_hints: vec![u32::MAX; nn * num_colliders],
            node_out: vec![DVec3::ZERO; nn * num_colliders],
            node_safe: vec![0.0; nn * num_colliders],
            node_lambda: vec![0.0; nn * num_colliders],
            body_pt_offsets,
            body_hints: vec![u32::MAX; total_bpts * num_colliders],
            body_out: vec![DVec3::ZERO; total_bpts * num_colliders],
            body_safe: vec![0.0; total_bpts * num_colliders],
            body_lambda: vec![0.0; total_bpts * num_colliders],
        });
    }

    (islands, node_to_local, body_to_local)
}

#[allow(clippy::too_many_arguments)]
fn rcm_order(
    nn: usize,
    nbd: usize,
    edges: &[(usize, usize, f64, f64)],
    bends: &[(usize, usize, usize, f64, f64, f64, f64)],
    i_joints: &[usize],
    joints: &[JointData],
    node_to_local: &[usize],
    body_to_local: &[usize],
    bodies: &[BodyState],
) -> Vec<usize> {
    let n = nn + nbd;
    let mut adj = vec![Vec::<usize>::new(); n];
    let mut link = |a: usize, b: usize| {
        if a != b {
            adj[a].push(b);
            adj[b].push(a);
        }
    };
    for &(a, b, _, _) in edges {
        link(a, b);
    }
    for &(a, b, c, _, _, _, _) in bends {
        link(a, b);
        link(b, c);
        link(a, c);
    }
    for &ji in i_joints {
        let j = &joints[ji].desc;
        let ep = |kind: u32, idx: u32| -> Option<usize> {
            match kind {
                LINK_NODE => Some(node_to_local[idx as usize]),
                LINK_BODY if !bodies[idx as usize].kinematic => {
                    Some(nn + body_to_local[idx as usize])
                }
                _ => None,
            }
        };
        if let (Some(a), Some(b)) = (ep(j.a_kind, j.a), ep(j.b_kind, j.b)) {
            link(a, b);
        }
    }
    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }
    let deg: Vec<usize> = adj.iter().map(Vec::len).collect();
    for list in &mut adj {
        list.sort_unstable_by_key(|&v| (deg[v], v));
    }
    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(n);
    let mut queue = VecDeque::new();
    while order.len() < n {
        let start = (0..n)
            .filter(|&i| !visited[i])
            .min_by_key(|&i| (deg[i], i))
            .unwrap();
        visited[start] = true;
        queue.push_back(start);
        while let Some(u) = queue.pop_front() {
            order.push(u);
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
    }
    order.reverse();
    order
}
