//! Inextensible guide rods for Baku. Head-local rest coordinates, world-space
//! motion and contact. No graphics adapter is acquired on the data/validation path.
//! The application owns GPU admission and supplies a device and queue.

#![forbid(unsafe_code)]
mod cache;
mod collider;
mod contact;
mod cpu;
mod gpu;
mod groom;
mod interp;
mod mechanics;
pub mod reference;
mod solver;
pub use cache::{CacheKey, PointCache};
pub use collider::{
    BVH_NONE, BvhNode, CapsuleCollider, Colliders, ContactHit, MeshCollider, SegmentContactHit,
    SphereCollider, TRI_DOUBLE_SIDED, apply_coulomb, clamp_strands_outside_mesh,
    closest_point_triangle, closest_points_segments, compute_vertex_normals, query_contact,
    query_segment_contact,
};
pub use contact::*;
pub use cpu::{CpuGroomSolver, settle_cpu};
use glam::{Quat, Vec3};
pub use gpu::{GROOM_WGSL, GroomSolver, settle_gpu};
pub use groom::{
    CLUMP_BINS, ForceField, ForceFieldKind, Groom, GroomDiagnostics, GroomFrame, GroomSettings,
    InteractionParams, RigidFrame, RootBinding, SettleParams, SettleReport, SkinMesh, StepInput,
    SurfaceBinding, curl_noise_3d,
};
pub use interp::{
    ChildBinding, ChildCurves, FurLayer, FurLayerKind, GpuChildEvaluator, INTERP_WGSL, SurfaceMaps,
    clamp_children_outside_skin, interpolate_children_cpu, interpolate_children_gpu,
};
pub use mechanics::*;
pub use solver::{Diagnostics, Frame, Solver};

/// Default uniform segment count for the fixed-layout [`Guide`] helper.
/// Use [`Groom`] with [`GroomSolver`] / [`CpuGroomSolver`] for arbitrary variable-length strands.
pub const SEGMENTS: usize = 32;
pub const POINTS: usize = SEGMENTS + 1;
pub const WGSL: &str = include_str!("../shaders/rods.wgsl");

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("hair input: {0}")]
    Invalid(&'static str),
    #[error("hair GPU: {0}")]
    Gpu(String),
    #[error("hair cache: {0}")]
    Io(#[from] std::io::Error),
}

/// Poses are sampled in metres. Quaternion order is x, y, z, w. Keep collider
/// indexing and radius fixed for a continuous take.
#[derive(Debug, Clone)]
pub struct Pose {
    pub origin: [f32; 3],
    pub rotation: [f32; 4],
    /// Centre xyz, radius. All components in world metres.
    pub spheres: Vec<[f32; 4]>,
    /// World-space air velocity, m/s.
    pub wind: [f32; 3],
}

impl Default for Pose {
    fn default() -> Self {
        Self {
            origin: [0.; 3],
            rotation: Quat::IDENTITY.to_array(),
            spheres: Vec::new(),
            wind: [0.; 3],
        }
    }
}
fn bounded(p: [f32; 3], limit: f32) -> bool {
    p.into_iter().all(|x| x.is_finite() && x.abs() <= limit)
}
impl Pose {
    pub fn validate(&self) -> Result<(), Error> {
        let q = Quat::from_array(self.rotation);
        if !q.is_finite()
            || (q.length_squared() - 1.).abs() > 1e-3
            || !bounded(self.origin, 100.)
            || !bounded(self.wind, 150.)
        {
            return Err(Error::Invalid(
                "non-finite/out-of-range pose or non-unit orientation",
            ));
        }
        if self
            .spheres
            .iter()
            .any(|&[x, y, z, r]| !bounded([x, y, z], 100.) || !(0.002..=3.).contains(&r))
        {
            return Err(Error::Invalid("invalid sphere set"));
        }
        Ok(())
    }
    pub fn world_point(&self, p: [f32; 3]) -> [f32; 3] {
        (Quat::from_array(self.rotation).normalize() * Vec3::from_array(p)
            + Vec3::from_array(self.origin))
        .to_array()
    }
    pub fn local_point(&self, p: [f32; 3]) -> [f32; 3] {
        (Quat::from_array(self.rotation).normalize().conjugate()
            * (Vec3::from_array(p) - Vec3::from_array(self.origin)))
        .to_array()
    }
}

/// Head-local rest curve and the rest roll of the cross-section at each edge.
/// Each roll is an incremental axial angle in radians, after parallel transport.
#[derive(Clone, Debug)]
pub struct Guide {
    pub points: [[f32; 3]; POINTS],
    pub roll: [f32; SEGMENTS],
}
impl Guide {
    pub fn validate(&self) -> Result<(), Error> {
        if self.points.iter().any(|&v| !bounded(v, 4.))
            || self
                .roll
                .iter()
                .any(|r| !r.is_finite() || r.abs() > std::f32::consts::PI)
        {
            return Err(Error::Invalid("invalid rest coordinates or roll"));
        }
        for p in self.points.windows(2) {
            let d = Vec3::from_array(p[1]).distance(Vec3::from_array(p[0]));
            if !(0.0001..=0.25).contains(&d) {
                return Err(Error::Invalid("edge length must be 0.1–250 mm"));
            }
        }
        Ok(())
    }
    /// Reference relative material frames, as quaternions. Multiplying
    /// them from root to tip reconstructs every rest tangent.
    pub fn intrinsic(&self) -> Result<[[f32; 4]; SEGMENTS], Error> {
        self.validate()?;
        let mut prev = Quat::IDENTITY;
        Ok(std::array::from_fn(|i| {
            let t = (Vec3::from_array(self.points[i + 1]) - Vec3::from_array(self.points[i]))
                .normalize();
            let from = prev * Vec3::Z;
            let axis = from.cross(t);
            let swing = if axis.length_squared() > 1e-14 {
                Quat::from_axis_angle(axis.normalize(), axis.length().atan2(from.dot(t)))
            } else if from.dot(t) < 0. {
                Quat::from_axis_angle(prev * Vec3::X, std::f32::consts::PI)
            } else {
                Quat::IDENTITY
            };
            let next = (swing * prev * Quat::from_rotation_z(self.roll[i])).normalize();
            let delta = (prev.conjugate() * next).normalize();
            prev = next;
            delta.to_array()
        }))
    }
}

/// Minimum centre distance of a moving point to a moving sphere over a
/// linear interval. This includes an interior closest approach, not just endpoints.
pub fn swept_distance(a: [f32; 3], b: [f32; 3], c0: [f32; 3], c1: [f32; 3]) -> f32 {
    let x = Vec3::from_array(a) - Vec3::from_array(c0);
    let v = Vec3::from_array(b) - Vec3::from_array(c1) - x;
    let t = (-x.dot(v) / v.length_squared().max(1e-20)).clamp(0., 1.);
    (x + v * t).length()
}

/// Classification for the entire segment swept between two linear samples,
/// with a linearly translating sphere of constant radius. A budget limit
/// produces `Unresolved`, never a false certificate.
#[derive(PartialEq, Eq, Debug, Clone, Copy)]
pub enum Contact {
    Clear,
    Hit,
    Unresolved,
}

/// Test in the translating sphere frame. For any fixed point on the edge,
/// squared distance at intermediate time is the endpoint interpolation minus
/// t(1-t)*|displacement|². The larger endpoint displacement bounds every
/// interior displacement, so most time intervals are certified in one step.
pub fn swept_segment(
    start: [[f32; 3]; 2],
    end: [[f32; 3]; 2],
    center0: [f32; 3],
    center1: [f32; 3],
    radius: f32,
) -> Contact {
    fn dist2(e: [Vec3; 2]) -> f32 {
        let d = e[1] - e[0];
        (e[0] + d * (-e[0].dot(d) / d.length_squared().max(1e-20)).clamp(0., 1.)).length_squared()
    }
    fn test(a: [Vec3; 2], b: [Vec3; 2], da: f32, db: f32, r2: f32, remaining: u32) -> Contact {
        if da < r2 || db < r2 {
            return Contact::Hit;
        }
        let travel = a[0].distance_squared(b[0]).max(a[1].distance_squared(b[1]));
        if da.min(db) - 0.25 * travel >= r2 {
            return Contact::Clear;
        }
        if remaining == 0 {
            return Contact::Unresolved;
        }
        let half = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
        let dm = dist2(half);
        let left = test(a, half, da, dm, r2, remaining - 1);
        if left == Contact::Hit {
            return left;
        }
        match test(half, b, dm, db, r2, remaining - 1) {
            Contact::Clear => left,
            other => other,
        }
    }
    if !radius.is_finite()
        || radius <= 0.
        || start
            .iter()
            .chain(end.iter())
            .chain([&center0, &center1])
            .any(|p| !bounded(*p, 1024.))
    {
        return Contact::Unresolved;
    }
    let a = start.map(|p| Vec3::from_array(p) - Vec3::from_array(center0));
    let b = end.map(|p| Vec3::from_array(p) - Vec3::from_array(center1));
    test(a, b, dist2(a), dist2(b), radius * radius, 12)
}
