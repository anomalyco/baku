//! Obstacle colliders: analytic signed-distance primitives, rigid-body surface
//! motion, and an exact CPU narrow-band triangle-mesh SDF voxelizer.
//!
//! The GPU side of this module is `shaders/collider_sdf.wgsl`: it evaluates the
//! union (`min`) of every [`GpuColliderPrim`] per voxel and writes
//! `grid_obs_sdf = vec4(normal, signed_distance)` plus
//! `grid_obs_vel = vec4(surface_velocity, adhesion)`. Everything here mirrors
//! those conventions exactly:
//!
//! * negative distance = inside the obstacle, positive = outside;
//! * the reported normal is the **unit outward** normal of the closest surface
//!   point (the direction a fluid particle must be pushed to leave the solid);
//! * the surface velocity of a moving collider is `v_lin + omega x (p - pivot)`,
//!   with `pivot` the primitive centre (planes rotate about the closest point on
//!   their surface, exactly like `rotation_reference()` in the shader);
//! * triangle meshes are voxelized into the same layout with an exact
//!   closest-point distance and an angle-weighted pseudonormal sign test, so the
//!   mesh and analytic paths can be unioned without seams.
//!
//! Triangle meshes must be closed (or at least locally well behaved) and
//! outward oriented with counter-clockwise winding; the pseudonormal and winding
//! sign tests rely on that orientation.
//!
//! Example:
//! ```
//! use ba_fluid_gpu::collider::{Collider, ColliderShape};
//!
//! let wall = Collider {
//!     id: "floor".to_string(),
//!     shape: ColliderShape::Plane { normal: [0.0, 0.0, 1.0], offset: 0.0 },
//!     linear_velocity: [0.0; 3],
//!     angular_velocity: [0.0; 3],
//!     keyframes: Vec::new(),
//!     pivot: None,
//!     sticky: true,
//!     friction_override: None,
//!     adhesion_override: Some(0.9),
//!     enabled: true,
//! };
//! wall.validate().expect("valid plane");
//! let (normal, distance) = wall.evaluate_sdf([0.0, 0.0, 0.5]);
//! assert_eq!(normal, [0.0, 0.0, 1.0]);
//! assert!((distance - 0.5).abs() < 1e-6);
//! ```

use serde::{Deserialize, Serialize};

use crate::config::DomainConfig;
use crate::error::{FluidError, FluidResult};
use crate::transform::DomainTransform;
use crate::types::GpuColliderPrim;
use glam::{Quat, Vec3};

mod birth;
pub(crate) use birth::Clearance;
pub mod deforming;
pub use deforming::{
    DeformingBvh, DeformingMeshData, DeformingMeshFrame, SNOW_DEFORM_HEADER_FLOATS,
    SNOW_DEFORM_NODE_FLOATS,
};

/// Far-field signed distance written to every cell outside the narrow band.
///
/// Identical to `SDF_FAR` in `shaders/collider_sdf.wgsl` so a CPU-built mesh
/// band can be uploaded and unioned with the analytic GPU pass unchanged.
pub const SDF_FAR: f32 = 1.0e6;

/// Smallest accepted collider radius / half extent (the shader clamps with the
/// same epsilon so a zero-thickness wall can never produce a NaN gradient).
pub const RADIUS_EPS: f32 = 1.0e-6;

/// Hard cap on mesh vertices accepted by [`TriangleMeshData::validate`].
pub const MAX_MESH_VERTICES: usize = 8_000_000;

/// Hard cap on mesh triangles accepted by [`TriangleMeshData::validate`].
pub const MAX_MESH_TRIANGLES: usize = 8_000_000;

/// Largest allowed coordinate magnitude in a collider mesh (metres).
const MAX_WORLD_COORD: f32 = 1.0e7;

/// Relative area threshold below which a triangle counts as degenerate.
const MIN_TRI_AREA2_REL: f32 = 1.0e-12;

/// Squared-length threshold below which a direction has no usable orientation.
const NORMAL_EPS2: f32 = 1.0e-20;

/// Maximum collider identifier length.
const MAX_ID_LEN: usize = 512;

/// Maximum accepted absolute linear velocity (m/s) of a collider.
const MAX_COLLIDER_LIN_VEL: f32 = 1.0e4;

/// Maximum accepted absolute angular velocity (rad/s) of a collider.
const MAX_COLLIDER_ANG_VEL: f32 = 1.0e4;

// ---------------------------------------------------------------------------
// Small vector helpers (allocation free, f32 only — mirrored by the WGSL code).
// ---------------------------------------------------------------------------

#[inline]
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn len_sq(a: [f32; 3]) -> f32 {
    dot(a, a)
}

#[inline]
fn len(a: [f32; 3]) -> f32 {
    len_sq(a).sqrt()
}

/// Normalizes `v`, falling back to `fallback` for (near) zero-length input.
#[inline]
fn normalize_or(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let l2 = len_sq(v);
    if l2 > NORMAL_EPS2 && l2.is_finite() {
        let inv = 1.0 / l2.sqrt();
        return scale(v, inv);
    }
    fallback
}

/// Interior angle between the directions `u` and `v`.
#[inline]
fn angle_between(u: [f32; 3], v: [f32; 3]) -> f32 {
    let lu = len(u);
    let lv = len(v);
    let denom = lu * lv;
    if !denom.is_finite() || denom <= NORMAL_EPS2 {
        return 0.0;
    }
    let c = (dot(u, v) / denom).clamp(-1.0, 1.0);
    c.acos()
}

/// Ordered, endian-independent 64-bit key for the undirected edge `(i, j)`.
#[inline]
fn edge_key(i: u32, j: u32) -> u64 {
    if i <= j {
        ((i as u64) << 32) | j as u64
    } else {
        ((j as u64) << 32) | i as u64
    }
}

#[inline]
fn check_finite(name: &str, v: f32, min: f32, max: f32) -> FluidResult<()> {
    if !v.is_finite() || v < min || v > max {
        return Err(FluidError::InvalidGeometry(format!(
            "{name}={v} must be finite and within [{min}, {max}]"
        )));
    }
    Ok(())
}

fn check_vec3(name: &str, v: [f32; 3], max_magnitude: f32) -> FluidResult<()> {
    for (axis, component) in v.iter().enumerate() {
        if !component.is_finite() || component.abs() > max_magnitude {
            return Err(FluidError::InvalidGeometry(format!(
                "{name}[{axis}]={component} must be finite and |v| <= {max_magnitude}"
            )));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Triangle mesh data
// ---------------------------------------------------------------------------

/// Raw indexed triangle mesh in world space (metres).
///
/// Vertices must be finite and outward oriented with counter-clockwise winding;
/// both the pseudonormal sign test used by the voxelizer and the winding-number
/// sign test used by [`Collider::evaluate_sdf`] depend on that orientation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TriangleMeshData {
    /// Vertex positions in the authored world-space bind pose.
    #[serde(with = "packed")]
    pub vertices: Vec<[f32; 3]>,
    /// Index triples into [`TriangleMeshData::vertices`].
    #[serde(with = "packed")]
    pub triangles: Vec<[u32; 3]>,
}

/// Long triple lists are written as base64 of their little-endian bytes: a
/// refined wetting skin must fit in a sequence manifest. Both forms are read.
pub(crate) mod packed {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error};

    const ABOVE: usize = 4096;

    pub fn serialize<T: bytemuck::Pod + Serialize, S: Serializer>(
        list: &[[T; 3]],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        if list.len() > ABOVE && cfg!(target_endian = "little") {
            serializer.serialize_str(&STANDARD.encode(bytemuck::cast_slice::<_, u8>(list)))
        } else {
            list.serialize(serializer)
        }
    }

    pub fn deserialize<'de, T, D>(deserializer: D) -> Result<Vec<[T; 3]>, D::Error>
    where
        T: bytemuck::Pod + Deserialize<'de>,
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Form<T> {
            Packed(String),
            List(Vec<[T; 3]>),
        }
        match Form::deserialize(deserializer)? {
            Form::List(list) => Ok(list),
            Form::Packed(text) => {
                let bytes = STANDARD.decode(text).map_err(D::Error::custom)?;
                if !bytes.len().is_multiple_of(size_of::<[T; 3]>()) {
                    return Err(D::Error::custom("packed list has a partial element"));
                }
                Ok(bytemuck::pod_collect_to_vec(&bytes))
            }
        }
    }
}

impl TriangleMeshData {
    /// Strictly validates this mesh before it is uploaded or voxelized.
    ///
    /// Rejects: empty vertex/triangle lists, oversized meshes, non-finite or
    /// absurdly large coordinates, out-of-bounds indices, repeated indices, and
    /// meshes whose triangles are all degenerate (zero area).
    pub fn validate(&self) -> FluidResult<()> {
        if self.vertices.is_empty() {
            return Err(FluidError::InvalidGeometry(
                "triangle mesh has no vertices".to_string(),
            ));
        }
        if self.triangles.is_empty() {
            return Err(FluidError::InvalidGeometry(
                "triangle mesh has no triangles".to_string(),
            ));
        }
        if self.vertices.len() > MAX_MESH_VERTICES {
            return Err(FluidError::InvalidGeometry(format!(
                "triangle mesh has {} vertices (max {MAX_MESH_VERTICES})",
                self.vertices.len()
            )));
        }
        if self.triangles.len() > MAX_MESH_TRIANGLES {
            return Err(FluidError::InvalidGeometry(format!(
                "triangle mesh has {} triangles (max {MAX_MESH_TRIANGLES})",
                self.triangles.len()
            )));
        }

        for (i, vertex) in self.vertices.iter().enumerate() {
            for (axis, component) in vertex.iter().enumerate() {
                if !component.is_finite() {
                    return Err(FluidError::InvalidGeometry(format!(
                        "vertex[{i}][{axis}] is not finite"
                    )));
                }
                if component.abs() > MAX_WORLD_COORD {
                    return Err(FluidError::InvalidGeometry(format!(
                        "vertex[{i}][{axis}]={component} exceeds +/-{MAX_WORLD_COORD} m"
                    )));
                }
            }
        }

        let vertex_count = self.vertices.len();
        let mut non_degenerate = 0usize;
        for (t, tri) in self.triangles.iter().enumerate() {
            for (corner, index) in tri.iter().enumerate() {
                if *index as usize >= vertex_count {
                    return Err(FluidError::InvalidGeometry(format!(
                        "triangle[{t}][{corner}]={index} is out of bounds (vertices: {vertex_count})"
                    )));
                }
            }
            if tri[0] == tri[1] || tri[1] == tri[2] || tri[0] == tri[2] {
                continue;
            }
            let a = self.vertices[tri[0] as usize];
            let b = self.vertices[tri[1] as usize];
            let c = self.vertices[tri[2] as usize];
            let ab = sub(b, a);
            let ac = sub(c, a);
            let area2 = len(cross(ab, ac));
            let scale2 = len_sq(ab).max(len_sq(ac)).max(len_sq(sub(c, b)));
            if area2.is_finite() && area2 > MIN_TRI_AREA2_REL * scale2 {
                non_degenerate += 1;
            }
        }
        if non_degenerate == 0 {
            return Err(FluidError::InvalidGeometry(format!(
                "triangle mesh has no non-degenerate triangles ({} collapsed)",
                self.triangles.len()
            )));
        }
        Ok(())
    }

    /// Area-weighted centroid, used as the rigid-body rotation pivot.
    ///
    /// Falls back to the mean vertex position when every triangle is degenerate
    /// (which [`TriangleMeshData::validate`] rejects anyway).
    pub fn area_weighted_centroid(&self) -> [f32; 3] {
        let mut acc = [0.0f64; 3];
        let mut area_sum = 0.0f64;
        for tri in &self.triangles {
            let (Some(a), Some(b), Some(c)) = (
                self.vertices.get(tri[0] as usize),
                self.vertices.get(tri[1] as usize),
                self.vertices.get(tri[2] as usize),
            ) else {
                continue;
            };
            let area = 0.5 * len(cross(sub(*b, *a), sub(*c, *a))) as f64;
            if !area.is_finite() || area <= 0.0 {
                continue;
            }
            area_sum += area;
            for axis in 0..3 {
                acc[axis] += area * ((a[axis] + b[axis] + c[axis]) / 3.0) as f64;
            }
        }
        if area_sum > 0.0 && area_sum.is_finite() {
            return [
                (acc[0] / area_sum) as f32,
                (acc[1] / area_sum) as f32,
                (acc[2] / area_sum) as f32,
            ];
        }
        if self.vertices.is_empty() {
            return [0.0; 3];
        }
        let inv = 1.0 / self.vertices.len() as f32;
        let mut mean = [0.0f32; 3];
        for vertex in &self.vertices {
            mean[0] += vertex[0] * inv;
            mean[1] += vertex[1] * inv;
            mean[2] += vertex[2] * inv;
        }
        mean
    }
}

// ---------------------------------------------------------------------------
// Collider shapes
// ---------------------------------------------------------------------------

/// Geometry of a single obstacle / collider.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ColliderShape {
    /// Infinite half-space `dot(p, normal) <= offset`. `normal` must be non-zero.
    Plane { normal: [f32; 3], offset: f32 },
    /// Axis-aligned box.
    Box {
        center: [f32; 3],
        half_extents: [f32; 3],
    },
    /// Sphere.
    Sphere { center: [f32; 3], radius: f32 },
    /// Capsule: the swept sphere of the segment `a`-`b`.
    Capsule {
        a: [f32; 3],
        b: [f32; 3],
        radius: f32,
    },
    /// Z-aligned finite cylinder (matches `sdf_cylinder` in `collider_sdf.wgsl`).
    Cylinder {
        center: [f32; 3],
        radius: f32,
        half_height: f32,
    },
    /// Static meshes use the frozen CPU band; keyed meshes use a GPU
    /// bind-space BVH and rotate around the supplied pivot (default origin).
    TriangleMesh(TriangleMeshData),
    /// Fixed-topology triangle mesh with per-frame world-space vertex positions.
    /// Uses a reusable swept-AABB GPU BVH with exact substep interpolation,
    /// angle-weighted pseudonormals, and barycentric surface velocity.
    DeformingMesh(DeformingMeshData),
}

impl ColliderShape {
    /// Primitive kind code shared with `shaders/collider_sdf.wgsl`
    /// (`0=Plane, 1=Box, 2=Sphere, 3=Capsule, 4=Cylinder`; meshes have no code).
    pub fn kind_code(&self) -> Option<u32> {
        match self {
            Self::Plane { .. } => Some(0),
            Self::Box { .. } => Some(1),
            Self::Sphere { .. } => Some(2),
            Self::Capsule { .. } => Some(3),
            Self::Cylinder { .. } => Some(4),
            Self::TriangleMesh(_) | Self::DeformingMesh(_) => None,
        }
    }

    /// True for analytic shapes with a primitive code.
    pub fn is_analytic(&self) -> bool {
        self.kind_code().is_some()
    }

    /// Strictly validates the shape parameters.
    pub fn validate(&self) -> FluidResult<()> {
        match self {
            Self::Plane { normal, offset } => {
                check_vec3("plane.normal", *normal, 1.0e4)?;
                let l2 = len_sq(*normal);
                if !l2.is_finite() || l2 <= NORMAL_EPS2 {
                    return Err(FluidError::InvalidGeometry(
                        "plane.normal must be non-zero".to_string(),
                    ));
                }
                check_finite("plane.offset", *offset, -MAX_WORLD_COORD, MAX_WORLD_COORD)
            }
            Self::Box {
                center,
                half_extents,
            } => {
                check_vec3("box.center", *center, MAX_WORLD_COORD)?;
                for (axis, extent) in half_extents.iter().enumerate() {
                    if !extent.is_finite() || *extent < RADIUS_EPS || *extent > MAX_WORLD_COORD {
                        return Err(FluidError::InvalidGeometry(format!(
                            "box.half_extents[{axis}]={extent} must be finite and within [{RADIUS_EPS}, {MAX_WORLD_COORD}]"
                        )));
                    }
                }
                Ok(())
            }
            Self::Sphere { center, radius } => {
                check_vec3("sphere.center", *center, MAX_WORLD_COORD)?;
                check_finite("sphere.radius", *radius, RADIUS_EPS, MAX_WORLD_COORD)
            }
            Self::Capsule { a, b, radius } => {
                check_vec3("capsule.a", *a, MAX_WORLD_COORD)?;
                check_vec3("capsule.b", *b, MAX_WORLD_COORD)?;
                check_finite("capsule.radius", *radius, RADIUS_EPS, MAX_WORLD_COORD)
            }
            Self::Cylinder {
                center,
                radius,
                half_height,
            } => {
                check_vec3("cylinder.center", *center, MAX_WORLD_COORD)?;
                check_finite("cylinder.radius", *radius, RADIUS_EPS, MAX_WORLD_COORD)?;
                check_finite(
                    "cylinder.half_height",
                    *half_height,
                    RADIUS_EPS,
                    MAX_WORLD_COORD,
                )
            }
            Self::TriangleMesh(mesh) => mesh.validate(),
            Self::DeformingMesh(mesh) => mesh.validate(),
        }
    }

    /// Exact signed distance and unit outward normal at `p`.
    ///
    /// For [`ColliderShape::TriangleMesh`] this is a brute-force `O(triangles)`
    /// query (nearest surface point plus a generalized winding-number sign), so
    /// prefer the voxelized band for per-voxel use.
    pub fn evaluate_sdf(&self, p: [f32; 3]) -> ([f32; 3], f32) {
        match self {
            Self::Plane { normal, offset } => {
                let n = normalize_or(*normal, [0.0, 1.0, 0.0]);
                (n, dot(p, n) - *offset)
            }
            Self::Box {
                center,
                half_extents,
            } => sdf_box(p, *center, *half_extents),
            Self::Sphere { center, radius } => sdf_sphere(p, *center, *radius),
            Self::Capsule { a, b, radius } => sdf_capsule(p, *a, *b, *radius),
            Self::Cylinder {
                center,
                radius,
                half_height,
            } => sdf_cylinder(p, *center, *radius, *half_height),
            Self::TriangleMesh(mesh) => mesh_sdf_point(mesh, p),
            Self::DeformingMesh(mesh) => {
                let f0 = mesh.frames.first().map_or(0.0, |f| f64::from(f.frame));
                let (n, d, _) = mesh.evaluate_sdf_and_velocity(p, f0, 1.0);
                (n, d)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Collider
// ---------------------------------------------------------------------------

/// Absolute rigid offset from the authored shape at a source frame. Translation
/// (also accepted as `position`) is in world metres; quaternion components are XYZW (identity = [0,0,0,1]).
/// The pose at integer f is the END of the step producing frame f.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ColliderKeyframe {
    pub frame: i32,
    #[serde(default, alias = "position")]
    pub translation: [f32; 3],
    #[serde(default = "identity_rotation", alias = "rotation_xyzw")]
    pub rotation: [f32; 4],
}

fn identity_rotation() -> [f32; 4] {
    Quat::IDENTITY.to_array()
}

/// Rigid transform, shared by emitter clipping, meshing, receivers and the
/// actual substep descriptors. Geometry is expressed in the bind pose.
#[derive(Clone, Copy, Debug)]
pub struct ColliderPose {
    pub pivot: Vec3,
    pub translation: Vec3,
    pub rotation: Quat,
    pub linear_velocity: Vec3,
    pub angular_velocity: Vec3,
}

impl ColliderPose {
    pub fn world(&self, local: Vec3) -> Vec3 {
        self.pivot + self.translation + self.rotation * (local - self.pivot)
    }

    pub fn local(&self, world: Vec3) -> Vec3 {
        self.pivot + self.rotation.conjugate() * (world - self.pivot - self.translation)
    }

    pub fn velocity(&self, world: Vec3) -> Vec3 {
        self.linear_velocity
            + self
                .angular_velocity
                .cross(world - self.pivot - self.translation)
    }

    pub fn evaluate(&self, shape: &ColliderShape, world: Vec3) -> (Vec3, f32) {
        let (normal, d) = shape.evaluate_sdf(self.local(world).to_array());
        (self.rotation * Vec3::from(normal), d)
    }
}

impl Collider {
    fn reference(&self) -> Vec3 {
        if let Some(pivot) = self.pivot {
            return Vec3::from(pivot);
        }
        match &self.shape {
            ColliderShape::Box { center, .. }
            | ColliderShape::Cylinder { center, .. }
            | ColliderShape::Sphere { center, .. } => Vec3::from(*center),
            ColliderShape::Capsule { a, b, .. } => 0.5 * (Vec3::from(*a) + Vec3::from(*b)),
            ColliderShape::Plane { normal, offset } => {
                Vec3::from(*normal).normalize_or_zero() * *offset
            }
            ColliderShape::TriangleMesh(_) | ColliderShape::DeformingMesh(_) => Vec3::ZERO,
        }
    }

    /// Linear translation and shortest-arc SLERP. Hold outside the keys;
    /// derivative at a key belongs to the interval just completed. The
    /// velocity-only V2 conveyor boundary stays stationary geometrically.
    pub fn pose(&self, frame: f64, frame_dt: f32) -> ColliderPose {
        let mut pose = ColliderPose {
            pivot: self.reference(),
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            linear_velocity: self.linear_velocity.into(),
            angular_velocity: self.angular_velocity.into(),
        };
        let keys = &self.keyframes;
        if keys.is_empty() {
            return pose;
        }
        let end = keys.partition_point(|k| f64::from(k.frame) < frame);
        let b = &keys[end.min(keys.len() - 1)];
        let qb = Quat::from_array(b.rotation).normalize();
        pose.translation = b.translation.into();
        pose.rotation = qb;
        if end > 0 && end < keys.len() {
            let a = &keys[end - 1];
            let span = f64::from(b.frame) - f64::from(a.frame);
            let fraction = ((frame - f64::from(a.frame)) / span) as f32;
            let seconds = span as f32 * frame_dt;
            let qa = Quat::from_array(a.rotation).normalize();
            let delta = (qb * qa.conjugate()).normalize();
            let axis = if delta.w < 0.0 { -delta } else { delta }.to_scaled_axis();
            let start = Vec3::from(a.translation);
            pose.linear_velocity = (pose.translation - start) / seconds;
            pose.angular_velocity = axis / seconds;
            pose.translation = start.lerp(pose.translation, fraction);
            pose.rotation = (Quat::from_scaled_axis(axis * fraction) * qa).normalize();
        }
        pose
    }

    /// Bound |v| + |omega| r over the moving solid for the CFL test.
    pub(crate) fn sweep_distance(&self, frame: u32, domain: &DomainConfig) -> f32 {
        if !self.enabled {
            return 0.0;
        }
        if let ColliderShape::DeformingMesh(mesh) = &self.shape {
            return mesh.max_displacement_in_domain(
                frame,
                domain.domain_min,
                domain.domain_max,
                4.0 * domain.voxel_size(),
            );
        }
        if self.keyframes.len() < 2 {
            return 0.0;
        }
        let pose = self.pose(f64::from(frame) + 1.0, domain.frame_dt());
        let r = match &self.shape {
            ColliderShape::Box {
                center,
                half_extents,
            } => pose.pivot.distance((*center).into()) + Vec3::from(*half_extents).length(),
            ColliderShape::Sphere { center, radius } => {
                pose.pivot.distance((*center).into()) + radius
            }
            ColliderShape::Cylinder {
                center,
                radius,
                half_height,
            } => pose.pivot.distance((*center).into()) + radius.hypot(*half_height),
            ColliderShape::Capsule { a, b, radius } => {
                pose.pivot
                    .distance((*a).into())
                    .max(pose.pivot.distance((*b).into()))
                    + radius
            }
            _ => {
                let pivot = pose.pivot + pose.translation;
                (Vec3::from(domain.domain_min) - pivot)
                    .abs()
                    .max((Vec3::from(domain.domain_max) - pivot).abs())
                    .length()
            }
        };
        domain.frame_dt() * (pose.linear_velocity.length() + pose.angular_velocity.length() * r)
    }

    fn validate_motion(&self) -> FluidResult<()> {
        if let Some(p) = self.pivot {
            check_vec3("collider.pivot", p, MAX_WORLD_COORD)?;
        }
        if matches!(&self.shape, ColliderShape::DeformingMesh(_)) {
            if !self.keyframes.is_empty() {
                return Err(FluidError::InvalidGeometry(format!(
                    "{}: deforming mesh vertices are already in world space; omit rigid keyframes",
                    self.id
                )));
            }
            if self.linear_velocity != [0.0; 3] || self.angular_velocity != [0.0; 3] {
                return Err(FluidError::InvalidGeometry(format!(
                    "{}: deforming mesh derives surface velocities from vertex snapshots; omit linear_velocity and angular_velocity",
                    self.id
                )));
            }
            return Ok(());
        }
        if self.keyframes.is_empty() {
            return Ok(());
        }
        if self.linear_velocity != [0.0; 3] || self.angular_velocity != [0.0; 3] {
            return Err(FluidError::InvalidGeometry(format!(
                "{}: keyframes derive surface velocities; omit linear_velocity and angular_velocity",
                self.id
            )));
        }
        let mut prev = None;
        for k in &self.keyframes {
            check_vec3("keyframe.translation", k.translation, MAX_WORLD_COORD)?;
            if prev.is_some_and(|f| f >= k.frame) {
                return Err(FluidError::InvalidGeometry(format!(
                    "{}: keyframes must be strictly increasing (frame {})",
                    self.id, k.frame
                )));
            }
            let q = Quat::from_array(k.rotation);
            if !q.is_finite() || (q.length_squared() - 1.0).abs() > 0.002 {
                return Err(FluidError::InvalidGeometry(format!(
                    "{}: rotation must be a unit [x,y,z,w] quaternion at frame {}",
                    self.id, k.frame
                )));
            }
            prev = Some(k.frame);
        }
        Ok(())
    }
}

/// A rigid obstacle that repels / carries fluid, with per-collider wetting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Collider {
    /// Stable identifier used for debugging, lookups, and serialized scenes.
    pub id: String,
    /// Collider geometry.
    pub shape: ColliderShape,
    /// Rigid-body linear velocity (m/s) of the collider surface.
    pub linear_velocity: [f32; 3],
    /// Rigid-body angular velocity (rad/s); the surface moves by `omega x r`.
    pub angular_velocity: [f32; 3],
    /// Prescribed rigid motion sampled on every liquid substep.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keyframes: Vec<ColliderKeyframe>,
    /// Shared world-space rotation origin for a compound object.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pivot: Option<[f32; 3]>,
    /// Sticky walls keep an extra adhesion grip (blood / ooze filming).
    pub sticky: bool,
    /// Wall friction override in `[0, 100]`; `None` uses the domain default.
    pub friction_override: Option<f32>,
    /// Adhesion strength override in `[0, 1e4]`; `None` uses the domain default.
    pub adhesion_override: Option<f32>,
    /// Disabled colliders are ignored by voxelization and GPU upload.
    pub enabled: bool,
}

impl Collider {
    /// Strictly validates the identifier, geometry, motion, and overrides.
    pub fn validate(&self) -> FluidResult<()> {
        if self.id.trim().is_empty() {
            return Err(FluidError::InvalidGeometry(
                "collider.id must not be empty".to_string(),
            ));
        }
        if self.id.len() > MAX_ID_LEN {
            return Err(FluidError::InvalidGeometry(format!(
                "collider.id is {} bytes (max {MAX_ID_LEN})",
                self.id.len()
            )));
        }
        if self.id.chars().any(char::is_control) {
            return Err(FluidError::InvalidGeometry(
                "collider.id must not contain control characters".to_string(),
            ));
        }
        self.shape.validate()?;
        self.validate_motion()?;
        check_vec3(
            "collider.linear_velocity",
            self.linear_velocity,
            MAX_COLLIDER_LIN_VEL,
        )?;
        check_vec3(
            "collider.angular_velocity",
            self.angular_velocity,
            MAX_COLLIDER_ANG_VEL,
        )?;
        if let Some(friction) = self.friction_override {
            check_finite("collider.friction_override", friction, 0.0, 100.0)?;
        }
        if let Some(adhesion) = self.adhesion_override {
            check_finite("collider.adhesion_override", adhesion, 0.0, 1.0e4)?;
        }
        Ok(())
    }

    /// True when the collider surface is moving (and therefore `moving` in the
    /// GPU flag word).
    pub fn is_moving(&self) -> bool {
        !self.keyframes.is_empty()
            || self.is_deforming_animated()
            || self.linear_velocity.iter().any(|v| *v != 0.0)
            || self.angular_velocity.iter().any(|w| *w != 0.0)
    }

    /// True when this collider is a deforming mesh with multiple frame snapshots.
    pub fn is_deforming_animated(&self) -> bool {
        matches!(&self.shape, ColliderShape::DeformingMesh(m) if m.is_animated())
    }

    pub(crate) fn keyed_mesh(&self) -> Option<&TriangleMeshData> {
        match &self.shape {
            ColliderShape::TriangleMesh(m) if self.enabled && !self.keyframes.is_empty() => Some(m),
            _ => None,
        }
    }

    pub(crate) fn deforming_mesh(&self) -> Option<&DeformingMeshData> {
        match &self.shape {
            ColliderShape::DeformingMesh(m) if self.enabled => Some(m),
            _ => None,
        }
    }

    pub(crate) fn has_descriptor(&self) -> bool {
        self.enabled
            && (self.shape.is_analytic()
                || !self.keyframes.is_empty()
                || matches!(&self.shape, ColliderShape::DeformingMesh(_)))
    }

    /// Packs an analytic collider into the 128-byte [`GpuColliderPrim`] layout.
    ///
    /// Triangle meshes and disabled colliders return `None`. Field packing
    /// matches `shaders/collider_sdf.wgsl`:
    ///
    /// * `kind_flags = [kind, sticky | moving << 1, 0, 0]`
    /// * `p0 = [centre_or_normal, radius]`
    /// * `p1 = [half_extents_or_capsule_b, plane_offset_or_half_height]`
    /// * `vel_lin = [v_lin, adhesion]` — the SDF pass forwards `.w` into the
    ///   obstacle velocity volume as the per-cell adhesion coefficient.
    /// * `vel_ang_adh = [omega, friction]` — the shader leaves `.w` unused
    ///   (`pad`), so the friction override rides there for CPU/GPU consumers.
    ///
    /// A `.w` of `-1.0` means "no override, use the domain default".
    pub fn to_gpu_prim(&self) -> Option<GpuColliderPrim> {
        self.shape.kind_code()?;
        self.primitive_at(0.0, 1.0)
    }

    pub(crate) fn primitive_at(&self, frame: f64, frame_dt: f32) -> Option<GpuColliderPrim> {
        let pose = self.pose(frame, frame_dt);
        if !self.enabled {
            return None;
        }
        let kind = match self.shape.kind_code() {
            Some(kind) => kind,
            None if matches!(&self.shape, ColliderShape::DeformingMesh(_)) => 6,
            None if !self.keyframes.is_empty() => 5,
            None => return None,
        };
        let mut flag_bits = if self.sticky { 1u32 } else { 0u32 };
        if self.is_moving() {
            flag_bits |= 1 << 1;
        }
        let adhesion = self.adhesion_override.unwrap_or(-1.0);
        let friction = self.friction_override.unwrap_or(-1.0);

        let (p0, p1) = match &self.shape {
            ColliderShape::Plane { normal, offset } => {
                let n = normalize_or(*normal, [0.0, 1.0, 0.0]);
                ([n[0], n[1], n[2], 0.0], [0.0, 0.0, 0.0, *offset])
            }
            ColliderShape::Box {
                center,
                half_extents,
            } => {
                let h = [
                    half_extents[0].max(RADIUS_EPS),
                    half_extents[1].max(RADIUS_EPS),
                    half_extents[2].max(RADIUS_EPS),
                ];
                (
                    [center[0], center[1], center[2], 0.0],
                    [h[0], h[1], h[2], 0.0],
                )
            }
            ColliderShape::Sphere { center, radius } => (
                [center[0], center[1], center[2], radius.max(RADIUS_EPS)],
                [0.0; 4],
            ),
            ColliderShape::Capsule { a, b, radius } => (
                [a[0], a[1], a[2], radius.max(RADIUS_EPS)],
                [b[0], b[1], b[2], 0.0],
            ),
            ColliderShape::Cylinder {
                center,
                radius,
                half_height,
            } => (
                [center[0], center[1], center[2], radius.max(RADIUS_EPS)],
                [0.0, 0.0, 0.0, half_height.max(RADIUS_EPS)],
            ),
            ColliderShape::TriangleMesh(_) => ([0.; 4], [0.; 4]),
            ColliderShape::DeformingMesh(_) => {
                let inv_dt = if frame_dt.is_finite() && frame_dt > 0.0 {
                    1.0 / frame_dt
                } else {
                    0.0
                };
                ([1.0, inv_dt, 0.0, 0.0], [0.0; 4])
            }
        };

        let root_default = if matches!(&self.shape, ColliderShape::DeformingMesh(_)) {
            u32::MAX
        } else {
            u32::from(!self.keyframes.is_empty())
        };
        Some(GpuColliderPrim {
            kind_flags: [kind, flag_bits, root_default, 0],
            rotation: pose.rotation.to_array(),
            pivot: pose.pivot.extend(0.0).to_array(),
            translation: pose.translation.extend(0.0).to_array(),
            p0,
            p1,
            vel_lin: pose.linear_velocity.extend(adhesion).to_array(),
            vel_ang_adh: pose.angular_velocity.extend(friction).to_array(),
        })
    }

    /// Signed distance + unit outward normal at `p` (negative inside).
    ///
    /// Planes rotate about their closest surface point; all solid primitives
    /// rotate about their centre (see `rotation_reference` in the shader).
    /// Colliders carrying keyframes evaluate their frame-0 pose; static
    /// colliders evaluate bind space directly.
    pub fn evaluate_sdf(&self, p: [f32; 3]) -> ([f32; 3], f32) {
        if self.keyframes.is_empty() {
            self.shape.evaluate_sdf(p)
        } else {
            self.evaluate_sdf_with_pose(p, 0.0, 1.0)
        }
    }

    /// Signed distance at source-time `time_s` (keyframe frame index), with the
    /// collider pose composed before the bind-space SDF.
    pub fn evaluate_sdf_at(&self, p: [f32; 3], time_s: f32) -> f32 {
        self.evaluate_sdf_with_pose(p, f64::from(time_s), 1.0).1
    }

    /// Signed distance + unit outward normal at `p` with the collider pose
    /// evaluated at `frame` and `frame_dt` seconds per frame.
    pub fn evaluate_sdf_with_pose(
        &self,
        p: [f32; 3],
        frame: f64,
        frame_dt: f32,
    ) -> ([f32; 3], f32) {
        if self.keyframes.is_empty() {
            return self.shape.evaluate_sdf(p);
        }
        let pose = self.pose(frame, frame_dt);
        let (normal, dist) = pose.evaluate(&self.shape, Vec3::from(p));
        (normal.to_array(), dist)
    }

    /// Re-express this collider in a domain-local frame: `p_local =
    /// R^T (p_world - origin)`.
    ///
    /// Point-set and direction shapes transform their geometry directly.
    /// Axis-aligned `Box` and `Cylinder` shapes carry a static orientation
    /// keyframe when the transform rotates them, orienting their bind-space
    /// axes in the local frame. Keyframed rigid motion, pivots and velocities
    /// are transformed with the same right-handed algebra so local and world
    /// SDFs agree to float rounding.
    pub fn transformed_to_local(&self, xf: &DomainTransform) -> Self {
        if xf.is_identity() {
            return self.clone();
        }
        let mut out = self.clone();
        out.linear_velocity = xf.dir_world_to_local(self.linear_velocity);
        out.angular_velocity = xf.dir_world_to_local(self.angular_velocity);

        let q_xf = Quat::from_array(xf.rotation).normalize();
        let pure_translation = xf.rotation == [0.0, 0.0, 0.0, 1.0] || xf.rotation == [0.0, 0.0, 0.0, -1.0];
        let mut oriented_box = false;

        match &self.shape {
            ColliderShape::Plane { normal, offset } => {
                let unit_normal = normalize_or(*normal, [0.0, 1.0, 0.0]);
                let local_normal = xf.dir_world_to_local(unit_normal);
                let local_offset = *offset - dot(xf.origin, unit_normal);
                out.shape = ColliderShape::Plane {
                    normal: local_normal,
                    offset: local_offset,
                };
            }
            ColliderShape::Sphere { center, radius } => {
                out.shape = ColliderShape::Sphere {
                    center: xf.point_world_to_local(*center),
                    radius: *radius,
                };
            }
            ColliderShape::Capsule { a, b, radius } => {
                out.shape = ColliderShape::Capsule {
                    a: xf.point_world_to_local(*a),
                    b: xf.point_world_to_local(*b),
                    radius: *radius,
                };
            }
            ColliderShape::TriangleMesh(mesh) => {
                let vertices = mesh
                    .vertices
                    .iter()
                    .map(|v| xf.point_world_to_local(*v))
                    .collect();
                out.shape = ColliderShape::TriangleMesh(TriangleMeshData {
                    vertices,
                    triangles: mesh.triangles.clone(),
                });
            }
            ColliderShape::DeformingMesh(mesh) => {
                out.shape = ColliderShape::DeformingMesh(mesh.transformed_to_local(xf));
            }
            ColliderShape::Box { center, half_extents } => {
                let center_local = xf.point_world_to_local(*center);
                out.shape = ColliderShape::Box {
                    center: center_local,
                    half_extents: *half_extents,
                };
                if !pure_translation {
                    let pivot_w = self
                        .pivot
                        .map(Vec3::from)
                        .unwrap_or_else(|| Vec3::from(*center));
                    transform_oriented_primitive(
                        &mut out,
                        self,
                        xf,
                        q_xf,
                        Vec3::from(*center),
                        pivot_w,
                        center_local,
                    );
                    oriented_box = true;
                }
            }
            ColliderShape::Cylinder {
                center,
                radius,
                half_height,
            } => {
                let center_local = xf.point_world_to_local(*center);
                out.shape = ColliderShape::Cylinder {
                    center: center_local,
                    radius: *radius,
                    half_height: *half_height,
                };
                if !pure_translation {
                    let pivot_w = self
                        .pivot
                        .map(Vec3::from)
                        .unwrap_or_else(|| Vec3::from(*center));
                    transform_oriented_primitive(
                        &mut out,
                        self,
                        xf,
                        q_xf,
                        Vec3::from(*center),
                        pivot_w,
                        center_local,
                    );
                    oriented_box = true;
                }
            }
        }

        if !oriented_box {
            transform_point_set_motion(&mut out, self, xf, q_xf);
        }
        out
    }
}

fn transform_oriented_primitive(
    out: &mut Collider,
    original: &Collider,
    xf: &DomainTransform,
    q_xf: Quat,
    center_w: Vec3,
    pivot_w: Vec3,
    center_local: [f32; 3],
) {
    let q_inv = q_xf.conjugate();
    if original.keyframes.is_empty() {
        out.keyframes = vec![ColliderKeyframe {
            frame: 0,
            translation: [0.0; 3],
            rotation: q_inv.to_array(),
        }];
    } else {
        let mut keys = Vec::with_capacity(original.keyframes.len());
        for k in &original.keyframes {
            let q_w = Quat::from_array(k.rotation).normalize();
            let lever =
                q_w * (center_w - pivot_w) - (center_w - pivot_w);
            let t_world = Vec3::from(k.translation) + lever;
            keys.push(ColliderKeyframe {
                frame: k.frame,
                translation: xf.dir_world_to_local(t_world.to_array()),
                rotation: (q_inv * q_w).to_array(),
            });
        }
        out.keyframes = keys;
    }
    out.pivot = Some(center_local);
}

fn transform_point_set_motion(
    out: &mut Collider,
    original: &Collider,
    xf: &DomainTransform,
    q_xf: Quat,
) {
    let q_inv = q_xf.conjugate();
    if !original.keyframes.is_empty() {
        out.keyframes = original
            .keyframes
            .iter()
            .map(|k| ColliderKeyframe {
                frame: k.frame,
                translation: xf.dir_world_to_local(k.translation),
                rotation: (q_inv * Quat::from_array(k.rotation).normalize() * q_xf)
                    .to_array(),
            })
            .collect();
    }
    let needs_pivot = original.pivot.is_some()
        || !original.keyframes.is_empty()
        || original.angular_velocity != [0.0; 3];
    if needs_pivot {
        let pivot_w = original.reference();
        out.pivot = Some(xf.point_world_to_local(pivot_w.to_array()));
    } else {
        out.pivot = None;
    }
}

// ---------------------------------------------------------------------------
// Analytic SDF primitives (bit-for-bit mirrors of collider_sdf.wgsl)
// ---------------------------------------------------------------------------

fn sdf_box(p: [f32; 3], center: [f32; 3], half_extents: [f32; 3]) -> ([f32; 3], f32) {
    let rel = sub(p, center);
    let h = [
        half_extents[0].max(RADIUS_EPS),
        half_extents[1].max(RADIUS_EPS),
        half_extents[2].max(RADIUS_EPS),
    ];
    let q = [
        rel[0].abs() - h[0],
        rel[1].abs() - h[1],
        rel[2].abs() - h[2],
    ];
    let outside = [q[0].max(0.0), q[1].max(0.0), q[2].max(0.0)];
    let d_out = len(outside);
    let d_in = q[0].max(q[1]).max(q[2]).min(0.0);
    let d = d_out + d_in;

    let normal = if d_out > 1.0e-7 {
        let sx = if rel[0] >= 0.0 { 1.0 } else { -1.0 };
        let sy = if rel[1] >= 0.0 { 1.0 } else { -1.0 };
        let sz = if rel[2] >= 0.0 { 1.0 } else { -1.0 };
        normalize_or(
            [outside[0] * sx, outside[1] * sy, outside[2] * sz],
            [0.0, 1.0, 0.0],
        )
    } else if q[0] >= q[1] && q[0] >= q[2] {
        [if rel[0] >= 0.0 { 1.0 } else { -1.0 }, 0.0, 0.0]
    } else if q[1] >= q[2] {
        [0.0, if rel[1] >= 0.0 { 1.0 } else { -1.0 }, 0.0]
    } else {
        [0.0, 0.0, if rel[2] >= 0.0 { 1.0 } else { -1.0 }]
    };
    (normal, d)
}

fn sdf_sphere(p: [f32; 3], center: [f32; 3], radius: f32) -> ([f32; 3], f32) {
    let rel = sub(p, center);
    let r = radius.max(RADIUS_EPS);
    (normalize_or(rel, [0.0, 1.0, 0.0]), len(rel) - r)
}

fn sdf_capsule(p: [f32; 3], a: [f32; 3], b: [f32; 3], radius: f32) -> ([f32; 3], f32) {
    let r = radius.max(RADIUS_EPS);
    let ba = sub(b, a);
    let pa = sub(p, a);
    let ba_len2 = len_sq(ba);
    let h = if ba_len2 > NORMAL_EPS2 {
        (dot(pa, ba) / ba_len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let closest = add(a, scale(ba, h));
    let rel = sub(p, closest);
    (normalize_or(rel, [0.0, 1.0, 0.0]), len(rel) - r)
}

fn sdf_cylinder(p: [f32; 3], center: [f32; 3], radius: f32, half_height: f32) -> ([f32; 3], f32) {
    let r = radius.max(RADIUS_EPS);
    let hh = half_height.max(RADIUS_EPS);
    let rel = sub(p, center);

    let radial_len = (rel[0] * rel[0] + rel[1] * rel[1]).sqrt();
    let qx = radial_len - r;
    let qy = rel[2].abs() - hh;
    let outside = [qx.max(0.0), qy.max(0.0)];
    let d = (outside[0] * outside[0] + outside[1] * outside[1]).sqrt() + qx.max(qy).min(0.0);

    let radial_dir = if radial_len > RADIUS_EPS {
        [rel[0] / radial_len, rel[1] / radial_len, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let axial_sign = if rel[2] >= 0.0 { 1.0 } else { -1.0 };

    let normal = if qx > 0.0 && qy > 0.0 {
        normalize_or(
            [radial_dir[0] * qx, radial_dir[1] * qx, axial_sign * qy],
            [0.0, 0.0, 1.0],
        )
    } else if qx > qy {
        radial_dir
    } else {
        [0.0, 0.0, axial_sign]
    };
    (normal, d)
}

// ---------------------------------------------------------------------------
// Closest point on a triangle
// ---------------------------------------------------------------------------

/// Which feature of a triangle is closest to a query point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Feature {
    /// Corner `0`, `1`, or `2` (vertex pseudonormal).
    Vertex(usize),
    /// Edge `0 = (v0, v1)`, `1 = (v1, v2)`, `2 = (v2, v0)`.
    Edge(usize),
    /// Triangle interior (face normal).
    Face,
}

/// Exact closest point on `(a, b, c)` using the Voronoi-region decomposition.
fn closest_point_on_triangle(
    p: [f32; 3],
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
) -> ([f32; 3], Feature) {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, Feature::Vertex(0));
    }

    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, Feature::Vertex(1));
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        let v = if denom != 0.0 { d1 / denom } else { 0.0 };
        return (add(a, scale(ab, v)), Feature::Edge(0));
    }

    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, Feature::Vertex(2));
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        let w = if denom != 0.0 { d2 / denom } else { 0.0 };
        return (add(a, scale(ac, w)), Feature::Edge(2));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = (d4 - d3) + (d5 - d6);
        let w = if denom != 0.0 { (d4 - d3) / denom } else { 0.0 };
        return (add(b, scale(sub(c, b), w)), Feature::Edge(1));
    }

    let denom = va + vb + vc;
    if denom == 0.0 {
        return (a, Feature::Vertex(0));
    }
    let inv = 1.0 / denom;
    let v = vb * inv;
    let w = vc * inv;
    (add(a, add(scale(ab, v), scale(ac, w))), Feature::Face)
}

/// Solid angle of the triangle `(a, b, c)` seen from the origin (Van Oosterom &
/// Strackee), used by the winding-number sign test.
fn solid_angle(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    let la = len(a);
    let lb = len(b);
    let lc = len(c);
    if !la.is_finite() || !lb.is_finite() || !lc.is_finite() || la <= 0.0 || lb <= 0.0 || lc <= 0.0
    {
        return 0.0;
    }
    let numer = dot(a, cross(b, c));
    let denom = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb;
    let angle = 2.0 * numer.atan2(denom);
    if angle.is_finite() { angle } else { 0.0 }
}

/// Brute-force point query used by [`ColliderShape::evaluate_sdf`] for meshes.
fn mesh_sdf_point(mesh: &TriangleMeshData, p: [f32; 3]) -> ([f32; 3], f32) {
    let mut best_dist2 = f32::INFINITY;
    let mut best_point = p;
    let mut best_normal = [0.0f32, 1.0, 0.0];
    let mut winding = 0.0f32;
    let mut valid = false;

    for tri in &mesh.triangles {
        let (Some(a), Some(b), Some(c)) = (
            mesh.vertices.get(tri[0] as usize),
            mesh.vertices.get(tri[1] as usize),
            mesh.vertices.get(tri[2] as usize),
        ) else {
            continue;
        };
        let (a, b, c) = (*a, *b, *c);
        let face_n = cross(sub(b, a), sub(c, a));
        let area2 = len(face_n);
        if !area2.is_finite() || area2 <= 0.0 {
            continue;
        }
        valid = true;
        winding += solid_angle(sub(a, p), sub(b, p), sub(c, p));

        let (q, _) = closest_point_on_triangle(p, a, b, c);
        let dist2 = len_sq(sub(p, q));
        if dist2 < best_dist2 {
            best_dist2 = dist2;
            best_point = q;
            best_normal = scale(face_n, 1.0 / area2);
        }
    }

    if !valid {
        return ([0.0, 1.0, 0.0], SDF_FAR);
    }

    let dist = best_dist2.sqrt();
    let inside = winding / (4.0 * std::f32::consts::PI) > 0.5;
    if dist <= 1.0e-7 {
        let n = normalize_or(best_normal, [0.0, 1.0, 0.0]);
        return (n, if inside { -dist } else { dist });
    }
    let dir = scale(sub(p, best_point), 1.0 / dist);
    if inside {
        (scale(dir, -1.0), -dist)
    } else {
        (dir, dist)
    }
}

// ---------------------------------------------------------------------------
// Mesh acceleration structure for the narrow-band voxelizer
// ---------------------------------------------------------------------------

/// One triangle and the bounds of the subtree that starts with it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Node {
    pub tri: u32,
    pub lo: Vec3,
    pub hi: Vec3,
    pub end: u32,
}

// Preorder BVH with a stackless skip pointer: no per-particle loop over
// the whole triangle soup.
fn index(nodes: &mut [Node], base: usize) {
    if nodes.is_empty() {
        return;
    }
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = -lo;
    let mut clo = Vec3::splat(f32::INFINITY);
    let mut chi = -clo;
    for n in nodes.iter() {
        lo = lo.min(n.lo);
        hi = hi.max(n.hi);
        let c = n.lo + n.hi;
        clo = clo.min(c);
        chi = chi.max(c);
    }
    let cext = chi - clo;
    let extent = if cext.max_element() > 0.0 {
        cext
    } else {
        hi - lo
    };
    let mut axis = if extent.x >= extent.y.max(extent.z) {
        0
    } else if extent.y >= extent.z {
        1
    } else {
        2
    };
    // 3-axis binned SAH (8 bins) on centroid bounds for subtrees >= 16,
    // separating curved/hollow surfaces and flat caps cleanly so closest-point
    // BVH traversal visits O(log T) nodes. All GPU/CPU traversals are stackless
    // skip-pointer walks, so arbitrary unbalanced SAH splits are exact.
    let total = nodes.len();
    let mut middle = total / 2;
    if total >= 16 && cext.max_element() > 0.0 {
        const BINS: usize = 8;
        let area = |a: Vec3, b: Vec3| -> f32 {
            let d = (b - a).max(Vec3::ZERO);
            d.x * d.y + d.y * d.z + d.z * d.x
        };
        let mut best_cost = f32::INFINITY;
        let mut best_left = 0usize;
        let mut best_axis = axis;
        let min_side = (total / 16).max(1);
        for ax in 0..3 {
            if cext[ax] <= 0.0 {
                continue;
            }
            let mut count = [0u32; BINS];
            let mut blo = [Vec3::splat(f32::INFINITY); BINS];
            let mut bhi = [Vec3::splat(f32::NEG_INFINITY); BINS];
            let scale = BINS as f32 / cext[ax];
            let cmin = clo[ax];
            for n in nodes.iter() {
                let b = (((n.lo[ax] + n.hi[ax] - cmin) * scale) as usize).min(BINS - 1);
                count[b] += 1;
                blo[b] = blo[b].min(n.lo);
                bhi[b] = bhi[b].max(n.hi);
            }
            let mut r_lo = [Vec3::splat(f32::INFINITY); BINS];
            let mut r_hi = [Vec3::splat(f32::NEG_INFINITY); BINS];
            let mut r_cnt = [0u32; BINS];
            let mut acc_lo = Vec3::splat(f32::INFINITY);
            let mut acc_hi = Vec3::splat(f32::NEG_INFINITY);
            let mut acc_c = 0u32;
            for b in (1..BINS).rev() {
                acc_lo = acc_lo.min(blo[b]);
                acc_hi = acc_hi.max(bhi[b]);
                acc_c += count[b];
                r_lo[b] = acc_lo;
                r_hi[b] = acc_hi;
                r_cnt[b] = acc_c;
            }
            let mut l_lo = Vec3::splat(f32::INFINITY);
            let mut l_hi = Vec3::splat(f32::NEG_INFINITY);
            let mut l_cnt = 0u32;
            for b in 0..BINS - 1 {
                l_lo = l_lo.min(blo[b]);
                l_hi = l_hi.max(bhi[b]);
                l_cnt += count[b];
                let lc = l_cnt as usize;
                let rc = r_cnt[b + 1] as usize;
                if lc < min_side || rc < min_side {
                    continue;
                }
                let cost = l_cnt as f32 * area(l_lo, l_hi)
                    + r_cnt[b + 1] as f32 * area(r_lo[b + 1], r_hi[b + 1]);
                if cost < best_cost {
                    best_cost = cost;
                    best_left = lc;
                    best_axis = ax;
                }
            }
        }
        if best_left > 0 && best_left < total {
            middle = best_left;
            axis = best_axis;
        }
    }
    nodes.select_nth_unstable_by(middle, |a, b| {
        (a.lo[axis] + a.hi[axis]).total_cmp(&(b.lo[axis] + b.hi[axis]))
    });
    nodes.swap(0, middle);
    let (left, right) = nodes[1..].split_at_mut(middle);
    if total >= 16_384 {
        std::thread::scope(|s| {
            s.spawn(|| index(left, base + 1));
            index(right, base + 1 + middle);
        });
    } else {
        index(left, base + 1);
        index(right, base + 1 + middle);
    }
    nodes[0].lo = lo;
    nodes[0].hi = hi;
    nodes[0].end = (base + nodes.len()) as u32;
}

pub(crate) fn mesh_bvh(vertices: &[[f32; 3]], triangles: &[[u32; 3]]) -> Vec<Node> {
    let mut nodes = triangles
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let [a, b, c] = t.map(|i| Vec3::from(vertices[i as usize]));
            Node {
                tri: i as u32,
                lo: a.min(b).min(c),
                hi: a.max(b).max(c),
                end: 0,
            }
        })
        .collect::<Vec<_>>();
    index(&mut nodes, 0);

    nodes
}

/// Reuse the immutable tail of the primitive binding: drift already uses
/// all eight portable storage slots. Each node is one 128-byte record.
/// Only the sign uses the vertex pseudonormals, packed as 3 x 10 bits.
/// The closest point and contact normal are evaluated at full precision.
pub(crate) fn collision_nodes(mesh: &TriangleMeshData, base: u32) -> Vec<GpuColliderPrim> {
    let accel = MeshAccel::build(mesh);
    mesh_bvh(&accel.positions, &accel.indices)
        .into_iter()
        .map(|node| {
            let i = node.tri as usize;
            let [a, b, c] = accel.indices[i].map(|j| {
                Vec3::from(accel.positions[j as usize])
                    .extend(0.)
                    .to_array()
            });
            let vertex = |k| {
                let n = normalize_or(
                    accel.feature_normal(i, Feature::Vertex(k)),
                    accel.face_normals[i],
                );
                let [x, y, z] = n.map(|v| (v * 511.).round() as i32 as u32 & 1023);
                x | y << 10 | z << 20
            };
            let edge = |k| Vec3::from(accel.feature_normal(i, Feature::Edge(k)));
            let ca = edge(2);
            GpuColliderPrim {
                kind_flags: [base + node.end, vertex(0), vertex(1), vertex(2)],
                p0: node.lo.extend(ca.x).to_array(),
                p1: node.hi.extend(ca.y).to_array(),
                vel_lin: a,
                vel_ang_adh: b,
                rotation: [c[0], c[1], c[2], ca.z],
                pivot: edge(0).extend(0.).to_array(),
                translation: edge(1).extend(0.).to_array(),
            }
        })
        .collect()
}

/// Precomputed per-mesh data: face normals, angle-weighted vertex pseudonormals,
/// an edge-pseudonormal table, and the rigid-body rotation pivot.
struct MeshAccel {
    positions: Vec<[f32; 3]>,
    /// Only non-degenerate triangles are kept.
    indices: Vec<[u32; 3]>,
    face_normals: Vec<[f32; 3]>,
    vertex_pseudo: Vec<[f32; 3]>,
    /// Sorted `(edge_key, accumulated face normal)` pairs (manifold edge pseudo).
    edges: Vec<(u64, [f32; 3])>,
    centroid: [f32; 3],
}

impl MeshAccel {
    fn build(mesh: &TriangleMeshData) -> Self {
        let positions = mesh.vertices.clone();
        let vertex_count = positions.len();
        let mut indices = Vec::with_capacity(mesh.triangles.len());
        let mut face_normals = Vec::with_capacity(mesh.triangles.len());
        let mut vertex_pseudo = vec![[0.0f32; 3]; vertex_count];
        let mut edge_entries: Vec<(u64, [f32; 3])> = Vec::with_capacity(mesh.triangles.len() * 3);

        for tri in &mesh.triangles {
            let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if ia >= vertex_count || ib >= vertex_count || ic >= vertex_count {
                continue;
            }
            if ia == ib || ib == ic || ia == ic {
                continue;
            }
            let a = positions[ia];
            let b = positions[ib];
            let c = positions[ic];
            let ab = sub(b, a);
            let ac = sub(c, a);
            let face = cross(ab, ac);
            let area2 = len(face);
            let scale2 = len_sq(ab).max(len_sq(ac)).max(len_sq(sub(c, b)));
            if !area2.is_finite() || area2 <= MIN_TRI_AREA2_REL * scale2 {
                continue;
            }
            let n = scale(face, 1.0 / area2);
            indices.push(*tri);
            face_normals.push(n);

            // Angle-weighted pseudonormals (Baerentzen & Aanaes).
            let ang_a = angle_between(ab, ac);
            let ang_b = angle_between(sub(a, b), sub(c, b));
            let ang_c = angle_between(sub(a, c), sub(b, c));
            accumulate(&mut vertex_pseudo[ia], scale(n, ang_a));
            accumulate(&mut vertex_pseudo[ib], scale(n, ang_b));
            accumulate(&mut vertex_pseudo[ic], scale(n, ang_c));

            // Edge pseudonormals: the sum of the incident face normals.
            edge_entries.push((edge_key(tri[0], tri[1]), n));
            edge_entries.push((edge_key(tri[1], tri[2]), n));
            edge_entries.push((edge_key(tri[2], tri[0]), n));
        }

        edge_entries.sort_by_key(|(key, _)| *key);
        let mut edges: Vec<(u64, [f32; 3])> = Vec::with_capacity(edge_entries.len());
        for (key, n) in edge_entries {
            match edges.last_mut() {
                Some((last_key, acc)) if *last_key == key => {
                    accumulate(acc, n);
                }
                _ => edges.push((key, n)),
            }
        }

        let centroid = mesh.area_weighted_centroid();
        Self {
            positions,
            indices,
            face_normals,
            vertex_pseudo,
            edges,
            centroid,
        }
    }

    /// Outward pseudonormal of the closest feature of triangle `t`.
    fn feature_normal(&self, t: usize, feature: Feature) -> [f32; 3] {
        let tri = self.indices[t];
        let face = self.face_normals[t];
        match feature {
            Feature::Face => face,
            Feature::Vertex(corner) => {
                let index = tri[corner.min(2)] as usize;
                self.vertex_pseudo
                    .get(index)
                    .copied()
                    .filter(|v| len_sq(*v) > NORMAL_EPS2)
                    .unwrap_or(face)
            }
            Feature::Edge(edge) => {
                let (i, j) = match edge {
                    0 => (tri[0], tri[1]),
                    1 => (tri[1], tri[2]),
                    _ => (tri[2], tri[0]),
                };
                let key = edge_key(i, j);
                match self.edges.binary_search_by_key(&key, |(k, _)| *k) {
                    Ok(slot) => {
                        let pseudo = self.edges[slot].1;
                        if len_sq(pseudo) > NORMAL_EPS2 {
                            pseudo
                        } else {
                            face
                        }
                    }
                    Err(_) => face,
                }
            }
        }
    }
}

#[inline]
fn accumulate(acc: &mut [f32; 3], v: [f32; 3]) {
    acc[0] += v[0];
    acc[1] += v[1];
    acc[2] += v[2];
}

// ---------------------------------------------------------------------------
// Voxelization
// ---------------------------------------------------------------------------

/// Rigid-body motion of one collider surface.
#[derive(Debug, Clone, Copy)]
struct RigidMotion {
    lin: [f32; 3],
    ang: [f32; 3],
    pivot: [f32; 3],
}

impl RigidMotion {
    /// `v(p) = v_lin + omega x (p - pivot)`.
    fn velocity(&self, p: [f32; 3]) -> [f32; 3] {
        let w = cross(self.ang, sub(p, self.pivot));
        [self.lin[0] + w[0], self.lin[1] + w[1], self.lin[2] + w[2]]
    }
}

/// Sparse narrow band of a single mesh, keyed by cell.
///
/// Each mesh is voxelized on its own so its interior flood fill can see *only*
/// its own surfaces. Sharing one grid across meshes let one mesh's positive
/// band survive inside another mesh's solid, which is exactly the hollow
/// pocket that then reads as empty space to the solver.
struct MeshBand {
    /// Band slot of every cell, or `u32::MAX` when the cell is outside the band.
    slot_of: Vec<u32>,
    /// Linear cell index of every band slot.
    cells: Vec<u32>,
    /// `(normal.xyz, signed_distance)` per band slot.
    sdf: Vec<[f32; 4]>,
    /// `(surface_velocity.xyz, adhesion)` per band slot.
    vel: Vec<[f32; 4]>,
}

impl MeshBand {
    /// Allocates an empty band for a `cells`-sized lattice.
    fn new(cells: usize) -> Self {
        Self {
            slot_of: vec![u32::MAX; cells],
            cells: Vec::new(),
            sdf: Vec::new(),
            vel: Vec::new(),
        }
    }

    /// Drops every band value of the previous mesh.
    fn reset(&mut self) {
        for &cell in &self.cells {
            if let Some(slot) = self.slot_of.get_mut(cell as usize) {
                *slot = u32::MAX;
            }
        }
        self.cells.clear();
        self.sdf.clear();
        self.vel.clear();
    }
}

/// Signed union of every mesh, accumulated cell by cell.
///
/// Two values are tracked per cell: the **closest** surface distance any mesh
/// reported (the narrow band is only accurate there) and whether *any* mesh
/// contains the cell. The final signed distance keeps the closest band detail
/// but takes its sign from the union, i.e. `min(sdf_a, sdf_b)` over closed
/// meshes: overlapping solids can never leave a positive (empty) pocket inside
/// the union.
struct UnionGrid<'a> {
    /// `(normal.xyz, signed_distance)` per cell, written through to the caller.
    sdf: &'a mut [[f32; 4]],
    /// `(surface_velocity.xyz, adhesion)` per cell, from the closest surface.
    vel: &'a mut [[f32; 4]],
    /// Smallest `|signed_distance|` any mesh reported for the cell.
    best: Vec<f32>,
    /// Set once a mesh contains the cell.
    solid: Vec<bool>,
}

impl<'a> UnionGrid<'a> {
    /// Wraps the output grids the caller uploads.
    fn new(sdf: &'a mut [[f32; 4]], vel: &'a mut [[f32; 4]]) -> Self {
        let cells = sdf.len().min(vel.len());
        Self {
            sdf,
            vel,
            best: vec![f32::INFINITY; cells],
            solid: vec![false; cells],
        }
    }

    /// Folds one mesh value into the union.
    ///
    /// `signed` is that mesh's own signed distance (negative inside it),
    /// `normal` its outward surface normal and `velocity` its surface velocity.
    fn accumulate(&mut self, slot: usize, signed: f32, normal: [f32; 3], velocity: [f32; 4]) {
        if slot >= self.best.len() || !signed.is_finite() {
            return;
        }
        let distance = signed.abs();
        if distance < self.best[slot] {
            self.best[slot] = distance;
            self.sdf[slot] = [normal[0], normal[1], normal[2], signed];
            self.vel[slot] = velocity;
        }
        if signed < 0.0 {
            self.solid[slot] = true;
        }
    }

    /// Applies the union sign to every accumulated cell.
    fn finish(&mut self) {
        for slot in 0..self.best.len() {
            let distance = self.best[slot];
            if !distance.is_finite() {
                continue;
            }
            self.sdf[slot][3] = if self.solid[slot] {
                -distance
            } else {
                distance
            };
        }
    }
}

/// Regular voxel lattice description matching `GpuColliderParams`.
#[derive(Debug, Clone, Copy)]
struct GridSpec {
    origin: [f32; 3],
    dx: f32,
    inv_dx: f32,
    dims: [u32; 3],
    /// Narrow-band half width in metres.
    band: f32,
}

impl GridSpec {
    #[inline]
    fn center(&self, i: u32, j: u32, k: u32) -> [f32; 3] {
        [
            self.origin[0] + (i as f32 + 0.5) * self.dx,
            self.origin[1] + (j as f32 + 0.5) * self.dx,
            self.origin[2] + (k as f32 + 0.5) * self.dx,
        ]
    }

    #[inline]
    fn index(&self, i: u32, j: u32, k: u32) -> usize {
        let nx = self.dims[0] as usize;
        let ny = self.dims[1] as usize;
        i as usize + j as usize * nx + k as usize * nx * ny
    }

    /// Clamped inclusive cell range covered by `[lo, hi]` along `axis`.
    fn span(&self, lo: f32, hi: f32, axis: usize) -> Option<(u32, u32)> {
        let n = self.dims[axis];
        if n == 0 {
            return None;
        }
        let origin = self.origin[axis];
        let start = ((lo - origin) * self.inv_dx).floor();
        let end = ((hi - origin) * self.inv_dx).ceil();
        if !start.is_finite() || !end.is_finite() {
            return None;
        }
        let last = n as f32 - 1.0;
        if end < 0.0 || start > last {
            return None;
        }
        let first_cell = start.max(0.0) as u32;
        let last_cell = end.min(last).max(0.0) as u32;
        if first_cell > last_cell {
            None
        } else {
            Some((first_cell, last_cell))
        }
    }

    /// Triangle-driven narrow-band rasterization into `band`: each triangle
    /// visits only the cells of its own AABB expanded by the band width.
    fn rasterize_mesh(
        &self,
        accel: &MeshAccel,
        motion: &RigidMotion,
        adhesion: f32,
        band: &mut MeshBand,
    ) {
        for (t, tri) in accel.indices.iter().enumerate() {
            let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if ia >= accel.positions.len()
                || ib >= accel.positions.len()
                || ic >= accel.positions.len()
            {
                continue;
            }
            let a = accel.positions[ia];
            let b = accel.positions[ib];
            let c = accel.positions[ic];

            let lo = [
                a[0].min(b[0]).min(c[0]) - self.band,
                a[1].min(b[1]).min(c[1]) - self.band,
                a[2].min(b[2]).min(c[2]) - self.band,
            ];
            let hi = [
                a[0].max(b[0]).max(c[0]) + self.band,
                a[1].max(b[1]).max(c[1]) + self.band,
                a[2].max(b[2]).max(c[2]) + self.band,
            ];

            let Some((i0, i1)) = self.span(lo[0], hi[0], 0) else {
                continue;
            };
            let Some((j0, j1)) = self.span(lo[1], hi[1], 1) else {
                continue;
            };
            let Some((k0, k1)) = self.span(lo[2], hi[2], 2) else {
                continue;
            };

            for k in k0..=k1 {
                for j in j0..=j1 {
                    for i in i0..=i1 {
                        let p = self.center(i, j, k);
                        let (q, feature) = closest_point_on_triangle(p, a, b, c);
                        let rel = sub(p, q);
                        let dist = len(rel);
                        if dist > self.band {
                            continue;
                        }
                        let pseudo = accel.feature_normal(t, feature);
                        let signed = if dot(rel, pseudo) >= 0.0 { dist } else { -dist };
                        let slot = self.index(i, j, k);
                        if slot >= band.slot_of.len() {
                            continue;
                        }
                        let n = normalize_or(pseudo, accel.face_normals[t]);
                        let v = motion.velocity(p);
                        let value = [n[0], n[1], n[2], signed];
                        let velocity = [v[0], v[1], v[2], adhesion];
                        let position = band.slot_of[slot];
                        if position == u32::MAX {
                            let Ok(position) = u32::try_from(band.cells.len()) else {
                                continue;
                            };
                            let Ok(cell) = u32::try_from(slot) else {
                                continue;
                            };
                            band.slot_of[slot] = position;
                            band.cells.push(cell);
                            band.sdf.push(value);
                            band.vel.push(velocity);
                        } else if let Some(entry) = band.sdf.get_mut(position as usize)
                            && signed.abs() < entry[3].abs()
                        {
                            // Strictly closer surfaces win inside one mesh; equal
                            // distances keep the first triangle.
                            *entry = value;
                            if let Some(entry) = band.vel.get_mut(position as usize) {
                                *entry = velocity;
                            }
                        }
                    }
                }
            }
        }
    }

    /// Solid interior of one mesh, folded into the union.
    ///
    /// The triangle narrow band only tags cells within `band` metres of a
    /// surface. The interior of a mesh that is much thicker than the band stays
    /// at [`SDF_FAR`] and the shader reads it as empty space, so fluid drains
    /// into solid bodies. A 3D BFS from every free domain-boundary cell walks
    /// only cells the shader considers empty (positive band side and untouched
    /// cells) and therefore reaches exactly the connected exterior. Every cell
    /// it cannot reach is enclosed by **this** mesh, so it is folded into the
    /// union as solid (`-SDF_FAR`, normal `+Z`) with the mesh's rigid velocity.
    ///
    /// The flood is per mesh on purpose: sharing one grid let a positive band of
    /// mesh A survive inside the solid of mesh B, which the solver then read as
    /// empty space inside a body. Because the union keeps the closest band
    /// value and ORs the "inside" flag, an enclosed cell is negative even when
    /// another mesh's band is nearer, i.e. `min(sdf_a, sdf_b)`.
    ///
    /// An open or leaky mesh floods completely, so nothing is added and the
    /// band-only behaviour is preserved.
    fn accumulate_solid_interior(
        &self,
        band: &MeshBand,
        motion: &RigidMotion,
        adhesion: f32,
        state: &mut [u8],
        union: &mut UnionGrid<'_>,
    ) {
        /// Cell is a solid part of the band (its own sign is negative).
        const BLOCKED: u8 = 1;
        /// Cell was reached from the domain boundary: it is empty space.
        const EXTERIOR: u8 = 2;

        let nx = self.dims[0] as usize;
        let ny = self.dims[1] as usize;
        let nz = self.dims[2] as usize;
        let Some(cells) = nx.checked_mul(ny).and_then(|v| v.checked_mul(nz)) else {
            return;
        };
        if cells == 0 || state.len() < cells {
            return;
        }
        // A band with no solid side cannot enclose anything (a single triangle
        // or an open shell floods completely), so skip the full-grid walk.
        if !band.sdf.iter().any(|value| value[3] <= 0.0) {
            return;
        }
        // 1) The narrow band's own solid side blocks the flood.
        state[..cells].fill(0);
        for (position, &cell) in band.cells.iter().enumerate() {
            let Some(signed) = band.sdf.get(position).map(|value| value[3]) else {
                continue;
            };
            if signed <= 0.0
                && let Some(entry) = state.get_mut(cell as usize)
            {
                *entry = BLOCKED;
            }
        }

        // 2) Exterior flood: seed from every free cell on the domain boundary.
        let stride_y = nx;
        let stride_z = nx * ny;
        let mut stack: Vec<usize> = Vec::new();
        for (slot, value) in state[..cells].iter_mut().enumerate() {
            let x = slot % nx;
            let y = (slot / nx) % ny;
            let z = slot / stride_z;
            let on_boundary =
                x == 0 || y == 0 || z == 0 || x + 1 == nx || y + 1 == ny || z + 1 == nz;
            if !on_boundary || *value != 0 {
                continue;
            }
            *value = EXTERIOR;
            stack.push(slot);
        }
        while let Some(slot) = stack.pop() {
            let x = slot % nx;
            let y = (slot / nx) % ny;
            let z = slot / stride_z;
            for (dx, dy, dz) in [
                (-1i64, 0i64, 0i64),
                (1, 0, 0),
                (0, -1, 0),
                (0, 1, 0),
                (0, 0, -1),
                (0, 0, 1),
            ] {
                let xi = x as i64 + dx;
                let yi = y as i64 + dy;
                let zi = z as i64 + dz;
                if xi < 0
                    || yi < 0
                    || zi < 0
                    || xi >= nx as i64
                    || yi >= ny as i64
                    || zi >= nz as i64
                {
                    continue;
                }
                let next = xi as usize + yi as usize * stride_y + zi as usize * stride_z;
                if state[next] != 0 {
                    continue;
                }
                state[next] = EXTERIOR;
                stack.push(next);
            }
        }

        // 3) Everything the flood never reached is enclosed by this mesh.
        for (slot, &value) in state[..cells].iter().enumerate() {
            if value != 0 {
                // `EXTERIOR` is empty space; `BLOCKED` already contributed
                // through its own band value.
                continue;
            }
            let x = u32::try_from(slot % nx).unwrap_or(0);
            let y = u32::try_from((slot / nx) % ny).unwrap_or(0);
            let z = u32::try_from(slot / stride_z).unwrap_or(0);
            let velocity = motion.velocity(self.center(x, y, z));
            union.accumulate(
                slot,
                -SDF_FAR,
                [0.0, 0.0, 1.0],
                [velocity[0], velocity[1], velocity[2], adhesion],
            );
        }
    }
}

/// Builds the CPU narrow-band signed-distance field of every enabled
/// [`ColliderShape::TriangleMesh`] collider in `colliders`.
///
/// Returns `(sdf, velocity, any_mesh)`:
///
/// * `sdf` — `nx * ny * nz` RGBA cells `(normal.xyz, signed_distance)`, with
///   `SDF_FAR` outside the narrow band (exactly the `grid_obs_sdf` layout of
///   `collider_sdf.wgsl`). Cells enclosed by a closed mesh that is much
///   thicker than the band are solid: the per-mesh exterior flood fill of
///   `GridSpec::accumulate_solid_interior` folds them in as `-SDF_FAR`, so the
///   interior of a hollow-looking band never reads as empty space.
///
///   Every mesh is voxelized and flooded **independently** and the results are
///   combined as a signed union (`min(sdf_a, sdf_b)`): the closest band detail
///   is kept, and a cell inside any mesh stays negative. Overlapping closed
///   meshes therefore never leave a positive (empty) pocket inside the union.
///   The union is monotone in the number of meshes: it is the solid of
///   `mesh_a ∪ mesh_b`, not "closest surface wins" with mixed signs.
/// * `velocity` — parallel RGBA cells `(surface_velocity.xyz, adhesion)`, where
///   `.w` is the collider's [`Collider::adhesion_override`] (`0.0` = use the
///   domain default) and the velocity is the rigid-body value
///   `v_lin + omega x (p - centroid)` (`grid_obs_vel` layout).
/// * `any_mesh` — true when at least one enabled, valid triangle-mesh collider
///   contributed to the band. Analytic colliders and malformed meshes are
///   skipped (a mesh that fails [`TriangleMeshData::validate`] never reaches
///   the GPU, so it cannot silently poison the SDF).
///
/// The band is `(adhesion.band_voxels + 1.5) * dx` wide (clamped to
/// `[2, 32]` voxels) and is expanded around each triangle's AABB, so the cost is
/// proportional to the surface area rather than the grid volume.
/// Packs per-collider sticky flag, adhesion override and friction override into
/// the exact non-NaN bitcast `f32` ABI used by `collider_sdf.wgsl`,
/// `liquid_grid_update.wgsl` and `liquid_g2p.wgsl`.
pub fn pack_wall_material_cpu(
    sticky: bool,
    adhesion_override: Option<f32>,
    friction_override: Option<f32>,
) -> f32 {
    let mut bits: u32 = 1u32; // bit 0: valid collider
    if sticky {
        bits |= 2u32;
    }
    if let Some(adh) = adhesion_override
        && adh.is_finite()
        && adh >= 0.0
    {
        bits |= 4u32;
        let q = (adh * 20.0).round().clamp(0.0, 8191.0) as u32;
        bits |= (q & 8191u32) << 4;
    }
    if let Some(fric) = friction_override
        && fric.is_finite()
        && fric >= 0.0
    {
        bits |= 8u32;
        let q = (fric * 100.0).round().clamp(0.0, 8191.0) as u32;
        bits |= (q & 8191u32) << 17;
    }
    f32::from_bits(bits)
}

/// Decodes a wall-material lane packed by [`pack_wall_material_cpu`] or
/// `collider_sdf.wgsl` into `(sticky, adhesion_override, friction_override)`.
pub fn unpack_wall_material_cpu(packed: f32) -> (bool, Option<f32>, Option<f32>) {
    let bits = packed.to_bits();
    let sticky = (bits & 2u32) != 0;
    let adh = if (bits & 4u32) != 0 {
        Some(((bits >> 4) & 8191u32) as f32 * 0.05)
    } else {
        None
    };
    let fric = if (bits & 8u32) != 0 {
        Some(((bits >> 17) & 8191u32) as f32 * 0.01)
    } else {
        None
    };
    (sticky, adh, fric)
}

pub fn voxelize_triangle_meshes_cpu(
    domain: &DomainConfig,
    colliders: &[Collider],
) -> (Vec<[f32; 4]>, Vec<[f32; 4]>, bool) {
    let dims = domain.resolution;
    let Some(cell_count) = (dims[0] as u64)
        .checked_mul(dims[1] as u64)
        .and_then(|v| v.checked_mul(dims[2] as u64))
    else {
        return (Vec::new(), Vec::new(), false);
    };
    if cell_count == 0 || cell_count > usize::MAX as u64 {
        return (Vec::new(), Vec::new(), false);
    }
    let dx = domain.voxel_size();
    if !dx.is_finite() || dx <= 0.0 {
        return (Vec::new(), Vec::new(), false);
    }

    let cells = cell_count as usize;
    let mut sdf = vec![[0.0f32, 0.0, 1.0, SDF_FAR]; cells];
    let mut vel = vec![[0.0f32; 4]; cells];

    let raw_band = domain.liquid.adhesion.band_voxels + 1.5;
    let band_cells = if raw_band.is_finite() {
        raw_band.clamp(2.0, 32.0)
    } else {
        3.0
    };
    let grid = GridSpec {
        origin: domain.domain_min,
        dx,
        inv_dx: 1.0 / dx,
        dims,
        band: band_cells * dx,
    };

    let mut any_mesh = false;
    // One sparse band and one flood state, reused for every mesh: both are
    // proportional to the surface area, not to `meshes * cells`.
    let mut band = MeshBand::new(cells);
    let mut state = vec![0u8; cells];
    let mut union = UnionGrid::new(&mut sdf, &mut vel);
    for collider in colliders {
        if !collider.enabled {
            continue;
        }
        let ColliderShape::TriangleMesh(mesh) = &collider.shape else {
            continue;
        };
        if !collider.keyframes.is_empty() || mesh.validate().is_err() {
            continue;
        }
        let accel = MeshAccel::build(mesh);
        if accel.indices.is_empty() {
            continue;
        }
        any_mesh = true;
        let motion = RigidMotion {
            lin: collider.linear_velocity,
            ang: collider.angular_velocity,
            pivot: accel.centroid,
        };
        let wall_mat = pack_wall_material_cpu(
            collider.sticky,
            collider.adhesion_override,
            collider.friction_override,
        );

        // 1) This mesh's own narrow band.
        band.reset();
        grid.rasterize_mesh(&accel, &motion, wall_mat, &mut band);
        for position in 0..band.cells.len() {
            let cell = band.cells[position] as usize;
            let value = band.sdf[position];
            union.accumulate(
                cell,
                value[3],
                [value[0], value[1], value[2]],
                band.vel[position],
            );
        }

        // 2) Its own enclosed interior, so overlapping closed meshes union to
        //    one solid instead of leaving positive pockets.
        grid.accumulate_solid_interior(&band, &motion, wall_mat, &mut state, &mut union);
    }
    union.finish();
    drop(union);

    (sdf, vel, any_mesh)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    fn near(actual: f32, expected: f32, eps: f32) {
        assert!(
            (actual - expected).abs() <= eps,
            "expected {expected}, got {actual} (eps {eps})"
        );
    }

    fn near3(actual: [f32; 3], expected: [f32; 3], eps: f32) {
        for axis in 0..3 {
            near(actual[axis], expected[axis], eps);
        }
    }

    /// Outward-oriented (CCW) cube with half extent `h`, centred at the origin.
    fn cube_mesh(h: f32) -> TriangleMeshData {
        let vertices = vec![
            [-h, -h, -h],
            [h, -h, -h],
            [h, h, -h],
            [-h, h, -h],
            [-h, -h, h],
            [h, -h, h],
            [h, h, h],
            [-h, h, h],
        ];
        let triangles = vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 7, 6],
            [3, 6, 2],
            [0, 4, 7],
            [0, 7, 3],
            [1, 6, 5],
            [1, 2, 6],
        ];
        TriangleMeshData {
            vertices,
            triangles,
        }
    }

    fn base_collider(shape: ColliderShape) -> Collider {
        Collider {
            id: "collider".to_string(),
            shape,
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            keyframes: Vec::new(),
            pivot: None,
            sticky: false,
            friction_override: None,
            adhesion_override: None,
            enabled: true,
        }
    }

    fn test_domain(resolution: u32) -> DomainConfig {
        DomainConfig {
            resolution: [resolution, resolution, resolution],
            domain_min: [-1.0, -1.0, -1.0],
            domain_max: [1.0, 1.0, 1.0],
            ..DomainConfig::default()
        }
    }

    // -- analytic primitives ------------------------------------------------

    #[test]
    fn plane_sdf_matches_half_space() {
        let shape = ColliderShape::Plane {
            normal: [0.0, 2.0, 0.0],
            offset: 0.25,
        };
        let (n, d) = shape.evaluate_sdf([0.0, 2.25, 0.0]);
        near3(n, [0.0, 1.0, 0.0], 1e-6);
        near(d, 2.0, 1e-6);

        let (n, d) = shape.evaluate_sdf([3.0, -1.0, 4.0]);
        near3(n, [0.0, 1.0, 0.0], 1e-6);
        near(d, -1.25, 1e-6);
    }

    #[test]
    fn box_sdf_face_edge_corner_and_inside() {
        let shape = ColliderShape::Box {
            center: [0.0; 3],
            half_extents: [1.0, 1.0, 1.0],
        };

        let (n, d) = shape.evaluate_sdf([2.0, 0.0, 0.0]);
        near3(n, [1.0, 0.0, 0.0], 1e-6);
        near(d, 1.0, 1e-6);

        let (n, d) = shape.evaluate_sdf([0.0, 0.0, -3.0]);
        near3(n, [0.0, 0.0, -1.0], 1e-6);
        near(d, 2.0, 1e-6);

        let (n, d) = shape.evaluate_sdf([2.0, 2.0, 2.0]);
        let inv = 1.0 / 3.0f32.sqrt();
        near3(n, [inv, inv, inv], 1e-6);
        near(d, 3.0f32.sqrt(), 1e-6);

        let (n, d) = shape.evaluate_sdf([0.5, 0.0, 0.0]);
        near3(n, [1.0, 0.0, 0.0], 1e-6);
        near(d, -0.5, 1e-6);

        let (n, d) = shape.evaluate_sdf([0.0, 0.0, 0.0]);
        assert!(d < 0.0);
        near(len(n), 1.0, 1e-6);
    }

    #[test]
    fn sphere_sdf_inside_outside() {
        let shape = ColliderShape::Sphere {
            center: [0.0, 0.0, 0.0],
            radius: 2.0,
        };

        let (n, d) = shape.evaluate_sdf([0.0, 0.0, 3.0]);
        near3(n, [0.0, 0.0, 1.0], 1e-6);
        near(d, 1.0, 1e-6);

        let (n, d) = shape.evaluate_sdf([0.0, 0.0, 0.0]);
        near3(n, [0.0, 1.0, 0.0], 1e-6);
        near(d, -2.0, 1e-6);

        let (n, d) = shape.evaluate_sdf([1.0, 1.0, 1.0]);
        let inv = 1.0 / 3.0f32.sqrt();
        near3(n, [inv, inv, inv], 1e-6);
        near(d, 3.0f32.sqrt() - 2.0, 1e-6);
    }

    #[test]
    fn capsule_sdf_body_and_caps() {
        let shape = ColliderShape::Capsule {
            a: [0.0, 0.0, -1.0],
            b: [0.0, 0.0, 1.0],
            radius: 0.5,
        };

        let (n, d) = shape.evaluate_sdf([2.0, 0.0, 0.0]);
        near3(n, [1.0, 0.0, 0.0], 1e-6);
        near(d, 1.5, 1e-6);

        // On the capsule axis the radial direction is undefined: the shared
        // fallback normal (+Y, as in `safe_normalize` in the shader) is used.
        let (n, d) = shape.evaluate_sdf([0.0, 0.0, 0.0]);
        near3(n, [0.0, 1.0, 0.0], 1e-6);
        near(d, -0.5, 1e-6);

        let (n, d) = shape.evaluate_sdf([0.0, 0.0, 3.0]);
        near3(n, [0.0, 0.0, 1.0], 1e-6);
        near(d, 1.5, 1e-6);

        let (n, d) = shape.evaluate_sdf([0.0, 0.0, 1.0]);
        near(d, -0.5, 1e-6);
        assert!((len(n) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn capsule_with_zero_length_segment_is_a_sphere() {
        let capsule = ColliderShape::Capsule {
            a: [0.0, 0.0, 0.0],
            b: [0.0, 0.0, 0.0],
            radius: 1.0,
        };
        let sphere = ColliderShape::Sphere {
            center: [0.0, 0.0, 0.0],
            radius: 1.0,
        };
        let p = [0.0, 2.0, 0.0];
        let (cn, cd) = capsule.evaluate_sdf(p);
        let (sn, sd) = sphere.evaluate_sdf(p);
        near3(cn, sn, 1e-6);
        near(cd, sd, 1e-6);
    }

    #[test]
    fn cylinder_sdf_side_cap_rim_and_inside() {
        let shape = ColliderShape::Cylinder {
            center: [0.0, 0.0, 0.0],
            radius: 1.0,
            half_height: 1.0,
        };

        let (n, d) = shape.evaluate_sdf([2.0, 0.0, 0.0]);
        near3(n, [1.0, 0.0, 0.0], 1e-6);
        near(d, 1.0, 1e-6);

        let (n, d) = shape.evaluate_sdf([0.0, 0.0, 3.0]);
        near3(n, [0.0, 0.0, 1.0], 1e-6);
        near(d, 2.0, 1e-6);

        let (n, d) = shape.evaluate_sdf([2.0, 0.0, 2.0]);
        let inv = 1.0 / 2.0f32.sqrt();
        near3(n, [inv, 0.0, inv], 1e-6);
        near(d, 2.0f32.sqrt(), 1e-6);

        let (n, d) = shape.evaluate_sdf([0.0, 0.0, 0.5]);
        near3(n, [0.0, 0.0, 1.0], 1e-6);
        near(d, -0.5, 1e-6);
    }

    // -- mesh validation -----------------------------------------------------

    #[test]
    fn mesh_validate_accepts_well_formed_cube() {
        let mesh = cube_mesh(0.5);
        mesh.validate().expect("cube mesh must be valid");
    }

    #[test]
    fn mesh_validate_rejects_empty_lists() {
        let empty_vertices = TriangleMeshData {
            vertices: Vec::new(),
            triangles: vec![[0, 1, 2]],
        };
        assert!(empty_vertices.validate().is_err());

        let empty_triangles = TriangleMeshData {
            vertices: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            triangles: Vec::new(),
        };
        assert!(empty_triangles.validate().is_err());
    }

    #[test]
    fn mesh_validate_rejects_non_finite_vertices() {
        let mut mesh = cube_mesh(0.5);
        mesh.vertices[3] = [f32::NAN, 0.0, 0.0];
        assert!(mesh.validate().is_err());

        let mut mesh = cube_mesh(0.5);
        mesh.vertices[0] = [f32::INFINITY, 0.0, 0.0];
        assert!(mesh.validate().is_err());

        let mut mesh = cube_mesh(0.5);
        mesh.vertices[1] = [MAX_WORLD_COORD * 2.0, 0.0, 0.0];
        assert!(mesh.validate().is_err());
    }

    #[test]
    fn mesh_validate_rejects_out_of_bounds_indices() {
        let mut mesh = cube_mesh(0.5);
        mesh.triangles[0] = [0, 1, 8];
        assert!(mesh.validate().is_err());

        let mut mesh = cube_mesh(0.5);
        mesh.triangles[5][2] = u32::MAX;
        assert!(mesh.validate().is_err());
    }

    #[test]
    fn mesh_validate_rejects_all_degenerate_triangles() {
        let repeated = TriangleMeshData {
            vertices: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            triangles: vec![[0, 0, 0], [0, 1, 1], [2, 2, 2]],
        };
        assert!(repeated.validate().is_err());

        let collinear = TriangleMeshData {
            vertices: vec![[0.0; 3], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            triangles: vec![[0, 1, 2], [2, 1, 0]],
        };
        assert!(collinear.validate().is_err());
    }

    #[test]
    fn mesh_validate_accepts_mixed_degenerate() {
        let mut mesh = cube_mesh(0.5);
        mesh.triangles.push([0, 1, 1]);
        mesh.triangles.push([2, 2, 2]);
        mesh.validate()
            .expect("one degenerate triangle next to valid ones is tolerated");
    }

    // -- mesh point queries --------------------------------------------------

    #[test]
    fn mesh_sdf_inside_and_outside_cube() {
        let shape = ColliderShape::TriangleMesh(cube_mesh(0.5));

        let (n, d) = shape.evaluate_sdf([0.0, 0.0, 0.0]);
        near(d, -0.5, 1e-5);
        near(len(n), 1.0, 1e-5);
        // Deepest point is a face centre; the normal is a face normal.
        assert!(n[0].abs() > 0.5 || n[1].abs() > 0.5 || n[2].abs() > 0.5);

        let (n, d) = shape.evaluate_sdf([2.0, 0.0, 0.0]);
        near3(n, [1.0, 0.0, 0.0], 1e-5);
        near(d, 1.5, 1e-5);

        let (n, d) = shape.evaluate_sdf([0.0, 0.0, -0.75]);
        near3(n, [0.0, 0.0, -1.0], 1e-5);
        near(d, 0.25, 1e-5);

        let (n, d) = shape.evaluate_sdf([0.0, 0.0, 0.45]);
        near(d, -0.05, 1e-5);
        near3(n, [0.0, 0.0, 1.0], 1e-5);
    }

    #[test]
    fn collider_evaluate_sdf_delegates_to_shape() {
        let collider = base_collider(ColliderShape::Sphere {
            center: [0.0, 1.0, 0.0],
            radius: 0.25,
        });
        let (n, d) = collider.evaluate_sdf([0.0, 1.5, 0.0]);
        near3(n, [0.0, 1.0, 0.0], 1e-6);
        near(d, 0.25, 1e-6);
    }

    // -- collider validation -------------------------------------------------

    #[test]
    fn collider_validate_rejects_bad_fields() {
        let collider = base_collider(ColliderShape::Sphere {
            center: [0.0; 3],
            radius: 1.0,
        });
        collider.validate().expect("valid sphere collider");

        let mut empty_id = collider.clone();
        empty_id.id = "   ".to_string();
        assert!(empty_id.validate().is_err());

        let mut control_id = collider.clone();
        control_id.id = "bad\u{7}id".to_string();
        assert!(control_id.validate().is_err());

        let mut zero_radius = collider.clone();
        zero_radius.shape = ColliderShape::Sphere {
            center: [0.0; 3],
            radius: 0.0,
        };
        assert!(zero_radius.validate().is_err());

        let mut nan_velocity = collider.clone();
        nan_velocity.linear_velocity = [f32::NAN, 0.0, 0.0];
        assert!(nan_velocity.validate().is_err());

        let mut fast = collider.clone();
        fast.angular_velocity = [0.0, 0.0, MAX_COLLIDER_ANG_VEL * 2.0];
        assert!(fast.validate().is_err());

        let mut bad_friction = collider.clone();
        bad_friction.friction_override = Some(-0.1);
        assert!(bad_friction.validate().is_err());

        let mut bad_adhesion = collider;
        bad_adhesion.adhesion_override = Some(f32::INFINITY);
        assert!(bad_adhesion.validate().is_err());
    }

    #[test]
    fn collider_validate_rejects_degenerate_plane() {
        let collider = base_collider(ColliderShape::Plane {
            normal: [0.0; 3],
            offset: 0.0,
        });
        assert!(collider.validate().is_err());
    }

    // -- GPU packing ---------------------------------------------------------

    #[test]
    fn gpu_prim_packing_matches_shader_layout() {
        let mut collider = base_collider(ColliderShape::Sphere {
            center: [1.0, 2.0, 3.0],
            radius: 0.75,
        });
        collider.sticky = true;
        collider.linear_velocity = [0.0, -1.0, 0.0];
        collider.adhesion_override = Some(2.5);
        collider.friction_override = Some(0.4);

        let prim = collider.to_gpu_prim().expect("analytic prim");
        assert_eq!(prim.kind_flags, [2, 0b11, 0, 0]);
        assert_eq!(prim.p0, [1.0, 2.0, 3.0, 0.75]);
        assert_eq!(prim.vel_lin, [0.0, -1.0, 0.0, 2.5]);
        assert_eq!(prim.vel_ang_adh, [0.0, 0.0, 0.0, 0.4]);

        collider.linear_velocity = [0.0; 3];
        let static_prim = collider.to_gpu_prim().expect("analytic prim");
        assert_eq!(static_prim.kind_flags, [2, 0b01, 0, 0]);

        collider.enabled = false;
        assert!(collider.to_gpu_prim().is_none());
    }

    #[test]
    fn gpu_prim_packing_for_remaining_shapes() {
        let plane = base_collider(ColliderShape::Plane {
            normal: [0.0, 0.0, 2.0],
            offset: -0.5,
        });
        let prim = plane.to_gpu_prim().expect("plane prim");
        assert_eq!(prim.kind_flags[0], 0);
        assert_eq!(prim.p0, [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(prim.p1[3], -0.5);
        assert_eq!(prim.vel_lin[3], -1.0);

        let boxed = base_collider(ColliderShape::Box {
            center: [0.0, 1.0, 0.0],
            half_extents: [0.5, 0.25, 2.0],
        });
        let prim = boxed.to_gpu_prim().expect("box prim");
        assert_eq!(prim.kind_flags[0], 1);
        assert_eq!(prim.p0, [0.0, 1.0, 0.0, 0.0]);
        assert_eq!(prim.p1, [0.5, 0.25, 2.0, 0.0]);

        let capsule = base_collider(ColliderShape::Capsule {
            a: [0.0, 0.0, -1.0],
            b: [0.0, 0.0, 1.0],
            radius: 0.2,
        });
        let prim = capsule.to_gpu_prim().expect("capsule prim");
        assert_eq!(prim.kind_flags[0], 3);
        assert_eq!(prim.p0, [0.0, 0.0, -1.0, 0.2]);
        assert_eq!(prim.p1, [0.0, 0.0, 1.0, 0.0]);

        let cylinder = base_collider(ColliderShape::Cylinder {
            center: [3.0, 0.0, 0.0],
            radius: 0.5,
            half_height: 1.5,
        });
        let prim = cylinder.to_gpu_prim().expect("cylinder prim");
        assert_eq!(prim.kind_flags[0], 4);
        assert_eq!(prim.p0, [3.0, 0.0, 0.0, 0.5]);
        assert_eq!(prim.p1[3], 1.5);

        let mesh = base_collider(ColliderShape::TriangleMesh(cube_mesh(0.5)));
        assert!(mesh.to_gpu_prim().is_none());
    }

    // -- voxelization --------------------------------------------------------

    #[test]
    fn voxelize_no_meshes_returns_far_field() {
        let domain = test_domain(16);
        let plane = base_collider(ColliderShape::Plane {
            normal: [0.0, 0.0, 1.0],
            offset: 0.0,
        });
        let (sdf, vel, any_mesh) = voxelize_triangle_meshes_cpu(&domain, &[plane]);
        assert!(!any_mesh);
        assert_eq!(sdf.len(), 16 * 16 * 16);
        assert_eq!(vel.len(), sdf.len());
        for cell in &sdf {
            assert_eq!(cell[3], SDF_FAR);
            assert_eq!([cell[0], cell[1], cell[2]], [0.0, 0.0, 1.0]);
        }
        for cell in &vel {
            assert_eq!(*cell, [0.0; 4]);
        }
    }

    #[test]
    fn voxelize_empty_collider_slice_returns_far_grids() {
        let domain = test_domain(8);
        let (sdf, vel, any_mesh) = voxelize_triangle_meshes_cpu(&domain, &[]);
        assert!(!any_mesh);
        assert_eq!(sdf.len(), 8 * 8 * 8);
        assert_eq!(vel.len(), 8 * 8 * 8);
    }

    #[test]
    fn voxelize_builds_narrow_band_with_velocity() {
        let domain = test_domain(32);
        let dx = domain.voxel_size();
        let nx = domain.resolution[0] as usize;
        let ny = domain.resolution[1] as usize;

        let mut collider = base_collider(ColliderShape::TriangleMesh(cube_mesh(0.5)));
        collider.linear_velocity = [1.0, 0.0, 0.0];
        collider.angular_velocity = [0.0, 0.0, 1.0];
        collider.adhesion_override = Some(0.75);

        let (sdf, vel, any_mesh) = voxelize_triangle_meshes_cpu(&domain, &[collider]);
        assert!(any_mesh);
        assert_eq!(sdf.len(), nx * ny * nx);

        let index = |i: usize, j: usize, k: usize| i + j * nx + k * nx * ny;

        // Just inside the +X face.
        let (i, j, k) = (23usize, 16usize, 16usize);
        let cell = sdf[index(i, j, k)];
        assert!(
            cell[3] < 0.0,
            "cell just inside the cube must be negative, got {}",
            cell[3]
        );
        near(cell[3], -0.03125, 2.0 * dx);
        near3([cell[0], cell[1], cell[2]], [1.0, 0.0, 0.0], 1e-4);

        let p = [
            domain.domain_min[0] + (i as f32 + 0.5) * dx,
            domain.domain_min[1] + (j as f32 + 0.5) * dx,
            domain.domain_min[2] + (k as f32 + 0.5) * dx,
        ];
        let v = vel[index(i, j, k)];
        near(v[0], 1.0 - p[1], 1e-4);
        near(v[1], p[0], 1e-4);
        near(v[2], 0.0, 1e-6);
        near(unpack_wall_material_cpu(v[3]).1.unwrap_or(-1.0), 0.75, 1e-5);

        // Just outside the +X face.
        let outside = sdf[index(24, 16, 16)];
        assert!(outside[3] > 0.0);
        near3([outside[0], outside[1], outside[2]], [1.0, 0.0, 0.0], 1e-4);

        // Far away from the surface: untouched far field.
        let far = sdf[index(1, 16, 16)];
        assert_eq!(far[3], SDF_FAR);
        assert_eq!(vel[index(1, 16, 16)], [0.0; 4]);
    }

    #[test]
    fn voxelize_skips_disabled_and_malformed_meshes() {
        let domain = test_domain(16);

        let mut disabled = base_collider(ColliderShape::TriangleMesh(cube_mesh(0.5)));
        disabled.enabled = false;
        let (sdf, _, any_mesh) = voxelize_triangle_meshes_cpu(&domain, &[disabled]);
        assert!(!any_mesh);
        assert!(sdf.iter().all(|cell| cell[3] == SDF_FAR));

        let mut broken = base_collider(ColliderShape::TriangleMesh(cube_mesh(0.5)));
        broken.shape = ColliderShape::TriangleMesh(TriangleMeshData {
            vertices: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            triangles: vec![[0, 1, 9]],
        });
        let (sdf, _, any_mesh) = voxelize_triangle_meshes_cpu(&domain, &[broken]);
        assert!(!any_mesh);
        assert!(sdf.iter().all(|cell| cell[3] == SDF_FAR));
    }

    #[test]
    fn voxelize_keeps_closest_surface_from_two_meshes() {
        let domain = test_domain(32);
        let dx = domain.voxel_size();
        let nx = domain.resolution[0] as usize;
        let ny = domain.resolution[1] as usize;

        let big = base_collider(ColliderShape::TriangleMesh(cube_mesh(0.6)));
        let mut inner = base_collider(ColliderShape::TriangleMesh(cube_mesh(0.2)));
        inner.id = "inner".to_string();
        inner.adhesion_override = Some(1.0);

        let (sdf, vel, any_mesh) = voxelize_triangle_meshes_cpu(&domain, &[big, inner]);
        assert!(any_mesh);

        // A cell inside both cubes (near the origin) must take the inner surface
        // distance (0.2 - 0.03125), not the outer one.
        let index = 16 + 16 * nx + 16 * nx * ny;
        near(sdf[index][3], -(0.2 - 0.03125), 2.0 * dx);
        near(
            unpack_wall_material_cpu(vel[index][3]).1.unwrap_or(-1.0),
            1.0,
            1e-5,
        );
    }

    #[test]
    fn voxelize_overlapping_meshes_never_hollow_a_solid() {
        // A small cube sits entirely inside a big one. The small cube's outer
        // (positive) band is enclosed by the big cube's shell, so a shared
        // narrow band left those cells positive: an empty pocket in the middle
        // of a solid body that fluid could flow into.
        let domain = test_domain(32);
        let dx = domain.voxel_size();
        let nx = domain.resolution[0] as usize;
        let ny = domain.resolution[1] as usize;

        let big = base_collider(ColliderShape::TriangleMesh(cube_mesh(0.6)));
        let mut inner = base_collider(ColliderShape::TriangleMesh(cube_mesh(0.15)));
        inner.id = "inner".to_string();

        for colliders in [vec![inner.clone(), big.clone()], vec![big.clone(), inner]] {
            let (sdf, _, any_mesh) = voxelize_triangle_meshes_cpu(&domain, &colliders);
            assert!(any_mesh);
            for k in 0..nx {
                for j in 0..ny {
                    for i in 0..nx {
                        let p = [
                            domain.domain_min[0] + (i as f32 + 0.5) * dx,
                            domain.domain_min[1] + (j as f32 + 0.5) * dx,
                            domain.domain_min[2] + (k as f32 + 0.5) * dx,
                        ];
                        if p.iter().any(|axis| axis.abs() > 0.45) {
                            continue;
                        }
                        let cell = sdf[i + j * nx + k * nx * ny];
                        assert!(
                            cell[3] < 0.0,
                            "cell at {p:?} is inside the union but reads {}",
                            cell[3]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn voxelize_open_mesh_produces_band() {
        let domain = test_domain(16);
        let dx = domain.voxel_size();
        let nx = domain.resolution[0] as usize;

        // A single triangle in the z = 0 plane, oriented +Z.
        let mesh = TriangleMeshData {
            vertices: vec![[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.0, 0.5, 0.0]],
            triangles: vec![[0, 1, 2]],
        };
        let collider = base_collider(ColliderShape::TriangleMesh(mesh));
        let (sdf, _, any_mesh) = voxelize_triangle_meshes_cpu(&domain, &[collider]);
        assert!(any_mesh);

        let (i, j, k) = (8usize, 8usize, 8usize);
        let index = i + j * nx + k * nx * nx;
        // Cell centre sits at +0.03125 above the plane.
        near(sdf[index][3], 0.03125, dx);
        assert!(sdf[index][3] > 0.0);
        near3(
            [sdf[index][0], sdf[index][1], sdf[index][2]],
            [0.0, 0.0, 1.0],
            1e-4,
        );
    }

    #[test]
    fn voxelize_thick_closed_mesh_is_solid_inside() {
        // A closed cube whose interior is much thicker than the narrow band
        // (3 voxels = 0.1875 m at 32^3, while the untouched core around the
        // centre is ~9 voxels across). Without the exterior flood fill the
        // centre would stay `SDF_FAR`, i.e. read as empty space, and fluid
        // would drain into the solid body.
        let domain = test_domain(32);
        let dx = domain.voxel_size();
        let nx = domain.resolution[0] as usize;
        let ny = domain.resolution[1] as usize;

        let mut collider = base_collider(ColliderShape::TriangleMesh(cube_mesh(0.5)));
        collider.linear_velocity = [0.5, 0.0, 0.0];
        collider.angular_velocity = [0.0, 0.0, 1.0];
        collider.adhesion_override = Some(0.25);

        let (sdf, vel, any_mesh) = voxelize_triangle_meshes_cpu(&domain, &[collider]);
        assert!(any_mesh);

        let index = |i: usize, j: usize, k: usize| i + j * nx + k * nx * ny;

        // The centre is 0.47 m from the nearest face, far outside the band: it
        // must be solid, NOT hollow.
        let centre = index(16, 16, 16);
        assert!(
            sdf[centre][3] < 0.0,
            "cube centre must be solid, got {}",
            sdf[centre][3]
        );
        near3(
            [sdf[centre][0], sdf[centre][1], sdf[centre][2]],
            [0.0, 0.0, 1.0],
            1e-6,
        );

        // Solid cells move with the enclosing rigid body and keep its adhesion
        // (v = v_lin + omega x (p - centroid), centroid = origin).
        let p = [
            domain.domain_min[0] + (16.0 + 0.5) * dx,
            domain.domain_min[1] + (16.0 + 0.5) * dx,
            domain.domain_min[2] + (16.0 + 0.5) * dx,
        ];
        let v = vel[centre];
        near(v[0], 0.5 - p[1], 1e-4);
        near(v[1], p[0], 1e-4);
        near(v[2], 0.0, 1e-6);
        near(unpack_wall_material_cpu(v[3]).1.unwrap_or(-1.0), 0.25, 1e-5);

        // The flood fill never leaks: cells outside the cube stay empty.
        let outside = index(2, 16, 16);
        assert_eq!(sdf[outside][3], SDF_FAR);
        assert_eq!(vel[outside], [0.0; 4]);
    }

    // -- world -> local rigid transform --------------------------------------

    fn sample_transform_cases() -> Vec<([f32; 3], DomainTransform)> {
        let transforms = [
            DomainTransform::from_euler_xyz([0.4, -0.3, 0.2], [0.0, 0.0, 0.0]).unwrap(),
            DomainTransform::from_euler_xyz([-0.5, 0.25, 1.0], [0.0, 0.0, PI / 6.0]).unwrap(),
            DomainTransform::from_euler_xyz([0.1, -0.2, 0.3], [PI / 4.0, 0.0, 0.0]).unwrap(),
            DomainTransform::from_euler_xyz([1.0, 0.5, -0.75], [0.3, -0.4, 0.7]).unwrap(),
        ];
        let probes = vec![
            [0.2, 0.1, -0.3],
            [0.8, -0.4, 1.1],
            [-0.6, 0.5, 0.2],
            [0.0, 0.0, 0.0],
            [1.3, 1.2, -0.8],
        ];
        let mut out = Vec::new();
        for xf in transforms {
            for p in &probes {
                out.push((*p, xf));
            }
        }
        out
    }

    #[test]
    fn transformed_sphere_and_plane_match_world_sdf() {
        for (p, xf) in sample_transform_cases() {
            let sphere = base_collider(ColliderShape::Sphere {
                center: [0.3, -0.2, 0.4],
                radius: 0.55,
            });
            let local_sphere = sphere.transformed_to_local(&xf);
            local_sphere.validate().unwrap();
            let (nw, dw) = sphere.evaluate_sdf(p);
            let pl = xf.point_world_to_local(p);
            let (nl, dl) = local_sphere.evaluate_sdf(pl);
            near(dl, dw, 1.0e-4);
            let n_world_back = xf.dir_local_to_world(nl);
            near3(n_world_back, nw, 1.0e-4);

            let plane = base_collider(ColliderShape::Plane {
                normal: [0.3, 0.8, -0.5],
                offset: 0.4,
            });
            let local_plane = plane.transformed_to_local(&xf);
            local_plane.validate().unwrap();
            let (nw, dw) = plane.evaluate_sdf(p);
            let (nl, dl) = local_plane.evaluate_sdf(pl);
            near(dl, dw, 1.0e-4);
            near3(xf.dir_local_to_world(nl), nw, 1.0e-4);

            let cylinder = base_collider(ColliderShape::Cylinder {
                center: [0.15, -0.1, 0.2],
                radius: 0.3,
                half_height: 0.45,
            });
            let local_cylinder = cylinder.transformed_to_local(&xf);
            local_cylinder.validate().unwrap();
            let (nw, dw) = cylinder.evaluate_sdf(p);
            let (nl, dl) = local_cylinder.evaluate_sdf(pl);
            near(dl, dw, 1.0e-4);
            near3(xf.dir_local_to_world(nl), nw, 1.0e-4);
        }
    }

    #[test]
    fn transformed_box_thirty_and_forty_five_degree_tilts_match_world_sdf() {
        for angle in [PI / 6.0, PI / 4.0] {
            let xf = DomainTransform::from_euler_xyz([0.25, -0.5, 0.75], [angle, 0.2, 0.0])
                .unwrap();
            let boxed = base_collider(ColliderShape::Box {
                center: [0.1, 0.2, 0.3],
                half_extents: [0.4, 0.25, 0.3],
            });
            let local = boxed.transformed_to_local(&xf);
            local.validate().unwrap();
            assert!(matches!(&local.shape, ColliderShape::Box { .. }));
            for p_world in [
                [0.0, 0.0, 0.0],
                [0.45, 0.1, 0.2],
                [0.6, 0.5, 0.8],
                [-0.4, 0.2, 0.1],
                [0.1, 0.2, 0.3],
            ] {
                let (_, d_world) = boxed.evaluate_sdf(p_world);
                let p_local = xf.point_world_to_local(p_world);
                let (_, d_local) = local.evaluate_sdf(p_local);
                near(d_local, d_world, 1.0e-4);
                near(local.evaluate_sdf_at(p_local, 0.0), d_world, 1.0e-4);
            }
            // A point strictly inside the rotated world box must stay inside.
            let inside_world = boxed.pose(0.0, 1.0).world(Vec3::new(0.1, 0.2, 0.3));
            let inside_local = xf.point_world_to_local(inside_world.to_array());
            assert!(local.evaluate_sdf(inside_local).1 < 0.0);
        }
    }

    #[test]
    fn transformed_triangle_mesh_preserves_sdf_and_winding() {
        let mesh = cube_mesh(0.4);
        let collider = base_collider(ColliderShape::TriangleMesh(mesh));
        for (p, xf) in sample_transform_cases() {
            let local = collider.transformed_to_local(&xf);
            local.validate().unwrap();
            let (nw, dw) = collider.evaluate_sdf(p);
            let pl = xf.point_world_to_local(p);
            let (nl, dl) = local.evaluate_sdf(pl);
            near(dl, dw, 1.0e-4);
            // At the exact cube centre all six faces are equidistant, so the closest-face normal is a tie.
            if p != [0.0, 0.0, 0.0] {
                near3(xf.dir_local_to_world(nl), nw, 1.0e-4);
            }
        }
    }

    #[test]
    fn transformed_keyframed_collider_matches_world_at_motion_times() {
        let xf = DomainTransform::from_euler_xyz([0.7, -0.2, 0.4], [PI / 6.0, -PI / 7.0, 0.3])
            .unwrap();
        let mut boxed = base_collider(ColliderShape::Box {
            center: [0.2, 0.0, 0.1],
            half_extents: [0.35, 0.2, 0.25],
        });
        boxed.keyframes = vec![
            ColliderKeyframe {
                frame: 0,
                translation: [0.0, 0.0, 0.0],
                rotation: Quat::IDENTITY.to_array(),
            },
            ColliderKeyframe {
                frame: 12,
                translation: [0.6, -0.3, 0.4],
                rotation: (Quat::from_rotation_z(PI / 3.0)
                    * Quat::from_rotation_y(PI / 5.0))
                .to_array(),
            },
        ];
        boxed.validate().unwrap();
        let local = boxed.transformed_to_local(&xf);
        local.validate().unwrap();
        for frame in [0.0_f64, 3.5, 6.0, 12.0] {
            for p_world in [
                [0.1, 0.2, 0.3],
                [0.9, -0.4, 0.8],
                [-0.3, 0.1, -0.2],
            ] {
                let (_, d_world) = boxed.evaluate_sdf_with_pose(p_world, frame, 1.0);
                let p_local = xf.point_world_to_local(p_world);
                let (_, d_local) = local.evaluate_sdf_with_pose(p_local, frame, 1.0);
                near(d_local, d_world, 1.0e-4);
                near(
                    local.evaluate_sdf_at(p_local, frame as f32),
                    d_world,
                    1.0e-4,
                );
            }
        }

        let mesh = base_collider(ColliderShape::TriangleMesh(cube_mesh(0.3)));
        let mut keyed_mesh = mesh;
        keyed_mesh.keyframes = vec![
            ColliderKeyframe {
                frame: 0,
                translation: [0.0, 0.0, 0.0],
                rotation: Quat::IDENTITY.to_array(),
            },
            ColliderKeyframe {
                frame: 8,
                translation: [0.4, 0.2, -0.1],
                rotation: Quat::from_rotation_x(PI / 4.0).to_array(),
            },
        ];
        let local_mesh = keyed_mesh.transformed_to_local(&xf);
        local_mesh.validate().unwrap();
        for frame in [0.0_f64, 4.0, 8.0] {
            let p_world = [0.3, -0.2, 0.5];
            let (_, d_world) = keyed_mesh.evaluate_sdf_with_pose(p_world, frame, 1.0);
            let p_local = xf.point_world_to_local(p_world);
            let (_, d_local) = local_mesh.evaluate_sdf_with_pose(p_local, frame, 1.0);
            near(d_local, d_world, 1.0e-4);
        }
    }
}
