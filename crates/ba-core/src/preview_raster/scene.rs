//! Contiguous, cached, instanceable preview geometry.
use crate::bmesh::{Face, Mesh};
use anyhow::{Result, bail, ensure};
use glam::{DVec3, Mat4, Vec3};
use rayon::prelude::*;
use std::collections::HashSet;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

/// Content-addressed (or unique monotonic) identity for a [`PreparedMesh`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MeshKey(pub [u8; 32]);

impl MeshKey {
    /// Allocate a process-unique key for an ephemeral `bmesh::Mesh` without
    /// hashing its vertex/index buffers.
    pub(crate) fn fresh_bmesh() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let mut bytes = [0u8; 32];
        bytes[..16].copy_from_slice(b"BAKU_PMESH_BMESH");
        bytes[16..24].copy_from_slice(&id.to_le_bytes());
        Self(bytes)
    }
}

/// Authored polygon edge opposite vertex 0 (edge `1 -> 2`).
pub const TRI_WIRE_0: u8 = 1 << 0;
/// Authored polygon edge opposite vertex 1 (edge `2 -> 0`).
pub const TRI_WIRE_1: u8 = 1 << 1;
/// Authored polygon edge opposite vertex 2 (edge `0 -> 1`).
pub const TRI_WIRE_2: u8 = 1 << 2;
/// Authored face smooth-shading flag.
pub const TRI_SMOOTH: u8 = 1 << 3;

pub(super) const TRI_WIRE_ALL: u8 = TRI_WIRE_0 | TRI_WIRE_1 | TRI_WIRE_2;

/// Fixed-point scale for deterministic parallel normal accumulation.
/// 30 fractional bits exceed `f32`'s 24-bit significand while allowing
/// billions of incident faces per vertex without overflowing `i64`.
const NORMAL_FP_SCALE: f64 = (1u64 << 30) as f64;
const PAR_VERT_THRESHOLD: usize = 16_384;
const PAR_FACE_THRESHOLD: usize = 4_096;
const PAR_NORMAL_THRESHOLD: usize = 8_192;

/// Validated, triangulated, contiguous mesh ready for CPU or GPU preview
/// rasterization. Normals are computed lazily and cached once.
#[derive(Debug)]
pub struct PreparedMesh {
    pub key: MeshKey,
    pub positions: Vec<[f32; 3]>,
    pub indices: Vec<[u32; 3]>,
    pub tri_flags: Vec<u8>,
    pub has_smooth: bool,
    pub has_flat: bool,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    smooth_normals: OnceLock<Vec<[f32; 3]>>,
    face_normals: OnceLock<Vec<[f32; 3]>>,
}

/// One placed instance of a [`PreparedMesh`] in world space.
#[derive(Clone)]
pub struct Instance {
    pub mesh: Arc<PreparedMesh>,
    /// Local-to-world transform.
    pub transform: Mat4,
    /// `true` when `det(transform.3x3) < 0`.
    pub flipped: bool,
}

/// A bulk cloud of instances of one [`PreparedMesh`] prototype.
#[derive(Clone, Debug)]
pub struct InstanceCloud {
    pub key: MeshKey,
    pub mesh: Arc<PreparedMesh>,
    /// Local-to-world transform of the owning cloud entity.
    pub parent: Mat4,
    /// Local-space row-major 3x4 affine matrices, one per instance.
    pub transforms: Arc<[[f32; 12]]>,
    /// Optional linear RGBA per instance.
    pub colors: Option<Arc<[[f32; 4]]>>,
}

/// A native point cloud rendered as analytic ray-sphere splats.
#[derive(Clone, Debug)]
pub struct PointCloud {
    pub key: MeshKey,
    pub parent: Mat4,
    /// Local-space `[x, y, z, radius]` per point. Points with `radius <= 0.0` are skipped.
    pub points: Arc<[[f32; 4]]>,
    /// Optional linear RGBA per point; `None` uses `Settings::clay`.
    pub colors: Option<Arc<[[f32; 4]]>>,
}

/// A set of instanced [`PreparedMesh`] objects ready to render.
#[derive(Clone, Default)]
pub struct PreparedScene {
    pub instances: Vec<Instance>,
    pub instance_clouds: Vec<InstanceCloud>,
    pub point_clouds: Vec<PointCloud>,
}

impl PreparedScene {
    pub fn from_mesh(mesh: Arc<PreparedMesh>) -> Self {
        Self {
            instances: vec![Instance {
                mesh,
                transform: Mat4::IDENTITY,
                flipped: false,
            }],
            instance_clouds: Vec::new(),
            point_clouds: Vec::new(),
        }
    }

    pub fn point_count(&self) -> usize {
        self.point_clouds
            .iter()
            .map(|c| c.points.len())
            .fold(0usize, usize::saturating_add)
    }

    pub fn triangle_count(&self) -> usize {
        let instanced: usize = self.instances.iter().map(|i| i.mesh.indices.len()).sum();
        let clouds: usize = self
            .instance_clouds
            .iter()
            .map(|c| c.mesh.indices.len().saturating_mul(c.transforms.len()))
            .sum();
        instanced.saturating_add(clouds)
    }
}

/// Convert a local-space row-major 3x4 affine matrix to a column-major [`Mat4`].
pub(crate) fn affine_row_major_to_mat4(m: &[f32; 12]) -> Mat4 {
    Mat4::from_cols_array(&[
        m[0], m[4], m[8], 0.0, // col 0
        m[1], m[5], m[9], 0.0, // col 1
        m[2], m[6], m[10], 0.0, // col 2
        m[3], m[7], m[11], 1.0, // col 3 (translation)
    ])
}

/// Cached flat-shaded unit octahedron used for native point clouds.
pub fn unit_octahedron_mesh() -> Arc<PreparedMesh> {
    static OCTAHEDRON: OnceLock<Arc<PreparedMesh>> = OnceLock::new();
    Arc::clone(OCTAHEDRON.get_or_init(|| {
        let positions = vec![
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        // Outward-wound (CCW) triangles covering all eight octants.
        let indices = vec![
            [0, 2, 4],
            [0, 4, 3],
            [1, 4, 2],
            [1, 3, 4],
            [0, 5, 2],
            [0, 3, 5],
            [1, 2, 5],
            [1, 5, 3],
        ];
        let tri_flags = vec![TRI_WIRE_ALL; indices.len()];
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"BAKU_PMESH_OCTAHEDRON_V1");
        let key = MeshKey(*hasher.finalize().as_bytes());
        Arc::new(PreparedMesh {
            key,
            positions,
            indices,
            tri_flags,
            has_smooth: false,
            has_flat: true,
            bounds_min: Vec3::splat(-1.0),
            bounds_max: Vec3::splat(1.0),
            smooth_normals: OnceLock::new(),
            face_normals: OnceLock::new(),
        })
    }))
}

/// Exact Blender-compatible quad diagonal test matching `crate::triangulate`.
#[inline]
pub(super) fn quad_flip(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3]) -> bool {
    let origin = DVec3::from_array(p0.map(f64::from));
    let b = DVec3::from_array(p1.map(f64::from)) - origin;
    let c = DVec3::from_array(p2.map(f64::from)) - origin;
    let d = DVec3::from_array(p3.map(f64::from)) - origin;
    let left = b.cross(c);
    let right = c.cross(d);
    left.dot(right) < 0.0
        || ((left == DVec3::ZERO || right == DVec3::ZERO)
            && b.cross(d).dot((c - b).cross(d - b)) > 0.0)
}

#[inline]
pub(super) fn is_adjacent_corner(u: usize, v: usize, count: usize) -> bool {
    (u + 1) % count == v || (v + 1) % count == u
}

#[inline]
pub(super) fn ngon_tri_wire_flags(tri: [usize; 3], count: usize) -> u8 {
    let mut flags = 0u8;
    if is_adjacent_corner(tri[1], tri[2], count) {
        flags |= TRI_WIRE_0;
    }
    if is_adjacent_corner(tri[2], tri[0], count) {
        flags |= TRI_WIRE_1;
    }
    if is_adjacent_corner(tri[0], tri[1], count) {
        flags |= TRI_WIRE_2;
    }
    flags
}

/// Validate a single `bmesh::Face` without allocating a `BTreeSet` per face.
#[inline]
pub(super) fn validate_face(f: &Face, vert_count: usize, scratch: &mut HashSet<usize>) -> bool {
    let corners = f.corners.as_slice();
    let count = corners.len();
    match count {
        0..=2 => false,
        3 => {
            let (c0, c1, c2) = (corners[0], corners[1], corners[2]);
            let (v0, v1, v2) = (c0.vertex, c1.vertex, c2.vertex);
            v0 < vert_count
                && v1 < vert_count
                && v2 < vert_count
                && v0 != v1
                && v1 != v2
                && v0 != v2
                && c0.uv.is_finite()
                && c1.uv.is_finite()
                && c2.uv.is_finite()
        }
        4 => {
            let (c0, c1, c2, c3) = (corners[0], corners[1], corners[2], corners[3]);
            let (v0, v1, v2, v3) = (c0.vertex, c1.vertex, c2.vertex, c3.vertex);
            v0 < vert_count
                && v1 < vert_count
                && v2 < vert_count
                && v3 < vert_count
                && v0 != v1
                && v0 != v2
                && v0 != v3
                && v1 != v2
                && v1 != v3
                && v2 != v3
                && c0.uv.is_finite()
                && c1.uv.is_finite()
                && c2.uv.is_finite()
                && c3.uv.is_finite()
        }
        5..=16 => {
            for i in 0..count {
                let ci = corners[i];
                if ci.vertex >= vert_count || !ci.uv.is_finite() {
                    return false;
                }
                for cj in &corners[..i] {
                    if ci.vertex == cj.vertex {
                        return false;
                    }
                }
            }
            true
        }
        _ => {
            scratch.clear();
            for c in corners {
                if c.vertex >= vert_count || !c.uv.is_finite() || !scratch.insert(c.vertex) {
                    return false;
                }
            }
            true
        }
    }
}

/// Validate `bmesh::Mesh::edges` (bounds, non-self-loop, no duplicates).
pub(super) fn validate_edges(edges: &[[usize; 2]], vert_count: usize) -> Result<()> {
    if edges.is_empty() {
        return Ok(());
    }
    if edges.len() >= PAR_VERT_THRESHOLD {
        let mut keys: Vec<[usize; 2]> = edges
            .par_iter()
            .map(|&[a, b]| {
                ensure!(
                    a < vert_count && b < vert_count && a != b,
                    "invalid or duplicate edge"
                );
                Ok([a.min(b), a.max(b)])
            })
            .collect::<Result<_>>()?;
        keys.par_sort_unstable();
        let has_dup = keys.par_windows(2).any(|w| w[0] == w[1]);
        ensure!(!has_dup, "invalid or duplicate edge");
    } else {
        let mut seen = HashSet::with_capacity(edges.len());
        for &[a, b] in edges {
            ensure!(
                a < vert_count && b < vert_count && a != b && seen.insert([a.min(b), a.max(b)]),
                "invalid or duplicate edge"
            );
        }
    }
    Ok(())
}

fn validate_and_bounds(positions: &[[f32; 3]]) -> Result<(Vec3, Vec3)> {
    if positions.is_empty() {
        return Ok((Vec3::ZERO, Vec3::ZERO));
    }
    let fold_slice = |slice: &[[f32; 3]]| -> Result<(Vec3, Vec3)> {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for &raw in slice {
            let p = Vec3::from_array(raw);
            ensure!(p.is_finite(), "nonfinite position");
            lo = lo.min(p);
            hi = hi.max(p);
        }
        Ok((lo, hi))
    };
    if positions.len() >= PAR_VERT_THRESHOLD {
        positions
            .par_chunks(4096)
            .map(fold_slice)
            .try_reduce(
                || (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
                |(lo0, hi0), (lo1, hi1)| Ok((lo0.min(lo1), hi0.max(hi1))),
            )
    } else {
        fold_slice(positions)
    }
}

#[inline]
fn alloc_atomic_normals(n: usize) -> Vec<[AtomicI64; 3]> {
    (0..n)
        .into_par_iter()
        .map(|_| [AtomicI64::new(0), AtomicI64::new(0), AtomicI64::new(0)])
        .collect()
}

#[inline]
fn add_atomic_normal(slot: &[AtomicI64; 3], v: Vec3) {
    let x = (f64::from(v.x) * NORMAL_FP_SCALE).round() as i64;
    let y = (f64::from(v.y) * NORMAL_FP_SCALE).round() as i64;
    let z = (f64::from(v.z) * NORMAL_FP_SCALE).round() as i64;
    slot[0].fetch_add(x, Ordering::Relaxed);
    slot[1].fetch_add(y, Ordering::Relaxed);
    slot[2].fetch_add(z, Ordering::Relaxed);
}

#[inline]
fn finalize_atomic_normal(slot: &[AtomicI64; 3]) -> Vec3 {
    let x = slot[0].load(Ordering::Relaxed) as f64;
    let y = slot[1].load(Ordering::Relaxed) as f64;
    let z = slot[2].load(Ordering::Relaxed) as f64;
    let len_sq = x * x + y * y + z * z;
    if len_sq > 0.0 {
        let inv = len_sq.sqrt().recip();
        Vec3::new((x * inv) as f32, (y * inv) as f32, (z * inv) as f32)
    } else {
        Vec3::ZERO
    }
}

/// Fast inline polygon area vector matching `Face::area`.
#[inline]
pub(super) fn face_area(f: &Face, positions: &[Vec3]) -> Vec3 {
    let corners = f.corners.as_slice();
    match corners.len() {
        3 => {
            let p0 = positions[corners[0].vertex];
            let p1 = positions[corners[1].vertex];
            let p2 = positions[corners[2].vertex];
            (p1 - p0).cross(p2 - p0)
        }
        4 => {
            let p0 = positions[corners[0].vertex];
            let p1 = positions[corners[1].vertex];
            let p2 = positions[corners[2].vertex];
            let p3 = positions[corners[3].vertex];
            let b = p1 - p0;
            let c = p2 - p0;
            let d = p3 - p0;
            b.cross(c) + c.cross(d)
        }
        _ => f.area(positions),
    }
}

/// Validate all faces of `mesh` while computing deterministic angle-weighted
/// smooth vertex normals directly transformed into view space.
pub(super) fn bmesh_view_smooth_normals_validated(
    mesh: &Mesh,
    world_to_view: Mat4,
) -> Result<Vec<Vec3>> {
    let n = mesh.positions.len();
    let positions = mesh.positions.as_slice();
    if mesh.faces.len() < PAR_NORMAL_THRESHOLD {
        let mut normals = vec![Vec3::ZERO; n];
        let mut scratch = HashSet::new();
        for face in &mesh.faces {
            ensure!(validate_face(face, n, &mut scratch), "invalid face");
            let count = face.corners.len();
            let fnorm = face_area(face, positions).normalize_or_zero();
            if fnorm == Vec3::ZERO {
                continue;
            }
            for i in 0..count {
                let prev = positions[face.corners[(i + count - 1) % count].vertex];
                let curr = positions[face.corners[i].vertex];
                let next = positions[face.corners[(i + 1) % count].vertex];
                let e1 = (prev - curr).normalize_or_zero();
                let e2 = (next - curr).normalize_or_zero();
                let angle = e1.dot(e2).clamp(-1.0, 1.0).acos();
                normals[face.corners[i].vertex] += fnorm * angle;
            }
        }
        for v in &mut normals {
            *v = world_to_view.transform_vector3(v.normalize_or_zero());
        }
        return Ok(normals);
    }

    let acc = alloc_atomic_normals(n);
    mesh.faces.par_chunks(4096).try_for_each(|chunk| {
        let mut scratch = HashSet::new();
        for face in chunk {
            ensure!(validate_face(face, n, &mut scratch), "invalid face");
            let count = face.corners.len();
            let fnorm = face_area(face, positions).normalize_or_zero();
            if fnorm == Vec3::ZERO {
                continue;
            }
            let corners = face.corners.as_slice();
            if count == 3 {
                let (i0, i1, i2) = (corners[0].vertex, corners[1].vertex, corners[2].vertex);
                let (p0, p1, p2) = (positions[i0], positions[i1], positions[i2]);
                let e01 = (p1 - p0).normalize_or_zero();
                let e12 = (p2 - p1).normalize_or_zero();
                let e20 = (p0 - p2).normalize_or_zero();
                let a0 = (-e20).dot(e01).clamp(-1.0, 1.0).acos();
                let a1 = (-e01).dot(e12).clamp(-1.0, 1.0).acos();
                let a2 = (-e12).dot(e20).clamp(-1.0, 1.0).acos();
                add_atomic_normal(&acc[i0], fnorm * a0);
                add_atomic_normal(&acc[i1], fnorm * a1);
                add_atomic_normal(&acc[i2], fnorm * a2);
            } else if count == 4 {
                let (i0, i1, i2, i3) = (
                    corners[0].vertex,
                    corners[1].vertex,
                    corners[2].vertex,
                    corners[3].vertex,
                );
                let (p0, p1, p2, p3) = (positions[i0], positions[i1], positions[i2], positions[i3]);
                let e01 = (p1 - p0).normalize_or_zero();
                let e12 = (p2 - p1).normalize_or_zero();
                let e23 = (p3 - p2).normalize_or_zero();
                let e30 = (p0 - p3).normalize_or_zero();
                let a0 = (-e30).dot(e01).clamp(-1.0, 1.0).acos();
                let a1 = (-e01).dot(e12).clamp(-1.0, 1.0).acos();
                let a2 = (-e12).dot(e23).clamp(-1.0, 1.0).acos();
                let a3 = (-e23).dot(e30).clamp(-1.0, 1.0).acos();
                add_atomic_normal(&acc[i0], fnorm * a0);
                add_atomic_normal(&acc[i1], fnorm * a1);
                add_atomic_normal(&acc[i2], fnorm * a2);
                add_atomic_normal(&acc[i3], fnorm * a3);
            } else {
                for i in 0..count {
                    let prev = positions[corners[(i + count - 1) % count].vertex];
                    let curr = positions[corners[i].vertex];
                    let next = positions[corners[(i + 1) % count].vertex];
                    let e1 = (prev - curr).normalize_or_zero();
                    let e2 = (next - curr).normalize_or_zero();
                    let angle = e1.dot(e2).clamp(-1.0, 1.0).acos();
                    add_atomic_normal(&acc[corners[i].vertex], fnorm * angle);
                }
            }
        }
        Ok(())
    })?;

    let normals = acc
        .par_iter()
        .map(|slot| world_to_view.transform_vector3(finalize_atomic_normal(slot)))
        .collect();
    Ok(normals)
}

struct FaceChunkOut {
    indices: Vec<[u32; 3]>,
    flags: Vec<u8>,
    has_smooth: bool,
    has_flat: bool,
}

fn triangulate_bmesh_chunk(faces: &[Face], positions: &[[f32; 3]]) -> Result<FaceChunkOut> {
    let n = positions.len();
    let mut indices = Vec::with_capacity(faces.len() * 2);
    let mut flags = Vec::with_capacity(faces.len() * 2);
    let mut has_smooth = false;
    let mut has_flat = false;
    let mut scratch_set = HashSet::new();
    let mut scratch_tris = Vec::new();

    for f in faces {
        ensure!(validate_face(f, n, &mut scratch_set), "invalid face");
        let smooth_bit = if f.smooth {
            has_smooth = true;
            TRI_SMOOTH
        } else {
            has_flat = true;
            0
        };
        let corners = f.corners.as_slice();
        match corners.len() {
            3 => {
                indices.push([
                    corners[0].vertex as u32,
                    corners[1].vertex as u32,
                    corners[2].vertex as u32,
                ]);
                flags.push(TRI_WIRE_ALL | smooth_bit);
            }
            4 => {
                let v0 = corners[0].vertex;
                let v1 = corners[1].vertex;
                let v2 = corners[2].vertex;
                let v3 = corners[3].vertex;
                if quad_flip(positions[v0], positions[v1], positions[v2], positions[v3]) {
                    indices.push([v0 as u32, v1 as u32, v3 as u32]);
                    flags.push(TRI_WIRE_1 | TRI_WIRE_2 | smooth_bit);
                    indices.push([v1 as u32, v2 as u32, v3 as u32]);
                    flags.push(TRI_WIRE_0 | TRI_WIRE_2 | smooth_bit);
                } else {
                    indices.push([v0 as u32, v1 as u32, v2 as u32]);
                    flags.push(TRI_WIRE_0 | TRI_WIRE_2 | smooth_bit);
                    indices.push([v0 as u32, v2 as u32, v3 as u32]);
                    flags.push(TRI_WIRE_0 | TRI_WIRE_1 | smooth_bit);
                }
            }
            count => {
                crate::triangulate::triangles(
                    count,
                    |i| positions[corners[i].vertex],
                    &mut scratch_tris,
                )?;
                for &tri in &scratch_tris {
                    indices.push([
                        corners[tri[0]].vertex as u32,
                        corners[tri[1]].vertex as u32,
                        corners[tri[2]].vertex as u32,
                    ]);
                    flags.push(ngon_tri_wire_flags(tri, count) | smooth_bit);
                }
            }
        }
    }
    Ok(FaceChunkOut {
        indices,
        flags,
        has_smooth,
        has_flat,
    })
}

fn merge_face_chunks(chunks: Vec<FaceChunkOut>) -> (Vec<[u32; 3]>, Vec<u8>, bool, bool) {
    if chunks.len() == 1 {
        let c = chunks.into_iter().next().unwrap();
        return (c.indices, c.flags, c.has_smooth, c.has_flat);
    }
    let total: usize = chunks.iter().map(|c| c.indices.len()).sum();
    let mut indices = Vec::with_capacity(total);
    let mut flags = Vec::with_capacity(total);
    let mut has_smooth = false;
    let mut has_flat = false;
    for c in chunks {
        has_smooth |= c.has_smooth;
        has_flat |= c.has_flat;
        indices.extend_from_slice(&c.indices);
        flags.extend_from_slice(&c.flags);
    }
    (indices, flags, has_smooth, has_flat)
}

#[inline]
fn poly_corners_valid(
    verts: &[i32],
    vert_count: usize,
    scratch: &mut HashSet<usize>,
) -> bool {
    let count = verts.len();
    match count {
        0..=2 => false,
        3 => {
            let (Ok(v0), Ok(v1), Ok(v2)) = (
                usize::try_from(verts[0]),
                usize::try_from(verts[1]),
                usize::try_from(verts[2]),
            ) else {
                return false;
            };
            v0 < vert_count && v1 < vert_count && v2 < vert_count && v0 != v1 && v1 != v2 && v0 != v2
        }
        4 => {
            let (Ok(v0), Ok(v1), Ok(v2), Ok(v3)) = (
                usize::try_from(verts[0]),
                usize::try_from(verts[1]),
                usize::try_from(verts[2]),
                usize::try_from(verts[3]),
            ) else {
                return false;
            };
            v0 < vert_count
                && v1 < vert_count
                && v2 < vert_count
                && v3 < vert_count
                && v0 != v1
                && v0 != v2
                && v0 != v3
                && v1 != v2
                && v1 != v3
                && v2 != v3
        }
        5..=16 => {
            for i in 0..count {
                let Ok(vi) = usize::try_from(verts[i]) else {
                    return false;
                };
                if vi >= vert_count {
                    return false;
                }
                for &vj in &verts[..i] {
                    if verts[i] == vj {
                        return false;
                    }
                }
            }
            true
        }
        _ => {
            scratch.clear();
            for &v in verts {
                let Ok(vi) = usize::try_from(v) else {
                    return false;
                };
                if vi >= vert_count || !scratch.insert(vi) {
                    return false;
                }
            }
            true
        }
    }
}

impl PreparedMesh {
    /// Validate and triangulate a [`Mesh`] into contiguous preview buffers.
    pub fn from_bmesh(mesh: &Mesh) -> Result<Self> {
        let n = mesh.positions.len();
        ensure!(u32::try_from(n).is_ok(), "vertex count exceeds u32");
        validate_edges(&mesh.edges, n)?;

        let positions: Vec<[f32; 3]> = if n >= PAR_VERT_THRESHOLD {
            mesh.positions.par_iter().map(|p| p.to_array()).collect()
        } else {
            mesh.positions.iter().map(|p| p.to_array()).collect()
        };
        let (bounds_min, bounds_max) = validate_and_bounds(&positions)?;

        let (indices, tri_flags, has_smooth, has_flat) = if mesh.faces.len() >= PAR_FACE_THRESHOLD
        {
            let chunks: Vec<FaceChunkOut> = mesh
                .faces
                .par_chunks(4096)
                .map(|chunk| triangulate_bmesh_chunk(chunk, &positions))
                .collect::<Result<_>>()?;
            merge_face_chunks(chunks)
        } else {
            let out = triangulate_bmesh_chunk(&mesh.faces, &positions)?;
            (out.indices, out.flags, out.has_smooth, out.has_flat)
        };

        Ok(Self {
            key: MeshKey::fresh_bmesh(),
            positions,
            indices,
            tri_flags,
            has_smooth,
            has_flat,
            bounds_min,
            bounds_max,
            smooth_normals: OnceLock::new(),
            face_normals: OnceLock::new(),
        })
    }

    /// Build directly from validated triangle streams (e.g. BSG1 `MeshView`)
    /// without constructing an intermediate `bmesh::Mesh`.
    pub fn from_raw_triangles(
        key: MeshKey,
        positions: Vec<[f32; 3]>,
        indices: Vec<[u32; 3]>,
        tri_flags: Vec<u8>,
    ) -> Result<Self> {
        ensure!(
            indices.len() == tri_flags.len(),
            "triangle indices and flags length mismatch"
        );
        let n = positions.len();
        ensure!(u32::try_from(n).is_ok(), "vertex count exceeds u32");
        let (bounds_min, bounds_max) = validate_and_bounds(&positions)?;
        let n_u32 = n as u32;

        let check_slice = |idxs: &[[u32; 3]], flgs: &[u8]| -> Result<(bool, bool)> {
            let mut has_smooth = false;
            let mut has_flat = false;
            for (&[a, b, c], &f) in idxs.iter().zip(flgs) {
                if a >= n_u32 || b >= n_u32 || c >= n_u32 {
                    bail!("BSG1 mesh index out of range");
                }
                if f & TRI_SMOOTH != 0 {
                    has_smooth = true;
                } else {
                    has_flat = true;
                }
            }
            Ok((has_smooth, has_flat))
        };

        let (has_smooth, has_flat) = if indices.len() >= PAR_VERT_THRESHOLD {
            indices
                .par_chunks(4096)
                .zip(tri_flags.par_chunks(4096))
                .map(|(i, f)| check_slice(i, f))
                .try_reduce(|| (false, false), |(s0, f0), (s1, f1)| Ok((s0 | s1, f0 | f1)))?
        } else {
            check_slice(&indices, &tri_flags)?
        };

        Ok(Self {
            key,
            positions,
            indices,
            tri_flags,
            has_smooth,
            has_flat,
            bounds_min,
            bounds_max,
            smooth_normals: OnceLock::new(),
            face_normals: OnceLock::new(),
        })
    }

    /// Build directly from evaluated polygon offsets and corner vertices
    /// (e.g. `PreviewPolygons`) without constructing an intermediate
    /// `bmesh::Mesh` or allocating per-face corner vectors.
    #[allow(clippy::too_many_arguments)]
    pub fn from_polygons(
        key: MeshKey,
        positions: Vec<[f32; 3]>,
        face_offsets: &[i32],
        corner_verts: &[i32],
        sharp_face: &[bool],
        material_indices: &[i32],
        slot_volume: &[bool],
        slot_count: usize,
    ) -> Result<Self> {
        let n = positions.len();
        ensure!(u32::try_from(n).is_ok(), "vertex count exceeds u32");
        let (bounds_min, bounds_max) = validate_and_bounds(&positions)?;
        let face_count = face_offsets.len().saturating_sub(1);
        let last_slot = slot_count.saturating_sub(1);

        let build_range = |f_start: usize, f_end: usize| -> Result<FaceChunkOut> {
            let len = f_end - f_start;
            let mut indices = Vec::with_capacity(len * 2);
            let mut flags = Vec::with_capacity(len * 2);
            let mut has_smooth = false;
            let mut has_flat = false;
            let mut scratch_set = HashSet::new();
            let mut scratch_tris = Vec::new();
            for face_idx in f_start..f_end {
                let Ok(start) = usize::try_from(face_offsets[face_idx]) else {
                    continue;
                };
                let Ok(end) = usize::try_from(face_offsets[face_idx + 1]) else {
                    continue;
                };
                if end < start + 3 || end > corner_verts.len() {
                    continue;
                }
                let material = (material_indices
                    .get(face_idx)
                    .copied()
                    .unwrap_or(0)
                    .max(0) as usize)
                    .min(last_slot);
                if slot_volume.get(material).copied().unwrap_or(false) {
                    continue;
                }
                let verts = &corner_verts[start..end];
                if !poly_corners_valid(verts, n, &mut scratch_set) {
                    continue;
                }
                let smooth = sharp_face.get(face_idx).is_none_or(|&sharp| !sharp);
                let smooth_bit = if smooth {
                    has_smooth = true;
                    TRI_SMOOTH
                } else {
                    has_flat = true;
                    0
                };
                match verts.len() {
                    3 => {
                        indices.push([verts[0] as u32, verts[1] as u32, verts[2] as u32]);
                        flags.push(TRI_WIRE_ALL | smooth_bit);
                    }
                    4 => {
                        let (v0, v1, v2, v3) = (
                            verts[0] as usize,
                            verts[1] as usize,
                            verts[2] as usize,
                            verts[3] as usize,
                        );
                        if quad_flip(positions[v0], positions[v1], positions[v2], positions[v3]) {
                            indices.push([v0 as u32, v1 as u32, v3 as u32]);
                            flags.push(TRI_WIRE_1 | TRI_WIRE_2 | smooth_bit);
                            indices.push([v1 as u32, v2 as u32, v3 as u32]);
                            flags.push(TRI_WIRE_0 | TRI_WIRE_2 | smooth_bit);
                        } else {
                            indices.push([v0 as u32, v1 as u32, v2 as u32]);
                            flags.push(TRI_WIRE_0 | TRI_WIRE_2 | smooth_bit);
                            indices.push([v0 as u32, v2 as u32, v3 as u32]);
                            flags.push(TRI_WIRE_0 | TRI_WIRE_1 | smooth_bit);
                        }
                    }
                    count => {
                        crate::triangulate::triangles(
                            count,
                            |i| positions[verts[i] as usize],
                            &mut scratch_tris,
                        )?;
                        for &tri in &scratch_tris {
                            indices.push([
                                verts[tri[0]] as u32,
                                verts[tri[1]] as u32,
                                verts[tri[2]] as u32,
                            ]);
                            flags.push(ngon_tri_wire_flags(tri, count) | smooth_bit);
                        }
                    }
                }
            }
            Ok(FaceChunkOut {
                indices,
                flags,
                has_smooth,
                has_flat,
            })
        };

        let (indices, tri_flags, has_smooth, has_flat) = if face_count >= PAR_FACE_THRESHOLD {
            let chunk_size = 4096usize;
            let num_chunks = face_count.div_ceil(chunk_size);
            let chunks: Vec<FaceChunkOut> = (0..num_chunks)
                .into_par_iter()
                .map(|c| {
                    let s = c * chunk_size;
                    let e = (s + chunk_size).min(face_count);
                    build_range(s, e)
                })
                .collect::<Result<_>>()?;
            merge_face_chunks(chunks)
        } else {
            let out = build_range(0, face_count)?;
            (out.indices, out.flags, out.has_smooth, out.has_flat)
        };

        Ok(Self {
            key,
            positions,
            indices,
            tri_flags,
            has_smooth,
            has_flat,
            bounds_min,
            bounds_max,
            smooth_normals: OnceLock::new(),
            face_normals: OnceLock::new(),
        })
    }

    /// Local-space unit (or zero) angle-weighted smooth vertex normals.
    /// Length equals `self.positions.len()`.
    pub fn smooth_normals(&self) -> &[[f32; 3]] {
        self.smooth_normals.get_or_init(|| {
            let n = self.positions.len();
            let pos = self.positions.as_slice();
            if self.indices.len() < PAR_NORMAL_THRESHOLD {
                let mut acc = vec![Vec3::ZERO; n];
                for &[a, b, c] in &self.indices {
                    let (ia, ib, ic) = (a as usize, b as usize, c as usize);
                    let pa = Vec3::from_array(pos[ia]);
                    let pb = Vec3::from_array(pos[ib]);
                    let pc = Vec3::from_array(pos[ic]);
                    let fnorm = (pb - pa).cross(pc - pa).normalize_or_zero();
                    if fnorm == Vec3::ZERO {
                        continue;
                    }
                    let e01 = (pb - pa).normalize_or_zero();
                    let e12 = (pc - pb).normalize_or_zero();
                    let e20 = (pa - pc).normalize_or_zero();
                    acc[ia] += fnorm * (-e20).dot(e01).clamp(-1.0, 1.0).acos();
                    acc[ib] += fnorm * (-e01).dot(e12).clamp(-1.0, 1.0).acos();
                    acc[ic] += fnorm * (-e12).dot(e20).clamp(-1.0, 1.0).acos();
                }
                acc.into_iter()
                    .map(|v| v.normalize_or_zero().to_array())
                    .collect()
            } else {
                let acc = alloc_atomic_normals(n);
                self.indices.par_chunks(4096).for_each(|chunk| {
                    for &[a, b, c] in chunk {
                        let (ia, ib, ic) = (a as usize, b as usize, c as usize);
                        let pa = Vec3::from_array(pos[ia]);
                        let pb = Vec3::from_array(pos[ib]);
                        let pc = Vec3::from_array(pos[ic]);
                        let fnorm = (pb - pa).cross(pc - pa).normalize_or_zero();
                        if fnorm == Vec3::ZERO {
                            continue;
                        }
                        let e01 = (pb - pa).normalize_or_zero();
                        let e12 = (pc - pb).normalize_or_zero();
                        let e20 = (pa - pc).normalize_or_zero();
                        add_atomic_normal(
                            &acc[ia],
                            fnorm * (-e20).dot(e01).clamp(-1.0, 1.0).acos(),
                        );
                        add_atomic_normal(
                            &acc[ib],
                            fnorm * (-e01).dot(e12).clamp(-1.0, 1.0).acos(),
                        );
                        add_atomic_normal(
                            &acc[ic],
                            fnorm * (-e12).dot(e20).clamp(-1.0, 1.0).acos(),
                        );
                    }
                });
                acc.par_iter()
                    .map(|slot| finalize_atomic_normal(slot).to_array())
                    .collect()
            }
        })
    }

    /// Local-space unit (or zero) per-triangle face normals.
    /// Length equals `self.indices.len()`.
    pub fn face_normals(&self) -> &[[f32; 3]] {
        self.face_normals.get_or_init(|| {
            let pos = self.positions.as_slice();
            let calc = |&[a, b, c]: &[u32; 3]| -> [f32; 3] {
                let pa = Vec3::from_array(pos[a as usize]);
                let pb = Vec3::from_array(pos[b as usize]);
                let pc = Vec3::from_array(pos[c as usize]);
                (pb - pa).cross(pc - pa).normalize_or_zero().to_array()
            };
            if self.indices.len() >= PAR_VERT_THRESHOLD {
                self.indices.par_iter().map(calc).collect()
            } else {
                self.indices.iter().map(calc).collect()
            }
        })
    }
}
