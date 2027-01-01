//! GPU surface extraction: anisotropic PCA splatting, narrow-band SDF smoothing
//! and indexed Marching Cubes, followed by constrained Taubin filtering.
//!
//! The mesher drives the standalone WGSL shaders shipped with this crate
//! and matches their bindings and entry points exactly:
//!
//! `shaders/surface_sdf.wgsl`
//! - `@binding(0)` uniform `GpuSurfaceParams`
//! - `@binding(1)` read `array<GpuParticle>`
//! - `@binding(2)` read-write `array<atomic<i32>>` (4 lanes per voxel)
//! - `@binding(3)` read-write `array<f32>` (`sdf_a`, initially atomic splat budgets)
//! - `@binding(4)` read-write `array<f32>` (`sdf_b`)
//! - `@binding(5)` read-write `array<vec4<f32>>` (surface velocity)
//! - `@binding(6)` read-write volume histogram and target
//! - `@binding(7)` read current obstacle SDF
//! - `@binding(8)` read grid-owned volume (one dummy cell for full FLIP)
//! - entry points include band compaction, PCA, splat, filtering, iso fit and carving
//!
//! `shaders/marching_cubes.wgsl`
//! - `@binding(0)` uniform `GpuSurfaceParams` (reinterpreted field layout)
//! - `@binding(1)` read `array<f32>` (final SDF)
//! - `@binding(2)` read `array<vec4<f32>>` (surface velocity)
//! - `@binding(3)` read `array<i32>` (256 x 16 triangle table)
//! - `@binding(4)` read-write `array<u32>` (one or two words per active cell)
//! - `@binding(5)` read-write `array<IndexedVertex>`
//! - `@binding(6)` read-write `array<u32>` (indices)
//! - `@binding(7)` read-write `array<atomic<u32>>` (8 counters)
//! - `@binding(8)` read-write edge indices and page table (splat scratch)
//! - entry points: `classify_active_cells`, `extract_triangles`
//!
//! `shaders/mc_dispatch.wgsl` builds the indirect workgroup counts;
//! `shaders/mc_filter.wgsl` reuses the MC bindings (0, 5–8) to smooth the
//! indexed surface before readback. The edge table becomes ring scratch.
//!
//! V6 grows the half-pitch physical page pool when the compaction count
//! exceeds the previous high-water mark, then replays the extraction.
//! Steady-state pipeline per [`GpuMesher::extract`] call, recorded into **one
//! `CommandEncoder` and one `queue.submit()` with zero mid-pipeline CPU
//! stalls**: `clear_surface` -> `splat_particles_sdf` -> `finalize_sdf` ->
//! `smooth_sdf_narrow_band` x `meshing.sdf_smoothing_iters` (with `sdf_a` /
//! `sdf_b` ping-ponged) -> `classify_active_cells` -> `build_mc_dispatch` ->
//! `dispatch_workgroups_indirect(extract_triangles)` -> Taubin passes -> 68-byte summary
//! read-back -> exact vertex/index byte copy (second submit) ->
//! constrained signed-volume and contact projection -> normals. Ballistic
//! records share the vertex tail. If it fills, read them in bounded windows
//! after MC, then fit disjoint spheres to the remaining mesh budget.
//!
//! The classifier and the triangle extractor used to be separated by a
//! blocking counter read-back. They now share a single compute pass, and a
//! one-thread private kernel (`MC_DISPATCH_WGSL`) turns `counters[2]` into
//! [`GpuDispatchArgs`] inside an `INDIRECT | STORAGE` buffer, so the GPU sizes
//! its own Marching Cubes dispatch while the CPU is still recording.
//!
//! The direct kernels linearize a 2D dispatch as
//! `gid.x + gid.y * (num_workgroups.x * WORKGROUP_SIZE)`, so a pass wider than
//! `max_compute_workgroups_per_dimension` workgroups is split over Y instead of
//! being rejected: resolutions such as 208^3 .. 512^3 mesh cleanly on every
//! backend. Every dispatch is bounds-checked, so work is never silently
//! dropped.

mod droplets;
pub(crate) use droplets::{ballistic_sphere_unit_normals, sphere_expansion_is_finite};
pub use droplets::{
    BALLISTIC_SPHERE_PROTO_MESH, BALLISTIC_SPHERE_PROTO_PROP, SMOOTH_BALLISTIC_SPHERE_TRIANGLES,
    SMOOTH_BALLISTIC_SPHERE_VERTICES, SmoothBallisticSphereTemplate, append_ballistic_spheres,
    infer_trailing_sphere_transform, smooth_ballistic_sphere_template,
    split_trailing_ballistic_spheres,
};
pub(crate) mod foam;
mod pages;

use std::mem::size_of;
use std::sync::Arc;
use std::sync::mpsc;
use std::time::Instant;

use bytemuck::{Pod, Zeroable, bytes_of, pod_read_unaligned};

use crate::collider::{ColliderPose, ColliderShape};
use crate::config::DomainConfig;
use crate::error::{FluidError, FluidResult};
use crate::gpu_context::GpuContext;
use crate::transform::DomainTransform;
use crate::types::{GpuCounters, GpuDispatchArgs, GpuParticle, GpuSurfaceParams};
use glam::Vec3;

/// Compute workgroup size declared by every entry point of both meshing shaders.
///
/// It is mirrored by `MC_DISPATCH_WGSL`, which divides the active-cell count by
/// this value to size the indirect Marching Cubes dispatch.
const WORKGROUP_SIZE: u32 = 128;

/// Compact readback. Normals come from the final, constrained surface.
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
#[repr(C)]
struct IndexedVertex {
    pos: [f32; 4],
    velocity: [f32; 4],
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct DropRecord {
    pos: [f32; 4],      // world centre and rest volume
    velocity: [f32; 4], // velocity and mass
    id: u32,
}

const DROP_STRIDE: u64 = size_of::<DropRecord>() as u64;
const VERTEX_STRIDE: u64 = size_of::<IndexedVertex>() as u64;
/// Bytes per 32-bit index (4).
const INDEX_STRIDE: u64 = size_of::<u32>() as u64;
/// Bytes per [`GpuParticle`] (80).
const PARTICLE_STRIDE: u64 = size_of::<GpuParticle>() as u64;
/// Bytes per [`GpuCounters`] (32).
const COUNTERS_BYTES: u64 = size_of::<GpuCounters>() as u64;
const SUMMARY_BYTES: u64 = COUNTERS_BYTES + 36; // volume, iso and support bounds
/// Bytes per [`GpuDispatchArgs`] (16; the hardware reads the first 12).
const DISPATCH_ARGS_BYTES: u64 = size_of::<GpuDispatchArgs>() as u64;
/// Entries in the flattened Marching Cubes triangle table (256 cases x 16).
const TRI_TABLE_ENTRIES: u64 = 256 * 16;

/// Fixed-point accumulation bytes per voxel (`array<atomic<i32>>`, 4 lanes).
const SDF_FIXED_STRIDE: u64 = 16;
/// 512 subcell bins, split rest volume and calibrated iso (surface_sdf.wgsl).
const VOLUME_BYTES: u64 = (512 + 9) * 4;
/// Scalar SDF bytes per voxel (`sdf_a` and `sdf_b` are 4 bytes each).
const SDF_SCALAR_STRIDE: u64 = 4;
/// Surface velocity bytes per voxel (`array<vec4<f32>>`).
const SURF_VEL_STRIDE: u64 = 16;
/// Active-cell bytes per voxel (`array<vec2<u32>>`).
const ACTIVE_CELL_STRIDE: u64 = 8;

/// Counter bit set by `classify_active_cells` when the active-cell list is full.
const COUNTER_ACTIVE_OVERFLOW: u32 = 1;
/// Counter bit set by `extract_triangles` when the vertex buffer is full.
const COUNTER_VERTEX_OVERFLOW: u32 = 2;
/// Counter bit set by `extract_triangles` when the index buffer is full.
const COUNTER_TRIANGLE_OVERFLOW: u32 = 4;
/// Incomplete compaction. Counter 4 carries the exact number of pages needed.
const COUNTER_PAGE_OVERFLOW: u32 = 8;

/// Private one-thread kernel that sizes the Marching Cubes dispatch on the GPU.
///
/// It reads the active-cell count that `classify_active_cells` just wrote
/// (`counters[2]`, i.e. `GpuCounters::active_cell_count`) and stores
/// `ceil(min(count, capacity) / 128)` workgroups split over two dimensions
/// (never zero, so the indirect dispatch is always legal) into a 16-byte
/// `INDIRECT | STORAGE` buffer. `extract_triangles` is then launched with
/// `dispatch_workgroups_indirect` from that buffer, inside the same compute
/// pass: no counter read-back, no CPU round trip, no stall between
/// classification and triangle extraction.
const MC_DISPATCH_WGSL: &str = crate::shaders::MC_DISPATCH;

/// Conservative world bounds for rejecting distant primitives during
/// final, post-filter surface contact. A mesh may have millions of nodes.
struct Barrier<'a> {
    shape: &'a ColliderShape,
    pose: ColliderPose,
    centre: Vec3,
    half: Vec3,
}

impl<'a> Barrier<'a> {
    fn new(shape: &'a ColliderShape, pose: ColliderPose) -> Self {
        let (centre, half) = match *shape {
            ColliderShape::Box {
                center,
                half_extents,
            } => {
                let [x, y, z] = half_extents;
                (
                    pose.world(center.into()),
                    (pose.rotation * Vec3::X).abs() * x
                        + (pose.rotation * Vec3::Y).abs() * y
                        + (pose.rotation * Vec3::Z).abs() * z,
                )
            }
            ColliderShape::Sphere { center, radius } => {
                (pose.world(center.into()), Vec3::splat(radius))
            }
            ColliderShape::Cylinder {
                center,
                radius,
                half_height,
            } => (
                pose.world(center.into()),
                Vec3::splat(radius.hypot(half_height)),
            ),
            ColliderShape::Capsule { a, b, radius } => {
                let a = pose.world(a.into());
                let b = pose.world(b.into());
                ((a + b) * 0.5, (a - b).abs() * 0.5 + Vec3::splat(radius))
            }
            _ => (Vec3::ZERO, Vec3::splat(f32::INFINITY)),
        };
        Self {
            shape,
            pose,
            centre,
            half,
        }
    }

    fn near(&self, p: Vec3, band: f32) -> bool {
        ((p - self.centre).abs() - self.half).max_element() < band
    }
}

fn selected(mut mask: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let bit = mask.trailing_zeros();
        mask &= mask - 1;
        Some(bit as usize)
    })
}

fn constrain(point: Vec3, inward: Vec3, dx: f32, walls: &[Barrier<'_>], mask: u64) -> Vec3 {
    let skin = 0.025 * dx;
    let mut p = point;
    for _ in 0..3 {
        let mut moved = false;
        for i in selected(mask) {
            let wall = &walls[i];
            if wall.near(p, skin) {
                let (n, d) = wall.pose.evaluate(wall.shape, p);
                if d < skin {
                    p += n * (skin - d + dx * 1e-5);
                    moved = true;
                }
            }
        }
        if !moved {
            return p;
        }
    }
    // Alternating projections can cycle across coincident planes (closed
    // leaf/leaf seam, or an opening leaf sliding through a jamb pocket).
    // Look for the nearest feasible exit from the UNION, preferring the
    // liquid side. Do not let the last collider win.
    let free = |q: Vec3| {
        walls
            .iter()
            .all(|w| !w.near(q, skin) || w.pose.evaluate(w.shape, q).1 >= skin)
    };
    if free(p) {
        return p;
    }
    let axis = inward.normalize_or_zero();
    for r in [0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56] {
        let len = dx * r;
        if free(point + len * axis) {
            return point + len * axis;
        }
        let mut best = None;
        let mut score = -2.0;
        for k in 0..27 {
            if k == 13 {
                continue;
            }
            let dir = Vec3::new(
                (k % 3) as f32 - 1.0,
                ((k / 3) % 3) as f32 - 1.0,
                (k / 9) as f32 - 1.0,
            )
            .normalize();
            let candidate = point + len * dir;
            if dir.dot(axis) > score && free(candidate) {
                best = Some(candidate);
                score = dir.dot(axis);
            }
        }
        if let Some(q) = best {
            return q;
        }
    }
    p
}

/// Three legal vertices need not make a legal triangle: a chord between
/// adjacent sides can cut straight through a box edge or a rounded rail.
/// Find a separating support plane of this convex primitive. A whole
/// triangle in its outward half-space is clear by convexity.
fn protect_faces(mesh: &mut FluidMesh, walls: &[Barrier<'_>], candidates: &[u64], dx: f32) {
    if walls.is_empty() {
        return;
    }
    let mut touched = Vec::new();
    for tri in mesh.indices.as_chunks::<3>().0 {
        let ids = tri.map(|v| v as usize);
        let [a, b, c] = ids.map(|j| candidates[j]);
        let mut mask = a & b & c;
        if mask == 0 {
            continue;
        }
        let [x, y, z] = ids.map(|j| Vec3::from(mesh.positions[j]));
        let lo = x.min(y).min(z);
        let hi = x.max(y).max(z);
        while mask != 0 {
            let k = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let w = &walls[k];
            let clear = (lo - w.centre).max(w.centre - hi) - w.half;
            if clear.max_element() > dx {
                continue;
            }
            // Retain a one-ring apron around a corner: moving a shared
            // vertex can create a new contact on the adjacent triangle.
            if let ColliderShape::Box { half_extents, .. } = w.shape {
                let centre = (x + y + z) / 3.0;
                let q = (w.pose.rotation.conjugate() * (centre - w.centre)).abs()
                    - Vec3::from(*half_extents);
                if q.cmpgt(Vec3::splat(-2.0 * dx)).bitmask().count_ones() < 2
                    && clear.max_element() > 0.0
                {
                    continue;
                }
            }
            touched.push((ids, k));
        }
    }
    let mut pending = Vec::new();
    for _ in 0..6 {
        pending.clear();
        for &(ids, k) in &touched {
            let wall = &walls[k];
            let v = ids.map(|j| Vec3::from(mesh.positions[j]));
            let lo = v[0].min(v[1]).min(v[2]);
            let hi = v[0].max(v[1]).max(v[2]);
            if lo.cmpgt(wall.centre + wall.half).any() || hi.cmplt(wall.centre - wall.half).any() {
                continue;
            }
            let mid = (v[0] + v[1] + v[2]) / 3.0;
            let (mut n, d) = wall.pose.evaluate(wall.shape, mid);
            let mut s = v.map(|p| d + (p - mid).dot(n));
            if s.iter().all(|&x| x >= 0.0) {
                continue;
            }
            if let ColliderShape::Box { half_extents, .. } = wall.shape {
                // The SDF gradient at an edge can choose either face.
                // Also test the outward bisectors, choosing the least
                // displacement of the shared vertices, in bind space.
                let q = v.map(|p| wall.pose.rotation.conjugate() * (p - wall.centre));
                let sign = (q[0] + q[1] + q[2]).signum();
                let h = Vec3::from(*half_extents);
                let cost = |a: [f32; 3]| Vec3::from(a).min(Vec3::ZERO).length_squared();
                let mut best = f32::INFINITY;
                for axis in [
                    Vec3::X,
                    Vec3::Y,
                    Vec3::Z,
                    Vec3::new(1., 1., 0.),
                    Vec3::new(1., 0., 1.),
                    Vec3::new(0., 1., 1.),
                    Vec3::ONE,
                ] {
                    let local = (axis * sign).normalize();
                    let trial = q.map(|p| p.dot(local) - local.abs().dot(h));
                    let outward = wall.pose.rotation * local;
                    let score = cost(trial);
                    if score >= best {
                        continue;
                    }
                    // Never prefer an inaccessible face (e.g. the underside
                    // of a cabinet resting on the floor).
                    let mut penalty = 0.0;
                    for j in 0..3 {
                        if trial[j] >= 0.0 {
                            continue;
                        }
                        let p = v[j] + outward * (0.04 * dx - trial[j]);
                        for (other, adjacent) in walls.iter().enumerate() {
                            if k != other && adjacent.near(p, 0.0) {
                                let (normal, dist) = adjacent.pose.evaluate(adjacent.shape, p);
                                if dist < 0.0 {
                                    penalty += if normal.dot(outward) < -0.9 {
                                        dx * dx * 16.0
                                    } else {
                                        dist * dist
                                    };
                                }
                            }
                        }
                    }
                    if score + penalty < best {
                        best = score + penalty;
                        s = trial;
                        n = outward;
                    }
                }
            }
            for j in 0..3 {
                if s[j] < -dx * 1e-5 {
                    pending.push((ids[j], n * (0.04 * dx - s[j])));
                }
            }
        }
        if pending.is_empty() {
            break;
        }
        // Solve all incident contact planes together. Sequential projection
        // can ping-pong a vertex between two opposing corners at a seam.
        pending.sort_unstable_by_key(|p| p.0);
        for group in pending.chunk_by(|a, b| a.0 == b.0) {
            let point = &mut mesh.positions[group[0].0];
            let mut delta = Vec3::ZERO;
            for &(_, offset) in group {
                let normal = offset.normalize_or_zero();
                delta += normal * (offset.length() - normal.dot(delta)).max(0.0);
            }
            *point = constrain(
                Vec3::from(*point) + delta,
                delta,
                dx,
                walls,
                candidates[group[0].0],
            )
            .to_array();
        }
    }
}

/// Vertices in the expanded ballistic primary-water sphere.
pub const BALLISTIC_SPHERE_VERTICES: usize = 42;
/// Triangles in the expanded ballistic primary-water sphere.
pub const BALLISTIC_SPHERE_TRIANGLES: usize = 80;
/// Indices in the expanded ballistic primary-water sphere.
pub const BALLISTIC_SPHERE_INDICES: usize = 240;

/// Parametric 28-byte ballistic primary-water sphere (expanded to a 42-vertex,
/// 80-triangle subdivided icosahedron when mesh geometry is requested).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct BallisticSphere {
    pub centre: [f32; 3],
    pub radius: f32,
    pub velocity: [f32; 3],
}
const _: () = assert!(std::mem::size_of::<BallisticSphere>() == 28);

impl BallisticSphere {
    /// Volume-preserving radius for an exact analytic sphere primitive (such
    /// as a Cycles `PointCloud` point). Because the 42v/80t icosphere has
    /// slightly smaller volume than its circumsphere, this is strictly less
    /// than `self.radius` and preserves collider clearance.
    #[must_use]
    pub fn true_radius(&self) -> f32 {
        self.radius * droplets::ballistic_sphere_true_radius_scale()
    }

    /// Volume-preserving uniform scale for an instance of
    /// [`smooth_ballistic_sphere_template`] (642v/1,280t closed icosphere).
    /// Strictly less than `self.radius`, preserving collider clearance.
    #[must_use]
    pub fn smooth_instance_radius(&self) -> f32 {
        self.radius * droplets::ballistic_sphere_smooth_radius_scale()
    }
}

/// Extracted Marching Cubes surface paired with unexpanded ballistic spheres.
#[derive(Debug, Clone, Default)]
pub struct ExtractedFluidMesh {
    pub mesh: FluidMesh,
    pub ballistic_spheres: Vec<BallisticSphere>,
}

impl ExtractedFluidMesh {
    pub fn total_vertex_count(&self) -> Option<usize> {
        self.ballistic_spheres
            .len()
            .checked_mul(BALLISTIC_SPHERE_VERTICES)?
            .checked_add(self.mesh.vertex_count())
    }

    pub fn total_triangle_count(&self) -> Option<usize> {
        self.ballistic_spheres
            .len()
            .checked_mul(BALLISTIC_SPHERE_TRIANGLES)?
            .checked_add(self.mesh.triangle_count())
    }

    pub fn into_expanded(mut self, transform: &DomainTransform) -> FluidResult<FluidMesh> {
        append_ballistic_spheres(&mut self.mesh, &self.ballistic_spheres, transform)?;
        Ok(self.mesh)
    }
}

/// CPU-side fluid surface mesh produced by [`GpuMesher::extract`].
///
/// Positions, normals, velocities and indices are parallel CPU arrays; indices
/// address `positions` / `normals` / `velocities` and every three consecutive
/// indices form one triangle.
#[derive(Debug, Clone, Default)]
pub struct FluidMesh {
    /// World-space vertex positions in meters.
    pub positions: Vec<[f32; 3]>,
    /// Unit vertex normals (recomputed after smoothing).
    pub normals: Vec<[f32; 3]>,
    /// World-space vertex velocities in m/s, for motion blur.
    pub velocities: Vec<[f32; 3]>,
    /// Triangle indices (counter-clockwise, outward facing).
    pub indices: Vec<u32>,
    /// Number of Marching Cubes cells that straddled the isosurface.
    pub active_cells: u32,
    /// The vertex budget was exceeded; the mesh is a safe partial result.
    pub vertex_overflow: bool,
    /// The triangle budget was exceeded; the mesh is a safe partial result.
    pub triangle_overflow: bool,
    /// Wall-clock extraction time (GPU passes, read-back, welding, smoothing).
    pub extract_ms: f64,
}

impl FluidMesh {
    /// Number of vertices in this mesh.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    /// Number of triangles in this mesh.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// True when the mesh holds no renderable triangle.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty() || self.indices.len() < 3
    }

    /// Weld coincident vertices, then apply Taubin `lambda` / `mu` volume
    /// preserving Laplacian smoothing and recompute smooth vertex normals.
    ///
    /// Imported triangle soups repeat corners, so welding through a
    /// quantized spatial hash turns the triangle soup into a connected indexed
    /// mesh before any topology-aware filter runs. Taubin smoothing alternates a
    /// positive Laplacian step (`lambda`, shrinkage) with a negative one (`mu`,
    /// expansion), which removes voxel stair-stepping while preserving volume.
    ///
    /// Non-finite factors fall back to the classical `lambda = 0.5` / `mu =
    /// -0.53` and are clamped to `[-1.5, 1.5]`. `iters == 0` returns right after
    /// welding and the normal rebuild, so a caller that disables smoothing pays
    /// no adjacency or stencil cost at all.
    pub fn taubin_smooth(&mut self, iters: u32, lambda: f32, mu: f32) {
        self.weld();
        self.finish_taubin_smooth(iters, lambda, mu);
    }

    // On a closed oriented MC surface every edge has exactly one
    // outgoing occurrence at each endpoint. Scatter these directly;
    // no per-vertex vector allocation or adjacency deduplication.
    fn smooth_indexed(&mut self, iterations: u32) {
        if iterations == 0 || self.is_empty() {
            return;
        }
        let mut sums = vec![glam::Vec4::ZERO; self.vertex_count()];
        for _ in 0..iterations {
            for factor in [0.5, -0.53] {
                sums.fill(glam::Vec4::ZERO);
                for &[a, b, c] in self.indices.as_chunks::<3>().0 {
                    let [a, b, c] = [a, b, c].map(|i| i as usize);
                    sums[a] += Vec3::from(self.positions[b]).extend(1.0);
                    sums[b] += Vec3::from(self.positions[c]).extend(1.0);
                    sums[c] += Vec3::from(self.positions[a]).extend(1.0);
                }
                for (p, v) in self.positions.iter_mut().zip(&sums) {
                    if v.w > 0.0 {
                        *p = Vec3::from(*p).lerp(v.truncate() / v.w, factor).to_array();
                    }
                }
            }
        }
    }

    fn finish_taubin_smooth(&mut self, iters: u32, lambda: f32, mu: f32) {
        if self.positions.is_empty() {
            self.normals.clear();
            return;
        }

        if iters == 0 || self.indices.is_empty() {
            self.recompute_normals();
            return;
        }

        let lambda = sanitize_factor(lambda, 0.5);
        let mu = sanitize_factor(mu, -0.53);
        let adjacency = self.adjacency();
        let mut scratch: Vec<[f32; 3]> = Vec::with_capacity(self.positions.len());
        for _ in 0..iters {
            laplacian_step(&self.positions, &adjacency, lambda, &mut scratch);
            laplacian_step(&scratch, &adjacency, mu, &mut self.positions);
        }

        self.recompute_normals();
    }

    /// Count open boundary edges (edges used by only 1 triangle) and disjoint
    /// open boundary loops. A watertight closed mesh returns `(0, 0)`.
    #[must_use]
    pub fn open_boundary_stats(&self) -> (usize, usize) {
        use std::collections::{HashMap, HashSet};

        let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::new();
        for tri in self.indices.as_chunks::<3>().0 {
            let [a, b, c] = *tri;
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let key = if u < v { (u, v) } else { (v, u) };
                *edge_counts.entry(key).or_insert(0) += 1;
            }
        }
        let open_edges: Vec<(u32, u32)> = edge_counts
            .into_iter()
            .filter_map(|(k, count)| (count == 1).then_some(k))
            .collect();
        if open_edges.is_empty() {
            return (0, 0);
        }

        let mut adj: HashMap<u32, Vec<u32>> = HashMap::new();
        for &(u, v) in &open_edges {
            adj.entry(u).or_default().push(v);
            adj.entry(v).or_default().push(u);
        }
        let mut visited: HashSet<u32> = HashSet::new();
        let mut loops = 0usize;
        for &start in adj.keys() {
            if visited.contains(&start) {
                continue;
            }
            loops += 1;
            let mut stack = vec![start];
            while let Some(node) = stack.pop() {
                if !visited.insert(node) {
                    continue;
                }
                if let Some(nbs) = adj.get(&node) {
                    for &nb in nbs {
                        if !visited.contains(&nb) {
                            stack.push(nb);
                        }
                    }
                }
            }
        }
        (open_edges.len(), loops)
    }

    /// Algebraic signed volume `sum dot(a, cross(b, c)) / 6.0` in cubic meters.
    #[must_use]
    pub fn signed_volume(&self) -> f64 {
        let mut vol6 = 0.0f64;
        for tri in self.indices.as_chunks::<3>().0 {
            let (Some(a), Some(b), Some(c)) = (
                self.positions.get(tri[0] as usize),
                self.positions.get(tri[1] as usize),
                self.positions.get(tri[2] as usize),
            ) else {
                continue;
            };
            let ax = f64::from(a[0]);
            let ay = f64::from(a[1]);
            let az = f64::from(a[2]);
            let bx = f64::from(b[0]);
            let by = f64::from(b[1]);
            let bz = f64::from(b[2]);
            let cx = f64::from(c[0]);
            let cy = f64::from(c[1]);
            let cz = f64::from(c[2]);
            let crx = by * cz - bz * cy;
            let cry = bz * cx - bx * cz;
            let crz = bx * cy - by * cx;
            vol6 += ax * crx + ay * cry + az * crz;
        }
        vol6 / 6.0
    }

    /// The volume histogram integrates trilinear density. Planar MC facets
    /// and the post-weld filter leave a small residual. Use the first
    /// variation dV = integral (n dot du) dA, not a world-space scale about
    /// the origin. Tiny slivers have tiny area weights; an isolated drop
    /// cannot be blown up to make good an under-resolved pool.
    fn finish_surface(
        &mut self,
        target: f64,
        dx: f32,
        solids: &[(&ColliderShape, ColliderPose)],
        near: &[bool],
    ) {
        if self.vertex_overflow || self.triangle_overflow || self.is_empty() {
            return;
        }
        let floor = 0.12 * dx * dx;
        let walls: Vec<_> = solids
            .iter()
            .map(|(shape, pose)| Barrier::new(shape, *pose))
            .collect();
        // A wall can consume a sizeable fraction of a one-sample sheet.
        // Project first, then use *free* area for dV: a contact vertex
        // whose normal points through the wall cannot contribute.
        if walls.is_empty() {
            self.finish_free_surface(target, dx, floor);
            return;
        }
        let mut candidates = vec![0u64; self.vertex_count()];
        for ((p, &near), mask) in self.positions.iter_mut().zip(near).zip(&mut candidates) {
            if !near {
                continue;
            }
            let point = Vec3::from(*p);
            for (idx, wall) in walls.iter().enumerate() {
                if wall.near(point, 3.0 * dx) {
                    *mask |= 1u64 << idx;
                }
            }
            if *mask != 0 {
                *p = constrain(point, Vec3::ZERO, dx, &walls, *mask).to_array();
            }
        }
        let mut gradient = vec![Vec3::ZERO; self.vertex_count()];
        for pass in 0..3 {
            let volume = self.signed_volume();
            if volume <= 0.35 * target || target <= 0.0 || (volume - target).abs() < 0.001 * target
            {
                break;
            }
            gradient.fill(Vec3::ZERO);
            for &[a, b, c] in self.indices.as_chunks::<3>().0 {
                let [i, j, k] = [a, b, c].map(|x| x as usize);
                let [u, v, w] = [i, j, k].map(|x| Vec3::from(self.positions[x]));
                let area = (v - u).cross(w - u) / 6.0;
                gradient[i] += area;
                gradient[j] += area;
                gradient[k] += area;
            }
            let sign = if target > volume { 1.0 } else { -1.0 };
            let mut free_area = 0.0;
            for ((p, g), &mask) in self.positions.iter().zip(&mut gradient).zip(&candidates) {
                if mask != 0 {
                    let q = Vec3::from(*p);
                    for j in selected(mask) {
                        let w = &walls[j];
                        if w.near(q, 0.055 * dx) {
                            let (n, d) = w.pose.evaluate(w.shape, q);
                            let proj = n.dot(*g);
                            if d < 0.055 * dx && proj * sign < 0.0 {
                                *g -= n * proj;
                            }
                        }
                    }
                }
                let len = g.length();
                *g /= len.max(floor);
                free_area += f64::from(len * g.length());
            }
            if free_area <= 0.0 {
                break;
            }
            let shift = (((target - volume) / free_area) as f32).clamp(-0.10 * dx, 0.14 * dx);
            for ((point, &g), &mask) in self.positions.iter_mut().zip(&gradient).zip(&candidates) {
                let p = Vec3::from(*point) + g * shift;
                *point = if mask != 0 {
                    constrain(p, -g, dx, &walls, mask)
                } else {
                    p
                }
                .to_array();
            }
            // Deep bulk is already well resolved. Iterate only when the
            // first signed-volume differential hit the trust region.
            if pass == 0 && shift.abs() < 0.08 * dx {
                break;
            }
        }
        protect_faces(self, &walls, &candidates, dx);
        self.recompute_normals();
    }

    // In an obstacle-free domain the volume differential and the signed
    // volume share all three indexed fetches. No constraint masks, no
    // projection, no second read of the entire triangle array.
    fn finish_free_surface(&mut self, target: f64, dx: f32, floor: f32) {
        let mut gradient = vec![Vec3::ZERO; self.vertex_count()];
        for pass in 0..3 {
            if pass > 0 {
                gradient.fill(Vec3::ZERO);
            }
            let mut sum = 0_f64;
            for &[a, b, c] in self.indices.as_chunks::<3>().0 {
                let [i, j, k] = [a, b, c].map(|i| i as usize);
                let [u, v, w] = [i, j, k].map(|p| Vec3::from(self.positions[p]));
                let area = (v - u).cross(w - u) / 6.;
                gradient[i] += area;
                gradient[j] += area;
                gradient[k] += area;
                let h = v.as_dvec3().cross(w.as_dvec3());
                sum += u.as_dvec3().dot(h);
            }
            let volume = sum / 6.;
            if volume <= 0.35 * target || target <= 0. || (volume - target).abs() < 0.001 * target {
                break;
            }
            let mut free_area = 0.;
            for g in &mut gradient {
                let len = g.length();
                *g /= len.max(floor);
                free_area += f64::from(len * g.length());
            }
            if free_area <= 0. {
                break;
            }
            let shift = (((target - volume) / free_area) as f32).clamp(-0.10 * dx, 0.14 * dx);
            for (point, &g) in self.positions.iter_mut().zip(&gradient) {
                *point = (Vec3::from(*point) + g * shift).to_array();
            }
            if pass == 0 && shift.abs() < 0.08 * dx {
                break;
            }
        }
        self.recompute_normals();
    }

    /// Merge vertices whose quantized positions collide, averaging position and
    /// velocity, then drop the triangles that collapsed in the process.
    fn weld(&mut self) {
        if self.positions.is_empty() {
            self.normals.clear();
            self.velocities.clear();
            self.indices.clear();
            return;
        }

        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for p in &self.positions {
            lo[0] = lo[0].min(p[0]);
            lo[1] = lo[1].min(p[1]);
            lo[2] = lo[2].min(p[2]);
            hi[0] = hi[0].max(p[0]);
            hi[1] = hi[1].max(p[1]);
            hi[2] = hi[2].max(p[2]);
        }

        let ex = hi[0] - lo[0];
        let ey = hi[1] - lo[1];
        let ez = hi[2] - lo[2];
        let diagonal = (ex * ex + ey * ey + ez * ez).sqrt();
        let mut quantum = diagonal * 1e-6;
        if !quantum.is_finite() || quantum < 1e-7 {
            quantum = 1e-7;
        }
        let inv_quantum = 1.0 / quantum;

        let source_count = self.positions.len();
        let has_velocity = self.velocities.len() == source_count;

        // One open-addressing probe per vertex instead of a SipHash `HashMap`
        // entry: welding is otherwise the slowest CPU stage of a frame.
        let mut lattice = WeldTable::with_capacity(source_count);
        let mut remap: Vec<u32> = vec![0; source_count];
        let mut position_sums: Vec<[f64; 3]> = Vec::with_capacity(source_count);
        let mut velocity_sums: Vec<[f64; 3]> = Vec::with_capacity(source_count);
        let mut weights: Vec<u32> = Vec::with_capacity(source_count);

        for (i, p) in self.positions.iter().enumerate() {
            let (slot, inserted) = lattice.slot_for(quantized_key(*p, inv_quantum));
            if inserted {
                position_sums.push([0.0; 3]);
                velocity_sums.push([0.0; 3]);
                weights.push(0);
            }

            remap[i] = slot;
            let target = slot as usize;

            let position_sum = &mut position_sums[target];
            position_sum[0] += f64::from(p[0]);
            position_sum[1] += f64::from(p[1]);
            position_sum[2] += f64::from(p[2]);

            if has_velocity {
                let velocity = self.velocities[i];
                let velocity_sum = &mut velocity_sums[target];
                velocity_sum[0] += f64::from(velocity[0]);
                velocity_sum[1] += f64::from(velocity[1]);
                velocity_sum[2] += f64::from(velocity[2]);
            }

            weights[target] += 1;
        }

        let welded = position_sums.len();
        let mut positions: Vec<[f32; 3]> = Vec::with_capacity(welded);
        let mut velocities: Vec<[f32; 3]> = Vec::with_capacity(welded);
        for ((position_sum, velocity_sum), weight) in
            position_sums.iter().zip(&velocity_sums).zip(&weights)
        {
            let w = f64::from((*weight).max(1));
            positions.push([
                (position_sum[0] / w) as f32,
                (position_sum[1] / w) as f32,
                (position_sum[2] / w) as f32,
            ]);
            velocities.push(if has_velocity {
                [
                    (velocity_sum[0] / w) as f32,
                    (velocity_sum[1] / w) as f32,
                    (velocity_sum[2] / w) as f32,
                ]
            } else {
                [0.0; 3]
            });
        }

        let mut indices: Vec<u32> = Vec::with_capacity(self.indices.len());
        for triangle in self.indices.as_chunks::<3>().0 {
            let a = remap.get(triangle[0] as usize).copied();
            let b = remap.get(triangle[1] as usize).copied();
            let c = remap.get(triangle[2] as usize).copied();
            let (Some(a), Some(b), Some(c)) = (a, b, c) else {
                continue;
            };
            if a != b && b != c && a != c {
                indices.push(a);
                indices.push(b);
                indices.push(c);
            }
        }

        self.positions = positions;
        self.velocities = velocities;
        self.normals = Vec::new();
        self.indices = indices;
    }

    /// Unique undirected vertex adjacency derived from the index buffer.
    ///
    /// Duplicates are removed with a short linear scan instead of hashing every
    /// edge into a `HashSet`: a welded Marching Cubes vertex has a handful of
    /// neighbours, so the scan is both faster and allocation free.
    fn adjacency(&self) -> Vec<Vec<u32>> {
        let mut adjacency: Vec<Vec<u32>> = vec![Vec::new(); self.positions.len()];

        for triangle in self.indices.as_chunks::<3>().0 {
            let corners = [
                (triangle[0], triangle[1]),
                (triangle[1], triangle[2]),
                (triangle[2], triangle[0]),
            ];
            for (a, b) in corners {
                if a == b {
                    continue;
                }
                if let Some(first) = adjacency.get_mut(a as usize)
                    && !first.contains(&b)
                {
                    first.push(b);
                }
                if let Some(second) = adjacency.get_mut(b as usize)
                    && !second.contains(&a)
                {
                    second.push(a);
                }
            }
        }

        adjacency
    }

    // GPU atomic reservations vary between solves. Order the readback before
    // any floating-point face sums, including volume corrections and normals.
    fn canonicalize(&mut self, near: &mut [bool]) {
        let mut order: Vec<_> = (0..self.vertex_count()).collect();
        order.sort_unstable_by_key(|&i| {
            (
                self.positions[i].map(f32::to_bits),
                self.velocities[i].map(f32::to_bits),
            )
        });
        let mut remap = vec![0; order.len()];
        for (new, &old) in order.iter().enumerate() {
            remap[old] = new as u32;
        }
        self.positions = order.iter().map(|&i| self.positions[i]).collect();
        self.velocities = order.iter().map(|&i| self.velocities[i]).collect();
        if !near.is_empty() {
            let old = near.to_vec();
            for (dst, &i) in near.iter_mut().zip(&order) {
                *dst = old[i];
            }
        }
        let faces = self.indices.as_chunks_mut::<3>().0;
        for face in &mut *faces {
            *face = face.map(|i| remap[i as usize]);
        }
        faces.sort_unstable();
    }

    /// Area-weighted smooth normals from the (smoothed) triangle geometry.
    pub fn recompute_normals(&mut self) {
        self.normals =
            compute_normals_with_fallback(&self.positions, &self.indices, [0.0, 0.0, 1.0])
                .expect("mesh normal allocation");
    }

    /// Recompute smooth normals using a domain-rotated fallback for isolated
    /// or degenerate vertices.
    pub fn recompute_normals_for_transform(&mut self, transform: &DomainTransform) {
        let fallback = if transform.is_identity() {
            [0.0, 0.0, 1.0]
        } else {
            transform.dir_local_to_world([0.0, 0.0, 1.0])
        };
        self.normals = compute_normals_with_fallback(&self.positions, &self.indices, fallback)
            .expect("mesh normal allocation");
    }

    /// Reorder triangles and vertices for GPU vertex-cache and fetch locality.
    ///
    /// Returns the vertex remap from old to new slots (a full bijection over
    /// `0..vertex_count`, including any unreferenced vertices), or `None` for
    /// an empty mesh.
    pub fn optimize_for_cache(&mut self) -> FluidResult<Option<Vec<u32>>> {
        if self.positions.is_empty() || self.indices.is_empty() {
            return Ok(None);
        }
        let n = self.positions.len();
        let m = self.indices.len();
        if !m.is_multiple_of(3)
            || self.normals.len() != n
            || self.velocities.len() != n
            || u32::try_from(n).is_err()
            || self.indices.iter().any(|&i| i as usize >= n)
        {
            return Err(FluidError::InvalidGeometry(
                "mesh cache optimization requires valid parallel arrays and indices".into(),
            ));
        }
        meshoptimizer::optimize_vertex_cache_in_place(&mut self.indices, m, n)
            .map_err(|e| FluidError::InvalidGeometry(format!("vertex cache optimization: {e}")))?;
        let mut remap = crate::codec::try_vec_repeat(!0u32, n, "vertex remap")?;
        let mut next = meshoptimizer::optimize_vertex_fetch_remap(&mut remap, &self.indices, m, n)
            .map_err(|e| FluidError::InvalidGeometry(format!("vertex fetch optimization: {e}")))?;
        for slot in &mut remap {
            if *slot == !0u32 {
                *slot = u32::try_from(next)
                    .map_err(|_| FluidError::InvalidGeometry("vertex remap exceeds u32".into()))?;
                next += 1;
            }
        }
        debug_assert_eq!(next, n);
        let mut positions = crate::codec::try_vec_repeat([0.0; 3], n, "remapped mesh positions")?;
        let mut normals = crate::codec::try_vec_repeat([0.0; 3], n, "remapped mesh normals")?;
        let mut velocities = crate::codec::try_vec_repeat([0.0; 3], n, "remapped mesh velocities")?;
        for (old, &new) in remap.iter().enumerate() {
            let new = new as usize;
            positions[new] = self.positions[old];
            normals[new] = self.normals[old];
            velocities[new] = self.velocities[old];
        }
        for index in &mut self.indices {
            *index = remap[*index as usize];
        }
        self.positions = positions;
        self.normals = normals;
        self.velocities = velocities;
        Ok(Some(remap))
    }

    /// Error-bounded absolute-position QEM simplification, compacting unused
    /// vertices and rebuilding smooth normals.
    /// Remove closed, consistently oriented, edge-manifold connected components
    /// with strictly negative signed volume (inward-facing interior air
    /// cavities), returning the number of culled components.
    ///
    /// Every surviving vertex position, normal, velocity, and triangle winding
    /// is left bit-for-bit untouched in its original relative order. Open
    /// shells, non-manifold components, and positive/zero-volume components
    /// are preserved.
    pub fn cull_interior_cavities(&mut self) -> usize {
        let n = self.positions.len();
        if n == 0 || self.indices.is_empty() || !self.indices.len().is_multiple_of(3) {
            return 0;
        }
        let tris = self.indices.as_chunks::<3>().0;
        if tris.iter().any(|t| t.iter().any(|&i| i as usize >= n)) {
            return 0;
        }

        let mut parent: Vec<u32> = (0..n as u32).collect();
        let mut rank = vec![0u8; n];
        fn find(parent: &mut [u32], mut x: u32) -> u32 {
            while parent[x as usize] != x {
                let gp = parent[parent[x as usize] as usize];
                parent[x as usize] = gp;
                x = gp;
            }
            x
        }
        let union = |parent: &mut [u32], rank: &mut [u8], a: u32, b: u32| {
            let mut ra = find(parent, a);
            let mut rb = find(parent, b);
            if ra == rb {
                return;
            }
            if rank[ra as usize] < rank[rb as usize] {
                std::mem::swap(&mut ra, &mut rb);
            }
            parent[rb as usize] = ra;
            if rank[ra as usize] == rank[rb as usize] {
                rank[ra as usize] = rank[ra as usize].saturating_add(1);
            }
        };
        for &[a, b, c] in tris {
            union(&mut parent, &mut rank, a, b);
            union(&mut parent, &mut rank, b, c);
        }

        let mut root_to_comp = vec![u32::MAX; n];
        let mut vert_comp = vec![0u32; n];
        let mut num_comps = 0usize;
        for (v, slot) in vert_comp.iter_mut().enumerate() {
            let r = find(&mut parent, v as u32) as usize;
            let mut cid = root_to_comp[r];
            if cid == u32::MAX {
                cid = num_comps as u32;
                root_to_comp[r] = cid;
                num_comps += 1;
            }
            *slot = cid;
        }
        drop(root_to_comp);
        drop(parent);
        drop(rank);

        let mut tri_count = vec![0u32; num_comps];
        let mut origin = vec![[0.0f64; 3]; num_comps];
        let mut vol6 = vec![0.0f64; num_comps];
        let mut degenerate = vec![false; num_comps];
        for &[a, b, c] in tris {
            let cid = vert_comp[a as usize] as usize;
            if a == b || b == c || c == a {
                degenerate[cid] = true;
            }
            let pa = self.positions[a as usize].map(f64::from);
            if tri_count[cid] == 0 {
                origin[cid] = pa;
            }
            tri_count[cid] += 1;
            let o = origin[cid];
            let pb = self.positions[b as usize].map(f64::from);
            let pc = self.positions[c as usize].map(f64::from);
            let ax = pa[0] - o[0];
            let ay = pa[1] - o[1];
            let az = pa[2] - o[2];
            let bx = pb[0] - o[0];
            let by = pb[1] - o[1];
            let bz = pb[2] - o[2];
            let cx = pc[0] - o[0];
            let cy = pc[1] - o[1];
            let cz = pc[2] - o[2];
            vol6[cid] += ax * (by * cz - bz * cy)
                + ay * (bz * cx - bx * cz)
                + az * (bx * cy - by * cx);
        }

        let mut drop_comp = vec![false; num_comps];
        let mut candidate_edges = 0usize;
        for cid in 0..num_comps {
            if tri_count[cid] >= 4
                && !degenerate[cid]
                && vol6[cid].is_finite()
                && vol6[cid] < 0.0
            {
                drop_comp[cid] = true;
                candidate_edges = candidate_edges.saturating_add(tri_count[cid] as usize * 3);
            }
        }
        if candidate_edges == 0 {
            return 0;
        }

        // Verify closure and oriented 2-manifoldness only on negative-volume
        // candidates so the exterior shell is never hashed or sorted.
        let mut half_edges: Vec<(u64, u8)> = Vec::with_capacity(candidate_edges);
        for &[a, b, c] in tris {
            let cid = vert_comp[a as usize] as usize;
            if !drop_comp[cid] {
                continue;
            }
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let (lo, hi, dir) = if u < v { (u, v, 0u8) } else { (v, u, 1u8) };
                half_edges.push(((u64::from(lo) << 32) | u64::from(hi), dir));
            }
        }
        half_edges.sort_unstable_by_key(|&(key, _)| key);
        let mut i = 0usize;
        while i < half_edges.len() {
            let key = half_edges[i].0;
            let mut j = i + 1;
            while j < half_edges.len() && half_edges[j].0 == key {
                j += 1;
            }
            if j - i != 2 || half_edges[i].1 == half_edges[i + 1].1 {
                let lo = (key >> 32) as usize;
                drop_comp[vert_comp[lo] as usize] = false;
            }
            i = j;
        }

        let culled = drop_comp.iter().filter(|&&d| d).count();
        if culled == 0 {
            return 0;
        }

        let mut remap = vec![u32::MAX; n];
        let mut new_n = 0usize;
        let has_normals = self.normals.len() == n;
        let has_velocities = self.velocities.len() == n;
        for v in 0..n {
            if drop_comp[vert_comp[v] as usize] {
                continue;
            }
            remap[v] = new_n as u32;
            if new_n != v {
                self.positions[new_n] = self.positions[v];
                if has_normals {
                    self.normals[new_n] = self.normals[v];
                }
                if has_velocities {
                    self.velocities[new_n] = self.velocities[v];
                }
            }
            new_n += 1;
        }
        self.positions.truncate(new_n);
        if has_normals {
            self.normals.truncate(new_n);
        }
        if has_velocities {
            self.velocities.truncate(new_n);
        }

        let mut write = 0usize;
        let total_tris = self.indices.len() / 3;
        for t in 0..total_tris {
            let base = t * 3;
            let a = self.indices[base];
            if drop_comp[vert_comp[a as usize] as usize] {
                continue;
            }
            let b = self.indices[base + 1];
            let c = self.indices[base + 2];
            self.indices[write] = remap[a as usize];
            self.indices[write + 1] = remap[b as usize];
            self.indices[write + 2] = remap[c as usize];
            write += 3;
        }
        self.indices.truncate(write);
        culled
    }

    pub fn simplify_absolute(&mut self, target_error: f32) -> FluidResult<()> {
        if !target_error.is_finite() || target_error < 0.0 {
            return Err(FluidError::InvalidConfig(
                "mesh simplify target error must be finite and >= 0.0".into(),
            ));
        }
        if target_error == 0.0 || self.is_empty() {
            return Ok(());
        }
        let n = self.positions.len();
        let m = self.indices.len();
        if !m.is_multiple_of(3)
            || self.velocities.len() != n
            || self.indices.iter().any(|&i| i as usize >= n)
        {
            return Err(FluidError::InvalidGeometry(
                "mesh simplification requires valid parallel arrays and indices".into(),
            ));
        }
        let mut dst = crate::codec::try_vec_repeat(0u32, m, "simplified indices")?;
        let new_m = meshoptimizer::simplify(
            &mut dst,
            &self.indices,
            m,
            self.positions.as_flattened(),
            n,
            size_of::<[f32; 3]>(),
            0,
            target_error,
            meshoptimizer::SIMPLIFY_ERROR_ABSOLUTE,
            None,
        )
        .map_err(|e| FluidError::InvalidGeometry(format!("mesh simplify failed: {e}")))?;
        if new_m == m {
            return Ok(());
        }
        dst.truncate(new_m);
        if new_m == 0 {
            self.positions.clear();
            self.normals.clear();
            self.velocities.clear();
            self.indices.clear();
            return Ok(());
        }
        let mut remap = crate::codec::try_vec_repeat(!0u32, n, "simplify remap")?;
        let unique = meshoptimizer::optimize_vertex_fetch_remap(&mut remap, &dst, new_m, n)
            .map_err(|e| FluidError::InvalidGeometry(format!("simplify vertex remap: {e}")))?;
        let mut positions =
            crate::codec::try_vec_repeat([0.0; 3], unique, "simplified mesh positions")?;
        let mut velocities =
            crate::codec::try_vec_repeat([0.0; 3], unique, "simplified mesh velocities")?;
        for (old, &new) in remap.iter().enumerate() {
            if new != !0u32 {
                let new = new as usize;
                positions[new] = self.positions[old];
                velocities[new] = self.velocities[old];
            }
        }
        for index in &mut dst {
            *index = remap[*index as usize];
        }
        self.positions = positions;
        self.velocities = velocities;
        self.indices = dst;
        self.recompute_normals();
        Ok(())
    }
}

/// Area-weighted smooth normals from the triangle geometry, with `fallback`
/// assigned to vertices whose accumulated normal is zero or non-finite.
pub fn compute_normals_with_fallback(
    positions: &[[f32; 3]],
    indices: &[u32],
    fallback: [f32; 3],
) -> FluidResult<Vec<[f32; 3]>> {
    let mut normals = crate::codec::try_vec_repeat([0.0f32; 3], positions.len(), "mesh normals")?;
    for triangle in indices.as_chunks::<3>().0 {
        let a = triangle[0] as usize;
        let b = triangle[1] as usize;
        let c = triangle[2] as usize;
        let (Some(&pa), Some(&pb), Some(&pc)) =
            (positions.get(a), positions.get(b), positions.get(c))
        else {
            continue;
        };
        let face = cross(sub(pb, pa), sub(pc, pa));
        for corner in [a, b, c] {
            if let Some(normal) = normals.get_mut(corner) {
                normal[0] += face[0];
                normal[1] += face[1];
                normal[2] += face[2];
            }
        }
    }
    for normal in &mut normals {
        let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        if length > 1e-20 && length.is_finite() {
            normal[0] /= length;
            normal[1] /= length;
            normal[2] /= length;
        } else {
            *normal = fallback;
        }
    }
    Ok(normals)
}

/// Quantize a position onto the welding lattice.
fn quantized_key(p: [f32; 3], inv_quantum: f32) -> (i64, i64, i64) {
    let axis = |value: f32| -> i64 {
        let scaled = f64::from(value) * f64::from(inv_quantum);
        if scaled.is_finite() {
            scaled.round().clamp(-9.0e15, 9.0e15) as i64
        } else {
            0
        }
    };
    (axis(p[0]), axis(p[1]), axis(p[2]))
}

/// Open-addressing lattice table used by [`FluidMesh::weld`].
///
/// Imported triangle soups can contain repeated corners. Welding hashes every
/// vertex position. A `std::collections::HashMap` spends most of that time in
/// SipHash and in growing a per-key allocation; this table mixes the three
/// lattice coordinates with an FxHash-style multiply/xor and linearly probes one
/// power-of-two array that is sized from the vertex count up front, so a frame
/// never reallocates here.
struct WeldTable {
    /// `keys.len() - 1`, since the table size is always a power of two.
    mask: usize,
    /// Lattice key of every occupied probe slot.
    keys: Vec<(i64, i64, i64)>,
    /// Welded vertex slot of every occupied probe slot (`u32::MAX` = empty).
    slots: Vec<u32>,
    /// Number of occupied probe slots, which is also the next welded slot id.
    filled: usize,
}

impl WeldTable {
    /// Empty table sized for `capacity` distinct keys at a 50% load factor.
    fn with_capacity(capacity: usize) -> Self {
        let size = capacity.saturating_mul(2).max(16).next_power_of_two();
        Self {
            mask: size - 1,
            keys: vec![(0, 0, 0); size],
            slots: vec![u32::MAX; size],
            filled: 0,
        }
    }

    /// FxHash-style 64-bit mix of the three lattice coordinates.
    fn hash(key: (i64, i64, i64)) -> usize {
        const PRIME: u64 = 0x517c_c1b7_2722_0a95;
        let mut mixed = (key.0 as u64).wrapping_mul(PRIME);
        mixed = (mixed ^ (key.1 as u64)).wrapping_mul(PRIME);
        mixed = (mixed ^ (key.2 as u64)).wrapping_mul(PRIME);
        // Fold the high half down: linear probing reads the low bits.
        ((mixed >> 32) ^ mixed) as usize
    }

    /// Welded slot of `key`, inserting it (as the next slot id) when new.
    ///
    /// Returns the slot and whether this call created it, so the caller can
    /// grow its parallel accumulation arrays in lockstep.
    fn slot_for(&mut self, key: (i64, i64, i64)) -> (u32, bool) {
        if (self.filled + 1) * 2 > self.keys.len() {
            self.grow();
        }

        let mut probe = Self::hash(key) & self.mask;
        loop {
            let slot = self.slots[probe];
            if slot == u32::MAX {
                let assigned = self.filled as u32;
                self.keys[probe] = key;
                self.slots[probe] = assigned;
                self.filled += 1;
                return (assigned, true);
            }
            if self.keys[probe] == key {
                return (slot, false);
            }
            probe = (probe + 1) & self.mask;
        }
    }

    /// Double the table and rehash in place.
    ///
    /// Normal welding never gets here (`with_capacity` reserves two slots per
    /// vertex), so this is the safety net that keeps `slot_for` terminating for
    /// any future caller.
    fn grow(&mut self) {
        let size = self.keys.len() * 2;
        let old_keys = std::mem::replace(&mut self.keys, vec![(0, 0, 0); size]);
        let old_slots = std::mem::replace(&mut self.slots, vec![u32::MAX; size]);
        self.mask = size - 1;

        for (key, slot) in old_keys.into_iter().zip(old_slots) {
            if slot == u32::MAX {
                continue;
            }
            let mut probe = Self::hash(key) & self.mask;
            while self.slots[probe] != u32::MAX {
                probe = (probe + 1) & self.mask;
            }
            self.keys[probe] = key;
            self.slots[probe] = slot;
        }
    }
}

/// Clamp a Taubin step factor to a stable range, replacing non-finite values.
fn sanitize_factor(value: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.clamp(-1.5, 1.5)
    } else {
        fallback
    }
}

/// One `p + factor * (mean(neighbours) - p)` Jacobi step.
fn laplacian_step(
    source: &[[f32; 3]],
    adjacency: &[Vec<u32>],
    factor: f32,
    target: &mut Vec<[f32; 3]>,
) {
    target.clear();
    target.reserve(source.len());
    let factor = f64::from(factor);

    for (i, p) in source.iter().enumerate() {
        let neighbours: &[u32] = match adjacency.get(i) {
            Some(list) => list.as_slice(),
            None => &[],
        };
        if neighbours.is_empty() {
            target.push(*p);
            continue;
        }

        let mut sum = [0.0_f64; 3];
        let mut used = 0_u32;
        for &neighbour in neighbours {
            if let Some(q) = source.get(neighbour as usize) {
                sum[0] += f64::from(q[0]);
                sum[1] += f64::from(q[1]);
                sum[2] += f64::from(q[2]);
                used += 1;
            }
        }
        if used == 0 {
            target.push(*p);
            continue;
        }

        let inv = 1.0 / f64::from(used);
        let px = f64::from(p[0]);
        let py = f64::from(p[1]);
        let pz = f64::from(p[2]);
        target.push([
            (px + factor * (sum[0] * inv - px)) as f32,
            (py + factor * (sum[1] * inv - py)) as f32,
            (pz + factor * (sum[2] * inv - pz)) as f32,
        ]);
    }
}

/// Component-wise difference.
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Cross product (an area-weighted face normal before normalization).
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Bind group layout entry for a uniform buffer.
fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Bind group layout entry for a storage buffer.
fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Bind group entry covering a whole buffer.
fn buffer_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// Decode directly from the staging view. Avoid making an additional
/// full-frame copy of the interleaved GPU payload.
pub(crate) fn map_and_read<T>(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    size: u64,
    decode: impl FnOnce(&[u8]) -> T,
) -> FluidResult<T> {
    let (sender, receiver) = mpsc::channel();
    buffer
        .slice(0..size)
        .map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });

    // Every failure path unmaps the slice first so the staging buffer is left
    // clean and reusable for the next read-back.
    match device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    }) {
        Ok(status) if status.wait_finished() => {}
        Ok(status) => {
            buffer.unmap();
            return Err(FluidError::GpuExecution(format!(
                "device poll did not complete the {size}-byte GPU read-back ({status:?})"
            )));
        }
        Err(err) => {
            buffer.unmap();
            return Err(FluidError::GpuExecution(format!(
                "device poll failed during read-back of {size} bytes: {err}"
            )));
        }
    }

    match receiver.recv() {
        Ok(Ok(())) => {}
        Ok(Err(error)) => {
            buffer.unmap();
            return Err(FluidError::GpuExecution(format!(
                "mapping {size} bytes of a GPU buffer failed: {error:?}"
            )));
        }
        Err(mpsc::RecvError) => {
            buffer.unmap();
            return Err(FluidError::GpuExecution(
                "GPU buffer mapping callback was dropped before completion".into(),
            ));
        }
    }

    let view = match buffer.slice(0..size).get_mapped_range() {
        Ok(view) => view,
        Err(err) => {
            buffer.unmap();
            return Err(FluidError::GpuExecution(format!(
                "mapped range access failed: {err}"
            )));
        }
    };
    let bytes = decode(&view);
    drop(view);
    buffer.unmap();
    Ok(bytes)
}

/// Convert an item count into a checked 2D dispatch size `(x, y)`.
///
/// Both meshing shaders linearize a 2D dispatch as
/// `gid.x + gid.y * (num_workgroups.x * WORKGROUP_SIZE)`, so a pass wider than
/// the device's per-dimension workgroup limit is split over Y rather than being
/// rejected. Returns a message naming `what` when even `limit x limit`
/// workgroups cannot cover `items`.
fn check_workgroups_2d(items: u64, what: &str, max_workgroups: u32) -> Result<(u32, u32), String> {
    let groups = items.div_ceil(u64::from(WORKGROUP_SIZE)).max(1);
    let lim = u64::from(max_workgroups.max(1));
    if groups <= lim {
        return Ok((groups as u32, 1));
    }
    let y = groups.div_ceil(lim);
    if y > lim {
        return Err(format!(
            "{what} pass needs {groups} workgroups exceeding 2D device dispatch limit ({lim}x{lim})"
        ));
    }
    let x = groups.div_ceil(y);
    Ok((x as u32, y as u32))
}

/// Surface SDF bind groups cached across frames, keyed by the particle buffer.
///
/// `wgpu::Buffer` compares by value (its wgpu handle), so the mesher rebuilds
/// these two groups only when the caller passes a different particle buffer and
/// every other frame costs no bind-group creation at all.
struct CachedSurfaceGroups {
    /// The particle buffer both groups were built against.
    particles: wgpu::Buffer,
    solids: wgpu::Buffer,
    interior: wgpu::Buffer,
    /// `sdf_a` -> `sdf_b` direction (clear, splat, finalize, even smoothing).
    forward: wgpu::BindGroup,
    /// `sdf_b` -> `sdf_a` direction (odd smoothing iterations).
    reverse: wgpu::BindGroup,
    primary_drops: Option<wgpu::BindGroup>,
}

/// GPU Marching Cubes surface extractor bound to one [`DomainConfig`].
pub struct GpuMesher {
    ctx: Arc<GpuContext>,
    config: DomainConfig,
    nx: u32,
    ny: u32,
    nz: u32,
    dx: f32,
    cells: u64,
    active_capacity: u64,
    max_vertices: u64,
    max_triangles: u64,
    max_workgroups: u32,
    no_solids: wgpu::Buffer,
    volume: wgpu::Buffer,
    sdf_fixed: wgpu::Buffer,
    sdf_a: wgpu::Buffer,
    sdf_b: wgpu::Buffer,
    surf_vel: wgpu::Buffer,
    tri_table: wgpu::Buffer,
    active_cells: wgpu::Buffer,
    out_vertices: wgpu::Buffer,
    out_indices: wgpu::Buffer,
    counters: wgpu::Buffer,
    params_buf: wgpu::Buffer,
    mc_params_buf: wgpu::Buffer,
    counters_staging: wgpu::Buffer,
    /// `INDIRECT | STORAGE` workgroup counts written by `build_mc_dispatch`.
    mc_dispatch_args: wgpu::Buffer,
    readback: Option<wgpu::Buffer>,
    readback_capacity: u64,
    surface_layout: wgpu::BindGroupLayout,
    mc_layout: wgpu::BindGroupLayout,
    /// Bind group that feeds `counters` + `mc_dispatch_args` to the 1-thread
    /// dispatch builder; its buffers never change, so it is built once.
    dispatch_group: wgpu::BindGroup,
    /// Surface `clear`/`splat`/`finalize`/`smooth` groups, rebuilt only when the
    /// caller hands in a different particle buffer.
    surface_groups: Option<CachedSurfaceGroups>,
    /// Marching Cubes group over `sdf_a` (even smoothing iteration count).
    mc_field_a: Option<wgpu::BindGroup>,
    /// Marching Cubes group over `sdf_b` (odd smoothing iteration count).
    mc_field_b: Option<wgpu::BindGroup>,
    band: [u32; 4],
    page_limit: u32,
    closing: Option<[wgpu::ComputePipeline; 2]>,
    collect_drops: Option<wgpu::ComputePipeline>,
    mark_band: wgpu::ComputePipeline,
    mark_interior: wgpu::ComputePipeline,
    splat_interior: wgpu::ComputePipeline,
    reserved_bytes: u64,
    compact_band: wgpu::ComputePipeline,
    clear_pipeline: wgpu::ComputePipeline,
    accumulate_moments_pipeline: wgpu::ComputePipeline,
    finalize_moments_pipeline: wgpu::ComputePipeline,
    splat_pipeline: wgpu::ComputePipeline,
    finalize_pipeline: wgpu::ComputePipeline,
    smooth_pipeline: wgpu::ComputePipeline,
    histogram_pipeline: wgpu::ComputePipeline,
    match_pipeline: wgpu::ComputePipeline,
    cap_pipeline: wgpu::ComputePipeline,
    classify_pipeline: wgpu::ComputePipeline,
    extract_pipeline: wgpu::ComputePipeline,
    clear_rings: wgpu::ComputePipeline,
    gather_rings: wgpu::ComputePipeline,
    ring_steps: [wgpu::ComputePipeline; 2],
    dispatch_pipeline: wgpu::ComputePipeline,
}

impl GpuMesher {
    /// Create the mesher's GPU buffers and pipelines for `config`.
    ///
    /// Returns [`FluidError::MemoryBudgetExceeded`] when the SDF, cell, mesh and
    /// read-back buffers would not fit `config.memory_budget.max_vram_bytes`, and
    /// [`FluidError::InvalidConfig`] when the grid cannot be covered even by a
    /// two-dimensional dispatch.
    pub fn new(ctx: Arc<GpuContext>, mut config: DomainConfig) -> FluidResult<Self> {
        config.validate()?;
        config.memory_budget.max_vram_bytes = config.memory_budget.resolve(&ctx.summary);

        let limits = ctx.device.limits();
        let scale = config.effective_surface_scale(
            limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size),
        );
        let paged_v6 = config.liquid.v6 && scale == 2;
        config.meshing.surface_scale = scale;
        let [nx, ny, nz] = config.resolution.map(|n| n * scale);
        if nx < 2 || ny < 2 || nz < 2 {
            return Err(FluidError::InvalidConfig(format!(
                "surface extraction needs at least 2 voxels per axis (got {nx}x{ny}x{nz})"
            )));
        }

        let dx = config.voxel_size() / scale as f32;
        let device = &ctx.device;
        if limits.max_storage_buffers_per_shader_stage < 8 {
            return Err(FluidError::GpuUnavailable(format!(
                "Marching Cubes needs 8 storage buffers per compute stage, device allows {}",
                limits.max_storage_buffers_per_shader_stage
            )));
        }

        // At 2x store only 8³ pages touched by compact kernels plus one MC
        // apron. Reserve a bounded pool; report exhaustion, never silently
        // publish a cropped surface or fall back to a coarser solve.
        let allowed = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let page_pool = paged_v6.then(|| config.page_pool(allowed)).transpose()?;
        let (band, cells, active_capacity, header_bytes) = if scale == 2 {
            let [bx, by, bz] = [nx, ny, nz].map(|n| n.div_ceil(8));
            let total = bx * by * bz;
            let cap = page_pool.map_or_else(
                || config.surface_pages() as u32,
                |(limit, _)| limit.min(pages::INITIAL_PAGES),
            );
            let pool = (u64::from(cap) + 1) * 512;
            (
                [bx, by, total, cap],
                pool,
                pool,
                u64::from(1 + total + cap) * 4,
            )
        } else {
            let n = u64::from(nx) * u64::from(ny) * u64::from(nz);
            let m = u64::from(nx - 1) * u64::from(ny - 1) * u64::from(nz - 1);
            ([0; 4], n, m, 0)
        };
        let max_vertices = u64::from(config.meshing.max_vertices);
        let max_triangles = u64::from(config.meshing.max_triangles);
        let max_workgroups = limits.max_compute_workgroups_per_dimension.max(1);

        // The surface passes linearize `gid.y * (num_workgroups.x * WORKGROUP_SIZE)`,
        // so a grid wider than one dispatch dimension is split over Y: 208^3 to
        // 512^3 resolutions build and mesh cleanly instead of being rejected by
        // the obsolete one-dimensional workgroup check.
        check_workgroups_2d(cells, "surface SDF", max_workgroups)
            .map_err(FluidError::InvalidConfig)?;

        let sdf_fixed_bytes = header_bytes + cells * SDF_FIXED_STRIDE;
        let sdf_scalar_bytes = cells * SDF_SCALAR_STRIDE;
        let surf_vel_bytes = cells * SURF_VEL_STRIDE;
        // The inactive ping-pong SDF is dead by MC classification. Reuse
        // it when a logical cell address + case mask fit in one word.
        // V6 can always reuse it: the fourth word per edge triplet is
        // free to store the mask, leaving all 32 bits for the address.
        let reuse_field = paged_v6 || u64::from(nx) * u64::from(ny) * u64::from(nz) <= 1 << 24;
        let active_bytes = if reuse_field {
            0
        } else {
            active_capacity * ACTIVE_CELL_STRIDE
        };
        let record_floor = if paged_v6 {
            pages::DROP_WINDOW
        } else if config.liquid.v6 {
            // The dense estimate includes 8 bytes per sample for active
            // cells; at small resolutions that list aliases the SDF.
            pages::DROP_WINDOW.min((cells / 8).max(2))
        } else {
            0
        };
        let overflow = |what: &str| {
            FluidError::InvalidConfig(format!("mesher {what} byte size overflows u64"))
        };
        let vertex_bytes = max_vertices
            .max(record_floor)
            .checked_mul(VERTEX_STRIDE)
            .ok_or_else(|| overflow("vertex buffer"))?;
        let index_bytes = max_triangles
            .checked_mul(3)
            .and_then(|n| n.checked_mul(INDEX_STRIDE))
            .ok_or_else(|| overflow("index buffer"))?;
        let tri_table_bytes = TRI_TABLE_ENTRIES * size_of::<i32>() as u64;
        let readback_bytes = vertex_bytes
            .checked_add(index_bytes)
            .ok_or_else(|| overflow("read-back staging buffer"))?;
        let double_scalar_bytes = sdf_scalar_bytes
            .checked_mul(2)
            .ok_or_else(|| overflow("surface field buffers"))?;
        let total_bytes = [
            sdf_fixed_bytes,
            VOLUME_BYTES,
            16,
            double_scalar_bytes,
            surf_vel_bytes,
            active_bytes,
            vertex_bytes,
            index_bytes,
            tri_table_bytes,
            COUNTERS_BYTES,
            DISPATCH_ARGS_BYTES,
            2 * size_of::<GpuSurfaceParams>() as u64,
            SUMMARY_BYTES,
            readback_bytes,
        ]
        .into_iter()
        .try_fold(0u64, |acc, value| acc.checked_add(value))
        .ok_or_else(|| overflow("allocation plan"))?;

        let budget_bytes = config.memory_budget.max_vram_bytes;
        if total_bytes > budget_bytes {
            return Err(FluidError::MemoryBudgetExceeded {
                requested_bytes: total_bytes,
                budget_bytes,
                context: format!("surface meshing {nx}x{ny}x{nz}"),
            });
        }

        let bindings: [(&'static str, u64); 8] = [
            ("SDF accumulation buffer", sdf_fixed_bytes),
            ("SDF field buffer", sdf_scalar_bytes),
            ("surface velocity buffer", surf_vel_bytes),
            ("active cell buffer", active_bytes),
            ("mesh vertex buffer", vertex_bytes),
            ("mesh index buffer", index_bytes),
            ("triangle table buffer", tri_table_bytes),
            ("read-back staging buffer", readback_bytes),
        ];
        for (kind, needed) in bindings {
            if needed > limits.max_storage_buffer_binding_size {
                return Err(FluidError::BufferOverflow {
                    kind,
                    needed,
                    capacity: limits.max_storage_buffer_binding_size,
                });
            }
            if needed > limits.max_buffer_size {
                return Err(FluidError::BufferOverflow {
                    kind,
                    needed,
                    capacity: limits.max_buffer_size,
                });
            }
        }

        let storage_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let make_buffer = |label: &'static str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(4),
                usage,
                mapped_at_creation: false,
            })
        };

        let no_solids = make_buffer("fluid-mesher-no-solids", 16, storage_usage);
        let volume = make_buffer("fluid-mesher-volume", VOLUME_BYTES, storage_usage);
        let sdf_fixed = make_buffer("fluid-mesher-sdf-fixed", sdf_fixed_bytes, storage_usage);
        let sdf_a = make_buffer("fluid-mesher-sdf-a", sdf_scalar_bytes, storage_usage);
        let sdf_b = make_buffer("fluid-mesher-sdf-b", sdf_scalar_bytes, storage_usage);
        let surf_vel = make_buffer(
            "fluid-mesher-surface-velocity",
            surf_vel_bytes,
            storage_usage,
        );
        let tri_table = make_buffer(
            "fluid-mesher-triangle-table",
            tri_table_bytes,
            storage_usage,
        );
        let active_cells = if reuse_field {
            if config.meshing.sdf_smoothing_iters.is_multiple_of(2) {
                sdf_b.clone()
            } else {
                sdf_a.clone()
            }
        } else {
            make_buffer("fluid-mesher-active-cells", active_bytes, storage_usage)
        };
        // Preflight the complete author budget above. Grow outputs only on
        // demand; a failed prefix is never published or used for smoothing.
        let max_vertices = max_vertices.min(524288);
        let max_triangles = max_triangles.min(1048576);
        let out_vertices = make_buffer(
            "fluid-mesher-vertices",
            max_vertices.max(record_floor) * VERTEX_STRIDE,
            storage_usage,
        );
        let out_indices = make_buffer(
            "fluid-mesher-indices",
            max_triangles * 3 * INDEX_STRIDE,
            storage_usage,
        );
        let counters = make_buffer("fluid-mesher-counters", COUNTERS_BYTES, storage_usage);
        // Written by `build_mc_dispatch`, then read back by the driver as the
        // argument block of `dispatch_workgroups_indirect`, all inside one pass.
        let mc_dispatch_args = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fluid-mesher-dispatch-args"),
            size: DISPATCH_ARGS_BYTES,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let params_buf = make_buffer(
            "fluid-mesher-surface-params",
            size_of::<GpuSurfaceParams>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let mc_params_buf = make_buffer(
            "fluid-mesher-marching-cubes-params",
            size_of::<GpuSurfaceParams>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let counters_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fluid-mesher-counters-readback"),
            size: SUMMARY_BYTES,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tri_table_source = crate::mc_tables::tri_table_flat();
        let tri_table_slice: &[i32] = &tri_table_source[..];
        if tri_table_slice.len() < TRI_TABLE_ENTRIES as usize {
            return Err(FluidError::InvalidState(format!(
                "Marching Cubes table has {} entries, expected {}",
                tri_table_slice.len(),
                TRI_TABLE_ENTRIES
            )));
        }
        ctx.queue
            .write_buffer(&tri_table, 0, bytemuck::cast_slice(tri_table_slice));
        ctx.queue
            .write_buffer(&counters, 0, bytes_of(&GpuCounters::default()));
        // One legal workgroup until the first `build_mc_dispatch` overwrites it.
        ctx.queue.write_buffer(
            &mc_dispatch_args,
            0,
            bytes_of(&GpuDispatchArgs {
                x: 1,
                y: 1,
                z: 1,
                _pad: 0,
            }),
        );

        let surface_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid-mesher-surface-layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, true),
                storage_entry(8, true),
            ],
        });
        let mc_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid-mesher-marching-cubes-layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, false),
                storage_entry(8, false),
            ],
        });

        let dispatch_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid-mesher-dispatch-layout"),
            entries: &[
                storage_entry(0, false),
                storage_entry(1, false),
                storage_entry(2, true),
            ],
        });

        let surface_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("surface_sdf.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/surface_sdf.wgsl").into()),
        });
        let mc_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("marching_cubes.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/marching_cubes.wgsl").into()),
        });
        let filter_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mc_filter.wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::shaders::MC_FILTER.into()),
        });
        let dispatch_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mc_dispatch.wgsl"),
            source: wgpu::ShaderSource::Wgsl(MC_DISPATCH_WGSL.into()),
        });

        let surface_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("fluid-mesher-surface-pipeline-layout"),
                bind_group_layouts: &[Some(&surface_layout)],
                immediate_size: 0,
            });
        let mc_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid-mesher-marching-cubes-pipeline-layout"),
            bind_group_layouts: &[Some(&mc_layout)],
            immediate_size: 0,
        });
        let dispatch_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("fluid-mesher-dispatch-pipeline-layout"),
                bind_group_layouts: &[Some(&dispatch_layout)],
                immediate_size: 0,
            });

        let make_pipeline = |label: &'static str,
                             layout: &wgpu::PipelineLayout,
                             module: &wgpu::ShaderModule,
                             entry: &'static str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        let clear_pipeline = make_pipeline(
            "fluid-mesher-clear-surface",
            &surface_pipeline_layout,
            &surface_module,
            "clear_surface",
        );
        let accumulate_moments_pipeline = make_pipeline(
            "fluid-mesher-accumulate-moments",
            &surface_pipeline_layout,
            &surface_module,
            "accumulate_moments",
        );
        let finalize_moments_pipeline = make_pipeline(
            "fluid-mesher-finalize-moments",
            &surface_pipeline_layout,
            &surface_module,
            "finalize_moments",
        );
        let splat_pipeline = make_pipeline(
            "fluid-mesher-splat-particles",
            &surface_pipeline_layout,
            &surface_module,
            "splat_particles_sdf",
        );
        let finalize_pipeline = make_pipeline(
            "fluid-mesher-finalize-sdf",
            &surface_pipeline_layout,
            &surface_module,
            "finalize_sdf",
        );
        let smooth_pipeline = make_pipeline(
            "fluid-mesher-smooth-sdf",
            &surface_pipeline_layout,
            &surface_module,
            if scale == 2 {
                "smooth_page"
            } else {
                "smooth_sdf_narrow_band"
            },
        );
        let field_pass =
            |entry| make_pipeline(entry, &surface_pipeline_layout, &surface_module, entry);
        let mark_band = field_pass("mark_surface_band");
        let mark_interior = field_pass("mark_interior");
        let splat_interior = field_pass("splat_interior");
        let compact_band = field_pass("compact_surface_band");
        let closing = (config.liquid.v6 && config.meshing.effective_closing_iters() > 0)
            .then(|| [field_pass("dilate_sdf"), field_pass("erode_sdf")]);
        let collect_drops = config.liquid.v6.then(|| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("ballistic primary water"),
                layout: None,
                module: &surface_module,
                entry_point: Some("collect_primary_drops"),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        let histogram_pipeline = field_pass("volume_histogram");
        let match_pipeline = field_pass("match_volume");
        let cap_pipeline = field_pass("apply_volume_and_solids");
        let classify_pipeline = make_pipeline(
            "fluid-mesher-classify-cells",
            &mc_pipeline_layout,
            &mc_module,
            "classify_active_cells",
        );
        let extract_pipeline = make_pipeline(
            "fluid-mesher-extract-triangles",
            &mc_pipeline_layout,
            &mc_module,
            "extract_triangles",
        );
        let filter = |entry| make_pipeline(entry, &mc_pipeline_layout, &filter_module, entry);
        let clear_rings = filter("clear_rings");
        let gather_rings = filter("gather_rings");
        let ring_steps = [filter("shrink_rings"), filter("expand_rings")];
        let dispatch_pipeline = make_pipeline(
            "fluid-mesher-build-mc-dispatch",
            &dispatch_pipeline_layout,
            &dispatch_module,
            "build_mc_dispatch",
        );

        let dispatch_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid-mesher-dispatch"),
            layout: &dispatch_layout,
            entries: &[
                buffer_entry(0, &counters),
                buffer_entry(1, &mc_dispatch_args),
                buffer_entry(2, &active_cells),
            ],
        });

        Ok(Self {
            ctx,
            config,
            nx,
            ny,
            nz,
            dx,
            cells,
            active_capacity,
            max_vertices,
            max_triangles,
            max_workgroups,
            sdf_fixed,
            no_solids,
            volume,
            sdf_a,
            sdf_b,
            surf_vel,
            tri_table,
            active_cells,
            out_vertices,
            out_indices,
            counters,
            params_buf,
            mc_params_buf,
            counters_staging,
            mc_dispatch_args,
            readback: None,
            readback_capacity: 0,
            surface_layout,
            mc_layout,
            dispatch_group,
            surface_groups: None,
            mc_field_a: None,
            mc_field_b: None,
            band,
            mark_band,
            mark_interior,
            splat_interior,
            page_limit: page_pool.map_or(0, |(limit, _)| limit),
            reserved_bytes: page_pool.map_or(total_bytes, |(_, peak)| peak),
            closing,
            collect_drops,
            compact_band,
            clear_pipeline,
            accumulate_moments_pipeline,
            finalize_moments_pipeline,
            splat_pipeline,
            finalize_pipeline,
            smooth_pipeline,
            histogram_pipeline,
            match_pipeline,
            cap_pipeline,
            classify_pipeline,
            extract_pipeline,
            clear_rings,
            gather_rings,
            ring_steps,
            dispatch_pipeline,
        })
    }
    /// Shift the mesher grid origin and bounds without reallocating GPU buffers.
    pub fn set_domain_bounds(&mut self, domain_min: [f32; 3], domain_max: [f32; 3]) {
        self.config.domain_min = domain_min;
        self.config.domain_max = domain_max;
    }
    /// Allocator plan including the largest permitted staging readback.
    pub fn reserved_bytes(&self) -> u64 {
        self.reserved_bytes
    }
    /// Bytes of persistent wgpu buffers actually allocated, including
    /// the current staging high-water mark, excluding driver overhead.
    pub fn live_buffer_bytes(&self) -> u64 {
        [
            &self.no_solids,
            &self.volume,
            &self.sdf_fixed,
            &self.sdf_a,
            &self.sdf_b,
            &self.surf_vel,
            &self.tri_table,
            &self.out_vertices,
            &self.out_indices,
            &self.counters,
            &self.params_buf,
            &self.mc_params_buf,
            &self.counters_staging,
            &self.mc_dispatch_args,
        ]
        .into_iter()
        .map(wgpu::Buffer::size)
        .sum::<u64>()
            + self.readback.as_ref().map_or(0, wgpu::Buffer::size)
            + if self.active_cells == self.sdf_a || self.active_cells == self.sdf_b {
                0
            } else {
                self.active_cells.size()
            }
    }
    /// The configuration this mesher was built for.
    #[must_use]
    pub fn config(&self) -> &DomainConfig {
        &self.config
    }

    /// Extract the isosurface of `particles_buf` (holding `particle_count`
    /// [`GpuParticle`] elements) into a CPU [`FluidMesh`].
    ///
    /// The entire GPU pipeline - SDF clear, particle splat, finalize, `N`
    /// smoothing iterations, cell classification, dispatch building and indirect
    /// triangle extraction - is recorded into **one `CommandEncoder` and one
    /// `queue.submit()`**. The CPU never waits between classification and
    /// extraction, because the GPU sizes that dispatch itself from
    /// `counters[2]`; one 68-byte summary read-back then decides how many mesh
    /// bytes to fetch, and a second submit copies exactly those bytes into the
    /// reused staging buffer.
    ///
    /// `particle_count == 0` returns an empty mesh in O(1) without touching the
    /// GPU. Vertex and triangle buffer exhaustion never faults: the counter
    /// overflow flags are reported on the mesh and the readable prefix is
    /// returned. Only a particle buffer smaller than `particle_count`, a stalled
    /// GPU mapping, or an exhausted active-cell list returns an error.
    pub fn extract(
        &mut self,
        particles_buf: &wgpu::Buffer,
        particle_count: u32,
    ) -> FluidResult<FluidMesh> {
        self.extract_with_solids(
            particles_buf,
            particle_count,
            &self.no_solids.clone(),
            None,
            &[],
            false,
        )
    }

    pub(crate) fn staging(&self) -> Option<&wgpu::Buffer> {
        self.readback.as_ref()
    }
    pub(crate) fn empty_obstacles(&self) -> wgpu::Buffer {
        self.no_solids.clone()
    }

    pub(crate) fn extract_with_solids(
        &mut self,
        particles_buf: &wgpu::Buffer,
        particle_count: u32,
        solids: &wgpu::Buffer,
        interior: Option<&wgpu::Buffer>,
        shapes: &[(&ColliderShape, ColliderPose)],
        canonical: bool,
    ) -> FluidResult<FluidMesh> {
        self.extract_with_solids_parts(
            particles_buf,
            particle_count,
            solids,
            interior,
            shapes,
            canonical,
        )?
        .into_expanded(&DomainTransform::identity())
    }

    pub(crate) fn extract_with_solids_parts(
        &mut self,
        particles_buf: &wgpu::Buffer,
        particle_count: u32,
        solids: &wgpu::Buffer,
        interior: Option<&wgpu::Buffer>,
        shapes: &[(&ColliderShape, ColliderPose)],
        canonical: bool,
    ) -> FluidResult<ExtractedFluidMesh> {
        let started = Instant::now();

        if (particle_count == 0 && interior.is_none()) || !self.config.meshing.enabled {
            return Ok(ExtractedFluidMesh {
                mesh: FluidMesh::default(),
                ballistic_spheres: Vec::new(),
            });
        }

        let particle_bytes = u64::from(particle_count) * PARTICLE_STRIDE;
        if particles_buf.size() < particle_bytes {
            return Err(FluidError::InvalidState(format!(
                "particle buffer holds {} bytes but {particle_count} particles need {particle_bytes}",
                particles_buf.size()
            )));
        }

        let surface_params = self.surface_params(particle_count);
        let marching_cubes_params = self.mc_params();
        self.ctx
            .queue
            .write_buffer(&self.params_buf, 0, bytes_of(&surface_params));
        self.ctx
            .queue
            .write_buffer(&self.mc_params_buf, 0, bytes_of(&marching_cubes_params));
        self.ctx
            .queue
            .write_buffer(&self.counters, 0, bytes_of(&GpuCounters::default()));

        let cell_groups = self.check_workgroups_2d(self.cells, "surface SDF")?;
        let splat_groups = self.check_workgroups_2d(u64::from(particle_count), "particle splat")?;
        let classify_groups =
            self.check_workgroups_2d(self.active_capacity, "cell classification")?;

        let interior_groups = interior
            .map(|buf| self.check_workgroups_2d(buf.size() / 16, "MAC interior"))
            .transpose()?;
        let interior = interior.cloned().unwrap_or_else(|| self.no_solids.clone());
        self.ensure_bind_groups(particles_buf, solids, &interior);
        let Some(surface_groups) = self.surface_groups.as_ref() else {
            return Err(FluidError::InvalidState(
                "surface bind groups were not created".into(),
            ));
        };
        let smooth_iters = self.config.meshing.sdf_smoothing_iters;
        let closing_iters = if self.closing.is_some() {
            self.config.meshing.effective_closing_iters()
        } else {
            0
        };
        // An even iteration count leaves the final field in `sdf_a`, an odd one
        // in `sdf_b` (the classifier and the extractor read the same buffer).
        let mc_field = if smooth_iters.is_multiple_of(2) {
            self.mc_field_a.as_ref()
        } else {
            self.mc_field_b.as_ref()
        };
        let Some(mc_field) = mc_field else {
            return Err(FluidError::InvalidState(
                "marching cubes bind group was not created".into(),
            ));
        };

        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fluid-mesher"),
            });
        encoder.clear_buffer(&self.volume, 0, None);
        if self.band[2] > 0 {
            encoder.clear_buffer(&self.sdf_fixed, 0, Some(u64::from(1 + self.band[2]) * 4));
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fluid-mesher"),
                timestamp_writes: None,
            });

            if let Some((x, y)) = interior_groups {
                pass.set_pipeline(&self.mark_interior);
                pass.set_bind_group(0, &surface_groups.forward, &[]);
                pass.dispatch_workgroups(x, y, 1);
            }
            if self.band[2] > 0 {
                pass.set_pipeline(&self.mark_band);
                pass.set_bind_group(0, &surface_groups.forward, &[]);
                pass.dispatch_workgroups(splat_groups.0, splat_groups.1, 1);
                let pages = self.check_workgroups_2d(u64::from(self.band[2]), "surface pages")?;
                pass.set_pipeline(&self.compact_band);
                pass.dispatch_workgroups(pages.0, pages.1, 1);
            }
            pass.set_pipeline(&self.clear_pipeline);
            pass.set_bind_group(0, &surface_groups.forward, &[]);
            pass.dispatch_workgroups(cell_groups.0, cell_groups.1, 1);

            if self.config.meshing.anisotropic && self.config.meshing.anisotropic_kr > 1.01 {
                pass.set_pipeline(&self.accumulate_moments_pipeline);
                pass.set_bind_group(0, &surface_groups.forward, &[]);
                pass.dispatch_workgroups(splat_groups.0, splat_groups.1, 1);

                pass.set_pipeline(&self.finalize_moments_pipeline);
                pass.set_bind_group(0, &surface_groups.forward, &[]);
                pass.dispatch_workgroups(cell_groups.0, cell_groups.1, 1);
            }

            pass.set_pipeline(&self.splat_pipeline);
            pass.set_bind_group(0, &surface_groups.forward, &[]);
            pass.dispatch_workgroups(splat_groups.0, splat_groups.1, 1);

            if let Some((x, y)) = interior_groups {
                pass.set_pipeline(&self.splat_interior);
                pass.dispatch_workgroups(x, y, 1);
            }
            pass.set_pipeline(&self.finalize_pipeline);
            pass.set_bind_group(0, &surface_groups.forward, &[]);
            pass.dispatch_workgroups(cell_groups.0, cell_groups.1, 1);

            if smooth_iters > 0 || closing_iters > 0 {
                let smoothing = if smooth_iters == 0 || self.band[2] == 0 {
                    cell_groups
                } else {
                    self.check_workgroups_2d(
                        (u64::from(self.band[3]) + 1) * u64::from(WORKGROUP_SIZE),
                        "curvature tiles",
                    )?
                };
                let mut reversed = false;
                if let Some([dilate, _]) = &self.closing {
                    for _ in 0..closing_iters {
                        pass.set_pipeline(dilate);
                        pass.set_bind_group(
                            0,
                            if reversed {
                                &surface_groups.reverse
                            } else {
                                &surface_groups.forward
                            },
                            &[],
                        );
                        pass.dispatch_workgroups(cell_groups.0, cell_groups.1, 1);
                        reversed = !reversed;
                    }
                }
                if smooth_iters > 0 {
                    for _ in 0..smooth_iters {
                        pass.set_pipeline(&self.smooth_pipeline);
                        pass.set_bind_group(
                            0,
                            if reversed {
                                &surface_groups.reverse
                            } else {
                                &surface_groups.forward
                            },
                            &[],
                        );
                        pass.dispatch_workgroups(smoothing.0, smoothing.1, 1);
                        reversed = !reversed;
                    }
                }
                if let Some([_, erode]) = &self.closing {
                    for _ in 0..closing_iters {
                        pass.set_pipeline(erode);
                        pass.set_bind_group(
                            0,
                            if reversed {
                                &surface_groups.reverse
                            } else {
                                &surface_groups.forward
                            },
                            &[],
                        );
                        pass.dispatch_workgroups(cell_groups.0, cell_groups.1, 1);
                        reversed = !reversed;
                    }
                }
                debug_assert_eq!(reversed, !smooth_iters.is_multiple_of(2));
            }

            let field = if smooth_iters.is_multiple_of(2) {
                &surface_groups.forward
            } else {
                &surface_groups.reverse
            };
            pass.set_pipeline(&self.histogram_pipeline);
            pass.set_bind_group(0, field, &[]);
            pass.dispatch_workgroups(cell_groups.0, cell_groups.1, 1);
            pass.set_pipeline(&self.match_pipeline);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_pipeline(&self.cap_pipeline);
            pass.dispatch_workgroups(cell_groups.0, cell_groups.1, 1);

            pass.set_pipeline(&self.classify_pipeline);
            pass.set_bind_group(0, mc_field, &[]);
            pass.dispatch_workgroups(classify_groups.0, classify_groups.1, 1);

            // 1 thread turns `counters[2]` into the indirect argument block, then
            // the extractor is launched straight from that block: the pass runs
            // through on the GPU without a single CPU wait.
            pass.set_pipeline(&self.dispatch_pipeline);
            pass.set_bind_group(0, &self.dispatch_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);

            pass.set_pipeline(&self.extract_pipeline);
            pass.set_bind_group(0, mc_field, &[]);
            pass.dispatch_workgroups_indirect(&self.mc_dispatch_args, 0);

            if self.config.meshing.taubin_iters > 0 {
                pass.set_pipeline(&self.clear_rings);
                pass.dispatch_workgroups_indirect(&self.mc_dispatch_args, 0);
                for _ in 0..self.config.meshing.taubin_iters {
                    for step in &self.ring_steps {
                        pass.set_pipeline(&self.gather_rings);
                        pass.dispatch_workgroups_indirect(&self.mc_dispatch_args, 0);
                        pass.set_pipeline(step);
                        pass.dispatch_workgroups_indirect(&self.mc_dispatch_args, 0);
                    }
                }
            }
            if let (Some(kernel), Some(bind)) = (&self.collect_drops, &surface_groups.primary_drops)
            {
                pass.set_pipeline(kernel);
                pass.set_bind_group(0, bind, &[]);
                pass.dispatch_workgroups(splat_groups.0, splat_groups.1, 1);
            }
        }
        encoder.copy_buffer_to_buffer(&self.counters, 0, &self.counters_staging, 0, COUNTERS_BYTES);
        encoder.copy_buffer_to_buffer(
            &self.volume,
            512 * 4,
            &self.counters_staging,
            COUNTERS_BYTES,
            SUMMARY_BYTES - COUNTERS_BYTES,
        );
        self.ctx.queue.submit(Some(encoder.finish()));

        // The only counter read-back of the frame: 68 bytes carry the active
        // cell, vertex and triangle counts together.
        let (extracted, rest_volume, support) = self.read_counters()?;
        if extracted.overflow_flags & COUNTER_PAGE_OVERFLOW != 0 {
            if self.page_limit > 0 {
                self.grow_pages(extracted.active_brick_count)?;
                let mut retry = self.extract_with_solids_parts(
                    particles_buf,
                    particle_count,
                    solids,
                    interior_groups.map(|_| &interior),
                    shapes,
                    canonical,
                )?;
                retry.mesh.extract_ms = started.elapsed().as_secs_f64() * 1000.;
                return Ok(retry);
            }
            return Err(FluidError::InvalidConfig(format!(
                "surface band exceeded {} pages: tighten domain bounds or raise the particle/memory budget",
                self.band[3]
            )));
        }
        if extracted.overflow_flags & COUNTER_ACTIVE_OVERFLOW != 0 {
            return Err(FluidError::BufferOverflow {
                kind: "marching cubes active cells",
                needed: u64::from(extracted.active_cell_count),
                capacity: self.active_capacity,
            });
        }
        let active_limit = u32::try_from(self.active_capacity).unwrap_or(u32::MAX);
        let active_cells = extracted.active_cell_count.min(active_limit);
        let drop_count = u64::from(extracted.whitewater_count);
        if active_cells == 0 && drop_count == 0 {
            return Ok(ExtractedFluidMesh {
                mesh: FluidMesh {
                    active_cells: 0,
                    extract_ms: started.elapsed().as_secs_f64() * 1000.0,
                    ..FluidMesh::default()
                },
                ballistic_spheres: Vec::new(),
            });
        }

        let vertex_overflow = extracted.overflow_flags & COUNTER_VERTEX_OVERFLOW != 0;
        let triangle_overflow = extracted.overflow_flags & COUNTER_TRIANGLE_OVERFLOW != 0;

        let cap = self.config.meshing;
        if (vertex_overflow && self.max_vertices < u64::from(cap.max_vertices))
            || (triangle_overflow && self.max_triangles < u64::from(cap.max_triangles))
        {
            self.surface_groups = None;
            self.mc_field_a = None;
            self.mc_field_b = None;
            self.max_vertices = u64::from(cap.max_vertices);
            self.max_triangles = u64::from(cap.max_triangles);
            let output = |label, size| {
                self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                })
            };
            let vertex_bytes = self
                .out_vertices
                .size()
                .max(self.max_vertices * VERTEX_STRIDE);
            if self.config.liquid.v6 {
                self.out_vertices.destroy();
                self.out_indices.destroy();
            }
            self.out_vertices = output("full MC vertices", vertex_bytes);
            self.out_indices = output("full MC indices", self.max_triangles * 3 * INDEX_STRIDE);
            let mut retry = self.extract_with_solids_parts(
                particles_buf,
                particle_count,
                solids,
                interior_groups.map(|_| &interior),
                shapes,
                canonical,
            )?;
            retry.mesh.extract_ms = started.elapsed().as_secs_f64() * 1000.;
            return Ok(retry);
        }

        let vertex_count = u64::from(extracted.vertex_count).min(self.max_vertices);
        let triangle_count = u64::from(extracted.triangle_count).min(self.max_triangles);

        // Record pressure is not mesh overflow: many parcels can become
        // one shell. Discard the unordered prefix and replay just collection
        // in bounded ranges after reading the MC output.
        let replay = vertex_count * VERTEX_STRIDE + drop_count * DROP_STRIDE
            > self.out_vertices.size()
            || (vertex_overflow && drop_count != 0);
        if drop_count == 0 && (vertex_count == 0 || triangle_count == 0) {
            return Ok(ExtractedFluidMesh {
                mesh: FluidMesh {
                    active_cells,
                    vertex_overflow,
                    triangle_overflow,
                    extract_ms: started.elapsed().as_secs_f64() * 1000.0,
                    ..FluidMesh::default()
                },
                ballistic_spheres: Vec::new(),
            });
        }

        let packed = if replay { 0 } else { drop_count };
        let vertex_read_bytes = vertex_count * VERTEX_STRIDE + packed * DROP_STRIDE;
        let index_read_bytes = triangle_count * 3 * INDEX_STRIDE;
        let total_read_bytes = vertex_read_bytes + index_read_bytes;
        let (positions, velocities, mut near, indices, mut drops) = if total_read_bytes == 0 {
            // A drop-only frame with more records than output slots.
            Default::default()
        } else {
            let staging = self.ensure_readback(total_read_bytes)?;

            let mut encoder =
                self.ctx
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("fluid-mesher-readback"),
                    });
            encoder.copy_buffer_to_buffer(&self.out_vertices, 0, &staging, 0, vertex_read_bytes);
            if index_read_bytes > 0 {
                encoder.copy_buffer_to_buffer(
                    &self.out_indices,
                    0,
                    &staging,
                    vertex_read_bytes,
                    index_read_bytes,
                );
            }
            self.ctx.queue.submit(Some(encoder.finish()));

            map_and_read(&self.ctx.device, &staging, total_read_bytes, |raw| {
                let (vertex_data, index_data) = raw.split_at(vertex_read_bytes as usize);
                let (vertex_data, drop_data) =
                    vertex_data.split_at((vertex_count * VERTEX_STRIDE) as usize);
                let drops: Vec<DropRecord> = drop_data
                    .as_chunks::<{ size_of::<DropRecord>() }>()
                    .0
                    .iter()
                    .map(|r| pod_read_unaligned(r))
                    .collect();
                let mut positions = Vec::with_capacity(vertex_count as usize);
                let mut velocities = Vec::with_capacity(vertex_count as usize);
                let mut near = if shapes.is_empty() {
                    Vec::new()
                } else {
                    Vec::with_capacity(vertex_count as usize)
                };
                for row in vertex_data.as_chunks::<{ size_of::<IndexedVertex>() }>().0 {
                    let vertex = pod_read_unaligned::<IndexedVertex>(row);
                    let [x, y, z, contact] = vertex.pos;
                    let [u, v, w, _] = vertex.velocity;
                    positions.push([x, y, z]);
                    velocities.push([u, v, w]);
                    if !shapes.is_empty() {
                        near.push(contact > 0.0 || self.config.meshing.taubin_iters > 1);
                    }
                }
                let mut indices = bytemuck::cast_slice::<u8, u32>(index_data).to_vec();
                if vertex_overflow
                    || indices
                        .iter()
                        .copied()
                        .max()
                        .is_some_and(|i| u64::from(i) >= vertex_count)
                {
                    indices = indices
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .filter(|tri| tri.iter().all(|&i| u64::from(i) < vertex_count))
                        .flatten()
                        .copied()
                        .collect();
                }
                (positions, velocities, near, indices, drops)
            })?
        };
        if replay {
            drops = self.read_drop_windows(particle_count, drop_count as usize)?;
        }
        if !vertex_overflow && indices.len() != 3 * triangle_count as usize {
            return Err(FluidError::GpuExecution(
                "invalid indexed MC vertex reference".into(),
            ));
        }

        let mut mesh = FluidMesh {
            positions,
            normals: vec![],
            velocities,
            indices,
            active_cells,
            vertex_overflow,
            triangle_overflow,
            extract_ms: 0.0,
        };
        if canonical {
            mesh.canonicalize(&mut near);
        }
        // Same guard as mc_filter.wgsl: four atomic words per vertex,
        // or an incomplete MC surface that cannot be processed in situ.
        if vertex_overflow || triangle_overflow || vertex_count * 16 > self.sdf_fixed.size() {
            mesh.smooth_indexed(self.config.meshing.taubin_iters);
        }
        if triangle_overflow || vertex_overflow {
            mesh.recompute_normals();
        } else {
            mesh.finish_surface(rest_volume, self.dx, shapes, &near);
        }
        if self.config.liquid.v6 && !shapes.is_empty() {
            self.keep_pane_side(&mut mesh, support, shapes);
        }
        if self.config.meshing.cull_interior_cavities
            && !mesh.is_empty()
            && !mesh.vertex_overflow
            && !mesh.triangle_overflow
        {
            mesh.cull_interior_cavities();
        }
        if self.config.meshing.simplify_error_voxels > 0.0
            && !mesh.is_empty()
            && !mesh.vertex_overflow
            && !mesh.triangle_overflow
        {
            mesh.simplify_absolute(self.config.meshing.simplify_error_voxels * self.dx)?;
        }
        let ballistic_spheres = droplets::collect(
            &mut mesh,
            &drops,
            cap.max_vertices,
            cap.max_triangles,
            shapes,
        )?;
        mesh.extract_ms = started.elapsed().as_secs_f64() * 1000.0;
        Ok(ExtractedFluidMesh {
            mesh,
            ballistic_spheres,
        })
    }

    /// A subvoxel slab can be thinner than the final smoothing shift.
    /// Use a separating plane only if the entire particle + grid interior
    /// box is on one side. Two-sided flow retains the normal contact solve.
    fn keep_pane_side(
        &self,
        mesh: &mut FluidMesh,
        support: [f32; 6],
        shapes: &[(&ColliderShape, ColliderPose)],
    ) {
        let origin = Vec3::from(self.config.domain_min);
        let dims = Vec3::new(self.nx as f32, self.ny as f32, self.nz as f32);
        let hi = origin + Vec3::from_slice(&support) * self.dx;
        let lo = origin + (dims - Vec3::from_slice(&support[3..])) * self.dx;
        if !lo.cmple(hi).all() {
            return;
        }
        let center = 0.5 * (hi + lo);
        let extent = 0.5 * (hi - lo);
        let mut changed = false;
        for &(shape, pose) in shapes {
            let ColliderShape::Box {
                center: local,
                half_extents,
            } = shape
            else {
                continue;
            };
            let wall = pose.world(Vec3::from(*local));
            let half = Vec3::from(*half_extents);
            for (k, axis) in [Vec3::X, Vec3::Y, Vec3::Z].into_iter().enumerate() {
                if half[k] >= self.dx {
                    continue;
                }
                let n = pose.rotation * axis;
                let side = (center - wall).dot(n);
                if side.abs() - extent.dot(n.abs()) < half[k] {
                    continue;
                }
                let normal = n * side.signum();
                for p in &mut mesh.positions {
                    let point = Vec3::from(*p);
                    let offset = point - wall;
                    let signed = offset.dot(normal) - half[k];
                    if signed >= 0.0 {
                        continue;
                    }
                    let q = pose.rotation.conjugate() * offset;
                    let a = (k + 1) % 3;
                    let b = (k + 2) % 3;
                    if q[a].abs() <= half[a] + self.dx && q[b].abs() <= half[b] + self.dx {
                        *p = (point + normal * (0.025 * self.dx - signed)).to_array();
                        changed = true;
                    }
                }
            }
        }
        if changed {
            mesh.recompute_normals();
        }
    }

    /// The particle buffer need only have STORAGE usage. The MC output
    /// and staging buffers are now free; each replay slot corresponds to
    /// one particle ID, so scheduling cannot duplicate or skip a parcel.
    fn read_drop_windows(
        &mut self,
        particle_count: u32,
        count: usize,
    ) -> FluidResult<Vec<DropRecord>> {
        let window = (self.out_vertices.size() / DROP_STRIDE) as u32;
        let staging = self.ensure_readback(u64::from(window.min(particle_count)) * DROP_STRIDE)?;
        let Some((pipeline, group)) = self.collect_drops.as_ref().zip(
            self.surface_groups
                .as_ref()
                .and_then(|g| g.primary_drops.as_ref()),
        ) else {
            return Err(FluidError::InvalidState(
                "ballistic record pipeline missing".into(),
            ));
        };
        let mut records = Vec::with_capacity(count);
        for first in (0..particle_count).step_by(window as usize) {
            let len = window.min(particle_count - first);
            let mut params = self.surface_params(len);
            params.caps[0] = 2;
            params.band[0] = first;
            self.ctx
                .queue
                .write_buffer(&self.params_buf, 0, bytes_of(&params));
            let groups = self.check_workgroups_2d(u64::from(len), "drop record window")?;
            let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, group, &[]);
                pass.dispatch_workgroups(groups.0, groups.1, 1);
            }
            let bytes = u64::from(len) * DROP_STRIDE;
            encoder.copy_buffer_to_buffer(&self.out_vertices, 0, &staging, 0, bytes);
            self.ctx.queue.submit(Some(encoder.finish()));
            map_and_read(&self.ctx.device, &staging, bytes, |raw| {
                records.extend(
                    raw.as_chunks::<{ size_of::<DropRecord>() }>()
                        .0
                        .iter()
                        .map(|r| pod_read_unaligned::<DropRecord>(r))
                        .filter(|p| p.pos[3] > 0.),
                );
            })?;
            if records.len() == count {
                break;
            }
        }
        if records.len() != count {
            return Err(FluidError::GpuExecution(
                "ballistic record count changed during replay".into(),
            ));
        }
        Ok(records)
    }

    /// Uniform block for `surface_sdf.wgsl`.
    fn surface_params(&self, particle_count: u32) -> GpuSurfaceParams {
        GpuSurfaceParams {
            band: self.band,
            grid_dims: [self.nx, self.ny, self.nz, particle_count],
            domain_min_dx: [
                self.config.domain_min[0],
                self.config.domain_min[1],
                self.config.domain_min[2],
                self.dx,
            ],
            kernel: [
                // Half-pitch samples need overlap even at low PPC. Keep
                // the support smaller in *physical* units than the base grid.
                if self.band[2] > 0 {
                    (self.config.meshing.particle_radius_voxels * 1.82).min(3.0)
                } else {
                    self.config.meshing.particle_radius_voxels
                },
                self.config.meshing.iso_level,
                self.config.meshing.anisotropic_kr,
                1.0,
            ],
            caps: [
                u32::from(self.config.liquid.v6),
                self.config.meshing.sdf_smoothing_iters,
                // Low bit enables PCA. Upper bits give the fixed-point
                // velocity unit (1 m/s at the default speed limit).
                u32::from(self.config.meshing.anisotropic)
                    | (((self.config.max_speed / 64.).ceil() as u32) << 1),
                (self.config.liquid.rest_density * 100.0)
                    .round()
                    .clamp(100.0, 1.0e8) as u32,
            ],
        }
    }

    /// Uniform block for `marching_cubes.wgsl` (same 80-byte struct, other use).
    fn mc_params(&self) -> GpuSurfaceParams {
        GpuSurfaceParams {
            band: self.band,
            grid_dims: [
                self.nx,
                self.ny,
                self.nz,
                u32::try_from(self.active_capacity).unwrap_or(u32::MAX),
            ],
            domain_min_dx: [
                self.config.domain_min[0],
                self.config.domain_min[1],
                self.config.domain_min[2],
                self.dx,
            ],
            kernel: [self.config.meshing.iso_level, 1.0, 1.0, 0.0],
            caps: [
                u32::try_from(self.max_vertices).unwrap_or(u32::MAX),
                u32::try_from(self.max_triangles).unwrap_or(u32::MAX),
                u32::try_from(self.cells).unwrap_or(u32::MAX),
                if self.page_limit > 0 {
                    2
                } else {
                    u32::from(self.active_cells == self.sdf_a || self.active_cells == self.sdf_b)
                },
            ],
        }
    }

    /// Build (or reuse) the bind groups the SDF and Marching Cubes passes need.
    ///
    /// The two surface groups embed the caller's particle buffer, so they are
    /// rebuilt only when that buffer changes (`wgpu::Buffer` compares by its
    /// handle); the Marching Cubes groups only reference the mesher's own
    /// `sdf_a` / `sdf_b` fields and are therefore built once, on first use.
    /// A steady-state frame therefore allocates no bind group at all.
    fn ensure_bind_groups(
        &mut self,
        particles: &wgpu::Buffer,
        solids: &wgpu::Buffer,
        interior: &wgpu::Buffer,
    ) {
        let reused = matches!(&self.surface_groups, Some(cached) if &cached.particles == particles && &cached.solids == solids && &cached.interior==interior);
        if !reused {
            self.surface_groups = Some(CachedSurfaceGroups {
                particles: particles.clone(),
                solids: solids.clone(),
                interior: interior.clone(),
                forward: self.build_surface_bind_group(particles, solids, interior, false),
                reverse: self.build_surface_bind_group(particles, solids, interior, true),
                primary_drops: self.collect_drops.as_ref().map(|pipe| {
                    self.ctx
                        .device
                        .create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("ballistic records after MC"),
                            layout: &pipe.get_bind_group_layout(0),
                            entries: &[
                                buffer_entry(0, &self.params_buf),
                                buffer_entry(1, particles),
                                buffer_entry(2, &self.counters),
                                buffer_entry(5, &self.out_vertices),
                            ],
                        })
                }),
            });
        }
        if self.mc_field_a.is_none() && self.active_cells != self.sdf_a {
            self.mc_field_a = Some(self.build_mc_bind_group(&self.sdf_a));
        }
        if self.mc_field_b.is_none() && self.active_cells != self.sdf_b {
            self.mc_field_b = Some(self.build_mc_bind_group(&self.sdf_b));
        }
    }

    /// Surface bind group; `reverse` swaps the `sdf_a` / `sdf_b` ping-pong roles.
    fn build_surface_bind_group(
        &self,
        particles: &wgpu::Buffer,
        solids: &wgpu::Buffer,
        interior: &wgpu::Buffer,
        reverse: bool,
    ) -> wgpu::BindGroup {
        let (read_field, write_field) = if reverse {
            (&self.sdf_b, &self.sdf_a)
        } else {
            (&self.sdf_a, &self.sdf_b)
        };
        self.ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(if reverse {
                    "fluid-mesher-surface-reverse"
                } else {
                    "fluid-mesher-surface-forward"
                }),
                layout: &self.surface_layout,
                entries: &[
                    buffer_entry(0, &self.params_buf),
                    buffer_entry(1, particles),
                    buffer_entry(2, &self.sdf_fixed),
                    buffer_entry(3, read_field),
                    buffer_entry(4, write_field),
                    buffer_entry(5, &self.surf_vel),
                    buffer_entry(6, &self.volume),
                    buffer_entry(7, solids),
                    buffer_entry(8, interior),
                ],
            })
    }

    /// Marching Cubes bind group over `field` (the post-smoothing SDF).
    fn build_mc_bind_group(&self, field: &wgpu::Buffer) -> wgpu::BindGroup {
        self.ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fluid-mesher-marching-cubes"),
                layout: &self.mc_layout,
                entries: &[
                    buffer_entry(0, &self.mc_params_buf),
                    buffer_entry(1, field),
                    buffer_entry(2, &self.surf_vel),
                    buffer_entry(3, &self.tri_table),
                    buffer_entry(4, &self.active_cells),
                    buffer_entry(5, &self.out_vertices),
                    buffer_entry(6, &self.out_indices),
                    buffer_entry(7, &self.counters),
                    buffer_entry(8, &self.sdf_fixed),
                ],
            })
    }

    /// Read the eight GPU counters through the persistent staging buffer.
    fn read_counters(&self) -> FluidResult<(GpuCounters, f64, [f32; 6])> {
        map_and_read(
            &self.ctx.device,
            &self.counters_staging,
            SUMMARY_BYTES,
            |raw| {
                let (counters, rest) = raw.split_at(COUNTERS_BYTES as usize);
                let units = pod_read_unaligned::<u64>(&rest[..8]);
                (
                    pod_read_unaligned::<GpuCounters>(counters),
                    units as f64 * f64::from(self.dx).powi(3) / 196608.0,
                    pod_read_unaligned(&rest[12..]),
                )
            },
        )
    }

    /// Grow (if needed) and return the mesh read-back staging buffer.
    fn ensure_readback(&mut self, required: u64) -> FluidResult<wgpu::Buffer> {
        if self.readback.is_none() || self.readback_capacity < required {
            // A growing wave should not recreate a staging allocation on
            // every frame. Respect the preflight peak and adapter limit.
            let size = required
                .max(4)
                .next_power_of_two()
                .min(self.out_vertices.size() + self.out_indices.size())
                .min(self.ctx.device.limits().max_buffer_size);
            if self.config.liquid.v6
                && let Some(old) = self.readback.take()
            {
                old.destroy();
            }
            let buffer = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fluid-mesher-readback"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.readback = Some(buffer);
            self.readback_capacity = size;
        }
        match &self.readback {
            Some(buffer) => Ok(buffer.clone()),
            None => Err(FluidError::GpuExecution(
                "mesh read-back staging buffer is missing".into(),
            )),
        }
    }

    /// Convert an item count into a checked 2D dispatch size `(x, y)` supporting >65535 workgroups.
    fn check_workgroups_2d(&self, items: u64, what: &str) -> FluidResult<(u32, u32)> {
        check_workgroups_2d(items, what, self.max_workgroups).map_err(FluidError::GpuExecution)
    }
}

#[cfg(test)]
mod tests {
    use super::{DomainTransform, FluidError, FluidMesh, compute_normals_with_fallback};

    /// Two triangles of a planar patch, expressed as a Marching Cubes style
    /// triangle soup (one vertex per corner).
    fn soup() -> FluidMesh {
        FluidMesh {
            positions: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            velocities: vec![[1.0, 0.0, 0.0]; 6],
            indices: vec![0, 1, 2, 3, 4, 5],
            ..FluidMesh::default()
        }
    }

    #[test]
    fn welding_merges_shared_corners_and_rebuilds_normals() {
        let mut mesh = soup();
        mesh.taubin_smooth(0, 0.5, -0.53);

        assert_eq!(mesh.vertex_count(), 4);
        assert_eq!(mesh.triangle_count(), 2);
        assert_eq!(mesh.normals.len(), 4);
        assert_eq!(mesh.velocities.len(), 4);
        for normal in &mesh.normals {
            assert!((normal[2] - 1.0).abs() < 1e-6);
        }
        for velocity in &mesh.velocities {
            assert!((velocity[0] - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn taubin_keeps_a_planar_patch_planar() {
        let mut mesh = soup();
        mesh.taubin_smooth(4, 0.5, -0.53);

        assert_eq!(mesh.vertex_count(), 4);
        for position in &mesh.positions {
            assert!(position[2].abs() < 1e-6);
            assert!(position[0] >= -1e-4 && position[0] <= 1.0 + 1e-4);
            assert!(position[1] >= -1e-4 && position[1] <= 1.0 + 1e-4);
        }
    }

    #[test]
    fn taubin_smoothing_runs_past_64_iterations() {
        let n = 16usize;
        let mut positions = Vec::with_capacity(n * n);
        for y in 0..n {
            for x in 0..n {
                let u = x as f32 / (n - 1) as f32;
                let v = y as f32 / (n - 1) as f32;
                positions.push([
                    u,
                    v,
                    0.25 * (std::f32::consts::PI * u).sin() * (std::f32::consts::PI * v).sin(),
                ]);
            }
        }
        let mut indices = Vec::new();
        for y in 0..n - 1 {
            for x in 0..n - 1 {
                let i = (y * n + x) as u32;
                indices.extend([
                    i,
                    i + 1,
                    i + n as u32 + 1,
                    i,
                    i + n as u32 + 1,
                    i + n as u32,
                ]);
            }
        }
        let make = || FluidMesh {
            positions: positions.clone(),
            indices: indices.clone(),
            ..FluidMesh::default()
        };
        let mut at_64 = make();
        at_64.taubin_smooth(64, 0.5, -0.53);
        let mut at_65 = make();
        at_65.taubin_smooth(65, 0.5, -0.53);
        let diff = at_64
            .positions
            .iter()
            .zip(&at_65.positions)
            .map(|(a, b)| {
                (a[0] - b[0])
                    .abs()
                    .max((a[1] - b[1]).abs())
                    .max((a[2] - b[2]).abs())
            })
            .fold(0.0_f32, f32::max);
        assert!(diff > 1e-7, "65th iteration was silently dropped: {diff}");
        let mut many = make();
        many.taubin_smooth(128, 0.5, -0.53);
        assert!(many.positions.iter().flatten().all(|v| v.is_finite()));
    }

    #[test]
    fn empty_mesh_is_safe() {
        let mut mesh = FluidMesh::default();
        mesh.taubin_smooth(8, 0.5, -0.53);

        assert!(mesh.is_empty());
        assert_eq!(mesh.vertex_count(), 0);
        assert_eq!(mesh.triangle_count(), 0);
        assert!(mesh.normals.is_empty());
    }

    #[test]
    fn degenerate_triangles_are_dropped() {
        let mut mesh = FluidMesh {
            positions: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            indices: vec![0_u32, 1_u32, 2_u32],
            ..FluidMesh::default()
        };
        mesh.taubin_smooth(1, 0.5, -0.53);
        assert!(mesh.indices.is_empty());
    }

    /// Marching Cubes triangle soup with duplicated corners: welding must merge
    /// the duplicates, keep every remapped index in range and (with `iters == 0`)
    /// leave the lattice positions untouched.
    #[test]
    fn welding_dedupes_sites_and_keeps_slots_consistent() {
        let mut positions: Vec<[f32; 3]> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();

        // 600 unique sites (12 x 10 x 5 lattice), each emitted twice.
        for i in 0..600_u32 {
            let site = [
                (i % 12) as f32 * 0.25,
                ((i / 12) % 10) as f32 * 0.25,
                (i / 120) as f32 * 0.25,
            ];
            positions.push(site);
            positions.push(site);
            if i % 3 == 0 && i >= 2 {
                indices.extend([2 * i, 2 * i - 1, 2 * i - 3]);
            }
        }

        let corners = positions.len();
        let mut mesh = FluidMesh {
            positions,
            indices,
            velocities: vec![[0.0; 3]; corners],
            ..FluidMesh::default()
        };
        // `iters == 0` must weld and rebuild normals without moving a vertex.
        mesh.taubin_smooth(0, 0.5, -0.53);

        assert_eq!(mesh.vertex_count(), 600);
        assert_eq!(mesh.normals.len(), 600);
        assert_eq!(mesh.velocities.len(), 600);
        assert!(
            mesh.indices
                .iter()
                .all(|&i| (i as usize) < mesh.vertex_count())
        );
        for position in &mesh.positions {
            for axis in position {
                let steps = axis / 0.25;
                assert!((steps - steps.round()).abs() < 1e-4, "{position:?}");
            }
        }
    }

    fn grid_mesh(n: usize) -> FluidMesh {
        let mut positions = Vec::with_capacity(n * n);
        let mut velocities = Vec::with_capacity(n * n);
        for y in 0..n {
            for x in 0..n {
                positions.push([x as f32, y as f32, 0.0]);
                velocities.push([x as f32, y as f32, 1.0]);
            }
        }
        let mut indices = Vec::new();
        for y in 0..n - 1 {
            for x in 0..n - 1 {
                let i = (y * n + x) as u32;
                let i_n = i + n as u32;
                indices.extend([i, i + 1, i_n + 1, i, i_n + 1, i_n]);
            }
        }
        let len = positions.len();
        let normals = vec![[0.0, 0.0, 1.0]; len];
        FluidMesh {
            positions,
            normals,
            velocities,
            indices,
            ..FluidMesh::default()
        }
    }

    #[test]
    fn optimize_for_cache_is_a_bijection_and_preserves_unreferenced_vertices() {
        let mut mesh = grid_mesh(3);
        mesh.positions.push([9.0, 9.0, 9.0]);
        mesh.normals.push([0.0, 1.0, 0.0]);
        mesh.velocities.push([7.0, 8.0, 9.0]);
        let n = mesh.positions.len();
        let old_positions = mesh.positions.clone();
        let old_normals = mesh.normals.clone();
        let old_velocities = mesh.velocities.clone();
        let old_triangles = mesh.triangle_count();

        let remap = mesh.optimize_for_cache().unwrap().expect("non-empty remap");
        assert_eq!(remap.len(), n);
        let mut sorted = remap.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..n as u32).collect::<Vec<_>>());
        for (old, &new) in remap.iter().enumerate() {
            let new = new as usize;
            assert_eq!(mesh.positions[new], old_positions[old]);
            assert_eq!(mesh.normals[new], old_normals[old]);
            assert_eq!(mesh.velocities[new], old_velocities[old]);
        }
        assert!(mesh.indices.len().is_multiple_of(3));
        assert_eq!(mesh.triangle_count(), old_triangles);
        assert!(mesh.indices.iter().all(|&i| (i as usize) < n));
        let isolated = remap[n - 1] as usize;
        assert_eq!(mesh.positions[isolated], [9.0, 9.0, 9.0]);
    }

    #[test]
    fn optimize_for_cache_validates_mesh_and_empty() {
        assert!(FluidMesh::default().optimize_for_cache().unwrap().is_none());
        let cases: [fn(&mut FluidMesh); 3] = [
            |mesh| {
                mesh.normals.pop();
            },
            |mesh| {
                mesh.velocities.pop();
            },
            |mesh| {
                mesh.indices[0] = 99;
            },
        ];
        for mutate in cases {
            let mut mesh = grid_mesh(3);
            mutate(&mut mesh);
            let err = mesh.optimize_for_cache().unwrap_err();
            assert!(matches!(err, FluidError::InvalidGeometry(_)));
        }
        let mut bad_len = grid_mesh(3);
        bad_len.indices.push(0);
        assert!(matches!(
            bad_len.optimize_for_cache().unwrap_err(),
            FluidError::InvalidGeometry(_)
        ));
    }

    #[test]
    fn simplify_absolute_reduces_and_compacts_a_grid() {
        let mut mesh = grid_mesh(5);
        let before = mesh.triangle_count();
        let original_positions = mesh.positions.clone();
        mesh.simplify_absolute(0.0).unwrap();
        assert_eq!(mesh.triangle_count(), before);
        assert_eq!(mesh.positions, original_positions);

        mesh.simplify_absolute(0.01).unwrap();
        assert!(mesh.triangle_count() < before);
        assert!(mesh.triangle_count() > 0);
        assert_eq!(mesh.velocities.len(), mesh.positions.len());
        assert_eq!(mesh.normals.len(), mesh.positions.len());
        assert!(mesh.indices.len().is_multiple_of(3));
        assert!(
            mesh.indices
                .iter()
                .all(|&i| (i as usize) < mesh.positions.len())
        );
        for (p, v) in mesh.positions.iter().zip(&mesh.velocities) {
            assert_eq!(p[0], v[0]);
            assert_eq!(p[1], v[1]);
            assert_eq!(v[2], 1.0);
        }

        for bad in [-1.0_f32, f32::NAN, f32::INFINITY] {
            assert!(matches!(
                grid_mesh(3).simplify_absolute(bad).unwrap_err(),
                FluidError::InvalidConfig(_)
            ));
        }
        let mut bad_index = grid_mesh(2);
        bad_index.indices[0] = 99;
        assert!(matches!(
            bad_index.simplify_absolute(0.1).unwrap_err(),
            FluidError::InvalidGeometry(_)
        ));
    }

    #[test]
    fn recompute_normals_for_transform_uses_rotated_fallback() {
        let mut mesh = FluidMesh {
            positions: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [5.0, 5.0, 5.0],
            ],
            velocities: vec![[0.0; 3]; 4],
            indices: vec![0, 1, 2],
            ..FluidMesh::default()
        };
        let transform =
            DomainTransform::from_euler_xyz([0.0; 3], [0.0, std::f32::consts::FRAC_PI_2, 0.0])
                .unwrap();
        mesh.recompute_normals_for_transform(&transform);
        assert_eq!(mesh.normals.len(), 4);
        for normal in &mesh.normals[..3] {
            assert!((normal[2] - 1.0).abs() < 1e-6);
            assert!(normal[0].abs() < 1e-6 && normal[1].abs() < 1e-6);
        }
        let fallback = transform.dir_local_to_world([0.0, 0.0, 1.0]);
        for (g, e) in mesh.normals[3].into_iter().zip(fallback) {
            assert!((g - e).abs() < 1e-6);
        }
        assert!(mesh.normals[3][0].abs() > 0.9);

        let computed =
            compute_normals_with_fallback(&mesh.positions, &mesh.indices, [0.25, 0.5, 0.75])
                .unwrap();
        assert_eq!(computed.len(), 4);
        assert_eq!(computed[3], [0.25, 0.5, 0.75]);
        assert!((computed[0][2] - 1.0).abs() < 1e-6);
    }
}
