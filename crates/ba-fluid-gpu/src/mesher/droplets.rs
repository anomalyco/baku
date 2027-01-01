//! Ballistic primary water is independent of the whitewater pool. An
//! isolated parcel owns exactly its physical volume and is not represented
//! in the level set or its volume target. Tessellate after the grid filter:
//! its centre, normals and motion must never snap to the MC lattice.
use super::{
    BALLISTIC_SPHERE_INDICES, BALLISTIC_SPHERE_VERTICES, BallisticSphere, Barrier, ColliderPose,
    ColliderShape, DropRecord, FluidError, FluidMesh, FluidResult,
};
use crate::transform::DomainTransform;
use glam::{DMat3, DVec3, Vec3};
use std::sync::OnceLock;

struct Sphere {
    normals: Vec<Vec3>,
    indices: Vec<u32>,
    unit_volume: f64,
}

fn sphere() -> &'static Sphere {
    static SPHERE: OnceLock<Sphere> = OnceLock::new();
    SPHERE.get_or_init(|| {
        // Subdivide an icosahedron once, sharing every edge midpoint.
        let t = (1.0 + 5_f32.sqrt()) * 0.5;
        let mut normals = Vec::with_capacity(42);
        for a in [-1., 1.] {
            for b in [-t, t] {
                let n = Vec3::new(0., a, b).normalize();
                normals.extend([
                    n,
                    Vec3::new(b, 0., a).normalize(),
                    Vec3::new(a, b, 0.).normalize(),
                ]);
            }
        }
        let mut mid = [[0; 12]; 12];
        for i in 0..12 {
            for j in 0..i {
                if normals[i].dot(normals[j]) > 0. {
                    mid[i][j] = normals.len() as u32;
                    normals.push((normals[i] + normals[j]).normalize());
                }
            }
        }
        let mut indices = Vec::with_capacity(240);
        let mut unit_volume = 0.;
        for i in 0..12 {
            for j in 0..i {
                for k in 0..j {
                    let (a, b, c) = (mid[i][j], mid[j][k], mid[i][k]);
                    if a == 0 || b == 0 || c == 0 {
                        continue;
                    }
                    for [p, q, r] in [
                        [i as u32, a, c],
                        [j as u32, b, a],
                        [k as u32, c, b],
                        [a, b, c],
                    ] {
                        let volume = normals[p as usize]
                            .dot(normals[q as usize].cross(normals[r as usize]))
                            / 6.;
                        unit_volume += f64::from(volume.abs());
                        indices.extend(if volume > 0. { [p, q, r] } else { [p, r, q] });
                    }
                }
            }
        }
        Sphere {
            normals,
            indices,
            unit_volume,
        }
    })
}

// A median-split BVH in preorder, with two nodes per leaf less one.
// The initial partition is only a locality hint. A larger radius or a
// wall projection can move a drop across any number of partitions.
#[derive(Clone, Copy)]
struct Bounds {
    lo: Vec3,
    hi: Vec3,
}

impl Bounds {
    const EMPTY: Self = Self {
        lo: Vec3::splat(f32::INFINITY),
        hi: Vec3::splat(f32::NEG_INFINITY),
    };

    fn union(self, other: Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    fn intersects(self, other: Self) -> bool {
        self.lo.cmple(other.hi).all() && other.lo.cmple(self.hi).all()
    }
}

struct Drop {
    centre: DVec3,
    volume: f64,
    mass: f64,
    momentum: DVec3,
    radius: f32,
    id: u32,
}

impl Drop {
    // Bound every chord, including rounding of world-space vertices.
    fn support(&self) -> f32 {
        let scale = self.centre.as_vec3().abs().max_element().max(self.radius);
        self.radius + 4.0 * f32::EPSILON * scale
    }

    fn bounds(&self) -> Bounds {
        let p = self.centre.as_vec3();
        let r = Vec3::splat(self.support());
        Bounds {
            lo: p - r,
            hi: p + r,
        }
    }

    fn fit(&mut self, walls: &[Barrier<'_>]) -> FluidResult<()> {
        self.radius = (self.volume / sphere().unit_volume).cbrt() as f32;
        if walls.is_empty() {
            return Ok(());
        }
        // Recheck the entire enlarged sphere, not just its 42 vertices.
        // Project on the posed primitive on the parcel's own side of a
        // thin pane. Later wall contacts can invalidate earlier ones.
        for _ in 0..16 {
            let mut moved = false;
            for wall in walls {
                let p = self.centre.as_vec3();
                let r = self.support();
                if wall.near(p, r) {
                    let (n, d) = wall.pose.evaluate(wall.shape, p);
                    if d < r {
                        self.centre += n.as_dvec3() * f64::from(r - d + (r - self.radius));
                        moved = true;
                    }
                }
            }
            if !moved {
                return Ok(());
            }
        }
        Err(FluidError::InvalidState(
            "no clearance for a ballistic sphere between colliders".into(),
        ))
    }
}

fn partition(drops: &mut [Drop], axis: usize) {
    if drops.len() < 2 {
        return;
    }
    let mid = drops.len() / 2;
    drops.select_nth_unstable_by(mid, |a, b| {
        a.centre[axis]
            .total_cmp(&b.centre[axis])
            .then(a.id.cmp(&b.id))
    });
    let (left, right) = drops.split_at_mut(mid);
    partition(left, (axis + 1) % 3);
    partition(right, (axis + 1) % 3);
}

fn refit(tree: &mut [Bounds], n: usize, i: usize, bounds: Bounds) {
    if n == 1 {
        tree[0] = bounds;
        return;
    }
    let mid = n / 2;
    if i < mid {
        refit(&mut tree[1..], mid, i, bounds);
    } else {
        refit(&mut tree[2 * mid..], n - mid, i - mid, bounds);
    }
    tree[0] = tree[1].union(tree[2 * mid]);
}

fn contact(tree: &[Bounds], drops: &[Drop], p: &Drop, bounds: Bounds) -> Option<usize> {
    if !tree[0].intersects(bounds) {
        return None;
    }
    if drops.len() == 1 {
        let q = &drops[0];
        let r = p.support() + q.support();
        return (p.centre.as_vec3().distance_squared(q.centre.as_vec3()) <= r * r).then_some(0);
    }
    let mid = drops.len() / 2;
    contact(&tree[1..], &drops[..mid], p, bounds)
        .or_else(|| contact(&tree[2 * mid..], &drops[mid..], p, bounds).map(|i| i + mid))
}

fn coalesce(records: &[DropRecord], walls: &[Barrier<'_>]) -> FluidResult<Vec<Drop>> {
    let mut drops: Vec<_> = records
        .iter()
        .map(|p| {
            let volume = f64::from(p.pos[3]);
            let mass = f64::from(p.velocity[3]);
            Drop {
                centre: Vec3::from_slice(&p.pos).as_dvec3(),
                volume,
                mass,
                momentum: Vec3::from_slice(&p.velocity).as_dvec3() * mass,
                radius: 0.,
                id: p.id,
            }
        })
        .collect();
    partition(&mut drops, 0);
    let n = drops.len();
    let mut tree = vec![Bounds::EMPTY; 2 * n - 1];
    // Insert only disjoint shells. Every merge removes a leaf; retry at
    // the new centre and radius until there is no overlapping neighbour.
    for i in 0..n {
        drops[i].fit(walls)?;
        while let Some(j) = contact(&tree, &drops, &drops[i], drops[i].bounds()) {
            refit(&mut tree, n, j, Bounds::EMPTY);
            let (earlier, current) = drops.split_at_mut(i);
            let (p, q) = (&mut current[0], &mut earlier[j]);
            let volume = p.volume + q.volume;
            p.centre += (q.centre - p.centre) * (q.volume / volume);
            p.volume = volume;
            p.mass += q.mass;
            p.momentum += q.momentum;
            p.id = p.id.min(q.id);
            q.volume = 0.;
            p.fit(walls)?;
        }
        refit(&mut tree, n, i, drops[i].bounds());
    }
    drops.retain(|p| p.volume > 0.);
    drops.sort_unstable_by_key(|p| p.id);
    Ok(drops)
}

/// Vertex count of the shared smooth subdivision-3 unit icosphere prototype.
pub const SMOOTH_BALLISTIC_SPHERE_VERTICES: usize = 642;
/// Triangle count of the shared smooth subdivision-3 unit icosphere prototype.
pub const SMOOTH_BALLISTIC_SPHERE_TRIANGLES: usize = 1280;
/// Default `Mesh` datablock name for the shared ballistic droplet prototype.
pub const BALLISTIC_SPHERE_PROTO_MESH: &str = ".baku_fluid_drop_sphere";
/// Custom property marking an engine-owned ballistic droplet prototype `Mesh`.
pub const BALLISTIC_SPHERE_PROTO_PROP: &str = "baku_fluid_drop_proto";

/// Closed, outward-wound, subdivision-3 unit icosphere (642 vertices, 1,920
/// edges, 1,280 triangles) shared as a single instanced `Mesh` datablock for
/// ballistic droplets. Every position is also its exact analytical unit normal.
#[derive(Debug)]
pub struct SmoothBallisticSphereTemplate {
    pub positions: Vec<[f32; 3]>,
    pub edges: Vec<[i32; 2]>,
    pub indices: Vec<u32>,
    pub unit_volume: f64,
}

/// Return the lazily constructed shared smooth unit-sphere prototype.
pub fn smooth_ballistic_sphere_template() -> &'static SmoothBallisticSphereTemplate {
    static TEMPLATE: OnceLock<SmoothBallisticSphereTemplate> = OnceLock::new();
    TEMPLATE.get_or_init(|| {
        let base = sphere();
        let mut verts: Vec<DVec3> = base
            .normals
            .iter()
            .map(|n| n.as_dvec3().normalize())
            .collect();
        let mut tris: Vec<u32> = base.indices.clone();
        // Subdivide the 42v/80t (level-1) icosphere twice more -> 642v/1,280t (level-3).
        for _ in 0..2 {
            let mut midpoints: std::collections::BTreeMap<(u32, u32), u32> =
                std::collections::BTreeMap::new();
            let mut next = Vec::with_capacity(tris.len() * 4);
            let mut midpoint = |u: u32, v: u32, verts: &mut Vec<DVec3>| -> u32 {
                let key = (u.min(v), u.max(v));
                if let Some(&idx) = midpoints.get(&key) {
                    return idx;
                }
                let idx = verts.len() as u32;
                let m = (verts[u as usize] + verts[v as usize]).normalize();
                verts.push(m);
                midpoints.insert(key, idx);
                idx
            };
            for &[i, j, k] in tris.as_chunks::<3>().0 {
                let a = midpoint(i, j, &mut verts);
                let b = midpoint(j, k, &mut verts);
                let c = midpoint(k, i, &mut verts);
                next.extend([i, a, c, j, b, a, k, c, b, a, b, c]);
            }
            tris = next;
        }
        let positions: Vec<[f32; 3]> = verts
            .into_iter()
            .map(|v| v.as_vec3().normalize().to_array())
            .collect();
        let mut indices = Vec::with_capacity(tris.len());
        let mut edge_set = std::collections::BTreeSet::new();
        let mut unit_volume = 0.0f64;
        for &[p, q, r] in tris.as_chunks::<3>().0 {
            let pa = DVec3::from(positions[p as usize].map(f64::from));
            let pb = DVec3::from(positions[q as usize].map(f64::from));
            let pc = DVec3::from(positions[r as usize].map(f64::from));
            let vol = pa.dot(pb.cross(pc)) / 6.0;
            unit_volume += vol.abs();
            let tri = if vol > 0.0 { [p, q, r] } else { [p, r, q] };
            indices.extend(tri);
            for (u, v) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                edge_set.insert([u.min(v) as i32, u.max(v) as i32]);
            }
        }
        debug_assert_eq!(positions.len(), SMOOTH_BALLISTIC_SPHERE_VERTICES);
        debug_assert_eq!(indices.len(), SMOOTH_BALLISTIC_SPHERE_TRIANGLES * 3);
        SmoothBallisticSphereTemplate {
            positions,
            edges: edge_set.into_iter().collect(),
            indices,
            unit_volume,
        }
    })
}

/// Scale factor converting a 42v/80t subdivided-icosahedron circumradius into
/// the radius of a mathematically smooth sphere with the exact same volume.
/// Strictly less than 1.0, so the smooth sphere stays inside the collider
/// clearance satisfied by the icosphere shell.
pub(crate) fn ballistic_sphere_true_radius_scale() -> f32 {
    static SCALE: OnceLock<f32> = OnceLock::new();
    *SCALE.get_or_init(|| {
        let smooth_unit = (4.0 / 3.0) * std::f64::consts::PI;
        (sphere().unit_volume / smooth_unit).cbrt() as f32
    })
}

/// Scale factor converting a 42v/80t subdivided-icosahedron circumradius into
/// the uniform instance scale of [`smooth_ballistic_sphere_template`] with the
/// exact same enclosed volume. Strictly less than 1.0, preserving collider
/// clearance.
pub(crate) fn ballistic_sphere_smooth_radius_scale() -> f32 {
    static SCALE: OnceLock<f32> = OnceLock::new();
    *SCALE.get_or_init(|| {
        (sphere().unit_volume / smooth_ballistic_sphere_template().unit_volume).cbrt() as f32
    })
}

pub(crate) fn ballistic_sphere_unit_normals() -> &'static [Vec3] {
    &sphere().normals
}

pub(super) fn collect(
    mesh: &mut FluidMesh,
    records: &[DropRecord],
    max_vertices: u32,
    max_triangles: u32,
    shapes: &[(&ColliderShape, ColliderPose)],
) -> FluidResult<Vec<BallisticSphere>> {
    if records.is_empty() {
        return Ok(Vec::new());
    }
    let walls: Vec<_> = shapes
        .iter()
        .map(|(s, pose)| Barrier::new(s, *pose))
        .collect();
    let drops = coalesce(records, &walls)?;
    let shell = sphere();
    let vertex_limit =
        (max_vertices as usize).saturating_sub(mesh.vertex_count()) / shell.normals.len();
    let triangle_limit =
        (max_triangles as usize).saturating_sub(mesh.triangle_count()) / (shell.indices.len() / 3);
    mesh.vertex_overflow |= drops.len() > vertex_limit;
    mesh.triangle_overflow |= drops.len() > triangle_limit;
    let count = drops.len().min(vertex_limit).min(triangle_limit);
    let mut spheres = crate::codec::try_vec_with_capacity(count, "ballistic spheres")?;
    for p in drops.into_iter().take(count) {
        spheres.push(BallisticSphere {
            centre: p.centre.as_vec3().to_array(),
            radius: p.radius,
            velocity: (p.momentum / p.mass).as_vec3().to_array(),
        });
    }
    Ok(spheres)
}

pub fn append_ballistic_spheres(
    mesh: &mut FluidMesh,
    spheres: &[BallisticSphere],
    transform: &DomainTransform,
) -> FluidResult<()> {
    if spheres.is_empty() {
        return Ok(());
    }
    let invalid =
        |message: &str| FluidError::InvalidGeometry(format!("ballistic spheres: {message}"));
    if mesh.normals.len() != mesh.positions.len() || mesh.velocities.len() != mesh.positions.len() {
        return Err(invalid(
            "mesh positions, normals and velocities must have equal length",
        ));
    }
    for s in spheres {
        if s.centre.iter().any(|v| !v.is_finite())
            || s.velocity.iter().any(|v| !v.is_finite())
            || !s.radius.is_finite()
            || s.radius < 0.0
        {
            return Err(invalid(
                "sphere centre, velocity and radius must be finite and radius >= 0",
            ));
        }
    }
    let add_verts = spheres
        .len()
        .checked_mul(BALLISTIC_SPHERE_VERTICES)
        .ok_or_else(|| invalid("vertex count overflow"))?;
    let total_verts = mesh
        .positions
        .len()
        .checked_add(add_verts)
        .ok_or_else(|| invalid("vertex count overflow"))?;
    u32::try_from(total_verts).map_err(|_| invalid("vertex count exceeds u32"))?;
    let add_idx = spheres
        .len()
        .checked_mul(BALLISTIC_SPHERE_INDICES)
        .ok_or_else(|| invalid("index count overflow"))?;
    let _total_idx = mesh
        .indices
        .len()
        .checked_add(add_idx)
        .ok_or_else(|| invalid("index count overflow"))?;

    let shell = sphere();
    let rotated = (!transform.is_identity()).then(|| {
        std::array::from_fn::<Vec3, BALLISTIC_SPHERE_VERTICES, _>(|k| {
            Vec3::from_array(transform.dir_local_to_world(shell.normals[k].to_array()))
        })
    });
    let dirs: &[Vec3] = rotated.as_ref().map_or(shell.normals.as_slice(), |r| r.as_slice());
    for (index, s) in spheres.iter().enumerate() {
        if !sphere_expansion_is_finite_with_dirs(s, dirs) {
            return Err(FluidError::InvalidGeometry(format!(
                "ballistic sphere {index} expands to non-finite vertex coordinates"
            )));
        }
    }

    mesh.positions
        .try_reserve_exact(add_verts)
        .map_err(|_| invalid("position allocation failed"))?;
    mesh.normals
        .try_reserve_exact(add_verts)
        .map_err(|_| invalid("normal allocation failed"))?;
    mesh.velocities
        .try_reserve_exact(add_verts)
        .map_err(|_| invalid("velocity allocation failed"))?;
    mesh.indices
        .try_reserve_exact(add_idx)
        .map_err(|_| invalid("index allocation failed"))?;

    let mut offset =
        u32::try_from(mesh.positions.len()).map_err(|_| invalid("vertex count exceeds u32"))?;
    for s in spheres {
        let centre = Vec3::from_array(s.centre);
        for &n in dirs {
            mesh.positions.push((centre + n * s.radius).to_array());
            mesh.normals.push(n.to_array());
            mesh.velocities.push(s.velocity);
        }
        mesh.indices
            .extend(shell.indices.iter().map(|&i| offset + i));
        offset += BALLISTIC_SPHERE_VERTICES as u32;
    }
    Ok(())
}

#[inline]
fn sphere_expansion_is_finite_with_dirs(s: &BallisticSphere, dirs: &[Vec3]) -> bool {
    if s.centre.iter().all(|c| c.abs() <= 1.0e37) && s.radius <= 1.0e37 {
        return true;
    }
    let centre = Vec3::from_array(s.centre);
    dirs.iter().all(|&n| (centre + n * s.radius).is_finite())
}

/// Returns `true` when every vertex of `s`'s expanded 42-vertex shell stays
/// finite in `f32` under `transform`.
pub(crate) fn sphere_expansion_is_finite(s: &BallisticSphere, transform: &DomainTransform) -> bool {
    if !s.centre.iter().all(|c| c.is_finite()) || !s.radius.is_finite() || s.radius < 0.0 {
        return false;
    }
    if s.centre.iter().all(|c| c.abs() <= 1.0e37) && s.radius <= 1.0e37 {
        return true;
    }
    let shell = sphere();
    let centre = Vec3::from_array(s.centre);
    if transform.is_identity() {
        shell
            .normals
            .iter()
            .all(|&n| (centre + n * s.radius).is_finite())
    } else {
        shell.normals.iter().all(|&n| {
            let rn = Vec3::from_array(transform.dir_local_to_world(n.to_array()));
            (centre + rn * s.radius).is_finite()
        })
    }
}

#[cfg(test)]
fn append(
    mesh: &mut FluidMesh,
    records: &[DropRecord],
    max_vertices: u32,
    max_triangles: u32,
    shapes: &[(&ColliderShape, ColliderPose)],
) -> FluidResult<()> {
    let spheres = collect(mesh, records, max_vertices, max_triangles, shapes)?;
    append_ballistic_spheres(mesh, &spheres, &DomainTransform::identity())
}

pub fn infer_trailing_sphere_transform(mesh: &FluidMesh) -> Option<DomainTransform> {
    if mesh.positions.len() < BALLISTIC_SPHERE_VERTICES
        || mesh.normals.len() != mesh.positions.len()
        || mesh.indices.len() < BALLISTIC_SPHERE_INDICES
    {
        return None;
    }
    let shell = sphere();
    let v_base = mesh.positions.len() - BALLISTIC_SPHERE_VERTICES;
    let v_base_u32 = u32::try_from(v_base).ok()?;
    let ib = mesh.indices.len() - BALLISTIC_SPHERE_INDICES;
    for (k, &i) in shell.indices.iter().enumerate() {
        if mesh.indices[ib + k] != v_base_u32.checked_add(i)? {
            return None;
        }
    }
    let matches = |transform: &DomainTransform, tolerance: f32| {
        shell.normals.iter().enumerate().all(|(k, n)| {
            let expected = transform.dir_local_to_world(n.to_array());
            let got = mesh.normals[v_base + k];
            got.into_iter()
                .zip(expected)
                .all(|(g, e)| (g - e).abs() <= tolerance)
        })
    };
    let identity = DomainTransform::identity();
    if matches(&identity, 1e-4) {
        return Some(identity);
    }
    let mut best: Option<([usize; 3], f64)> = None;
    for (i, &ni) in shell.normals[..12].iter().enumerate() {
        for (j, &nj) in shell.normals[..12].iter().enumerate().skip(i + 1) {
            for (k, &nk) in shell.normals[..12].iter().enumerate().skip(j + 1) {
                let mat = DMat3::from_cols(ni.as_dvec3(), nj.as_dvec3(), nk.as_dvec3());
                let det = mat.determinant().abs();
                if best.is_none_or(|(_, current)| det > current) {
                    best = Some(([i, j, k], det));
                }
            }
        }
    }
    let (index, det) = best?;
    if det <= 0.1 {
        return None;
    }
    let n_mat = DMat3::from_cols(
        shell.normals[index[0]].as_dvec3(),
        shell.normals[index[1]].as_dvec3(),
        shell.normals[index[2]].as_dvec3(),
    );
    let m_mat = DMat3::from_cols(
        Vec3::from_array(mesh.normals[v_base + index[0]]).as_dvec3(),
        Vec3::from_array(mesh.normals[v_base + index[1]]).as_dvec3(),
        Vec3::from_array(mesh.normals[v_base + index[2]]).as_dvec3(),
    );
    let rotation = m_mat * n_mat.inverse();
    let transform = DomainTransform::from_basis(
        [0.0; 3],
        rotation.x_axis.as_vec3().to_array(),
        rotation.y_axis.as_vec3().to_array(),
        rotation.z_axis.as_vec3().to_array(),
    )
    .ok()?;
    matches(&transform, 1e-3).then_some(transform)
}

pub fn split_trailing_ballistic_spheres(
    mesh: &FluidMesh,
    transform: &DomainTransform,
    exact: bool,
) -> (usize, usize, Vec<BallisticSphere>) {
    if mesh.normals.len() != mesh.positions.len() || mesh.velocities.len() != mesh.positions.len() {
        return (mesh.positions.len(), mesh.indices.len(), Vec::new());
    }
    let shell = sphere();
    let rn: Vec<Vec3> = if transform.is_identity() {
        shell.normals.clone()
    } else {
        shell
            .normals
            .iter()
            .map(|n| Vec3::from_array(transform.dir_local_to_world(n.to_array())))
            .collect()
    };
    let mut v_end = mesh.positions.len();
    let mut i_end = mesh.indices.len();
    let mut spheres = Vec::new();
    while v_end >= BALLISTIC_SPHERE_VERTICES && i_end >= BALLISTIC_SPHERE_INDICES {
        let vb = v_end - BALLISTIC_SPHERE_VERTICES;
        let ib = i_end - BALLISTIC_SPHERE_INDICES;
        let Ok(vb_u32) = u32::try_from(vb) else {
            break;
        };
        let mut shell_matches = true;
        for (k, &i) in shell.indices.iter().enumerate() {
            let Some(expected) = vb_u32.checked_add(i) else {
                shell_matches = false;
                break;
            };
            if mesh.indices[ib + k] != expected {
                shell_matches = false;
                break;
            }
        }
        if !shell_matches {
            break;
        }
        let velocity = mesh.velocities[vb];
        if velocity.iter().any(|v| !v.is_finite()) {
            break;
        }
        let velocity_bits = velocity.map(f32::to_bits);
        if mesh.velocities[vb..v_end]
            .iter()
            .any(|v| (*v).map(f32::to_bits) != velocity_bits)
        {
            break;
        }
        let mut centre_d = DVec3::ZERO;
        for p in &mesh.positions[vb..v_end] {
            centre_d += Vec3::from_array(*p).as_dvec3();
        }
        centre_d /= BALLISTIC_SPHERE_VERTICES as f64;
        let centre = centre_d.as_vec3();
        let mut radius_d = 0.0;
        for (p, &n) in mesh.positions[vb..v_end].iter().zip(&rn) {
            radius_d += (Vec3::from_array(*p).as_dvec3() - centre_d).dot(n.as_dvec3());
        }
        radius_d /= BALLISTIC_SPHERE_VERTICES as f64;
        let radius = radius_d as f32;
        if !centre.is_finite() || !radius.is_finite() || radius <= 0.0 {
            break;
        }
        let matches = if exact {
            rn.iter().enumerate().all(|(k, &normal)| {
                (centre + normal * radius).to_array().map(f32::to_bits)
                    == mesh.positions[vb + k].map(f32::to_bits)
                    && normal.to_array().map(f32::to_bits) == mesh.normals[vb + k].map(f32::to_bits)
            })
        } else {
            rn.iter().enumerate().all(|(k, &normal)| {
                let expected = centre + normal * radius;
                let got = Vec3::from_array(mesh.positions[vb + k]);
                let scale = got.abs().max_element().max(radius).max(f32::MIN_POSITIVE);
                (got - expected).abs().max_element() <= 64.0 * f32::EPSILON * scale
                    && (Vec3::from_array(mesh.normals[vb + k]) - normal)
                        .abs()
                        .max_element()
                        <= 1e-3
            })
        };
        if !matches {
            break;
        }
        spheres.push(BallisticSphere {
            centre: centre.to_array(),
            radius,
            velocity,
        });
        v_end = vb;
        i_end = ib;
    }
    if spheres.is_empty() {
        return (mesh.positions.len(), mesh.indices.len(), spheres);
    }
    if let Some(max_ref) = mesh.indices[..i_end].iter().copied().max() {
        while (max_ref as usize) >= v_end && !spheres.is_empty() {
            spheres.pop();
            v_end += BALLISTIC_SPHERE_VERTICES;
            i_end += BALLISTIC_SPHERE_INDICES;
        }
        if spheres.is_empty() {
            return (mesh.positions.len(), mesh.indices.len(), Vec::new());
        }
    }
    spheres.reverse();
    (v_end, i_end, spheres)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Quat;

    #[test]
    fn moved_subcell_pane_clears_enlarged_and_recontacting_shells() {
        let pane = ColliderShape::Box {
            center: [0.; 3],
            half_extents: [0.0001, 0.1, 0.1],
        };
        let mut seed = 15u32;
        let mut draw = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 16777216.
        };
        for _ in 0..16 {
            let pose = ColliderPose {
                pivot: Vec3::ZERO,
                translation: Vec3::new(0.112 + 0.01 * draw(), 0.1, 0.1),
                rotation: Quat::from_rotation_y(draw()) * Quat::from_rotation_z(draw()),
                linear_velocity: Vec3::ZERO,
                angular_velocity: Vec3::ZERO,
            };
            let records: Vec<_> = (0..256)
                .map(|id| {
                    let centre = pose.world(Vec3::new(
                        -0.0002 - 0.01 * draw(),
                        (draw() - 0.5) * 0.1,
                        (draw() - 0.5) * 0.1,
                    ));
                    let volume = (0.001 + 0.01 * draw()).powi(3);
                    DropRecord {
                        pos: centre.extend(volume).to_array(),
                        velocity: [0., 1., 0., 1000. * volume],
                        id,
                    }
                })
                .collect();
            let mut mesh = FluidMesh::default();
            append(&mut mesh, &records, 20000, 40000, &[(&pane, pose)]).unwrap();
            let volume: f64 = records.iter().map(|p| f64::from(p.pos[3])).sum();
            assert!((mesh.signed_volume() / volume - 1.).abs() < 1e-5);
            let mut spheres = Vec::new();
            for shell in mesh.positions.as_chunks::<42>().0 {
                let mut extent = 0.;
                let mut centre = DVec3::ZERO;
                for &p in shell {
                    let point = Vec3::from(p);
                    assert!(pose.local(point).x <= -0.0001);
                    assert!(pose.evaluate(&pane, point).1 >= 0.);
                    centre += point.as_dvec3() / 42.;
                }
                for &p in shell {
                    extent = f64::max(extent, centre.distance(Vec3::from(p).as_dvec3()));
                }
                for &(q, r) in &spheres {
                    assert!(centre.distance(q) > extent + r);
                }
                spheres.push((centre, extent));
            }
            assert!((2..records.len()).contains(&spheres.len()));
        }
    }

    fn base_mesh() -> FluidMesh {
        FluidMesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            velocities: vec![[0.0; 3]; 3],
            indices: vec![0, 1, 2],
            ..FluidMesh::default()
        }
    }

    #[test]
    fn ballistic_sphere_normals_are_central_symmetric() {
        let normals = ballistic_sphere_unit_normals();
        assert_eq!(normals.len(), BALLISTIC_SPHERE_VERTICES);
        let sum: DVec3 = normals
            .iter()
            .map(|n| n.as_dvec3())
            .fold(DVec3::ZERO, |a, b| a + b);
        assert!(sum.length() < 1e-15, "sphere normal sum {sum:?}");
        assert_eq!(sphere().indices.len(), BALLISTIC_SPHERE_INDICES);
    }

    #[test]
    fn append_ballistic_spheres_identity_and_split_exact_roundtrip() {
        let spheres = vec![
            BallisticSphere {
                centre: [1.0, 2.0, 3.0],
                radius: 0.5,
                velocity: [0.5, -1.0, 2.0],
            },
            BallisticSphere {
                centre: [-2.0, 0.5, 4.0],
                radius: 0.25,
                velocity: [0.0, 0.0, -1.5],
            },
        ];
        let mut mesh = base_mesh();
        let normals = ballistic_sphere_unit_normals();
        append_ballistic_spheres(&mut mesh, &spheres, &DomainTransform::identity()).unwrap();
        assert_eq!(
            mesh.positions.len(),
            3 + spheres.len() * BALLISTIC_SPHERE_VERTICES
        );
        assert_eq!(
            mesh.indices.len(),
            3 + spheres.len() * BALLISTIC_SPHERE_INDICES
        );
        for (s_idx, s) in spheres.iter().enumerate() {
            let base = 3 + s_idx * BALLISTIC_SPHERE_VERTICES;
            let centre = Vec3::from_array(s.centre);
            for (k, &n) in normals.iter().enumerate() {
                let expected = (centre + n * s.radius).to_array().map(f32::to_bits);
                assert_eq!(mesh.positions[base + k].map(f32::to_bits), expected);
                assert_eq!(mesh.normals[base + k], n.to_array());
                assert_eq!(mesh.velocities[base + k], s.velocity);
            }
            let offset = base as u32;
            let idx_base = 3 + s_idx * BALLISTIC_SPHERE_INDICES;
            for (k, &i) in sphere().indices.iter().enumerate() {
                assert_eq!(mesh.indices[idx_base + k], offset + i);
            }
        }

        let (v_end, i_end, split) =
            split_trailing_ballistic_spheres(&mesh, &DomainTransform::identity(), true);
        assert_eq!((v_end, i_end), (3, 3));
        assert_eq!(split, spheres);
    }

    #[test]
    fn split_and_infer_oriented_ballistic_spheres() {
        let transform = DomainTransform::from_euler_xyz([0.0; 3], [0.4, -0.7, 1.1]).unwrap();
        let spheres = vec![BallisticSphere {
            centre: [2.0, 4.0, 6.0],
            radius: 0.5,
            velocity: [1.0, 2.0, 3.0],
        }];
        let mut mesh = base_mesh();
        append_ballistic_spheres(&mut mesh, &spheres, &transform).unwrap();
        let inferred = infer_trailing_sphere_transform(&mesh).expect("oriented sphere inferred");
        for &n in ballistic_sphere_unit_normals() {
            let expected = transform.dir_local_to_world(n.to_array());
            let got = inferred.dir_local_to_world(n.to_array());
            for (g, e) in got.into_iter().zip(expected) {
                assert!((g - e).abs() < 1e-3);
            }
        }
        let (v_end, i_end, split) = split_trailing_ballistic_spheres(&mesh, &transform, false);
        assert_eq!((v_end, i_end), (3, 3));
        assert_eq!(split.len(), 1);
        assert_eq!(split[0].velocity, spheres[0].velocity);
        for (g, e) in split[0].centre.into_iter().zip(spheres[0].centre) {
            assert!((g - e).abs() < 1e-3);
        }
        assert!((split[0].radius - spheres[0].radius).abs() < 1e-3);

        let mut identity_mesh = base_mesh();
        append_ballistic_spheres(&mut identity_mesh, &spheres, &DomainTransform::identity())
            .unwrap();
        assert_eq!(
            infer_trailing_sphere_transform(&identity_mesh),
            Some(DomainTransform::identity())
        );
    }

    #[test]
    fn split_drops_spheres_referenced_by_the_prefix() {
        let mut mesh = base_mesh();
        mesh.indices.extend([0, 1, 3]);
        let spheres = vec![BallisticSphere {
            centre: [1.0, 2.0, 3.0],
            radius: 0.5,
            velocity: [0.0; 3],
        }];
        append_ballistic_spheres(&mut mesh, &spheres, &DomainTransform::identity()).unwrap();
        let full_v = mesh.positions.len();
        let full_i = mesh.indices.len();
        let (v_end, i_end, split) =
            split_trailing_ballistic_spheres(&mesh, &DomainTransform::identity(), true);
        assert_eq!((v_end, i_end), (full_v, full_i));
        assert!(split.is_empty());
    }

    #[test]
    fn append_ballistic_spheres_rejects_bad_inputs() {
        let spheres = [BallisticSphere {
            centre: [1.0, 2.0, 3.0],
            radius: 0.5,
            velocity: [0.0; 3],
        }];
        let mut mismatched = base_mesh();
        mismatched.normals.pop();
        let err = append_ballistic_spheres(&mut mismatched, &spheres, &DomainTransform::identity())
            .unwrap_err();
        assert!(matches!(err, FluidError::InvalidGeometry(_)));

        for bad in [
            BallisticSphere {
                centre: [f32::NAN, 0.0, 0.0],
                ..spheres[0]
            },
            BallisticSphere {
                radius: -0.1,
                ..spheres[0]
            },
            BallisticSphere {
                radius: f32::INFINITY,
                ..spheres[0]
            },
            BallisticSphere {
                velocity: [0.0, f32::INFINITY, 0.0],
                ..spheres[0]
            },
        ] {
            let mut mesh = base_mesh();
            let err = append_ballistic_spheres(&mut mesh, &[bad], &DomainTransform::identity())
                .unwrap_err();
            assert!(matches!(err, FluidError::InvalidGeometry(_)));
        }
    }
}
