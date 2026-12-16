//! Ballistic primary water is independent of the whitewater pool. An
//! isolated parcel owns exactly its physical volume and is not represented
//! in the level set or its volume target. Tessellate after the grid filter:
//! its centre, normals and motion must never snap to the MC lattice.
use super::{Barrier, ColliderPose, ColliderShape, DropRecord, FluidError, FluidMesh, FluidResult};
use glam::{DVec3, Vec3};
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

pub(super) fn append(
    mesh: &mut FluidMesh,
    records: &[DropRecord],
    max_vertices: u32,
    max_triangles: u32,
    shapes: &[(&ColliderShape, ColliderPose)],
) -> FluidResult<()> {
    if records.is_empty() {
        return Ok(());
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
    let vertices = count * shell.normals.len();
    mesh.positions.reserve(vertices);
    mesh.normals.reserve(vertices);
    mesh.velocities.reserve(vertices);
    mesh.indices.reserve(count * shell.indices.len());
    for p in drops.into_iter().take(count) {
        let centre = p.centre.as_vec3();
        let velocity = (p.momentum / p.mass).as_vec3().to_array();
        let offset = mesh.vertex_count() as u32;
        for &n in &shell.normals {
            mesh.positions.push((centre + n * p.radius).to_array());
            mesh.normals.push(n.to_array());
            mesh.velocities.push(velocity);
        }
        mesh.indices
            .extend(shell.indices.iter().map(|&i| offset + i));
    }
    Ok(())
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
}
