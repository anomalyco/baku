//! The MAC estimate predates the final sweep and the mesher's filtering.
//! Reconcile just the exported copy against the actual welded triangles.
//! Sparse XY bins support both closest-point queries and vertical rays.
use super::FluidMesh;
use crate::{GpuWhitewater, sequence::PointFields};
use glam::{IVec2, Vec3};
use std::collections::HashMap;

struct Interface<'a> {
    mesh: &'a FluidMesh,
    columns: HashMap<IVec2, Vec<u32>>,
    dx: f32,
}

impl<'a> Interface<'a> {
    fn new(mesh: &'a FluidMesh, dx: f32) -> Self {
        let mut grid = Self {
            mesh,
            columns: HashMap::new(),
            dx,
        };
        for i in 0..mesh.triangle_count() as u32 {
            let [a, b, c] = grid.triangle(i);
            let lo = grid.cell(a.min(b).min(c));
            let hi = grid.cell(a.max(b).max(c));
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    grid.columns.entry(IVec2::new(x, y)).or_default().push(i);
                }
            }
        }
        grid
    }

    fn cell(&self, p: Vec3) -> IVec2 {
        (p.truncate() / self.dx).floor().as_ivec2()
    }

    fn triangle(&self, id: u32) -> [Vec3; 3] {
        std::array::from_fn(|j| {
            Vec3::from(self.mesh.positions[self.mesh.indices[id as usize * 3 + j] as usize])
        })
    }

    // Signed crossings of a +Z ray: nearest normals are ambiguous on a
    // fold and a parity test would cancel overlapping closed components.
    fn submerged(&self, p: Vec3) -> bool {
        let Some(column) = self.columns.get(&self.cell(p)) else {
            return false;
        };
        let mut winding = 0;
        'face: for &i in column {
            let [a, b, c] = self.triangle(i);
            if a.z.max(b.z).max(c.z) <= p.z {
                continue;
            }
            // Double precision and half-open top/left edge ownership
            // count a ray through a shared diagonal exactly once.
            let [a, mut b, mut c] = [a, b, c].map(|v| v.as_dvec3() - p.as_dvec3());
            let area = (b - a).cross(c - a).z;
            if area == 0. {
                continue;
            }
            if area < 0. {
                std::mem::swap(&mut b, &mut c);
            }
            let mut height = 0.;
            for (u, v, z) in [(b, c, a.z), (c, a, b.z), (a, b, c.z)] {
                let edge = u.x * v.y - u.y * v.x;
                if edge < 0. || (edge == 0. && (u.y > v.y || (u.y == v.y && u.x >= v.x))) {
                    continue 'face;
                }
                height += edge * z;
            }
            if height > 0. {
                winding += if area > 0. { 1 } else { -1 };
            }
        }
        winding != 0
    }

    // Within the band we only need a witness, not the closest face.
    fn contact(&self, p: Vec3, band: f32, reach: f32) -> Option<Vec3> {
        let cell = self.cell(p);
        let lo = self.cell(p - Vec3::splat(reach));
        let hi = self.cell(p + Vec3::splat(reach));
        let mut best = reach * reach;
        let mut hit = None;
        // Visit the home column first: most films need just this one.
        let nearby = (lo.y..=hi.y).flat_map(|y| (lo.x..=hi.x).map(move |x| IVec2::new(x, y)));
        for key in std::iter::once(cell).chain(nearby.filter(|&q| q != cell)) {
            let Some(column) = self.columns.get(&key) else {
                continue;
            };
            for &i in column {
                let [a, b, c] = self.triangle(i);
                let bounds = p.clamp(a.min(b).min(c), a.max(b).max(c));
                if p.distance_squared(bounds) > best {
                    continue;
                }
                let q = closest(p, a, b, c);
                let d2 = p.distance_squared(q);
                if d2 <= band * band {
                    return Some(q);
                }
                if d2 <= best {
                    best = d2;
                    hit = Some(q);
                }
            }
        }
        hit
    }
}

// Project onto the face if within its three half-planes. Otherwise the
// closest point lies on an edge (also handles collapsed triangles).
fn closest(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let n = (b - a).cross(c - a);
    let area2 = n.length_squared();
    let side = |u: Vec3, v: Vec3| (v - u).cross(p - u).dot(n);
    if area2 > 0. && side(a, b) >= 0. && side(b, c) >= 0. && side(c, a) >= 0. {
        return p - n * ((p - a).dot(n) / area2);
    }
    let mut q = a;
    for (u, v) in [(a, b), (b, c), (c, a)] {
        let edge = v - u;
        let t = (p - u).dot(edge) / edge.length_squared().max(f32::MIN_POSITIVE);
        let candidate = u + t.clamp(0., 1.) * edge;
        if candidate.distance_squared(p) < q.distance_squared(p) {
            q = candidate;
        }
    }
    q
}

pub(crate) fn reconcile(
    mesh: &FluidMesh,
    points: &mut [GpuWhitewater],
    fields: &mut PointFields,
    dx: f32,
) {
    if !points.iter().any(|p| p.vel_kind[3] != 0.) {
        return;
    }
    let grid = Interface::new(mesh, dx);
    let band = 0.8 * dx;
    let reach = 1.5 * dx;
    let mut wall = None;
    let mut fog = None;
    for (name, values) in fields {
        match *name {
            "wall_limit" => wall = Some(values),
            "fog_radius" => fog = Some(values),
            _ => {}
        }
    }
    for (i, w) in points.iter_mut().enumerate() {
        let [x, y, z, _] = w.pos_life;
        let p = Vec3::new(x, y, z);
        let kind = &mut w.vel_kind[3];
        let mut moved = 0.;
        // Keep immersed gas intact. Film buried by the final sweep
        // entrains instead of being dragged back through the liquid.
        let bubble = *kind == 2.;
        if *kind != 0. && !(bubble && grid.submerged(p)) {
            let hit = grid.contact(p, band, reach);
            if hit.is_some_and(|q| q.distance_squared(p) <= band * band) {
                *kind = 1.;
            } else if !bubble && grid.submerged(p) {
                *kind = 2.;
            } else {
                *kind = 0.;
                if let Some(q) = hit {
                    // Reattach within the MAC recovery distance. Keep some
                    // separation so rims don't collapse onto one contour.
                    let gap = wall.as_ref().map_or(f32::INFINITY, |v| v[i]);
                    let d = p.distance(q);
                    let travel = (0.75 * d).min((gap - w.meta[0]).max(0.));
                    let projected = p + (q - p) * (travel / d);
                    if projected.distance_squared(q) <= band * band {
                        moved = projected.distance(p);
                        w.pos_life[..3].copy_from_slice(&projected.to_array());
                        *kind = 1.;
                        if let Some(limit) = &mut wall {
                            limit[i] -= moved;
                        }
                    }
                }
            }
        }
        // Preserve age, volume, optical fade and slot. The wall SDF is
        // 1-Lipschitz; debit the movement from the fog's clearance too.
        if let Some(radii) = &mut fog {
            radii[i] = if *kind == 1. {
                (radii[i] - moved).max(0.)
            } else {
                0.
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_distance_to_final_faces_controls_film_and_fog() {
        // Broad facets: the vertical ray hits a shared diagonal.
        let mesh = FluidMesh {
            positions: vec![
                [-4., -4., 0.],
                [4., -4., 0.],
                [4., 4., 0.],
                [-4., 4., 0.],
                [-4., -4., -4.],
                [4., -4., -4.],
                [4., 4., -4.],
                [-4., 4., -4.],
            ],
            indices: vec![
                0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6, 0, 4, 5, 0, 5, 1, 1, 5, 6, 1, 6, 2, 2, 6, 7, 2,
                7, 3, 3, 7, 4, 3, 4, 0,
            ],
            ..Default::default()
        };
        let drop = |z, kind| GpuWhitewater {
            pos_life: [0., 0., z, 1.],
            vel_kind: [1., 2., 3., kind],
            meta: [0.1, 1., 0., 4.],
        };
        let mut points = [
            drop(0.1, 1.),
            drop(-0.79, 1.),
            drop(-0.81, 1.),
            drop(1.2, 1.),
            drop(1.51, 1.),
            drop(-4.9, 1.),
            drop(0.1, 2.),
            drop(-0.1, 2.),
            drop(1.4, 1.),
        ];
        let mut fields = vec![("fog_radius", vec![0.3; 9]), ("wall_limit", vec![2.; 9])];
        fields[1].1[8] = 0.25;
        reconcile(&mesh, &mut points, &mut fields, 1.);
        assert_eq!(
            points.map(|p| p.vel_kind[3]),
            [1., 1., 2., 1., 0., 1., 1., 2., 0.]
        );
        assert!(points[3].pos_life[2].abs() < 0.8);
        assert!((points[5].pos_life[2] + 4.).abs() < 0.8);
        assert!((fields[1].1[3] - 1.1).abs() < 1e-5);
        assert_eq!(fields[0].1, [0.3, 0.3, 0., 0., 0., 0., 0.3, 0., 0.]);
        assert_eq!(points[8].pos_life[2], 1.4, "can't project through a wall");
    }

    #[test]
    fn tilted_face_edges_and_vertices() {
        let [a, b, c] = [Vec3::ZERO, Vec3::X, Vec3::Y + Vec3::Z];
        assert_eq!(
            closest(Vec3::new(0.2, 0.5, 0.), a, b, c),
            Vec3::new(0.2, 0.25, 0.25)
        );
        assert_eq!(closest(Vec3::new(-1., 0.5, 0.5), a, b, c), 0.5 * c);
        assert_eq!(closest(Vec3::new(2., 0., 0.), a, b, c), b);
    }
}
