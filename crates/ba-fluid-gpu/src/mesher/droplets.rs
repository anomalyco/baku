//! Ballistic primary water is independent of the whitewater pool. An
//! isolated parcel owns exactly its physical volume and is not represented
//! in the level set or its volume target. Tessellate after the grid filter:
//! its centre, normals and motion must never snap to the MC lattice.
use super::{FluidError, FluidMesh, FluidResult, IndexedVertex};
use glam::Vec3;
use std::sync::OnceLock;

struct Sphere {
    normals: Vec<Vec3>,
    indices: Vec<u32>,
    unit_volume: f32,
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
                        unit_volume += volume.abs();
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

pub(super) fn append(
    mesh: &mut FluidMesh,
    drops: &[IndexedVertex],
    max_vertices: u32,
    max_triangles: u32,
) -> FluidResult<()> {
    if drops.is_empty() {
        return Ok(());
    }
    let shell = sphere();
    let vertices = shell.normals.len() * drops.len();
    let indices = shell.indices.len() * drops.len();
    for (kind, needed, capacity) in [
        (
            "liquid and ballistic vertices",
            mesh.vertex_count() + vertices,
            max_vertices,
        ),
        (
            "liquid and ballistic triangles",
            mesh.triangle_count() + indices / 3,
            max_triangles,
        ),
    ] {
        if needed > capacity as usize {
            return Err(FluidError::BufferOverflow {
                kind,
                needed: needed as u64,
                capacity: u64::from(capacity),
            });
        }
    }
    mesh.positions.reserve(vertices);
    mesh.normals.reserve(vertices);
    mesh.velocities.reserve(vertices);
    mesh.indices.reserve(indices);
    for p in drops {
        let [x, y, z, vol] = p.pos;
        let centre = Vec3::new(x, y, z);
        let [u, v, w, _] = p.velocity;
        // Correct for the discrete volume of the tessellation.
        let radius = (vol / shell.unit_volume).cbrt();
        let offset = mesh.vertex_count() as u32;
        for &n in &shell.normals {
            mesh.positions.push((centre + n * radius).to_array());
            mesh.normals.push(n.to_array());
            mesh.velocities.push([u, v, w]);
        }
        mesh.indices
            .extend(shell.indices.iter().map(|&i| offset + i));
    }
    Ok(())
}
