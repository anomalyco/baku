use anyhow::{Result, ensure};

/// Verify that `mesh` is a closed, consistently oriented, manifold surface.
///
/// The check runs in near-linear time using flat arrays: duplicate faces and
/// directed half-edges are detected by sorting, half-edge pairing is verified
/// against the reverse direction, and the face fan around every vertex must be
/// a single cycle. Outer shells must wind outward and nested cavities inward.
pub fn check_closed(mesh: &crate::Mesh) -> Result<()> {
    mesh.validate()?;

    let triangles = &mesh.triangles;
    let positions = &mesh.positions;
    let tri_count = triangles.len();
    let corner_count = tri_count
        .checked_mul(3)
        .ok_or_else(|| anyhow::anyhow!("mesh is too large"))?;

    // Duplicate faces: the same unordered vertex triple may occur only once.
    let mut faces = Vec::with_capacity(tri_count);
    for &[a, b, c] in triangles {
        let mut sorted = [a, b, c];
        sorted.sort_unstable();
        faces.push(((sorted[0] as u128) << 64) | ((sorted[1] as u128) << 32) | sorted[2] as u128);
    }
    faces.sort_unstable();
    for pair in faces.windows(2) {
        ensure!(pair[0] != pair[1], "duplicate face");
    }

    // Directed half-edges, each carrying the corner (3 * triangle + local
    // index) of its origin vertex.
    let mut half_edges: Vec<u128> = Vec::with_capacity(corner_count);
    for (t, &[a, b, c]) in triangles.iter().enumerate() {
        let base = (t * 3) as u128;
        for (i, (u, v)) in [(a, b), (b, c), (c, a)].into_iter().enumerate() {
            let key = ((u as u64) << 32) | v as u64;
            half_edges.push(((key as u128) << 32) | (base + i as u128));
        }
    }
    half_edges.sort_unstable();
    for pair in half_edges.windows(2) {
        ensure!(
            (pair[0] >> 32) != (pair[1] >> 32),
            "duplicate directed edge"
        );
    }

    // Each directed edge (u, v) must have exactly one reverse (v, u).
    // Across that edge, the triangle corner at u moves to the next triangle
    // corner around u, forming a permutation of all corners.
    let mut next_corner = vec![u32::MAX; corner_count];
    for &entry in &half_edges {
        let key = (entry >> 32) as u64;
        let corner = entry as u32;
        let u = (key >> 32) as u32;
        let v = key as u32;
        let reverse_key = ((v as u64) << 32) | u as u64;
        let target = (reverse_key as u128) << 32;
        let pos = half_edges.partition_point(|&e| e < target);
        ensure!(
            pos < half_edges.len() && (half_edges[pos] >> 32) as u64 == reverse_key,
            "open or inconsistently oriented edge"
        );
        let reverse_corner = half_edges[pos] as u32;
        let reverse_tri = reverse_corner / 3;
        let reverse_local = reverse_corner % 3;
        let adjacent = reverse_tri * 3 + (reverse_local + 1) % 3;
        next_corner[corner as usize] = adjacent;
    }

    // Traverse the corner permutation. A vertex with k incident faces must
    // have exactly one cycle of length k; two cycles at one vertex are a
    // non-manifold bow-tie (disconnected vertex fan).
    let mut seen = vec![false; corner_count];
    let mut cycles_per_vertex = vec![0u32; positions.len()];
    for start in 0..corner_count {
        if seen[start] {
            continue;
        }
        let mut c = start;
        loop {
            if seen[c] {
                break;
            }
            seen[c] = true;
            let n = next_corner[c] as usize;
            ensure!(n < corner_count, "unpaired corner");
            c = n;
        }
        ensure!(c == start, "invalid vertex fan cycle");
        let tri = start / 3;
        let local = start % 3;
        let vertex = triangles[tri][local] as usize;
        let count = &mut cycles_per_vertex[vertex];
        *count += 1;
        ensure!(*count == 1, "disconnected vertex fan");
    }

    ensure!(
        cycles_per_vertex.iter().all(|&n| n == 1),
        "unreferenced vertex"
    );
    // Sum around a different local origin for each edge-connected shell.
    // A cavity has negative signed volume, a disconnected outer solid may not.
    use glam::DVec3;
    struct Shell {
        faces: Vec<usize>,
        lo: DVec3,
        hi: DVec3,
        outward: bool,
    }
    let points = |i: usize| triangles[i].map(|v| DVec3::from(positions[v as usize].map(f64::from)));
    let mut visited = vec![false; tri_count];
    let mut shells = Vec::new();
    for start in 0..tri_count {
        if visited[start] {
            continue;
        }
        let origin = points(start)[0];
        let mut lo = origin;
        let mut hi = origin;
        let mut volume = 0.;
        let mut absolute = 0.;
        let mut faces = vec![start];
        visited[start] = true;
        let mut head = 0;
        while head < faces.len() {
            let i = faces[head];
            head += 1;
            let [a, b, c] = points(i);
            lo = lo.min(a).min(b).min(c);
            hi = hi.max(a).max(b).max(c);
            let term = (a - origin).dot((b - origin).cross(c - origin));
            volume += term;
            absolute += term.abs();
            for &corner in &next_corner[i * 3..i * 3 + 3] {
                let other = corner as usize / 3;
                if !visited[other] {
                    visited[other] = true;
                    faces.push(other);
                }
            }
        }
        ensure!(
            volume.is_finite() && volume.abs() > 256. * f64::EPSILON * absolute,
            "zero signed volume"
        );
        shells.push(Shell {
            faces,
            lo,
            hi,
            outward: volume > 0.,
        });
    }
    // Only bounding boxes containing a whole shell can be its parents.
    // Test actual enclosure by solid angle; AABBs alone fail for torus holes.
    shells.sort_unstable_by(|x, y| x.lo.x.total_cmp(&y.lo.x));
    for (i, shell) in shells.iter().enumerate() {
        let p = points(shell.faces[0])[0];
        let mut outer = true;
        for parent in &shells[..i] {
            if !parent.lo.cmple(shell.lo).all() || !parent.hi.cmpge(shell.hi).all() {
                continue;
            }
            let half_angle = parent
                .faces
                .iter()
                .map(|&f| {
                    let [a, b, c] = points(f).map(|v| v - p);
                    let (x, y, z) = (a.length(), b.length(), c.length());
                    a.dot(b.cross(c))
                        .atan2(x * y * z + a.dot(b) * z + b.dot(c) * x + c.dot(a) * y)
                })
                .sum::<f64>();
            if half_angle.abs() > std::f64::consts::PI {
                outer = !outer;
            }
        }
        ensure!(shell.outward == outer, "inverted shell winding");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::check_closed;
    use crate::Mesh;

    fn cube() -> Mesh {
        let positions = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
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
            [1, 2, 6],
            [1, 6, 5],
        ];
        Mesh {
            positions,
            triangles,
            materials: Vec::new(),
            uvs: Vec::new(),
        }
    }

    fn orient_outward(mesh: &mut Mesh, faces: &[[u32; 3]]) {
        let mut centroid = [0.0f64; 3];
        let mut vertex_count = 0usize;
        for &[ia, ib, ic] in faces {
            for index in [ia, ib, ic] {
                let p = mesh.positions[index as usize];
                for axis in 0..3 {
                    centroid[axis] += f64::from(p[axis]);
                }
                vertex_count += 1;
            }
        }
        let inv = 1.0 / vertex_count as f64;
        let centroid = centroid.map(|v| v * inv);
        let mut triangles = Vec::with_capacity(faces.len());
        for &[ia, ib, ic] in faces {
            let a = mesh.positions[ia as usize];
            let b = mesh.positions[ib as usize];
            let c = mesh.positions[ic as usize];
            let to_f64 = |p: [f32; 3]| [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])];
            let a = to_f64(a);
            let b = to_f64(b);
            let c = to_f64(c);
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let normal = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];
            let inward = [centroid[0] - a[0], centroid[1] - a[1], centroid[2] - a[2]];
            let dot = normal[0] * inward[0] + normal[1] * inward[1] + normal[2] * inward[2];
            if dot > 0.0 {
                triangles.push([ia, ic, ib]);
            } else {
                triangles.push([ia, ib, ic]);
            }
        }
        mesh.triangles = triangles;
    }

    fn tetra() -> Mesh {
        let positions = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let mut mesh = Mesh {
            positions,
            triangles: Vec::new(),
            materials: Vec::new(),
            uvs: Vec::new(),
        };
        orient_outward(&mut mesh, &[[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 3, 2]]);
        mesh
    }

    #[test]
    fn accepts_outward_cube_and_inward_cavity() {
        let mut mesh = cube();
        check_closed(&mesh).unwrap();

        for tri in &mut mesh.triangles {
            tri.swap(1, 2);
        }
        assert!(check_closed(&mesh).is_err());
        let mut loose = cube();
        loose.positions.push([1e8, 3e7, 7e7]);
        assert!(check_closed(&loose).is_err());
        let mut mixed = cube();
        mixed
            .positions
            .extend(mesh.positions.iter().map(|p| [p[0] + 5., p[1], p[2]]));
        mixed
            .triangles
            .extend(mesh.triangles.iter().map(|tri| tri.map(|i| i + 8)));
        assert!(check_closed(&mixed).is_err());

        // A hollow solid: outward outer shell plus inward inner shell.
        let outer = cube();
        let mut hollow = outer.clone();
        let offset = hollow.positions.len() as u32;
        let inner_positions: Vec<[f32; 3]> = outer
            .positions
            .iter()
            .map(|p| [0.25 + p[0] * 0.5, 0.25 + p[1] * 0.5, 0.25 + p[2] * 0.5])
            .collect();
        hollow.positions.extend(inner_positions);
        for tri in &outer.triangles {
            let mapped = tri.map(|i| i + offset);
            let reversed = [mapped[0], mapped[2], mapped[1]];
            hollow.triangles.push(reversed);
        }
        check_closed(&hollow).unwrap();
    }

    #[test]
    fn rejects_open_and_misoriented_edges() {
        let mut open = cube();
        open.triangles.pop();
        assert!(check_closed(&open).is_err());

        let mut flipped = cube();
        flipped.triangles[0].swap(1, 2);
        assert!(check_closed(&flipped).is_err());
    }

    #[test]
    fn rejects_duplicate_face() {
        let mut mesh = cube();
        let duplicate = mesh.triangles[0];
        mesh.triangles.push(duplicate);
        let error = check_closed(&mesh).unwrap_err().to_string();
        assert!(error.contains("duplicate face"), "{error}");
    }

    #[test]
    fn rejects_degenerate_triangle() {
        let mut mesh = cube();
        mesh.positions[1] = mesh.positions[0];
        assert!(check_closed(&mesh).is_err());

        let mut repeated_index = cube();
        repeated_index.triangles[0] = [0, 0, 1];
        assert!(check_closed(&repeated_index).is_err());
    }

    #[test]
    fn rejects_disconnected_vertex_fan() {
        let first = tetra();
        let mut mesh = Mesh {
            positions: first.positions.clone(),
            triangles: Vec::new(),
            materials: Vec::new(),
            uvs: Vec::new(),
        };
        // Second tetrahedron sharing only vertex 0 with the first.
        mesh.positions
            .extend([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]);
        let mut second = Mesh {
            positions: mesh.positions.clone(),
            triangles: Vec::new(),
            materials: Vec::new(),
            uvs: Vec::new(),
        };
        orient_outward(&mut second, &[[0, 4, 5], [0, 4, 6], [4, 5, 6], [0, 6, 5]]);
        mesh.triangles.extend(first.triangles);
        mesh.triangles.extend(second.triangles);
        let error = check_closed(&mesh).unwrap_err().to_string();
        assert!(error.contains("vertex fan"), "{error}");
    }

    #[test]
    fn rejects_zero_signed_volume() {
        let positions = vec![
            [0.0, 0.0, 0.0],  // N
            [0.0, 0.0, 0.0],  // S (distinct index, flattened onto N)
            [0.5, 0.0, 0.0],  // +X
            [-0.5, 0.0, 0.0], // -X
            [0.0, 0.5, 0.0],  // +Y
            [0.0, -0.5, 0.0], // -Y
        ];
        // Closed octahedron topology flattened into a plane.
        let triangles = vec![
            [0, 2, 4],
            [0, 4, 3],
            [0, 3, 5],
            [0, 5, 2],
            [1, 4, 2],
            [1, 3, 4],
            [1, 5, 3],
            [1, 2, 5],
        ];
        let mesh = Mesh {
            positions,
            triangles,
            materials: Vec::new(),
            uvs: Vec::new(),
        };
        let error = check_closed(&mesh).unwrap_err().to_string();
        assert!(error.contains("volume"), "{error}");
    }

    #[test]
    fn accepts_large_closed_mesh() {
        let nu = 320usize;
        let nv = 320usize;
        let mut positions = Vec::with_capacity(nu * nv);
        for i in 0..nu {
            let u = std::f64::consts::TAU * i as f64 / nu as f64;
            for j in 0..nv {
                let v = std::f64::consts::TAU * j as f64 / nv as f64;
                let ring = 1.0 + 0.35 * v.cos();
                positions.push([
                    (ring * u.cos()) as f32,
                    (ring * u.sin()) as f32,
                    (0.35 * v.sin()) as f32,
                ]);
            }
        }
        let mut triangles = Vec::with_capacity(nu * nv * 2);
        for i in 0..nu {
            let ni = (i + 1) % nu;
            for j in 0..nv {
                let nj = (j + 1) % nv;
                let a = (i * nv + j) as u32;
                let b = (ni * nv + j) as u32;
                let c = (ni * nv + nj) as u32;
                let d = (i * nv + nj) as u32;
                triangles.push([a, b, c]);
                triangles.push([a, c, d]);
            }
        }
        assert!(triangles.len() > 200_000);
        let mesh = Mesh {
            positions,
            triangles,
            materials: Vec::new(),
            uvs: Vec::new(),
        };
        check_closed(&mesh).unwrap();
    }
}
