use crate::{Face, Point, Result};
use glam::DVec3;

/// Closed tetrahedral cage fitted around a rest triangle surface.
#[derive(Clone, Debug)]
pub struct Cage {
    pub nodes: Vec<Point>,
    pub tets: Vec<[u32; 4]>,
    pub embedding: Vec<Embedding>,
}

/// Barycentric coordinates of one rest vertex in a cage tetrahedron.
#[derive(Clone, Copy, Debug)]
pub struct Embedding {
    pub ids: [u32; 4],
    pub weights: [f32; 4],
}

const CORNER_OFFSETS: [[usize; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [1, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [0, 1, 1],
    [1, 1, 1],
];

// Six cube faces split along matching min-min to max-max diagonals.
const FACE_TRIS: [[usize; 3]; 12] = [
    [0, 2, 6],
    [0, 6, 4],
    [1, 3, 7],
    [1, 7, 5],
    [0, 1, 5],
    [0, 5, 4],
    [2, 3, 7],
    [2, 7, 6],
    [0, 1, 3],
    [0, 3, 2],
    [4, 5, 7],
    [4, 7, 6],
];

fn cell_range(lo: f64, hi: f64, origin: f64, h: f64, dim: usize) -> (usize, usize) {
    let l = ((lo - origin) / h - 1e-6).floor();
    let u = ((hi - origin) / h + 1e-6).floor();
    (
        (l.max(0.0) as usize).min(dim - 1),
        (u.max(0.0) as usize).min(dim - 1),
    )
}

fn dvec(p: Point) -> DVec3 {
    DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2]))
}

fn tri_box_overlap(v0: DVec3, v1: DVec3, v2: DVec3, half: f64) -> bool {
    let eps = half * 1e-6 + 1e-12;
    let project = |axis: DVec3| -> bool {
        let p0 = v0.dot(axis);
        let p1 = v1.dot(axis);
        let p2 = v2.dot(axis);
        let lo = p0.min(p1).min(p2);
        let hi = p0.max(p1).max(p2);
        let radius = half * (axis.x.abs() + axis.y.abs() + axis.z.abs());
        lo <= radius + eps && hi >= -radius - eps
    };

    if !project(DVec3::X) || !project(DVec3::Y) || !project(DVec3::Z) {
        return false;
    }
    let normal = (v1 - v0).cross(v2 - v0);
    if !project(normal) {
        return false;
    }
    let edges = [v1 - v0, v2 - v1, v0 - v2];
    for edge in edges {
        if !project(edge.cross(DVec3::X))
            || !project(edge.cross(DVec3::Y))
            || !project(edge.cross(DVec3::Z))
        {
            return false;
        }
    }
    true
}

fn barycentric(nodes: &[Point], tet: &[u32; 4], point: Point) -> Option<[f64; 4]> {
    let p0 = dvec(nodes[tet[0] as usize]);
    let p1 = dvec(nodes[tet[1] as usize]);
    let p2 = dvec(nodes[tet[2] as usize]);
    let p3 = dvec(nodes[tet[3] as usize]);
    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let e3 = p3 - p0;
    let det = e1.dot(e2.cross(e3));
    if det.abs() <= 1e-18 {
        return None;
    }
    let d = dvec(point) - p0;
    let w1 = d.dot(e2.cross(e3)) / det;
    let w2 = e1.dot(d.cross(e3)) / det;
    let w3 = e1.dot(e2.cross(d)) / det;
    let w0 = 1.0 - w1 - w2 - w3;
    let tol = 1e-5;
    if w0 < -tol || w1 < -tol || w2 < -tol || w3 < -tol {
        return None;
    }
    Some([w0, w1, w2, w3])
}

impl Cage {
    /// Voxelize a closed triangle surface and its interior at the given
    /// longest-axis resolution, then build a conforming BCC tetrahedral cage
    /// and embed every rest vertex in it.
    pub fn generate(rest: &[Point], faces: &[Face], resolution: u32) -> Result<Self> {
        if !(1..=40).contains(&resolution) {
            return Err("softbody cage resolution must be between 1 and 40".into());
        }
        if rest.is_empty() || faces.is_empty() {
            return Err("softbody cage needs a non-empty closed mesh".into());
        }
        if rest
            .iter()
            .flatten()
            .any(|&x| !x.is_finite() || x.abs() > 1e6)
        {
            return Err("invalid softbody cage positions".into());
        }
        let count = rest.len();
        if faces.iter().flatten().any(|&i| i as usize >= count) {
            return Err("softbody cage face index out of range".into());
        }

        let mut min = DVec3::splat(f64::INFINITY);
        let mut max = DVec3::splat(f64::NEG_INFINITY);
        for &point in rest {
            let p = dvec(point);
            min = min.min(p);
            max = max.max(p);
        }
        let extent = max - min;
        let longest = extent.max_element();
        if longest <= 0.0 || !longest.is_finite() {
            return Err("softbody cage mesh has no volume".into());
        }
        let h = longest / f64::from(resolution);
        let mut dims = [0usize; 3];
        for (axis, dim) in dims.iter_mut().enumerate() {
            let e = extent[axis];
            *dim = if (e - longest).abs() <= longest * 1e-9 {
                resolution as usize
            } else {
                ((e / h).ceil() as usize).max(1)
            };
        }
        let [nx, ny, nz] = dims;
        let cells = nx * ny * nz;
        let cell_index = |ix: usize, iy: usize, iz: usize| ix + nx * (iy + ny * iz);

        let mut surface = vec![false; cells];
        for &[a, b, c] in faces {
            let p0 = dvec(rest[a as usize]);
            let p1 = dvec(rest[b as usize]);
            let p2 = dvec(rest[c as usize]);
            let lo_v = p0.min(p1).min(p2);
            let hi_v = p0.max(p1).max(p2);
            let (lx, hx) = cell_range(lo_v.x, hi_v.x, min.x, h, nx);
            let (ly, hy) = cell_range(lo_v.y, hi_v.y, min.y, h, ny);
            let (lz, hz) = cell_range(lo_v.z, hi_v.z, min.z, h, nz);
            let half = 0.5 * h;
            for iz in lz..=hz {
                for iy in ly..=hy {
                    for ix in lx..=hx {
                        let idx = cell_index(ix, iy, iz);
                        if surface[idx] {
                            continue;
                        }
                        let center = DVec3::new(
                            min.x + (ix as f64 + 0.5) * h,
                            min.y + (iy as f64 + 0.5) * h,
                            min.z + (iz as f64 + 0.5) * h,
                        );
                        if tri_box_overlap(p0 - center, p1 - center, p2 - center, half) {
                            surface[idx] = true;
                        }
                    }
                }
            }
        }

        // Empty cells connected to the grid boundary are outside the surface.
        let mut outside = vec![false; cells];
        let mut stack = Vec::new();
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    if ix == 0 || ix + 1 == nx || iy == 0 || iy + 1 == ny || iz == 0 || iz + 1 == nz
                    {
                        let idx = cell_index(ix, iy, iz);
                        if !surface[idx] {
                            outside[idx] = true;
                            stack.push(idx);
                        }
                    }
                }
            }
        }
        while let Some(idx) = stack.pop() {
            let ix = idx % nx;
            let rem = idx / nx;
            let iy = rem % ny;
            let iz = rem / ny;
            if ix > 0 {
                let n = idx - 1;
                if !surface[n] && !outside[n] {
                    outside[n] = true;
                    stack.push(n);
                }
            }
            if ix + 1 < nx {
                let n = idx + 1;
                if !surface[n] && !outside[n] {
                    outside[n] = true;
                    stack.push(n);
                }
            }
            if iy > 0 {
                let n = idx - nx;
                if !surface[n] && !outside[n] {
                    outside[n] = true;
                    stack.push(n);
                }
            }
            if iy + 1 < ny {
                let n = idx + nx;
                if !surface[n] && !outside[n] {
                    outside[n] = true;
                    stack.push(n);
                }
            }
            if iz > 0 {
                let n = idx - nx * ny;
                if !surface[n] && !outside[n] {
                    outside[n] = true;
                    stack.push(n);
                }
            }
            if iz + 1 < nz {
                let n = idx + nx * ny;
                if !surface[n] && !outside[n] {
                    outside[n] = true;
                    stack.push(n);
                }
            }
        }

        let sx = nx + 1;
        let sy = ny + 1;
        let corner_index = |x: usize, y: usize, z: usize| x + sx * (y + sy * z);
        let mut corner_ids = vec![u32::MAX; sx * (ny + 1) * (nz + 1)];
        let mut cell_tet = vec![u32::MAX; cells];
        let mut nodes: Vec<Point> = Vec::new();
        let mut tets: Vec<[u32; 4]> = Vec::new();

        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let cell = cell_index(ix, iy, iz);
                    if outside[cell] {
                        continue;
                    }
                    let mut corners = [0u32; 8];
                    for (local, off) in CORNER_OFFSETS.iter().enumerate() {
                        let x = ix + off[0];
                        let y = iy + off[1];
                        let z = iz + off[2];
                        let ci = corner_index(x, y, z);
                        let mut id = corner_ids[ci];
                        if id == u32::MAX {
                            id = nodes.len() as u32;
                            corner_ids[ci] = id;
                            nodes.push([
                                (min.x + x as f64 * h) as f32,
                                (min.y + y as f64 * h) as f32,
                                (min.z + z as f64 * h) as f32,
                            ]);
                        }
                        corners[local] = id;
                    }
                    let center = nodes.len() as u32;
                    nodes.push([
                        (min.x + (ix as f64 + 0.5) * h) as f32,
                        (min.y + (iy as f64 + 0.5) * h) as f32,
                        (min.z + (iz as f64 + 0.5) * h) as f32,
                    ]);
                    cell_tet[cell] = tets.len() as u32;
                    for tri in FACE_TRIS {
                        let mut tet = [center, corners[tri[0]], corners[tri[1]], corners[tri[2]]];
                        let p0 = dvec(nodes[tet[0] as usize]);
                        let p1 = dvec(nodes[tet[1] as usize]);
                        let p2 = dvec(nodes[tet[2] as usize]);
                        let p3 = dvec(nodes[tet[3] as usize]);
                        if (p1 - p0).dot((p2 - p0).cross(p3 - p0)) < 0.0 {
                            tet.swap(2, 3);
                        }
                        tets.push(tet);
                    }
                }
            }
        }

        let mut embedding = Vec::with_capacity(rest.len());
        for (vi, &point) in rest.iter().enumerate() {
            let p = dvec(point);
            let fx = ((p.x - min.x) / h).floor();
            let fy = ((p.y - min.y) / h).floor();
            let fz = ((p.z - min.z) / h).floor();
            let base_x = (fx.max(0.0) as usize).min(nx - 1);
            let base_y = (fy.max(0.0) as usize).min(ny - 1);
            let base_z = (fz.max(0.0) as usize).min(nz - 1);
            let mut found = None;
            'search: for radius in 0..=2isize {
                for dz in -radius..=radius {
                    for dy in -radius..=radius {
                        for dx in -radius..=radius {
                            if dx.abs().max(dy.abs()).max(dz.abs()) != radius {
                                continue;
                            }
                            let x = base_x as isize + dx;
                            let y = base_y as isize + dy;
                            let z = base_z as isize + dz;
                            if x < 0
                                || y < 0
                                || z < 0
                                || x >= nx as isize
                                || y >= ny as isize
                                || z >= nz as isize
                            {
                                continue;
                            }
                            let cell = cell_index(x as usize, y as usize, z as usize);
                            let start = cell_tet[cell];
                            if start == u32::MAX {
                                continue;
                            }
                            for &tet in &tets[start as usize..start as usize + 12] {
                                if let Some(weights) = barycentric(&nodes, &tet, point) {
                                    found = Some((tet, weights));
                                    break 'search;
                                }
                            }
                        }
                    }
                }
            }
            let Some((ids, mut weights)) = found else {
                return Err(format!(
                    "softbody vertex {vi} is outside the generated cage"
                ));
            };
            let mut sum = 0.0;
            for w in &mut weights {
                if *w < 0.0 {
                    *w = 0.0;
                }
                sum += *w;
            }
            if sum <= 0.0 {
                return Err(format!("softbody vertex {vi} has degenerate embedding"));
            }
            let mut cast = [0.0f32; 4];
            for (dst, w) in cast.iter_mut().zip(weights) {
                *dst = (w / sum) as f32;
            }
            let cast_sum: f32 = cast.iter().sum();
            for w in &mut cast {
                *w /= cast_sum;
            }
            embedding.push(Embedding { ids, weights: cast });
        }

        Ok(Self {
            nodes,
            tets,
            embedding,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Face, Point};

    fn cube() -> (Vec<Point>, Vec<Face>) {
        let rest = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        let faces = vec![
            [0, 1, 2],
            [0, 2, 3],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 2, 6],
            [3, 6, 7],
            [0, 3, 7],
            [0, 7, 4],
            [1, 2, 6],
            [1, 6, 5],
        ];
        (rest, faces)
    }

    #[test]
    fn generates_closed_cage_and_embeds_vertices() {
        let (rest, faces) = cube();
        let cage = Cage::generate(&rest, &faces, 4).unwrap();
        assert!(!cage.nodes.is_empty());
        assert!(!cage.tets.is_empty());
        assert_eq!(cage.tets.len() % 12, 0);
        assert_eq!(cage.embedding.len(), rest.len());

        for tet in &cage.tets {
            assert!(tet.iter().all(|&id| (id as usize) < cage.nodes.len()));
            for (a, &va) in tet.iter().enumerate() {
                for &vb in &tet[a + 1..] {
                    assert_ne!(va, vb);
                }
            }
        }
        for (i, embedding) in cage.embedding.iter().enumerate() {
            let sum: f32 = embedding.weights.iter().sum();
            assert!((sum - 1.0).abs() < 1e-4, "weights sum {sum}");
            let mut p = [0.0f32; 3];
            for (&id, &w) in embedding.ids.iter().zip(&embedding.weights) {
                assert!(w >= 0.0);
                let node = cage.nodes[id as usize];
                p[0] += w * node[0];
                p[1] += w * node[1];
                p[2] += w * node[2];
            }
            assert!(
                p.iter().zip(rest[i]).all(|(&a, b)| (a - b).abs() < 1e-4),
                "vertex {i} embed mismatch: {p:?} vs {:?}",
                rest[i]
            );
            assert!(cage.tets.contains(&embedding.ids));
        }
    }

    #[test]
    fn translated_mesh_and_resolution_one() {
        let (rest, faces) = cube();
        let shifted: Vec<Point> = rest
            .iter()
            .map(|p| [p[0] - 3.5, p[1] + 2.25, p[2] - 1.75])
            .collect();
        for resolution in [1, 3, 40] {
            let cage = Cage::generate(&shifted, &faces, resolution).unwrap();
            assert_eq!(cage.embedding.len(), shifted.len());
            for (point, embedding) in shifted.iter().zip(&cage.embedding) {
                let mut p = [0.0f32; 3];
                for (&id, &w) in embedding.ids.iter().zip(&embedding.weights) {
                    let node = cage.nodes[id as usize];
                    p[0] += w * node[0];
                    p[1] += w * node[1];
                    p[2] += w * node[2];
                }
                assert!(p.iter().zip(point).all(|(&a, &b)| (a - b).abs() < 2e-4));
            }
        }
    }

    #[test]
    fn rejects_invalid_inputs() {
        let (rest, faces) = cube();
        assert!(Cage::generate(&rest, &faces, 0).is_err());
        assert!(Cage::generate(&rest, &faces, 41).is_err());
        assert!(Cage::generate(&[], &faces, 4).is_err());
        assert!(Cage::generate(&rest, &[], 4).is_err());
        assert!(Cage::generate(&rest, &[[0, 1, 99]], 4).is_err());
        let mut bad = rest.clone();
        bad[0][0] = f32::NAN;
        assert!(Cage::generate(&bad, &faces, 4).is_err());
        let flat = vec![[0.0, 0.0, 0.0]; 3];
        assert!(Cage::generate(&flat, &[[0, 1, 2]], 4).is_err());
    }
}
