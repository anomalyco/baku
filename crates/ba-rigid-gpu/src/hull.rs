//! Deterministic incremental hull construction for Blender point clouds.
use crate::Shape;
use anyhow::{Result, ensure};
use glam::{DVec3, Vec3};
use std::collections::BTreeMap;

pub(crate) const MAX_HULL_FACES: usize = 64;

fn normal(p: &[DVec3], f: [u32; 3]) -> DVec3 {
    let [a, b, c] = f.map(|i| p[i as usize]);
    (b - a).cross(c - a).normalize_or_zero()
}

pub(crate) fn validate(vertices: &[Vec3], faces: &[[u32; 3]]) -> Result<()> {
    ensure!(
        faces.len() <= MAX_HULL_FACES,
        "convex hull exceeds {MAX_HULL_FACES} triangles"
    );
    let p: Vec<_> = vertices.iter().map(|v| v.as_dvec3()).collect();
    let tolerance = p.iter().map(|v| v.distance(p[0])).fold(0.0, f64::max) * 1e-6;
    for &f in faces {
        let n = normal(&p, f);
        ensure!(
            p.iter().all(|v| n.dot(*v - p[f[0] as usize]) <= tolerance),
            "expected an outward-wound convex hull"
        );
    }
    Ok(())
}

impl Shape {
    /// Build a solid convex hull from points, independently of the source
    /// mesh topology. Reject excessive SAT work before submitting shaders.
    pub fn convex_hull(points: &[Vec3]) -> Result<Self> {
        ensure!(
            (4..=4096).contains(&points.len()) && points.iter().all(|v| v.is_finite()),
            "expected 4..4096 finite hull points"
        );
        let p: Vec<_> = points.iter().map(|v| v.as_dvec3()).collect();
        let farthest = |distance: &dyn Fn(DVec3) -> f64| {
            (0..p.len())
                .max_by(|&i, &j| distance(p[i]).total_cmp(&distance(p[j])))
                .unwrap()
        };
        let a = farthest(&|v| -v.x);
        let b = farthest(&|v| v.distance_squared(p[a]));
        let line = p[b] - p[a];
        let c = farthest(&|v| line.cross(v - p[a]).length_squared());
        let axis = line.cross(p[c] - p[a]).normalize_or_zero();
        let d = farthest(&|v| axis.dot(v - p[a]).abs());
        let eps = line.length() * 1e-8;
        ensure!(axis.dot(p[d] - p[a]).abs() > eps, "degenerate convex hull");
        let inside = (p[a] + p[b] + p[c] + p[d]) * 0.25;
        let orient = |mut f: [u32; 3]| {
            if normal(&p, f).dot(inside - p[f[0] as usize]) > 0.0 {
                f.swap(1, 2);
            }
            f
        };
        let [a, b, c, d] = [a, b, c, d].map(|i| i as u32);
        let mut faces = vec![[a, b, c], [a, c, d], [a, d, b], [b, d, c]];
        for f in &mut faces {
            *f = orient(*f);
        }
        for (i, &v) in p.iter().enumerate() {
            let mut rim = BTreeMap::new();
            faces.retain(|&f| {
                if normal(&p, f).dot(v - p[f[0] as usize]) <= eps {
                    return true;
                }
                for k in 0..3 {
                    let (u, w) = (f[k], f[(k + 1) % 3]);
                    if rim.remove(&(w, u)).is_none() {
                        rim.insert((u, w), ());
                    }
                }
                false
            });
            faces.extend(rim.into_keys().map(|(u, w)| orient([u, w, i as u32])));
            ensure!(
                faces.len() <= MAX_HULL_FACES * 4,
                "hull construction exceeds feature budget"
            );
        }
        ensure!(
            faces.len() <= MAX_HULL_FACES,
            "convex hull exceeds {MAX_HULL_FACES} triangles"
        );
        let mut vertices = Vec::new();
        let mut indices = BTreeMap::new();
        for i in faces.iter_mut().flatten() {
            *i = *indices.entry(*i).or_insert_with(|| {
                vertices.push(points[*i as usize]);
                vertices.len() as u32 - 1
            });
        }
        Ok(Self::Hull { vertices, faces })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interior_and_duplicate_points_do_not_become_faces() {
        let shape = Shape::convex_hull(&[
            Vec3::ZERO,
            Vec3::X,
            Vec3::Y,
            Vec3::Z,
            Vec3::splat(0.2),
            Vec3::Z,
        ])
        .unwrap();
        let Shape::Hull { vertices, faces } = shape else {
            unreachable!()
        };
        assert_eq!((vertices.len(), faces.len()), (4, 4));
        validate(&vertices, &faces).unwrap();
        let mut dent = vertices.clone();
        dent.push(Vec3::splat(2.));
        assert!(validate(&dent, &faces).is_err());
    }
}
