//! Rest-pose anchor for snow shading on carried surfaces.
//!
//! Frost, clods and ice facets on a coat or a shovel have to ride along with
//! it. Every tracked vertex therefore keeps where it sat in the first pose and
//! how deep a fold it lies in, once, and the contact shader reads nothing that
//! changes with the pose.

use glam::Vec3;
use rayon::prelude::*;
use std::collections::HashMap;

/// Curvature (1/m) at which a fold starts and finishes counting as a crease.
const CREASE: [f32; 2] = [15.0, 90.0];
/// How far snow banks up around a crease, metres.
const CREASE_REACH: f32 = 0.008;

/// Rest position in metres (xyz) and crease depth in `[0, 1]` (w) per vertex.
pub fn contact_rest(vertices: &[[f32; 3]], triangles: &[[u32; 3]]) -> Vec<[f32; 4]> {
    // Seams split vertices; folds must not stop there.
    let mut ids = HashMap::with_capacity(vertices.len());
    let mut points = Vec::with_capacity(vertices.len());
    let weld: Vec<usize> = vertices
        .iter()
        .map(|p| {
            *ids.entry(p.map(|x| (x + 0.0).to_bits())).or_insert_with(|| {
                points.push(Vec3::from(*p));
                points.len() - 1
            })
        })
        .collect();

    let mut normals = vec![Vec3::ZERO; points.len()];
    let mut edges = Vec::with_capacity(triangles.len() * 6);
    for t in triangles {
        let t = t.map(|i| weld.get(i as usize).copied());
        let [Some(a), Some(b), Some(c)] = t else {
            continue;
        };
        let n = (points[b] - points[a]).cross(points[c] - points[a]);
        for (i, j, k) in [(a, b, c), (b, c, a), (c, a, b)] {
            normals[i] += n;
            edges.extend([(i as u32, j as u32), (i as u32, k as u32)]);
        }
    }
    edges.par_sort_unstable();
    edges.dedup();
    let mut start = vec![0usize; points.len() + 1];
    for &(i, _) in &edges {
        start[i as usize + 1] += 1;
    }
    for i in 0..points.len() {
        start[i + 1] += start[i];
    }
    let ring = |i: usize| edges[start[i]..start[i + 1]].iter().map(|e| e.1 as usize);

    let mut crease: Vec<f32> = (0..points.len())
        .into_par_iter()
        .map(|i| {
            let n = normals[i].normalize_or_zero();
            let (mut sum, mut count) = (0.0, 0.0);
            for j in ring(i) {
                let e = points[j] - points[i];
                let l2 = e.length_squared();
                if l2 > 1e-12 {
                    sum += 2.0 * n.dot(e) / l2;
                    count += 1.0;
                }
            }
            let t = ((sum / f32::max(count, 1.0) - CREASE[0]) / (CREASE[1] - CREASE[0]))
                .clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        })
        .collect();

    let mean = edges
        .iter()
        .map(|&(i, j)| points[i as usize].distance(points[j as usize]))
        .sum::<f32>()
        / edges.len().max(1) as f32;
    let passes = if mean > 0.0 {
        (CREASE_REACH / mean).powi(2).clamp(1.0, 12.0) as usize
    } else {
        0
    };
    for _ in 0..passes {
        crease = (0..points.len())
            .into_par_iter()
            .map(|i| {
                let around: f32 = ring(i).map(|j| crease[j]).sum();
                let count = start[i + 1] - start[i];
                if count == 0 {
                    crease[i]
                } else {
                    0.5 * crease[i] + 0.5 * around / count as f32
                }
            })
            .collect();
    }

    vertices
        .iter()
        .zip(&weld)
        .map(|(p, &i)| {
            let c = crease[i];
            [p[0], p[1], p[2], if c.is_finite() { c } else { 0.0 }]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A strip folded along y at x = 0: `rise` lifts both sides.
    fn fold(rise: f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let (nx, ny, step) = (21u32, 9u32, 0.005f32);
        let mut v = Vec::new();
        for y in 0..ny {
            for x in 0..nx {
                let dx = (x as f32 - 10.0) * step;
                v.push([dx, y as f32 * step, dx.abs() * rise]);
            }
        }
        let mut t = Vec::new();
        for y in 0..ny - 1 {
            for x in 0..nx - 1 {
                let a = y * nx + x;
                t.push([a, a + 1, a + nx + 1]);
                t.push([a, a + nx + 1, a + nx]);
            }
        }
        (v, t)
    }

    #[test]
    fn folds_collect_snow_and_ridges_and_flats_do_not() {
        let middle = |rise| {
            let (v, t) = fold(rise);
            contact_rest(&v, &t)[4 * 21 + 10][3]
        };
        assert!(middle(1.0) > 0.2, "valley {}", middle(1.0));
        assert_eq!(middle(-1.0), 0.0);
        assert_eq!(middle(0.0), 0.0);
    }

    #[test]
    fn split_seams_fold_like_welded_ones() {
        let (v, t) = fold(1.0);
        let welded = contact_rest(&v, &t);
        let soup: Vec<_> = t.iter().flatten().map(|&i| v[i as usize]).collect();
        let tris: Vec<_> = (0..t.len() as u32).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect();
        let split = contact_rest(&soup, &tris);
        for (s, &i) in split.iter().zip(t.iter().flatten()) {
            assert!((s[3] - welded[i as usize][3]).abs() < 1e-5);
            assert_eq!(s[..3], welded[i as usize][..3]);
        }
    }
}