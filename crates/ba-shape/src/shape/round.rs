//! Constant-radius box rounds: octants, quarter-cylinders and planar faces
//! meet at the same vertices. One division produces a straight chamfer.
use super::bounds;
use crate::Geometry;
use anyhow::Result;
use glam::Vec3;

fn face(g: &mut Geometry, mut t: [u32; 3], normal: Vec3) {
    let [a, b, c] = t.map(|i| Vec3::from_array(g.positions[i as usize]));
    if (b - a).cross(c - a).dot(normal) < 0. {
        t.swap(1, 2);
    }
    g.indices.push(t);
}

pub fn is_box(g: &Geometry) -> bool {
    if g.positions.len() != 8 || g.indices.len() != 12 {
        return false;
    }
    let (lo, hi) = bounds(g);
    let mut seen = 0u16;
    for &p in &g.positions {
        let mut corner = 0;
        for axis in 0..3 {
            if p[axis] == hi[axis] {
                corner |= 1 << axis;
            } else if p[axis] != lo[axis] {
                return false;
            }
        }
        seen |= 1 << corner;
    }
    seen == 255
}

pub fn rounded(g: &Geometry, r: f32, n: usize) -> Result<Geometry> {
    let (lo, hi) = bounds(g);
    let half = (hi - lo) * 0.5;
    let limit = half.min_element();
    let inner = half - Vec3::splat(r);
    if inner.min_element() <= 0. {
        let safe = super::edges::format_strictly_below(f64::from(limit));
        anyhow::bail!(
            "the bevel width {r} is wider than half the shortest side (max safe width {safe}) | fix: pass at most {safe}"
        );
    }
    let mid = (hi + lo) * 0.5;
    let mut out = Geometry::default();
    let stride = (n + 1) * (n + 2) / 2;
    // The index of an octant vertex is a triangular row offset plus
    // its column. The third barycentric coordinate is implicit.
    let id = |oct: usize, i: usize, j: usize| (stride * oct + i * (2 * n + 3 - i) / 2 + j) as u32;
    let signs =
        |oct: usize| Vec3::from_array([1, 2, 4].map(|bit| if oct & bit != 0 { 1. } else { -1. }));
    for oct in 0..8 {
        let s = signs(oct);
        for i in 0..=n {
            for j in 0..=n - i {
                let d = Vec3::new(i as f32, j as f32, (n - i - j) as f32).normalize();
                out.positions.push((mid + s * (inner + r * d)).to_array());
            }
        }
        for i in 0..n {
            for j in 0..n - i {
                let a = id(oct, i, j);
                let b = id(oct, i + 1, j);
                let c = id(oct, i, j + 1);
                face(&mut out, [a, b, c], s);
                if i + j + 1 < n {
                    face(&mut out, [b, id(oct, i + 1, j + 1), c], s);
                }
            }
        }
    }
    for axis in 0..3 {
        let u = (axis + 1) % 3;
        let v = (axis + 2) % 3;
        let bit = 1 << axis;
        for oct in 0..8 {
            if oct & bit != 0 {
                continue;
            }
            let arc = |o, k| {
                let mut p = [0; 3];
                p[u] = k;
                p[v] = n - k;
                id(o, p[0], p[1])
            };
            let mut normal = signs(oct);
            normal[axis] = 0.;
            for k in 0..n {
                let a = arc(oct, k);
                let b = arc(oct, k + 1);
                let c = arc(oct | bit, k + 1);
                let d = arc(oct | bit, k);
                face(&mut out, [a, b, c], normal);
                face(&mut out, [a, c, d], normal);
            }
        }
        for side in [0, bit] {
            let normal = Vec3::AXES[axis] * signs(side)[axis];
            let mut p = [0; 3];
            p[axis] = n;
            let [a, b, c, d] =
                [0, 1 << u, (1 << u) | (1 << v), 1 << v].map(|i| id(side | i, p[0], p[1]));
            face(&mut out, [a, b, c], normal);
            face(&mut out, [a, c, d], normal);
        }
    }
    Ok(out)
}
