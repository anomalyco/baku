//! Validate and orient nested contours before ear clipping. Indices stay
//! tied to input points, so caps and walls share every boundary halfedge.
use super::{num, require_solid};
use crate::Geometry;
use anyhow::{Context, Result, ensure};
use glam::DVec2;
use manifold_rust::{linalg::Vec2, polygon::triangulate_idx, types::PolyVert};
use serde_json::Value;

pub(super) fn area(p: &[[f32; 2]]) -> f64 {
    edges(p).map(|(a, b)| a.perp_dot(b)).sum::<f64>() * 0.5
}
fn edges(p: &[[f32; 2]]) -> impl Iterator<Item = (DVec2, DVec2)> + '_ {
    let iter = p.iter().map(|v| DVec2::new(v[0] as f64, v[1] as f64));
    iter.clone().zip(iter.cycle().skip(1))
}
fn contains(p: &[[f32; 2]], q: [f32; 2]) -> bool {
    let [x, y] = q.map(f64::from);
    edges(p)
        .filter(|(a, b)| (a.y > y) != (b.y > y) && x < (b.x - a.x) * (y - a.y) / (b.y - a.y) + a.x)
        .count()
        % 2
        == 1
}
fn intersects(a: DVec2, b: DVec2, c: DVec2, d: DVec2) -> bool {
    if a.min(b).cmpgt(c.max(d)).any() || c.min(d).cmpgt(a.max(b)).any() {
        return false;
    }
    let straddles = |a: DVec2, b: DVec2, c: DVec2, d: DVec2| {
        (b - a).perp_dot(c - a) * (b - a).perp_dot(d - a) <= 0.
    };
    straddles(a, b, c, d) && straddles(c, d, a, b)
}
fn caps(rings: &[&[[f32; 2]]]) -> Result<Vec<[u32; 3]>> {
    let mut contours = Vec::new();
    let mut segments = Vec::new();
    let mut base = 0;
    for (i, &p) in rings.iter().enumerate() {
        ensure!(
            p.len() >= 3 && base + p.len() <= 4096,
            "use 3 or more points per contour, 4096 total at most"
        );
        let signed = area(p);
        ensure!(
            signed.is_finite() && signed != 0.,
            "use a nonzero-area profile with distinct points"
        );
        for (j, (a, b)) in edges(p).enumerate() {
            ensure!(a != b, "remove repeated adjacent profile points");
            let e = (base + j, base + (j + 1) % p.len(), a, b);
            segments.push(e);
        }
        if i > 0 {
            ensure!(
                contains(rings[0], p[0]),
                "keep holes inside the outer contour"
            );
            for other in &rings[1..i] {
                ensure!(
                    !contains(other, p[0]) && !contains(p, other[0]),
                    "use disjoint holes"
                );
            }
        }
        let mut poly: Vec<_> = p
            .iter()
            .enumerate()
            .map(|(j, &[x, y])| PolyVert {
                pos: Vec2::new(x as f64, y as f64),
                idx: (base + j) as i32,
            })
            .collect();
        if (signed > 0.) != (i == 0) {
            poly.reverse();
        }
        contours.push(poly);
        base += p.len();
    }
    segments.sort_unstable_by(|a, b| a.2.x.min(a.3.x).total_cmp(&b.2.x.min(b.3.x)));
    for (i, &(u, v, a, b)) in segments.iter().enumerate() {
        for &(x, y, c, d) in &segments[i + 1..] {
            if c.x.min(d.x) > a.x.max(b.x) {
                break;
            }
            if u != y && v != x {
                ensure!(
                    !intersects(a, b, c, d),
                    "use simple contours without touching or crossing edges"
                );
            }
        }
    }
    let tris = triangulate_idx(&contours, 0., false);
    ensure!(
        tris.len() == base + 2 * rings.len() - 4,
        "remove collinear points or overlapping edges"
    );
    Ok(tris
        .into_iter()
        .map(|t| [t.x as u32, t.y as u32, t.z as u32])
        .collect())
}
pub(super) fn triangulate(points: &[[f32; 2]]) -> Result<Vec<[u32; 3]>> {
    let mut tris = caps(&[points])?;
    if area(points) < 0. {
        for face in &mut tris {
            face.swap(1, 2);
        }
    }
    Ok(tris)
}
pub(super) fn ring(v: &Value) -> Result<Vec<[f32; 2]>> {
    let pts = v.as_array().context("use an array of [x,y] points")?;
    ensure!(
        (3..=4097).contains(&pts.len()),
        "use 3..4096 points per ring"
    );
    let mut out = Vec::new();
    for p in pts {
        ensure!(
            p.as_array().is_some_and(|a| a.len() == 2),
            "use [x,y] profile points"
        );
        out.push([num(&p[0], "x")?, num(&p[1], "y")?]);
    }
    if out.first() == out.last() {
        out.pop();
    }
    Ok(out)
}
pub(super) fn build(a: &[Value], o: &Value) -> Result<Geometry> {
    let (lo, hi) = (num(&a[1], "z0")?, num(&a[2], "z1")?);
    ensure!(lo < hi, "use z0 < z1");
    let mut rings = vec![ring(&a[0])?];
    let mut n = rings[0].len();
    if let Some(holes) = o.get("holes") {
        for hole in holes.as_array().context("use holes:[ringXY,...]")? {
            let pts = ring(hole)?;
            n += pts.len();
            ensure!(n <= 4096, "limit total profile points to 4096");
            rings.push(pts);
        }
    }
    for (i, p) in rings.iter_mut().enumerate() {
        if (area(p) > 0.) != (i == 0) {
            p.reverse();
        }
    }
    let tris = caps(&rings.iter().map(Vec::as_slice).collect::<Vec<_>>())?;
    let mut g = Geometry::default();
    for z in [lo, hi] {
        g.positions
            .extend(rings.iter().flatten().map(|&[x, y]| [x, y, z]));
    }
    let n = n as u32;
    for [a, b, c] in tris {
        g.indices.extend([[a, c, b], [a + n, b + n, c + n]]);
    }
    let mut start = 0;
    for p in &rings {
        let count = p.len() as u32;
        for i in 0..count {
            let (a, b) = (start + i, start + (i + 1) % count);
            g.indices.extend([[a, b, b + n], [a, b + n, a + n]]);
        }
        start += count;
    }
    require_solid(g, "remove collinear profile points")
}
