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
fn check_segments(segments: &mut [(usize, usize, DVec2, DVec2)]) -> Result<()> {
    segments.sort_unstable_by(|a, b| a.2.x.min(a.3.x).total_cmp(&b.2.x.min(b.3.x)));
    for (i, &(u, v, a, b)) in segments.iter().enumerate() {
        for &(x, y, c, d) in &segments[i + 1..] {
            if c.x.min(d.x) > a.x.max(b.x) {
                break;
            }
            if u != y && v != x {
                ensure!(
                    !intersects(a, b, c, d),
                    "the profile outline touches or crosses itself | fix: list the points in order around the outline"
                );
            }
        }
    }
    Ok(())
}

// Test every loop together. Disjoint cap triangulations alone cannot
// detect a hole wall cutting into, or completely engulfing, another part.
fn nesting(rings: &[Vec<[f32; 2]>]) -> Result<Vec<Option<usize>>> {
    let areas: Vec<_> = rings.iter().map(|ring| area(ring)).collect();
    let mut segments = Vec::new();
    for ring in rings {
        ensure!(
            ring.len() >= 3,
            "the bevel is too wide for this outline | fix: use a smaller width"
        );
        let start = segments.len();
        for (i, (a, b)) in edges(ring).enumerate() {
            segments.push((start + i, start + (i + 1) % ring.len(), a, b));
        }
    }
    check_segments(&mut segments).context("reduce width to avoid intersecting contours")?;
    let mut parents = Vec::with_capacity(rings.len());
    for (i, ring) in rings.iter().enumerate() {
        let parent = (0..rings.len())
            .filter(|&j| i != j && contains(&rings[j], ring[0]))
            .min_by(|&a, &b| areas[a].abs().total_cmp(&areas[b].abs()));
        ensure!(
            areas[i].is_finite()
                && areas[i] != 0.
                && (areas[i] > 0.) == parent.is_none_or(|j| areas[j] < 0.),
            "the bevel is so wide that parts of the outline overlap | fix: use a smaller width"
        );
        parents.push(parent);
    }
    Ok(parents)
}

fn caps(rings: &[&[[f32; 2]]]) -> Result<Vec<[u32; 3]>> {
    let mut contours = Vec::new();
    let mut segments = Vec::new();
    let mut base: usize = 0;
    for (i, &p) in rings.iter().enumerate() {
        ensure!(p.len() >= 3, "the profile has {} points | fix: pass 3 or more", p.len());
        let _ = base.checked_add(p.len()).and_then(|t| u32::try_from(t).ok()).context("contour point count overflow")?;
        let signed = area(p);
        ensure!(
            signed.is_finite() && signed != 0.,
            "the profile encloses no area | fix: pass 3 or more distinct points that are not in one line"
        );
        for (j, (a, b)) in edges(p).enumerate() {
            ensure!(a != b, "two neighbouring profile points are the same | fix: remove one of them");
            let e = (base + j, base + (j + 1) % p.len(), a, b);
            segments.push(e);
        }
        if i > 0 {
            ensure!(
                contains(rings[0], p[0]),
                "a hole reaches outside the outline | fix: keep every hole inside it"
            );
            for other in &rings[1..i] {
                ensure!(
                    !contains(other, p[0]) && !contains(p, other[0]),
                    "two holes overlap | fix: keep the holes apart"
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
    check_segments(&mut segments)?;
    let tris = triangulate_idx(&contours, 0., false);
    ensure!(
        tris.len() == base + 2 * rings.len() - 4,
        "the profile has points in one line or overlapping edges | fix: remove the extra points"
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
    ensure!(pts.len() >= 3, "use at least 3 points per ring");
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
pub fn build(a: &[Value], o: &Value) -> Result<Geometry> {
    let (lo, hi) = (num(&a[1], "z0")?, num(&a[2], "z1")?);
    ensure!(lo < hi, "use z0 < z1");
    let mut rings = vec![ring(&a[0])?];
    let mut n = rings[0].len();
    if let Some(holes) = o.get("holes") {
        for hole in holes.as_array().context("use holes:[ringXY,...]")? {
            let pts = ring(hole)?;
            n = n.checked_add(pts.len()).and_then(|t| u32::try_from(t).ok()).context("profile point count overflow")? as usize;
            rings.push(pts);
        }
    }
    prism(rings, lo, hi)
}

fn prism(mut rings: Vec<Vec<[f32; 2]>>, lo: f32, hi: f32) -> Result<Geometry> {
    let n: usize = rings.iter().map(Vec::len).sum();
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

// A single selected edge ending on a flat cap cannot split its fan:
// both adjacent walls are still connected through the cap. For a straight
// prism, round the contour itself and re-triangulate the two caps.
pub(super) fn vertical(g: &Geometry, width: f32, segs: usize) -> Result<Geometry> {
    let (lo, hi) = super::bounds(g);
    let mut boundary = std::collections::BTreeMap::new();
    let hint = "round vertical edges on a straight prism before rotating, stacking or cutting";
    ensure!(hi.z > lo.z, hint);
    // Reconstructing a prism necessarily adds two caps. Only do that
    // when the input was already a closed, consistently wound surface.
    let input = crate::Object {
        geometry: g.clone(),
        ..Default::default()
    };
    ensure!(
        crate::topology::inspect(&input)?["watertight"] == true,
        "the mesh is open, so its edges cannot be rounded | fix: close it, or call .solidify(...) before .bevel(...)"
    );
    drop(input);
    for face in &g.indices {
        let p = face.map(|v| g.positions[v as usize]);
        if p.iter().all(|v| v[2] == p[0][2]) {
            ensure!(p[0][2] == hi.z || p[0][2] == lo.z, hint);
            continue;
        }
        ensure!(p.iter().all(|v| v[2] == hi.z || v[2] == lo.z), hint);
        ensure!(
            (0..3).any(|i| {
                let (a, b) = (p[i], p[(i + 1) % 3]);
                a[2] != b[2] && a[..2] == b[..2]
            }),
            hint
        );
        for i in 0..3 {
            let j = (i + 1) % 3;
            if p[i][2] == hi.z && p[j][2] == hi.z {
                ensure!(boundary.insert(face[j], face[i]).is_none(), hint);
            }
        }
    }
    ensure!(!boundary.is_empty(), "use a simple prism");
    let _ = segs.checked_add(1).and_then(|s| boundary.len().checked_mul(s)).and_then(|t| u32::try_from(t).ok()).context("contour point count overflow")?;
    let mut rings = Vec::new();
    let mut original = Vec::new();
    let mut changed = false;
    while let Some((&first, _)) = boundary.first_key_value() {
        let mut contour = Vec::new();
        let mut v = first;
        loop {
            let [x, y, _] = g.positions[v as usize];
            contour.push(DVec2::new(x as f64, y as f64));
            v = boundary.remove(&v).context(hint)?;
            if v == first {
                break;
            }
        }
        let mut ring = Vec::new();
        let n = contour.len();
        for i in 0..n {
            let (a, b, c) = (contour[(i + n - 1) % n], contour[i], contour[(i + 1) % n]);
            let u = (b - a).try_normalize().context(hint)?;
            let v = (c - b).try_normalize().context(hint)?;
            let angle = u.perp_dot(v).atan2(u.dot(v));
            if angle.abs() < 1e-5 {
                continue;
            }
            if u.dot(v) >= 0.8660254 {
                ring.push(b.as_vec2().to_array());
                continue;
            }
            let w = f64::from(width);
            let before = contour[(i + n - 2) % n];
            let after = contour[(i + 2) % n];
            let use_in = if (a - before).normalize().dot(u) < 0.8660254 {
                2.
            } else {
                1.
            };
            let use_out = if (after - c).normalize().dot(v) < 0.8660254 {
                2.
            } else {
                1.
            };
            let limit = (a.distance(b) / use_in).min(c.distance(b) / use_out);
            if w >= limit {
                let safe = super::edges::format_strictly_below(limit);
                anyhow::bail!(
                    "the bevel width {width} is wider than half a neighbouring edge (max safe width {safe}) | fix: pass at most {safe}"
                );
            }
            changed = true;
            let start = b - w * u;
            let radius = w / (angle / 2.).tan();
            let center = start + radius * u.perp();
            for j in 0..=segs {
                let rot = DVec2::from_angle(angle * j as f64 / segs as f64);
                let q = center + rot.rotate(start - center);
                ring.push(q.as_vec2().to_array());
            }
        }
        original.push(contour.iter().map(|v| v.as_vec2().to_array()).collect());
        rings.push(ring);
    }
    ensure!(changed, "choose vertical edges with a real corner");
    // Preserve the containment tree, including nested posts and holes.
    let parents = nesting(&rings)?;
    ensure!(
        parents == nesting(&original)?,
        "the bevel closes the gap between parts of the outline | fix: use a smaller width"
    );
    let mut islands = std::collections::BTreeMap::new();
    let mut holes = Vec::new();
    for (i, ring) in rings.into_iter().enumerate() {
        if area(&ring) > 0. {
            islands.insert(i, vec![ring]);
        } else {
            holes.push((parents[i].context(hint)?, ring));
        }
    }
    for (parent, ring) in holes {
        islands.get_mut(&parent).context(hint)?.push(ring);
    }
    let mut solids = Vec::with_capacity(islands.len());
    for island in islands.into_values() {
        solids.push(prism(island, lo.z, hi.z)?);
    }
    super::placement::join(&solids.iter().collect::<Vec<_>>())
}
