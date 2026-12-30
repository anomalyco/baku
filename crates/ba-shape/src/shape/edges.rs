//! Split each incident face fan at the selected creases. An inset vertex
//! belongs to a whole fan (including coplanar triangulation edges). Pairs
//! of fans span a round strip, with one shared arc at each endpoint.
use crate::Geometry;
use anyhow::{Context, Result, ensure};
use glam::{DMat3, DVec3, Vec3};
use std::collections::BTreeMap;

fn root(parent: &mut [usize], mut i: usize) -> usize {
    while i != parent[i] {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}
fn next(i: usize) -> usize {
    i / 3 * 3 + (i + 1) % 3
}
fn offset((a, b): (DMat3, DVec3)) -> DVec3 {
    (a + DMat3::IDENTITY * 1e-8).inverse() * b
}
fn accum(planes: &mut (DMat3, DVec3), n: DVec3) {
    planes.0 += DMat3::from_cols(n * n.x, n * n.y, n * n.z);
    planes.1 += n;
}

pub fn apply(g: &Geometry, mask: &str, width: f32, segs: usize) -> Result<Geometry> {
    if mask == "vertical" {
        return super::extrude::vertical(g, width, segs);
    }
    let w = width as f64;
    let (lo, hi) = super::bounds(g);
    let center = ((hi + lo) * 0.5).as_dvec3();
    let tol = 1e-6 * (hi - lo).max_element() as f64;
    let points: Vec<_> = g
        .positions
        .iter()
        .map(|&p| Vec3::from_array(p).as_dvec3())
        .collect();
    let corners = g.indices.as_flattened();
    let vertex = |i: usize| corners[i] as usize;
    let mut parent: Vec<_> = (0..corners.len()).collect();
    let mut adjacent = BTreeMap::new();
    let mut normals = Vec::new();
    for f in &g.indices {
        let [a, b, c] = f.map(|v| points[v as usize]);
        normals.push(
            (b - a)
                .cross(c - a)
                .try_normalize()
                .context("the mesh has faces with no area, so its edges cannot be rounded | fix: remove those faces first")?,
        );
    }
    // A curved wall can meet either end cap. Detect shallow turns across
    // adjacent faces, independent of the order of cap and wall triangles.
    let mut curved = vec![false; points.len()];
    let mut pairs = Vec::with_capacity(corners.len() / 2);
    for i in 0..corners.len() {
        let (x, y) = (vertex(i), vertex(next(i)));
        if let Some(j) = adjacent.remove(&(y, x)) {
            let dot = normals[i / 3].dot(normals[j / 3]);
            if (0.8660254..0.99999999).contains(&dot) {
                curved[x] = true;
                curved[y] = true;
            }
            pairs.push((i, j));
        } else {
            adjacent.insert((x, y), i);
        }
    }
    let mut selected = vec![];
    for (i, j) in pairs {
        let (x, y) = (vertex(i), vertex(next(i)));
        let a = points[x];
        let b = points[y];
        let edge = (b - a).normalize();
        let (left, right): (DVec3, DVec3) = (normals[i / 3], normals[j / 3]);
        let horizontal = edge.z.abs() < 1e-5;
        let sharp = left.dot(right) < 0.8660254;
        let convex = left.cross(right).dot(edge) > 0.;
        let radial = (a + b) * 0.5 - center;
        let choose = sharp
            && match mask {
                "horizontal" => horizontal,
                "rim" => horizontal || curved[x] || curved[y],
                "outer_rim" => horizontal && (left + right).truncate().dot(radial.truncate()) > 0.,
                "top_rim" => horizontal && a.z >= hi.z as f64 - tol,
                "bottom_rim" => horizontal && a.z <= lo.z as f64 + tol,
                "convex" => convex,
                _ => true,
            };
        if choose {
            ensure!(
                convex,
                "the mesh has an inward crease that a bevel cannot round | fix: bevel each part before joining them with a boolean"
            );
            selected.push((i, j));
        } else {
            for (a, b) in [(i, next(j)), (next(i), j)] {
                let (a, b) = (root(&mut parent, a), root(&mut parent, b));
                parent[a] = b;
            }
        }
    }
    ensure!(
        adjacent.is_empty(),
        "the mesh is open, so its edges cannot be rounded | fix: call .solidify(...) before .bevel(...)"
    );
    ensure!(
        !selected.is_empty(),
        "the mesh has no sharp edges to bevel | fix: leave the bevel out, or bevel before smoothing"
    );
    super::check_size(
        points.len() + selected.len() * (segs * 2 + 2),
        g.indices.len() + selected.len() * segs * 4,
    )?;
    let empty = (DMat3::ZERO, DVec3::ZERO);
    let mut all = vec![empty; points.len()];
    let mut planes = BTreeMap::new();
    for i in 0..corners.len() {
        let group = root(&mut parent, i);
        parent[i] = group;
        accum(&mut all[vertex(i)], normals[i / 3]);
        accum(planes.entry(group).or_insert(empty), normals[i / 3]);
    }
    let mut out = Geometry::default();
    let mut ids = vec![0; corners.len()];
    let mut centers = vec![DVec3::ZERO; points.len()];
    let mut base_and_dir = Vec::with_capacity(planes.len());
    for (i, fan) in planes {
        let v = vertex(i);
        let all_off = offset(all[v]);
        let fan_off = offset(fan);
        let dir = fan_off - all_off;
        centers[v] = points[v] - all_off * w;
        let p = points[v] + dir * w;
        ids[i] = out.positions.len() as u32;
        out.positions.push(p.as_vec3().to_array());
        base_and_dir.push((points[v], dir));
    }
    let id = |i: usize| ids[parent[i]];
    for (i, _) in g.indices.iter().enumerate() {
        let tri = [id(i * 3), id(i * 3 + 1), id(i * 3 + 2)];
        out.indices.push(tri);
    }
    ensure!(
        selected
            .iter()
            .any(|&(i, j)| id(i) != id(next(j)) || id(next(i)) != id(j)),
        "edges meet at a corner this bevel cannot round | fix: bevel the simpler part before combining it with others"
    );
    let initial_indices = out.indices.clone();
    if let Err(err) = retessellate(&mut out, &normals) {
        let safe = max_safe_bevel_width(&base_and_dir, &initial_indices, &normals, w);
        return Err(anyhow::anyhow!(
            "{} (requested width {width}, max safe width {safe}) | fix: pass at most {safe}",
            err.to_string().split(" | fix: ").next().unwrap_or_default()
        ));
    }
    let mut arcs = BTreeMap::new();
    let mut gaps: BTreeMap<usize, Vec<(u32, u32)>> = BTreeMap::new();
    for (i, j) in selected {
        let mut prev = [id(i), id(next(i))];
        for k in 1..=segs {
            let mut curr = [0; 2];
            for (slot, (a, b)) in [(i, next(j)), (next(i), j)].into_iter().enumerate() {
                let v = vertex(a);
                let (a, b) = (id(a), id(b));
                curr[slot] = if k == segs || a == b {
                    b
                } else {
                    let key = if a < b { (a, b, k) } else { (b, a, segs - k) };
                    *arcs.entry(key).or_insert_with(|| {
                        let (s, c) =
                            (std::f64::consts::FRAC_PI_2 * k as f64 / segs as f64).sin_cos();
                        let p = |i: u32| {
                            Vec3::from_array(out.positions[i as usize]).as_dvec3() - centers[v]
                        };
                        let q = centers[v] + c * p(a) + s * p(b);
                        let id = out.positions.len() as u32;
                        out.positions.push(q.as_vec3().to_array());
                        id
                    })
                };
                if a != b {
                    let (p, q) = (prev[slot], curr[slot]);
                    gaps.entry(v)
                        .or_default()
                        .push(if slot == 0 { (q, p) } else { (p, q) });
                }
            }
            let [a, b] = prev;
            let [c, d] = curr;
            if a != c {
                out.indices.push([b, a, c]);
            }
            if b != d {
                out.indices.push([b, c, d]);
            }
            prev = curr;
        }
    }
    for edges in gaps.into_values() {
        if edges.len() == 2 * segs {
            continue;
        }
        let p = edges
            .iter()
            .map(|e| Vec3::from_array(out.positions[e.0 as usize]))
            .sum::<Vec3>()
            / edges.len() as f32;
        let id = out.positions.len() as u32;
        out.positions.push(p.to_array());
        for (a, b) in edges {
            out.indices.push([id, a, b]);
        }
    }
    super::require_solid(out, "reduce width or select another edge mask")
}

// CSG often leaves a planar cap triangulated to a nearly tangent hole
// edge. Moving the rim can invert that diagonal even at a legal radius.
// Flip only coplanar internal diagonals; never change a boundary edge.
pub(super) fn retessellate(g: &mut Geometry, normals: &[DVec3]) -> Result<()> {
    let positive = |t: [u32; 3], n: DVec3| {
        let [a, b, c] = t.map(|v| Vec3::from_array(g.positions[v as usize]).as_dvec3());
        (b - a).cross(c - a).dot(n) > 0.
    };
    let mut bad: Vec<_> = g
        .indices
        .iter()
        .enumerate()
        .filter_map(|(i, &t)| (!positive(t, normals[i])).then_some(i))
        .collect();
    if bad.is_empty() {
        return Ok(());
    }
    let mut links = BTreeMap::new();
    let pairs = |[a, b, c]: [u32; 3]| [(a, b), (b, c), (c, a)];
    for (i, &t) in g.indices.iter().enumerate() {
        for edge in pairs(t) {
            links.insert(edge, i);
        }
    }
    while !bad.is_empty() {
        let before = bad.len();
        bad.retain(|&i| {
            let face = g.indices[i];
            if positive(face, normals[i]) {
                return false;
            }
            for k in 0..3 {
                let (a, b, c) = (face[k], face[(k + 1) % 3], face[(k + 2) % 3]);
                let Some(&j) = links.get(&(b, a)) else {
                    continue;
                };
                if normals[i].dot(normals[j]) < 1. - 1e-8 {
                    continue;
                }
                let other = g.indices[j];
                let Some(&d) = other.iter().find(|&&v| v != a && v != b) else {
                    continue;
                };
                let x = [c, a, d];
                let y = [d, b, c];
                if links.contains_key(&(c, d))
                    || links.contains_key(&(d, c))
                    || !positive(x, normals[i])
                    || !positive(y, normals[j])
                {
                    continue;
                }
                links.remove(&(a, b));
                links.remove(&(b, a));
                for (idx, t) in [(i, x), (j, y)] {
                    g.indices[idx] = t;
                    for edge in pairs(t) {
                        links.insert(edge, idx);
                    }
                }
                return false;
            }
            true
        });
        ensure!(
            bad.len() < before,
            "the bevel is so wide that it crosses a neighbouring edge | fix: use a smaller width"
        );
    }
    Ok(())
}

/// Format a positive width strictly below `limit` (4 significant digits,
/// truncated down) so callers can paste the reported value directly.
pub(super) fn format_strictly_below(limit: f64) -> String {
    if !(limit.is_finite() && limit > 0.0) {
        return "0".to_string();
    }
    let exp = limit.log10().floor() as i32;
    let scale = 10_f64.powi(3 - exp);
    let mut floored = (limit * scale).floor() / scale;
    if floored >= limit || (floored as f32) >= (limit as f32) {
        floored = ((limit * scale).floor() - 1.0).max(0.0) / scale;
    }
    let decimals = (3 - exp).clamp(0, 8) as usize;
    let formatted = format!("{floored:.decimals$}");
    if formatted.contains('.') {
        let trimmed = formatted.trim_end_matches('0').trim_end_matches('.');
        if trimmed.is_empty() {
            "0".to_string()
        } else {
            trimmed.to_string()
        }
    } else {
        formatted
    }
}
/// Compute the largest bevel width in `[0, requested)` (formatted strictly
/// rounded down so re-running with the printed value succeeds) for which
/// `retessellate` keeps every inset face positively oriented.
fn max_safe_bevel_width(
    base_and_dir: &[(DVec3, DVec3)],
    indices: &[[u32; 3]],
    normals: &[DVec3],
    requested: f64,
) -> String {
    if !(requested.is_finite() && requested > 0.0) {
        return "0".to_string();
    }
    let probe = |w: f64| -> bool {
        let mut cand = Geometry {
            positions: base_and_dir
                .iter()
                .map(|&(p, d)| (p + d * w).as_vec3().to_array())
                .collect(),
            indices: indices.to_vec(),
        };
        retessellate(&mut cand, normals).is_ok()
    };
    let mut lo = 0.0_f64;
    let mut hi = requested;
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        if probe(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    if lo <= 0.0 {
        return "0".to_string();
    }
    // Truncate (never round up) to 4 significant decimal digits, and verify
    // the exact parsed f32 passes `retessellate` so callers can paste it directly.
    let exp = lo.log10().floor() as i32;
    let scale = 10_f64.powi(3 - exp);
    let mut floored = (lo * scale).floor() / scale;
    while floored > 0.0 && !probe(f64::from(floored as f32)) {
        floored = ((floored * scale) - 1.0).max(0.0) / scale;
    }
    let decimals = (3 - exp).clamp(0, 8) as usize;
    let formatted = format!("{floored:.decimals$}");
    if formatted.contains('.') {
        let trimmed = formatted.trim_end_matches('0').trim_end_matches('.');
        if trimmed.is_empty() {
            "0".to_string()
        } else {
            trimmed.to_string()
        }
    } else {
        formatted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_box(sx: f32, sy: f32, sz: f32) -> Geometry {
        let (hx, hy, hz) = (sx * 0.5, sy * 0.5, sz * 0.5);
        Geometry {
            positions: vec![
                [-hx, -hy, -hz],
                [hx, -hy, -hz],
                [hx, hy, -hz],
                [-hx, hy, -hz],
                [-hx, -hy, hz],
                [hx, -hy, hz],
                [hx, hy, hz],
                [-hx, hy, hz],
            ],
            indices: vec![
                [0, 2, 1],
                [0, 3, 2],
                [4, 5, 6],
                [4, 6, 7],
                [0, 1, 5],
                [0, 5, 4],
                [1, 2, 6],
                [1, 6, 5],
                [2, 3, 7],
                [2, 7, 6],
                [3, 0, 4],
                [3, 4, 7],
            ],
        }
    }

    #[test]
    fn bevel_overflow_reports_requested_and_usable_max_safe_width() {
        // 2.0 x 2.0 x 0.2 slab: max bevel width before top/bottom cross is 0.1.
        let slab = unit_box(2.0, 2.0, 0.2);
        let err = apply(&slab, "all", 0.25, 2).unwrap_err().to_string();
        assert!(
            err.contains("the bevel is so wide that it crosses a neighbouring edge"),
            "{err}"
        );
        assert!(err.contains("requested width 0.25"), "{err}");
        let marker = "max safe width ";
        let idx = err.find(marker).expect("missing max safe width");
        let rest = &err[idx + marker.len()..];
        let num_str = rest.split(')').next().expect("closing parenthesis");
        let safe: f32 = num_str.parse().expect("parseable max safe width");
        assert!(safe > 0.09 && safe < 0.1, "unexpected safe width {safe} in {err}");
        // Pasting the reported max safe width must succeed with zero clamping.
        assert!(apply(&slab, "all", safe, 2).is_ok(), "safe width {safe} failed");
    }
}
