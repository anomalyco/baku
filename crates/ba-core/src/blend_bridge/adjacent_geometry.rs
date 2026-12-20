//! Circular adjacent patches on three-valent polygon cages. Work in the
//! local frame of each vertex: the offset distance may be much smaller
//! than the model's distance from the origin.
use super::{Cage, Engine, Mesh, Topology};
use glam::Vec3;
use std::collections::HashMap;

#[derive(Clone, Copy)]
struct Sector {
    prev: usize,
    next: usize,
    face: usize,
    offset: Vec3,
    normal: Vec3,
}

fn avg(points: [Vec3; 3]) -> Vec3 {
    points.into_iter().sum::<Vec3>() / 3.
}

// Resample the four-segment profile at the first third of the target
// profile's chord-length parameterization, starting from either end.
fn fraction(point: impl Fn(f32) -> Vec3) -> Option<f32> {
    let length = |n| {
        (0..n)
            .map(|k| point(k as f32 / n as f32).distance(point((k + 1) as f32 / n as f32)))
            .sum::<f32>()
    };
    let target = point(0.).distance(point(1. / 3.)) / length(3) * length(4);
    let t = (target - point(0.).distance(point(0.25))) / point(0.25).distance(point(0.5));
    (0.0..=1.0).contains(&t).then_some(t)
}

// One Levin boundary refinement of the three input quads, followed by
// Sabin's extraordinary-vertex rule. The two-segment case keeps only
// the re-evaluated center; three segments interpolate a smaller triangle.
fn patch(p: [Vec3; 3], dirs: [Vec3; 3], segments: usize, cube: bool) -> Option<Vec<Vec3>> {
    let mut out = p.to_vec();
    if cube {
        let center = avg(p) * 1.5;
        let axes = p.map(|x| x - center);
        for i in 0..3 {
            let (a, b, c) = (axes[i], axes[(i + 1) % 3], axes[(i + 2) % 3]);
            if segments == 2 {
                out.push(center + (a + b) * std::f32::consts::FRAC_1_SQRT_2);
                if i == 0 {
                    out.push(center * (1. - 1. / 3f32.sqrt()));
                }
            } else {
                out.push(center + 0.8664038 * a + 0.499344 * b);
                out.push(center + 0.8664038 * a + 0.499344 * c);
                out.push(center + 0.7366326 * a + 0.4782116 * (b + c));
            }
        }
        return Some(out);
    }
    let ids = [0usize, 1, 2];
    let mut middle = [Vec3::ZERO; 3];
    for i in ids {
        let chord = (p[(i + 1) % 3] - p[i]).try_normalize()?;
        let projection = dirs[i] - chord * dirs[i].dot(chord);
        if projection.length_squared() < 1e-8 {
            return None;
        }
        middle[i] = dirs[i] * (projection.dot(p[i]) / projection.length_squared());
    }
    let profile = |i: usize, t: f32| {
        let (a, b, m) = (p[i], p[(i + 1) % 3], middle[i]);
        let (s, c) = (std::f32::consts::FRAC_PI_2 * t).sin_cos();
        a + b - m + (m - a) * s + (m - b) * c
    };
    let mid = ids.map(|i| profile(i, 0.5));
    let adjusted = ids.map(|i| mid[i] + (2. * mid[i] - p[i] - p[(i + 1) % 3]) / 6.);
    let fullness = if segments == 2 { 0.559 } else { 0.642 };
    let control = avg(p) * (1. - fullness);
    let face = ids.map(|i| (p[i] + adjusted[i] + adjusted[(i + 2) % 3] + control) * 0.25);
    let edge = ids.map(|i| (adjusted[i] + control + face[i] + face[(i + 1) % 3]) * 0.25);
    let center = avg(edge) + 0.065_247_58 * (control - avg(face));
    if segments == 2 {
        out.extend([mid[0], center, mid[1], mid[2]]);
    } else {
        for i in ids {
            let j = (i + 2) % 3;
            let u = fraction(|t| profile(i, t))?;
            let v = fraction(|t| profile(j, 1. - t))?;
            out.push(profile(i, 0.25).lerp(mid[i], u));
            out.push(profile(j, 0.75).lerp(mid[j], v));
            out.push(face[i].lerp(edge[i], u).lerp(edge[j].lerp(center, u), v));
        }
    }
    Some(out)
}

fn path(start: usize, end: usize, segments: usize) -> [u32; 4] {
    let i = if end == (start + 1) % 3 { start } else { end };
    let mut ids = if segments == 2 {
        [[0, 3, 1, 0], [1, 5, 2, 0], [2, 6, 0, 0]][i]
    } else {
        [[0, 3, 7, 1], [1, 6, 10, 2], [2, 9, 4, 0]][i]
    };
    if ids[0] != start as u32 {
        ids[..=segments].reverse();
    }
    ids
}

/// The disk begins opposite the second authored incident edge. A solidified
/// sheet copies its edge domain twice before appending the vertical edges.
pub(super) fn apply(
    engine: &Engine,
    src: &Mesh,
    cage: &Cage,
    width: f32,
    segments: usize,
    shell: bool,
) -> Option<Cage> {
    let n = cage.vertex_count();
    if !(2..=3).contains(&segments)
        || !width.is_finite()
        || width <= 0.
        || n == 0
        || n > super::MAX_CORNERS / 48
        || cage.topology.indices.len() != 3 * n
        || src.positions.len() * (1 + usize::from(shell)) != n
        || !cage.topology.faces().any(|f| f.len() > 4)
    {
        return None;
    }
    let pos = cage.positions.cpu().ok()?;
    let point = |v: usize| pos[v].truncate();
    let mut disk = vec![Vec::new(); n];
    let mut pairs = HashMap::new();
    let mut ordered = Vec::new();
    let mut edge = |a: usize, b: usize| -> Option<()> {
        if a >= n || b >= n || a == b || pairs.insert((a.min(b), a.max(b)), ordered.len()).is_some()
        {
            return None;
        }
        ordered.push((a, b));
        disk[a].push(b);
        disk[b].push(a);
        Some(())
    };
    for layer in 0..=usize::from(shell) {
        let offset = src.positions.len() * layer;
        for &[a, b] in &src.edges {
            edge(a as usize + offset, b as usize + offset)?;
        }
    }
    if shell {
        for v in 0..n / 2 {
            edge(v, v + n / 2)?;
        }
    }
    if disk.iter().any(|x| x.len() != 3) {
        return None;
    }
    let mut sectors = vec![Vec::new(); n];
    for (face, ring) in cage.topology.faces().enumerate() {
        let len = ring.len();
        let at = |k: usize| ring[k % len] as usize;
        let v0 = point(at(0));
        let normal = (1..len - 1)
            .map(|i| (point(at(i)) - v0).cross(point(at(i + 1)) - v0))
            .sum::<Vec3>()
            .try_normalize()?;
        for i in 0..len {
            let (v, prev, next) = (at(i), at(i + len - 1), at(i + 1));
            let a = point(prev) - point(v);
            let b = point(next) - point(v);
            if a.dot(normal).abs() > 1e-5 * a.length()
                || !disk[v].contains(&prev)
                || !disk[v].contains(&next)
            {
                return None;
            }
            let left = a.try_normalize()?.cross(normal);
            let right = normal.cross(b.try_normalize()?);
            let denom = 1. + left.dot(right);
            if denom < 1e-5 {
                return None;
            }
            let offset = (left + right) * (width / denom);
            sectors[v].push(Sector {
                prev,
                next,
                face,
                offset,
                normal,
            });
        }
    }
    let stride = if segments == 2 { 7 } else { 12 };
    let mut positions = Vec::with_capacity(n * stride);
    for (v, sides) in sectors.iter_mut().enumerate() {
        if sides.len() != 3 {
            return None;
        }
        let middle = disk[v][1];
        let start = sides
            .iter()
            .position(|s| s.prev != middle && s.next != middle)?;
        sides.rotate_left(start);
        if sides[1].next != sides[0].prev {
            sides.swap(1, 2);
        }
        let mut dirs = [Vec3::ZERO; 3];
        let mut cube = true;
        for i in 0..3 {
            let s = sides[i];
            let next = sides[(i + 1) % 3];
            if s.prev != next.next {
                return None;
            }
            dirs[i] = (point(s.prev) - point(v)).try_normalize()?;
            cube &= s.normal.dot(next.normal).abs() < 1e-5
                && dirs[i].dot(sides[(i + 2) % 3].normal) < -0.99999;
        }
        let points = patch([0, 1, 2].map(|i| sides[i].offset), dirs, segments, cube)?;
        for p in points {
            let q = point(v) + p;
            if !q.is_finite() {
                return None;
            }
            positions.push(q.extend(1.));
        }
    }
    let mut topo = Topology::default();
    let mut owners = Vec::new();
    let mut emit = |face: &[u32], owner: usize| {
        topo.push(face);
        owners.push(owner as u32);
    };
    let base = |v: usize| (v * stride) as u32;
    let sector = |v: usize, f: usize| sectors[v].iter().position(|s| s.face == f);
    for (f, ring) in cage.topology.faces().enumerate() {
        let mut inset = Vec::new();
        for (i, &v) in ring.iter().enumerate() {
            let v = v as usize;
            let w = ring[(i + 1) % ring.len()] as usize;
            let a = base(v) + sector(v, f)? as u32;
            let b = base(w) + sector(w, f)? as u32;
            // The profile would overlap; leave clamp handling to the general planner.
            if (positions[b as usize] - positions[a as usize])
                .truncate()
                .dot(point(w) - point(v))
                <= 0.
            {
                return None;
            }
            inset.push(a);
        }
        // Blender preserves loop zero on the reversed shell; each
        // rim starts at the second endpoint of the boundary edge.
        if shell && f >= src.face_count() {
            inset.rotate_right(1);
        }
        emit(&inset, f);
    }
    for (v, w) in ordered {
        let f = sectors[v].iter().find(|s| s.next == w)?.face;
        let g = sectors[w].iter().find(|s| s.next == v)?.face;
        let row = |i| Some(path(sector(i, f)?, sector(i, g)?, segments).map(|u| base(i) + u));
        let (a, b) = (row(v)?, row(w)?);
        for k in 0..segments {
            emit(
                &[b[k], a[k], a[k + 1], b[k + 1]],
                if k < segments.div_ceil(2) { f } else { g },
            );
        }
    }
    for (v, sides) in sectors.iter().enumerate() {
        let quads: &[[u32; 4]] = if segments == 2 {
            &[[0, 3, 4, 6], [1, 5, 4, 3], [2, 6, 4, 5]]
        } else {
            &[
                [0, 3, 5, 4],
                [3, 7, 8, 5],
                [1, 6, 8, 7],
                [6, 10, 11, 8],
                [2, 9, 11, 10],
                [9, 4, 5, 11],
            ]
        };
        for (i, quad) in quads.iter().enumerate() {
            emit(&quad.map(|a| base(v) + a), sides[i / (segments - 1)].face);
        }
        if segments == 3 {
            emit(&[5, 8, 11].map(|a| base(v) + a), sides[0].face);
        }
    }
    Cage::from_parts(
        engine,
        engine.upload(&positions).ok()?,
        engine.upload(&[]).ok()?,
        topo,
        ba_geonodes_gpu::gather(engine, &cage.materials, &owners).ok()?,
        ba_geonodes_gpu::gather(engine, &cage.smooth, &owners).ok()?,
    )
    .ok()
}
