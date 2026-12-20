//! Skin on a single open chain. The root fixes the initial roll, and
//! each edge transports the frame by the shortest rotation. Branch hulls
//! and disconnected islands must not be treated as independent tubes.
use super::{Mesh, stack_geometry};
use ba_blend::{Blend, Value};
use glam::{Quat, Vec2, Vec3};

pub(super) fn apply(
    file: &Blend<'_>,
    raw: Value<'_>,
    src: &Mesh,
    loose_levels: u32,
    simple: bool,
    remaining: &mut usize,
) -> Option<Mesh> {
    let n = src.positions.len();
    if !(2..=65536).contains(&n)
        || !src.corner_verts.is_empty()
        || src.edges.len() != n - 1
        || loose_levels > 6
        || raw.ty() != "SkinModifierData"
    {
        return None;
    }
    let source = file.get(src.old)?;
    let layer = source
        .array("vert_data.layers")
        .chain(source.array("vdata.layers"))
        .find(|l| l.int("type") == 36)?;
    let mut radius = Vec::with_capacity(n);
    let mut root = None;
    for (i, node) in layer.array("data").take(n + 1).enumerate() {
        if node.ty() != "MVertSkin" {
            return None;
        }
        if node.int("flag") & 1 != 0 && root.replace(i).is_some() {
            return None;
        }
        let [x, y, _] = node.floats::<3>("radius");
        if !x.is_finite() || !y.is_finite() || x <= 0. || y <= 0. {
            return None;
        }
        radius.push(Vec2::new(x, y));
    }
    if radius.len() != n {
        return None;
    }
    let root = root?;
    let mut points: Vec<_> = src.positions.iter().copied().map(Vec3::from).collect();
    let mut edges = Vec::new();
    let div = 1usize << loose_levels;
    super::charge(remaining, div * src.edges.len()).ok()?;
    if div * src.edges.len() >= super::MAX_CORNERS / 16 {
        return None;
    }
    let mut links = vec![Vec::new(); n];
    for &[a, b] in &src.edges {
        links.get_mut(a as usize)?.push(b as usize);
        links.get_mut(b as usize)?.push(a as usize);
    }
    if links.iter().any(|x| !(1..=2).contains(&x.len())) {
        return None;
    }
    let coarse = points.clone();
    let adjacent = |a: usize, b: usize| {
        links[a]
            .iter()
            .find(|&&i| i != b)
            .map_or(2. * coarse[a] - coarse[b], |&i| coarse[i])
    };
    for &[a, b] in &src.edges {
        let (a, b) = (a as usize, b as usize);
        if a >= n || b >= n || a == b {
            return None;
        }
        // Catmull-Clark treats loose edges as cubic B-splines with
        // extrapolated endpoints; vertex attributes remain linear.
        let interpolate = |t: f32| {
            if simple || div == 1 {
                return coarse[a].lerp(coarse[b], t);
            }
            let s = 1. - t;
            (adjacent(a, b) * s.powi(3)
                + coarse[a] * (4. - 6. * t * t + 3. * t.powi(3))
                + coarse[b] * (4. - 6. * s * s + 3. * s.powi(3))
                + adjacent(b, a) * t.powi(3))
                / 6.
        };
        points[a] = interpolate(0.);
        points[b] = interpolate(1.);
        let mut u = a;
        for j in 1..div {
            let t = j as f32 / div as f32;
            let v = points.len();
            points.push(interpolate(t));
            radius.push(radius[a].lerp(radius[b], t));
            edges.push((u, v));
            u = v;
        }
        edges.push((u, b));
    }
    let mut segments = Vec::new();
    for (a, b) in edges {
        let r = radius[a].element_sum() * 0.5;
        let s = radius[b].element_sum() * 0.5;
        let cuts = ((points[a].distance(points[b]) / (r + s)) as usize).min(128);
        super::charge(remaining, 16 * (cuts + 1)).ok()?;
        if points.len() + cuts > super::MAX_CORNERS / 16 {
            return None;
        }
        let mut u = a;
        for j in 1..=cuts {
            let t = (j as f32 / (cuts + 1) as f32).powf((s / r + 1.) * 0.5);
            let v = points.len();
            points.push(points[a] * (1. - t) + points[b] * t);
            radius.push(radius[a] * (1. - t) + radius[b] * t);
            segments.push((u, v));
            u = v;
        }
        segments.push((u, b));
    }
    let mut neighbors = vec![Vec::new(); points.len()];
    for &(a, b) in &segments {
        neighbors[a].push(b);
        neighbors[b].push(a);
    }
    if neighbors[root].len() != 1 || neighbors.iter().any(|x| !(1..=2).contains(&x.len())) {
        return None;
    }
    let mut out = Mesh {
        positions: vec![[0.; 3]; points.len() * 4],
        face_offsets: vec![0],
        ..Default::default()
    };
    let mut prev = usize::MAX;
    let mut at = root;
    let mut tangent = (points[neighbors[root][0]] - points[root]).try_normalize()?;
    // Blender uses the same X/Y fallback at both Z poles; -Z
    // therefore carries a left-handed frame through the entire chain.
    let (mut y, mut z) = if tangent.z.abs() >= 1. - f32::EPSILON {
        (Vec3::X, Vec3::Y)
    } else {
        let y = Vec3::Z.cross(tangent).try_normalize()?;
        (y, tangent.cross(y).try_normalize()?)
    };
    let reversed = y.cross(z).dot(tangent) < 0.;
    let mut rank = vec![usize::MAX; points.len()];
    for step in 0..points.len() {
        if rank[at] != usize::MAX {
            return None;
        }
        rank[at] = step;
        let next = neighbors[at].iter().copied().find(|&x| x != prev);
        let direction = match next {
            Some(v) => (points[v] - points[at]).try_normalize()?,
            None => tangent,
        };
        if direction.dot(tangent) < -0.9999 {
            return None;
        }
        let rotation = Quat::from_rotation_arc(tangent, direction);
        let half = Quat::IDENTITY.slerp(rotation, 0.5);
        let u = (half * y) * radius[at].x;
        let v = (half * z) * radius[at].y;
        let p = points[at];
        for (k, q) in [p + u - v, p - u - v, p - u + v, p + u + v]
            .into_iter()
            .enumerate()
        {
            if !q.is_finite() {
                return None;
            }
            out.positions[4 * at + k] = q.to_array();
        }
        let Some(next) = next else {
            if step + 1 != points.len() {
                return None;
            }
            break;
        };
        y = rotation * y;
        z = rotation * z;
        tangent = direction;
        prev = at;
        at = next;
    }
    let mut emit = |quad: [usize; 4]| {
        out.corner_verts.extend(quad.map(|i| i as i32));
        out.face_offsets.push(out.corner_verts.len() as i32);
        out.material_indices.push(0);
        out.sharp_face.push(raw.int("flag") & 1 == 0);
    };
    for (i, ns) in neighbors.iter().enumerate() {
        if ns.len() == 1 {
            let mut cap = [0, 1, 2, 3].map(|k| 4 * i + k);
            if (i != root) != reversed {
                cap.reverse();
            }
            emit(cap);
        }
    }
    for (a, b) in segments {
        for j in 0..4 {
            let k = (j + 1) % 4;
            let mut side = [4 * b + j, 4 * b + k, 4 * a + k, 4 * a + j];
            if (rank[b] < rank[a]) != reversed {
                side.reverse();
            }
            emit(side);
        }
    }
    // BMesh creates the closing edge first. Preserve that encounter
    // order for a subsequent Subsurf, but restore polygon loop zero.
    for quad in out.corner_verts.as_chunks_mut::<4>().0 {
        quad.rotate_right(1);
    }
    stack_geometry::edges(&mut out).ok()?;
    for quad in out.corner_verts.as_chunks_mut::<4>().0 {
        quad.rotate_left(1);
    }
    for quad in out.corner_edges.as_chunks_mut::<4>().0 {
        quad.rotate_left(1);
    }
    Some(out)
}
