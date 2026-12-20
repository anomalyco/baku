//! Three-segment adjacent bevel for polygon fans with an outer arc.
//! Walk the oriented loop disk. A reflex sector contributes two boundary
//! points and a curved side; coplanar spokes split that side, not the cap.
use super::selective_bevel::bevel_geometry::{BevelGeometryOptions, BevelProfile};
use ba_blend::mesh::Mesh;
use glam::{Vec2, Vec3};

#[derive(Clone, Copy)]
struct Loop {
    next: usize,
    prev: usize,
    face: usize,
    normal: Vec3,
    dir: Vec3,
}

struct Sector {
    loops: Vec<usize>,
    delta: Vec3,
    reflex: bool,
}

struct Boundary {
    delta: Vec3,
    // Axis of the next selected edge, or the arc's middle control.
    profile: Profile,
    owner: usize,
}

enum Profile {
    Edge(Vec3),
    Arc(Vec3),
}

struct Sampling {
    three: BevelProfile,
    four: BevelProfile,
    fullness: f32,
}

// The three-step patch samples a refined two-step control net. The
// intermediate points along a real edge use the edge's projected apex;
// the reflex arc instead uses the intersection of the two offset lines.
fn patch(boundary: &[Boundary], sampling: &Sampling) -> Option<Vec<Vec3>> {
    let n = boundary.len();
    let p: Vec<_> = boundary.iter().map(|b| b.delta).collect();
    let avg = |x: &[Vec3]| x.iter().sum::<Vec3>() / n as f32;
    let mut out = p.clone();
    let mut adjusted = Vec::new();
    let mut samples = Vec::new();
    for i in 0..n {
        let (a, b) = (p[i], p[(i + 1) % n]);
        let middle = match boundary[i].profile {
            Profile::Arc(m) => m,
            Profile::Edge(axis) => {
                let chord = (b - a).try_normalize()?;
                let perpendicular = axis - chord * axis.dot(chord);
                if perpendicular.length_squared() < 1e-7 {
                    return None;
                }
                axis * (perpendicular.dot(a) / perpendicular.length_squared())
            }
        };
        let [u, mid, v] = [1, 2, 3].map(|k| sampling.four.point(a, middle, b, k));
        adjusted.push(mid + (2. * mid - a - b) / 6.);
        let r = sampling.three.point(a, middle, b, 1);
        let s = sampling.three.point(a, middle, b, 2);
        let ratio = (a.distance(u) + u.distance(mid) + mid.distance(v) + v.distance(b))
            / (a.distance(r) + r.distance(s) + s.distance(b));
        let x = ((a.distance(r) * ratio - a.distance(u)) / u.distance(mid)).clamp(0., 1.);
        let y = ((b.distance(s) * ratio - b.distance(v)) / v.distance(mid)).clamp(0., 1.);
        samples.push((u.lerp(mid, x), v.lerp(mid, y), x, y));
    }
    let control = avg(&p) * (1. - sampling.fullness);
    let faces: Vec<_> = (0..n)
        .map(|i| (p[i] + adjusted[i] + adjusted[(i + n - 1) % n] + control) * 0.25)
        .collect();
    let edges: Vec<_> = (0..n)
        .map(|i| (adjusted[i] + control + faces[i] + faces[(i + 1) % n]) * 0.25)
        .collect();
    let gamma = match n {
        3 => 0.06524758,
        4 => 0.25,
        5 => 0.40198344,
        6 => 0.52342325,
        _ => return None,
    };
    let center = avg(&edges) + gamma * (control - avg(&faces));
    for i in 0..n {
        let j = (i + n - 1) % n;
        let (a, _, u, _) = samples[i];
        let (_, b, _, v) = samples[j];
        let inner = faces[i].lerp(edges[i], u).lerp(edges[j].lerp(center, u), v);
        out.extend([a, b, inner]);
    }
    Some(out)
}

// Project a generated point onto the closest incident source triangle
// in its UV island. Work in the original polygon fan, not the fillet's
// triangulation: corners sharing an island then use the same projection.
// Barycentric clamping keeps the new value in the original chart hull.
fn loop_uv(
    src: &Mesh,
    loops: &[Loop],
    disk: &[usize],
    triangles: &[Vec<[usize; 3]>],
    owner: usize,
    point: Vec3,
) -> Option<[f32; 2]> {
    let anchor = *disk.iter().find(|&&i| loops[i].face == owner)?;
    let mut best = f32::INFINITY;
    let mut value = Vec2::from(src.uvs[anchor]);
    for &i in disk {
        if src.uvs[i] != src.uvs[anchor] {
            continue;
        }
        // A reflex loop's two neighbors span the exterior of its
        // polygon. Project onto the complete source tessellation instead.
        for &tri in &triangles[loops[i].face] {
            let p = tri.map(|k| Vec3::from(src.positions[src.corner_verts[k] as usize]));
            let uv = tri.map(|k| Vec2::from(src.uvs[k]));
            let a = p[1] - p[0];
            let b = p[2] - p[0];
            let d = point - p[0];
            let normal = a.cross(b);
            let area = normal.length_squared();
            let x = d.cross(b).dot(normal) / area;
            let y = a.cross(d).dot(normal) / area;
            let mut consider = |q: Vec3, v: Vec2| {
                let error = point.distance_squared(q);
                if error < best {
                    best = error;
                    value = v;
                }
            };
            if x >= 0. && y >= 0. && x + y <= 1. {
                consider(
                    p[0] + a * x + b * y,
                    uv[0] * (1. - x - y) + uv[1] * x + uv[2] * y,
                );
            } else {
                for j in 0..3 {
                    let k = (j + 1) % 3;
                    let edge = p[k] - p[j];
                    let t = ((point - p[j]).dot(edge) / edge.length_squared()).clamp(0., 1.);
                    consider(p[j] + t * edge, uv[j].lerp(uv[k], t));
                }
            }
        }
    }
    value.is_finite().then_some(value.to_array())
}

pub(super) fn apply(
    src: &Mesh,
    width: f32,
    angle: f32,
    options: &BevelGeometryOptions,
    material: Option<i32>,
) -> Option<Mesh> {
    options.validate().ok()?;
    let n = src.corner_verts.len();
    if n == 0
        || n > super::MAX_CORNERS / 24
        || src.positions.len() > n
        || src.edges.len() > n
        || src.corner_edges.len() != n
        || (!src.uvs.is_empty() && src.uvs.len() != n)
        || !width.is_finite()
        || width <= 0.
        || !(0.0..=std::f32::consts::PI).contains(&angle)
        || !(0.25..1.).contains(&options.profile)
    {
        return None;
    }
    let sampling = Sampling {
        three: BevelProfile::new(options.profile, 3).ok()?,
        four: BevelProfile::new(options.profile, 4).ok()?,
        fullness: if options.profile == 0.5 {
            0.642
        } else {
            2.3635 * options.profile + 0.000152 * 3. - 0.606
        },
    };
    let vertex = |i: usize| src.corner_verts[i] as usize;
    let point = |i: usize| Vec3::from(src.positions[vertex(i)]);
    let mut loops = Vec::with_capacity(n);
    let mut disks = vec![Vec::new(); src.positions.len()];
    let mut sides = vec![Vec::new(); src.edges.len()];
    for (face, range) in src.face_offsets.windows(2).enumerate() {
        let (a, b) = (range[0] as usize, range[1] as usize);
        if a != loops.len() || b > n || b < a.saturating_add(3) || b - a > 256 {
            return None;
        }
        for i in a..b {
            disks.get_mut(vertex(i))?.push(i);
        }
        let normal = (a + 1..b - 1)
            .map(|i| (point(i) - point(a)).cross(point(i + 1) - point(a)))
            .sum::<Vec3>()
            .try_normalize()?;
        for (i, &edge) in src.corner_edges.iter().enumerate().take(b).skip(a) {
            let next = if i + 1 == b { a } else { i + 1 };
            let prev = if i == a { b - 1 } else { i - 1 };
            let d = point(next) - point(i);
            if options.clamp_overlap && d.length() <= 2. * width {
                return None;
            }
            let dir = d.try_normalize()?;
            if dir.dot(normal).abs() > 0.002 {
                return None;
            }
            loops.push(Loop {
                next,
                prev,
                normal,
                face,
                dir,
            });
            sides.get_mut(edge as usize)?.push(i);
        }
    }
    if loops.len() != n {
        return None;
    }
    let mut opposite = vec![usize::MAX; n];
    let mut selected = vec![false; n];
    let threshold = (angle + 0.000000175).cos();
    for pair in &sides {
        if pair.len() == 1 {
            continue;
        }
        let &[a, b] = pair.as_slice() else {
            return None;
        };
        if vertex(a) != vertex(loops[b].next) || vertex(b) != vertex(loops[a].next) {
            return None;
        }
        opposite[a] = b;
        opposite[b] = a;
        selected[a] = loops[a].normal.dot(loops[b].normal) < threshold;
        selected[b] = selected[a];
    }
    let mut out = Mesh {
        face_offsets: vec![0],
        ..Default::default()
    };
    let mut parents = Vec::new();
    let mut owners = Vec::new();
    let mut inset = vec![Vec::<i32>::new(); n];
    let mut paths = vec![[0; 4]; n];
    let mut emit = |indices: &[i32], owner: usize, generated: bool| {
        out.corner_verts.extend(indices);
        out.face_offsets.push(out.corner_verts.len() as i32);
        let source = src.material_indices.get(owner).copied().unwrap_or(0);
        out.material_indices.push(if generated {
            material.unwrap_or(source)
        } else {
            source
        });
        out.sharp_face
            .push(src.sharp_face.get(owner).copied().unwrap_or(false));
        owners.push(owner);
    };
    // BMesh keeps unchanged vertices in the original domain, then
    // appends generated disks in source vertex order.
    for (v, disk) in disks.iter().enumerate() {
        if !disk.iter().any(|&i| selected[i] || selected[loops[i].prev]) {
            let base = out.positions.len() as i32;
            out.positions.push(src.positions[v]);
            parents.push(v);
            for &i in disk {
                inset[i].push(base);
            }
        }
    }
    for (v, disk) in disks.iter().enumerate() {
        if disk.is_empty() || disk.len() > 64 {
            return None;
        }
        let base = out.positions.len() as i32;
        let Some(&start) = disk
            .iter()
            .filter(|&&i| selected[i])
            .min_by_key(|&&i| src.corner_edges[i])
        else {
            if disk.iter().any(|&k| selected[loops[k].prev]) {
                return None;
            }
            continue;
        };
        let mut i = start;
        let mut sectors = Vec::new();
        let mut count = 0;
        loop {
            let mut ring = Vec::new();
            let first = i;
            loop {
                count += 1;
                if count > disk.len() {
                    return None;
                }
                ring.push(i);
                i = opposite[loops[i].prev];
                if i == usize::MAX {
                    return None;
                }
                if selected[i] {
                    break;
                }
            }
            let a = loops[first].dir;
            let b = loops[i].dir;
            let normal = loops[first].normal;
            let left = normal.cross(a);
            let right = b.cross(normal);
            let denom = 1. + left.dot(right);
            if denom < 1e-5 {
                return None;
            }
            // A lone intermediate edge constrains the offset to slide
            // along the spoke, including at a bend in a cylindrical rim.
            let delta = if ring.len() == 2 && loops[ring[1]].normal.dot(normal) < 0.9999 {
                let spoke = loops[ring[1]].dir;
                let sine = spoke.cross(a).length();
                if sine < 1e-5 {
                    return None;
                }
                spoke / sine
            } else {
                if ring.iter().any(|&k| loops[k].normal.dot(normal) < 0.9999) {
                    return None;
                }
                (left + right) / denom
            };
            sectors.push(Sector {
                loops: ring,
                delta,
                reflex: a.cross(b).dot(normal) < -1e-5,
            });
            if i == start {
                break;
            }
        }
        if count != disk.len() || !(2..=6).contains(&sectors.len()) {
            return None;
        }
        let m = sectors.len();
        // Start at the sector between the first and last authored
        // selected edges, irrespective of the disk traversal direction.
        if src.corner_edges[sectors[1].loops[0]] < src.corner_edges[sectors[m - 1].loops[0]] {
            sectors.rotate_right(1);
        }
        let mut boundary = Vec::new();
        let mut starts = Vec::new();
        let mut arc = false;
        for (j, s) in sectors.iter().enumerate() {
            let next = (j + 1) % m;
            let prev = (j + m - 1) % m;
            let a = loops[s.loops[0]].dir;
            let b = loops[sectors[next].loops[0]].dir;
            let owner = s.loops[0];
            starts.push(boundary.len());
            let mut delta = s.delta;
            if s.reflex && m >= 3 {
                if arc {
                    return None;
                }
                arc = true;
                boundary.push(Boundary {
                    delta: delta + a * a.dot(sectors[prev].delta - delta),
                    profile: Profile::Arc(delta),
                    owner,
                });
                delta += b * b.dot(sectors[next].delta - delta);
            }
            boundary.push(Boundary {
                delta,
                profile: Profile::Edge(b),
                owner: *s.loops.last()?,
            });
        }
        let len = boundary.len();
        let pos = Vec3::from(src.positions[v]);
        if len == 2 {
            let [a, b] = [boundary[0].delta, boundary[1].delta];
            if loops[start].dir.dot(loops[sectors[1].loops[0]].dir) > -0.5 {
                return None;
            }
            parents.extend([v; 4]);
            out.positions.extend(
                [
                    a,
                    b,
                    sampling.three.point(a, Vec3::ZERO, b, 1),
                    sampling.three.point(a, Vec3::ZERO, b, 2),
                ]
                .map(|d| (pos + d * width).to_array()),
            );
            for (j, s) in sectors.iter().enumerate() {
                for &k in &s.loops {
                    inset[k].push(base + j as i32);
                }
                paths[s.loops[0]] =
                    if j == 0 { [0, 2, 3, 1] } else { [1, 3, 2, 0] }.map(|x| base + x);
            }
            continue;
        }
        let points = patch(&boundary, &sampling)?;
        parents.extend(std::iter::repeat_n(v, points.len()));
        out.positions
            .extend(points.iter().map(|&d| (pos + width * d).to_array()));
        let corner = |j: usize| base + j as i32;
        let inner = |j: usize| base + (len + 3 * j) as i32;
        for (j, s) in sectors.iter().enumerate() {
            let k = starts[j];
            let prev = (k + len - 1) % len;
            paths[s.loops[0]] = [corner(k), inner(k) + 1, inner(prev), corner(prev)];
            if matches!(boundary[k].profile, Profile::Arc(_)) {
                // Reverse the cap's arc on the inset face. Spokes in the
                // same plane terminate at a shared boundary sample.
                let row = [corner(k + 1), inner(k + 1) + 1, inner(k), corner(k)];
                let size = s.loops.len();
                if size > 3 {
                    return None;
                }
                for (idx, &l) in s.loops.iter().rev().enumerate() {
                    inset[l].extend_from_slice(
                        &row[(3 * idx).div_ceil(size)..=(3 * (idx + 1)).div_ceil(size)],
                    );
                }
            } else {
                for &l in &s.loops {
                    inset[l].push(corner(k));
                }
            }
        }
        for j in 0..len {
            let next = (j + 1) % len;
            let f = loops[boundary[j].owner].face;
            emit(&[corner(j), inner(j), inner(j) + 2, inner(j) + 1], f, true);
            emit(
                &[inner(j), inner(next) + 1, inner(next) + 2, inner(j) + 2],
                f,
                true,
            );
        }
        let face: Vec<_> = (0..len).map(|j| inner(j) + 2).collect();
        emit(&face, loops[boundary[0].owner].face, true);
    }
    if out.positions.iter().flatten().any(|x| !x.is_finite()) {
        return None;
    }
    for pair in sides {
        if pair.len() == 1 {
            continue;
        }
        let (a, b) = (pair[0], pair[1]);
        if !selected[a] {
            continue;
        }
        let (left, right) = (paths[a], paths[b]);
        for k in 0..3 {
            emit(
                &[right[3 - k], left[k], left[k + 1], right[2 - k]],
                if k < 2 { loops[a].face } else { loops[b].face },
                true,
            );
        }
    }
    // Acute corners can travel much farther than one bevel width.
    // Decline overlap-clamped fans if either end crossed its peer.
    if options.clamp_overlap {
        for (i, l) in loops.iter().enumerate() {
            let start = *inset[i].last()? as usize;
            let end = *inset[l.next].first()? as usize;
            let d = Vec3::from(out.positions[end]) - Vec3::from(out.positions[start]);
            if d.dot(l.dir) <= 0. {
                return None;
            }
        }
    }
    for (f, range) in src.face_offsets.windows(2).enumerate() {
        let ids: Vec<_> = inset[range[0] as usize..range[1] as usize]
            .iter()
            .flatten()
            .copied()
            .collect();
        emit(&ids, f, false);
    }
    if !src.uvs.is_empty() {
        let mut triangles = Vec::with_capacity(src.face_count());
        for w in src.face_offsets.windows(2) {
            let first = w[0] as usize;
            let mut tris = Vec::new();
            crate::triangulate::checked_triangles(
                (w[1] - w[0]) as usize,
                |i| point(first + i).to_array(),
                &mut tris,
            )
            .ok()?;
            for t in &mut tris {
                *t = t.map(|i| first + i);
            }
            triangles.push(tris);
        }
        let mut work = 32_000_000usize;
        let mut tex = Vec::with_capacity(out.corner_verts.len());
        for (f, owner) in owners.into_iter().enumerate() {
            for &id in out.face_verts(f)? {
                let v = id as usize;
                let disk = &disks[parents[v]];
                work =
                    work.checked_sub(disk.iter().map(|&i| triangles[loops[i].face].len()).sum())?;
                tex.push(loop_uv(
                    src,
                    &loops,
                    disk,
                    &triangles,
                    owner,
                    out.positions[v].into(),
                )?);
            }
        }
        out.uvs = tex.into();
    }
    // Inset polygons come last. A reflex corner can add several loops;
    // only the last one continues the original outgoing edge.
    if src.sharp_edge.contains(&true) {
        let mut index = out.face_offsets[out.face_count() - src.face_count()] as usize;
        let outgoing = inset.iter().map(|row| {
            index += row.len();
            index - 1
        });
        restore_sharp(src, &mut out, outgoing)?;
    }
    Some(out)
}

// An original sharp edge becomes two distinct border edges on a fillet.
// Do not mark the interior profile rows. On unselected edges both loops
// still refer to one edge, and assigning it twice is intentional.
pub(super) fn restore_sharp(
    src: &Mesh,
    out: &mut Mesh,
    outgoing: impl Iterator<Item = usize>,
) -> Option<()> {
    if src.sharp_edge.contains(&true) {
        super::stack_geometry::edges(out).ok()?;
        out.sharp_edge.resize(out.edges.len(), false);
        for (&edge, corner) in src.corner_edges.iter().zip(outgoing) {
            if *src.sharp_edge.get(edge as usize)? {
                let id = *out.corner_edges.get(corner)? as usize;
                *out.sharp_edge.get_mut(id)? = true;
            }
        }
    }
    Some(())
}
