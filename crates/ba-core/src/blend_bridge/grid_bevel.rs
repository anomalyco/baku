//! Circular edge profiles on rectangular grids. A subdivision along a
//! crease has a single profile shared by both strips, not a pair of caps.
//! Build that profile from the incident edges (never by spatial welding).
use ba_blend::mesh::Mesh;
use glam::{Vec2, Vec3};

use super::selective_bevel::bevel_geometry::{BevelGeometryOptions, BevelProfile};

#[derive(Default)]
struct Disk {
    edges: Vec<Vec3>,
    offsets: Vec<Vec3>,
    normal: Vec3,
    first: i32,
    owners: Vec<usize>,
}

impl Disk {
    fn path(&self, from: usize, to: usize, segments: usize) -> Option<[i32; 4]> {
        if from == to {
            return None;
        }
        let mut ids = match (self.offsets.len(), segments) {
            (2, 2) => [0, 2, 1, 0],
            (2, 3) => [0, 2, 3, 1],
            (3, 2) => [[0, 3, 1, 0], [1, 5, 2, 0], [2, 6, 0, 0]]
                [if to == (from + 1) % 3 { from } else { to }],
            (3, 3) => [[0, 3, 7, 1], [1, 6, 10, 2], [2, 9, 4, 0]]
                [if to == (from + 1) % 3 { from } else { to }],
            _ => return None,
        };
        if ids[0] != from as i32 {
            ids[..=segments].reverse();
        }
        Some(ids.map(|i| i + self.first))
    }
}

#[derive(Clone, Copy)]
struct Side {
    face: usize,
    start: usize,
    end: usize,
    normal: Vec3,
}

// Blender builds a unit octant, refines its two-segment control mesh
// once and projects the resampled patch onto x^r + y^r + z^r = 1.
// Symmetry leaves only two distinct points for each corner orientation.
fn octant(profile: f32, segments: usize) -> Option<(Vec2, Vec2)> {
    let r = super::selective_bevel::bevel_geometry::profile_exponent(profile).ok()?;
    if !(1.0..10000.).contains(&r) {
        return None;
    }
    let inv = r.recip();
    let half = 0.5f32.powf(inv);
    if segments == 2 {
        return Some((Vec2::splat(half), Vec2::splat(3f32.powf(-inv))));
    }
    let project = |p: Vec3| {
        let q = p / (p.x.powf(r) + p.y.powf(r) + p.z.powf(r)).powf(inv);
        Vec2::new(q.x, q.y)
    };
    let basis = [Vec3::X, Vec3::Y, Vec3::Z];
    let mid = [0, 1, 2].map(|i| (basis[i] + basis[(i + 1) % 3]) * half);
    let adjusted = [0, 1, 2].map(|i| mid[i] + (2. * mid[i] - basis[i] - basis[(i + 1) % 3]) / 6.);
    let control = Vec3::splat(if r > 1.5 { 1.4 } else { 1.0 }) / 3f32.sqrt();
    let face = [0, 1, 2].map(|i| (basis[i] + adjusted[i] + adjusted[(i + 2) % 3] + control) * 0.25);
    let edge = [0, 1, 2].map(|i| (adjusted[i] + control + face[i] + face[(i + 1) % 3]) * 0.25);
    let center = (edge[0] + edge[1] + edge[2]) / 3.
        + 0.065_247_58 * (control - (face[0] + face[1] + face[2]) / 3.);
    // Equal-chord profiles place the first third 1/3 along the
    // second interval of the four-segment boundary.
    let q = BevelProfile::new(profile, 4).ok()?.xy(1);
    let boundary = project(Vec3::new(q.y, q.x, 0.).lerp(mid[0], 1. / 3.));
    let interior = project((4. * face[0] + 2. * (edge[0] + edge[2]) + center) / 9.);
    (boundary.is_finite() && interior.is_finite()).then_some((boundary, interior))
}

pub(super) fn apply(src: &Mesh, width: f32, segments: usize, angle: f32) -> Option<Mesh> {
    apply_with_options(
        src,
        width,
        segments,
        angle,
        &BevelGeometryOptions::default(),
    )
}

pub(super) fn apply_with_options(
    src: &Mesh,
    width: f32,
    segments: usize,
    angle: f32,
    options: &BevelGeometryOptions,
) -> Option<Mesh> {
    let n = src.corner_verts.len();
    if options.validate().is_err()
        || !(2..=3).contains(&segments)
        || !(0.001..1.57).contains(&angle)
        || !width.is_finite()
        || width <= 0.
        || src.corner_edges.len() != n
        || src.edges.len() > n
        || src.positions.len() > n
        || src.face_offsets.windows(2).any(|w| w[1] - w[0] != 4)
        || src.edges.is_empty()
    {
        return None;
    }
    let vertex = |i: usize| src.corner_verts[i] as usize;
    let pos = |v: usize| Vec3::from(src.positions[v]);
    let point = |i: usize| pos(vertex(i));
    let mut sides = vec![[None; 2]; src.edges.len()];
    for (face, start) in (0..n).step_by(4).enumerate() {
        let mut normal = Vec3::ZERO;
        for i in 0..4 {
            let a = start + i;
            let b = start + (i + 1) % 4;
            let c = start + (i + 3) % 4;
            let dir = (point(b) - point(a)).try_normalize()?;
            let other = (point(c) - point(a)).try_normalize()?;
            if dir.dot(other).abs() > 1e-5 {
                return None;
            }
            let cross = dir.cross(other);
            if i == 0 {
                normal = cross;
            }
            if !cross.abs_diff_eq(normal, 1e-5) {
                return None;
            }
            let edge = src.corner_edges[a] as usize;
            let [x, y] = *src.edges.get(edge)?;
            let [u, v] = [src.corner_verts[a], src.corner_verts[b]];
            if [x, y] != [u, v] && [y, x] != [u, v] {
                return None;
            }
            let pair = &mut sides[edge];
            if pair[1].is_some() {
                return None;
            }
            pair[usize::from(pair[0].is_some())] = Some(Side {
                face,
                start: a,
                end: b,
                normal,
            });
        }
    }
    let mut disks: Vec<Disk> = (0..src.positions.len()).map(|_| Disk::default()).collect();
    let mut selected = vec![false; sides.len()];
    for (i, pair) in sides.iter().enumerate() {
        let a = pair[0]?;
        let Some(b) = pair[1] else { continue };
        if vertex(a.start) != vertex(b.end) || vertex(a.end) != vertex(b.start) {
            return None;
        }
        let dot = a.normal.dot(b.normal);
        if dot > 0.99999 {
            continue;
        }
        if dot.abs() > 1e-5 {
            return None;
        }
        selected[i] = true;
        let [v, w] = src.edges[i].map(|v| v as usize);
        let d = pos(w) - pos(v);
        if d.length() <= 1e-9 || (options.clamp_overlap && d.length() <= width * 2.) {
            return None;
        }
        disks[v].edges.push(d.normalize());
        disks[w].edges.push(-d.normalize());
    }
    if !selected.contains(&true) {
        return None;
    }
    let profile = BevelProfile::new(options.profile, segments).ok()?;
    let shape = octant(options.profile, segments);
    let mut out = Mesh {
        face_offsets: vec![0],
        ..Default::default()
    };
    let mut corner_uv = src.uvs.to_vec();
    let mut delta = vec![Vec3::ZERO; n];
    for (i, d) in delta.iter_mut().enumerate() {
        let disk = &mut disks[vertex(i)];
        if disk.edges.is_empty() {
            continue;
        }
        for (next, prev) in [(1, 3), (3, 1)] {
            let peer = i / 4 * 4 + (i + next) % 4;
            let other = i / 4 * 4 + (i + prev) % 4;
            let edge = src.corner_edges[if next == 1 { i } else { peer }] as usize;
            if selected[edge] {
                let axis = point(other) - point(i);
                if axis.length() <= 1e-9 || (options.clamp_overlap && axis.length() <= 2. * width) {
                    return None;
                }
                *d += axis.normalize();
                if !corner_uv.is_empty() {
                    let uv = Vec2::from(corner_uv[i])
                        + (Vec2::from(src.uvs[other]) - Vec2::from(src.uvs[i]))
                            * (width / axis.length());
                    corner_uv[i] = uv.to_array();
                }
            }
        }
        if !disk.offsets.iter().any(|o| d.abs_diff_eq(*o, 1e-5)) {
            disk.offsets.push(*d);
            disk.owners.push(i / 4);
            let p = point(i);
            disk.normal += (point(i / 4 * 4 + (i + 1) % 4) - p)
                .cross(point(i / 4 * 4 + (i + 3) % 4) - p)
                .normalize();
        }
    }
    for (i, disk) in disks.iter_mut().enumerate() {
        if disk.edges.is_empty() {
            disk.first = out.positions.len() as i32;
            out.positions.push(src.positions[i]);
        }
    }
    for (i, disk) in disks.iter_mut().enumerate() {
        if disk.edges.is_empty() {
            continue;
        }
        disk.first = out.positions.len() as i32;
        let p = pos(i);
        let offsets = &mut disk.offsets;
        let mut add = |delta: Vec3| out.positions.push((p + width * delta).to_array());
        match (disk.edges.as_slice(), offsets.len()) {
            ([a, b], 2) if a.dot(*b) > -0.99999 => return None,
            ([_] | [_, _], 2) => {
                if offsets[0].dot(offsets[1]).abs() > 1e-5
                    || offsets
                        .iter()
                        .any(|o| (o.length_squared() - 1.).abs() > 1e-5)
                {
                    return None;
                }
                if offsets[1].cross(offsets[0]).dot(disk.edges[0]) < 0. {
                    offsets.swap(0, 1);
                    disk.owners.swap(0, 1);
                }
                let (a, b) = (offsets[0], offsets[1]);
                add(a);
                add(b);
                for j in 1..segments {
                    let q = profile.xy(j);
                    add((1. - q.x) * a + (1. - q.y) * b);
                }
            }
            ([a, b, c], 3) => {
                let (boundary, inner) = shape?;
                let center = *a + *b + *c;
                let mut axes = [-*b, -*a, -*c];
                if axes[0].cross(axes[1]).dot(disk.normal) < 0. {
                    axes.swap(1, 2);
                }
                for (j, axis) in axes.iter().enumerate() {
                    let target = center + *axis;
                    if !offsets[j..].iter().any(|d| d.abs_diff_eq(target, 1e-5)) {
                        return None;
                    }
                    let k = offsets[j..]
                        .iter()
                        .position(|d| d.abs_diff_eq(target, 1e-5))?;
                    offsets.swap(j, j + k);
                    disk.owners.swap(j, j + k);
                    add(target);
                }
                if segments == 2 {
                    for j in 0..3 {
                        add(center + (axes[j] + axes[(j + 1) % 3]) * boundary.x);
                        if j == 0 {
                            add(center * (1. - inner.x));
                        }
                    }
                } else {
                    // Unit-octant adjacent patch, as in trihedral::refine.
                    for j in 0..3 {
                        let (d, s, t) = (axes[j], axes[(j + 1) % 3], axes[(j + 2) % 3]);
                        add(center + boundary.x * d + boundary.y * s);
                        add(center + boundary.x * d + boundary.y * t);
                        add(center + inner.x * d + inner.y * (s + t));
                    }
                }
            }
            _ => return None,
        }
    }
    let local = |i: usize| {
        let disk = &disks[vertex(i)];
        if disk.edges.is_empty() {
            Some(0)
        } else {
            disk.offsets
                .iter()
                .position(|o| o.abs_diff_eq(delta[i], 1e-5))
        }
    };
    let mut uv = Vec::new();
    let mut emit = |indices: &[i32], owner: usize, values: &[[f32; 2]]| {
        out.corner_verts.extend_from_slice(indices);
        out.face_offsets.push(out.corner_verts.len() as i32);
        out.sharp_face
            .push(src.sharp_face.get(owner).copied().unwrap_or(false));
        out.material_indices
            .push(src.material_indices.get(owner).copied().unwrap_or(0));
        if !corner_uv.is_empty() {
            uv.extend_from_slice(&values[..indices.len()]);
        }
    };
    let tex = |i: usize| corner_uv.get(i).copied().unwrap_or_default();
    let mut patch_uv = vec![[[0.; 2]; 3]; disks.len()];
    for (f, start) in (0..n).step_by(4).enumerate() {
        let mut face = [0; 4];
        for (j, index) in face.iter_mut().enumerate() {
            let i = start + j;
            let v = vertex(i);
            let k = local(i)?;
            *index = disks[v].first + k as i32;
            patch_uv[v][k] = tex(i);
        }
        emit(
            &face,
            f,
            &std::array::from_fn::<_, 4, _>(|j| tex(start + j)),
        );
    }
    // Use the same arithmetic for a strip traversed in either direction.
    // Otherwise a one-ULP discrepancy creates an artificial UV seam.
    let blend = |a: [f32; 2], b: [f32; 2], k: usize| {
        std::array::from_fn(|i| {
            ((f64::from(a[i]) * (segments - k) as f64 + f64::from(b[i]) * k as f64)
                / segments as f64) as f32
        })
    };
    for (edge, pair) in sides.iter().enumerate() {
        if !selected[edge] {
            continue;
        }
        let [Some(a), Some(b)] = *pair else {
            return None;
        };
        let start = disks[vertex(a.start)].path(local(a.start)?, local(b.end)?, segments)?;
        let end = disks[vertex(a.end)].path(local(a.end)?, local(b.start)?, segments)?;
        let at = |i, j, k: usize| blend(tex(i), tex(j), k);
        for k in 0..segments {
            emit(
                &[end[k], start[k], start[k + 1], end[k + 1]],
                if k < segments.div_ceil(2) {
                    a.face
                } else {
                    b.face
                },
                &[
                    at(a.end, b.start, k),
                    at(a.start, b.end, k),
                    at(a.start, b.end, k + 1),
                    at(a.end, b.start, k + 1),
                ],
            );
        }
    }
    for (v, disk) in disks.iter().enumerate() {
        if disk.offsets.len() != 3 {
            continue;
        }
        let values = patch_uv[v].map(Vec2::from);
        let center = ((values[0] + values[1] + values[2]) / 3.).to_array();
        let mut boundary = [center; 12];
        for j in 0..3 {
            let next = (j + 1) % 3;
            let ids = disk.path(j, next, segments)?;
            for k in 0..segments {
                boundary[(ids[k] - disk.first) as usize] =
                    blend(patch_uv[v][j], patch_uv[v][next], k);
            }
        }
        let mut patch = |face: &[i32]| {
            let ids: Vec<_> = face.iter().map(|&i| disk.first + i).collect();
            let mut attr = [center; 4];
            for (k, &i) in face.iter().enumerate() {
                attr[k] = boundary[i as usize];
            }
            let sector = match face[0] {
                0..=2 => face[0] as usize,
                i => (i as usize - 3) / 3,
            };
            emit(&ids, disk.owners[sector], &attr);
        };
        if segments == 2 {
            for f in [[0, 3, 4, 6], [1, 5, 4, 3], [2, 6, 4, 5]] {
                patch(&f);
            }
        } else {
            for f in [
                [0, 3, 5, 4],
                [3, 7, 8, 5],
                [1, 6, 8, 7],
                [6, 10, 11, 8],
                [2, 9, 11, 10],
                [9, 4, 5, 11],
            ] {
                patch(&f);
            }
            patch(&[5, 8, 11]);
        }
    }
    out.uvs = uv.into();
    if out.sharp_face.iter().all(|&x| x) {
        // Suppress round-off seams where successive flat strips meet.
        // Blender's glTF exporter identifies normals at four decimal places.
        // Keep a unit, full-precision representative for each direction.
        let mut directions = std::collections::HashMap::new();
        let normals = (0..out.face_count())
            .map(|f| super::nonmesh::polygon_caps::normal(&out, out.face_verts(f).unwrap()))
            .map(|n| {
                *directions
                    .entry(n.map(|c| (c * 10_000.).round_ties_even() as i32))
                    .or_insert(n)
            })
            .collect();
        out.custom_normals = Some(ba_blend::mesh::CustomNormals::Float(
            ba_blend::mesh::MeshDomain::Face,
            normals,
        ));
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn superellipse_and_overlap_options_are_safe_on_grids() {
        let positions = vec![
            [0., 0., 0.],
            [1., 0., 0.],
            [1., 1., 0.],
            [0., 1., 0.],
            [0., 0., 1.],
            [1., 0., 1.],
            [1., 1., 1.],
            [0., 1., 1.],
        ];
        let faces = [
            [0, 3, 2, 1],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [3, 7, 6, 2],
            [0, 4, 7, 3],
            [1, 2, 6, 5],
        ];
        let mut mesh = Mesh {
            positions,
            face_offsets: vec![0],
            ..Mesh::default()
        };
        let mut edge_ids = std::collections::HashMap::new();
        let mut edges: Vec<[i32; 2]> = Vec::new();
        for face in faces {
            for k in 0..4 {
                let u = face[k];
                let v = face[(k + 1) % 4];
                let key = (u.min(v), u.max(v));
                let id = *edge_ids.entry(key).or_insert_with(|| {
                    let id = edges.len() as i32;
                    edges.push([u, v]);
                    id
                });
                mesh.corner_verts.push(u);
                mesh.corner_edges.push(id);
            }
            mesh.face_offsets.push(mesh.corner_verts.len() as i32);
            mesh.sharp_face.push(false);
            mesh.material_indices.push(0);
        }
        mesh.edges = edges;

        let angle = 30.0_f32.to_radians();
        assert!(apply(&mesh, 0.1, 2, angle).is_some());
        let shaped = apply_with_options(
            &mesh,
            0.1,
            2,
            angle,
            &BevelGeometryOptions {
                profile: 0.7,
                clamp_overlap: true,
            },
        );
        let shaped = shaped.unwrap();
        assert_eq!(shaped.positions.len(), 56);
        assert!(shaped.positions.iter().flatten().all(|v| v.is_finite()));
        assert!(apply(&mesh, 0.6, 2, angle).is_none());
        let overlap_off = apply_with_options(
            &mesh,
            0.6,
            2,
            angle,
            &BevelGeometryOptions {
                profile: 0.5,
                clamp_overlap: false,
            },
        );
        assert!(overlap_off.is_some());
    }
}
