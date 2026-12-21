//! Blender's Weighted Normal modifier on the authored polygon mesh.
//!
//! Blender builds one aggregate normal per vertex, or per smooth fan when
//! Keep Sharp is enabled, then writes those directions as custom corner
//! normals. Smooth fans follow Blender's corner-space topology gates: sharp
//! faces, sharp edges, non-manifold edges, and opposite-winding faces all
//! break a fan.

use ba_blend::Value;
use ba_blend::mesh::{CustomNormals, Mesh, MeshDomain};
use std::collections::HashMap;

const MAX_ELEMENTS: usize = 2_000_000;
const VECTOR_EPS: f32 = 1e-6;
const MODE_FACE: i64 = 0;
const MODE_ANGLE: i64 = 1;
const MODE_FACE_ANGLE: i64 = 2;
const KEEP_SHARP: i64 = 1;
const CACHED_POWERS: usize = 128;

/// Apply a supported Weighted Normal modifier in place.
///
/// Vertex groups, face influence, and unknown flags are unsupported and
/// return `None` rather than producing partial or different shading.
pub(super) fn apply(raw: Value<'_>, mesh: &mut Mesh) -> Option<()> {
    if raw.ty() != "WeightedNormalModifierData" {
        return None;
    }
    let mode = raw.int("mode");
    if !(MODE_FACE..=MODE_FACE_ANGLE).contains(&mode) {
        return None;
    }
    let flags = raw.int("flag");
    if flags & !KEEP_SHARP != 0 || !raw.string("defgrp_name").is_empty() {
        return None;
    }
    let weight = raw.int("weight");
    if !(1..=100).contains(&weight) {
        return None;
    }
    let thresh = raw.float("thresh");
    if !thresh.is_finite() || thresh < 0. {
        return None;
    }
    let keep_sharp = flags & KEEP_SHARP != 0;

    let out = {
        let corners = mesh.corner_verts.len();
        let verts = mesh.positions.len();
        let edges = mesh.edges.len();
        let faces = mesh.face_count();
        if verts > MAX_ELEMENTS
            || edges > MAX_ELEMENTS
            || corners > MAX_ELEMENTS
            || faces > MAX_ELEMENTS
            || corners > i32::MAX as usize
            || mesh.face_offsets.is_empty()
            || mesh.face_offsets[0] != 0
            || mesh.face_offsets.last().copied()? != i32::try_from(corners).ok()?
        {
            return None;
        }
        for pair in mesh.face_offsets.windows(2) {
            if pair[1] < pair[0] || pair[1] - pair[0] < 3 {
                return None;
            }
        }
        for &vertex in &mesh.corner_verts {
            if vertex < 0 || vertex as usize >= verts {
                return None;
            }
        }
        if !mesh.positions.iter().flatten().all(|x| x.is_finite()) {
            return None;
        }
        if keep_sharp {
            if mesh.corner_edges.len() != corners {
                return None;
            }
            for &edge in &mesh.corner_edges {
                if edge < 0 || edge as usize >= edges {
                    return None;
                }
            }
        }

        let existing = match mesh.custom_normals.as_ref() {
            None => None,
            Some(CustomNormals::Float(MeshDomain::Corner, values)) if values.len() == corners => {
                Some(values.as_slice())
            }
            Some(CustomNormals::Encoded(MeshDomain::Corner, values))
                if values.len() == corners && values.iter().all(|p| *p == [0, 0]) =>
            {
                None
            }
            _ => return None,
        };

        let mut face_of_corner = vec![0usize; corners];
        for face in 0..faces {
            let start = mesh.face_offsets[face] as usize;
            let end = mesh.face_offsets[face + 1] as usize;
            face_of_corner[start..end].fill(face);
        }

        let mut face_normals = Vec::with_capacity(faces);
        let mut face_areas = vec![0f32; faces];
        for (face, area) in face_areas.iter_mut().enumerate() {
            let start = mesh.face_offsets[face] as usize;
            let end = mesh.face_offsets[face + 1] as usize;
            let verts = &mesh.corner_verts[start..end];
            face_normals.push(face_normal(&mesh.positions, verts));
            if mode == MODE_FACE || mode == MODE_FACE_ANGLE {
                *area = face_area(&mesh.positions, verts);
            }
        }

        let mut corner_angles = Vec::new();
        if mode == MODE_ANGLE || mode == MODE_FACE_ANGLE {
            corner_angles.resize(corners, 0f32);
            for face in 0..faces {
                let start = mesh.face_offsets[face] as usize;
                let end = mesh.face_offsets[face + 1] as usize;
                for (corner, angle) in corner_angles.iter_mut().enumerate().take(end).skip(start) {
                    let point = mesh.positions[mesh.corner_verts[corner] as usize];
                    let previous = mesh.positions[mesh.corner_verts
                        [if corner == start { end - 1 } else { corner - 1 }]
                        as usize];
                    let next = mesh.positions[mesh.corner_verts
                        [if corner + 1 == end { start } else { corner + 1 }]
                        as usize];
                    let ray_previous = normalize(sub(previous, point));
                    let ray_next = normalize(sub(point, next));
                    *angle = std::f32::consts::PI - angle_normalized(ray_previous, ray_next);
                }
            }
        }

        let (space_of_corner, fan_normals, space_count) = if keep_sharp {
            let (spaces, normals, count) = build_fans(mesh, &face_of_corner, &face_normals)?;
            (spaces, normals, count)
        } else {
            (Vec::new(), Vec::new(), 0)
        };

        let mut pairs: Vec<(f32, usize)> =
            Vec::with_capacity(if mode == MODE_FACE { faces } else { corners });
        if mode == MODE_FACE {
            for (face, &area) in face_areas.iter().enumerate() {
                pairs.push((area, face));
            }
        } else if mode == MODE_ANGLE {
            for (corner, &angle) in corner_angles.iter().enumerate() {
                pairs.push((angle, corner));
            }
        } else {
            for (corner, &angle) in corner_angles.iter().enumerate() {
                pairs.push((angle * face_areas[face_of_corner[corner]], corner));
            }
        }
        // Finite input coordinates can still overflow an area cross
        // product. Never sort a partially ordered set of weights.
        if pairs.iter().any(|(value, _)| !value.is_finite()) {
            return None;
        }
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0));

        let mut weight_factor = weight as f32 / 50.;
        if weight == 100 {
            weight_factor = i16::MAX as f32;
        } else if weight == 1 {
            weight_factor = 1. / i16::MAX as f32;
        } else if (weight_factor - 1.) * 25. > 1. {
            weight_factor = (weight_factor - 1.) * 25.;
        }

        let mut items = vec![Aggregate::default(); if keep_sharp { space_count } else { verts }];
        let mut cached = [0f32; CACHED_POWERS];
        if mode == MODE_FACE {
            for &(value, face) in &pairs {
                let normal = face_normals[face];
                let start = mesh.face_offsets[face] as usize;
                let end = mesh.face_offsets[face + 1] as usize;
                for (corner, &v) in mesh.corner_verts.iter().enumerate().take(end).skip(start) {
                    let vertex = v as usize;
                    let item = if keep_sharp {
                        space_of_corner[corner]
                    } else {
                        vertex
                    };
                    aggregate(
                        &mut items[item],
                        normal,
                        value,
                        thresh,
                        weight_factor,
                        &mut cached,
                    );
                }
            }
        } else {
            for &(value, corner) in &pairs {
                let vertex = mesh.corner_verts[corner] as usize;
                let item = if keep_sharp {
                    space_of_corner[corner]
                } else {
                    vertex
                };
                aggregate(
                    &mut items[item],
                    face_normals[face_of_corner[corner]],
                    value,
                    thresh,
                    weight_factor,
                    &mut cached,
                );
            }
        }

        for item in &mut items {
            let normal = item.normal;
            let length = length(normal);
            item.normal = if length.is_finite() && length >= VECTOR_EPS {
                scale(normal, 1. / length)
            } else {
                [0.; 3]
            };
        }

        let mut out = vec![[0.; 3]; corners];
        if keep_sharp {
            for corner in 0..corners {
                let normal = items[space_of_corner[corner]].normal;
                out[corner] = if normal != [0.; 3] {
                    normal
                } else if let Some(old) = existing {
                    old[corner]
                } else {
                    fan_normals[corner]
                };
            }
        } else {
            let vertex_normals = (items.iter().any(|item| item.normal == [0.; 3])).then(|| {
                compute_vertex_normals(
                    &mesh.positions,
                    &mesh.corner_verts,
                    &mesh.face_offsets,
                    &face_normals,
                )
            });
            for (dst, &v) in out.iter_mut().zip(&mesh.corner_verts) {
                let vertex = v as usize;
                let normal = items[vertex].normal;
                *dst = if normal != [0.; 3] {
                    normal
                } else {
                    vertex_normals
                        .as_ref()
                        .map_or([0.; 3], |normals| normals[vertex])
                };
            }
        }
        out
    };

    mesh.custom_normals = Some(CustomNormals::Float(MeshDomain::Corner, out));
    Some(())
}

#[derive(Clone, Copy, Default)]
struct Aggregate {
    normal: [f32; 3],
    loops: usize,
    current: f32,
}

fn aggregate(
    item: &mut Aggregate,
    face_normal: [f32; 3],
    value: f32,
    thresh: f32,
    weight_factor: f32,
    cached: &mut [f32; CACHED_POWERS],
) {
    if item.current == 0. {
        item.current = value;
    }
    if (item.current - value).abs() > thresh {
        item.loops += 1;
        item.current = value;
    }
    let loops = item.loops;
    let inverse = if loops < CACHED_POWERS {
        if cached[loops] == 0. {
            cached[loops] = 1. / weight_factor.powi(loops as i32);
        }
        cached[loops]
    } else {
        1. / weight_factor.powi(loops as i32)
    };
    let amount = value * inverse;
    for (sum, value) in item.normal.iter_mut().zip(face_normal) {
        *sum += value * amount;
    }
}

#[derive(Clone, Copy)]
enum EdgeInfo {
    Uninitialized,
    One(usize, bool),
    Two(usize, usize),
    Sharp,
}

fn add_corner_to_edge(info: &mut EdgeInfo, corner: usize, towards: bool, sharp: bool) {
    match *info {
        EdgeInfo::Uninitialized => {
            *info = if sharp {
                EdgeInfo::Sharp
            } else {
                EdgeInfo::One(corner, towards)
            };
        }
        EdgeInfo::One(first, first_towards) => {
            *info = if first_towards == towards {
                EdgeInfo::Sharp
            } else {
                EdgeInfo::Two(first, corner)
            };
        }
        _ => *info = EdgeInfo::Sharp,
    }
}

fn local_edge(key: usize, map: &mut HashMap<usize, usize>, infos: &mut Vec<EdgeInfo>) -> usize {
    if let Some(&edge) = map.get(&key) {
        return edge;
    }
    let edge = infos.len();
    infos.push(EdgeInfo::Uninitialized);
    map.insert(key, edge);
    edge
}

fn build_fans(
    mesh: &Mesh,
    face_of_corner: &[usize],
    face_normals: &[[f32; 3]],
) -> Option<(Vec<usize>, Vec<[f32; 3]>, usize)> {
    let corners = mesh.corner_verts.len();
    let verts = mesh.positions.len();
    let mut counts = vec![0usize; verts];
    for &vertex in &mesh.corner_verts {
        counts[vertex as usize] += 1;
    }
    let mut offsets = vec![0usize; verts + 1];
    for vertex in 0..verts {
        offsets[vertex + 1] = offsets[vertex].checked_add(counts[vertex])?;
    }
    let mut fill = offsets.clone();
    let mut incident = vec![0usize; corners];
    for (corner, &vertex) in mesh.corner_verts.iter().enumerate() {
        let vertex = vertex as usize;
        incident[fill[vertex]] = corner;
        fill[vertex] += 1;
    }

    let mut space_of_corner = vec![usize::MAX; corners];
    let mut fan_normals = vec![[0.; 3]; corners];
    let mut space_count = 0usize;
    let mut edge_map: HashMap<usize, usize> = HashMap::new();
    let mut edge_infos: Vec<EdgeInfo> = Vec::new();
    let mut local_prev: Vec<usize> = Vec::new();
    let mut local_next: Vec<usize> = Vec::new();
    let mut visited: Vec<bool> = Vec::new();
    let mut stack: Vec<usize> = Vec::new();
    let mut group: Vec<usize> = Vec::new();

    for vertex in 0..verts {
        let start = offsets[vertex];
        let count = counts[vertex];
        if count == 0 {
            continue;
        }
        let incident_slice = &incident[start..offsets[vertex + 1]];
        edge_map.clear();
        edge_infos.clear();
        local_prev.clear();
        local_next.clear();
        local_prev.resize(count, 0);
        local_next.resize(count, 0);

        for local in 0..count {
            let corner = incident_slice[local];
            let (prev_corner, next_corner) = neighbors(corner, face_of_corner, &mesh.face_offsets);
            let prev_vertex = mesh.corner_verts[prev_corner] as usize;
            let next_vertex = mesh.corner_verts[next_corner] as usize;
            local_prev[local] = local_edge(prev_vertex, &mut edge_map, &mut edge_infos);
            local_next[local] = local_edge(next_vertex, &mut edge_map, &mut edge_infos);
        }

        for local in 0..count {
            let corner = incident_slice[local];
            let face = face_of_corner[corner];
            if mesh.sharp_face.get(face) == Some(&true) {
                edge_infos[local_prev[local]] = EdgeInfo::Sharp;
                edge_infos[local_next[local]] = EdgeInfo::Sharp;
                continue;
            }
            let (prev_corner, _) = neighbors(corner, face_of_corner, &mesh.face_offsets);
            let prev_edge = mesh.corner_edges[prev_corner] as usize;
            let next_edge = mesh.corner_edges[corner] as usize;
            let prev_sharp = mesh.sharp_edge.get(prev_edge) == Some(&true);
            let next_sharp = mesh.sharp_edge.get(next_edge) == Some(&true);
            add_corner_to_edge(&mut edge_infos[local_prev[local]], local, true, prev_sharp);
            add_corner_to_edge(&mut edge_infos[local_next[local]], local, false, next_sharp);
        }

        visited.clear();
        visited.resize(count, false);
        for seed in 0..count {
            if visited[seed] {
                continue;
            }
            group.clear();
            stack.clear();
            visited[seed] = true;
            stack.push(seed);
            while let Some(local) = stack.pop() {
                group.push(local);
                for edge in [local_prev[local], local_next[local]] {
                    if let EdgeInfo::Two(a, b) = edge_infos[edge] {
                        let other = if a == local {
                            Some(b)
                        } else if b == local {
                            Some(a)
                        } else {
                            None
                        };
                        if let Some(other) = other
                            && !visited[other]
                        {
                            visited[other] = true;
                            stack.push(other);
                        }
                    }
                }
            }

            let space = space_count;
            space_count += 1;
            let point = mesh.positions[vertex];
            let mut normal = [0.; 3];
            if group.len() == 1 {
                let corner = incident_slice[group[0]];
                normal = face_normals[face_of_corner[corner]];
            } else {
                for &local in &group {
                    let corner = incident_slice[local];
                    let face = face_of_corner[corner];
                    let (prev_corner, next_corner) =
                        neighbors(corner, face_of_corner, &mesh.face_offsets);
                    let prev_direction = normalize(sub(
                        mesh.positions[mesh.corner_verts[prev_corner] as usize],
                        point,
                    ));
                    let next_direction = normalize(sub(
                        mesh.positions[mesh.corner_verts[next_corner] as usize],
                        point,
                    ));
                    let angle = safe_acos_approx(dot(prev_direction, next_direction));
                    let face_normal = face_normals[face];
                    for k in 0..3 {
                        normal[k] += face_normal[k] * angle;
                    }
                }
                normal = normalize(normal);
            }
            for &local in &group {
                let corner = incident_slice[local];
                space_of_corner[corner] = space;
                fan_normals[corner] = normal;
            }
        }
    }
    Some((space_of_corner, fan_normals, space_count))
}

fn neighbors(corner: usize, face_of_corner: &[usize], face_offsets: &[i32]) -> (usize, usize) {
    let face = face_of_corner[corner];
    let start = face_offsets[face] as usize;
    let end = face_offsets[face + 1] as usize;
    (
        if corner == start { end - 1 } else { corner - 1 },
        if corner + 1 == end { start } else { corner + 1 },
    )
}

fn compute_vertex_normals(
    positions: &[[f32; 3]],
    corner_verts: &[i32],
    face_offsets: &[i32],
    face_normals: &[[f32; 3]],
) -> Vec<[f32; 3]> {
    let mut sums = vec![[0.; 3]; positions.len()];
    let mut used = vec![false; positions.len()];
    for (face, pair) in face_offsets.windows(2).enumerate() {
        let start = pair[0] as usize;
        let end = pair[1] as usize;
        let normal = face_normals[face];
        for corner in start..end {
            let vertex = corner_verts[corner] as usize;
            let previous = if corner == start { end - 1 } else { corner - 1 };
            let next = if corner + 1 == end { start } else { corner + 1 };
            let point = positions[vertex];
            let direction_previous =
                normalize(sub(positions[corner_verts[previous] as usize], point));
            let direction_next = normalize(sub(positions[corner_verts[next] as usize], point));
            let angle = safe_acos_approx(dot(direction_previous, direction_next));
            used[vertex] = true;
            for k in 0..3 {
                sums[vertex][k] += normal[k] * angle;
            }
        }
    }
    sums.into_iter()
        .zip(used)
        .enumerate()
        .map(|(index, (sum, used))| {
            let normal = if used {
                normalize(sum)
            } else {
                normalize(positions[index])
            };
            if dot(normal, normal) > 0. {
                normal
            } else {
                [0., 0., 1.]
            }
        })
        .collect()
}

/// Angle-weighted vertex normals of the polygon mesh, as Mesh::vert_normals.
/// With custom normals on the corners those are the corner normals mixed
/// back to the vertices: short pairs through their fans, floats as they
/// are. Float layers on other domains are declined.
pub(super) fn vertex_normals(mesh: &Mesh) -> Option<Vec<[f32; 3]>> {
    let mut face_normals = Vec::with_capacity(mesh.face_count());
    for w in mesh.face_offsets.windows(2) {
        let verts = mesh.corner_verts.get(w[0] as usize..w[1] as usize)?;
        if verts.len() < 3
            || verts
                .iter()
                .any(|&v| v < 0 || v as usize >= mesh.positions.len())
        {
            return None;
        }
        face_normals.push(face_normal(&mesh.positions, verts));
    }
    let corner_normals = match &mesh.custom_normals {
        None | Some(CustomNormals::Encoded(MeshDomain::Point | MeshDomain::Face, _)) => None,
        Some(CustomNormals::Encoded(MeshDomain::Corner, pairs))
            if pairs.len() == mesh.corner_verts.len() =>
        {
            Some(super::super::geometry::fan_normals(mesh, &face_normals, Some(pairs)).ok()?)
        }
        Some(CustomNormals::Float(MeshDomain::Corner, values))
            if values.len() == mesh.corner_verts.len() =>
        {
            Some(values.clone())
        }
        Some(_) => return None,
    };
    // Unlike the helper above, Mesh::vert_normals keeps a zero sum as zero.
    let mut sums = vec![[0f32; 3]; mesh.positions.len()];
    let mut used = vec![false; mesh.positions.len()];
    for (w, &normal) in mesh.face_offsets.windows(2).zip(&face_normals) {
        let (start, end) = (w[0] as usize, w[1] as usize);
        for corner in start..end {
            let vertex = mesh.corner_verts[corner] as usize;
            let previous = if corner == start { end - 1 } else { corner - 1 };
            let next = if corner + 1 == end { start } else { corner + 1 };
            let point = mesh.positions[vertex];
            let a = normalize(sub(
                mesh.positions[mesh.corner_verts[previous] as usize],
                point,
            ));
            let b = normalize(sub(mesh.positions[mesh.corner_verts[next] as usize], point));
            used[vertex] = true;
            let normal = corner_normals.as_ref().map_or(normal, |n| n[corner]);
            sums[vertex] = add(sums[vertex], scale(normal, safe_acos_approx(dot(a, b))));
        }
    }
    Some(
        sums.into_iter()
            .zip(used)
            .zip(&mesh.positions)
            .map(|((sum, used), &position)| normalize(if used { sum } else { position }))
            .collect(),
    )
}

fn face_normal(positions: &[[f32; 3]], verts: &[i32]) -> [f32; 3] {
    let point = |index: usize| positions[verts[index] as usize];
    let raw = match verts.len() {
        3 => cross(sub(point(0), point(1)), sub(point(1), point(2))),
        4 => cross(sub(point(0), point(2)), sub(point(1), point(3))),
        _ => newell(positions, verts),
    };
    let normal = normalize(raw);
    if normal == [0.; 3] {
        [0., 0., 1.]
    } else {
        normal
    }
}

fn face_area(positions: &[[f32; 3]], verts: &[i32]) -> f32 {
    if verts.len() == 3 {
        let point = |index: usize| positions[verts[index] as usize];
        let normal = cross(sub(point(0), point(1)), sub(point(1), point(2)));
        length(normal) * 0.5
    } else {
        length(newell(positions, verts)) * 0.5
    }
}

fn newell(positions: &[[f32; 3]], verts: &[i32]) -> [f32; 3] {
    let mut normal = [0.; 3];
    let mut previous = positions[*verts.last().unwrap() as usize];
    for &vertex in verts {
        let current = positions[vertex as usize];
        normal[0] += (previous[1] - current[1]) * (previous[2] + current[2]);
        normal[1] += (previous[2] - current[2]) * (previous[0] + current[0]);
        normal[2] += (previous[0] - current[0]) * (previous[1] + current[1]);
        previous = current;
    }
    normal
}

fn safe_asinf(value: f32) -> f32 {
    value.clamp(-1., 1.).asin()
}

fn safe_acos_approx(value: f32) -> f32 {
    let f = value.abs();
    let m = if f < 1. { 1. - (1. - f) } else { 1. };
    let angle = (1. - m).sqrt()
        * (std::f32::consts::FRAC_PI_2
            + m * (-0.213_300_99 + m * (0.077_980_48 + m * -0.021_640_95)));
    if value < 0. {
        std::f32::consts::PI - angle
    } else {
        angle
    }
}

fn angle_normalized(a: [f32; 3], b: [f32; 3]) -> f32 {
    if dot(a, b) >= 0. {
        2. * safe_asinf(length(sub(a, b)) * 0.5)
    } else {
        std::f32::consts::PI - 2. * safe_asinf(length(add(a, b)) * 0.5)
    }
}

fn normalize(vector: [f32; 3]) -> [f32; 3] {
    let squared = dot(vector, vector);
    if squared > 0. && squared.is_finite() {
        scale(vector, 1. / squared.sqrt())
    } else {
        [0.; 3]
    }
}

fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(vector: [f32; 3], factor: f32) -> [f32; 3] {
    [vector[0] * factor, vector[1] * factor, vector[2] * factor]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn length(vector: [f32; 3]) -> f32 {
    dot(vector, vector).sqrt()
}
