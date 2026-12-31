//! Bounded native Edge Split and Simple Deform modifiers.
//!
//! Both handlers translate the saved modifier options into the authored cage
//! representation without depending on GPU state or modifying the source file.
//! Unsupported options return `None` so the caller can fall back to the stack
//! instead of applying a partial or silently different modifier.

use std::collections::VecDeque;

use ba_data_abi::blend::{
    Blend, Value,
    mesh::{ColorAttribute, CustomNormals, Float2Attribute, Mesh, MeshDomain},
};

const PI: f32 = std::f32::consts::PI;
const EDGE_SPLIT_FROM_ANGLE: i64 = 1 << 1;
const EDGE_SPLIT_FROM_FLAG: i64 = 1 << 2;
const BEND_EPS: f32 = 0.000001;

const TWIST: i64 = 1;
const BEND: i64 = 2;
const TAPER: i64 = 3;
const STRETCH: i64 = 4;

const WAVE_INVERT: i64 = 1;
const WAVE_X: i64 = 1 << 1;
const WAVE_Y: i64 = 1 << 2;
const WAVE_XY: i64 = WAVE_X | WAVE_Y;
const WAVE_CYCL: i64 = 1 << 3;
const WAVE_NORM: i64 = 1 << 4;
const WAVE_NORM_X: i64 = 1 << 5;
const WAVE_NORM_Y: i64 = 1 << 6;
const WAVE_NORM_Z: i64 = 1 << 7;

/// Evaluate a Wave modifier as a pure vertex-position deformation.
pub(super) fn apply_wave(
    file: &Blend<'_>,
    modifier: u64,
    mesh: &Mesh,
    owner_old: u64,
    nodes: &super::nodes_mesh::NodesContext,
) -> Option<Mesh> {
    let raw = file.get(modifier)?;
    let wave = super::super::modifiers::decode_wave(raw)?;
    if mesh
        .positions
        .iter()
        .any(|position| position.iter().any(|value| !value.is_finite()))
    {
        return None;
    }
    if mesh.positions.is_empty() {
        return Some(mesh.clone());
    }
    let ctime = super::nodes_mesh::saved_frame(file).ok()?;
    let minfac = 1.0 / (wave.width * wave.narrow * wave.width * wave.narrow).exp();
    let mut lifefac = wave.height;
    let axis = wave.flag & (WAVE_X | WAVE_Y);
    let falloff = wave.falloff;
    let invert = wave.flag & WAVE_INVERT != 0;
    let mut startx = wave.startx;
    let mut starty = wave.starty;
    if wave.objectcenter != 0 {
        let world = |old| {
            nodes
                .worlds
                .get(&old)
                .copied()
                .or_else(|| file.object_world(old).map(|m| glam::Mat4::from_cols_array_2d(&m)))
        };
        let owner = world(owner_old)?;
        let center = world(wave.objectcenter)?;
        let local = owner.inverse() * center;
        startx = local.w_axis.x;
        starty = local.w_axis.y;
    }
    let group = if wave.defgrp_name.is_empty() {
        None
    } else {
        mesh.vertex_groups
            .iter()
            .position(|name| *name == wave.defgrp_name)
            .and_then(|index| u32::try_from(index).ok())
    };
    let use_dvert = group.is_some() && !mesh.weights.is_empty();
    let damp = if wave.damp == 0.0 { 10.0 } else { wave.damp };
    if wave.lifetime != 0.0 {
        let x = ctime - wave.timeoffs;
        if x > wave.lifetime {
            let life = x - wave.lifetime;
            lifefac = if life > damp {
                0.0
            } else {
                wave.height * (1.0 - (life / damp).sqrt())
            };
        }
    }
    let normals = if wave.flag & WAVE_NORM != 0 {
        Some(vertex_normals(
            &mesh.positions,
            &mesh.corner_verts,
            &mesh.face_offsets,
        )?)
    } else {
        None
    };
    let mut out = mesh.clone();
    out.custom_normals = None;
    if lifefac != 0.0 {
        let falloff_inv = if falloff != 0.0 { 1.0 / falloff } else { 1.0 };
        for (index, position) in out.positions.iter_mut().enumerate() {
            let x = position[0] - startx;
            let y = position[1] - starty;
            let mut weight = 1.0f32;
            if use_dvert && let Some(group) = group {
                let raw_weight = mesh
                    .weights
                    .get(index)
                    .and_then(|list| list.iter().find(|&&(g, _)| g == group).map(|&(_, w)| w))
                    .unwrap_or(0.0);
                weight = if invert { 1.0 - raw_weight } else { raw_weight };
                if weight == 0.0 {
                    continue;
                }
            }
            let mut amplit = match axis {
                WAVE_XY => (x * x + y * y).sqrt(),
                WAVE_X => x,
                WAVE_Y => y,
                _ => 0.0,
            };
            amplit -= (ctime - wave.timeoffs) * wave.speed;
            if wave.flag & WAVE_CYCL != 0 {
                amplit = (amplit - wave.width) % (2.0 * wave.width) + wave.width;
            }
            let mut falloff_fac = 1.0f32;
            if falloff != 0.0 {
                let dist = match axis {
                    WAVE_XY => (x * x + y * y).sqrt(),
                    WAVE_X => x.abs(),
                    WAVE_Y => y.abs(),
                    _ => 0.0,
                };
                falloff_fac = (1.0 - dist * falloff_inv).clamp(0.0, 1.0);
            }
            if falloff_fac != 0.0 && amplit > -wave.width && amplit < wave.width {
                let scaled = amplit * wave.narrow;
                let mut value = 1.0 / (scaled * scaled).exp() - minfac;
                value *= weight * falloff_fac;
                let delta = lifefac * value;
                if let Some(normals) = normals.as_ref() {
                    let normal = normals.get(index)?;
                    if wave.flag & WAVE_NORM_X != 0 {
                        position[0] += delta * normal[0];
                    }
                    if wave.flag & WAVE_NORM_Y != 0 {
                        position[1] += delta * normal[1];
                    }
                    if wave.flag & WAVE_NORM_Z != 0 {
                        position[2] += delta * normal[2];
                    }
                } else {
                    position[2] += delta;
                }
            }
        }
    }
    if out
        .positions
        .iter()
        .any(|position| position.iter().any(|value| !value.is_finite()))
    {
        return None;
    }
    out.normals = vertex_normals(&out.positions, &out.corner_verts, &out.face_offsets)?;
    Some(out)
}

/// Apply a supported first modifier to an authored mesh.
///
/// Supported modifiers are Edge Split (angle and/or sharp edges) and Simple
/// Deform (twist, bend, taper, stretch) with no origin object or vertex group.
pub(super) fn apply(file: &Blend<'_>, modifier: u64, mesh: &Mesh) -> Option<Mesh> {
    let value = file.get(modifier)?;
    match value.ty() {
        "EdgeSplitModifierData" => {
            let settings = decode_edge_split(value)?;
            split_edges(&settings, mesh)
        }
        "SimpleDeformModifierData" => {
            let settings = decode_simple_deform(value)?;
            deform(mesh, &settings)
        }
        _ => None,
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct EdgeSplit {
    pub(super) from_angle: bool,
    pub(super) from_flag: bool,
    pub(super) split_angle: f32,
}

fn decode_edge_split(v: Value<'_>) -> Option<EdgeSplit> {
    if v.ty() != "EdgeSplitModifierData" {
        return None;
    }
    let flags = v.int("flags");
    if flags & !(EDGE_SPLIT_FROM_ANGLE | EDGE_SPLIT_FROM_FLAG) != 0 {
        return None;
    }
    let split_angle = v.float("split_angle");
    if !split_angle.is_finite() {
        return None;
    }
    Some(EdgeSplit {
        from_angle: flags & EDGE_SPLIT_FROM_ANGLE != 0,
        from_flag: flags & EDGE_SPLIT_FROM_FLAG != 0,
        split_angle,
    })
}

#[derive(Clone, Copy, Debug)]
struct SimpleDeform {
    mode: i64,
    deform_axis: usize,
    lock_axis: i64,
    factor: f32,
    limits: [f32; 2],
}

fn decode_simple_deform(v: Value<'_>) -> Option<SimpleDeform> {
    if v.ty() != "SimpleDeformModifierData" {
        return None;
    }
    if v.ptr("origin") != 0 || !v.string("vgroup_name").is_empty() || v.int("flag") != 0 {
        return None;
    }
    let mode = v.int("mode");
    if !(TWIST..=STRETCH).contains(&mode) {
        return None;
    }
    let factor = v.float("factor");
    let limits: [f32; 2] = v.floats::<2>("limit");
    if !factor.is_finite() || !limits.iter().all(|x| x.is_finite()) {
        return None;
    }
    let axis = v.int("axis");
    if !(0..=7).contains(&axis) {
        return None;
    }
    Some(SimpleDeform {
        mode,
        deform_axis: v.int("deform_axis").clamp(0, 2) as usize,
        lock_axis: axis,
        factor,
        limits,
    })
}

fn fan_root(parent: &mut [usize], mut index: usize) -> usize {
    while parent[index] != index {
        parent[index] = parent[parent[index]];
        index = parent[index];
    }
    index
}

pub(super) fn split_edges(settings: &EdgeSplit, mesh: &Mesh) -> Option<Mesh> {
    if !settings.from_angle && !settings.from_flag {
        return Some(mesh.clone());
    }
    if !settings.split_angle.is_finite() {
        return None;
    }
    let vertex_count = mesh.positions.len();
    let corner_count = mesh.corner_verts.len();
    let edge_count = mesh.edges.len();
    if corner_count != 0 && mesh.corner_edges.len() != corner_count {
        return None;
    }
    let face_offsets = &mesh.face_offsets;
    if face_offsets.is_empty() {
        if corner_count != 0 {
            return None;
        }
    } else if face_offsets[0] != 0 || face_offsets.last().copied()? as usize != corner_count {
        return None;
    }
    for pair in face_offsets.windows(2) {
        if pair[1] < pair[0] || pair[1] - pair[0] < 3 {
            return None;
        }
    }
    let face_count = mesh.face_count();
    let mut next_corner = vec![0usize; corner_count];
    let mut face_of_corner = vec![0usize; corner_count];
    for face in 0..face_count {
        let start = *face_offsets.get(face)? as usize;
        let end = *face_offsets.get(face + 1)? as usize;
        for corner in start..end {
            next_corner[corner] = if corner + 1 == end { start } else { corner + 1 };
            face_of_corner[corner] = face;
        }
    }
    for corner in 0..corner_count {
        let vertex = *mesh.corner_verts.get(corner)?;
        let edge = *mesh.corner_edges.get(corner)?;
        if vertex < 0 || vertex as usize >= vertex_count || edge < 0 || edge as usize >= edge_count
        {
            return None;
        }
    }
    for edge in &mesh.edges {
        if edge[0] < 0
            || edge[1] < 0
            || edge[0] as usize >= vertex_count
            || edge[1] as usize >= vertex_count
        {
            return None;
        }
    }
    if mesh.sharp_edge.len() > edge_count || mesh.sharp_face.len() > face_count {
        return None;
    }

    let mut edge_loops = vec![Vec::new(); edge_count];
    for corner in 0..corner_count {
        edge_loops[mesh.corner_edges[corner] as usize].push(corner);
    }

    let do_split_angle = settings.from_angle && settings.split_angle < PI;
    let do_split_all = do_split_angle && settings.split_angle < f32::EPSILON;
    let threshold = (settings.split_angle + 0.000000175_f32).cos();
    let face_normals = if do_split_angle && !do_split_all {
        let mut normals = Vec::with_capacity(face_count);
        for face in 0..face_count {
            let start = *face_offsets.get(face)? as usize;
            let end = *face_offsets.get(face + 1)? as usize;
            let mut verts = Vec::with_capacity(end - start);
            verts.extend(mesh.corner_verts[start..end].iter().map(|&v| v as usize));
            normals.push(blender_face_normal(&mesh.positions, &verts)?);
        }
        Some(normals)
    } else {
        None
    };

    let mut tagged = vec![false; edge_count];
    let mut vertex_touched = vec![false; vertex_count];
    for edge in 0..edge_count {
        let loops = &edge_loops[edge];
        if loops.is_empty() {
            continue;
        }
        let angle = if do_split_angle && loops.len() >= 2 {
            if loops.len() >= 3 || do_split_all {
                true
            } else {
                let normals = face_normals.as_ref()?;
                let a = *normals.get(face_of_corner[loops[0]])?;
                let b = *normals.get(face_of_corner[loops[1]])?;
                dot(a, b) < threshold
            }
        } else {
            false
        };
        let flag = settings.from_flag && mesh.sharp_edge.get(edge) == Some(&true);
        if angle || flag {
            tagged[edge] = true;
            for &corner in loops {
                vertex_touched[mesh.corner_verts[corner] as usize] = true;
                vertex_touched[mesh.corner_verts[next_corner[corner]] as usize] = true;
            }
        }
    }
    if !tagged.iter().any(|&value| value) {
        return Some(mesh.clone());
    }

    // BM_mesh_edgesplit with tag_only, literally. Tagged edges are visited
    // in mesh order, v1 before v2. A visit first moves all but one loop of
    // every tagged edge at the vertex onto new edges. It then walks the
    // vertex's disk cycle: the fan found from the first remaining edge
    // leaves on a new vertex, and the last fan keeps the original. Loops
    // that still share both end points afterwards are spliced back.
    let mut prev_corner = vec![0usize; corner_count];
    for (corner, &next) in next_corner.iter().enumerate() {
        prev_corner[next] = corner;
    }
    let mut edge_start = vec![0usize; vertex_count + 1];
    let mut corner_start = vec![0usize; vertex_count + 1];
    for edge in &mesh.edges {
        edge_start[edge[0] as usize + 1] += 1;
        if edge[0] != edge[1] {
            edge_start[edge[1] as usize + 1] += 1;
        }
    }
    for &vertex in &mesh.corner_verts {
        corner_start[vertex as usize + 1] += 1;
    }
    for vertex in 0..vertex_count {
        edge_start[vertex + 1] += edge_start[vertex];
        corner_start[vertex + 1] += corner_start[vertex];
    }
    // A disk cycle lists the original edges in mesh order, then the new
    // edges in creation order.
    let mut incident = vec![0usize; edge_start[vertex_count]];
    let mut around = vec![0usize; corner_count];
    let mut fill = edge_start.clone();
    for (index, edge) in mesh.edges.iter().enumerate() {
        for (side, &vertex) in edge.iter().enumerate() {
            if side == 0 || edge[0] != edge[1] {
                incident[fill[vertex as usize]] = index;
                fill[vertex as usize] += 1;
            }
        }
    }
    let mut fill = corner_start.clone();
    for (corner, &vertex) in mesh.corner_verts.iter().enumerate() {
        around[fill[vertex as usize]] = corner;
        fill[vertex as usize] += 1;
    }
    // The radial cycle of an edge, ending at its first loop pointer. A
    // holder below edge_count is an original edge, otherwise a new one.
    let mut radial: Vec<VecDeque<usize>> = edge_loops.into_iter().map(VecDeque::from).collect();
    let mut holder: Vec<usize> = mesh.corner_edges.iter().map(|&e| e as usize).collect();
    let mut created: Vec<(usize, VecDeque<usize>, usize)> = Vec::new();
    // Blender's edge pool hands out the slot it freed last.
    let mut slots: Vec<Option<usize>> = Vec::new();
    let mut free: Vec<usize> = Vec::new();
    let mut wire_ends = mesh.edges.clone();
    let mut new_corner_verts = mesh.corner_verts.clone();
    let mut vertices_orig: Vec<usize> = (0..vertex_count).collect();
    let mut groups: Vec<(usize, usize, usize)> = Vec::new();
    let mut seen = std::collections::HashMap::new();
    // New edges that came to carry more than one loop, filed under both
    // end points of their source edge.
    let mut shared: Vec<Vec<usize>> = vec![Vec::new(); vertex_count];
    let mut buckets: Vec<Vec<usize>> = Vec::new();
    let mut pairs = std::collections::HashMap::new();
    // The end points of an edge, starting with its copy of `vertex`.
    let ends = |loops: &VecDeque<usize>, vertex: usize, verts: &[i32]| {
        let &corner = loops.front()?;
        let next = next_corner[corner];
        Some(if mesh.corner_verts[corner] as usize == vertex {
            [verts[corner], verts[next]]
        } else {
            [verts[next], verts[corner]]
        })
    };
    for (index, edge) in mesh.edges.iter().enumerate() {
        if !tagged[index] {
            continue;
        }
        for vertex in edge.map(|v| v as usize) {
            if !std::mem::take(&mut vertex_touched[vertex]) {
                continue;
            }
            let edges_here = &incident[edge_start[vertex]..edge_start[vertex + 1]];
            let corners_here = &around[corner_start[vertex]..corner_start[vertex + 1]];
            // A new edge copies the tag of its source and sits later in
            // the disk cycle. It needs separating again when an earlier
            // visit spliced several loops onto it.
            let mut candidates: Vec<usize> =
                edges_here.iter().copied().filter(|&e| tagged[e]).collect();
            let mut again = std::mem::take(&mut shared[vertex]);
            again.retain(|&id| created[id].1.len() >= 2);
            again.sort_unstable();
            again.dedup();
            candidates.extend(again.into_iter().map(|id| edge_count + id));
            let mut lists: Vec<Vec<usize>> = Vec::new();
            for other in candidates {
                let source = if other < edge_count {
                    other
                } else {
                    created[other - edge_count].0
                };
                let mut list = vec![other];
                loop {
                    let ring = if other < edge_count {
                        &mut radial[other]
                    } else {
                        &mut created[other - edge_count].1
                    };
                    if ring.len() < 2 {
                        break;
                    }
                    let moved = ring.pop_back()?;
                    ring.rotate_left(1);
                    let id = created.len();
                    holder[moved] = edge_count + id;
                    let slot = free.pop().unwrap_or_else(|| {
                        slots.push(None);
                        slots.len() - 1
                    });
                    slots[slot] = Some(id);
                    created.push((source, VecDeque::from([moved]), slot));
                    list.push(edge_count + id);
                }
                if list.len() > 1 {
                    // Blender prepends each new edge behind the first.
                    list[1..].reverse();
                    lists.push(list);
                }
            }
            // Fans are the corners joined through a shared edge. Each is
            // found from its first edge in the disk cycle.
            let mut parent: Vec<usize> = (0..corners_here.len()).collect();
            // Clearing a map costs its capacity, so one large fan must not
            // tax every later vertex.
            if seen.capacity() > 4 * corners_here.len().max(16) {
                seen = std::collections::HashMap::new();
            } else {
                seen.clear();
            }
            for (i, &corner) in corners_here.iter().enumerate() {
                for edge in [holder[corner], holder[prev_corner[corner]]] {
                    if let Some(&j) = seen.get(&edge) {
                        let (a, b) = (fan_root(&mut parent, i), fan_root(&mut parent, j));
                        parent[a.max(b)] = a.min(b);
                    } else {
                        seen.insert(edge, i);
                    }
                }
            }
            groups.clear();
            let mut group_of = vec![usize::MAX; corners_here.len()];
            for (i, &corner) in corners_here.iter().enumerate() {
                let root = fan_root(&mut parent, i);
                let key = holder[corner].min(holder[prev_corner[corner]]);
                if group_of[root] == usize::MAX {
                    group_of[root] = groups.len();
                    groups.push((key, root, usize::MAX));
                } else {
                    let group = &mut groups[group_of[root]];
                    group.0 = group.0.min(key);
                }
            }
            // An edge without faces is a fan of its own.
            for &other in edges_here {
                if radial[other].is_empty() {
                    groups.push((other, usize::MAX, other));
                }
            }
            groups.sort_unstable();
            let mut copy = vec![-1; corners_here.len()];
            for &(_, root, wire) in groups.iter().take(groups.len().saturating_sub(1)) {
                let id = vertices_orig.len();
                if id >= i32::MAX as usize {
                    return None;
                }
                vertices_orig.push(vertex);
                if wire == usize::MAX {
                    copy[root] = id as i32;
                } else {
                    let end = wire_ends[wire]
                        .iter_mut()
                        .find(|v| **v as usize == vertex)?;
                    *end = id as i32;
                }
            }
            for (i, &corner) in corners_here.iter().enumerate() {
                let id = copy[fan_root(&mut parent, i)];
                if id >= 0 {
                    new_corner_verts[corner] = id;
                }
            }
            // Blender prepends each list, so the last edge is cleaned first.
            // Edges with the same end points join the first of them, one
            // set of end points after another in the order first met.
            for list in lists.into_iter().rev() {
                if pairs.capacity() > 4 * list.len().max(16) {
                    pairs = std::collections::HashMap::new();
                } else {
                    pairs.clear();
                }
                let mut used = 0;
                for &edge in &list {
                    let loops = if edge < edge_count {
                        &radial[edge]
                    } else {
                        &created[edge - edge_count].1
                    };
                    let key = ends(loops, vertex, &new_corner_verts)?;
                    let at = *pairs.entry(key).or_insert(used);
                    if at == used {
                        if buckets.len() == used {
                            buckets.push(Vec::new());
                        }
                        buckets[used].clear();
                        used += 1;
                    }
                    buckets[at].push(edge);
                }
                for bucket in &buckets[..used] {
                    let target = bucket[0];
                    for &edge in &bucket[1..] {
                        let source = edge - edge_count;
                        let loops = std::mem::take(&mut created[source].1);
                        slots[created[source].2] = None;
                        free.push(created[source].2);
                        for &corner in &loops {
                            holder[corner] = target;
                        }
                        if target < edge_count {
                            radial[target].extend(loops);
                        } else {
                            created[target - edge_count].1.extend(loops);
                            for end in mesh.edges[created[target - edge_count].0] {
                                shared[end as usize].push(target - edge_count);
                            }
                        }
                    }
                }
            }
        }
    }

    let total = edge_count + created.len();
    let mut new_edges: Vec<[i32; 2]> = Vec::with_capacity(total);
    let mut edge_source: Vec<usize> = Vec::with_capacity(total);
    let mut new_sharp = Vec::with_capacity(total);
    let mut edge_index = vec![0usize; created.len()];
    let original = radial
        .iter()
        .enumerate()
        .map(|(source, loops)| (source, loops, None));
    let split = slots
        .iter()
        .flatten()
        .map(|&id| (created[id].0, &created[id].1, Some(id)));
    for (source, loops, id) in original.chain(split) {
        let stored = mesh.edges[source][0] as usize;
        let points = match ends(loops, stored, &new_corner_verts) {
            Some(points) if points[0] != points[1] => points,
            None if id.is_none() => wire_ends[source],
            _ => return None,
        };
        if let Some(id) = id {
            edge_index[id] = new_edges.len();
        }
        new_edges.push(points);
        edge_source.push(source);
        new_sharp.push(mesh.sharp_edge.get(source).copied().unwrap_or(false));
    }
    let new_corner_edges: Vec<i32> = holder
        .iter()
        .map(|&edge| {
            if edge < edge_count {
                edge as i32
            } else {
                edge_index[edge - edge_count] as i32
            }
        })
        .collect();
    let positions: Vec<_> = vertices_orig
        .iter()
        .map(|&vertex| mesh.positions[vertex])
        .collect();
    let old = [vertex_count, edge_count, face_count, corner_count];
    let uv_maps = remap_float2_layers(&mesh.uv_maps, old, &vertices_orig, &edge_source)?;
    let float2_attributes =
        remap_float2_layers(&mesh.float2_attributes, old, &vertices_orig, &edge_source)?;
    let colors = remap_colors(&mesh.colors, old, &vertices_orig, &edge_source)?;
    let weights = if mesh.weights.is_empty() {
        Vec::new()
    } else {
        if mesh.weights.len() != vertex_count {
            return None;
        }
        vertices_orig
            .iter()
            .map(|&vertex| mesh.weights[vertex].clone())
            .collect()
    };
    let custom_normals = match &mesh.custom_normals {
        Some(custom) => Some(remap_custom_normals(
            custom,
            old,
            &vertices_orig,
            &edge_source,
        )?),
        None => None,
    };
    let normals = match &custom_normals {
        Some(CustomNormals::Float(MeshDomain::Point, values)) => values.clone(),
        _ => vertex_normals(&positions, &new_corner_verts, &mesh.face_offsets)?,
    };

    Some(Mesh {
        old: mesh.old,
        name: mesh.name.clone(),
        positions,
        edges: new_edges,
        corner_verts: new_corner_verts,
        corner_edges: new_corner_edges,
        face_offsets: mesh.face_offsets.clone(),
        uvs: mesh.uvs.clone(),
        uv_maps,
        float2_attributes,
        material_indices: mesh.material_indices.clone(),
        sharp_face: mesh.sharp_face.clone(),
        sharp_edge: new_sharp,
        vertex_groups: mesh.vertex_groups.clone(),
        weights,
        custom_normals,
        normals,
        colors,
    })
}

type DomainCounts = [usize; 4];

fn remap_values<T: Clone>(
    values: &[T],
    domain: MeshDomain,
    old: DomainCounts,
    vertices_orig: &[usize],
    edge_source: &[usize],
) -> Option<Vec<T>> {
    let [points, edges, faces, corners] = old;
    match domain {
        MeshDomain::Point => {
            if values.len() != points {
                return None;
            }
            Some(
                vertices_orig
                    .iter()
                    .map(|&vertex| values[vertex].clone())
                    .collect(),
            )
        }
        MeshDomain::Edge => {
            if values.len() != edges {
                return None;
            }
            Some(
                edge_source
                    .iter()
                    .map(|&edge| values[edge].clone())
                    .collect(),
            )
        }
        MeshDomain::Face => {
            if values.len() != faces {
                return None;
            }
            Some(values.to_vec())
        }
        MeshDomain::Corner => {
            if values.len() != corners {
                return None;
            }
            Some(values.to_vec())
        }
        MeshDomain::Other => None,
    }
}

fn remap_float2_layers(
    layers: &[Float2Attribute],
    old: DomainCounts,
    vertices_orig: &[usize],
    edge_source: &[usize],
) -> Option<Vec<Float2Attribute>> {
    let mut out = Vec::with_capacity(layers.len());
    for layer in layers {
        let values = remap_values(
            layer.values.as_ref(),
            layer.domain,
            old,
            vertices_orig,
            edge_source,
        )?;
        out.push(Float2Attribute {
            name: layer.name.clone(),
            domain: layer.domain,
            values: std::sync::Arc::from(values),
        });
    }
    Some(out)
}

fn remap_colors(
    layers: &[ColorAttribute],
    old: DomainCounts,
    vertices_orig: &[usize],
    edge_source: &[usize],
) -> Option<Vec<ColorAttribute>> {
    let mut out = Vec::with_capacity(layers.len());
    for layer in layers {
        let values = remap_values(&layer.values, layer.domain, old, vertices_orig, edge_source)?;
        out.push(ColorAttribute {
            name: layer.name.clone(),
            domain: layer.domain,
            values,
        });
    }
    Some(out)
}

fn remap_custom_normals(
    custom: &CustomNormals,
    old: DomainCounts,
    vertices_orig: &[usize],
    edge_source: &[usize],
) -> Option<CustomNormals> {
    match custom {
        CustomNormals::Float(domain, values) => Some(CustomNormals::Float(
            *domain,
            remap_values(values, *domain, old, vertices_orig, edge_source)?,
        )),
        CustomNormals::Encoded(domain, values) => Some(CustomNormals::Encoded(
            *domain,
            remap_values(values, *domain, old, vertices_orig, edge_source)?,
        )),
    }
}

fn deform(mesh: &Mesh, settings: &SimpleDeform) -> Option<Mesh> {
    if mesh.positions.is_empty() {
        return Some(mesh.clone());
    }
    if mesh
        .positions
        .iter()
        .any(|position| position.iter().any(|value| !value.is_finite()))
    {
        return None;
    }
    let mode = settings.mode;
    let deform_axis = settings.deform_axis;
    if deform_axis > 2 {
        return None;
    }
    let mut lock_axis = if mode == BEND { 0 } else { settings.lock_axis };
    if mode != BEND {
        lock_axis &= !(1i64 << deform_axis);
    }
    let limit_axis = if mode == BEND {
        match deform_axis {
            0 | 1 => 2,
            _ => 0,
        }
    } else {
        deform_axis
    };
    let mut lower = f32::MAX;
    let mut upper = -f32::MAX;
    for position in &mesh.positions {
        let value = position[limit_axis];
        lower = lower.min(value);
        upper = upper.max(value);
    }
    let mut limit0 = settings.limits[0].clamp(0., 1.);
    limit0 = limit0.min(settings.limits[1]);
    let lower_limit = lower + (upper - lower) * limit0;
    let upper_limit = lower + (upper - lower) * settings.limits[1];
    let factor = settings.factor / (upper_limit - lower_limit).max(f32::EPSILON);
    if !factor.is_finite() {
        return None;
    }
    if mode == BEND && factor.abs() < BEND_EPS {
        return Some(mesh.clone());
    }
    let map = if mode == BEND {
        [0usize, 1, 2]
    } else {
        [[1usize, 2, 0], [2, 0, 1], [0, 1, 2]][deform_axis]
    };
    let limits = [lower_limit, upper_limit];
    let mut positions = Vec::with_capacity(mesh.positions.len());
    for position in &mesh.positions {
        let mut co = *position;
        let mut dcut = [0f32; 3];
        if lock_axis & 1 != 0 {
            axis_limit(0, [0., 0.], &mut co, &mut dcut);
        }
        if lock_axis & 2 != 0 {
            axis_limit(1, [0., 0.], &mut co, &mut dcut);
        }
        if lock_axis & 4 != 0 {
            axis_limit(2, [0., 0.], &mut co, &mut dcut);
        }
        axis_limit(limit_axis, limits, &mut co, &mut dcut);
        let mut mapped = [co[map[0]], co[map[1]], co[map[2]]];
        let cut = [dcut[map[0]], dcut[map[1]], dcut[map[2]]];
        match mode {
            TWIST => deform_twist(factor, &cut, &mut mapped),
            BEND => deform_bend(factor, deform_axis, &cut, &mut mapped),
            TAPER => deform_taper(factor, &cut, &mut mapped),
            STRETCH => deform_stretch(factor, &cut, &mut mapped),
            _ => return None,
        }
        let mut out = [0f32; 3];
        out[map[0]] = mapped[0];
        out[map[1]] = mapped[1];
        out[map[2]] = mapped[2];
        if out.iter().any(|value| !value.is_finite()) {
            return None;
        }
        positions.push(out);
    }
    let mut out = mesh.clone();
    out.positions = positions;
    out.custom_normals = None;
    out.normals = vertex_normals(&out.positions, &out.corner_verts, &out.face_offsets)?;
    Some(out)
}

fn axis_limit(axis: usize, limits: [f32; 2], co: &mut [f32; 3], dcut: &mut [f32; 3]) {
    let value = co[axis].max(limits[0]).min(limits[1]);
    dcut[axis] = co[axis] - value;
    co[axis] = value;
}

fn deform_taper(factor: f32, dcut: &[f32; 3], co: &mut [f32; 3]) {
    let [x, y, z] = *co;
    let scale = z * factor;
    co[0] = x + x * scale;
    co[1] = y + y * scale;
    co[2] = z;
    add3(co, dcut);
}

fn deform_stretch(factor: f32, dcut: &[f32; 3], co: &mut [f32; 3]) {
    let [x, y, z] = *co;
    let scale = z * z * factor - factor + 1.0;
    co[0] = x * scale;
    co[1] = y * scale;
    co[2] = z * (1.0 + factor);
    add3(co, dcut);
}

fn deform_twist(factor: f32, dcut: &[f32; 3], co: &mut [f32; 3]) {
    let [x, y, z] = *co;
    let theta = z * factor;
    let sint = theta.sin();
    let cost = theta.cos();
    co[0] = x * cost - y * sint;
    co[1] = x * sint + y * cost;
    co[2] = z;
    add3(co, dcut);
}

fn deform_bend(factor: f32, axis: usize, dcut: &[f32; 3], co: &mut [f32; 3]) {
    let [x, y, z] = *co;
    let theta = match axis {
        0 | 1 => z * factor,
        _ => x * factor,
    };
    let sint = theta.sin();
    let cost = theta.cos();
    match axis {
        0 => {
            co[0] = x;
            co[1] = y * cost + (1.0 - cost) / factor;
            co[2] = -(y - 1.0 / factor) * sint;
            co[0] += dcut[0];
            co[1] += sint * dcut[2];
            co[2] += cost * dcut[2];
        }
        1 => {
            co[0] = x * cost + (1.0 - cost) / factor;
            co[1] = y;
            co[2] = -(x - 1.0 / factor) * sint;
            co[0] += sint * dcut[2];
            co[1] += dcut[1];
            co[2] += cost * dcut[2];
        }
        _ => {
            co[0] = -(y - 1.0 / factor) * sint;
            co[1] = y * cost + (1.0 - cost) / factor;
            co[2] = z;
            co[0] += cost * dcut[0];
            co[1] += sint * dcut[0];
            co[2] += dcut[2];
        }
    }
}

fn add3(co: &mut [f32; 3], dcut: &[f32; 3]) {
    for (value, cut) in co.iter_mut().zip(dcut) {
        *value += *cut;
    }
}

fn blender_face_normal(positions: &[[f32; 3]], verts: &[usize]) -> Option<[f32; 3]> {
    let point = |vertex: usize| positions.get(vertex).copied();
    let normal = match verts.len() {
        3 => {
            let [v1, v2, v3] = [point(verts[0])?, point(verts[1])?, point(verts[2])?];
            let n1 = sub(v1, v2);
            let n2 = sub(v2, v3);
            cross(n1, n2)
        }
        4 => {
            let [v1, v2, v3, v4] = [
                point(verts[0])?,
                point(verts[1])?,
                point(verts[2])?,
                point(verts[3])?,
            ];
            cross(sub(v1, v3), sub(v2, v4))
        }
        _ => {
            let mut normal = [0f32; 3];
            let mut a = point(*verts.last()?)?;
            for &vertex in verts {
                let b = point(vertex)?;
                normal[0] += (a[1] - b[1]) * (a[2] + b[2]);
                normal[1] += (a[2] - b[2]) * (a[0] + b[0]);
                normal[2] += (a[0] - b[0]) * (a[1] + b[1]);
                a = b;
            }
            normal
        }
    };
    Some(normalize(normal))
}

fn vertex_normals(
    positions: &[[f32; 3]],
    corner_verts: &[i32],
    face_offsets: &[i32],
) -> Option<Vec<[f32; 3]>> {
    if face_offsets.is_empty() {
        if !corner_verts.is_empty() {
            return None;
        }
        return Some(positions.iter().map(|&p| normalize(p)).collect());
    }
    if face_offsets[0] != 0 || *face_offsets.last()? as usize != corner_verts.len() {
        return None;
    }
    if corner_verts
        .iter()
        .any(|&vertex| vertex < 0 || vertex as usize >= positions.len())
    {
        return None;
    }
    let mut sums = vec![[0f32; 3]; positions.len()];
    let mut used = vec![false; positions.len()];
    for pair in face_offsets.windows(2) {
        let start = pair[0] as usize;
        let end = pair[1] as usize;
        if end < start || end - start < 3 {
            return None;
        }
        let verts = &corner_verts[start..end];
        let normal = polygon_normal(positions, verts)?;
        for (i, &vertex) in verts.iter().enumerate() {
            let index = vertex as usize;
            let p = positions[index];
            let prev = positions[verts[(i + verts.len() - 1) % verts.len()] as usize];
            let next = positions[verts[(i + 1) % verts.len()] as usize];
            let angle = corner_angle(dot(normalize(sub(prev, p)), normalize(sub(next, p))));
            used[index] = true;
            for (sum, value) in sums[index].iter_mut().zip(normal) {
                *sum += value * angle;
            }
        }
    }
    Some(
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
            .collect(),
    )
}

fn polygon_normal(positions: &[[f32; 3]], verts: &[i32]) -> Option<[f32; 3]> {
    let mut normal = [0f32; 3];
    let mut a = positions[*verts.last()? as usize];
    for &vertex in verts {
        let b = positions[vertex as usize];
        normal[0] += (a[1] - b[1]) * (a[2] + b[2]);
        normal[1] += (a[2] - b[2]) * (a[0] + b[0]);
        normal[2] += (a[0] - b[0]) * (a[1] + b[1]);
        a = b;
    }
    let d = dot(normal, normal);
    if d > 1e-35 && d.is_finite() {
        let scale = 1. / d.sqrt();
        let result = normal.map(|value| value * scale);
        if result.iter().all(|value| value.is_finite()) {
            return Some(result);
        }
    }
    Some([0., 0., 1.])
}

fn corner_angle(dot: f32) -> f32 {
    use std::f32::consts::FRAC_PI_2;
    let m = 1. - (1. - dot.abs().min(1.));
    let angle =
        (1. - m).sqrt() * (FRAC_PI_2 + m * (-0.213_300_99 + m * (0.077_980_48 - m * 0.021_640_95)));
    if dot < 0. { PI - angle } else { angle }
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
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

fn normalize(vector: [f32; 3]) -> [f32; 3] {
    let length = dot(vector, vector).sqrt();
    if length > 0. && length.is_finite() {
        [vector[0] / length, vector[1] / length, vector[2] / length]
    } else {
        [0.; 3]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folded_quads() -> Mesh {
        let positions = vec![
            [0., 0., 0.],
            [1., 0., 0.],
            [1., 1., 0.],
            [0., 1., 0.],
            [1., 1., 1.],
            [1., 0., 1.],
        ];
        let edges = vec![[0, 1], [1, 2], [2, 3], [3, 0], [2, 4], [4, 5], [5, 1]];
        let corner_verts = vec![0, 1, 2, 3, 1, 2, 4, 5];
        let corner_edges = vec![0, 1, 2, 3, 1, 4, 5, 6];
        let uvs = vec![
            [0., 0.],
            [1., 0.],
            [1., 1.],
            [0., 1.],
            [0., 0.],
            [1., 0.],
            [1., 1.],
            [0., 1.],
        ];
        let weights = vec![vec![(0, 1.)]; 6];
        Mesh {
            positions,
            edges,
            corner_verts,
            corner_edges,
            face_offsets: vec![0, 4, 8],
            uvs: uvs.into(),
            material_indices: vec![0, 0],
            sharp_face: vec![false, false],
            sharp_edge: vec![false; 7],
            weights,
            normals: vec![[0., 0., 1.]; 6],
            ..Mesh::default()
        }
    }

    #[test]
    fn edge_split_angle_separates_only_the_folded_edge() {
        let mesh = folded_quads();
        let result = split_edges(
            &EdgeSplit {
                from_angle: true,
                from_flag: false,
                split_angle: 30f32.to_radians(),
            },
            &mesh,
        )
        .unwrap();
        assert_eq!(result.positions.len(), 8);
        assert_eq!(result.face_offsets, mesh.face_offsets);
        assert_eq!(result.corner_verts.len(), mesh.corner_verts.len());
        assert_eq!(result.edges.len(), 8);
        // Blender leaves the last fan it finds on the original vertex.
        assert_eq!(result.face_verts(0).unwrap(), [0, 6, 7, 3]);
        assert_eq!(result.face_verts(1).unwrap(), [1, 2, 4, 5]);
        assert_eq!(result.edges[1], [6, 7]);
        assert_eq!(result.edges[7], [1, 2]);
        assert_eq!(result.positions[6..], mesh.positions[1..3]);
        assert_eq!(result.uvs.as_ref(), mesh.uvs.as_ref());
        assert_eq!(result.weights.len(), 8);
        assert_eq!(result.weights[6..], mesh.weights[1..3]);
        assert!(result.sharp_edge.iter().all(|&sharp| !sharp));
        assert_eq!(result.normals.len(), 8);
    }

    #[test]
    fn edge_split_rejoins_a_large_stack_of_faces_on_one_edge() {
        // Every triangle stays in one fan through the two smooth edges, so
        // all loops return to the sharp edge. The walk is linear in them.
        let faces = 200_000;
        let mesh = Mesh {
            positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            edges: vec![[0, 1], [1, 2], [2, 0]],
            corner_verts: [0, 1, 2].repeat(faces),
            corner_edges: [0, 1, 2].repeat(faces),
            face_offsets: (0..=faces as i32).map(|face| 3 * face).collect(),
            sharp_edge: vec![true, false, false],
            ..Mesh::default()
        };
        let result = split_edges(
            &EdgeSplit {
                from_angle: false,
                from_flag: true,
                split_angle: 0.,
            },
            &mesh,
        )
        .unwrap();
        assert_eq!(result.positions, mesh.positions);
        assert_eq!(result.edges, mesh.edges);
        assert_eq!(result.corner_verts, mesh.corner_verts);
        assert_eq!(result.corner_edges, mesh.corner_edges);
    }

    #[test]
    fn edge_split_flag_requires_sharp_edge_and_respects_angle_boundary() {
        let mut mesh = folded_quads();
        let settings = EdgeSplit {
            from_angle: false,
            from_flag: true,
            split_angle: 0.,
        };
        let plain = split_edges(&settings, &mesh).unwrap();
        assert_eq!(plain.positions.len(), 6);
        assert_eq!(plain.corner_verts, mesh.corner_verts);
        mesh.sharp_edge[1] = true;
        let split = split_edges(&settings, &mesh).unwrap();
        assert_eq!(split.positions.len(), 8);
        assert_eq!(split.sharp_edge.iter().filter(|&&sharp| sharp).count(), 2);
        let angle_only = split_edges(
            &EdgeSplit {
                from_angle: true,
                from_flag: false,
                split_angle: 90f32.to_radians(),
            },
            &mesh,
        )
        .unwrap();
        assert_eq!(angle_only.positions.len(), 6);
    }

    #[test]
    fn simple_deform_covers_all_modes_and_axes() {
        let mesh = Mesh {
            positions: vec![[0., 0., 0.], [1., 1., 0.], [2., 3., 1.], [2., 3., 2.]],
            corner_verts: vec![0, 1, 3, 0, 2, 3],
            face_offsets: vec![0, 3, 6],
            ..Mesh::default()
        };
        let twist = deform(
            &mesh,
            &SimpleDeform {
                mode: TWIST,
                deform_axis: 0,
                lock_axis: 0,
                factor: PI,
                limits: [0., 1.],
            },
        )
        .unwrap();
        let p = twist.positions[1];
        assert!((p[0] - 1.).abs() < 1e-6);
        assert!(p[1].abs() < 1e-6);
        assert!((p[2] - 1.).abs() < 1e-6);

        let taper = deform(
            &mesh,
            &SimpleDeform {
                mode: TAPER,
                deform_axis: 2,
                lock_axis: 0,
                factor: 0.5,
                limits: [0., 1.],
            },
        )
        .unwrap();
        let p = taper.positions[2];
        assert!((p[0] - 2.5).abs() < 1e-6);
        assert!((p[1] - 3.75).abs() < 1e-6);
        assert!((p[2] - 1.).abs() < 1e-6);

        let stretch = deform(
            &mesh,
            &SimpleDeform {
                mode: STRETCH,
                deform_axis: 2,
                lock_axis: 0,
                factor: 0.5,
                limits: [0., 1.],
            },
        )
        .unwrap();
        let p = stretch.positions[2];
        assert!((p[0] - 2.).abs() < 1e-6);
        assert!((p[1] - 3.).abs() < 1e-6);
        assert!((p[2] - 1.25).abs() < 1e-6);

        let bend = deform(
            &mesh,
            &SimpleDeform {
                mode: BEND,
                deform_axis: 0,
                lock_axis: 7,
                factor: PI / 2.,
                limits: [0., 1.],
            },
        )
        .unwrap();
        let p = bend.positions[3];
        assert!((p[0] - 2.).abs() < 1e-5);
        assert!((p[1] - 4. / PI).abs() < 1e-5);
        assert!((p[2] - (4. / PI - 3.)).abs() < 1e-5);
    }

    #[test]
    fn simple_deform_limits_and_lock_axis_are_guarded() {
        let mesh = Mesh {
            positions: vec![[1., 2., 0.], [1., 2., 2.]],
            corner_verts: vec![],
            face_offsets: vec![],
            ..Mesh::default()
        };
        let result = deform(
            &mesh,
            &SimpleDeform {
                mode: TAPER,
                deform_axis: 2,
                lock_axis: 0,
                factor: 0.5,
                limits: [0., 0.5],
            },
        )
        .unwrap();
        assert!((result.positions[1][0] - 1.5).abs() < 1e-6);
        assert!((result.positions[1][1] - 3.).abs() < 1e-6);
        assert!((result.positions[1][2] - 2.).abs() < 1e-6);
        assert!(
            deform(
                &mesh,
                &SimpleDeform {
                    mode: TAPER,
                    deform_axis: 4,
                    lock_axis: 0,
                    factor: 0.5,
                    limits: [0., 0.5],
                }
            )
            .is_none()
        );
    }

    #[test]
    fn apply_rejects_unsupported_modifier_types() {
        let file = Blend::parse(include_bytes!("../../tests/fixtures/eval/eval.blend")).unwrap();
        let object = file
            .objects()
            .find(|object| object.name == "Copies")
            .unwrap();
        let mesh = file.mesh(object.data).unwrap();
        assert!(apply(&file, object.modifiers[0].old, &mesh).is_none());
        assert!(apply(&file, 0, &mesh).is_none());
    }
}
