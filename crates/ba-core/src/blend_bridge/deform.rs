//! Bounded native Edge Split and Simple Deform modifiers.
//!
//! Both handlers translate the saved modifier options into the authored cage
//! representation without depending on GPU state or modifying the source file.
//! Unsupported options return `None` so the caller can fall back to the stack
//! instead of applying a partial or silently different modifier.

use ba_blend::{
    Blend, Value,
    mesh::{ColorAttribute, CustomNormals, Float2Attribute, Mesh, MeshDomain},
};

const MAX_ELEMENTS: usize = 2_000_000;
const PI: f32 = std::f32::consts::PI;
const EDGE_SPLIT_FROM_ANGLE: i64 = 1 << 1;
const EDGE_SPLIT_FROM_FLAG: i64 = 1 << 2;
const BEND_EPS: f32 = 0.000001;

const TWIST: i64 = 1;
const BEND: i64 = 2;
const TAPER: i64 = 3;
const STRETCH: i64 = 4;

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
struct EdgeSplit {
    from_angle: bool,
    from_flag: bool,
    split_angle: f32,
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

struct DisjointSet {
    parent: Vec<usize>,
}

impl DisjointSet {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut index: usize) -> usize {
        while self.parent[index] != index {
            self.parent[index] = self.parent[self.parent[index]];
            index = self.parent[index];
        }
        index
    }

    fn union(&mut self, a: usize, b: usize) {
        let a = self.find(a);
        let b = self.find(b);
        if a != b {
            self.parent[b] = a;
        }
    }
}

fn split_edges(settings: &EdgeSplit, mesh: &Mesh) -> Option<Mesh> {
    if !settings.from_angle && !settings.from_flag {
        return Some(mesh.clone());
    }
    if !settings.split_angle.is_finite()
        || mesh.positions.len() > MAX_ELEMENTS
        || mesh.edges.len() > MAX_ELEMENTS
        || mesh.corner_verts.len() > MAX_ELEMENTS
        || mesh.face_offsets.len() > MAX_ELEMENTS
    {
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
        if loops.len() < 2 {
            continue;
        }
        let angle = if do_split_angle {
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

    let mut sets = DisjointSet::new(corner_count);
    for edge in 0..edge_count {
        let loops = &edge_loops[edge];
        if tagged[edge] || loops.len() < 2 {
            continue;
        }
        let first = loops[0];
        let a = mesh.corner_verts[first] as usize;
        let b = mesh.corner_verts[next_corner[first]] as usize;
        if a == b {
            continue;
        }
        let mut at_a = None;
        let mut at_b = None;
        for &corner in loops {
            let other = next_corner[corner];
            let start = mesh.corner_verts[corner] as usize;
            let end = mesh.corner_verts[other] as usize;
            let corner_a = if start == a {
                Some(corner)
            } else if end == a {
                Some(other)
            } else {
                None
            };
            let corner_b = if start == b {
                Some(corner)
            } else if end == b {
                Some(other)
            } else {
                None
            };
            if let Some(corner_a) = corner_a {
                if let Some(first) = at_a {
                    sets.union(first, corner_a);
                } else {
                    at_a = Some(corner_a);
                }
            }
            if let Some(corner_b) = corner_b {
                if let Some(first) = at_b {
                    sets.union(first, corner_b);
                } else {
                    at_b = Some(corner_b);
                }
            }
        }
    }
    let mut first_untouched = vec![None; vertex_count];
    for (corner, &v) in mesh.corner_verts.iter().enumerate() {
        let vertex = v as usize;
        if vertex_touched[vertex] {
            continue;
        }
        if let Some(first) = first_untouched[vertex] {
            sets.union(first, corner);
        } else {
            first_untouched[vertex] = Some(corner);
        }
    }

    let mut vertices_orig: Vec<usize> = (0..vertex_count).collect();
    let mut vertex_used = vec![false; vertex_count];
    let mut root_owner = vec![usize::MAX; corner_count];
    let mut new_corner_verts = vec![0i32; corner_count];
    for (corner, dest) in new_corner_verts.iter_mut().enumerate() {
        let vertex = mesh.corner_verts[corner] as usize;
        let root = sets.find(corner);
        if root_owner[root] == usize::MAX {
            let id = if !vertex_used[vertex] {
                vertex_used[vertex] = true;
                vertex
            } else {
                if vertices_orig.len() >= MAX_ELEMENTS || vertices_orig.len() >= i32::MAX as usize {
                    return None;
                }
                let id = vertices_orig.len();
                vertices_orig.push(vertex);
                id
            };
            root_owner[root] = id;
        }
        *dest = root_owner[root] as i32;
    }

    let mut new_edges: Vec<[i32; 2]> = Vec::new();
    let mut edge_source: Vec<usize> = Vec::new();
    let mut new_sharp = Vec::new();
    let mut new_corner_edges = vec![0i32; corner_count];
    for (edge, loops) in edge_loops.iter().enumerate() {
        let sharp = mesh.sharp_edge.get(edge).copied().unwrap_or(false);
        if loops.is_empty() {
            let points = *mesh.edges.get(edge)?;
            if new_edges.len() >= MAX_ELEMENTS || new_edges.len() >= i32::MAX as usize {
                return None;
            }
            new_edges.push(points);
            edge_source.push(edge);
            new_sharp.push(sharp);
        } else if tagged[edge] && loops.len() >= 2 {
            // An alternate path through the fan can leave both endpoints
            // connected. Splice loops with identical endpoints back together.
            let mut pairs = std::collections::HashMap::new();
            for &corner in loops {
                let a = new_corner_verts[corner];
                let b = new_corner_verts[next_corner[corner]];
                if a == b || new_edges.len() >= MAX_ELEMENTS || new_edges.len() >= i32::MAX as usize
                {
                    return None;
                }
                let pair = (a.min(b), a.max(b));
                if let Some(&index) = pairs.get(&pair) {
                    new_corner_edges[corner] = index;
                    continue;
                }
                let index = new_edges.len() as i32;
                pairs.insert(pair, index);
                new_edges.push([a, b]);
                edge_source.push(edge);
                new_sharp.push(sharp);
                new_corner_edges[corner] = index;
            }
        } else {
            let corner = loops[0];
            let a = new_corner_verts[corner];
            let b = new_corner_verts[next_corner[corner]];
            if a == b || new_edges.len() >= MAX_ELEMENTS || new_edges.len() >= i32::MAX as usize {
                return None;
            }
            let index = new_edges.len() as i32;
            new_edges.push([a, b]);
            edge_source.push(edge);
            new_sharp.push(sharp);
            for &corner in loops {
                new_corner_edges[corner] = index;
            }
        }
    }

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
    if mesh.positions.len() > MAX_ELEMENTS
        || mesh.corner_verts.len() > MAX_ELEMENTS
        || mesh.face_offsets.len() > MAX_ELEMENTS
    {
        return None;
    }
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
        let first = result.face_verts(0).unwrap().to_vec();
        let second = result.face_verts(1).unwrap().to_vec();
        assert_ne!(first[1], second[0]);
        assert_ne!(first[2], second[1]);
        assert_eq!(first[1], 1);
        assert_eq!(first[2], 2);
        assert_eq!(result.positions[second[0] as usize], mesh.positions[1]);
        assert_eq!(result.positions[second[1] as usize], mesh.positions[2]);
        assert_eq!(result.uvs.as_ref(), mesh.uvs.as_ref());
        assert_eq!(result.weights.len(), 8);
        assert_eq!(result.weights[second[0] as usize], mesh.weights[1]);
        assert_eq!(result.weights[second[1] as usize], mesh.weights[2]);
        assert!(result.sharp_edge.iter().all(|&sharp| !sharp));
        assert_eq!(result.normals.len(), 8);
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
