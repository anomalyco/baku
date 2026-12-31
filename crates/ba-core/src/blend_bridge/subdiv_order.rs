//! Edge and face-corner order of Blender's subdivision mesh
//! (`subdiv_foreach.cc`) for all-quad cages. The limit positions already
//! arrive in Blender's vertex order: coarse vertices, each coarse edge's
//! interior from its first vertex, then each face's inner grid.
use ba_data_abi::blend::mesh::Mesh;
use std::collections::HashMap;

struct Layout {
    edges: Vec<[i32; 2]>,
    corner_verts: Vec<i32>,
    corner_edges: Vec<i32>,
}

fn layout(coarse: &Mesh, levels: u32, refined: &Mesh) -> Option<Layout> {
    // The refined mesh exists already: the layout must have its quads and
    // fit its vertices, which bounds the level and everything built here.
    let cells = 1usize.checked_shl(levels).filter(|&cells| cells > 1)?;
    let quads = coarse.face_count().checked_mul(cells)?.checked_mul(cells)?;
    let points = (cells - 1).checked_mul(
        (cells - 1)
            .checked_mul(coarse.face_count())?
            .checked_add(coarse.edges.len())?,
    )?;
    if quads != refined.face_count() || points > refined.positions.len() {
        return None;
    }
    let res = cells as i64 + 1;
    let nv = coarse.positions.len() as i64;
    let ne = coarse.edges.len() as i64;
    let nf = coarse.face_count() as i64;
    if coarse.corner_edges.len() != coarse.corner_verts.len()
        || coarse.corner_verts.len() as i64 != 4 * nf
        || coarse.face_offsets.windows(2).any(|w| w[1] - w[0] != 4)
    {
        return None;
    }
    let inner = res - 2;
    let edge_verts = nv;
    let inner_verts = nv + ne * inner;
    let inner_edges = ne * (res - 1);
    let face_edges = 2 * (inner - 1) * inner;
    let mut edges = Vec::with_capacity((inner_edges + nf * (face_edges + 4 * inner)) as usize);
    for (e, &[a, b]) in coarse.edges.iter().enumerate() {
        let mut last = i64::from(a);
        for i in 0..res - 2 {
            let v = edge_verts + e as i64 * inner + i;
            edges.push([last as i32, v as i32]);
            last = v;
        }
        edges.push([last as i32, b]);
    }
    let mut corner_verts = Vec::with_capacity((4 * nf * (res - 1) * (res - 1)) as usize);
    let mut corner_edges = Vec::with_capacity(corner_verts.capacity());
    for f in 0..nf {
        let start_vert = inner_verts + f * inner * inner;
        let start_edge = inner_edges + f * (face_edges + 4 * inner);
        let corner = |c: i64| -> Option<(i64, i64, [i32; 2])> {
            let at = (4 * f + c) as usize;
            let v = i64::from(coarse.corner_verts[at]);
            let e = i64::from(coarse.corner_edges[at]);
            let ends = *coarse.edges.get(usize::try_from(e).ok()?)?;
            (0..nv).contains(&v).then_some((v, e, ends))
        };
        // Inner edges: the bottom row, then columns and a row per grid row.
        for i in 0..inner - 1 {
            edges.push([(start_vert + i) as i32, (start_vert + i + 1) as i32]);
        }
        for row in 0..inner - 1 {
            let row_vert = start_vert + row * inner;
            for i in 0..inner {
                edges.push([(row_vert + i) as i32, (row_vert + i + inner) as i32]);
            }
            for i in 0..inner - 1 {
                edges.push([
                    (row_vert + inner + i) as i32,
                    (row_vert + inner + i + 1) as i32,
                ]);
            }
        }
        let side = |c: i64| match c {
            0 => (start_vert, 1),
            1 => (start_vert + res - 3, inner),
            2 => (start_vert + inner * inner - 1, -1),
            _ => (start_vert + inner * (inner - 1), -inner),
        };
        for c in 0..4 {
            let (v, e, ends) = corner(c)?;
            let flip = i64::from(ends[1]) == v;
            let (side_start, side_stride) = side(c);
            for i in 0..inner {
                let v1 = edge_verts + e * inner + if flip { res - i - 3 } else { i };
                edges.push([v1 as i32, (side_start + side_stride * i) as i32]);
            }
        }
        for y in 0..inner - 1 {
            for x in 0..inner - 1 {
                let v0 = start_vert + y * inner + x;
                let e0 = start_edge + y * (2 * inner - 1) + x;
                corner_verts.extend([v0, v0 + 1, v0 + inner + 1, v0 + inner].map(|v| v as i32));
                corner_edges
                    .extend([e0, e0 + inner, e0 + 2 * inner - 1, e0 + inner - 1].map(|e| e as i32));
            }
        }
        for c in 0..4 {
            let (v, e, ends) = corner(c)?;
            let (prev_vert, prev_edge, prev_ends) = corner((c + 3) % 4)?;
            let flip = i64::from(ends[1]) == v;
            let (side_start, side_stride) = side(c);
            let mut v0 = v;
            let (mut v3, mut e3) = if prev_vert == i64::from(prev_ends[0]) {
                (
                    edge_verts + prev_edge * inner + inner - 1,
                    prev_edge * (res - 1) + res - 2,
                )
            } else {
                (edge_verts + prev_edge * inner, prev_edge * (res - 1))
            };
            let (e2_offset, e2_stride) = match c {
                0 => (0, 1),
                1 => (2 * (res - 1) - 4, 2 * (res - 1) - 3),
                2 => (face_edges - 1, -1),
                _ => (face_edges - (2 * (res - 1) - 3), -(2 * (res - 1) - 3)),
            };
            for i in 0..inner {
                let v1 = edge_verts + e * inner + if flip { res - i - 3 } else { i };
                let v2 = side_start + side_stride * i;
                let e0 = e * (res - 1) + if flip { res - 1 - i - 1 } else { i };
                let e1 = start_edge + face_edges + c * inner + i;
                let e2 = if i == 0 {
                    start_edge + face_edges + ((c + 3) % 4) * inner + inner - 1
                } else {
                    start_edge + e2_offset + e2_stride * (i - 1)
                };
                let (vs, es) = ([v0, v1, v2, v3], [e0, e1, e2, e3]);
                for k in 0..4 {
                    let from = ((k - c + 4) % 4) as usize;
                    corner_verts.push(vs[from] as i32);
                    corner_edges.push(es[from] as i32);
                }
                v0 = v1;
                v3 = v2;
                e3 = e1;
            }
        }
    }
    Some(Layout {
        edges,
        corner_verts,
        corner_edges,
    })
}

fn canonical(face: &[i32]) -> ([i32; 4], usize) {
    let first = (0..4).min_by_key(|&i| face[i]).unwrap_or(0);
    ([0, 1, 2, 3].map(|i| face[(first + i) % 4]), first)
}

/// Give a subdivided cage, already in Blender's vertex order, Blender's
/// edges, face order and first corners. Nothing changes unless the quads
/// are the same set, so a different vertex order cannot be mistaken for it.
pub(super) fn restore(coarse: &Mesh, levels: u32, mesh: &mut Mesh) -> Option<()> {
    let layout = layout(coarse, levels, mesh)?;
    let faces = layout.corner_verts.len() / 4;
    if mesh.corner_verts.len() != layout.corner_verts.len()
        || mesh.face_count() != faces
        || mesh.face_offsets.windows(2).any(|w| w[1] - w[0] != 4)
        || mesh.uv_maps.iter().any(|l| {
            l.domain != ba_data_abi::blend::mesh::MeshDomain::Corner
                || l.values.len() != mesh.corner_verts.len()
        })
        || mesh.float2_attributes.iter().any(|l| match l.domain {
            ba_data_abi::blend::mesh::MeshDomain::Corner => l.values.len() != mesh.corner_verts.len(),
            ba_data_abi::blend::mesh::MeshDomain::Point => l.values.len() != mesh.positions.len(),
            _ => true,
        })
        || mesh.colors.iter().any(|c| match c.domain {
            ba_data_abi::blend::mesh::MeshDomain::Corner => c.values.len() != mesh.corner_verts.len(),
            ba_data_abi::blend::mesh::MeshDomain::Point => c.values.len() != mesh.positions.len(),
            _ => true,
        })
        || !(mesh.uvs.is_empty() || mesh.uvs.len() == mesh.corner_verts.len())
        || mesh.material_indices.len() != faces
        || mesh.sharp_face.len() != faces
        || layout
            .edges
            .iter()
            .flatten()
            .any(|&v| v < 0 || v as usize >= mesh.positions.len())
    {
        return None;
    }
    let mut native = HashMap::with_capacity(faces);
    for f in 0..faces {
        let (key, first) = canonical(&mesh.corner_verts[4 * f..4 * f + 4]);
        if native.insert(key, (f, first)).is_some() {
            return None;
        }
    }
    let mut order = Vec::with_capacity(mesh.corner_verts.len());
    let mut uvs = Vec::with_capacity(mesh.uvs.len());
    let mut materials = Vec::with_capacity(faces);
    let mut sharp = Vec::with_capacity(faces);
    for f in 0..faces {
        let (key, first) = canonical(&layout.corner_verts[4 * f..4 * f + 4]);
        let &(source, source_first) = native.get(&key)?;
        materials.push(mesh.material_indices[source]);
        sharp.push(mesh.sharp_face[source]);
        for k in 0..4 {
            let c = 4 * source + (source_first + 4 + k - first) % 4;
            order.push(c);
            if !mesh.uvs.is_empty() {
                uvs.push(mesh.uvs[c]);
            }
        }
    }
    let active_idx = mesh
        .uv_maps
        .iter()
        .position(|l| std::sync::Arc::ptr_eq(&mesh.uvs, &l.values));
    // Each coarse edge hands its attributes to its chain; inner edges get
    // the default.
    let mut sharp_edge = Vec::new();
    if coarse.sharp_edge.contains(&true) {
        let step = 1usize << levels;
        sharp_edge = vec![false; layout.edges.len()];
        for (chain, _) in sharp_edge
            .chunks_mut(step)
            .zip(&coarse.sharp_edge)
            .filter(|(_, sharp)| **sharp)
        {
            chain.fill(true);
        }
    }
    mesh.edges = layout.edges;
    mesh.corner_verts = layout.corner_verts;
    mesh.corner_edges = layout.corner_edges;
    mesh.material_indices = materials;
    mesh.sharp_face = sharp;
    mesh.uvs = uvs.into();
    for (idx, layer) in mesh.uv_maps.iter_mut().enumerate() {
        if Some(idx) == active_idx {
            layer.values = mesh.uvs.clone();
        } else {
            layer.values = order.iter().map(|&c| layer.values[c]).collect();
        }
    }
    for attr in &mut mesh.float2_attributes {
        if attr.domain == ba_data_abi::blend::mesh::MeshDomain::Corner {
            if let Some(m) = mesh.uv_maps.iter().find(|l| l.name == attr.name) {
                attr.values = m.values.clone();
            } else {
                attr.values = order.iter().map(|&c| attr.values[c]).collect();
            }
        }
    }
    for color in &mut mesh.colors {
        if color.domain == ba_data_abi::blend::mesh::MeshDomain::Corner {
            color.values = order.iter().map(|&c| color.values[c]).collect();
        }
    }
    mesh.sharp_edge = sharp_edge;
    Some(())
}
