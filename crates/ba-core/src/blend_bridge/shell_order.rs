//! Reconstruct the edge domain between Solidify and Subsurf. The topology
//! planner only carries polygon loops; OpenSubdiv numbers its limit samples
//! by coarse edge ID and uses the first corner as the face grid origin.
use ba_data_abi::blend::mesh::Mesh;
use std::collections::HashMap;

fn key(a: i32, b: i32) -> [i32; 2] {
    [a.min(b), a.max(b)]
}

pub(super) fn restore(source: &Mesh, shell: &mut Mesh) -> Option<()> {
    let n = i32::try_from(source.positions.len()).ok()?;
    let sides = 2 * source.face_count();
    let corners = source.corner_verts.len();
    if shell.positions.len() != 2 * n as usize
        || shell.face_offsets.get(sides).copied()? as usize != corners * 2
        || source.edges.len() > corners
        || source.edges.is_empty()
        || shell.material_indices.len() != shell.face_count()
        || shell.sharp_face.len() != shell.face_count()
        || !(shell.uvs.is_empty() || shell.uvs.len() == shell.corner_verts.len())
    {
        return None;
    }
    let mut ids = HashMap::new();
    let mut edges = Vec::new();
    for layer in [0, n] {
        for &[a, b] in &source.edges {
            if !(0..n).contains(&a) || !(0..n).contains(&b) || a == b {
                return None;
            }
            let edge = [a + layer, b + layer];
            if ids
                .insert(key(edge[0], edge[1]), edges.len() as i32)
                .is_some()
            {
                return None;
            }
            edges.push(edge);
        }
    }
    // MOD_solidify_extrude appends the rim faces in source edge order
    // and their cross-layer edges in source vertex order.
    let mut rim = Vec::new();
    let mut boundary = vec![false; n as usize];
    for f in sides..shell.face_count() {
        let &[a, c, d, b] = shell.face_verts(f)? else {
            return None;
        };
        if !(0..n).contains(&a) || !(0..n).contains(&b) || c != a + n || d != b + n {
            return None;
        }
        boundary[a as usize] = true;
        boundary[b as usize] = true;
        rim.push((*ids.get(&key(a, b))?, f));
    }
    rim.sort_unstable();
    for (i, selected) in boundary.into_iter().enumerate() {
        if selected {
            let edge = [i as i32, i as i32 + n];
            ids.insert(edge, edges.len() as i32);
            edges.push(edge);
        }
    }
    let corners_len = shell.corner_verts.len();
    let mut order = Vec::with_capacity(corners_len);
    let mut verts = Vec::with_capacity(corners_len);
    let mut corner_edges = Vec::with_capacity(corners_len);
    let mut uvs = Vec::with_capacity(shell.uvs.len());
    let mut materials = Vec::with_capacity(shell.face_count());
    let mut sharp = Vec::with_capacity(shell.face_count());
    for f in (0..sides).chain(rim.into_iter().map(|(_, f)| f)) {
        let face = shell.face_verts(f)?;
        let start = shell.face_offsets[f] as usize;
        // The reversed shell keeps corner zero. The rim starts at the
        // end of the boundary edge and runs back along the outer face.
        let shift = if f < source.face_count() {
            0
        } else {
            face.len() - 1
        };
        for i in 0..face.len() {
            let j = (i + shift) % face.len();
            let a = face[j];
            let b = face[(j + 1) % face.len()];
            verts.push(a);
            corner_edges.push(*ids.get(&key(a, b))?);
            order.push(start + j);
            if !shell.uvs.is_empty() {
                uvs.push(shell.uvs[start + j]);
            }
        }
        materials.push(shell.material_indices[f]);
        sharp.push(shell.sharp_face[f]);
    }
    let active_idx = shell
        .uv_maps
        .iter()
        .position(|l| std::sync::Arc::ptr_eq(&shell.uvs, &l.values));
    shell.edges = edges;
    shell.corner_edges = corner_edges;
    shell.corner_verts = verts;
    shell.uvs = uvs.into();
    for (idx, layer) in shell.uv_maps.iter_mut().enumerate() {
        if layer.domain == ba_data_abi::blend::mesh::MeshDomain::Corner && layer.values.len() == corners_len {
            if Some(idx) == active_idx {
                layer.values = shell.uvs.clone();
            } else {
                layer.values = order.iter().map(|&c| layer.values[c]).collect();
            }
        }
    }
    for attr in &mut shell.float2_attributes {
        if attr.domain == ba_data_abi::blend::mesh::MeshDomain::Corner && attr.values.len() == corners_len {
            if let Some(m) = shell.uv_maps.iter().find(|l| l.name == attr.name) {
                attr.values = m.values.clone();
            } else {
                attr.values = order.iter().map(|&c| attr.values[c]).collect();
            }
        }
    }
    for color in &mut shell.colors {
        if color.domain == ba_data_abi::blend::mesh::MeshDomain::Corner && color.values.len() == corners_len {
            color.values = order.iter().map(|&c| color.values[c]).collect();
        }
    }
    shell.material_indices = materials;
    shell.sharp_face = sharp;
    Some(())
}
