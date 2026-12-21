//! Reconstruct the edge domain between Solidify and Subsurf. The topology
//! planner only carries polygon loops; OpenSubdiv numbers its limit samples
//! by coarse edge ID and uses the first corner as the face grid origin.
use ba_blend::mesh::Mesh;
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
    let mut verts = Vec::with_capacity(shell.corner_verts.len());
    let mut corner_edges = Vec::with_capacity(shell.corner_verts.len());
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
            if !shell.uvs.is_empty() {
                uvs.push(shell.uvs[start + j]);
            }
        }
        materials.push(shell.material_indices[f]);
        sharp.push(shell.sharp_face[f]);
    }
    shell.edges = edges;
    shell.corner_edges = corner_edges;
    shell.corner_verts = verts;
    shell.uvs = uvs.into();
    shell.material_indices = materials;
    shell.sharp_face = sharp;
    Some(())
}
