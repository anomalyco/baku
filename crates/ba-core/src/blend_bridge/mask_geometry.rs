//! Binary vertex-group masks retain all selected vertices (including
//! loose vertices), and only edges and polygons wholly inside the mask.
use super::Mesh;
use ba_blend::Value;

pub(super) fn apply(raw: Value<'_>, src: &Mesh) -> Option<Mesh> {
    if raw.ty() != "MaskModifierData"
        || raw.int("mode") != 0
        || raw.int("flag") & !1 != 0
        || !src.colors.is_empty()
    {
        return None;
    }
    let invert = raw.int("flag") & 1 != 0;
    let threshold = raw.float("threshold");
    if !threshold.is_finite() {
        return None;
    }
    let group = src
        .vertex_groups
        .iter()
        .position(|g| g == raw.string("vgroup"));
    let has_deform = raw.file().get(src.old).is_some_and(|mesh| {
        mesh.ptr("dvert") != 0
            || mesh
                .array("vert_data.layers")
                .chain(mesh.array("vdata.layers"))
                .any(|l| l.int("type") == 2 && l.ptr("data") != 0)
    });
    if src.weights.is_empty() || (!has_deform && src.weights.iter().all(Vec::is_empty)) {
        return Some(if invert {
            src.clone()
        } else {
            Mesh {
                face_offsets: vec![0],
                ..Default::default()
            }
        });
    }
    let Some(group) = group else {
        return Some(src.clone());
    };
    if src.weights.len() != src.positions.len() || src.corner_edges.len() != src.corner_verts.len()
    {
        return None;
    }
    let keep: Vec<_> = src
        .weights
        .iter()
        .map(|weights| {
            let value = weights
                .iter()
                .find(|w| w.0 as usize == group)
                .map_or(0., |w| w.1);
            (value > threshold) != invert
        })
        .collect();
    filter(src, &keep)
}

fn filter(src: &Mesh, keep: &[bool]) -> Option<Mesh> {
    let mut out = Mesh {
        old: src.old,
        face_offsets: vec![0],
        vertex_groups: src.vertex_groups.clone(),
        ..Default::default()
    };
    let mut vertices = vec![-1; src.positions.len()];
    for (i, &p) in src.positions.iter().enumerate() {
        if *keep.get(i)? {
            vertices[i] = out.positions.len() as i32;
            out.positions.push(p);
            if let Some(w) = src.weights.get(i) {
                out.weights.push(w.clone());
            }
        }
    }
    let mut edges = vec![-1; src.edges.len()];
    for (i, &[a, b]) in src.edges.iter().enumerate() {
        let (a, b) = (*vertices.get(a as usize)?, *vertices.get(b as usize)?);
        if a >= 0 && b >= 0 {
            edges[i] = out.edges.len() as i32;
            out.edges.push([a, b]);
            out.sharp_edge
                .push(src.sharp_edge.get(i).copied().unwrap_or(false));
        }
    }
    let mut uv = Vec::new();
    for (f, range) in src.face_offsets.windows(2).enumerate() {
        let loops = range[0] as usize..range[1] as usize;
        let face = src.corner_verts.get(loops.clone())?;
        if !face
            .iter()
            .all(|&v| vertices.get(v as usize).is_some_and(|&n| n >= 0))
        {
            continue;
        }
        for i in loops {
            out.corner_verts
                .push(vertices[src.corner_verts[i] as usize]);
            let edge = *edges.get(*src.corner_edges.get(i)? as usize)?;
            if edge < 0 {
                return None;
            }
            out.corner_edges.push(edge);
            if !src.uvs.is_empty() {
                uv.push(*src.uvs.get(i)?);
            }
        }
        out.face_offsets.push(out.corner_verts.len() as i32);
        out.material_indices
            .push(src.material_indices.get(f).copied().unwrap_or_default());
        out.sharp_face
            .push(src.sharp_face.get(f).copied().unwrap_or(false));
    }
    out.uvs = uv.into();
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mask_gathers_face_material_and_loops_without_dropping_loose_vertices() {
        let mesh = Mesh {
            positions: vec![[0.; 3]; 5],
            edges: vec![[0, 1], [1, 2], [2, 0], [2, 3], [3, 0]],
            face_offsets: vec![0, 3, 6],
            corner_verts: vec![0, 1, 2, 0, 2, 3],
            corner_edges: vec![0, 1, 2, 2, 3, 4],
            sharp_edge: vec![false, false, true, false, false],
            uvs: (0..6).map(|i| [i as f32, 0.]).collect(),
            material_indices: vec![1, 2],
            ..Default::default()
        };
        let out = filter(&mesh, &[true, false, true, true, true]).unwrap();
        assert_eq!(out.positions.len(), 4);
        assert_eq!(out.corner_verts, [0, 1, 2]);
        assert_eq!(out.corner_edges, [0, 1, 2]);
        assert_eq!(out.sharp_edge, [true, false, false]);
        assert_eq!(&*out.uvs, &mesh.uvs[3..]);
        assert_eq!(out.material_indices, [2]);
    }
}
