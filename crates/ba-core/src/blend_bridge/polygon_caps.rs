//! Blender's polyfill takes alternating ears on convex rings. A triangle
//! fan covers the same flat region, but has different diagonals and can
//! interpolate corner attributes differently. Split only strictly convex
//! planar faces, and only after all cage operations are complete.
use ba_data_abi::blend::{
    Value,
    mesh::{CustomNormals, Mesh, MeshDomain},
};
use glam::DVec3;

// Cheap preflight: avoid decoding every mesh just to find n-gons.
pub(super) fn has_ngons(data: Value<'_>) -> bool {
    if data.ty() != "Mesh" || data.ptr("key") != 0 {
        return false;
    }
    let Some(bytes) = data
        .data("face_offset_indices")
        .or_else(|| data.data("poly_offset_indices"))
    else {
        return false;
    };
    let mut last = 0;
    bytes.as_chunks::<4>().0.iter().any(|&b| {
        let end = data.header().endian.u32(b);
        let n = end.saturating_sub(last);
        last = end;
        n > 4
    })
}

fn convex(points: &[[f32; 3]], face: &[i32]) -> bool {
    let point = |i: usize| DVec3::from_array(points[face[i % face.len()] as usize].map(f64::from));
    let origin = point(0);
    let Some(normal) = (point(1) - origin).cross(point(2) - origin).try_normalize() else {
        return false;
    };
    let turn = |a, b, c| (point(b) - point(a)).cross(point(c) - point(a)).dot(normal);
    // Checking local turns alone also admits rings which wind twice.
    (0..face.len()).all(|i| {
        let p = point(i) - origin;
        turn(i, i + 1, i + 2) > 0. && normal.dot(p).abs() <= 1e-6 * p.length()
    }) && (2..face.len()).all(|i| turn(0, 1, i) > 0.)
        && (1..face.len() - 1).all(|i| turn(0, i, i + 1) > 0.)
}

// Compute the area vector about a local origin. In particular a flat
// n-gon keeps one normal when split into triangles of very different area.
pub(in crate::blend_bridge::eval) fn normal(mesh: &Mesh, face: &[i32]) -> [f32; 3] {
    let point = |i: usize| DVec3::from_array(mesh.positions[face[i] as usize].map(f64::from));
    let origin = point(0);
    (1..face.len() - 1)
        .map(|i| (point(i) - origin).cross(point(i + 1) - origin))
        .sum::<DVec3>()
        .try_normalize()
        .unwrap_or(DVec3::Z)
        .as_vec3()
        .to_array()
}

pub(super) fn split(mesh: &mut Mesh) {
    if mesh.custom_normals.is_some()
        || !mesh.colors.is_empty()
        || mesh.sharp_edge.contains(&true)
        || !mesh.face_offsets.windows(2).any(|w| w[1] - w[0] > 4)
    {
        return;
    }
    let mut output = Mesh {
        face_offsets: vec![0],
        ..Mesh::default()
    };
    let mut uv = Vec::new();
    let mut normals = Vec::new();
    let flat =
        mesh.sharp_face.len() == mesh.face_count() && mesh.sharp_face.iter().all(|&flat| flat);
    for (f, pair) in mesh.face_offsets.windows(2).enumerate() {
        let start = pair[0] as usize;
        let face = &mesh.corner_verts[start..pair[1] as usize];
        let face_normal = flat.then(|| normal(mesh, face));
        let mut emit = |corners: &[i32], indices: Option<[usize; 3]>| {
            output.corner_verts.extend_from_slice(corners);
            if let Some(n) = face_normal {
                normals.push(n);
            }
            if !mesh.uvs.is_empty() {
                if let Some(indices) = indices {
                    uv.extend(indices.map(|i| mesh.uvs[start + i]));
                } else {
                    uv.extend_from_slice(&mesh.uvs[start..start + corners.len()]);
                }
            }
            output.face_offsets.push(output.corner_verts.len() as i32);
            output
                .material_indices
                .push(mesh.material_indices.get(f).copied().unwrap_or(0));
            output
                .sharp_face
                .push(mesh.sharp_face.get(f).copied().unwrap_or(false));
        };
        if face.len() > 4 && convex(&mesh.positions, face) {
            ba_data_abi::blend::triangulate::convex_ears(face.len(), |indices| {
                emit(&indices.map(|i| face[i]), Some(indices))
            });
        } else {
            emit(face, None);
        }
    }
    if output.face_count() != mesh.face_count() {
        output.positions = std::mem::take(&mut mesh.positions);
        output.normals = std::mem::take(&mut mesh.normals);
        output.name = std::mem::take(&mut mesh.name);
        output.old = mesh.old;
        output.uvs = uv.into();
        if flat {
            output.custom_normals = Some(CustomNormals::Float(MeshDomain::Face, normals));
        }
        *mesh = output;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn alternating_ears_keep_loop_domains() {
        let mut mesh = Mesh {
            positions: (0..8)
                .map(|i| {
                    let (y, x) = (i as f32 * std::f32::consts::FRAC_PI_4).sin_cos();
                    [x, y, 0.]
                })
                .collect(),
            corner_verts: (0..8).collect(),
            face_offsets: vec![0, 8],
            uvs: (0..8).map(|i| [i as f32, 1.]).collect(),
            material_indices: vec![3],
            sharp_face: vec![true],
            ..Default::default()
        };
        split(&mut mesh);
        assert_eq!(
            &mesh.corner_verts[..15],
            &[7, 0, 1, 1, 2, 3, 3, 4, 5, 5, 6, 7, 7, 1, 3]
        );
        assert_eq!(mesh.material_indices, [3; 6]);
        assert_eq!(mesh.sharp_face, [true; 6]);
        assert!(
            mesh.corner_verts
                .iter()
                .zip(mesh.uvs.iter())
                .all(|(&v, uv)| v as f32 == uv[0])
        );
    }
}
