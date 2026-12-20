//! Blender's polyfill advances two corners after cutting an ear. On
//! encountering a reflex corner it steps past it and reverses the sweep.
//! Preserve the polygon's normal and face attributes through this final
//! triangulation. No modifier may see the artificial diagonals.
use ba_blend::mesh::{CustomNormals, Mesh, MeshDomain};
use glam::DVec3;
use std::collections::HashMap;

fn ears(mesh: &Mesh, face: &[i32]) -> Option<Vec<[usize; 3]>> {
    let n = face.len();
    let point = |i: usize| DVec3::from_array(mesh.positions[face[i] as usize].map(f64::from));
    let origin = point(0);
    let normal = (1..n - 1)
        .map(|i| (point(i) - origin).cross(point(i + 1) - origin))
        .sum::<DVec3>()
        .try_normalize()?;
    if (1..n).any(|i| {
        let d = point(i) - origin;
        d.dot(normal).abs() > 1e-6 * d.length() + 4. * f64::from(f32::EPSILON) * origin.length()
    }) {
        return None;
    }
    let turn = |a, b, c| (point(b) - point(a)).cross(point(c) - point(a)).dot(normal);
    let mut ring: Vec<_> = (0..n).collect();
    let mut result = Vec::with_capacity(n - 2);
    let mut cursor = 0;
    let mut reverse = false;
    while ring.len() > 3 {
        let len = ring.len();
        let step = if reverse { len - 1 } else { 1 };
        let i = (0..len).map(|j| (cursor + j * step) % len).find(|&i| {
            let [a, b, c] = [ring[(i + len - 1) % len], ring[i], ring[(i + 1) % len]];
            turn(a, b, c) > 0.
                && !ring.iter().any(|&q| {
                    q != a
                        && q != b
                        && q != c
                        && turn(a, b, q) >= 0.
                        && turn(b, c, q) >= 0.
                        && turn(c, a, q) >= 0.
                })
        })?;
        result.push([ring[(i + len - 1) % len], ring[i], ring[(i + 1) % len]]);
        ring.remove(i);
        let m = ring.len();
        cursor = if reverse {
            (i + m - 2) % m
        } else {
            (i + 1) % m
        };
        if turn(
            ring[(cursor + m - 1) % m],
            ring[cursor],
            ring[(cursor + 1) % m],
        ) <= 0.
        {
            cursor = if reverse {
                (cursor + m - 1) % m
            } else {
                (cursor + 1) % m
            };
            reverse = !reverse;
        }
    }
    if turn(ring[0], ring[1], ring[2]) <= 0. {
        return None;
    }
    result.push([ring[0], ring[1], ring[2]]);
    Some(result)
}

pub(in crate::blend_bridge) fn split(mesh: &mut Mesh) {
    let sharp = mesh.sharp_edge.contains(&true);
    let flat = mesh.sharp_face.len() == mesh.face_count() && mesh.sharp_face.iter().all(|x| *x);
    if !mesh.face_offsets.windows(2).any(|w| w[1] - w[0] > 4)
        || !mesh.uvs.is_empty()
        || !mesh.colors.is_empty()
        || mesh.custom_normals.is_some()
        || !(flat || sharp && mesh.corner_edges.len() == mesh.corner_verts.len())
    {
        return;
    }
    let mut out = Mesh {
        face_offsets: vec![0],
        ..Mesh::default()
    };
    let mut normals = Vec::new();
    let mut diagonals = Vec::new();
    let mut budget = 4_000_000usize;
    for (f, pair) in mesh.face_offsets.windows(2).enumerate() {
        let start = pair[0] as usize;
        let face = &mesh.corner_verts[start..pair[1] as usize];
        let n = face.len();
        let normal = flat.then(|| super::nonmesh::polygon_caps::normal(mesh, face));
        let mut indices = HashMap::new();
        let mut emit = |loops: &[usize]| {
            for (j, &a) in loops.iter().enumerate() {
                out.corner_verts.push(face[a]);
                if !flat {
                    let b = loops[(j + 1) % loops.len()];
                    let edge = if (a + 1) % n == b {
                        mesh.corner_edges[start + a]
                    } else {
                        *indices.entry((a.min(b), a.max(b))).or_insert_with(|| {
                            let id = mesh.edges.len() + diagonals.len();
                            diagonals.push([face[a], face[b]]);
                            id as i32
                        })
                    };
                    out.corner_edges.push(edge);
                }
            }
            out.face_offsets.push(out.corner_verts.len() as i32);
            out.material_indices
                .push(mesh.material_indices.get(f).copied().unwrap_or_default());
            out.sharp_face
                .push(mesh.sharp_face.get(f).copied().unwrap_or(false));
            if let Some(normal) = normal {
                normals.push(normal);
            }
        };
        if (5..=128).contains(&n) && n * n * n <= budget {
            budget -= n * n * n;
            if let Some(triangles) = ears(mesh, face) {
                for tri in triangles {
                    emit(&tri);
                }
                continue;
            }
        }
        emit(&(0..n).collect::<Vec<_>>());
    }
    if out.face_count() == mesh.face_count() {
        return;
    }
    if flat {
        mesh.custom_normals = Some(CustomNormals::Float(MeshDomain::Face, normals));
        mesh.edges.clear();
        mesh.sharp_edge.clear();
    } else {
        mesh.edges.extend(diagonals);
        mesh.sharp_edge.resize(mesh.edges.len(), false);
    }
    mesh.corner_edges = out.corner_edges;
    mesh.corner_verts = out.corner_verts;
    mesh.face_offsets = out.face_offsets;
    mesh.material_indices = out.material_indices;
    mesh.sharp_face = out.sharp_face;
}

/// A flat, untextured polygon already has identical normal and material
/// at every corner. Retessellate its indices after lowering so even tiny
/// roundoff between triangles cannot introduce new normal seams.
pub(super) fn flat_caps(mesh: &Mesh, output: &mut super::RenderMesh) {
    if mesh.custom_normals.is_some() || !mesh.uvs.is_empty() || !mesh.colors.is_empty() {
        return;
    }
    let mut offset = 0;
    let mut budget = 4_000_000usize;
    for (f, pair) in mesh.face_offsets.windows(2).enumerate() {
        let face = &mesh.corner_verts[pair[0] as usize..pair[1] as usize];
        let n = face.len();
        if (5..=128).contains(&n) && n * n * n <= budget && mesh.sharp_face.get(f) == Some(&true) {
            budget -= n * n * n;
            if let Some(triangles) = ears(mesh, face) {
                for (out, tri) in output.indices[offset..offset + n - 2]
                    .iter_mut()
                    .zip(triangles)
                {
                    *out = tri.map(|i| face[i] as u32);
                }
            }
        }
        offset += n - 2;
    }
}
