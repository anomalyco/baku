//! Domain boundaries between the polygon planner and mesh modifiers.
use anyhow::{Context, Result, ensure};
use ba_blend::mesh::{CustomNormals, Mesh, MeshDomain};
use glam::Vec3;
use std::collections::HashMap;

/// A generated cage has corner vertices but no edge indices. Reconstruct
/// undirected edges in encounter order, without welding coincident vertices.
pub(super) fn edges(mesh: &mut Mesh) -> Result<()> {
    if mesh.corner_edges.len() == mesh.corner_verts.len() {
        return Ok(());
    }
    ensure!(
        mesh.edges.is_empty() && mesh.corner_edges.is_empty(),
        "incomplete edge domain"
    );
    let mut indices = HashMap::new();
    for pair in mesh.face_offsets.windows(2) {
        let face = &mesh.corner_verts[pair[0] as usize..pair[1] as usize];
        for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
            ensure!(a != b, "collapsed polygon edge");
            let id = indices.entry((a.min(b), a.max(b))).or_insert_with(|| {
                let index = mesh.edges.len() as i32;
                mesh.edges.push([a, b]);
                index
            });
            mesh.corner_edges.push(*id);
        }
    }
    Ok(())
}

/// On an all-edge bevel the planner emits the inset faces first, then
/// `segments` quads per edge and finally the corner patches. At a rebuilt
/// face the bevel normal is that face's normal. On an interior profile row
/// it bisects the two strips. Only interior patch points use the angle-
/// weighted vertex normal. The same normal serves every loop at each point
/// in this domain; don't extend this to partial masks or custom split fans.
pub(super) fn harden(src: &Mesh, mesh: &mut Mesh, segments: usize) -> Result<()> {
    let rebuilt = src.face_count();
    let strips = rebuilt + src.edges.len() * segments;
    ensure!(
        src.edges.len() * 2 == src.corner_verts.len()
            && src.custom_normals.is_none()
            && !src.sharp_edge.contains(&true)
            && strips <= mesh.face_count(),
        "unsupported hardened bevel domain"
    );
    let mut original = vec![None; mesh.positions.len()];
    let mut profile = vec![Vec3::ZERO; mesh.positions.len()];
    let mut interior = vec![Vec3::ZERO; mesh.positions.len()];
    for i in 0..mesh.face_count() {
        let face = mesh.face_verts(i).context("missing bevel face")?;
        let n = face.len();
        let point = |k: usize| Vec3::from(mesh.positions[face[k % n] as usize]);
        let normal = (1..n - 1)
            .map(|k| (point(k) - point(0)).cross(point(k + 1) - point(0)))
            .sum::<Vec3>()
            .try_normalize()
            .context("degenerate bevel face")?;
        for (k, &index) in face.iter().enumerate() {
            let v = index as usize;
            if i < rebuilt {
                ensure!(
                    original[v].replace(normal).is_none(),
                    "partial bevel face mask"
                );
            } else if i < strips {
                profile[v] += normal;
            } else {
                let prev = point(k + n - 1) - point(k);
                let next = point(k + 1) - point(k);
                interior[v] += normal * prev.cross(next).length().atan2(prev.dot(next));
            }
        }
    }
    let values = original
        .into_iter()
        .zip(profile)
        .zip(interior)
        .map(|((face, row), cap)| {
            face.or_else(|| row.try_normalize())
                .or_else(|| cap.try_normalize())
                .map(|v| v.to_array())
                .context("invalid bevel normal")
        })
        .collect::<Result<Vec<_>>>()?;
    mesh.custom_normals = Some(CustomNormals::Float(MeshDomain::Point, values));
    Ok(())
}
