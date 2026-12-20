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

/// A non-welded Array preserves the disk order of each authored copy.
/// Recover that order for the adjacent corner planner, using the actual
/// transformed positions rather than recomputing the offset accumulation.
pub(super) fn array_source(mesh: &Mesh, cage: &super::Cage, copies: usize) -> Option<Mesh> {
    let n = mesh.positions.len();
    if n == 0
        || n.checked_mul(copies)? != cage.vertex_count()
        || mesh.edges.len().checked_mul(2)? != 3 * n
        || mesh.corner_verts.len() != 3 * n
        || cage.topology.indices.len() != 3 * cage.vertex_count()
    {
        return None;
    }
    let mut edges = Vec::with_capacity(mesh.edges.len() * copies);
    for i in 0..copies {
        let start = i32::try_from(n * i).ok()?;
        for &[a, b] in &mesh.edges {
            edges.push([start.checked_add(a)?, start.checked_add(b)?]);
        }
    }
    Some(Mesh {
        positions: cage
            .positions
            .cpu()
            .ok()?
            .iter()
            .map(|p| p.truncate().to_array())
            .collect(),
        face_offsets: cage
            .topology
            .face_offsets
            .iter()
            .map(|&i| i as i32)
            .collect(),
        corner_verts: cage.topology.indices.iter().map(|&i| i as i32).collect(),
        edges,
        ..Default::default()
    })
}

/// The Only Smooth mode has no rest/bind correction. Each iteration reads
/// the preceding complete position stream and accumulates undirected edge
/// deltas, resetting both the delta and length sum between iterations.
pub(super) fn corrective(
    raw: ba_blend::Value<'_>,
    mesh: &mut Mesh,
    remaining: &mut usize,
) -> Result<()> {
    ensure!(
        raw.ty() == "CorrectiveSmoothModifierData"
            && raw.int("flag") == 2
            && raw.string("defgrp_name").is_empty()
            && matches!(raw.int("smooth_type"), 0 | 1),
        "unsupported corrective smooth binding"
    );
    let weighted = raw.int("smooth_type") == 1;
    let iterations = usize::try_from(raw.int("repeat"))?;
    let factor = raw.float("lambda");
    ensure!(
        iterations <= 1000 && factor.is_finite(),
        "invalid corrective smooth settings"
    );
    edges(mesh)?;
    let n = mesh.positions.len();
    super::charge(
        remaining,
        iterations.saturating_mul(n.max(mesh.edges.len())),
    )?;
    let mut degree = vec![0f32; n];
    for &[a, b] in &mesh.edges {
        for v in [a, b] {
            *degree.get_mut(v as usize).context("bad smooth edge")? += 1.;
        }
    }
    let mut delta = vec![glam::Vec4::ZERO; n];
    for _ in 0..iterations {
        for &[a, b] in &mesh.edges {
            let (a, b) = (a as usize, b as usize);
            let diff = Vec3::from(mesh.positions[b]) - Vec3::from(mesh.positions[a]);
            let weight = if weighted { diff.length() } else { 1. };
            let d = diff * weight;
            delta[a] += d.extend(weight);
            delta[b] += (-d).extend(weight);
        }
        for ((p, &count), sum) in mesh.positions.iter_mut().zip(&degree).zip(&mut delta) {
            let divisor = if weighted { count * sum.w } else { count };
            if divisor > 10. * f32::EPSILON {
                let weight = if weighted {
                    2. * factor / divisor
                } else {
                    factor * divisor.recip()
                };
                let q = Vec3::from(*p) + sum.truncate() * weight;
                ensure!(q.is_finite(), "non-finite smoothing result");
                *p = q.to_array();
            }
            *sum = glam::Vec4::ZERO;
        }
    }
    mesh.normals.clear();
    Ok(())
}
