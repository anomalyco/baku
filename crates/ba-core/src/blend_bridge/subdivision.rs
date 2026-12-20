//! The subdivision planner returns a refined control cage. Blender's default
//! Catmull-Clark modifier samples the *limit* surface at those vertices.
//! After the first subdivision all faces are quads, so the limit masks use
//! only the one-ring, even at extraordinary vertices.
use anyhow::{Result, ensure};
use ba_blend::mesh::Mesh;
use ba_geonodes_gpu::{Engine, Mesh as Cage};
use glam::Vec3;
use std::collections::HashMap;

#[derive(Default, Clone, Copy)]
struct Ring {
    valence: u32,
    neighbors: Vec3,
    diagonal: Vec3,
    boundary: Vec3,
    ends: u32,
}

pub(super) fn project(engine: &Engine, mesh: &mut Cage) -> Result<()> {
    let positions = mesh.positions.cpu()?;
    let mut rings = vec![Ring::default(); positions.len()];
    let mut open = HashMap::new();
    for face in mesh.topology.faces() {
        ensure!(face.len() == 4, "invalid subdivision quad");
        for i in 0..4 {
            let a = face[i];
            let b = face[(i + 1) % 4];
            let r = &mut rings[a as usize];
            r.valence += 1;
            r.neighbors += positions[b as usize].truncate();
            r.diagonal += positions[face[(i + 2) % 4] as usize].truncate();
            if open.remove(&(b, a)).is_none() && open.insert((a, b), ()).is_some() {
                // No unambiguous limit on this non-manifold cage. Retain
                // the planner's complete, finite refinement.
                return Ok(());
            }
        }
    }
    for ((a, b), ()) in open {
        for (v, w) in [(a, b), (b, a)] {
            rings[v as usize].ends += 1;
            rings[v as usize].boundary += positions[w as usize].truncate();
        }
    }
    let mut result = Vec::with_capacity(positions.len());
    for (p, r) in positions.iter().zip(rings) {
        let p = p.truncate();
        let n = r.valence as f32;
        let point = match r.ends {
            0 if r.valence >= 3 => (p * (n * n) + 4. * r.neighbors + r.diagonal) / (n * (n + 5.)),
            2 => (4. * p + r.boundary) / 6.,
            _ => p,
        };
        ensure!(point.is_finite(), "non-finite subdivision limit");
        result.push(point.extend(1.));
    }
    *mesh = mesh.with_positions(engine, engine.upload(&result)?)?;
    Ok(())
}

// The evaluator numbers new edge points in first-loop order, while
// Blender uses the original Mesh edge domain. Only reindex a single
// refinement of the original cage. Corner-domain attributes don't move.
pub(super) fn restore_order(original: &Mesh, output: &mut Mesh) {
    let first = original.positions.len();
    if original.corner_edges.len() != original.corner_verts.len()
        || first + original.edges.len() + original.face_count() != output.positions.len()
    {
        return;
    }
    let mut seen = vec![false; original.edges.len()];
    let mut indices = Vec::with_capacity(original.edges.len());
    for &edge in &original.corner_edges {
        let Some(used) = seen.get_mut(edge as usize) else {
            return;
        };
        if !*used {
            *used = true;
            indices.push(first + edge as usize);
        }
    }
    if indices.len() != original.edges.len() {
        return;
    }
    let old = output.positions[first..first + indices.len()].to_vec();
    for (&dest, p) in indices.iter().zip(old) {
        output.positions[dest] = p;
    }
    for v in &mut output.corner_verts {
        if let Some(&index) = (*v as usize)
            .checked_sub(first)
            .and_then(|i| indices.get(i))
        {
            *v = index as i32;
        }
    }
}
