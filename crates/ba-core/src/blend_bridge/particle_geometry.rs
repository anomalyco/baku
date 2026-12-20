//! A particle system emits a second surface, not an edit to the emitter's
//! polygon cage. Merge only after both surfaces are in triangle space.
use super::{Mesh, RenderMesh, geometry};
use anyhow::{Context, Result, ensure};
use ba_blend::Value;
use ba_scene_graph::Id;

pub(super) fn lower(
    modifier: Value<'_>,
    source: &Mesh,
    slots: &[Id],
    remaining: &mut usize,
) -> Result<RenderMesh> {
    ensure!(source.colors.is_empty(), "particle emitter color domain");
    super::charge(
        remaining,
        source.corner_verts.len().max(source.positions.len()),
    )?;
    let strands = ba_blend::strands::particle_paths(modifier, source, remaining)
        .context("unsupported hair system")?;
    let mut mesh = geometry::lower(source, slots.to_vec())?;
    let hair = geometry::lower_owned(strands, slots.to_vec())?;
    let start = u32::try_from(mesh.positions.len())?;
    mesh.positions.extend(hair.positions);
    if mesh.corner_normals {
        for tri in &hair.indices {
            mesh.normals.extend(tri.map(|i| hair.normals[i as usize]));
        }
    } else {
        mesh.normals.extend(hair.normals);
    }
    mesh.indices
        .extend(hair.indices.into_iter().map(|tri| tri.map(|i| i + start)));
    mesh.tri_material.extend(hair.tri_material);
    mesh.tri_flags.extend(hair.tri_flags);
    if !mesh.uv.is_empty() {
        mesh.uv.resize(mesh.indices.len() * 3, [0.; 2]);
    }
    Ok(mesh)
}
