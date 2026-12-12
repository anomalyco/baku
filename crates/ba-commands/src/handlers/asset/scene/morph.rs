//! Shared relative shape key extraction in Blender Z-up object space.

use std::collections::HashMap;

use super::{Result, rna::R};

/// One relative shape key in Blender object space.
pub struct RawMorph {
    pub key: R,
    pub name: String,
    pub weight: f32,
    pub vertex_group: String,
    /// Per-vertex position delta `(shape.co - relative_key.co)` in Blender Z-up space.
    pub delta: Vec<[f32; 3]>,
    /// Per-loop split normal delta `(shape.split_normal - relative_key.split_normal)` in Blender Z-up space.
    pub corner_normals: Vec<[f32; 3]>,
}

fn raw_deltas(shape: &[f32], base: &[f32]) -> Result<Vec<[f32; 3]>> {
    if shape.len() != base.len() {
        return Err("shape key topology differs from its basis".into());
    }
    Ok(shape
        .as_chunks::<3>()
        .0
        .iter()
        .zip(base.as_chunks::<3>().0)
        .map(|(a, b)| [a[0] - b[0], a[1] - b[1], a[2] - b[2]])
        .collect())
}

/// Reads all non-muted relative shape keys from `mesh` in Blender object space,
/// diffing each key against its `relative_key`.
pub fn read_morphs(mesh: R) -> Result<Vec<RawMorph>> {
    let Some(keys) = mesh.opt("shape_keys")? else {
        return Ok(Vec::new());
    };
    if !keys.boolean("use_relative").unwrap_or(true) {
        return Ok(Vec::new());
    }
    let blocks = keys.ptr("key_blocks")?.items()?;
    let Some(&basis) = blocks.first() else {
        return Ok(Vec::new());
    };

    let basis_name = basis.string("name")?;
    let mut coords_by_name: HashMap<String, Vec<f32>> = HashMap::new();
    let mut normals_by_name: HashMap<String, Vec<f32>> = HashMap::new();
    coords_by_name.insert(basis_name.clone(), basis.ptr("points")?.floats("co", 3)?);
    normals_by_name.insert(basis_name.clone(), basis.split_normals()?);

    let mut morphs = Vec::new();
    for &key in &blocks[1..] {
        let name = key.string("name")?;
        let rel_key = key.ptr("relative_key")?;
        let rel_name = rel_key.string("name")?;
        if key.boolean("mute")? || rel_name == name {
            continue;
        }
        if !coords_by_name.contains_key(&rel_name) {
            coords_by_name.insert(rel_name.clone(), rel_key.ptr("points")?.floats("co", 3)?);
            normals_by_name.insert(rel_name.clone(), rel_key.split_normals()?);
        }
        let shape_co = key.ptr("points")?.floats("co", 3)?;
        let shape_no = key.split_normals()?;
        let base_co = &coords_by_name[&rel_name];
        let base_no = &normals_by_name[&rel_name];
        let delta = raw_deltas(&shape_co, base_co)?;
        let corner_normals = raw_deltas(&shape_no, base_no)?;
        coords_by_name.insert(name.clone(), shape_co);
        normals_by_name.insert(name.clone(), shape_no);

        let vertex_group = key.string("vertex_group").unwrap_or_default();
        morphs.push(RawMorph {
            key,
            name,
            weight: key.num("value")?,
            vertex_group,
            delta,
            corner_normals,
        });
    }
    Ok(morphs)
}
