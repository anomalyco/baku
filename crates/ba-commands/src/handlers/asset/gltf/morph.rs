//! Relative shape keys. Blender computes the split normals with the same sharp
//! edges, smooth fans and corner order used by the base mesh.
use super::{R, Result};

pub(super) struct Morph {
    pub key: R,
    pub name: String,
    pub weight: f32,
    pub delta: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
}

fn deltas(shape: Vec<f32>, base: &[f32]) -> Result<Vec<[f32; 3]>> {
    if shape.len() != base.len() {
        return Err("shape key topology differs from its basis".into());
    }
    Ok(shape
        .as_chunks::<3>()
        .0
        .iter()
        .zip(base.as_chunks::<3>().0)
        .map(|(a, b)| [a[0] - b[0], a[2] - b[2], b[1] - a[1]])
        .collect())
}

pub(super) fn read(mesh: R) -> Result<Vec<Morph>> {
    let Some(keys) = mesh.opt("shape_keys")? else {
        return Ok(vec![]);
    };
    let blocks = keys.ptr("key_blocks")?.items()?;
    let Some(basis) = blocks.first() else {
        return Ok(vec![]);
    };
    let base = basis.ptr("points")?.floats("co", 3)?;
    let round_normals = |key: R, normalize: bool| -> Result<Vec<f32>> {
        let mut data = key.split_normals()?;
        for v in data.as_chunks_mut::<3>().0 {
            *v = v.map(|x| (x * 10000.).round_ties_even() / 10000.);
            let n = glam::Vec3::from_array(*v);
            if normalize {
                *v = n.try_normalize().unwrap_or(glam::Vec3::Z).to_array();
            }
        }
        Ok(data)
    };
    let normals = round_normals(*basis, true)?;
    let mut morphs = vec![];
    for &key in &blocks[1..] {
        let name = key.string("name")?;
        if key.boolean("mute")? || key.ptr("relative_key")?.string("name")? == name {
            continue;
        }
        morphs.push(Morph {
            key,
            name,
            weight: key.num("value")?,
            delta: deltas(key.ptr("points")?.floats("co", 3)?, &base)?,
            normals: deltas(round_normals(key, false)?, &normals)?,
        });
    }
    Ok(morphs)
}
