//! Keep author polygons for bpy and Blender; BSG1 continues to consume
//! triangles. A bevel sees the cube's twelve edges, never its face diagonals.
use crate::{Document, Geometry, studio::named};
use anyhow::{Context, Result, ensure};
use ba_geonodes_gpu::{Bevel, Engine, Mesh, Topology, Vec3};
use serde_json::{Value, json};
use std::collections::HashSet;

pub(crate) fn faces(doc: &Document, name: &str) -> Result<Option<Vec<Vec<u32>>>> {
    let Some(s) = named(&doc.studio["objects"], name) else {
        return Ok(None);
    };
    let Some(value) = s.get("faces").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let faces: Vec<Vec<u32>> = serde_json::from_value(value.clone())?;
    let mesh = &doc
        .meshes
        .iter()
        .find(|m| m.name == name)
        .context("missing polygon mesh")?
        .geometry;
    ensure!(
        faces.iter().all(
            |face| face.len() >= 3 && face.iter().all(|&i| (i as usize) < mesh.positions.len())
        ),
        "invalid polygon index"
    );
    ensure!(
        faces.iter().map(|f| f.len() - 2).sum::<usize>() == mesh.indices.len(),
        "polygon and triangle counts diverged"
    );
    Ok(Some(faces))
}

pub(crate) fn edge_count(faces: &[Vec<u32>]) -> usize {
    let mut edges = HashSet::new();
    for f in faces {
        for (&a, &b) in f.iter().zip(f.iter().cycle().skip(1)) {
            edges.insert((a.min(b), a.max(b)));
        }
    }
    edges.len()
}

pub(crate) fn bevel(doc: &mut Document, name: &str, m: &Value) -> Result<Option<Value>> {
    let Some(faces) = faces(doc, name)? else {
        return Ok(None);
    };
    if m["affect"] != "EDGES" || m["limit_method"] != "ANGLE" {
        return Err(crate::fallback("BEVEL: unsupported selection mode"));
    }
    let width = m["width"].as_f64().context("bevel width")? as f32;
    let segments = u32::try_from(m["segments"].as_u64().context("bevel segments")?)?;
    ensure!(
        (1..=64).contains(&segments) && width.is_finite() && width > 0.,
        "invalid bevel settings"
    );
    let mut topology = Topology::default();
    for f in &faces {
        topology.push(f);
    }
    ensure!(
        topology.indices.len() * (segments as usize + 1) <= 2_000_000,
        "bevel too large"
    );
    let object = doc
        .meshes
        .iter_mut()
        .find(|o| o.name == name)
        .context("missing mesh")?;
    let vertices = object
        .geometry
        .positions
        .iter()
        .copied()
        .map(Vec3::from_array)
        .collect::<Vec<_>>();
    let engine = Engine::auto();
    let mesh = Mesh::new(&engine, &vertices, topology, &[])?;
    let beveled = Bevel::edges(width, segments).apply(&engine, &mesh)?;
    let positions = engine
        .download(&beveled.positions)?
        .iter()
        .map(|v| v.truncate().to_array())
        .collect();
    let mut indices = Vec::new();
    let mut polygons = Vec::new();
    for f in beveled.topology.faces() {
        for pair in f[1..].windows(2) {
            indices.push([f[0], pair[0], pair[1]]);
        }
        polygons.push(f.to_vec());
    }
    object.geometry = Geometry { positions, indices };
    Ok(Some(json!({"faces":polygons})))
}
pub(crate) const CUBE: [[u32; 4]; 6] = [
    [0, 3, 2, 1],
    [4, 5, 6, 7],
    [0, 1, 5, 4],
    [1, 2, 6, 5],
    [2, 3, 7, 6],
    [3, 0, 4, 7],
];
