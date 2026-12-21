//! Retain original Cycles strand keys alongside the editor's triangle proxy.
//! The worker selects keys only while the proxy's positions and topology match.
use super::super::geometry::{color_bytes, lower};
use ba_blend::{Blend, Value};
use ba_scene_graph::{Scene, wire};

fn attribute<'a>(cv: Value<'a>, name: &str, ty: i64, count: usize) -> Option<&'a [u8]> {
    let a = cv
        .array("geometry.attribute_storage.dna_attributes")
        .take(1024)
        .find(|v| v.string("name") == name)?;
    if a.int("domain") != 0 || a.int("data_type") != ty || a.int("storage_type") != 0 {
        return None;
    }
    let array = a.follow("data")?;
    if array.ty() != "AttributeArray"
        || array.int("size") != count as i64
        || array.int("is_single") != 0
    {
        return None;
    }
    array.data("data")
}

fn strands(file: &Blend<'_>, cv: Value<'_>, budget: &mut usize) -> Option<Vec<u8>> {
    let n = usize::try_from(
        cv.int("geometry.point_num")
            .max(cv.int("geometry.point_size")),
    )
    .ok()?;
    let count = usize::try_from(
        cv.int("geometry.curve_num")
            .max(cv.int("geometry.curve_size")),
    )
    .ok()?;
    if n < 2 || n > *budget || count == 0 || count > n / 2 {
        return None;
    }
    *budget -= n;
    let offsets = cv.data("geometry.curve_offsets")?.get(..(count + 1) * 4)?;
    let endian = cv.header().endian;
    let indices: Vec<_> = offsets
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| endian.u32(b))
        .collect();
    if indices[0] != 0
        || indices[count] as usize != n
        || indices.windows(2).any(|w| w[1].saturating_sub(w[0]) < 2)
    {
        return None;
    }
    let p = attribute(cv, "position", 7, n)?.get(..n * 12)?;
    let radius = attribute(cv, "radius", 5, n)?.get(..n * 4)?;
    // A `BAHAIR01` record only binds to a proxy mesh emitted by `nonmesh::collect`.
    let proxy = ba_blend::strands::tessellate_with_limit(
        file,
        cv.old(),
        super::super::eval::nonmesh::BUDGET,
    )?;
    let mesh = lower(&proxy, vec![[1; 16]]).ok()?;
    let mut data = b"BAHAIR01".to_vec();
    let pos: Vec<_> = mesh
        .positions
        .iter()
        .flatten()
        .copied()
        .flat_map(color_bytes)
        .collect();
    let tri: Vec<_> = mesh
        .indices
        .iter()
        .flatten()
        .copied()
        .flat_map(u32::to_le_bytes)
        .collect();
    data.extend(wire::slab_hash(
        13,
        7,
        12,
        mesh.positions.len() as u64,
        &pos,
    ));
    data.extend(wire::slab_hash(13, 9, 12, mesh.indices.len() as u64, &tri));
    data.extend((n as u32).to_le_bytes());
    data.extend((count as u32).to_le_bytes());
    for block in [p, radius] {
        for &b in block.as_chunks::<4>().0 {
            let v = f32::from_bits(endian.u32(b));
            if !v.is_finite() || v.abs() > 1e10 || (block.len() == n * 4 && v < 0.) {
                return None;
            }
            data.extend(color_bytes(v));
        }
    }
    data.extend(indices.into_iter().flat_map(u32::to_le_bytes));
    Some(data)
}

pub(super) fn stage(file: &Blend<'_>, scene: &mut Scene) {
    let mut budget = 500_000;
    for cv in file.ids("CV").take(64) {
        if scene.assets.0.len() >= 256 {
            break;
        }
        if let Some(bytes) = strands(file, cv, &mut budget) {
            let h = wire::slab_hash(13, 1, 1, bytes.len() as u64, &bytes);
            scene
                .assets
                .0
                .entry(h[..16].try_into().unwrap())
                .or_insert(bytes);
        }
    }
}
