//! Legacy `MVert` can include a packed normal between `co` and the flags.
//! Read and patch the same owner-scoped SDNA field; using a 16-byte stride
//! on those records reinterprets flags as positions from vertex 1 onward.
use anyhow::{Context, Result, ensure};
use ba_blend::{Blend, mesh::Mesh};

fn records(blend: &Blend<'_>, mesh: u64, count: usize) -> Result<Option<(u64, usize, usize)>> {
    let dna = blend.dna();
    let Some(sdna) = dna.find("MVert") else {
        return Ok(None);
    };
    let stride = dna.structure(sdna).unwrap().size;
    if stride != 20 || count == 0 {
        return Ok(None);
    }
    let id = blend.get(mesh).context("missing mesh")?;
    // Prefer the modern position source when both are populated.
    let layers = || id.array("vert_data.layers").chain(id.array("vdata.layers"));
    if id.int("attribute_storage.dna_attributes_num") > 0
        || layers().any(|l| l.int("type") == 48 && l.string("name") == "position")
    {
        return Ok(None);
    }
    let first = layers()
        .find(|layer| layer.int("type") == 0)
        .and_then(|layer| layer.array("data").next())
        .or_else(|| id.array("mvert").next());
    let Some(first) = first.filter(|v| v.ty() == "MVert") else {
        return Ok(None);
    };
    let co = dna.field(sdna, "co").context("missing MVert.co")?;
    ensure!(
        !co.pointer && co.size == 12 && co.count == 3 && dna.type_name(co.ty) == "float",
        "invalid MVert.co"
    );
    let block = id.block(first.old()).context("missing MVert array")?;
    ensure!(
        block.count == count && stride.checked_mul(count) == Some(block.len),
        "invalid MVert array"
    );
    Ok(Some((first.old(), stride, co.offset)))
}

pub(super) fn restore(blend: &Blend<'_>, mesh: &mut Mesh) -> Result<()> {
    let Some((addr, stride, offset)) = records(blend, mesh.old, mesh.positions.len())? else {
        return Ok(());
    };
    let block = blend.get(mesh.old).unwrap().block(addr).unwrap();
    let endian = blend.header().endian;
    let mut changed = false;
    for (p, bytes) in mesh
        .positions
        .iter_mut()
        .zip(blend.payload(block).chunks_exact(stride))
    {
        let co = std::array::from_fn(|i| {
            let start = offset + 4 * i;
            endian.f32(bytes[start..start + 4].try_into().unwrap())
        });
        changed |= *p != co;
        *p = co;
    }
    if changed {
        // Recompute angle-weighted normals from the restored coordinates.
        mesh.normals.clear();
    }
    Ok(())
}

pub(super) fn set_positions(
    blend: &mut Blend<'_>,
    mesh: u64,
    positions: &[[f32; 3]],
) -> Result<()> {
    if let Some((addr, stride, offset)) = records(blend, mesh, positions.len())? {
        for (i, p) in positions.iter().enumerate() {
            blend.patch_in(mesh, addr, i * stride + offset, p)?;
        }
    } else {
        blend.set_positions(mesh, positions)?;
    }
    Ok(())
}
