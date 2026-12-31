//! Replace one Blender 5.3 Mesh's topology in place inside an existing sidecar.
//!
//! `ba_blend` edits fixed-size payloads in place, which cannot change vertex,
//! edge, corner or face counts. The replacement geometry is encoded by the
//! public [`ba_data_abi::blend::writer::Scene`] writer, then its Mesh DATA group is
//! transplanted into the original file with fresh addresses and remapped SDNA
//! block indexes. Every unrelated block and ID remains byte-for-byte intact.
//!
//! Supported limits: uncompressed 64-bit little-endian 5.3 files whose SDNA
//! structure layouts for the transplanted Mesh/Attribute records match the
//! writer's 5.3 schema. Non-writer attributes in the mesh's AttributeStorage
//! are replaced by the new core/UV/material attributes; original non-attribute
//! mesh blocks (material slots, active UV strings, vertex groups, etc.) and
//! scalar fields such as `smoothresh` are preserved. Extra non-topology
//! AttributeStorage layers (for example colours or custom normals) are not
//! carried across a topology change.

use anyhow::{Context, Result, anyhow, bail, ensure};
use ba_data_abi::blend::{Blend, Block, Compression, Dna, Endian, Header, writer};
use ba_data_abi::scene_graph::MeshView;
use std::collections::{HashMap, HashSet};

/// Replace the Mesh ID at address `old` with topology from `mesh`.
///
/// `bytes` is an uncompressed blend file. The Mesh ID keeps its address,
/// name, non-topology fields, and material slot pointer array.
pub(super) fn replace(bytes: Vec<u8>, old: u64, mesh: &MeshView<'_>) -> Result<Vec<u8>> {
    let original = Blend::parse(&bytes).context("parse blend sidecar")?;
    let header = original.header();
    ensure!(
        header.pointer_size == 8 && header.endian == Endian::Little,
        "topology replacement requires a 64-bit little-endian 5.3 blend"
    );
    let dna = original.dna();
    let mesh_sdna = dna.find("Mesh").context("sidecar DNA has no Mesh")?;
    let mesh_size = dna
        .structure(mesh_sdna)
        .context("sidecar DNA has no Mesh structure")?
        .size;

    let me_value = original.get(old).context("missing mesh ID block")?;
    ensure!(me_value.ty() == "Mesh", "block at {old:#x} is not a Mesh");
    let me_idx = original
        .blocks()
        .iter()
        .position(|b| b.code == *b"ME\0\0" && b.old == old)
        .context("mesh block not found")?;
    let me_block = original.blocks()[me_idx];
    ensure!(
        me_block.sdna == mesh_sdna && me_block.count == 1 && me_block.len == mesh_size,
        "unexpected Mesh record layout"
    );

    let mut group_end = me_idx + 1;
    while group_end < original.blocks().len() && original.blocks()[group_end].code == *b"DATA" {
        group_end += 1;
    }
    let old_group = &original.blocks()[me_idx + 1..group_end];

    let original_totcol = usize::try_from(me_value.int("totcol")).unwrap_or(0);
    let original_mat = me_value.ptr("mat");
    if original_mat != 0 {
        ensure!(
            old_group.iter().any(|b| b.old == original_mat),
            "mesh material slot array is not owned by the mesh"
        );
    }
    let original_active = me_value.ptr("active_uv_map_attribute");
    let original_active_name = me_value.string("active_uv_map_attribute").to_owned();
    let original_default = me_value.ptr("default_uv_map_attribute");
    let original_default_name = me_value.string("default_uv_map_attribute").to_owned();
    let original_active_ok = original_active != 0
        && old_group.iter().any(|b| b.old == original_active)
        && !original_active_name.is_empty()
        && !original_active_name.contains('\0');

    // Local BSG1 slots map onto the existing Blender material slot pointers.
    // Extra graph slots without a pointer reuse the last existing slot; a mesh
    // with no slots at all can still carry writer attribute index zero.
    let highest = original_totcol.saturating_sub(1);
    let slot_map = (0..mesh.slots.len())
        .map(|index| i32::try_from(index.min(highest)))
        .collect::<std::result::Result<Vec<_>, _>>()
        .context("material slot index overflow")?;
    let geometry = super::geometry::fresh(mesh, &slot_map)?;

    let material_count = match geometry.material_indices.iter().copied().max() {
        Some(max) => usize::try_from(max)
            .context("material index overflow")?
            .checked_add(1)
            .context("material slot count overflow")?,
        None => 0,
    };
    let donor_bytes = writer::Scene {
        materials: (0..material_count)
            .map(|index| writer::Shader {
                name: format!("Slot{index}"),
                ..Default::default()
            })
            .collect(),
        meshes: vec![writer::MeshObject {
            name: "Mesh".into(),
            geometry,
            ..Default::default()
        }],
        ..Default::default()
    }
    .encode(Compression::Raw)
    .context("encode donor mesh geometry")?;

    let donor = Blend::parse(&donor_bytes).context("parse donor mesh geometry")?;
    let donor_header = donor.header();
    ensure!(
        donor_header.pointer_size == 8
            && donor_header.endian == Endian::Little
            && donor_header.version == header.version,
        "donor mesh format differs from sidecar"
    );
    let mut donor_ids = donor.ids("ME");
    let donor_me = donor_ids.next().context("donor has no Mesh")?;
    ensure!(donor_ids.next().is_none(), "donor has multiple meshes");
    let donor_me_idx = donor
        .blocks()
        .iter()
        .position(|b| b.code == *b"ME\0\0" && b.old == donor_me.old())
        .context("donor mesh block not found")?;
    let mut donor_end = donor_me_idx + 1;
    while donor_end < donor.blocks().len() && donor.blocks()[donor_end].code == *b"DATA" {
        donor_end += 1;
    }
    let donor_group = &donor.blocks()[donor_me_idx + 1..donor_end];
    let donor_mat = donor_me.ptr("mat");

    // Find the writer's UVMap attribute name block so it can keep a custom
    // active UV layer name from the original mesh when one exists.
    let donor_uv_name = donor_me
        .array("attribute_storage.dna_attributes")
        .find(|attr| {
            attr.string("name") == "UVMap" && attr.int("data_type") == 6 && attr.int("domain") == 3
        })
        .map(|attr| attr.ptr("name"));
    let keep_original_uv = original_active_ok && donor_uv_name.is_some();

    // Which original Mesh DATA blocks are obsolete? Only topology pointers
    // and the old AttributeStorage graph plus replaced UV name strings. All
    // other owned DATA blocks keep their exact original bytes and addresses.
    let mut superseded = HashSet::new();
    let old_poly = me_value.ptr("poly_offset_indices");
    if old_poly != 0 {
        superseded.insert(old_poly);
    }
    let old_attrs = me_value.ptr("attribute_storage.dna_attributes");
    let old_attr_count =
        usize::try_from(me_value.int("attribute_storage.dna_attributes_num")).unwrap_or(0);
    if old_attrs != 0 {
        superseded.insert(old_attrs);
        for attr in me_value
            .array("attribute_storage.dna_attributes")
            .take(old_attr_count)
        {
            let name = attr.ptr("name");
            if name != 0 {
                superseded.insert(name);
            }
            let data = attr.ptr("data");
            if data != 0 {
                superseded.insert(data);
                if let Some(array) = attr.get(data) {
                    let values = array.ptr("data");
                    if values != 0 {
                        superseded.insert(values);
                    }
                } else if let Some(block) = old_group.iter().find(|b| b.old == data)
                    && block.len >= header.pointer_size
                {
                    let mut raw = [0u8; 8];
                    raw.copy_from_slice(&original.payload(block)[..8]);
                    let values = header.endian.u64(raw);
                    if values != 0 && old_group.iter().any(|b| b.old == values) {
                        superseded.insert(values);
                    }
                }
            }
        }
    }
    if !keep_original_uv {
        for address in [original_active, original_default] {
            if address != 0 && address != original_mat && old_group.iter().any(|b| b.old == address)
            {
                superseded.insert(address);
            }
        }
    } else {
        superseded.remove(&original_active);
        if old_group.iter().any(|b| b.old == original_default) {
            superseded.remove(&original_default);
        }
    }

    // Allocate addresses above every existing address, avoiding all block
    // addresses and never reusing an address from the removed mesh group.
    let mut used: HashSet<u64> = original
        .blocks()
        .iter()
        .map(|b| b.old)
        .filter(|&address| address != 0)
        .collect();
    let max_used = used.iter().copied().max().unwrap_or(0);
    let mut next_address = if max_used <= u64::MAX - 0x10000 {
        max_used.saturating_add(16).max(0x1000)
    } else {
        0x1000_0000_0000_0000
    };

    let mut donor_to_new = HashMap::new();
    for block in donor_group {
        if donor_mat != 0 && block.old == donor_mat {
            continue;
        }
        ensure!(
            !donor_to_new.contains_key(&block.old),
            "duplicate donor DATA address"
        );
        let address = allocate(&mut used, &mut next_address)?;
        donor_to_new.insert(block.old, address);
    }
    ensure!(
        donor_mat == 0 || !donor_to_new.contains_key(&donor_mat),
        "donor material block was not skipped"
    );

    // Transplant donor DATA blocks, remapping typed SDNA indexes to the
    // original DNA and rewriting every pointer to its fresh address.
    let mut new_blocks = Vec::with_capacity(donor_group.len());
    for block in donor_group {
        if donor_mat != 0 && block.old == donor_mat {
            continue;
        }
        let new_old = *donor_to_new
            .get(&block.old)
            .context("missing donor address mapping")?;
        let mut payload = donor.payload(block).to_vec();
        let target_sdna = if block.sdna == 0 {
            if keep_original_uv && donor_uv_name == Some(block.old) && block.code == *b"DATA" {
                let mut alias = original_active_name.as_bytes().to_vec();
                alias.push(0);
                payload = alias;
            }
            0
        } else {
            let source = donor
                .dna()
                .structure(block.sdna)
                .context("donor block has invalid SDNA index")?;
            let target_index = dna
                .find(&source.name)
                .with_context(|| format!("sidecar DNA has no {} structure", source.name))?;
            ensure_compatible(donor.dna(), block.sdna, dna, target_index)?;
            let target = dna
                .structure(target_index)
                .context("sidecar structure missing")?;
            ensure!(
                target.size.checked_mul(block.count) == Some(payload.len()),
                "transplanted record size mismatch"
            );
            for record in 0..block.count {
                let base = record
                    .checked_mul(target.size)
                    .context("record offset overflow")?;
                for field in &target.fields {
                    if !field.pointer {
                        continue;
                    }
                    let width = header.pointer_size;
                    for element in 0..field.count {
                        let offset = base
                            .checked_add(field.offset)
                            .and_then(|v| v.checked_add(element * width))
                            .context("pointer offset overflow")?;
                        let end = offset.checked_add(width).context("pointer end overflow")?;
                        let mut raw = [0u8; 8];
                        raw.copy_from_slice(&payload[offset..end]);
                        let donor_address = header.endian.u64(raw);
                        if donor_address == 0 {
                            continue;
                        }
                        let mapped = *donor_to_new.get(&donor_address).with_context(|| {
                            anyhow!("donor pointer {donor_address:#x} leaves mesh data")
                        })?;
                        payload[offset..end].copy_from_slice(&mapped.to_le_bytes());
                    }
                }
            }
            target_index
        };
        let encoded = Block {
            code: block.code,
            old: new_old,
            sdna: target_sdna,
            count: block.count,
            len: payload.len(),
            start: 0,
        }
        .encode(header)
        .context("encode transplanted block header")?;
        let mut bytes = encoded;
        bytes.extend_from_slice(&payload);
        new_blocks.push(bytes);
    }

    // Merge only the topology fields of the donor Mesh record into the
    // original record, preserving ID fields, material slots, UV names and all
    // non-topology mesh fields (including smoothresh and legacy metadata).
    let mut me_payload = original.payload(&me_block).to_vec();
    for field in ["totvert", "totedge", "totpoly", "totloop"] {
        set_int(
            &mut me_payload,
            dna,
            mesh_sdna,
            field,
            donor_me.int(field),
            header,
        )?;
    }
    let donor_poly = donor_me.ptr("poly_offset_indices");
    set_ptr(
        &mut me_payload,
        dna,
        mesh_sdna,
        "poly_offset_indices",
        map_donor(donor_poly, &donor_to_new)?,
        header,
    )?;
    let donor_attrs_ptr = donor_me.ptr("attribute_storage.dna_attributes");
    set_ptr(
        &mut me_payload,
        dna,
        mesh_sdna,
        "attribute_storage.dna_attributes",
        map_donor(donor_attrs_ptr, &donor_to_new)?,
        header,
    )?;
    set_int(
        &mut me_payload,
        dna,
        mesh_sdna,
        "attribute_storage.dna_attributes_num",
        donor_me.int("attribute_storage.dna_attributes_num"),
        header,
    )?;
    if keep_original_uv {
        // Active layer keeps the original pointer; default follows the active
        // name when the original default named a different layer.
        if original_default == 0
            || original_default_name != original_active_name
            || !old_group.iter().any(|b| b.old == original_default)
        {
            set_ptr(
                &mut me_payload,
                dna,
                mesh_sdna,
                "default_uv_map_attribute",
                original_active,
                header,
            )?;
        }
    } else {
        let active = map_donor(donor_me.ptr("active_uv_map_attribute"), &donor_to_new)?;
        let default = map_donor(donor_me.ptr("default_uv_map_attribute"), &donor_to_new)?;
        set_ptr(
            &mut me_payload,
            dna,
            mesh_sdna,
            "active_uv_map_attribute",
            active,
            header,
        )?;
        set_ptr(
            &mut me_payload,
            dna,
            mesh_sdna,
            "default_uv_map_attribute",
            default,
            header,
        )?;
    }

    let me_header = Block {
        code: me_block.code,
        old,
        sdna: mesh_sdna,
        count: me_block.count,
        len: me_payload.len(),
        start: 0,
    }
    .encode(header)
    .context("encode Mesh block header")?;

    let header_len = header.len_bytes();
    let mut out = Vec::with_capacity(bytes.len() + new_blocks.iter().map(Vec::len).sum::<usize>());
    out.extend_from_slice(&bytes[..header_len]);
    for (index, block) in original.blocks().iter().enumerate() {
        if index == me_idx {
            out.extend_from_slice(&me_header);
            out.extend_from_slice(&me_payload);
            for encoded in &new_blocks {
                out.extend_from_slice(encoded);
            }
            for block in old_group {
                if !superseded.contains(&block.old) {
                    let start = block.start - header.block_size();
                    out.extend_from_slice(&bytes[start..block.start + block.len]);
                }
            }
        } else if index > me_idx && index < group_end {
            continue;
        } else {
            let start = block.start - header.block_size();
            out.extend_from_slice(&bytes[start..block.start + block.len]);
        }
    }

    // Re-index once to prove the result has no duplicate IDs, orphan DATA or
    // broken block boundaries before returning it to the caller.
    Blend::parse(&out).context("replacement produced an invalid blend")?;
    Ok(out)
}

fn allocate(used: &mut HashSet<u64>, next: &mut u64) -> Result<u64> {
    loop {
        let address = *next;
        ensure!(
            address != 0 && address <= u64::MAX - 16,
            "blend address space exhausted"
        );
        *next = address + 16;
        if used.insert(address) {
            return Ok(address);
        }
    }
}

fn map_donor(address: u64, map: &HashMap<u64, u64>) -> Result<u64> {
    if address == 0 {
        return Ok(0);
    }
    map.get(&address)
        .copied()
        .ok_or_else(|| anyhow!("donor pointer {address:#x} leaves mesh data"))
}

fn ensure_compatible(
    donor: &Dna,
    donor_index: usize,
    target: &Dna,
    target_index: usize,
) -> Result<()> {
    let a = donor
        .structure(donor_index)
        .context("missing donor structure")?;
    let b = target
        .structure(target_index)
        .context("missing target structure")?;
    ensure!(
        a.size == b.size && a.fields.len() == b.fields.len(),
        "incompatible SDNA layout for {}",
        a.name
    );
    for (left, right) in a.fields.iter().zip(&b.fields) {
        ensure!(
            left.offset == right.offset
                && left.size == right.size
                && left.count == right.count
                && left.pointer == right.pointer
                && donor.field_name(left) == target.field_name(right)
                && donor.type_name(left.ty) == target.type_name(right.ty),
            "incompatible SDNA field layout for {}",
            a.name
        );
    }
    Ok(())
}

fn resolve_field(dna: &Dna, sdna: usize, path: &str) -> Result<(usize, ba_data_abi::blend::dna::Field)> {
    let mut index = sdna;
    let mut offset = 0usize;
    let parts: Vec<&str> = path.split('.').collect();
    for (position, part) in parts.iter().enumerate() {
        let field = dna
            .field(index, part)
            .copied()
            .ok_or_else(|| anyhow!("missing DNA field {path}"))?;
        offset = offset
            .checked_add(field.offset)
            .context("field offset overflow")?;
        if position + 1 == parts.len() {
            return Ok((offset, field));
        }
        ensure!(!field.pointer, "pointer in inline field path {path}");
        index = dna
            .find(dna.type_name(field.ty))
            .ok_or_else(|| anyhow!("field {part} is not an inline struct"))?;
    }
    bail!("empty DNA field path")
}

fn set_ptr(
    payload: &mut [u8],
    dna: &Dna,
    sdna: usize,
    path: &str,
    value: u64,
    header: Header,
) -> Result<()> {
    let (offset, field) = resolve_field(dna, sdna, path)?;
    ensure!(
        field.pointer && field.count == 1 && field.size == header.pointer_size,
        "field {path} is not a scalar pointer"
    );
    let raw = match header.endian {
        Endian::Little => value.to_le_bytes(),
        Endian::Big => value.to_be_bytes(),
    };
    payload[offset..offset + field.size].copy_from_slice(&raw);
    Ok(())
}

fn set_int(
    payload: &mut [u8],
    dna: &Dna,
    sdna: usize,
    path: &str,
    value: i64,
    header: Header,
) -> Result<()> {
    let (offset, field) = resolve_field(dna, sdna, path)?;
    ensure!(
        !field.pointer && field.count == 1 && matches!(field.size, 1 | 2 | 4 | 8),
        "field {path} is not a scalar integer"
    );
    let raw = match header.endian {
        Endian::Little => value.to_le_bytes(),
        Endian::Big => value.to_be_bytes(),
    };
    payload[offset..offset + field.size].copy_from_slice(&raw[..field.size]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_data_abi::blend::Value;
    use ba_data_abi::blend::writer::{Geometry, MeshObject, Scene, Shader};
    use ba_data_abi::scene_graph::{Id, MeshRecord, NULL};

    fn encode3(values: &[[f32; 3]]) -> Vec<[u8; 12]> {
        values
            .iter()
            .map(|value| {
                let mut bytes = [0u8; 12];
                for (chunk, number) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(value) {
                    *chunk = number.to_le_bytes();
                }
                bytes
            })
            .collect()
    }

    fn encode2(values: &[[f32; 2]]) -> Vec<[u8; 8]> {
        values
            .iter()
            .map(|value| {
                let mut bytes = [0u8; 8];
                for (chunk, number) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(value) {
                    *chunk = number.to_le_bytes();
                }
                bytes
            })
            .collect()
    }

    fn encode_indices(values: &[[u32; 3]]) -> Vec<[u8; 12]> {
        values
            .iter()
            .map(|value| {
                let mut bytes = [0u8; 12];
                for (chunk, number) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(value) {
                    *chunk = number.to_le_bytes();
                }
                bytes
            })
            .collect()
    }

    fn encode_materials(values: &[u32]) -> Vec<[u8; 4]> {
        values.iter().map(|value| value.to_le_bytes()).collect()
    }

    fn fixture() -> Vec<u8> {
        Scene {
            materials: vec![
                Shader {
                    name: "Red".into(),
                    base_color: [1., 0., 0., 1.],
                    ..Default::default()
                },
                Shader {
                    name: "Blue".into(),
                    ..Default::default()
                },
            ],
            meshes: vec![MeshObject {
                name: "Panel".into(),
                geometry: Geometry {
                    positions: vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
                    face_offsets: vec![0, 3, 6],
                    corner_verts: vec![0, 1, 2, 0, 2, 3],
                    uvs: vec![[0., 0.], [1., 0.], [1., 1.], [0., 0.], [1., 1.], [0., 1.]],
                    material_indices: vec![0, 1],
                    ..Default::default()
                },
                ..Default::default()
            }],
            ..Default::default()
        }
        .encode(Compression::Raw)
        .unwrap()
    }

    fn raw_blocks(bytes: &[u8]) -> Vec<&[u8]> {
        let blend = Blend::parse(bytes).unwrap();
        let size = blend.header().block_size();
        blend
            .blocks()
            .iter()
            .map(|block| &bytes[block.start - size..block.start + block.len])
            .collect()
    }

    fn without_mesh_group<'a>(bytes: &'a [u8], blocks: &[&'a [u8]]) -> Vec<&'a [u8]> {
        let blend = Blend::parse(bytes).unwrap();
        let me = blend
            .blocks()
            .iter()
            .position(|b| b.code == *b"ME\0\0")
            .unwrap();
        let mut end = me + 1;
        while end < blend.blocks().len() && blend.blocks()[end].code == *b"DATA" {
            end += 1;
        }
        blocks
            .iter()
            .enumerate()
            .filter(|(index, _)| *index != me && !(*index > me && *index < end))
            .map(|(_, block)| *block)
            .collect()
    }

    #[test]
    fn replaces_topology_preserving_materials_uv_smooth_and_unrelated_blocks() {
        let original = fixture();
        let parsed = Blend::parse(&original).unwrap();
        let original_blocks = raw_blocks(&original);
        let outside = without_mesh_group(&original, &original_blocks);
        let dna_block = parsed.blocks().iter().find(|b| b.code == *b"DNA1").unwrap();
        let dna_payload = parsed.payload(dna_block).to_vec();
        let mesh_id = parsed.ids("ME").next().unwrap();
        let old = mesh_id.old();
        let original_mat = mesh_id.ptr("mat");
        let original_mat_bytes = parsed.payload(parsed.block(original_mat).unwrap()).to_vec();
        let original_totcol = mesh_id.int("totcol");
        let material_ids: Vec<_> = parsed.ids("MA").map(Value::old).collect();
        let object_data: Vec<_> = parsed.ids("OB").map(|o| o.ptr("data")).collect();

        let id_a: Id = [1; 16];
        let id_b: Id = [2; 16];
        let slots = [id_a, id_b];
        let positions = encode3(&[
            [-1., -1., 0.],
            [1., -1., 0.],
            [1., 1., 0.],
            [-1., 1., 0.],
            [0., 2., 0.5],
        ]);
        let indices = encode_indices(&[[0, 1, 2], [0, 2, 3], [0, 3, 4]]);
        let uvs = encode2(&[
            [0., 0.],
            [1., 0.],
            [1., 1.],
            [0., 0.],
            [1., 1.],
            [0., 1.],
            [0., 1.],
            [0., 0.],
            [0.25, 0.75],
        ]);
        let tri_material = encode_materials(&[1, 0, 1]);
        let tri_flags = [1u8, 1, 1];
        let view = MeshView {
            record: MeshRecord {
                subtype: 0,
                flags: 0,
                vertices: 5,
                triangles: 3,
                positions: NULL,
                indices: NULL,
                normals: NULL,
                uv: NULL,
                tri_material: NULL,
                tri_flags: NULL,
                attrs: NULL,
                slots: NULL,
                author_topology: NULL,
                deform: NULL,
            },
            positions: &positions,
            indices: &indices,
            normals: None,
            uv: Some(&uvs),
            tri_material: &tri_material,
            tri_flags: &tri_flags,
            slots: &slots,
        };

        let replaced = replace(original.clone(), old, &view).unwrap();
        let output = Blend::parse(&replaced).unwrap();
        let output_blocks = raw_blocks(&replaced);
        assert_eq!(without_mesh_group(&replaced, &output_blocks), outside);
        assert_eq!(
            output
                .blocks()
                .iter()
                .filter(|b| b.code == *b"DNA1")
                .count(),
            1
        );
        let output_dna = output.blocks().iter().find(|b| b.code == *b"DNA1").unwrap();
        assert_eq!(output.payload(output_dna), dna_payload);

        let out_mesh = output.get(old).unwrap();
        assert_eq!(out_mesh.ty(), "Mesh");
        assert_eq!(out_mesh.id_name(), "Panel");
        assert_eq!(out_mesh.int("totcol"), original_totcol);
        assert_eq!(out_mesh.ptr("mat"), original_mat);
        assert_eq!(
            output.payload(output.block(original_mat).unwrap()),
            original_mat_bytes
        );
        assert_eq!(
            output.ids("MA").map(Value::old).collect::<Vec<_>>(),
            material_ids
        );
        assert!(output.ids("OB").any(|o| o.ptr("data") == old));
        assert_eq!(output.objects().count(), parsed.objects().count());
        assert!(object_data.contains(&old));

        let mesh = output.meshes().next().unwrap().unwrap();
        assert_eq!(
            mesh.positions,
            vec![
                [-1., -1., 0.],
                [1., -1., 0.],
                [1., 1., 0.],
                [-1., 1., 0.],
                [0., 2., 0.5],
            ]
        );
        assert_eq!(mesh.face_offsets, [0, 3, 6, 9]);
        assert_eq!(mesh.corner_verts, [0, 1, 2, 0, 2, 3, 0, 3, 4]);
        assert_eq!(mesh.material_indices, [1, 0, 1]);
        assert_eq!(
            mesh.uvs.as_ref(),
            vec![
                [0., 0.],
                [1., 0.],
                [1., 1.],
                [0., 0.],
                [1., 1.],
                [0., 1.],
                [0., 1.],
                [0., 0.],
                [0.25, 0.75],
            ]
        );
        assert_eq!(mesh.sharp_face, [false, false, false]);
        assert_eq!(mesh.name, "Panel");
    }
}
