//! Material slots, per-face material assignment and embedded shader node trees.
//!
//! Geometry and objects keep parallel material pointer arrays (`mat`), byte
//! per-slot link flags on objects (`matbits`), and their counts (`totcol`);
//! face material indices live in the mesh `material_index` attribute. Each
//! mutation rewrites those arrays at their exact size, syncs every object that
//! shares the mesh, and leaves no index or material pointer dangling.
use super::edit::{Edit, Key};
use super::{BA_ERR_INVALID_ARG, Handle, Kind, NativeEngine, RNA_INDEX, Result, ShimError};
use ba_data_abi::blend::{Blend, Endian, Header, Value};

const MAX_MATERIAL_SLOTS: usize = i16::MAX as usize;

fn index_error(message: impl Into<String>) -> ShimError {
    ShimError::new(BA_ERR_INVALID_ARG, RNA_INDEX, message.into())
}

fn write_uint(endian: Endian, dst: &mut [u8], value: u64) -> Result<()> {
    let width = dst.len();
    if width == 0 || width > 8 || (width < 8 && value >= (1u64 << (8 * width))) {
        return Err(ShimError::range("value does not fit field"));
    }
    match endian {
        Endian::Little => dst.copy_from_slice(&value.to_le_bytes()[..width]),
        Endian::Big => dst.copy_from_slice(&value.to_be_bytes()[8 - width..]),
    }
    Ok(())
}

fn read_pointers(header: Header, bytes: &[u8]) -> Vec<u64> {
    match header.pointer_size {
        4 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&chunk| u64::from(header.endian.u32([chunk[0], chunk[1], chunk[2], chunk[3]])))
            .collect(),
        8 => bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&chunk| header.endian.u64(chunk))
            .collect(),
        _ => Vec::new(),
    }
}

fn encode_pointers(header: Header, values: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * header.pointer_size);
    for &value in values {
        match header.endian {
            Endian::Little => out.extend_from_slice(&value.to_le_bytes()[..header.pointer_size]),
            Endian::Big => out.extend_from_slice(&value.to_be_bytes()[8 - header.pointer_size..]),
        }
    }
    out
}

fn encode_i32s(endian: Endian, values: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &value in values {
        match endian {
            Endian::Little => out.extend_from_slice(&value.to_le_bytes()),
            Endian::Big => out.extend_from_slice(&value.to_be_bytes()),
        }
    }
    out
}

fn is_material(blend: &Blend<'_>, old: u64) -> bool {
    old != 0 && blend.get(old).is_some_and(|v| v.ty() == "Material")
}

fn resolve_material(engine: &NativeEngine, old: u64) -> Option<Handle> {
    if old == 0
        || engine
            .document()
            .get(old)
            .is_none_or(|v| v.ty() != "Material")
    {
        return None;
    }
    engine.handle(Key::id(old)).ok()
}

fn mesh_materials_value(blend: &Blend<'_>, value: Value<'_>) -> Vec<u64> {
    let raw = read_pointers(blend.header(), value.data("mat").unwrap_or_default());
    let total = value.int("totcol");
    let count = if total <= 0 {
        0
    } else {
        usize::try_from(total)
            .unwrap_or(0)
            .min(raw.len())
            .min(MAX_MATERIAL_SLOTS)
    };
    raw[..count].to_vec()
}

fn object_materials_value(blend: &Blend<'_>, value: Value<'_>) -> Vec<u64> {
    let header = blend.header();
    let object = read_pointers(header, value.data("mat").unwrap_or_default());
    let bits = value.data("matbits").unwrap_or_default();
    let mesh = value
        .follow("data")
        .filter(|data| matches!(data.ty(), "Mesh" | "Curves" | "Volume" | "PointCloud"))
        .map(|data| mesh_materials_value(blend, data))
        .unwrap_or_default();
    let available = object.len().max(mesh.len()).max(bits.len());
    let total = value.int("totcol");
    let count = if total <= 0 {
        available
    } else {
        usize::try_from(total).unwrap_or(0).min(available)
    }
    .min(MAX_MATERIAL_SLOTS);
    (0..count)
        .map(|index| {
            let linked = bits.get(index).copied().unwrap_or(0) != 0;
            let material = if linked {
                object.get(index).copied().unwrap_or(0)
            } else {
                mesh.get(index).copied().unwrap_or(0)
            };
            if is_material(blend, material) {
                material
            } else {
                0
            }
        })
        .collect()
}

fn discard_block(edit: &mut Edit, owner_id: u64, old: u64) {
    if old != 0 {
        let _ = edit.delete(Key::data(owner_id, old));
    }
}

/// Replace a raw pointer-backed field with exact-length bytes. When the old
/// payload already has the same size it is patched in place; otherwise a fresh
/// DATA block is allocated and the old one is discarded.
fn write_raw_field(
    edit: &mut Edit,
    owner_key: Key,
    owner_id: u64,
    field: &str,
    bytes: &[u8],
) -> Result<()> {
    let old = edit.value(owner_key)?.ptr(field);
    if bytes.is_empty() {
        edit.ptr(owner_key, field, 0)?;
        discard_block(edit, owner_id, old);
        return Ok(());
    }
    let existing = edit
        .value(owner_key)?
        .local_block_meta(old)
        .filter(|block| block.code == *b"DATA" && block.sdna == 0 && block.len == bytes.len());
    if existing.is_some() {
        let dst = edit.bytes_mut(Key::data(owner_id, old))?;
        if dst.len() == bytes.len() {
            dst.copy_from_slice(bytes);
            return Ok(());
        }
    }
    let key = edit.raw(owner_id, bytes)?;
    edit.ptr(owner_key, field, key.old)?;
    if old != 0 && old != key.old {
        discard_block(edit, owner_id, old);
    }
    Ok(())
}

fn write_struct_uint(
    edit: &mut Edit,
    key: Key,
    ty: &str,
    index: usize,
    field: &str,
    value: u64,
) -> Result<()> {
    let (endian, stride, offset, size) = {
        let dna = edit.file.dna();
        let sdna = dna
            .find(ty)
            .ok_or_else(|| ShimError::value(format!("missing SDNA type {ty}")))?;
        let stride = dna
            .structure(sdna)
            .ok_or_else(|| ShimError::value(format!("missing SDNA structure {ty}")))?
            .size;
        let field = dna
            .field(sdna, field)
            .ok_or_else(|| ShimError::value(format!("missing SDNA field {ty}.{field}")))?;
        (edit.file.header().endian, stride, field.offset, field.size)
    };
    let base = index
        .checked_mul(stride)
        .and_then(|value| value.checked_add(offset))
        .ok_or_else(|| ShimError::range("structure field offset overflow"))?;
    let end = base
        .checked_add(size)
        .ok_or_else(|| ShimError::range("structure field offset overflow"))?;
    let dst = edit.bytes_mut(key)?;
    let slice = dst
        .get_mut(base..end)
        .ok_or_else(|| ShimError::range("structure field outside block"))?;
    write_uint(endian, slice, value)
}

fn write_struct_int(
    edit: &mut Edit,
    key: Key,
    ty: &str,
    index: usize,
    field: &str,
    value: i64,
) -> Result<()> {
    let size = {
        let dna = edit.file.dna();
        let sdna = dna
            .find(ty)
            .ok_or_else(|| ShimError::value(format!("missing SDNA type {ty}")))?;
        dna.field(sdna, field)
            .ok_or_else(|| ShimError::value(format!("missing SDNA field {ty}.{field}")))?
            .size
    };
    let bits = size * 8;
    if !matches!(bits, 8 | 16 | 32 | 64) {
        return Err(ShimError::value("invalid integer field width"));
    }
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    if value >= 0 && (value as u64) > mask {
        return Err(ShimError::range(format!("integer outside {ty}.{field}")));
    }
    write_struct_uint(edit, key, ty, index, field, (value as u64) & mask)
}

fn mesh_slots_edit(edit: &Edit, mesh_id: u64) -> Result<Vec<u64>> {
    let value = edit.value(Key::id(mesh_id))?;
    if !matches!(value.ty(), "Mesh" | "Curves" | "Volume" | "PointCloud") {
        return Err(ShimError::value(
            "expected a mesh, curves, volume or point cloud",
        ));
    }
    let mut slots = mesh_materials_value(edit.file, value);
    for material in &mut slots {
        if !is_material(edit.file, *material) {
            *material = 0;
        }
    }
    Ok(slots)
}

struct ObjectSlots {
    object: Vec<u64>,
    bits: Vec<u8>,
    mesh_id: Option<u64>,
}

fn object_slots_edit(edit: &Edit, object_id: u64) -> Result<ObjectSlots> {
    let key = Key::id(object_id);
    let value = edit.value(key)?;
    if value.ty() != "Object" {
        return Err(ShimError::value("expected an object"));
    }
    let header = edit.file.header();
    let mut object = read_pointers(header, value.data("mat").unwrap_or_default());
    let mut bits = value.data("matbits").unwrap_or_default().to_vec();
    let data = value
        .follow("data")
        .filter(|data| matches!(data.ty(), "Mesh" | "Curves" | "Volume" | "PointCloud"));
    let mesh_id = data.map(|data| data.old());
    let mut mesh = data
        .map(|data| mesh_materials_value(edit.file, data))
        .unwrap_or_default();
    let available = object.len().max(mesh.len()).max(bits.len());
    let total = value.int("totcol");
    let count = (if total <= 0 {
        available
    } else {
        usize::try_from(total).unwrap_or(0).min(available)
    })
    .min(MAX_MATERIAL_SLOTS);
    object.resize(count, 0);
    bits.resize(count, 0);
    mesh.resize(count, 0);
    for material in &mut object {
        if !is_material(edit.file, *material) {
            *material = 0;
        }
    }
    for bit in &mut bits {
        *bit = u8::from(*bit != 0);
    }
    for material in &mut mesh {
        if !is_material(edit.file, *material) {
            *material = 0;
        }
    }
    Ok(ObjectSlots {
        object,
        bits,
        mesh_id,
    })
}

fn write_mesh_table(edit: &mut Edit, mesh_id: u64, materials: &[u64]) -> Result<()> {
    if materials.len() > MAX_MATERIAL_SLOTS {
        return Err(ShimError::range("too many material slots"));
    }
    let key = Key::id(mesh_id);
    let bytes = encode_pointers(edit.file.header(), materials);
    write_raw_field(edit, key, mesh_id, "mat", &bytes)?;
    edit.int(key, "totcol", materials.len() as i64)?;
    Ok(())
}

fn write_object_table(
    edit: &mut Edit,
    object_id: u64,
    materials: &[u64],
    bits: &[u8],
    actcol: i64,
) -> Result<()> {
    if materials.len() > MAX_MATERIAL_SLOTS || materials.len() != bits.len() {
        return Err(ShimError::value("invalid object material slot table"));
    }
    edit.allow_lazy_object_slots();
    let key = Key::id(object_id);
    let pointers = encode_pointers(edit.file.header(), materials);
    write_raw_field(edit, key, object_id, "mat", &pointers)?;
    write_raw_field(edit, key, object_id, "matbits", bits)?;
    edit.int(key, "totcol", materials.len() as i64)?;
    edit.int(key, "actcol", actcol)?;
    Ok(())
}

fn clamp_actcol(edit: &Edit, object_id: u64, count: usize) -> Result<i64> {
    let old = edit.value(Key::id(object_id))?.int("actcol");
    Ok(if count == 0 {
        0
    } else if old < 1 || old > count as i64 {
        1
    } else {
        old
    })
}

fn sync_mesh_users(
    edit: &mut Edit,
    mesh_id: u64,
    new_count: usize,
    removed: Option<usize>,
) -> Result<()> {
    let users: Vec<(u64, bool)> = edit
        .file
        .ids("OB")
        .filter(|object| object.ptr("data") == mesh_id)
        .map(|object| {
            (
                object.old(),
                object.ty() == "ID" || object.ptr("id.lib") != 0,
            )
        })
        .collect();
    for (object_id, linked) in users {
        if linked {
            return Err(ShimError::linked(
                "linked object uses mesh: create a local override first",
            ));
        }
        let state = object_slots_edit(edit, object_id)?;
        let mut materials = state.object;
        let mut bits = state.bits;
        if let Some(index) = removed {
            if index < materials.len() {
                materials.remove(index);
            }
            if index < bits.len() {
                bits.remove(index);
            }
        }
        materials.resize(new_count, 0);
        bits.resize(new_count, 0);
        for (index, bit) in bits.iter().enumerate() {
            if *bit == 0 {
                materials[index] = 0;
            }
        }
        let mut actcol = edit.value(Key::id(object_id))?.int("actcol");
        if let Some(index) = removed
            && actcol > index as i64
        {
            actcol -= 1;
        }
        let actcol = if new_count == 0 {
            0
        } else if actcol < 1 || actcol > new_count as i64 {
            1
        } else {
            actcol
        };
        write_object_table(edit, object_id, &materials, &bits, actcol)?;
    }
    Ok(())
}

pub(super) fn sync_object_to_mesh(edit: &mut Edit, object_id: u64, mesh_id: u64) -> Result<()> {
    let count = mesh_slots_edit(edit, mesh_id)?.len();
    let state = object_slots_edit(edit, object_id)?;
    let mut materials = state.object;
    let mut bits = state.bits;
    materials.resize(count, 0);
    bits.resize(count, 0);
    for (material, bit) in materials.iter_mut().zip(&bits) {
        if *bit == 0 {
            *material = 0;
        }
    }
    let actcol = clamp_actcol(edit, object_id, count)?;
    write_object_table(edit, object_id, &materials, &bits, actcol)
}

fn append_mesh_slot_edit(edit: &mut Edit, mesh_id: u64, material: u64) -> Result<()> {
    let mut materials = mesh_slots_edit(edit, mesh_id)?;
    if materials.len() >= MAX_MATERIAL_SLOTS {
        return Err(ShimError::range("too many material slots"));
    }
    materials.push(material);
    write_mesh_table(edit, mesh_id, &materials)?;
    sync_mesh_users(edit, mesh_id, materials.len(), None)
}

fn append_object_slot_edit(
    edit: &mut Edit,
    object_id: u64,
    material: u64,
    object_only: bool,
) -> Result<()> {
    let state = object_slots_edit(edit, object_id)?;
    if !object_only && let Some(mesh_id) = state.mesh_id {
        return append_mesh_slot_edit(edit, mesh_id, material);
    }
    let mut materials = state.object;
    let mut bits = state.bits;
    if materials.len() >= MAX_MATERIAL_SLOTS {
        return Err(ShimError::range("too many material slots"));
    }
    materials.push(material);
    bits.push(1);
    let count = materials.len();
    let old = edit.value(Key::id(object_id))?.int("actcol");
    let actcol = if old < 1 || old > count as i64 {
        1
    } else {
        old
    };
    write_object_table(edit, object_id, &materials, &bits, actcol)
}

fn has_material_index_attribute(edit: &Edit, mesh_id: u64) -> Result<bool> {
    let value = edit.value(Key::id(mesh_id))?;
    if value.ty() != "Mesh" {
        return Err(ShimError::value("expected a mesh"));
    }
    Ok(value.array("attribute_storage.dna_attributes").any(|attr| {
        attr.string("name") == "material_index"
            && attr.int("data_type") == 3
            && attr.int("domain") == 2
    }))
}

fn attribute_array_is_typed(edit: &Edit, mesh_key: Key, old: u64) -> bool {
    edit.value(mesh_key)
        .ok()
        .and_then(|value| value.local_block_meta(old))
        .is_some_and(|block| {
            block.sdna != 0
                && edit
                    .file
                    .dna()
                    .structure(block.sdna)
                    .is_some_and(|structure| structure.name == "AttributeArray")
        })
}

fn write_face_indices(edit: &mut Edit, mesh_id: u64, indices: &[i32]) -> Result<()> {
    let mesh_key = Key::id(mesh_id);
    let value = edit.value(mesh_key)?;
    if value.ty() != "Mesh" {
        return Err(ShimError::value("expected a mesh"));
    }
    let attr_index = value
        .array("attribute_storage.dna_attributes")
        .position(|attr| {
            attr.string("name") == "material_index"
                && attr.int("data_type") == 3
                && attr.int("domain") == 2
        });
    let old_attr_ptr = value.ptr("attribute_storage.dna_attributes");
    let old_attr_count =
        usize::try_from(value.int("attribute_storage.dna_attributes_num").max(0)).unwrap_or(0);
    let raw_bytes = encode_i32s(edit.file.header().endian, indices);
    let data_old = if raw_bytes.is_empty() {
        0
    } else {
        edit.raw(mesh_id, &raw_bytes)?.old
    };
    if let Some(index) = attr_index {
        let attr = value
            .array("attribute_storage.dna_attributes")
            .nth(index)
            .ok_or_else(|| ShimError::value("missing material_index attribute"))?;
        let arr_old = attr.ptr("data");
        let storage_type = attr.int("storage_type");
        let reuse =
            storage_type == 0 && arr_old != 0 && attribute_array_is_typed(edit, mesh_key, arr_old);
        let (arr_key, old_data) = if reuse {
            let key = Key::data(mesh_id, arr_old);
            let old_data = edit.value(key)?.ptr("data");
            (key, old_data)
        } else {
            let key = edit.add(mesh_id, "AttributeArray", 1)?;
            if old_attr_ptr == 0 {
                return Err(ShimError::removed("missing attribute storage"));
            }
            let attr_array_key = Key::data(mesh_id, old_attr_ptr);
            write_struct_int(edit, attr_array_key, "Attribute", index, "storage_type", 0)?;
            write_struct_uint(edit, attr_array_key, "Attribute", index, "data", key.old)?;
            (key, 0)
        };
        edit.ptr(arr_key, "data", data_old)?;
        edit.int(arr_key, "size", indices.len() as i64)?;
        edit.int(arr_key, "is_single", 0)?;
        if old_data != 0 && old_data != data_old {
            discard_block(edit, mesh_id, old_data);
        }
        return Ok(());
    }

    let arr_key = edit.add(mesh_id, "AttributeArray", 1)?;
    edit.ptr(arr_key, "data", data_old)?;
    edit.int(arr_key, "size", indices.len() as i64)?;
    edit.int(arr_key, "is_single", 0)?;
    let name_key = edit.raw(mesh_id, b"material_index\0")?;
    let (new_attr_key, record_index) = if old_attr_count == 0 || old_attr_ptr == 0 {
        (edit.add(mesh_id, "Attribute", 1)?, 0usize)
    } else {
        let old_bytes = value
            .data("attribute_storage.dna_attributes")
            .unwrap_or_default()
            .to_vec();
        let stride = {
            let dna = edit.file.dna();
            let sdna = dna
                .find("Attribute")
                .ok_or_else(|| ShimError::value("missing Attribute SDNA type"))?;
            dna.structure(sdna)
                .ok_or_else(|| ShimError::value("missing Attribute SDNA structure"))?
                .size
        };
        let key = edit.add(mesh_id, "Attribute", old_attr_count + 1)?;
        let block_len = edit.bytes_mut(key)?.len();
        let copy = old_bytes
            .len()
            .min(old_attr_count.saturating_mul(stride))
            .min(block_len);
        if copy != 0 {
            let dst = edit.bytes_mut(key)?;
            dst[..copy].copy_from_slice(&old_bytes[..copy]);
        }
        (key, old_attr_count)
    };
    write_struct_uint(
        edit,
        new_attr_key,
        "Attribute",
        record_index,
        "name",
        name_key.old,
    )?;
    write_struct_int(
        edit,
        new_attr_key,
        "Attribute",
        record_index,
        "data_type",
        3,
    )?;
    write_struct_int(edit, new_attr_key, "Attribute", record_index, "domain", 2)?;
    write_struct_int(
        edit,
        new_attr_key,
        "Attribute",
        record_index,
        "storage_type",
        0,
    )?;
    write_struct_uint(
        edit,
        new_attr_key,
        "Attribute",
        record_index,
        "data",
        arr_key.old,
    )?;
    edit.ptr(
        mesh_key,
        "attribute_storage.dna_attributes",
        new_attr_key.old,
    )?;
    edit.int(
        mesh_key,
        "attribute_storage.dna_attributes_num",
        (record_index + 1) as i64,
    )?;
    if old_attr_ptr != 0 && old_attr_ptr != new_attr_key.old {
        discard_block(edit, mesh_id, old_attr_ptr);
    }
    Ok(())
}

fn remove_mesh_slot_edit(edit: &mut Edit, mesh_id: u64, index: usize) -> Result<()> {
    let mut materials = mesh_slots_edit(edit, mesh_id)?;
    if index >= materials.len() {
        return Err(index_error("material slot index out of range"));
    }
    materials.remove(index);
    let is_mesh = edit.value(Key::id(mesh_id))?.ty() == "Mesh";
    let mut indices = if is_mesh {
        edit.file.mesh(mesh_id)?.material_indices
    } else {
        Vec::new()
    };
    if !indices.is_empty() {
        let removed = i32::try_from(index).map_err(|_| index_error("slot index too large"))?;
        for value in &mut indices {
            let old = *value;
            if old == removed {
                *value = 0;
            } else if old > removed {
                *value -= 1;
            }
            if materials.is_empty() {
                *value = 0;
            } else if *value < 0 || *value as usize >= materials.len() {
                *value = (materials.len() - 1) as i32;
            }
        }
        if has_material_index_attribute(edit, mesh_id)? || indices.iter().any(|&value| value != 0) {
            write_face_indices(edit, mesh_id, &indices)?;
        }
    }
    write_mesh_table(edit, mesh_id, &materials)?;
    sync_mesh_users(edit, mesh_id, materials.len(), Some(index))
}

fn remove_object_slot_edit(edit: &mut Edit, object_id: u64, index: usize) -> Result<()> {
    let state = object_slots_edit(edit, object_id)?;
    let count = state.object.len();
    if index >= count {
        return Err(index_error("material slot index out of range"));
    }
    if let Some(mesh_id) = state.mesh_id {
        let mesh_count = mesh_slots_edit(edit, mesh_id)?.len();
        if index < mesh_count {
            return remove_mesh_slot_edit(edit, mesh_id, index);
        }
    }
    let mut materials = state.object;
    let mut bits = state.bits;
    materials.remove(index);
    bits.remove(index);
    let mut actcol = edit.value(Key::id(object_id))?.int("actcol");
    if actcol > index as i64 {
        actcol -= 1;
    }
    let new_count = materials.len();
    let actcol = if new_count == 0 {
        0
    } else if actcol < 1 || actcol > new_count as i64 {
        1
    } else {
        actcol
    };
    write_object_table(edit, object_id, &materials, &bits, actcol)
}

fn set_mesh_slot_edit(edit: &mut Edit, mesh_id: u64, index: usize, material: u64) -> Result<()> {
    let mut materials = mesh_slots_edit(edit, mesh_id)?;
    if index >= materials.len() {
        return Err(index_error("material slot index out of range"));
    }
    materials[index] = material;
    write_mesh_table(edit, mesh_id, &materials)?;
    sync_mesh_users(edit, mesh_id, materials.len(), None)
}

fn set_object_slot_edit(
    edit: &mut Edit,
    object_id: u64,
    index: usize,
    material: u64,
    force_object: bool,
) -> Result<()> {
    let state = object_slots_edit(edit, object_id)?;
    if index >= state.object.len() {
        return Err(index_error("material slot index out of range"));
    }
    if state.mesh_id.is_some() && (force_object || state.bits[index] != 0) {
        let mut materials = state.object;
        materials[index] = material;
        let mut bits = state.bits;
        bits[index] = 1;
        let actcol = clamp_actcol(edit, object_id, materials.len())?;
        return write_object_table(edit, object_id, &materials, &bits, actcol);
    }
    if let Some(mesh_id) = state.mesh_id {
        return set_mesh_slot_edit(edit, mesh_id, index, material);
    }
    let mut materials = state.object;
    materials[index] = material;
    let mut bits = state.bits;
    bits[index] = 1;
    let actcol = clamp_actcol(edit, object_id, materials.len())?;
    write_object_table(edit, object_id, &materials, &bits, actcol)
}

fn check_material(engine: &NativeEngine, material: Handle) -> Result<()> {
    if engine.kind(material)? != Kind::Material {
        return Err(ShimError::value("expected a material"));
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum SocketValueSpec {
    Bool(bool),
    Color([f32; 4]),
    Float { factor: bool, value: f32 },
    Vector([f32; 3]),
}

struct SocketSpec {
    identifier: &'static str,
    name: &'static str,
    ty: i64,
    flag: i64,
    limit: i64,
    in_out: i64,
    idname: &'static str,
    value: Option<SocketValueSpec>,
    linked: bool,
}

impl SocketSpec {
    fn input(identifier: &'static str, name: &'static str, ty: i64, idname: &'static str) -> Self {
        Self {
            identifier,
            name,
            ty,
            flag: 64,
            limit: 1,
            in_out: 1,
            idname,
            value: None,
            linked: false,
        }
    }

    fn value(mut self, value: SocketValueSpec) -> Self {
        self.value = Some(value);
        self
    }

    fn linked(mut self) -> Self {
        self.linked = true;
        self.flag |= 4;
        self
    }
}

fn add_socket(
    edit: &mut Edit,
    material_id: u64,
    node_key: Key,
    list: &str,
    spec: &SocketSpec,
) -> Result<Key> {
    let key = edit.add(material_id, "bNodeSocket", 1)?;
    let flag = if spec.linked {
        spec.flag | 4
    } else {
        spec.flag
    };
    edit.string(key, "identifier", spec.identifier)?;
    edit.string(key, "name", spec.name)?;
    edit.int(key, "type", spec.ty)?;
    edit.int(key, "flag", flag)?;
    edit.int(key, "limit", spec.limit)?;
    edit.int(key, "in_out", spec.in_out)?;
    edit.string(key, "idname", spec.idname)?;
    if let Some(value) = spec.value {
        let value_key = match value {
            SocketValueSpec::Color(color) => {
                let key = edit.add(material_id, "bNodeSocketValueRGBA", 1)?;
                edit.floats(key, "value", &color)?;
                key
            }
            SocketValueSpec::Float { factor, value } => {
                let key = edit.add(material_id, "bNodeSocketValueFloat", 1)?;
                edit.int(key, "subtype", i64::from(factor) * 15)?;
                edit.floats(key, "value", &[value])?;
                edit.floats(key, "min", &[0.0])?;
                edit.floats(key, "max", &[if factor { 1.0 } else { f32::MAX }])?;
                key
            }
            SocketValueSpec::Bool(value) => {
                let key = edit.add(material_id, "bNodeSocketValueBoolean", 1)?;
                edit.int(key, "value", i64::from(value))?;
                key
            }
            SocketValueSpec::Vector(value) => {
                let key = edit.add(material_id, "bNodeSocketValueVector", 1)?;
                edit.int(key, "subtype", 0)?;
                edit.floats(key, "value", &[value[0], value[1], value[2], 0.0])?;
                edit.floats(key, "min", &[f32::MIN])?;
                edit.floats(key, "max", &[f32::MAX])?;
                edit.int(key, "dimensions", 3)?;
                key
            }
        };
        edit.ptr(key, "default_value", value_key.old)?;
    }
    edit.push(node_key, list, key)?;
    Ok(key)
}

pub(super) fn write_shader_tree(
    edit: &mut Edit,
    material_id: u64,
    base_color: [f32; 4],
    roughness: f32,
    metallic: f32,
) -> Result<Key> {
    let tree = edit.add(material_id, "bNodeTree", 1)?;
    edit.string(tree, "id.name", "NTShader Nodetree")?;
    edit.int(tree, "id.flag", 1024)?;
    edit.int(tree, "id.us", 1)?;
    edit.string(tree, "idname", "ShaderNodeTree")?;
    edit.int(tree, "type", 0)?;
    edit.int(tree, "next_node_identifier_seed", 3)?;
    edit.int(tree, "default_group_node_width", 140)?;
    edit.ptr(tree, "owner_id", material_id)?;

    let output = edit.add(material_id, "bNode", 1)?;
    edit.string(output, "name", "Material Output")?;
    edit.string(output, "idname", "ShaderNodeOutputMaterial")?;
    edit.int(output, "type", 124)?;
    edit.int(output, "flag", 65603)?;
    edit.int(output, "identifier", 1)?;
    edit.floats(output, "location", &[200.0, 100.0])?;
    edit.floats(output, "locx", &[200.0])?;
    edit.floats(output, "locy", &[100.0])?;
    edit.floats(output, "width", &[140.0])?;
    edit.floats(output, "height", &[100.0])?;
    edit.floats(output, "color", &[0.608; 3])?;
    edit.push(tree, "nodes", output)?;

    let surface_spec = SocketSpec::input("Surface", "Surface", 3, "NodeSocketShader").linked();
    let surface = add_socket(edit, material_id, output, "inputs", &surface_spec)?;
    for spec in [
        SocketSpec::input("Volume", "Volume", 3, "NodeSocketShader"),
        SocketSpec::input("Displacement", "Displacement", 1, "NodeSocketVector")
            .value(SocketValueSpec::Vector([0.0; 3])),
        SocketSpec::input("Thickness", "Thickness", 0, "NodeSocketFloat").value(
            SocketValueSpec::Float {
                factor: false,
                value: 0.0,
            },
        ),
    ] {
        add_socket(edit, material_id, output, "inputs", &spec)?;
    }

    let principled = edit.add(material_id, "bNode", 1)?;
    edit.string(principled, "name", "Principled BSDF")?;
    edit.string(principled, "idname", "ShaderNodeBsdfPrincipled")?;
    edit.int(principled, "type", 193)?;
    edit.int(principled, "flag", 65555)?;
    edit.int(principled, "identifier", 2)?;
    edit.int(principled, "ui_order", 0)?;
    edit.int(principled, "custom1", 4)?;
    edit.int(principled, "custom2", 6)?;
    edit.floats(principled, "location", &[-200.0, 100.0])?;
    edit.floats(principled, "locx", &[-200.0])?;
    edit.floats(principled, "locy", &[100.0])?;
    edit.floats(principled, "width", &[240.0])?;
    edit.floats(principled, "height", &[100.0])?;
    edit.floats(principled, "color", &[0.608; 3])?;
    edit.push(tree, "nodes", principled)?;

    let factor = |value| SocketValueSpec::Float {
        factor: true,
        value,
    };
    let scalar = |value| SocketValueSpec::Float {
        factor: false,
        value,
    };
    let color = |value: [f32; 4]| SocketValueSpec::Color(value);
    let vector = |value: [f32; 3]| SocketValueSpec::Vector(value);
    let boolv = |value: bool| SocketValueSpec::Bool(value);
    let inputs = [
        SocketSpec::input("Base Color", "Base Color", 2, "NodeSocketColor")
            .value(color(base_color)),
        SocketSpec::input("Metallic", "Metallic", 0, "NodeSocketFloatFactor")
            .value(factor(metallic)),
        SocketSpec::input("Roughness", "Roughness", 0, "NodeSocketFloatFactor")
            .value(factor(roughness)),
        SocketSpec::input("IOR", "IOR", 0, "NodeSocketFloat").value(scalar(1.5)),
        SocketSpec::input("Alpha", "Alpha", 0, "NodeSocketFloatFactor").value(factor(1.0)),
        SocketSpec::input("Thin Wall", "Thin Wall", 4, "NodeSocketBool").value(boolv(false)),
        SocketSpec::input("Normal", "Normal", 1, "NodeSocketVector").value(vector([0.0; 3])),
        SocketSpec::input("Weight", "Weight", 0, "NodeSocketFloat").value(scalar(0.0)),
        SocketSpec::input(
            "Diffuse Roughness",
            "Diffuse Roughness",
            0,
            "NodeSocketFloatFactor",
        )
        .value(factor(0.0)),
        SocketSpec::input(
            "Subsurface Weight",
            "Subsurface Weight",
            0,
            "NodeSocketFloatFactor",
        )
        .value(factor(0.0)),
        SocketSpec::input(
            "Subsurface Radius",
            "Subsurface Radius",
            1,
            "NodeSocketVector",
        )
        .value(vector([1.0, 0.2, 0.1])),
        SocketSpec::input(
            "Subsurface Scale",
            "Subsurface Scale",
            0,
            "NodeSocketFloatDistance",
        )
        .value(scalar(0.005)),
        SocketSpec::input(
            "Subsurface IOR",
            "Subsurface IOR",
            0,
            "NodeSocketFloatFactor",
        )
        .value(factor(1.4)),
        SocketSpec::input(
            "Subsurface Anisotropy",
            "Subsurface Anisotropy",
            0,
            "NodeSocketFloatFactor",
        )
        .value(factor(0.0)),
        SocketSpec::input(
            "Specular IOR Level",
            "Specular IOR Level",
            0,
            "NodeSocketFloatFactor",
        )
        .value(factor(0.5)),
        SocketSpec::input("Specular Tint", "Specular Tint", 2, "NodeSocketColor")
            .value(color([1.0; 4])),
        SocketSpec::input("Anisotropic", "Anisotropic", 0, "NodeSocketFloatFactor")
            .value(factor(0.0)),
        SocketSpec::input(
            "Anisotropic Rotation",
            "Anisotropic Rotation",
            0,
            "NodeSocketFloatFactor",
        )
        .value(factor(0.0)),
        SocketSpec::input("Tangent", "Tangent", 1, "NodeSocketVector").value(vector([0.0; 3])),
        SocketSpec::input(
            "Transmission Weight",
            "Transmission Weight",
            0,
            "NodeSocketFloatFactor",
        )
        .value(factor(0.0)),
        SocketSpec::input(
            "Transmission Dispersion Scale",
            "Transmission Dispersion Scale",
            0,
            "NodeSocketFloatFactor",
        )
        .value(factor(0.0)),
        SocketSpec::input(
            "Transmission Dispersion Abbe Number",
            "Transmission Dispersion Abbe Number",
            0,
            "NodeSocketFloat",
        )
        .value(scalar(20.0)),
        SocketSpec::input("Coat Weight", "Coat Weight", 0, "NodeSocketFloatFactor")
            .value(factor(0.0)),
        SocketSpec::input(
            "Coat Roughness",
            "Coat Roughness",
            0,
            "NodeSocketFloatFactor",
        )
        .value(factor(0.03)),
        SocketSpec::input("Coat IOR", "Coat IOR", 0, "NodeSocketFloat").value(scalar(1.5)),
        SocketSpec::input("Coat Tint", "Coat Tint", 2, "NodeSocketColor").value(color([1.0; 4])),
        SocketSpec::input("Coat Normal", "Coat Normal", 1, "NodeSocketVector")
            .value(vector([0.0; 3])),
        SocketSpec::input("Sheen Weight", "Sheen Weight", 0, "NodeSocketFloatFactor")
            .value(factor(0.0)),
        SocketSpec::input(
            "Sheen Roughness",
            "Sheen Roughness",
            0,
            "NodeSocketFloatFactor",
        )
        .value(factor(0.5)),
        SocketSpec::input("Sheen Tint", "Sheen Tint", 2, "NodeSocketColor").value(color([1.0; 4])),
        SocketSpec::input("Emission Color", "Emission Color", 2, "NodeSocketColor")
            .value(color([1.0; 4])),
        SocketSpec::input(
            "Emission Strength",
            "Emission Strength",
            0,
            "NodeSocketFloat",
        )
        .value(scalar(0.0)),
        SocketSpec::input(
            "Thin Film Thickness",
            "Thin Film Thickness",
            0,
            "NodeSocketFloatWavelength",
        )
        .value(scalar(0.0)),
        SocketSpec::input("Thin Film IOR", "Thin Film IOR", 0, "NodeSocketFloat")
            .value(scalar(1.33)),
    ];
    for spec in &inputs {
        add_socket(edit, material_id, principled, "inputs", spec)?;
    }
    let bsdf_spec = SocketSpec {
        identifier: "BSDF",
        name: "BSDF",
        ty: 3,
        flag: 64 | 4,
        limit: 4095,
        in_out: 2,
        idname: "NodeSocketShader",
        value: None,
        linked: true,
    };
    let bsdf = add_socket(edit, material_id, principled, "outputs", &bsdf_spec)?;

    let link = edit.add(material_id, "bNodeLink", 1)?;
    edit.ptr(link, "fromnode", principled.old)?;
    edit.ptr(link, "tonode", output.old)?;
    edit.ptr(link, "fromsock", bsdf.old)?;
    edit.ptr(link, "tosock", surface.old)?;
    edit.int(link, "flag", 2)?;
    edit.int(link, "multi_input_socket_index", 0)?;
    edit.push(tree, "links", link)?;
    edit.ptr(surface, "link", link.old)?;
    edit.ptr(bsdf, "link", link.old)?;
    Ok(tree)
}

impl NativeEngine {
    /// Material slots of a mesh or object, in slot order. Empty and dangling
    /// references are reported as `None`.
    pub fn material_slots(&self, handle: Handle) -> Result<Vec<Option<Handle>>> {
        let blend = self.document();
        let value = self.value(handle)?;
        let materials = match self.kind(handle)? {
            Kind::Mesh | Kind::Curves | Kind::Volume | Kind::PointCloud => {
                mesh_materials_value(blend, value)
            }
            Kind::Object => object_materials_value(blend, value),
            _ => {
                return Err(ShimError::value(
                    "expected a mesh, curves, volume, point cloud or object",
                ));
            }
        };
        Ok(materials
            .into_iter()
            .map(|old| resolve_material(self, old))
            .collect())
    }

    fn object_mesh_handle(&self, object: Handle) -> Result<Option<Handle>> {
        let value = self.value(object)?;
        let mesh_old = value
            .follow("data")
            .filter(|data| matches!(data.ty(), "Mesh" | "Curves" | "Volume" | "PointCloud"))
            .map(Value::old);
        match mesh_old {
            Some(old) => Ok(Some(self.handle(Key::id(old))?)),
            None => Ok(None),
        }
    }

    fn id_block_is_linked(&self, handle: Handle) -> Result<bool> {
        let value = self.value(handle)?;
        let id = if value.ty() == "ID" {
            Some(value)
        } else {
            value.field("id")
        };
        Ok(id.is_some_and(|id| id.ptr("lib") != 0))
    }

    /// Append a material to a geometry's (or object's) material slot table.
    pub fn append_material(&mut self, handle: Handle, material: Handle) -> Result<()> {
        check_material(self, material)?;
        let kind = self.kind(handle)?;
        if !matches!(
            kind,
            Kind::Mesh | Kind::Curves | Kind::Volume | Kind::PointCloud | Kind::Object
        ) {
            return Err(ShimError::value(
                "expected a mesh, curves, volume, point cloud or object",
            ));
        }
        self.writable(handle)?;
        let mut object_only = false;
        if kind == Kind::Object
            && let Some(mesh) = self.object_mesh_handle(handle)?
        {
            object_only = self.id_block_is_linked(mesh)?;
            if !object_only {
                self.writable(mesh)?;
            }
        }
        self.check_driven(handle, "material_slots")?;
        let object_id = handle.old();
        let material_id = material.old();
        self.edit(|edit| match kind {
            Kind::Mesh | Kind::Curves | Kind::Volume | Kind::PointCloud => {
                append_mesh_slot_edit(edit, object_id, material_id)
            }
            Kind::Object => append_object_slot_edit(edit, object_id, material_id, object_only),
            _ => Err(ShimError::value(
                "expected a mesh, curves, volume, point cloud or object",
            )),
        })
    }

    /// Append an empty (unassigned) material slot, matching Blender's
    /// `materials.append(None)`.
    pub fn append_empty_material_slot(&mut self, handle: Handle) -> Result<()> {
        let kind = self.kind(handle)?;
        if !matches!(
            kind,
            Kind::Mesh | Kind::Curves | Kind::Volume | Kind::PointCloud | Kind::Object
        ) {
            return Err(ShimError::value(
                "expected a mesh, curves, volume, point cloud or object",
            ));
        }
        self.writable(handle)?;
        let mut object_only = false;
        if kind == Kind::Object
            && let Some(mesh) = self.object_mesh_handle(handle)?
        {
            object_only = self.id_block_is_linked(mesh)?;
            if !object_only {
                self.writable(mesh)?;
            }
        }
        self.check_driven(handle, "material_slots")?;
        let object_id = handle.old();
        self.edit(|edit| match kind {
            Kind::Mesh | Kind::Curves | Kind::Volume | Kind::PointCloud => {
                append_mesh_slot_edit(edit, object_id, 0)
            }
            Kind::Object => append_object_slot_edit(edit, object_id, 0, object_only),
            _ => Err(ShimError::value(
                "expected a mesh, curves, volume, point cloud or object",
            )),
        })
    }

    /// Clear all material slots on a geometry or object.
    pub fn clear_materials(&mut self, handle: Handle) -> Result<()> {
        let count = self.material_slots(handle)?.len();
        for index in (0..count).rev() {
            self.remove_material_slot(handle, index)?;
        }
        Ok(())
    }

    /// Remove a material slot and clear/remap every face material index.
    pub fn remove_material_slot(&mut self, handle: Handle, index: usize) -> Result<()> {
        let kind = self.kind(handle)?;
        if !matches!(
            kind,
            Kind::Mesh | Kind::Curves | Kind::Volume | Kind::PointCloud | Kind::Object
        ) {
            return Err(ShimError::value(
                "expected a mesh, curves, volume, point cloud or object",
            ));
        }
        self.writable(handle)?;
        if kind == Kind::Object
            && let Some(mesh) = self.object_mesh_handle(handle)?
        {
            let mesh_count = mesh_slots_edit_from_blend(self.document(), mesh.old()).len();
            if index < mesh_count {
                self.writable(mesh)?;
            }
        }
        self.check_driven(handle, &format!("material_slots[{index}]"))?;
        let id = handle.old();
        self.edit(|edit| match kind {
            Kind::Mesh | Kind::Curves | Kind::Volume | Kind::PointCloud => {
                remove_mesh_slot_edit(edit, id, index)
            }
            Kind::Object => remove_object_slot_edit(edit, id, index),
            _ => Err(ShimError::value(
                "expected a mesh, curves, volume, point cloud or object",
            )),
        })
    }

    /// Assign or clear one material slot. Object-linked slots update the
    /// object; data-linked slots update the shared mesh table.
    pub fn set_material_slot(
        &mut self,
        handle: Handle,
        index: usize,
        material: Option<Handle>,
    ) -> Result<()> {
        if let Some(material) = material {
            check_material(self, material)?;
        }
        let kind = self.kind(handle)?;
        if !matches!(
            kind,
            Kind::Mesh | Kind::Curves | Kind::Volume | Kind::PointCloud | Kind::Object
        ) {
            return Err(ShimError::value(
                "expected a mesh, curves, volume, point cloud or object",
            ));
        }
        self.writable(handle)?;
        let mut force_object = false;
        if kind == Kind::Object
            && let Some(mesh) = self.object_mesh_handle(handle)?
        {
            let linked_slot = {
                let value = self.value(handle)?;
                value
                    .data("matbits")
                    .and_then(|bits| bits.get(index))
                    .copied()
                    .unwrap_or(0)
                    != 0
            };
            if linked_slot || self.id_block_is_linked(mesh)? {
                force_object = true;
            } else {
                self.writable(mesh)?;
            }
        }
        self.check_driven(handle, &format!("material_slots[{index}].material"))?;
        let id = handle.old();
        let material_id = material.map_or(0, Handle::old);
        self.edit(|edit| match kind {
            Kind::Mesh | Kind::Curves | Kind::Volume | Kind::PointCloud => {
                set_mesh_slot_edit(edit, id, index, material_id)
            }
            Kind::Object => set_object_slot_edit(edit, id, index, material_id, force_object),
            _ => Err(ShimError::value(
                "expected a mesh, curves, volume, point cloud or object",
            )),
        })
    }

    /// Read whether material slot `index` on an object links to `"OBJECT"` or `"DATA"`.
    pub fn material_slot_link(&self, handle: Handle, index: usize) -> Result<&'static str> {
        if self.kind(handle)? != Kind::Object {
            return Ok("DATA");
        }
        let value = self.value(handle)?;
        let linked = value
            .data("matbits")
            .and_then(|bits| bits.get(index))
            .copied()
            .unwrap_or(0)
            != 0;
        Ok(if linked { "OBJECT" } else { "DATA" })
    }

    /// Set whether material slot `index` on an object links to `"OBJECT"` or `"DATA"`.
    pub fn set_material_slot_link(
        &mut self,
        handle: Handle,
        index: usize,
        link: &str,
    ) -> Result<()> {
        let to_object = match link {
            "OBJECT" => true,
            "DATA" => false,
            _ => {
                return Err(ShimError::value(format!(
                    "MaterialSlot.link expects 'DATA' or 'OBJECT', got '{link}'"
                )));
            }
        };
        if self.kind(handle)? != Kind::Object {
            return Err(ShimError::read_only(
                "MaterialSlot.link can only be set on an Object",
            ));
        }
        self.writable(handle)?;
        let count = self.material_slots(handle)?.len();
        if index >= count {
            return Err(ShimError::range(format!(
                "material slot index {index} out of range (0..{count})"
            )));
        }
        let object_id = handle.old();
        self.edit(move |e| {
            let ob_key = Key::id(object_id);
            let value = e.value(ob_key)?;
            let old_totcol = value.int("totcol").max(0) as usize;
            let new_totcol = old_totcol.max(count);
            let old_mat_ptr = value.ptr("mat");
            let old_matbits_ptr = value.ptr("matbits");
            let mut mats: Vec<u64> = if old_mat_ptr != 0 {
                value
                    .data("mat")
                    .map(|raw| {
                        raw.as_chunks::<8>()
                            .0
                            .iter()
                            .map(|c| u64::from_le_bytes(*c))
                            .collect()
                    })
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            mats.resize(new_totcol, 0);
            let mut bits: Vec<u8> = if old_matbits_ptr != 0 {
                value
                    .data("matbits")
                    .map(|b| b.to_vec())
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            bits.resize(new_totcol, 0);
            bits[index] = u8::from(to_object);

            if old_mat_ptr != 0 {
                let _ = e.delete(Key::data(object_id, old_mat_ptr));
            }
            if old_matbits_ptr != 0 {
                let _ = e.delete(Key::data(object_id, old_matbits_ptr));
            }
            let mat_bytes: Vec<u8> = mats.iter().flat_map(|p| p.to_le_bytes()).collect();
            let mat_block = e.raw(object_id, &mat_bytes)?;
            let bits_block = e.raw(object_id, &bits)?;
            e.ptr(ob_key, "mat", mat_block.old)?;
            e.ptr(ob_key, "matbits", bits_block.old)?;
            e.int(ob_key, "totcol", new_totcol as i64)?;
            Ok(())
        })
    }

    /// Give a material a real embedded shader node tree and enable
    /// `use_nodes`. Existing trees are only switched on.
    pub fn enable_nodes(&mut self, handle: Handle) -> Result<()> {
        if self.kind(handle)? != Kind::Material {
            return Err(ShimError::value("expected a material"));
        }
        self.writable(handle)?;
        self.check_driven(handle, "use_nodes")?;
        let value = self.value(handle)?;
        let has_tree = value
            .follow("nodetree")
            .is_some_and(|tree| tree.ty() == "bNodeTree");
        let mut color = [
            value.float("r"),
            value.float("g"),
            value.float("b"),
            value.float("a"),
        ];
        let mut roughness = value.float("roughness");
        let metallic = value.float("metallic");
        let defaults = color.iter().all(|&channel| channel == 0.0);
        if defaults {
            color = [0.8, 0.8, 0.8, 1.0];
            if roughness == 0.0 {
                roughness = 0.5;
            }
        }
        let material_id = handle.old();
        self.edit(|edit| {
            let key = Key::id(material_id);
            if has_tree {
                edit.int(key, "use_nodes", 1)?;
                return Ok(());
            }
            let tree = write_shader_tree(edit, material_id, color, roughness, metallic)?;
            edit.ptr(key, "nodetree", tree.old)?;
            edit.int(key, "use_nodes", 1)?;
            if defaults {
                edit.floats(key, "r", &[color[0]])?;
                edit.floats(key, "g", &[color[1]])?;
                edit.floats(key, "b", &[color[2]])?;
                edit.floats(key, "a", &[color[3]])?;
                edit.floats(key, "roughness", &[roughness])?;
            }
            Ok(())
        })
    }

    /// Read per-face material slot indices for a mesh.
    pub fn material_indices(&self, mesh: Handle) -> Result<Vec<usize>> {
        if self.kind(mesh)? != Kind::Mesh {
            return Err(ShimError::value("expected a mesh"));
        }
        let mesh = self.document().mesh(mesh.old())?;
        Ok(mesh
            .material_indices
            .into_iter()
            .map(|index| usize::try_from(index.max(0)).unwrap_or(0))
            .collect())
    }

    /// Assign a material slot index to one polygon of a mesh.
    pub fn set_material_index(&mut self, mesh: Handle, face: usize, slot: usize) -> Result<()> {
        if self.kind(mesh)? != Kind::Mesh {
            return Err(ShimError::value("expected a mesh"));
        }
        self.writable(mesh)?;
        self.check_driven(mesh, &format!("polygons[{face}].material_index"))?;
        let slot_count = mesh_slots_edit_from_blend(self.document(), mesh.old()).len();
        if (slot_count == 0 && slot != 0) || (slot_count != 0 && slot >= slot_count) {
            return Err(range_error("material slot index out of range"));
        }
        if slot > i32::MAX as usize {
            return Err(range_error("material slot index out of range"));
        }
        let mesh_id = mesh.old();
        self.edit(|edit| {
            let mut indices = edit.file.mesh(mesh_id)?.material_indices;
            if face >= indices.len() {
                return Err(index_error("face index out of range"));
            }
            indices[face] = slot as i32;
            write_face_indices(edit, mesh_id, &indices)
        })
    }

    /// Alias for per-face material assignment.
    pub fn set_face_material(&mut self, mesh: Handle, face: usize, slot: usize) -> Result<()> {
        self.set_material_index(mesh, face, slot)
    }
}

fn range_error(message: impl Into<String>) -> ShimError {
    ShimError::range(message.into())
}

fn mesh_slots_edit_from_blend(blend: &Blend<'_>, mesh_id: u64) -> Vec<u64> {
    blend
        .get(mesh_id)
        .filter(|value| matches!(value.ty(), "Mesh" | "Curves" | "Volume" | "PointCloud"))
        .map(|value| mesh_materials_value(blend, value))
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::super::{Kind, NativeEngine, ResetSpec, Result, ShimError};

    fn factory() -> Result<NativeEngine> {
        NativeEngine::from_bytes(
            &ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()?,
        )
    }

    #[test]
    fn append_set_remove_mesh_slots_sync_users_and_faces() -> Result<()> {
        let mut engine = factory()?;
        let cube = engine.find(Kind::Object, "Cube")?;
        let mesh = engine.find(Kind::Mesh, "Cube")?;
        let paint = engine.create(Kind::Material, "Paint")?;
        let ink = engine.create(Kind::Material, "Ink")?;
        let pointer_size = engine.document().header().pointer_size;

        engine.append_material(mesh, paint)?;
        assert_eq!(engine.material_slots(mesh)?, vec![Some(paint)]);
        assert_eq!(engine.material_slots(cube)?, vec![Some(paint)]);
        assert_eq!(engine.value(mesh)?.int("totcol"), 1);
        assert_eq!(engine.value(cube)?.int("totcol"), 1);

        engine.append_material(cube, ink)?;
        assert_eq!(engine.material_slots(mesh)?, vec![Some(paint), Some(ink)]);
        assert_eq!(engine.material_slots(cube)?, vec![Some(paint), Some(ink)]);
        assert_eq!(
            engine.value(mesh)?.data("mat").unwrap().len(),
            2 * pointer_size
        );
        assert_eq!(
            engine.value(cube)?.data("mat").unwrap().len(),
            2 * pointer_size
        );
        assert_eq!(&engine.value(cube)?.data("matbits").unwrap()[..2], &[0, 0]);

        engine.set_material_slot(mesh, 0, None)?;
        assert_eq!(engine.material_slots(mesh)?, vec![None, Some(ink)]);
        assert_eq!(engine.material_slots(cube)?, vec![None, Some(ink)]);

        engine.set_material_index(mesh, 1, 1)?;
        assert_eq!(engine.material_indices(mesh)?, vec![0, 1, 0, 0, 0, 0]);
        assert_eq!(
            engine.document().mesh(mesh.old())?.material_indices,
            vec![0, 1, 0, 0, 0, 0]
        );

        engine.remove_material_slot(cube, 0)?;
        assert_eq!(engine.material_slots(mesh)?, vec![Some(ink)]);
        assert_eq!(engine.material_slots(cube)?, vec![Some(ink)]);
        assert_eq!(engine.material_indices(mesh)?, vec![0, 0, 0, 0, 0, 0]);
        assert_eq!(engine.value(mesh)?.int("totcol"), 1);
        assert_eq!(engine.value(cube)?.int("totcol"), 1);
        assert_eq!(engine.value(cube)?.data("matbits").unwrap()[0], 0);

        engine.remove_material_slot(mesh, 0)?;
        assert!(engine.material_slots(mesh)?.is_empty());
        assert!(engine.material_slots(cube)?.is_empty());
        assert_eq!(engine.value(mesh)?.int("totcol"), 0);
        assert_eq!(engine.value(cube)?.int("totcol"), 0);
        assert_eq!(engine.value(mesh)?.ptr("mat"), 0);
        assert_eq!(engine.value(cube)?.ptr("mat"), 0);
        assert_eq!(engine.value(cube)?.ptr("matbits"), 0);
        assert!(
            engine
                .material_indices(mesh)?
                .iter()
                .all(|&index| index == 0)
        );
        Ok(())
    }

    #[test]
    fn invalid_slot_operations_are_rejected_without_editing() -> Result<()> {
        let mut engine = factory()?;
        let mesh = engine.find(Kind::Mesh, "Cube")?;
        let paint = engine.create(Kind::Material, "Paint")?;
        let before = engine.checkpoint();
        assert!(engine.remove_material_slot(mesh, 0).is_err());
        assert!(engine.set_material_slot(mesh, 0, Some(paint)).is_err());
        assert!(engine.set_face_material(mesh, 99, 0).is_err());
        assert!(!engine.diff(&before).authored_changed);
        engine.append_material(mesh, paint)?;
        assert!(engine.set_material_slot(mesh, 0, Some(mesh)).is_err());
        assert!(engine.set_face_material(mesh, 0, 1).is_err());
        Ok(())
    }

    #[test]
    fn enable_nodes_creates_one_embedded_shader_tree() -> Result<()> {
        let mut engine = factory()?;
        let material = engine.create(Kind::Material, "Shiny")?;
        assert_eq!(engine.value(material)?.int("use_nodes"), 1);
        assert!(engine.value(material)?.follow("nodetree").is_some());
        engine.remove_node_tree(material)?;
        assert_eq!(engine.value(material)?.int("use_nodes"), 0);
        assert!(engine.value(material)?.follow("nodetree").is_none());

        engine.enable_nodes(material)?;
        let tree_old = {
            let value = engine.value(material)?;
            assert_eq!(value.int("use_nodes"), 1);
            let tree = value
                .follow("nodetree")
                .filter(|tree| tree.ty() == "bNodeTree")
                .ok_or_else(|| ShimError::missing("missing embedded node tree"))?;
            assert!(
                tree.list("nodes")
                    .any(|node| node.string("idname") == "ShaderNodeBsdfPrincipled")
            );
            assert!(
                tree.list("nodes")
                    .any(|node| node.string("idname") == "ShaderNodeOutputMaterial")
            );
            assert_eq!(tree.list("links").count(), 1);
            tree.old()
        };

        engine.enable_nodes(material)?;
        assert_eq!(engine.value(material)?.ptr("nodetree"), tree_old);
        let typed = engine
            .document()
            .materials()
            .find(|material| material.name == "Shiny")
            .ok_or_else(|| ShimError::missing("missing typed material"))?;
        assert!(typed.use_nodes);
        assert!(typed.node_tree().is_some());
        assert!(typed.bsdf().is_some());
        Ok(())
    }

    #[test]
    fn enable_nodes_emits_full_principled_and_output_sockets() -> Result<()> {
        let mut engine = factory()?;
        let material = engine.create(Kind::Material, "Glow")?;
        engine.enable_nodes(material)?;
        let tree = engine
            .node_tree(material)?
            .ok_or_else(|| ShimError::missing("missing node tree"))?;
        let output = engine.find_node(tree, "Material Output")?;
        let bsdf = engine.find_node(tree, "Principled BSDF")?;

        let expected_output = ["Surface", "Volume", "Displacement", "Thickness"];
        let output_inputs = engine.inputs(output)?;
        let output_names: Vec<String> = output_inputs
            .iter()
            .map(|&socket| Ok(engine.value(socket)?.string("identifier").to_owned()))
            .collect::<Result<_>>()?;
        assert_eq!(output_names, expected_output);

        let expected_bsdf = [
            "Base Color",
            "Metallic",
            "Roughness",
            "IOR",
            "Alpha",
            "Thin Wall",
            "Normal",
            "Weight",
            "Diffuse Roughness",
            "Subsurface Weight",
            "Subsurface Radius",
            "Subsurface Scale",
            "Subsurface IOR",
            "Subsurface Anisotropy",
            "Specular IOR Level",
            "Specular Tint",
            "Anisotropic",
            "Anisotropic Rotation",
            "Tangent",
            "Transmission Weight",
            "Transmission Dispersion Scale",
            "Transmission Dispersion Abbe Number",
            "Coat Weight",
            "Coat Roughness",
            "Coat IOR",
            "Coat Tint",
            "Coat Normal",
            "Sheen Weight",
            "Sheen Roughness",
            "Sheen Tint",
            "Emission Color",
            "Emission Strength",
            "Thin Film Thickness",
            "Thin Film IOR",
        ];
        let bsdf_inputs = engine.inputs(bsdf)?;
        let bsdf_names: Vec<String> = bsdf_inputs
            .iter()
            .map(|&socket| Ok(engine.value(socket)?.string("identifier").to_owned()))
            .collect::<Result<_>>()?;
        assert_eq!(bsdf_names, expected_bsdf);

        let emission = engine.find_socket(bsdf, "Emission Color")?;
        let default = engine.value(emission)?.follow("default_value").unwrap();
        assert_eq!(default.floats::<4>("value"), [1.0, 1.0, 1.0, 1.0]);
        let strength = engine.find_socket(bsdf, "Emission Strength")?;
        assert_eq!(
            engine
                .value(strength)?
                .follow("default_value")
                .unwrap()
                .floats::<1>("value"),
            [0.0]
        );
        let thin = engine.find_socket(bsdf, "Thin Wall")?;
        assert_eq!(
            engine
                .value(thin)?
                .follow("default_value")
                .unwrap()
                .int("value"),
            0
        );
        let radius = engine.find_socket(bsdf, "Subsurface Radius")?;
        let radius_value = engine
            .value(radius)?
            .follow("default_value")
            .unwrap()
            .floats::<4>("value");
        assert_eq!(&radius_value[..3], &[1.0, 0.2, 0.1]);
        assert!(engine.find_socket(output, "Volume").is_ok());
        Ok(())
    }

    #[test]
    fn material_slot_edits_respect_linked_mesh_and_users() -> Result<()> {
        use ba_data_abi::blend::{Compression, writer};
        use serde_json::json;

        let dir = tempfile::tempdir()?;
        let library = dir.path().join("props.blend");
        let mut source = writer::Scene::default();
        source.materials.push(writer::Shader {
            name: "Wood".into(),
            ..Default::default()
        });
        source.meshes.push(writer::MeshObject {
            name: "Prop".into(),
            geometry: writer::Geometry {
                positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                face_offsets: vec![0, 3],
                corner_verts: vec![0, 1, 2],
                ..Default::default()
            },
            ..Default::default()
        });
        std::fs::write(&library, source.encode(Compression::Raw)?)?;
        let path = library.to_string_lossy().into_owned();

        let mut engine = NativeEngine::new()?;
        let _: serde_json::Value = serde_json::from_str(
            &engine.library_json(
                "load",
                &json!({
                    "path": path,
                    "link": true,
                    "datablocks": {"objects": ["Prop"]},
                })
                .to_string(),
            )?,
        )?;
        let mesh = engine.find(Kind::Mesh, "Prop")?;
        assert_ne!(engine.value(mesh)?.ptr("id.lib"), 0);
        let linked_object = engine.find(Kind::Object, "Prop")?;
        assert_ne!(engine.value(linked_object)?.ptr("id.lib"), 0);
        let object = engine.create_object("Local", None)?;
        engine.edit(|e| {
            let key = super::super::edit::Key::id(object.old());
            e.ptr(key, "data", mesh.old())?;
            e.int(key, "type", 1)?;
            Ok(())
        })?;
        assert_eq!(engine.value(object)?.ptr("id.lib"), 0);
        let mesh_slots = engine.material_slots(mesh)?;
        assert_eq!(mesh_slots.len(), 1);
        let material = engine.create(Kind::Material, "New")?;

        engine.append_material(object, material)?;
        assert_eq!(
            engine.material_slots(object)?,
            vec![mesh_slots[0], Some(material)]
        );
        assert_eq!(engine.material_slots(mesh)?, mesh_slots);
        assert_eq!(engine.value(mesh)?.int("totcol"), 1);
        {
            let value = engine.value(object)?;
            assert_eq!(&value.data("matbits").unwrap()[..2], &[0, 1]);
            assert_eq!(
                value.pointers("mat").collect::<Vec<_>>(),
                vec![0, material.old()]
            );
        }

        engine.set_material_slot(object, 0, Some(material))?;
        assert_eq!(
            engine.material_slots(object)?,
            vec![Some(material), Some(material)]
        );
        assert_eq!(engine.material_slots(mesh)?, mesh_slots);
        assert_eq!(engine.value(mesh)?.int("totcol"), 1);
        {
            let value = engine.value(object)?;
            assert_eq!(&value.data("matbits").unwrap()[..2], &[1, 1]);
            assert_eq!(
                value.pointers("mat").collect::<Vec<_>>(),
                vec![material.old(), material.old()]
            );
        }

        let before = engine.checkpoint();
        assert_eq!(
            engine.remove_material_slot(object, 0).unwrap_err().kind,
            super::super::RNA_LINKED
        );
        assert_eq!(
            engine
                .set_material_slot(mesh, 0, Some(material))
                .unwrap_err()
                .kind,
            super::super::RNA_LINKED
        );
        assert_eq!(
            engine.append_material(mesh, material).unwrap_err().kind,
            super::super::RNA_LINKED
        );
        assert_eq!(
            engine
                .append_empty_material_slot(mesh)
                .unwrap_err()
                .kind,
            super::super::RNA_LINKED
        );
        assert_eq!(
            engine
                .set_material_slot(linked_object, 0, Some(material))
                .unwrap_err()
                .kind,
            super::super::RNA_LINKED
        );
        assert_eq!(
            engine
                .append_material(linked_object, material)
                .unwrap_err()
                .kind,
            super::super::RNA_LINKED
        );
        assert!(!engine.diff(&before).authored_changed);

        let mut engine = NativeEngine::new()?;
        let local_mesh = engine.create(Kind::Mesh, "LocalMesh")?;
        let _local = engine.create_object("LocalUser", Some(local_mesh))?;
        let linked = engine.create_object("LinkedUser", Some(local_mesh))?;
        let library_id = engine.create(Kind::Library, "lib")?;
        engine.edit(|e| {
            e.ptr(
                super::super::edit::Key::id(linked.old()),
                "id.lib",
                library_id.old(),
            )?;
            Ok(())
        })?;
        let material = engine.create(Kind::Material, "Paint")?;
        let before = engine.checkpoint();
        let err = engine.append_material(local_mesh, material).unwrap_err();
        assert_eq!(err.kind, super::super::RNA_LINKED);
        assert!(!engine.diff(&before).authored_changed);
        assert_eq!(engine.value(linked)?.int("totcol"), 0);
        Ok(())
    }

    #[test]
    fn local_object_over_linked_mesh_edits_object_slots() -> Result<()> {
        let mut engine = factory()?;
        let mesh = engine.create(Kind::Mesh, "Shared")?;
        let base = engine.create(Kind::Material, "Base")?;
        engine.append_material(mesh, base)?;
        let object = engine.create_object("Local", Some(mesh))?;
        let library = engine.create(Kind::Library, "lib")?;
        engine.edit(|e| {
            e.ptr(
                super::super::edit::Key::id(mesh.old()),
                "id.lib",
                library.old(),
            )?;
            Ok(())
        })?;
        assert_ne!(engine.value(mesh)?.ptr("id.lib"), 0);
        assert_eq!(engine.value(object)?.ptr("id.lib"), 0);
        let material = engine.create(Kind::Material, "Paint")?;
        let mesh_slots = engine.material_slots(mesh)?;
        assert_eq!(mesh_slots, vec![Some(base)]);

        engine.set_material_slot(object, 0, Some(material))?;
        assert_eq!(engine.material_slots(object)?, vec![Some(material)]);
        assert_eq!(engine.material_slots(mesh)?, mesh_slots);
        assert_eq!(engine.value(mesh)?.int("totcol"), 1);
        {
            let value = engine.value(object)?;
            assert_eq!(value.data("matbits").unwrap()[0], 1);
            assert_eq!(
                value.pointers("mat").collect::<Vec<_>>(),
                vec![material.old()]
            );
        }

        engine.append_material(object, base)?;
        engine.append_empty_material_slot(object)?;
        assert_eq!(
            engine.material_slots(object)?,
            vec![Some(material), Some(base), None]
        );
        assert_eq!(engine.material_slots(mesh)?, mesh_slots);
        assert_eq!(engine.value(mesh)?.int("totcol"), 1);
        {
            let value = engine.value(object)?;
            assert_eq!(&value.data("matbits").unwrap()[..3], &[1, 1, 1]);
            assert_eq!(
                value.pointers("mat").collect::<Vec<_>>(),
                vec![material.old(), base.old(), 0]
            );
        }

        assert_eq!(
            engine
                .set_material_slot(mesh, 0, Some(material))
                .unwrap_err()
                .kind,
            super::super::RNA_LINKED
        );
        assert_eq!(
            engine.append_material(mesh, base).unwrap_err().kind,
            super::super::RNA_LINKED
        );
        Ok(())
    }

    #[test]
    fn assigning_a_mesh_keeps_object_linked_slots() -> Result<()> {
        let mut engine = factory()?;
        let cube = engine.find(Kind::Object, "Cube")?;
        let base = engine.create(Kind::Material, "Base")?;
        let over = engine.create(Kind::Material, "Over")?;
        engine.append_material(cube, base)?;
        engine.edit(|e| super::write_object_table(e, cube.old(), &[over.old()], &[1], 1))?;
        assert_eq!(engine.material_slots(cube)?, vec![Some(over)]);
        let other = engine.create(Kind::Mesh, "Other")?;
        engine.append_material(other, base)?;
        engine.append_material(other, base)?;
        engine.set_ptr(cube, "data", Some(other))?;
        assert_eq!(engine.material_slots(cube)?, vec![Some(over), Some(base)]);
        assert_eq!(engine.value(cube)?.data("matbits").unwrap()[..2], [1, 0]);
        Ok(())
    }
}
