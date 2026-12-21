//! Material slots, per-face material assignment and embedded shader node trees.
//!
//! Geometry and objects keep parallel material pointer arrays (`mat`), byte
//! per-slot link flags on objects (`matbits`), and their counts (`totcol`);
//! face material indices live in the mesh `material_index` attribute. Each
//! mutation rewrites those arrays at their exact size, syncs every object that
//! shares the mesh, and leaves no index or material pointer dangling.
use super::edit::{Edit, Key};
use super::{BA_ERR_INVALID_ARG, Handle, Kind, NativeEngine, RNA_INDEX, Result, ShimError};
use ba_blend::{Blend, Endian, Header, Value};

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
        .filter(|data| data.ty() == "Mesh")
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
        .block(old)
        .copied()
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
    if value.ty() != "Mesh" {
        return Err(ShimError::value("expected a mesh"));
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
    let data = value.follow("data").filter(|data| data.ty() == "Mesh");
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
    let users: Vec<u64> = edit
        .file
        .ids("OB")
        .filter(|object| object.ptr("data") == mesh_id)
        .map(Value::old)
        .collect();
    for object_id in users {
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

fn append_mesh_slot_edit(edit: &mut Edit, mesh_id: u64, material: u64) -> Result<()> {
    let mut materials = mesh_slots_edit(edit, mesh_id)?;
    if materials.len() >= MAX_MATERIAL_SLOTS {
        return Err(ShimError::range("too many material slots"));
    }
    materials.push(material);
    write_mesh_table(edit, mesh_id, &materials)?;
    sync_mesh_users(edit, mesh_id, materials.len(), None)
}

fn append_object_slot_edit(edit: &mut Edit, object_id: u64, material: u64) -> Result<()> {
    let state = object_slots_edit(edit, object_id)?;
    if let Some(mesh_id) = state.mesh_id {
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
        .and_then(|value| value.block(old).copied())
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
    let old_attr_count = usize::try_from(value.int("attribute_storage.dna_attributes_num").max(0))
        .unwrap_or(0)
        .min(65536);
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
    let mut indices = edit.file.mesh(mesh_id)?.material_indices;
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
) -> Result<()> {
    let state = object_slots_edit(edit, object_id)?;
    if index >= state.object.len() {
        return Err(index_error("material slot index out of range"));
    }
    if state.mesh_id.is_some() && state.bits[index] != 0 {
        let mut materials = state.object;
        materials[index] = material;
        let actcol = clamp_actcol(edit, object_id, materials.len())?;
        return write_object_table(edit, object_id, &materials, &state.bits, actcol);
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
    Color([f32; 4]),
    Float { factor: bool, value: f32 },
    Vector,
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
            SocketValueSpec::Vector => {
                let key = edit.add(material_id, "bNodeSocketValueVector", 1)?;
                edit.int(key, "subtype", 0)?;
                edit.floats(key, "value", &[0.0; 4])?;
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

fn write_shader_tree(
    edit: &mut Edit,
    material_id: u64,
    base_color: [f32; 4],
    roughness: f32,
    metallic: f32,
) -> Result<Key> {
    let tree = edit.add(material_id, "bNodeTree", 1)?;
    edit.string(tree, "id.name", "NTShader Nodetree")?;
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
    let inputs = [
        SocketSpec::input("Base Color", "Base Color", 2, "NodeSocketColor")
            .value(SocketValueSpec::Color(base_color)),
        SocketSpec::input("Metallic", "Metallic", 0, "NodeSocketFloatFactor")
            .value(factor(metallic)),
        SocketSpec::input("Roughness", "Roughness", 0, "NodeSocketFloatFactor")
            .value(factor(roughness)),
        SocketSpec::input("Normal", "Normal", 1, "NodeSocketVector").value(SocketValueSpec::Vector),
        SocketSpec::input("IOR", "IOR", 0, "NodeSocketFloat").value(scalar(1.5)),
        SocketSpec::input("Alpha", "Alpha", 0, "NodeSocketFloatFactor").value(factor(1.0)),
        SocketSpec::input(
            "Specular IOR Level",
            "Specular IOR Level",
            0,
            "NodeSocketFloatFactor",
        )
        .value(factor(0.5)),
        SocketSpec::input("Subsurface Scale", "Subsurface Scale", 0, "NodeSocketFloat")
            .value(scalar(0.005)),
        SocketSpec::input("Subsurface IOR", "Subsurface IOR", 0, "NodeSocketFloat")
            .value(scalar(1.4)),
        SocketSpec::input(
            "Transmission Dispersion Abbe Number",
            "Transmission Dispersion Abbe Number",
            0,
            "NodeSocketFloat",
        )
        .value(scalar(20.0)),
        SocketSpec::input(
            "Coat Roughness",
            "Coat Roughness",
            0,
            "NodeSocketFloatFactor",
        )
        .value(factor(0.03)),
        SocketSpec::input("Coat IOR", "Coat IOR", 0, "NodeSocketFloat").value(scalar(1.5)),
        SocketSpec::input(
            "Sheen Roughness",
            "Sheen Roughness",
            0,
            "NodeSocketFloatFactor",
        )
        .value(factor(0.5)),
        SocketSpec::input("Thin Film IOR", "Thin Film IOR", 0, "NodeSocketFloat")
            .value(scalar(1.33)),
        SocketSpec::input("Weight", "Weight", 0, "NodeSocketFloatFactor").value(factor(0.0)),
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
            Kind::Mesh => mesh_materials_value(blend, value),
            Kind::Object => object_materials_value(blend, value),
            _ => return Err(ShimError::value("expected a mesh or object")),
        };
        Ok(materials
            .into_iter()
            .map(|old| resolve_material(self, old))
            .collect())
    }

    /// Append a material to a mesh's (or object's) material slot table.
    pub fn append_material(&mut self, handle: Handle, material: Handle) -> Result<()> {
        check_material(self, material)?;
        if !matches!(self.kind(handle)?, Kind::Mesh | Kind::Object) {
            return Err(ShimError::value("expected a mesh or object"));
        }
        self.writable(handle)?;
        self.check_driven(handle, "material_slots")?;
        let kind = self.kind(handle)?;
        let object_id = handle.old();
        let material_id = material.old();
        self.edit(|edit| match kind {
            Kind::Mesh => append_mesh_slot_edit(edit, object_id, material_id),
            Kind::Object => append_object_slot_edit(edit, object_id, material_id),
            _ => Err(ShimError::value("expected a mesh or object")),
        })
    }

    /// Remove a material slot and clear/remap every face material index.
    pub fn remove_material_slot(&mut self, handle: Handle, index: usize) -> Result<()> {
        if !matches!(self.kind(handle)?, Kind::Mesh | Kind::Object) {
            return Err(ShimError::value("expected a mesh or object"));
        }
        self.writable(handle)?;
        self.check_driven(handle, &format!("material_slots[{index}]"))?;
        let kind = self.kind(handle)?;
        let id = handle.old();
        self.edit(|edit| match kind {
            Kind::Mesh => remove_mesh_slot_edit(edit, id, index),
            Kind::Object => remove_object_slot_edit(edit, id, index),
            _ => Err(ShimError::value("expected a mesh or object")),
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
        if !matches!(self.kind(handle)?, Kind::Mesh | Kind::Object) {
            return Err(ShimError::value("expected a mesh or object"));
        }
        self.writable(handle)?;
        self.check_driven(handle, &format!("material_slots[{index}].material"))?;
        let kind = self.kind(handle)?;
        let id = handle.old();
        let material_id = material.map_or(0, Handle::old);
        self.edit(|edit| match kind {
            Kind::Mesh => set_mesh_slot_edit(edit, id, index, material_id),
            Kind::Object => set_object_slot_edit(edit, id, index, material_id),
            _ => Err(ShimError::value("expected a mesh or object")),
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
        .filter(|value| value.ty() == "Mesh")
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
}
