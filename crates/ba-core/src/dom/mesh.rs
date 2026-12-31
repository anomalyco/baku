//! Native mesh geometry reads, rewrites and BMesh operations.
//!
//! Geometry replacement rebuilds the 5.3 AttributeStorage graph with fresh
//! DATA blocks while preserving the Mesh ID, its material slots, UV name
//! pointers and every unrelated attribute whose domain still matches. Features
//! that cannot be rewritten losslessly (shape keys, legacy CustomData layers,
//! or attributes whose element count would change) are refused before editing.

use super::{Edit, Handle, Key, Kind, NativeEngine, Result, ShimError};
use ba_data_abi::blend::{Blend, Endian, Header, Value};
use glam::{Vec2, Vec3};
use serde_json::{Value as Json, json};
use std::collections::{HashMap, HashSet};

const CD_MDEFORMVERT: i64 = 2;
const DT_BOOL: i16 = 0;
const DT_INT32: i16 = 3;
const DT_INT32_2D: i16 = 4;
const DT_FLOAT: i16 = 5;
const DT_FLOAT2: i16 = 6;
const DT_FLOAT3: i16 = 7;
const DT_COLOR_BYTE: i16 = 9;
const DT_COLOR_FLOAT: i16 = 10;

const DOMAIN_POINT: i8 = 0;
const DOMAIN_EDGE: i8 = 1;
const DOMAIN_FACE: i8 = 2;
const DOMAIN_CORNER: i8 = 3;

/// Validated polygon geometry used to replace a mesh's topology and layers.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshGeometry {
    pub positions: Vec<[f32; 3]>,
    pub edges: Vec<[i32; 2]>,
    pub face_offsets: Vec<i32>,
    pub corner_verts: Vec<i32>,
    pub uvs: Vec<[f32; 2]>,
    pub material_indices: Vec<i32>,
    pub sharp_face: Vec<bool>,
    pub sharp_edge: Vec<bool>,
}

impl MeshGeometry {
    fn from_blend(mesh: &ba_data_abi::blend::mesh::Mesh) -> Self {
        Self {
            positions: mesh.positions.clone(),
            edges: mesh.edges.clone(),
            face_offsets: mesh.face_offsets.clone(),
            corner_verts: mesh.corner_verts.clone(),
            uvs: mesh.uvs.as_ref().to_vec(),
            material_indices: mesh.material_indices.clone(),
            sharp_face: mesh.sharp_face.clone(),
            sharp_edge: mesh.sharp_edge.clone(),
        }
    }
}

struct BuiltGeometry {
    positions: Vec<[f32; 3]>,
    edges: Vec<[i32; 2]>,
    corner_verts: Vec<i32>,
    corner_edges: Vec<i32>,
    face_offsets: Vec<i32>,
    face_count: usize,
    uvs: Vec<[f32; 2]>,
    material_indices: Vec<i32>,
    sharp_face: Vec<bool>,
    sharp_edge: Vec<bool>,
}

impl BuiltGeometry {
    fn counts(&self) -> [usize; 4] {
        [
            self.positions.len(),
            self.edges.len(),
            self.face_count,
            self.corner_verts.len(),
        ]
    }

    fn domain_count(&self, domain: i8) -> Option<usize> {
        match domain {
            DOMAIN_POINT => Some(self.positions.len()),
            DOMAIN_EDGE => Some(self.edges.len()),
            DOMAIN_FACE => Some(self.face_count),
            DOMAIN_CORNER => Some(self.corner_verts.len()),
            _ => None,
        }
    }
}

struct AttrSchema {
    header: Header,
    attr_size: usize,
    attr_name: usize,
    attr_type: usize,
    attr_domain: usize,
    attr_storage: usize,
    attr_data: usize,
    array_size: usize,
    array_data: usize,
    array_len: usize,
    array_single: usize,
    single_size: usize,
    single_data: usize,
}

fn schema_field(dna: &ba_data_abi::blend::Dna, sdna: usize, name: &str) -> Result<usize> {
    dna.field(sdna, name)
        .map(|field| field.offset)
        .ok_or_else(|| ShimError::unsupported(format!("blend schema has no field {name}")))
}

fn attr_schema(doc: &Blend<'_>) -> Result<AttrSchema> {
    let dna = doc.dna();
    let header = doc.header();
    let attr = dna
        .find("Attribute")
        .ok_or_else(|| ShimError::unsupported("blend schema has no Attribute type"))?;
    let array = dna
        .find("AttributeArray")
        .ok_or_else(|| ShimError::unsupported("blend schema has no AttributeArray type"))?;
    let single = dna
        .find("AttributeSingle")
        .ok_or_else(|| ShimError::unsupported("blend schema has no AttributeSingle type"))?;
    let struct_size = |sdna: usize| {
        dna.structure(sdna)
            .map(|structure| structure.size)
            .ok_or_else(|| ShimError::unsupported("blend schema has an invalid structure"))
    };
    Ok(AttrSchema {
        header,
        attr_size: struct_size(attr)?,
        attr_name: schema_field(dna, attr, "name")?,
        attr_type: schema_field(dna, attr, "data_type")?,
        attr_domain: schema_field(dna, attr, "domain")?,
        attr_storage: schema_field(dna, attr, "storage_type")?,
        attr_data: schema_field(dna, attr, "data")?,
        array_size: struct_size(array)?,
        array_data: schema_field(dna, array, "data")?,
        array_len: schema_field(dna, array, "size")?,
        array_single: schema_field(dna, array, "is_single")?,
        single_size: struct_size(single)?,
        single_data: schema_field(dna, single, "data")?,
    })
}

fn read_ptr(bytes: &[u8], offset: usize, header: Header) -> Result<u64> {
    let width = header.pointer_size;
    let raw = bytes
        .get(offset..offset + width)
        .ok_or_else(|| ShimError::invalid("attribute pointer outside record"))?;
    Ok(match (width, header.endian) {
        (4, Endian::Little) => u32::from_le_bytes(raw.try_into().unwrap()) as u64,
        (4, Endian::Big) => u32::from_be_bytes(raw.try_into().unwrap()) as u64,
        (_, Endian::Little) => u64::from_le_bytes(raw.try_into().unwrap()),
        (_, Endian::Big) => u64::from_be_bytes(raw.try_into().unwrap()),
    })
}

fn read_i64(bytes: &[u8], offset: usize, header: Header) -> Result<i64> {
    let raw: [u8; 8] = bytes
        .get(offset..offset + 8)
        .and_then(|slice| slice.try_into().ok())
        .ok_or_else(|| ShimError::invalid("attribute size outside record"))?;
    Ok(match header.endian {
        Endian::Little => i64::from_le_bytes(raw),
        Endian::Big => i64::from_be_bytes(raw),
    })
}

fn read_i16(bytes: &[u8], offset: usize, header: Header) -> Result<i16> {
    let raw: [u8; 2] = bytes
        .get(offset..offset + 2)
        .and_then(|slice| slice.try_into().ok())
        .ok_or_else(|| ShimError::invalid("attribute type outside record"))?;
    Ok(match header.endian {
        Endian::Little => i16::from_le_bytes(raw),
        Endian::Big => i16::from_be_bytes(raw),
    })
}

fn put_ptr(bytes: &mut [u8], offset: usize, value: u64, header: Header) -> Result<()> {
    let width = header.pointer_size;
    let dst = bytes
        .get_mut(offset..offset + width)
        .ok_or_else(|| ShimError::invalid("attribute pointer outside record"))?;
    match (width, header.endian) {
        (4, Endian::Little) => dst.copy_from_slice(&(value as u32).to_le_bytes()),
        (4, Endian::Big) => dst.copy_from_slice(&(value as u32).to_be_bytes()),
        (_, Endian::Little) => dst.copy_from_slice(&value.to_le_bytes()),
        (_, Endian::Big) => dst.copy_from_slice(&value.to_be_bytes()),
    }
    Ok(())
}

fn put_i16(bytes: &mut [u8], offset: usize, value: i16, header: Header) -> Result<()> {
    let dst = bytes
        .get_mut(offset..offset + 2)
        .ok_or_else(|| ShimError::invalid("attribute type outside record"))?;
    match header.endian {
        Endian::Little => dst.copy_from_slice(&value.to_le_bytes()),
        Endian::Big => dst.copy_from_slice(&value.to_be_bytes()),
    }
    Ok(())
}

fn put_i64(bytes: &mut [u8], offset: usize, value: i64, header: Header) -> Result<()> {
    let dst = bytes
        .get_mut(offset..offset + 8)
        .ok_or_else(|| ShimError::invalid("attribute size outside record"))?;
    match header.endian {
        Endian::Little => dst.copy_from_slice(&value.to_le_bytes()),
        Endian::Big => dst.copy_from_slice(&value.to_be_bytes()),
    }
    Ok(())
}

fn encode_i32(values: &[i32], endian: Endian) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for value in values {
        match endian {
            Endian::Little => out.extend_from_slice(&value.to_le_bytes()),
            Endian::Big => out.extend_from_slice(&value.to_be_bytes()),
        }
    }
    out
}

fn encode_i32_pairs(values: &[[i32; 2]], endian: Endian) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 8);
    for pair in values {
        for value in pair {
            match endian {
                Endian::Little => out.extend_from_slice(&value.to_le_bytes()),
                Endian::Big => out.extend_from_slice(&value.to_be_bytes()),
            }
        }
    }
    out
}

fn encode_positions(values: &[[f32; 3]], endian: Endian) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 12);
    for position in values {
        for value in position {
            match endian {
                Endian::Little => out.extend_from_slice(&value.to_le_bytes()),
                Endian::Big => out.extend_from_slice(&value.to_be_bytes()),
            }
        }
    }
    out
}

fn encode_uvs(values: &[[f32; 2]], endian: Endian) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 8);
    for uv in values {
        for value in uv {
            match endian {
                Endian::Little => out.extend_from_slice(&value.to_le_bytes()),
                Endian::Big => out.extend_from_slice(&value.to_be_bytes()),
            }
        }
    }
    out
}

fn encode_bools(values: &[bool]) -> Vec<u8> {
    values.iter().map(|&value| u8::from(value)).collect()
}

fn edge_key(a: i32, b: i32) -> (i32, i32) {
    if a < b { (a, b) } else { (b, a) }
}

fn build_geometry(input: &MeshGeometry, material_slots: i64) -> Result<BuiltGeometry> {
    let n = input.positions.len();
    if n > i32::MAX as usize
        || input.corner_verts.len() > i32::MAX as usize
        || input.edges.len() > i32::MAX as usize
    {
        return Err(ShimError::range("mesh exceeds index limits"));
    }
    if input
        .positions
        .iter()
        .any(|position| position.iter().any(|value| !value.is_finite()))
    {
        return Err(ShimError::value("non-finite vertex position"));
    }
    if !input.uvs.is_empty() && input.uvs.iter().any(|uv| uv.iter().any(|v| !v.is_finite())) {
        return Err(ShimError::value("non-finite uv"));
    }

    let mut edges: Vec<[i32; 2]> = Vec::with_capacity(input.edges.len());
    let mut edge_lookup: HashMap<(i32, i32), i32> = HashMap::new();
    for &[a, b] in &input.edges {
        if a < 0 || b < 0 || a as usize >= n || b as usize >= n {
            return Err(ShimError::value("edge vertex index out of range"));
        }
        let key = edge_key(a, b);
        if edge_lookup.contains_key(&key) {
            return Err(ShimError::value("duplicate edge"));
        }
        let index = i32::try_from(edges.len()).map_err(|_| ShimError::range("too many edges"))?;
        edge_lookup.insert(key, index);
        edges.push([a, b]);
    }

    let corner_count = input.corner_verts.len();
    let face_count = if input.face_offsets.is_empty() {
        if corner_count != 0 {
            return Err(ShimError::value("missing face offsets"));
        }
        0
    } else {
        if input.face_offsets.iter().any(|&offset| offset < 0) {
            return Err(ShimError::value("negative face offset"));
        }
        if input.face_offsets[0] != 0
            || usize::try_from(*input.face_offsets.last().unwrap()).unwrap_or(usize::MAX)
                != corner_count
        {
            return Err(ShimError::value("invalid face offsets"));
        }
        for pair in input.face_offsets.windows(2) {
            if pair[1] < pair[0] || pair[1] - pair[0] < 3 {
                return Err(ShimError::value("invalid face offset span"));
            }
        }
        input.face_offsets.len() - 1
    };
    if face_count > i32::MAX as usize {
        return Err(ShimError::range("too many faces"));
    }
    if !input.material_indices.is_empty() && input.material_indices.len() != face_count {
        return Err(ShimError::value(
            "material index count does not match faces",
        ));
    }
    if !input.sharp_face.is_empty() && input.sharp_face.len() != face_count {
        return Err(ShimError::value("sharp face count does not match faces"));
    }
    if !input.uvs.is_empty() && input.uvs.len() != corner_count {
        return Err(ShimError::value("uv count does not match corner count"));
    }
    for &vertex in &input.corner_verts {
        if vertex < 0 || vertex as usize >= n {
            return Err(ShimError::value("corner vertex index out of range"));
        }
    }
    let slots = material_slots.max(0);
    for &index in &input.material_indices {
        if index < 0 || (slots == 0 && index != 0) || (slots > 0 && i64::from(index) >= slots) {
            return Err(ShimError::range("material slot index out of range"));
        }
    }

    let corner_verts = input.corner_verts.clone();
    let face_offsets = if face_count == 0 {
        Vec::new()
    } else {
        input.face_offsets.clone()
    };
    let face_count = face_offsets.len().saturating_sub(1);

    let old_edge_count = edges.len();
    let mut corner_edges = Vec::with_capacity(corner_verts.len());
    for pair in face_offsets.windows(2) {
        let start = usize::try_from(pair[0]).unwrap();
        let end = usize::try_from(pair[1]).unwrap();
        for corner in start..end {
            let a = corner_verts[corner];
            let b = corner_verts[if corner + 1 == end { start } else { corner + 1 }];
            let key = edge_key(a, b);
            let index = if let Some(&index) = edge_lookup.get(&key) {
                index
            } else {
                if edges.len() >= i32::MAX as usize {
                    return Err(ShimError::range("too many edges"));
                }
                let index = i32::try_from(edges.len()).unwrap();
                edge_lookup.insert(key, index);
                edges.push([a, b]);
                index
            };
            corner_edges.push(index);
        }
    }
    let sharp_edge = if input.sharp_edge.is_empty() {
        Vec::new()
    } else if input.sharp_edge.len() == edges.len()
        || input.sharp_edge.len() == old_edge_count
    {
        let mut flags = input.sharp_edge.clone();
        if flags.len() < edges.len() {
            flags.resize(edges.len(), false);
        }
        flags
    } else {
        return Err(ShimError::value("sharp edge count does not match edges"));
    };

    let material_indices = input.material_indices.clone();
    let sharp_face = input.sharp_face.clone();
    let uvs = input.uvs.clone();

    Ok(BuiltGeometry {
        positions: input.positions.clone(),
        edges,
        corner_verts,
        corner_edges,
        face_offsets,
        face_count,
        uvs,
        material_indices,
        sharp_face,
        sharp_edge,
    })
}

struct OldAttr {
    name: String,
    data_type: i16,
    domain: i8,
    storage_type: i8,
    record: Vec<u8>,
    name_ptr: u64,
    data_ptr: u64,
    values_ptr: u64,
    array_size: i64,
    is_single: bool,
    known: bool,
}

impl OldAttr {
    fn refs(&self) -> impl Iterator<Item = u64> + '_ {
        [self.name_ptr, self.data_ptr, self.values_ptr]
            .into_iter()
            .filter(|&address| address != 0)
    }

    fn is_core(&self) -> bool {
        matches!(
            (self.name.as_str(), self.domain, self.data_type),
            ("position", DOMAIN_POINT, DT_FLOAT3)
                | (".edge_verts", DOMAIN_EDGE, DT_INT32_2D)
                | (".corner_vert", DOMAIN_CORNER, DT_INT32)
                | (".corner_edge", DOMAIN_CORNER, DT_INT32)
        )
    }
}

fn is_transient_selection(attr: &OldAttr) -> bool {
    matches!(
        (attr.name.as_str(), attr.domain, attr.data_type),
        (".select_vert", DOMAIN_POINT, DT_BOOL)
            | (".select_edge", DOMAIN_EDGE, DT_BOOL)
            | (".select_poly", DOMAIN_FACE, DT_BOOL)
            | (".uv_select_vert", DOMAIN_CORNER, DT_BOOL)
            | (".uv_select_edge", DOMAIN_CORNER, DT_BOOL)
            | (".uv_select_face", DOMAIN_FACE, DT_BOOL)
    )
}

struct UvPointers {
    active: u64,
    default: u64,
    stencil: u64,
    clone: u64,
    active_name: String,
    default_name: String,
}

struct Inspect {
    attrs: Vec<OldAttr>,
    array_old: u64,
    uv: UvPointers,
}

fn inspect_attrs(doc: &Blend<'_>, me: Value<'_>, schema: &AttrSchema) -> Result<Inspect> {
    let uv = UvPointers {
        active: me.ptr("active_uv_map_attribute"),
        default: me.ptr("default_uv_map_attribute"),
        stencil: me.ptr("stencil_uv_map_attribute"),
        clone: me.ptr("clone_uv_map_attribute"),
        active_name: me.string("active_uv_map_attribute").to_owned(),
        default_name: me.string("default_uv_map_attribute").to_owned(),
    };
    let count = me.int("attribute_storage.dna_attributes_num");
    if count < 0 {
        return Err(ShimError::invalid("negative mesh attribute count"));
    }
    let count = usize::try_from(count).map_err(|_| ShimError::range("mesh attribute count"))?;
    let array_old = me.ptr("attribute_storage.dna_attributes");
    if count == 0 {
        return Ok(Inspect {
            attrs: Vec::new(),
            array_old,
            uv,
        });
    }
    let block = me
        .block(array_old)
        .ok_or_else(|| ShimError::invalid("missing mesh attribute array"))?;
    let payload = doc.payload(block);
    let needed = count
        .checked_mul(schema.attr_size)
        .ok_or_else(|| ShimError::range("mesh attribute array size"))?;
    let payload = payload
        .get(..needed)
        .ok_or_else(|| ShimError::invalid("truncated mesh attribute array"))?;
    let mut attrs = Vec::with_capacity(count);
    for index in 0..count {
        let start = index * schema.attr_size;
        let record = payload[start..start + schema.attr_size].to_vec();
        let name_ptr = read_ptr(&record, schema.attr_name, schema.header)?;
        let name = if name_ptr == 0 {
            String::new()
        } else {
            let block = me
                .block(name_ptr)
                .ok_or_else(|| ShimError::invalid("missing mesh attribute name"))?;
            let bytes = doc.payload(block);
            let end = bytes
                .iter()
                .position(|&byte| byte == 0)
                .unwrap_or(bytes.len());
            std::str::from_utf8(&bytes[..end])
                .map_err(|_| ShimError::invalid("invalid mesh attribute name"))?
                .to_owned()
        };
        let data_type = read_i16(&record, schema.attr_type, schema.header)?;
        let domain = record[schema.attr_domain] as i8;
        let storage_type = record[schema.attr_storage] as i8;
        let data_ptr = read_ptr(&record, schema.attr_data, schema.header)?;
        let (values_ptr, array_size, is_single, known) = match storage_type {
            0 => {
                if data_ptr == 0 {
                    return Err(ShimError::invalid("missing mesh attribute storage"));
                }
                let block = me
                    .block(data_ptr)
                    .ok_or_else(|| ShimError::invalid("missing mesh attribute array"))?;
                let bytes = doc.payload(block);
                if bytes.len() < schema.array_size {
                    return Err(ShimError::invalid("truncated attribute array record"));
                }
                let values = read_ptr(bytes, schema.array_data, schema.header)?;
                let size = read_i64(bytes, schema.array_len, schema.header)?;
                let single = bytes[schema.array_single] != 0;
                (values, size, single, true)
            }
            1 => {
                if data_ptr == 0 {
                    return Err(ShimError::invalid("missing mesh attribute storage"));
                }
                let block = me
                    .block(data_ptr)
                    .ok_or_else(|| ShimError::invalid("missing mesh attribute single"))?;
                let bytes = doc.payload(block);
                if bytes.len() < schema.single_size {
                    return Err(ShimError::invalid("truncated attribute single record"));
                }
                let values = read_ptr(bytes, schema.single_data, schema.header)?;
                (values, 1, true, true)
            }
            _ => (0, -1, false, false),
        };
        attrs.push(OldAttr {
            name,
            data_type,
            domain,
            storage_type,
            record,
            name_ptr,
            data_ptr,
            values_ptr,
            array_size,
            is_single,
            known,
        });
    }
    Ok(Inspect {
        attrs,
        array_old,
        uv,
    })
}

fn require_modern_mesh(doc: &Blend<'_>, me: Value<'_>) -> Result<AttrSchema> {
    if me.ty() != "Mesh" {
        return Err(ShimError::invalid("expected a Mesh datablock"));
    }
    if me.field("attribute_storage").is_none() {
        return Err(ShimError::unsupported(
            "mesh rewrite requires Blender 5.3 AttributeStorage",
        ));
    }
    attr_schema(doc)
}

fn vdata_only_holds_weights(me: Value<'_>) -> Result<bool> {
    let Some(custom) = me.field("vdata") else {
        return Ok(true);
    };
    let raw_count = custom.int("totlayer");
    let layers = custom.ptr("layers");
    if raw_count <= 0 {
        return Ok(layers == 0);
    }
    let count =
        usize::try_from(raw_count).map_err(|_| ShimError::invalid("negative layer count"))?;
    if layers == 0 {
        return Ok(false);
    }
    let block = me
        .block(layers)
        .ok_or_else(|| ShimError::removed("missing custom data layers"))?;
    if block.sdna != 0 {
        for layer in custom.array("layers").take(count) {
            if layer.int("type") != CD_MDEFORMVERT {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    let dna = me.file().dna();
    let layer_sdna = dna
        .find("CustomDataLayer")
        .ok_or_else(|| ShimError::unsupported("missing SDNA type CustomDataLayer"))?;
    let layer_size = dna
        .structure(layer_sdna)
        .ok_or_else(|| ShimError::unsupported("missing SDNA structure CustomDataLayer"))?
        .size;
    let type_offset = dna
        .field(layer_sdna, "type")
        .map(|field| field.offset)
        .ok_or_else(|| ShimError::unsupported("missing SDNA field CustomDataLayer.type"))?;
    let bytes = me.file().payload(block);
    let header = me.header();
    for index in 0..count {
        let base = index
            .checked_mul(layer_size)
            .ok_or_else(|| ShimError::range("layer offset overflow"))?;
        let raw = bytes
            .get(base + type_offset..base + type_offset + 4)
            .and_then(|raw| <[u8; 4]>::try_from(raw).ok())
            .ok_or_else(|| ShimError::invalid("truncated custom data layer"))?;
        if i64::from(header.endian.u32(raw) as i32) != CD_MDEFORMVERT {
            return Ok(false);
        }
    }
    Ok(true)
}

fn require_rewritable_mesh(
    me: Value<'_>,
    new_counts: [usize; 4],
    preserve_bmesh_layers: bool,
) -> Result<()> {
    if !preserve_bmesh_layers && me.ptr("key") != 0 {
        return Err(ShimError::unsupported(
            "mesh rewrite does not support shape keys",
        ));
    }
    if ["mpoly", "mloop", "mvert", "medge"]
        .iter()
        .any(|field| me.ptr(field) != 0)
        || ["edata", "pdata", "ldata"].iter().any(|field| {
            me.field(field)
                .is_some_and(|custom| custom.int("totlayer") > 0 || custom.ptr("layers") != 0)
        })
    {
        return Err(ShimError::unsupported(
            "mesh rewrite does not support legacy CustomData layers",
        ));
    }
    let old_verts = me.int("totvert").max(0) as usize;
    let has_vdata = me
        .field("vdata")
        .is_some_and(|custom| custom.int("totlayer") > 0 || custom.ptr("layers") != 0);
    if has_vdata && !vdata_only_holds_weights(me)? {
        return Err(ShimError::unsupported(
            "mesh rewrite does not support legacy CustomData layers",
        ));
    }
    if !preserve_bmesh_layers {
        if (has_vdata || me.ptr("dvert") != 0) && new_counts[0] != old_verts {
            return Err(ShimError::unsupported(
                "mesh rewrite would not preserve vertex groups",
            ));
        }
        if me.list("vertex_group_names").next().is_some() && new_counts[0] != old_verts {
            return Err(ShimError::unsupported(
                "mesh rewrite would not preserve vertex groups",
            ));
        }
    }
    Ok(())
}

struct OutAttr {
    name: String,
    data_type: i16,
    domain: i8,
    count: usize,
    bytes: Vec<u8>,
    existing: Option<Vec<u8>>,
}

enum UvPlan {
    Unchanged,
    Clear,
    Keep {
        active: u64,
        default: u64,
        default_name: Option<String>,
    },
    Allocate {
        name: String,
    },
}

struct RewritePlan {
    owner: u64,
    schema: AttrSchema,
    attrs: Vec<OutAttr>,
    delete_addrs: Vec<u64>,
    counts: Vec<(&'static str, i64)>,
    poly_data: Option<Vec<u8>>,
    geometry_update: bool,
    uv: UvPlan,
    uv_fields: [bool; 4],
}

fn mesh_key(owner: u64) -> Key {
    Key::id(owner)
}

fn set_optional_ptr(
    e: &mut Edit<'_>,
    key: Key,
    field: &str,
    present: bool,
    addr: u64,
) -> Result<()> {
    if present {
        e.ptr(key, field, addr)?;
    }
    Ok(())
}

impl NativeEngine {
    fn mesh_target_read(&self, h: Handle) -> Result<Handle> {
        let value = self.value(h)?;
        if value.ty() == "Mesh" {
            return Ok(h);
        }
        if value.ty() == "Object" {
            if value.int("type") != 1 {
                return Err(ShimError::new(
                    super::BA_ERR_INVALID_STATE,
                    super::RNA_INVALID,
                    format!("Object '{}' is not a MESH", value.id_name()),
                ));
            }
            let data_old = value.ptr("data");
            if data_old == 0 {
                return Err(ShimError::new(
                    super::BA_ERR_INVALID_STATE,
                    super::RNA_INVALID,
                    format!("Object '{}' has no mesh data", value.id_name()),
                ));
            }
            let data = self.handle(Key::id(data_old))?;
            if self.value(data)?.ty() != "Mesh" {
                return Err(ShimError::new(
                    super::BA_ERR_INVALID_STATE,
                    super::RNA_INVALID,
                    format!("Object '{}' data is not a MESH", value.id_name()),
                ));
            }
            return Ok(data);
        }
        Err(ShimError::value(format!(
            "expected a mesh object or mesh, got {}",
            value.ty()
        )))
    }

    fn mesh_target_write(&self, h: Handle) -> Result<Handle> {
        let mesh = self.mesh_target_read(h)?;
        if mesh != h {
            self.writable(h)?;
        }
        self.writable(mesh)?;
        Ok(mesh)
    }

    fn object_handle(&self, name: &str) -> Result<Handle> {
        self.find(Kind::Object, name)
    }

    /// Read the authored mesh attached to an object or mesh handle.
    pub fn mesh_read(&self, h: Handle) -> Result<ba_data_abi::blend::mesh::Mesh> {
        let mesh = self.mesh_target_read(h)?;
        Ok(self.document().mesh(mesh.old())?)
    }

    /// Read generic boolean, integer, float and vector attributes of a mesh.
    pub fn mesh_generic_attributes(
        &self,
        h: Handle,
    ) -> Result<Vec<ba_data_abi::blend::mesh::GenericAttribute>> {
        let mesh = self.mesh_read(h)?;
        let (attributes, _) = self.document().generic_attributes(&mesh)?;
        Ok(attributes)
    }

    /// Read validated geometry in the writer/edit representation.
    pub fn mesh_geometry(&self, h: Handle) -> Result<MeshGeometry> {
        Ok(MeshGeometry::from_blend(&self.mesh_read(h)?))
    }

    pub fn mesh_read_geometry(&self, h: Handle) -> Result<MeshGeometry> {
        self.mesh_geometry(h)
    }

    fn replace_geometry_on(
        &mut self,
        mesh: Handle,
        geometry: &MeshGeometry,
        drop_incompatible: bool,
    ) -> Result<()> {
        let plan =
            self.build_replace_plan(mesh, geometry, drop_incompatible, Vec::new(), false)?;
        self.apply_plan(plan)
    }

    /// Replace a mesh's geometry, preserving material slots and compatible
    /// unrelated attributes.
    pub fn mesh_replace(&mut self, h: Handle, geometry: &MeshGeometry) -> Result<()> {
        let mesh = self.mesh_target_write(h)?;
        self.replace_geometry_on(mesh, geometry, false)
    }

    /// Detach shape keys from a copied mesh without deleting the shared Key
    /// data-block (deep object copies do not clone the separate Key ID).
    pub fn mesh_detach_shape_keys(&mut self, h: Handle) -> Result<()> {
        let mesh = self.mesh_target_write(h)?;
        if self.value(mesh)?.ptr("key") == 0 {
            return Ok(());
        }
        let mesh_key = mesh.key;
        self.edit(move |e| e.ptr(mesh_key, "key", 0))
    }

    /// Replace a mesh's geometry, dropping old custom attributes whose domain
    /// counts change (used by callers such as `object.join` that immediately
    /// rewrite merged attributes for the new topology).
    /// Clear vertex group names and deform-weight pointers on a mesh prior to
    /// a topology-changing rewrite that immediately re-populates merged groups
    /// (such as `object.join`).
    pub fn mesh_clear_vertex_groups(&mut self, h: Handle) -> Result<()> {
        let mesh = self.mesh_target_write(h)?;
        let (names, has_vdata, has_dvert) = {
            let me = self.value(mesh)?;
            let has_vdata = me
                .field("vdata")
                .is_some_and(|c| c.int("totlayer") > 0 || c.ptr("layers") != 0);
            if has_vdata && !vdata_only_holds_weights(me)? {
                return Err(ShimError::unsupported(
                    "mesh rewrite does not support legacy CustomData layers",
                ));
            }
            let names: Vec<u64> = me.list("vertex_group_names").map(|g| g.old()).collect();
            (names, has_vdata, me.ptr("dvert") != 0)
        };
        if names.is_empty() && !has_vdata && !has_dvert {
            return Ok(());
        }
        let mesh_key = mesh.key;
        self.edit(move |e| {
            for old in names {
                let k = Key::data(mesh_key.owner, old);
                e.unlink(mesh_key, "vertex_group_names", k)?;
                e.delete(k)?;
            }
            if has_dvert {
                e.ptr(mesh_key, "dvert", 0)?;
            }
            if has_vdata {
                e.int(mesh_key, "vdata.totlayer", 0)?;
                e.int(mesh_key, "vdata.maxlayer", 0)?;
                e.ptr(mesh_key, "vdata.layers", 0)?;
            }
            Ok(())
        })
    }

    pub fn mesh_replace_dropping_attrs(
        &mut self,
        h: Handle,
        geometry: &MeshGeometry,
    ) -> Result<()> {
        let mesh = self.mesh_target_write(h)?;
        self.replace_geometry_on(mesh, geometry, true)
    }

    /// Replace an object's geometry from flat typed arrays, creating the mesh
    /// object when the name is unused.
    pub fn mesh_upload(
        &mut self,
        obj_name: &str,
        verts_xyz: &[f32],
        face_verts: &[i32],
        face_sizes: &[i32],
        smooth: bool,
    ) -> Result<()> {
        if !verts_xyz.len().is_multiple_of(3) {
            return Err(ShimError::value("verts_xyz length must be a multiple of 3"));
        }
        let vertex_count = verts_xyz.len() / 3;
        let mut corners: i64 = 0;
        for &size in face_sizes {
            if size < 3 {
                return Err(ShimError::value("face_sizes must be at least 3 each"));
            }
            corners = corners
                .checked_add(i64::from(size))
                .ok_or_else(|| ShimError::range("mesh corner count overflow"))?;
        }
        if corners != face_verts.len() as i64 {
            return Err(ShimError::value(
                "face_sizes must sum to face_vertices' length",
            ));
        }
        if face_verts
            .iter()
            .any(|&index| index < 0 || index as usize >= vertex_count)
        {
            return Err(ShimError::value(
                "face_vertices holds an index outside positions",
            ));
        }
        if verts_xyz.iter().any(|value| !value.is_finite()) {
            return Err(ShimError::value("non-finite vertex position"));
        }
        let positions = verts_xyz
            .as_chunks::<3>()
            .0
            .iter()
            .map(|triple| [triple[0], triple[1], triple[2]])
            .collect::<Vec<[f32; 3]>>();
        let mut face_offsets = Vec::with_capacity(face_sizes.len() + 1);
        if !face_sizes.is_empty() {
            face_offsets.push(0);
            let mut offset = 0i32;
            for &size in face_sizes {
                offset = offset
                    .checked_add(size)
                    .ok_or_else(|| ShimError::range("face offset overflow"))?;
                face_offsets.push(offset);
            }
        }
        let face_count = face_sizes.len();
        let geometry = MeshGeometry {
            positions,
            edges: Vec::new(),
            face_offsets,
            corner_verts: face_verts.to_vec(),
            uvs: Vec::new(),
            material_indices: Vec::new(),
            sharp_face: if face_count == 0 {
                Vec::new()
            } else {
                vec![!smooth; face_count]
            },
            sharp_edge: Vec::new(),
        };

        match self.find(Kind::Object, obj_name) {
            Ok(obj) => {
                let mesh = self.mesh_target_write(obj)?;
                self.replace_geometry_on(mesh, &geometry, false)
            }
            Err(error) if error.code == super::BA_ERR_NOT_FOUND => {
                let doc = self.document();
                let object_name = super::unique_name(doc, Kind::Object, obj_name)?;
                let mesh_name = super::unique_name(doc, Kind::Mesh, obj_name)?;
                self.transaction(move |engine| {
                    let key = engine.edit(|e| e.add_id(Kind::Mesh, &mesh_name))?;
                    let mesh = engine.handle(key)?;
                    engine.create_object(&object_name, Some(mesh))?;
                    engine.replace_geometry_on(mesh, &geometry, false)
                })
            }
            Err(error) => Err(error),
        }
    }

    fn build_smooth_plan(&self, mesh: Handle, smooth: bool) -> Result<RewritePlan> {
        let doc = self.document();
        let me = self.value(mesh)?;
        if me.ty() != "Mesh" {
            return Err(ShimError::invalid("expected a Mesh datablock"));
        }
        let schema = require_modern_mesh(doc, me)?;
        let faces = usize::try_from(me.int("totpoly").max(0))
            .map_err(|_| ShimError::range("mesh face count"))?;
        let inspect = inspect_attrs(doc, me, &schema)?;
        let mut attrs = Vec::with_capacity(inspect.attrs.len() + 1);
        let mut keep = HashSet::new();
        let mut superseded = Vec::new();
        for attr in &inspect.attrs {
            if attr.name == "sharp_face" && attr.domain == DOMAIN_FACE && attr.data_type == DT_BOOL
            {
                if !attr.known && attr.storage_type != 0 && attr.storage_type != 1 {
                    return Err(ShimError::unsupported(
                        "unsupported sharp_face attribute storage",
                    ));
                }
                superseded.extend(attr.refs());
                continue;
            }
            keep.extend(attr.refs());
            attrs.push(OutAttr {
                name: attr.name.clone(),
                data_type: attr.data_type,
                domain: attr.domain,
                count: 0,
                bytes: Vec::new(),
                existing: Some(attr.record.clone()),
            });
        }
        attrs.push(OutAttr {
            name: "sharp_face".into(),
            data_type: DT_BOOL,
            domain: DOMAIN_FACE,
            count: faces,
            bytes: if smooth {
                vec![0; faces]
            } else {
                vec![1; faces]
            },
            existing: None,
        });

        keep.extend([
            me.ptr("mat"),
            me.ptr("active_color_attribute"),
            me.ptr("default_color_attribute"),
            inspect.uv.active,
            inspect.uv.default,
            inspect.uv.stencil,
            inspect.uv.clone,
        ]);
        if inspect.array_old != 0 {
            superseded.push(inspect.array_old);
        }
        let mut seen = HashSet::new();
        let delete_addrs = superseded
            .into_iter()
            .filter(|&address| {
                address != 0
                    && !keep.contains(&address)
                    && me.block(address).is_some()
                    && seen.insert(address)
            })
            .collect();
        let mesh_sdna = doc
            .dna()
            .find("Mesh")
            .ok_or_else(|| ShimError::unsupported("blend schema has no Mesh type"))?;
        let uv_fields = [
            doc.dna()
                .field(mesh_sdna, "active_uv_map_attribute")
                .is_some(),
            doc.dna()
                .field(mesh_sdna, "default_uv_map_attribute")
                .is_some(),
            doc.dna()
                .field(mesh_sdna, "stencil_uv_map_attribute")
                .is_some(),
            doc.dna()
                .field(mesh_sdna, "clone_uv_map_attribute")
                .is_some(),
        ];
        Ok(RewritePlan {
            owner: mesh.old(),
            schema,
            attrs,
            delete_addrs,
            counts: Vec::new(),
            poly_data: None,
            geometry_update: false,
            uv: UvPlan::Unchanged,
            uv_fields,
        })
    }

    /// Set smooth or flat shading on every polygon.
    pub fn mesh_set_smooth(&mut self, obj: &str, smooth: bool) -> Result<()> {
        let object = self.object_handle(obj)?;
        let mesh = self.mesh_target_write(object)?;
        let faces = self.value(mesh)?.int("totpoly").max(0) as usize;
        if faces == 0 {
            return Ok(());
        }
        let plan = self.build_smooth_plan(mesh, smooth)?;
        self.apply_plan(plan)
    }

    fn build_replace_plan(
        &self,
        mesh: Handle,
        geometry: &MeshGeometry,
        drop_incompatible: bool,
        extra_attrs: Vec<OutAttr>,
        preserve_bmesh_layers: bool,
    ) -> Result<RewritePlan> {
        let doc = self.document();
        let me = self.value(mesh)?;
        let schema = require_modern_mesh(doc, me)?;
        let material_slots = me.int("totcol").max(0);
        let built = build_geometry(geometry, material_slots)?;
        require_rewritable_mesh(me, built.counts(), preserve_bmesh_layers)?;
        let inspect = inspect_attrs(doc, me, &schema)?;

        let active_ok = inspect.uv.active != 0
            && me.block(inspect.uv.active).is_some()
            && !inspect.uv.active_name.is_empty()
            && inspect.uv.active_name.len() < 256
            && !inspect.uv.active_name.contains('\0');
        let default_name_ok = inspect.uv.default != 0
            && me.block(inspect.uv.default).is_some()
            && inspect.uv.default_name == inspect.uv.active_name;

        let uv_name = if !built.uvs.is_empty() {
            if active_ok {
                inspect.uv.active_name.clone()
            } else {
                inspect
                    .attrs
                    .iter()
                    .find(|attr| {
                        attr.domain == DOMAIN_CORNER
                            && attr.data_type == DT_FLOAT2
                            && attr.name == "UVMap"
                    })
                    .map(|attr| attr.name.clone())
                    .unwrap_or_else(|| "UVMap".into())
            }
        } else {
            String::new()
        };
        let default_layer_survives = inspect.uv.default != 0
            && me.block(inspect.uv.default).is_some()
            && !inspect.uv.default_name.is_empty()
            && inspect.uv.default_name != uv_name
            && inspect.attrs.iter().any(|attr| {
                attr.domain == DOMAIN_CORNER
                    && attr.data_type == DT_FLOAT2
                    && attr.name == inspect.uv.default_name
            });

        let endian = schema.header.endian;
        let mut attrs = vec![
            OutAttr {
                name: "position".into(),
                data_type: DT_FLOAT3,
                domain: DOMAIN_POINT,
                count: built.positions.len(),
                bytes: encode_positions(&built.positions, endian),
                existing: None,
            },
            OutAttr {
                name: ".edge_verts".into(),
                data_type: DT_INT32_2D,
                domain: DOMAIN_EDGE,
                count: built.edges.len(),
                bytes: encode_i32_pairs(&built.edges, endian),
                existing: None,
            },
            OutAttr {
                name: ".corner_vert".into(),
                data_type: DT_INT32,
                domain: DOMAIN_CORNER,
                count: built.corner_verts.len(),
                bytes: encode_i32(&built.corner_verts, endian),
                existing: None,
            },
            OutAttr {
                name: ".corner_edge".into(),
                data_type: DT_INT32,
                domain: DOMAIN_CORNER,
                count: built.corner_edges.len(),
                bytes: encode_i32(&built.corner_edges, endian),
                existing: None,
            },
        ];
        if !built.uvs.is_empty() {
            attrs.push(OutAttr {
                name: uv_name.clone(),
                data_type: DT_FLOAT2,
                domain: DOMAIN_CORNER,
                count: built.uvs.len(),
                bytes: encode_uvs(&built.uvs, endian),
                existing: None,
            });
        }
        if !built.material_indices.is_empty() {
            attrs.push(OutAttr {
                name: "material_index".into(),
                data_type: DT_INT32,
                domain: DOMAIN_FACE,
                count: built.material_indices.len(),
                bytes: encode_i32(&built.material_indices, endian),
                existing: None,
            });
        }
        if !built.sharp_face.is_empty() {
            attrs.push(OutAttr {
                name: "sharp_face".into(),
                data_type: DT_BOOL,
                domain: DOMAIN_FACE,
                count: built.sharp_face.len(),
                bytes: encode_bools(&built.sharp_face),
                existing: None,
            });
        }
        if !built.sharp_edge.is_empty() {
            attrs.push(OutAttr {
                name: "sharp_edge".into(),
                data_type: DT_BOOL,
                domain: DOMAIN_EDGE,
                count: built.sharp_edge.len(),
                bytes: encode_bools(&built.sharp_edge),
                existing: None,
            });
        }
        let extra_keys: HashSet<(String, i8)> = extra_attrs
            .iter()
            .map(|a| (a.name.clone(), a.domain))
            .collect();
        attrs.extend(extra_attrs);

        let mut keep = HashSet::new();
        let mut superseded = Vec::new();
        for attr in &inspect.attrs {
            let is_material = attr.name == "material_index"
                && attr.domain == DOMAIN_FACE
                && attr.data_type == DT_INT32;
            let is_sharp_face = attr.name == "sharp_face"
                && attr.domain == DOMAIN_FACE
                && attr.data_type == DT_BOOL;
            let is_sharp_edge = attr.name == "sharp_edge"
                && attr.domain == DOMAIN_EDGE
                && attr.data_type == DT_BOOL;
            let is_uv = attr.domain == DOMAIN_CORNER && attr.data_type == DT_FLOAT2;
            let is_extra_replaced = extra_keys.contains(&(attr.name.clone(), attr.domain));
            let replaced = attr.is_core()
                || is_transient_selection(attr)
                || is_material
                || is_sharp_face
                || is_extra_replaced
                || (is_sharp_edge && !built.sharp_edge.is_empty())
                || (is_uv && (built.uvs.is_empty() || attr.name == uv_name));
            if replaced {
                if !attr.known {
                    return Err(ShimError::unsupported(format!(
                        "unsupported storage for mesh attribute '{}'",
                        attr.name
                    )));
                }
                superseded.extend(attr.refs());
                continue;
            }
            if !attr.known {
                return Err(ShimError::unsupported(format!(
                    "unsupported storage for mesh attribute '{}'",
                    attr.name
                )));
            }
            let compatible = if attr.is_single {
                true
            } else {
                match attr.domain {
                    DOMAIN_POINT..=DOMAIN_CORNER => built
                        .domain_count(attr.domain)
                        .is_some_and(|count| attr.array_size == count as i64),
                    _ => false,
                }
            };
            if !compatible {
                if drop_incompatible {
                    superseded.extend(attr.refs());
                    continue;
                }
                return Err(ShimError::unsupported(format!(
                    "mesh rewrite would drop attribute '{}' whose domain count changes",
                    attr.name
                )));
            }
            keep.extend(attr.refs());
            attrs.push(OutAttr {
                name: attr.name.clone(),
                data_type: attr.data_type,
                domain: attr.domain,
                count: 0,
                bytes: Vec::new(),
                existing: Some(attr.record.clone()),
            });
        }

        keep.extend([
            me.ptr("mat"),
            me.ptr("active_color_attribute"),
            me.ptr("default_color_attribute"),
        ]);
        let old_poly = me.ptr("poly_offset_indices");
        if inspect.array_old != 0 {
            superseded.push(inspect.array_old);
        }
        if old_poly != 0 {
            superseded.push(old_poly);
        }
        let uv = if built.uvs.is_empty() {
            for address in [
                inspect.uv.active,
                inspect.uv.default,
                inspect.uv.stencil,
                inspect.uv.clone,
            ] {
                if address != 0 && me.block(address).is_some() {
                    superseded.push(address);
                }
            }
            UvPlan::Clear
        } else if active_ok {
            let active = inspect.uv.active;
            let default_kept = (default_name_ok || default_layer_survives)
                && inspect.uv.default != 0
                && inspect.uv.default != active;
            let default_name = if default_kept {
                None
            } else {
                Some(inspect.uv.active_name.clone())
            };
            keep.insert(active);
            if default_kept {
                keep.insert(inspect.uv.default);
            }
            for address in [inspect.uv.stencil, inspect.uv.clone, inspect.uv.default] {
                if address != 0 && !keep.contains(&address) && me.block(address).is_some() {
                    superseded.push(address);
                }
            }
            UvPlan::Keep {
                active,
                default: inspect.uv.default,
                default_name,
            }
        } else {
            for address in [
                inspect.uv.active,
                inspect.uv.default,
                inspect.uv.stencil,
                inspect.uv.clone,
            ] {
                if address != 0 && me.block(address).is_some() {
                    superseded.push(address);
                }
            }
            UvPlan::Allocate {
                name: if uv_name.is_empty() {
                    "UVMap".into()
                } else {
                    uv_name
                },
            }
        };

        let mut seen = HashSet::new();
        let delete_addrs = superseded
            .into_iter()
            .filter(|&address| {
                address != 0
                    && !keep.contains(&address)
                    && me.block(address).is_some()
                    && seen.insert(address)
            })
            .collect();

        let mesh_sdna = doc
            .dna()
            .find("Mesh")
            .ok_or_else(|| ShimError::unsupported("blend schema has no Mesh type"))?;
        let mut counts = Vec::new();
        for (field, value) in [
            ("totvert", built.positions.len()),
            ("totedge", built.edges.len()),
            ("totpoly", built.face_count),
            ("totloop", built.corner_verts.len()),
            ("verts_num", built.positions.len()),
            ("edges_num", built.edges.len()),
            ("faces_num", built.face_count),
            ("corners_num", built.corner_verts.len()),
        ] {
            if doc.dna().field(mesh_sdna, field).is_some() {
                counts.push((field, i64::try_from(value).unwrap()));
            }
        }
        let has_poly_field = doc.dna().field(mesh_sdna, "poly_offset_indices").is_some();
        if !has_poly_field {
            return Err(ShimError::unsupported(
                "blend schema has no Mesh.poly_offset_indices",
            ));
        }
        let uv_fields = [
            doc.dna()
                .field(mesh_sdna, "active_uv_map_attribute")
                .is_some(),
            doc.dna()
                .field(mesh_sdna, "default_uv_map_attribute")
                .is_some(),
            doc.dna()
                .field(mesh_sdna, "stencil_uv_map_attribute")
                .is_some(),
            doc.dna()
                .field(mesh_sdna, "clone_uv_map_attribute")
                .is_some(),
        ];
        Ok(RewritePlan {
            owner: mesh.old(),
            schema,
            attrs,
            delete_addrs,
            counts,
            poly_data: if built.face_offsets.is_empty() {
                None
            } else {
                Some(encode_i32(&built.face_offsets, endian))
            },
            geometry_update: true,
            uv,
            uv_fields,
        })
    }

    fn apply_plan(&mut self, plan: RewritePlan) -> Result<()> {
        let owner = plan.owner;
        let key = mesh_key(owner);
        self.edit(move |e| {
            let schema = &plan.schema;
            let header = schema.header;
            let mut records = Vec::with_capacity(plan.attrs.len());
            for attr in &plan.attrs {
                if let Some(record) = &attr.existing {
                    records.push(record.clone());
                    continue;
                }
                let mut name = attr.name.as_bytes().to_vec();
                name.push(0);
                let name_key = e.raw(owner, &name)?;
                let data_addr = if attr.bytes.is_empty() {
                    0
                } else {
                    e.raw(owner, &attr.bytes)?.old
                };
                let array_key = e.add(owner, "AttributeArray", 1)?;
                let mut array = vec![0u8; schema.array_size];
                put_ptr(&mut array, schema.array_data, data_addr, header)?;
                put_i64(&mut array, schema.array_len, attr.count as i64, header)?;
                array[schema.array_single] = 0;
                e.bytes_mut(array_key)?.copy_from_slice(&array);
                let mut record = vec![0u8; schema.attr_size];
                put_ptr(&mut record, schema.attr_name, name_key.old, header)?;
                put_i16(&mut record, schema.attr_type, attr.data_type, header)?;
                record[schema.attr_domain] = attr.domain as u8;
                record[schema.attr_storage] = 0;
                put_ptr(&mut record, schema.attr_data, array_key.old, header)?;
                records.push(record);
            }
            let attr_array = e.add(owner, "Attribute", records.len())?;
            {
                let dst = e.bytes_mut(attr_array)?;
                if dst.len() != records.len() * schema.attr_size {
                    return Err(ShimError::invalid("invalid attribute record layout"));
                }
                for (chunk, record) in dst.chunks_exact_mut(schema.attr_size).zip(&records) {
                    chunk.copy_from_slice(record);
                }
            }
            let poly_addr = match &plan.poly_data {
                Some(bytes) => e.raw(owner, bytes)?.old,
                None => 0,
            };
            if plan.geometry_update {
                for &(field, value) in &plan.counts {
                    e.int(key, field, value)?;
                }
                e.ptr(key, "poly_offset_indices", poly_addr)?;
            }
            e.ptr(key, "attribute_storage.dna_attributes", attr_array.old)?;
            e.int(
                key,
                "attribute_storage.dna_attributes_num",
                records.len() as i64,
            )?;
            match &plan.uv {
                UvPlan::Unchanged => {}
                UvPlan::Clear => {
                    set_optional_ptr(e, key, "active_uv_map_attribute", plan.uv_fields[0], 0)?;
                    set_optional_ptr(e, key, "default_uv_map_attribute", plan.uv_fields[1], 0)?;
                    set_optional_ptr(e, key, "stencil_uv_map_attribute", plan.uv_fields[2], 0)?;
                    set_optional_ptr(e, key, "clone_uv_map_attribute", plan.uv_fields[3], 0)?;
                }
                UvPlan::Keep {
                    active,
                    default,
                    default_name,
                } => {
                    set_optional_ptr(
                        e,
                        key,
                        "active_uv_map_attribute",
                        plan.uv_fields[0],
                        *active,
                    )?;
                    let default_addr = if let Some(name) = default_name {
                        if plan.uv_fields[1] {
                            let mut bytes = name.as_bytes().to_vec();
                            bytes.push(0);
                            e.raw(owner, &bytes)?.old
                        } else {
                            0
                        }
                    } else {
                        *default
                    };
                    set_optional_ptr(
                        e,
                        key,
                        "default_uv_map_attribute",
                        plan.uv_fields[1],
                        default_addr,
                    )?;
                    set_optional_ptr(e, key, "stencil_uv_map_attribute", plan.uv_fields[2], 0)?;
                    set_optional_ptr(e, key, "clone_uv_map_attribute", plan.uv_fields[3], 0)?;
                }
                UvPlan::Allocate { name } => {
                    let mut bytes = name.as_bytes().to_vec();
                    bytes.push(0);
                    let active_name = if plan.uv_fields[0] {
                        e.raw(owner, &bytes)?.old
                    } else {
                        0
                    };
                    let default_name = if plan.uv_fields[1] {
                        e.raw(owner, &bytes)?.old
                    } else {
                        0
                    };
                    set_optional_ptr(
                        e,
                        key,
                        "active_uv_map_attribute",
                        plan.uv_fields[0],
                        active_name,
                    )?;
                    set_optional_ptr(
                        e,
                        key,
                        "default_uv_map_attribute",
                        plan.uv_fields[1],
                        default_name,
                    )?;
                    set_optional_ptr(e, key, "stencil_uv_map_attribute", plan.uv_fields[2], 0)?;
                    set_optional_ptr(e, key, "clone_uv_map_attribute", plan.uv_fields[3], 0)?;
                }
            }
            for &address in &plan.delete_addrs {
                e.delete(Key::data(owner, address))?;
            }
            Ok(())
        })
    }
}

struct MeshSummary {
    has_uv: bool,
    has_material_index: bool,
    has_sharp_face: bool,
}

fn mesh_summary(doc: &Blend<'_>, me: Value<'_>, schema: &AttrSchema) -> Result<MeshSummary> {
    let inspect = inspect_attrs(doc, me, schema)?;
    Ok(MeshSummary {
        has_uv: inspect
            .attrs
            .iter()
            .any(|attr| attr.domain == DOMAIN_CORNER && attr.data_type == DT_FLOAT2),
        has_material_index: inspect.attrs.iter().any(|attr| {
            attr.name == "material_index"
                && attr.domain == DOMAIN_FACE
                && attr.data_type == DT_INT32
        }),
        has_sharp_face: inspect.attrs.iter().any(|attr| {
            attr.name == "sharp_face" && attr.domain == DOMAIN_FACE && attr.data_type == DT_BOOL
        }),
    })
}

fn blend_mesh_to_bmesh(mesh: &ba_data_abi::blend::mesh::Mesh) -> Result<crate::bmesh::Mesh> {
    let positions = mesh
        .positions
        .iter()
        .map(|position| Vec3::from_array(*position))
        .collect();
    let mut edges = Vec::with_capacity(mesh.edges.len());
    for &[a, b] in &mesh.edges {
        if a < 0 || b < 0 {
            return Err(ShimError::invalid("negative mesh edge index"));
        }
        edges.push([a as usize, b as usize]);
    }
    let faces_count = mesh.face_count();
    let mut faces = Vec::with_capacity(faces_count);
    let uvs = mesh.uvs.as_ref();
    for face in 0..faces_count {
        let start = usize::try_from(mesh.face_offsets[face])
            .map_err(|_| ShimError::invalid("invalid face offset"))?;
        let end = usize::try_from(mesh.face_offsets[face + 1])
            .map_err(|_| ShimError::invalid("invalid face offset"))?;
        let mut corners = Vec::with_capacity(end.saturating_sub(start));
        for index in start..end {
            let vertex = usize::try_from(mesh.corner_verts[index])
                .map_err(|_| ShimError::invalid("invalid corner vertex"))?;
            let uv = if uvs.len() == mesh.corner_verts.len() {
                Vec2::from_array(uvs[index])
            } else {
                Vec2::ZERO
            };
            corners.push(crate::bmesh::Corner { vertex, uv });
        }
        let material = u32::try_from(mesh.material_indices.get(face).copied().unwrap_or(0))
            .map_err(|_| ShimError::invalid("negative material index"))?;
        let smooth = !mesh.sharp_face.get(face).copied().unwrap_or(false);
        faces.push(crate::bmesh::Face {
            corners,
            material,
            smooth,
        });
    }
    let out = crate::bmesh::Mesh {
        positions,
        edges,
        faces,
        attrs: crate::bmesh::MeshAttrs::default(),
    };
    out.validate()
        .map_err(|error| ShimError::invalid(format!("{error:#}")))?;
    Ok(out)
}

fn bmesh_to_geometry(mesh: &crate::bmesh::Mesh, summary: &MeshSummary) -> Result<MeshGeometry> {
    mesh.validate()
        .map_err(|error| ShimError::invalid(format!("{error:#}")))?;
    let mut edges = Vec::with_capacity(mesh.edges.len());
    for &[a, b] in &mesh.edges {
        let a = i32::try_from(a).map_err(|_| ShimError::range("mesh vertex index overflow"))?;
        let b = i32::try_from(b).map_err(|_| ShimError::range("mesh vertex index overflow"))?;
        edges.push([a, b]);
    }
    let mut face_offsets = Vec::new();
    let mut corner_verts = Vec::new();
    let mut uvs = Vec::new();
    let mut material_indices = Vec::new();
    let mut sharp_face = Vec::new();
    let any_material = mesh.faces.iter().any(|face| face.material != 0);
    let any_flat = mesh.faces.iter().any(|face| !face.smooth);
    let emit_uv = summary.has_uv;
    let emit_material = summary.has_material_index || any_material;
    let emit_sharp = summary.has_sharp_face || any_flat;
    if !mesh.faces.is_empty() {
        face_offsets.push(0);
    }
    for face in &mesh.faces {
        for corner in &face.corners {
            corner_verts.push(
                i32::try_from(corner.vertex)
                    .map_err(|_| ShimError::range("mesh vertex index overflow"))?,
            );
            if emit_uv {
                uvs.push(corner.uv.to_array());
            }
        }
        face_offsets.push(
            i32::try_from(corner_verts.len())
                .map_err(|_| ShimError::range("mesh corner count overflow"))?,
        );
        if emit_material {
            material_indices.push(
                i32::try_from(face.material)
                    .map_err(|_| ShimError::range("mesh material index overflow"))?,
            );
        }
        if emit_sharp {
            sharp_face.push(!face.smooth);
        }
    }
    Ok(MeshGeometry {
        positions: mesh
            .positions
            .iter()
            .map(|position| position.to_array())
            .collect(),
        edges,
        face_offsets,
        corner_verts,
        uvs,
        material_indices,
        sharp_face,
        sharp_edge: Vec::new(),
    })
}

fn decode_attr_elems(
    data_type: i16,
    raw: &[u8],
    count: usize,
    is_single: bool,
    endian: Endian,
) -> Option<Vec<crate::bmesh::attrs::AttrElem>> {
    use crate::bmesh::attrs::AttrElem;
    let elem_size: usize = match data_type {
        DT_BOOL | 1 => 1,
        2 | DT_INT32 | DT_FLOAT | DT_COLOR_BYTE => 4,
        DT_INT32_2D | DT_FLOAT2 => 8,
        DT_FLOAT3 => 12,
        DT_COLOR_FLOAT | 11 | 13 => 16,
        8 => 64,
        _ => return None,
    };
    let read_i16 = |s: &[u8]| endian.u16(s.try_into().unwrap()) as i16;
    let read_i32 = |s: &[u8]| endian.u32(s.try_into().unwrap()) as i32;
    let read_f32 = |s: &[u8]| f32::from_bits(endian.u32(s.try_into().unwrap()));
    let parse_one = |chunk: &[u8]| -> AttrElem {
        match data_type {
            DT_BOOL => AttrElem::Bool(chunk[0] != 0),
            1 => AttrElem::Int8(chunk[0] as i8),
            2 => AttrElem::Int16_2([read_i16(&chunk[0..2]), read_i16(&chunk[2..4])]),
            DT_INT32 => AttrElem::Int(read_i32(&chunk[0..4])),
            DT_INT32_2D => AttrElem::Int2([read_i32(&chunk[0..4]), read_i32(&chunk[4..8])]),
            DT_FLOAT => AttrElem::Float(read_f32(&chunk[0..4])),
            DT_FLOAT2 => AttrElem::Float2([read_f32(&chunk[0..4]), read_f32(&chunk[4..8])]),
            DT_FLOAT3 => AttrElem::Float3([
                read_f32(&chunk[0..4]),
                read_f32(&chunk[4..8]),
                read_f32(&chunk[8..12]),
            ]),
            DT_COLOR_BYTE => AttrElem::ColorByte([chunk[0], chunk[1], chunk[2], chunk[3]]),
            DT_COLOR_FLOAT | 11 | 13 => AttrElem::ColorFloat([
                read_f32(&chunk[0..4]),
                read_f32(&chunk[4..8]),
                read_f32(&chunk[8..12]),
                read_f32(&chunk[12..16]),
            ]),
            8 => {
                let mut m = [0.0f32; 16];
                for (k, slot) in m.iter_mut().enumerate() {
                    *slot = read_f32(&chunk[k * 4..k * 4 + 4]);
                }
                AttrElem::Float4x4(m)
            }
            _ => unreachable!(),
        }
    };
    if is_single {
        if raw.len() < elem_size {
            return None;
        }
        let val = parse_one(&raw[..elem_size]);
        return Some(vec![val; count]);
    }
    if raw.len() < count * elem_size {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let off = i * elem_size;
        out.push(parse_one(&raw[off..off + elem_size]));
    }
    Some(out)
}

fn encode_attr_elems(
    data_type: i16,
    elems: &[crate::bmesh::attrs::AttrElem],
    endian: Endian,
) -> Vec<u8> {
    use crate::bmesh::attrs::AttrElem;
    let put_i32 = |out: &mut Vec<u8>, v: i32| match endian {
        Endian::Little => out.extend_from_slice(&v.to_le_bytes()),
        Endian::Big => out.extend_from_slice(&v.to_be_bytes()),
    };
    let put_f32 = |out: &mut Vec<u8>, v: f32| match endian {
        Endian::Little => out.extend_from_slice(&v.to_le_bytes()),
        Endian::Big => out.extend_from_slice(&v.to_be_bytes()),
    };
    let mut out = Vec::new();
    for &el in elems {
        match (data_type, el) {
            (DT_BOOL, AttrElem::Bool(b)) => out.push(u8::from(b)),
            (1, AttrElem::Int8(v)) => out.push(v as u8),
            (2, AttrElem::Int16_2([a, b])) => {
                for v in [a, b] {
                    match endian {
                        Endian::Little => out.extend_from_slice(&v.to_le_bytes()),
                        Endian::Big => out.extend_from_slice(&v.to_be_bytes()),
                    }
                }
            }
            (DT_INT32, AttrElem::Int(v)) => put_i32(&mut out, v),
            (DT_INT32_2D, AttrElem::Int2([a, b])) => {
                put_i32(&mut out, a);
                put_i32(&mut out, b);
            }
            (DT_FLOAT, AttrElem::Float(v)) => put_f32(&mut out, v),
            (DT_FLOAT2, AttrElem::Float2([a, b])) => {
                put_f32(&mut out, a);
                put_f32(&mut out, b);
            }
            (DT_FLOAT3, AttrElem::Float3([a, b, c])) => {
                put_f32(&mut out, a);
                put_f32(&mut out, b);
                put_f32(&mut out, c);
            }
            (DT_COLOR_BYTE, AttrElem::ColorByte(rgba)) => out.extend_from_slice(&rgba),
            (DT_COLOR_FLOAT | 11 | 13, AttrElem::ColorFloat(rgba)) => {
                for c in rgba {
                    put_f32(&mut out, c);
                }
            }
            (8, AttrElem::Float4x4(m)) => {
                for c in m {
                    put_f32(&mut out, c);
                }
            }
            _ => {}
        }
    }
    out
}

fn populate_bmesh_attrs(
    doc: &Blend<'_>,
    me: Value<'_>,
    authored: &ba_data_abi::blend::mesh::Mesh,
    out: &mut crate::bmesh::Mesh,
) -> Result<()> {
    use crate::bmesh::attrs::{
        AttrElem, CornerDomainAttr, DomainAttr, EdgeDomainAttr, ShapeKeyLayer,
    };
    use std::collections::BTreeMap;

    if !authored.vertex_groups.is_empty() || !authored.weights.is_empty() {
        out.attrs.vertex_group_names = authored.vertex_groups.clone();
        out.attrs.vertex_weights = authored.weights.clone();
        out.attrs
            .vertex_weights
            .resize_with(out.positions.len(), Vec::new);
    }

    if let Some(key_id) = me.follow("key") {
        let endian = doc.header().endian;
        let read_f32 = |s: &[u8]| f32::from_bits(endian.u32(s.try_into().unwrap()));
        let nverts = out.positions.len();
        let mut basis_positions: Option<Vec<Vec3>> = None;
        for (idx, kb) in key_id.list("block").enumerate() {
            let name = kb.string("name").to_owned();
            let is_basis = idx == 0;
            let raw = kb.data("data").unwrap_or(&[]);
            let mut pts = Vec::with_capacity(nverts);
            for (i, &fallback) in out.positions.iter().enumerate().take(nverts) {
                if (i + 1) * 12 <= raw.len() {
                    let off = i * 12;
                    pts.push(Vec3::new(
                        read_f32(&raw[off..off + 4]),
                        read_f32(&raw[off + 4..off + 8]),
                        read_f32(&raw[off + 8..off + 12]),
                    ));
                } else {
                    pts.push(fallback);
                }
            }
            if is_basis {
                basis_positions = Some(pts);
                out.attrs.shape_keys.push(ShapeKeyLayer {
                    name,
                    block_old: kb.old(),
                    is_basis: true,
                    deltas: vec![Vec3::ZERO; nverts],
                });
            } else {
                let base = basis_positions.as_deref().unwrap_or(&out.positions);
                let deltas = pts.into_iter().zip(base).map(|(p, &b)| p - b).collect();
                out.attrs.shape_keys.push(ShapeKeyLayer {
                    name,
                    block_old: kb.old(),
                    is_basis: false,
                    deltas,
                });
            }
        }
    }

    let Ok(schema) = require_modern_mesh(doc, me) else {
        return Ok(());
    };
    let inspect = inspect_attrs(doc, me, &schema)?;
    let primary_uv = if !inspect.uv.active_name.is_empty() {
        inspect.uv.active_name.clone()
    } else {
        inspect
            .attrs
            .iter()
            .find(|a| a.domain == DOMAIN_CORNER && a.data_type == DT_FLOAT2 && a.name == "UVMap")
            .map(|a| a.name.clone())
            .unwrap_or_else(|| "UVMap".into())
    };
    let endian = schema.header.endian;
    let n_verts = out.positions.len();
    let n_edges = out.edges.len();
    let n_faces = out.faces.len();
    let n_corners: usize = out.faces.iter().map(|f| f.corners.len()).sum();

    for attr in &inspect.attrs {
        if !attr.known || attr.is_core() || is_transient_selection(attr) {
            continue;
        }
        if (attr.name == "material_index"
            && attr.domain == DOMAIN_FACE
            && attr.data_type == DT_INT32)
            || (attr.name == "sharp_face"
                && attr.domain == DOMAIN_FACE
                && attr.data_type == DT_BOOL)
            || (attr.domain == DOMAIN_CORNER
                && attr.data_type == DT_FLOAT2
                && attr.name == primary_uv)
        {
            continue;
        }
        let expected_count = match attr.domain {
            DOMAIN_POINT => n_verts,
            DOMAIN_EDGE => n_edges,
            DOMAIN_FACE => n_faces,
            DOMAIN_CORNER => n_corners,
            _ => continue,
        };
        if !attr.is_single && attr.array_size as usize != expected_count {
            continue;
        }
        let Some(block) = me.block(attr.values_ptr) else {
            continue;
        };
        let raw = doc.payload(block);
        let Some(elems) =
            decode_attr_elems(attr.data_type, raw, expected_count, attr.is_single, endian)
        else {
            continue;
        };
        let default = elems
            .first()
            .copied()
            .map(AttrElem::zero_like)
            .unwrap_or(AttrElem::Float(0.0));
        match attr.domain {
            DOMAIN_POINT => {
                out.attrs.point_attrs.push(DomainAttr {
                    name: attr.name.clone(),
                    data_type: attr.data_type,
                    values: elems,
                });
            }
            DOMAIN_EDGE => {
                let mut map = BTreeMap::new();
                for (&[a, b], val) in out.edges.iter().zip(elems) {
                    map.insert([a.min(b), a.max(b)], val);
                }
                out.attrs.edge_attrs.push(EdgeDomainAttr {
                    name: attr.name.clone(),
                    data_type: attr.data_type,
                    default,
                    values: map,
                });
            }
            DOMAIN_FACE => {
                out.attrs.face_attrs.push(DomainAttr {
                    name: attr.name.clone(),
                    data_type: attr.data_type,
                    values: elems,
                });
            }
            DOMAIN_CORNER => {
                let mut per_face = Vec::with_capacity(n_faces);
                let mut cursor = 0usize;
                for f in &out.faces {
                    let len = f.corners.len();
                    per_face.push(elems[cursor..cursor + len].to_vec());
                    cursor += len;
                }
                out.attrs.corner_attrs.push(CornerDomainAttr {
                    name: attr.name.clone(),
                    data_type: attr.data_type,
                    default,
                    values: per_face,
                });
            }
            _ => {}
        }
    }
    Ok(())
}

fn encode_bmesh_extra_attrs(mesh: &crate::bmesh::Mesh, endian: Endian) -> Result<Vec<OutAttr>> {
    let mut out = Vec::new();
    let n_verts = mesh.positions.len();
    let n_edges = mesh.edges.len();
    let n_faces = mesh.faces.len();
    let n_corners: usize = mesh.faces.iter().map(|f| f.corners.len()).sum();

    for attr in &mesh.attrs.point_attrs {
        let mut vals = attr.values.clone();
        let fallback = vals
            .first()
            .copied()
            .map(crate::bmesh::attrs::AttrElem::zero_like)
            .unwrap_or(crate::bmesh::attrs::AttrElem::Float(0.0));
        vals.resize(n_verts, fallback);
        out.push(OutAttr {
            name: attr.name.clone(),
            data_type: attr.data_type,
            domain: DOMAIN_POINT,
            count: n_verts,
            bytes: encode_attr_elems(attr.data_type, &vals, endian),
            existing: None,
        });
    }
    for attr in &mesh.attrs.edge_attrs {
        let vals: Vec<_> = mesh
            .edges
            .iter()
            .map(|&[a, b]| {
                attr.values
                    .get(&[a.min(b), a.max(b)])
                    .copied()
                    .unwrap_or(attr.default)
            })
            .collect();
        out.push(OutAttr {
            name: attr.name.clone(),
            data_type: attr.data_type,
            domain: DOMAIN_EDGE,
            count: n_edges,
            bytes: encode_attr_elems(attr.data_type, &vals, endian),
            existing: None,
        });
    }
    for attr in &mesh.attrs.face_attrs {
        let mut vals = attr.values.clone();
        let fallback = vals
            .first()
            .copied()
            .map(crate::bmesh::attrs::AttrElem::zero_like)
            .unwrap_or(crate::bmesh::attrs::AttrElem::Float(0.0));
        vals.resize(n_faces, fallback);
        out.push(OutAttr {
            name: attr.name.clone(),
            data_type: attr.data_type,
            domain: DOMAIN_FACE,
            count: n_faces,
            bytes: encode_attr_elems(attr.data_type, &vals, endian),
            existing: None,
        });
    }
    for attr in &mesh.attrs.corner_attrs {
        let mut flat = Vec::with_capacity(n_corners);
        for (fi, f) in mesh.faces.iter().enumerate() {
            if let Some(row) = attr.values.get(fi)
                && row.len() == f.corners.len()
            {
                flat.extend_from_slice(row);
            } else {
                flat.resize(flat.len() + f.corners.len(), attr.default);
            }
        }
        out.push(OutAttr {
            name: attr.name.clone(),
            data_type: attr.data_type,
            domain: DOMAIN_CORNER,
            count: n_corners,
            bytes: encode_attr_elems(attr.data_type, &flat, endian),
            existing: None,
        });
    }
    Ok(out)
}
impl NativeEngine {
    fn mesh_summary_for(&self, mesh: Handle) -> Result<MeshSummary> {
        let doc = self.document();
        let me = self.value(mesh)?;
        let schema = require_modern_mesh(doc, me)?;
        mesh_summary(doc, me, &schema)
    }

    /// Read a mesh as a native BMesh, capturing all CustomData/AttributeStorage layers
    /// (secondary UVs, vertex colors, custom_normal, sharp_edge, creases, custom attrs),
    /// vertex group weights, and shape keys so topology edits preserve and interpolate them.
    pub fn bmesh_read(&self, h: Handle) -> Result<crate::bmesh::Mesh> {
        let mesh = self.mesh_target_read(h)?;
        let doc = self.document();
        let authored = doc.mesh(mesh.old())?;
        let mut out = blend_mesh_to_bmesh(&authored)?;
        populate_bmesh_attrs(doc, self.value(mesh)?, &authored, &mut out)?;
        Ok(out)
    }

    /// Replace a mesh from a native BMesh, writing back all preserved/interpolated
    /// AttributeStorage layers, vertex group weights, and shape keys.
    pub fn bmesh_write(&mut self, h: Handle, mesh: &crate::bmesh::Mesh) -> Result<()> {
        let target = self.mesh_target_write(h)?;
        self.bmesh_write_on(target, mesh)
    }

    fn bmesh_write_on(&mut self, target: Handle, mesh: &crate::bmesh::Mesh) -> Result<()> {
        let summary = self.mesh_summary_for(target)?;
        let geometry = bmesh_to_geometry(mesh, &summary)?;
        let endian = self.document().header().endian;
        let extra_attrs = encode_bmesh_extra_attrs(mesh, endian)?;
        let preserve = !mesh.attrs.is_empty();
        let plan = self.build_replace_plan(target, &geometry, false, extra_attrs, preserve)?;
        self.apply_plan(plan)?;
        if !mesh.attrs.vertex_weights.is_empty() || !mesh.attrs.vertex_group_names.is_empty() {
            let mut weights = mesh.attrs.vertex_weights.clone();
            weights.resize_with(mesh.positions.len(), Vec::new);
            self.replace_mesh_weights(target, &weights)?;
        }
        if !mesh.attrs.shape_keys.is_empty() {
            self.write_bmesh_shape_keys(target, mesh)?;
        }
        Ok(())
    }

    fn write_bmesh_shape_keys(&mut self, mesh_handle: Handle, mesh: &crate::bmesh::Mesh) -> Result<()> {
        let key_old = self.value(mesh_handle)?.ptr("key");
        if key_old == 0 {
            return Ok(());
        }
        let endian = self.document().header().endian;
        let new_verts = mesh.positions.len();
        let updates: Vec<(u64, Vec<u8>)> = mesh
            .attrs
            .shape_keys
            .iter()
            .filter(|sk| sk.block_old != 0)
            .map(|sk| {
                let mut buf = Vec::with_capacity(new_verts * 12);
                for (i, pos) in mesh.positions.iter().enumerate() {
                    let delta = if sk.is_basis {
                        Vec3::ZERO
                    } else {
                        sk.deltas.get(i).copied().unwrap_or(Vec3::ZERO)
                    };
                    let p = *pos + delta;
                    for c in p.to_array() {
                        match endian {
                            Endian::Little => buf.extend_from_slice(&c.to_le_bytes()),
                            Endian::Big => buf.extend_from_slice(&c.to_be_bytes()),
                        }
                    }
                }
                (sk.block_old, buf)
            })
            .collect();
        if updates.is_empty() {
            return Ok(());
        }
        let totelem = i64::try_from(new_verts)
            .map_err(|_| ShimError::range("shape key vertex count overflow"))?;
        self.edit(move |e| {
            for (kb_old, buf) in updates {
                let kb_key = Key::data(key_old, kb_old);
                let old_data = e.value(kb_key).map(|v| v.ptr("data")).unwrap_or(0);
                let new_data = if buf.is_empty() {
                    0
                } else {
                    e.raw(key_old, &buf)?.old
                };
                e.ptr(kb_key, "data", new_data)?;
                e.int(kb_key, "totelem", totelem)?;
                if old_data != 0 {
                    let _ = e.delete(Key::data(key_old, old_data));
                }
            }
            Ok(())
        })
    }

    fn bmesh_apply_mesh(&mut self, mesh: Handle, ops: &[Json]) -> Result<crate::bmesh::Mesh> {
        self.writable(mesh)?;
        let input = self.bmesh_read(mesh)?;
        let output = input
            .apply(ops)
            .map_err(|error| ShimError::value(format!("{error:#}")))?;
        self.bmesh_write_on(mesh, &output)?;
        Ok(output)
    }

    /// Apply a validated native BMesh operation pipeline to a mesh and write
    /// the result back atomically.
    pub fn bmesh_apply(&mut self, h: Handle, ops: &[Json]) -> Result<crate::bmesh::Mesh> {
        let mesh = self.mesh_target_write(h)?;
        self.bmesh_apply_mesh(mesh, ops)
    }

    /// Apply BMesh operations to an object by name and return the resulting
    /// JSON counts and bounding box.
    pub fn bmesh_ops_json(&mut self, obj: &str, ops_json: &str) -> Result<String> {
        let object = self.object_handle(obj)?;
        let mesh = self.mesh_target_write(object)?;
        let parsed: Json = serde_json::from_str(ops_json)?;
        let ops = parsed
            .as_array()
            .ok_or_else(|| ShimError::value("ops_json must be a JSON array"))?
            .clone();
        let output = self.bmesh_apply_mesh(mesh, &ops)?;
        let positions: Vec<[f32; 3]> = output
            .positions
            .iter()
            .map(|position| position.to_array())
            .collect();
        let (min, max, dimensions) = if positions.is_empty() {
            ([0.0f32; 3], [0.0f32; 3], [0.0f32; 3])
        } else {
            let mut min = positions[0];
            let mut max = positions[0];
            for position in &positions[1..] {
                for axis in 0..3 {
                    min[axis] = min[axis].min(position[axis]);
                    max[axis] = max[axis].max(position[axis]);
                }
            }
            let dimensions = std::array::from_fn(|axis| max[axis] - min[axis]);
            (min, max, dimensions)
        };
        let out = json!({
            "object": obj,
            "ops_applied": ops.len(),
            "verts": output.positions.len(),
            "edges": output.edges.len(),
            "faces": output.faces.len(),
            "bbox": {
                "min": min,
                "max": max,
                "dimensions": dimensions,
            },
        });
        Ok(serde_json::to_string(&out)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_data_abi::blend::{
        Compression,
        writer::{Geometry, MeshObject, Scene, Shader},
    };
    use serde_json::json;

    fn triangle_upload(engine: &mut NativeEngine) -> Result<Handle> {
        engine.mesh_upload(
            "Tri",
            &[0., 0., 0., 1., 0., 0., 0., 1., 0.],
            &[0, 1, 2],
            &[3],
            false,
        )?;
        engine.find(Kind::Object, "Tri")
    }

    #[test]
    fn mesh_upload_creates_real_geometry_and_updates_smoothness() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let object = triangle_upload(&mut engine)?;
        let mesh = engine.mesh_read(object)?;
        assert_eq!(
            mesh.positions,
            vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]
        );
        assert_eq!(mesh.face_offsets, vec![0, 3]);
        assert_eq!(mesh.corner_verts, vec![0, 1, 2]);
        assert_eq!(mesh.edges, vec![[0, 1], [1, 2], [2, 0]]);
        assert_eq!(mesh.material_indices, vec![0]);
        assert_eq!(mesh.sharp_face, vec![true]);
        assert!(mesh.uvs.is_empty());

        engine.mesh_set_smooth("Tri", true)?;
        assert_eq!(engine.mesh_read(object)?.sharp_face, vec![false]);
        engine.mesh_set_smooth("Tri", false)?;
        assert_eq!(engine.mesh_read(object)?.sharp_face, vec![true]);
        let mut native = engine.bmesh_read(object)?;
        native.positions[0] = glam::Vec3::new(0.5, 0., 0.);
        engine.bmesh_write(object, &native)?;
        assert_eq!(engine.mesh_read(object)?.positions[0], [0.5, 0., 0.]);
        assert_eq!(engine.items(Kind::Object).len(), 1);
        Ok(())
    }

    #[test]
    fn rejected_rewrites_leave_the_document_unchanged() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let object = triangle_upload(&mut engine)?;
        let checkpoint = engine.checkpoint();
        assert!(
            engine
                .mesh_upload(
                    "Tri",
                    &[0., 0., 0., 1., 0., 0., 0., 1., 0.],
                    &[0, 1, 9],
                    &[3],
                    true
                )
                .is_err()
        );
        assert!(!engine.diff(&checkpoint).authored_changed);
        let mut geometry = engine.mesh_geometry(object)?;
        geometry.material_indices = vec![2];
        assert!(engine.mesh_replace(object, &geometry).is_err());
        assert!(!engine.diff(&checkpoint).authored_changed);
        assert!(
            engine
                .bmesh_apply(
                    object,
                    &[json!({"op": "smooth", "selection": {"verts": [99]}})]
                )
                .is_err()
        );
        assert!(!engine.diff(&checkpoint).authored_changed);
        Ok(())
    }

    #[test]
    fn bmesh_ops_preserve_material_slots_uvs_and_sharpness() -> Result<()> {
        let bytes = Scene {
            materials: vec![
                Shader {
                    name: "M0".into(),
                    ..Default::default()
                },
                Shader {
                    name: "M1".into(),
                    ..Default::default()
                },
            ],
            meshes: vec![MeshObject {
                name: "Quad".into(),
                geometry: Geometry {
                    positions: vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
                    face_offsets: vec![0, 4],
                    corner_verts: vec![0, 1, 2, 3],
                    uvs: vec![[0., 0.], [1., 0.], [1., 1.], [0., 1.]],
                    material_indices: vec![1],
                    ..Default::default()
                },
                ..Default::default()
            }],
            ..Default::default()
        }
        .encode(Compression::Raw)?;
        let mut engine = NativeEngine::from_bytes(&bytes)?;
        let object = engine.find(Kind::Object, "Quad")?;
        let mesh = engine.find(Kind::Mesh, "Quad")?;
        let (mat_ptr, totcol) = {
            let value = engine.value(mesh)?;
            (value.ptr("mat"), value.int("totcol"))
        };
        assert_ne!(mat_ptr, 0);
        assert_eq!(totcol, 2);

        let out = engine.bmesh_ops_json("Quad", r#"[{"op":"triangulate"}]"#)?;
        let parsed: Json = serde_json::from_str(&out)?;
        assert_eq!(parsed["object"], json!("Quad"));
        assert_eq!(parsed["ops_applied"], json!(1));
        assert_eq!(parsed["verts"], json!(4));
        assert_eq!(parsed["faces"], json!(2));
        let after = engine.mesh_read(object)?;
        assert_eq!(after.face_count(), 2);
        assert_eq!(after.material_indices, vec![1, 1]);
        assert_eq!(after.uvs.len(), 6);
        assert_eq!(after.sharp_face, vec![false, false]);
        {
            let value = engine.value(mesh)?;
            assert_eq!(value.ptr("mat"), mat_ptr);
            assert_eq!(value.int("totcol"), totcol);
        }

        let output = engine.bmesh_apply(
            object,
            &[json!({"op": "transform", "translate": [1.0, 0.0, 0.0]})],
        )?;
        assert_eq!(output.positions.len(), 4);
        let moved = engine.mesh_read(object)?;
        assert_eq!(moved.positions[0], [1., 0., 0.]);
        assert_eq!(moved.uvs.as_ref(), after.uvs.as_ref());
        assert_eq!(moved.material_indices, vec![1, 1]);
        assert_eq!(moved.sharp_face, vec![false, false]);

        engine.mesh_upload(
            "Quad",
            &[0., 0., 0., 2., 0., 0., 0., 2., 0.],
            &[0, 1, 2],
            &[3],
            true,
        )?;
        let uploaded = engine.mesh_read(object)?;
        assert_eq!(uploaded.positions.len(), 3);
        assert!(uploaded.uvs.is_empty());
        assert_eq!(uploaded.sharp_face, vec![false]);
        let value = engine.value(mesh)?;
        assert_eq!(value.ptr("mat"), mat_ptr);
        assert_eq!(value.int("totcol"), totcol);
        Ok(())
    }

    #[test]
    fn uv_map_name_blocks_are_independent() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let object = triangle_upload(&mut engine)?;
        let mesh = engine.ptr(object, "data")?.expect("Tri mesh");
        let mut geometry = engine.mesh_geometry(object)?;
        geometry.uvs = vec![[0., 0.], [1., 0.], [0., 1.]];
        engine.mesh_replace(object, &geometry)?;
        let check = |engine: &NativeEngine| -> Result<()> {
            let value = engine.value(mesh)?;
            let active = value.ptr("active_uv_map_attribute");
            let default = value.ptr("default_uv_map_attribute");
            assert_ne!(active, 0);
            assert_ne!(default, 0);
            assert_ne!(active, default);
            assert!(value.block(active).is_some());
            assert!(value.block(default).is_some());
            assert_eq!(value.string("active_uv_map_attribute"), "UVMap");
            assert_eq!(value.string("default_uv_map_attribute"), "UVMap");
            let schema = require_modern_mesh(engine.document(), value)?;
            let inspect = inspect_attrs(engine.document(), value, &schema)?;
            let uv = inspect
                .attrs
                .iter()
                .find(|attr| {
                    attr.name == "UVMap"
                        && attr.domain == DOMAIN_CORNER
                        && attr.data_type == DT_FLOAT2
                })
                .expect("UVMap attribute");
            assert_ne!(uv.name_ptr, active);
            assert_ne!(uv.name_ptr, default);
            Ok(())
        };
        check(&engine)?;
        engine.edit(|e| {
            e.ptr(mesh.key, "default_uv_map_attribute", 0)?;
            Ok(())
        })?;
        engine.mesh_replace(object, &geometry)?;
        check(&engine)
    }

    #[test]
    fn weighted_meshes_rewrite_when_vertex_count_is_unchanged() -> Result<()> {
        let mut engine =
            NativeEngine::from_bytes(include_bytes!("../../tests/fixtures/eval/eval.blend"))?;
        let skin = engine.find(Kind::Object, "Skin")?;
        let mesh = engine.ptr(skin, "data")?.expect("Skin mesh");
        {
            let value = engine.value(mesh)?;
            let vdata = value.field("vdata").expect("vdata");
            assert_eq!(vdata.int("totlayer"), 1);
            let layer = vdata.array("layers").next().expect("weight layer");
            assert_eq!(layer.int("type"), CD_MDEFORMVERT);
        }
        engine.edit(|e| {
            e.ptr(mesh.key, "key", 0)?;
            Ok(())
        })?;
        engine.bmesh_ops_json("Skin", r#"[{"op":"transform","translate":[1.0,0.0,0.0]}]"#)?;
        assert_eq!(
            engine.mesh_read(skin)?.positions,
            vec![[1., 0., 0.], [2., 0., 0.], [1., 1., 0.]]
        );
        assert_eq!(
            engine.vertex_group_weights(skin, "Bone", 3)?,
            vec![1.0, 1.0, 1.0]
        );

        let mut legacy = NativeEngine::new()?;
        let tri = triangle_upload(&mut legacy)?;
        legacy.vertex_group_assign(tri, "Bone", &[], &[1.0, 0.5, 0.25], 0)?;
        legacy.bmesh_ops_json("Tri", r#"[{"op":"transform","translate":[1.0,0.0,0.0]}]"#)?;
        assert_eq!(legacy.mesh_read(tri)?.positions[0], [1., 0., 0.]);
        assert_eq!(
            legacy.vertex_group_weights(tri, "Bone", 3)?,
            vec![1.0, 0.5, 0.25]
        );
        Ok(())
    }

    #[test]
    fn topology_rewrites_drop_transient_selection_attributes() -> Result<()> {
        let mut engine =
            NativeEngine::from_bytes(include_bytes!("../../../../blood/ba-blend/testdata/instances.blend"))?;
        engine.bmesh_ops_json("Local", r#"[{"op":"triangulate"}]"#)?;
        let local = engine.find(Kind::Object, "Local")?;
        let local_mesh = engine.ptr(local, "data")?.expect("Local mesh");
        let value = engine.value(local_mesh)?;
        let schema = require_modern_mesh(engine.document(), value)?;
        assert!(
            inspect_attrs(engine.document(), value, &schema)?
                .attrs
                .iter()
                .all(|attr| !attr.name.starts_with(".select_")
                    && !attr.name.starts_with(".uv_select_"))
        );
        assert_eq!(engine.mesh_read(local)?.positions.len(), 4);

        let mut engine =
            NativeEngine::from_bytes(include_bytes!("../../tests/fixtures/eval/eval.blend"))?;
        engine.mesh_upload(
            "Copies",
            &[0., 0., 0., 1., 0., 0., 1., 1., 0., 0., 1., 0.],
            &[0, 1, 2, 3],
            &[4],
            false,
        )?;
        let copies = engine.find(Kind::Object, "Copies")?;
        let copies_mesh = engine.ptr(copies, "data")?.expect("Copies mesh");
        let value = engine.value(copies_mesh)?;
        let schema = require_modern_mesh(engine.document(), value)?;
        assert!(
            inspect_attrs(engine.document(), value, &schema)?
                .attrs
                .iter()
                .all(|attr| !attr.name.starts_with(".select_")
                    && !attr.name.starts_with(".uv_select_"))
        );
        assert_eq!(engine.mesh_read(copies)?.positions.len(), 4);

        let mut engine =
            NativeEngine::from_bytes(include_bytes!("../../../../blood/ba-blend/testdata/geometry.blend"))?;
        engine.bmesh_ops_json("Subdivided grid", r#"[{"op":"triangulate"}]"#)?;
        let sculpt = engine.find(Kind::Object, "Subdivided grid")?;
        let sculpt_mesh = engine.ptr(sculpt, "data")?.expect("Subdivided grid mesh");
        let value = engine.value(sculpt_mesh)?;
        let schema = require_modern_mesh(engine.document(), value)?;
        assert!(
            inspect_attrs(engine.document(), value, &schema)?
                .attrs
                .iter()
                .all(|attr| !attr.name.starts_with(".select_")
                    && !attr.name.starts_with(".uv_select_"))
        );
        engine.mesh_upload(
            "Subdivided grid",
            &[0., 0., 0., 1., 0., 0., 0., 1., 0.],
            &[0, 1, 2],
            &[3],
            true,
        )?;
        let value = engine.value(sculpt_mesh)?;
        let schema = require_modern_mesh(engine.document(), value)?;
        assert!(
            inspect_attrs(engine.document(), value, &schema)?
                .attrs
                .iter()
                .all(|attr| !attr.name.starts_with(".select_")
                    && !attr.name.starts_with(".uv_select_"))
        );
        assert!(engine.mesh_read(sculpt)?.uvs.is_empty());
        Ok(())
    }

    #[test]
    fn set_smooth_preserves_other_attributes() -> Result<()> {
        let bytes = Scene {
            materials: vec![Shader {
                name: "M".into(),
                ..Default::default()
            }],
            meshes: vec![MeshObject {
                name: "Quad".into(),
                geometry: Geometry {
                    positions: vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
                    face_offsets: vec![0, 4],
                    corner_verts: vec![0, 1, 2, 3],
                    uvs: vec![[0., 0.], [1., 0.], [1., 1.], [0., 1.]],
                    material_indices: vec![0],
                    ..Default::default()
                },
                ..Default::default()
            }],
            ..Default::default()
        }
        .encode(Compression::Raw)?;
        let mut engine = NativeEngine::from_bytes(&bytes)?;
        let object = engine.find(Kind::Object, "Quad")?;
        engine.mesh_set_smooth("Quad", false)?;
        let flat = engine.mesh_read(object)?;
        assert_eq!(flat.sharp_face, vec![true]);
        assert_eq!(flat.uvs.len(), 4);
        assert_eq!(flat.material_indices, vec![0]);
        engine.mesh_set_smooth("Quad", true)?;
        let smooth = engine.mesh_read(object)?;
        assert_eq!(smooth.sharp_face, vec![false]);
        assert_eq!(smooth.uvs.len(), 4);
        Ok(())
    }
}
