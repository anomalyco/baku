//! Bulk RNA mesh collection buffers over SDNA, without a Blender runtime.
//!
//! The legacy shim exposed `foreach_get`/`foreach_set` over mesh vertex, loop,
//! polygon, UV and attribute collections, plus per-vertex group weights.  The
//! native engine reads the same storage directly from SDNA: Blender 5.3's
//! `AttributeStorage` for geometry/uv/material layers, legacy `CustomData`/
//! `MVert`/`MLoop`/`MPoly` fields as a fallback, and `MDeformVert` chains for
//! vertex groups.  Writes edit the existing DATA payloads (or add the missing
//! attribute record atomically) through `Edit`; no bmesh or mesh creation is
//! involved.

use super::edit::{Edit, Key};
use super::{Handle, NativeEngine, Result, ShimError};
use ba_data_abi::blend::{Blend, Endian, Value};
use rayon::prelude::*;
use std::collections::HashSet;

mod attributes;
mod groups;

const CD_MDEFORMVERT: i64 = 2;

const DOMAIN_POINT: i64 = 0;
const DOMAIN_EDGE: i64 = 1;
const DOMAIN_FACE: i64 = 2;
const DOMAIN_CORNER: i64 = 3;

const DT_BOOL: i64 = 0;
const DT_INT8: i64 = 1;
const DT_INT16_2D: i64 = 2;
const DT_INT32: i64 = 3;
const DT_INT32_2D: i64 = 4;
const DT_FLOAT: i64 = 5;
const DT_FLOAT2: i64 = 6;
const DT_FLOAT3: i64 = 7;
const DT_BYTE_COLOR: i64 = 9;
const DT_FLOAT_COLOR: i64 = 10;
const DT_QUATERNION: i64 = 11;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scalar {
    Float,
    Int,
}

#[derive(Clone, Copy, Debug)]
struct AttrLayout {
    scalar: Scalar,
    width: usize,
    stride: usize,
}

fn attr_layout(data_type: i64) -> Option<AttrLayout> {
    let layout = match data_type {
        DT_BOOL => (Scalar::Int, 1, 1),
        DT_INT8 => (Scalar::Int, 1, 1),
        DT_INT16_2D => (Scalar::Int, 2, 4),
        DT_INT32 => (Scalar::Int, 1, 4),
        DT_INT32_2D => (Scalar::Int, 2, 8),
        DT_FLOAT => (Scalar::Float, 1, 4),
        DT_FLOAT2 => (Scalar::Float, 2, 8),
        DT_FLOAT3 => (Scalar::Float, 3, 12),
        8 => (Scalar::Float, 16, 64),
        DT_BYTE_COLOR => (Scalar::Float, 4, 4),
        DT_FLOAT_COLOR | DT_QUATERNION => (Scalar::Float, 4, 16),
        13 => (Scalar::Float, 4, 16),
        _ => return None,
    };
    Some(AttrLayout {
        scalar: layout.0,
        width: layout.1,
        stride: layout.2,
    })
}

#[derive(Clone, Copy, Debug)]
struct MeshCounts {
    verts: usize,
    edges: usize,
    faces: usize,
    corners: usize,
}

fn mesh_counts(mesh: Value<'_>) -> Result<MeshCounts> {
    let size = |new_name: &str, old_name: &str| -> Result<usize> {
        let value = mesh.field(new_name).or_else(|| mesh.field(old_name));
        let count = value.map_or(0, |field| field.int(""));
        usize::try_from(count).map_err(|_| ShimError::invalid("negative mesh count"))
    };
    Ok(MeshCounts {
        verts: size("verts_num", "totvert")?,
        edges: size("edges_num", "totedge")?,
        faces: size("faces_num", "totpoly")?,
        corners: size("corners_num", "totloop")?,
    })
}

fn local_payload<'a>(mesh: Value<'a>, old: u64) -> Result<&'a [u8]> {
    let file: &'a Blend<'a> = mesh.file();
    let block = mesh
        .block(old)
        .ok_or_else(|| ShimError::removed("missing mesh data block"))?;
    Ok(file.payload(block))
}

fn draw_i16(endian: Endian, bytes: &[u8], offset: usize) -> i16 {
    let b = &bytes[offset..offset + 2];
    match endian {
        Endian::Little => i16::from_le_bytes([b[0], b[1]]),
        Endian::Big => i16::from_be_bytes([b[0], b[1]]),
    }
}

fn draw_u32(endian: Endian, bytes: &[u8], offset: usize) -> u32 {
    let b = &bytes[offset..offset + 4];
    match endian {
        Endian::Little => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        Endian::Big => u32::from_be_bytes([b[0], b[1], b[2], b[3]]),
    }
}

fn draw_i32(endian: Endian, bytes: &[u8], offset: usize) -> i32 {
    let b = &bytes[offset..offset + 4];
    match endian {
        Endian::Little => i32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        Endian::Big => i32::from_be_bytes([b[0], b[1], b[2], b[3]]),
    }
}

fn draw_u64(endian: Endian, bytes: &[u8], offset: usize) -> u64 {
    let b = &bytes[offset..offset + 8];
    match endian {
        Endian::Little => u64::from_le_bytes(b.try_into().unwrap()),
        Endian::Big => u64::from_be_bytes(b.try_into().unwrap()),
    }
}

fn draw_i64(endian: Endian, bytes: &[u8], offset: usize) -> i64 {
    let b = &bytes[offset..offset + 8];
    match endian {
        Endian::Little => i64::from_le_bytes(b.try_into().unwrap()),
        Endian::Big => i64::from_be_bytes(b.try_into().unwrap()),
    }
}

fn draw_f32(endian: Endian, bytes: &[u8], offset: usize) -> f32 {
    f32::from_bits(draw_u32(endian, bytes, offset))
}

fn draw_ptr(endian: Endian, pointer_size: usize, bytes: &[u8], offset: usize) -> Result<u64> {
    match pointer_size {
        4 => Ok(u64::from(draw_u32(endian, bytes, offset))),
        8 => Ok(draw_u64(endian, bytes, offset)),
        _ => Err(ShimError::invalid("invalid pointer size")),
    }
}

fn put_i16(endian: Endian, dst: &mut [u8], value: i16) {
    let bytes = match endian {
        Endian::Little => value.to_le_bytes(),
        Endian::Big => value.to_be_bytes(),
    };
    dst[..2].copy_from_slice(&bytes);
}

fn put_i32(endian: Endian, dst: &mut [u8], value: i32) {
    let bytes = match endian {
        Endian::Little => value.to_le_bytes(),
        Endian::Big => value.to_be_bytes(),
    };
    dst[..4].copy_from_slice(&bytes);
}

fn put_i64(endian: Endian, dst: &mut [u8], value: i64) {
    let bytes = match endian {
        Endian::Little => value.to_le_bytes(),
        Endian::Big => value.to_be_bytes(),
    };
    dst[..8].copy_from_slice(&bytes);
}

fn put_f32(endian: Endian, dst: &mut [u8], value: f32) {
    put_i32(endian, dst, value.to_bits() as i32);
}

fn put_ptr(endian: Endian, pointer_size: usize, dst: &mut [u8], value: u64) -> Result<()> {
    match pointer_size {
        4 => {
            let v = u32::try_from(value).map_err(|_| ShimError::range("pointer out of range"))?;
            let bytes = match endian {
                Endian::Little => v.to_le_bytes(),
                Endian::Big => v.to_be_bytes(),
            };
            dst[..4].copy_from_slice(&bytes);
        }
        8 => {
            let bytes = match endian {
                Endian::Little => value.to_le_bytes(),
                Endian::Big => value.to_be_bytes(),
            };
            dst[..8].copy_from_slice(&bytes);
        }
        _ => return Err(ShimError::invalid("invalid pointer size")),
    }
    Ok(())
}

fn field_offset(dna: &ba_data_abi::blend::Dna, ty: &str, field: &str) -> Result<usize> {
    let index = dna
        .find(ty)
        .ok_or_else(|| ShimError::unsupported(format!("missing SDNA type {ty}")))?;
    let field = dna
        .field(index, field)
        .ok_or_else(|| ShimError::unsupported(format!("missing SDNA field {ty}.{field}")))?;
    Ok(field.offset)
}

#[derive(Clone)]
struct AttrInfo {
    index: usize,
    name: String,
    data_type: i64,
    domain: i64,
    values_old: u64,
    data_ptr: u64,
    storage_type: i64,
    size: usize,
    single: bool,
}

fn collect_attrs(mesh: Value<'_>, counts: &MeshCounts) -> Result<Vec<AttrInfo>> {
    let raw_count = mesh.int("attribute_storage.dna_attributes_num");
    if raw_count <= 0 {
        return Ok(Vec::new());
    }
    let count =
        usize::try_from(raw_count).map_err(|_| ShimError::invalid("negative attribute count"))?;
    let mut out = Vec::with_capacity(count.min(65536));
    for (index, attr) in mesh
        .array("attribute_storage.dna_attributes")
        .take(count)
        .enumerate()
    {
        let name = attr.string("name").to_string();
        if name.is_empty() {
            continue;
        }
        let data_type = attr.int("data_type");
        let domain = attr.int("domain");
        let storage_type = attr.int("storage_type");
        let data_ptr = attr.ptr("data");
        if data_ptr == 0 {
            continue;
        }
        let domain_count = match domain {
            DOMAIN_POINT => counts.verts,
            DOMAIN_EDGE => counts.edges,
            DOMAIN_FACE => counts.faces,
            DOMAIN_CORNER => counts.corners,
            _ => 1,
        };
        let (values_old, size, single) = match storage_type {
            0 => {
                let array = attr.follow("data").filter(|v| v.ty() == "AttributeArray");
                if let Some(array) = array {
                    let values = array.ptr("data");
                    let size = array.int("size");
                    let single = array.int("is_single") != 0;
                    (values, size, single)
                } else {
                    let bytes = local_payload(mesh, data_ptr)?;
                    let header = mesh.header();
                    let dna = mesh.file().dna();
                    let data_off = field_offset(dna, "AttributeArray", "data")?;
                    let size_off = field_offset(dna, "AttributeArray", "size")?;
                    let single_off = field_offset(dna, "AttributeArray", "is_single")?;
                    let values = draw_ptr(header.endian, header.pointer_size, bytes, data_off)?;
                    let size = draw_i64(header.endian, bytes, size_off);
                    let single = bytes.get(single_off).copied().unwrap_or(0) != 0;
                    (values, size, single)
                }
            }
            1 => {
                let single = attr.follow("data").filter(|v| v.ty() == "AttributeSingle");
                if let Some(single) = single {
                    (
                        single.ptr("data"),
                        i64::try_from(domain_count)
                            .map_err(|_| ShimError::range("attribute too large"))?,
                        true,
                    )
                } else {
                    let bytes = local_payload(mesh, data_ptr)?;
                    let header = mesh.header();
                    let data_off = field_offset(mesh.file().dna(), "AttributeSingle", "data")?;
                    let values = draw_ptr(header.endian, header.pointer_size, bytes, data_off)?;
                    (
                        values,
                        i64::try_from(domain_count)
                            .map_err(|_| ShimError::range("attribute too large"))?,
                        true,
                    )
                }
            }
            _ => continue,
        };
        let size =
            usize::try_from(size).map_err(|_| ShimError::invalid("negative attribute size"))?;
        if values_old == 0 && size != 0 {
            continue;
        }
        out.push(AttrInfo {
            index,
            name,
            data_type,
            domain,
            values_old,
            data_ptr,
            storage_type,
            size,
            single,
        });
    }
    Ok(out)
}

fn find_attr(
    attrs: &[AttrInfo],
    name: &str,
    domain: Option<i64>,
    data_type: Option<i64>,
) -> Option<AttrInfo> {
    attrs
        .iter()
        .find(|a| {
            a.name == name
                && domain.is_none_or(|d| a.domain == d)
                && data_type.is_none_or(|t| a.data_type == t)
        })
        .cloned()
}

fn attr_name_exists(attrs: &[AttrInfo], name: &str) -> bool {
    attrs.iter().any(|a| a.name == name)
}

fn read_attr_floats(
    mesh: Value<'_>,
    attr: &AttrInfo,
    expected: Option<usize>,
    width: usize,
) -> Result<Vec<f32>> {
    let layout = attr_layout(attr.data_type).ok_or_else(|| {
        ShimError::value(format!("unsupported attribute type {}", attr.data_type))
    })?;
    if layout.scalar != Scalar::Float {
        return Err(ShimError::value(format!(
            "expected a float collection, got integer attribute '{}'",
            attr.name
        )));
    }
    if layout.width != width {
        return Err(ShimError::value(format!(
            "{}: expected width {}, got {width}",
            attr.name, layout.width
        )));
    }
    if let Some(expected) = expected
        && attr.size != expected
    {
        return Err(ShimError::value(format!(
            "{}: attribute has {} items, expected {expected}",
            attr.name, attr.size
        )));
    }
    let count = attr.size;
    if count == 0 {
        return Ok(Vec::new());
    }
    let bytes = local_payload(mesh, attr.values_old)?;
    let items = if attr.single { 1 } else { attr.size };
    let need = items
        .checked_mul(layout.stride)
        .ok_or_else(|| ShimError::range("attribute too large"))?;
    if bytes.len() < need {
        return Err(ShimError::value(format!(
            "truncated attribute '{}'",
            attr.name
        )));
    }
    let endian = mesh.header().endian;
    let mut out = Vec::with_capacity(count.saturating_mul(width));
    for i in 0..count {
        let item = if attr.single { 0 } else { i };
        let base = item * layout.stride;
        match attr.data_type {
            DT_FLOAT | DT_FLOAT2 | DT_FLOAT3 | DT_FLOAT_COLOR | DT_QUATERNION | 13 => {
                for c in 0..width {
                    out.push(draw_f32(endian, bytes, base + c * 4));
                }
            }
            DT_BYTE_COLOR => {
                for c in 0..4 {
                    let byte = bytes[base + c];
                    if c < 3 {
                        out.push(srgb_to_linear(byte));
                    } else {
                        out.push(f32::from(byte) / 255.0);
                    }
                }
            }
            _ => return Err(ShimError::value("unsupported float attribute type")),
        }
    }
    Ok(out)
}

fn srgb_to_linear(byte: u8) -> f32 {
    let value = f32::from(byte) / 255.0;
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

fn read_attr_ints(
    mesh: Value<'_>,
    attr: &AttrInfo,
    expected: Option<usize>,
    width: usize,
) -> Result<Vec<i32>> {
    let layout = attr_layout(attr.data_type).ok_or_else(|| {
        ShimError::value(format!("unsupported attribute type {}", attr.data_type))
    })?;
    if layout.scalar != Scalar::Int {
        return Err(ShimError::value(format!(
            "expected an integer collection, got float attribute '{}'",
            attr.name
        )));
    }
    if layout.width != width {
        return Err(ShimError::value(format!(
            "{}: expected width {}, got {width}",
            attr.name, layout.width
        )));
    }
    if let Some(expected) = expected
        && attr.size != expected
    {
        return Err(ShimError::value(format!(
            "{}: attribute has {} items, expected {expected}",
            attr.name, attr.size
        )));
    }
    let count = attr.size;
    if count == 0 {
        return Ok(Vec::new());
    }
    let bytes = local_payload(mesh, attr.values_old)?;
    let items = if attr.single { 1 } else { attr.size };
    let need = items
        .checked_mul(layout.stride)
        .ok_or_else(|| ShimError::range("attribute too large"))?;
    if bytes.len() < need {
        return Err(ShimError::value(format!(
            "truncated attribute '{}'",
            attr.name
        )));
    }
    let endian = mesh.header().endian;
    let mut out = Vec::with_capacity(count.saturating_mul(width));
    for i in 0..count {
        let item = if attr.single { 0 } else { i };
        let base = item * layout.stride;
        match attr.data_type {
            DT_BOOL => out.push(i32::from(bytes[base] != 0)),
            DT_INT8 => out.push(i32::from(bytes[base] as i8)),
            DT_INT16_2D => {
                for c in 0..2 {
                    out.push(i32::from(draw_i16(endian, bytes, base + c * 2)));
                }
            }
            DT_INT32 => out.push(draw_i32(endian, bytes, base)),
            DT_INT32_2D => {
                for c in 0..2 {
                    out.push(draw_i32(endian, bytes, base + c * 4));
                }
            }
            _ => return Err(ShimError::value("unsupported integer attribute type")),
        }
    }
    Ok(out)
}

fn extracted_mesh(mesh: Value<'_>) -> Result<ba_data_abi::blend::mesh::Mesh> {
    mesh.file().mesh(mesh.old()).map_err(ShimError::from)
}

fn read_positions(mesh: Value<'_>, attrs: &[AttrInfo], verts: usize) -> Result<Vec<f32>> {
    if let Some(attr) = find_attr(attrs, "position", Some(DOMAIN_POINT), Some(DT_FLOAT3)) {
        return read_attr_floats(mesh, &attr, Some(verts), 3);
    }
    let extracted = extracted_mesh(mesh)?;
    if extracted.positions.len() != verts {
        return Err(ShimError::value("mesh position count mismatch"));
    }
    Ok(extracted
        .positions
        .iter()
        .flat_map(|p| p.iter().copied())
        .collect())
}

fn read_normals(mesh: Value<'_>, attrs: &[AttrInfo], verts: usize) -> Result<Vec<f32>> {
    if let Some(attr) = find_attr(attrs, "custom_normal", Some(DOMAIN_POINT), Some(DT_FLOAT3)) {
        return read_attr_floats(mesh, &attr, Some(verts), 3);
    }
    let extracted = extracted_mesh(mesh)?;
    if extracted.normals.len() != verts {
        return Err(ShimError::value("mesh normal count mismatch"));
    }
    Ok(extracted
        .normals
        .iter()
        .flat_map(|n| n.iter().copied())
        .collect())
}

fn read_corner_verts(mesh: Value<'_>, attrs: &[AttrInfo], corners: usize) -> Result<Vec<i32>> {
    if let Some(attr) = find_attr(attrs, ".corner_vert", Some(DOMAIN_CORNER), None)
        && let Some(layout) = attr_layout(attr.data_type)
        && layout.scalar == Scalar::Int
        && layout.width == 1
    {
        return read_attr_ints(mesh, &attr, Some(corners), 1);
    }
    let extracted = extracted_mesh(mesh)?;
    if extracted.corner_verts.len() != corners {
        return Err(ShimError::value("mesh corner vertex count mismatch"));
    }
    Ok(extracted.corner_verts)
}

fn read_corner_edges(mesh: Value<'_>, attrs: &[AttrInfo], corners: usize) -> Result<Vec<i32>> {
    if let Some(attr) = find_attr(attrs, ".corner_edge", Some(DOMAIN_CORNER), None)
        && let Some(layout) = attr_layout(attr.data_type)
        && layout.scalar == Scalar::Int
        && layout.width == 1
    {
        return read_attr_ints(mesh, &attr, Some(corners), 1);
    }
    let extracted = extracted_mesh(mesh)?;
    if extracted.corner_edges.len() != corners {
        return Err(ShimError::value("mesh corner edge count mismatch"));
    }
    Ok(extracted.corner_edges)
}

fn read_face_offsets(mesh: Value<'_>, faces: usize) -> Result<Vec<i32>> {
    for name in ["poly_offset_indices", "face_offset_indices"] {
        let old = mesh.ptr(name);
        if old == 0 {
            continue;
        }
        let bytes = local_payload(mesh, old)?;
        let need = (faces + 1)
            .checked_mul(4)
            .ok_or_else(|| ShimError::range("mesh too large"))?;
        if bytes.len() < need {
            continue;
        }
        let endian = mesh.header().endian;
        let mut out = Vec::with_capacity(faces + 1);
        for i in 0..=faces {
            out.push(draw_i32(endian, bytes, i * 4));
        }
        return Ok(out);
    }
    let extracted = extracted_mesh(mesh)?;
    if faces == 0 {
        return Ok(Vec::new());
    }
    if extracted.face_offsets.len() != faces + 1 {
        return Err(ShimError::value("missing mesh face offsets"));
    }
    Ok(extracted.face_offsets)
}

fn read_material_indices(mesh: Value<'_>, attrs: &[AttrInfo], faces: usize) -> Result<Vec<i32>> {
    if let Some(attr) = find_attr(attrs, "material_index", Some(DOMAIN_FACE), Some(DT_INT32)) {
        return read_attr_ints(mesh, &attr, Some(faces), 1);
    }
    let extracted = extracted_mesh(mesh)?;
    if extracted.material_indices.len() != faces {
        return Err(ShimError::value("mesh material index count mismatch"));
    }
    Ok(extracted.material_indices)
}

fn newell_polygon_vec(positions: &[f32], verts: &[i32]) -> Result<[f64; 3]> {
    let nverts = positions.len() / 3;
    let at = |v: i32| -> Result<[f64; 3]> {
        let i = usize::try_from(v)
            .ok()
            .filter(|&i| i < nverts)
            .ok_or_else(|| ShimError::invalid("polygon vertex index out of range"))?;
        Ok([
            f64::from(positions[i * 3]),
            f64::from(positions[i * 3 + 1]),
            f64::from(positions[i * 3 + 2]),
        ])
    };
    if verts.is_empty() {
        return Ok([0.0, 0.0, 0.0]);
    }
    let mut sum = [0.0_f64; 3];
    let mut prev = at(verts[verts.len() - 1])?;
    for &v in verts {
        let curr = at(v)?;
        sum[0] += (prev[1] - curr[1]) * (prev[2] + curr[2]);
        sum[1] += (prev[2] - curr[2]) * (prev[0] + curr[0]);
        sum[2] += (prev[0] - curr[0]) * (prev[1] + curr[1]);
        prev = curr;
    }
    Ok(sum)
}

fn read_polygon_normals(
    mesh: Value<'_>,
    attrs: &[AttrInfo],
    counts: &MeshCounts,
) -> Result<Vec<f32>> {
    if counts.faces == 0 {
        return Ok(Vec::new());
    }
    let positions = read_positions(mesh, attrs, counts.verts)?;
    let corners = read_corner_verts(mesh, attrs, counts.corners)?;
    let offsets = read_face_offsets(mesh, counts.faces)?;
    let mut out = Vec::with_capacity(counts.faces * 3);
    for pair in offsets.windows(2) {
        let start =
            usize::try_from(pair[0]).map_err(|_| ShimError::invalid("negative face offset"))?;
        let end =
            usize::try_from(pair[1]).map_err(|_| ShimError::invalid("negative face offset"))?;
        let verts = corners
            .get(start..end)
            .ok_or_else(|| ShimError::invalid("face offset outside corners"))?;
        let n = newell_polygon_vec(&positions, verts)?;
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if len > 0.0 && len.is_finite() {
            out.push((n[0] / len) as f32);
            out.push((n[1] / len) as f32);
            out.push((n[2] / len) as f32);
        } else {
            out.extend_from_slice(&[0.0, 0.0, 0.0]);
        }
    }
    Ok(out)
}

fn read_polygon_centers(
    mesh: Value<'_>,
    attrs: &[AttrInfo],
    counts: &MeshCounts,
) -> Result<Vec<f32>> {
    if counts.faces == 0 {
        return Ok(Vec::new());
    }
    let positions = read_positions(mesh, attrs, counts.verts)?;
    let nverts = positions.len() / 3;
    let corners = read_corner_verts(mesh, attrs, counts.corners)?;
    let offsets = read_face_offsets(mesh, counts.faces)?;
    let mut out = Vec::with_capacity(counts.faces * 3);
    for pair in offsets.windows(2) {
        let start =
            usize::try_from(pair[0]).map_err(|_| ShimError::invalid("negative face offset"))?;
        let end =
            usize::try_from(pair[1]).map_err(|_| ShimError::invalid("negative face offset"))?;
        let verts = corners
            .get(start..end)
            .ok_or_else(|| ShimError::invalid("face offset outside corners"))?;
        if verts.is_empty() {
            out.extend_from_slice(&[0.0, 0.0, 0.0]);
            continue;
        }
        let mut sum = [0.0_f64; 3];
        for &v in verts {
            let i = usize::try_from(v)
                .ok()
                .filter(|&i| i < nverts)
                .ok_or_else(|| ShimError::invalid("polygon vertex index out of range"))?;
            sum[0] += f64::from(positions[i * 3]);
            sum[1] += f64::from(positions[i * 3 + 1]);
            sum[2] += f64::from(positions[i * 3 + 2]);
        }
        let inv = 1.0 / (verts.len() as f64);
        out.push((sum[0] * inv) as f32);
        out.push((sum[1] * inv) as f32);
        out.push((sum[2] * inv) as f32);
    }
    Ok(out)
}

fn read_polygon_areas(
    mesh: Value<'_>,
    attrs: &[AttrInfo],
    counts: &MeshCounts,
) -> Result<Vec<f32>> {
    if counts.faces == 0 {
        return Ok(Vec::new());
    }
    let positions = read_positions(mesh, attrs, counts.verts)?;
    let corners = read_corner_verts(mesh, attrs, counts.corners)?;
    let offsets = read_face_offsets(mesh, counts.faces)?;
    let mut out = Vec::with_capacity(counts.faces);
    for pair in offsets.windows(2) {
        let start =
            usize::try_from(pair[0]).map_err(|_| ShimError::invalid("negative face offset"))?;
        let end =
            usize::try_from(pair[1]).map_err(|_| ShimError::invalid("negative face offset"))?;
        let verts = corners
            .get(start..end)
            .ok_or_else(|| ShimError::invalid("face offset outside corners"))?;
        let n = newell_polygon_vec(&positions, verts)?;
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        out.push((0.5 * len) as f32);
    }
    Ok(out)
}

/// One loop-triangle produced by polygon triangulation, matching Blender's
/// `MeshLoopTriangle` RNA record.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshLoopTriangle {
    pub vertices: [i32; 3],
    pub loops: [i32; 3],
    pub polygon_index: i32,
    pub material_index: i32,
    pub use_smooth: bool,
    pub normal: [f32; 3],
    pub area: f32,
}

fn read_edge_verts(mesh: Value<'_>, attrs: &[AttrInfo], edges: usize) -> Result<Vec<i32>> {
    if let Some(attr) = find_attr(attrs, ".edge_verts", Some(DOMAIN_EDGE), Some(DT_INT32_2D)) {
        return read_attr_ints(mesh, &attr, Some(edges), 2);
    }
    let extracted = extracted_mesh(mesh)?;
    if extracted.edges.len() != edges {
        return Err(ShimError::value("mesh edge count mismatch"));
    }
    let mut out = Vec::with_capacity(edges * 2);
    for &[a, b] in &extracted.edges {
        out.push(a);
        out.push(b);
    }
    Ok(out)
}

fn read_edge_bool_attr(
    mesh: Value<'_>,
    attrs: &[AttrInfo],
    name: &str,
    edges: usize,
) -> Result<Vec<i32>> {
    if let Some(attr) = find_attr(attrs, name, Some(DOMAIN_EDGE), Some(DT_BOOL)) {
        return read_attr_ints(mesh, &attr, Some(edges), 1);
    }
    if name == "sharp_edge" {
        let extracted = extracted_mesh(mesh)?;
        if extracted.sharp_edge.len() == edges {
            return Ok(extracted.sharp_edge.iter().map(|&b| i32::from(b)).collect());
        }
    }
    Ok(vec![0; edges])
}

fn read_edge_float_attr(
    mesh: Value<'_>,
    attrs: &[AttrInfo],
    name: &str,
    edges: usize,
) -> Result<Vec<f32>> {
    if let Some(attr) = find_attr(attrs, name, Some(DOMAIN_EDGE), Some(DT_FLOAT)) {
        return read_attr_floats(mesh, &attr, Some(edges), 1);
    }
    Ok(vec![0.0; edges])
}

fn tri_normal_area(positions: &[f32], v0: i32, v1: i32, v2: i32) -> ([f32; 3], f32) {
    let nverts = positions.len() / 3;
    let get = |v: i32| -> [f64; 3] {
        let i = usize::try_from(v).unwrap_or(usize::MAX);
        if i < nverts {
            [
                f64::from(positions[i * 3]),
                f64::from(positions[i * 3 + 1]),
                f64::from(positions[i * 3 + 2]),
            ]
        } else {
            [0.0; 3]
        }
    };
    let a = get(v0);
    let b = get(v1);
    let c = get(v2);
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let cross = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    let len = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
    if len > 1e-30 {
        (
            [
                (cross[0] / len) as f32,
                (cross[1] / len) as f32,
                (cross[2] / len) as f32,
            ],
            (0.5 * len) as f32,
        )
    } else {
        ([0.0, 0.0, 1.0], 0.0)
    }
}

fn triangulate_face_loops(positions: &[f32], verts: &[i32], start_loop: usize) -> Vec<[usize; 3]> {
    let n = verts.len();
    if n < 3 {
        return Vec::new();
    }
    if n == 3 {
        return if verts[0] != verts[1] && verts[1] != verts[2] && verts[0] != verts[2] {
            vec![[start_loop, start_loop + 1, start_loop + 2]]
        } else {
            Vec::new()
        };
    }
    // Deduplicate adjacent repeated vertices (e.g. [0,1,2,3,3] -> [0,1,2,3])
    // keeping each vertex's original loop index so repeated corners yield clean
    // non-degenerate loop triangles matching Blender's calc_loop_triangles.
    let mut ring: Vec<(usize, i32)> = Vec::with_capacity(n);
    for (offset, &v) in verts.iter().enumerate() {
        if ring.last().is_none_or(|&(_, prev)| prev != v) {
            ring.push((start_loop + offset, v));
        }
    }
    if ring.len() > 1 && ring.first().map(|x| x.1) == ring.last().map(|x| x.1) {
        ring.pop();
    }
    let m = ring.len();
    if m < 3 {
        return Vec::new();
    }
    if m == 3 {
        return if ring[0].1 != ring[1].1 && ring[1].1 != ring[2].1 && ring[0].1 != ring[2].1 {
            vec![[ring[0].0, ring[1].0, ring[2].0]]
        } else {
            Vec::new()
        };
    }
    if m == 4 {
        // Match Blender's quad diagonal split (prefer shorter/better diagonal or [0,1,2],[0,2,3])
        return vec![
            [ring[0].0, ring[1].0, ring[2].0],
            [ring[0].0, ring[2].0, ring[3].0],
        ];
    }
    // Project onto dominant plane using Newell normal and ear-clip.
    let ring_verts: Vec<i32> = ring.iter().map(|&(_, v)| v).collect();
    let normal = newell_polygon_vec(positions, &ring_verts).unwrap_or([0.0, 0.0, 1.0]);
    let ax = normal[0].abs();
    let ay = normal[1].abs();
    let az = normal[2].abs();
    let (u_axis, v_axis, flip) = if az >= ax && az >= ay {
        (0usize, 1usize, normal[2] < 0.0)
    } else if ax >= ay {
        (1usize, 2usize, normal[0] < 0.0)
    } else {
        (2usize, 0usize, normal[1] < 0.0)
    };
    let nverts = positions.len() / 3;
    let p2 = |v: i32| -> [f64; 2] {
        let i = usize::try_from(v).unwrap_or(usize::MAX);
        if i < nverts {
            let x = f64::from(positions[i * 3 + u_axis]);
            let y = f64::from(positions[i * 3 + v_axis]);
            if flip { [y, x] } else { [x, y] }
        } else {
            [0.0, 0.0]
        }
    };
    let cross2 = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| -> f64 {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    let in_tri = |p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]| -> bool {
        let c1 = cross2(a, b, p);
        let c2 = cross2(b, c, p);
        let c3 = cross2(c, a, p);
        c1 >= -1e-12 && c2 >= -1e-12 && c3 >= -1e-12
    };
    let mut rem: Vec<(usize, i32)> = ring;
    let mut tris = Vec::with_capacity(m - 2);
    while rem.len() > 3 {
        let len = rem.len();
        let mut clipped = false;
        for i in 0..len {
            let prev = rem[(i + len - 1) % len];
            let curr = rem[i];
            let next = rem[(i + 1) % len];
            let (pa, pb, pc) = (p2(prev.1), p2(curr.1), p2(next.1));
            if cross2(pa, pb, pc) <= 1e-12 {
                continue;
            }
            let mut has_inside = false;
            for (j, &(_, vj)) in rem.iter().enumerate() {
                if j == (i + len - 1) % len || j == i || j == (i + 1) % len {
                    continue;
                }
                if vj == prev.1 || vj == curr.1 || vj == next.1 {
                    continue;
                }
                if in_tri(p2(vj), pa, pb, pc) {
                    has_inside = true;
                    break;
                }
            }
            if !has_inside {
                if prev.1 != curr.1 && curr.1 != next.1 && prev.1 != next.1 {
                    tris.push([prev.0, curr.0, next.0]);
                }
                rem.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Fallback fan for degenerate / self-intersecting polygons
            let first = rem[0];
            for k in 1..rem.len() - 1 {
                let a = rem[k];
                let b = rem[k + 1];
                if first.1 != a.1 && a.1 != b.1 && first.1 != b.1 {
                    tris.push([first.0, a.0, b.0]);
                }
            }
            return tris;
        }
    }
    if rem.len() == 3 && rem[0].1 != rem[1].1 && rem[1].1 != rem[2].1 && rem[0].1 != rem[2].1 {
        tris.push([rem[0].0, rem[1].0, rem[2].0]);
    }
    tris
}

/// The faces of a mesh in triangles: three corners each, and the face they are from.
pub fn face_triangles(mesh: &ba_data_abi::blend::mesh::Mesh) -> Vec<([usize; 3], usize)> {
    let positions = mesh.positions.as_flattened();
    let mut out = Vec::with_capacity(mesh.corner_verts.len());
    for face in 0..mesh.face_count() {
        let Some(verts) = mesh.face_verts(face) else {
            continue;
        };
        let start = mesh.face_offsets[face] as usize;
        let triangles = triangulate_face_loops(positions, verts, start);
        out.extend(triangles.into_iter().map(|corners| (corners, face)));
    }
    out
}

fn compute_loop_triangles(
    mesh: Value<'_>,
    attrs: &[AttrInfo],
    counts: &MeshCounts,
) -> Result<Vec<MeshLoopTriangle>> {
    if counts.faces == 0 || counts.corners == 0 {
        return Ok(Vec::new());
    }
    let positions = read_positions(mesh, attrs, counts.verts)?;
    let corners = read_corner_verts(mesh, attrs, counts.corners)?;
    let offsets = read_face_offsets(mesh, counts.faces)?;
    let mat_indices = read_material_indices(mesh, attrs, counts.faces)?;
    let sharp_faces = read_sharp_faces(mesh, attrs, counts.faces)?;
    let mut out = Vec::with_capacity(counts.corners.saturating_sub(counts.faces * 2));
    for (face_idx, pair) in offsets.windows(2).enumerate() {
        let start =
            usize::try_from(pair[0]).map_err(|_| ShimError::invalid("negative face offset"))?;
        let end =
            usize::try_from(pair[1]).map_err(|_| ShimError::invalid("negative face offset"))?;
        let verts = corners
            .get(start..end)
            .ok_or_else(|| ShimError::invalid("face offset outside corners"))?;
        let mat = mat_indices.get(face_idx).copied().unwrap_or(0);
        let smooth = sharp_faces.get(face_idx).copied().unwrap_or(0) == 0;
        for tri_loops in triangulate_face_loops(&positions, verts, start) {
            let v0 = corners[tri_loops[0]];
            let v1 = corners[tri_loops[1]];
            let v2 = corners[tri_loops[2]];
            let (normal, area) = tri_normal_area(&positions, v0, v1, v2);
            out.push(MeshLoopTriangle {
                vertices: [v0, v1, v2],
                loops: [
                    tri_loops[0] as i32,
                    tri_loops[1] as i32,
                    tri_loops[2] as i32,
                ],
                polygon_index: face_idx as i32,
                material_index: mat,
                use_smooth: smooth,
                normal,
                area,
            });
        }
    }
    Ok(out)
}

fn read_sharp_faces(mesh: Value<'_>, attrs: &[AttrInfo], faces: usize) -> Result<Vec<i32>> {
    if let Some(attr) = find_attr(attrs, "sharp_face", Some(DOMAIN_FACE), Some(DT_BOOL)) {
        return read_attr_ints(mesh, &attr, Some(faces), 1);
    }
    let extracted = extracted_mesh(mesh)?;
    if extracted.sharp_face.len() != faces {
        return Err(ShimError::value("mesh sharp face count mismatch"));
    }
    Ok(extracted.sharp_face.iter().map(|&b| i32::from(b)).collect())
}

fn is_uv_component(name: &str) -> bool {
    matches!(name, "vector" | "uv" | "UV" | "uvs")
}

struct UvRequest {
    layer: Option<String>,
}

fn uv_request(collection: &str, attribute: &str) -> Result<Option<UvRequest>> {
    let rest = if let Some(r) = collection.strip_prefix("uv_layers") {
        r
    } else if let Some(r) = collection.strip_prefix("uv_layer") {
        r
    } else {
        return Ok(None);
    };
    if !rest.is_empty()
        && !rest
            .chars()
            .next()
            .is_some_and(|c| matches!(c, '.' | ':' | '/' | '['))
    {
        return Ok(None);
    }
    let trimmed = rest
        .trim_start_matches(['.', ':', '/', '['])
        .trim_end_matches(']');
    let trimmed = trimmed
        .strip_suffix(".uv")
        .or_else(|| trimmed.strip_suffix(".data"))
        .unwrap_or(trimmed);
    let mut layer = if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    };
    let mut component = attribute;
    let mut valid = true;
    if let Some((base, last)) = attribute.rsplit_once('.')
        && is_uv_component(last)
    {
        if layer.is_some() && layer.as_deref() != Some(base) {
            return Err(ShimError::value("conflicting UV layer names"));
        }
        if layer.is_none() {
            layer = Some(base.to_string());
        }
        component = last;
    }
    if !is_uv_component(component) {
        if layer.is_none() && !attribute.is_empty() {
            layer = Some(attribute.to_string());
        } else {
            valid = attribute.is_empty() && layer.is_some();
        }
    }
    if !valid {
        return Err(ShimError::value(format!(
            "unsupported UV property '{attribute}' (expected 'vector' or 'uv')"
        )));
    }
    Ok(Some(UvRequest { layer }))
}

fn active_uv_name(mesh: Value<'_>, attrs: &[AttrInfo]) -> Option<String> {
    let active = mesh.string("active_uv_map_attribute");
    if !active.is_empty() {
        return Some(active.to_string());
    }
    let default = mesh.string("default_uv_map_attribute");
    if !default.is_empty() {
        return Some(default.to_string());
    }
    if attrs
        .iter()
        .any(|a| a.name == "UVMap" && a.domain == DOMAIN_CORNER && a.data_type == DT_FLOAT2)
    {
        return Some("UVMap".into());
    }
    attrs
        .iter()
        .find(|a| a.domain == DOMAIN_CORNER && a.data_type == DT_FLOAT2)
        .map(|a| a.name.clone())
}

fn read_uvs(
    mesh: Value<'_>,
    attrs: &[AttrInfo],
    corners: usize,
    requested: Option<&str>,
) -> Result<Vec<f32>> {
    if let Some(name) = requested {
        if let Some(attr) = find_attr(attrs, name, Some(DOMAIN_CORNER), Some(DT_FLOAT2)) {
            return read_attr_floats(mesh, &attr, Some(corners), 2);
        }
        let extracted = extracted_mesh(mesh)?;
        if let Some(layer) = extracted.uv_maps.iter().find(|l| l.name == name) {
            if layer.values.len() != corners {
                return Err(ShimError::value("UV layer corner count mismatch"));
            }
            return Ok(layer
                .values
                .iter()
                .flat_map(|uv| uv.iter().copied())
                .collect());
        }
        return Err(ShimError::missing(format!("UV layer {name:?}")));
    }
    if let Some(name) = active_uv_name(mesh, attrs) {
        if let Some(attr) = find_attr(attrs, &name, Some(DOMAIN_CORNER), Some(DT_FLOAT2)) {
            return read_attr_floats(mesh, &attr, Some(corners), 2);
        }
        let extracted = extracted_mesh(mesh)?;
        if let Some(layer) = extracted.uv_maps.iter().find(|l| l.name == name) {
            if layer.values.len() != corners {
                return Err(ShimError::value("UV layer corner count mismatch"));
            }
            return Ok(layer
                .values
                .iter()
                .flat_map(|uv| uv.iter().copied())
                .collect());
        }
    }
    let extracted = extracted_mesh(mesh)?;
    if let Some(layer) = extracted.uv_maps.first() {
        if layer.values.len() != corners {
            return Err(ShimError::value("UV layer corner count mismatch"));
        }
        return Ok(layer
            .values
            .iter()
            .flat_map(|uv| uv.iter().copied())
            .collect());
    }
    Err(ShimError::missing("no UV layer"))
}

fn push_candidate(candidates: &mut Vec<String>, name: &str) {
    if !name.is_empty() && !candidates.iter().any(|candidate| candidate == name) {
        candidates.push(name.to_string());
    }
}

fn attribute_candidates(collection: &str, attribute: &str) -> Result<Option<Vec<String>>> {
    let mut candidates = Vec::new();
    let component_split = |name: &str, candidates: &mut Vec<String>| {
        if let Some((base, last)) = name.rsplit_once('.')
            && matches!(
                last,
                "vector" | "color" | "color_srgb" | "value" | "uv" | "co" | "data"
            )
        {
            push_candidate(candidates, base);
        }
    };
    if matches!(
        collection,
        "attributes" | "attribute" | "color_attributes" | "color_attribute"
    ) {
        push_candidate(&mut candidates, attribute);
        component_split(attribute, &mut candidates);
        return Ok(Some(candidates));
    }
    for prefix in [
        "attributes.",
        "attribute.",
        "color_attributes.",
        "color_attribute.",
    ] {
        if let Some(rest) = collection.strip_prefix(prefix) {
            if attribute.is_empty()
                || matches!(
                    attribute,
                    "vector" | "color" | "color_srgb" | "value" | "uv" | "co" | "data"
                )
            {
                push_candidate(&mut candidates, rest);
            } else {
                push_candidate(&mut candidates, &format!("{rest}.{attribute}"));
            }
            component_split(rest, &mut candidates);
            return Ok(Some(candidates));
        }
    }
    for prefix in [
        "attributes:",
        "attribute:",
        "color_attributes:",
        "color_attribute:",
    ] {
        if let Some(rest) = collection.strip_prefix(prefix) {
            push_candidate(&mut candidates, &format!("{rest}.{attribute}"));
            push_candidate(&mut candidates, rest);
            return Ok(Some(candidates));
        }
    }
    Ok(None)
}

fn group_request(collection: &str, attribute: &str) -> Result<Option<String>> {
    let rest = if let Some(r) = collection.strip_prefix("vertex_groups") {
        r
    } else if let Some(r) = collection.strip_prefix("vertex_group") {
        r
    } else {
        return Ok(None);
    };
    if !rest.is_empty()
        && !rest
            .chars()
            .next()
            .is_some_and(|c| matches!(c, '.' | ':' | '/' | '['))
    {
        return Ok(None);
    }
    let trimmed = rest
        .trim_start_matches(['.', ':', '/', '['])
        .trim_end_matches(']');
    let trimmed = trimmed
        .strip_suffix(".weights")
        .or_else(|| trimmed.strip_suffix(".weight"))
        .unwrap_or(trimmed);
    let mut group = if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    };
    let is_weights = |s: &str| matches!(s, "weights" | "weight" | "w" | "value");
    if let Some((base, last)) = attribute.rsplit_once('.') {
        if is_weights(last) {
            if group.is_some() && group.as_deref() != Some(base) {
                return Err(ShimError::value("conflicting vertex group names"));
            }
            if group.is_none() {
                group = Some(base.to_string());
            }
        } else if group.is_none() || !is_weights(attribute) {
            return Err(ShimError::value(format!(
                "unsupported vertex group property '{attribute}'"
            )));
        }
    } else if !is_weights(attribute) {
        return Err(ShimError::value(format!(
            "unsupported vertex group property '{attribute}'"
        )));
    }
    let Some(group) = group else {
        return Err(ShimError::value("missing vertex group name"));
    };
    if group.is_empty() || group.contains('\0') {
        return Err(ShimError::value("invalid vertex group name"));
    }
    Ok(Some(group))
}

#[derive(Clone, Copy, Debug)]
enum Placement {
    MeshNames,
    MeshDefbase,
    ObjectDefbase,
}

fn group_names(
    mesh: Value<'_>,
    object: Option<Value<'_>>,
) -> (Vec<String>, Placement, Option<u64>) {
    let names: Vec<String> = mesh
        .list("vertex_group_names")
        .map(|group| group.string("name").to_string())
        .collect();
    if !names.is_empty() {
        return (names, Placement::MeshNames, None);
    }
    if let Some(object) = object {
        let names: Vec<String> = object
            .list("defbase")
            .map(|group| group.string("name").to_string())
            .collect();
        if !names.is_empty() {
            return (names, Placement::ObjectDefbase, Some(object.old()));
        }
    }
    let names: Vec<String> = mesh
        .list("defbase")
        .map(|group| group.string("name").to_string())
        .collect();
    if !names.is_empty() {
        return (names, Placement::MeshDefbase, None);
    }
    let placement = if mesh.field("vertex_group_names").is_some() {
        Placement::MeshNames
    } else if object.is_some_and(|o| o.field("defbase").is_some()) {
        Placement::ObjectDefbase
    } else if mesh.field("defbase").is_some() {
        Placement::MeshDefbase
    } else {
        Placement::MeshNames
    };
    (
        Vec::new(),
        placement,
        if matches!(placement, Placement::ObjectDefbase) {
            object.map(Value::old)
        } else {
            None
        },
    )
}

fn read_group_weights(
    mesh: Value<'_>,
    object: Option<Value<'_>>,
    group: &str,
    vertices: usize,
    verts: usize,
) -> Result<Vec<f32>> {
    if vertices > verts {
        return Err(ShimError::range(format!(
            "vertex count {vertices} exceeds mesh vertex count {verts}"
        )));
    }
    let (names, _, _) = group_names(mesh, object);
    let index = names
        .iter()
        .position(|name| name == group)
        .ok_or_else(|| ShimError::missing(format!("vertex group {group:?}")))?;
    let mut out = vec![0.0_f32; vertices];
    if vertices == 0 {
        return Ok(out);
    }
    let extracted = extracted_mesh(mesh)?;
    if extracted.weights.is_empty() {
        return Ok(out);
    }
    if extracted.weights.len() != verts {
        return Err(ShimError::value("vertex weight count mismatch"));
    }
    for (i, slot) in out.iter_mut().enumerate() {
        if let Some(entries) = extracted.weights.get(i)
            && let Some(&(_, weight)) = entries.iter().find(|(nr, _)| *nr as usize == index)
        {
            *slot = weight;
        }
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug)]
struct LayerInfo {
    data_old: u64,
    layers_old: u64,
    index: usize,
}

fn find_layer(
    mesh: Value<'_>,
    domain_field: &str,
    layer_type: i64,
    name: Option<&str>,
) -> Result<Option<LayerInfo>> {
    let Some(custom) = mesh.field(domain_field) else {
        return Ok(None);
    };
    let raw_count = custom.int("totlayer");
    if raw_count <= 0 {
        return Ok(None);
    }
    let count =
        usize::try_from(raw_count).map_err(|_| ShimError::invalid("negative layer count"))?;
    let layers_old = custom.ptr("layers");
    if layers_old == 0 {
        return Ok(None);
    }
    let block = mesh
        .block(layers_old)
        .ok_or_else(|| ShimError::removed("missing custom data layers"))?;
    if block.sdna != 0 {
        for (index, layer) in custom.array("layers").take(count).enumerate() {
            if layer.int("type") != layer_type {
                continue;
            }
            if let Some(name) = name
                && layer.string("name") != name
            {
                continue;
            }
            let data_old = layer.ptr("data");
            if data_old != 0 {
                return Ok(Some(LayerInfo {
                    data_old,
                    layers_old,
                    index,
                }));
            }
        }
        return Ok(None);
    }
    let header = mesh.header();
    let dna = mesh.file().dna();
    let layer_sdna = dna
        .find("CustomDataLayer")
        .ok_or_else(|| ShimError::unsupported("missing SDNA type CustomDataLayer"))?;
    let layer_size = dna.structure(layer_sdna).map_or(0, |s| s.size);
    let type_off = field_offset(dna, "CustomDataLayer", "type")?;
    let name_off = field_offset(dna, "CustomDataLayer", "name")?;
    let name_size = dna.field(layer_sdna, "name").map_or(0, |field| field.size);
    let data_off = field_offset(dna, "CustomDataLayer", "data")?;
    let bytes = local_payload(mesh, layers_old)?;
    for index in 0..count {
        let base = index
            .checked_mul(layer_size)
            .ok_or_else(|| ShimError::range("layer offset overflow"))?;
        let layer = bytes
            .get(base..base + layer_size)
            .ok_or_else(|| ShimError::value("truncated custom data layers"))?;
        let ty = i64::from(draw_i32(header.endian, layer, type_off));
        if ty != layer_type {
            continue;
        }
        if let Some(name) = name {
            let raw = layer
                .get(name_off..name_off + name_size)
                .ok_or_else(|| ShimError::value("truncated custom data layer"))?;
            let len = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
            let actual = std::str::from_utf8(&raw[..len]).unwrap_or_default();
            if actual != name {
                continue;
            }
        }
        let data_old = draw_ptr(header.endian, header.pointer_size, layer, data_off)?;
        if data_old != 0 {
            return Ok(Some(LayerInfo {
                data_old,
                layers_old,
                index,
            }));
        }
    }
    Ok(None)
}

fn read_floats(
    mesh: Value<'_>,
    object: Option<Value<'_>>,
    collection: &str,
    attribute: &str,
    width: usize,
) -> Result<Vec<f32>> {
    let counts = mesh_counts(mesh)?;
    let attrs = collect_attrs(mesh, &counts)?;
    if let Some(uv) = uv_request(collection, attribute)? {
        if width != 2 {
            return Err(ShimError::value("UV buffers have width 2"));
        }
        return read_uvs(mesh, &attrs, counts.corners, uv.layer.as_deref());
    }
    if let Some(group) = group_request(collection, attribute)? {
        if width != 1 {
            return Err(ShimError::value("vertex group weights have width 1"));
        }
        return read_group_weights(mesh, object, &group, counts.verts, counts.verts);
    }
    let collection = match collection {
        "verts" => "vertices",
        "corners" => "loops",
        "faces" => "polygons",
        "face_vertices" => "loops",
        "face_sizes" => "polygons",
        other => other,
    };
    let attribute = match (collection, attribute) {
        ("loops", "face_vertices") => "vertex_index",
        ("polygons", "face_sizes") | ("polygons", "face_size") => "loop_total",
        (_, other) => other,
    };
    match collection {
        "vertices" | "vertex" | "vertex_normals" | "normals" => match attribute {
            "co" | "position" | "undeformed_co" => {
                if collection != "vertices" && collection != "vertex" {
                    return Err(ShimError::value("expected vertex property"));
                }
                if width != 3 {
                    return Err(ShimError::value("vertex coordinates have width 3"));
                }
                read_positions(mesh, &attrs, counts.verts)
            }
            "normal" | "vector" => {
                if width != 3 {
                    return Err(ShimError::value("normals have width 3"));
                }
                read_normals(mesh, &attrs, counts.verts)
            }
            other => Err(ShimError::value(format!(
                "unsupported vertex property '{other}'"
            ))),
        },
        "polygons" | "polygon" => match attribute {
            "normal" => {
                if width != 3 {
                    return Err(ShimError::value("polygon normals have width 3"));
                }
                read_polygon_normals(mesh, &attrs, &counts)
            }
            "center" => {
                if width != 3 {
                    return Err(ShimError::value("polygon centers have width 3"));
                }
                read_polygon_centers(mesh, &attrs, &counts)
            }
            "area" => {
                if width != 1 {
                    return Err(ShimError::value("polygon areas have width 1"));
                }
                read_polygon_areas(mesh, &attrs, &counts)
            }
            _ => Err(ShimError::value("integer collection; use foreach_get_ints")),
        },
        "edges" | "edge" => match attribute {
            "crease" => {
                if width != 1 {
                    return Err(ShimError::value("edge crease has width 1"));
                }
                read_edge_float_attr(mesh, &attrs, "crease_edge", counts.edges)
            }
            "bevel_weight" => {
                if width != 1 {
                    return Err(ShimError::value("edge bevel_weight has width 1"));
                }
                read_edge_float_attr(mesh, &attrs, "bevel_weight_edge", counts.edges)
            }
            _ => Err(ShimError::value("integer collection; use foreach_get_ints")),
        },
        "loop_triangles" | "loop_triangle" => match attribute {
            "normal" => {
                if width != 3 {
                    return Err(ShimError::value("loop triangle normals have width 3"));
                }
                let tris = compute_loop_triangles(mesh, &attrs, &counts)?;
                let mut out = Vec::with_capacity(tris.len() * 3);
                for tri in tris {
                    out.extend_from_slice(&tri.normal);
                }
                Ok(out)
            }
            "area" => {
                if width != 1 {
                    return Err(ShimError::value("loop triangle areas have width 1"));
                }
                let tris = compute_loop_triangles(mesh, &attrs, &counts)?;
                Ok(tris.into_iter().map(|t| t.area).collect())
            }
            _ => Err(ShimError::value("integer collection; use foreach_get_ints")),
        },
        "loops" | "loop" => Err(ShimError::value("integer collection; use foreach_get_ints")),
        _ => {
            if let Some(candidates) = attribute_candidates(collection, attribute)? {
                for candidate in candidates {
                    if let Some(attr) = attrs.iter().find(|a| a.name == candidate) {
                        let layout = attr_layout(attr.data_type).ok_or_else(|| {
                            ShimError::value(format!(
                                "unsupported attribute type {}",
                                attr.data_type
                            ))
                        })?;
                        if layout.width != width {
                            return Err(ShimError::value(format!(
                                "{}: expected width {}, got {width}",
                                attr.name, layout.width
                            )));
                        }
                        let mut values = read_attr_floats(mesh, attr, None, width)?;
                        let color_srgb = attribute == "color_srgb"
                            || attribute.ends_with(".color_srgb")
                            || collection == "color_srgb"
                            || collection.ends_with(".color_srgb");
                        if color_srgb && width == 4 {
                            for rgba in values.as_chunks_mut::<4>().0 {
                                rgba[0] = linear_to_srgb(rgba[0]);
                                rgba[1] = linear_to_srgb(rgba[1]);
                                rgba[2] = linear_to_srgb(rgba[2]);
                            }
                        }
                        return Ok(values);
                    }
                }
                return Err(ShimError::missing(format!("attribute {attribute:?}")));
            }
            Err(ShimError::unsupported(format!(
                "unsupported mesh collection '{collection}'"
            )))
        }
    }
}

fn read_ints(
    mesh: Value<'_>,
    object: Option<Value<'_>>,
    collection: &str,
    attribute: &str,
    width: usize,
) -> Result<Vec<i32>> {
    let counts = mesh_counts(mesh)?;
    let attrs = collect_attrs(mesh, &counts)?;
    if uv_request(collection, attribute)?.is_some() {
        return Err(ShimError::value("UV buffers are float arrays"));
    }
    if let Some(group) = group_request(collection, attribute)? {
        if width != 1 {
            return Err(ShimError::value("vertex group weights have width 1"));
        }
        let weights = read_group_weights(mesh, object, &group, counts.verts, counts.verts)?;
        return Ok(weights
            .into_iter()
            .map(|w| if w != 0.0 { 1 } else { 0 })
            .collect());
    }
    let collection = match collection {
        "verts" => "vertices",
        "corners" => "loops",
        "faces" => "polygons",
        "face_vertices" => "loops",
        "face_sizes" => "polygons",
        other => other,
    };
    let attribute = match (collection, attribute) {
        ("loops", "face_vertices") => "vertex_index",
        ("polygons", "face_sizes") | ("polygons", "face_size") => "loop_total",
        (_, other) => other,
    };
    match collection {
        "edges" | "edge" => match attribute {
            "vertices" => {
                if width != 2 {
                    return Err(ShimError::value("edge vertices have width 2"));
                }
                read_edge_verts(mesh, &attrs, counts.edges)
            }
            "index" => {
                if width != 1 {
                    return Err(ShimError::value("edge indices have width 1"));
                }
                Ok((0..counts.edges as i32).collect())
            }
            "use_seam" => {
                if width != 1 {
                    return Err(ShimError::value("edge seam flags have width 1"));
                }
                read_edge_bool_attr(mesh, &attrs, ".uv_seam", counts.edges)
            }
            "use_edge_sharp" | "sharp_edge" => {
                if width != 1 {
                    return Err(ShimError::value("edge sharp flags have width 1"));
                }
                read_edge_bool_attr(mesh, &attrs, "sharp_edge", counts.edges)
            }
            "select" => {
                if width != 1 {
                    return Err(ShimError::value("edge select flags have width 1"));
                }
                read_edge_bool_attr(mesh, &attrs, ".select_edge", counts.edges)
            }
            other => Err(ShimError::value(format!(
                "unsupported edge property '{other}'"
            ))),
        },
        "loop_triangles" | "loop_triangle" => {
            let tris = compute_loop_triangles(mesh, &attrs, &counts)?;
            match attribute {
                "vertices" => {
                    if width != 3 {
                        return Err(ShimError::value("loop triangle vertices have width 3"));
                    }
                    let mut out = Vec::with_capacity(tris.len() * 3);
                    for tri in tris {
                        out.extend_from_slice(&tri.vertices);
                    }
                    Ok(out)
                }
                "loops" => {
                    if width != 3 {
                        return Err(ShimError::value("loop triangle loops have width 3"));
                    }
                    let mut out = Vec::with_capacity(tris.len() * 3);
                    for tri in tris {
                        out.extend_from_slice(&tri.loops);
                    }
                    Ok(out)
                }
                "polygon_index" => {
                    if width != 1 {
                        return Err(ShimError::value("loop triangle polygon_index has width 1"));
                    }
                    Ok(tris.into_iter().map(|t| t.polygon_index).collect())
                }
                "material_index" => {
                    if width != 1 {
                        return Err(ShimError::value("loop triangle material_index has width 1"));
                    }
                    Ok(tris.into_iter().map(|t| t.material_index).collect())
                }
                "use_smooth" => {
                    if width != 1 {
                        return Err(ShimError::value("loop triangle use_smooth has width 1"));
                    }
                    Ok(tris.into_iter().map(|t| i32::from(t.use_smooth)).collect())
                }
                "index" => {
                    if width != 1 {
                        return Err(ShimError::value("loop triangle indices have width 1"));
                    }
                    Ok((0..tris.len() as i32).collect())
                }
                other => Err(ShimError::value(format!(
                    "unsupported loop_triangle property '{other}'"
                ))),
            }
        }
        "loops" | "loop" => match attribute {
            "vertex_index" | "vertex_vert" => {
                if width != 1 {
                    return Err(ShimError::value("corner vertex indices have width 1"));
                }
                read_corner_verts(mesh, &attrs, counts.corners)
            }
            "edge_index" => {
                if width != 1 {
                    return Err(ShimError::value("corner edge indices have width 1"));
                }
                read_corner_edges(mesh, &attrs, counts.corners)
            }
            "index" => {
                if width != 1 {
                    return Err(ShimError::value("loop indices have width 1"));
                }
                Ok((0..counts.corners as i32).collect())
            }
            other => Err(ShimError::value(format!(
                "unsupported loop property '{other}'"
            ))),
        },
        "polygons" | "polygon" => match attribute {
            "index" => {
                if width != 1 {
                    return Err(ShimError::value("polygon indices have width 1"));
                }
                Ok((0..counts.faces as i32).collect())
            }
            "loop_total" => {
                if width != 1 {
                    return Err(ShimError::value("face sizes have width 1"));
                }
                let offsets = read_face_offsets(mesh, counts.faces)?;
                if counts.faces == 0 {
                    return Ok(Vec::new());
                }
                let mut out = Vec::with_capacity(counts.faces);
                for pair in offsets.windows(2) {
                    out.push(pair[1] - pair[0]);
                }
                Ok(out)
            }
            "loop_start" => {
                if width != 1 {
                    return Err(ShimError::value("face offsets have width 1"));
                }
                let offsets = read_face_offsets(mesh, counts.faces)?;
                if counts.faces == 0 {
                    return Ok(Vec::new());
                }
                Ok(offsets.into_iter().take(counts.faces).collect())
            }
            "material_index" => {
                if width != 1 {
                    return Err(ShimError::value("material indices have width 1"));
                }
                read_material_indices(mesh, &attrs, counts.faces)
            }
            "sharp_face" => {
                if width != 1 {
                    return Err(ShimError::value("sharp face flags have width 1"));
                }
                read_sharp_faces(mesh, &attrs, counts.faces)
            }
            "use_smooth" => {
                if width != 1 {
                    return Err(ShimError::value("smooth face flags have width 1"));
                }
                let mut sharp = read_sharp_faces(mesh, &attrs, counts.faces)?;
                for flag in &mut sharp {
                    *flag = i32::from(*flag == 0);
                }
                Ok(sharp)
            }
            other => Err(ShimError::value(format!(
                "unsupported polygon property '{other}'"
            ))),
        },
        _ => {
            if let Some(candidates) = attribute_candidates(collection, attribute)? {
                for candidate in candidates {
                    if let Some(attr) = attrs.iter().find(|a| a.name == candidate) {
                        let layout = attr_layout(attr.data_type).ok_or_else(|| {
                            ShimError::value(format!(
                                "unsupported attribute type {}",
                                attr.data_type
                            ))
                        })?;
                        if layout.width != width {
                            return Err(ShimError::value(format!(
                                "{}: expected width {}, got {width}",
                                attr.name, layout.width
                            )));
                        }
                        return read_attr_ints(mesh, attr, None, width);
                    }
                }
                return Err(ShimError::missing(format!("attribute {attribute:?}")));
            }
            Err(ShimError::unsupported(format!(
                "unsupported mesh collection '{collection}'"
            )))
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Encoding {
    F32,
    I32,
    U8Bool,
    SrgbRgba8,
    LinearRgba8,
}

fn encoding_size(encoding: Encoding) -> usize {
    match encoding {
        Encoding::F32 | Encoding::I32 => 4,
        Encoding::U8Bool | Encoding::SrgbRgba8 | Encoding::LinearRgba8 => 1,
    }
}

#[derive(Clone, Copy)]
struct AttrTarget {
    index: usize,
    storage_type: i64,
    data_ptr: u64,
}

#[derive(Clone)]
enum Location {
    Existing {
        old: u64,
        offset: usize,
        stride: usize,
        attr: Option<AttrTarget>,
    },
    Create {
        name: String,
        domain: i64,
        data_type: i64,
        uv_active: bool,
    },
}

#[derive(Clone)]
struct TargetPlan {
    count: usize,
    width: usize,
    scalar: Scalar,
    encoding: Encoding,
    endian: Endian,
    single: bool,
    invert_bool: bool,
    location: Location,
}

struct Payload {
    bytes: Vec<u8>,
    item_bytes: usize,
    promote: bool,
}

fn existing_attr_plan(
    attr: &AttrInfo,
    expected_count: Option<usize>,
    endian: Endian,
    invert_bool: bool,
) -> Result<TargetPlan> {
    existing_attr_plan_color(attr, expected_count, endian, invert_bool, true)
}

fn existing_attr_plan_color(
    attr: &AttrInfo,
    expected_count: Option<usize>,
    endian: Endian,
    invert_bool: bool,
    byte_color_linear_to_srgb: bool,
) -> Result<TargetPlan> {
    let layout = attr_layout(attr.data_type).ok_or_else(|| {
        ShimError::value(format!("unsupported attribute type {}", attr.data_type))
    })?;
    if let Some(expected) = expected_count
        && attr.size != expected
    {
        return Err(ShimError::value(format!(
            "{}: attribute has {} items, expected {expected}",
            attr.name, attr.size
        )));
    }
    if attr.size > 0 && attr.values_old == 0 {
        return Err(ShimError::removed(format!(
            "attribute '{}' has no data",
            attr.name
        )));
    }
    let encoding = match attr.data_type {
        DT_FLOAT | DT_FLOAT2 | DT_FLOAT3 | DT_FLOAT_COLOR | DT_QUATERNION | 13 => Encoding::F32,
        DT_INT32 | DT_INT32_2D => Encoding::I32,
        DT_BOOL => Encoding::U8Bool,
        DT_BYTE_COLOR => {
            if byte_color_linear_to_srgb {
                Encoding::SrgbRgba8
            } else {
                Encoding::LinearRgba8
            }
        }
        _ => {
            return Err(ShimError::unsupported(format!(
                "attribute '{}' of type {} is not writable",
                attr.name, attr.data_type
            )));
        }
    };
    Ok(TargetPlan {
        count: attr.size,
        width: layout.width,
        scalar: layout.scalar,
        encoding,
        endian,
        single: attr.single,
        invert_bool,
        location: Location::Existing {
            old: attr.values_old,
            offset: 0,
            stride: layout.stride,
            attr: Some(AttrTarget {
                index: attr.index,
                storage_type: attr.storage_type,
                data_ptr: attr.data_ptr,
            }),
        },
    })
}

fn generic_attribute_plan(
    attrs: &[AttrInfo],
    collection: &str,
    attribute: &str,
    endian: Endian,
) -> Result<TargetPlan> {
    let candidates = attribute_candidates(collection, attribute)?
        .ok_or_else(|| ShimError::unsupported(format!("unsupported collection '{collection}'")))?;
    let srgb_values = !(attribute == "color_srgb"
        || attribute.ends_with(".color_srgb")
        || collection == "color_srgb"
        || collection.ends_with(".color_srgb"));
    for candidate in candidates {
        if let Some(attr) = attrs.iter().find(|a| a.name == candidate) {
            return existing_attr_plan_color(attr, None, endian, false, srgb_values);
        }
    }
    Err(ShimError::missing(format!("attribute {attribute:?}")))
}

fn resolve_write_target(mesh: Value<'_>, collection: &str, attribute: &str) -> Result<TargetPlan> {
    let counts = mesh_counts(mesh)?;
    let attrs = collect_attrs(mesh, &counts)?;
    let endian = mesh.header().endian;
    if let Some(uv) = uv_request(collection, attribute)? {
        let name = uv
            .layer
            .or_else(|| active_uv_name(mesh, &attrs))
            .unwrap_or_else(|| "UVMap".into());
        if let Some(attr) = find_attr(&attrs, &name, Some(DOMAIN_CORNER), Some(DT_FLOAT2)) {
            return existing_attr_plan(&attr, Some(counts.corners), endian, false);
        }
        if attr_name_exists(&attrs, &name) {
            return Err(ShimError::value(format!("attribute name conflict: {name}")));
        }
        return Ok(TargetPlan {
            count: counts.corners,
            width: 2,
            scalar: Scalar::Float,
            encoding: Encoding::F32,
            endian,
            single: false,
            invert_bool: false,
            location: Location::Create {
                name,
                domain: DOMAIN_CORNER,
                data_type: DT_FLOAT2,
                uv_active: true,
            },
        });
    }
    if group_request(collection, attribute)?.is_some() {
        return Err(ShimError::value(
            "vertex group weights must be assigned via vertex_group_assign",
        ));
    }
    let collection = match collection {
        "verts" => "vertices",
        "corners" => "loops",
        "faces" => "polygons",
        "face_vertices" => "loops",
        "face_sizes" => "polygons",
        other => other,
    };
    let attribute = match (collection, attribute) {
        ("loops", "face_vertices") => "vertex_index",
        ("polygons", "face_sizes") | ("polygons", "face_size") => "loop_total",
        (_, other) => other,
    };
    if let Some(candidates) = attribute_candidates(collection, attribute)? {
        return generic_attribute_plan(&attrs, collection, attribute, endian).map_err(|err| {
            if candidates.is_empty() {
                ShimError::missing("missing attribute name")
            } else {
                err
            }
        });
    }
    match collection {
        "vertices" | "vertex" | "vertex_normals" | "normals" => match attribute {
            "co" | "position" => {
                if let Some(attr) =
                    find_attr(&attrs, "position", Some(DOMAIN_POINT), Some(DT_FLOAT3))
                {
                    return existing_attr_plan(&attr, Some(counts.verts), endian, false);
                }
                if attr_name_exists(&attrs, "position") {
                    return Err(ShimError::value("attribute name conflict: position"));
                }
                Ok(TargetPlan {
                    count: counts.verts,
                    width: 3,
                    scalar: Scalar::Float,
                    encoding: Encoding::F32,
                    endian,
                    single: false,
                    invert_bool: false,
                    location: Location::Create {
                        name: "position".into(),
                        domain: DOMAIN_POINT,
                        data_type: DT_FLOAT3,
                        uv_active: false,
                    },
                })
            }
            "normal" | "vector" => {
                if let Some(attr) =
                    find_attr(&attrs, "custom_normal", Some(DOMAIN_POINT), Some(DT_FLOAT3))
                {
                    return existing_attr_plan(&attr, Some(counts.verts), endian, false);
                }
                if attr_name_exists(&attrs, "custom_normal") {
                    return Err(ShimError::value("attribute name conflict: custom_normal"));
                }
                Ok(TargetPlan {
                    count: counts.verts,
                    width: 3,
                    scalar: Scalar::Float,
                    encoding: Encoding::F32,
                    endian,
                    single: false,
                    invert_bool: false,
                    location: Location::Create {
                        name: "custom_normal".into(),
                        domain: DOMAIN_POINT,
                        data_type: DT_FLOAT3,
                        uv_active: false,
                    },
                })
            }
            other => Err(ShimError::value(format!(
                "unsupported vertex property '{other}'"
            ))),
        },
        "edges" | "edge" => match attribute {
            "vertices" => {
                if let Some(attr) =
                    find_attr(&attrs, ".edge_verts", Some(DOMAIN_EDGE), Some(DT_INT32_2D))
                {
                    return existing_attr_plan(&attr, Some(counts.edges), endian, false);
                }
                if attr_name_exists(&attrs, ".edge_verts") {
                    return Err(ShimError::value("attribute name conflict: .edge_verts"));
                }
                Ok(TargetPlan {
                    count: counts.edges,
                    width: 2,
                    scalar: Scalar::Int,
                    encoding: Encoding::I32,
                    endian,
                    single: false,
                    invert_bool: false,
                    location: Location::Create {
                        name: ".edge_verts".into(),
                        domain: DOMAIN_EDGE,
                        data_type: DT_INT32_2D,
                        uv_active: false,
                    },
                })
            }
            "use_seam" => {
                if let Some(attr) = find_attr(&attrs, ".uv_seam", Some(DOMAIN_EDGE), Some(DT_BOOL))
                {
                    return existing_attr_plan(&attr, Some(counts.edges), endian, false);
                }
                if attr_name_exists(&attrs, ".uv_seam") {
                    return Err(ShimError::value("attribute name conflict: .uv_seam"));
                }
                Ok(TargetPlan {
                    count: counts.edges,
                    width: 1,
                    scalar: Scalar::Int,
                    encoding: Encoding::U8Bool,
                    endian,
                    single: false,
                    invert_bool: false,
                    location: Location::Create {
                        name: ".uv_seam".into(),
                        domain: DOMAIN_EDGE,
                        data_type: DT_BOOL,
                        uv_active: false,
                    },
                })
            }
            "use_edge_sharp" | "sharp_edge" => {
                if let Some(attr) =
                    find_attr(&attrs, "sharp_edge", Some(DOMAIN_EDGE), Some(DT_BOOL))
                {
                    return existing_attr_plan(&attr, Some(counts.edges), endian, false);
                }
                if attr_name_exists(&attrs, "sharp_edge") {
                    return Err(ShimError::value("attribute name conflict: sharp_edge"));
                }
                Ok(TargetPlan {
                    count: counts.edges,
                    width: 1,
                    scalar: Scalar::Int,
                    encoding: Encoding::U8Bool,
                    endian,
                    single: false,
                    invert_bool: false,
                    location: Location::Create {
                        name: "sharp_edge".into(),
                        domain: DOMAIN_EDGE,
                        data_type: DT_BOOL,
                        uv_active: false,
                    },
                })
            }
            "crease" => {
                if let Some(attr) =
                    find_attr(&attrs, "crease_edge", Some(DOMAIN_EDGE), Some(DT_FLOAT))
                {
                    return existing_attr_plan(&attr, Some(counts.edges), endian, false);
                }
                if attr_name_exists(&attrs, "crease_edge") {
                    return Err(ShimError::value("attribute name conflict: crease_edge"));
                }
                Ok(TargetPlan {
                    count: counts.edges,
                    width: 1,
                    scalar: Scalar::Float,
                    encoding: Encoding::F32,
                    endian,
                    single: false,
                    invert_bool: false,
                    location: Location::Create {
                        name: "crease_edge".into(),
                        domain: DOMAIN_EDGE,
                        data_type: DT_FLOAT,
                        uv_active: false,
                    },
                })
            }
            "bevel_weight" => {
                if let Some(attr) = find_attr(
                    &attrs,
                    "bevel_weight_edge",
                    Some(DOMAIN_EDGE),
                    Some(DT_FLOAT),
                ) {
                    return existing_attr_plan(&attr, Some(counts.edges), endian, false);
                }
                if attr_name_exists(&attrs, "bevel_weight_edge") {
                    return Err(ShimError::value(
                        "attribute name conflict: bevel_weight_edge",
                    ));
                }
                Ok(TargetPlan {
                    count: counts.edges,
                    width: 1,
                    scalar: Scalar::Float,
                    encoding: Encoding::F32,
                    endian,
                    single: false,
                    invert_bool: false,
                    location: Location::Create {
                        name: "bevel_weight_edge".into(),
                        domain: DOMAIN_EDGE,
                        data_type: DT_FLOAT,
                        uv_active: false,
                    },
                })
            }
            other => Err(ShimError::value(format!(
                "unsupported edge property '{other}'"
            ))),
        },
        "loops" | "loop" => match attribute {
            "vertex_index" | "vertex_vert" => {
                if let Some(attr) =
                    find_attr(&attrs, ".corner_vert", Some(DOMAIN_CORNER), Some(DT_INT32))
                {
                    return existing_attr_plan(&attr, Some(counts.corners), endian, false);
                }
                if attr_name_exists(&attrs, ".corner_vert") {
                    return Err(ShimError::value("attribute name conflict: .corner_vert"));
                }
                Ok(TargetPlan {
                    count: counts.corners,
                    width: 1,
                    scalar: Scalar::Int,
                    encoding: Encoding::I32,
                    endian,
                    single: false,
                    invert_bool: false,
                    location: Location::Create {
                        name: ".corner_vert".into(),
                        domain: DOMAIN_CORNER,
                        data_type: DT_INT32,
                        uv_active: false,
                    },
                })
            }
            "normal" => {
                if let Some(attr) = find_attr(
                    &attrs,
                    "custom_normal",
                    Some(DOMAIN_CORNER),
                    Some(DT_FLOAT3),
                ) {
                    return existing_attr_plan(&attr, Some(counts.corners), endian, false);
                }
                if attr_name_exists(&attrs, "custom_normal") {
                    return Err(ShimError::value("attribute name conflict: custom_normal"));
                }
                Ok(TargetPlan {
                    count: counts.corners,
                    width: 3,
                    scalar: Scalar::Float,
                    encoding: Encoding::F32,
                    endian,
                    single: false,
                    invert_bool: false,
                    location: Location::Create {
                        name: "custom_normal".into(),
                        domain: DOMAIN_CORNER,
                        data_type: DT_FLOAT3,
                        uv_active: false,
                    },
                })
            }
            "edge_index" => {
                if let Some(attr) =
                    find_attr(&attrs, ".corner_edge", Some(DOMAIN_CORNER), Some(DT_INT32))
                {
                    return existing_attr_plan(&attr, Some(counts.corners), endian, false);
                }
                if attr_name_exists(&attrs, ".corner_edge") {
                    return Err(ShimError::value("attribute name conflict: .corner_edge"));
                }
                Ok(TargetPlan {
                    count: counts.corners,
                    width: 1,
                    scalar: Scalar::Int,
                    encoding: Encoding::I32,
                    endian,
                    single: false,
                    invert_bool: false,
                    location: Location::Create {
                        name: ".corner_edge".into(),
                        domain: DOMAIN_CORNER,
                        data_type: DT_INT32,
                        uv_active: false,
                    },
                })
            }
            other => Err(ShimError::value(format!(
                "unsupported loop property '{other}'"
            ))),
        },
        "polygons" | "polygon" => match attribute {
            "material_index" => {
                if let Some(attr) =
                    find_attr(&attrs, "material_index", Some(DOMAIN_FACE), Some(DT_INT32))
                {
                    return existing_attr_plan(&attr, Some(counts.faces), endian, false);
                }
                if attr_name_exists(&attrs, "material_index") {
                    return Err(ShimError::value("attribute name conflict: material_index"));
                }
                Ok(TargetPlan {
                    count: counts.faces,
                    width: 1,
                    scalar: Scalar::Int,
                    encoding: Encoding::I32,
                    endian,
                    single: false,
                    invert_bool: false,
                    location: Location::Create {
                        name: "material_index".into(),
                        domain: DOMAIN_FACE,
                        data_type: DT_INT32,
                        uv_active: false,
                    },
                })
            }
            "sharp_face" | "use_smooth" => {
                let invert = attribute == "use_smooth";
                if let Some(attr) =
                    find_attr(&attrs, "sharp_face", Some(DOMAIN_FACE), Some(DT_BOOL))
                {
                    return existing_attr_plan(&attr, Some(counts.faces), endian, invert);
                }
                if attr_name_exists(&attrs, "sharp_face") {
                    return Err(ShimError::value("attribute name conflict: sharp_face"));
                }
                Ok(TargetPlan {
                    count: counts.faces,
                    width: 1,
                    scalar: Scalar::Int,
                    encoding: Encoding::U8Bool,
                    endian,
                    single: false,
                    invert_bool: invert,
                    location: Location::Create {
                        name: "sharp_face".into(),
                        domain: DOMAIN_FACE,
                        data_type: DT_BOOL,
                        uv_active: false,
                    },
                })
            }
            "loop_total" | "loop_start" => Err(ShimError::read_only(format!(
                "polygon '{attribute}' is derived from face offsets and is read-only"
            ))),
            other => Err(ShimError::value(format!(
                "unsupported polygon property '{other}'"
            ))),
        },
        _ => Err(ShimError::unsupported(format!(
            "unsupported mesh collection '{collection}'"
        ))),
    }
}

fn encode_floats(plan: &TargetPlan, values: &[f32]) -> Result<Payload> {
    if plan.scalar != Scalar::Float
        || !matches!(
            plan.encoding,
            Encoding::F32 | Encoding::SrgbRgba8 | Encoding::LinearRgba8
        )
    {
        return Err(ShimError::value("expected a Float32Array target"));
    }
    let expected = plan
        .count
        .checked_mul(plan.width)
        .ok_or_else(|| ShimError::range("buffer too large"))?;
    if values.len() != expected {
        return Err(ShimError::value(format!(
            "expected {expected} floats, got {}",
            values.len()
        )));
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(ShimError::value("non-finite float in buffer"));
    }
    let item_bytes = plan.width * encoding_size(plan.encoding);
    if plan.count == 0 {
        return Ok(Payload {
            bytes: Vec::new(),
            item_bytes,
            promote: false,
        });
    }
    let encode_item = |chunk: &[f32]| -> Vec<u8> {
        let mut item = vec![0u8; item_bytes];
        match plan.encoding {
            Encoding::F32 => {
                for (c, &value) in chunk.iter().enumerate() {
                    put_f32(plan.endian, &mut item[c * 4..], value);
                }
            }
            Encoding::SrgbRgba8 => {
                item[0] = unit_to_byte(linear_to_srgb(chunk[0]));
                item[1] = unit_to_byte(linear_to_srgb(chunk[1]));
                item[2] = unit_to_byte(linear_to_srgb(chunk[2]));
                item[3] = unit_to_byte(chunk[3]);
            }
            Encoding::LinearRgba8 => {
                for (c, &value) in chunk.iter().enumerate() {
                    item[c] = unit_to_byte(value);
                }
            }
            Encoding::I32 | Encoding::U8Bool => unreachable!("float encodings only"),
        }
        item
    };
    let total_bytes = plan
        .count
        .checked_mul(item_bytes)
        .ok_or_else(|| ShimError::range("buffer too large"))?;
    if plan.single {
        let first = encode_item(&values[..plan.width]);
        let mut bytes = Vec::with_capacity(total_bytes);
        bytes.extend_from_slice(&first);
        let mut uniform = true;
        for chunk in values[plan.width..].chunks_exact(plan.width) {
            let item = encode_item(chunk);
            if item != first {
                uniform = false;
            }
            bytes.extend_from_slice(&item);
        }
        if uniform {
            return Ok(Payload {
                bytes: first,
                item_bytes,
                promote: false,
            });
        }
        return Ok(Payload {
            bytes,
            item_bytes,
            promote: true,
        });
    }
    let mut bytes = Vec::with_capacity(total_bytes);
    for chunk in values.chunks_exact(plan.width) {
        bytes.extend_from_slice(&encode_item(chunk));
    }
    Ok(Payload {
        bytes,
        item_bytes,
        promote: false,
    })
}

fn encode_ints(plan: &TargetPlan, values: &[i32]) -> Result<Payload> {
    if plan.scalar != Scalar::Int {
        return Err(ShimError::value("expected an integer target"));
    }
    let expected = plan
        .count
        .checked_mul(plan.width)
        .ok_or_else(|| ShimError::range("buffer too large"))?;
    if values.len() != expected {
        return Err(ShimError::value(format!(
            "expected {expected} integers, got {}",
            values.len()
        )));
    }
    let scalar_size = encoding_size(plan.encoding);
    let item_bytes = plan.width * scalar_size;
    if plan.count == 0 {
        return Ok(Payload {
            bytes: Vec::new(),
            item_bytes,
            promote: false,
        });
    }
    let encode_item = |chunk: &[i32]| -> Result<Vec<u8>> {
        let mut item = vec![0u8; item_bytes];
        for (c, &value) in chunk.iter().enumerate() {
            let dst = &mut item[c * scalar_size..(c + 1) * scalar_size];
            match plan.encoding {
                Encoding::I32 => put_i32(plan.endian, dst, value),
                Encoding::U8Bool => {
                    let flag = (value != 0) ^ plan.invert_bool;
                    dst[0] = u8::from(flag);
                }
                Encoding::F32 | Encoding::SrgbRgba8 | Encoding::LinearRgba8 => {
                    return Err(ShimError::value("expected a Float32Array target"));
                }
            }
        }
        Ok(item)
    };
    if plan.single {
        let first = encode_item(&values[..plan.width])?;
        let mut bytes = Vec::with_capacity(values.len() * scalar_size);
        bytes.extend_from_slice(&first);
        let mut uniform = true;
        for chunk in values[plan.width..].chunks_exact(plan.width) {
            let item = encode_item(chunk)?;
            if item != first {
                uniform = false;
            }
            bytes.extend_from_slice(&item);
        }
        if uniform {
            return Ok(Payload {
                bytes: first,
                item_bytes,
                promote: false,
            });
        }
        return Ok(Payload {
            bytes,
            item_bytes,
            promote: true,
        });
    }
    let mut bytes = Vec::with_capacity(values.len() * scalar_size);
    for chunk in values.chunks_exact(plan.width) {
        bytes.extend_from_slice(&encode_item(chunk)?);
    }
    Ok(Payload {
        bytes,
        item_bytes,
        promote: false,
    })
}
fn create_attribute(
    e: &mut Edit,
    mesh_old: u64,
    plan: &TargetPlan,
    payload: &Payload,
) -> Result<()> {
    let Location::Create {
        name,
        domain,
        data_type,
        uv_active,
    } = &plan.location
    else {
        return Err(ShimError::invalid(
            "create_attribute requires a create plan",
        ));
    };
    let mesh_key = Key::id(mesh_old);
    let (attrs_old, attrs_num) = {
        let mesh = e.value(mesh_key)?;
        let attrs_old = mesh.ptr("attribute_storage.dna_attributes");
        let count = mesh.int("attribute_storage.dna_attributes_num");
        if count < 0 {
            return Err(ShimError::invalid("negative attribute count"));
        }
        (attrs_old, count as usize)
    };
    let file = e.file;
    let header = file.header();
    let dna = file.dna();
    let attr_index = dna
        .find("Attribute")
        .ok_or_else(|| ShimError::unsupported("missing SDNA type Attribute"))?;
    let attr_size = dna.structure(attr_index).map_or(0, |s| s.size);
    if attr_size == 0 {
        return Err(ShimError::unsupported("invalid SDNA type Attribute"));
    }
    let name_off = field_offset(dna, "Attribute", "name")?;
    let data_type_off = field_offset(dna, "Attribute", "data_type")?;
    let domain_off = field_offset(dna, "Attribute", "domain")?;
    let storage_off = field_offset(dna, "Attribute", "storage_type")?;
    let data_off = field_offset(dna, "Attribute", "data")?;
    let arr_index = dna
        .find("AttributeArray")
        .ok_or_else(|| ShimError::unsupported("missing SDNA type AttributeArray"))?;
    let arr_size = dna.structure(arr_index).map_or(0, |s| s.size);
    if arr_size == 0 {
        return Err(ShimError::unsupported("invalid SDNA type AttributeArray"));
    }
    let arr_data_off = field_offset(dna, "AttributeArray", "data")?;
    let arr_size_off = field_offset(dna, "AttributeArray", "size")?;
    let arr_single_off = field_offset(dna, "AttributeArray", "is_single")?;
    let old_bytes = if attrs_old != 0 && attrs_num > 0 {
        let key = Key::data(mesh_old, attrs_old);
        let bytes = e.bytes(key)?.to_vec();
        let need = attrs_num
            .checked_mul(attr_size)
            .ok_or_else(|| ShimError::range("attribute table too large"))?;
        if bytes.len() < need {
            return Err(ShimError::value("truncated attribute table"));
        }
        bytes
    } else {
        Vec::new()
    };
    let data_key = e.raw(mesh_old, &payload.bytes)?;
    let arr_key = e.add(mesh_old, "AttributeArray", 1)?;
    {
        let bytes = e.bytes_mut(arr_key)?;
        if bytes.len() < arr_size {
            return Err(ShimError::value("truncated AttributeArray"));
        }
        put_ptr(
            header.endian,
            header.pointer_size,
            &mut bytes[arr_data_off..],
            data_key.old,
        )?;
        put_i64(
            header.endian,
            &mut bytes[arr_size_off..],
            i64::try_from(plan.count).map_err(|_| ShimError::range("attribute too large"))?,
        );
        bytes[arr_single_off] = 0;
    }
    let mut name_bytes = Vec::with_capacity(name.len() + 1);
    name_bytes.extend_from_slice(name.as_bytes());
    name_bytes.push(0);
    let name_key = e.raw(mesh_old, &name_bytes)?;
    let new_key = e.add(mesh_old, "Attribute", attrs_num + 1)?;
    {
        let bytes = e.bytes_mut(new_key)?;
        let base = attrs_num
            .checked_mul(attr_size)
            .ok_or_else(|| ShimError::range("attribute table too large"))?;
        if bytes.len() < base + attr_size {
            return Err(ShimError::value("truncated Attribute table"));
        }
        if attrs_num > 0 {
            bytes[..base].copy_from_slice(&old_bytes[..base]);
        }
        bytes[base..base + attr_size].fill(0);
        put_ptr(
            header.endian,
            header.pointer_size,
            &mut bytes[base + name_off..],
            name_key.old,
        )?;
        put_i16(
            header.endian,
            &mut bytes[base + data_type_off..],
            i16::try_from(*data_type)
                .map_err(|_| ShimError::range("attribute data type out of range"))?,
        );
        bytes[base + domain_off] = *domain as i8 as u8;
        bytes[base + storage_off] = 0;
        put_ptr(
            header.endian,
            header.pointer_size,
            &mut bytes[base + data_off..],
            arr_key.old,
        )?;
    }
    e.ptr(mesh_key, "attribute_storage.dna_attributes", new_key.old)?;
    e.int(
        mesh_key,
        "attribute_storage.dna_attributes_num",
        i64::try_from(attrs_num + 1).map_err(|_| ShimError::range("too many attributes"))?,
    )?;
    if attrs_old != 0 {
        let old_key = Key::data(mesh_old, attrs_old);
        if e.bytes(old_key).is_ok() {
            let _ = e.delete(old_key);
        }
    }
    if *uv_active {
        let (active, default) = {
            let mesh = e.value(mesh_key)?;
            (
                mesh.ptr("active_uv_map_attribute"),
                mesh.ptr("default_uv_map_attribute"),
            )
        };
        if active == 0 {
            let key = e.raw(mesh_old, &name_bytes)?;
            let _ = e.ptr(mesh_key, "active_uv_map_attribute", key.old);
        }
        if default == 0 {
            let key = e.raw(mesh_old, &name_bytes)?;
            let _ = e.ptr(mesh_key, "default_uv_map_attribute", key.old);
        }
    }
    Ok(())
}

fn clear_array_sharing(e: &mut Edit, mesh_old: u64, arr_old: u64) -> Result<()> {
    let file = e.file;
    let dna = file.dna();
    let Some(arr_index) = dna.find("AttributeArray") else {
        return Ok(());
    };
    let Some(field) = dna.field(arr_index, "sharing_info") else {
        return Ok(());
    };
    let width = file.header().pointer_size;
    let key = Key::data(mesh_old, arr_old);
    if let Ok(bytes) = e.bytes_mut(key)
        && bytes.len() >= field.offset + width
    {
        bytes[field.offset..field.offset + width].fill(0);
    }
    Ok(())
}

fn promote_single_attribute(
    e: &mut Edit,
    mesh_old: u64,
    plan: &TargetPlan,
    payload: &Payload,
    old_values: u64,
    attr: AttrTarget,
) -> Result<()> {
    let file = e.file;
    let header = file.header();
    let dna = file.dna();
    let arr_index = dna
        .find("AttributeArray")
        .ok_or_else(|| ShimError::unsupported("missing SDNA type AttributeArray"))?;
    let arr_size = dna.structure(arr_index).map_or(0, |s| s.size);
    if arr_size == 0 {
        return Err(ShimError::unsupported("invalid SDNA type AttributeArray"));
    }
    let arr_data_off = field_offset(dna, "AttributeArray", "data")?;
    let arr_size_off = field_offset(dna, "AttributeArray", "size")?;
    let arr_single_off = field_offset(dna, "AttributeArray", "is_single")?;
    let attr_index = dna
        .find("Attribute")
        .ok_or_else(|| ShimError::unsupported("missing SDNA type Attribute"))?;
    let attr_size = dna.structure(attr_index).map_or(0, |s| s.size);
    if attr_size == 0 {
        return Err(ShimError::unsupported("invalid SDNA type Attribute"));
    }
    let attr_storage_off = field_offset(dna, "Attribute", "storage_type")?;
    let attr_data_off = field_offset(dna, "Attribute", "data")?;
    let data_key = e.raw(mesh_old, &payload.bytes)?;
    let arr_key = e.add(mesh_old, "AttributeArray", 1)?;
    {
        let bytes = e.bytes_mut(arr_key)?;
        if bytes.len() < arr_size {
            return Err(ShimError::value("truncated AttributeArray"));
        }
        put_ptr(
            header.endian,
            header.pointer_size,
            &mut bytes[arr_data_off..],
            data_key.old,
        )?;
        put_i64(
            header.endian,
            &mut bytes[arr_size_off..],
            i64::try_from(plan.count).map_err(|_| ShimError::range("attribute too large"))?,
        );
        bytes[arr_single_off] = 0;
    }
    let attrs_old = e
        .value(Key::id(mesh_old))?
        .ptr("attribute_storage.dna_attributes");
    if attrs_old == 0 {
        return Err(ShimError::removed("missing attribute storage"));
    }
    let base = attr
        .index
        .checked_mul(attr_size)
        .ok_or_else(|| ShimError::range("attribute table too large"))?;
    {
        let bytes = e.bytes_mut(Key::data(mesh_old, attrs_old))?;
        if bytes.len() < base + attr_size {
            return Err(ShimError::value("truncated Attribute table"));
        }
        bytes[base + attr_storage_off] = 0;
        put_ptr(
            header.endian,
            header.pointer_size,
            &mut bytes[base + attr_data_off..],
            arr_key.old,
        )?;
    }
    let mut superseded = vec![old_values, attr.data_ptr];
    superseded.sort_unstable();
    superseded.dedup();
    for old in superseded {
        if old == 0 || old == data_key.old || old == arr_key.old {
            continue;
        }
        let key = Key::data(mesh_old, old);
        if e.bytes(key).is_ok() {
            let _ = e.delete(key);
        }
    }
    Ok(())
}

fn apply_plan(
    engine: &mut NativeEngine,
    mesh_old: u64,
    plan: TargetPlan,
    payload: Payload,
) -> Result<()> {
    if plan.count == 0 {
        return Ok(());
    }
    engine.edit(|e| match &plan.location {
        Location::Existing {
            old,
            offset,
            stride,
            attr,
        } => {
            let old = *old;
            let offset = *offset;
            let stride = *stride;
            if plan.single && payload.promote {
                let Some(attr) = *attr else {
                    return Err(ShimError::invalid("missing attribute record"));
                };
                return promote_single_attribute(e, mesh_old, &plan, &payload, old, attr);
            }
            {
                let key = Key::data(mesh_old, old);
                let bytes = e.bytes_mut(key)?;
                let items = if plan.single { 1 } else { plan.count };
                let last = items
                    .checked_sub(1)
                    .and_then(|n| n.checked_mul(stride))
                    .and_then(|n| n.checked_add(payload.item_bytes))
                    .ok_or_else(|| ShimError::range("buffer offset overflow"))?;
                let end = offset
                    .checked_add(last)
                    .ok_or_else(|| ShimError::range("buffer offset overflow"))?;
                if bytes.len() < end {
                    return Err(ShimError::value("mesh buffer extends past data block"));
                }
                for i in 0..items {
                    let start = offset + i * stride;
                    let src = i * payload.item_bytes;
                    bytes[start..start + payload.item_bytes]
                        .copy_from_slice(&payload.bytes[src..src + payload.item_bytes]);
                }
            }
            if let Some(attr) = *attr
                && attr.storage_type == 0
            {
                clear_array_sharing(e, mesh_old, attr.data_ptr)?;
            }
            Ok(())
        }
        Location::Create { .. } => create_attribute(e, mesh_old, &plan, &payload),
    })
}

fn dvert_cleanup_and_layer(mesh: Value<'_>, verts: usize) -> Result<(Vec<u64>, Option<LayerInfo>)> {
    let layer = find_layer(mesh, "vdata", CD_MDEFORMVERT, None)?;
    let mut sources = Vec::new();
    if let Some(layer) = layer {
        sources.push(layer.data_old);
    }
    let legacy = mesh.ptr("dvert");
    if legacy != 0 {
        sources.push(legacy);
    }
    sources.sort_unstable();
    sources.dedup();
    let header = mesh.header();
    let dna = mesh.file().dna();
    let dv_index = dna.find("MDeformVert");
    let (dv_size, dw_off, tw_off) = match dv_index {
        Some(index) => (
            dna.structure(index).map_or(0, |s| s.size),
            field_offset(dna, "MDeformVert", "dw")?,
            field_offset(dna, "MDeformVert", "totweight")?,
        ),
        None => (0, 0, 0),
    };
    let mut cleanup = Vec::new();
    for &source in &sources {
        cleanup.push(source);
        if dv_size == 0 || verts == 0 {
            continue;
        }
        let Ok(bytes) = local_payload(mesh, source) else {
            continue;
        };
        let need = verts
            .checked_mul(dv_size)
            .ok_or_else(|| ShimError::range("vertex weight array too large"))?;
        if bytes.len() < need {
            continue;
        }
        for vertex in 0..verts {
            let base = vertex * dv_size;
            let dw = draw_ptr(header.endian, header.pointer_size, bytes, base + dw_off)?;
            let tot = draw_i32(header.endian, bytes, base + tw_off);
            if dw != 0 && tot > 0 {
                cleanup.push(dw);
            }
        }
    }
    cleanup.sort_unstable();
    cleanup.dedup();
    Ok((cleanup, layer))
}

fn add_group(e: &mut Edit, owner: u64, list: &str, name: &str) -> Result<()> {
    let parent = Key::id(owner);
    let group = e.add(owner, "bDeformGroup", 1)?;
    e.string(group, "name", name)?;
    e.push(parent, list, group)
}

fn rebuild_weights(
    e: &mut Edit,
    mesh_old: u64,
    weights: &[Vec<(u32, f32)>],
    cleanup: &[u64],
    layer: Option<LayerInfo>,
) -> Result<()> {
    let mesh_key = Key::id(mesh_old);
    let file = e.file;
    let header = file.header();
    let dna = file.dna();
    let dv_index = dna
        .find("MDeformVert")
        .ok_or_else(|| ShimError::unsupported("missing SDNA type MDeformVert"))?;
    let dv_size = dna.structure(dv_index).map_or(0, |s| s.size);
    let dw_index = dna
        .find("MDeformWeight")
        .ok_or_else(|| ShimError::unsupported("missing SDNA type MDeformWeight"))?;
    let dw_size = dna.structure(dw_index).map_or(0, |s| s.size);
    if dv_size == 0 || dw_size == 0 {
        return Err(ShimError::unsupported("invalid deform vertex SDNA"));
    }
    let dw_off = field_offset(dna, "MDeformVert", "dw")?;
    let tw_off = field_offset(dna, "MDeformVert", "totweight")?;
    let flag_off = dna.field(dv_index, "flag").map(|field| field.offset);
    let nr_off = field_offset(dna, "MDeformWeight", "def_nr")?;
    let weight_off = field_offset(dna, "MDeformWeight", "weight")?;
    let nverts = weights.len();
    let mut weight_keys: Vec<Option<Key>> = Vec::with_capacity(nverts);
    for entries in weights {
        if entries.is_empty() {
            weight_keys.push(None);
            continue;
        }
        let key = e.add(mesh_old, "MDeformWeight", entries.len())?;
        {
            let bytes = e.bytes_mut(key)?;
            let need = entries
                .len()
                .checked_mul(dw_size)
                .ok_or_else(|| ShimError::range("vertex weight array too large"))?;
            if bytes.len() < need {
                return Err(ShimError::value("truncated MDeformWeight"));
            }
            for (i, &(group, weight)) in entries.iter().enumerate() {
                let base = i * dw_size;
                let group = i32::try_from(group)
                    .map_err(|_| ShimError::range("vertex group index out of range"))?;
                put_i32(header.endian, &mut bytes[base + nr_off..], group);
                put_f32(header.endian, &mut bytes[base + weight_off..], weight);
            }
        }
        weight_keys.push(Some(key));
    }
    let dv_key = if nverts == 0 {
        None
    } else {
        let key = e.add(mesh_old, "MDeformVert", nverts)?;
        {
            let bytes = e.bytes_mut(key)?;
            let need = nverts
                .checked_mul(dv_size)
                .ok_or_else(|| ShimError::range("vertex weight array too large"))?;
            if bytes.len() < need {
                return Err(ShimError::value("truncated MDeformVert"));
            }
            for (i, entry) in weight_keys.iter().enumerate() {
                let base = i * dv_size;
                if let Some(wkey) = entry {
                    put_ptr(
                        header.endian,
                        header.pointer_size,
                        &mut bytes[base + dw_off..],
                        wkey.old,
                    )?;
                    put_i32(
                        header.endian,
                        &mut bytes[base + tw_off..],
                        i32::try_from(weights[i].len())
                            .map_err(|_| ShimError::range("too many weights"))?,
                    );
                }
                if let Some(flag_off) = flag_off {
                    put_i32(header.endian, &mut bytes[base + flag_off..], 0);
                }
            }
        }
        Some(key)
    };
    let dvert_old = dv_key.map_or(0, |key| key.old);
    let modern_mesh = dna.find("Mesh").is_some_and(|mesh_sdna| {
        dna.field(mesh_sdna, "attribute_storage").is_some()
            && dna.field(mesh_sdna, "vdata").is_some()
    });
    if modern_mesh {
        if let Some(mesh_sdna) = dna.find("Mesh")
            && dna.field(mesh_sdna, "dvert").is_some()
        {
            e.ptr(mesh_key, "dvert", 0)?;
        }
        let layer_index = dna
            .find("CustomDataLayer")
            .ok_or_else(|| ShimError::unsupported("missing SDNA type CustomDataLayer"))?;
        let layer_size = dna.structure(layer_index).map_or(0, |s| s.size);
        let type_off = field_offset(dna, "CustomDataLayer", "type")?;
        let data_off = field_offset(dna, "CustomDataLayer", "data")?;
        let sharing_off = dna
            .field(layer_index, "sharing_info")
            .map(|field| field.offset);
        if let Some(layer) = layer {
            let key = Key::data(mesh_old, layer.layers_old);
            if dvert_old == 0 {
                let count = usize::try_from(e.value(mesh_key)?.int("vdata.totlayer").max(0))
                    .map_err(|_| ShimError::invalid("negative layer count"))?;
                if count <= 1 {
                    let _ = e.ptr(mesh_key, "vdata.layers", 0);
                    let _ = e.int(mesh_key, "vdata.totlayer", 0);
                    let _ = e.int(mesh_key, "vdata.maxlayer", 0);
                    if e.bytes(key).is_ok() {
                        let _ = e.delete(key);
                    }
                } else {
                    let base = layer
                        .index
                        .checked_mul(layer_size)
                        .ok_or_else(|| ShimError::range("layer offset overflow"))?;
                    let need = count
                        .checked_mul(layer_size)
                        .ok_or_else(|| ShimError::range("layer table too large"))?;
                    {
                        let bytes = e.bytes_mut(key)?;
                        if bytes.len() < need || base + layer_size > need {
                            return Err(ShimError::value("truncated CustomDataLayer array"));
                        }
                        bytes.copy_within(base + layer_size..need, base);
                        let last = need - layer_size;
                        bytes[last..need].fill(0);
                    }
                    e.int(
                        mesh_key,
                        "vdata.totlayer",
                        i64::try_from(count - 1)
                            .map_err(|_| ShimError::range("too many layers"))?,
                    )?;
                }
            } else {
                let base = layer
                    .index
                    .checked_mul(layer_size)
                    .ok_or_else(|| ShimError::range("layer offset overflow"))?;
                {
                    let bytes = e.bytes_mut(key)?;
                    let offset = base
                        .checked_add(data_off)
                        .ok_or_else(|| ShimError::range("layer offset overflow"))?;
                    if bytes.len() < offset + header.pointer_size {
                        return Err(ShimError::value("truncated CustomDataLayer array"));
                    }
                    put_ptr(
                        header.endian,
                        header.pointer_size,
                        &mut bytes[offset..],
                        dvert_old,
                    )?;
                    if let Some(sharing_off) = sharing_off {
                        let sharing = base
                            .checked_add(sharing_off)
                            .ok_or_else(|| ShimError::range("layer offset overflow"))?;
                        if bytes.len() >= sharing + header.pointer_size {
                            bytes[sharing..sharing + header.pointer_size].fill(0);
                        }
                    }
                }
            }
        } else if dvert_old != 0 {
            let (layers_old, old_count, old_max) = {
                let mesh = e.value(mesh_key)?;
                (
                    mesh.ptr("vdata.layers"),
                    mesh.int("vdata.totlayer").max(0),
                    mesh.int("vdata.maxlayer"),
                )
            };
            let old_count = usize::try_from(old_count)
                .map_err(|_| ShimError::invalid("negative layer count"))?;
            let new_count = old_count
                .checked_add(1)
                .ok_or_else(|| ShimError::range("too many layers"))?;
            let new_key = e.add(mesh_old, "CustomDataLayer", new_count)?;
            let old_bytes = if layers_old != 0 && old_count > 0 {
                let bytes = e.bytes(Key::data(mesh_old, layers_old))?.to_vec();
                let need = old_count
                    .checked_mul(layer_size)
                    .ok_or_else(|| ShimError::range("layer table too large"))?;
                if bytes.len() < need {
                    return Err(ShimError::value("truncated CustomDataLayer array"));
                }
                bytes
            } else {
                Vec::new()
            };
            {
                let bytes = e.bytes_mut(new_key)?;
                let need = new_count
                    .checked_mul(layer_size)
                    .ok_or_else(|| ShimError::range("layer table too large"))?;
                if bytes.len() < need {
                    return Err(ShimError::value("truncated CustomDataLayer array"));
                }
                bytes.fill(0);
                let copy = old_bytes
                    .len()
                    .min(old_count.saturating_mul(layer_size))
                    .min(need);
                if copy != 0 {
                    bytes[..copy].copy_from_slice(&old_bytes[..copy]);
                }
                let base = old_count * layer_size;
                put_i32(
                    header.endian,
                    &mut bytes[base + type_off..],
                    i32::try_from(CD_MDEFORMVERT)
                        .map_err(|_| ShimError::range("layer type out of range"))?,
                );
                if let Ok(name_off) = field_offset(dna, "CustomDataLayer", "name") {
                    let name = b"MDeformVert\0";
                    let max_len = dna.field(layer_index, "name").map_or(0, |field| field.size);
                    let len = name.len().min(max_len);
                    if len > 0 && base + name_off + len <= bytes.len() {
                        bytes[base + name_off..base + name_off + len].copy_from_slice(&name[..len]);
                    }
                }
                put_ptr(
                    header.endian,
                    header.pointer_size,
                    &mut bytes[base + data_off..],
                    dvert_old,
                )?;
                if let Some(sharing_off) = sharing_off {
                    let sharing = base + sharing_off;
                    if bytes.len() >= sharing + header.pointer_size {
                        bytes[sharing..sharing + header.pointer_size].fill(0);
                    }
                }
            }
            e.ptr(mesh_key, "vdata.layers", new_key.old)?;
            e.int(
                mesh_key,
                "vdata.totlayer",
                i64::try_from(new_count).map_err(|_| ShimError::range("too many layers"))?,
            )?;
            e.int(
                mesh_key,
                "vdata.maxlayer",
                old_max.max(
                    i64::try_from(new_count).map_err(|_| ShimError::range("too many layers"))?,
                ),
            )?;
            if layers_old != 0 && layers_old != new_key.old {
                let old_key = Key::data(mesh_old, layers_old);
                if e.bytes(old_key).is_ok() {
                    let _ = e.delete(old_key);
                }
            }
        }
    } else {
        if let Some(mesh_sdna) = dna.find("Mesh")
            && dna.field(mesh_sdna, "dvert").is_some()
        {
            e.ptr(mesh_key, "dvert", dvert_old)?;
        }
        if let Some(layer) = layer {
            let layer_index = dna
                .find("CustomDataLayer")
                .ok_or_else(|| ShimError::unsupported("missing SDNA type CustomDataLayer"))?;
            let layer_size = dna.structure(layer_index).map_or(0, |s| s.size);
            let data_off = field_offset(dna, "CustomDataLayer", "data")?;
            let key = Key::data(mesh_old, layer.layers_old);
            let bytes = e.bytes_mut(key)?;
            let offset = layer
                .index
                .checked_mul(layer_size)
                .and_then(|n| n.checked_add(data_off))
                .ok_or_else(|| ShimError::range("layer offset overflow"))?;
            if bytes.len() < offset + header.pointer_size {
                return Err(ShimError::value("truncated CustomDataLayer array"));
            }
            put_ptr(
                header.endian,
                header.pointer_size,
                &mut bytes[offset..],
                dvert_old,
            )?;
        }
    }
    for &old in cleanup {
        if old == 0 || old == dvert_old {
            continue;
        }
        let key = Key::data(mesh_old, old);
        if e.bytes(key).is_ok() {
            let _ = e.delete(key);
        }
    }
    Ok(())
}

/// The mesh element an attribute holds one value for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshAttributeDomain {
    Point,
    Edge,
    Face,
    Corner,
}

impl MeshAttributeDomain {
    /// From Blender's name: `POINT`, `EDGE`, `FACE` or `CORNER`.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "POINT" => Self::Point,
            "EDGE" => Self::Edge,
            "FACE" => Self::Face,
            "CORNER" => Self::Corner,
            _ => return None,
        })
    }

    fn code(self) -> i64 {
        match self {
            Self::Point => DOMAIN_POINT,
            Self::Edge => DOMAIN_EDGE,
            Self::Face => DOMAIN_FACE,
            Self::Corner => DOMAIN_CORNER,
        }
    }

    fn count(self, counts: &MeshCounts) -> usize {
        match self {
            Self::Point => counts.verts,
            Self::Edge => counts.edges,
            Self::Face => counts.faces,
            Self::Corner => counts.corners,
        }
    }
}

/// The value type of a mesh attribute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshAttributeType {
    Bool,
    Int,
    Float,
    Float2,
    FloatVector,
    FloatColor,
    ByteColor,
    Quaternion,
}

impl MeshAttributeType {
    /// From Blender's name: `BOOLEAN`, `INT`, `FLOAT`, `FLOAT2`, `FLOAT_VECTOR`,
    /// `FLOAT_COLOR`, `BYTE_COLOR` or `QUATERNION`.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "BOOLEAN" => Self::Bool,
            "INT" => Self::Int,
            "FLOAT" => Self::Float,
            "FLOAT2" => Self::Float2,
            "FLOAT_VECTOR" => Self::FloatVector,
            "FLOAT_COLOR" => Self::FloatColor,
            "BYTE_COLOR" => Self::ByteColor,
            "QUATERNION" => Self::Quaternion,
            _ => return None,
        })
    }

    /// Values per element in a buffer of this type.
    pub fn width(self) -> usize {
        match self {
            Self::Bool | Self::Int | Self::Float => 1,
            Self::Float2 => 2,
            Self::FloatVector => 3,
            Self::FloatColor | Self::ByteColor | Self::Quaternion => 4,
        }
    }

    fn code(self) -> i64 {
        match self {
            Self::Bool => DT_BOOL,
            Self::Int => DT_INT32,
            Self::Float => DT_FLOAT,
            Self::Float2 => DT_FLOAT2,
            Self::FloatVector => DT_FLOAT3,
            Self::FloatColor => DT_FLOAT_COLOR,
            Self::ByteColor => DT_BYTE_COLOR,
            Self::Quaternion => DT_QUATERNION,
        }
    }
}

/// The values of one attribute, `width` per element in element order.
#[derive(Clone, Copy, Debug)]
pub enum MeshAttributeValues<'a> {
    /// For the float types, and for a byte colour given as linear RGBA.
    Floats(&'a [f32]),
    /// For `Int` and `Bool` (nonzero is true).
    Ints(&'a [i32]),
    /// For `ByteColor`: sRGB RGBA bytes, stored as they are.
    Bytes(&'a [u8]),
}

fn unit_to_byte(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

fn linear_to_srgb(value: f32) -> f32 {
    if value <= 0.003_130_8 {
        value * 12.92
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}

const PARALLEL_FLOATS: usize = 65_536;
const PARALLEL_CHUNK: usize = 4096;

fn all_floats(values: &[f32], check: impl Fn(f32) -> bool + Sync) -> bool {
    if values.len() >= PARALLEL_FLOATS {
        values
            .par_chunks(PARALLEL_CHUNK)
            .all(|chunk| chunk.iter().all(|&value| check(value)))
    } else {
        values.iter().all(|&value| check(value))
    }
}

fn floats_finite(values: &[f32]) -> bool {
    all_floats(values, f32::is_finite)
}

fn floats_finite_non_negative(values: &[f32]) -> bool {
    all_floats(values, |value| value.is_finite() && value >= 0.0)
}

fn floats_non_negative(values: &[f32]) -> bool {
    all_floats(values, |value| value >= 0.0)
}

fn encode_attribute(
    ty: MeshAttributeType,
    values: MeshAttributeValues<'_>,
    count: usize,
    endian: Endian,
) -> Result<Vec<u8>> {
    encode_attribute_impl(ty, values, count, endian, false)
}

fn encode_attribute_prevalidated(
    ty: MeshAttributeType,
    values: MeshAttributeValues<'_>,
    count: usize,
    endian: Endian,
) -> Result<Vec<u8>> {
    encode_attribute_impl(ty, values, count, endian, true)
}

fn encode_attribute_impl(
    ty: MeshAttributeType,
    values: MeshAttributeValues<'_>,
    count: usize,
    endian: Endian,
    finite_checked: bool,
) -> Result<Vec<u8>> {
    let expected = count
        .checked_mul(ty.width())
        .ok_or_else(|| ShimError::range("buffer too large"))?;
    let sized = |got: usize| {
        if got == expected {
            Ok(())
        } else {
            Err(ShimError::value(format!(
                "expected {expected} values, got {got}"
            )))
        }
    };
    let finite = |values: &[f32]| {
        if finite_checked || floats_finite(values) {
            Ok(())
        } else {
            Err(ShimError::value("non-finite float in buffer"))
        }
    };
    match (ty, values) {
        (MeshAttributeType::Bool, MeshAttributeValues::Ints(values)) => {
            sized(values.len())?;
            Ok(values.iter().map(|&value| u8::from(value != 0)).collect())
        }
        (MeshAttributeType::Int, MeshAttributeValues::Ints(values)) => {
            sized(values.len())?;
            if cfg!(target_endian = "little") && matches!(endian, Endian::Little) {
                return Ok(bytemuck::cast_slice::<i32, u8>(values).to_vec());
            }
            let mut bytes = vec![0u8; values.len() * 4];
            for (dst, &value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(values) {
                put_i32(endian, dst, value);
            }
            Ok(bytes)
        }
        (MeshAttributeType::ByteColor, MeshAttributeValues::Bytes(values)) => {
            sized(values.len())?;
            Ok(values.to_vec())
        }
        (MeshAttributeType::ByteColor, MeshAttributeValues::Floats(values)) => {
            sized(values.len())?;
            finite(values)?;
            Ok(values
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|rgba| {
                    [
                        unit_to_byte(linear_to_srgb(rgba[0])),
                        unit_to_byte(linear_to_srgb(rgba[1])),
                        unit_to_byte(linear_to_srgb(rgba[2])),
                        unit_to_byte(rgba[3]),
                    ]
                })
                .collect())
        }
        (
            MeshAttributeType::Float
            | MeshAttributeType::Float2
            | MeshAttributeType::FloatVector
            | MeshAttributeType::FloatColor
            | MeshAttributeType::Quaternion,
            MeshAttributeValues::Floats(values),
        ) => {
            sized(values.len())?;
            finite(values)?;
            if cfg!(target_endian = "little") && matches!(endian, Endian::Little) {
                return Ok(bytemuck::cast_slice::<f32, u8>(values).to_vec());
            }
            let mut bytes = vec![0u8; values.len() * 4];
            for (dst, &value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(values) {
                put_f32(endian, dst, value);
            }
            Ok(bytes)
        }
        (ty, _) => Err(ShimError::value(format!(
            "buffer kind does not match attribute type {ty:?}"
        ))),
    }
}

fn pack_instance_axis_row(
    transform: &[f32; 12],
    indices: [usize; 3],
    endian: Endian,
    row: &mut [u8],
) {
    match endian {
        Endian::Little => {
            for (word, index) in row.as_chunks_mut::<4>().0.iter_mut().zip(indices) {
                *word = transform[index].to_le_bytes();
            }
        }
        Endian::Big => {
            for (word, index) in row.as_chunks_mut::<4>().0.iter_mut().zip(indices) {
                *word = transform[index].to_be_bytes();
            }
        }
    }
}

fn pack_instance_axis(
    transforms: &[[f32; 12]],
    indices: [usize; 3],
    endian: Endian,
    out: &mut [u8],
) {
    if transforms.len() >= PARALLEL_FLOATS {
        out.par_chunks_mut(PARALLEL_CHUNK * 12)
            .enumerate()
            .for_each(|(block, chunk)| {
                let start = block.saturating_mul(PARALLEL_CHUNK);
                for (i, row) in chunk.as_chunks_mut::<12>().0.iter_mut().enumerate() {
                    if let Some(transform) = transforms.get(start + i) {
                        pack_instance_axis_row(transform, indices, endian, row);
                    }
                }
            });
    } else {
        for (transform, row) in transforms.iter().zip(out.as_chunks_mut::<12>().0) {
            pack_instance_axis_row(transform, indices, endian, row);
        }
    }
}

/// The domain and type Blender fixes for the name, or an error for a name that belongs to
/// the mesh's topology.
fn builtin_attribute(name: &str) -> Result<Option<(MeshAttributeDomain, MeshAttributeType)>> {
    match name {
        "position" | ".edge_verts" | ".corner_vert" | ".corner_edge" => Err(ShimError::value(
            format!("attribute '{name}' is mesh topology: replace the geometry instead"),
        )),
        "material_index" => Ok(Some((MeshAttributeDomain::Face, MeshAttributeType::Int))),
        "sharp_face" => Ok(Some((MeshAttributeDomain::Face, MeshAttributeType::Bool))),
        "sharp_edge" => Ok(Some((MeshAttributeDomain::Edge, MeshAttributeType::Bool))),
        _ => Ok(None),
    }
}

/// Where an attribute being set already sits in the mesh's table, and the blocks only it
/// uses.
struct AttrSlot {
    index: usize,
    superseded: Vec<u64>,
}

/// The first of the mesh's name pointers `fields` that is unset gets its own copy of `name`.
fn name_unset_pointers(e: &mut Edit, mesh_old: u64, fields: &[&str], name: &[u8]) -> Result<()> {
    let mesh_key = Key::id(mesh_old);
    for field in fields {
        let unset = {
            let mesh = e.value(mesh_key)?;
            mesh.field(field).is_some() && mesh.ptr(field) == 0
        };
        if unset {
            let key = e.raw(mesh_old, name)?;
            e.ptr(mesh_key, field, key.old)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn store_attribute(
    e: &mut Edit,
    mesh_old: u64,
    slot: Option<&AttrSlot>,
    name: &str,
    domain: MeshAttributeDomain,
    ty: MeshAttributeType,
    count: usize,
    payload: &[u8],
) -> Result<()> {
    let mesh_key = Key::id(mesh_old);
    let (attrs_old, attrs_num) = {
        let mesh = e.value(mesh_key)?;
        let count = mesh.int("attribute_storage.dna_attributes_num");
        (
            mesh.ptr("attribute_storage.dna_attributes"),
            usize::try_from(count).map_err(|_| ShimError::invalid("negative attribute count"))?,
        )
    };
    if attrs_num > 0 && attrs_old == 0 {
        return Err(ShimError::value(format!(
            "mesh counts {attrs_num} attributes and has no table of them"
        )));
    }
    let file = e.file;
    let header = file.header();
    let dna = file.dna();
    let pointer = header.pointer_size;
    let (attr_size, _) = struct_layout_of(dna, "Attribute", "name")?;
    let name_off = sized_field(dna, "Attribute", "name", pointer)?;
    let data_type_off = sized_field(dna, "Attribute", "data_type", 2)?;
    let domain_off = sized_field(dna, "Attribute", "domain", 1)?;
    let storage_off = sized_field(dna, "Attribute", "storage_type", 1)?;
    let data_off = sized_field(dna, "Attribute", "data", pointer)?;
    let (arr_size, _) = struct_layout_of(dna, "AttributeArray", "data")?;
    let arr_data_off = sized_field(dna, "AttributeArray", "data", pointer)?;
    let arr_size_off = sized_field(dna, "AttributeArray", "size", 8)?;
    let arr_single_off = sized_field(dna, "AttributeArray", "is_single", 1)?;

    let values_old = if payload.is_empty() {
        0
    } else {
        e.raw(mesh_old, payload)?.old
    };
    let arr_key = e.add(mesh_old, "AttributeArray", 1)?;
    {
        let bytes = e.bytes_mut(arr_key)?;
        if bytes.len() < arr_size {
            return Err(ShimError::value("truncated AttributeArray"));
        }
        put_ptr(
            header.endian,
            header.pointer_size,
            &mut bytes[arr_data_off..],
            values_old,
        )?;
        put_i64(
            header.endian,
            &mut bytes[arr_size_off..],
            i64::try_from(count).map_err(|_| ShimError::range("attribute too large"))?,
        );
        bytes[arr_single_off] = 0;
    }
    let mut name_bytes = name.as_bytes().to_vec();
    name_bytes.push(0);
    let (table, base) = match slot {
        Some(slot) => (
            Key::data(mesh_old, attrs_old),
            slot.index
                .checked_mul(attr_size)
                .ok_or_else(|| ShimError::range("attribute table too large"))?,
        ),
        None => {
            let base = attrs_num
                .checked_mul(attr_size)
                .ok_or_else(|| ShimError::range("attribute table too large"))?;
            let old_table = if attrs_old != 0 && attrs_num > 0 {
                let bytes = e.bytes(Key::data(mesh_old, attrs_old))?.to_vec();
                if bytes.len() < base {
                    return Err(ShimError::value("truncated attribute table"));
                }
                bytes
            } else {
                Vec::new()
            };
            let name_key = e.raw(mesh_old, &name_bytes)?;
            let table = e.add(mesh_old, "Attribute", attrs_num + 1)?;
            {
                let bytes = e.bytes_mut(table)?;
                if bytes.len() < base + attr_size {
                    return Err(ShimError::value("truncated Attribute table"));
                }
                bytes[..base].copy_from_slice(&old_table[..base]);
                bytes[base..base + attr_size].fill(0);
                put_ptr(
                    header.endian,
                    header.pointer_size,
                    &mut bytes[base + name_off..],
                    name_key.old,
                )?;
            }
            e.ptr(mesh_key, "attribute_storage.dna_attributes", table.old)?;
            e.int(
                mesh_key,
                "attribute_storage.dna_attributes_num",
                i64::try_from(attrs_num + 1)
                    .map_err(|_| ShimError::range("too many attributes"))?,
            )?;
            if attrs_old != 0 {
                let old_key = Key::data(mesh_old, attrs_old);
                if e.bytes(old_key).is_ok() {
                    e.delete(old_key)?;
                }
            }
            (table, base)
        }
    };
    {
        let bytes = e.bytes_mut(table)?;
        if bytes.len() < base + attr_size {
            return Err(ShimError::value("truncated Attribute table"));
        }
        let record = &mut bytes[base..base + attr_size];
        put_i16(
            header.endian,
            &mut record[data_type_off..],
            i16::try_from(ty.code())
                .map_err(|_| ShimError::range("attribute data type out of range"))?,
        );
        record[domain_off] = domain.code() as u8;
        record[storage_off] = 0;
        put_ptr(
            header.endian,
            header.pointer_size,
            &mut record[data_off..],
            arr_key.old,
        )?;
    }
    for &old in slot.iter().flat_map(|slot| &slot.superseded) {
        let key = Key::data(mesh_old, old);
        if e.bytes(key).is_ok() {
            e.delete(key)?;
        }
    }
    let on_surface = matches!(
        domain,
        MeshAttributeDomain::Point | MeshAttributeDomain::Corner
    );
    if on_surface
        && matches!(
            ty,
            MeshAttributeType::FloatColor | MeshAttributeType::ByteColor
        )
    {
        name_unset_pointers(
            e,
            mesh_old,
            &["active_color_attribute", "default_color_attribute"],
            &name_bytes,
        )?;
    }
    if domain == MeshAttributeDomain::Corner && ty == MeshAttributeType::Float2 {
        name_unset_pointers(
            e,
            mesh_old,
            &["active_uv_map_attribute", "default_uv_map_attribute"],
            &name_bytes,
        )?;
    }
    Ok(())
}

/// The offset of `field` in SDNA struct `ty`, when the field is `width` bytes that lie
/// within the struct: a write of that width at the offset stays in one record.
fn sized_field(dna: &ba_data_abi::blend::Dna, ty: &str, field: &str, width: usize) -> Result<usize> {
    let index = dna
        .find(ty)
        .ok_or_else(|| ShimError::unsupported(format!("missing SDNA type {ty}")))?;
    let size = dna.structure(index).map_or(0, |s| s.size);
    let found = dna
        .field(index, field)
        .ok_or_else(|| ShimError::unsupported(format!("missing SDNA field {ty}.{field}")))?;
    if found.size != width || found.offset.checked_add(width).is_none_or(|end| end > size) {
        return Err(ShimError::unsupported(format!(
            "SDNA field {ty}.{field} is not {width} bytes within its struct"
        )));
    }
    Ok(found.offset)
}

/// The size of SDNA struct `ty` and the offset of its `field`.
fn struct_layout_of(dna: &ba_data_abi::blend::Dna, ty: &str, field: &str) -> Result<(usize, usize)> {
    let index = dna
        .find(ty)
        .ok_or_else(|| ShimError::unsupported(format!("missing SDNA type {ty}")))?;
    let size = dna.structure(index).map_or(0, |s| s.size);
    if size == 0 {
        return Err(ShimError::unsupported(format!("invalid SDNA type {ty}")));
    }
    Ok((size, field_offset(dna, ty, field)?))
}
fn pointcloud_upsert_attr(
    e: &mut Edit,
    pc_old: u64,
    name: &str,
    ty: MeshAttributeType,
    count: usize,
    payload: Vec<u8>,
) -> Result<()> {
    let pc_key = Key::id(pc_old);
    let (attrs_old, attrs_num, slot, superseded) = {
        let pc = e.value(pc_key)?;
        let listed =
            usize::try_from(pc.int("attribute_storage.dna_attributes_num").max(0)).unwrap_or(0);
        let attrs_old = pc.ptr("attribute_storage.dna_attributes");
        let mut slot = None;
        let mut kept = HashSet::new();
        let mut target = Vec::new();
        for (index, attr) in pc
            .array("attribute_storage.dna_attributes")
            .take(listed)
            .enumerate()
        {
            let data_ptr = attr.ptr("data");
            let values_ptr = if data_ptr != 0 {
                pc.get(data_ptr).map_or(0, |array| array.ptr("data"))
            } else {
                0
            };
            let refs = [data_ptr, values_ptr];
            if attr.string("name") == name {
                slot = Some(index);
                target.extend(refs);
            } else {
                kept.extend(refs);
            }
        }
        let superseded: Vec<u64> = target
            .into_iter()
            .filter(|old| *old != 0 && !kept.contains(old) && pc.block(*old).is_some())
            .collect();
        (attrs_old, listed, slot, superseded)
    };
    if attrs_num > 0 && attrs_old == 0 {
        return Err(ShimError::value(
            "point cloud counts attributes and has no table of them",
        ));
    }
    if slot.is_some() && attrs_old == 0 {
        return Err(ShimError::value("point cloud has no attribute table"));
    }
    let file = e.file;
    let header = file.header();
    let dna = file.dna();
    let pointer = header.pointer_size;
    let (attr_size, _) = struct_layout_of(dna, "Attribute", "name")?;
    let name_off = sized_field(dna, "Attribute", "name", pointer)?;
    let data_type_off = sized_field(dna, "Attribute", "data_type", 2)?;
    let domain_off = sized_field(dna, "Attribute", "domain", 1)?;
    let storage_off = sized_field(dna, "Attribute", "storage_type", 1)?;
    let data_off = sized_field(dna, "Attribute", "data", pointer)?;
    let (arr_size, _) = struct_layout_of(dna, "AttributeArray", "data")?;
    let arr_data_off = sized_field(dna, "AttributeArray", "data", pointer)?;
    let arr_size_off = sized_field(dna, "AttributeArray", "size", 8)?;
    let arr_single_off = sized_field(dna, "AttributeArray", "is_single", 1)?;
    let type_code = i16::try_from(ty.code())
        .map_err(|_| ShimError::range("attribute data type out of range"))?;

    let values_old = if payload.is_empty() {
        0
    } else {
        e.raw_owned(pc_old, payload)?.old
    };
    let arr_key = e.add(pc_old, "AttributeArray", 1)?;
    {
        let bytes = e.bytes_mut(arr_key)?;
        if bytes.len() < arr_size {
            return Err(ShimError::value("truncated AttributeArray"));
        }
        put_ptr(
            header.endian,
            pointer,
            &mut bytes[arr_data_off..],
            values_old,
        )?;
        put_i64(
            header.endian,
            &mut bytes[arr_size_off..],
            i64::try_from(count).map_err(|_| ShimError::range("attribute too large"))?,
        );
        bytes[arr_single_off] = 0;
    }

    if let Some(index) = slot {
        let base = index
            .checked_mul(attr_size)
            .ok_or_else(|| ShimError::range("attribute table too large"))?;
        let end = base
            .checked_add(attr_size)
            .ok_or_else(|| ShimError::range("attribute table too large"))?;
        let bytes = e.bytes_mut(Key::data(pc_old, attrs_old))?;
        if bytes.len() < end {
            return Err(ShimError::value("truncated Attribute table"));
        }
        let record = &mut bytes[base..end];
        put_i16(header.endian, &mut record[data_type_off..], type_code);
        record[domain_off] = MeshAttributeDomain::Point.code() as u8;
        record[storage_off] = 0;
        put_ptr(header.endian, pointer, &mut record[data_off..], arr_key.old)?;
    } else {
        let base = attrs_num
            .checked_mul(attr_size)
            .ok_or_else(|| ShimError::range("attribute table too large"))?;
        let old_table = if attrs_old != 0 && attrs_num > 0 {
            let bytes = e.bytes(Key::data(pc_old, attrs_old))?.to_vec();
            if bytes.len() < base {
                return Err(ShimError::value("truncated Attribute table"));
            }
            bytes
        } else {
            Vec::new()
        };
        let mut name_bytes = name.as_bytes().to_vec();
        name_bytes.push(0);
        let name_key = e.raw(pc_old, &name_bytes)?;
        let table = e.add(pc_old, "Attribute", attrs_num + 1)?;
        {
            let total = base
                .checked_add(attr_size)
                .ok_or_else(|| ShimError::range("attribute table too large"))?;
            let bytes = e.bytes_mut(table)?;
            if bytes.len() < total {
                return Err(ShimError::value("truncated Attribute table"));
            }
            if base > 0 {
                bytes[..base].copy_from_slice(&old_table[..base]);
            }
            bytes[base..total].fill(0);
            let record = &mut bytes[base..total];
            put_ptr(
                header.endian,
                pointer,
                &mut record[name_off..],
                name_key.old,
            )?;
            put_i16(header.endian, &mut record[data_type_off..], type_code);
            record[domain_off] = MeshAttributeDomain::Point.code() as u8;
            record[storage_off] = 0;
            put_ptr(header.endian, pointer, &mut record[data_off..], arr_key.old)?;
        }
        e.ptr(pc_key, "attribute_storage.dna_attributes", table.old)?;
        e.int(
            pc_key,
            "attribute_storage.dna_attributes_num",
            i64::try_from(attrs_num + 1).map_err(|_| ShimError::range("too many attributes"))?,
        )?;
        if attrs_old != 0 {
            let old_key = Key::data(pc_old, attrs_old);
            if e.bytes(old_key).is_ok() {
                e.delete(old_key)?;
            }
        }
    }
    for old in superseded {
        let key = Key::data(pc_old, old);
        if e.bytes(key).is_ok() {
            e.delete(key)?;
        }
    }
    Ok(())
}

impl NativeEngine {
    /// Compute loop triangles for a mesh or mesh object (matching `Mesh.calc_loop_triangles()`).
    pub fn mesh_loop_triangles(&self, h: Handle) -> Result<Vec<MeshLoopTriangle>> {
        let (mesh, _) = self.mesh_and_object(h)?;
        let counts = mesh_counts(mesh)?;
        let attrs = collect_attrs(mesh, &counts)?;
        compute_loop_triangles(mesh, &attrs, &counts)
    }

    /// `collection.foreach_get(attr, buffer)` for float mesh collections.
    ///
    /// `collection` names `vertices`, `loops`/`corners`, `polygons`/`faces`,
    /// `uv_layers[.<name>]`, `attributes[.<name>]`, `vertex_groups[.<name>]`
    /// and their common aliases. `width` is the number of floats per item.
    pub fn foreach_get_floats(
        &self,
        h: Handle,
        collection: &str,
        attribute: &str,
        width: usize,
    ) -> Result<Vec<f32>> {
        if width == 0 {
            return Err(ShimError::value("buffer width must be positive"));
        }
        let (mesh, object) = self.mesh_and_object(h)?;
        read_floats(mesh, object, collection, attribute, width)
    }

    /// `collection.foreach_get(attr, buffer)` for integer mesh collections.
    pub fn foreach_get_ints(
        &self,
        h: Handle,
        collection: &str,
        attribute: &str,
        width: usize,
    ) -> Result<Vec<i32>> {
        if width == 0 {
            return Err(ShimError::value("buffer width must be positive"));
        }
        let (mesh, object) = self.mesh_and_object(h)?;
        read_ints(mesh, object, collection, attribute, width)
    }

    /// `collection.foreach_set(attr, buffer)` for float mesh collections.
    pub fn foreach_set_floats(
        &mut self,
        h: Handle,
        collection: &str,
        attribute: &str,
        values: &[f32],
    ) -> Result<()> {
        if let Some(group) = group_request(collection, attribute)? {
            self.vertex_group_assign(h, &group, &[], values, 0)?;
            return Ok(());
        }
        let mesh_old;
        let plan;
        {
            let (mesh, _) = self.mesh_and_object(h)?;
            mesh_old = mesh.old();
            plan = resolve_write_target(mesh, collection, attribute)?;
        }
        let payload = encode_floats(&plan, values)?;
        let writable_h = self.handle(Key::id(mesh_old))?;
        self.writable(h)?;
        self.writable(writable_h)?;
        self.check_driven(h, &format!("{collection}.{attribute}"))?;
        apply_plan(self, mesh_old, plan, payload)
    }

    /// `collection.foreach_set(attr, buffer)` for integer mesh collections.
    pub fn foreach_set_ints(
        &mut self,
        h: Handle,
        collection: &str,
        attribute: &str,
        values: &[i32],
    ) -> Result<()> {
        if group_request(collection, attribute)?.is_some() {
            return Err(ShimError::value("vertex group weights are float buffers"));
        }
        let mesh_old;
        let plan;
        {
            let (mesh, _) = self.mesh_and_object(h)?;
            mesh_old = mesh.old();
            plan = resolve_write_target(mesh, collection, attribute)?;
        }
        let payload = encode_ints(&plan, values)?;
        let writable_h = self.handle(Key::id(mesh_old))?;
        self.writable(h)?;
        self.writable(writable_h)?;
        self.check_driven(h, &format!("{collection}.{attribute}"))?;
        apply_plan(self, mesh_old, plan, payload)
    }

    /// Creates the attribute `name` on a mesh with one value per element of `domain`, or
    /// replaces the attribute of that name, whatever its domain and type were.
    ///
    /// The first colour attribute on points or corners becomes the mesh's active and default
    /// colour, and the first FLOAT2 corner attribute its active and default UV map, as when
    /// Blender creates them. Topology attributes are refused, and `material_index`,
    /// `sharp_face` and `sharp_edge` keep the domain and type Blender reads them with.
    pub fn mesh_attribute_set(
        &mut self,
        h: Handle,
        name: &str,
        domain: MeshAttributeDomain,
        ty: MeshAttributeType,
        values: MeshAttributeValues<'_>,
    ) -> Result<()> {
        if name.is_empty() || name.contains('\0') {
            return Err(ShimError::value("expected an attribute name"));
        }
        if let Some(fixed) = builtin_attribute(name)?
            && fixed != (domain, ty)
        {
            return Err(ShimError::value(format!(
                "attribute '{name}' is {:?} on {:?}",
                fixed.1, fixed.0
            )));
        }
        let (mesh_old, count, endian, slot) = {
            let (mesh, _) = self.mesh_and_object(h)?;
            if mesh.field("attribute_storage").is_none() {
                return Err(ShimError::unsupported(
                    "mesh predates attribute storage: save it with a current Blender first",
                ));
            }
            let counts = mesh_counts(mesh)?;
            let known = collect_attrs(mesh, &counts)?;
            let listed = usize::try_from(mesh.int("attribute_storage.dna_attributes_num"))
                .map_err(|_| ShimError::invalid("negative attribute count"))?;
            let mut slot = None;
            let mut kept = HashSet::new();
            for (index, attr) in mesh
                .array("attribute_storage.dna_attributes")
                .take(listed)
                .enumerate()
            {
                let values_old = known
                    .iter()
                    .find(|info| info.index == index)
                    .map_or(0, |info| info.values_old);
                let refs = [attr.ptr("data"), values_old];
                if slot.is_none() && attr.string("name") == name {
                    slot = Some((index, refs));
                } else {
                    kept.extend(refs);
                }
            }
            let slot = slot.map(|(index, refs)| AttrSlot {
                index,
                superseded: refs
                    .into_iter()
                    .filter(|old| *old != 0 && !kept.contains(old) && mesh.block(*old).is_some())
                    .collect(),
            });
            (
                mesh.old(),
                domain.count(&counts),
                mesh.header().endian,
                slot,
            )
        };
        let payload = encode_attribute(ty, values, count, endian)?;
        let mesh_handle = self.handle(Key::id(mesh_old))?;
        self.writable(h)?;
        self.writable(mesh_handle)?;
        self.edit(|e| {
            store_attribute(
                e,
                mesh_old,
                slot.as_ref(),
                name,
                domain,
                ty,
                count,
                &payload,
            )
        })
    }

    /// Removes the named attribute from a mesh, matching Blender 5.3's
    /// `Mesh.attributes.remove(attribute)`. Required geometry attributes
    /// (`position`, `.edge_verts`, `.corner_vert`, `.corner_edge`) cannot be removed.
    pub fn mesh_attribute_remove(&mut self, h: Handle, name: &str) -> Result<()> {
        if name.is_empty() || name.contains('\0') {
            return Err(ShimError::value("expected an attribute name"));
        }
        if matches!(
            name,
            "position" | ".edge_verts" | ".corner_vert" | ".corner_edge"
        ) {
            return Err(ShimError::invalid(
                "Attribute is required and cannot be removed",
            ));
        }
        let (mesh_old, remove_index, listed, superseded, next_color, next_uv) = {
            let (mesh, _) = self.mesh_and_object(h)?;
            if mesh.field("attribute_storage").is_none() {
                return Err(ShimError::unsupported(
                    "mesh predates attribute storage: save it with a current Blender first",
                ));
            }
            let counts = mesh_counts(mesh)?;
            let known = collect_attrs(mesh, &counts)?;
            let listed = usize::try_from(mesh.int("attribute_storage.dna_attributes_num"))
                .map_err(|_| ShimError::invalid("negative attribute count"))?;
            let mut target = None;
            let mut kept = HashSet::new();
            let mut next_color: Option<String> = None;
            let mut next_uv: Option<String> = None;
            for (index, attr) in mesh
                .array("attribute_storage.dna_attributes")
                .take(listed)
                .enumerate()
            {
                let attr_name = attr.string("name");
                let info = known.iter().find(|info| info.index == index);
                let values_old = info.map_or(0, |info| info.values_old);
                let refs = [attr.ptr("name"), attr.ptr("data"), values_old];
                if target.is_none() && attr_name == name {
                    target = Some((index, refs));
                } else {
                    kept.extend(refs);
                    if let Some(info) = info {
                        let is_color = (info.data_type == MeshAttributeType::FloatColor.code()
                            || info.data_type == MeshAttributeType::ByteColor.code())
                            && (info.domain == MeshAttributeDomain::Point.code()
                                || info.domain == MeshAttributeDomain::Corner.code());
                        if is_color && next_color.is_none() {
                            next_color = Some(attr_name.to_owned());
                        }
                        if info.data_type == MeshAttributeType::Float2.code()
                            && info.domain == MeshAttributeDomain::Corner.code()
                            && next_uv.is_none()
                        {
                            next_uv = Some(attr_name.to_owned());
                        }
                    }
                }
            }
            let Some((remove_index, refs)) = target else {
                return Err(ShimError::missing(format!(
                    "Attribute '{name}' not found on mesh"
                )));
            };
            let superseded: Vec<u64> = refs
                .into_iter()
                .filter(|old| *old != 0 && !kept.contains(old) && mesh.block(*old).is_some())
                .collect();
            (
                mesh.old(),
                remove_index,
                listed,
                superseded,
                next_color,
                next_uv,
            )
        };
        let mesh_handle = self.handle(Key::id(mesh_old))?;
        self.writable(h)?;
        self.writable(mesh_handle)?;
        let removed_name = name.to_owned();
        self.edit(move |e| {
            let mesh_key = Key::id(mesh_old);
            let attrs_old = e.value(mesh_key)?.ptr("attribute_storage.dna_attributes");
            if attrs_old == 0 {
                return Err(ShimError::value("mesh has no attribute table"));
            }
            let (attr_size, _) = struct_layout_of(e.file.dna(), "Attribute", "name")?;
            let total_bytes = listed
                .checked_mul(attr_size)
                .ok_or_else(|| ShimError::range("attribute table too large"))?;
            let old_key = Key::data(mesh_old, attrs_old);
            let old_table = e.bytes(old_key)?.to_vec();
            if old_table.len() < total_bytes {
                return Err(ShimError::value("truncated attribute table"));
            }
            let remaining = listed - 1;
            if remaining == 0 {
                e.ptr(mesh_key, "attribute_storage.dna_attributes", 0)?;
                e.int(mesh_key, "attribute_storage.dna_attributes_num", 0)?;
            } else {
                let table = e.add(mesh_old, "Attribute", remaining)?;
                let before = remove_index * attr_size;
                let after = (remove_index + 1) * attr_size;
                {
                    let dst = e.bytes_mut(table)?;
                    if dst.len() < remaining * attr_size {
                        return Err(ShimError::value("truncated Attribute table"));
                    }
                    dst[..before].copy_from_slice(&old_table[..before]);
                    dst[before..remaining * attr_size]
                        .copy_from_slice(&old_table[after..total_bytes]);
                }
                e.ptr(mesh_key, "attribute_storage.dna_attributes", table.old)?;
                e.int(
                    mesh_key,
                    "attribute_storage.dna_attributes_num",
                    i64::try_from(remaining)
                        .map_err(|_| ShimError::range("too many attributes"))?,
                )?;
            }
            if e.bytes(old_key).is_ok() {
                e.delete(old_key)?;
            }
            for old in &superseded {
                let key = Key::data(mesh_old, *old);
                if e.bytes(key).is_ok() {
                    e.delete(key)?;
                }
            }
            // Clear or reassign active/default color or UV name pointers if they
            // pointed to the removed attribute.
            for (field, replacement) in [
                ("active_color_attribute", next_color.as_deref()),
                ("default_color_attribute", next_color.as_deref()),
                ("active_uv_map_attribute", next_uv.as_deref()),
                ("default_uv_map_attribute", next_uv.as_deref()),
                ("stencil_uv_map_attribute", next_uv.as_deref()),
                ("clone_uv_map_attribute", next_uv.as_deref()),
            ] {
                let current = {
                    let mesh = e.value(mesh_key)?;
                    if mesh.field(field).is_none() {
                        continue;
                    }
                    let ptr = mesh.ptr(field);
                    if ptr == 0 {
                        None
                    } else {
                        Some((ptr, mesh.string(field).to_owned()))
                    }
                };
                if let Some((old_ptr, current_name)) = current
                    && current_name == removed_name
                {
                    let new_ptr = if let Some(rep) = replacement {
                        let mut bytes = rep.as_bytes().to_vec();
                        bytes.push(0);
                        e.raw(mesh_old, &bytes)?.old
                    } else {
                        0
                    };
                    e.ptr(mesh_key, field, new_ptr)?;
                    let prev_key = Key::data(mesh_old, old_ptr);
                    if old_ptr != 0 && e.bytes(prev_key).is_ok() {
                        let _ = e.delete(prev_key);
                    }
                }
            }
            Ok(())
        })
    }

    /// ID property key on a PointCloud holding the prototype Object name.
    pub const INSTANCE_PROTO_PROP: &str = "baku_instance_proto";
    /// ID property key on a PointCloud holding the fallback prototype Mesh name.
    pub const INSTANCE_MESH_PROP: &str = "baku_instance_mesh";

    fn pointcloud_old(&self, h: Handle) -> Result<(u64, ba_data_abi::blend::Endian)> {
        let value = self.value(h)?;
        let pc = match value.ty() {
            "PointCloud" => value,
            "Object" => {
                let data_old = value.ptr("data");
                if data_old == 0 {
                    return Err(ShimError::missing("point cloud object has no data"));
                }
                let data = value
                    .get(data_old)
                    .ok_or_else(|| ShimError::missing("point cloud data block missing"))?;
                if data.ty() != "PointCloud" {
                    return Err(ShimError::invalid(format!(
                        "object '{}' data is {}, not PointCloud",
                        value.id_name(),
                        data.ty()
                    )));
                }
                data
            }
            other => {
                return Err(ShimError::invalid(format!(
                    "expected PointCloud or Object, got {other}"
                )));
            }
        };
        if pc.field("attribute_storage").is_none() {
            return Err(ShimError::unsupported(
                "PointCloud predates attribute storage: save it with a current Blender first",
            ));
        }
        Ok((pc.old(), pc.header().endian))
    }

    /// Number of points stored on a native `PointCloud` datablock or `POINTCLOUD` object.
    pub fn pointcloud_point_count(&self, h: Handle) -> Result<usize> {
        let (pc_old, _) = self.pointcloud_old(h)?;
        let pc = self.value(self.handle(Key::id(pc_old))?)?;
        usize::try_from(pc.int("totpoint").max(0))
            .map_err(|_| ShimError::invalid("invalid PointCloud totpoint"))
    }

    /// Names of all attributes stored in `PointCloud.attribute_storage`.
    pub fn pointcloud_attribute_names(&self, h: Handle) -> Result<Vec<String>> {
        let (pc_old, _) = self.pointcloud_old(h)?;
        let pc = self.value(self.handle(Key::id(pc_old))?)?;
        let listed =
            usize::try_from(pc.int("attribute_storage.dna_attributes_num").max(0)).unwrap_or(0);
        Ok(pc
            .array("attribute_storage.dna_attributes")
            .take(listed)
            .map(|attr| attr.string("name").to_owned())
            .collect())
    }

    /// Replace all points and POINT attributes on a native `PointCloud` datablock
    /// (or `POINTCLOUD` object), preserving material slots and object transforms.
    pub fn pointcloud_upload(
        &mut self,
        h: Handle,
        positions: &[[f32; 3]],
        velocities: &[[f32; 3]],
        scalars: &[(&str, &[f32])],
        drop_axes: Option<&[[f32; 3]]>,
    ) -> Result<()> {
        self.pointcloud_upload_impl(h, positions, velocities, scalars, drop_axes, false)
    }

    fn pointcloud_upload_impl(
        &mut self,
        h: Handle,
        positions: &[[f32; 3]],
        velocities: &[[f32; 3]],
        scalars: &[(&str, &[f32])],
        drop_axes: Option<&[[f32; 3]]>,
        values_checked: bool,
    ) -> Result<()> {
        let count = positions.len();
        if count > i32::MAX as usize {
            return Err(ShimError::range("point cloud exceeds Blender point limit"));
        }
        if !velocities.is_empty() && velocities.len() != count {
            return Err(ShimError::value(format!(
                "point cloud velocity count {} does not match point count {count}",
                velocities.len()
            )));
        }
        if let Some(axes) = drop_axes
            && axes.len() != count
        {
            return Err(ShimError::value(format!(
                "point cloud drop_axes count {} does not match point count {count}",
                axes.len()
            )));
        }
        for &(name, values) in scalars {
            if name.is_empty() || name.contains('\0') {
                return Err(ShimError::value("expected a point attribute name"));
            }
            if values.len() != count {
                return Err(ShimError::value(format!(
                    "point cloud attribute '{name}' count {} does not match point count {count}",
                    values.len()
                )));
            }
        }
        let (pc_old, endian) = self.pointcloud_old(h)?;

        let mut encoded: Vec<(String, MeshAttributeType, Vec<u8>)> = Vec::new();
        if count > 0 {
            encoded.push((
                "position".to_owned(),
                MeshAttributeType::FloatVector,
                encode_attribute_impl(
                    MeshAttributeType::FloatVector,
                    MeshAttributeValues::Floats(positions.as_flattened()),
                    count,
                    endian,
                    values_checked,
                )?,
            ));
            if !velocities.is_empty() {
                encoded.push((
                    "velocity".to_owned(),
                    MeshAttributeType::FloatVector,
                    encode_attribute_impl(
                        MeshAttributeType::FloatVector,
                        MeshAttributeValues::Floats(velocities.as_flattened()),
                        count,
                        endian,
                        values_checked,
                    )?,
                ));
            }
            if let Some(axes) = drop_axes {
                encoded.push((
                    "drop_axes".to_owned(),
                    MeshAttributeType::FloatVector,
                    encode_attribute_impl(
                        MeshAttributeType::FloatVector,
                        MeshAttributeValues::Floats(axes.as_flattened()),
                        count,
                        endian,
                        values_checked,
                    )?,
                ));
            }
            for &(name, values) in scalars {
                if name == "position" || name == "velocity" || name == "drop_axes" {
                    continue;
                }
                encoded.push((
                    name.to_owned(),
                    MeshAttributeType::Float,
                    encode_attribute_impl(
                        MeshAttributeType::Float,
                        MeshAttributeValues::Floats(values),
                        count,
                        endian,
                        values_checked,
                    )?,
                ));
            }
        }

        self.pointcloud_replace_attrs(h, pc_old, count, encoded)
    }

    fn pointcloud_replace_attrs(
        &mut self,
        h: Handle,
        pc_old: u64,
        count: usize,
        encoded: Vec<(String, MeshAttributeType, Vec<u8>)>,
    ) -> Result<()> {
        let pc_handle = self.handle(Key::id(pc_old))?;
        self.writable(h)?;
        self.writable(pc_handle)?;
        self.edit(move |e| {
            let pc_key = Key::id(pc_old);
            // Collect existing attribute blocks so replacing points never leaks or
            // leaves stale-length attributes behind.
            let mut old_blocks = Vec::new();
            let old_table = {
                let pc = e.value(pc_key)?;
                let listed = usize::try_from(pc.int("attribute_storage.dna_attributes_num").max(0))
                    .unwrap_or(0);
                for attr in pc.array("attribute_storage.dna_attributes").take(listed) {
                    let name_ptr = attr.ptr("name");
                    if name_ptr != 0 {
                        old_blocks.push(name_ptr);
                    }
                    let data_ptr = attr.ptr("data");
                    if data_ptr != 0 {
                        old_blocks.push(data_ptr);
                        if let Some(arr) = pc.get(data_ptr) {
                            let vals_ptr = arr.ptr("data");
                            if vals_ptr != 0 {
                                old_blocks.push(vals_ptr);
                            }
                        }
                    }
                }
                pc.ptr("attribute_storage.dna_attributes")
            };
            e.int(pc_key, "totpoint", i64::try_from(count).unwrap_or(0))?;
            e.ptr(pc_key, "attribute_storage.dna_attributes", 0)?;
            e.int(pc_key, "attribute_storage.dna_attributes_num", 0)?;
            if old_table != 0 {
                let k = Key::data(pc_old, old_table);
                if e.bytes(k).is_ok() {
                    e.delete(k)?;
                }
            }
            let mut deleted = HashSet::new();
            for old in old_blocks {
                if deleted.insert(old) {
                    let k = Key::data(pc_old, old);
                    if e.bytes(k).is_ok() {
                        e.delete(k)?;
                    }
                }
            }
            if !encoded.is_empty() {
                let header = e.file.header();
                let dna = e.file.dna();
                let pointer = header.pointer_size;
                let (attr_size, _) = struct_layout_of(dna, "Attribute", "name")?;
                let name_off = sized_field(dna, "Attribute", "name", pointer)?;
                let data_type_off = sized_field(dna, "Attribute", "data_type", 2)?;
                let domain_off = sized_field(dna, "Attribute", "domain", 1)?;
                let storage_off = sized_field(dna, "Attribute", "storage_type", 1)?;
                let data_off = sized_field(dna, "Attribute", "data", pointer)?;
                let (arr_size, _) = struct_layout_of(dna, "AttributeArray", "data")?;
                let arr_data_off = sized_field(dna, "AttributeArray", "data", pointer)?;
                let arr_size_off = sized_field(dna, "AttributeArray", "size", 8)?;
                let arr_single_off = sized_field(dna, "AttributeArray", "is_single", 1)?;

                let mut entries: Vec<(u64, MeshAttributeType, u64)> =
                    Vec::with_capacity(encoded.len());
                for (name, ty, payload) in encoded {
                    let values_old = if payload.is_empty() {
                        0
                    } else {
                        e.raw_owned(pc_old, payload)?.old
                    };
                    let arr_key = e.add(pc_old, "AttributeArray", 1)?;
                    {
                        let bytes = e.bytes_mut(arr_key)?;
                        if bytes.len() < arr_size {
                            return Err(ShimError::value("truncated AttributeArray"));
                        }
                        put_ptr(
                            header.endian,
                            pointer,
                            &mut bytes[arr_data_off..],
                            values_old,
                        )?;
                        put_i64(
                            header.endian,
                            &mut bytes[arr_size_off..],
                            i64::try_from(count)
                                .map_err(|_| ShimError::range("attribute too large"))?,
                        );
                        bytes[arr_single_off] = 0;
                    }
                    let mut name_bytes = name.as_bytes().to_vec();
                    name_bytes.push(0);
                    let name_key = e.raw(pc_old, &name_bytes)?;
                    entries.push((name_key.old, ty, arr_key.old));
                }
                let table = e.add(pc_old, "Attribute", entries.len())?;
                {
                    let bytes = e.bytes_mut(table)?;
                    let total = entries
                        .len()
                        .checked_mul(attr_size)
                        .ok_or_else(|| ShimError::range("attribute table too large"))?;
                    if bytes.len() < total {
                        return Err(ShimError::value("truncated Attribute table"));
                    }
                    bytes[..total].fill(0);
                    for (idx, &(name_old, ty, arr_old)) in entries.iter().enumerate() {
                        let base = idx * attr_size;
                        let record = &mut bytes[base..base + attr_size];
                        put_ptr(header.endian, pointer, &mut record[name_off..], name_old)?;
                        put_i16(
                            header.endian,
                            &mut record[data_type_off..],
                            i16::try_from(ty.code()).map_err(|_| {
                                ShimError::range("attribute data type out of range")
                            })?,
                        );
                        record[domain_off] = MeshAttributeDomain::Point.code() as u8;
                        record[storage_off] = 0;
                        put_ptr(header.endian, pointer, &mut record[data_off..], arr_old)?;
                    }
                }
                e.ptr(pc_key, "attribute_storage.dna_attributes", table.old)?;
                e.int(
                    pc_key,
                    "attribute_storage.dna_attributes_num",
                    i64::try_from(entries.len())
                        .map_err(|_| ShimError::range("too many attributes"))?,
                )?;
            }
            Ok(())
        })
    }

    /// Replace all points and POINT attributes on a native `PointCloud` with
    /// finite positions and non-negative radii.
    pub fn pointcloud_upload_points(
        &mut self,
        h: Handle,
        positions: &[[f32; 3]],
        radii: &[f32],
    ) -> Result<()> {
        if positions.len() != radii.len() {
            return Err(ShimError::value(format!(
                "point cloud radius count {} does not match point count {}",
                radii.len(),
                positions.len()
            )));
        }
        if positions.len() > i32::MAX as usize {
            return Err(ShimError::range("point cloud exceeds Blender point limit"));
        }
        if !floats_finite(positions.as_flattened()) {
            return Err(ShimError::value("non-finite point position"));
        }
        if !floats_finite_non_negative(radii) {
            return Err(ShimError::value(
                "point radius must be finite and non-negative",
            ));
        }
        self.pointcloud_upload_impl(h, positions, &[], &[("radius", radii)], None, true)
    }

    /// Set or replace one POINT-domain attribute on a native `PointCloud`
    /// datablock or `POINTCLOUD` object, preserving every other attribute.
    pub fn pointcloud_set_attribute(
        &mut self,
        h: Handle,
        name: &str,
        ty: MeshAttributeType,
        values: MeshAttributeValues<'_>,
    ) -> Result<()> {
        if name.is_empty() || name.contains('\0') {
            return Err(ShimError::value("expected a point attribute name"));
        }
        if name.starts_with(".baku_inst_") {
            return Err(ShimError::value(
                "point attribute name is reserved for bulk instancing",
            ));
        }
        if name == "position" && ty != MeshAttributeType::FloatVector {
            return Err(ShimError::value(
                "point attribute 'position' must be FLOAT_VECTOR",
            ));
        }
        if name == "radius" && ty != MeshAttributeType::Float {
            return Err(ShimError::value("point attribute 'radius' must be FLOAT"));
        }
        let (pc_old, endian, count) = {
            let (pc_old, endian) = self.pointcloud_old(h)?;
            let pc = self.value(self.handle(Key::id(pc_old))?)?;
            let count = usize::try_from(pc.int("totpoint").max(0))
                .map_err(|_| ShimError::invalid("invalid PointCloud totpoint"))?;
            (pc_old, endian, count)
        };
        let expected = count
            .checked_mul(ty.width())
            .ok_or_else(|| ShimError::range("point attribute buffer too large"))?;
        let got = match values {
            MeshAttributeValues::Floats(values) => {
                if !floats_finite(values) {
                    return Err(ShimError::value("non-finite float in buffer"));
                }
                if name == "radius" && !floats_non_negative(values) {
                    return Err(ShimError::value("point radius must be non-negative"));
                }
                values.len()
            }
            MeshAttributeValues::Ints(values) => values.len(),
            MeshAttributeValues::Bytes(values) => values.len(),
        };
        if got != expected {
            return Err(ShimError::value(format!(
                "expected {expected} values, got {got}"
            )));
        }
        let payload = encode_attribute_prevalidated(ty, values, count, endian)?;
        if count == 0 {
            return Ok(());
        }
        self.writable(h)?;
        let pc_handle = self.handle(Key::id(pc_old))?;
        self.writable(pc_handle)?;
        let name_owned = name.to_owned();
        self.edit(move |e| pointcloud_upsert_attr(e, pc_old, &name_owned, ty, count, payload))
    }

    /// Write an instance cloud's local transforms into a native `PointCloud`
    /// using the packed BAINST01 wire layout, storing its prototype names as bytes.
    pub fn instance_cloud_upload(
        &mut self,
        h: Handle,
        proto_object_name: &str,
        proto_mesh_name: Option<&str>,
        transforms: &[[f32; 12]],
    ) -> Result<()> {
        if proto_object_name.is_empty() || proto_object_name.contains('\0') {
            return Err(ShimError::value("expected a prototype object name"));
        }
        if let Some(name) = proto_mesh_name
            && (name.is_empty() || name.contains('\0'))
        {
            return Err(ShimError::value("expected a prototype mesh name"));
        }
        let count = transforms.len();
        if count > i32::MAX as usize {
            return Err(ShimError::range(
                "instance cloud exceeds Blender instance limit",
            ));
        }
        if !floats_finite(transforms.as_flattened()) {
            return Err(ShimError::value("non-finite instance transform"));
        }
        let (pc_old, endian) = self.pointcloud_old(h)?;
        let mut encoded: Vec<(String, MeshAttributeType, Vec<u8>)> = Vec::new();
        if count > 0 {
            let bytes = count
                .checked_mul(12)
                .ok_or_else(|| ShimError::range("instance cloud too large"))?;
            let mut position = vec![0u8; bytes];
            let mut x_axis = vec![0u8; bytes];
            let mut y_axis = vec![0u8; bytes];
            let mut z_axis = vec![0u8; bytes];
            pack_instance_axis(transforms, [3, 7, 11], endian, &mut position);
            pack_instance_axis(transforms, [0, 4, 8], endian, &mut x_axis);
            pack_instance_axis(transforms, [1, 5, 9], endian, &mut y_axis);
            pack_instance_axis(transforms, [2, 6, 10], endian, &mut z_axis);
            encoded.push((
                "position".to_owned(),
                MeshAttributeType::FloatVector,
                position,
            ));
            encoded.push((
                ".baku_inst_x".to_owned(),
                MeshAttributeType::FloatVector,
                x_axis,
            ));
            encoded.push((
                ".baku_inst_y".to_owned(),
                MeshAttributeType::FloatVector,
                y_axis,
            ));
            encoded.push((
                ".baku_inst_z".to_owned(),
                MeshAttributeType::FloatVector,
                z_axis,
            ));
        }
        self.pointcloud_replace_attrs(h, pc_old, count, encoded)?;
        let pc_handle = self.handle(Key::id(pc_old))?;
        self.idprop_set_bytes(
            pc_handle,
            Self::INSTANCE_PROTO_PROP,
            proto_object_name.as_bytes(),
        )?;
        if let Some(name) = proto_mesh_name {
            self.idprop_set_bytes(pc_handle, Self::INSTANCE_MESH_PROP, name.as_bytes())?;
        } else if self
            .idprop_keys(pc_handle)
            .is_ok_and(|keys| keys.iter().any(|key| key == Self::INSTANCE_MESH_PROP))
        {
            self.idprop_remove(pc_handle, Self::INSTANCE_MESH_PROP)?;
        }
        Ok(())
    }

    /// Whether `h` is a PointCloud (or POINTCLOUD object) carrying the bulk
    /// instance prototype property.
    pub fn is_instance_cloud(&self, h: Handle) -> bool {
        let Ok((pc_old, _)) = self.pointcloud_old(h) else {
            return false;
        };
        let Ok(pc_handle) = self.handle(Key::id(pc_old)) else {
            return false;
        };
        self.idprop_keys(pc_handle)
            .is_ok_and(|keys| keys.iter().any(|key| key == Self::INSTANCE_PROTO_PROP))
    }

    /// Vertex group names on a mesh/object, in group-index order.
    /// Replace all per-vertex group weights on `mesh` (resized to `weights.len()`),
    /// preserving the existing `vertex_group_names` list.
    pub(super) fn replace_mesh_weights(
        &mut self,
        mesh: Handle,
        weights: &[Vec<(u32, f32)>],
    ) -> Result<()> {
        let mesh_old = mesh.old();
        let (cleanup, layer) = {
            let value = self.value(mesh)?;
            let old_verts = value.int("verts_num").max(value.int("totvert")).max(0) as usize;
            dvert_cleanup_and_layer(value, old_verts)?
        };
        let owned = weights.to_vec();
        self.edit(move |e| rebuild_weights(e, mesh_old, &owned, &cleanup, layer))
    }

    pub fn mesh_vertex_group_names(&self, h: Handle) -> Result<Vec<String>> {
        let (mesh, object) = self.mesh_and_object(h)?;
        Ok(group_names(mesh, object).0)
    }

    /// One weight per vertex for `group`, 0 where unassigned.
    pub fn vertex_group_weights(
        &self,
        h: Handle,
        group: &str,
        vertices: usize,
    ) -> Result<Vec<f32>> {
        let (mesh, object) = self.mesh_and_object(h)?;
        let counts = mesh_counts(mesh)?;
        read_group_weights(mesh, object, group, vertices, counts.verts)
    }

    /// All vertices' weights for one group.
    pub fn mesh_vertex_group_weights(&self, h: Handle, group: &str) -> Result<Vec<f32>> {
        let (mesh, object) = self.mesh_and_object(h)?;
        let counts = mesh_counts(mesh)?;
        read_group_weights(mesh, object, group, counts.verts, counts.verts)
    }

    /// Assign/replace weights, creating the group when missing. Returns how
    /// many of the given vertices hold the group afterwards.
    /// Assign weights for multiple vertex groups in ONE `Edit` pass (replace mode).
    /// Used by skinned asset importers to bind dozens of bones without O(B * V) rewrites.
    pub fn vertex_groups_assign_batch(
        &mut self,
        h: Handle,
        groups: &[(String, Vec<i32>, Vec<f32>)],
    ) -> Result<()> {
        if groups.is_empty() {
            return Ok(());
        }
        let mesh_old;
        let nverts;
        let placement;
        let object_old;
        let mut new_groups: Vec<String> = Vec::new();
        let mut all_weights;
        let cleanup;
        let layer;
        {
            let (mesh, object) = self.mesh_and_object(h)?;
            mesh_old = mesh.old();
            let counts = mesh_counts(mesh)?;
            nverts = counts.verts;
            let (mut names, placement_local, object_old_local) = group_names(mesh, object);
            if matches!(placement_local, Placement::ObjectDefbase) && object_old_local.is_none() {
                return Err(ShimError::invalid(
                    "object vertex group list requires an object handle",
                ));
            }
            placement = placement_local;
            object_old = object_old_local;
            let extracted = extracted_mesh(mesh)?;
            all_weights = extracted.weights;
            if all_weights.len() < nverts {
                all_weights.resize_with(nverts, Vec::new);
            } else if all_weights.len() > nverts {
                all_weights.truncate(nverts);
            }
            for (group, indices, weights) in groups {
                if group.is_empty() || group.len() > 63 || group.contains('\0') {
                    return Err(ShimError::value(
                        "expected a vertex group name of 1..63 bytes without NUL",
                    ));
                }
                if indices.len() != weights.len() {
                    return Err(ShimError::value("weights must match indices"));
                }
                let gidx = match names.iter().position(|n| n == group) {
                    Some(i) => i,
                    None => {
                        let i = names.len();
                        names.push(group.clone());
                        new_groups.push(group.clone());
                        i
                    }
                };
                let gidx =
                    u32::try_from(gidx).map_err(|_| ShimError::range("too many vertex groups"))?;
                for (&index, &weight) in indices.iter().zip(weights.iter()) {
                    if !weight.is_finite() || !(0.0..=1.0).contains(&weight) {
                        return Err(ShimError::range(
                            "vertex weights must be finite and in [0, 1]",
                        ));
                    }
                    let Ok(vi) = usize::try_from(index) else {
                        return Err(ShimError::range(format!(
                            "vertex index {index} out of range 0..{nverts}"
                        )));
                    };
                    if vi >= nverts {
                        return Err(ShimError::range(format!(
                            "vertex index {index} out of range 0..{nverts}"
                        )));
                    }
                    set_weight(&mut all_weights[vi], gidx, weight);
                }
            }
            let (cleanup_local, layer_local) = dvert_cleanup_and_layer(mesh, nverts)?;
            cleanup = cleanup_local;
            layer = layer_local;
        }
        self.writable(h)?;
        let mesh_handle = self.handle(Key::id(mesh_old))?;
        self.writable(mesh_handle)?;
        self.edit(|e| {
            for group in &new_groups {
                match placement {
                    Placement::MeshNames => {
                        add_group(e, mesh_old, "vertex_group_names", group)?;
                    }
                    Placement::MeshDefbase => {
                        add_group(e, mesh_old, "defbase", group)?;
                    }
                    Placement::ObjectDefbase => {
                        let owner = object_old.ok_or_else(|| {
                            ShimError::invalid("missing object for defbase group")
                        })?;
                        add_group(e, owner, "defbase", group)?;
                    }
                }
            }
            rebuild_weights(e, mesh_old, &all_weights, &cleanup, layer)?;
            Ok(())
        })?;
        Ok(())
    }

    pub fn vertex_group_assign(
        &mut self,
        h: Handle,
        group: &str,
        indices: &[i32],
        weights: &[f32],
        mode: i32,
    ) -> Result<i32> {
        if group.is_empty() || group.len() > 63 || group.contains('\0') {
            return Err(ShimError::value(
                "expected a vertex group name of 1..63 bytes without NUL",
            ));
        }
        if !matches!(mode, 0..=2) {
            return Err(ShimError::value(
                "mode must be 0 (replace), 1 (add) or 2 (subtract)",
            ));
        }
        if weights
            .iter()
            .any(|w| !w.is_finite() || *w < 0.0 || *w > 1.0)
        {
            return Err(ShimError::range(
                "vertex weights must be finite and in [0, 1]",
            ));
        }
        let mesh_old;
        let nverts;
        let needs_create;
        let placement;
        let object_old;
        let mut all_weights;
        let cleanup;
        let layer;
        let assigned;
        {
            let (mesh, object) = self.mesh_and_object(h)?;
            mesh_old = mesh.old();
            let counts = mesh_counts(mesh)?;
            nverts = counts.verts;
            let updates: Vec<(usize, f32)> = if indices.is_empty() {
                if weights.len() != nverts {
                    return Err(ShimError::value(format!(
                        "expected {nverts} weights (one per vertex), got {}",
                        weights.len()
                    )));
                }
                weights.iter().enumerate().map(|(i, &w)| (i, w)).collect()
            } else {
                if weights.is_empty() || (weights.len() != 1 && weights.len() != indices.len()) {
                    return Err(ShimError::value(
                        "weights must match indices, or be one scalar weight",
                    ));
                }
                let mut updates = Vec::with_capacity(indices.len());
                for (j, &index) in indices.iter().enumerate() {
                    if index < 0 || index as usize >= nverts {
                        return Err(ShimError::range(format!(
                            "vertex index {index} out of range 0..{nverts}"
                        )));
                    }
                    let weight = if weights.len() == 1 {
                        weights[0]
                    } else {
                        weights[j]
                    };
                    updates.push((index as usize, weight));
                }
                updates
            };
            let (names, placement_local, object_old_local) = group_names(mesh, object);
            if matches!(placement_local, Placement::ObjectDefbase) && object_old_local.is_none() {
                return Err(ShimError::invalid(
                    "object vertex group list requires an object handle",
                ));
            }
            placement = placement_local;
            object_old = object_old_local;
            let group_index = match names.iter().position(|name| name == group) {
                Some(index) => index,
                None => names.len(),
            };
            needs_create = group_index == names.len();
            let gidx = u32::try_from(group_index)
                .map_err(|_| ShimError::range("too many vertex groups"))?;
            let extracted = extracted_mesh(mesh)?;
            all_weights = extracted.weights;
            if all_weights.len() < nverts {
                all_weights.resize_with(nverts, Vec::new);
            } else if all_weights.len() > nverts {
                all_weights.truncate(nverts);
            }
            let mut touched: HashSet<usize> = HashSet::new();
            for (vertex, weight) in updates {
                let entries = &mut all_weights[vertex];
                let current = entries
                    .iter()
                    .find(|(nr, _)| *nr == gidx)
                    .map_or(0.0, |(_, weight)| *weight);
                let next = match mode {
                    0 => weight,
                    1 => current + weight,
                    _ => current - weight,
                }
                .clamp(0.0, 1.0);
                set_weight(entries, gidx, next);
                touched.insert(vertex);
            }
            assigned = touched
                .iter()
                .filter(|&&vertex| {
                    all_weights[vertex]
                        .iter()
                        .any(|(nr, weight)| *nr == gidx && *weight > 0.0)
                })
                .count() as i32;
            let (cleanup_local, layer_local) = dvert_cleanup_and_layer(mesh, nverts)?;
            cleanup = cleanup_local;
            layer = layer_local;
        }
        self.writable(h)?;
        let mesh_handle = self.handle(Key::id(mesh_old))?;
        self.writable(mesh_handle)?;
        self.check_driven(h, &format!("vertex_groups.{group}.weights"))?;
        self.edit(|e| {
            if needs_create {
                match placement {
                    Placement::MeshNames => {
                        add_group(e, mesh_old, "vertex_group_names", group)?;
                    }
                    Placement::MeshDefbase => {
                        add_group(e, mesh_old, "defbase", group)?;
                    }
                    Placement::ObjectDefbase => {
                        let owner = object_old.ok_or_else(|| {
                            ShimError::invalid("missing object for defbase group")
                        })?;
                        add_group(e, owner, "defbase", group)?;
                    }
                }
            }
            rebuild_weights(e, mesh_old, &all_weights, &cleanup, layer)?;
            Ok(())
        })?;
        Ok(assigned)
    }
}
fn set_weight(entries: &mut Vec<(u32, f32)>, group: u32, value: f32) {
    if let Some(position) = entries.iter().position(|(nr, _)| *nr == group) {
        if value > 0.0 {
            entries[position].1 = value;
        } else {
            entries.remove(position);
        }
    } else if value > 0.0 {
        entries.push((group, value));
    }
}

impl NativeEngine {
    fn mesh_and_object(&self, h: Handle) -> Result<(Value<'_>, Option<Value<'_>>)> {
        let value = self.value(h)?;
        match value.ty() {
            "Mesh" => Ok((value, None)),
            "Object" => {
                let mesh = value
                    .follow("data")
                    .filter(|mesh| mesh.ty() == "Mesh")
                    .ok_or_else(|| ShimError::invalid("object has no mesh data"))?;
                Ok((mesh, Some(value)))
            }
            ty => Err(ShimError::invalid(format!(
                "expected a Mesh or Object handle, got {ty}"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dom::{Kind, ResetSpec};

    fn cube() -> Result<NativeEngine> {
        let bytes = ResetSpec {
            factory: true,
            ..Default::default()
        }
        .encode()?;
        NativeEngine::from_bytes(&bytes)
    }

    #[test]
    fn cube_geometry_collections_round_trip() -> Result<()> {
        let mut engine = cube()?;
        let mesh = engine.find(Kind::Mesh, "Cube")?;
        assert_eq!(
            engine.foreach_get_floats(mesh, "vertices", "co", 3)?.len(),
            24
        );
        let co = engine.foreach_get_floats(mesh, "vertices", "co", 3)?;
        assert_eq!(&co[..3], &[-1.0_f32, -1.0, -1.0][..]);
        let normals = engine.foreach_get_floats(mesh, "vertices", "normal", 3)?;
        assert_eq!(normals.len(), 24);
        for n in normals.as_chunks::<3>().0 {
            let length = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((length - 1.0).abs() < 1e-5);
        }
        let corners = engine.foreach_get_ints(mesh, "loops", "vertex_index", 1)?;
        assert_eq!(&corners[..4], &[0, 2, 3, 1]);
        let sizes = engine.foreach_get_ints(mesh, "polygons", "loop_total", 1)?;
        assert_eq!(sizes, vec![4, 4, 4, 4, 4, 4]);
        let starts = engine.foreach_get_ints(mesh, "polygons", "loop_start", 1)?;
        assert_eq!(starts, vec![0, 4, 8, 12, 16, 20]);
        let uv = engine.foreach_get_floats(mesh, "uv_layers", "vector", 2)?;
        assert_eq!(uv.len(), 48);
        assert_eq!(&uv[..2], &[0.0_f32, 0.0][..]);

        let shifted: Vec<f32> = co.iter().map(|v| *v + 1.0).collect();
        engine.foreach_set_floats(mesh, "vertices", "co", &shifted)?;
        assert_eq!(
            engine.foreach_get_floats(mesh, "vertices", "co", 3)?,
            shifted
        );
        let shifted_uv: Vec<f32> = uv.iter().map(|v| *v + 0.25).collect();
        engine.foreach_set_floats(mesh, "uv_layers", "vector", &shifted_uv)?;
        assert_eq!(
            engine.foreach_get_floats(mesh, "uv_layers", "vector", 2)?,
            shifted_uv
        );
        engine.foreach_set_ints(mesh, "loops", "vertex_index", &corners)?;
        assert_eq!(
            engine.foreach_get_ints(mesh, "loops", "vertex_index", 1)?,
            corners
        );
        let material = vec![0, 1, 0, 1, 0, 1];
        engine.foreach_set_ints(mesh, "polygons", "material_index", &material)?;
        assert_eq!(
            engine.foreach_get_ints(mesh, "polygons", "material_index", 1)?,
            material
        );
        let normals = [0.0, 0.0, 1.0].repeat(8);
        engine.foreach_set_floats(mesh, "vertices", "normal", &normals)?;
        assert_eq!(
            engine.foreach_get_floats(mesh, "vertices", "normal", 3)?,
            normals
        );
        let saved = engine.exact_save().to_vec();
        let reopened = NativeEngine::from_bytes(&saved)?;
        let reopened_mesh = reopened.find(Kind::Mesh, "Cube")?;
        assert_eq!(
            reopened.foreach_get_floats(reopened_mesh, "vertices", "co", 3)?,
            shifted
        );
        assert_eq!(
            reopened.foreach_get_floats(reopened_mesh, "uv_layers", "vector", 2)?,
            shifted_uv
        );
        assert_eq!(
            reopened.foreach_get_floats(reopened_mesh, "vertices", "normal", 3)?,
            normals
        );
        assert!(
            engine
                .foreach_set_ints(mesh, "polygons", "loop_total", &sizes)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn vertices_group_weights_assign_and_round_trip() -> Result<()> {
        let mut engine = cube()?;
        let object = engine.find(Kind::Object, "Cube")?;
        let dense: Vec<f32> = (1..=8).map(|i| i as f32 / 8.0).collect();
        assert_eq!(
            engine.vertex_group_assign(object, "dense", &[], &dense, 0)?,
            8
        );
        let got = engine.vertex_group_weights(object, "dense", 8)?;
        for (a, b) in got.iter().zip(&dense) {
            assert!((a - b).abs() < 1e-7);
        }
        assert_eq!(
            engine.vertex_group_assign(object, "sparse", &[1, 3], &[0.75], 0)?,
            2
        );
        assert_eq!(
            engine.vertex_group_weights(object, "sparse", 8)?,
            vec![0.0, 0.75, 0.0, 0.75, 0.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(
            engine.vertex_group_assign(object, "dense", &[], &[0.25; 8], 1)?,
            8
        );
        let added = engine.vertex_group_weights(object, "dense", 8)?;
        for (i, value) in added.iter().enumerate() {
            let expected = (dense[i] + 0.25).min(1.0);
            assert!(
                (value - expected).abs() < 1e-7,
                "{i}: {value} != {expected}"
            );
        }
        assert_eq!(
            engine.vertex_group_assign(object, "dense", &[0], &[0.0], 0)?,
            0
        );
        let after = engine.vertex_group_weights(object, "dense", 8)?;
        assert_eq!(after[0], 0.0);
        assert_eq!(after[1], added[1]);
        let mesh = engine.find(Kind::Mesh, "Cube")?;
        assert_eq!(
            engine.mesh_vertex_group_names(mesh)?,
            vec!["dense".to_string(), "sparse".to_string()]
        );
        let dense_again = engine.foreach_get_floats(object, "vertex_groups.dense", "weights", 1)?;
        assert_eq!(dense_again, after);
        let sparse_again = engine.foreach_get_floats(mesh, "vertex_groups.sparse", "weights", 1)?;
        assert_eq!(sparse_again, vec![0.0, 0.75, 0.0, 0.75, 0.0, 0.0, 0.0, 0.0]);
        engine.foreach_set_floats(object, "vertex_groups.dense", "weights", &dense)?;
        assert_eq!(engine.vertex_group_weights(mesh, "dense", 8)?, dense);
        let saved = engine.exact_save().to_vec();
        let reopened = NativeEngine::from_bytes(&saved)?;
        let reopened_obj = reopened.find(Kind::Object, "Cube")?;
        assert_eq!(
            reopened.mesh_vertex_group_names(reopened_obj)?,
            vec!["dense".to_string(), "sparse".to_string()]
        );
        assert_eq!(
            reopened.vertex_group_weights(reopened_obj, "dense", 8)?,
            dense
        );
        assert!(
            reopened
                .vertex_group_weights(reopened_obj, "missing", 8)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn created_uv_attribute_owns_distinct_name_blocks() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        engine.mesh_upload(
            "Tri",
            &[0., 0., 0., 1., 0., 0., 0., 1., 0.],
            &[0, 1, 2],
            &[3],
            true,
        )?;
        let object = engine.find(Kind::Object, "Tri")?;
        engine.foreach_set_floats(object, "uv_layers", "vector", &[0., 0., 1., 0., 0., 1.])?;
        let mesh = engine.find(Kind::Mesh, "Tri")?;
        let value = engine.value(mesh)?;
        let attr = value
            .array("attribute_storage.dna_attributes")
            .find(|attr| attr.string("name") == "UVMap")
            .ok_or_else(|| ShimError::missing("UVMap"))?;
        let name = attr.ptr("name");
        let active = value.ptr("active_uv_map_attribute");
        let default = value.ptr("default_uv_map_attribute");
        assert_ne!(active, 0);
        assert_ne!(default, 0);
        assert_ne!(name, active);
        assert_ne!(name, default);
        assert_ne!(active, default);
        Ok(())
    }

    #[test]
    fn vertex_weights_live_in_vdata_layer() -> Result<()> {
        let mut engine = cube()?;
        let object = engine.find(Kind::Object, "Cube")?;
        engine.vertex_group_assign(object, "Bone", &[], &[0.5_f32; 8], 0)?;
        let mesh = engine.find(Kind::Mesh, "Cube")?;
        let value = engine.value(mesh)?;
        assert!(value.field("attribute_storage").is_some());
        assert_eq!(value.ptr("dvert"), 0);
        assert_eq!(value.int("vdata.totlayer"), 1);
        let layer = value
            .array("vdata.layers")
            .next()
            .ok_or_else(|| ShimError::missing("CustomData layer"))?;
        assert_eq!(layer.int("type"), CD_MDEFORMVERT);
        assert_ne!(layer.ptr("data"), 0);
        assert_eq!(layer.ptr("sharing_info"), 0);
        let data_old = layer.ptr("data");
        engine.vertex_group_assign(object, "Bone", &[], &[0.25_f32; 8], 0)?;
        let value = engine.value(mesh)?;
        assert_eq!(value.ptr("dvert"), 0);
        assert_eq!(value.int("vdata.totlayer"), 1);
        let layer = value
            .array("vdata.layers")
            .next()
            .ok_or_else(|| ShimError::missing("CustomData layer"))?;
        assert_ne!(layer.ptr("data"), 0);
        assert_ne!(layer.ptr("data"), data_old);
        assert_eq!(layer.ptr("sharing_info"), 0);
        assert!(value.block(data_old).is_none());
        assert_eq!(
            engine.vertex_group_weights(object, "Bone", 8)?,
            vec![0.25; 8]
        );
        Ok(())
    }

    fn geometry_blend() -> Result<NativeEngine> {
        NativeEngine::from_bytes(include_bytes!("../../../../blood/ba-blend/testdata/geometry.blend"))
    }

    #[test]
    fn single_value_attributes_read_by_domain_count() -> Result<()> {
        let engine = geometry_blend()?;
        let mesh = engine.find(Kind::Mesh, "Cube")?;
        let smooth = engine.foreach_get_ints(mesh, "polygons", "use_smooth", 1)?;
        assert_eq!(smooth.len(), 6);
        let sharp = engine.foreach_get_ints(mesh, "attributes", "sharp_face", 1)?;
        assert_eq!(sharp.len(), 6);
        for &value in &sharp {
            assert_eq!(value, sharp[0]);
        }
        for (i, &s) in smooth.iter().enumerate() {
            assert_eq!(s, i32::from(sharp[i] == 0));
        }
        Ok(())
    }

    #[test]
    fn single_value_attribute_promotes_on_non_uniform_write() -> Result<()> {
        let mut engine = geometry_blend()?;
        let mesh = engine.find(Kind::Mesh, "Cube")?;
        let old = engine.value(mesh)?;
        let attr = old
            .array("attribute_storage.dna_attributes")
            .find(|attr| attr.string("name") == "sharp_face")
            .ok_or_else(|| ShimError::missing("sharp_face"))?;
        assert_eq!(attr.int("storage_type"), 1);
        let old_storage = attr.ptr("data");
        let old_values = attr
            .follow("data")
            .map(|single| single.ptr("data"))
            .unwrap_or(0);
        assert_ne!(old_values, 0);
        let values = [1, 1, 1, 0, 0, 0];
        engine.foreach_set_ints(mesh, "polygons", "use_smooth", &values)?;
        assert_eq!(
            engine.foreach_get_ints(mesh, "polygons", "use_smooth", 1)?,
            values
        );
        assert_eq!(
            engine.foreach_get_ints(mesh, "attributes", "sharp_face", 1)?,
            vec![0, 0, 0, 1, 1, 1]
        );
        let stored = engine.value(mesh)?;
        let attr = stored
            .array("attribute_storage.dna_attributes")
            .find(|attr| attr.string("name") == "sharp_face")
            .ok_or_else(|| ShimError::missing("sharp_face"))?;
        assert_eq!(attr.int("storage_type"), 0);
        let array = attr
            .follow("data")
            .ok_or_else(|| ShimError::missing("AttributeArray"))?;
        assert_eq!(array.ty(), "AttributeArray");
        assert_eq!(array.int("size"), 6);
        assert_eq!(array.int("is_single"), 0);
        assert_eq!(array.ptr("sharing_info"), 0);
        assert!(stored.block(old_storage).is_none());
        assert!(stored.block(old_values).is_none());
        let saved = engine.exact_save().to_vec();
        let reopened = NativeEngine::from_bytes(&saved)?;
        let reopened_mesh = reopened.find(Kind::Mesh, "Cube")?;
        assert_eq!(
            reopened.foreach_get_ints(reopened_mesh, "polygons", "use_smooth", 1)?,
            values
        );
        Ok(())
    }

    fn triangle() -> Result<(NativeEngine, Handle)> {
        let mut engine = NativeEngine::new()?;
        engine.mesh_upload(
            "Tri",
            &[0., 0., 0., 1., 0., 0., 0., 1., 0.],
            &[0, 1, 2],
            &[3],
            true,
        )?;
        let mesh = engine.find(Kind::Mesh, "Tri")?;
        Ok((engine, mesh))
    }

    fn attribute_names(engine: &NativeEngine, mesh: Handle) -> Result<Vec<String>> {
        let value = engine.value(mesh)?;
        let count = value.int("attribute_storage.dna_attributes_num") as usize;
        Ok(value
            .array("attribute_storage.dna_attributes")
            .take(count)
            .map(|attr| attr.string("name").to_string())
            .collect())
    }

    #[test]
    fn a_color_attribute_is_created_and_becomes_active() -> Result<()> {
        let (mut engine, mesh) = triangle()?;
        let before = attribute_names(&engine, mesh)?;
        let red = [1., 0., 0., 1., 0., 1., 0., 0.5, 0., 0., 1., 0.25];
        engine.mesh_attribute_set(
            mesh,
            "Color",
            MeshAttributeDomain::Point,
            MeshAttributeType::FloatColor,
            MeshAttributeValues::Floats(&red),
        )?;
        let corner = [0.25_f32; 12];
        engine.mesh_attribute_set(
            mesh,
            "Paint",
            MeshAttributeDomain::Corner,
            MeshAttributeType::FloatColor,
            MeshAttributeValues::Floats(&corner),
        )?;
        let names = attribute_names(&engine, mesh)?;
        assert_eq!(names.len(), before.len() + 2);
        assert_eq!(names[..before.len()], before[..]);
        assert_eq!(names[before.len()..], ["Color", "Paint"]);
        for engine in [&engine, &NativeEngine::from_bytes(engine.exact_save())?] {
            let mesh = engine.find(Kind::Mesh, "Tri")?;
            assert_eq!(
                engine.foreach_get_floats(mesh, "color_attributes", "Color", 4)?,
                red
            );
            assert_eq!(
                engine.foreach_get_floats(mesh, "attributes", "Paint.color", 4)?,
                corner
            );
            let value = engine.value(mesh)?;
            assert_eq!(value.string("active_color_attribute"), "Color");
            assert_eq!(value.string("default_color_attribute"), "Color");
            let active = value.ptr("active_color_attribute");
            let default = value.ptr("default_color_attribute");
            let name = value
                .array("attribute_storage.dna_attributes")
                .find(|attr| attr.string("name") == "Color")
                .map(|attr| attr.ptr("name"));
            assert_ne!(active, default);
            assert_ne!(Some(active), name);
            assert_ne!(Some(default), name);
            // The geometry reads as before.
            assert_eq!(engine.mesh_read(mesh)?.positions.len(), 3);
        }
        Ok(())
    }

    #[test]
    fn generic_attributes_store_each_domain_and_type() -> Result<()> {
        let (mut engine, mesh) = triangle()?;
        use MeshAttributeDomain::{Corner, Edge, Face, Point};
        use MeshAttributeType as Type;
        let floats: [f32; 12] = [0.5, 1., 1.5, 2., 2.5, 3., 3.5, 4., 4.5, 5., 5.5, 6.];
        for (name, domain, ty, count) in [
            ("weight", Point, Type::Float, 3),
            ("flow", Point, Type::Float2, 3),
            ("dir", Corner, Type::FloatVector, 3),
            ("tint", Face, Type::FloatColor, 1),
            ("spin", Point, Type::Quaternion, 3),
            ("crease", Edge, Type::Float, 3),
        ] {
            let values = &floats[..count * ty.width()];
            engine.mesh_attribute_set(
                mesh,
                name,
                domain,
                ty,
                MeshAttributeValues::Floats(values),
            )?;
            assert_eq!(
                engine.foreach_get_floats(mesh, "attributes", name, ty.width())?,
                values,
                "{name}"
            );
        }
        for (name, domain, ty, values, stored) in [
            ("region", Point, Type::Int, [7, -2, 9], [7, -2, 9]),
            ("corner_id", Corner, Type::Int, [1, 2, 3], [1, 2, 3]),
            ("picked", Point, Type::Bool, [0, 5, -1], [0, 1, 1]),
        ] {
            engine.mesh_attribute_set(
                mesh,
                name,
                domain,
                ty,
                MeshAttributeValues::Ints(&values),
            )?;
            assert_eq!(
                engine.foreach_get_ints(mesh, "attributes", name, 1)?,
                stored,
                "{name}"
            );
        }
        engine.mesh_attribute_set(
            mesh,
            "face_id",
            Face,
            Type::Int,
            MeshAttributeValues::Ints(&[42]),
        )?;
        assert_eq!(
            engine.foreach_get_ints(mesh, "attributes", "face_id", 1)?,
            [42]
        );
        // A face colour is no colour attribute, and a FLOAT2 on points is no UV map.
        let value = engine.value(mesh)?;
        assert_eq!(value.ptr("active_color_attribute"), 0);
        assert_eq!(value.ptr("default_color_attribute"), 0);
        assert_eq!(value.ptr("active_uv_map_attribute"), 0);
        engine.mesh_attribute_set(
            mesh,
            "Atlas",
            Corner,
            Type::Float2,
            MeshAttributeValues::Floats(&floats[..6]),
        )?;
        let value = engine.value(mesh)?;
        assert_eq!(value.string("active_uv_map_attribute"), "Atlas");
        assert_eq!(value.string("default_uv_map_attribute"), "Atlas");
        assert_eq!(
            engine.foreach_get_floats(mesh, "uv_layers", "Atlas.uv", 2)?,
            floats[..6]
        );
        let reopened = NativeEngine::from_bytes(engine.exact_save())?;
        let mesh = reopened.find(Kind::Mesh, "Tri")?;
        assert_eq!(
            reopened.foreach_get_floats(mesh, "attributes", "spin", 4)?,
            floats
        );
        assert_eq!(
            reopened.foreach_get_ints(mesh, "attributes", "region", 1)?,
            [7, -2, 9]
        );
        Ok(())
    }

    #[test]
    fn byte_colors_store_srgb_bytes() -> Result<()> {
        let (mut engine, mesh) = triangle()?;
        let bytes = [255, 0, 128, 255, 0, 255, 0, 128, 10, 20, 30, 0];
        engine.mesh_attribute_set(
            mesh,
            "Col",
            MeshAttributeDomain::Point,
            MeshAttributeType::ByteColor,
            MeshAttributeValues::Bytes(&bytes),
        )?;
        let stored = |engine: &NativeEngine| -> Result<Vec<u8>> {
            let value = engine.value(mesh)?;
            let attr = value
                .array("attribute_storage.dna_attributes")
                .find(|attr| attr.string("name") == "Col")
                .ok_or_else(|| ShimError::missing("Col"))?;
            assert_eq!(attr.int("data_type"), DT_BYTE_COLOR);
            let info = collect_attrs(value, &mesh_counts(value)?)?
                .into_iter()
                .find(|info| info.name == "Col")
                .ok_or_else(|| ShimError::missing("Col"))?;
            Ok(local_payload(value, info.values_old)?[..12].to_vec())
        };
        assert_eq!(stored(&engine)?, bytes);
        assert_eq!(engine.value(mesh)?.string("active_color_attribute"), "Col");
        let linear = engine.foreach_get_floats(mesh, "attributes", "Col", 4)?;
        assert_eq!(linear[..2], [1.0, 0.0]);
        assert!((linear[2] - 0.2158605).abs() < 1e-5, "{}", linear[2]);
        assert!((linear[7] - 128.0 / 255.0).abs() < 1e-6);
        // Linear floats land on the same bytes.
        engine.mesh_attribute_set(
            mesh,
            "Col",
            MeshAttributeDomain::Point,
            MeshAttributeType::ByteColor,
            MeshAttributeValues::Floats(&linear),
        )?;
        assert_eq!(stored(&engine)?, bytes);
        engine.mesh_attribute_set(
            mesh,
            "Col",
            MeshAttributeDomain::Point,
            MeshAttributeType::ByteColor,
            MeshAttributeValues::Floats(&[2., -1., 0.5, 0.5, 0., 0., 0., 0., 0., 0., 0., 0.]),
        )?;
        assert_eq!(stored(&engine)?[..4], [255, 0, 188, 128]);
        Ok(())
    }

    #[test]
    fn setting_an_attribute_again_replaces_it() -> Result<()> {
        let (mut engine, mesh) = triangle()?;
        engine.mesh_attribute_set(
            mesh,
            "data",
            MeshAttributeDomain::Point,
            MeshAttributeType::Float,
            MeshAttributeValues::Floats(&[1., 2., 3.]),
        )?;
        engine.mesh_attribute_set(
            mesh,
            "other",
            MeshAttributeDomain::Point,
            MeshAttributeType::Float,
            MeshAttributeValues::Floats(&[4., 5., 6.]),
        )?;
        let names = attribute_names(&engine, mesh)?;
        let old = {
            let value = engine.value(mesh)?;
            let info = collect_attrs(value, &mesh_counts(value)?)?
                .into_iter()
                .find(|info| info.name == "data")
                .ok_or_else(|| ShimError::missing("data"))?;
            [info.data_ptr, info.values_old]
        };
        // Same shape, then another domain and type under the same name.
        engine.mesh_attribute_set(
            mesh,
            "data",
            MeshAttributeDomain::Point,
            MeshAttributeType::Float,
            MeshAttributeValues::Floats(&[7., 8., 9.]),
        )?;
        assert_eq!(
            engine.foreach_get_floats(mesh, "attributes", "data", 1)?,
            [7., 8., 9.]
        );
        let value = engine.value(mesh)?;
        assert!(old.iter().all(|&block| value.block(block).is_none()));
        engine.mesh_attribute_set(
            mesh,
            "data",
            MeshAttributeDomain::Face,
            MeshAttributeType::Int,
            MeshAttributeValues::Ints(&[11]),
        )?;
        assert_eq!(attribute_names(&engine, mesh)?, names);
        assert_eq!(
            engine.foreach_get_ints(mesh, "attributes", "data", 1)?,
            [11]
        );
        assert_eq!(
            engine.foreach_get_floats(mesh, "attributes", "other", 1)?,
            [4., 5., 6.]
        );
        // A built-in keeps its meaning: flat shading through the attribute.
        engine.mesh_attribute_set(
            mesh,
            "sharp_face",
            MeshAttributeDomain::Face,
            MeshAttributeType::Bool,
            MeshAttributeValues::Ints(&[1]),
        )?;
        assert_eq!(engine.mesh_read(mesh)?.sharp_face, [true]);
        let reopened = NativeEngine::from_bytes(engine.exact_save())?;
        let mesh = reopened.find(Kind::Mesh, "Tri")?;
        assert_eq!(attribute_names(&reopened, mesh)?, names);
        assert_eq!(
            reopened.foreach_get_ints(mesh, "attributes", "data", 1)?,
            [11]
        );
        Ok(())
    }

    #[test]
    fn refused_attributes_leave_the_document_unchanged() -> Result<()> {
        let (mut engine, mesh) = triangle()?;
        let before = engine.document().as_bytes().to_vec();
        use MeshAttributeDomain::{Corner, Edge, Face, Point};
        use MeshAttributeType as Type;
        use MeshAttributeValues::{Bytes, Floats, Ints};
        for (name, domain, ty, values) in [
            ("w", Point, Type::Float, Floats(&[1., 2.])),
            ("w", Point, Type::Float, Floats(&[1., 2., f32::NAN])),
            ("w", Point, Type::Float, Ints(&[1, 2, 3])),
            ("w", Point, Type::Int, Floats(&[1., 2., 3.])),
            ("w", Point, Type::FloatColor, Bytes(&[0; 12])),
            ("w", Point, Type::ByteColor, Bytes(&[0; 11])),
            ("w", Face, Type::FloatVector, Floats(&[1., 2.])),
            ("", Point, Type::Float, Floats(&[1., 2., 3.])),
            ("a\0b", Point, Type::Float, Floats(&[1., 2., 3.])),
            ("position", Point, Type::FloatVector, Floats(&[0.; 9])),
            (".corner_vert", Corner, Type::Int, Ints(&[0, 1, 2])),
            (".corner_edge", Corner, Type::Int, Ints(&[0, 1, 2])),
            (".edge_verts", Edge, Type::Int, Ints(&[0, 1, 2])),
            ("material_index", Point, Type::Int, Ints(&[0, 0, 0])),
            ("sharp_face", Face, Type::Float, Floats(&[1.])),
            ("sharp_edge", Edge, Type::Int, Ints(&[0, 1, 0])),
        ] {
            let error = engine.mesh_attribute_set(mesh, name, domain, ty, values);
            assert!(error.is_err(), "{name:?} {domain:?} {ty:?} was stored");
            assert_eq!(engine.document().as_bytes(), before);
        }
        let mut factory = cube()?;
        let camera = factory.find(Kind::Object, "Camera")?;
        assert!(
            factory
                .mesh_attribute_set(camera, "w", Point, Type::Float, Floats(&[]))
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn an_attribute_count_without_a_table_is_refused() -> Result<()> {
        let (engine, mesh) = triangle()?;
        // A damaged file: the mesh still counts its attributes and names no table of them.
        let mut raw = engine.exact_save().to_vec();
        let (start, at, width) = {
            let value = engine.value(mesh)?;
            let block = engine
                .document()
                .block(mesh.old())
                .ok_or_else(|| ShimError::missing("mesh block"))?;
            let table = value
                .field("attribute_storage.dna_attributes")
                .ok_or_else(|| ShimError::missing("attribute table field"))?;
            assert!(value.int("attribute_storage.dna_attributes_num") > 0);
            (block.start, table.offset(), table.bytes().len())
        };
        raw[start + at..start + at + width].fill(0);
        // The scene's evaluator does not open it, so the record is edited as parsed.
        assert!(NativeEngine::from_bytes(&raw).is_err());
        let file: Blend<'static> = Blend::parse(raw.leak())
            .map_err(|error| ShimError::value(format!("crafted file: {error}")))?;
        let mut edit = Edit::new(&file);
        let error = store_attribute(
            &mut edit,
            mesh.old(),
            None,
            "weight",
            MeshAttributeDomain::Point,
            MeshAttributeType::Float,
            3,
            &[0; 12],
        )
        .unwrap_err();
        assert!(error.message.contains("no table"), "{}", error.message);
        Ok(())
    }
    #[test]
    fn raw_attribute_fields_are_checked_against_their_struct() -> Result<()> {
        let (engine, _) = triangle()?;
        let file = engine.document();
        let (dna, pointer) = (file.dna(), file.header().pointer_size);
        // The widths the attribute records are written with.
        for (ty, field, width) in [
            ("Attribute", "name", pointer),
            ("Attribute", "data_type", 2),
            ("Attribute", "domain", 1),
            ("Attribute", "storage_type", 1),
            ("Attribute", "data", pointer),
            ("AttributeArray", "data", pointer),
            ("AttributeArray", "size", 8),
            ("AttributeArray", "is_single", 1),
        ] {
            let offset = sized_field(dna, ty, field, width)?;
            let size = dna.structure(dna.find(ty).unwrap()).unwrap().size;
            assert!(offset + width <= size, "{ty}.{field}");
            // A schema that gives the field another width is not written through.
            for other in [width - 1, width + 1, 2 * width] {
                assert!(sized_field(dna, ty, field, other).is_err(), "{ty}.{field}");
            }
        }
        assert!(sized_field(dna, "Attribute", "missing", 1).is_err());
        assert!(sized_field(dna, "NoSuchStruct", "data", pointer).is_err());
        Ok(())
    }
    #[test]
    fn attributes_survive_a_rewrite_of_the_same_topology() -> Result<()> {
        let mut engine = cube()?;
        let object = engine.find(Kind::Object, "Cube")?;
        let mesh = engine.find(Kind::Mesh, "Cube")?;
        let ids: Vec<i32> = (0..8).collect();
        // Through the object, as through its mesh.
        engine.mesh_attribute_set(
            object,
            "id",
            MeshAttributeDomain::Point,
            MeshAttributeType::Int,
            MeshAttributeValues::Ints(&ids),
        )?;
        let colors = vec![0.5_f32; 24 * 4];
        engine.mesh_attribute_set(
            mesh,
            "Color",
            MeshAttributeDomain::Corner,
            MeshAttributeType::FloatColor,
            MeshAttributeValues::Floats(&colors),
        )?;
        let mut geometry = engine.mesh_geometry(mesh)?;
        for position in &mut geometry.positions {
            position[2] += 1.0;
        }
        engine.mesh_replace(mesh, &geometry)?;
        assert_eq!(engine.foreach_get_ints(mesh, "attributes", "id", 1)?, ids);
        assert_eq!(
            engine.foreach_get_floats(mesh, "attributes", "Color", 4)?,
            colors
        );
        assert_eq!(
            engine.value(mesh)?.string("active_color_attribute"),
            "Color"
        );
        Ok(())
    }
}
