//! Build Blender 5.3 Mesh records from validated polygon geometry.

use crate::{
    Error, Result,
    writer::{Record, Writer},
};
use std::collections::HashMap;

/// Indexed polygon mesh data in Blender's face-offset (CSR) form.
///
/// `face_offsets` has one more entry than there are faces, starting at zero
/// and ending at `corner_verts.len()`; each face has at least three corners.
/// An empty `face_offsets` denotes a mesh without faces.
///
/// `edges` are explicit undirected edges and keep their order. Edges implied
/// by faces but missing from `edges` are appended in face/corner order.
///
/// `uvs`, when nonempty, has one UV per face corner. `material_indices`, when
/// nonempty, has one slot index per face and must reference an entry in the
/// material list on [`crate::writer::Scene`].
#[derive(Debug, Clone, Default)]
pub struct Geometry {
    pub positions: Vec<[f32; 3]>,
    pub edges: Vec<[i32; 2]>,
    pub face_offsets: Vec<i32>,
    pub corner_verts: Vec<i32>,
    pub uvs: Vec<[f32; 2]>,
    pub material_indices: Vec<i32>,
}

struct Topology {
    edges: Vec<[i32; 2]>,
    corner_edges: Vec<i32>,
    face_count: usize,
}

fn to_i32(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| Error::Invalid("mesh too large"))
}

fn byte_buffer(len: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|_| Error::Invalid("mesh too large"))?;
    Ok(bytes)
}

fn push_i32(bytes: &mut Vec<u8>, value: i32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn push_f32(bytes: &mut Vec<u8>, value: f32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn validate(geo: &Geometry, materials: &[u64]) -> Result<Topology> {
    let nverts = geo.positions.len();
    let _ = to_i32(nverts)?;
    let _ = to_i32(geo.corner_verts.len())?;
    let _ = to_i32(geo.edges.len())?;

    if materials.len() > i16::MAX as usize {
        return Err(Error::Invalid("too many material slots"));
    }
    if geo
        .positions
        .iter()
        .any(|p| p.iter().any(|v| !v.is_finite()))
    {
        return Err(Error::Invalid("non-finite vertex position"));
    }
    if geo.uvs.iter().any(|uv| uv.iter().any(|v| !v.is_finite())) {
        return Err(Error::Invalid("non-finite uv"));
    }

    let corner_count = geo.corner_verts.len();
    let has_uvs = !geo.uvs.is_empty();
    if has_uvs && geo.uvs.len() != corner_count {
        return Err(Error::Invalid("uv count does not match corner count"));
    }

    let face_count = if geo.face_offsets.is_empty() {
        if corner_count != 0 {
            return Err(Error::Invalid("missing face offsets"));
        }
        0
    } else {
        if geo.face_offsets.iter().any(|&offset| offset < 0) {
            return Err(Error::Invalid("negative face offset"));
        }
        let last = geo.face_offsets.len() - 1;
        if geo.face_offsets[0] != 0 || geo.face_offsets[last] as usize != corner_count {
            return Err(Error::Invalid("invalid face offsets"));
        }
        for pair in geo.face_offsets.windows(2) {
            if pair[1] < pair[0] || pair[1] - pair[0] < 3 {
                return Err(Error::Invalid("invalid face offset span"));
            }
        }
        last
    };
    let _ = to_i32(face_count)?;

    for &v in &geo.corner_verts {
        if v < 0 || v as usize >= nverts {
            return Err(Error::Invalid("corner vertex index out of range"));
        }
    }

    if !geo.material_indices.is_empty() {
        if geo.material_indices.len() != face_count {
            return Err(Error::Invalid("material index count does not match faces"));
        }
        for &index in &geo.material_indices {
            if index < 0 || index as usize >= materials.len() {
                return Err(Error::Invalid("material slot index out of range"));
            }
        }
    }

    let mut edge_lookup: HashMap<(i32, i32), i32> = HashMap::new();
    let mut edges: Vec<[i32; 2]> = Vec::new();
    edges
        .try_reserve_exact(geo.edges.len())
        .map_err(|_| Error::Invalid("mesh too large"))?;
    for &[a, b] in &geo.edges {
        if a < 0 || b < 0 || a as usize >= nverts || b as usize >= nverts {
            return Err(Error::Invalid("edge vertex index out of range"));
        }
        if a == b {
            return Err(Error::Invalid("self-loop edge"));
        }
        let key = if a < b { (a, b) } else { (b, a) };
        if edge_lookup.contains_key(&key) {
            return Err(Error::Invalid("duplicate edge"));
        }
        let index = to_i32(edges.len())?;
        edge_lookup.insert(key, index);
        edges.push([a, b]);
    }

    let mut seen: Vec<u32> = Vec::new();
    if face_count != 0 {
        seen.try_reserve_exact(nverts)
            .map_err(|_| Error::Invalid("mesh too large"))?;
        seen.resize(nverts, 0);
        for face in 0..face_count {
            let start = geo.face_offsets[face] as usize;
            let end = geo.face_offsets[face + 1] as usize;
            let stamp = (face as u32) + 1;
            for &v in &geo.corner_verts[start..end] {
                let slot = &mut seen[v as usize];
                if *slot == stamp {
                    return Err(Error::Invalid("duplicate vertex in face"));
                }
                *slot = stamp;
            }
        }
    }

    let mut corner_edges = Vec::new();
    if corner_count != 0 {
        corner_edges
            .try_reserve_exact(corner_count)
            .map_err(|_| Error::Invalid("mesh too large"))?;
        for face in 0..face_count {
            let start = geo.face_offsets[face] as usize;
            let end = geo.face_offsets[face + 1] as usize;
            for corner in start..end {
                let a = geo.corner_verts[corner];
                let b = geo.corner_verts[if corner + 1 == end { start } else { corner + 1 }];
                let key = if a < b { (a, b) } else { (b, a) };
                let index = if let Some(&index) = edge_lookup.get(&key) {
                    index
                } else {
                    if edges.len() >= i32::MAX as usize {
                        return Err(Error::Invalid("mesh too large"));
                    }
                    let index = to_i32(edges.len())?;
                    edge_lookup.insert(key, index);
                    edges.push([a, b]);
                    index
                };
                corner_edges.push(index);
            }
        }
    }

    let _ = to_i32(edges.len())?;
    Ok(Topology {
        edges,
        corner_edges,
        face_count,
    })
}

fn attribute_record(
    w: &mut Writer,
    name: &str,
    data_type: i32,
    domain: i32,
    data: Vec<u8>,
    size: i32,
) -> Result<Record> {
    let mut name_bytes = Vec::with_capacity(name.len() + 1);
    name_bytes.extend_from_slice(name.as_bytes());
    name_bytes.push(0);
    let name_old = w.raw(name_bytes);
    let data_old = w.raw(data);

    let mut array = w.record("AttributeArray")?;
    array.ptr("data", data_old)?;
    array.int("size", size)?;
    array.int("is_single", 0)?;
    let array_old = w.array(vec![array])?;

    let mut attribute = w.record("Attribute")?;
    attribute.ptr("name", name_old)?;
    attribute.int("data_type", data_type)?;
    attribute.int("domain", domain)?;
    attribute.int("storage_type", 0)?;
    attribute.ptr("data", array_old)?;
    Ok(attribute)
}

/// Emit a Mesh ID and its attribute, material and face-offset DATA blocks.
///
/// `materials` holds material ID addresses in slot order. The mesh uses the
/// 5.3 AttributeStorage layout: `position`, `.edge_verts`, `.corner_vert`,
/// `.corner_edge`, optional `UVMap` and optional `material_index`.
pub(crate) fn emit(
    w: &mut Writer,
    id: u64,
    name: &str,
    geo: &Geometry,
    materials: &[u64],
) -> Result<()> {
    let topology = validate(geo, materials)?;
    let nverts = to_i32(geo.positions.len())?;
    let ncorners = to_i32(geo.corner_verts.len())?;
    let nfaces = to_i32(topology.face_count)?;
    let nedges = to_i32(topology.edges.len())?;
    let nslots = to_i32(materials.len())?;
    let has_uvs = !geo.uvs.is_empty();
    let has_material_indices = !geo.material_indices.is_empty();

    let position_data = {
        let len = geo
            .positions
            .len()
            .checked_mul(12)
            .ok_or(Error::Invalid("mesh too large"))?;
        let mut bytes = byte_buffer(len)?;
        for position in &geo.positions {
            for &value in position {
                push_f32(&mut bytes, value);
            }
        }
        bytes
    };

    let edge_data = {
        let len = topology
            .edges
            .len()
            .checked_mul(8)
            .ok_or(Error::Invalid("mesh too large"))?;
        let mut bytes = byte_buffer(len)?;
        for edge in &topology.edges {
            for &value in edge {
                push_i32(&mut bytes, value);
            }
        }
        bytes
    };

    let corner_vert_data = {
        let len = geo
            .corner_verts
            .len()
            .checked_mul(4)
            .ok_or(Error::Invalid("mesh too large"))?;
        let mut bytes = byte_buffer(len)?;
        for &value in &geo.corner_verts {
            push_i32(&mut bytes, value);
        }
        bytes
    };

    let corner_edge_data = {
        let len = topology
            .corner_edges
            .len()
            .checked_mul(4)
            .ok_or(Error::Invalid("mesh too large"))?;
        let mut bytes = byte_buffer(len)?;
        for &value in &topology.corner_edges {
            push_i32(&mut bytes, value);
        }
        bytes
    };

    let uv_data = if has_uvs {
        let len = geo
            .uvs
            .len()
            .checked_mul(8)
            .ok_or(Error::Invalid("mesh too large"))?;
        let mut bytes = byte_buffer(len)?;
        for uv in &geo.uvs {
            for &value in uv {
                push_f32(&mut bytes, value);
            }
        }
        Some(bytes)
    } else {
        None
    };

    let material_index_data = if has_material_indices {
        let len = geo
            .material_indices
            .len()
            .checked_mul(4)
            .ok_or(Error::Invalid("mesh too large"))?;
        let mut bytes = byte_buffer(len)?;
        for &value in &geo.material_indices {
            push_i32(&mut bytes, value);
        }
        Some(bytes)
    } else {
        None
    };

    let face_offset_data = if topology.face_count != 0 {
        let len = geo
            .face_offsets
            .len()
            .checked_mul(4)
            .ok_or(Error::Invalid("mesh too large"))?;
        let mut bytes = byte_buffer(len)?;
        for &value in &geo.face_offsets {
            push_i32(&mut bytes, value);
        }
        Some(bytes)
    } else {
        None
    };

    let material_data = if materials.is_empty() {
        None
    } else {
        let len = materials
            .len()
            .checked_mul(8)
            .ok_or(Error::Invalid("mesh too large"))?;
        let mut bytes = byte_buffer(len)?;
        for &material in materials {
            bytes.extend_from_slice(&material.to_le_bytes());
        }
        Some(bytes)
    };

    let slot = w.reserve("ME", id, "Mesh")?;

    let active_uv_old = if has_uvs {
        w.raw(b"UVMap\0".to_vec())
    } else {
        0
    };
    let default_uv_old = if has_uvs {
        w.raw(b"UVMap\0".to_vec())
    } else {
        0
    };
    let material_old = match material_data {
        Some(bytes) => w.raw(bytes),
        None => 0,
    };
    let face_offsets_old = match face_offset_data {
        Some(bytes) => w.raw(bytes),
        None => 0,
    };

    let mut attributes = Vec::with_capacity(6);
    attributes.push(attribute_record(
        w,
        "position",
        7,
        0,
        position_data,
        nverts,
    )?);
    attributes.push(attribute_record(w, ".edge_verts", 4, 1, edge_data, nedges)?);
    attributes.push(attribute_record(
        w,
        ".corner_vert",
        3,
        3,
        corner_vert_data,
        ncorners,
    )?);
    attributes.push(attribute_record(
        w,
        ".corner_edge",
        3,
        3,
        corner_edge_data,
        ncorners,
    )?);
    if let Some(bytes) = uv_data {
        attributes.push(attribute_record(w, "UVMap", 6, 3, bytes, ncorners)?);
    }
    if let Some(bytes) = material_index_data {
        attributes.push(attribute_record(w, "material_index", 3, 2, bytes, nfaces)?);
    }
    let attribute_count = to_i32(attributes.len())?;
    let attributes_old = w.array(attributes)?;

    let mut mesh = w.record("Mesh")?;
    mesh.id("ME", name)?;
    mesh.ptr("mat", material_old)?;
    mesh.int("totvert", nverts)?;
    mesh.int("totedge", nedges)?;
    mesh.int("totpoly", nfaces)?;
    mesh.int("totloop", ncorners)?;
    mesh.ptr("poly_offset_indices", face_offsets_old)?;
    mesh.ptr("attribute_storage.dna_attributes", attributes_old)?;
    mesh.int("attribute_storage.dna_attributes_num", attribute_count)?;
    mesh.int("totcol", nslots)?;
    if has_uvs {
        mesh.ptr("active_uv_map_attribute", active_uv_old)?;
        mesh.ptr("default_uv_map_attribute", default_uv_old)?;
    }
    w.fill(slot, mesh);
    Ok(())
}
