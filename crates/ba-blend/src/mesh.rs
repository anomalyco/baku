//! Typed polygon-mesh extraction for Blender 5.0+ files.
//!
//! Geometry and generic attributes (`position`, `.edge_verts`, `.corner_vert`,
//! `.corner_edge`, UVs, `float2` layers, `material_index`, `sharp_face`,
//! `sharp_edge`, custom normals, selection, bevel weights, and colors) come from
//! Blender 5.0+ `AttributeStorage` (`Mesh.attribute_storage`) and
//! `Mesh.poly_offset_indices` / `face_offset_indices`. Vertex-group weights
//! (`CD_MDEFORMVERT`) are read from `Mesh.vert_data` / `Mesh.vdata`.

pub mod cache;
mod split;

use crate::{Blend, Dna, Error, Result, Value};
use std::collections::{HashMap, HashSet};

const DT_BOOL: i16 = 0;
const DT_INT16_2D: i16 = 2;
const DT_INT32: i16 = 3;
const DT_INT32_2D: i16 = 4;
const DT_FLOAT: i16 = 5;
const DT_FLOAT2: i16 = 6;
const DT_FLOAT3: i16 = 7;
const DT_COLOR_BYTE: i16 = 9;
const DT_COLOR_FLOAT: i16 = 10;

const CD_MDEFORMVERT: i32 = 2;
const POINTER_SIZE: usize = 8;

/// Domain of a mesh attribute layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MeshDomain {
    #[default]
    Point,
    Edge,
    Face,
    Corner,
    Other,
}

impl MeshDomain {
    fn from_attr(code: i8) -> Self {
        match code {
            0 => Self::Point,
            1 => Self::Edge,
            2 => Self::Face,
            3 => Self::Corner,
            _ => Self::Other,
        }
    }

    /// Blender's name for the domain.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Point => "POINT",
            Self::Edge => "EDGE",
            Self::Face => "FACE",
            Self::Corner => "CORNER",
            Self::Other => "OTHER",
        }
    }
}

/// Values of a generic mesh attribute in its stored element type.
#[derive(Debug, Clone, PartialEq)]
pub enum AttributeValues {
    Bool(Vec<bool>),
    Int(Vec<i32>),
    Float(Vec<f32>),
    Vector(Vec<[f32; 3]>),
}

/// A named boolean, integer, float or vector attribute of a mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct GenericAttribute {
    pub name: String,
    pub domain: MeshDomain,
    pub values: AttributeValues,
    /// True when the file stores one value for the whole domain.
    pub single: bool,
}

/// A named `float2` mesh attribute (UV maps are corner-domain layers).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Float2Attribute {
    pub name: String,
    pub domain: MeshDomain,
    pub values: std::sync::Arc<[[f32; 2]]>,
}

/// A named color attribute, converted to linear RGBA floats.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ColorAttribute {
    pub name: String,
    pub domain: MeshDomain,
    pub values: Vec<[f32; 4]>,
}

/// Extracted polygon mesh with explicit edges, face offsets and layers.
#[derive(Debug, Clone, Default)]
pub struct Mesh {
    pub old: u64,
    pub name: String,
    pub positions: Vec<[f32; 3]>,
    pub edges: Vec<[i32; 2]>,
    pub corner_verts: Vec<i32>,
    pub corner_edges: Vec<i32>,
    pub face_offsets: Vec<i32>,
    /// Coordinates of the active/default UV map, one per face corner.
    pub uvs: std::sync::Arc<[[f32; 2]]>,
    /// Corner-domain `float2` layers, including UV maps.
    pub uv_maps: Vec<Float2Attribute>,
    /// Every `float2` attribute on any domain.
    pub float2_attributes: Vec<Float2Attribute>,
    /// Effective material slot per face, clamped as in Cycles (0 if none).
    pub material_indices: Vec<i32>,
    /// Per-face flat-shading flag.
    pub sharp_face: Vec<bool>,
    /// Per-edge sharp flag.
    pub sharp_edge: Vec<bool>,
    /// Vertex-group names in group-index order.
    pub vertex_groups: Vec<String>,
    /// Per-vertex `(group index, weight)` pairs, in stored order.
    pub weights: Vec<Vec<(u32, f32)>>,
    pub custom_normals: Option<CustomNormals>,
    /// Angle-weighted vertex normals. For encoded split normals these are
    /// geometric normals. Nonzero corner pairs are resolved into float
    /// normals in `custom_normals`; the original file is never patched.
    pub normals: Vec<[f32; 3]>,
    /// All color attributes, byte colors decoded from sRGB to linear.
    pub colors: Vec<ColorAttribute>,
}

impl Mesh {
    /// Coordinates of a named UV/float2 layer.
    #[must_use]
    pub fn uv_map(&self, name: &str) -> Option<&Float2Attribute> {
        self.uv_maps.iter().find(|layer| layer.name == name)
    }

    /// Number of faces represented by `face_offsets`.
    #[must_use]
    pub fn face_count(&self) -> usize {
        self.face_offsets.len().saturating_sub(1)
    }

    /// Vertex indices of one face, or `None` when the face index is invalid.
    #[must_use]
    pub fn face_verts(&self, face: usize) -> Option<&[i32]> {
        let start = usize::try_from(*self.face_offsets.get(face)?).ok()?;
        let end = usize::try_from(*self.face_offsets.get(face.checked_add(1)?)?).ok()?;
        self.corner_verts.get(start..end)
    }
}

impl Blend<'_> {
    /// Extract every mesh ID in file order. A malformed mesh yields one
    /// `Err` item and iteration continues with the next ID.
    pub fn meshes(&self) -> impl Iterator<Item = Result<Mesh>> + '_ {
        self.ids("ME").map(|id| extract_mesh(self, id))
    }

    /// Read one mesh without materializing unrelated meshes in the same file.
    pub fn mesh(&self, old: u64) -> Result<Mesh> {
        let id = self
            .get(old)
            .filter(|v| v.ty() == "Mesh")
            .ok_or(Error::Invalid("missing mesh ID"))?;
        extract_mesh(self, id)
    }

    /// Decode the boolean, integer, float and vector attributes stored in
    /// the mesh's `AttributeStorage`, except positions and topology. The second
    /// value is false when the mesh keeps attributes this reader does not decode.
    pub fn generic_attributes(&self, mesh: &Mesh) -> Result<(Vec<GenericAttribute>, bool)> {
        let id = self
            .get(mesh.old)
            .filter(|v| v.ty() == "Mesh")
            .ok_or(Error::Invalid("missing mesh ID"))?;
        let has_storage = id.field("attribute_storage").is_some();
        if !has_storage {
            return Ok((Vec::new(), true));
        }
        let attrs = read_storage_attrs(self, id)?;
        let layout = raw_mesh_layout(self, id)?;
        let stored = id
            .field("attribute_storage")
            .map_or(0, |storage| storage.int("dna_attributes_num"));
        let mut complete =
            !has_storage || usize::try_from(stored).is_ok_and(|count| count == attrs.len());
        let mut out = Vec::new();
        for attr in attrs {
            if matches!(
                attr.name,
                "position" | ".edge_verts" | ".corner_vert" | ".corner_edge"
            ) {
                continue;
            }
            let domain = MeshDomain::from_attr(attr.domain);
            let stored_count = match domain {
                MeshDomain::Point => mesh.positions.len(),
                MeshDomain::Edge => layout.edge_count,
                MeshDomain::Face => layout.face_count,
                MeshDomain::Corner => layout.corner_count,
                MeshDomain::Other => {
                    complete = false;
                    continue;
                }
            };
            let values = match attr.data_type {
                DT_BOOL => AttributeValues::Bool(compact_attr_values(
                    decode_attr(&attr, Some(stored_count), |b| Ok(b[0] != 0))?,
                    domain,
                    &layout,
                    mesh.edges.len(),
                    false,
                )),
                DT_INT32 => AttributeValues::Int(compact_attr_values(
                    decode_attr(&attr, Some(stored_count), |b| i32_at(b, 0))?,
                    domain,
                    &layout,
                    mesh.edges.len(),
                    0,
                )),
                DT_FLOAT => AttributeValues::Float(compact_attr_values(
                    decode_attr(&attr, Some(stored_count), |b| f32_at(b, 0))?,
                    domain,
                    &layout,
                    mesh.edges.len(),
                    0.0,
                )),
                DT_FLOAT3 => AttributeValues::Vector(compact_attr_values(
                    decode_attr(&attr, Some(stored_count), decode_f32::<3>)?,
                    domain,
                    &layout,
                    mesh.edges.len(),
                    [0.0, 0.0, 0.0],
                )),
                DT_FLOAT2 | DT_COLOR_BYTE | DT_COLOR_FLOAT => {
                    continue;
                }
                _ => {
                    complete = false;
                    continue;
                }
            };
            out.push(GenericAttribute {
                name: attr.name.to_owned(),
                domain,
                values,
                single: attr.single,
            });
        }
        Ok((out, complete))
    }

    /// Fetch an edge-domain bevel weight attribute from `AttributeStorage`.
    pub fn bevel_weights(&self, mesh: &Mesh, name: &str) -> Result<Option<Vec<f32>>> {
        let id = self
            .get(mesh.old)
            .filter(|v| v.ty() == "Mesh")
            .ok_or(Error::Invalid("missing bevel cage"))?;
        let layout = raw_mesh_layout(self, id)?;
        let count = layout.edge_count;
        let name = if name.is_empty() {
            "bevel_weight_edge"
        } else {
            name
        };
        let attrs = read_storage_attrs(self, id)?;
        if let Some(attr) = attrs
            .iter()
            .find(|a| a.name == name && a.domain == 1 && a.data_type == DT_FLOAT)
        {
            let mut values = decode_attr(attr, Some(count), |bytes| f32_at(bytes, 0))?;
            if values.len() < mesh.edges.len() {
                values.resize(mesh.edges.len(), 0.0);
            }
            return Ok(Some(values));
        }
        Ok(None)
    }

    /// Fetch the face selection (`.select_poly`) from `AttributeStorage`.
    /// `None` when no face is selected.
    pub fn selected_faces(&self, mesh: &Mesh) -> Result<Option<Vec<bool>>> {
        let id = self
            .get(mesh.old)
            .filter(|v| v.ty() == "Mesh")
            .ok_or(Error::Invalid("missing mesh ID"))?;
        let layout = raw_mesh_layout(self, id)?;
        let faces = layout.face_count;
        let attrs = read_storage_attrs(self, id)?;
        let Some(attr) = attrs.iter().find(|attr| {
            attr.name == ".select_poly" && attr.domain == 2 && attr.data_type == DT_BOOL
        }) else {
            return Ok(None);
        };
        let raw = decode_attr(attr, Some(faces), |bytes| {
            Ok(bytes.first().is_some_and(|&b| b != 0))
        })?;
        let selected = match &layout.face_map {
            Some(map) => map
                .iter()
                .map(|&index| raw.get(index).copied().unwrap_or(false))
                .collect(),
            None => raw,
        };
        Ok(selected.contains(&true).then_some(selected))
    }

    /// Replace all vertex positions of the mesh at `old` in place inside its
    /// `AttributeStorage` `position` attribute. No block is resized.
    pub fn set_positions(&mut self, old: u64, positions: &[[f32; 3]]) -> Result<()> {
        if positions
            .iter()
            .any(|p| p.iter().any(|value| !value.is_finite()))
        {
            return Err(Error::Invalid("non-finite vertex position"));
        }
        let vertex_count = {
            let mesh = self.get(old).ok_or(Error::Invalid("missing mesh block"))?;
            if mesh.ty() != "Mesh" {
                return Err(Error::Invalid("not a mesh"));
            }
            optional_count(mesh, "verts_num", "totvert")?
        };
        if let Some(count) = vertex_count
            && count != positions.len()
        {
            return Err(Error::Invalid("position count mismatch"));
        }
        if vertex_count == Some(0) {
            return Ok(());
        }

        let (target_old, single) = {
            let mesh = self.get(old).ok_or(Error::Invalid("missing mesh block"))?;
            let attrs = read_storage_attrs(self, mesh)?;
            let attr = attrs
                .iter()
                .find(|attr| {
                    attr.name == "position" && attr.domain == 0 && attr.data_type == DT_FLOAT3
                })
                .ok_or(Error::Invalid("mesh has no editable positions"))?;
            if attr.single {
                if attr.old == 0 {
                    return Err(Error::Invalid("missing position data"));
                }
                if positions.is_empty() {
                    return Err(Error::Invalid("empty position edit"));
                }
                let first = positions[0];
                if positions.iter().any(|&p| p != first) {
                    return Err(Error::Invalid("single-value position storage"));
                }
                (attr.old, true)
            } else {
                if let Some(count) = vertex_count {
                    if attr.count != count {
                        return Err(Error::Invalid("position size mismatch"));
                    }
                } else if attr.count != positions.len() {
                    return Err(Error::Invalid("position count mismatch"));
                }
                (attr.old, false)
            }
        };

        let needed = if single {
            12
        } else {
            positions
                .len()
                .checked_mul(12)
                .ok_or(Error::Invalid("mesh too large"))?
        };
        let dst = self.data_mut_in(old, target_old)?;
        if dst.len() < needed {
            return Err(Error::Invalid("truncated position data"));
        }
        if single {
            let copies = if dst.len() >= positions.len().saturating_mul(12) {
                positions.len()
            } else {
                1
            };
            for i in 0..copies {
                write_position(dst, i * 12, positions[0])?;
            }
        } else {
            for (i, position) in positions.iter().enumerate() {
                write_position(dst, i * 12, *position)?;
            }
        }
        Ok(())
    }
}

fn write_position(dst: &mut [u8], offset: usize, position: [f32; 3]) -> Result<()> {
    for (index, value) in position.into_iter().enumerate() {
        let at = offset
            .checked_add(index * 4)
            .ok_or(Error::Invalid("mesh too large"))?;
        let end = at
            .checked_add(4)
            .ok_or(Error::Invalid("edit outside block"))?;
        let slot = dst
            .get_mut(at..end)
            .ok_or(Error::Invalid("edit outside block"))?;
        slot.copy_from_slice(&value.to_le_bytes());
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct RawAttr<'a> {
    name: &'a str,
    data_type: i16,
    domain: i8,
    single: bool,
    count: usize,
    stride: usize,
    old: u64,
    bytes: &'a [u8],
}

impl RawAttr<'_> {
    fn len(&self, expected: Option<usize>) -> Result<usize> {
        if self.single {
            Ok(expected.unwrap_or(1))
        } else if let Some(count) = expected {
            if count != self.count {
                return Err(Error::Invalid("attribute size mismatch"));
            }
            Ok(self.count)
        } else {
            Ok(self.count)
        }
    }

    fn elem(&self, index: usize) -> Result<&[u8]> {
        let stored = if self.single { 0 } else { index };
        if stored >= self.count {
            return Err(Error::Invalid("attribute element out of range"));
        }
        let start = stored
            .checked_mul(self.stride)
            .ok_or(Error::Invalid("attribute offset overflow"))?;
        slice_at(self.bytes, start, self.stride)
    }
}

fn extract_mesh<'a>(blend: &'a Blend<'a>, id: Value<'a>) -> Result<Mesh> {
    let old = id.old();
    let name = id.id_name().to_string();
    let verts_n = optional_count(id, "verts_num", "totvert")?;
    let edges_n = optional_count(id, "edges_num", "totedge")?;
    let faces_n = optional_count(id, "faces_num", "totpoly")?;
    let corners_n = optional_count(id, "corners_num", "totloop")?;

    let attrs = read_storage_attrs(blend, id)?;

    let positions = extract_positions(&attrs, verts_n)?;
    let mut edges = extract_edges(&attrs, edges_n)?;
    let mut corner_verts = extract_corner_verts(&attrs, corners_n)?;
    let raw_corners_count = corner_verts.len();
    let mut corner_edges = extract_corner_edges(&attrs, Some(raw_corners_count))?;
    let mut face_offsets =
        extract_face_offsets(blend, id, &attrs, faces_n, raw_corners_count)?;

    if raw_corners_count != 0 && face_offsets.len() < 2 {
        return Err(Error::Invalid("corners without faces"));
    }
    if let Some(expected) = faces_n {
        let actual = face_offsets.len().saturating_sub(1);
        if actual != expected && !face_offsets.is_empty() {
            return Err(Error::Invalid("face offset count mismatch"));
        }
    }
    let raw_faces_count = face_offsets.len().saturating_sub(1);

    let mut material_indices = extract_material_indices(&attrs, raw_faces_count)?;
    let mut sharp_face = extract_sharp_faces(&attrs, raw_faces_count)?;
    let mut sharp_edge = extract_sharp_edges(&attrs, edges.len())?;

    let mut float2_attributes: Vec<Float2Attribute> = Vec::new();
    for attr in &attrs {
        if attr.data_type != DT_FLOAT2 {
            continue;
        }
        let domain = MeshDomain::from_attr(attr.domain);
        let expected = domain_count(
            domain,
            positions.len(),
            edges.len(),
            raw_faces_count,
            raw_corners_count,
        );
        let values = decode_attr(attr, expected, |bytes| {
            Ok([f32_at(bytes, 0)?, f32_at(bytes, 4)?])
        })?;
        push_float2(
            &mut float2_attributes,
            Float2Attribute {
                name: attr.name.to_string(),
                domain,
                values: values.into(),
            },
        );
    }

    let mut colors = extract_colors(
        &attrs,
        &positions,
        &edges,
        raw_faces_count,
        raw_corners_count,
    )?;
    let mut custom_normals = custom_normals(
        &attrs,
        [
            positions.len(),
            edges.len(),
            raw_faces_count,
            raw_corners_count,
        ],
    )?;

    let mut has_repeat = false;
    'faces: for face in 0..raw_faces_count {
        let start = face_offsets[face] as usize;
        let end = face_offsets[face + 1] as usize;
        let mut seen = HashSet::with_capacity(end.saturating_sub(start));
        for &vertex in &corner_verts[start..end] {
            if !seen.insert(vertex) {
                has_repeat = true;
                break 'faces;
            }
        }
    }

    if has_repeat {
        let mut corner_map = Vec::with_capacity(raw_corners_count);
        let mut kept_face_map = Vec::with_capacity(raw_faces_count);
        let mut new_corner_verts = Vec::with_capacity(raw_corners_count);
        let mut face_ends = Vec::with_capacity(raw_faces_count);
        for face in 0..raw_faces_count {
            let start = face_offsets[face] as usize;
            let end = face_offsets[face + 1] as usize;
            let mut seen = HashSet::with_capacity(end.saturating_sub(start));
            let map_start = corner_map.len();
            let verts_start = new_corner_verts.len();
            for (corner, &vertex) in corner_verts[start..end]
                .iter()
                .enumerate()
                .map(|(i, v)| (start + i, v))
            {
                if seen.insert(vertex) {
                    corner_map.push(corner);
                    new_corner_verts.push(vertex);
                }
            }
            if new_corner_verts.len().saturating_sub(verts_start) < 3 {
                corner_map.truncate(map_start);
                new_corner_verts.truncate(verts_start);
                continue;
            }
            kept_face_map.push(face);
            face_ends.push(
                i32::try_from(new_corner_verts.len())
                    .map_err(|_| Error::Invalid("mesh too large"))?,
            );
        }
        let mut new_face_offsets = Vec::new();
        if !face_ends.is_empty() {
            new_face_offsets.push(0);
            new_face_offsets.extend(face_ends);
        }
        let old_edges_len = edges.len();
        let mut edge_lookup: HashMap<(i32, i32), i32> = HashMap::with_capacity(edges.len());
        for (index, &[a, b]) in edges.iter().enumerate() {
            let key = if a < b { (a, b) } else { (b, a) };
            let index = i32::try_from(index).map_err(|_| Error::Invalid("mesh too large"))?;
            edge_lookup.entry(key).or_insert(index);
        }
        let mut new_corner_edges = Vec::with_capacity(new_corner_verts.len());
        for pair in new_face_offsets.windows(2) {
            let start =
                usize::try_from(pair[0]).map_err(|_| Error::Invalid("invalid face offsets"))?;
            let end =
                usize::try_from(pair[1]).map_err(|_| Error::Invalid("invalid face offsets"))?;
            for corner in start..end {
                let a = new_corner_verts[corner];
                let b = new_corner_verts[if corner + 1 == end { start } else { corner + 1 }];
                let key = if a < b { (a, b) } else { (b, a) };
                let index = if let Some(&index) = edge_lookup.get(&key) {
                    index
                } else {
                    let index = i32::try_from(edges.len())
                        .map_err(|_| Error::Invalid("mesh too large"))?;
                    edges.push([a, b]);
                    edge_lookup.insert(key, index);
                    index
                };
                new_corner_edges.push(index);
            }
        }
        corner_verts = new_corner_verts;
        corner_edges = new_corner_edges;
        face_offsets = new_face_offsets;

        material_indices =
            compact_values(std::mem::take(&mut material_indices), &kept_face_map)?;
        sharp_face = compact_values(std::mem::take(&mut sharp_face), &kept_face_map)?;
        if edges.len() > old_edges_len {
            sharp_edge.resize(edges.len(), false);
        }
        compact_float2_layers(
            &mut float2_attributes,
            &corner_map,
            &kept_face_map,
            old_edges_len,
            edges.len(),
        )?;
        compact_colors(
            &mut colors,
            &corner_map,
            &kept_face_map,
            old_edges_len,
            edges.len(),
        )?;
        custom_normals = compact_custom_normals(
            custom_normals,
            &corner_map,
            &kept_face_map,
            old_edges_len,
            edges.len(),
        )?;

    }

    let uv_maps: Vec<Float2Attribute> = float2_attributes
        .iter()
        .filter(|layer| layer.domain == MeshDomain::Corner)
        .cloned()
        .collect();
    let default_uv = id.string("default_uv_map_attribute");
    let active_uv = id.string("active_uv_map_attribute");
    let uvs = uv_maps
        .iter()
        .find(|layer| !default_uv.is_empty() && layer.name == default_uv)
        .or_else(|| uv_maps.iter().find(|layer| !active_uv.is_empty() && layer.name == active_uv))
        .or_else(|| uv_maps.iter().find(|layer| layer.name == "UVMap"))
        .or_else(|| uv_maps.first())
        .map(|layer| layer.values.clone())
        .unwrap_or_default();

    let vertex_groups: Vec<String> = id
        .list("vertex_group_names")
        .map(|group| group.string("name").to_string())
        .collect();
    let weights = extract_weights(blend, id, positions.len(), &vertex_groups)?;
    let normals = vertex_normals(
        &positions,
        &corner_verts,
        &face_offsets,
        custom_normals.as_ref(),
    )?;

    let mut mesh = Mesh {
        old,
        name,
        positions,
        edges,
        corner_verts,
        corner_edges,
        face_offsets,
        uvs,
        uv_maps,
        float2_attributes,
        material_indices,
        sharp_face,
        sharp_edge,
        vertex_groups,
        weights,
        normals,
        custom_normals,
        colors,
    };
    if id.field("totcol").is_some() {
        let last = id
            .int("totcol")
            .saturating_sub(1)
            .clamp(0, i64::from(i32::MAX)) as i32;
        for index in &mut mesh.material_indices {
            *index = (*index).clamp(0, last);
        }
    }
    split::resolve(&mut mesh)?;
    Ok(mesh)
}

fn compact_values<T: Clone>(values: Vec<T>, map: &[usize]) -> Result<Vec<T>> {
    let mut out = vec_capacity(map.len())?;
    for &index in map {
        out.push(
            values
                .get(index)
                .cloned()
                .ok_or(Error::Invalid("attribute size mismatch"))?,
        );
    }
    Ok(out)
}

struct RawLayout {
    corner_count: usize,
    face_count: usize,
    edge_count: usize,
    corner_map: Option<Vec<usize>>,
    face_map: Option<Vec<usize>>,
}

fn raw_mesh_layout(blend: &Blend<'_>, id: Value<'_>) -> Result<RawLayout> {
    if id.field("attribute_storage").is_none() {
        return Ok(RawLayout {
            corner_count: optional_count(id, "corners_num", "totloop")?.unwrap_or(0),
            face_count: optional_count(id, "faces_num", "totpoly")?.unwrap_or(0),
            edge_count: optional_count(id, "edges_num", "totedge")?.unwrap_or(0),
            corner_map: None,
            face_map: None,
        });
    }
    let attrs = read_storage_attrs(blend, id)?;
    let corners_n = optional_count(id, "corners_num", "totloop")?;
    let faces_n = optional_count(id, "faces_num", "totpoly")?;
    let edges_n = optional_count(id, "edges_num", "totedge")?;
    let edge_count = extract_edges(&attrs, edges_n)?.len();
    let corner_verts = extract_corner_verts(&attrs, corners_n)?;
    let corner_count = corner_verts.len();
    let face_offsets = extract_face_offsets(blend, id, &attrs, faces_n, corner_count)?;
    let face_count = face_offsets.len().saturating_sub(1);
    let mut has_repeat = false;
    'faces: for face in 0..face_count {
        let start = face_offsets[face] as usize;
        let end = face_offsets[face + 1] as usize;
        let mut seen = HashSet::with_capacity(end.saturating_sub(start));
        for &vertex in &corner_verts[start..end] {
            if !seen.insert(vertex) {
                has_repeat = true;
                break 'faces;
            }
        }
    }
    if !has_repeat {
        return Ok(RawLayout {
            corner_count,
            face_count,
            edge_count,
            corner_map: None,
            face_map: None,
        });
    }
    let mut corner_map = Vec::with_capacity(corner_count);
    let mut face_map = Vec::with_capacity(face_count);
    for face in 0..face_count {
        let start = face_offsets[face] as usize;
        let end = face_offsets[face + 1] as usize;
        let mut seen = HashSet::with_capacity(end.saturating_sub(start));
        let map_start = corner_map.len();
        let mut unique = 0usize;
        for (corner, &vertex) in corner_verts[start..end]
            .iter()
            .enumerate()
            .map(|(i, v)| (start + i, v))
        {
            if seen.insert(vertex) {
                corner_map.push(corner);
                unique += 1;
            }
        }
        if unique < 3 {
            corner_map.truncate(map_start);
            continue;
        }
        face_map.push(face);
    }
    Ok(RawLayout {
        corner_count,
        face_count,
        edge_count,
        corner_map: Some(corner_map),
        face_map: Some(face_map),
    })
}

fn compact_attr_values<T: Clone>(
    values: Vec<T>,
    domain: MeshDomain,
    layout: &RawLayout,
    edges_len: usize,
    default: T,
) -> Vec<T> {
    match domain {
        MeshDomain::Corner => match &layout.corner_map {
            Some(map) => map
                .iter()
                .map(|&index| values.get(index).cloned().unwrap_or_else(|| default.clone()))
                .collect(),
            None => values,
        },
        MeshDomain::Face => match &layout.face_map {
            Some(map) => map
                .iter()
                .map(|&index| values.get(index).cloned().unwrap_or_else(|| default.clone()))
                .collect(),
            None => values,
        },
        MeshDomain::Edge => {
            let mut values = values;
            if values.len() < edges_len {
                values.resize(edges_len, default);
            }
            values
        }
        _ => values,
    }
}

fn compact_float2_layers(
    layers: &mut [Float2Attribute],
    corner_map: &[usize],
    face_map: &[usize],
    old_edges: usize,
    new_edges: usize,
) -> Result<()> {
    for layer in layers {
        match layer.domain {
            MeshDomain::Corner => {
                let values = compact_values(layer.values.as_ref().to_vec(), corner_map)?;
                layer.values = values.into();
            }
            MeshDomain::Face => {
                let values = compact_values(layer.values.as_ref().to_vec(), face_map)?;
                layer.values = values.into();
            }
            MeshDomain::Edge if new_edges > old_edges && layer.values.len() == old_edges => {
                let mut values = layer.values.as_ref().to_vec();
                values.resize(new_edges, [0.0, 0.0]);
                layer.values = values.into();
            }
            _ => {}
        }
    }
    Ok(())
}

fn compact_colors(
    colors: &mut [ColorAttribute],
    corner_map: &[usize],
    face_map: &[usize],
    old_edges: usize,
    new_edges: usize,
) -> Result<()> {
    for color in colors {
        match color.domain {
            MeshDomain::Corner => {
                color.values = compact_values(std::mem::take(&mut color.values), corner_map)?;
            }
            MeshDomain::Face => {
                color.values = compact_values(std::mem::take(&mut color.values), face_map)?;
            }
            MeshDomain::Edge if new_edges > old_edges && color.values.len() == old_edges => {
                color.values.resize(new_edges, [0.0, 0.0, 0.0, 0.0]);
            }
            _ => {}
        }
    }
    Ok(())
}

fn compact_custom_normals(
    custom: Option<CustomNormals>,
    corner_map: &[usize],
    face_map: &[usize],
    old_edges: usize,
    new_edges: usize,
) -> Result<Option<CustomNormals>> {
    Ok(match custom {
        Some(CustomNormals::Float(MeshDomain::Corner, values)) => Some(CustomNormals::Float(
            MeshDomain::Corner,
            compact_values(values, corner_map)?,
        )),
        Some(CustomNormals::Float(MeshDomain::Face, values)) => Some(CustomNormals::Float(
            MeshDomain::Face,
            compact_values(values, face_map)?,
        )),
        Some(CustomNormals::Encoded(MeshDomain::Corner, values)) => Some(CustomNormals::Encoded(
            MeshDomain::Corner,
            compact_values(values, corner_map)?,
        )),
        Some(CustomNormals::Encoded(MeshDomain::Face, values)) => Some(CustomNormals::Encoded(
            MeshDomain::Face,
            compact_values(values, face_map)?,
        )),
        Some(CustomNormals::Float(MeshDomain::Edge, mut values))
            if new_edges > old_edges && values.len() == old_edges =>
        {
            values.resize(new_edges, [0.0, 0.0, 1.0]);
            Some(CustomNormals::Float(MeshDomain::Edge, values))
        }
        Some(CustomNormals::Encoded(MeshDomain::Edge, mut values))
            if new_edges > old_edges && values.len() == old_edges =>
        {
            values.resize(new_edges, [0, 0]);
            Some(CustomNormals::Encoded(MeshDomain::Edge, values))
        }
        other => other,
    })
}

fn extract_positions(attrs: &[RawAttr<'_>], verts_n: Option<usize>) -> Result<Vec<[f32; 3]>> {
    if let Some(attr) = attrs
        .iter()
        .find(|attr| attr.name == "position" && attr.domain == 0 && attr.data_type == DT_FLOAT3)
    {
        let values = decode_attr(attr, verts_n, decode_f32)?;
        if let Some(expected) = verts_n
            && values.len() != expected
        {
            return Err(Error::Invalid("position count mismatch"));
        }
        return Ok(values);
    }
    if verts_n.unwrap_or(0) == 0 {
        Ok(Vec::new())
    } else {
        Err(Error::Invalid("missing mesh positions"))
    }
}

fn extract_edges(attrs: &[RawAttr<'_>], edges_n: Option<usize>) -> Result<Vec<[i32; 2]>> {
    if let Some(attr) = attrs.iter().find(|attr| {
        attr.name == ".edge_verts" && attr.domain == 1 && attr.data_type == DT_INT32_2D
    }) {
        return decode_attr(attr, edges_n, |bytes| {
            Ok([i32_at(bytes, 0)?, i32_at(bytes, 4)?])
        });
    }
    if edges_n.unwrap_or(0) == 0 {
        Ok(Vec::new())
    } else {
        Err(Error::Invalid("missing mesh edges"))
    }
}

fn extract_corner_verts(attrs: &[RawAttr<'_>], corners_n: Option<usize>) -> Result<Vec<i32>> {
    if let Some(attr) = attrs
        .iter()
        .find(|attr| attr.name == ".corner_vert" && attr.domain == 3 && attr.data_type == DT_INT32)
    {
        return decode_attr(attr, corners_n, |bytes| i32_at(bytes, 0));
    }
    if corners_n.unwrap_or(0) == 0 {
        Ok(Vec::new())
    } else {
        Err(Error::Invalid("missing mesh corners"))
    }
}

fn extract_corner_edges(attrs: &[RawAttr<'_>], corners_n: Option<usize>) -> Result<Vec<i32>> {
    if let Some(attr) = attrs
        .iter()
        .find(|attr| attr.name == ".corner_edge" && attr.domain == 3 && attr.data_type == DT_INT32)
    {
        return decode_attr(attr, corners_n, |bytes| i32_at(bytes, 0));
    }
    if corners_n.unwrap_or(0) == 0 {
        Ok(Vec::new())
    } else {
        Err(Error::Invalid("missing mesh corner edges"))
    }
}

fn extract_face_offsets(
    blend: &Blend<'_>,
    id: Value<'_>,
    attrs: &[RawAttr<'_>],
    faces_n: Option<usize>,
    corners_count: usize,
) -> Result<Vec<i32>> {
    if faces_n == Some(0) && corners_count != 0 {
        return Err(Error::Invalid("corners without faces"));
    }
    if faces_n == Some(0) && corners_count == 0 {
        return Ok(Vec::new());
    }
    let mut ptr = id.ptr("poly_offset_indices");
    if ptr == 0 {
        ptr = id.ptr("face_offset_indices");
    }
    if ptr != 0 {
        let bytes = id
            .block(ptr)
            .map(|b| blend.payload(b))
            .ok_or(Error::Invalid("missing face offsets"))?;
        let faces = match faces_n {
            Some(count) => count,
            None => {
                if bytes.len() < 4 || !bytes.len().is_multiple_of(4) {
                    return Err(Error::Invalid("truncated face offsets"));
                }
                bytes.len() / 4 - 1
            }
        };
        let count = faces
            .checked_add(1)
            .ok_or(Error::Invalid("mesh too large"))?;
        let need = count
            .checked_mul(4)
            .ok_or(Error::Invalid("mesh too large"))?;
        if bytes.len() < need {
            return Err(Error::Invalid("truncated face offsets"));
        }
        let mut offsets = vec_capacity(count)?;
        for index in 0..count {
            offsets.push(i32_at(bytes, index * 4)?);
        }
        validate_face_offsets(&offsets, corners_count)?;
        return Ok(offsets);
    }
    if let Some(attr) = attrs
        .iter()
        .find(|attr| attr.name == "face_offsets" && attr.domain == 2 && attr.data_type == DT_INT32)
    {
        let expected = match faces_n {
            Some(0) => Some(0),
            Some(n) => Some(n.checked_add(1).ok_or(Error::Invalid("mesh too large"))?),
            None => None,
        };
        let offsets = decode_attr(attr, expected, |bytes| i32_at(bytes, 0))?;
        if !offsets.is_empty() {
            validate_face_offsets(&offsets, corners_count)?;
        }
        return Ok(offsets);
    }
    if faces_n.unwrap_or(0) == 0 {
        Ok(Vec::new())
    } else {
        Err(Error::Invalid("missing mesh face offsets"))
    }
}

fn validate_face_offsets(offsets: &[i32], corners_count: usize) -> Result<()> {
    if offsets.is_empty() {
        return Ok(());
    }
    if offsets[0] != 0 {
        return Err(Error::Invalid("invalid face offsets"));
    }
    if offsets.windows(2).any(|pair| pair[1] < pair[0]) {
        return Err(Error::Invalid("invalid face offsets"));
    }
    let last = usize::try_from(*offsets.last().unwrap_or(&0))
        .map_err(|_| Error::Invalid("invalid face offsets"))?;
    if last != corners_count {
        return Err(Error::Invalid("face offsets do not match corners"));
    }
    Ok(())
}

fn extract_material_indices(attrs: &[RawAttr<'_>], faces: usize) -> Result<Vec<i32>> {
    if faces == 0 {
        return Ok(Vec::new());
    }
    if let Some(attr) = attrs.iter().find(|attr| {
        attr.name == "material_index" && attr.domain == 2 && attr.data_type == DT_INT32
    }) {
        return decode_attr(attr, Some(faces), |bytes| i32_at(bytes, 0));
    }
    filled_vec(0, faces)
}

fn extract_sharp_faces(attrs: &[RawAttr<'_>], faces: usize) -> Result<Vec<bool>> {
    if faces == 0 {
        return Ok(Vec::new());
    }
    if let Some(attr) = attrs
        .iter()
        .find(|attr| attr.name == "sharp_face" && attr.domain == 2 && attr.data_type == DT_BOOL)
    {
        return decode_attr(attr, Some(faces), |bytes| {
            Ok(bytes.first().is_some_and(|&b| b != 0))
        });
    }
    filled_vec(false, faces)
}

fn extract_sharp_edges(attrs: &[RawAttr<'_>], edges: usize) -> Result<Vec<bool>> {
    if edges == 0 {
        return Ok(Vec::new());
    }
    if let Some(attr) = attrs
        .iter()
        .find(|attr| attr.name == "sharp_edge" && attr.domain == 1 && attr.data_type == DT_BOOL)
    {
        return decode_attr(attr, Some(edges), |bytes| {
            Ok(bytes.first().is_some_and(|&b| b != 0))
        });
    }
    filled_vec(false, edges)
}

fn extract_colors(
    attrs: &[RawAttr<'_>],
    positions: &[[f32; 3]],
    edges: &[[i32; 2]],
    faces: usize,
    corners: usize,
) -> Result<Vec<ColorAttribute>> {
    let mut colors = Vec::new();
    for attr in attrs {
        let domain = MeshDomain::from_attr(attr.domain);
        let expected = domain_count(domain, positions.len(), edges.len(), faces, corners);
        let values = match attr.data_type {
            DT_COLOR_BYTE => decode_attr(attr, expected, |bytes| {
                Ok(decode_byte_color(slice_at(bytes, 0, 4)?))
            })?,
            DT_COLOR_FLOAT => {
                decode_attr(attr, expected, |bytes| decode_f32(slice_at(bytes, 0, 16)?))?
            }
            _ => continue,
        };
        push_color(
            &mut colors,
            ColorAttribute {
                name: attr.name.to_string(),
                domain,
                values,
            },
        );
    }
    Ok(colors)
}

fn decode_byte_color(bytes: &[u8]) -> [f32; 4] {
    let channel =
        |index: usize| -> f32 { bytes.get(index).map_or(0., |&value| srgb_to_linear(value)) };
    let alpha = bytes.get(3).map_or(0., |&value| f32::from(value) / 255.);
    [channel(0), channel(1), channel(2), alpha]
}

fn srgb_to_linear(byte: u8) -> f32 {
    let value = f32::from(byte) / 255.;
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

fn find_deform_verts<'a>(blend: &'a Blend<'a>, mesh: Value<'a>) -> Result<Option<&'a [u8]>> {
    let Some(custom) = mesh.field("vert_data").or_else(|| mesh.field("vdata")) else {
        return Ok(None);
    };
    let count_i = custom.int("totlayer");
    if count_i <= 0 {
        return Ok(None);
    }
    let count = usize::try_from(count_i)
        .map_err(|_| Error::Invalid("custom data layer count too large"))?;
    let ptr = custom.ptr("layers");
    if ptr == 0 {
        return Err(Error::Invalid("missing custom data layers"));
    }
    let block = custom
        .block(ptr)
        .ok_or(Error::Invalid("missing custom data layers"))?;
    if block.sdna != 0 {
        if count > block.count {
            return Err(Error::Invalid("bad custom data layer count"));
        }
        for layer in custom.array("layers").take(count) {
            if layer.int("type") == i64::from(CD_MDEFORMVERT) {
                let data_ptr = layer.ptr("data");
                if data_ptr == 0 {
                    return Ok(Some(&[]));
                }
                let data = custom
                    .block(data_ptr)
                    .map(|b| blend.payload(b))
                    .ok_or(Error::Invalid("missing custom data layer data"))?;
                return Ok(Some(data));
            }
        }
        return Ok(None);
    }
    let (stride, ty_off, data_off) = custom_data_layer_offsets(blend.dna())?;
    let need = count
        .checked_mul(stride)
        .ok_or(Error::Invalid("custom data layers too large"))?;
    let bytes = blend.payload(block);
    if bytes.len() < need {
        return Err(Error::Invalid("truncated custom data layers"));
    }
    for index in 0..count {
        let layer = slice_at(bytes, index * stride, stride)?;
        if i32_at(layer, ty_off)? == CD_MDEFORMVERT {
            let data_ptr = u64_at(layer, data_off)?;
            if data_ptr == 0 {
                return Ok(Some(&[]));
            }
            let data = custom
                .block(data_ptr)
                .map(|b| blend.payload(b))
                .ok_or(Error::Invalid("missing custom data layer data"))?;
            return Ok(Some(data));
        }
    }
    Ok(None)
}

fn custom_data_layer_offsets(dna: &Dna) -> Result<(usize, usize, usize)> {
    let sdna = dna
        .find("CustomDataLayer")
        .ok_or(Error::Invalid("missing CustomDataLayer structure"))?;
    let stride = dna
        .structure(sdna)
        .ok_or(Error::Invalid("missing CustomDataLayer structure"))?
        .size;
    let ty = dna
        .field(sdna, "type")
        .filter(|f| !f.pointer && f.size >= 4)
        .ok_or(Error::Invalid("invalid CustomDataLayer.type"))?;
    let data = dna
        .field(sdna, "data")
        .filter(|f| f.pointer && f.size >= POINTER_SIZE)
        .ok_or(Error::Invalid("invalid CustomDataLayer.data"))?;
    if stride == 0
        || ty.offset.saturating_add(4) > stride
        || data.offset.saturating_add(POINTER_SIZE) > stride
    {
        return Err(Error::Invalid("CustomDataLayer field out of bounds"));
    }
    Ok((stride, ty.offset, data.offset))
}

fn extract_weights(
    blend: &Blend<'_>,
    id: Value<'_>,
    vertex_count: usize,
    vertex_groups: &[String],
) -> Result<Vec<Vec<(u32, f32)>>> {
    let Some(bytes) = find_deform_verts(blend, id)? else {
        if vertex_groups.is_empty() {
            return Ok(Vec::new());
        }
        return filled_vec(Vec::new(), vertex_count);
    };
    const STRIDE: usize = POINTER_SIZE + 8;
    let need = vertex_count
        .checked_mul(STRIDE)
        .ok_or(Error::Invalid("mesh too large"))?;
    if bytes.len() < need {
        return Err(Error::Invalid("truncated vertex weights"));
    }
    let mut weights = vec_capacity(vertex_count)?;
    for vertex in 0..vertex_count {
        let base = vertex * STRIDE;
        let dw_ptr = u64_at(bytes, base)?;
        let totweight_i = i32_at(bytes, base + POINTER_SIZE)?;
        if totweight_i < 0 {
            return Err(Error::Invalid("negative vertex weight count"));
        }
        let totweight = usize::try_from(totweight_i)
            .map_err(|_| Error::Invalid("vertex weight count too large"))?;
        if totweight == 0 {
            weights.push(Vec::new());
            continue;
        }
        if dw_ptr == 0 {
            return Err(Error::Invalid("missing vertex weights"));
        }
        let dw_bytes = id
            .block(dw_ptr)
            .map(|b| blend.payload(b))
            .ok_or(Error::Invalid("missing vertex weights"))?;
        let need = totweight
            .checked_mul(8)
            .ok_or(Error::Invalid("mesh too large"))?;
        if dw_bytes.len() < need {
            return Err(Error::Invalid("truncated vertex weights"));
        }
        let mut group_weights = vec_capacity(totweight)?;
        for index in 0..totweight {
            let entry = slice_at(dw_bytes, index * 8, 8)?;
            let group = u32_at(entry, 0)?;
            let weight = f32_at(entry, 4)?;
            group_weights.push((group, weight));
        }
        weights.push(group_weights);
    }
    Ok(weights)
}

/// Stored normal layers. Short pairs encode directions relative to a split
/// normal fan; retain their original representation instead of misinterpreting
/// the two components as Cartesian coordinates.
#[derive(Clone, Debug)]
pub enum CustomNormals {
    Float(MeshDomain, Vec<[f32; 3]>),
    Encoded(MeshDomain, Vec<[i16; 2]>),
}

fn custom_normals(attrs: &[RawAttr<'_>], counts: [usize; 4]) -> Result<Option<CustomNormals>> {
    let short = |bytes: &[u8]| Ok([i16_at(bytes, 0)?, i16_at(bytes, 2)?]);
    for (i, domain) in [
        MeshDomain::Point,
        MeshDomain::Edge,
        MeshDomain::Face,
        MeshDomain::Corner,
    ]
    .into_iter()
    .enumerate()
    {
        let n = counts[i];
        if let Some(attr) = attrs
            .iter()
            .find(|a| a.name == "custom_normal" && MeshDomain::from_attr(a.domain) == domain)
        {
            match attr.data_type {
                DT_FLOAT3 => {
                    return Ok(Some(CustomNormals::Float(
                        domain,
                        decode_attr(attr, Some(n), decode_f32)?,
                    )));
                }
                DT_INT16_2D => {
                    return Ok(Some(CustomNormals::Encoded(
                        domain,
                        decode_attr(attr, Some(n), short)?,
                    )));
                }
                _ => {}
            }
        }
    }
    Ok(None)
}

// Match Blender's BLI_math_base.hh safe_acos_approx, including its crush of
// subnormal inputs. An exact acos gives measurably different vertex normals.
fn corner_angle(dot: f32) -> f32 {
    use std::f32::consts::{FRAC_PI_2, PI};
    let m = 1. - (1. - dot.abs().min(1.));
    let angle =
        (1. - m).sqrt() * (FRAC_PI_2 + m * (-0.213_300_99 + m * (0.077_980_48 - m * 0.021_640_95)));
    if dot < 0. { PI - angle } else { angle }
}

/// Accumulate once per corner, avoiding a per-vertex adjacency allocation
/// and quadratic searches for high-valence vertices and large polygons.
pub(crate) fn vertex_normals(
    positions: &[[f32; 3]],
    corners: &[i32],
    offsets: &[i32],
    custom: Option<&CustomNormals>,
) -> Result<Vec<[f32; 3]>> {
    if let Some(CustomNormals::Float(MeshDomain::Point, values)) = custom {
        return Ok(values.clone());
    }
    let mut sums = filled_vec([0.; 3], positions.len())?;
    let mut used = filled_vec(false, positions.len())?;
    for (face, pair) in offsets.windows(2).enumerate() {
        let start = pair[0] as usize;
        let verts = corners
            .get(start..pair[1] as usize)
            .ok_or(Error::Invalid("face outside corners"))?;
        if verts.len() < 3 {
            return Err(Error::Invalid("invalid polygon"));
        }
        let normal = match custom {
            Some(CustomNormals::Float(MeshDomain::Face, values)) => values[face],
            _ => face_normal(positions, verts)?,
        };
        for (i, &v) in verts.iter().enumerate() {
            let p = position_at(positions, v)?;
            let prev = position_at(positions, verts[(i + verts.len() - 1) % verts.len()])?;
            let next = position_at(positions, verts[(i + 1) % verts.len()])?;
            let angle = corner_angle(dot(normalize(sub(prev, p)), normalize(sub(next, p))));
            let n = match custom {
                Some(CustomNormals::Float(MeshDomain::Corner, values)) => values[start + i],
                _ => normal,
            };
            used[v as usize] = true;
            for (dst, x) in sums[v as usize].iter_mut().zip(n) {
                *dst += x * angle;
            }
        }
    }
    for (i, sum) in sums.iter_mut().enumerate() {
        *sum = normalize(if used[i] { *sum } else { positions[i] });
    }
    Ok(sums)
}

pub(crate) fn face_normal(positions: &[[f32; 3]], verts: &[i32]) -> Result<[f32; 3]> {
    let mut n = [0.; 3];
    let mut a = position_at(positions, verts[verts.len() - 1])?;
    for &v in verts {
        let b = position_at(positions, v)?;
        n[0] += (a[1] - b[1]) * (a[2] + b[2]);
        n[1] += (a[2] - b[2]) * (a[0] + b[0]);
        n[2] += (a[0] - b[0]) * (a[1] + b[1]);
        a = b;
    }
    let d = dot(n, n);
    if d > 1e-35 {
        let scale = 1. / d.sqrt();
        Ok(n.map(|x| x * scale))
    } else {
        Ok([0., 0., 1.])
    }
}

fn position_at(positions: &[[f32; 3]], index: i32) -> Result<[f32; 3]> {
    let index = usize::try_from(index).map_err(|_| Error::Invalid("invalid corner vertex"))?;
    positions
        .get(index)
        .copied()
        .ok_or(Error::Invalid("invalid corner vertex"))
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn normalize(vector: [f32; 3]) -> [f32; 3] {
    let length = dot(vector, vector).sqrt();
    if length > 0. {
        [vector[0] / length, vector[1] / length, vector[2] / length]
    } else {
        [0.; 3]
    }
}

fn domain_count(
    domain: MeshDomain,
    positions: usize,
    edges: usize,
    faces: usize,
    corners: usize,
) -> Option<usize> {
    match domain {
        MeshDomain::Point => Some(positions),
        MeshDomain::Edge => Some(edges),
        MeshDomain::Face => Some(faces),
        MeshDomain::Corner => Some(corners),
        MeshDomain::Other => None,
    }
}

fn push_float2(list: &mut Vec<Float2Attribute>, value: Float2Attribute) {
    if value.name.is_empty() {
        return;
    }
    if list
        .iter()
        .any(|layer| layer.name == value.name && layer.domain == value.domain)
    {
        return;
    }
    list.push(value);
}

fn push_color(list: &mut Vec<ColorAttribute>, value: ColorAttribute) {
    if value.name.is_empty() {
        return;
    }
    if list
        .iter()
        .any(|layer| layer.name == value.name && layer.domain == value.domain)
    {
        return;
    }
    list.push(value);
}

fn optional_count(mesh: Value<'_>, new_name: &str, old_name: &str) -> Result<Option<usize>> {
    let Some(value) = mesh.field(new_name).or_else(|| mesh.field(old_name)) else {
        return Ok(None);
    };
    let count = value.int("");
    if count < 0 {
        return Err(Error::Invalid("negative mesh count"));
    }
    let count = usize::try_from(count).map_err(|_| Error::Invalid("mesh count too large"))?;
    Ok(Some(count))
}

fn attr_stride(data_type: i16) -> Option<usize> {
    match data_type {
        0 | 1 => Some(1),
        2 => Some(4),
        3 | 5 => Some(4),
        4 => Some(8),
        6 => Some(8),
        7 => Some(12),
        8 => Some(64),
        9 => Some(4),
        10 => Some(16),
        11 => Some(16),
        13 => Some(16),
        _ => None,
    }
}

fn read_storage_attrs<'a>(blend: &'a Blend<'a>, mesh: Value<'a>) -> Result<Vec<RawAttr<'a>>> {
    let Some(storage) = mesh.field("attribute_storage") else {
        return Ok(Vec::new());
    };
    let count = storage.int("dna_attributes_num");
    if count <= 0 {
        return Ok(Vec::new());
    }
    let count = usize::try_from(count).map_err(|_| Error::Invalid("attribute count too large"))?;
    let ptr = storage.ptr("dna_attributes");
    if ptr == 0 {
        return Err(Error::Invalid("missing mesh attributes"));
    }
    let block = storage
        .block(ptr)
        .ok_or(Error::Invalid("missing mesh attributes"))?;
    if count > block.count {
        return Err(Error::Invalid("bad attribute count"));
    }
    let mut attrs = vec_capacity(count)?;
    for attr in storage.array("dna_attributes").take(count) {
        let data_type = i16::try_from(attr.int("data_type"))
            .map_err(|_| Error::Invalid("bad attribute data type"))?;
        let domain =
            i8::try_from(attr.int("domain")).map_err(|_| Error::Invalid("bad attribute domain"))?;
        let storage_type = i8::try_from(attr.int("storage_type"))
            .map_err(|_| Error::Invalid("bad attribute storage type"))?;
        let name = attr.string("name");
        let data_ptr = attr.ptr("data");
        let Some(stride) = attr_stride(data_type) else {
            continue;
        };
        if data_ptr == 0 {
            continue;
        }
        let (vals_ptr, size, is_single) = match storage_type {
            0 => {
                let array_block = attr
                    .block(data_ptr)
                    .ok_or(Error::Invalid("missing attribute array"))?;
                if let Some(array) = attr.get(data_ptr) {
                    (
                        array.ptr("data"),
                        array.int("size"),
                        array.int("is_single") != 0,
                    )
                } else {
                    let bytes = blend.payload(array_block);
                    let vals = u64_at(bytes, 0)?;
                    let size = i64_at(bytes, 16)?;
                    let single = bytes.get(24).is_some_and(|&byte| byte != 0);
                    (vals, size, single)
                }
            }
            1 => {
                let single_block = attr
                    .block(data_ptr)
                    .ok_or(Error::Invalid("missing attribute single"))?;
                let vals = if let Some(single) = attr.get(data_ptr) {
                    single.ptr("data")
                } else {
                    u64_at(blend.payload(single_block), 0)?
                };
                (vals, 1, true)
            }
            _ => continue,
        };
        if size < 0 {
            return Err(Error::Invalid("negative attribute size"));
        }
        let size = usize::try_from(size).map_err(|_| Error::Invalid("attribute too large"))?;
        let is_single = is_single && size > 0;
        let stored = if is_single { 1 } else { size };
        let bytes = if stored == 0 {
            &[][..]
        } else {
            if vals_ptr == 0 {
                return Err(Error::Invalid("missing attribute data"));
            }
            let data = attr
                .block(vals_ptr)
                .map(|b| blend.payload(b))
                .ok_or(Error::Invalid("missing attribute data"))?;
            let need = stored
                .checked_mul(stride)
                .ok_or(Error::Invalid("attribute too large"))?;
            if data.len() < need {
                return Err(Error::Invalid("truncated attribute data"));
            }
            data
        };
        attrs.push(RawAttr {
            name,
            data_type,
            domain,
            single: is_single,
            count: stored,
            stride,
            old: vals_ptr,
            bytes,
        });
    }
    Ok(attrs)
}

fn decode_attr<T>(
    attr: &RawAttr<'_>,
    expected: Option<usize>,
    decode: impl Fn(&[u8]) -> Result<T>,
) -> Result<Vec<T>> {
    let count = attr.len(expected)?;
    let mut out = vec_capacity(count)?;
    for index in 0..count {
        out.push(decode(attr.elem(index)?)?);
    }
    Ok(out)
}

fn decode_f32<const N: usize>(bytes: &[u8]) -> Result<[f32; N]> {
    let need = N.checked_mul(4).ok_or(Error::Invalid("mesh too large"))?;
    if bytes.len() < need {
        return Err(Error::Invalid("truncated float data"));
    }
    let mut out = [0f32; N];
    for (index, slot) in out.iter_mut().enumerate() {
        *slot = f32_at(bytes, index * 4)?;
    }
    Ok(out)
}

fn slice_at(bytes: &[u8], start: usize, len: usize) -> Result<&[u8]> {
    let end = start
        .checked_add(len)
        .ok_or(Error::Invalid("mesh offset overflow"))?;
    bytes
        .get(start..end)
        .ok_or(Error::Invalid("truncated mesh data"))
}

fn i16_at(bytes: &[u8], at: usize) -> Result<i16> {
    let raw: [u8; 2] = slice_at(bytes, at, 2)?
        .try_into()
        .map_err(|_| Error::Invalid("truncated mesh data"))?;
    Ok(i16::from_le_bytes(raw))
}

fn u32_at(bytes: &[u8], at: usize) -> Result<u32> {
    let raw: [u8; 4] = slice_at(bytes, at, 4)?
        .try_into()
        .map_err(|_| Error::Invalid("truncated mesh data"))?;
    Ok(u32::from_le_bytes(raw))
}

fn i32_at(bytes: &[u8], at: usize) -> Result<i32> {
    Ok(u32_at(bytes, at)? as i32)
}

fn u64_at(bytes: &[u8], at: usize) -> Result<u64> {
    let raw: [u8; 8] = slice_at(bytes, at, 8)?
        .try_into()
        .map_err(|_| Error::Invalid("truncated mesh data"))?;
    Ok(u64::from_le_bytes(raw))
}

fn i64_at(bytes: &[u8], at: usize) -> Result<i64> {
    Ok(u64_at(bytes, at)? as i64)
}

fn f32_at(bytes: &[u8], at: usize) -> Result<f32> {
    let raw: [u8; 4] = slice_at(bytes, at, 4)?
        .try_into()
        .map_err(|_| Error::Invalid("truncated mesh data"))?;
    Ok(f32::from_le_bytes(raw))
}

fn vec_capacity<T>(count: usize) -> Result<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(count)
        .map_err(|_| Error::Invalid("mesh too large"))?;
    Ok(out)
}

fn filled_vec<T: Clone>(value: T, count: usize) -> Result<Vec<T>> {
    let mut out = vec_capacity(count)?;
    out.resize(count, value);
    Ok(out)
}
