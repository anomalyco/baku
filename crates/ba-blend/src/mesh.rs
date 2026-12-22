//! Typed polygon-mesh extraction for Blender 2.7 through 5.3 files.
//!
//! Geometry comes from the 5.x `AttributeStorage` or the 4.x named
//! `CustomData` layers (`position`, `.edge_verts`, `.corner_vert`,
//! `.corner_edge`), with legacy `MVert`/`MEdge`/`MLoop`/`MPoly`
//! arrays as a fallback. Layered data (UVs, arbitrary float2 attributes,
//! material indices, sharpness, vertex-group weights, custom normals and
//! colors) is read from whichever representation the file uses. All offsets
//! and widths come from the file's SDNA views; raw struct bytes are decoded
//! with the file endianness and pointer width.

pub mod cache;
mod split;

use crate::{Blend, Dna, Endian, Error, Header, Result, Value};

const DT_BOOL: i16 = 0;
const DT_INT16_2D: i16 = 2;
const DT_INT32: i16 = 3;
const DT_INT32_2D: i16 = 4;
const DT_FLOAT2: i16 = 6;
const DT_FLOAT3: i16 = 7;
const DT_COLOR_BYTE: i16 = 9;
const DT_COLOR_FLOAT: i16 = 10;

const CD_MVERT: i32 = 0;
const CD_MDEFORMVERT: i32 = 2;
const CD_MEDGE: i32 = 3;
const CD_NORMAL: i32 = 8;
const CD_PROP_INT32: i32 = 11;
const CD_MLOOPUV: i32 = 16;
const CD_PROP_BYTE_COLOR: i32 = 17;
const CD_PROP_INT16_2D: i32 = 22;
const CD_MPOLY: i32 = 25;
const CD_MLOOP: i32 = 26;
const CD_CUSTOMLOOPNORMAL: i32 = 41;
const CD_PROP_INT32_2D: i32 = 46;
const CD_PROP_COLOR: i32 = 47;
const CD_PROP_FLOAT3: i32 = 48;
const CD_PROP_FLOAT2: i32 = 49;
const CD_PROP_BOOL: i32 = 50;

struct LegacyStruct<'a> {
    dna: &'a Dna,
    sdna: usize,
    stride: usize,
}

#[derive(Clone, Copy)]
struct LegacyField {
    offset: usize,
    size: usize,
    count: usize,
}

impl<'a> LegacyStruct<'a> {
    fn new(dna: &'a Dna, name: &str) -> Result<Self> {
        let sdna = dna
            .find(name)
            .ok_or(Error::Invalid("missing legacy mesh structure"))?;
        let stride = dna
            .structure(sdna)
            .ok_or(Error::Invalid("missing legacy mesh structure"))?
            .size;
        if stride == 0 {
            return Err(Error::Invalid("invalid legacy mesh structure"));
        }
        Ok(Self { dna, sdna, stride })
    }

    fn maybe_field(&self, name: &str, need: usize) -> Result<Option<LegacyField>> {
        let Some(field) = self
            .dna
            .field(self.sdna, name)
            .or_else(|| self.dna.field(self.sdna, &format!("{name}_legacy")))
        else {
            return Ok(None);
        };
        if field.pointer || field.size < need {
            return Err(Error::Invalid("invalid legacy mesh field"));
        }
        let end = field
            .offset
            .checked_add(need)
            .ok_or(Error::Invalid("mesh offset overflow"))?;
        if end > self.stride {
            return Err(Error::Invalid("legacy mesh field out of bounds"));
        }
        Ok(Some(LegacyField {
            offset: field.offset,
            size: field.size,
            count: field.count,
        }))
    }

    fn field(&self, name: &str, need: usize) -> Result<LegacyField> {
        self.maybe_field(name, need)?
            .ok_or(Error::Invalid("missing legacy mesh field"))
    }

    fn offset(&self, name: &str, need: usize) -> Result<usize> {
        Ok(self.field(name, need)?.offset)
    }

    fn pointer_offset(&self, name: &str, header: Header) -> Result<usize> {
        let field = self
            .dna
            .field(self.sdna, name)
            .ok_or(Error::Invalid("missing legacy mesh field"))?;
        if !field.pointer || field.size < header.pointer_size {
            return Err(Error::Invalid("invalid legacy mesh field"));
        }
        let end = field
            .offset
            .checked_add(header.pointer_size)
            .ok_or(Error::Invalid("mesh offset overflow"))?;
        if end > self.stride {
            return Err(Error::Invalid("legacy mesh field out of bounds"));
        }
        Ok(field.offset)
    }
}

#[derive(Clone, Copy)]
struct MvertLayout {
    stride: usize,
    co: usize,
}

impl MvertLayout {
    fn new(dna: &Dna) -> Result<Self> {
        let view = LegacyStruct::new(dna, "MVert")?;
        let co = view.offset("co", 12)?;
        Ok(Self {
            stride: view.stride,
            co,
        })
    }
}

#[derive(Clone, Copy)]
struct MedgeLayout {
    stride: usize,
    v1: usize,
    v2: usize,
    flag: usize,
    flag_size: usize,
}

impl MedgeLayout {
    fn new(dna: &Dna) -> Result<Self> {
        let view = LegacyStruct::new(dna, "MEdge")?;
        let (v1, v2) = match (view.maybe_field("v1", 4)?, view.maybe_field("v2", 4)?) {
            (Some(v1), Some(v2)) => (v1.offset, v2.offset),
            _ => {
                let v = view.field("v", 8)?;
                if v.count < 2 {
                    return Err(Error::Invalid("invalid legacy mesh field"));
                }
                let elem = v.size / v.count;
                if elem < 4 {
                    return Err(Error::Invalid("invalid legacy mesh field"));
                }
                let second = v
                    .offset
                    .checked_add(elem)
                    .ok_or(Error::Invalid("mesh offset overflow"))?;
                let end = second
                    .checked_add(4)
                    .ok_or(Error::Invalid("mesh offset overflow"))?;
                let field_end = v
                    .offset
                    .checked_add(v.size)
                    .ok_or(Error::Invalid("mesh offset overflow"))?;
                if end > field_end || end > view.stride {
                    return Err(Error::Invalid("legacy mesh field out of bounds"));
                }
                (v.offset, second)
            }
        };
        let flag = view.field("flag", 1)?;
        Ok(Self {
            stride: view.stride,
            v1,
            v2,
            flag: flag.offset,
            flag_size: flag.size,
        })
    }
}

#[derive(Clone, Copy)]
struct MpolyLayout {
    stride: usize,
    loopstart: usize,
    totloop: usize,
    mat_nr: usize,
    mat_nr_size: usize,
    flag: usize,
    flag_size: usize,
}

impl MpolyLayout {
    fn new(dna: &Dna) -> Result<Self> {
        let view = LegacyStruct::new(dna, "MPoly")?;
        let totloop = view.offset("totloop", 4)?;
        let mat_nr = view.field("mat_nr", 1)?;
        let flag = view.field("flag", 1)?;
        Ok(Self {
            stride: view.stride,
            loopstart: view.offset("loopstart", 4)?,
            totloop,
            mat_nr: mat_nr.offset,
            mat_nr_size: mat_nr.size,
            flag: flag.offset,
            flag_size: flag.size,
        })
    }
}

#[derive(Clone, Copy)]
struct MloopLayout {
    stride: usize,
    v: usize,
    e: usize,
}

impl MloopLayout {
    fn new(dna: &Dna) -> Result<Self> {
        let view = LegacyStruct::new(dna, "MLoop")?;
        let v = view.offset("v", 4)?;
        let e = view.offset("e", 4)?;
        Ok(Self {
            stride: view.stride,
            v,
            e,
        })
    }
}

#[derive(Clone, Copy)]
struct MloopuvLayout {
    stride: usize,
    uv: usize,
}

impl MloopuvLayout {
    fn new(dna: &Dna) -> Result<Self> {
        let view = LegacyStruct::new(dna, "MLoopUV")?;
        let uv = view.offset("uv", 8)?;
        Ok(Self {
            stride: view.stride,
            uv,
        })
    }
}

struct CustomDataLayerLayout {
    stride: usize,
    ty: usize,
    name: usize,
    name_size: usize,
    data: usize,
}

impl CustomDataLayerLayout {
    fn new(dna: &Dna, header: Header) -> Result<Self> {
        let view = LegacyStruct::new(dna, "CustomDataLayer")?;
        let ty = view.offset("type", 4)?;
        let name = view.field("name", 1)?;
        let name_end = name
            .offset
            .checked_add(name.size)
            .ok_or(Error::Invalid("mesh offset overflow"))?;
        if name_end > view.stride {
            return Err(Error::Invalid("legacy mesh field out of bounds"));
        }
        let data = view.pointer_offset("data", header)?;
        Ok(Self {
            stride: view.stride,
            ty,
            name: name.offset,
            name_size: name.size,
            data,
        })
    }
}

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
    /// the mesh's AttributeStorage, except positions and topology. The second
    /// value is false when the mesh keeps attributes this reader does not
    /// decode (other element types or legacy CustomData layers), so a caller
    /// needing all of them can decline.
    pub fn generic_attributes(&self, mesh: &Mesh) -> Result<(Vec<GenericAttribute>, bool)> {
        let id = self
            .get(mesh.old)
            .filter(|v| v.ty() == "Mesh")
            .ok_or(Error::Invalid("missing mesh ID"))?;
        let endian = self.header().endian;
        let has_storage = id.field("attribute_storage").is_some();
        let attrs = if has_storage {
            read_storage_attrs(self, id)?
        } else {
            Vec::new()
        };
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
            let count = match domain {
                MeshDomain::Point => mesh.positions.len(),
                MeshDomain::Edge => mesh.edges.len(),
                MeshDomain::Face => mesh.face_count(),
                MeshDomain::Corner => mesh.corner_verts.len(),
                MeshDomain::Other => {
                    complete = false;
                    continue;
                }
            };
            let values = match attr.data_type {
                0 => AttributeValues::Bool(decode_attr(&attr, Some(count), |b| Ok(b[0] != 0))?),
                3 => {
                    AttributeValues::Int(decode_attr(&attr, Some(count), |b| i32_at(b, 0, endian))?)
                }
                5 => AttributeValues::Float(decode_attr(&attr, Some(count), |b| {
                    f32_at(b, 0, endian)
                })?),
                7 => AttributeValues::Vector(decode_attr(&attr, Some(count), |b| {
                    decode_f32::<3>(b, endian)
                })?),
                DT_FLOAT2 | DT_COLOR_BYTE | DT_COLOR_FLOAT => {
                    // Already decoded into `Mesh::float2_attributes` / `uv_maps` and `Mesh::colors`.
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

        // Files before 5.1.19 store generic attributes in CustomData layers.
        let flayers = read_layers(self, id, &["face_data", "pdata"])?;
        let mpoly: Option<&[u8]> = flayers
            .iter()
            .find(|layer| layer.layer_type == CD_MPOLY)
            .map(|layer| layer.bytes)
            .or_else(|| id.data("mpoly"));
        let faces_n = field_count(id, "faces_num", "totpoly")?;
        let (_, face_order) = extract_face_offsets(
            self,
            id,
            &[],
            mpoly,
            faces_n,
            mesh.corner_verts.len(),
            endian,
        )
        .unwrap_or_default();
        if !face_order.is_empty() {
            complete = false;
        }
        let vlayers = read_layers(self, id, &["vert_data", "vdata"])?;
        if vlayers.iter().any(|l| l.layer_type == CD_MVERT) || id.ptr("mvert") != 0 {
            // Legacy MVert/MEdge flags synthesize selection/sharpness layers on load.
            complete = false;
        }
        for (names, domain, count) in [
            (
                ["vert_data", "vdata"],
                MeshDomain::Point,
                mesh.positions.len(),
            ),
            (["edge_data", "edata"], MeshDomain::Edge, mesh.edges.len()),
            (["face_data", "pdata"], MeshDomain::Face, mesh.face_count()),
            (
                ["corner_data", "ldata"],
                MeshDomain::Corner,
                mesh.corner_verts.len(),
            ),
        ] {
            for layer in read_layers(self, id, &names)? {
                if layer.name.is_empty()
                    || matches!(
                        layer.name,
                        "position" | ".edge_verts" | ".corner_vert" | ".corner_edge"
                    )
                    || out
                        .iter()
                        .any(|a: &GenericAttribute| a.name == layer.name && a.domain == domain)
                {
                    if !matches!(
                        layer.layer_type,
                        0 | 2 | 3 | 4 | 7 | 8 | 10 | 11 | 13 | 14 | 16 | 17 | 18 | 19 | 23
                            | 25..=28 | 31 | 33 | 35 | 39..=41 | 46..=50
                    ) {
                        complete = false;
                    }
                    continue;
                }
                if !face_order.is_empty() && matches!(domain, MeshDomain::Face | MeshDomain::Corner)
                {
                    complete = false;
                    continue;
                }
                let values = match layer.layer_type {
                    CD_PROP_BOOL => {
                        if layer_count(Some(count), &layer, 1, 0).is_err() {
                            complete = false;
                            continue;
                        }
                        AttributeValues::Bool(
                            layer.bytes[..count].iter().map(|&b| b != 0).collect(),
                        )
                    }
                    CD_PROP_INT32 => {
                        if layer_count(Some(count), &layer, 4, 0).is_err() {
                            complete = false;
                            continue;
                        }
                        AttributeValues::Int(
                            (0..count)
                                .map(|i| i32_at(layer.bytes, i * 4, endian))
                                .collect::<Result<_>>()?,
                        )
                    }
                    10 => {
                        if layer_count(Some(count), &layer, 4, 0).is_err() {
                            complete = false;
                            continue;
                        }
                        AttributeValues::Float(
                            (0..count)
                                .map(|i| f32_at(layer.bytes, i * 4, endian))
                                .collect::<Result<_>>()?,
                        )
                    }
                    CD_PROP_FLOAT3 => {
                        if layer_count(Some(count), &layer, 12, 0).is_err() {
                            complete = false;
                            continue;
                        }
                        AttributeValues::Vector(
                            (0..count)
                                .map(|i| decode_f32::<3>(&layer.bytes[i * 12..i * 12 + 12], endian))
                                .collect::<Result<_>>()?,
                        )
                    }
                    CD_MLOOPUV | CD_PROP_FLOAT2 | CD_PROP_BYTE_COLOR | CD_PROP_COLOR
                    | CD_PROP_INT32_2D => continue,
                    0
                    | 2
                    | 3
                    | 4
                    | 7
                    | 8
                    | 13
                    | 14
                    | 18
                    | 19
                    | 23
                    | 25..=28
                    | 31
                    | 33
                    | 35
                    | 39..=41 => continue,
                    _ => {
                        complete = false;
                        continue;
                    }
                };
                out.push(GenericAttribute {
                    name: layer.name.to_owned(),
                    domain,
                    values,
                    single: false,
                });
            }
        }
        Ok((out, complete))
    }
    /// Fetch an edge-domain bevel mask only for users of a weighted
    /// modifier. Modern named floats supersede legacy MEdge byte weights.
    pub fn bevel_weights(&self, mesh: &Mesh, name: &str) -> Result<Option<Vec<f32>>> {
        let id = self
            .get(mesh.old)
            .filter(|v| v.ty() == "Mesh")
            .ok_or(Error::Invalid("missing bevel cage"))?;
        let count = mesh.edges.len();
        let endian = self.header().endian;
        let name = if name.is_empty() {
            "bevel_weight_edge"
        } else {
            name
        };
        let attrs = read_storage_attrs(self, id)?;
        if let Some(attr) = attrs
            .iter()
            .find(|a| a.name == name && a.domain == 1 && a.data_type == 5)
        {
            return decode_attr(attr, Some(count), |bytes| f32_at(bytes, 0, endian)).map(Some);
        }
        let layers = read_layers(self, id, &["edge_data", "edata"])?;
        if let Some(layer) = layers.iter().find(|l| {
            (l.layer_type == 10 && l.name == name)
                || (l.layer_type == 29 && name == "bevel_weight_edge")
        }) {
            layer_count(Some(count), layer, 4, 0)?;
            return (0..count)
                .map(|i| f32_at(layer.bytes, i * 4, endian))
                .collect::<Result<_>>()
                .map(Some);
        }
        if name != "bevel_weight_edge" {
            return Ok(None);
        }
        let Some(bytes) = layers
            .iter()
            .find(|l| l.layer_type == CD_MEDGE)
            .map(|l| l.bytes)
            .or_else(|| id.data("medge"))
        else {
            return Ok(None);
        };
        let Some(index) = self.dna().find("MEdge") else {
            return Ok(None);
        };
        let Some(field) = self.dna().field(index, "bweight") else {
            return Ok(None);
        };
        let stride = MedgeLayout::new(self.dna())?.stride;
        if field.size != 1 || bytes.len() / stride != count {
            return Err(Error::Invalid("invalid bevel weights"));
        }
        Ok(Some(
            bytes
                .chunks_exact(stride)
                .map(|b| f32::from(b[field.offset]) / 255.)
                .collect(),
        ))
    }

    /// Fetch the face selection in the mesh's face order: `.select_poly`, or
    /// the MPoly flags of a file from before the selection attributes.
    /// `None` when no face is selected.
    pub fn selected_faces(&self, mesh: &Mesh) -> Result<Option<Vec<bool>>> {
        let id = self
            .get(mesh.old)
            .filter(|v| v.ty() == "Mesh")
            .ok_or(Error::Invalid("missing mesh ID"))?;
        let faces = mesh.face_count();
        let endian = self.header().endian;
        let attrs = read_storage_attrs(self, id)?;
        let flayers = read_layers(self, id, &["face_data", "pdata"])?;
        let mpoly: Option<&[u8]> = flayers
            .iter()
            .find(|layer| layer.layer_type == CD_MPOLY)
            .map(|layer| layer.bytes)
            .or_else(|| id.data("mpoly"));
        let mut selected = if let Some(attr) = attrs.iter().find(|attr| {
            attr.name == ".select_poly" && attr.domain == 2 && attr.data_type == DT_BOOL
        }) {
            decode_attr(attr, Some(faces), |bytes| {
                Ok(bytes.first().is_some_and(|&b| b != 0))
            })?
        } else if let Some(layer) = flayers
            .iter()
            .find(|layer| layer.name == ".select_poly" && layer.layer_type == CD_PROP_BOOL)
        {
            let count = layer_count(Some(faces), layer, 1, 0)?;
            slice_at(layer.bytes, 0, count)?
                .iter()
                .map(|&byte| byte != 0)
                .collect()
        } else {
            // BKE_mesh_legacy_convert_flags_to_selection_layers: the flags
            // count in a file with legacy vertices and no selection
            // attribute on any domain.
            let vlayers = read_layers(self, id, &["vert_data", "vdata"])?;
            let elayers = read_layers(self, id, &["edge_data", "edata"])?;
            let named = |layers: &[RawLayer<'_>], name: &str| {
                layers
                    .iter()
                    .any(|layer| layer.name == name && layer.layer_type == CD_PROP_BOOL)
            };
            let legacy = (vlayers.iter().any(|layer| layer.layer_type == CD_MVERT)
                || id.ptr("mvert") != 0)
                && !named(&vlayers, ".select_vert")
                && !named(&elayers, ".select_edge")
                && !attrs
                    .iter()
                    .any(|attr| attr.name == ".select_vert" || attr.name == ".select_edge");
            let Some(bytes) = mpoly.filter(|_| legacy) else {
                return Ok(None);
            };
            let layout = MpolyLayout::new(self.dna())?;
            let need = faces
                .checked_mul(layout.stride)
                .ok_or(Error::Invalid("mesh too large"))?;
            if layout.stride == 0 || bytes.len() < need {
                return Err(Error::Invalid("truncated mpoly array"));
            }
            bytes[..need]
                .chunks_exact(layout.stride)
                .map(|record| {
                    // ME_FACE_SEL
                    Ok(read_unsigned(record, layout.flag, layout.flag_size, endian)? & 2 != 0)
                })
                .collect::<Result<Vec<_>>>()?
        };
        let faces_n = field_count(id, "faces_num", "totpoly")?;
        let (_, order) = extract_face_offsets(
            self,
            id,
            &attrs,
            mpoly,
            faces_n,
            mesh.corner_verts.len(),
            endian,
        )?;
        if !order.is_empty() {
            reorder(&mut selected, &order)?;
        }
        Ok(selected.contains(&true).then_some(selected))
    }

    /// Replace all vertex positions of the mesh at `old` in place.
    ///
    /// The count must match the mesh vertex count. Contiguous AttributeStorage
    /// and CustomData `float3` layers are patched in place; legacy `MVert`
    /// arrays are patched field-wise using their SDNA layout. No block is
    /// resized.
    pub fn set_positions(&mut self, old: u64, positions: &[[f32; 3]]) -> Result<()> {
        if positions
            .iter()
            .any(|p| p.iter().any(|value| !value.is_finite()))
        {
            return Err(Error::Invalid("non-finite vertex position"));
        }
        let endian = self.header().endian;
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

        let mut targets: Vec<PositionTarget> = Vec::new();
        {
            let mesh = self.get(old).ok_or(Error::Invalid("missing mesh block"))?;
            let attrs = read_storage_attrs(self, mesh)?;
            if let Some(attr) = attrs.iter().find(|attr| {
                attr.name == "position" && attr.domain == 0 && attr.data_type == DT_FLOAT3
            }) {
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
                    targets.push(PositionTarget {
                        old: attr.old,
                        stride: 12,
                        offset: 0,
                        single: true,
                    });
                } else {
                    if let Some(count) = vertex_count {
                        if attr.count != count {
                            return Err(Error::Invalid("position size mismatch"));
                        }
                    } else if attr.count != positions.len() {
                        return Err(Error::Invalid("position count mismatch"));
                    }
                    targets.push(PositionTarget {
                        old: attr.old,
                        stride: 12,
                        offset: 0,
                        single: false,
                    });
                }
            } else {
                let vlayers = read_layers(self, mesh, &["vert_data", "vdata"])?;
                if let Some(layer) = vlayers
                    .iter()
                    .find(|layer| layer.name == "position" && layer.layer_type == CD_PROP_FLOAT3)
                {
                    targets.push(PositionTarget {
                        old: layer.old,
                        stride: 12,
                        offset: 0,
                        single: false,
                    });
                } else if let Some(layer) = vlayers
                    .iter()
                    .find(|layer| layer.name == "position" && layer.layer_type == CD_MVERT)
                    .or_else(|| vlayers.iter().find(|layer| layer.layer_type == CD_MVERT))
                {
                    let layout = MvertLayout::new(self.dna())?;
                    targets.push(PositionTarget {
                        old: layer.old,
                        stride: layout.stride,
                        offset: layout.co,
                        single: false,
                    });
                } else {
                    let ptr = mesh.ptr("mvert");
                    if ptr != 0 {
                        let layout = MvertLayout::new(self.dna())?;
                        targets.push(PositionTarget {
                            old: ptr,
                            stride: layout.stride,
                            offset: layout.co,
                            single: false,
                        });
                    }
                }
            }
        }
        if targets.is_empty() {
            return Err(Error::Invalid("mesh has no editable positions"));
        }
        for target in targets {
            let field_end = target
                .offset
                .checked_add(12)
                .ok_or(Error::Invalid("mesh too large"))?;
            if field_end > target.stride {
                return Err(Error::Invalid("invalid position layout"));
            }
            let needed = if target.single {
                field_end
            } else {
                positions
                    .len()
                    .checked_mul(target.stride)
                    .ok_or(Error::Invalid("mesh too large"))?
            };
            let dst = self.data_mut_in(old, target.old)?;
            if dst.len() < needed {
                return Err(Error::Invalid("truncated position data"));
            }
            if target.single {
                let copies = if dst.len() >= positions.len().saturating_mul(target.stride) {
                    positions.len()
                } else {
                    1
                };
                for i in 0..copies {
                    let base = i
                        .checked_mul(target.stride)
                        .ok_or(Error::Invalid("mesh too large"))?;
                    let offset = base
                        .checked_add(target.offset)
                        .ok_or(Error::Invalid("mesh too large"))?;
                    write_position(dst, offset, positions[0], endian)?;
                }
            } else {
                for (i, position) in positions.iter().enumerate() {
                    let base = i
                        .checked_mul(target.stride)
                        .ok_or(Error::Invalid("mesh too large"))?;
                    let offset = base
                        .checked_add(target.offset)
                        .ok_or(Error::Invalid("mesh too large"))?;
                    write_position(dst, offset, *position, endian)?;
                }
            }
        }
        Ok(())
    }
}

struct PositionTarget {
    old: u64,
    stride: usize,
    offset: usize,
    single: bool,
}

fn write_position(dst: &mut [u8], offset: usize, position: [f32; 3], endian: Endian) -> Result<()> {
    for (index, value) in position.into_iter().enumerate() {
        let at = offset
            .checked_add(
                index
                    .checked_mul(4)
                    .ok_or(Error::Invalid("mesh too large"))?,
            )
            .ok_or(Error::Invalid("mesh too large"))?;
        let bytes = match endian {
            Endian::Little => value.to_le_bytes(),
            Endian::Big => value.to_be_bytes(),
        };
        let end = at
            .checked_add(4)
            .ok_or(Error::Invalid("edit outside block"))?;
        let slot = dst
            .get_mut(at..end)
            .ok_or(Error::Invalid("edit outside block"))?;
        slot.copy_from_slice(&bytes);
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

#[derive(Clone, Copy)]
struct RawLayer<'a> {
    layer_type: i32,
    name: &'a str,
    old: u64,
    bytes: &'a [u8],
}

fn extract_mesh<'a>(blend: &'a Blend<'a>, id: Value<'a>) -> Result<Mesh> {
    let header = blend.header();
    let endian = header.endian;
    let old = id.old();
    let name = id.id_name().to_string();
    let verts_n = field_count(id, "verts_num", "totvert")?;
    let edges_n = field_count(id, "edges_num", "totedge")?;
    let faces_n = field_count(id, "faces_num", "totpoly")?;
    let corners_n = field_count(id, "corners_num", "totloop")?;

    let attrs = read_storage_attrs(blend, id)?;
    let vlayers = read_layers(blend, id, &["vert_data", "vdata"])?;
    let elayers = read_layers(blend, id, &["edge_data", "edata"])?;
    let flayers = read_layers(blend, id, &["face_data", "pdata"])?;
    let clayers = read_layers(blend, id, &["corner_data", "ldata"])?;

    let positions = extract_positions(blend, id, &attrs, &vlayers, verts_n, endian)?;
    let edges = extract_edges(blend, id, &attrs, &elayers, edges_n, endian)?;
    let corners_expected = corners_n;
    // In 4.x the deprecated mloop/mpoly fields can retain runtime addresses.
    // Only consult them as optional fallbacks for legacy topology.
    let mloop: Option<&[u8]> = clayers
        .iter()
        .find(|layer| layer.layer_type == CD_MLOOP)
        .map(|layer| layer.bytes)
        .or_else(|| id.data("mloop"));

    let corner_verts = extract_corner_verts(
        &attrs,
        &clayers,
        mloop,
        corners_expected,
        endian,
        blend.dna(),
    )?;
    let corners_count = corner_verts.len();
    let corner_edges = extract_corner_edges(
        &attrs,
        &clayers,
        mloop,
        Some(corners_count),
        endian,
        blend.dna(),
    )?;

    let mpoly: Option<&[u8]> = flayers
        .iter()
        .find(|layer| layer.layer_type == CD_MPOLY)
        .map(|layer| layer.bytes)
        .or_else(|| id.data("mpoly"));

    let (face_offsets, order) =
        extract_face_offsets(blend, id, &attrs, mpoly, faces_n, corners_count, endian)?;
    // Some schemas omit the face count. Empty/missing offsets still cannot
    // leave any corners outside the validated polygons.
    if corners_count != 0 && face_offsets.len() < 2 {
        return Err(Error::Invalid("corners without faces"));
    }
    if let Some(expected) = faces_n {
        let actual = if face_offsets.is_empty() {
            0
        } else {
            face_offsets.len() - 1
        };
        if actual != expected && !face_offsets.is_empty() {
            return Err(Error::Invalid("face offset count mismatch"));
        }
    }
    let faces_count = if face_offsets.is_empty() {
        0
    } else {
        face_offsets.len() - 1
    };

    let mut material_indices =
        extract_material_indices(&attrs, &flayers, mpoly, faces_count, endian, blend.dna())?;
    let mut sharp_face =
        extract_sharp_faces(&attrs, &flayers, mpoly, faces_count, endian, blend.dna())?;
    let sharp_edge = extract_sharp_edges(
        &attrs,
        &elayers,
        id.data("medge"),
        edges.len(),
        endian,
        blend.dna(),
    )?;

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
            faces_count,
            corners_count,
        );
        let values = decode_attr(attr, expected, |bytes| {
            Ok([f32_at(bytes, 0, endian)?, f32_at(bytes, 4, endian)?])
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
    for (layers, domain) in [
        (&vlayers, MeshDomain::Point),
        (&elayers, MeshDomain::Edge),
        (&flayers, MeshDomain::Face),
        (&clayers, MeshDomain::Corner),
    ] {
        let expected = domain_count(
            domain,
            positions.len(),
            edges.len(),
            faces_count,
            corners_count,
        );
        for layer in layers {
            if layer.layer_type == CD_PROP_FLOAT2 {
                let count = layer_count(expected, layer, 8, 0)?;
                let mut values = vec_capacity(count)?;
                for index in 0..count {
                    let start = index
                        .checked_mul(8)
                        .ok_or(Error::Invalid("mesh too large"))?;
                    let bytes = slice_at(layer.bytes, start, 8)?;
                    values.push([f32_at(bytes, 0, endian)?, f32_at(bytes, 4, endian)?]);
                }
                push_float2(
                    &mut float2_attributes,
                    Float2Attribute {
                        name: layer.name.to_string(),
                        domain,
                        values: values.into(),
                    },
                );
            } else if layer.layer_type == CD_MLOOPUV && domain == MeshDomain::Corner {
                let layout = MloopuvLayout::new(blend.dna())?;
                let count = layer_count(expected, layer, layout.stride, 0)?;
                let mut values = vec_capacity(count)?;
                for index in 0..count {
                    let start = index
                        .checked_mul(layout.stride)
                        .and_then(|value| value.checked_add(layout.uv))
                        .ok_or(Error::Invalid("mesh too large"))?;
                    let bytes = slice_at(layer.bytes, start, 8)?;
                    values.push([f32_at(bytes, 0, endian)?, f32_at(bytes, 4, endian)?]);
                }
                push_float2(
                    &mut float2_attributes,
                    Float2Attribute {
                        name: layer.name.to_string(),
                        domain,
                        values: values.into(),
                    },
                );
            }
        }
    }
    let uv_maps: Vec<Float2Attribute> = float2_attributes
        .iter()
        .filter(|layer| layer.domain == MeshDomain::Corner)
        .cloned()
        .collect();
    let active_uv = id.string("active_uv_map_attribute");
    let uvs = uv_maps
        .iter()
        .find(|layer| !active_uv.is_empty() && layer.name == active_uv)
        .or_else(|| uv_maps.iter().find(|layer| layer.name == "UVMap"))
        .or_else(|| uv_maps.first())
        .map(|layer| layer.values.clone())
        .unwrap_or_default();

    let mut colors = extract_colors(
        &attrs,
        &vlayers,
        &elayers,
        &flayers,
        &clayers,
        &positions,
        &edges,
        faces_count,
        corners_count,
        endian,
    )?;

    let vertex_groups = extract_vertex_group_names(blend, id);
    let weights = extract_weights(blend, id, &vlayers, positions.len(), &vertex_groups, endian)?;
    let mut custom_normals = custom_normals(
        &attrs,
        [&vlayers, &elayers, &flayers, &clayers],
        [positions.len(), edges.len(), faces_count, corners_count],
        endian,
    )?;
    if !order.is_empty() {
        reorder(&mut material_indices, &order)?;
        reorder(&mut sharp_face, &order)?;
        for layer in &mut colors {
            if layer.domain == MeshDomain::Face {
                reorder(&mut layer.values, &order)?;
            }
        }
        for layer in &mut float2_attributes {
            if layer.domain == MeshDomain::Face {
                reorder(std::sync::Arc::make_mut(&mut layer.values), &order)?;
            }
        }
        match &mut custom_normals {
            Some(CustomNormals::Float(MeshDomain::Face, values)) => reorder(values, &order)?,
            Some(CustomNormals::Encoded(MeshDomain::Face, values)) => reorder(values, &order)?,
            _ => {}
        }
    }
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
    // Blender permits stale slot numbers after materials are removed.
    // Resolve them at the typed boundary without rewriting the source layer.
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

fn extract_positions<'a>(
    blend: &'a Blend<'a>,
    id: Value<'a>,
    attrs: &[RawAttr<'a>],
    vlayers: &[RawLayer<'a>],
    verts_n: Option<usize>,
    endian: Endian,
) -> Result<Vec<[f32; 3]>> {
    if let Some(attr) = attrs
        .iter()
        .find(|attr| attr.name == "position" && attr.domain == 0 && attr.data_type == DT_FLOAT3)
    {
        let values = decode_attr(attr, verts_n, |bytes| decode_f32(bytes, endian))?;
        if let Some(expected) = verts_n
            && values.len() != expected
        {
            return Err(Error::Invalid("position count mismatch"));
        }
        return Ok(values);
    }
    if let Some(layer) = vlayers
        .iter()
        .find(|layer| layer.name == "position" && layer.layer_type == CD_PROP_FLOAT3)
    {
        let count = layer_count(verts_n, layer, 12, 0)?;
        let values = decode_layer_f32::<3>(layer, count, 12, 0, endian)?;
        return Ok(values);
    }
    if let Some(layer) = vlayers
        .iter()
        .find(|layer| layer.name == "position" && layer.layer_type == CD_MVERT)
        .or_else(|| vlayers.iter().find(|layer| layer.layer_type == CD_MVERT))
    {
        let layout = MvertLayout::new(blend.dna())?;
        let count = layer_count(verts_n, layer, layout.stride, 0)?;
        return decode_layer_f32::<3>(layer, count, layout.stride, layout.co, endian);
    }
    let ptr = id.ptr("mvert");
    if ptr != 0 {
        let layout = MvertLayout::new(blend.dna())?;
        let bytes = id
            .block(ptr)
            .map(|b| blend.payload(b))
            .ok_or(Error::Invalid("missing mvert array"))?;
        let count = match verts_n {
            Some(count) => count,
            None => bytes.len() / layout.stride,
        };
        let need = count
            .checked_mul(layout.stride)
            .ok_or(Error::Invalid("mesh too large"))?;
        if bytes.len() < need {
            return Err(Error::Invalid("truncated mvert array"));
        }
        let mut out = vec_capacity(count)?;
        for index in 0..count {
            let start = index
                .checked_mul(layout.stride)
                .and_then(|value| value.checked_add(layout.co))
                .ok_or(Error::Invalid("mesh too large"))?;
            out.push(decode_f32(slice_at(bytes, start, 12)?, endian)?);
        }
        return Ok(out);
    }
    if verts_n.unwrap_or(0) == 0 {
        Ok(Vec::new())
    } else {
        Err(Error::Invalid("missing mesh positions"))
    }
}

fn extract_edges<'a>(
    blend: &'a Blend<'a>,
    id: Value<'a>,
    attrs: &[RawAttr<'a>],
    elayers: &[RawLayer<'a>],
    edges_n: Option<usize>,
    endian: Endian,
) -> Result<Vec<[i32; 2]>> {
    if let Some(attr) = attrs.iter().find(|attr| {
        attr.name == ".edge_verts" && attr.domain == 1 && attr.data_type == DT_INT32_2D
    }) {
        return decode_attr(attr, edges_n, |bytes| {
            Ok([i32_at(bytes, 0, endian)?, i32_at(bytes, 4, endian)?])
        });
    }
    if let Some(layer) = elayers
        .iter()
        .find(|layer| layer.name == ".edge_verts" && layer.layer_type == CD_PROP_INT32_2D)
    {
        let count = layer_count(edges_n, layer, 8, 0)?;
        let mut out = vec_capacity(count)?;
        for index in 0..count {
            let start = index
                .checked_mul(8)
                .ok_or(Error::Invalid("mesh too large"))?;
            let bytes = slice_at(layer.bytes, start, 8)?;
            out.push([i32_at(bytes, 0, endian)?, i32_at(bytes, 4, endian)?]);
        }
        return Ok(out);
    }
    if let Some(layer) = elayers.iter().find(|layer| layer.layer_type == CD_MEDGE) {
        let layout = MedgeLayout::new(blend.dna())?;
        let count = layer_count(edges_n, layer, layout.stride, 0)?;
        return decode_edges_bytes(layer.bytes, count, endian, layout);
    }
    let ptr = id.ptr("medge");
    if ptr != 0 {
        let layout = MedgeLayout::new(blend.dna())?;
        let bytes = id
            .block(ptr)
            .map(|b| blend.payload(b))
            .ok_or(Error::Invalid("missing medge array"))?;
        let count = match edges_n {
            Some(count) => count,
            None => bytes.len() / layout.stride,
        };
        return decode_edges_bytes(bytes, count, endian, layout);
    }
    if edges_n.unwrap_or(0) == 0 {
        Ok(Vec::new())
    } else {
        Err(Error::Invalid("missing mesh edges"))
    }
}

fn decode_edges_bytes(
    bytes: &[u8],
    count: usize,
    endian: Endian,
    layout: MedgeLayout,
) -> Result<Vec<[i32; 2]>> {
    let need = count
        .checked_mul(layout.stride)
        .ok_or(Error::Invalid("mesh too large"))?;
    if bytes.len() < need {
        return Err(Error::Invalid("truncated edge array"));
    }
    let mut out = vec_capacity(count)?;
    for index in 0..count {
        let start = index
            .checked_mul(layout.stride)
            .ok_or(Error::Invalid("mesh too large"))?;
        let v1 = start
            .checked_add(layout.v1)
            .ok_or(Error::Invalid("mesh too large"))?;
        let v2 = start
            .checked_add(layout.v2)
            .ok_or(Error::Invalid("mesh too large"))?;
        out.push([i32_at(bytes, v1, endian)?, i32_at(bytes, v2, endian)?]);
    }
    Ok(out)
}

fn extract_corner_verts(
    attrs: &[RawAttr<'_>],
    clayers: &[RawLayer<'_>],
    mloop: Option<&[u8]>,
    corners_n: Option<usize>,
    endian: Endian,
    dna: &Dna,
) -> Result<Vec<i32>> {
    if let Some(attr) = attrs
        .iter()
        .find(|attr| attr.name == ".corner_vert" && attr.domain == 3 && attr.data_type == DT_INT32)
    {
        return decode_attr(attr, corners_n, |bytes| i32_at(bytes, 0, endian));
    }
    if let Some(layer) = clayers
        .iter()
        .find(|layer| layer.name == ".corner_vert" && layer.layer_type == CD_PROP_INT32)
    {
        let count = layer_count(corners_n, layer, 4, 0)?;
        let mut out = vec_capacity(count)?;
        for index in 0..count {
            let start = index
                .checked_mul(4)
                .ok_or(Error::Invalid("mesh too large"))?;
            out.push(i32_at(layer.bytes, start, endian)?);
        }
        return Ok(out);
    }
    if let Some(bytes) = mloop {
        let layout = MloopLayout::new(dna)?;
        let count = match corners_n {
            Some(count) => count,
            None => bytes.len() / layout.stride,
        };
        let need = count
            .checked_mul(layout.stride)
            .ok_or(Error::Invalid("mesh too large"))?;
        if bytes.len() < need {
            return Err(Error::Invalid("truncated mloop array"));
        }
        let mut out = vec_capacity(count)?;
        for index in 0..count {
            let start = index
                .checked_mul(layout.stride)
                .and_then(|value| value.checked_add(layout.v))
                .ok_or(Error::Invalid("mesh too large"))?;
            out.push(i32_at(bytes, start, endian)?);
        }
        return Ok(out);
    }
    if corners_n.unwrap_or(0) == 0 {
        Ok(Vec::new())
    } else {
        Err(Error::Invalid("missing mesh corners"))
    }
}

fn extract_corner_edges(
    attrs: &[RawAttr<'_>],
    clayers: &[RawLayer<'_>],
    mloop: Option<&[u8]>,
    corners_n: Option<usize>,
    endian: Endian,
    dna: &Dna,
) -> Result<Vec<i32>> {
    if let Some(attr) = attrs
        .iter()
        .find(|attr| attr.name == ".corner_edge" && attr.domain == 3 && attr.data_type == DT_INT32)
    {
        return decode_attr(attr, corners_n, |bytes| i32_at(bytes, 0, endian));
    }
    if let Some(layer) = clayers
        .iter()
        .find(|layer| layer.name == ".corner_edge" && layer.layer_type == CD_PROP_INT32)
    {
        let count = layer_count(corners_n, layer, 4, 0)?;
        let mut out = vec_capacity(count)?;
        for index in 0..count {
            let start = index
                .checked_mul(4)
                .ok_or(Error::Invalid("mesh too large"))?;
            out.push(i32_at(layer.bytes, start, endian)?);
        }
        return Ok(out);
    }
    if let Some(bytes) = mloop {
        let layout = MloopLayout::new(dna)?;
        let count = match corners_n {
            Some(count) => count,
            None => bytes.len() / layout.stride,
        };
        let need = count
            .checked_mul(layout.stride)
            .ok_or(Error::Invalid("mesh too large"))?;
        if bytes.len() < need {
            return Err(Error::Invalid("truncated mloop array"));
        }
        let mut out = vec_capacity(count)?;
        for index in 0..count {
            let start = index
                .checked_mul(layout.stride)
                .and_then(|value| value.checked_add(layout.e))
                .ok_or(Error::Invalid("mesh too large"))?;
            out.push(i32_at(bytes, start, endian)?);
        }
        return Ok(out);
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
    mpoly: Option<&[u8]>,
    faces_n: Option<usize>,
    corners_count: usize,
    endian: Endian,
) -> Result<(Vec<i32>, Vec<usize>)> {
    if faces_n == Some(0) && corners_count != 0 {
        return Err(Error::Invalid("corners without faces"));
    }
    if faces_n == Some(0) && corners_count == 0 {
        return Ok((Vec::new(), Vec::new()));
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
                if bytes.len() < 4 || bytes.len() % 4 != 0 {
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
            let start = index
                .checked_mul(4)
                .ok_or(Error::Invalid("mesh too large"))?;
            offsets.push(i32_at(bytes, start, endian)?);
        }
        validate_face_offsets(&offsets, corners_count)?;
        return Ok((offsets, Vec::new()));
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
        if let Ok(offsets) = decode_attr(attr, expected, |bytes| i32_at(bytes, 0, endian)) {
            if !offsets.is_empty() {
                validate_face_offsets(&offsets, corners_count)?;
            }
            return Ok((offsets, Vec::new()));
        } else if mpoly.is_none() {
            let offsets = decode_attr(attr, expected, |bytes| i32_at(bytes, 0, endian))?;
            return Ok((offsets, Vec::new()));
        }
    }
    if let Some(bytes) = mpoly {
        let layout = MpolyLayout::new(blend.dna())?;
        let faces = match faces_n {
            Some(count) => count,
            None => bytes.len() / layout.stride,
        };
        let need = faces
            .checked_mul(layout.stride)
            .ok_or(Error::Invalid("mesh too large"))?;
        if bytes.len() < need {
            return Err(Error::Invalid("truncated mpoly array"));
        }
        let mut offsets = vec_capacity(
            faces
                .checked_add(1)
                .ok_or(Error::Invalid("mesh too large"))?,
        )?;
        // MPoly records need not follow loop order. As in Blender's legacy
        // conversion, reorder face-domain data, never the corner streams.
        for record in bytes[..need].chunks_exact(layout.stride) {
            offsets.push(i32_at(record, layout.loopstart, endian)?);
        }
        let mut order = Vec::new();
        if !offsets.is_sorted() {
            order = (0..faces).collect();
            order.sort_unstable_by_key(|&i| offsets[i]);
            reorder(&mut offsets, &order)?;
        }
        offsets.push(i32::try_from(corners_count).map_err(|_| Error::Invalid("mesh too large"))?);
        validate_face_offsets(&offsets, corners_count)?;
        for (i, pair) in offsets.windows(2).enumerate() {
            let original = order.get(i).copied().unwrap_or(i);
            let count = i32_at(bytes, original * layout.stride + layout.totloop, endian)?;
            if count != pair[1] - pair[0] {
                return Err(Error::Invalid("inconsistent polygon loops"));
            }
        }
        return Ok((offsets, order));
    }
    if faces_n.unwrap_or(0) == 0 {
        Ok((Vec::new(), Vec::new()))
    } else {
        Err(Error::Invalid("missing mesh face offsets"))
    }
}

fn reorder<T: Copy>(values: &mut [T], order: &[usize]) -> Result<()> {
    if values.len() != order.len() {
        return Err(Error::Invalid("invalid face attribute count"));
    }
    let original = values.to_vec();
    for (v, &src) in values.iter_mut().zip(order) {
        *v = original[src];
    }
    Ok(())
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

fn extract_material_indices(
    attrs: &[RawAttr<'_>],
    flayers: &[RawLayer<'_>],
    mpoly: Option<&[u8]>,
    faces: usize,
    endian: Endian,
    dna: &Dna,
) -> Result<Vec<i32>> {
    if faces == 0 {
        return Ok(Vec::new());
    }
    if let Some(attr) = attrs.iter().find(|attr| {
        attr.name == "material_index" && attr.domain == 2 && attr.data_type == DT_INT32
    }) {
        return decode_attr(attr, Some(faces), |bytes| i32_at(bytes, 0, endian));
    }
    if let Some(layer) = flayers
        .iter()
        .find(|layer| layer.name == "material_index" && layer.layer_type == CD_PROP_INT32)
    {
        let count = layer_count(Some(faces), layer, 4, 0)?;
        let mut out = vec_capacity(count)?;
        for index in 0..count {
            let start = index
                .checked_mul(4)
                .ok_or(Error::Invalid("mesh too large"))?;
            out.push(i32_at(layer.bytes, start, endian)?);
        }
        return Ok(out);
    }
    if let Some(bytes) = mpoly {
        let layout = MpolyLayout::new(dna)?;
        let need = faces
            .checked_mul(layout.stride)
            .ok_or(Error::Invalid("mesh too large"))?;
        if bytes.len() >= need {
            let mut out = vec_capacity(faces)?;
            for index in 0..faces {
                let start = index
                    .checked_mul(layout.stride)
                    .and_then(|value| value.checked_add(layout.mat_nr))
                    .ok_or(Error::Invalid("mesh too large"))?;
                let value = read_signed(bytes, start, layout.mat_nr_size, endian)?;
                out.push(
                    i32::try_from(value)
                        .map_err(|_| Error::Invalid("material index out of range"))?,
                );
            }
            return Ok(out);
        }
    }
    filled_vec(0, faces)
}

fn extract_sharp_faces(
    attrs: &[RawAttr<'_>],
    flayers: &[RawLayer<'_>],
    mpoly: Option<&[u8]>,
    faces: usize,
    endian: Endian,
    dna: &Dna,
) -> Result<Vec<bool>> {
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
    if let Some(layer) = flayers
        .iter()
        .find(|layer| layer.name == "sharp_face" && layer.layer_type == CD_PROP_BOOL)
    {
        let count = layer_count(Some(faces), layer, 1, 0)?;
        let bytes = slice_at(layer.bytes, 0, count)?;
        return Ok(bytes.iter().map(|&byte| byte != 0).collect());
    }
    if let Some(bytes) = mpoly {
        let layout = MpolyLayout::new(dna)?;
        let need = faces
            .checked_mul(layout.stride)
            .ok_or(Error::Invalid("mesh too large"))?;
        if bytes.len() >= need {
            let mut out = vec_capacity(faces)?;
            for index in 0..faces {
                let start = index
                    .checked_mul(layout.stride)
                    .and_then(|value| value.checked_add(layout.flag))
                    .ok_or(Error::Invalid("mesh too large"))?;
                let flag = read_unsigned(bytes, start, layout.flag_size, endian)?;
                out.push(flag & 1 == 0);
            }
            return Ok(out);
        }
    }
    filled_vec(false, faces)
}

fn extract_sharp_edges(
    attrs: &[RawAttr<'_>],
    elayers: &[RawLayer<'_>],
    medge: Option<&[u8]>,
    edges: usize,
    endian: Endian,
    dna: &Dna,
) -> Result<Vec<bool>> {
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
    if let Some(layer) = elayers
        .iter()
        .find(|layer| layer.name == "sharp_edge" && layer.layer_type == CD_PROP_BOOL)
    {
        let count = layer_count(Some(edges), layer, 1, 0)?;
        let bytes = slice_at(layer.bytes, 0, count)?;
        return Ok(bytes.iter().map(|&byte| byte != 0).collect());
    }
    let legacy = elayers
        .iter()
        .find(|layer| layer.layer_type == CD_MEDGE)
        .map(|layer| layer.bytes);
    let modern_edges = attrs.iter().any(|attr| {
        attr.name == ".edge_verts" && attr.domain == 1 && attr.data_type == DT_INT32_2D
    }) || elayers
        .iter()
        .any(|layer| layer.name == ".edge_verts" && layer.layer_type == CD_PROP_INT32_2D);
    if !modern_edges && let Some(bytes) = legacy.or(medge) {
        let layout = MedgeLayout::new(dna)?;
        let need = edges
            .checked_mul(layout.stride)
            .ok_or(Error::Invalid("mesh too large"))?;
        if bytes.len() < need {
            return Err(Error::Invalid("truncated edge array"));
        }
        let mut out = vec_capacity(edges)?;
        for index in 0..edges {
            let start = index
                .checked_mul(layout.stride)
                .and_then(|value| value.checked_add(layout.flag))
                .ok_or(Error::Invalid("mesh too large"))?;
            let flag = read_unsigned(bytes, start, layout.flag_size, endian)?;
            out.push(flag & (1 << 9) != 0);
        }
        return Ok(out);
    }
    filled_vec(false, edges)
}

#[allow(clippy::too_many_arguments)]
fn extract_colors(
    attrs: &[RawAttr<'_>],
    vlayers: &[RawLayer<'_>],
    elayers: &[RawLayer<'_>],
    flayers: &[RawLayer<'_>],
    clayers: &[RawLayer<'_>],
    positions: &[[f32; 3]],
    edges: &[[i32; 2]],
    faces: usize,
    corners: usize,
    endian: Endian,
) -> Result<Vec<ColorAttribute>> {
    let mut colors = Vec::new();
    for attr in attrs {
        let domain = MeshDomain::from_attr(attr.domain);
        let expected = domain_count(domain, positions.len(), edges.len(), faces, corners);
        let values = match attr.data_type {
            DT_COLOR_BYTE => decode_attr(attr, expected, |bytes| {
                Ok(decode_byte_color(slice_at(bytes, 0, 4)?))
            })?,
            DT_COLOR_FLOAT => decode_attr(attr, expected, |bytes| {
                decode_f32(slice_at(bytes, 0, 16)?, endian)
            })?,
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
    for (layers, domain) in [
        (vlayers, MeshDomain::Point),
        (elayers, MeshDomain::Edge),
        (flayers, MeshDomain::Face),
        (clayers, MeshDomain::Corner),
    ] {
        let expected = domain_count(domain, positions.len(), edges.len(), faces, corners);
        for layer in layers {
            if layer.layer_type == CD_PROP_BYTE_COLOR {
                let count = layer_count(expected, layer, 4, 0)?;
                let mut values = vec_capacity(count)?;
                for index in 0..count {
                    let start = index
                        .checked_mul(4)
                        .ok_or(Error::Invalid("mesh too large"))?;
                    values.push(decode_byte_color(slice_at(layer.bytes, start, 4)?));
                }
                push_color(
                    &mut colors,
                    ColorAttribute {
                        name: layer.name.to_string(),
                        domain,
                        values,
                    },
                );
            } else if layer.layer_type == CD_PROP_COLOR {
                let count = layer_count(expected, layer, 16, 0)?;
                let mut values = vec_capacity(count)?;
                for index in 0..count {
                    let start = index
                        .checked_mul(16)
                        .ok_or(Error::Invalid("mesh too large"))?;
                    values.push(decode_f32(slice_at(layer.bytes, start, 16)?, endian)?);
                }
                push_color(
                    &mut colors,
                    ColorAttribute {
                        name: layer.name.to_string(),
                        domain,
                        values,
                    },
                );
            }
        }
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

fn extract_vertex_group_names(blend: &Blend<'_>, id: Value<'_>) -> Vec<String> {
    let mut names: Vec<String> = id
        .list("vertex_group_names")
        .map(|group| group.string("name").to_string())
        .collect();
    if names.is_empty() {
        names = id
            .list("defbase")
            .map(|group| group.string("name").to_string())
            .collect();
    }
    if names.is_empty() {
        let mesh_old = id.old();
        if let Some(ob) = blend
            .ids("OB")
            .find(|o| o.ptr("data") == mesh_old && o.ptr("defbase.first") != 0)
        {
            names = ob
                .list("defbase")
                .map(|group| group.string("name").to_string())
                .collect();
        }
    }
    names
}

fn extract_weights(
    blend: &Blend<'_>,
    id: Value<'_>,
    vlayers: &[RawLayer<'_>],
    vertex_count: usize,
    vertex_groups: &[String],
    endian: Endian,
) -> Result<Vec<Vec<(u32, f32)>>> {
    let layer = vlayers
        .iter()
        .find(|layer| layer.layer_type == CD_MDEFORMVERT);
    let source = layer.map(|l| l.bytes).or_else(|| id.data("dvert"));
    let Some(bytes) = source else {
        if vertex_groups.is_empty() {
            return Ok(Vec::new());
        }
        return filled_vec(Vec::new(), vertex_count);
    };
    let header = blend.header();
    let pointer_size = header.pointer_size;
    let stride = pointer_size
        .checked_add(8)
        .ok_or(Error::Invalid("mesh too large"))?;
    let need = vertex_count
        .checked_mul(stride)
        .ok_or(Error::Invalid("mesh too large"))?;
    if bytes.len() < need {
        return Err(Error::Invalid("truncated vertex weights"));
    }
    let mut weights = vec_capacity(vertex_count)?;
    for vertex in 0..vertex_count {
        let base = vertex
            .checked_mul(stride)
            .ok_or(Error::Invalid("mesh too large"))?;
        let dw_ptr = ptr_at(bytes, base, header)?;
        let totweight_i = i32_at(bytes, base + pointer_size, endian)?;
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
            let start = index
                .checked_mul(8)
                .ok_or(Error::Invalid("mesh too large"))?;
            let entry = slice_at(dw_bytes, start, 8)?;
            let group = u32_at(entry, 0, endian)?;
            let weight = f32_at(entry, 4, endian)?;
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

fn custom_normals(
    attrs: &[RawAttr<'_>],
    layers: [&[RawLayer<'_>]; 4],
    counts: [usize; 4],
    endian: Endian,
) -> Result<Option<CustomNormals>> {
    let short = |bytes: &[u8]| Ok([i16_at(bytes, 0, endian)?, i16_at(bytes, 2, endian)?]);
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
                        decode_attr(attr, Some(n), |b| decode_f32(b, endian))?,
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
        for layer in layers[i] {
            if layer.layer_type == CD_NORMAL
                || (layer.name == "custom_normal" && layer.layer_type == CD_PROP_FLOAT3)
            {
                layer_count(Some(n), layer, 12, 0)?;
                return Ok(Some(CustomNormals::Float(
                    domain,
                    decode_layer_f32(layer, n, 12, 0, endian)?,
                )));
            }
            if layer.layer_type == CD_CUSTOMLOOPNORMAL
                || (layer.name == "custom_normal" && layer.layer_type == CD_PROP_INT16_2D)
            {
                layer_count(Some(n), layer, 4, 0)?;
                let values = layer
                    .bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .take(n)
                    .map(|b| short(b))
                    .collect::<Result<_>>()?;
                return Ok(Some(CustomNormals::Encoded(domain, values)));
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
    // Newell accumulation starts at the closing edge, even for triangles.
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

fn field_count(mesh: Value<'_>, new_name: &str, old_name: &str) -> Result<Option<usize>> {
    optional_count(mesh, new_name, old_name)
}

fn optional_count(mesh: Value<'_>, new_name: &str, old_name: &str) -> Result<Option<usize>> {
    let value = match mesh.field(new_name) {
        Some(value) => value,
        None => match mesh.field(old_name) {
            Some(value) => value,
            None => return Ok(None),
        },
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
    let header = blend.header();
    for attr in storage.array("dna_attributes").take(count) {
        let data_type_i = attr.int("data_type");
        let data_type =
            i16::try_from(data_type_i).map_err(|_| Error::Invalid("bad attribute data type"))?;
        let domain_i = attr.int("domain");
        let domain = i8::try_from(domain_i).map_err(|_| Error::Invalid("bad attribute domain"))?;
        let storage_i = attr.int("storage_type");
        let storage_type =
            i8::try_from(storage_i).map_err(|_| Error::Invalid("bad attribute storage type"))?;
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
                    let size = array.int("size");
                    let single = array.int("is_single");
                    (array.ptr("data"), size, single != 0)
                } else {
                    let bytes = blend.payload(array_block);
                    let vals = ptr_at(bytes, 0, header)?;
                    let size = i64_at(bytes, 16, header.endian)?;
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
                    let bytes = blend.payload(single_block);
                    ptr_at(bytes, 0, header)?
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

fn read_layers<'a>(
    blend: &'a Blend<'a>,
    mesh: Value<'a>,
    field_names: &[&str],
) -> Result<Vec<RawLayer<'a>>> {
    let Some(custom) = field_names.iter().find_map(|name| mesh.field(name)) else {
        return Ok(Vec::new());
    };
    let count_i = custom.int("totlayer");
    if count_i <= 0 {
        return Ok(Vec::new());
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
    let header = blend.header();
    let mut layers = Vec::new();
    if block.sdna != 0 {
        if count > block.count {
            return Err(Error::Invalid("bad custom data layer count"));
        }
        layers = vec_capacity(count)?;
        for layer in custom.array("layers").take(count) {
            let layer_type_i = layer.int("type");
            let layer_type = i32::try_from(layer_type_i)
                .map_err(|_| Error::Invalid("bad custom data layer type"))?;
            let name = layer.string("name");
            let data_ptr = layer.ptr("data");
            let bytes = if data_ptr == 0 {
                &[][..]
            } else {
                custom
                    .block(data_ptr)
                    .map(|b| blend.payload(b))
                    .ok_or(Error::Invalid("missing custom data layer data"))?
            };
            layers.push(RawLayer {
                layer_type,
                name,
                old: data_ptr,
                bytes,
            });
        }
        return Ok(layers);
    }
    let layout = CustomDataLayerLayout::new(blend.dna(), header)?;
    let need = count
        .checked_mul(layout.stride)
        .ok_or(Error::Invalid("custom data layers too large"))?;
    let bytes = blend.payload(block);
    if bytes.len() < need {
        return Err(Error::Invalid("truncated custom data layers"));
    }
    for index in 0..count {
        let start = index
            .checked_mul(layout.stride)
            .ok_or(Error::Invalid("custom data layers too large"))?;
        let layer = slice_at(bytes, start, layout.stride)?;
        let layer_type = i32_at(layer, layout.ty, header.endian)?;
        let name_bytes = slice_at(layer, layout.name, layout.name_size)?;
        let name = std::str::from_utf8(
            name_bytes
                .split(|&byte| byte == 0)
                .next()
                .unwrap_or_default(),
        )
        .unwrap_or_default();
        let data_ptr = ptr_at(layer, layout.data, header)?;
        let data = if data_ptr == 0 {
            &[][..]
        } else {
            custom
                .block(data_ptr)
                .map(|b| blend.payload(b))
                .ok_or(Error::Invalid("missing custom data layer data"))?
        };
        layers.push(RawLayer {
            layer_type,
            name,
            old: data_ptr,
            bytes: data,
        });
    }
    Ok(layers)
}

fn layer_count(
    expected: Option<usize>,
    layer: &RawLayer<'_>,
    stride: usize,
    offset: usize,
) -> Result<usize> {
    let count = match expected {
        Some(count) => count,
        None => {
            if stride == 0 {
                return Err(Error::Invalid("invalid layer stride"));
            }
            layer.bytes.len() / stride
        }
    };
    let need = count
        .checked_mul(stride)
        .and_then(|value| value.checked_add(offset))
        .ok_or(Error::Invalid("mesh too large"))?;
    if layer.bytes.len() < need {
        return Err(Error::Invalid("truncated custom data layer"));
    }
    Ok(count)
}

fn decode_layer_f32<const N: usize>(
    layer: &RawLayer<'_>,
    count: usize,
    stride: usize,
    offset: usize,
    endian: Endian,
) -> Result<Vec<[f32; N]>> {
    let mut out = vec_capacity(count)?;
    let bytes_len = N.checked_mul(4).ok_or(Error::Invalid("mesh too large"))?;
    for index in 0..count {
        let start = index
            .checked_mul(stride)
            .and_then(|value| value.checked_add(offset))
            .ok_or(Error::Invalid("mesh too large"))?;
        let bytes = slice_at(layer.bytes, start, bytes_len)?;
        out.push(decode_f32::<N>(bytes, endian)?);
    }
    Ok(out)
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

fn decode_f32<const N: usize>(bytes: &[u8], endian: Endian) -> Result<[f32; N]> {
    let need = N.checked_mul(4).ok_or(Error::Invalid("mesh too large"))?;
    if bytes.len() < need {
        return Err(Error::Invalid("truncated float data"));
    }
    let mut out = [0f32; N];
    for (index, slot) in out.iter_mut().enumerate() {
        let start = index
            .checked_mul(4)
            .ok_or(Error::Invalid("mesh too large"))?;
        *slot = f32_at(bytes, start, endian)?;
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

fn read_unsigned(bytes: &[u8], at: usize, width: usize, endian: Endian) -> Result<u64> {
    match width {
        1 => Ok(u64::from(slice_at(bytes, at, 1)?[0])),
        2 => Ok(u64::from(u16_at(bytes, at, endian)?)),
        4 => Ok(u64::from(u32_at(bytes, at, endian)?)),
        8 => u64_at(bytes, at, endian),
        _ => Err(Error::Invalid("invalid legacy mesh field width")),
    }
}

fn read_signed(bytes: &[u8], at: usize, width: usize, endian: Endian) -> Result<i64> {
    match width {
        1 => Ok(i64::from(i8::from_ne_bytes([slice_at(bytes, at, 1)?[0]]))),
        2 => Ok(i64::from(i16_at(bytes, at, endian)?)),
        4 => Ok(i64::from(i32_at(bytes, at, endian)?)),
        8 => i64_at(bytes, at, endian),
        _ => Err(Error::Invalid("invalid legacy mesh field width")),
    }
}

fn u16_at(bytes: &[u8], at: usize, endian: Endian) -> Result<u16> {
    let raw: [u8; 2] = slice_at(bytes, at, 2)?
        .try_into()
        .map_err(|_| Error::Invalid("truncated mesh data"))?;
    Ok(endian.u16(raw))
}

fn i16_at(bytes: &[u8], at: usize, endian: Endian) -> Result<i16> {
    Ok(u16_at(bytes, at, endian)? as i16)
}

fn u32_at(bytes: &[u8], at: usize, endian: Endian) -> Result<u32> {
    let raw: [u8; 4] = slice_at(bytes, at, 4)?
        .try_into()
        .map_err(|_| Error::Invalid("truncated mesh data"))?;
    Ok(endian.u32(raw))
}

fn i32_at(bytes: &[u8], at: usize, endian: Endian) -> Result<i32> {
    Ok(u32_at(bytes, at, endian)? as i32)
}

fn u64_at(bytes: &[u8], at: usize, endian: Endian) -> Result<u64> {
    let raw: [u8; 8] = slice_at(bytes, at, 8)?
        .try_into()
        .map_err(|_| Error::Invalid("truncated mesh data"))?;
    Ok(endian.u64(raw))
}

fn i64_at(bytes: &[u8], at: usize, endian: Endian) -> Result<i64> {
    Ok(u64_at(bytes, at, endian)? as i64)
}

fn f32_at(bytes: &[u8], at: usize, endian: Endian) -> Result<f32> {
    let raw: [u8; 4] = slice_at(bytes, at, 4)?
        .try_into()
        .map_err(|_| Error::Invalid("truncated mesh data"))?;
    Ok(endian.f32(raw))
}

fn ptr_at(bytes: &[u8], at: usize, header: Header) -> Result<u64> {
    match header.pointer_size {
        4 => Ok(u64::from(u32_at(bytes, at, header.endian)?)),
        8 => u64_at(bytes, at, header.endian),
        _ => Err(Error::Invalid("invalid pointer size")),
    }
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
