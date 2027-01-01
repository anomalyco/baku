//! Typed polygon-mesh extraction for Blender 5.0+ files, plus native mesh
//! cache, Alembic and OpenUSD readers over the pure-Blood `ba_data` hook.

use super::{Blend, Error};
use crate::wire::{R, W};
use std::sync::Arc;

const OP_MESH_LIST: u32 = 0x0180;
const OP_MESH_GET: u32 = 0x0181;
const OP_MESH_GENERIC_ATTRS: u32 = 0x0182;
const OP_MESH_BEVEL_WEIGHTS: u32 = 0x0183;
const OP_MESH_SELECTED_FACES: u32 = 0x0184;
const OP_MESH_SET_POSITIONS_PLAN: u32 = 0x0185;

pub(crate) const OP_CACHE_READ_FILE: u32 = 0x0190;
pub(crate) const OP_CACHE_MESH_CACHE_TYPE: u32 = 0x0191;
pub(crate) const OP_CACHE_MDD: u32 = 0x0192;
pub(crate) const OP_CACHE_PC2: u32 = 0x0193;
pub(crate) const OP_CACHE_PARSE_BPHYS: u32 = 0x0194;
pub(crate) const OP_CACHE_PARSE_BPHYS_PARTICLES: u32 = 0x0195;
pub(crate) const OP_CACHE_SHARPNESS: u32 = 0x0196;
pub(crate) const OP_CACHE_AXIS: u32 = 0x0197;
pub(crate) const OP_ABC_PARSE: u32 = 0x0198;
pub(crate) const OP_ABC_MESH_PATHS: u32 = 0x0199;
pub(crate) const OP_ABC_FIXED_INFO: u32 = 0x019A;
pub(crate) const OP_ABC_POSITIONS_AT: u32 = 0x019B;
pub(crate) const OP_ABC_READ_MESH: u32 = 0x019C;
pub(crate) const OP_ABC_READ_ALEMBIC_MESH: u32 = 0x019D;
pub(crate) const OP_ABC_ALEMBIC_POSITIONS: u32 = 0x019E;
pub(crate) const OP_ABC_RELEASE: u32 = 0x019F;
pub(crate) const OP_USD_PARSE: u32 = 0x01A0;
pub(crate) const OP_USD_READ_MESH: u32 = 0x01A1;
pub(crate) const OP_USD_POSITIONS_AT: u32 = 0x01A2;
pub(crate) const OP_USD_READ_USD_MESH: u32 = 0x01A3;
pub(crate) const OP_USD_RELEASE: u32 = 0x01A4;

pub(crate) fn decode_error(rc: i32, out: &[u8]) -> Error {
    if rc == 1 && !out.is_empty() {
        let msg = String::from_utf8_lossy(&out[1..]).into_owned();
        return match out[0] {
            0 => Error::Invalid(msg),
            1 => Error::Io(std::io::Error::other(msg)),
            _ => Error::Invalid(msg),
        };
    }
    Error::Invalid(String::from_utf8_lossy(out).into_owned())
}

pub(crate) fn decode_str_err(rc: i32, out: &[u8]) -> String {
    let _ = rc;
    String::from_utf8_lossy(out).into_owned()
}

fn inline_error(tag: u8, msg: String) -> Error {
    match tag {
        1 => Error::Io(std::io::Error::other(msg)),
        _ => Error::Invalid(msg),
    }
}

fn to_usize(v: u64) -> usize {
    usize::try_from(v).unwrap_or(usize::MAX)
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
    /// Blender's name for the domain.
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

fn domain_tag(d: MeshDomain) -> u8 {
    match d {
        MeshDomain::Point => 0,
        MeshDomain::Edge => 1,
        MeshDomain::Face => 2,
        MeshDomain::Corner => 3,
        MeshDomain::Other => 4,
    }
}

fn read_domain(r: &mut R<'_>) -> std::result::Result<MeshDomain, String> {
    match r.u8()? {
        0 => Ok(MeshDomain::Point),
        1 => Ok(MeshDomain::Edge),
        2 => Ok(MeshDomain::Face),
        3 => Ok(MeshDomain::Corner),
        4 => Ok(MeshDomain::Other),
        _ => Err("invalid mesh domain".to_owned()),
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
    pub values: Arc<[[f32; 2]]>,
}

/// A named color attribute, converted to linear RGBA floats.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ColorAttribute {
    pub name: String,
    pub domain: MeshDomain,
    pub values: Vec<[f32; 4]>,
}

/// Stored normal layers.
#[derive(Clone, Debug)]
pub enum CustomNormals {
    Float(MeshDomain, Vec<[f32; 3]>),
    Encoded(MeshDomain, Vec<[i16; 2]>),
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
    pub uvs: Arc<[[f32; 2]]>,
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
    /// Angle-weighted vertex normals.
    pub normals: Vec<[f32; 3]>,
    /// All color attributes, byte colors decoded from sRGB to linear.
    pub colors: Vec<ColorAttribute>,
}

impl Mesh {
    /// Coordinates of a named UV/float2 layer.
    pub fn uv_map(&self, name: &str) -> Option<&Float2Attribute> {
        self.uv_maps.iter().find(|layer| layer.name == name)
    }

    /// Number of faces represented by `face_offsets`.
    pub fn face_count(&self) -> usize {
        self.face_offsets.len().saturating_sub(1)
    }

    /// Vertex indices of one face, or `None` when the face index is invalid.
    pub fn face_verts(&self, face: usize) -> Option<&[i32]> {
        let start = usize::try_from(*self.face_offsets.get(face)?).ok()?;
        let end = usize::try_from(*self.face_offsets.get(face.checked_add(1)?)?).ok()?;
        self.corner_verts.get(start..end)
    }
}

pub(crate) fn write_mesh(w: &mut W, m: &Mesh) {
    w.u64(m.old);
    w.str(&m.name);
    w.f32_3s(&m.positions);
    w.u64(m.edges.len() as u64);
    for e in &m.edges {
        w.i32(e[0]);
        w.i32(e[1]);
    }
    w.i32s(&m.corner_verts);
    w.i32s(&m.corner_edges);
    w.i32s(&m.face_offsets);
    write_float2_attrs(w, &m.uv_maps);
    if let Some(idx) = m.uv_maps.iter().position(|l| Arc::ptr_eq(&l.values, &m.uvs)) {
        w.opt_u64(Some(idx as u64));
    } else {
        w.opt_u64(None);
        w.f32_2s(&m.uvs);
    }
    write_float2_attrs(w, &m.float2_attributes);
    w.i32s(&m.material_indices);
    w.bools(&m.sharp_face);
    w.bools(&m.sharp_edge);
    w.strs(&m.vertex_groups);
    w.u64(m.weights.len() as u64);
    for grp in &m.weights {
        w.u64(grp.len() as u64);
        for &(group, weight) in grp {
            w.u32(group);
            w.f32(weight);
        }
    }
    match &m.custom_normals {
        None => w.u8(0),
        Some(CustomNormals::Float(domain, values)) => {
            w.u8(1);
            w.u8(domain_tag(*domain));
            w.f32_3s(values);
        }
        Some(CustomNormals::Encoded(domain, values)) => {
            w.u8(2);
            w.u8(domain_tag(*domain));
            w.u64(values.len() as u64);
            for p in values {
                w.i16(p[0]);
                w.i16(p[1]);
            }
        }
    }
    w.f32_3s(&m.normals);
    w.u64(m.colors.len() as u64);
    for c in &m.colors {
        w.str(&c.name);
        w.u8(domain_tag(c.domain));
        w.f32_4s(&c.values);
    }
}

fn write_float2_attrs(w: &mut W, xs: &[Float2Attribute]) {
    w.u64(xs.len() as u64);
    for a in xs {
        w.str(&a.name);
        w.u8(domain_tag(a.domain));
        w.f32_2s(&a.values);
    }
}

fn read_float2_attrs(r: &mut R<'_>) -> std::result::Result<Vec<Float2Attribute>, String> {
    let n = r.count(1)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let name = r.str()?;
        let domain = read_domain(r)?;
        let values = Arc::from(r.f32_2s()?);
        out.push(Float2Attribute {
            name,
            domain,
            values,
        });
    }
    Ok(out)
}

pub(crate) fn write_mesh_shape(w: &mut W, m: &Mesh) {
    w.u64(m.old);
    w.u64(m.positions.len() as u64);
    w.u64(m.edges.len() as u64);
    w.u64(m.corner_verts.len() as u64);
    w.u64(m.corner_edges.len() as u64);
    w.u64(m.face_offsets.len() as u64);
}

pub(crate) fn read_mesh(r: &mut R<'_>) -> std::result::Result<Mesh, String> {
    let old = r.u64()?;
    let name = r.str()?;
    let positions = r.f32_3s()?;
    let ne = r.count(8)?;
    let mut edges = Vec::with_capacity(ne);
    for _ in 0..ne {
        let a = r.i32()?;
        let b = r.i32()?;
        edges.push([a, b]);
    }
    let corner_verts = r.i32s()?;
    let corner_edges = r.i32s()?;
    let face_offsets = r.i32s()?;
    let uv_maps = read_float2_attrs(r)?;
    let uvs: Arc<[[f32; 2]]> = match r.opt_u64()? {
        Some(idx) => {
            let i = usize::try_from(idx).map_err(|_| "active_uv_index overflow".to_owned())?;
            Arc::clone(
                &uv_maps
                    .get(i)
                    .ok_or_else(|| "active_uv_index out of range".to_owned())?
                    .values,
            )
        }
        None => Arc::from(r.f32_2s()?),
    };
    let mut float2_attributes = read_float2_attrs(r)?;
    for attr in &mut float2_attributes {
        if attr.domain == MeshDomain::Corner
            && let Some(uv) = uv_maps.iter().find(|u| {
                u.name == attr.name
                    && u.values.len() == attr.values.len()
                    && u.values.iter().zip(attr.values.iter()).all(|(a, b)| {
                        a[0].to_bits() == b[0].to_bits() && a[1].to_bits() == b[1].to_bits()
                    })
            })
        {
            attr.values = Arc::clone(&uv.values);
        }
    }
    let material_indices = r.i32s()?;
    let sharp_face = r.bools()?;
    let sharp_edge = r.bools()?;
    let vertex_groups = r.strs()?;
    let ng = r.count(8)?;
    let mut weights = Vec::with_capacity(ng);
    for _ in 0..ng {
        let nm = r.count(8)?;
        let mut grp = Vec::with_capacity(nm);
        for _ in 0..nm {
            let gidx = r.u32()?;
            let wt = r.f32()?;
            grp.push((gidx, wt));
        }
        weights.push(grp);
    }
    let ctag = r.u8()?;
    let custom_normals = match ctag {
        0 => None,
        1 => {
            let domain = read_domain(r)?;
            Some(CustomNormals::Float(domain, r.f32_3s()?))
        }
        2 => {
            let domain = read_domain(r)?;
            let n = r.count(4)?;
            let mut vals = Vec::with_capacity(n);
            for _ in 0..n {
                let a = r.i16()?;
                let b = r.i16()?;
                vals.push([a, b]);
            }
            Some(CustomNormals::Encoded(domain, vals))
        }
        _ => return Err("invalid custom normals tag".to_owned()),
    };
    let normals = r.f32_3s()?;
    let nc = r.count(1)?;
    let mut colors = Vec::with_capacity(nc);
    for _ in 0..nc {
        let name = r.str()?;
        let domain = read_domain(r)?;
        let values = r.f32_4s()?;
        colors.push(ColorAttribute {
            name,
            domain,
            values,
        });
    }
    Ok(Mesh {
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
        custom_normals,
        normals,
        colors,
    })
}

pub(crate) fn read_mesh_opt(r: &mut R<'_>) -> std::result::Result<Option<Mesh>, String> {
    if r.bool()? {
        Ok(Some(read_mesh(r)?))
    } else {
        Ok(None)
    }
}

pub(crate) fn read_generic_attrs(
    r: &mut R<'_>,
) -> std::result::Result<Vec<GenericAttribute>, String> {
    let n = r.count(1)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let name = r.str()?;
        let domain = read_domain(r)?;
        let values = match r.u8()? {
            0 => AttributeValues::Bool(r.bools()?),
            1 => AttributeValues::Int(r.i32s()?),
            2 => AttributeValues::Float(r.f32s()?),
            3 => AttributeValues::Vector(r.f32_3s()?),
            _ => return Err("invalid attribute values tag".to_owned()),
        };
        let single = r.bool()?;
        out.push(GenericAttribute {
            name,
            domain,
            values,
            single,
        });
    }
    Ok(out)
}

pub(crate) type MeshFrameParts = (Mesh, Vec<GenericAttribute>, Option<Vec<[f32; 3]>>, bool);

pub(crate) fn read_mesh_frame_parts(
    r: &mut R<'_>,
) -> std::result::Result<MeshFrameParts, String> {
    let mesh = read_mesh(r)?;
    let attrs = read_generic_attrs(r)?;
    let velocities = read_opt_f32_3s(r)?;
    let topology_varying = r.bool()?;
    Ok((mesh, attrs, velocities, topology_varying))
}

pub(crate) fn read_opt_f32_3s(r: &mut R<'_>) -> std::result::Result<Option<Vec<[f32; 3]>>, String> {
    if r.bool()? {
        Ok(Some(r.f32_3s()?))
    } else {
        Ok(None)
    }
}

fn read_opt_u32s(r: &mut R<'_>) -> std::result::Result<Option<Vec<u32>>, String> {
    if r.bool()? {
        Ok(Some(r.u32s()?))
    } else {
        Ok(None)
    }
}

fn read_opt_f32s(r: &mut R<'_>) -> std::result::Result<Option<Vec<f32>>, String> {
    if r.bool()? {
        Ok(Some(r.f32s()?))
    } else {
        Ok(None)
    }
}

fn read_opt_f32_4s(r: &mut R<'_>) -> std::result::Result<Option<Vec<[f32; 4]>>, String> {
    if r.bool()? {
        Ok(Some(r.f32_4s()?))
    } else {
        Ok(None)
    }
}

pub(crate) fn read_opt_bools(r: &mut R<'_>) -> std::result::Result<Option<Vec<bool>>, String> {
    if r.bool()? {
        Ok(Some(r.bools()?))
    } else {
        Ok(None)
    }
}

pub(crate) fn write_seq_opts(w: &mut W, o: &cache::MeshSeqReadOptions<'_>) {
    w.bool(o.read_vert);
    w.bool(o.read_poly);
    w.bool(o.read_uv);
    w.bool(o.read_color);
    w.bool(o.read_attributes);
    w.bool(o.interpolate);
    w.f32(o.scale);
    w.str(o.velocity_name);
    w.f32(o.velocity_factor);
    w.strs(o.material_names);
}

pub(crate) fn read_bphys(r: &mut R<'_>) -> std::result::Result<cache::BphysParticleFrame, String> {
    let totpoint = to_usize(r.u64()?);
    let indices = read_opt_u32s(r)?;
    let locations = read_opt_f32_3s(r)?;
    let velocities = read_opt_f32_3s(r)?;
    let rotations = read_opt_f32_4s(r)?;
    let avelocities = read_opt_f32_3s(r)?;
    let sizes = read_opt_f32s(r)?;
    let times = read_opt_f32_3s(r)?;
    Ok(cache::BphysParticleFrame {
        totpoint,
        indices,
        locations,
        velocities,
        rotations,
        avelocities,
        sizes,
        times,
    })
}

impl Blend<'_> {
    /// Extract every mesh ID in file order. A malformed mesh yields one
    /// `Err` item and iteration continues with the next ID.
    pub fn meshes(&self) -> impl Iterator<Item = std::result::Result<Mesh, Error>> + '_ {
        let mut w = W::new();
        w.u64(self.handle());
        let (rc, out) = self.call(OP_MESH_LIST, &w.buf);
        let mut items: Vec<std::result::Result<Mesh, Error>> = Vec::new();
        if rc != 0 {
            items.push(Err(decode_error(rc, &out)));
            return items.into_iter();
        }
        let mut r = R::new(&out);
        if let Err(msg) = read_mesh_list(&mut r, &mut items) {
            items.push(Err(Error::Invalid(msg)));
        }
        items.into_iter()
    }

    /// Read one mesh without materializing unrelated meshes in the same file.
    pub fn mesh(&self, old: u64) -> std::result::Result<Mesh, Error> {
        let mut w = W::new();
        w.u64(self.handle());
        w.u64(old);
        let (rc, out) = self.call(OP_MESH_GET, &w.buf);
        if rc != 0 {
            return Err(decode_error(rc, &out));
        }
        let mut r = R::new(&out);
        read_mesh(&mut r).map_err(Error::Invalid)
    }

    /// Decode the boolean, integer, float and vector attributes stored in
    /// the mesh's `AttributeStorage`, except positions and topology.
    pub fn generic_attributes(
        &self,
        mesh: &Mesh,
    ) -> std::result::Result<(Vec<GenericAttribute>, bool), Error> {
        let mut w = W::new();
        w.u64(self.handle());
        write_mesh_shape(&mut w, mesh);
        let (rc, out) = self.call(OP_MESH_GENERIC_ATTRS, &w.buf);
        if rc != 0 {
            return Err(decode_error(rc, &out));
        }
        let mut r = R::new(&out);
        let complete = r.bool().map_err(Error::Invalid)?;
        let attrs = read_generic_attrs(&mut r).map_err(Error::Invalid)?;
        Ok((attrs, complete))
    }

    /// Fetch an edge-domain bevel weight attribute from `AttributeStorage`.
    pub fn bevel_weights(
        &self,
        mesh: &Mesh,
        name: &str,
    ) -> std::result::Result<Option<Vec<f32>>, Error> {
        let mut w = W::new();
        w.u64(self.handle());
        write_mesh_shape(&mut w, mesh);
        w.str(name);
        let (rc, out) = self.call(OP_MESH_BEVEL_WEIGHTS, &w.buf);
        if rc != 0 {
            return Err(decode_error(rc, &out));
        }
        let mut r = R::new(&out);
        read_opt_f32s(&mut r).map_err(Error::Invalid)
    }

    /// Fetch the face selection (`.select_poly`) from `AttributeStorage`.
    pub fn selected_faces(&self, mesh: &Mesh) -> std::result::Result<Option<Vec<bool>>, Error> {
        let mut w = W::new();
        w.u64(self.handle());
        write_mesh_shape(&mut w, mesh);
        let (rc, out) = self.call(OP_MESH_SELECTED_FACES, &w.buf);
        if rc != 0 {
            return Err(decode_error(rc, &out));
        }
        let mut r = R::new(&out);
        read_opt_bools(&mut r).map_err(Error::Invalid)
    }

    /// Replace all vertex positions of the mesh at `old` in place inside its
    /// `AttributeStorage` `position` attribute. No block is resized.
    pub fn set_positions(
        &mut self,
        old: u64,
        positions: &[[f32; 3]],
    ) -> std::result::Result<(), Error> {
        let mut w = W::new();
        w.u64(self.handle());
        w.u64(old);
        w.f32_3s(positions);
        let (rc, out) = self.call(OP_MESH_SET_POSITIONS_PLAN, &w.buf);
        if rc != 0 {
            return Err(decode_error(rc, &out));
        }
        let mut r = R::new(&out);
        if !r.bool().map_err(Error::Invalid)? {
            return Ok(());
        }
        let owner = r.u64().map_err(Error::Invalid)?;
        let target = r.u64().map_err(Error::Invalid)?;
        let bytes = r.bytes().map_err(Error::Invalid)?;
        let dst = self.data_mut_in(owner, target)?;
        if bytes.len() > dst.len() {
            return Err(Error::Invalid("truncated position data".to_owned()));
        }
        dst[..bytes.len()].copy_from_slice(&bytes);
        Ok(())
    }
}

fn read_mesh_list(
    r: &mut R<'_>,
    items: &mut Vec<std::result::Result<Mesh, Error>>,
) -> std::result::Result<(), String> {
    let n = r.count(1)?;
    for _ in 0..n {
        if r.bool()? {
            items.push(Ok(read_mesh(r)?));
        } else {
            let tag = r.u8()?;
            let msg = r.str()?;
            items.push(Err(inline_error(tag, msg)));
        }
    }
    Ok(())
}

pub(crate) struct SlotHandle {
    pub(crate) handle: u64,
    pub(crate) release_op: u32,
}

impl Drop for SlotHandle {
    fn drop(&mut self) {
        if self.handle != 0 && crate::hook::is_installed() {
            let mut w = W::new();
            w.u64(self.handle);
            let _ = crate::hook::call(self.release_op, &w.buf, &[], &[]);
        }
    }
}

pub mod cache {
    use super::{
        GenericAttribute, Mesh, SlotHandle, decode_str_err, read_bphys, read_mesh_frame_parts,
        read_opt_f32_3s, write_seq_opts,
    };
    use crate::hook;
    use crate::wire::{R, W};
    use std::path::Path;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum MeshCacheFormat {
        Mdd,
        Pc2,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum PointCacheKind {
        SoftBody = 0,
        Particles = 1,
        Cloth = 2,
    }

    /// Decoded single-frame particle point cache (`.bphys` or embedded `PTCacheMem`).
    #[derive(Clone, Debug, Default)]
    pub struct BphysParticleFrame {
        pub totpoint: usize,
        pub indices: Option<Vec<u32>>,
        pub locations: Option<Vec<[f32; 3]>>,
        pub velocities: Option<Vec<[f32; 3]>>,
        /// Quaternions in Blender `[w, x, y, z]` order.
        pub rotations: Option<Vec<[f32; 4]>>,
        pub avelocities: Option<Vec<[f32; 3]>>,
        pub sizes: Option<Vec<f32>>,
        /// `[time, dietime, lifetime]` per cached particle.
        pub times: Option<Vec<[f32; 3]>>,
    }

    /// Read a regular cache file, validating sample spans in the decoder.
    pub fn read_file_bounded(path: &Path) -> Option<Vec<u8>> {
        let mut w = W::new();
        if w.try_path(path).is_err() {
            return None;
        }
        let (rc, out) = hook::call(super::OP_CACHE_READ_FILE, &w.buf, &[], &[]);
        if rc != 0 {
            return None;
        }
        let mut r = R::new(&out);
        if r.bool().ok()? {
            r.bytes().ok()
        } else {
            None
        }
    }

    fn read_positions_opt(rc: i32, out: &[u8]) -> Option<Vec<[f32; 3]>> {
        if rc != 0 {
            return None;
        }
        let mut r = R::new(out);
        read_opt_f32_3s(&mut r).ok().flatten()
    }

    /// Read an MDD/PC2 mesh cache frame for `verts` vertices.
    pub fn mesh_cache_type_positions(
        data: &[u8],
        format: MeshCacheFormat,
        verts: usize,
        interp: i32,
        time: f32,
        fps: f32,
        time_mode: i32,
    ) -> Option<Vec<[f32; 3]>> {
        let mut w = W::new();
        w.u8(match format {
            MeshCacheFormat::Mdd => 0,
            MeshCacheFormat::Pc2 => 1,
        });
        w.u64(verts as u64);
        w.i32(interp);
        w.f32(time);
        w.f32(fps);
        w.i32(time_mode);
        let (rc, out) = hook::call(super::OP_CACHE_MESH_CACHE_TYPE, &w.buf, data, &[]);
        read_positions_opt(rc, &out)
    }

    /// Decode MDD (big endian header/timestamps/positions).
    pub fn mdd_positions(
        data: &[u8],
        verts: usize,
        interp: i32,
        time: f32,
        time_mode: i32,
    ) -> Option<Vec<[f32; 3]>> {
        let mut w = W::new();
        w.u64(verts as u64);
        w.i32(interp);
        w.f32(time);
        w.i32(time_mode);
        let (rc, out) = hook::call(super::OP_CACHE_MDD, &w.buf, data, &[]);
        read_positions_opt(rc, &out)
    }

    /// Decode PC2 (little endian header/positions).
    pub fn pc2_positions(
        data: &[u8],
        verts: usize,
        interp: i32,
        time: f32,
        fps: f32,
        time_mode: i32,
    ) -> Option<Vec<[f32; 3]>> {
        let mut w = W::new();
        w.u64(verts as u64);
        w.i32(interp);
        w.f32(time);
        w.f32(fps);
        w.i32(time_mode);
        let (rc, out) = hook::call(super::OP_CACHE_PC2, &w.buf, data, &[]);
        read_positions_opt(rc, &out)
    }

    /// Decode a baked saved-frame `.bphys` point cache file into positions.
    pub fn parse_bphys(data: &[u8], kind: PointCacheKind) -> Option<Vec<[f32; 3]>> {
        let mut w = W::new();
        w.u8(match kind {
            PointCacheKind::SoftBody => 0,
            PointCacheKind::Particles => 1,
            PointCacheKind::Cloth => 2,
        });
        let (rc, out) = hook::call(super::OP_CACHE_PARSE_BPHYS, &w.buf, data, &[]);
        read_positions_opt(rc, &out)
    }

    /// Decode a baked particle `.bphys` frame.
    pub fn parse_bphys_particles(data: &[u8]) -> Option<BphysParticleFrame> {
        let (rc, out) = hook::call(super::OP_CACHE_PARSE_BPHYS_PARTICLES, &[], data, &[]);
        if rc != 0 {
            return None;
        }
        let mut r = R::new(&out);
        if r.bool().ok()? {
            read_bphys(&mut r).ok()
        } else {
            None
        }
    }

    /// Blender `BKE_subdiv_sharpness_to_crease_f`.
    pub fn sharpness_to_crease(sharpness: f32) -> f32 {
        let mut w = W::new();
        w.f32(sharpness);
        let (rc, out) = hook::call(super::OP_CACHE_SHARPNESS, &w.buf, &[], &[]);
        if rc != 0 {
            return 0.0;
        }
        let mut r = R::new(&out);
        r.f32().unwrap_or(0.0)
    }

    /// Read options shared by Alembic Ogawa and USD `MESH_SEQUENCE_CACHE` readers.
    #[derive(Clone, Copy, Debug)]
    pub struct MeshSeqReadOptions<'a> {
        pub read_vert: bool,
        pub read_poly: bool,
        pub read_uv: bool,
        pub read_color: bool,
        pub read_attributes: bool,
        pub interpolate: bool,
        /// Uniform scale applied to positions and velocities (1.0 preserves local cache space).
        pub scale: f32,
        /// Velocity attribute name from `CacheFile.velocity_name`.
        pub velocity_name: &'a str,
        /// Multiplier converting cached velocity values to Blender's units/second.
        pub velocity_factor: f32,
        /// Material slot names on the owning Blender object.
        pub material_names: &'a [String],
    }

    impl Default for MeshSeqReadOptions<'_> {
        fn default() -> Self {
            Self {
                read_vert: true,
                read_poly: true,
                read_uv: true,
                read_color: true,
                read_attributes: true,
                interpolate: false,
                scale: 1.0,
                velocity_name: "",
                velocity_factor: 1.0,
                material_names: &[],
            }
        }
    }

    /// Summary of a constant-topology Alembic mesh.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct AlembicFixedTopoInfo {
        pub face_count: usize,
        pub corner_count: usize,
        pub has_extra_layers: bool,
        pub has_varying_extra_layers: bool,
        pub has_velocities: bool,
    }

    /// One evaluated frame of an Alembic Ogawa `PolyMesh` or `SubD` primitive.
    #[derive(Clone, Debug)]
    pub struct AlembicMeshFrame {
        pub mesh: Mesh,
        pub generic_attributes: Vec<GenericAttribute>,
        /// Per-vertex velocities in Z-up object-local units/second.
        pub velocities: Option<Vec<[f32; 3]>>,
        /// True when `.faceCounts` or `.faceIndices` vary across samples in the archive.
        pub topology_varying: bool,
    }

    /// Parsed, reusable index of an Alembic Ogawa archive.
    pub struct AlembicArchive {
        inner: std::sync::Arc<SlotHandle>,
    }

    impl std::fmt::Debug for AlembicArchive {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("AlembicArchive")
                .field("handle", &self.inner.handle)
                .finish()
        }
    }

    fn read_frame_parts(rc: i32, out: &[u8]) -> std::result::Result<AlembicMeshFrame, String> {
        if rc != 0 {
            return Err(decode_str_err(rc, out));
        }
        let mut r = R::new(out);
        let (mesh, generic_attributes, velocities, topology_varying) =
            read_mesh_frame_parts(&mut r)?;
        Ok(AlembicMeshFrame {
            mesh,
            generic_attributes,
            velocities,
            topology_varying,
        })
    }

    fn read_positions_opt_result(rc: i32, out: &[u8]) -> Option<Vec<[f32; 3]>> {
        read_positions_opt(rc, out)
    }

    impl AlembicArchive {
        /// Parse an Alembic Ogawa archive header, time samplings, and indexed metadata.
        pub fn parse(data: &[u8]) -> std::result::Result<Self, String> {
            let (rc, out) = hook::call(super::OP_ABC_PARSE, &[], data, &[]);
            if rc != 0 {
                return Err(decode_str_err(rc, &out));
            }
            let mut r = R::new(&out);
            let handle = r.u64()?;
            Ok(Self {
                inner: std::sync::Arc::new(SlotHandle {
                    handle,
                    release_op: super::OP_ABC_RELEASE,
                }),
            })
        }

        /// Return the mesh paths present in the archive.
        pub fn mesh_paths(&self, data: &[u8]) -> Vec<String> {
            let mut w = W::new();
            w.u64(self.inner.handle);
            let (rc, out) = hook::call(super::OP_ABC_MESH_PATHS, &w.buf, data, &[]);
            if rc != 0 {
                return Vec::new();
            }
            let mut r = R::new(&out);
            r.strs().unwrap_or_default()
        }

        /// Return constant-topology metadata if `object_path` has constant topology.
        pub fn fixed_topology_info(
            &self,
            data: &[u8],
            object_path: &str,
        ) -> Option<AlembicFixedTopoInfo> {
            let mut w = W::new();
            w.u64(self.inner.handle);
            w.str(object_path);
            let (rc, out) = hook::call(super::OP_ABC_FIXED_INFO, &w.buf, data, &[]);
            if rc != 0 {
                return None;
            }
            let mut r = R::new(&out);
            if !r.bool().ok()? {
                return None;
            }
            Some(AlembicFixedTopoInfo {
                face_count: usize::try_from(r.u64().ok()?).unwrap_or(usize::MAX),
                corner_count: usize::try_from(r.u64().ok()?).unwrap_or(usize::MAX),
                has_extra_layers: r.bool().ok()?,
                has_varying_extra_layers: r.bool().ok()?,
                has_velocities: r.bool().ok()?,
            })
        }

        /// Fast path: read only `P` positions (converted from Alembic Y-up to Blender Z-up).
        pub fn positions_at(
            &self,
            data: &[u8],
            object_path: &str,
            time: f64,
            interpolate: bool,
        ) -> Option<Vec<[f32; 3]>> {
            let mut w = W::new();
            w.u64(self.inner.handle);
            w.str(object_path);
            w.f64(time);
            w.bool(interpolate);
            let (rc, out) = hook::call(super::OP_ABC_POSITIONS_AT, &w.buf, data, &[]);
            read_positions_opt_result(rc, &out)
        }

        /// Read a complete `PolyMesh` or `SubD` frame at `time` (in seconds).
        pub fn read_mesh(
            &self,
            data: &[u8],
            object_path: &str,
            time: f64,
            opts: &MeshSeqReadOptions<'_>,
        ) -> std::result::Result<AlembicMeshFrame, String> {
            let mut w = W::new();
            w.u64(self.inner.handle);
            w.str(object_path);
            w.f64(time);
            write_seq_opts(&mut w, opts);
            let (rc, out) = hook::call(super::OP_ABC_READ_MESH, &w.buf, data, &[]);
            read_frame_parts(rc, &out)
        }
    }

    /// Read a complete `PolyMesh` or `SubD` frame from an Ogawa Alembic archive.
    pub fn read_alembic_mesh(
        data: &[u8],
        object_path: &str,
        time: f64,
        opts: &MeshSeqReadOptions<'_>,
    ) -> std::result::Result<AlembicMeshFrame, String> {
        let mut w = W::new();
        w.str(object_path);
        w.f64(time);
        write_seq_opts(&mut w, opts);
        let (rc, out) = hook::call(super::OP_ABC_READ_ALEMBIC_MESH, &w.buf, data, &[]);
        read_frame_parts(rc, &out)
    }

    /// Read cached PolyMesh `"P"` positions from an Ogawa Alembic archive at `time`.
    pub fn alembic_positions(
        data: &[u8],
        object_path: &str,
        time: f64,
        interpolate: bool,
    ) -> Option<Vec<[f32; 3]>> {
        let mut w = W::new();
        w.str(object_path);
        w.f64(time);
        w.bool(interpolate);
        let (rc, out) = hook::call(super::OP_ABC_ALEMBIC_POSITIONS, &w.buf, data, &[]);
        read_positions_opt(rc, &out)
    }

    /// Axis conversion matrix for MeshCache forward/up axes (source to Y/Z).
    pub fn axis_conversion(forward: i64, up: i64) -> Option<[[f32; 3]; 3]> {
        let mut w = W::new();
        w.i64(forward);
        w.i64(up);
        let (rc, out) = hook::call(super::OP_CACHE_AXIS, &w.buf, &[], &[]);
        if rc != 0 {
            return None;
        }
        let mut r = R::new(&out);
        if r.bool().ok()? { r.mat3().ok() } else { None }
    }
}

pub mod usd {
    use super::cache::MeshSeqReadOptions;
    use super::{
        GenericAttribute, Mesh, SlotHandle, decode_str_err, read_mesh_frame_parts, read_opt_f32_3s,
        write_seq_opts,
    };
    use crate::hook;
    use crate::wire::{R, W};
    use std::sync::Arc;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum UsdInterpolation {
        Constant,
        Uniform,
        Varying,
        Vertex,
        FaceVarying,
    }

    /// Parsed, reusable OpenUSD (`.usda` or `.usdc`) stage.
    #[derive(Clone)]
    pub struct UsdStage {
        inner: Arc<SlotHandle>,
    }

    impl std::fmt::Debug for UsdStage {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("UsdStage")
                .field("handle", &self.inner.handle)
                .finish()
        }
    }

    impl Default for UsdStage {
        fn default() -> Self {
            Self {
                inner: Arc::new(SlotHandle {
                    handle: 0,
                    release_op: super::OP_USD_RELEASE,
                }),
            }
        }
    }

    /// One evaluated frame of a USD `UsdGeomMesh` primitive.
    #[derive(Clone, Debug)]
    pub struct UsdMeshFrame {
        pub mesh: Mesh,
        pub generic_attributes: Vec<GenericAttribute>,
        pub velocities: Option<Vec<[f32; 3]>>,
        pub topology_varying: bool,
    }

    fn parse_stage(data: &[u8]) -> std::result::Result<UsdStage, String> {
        let (rc, out) = hook::call(super::OP_USD_PARSE, &[], data, &[]);
        if rc != 0 {
            return Err(decode_str_err(rc, &out));
        }
        let mut r = R::new(&out);
        let handle = r.u64()?;
        Ok(UsdStage {
            inner: Arc::new(SlotHandle {
                handle,
                release_op: super::OP_USD_RELEASE,
            }),
        })
    }

    /// Parse a USD (`.usd`, `.usda`, or `.usdc`) archive once.
    pub fn parse_usd_stage(data: &[u8]) -> std::result::Result<UsdStage, String> {
        parse_stage(data)
    }

    fn read_frame(rc: i32, out: &[u8]) -> std::result::Result<UsdMeshFrame, String> {
        if rc != 0 {
            return Err(decode_str_err(rc, out));
        }
        let mut r = R::new(out);
        let (mesh, generic_attributes, velocities, topology_varying) =
            read_mesh_frame_parts(&mut r)?;
        Ok(UsdMeshFrame {
            mesh,
            generic_attributes,
            velocities,
            topology_varying,
        })
    }

    impl UsdStage {
        /// Evaluate a `UsdGeomMesh` primitive at `time` using `opts`.
        pub fn read_mesh(
            &self,
            object_path: &str,
            time: f64,
            opts: &MeshSeqReadOptions<'_>,
        ) -> std::result::Result<UsdMeshFrame, String> {
            let mut w = W::new();
            w.u64(self.inner.handle);
            w.str(object_path);
            w.f64(time);
            write_seq_opts(&mut w, opts);
            let (rc, out) = hook::call(super::OP_USD_READ_MESH, &w.buf, &[], &[]);
            read_frame(rc, &out)
        }

        /// Fast path: read only `points` (converted to Z-up if `upAxis == "Y"`).
        pub fn positions_at(
            &self,
            object_path: &str,
            time: f64,
            interpolate: bool,
            scale: f32,
        ) -> Option<Vec<[f32; 3]>> {
            let mut w = W::new();
            w.u64(self.inner.handle);
            w.str(object_path);
            w.f64(time);
            w.bool(interpolate);
            w.f32(scale);
            let (rc, out) = hook::call(super::OP_USD_POSITIONS_AT, &w.buf, &[], &[]);
            if rc != 0 {
                return None;
            }
            let mut r = R::new(&out);
            read_opt_f32_3s(&mut r).ok().flatten()
        }
    }

    /// Read a USD (`.usd`, `.usda`, or `.usdc`) mesh primitive at `time`.
    pub fn read_usd_mesh(
        data: &[u8],
        object_path: &str,
        time: f64,
        interpolate: bool,
        scale: f32,
    ) -> std::result::Result<UsdMeshFrame, String> {
        let mut w = W::new();
        w.str(object_path);
        w.f64(time);
        w.bool(interpolate);
        w.f32(scale);
        let (rc, out) = hook::call(super::OP_USD_READ_USD_MESH, &w.buf, data, &[]);
        read_frame(rc, &out)
    }
}
