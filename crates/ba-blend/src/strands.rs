//! Bounded native Hair/Curves (`CV`) and PointCloud (`PT`) readers that
//! tessellate stored geometry into renderable surfaces.
//!
//! Curves are read from 5.x `AttributeStorage` or legacy `CustomData`
//! (`position`, `radius`, `curve_type`, `cyclic`, `resolution`). Poly
//! curves keep their control points; Catmull-Rom curves use Blender's basis
//! and per-curve resolution. Bezier and NURBS curves fall back to their
//! stored control-point polyline (handles, knots and orders are not
//! evaluated).
//!
//! Every curve is swept as a fixed six-sided, uncapped tube around its
//! evaluated centerline using per-point radii (default `0.01`). PointCloud
//! `Points` are emitted as radius-sized octahedra; `GSplat` clouds,
//! missing positions, empty/degenerate data and malformed or excessive
//! counts return `None` rather than placeholder geometry. All faces use
//! material slot 0 (Curves and PointCloud have a single material slot in
//! Blender). Modifiers, surface attachment, instancing and attribute
//! transfer are not evaluated. The reader never mutates the file and
//! returns a Mesh with `old == 0` and an empty name; the caller supplies
//! identity.

mod particles;
use crate::mesh::Mesh;
use crate::{Blend, Endian, Value};
pub use particles::particle_paths;
use std::collections::HashMap;
use std::f32::consts::TAU;

const MAX_POINTS: usize = 1_000_000;
const MAX_CURVES: usize = 500_000;
const MAX_TESS_VERTICES: usize = 500_000;
const MAX_TESS_FACES: usize = 666_666;
const MAX_ATTRIBUTES: usize = 65_536;
const MAX_LAYERS: usize = 65_536;
const MAX_RESOLUTION: i32 = 256;
const TUBE_SIDES: usize = 6;
const DEFAULT_RADIUS: f32 = 0.01;

const DT_BOOL: i16 = 0;
const DT_INT8: i16 = 1;
const DT_INT32: i16 = 3;
const DT_FLOAT: i16 = 5;
const DT_FLOAT2: i16 = 6;
const DT_FLOAT3: i16 = 7;
const DT_COLOR_FLOAT: i16 = 10;
const DT_FLOAT4: i16 = 13;

const DOMAIN_POINT: i8 = 0;
const DOMAIN_CURVE: i8 = 4;

const CD_PROP_FLOAT: i32 = 10;
const CD_PROP_INT32: i32 = 11;
const CD_PROP_FLOAT4: i32 = 24;
const CD_PROP_INT8: i32 = 45;
const CD_PROP_FLOAT3: i32 = 48;
const CD_PROP_FLOAT2: i32 = 49;
const CD_PROP_BOOL: i32 = 50;

struct NamedAttr<'a> {
    name: String,
    domain: i8,
    dtype: i16,
    bytes: &'a [u8],
    count: usize,
    single: bool,
}

fn attr_stride(dtype: i16) -> Option<usize> {
    match dtype {
        DT_BOOL => Some(1),
        DT_INT8 => Some(1),
        DT_INT32 => Some(4),
        DT_FLOAT => Some(4),
        DT_FLOAT2 => Some(8),
        DT_FLOAT3 => Some(12),
        DT_COLOR_FLOAT => Some(16),
        DT_FLOAT4 => Some(16),
        _ => None,
    }
}

fn read_usize(bytes: &[u8], at: usize, width: usize, endian: Endian) -> Option<u64> {
    let slice = bytes.get(at..at.checked_add(width)?)?;
    match width {
        4 => Some(endian.u32(slice.try_into().ok()?) as u64),
        8 => Some(endian.u64(slice.try_into().ok()?)),
        _ => None,
    }
}

fn read_i64(bytes: &[u8], at: usize, endian: Endian) -> Option<i64> {
    Some(endian.u64(bytes.get(at..at.checked_add(8)?)?.try_into().ok()?) as i64)
}

fn read_i32(bytes: &[u8], at: usize, endian: Endian) -> Option<i32> {
    Some(endian.u32(bytes.get(at..at.checked_add(4)?)?.try_into().ok()?) as i32)
}

fn member_offset(dna: &crate::Dna, structure: &str, member: &str) -> Option<usize> {
    let id = dna.find(structure)?;
    dna.field(id, member).map(|field| field.offset)
}

fn member_size(dna: &crate::Dna, structure: &str, member: &str) -> Option<usize> {
    let id = dna.find(structure)?;
    dna.field(id, member).map(|field| field.size)
}

fn read_storage_attrs<'a>(blend: &'a Blend<'a>, storage: Value<'a>) -> Option<Vec<NamedAttr<'a>>> {
    let count_i = storage.int("dna_attributes_num");
    if count_i == 0 {
        return Some(Vec::new());
    }
    let count = usize::try_from(count_i).ok()?;
    if count > MAX_ATTRIBUTES {
        return None;
    }
    let ptr = storage.ptr("dna_attributes");
    if ptr == 0 {
        return None;
    }
    let block = storage.block(ptr)?;
    if block.sdna != 0 && count > block.count {
        return None;
    }
    let endian = blend.header().endian;
    let pointer_size = blend.header().pointer_size;
    let mut out = Vec::with_capacity(count);
    for attr in storage.array("dna_attributes").take(count) {
        let dtype_i = attr.int("data_type");
        let dtype = i16::try_from(dtype_i).ok()?;
        let domain = i8::try_from(attr.int("domain")).ok()?;
        let storage_type = i8::try_from(attr.int("storage_type")).ok()?;
        let name = attr.string("name").to_string();
        let data_ptr = attr.ptr("data");
        if name.is_empty() || data_ptr == 0 {
            continue;
        }
        let (bytes, count, single) = match storage_type {
            0 => {
                let array_block = attr.block(data_ptr)?;
                if let Some(array) = attr.get(data_ptr) {
                    let size_i = array.int("size");
                    let size = usize::try_from(size_i).ok()?;
                    let single = array.int("is_single") != 0;
                    let data_ptr = array.ptr("data");
                    if size == 0 {
                        (&[][..], 0, false)
                    } else if data_ptr == 0 {
                        return None;
                    } else {
                        (array.data("data")?, size, single)
                    }
                } else {
                    let raw = blend.payload(array_block);
                    let data_ptr = read_usize(raw, 0, pointer_size, endian)?;
                    let size_off = member_offset(blend.dna(), "AttributeArray", "size")?;
                    let size = usize::try_from(read_i64(raw, size_off, endian)?).ok()?;
                    let single_off = member_offset(blend.dna(), "AttributeArray", "is_single")?;
                    let single = *raw.get(single_off).unwrap_or(&0) != 0;
                    if size == 0 {
                        (&[][..], 0, false)
                    } else if data_ptr == 0 {
                        return None;
                    } else {
                        let data_block = attr.block(data_ptr)?;
                        (blend.payload(data_block), size, single)
                    }
                }
            }
            1 => {
                let single_block = attr.block(data_ptr)?;
                if let Some(single) = attr.get(data_ptr) {
                    let data_ptr = single.ptr("data");
                    if data_ptr == 0 {
                        return None;
                    }
                    (single.data("data")?, 1, true)
                } else {
                    let raw = blend.payload(single_block);
                    let data_ptr = read_usize(raw, 0, pointer_size, endian)?;
                    if data_ptr == 0 {
                        return None;
                    }
                    let data_block = attr.block(data_ptr)?;
                    (blend.payload(data_block), 1, true)
                }
            }
            _ => continue,
        };
        out.push(NamedAttr {
            name,
            domain,
            dtype,
            bytes,
            count,
            single,
        });
    }
    if out.len() != count {
        return None;
    }
    Some(out)
}

fn legacy_dtype(layer_type: i32) -> Option<i16> {
    match layer_type {
        CD_PROP_FLOAT => Some(DT_FLOAT),
        CD_PROP_INT32 => Some(DT_INT32),
        CD_PROP_FLOAT4 => Some(DT_FLOAT4),
        CD_PROP_INT8 => Some(DT_INT8),
        CD_PROP_FLOAT3 => Some(DT_FLOAT3),
        CD_PROP_FLOAT2 => Some(DT_FLOAT2),
        CD_PROP_BOOL => Some(DT_BOOL),
        _ => None,
    }
}

fn read_legacy_layers<'a>(
    blend: &'a Blend<'a>,
    owner: Value<'a>,
    path: &str,
    domain: i8,
) -> Option<Vec<NamedAttr<'a>>> {
    let Some(custom) = owner.field(path) else {
        return Some(Vec::new());
    };
    let count_i = custom.int("totlayer");
    if count_i == 0 {
        return Some(Vec::new());
    }
    let count = usize::try_from(count_i).ok()?;
    if count > MAX_LAYERS {
        return None;
    }
    let ptr = custom.ptr("layers");
    if ptr == 0 {
        return None;
    }
    let block = custom.block(ptr)?;
    let endian = blend.header().endian;
    let pointer_size = blend.header().pointer_size;
    let mut out = Vec::new();
    if block.sdna != 0 && count <= block.count {
        for layer in custom.array("layers").take(count) {
            let Some(dtype) = legacy_dtype(layer.int("type") as i32) else {
                continue;
            };
            let name = layer.string("name").to_string();
            let data_ptr = layer.ptr("data");
            if name.is_empty() || data_ptr == 0 {
                continue;
            }
            let Some(data_block) = custom.block(data_ptr) else {
                continue;
            };
            let bytes = blend.payload(data_block);
            let stride = attr_stride(dtype)?;
            out.push(NamedAttr {
                name,
                domain,
                dtype,
                bytes,
                count: bytes.len() / stride,
                single: false,
            });
        }
        return Some(out);
    }
    let layout_id = blend.dna().find("CustomDataLayer")?;
    let stride = blend.dna().structure(layout_id)?.size;
    let type_off = member_offset(blend.dna(), "CustomDataLayer", "type")?;
    let name_off = member_offset(blend.dna(), "CustomDataLayer", "name")?;
    let name_size = member_size(blend.dna(), "CustomDataLayer", "name")?;
    let data_off = member_offset(blend.dna(), "CustomDataLayer", "data")?;
    let raw = blend.payload(block);
    let need = count.checked_mul(stride)?;
    if raw.len() < need {
        return None;
    }
    for index in 0..count {
        let start = index.checked_mul(stride)?;
        let layer = raw.get(start..start.checked_add(stride)?)?;
        let Some(dtype) = legacy_dtype(read_i32(layer, type_off, endian)?) else {
            continue;
        };
        let name_bytes = layer.get(name_off..name_off.checked_add(name_size)?)?;
        let name = std::str::from_utf8(name_bytes.split(|&b| b == 0).next().unwrap_or_default())
            .ok()?
            .to_string();
        let data_ptr = read_usize(layer, data_off, pointer_size, endian)?;
        if name.is_empty() || data_ptr == 0 {
            continue;
        }
        let Some(data_block) = custom.block(data_ptr) else {
            continue;
        };
        let bytes = blend.payload(data_block);
        let attr_s = attr_stride(dtype)?;
        out.push(NamedAttr {
            name,
            domain,
            dtype,
            bytes,
            count: bytes.len() / attr_s,
            single: false,
        });
    }
    Some(out)
}

fn find_attr<'a, 'b>(
    storage: &'b [NamedAttr<'a>],
    legacy: &'b [NamedAttr<'a>],
    name: &str,
    domain: i8,
) -> Option<&'b NamedAttr<'a>> {
    storage
        .iter()
        .chain(legacy.iter())
        .find(|attr| attr.name == name && (attr.domain == domain || attr.domain < 0))
}

fn decode_f32(attr: &NamedAttr<'_>, expected: usize, endian: Endian) -> Option<Vec<f32>> {
    if attr.dtype != DT_FLOAT {
        return None;
    }
    if !attr.single && (attr.count < expected || attr.bytes.len() < expected.checked_mul(4)?) {
        return None;
    }
    if attr.bytes.len() < 4 {
        return None;
    }
    let first = endian.f32(attr.bytes.get(..4)?.try_into().ok()?);
    if attr.single {
        return Some(vec![first; expected]);
    }
    let mut out = Vec::with_capacity(expected);
    for chunk in attr.bytes.as_chunks::<4>().0.iter().take(expected) {
        let value = endian.f32(*chunk);
        if !value.is_finite() {
            return None;
        }
        out.push(value);
    }
    Some(out)
}

fn decode_f32x3(attr: &NamedAttr<'_>, expected: usize, endian: Endian) -> Option<Vec<[f32; 3]>> {
    if attr.dtype != DT_FLOAT3 {
        return None;
    }
    if !attr.single && (attr.count < expected || attr.bytes.len() < expected.checked_mul(12)?) {
        return None;
    }
    if attr.bytes.len() < 12 {
        return None;
    }
    let first = [
        endian.f32(attr.bytes[0..4].try_into().ok()?),
        endian.f32(attr.bytes[4..8].try_into().ok()?),
        endian.f32(attr.bytes[8..12].try_into().ok()?),
    ];
    if first.iter().any(|v| !v.is_finite()) {
        return None;
    }
    if attr.single {
        return Some(vec![first; expected]);
    }
    let mut out = Vec::with_capacity(expected);
    for chunk in attr.bytes.as_chunks::<12>().0.iter().take(expected) {
        let value = [
            endian.f32(chunk[0..4].try_into().ok()?),
            endian.f32(chunk[4..8].try_into().ok()?),
            endian.f32(chunk[8..12].try_into().ok()?),
        ];
        if value.iter().any(|v| !v.is_finite()) {
            return None;
        }
        out.push(value);
    }
    Some(out)
}

fn decode_i32(attr: &NamedAttr<'_>, expected: usize, endian: Endian) -> Option<Vec<i32>> {
    if attr.dtype != DT_INT32 {
        return None;
    }
    if !attr.single && (attr.count < expected || attr.bytes.len() < expected.checked_mul(4)?) {
        return None;
    }
    if attr.bytes.len() < 4 {
        return None;
    }
    let first = read_i32(attr.bytes, 0, endian)?;
    if attr.single {
        return Some(vec![first; expected]);
    }
    let mut out = Vec::with_capacity(expected);
    for chunk in attr.bytes.as_chunks::<4>().0.iter().take(expected) {
        out.push(read_i32(chunk, 0, endian)?);
    }
    Some(out)
}

fn decode_i8(attr: &NamedAttr<'_>, expected: usize) -> Option<Vec<i8>> {
    if attr.dtype != DT_INT8 {
        return None;
    }
    if !attr.single && (attr.count < expected || attr.bytes.len() < expected) {
        return None;
    }
    if attr.bytes.is_empty() {
        return None;
    }
    if attr.single {
        return Some(vec![attr.bytes[0] as i8; expected]);
    }
    Some(attr.bytes.iter().take(expected).map(|&b| b as i8).collect())
}

fn decode_bool(attr: &NamedAttr<'_>, expected: usize) -> Option<Vec<bool>> {
    if attr.dtype != DT_BOOL && attr.dtype != DT_INT8 {
        return None;
    }
    if !attr.single && (attr.count < expected || attr.bytes.len() < expected) {
        return None;
    }
    if attr.bytes.is_empty() {
        return None;
    }
    if attr.single {
        return Some(vec![attr.bytes[0] != 0; expected]);
    }
    Some(attr.bytes.iter().take(expected).map(|&b| b != 0).collect())
}

fn int_field(value: &Value<'_>, names: &[&str]) -> Option<i64> {
    for name in names {
        if value.field(name).is_some() {
            return Some(value.int(name));
        }
    }
    None
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn mul(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize(v: [f32; 3]) -> Option<[f32; 3]> {
    let len = dot(v, v).sqrt();
    if !len.is_finite() || len <= 1e-20 {
        return None;
    }
    Some(mul(v, 1.0 / len))
}

fn perpendicular(tangent: [f32; 3]) -> [f32; 3] {
    let axis = if tangent[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    normalize(cross(tangent, axis)).unwrap_or([1.0, 0.0, 0.0])
}

struct Builder {
    positions: Vec<[f32; 3]>,
    faces: Vec<[i32; 3]>,
}

impl Builder {
    fn new() -> Self {
        Self {
            positions: Vec::new(),
            faces: Vec::new(),
        }
    }

    fn reserve_vertices(&self, add: usize) -> Option<()> {
        (self.positions.len().checked_add(add)? <= MAX_TESS_VERTICES).then_some(())
    }

    fn reserve_faces(&self, add: usize) -> Option<()> {
        (self.faces.len().checked_add(add)? <= MAX_TESS_FACES).then_some(())
    }

    fn add_vertex(&mut self, p: [f32; 3]) -> Option<i32> {
        if !p.iter().all(|v| v.is_finite()) {
            return None;
        }
        let index = i32::try_from(self.positions.len()).ok()?;
        self.positions.push(p);
        Some(index)
    }

    fn add_face(&mut self, a: i32, b: i32, c: i32) -> Option<()> {
        if self.faces.len() >= MAX_TESS_FACES {
            return None;
        }
        self.faces.push([a, b, c]);
        Some(())
    }

    fn finish(self) -> Option<Mesh> {
        if self.positions.is_empty() || self.faces.is_empty() {
            return None;
        }
        let face_count = self.faces.len();
        let mut corner_verts = Vec::with_capacity(face_count.checked_mul(3)?);
        let mut corner_edges = Vec::with_capacity(face_count.checked_mul(3)?);
        let mut face_offsets = Vec::with_capacity(face_count.checked_add(1)?);
        face_offsets.push(0);
        let mut edges: Vec<[i32; 2]> = Vec::new();
        let mut edge_map: HashMap<(i32, i32), i32> = HashMap::new();
        for face in &self.faces {
            for k in 0..3 {
                let a = face[k];
                let b = face[(k + 1) % 3];
                corner_verts.push(a);
                let key = if a < b { (a, b) } else { (b, a) };
                let edge = if let Some(&edge) = edge_map.get(&key) {
                    edge
                } else {
                    let edge = i32::try_from(edges.len()).ok()?;
                    if edges.len() >= MAX_TESS_FACES.checked_mul(2)? {
                        return None;
                    }
                    edges.push([key.0, key.1]);
                    edge_map.insert(key, edge);
                    edge
                };
                corner_edges.push(edge);
            }
            face_offsets.push(i32::try_from(corner_verts.len()).ok()?);
        }
        let mut normals = vec![[0.0f32; 3]; self.positions.len()];
        for face in &self.faces {
            let a = self.positions[usize::try_from(face[0]).ok()?];
            let b = self.positions[usize::try_from(face[1]).ok()?];
            let c = self.positions[usize::try_from(face[2]).ok()?];
            let n = cross(sub(b, a), sub(c, a));
            if n.iter().all(|v| v.is_finite()) {
                for &index in face {
                    let normal = normals.get_mut(usize::try_from(index).ok()?)?;
                    normal[0] += n[0];
                    normal[1] += n[1];
                    normal[2] += n[2];
                }
            }
        }
        for normal in &mut normals {
            *normal = normalize(*normal).unwrap_or([0.0, 0.0, 1.0]);
        }
        let material_indices = vec![0; face_count];
        let sharp_face = vec![false; face_count];
        Some(Mesh {
            positions: self.positions,
            edges,
            corner_verts,
            corner_edges,
            face_offsets,
            material_indices,
            sharp_face,
            normals,
            ..Default::default()
        })
    }
}

fn catmull_point(a: [f32; 3], b: [f32; 3], c: [f32; 3], d: [f32; 3], t: f32) -> [f32; 3] {
    let s = 1.0 - t;
    let w = [
        -t * s * s,
        2.0 + t * t * (3.0 * t - 5.0),
        2.0 + s * s * (3.0 * s - 5.0),
        -s * t * t,
    ];
    [
        0.5 * (w[0] * a[0] + w[1] * b[0] + w[2] * c[0] + w[3] * d[0]),
        0.5 * (w[0] * a[1] + w[1] * b[1] + w[2] * c[1] + w[3] * d[1]),
        0.5 * (w[0] * a[2] + w[1] * b[2] + w[2] * c[2] + w[3] * d[2]),
    ]
}

fn catmull_scalar(a: f32, b: f32, c: f32, d: f32, t: f32) -> f32 {
    let s = 1.0 - t;
    let w = [
        -t * s * s,
        2.0 + t * t * (3.0 * t - 5.0),
        2.0 + s * s * (3.0 * s - 5.0),
        -s * t * t,
    ];
    0.5 * (w[0] * a + w[1] * b + w[2] * c + w[3] * d)
}

#[allow(clippy::too_many_arguments)]
fn push_catmull_segment(
    out_p: &mut Vec<[f32; 3]>,
    out_r: &mut Vec<f32>,
    a: ([f32; 3], f32),
    b: ([f32; 3], f32),
    c: ([f32; 3], f32),
    d: ([f32; 3], f32),
    resolution: usize,
) -> Option<()> {
    for i in 0..resolution {
        if out_p.len() >= MAX_TESS_VERTICES {
            return None;
        }
        let t = i as f32 / resolution as f32;
        let p = catmull_point(a.0, b.0, c.0, d.0, t);
        let r = catmull_scalar(a.1, b.1, c.1, d.1, t);
        if !p.iter().all(|v| v.is_finite()) || !r.is_finite() {
            return None;
        }
        out_p.push(p);
        out_r.push(r);
    }
    Some(())
}

fn evaluate_curve(
    points: &[[f32; 3]],
    radii: &[f32],
    curve_type: i8,
    resolution: i32,
    cyclic: bool,
) -> Option<(Vec<[f32; 3]>, Vec<f32>)> {
    if points.is_empty() || points.len() != radii.len() {
        return None;
    }
    let resolution = resolution.clamp(1, MAX_RESOLUTION) as usize;
    if curve_type != 0 && curve_type != 1 {
        return Some((points.to_vec(), radii.to_vec()));
    }
    if curve_type == 1 || points.len() == 1 {
        return Some((points.to_vec(), radii.to_vec()));
    }
    let n = points.len();
    let samples = (n - usize::from(!cyclic))
        .checked_mul(resolution)?
        .checked_add(usize::from(!cyclic))?;
    if samples > MAX_TESS_VERTICES / TUBE_SIDES {
        return None;
    }
    let p = |i: usize| (points[i], radii[i]);
    let mut out_p = Vec::with_capacity(samples);
    let mut out_r = Vec::with_capacity(samples);
    if n == 2 {
        let (p0, r0) = p(0);
        let (p1, r1) = p(1);
        push_catmull_segment(
            &mut out_p,
            &mut out_r,
            (p0, r0),
            (p0, r0),
            (p1, r1),
            (p1, r1),
            resolution,
        )?;
        if cyclic {
            push_catmull_segment(
                &mut out_p,
                &mut out_r,
                (p1, r1),
                (p1, r1),
                (p0, r0),
                (p0, r0),
                resolution,
            )?;
        } else {
            out_p.push(p1);
            out_r.push(r1);
        }
        return Some((out_p, out_r));
    }
    if cyclic {
        for j in 0..n {
            let a = p((j + n - 1) % n);
            let b = p(j);
            let c = p((j + 1) % n);
            let d = p((j + 2) % n);
            push_catmull_segment(&mut out_p, &mut out_r, a, b, c, d, resolution)?;
        }
    } else {
        for j in 0..n - 1 {
            let a = if j == 0 { p(0) } else { p(j - 1) };
            let b = p(j);
            let c = p(j + 1);
            let d = if j + 2 < n { p(j + 2) } else { p(n - 1) };
            push_catmull_segment(&mut out_p, &mut out_r, a, b, c, d, resolution)?;
        }
        out_p.push(p(n - 1).0);
        out_r.push(p(n - 1).1);
    }
    Some((out_p, out_r))
}

fn add_tube(builder: &mut Builder, points: &[[f32; 3]], radii: &[f32], cyclic: bool) -> Option<()> {
    let count = points.len();
    if count < 2 || count != radii.len() {
        return None;
    }
    if radii.iter().all(|&r| r <= 0.0) {
        return Some(());
    }
    builder.reserve_vertices(count.checked_mul(TUBE_SIDES)?)?;
    let spans = if cyclic { count } else { count - 1 };
    builder.reserve_faces(spans.checked_mul(TUBE_SIDES * 2)?)?;
    let mut normal = [0.; 3];
    let mut base = i32::try_from(builder.positions.len()).ok()?;
    let circle: [(f32, f32); TUBE_SIDES] =
        std::array::from_fn(|k| (TAU * k as f32 / TUBE_SIDES as f32).sin_cos());
    for i in 0..count {
        let prev = if i == 0 {
            points[if cyclic { count - 1 } else { 0 }]
        } else {
            points[i - 1]
        };
        let next = if i + 1 == count {
            points[if cyclic { 0 } else { count - 1 }]
        } else {
            points[i + 1]
        };
        let mut tangent = normalize(sub(next, prev))
            .or_else(|| normalize(sub(points[i], prev)))
            .or_else(|| normalize(sub(next, points[i])))
            .unwrap_or([1.0, 0.0, 0.0]);
        if !tangent.iter().all(|v| v.is_finite()) {
            tangent = [1.0, 0.0, 0.0];
        }
        if i == 0 {
            normal = perpendicular(tangent);
        } else {
            let projected = sub(normal, mul(tangent, dot(normal, tangent)));
            normal = normalize(projected).unwrap_or_else(|| perpendicular(tangent));
        }
        let binormal = normalize(cross(tangent, normal)).unwrap_or([0.0, 1.0, 0.0]);
        let radius = radii[i].max(0.0);
        for (sin, cos) in circle {
            let offset = add(mul(normal, cos), mul(binormal, sin));
            builder.add_vertex(add(points[i], mul(offset, radius)))?;
        }
    }
    let first = base;
    for i in 0..spans {
        let ring_a = base;
        let ring_b = if i + 1 == count {
            first
        } else {
            base.checked_add(TUBE_SIDES as i32)?
        };
        for k in 0..TUBE_SIDES {
            let k1 = (k + 1) % TUBE_SIDES;
            let a0 = ring_a.checked_add(k as i32)?;
            let a1 = ring_a.checked_add(k1 as i32)?;
            let b0 = ring_b.checked_add(k as i32)?;
            let b1 = ring_b.checked_add(k1 as i32)?;
            builder.add_face(a0, a1, b0)?;
            builder.add_face(a1, b1, b0)?;
        }
        base = ring_b;
    }
    Some(())
}

fn tessellate_strands(
    positions: &[[f32; 3]],
    radii: &[f32],
    offsets: &[i32],
    curve_types: &[i8],
    resolutions: &[i32],
    cyclic: &[bool],
) -> Option<Mesh> {
    if positions.is_empty() || offsets.len() < 2 || positions.len() != radii.len() {
        return None;
    }
    let curves = offsets.len() - 1;
    if curve_types.len() != curves || resolutions.len() != curves || cyclic.len() != curves {
        return None;
    }
    if offsets[0] != 0 || offsets[curves] as usize != positions.len() {
        return None;
    }
    for pair in offsets.windows(2) {
        if pair[1] <= pair[0] {
            return None;
        }
    }
    let mut builder = Builder::new();
    for curve in 0..curves {
        let start = usize::try_from(offsets[curve]).ok()?;
        let end = usize::try_from(offsets[curve + 1]).ok()?;
        let slice = positions.get(start..end)?;
        let rslice = radii.get(start..end)?;
        if slice.len() < 2 {
            continue;
        }
        let segments = slice.len() - usize::from(!cyclic[curve]);
        let steps = if curve_types[curve] == 0 {
            resolutions[curve].clamp(1, MAX_RESOLUTION) as usize
        } else {
            1
        };
        builder.reserve_faces(segments.checked_mul(steps)?.checked_mul(2 * TUBE_SIDES)?)?;
        if curve_types[curve] != 0 {
            // Polyline control points are already samples. Keep both
            // attribute streams borrowed all the way through tube emission.
            add_tube(&mut builder, slice, rslice, cyclic[curve])?;
            continue;
        }
        let (eval_p, eval_r) = evaluate_curve(
            slice,
            rslice,
            curve_types[curve],
            resolutions[curve],
            cyclic[curve],
        )?;
        if eval_p.len() < 2 {
            continue;
        }
        add_tube(&mut builder, &eval_p, &eval_r, cyclic[curve])?;
    }
    builder.finish()
}

fn tessellate_points(positions: &[[f32; 3]], radii: &[f32]) -> Option<Mesh> {
    if positions.is_empty() || positions.len() != radii.len() {
        return None;
    }
    if positions.len().checked_mul(6)? > MAX_TESS_VERTICES
        || positions.len().checked_mul(8)? > MAX_TESS_FACES
    {
        return None;
    }
    let mut builder = Builder::new();
    for (&point, &radius) in positions.iter().zip(radii.iter()) {
        if !point.iter().all(|v| v.is_finite()) || !radius.is_finite() {
            return None;
        }
        if radius <= 0.0 {
            continue;
        }
        let base = i32::try_from(builder.positions.len()).ok()?;
        let offsets = [
            [radius, 0.0, 0.0],
            [-radius, 0.0, 0.0],
            [0.0, radius, 0.0],
            [0.0, -radius, 0.0],
            [0.0, 0.0, radius],
            [0.0, 0.0, -radius],
        ];
        for offset in offsets {
            builder.add_vertex(add(point, offset))?;
        }
        for [a, b, c] in [
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ] {
            builder.add_face(
                base.checked_add(a)?,
                base.checked_add(b)?,
                base.checked_add(c)?,
            )?;
        }
    }
    builder.finish()
}

fn read_curves(id: Value<'_>) -> Option<Mesh> {
    let blend = id.file();
    let point_i = int_field(&id, &["geometry.point_num", "geometry.point_size"])?;
    let curve_i = int_field(&id, &["geometry.curve_num", "geometry.curve_size"])?;
    let points = usize::try_from(point_i).ok()?;
    let curves = usize::try_from(curve_i).ok()?;
    if points == 0 || curves == 0 || points > MAX_POINTS || curves > MAX_CURVES || points < curves {
        return None;
    }
    let offset_ptr = id.ptr("geometry.curve_offsets");
    if offset_ptr == 0 {
        return None;
    }
    let offset_bytes = id.data("geometry.curve_offsets")?;
    let endian = blend.header().endian;
    let need = curves.checked_add(1)?.checked_mul(4)?;
    if offset_bytes.len() < need {
        return None;
    }
    let mut offsets = Vec::with_capacity(curves + 1);
    for index in 0..=curves {
        offsets.push(read_i32(offset_bytes, index * 4, endian)?);
    }
    if offsets[0] != 0 || usize::try_from(*offsets.last()?).ok()? != points {
        return None;
    }
    if offsets
        .windows(2)
        .any(|pair| pair[1] <= pair[0] || pair[1] < 0)
    {
        return None;
    }
    let storage = match id.field("geometry.attribute_storage") {
        Some(storage) => read_storage_attrs(blend, storage)?,
        None => Vec::new(),
    };
    let mut legacy = Vec::new();
    legacy.extend(read_legacy_layers(
        blend,
        id,
        "geometry.point_data",
        DOMAIN_POINT,
    )?);
    legacy.extend(read_legacy_layers(
        blend,
        id,
        "geometry.curve_data",
        DOMAIN_CURVE,
    )?);
    legacy.extend(read_legacy_layers(
        blend,
        id,
        "geometry.curve_data_legacy",
        DOMAIN_CURVE,
    )?);

    let positions = decode_f32x3(
        find_attr(&storage, &legacy, "position", DOMAIN_POINT)?,
        points,
        endian,
    )?;
    let radii = match find_attr(&storage, &legacy, "radius", DOMAIN_POINT) {
        Some(attr) => decode_f32(attr, points, endian)?,
        None => vec![DEFAULT_RADIUS; points],
    };
    if radii.iter().any(|r| !r.is_finite()) {
        return None;
    }
    let curve_types = match find_attr(&storage, &legacy, "curve_type", DOMAIN_CURVE) {
        Some(attr) => decode_i8(attr, curves)?,
        None => vec![0; curves],
    };
    let cyclic = match find_attr(&storage, &legacy, "cyclic", DOMAIN_CURVE) {
        Some(attr) => decode_bool(attr, curves)?,
        None => vec![false; curves],
    };
    let resolutions = match find_attr(&storage, &legacy, "resolution", DOMAIN_CURVE) {
        Some(attr) => decode_i32(attr, curves, endian)?,
        None => vec![12; curves],
    };
    let resolutions: Vec<i32> = resolutions
        .into_iter()
        .map(|r| r.clamp(1, MAX_RESOLUTION))
        .collect();
    let curve_types: Vec<i8> = curve_types
        .into_iter()
        .map(|t| if (0..=3).contains(&t) { t } else { 0 })
        .collect();
    tessellate_strands(
        &positions,
        &radii,
        &offsets,
        &curve_types,
        &resolutions,
        &cyclic,
    )
}

fn read_pointcloud(id: Value<'_>) -> Option<Mesh> {
    let blend = id.file();
    if id.field("type").is_some() && id.int("type") != 0 {
        return None;
    }
    let count_i = int_field(&id, &["totpoint"])?;
    let count = usize::try_from(count_i).ok()?;
    if count == 0 || count > MAX_POINTS {
        return None;
    }
    let storage = match id.field("attribute_storage") {
        Some(storage) => read_storage_attrs(blend, storage)?,
        None => Vec::new(),
    };
    let mut legacy = Vec::new();
    legacy.extend(read_legacy_layers(blend, id, "pdata_legacy", DOMAIN_POINT)?);
    legacy.extend(read_legacy_layers(blend, id, "pdata", DOMAIN_POINT)?);
    let endian = blend.header().endian;
    let positions = decode_f32x3(
        find_attr(&storage, &legacy, "position", DOMAIN_POINT)?,
        count,
        endian,
    )?;
    let radii = match find_attr(&storage, &legacy, "radius", DOMAIN_POINT) {
        Some(attr) => decode_f32(attr, count, endian)?,
        None => vec![DEFAULT_RADIUS; count],
    };
    if radii.iter().any(|r| !r.is_finite()) {
        return None;
    }
    tessellate_points(&positions, &radii)
}

/// Tessellate the native Curves (`CV`) or PointCloud (`PT`) ID at `old`.
///
/// Returns `None` for other ID types, empty or unsupported (GSplat) data,
/// malformed counts/attributes, missing positions, or tessellation beyond
/// the fixed safety bounds. The returned mesh has `old == 0` and an empty
/// name; the caller sets identity.
#[must_use]
pub fn tessellate(file: &crate::Blend<'_>, old: u64) -> Option<crate::mesh::Mesh> {
    let id = file.get(old)?;
    match id.ty() {
        "Curves" => read_curves(id),
        "PointCloud" => read_pointcloud(id),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_valid(mesh: &Mesh) {
        assert!(!mesh.positions.is_empty());
        assert_eq!(mesh.face_offsets.len(), mesh.face_count() + 1);
        assert_eq!(mesh.material_indices.len(), mesh.face_count());
        assert_eq!(mesh.normals.len(), mesh.positions.len());
        assert_eq!(mesh.corner_verts.len(), mesh.corner_edges.len());
        assert!(
            mesh.corner_verts
                .iter()
                .all(|&i| { i >= 0 && usize::try_from(i).is_ok_and(|i| i < mesh.positions.len()) })
        );
        assert!(
            mesh.positions
                .iter()
                .all(|p| p.iter().all(|v| v.is_finite()))
        );
        for face in 0..mesh.face_count() {
            assert_eq!(mesh.face_verts(face).map(|v| v.len()), Some(3));
            let corners = mesh.face_verts(face).unwrap();
            assert!(corners.iter().all(|&i| i >= 0));
        }
        assert_eq!(mesh.old, 0);
        assert!(mesh.name.is_empty());
    }

    #[test]
    fn poly_curve_becomes_six_sided_tube() {
        let mesh = tessellate_strands(
            &[[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]],
            &[0.25, 0.1],
            &[0, 2],
            &[1],
            &[12],
            &[false],
        )
        .expect("tube");
        assert_valid(&mesh);
        assert_eq!(mesh.positions.len(), 2 * TUBE_SIDES);
        assert_eq!(mesh.face_count(), 2 * TUBE_SIDES);
        assert_eq!(mesh.edges.len(), 4 * TUBE_SIDES);
        let max_radius = mesh
            .positions
            .iter()
            .map(|p| (p[0] * p[0] + p[1] * p[1]).sqrt())
            .fold(0.0f32, f32::max);
        assert!((max_radius - 0.25).abs() < 1e-5);
    }

    #[test]
    fn catmull_rom_uses_resolution_per_segment() {
        let mesh = tessellate_strands(
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            &[0.1, 0.1, 0.1],
            &[0, 3],
            &[0],
            &[4],
            &[false],
        )
        .expect("smooth tube");
        assert_valid(&mesh);
        // (3 - 1) * 4 + 1 evaluated centerline points.
        assert_eq!(mesh.positions.len(), 9 * TUBE_SIDES);
        assert_eq!(mesh.face_count(), 8 * TUBE_SIDES * 2);
    }

    #[test]
    fn rejects_bad_offsets_and_empty_geometry() {
        assert!(
            tessellate_strands(
                &[[0.0; 3], [1.0; 3]],
                &[0.1, 0.1],
                &[0, 3],
                &[0],
                &[12],
                &[false],
            )
            .is_none()
        );
        assert!(tessellate_strands(&[], &[], &[0], &[], &[], &[]).is_none());
        assert!(tessellate_points(&[], &[]).is_none());
        assert!(tessellate_points(&[[0.0; 3]], &[0.0]).is_none());
    }

    #[test]
    fn point_cloud_points_are_radius_sized_octahedra() {
        let mesh = tessellate_points(&[[1.0, 2.0, 3.0]], &[0.5]).expect("point surface");
        assert_valid(&mesh);
        assert_eq!(mesh.positions.len(), 6);
        assert_eq!(mesh.face_count(), 8);
        assert_eq!(mesh.edges.len(), 12);
        assert_eq!(mesh.material_indices, vec![0; 8]);
        assert!(mesh.positions.contains(&[1.5, 2.0, 3.0]));
        assert!(mesh.positions.contains(&[1.0, 2.0, 2.5]));
    }

    #[test]
    fn default_radius_is_perpendicular_to_the_tangent() {
        let mesh = tessellate_strands(
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            &[DEFAULT_RADIUS, DEFAULT_RADIUS],
            &[0, 2],
            &[1],
            &[12],
            &[false],
        )
        .expect("tube");
        assert_valid(&mesh);
        let max_radius = mesh
            .positions
            .iter()
            .map(|p| (p[1] * p[1] + p[2] * p[2]).sqrt())
            .fold(0.0f32, f32::max);
        assert!((max_radius - DEFAULT_RADIUS).abs() < 1e-6);
    }
}
