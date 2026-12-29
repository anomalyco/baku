//! Native Hair/Curves (`CV`) and PointCloud (`PT`) readers that
//! tessellate stored geometry into renderable surfaces.
//!
//! Curves are read from Blender 5.0+ `AttributeStorage`
//! (`position`, `radius`, `curve_type`, `cyclic`, `resolution`). Poly
//! curves keep their control points; Catmull-Rom curves use Blender's basis
//! and per-curve resolution. Bezier and NURBS curves fall back to their
//! stored control-point polyline (handles, knots and orders are not
//! evaluated).
//!
//! Every curve is swept as a fixed six-sided, uncapped tube around its
//! evaluated centerline using per-point radii (default `0.01`). PointCloud
//! `Points` are emitted as radius-sized octahedra; `GSplat` clouds,
//! missing positions, empty/degenerate data and malformed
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
use rayon::prelude::*;
use std::collections::HashMap;
use std::f32::consts::TAU;

const TUBE_SIDES: usize = 6;
const DEFAULT_RADIUS: f32 = 0.01;

const DT_BOOL: i16 = 0;
const DT_INT8: i16 = 1;
const DT_INT32: i16 = 3;
const DT_FLOAT: i16 = 5;
const DT_FLOAT3: i16 = 7;
const DT_FLOAT_COLOR: i16 = 10;

const DOMAIN_POINT: i8 = 0;
const DOMAIN_CURVE: i8 = 4;

struct NamedAttr<'a> {
    name: String,
    domain: i8,
    dtype: i16,
    bytes: &'a [u8],
    count: usize,
    single: bool,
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

fn read_storage_attrs<'a>(blend: &'a Blend<'a>, storage: Value<'a>) -> Option<Vec<NamedAttr<'a>>> {
    let count_i = storage.int("dna_attributes_num");
    if count_i == 0 {
        return Some(Vec::new());
    }
    let count = usize::try_from(count_i).ok()?;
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
    let mut out = Vec::new();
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

fn find_attr<'a, 'b>(
    storage: &'b [NamedAttr<'a>],
    name: &str,
    domain: i8,
) -> Option<&'b NamedAttr<'a>> {
    storage
        .iter()
        .find(|attr| attr.name == name && (attr.domain == domain || attr.domain < 0))
}

/// Element count at which decoders switch to rayon-parallel chunk writes.
const PARALLEL_DECODE_MIN: usize = 65_536;
/// Elements decoded per rayon task.
const PARALLEL_DECODE_CHUNK: usize = 4096;

fn decode_chunks<T: Copy + Send>(
    bytes: &[u8],
    expected: usize,
    stride: usize,
    init: T,
    decode: impl Fn(&[u8], &mut [T]) -> Result<(), ()> + Send + Sync,
) -> Option<Vec<T>> {
    let bytes = bytes.get(..expected.checked_mul(stride)?)?;
    let mut out = vec![init; expected];
    if expected >= PARALLEL_DECODE_MIN {
        out.par_chunks_mut(PARALLEL_DECODE_CHUNK)
            .zip(bytes.par_chunks(stride * PARALLEL_DECODE_CHUNK))
            .try_for_each(|(dst, src)| decode(src, dst))
            .ok()?;
    } else {
        decode(bytes, &mut out).ok()?;
    }
    Some(out)
}

fn decode_f32_le(src: &[u8], dst: &mut [f32]) -> Result<(), ()> {
    for (out, raw) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
        let value = f32::from_le_bytes(*raw);
        if !value.is_finite() {
            return Err(());
        }
        *out = value;
    }
    Ok(())
}

fn decode_f32_be(src: &[u8], dst: &mut [f32]) -> Result<(), ()> {
    for (out, raw) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
        let value = f32::from_be_bytes(*raw);
        if !value.is_finite() {
            return Err(());
        }
        *out = value;
    }
    Ok(())
}

fn decode_f32x3_le(src: &[u8], dst: &mut [[f32; 3]]) -> Result<(), ()> {
    for (out, raw) in dst.iter_mut().zip(src.as_chunks::<12>().0) {
        let value = [
            f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
            f32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
            f32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
        ];
        if value.iter().any(|v| !v.is_finite()) {
            return Err(());
        }
        *out = value;
    }
    Ok(())
}

fn decode_f32x3_be(src: &[u8], dst: &mut [[f32; 3]]) -> Result<(), ()> {
    for (out, raw) in dst.iter_mut().zip(src.as_chunks::<12>().0) {
        let value = [
            f32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]),
            f32::from_be_bytes([raw[4], raw[5], raw[6], raw[7]]),
            f32::from_be_bytes([raw[8], raw[9], raw[10], raw[11]]),
        ];
        if value.iter().any(|v| !v.is_finite()) {
            return Err(());
        }
        *out = value;
    }
    Ok(())
}

fn decode_f32x4_le(src: &[u8], dst: &mut [[f32; 4]]) -> Result<(), ()> {
    for (out, raw) in dst.iter_mut().zip(src.as_chunks::<16>().0) {
        let value = [
            f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
            f32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
            f32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
            f32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
        ];
        if value.iter().any(|v| !v.is_finite()) {
            return Err(());
        }
        *out = value;
    }
    Ok(())
}

fn decode_f32x4_be(src: &[u8], dst: &mut [[f32; 4]]) -> Result<(), ()> {
    for (out, raw) in dst.iter_mut().zip(src.as_chunks::<16>().0) {
        let value = [
            f32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]),
            f32::from_be_bytes([raw[4], raw[5], raw[6], raw[7]]),
            f32::from_be_bytes([raw[8], raw[9], raw[10], raw[11]]),
            f32::from_be_bytes([raw[12], raw[13], raw[14], raw[15]]),
        ];
        if value.iter().any(|v| !v.is_finite()) {
            return Err(());
        }
        *out = value;
    }
    Ok(())
}

fn decode_i32_le(src: &[u8], dst: &mut [i32]) -> Result<(), ()> {
    for (out, raw) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
        *out = i32::from_le_bytes(*raw);
    }
    Ok(())
}

fn decode_i32_be(src: &[u8], dst: &mut [i32]) -> Result<(), ()> {
    for (out, raw) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
        *out = i32::from_be_bytes(*raw);
    }
    Ok(())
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
    if attr.single {
        let first = endian.f32([attr.bytes[0], attr.bytes[1], attr.bytes[2], attr.bytes[3]]);
        return Some(vec![first; expected]);
    }
    let decode: fn(&[u8], &mut [f32]) -> Result<(), ()> = match endian {
        Endian::Little => decode_f32_le,
        Endian::Big => decode_f32_be,
    };
    decode_chunks(attr.bytes, expected, 4, 0.0, decode)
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
    type DecodeFn = fn(&[u8], &mut [[f32; 3]]) -> Result<(), ()>;
    let decode: DecodeFn = match endian {
        Endian::Little => decode_f32x3_le,
        Endian::Big => decode_f32x3_be,
    };
    let mut first = [[0.0f32; 3]; 1];
    decode(&attr.bytes[..12], &mut first).ok()?;
    let first = first[0];
    if attr.single {
        return Some(vec![first; expected]);
    }
    decode_chunks(attr.bytes, expected, 12, [0.0; 3], decode)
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
    if attr.single {
        let first = read_i32(attr.bytes, 0, endian)?;
        return Some(vec![first; expected]);
    }
    let decode: fn(&[u8], &mut [i32]) -> Result<(), ()> = match endian {
        Endian::Little => decode_i32_le,
        Endian::Big => decode_i32_be,
    };
    decode_chunks(attr.bytes, expected, 4, 0, decode)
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
        i32::try_from(self.positions.len().checked_add(add)?)
            .ok()
            .map(|_| ())
    }

    fn reserve_faces(&self, add: usize) -> Option<()> {
        i32::try_from(self.faces.len().checked_add(add)?.checked_mul(3)?)
            .ok()
            .map(|_| ())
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
    let resolution = resolution.max(1) as usize;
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
    if i32::try_from(samples.checked_mul(TUBE_SIDES)?).is_err() {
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
            resolutions[curve].max(1) as usize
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
        if rslice.iter().all(|&r| r == 0.0) {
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

fn validate_attr(attr: &NamedAttr<'_>, expected: usize, stride: usize) -> Option<()> {
    if attr.single {
        (attr.bytes.len() >= stride).then_some(())
    } else {
        (attr.count >= expected && attr.bytes.len() >= expected.checked_mul(stride)?).then_some(())
    }
}

fn read_f32(bytes: &[u8], at: usize, endian: Endian) -> Option<f32> {
    Some(endian.f32(bytes.get(at..at.checked_add(4)?)?.try_into().ok()?))
}

fn curve_has_radius(
    rad_attr: Option<&NamedAttr<'_>>,
    start: usize,
    end: usize,
    catmull_rom: bool,
    endian: Endian,
) -> Option<bool> {
    let Some(attr) = rad_attr else {
        return Some(DEFAULT_RADIUS > 0.0);
    };
    if attr.single {
        let value = read_f32(attr.bytes, 0, endian)?;
        return value.is_finite().then_some(value > 0.0);
    }
    for index in start..end {
        let value = read_f32(attr.bytes, index * 4, endian)?;
        if !value.is_finite() {
            return None;
        }
        // `add_tube` skips curves whose evaluated radii are all `<= 0`.
        // Catmull-Rom weights sum to 1 (so a single constant radius cannot
        // change sign), while non-constant negative control radii can
        // overshoot above zero on interior samples.
        if value > 0.0 || (catmull_rom && value < 0.0) {
            return Some(true);
        }
    }
    Some(false)
}

#[derive(Clone, Copy)]
struct CurveCounts {
    verts: usize,
    corners: usize,
    edges: usize,
}

#[allow(clippy::too_many_arguments)]
fn check_curves_limit(
    offset_bytes: &[u8],
    points: usize,
    curves: usize,
    rad_attr: Option<&NamedAttr<'_>>,
    type_attr: Option<&NamedAttr<'_>>,
    cyc_attr: Option<&NamedAttr<'_>>,
    res_attr: Option<&NamedAttr<'_>>,
    endian: Endian,
    max_work: usize,
    proxy: bool,
) -> crate::Result<Option<CurveCounts>> {
    use crate::Error::Invalid;
    let first = read_i32(offset_bytes, 0, endian).ok_or(Invalid("truncated curve offsets"))?;
    let last_off = curves
        .checked_mul(4)
        .ok_or(Invalid("curve offset overflow"))?;
    let last =
        read_i32(offset_bytes, last_off, endian).ok_or(Invalid("truncated curve offsets"))?;
    if first != 0 || usize::try_from(last).ok() != Some(points) {
        return Err(Invalid("curve offsets do not span point count"));
    }
    let mut prev = 0usize;
    let mut total_verts = 0usize;
    let mut total_corners = 0usize;
    let mut total_edges = 0usize;
    for curve in 0..curves {
        let next = read_i32(offset_bytes, (curve + 1) * 4, endian)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or(Invalid("invalid curve offset"))?;
        if next <= prev || next > points {
            return Err(Invalid("curve offsets must be strictly increasing"));
        }
        let n = next - prev;
        if n >= 2 {
            let is_cyclic =
                cyc_attr.is_some_and(|a| a.bytes[if a.single { 0 } else { curve }] != 0);
            let segments = n - usize::from(!is_cyclic);
            if proxy {
                // `tessellate_ribbon` emits 2 vertices per control point and
                // 2 triangles (6 corners) per control-point segment without
                // Catmull-Rom subdivision or 6-sided tube expansion.
                let active = curve_has_radius(rad_attr, prev, next, false, endian)
                    .ok_or(Invalid("non-finite or truncated curve radius"))?;
                if active {
                    let verts = n
                        .checked_mul(2)
                        .ok_or(Invalid("curves render proxy vertex count overflow"))?;
                    let corners = segments
                        .checked_mul(6)
                        .ok_or(Invalid("curves render proxy corner count overflow"))?;
                    let edges = if is_cyclic && n == 2 {
                        6
                    } else {
                        segments
                            .checked_mul(3)
                            .and_then(|e| e.checked_add(n))
                            .ok_or(Invalid("curves render proxy edge count overflow"))?
                    };
                    total_verts = total_verts
                        .checked_add(verts)
                        .filter(|&v| i32::try_from(v).is_ok())
                        .ok_or(Invalid(
                            "curves render proxy exceeds 32-bit vertex index limit",
                        ))?;
                    total_corners = total_corners
                        .checked_add(corners)
                        .filter(|&c| i32::try_from(c).is_ok())
                        .ok_or(Invalid(
                            "curves render proxy exceeds 32-bit corner index limit",
                        ))?;
                    total_edges = total_edges
                        .checked_add(edges)
                        .filter(|&e| i32::try_from(e).is_ok())
                        .ok_or(Invalid(
                            "curves render proxy exceeds 32-bit edge index limit",
                        ))?;
                    if total_corners.max(total_verts) > max_work {
                        return Err(Invalid("curves render proxy exceeds work limit"));
                    }
                }
            } else {
                let raw_type =
                    type_attr.map_or(0, |a| a.bytes[if a.single { 0 } else { curve }] as i8);
                let ty = if (0..=3).contains(&raw_type) {
                    raw_type
                } else {
                    0
                };
                let active = curve_has_radius(rad_attr, prev, next, ty == 0, endian)
                    .ok_or(Invalid("non-finite or truncated curve radius"))?;
                if active {
                    let steps = if ty == 0 {
                        let raw_res = res_attr
                            .map_or(Some(12), |a| {
                                let idx = if a.single { 0 } else { curve };
                                read_i32(a.bytes, idx * 4, endian)
                            })
                            .ok_or(Invalid("truncated curve resolution"))?;
                        raw_res.max(1) as usize
                    } else {
                        1
                    };
                    let eval_spans = segments
                        .checked_mul(steps)
                        .ok_or(Invalid("curves tessellation span overflow"))?;
                    let corners = eval_spans
                        .checked_mul(2 * TUBE_SIDES)
                        .and_then(|c| c.checked_mul(3))
                        .ok_or(Invalid("curves tessellation corner overflow"))?;
                    let verts = eval_spans
                        .checked_add(usize::from(!is_cyclic))
                        .and_then(|v| v.checked_mul(TUBE_SIDES))
                        .ok_or(Invalid("curves tessellation vertex overflow"))?;
                    total_corners = total_corners
                        .checked_add(corners)
                        .filter(|&c| i32::try_from(c).is_ok())
                        .ok_or(Invalid(
                            "curves tessellation exceeds 32-bit corner index limit",
                        ))?;
                    total_verts = total_verts
                        .checked_add(verts)
                        .filter(|&v| i32::try_from(v).is_ok())
                        .ok_or(Invalid(
                            "curves tessellation exceeds 32-bit vertex index limit",
                        ))?;
                    if total_corners.max(total_verts) > max_work {
                        return Err(Invalid("curves tessellation exceeds work limit"));
                    }
                }
            }
        }
        prev = next;
    }
    if prev != points {
        return Err(Invalid("curve offsets do not reach final point"));
    }
    if total_corners == 0 {
        return Ok(None);
    }
    Ok(Some(CurveCounts {
        verts: total_verts,
        corners: total_corners,
        edges: total_edges,
    }))
}

fn read_curves(id: Value<'_>, max_work: usize, proxy: bool) -> crate::Result<Option<Mesh>> {
    use crate::Error::Invalid;
    let blend = id.file();
    let point_i = int_field(&id, &["geometry.point_num", "geometry.point_size"])
        .ok_or(Invalid("missing curves point count"))?;
    let curve_i = int_field(&id, &["geometry.curve_num", "geometry.curve_size"])
        .ok_or(Invalid("missing curves curve count"))?;
    let points = usize::try_from(point_i).map_err(|_| Invalid("negative curves point count"))?;
    let curves = usize::try_from(curve_i).map_err(|_| Invalid("negative curves curve count"))?;
    if points == 0 && curves == 0 {
        return Ok(None);
    }
    if points == 0 || curves == 0 || points < curves {
        return Err(Invalid("invalid curves point or curve count"));
    }
    let offset_ptr = id.ptr("geometry.curve_offsets");
    if offset_ptr == 0 {
        return Err(Invalid("missing curve_offsets buffer"));
    }
    let offset_bytes = id
        .data("geometry.curve_offsets")
        .ok_or(Invalid("unreadable curve_offsets buffer"))?;
    let endian = blend.header().endian;
    let need = curves
        .checked_add(1)
        .and_then(|n| n.checked_mul(4))
        .ok_or(Invalid("curve_offsets size overflow"))?;
    if offset_bytes.len() < need {
        return Err(Invalid("truncated curve_offsets buffer"));
    }
    let storage = match id.field("geometry.attribute_storage") {
        Some(storage) => read_storage_attrs(blend, storage)
            .ok_or(Invalid("malformed curves attribute storage"))?,
        None => Vec::new(),
    };

    let pos_attr = find_attr(&storage, "position", DOMAIN_POINT)
        .ok_or(Invalid("missing curves position attribute"))?;
    if pos_attr.dtype != DT_FLOAT3 {
        return Err(Invalid("curves position attribute must be float3"));
    }
    validate_attr(pos_attr, points, 12).ok_or(Invalid("truncated curves position attribute"))?;
    let rad_attr = find_attr(&storage, "radius", DOMAIN_POINT);
    if let Some(attr) = rad_attr {
        if attr.dtype != DT_FLOAT {
            return Err(Invalid("curves radius attribute must be float"));
        }
        validate_attr(attr, points, 4).ok_or(Invalid("truncated curves radius attribute"))?;
    }
    let type_attr = find_attr(&storage, "curve_type", DOMAIN_CURVE);
    if let Some(attr) = type_attr {
        if attr.dtype != DT_INT8 {
            return Err(Invalid("curves curve_type attribute must be int8"));
        }
        validate_attr(attr, curves, 1).ok_or(Invalid("truncated curves curve_type attribute"))?;
    }
    let cyc_attr = find_attr(&storage, "cyclic", DOMAIN_CURVE);
    if let Some(attr) = cyc_attr {
        if attr.dtype != DT_BOOL && attr.dtype != DT_INT8 {
            return Err(Invalid("curves cyclic attribute must be bool or int8"));
        }
        validate_attr(attr, curves, 1).ok_or(Invalid("truncated curves cyclic attribute"))?;
    }
    let res_attr = find_attr(&storage, "resolution", DOMAIN_CURVE);
    if let Some(attr) = res_attr {
        if attr.dtype != DT_INT32 {
            return Err(Invalid("curves resolution attribute must be int32"));
        }
        validate_attr(attr, curves, 4).ok_or(Invalid("truncated curves resolution attribute"))?;
    }

    let Some(counts) = check_curves_limit(
        offset_bytes,
        points,
        curves,
        rad_attr,
        type_attr,
        cyc_attr,
        res_attr,
        endian,
        max_work,
        proxy,
    )?
    else {
        return Ok(None);
    };

    let mut offsets = Vec::new();
    offsets
        .try_reserve_exact(curves + 1)
        .map_err(|_| Invalid("out of memory allocating curve offsets"))?;
    for index in 0..=curves {
        offsets.push(
            read_i32(offset_bytes, index * 4, endian).ok_or(Invalid("truncated curve offsets"))?,
        );
    }
    let positions = decode_f32x3(pos_attr, points, endian)
        .ok_or(Invalid("non-finite or truncated curves position attribute"))?;
    let radii = match rad_attr {
        Some(attr) => decode_f32(attr, points, endian)
            .ok_or(Invalid("non-finite or truncated curves radius attribute"))?,
        None => {
            let mut r = Vec::new();
            r.try_reserve_exact(points)
                .map_err(|_| Invalid("out of memory allocating default curve radii"))?;
            r.resize(points, DEFAULT_RADIUS);
            r
        }
    };
    if radii.iter().any(|r| !r.is_finite()) {
        return Err(Invalid("non-finite curves radius"));
    }
    let cyclic = match cyc_attr {
        Some(attr) => {
            decode_bool(attr, curves).ok_or(Invalid("truncated curves cyclic attribute"))?
        }
        None => vec![false; curves],
    };
    if proxy {
        return tessellate_ribbon(&positions, &radii, &offsets, &cyclic, counts);
    }
    let curve_types = match type_attr {
        Some(attr) => {
            decode_i8(attr, curves).ok_or(Invalid("truncated curves curve_type attribute"))?
        }
        None => vec![0; curves],
    };
    let resolutions = match res_attr {
        Some(attr) => decode_i32(attr, curves, endian)
            .ok_or(Invalid("truncated curves resolution attribute"))?,
        None => vec![12; curves],
    };
    let resolutions: Vec<i32> = resolutions.into_iter().map(|r| r.max(1)).collect();
    let curve_types: Vec<i8> = curve_types
        .into_iter()
        .map(|t| if (0..=3).contains(&t) { t } else { 0 })
        .collect();
    Ok(tessellate_strands(
        &positions,
        &radii,
        &offsets,
        &curve_types,
        &resolutions,
        &cyclic,
    ))
}

/// Per-point values of one native `PointCloud` attribute.
#[derive(Clone, Debug, PartialEq)]
pub enum PointAttrValues {
    Float(Vec<f32>),
    Float3(Vec<[f32; 3]>),
    Float4(Vec<[f32; 4]>),
    Int(Vec<i32>),
}

/// Zero-tessellation view of a native `PointCloud` datablock: point positions,
/// radii (defaulting to `0.01` when absent) and every supported non-geometry point attribute.
#[derive(Clone, Debug, PartialEq)]
pub struct PointCloudData {
    pub count: usize,
    pub positions: Vec<[f32; 3]>,
    pub radii: Vec<f32>,
    pub attrs: Vec<(String, PointAttrValues)>,
}

fn decode_finite_f32(attr: &NamedAttr<'_>, expected: usize, endian: Endian) -> Option<Vec<f32>> {
    if attr.dtype != DT_FLOAT {
        return None;
    }
    validate_attr(attr, expected, 4)?;
    let decode: fn(&[u8], &mut [f32]) -> Result<(), ()> = match endian {
        Endian::Little => decode_f32_le,
        Endian::Big => decode_f32_be,
    };
    let mut first = [0.0f32; 1];
    decode(attr.bytes.get(..4)?, &mut first).ok()?;
    let first = first[0];
    if attr.single {
        return Some(vec![first; expected]);
    }
    decode_chunks(attr.bytes, expected, 4, 0.0, decode)
}

fn decode_f32x4(attr: &NamedAttr<'_>, expected: usize, endian: Endian) -> Option<Vec<[f32; 4]>> {
    if attr.dtype != DT_FLOAT_COLOR {
        return None;
    }
    validate_attr(attr, expected, 16)?;
    type DecodeFn = fn(&[u8], &mut [[f32; 4]]) -> Result<(), ()>;
    let decode: DecodeFn = match endian {
        Endian::Little => decode_f32x4_le,
        Endian::Big => decode_f32x4_be,
    };
    let mut first = [[0.0f32; 4]; 1];
    decode(attr.bytes.get(..16)?, &mut first).ok()?;
    let first = first[0];
    if attr.single {
        return Some(vec![first; expected]);
    }
    decode_chunks(attr.bytes, expected, 16, [0.0; 4], decode)
}

/// Decode a native `PointCloud` (`PT`) datablock into raw point arrays and
/// attributes without tessellating it into a mesh.
#[must_use]
pub fn read_pointcloud_data(blend: &Blend<'_>, old: u64) -> Option<PointCloudData> {
    let id = blend.get(old)?;
    if id.ty() != "PointCloud" {
        return None;
    }
    if id.field("type").is_some() && id.int("type") != 0 {
        return None;
    }
    let count = usize::try_from(int_field(&id, &["totpoint"])?).ok()?;
    if count == 0 {
        return None;
    }
    let storage = match id.field("attribute_storage") {
        Some(storage) => read_storage_attrs(blend, storage)?,
        None => Vec::new(),
    };
    let endian = blend.header().endian;
    let pos_attr = find_attr(&storage, "position", DOMAIN_POINT)?;
    if pos_attr.dtype != DT_FLOAT3 {
        return None;
    }
    validate_attr(pos_attr, count, 12)?;
    let positions = decode_f32x3(pos_attr, count, endian)?;
    let rad_attr = find_attr(&storage, "radius", DOMAIN_POINT);
    if let Some(attr) = rad_attr {
        if attr.dtype != DT_FLOAT {
            return None;
        }
        validate_attr(attr, count, 4)?;
    }
    let radii = match rad_attr {
        Some(attr) => decode_finite_f32(attr, count, endian)?,
        None => vec![DEFAULT_RADIUS; count],
    };
    let mut attrs = Vec::new();
    for attr in &storage {
        if attr.name == "position" || attr.name == "radius" {
            continue;
        }
        if attr.domain != DOMAIN_POINT && attr.domain >= 0 {
            continue;
        }
        let values = match attr.dtype {
            DT_FLOAT => PointAttrValues::Float(decode_finite_f32(attr, count, endian)?),
            DT_FLOAT3 => {
                validate_attr(attr, count, 12)?;
                PointAttrValues::Float3(decode_f32x3(attr, count, endian)?)
            }
            DT_FLOAT_COLOR => PointAttrValues::Float4(decode_f32x4(attr, count, endian)?),
            DT_INT32 => {
                validate_attr(attr, count, 4)?;
                PointAttrValues::Int(decode_i32(attr, count, endian)?)
            }
            _ => continue,
        };
        attrs.push((attr.name.clone(), values));
    }
    Some(PointCloudData {
        count,
        positions,
        radii,
        attrs,
    })
}

fn read_pointcloud(id: Value<'_>, max_work: usize) -> Option<Mesh> {
    let blend = id.file();
    if id.field("type").is_some() && id.int("type") != 0 {
        return None;
    }
    let count_i = int_field(&id, &["totpoint"])?;
    let count = usize::try_from(count_i).ok()?;
    if count == 0 {
        return None;
    }
    let storage = match id.field("attribute_storage") {
        Some(storage) => read_storage_attrs(blend, storage)?,
        None => Vec::new(),
    };
    let endian = blend.header().endian;
    let pos_attr = find_attr(&storage, "position", DOMAIN_POINT)?;
    if pos_attr.dtype != DT_FLOAT3 {
        return None;
    }
    validate_attr(pos_attr, count, 12)?;
    let rad_attr = find_attr(&storage, "radius", DOMAIN_POINT);
    if let Some(attr) = rad_attr {
        if attr.dtype != DT_FLOAT {
            return None;
        }
        validate_attr(attr, count, 4)?;
    }
    // Each positive-radius point emits 6 vertices and 8 triangles (24 corners).
    const CORNERS_PER_POINT: usize = 24;
    let mut decoded_radii: Option<Vec<f32>> = None;
    let active = match rad_attr {
        None => usize::from(DEFAULT_RADIUS > 0.0) * count,
        Some(attr) if attr.single => {
            let value = read_f32(attr.bytes, 0, endian)?;
            if !value.is_finite() {
                return None;
            }
            decoded_radii = Some(vec![value; count]);
            usize::from(value > 0.0) * count
        }
        Some(attr) => {
            // When the worst-case corner count already fits the work budget,
            // decode radii once and count positive values from the decoded
            // slice. Otherwise keep the early-exit scan so an oversized cloud
            // is rejected before allocating.
            let worst_fits = count
                .checked_mul(CORNERS_PER_POINT)
                .is_some_and(|worst| worst <= max_work && i32::try_from(worst).is_ok());
            if worst_fits {
                let radii = decode_finite_f32(attr, count, endian)?;
                let active = radii.iter().filter(|&&r| r > 0.0).count();
                decoded_radii = Some(radii);
                active
            } else {
                let mut active = 0usize;
                for index in 0..count {
                    let value = read_f32(attr.bytes, index * 4, endian)?;
                    if !value.is_finite() {
                        return None;
                    }
                    if value > 0.0 {
                        active += 1;
                        let corners = active.checked_mul(CORNERS_PER_POINT)?;
                        i32::try_from(corners).ok()?;
                        if corners > max_work {
                            return None;
                        }
                    }
                }
                active
            }
        }
    };
    if active == 0 {
        return None;
    }
    let corners = active.checked_mul(CORNERS_PER_POINT)?;
    i32::try_from(corners).ok()?;
    if corners > max_work {
        return None;
    }
    let positions = decode_f32x3(pos_attr, count, endian)?;
    let radii = match decoded_radii {
        Some(radii) => radii,
        None => match rad_attr {
            Some(attr) => decode_f32(attr, count, endian)?,
            None => vec![DEFAULT_RADIUS; count],
        },
    };
    tessellate_points(&positions, &radii)
}

fn reserve_vec<T>(cap: usize, msg: &'static str) -> crate::Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(cap)
        .map_err(|_| crate::Error::Invalid(msg))?;
    Ok(v)
}

fn push_edge(edges: &mut Vec<[i32; 2]>, a: i32, b: i32) -> i32 {
    let idx = edges.len() as i32;
    edges.push(if a < b { [a, b] } else { [b, a] });
    idx
}

fn tessellate_ribbon(
    positions: &[[f32; 3]],
    radii: &[f32],
    offsets: &[i32],
    cyclic: &[bool],
    counts: CurveCounts,
) -> crate::Result<Option<Mesh>> {
    use crate::Error::Invalid;
    if positions.is_empty() || offsets.len() < 2 || positions.len() != radii.len() {
        return Err(Invalid("invalid curves ribbon inputs"));
    }
    let curves = offsets.len() - 1;
    if cyclic.len() != curves {
        return Err(Invalid("curves cyclic length mismatch"));
    }
    if counts.verts == 0 || counts.corners == 0 {
        return Ok(None);
    }
    let face_count = counts.corners / 3;
    const OOM: &str = "out of memory allocating curves render proxy";
    // Each strand is a disjoint ribbon strip, so emit exact deduplicated
    // edges and vertex normals in a single pass with no global HashMap.
    let mut out_pos = reserve_vec::<[f32; 3]>(counts.verts, OOM)?;
    let mut normals = reserve_vec::<[f32; 3]>(counts.verts, OOM)?;
    let mut edges = reserve_vec::<[i32; 2]>(counts.edges, OOM)?;
    let mut corner_verts = reserve_vec::<i32>(counts.corners, OOM)?;
    let mut corner_edges = reserve_vec::<i32>(counts.corners, OOM)?;
    let mut face_offsets = reserve_vec::<i32>(face_count + 1, OOM)?;
    face_offsets.push(0);

    let emit_tri = |a: i32,
                    b: i32,
                    c: i32,
                    eab: i32,
                    ebc: i32,
                    eca: i32,
                    out_pos: &[[f32; 3]],
                    normals: &mut [[f32; 3]],
                    corner_verts: &mut Vec<i32>,
                    corner_edges: &mut Vec<i32>,
                    face_offsets: &mut Vec<i32>| {
        corner_verts.extend_from_slice(&[a, b, c]);
        corner_edges.extend_from_slice(&[eab, ebc, eca]);
        face_offsets.push(corner_verts.len() as i32);
        let pa = out_pos[a as usize];
        let pb = out_pos[b as usize];
        let pc = out_pos[c as usize];
        let n = cross(sub(pb, pa), sub(pc, pa));
        if n.iter().all(|v| v.is_finite()) {
            for idx in [a, b, c] {
                let dst = &mut normals[idx as usize];
                dst[0] += n[0];
                dst[1] += n[1];
                dst[2] += n[2];
            }
        }
    };

    for curve in 0..curves {
        let start = offsets[curve] as usize;
        let end = offsets[curve + 1] as usize;
        let slice = &positions[start..end];
        let rslice = &radii[start..end];
        let count = slice.len();
        if count < 2 || rslice.iter().all(|&r| r <= 0.0) {
            continue;
        }
        let is_cyclic = cyclic[curve];
        let spans = if is_cyclic { count } else { count - 1 };
        let base_usize = out_pos.len();
        let base = base_usize as i32;
        let mut side = [0.; 3];
        for i in 0..count {
            let prev = if i == 0 {
                slice[if is_cyclic { count - 1 } else { 0 }]
            } else {
                slice[i - 1]
            };
            let next = if i + 1 == count {
                slice[if is_cyclic { 0 } else { count - 1 }]
            } else {
                slice[i + 1]
            };
            let mut tangent = normalize(sub(next, prev))
                .or_else(|| normalize(sub(slice[i], prev)))
                .or_else(|| normalize(sub(next, slice[i])))
                .unwrap_or([1.0, 0.0, 0.0]);
            if !tangent.iter().all(|v| v.is_finite()) {
                tangent = [1.0, 0.0, 0.0];
            }
            if i == 0 {
                side = perpendicular(tangent);
            } else {
                let projected = sub(side, mul(tangent, dot(side, tangent)));
                side = normalize(projected).unwrap_or_else(|| perpendicular(tangent));
            }
            let offset = mul(side, rslice[i].max(0.0));
            let p0 = add(slice[i], offset);
            let p1 = sub(slice[i], offset);
            if !p0.iter().all(|v| v.is_finite()) || !p1.iter().all(|v| v.is_finite()) {
                return Err(Invalid("non-finite curves render proxy vertex"));
            }
            out_pos.push(p0);
            out_pos.push(p1);
            normals.push([0.0; 3]);
            normals.push([0.0; 3]);
        }
        let rung_base = edges.len() as i32;
        for i in 0..count {
            let a0 = base + (2 * i) as i32;
            edges.push([a0, a0 + 1]);
        }
        if is_cyclic && count == 2 {
            let (a0, a1, b0, b1) = (base, base + 1, base + 2, base + 3);
            let (e_r0, e_r1) = (rung_base, rung_base + 1);
            let e_left = push_edge(&mut edges, a0, b0);
            let e_right = push_edge(&mut edges, a1, b1);
            let e_d0 = push_edge(&mut edges, a1, b0);
            let e_d1 = push_edge(&mut edges, b1, a0);
            emit_tri(
                a0,
                a1,
                b0,
                e_r0,
                e_d0,
                e_left,
                &out_pos,
                &mut normals,
                &mut corner_verts,
                &mut corner_edges,
                &mut face_offsets,
            );
            emit_tri(
                a1,
                b1,
                b0,
                e_right,
                e_r1,
                e_d0,
                &out_pos,
                &mut normals,
                &mut corner_verts,
                &mut corner_edges,
                &mut face_offsets,
            );
            emit_tri(
                b0,
                b1,
                a0,
                e_r1,
                e_d1,
                e_left,
                &out_pos,
                &mut normals,
                &mut corner_verts,
                &mut corner_edges,
                &mut face_offsets,
            );
            emit_tri(
                b1,
                a1,
                a0,
                e_right,
                e_r0,
                e_d1,
                &out_pos,
                &mut normals,
                &mut corner_verts,
                &mut corner_edges,
                &mut face_offsets,
            );
        } else {
            for i in 0..spans {
                let j = if i + 1 == count { 0 } else { i + 1 };
                let a0 = base + (2 * i) as i32;
                let a1 = a0 + 1;
                let b0 = base + (2 * j) as i32;
                let b1 = b0 + 1;
                let e_ra = rung_base + i as i32;
                let e_rb = rung_base + j as i32;
                let e_left = push_edge(&mut edges, a0, b0);
                let e_right = push_edge(&mut edges, a1, b1);
                let e_diag = push_edge(&mut edges, a1, b0);
                emit_tri(
                    a0,
                    a1,
                    b0,
                    e_ra,
                    e_diag,
                    e_left,
                    &out_pos,
                    &mut normals,
                    &mut corner_verts,
                    &mut corner_edges,
                    &mut face_offsets,
                );
                emit_tri(
                    a1,
                    b1,
                    b0,
                    e_right,
                    e_rb,
                    e_diag,
                    &out_pos,
                    &mut normals,
                    &mut corner_verts,
                    &mut corner_edges,
                    &mut face_offsets,
                );
            }
        }
        for normal in &mut normals[base_usize..] {
            *normal = normalize(*normal).unwrap_or([0.0, 0.0, 1.0]);
        }
    }
    let mut material_indices = reserve_vec::<i32>(face_count, OOM)?;
    material_indices.resize(face_count, 0);
    let mut sharp_face = reserve_vec::<bool>(face_count, OOM)?;
    sharp_face.resize(face_count, false);
    Ok(Some(Mesh {
        positions: out_pos,
        edges,
        corner_verts,
        corner_edges,
        face_offsets,
        material_indices,
        sharp_face,
        normals,
        ..Default::default()
    }))
}

/// Compact triangle proxy for the native Curves (`CV`) ID at `old`, retaining
/// the control points for binding while the renderer evaluates the strands.
///
/// Returns `Ok(None)` when `old` is not a `Curves` ID, is empty, or has no
/// positive-radius strand with at least two control points. Returns `Err` when
/// a non-empty `Curves` ID is malformed, contains non-finite values, or exceeds
/// signed 32-bit mesh indices.
pub fn try_render_proxy(
    file: &crate::Blend<'_>,
    old: u64,
) -> crate::Result<Option<crate::mesh::Mesh>> {
    let Some(id) = file.get(old) else {
        return Ok(None);
    };
    match id.ty() {
        "Curves" => read_curves(id, usize::MAX, true),
        _ => Ok(None),
    }
}

/// Compact triangle proxy for the native Curves (`CV`) ID at `old`, retaining
/// the control points for binding while the renderer evaluates the strands.
#[must_use]
pub fn render_proxy(file: &crate::Blend<'_>, old: u64) -> Option<crate::mesh::Mesh> {
    try_render_proxy(file, old).ok().flatten()
}

/// One named attribute of a Curves ID, widened to floats.
#[derive(Clone, Debug, PartialEq)]
pub struct StrandAttribute {
    pub name: String,
    /// One tuple per strand when set, otherwise one per control point.
    pub per_strand: bool,
    pub width: u8,
    pub values: Vec<f32>,
}

/// Control point and strand counts with every numeric attribute of a Curves ID
/// that is not part of its geometry, reporting malformed or non-finite
/// attribute payloads as an error instead of dropping them.
pub fn try_attributes(
    id: Value<'_>,
) -> crate::Result<Option<(usize, usize, Vec<StrandAttribute>)>> {
    use crate::Error::Invalid;
    if id.ty() != "Curves" {
        return Ok(None);
    }
    let endian = id.header().endian;
    let points = int_field(&id, &["geometry.point_num", "geometry.point_size"])
        .and_then(|v| usize::try_from(v).ok())
        .ok_or(Invalid("invalid curves point count"))?;
    let strands = int_field(&id, &["geometry.curve_num", "geometry.curve_size"])
        .and_then(|v| usize::try_from(v).ok())
        .ok_or(Invalid("invalid curves curve count"))?;
    let storage = match id.field("geometry.attribute_storage") {
        Some(storage) => read_storage_attrs(id.file(), storage)
            .ok_or(Invalid("malformed curves attribute storage"))?,
        None => Vec::new(),
    };
    let mut out = Vec::new();
    for attr in storage {
        if matches!(
            attr.name.as_str(),
            "position" | "radius" | "curve_type" | "cyclic" | "resolution"
        ) {
            continue;
        }
        let per_strand = match attr.domain {
            DOMAIN_POINT => false,
            DOMAIN_CURVE => true,
            _ => continue,
        };
        let count = if per_strand { strands } else { points };
        let (width, stride) = match attr.dtype {
            DT_BOOL | DT_INT8 => (1u8, 1usize),
            DT_INT32 | DT_FLOAT => (1, 4),
            6 => (2, 8),
            DT_FLOAT3 => (3, 12),
            10 | 11 => (4, 16),
            _ => continue,
        };
        validate_attr(&attr, count, stride).ok_or(Invalid("truncated curves attribute"))?;
        let total = count
            .checked_mul(usize::from(width))
            .ok_or(Invalid("curves attribute size overflow"))?;
        let mut values = reserve_vec::<f32>(total, "out of memory allocating curves attribute")?;
        if attr.single {
            let item = attr
                .bytes
                .get(..stride)
                .ok_or(Invalid("truncated curves attribute"))?;
            let mut single = [0.0f32; 4];
            let w = usize::from(width);
            match attr.dtype {
                DT_BOOL => single[0] = f32::from(u8::from(item[0] != 0)),
                DT_INT8 => single[0] = f32::from(item[0] as i8),
                DT_INT32 => single[0] = endian.u32(item[..4].try_into().unwrap()) as i32 as f32,
                _ => {
                    for (dst, &b) in single[..w].iter_mut().zip(item.as_chunks::<4>().0) {
                        let v = endian.f32(b);
                        if !v.is_finite() {
                            return Err(Invalid("non-finite curves attribute value"));
                        }
                        *dst = v;
                    }
                }
            }
            for _ in 0..count {
                values.extend_from_slice(&single[..w]);
            }
        } else {
            let need = count
                .checked_mul(stride)
                .ok_or(Invalid("curves attribute byte size overflow"))?;
            let raw = attr
                .bytes
                .get(..need)
                .ok_or(Invalid("truncated curves attribute"))?;
            match attr.dtype {
                DT_BOOL => {
                    for &b in raw {
                        values.push(f32::from(u8::from(b != 0)));
                    }
                }
                DT_INT8 => {
                    for &b in raw {
                        values.push(f32::from(b as i8));
                    }
                }
                DT_INT32 => {
                    for &b in raw.as_chunks::<4>().0 {
                        values.push(endian.u32(b) as i32 as f32);
                    }
                }
                _ => {
                    for &b in raw.as_chunks::<4>().0 {
                        let v = endian.f32(b);
                        if !v.is_finite() {
                            return Err(Invalid("non-finite curves attribute value"));
                        }
                        values.push(v);
                    }
                }
            }
        }
        out.push(StrandAttribute {
            name: attr.name,
            per_strand,
            width,
            values,
        });
    }
    Ok(Some((points, strands, out)))
}

/// Control point and strand counts with every numeric attribute of a Curves ID
/// that is not part of its geometry.
#[must_use]
pub fn attributes(id: Value<'_>) -> Option<(usize, usize, Vec<StrandAttribute>)> {
    try_attributes(id).ok().flatten()
}

/// Tessellate the native Curves (`CV`) or PointCloud (`PT`) ID at `old`
/// without a caller-imposed work limit.
///
/// Returns `None` for other ID types, empty or unsupported (GSplat) data,
/// malformed counts/attributes, missing positions, or index counts that
/// exceed Blender's signed 32-bit mesh indices. The returned mesh has
/// `old == 0` and an empty name; the caller sets identity.
#[must_use]
pub fn tessellate(file: &crate::Blend<'_>, old: u64) -> Option<crate::mesh::Mesh> {
    tessellate_with_limit(file, old, usize::MAX)
}

/// Tessellate the native Curves (`CV`) or PointCloud (`PT`) ID at `old`,
/// returning `None` before decoding position arrays or allocating mesh
/// buffers when the emitted `corner_verts.len().max(positions.len())` would
/// exceed `max_work`.
#[must_use]
pub fn tessellate_with_limit(
    file: &crate::Blend<'_>,
    old: u64,
    max_work: usize,
) -> Option<crate::mesh::Mesh> {
    let id = file.get(old)?;
    match id.ty() {
        "Curves" => read_curves(id, max_work, false).ok().flatten(),
        "PointCloud" => read_pointcloud(id, max_work),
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

    type RawBlock = ([u8; 4], u64, usize, usize, Vec<u8>);

    struct MiniBlend {
        header: crate::Header,
        dna: crate::Dna,
        dna_bytes: Vec<u8>,
        blocks: Vec<RawBlock>,
    }

    impl MiniBlend {
        fn new() -> Self {
            let header = crate::Header::parse(b"BLENDER17-01v0503").unwrap();
            let dna_bytes = crate::compression::decode(include_bytes!("dna.bin.gz"), 1 << 20)
                .unwrap()
                .into_owned();
            let dna = crate::Dna::parse(&dna_bytes, header).unwrap();
            Self {
                header,
                dna,
                dna_bytes,
                blocks: Vec::new(),
            }
        }

        fn add_struct(&mut self, code: [u8; 4], old: u64, ty: &str, count: usize) -> usize {
            let sdna = self.dna.find(ty).unwrap();
            let size = self.dna.structure(sdna).unwrap().size;
            let idx = self.blocks.len();
            self.blocks
                .push((code, old, sdna, count, vec![0; size * count]));
            idx
        }

        fn add_raw(&mut self, old: u64, bytes: Vec<u8>) {
            self.blocks.push((*b"DATA", old, 0, 1, bytes));
        }

        fn set_u64(&mut self, block: usize, elem: usize, ty: &str, path: &str, value: u64) {
            let mut sdna = self.dna.find(ty).unwrap();
            let stride = self.dna.structure(sdna).unwrap().size;
            let mut offset = elem * stride;
            let mut size = 0;
            let parts: Vec<_> = path.split('.').collect();
            for (index, part) in parts.iter().enumerate() {
                let field = self
                    .dna
                    .field(sdna, part)
                    .unwrap_or_else(|| panic!("{ty}.{path}"));
                offset += field.offset;
                if index + 1 == parts.len() {
                    size = field.size;
                    break;
                }
                sdna = self.dna.find(self.dna.type_name(field.ty)).unwrap();
            }
            self.blocks[block].4[offset..offset + size]
                .copy_from_slice(&value.to_le_bytes()[..size]);
        }

        fn finish(&self) -> crate::Blend<'static> {
            let mut out = self.header.encode().unwrap();
            for (code, old, sdna, count, payload) in &self.blocks {
                let block = crate::Block {
                    code: *code,
                    old: *old,
                    sdna: *sdna,
                    count: *count,
                    len: payload.len(),
                    start: 0,
                };
                out.extend(block.encode(self.header).unwrap());
                out.extend_from_slice(payload);
            }
            let dna = crate::Block {
                code: *b"DNA1",
                old: 0xFFFF_0000,
                sdna: 0,
                count: 1,
                len: self.dna_bytes.len(),
                start: 0,
            };
            out.extend(dna.encode(self.header).unwrap());
            out.extend_from_slice(&self.dna_bytes);
            let end = crate::Block {
                code: *b"ENDB",
                old: 0,
                sdna: 0,
                count: 0,
                len: 0,
                start: 0,
            };
            out.extend(end.encode(self.header).unwrap());
            crate::Blend::from_reader(out.as_slice(), usize::MAX).unwrap()
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_attr(
        b: &mut MiniBlend,
        attrs_block: usize,
        slot: usize,
        base_old: u64,
        name: &str,
        dtype: i16,
        domain: i8,
        size: i64,
        single: bool,
        bytes: Vec<u8>,
    ) {
        let mut name_buf = name.as_bytes().to_vec();
        name_buf.push(0);
        b.add_raw(base_old, name_buf);
        let arr = b.add_struct(*b"DATA", base_old + 1, "AttributeArray", 1);
        b.add_raw(base_old + 2, bytes);
        b.set_u64(arr, 0, "AttributeArray", "data", base_old + 2);
        b.set_u64(arr, 0, "AttributeArray", "size", size as u64);
        b.set_u64(arr, 0, "AttributeArray", "is_single", u64::from(single));
        b.set_u64(attrs_block, slot, "Attribute", "name", base_old);
        b.set_u64(attrs_block, slot, "Attribute", "data_type", dtype as u64);
        b.set_u64(attrs_block, slot, "Attribute", "domain", domain as u64);
        b.set_u64(attrs_block, slot, "Attribute", "data", base_old + 1);
    }

    #[test]
    fn curves_limit_rejects_oversized_before_allocating() {
        // 1 default Catmull-Rom curve (2 control points, default resolution 12):
        // 12 evaluated spans -> 144 triangles -> 432 corners, 78 vertices.
        let mut b = MiniBlend::new();
        let cv = b.add_struct(*b"CV\0\0", 1, "Curves", 1);
        let attrs = b.add_struct(*b"DATA", 2, "Attribute", 1);
        b.add_raw(
            3,
            [0i32, 2].into_iter().flat_map(i32::to_le_bytes).collect(),
        );
        b.set_u64(cv, 0, "Curves", "geometry.point_size", 2);
        b.set_u64(cv, 0, "Curves", "geometry.curve_size", 1);
        b.set_u64(cv, 0, "Curves", "geometry.curve_offsets", 3);
        b.set_u64(
            cv,
            0,
            "Curves",
            "geometry.attribute_storage.dna_attributes",
            2,
        );
        b.set_u64(
            cv,
            0,
            "Curves",
            "geometry.attribute_storage.dna_attributes_num",
            1,
        );
        let pos: Vec<u8> = [0.0f32, 0.0, 0.0, 0.0, 0.0, 1.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        push_attr(
            &mut b,
            attrs,
            0,
            10,
            "position",
            DT_FLOAT3,
            DOMAIN_POINT,
            2,
            false,
            pos,
        );
        let file = b.finish();
        assert!(tessellate_with_limit(&file, 1, 431).is_none());
        let mesh = tessellate_with_limit(&file, 1, 432).expect("exact limit fits");
        assert_eq!(mesh.corner_verts.len(), 432);
        assert_eq!(mesh.positions.len(), 78);

        // High-resolution Catmull-Rom curve: 10_000_000 spans -> 360_000_000 corners.
        // Would require multi-GB allocations if materialized before checking `max_work`.
        let mut big = MiniBlend::new();
        let cv = big.add_struct(*b"CV\0\0", 1, "Curves", 1);
        let attrs = big.add_struct(*b"DATA", 2, "Attribute", 2);
        big.add_raw(
            3,
            [0i32, 2].into_iter().flat_map(i32::to_le_bytes).collect(),
        );
        big.set_u64(cv, 0, "Curves", "geometry.point_size", 2);
        big.set_u64(cv, 0, "Curves", "geometry.curve_size", 1);
        big.set_u64(cv, 0, "Curves", "geometry.curve_offsets", 3);
        big.set_u64(
            cv,
            0,
            "Curves",
            "geometry.attribute_storage.dna_attributes",
            2,
        );
        big.set_u64(
            cv,
            0,
            "Curves",
            "geometry.attribute_storage.dna_attributes_num",
            2,
        );
        let pos: Vec<u8> = [0.0f32, 0.0, 0.0, 0.0, 0.0, 1.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        push_attr(
            &mut big,
            attrs,
            0,
            10,
            "position",
            DT_FLOAT3,
            DOMAIN_POINT,
            2,
            false,
            pos,
        );
        push_attr(
            &mut big,
            attrs,
            1,
            20,
            "resolution",
            DT_INT32,
            DOMAIN_CURVE,
            1,
            false,
            10_000_000i32.to_le_bytes().to_vec(),
        );
        let big_file = big.finish();
        assert!(tessellate_with_limit(&big_file, 1, 2_000_000).is_none());

        // A zero-radius curve does not consume the work budget or trigger
        // Catmull-Rom evaluation when followed by an active curve.
        let mut zero = MiniBlend::new();
        let cv = zero.add_struct(*b"CV\0\0", 1, "Curves", 1);
        let attrs = zero.add_struct(*b"DATA", 2, "Attribute", 4);
        zero.add_raw(
            3,
            [0i32, 2, 4]
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect(),
        );
        zero.set_u64(cv, 0, "Curves", "geometry.point_size", 4);
        zero.set_u64(cv, 0, "Curves", "geometry.curve_size", 2);
        zero.set_u64(cv, 0, "Curves", "geometry.curve_offsets", 3);
        zero.set_u64(
            cv,
            0,
            "Curves",
            "geometry.attribute_storage.dna_attributes",
            2,
        );
        zero.set_u64(
            cv,
            0,
            "Curves",
            "geometry.attribute_storage.dna_attributes_num",
            4,
        );
        let pos: Vec<u8> = [
            0.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0,
        ]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
        let rad: Vec<u8> = [0.0f32, 0.0, 0.1, 0.1]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let res: Vec<u8> = [10_000_000i32, 1]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        push_attr(
            &mut zero,
            attrs,
            0,
            10,
            "position",
            DT_FLOAT3,
            DOMAIN_POINT,
            4,
            false,
            pos,
        );
        push_attr(
            &mut zero,
            attrs,
            1,
            20,
            "radius",
            DT_FLOAT,
            DOMAIN_POINT,
            4,
            false,
            rad,
        );
        push_attr(
            &mut zero,
            attrs,
            2,
            30,
            "curve_type",
            DT_INT8,
            DOMAIN_CURVE,
            2,
            false,
            vec![0, 1],
        );
        push_attr(
            &mut zero,
            attrs,
            3,
            40,
            "resolution",
            DT_INT32,
            DOMAIN_CURVE,
            2,
            false,
            res,
        );
        let zero_file = zero.finish();
        assert!(tessellate_with_limit(&zero_file, 1, 35).is_none());
        let mesh = tessellate_with_limit(&zero_file, 1, 36).expect("only active curve counts");
        assert_eq!(mesh.corner_verts.len(), 36);
    }

    #[test]
    fn pointcloud_limit_rejects_oversized_before_allocating() {
        let mut b = MiniBlend::new();
        let pt = b.add_struct(*b"PT\0\0", 1, "PointCloud", 1);
        let attrs = b.add_struct(*b"DATA", 2, "Attribute", 1);
        b.set_u64(pt, 0, "PointCloud", "totpoint", 10_000_000);
        b.set_u64(pt, 0, "PointCloud", "attribute_storage.dna_attributes", 2);
        b.set_u64(
            pt,
            0,
            "PointCloud",
            "attribute_storage.dna_attributes_num",
            1,
        );
        let pos: Vec<u8> = [1.0f32, 2.0, 3.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        push_attr(
            &mut b,
            attrs,
            0,
            10,
            "position",
            DT_FLOAT3,
            DOMAIN_POINT,
            1,
            true,
            pos,
        );
        let file = b.finish();
        assert!(tessellate_with_limit(&file, 1, 2_000_000).is_none());

        // Exact boundary with one zero-radius point skipped and one active point (24 corners).
        let mut small = MiniBlend::new();
        let pt = small.add_struct(*b"PT\0\0", 1, "PointCloud", 1);
        let attrs = small.add_struct(*b"DATA", 2, "Attribute", 2);
        small.set_u64(pt, 0, "PointCloud", "totpoint", 2);
        small.set_u64(pt, 0, "PointCloud", "attribute_storage.dna_attributes", 2);
        small.set_u64(
            pt,
            0,
            "PointCloud",
            "attribute_storage.dna_attributes_num",
            2,
        );
        let pos: Vec<u8> = [0.0f32, 0.0, 0.0, 1.0, 2.0, 3.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let rad: Vec<u8> = [0.0f32, 0.5]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        push_attr(
            &mut small,
            attrs,
            0,
            10,
            "position",
            DT_FLOAT3,
            DOMAIN_POINT,
            2,
            false,
            pos,
        );
        push_attr(
            &mut small,
            attrs,
            1,
            20,
            "radius",
            DT_FLOAT,
            DOMAIN_POINT,
            2,
            false,
            rad,
        );
        let small_file = small.finish();
        assert!(tessellate_with_limit(&small_file, 1, 23).is_none());
        let mesh = tessellate_with_limit(&small_file, 1, 24).expect("exact limit fits");
        assert_eq!(mesh.corner_verts.len(), 24);
        assert_eq!(mesh.positions.len(), 6);
    }

    fn assert_unique_ribbon_edges(mesh: &Mesh) {
        assert_valid(mesh);
        let mut seen = std::collections::HashSet::new();
        for &e in &mesh.edges {
            assert!(e[0] < e[1], "edge must be canonical: {e:?}");
            assert!(seen.insert(e), "duplicate edge: {e:?}");
        }
        for face in 0..mesh.face_count() {
            let start = mesh.face_offsets[face] as usize;
            let verts = &mesh.corner_verts[start..start + 3];
            let cedges = &mesh.corner_edges[start..start + 3];
            for k in 0..3 {
                let a = verts[k];
                let b = verts[(k + 1) % 3];
                let want = if a < b { [a, b] } else { [b, a] };
                assert_eq!(mesh.edges[cedges[k] as usize], want);
            }
        }
    }

    #[test]
    fn render_proxy_ignores_catmull_rom_tube_expansion() {
        // 1 segment with resolution 100_000_000 would be 3.6e9 tube corners
        // (> i32::MAX), which used to make `render_proxy` silently return None.
        let mut b = MiniBlend::new();
        let cv = b.add_struct(*b"CV\0\0", 1, "Curves", 1);
        let attrs = b.add_struct(*b"DATA", 2, "Attribute", 2);
        b.add_raw(
            3,
            [0i32, 2].into_iter().flat_map(i32::to_le_bytes).collect(),
        );
        b.set_u64(cv, 0, "Curves", "geometry.point_size", 2);
        b.set_u64(cv, 0, "Curves", "geometry.curve_size", 1);
        b.set_u64(cv, 0, "Curves", "geometry.curve_offsets", 3);
        b.set_u64(
            cv,
            0,
            "Curves",
            "geometry.attribute_storage.dna_attributes",
            2,
        );
        b.set_u64(
            cv,
            0,
            "Curves",
            "geometry.attribute_storage.dna_attributes_num",
            2,
        );
        let pos: Vec<u8> = [0.0f32, 0.0, 0.0, 0.0, 0.0, 1.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        push_attr(
            &mut b,
            attrs,
            0,
            10,
            "position",
            DT_FLOAT3,
            DOMAIN_POINT,
            2,
            false,
            pos,
        );
        push_attr(
            &mut b,
            attrs,
            1,
            20,
            "resolution",
            DT_INT32,
            DOMAIN_CURVE,
            1,
            false,
            100_000_000i32.to_le_bytes().to_vec(),
        );
        let file = b.finish();
        assert!(tessellate(&file, 1).is_none());
        let proxy = try_render_proxy(&file, 1)
            .expect("no error")
            .expect("ribbon proxy");
        assert_eq!(proxy.positions.len(), 4);
        assert_eq!(proxy.corner_verts.len(), 6);
        assert_eq!(proxy.edges.len(), 5);
        assert_unique_ribbon_edges(&proxy);
    }

    #[test]
    fn render_proxy_cyclic_and_open_ribbon_edges_are_unique() {
        let positions = [
            // open 3-point strand
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.1, 0.0, 2.0],
            // cyclic 2-point strand
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            // cyclic 3-point strand
            [2.0, 0.0, 0.0],
            [2.5, 0.0, 1.0],
            [2.0, 0.5, 1.0],
        ];
        let radii = [0.01f32; 8];
        let offsets = [0i32, 3, 5, 8];
        let cyclic = [false, true, true];
        let counts = CurveCounts {
            verts: 16,
            corners: (2 + 2 + 3) * 6,
            edges: (3 + 6) + 6 + (3 + 9),
        };
        let mesh = tessellate_ribbon(&positions, &radii, &offsets, &cyclic, counts)
            .expect("ok")
            .expect("mesh");
        assert_eq!(mesh.positions.len(), counts.verts);
        assert_eq!(mesh.corner_verts.len(), counts.corners);
        assert_eq!(mesh.edges.len(), counts.edges);
        assert_unique_ribbon_edges(&mesh);
    }

    #[test]
    fn try_render_proxy_and_try_attributes_report_malformed_payloads() {
        // Empty Curves is Ok(None), not an error.
        let mut empty = MiniBlend::new();
        let cv = empty.add_struct(*b"CV\0\0", 1, "Curves", 1);
        empty.set_u64(cv, 0, "Curves", "geometry.point_size", 0);
        empty.set_u64(cv, 0, "Curves", "geometry.curve_size", 0);
        let empty_file = empty.finish();
        assert!(try_render_proxy(&empty_file, 1).unwrap().is_none());

        // Truncated offsets must return Err, not Ok(None).
        let mut bad_off = MiniBlend::new();
        let cv = bad_off.add_struct(*b"CV\0\0", 1, "Curves", 1);
        bad_off.add_raw(3, 0i32.to_le_bytes().to_vec());
        bad_off.set_u64(cv, 0, "Curves", "geometry.point_size", 2);
        bad_off.set_u64(cv, 0, "Curves", "geometry.curve_size", 1);
        bad_off.set_u64(cv, 0, "Curves", "geometry.curve_offsets", 3);
        let bad_off_file = bad_off.finish();
        assert!(try_render_proxy(&bad_off_file, 1).is_err());

        // NaN named attribute must return Err from try_attributes.
        let mut bad_attr = MiniBlend::new();
        let cv = bad_attr.add_struct(*b"CV\0\0", 1, "Curves", 1);
        let attrs = bad_attr.add_struct(*b"DATA", 2, "Attribute", 2);
        bad_attr.add_raw(
            3,
            [0i32, 2].into_iter().flat_map(i32::to_le_bytes).collect(),
        );
        bad_attr.set_u64(cv, 0, "Curves", "geometry.point_size", 2);
        bad_attr.set_u64(cv, 0, "Curves", "geometry.curve_size", 1);
        bad_attr.set_u64(cv, 0, "Curves", "geometry.curve_offsets", 3);
        bad_attr.set_u64(
            cv,
            0,
            "Curves",
            "geometry.attribute_storage.dna_attributes",
            2,
        );
        bad_attr.set_u64(
            cv,
            0,
            "Curves",
            "geometry.attribute_storage.dna_attributes_num",
            2,
        );
        let pos: Vec<u8> = [0.0f32, 0.0, 0.0, 0.0, 0.0, 1.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let nan_vals: Vec<u8> = [1.0f32, f32::NAN]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        push_attr(
            &mut bad_attr,
            attrs,
            0,
            10,
            "position",
            DT_FLOAT3,
            DOMAIN_POINT,
            2,
            false,
            pos,
        );
        push_attr(
            &mut bad_attr,
            attrs,
            1,
            20,
            "weight",
            DT_FLOAT,
            DOMAIN_POINT,
            2,
            false,
            nan_vals,
        );
        let bad_attr_file = bad_attr.finish();
        let cv_val = bad_attr_file.get(1).unwrap();
        assert!(try_attributes(cv_val).is_err());
    }

    const LARGE_DECODE_ELEMENTS: usize = 70_000;

    fn decode_attr(dtype: i16, single: bool, count: usize, bytes: &[u8]) -> NamedAttr<'_> {
        NamedAttr {
            name: String::new(),
            domain: DOMAIN_POINT,
            dtype,
            bytes,
            count,
            single,
        }
    }

    fn finite_f32_bits(index: usize) -> u32 {
        match index % 10 {
            0 => 0x0000_0000,
            1 => 0x8000_0000,
            2 => 0x0000_0001,
            3 => 0x8000_0001,
            4 => 0x007f_ffff,
            5 => 0x807f_ffff,
            6 => 0x3f80_0000,
            7 => 0xbf80_0000,
            8 => 0x7f7f_ffff,
            _ => 0xff7f_ffff,
        }
    }

    fn encode_f32_bits(bits: &[u32], endian: Endian) -> Vec<u8> {
        let mut out = Vec::with_capacity(bits.len() * 4);
        for &bits in bits {
            match endian {
                Endian::Little => out.extend(bits.to_le_bytes()),
                Endian::Big => out.extend(bits.to_be_bytes()),
            }
        }
        out
    }

    #[test]
    fn pointcloud_large_decoders_preserve_exact_bit_patterns() {
        let f32_bits: Vec<u32> = (0..LARGE_DECODE_ELEMENTS).map(finite_f32_bits).collect();
        let bytes = encode_f32_bits(&f32_bits, Endian::Little);
        let attr = decode_attr(DT_FLOAT, false, LARGE_DECODE_ELEMENTS, &bytes);
        for decoded in [
            decode_f32(&attr, LARGE_DECODE_ELEMENTS, Endian::Little).expect("f32"),
            decode_finite_f32(&attr, LARGE_DECODE_ELEMENTS, Endian::Little).expect("finite f32"),
        ] {
            assert_eq!(decoded.len(), LARGE_DECODE_ELEMENTS);
            for (got, &want) in decoded.iter().zip(&f32_bits) {
                assert_eq!(got.to_bits(), want);
            }
        }

        let f32x3_bits: Vec<u32> = (0..LARGE_DECODE_ELEMENTS * 3)
            .map(|index| finite_f32_bits(index * 3 + 1))
            .collect();
        let bytes = encode_f32_bits(&f32x3_bits, Endian::Little);
        let attr = decode_attr(DT_FLOAT3, false, LARGE_DECODE_ELEMENTS, &bytes);
        let decoded = decode_f32x3(&attr, LARGE_DECODE_ELEMENTS, Endian::Little).expect("f32x3");
        assert_eq!(decoded.len(), LARGE_DECODE_ELEMENTS);
        for (index, value) in decoded.iter().enumerate() {
            for (component, got) in value.iter().enumerate() {
                assert_eq!(got.to_bits(), f32x3_bits[index * 3 + component]);
            }
        }

        let f32x4_bits: Vec<u32> = (0..LARGE_DECODE_ELEMENTS * 4)
            .map(|index| finite_f32_bits(index * 7 + 2))
            .collect();
        let bytes = encode_f32_bits(&f32x4_bits, Endian::Little);
        let attr = decode_attr(DT_FLOAT_COLOR, false, LARGE_DECODE_ELEMENTS, &bytes);
        let decoded = decode_f32x4(&attr, LARGE_DECODE_ELEMENTS, Endian::Little).expect("f32x4");
        assert_eq!(decoded.len(), LARGE_DECODE_ELEMENTS);
        for (index, value) in decoded.iter().enumerate() {
            for (component, got) in value.iter().enumerate() {
                assert_eq!(got.to_bits(), f32x4_bits[index * 4 + component]);
            }
        }

        let ints: Vec<i32> = (0..LARGE_DECODE_ELEMENTS)
            .map(|index| match index % 6 {
                0 => i32::MIN,
                1 => i32::MAX,
                2 => -1,
                3 => 0,
                4 => 1,
                _ => index as i32,
            })
            .collect();
        let bytes: Vec<u8> = ints.iter().flat_map(|value| value.to_le_bytes()).collect();
        let attr = decode_attr(DT_INT32, false, LARGE_DECODE_ELEMENTS, &bytes);
        let decoded = decode_i32(&attr, LARGE_DECODE_ELEMENTS, Endian::Little).expect("i32");
        assert_eq!(decoded, ints);
    }

    #[test]
    fn pointcloud_decoders_support_big_endian() {
        const COUNT: usize = 64;
        let f32_bits: Vec<u32> = (0..COUNT).map(finite_f32_bits).collect();
        let bytes = encode_f32_bits(&f32_bits, Endian::Big);
        let attr = decode_attr(DT_FLOAT, false, COUNT, &bytes);
        for decoded in [
            decode_f32(&attr, COUNT, Endian::Big).expect("big f32"),
            decode_finite_f32(&attr, COUNT, Endian::Big).expect("big finite f32"),
        ] {
            let got: Vec<u32> = decoded.iter().map(|value| value.to_bits()).collect();
            assert_eq!(got, f32_bits);
        }

        let f32x3_bits: Vec<u32> = (0..COUNT * 3)
            .map(|index| finite_f32_bits(index * 5 + 3))
            .collect();
        let bytes = encode_f32_bits(&f32x3_bits, Endian::Big);
        let attr = decode_attr(DT_FLOAT3, false, COUNT, &bytes);
        let decoded = decode_f32x3(&attr, COUNT, Endian::Big).expect("big f32x3");
        let got: Vec<u32> = decoded
            .iter()
            .flat_map(|value| value.iter().map(|component| component.to_bits()))
            .collect();
        assert_eq!(got, f32x3_bits);

        let f32x4_bits: Vec<u32> = (0..COUNT * 4)
            .map(|index| finite_f32_bits(index * 9 + 4))
            .collect();
        let bytes = encode_f32_bits(&f32x4_bits, Endian::Big);
        let attr = decode_attr(DT_FLOAT_COLOR, false, COUNT, &bytes);
        let decoded = decode_f32x4(&attr, COUNT, Endian::Big).expect("big f32x4");
        let got: Vec<u32> = decoded
            .iter()
            .flat_map(|value| value.iter().map(|component| component.to_bits()))
            .collect();
        assert_eq!(got, f32x4_bits);

        let ints: Vec<i32> = (0..COUNT)
            .map(|index| match index % 4 {
                0 => i32::MIN,
                1 => i32::MAX,
                _ => index as i32 - 20,
            })
            .collect();
        let bytes: Vec<u8> = ints.iter().flat_map(|value| value.to_be_bytes()).collect();
        let attr = decode_attr(DT_INT32, false, COUNT, &bytes);
        assert_eq!(
            decode_i32(&attr, COUNT, Endian::Big).expect("big i32"),
            ints
        );

        let mut inf_bits = f32_bits.clone();
        inf_bits[COUNT - 1] = f32::INFINITY.to_bits();
        let bytes = encode_f32_bits(&inf_bits, Endian::Big);
        let attr = decode_attr(DT_FLOAT, false, COUNT, &bytes);
        assert!(decode_f32(&attr, COUNT, Endian::Big).is_none());
        assert!(decode_finite_f32(&attr, COUNT, Endian::Big).is_none());
    }

    #[test]
    fn pointcloud_finite_decoders_reject_non_finite_at_any_position() {
        let bad_values = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        let positions = [0, LARGE_DECODE_ELEMENTS / 2, LARGE_DECODE_ELEMENTS - 1];

        for bad in bad_values {
            for position in positions {
                let mut bits = vec![0x3f80_0000u32; LARGE_DECODE_ELEMENTS];
                bits[position] = bad.to_bits();
                let bytes = encode_f32_bits(&bits, Endian::Little);
                let attr = decode_attr(DT_FLOAT, false, LARGE_DECODE_ELEMENTS, &bytes);
                assert!(decode_f32(&attr, LARGE_DECODE_ELEMENTS, Endian::Little).is_none());
                assert!(decode_finite_f32(&attr, LARGE_DECODE_ELEMENTS, Endian::Little).is_none());

                for component in 0..3 {
                    let mut bits = vec![0x3f80_0000u32; LARGE_DECODE_ELEMENTS * 3];
                    bits[position * 3 + component] = bad.to_bits();
                    let bytes = encode_f32_bits(&bits, Endian::Little);
                    let attr = decode_attr(DT_FLOAT3, false, LARGE_DECODE_ELEMENTS, &bytes);
                    assert!(decode_f32x3(&attr, LARGE_DECODE_ELEMENTS, Endian::Little).is_none());
                }

                for component in 0..4 {
                    let mut bits = vec![0x3f80_0000u32; LARGE_DECODE_ELEMENTS * 4];
                    bits[position * 4 + component] = bad.to_bits();
                    let bytes = encode_f32_bits(&bits, Endian::Little);
                    let attr = decode_attr(DT_FLOAT_COLOR, false, LARGE_DECODE_ELEMENTS, &bytes);
                    assert!(decode_f32x4(&attr, LARGE_DECODE_ELEMENTS, Endian::Little).is_none());
                }
            }
        }

        // Single-element semantics are preserved: decode_f32 accepts a
        // single NaN (its finiteness is checked by the caller), while
        // decode_finite_f32, decode_f32x3 and decode_f32x4 reject it.
        let nan_bytes = f32::NAN.to_le_bytes();
        let attr = decode_attr(DT_FLOAT, true, LARGE_DECODE_ELEMENTS, &nan_bytes);
        let decoded = decode_f32(&attr, LARGE_DECODE_ELEMENTS, Endian::Little)
            .expect("single decode_f32 does not filter");
        assert_eq!(decoded.len(), LARGE_DECODE_ELEMENTS);
        assert!(decoded.iter().all(|value| value.is_nan()));
        assert!(decode_finite_f32(&attr, LARGE_DECODE_ELEMENTS, Endian::Little).is_none());

        let nan_triple = [f32::NAN.to_bits(), 0, 0];
        let bytes = encode_f32_bits(&nan_triple, Endian::Little);
        let attr = decode_attr(DT_FLOAT3, true, LARGE_DECODE_ELEMENTS, &bytes);
        assert!(decode_f32x3(&attr, LARGE_DECODE_ELEMENTS, Endian::Little).is_none());

        let nan_color = [f32::NAN.to_bits(), 0, 0, 0];
        let bytes = encode_f32_bits(&nan_color, Endian::Little);
        let attr = decode_attr(DT_FLOAT_COLOR, true, LARGE_DECODE_ELEMENTS, &bytes);
        assert!(decode_f32x4(&attr, LARGE_DECODE_ELEMENTS, Endian::Little).is_none());
    }
}
