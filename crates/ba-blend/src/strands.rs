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
use std::collections::HashMap;
use std::f32::consts::TAU;

const TUBE_SIDES: usize = 6;
const DEFAULT_RADIUS: f32 = 0.01;

const DT_BOOL: i16 = 0;
const DT_INT8: i16 = 1;
const DT_INT32: i16 = 3;
const DT_FLOAT: i16 = 5;
const DT_FLOAT3: i16 = 7;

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
) -> Option<()> {
    if read_i32(offset_bytes, 0, endian)? != 0
        || usize::try_from(read_i32(offset_bytes, curves * 4, endian)?).ok()? != points
    {
        return None;
    }
    let mut prev = 0usize;
    let mut total_verts = 0usize;
    let mut total_corners = 0usize;
    for curve in 0..curves {
        let next = usize::try_from(read_i32(offset_bytes, (curve + 1) * 4, endian)?).ok()?;
        if next <= prev || next > points {
            return None;
        }
        let n = next - prev;
        if n >= 2 {
            let raw_type = type_attr.map_or(0, |a| a.bytes[if a.single { 0 } else { curve }] as i8);
            let ty = if (0..=3).contains(&raw_type) {
                raw_type
            } else {
                0
            };
            let is_cyclic =
                cyc_attr.is_some_and(|a| a.bytes[if a.single { 0 } else { curve }] != 0);
            let steps = if ty == 0 && !proxy {
                let raw_res = res_attr.map_or(Some(12), |a| {
                    let idx = if a.single { 0 } else { curve };
                    read_i32(a.bytes, idx * 4, endian)
                })?;
                raw_res.max(1) as usize
            } else {
                1
            };
            let segments = n - usize::from(!is_cyclic);
            let eval_spans = segments.checked_mul(steps)?;
            // A ribbon has two triangles per span, a tube two per side.
            let sides = if proxy { 1 } else { TUBE_SIDES };
            let corners = eval_spans.checked_mul(2 * sides)?.checked_mul(3)?;
            let verts = eval_spans
                .checked_add(usize::from(!is_cyclic))?
                .checked_mul(if proxy { 2 } else { TUBE_SIDES })?;
            i32::try_from(total_corners.checked_add(corners)?).ok()?;
            i32::try_from(total_verts.checked_add(verts)?).ok()?;
            if curve_has_radius(rad_attr, prev, next, ty == 0, endian)? {
                total_verts += verts;
                total_corners += corners;
                if total_corners.max(total_verts) > max_work {
                    return None;
                }
            }
        }
        prev = next;
    }
    (prev == points && total_corners > 0).then_some(())
}

fn read_curves(id: Value<'_>, max_work: usize, proxy: bool) -> Option<Mesh> {
    let blend = id.file();
    let point_i = int_field(&id, &["geometry.point_num", "geometry.point_size"])?;
    let curve_i = int_field(&id, &["geometry.curve_num", "geometry.curve_size"])?;
    let points = usize::try_from(point_i).ok()?;
    let curves = usize::try_from(curve_i).ok()?;
    if points == 0 || curves == 0 || points < curves {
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
    let storage = match id.field("geometry.attribute_storage") {
        Some(storage) => read_storage_attrs(blend, storage)?,
        None => Vec::new(),
    };

    let pos_attr = find_attr(&storage, "position", DOMAIN_POINT)?;
    if pos_attr.dtype != DT_FLOAT3 {
        return None;
    }
    validate_attr(pos_attr, points, 12)?;
    let rad_attr = find_attr(&storage, "radius", DOMAIN_POINT);
    if let Some(attr) = rad_attr {
        if attr.dtype != DT_FLOAT {
            return None;
        }
        validate_attr(attr, points, 4)?;
    }
    let type_attr = find_attr(&storage, "curve_type", DOMAIN_CURVE);
    if let Some(attr) = type_attr {
        if attr.dtype != DT_INT8 {
            return None;
        }
        validate_attr(attr, curves, 1)?;
    }
    let cyc_attr = find_attr(&storage, "cyclic", DOMAIN_CURVE);
    if let Some(attr) = cyc_attr {
        if attr.dtype != DT_BOOL && attr.dtype != DT_INT8 {
            return None;
        }
        validate_attr(attr, curves, 1)?;
    }
    let res_attr = find_attr(&storage, "resolution", DOMAIN_CURVE);
    if let Some(attr) = res_attr {
        if attr.dtype != DT_INT32 {
            return None;
        }
        validate_attr(attr, curves, 4)?;
    }

    check_curves_limit(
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
    )?;

    let mut offsets = Vec::with_capacity(curves + 1);
    for index in 0..=curves {
        offsets.push(read_i32(offset_bytes, index * 4, endian)?);
    }
    let positions = decode_f32x3(pos_attr, points, endian)?;
    let radii = match rad_attr {
        Some(attr) => decode_f32(attr, points, endian)?,
        None => vec![DEFAULT_RADIUS; points],
    };
    if radii.iter().any(|r| !r.is_finite()) {
        return None;
    }
    let curve_types = match type_attr {
        Some(attr) => decode_i8(attr, curves)?,
        None => vec![0; curves],
    };
    let cyclic = match cyc_attr {
        Some(attr) => decode_bool(attr, curves)?,
        None => vec![false; curves],
    };
    let resolutions = match res_attr {
        Some(attr) => decode_i32(attr, curves, endian)?,
        None => vec![12; curves],
    };
    let resolutions: Vec<i32> = resolutions.into_iter().map(|r| r.max(1)).collect();
    let curve_types: Vec<i8> = curve_types
        .into_iter()
        .map(|t| if (0..=3).contains(&t) { t } else { 0 })
        .collect();
    if proxy {
        tessellate_ribbon(&positions, &radii, &offsets, &cyclic)
    } else {
        tessellate_strands(
            &positions,
            &radii,
            &offsets,
            &curve_types,
            &resolutions,
            &cyclic,
        )
    }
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
    let active = match rad_attr {
        None => usize::from(DEFAULT_RADIUS > 0.0) * count,
        Some(attr) if attr.single => {
            let value = read_f32(attr.bytes, 0, endian)?;
            if !value.is_finite() {
                return None;
            }
            usize::from(value > 0.0) * count
        }
        Some(attr) => {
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
    let radii = match rad_attr {
        Some(attr) => decode_f32(attr, count, endian)?,
        None => vec![DEFAULT_RADIUS; count],
    };
    if radii.iter().any(|r| !r.is_finite()) {
        return None;
    }
    tessellate_points(&positions, &radii)
}

fn tessellate_ribbon(
    positions: &[[f32; 3]],
    radii: &[f32],
    offsets: &[i32],
    cyclic: &[bool],
) -> Option<Mesh> {
    if positions.is_empty() || offsets.len() < 2 || positions.len() != radii.len() {
        return None;
    }
    let curves = offsets.len() - 1;
    if cyclic.len() != curves {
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
    if !cyclic.contains(&true) {
        return open_ribbons(positions, radii, offsets);
    }
    let mut builder = Builder::new();
    for (curve, range) in offsets.windows(2).map(|w| w[0] as usize..w[1] as usize).enumerate() {
        let (slice, rslice) = (positions.get(range.clone())?, radii.get(range)?);
        let count = slice.len();
        if count < 2 || rslice.iter().all(|&r| r == 0.0) {
            continue;
        }
        let is_cyclic = cyclic[curve];
        let spans = if is_cyclic { count } else { count - 1 };
        let base = i32::try_from(builder.positions.len()).ok()?;
        let mut vertices = vec![[0.; 3]; 2 * count];
        ribbon_vertices(slice, rslice, is_cyclic, &mut vertices);
        for vertex in vertices {
            builder.add_vertex(vertex)?;
        }
        for i in 0..spans {
            let a0 = base.checked_add(i32::try_from(2 * i).ok()?)?;
            let a1 = a0.checked_add(1)?;
            let (b0, b1) = if i + 1 == count {
                (base, base.checked_add(1)?)
            } else {
                (a0.checked_add(2)?, a1.checked_add(2)?)
            };
            builder.add_face(a0, a1, b0)?;
            builder.add_face(a1, b1, b0)?;
        }
    }
    builder.finish()
}

/// Strands of `curves` with a proxy: two or more points and some width.
fn ribbon_strands<'a>(
    offsets: &'a [i32],
    radii: &'a [f32],
) -> impl Iterator<Item = std::ops::Range<usize>> + 'a {
    offsets
        .windows(2)
        .map(|w| w[0] as usize..w[1] as usize)
        .filter(|range| range.len() >= 2 && radii[range.clone()].iter().any(|&r| r != 0.0))
}

/// The ribbon of open strands. Its layout follows from the strand lengths, so
/// every array is sized up front and filled in parallel; the order matches
/// [`Builder::finish`].
fn open_ribbons(positions: &[[f32; 3]], radii: &[f32], offsets: &[i32]) -> Option<Mesh> {
    let strands: Vec<_> = ribbon_strands(offsets, radii).collect();
    let points: usize = strands.iter().map(ExactSizeIterator::len).sum();
    let faces = 2 * (points - strands.len());
    if faces == 0 {
        return None;
    }
    // Blender's mesh indices are signed 32-bit.
    i32::try_from(faces.checked_mul(3)?).ok()?;
    let edges = 4 * points - 3 * strands.len();
    let mut out = Mesh {
        positions: vec![[0.; 3]; 2 * points],
        edges: vec![[0; 2]; edges],
        corner_verts: vec![0; 3 * faces],
        corner_edges: vec![0; 3 * faces],
        face_offsets: (0..=faces as i32).map(|f| 3 * f).collect(),
        material_indices: vec![0; faces],
        sharp_face: vec![false; faces],
        normals: vec![[0.; 3]; 2 * points],
        ..Default::default()
    };
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(points.div_ceil(65_536));
    let share = points.div_ceil(workers);
    std::thread::scope(|scope| {
        let mut rest = strands.as_slice();
        let mut vertices = out.positions.as_mut_slice();
        let mut normals = out.normals.as_mut_slice();
        let mut edge_list = out.edges.as_mut_slice();
        let mut corners = out.corner_verts.as_mut_slice();
        let mut corner_edges = out.corner_edges.as_mut_slice();
        let (mut vertex, mut edge) = (0usize, 0usize);
        while !rest.is_empty() {
            let mut count = 0;
            let mut taken = 0;
            while taken < rest.len() && count < share {
                count += rest[taken].len();
                taken += 1;
            }
            let (own, next) = rest.split_at(taken);
            rest = next;
            let spans = count - taken;
            let mine = (
                vertices.split_off_mut(..2 * count)?,
                normals.split_off_mut(..2 * count)?,
                edge_list.split_off_mut(..4 * count - 3 * taken)?,
                corners.split_off_mut(..6 * spans)?,
                corner_edges.split_off_mut(..6 * spans)?,
            );
            let (first_vertex, first_edge) = (vertex as i32, edge as i32);
            vertex += 2 * count;
            edge += 4 * count - 3 * taken;
            let fill = move || {
                let (vertices, normals, edge_list, corners, corner_edges) = mine;
                let (mut v, mut e, mut c) = (0usize, 0usize, 0usize);
                for range in own {
                    let n = range.len();
                    ribbon_vertices(
                        &positions[range.clone()],
                        &radii[range.clone()],
                        false,
                        &mut vertices[v..v + 2 * n],
                    );
                    let mut rung = first_edge + e as i32;
                    let a = first_vertex + v as i32;
                    edge_list[e] = [a, a + 1];
                    e += 1;
                    for span in 0..n - 1 {
                        let a = a + 2 * span as i32;
                        let [b, near, far] = [a + 1, a + 2, a + 3];
                        let new = first_edge + e as i32;
                        // Rung a-b exists: diagonal, side, side, next rung.
                        edge_list[e..e + 4]
                            .copy_from_slice(&[[b, near], [a, near], [b, far], [near, far]]);
                        e += 4;
                        corners[c..c + 6].copy_from_slice(&[a, b, near, b, far, near]);
                        corner_edges[c..c + 6]
                            .copy_from_slice(&[rung, new, new + 1, new + 2, new + 3, new]);
                        c += 6;
                        rung = new + 3;
                        let at = v + 2 * span;
                        for [i, j, k] in [[at, at + 1, at + 2], [at + 1, at + 3, at + 2]] {
                            let p = vertices[i];
                            let normal = cross(sub(vertices[j], p), sub(vertices[k], p));
                            if normal.iter().all(|v| v.is_finite()) {
                                for index in [i, j, k] {
                                    normals[index] = add(normals[index], normal);
                                }
                            }
                        }
                    }
                    for normal in &mut normals[v..v + 2 * n] {
                        *normal = normalize(*normal).unwrap_or([0.0, 0.0, 1.0]);
                    }
                    v += 2 * n;
                }
            };
            if workers == 1 {
                fill();
            } else {
                scope.spawn(fill);
            }
        }
        Some(())
    })?;
    out.positions
        .iter()
        .all(|p| p.iter().all(|v| v.is_finite()))
        .then_some(out)
}

/// Two vertices on either side of each point, carried without twisting.
fn ribbon_vertices(slice: &[[f32; 3]], radii: &[f32], is_cyclic: bool, out: &mut [[f32; 3]]) {
    let count = slice.len();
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
        let offset = mul(side, radii[i].max(0.0));
        out[2 * i] = add(slice[i], offset);
        out[2 * i + 1] = sub(slice[i], offset);
    }
}

/// Every byte [`render_proxy`] depends on, for callers that share its result.
#[must_use]
pub fn proxy_inputs<'a>(file: &'a crate::Blend<'a>, old: u64) -> Option<Vec<&'a [u8]>> {
    let id = file.get(old).filter(|id| id.ty() == "Curves")?;
    let mut out = vec![id.data("geometry.curve_offsets")?];
    for attr in read_storage_attrs(file, id.field("geometry.attribute_storage")?)? {
        let tag: &[u8] = match (attr.name.as_str(), attr.single) {
            ("position", false) => b"p",
            ("position", true) => b"P",
            ("radius", false) => b"r",
            ("radius", true) => b"R",
            ("curve_type", false) => b"t",
            ("curve_type", true) => b"T",
            ("cyclic", false) => b"c",
            ("cyclic", true) => b"C",
            ("resolution", false) => b"n",
            ("resolution", true) => b"N",
            _ => continue,
        };
        out.extend([tag, attr.bytes]);
    }
    Some(out)
}
/// Compact triangle proxy for the native Curves (`CV`) ID at `old`, retaining
/// the control points for binding while the renderer evaluates the strands.
#[must_use]
pub fn render_proxy(file: &crate::Blend<'_>, old: u64) -> Option<crate::mesh::Mesh> {
    let id = file.get(old)?;
    match id.ty() {
        "Curves" => read_curves(id, usize::MAX, true),
        _ => None,
    }
}

/// Most control points and strands [`render_proxy`] can hold: its triangle
/// corners use Blender's signed 32-bit mesh indices.
#[must_use]
pub fn proxy_fits(points: usize, strands: usize) -> bool {
    points.saturating_sub(strands) <= i32::MAX as usize / 6
}

/// Whether a Curves ID has something to draw, so that a missing proxy means
/// its data could not be used.
#[must_use]
pub fn has_strands(file: &crate::Blend<'_>, old: u64) -> bool {
    let Some(id) = file.get(old).filter(|id| id.ty() == "Curves") else {
        return false;
    };
    let count = |names| int_field(&id, names).unwrap_or(0);
    let points = count(&["geometry.point_num", "geometry.point_size"]);
    let strands = count(&["geometry.curve_num", "geometry.curve_size"]);
    let visible = || {
        let storage = id.field("geometry.attribute_storage")?;
        let attrs = read_storage_attrs(file, storage)?;
        let radius = find_attr(&attrs, "radius", DOMAIN_POINT)?;
        Some(radius.bytes.iter().any(|&b| b != 0))
    };
    points > strands && strands > 0 && visible().unwrap_or(true)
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
/// that is not part of its geometry.
#[must_use]
pub fn attributes(id: Value<'_>) -> Option<(usize, usize, Vec<StrandAttribute>)> {
    if id.ty() != "Curves" {
        return None;
    }
    let endian = id.header().endian;
    let points =
        usize::try_from(int_field(&id, &["geometry.point_num", "geometry.point_size"])?).ok()?;
    let strands =
        usize::try_from(int_field(&id, &["geometry.curve_num", "geometry.curve_size"])?).ok()?;
    let storage = match id.field("geometry.attribute_storage") {
        Some(storage) => read_storage_attrs(id.file(), storage)?,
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
            DT_BOOL | DT_INT8 => (1, 1),
            DT_INT32 | DT_FLOAT => (1, 4),
            6 => (2, 8),
            DT_FLOAT3 => (3, 12),
            10 | 11 => (4, 16),
            _ => continue,
        };
        validate_attr(&attr, count, stride)?;
        let decode = |item: &[u8]| -> Vec<f32> {
            match attr.dtype {
                DT_BOOL => vec![f32::from(u8::from(item[0] != 0))],
                DT_INT8 => vec![f32::from(item[0] as i8)],
                DT_INT32 => item
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| endian.u32(b) as i32 as f32)
                    .collect(),
                _ => item.as_chunks::<4>().0.iter().map(|&b| endian.f32(b)).collect(),
            }
        };
        let values: Vec<f32> = if attr.single {
            decode(attr.bytes.get(..stride)?).repeat(count)
        } else {
            attr.bytes.get(..count.checked_mul(stride)?)?.chunks(stride).flat_map(decode).collect()
        };
        if !values.iter().all(|v| v.is_finite()) {
            return None;
        }
        out.push(StrandAttribute {
            name: attr.name,
            per_strand,
            width,
            values,
        });
    }
    Some((points, strands, out))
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
        "Curves" => read_curves(id, max_work, false),
        "PointCloud" => read_pointcloud(id, max_work),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_ribbons_match_the_general_builder() {
        // Enough strands for several workers, with skipped ones between.
        let (mut positions, mut radii, mut offsets) = (Vec::new(), Vec::new(), vec![0]);
        for strand in 0..40_000 {
            let points = 1 + strand % 6;
            for k in 0..points {
                let t = k as f32;
                positions.push([strand as f32 * 0.1, (t * 1.7).sin(), t]);
                radii.push(if strand % 11 == 0 { 0.0 } else { 0.01 / (1.0 + t) });
            }
            offsets.push(positions.len() as i32);
        }
        let fast = open_ribbons(&positions, &radii, &offsets).unwrap();
        let mut builder = Builder::new();
        for range in ribbon_strands(&offsets, &radii) {
            let base = builder.positions.len() as i32;
            let mut vertices = vec![[0.; 3]; 2 * range.len()];
            ribbon_vertices(&positions[range.clone()], &radii[range.clone()], false, &mut vertices);
            for v in vertices {
                builder.add_vertex(v).unwrap();
            }
            for i in 0..range.len() as i32 - 1 {
                let a = base + 2 * i;
                builder.add_face(a, a + 1, a + 2).unwrap();
                builder.add_face(a + 1, a + 3, a + 2).unwrap();
            }
        }
        let slow = builder.finish().unwrap();
        assert_eq!(fast.positions, slow.positions);
        assert_eq!(fast.edges, slow.edges);
        assert_eq!(fast.corner_verts, slow.corner_verts);
        assert_eq!(fast.corner_edges, slow.corner_edges);
        assert_eq!(fast.face_offsets, slow.face_offsets);
        assert_eq!(fast.normals, slow.normals);
    }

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
}
