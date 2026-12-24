//! Native readers for saved-frame simulation and mesh cache data.
//!
//! The readers never execute a simulation: they decode baked point caches
//! (`.bphys`), MDD/PC2 mesh caches and Alembic Ogawa polymesh samples as raw
//! position arrays.

use super::{
    AttributeValues, ColorAttribute, CustomNormals, Float2Attribute, GenericAttribute, Mesh,
    MeshDomain,
};
use std::collections::HashMap;
use std::io::Read;
use std::path::Path;
use std::sync::{Arc, RwLock};

const FRAME_SNAP_EPS: f32 = 0.0001;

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
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let mut file = std::fs::File::open(path).ok()?;
    let mut data = Vec::new();
    data.try_reserve_exact(usize::try_from(meta.len()).ok()?)
        .ok()?;
    file.read_to_end(&mut data).ok()?;
    Some(data)
}

#[derive(Clone, Copy)]
struct Range {
    index: [usize; 2],
    factor: f32,
}

fn calc_range(frame: f32, interp: i32, frame_tot: usize) -> Option<Range> {
    if frame_tot == 0 {
        return None;
    }
    if interp == 0 {
        let index = (frame.round() as i64).clamp(0, frame_tot as i64 - 1) as usize;
        return Some(Range {
            index: [index, index],
            factor: 1.0,
        });
    }
    let tframe = frame.floor();
    let frac = frame - tframe;
    let first = tframe as i64;
    if frac <= FRAME_SNAP_EPS {
        let index = first.clamp(0, frame_tot as i64 - 1) as usize;
        return Some(Range {
            index: [index, index],
            factor: 1.0,
        });
    }
    let second = first.checked_add(1)?;
    if first >= frame_tot as i64 || second >= frame_tot as i64 {
        let index = frame_tot - 1;
        return Some(Range {
            index: [index, index],
            factor: 1.0,
        });
    }
    if first < 0 || second < 0 {
        return Some(Range {
            index: [0, 0],
            factor: 1.0,
        });
    }
    Some(Range {
        index: [first as usize, second as usize],
        factor: frac,
    })
}

fn read_f32_at(data: &[u8], pos: usize, big: bool) -> Option<f32> {
    let bytes: [u8; 4] = data.get(pos..pos.checked_add(4)?)?.try_into().ok()?;
    Some(if big {
        f32::from_be_bytes(bytes)
    } else {
        f32::from_le_bytes(bytes)
    })
}

fn read_frame(
    data: &[u8],
    frame_offset: usize,
    verts: usize,
    bytes_per_vertex: usize,
    index: usize,
    big: bool,
) -> Option<Vec<[f32; 3]>> {
    let stride = verts.checked_mul(bytes_per_vertex)?;
    let start = frame_offset.checked_add(index.checked_mul(stride)?)?;
    let slice = data.get(start..start.checked_add(stride)?)?;
    let mut out = Vec::new();
    out.try_reserve_exact(verts).ok()?;
    for i in 0..verts {
        let p = i * 12;
        out.push([
            read_f32_at(slice, p, big)?,
            read_f32_at(slice, p + 4, big)?,
            read_f32_at(slice, p + 8, big)?,
        ]);
    }
    Some(out)
}

fn combine(first: Vec<[f32; 3]>, second: Option<Vec<[f32; 3]>>, factor: f32) -> Vec<[f32; 3]> {
    let Some(second) = second else {
        return first;
    };
    if factor >= 1.0 || second.len() != first.len() {
        return second;
    }
    let inv = 1.0 - factor;
    first
        .into_iter()
        .zip(second)
        .map(|(a, b)| {
            [
                a[0] * inv + b[0] * factor,
                a[1] * inv + b[1] * factor,
                a[2] * inv + b[2] * factor,
            ]
        })
        .collect()
}

/// Read an MDD mesh cache frame for `verts` vertices.
pub fn mesh_cache_type_positions(
    data: &[u8],
    format: MeshCacheFormat,
    verts: usize,
    interp: i32,
    time: f32,
    fps: f32,
    time_mode: i32,
) -> Option<Vec<[f32; 3]>> {
    if verts == 0 || !time.is_finite() {
        return None;
    }
    match format {
        MeshCacheFormat::Mdd => mdd_positions(data, verts, interp, time, time_mode),
        MeshCacheFormat::Pc2 => pc2_positions(data, verts, interp, time, fps, time_mode),
    }
}

/// Decode MDD (big endian header/timestamps/positions).
pub fn mdd_positions(
    data: &[u8],
    verts: usize,
    interp: i32,
    time: f32,
    time_mode: i32,
) -> Option<Vec<[f32; 3]>> {
    if data.len() < 8 {
        return None;
    }
    let frames = u32::from_be_bytes(data[0..4].try_into().ok()?) as usize;
    let file_verts = u32::from_be_bytes(data[4..8].try_into().ok()?) as usize;
    if file_verts != verts || frames == 0 {
        return None;
    }
    let times_len = frames.checked_mul(4)?;
    let data_offset = 8usize.checked_add(times_len)?;
    let frame_bytes = verts.checked_mul(12)?;
    let expected = data_offset.checked_add(frames.checked_mul(frame_bytes)?)?;
    if data.len() < expected {
        return None;
    }
    let frame = match time_mode {
        0 => time,
        1 => {
            let mut previous = f32::MAX;
            let mut frame = None;
            for i in 0..frames {
                let stamp = read_f32_at(data, 8 + i * 4, true)?;
                if stamp >= time {
                    frame = Some(if previous == f32::MAX {
                        0.0
                    } else {
                        let range = stamp - previous;
                        if range <= FRAME_SNAP_EPS {
                            i as f32
                        } else {
                            (i as f32 - 1.0) + (time - previous) / range
                        }
                    });
                    break;
                }
                previous = stamp;
            }
            frame.unwrap_or((frames - 1) as f32)
        }
        _ => time.clamp(0.0, 1.0) * frames as f32,
    };
    let range = calc_range(frame, interp, frames)?;
    let first = read_frame(data, data_offset, verts, 12, range.index[0], true)?;
    if range.index[0] == range.index[1] || range.factor >= 1.0 {
        return Some(first);
    }
    let second = read_frame(data, data_offset, verts, 12, range.index[1], true)?;
    Some(combine(first, Some(second), range.factor))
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
    if data.len() < 32 || &data[0..12] != b"POINTCACHE2\0" {
        return None;
    }
    let file_verts = i32::from_le_bytes(data[16..20].try_into().ok()?);
    let start = read_f32_at(data, 20, false)?;
    let sampling = read_f32_at(data, 24, false)?;
    let frames = i32::from_le_bytes(data[28..32].try_into().ok()?);
    if file_verts < 0 || file_verts as usize != verts || frames <= 0 {
        return None;
    }
    let frames = frames as usize;
    let frame_bytes = verts.checked_mul(12)?;
    let expected = 32usize.checked_add(frames.checked_mul(frame_bytes)?)?;
    if data.len() < expected {
        return None;
    }
    let frame = match time_mode {
        0 => time,
        1 => {
            if !sampling.is_finite() || sampling == 0.0 || !fps.is_finite() || fps == 0.0 {
                return None;
            }
            // MOD_meshcache_pc2.cc::meshcache_read_pc2_range_from_time
            // explicitly divides by fps, even for seconds-mode input.
            let mut f = (time / fps - start) / sampling;
            if f >= frames as f32 {
                f = frames as f32 - 1.0;
            } else if f < 0.0 {
                f = 0.0;
            }
            f
        }
        _ => time.clamp(0.0, 1.0) * frames as f32,
    };
    let range = calc_range(frame, interp, frames)?;
    let first = read_frame(data, 32, verts, 12, range.index[0], false)?;
    if range.index[0] == range.index[1] || range.factor >= 1.0 {
        return Some(first);
    }
    let second = read_frame(data, 32, verts, 12, range.index[1], false)?;
    Some(combine(first, Some(second), range.factor))
}

fn zstd_decode(input: &[u8], out_len: usize) -> Option<Vec<u8>> {
    let mut stream = ruzstd::decoding::StreamingDecoder::new(input).ok()?;
    let mut out = Vec::new();

    (&mut stream)
        .take((out_len as u64).saturating_add(1))
        .read_to_end(&mut out)
        .ok()?;
    (out.len() == out_len).then_some(out)
}

fn unfilter_transpose_delta(src: &[u8], items: usize, item_size: usize) -> Option<Vec<u8>> {
    let len = items.checked_mul(item_size)?;
    if src.len() != len {
        return None;
    }
    let mut out = vec![0u8; len];
    for byte in 0..item_size {
        let mut prev = 0u8;
        let row = byte * items;
        for item in 0..items {
            let v = src[row + item].wrapping_add(prev);
            prev = v;
            out[item * item_size + byte] = v;
        }
    }
    Some(out)
}

fn bphys_sizes(data_type: usize) -> Option<usize> {
    Some(match data_type {
        0 => 4,
        1 | 2 | 4 | 6 => 12,
        3 => 16,
        5 => 4,
        // sizeof(BoidData): float health + float acc[3] + short state_id + short mode
        7 => 20,
        _ => return None,
    })
}

fn read_bphys_field(
    data: &[u8],
    pos: &mut usize,
    items: usize,
    item_size: usize,
    compressed: bool,
) -> Option<Vec<u8>> {
    let out_len = items.checked_mul(item_size)?;
    if compressed {
        let tag = *data.get(*pos)?;
        *pos += 1;
        match tag {
            0 => {
                let end = (*pos).checked_add(out_len)?;
                let bytes = data.get(*pos..end)?.to_vec();
                *pos = end;
                Some(bytes)
            }
            3 | 4 | 8 => {
                let len = u32::from_le_bytes(data.get(*pos..*pos + 4)?.try_into().ok()?) as usize;
                *pos += 4;
                let end = (*pos).checked_add(len)?;
                let input = data.get(*pos..end)?;
                *pos = end;
                if len == 0 {
                    return (out_len == 0).then(Vec::new);
                }
                let decompressed = zstd_decode(input, out_len)?;
                if tag == 3 {
                    unfilter_transpose_delta(&decompressed, items, item_size)
                } else {
                    Some(decompressed)
                }
            }
            _ => None,
        }
    } else {
        let end = (*pos).checked_add(out_len)?;
        let bytes = data.get(*pos..end)?.to_vec();
        *pos = end;
        Some(bytes)
    }
}

fn parse_bphys_fields(
    data: &[u8],
    kind: PointCacheKind,
) -> Option<(usize, [Option<Vec<u8>>; 8])> {
    if data.len() < 20 || &data[0..8] != b"BPHYSICS" {
        return None;
    }
    let typeflag = u32::from_le_bytes(data[8..12].try_into().ok()?);
    let file_type = typeflag & 0xffff;
    let flags = typeflag & 0xffff_0000;
    if file_type != kind as u32 {
        return None;
    }
    let compressed = flags & (1 << 16) != 0;
    let mut pos = 12usize;
    let totpoint =
        u32::from_le_bytes(data.get(pos..pos.checked_add(4)?)?.try_into().ok()?) as usize;
    pos += 4;
    let data_types = u32::from_le_bytes(data.get(pos..pos.checked_add(4)?)?.try_into().ok()?);
    pos += 4;
    let mut fields: [Option<Vec<u8>>; 8] = std::array::from_fn(|_| None);
    if totpoint == 0 {
        return Some((0, fields));
    }
    if compressed {
        for (j, slot) in fields.iter_mut().enumerate() {
            if data_types & (1 << j) == 0 {
                continue;
            }
            let size = bphys_sizes(j)?;
            *slot = Some(read_bphys_field(data, &mut pos, totpoint, size, true)?);
        }
    } else {
        for (j, slot) in fields.iter_mut().enumerate() {
            if data_types & (1 << j) != 0 {
                let size = bphys_sizes(j)?;
                let len = totpoint.checked_mul(size)?;
                data.get(pos..pos.checked_add(len)?)?;
                slot.replace(Vec::with_capacity(len));
            }
        }
        for _ in 0..totpoint {
            for (j, slot) in fields.iter_mut().enumerate() {
                if let Some(out) = slot {
                    let size = bphys_sizes(j)?;
                    let end = pos.checked_add(size)?;
                    out.extend_from_slice(data.get(pos..end)?);
                    pos = end;
                }
            }
        }
    }
    Some((totpoint, fields))
}

fn decode_vec3(bytes: &[u8], count: usize) -> Option<Vec<[f32; 3]>> {
    if bytes.len() != count.checked_mul(12)? {
        return None;
    }
    let mut out = Vec::new();
    out.try_reserve_exact(count).ok()?;
    for i in 0..count {
        let p = i * 12;
        out.push([
            read_f32_at(bytes, p, false)?,
            read_f32_at(bytes, p + 4, false)?,
            read_f32_at(bytes, p + 8, false)?,
        ]);
    }
    Some(out)
}

fn decode_vec4(bytes: &[u8], count: usize) -> Option<Vec<[f32; 4]>> {
    if bytes.len() != count.checked_mul(16)? {
        return None;
    }
    let mut out = Vec::new();
    out.try_reserve_exact(count).ok()?;
    for i in 0..count {
        let p = i * 16;
        out.push([
            read_f32_at(bytes, p, false)?,
            read_f32_at(bytes, p + 4, false)?,
            read_f32_at(bytes, p + 8, false)?,
            read_f32_at(bytes, p + 12, false)?,
        ]);
    }
    Some(out)
}

/// Decode a baked saved-frame `.bphys` point cache file into positions.
pub fn parse_bphys(data: &[u8], kind: PointCacheKind) -> Option<Vec<[f32; 3]>> {
    let (totpoint, fields) = parse_bphys_fields(data, kind)?;
    if totpoint == 0 {
        return None;
    }
    decode_vec3(fields[1].as_ref()?, totpoint)
}

/// Decode a baked particle `.bphys` frame (including empty frames and sparse
/// indexed records with velocity, rotation, angular velocity, size and times).
pub fn parse_bphys_particles(data: &[u8]) -> Option<BphysParticleFrame> {
    let (totpoint, fields) = parse_bphys_fields(data, PointCacheKind::Particles)?;
    if totpoint == 0 {
        return Some(BphysParticleFrame::default());
    }
    let indices = match fields[0].as_ref() {
        Some(bytes) => {
            if bytes.len() != totpoint.checked_mul(4)? {
                return None;
            }
            let mut out = Vec::new();
            out.try_reserve_exact(totpoint).ok()?;
            for i in 0..totpoint {
                let p = i * 4;
                out.push(u32::from_le_bytes(bytes[p..p + 4].try_into().ok()?));
            }
            Some(out)
        }
        None => None,
    };
    let sizes = match fields[5].as_ref() {
        Some(bytes) => {
            if bytes.len() != totpoint.checked_mul(4)? {
                return None;
            }
            let mut out = Vec::new();
            out.try_reserve_exact(totpoint).ok()?;
            for i in 0..totpoint {
                out.push(read_f32_at(bytes, i * 4, false)?);
            }
            Some(out)
        }
        None => None,
    };
    let locations = match fields[1].as_deref() {
        Some(b) => Some(decode_vec3(b, totpoint)?),
        None => None,
    };
    let velocities = match fields[2].as_deref() {
        Some(b) => Some(decode_vec3(b, totpoint)?),
        None => None,
    };
    let rotations = match fields[3].as_deref() {
        Some(b) => Some(decode_vec4(b, totpoint)?),
        None => None,
    };
    let avelocities = match fields[4].as_deref() {
        Some(b) => Some(decode_vec3(b, totpoint)?),
        None => None,
    };
    let times = match fields[6].as_deref() {
        Some(b) => Some(decode_vec3(b, totpoint)?),
        None => None,
    };
    Some(BphysParticleFrame {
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

// ---------------------------------------------------------------------------
// Shared mesh-sequence cache helpers (Alembic Ogawa + OpenUSD)
// ---------------------------------------------------------------------------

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
    /// Velocity attribute name from `CacheFile.velocity_name` (e.g. `".velocities"`, `"v"`).
    /// Empty selects the format default.
    pub velocity_name: &'a str,
    /// Multiplier converting cached velocity values to Blender's units/second
    /// (`velocity_scale * if velocity_unit == FRAME { fps } else { 1.0 }`).
    pub velocity_factor: f32,
    /// Material slot names on the owning Blender object, used to map Alembic
    /// `FaceSet` and USD `GeomSubset` names to `material_indices`.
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

/// Blender `BKE_subdiv_sharpness_to_crease_f`: maps OpenSubdiv sharpness in
/// `[0, 10]` (with `>= 10` or `+inf` as infinitely sharp) to Blender crease in `[0, 1]`.
#[must_use]
pub fn sharpness_to_crease(sharpness: f32) -> f32 {
    if !sharpness.is_finite() {
        return if sharpness.is_sign_positive() { 1.0 } else { 0.0 };
    }
    if sharpness <= 0.0 {
        0.0
    } else if sharpness >= 10.0 {
        1.0
    } else {
        (sharpness * 0.1).sqrt()
    }
}

#[inline]
pub(crate) fn edge_key(a: i32, b: i32) -> u64 {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    ((lo as u32 as u64) << 32) | (hi as u32 as u64)
}

/// Build explicit undirected edges and per-corner edge indices from CSR polygons.
pub(crate) fn build_edges_from_faces(
    face_offsets: &[i32],
    corner_verts: &[i32],
) -> (Vec<[i32; 2]>, Vec<i32>, HashMap<u64, i32>) {
    let est = corner_verts.len() / 2 + 1;
    let mut edge_map: HashMap<u64, i32> = HashMap::with_capacity(est);
    let mut edges: Vec<[i32; 2]> = Vec::with_capacity(est);
    let mut corner_edges: Vec<i32> = Vec::with_capacity(corner_verts.len());
    for pair in face_offsets.windows(2) {
        let start = pair[0] as usize;
        let end = pair[1] as usize;
        let face = &corner_verts[start..end];
        let flen = face.len();
        for k in 0..flen {
            let a = face[k];
            let b = face[if k + 1 == flen { 0 } else { k + 1 }];
            let key = edge_key(a, b);
            let edge_idx = *edge_map.entry(key).or_insert_with(|| {
                let idx = edges.len() as i32;
                edges.push([a, b]);
                idx
            });
            corner_edges.push(edge_idx);
        }
    }
    (edges, corner_edges, edge_map)
}

/// Reverse each polygon's contiguous slice in-place (used for Alembic CW->CCW
/// and USD `leftHanded` winding conversion on `corner_verts` and face-varying data).
pub(crate) fn reverse_per_face<T>(values: &mut [T], face_offsets: &[i32]) {
    for pair in face_offsets.windows(2) {
        let start = pair[0] as usize;
        let end = pair[1] as usize;
        if let Some(slice) = values.get_mut(start..end) {
            slice.reverse();
        }
    }
}

/// Decode IEEE-754 binary16 into `f32`.
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1f;
    let mant = (bits & 0x3ff) as u32;
    let fbits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 1i32;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            sign | (((e + 127 - 15) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | (((exp as u32) + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(fbits)
}

/// Append `crease_edge` and/or `crease_vert` generic attributes from OpenSubdiv
/// crease/corner arrays (shared by Alembic SubD and USD `UsdGeomMesh`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_crease_attributes(
    edge_count: usize,
    vert_count: usize,
    edge_map: &HashMap<u64, i32>,
    crease_indices: Option<&[i32]>,
    crease_lengths: Option<&[i32]>,
    crease_sharpnesses: Option<&[f32]>,
    corner_indices: Option<&[i32]>,
    corner_sharpnesses: Option<&[f32]>,
    out: &mut Vec<GenericAttribute>,
) {
    if let (Some(indices), Some(lengths), Some(sharpnesses)) =
        (crease_indices, crease_lengths, crease_sharpnesses)
        && edge_count > 0
        && !lengths.is_empty()
        && !sharpnesses.is_empty()
    {
        let total_segs: usize = lengths
            .iter()
            .filter(|&&l| l >= 2)
            .map(|&l| (l - 1) as usize)
            .sum();
        let per_crease = sharpnesses.len() == lengths.len();
        let per_segment = !per_crease && sharpnesses.len() == total_segs;
        if per_crease || per_segment {
            let mut creases = vec![0.0f32; edge_count];
            let mut any = false;
            let mut cursor = 0usize;
            let mut seg_cursor = 0usize;
            for (ci, &len) in lengths.iter().enumerate() {
                if len < 0 {
                    break;
                }
                let len = len as usize;
                let Some(chain) = indices.get(cursor..cursor.saturating_add(len)) else {
                    break;
                };
                cursor += len;
                if len < 2 {
                    continue;
                }
                for pair in chain.windows(2) {
                    let raw = if per_crease {
                        sharpnesses[ci]
                    } else {
                        sharpnesses[seg_cursor]
                    };
                    seg_cursor += 1;
                    let c = sharpness_to_crease(raw);
                    if c > 0.0
                        && let Some(&ei) = edge_map.get(&edge_key(pair[0], pair[1]))
                    {
                        creases[ei as usize] = c;
                        any = true;
                    }
                }
            }
            if any {
                out.push(GenericAttribute {
                    name: "crease_edge".to_owned(),
                    domain: MeshDomain::Edge,
                    values: AttributeValues::Float(creases),
                    single: false,
                });
            }
        }
    }
    if let (Some(indices), Some(sharpnesses)) = (corner_indices, corner_sharpnesses)
        && vert_count > 0
        && !indices.is_empty()
        && indices.len() == sharpnesses.len()
    {
        let mut creases = vec![0.0f32; vert_count];
        let mut any = false;
        for (&vi, &raw) in indices.iter().zip(sharpnesses) {
            if let Ok(u) = usize::try_from(vi)
                && u < vert_count
            {
                let c = sharpness_to_crease(raw);
                if c > 0.0 {
                    creases[u] = c;
                    any = true;
                }
            }
        }
        if any {
            out.push(GenericAttribute {
                name: "crease_vert".to_owned(),
                domain: MeshDomain::Point,
                values: AttributeValues::Float(creases),
                single: false,
            });
        }
    }
}

/// Resolve a `FaceSet` or `GeomSubset` name (plus optional bound material leaf
/// name) to a Blender material slot index.
pub(crate) fn resolve_material_slot(
    name: &str,
    bound_material: Option<&str>,
    fallback_idx: usize,
    material_names: &[String],
) -> Option<i32> {
    if material_names.is_empty() {
        return i32::try_from(fallback_idx).ok();
    }
    if let Some(mat) = bound_material
        && let Some(pos) = material_names.iter().position(|m| m == mat)
    {
        return i32::try_from(pos).ok();
    }
    if let Some(pos) = material_names.iter().position(|m| m == name) {
        return i32::try_from(pos).ok();
    }
    None
}

// ---------------------------------------------------------------------------
// Alembic Ogawa reader (full PolyMesh/SubD including varying topology)
// ---------------------------------------------------------------------------

// Alembic::Util::PlainOldDataType values.
const POD_BOOL: u32 = 0;
const POD_UINT8: u32 = 1;
const POD_INT8: u32 = 2;
const POD_UINT16: u32 = 3;
const POD_INT16: u32 = 4;
const POD_UINT32: u32 = 5;
const POD_INT32: u32 = 6;
const POD_UINT64: u32 = 7;
const POD_INT64: u32 = 8;
const POD_FLOAT16: u32 = 9;
const POD_FLOAT32: u32 = 10;
const POD_FLOAT64: u32 = 11;

fn pod_byte_size(pod: u32) -> Option<usize> {
    Some(match pod {
        POD_BOOL | POD_UINT8 | POD_INT8 => 1,
        POD_UINT16 | POD_INT16 | POD_FLOAT16 => 2,
        POD_UINT32 | POD_INT32 | POD_FLOAT32 => 4,
        POD_UINT64 | POD_INT64 | POD_FLOAT64 => 8,
        _ => return None,
    })
}

#[derive(Clone, Debug)]
struct TimeSampling {
    tpc: f64,
    times: Vec<f64>,
}

impl TimeSampling {
    fn sample_time(&self, index: usize) -> Option<f64> {
        if self.times.is_empty() {
            return None;
        }
        if !(self.tpc > 0.0 && self.tpc < 1.0e300) {
            return self.times.get(index).copied();
        }
        let cycle = self.times.len();
        let q = index / cycle;
        let k = index % cycle;
        Some(self.times[k] + q as f64 * self.tpc)
    }

    fn bracket(&self, n: usize, time: f64) -> Option<(usize, usize, f64)> {
        if n == 0 {
            return None;
        }
        if n == 1 {
            return Some((0, 0, 0.0));
        }
        let last = n - 1;
        let t0 = self.sample_time(0)?;
        let tlast = self.sample_time(last)?;
        if time <= t0 {
            return Some((0, 0, 0.0));
        }
        if time >= tlast {
            return Some((last, last, 0.0));
        }
        let mut lo = 0usize;
        let mut hi = last;
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if self.sample_time(mid)? <= time {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let tf = self.sample_time(lo)?;
        let tc = self.sample_time(hi)?;
        if (time - tf).abs() < 0.0001 {
            Some((lo, lo, 0.0))
        } else if (time - tc).abs() < 0.0001 {
            Some((hi, hi, 0.0))
        } else if tc > tf {
            Some((lo, hi, (time - tf) / (tc - tf)))
        } else {
            Some((lo, lo, 0.0))
        }
    }
}

fn read_u64(data: &[u8], pos: usize) -> Option<u64> {
    Some(u64::from_le_bytes(
        data.get(pos..pos.checked_add(8)?)?.try_into().ok()?,
    ))
}

fn read_u32(data: &[u8], pos: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        data.get(pos..pos.checked_add(4)?)?.try_into().ok()?,
    ))
}

fn read_f64(data: &[u8], pos: usize) -> Option<f64> {
    Some(f64::from_le_bytes(
        data.get(pos..pos.checked_add(8)?)?.try_into().ok()?,
    ))
}

fn group_count(data: &[u8], group: usize) -> Option<u64> {
    if group == 0 {
        return Some(0);
    }
    let n = read_u64(data, group)?;
    let bytes = usize::try_from(n.checked_mul(8)?).ok()?;
    data.get(group.checked_add(8)?..group.checked_add(8)?.checked_add(bytes)?)?;
    Some(n)
}

fn child_handle(data: &[u8], group: usize, index: usize) -> Option<u64> {
    let n = group_count(data, group)? as usize;
    if index >= n {
        return None;
    }
    read_u64(data, group + 8 + index * 8)
}

#[inline]
fn is_data_handle(handle: u64) -> bool {
    handle & (1 << 63) != 0
}

fn group_child(data: &[u8], group: usize, index: usize) -> Option<usize> {
    let handle = child_handle(data, group, index)?;
    if handle == 0 || is_data_handle(handle) {
        return None;
    }
    let pos = usize::try_from(handle).ok()?;
    read_u64(data, pos)?;
    Some(pos)
}

fn data_child(data: &[u8], group: usize, index: usize) -> Option<&[u8]> {
    let handle = child_handle(data, group, index)?;
    if !is_data_handle(handle) {
        return None;
    }
    let pos = usize::try_from(handle & 0x7fff_ffff_ffff_ffff).ok()?;
    if pos == 0 {
        return Some(&[]);
    }
    let len = usize::try_from(read_u64(data, pos)?).ok()?;
    data.get(pos.checked_add(8)?..pos.checked_add(8)?.checked_add(len)?)
}

fn read_hint(buf: &[u8], pos: &mut usize, hint: u32) -> Option<u32> {
    let value = match hint {
        0 => *buf.get(*pos)? as u32,
        1 => u32::from(u16::from_le_bytes(
            buf.get(*pos..pos.checked_add(2)?)?.try_into().ok()?,
        )),
        _ => read_u32(buf, *pos)?,
    };
    *pos += match hint {
        0 => 1,
        1 => 2,
        _ => 4,
    };
    Some(value)
}

fn meta_value<'a>(meta: &'a str, key: &str) -> Option<&'a str> {
    for part in meta.split(';') {
        if let Some((k, v)) = part.split_once('=')
            && k == key
        {
            return Some(v);
        }
    }
    None
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AbcScope {
    Constant,
    Uniform,
    Varying,
    Vertex,
    FaceVarying,
    Unknown,
}

impl AbcScope {
    fn from_meta(meta: &str) -> Self {
        match meta_value(meta, "geoScope") {
            Some("con") => Self::Constant,
            Some("uni") => Self::Uniform,
            Some("vry") => Self::Varying,
            Some("vtx") => Self::Vertex,
            Some("fvr") => Self::FaceVarying,
            _ => Self::Unknown,
        }
    }
}

#[derive(Clone, Debug)]
struct PropertyHeader {
    ptype: u32,
    pod: u32,
    extent: u32,
    samples: usize,
    changes: Option<(usize, usize)>,
    time_sampling: usize,
    name: String,
    meta: String,
}

impl PropertyHeader {
    #[inline]
    fn is_array(&self) -> bool {
        // Ogawa uses ptype=2 for array properties and ptype=3 for scalar-like
        // array properties (every sample has length 1); both store (data, dims) pairs.
        self.ptype == 2 || self.ptype == 3
    }

    #[inline]
    fn is_constant(&self) -> bool {
        self.samples <= 1 || matches!(self.changes, Some((_, 0)))
    }

    #[inline]
    fn stored_index(&self, index: usize) -> Option<usize> {
        match self.changes {
            Some((first, last)) if index < first || last == 0 => Some(0),
            Some((first, last)) => index.min(last).checked_sub(first)?.checked_add(1),
            None => Some(index),
        }
    }
}

#[derive(Clone, Debug)]
struct PropRef {
    group: usize,
    header: PropertyHeader,
}

#[derive(Clone, Debug)]
struct GeomParamRef {
    name: String,
    source_name: Option<String>,
    scope: AbcScope,
    interpretation: String,
    vals: PropRef,
    indices: Option<PropRef>,
}

impl GeomParamRef {
    fn is_constant(&self) -> bool {
        self.vals.header.is_constant()
            && self
                .indices
                .as_ref()
                .is_none_or(|idx| idx.header.is_constant())
    }
}

#[derive(Clone, Debug)]
struct FaceSetRef {
    name: String,
    faces: PropRef,
}

#[derive(Clone, Debug)]
struct AlembicMeshHandle {
    path: String,
    positions: PropRef,
    face_counts: Option<PropRef>,
    face_indices: Option<PropRef>,
    velocities: Option<PropRef>,
    uv: Option<GeomParamRef>,
    normals: Option<GeomParamRef>,
    crease_indices: Option<PropRef>,
    crease_lengths: Option<PropRef>,
    crease_sharpnesses: Option<PropRef>,
    corner_indices: Option<PropRef>,
    corner_sharpnesses: Option<PropRef>,
    arb_params: Vec<GeomParamRef>,
    extra_geom_props: Vec<PropRef>,
    face_sets: Vec<FaceSetRef>,
    topology_varying: bool,
}

/// Summary of a constant-topology Alembic mesh used by callers to decide
/// whether the positions-only fast path preserves all authored attributes.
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
    /// Per-vertex velocities in Z-up object-local units/second (scaled by
    /// `MeshSeqReadOptions::velocity_factor`).
    pub velocities: Option<Vec<[f32; 3]>>,
    /// True when `.faceCounts` or `.faceIndices` vary across samples in the archive.
    pub topology_varying: bool,
}

/// Parsed, reusable index of an Alembic Ogawa archive.
///
/// Holds only metadata, time samplings, and lazily cached group offsets so it
/// can be paired with a memory-mapped file and queried across frames without
/// re-opening or re-walking the archive.
#[derive(Debug)]
pub struct AlembicArchive {
    top: usize,
    times: Vec<TimeSampling>,
    indexed_meta: Vec<String>,
    handles: RwLock<HashMap<String, Arc<AlembicMeshHandle>>>,
}

fn parse_property_headers(buf: &[u8], indexed_meta: &[String]) -> Option<Vec<PropertyHeader>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < buf.len() {
        let info = read_u32(buf, pos)?;
        pos += 4;
        let ptype = info & 3;
        let hint = (info & 0xc) >> 2;
        let mut out_header = PropertyHeader {
            ptype,
            pod: 0,
            extent: 0,
            samples: 0,
            changes: None,
            time_sampling: 0,
            name: String::new(),
            meta: String::new(),
        };
        if ptype != 0 {
            out_header.pod = (info & 0xf0) >> 4;
            out_header.extent = (info & 0xff000) >> 12;
            out_header.samples = read_hint(buf, &mut pos, hint)? as usize;
            if info & 0x200 != 0 {
                let first = read_hint(buf, &mut pos, hint)? as usize;
                let last = read_hint(buf, &mut pos, hint)? as usize;
                if first > last || last >= out_header.samples {
                    return None;
                }
                out_header.changes = Some((first, last));
            }
            if info & 0x800 != 0 {
                out_header.changes = Some((0, 0));
            }
            if info & 0x100 != 0 {
                out_header.time_sampling = read_hint(buf, &mut pos, hint)? as usize;
            }
        }
        let name_len = read_hint(buf, &mut pos, hint)? as usize;
        let name = std::str::from_utf8(buf.get(pos..pos.checked_add(name_len)?)?).ok()?;
        pos += name_len;
        out_header.name = name.to_string();
        let meta_idx = ((info >> 20) & 0xff) as usize;
        if meta_idx == 0xff {
            let meta_len = read_hint(buf, &mut pos, hint)? as usize;
            let meta_bytes = buf.get(pos..pos.checked_add(meta_len)?)?;
            pos += meta_len;
            out_header.meta = String::from_utf8_lossy(meta_bytes).into_owned();
        } else if meta_idx > 0
            && let Some(m) = indexed_meta.get(meta_idx - 1)
        {
            out_header.meta.clone_from(m);
        }
        out.push(out_header);
    }
    Some(out)
}

fn property_group(
    data: &[u8],
    group: usize,
    indexed_meta: &[String],
) -> Option<Vec<PropertyHeader>> {
    let n = group_count(data, group)? as usize;
    if n == 0 {
        return None;
    }
    let last = child_handle(data, group, n - 1)?;
    if !is_data_handle(last) {
        return None;
    }
    let headers = parse_property_headers(data_child(data, group, n - 1)?, indexed_meta)?;
    if headers.len() + 1 != n {
        return None;
    }
    Some(headers)
}

struct ChildObject {
    name: String,
    meta: String,
    group: usize,
}

fn list_child_objects(data: &[u8], group: usize, indexed_meta: &[String]) -> Vec<ChildObject> {
    let Some(n) = group_count(data, group).map(|v| v as usize) else {
        return Vec::new();
    };
    if n == 0 {
        return Vec::new();
    }
    let Some(last) = child_handle(data, group, n - 1) else {
        return Vec::new();
    };
    if !is_data_handle(last) {
        return Vec::new();
    }
    let Some(buf) = data_child(data, group, n - 1) else {
        return Vec::new();
    };
    if buf.len() <= 32 {
        return Vec::new();
    }
    let headers = &buf[..buf.len() - 32];
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut child = 0usize;
    while pos < headers.len() {
        let Some(name_len) = read_u32(headers, pos).map(|v| v as usize) else {
            break;
        };
        pos += 4;
        let Some(name_bytes) = headers.get(pos..pos.saturating_add(name_len)) else {
            break;
        };
        let Ok(child_name) = std::str::from_utf8(name_bytes) else {
            break;
        };
        pos += name_len;
        let Some(&meta_byte) = headers.get(pos) else {
            break;
        };
        pos += 1;
        let meta = if meta_byte == 0xff {
            let Some(meta_len) = read_u32(headers, pos).map(|v| v as usize) else {
                break;
            };
            pos += 4;
            let Some(mb) = headers.get(pos..pos.saturating_add(meta_len)) else {
                break;
            };
            pos += meta_len;
            String::from_utf8_lossy(mb).into_owned()
        } else if meta_byte > 0 {
            indexed_meta
                .get(meta_byte as usize - 1)
                .cloned()
                .unwrap_or_default()
        } else {
            String::new()
        };
        if let Some(cg) = group_child(data, group, child + 1) {
            out.push(ChildObject {
                name: child_name.to_owned(),
                meta,
                group: cg,
            });
        }
        child += 1;
    }
    out
}

fn find_child_group(data: &[u8], group: usize, name: &str) -> Option<usize> {
    let n = group_count(data, group)? as usize;
    if n == 0 {
        return None;
    }
    let last = child_handle(data, group, n - 1)?;
    if !is_data_handle(last) {
        return None;
    }
    let buf = data_child(data, group, n - 1)?;
    if buf.len() <= 32 {
        return None;
    }
    let headers = &buf[..buf.len() - 32];
    let mut pos = 0usize;
    let mut child = 0usize;
    while pos < headers.len() {
        let name_len = read_u32(headers, pos)? as usize;
        pos += 4;
        let child_name = std::str::from_utf8(headers.get(pos..pos.checked_add(name_len)?)?).ok()?;
        pos += name_len;
        let meta = *headers.get(pos)?;
        pos += 1;
        if meta == 0xff {
            let meta_len = read_u32(headers, pos)? as usize;
            pos += 4;
            pos = pos.checked_add(meta_len)?;
            if pos > headers.len() {
                return None;
            }
        }
        if child_name == name {
            return group_child(data, group, child + 1);
        }
        child += 1;
    }
    None
}

fn find_object(data: &[u8], top: usize, path: &str) -> Option<usize> {
    let mut current = top;
    for part in path.split('/').filter(|p| !p.is_empty()) {
        current = find_child_group(data, current, part)?;
    }
    Some(current)
}

fn parse_geom_param(
    data: &[u8],
    parent_group: usize,
    index: usize,
    header: &PropertyHeader,
    indexed_meta: &[String],
) -> Option<GeomParamRef> {
    let group = group_child(data, parent_group, index)?;
    if header.ptype == 0 {
        let sub = property_group(data, group, indexed_meta)?;
        let vals_idx = sub.iter().position(|p| p.name == ".vals")?;
        let vals_header = sub[vals_idx].clone();
        if !vals_header.is_array() {
            return None;
        }
        let vals_group = group_child(data, group, vals_idx)?;
        let indices = sub.iter().position(|p| p.name == ".indices").and_then(|ii| {
            let ih = sub[ii].clone();
            ih.is_array()
                .then(|| group_child(data, group, ii))
                .flatten()
                .map(|ig| PropRef {
                    group: ig,
                    header: ih,
                })
        });
        let meta = if header.meta.is_empty() {
            &vals_header.meta
        } else {
            &header.meta
        };
        let scope = {
            let s = AbcScope::from_meta(meta);
            if s == AbcScope::Unknown {
                AbcScope::from_meta(&vals_header.meta)
            } else {
                s
            }
        };
        let interpretation = meta_value(meta, "interpretation")
            .or_else(|| meta_value(&vals_header.meta, "interpretation"))
            .unwrap_or("")
            .to_owned();
        let source_name = meta_value(meta, "sourceName")
            .or_else(|| meta_value(&vals_header.meta, "sourceName"))
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        Some(GeomParamRef {
            name: header.name.clone(),
            source_name,
            scope,
            interpretation,
            vals: PropRef {
                group: vals_group,
                header: vals_header,
            },
            indices,
        })
    } else if header.is_array() {
        Some(GeomParamRef {
            name: header.name.clone(),
            source_name: meta_value(&header.meta, "sourceName")
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned),
            scope: AbcScope::from_meta(&header.meta),
            interpretation: meta_value(&header.meta, "interpretation")
                .unwrap_or("")
                .to_owned(),
            vals: PropRef {
                group,
                header: header.clone(),
            },
            indices: None,
        })
    } else {
        None
    }
}

/// Return the raw payload slice (excluding the 16-byte Ogawa digest prefix) and
/// element count (in units of `extent * pod_size`) for an array sample.
/// An empty Ogawa data block (`len == 0`) represents a valid 0-element sample.
fn raw_array_sample<'a>(data: &'a [u8], prop: &PropRef, index: usize) -> Option<(&'a [u8], usize)> {
    let header = &prop.header;
    if !header.is_array() || header.extent == 0 {
        return None;
    }
    let elem_bytes = pod_byte_size(header.pod)?;
    let stored = header.stored_index(index)?;
    let sample = data_child(data, prop.group, stored.checked_mul(2)?)?;
    if sample.is_empty() {
        return Some((&[], 0));
    }
    if sample.len() < 16 {
        return None;
    }
    let dims = data_child(data, prop.group, stored.checked_mul(2)?.checked_add(1)?)?;
    let extent = header.extent as usize;
    let stride = elem_bytes.checked_mul(extent)?;
    let count = if dims.len() >= 8 {
        if !dims.len().is_multiple_of(8) {
            return None;
        }
        let mut count = 1u64;
        for chunk in dims.as_chunks::<8>().0 {
            count = count.checked_mul(u64::from_le_bytes(*chunk))?;
        }
        usize::try_from(count).ok()?
    } else {
        (sample.len() - 16) / stride
    };
    let byte_len = count.checked_mul(stride)?;
    let payload = sample.get(16..16usize.checked_add(byte_len)?)?;
    Some((payload, count))
}

/// O(1) equality check between two samples of the same Ogawa array property
/// using the stored sample index and 16-byte Ogawa sample digest.
fn array_samples_equal(data: &[u8], prop: &PropRef, a: usize, b: usize) -> bool {
    let (Some(sa), Some(sb)) = (prop.header.stored_index(a), prop.header.stored_index(b)) else {
        return false;
    };
    if sa == sb {
        return true;
    }
    let (Some(da), Some(db)) = (
        sa.checked_mul(2).and_then(|i| data_child(data, prop.group, i)),
        sb.checked_mul(2).and_then(|i| data_child(data, prop.group, i)),
    ) else {
        return false;
    };
    if da.len() != db.len() {
        return false;
    }
    if da.is_empty() {
        return true;
    }
    if da.len() >= 16 {
        da[..16] == db[..16]
    } else {
        da == db
    }
}

fn decode_f32_scalars(payload: &[u8], pod: u32, total_scalars: usize) -> Option<Vec<f32>> {
    let mut out = Vec::new();
    out.try_reserve_exact(total_scalars).ok()?;
    match pod {
        POD_FLOAT32 => {
            for c in payload.as_chunks::<4>().0.iter().take(total_scalars) {
                out.push(f32::from_le_bytes(*c));
            }
        }
        POD_FLOAT64 => {
            for c in payload.as_chunks::<8>().0.iter().take(total_scalars) {
                out.push(f64::from_le_bytes(*c) as f32);
            }
        }
        POD_FLOAT16 => {
            for c in payload.as_chunks::<2>().0.iter().take(total_scalars) {
                out.push(f16_to_f32(u16::from_le_bytes(*c)));
            }
        }
        POD_UINT8 => {
            for &b in payload.iter().take(total_scalars) {
                out.push(f32::from(b) * (1.0 / 255.0));
            }
        }
        _ => return None,
    }
    (out.len() == total_scalars).then_some(out)
}

fn decode_i32_scalars(payload: &[u8], pod: u32, total_scalars: usize) -> Option<Vec<i32>> {
    let mut out = Vec::new();
    out.try_reserve_exact(total_scalars).ok()?;
    match pod {
        POD_INT32 => {
            for c in payload.as_chunks::<4>().0.iter().take(total_scalars) {
                out.push(i32::from_le_bytes(*c));
            }
        }
        POD_UINT32 => {
            for c in payload.as_chunks::<4>().0.iter().take(total_scalars) {
                out.push(i32::try_from(u32::from_le_bytes(*c)).ok()?);
            }
        }
        POD_INT16 => {
            for c in payload.as_chunks::<2>().0.iter().take(total_scalars) {
                out.push(i32::from(i16::from_le_bytes(*c)));
            }
        }
        POD_UINT16 => {
            for c in payload.as_chunks::<2>().0.iter().take(total_scalars) {
                out.push(i32::from(u16::from_le_bytes(*c)));
            }
        }
        POD_INT8 => {
            for &b in payload.iter().take(total_scalars) {
                out.push(i32::from(b as i8));
            }
        }
        POD_UINT8 => {
            for &b in payload.iter().take(total_scalars) {
                out.push(i32::from(b));
            }
        }
        _ => return None,
    }
    (out.len() == total_scalars).then_some(out)
}

fn decode_u32_indices(data: &[u8], prop: &PropRef, index: usize) -> Option<Vec<u32>> {
    if prop.header.extent != 1 {
        return None;
    }
    let (payload, count) = raw_array_sample(data, prop, index)?;
    let mut out = Vec::new();
    out.try_reserve_exact(count).ok()?;
    match prop.header.pod {
        POD_UINT32 => {
            for c in payload.as_chunks::<4>().0.iter().take(count) {
                out.push(u32::from_le_bytes(*c));
            }
        }
        POD_INT32 => {
            for c in payload.as_chunks::<4>().0.iter().take(count) {
                out.push(u32::try_from(i32::from_le_bytes(*c)).ok()?);
            }
        }
        _ => return None,
    }
    (out.len() == count).then_some(out)
}

fn decode_vec3_sample(data: &[u8], prop: &PropRef, index: usize) -> Option<Vec<[f32; 3]>> {
    if prop.header.extent != 3 {
        return None;
    }
    let (payload, count) = raw_array_sample(data, prop, index)?;
    if prop.header.pod == POD_FLOAT32 {
        let mut out = Vec::new();
        out.try_reserve_exact(count).ok()?;
        for c in payload.as_chunks::<12>().0.iter().take(count) {
            out.push([
                f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                f32::from_le_bytes([c[8], c[9], c[10], c[11]]),
            ]);
        }
        return Some(out);
    }
    let flat = decode_f32_scalars(payload, prop.header.pod, count.checked_mul(3)?)?;
    Some(flat.as_chunks::<3>().0.to_vec())
}

fn decode_i32_sample(data: &[u8], prop: &PropRef, index: usize) -> Option<Vec<i32>> {
    if prop.header.extent != 1 {
        return None;
    }
    let (payload, count) = raw_array_sample(data, prop, index)?;
    decode_i32_scalars(payload, prop.header.pod, count)
}

fn decode_f32_sample(data: &[u8], prop: &PropRef, index: usize) -> Option<Vec<f32>> {
    if prop.header.extent != 1 {
        return None;
    }
    let (payload, count) = raw_array_sample(data, prop, index)?;
    decode_f32_scalars(payload, prop.header.pod, count)
}

fn expand_indexed<T: Copy>(vals: &[T], indices: &[u32]) -> Option<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(indices.len()).ok()?;
    for &idx in indices {
        out.push(*vals.get(idx as usize)?);
    }
    Some(out)
}

fn resolve_scope_domain(
    scope: AbcScope,
    len: usize,
    nverts: usize,
    face_count: usize,
    corner_count: usize,
) -> Option<(MeshDomain, usize, bool)> {
    match scope {
        AbcScope::Constant => Some((MeshDomain::Point, nverts, true)),
        AbcScope::Uniform => (len == face_count).then_some((MeshDomain::Face, face_count, false)),
        AbcScope::Vertex | AbcScope::Varying => {
            (len == nverts).then_some((MeshDomain::Point, nverts, false))
        }
        AbcScope::FaceVarying => {
            (len == corner_count).then_some((MeshDomain::Corner, corner_count, false))
        }
        AbcScope::Unknown => {
            if len == nverts {
                Some((MeshDomain::Point, nverts, false))
            } else if len == corner_count {
                Some((MeshDomain::Corner, corner_count, false))
            } else if len == face_count {
                Some((MeshDomain::Face, face_count, false))
            } else if len == 1 {
                Some((MeshDomain::Point, nverts, true))
            } else {
                None
            }
        }
    }
}

fn is_mesh_schema(meta: &str) -> bool {
    matches!(
        meta_value(meta, "schema"),
        Some("AbcGeom_PolyMesh_v1" | "AbcGeom_SubD_v1")
    )
}

fn normalize_abc_path(path: &str) -> String {
    let trimmed = path.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        String::new()
    } else if trimmed.starts_with('/') {
        trimmed.to_owned()
    } else {
        format!("/{trimmed}")
    }
}

impl AlembicArchive {
    /// Parse an Alembic Ogawa archive header, time samplings, and indexed metadata.
    pub fn parse(data: &[u8]) -> std::result::Result<Self, String> {
        if data.len() < 16 || &data[0..5] != b"Ogawa" {
            return Err("not an Alembic Ogawa archive (HDF5 is not supported)".to_owned());
        }
        let root = read_u64(data, 8)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or("truncated Ogawa root offset")?;
        let count = group_count(data, root).ok_or("invalid Ogawa root group")?;
        if count < 6 {
            return Err("incomplete Ogawa root group".to_owned());
        }
        let top = group_child(data, root, 2).ok_or("missing Ogawa top object")?;
        let time_data = data_child(data, root, 4).ok_or("missing Ogawa time samplings")?;
        let mut times = Vec::new();
        let mut pos = 0usize;
        while pos < time_data.len() {
            let _max = read_u32(time_data, pos).ok_or("truncated Ogawa time sampling")?;
            pos += 4;
            let tpc = read_f64(time_data, pos).ok_or("truncated Ogawa time sampling tpc")?;
            pos += 8;
            let num = read_u32(time_data, pos).ok_or("truncated Ogawa time sampling count")?
                as usize;
            pos += 4;
            let bytes = num.checked_mul(8).ok_or("Ogawa time sampling overflow")?;
            time_data
                .get(pos..pos.checked_add(bytes).ok_or("Ogawa time sampling overflow")?)
                .ok_or("truncated Ogawa time sampling values")?;
            let mut samples = Vec::with_capacity(num);
            for i in 0..num {
                samples.push(
                    read_f64(time_data, pos + i * 8)
                        .ok_or("truncated Ogawa time sampling value")?,
                );
            }
            pos += bytes;
            times.push(TimeSampling {
                tpc,
                times: samples,
            });
        }
        if times.is_empty() {
            return Err("Ogawa archive has no time samplings".to_owned());
        }
        let mut indexed_meta = Vec::new();
        if let Some(meta_data) = data_child(data, root, 5) {
            let mut mpos = 0usize;
            while mpos < meta_data.len() {
                let len = meta_data[mpos] as usize;
                mpos += 1;
                let Some(slice) = meta_data.get(mpos..mpos.saturating_add(len)) else {
                    break;
                };
                indexed_meta.push(String::from_utf8_lossy(slice).into_owned());
                mpos += len;
            }
        }
        Ok(Self {
            top,
            times,
            indexed_meta,
            handles: RwLock::new(HashMap::new()),
        })
    }

    fn collect_meshes(&self, data: &[u8], group: usize, prefix: &str, out: &mut Vec<(String, usize)>) {
        for child in list_child_objects(data, group, &self.indexed_meta) {
            let path = format!("{prefix}/{}", child.name);
            if is_mesh_schema(&child.meta) {
                out.push((path.clone(), child.group));
            }
            self.collect_meshes(data, child.group, &path, out);
        }
    }

    /// List all `PolyMesh` / `SubD` object paths in the archive.
    pub fn mesh_paths(&self, data: &[u8]) -> Vec<String> {
        let mut found = Vec::new();
        self.collect_meshes(data, self.top, "", &mut found);
        found.into_iter().map(|(p, _)| p).collect()
    }

    fn build_handle(&self, data: &[u8], path: String, object: usize) -> Option<AlembicMeshHandle> {
        let props_group = group_child(data, object, 0)?;
        let props = property_group(data, props_group, &self.indexed_meta)?;
        let geom_index = props.iter().position(|p| p.name == ".geom")?;
        let geom_group = group_child(data, props_group, geom_index)?;
        let geom_props = property_group(data, geom_group, &self.indexed_meta)?;

        let mut positions = None;
        let mut face_counts = None;
        let mut face_indices = None;
        let mut velocities = None;
        let mut uv = None;
        let mut normals = None;
        let mut crease_indices = None;
        let mut crease_lengths = None;
        let mut crease_sharpnesses = None;
        let mut corner_indices = None;
        let mut corner_sharpnesses = None;
        let mut arb_params = Vec::new();
        let mut extra_geom_props = Vec::new();

        for (i, h) in geom_props.iter().enumerate() {
            let make_prop = || {
                h.is_array()
                    .then(|| group_child(data, geom_group, i))
                    .flatten()
                    .map(|g| PropRef {
                        group: g,
                        header: h.clone(),
                    })
            };
            match h.name.as_str() {
                "P" => positions = make_prop(),
                ".faceCounts" => face_counts = make_prop(),
                ".faceIndices" => face_indices = make_prop(),
                ".velocities" => velocities = make_prop(),
                "uv" => uv = parse_geom_param(data, geom_group, i, h, &self.indexed_meta),
                "N" => normals = parse_geom_param(data, geom_group, i, h, &self.indexed_meta),
                ".creaseIndices" => crease_indices = make_prop(),
                ".creaseLengths" => crease_lengths = make_prop(),
                ".creaseSharpnesses" => crease_sharpnesses = make_prop(),
                ".cornerIndices" => corner_indices = make_prop(),
                ".cornerSharpnesses" => corner_sharpnesses = make_prop(),
                ".arbGeomParams" if h.ptype == 0 => {
                    if let Some(arb_group) = group_child(data, geom_group, i)
                        && let Some(arb_headers) =
                            property_group(data, arb_group, &self.indexed_meta)
                    {
                        for (ai, ah) in arb_headers.iter().enumerate() {
                            if let Some(gp) =
                                parse_geom_param(data, arb_group, ai, ah, &self.indexed_meta)
                            {
                                arb_params.push(gp);
                            }
                        }
                    }
                }
                _ => {
                    if let Some(pr) = make_prop() {
                        extra_geom_props.push(pr);
                    }
                }
            }
        }

        let positions = positions?;
        let mut face_sets = Vec::new();
        for child in list_child_objects(data, object, &self.indexed_meta) {
            let is_fs = meta_value(&child.meta, "schema") == Some("AbcGeom_FaceSet_v1");
            let Some(cp_group) = group_child(data, child.group, 0) else {
                continue;
            };
            let Some(cp_headers) = property_group(data, cp_group, &self.indexed_meta) else {
                continue;
            };
            let Some(fs_idx) = cp_headers.iter().position(|p| p.name == ".faceset") else {
                if is_fs {
                    continue;
                }
                continue;
            };
            let Some(fs_group) = group_child(data, cp_group, fs_idx) else {
                continue;
            };
            let Some(fs_headers) = property_group(data, fs_group, &self.indexed_meta) else {
                continue;
            };
            if let Some(fi) = fs_headers.iter().position(|p| p.name == ".faces")
                && fs_headers[fi].is_array()
                && let Some(fg) = group_child(data, fs_group, fi)
            {
                face_sets.push(FaceSetRef {
                    name: child.name,
                    faces: PropRef {
                        group: fg,
                        header: fs_headers[fi].clone(),
                    },
                });
            }
        }

        let topology_varying = face_counts
            .as_ref()
            .is_some_and(|p| !p.header.is_constant())
            || face_indices
                .as_ref()
                .is_some_and(|p| !p.header.is_constant());

        Some(AlembicMeshHandle {
            path,
            positions,
            face_counts,
            face_indices,
            velocities,
            uv,
            normals,
            crease_indices,
            crease_lengths,
            crease_sharpnesses,
            corner_indices,
            corner_sharpnesses,
            arb_params,
            extra_geom_props,
            face_sets,
            topology_varying,
        })
    }

    fn resolve_handle(&self, data: &[u8], object_path: &str) -> Option<Arc<AlembicMeshHandle>> {
        let wanted = normalize_abc_path(object_path);
        if let Ok(guard) = self.handles.read()
            && let Some(h) = guard.get(&wanted)
        {
            return Some(Arc::clone(h));
        }

        // 1. Exact path match.
        let mut resolved = if !wanted.is_empty() {
            find_object(data, self.top, &wanted)
                .and_then(|obj| self.build_handle(data, wanted.clone(), obj))
        } else {
            None
        };

        // 2. Fallback: scan mesh objects for single-mesh, suffix, parent Xform, or unique leaf.
        if resolved.is_none() {
            let mut meshes = Vec::new();
            self.collect_meshes(data, self.top, "", &mut meshes);
            let picked = if wanted.is_empty() {
                (meshes.len() == 1).then(|| meshes[0].clone())
            } else {
                meshes
                    .iter()
                    .find(|(p, _)| p.ends_with(&wanted))
                    .cloned()
                    .or_else(|| {
                        let prefix = format!("{wanted}/");
                        let children: Vec<_> = meshes
                            .iter()
                            .filter(|(p, _)| p.starts_with(&prefix) || p.contains(&prefix))
                            .collect();
                        (children.len() == 1).then(|| children[0].clone())
                    })
                    .or_else(|| {
                        let leaf = wanted.rsplit('/').next().unwrap_or("");
                        if leaf.is_empty() {
                            return None;
                        }
                        let by_leaf: Vec<_> = meshes
                            .iter()
                            .filter(|(p, _)| p.rsplit('/').next() == Some(leaf))
                            .collect();
                        (by_leaf.len() == 1).then(|| by_leaf[0].clone())
                    })
            };
            if let Some((path, obj)) = picked {
                resolved = self.build_handle(data, path, obj);
            }
        }

        let handle = Arc::new(resolved?);
        if let Ok(mut guard) = self.handles.write() {
            guard.insert(wanted, Arc::clone(&handle));
        }
        Some(handle)
    }

    fn bracket_prop(&self, prop: &PropRef, time: f64) -> Option<(usize, usize, f64)> {
        let sampling = self.times.get(prop.header.time_sampling)?;
        sampling.bracket(prop.header.samples, time)
    }

    fn sample_vec3_prop(
        &self,
        data: &[u8],
        prop: &PropRef,
        time: f64,
        interpolate: bool,
    ) -> Option<Vec<[f32; 3]>> {
        let (floor, ceil, weight) = self.bracket_prop(prop, time)?;
        let mut first = decode_vec3_sample(data, prop, floor)?;
        if interpolate
            && ceil != floor
            && let Some(second) = decode_vec3_sample(data, prop, ceil)
            && second.len() == first.len()
        {
            let w = weight as f32;
            for (a, b) in first.iter_mut().zip(second.iter()) {
                a[0] += (b[0] - a[0]) * w;
                a[1] += (b[1] - a[1]) * w;
                a[2] += (b[2] - a[2]) * w;
            }
        }
        Some(first)
    }

    fn sample_f32_flat_prop(
        &self,
        data: &[u8],
        prop: &PropRef,
        time: f64,
        interpolate: bool,
    ) -> Option<(Vec<f32>, usize)> {
        let (floor, ceil, weight) = self.bracket_prop(prop, time)?;
        let extent = prop.header.extent as usize;
        let (payload, count) = raw_array_sample(data, prop, floor)?;
        let mut first = decode_f32_scalars(payload, prop.header.pod, count.checked_mul(extent)?)?;
        if interpolate
            && ceil != floor
            && let Some((p2, c2)) = raw_array_sample(data, prop, ceil)
            && c2 == count
            && let Some(second) = decode_f32_scalars(p2, prop.header.pod, c2 * extent)
        {
            let w = weight as f32;
            for (a, b) in first.iter_mut().zip(second.iter()) {
                *a += (*b - *a) * w;
            }
        }
        Some((first, count))
    }

    fn sample_geom_param_indices(
        &self,
        data: &[u8],
        gp: &GeomParamRef,
        time: f64,
    ) -> Option<Vec<u32>> {
        let idx_prop = gp.indices.as_ref()?;
        let (floor, _, _) = self.bracket_prop(idx_prop, time)?;
        decode_u32_indices(data, idx_prop, floor)
    }

    fn topology_static_at(&self, data: &[u8], h: &AlembicMeshHandle, time: f64) -> bool {
        if !h.topology_varying {
            return true;
        }
        for prop in [h.face_counts.as_ref(), h.face_indices.as_ref()]
            .into_iter()
            .flatten()
        {
            let Some((floor, ceil, _)) = self.bracket_prop(prop, time) else {
                return false;
            };
            if floor != ceil && !array_samples_equal(data, prop, floor, ceil) {
                return false;
            }
        }
        true
    }

    /// Return constant-topology metadata if `object_path` has constant `.faceCounts`
    /// and `.faceIndices` across the entire archive.
    pub fn fixed_topology_info(
        &self,
        data: &[u8],
        object_path: &str,
    ) -> Option<AlembicFixedTopoInfo> {
        let h = self.resolve_handle(data, object_path)?;
        if h.topology_varying {
            return None;
        }
        let (_, face_count) = match &h.face_counts {
            Some(fc) => raw_array_sample(data, fc, 0)?,
            None => (&[][..], 0),
        };
        let (_, corner_count) = match &h.face_indices {
            Some(fi) => raw_array_sample(data, fi, 0)?,
            None => (&[][..], 0),
        };
        let has_extra_layers = h.uv.is_some()
            || h.normals.is_some()
            || !h.arb_params.is_empty()
            || !h.face_sets.is_empty()
            || h.crease_indices.is_some()
            || h.corner_indices.is_some();
        let has_varying_extra_layers = h.uv.as_ref().is_some_and(|p| !p.is_constant())
            || h.normals.as_ref().is_some_and(|p| !p.is_constant())
            || h.arb_params.iter().any(|p| !p.is_constant())
            || h.face_sets.iter().any(|fs| !fs.faces.header.is_constant())
            || h.crease_sharpnesses
                .as_ref()
                .is_some_and(|p| !p.header.is_constant())
            || h.corner_sharpnesses
                .as_ref()
                .is_some_and(|p| !p.header.is_constant());
        Some(AlembicFixedTopoInfo {
            face_count,
            corner_count,
            has_extra_layers,
            has_varying_extra_layers,
            has_velocities: h.velocities.is_some(),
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
        if !time.is_finite() {
            return None;
        }
        let h = self.resolve_handle(data, object_path)?;
        let allow_interp = interpolate && self.topology_static_at(data, &h, time);
        let mut points = self.sample_vec3_prop(data, &h.positions, time, allow_interp)?;
        for p in &mut points {
            *p = [p[0], -p[2], p[1]];
        }
        Some(points)
    }

    /// Read a complete `PolyMesh` or `SubD` frame at `time` (in seconds),
    /// supporting varying topology, empty frames, UVs, colors, normals,
    /// creases, `FaceSet` material indices, arbitrary geom params, and velocities.
    pub fn read_mesh(
        &self,
        data: &[u8],
        object_path: &str,
        time: f64,
        opts: &MeshSeqReadOptions<'_>,
    ) -> std::result::Result<AlembicMeshFrame, String> {
        if !time.is_finite() {
            return Err("non-finite Alembic sample time".to_owned());
        }
        let h = self.resolve_handle(data, object_path).ok_or_else(|| {
            let available = self.mesh_paths(data);
            if available.is_empty() {
                format!("object_path '{object_path}' not found (archive has no PolyMesh/SubD)")
            } else {
                format!(
                    "object_path '{object_path}' not found in Alembic archive (available meshes: {})",
                    available.join(", ")
                )
            }
        })?;

        let fc_prop = h
            .face_counts
            .as_ref()
            .ok_or_else(|| format!("Alembic mesh '{}' missing .faceCounts", h.path))?;
        let fi_prop = h
            .face_indices
            .as_ref()
            .ok_or_else(|| format!("Alembic mesh '{}' missing .faceIndices", h.path))?;

        // Topology is always step-sampled (never interpolated).
        let (fc_floor, _, _) = self
            .bracket_prop(fc_prop, time)
            .ok_or_else(|| format!("Alembic mesh '{}' has empty .faceCounts", h.path))?;
        let (fi_floor, _, _) = self
            .bracket_prop(fi_prop, time)
            .ok_or_else(|| format!("Alembic mesh '{}' has empty .faceIndices", h.path))?;
        let counts = decode_i32_sample(data, fc_prop, fc_floor)
            .ok_or_else(|| format!("Alembic mesh '{}' failed to decode .faceCounts", h.path))?;
        let mut corner_verts = decode_i32_sample(data, fi_prop, fi_floor)
            .ok_or_else(|| format!("Alembic mesh '{}' failed to decode .faceIndices", h.path))?;

        let allow_interp = opts.interpolate && self.topology_static_at(data, &h, time);
        let mut positions = self
            .sample_vec3_prop(data, &h.positions, time, allow_interp)
            .ok_or_else(|| format!("Alembic mesh '{}' failed to decode P", h.path))?;

        let s = if opts.scale.is_finite() && opts.scale > 0.0 {
            opts.scale
        } else {
            1.0
        };
        for p in &mut positions {
            if !p.iter().all(|c| c.is_finite()) {
                return Err(format!("Alembic mesh '{}' has non-finite point", h.path));
            }
            // Alembic is Y-up; Blender is Z-up.
            *p = [p[0] * s, -p[2] * s, p[1] * s];
        }

        let nverts = positions.len();
        let mut face_offsets = Vec::with_capacity(counts.len() + 1);
        face_offsets.push(0i32);
        let mut running = 0i32;
        for &c in &counts {
            if c < 3 {
                return Err(format!(
                    "Alembic mesh '{}' has face with fewer than 3 vertices ({c})",
                    h.path
                ));
            }
            running = running
                .checked_add(c)
                .ok_or_else(|| "Alembic mesh face corner count overflow".to_owned())?;
            face_offsets.push(running);
        }
        if running as usize != corner_verts.len() {
            return Err(format!(
                "Alembic mesh '{}' .faceCounts sum ({running}) != .faceIndices length ({})",
                h.path,
                corner_verts.len()
            ));
        }
        for &vi in &corner_verts {
            if vi < 0 || vi as usize >= nverts {
                return Err(format!(
                    "Alembic mesh '{}' vertex index {vi} out of range (verts={nverts})",
                    h.path
                ));
            }
        }

        // Alembic stores polygons in CW winding; Blender uses CCW.
        reverse_per_face(&mut corner_verts, &face_offsets);

        let face_count = counts.len();
        let corner_count = corner_verts.len();
        let (edges, corner_edges, edge_map) = build_edges_from_faces(&face_offsets, &corner_verts);

        // FaceSets -> material_indices.
        let mut material_indices = vec![0i32; face_count];
        for (k, fs) in h.face_sets.iter().enumerate() {
            let Some(slot) = resolve_material_slot(&fs.name, None, k, opts.material_names) else {
                continue;
            };
            let Some((fs_floor, _, _)) = self.bracket_prop(&fs.faces, time) else {
                continue;
            };
            let Some(faces) = decode_i32_sample(data, &fs.faces, fs_floor) else {
                continue;
            };
            for fi in faces {
                if let Ok(u) = usize::try_from(fi)
                    && u < face_count
                {
                    material_indices[u] = slot;
                }
            }
        }

        // Normals (`.geom/N`).
        let mut custom_normals = None;
        let mut sharp_face = Vec::new();
        if let Some(n_gp) = &h.normals
            && let Some(raw_n) = self.sample_vec3_prop(data, &n_gp.vals, time, allow_interp)
        {
            let expanded = if n_gp.indices.is_some() {
                self.sample_geom_param_indices(data, n_gp, time)
                    .and_then(|idx| expand_indexed(&raw_n, &idx))
            } else {
                Some(raw_n)
            };
            if let Some(mut vals) = expanded
                && vals.iter().flatten().all(|c| c.is_finite())
            {
                let domain = match n_gp.scope {
                    AbcScope::FaceVarying if vals.len() == corner_count => Some(MeshDomain::Corner),
                    AbcScope::Vertex | AbcScope::Varying if vals.len() == nverts => {
                        Some(MeshDomain::Point)
                    }
                    AbcScope::Uniform if vals.len() == face_count => Some(MeshDomain::Face),
                    AbcScope::Unknown => {
                        if vals.len() == corner_count {
                            Some(MeshDomain::Corner)
                        } else if vals.len() == nverts {
                            Some(MeshDomain::Point)
                        } else if vals.len() == face_count {
                            Some(MeshDomain::Face)
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some(domain) = domain
                    && !vals.is_empty()
                {
                    for n in &mut vals {
                        *n = [n[0], -n[2], n[1]];
                    }
                    if domain == MeshDomain::Corner {
                        reverse_per_face(&mut vals, &face_offsets);
                    } else if domain == MeshDomain::Face {
                        sharp_face = vec![true; face_count];
                    }
                    custom_normals = Some(CustomNormals::Float(domain, vals));
                }
            }
        }

        let mut uv_maps: Vec<Float2Attribute> = Vec::new();
        let mut float2_attributes: Vec<Float2Attribute> = Vec::new();
        let mut colors: Vec<ColorAttribute> = Vec::new();
        let mut generic_attributes: Vec<GenericAttribute> = Vec::new();

        // Primary UV map (`.geom/uv`).
        if opts.read_uv
            && let Some(uv_gp) = &h.uv
            && uv_gp.vals.header.extent == 2
            && let Some((flat, _)) =
                self.sample_f32_flat_prop(data, &uv_gp.vals, time, allow_interp)
        {
            let pairs: Vec<[f32; 2]> = flat.as_chunks::<2>().0.to_vec();
            let expanded = if uv_gp.indices.is_some() {
                self.sample_geom_param_indices(data, uv_gp, time)
                    .and_then(|idx| expand_indexed(&pairs, &idx))
            } else {
                Some(pairs)
            };
            if let Some(mut vals) = expanded
                && vals.iter().flatten().all(|c| c.is_finite())
            {
                let corner_uvs = if vals.len() == corner_count
                    && matches!(uv_gp.scope, AbcScope::FaceVarying | AbcScope::Unknown)
                {
                    reverse_per_face(&mut vals, &face_offsets);
                    Some(vals)
                } else if vals.len() == nverts
                    && matches!(
                        uv_gp.scope,
                        AbcScope::Vertex | AbcScope::Varying | AbcScope::Unknown
                    )
                {
                    Some(corner_verts.iter().map(|&vi| vals[vi as usize]).collect())
                } else {
                    None
                };
                if let Some(cuv) = corner_uvs {
                    let name = uv_gp
                        .source_name
                        .clone()
                        .unwrap_or_else(|| "UVMap".to_owned());
                    let layer = Float2Attribute {
                        name,
                        domain: MeshDomain::Corner,
                        values: Arc::from(cuv),
                    };
                    uv_maps.push(layer.clone());
                    float2_attributes.push(layer);
                }
            }
        }

        // Arbitrary geometry parameters (`.geom/.arbGeomParams`).
        for gp in &h.arb_params {
            let ext = gp.vals.header.extent as usize;
            let pod = gp.vals.header.pod;
            let is_color = (ext == 3 && gp.interpretation == "rgb")
                || (ext == 4 && (gp.interpretation == "rgba" || gp.interpretation.is_empty()));
            let is_uv_like = ext == 2 && matches!(pod, POD_FLOAT16 | POD_FLOAT32 | POD_FLOAT64);
            let is_cd = ext == 3 && gp.name == "Cd";

            if is_color {
                if !opts.read_color {
                    continue;
                }
            } else if is_uv_like {
                if !opts.read_uv && !opts.read_attributes {
                    continue;
                }
            } else if !opts.read_attributes && !(is_cd && opts.read_color) {
                continue;
            }

            let out_name = gp.source_name.as_deref().unwrap_or(&gp.name);
            let idx_opt = if gp.indices.is_some() {
                let Some(idx) = self.sample_geom_param_indices(data, gp, time) else {
                    continue;
                };
                Some(idx)
            } else {
                None
            };

            if is_color {
                let Some((flat, _)) =
                    self.sample_f32_flat_prop(data, &gp.vals, time, allow_interp)
                else {
                    continue;
                };
                let mut rgba: Vec<[f32; 4]> = if ext == 3 {
                    flat.as_chunks::<3>()
                        .0
                        .iter()
                        .map(|&[r, g, b]| [r, g, b, 1.0])
                        .collect()
                } else {
                    flat.as_chunks::<4>().0.to_vec()
                };
                if let Some(idx) = &idx_opt {
                    let Some(exp) = expand_indexed(&rgba, idx) else {
                        continue;
                    };
                    rgba = exp;
                }
                let Some((domain, expected, broadcast)) =
                    resolve_scope_domain(gp.scope, rgba.len(), nverts, face_count, corner_count)
                else {
                    continue;
                };
                if broadcast {
                    let Some(&first) = rgba.first() else {
                        continue;
                    };
                    rgba = vec![first; expected];
                }
                if domain == MeshDomain::Corner {
                    reverse_per_face(&mut rgba, &face_offsets);
                }
                colors.push(ColorAttribute {
                    name: out_name.to_owned(),
                    domain,
                    values: rgba,
                });
            } else if is_uv_like {
                let Some((flat, _)) =
                    self.sample_f32_flat_prop(data, &gp.vals, time, allow_interp)
                else {
                    continue;
                };
                let mut v2: Vec<[f32; 2]> = flat.as_chunks::<2>().0.to_vec();
                if let Some(idx) = &idx_opt {
                    let Some(exp) = expand_indexed(&v2, idx) else {
                        continue;
                    };
                    v2 = exp;
                }
                let Some((domain, expected, broadcast)) =
                    resolve_scope_domain(gp.scope, v2.len(), nverts, face_count, corner_count)
                else {
                    continue;
                };
                if broadcast {
                    let Some(&first) = v2.first() else {
                        continue;
                    };
                    v2 = vec![first; expected];
                }
                if domain == MeshDomain::Corner {
                    reverse_per_face(&mut v2, &face_offsets);
                }
                let layer = Float2Attribute {
                    name: out_name.to_owned(),
                    domain,
                    values: Arc::from(v2),
                };
                if domain == MeshDomain::Corner && opts.read_uv {
                    uv_maps.push(layer.clone());
                }
                if opts.read_uv || opts.read_attributes {
                    float2_attributes.push(layer);
                }
            } else if ext == 3 && matches!(pod, POD_FLOAT16 | POD_FLOAT32 | POD_FLOAT64) {
                let Some(mut v3) = self.sample_vec3_prop(data, &gp.vals, time, allow_interp) else {
                    continue;
                };
                if let Some(idx) = &idx_opt {
                    let Some(exp) = expand_indexed(&v3, idx) else {
                        continue;
                    };
                    v3 = exp;
                }
                let Some((domain, expected, broadcast)) =
                    resolve_scope_domain(gp.scope, v3.len(), nverts, face_count, corner_count)
                else {
                    continue;
                };
                if broadcast {
                    let Some(&first) = v3.first() else {
                        continue;
                    };
                    v3 = vec![first; expected];
                }
                if domain == MeshDomain::Corner {
                    reverse_per_face(&mut v3, &face_offsets);
                }
                if is_cd && opts.read_color {
                    colors.push(ColorAttribute {
                        name: out_name.to_owned(),
                        domain,
                        values: v3.iter().map(|&[r, g, b]| [r, g, b, 1.0]).collect(),
                    });
                }
                if opts.read_attributes {
                    if !is_cd
                        && matches!(
                            gp.interpretation.as_str(),
                            "point" | "vector" | "normal"
                        )
                    {
                        for v in &mut v3 {
                            *v = [v[0], -v[2], v[1]];
                        }
                    }
                    generic_attributes.push(GenericAttribute {
                        name: out_name.to_owned(),
                        domain,
                        values: AttributeValues::Vector(v3),
                        single: false,
                    });
                }
            } else if ext == 1 && matches!(pod, POD_FLOAT16 | POD_FLOAT32 | POD_FLOAT64) {
                let Some((mut vf, _)) =
                    self.sample_f32_flat_prop(data, &gp.vals, time, allow_interp)
                else {
                    continue;
                };
                if let Some(idx) = &idx_opt {
                    let Some(exp) = expand_indexed(&vf, idx) else {
                        continue;
                    };
                    vf = exp;
                }
                let Some((domain, expected, broadcast)) =
                    resolve_scope_domain(gp.scope, vf.len(), nverts, face_count, corner_count)
                else {
                    continue;
                };
                if broadcast {
                    let Some(&first) = vf.first() else {
                        continue;
                    };
                    vf = vec![first; expected];
                }
                if domain == MeshDomain::Corner {
                    reverse_per_face(&mut vf, &face_offsets);
                }
                generic_attributes.push(GenericAttribute {
                    name: out_name.to_owned(),
                    domain,
                    values: AttributeValues::Float(vf),
                    single: false,
                });
            } else if ext == 1 && pod == POD_BOOL {
                let Some((floor, _, _)) = self.bracket_prop(&gp.vals, time) else {
                    continue;
                };
                let Some((payload, count)) = raw_array_sample(data, &gp.vals, floor) else {
                    continue;
                };
                let mut vb: Vec<bool> = payload.iter().take(count).map(|&b| b != 0).collect();
                if let Some(idx) = &idx_opt {
                    let Some(exp) = expand_indexed(&vb, idx) else {
                        continue;
                    };
                    vb = exp;
                }
                let Some((domain, expected, broadcast)) =
                    resolve_scope_domain(gp.scope, vb.len(), nverts, face_count, corner_count)
                else {
                    continue;
                };
                if broadcast {
                    let Some(&first) = vb.first() else {
                        continue;
                    };
                    vb = vec![first; expected];
                }
                if domain == MeshDomain::Corner {
                    reverse_per_face(&mut vb, &face_offsets);
                }
                generic_attributes.push(GenericAttribute {
                    name: out_name.to_owned(),
                    domain,
                    values: AttributeValues::Bool(vb),
                    single: false,
                });
            } else if ext == 1
                && matches!(
                    pod,
                    POD_INT8 | POD_UINT8 | POD_INT16 | POD_UINT16 | POD_INT32 | POD_UINT32
                )
            {
                let Some((floor, _, _)) = self.bracket_prop(&gp.vals, time) else {
                    continue;
                };
                let Some(mut vi) = decode_i32_sample(data, &gp.vals, floor) else {
                    continue;
                };
                if let Some(idx) = &idx_opt {
                    let Some(exp) = expand_indexed(&vi, idx) else {
                        continue;
                    };
                    vi = exp;
                }
                let Some((domain, expected, broadcast)) =
                    resolve_scope_domain(gp.scope, vi.len(), nverts, face_count, corner_count)
                else {
                    continue;
                };
                if broadcast {
                    let Some(&first) = vi.first() else {
                        continue;
                    };
                    vi = vec![first; expected];
                }
                if domain == MeshDomain::Corner {
                    reverse_per_face(&mut vi, &face_offsets);
                }
                generic_attributes.push(GenericAttribute {
                    name: out_name.to_owned(),
                    domain,
                    values: AttributeValues::Int(vi),
                    single: false,
                });
            }
        }

        // SubD edge and corner creases.
        let sample_i32_opt = |p: &Option<PropRef>| {
            let prop = p.as_ref()?;
            let (floor, _, _) = self.bracket_prop(prop, time)?;
            decode_i32_sample(data, prop, floor)
        };
        let sample_f32_opt = |p: &Option<PropRef>| {
            let prop = p.as_ref()?;
            let (floor, _, _) = self.bracket_prop(prop, time)?;
            decode_f32_sample(data, prop, floor)
        };
        let ci = sample_i32_opt(&h.crease_indices);
        let cl = sample_i32_opt(&h.crease_lengths);
        let cs = sample_f32_opt(&h.crease_sharpnesses);
        let cni = sample_i32_opt(&h.corner_indices);
        let cns = sample_f32_opt(&h.corner_sharpnesses);
        append_crease_attributes(
            edges.len(),
            nverts,
            &edge_map,
            ci.as_deref(),
            cl.as_deref(),
            cs.as_deref(),
            cni.as_deref(),
            cns.as_deref(),
            &mut generic_attributes,
        );

        // Velocities (`.velocities` or custom `velocity_name`, e.g. Houdini `v`).
        let vel_prop: Option<&PropRef> = match opts.velocity_name {
            "" => h
                .velocities
                .as_ref()
                .or_else(|| {
                    h.arb_params
                        .iter()
                        .find(|p| p.name == "v" || p.name == "velocity")
                        .map(|p| &p.vals)
                }),
            ".velocities" => h.velocities.as_ref(),
            name => h
                .arb_params
                .iter()
                .find(|p| p.name == name)
                .map(|p| &p.vals)
                .or_else(|| h.extra_geom_props.iter().find(|p| p.header.name == name)),
        };
        let mut velocities = None;
        if let Some(vp) = vel_prop
            && opts.velocity_factor.is_finite()
            && let Some(mut vels) = self.sample_vec3_prop(data, vp, time, allow_interp)
            && vels.len() == nverts
            && vels.iter().flatten().all(|c| c.is_finite())
        {
            let vf = opts.velocity_factor * s;
            for v in &mut vels {
                *v = [v[0] * vf, -v[2] * vf, v[1] * vf];
            }
            if vels.iter().flatten().all(|c| c.is_finite()) {
                generic_attributes.retain(|a| a.name != "velocity");
                generic_attributes.push(GenericAttribute {
                    name: "velocity".to_owned(),
                    domain: MeshDomain::Point,
                    values: AttributeValues::Vector(vels.clone()),
                    single: false,
                });
                velocities = Some(vels);
            }
        }

        let uvs = uv_maps
            .iter()
            .find(|m| m.name == "UVMap" || m.name == "st" || m.name == "uv")
            .or_else(|| uv_maps.first())
            .map(|m| Arc::clone(&m.values))
            .unwrap_or_else(|| Arc::from([]));

        let name = h.path.rsplit('/').next().unwrap_or("AbcMesh").to_owned();
        let mesh = Mesh {
            old: 0,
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
            sharp_edge: Vec::new(),
            normals: Vec::new(),
            custom_normals,
            colors,
            vertex_groups: Vec::new(),
            weights: Vec::new(),
        };
        Ok(AlembicMeshFrame {
            mesh,
            generic_attributes,
            velocities,
            topology_varying: h.topology_varying,
        })
    }
}

/// Read a complete `PolyMesh` or `SubD` frame from an Ogawa Alembic archive at `time`.
pub fn read_alembic_mesh(
    data: &[u8],
    object_path: &str,
    time: f64,
    opts: &MeshSeqReadOptions<'_>,
) -> std::result::Result<AlembicMeshFrame, String> {
    let archive = AlembicArchive::parse(data)?;
    archive.read_mesh(data, object_path, time, opts)
}

/// Read cached PolyMesh `"P"` positions from an Ogawa Alembic archive at `time`.
pub fn alembic_positions(
    data: &[u8],
    object_path: &str,
    time: f64,
    interpolate: bool,
) -> Option<Vec<[f32; 3]>> {
    if !time.is_finite() {
        return None;
    }
    let archive = AlembicArchive::parse(data).ok()?;
    archive.positions_at(data, object_path, time, interpolate)
}

/// Axis conversion matrix for MeshCache forward/up axes (source to Y/Z).
pub fn axis_conversion(forward: i64, up: i64) -> Option<[[f32; 3]; 3]> {
    let axis = |code: i64| -> Option<([f64; 3], bool)> {
        if !(0..6).contains(&code) {
            return None;
        }
        let sign = if code < 3 { 1.0 } else { -1.0 };
        let mut v = [0.0f64; 3];
        v[(code % 3) as usize] = sign;
        Some((v, code >= 3))
    };
    let (sf, _) = axis(forward)?;
    let (su, _) = axis(up)?;
    let (df, _) = axis(1)?;
    let (du, _) = axis(2)?;
    // Distinct unsigned axes are required.
    if (forward % 3) == (up % 3) {
        return None;
    }
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let cs = cross(sf, su);
    let cd = cross(df, du);
    // Build M = D * S^T where S=[sf su cs], D=[df du cd] as columns.
    let src = [sf, su, cs];
    let dst = [df, du, cd];
    let mut m = [[0.0f32; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            let mut sum = 0.0f64;
            for k in 0..3 {
                sum += dst[k][r] * src[k][c];
            }
            m[r][c] = sum as f32;
        }
    }
    Some(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_f32_be(out: &mut Vec<u8>, v: f32) {
        out.extend_from_slice(&v.to_be_bytes());
    }
    fn put_f32_le(out: &mut Vec<u8>, v: f32) {
        out.extend_from_slice(&v.to_le_bytes());
    }

    #[test]
    fn mdd_reads_big_endian_frame_and_interpolates() {
        let mut mdd = Vec::new();
        mdd.extend_from_slice(&2u32.to_be_bytes());
        mdd.extend_from_slice(&2u32.to_be_bytes());
        put_f32_be(&mut mdd, 0.0);
        put_f32_be(&mut mdd, 1.0);
        for v in [0., 0., 0., 1., 2., 3.] {
            put_f32_be(&mut mdd, v);
        }
        for v in [10., 0., 0., 11., 2., 3.] {
            put_f32_be(&mut mdd, v);
        }
        let exact = mdd_positions(&mdd, 2, 1, 0.0, 0).unwrap();
        assert_eq!(exact, vec![[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]);
        let mid = mdd_positions(&mdd, 2, 1, 0.5, 0).unwrap();
        assert!((mid[0][0] - 5.0).abs() < 1e-5);
        assert!((mid[1][0] - 6.0).abs() < 1e-5);
        assert!(mdd_positions(&mdd, 3, 1, 0.0, 0).is_none());
    }

    #[test]
    fn pc2_reads_little_endian_samples() {
        let mut pc2 = Vec::new();
        pc2.extend_from_slice(b"POINTCACHE2\0");
        pc2.extend_from_slice(&1i32.to_le_bytes());
        pc2.extend_from_slice(&1i32.to_le_bytes());
        put_f32_le(&mut pc2, 0.0);
        put_f32_le(&mut pc2, 1.0);
        pc2.extend_from_slice(&2i32.to_le_bytes());
        for v in [0., 1., 2., 3., 4., 5.] {
            put_f32_le(&mut pc2, v);
        }
        let p = pc2_positions(&pc2, 1, 0, 1.0, 24.0, 0).unwrap();
        assert_eq!(p, vec![[3.0, 4.0, 5.0]]);
        let f = pc2_positions(&pc2, 1, 1, 0.0, 24.0, 2).unwrap();
        assert_eq!(f, vec![[0.0, 1.0, 2.0]]);
    }

    #[test]
    fn transpose_delta_roundtrip_and_bphys_uncompressed() {
        let original: Vec<u8> = (0..24).collect();
        let mut filtered = vec![0u8; 24];
        for byte in 0..4 {
            let mut prev = 0u8;
            for item in 0..6 {
                let v = original[item * 4 + byte];
                filtered[byte * 6 + item] = v.wrapping_sub(prev);
                prev = v;
            }
        }
        assert_eq!(unfilter_transpose_delta(&filtered, 6, 4).unwrap(), original);
        let mut bphys = Vec::new();
        bphys.extend_from_slice(b"BPHYSICS");
        bphys.extend_from_slice(&(PointCacheKind::Cloth as u32).to_le_bytes());
        bphys.extend_from_slice(&2u32.to_le_bytes());
        bphys.extend_from_slice(&((1u32 << 1) | (1 << 2)).to_le_bytes());
        for i in 0..2 {
            let loc = [(i as f32), (i as f32) + 1.0, 2.0].map(f32::to_le_bytes);
            for chunk in &loc {
                bphys.extend_from_slice(chunk);
            }
            bphys.extend_from_slice(&[0u8; 12]);
        }
        let p = parse_bphys(&bphys, PointCacheKind::Cloth).unwrap();
        assert_eq!(p.len(), 2);
        assert_eq!(p[1], [1.0, 2.0, 2.0]);
        assert!(parse_bphys(&bphys, PointCacheKind::SoftBody).is_none());
    }

    #[test]
    fn axis_conversion_maps_yup_to_zy_and_flips() {
        let m = axis_conversion(1, 2).unwrap();
        let apply = |m: [[f32; 3]; 3], v: [f32; 3]| {
            [
                m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
                m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
                m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
            ]
        };
        assert_eq!(apply(m, [1.0, 2.0, 3.0]), [1.0, 2.0, 3.0]);
        let m = axis_conversion(0, 2).unwrap();
        assert_eq!(apply(m, [1.0, 0.0, 0.0]), [0.0, 1.0, 0.0]);
        assert_eq!(apply(m, [0.0, 1.0, 0.0]), [-1.0, 0.0, 0.0]);
        assert!(axis_conversion(1, 4).is_none());
    }
}
