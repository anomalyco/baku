//! Native readers for saved-frame simulation and mesh cache data.
//!
//! The readers never execute a simulation: they decode baked point caches
//! (`.bphys`), MDD/PC2 mesh caches and Alembic Ogawa polymesh samples as raw
//! position arrays.

use std::io::Read;
use std::path::Path;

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
// Alembic Ogawa reader (bounded polymesh positions)
// ---------------------------------------------------------------------------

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
}

struct Abc<'a> {
    data: &'a [u8],
    top: usize,
    times: Vec<TimeSampling>,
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
    // Validate the complete handle array up front.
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
            buf.get(*pos..*pos + 2)?.try_into().ok()?,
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

struct PropertyHeader {
    ptype: u32,
    pod: u32,
    extent: u32,
    samples: usize,
    changes: Option<(usize, usize)>,
    time_sampling: usize,
    name: String,
}

fn parse_property_headers(buf: &[u8]) -> Option<Vec<PropertyHeader>> {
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
        let meta = (info >> 20) & 0xff;
        if meta == 0xff {
            let meta_len = read_hint(buf, &mut pos, hint)? as usize;
            pos = pos.checked_add(meta_len)?;
            if pos > buf.len() {
                return None;
            }
        }
        out.push(out_header);
    }
    Some(out)
}

fn property_group(data: &[u8], group: usize) -> Option<Vec<PropertyHeader>> {
    let n = group_count(data, group)? as usize;
    if n == 0 {
        return None;
    }
    let last = child_handle(data, group, n - 1)?;
    if !is_data_handle(last) {
        return None;
    }
    let headers = parse_property_headers(data_child(data, group, n - 1)?)?;
    if headers.len() + 1 != n {
        return None;
    }
    Some(headers)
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

impl<'a> Abc<'a> {
    fn new(data: &'a [u8]) -> Option<Self> {
        if data.len() < 16 || &data[0..5] != b"Ogawa" {
            return None;
        }
        let root = usize::try_from(read_u64(data, 8)?).ok()?;
        let count = group_count(data, root)?;
        if count < 6 {
            return None;
        }
        let top = group_child(data, root, 2)?;
        let time_data = data_child(data, root, 4)?;
        let mut times = Vec::new();
        let mut pos = 0usize;
        while pos < time_data.len() {
            let _max = read_u32(time_data, pos)?;
            pos += 4;
            let tpc = read_f64(time_data, pos)?;
            pos += 8;
            let num = read_u32(time_data, pos)? as usize;
            pos += 4;
            let bytes = num.checked_mul(8)?;
            time_data.get(pos..pos.checked_add(bytes)?)?;
            let mut samples = Vec::with_capacity(num);
            for i in 0..num {
                samples.push(read_f64(time_data, pos + i * 8)?);
            }
            pos += bytes;
            times.push(TimeSampling {
                tpc,
                times: samples,
            });
        }
        if times.is_empty() {
            return None;
        }
        Some(Self { data, top, times })
    }

    fn array_sample(
        &self,
        group: usize,
        header: &PropertyHeader,
        index: usize,
    ) -> Option<Vec<f32>> {
        if header.ptype != 2 || header.pod != 10 || header.extent == 0 {
            return None;
        }
        let index = match header.changes {
            Some((first, last)) if index < first || last == 0 => 0,
            Some((first, last)) => index.min(last).checked_sub(first)?.checked_add(1)?,
            None => index,
        };
        let sample = data_child(self.data, group, index.checked_mul(2)?)?;
        let dims = data_child(self.data, group, index.checked_mul(2)?.checked_add(1)?)?;
        if sample.len() < 16 {
            return None;
        }
        let extent = header.extent as usize;
        let count = if dims.len() >= 8 {
            let rank = dims.len() / 8;
            if !dims.len().is_multiple_of(8) {
                return None;
            }
            let mut count = 1u64;
            for i in 0..rank {
                count = count.checked_mul(read_u64(dims, i * 8)?)?;
            }
            usize::try_from(count).ok()?
        } else {
            (sample.len() - 16) / (4 * extent)
        };
        let values = count.checked_mul(extent)?;
        if sample.len() < 16usize.checked_add(values.checked_mul(4)?)? {
            return None;
        }
        let mut out = Vec::new();
        out.try_reserve_exact(values).ok()?;
        for i in 0..values {
            out.push(read_f32_at(sample, 16 + i * 4, false)?);
        }
        Some(out)
    }

    fn positions_at(
        &self,
        group: usize,
        header: &PropertyHeader,
        time: f64,
        interpolate: bool,
    ) -> Option<Vec<[f32; 3]>> {
        if header.samples == 0 || header.extent != 3 {
            return None;
        }
        let sampling = self.times.get(header.time_sampling)?;
        let n = header.samples;
        let last = n - 1;
        let (floor, ceil, weight) = if n == 1 {
            (0, 0, 0.0)
        } else {
            let t0 = sampling.sample_time(0)?;
            let tlast = sampling.sample_time(last)?;
            if time <= t0 {
                (0, 0, 0.0)
            } else if time >= tlast {
                (last, last, 0.0)
            } else {
                let mut lo = 0usize;
                let mut hi = last;
                while hi - lo > 1 {
                    let mid = lo + (hi - lo) / 2;
                    if sampling.sample_time(mid)? <= time {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let tf = sampling.sample_time(lo)?;
                let tc = sampling.sample_time(hi)?;
                if (time - tf).abs() < 0.0001 {
                    (lo, lo, 0.0)
                } else if (time - tc).abs() < 0.0001 {
                    (hi, hi, 0.0)
                } else if tc > tf {
                    (lo, hi, (time - tf) / (tc - tf))
                } else {
                    (lo, lo, 0.0)
                }
            }
        };
        let first = self.array_sample(group, header, floor)?;
        let second = if interpolate && ceil != floor {
            self.array_sample(group, header, ceil)
                .filter(|second| second.len() == first.len())
        } else {
            None
        };
        let mut points: Vec<[f32; 3]> = if let Some(second) = second {
            first
                .as_chunks::<3>()
                .0
                .iter()
                .zip(second.as_chunks::<3>().0)
                .map(|(a, b)| {
                    [
                        a[0] + (b[0] - a[0]) * weight as f32,
                        a[1] + (b[1] - a[1]) * weight as f32,
                        a[2] + (b[2] - a[2]) * weight as f32,
                    ]
                })
                .collect()
        } else {
            first.as_chunks::<3>().0.to_vec()
        };
        // Alembic is Y-up; Blender converts to Z-up.
        for p in &mut points {
            *p = [p[0], -p[2], p[1]];
        }
        Some(points)
    }
}

/// Read cached PolyMesh \"P\" positions from an Ogawa Alembic archive at `time`.
pub fn alembic_positions(
    data: &[u8],
    object_path: &str,
    time: f64,
    interpolate: bool,
) -> Option<Vec<[f32; 3]>> {
    if !time.is_finite() {
        return None;
    }
    let abc = Abc::new(data)?;
    let object = find_object(abc.data, abc.top, object_path)?;
    let props_group = group_child(abc.data, object, 0)?;
    let props = property_group(abc.data, props_group)?;
    let geom_index = props.iter().position(|p| p.name == ".geom")?;
    let geom_group = group_child(abc.data, props_group, geom_index)?;
    let geom_props = property_group(abc.data, geom_group)?;
    let p_index = geom_props.iter().rposition(|p| p.name == "P")?;
    let p_header = &geom_props[p_index];
    let p_group = group_child(abc.data, geom_group, p_index)?;
    abc.positions_at(p_group, p_header, time, interpolate)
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
