//! `.bsnow` binary frames: little-endian, versioned, checksummed.

use crate::{AirborneSnow, SnowError, SnowFrame, SnowMesh, SnowResult};
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::sync::{Arc, LazyLock, Mutex};
use std::thread::{self, JoinHandle};

pub const MAGIC: [u8; 8] = *b"BSNOW001";
pub const HEADER_SIZE: usize = 128;
const VERSION: u32 = 1;
const VERT_CHUNK: usize = 16384;
const INDEX_CHUNK: usize = 256;
const AIR_RECORD: usize = 39;
const FLAG_INDEX_PACKED: u32 = 1;
const FLAG_HAS_STAIN: u32 = 2;
const FLAG_HAS_GLAZE: u32 = 4;
const POS_CHUNK_STRIDE: usize = 24 + VERT_CHUNK * 6;
const WRITER_QUEUE: usize = 4;
const PAD: u8 = 0xa5;

fn checksum(bytes: &[u8]) -> blake3::Hash {
    if bytes.len() >= 1 << 16 {
        let mut hasher = blake3::Hasher::new();
        hasher.update_rayon(bytes);
        hasher.finalize()
    } else {
        blake3::hash(bytes)
    }
}

fn par_chunk_size(len: usize) -> usize {
    let workers = std::thread::available_parallelism().map_or(1, usize::from);
    len.div_ceil(workers.saturating_mul(4).max(1)).max(1)
}

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Header {
    pub version: u32,
    pub flags: u32,
    pub frame: u32,
    pub vertex_count: u32,
    pub index_count: u32,
    pub air_count: u32,
    pub chunk_count: u32,
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub positions: u64,
    pub normals: u64,
    pub surface: u64,
    pub velocities: u64,
    pub indices: u64,
    pub air: u64,
    pub checksum: [u8; 16],
}

struct Layout {
    chunk_count: usize,
    index_chunks: usize,
    packed_indices: bool,
    positions: usize,
    positions_len: usize,
    normals: usize,
    normals_len: usize,
    surface: usize,
    surface_len: usize,
    velocities: usize,
    velocities_len: usize,
    indices: usize,
    indices_len: usize,
    air: usize,
    air_len: usize,
    has_stain: bool,
    stain: usize,
    stain_len: usize,
    has_glaze: bool,
    glaze: usize,
    glaze_len: usize,
    total_len: usize,
}

fn invalid(msg: impl Into<String>) -> SnowError {
    SnowError::InvalidGeometry(msg.into())
}

fn corrupt(msg: impl Into<String>) -> SnowError {
    SnowError::Corrupt(msg.into())
}

fn align16(value: usize) -> Option<usize> {
    value.checked_add(15).map(|v| v & !15)
}

impl Layout {
    fn new(
        vertex_count: usize,
        index_count: usize,
        air_count: usize,
        packed_indices: bool,
        has_stain: bool,
        has_glaze: bool,
    ) -> SnowResult<Self> {
        let overflow = || invalid("snow frame exceeds format limits");
        let chunk_count = if vertex_count == 0 {
            0
        } else {
            vertex_count.div_ceil(VERT_CHUNK)
        };
        let index_chunks = if index_count == 0 {
            0
        } else {
            index_count.div_ceil(INDEX_CHUNK)
        };
        let positions = HEADER_SIZE;
        let positions_len = chunk_count
            .checked_mul(24)
            .and_then(|v| vertex_count.checked_mul(6).and_then(|d| v.checked_add(d)))
            .ok_or_else(overflow)?;
        let normals_len = vertex_count.checked_mul(4).ok_or_else(overflow)?;
        let surface_len = normals_len;
        let velocities_len = vertex_count.checked_mul(6).ok_or_else(overflow)?;
        let indices_len = if packed_indices {
            index_chunks
                .checked_mul(4)
                .and_then(|v| index_count.checked_mul(2).and_then(|d| v.checked_add(d)))
                .ok_or_else(overflow)?
        } else {
            index_count.checked_mul(4).ok_or_else(overflow)?
        };
        let air_len = air_count.checked_mul(AIR_RECORD).ok_or_else(overflow)?;
        let normals = align16(positions.checked_add(positions_len).ok_or_else(overflow)?)
            .ok_or_else(overflow)?;
        let surface =
            align16(normals.checked_add(normals_len).ok_or_else(overflow)?).ok_or_else(overflow)?;
        let velocities =
            align16(surface.checked_add(surface_len).ok_or_else(overflow)?).ok_or_else(overflow)?;
        let indices = align16(
            velocities
                .checked_add(velocities_len)
                .ok_or_else(overflow)?,
        )
        .ok_or_else(overflow)?;
        let air =
            align16(indices.checked_add(indices_len).ok_or_else(overflow)?).ok_or_else(overflow)?;
        let air_end = air.checked_add(air_len).ok_or_else(overflow)?;
        let (stain, stain_len, stain_end) = if has_stain {
            let stain = align16(air_end).ok_or_else(overflow)?;
            let stain_len = vertex_count.checked_mul(4).ok_or_else(overflow)?;
            let total = stain.checked_add(stain_len).ok_or_else(overflow)?;
            (stain, stain_len, total)
        } else {
            (air_end, 0, air_end)
        };
        let (glaze, glaze_len, total_len) = if has_glaze {
            let glaze = align16(stain_end).ok_or_else(overflow)?;
            let glaze_len = vertex_count;
            let total = glaze.checked_add(glaze_len).ok_or_else(overflow)?;
            (glaze, glaze_len, total)
        } else {
            (stain_end, 0, stain_end)
        };
        Ok(Self {
            chunk_count,
            index_chunks,
            packed_indices,
            positions,
            positions_len,
            normals,
            normals_len,
            surface,
            surface_len,
            velocities,
            velocities_len,
            indices,
            indices_len,
            air,
            air_len,
            has_stain,
            stain,
            stain_len,
            has_glaze,
            glaze,
            glaze_len,
            total_len,
        })
    }
}

impl Layout {
    fn flags(&self) -> u32 {
        let mut f = 0u32;
        if self.packed_indices {
            f |= FLAG_INDEX_PACKED;
        }
        if self.has_stain {
            f |= FLAG_HAS_STAIN;
        }
        if self.has_glaze {
            f |= FLAG_HAS_GLAZE;
        }
        f
    }
}

#[inline]
fn put_u16(out: &mut [u8], off: usize, value: u16) {
    out[off..off + 2].copy_from_slice(&value.to_le_bytes());
}

#[inline]
fn put_u32(out: &mut [u8], off: usize, value: u32) {
    out[off..off + 4].copy_from_slice(&value.to_le_bytes());
}

#[inline]
fn put_f32(out: &mut [u8], off: usize, value: f32) {
    put_u32(out, off, value.to_bits());
}

#[inline]
fn put_u64(out: &mut [u8], off: usize, value: u64) {
    out[off..off + 8].copy_from_slice(&value.to_le_bytes());
}

fn read_u32(bytes: &[u8], off: usize) -> SnowResult<u32> {
    let end = off
        .checked_add(4)
        .ok_or_else(|| corrupt("snow offset overflow"))?;
    let raw = bytes
        .get(off..end)
        .ok_or_else(|| corrupt("truncated snow data"))?;
    let arr: [u8; 4] = raw.try_into().map_err(|_| corrupt("truncated snow data"))?;
    Ok(u32::from_le_bytes(arr))
}

fn read_u64(bytes: &[u8], off: usize) -> SnowResult<u64> {
    let end = off
        .checked_add(8)
        .ok_or_else(|| corrupt("snow offset overflow"))?;
    let raw = bytes
        .get(off..end)
        .ok_or_else(|| corrupt("truncated snow data"))?;
    let arr: [u8; 8] = raw.try_into().map_err(|_| corrupt("truncated snow data"))?;
    Ok(u64::from_le_bytes(arr))
}

fn read_f32(bytes: &[u8], off: usize) -> SnowResult<f32> {
    Ok(f32::from_bits(read_u32(bytes, off)?))
}

fn parse_header(bytes: &[u8]) -> SnowResult<(Header, Layout)> {
    if bytes.len() < HEADER_SIZE {
        return Err(corrupt("truncated .bsnow header"));
    }
    if bytes.get(..8) != Some(MAGIC.as_slice()) {
        return Err(corrupt("bad .bsnow magic"));
    }
    let version = read_u32(bytes, 8)?;
    if version != VERSION {
        return Err(corrupt(format!("unsupported .bsnow version {version}")));
    }
    let flags = read_u32(bytes, 12)?;
    if flags & !(FLAG_INDEX_PACKED | FLAG_HAS_STAIN | FLAG_HAS_GLAZE) != 0 {
        return Err(corrupt("unknown .bsnow flags"));
    }
    let frame = read_u32(bytes, 16)?;
    let vertex_count = read_u32(bytes, 20)?;
    let index_count = read_u32(bytes, 24)?;
    let air_count = read_u32(bytes, 28)?;
    let chunk_count = read_u32(bytes, 32)?;
    if read_u32(bytes, 36)? != frame {
        return Err(corrupt("header frame check mismatch"));
    }
    let mut min = [0f32; 3];
    let mut max = [0f32; 3];
    for axis in 0..3 {
        min[axis] = read_f32(bytes, 40 + axis * 4)?;
        max[axis] = read_f32(bytes, 52 + axis * 4)?;
        if !min[axis].is_finite() || !max[axis].is_finite() || min[axis] > max[axis] {
            return Err(corrupt("invalid .bsnow bounds"));
        }
    }
    if vertex_count == 0
        && (min.iter().any(|v| v.to_bits() != 0) || max.iter().any(|v| v.to_bits() != 0))
    {
        return Err(corrupt("empty .bsnow mesh has bounds"));
    }
    let positions = read_u64(bytes, 64)?;
    let normals = read_u64(bytes, 72)?;
    let surface = read_u64(bytes, 80)?;
    let velocities = read_u64(bytes, 88)?;
    let indices = read_u64(bytes, 96)?;
    let air = read_u64(bytes, 104)?;
    let raw_checksum = bytes
        .get(112..128)
        .ok_or_else(|| corrupt("truncated .bsnow checksum"))?;
    let checksum: [u8; 16] = raw_checksum
        .try_into()
        .map_err(|_| corrupt("truncated .bsnow checksum"))?;
    let packed_indices = flags & FLAG_INDEX_PACKED != 0;
    let has_stain = flags & FLAG_HAS_STAIN != 0;
    let has_glaze = flags & FLAG_HAS_GLAZE != 0;
    if packed_indices && index_count == 0 {
        return Err(corrupt("packed .bsnow indices are empty"));
    }
    let layout = Layout::new(
        vertex_count as usize,
        index_count as usize,
        air_count as usize,
        packed_indices,
        has_stain,
        has_glaze,
    )
    .map_err(|_| corrupt("invalid .bsnow layout"))?;
    if layout.chunk_count != chunk_count as usize {
        return Err(corrupt("header chunk count mismatch"));
    }
    let header_offsets = [positions, normals, surface, velocities, indices, air];
    let expected = [
        layout.positions,
        layout.normals,
        layout.surface,
        layout.velocities,
        layout.indices,
        layout.air,
    ];
    for (got, want) in header_offsets.into_iter().zip(expected) {
        let want = u64::try_from(want).map_err(|_| corrupt("snow offset overflow"))?;
        if got != want {
            return Err(corrupt("header section offset mismatch"));
        }
    }
    if layout.total_len > bytes.len() {
        return Err(corrupt("truncated .bsnow frame"));
    }
    let header = Header {
        version,
        flags,
        frame,
        vertex_count,
        index_count,
        air_count,
        chunk_count,
        min,
        max,
        positions,
        normals,
        surface,
        velocities,
        indices,
        air,
        checksum,
    };
    Ok((header, layout))
}

pub fn header(bytes: &[u8]) -> SnowResult<Header> {
    parse_header(bytes).map(|(header, _)| header)
}

fn sign_not_zero(v: f32) -> f32 {
    if v < 0.0 { -1.0 } else { 1.0 }
}

fn oct_encode(normal: [f32; 3]) -> [i16; 2] {
    let max = normal[0].abs().max(normal[1].abs()).max(normal[2].abs());
    let n = if max > 0.0 && max.is_finite() {
        let scaled = [normal[0] / max, normal[1] / max, normal[2] / max];
        let len = (scaled[0] * scaled[0] + scaled[1] * scaled[1] + scaled[2] * scaled[2]).sqrt();
        [scaled[0] / len, scaled[1] / len, scaled[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    };
    let l1 = n[0].abs() + n[1].abs() + n[2].abs();
    let mut x = n[0] / l1;
    let mut y = n[1] / l1;
    if n[2] < 0.0 {
        let ox = x;
        let oy = y;
        x = (1.0 - oy.abs()) * sign_not_zero(ox);
        y = (1.0 - ox.abs()) * sign_not_zero(oy);
    }
    let qx = (x * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
    let qy = (y * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
    [qx, qy]
}

fn oct_decode(qx: i16, qy: i16) -> [f32; 3] {
    let mut x = f32::from(qx) / 32767.0;
    let mut y = f32::from(qy) / 32767.0;
    let z = 1.0 - x.abs() - y.abs();
    if z < 0.0 {
        let ox = x;
        let oy = y;
        x = (1.0 - oy.abs()) * sign_not_zero(ox);
        y = (1.0 - ox.abs()) * sign_not_zero(oy);
    }
    let len = (x * x + y * y + z * z).sqrt();
    if len > 0.0 && len.is_finite() {
        [x / len, y / len, z / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

fn quat_encode(quat: [f32; 4]) -> u32 {
    let max = quat.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let mut q = if max > 0.0 && max.is_finite() {
        let scaled = [quat[0] / max, quat[1] / max, quat[2] / max, quat[3] / max];
        let len = (scaled[0] * scaled[0]
            + scaled[1] * scaled[1]
            + scaled[2] * scaled[2]
            + scaled[3] * scaled[3])
            .sqrt();
        [
            scaled[0] / len,
            scaled[1] / len,
            scaled[2] / len,
            scaled[3] / len,
        ]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    };
    let mut largest = 0usize;
    let mut best = q[0].abs();
    for (index, value) in q.iter().enumerate().skip(1) {
        if value.abs() > best {
            best = value.abs();
            largest = index;
        }
    }
    if q[largest] < 0.0 {
        for value in &mut q {
            *value = -*value;
        }
    }
    let mut packed = (largest as u32) << 30;
    let mut placed = 0u32;
    for (index, value) in q.iter().enumerate() {
        if index == largest {
            continue;
        }
        let shift = 20 - 10 * placed;
        placed += 1;
        let qv = (value * 511.0).round().clamp(-511.0, 511.0) as i32;
        packed |= ((qv + 512) as u32) << shift;
    }
    packed
}

fn quat_decode(packed: u32) -> [f32; 4] {
    let largest = (packed >> 30) as usize;
    let mut q = [0.0f32; 4];
    let mut sum = 0.0f32;
    let mut placed = 0u32;
    for (index, slot) in q.iter_mut().enumerate() {
        if index == largest {
            continue;
        }
        let shift = 20 - 10 * placed;
        placed += 1;
        let raw = ((packed >> shift) & 0x3ff) as i32;
        let value = (raw - 512) as f32 / 511.0;
        *slot = value;
        sum += value * value;
    }
    q[largest] = (1.0 - sum).max(0.0).sqrt();
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if len > 0.0 && len.is_finite() {
        [q[0] / len, q[1] / len, q[2] / len, q[3] / len]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

// IEEE binary16 round-to-nearest-even; finite overflow saturates to the largest
// finite half so every encoded value remains decodable as finite.
fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 31) as u16) << 15;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7fffff;
    if exp == 0 {
        return sign;
    }
    if exp == 0xff {
        return sign | 0x7bff;
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7bff;
    }
    if e <= 0 {
        let shift = 14 - e;
        if shift > 24 {
            return sign;
        }
        let m = mantissa | 0x800000;
        let mut h = (m >> shift) as u16;
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if rem > halfway || (rem == halfway && (h & 1) != 0) {
            h += 1;
        }
        return sign | h;
    }
    let mut h_exp = e as u16;
    let mut h_mant = (mantissa >> 13) as u16;
    let rem = mantissa & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
        h_mant += 1;
        if h_mant == 0x400 {
            h_mant = 0;
            h_exp += 1;
            if h_exp >= 31 {
                return sign | 0x7bff;
            }
        }
    }
    sign | (h_exp << 10) | h_mant
}

fn f16_to_f32_raw(half: u16) -> f32 {
    let sign = ((half & 0x8000) as u32) << 16;
    let exp = ((half >> 10) & 0x1f) as u32;
    let mantissa = (half & 0x3ff) as u32;
    if exp == 0 {
        if mantissa == 0 {
            return f32::from_bits(sign);
        }
        let k = 31 - mantissa.leading_zeros();
        let bits = sign | ((103 + k) << 23) | ((mantissa << (23 - k)) & 0x7fffff);
        return f32::from_bits(bits);
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f800000 | (mantissa << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mantissa << 13))
}

static HALF_TO_F32: LazyLock<Box<[f32; 65536]>> = LazyLock::new(|| {
    let mut table = Box::new([0f32; 65536]);
    for (index, value) in table.iter_mut().enumerate() {
        *value = f16_to_f32_raw(index as u16);
    }
    table
});

fn f16_to_f32(half: u16) -> f32 {
    HALF_TO_F32[usize::from(half)]
}

struct ChunkOut<'a> {
    index: usize,
    positions: &'a mut [u8],
    normals: &'a mut [u8],
    surface: &'a mut [u8],
    velocities: &'a mut [u8],
}

fn encode_chunk(job: &mut ChunkOut<'_>, frame: &SnowFrame) -> SnowResult<()> {
    let start = job.index * VERT_CHUNK;
    let end = (start + VERT_CHUNK).min(frame.mesh.positions.len());
    let positions = &frame.mesh.positions[start..end];
    let normals = &frame.mesh.normals[start..end];
    let surface = &frame.mesh.surface[start..end];
    let velocities = &frame.mesh.velocities[start..end];

    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for point in positions {
        for axis in 0..3 {
            let value = point[axis];
            if !value.is_finite() {
                return Err(invalid("non-finite mesh position"));
            }
            if value < min[axis] {
                min[axis] = value;
            }
            if value > max[axis] {
                max[axis] = value;
            }
        }
    }
    let mut extent = [0.0f32; 3];
    for axis in 0..3 {
        extent[axis] = max[axis] - min[axis];
        if !extent[axis].is_finite() {
            return Err(invalid("mesh position extent overflows f32"));
        }
        put_f32(job.positions, axis * 4, min[axis]);
        put_f32(job.positions, 12 + axis * 4, max[axis]);
    }
    let scale = [
        if extent[0] > 0.0 {
            65535.0 / extent[0]
        } else {
            0.0
        },
        if extent[1] > 0.0 {
            65535.0 / extent[1]
        } else {
            0.0
        },
        if extent[2] > 0.0 {
            65535.0 / extent[2]
        } else {
            0.0
        },
    ];
    // Each chunk quantises over its own f32 box to 0..=65535 steps of
    // extent/65535; nearest rounding bounds error by extent/131070.
    let data = &mut job.positions[24..];
    for (index, point) in positions.iter().enumerate() {
        let base = index * 6;
        for axis in 0..3 {
            let q = if extent[axis] > 0.0 {
                ((point[axis] - min[axis]) * scale[axis])
                    .round()
                    .clamp(0.0, 65535.0) as u16
            } else {
                0
            };
            put_u16(data, base + axis * 2, q);
        }
    }

    for (index, normal) in normals.iter().enumerate() {
        if !normal.iter().all(|v| v.is_finite()) {
            return Err(invalid("non-finite mesh normal"));
        }
        let [qx, qy] = oct_encode(*normal);
        let base = index * 4;
        job.normals[base..base + 2].copy_from_slice(&qx.to_le_bytes());
        job.normals[base + 2..base + 4].copy_from_slice(&qy.to_le_bytes());
    }

    for (index, attributes) in surface.iter().enumerate() {
        let base = index * 4;
        for channel in 0..4 {
            let value = attributes[channel];
            if !value.is_finite() {
                return Err(invalid("non-finite mesh surface value"));
            }
            job.surface[base + channel] = (value.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }

    for (index, velocity) in velocities.iter().enumerate() {
        let base = index * 6;
        for (axis, &value) in velocity.iter().enumerate() {
            if !value.is_finite() {
                return Err(invalid("non-finite mesh velocity"));
            }
            put_u16(job.velocities, base + axis * 2, f32_to_f16(value));
        }
    }
    Ok(())
}

fn worker_threads(items: usize) -> usize {
    if items <= 1 {
        return 1;
    }
    let available = thread::available_parallelism().map_or(1, |n| n.get());
    available.min(items).min(16)
}

fn encode_indices(
    indices_out: &mut [u8],
    indices: &[u32],
    bases: &[u32],
    layout: &Layout,
) -> SnowResult<()> {
    if indices.is_empty() {
        return Ok(());
    }
    let packed = layout.packed_indices;
    let out_stride = if packed {
        4 + INDEX_CHUNK * 2
    } else {
        INDEX_CHUNK * 4
    };
    let mut jobs: Vec<(usize, &mut [u8])> =
        indices_out.chunks_mut(out_stride).enumerate().collect();
    if jobs.len() != layout.index_chunks {
        return Err(invalid("internal index section mismatch"));
    }
    let threads = worker_threads(layout.index_chunks);
    let per_thread = layout.index_chunks.div_ceil(threads).max(1);
    thread::scope(|scope| -> SnowResult<()> {
        let mut handles = Vec::new();
        for group in jobs.chunks_mut(per_thread) {
            handles.push(scope.spawn(move || -> SnowResult<()> {
                for job in group.iter_mut() {
                    let chunk_index = job.0;
                    let out: &mut [u8] = &mut *job.1;
                    let start = chunk_index * INDEX_CHUNK;
                    let end = (start + INDEX_CHUNK).min(indices.len());
                    let source = indices
                        .get(start..end)
                        .ok_or_else(|| invalid("internal index chunk mismatch"))?;
                    if packed {
                        let base = *bases
                            .get(chunk_index)
                            .ok_or_else(|| invalid("internal index base mismatch"))?;
                        put_u32(out, 0, base);
                        for (position, &value) in source.iter().enumerate() {
                            put_u16(out, 4 + position * 2, (value - base) as u16);
                        }
                    } else {
                        for (position, &value) in source.iter().enumerate() {
                            put_u32(out, position * 4, value);
                        }
                    }
                }
                Ok(())
            }));
        }
        for handle in handles {
            handle
                .join()
                .map_err(|_| invalid("index encoder worker panicked"))??;
        }
        Ok(())
    })
}

fn encode_air(air_out: &mut [u8], air: &[AirborneSnow]) -> SnowResult<()> {
    for (index, record) in air.iter().enumerate() {
        let base = index * AIR_RECORD;
        if !record.position.iter().all(|v| v.is_finite())
            || !record.radius.is_finite()
            || !record.velocity.iter().all(|v| v.is_finite())
            || !record.rotation.iter().all(|v| v.is_finite())
            || !record.mass.is_finite()
            || !record.age.is_finite()
        {
            return Err(invalid("non-finite airborne snow record"));
        }
        let kind =
            u8::try_from(record.kind).map_err(|_| invalid("airborne snow kind exceeds u8"))?;
        for (axis, &value) in record.position.iter().enumerate() {
            put_f32(air_out, base + axis * 4, value);
        }
        put_u16(air_out, base + 12, f32_to_f16(record.radius));
        for (axis, &value) in record.velocity.iter().enumerate() {
            put_u16(air_out, base + 14 + axis * 2, f32_to_f16(value));
        }
        put_u32(air_out, base + 20, quat_encode(record.rotation));
        air_out[base + 24] = kind;
        put_f32(air_out, base + 25, record.mass);
        put_u16(air_out, base + 29, f32_to_f16(record.age));
        put_u32(air_out, base + 31, record.id);
        put_u32(air_out, base + 35, record.seed);
    }
    Ok(())
}

pub fn encode(frame: &SnowFrame) -> SnowResult<Vec<u8>> {
    let mesh = &frame.mesh;
    let has_stain = !mesh.stain.is_empty();
    let has_glaze = !mesh.glaze.is_empty();
    if mesh.positions.len() != mesh.normals.len()
        || mesh.positions.len() != mesh.surface.len()
        || mesh.positions.len() != mesh.velocities.len()
        || (has_stain && mesh.positions.len() != mesh.stain.len())
        || (has_glaze && mesh.positions.len() != mesh.glaze.len())
    {
        return Err(invalid("snow mesh vertex arrays differ in length"));
    }
    let vertex_count =
        u32::try_from(mesh.positions.len()).map_err(|_| invalid("too many snow mesh vertices"))?;
    let index_count =
        u32::try_from(mesh.indices.len()).map_err(|_| invalid("too many snow mesh indices"))?;
    let air_count =
        u32::try_from(frame.air.len()).map_err(|_| invalid("too many airborne snow records"))?;
    let vertex_len = vertex_count as usize;
    let index_len = index_count as usize;

    let mut index_bases = Vec::new();
    let mut packed_possible = index_len > 0;
    if index_len > 0 {
        index_bases.reserve(index_len.div_ceil(INDEX_CHUNK));
        for chunk in mesh.indices.chunks(INDEX_CHUNK) {
            let mut min = u32::MAX;
            let mut max = 0u32;
            for &value in chunk {
                if value as usize >= vertex_len {
                    return Err(invalid("snow mesh index out of range"));
                }
                min = min.min(value);
                max = max.max(value);
            }
            if max - min > u32::from(u16::MAX) {
                packed_possible = false;
            }
            index_bases.push(min);
        }
    }
    let raw_indices_len = index_len
        .checked_mul(4)
        .ok_or_else(|| invalid("snow frame exceeds format limits"))?;
    let packed_indices_len = index_len
        .div_ceil(INDEX_CHUNK)
        .checked_mul(4)
        .and_then(|v| index_len.checked_mul(2).and_then(|d| v.checked_add(d)))
        .ok_or_else(|| invalid("snow frame exceeds format limits"))?;
    let packed_indices = packed_possible && packed_indices_len < raw_indices_len;
    let layout = Layout::new(
        vertex_len,
        index_len,
        air_count as usize,
        packed_indices,
        has_stain,
        has_glaze,
    )?;

    let mut bytes = vec![0u8; layout.total_len];
    {
        let payload = &mut bytes[HEADER_SIZE..];
        let (positions_out, rest) = payload.split_at_mut(layout.positions_len);
        let gaps = [
            layout.normals - HEADER_SIZE - layout.positions_len,
            layout.surface - layout.normals - layout.normals_len,
            layout.velocities - layout.surface - layout.surface_len,
            layout.indices - layout.velocities - layout.velocities_len,
            layout.air - layout.indices - layout.indices_len,
        ];
        let (pad, rest) = rest.split_at_mut(gaps[0]);
        pad.fill(PAD);
        let (normals_out, rest) = rest.split_at_mut(layout.normals_len);
        let (pad, rest) = rest.split_at_mut(gaps[1]);
        pad.fill(PAD);
        let (surface_out, rest) = rest.split_at_mut(layout.surface_len);
        let (pad, rest) = rest.split_at_mut(gaps[2]);
        pad.fill(PAD);
        let (velocities_out, rest) = rest.split_at_mut(layout.velocities_len);
        let (pad, rest) = rest.split_at_mut(gaps[3]);
        pad.fill(PAD);
        let (indices_out, rest) = rest.split_at_mut(layout.indices_len);
        let (pad, rest) = rest.split_at_mut(gaps[4]);
        pad.fill(PAD);
        let (air_out, rest) = rest.split_at_mut(layout.air_len);
        let (stain_out, rest) = if layout.has_stain {
            let gap = layout.stain - layout.air - layout.air_len;
            let (pad, rest) = rest.split_at_mut(gap);
            pad.fill(PAD);
            let (stain_slice, rest) = rest.split_at_mut(layout.stain_len);
            (Some(stain_slice), rest)
        } else {
            (None, rest)
        };
        let glaze_out = if layout.has_glaze {
            let prev_end = if layout.has_stain {
                layout.stain + layout.stain_len
            } else {
                layout.air + layout.air_len
            };
            let gap = layout.glaze - prev_end;
            let (pad, rest) = rest.split_at_mut(gap);
            pad.fill(PAD);
            let (glaze_slice, _end) = rest.split_at_mut(layout.glaze_len);
            Some(glaze_slice)
        } else {
            None
        };

        {
            let mut position_chunks = positions_out.chunks_mut(POS_CHUNK_STRIDE);
            let mut normal_chunks = normals_out.chunks_mut(VERT_CHUNK * 4);
            let mut surface_chunks = surface_out.chunks_mut(VERT_CHUNK * 4);
            let mut velocity_chunks = velocities_out.chunks_mut(VERT_CHUNK * 6);
            let mut jobs = Vec::with_capacity(layout.chunk_count);
            for index in 0..layout.chunk_count {
                jobs.push(ChunkOut {
                    index,
                    positions: position_chunks
                        .next()
                        .ok_or_else(|| invalid("internal position chunk mismatch"))?,
                    normals: normal_chunks
                        .next()
                        .ok_or_else(|| invalid("internal normal chunk mismatch"))?,
                    surface: surface_chunks
                        .next()
                        .ok_or_else(|| invalid("internal surface chunk mismatch"))?,
                    velocities: velocity_chunks
                        .next()
                        .ok_or_else(|| invalid("internal velocity chunk mismatch"))?,
                });
            }
            let threads = worker_threads(layout.chunk_count);
            let per_thread = layout.chunk_count.div_ceil(threads).max(1);
            thread::scope(|scope| -> SnowResult<()> {
                let mut handles = Vec::new();
                for group in jobs.chunks_mut(per_thread) {
                    handles.push(scope.spawn(move || -> SnowResult<()> {
                        for job in group {
                            encode_chunk(job, frame)?;
                        }
                        Ok(())
                    }));
                }
                for handle in handles {
                    handle
                        .join()
                        .map_err(|_| invalid("vertex encoder worker panicked"))??;
                }
                Ok(())
            })?;
        }

        let mut global_min = [f32::INFINITY; 3];
        let mut global_max = [f32::NEG_INFINITY; 3];
        if layout.chunk_count > 0 {
            for chunk in 0..layout.chunk_count {
                let offset = chunk * POS_CHUNK_STRIDE;
                let box_bytes = positions_out
                    .get(offset..offset + 24)
                    .ok_or_else(|| invalid("internal position box mismatch"))?;
                for axis in 0..3 {
                    let low = read_f32(box_bytes, axis * 4)?;
                    let high = read_f32(box_bytes, 12 + axis * 4)?;
                    if low < global_min[axis] {
                        global_min[axis] = low;
                    }
                    if high > global_max[axis] {
                        global_max[axis] = high;
                    }
                }
            }
        } else {
            global_min = [0.0; 3];
            global_max = [0.0; 3];
        }

        encode_indices(indices_out, &mesh.indices, &index_bases, &layout)?;
        encode_air(air_out, &frame.air)?;
        if let Some(stain_out) = stain_out {
            for (index, attributes) in mesh.stain.iter().enumerate() {
                let base = index * 4;
                for channel in 0..4 {
                    let value = attributes[channel];
                    if !value.is_finite() {
                        return Err(invalid("non-finite mesh stain value"));
                    }
                    stain_out[base + channel] = (value.clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
        }
        if let Some(glaze_out) = glaze_out {
            for (index, &value) in mesh.glaze.iter().enumerate() {
                if !value.is_finite() {
                    return Err(invalid("non-finite mesh glaze value"));
                }
                glaze_out[index] = (value.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }

        let checksum = checksum(&bytes[HEADER_SIZE..]);
        let digest: [u8; 16] = checksum.as_bytes()[..16]
            .try_into()
            .map_err(|_| invalid("checksum truncation failed"))?;
        bytes[..8].copy_from_slice(&MAGIC);
        put_u32(&mut bytes, 8, VERSION);
        put_u32(&mut bytes, 12, layout.flags());
        put_u32(&mut bytes, 16, frame.frame);
        put_u32(&mut bytes, 20, vertex_count);
        put_u32(&mut bytes, 24, index_count);
        put_u32(&mut bytes, 28, air_count);
        put_u32(&mut bytes, 32, layout.chunk_count as u32);
        put_u32(&mut bytes, 36, frame.frame);
        for axis in 0..3 {
            put_f32(&mut bytes, 40 + axis * 4, global_min[axis]);
            put_f32(&mut bytes, 52 + axis * 4, global_max[axis]);
        }
        put_u64(&mut bytes, 64, layout.positions as u64);
        put_u64(&mut bytes, 72, layout.normals as u64);
        put_u64(&mut bytes, 80, layout.surface as u64);
        put_u64(&mut bytes, 88, layout.velocities as u64);
        put_u64(&mut bytes, 96, layout.indices as u64);
        put_u64(&mut bytes, 104, layout.air as u64);
        bytes[112..128].copy_from_slice(&digest);
    }
    Ok(bytes)
}

fn section(bytes: &[u8], offset: usize, len: usize) -> SnowResult<&[u8]> {
    let end = offset
        .checked_add(len)
        .ok_or_else(|| corrupt("snow section size overflow"))?;
    bytes
        .get(offset..end)
        .ok_or_else(|| corrupt("snow section out of bounds"))
}

fn check_padding(bytes: &[u8], layout: &Layout) -> SnowResult<()> {
    let ranges = [
        (
            layout.positions.checked_add(layout.positions_len),
            layout.normals,
        ),
        (
            layout.normals.checked_add(layout.normals_len),
            layout.surface,
        ),
        (
            layout.surface.checked_add(layout.surface_len),
            layout.velocities,
        ),
        (
            layout.velocities.checked_add(layout.velocities_len),
            layout.indices,
        ),
        (layout.indices.checked_add(layout.indices_len), layout.air),
        (
            layout.air.checked_add(layout.air_len),
            if layout.has_stain {
                layout.stain
            } else {
                layout.air + layout.air_len
            },
        ),
        (
            layout.stain.checked_add(layout.stain_len),
            if layout.has_glaze {
                layout.glaze
            } else {
                layout.stain + layout.stain_len
            },
        ),
    ];
    for (start, end) in ranges {
        let start = start.ok_or_else(|| corrupt("snow padding offset overflow"))?;
        let gap = bytes
            .get(start..end)
            .ok_or_else(|| corrupt("snow padding out of bounds"))?;
        if gap.iter().any(|&byte| byte != PAD) {
            return Err(corrupt("invalid snow section padding"));
        }
    }
    Ok(())
}

pub fn decode(bytes: &[u8]) -> SnowResult<SnowFrame> {
    let (h, layout) = parse_header(bytes)?;
    if layout.total_len != bytes.len() {
        return Err(corrupt("snow frame length mismatch"));
    }
    let digest = checksum(&bytes[HEADER_SIZE..]);
    if digest.as_bytes().get(..16) != Some(h.checksum.as_slice()) {
        return Err(corrupt("snow frame checksum mismatch"));
    }
    check_padding(bytes, &layout)?;
    let vertex_count =
        usize::try_from(h.vertex_count).map_err(|_| corrupt("snow vertex count overflow"))?;
    let index_count =
        usize::try_from(h.index_count).map_err(|_| corrupt("snow index count overflow"))?;
    let air_count = usize::try_from(h.air_count).map_err(|_| corrupt("snow air count overflow"))?;

    let (positions_result, normals_result) = rayon::join(
        || decode_positions(bytes, &layout, vertex_count),
        || decode_normals(bytes, &layout, vertex_count),
    );
    let (surface, velocities) = rayon::join(
        || decode_surface(bytes, &layout, vertex_count),
        || decode_velocities(bytes, &layout, vertex_count),
    );
    let (indices, air) = rayon::join(
        || decode_indices(bytes, &layout, h.vertex_count, index_count),
        || decode_air(bytes, &layout, air_count),
    );
    let (positions, global_min, global_max) = positions_result?;
    let normals = normals_result?;
    let surface = surface?;
    let velocities = velocities?;
    let indices = indices?;
    let air = air?;
    let stain = if layout.has_stain {
        decode_rgba8_section(bytes, layout.stain, layout.stain_len, vertex_count)?
    } else {
        Vec::new()
    };
    let glaze = if layout.has_glaze {
        let raw = section(bytes, layout.glaze, layout.glaze_len)?;
        if raw.len() != vertex_count {
            return Err(corrupt("glaze section size mismatch"));
        }
        raw.iter().map(|&b| f32::from(b) / 255.0).collect()
    } else {
        Vec::new()
    };
    if vertex_count == 0 {
        for axis in 0..3 {
            if h.min[axis].to_bits() != 0 || h.max[axis].to_bits() != 0 {
                return Err(corrupt("header bounds mismatch"));
            }
        }
    } else {
        for axis in 0..3 {
            if h.min[axis].to_bits() != global_min[axis].to_bits()
                || h.max[axis].to_bits() != global_max[axis].to_bits()
            {
                return Err(corrupt("header bounds mismatch"));
            }
        }
    }

    Ok(SnowFrame {
        frame: h.frame,
        mesh: SnowMesh {
            positions,
            normals,
            indices,
            surface,
            velocities,
            stain,
            glaze,
        },
        air,
    })
}

type DecodedPositions = (Vec<[f32; 3]>, [f32; 3], [f32; 3]);

fn decode_positions(
    bytes: &[u8],
    layout: &Layout,
    vertex_count: usize,
) -> SnowResult<DecodedPositions> {
    let positions_bytes = section(bytes, layout.positions, layout.positions_len)?;
    let mut records = Vec::with_capacity(layout.chunk_count);
    let mut global_min = [f32::INFINITY; 3];
    let mut global_max = [f32::NEG_INFINITY; 3];
    let mut cursor = 0usize;
    for chunk in 0..layout.chunk_count {
        let start = chunk * VERT_CHUNK;
        let count = VERT_CHUNK.min(vertex_count - start);
        let record_len = 24usize
            .checked_add(
                count
                    .checked_mul(6)
                    .ok_or_else(|| corrupt("position chunk size overflow"))?,
            )
            .ok_or_else(|| corrupt("position chunk size overflow"))?;
        let end = cursor
            .checked_add(record_len)
            .ok_or_else(|| corrupt("position chunk offset overflow"))?;
        let record = positions_bytes
            .get(cursor..end)
            .ok_or_else(|| corrupt("truncated position chunk"))?;
        cursor = end;
        let mut bmin = [0f32; 3];
        let mut bmax = [0f32; 3];
        for axis in 0..3 {
            bmin[axis] = read_f32(record, axis * 4)?;
            bmax[axis] = read_f32(record, 12 + axis * 4)?;
            if !bmin[axis].is_finite() || !bmax[axis].is_finite() || bmin[axis] > bmax[axis] {
                return Err(corrupt("invalid position chunk bounds"));
            }
            let extent = bmax[axis] - bmin[axis];
            if !extent.is_finite() {
                return Err(corrupt("non-finite position extent"));
            }
            if bmin[axis] < global_min[axis] {
                global_min[axis] = bmin[axis];
            }
            if bmax[axis] > global_max[axis] {
                global_max[axis] = bmax[axis];
            }
        }
        let (rows, rem) = record[24..].as_chunks::<6>();
        if !rem.is_empty() {
            return Err(corrupt("misaligned position chunk"));
        }
        records.push((rows, bmin, bmax, count));
    }
    if cursor != positions_bytes.len() {
        return Err(corrupt("position section size mismatch"));
    }
    let mut positions = vec![[0f32; 3]; vertex_count];
    if vertex_count > 0 {
        use rayon::prelude::*;
        let results: Vec<SnowResult<()>> = positions
            .par_chunks_mut(VERT_CHUNK)
            .enumerate()
            .map(|(index, out)| {
                let (rows, bmin, bmax, count) = records[index];
                if out.len() != count || rows.len() != count {
                    return Err(corrupt("position chunk size mismatch"));
                }
                let extents = [bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]];
                let scales =
                    extents.map(|extent| if extent > 0.0 { extent / 65535.0 } else { 0.0 });
                for (point, row) in out.iter_mut().zip(rows) {
                    for axis in 0..3 {
                        let q = u16::from_le_bytes([row[axis * 2], row[axis * 2 + 1]]);
                        let value = if extents[axis] > 0.0 {
                            bmin[axis] + f32::from(q) * scales[axis]
                        } else {
                            bmin[axis]
                        };
                        if !value.is_finite() {
                            return Err(corrupt("non-finite position"));
                        }
                        point[axis] = value;
                    }
                }
                Ok(())
            })
            .collect();
        for result in results {
            result?;
        }
    }
    Ok((positions, global_min, global_max))
}

fn decode_normals(bytes: &[u8], layout: &Layout, vertex_count: usize) -> SnowResult<Vec<[f32; 3]>> {
    let normals_bytes = section(bytes, layout.normals, layout.normals_len)?;
    let (rows, rem) = normals_bytes.as_chunks::<4>();
    if !rem.is_empty() || rows.len() != vertex_count {
        return Err(corrupt("normal section size mismatch"));
    }
    if vertex_count == 0 {
        return Ok(Vec::new());
    }
    use rayon::prelude::*;
    let chunk = par_chunk_size(vertex_count);
    let mut normals = vec![[0f32; 3]; vertex_count];
    let results: Vec<SnowResult<()>> = normals
        .par_chunks_mut(chunk)
        .zip(rows.par_chunks(chunk))
        .map(|(out, rows)| {
            for (normal_out, row) in out.iter_mut().zip(rows) {
                let qx = i16::from_le_bytes([row[0], row[1]]);
                let qy = i16::from_le_bytes([row[2], row[3]]);
                let normal = oct_decode(qx, qy);
                if !normal.iter().all(|v| v.is_finite()) {
                    return Err(corrupt("non-finite normal"));
                }
                *normal_out = normal;
            }
            Ok(())
        })
        .collect();
    for result in results {
        result?;
    }
    Ok(normals)
}

fn decode_rgba8_section(
    bytes: &[u8],
    offset: usize,
    len: usize,
    vertex_count: usize,
) -> SnowResult<Vec<[f32; 4]>> {
    let raw_bytes = section(bytes, offset, len)?;
    let (rows, rem) = raw_bytes.as_chunks::<4>();
    if !rem.is_empty() || rows.len() != vertex_count {
        return Err(corrupt("rgba8 section size mismatch"));
    }
    if vertex_count == 0 {
        return Ok(Vec::new());
    }
    use rayon::prelude::*;
    let chunk = par_chunk_size(vertex_count);
    let mut out_vec = vec![[0f32; 4]; vertex_count];
    out_vec
        .par_chunks_mut(chunk)
        .zip(rows.par_chunks(chunk))
        .for_each(|(out, rows)| {
            for (value, row) in out.iter_mut().zip(rows) {
                *value = [
                    f32::from(row[0]) / 255.0,
                    f32::from(row[1]) / 255.0,
                    f32::from(row[2]) / 255.0,
                    f32::from(row[3]) / 255.0,
                ];
            }
        });
    Ok(out_vec)
}

fn decode_surface(bytes: &[u8], layout: &Layout, vertex_count: usize) -> SnowResult<Vec<[f32; 4]>> {
    let surface_bytes = section(bytes, layout.surface, layout.surface_len)?;
    let (rows, rem) = surface_bytes.as_chunks::<4>();
    if !rem.is_empty() || rows.len() != vertex_count {
        return Err(corrupt("surface section size mismatch"));
    }
    if vertex_count == 0 {
        return Ok(Vec::new());
    }
    use rayon::prelude::*;
    let chunk = par_chunk_size(vertex_count);
    let mut surface = vec![[0f32; 4]; vertex_count];
    surface
        .par_chunks_mut(chunk)
        .zip(rows.par_chunks(chunk))
        .for_each(|(out, rows)| {
            for (value, row) in out.iter_mut().zip(rows) {
                *value = [
                    f32::from(row[0]) / 255.0,
                    f32::from(row[1]) / 255.0,
                    f32::from(row[2]) / 255.0,
                    f32::from(row[3]) / 255.0,
                ];
            }
        });
    Ok(surface)
}

fn decode_velocities(
    bytes: &[u8],
    layout: &Layout,
    vertex_count: usize,
) -> SnowResult<Vec<[f32; 3]>> {
    let velocities_bytes = section(bytes, layout.velocities, layout.velocities_len)?;
    let (rows, rem) = velocities_bytes.as_chunks::<6>();
    if !rem.is_empty() || rows.len() != vertex_count {
        return Err(corrupt("velocity section size mismatch"));
    }
    if vertex_count == 0 {
        return Ok(Vec::new());
    }
    use rayon::prelude::*;
    let chunk = par_chunk_size(vertex_count);
    let mut velocities = vec![[0f32; 3]; vertex_count];
    let results: Vec<SnowResult<()>> = velocities
        .par_chunks_mut(chunk)
        .zip(rows.par_chunks(chunk))
        .map(|(out, rows)| {
            for (velocity_out, row) in out.iter_mut().zip(rows) {
                for axis in 0..3 {
                    let half = u16::from_le_bytes([row[axis * 2], row[axis * 2 + 1]]);
                    let value = f16_to_f32(half);
                    if !value.is_finite() {
                        return Err(corrupt("non-finite velocity"));
                    }
                    velocity_out[axis] = value;
                }
            }
            Ok(())
        })
        .collect();
    for result in results {
        result?;
    }
    Ok(velocities)
}

fn decode_indices(
    bytes: &[u8],
    layout: &Layout,
    vertex_count: u32,
    index_count: usize,
) -> SnowResult<Vec<u32>> {
    let indices_bytes = section(bytes, layout.indices, layout.indices_len)?;
    use rayon::prelude::*;
    if layout.packed_indices {
        struct Chunk<'a> {
            base: u32,
            deltas: &'a [u8],
            count: usize,
        }
        let mut chunks = Vec::with_capacity(layout.index_chunks);
        let mut cursor = 0usize;
        let mut start = 0usize;
        while start < index_count {
            let count = (index_count - start).min(INDEX_CHUNK);
            let base = read_u32(indices_bytes, cursor)?;
            cursor = cursor
                .checked_add(4)
                .ok_or_else(|| corrupt("index chunk offset overflow"))?;
            if u64::from(base) >= u64::from(vertex_count) {
                return Err(corrupt("mesh index out of range"));
            }
            let data_len = count
                .checked_mul(2)
                .ok_or_else(|| corrupt("index chunk size overflow"))?;
            let data_end = cursor
                .checked_add(data_len)
                .ok_or_else(|| corrupt("index chunk offset overflow"))?;
            let data = indices_bytes
                .get(cursor..data_end)
                .ok_or_else(|| corrupt("truncated index chunk"))?;
            cursor = data_end;
            if data.len() % 2 != 0 {
                return Err(corrupt("misaligned index chunk"));
            }
            chunks.push(Chunk {
                base,
                deltas: data,
                count,
            });
            start += count;
        }
        if cursor != indices_bytes.len() || chunks.len() != layout.index_chunks {
            return Err(corrupt("index section size mismatch"));
        }
        let mut indices = vec![0u32; index_count];
        let results: Vec<SnowResult<()>> = indices
            .par_chunks_mut(INDEX_CHUNK)
            .zip(chunks.par_iter())
            .map(|(out, chunk)| {
                if out.len() != chunk.count {
                    return Err(corrupt("index chunk size mismatch"));
                }
                let (deltas, rem) = chunk.deltas.as_chunks::<2>();
                if !rem.is_empty() || deltas.len() != out.len() {
                    return Err(corrupt("misaligned index chunk"));
                }
                for (value_out, delta) in out.iter_mut().zip(deltas) {
                    let value = u64::from(chunk.base) + u64::from(u16::from_le_bytes(*delta));
                    if value >= u64::from(vertex_count) {
                        return Err(corrupt("mesh index out of range"));
                    }
                    *value_out = value as u32;
                }
                Ok(())
            })
            .collect();
        for result in results {
            result?;
        }
        Ok(indices)
    } else {
        let (rows, rem) = indices_bytes.as_chunks::<4>();
        if !rem.is_empty() || rows.len() != index_count {
            return Err(corrupt("index section size mismatch"));
        }
        if index_count == 0 {
            return Ok(Vec::new());
        }
        let chunk = par_chunk_size(index_count);
        let mut indices = vec![0u32; index_count];
        let results: Vec<SnowResult<()>> = indices
            .par_chunks_mut(chunk)
            .zip(rows.par_chunks(chunk))
            .map(|(out, rows)| {
                for (value_out, row) in out.iter_mut().zip(rows) {
                    let value = u32::from_le_bytes(*row);
                    if value >= vertex_count {
                        return Err(corrupt("mesh index out of range"));
                    }
                    *value_out = value;
                }
                Ok(())
            })
            .collect();
        for result in results {
            result?;
        }
        Ok(indices)
    }
}

fn decode_air(bytes: &[u8], layout: &Layout, air_count: usize) -> SnowResult<Vec<AirborneSnow>> {
    let air_bytes = section(bytes, layout.air, layout.air_len)?;
    let (rows, rem) = air_bytes.as_chunks::<AIR_RECORD>();
    if !rem.is_empty() || rows.len() != air_count {
        return Err(corrupt("air section size mismatch"));
    }
    use rayon::prelude::*;
    rows.par_iter()
        .map(|row| {
            let position = [read_f32(row, 0)?, read_f32(row, 4)?, read_f32(row, 8)?];
            let radius = f16_to_f32(u16::from_le_bytes([row[12], row[13]]));
            let velocity = [
                f16_to_f32(u16::from_le_bytes([row[14], row[15]])),
                f16_to_f32(u16::from_le_bytes([row[16], row[17]])),
                f16_to_f32(u16::from_le_bytes([row[18], row[19]])),
            ];
            let rotation = quat_decode(read_u32(row, 20)?);
            let kind = u32::from(row[24]);
            let mass = read_f32(row, 25)?;
            let age = f16_to_f32(u16::from_le_bytes([row[29], row[30]]));
            let id = read_u32(row, 31)?;
            let seed = read_u32(row, 35)?;
            if !position.iter().all(|v| v.is_finite())
                || !radius.is_finite()
                || !velocity.iter().all(|v| v.is_finite())
                || !rotation.iter().all(|v| v.is_finite())
                || !mass.is_finite()
                || !age.is_finite()
            {
                return Err(corrupt("non-finite airborne snow record"));
            }
            Ok(AirborneSnow {
                position,
                radius,
                velocity,
                kind,
                rotation,
                mass,
                age,
                id,
                seed,
            })
        })
        .collect::<SnowResult<Vec<AirborneSnow>>>()
}

fn frame_name(frame: u32) -> String {
    format!("snow_{frame:06}.bsnow")
}

fn cleanup_temp(tmp: &Path, primary: SnowError) -> SnowError {
    match fs::remove_file(tmp) {
        Ok(()) => primary,
        Err(error) if error.kind() == ErrorKind::NotFound => primary,
        Err(error) => SnowError::Io(std::io::Error::new(
            error.kind(),
            format!("{primary}; removing {}: {error}", tmp.display()),
        )),
    }
}

fn create_temp(dir: &Path, frame: u32) -> SnowResult<(File, PathBuf)> {
    loop {
        let serial = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp = dir.join(format!(
            ".snow_{frame:06}_{}_{serial}.tmp",
            std::process::id()
        ));
        match OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(file) => return Ok((file, tmp)),
            Err(error) if error.kind() == ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.into()),
        }
    }
}

pub fn write_frame(dir: &Path, frame: &SnowFrame) -> SnowResult<PathBuf> {
    fs::create_dir_all(dir)?;
    let bytes = encode(frame)?;
    let path = dir.join(frame_name(frame.frame));
    let (mut file, tmp) = create_temp(dir, frame.frame)?;
    let written = (|| -> SnowResult<()> {
        // No fsync: the checksum catches a frame a power cut left half written.
        file.write_all(&bytes)?;
        Ok(())
    })();
    if let Err(error) = written {
        drop(file);
        return Err(cleanup_temp(&tmp, error));
    }
    drop(file);
    if let Err(error) = fs::rename(&tmp, &path) {
        return Err(cleanup_temp(&tmp, error.into()));
    }
    Ok(path)
}

pub fn read_frame(dir: &Path, frame: u32) -> SnowResult<SnowFrame> {
    let path = dir.join(frame_name(frame));
    let meta = fs::symlink_metadata(&path)?;
    if !meta.is_file() {
        return Err(SnowError::Io(std::io::Error::new(
            ErrorKind::InvalidInput,
            format!("not a regular .bsnow file: {}", path.display()),
        )));
    }
    let bytes = fs::read(&path)?;
    decode(&bytes)
}

#[derive(Clone)]
enum Failure {
    InvalidGeometry(String),
    Corrupt(String),
    Io(ErrorKind, String),
}

impl Failure {
    fn from_error(error: SnowError) -> Self {
        match error {
            SnowError::InvalidGeometry(msg) => Self::InvalidGeometry(msg),
            SnowError::Corrupt(msg) => Self::Corrupt(msg),
            SnowError::Io(error) => Self::Io(error.kind(), error.to_string()),
            other => Self::Corrupt(other.to_string()),
        }
    }

    fn to_error(&self) -> SnowError {
        match self {
            Self::InvalidGeometry(msg) => SnowError::InvalidGeometry(msg.clone()),
            Self::Corrupt(msg) => SnowError::Corrupt(msg.clone()),
            Self::Io(kind, msg) => SnowError::Io(std::io::Error::new(*kind, msg.clone())),
        }
    }
}

struct Shared {
    failure: Mutex<Option<Failure>>,
}

impl Shared {
    fn get(&self) -> Option<Failure> {
        self.failure
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn set(&self, failure: Failure) {
        let mut slot = self
            .failure
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if slot.is_none() {
            *slot = Some(failure);
        }
    }
}

impl From<&SnowFrame> for SnowFrame {
    fn from(frame: &SnowFrame) -> Self {
        frame.clone()
    }
}

pub struct Writer {
    sender: Option<SyncSender<SnowFrame>>,
    handle: Option<JoinHandle<u32>>,
    shared: Arc<Shared>,
}

impl Writer {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        let dir = dir.into();
        let (sender, receiver) = sync_channel::<SnowFrame>(WRITER_QUEUE);
        let shared = Arc::new(Shared {
            failure: Mutex::new(None),
        });
        let worker_shared = Arc::clone(&shared);
        let spawned = thread::Builder::new()
            .name("bsnow-writer".into())
            .spawn(move || {
                let mut frames = 0u32;
                for frame in receiver {
                    match write_frame(&dir, &frame) {
                        Ok(_) => match frames.checked_add(1) {
                            Some(next) => frames = next,
                            None => {
                                worker_shared
                                    .set(Failure::Corrupt("snow frame counter overflow".into()));
                                break;
                            }
                        },
                        Err(error) => {
                            worker_shared.set(Failure::from_error(error));
                            break;
                        }
                    }
                }
                frames
            });
        match spawned {
            Ok(handle) => Self {
                sender: Some(sender),
                handle: Some(handle),
                shared,
            },
            Err(error) => {
                shared.set(Failure::from_error(SnowError::Io(error)));
                Self {
                    sender: None,
                    handle: None,
                    shared,
                }
            }
        }
    }

    pub fn submit(&mut self, frame: impl Into<SnowFrame>) -> SnowResult<()> {
        let frame = frame.into();
        if let Some(failure) = self.shared.get() {
            return Err(failure.to_error());
        }
        let Some(sender) = self.sender.as_ref() else {
            return Err(SnowError::Corrupt("snow writer is not running".into()));
        };
        match sender.send(frame) {
            Ok(()) => Ok(()),
            Err(_) => match self.shared.get() {
                Some(failure) => Err(failure.to_error()),
                None => Err(SnowError::Corrupt(
                    "snow writer stopped without an error".into(),
                )),
            },
        }
    }

    pub fn finish(mut self) -> SnowResult<u32> {
        self.sender.take();
        let joined = match self.handle.take() {
            Some(handle) => match handle.join() {
                Ok(frames) => Ok(frames),
                Err(_) => Err(SnowError::Corrupt("snow writer thread panicked".into())),
            },
            None => Ok(0),
        };
        if let Some(failure) = self.shared.get() {
            return Err(failure.to_error());
        }
        joined
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        self.sender.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AirKind;
    use std::time::Instant;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = (self.0 >> 40) as u32;
            (bits as f32) / ((1u32 << 24) as f32) - 0.5
        }

        fn unit(&mut self) -> f32 {
            self.next() * 2.0 + 0.5
        }
    }

    fn norm(v: [f32; 3]) -> [f32; 3] {
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / len, v[1] / len, v[2] / len]
    }

    fn small_frame(frame: u32) -> SnowFrame {
        let mut rng = Rng(7);
        let vertex_count = 40_000usize;
        let mut mesh = SnowMesh::default();
        for i in 0..vertex_count {
            let p = [
                i as f32 * 0.013 + rng.next(),
                (i % 113) as f32 * 0.07 + rng.next(),
                (i % 97) as f32 * -0.03 + rng.next(),
            ];
            mesh.positions.push(p);
            mesh.normals.push(norm([
                rng.next(),
                rng.next(),
                if i % 3 == 0 { -rng.unit() } else { rng.unit() },
            ]));
            mesh.surface.push([
                rng.unit().clamp(0.0, 1.0),
                rng.unit().clamp(0.0, 1.0),
                rng.unit().clamp(0.0, 1.0),
                rng.unit().clamp(0.0, 1.0),
            ]);
            mesh.velocities
                .push([rng.next() * 80.0, rng.next() * 80.0, rng.next() * 80.0]);
        }
        mesh.normals[0] = [0.0, 0.0, 1.0];
        mesh.normals[1] = [0.0, 0.0, -1.0];
        mesh.normals[2] = [1.0, 0.0, 0.0];
        let mut indices = Vec::with_capacity(60_000 * 3);
        for i in 0..60_000u32 {
            let base = (i * 3) % (vertex_count as u32 - 3);
            indices.extend_from_slice(&[base, base + 1, base + 2]);
        }
        mesh.indices = indices;
        let mut air = Vec::with_capacity(64);
        for i in 0..64u32 {
            let quat = norm4([rng.next(), rng.next(), rng.next(), rng.unit()]);
            air.push(AirborneSnow {
                position: [rng.next() * 20.0, rng.next() * 20.0, rng.next() * 20.0],
                radius: rng.unit() * 2.0,
                velocity: [rng.next() * 30.0, rng.next() * 30.0, rng.next() * 30.0],
                kind: i % 5,
                rotation: quat,
                mass: 0.001 + rng.unit() * 3.0,
                age: rng.unit() * 50.0,
                id: 1000 + i,
                seed: i.wrapping_mul(2654435761),
            });
        }
        SnowFrame { frame, mesh, air }
    }

    fn norm4(v: [f32; 4]) -> [f32; 4] {
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).sqrt();
        [v[0] / len, v[1] / len, v[2] / len, v[3] / len]
    }

    fn half_close(got: f32, want: f32) -> bool {
        let tolerance = want.abs() * 0.001 + 1e-5;
        (got - want).abs() <= tolerance
    }

    #[test]
    fn round_trip_error_bounds() {
        let original = small_frame(42);
        let bytes = encode(&original).unwrap();
        let h = header(&bytes).unwrap();
        assert_eq!(h.version, VERSION);
        assert_eq!(h.frame, 42);
        assert_eq!(h.vertex_count, original.mesh.positions.len() as u32);
        assert_eq!(h.index_count, original.mesh.indices.len() as u32);
        assert_eq!(h.air_count, original.air.len() as u32);
        assert_eq!(h.chunk_count, 3);
        assert_eq!(h.positions % 16, 0);
        assert_eq!(h.normals % 16, 0);
        assert_eq!(h.surface % 16, 0);
        assert_eq!(h.velocities % 16, 0);
        assert_eq!(h.indices % 16, 0);
        assert_eq!(h.air % 16, 0);
        assert_eq!(h.flags & FLAG_INDEX_PACKED, FLAG_INDEX_PACKED);
        let digest = blake3::hash(&bytes[HEADER_SIZE..]);
        assert_eq!(&digest.as_bytes()[..16], &h.checksum);
        let decoded = decode(&bytes).unwrap();
        assert_eq!(decoded.frame, original.frame);
        assert_eq!(decoded.mesh.indices, original.mesh.indices);
        assert_eq!(decoded.air.len(), original.air.len());

        let vertex_count = original.mesh.positions.len();
        for chunk in 0..h.chunk_count as usize {
            let start = chunk * VERT_CHUNK;
            let end = (start + VERT_CHUNK).min(vertex_count);
            let mut min = [f32::INFINITY; 3];
            let mut max = [f32::NEG_INFINITY; 3];
            for point in &original.mesh.positions[start..end] {
                for axis in 0..3 {
                    min[axis] = min[axis].min(point[axis]);
                    max[axis] = max[axis].max(point[axis]);
                }
            }
            for i in start..end {
                for axis in 0..3 {
                    let extent = max[axis] - min[axis];
                    let bound = extent / 65535.0 + extent * 1e-6 + 1e-8;
                    let error =
                        (decoded.mesh.positions[i][axis] - original.mesh.positions[i][axis]).abs();
                    assert!(error <= bound, "position error {error} > {bound}");
                }
            }
        }
        for i in 0..vertex_count {
            let n = decoded.mesh.normals[i];
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-5);
            let dot = n[0] * original.mesh.normals[i][0]
                + n[1] * original.mesh.normals[i][1]
                + n[2] * original.mesh.normals[i][2];
            assert!(dot > 0.9999, "normal dot {dot}");
            for channel in 0..4 {
                let error =
                    (decoded.mesh.surface[i][channel] - original.mesh.surface[i][channel]).abs();
                assert!(error <= 1.0 / 510.0 + 1e-6);
            }
            for axis in 0..3 {
                assert!(half_close(
                    decoded.mesh.velocities[i][axis],
                    original.mesh.velocities[i][axis]
                ));
            }
        }
        for (got, want) in decoded.air.iter().zip(&original.air) {
            assert_eq!(got.position, want.position);
            assert_eq!(got.mass, want.mass);
            assert_eq!(got.kind, want.kind);
            assert_eq!(got.id, want.id);
            assert_eq!(got.seed, want.seed);
            assert!(half_close(got.radius, want.radius));
            assert!(half_close(got.age, want.age));
            for axis in 0..3 {
                assert!(half_close(got.velocity[axis], want.velocity[axis]));
            }
            let dot = got.rotation[0] * want.rotation[0]
                + got.rotation[1] * want.rotation[1]
                + got.rotation[2] * want.rotation[2]
                + got.rotation[3] * want.rotation[3];
            assert!(dot.abs() > 0.999, "quaternion dot {dot}");
            let len = (got.rotation[0] * got.rotation[0]
                + got.rotation[1] * got.rotation[1]
                + got.rotation[2] * got.rotation[2]
                + got.rotation[3] * got.rotation[3])
                .sqrt();
            assert!((len - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn empty_mesh_and_air() {
        let empty = SnowFrame {
            frame: 7,
            ..SnowFrame::default()
        };
        let bytes = encode(&empty).unwrap();
        assert_eq!(bytes.len(), HEADER_SIZE);
        let h = header(&bytes).unwrap();
        assert_eq!(h.frame, 7);
        assert_eq!(h.vertex_count, 0);
        assert_eq!(h.index_count, 0);
        assert_eq!(h.air_count, 0);
        assert_eq!(h.chunk_count, 0);
        assert_eq!(h.positions, HEADER_SIZE as u64);
        assert_eq!(h.air, HEADER_SIZE as u64);
        let decoded = decode(&bytes).unwrap();
        assert_eq!(decoded.frame, 7);
        assert!(decoded.mesh.positions.is_empty());
        assert!(decoded.mesh.normals.is_empty());
        assert!(decoded.mesh.indices.is_empty());
        assert!(decoded.mesh.surface.is_empty());
        assert!(decoded.mesh.velocities.is_empty());
        assert!(decoded.air.is_empty());

        let air_only = SnowFrame {
            frame: 8,
            mesh: SnowMesh::default(),
            air: vec![AirborneSnow {
                position: [1.0, 2.0, 3.0],
                radius: 0.25,
                velocity: [-1.0, 0.0, 2.0],
                kind: AirKind::Powder as u32,
                rotation: [0.0, 0.0, 0.0, 1.0],
                mass: 2.0,
                age: 4.0,
                id: 9,
                seed: 10,
            }],
        };
        let bytes = encode(&air_only).unwrap();
        assert_eq!(bytes.len(), HEADER_SIZE + AIR_RECORD);
        let decoded = decode(&bytes).unwrap();
        assert_eq!(decoded.air.len(), 1);
        assert_eq!(decoded.air[0].id, 9);
        assert_eq!(decoded.air[0].position, [1.0, 2.0, 3.0]);
    }

    #[test]
    fn half_conversion() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-2.0), 0xc000);
        assert_eq!(f32_to_f16(0.5), 0x3800);
        assert_eq!(f32_to_f16(65504.0), 0x7bff);
        assert_eq!(f32_to_f16(1e9), 0x7bff);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
        assert_eq!(f16_to_f32(0x03ff), 1023.0 * 2.0f32.powi(-24));
    }

    #[test]
    fn truncation_at_every_97th_byte() {
        let frame = small_frame(3);
        let bytes = encode(&frame).unwrap();
        assert!(decode(&bytes).is_ok());
        for cut in (0..bytes.len()).step_by(97) {
            assert!(decode(&bytes[..cut]).is_err(), "accepted cut {cut}");
        }
        for cut in [HEADER_SIZE - 1, HEADER_SIZE, bytes.len() - 1] {
            assert!(decode(&bytes[..cut]).is_err(), "accepted cut {cut}");
        }
    }

    #[test]
    fn bit_flips_rejected() {
        let mut frame = SnowFrame {
            frame: 5,
            mesh: SnowMesh {
                positions: vec![
                    [0.0, 0.0, 0.0],
                    [1.0, 2.0, 3.0],
                    [4.0, 5.0, 6.0],
                    [7.0, 8.0, 9.0],
                ],
                normals: vec![
                    [0.0, 0.0, 1.0],
                    [0.0, 0.0, -1.0],
                    [1.0, 0.0, 0.0],
                    [-0.3, 0.4, -0.5],
                ],
                indices: vec![0, 1, 2, 1, 2, 3],
                surface: vec![
                    [0.0, 0.5, 1.0, 0.25],
                    [0.1, 0.2, 0.3, 0.4],
                    [0.5, 0.6, 0.7, 0.8],
                    [0.9, 0.8, 0.7, 0.6],
                ],
                velocities: vec![
                    [0.0, 0.0, 0.0],
                    [1.0, -2.0, 3.0],
                    [0.5, 0.25, -0.125],
                    [10.0, 20.0, 30.0],
                ],
                stain: Vec::new(),
                glaze: Vec::new(),
            },
            air: vec![AirborneSnow {
                position: [1.0, 2.0, 3.0],
                radius: 0.5,
                velocity: [1.0, 0.0, -1.0],
                kind: 2,
                rotation: [0.0, 0.0, 0.0, 1.0],
                mass: 1.0,
                age: 0.75,
                id: 42,
                seed: 99,
            }],
        };
        frame.mesh.normals[1] = norm([0.0, 0.0, -1.0]);
        let bytes = encode(&frame).unwrap();
        assert!(decode(&bytes).is_ok());
        for index in 0..bytes.len() {
            for bit in 0..8 {
                let mut flipped = bytes.clone();
                flipped[index] ^= 1 << bit;
                assert!(
                    decode(&flipped).is_err(),
                    "accepted flip at byte {index} bit {bit}"
                );
            }
        }
    }

    #[test]
    fn writer_error_propagation() {
        let dir = tempfile::tempdir().unwrap();
        let blocker = dir.path().join("blocker");
        fs::write(&blocker, b"x").unwrap();
        let bad_dir = blocker.join("frames");
        let frame = SnowFrame {
            frame: 1,
            ..SnowFrame::default()
        };
        let mut writer = Writer::new(&bad_dir);
        let mut reported = None;
        for i in 0..16u32 {
            let mut next = frame.clone();
            next.frame = i;
            if let Err(error) = writer.submit(next) {
                reported = Some(error);
                break;
            }
        }
        if reported.is_none() {
            reported = writer.finish().err();
        }
        assert!(reported.is_some());

        let mut writer = Writer::new(&bad_dir);
        writer.submit(frame).unwrap();
        assert!(writer.finish().is_err());
    }

    #[test]
    fn writer_finish_and_read() {
        let dir = tempfile::tempdir().unwrap();
        let mut writer = Writer::new(dir.path());
        for i in 0..6u32 {
            let mut frame = small_frame(i);
            frame.mesh.positions.truncate(400);
            frame.mesh.normals.truncate(400);
            frame.mesh.surface.truncate(400);
            frame.mesh.velocities.truncate(400);
            frame.mesh.indices.retain(|&index| index < 400);
            writer.submit(frame).unwrap();
        }
        assert_eq!(writer.finish().unwrap(), 6);
        for i in 0..6u32 {
            let frame = read_frame(dir.path(), i).unwrap();
            assert_eq!(frame.frame, i);
            assert_eq!(frame.mesh.positions.len(), 400);
        }
        assert!(dir.path().join("snow_000000.bsnow").is_file());
        let path = write_frame(dir.path(), &small_frame(123)).unwrap();
        assert_eq!(path.file_name().unwrap(), "snow_000123.bsnow");
        assert_eq!(read_frame(dir.path(), 123).unwrap().frame, 123);
    }

    #[test]
    fn speed_print_1_5m_vertices_3m_triangles() {
        let vertex_count = 1_500_000usize;
        let mut positions = Vec::with_capacity(vertex_count);
        let mut normals = Vec::with_capacity(vertex_count);
        let mut surface = Vec::with_capacity(vertex_count);
        let mut velocities = Vec::with_capacity(vertex_count);
        for i in 0..vertex_count {
            let x = (i % 1500) as f32 * 0.01;
            let y = (i / 1500) as f32 * 0.01;
            let z = ((i * 37) % 1000) as f32 * 0.002;
            positions.push([x, y, z]);
            normals.push(norm([x * 0.01, y * 0.01, 1.0]));
            surface.push([
                (i % 255) as f32 / 255.0,
                (i % 127) as f32 / 127.0,
                (i % 63) as f32 / 63.0,
                (i % 31) as f32 / 31.0,
            ]);
            velocities.push([
                (i % 17) as f32 * 0.1,
                (i % 19) as f32 * -0.1,
                (i % 23) as f32 * 0.05,
            ]);
        }
        let mut indices = Vec::with_capacity(9_000_000);
        for triangle in 0..3_000_000u32 {
            let base = (triangle * 3) % 60_000;
            indices.extend_from_slice(&[base, base + 1, base + 2]);
        }
        let frame = SnowFrame {
            frame: 0,
            mesh: SnowMesh {
                positions,
                normals,
                indices,
                surface,
                velocities,
                stain: Vec::new(),
                glaze: Vec::new(),
            },
            air: Vec::new(),
        };
        let start = Instant::now();
        let bytes = encode(&frame).unwrap();
        let encode_time = start.elapsed();
        let speed = bytes.len() as f64 / encode_time.as_secs_f64() / 1e9;
        let start = Instant::now();
        let decoded = decode(&bytes).unwrap();
        let decode_time = start.elapsed();
        println!(
            "bsnow 1.5M vertices / 3M triangles: {} bytes, encode {:?} ({:.2} GB/s), decode {:?} ({:.2} GB/s)",
            bytes.len(),
            encode_time,
            speed,
            decode_time,
            bytes.len() as f64 / decode_time.as_secs_f64() / 1e9
        );
        assert_eq!(decoded.mesh.positions.len(), vertex_count);
        assert_eq!(decoded.mesh.indices.len(), 9_000_000);
    }
}
