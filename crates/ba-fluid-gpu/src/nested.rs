//! Nested coarse-to-fine fluid coupling and the versioned `BNST` binary format.
//!
//! A coarse run exports one snapshot per frame as packed little-endian records;
//! a fine child run reads the parent snapshot, relaxes particles in the
//! boundary band toward the coarse world velocity and seeds cells that the
//! coarse stream indicates should be occupied more densely. No JSON, no
//! arbitrary limits: every length is derived from the header with checked
//! arithmetic and verified against a BLAKE3 checksum. `BNST` v1 records are
//! read verbatim for backward compatibility; v2 adds independently compressed
//! index, velocity, and occupancy chunks.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::codec;
use crate::error::{FluidError, FluidResult};
use crate::transform::DomainTransform;
use crate::types::GpuParticle;

/// Magic bytes at offset 0 of every `BNST` file.
pub const BNST_MAGIC: [u8; 4] = *b"BNST";
/// Original packed `BNST` v1 container version.
pub const BNST_VERSION_V1: u32 = 1;
/// Compressed `BNST` v2 container version.
pub const BNST_VERSION_V2: u32 = 2;
/// Container version written by default.
pub const BNST_VERSION: u32 = BNST_VERSION_V2;
/// Bytes of header preceding the payload checksum.
pub const BNST_HEADER_PREFIX_LEN: usize = 92;
/// Size of the BLAKE3 checksum field.
pub const BNST_CHECKSUM_LEN: usize = 32;
/// Total fixed header length (prefix + checksum).
pub const BNST_HEADER_LEN: usize = BNST_HEADER_PREFIX_LEN + BNST_CHECKSUM_LEN;
/// Bytes per coarse cell record: `ijk` (12) + world velocity (12) + occupancy (4).
pub const BNST_CELL_STRIDE: usize = 28;

/// Allowed slack above 1.0 for occupancy read from disk; values in
/// `(1.0, 1.0 + 1e-4]` are clamped to 1.0.
const OCCUPANCY_EPS: f32 = 1.0e-4;

const IDX_MODE_MASK: u32 = 0b11;
const IDX_LINEAR_U32: u32 = 0;
const IDX_LINEAR_U64: u32 = 1;
const IDX_IJK_U32: u32 = 2;
const IDX_MODE_INVALID: u32 = 3;
const FLAG_VEL_F16: u32 = 1 << 2;
const OCC_SHIFT: u32 = 3;
const OCC_MODE_MASK: u32 = 0b11 << OCC_SHIFT;
const OCC_MODE_F32: u32 = 0;
const OCC_MODE_PALETTE_U8: u32 = 1;
const OCC_MODE_QUANT_U8: u32 = 2;
const OCC_MODE_INVALID: u32 = 3;
const KNOWN_FLAGS: u32 = 0b1_1111;

/// Compression mode for `BNST` v2 coarse nested-domain snapshots.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum BnstCompression {
    /// Bit-exact `f32` velocities and exact occupancy (via `u8` palette when
    /// at most 256 distinct values exist, otherwise lossless `f32`).
    #[default]
    Lossless,
    /// `f16` velocities (falling back to `f32` if any `|v| > 65504`) and
    /// `u8` occupancy (exact palette when at most 256 distinct values exist,
    /// otherwise `u8 / 255.0`).
    Compact,
}

/// One coarse grid cell sample: world-space velocity and fluid occupancy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoarseCell {
    /// Grid coordinate `(i, j, k)` within the coarse domain.
    pub ijk: [u32; 3],
    /// Mean particle velocity in world space (m/s).
    pub vel_world: [f32; 3],
    /// Fluid occupancy in `[0, 1]`.
    pub occupancy: f32,
}

/// One complete coarse frame ready to be written as `BNST` v1.
#[derive(Debug, Clone, PartialEq)]
pub struct CoarseSnapshot {
    /// Simulation frame index.
    pub frame: u32,
    /// Simulation time (s).
    pub time_s: f64,
    /// Frame or step duration (s).
    pub dt: f32,
    /// Coarse voxel size (m).
    pub dx: f32,
    /// Grid dimensions `[nx, ny, nz]`.
    pub dims: [u32; 3],
    /// Local-space minimum corner of the coarse domain (m).
    pub local_min: [f32; 3],
    /// Transform mapping coarse local space to world space.
    pub transform: DomainTransform,
    /// Sparse occupied cells.
    pub cells: Vec<CoarseCell>,
}

/// Indexed coarse field for spatial sampling and coarse-to-fine coupling.
#[derive(Debug, Clone)]
pub struct CoarseField {
    /// Simulation frame index this field was built from.
    pub frame: u32,
    /// Simulation time (s).
    pub time_s: f64,
    /// Frame or step duration (s).
    pub dt: f32,
    /// Coarse voxel size (m).
    pub dx: f32,
    /// Grid dimensions `[nx, ny, nz]`.
    pub dims: [u32; 3],
    /// Local-space minimum corner (m).
    pub local_min: [f32; 3],
    /// Coarse local-to-world transform.
    pub transform: DomainTransform,
    /// Occupied cells indexed by `[i, j, k]`, storing `(vel_world, occupancy)`.
    pub cells: HashMap<[u32; 3], ([f32; 3], f32)>,
}

impl CoarseField {
    /// Index a snapshot's sparse cells for fast lookup and interpolation.
    pub fn from_snapshot(snap: &CoarseSnapshot) -> Self {
        let mut cells = HashMap::with_capacity(snap.cells.len());
        for cell in &snap.cells {
            cells.insert(cell.ijk, (cell.vel_world, cell.occupancy));
        }
        Self {
            frame: snap.frame,
            time_s: snap.time_s,
            dt: snap.dt,
            dx: snap.dx,
            dims: snap.dims,
            local_min: snap.local_min,
            transform: snap.transform,
            cells,
        }
    }

    /// Trilinearly sample occupancy and occupancy-weighted world velocity at a
    /// world-space point. Sample values live at cell centers `(i + 0.5)`.
    pub fn sample_world(&self, pos_world: [f32; 3]) -> ([f32; 3], f32) {
        let local = self.transform.point_world_to_local(pos_world);
        if local.iter().any(|v| !v.is_finite()) || self.dx <= 0.0 {
            return ([0.0; 3], 0.0);
        }
        let mut base = [0i64; 3];
        let mut frac = [0.0f32; 3];
        for axis in 0..3 {
            let g = (local[axis] - self.local_min[axis]) / self.dx - 0.5;
            if !g.is_finite() {
                return ([0.0; 3], 0.0);
            }
            let f = g.floor();
            base[axis] = f as i64;
            frac[axis] = g - f;
        }
        let mut sum_occ = 0.0f32;
        let mut sum_vel = [0.0f32; 3];
        for dz in 0..2 {
            let wz = if dz == 0 { 1.0 - frac[2] } else { frac[2] };
            let k = base[2] + dz as i64;
            if k < 0 || k >= self.dims[2] as i64 {
                continue;
            }
            for dy in 0..2 {
                let wy = if dy == 0 { 1.0 - frac[1] } else { frac[1] };
                let j = base[1] + dy as i64;
                if j < 0 || j >= self.dims[1] as i64 {
                    continue;
                }
                for dx in 0..2 {
                    let wx = if dx == 0 { 1.0 - frac[0] } else { frac[0] };
                    let i = base[0] + dx as i64;
                    if i < 0 || i >= self.dims[0] as i64 {
                        continue;
                    }
                    let w = wx * wy * wz;
                    if w == 0.0 {
                        continue;
                    }
                    let key = [i as u32, j as u32, k as u32];
                    if let Some(&(vel, occ)) = self.cells.get(&key) {
                        let weighted = occ * w;
                        sum_occ += weighted;
                        for axis in 0..3 {
                            sum_vel[axis] += vel[axis] * weighted;
                        }
                    }
                }
            }
        }
        if sum_occ > 0.0 {
            let inv = 1.0 / sum_occ;
            (
                [sum_vel[0] * inv, sum_vel[1] * inv, sum_vel[2] * inv],
                sum_occ.clamp(0.0, 1.0),
            )
        } else {
            ([0.0; 3], 0.0)
        }
    }

    /// Sample two coarse fields at the same world point and blend with `alpha`.
    pub fn sample_interpolated(
        a: &CoarseField,
        b: &CoarseField,
        alpha: f32,
        pos_world: [f32; 3],
    ) -> ([f32; 3], f32) {
        let alpha = if alpha.is_finite() {
            alpha.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let (va, oa) = a.sample_world(pos_world);
        let (vb, ob) = b.sample_world(pos_world);
        let lerp = |x: f32, y: f32| x + (y - x) * alpha;
        (
            [lerp(va[0], vb[0]), lerp(va[1], vb[1]), lerp(va[2], vb[2])],
            lerp(oa, ob).clamp(0.0, 1.0),
        )
    }
}

/// Canonical file name for a coarse snapshot frame.
pub fn snapshot_filename(frame: u32) -> String {
    format!("nested_{frame:04}.bnst")
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_f32(out: &mut Vec<u8>, value: f32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_f64(out: &mut Vec<u8>, value: f64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn read_u32(bytes: &[u8], offset: usize) -> FluidResult<u32> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| FluidError::InvalidGeometry("BNST header offset overflow".into()))?;
    let slice = bytes.get(offset..end).ok_or_else(|| {
        FluidError::InvalidGeometry(format!("BNST header truncated at byte {offset}"))
    })?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64(bytes: &[u8], offset: usize) -> FluidResult<u64> {
    let end = offset
        .checked_add(8)
        .ok_or_else(|| FluidError::InvalidGeometry("BNST header offset overflow".into()))?;
    let slice = bytes.get(offset..end).ok_or_else(|| {
        FluidError::InvalidGeometry(format!("BNST header truncated at byte {offset}"))
    })?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn read_f32(bytes: &[u8], offset: usize) -> FluidResult<f32> {
    Ok(f32::from_bits(read_u32(bytes, offset)?))
}

fn read_f64(bytes: &[u8], offset: usize) -> FluidResult<f64> {
    Ok(f64::from_bits(read_u64(bytes, offset)?))
}

#[allow(clippy::too_many_arguments)]
fn validate_header(
    frame: u32,
    time_s: f64,
    dt: f32,
    dx: f32,
    dims: [u32; 3],
    local_min: [f32; 3],
    transform: &DomainTransform,
) -> FluidResult<()> {
    if !dx.is_finite() || dx <= 0.0 {
        return Err(FluidError::InvalidGeometry(format!(
            "BNST frame {frame} has invalid dx {dx} (must be finite and > 0)"
        )));
    }
    if !dt.is_finite() {
        return Err(FluidError::InvalidGeometry(format!(
            "BNST frame {frame} has non-finite dt {dt}"
        )));
    }
    if !time_s.is_finite() {
        return Err(FluidError::InvalidGeometry(format!(
            "BNST frame {frame} has non-finite time_s {time_s}"
        )));
    }
    if dims.contains(&0) {
        return Err(FluidError::InvalidGeometry(format!(
            "BNST frame {frame} has zero grid dimension {dims:?}"
        )));
    }
    if local_min.iter().any(|v| !v.is_finite()) {
        return Err(FluidError::InvalidGeometry(format!(
            "BNST frame {frame} has non-finite local_min {local_min:?}"
        )));
    }
    transform.validate().map_err(|e| {
        FluidError::InvalidGeometry(format!("BNST frame {frame} has invalid transform: {e}"))
    })?;
    Ok(())
}

fn validate_snapshot(snap: &CoarseSnapshot) -> FluidResult<()> {
    validate_header(
        snap.frame,
        snap.time_s,
        snap.dt,
        snap.dx,
        snap.dims,
        snap.local_min,
        &snap.transform,
    )?;
    for (index, cell) in snap.cells.iter().enumerate() {
        validate_cell(snap.frame, index, cell, snap.dims)?;
    }
    Ok(())
}

fn validate_cell(frame: u32, index: usize, cell: &CoarseCell, dims: [u32; 3]) -> FluidResult<()> {
    for axis in 0..3 {
        if cell.ijk[axis] >= dims[axis] {
            return Err(FluidError::InvalidGeometry(format!(
                "BNST frame {frame} cell {index} ijk {:?} is out of bounds for dims {dims:?}",
                cell.ijk
            )));
        }
    }
    if cell.vel_world.iter().any(|v| !v.is_finite()) {
        return Err(FluidError::InvalidGeometry(format!(
            "BNST frame {frame} cell {index} has non-finite velocity {:?}",
            cell.vel_world
        )));
    }
    if !cell.occupancy.is_finite() {
        return Err(FluidError::InvalidGeometry(format!(
            "BNST frame {frame} cell {index} has non-finite occupancy {}",
            cell.occupancy
        )));
    }
    if cell.occupancy < 0.0 || cell.occupancy > 1.0 + OCCUPANCY_EPS {
        return Err(FluidError::InvalidGeometry(format!(
            "BNST frame {frame} cell {index} occupancy {} is outside [0, 1]",
            cell.occupancy
        )));
    }
    Ok(())
}

/// Serialize one coarse snapshot into `BNST` v1 bytes with a BLAKE3 checksum.
pub fn write_bnst_v1_bytes(snap: &CoarseSnapshot) -> FluidResult<Vec<u8>> {
    validate_snapshot(snap)?;
    let cell_count = snap.cells.len() as u64;
    let payload_len = snap
        .cells
        .len()
        .checked_mul(BNST_CELL_STRIDE)
        .ok_or_else(|| FluidError::InvalidGeometry("BNST payload size overflows usize".into()))?;
    let total = BNST_HEADER_LEN
        .checked_add(payload_len)
        .ok_or_else(|| FluidError::InvalidGeometry("BNST frame size overflows usize".into()))?;

    let mut out: Vec<u8> = Vec::with_capacity(total);
    out.extend_from_slice(&BNST_MAGIC);
    push_u32(&mut out, BNST_VERSION_V1);
    push_u32(&mut out, 0);
    push_u32(&mut out, snap.frame);
    push_f64(&mut out, snap.time_s);
    push_f32(&mut out, snap.dt);
    push_f32(&mut out, snap.dx);
    for d in snap.dims {
        push_u32(&mut out, d);
    }
    for v in snap.local_min {
        push_f32(&mut out, v);
    }
    out.extend_from_slice(&snap.transform.to_le_bytes());
    push_u64(&mut out, cell_count);
    debug_assert_eq!(out.len(), BNST_HEADER_PREFIX_LEN);
    out.resize(BNST_HEADER_LEN, 0);

    let payload_start = out.len();
    for cell in &snap.cells {
        for c in cell.ijk {
            push_u32(&mut out, c);
        }
        for v in cell.vel_world {
            push_f32(&mut out, v);
        }
        push_f32(&mut out, cell.occupancy.clamp(0.0, 1.0));
    }
    let checksum = {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&out[..BNST_HEADER_PREFIX_LEN]);
        hasher.update(&out[payload_start..]);
        *hasher.finalize().as_bytes()
    };
    out[BNST_HEADER_PREFIX_LEN..BNST_HEADER_LEN].copy_from_slice(&checksum);
    debug_assert_eq!(out.len(), total);
    Ok(out)
}

fn write_header_prefix(out: &mut Vec<u8>, snap: &CoarseSnapshot, version: u32, flags: u32) {
    out.extend_from_slice(&BNST_MAGIC);
    push_u32(out, version);
    push_u32(out, flags);
    push_u32(out, snap.frame);
    push_f64(out, snap.time_s);
    push_f32(out, snap.dt);
    push_f32(out, snap.dx);
    for d in snap.dims {
        push_u32(out, d);
    }
    for v in snap.local_min {
        push_f32(out, v);
    }
    out.extend_from_slice(&snap.transform.to_le_bytes());
    push_u64(out, snap.cells.len() as u64);
    debug_assert_eq!(out.len(), BNST_HEADER_PREFIX_LEN);
}

/// Serialize one coarse snapshot into compressed `BNST` v2 bytes with a
/// BLAKE3 checksum.
pub fn write_bnst_v2_bytes(
    snap: &CoarseSnapshot,
    compression: BnstCompression,
) -> FluidResult<Vec<u8>> {
    validate_snapshot(snap)?;
    let n = snap.cells.len();
    if n == 0 {
        let mut out = codec::try_vec_with_capacity::<u8>(BNST_HEADER_LEN, "BNST v2 bytes")?;
        write_header_prefix(&mut out, snap, BNST_VERSION_V2, 0);
        out.resize(BNST_HEADER_LEN, 0);
        let checksum = codec::checksum_split(&out[..BNST_HEADER_PREFIX_LEN], &[]);
        out[BNST_HEADER_PREFIX_LEN..BNST_HEADER_LEN].copy_from_slice(&checksum);
        return Ok(out);
    }

    let dims = snap.dims;
    let total_cells: u128 = u128::from(dims[0]) * u128::from(dims[1]) * u128::from(dims[2]);
    let max_linear = total_cells - 1;
    let mut raw_chunks: Vec<Vec<u8>> = Vec::with_capacity(7);
    let idx_mode;
    if max_linear <= u128::from(u32::MAX) {
        idx_mode = IDX_LINEAR_U32;
        let mut values = codec::try_vec_with_capacity::<u32>(n, "BNST v2 linear indices")?;
        let nx = u64::from(dims[0]);
        let ny = u64::from(dims[1]);
        for cell in &snap.cells {
            let lin = u64::from(cell.ijk[0])
                + nx * (u64::from(cell.ijk[1]) + ny * u64::from(cell.ijk[2]));
            values.push(lin as u32);
        }
        raw_chunks.push(codec::encode_u32_delta_shuf(&values));
    } else if max_linear <= u128::from(u64::MAX) {
        idx_mode = IDX_LINEAR_U64;
        let mut values = codec::try_vec_with_capacity::<u64>(n, "BNST v2 linear indices")?;
        let nx = u128::from(dims[0]);
        let ny = u128::from(dims[1]);
        for cell in &snap.cells {
            let lin = u128::from(cell.ijk[0])
                + nx * (u128::from(cell.ijk[1]) + ny * u128::from(cell.ijk[2]));
            values.push(lin as u64);
        }
        raw_chunks.push(codec::encode_u64_delta_shuf(&values));
    } else {
        idx_mode = IDX_IJK_U32;
        let mut coords_i = codec::try_vec_with_capacity::<u32>(n, "BNST v2 index i")?;
        let mut coords_j = codec::try_vec_with_capacity::<u32>(n, "BNST v2 index j")?;
        let mut coords_k = codec::try_vec_with_capacity::<u32>(n, "BNST v2 index k")?;
        for cell in &snap.cells {
            coords_i.push(cell.ijk[0]);
            coords_j.push(cell.ijk[1]);
            coords_k.push(cell.ijk[2]);
        }
        raw_chunks.push(codec::encode_u32_delta_shuf(&coords_i));
        raw_chunks.push(codec::encode_u32_delta_shuf(&coords_j));
        raw_chunks.push(codec::encode_u32_delta_shuf(&coords_k));
    }

    let mut flags = idx_mode;
    let mut vel_chunks: Vec<Vec<u8>> = Vec::with_capacity(3);
    let mut used_f16 = false;
    if compression == BnstCompression::Compact {
        let mut f16_chunks: Vec<Vec<u8>> = Vec::with_capacity(3);
        let mut all_f16 = true;
        for axis in 0..3 {
            match codec::try_encode_f16_xor_shuf_iter(
                n,
                snap.cells.iter().map(|cell| cell.vel_world[axis]),
            ) {
                Some(chunk) => f16_chunks.push(chunk),
                None => {
                    all_f16 = false;
                    break;
                }
            }
        }
        if all_f16 {
            flags |= FLAG_VEL_F16;
            used_f16 = true;
            vel_chunks = f16_chunks;
        }
    }
    if !used_f16 {
        for axis in 0..3 {
            vel_chunks.push(codec::encode_f32_xor_shuf_iter(
                n,
                snap.cells.iter().map(|cell| cell.vel_world[axis]),
            ));
        }
    }
    raw_chunks.extend(vel_chunks);

    let mut palette_map: HashMap<u32, u8> = HashMap::new();
    let mut palette_values: Vec<f32> = Vec::new();
    let mut palette_overflow = false;
    for cell in &snap.cells {
        let occ = cell.occupancy.clamp(0.0, 1.0);
        let bits = occ.to_bits();
        if let std::collections::hash_map::Entry::Vacant(entry) = palette_map.entry(bits) {
            if palette_values.len() == 256 {
                palette_overflow = true;
                break;
            }
            let idx = palette_values.len() as u8;
            entry.insert(idx);
            palette_values.push(f32::from_bits(bits));
        }
    }
    let occ_mode;
    let mut palette_prefix: Vec<u8> = Vec::new();
    if !palette_overflow {
        occ_mode = OCC_MODE_PALETTE_U8;
        let palette_len = u16::try_from(palette_values.len()).map_err(|_| {
            FluidError::InvalidGeometry("BNST v2 palette length overflows u16".into())
        })?;
        palette_prefix.extend_from_slice(&palette_len.to_le_bytes());
        for value in &palette_values {
            push_f32(&mut palette_prefix, *value);
        }
        let mut indices = codec::try_vec_with_capacity::<u8>(n, "BNST v2 palette indices")?;
        for cell in &snap.cells {
            let bits = cell.occupancy.clamp(0.0, 1.0).to_bits();
            let idx = *palette_map.get(&bits).ok_or_else(|| {
                FluidError::InvalidGeometry("BNST v2 palette lookup failed".into())
            })?;
            indices.push(idx);
        }
        raw_chunks.push(indices);
    } else if compression == BnstCompression::Compact {
        occ_mode = OCC_MODE_QUANT_U8;
        let mut bytes = codec::try_vec_with_capacity::<u8>(n, "BNST v2 quantized occupancy")?;
        for cell in &snap.cells {
            let occ = cell.occupancy.clamp(0.0, 1.0);
            let q = (occ * 255.0).round().clamp(0.0, 255.0) as u8;
            bytes.push(q);
        }
        raw_chunks.push(bytes);
    } else {
        occ_mode = OCC_MODE_F32;
        raw_chunks.push(codec::encode_f32_xor_shuf_iter(
            n,
            snap.cells.iter().map(|cell| cell.occupancy.clamp(0.0, 1.0)),
        ));
    }
    flags |= occ_mode << OCC_SHIFT;

    let raw_refs: Vec<&[u8]> = raw_chunks.iter().map(Vec::as_slice).collect();
    let encoded = codec::encode_chunks_parallel(&raw_refs);
    let mut payload_len = palette_prefix.len();
    for (_, data) in &encoded {
        payload_len = payload_len
            .checked_add(1)
            .and_then(|v| v.checked_add(8))
            .and_then(|v| v.checked_add(data.len()))
            .ok_or_else(|| {
                FluidError::InvalidGeometry("BNST v2 payload size overflows usize".into())
            })?;
    }
    let total = BNST_HEADER_LEN
        .checked_add(payload_len)
        .ok_or_else(|| FluidError::InvalidGeometry("BNST v2 frame size overflows usize".into()))?;
    let mut out = codec::try_vec_with_capacity::<u8>(total, "BNST v2 bytes")?;
    write_header_prefix(&mut out, snap, BNST_VERSION_V2, flags);
    out.resize(BNST_HEADER_LEN, 0);
    let (occ_chunk, prior_chunks) = encoded
        .split_last()
        .ok_or_else(|| FluidError::InvalidGeometry("BNST v2 missing occupancy chunk".into()))?;
    for (codec_id, data) in prior_chunks {
        codec::write_encoded_chunk(&mut out, *codec_id, data);
    }
    out.extend_from_slice(&palette_prefix);
    codec::write_encoded_chunk(&mut out, occ_chunk.0, &occ_chunk.1);
    let checksum = codec::checksum_split(&out[..BNST_HEADER_PREFIX_LEN], &out[BNST_HEADER_LEN..]);
    out[BNST_HEADER_PREFIX_LEN..BNST_HEADER_LEN].copy_from_slice(&checksum);
    debug_assert_eq!(out.len(), total);
    Ok(out)
}

/// Serialize one coarse snapshot into `BNST` v2 bytes in lossless mode.
pub fn write_bnst_bytes(snap: &CoarseSnapshot) -> FluidResult<Vec<u8>> {
    write_bnst_v2_bytes(snap, BnstCompression::Lossless)
}

/// Parse and strictly validate one `BNST` snapshot (v1 or v2).
pub fn read_bnst_bytes(bytes: &[u8]) -> FluidResult<CoarseSnapshot> {
    if bytes.len() < BNST_HEADER_LEN {
        return Err(FluidError::InvalidGeometry(format!(
            "BNST header truncated: need {BNST_HEADER_LEN} bytes, found {}",
            bytes.len()
        )));
    }
    if bytes[..4] != BNST_MAGIC[..] {
        return Err(FluidError::InvalidGeometry(format!(
            "not a BNST file: magic {:?}, expected {BNST_MAGIC:?}",
            &bytes[0..4]
        )));
    }
    let version = read_u32(bytes, 4)?;
    match version {
        BNST_VERSION_V1 => read_bnst_v1_bytes(bytes),
        BNST_VERSION_V2 => read_bnst_v2_bytes(bytes),
        other => Err(FluidError::InvalidGeometry(format!(
            "unsupported BNST version {other}, this build reads versions {BNST_VERSION_V1} and {BNST_VERSION_V2}"
        ))),
    }
}

fn read_bnst_v1_bytes(bytes: &[u8]) -> FluidResult<CoarseSnapshot> {
    let flags = read_u32(bytes, 8)?;
    if flags != 0 {
        return Err(FluidError::InvalidGeometry(format!(
            "unsupported BNST flags {flags:#x}, v1 requires zero"
        )));
    }
    let frame = read_u32(bytes, 12)?;
    let time_s = read_f64(bytes, 16)?;
    let dt = read_f32(bytes, 24)?;
    let dx = read_f32(bytes, 28)?;
    let dims = [
        read_u32(bytes, 32)?,
        read_u32(bytes, 36)?,
        read_u32(bytes, 40)?,
    ];
    let local_min = [
        read_f32(bytes, 44)?,
        read_f32(bytes, 48)?,
        read_f32(bytes, 52)?,
    ];
    let mut transform_bytes = [0u8; 28];
    transform_bytes.copy_from_slice(&bytes[56..84]);
    let transform = DomainTransform::from_le_bytes(transform_bytes);
    let cell_count = read_u64(bytes, 84)?;

    let cell_count_usize = usize::try_from(cell_count).map_err(|_| {
        FluidError::InvalidGeometry(format!(
            "BNST frame {frame} cell count {cell_count} overflows this platform"
        ))
    })?;
    let payload_len = cell_count_usize
        .checked_mul(BNST_CELL_STRIDE)
        .ok_or_else(|| {
            FluidError::InvalidGeometry(format!("BNST frame {frame} payload size overflows usize"))
        })?;
    let expected = BNST_HEADER_LEN.checked_add(payload_len).ok_or_else(|| {
        FluidError::InvalidGeometry(format!("BNST frame {frame} total size overflows usize"))
    })?;
    if bytes.len() != expected {
        let problem = if bytes.len() < expected {
            "truncated"
        } else {
            "has trailing bytes"
        };
        return Err(FluidError::InvalidGeometry(format!(
            "BNST frame {frame} {problem}: {cell_count} cells require {expected} bytes, found {}",
            bytes.len()
        )));
    }

    let mut hasher = blake3::Hasher::new();
    hasher.update(&bytes[..BNST_HEADER_PREFIX_LEN]);
    hasher.update(&bytes[BNST_HEADER_LEN..]);
    let computed = *hasher.finalize().as_bytes();
    if computed != bytes[BNST_HEADER_PREFIX_LEN..BNST_HEADER_LEN] {
        return Err(FluidError::InvalidGeometry(format!(
            "BNST frame {frame} checksum mismatch"
        )));
    }

    let mut cells = Vec::with_capacity(cell_count_usize);
    let mut offset = BNST_HEADER_LEN;
    for index in 0..cell_count_usize {
        let i = read_u32(bytes, offset)?;
        let j = read_u32(bytes, offset + 4)?;
        let k = read_u32(bytes, offset + 8)?;
        let vx = read_f32(bytes, offset + 12)?;
        let vy = read_f32(bytes, offset + 16)?;
        let vz = read_f32(bytes, offset + 20)?;
        let occupancy = read_f32(bytes, offset + 24)?;
        offset += BNST_CELL_STRIDE;
        let mut cell = CoarseCell {
            ijk: [i, j, k],
            vel_world: [vx, vy, vz],
            occupancy,
        };
        validate_cell(frame, index, &cell, dims)?;
        cell.occupancy = cell.occupancy.clamp(0.0, 1.0);
        cells.push(cell);
    }

    let snap = CoarseSnapshot {
        frame,
        time_s,
        dt,
        dx,
        dims,
        local_min,
        transform,
        cells,
    };
    validate_snapshot(&snap)?;
    Ok(snap)
}

enum BnstIndexSource {
    LinearU32(Vec<u32>),
    LinearU64(Vec<u64>),
    Ijk(Vec<u32>, Vec<u32>, Vec<u32>),
}

enum BnstOccupancySource {
    F32(Vec<f32>),
    QuantU8(Vec<u8>),
    PaletteU8(Vec<u8>, Vec<f32>),
}

fn linear_to_ijk(
    lin: u128,
    dims: [u32; 3],
    total_cells: u128,
    frame: u32,
    index: usize,
) -> FluidResult<[u32; 3]> {
    if lin >= total_cells {
        return Err(FluidError::InvalidGeometry(format!(
            "BNST v2 frame {frame} cell {index} linear index {lin} is out of bounds for dims {dims:?}"
        )));
    }
    let nx = u128::from(dims[0]);
    let ny = u128::from(dims[1]);
    let i = (lin % nx) as u32;
    let rem = lin / nx;
    let j = (rem % ny) as u32;
    let k = (rem / ny) as u32;
    Ok([i, j, k])
}

fn read_bnst_v2_bytes(bytes: &[u8]) -> FluidResult<CoarseSnapshot> {
    let flags = read_u32(bytes, 8)?;
    if (flags & !KNOWN_FLAGS) != 0 {
        return Err(FluidError::InvalidGeometry(format!(
            "unsupported BNST v2 flags {flags:#x}: unknown bits {:#x}",
            flags & !KNOWN_FLAGS
        )));
    }
    let idx_mode = flags & IDX_MODE_MASK;
    if idx_mode == IDX_MODE_INVALID {
        return Err(FluidError::InvalidGeometry(format!(
            "invalid BNST v2 index mode {idx_mode}"
        )));
    }
    let occ_mode = (flags & OCC_MODE_MASK) >> OCC_SHIFT;
    if occ_mode == OCC_MODE_INVALID {
        return Err(FluidError::InvalidGeometry(format!(
            "invalid BNST v2 occupancy mode {occ_mode}"
        )));
    }
    let vel_f16 = (flags & FLAG_VEL_F16) != 0;

    let frame = read_u32(bytes, 12)?;
    let time_s = read_f64(bytes, 16)?;
    let dt = read_f32(bytes, 24)?;
    let dx = read_f32(bytes, 28)?;
    let dims = [
        read_u32(bytes, 32)?,
        read_u32(bytes, 36)?,
        read_u32(bytes, 40)?,
    ];
    let local_min = [
        read_f32(bytes, 44)?,
        read_f32(bytes, 48)?,
        read_f32(bytes, 52)?,
    ];
    let mut transform_bytes = [0u8; 28];
    transform_bytes.copy_from_slice(&bytes[56..84]);
    let transform = DomainTransform::from_le_bytes(transform_bytes);
    let cell_count = read_u64(bytes, 84)?;

    validate_header(frame, time_s, dt, dx, dims, local_min, &transform)?;

    if cell_count == 0 {
        if flags != 0 {
            return Err(FluidError::InvalidGeometry(format!(
                "BNST v2 frame {frame} has zero cells but nonzero flags {flags:#x}"
            )));
        }
        if bytes.len() != BNST_HEADER_LEN {
            let problem = if bytes.len() < BNST_HEADER_LEN {
                "truncated"
            } else {
                "has trailing bytes"
            };
            return Err(FluidError::InvalidGeometry(format!(
                "BNST v2 frame {frame} {problem}: empty snapshot requires {BNST_HEADER_LEN} bytes, found {}",
                bytes.len()
            )));
        }
        let computed =
            codec::checksum_split(&bytes[..BNST_HEADER_PREFIX_LEN], &bytes[BNST_HEADER_LEN..]);
        if computed != bytes[BNST_HEADER_PREFIX_LEN..BNST_HEADER_LEN] {
            return Err(FluidError::InvalidGeometry(format!(
                "BNST v2 frame {frame} checksum mismatch"
            )));
        }
        return Ok(CoarseSnapshot {
            frame,
            time_s,
            dt,
            dx,
            dims,
            local_min,
            transform,
            cells: Vec::new(),
        });
    }

    let computed =
        codec::checksum_split(&bytes[..BNST_HEADER_PREFIX_LEN], &bytes[BNST_HEADER_LEN..]);
    if computed != bytes[BNST_HEADER_PREFIX_LEN..BNST_HEADER_LEN] {
        return Err(FluidError::InvalidGeometry(format!(
            "BNST v2 frame {frame} checksum mismatch"
        )));
    }

    let cell_count_usize = usize::try_from(cell_count).map_err(|_| {
        FluidError::InvalidGeometry(format!(
            "BNST v2 frame {frame} cell count {cell_count} overflows this platform"
        ))
    })?;
    let n = cell_count_usize;
    let total_cells: u128 = u128::from(dims[0]) * u128::from(dims[1]) * u128::from(dims[2]);
    let idx_chunk_count = if idx_mode == IDX_IJK_U32 { 3 } else { 1 };
    let idx_elem_len = if idx_mode == IDX_LINEAR_U64 { 8 } else { 4 };
    let idx_expected = n.checked_mul(idx_elem_len).ok_or_else(|| {
        FluidError::InvalidGeometry(format!(
            "BNST v2 frame {frame} index chunk size overflows usize"
        ))
    })?;
    let vel_elem_len = if vel_f16 { 2 } else { 4 };
    let vel_expected = n.checked_mul(vel_elem_len).ok_or_else(|| {
        FluidError::InvalidGeometry(format!(
            "BNST v2 frame {frame} velocity chunk size overflows usize"
        ))
    })?;
    let occ_expected = match occ_mode {
        OCC_MODE_PALETTE_U8 | OCC_MODE_QUANT_U8 => n,
        OCC_MODE_F32 => n.checked_mul(4).ok_or_else(|| {
            FluidError::InvalidGeometry(format!(
                "BNST v2 frame {frame} occupancy chunk size overflows usize"
            ))
        })?,
        other => {
            return Err(FluidError::InvalidGeometry(format!(
                "invalid BNST v2 occupancy mode {other}"
            )));
        }
    };

    let mut offset = BNST_HEADER_LEN;
    let mut specs: Vec<(u8, &[u8], usize, &str)> = Vec::with_capacity(idx_chunk_count + 4);
    for _ in 0..idx_chunk_count {
        let (codec_id, stored) = codec::read_chunk_slice(bytes, &mut offset, "BNST index chunk")?;
        specs.push((codec_id, stored, idx_expected, "BNST index chunk"));
    }
    for _ in 0..3 {
        let (codec_id, stored) =
            codec::read_chunk_slice(bytes, &mut offset, "BNST velocity chunk")?;
        specs.push((codec_id, stored, vel_expected, "BNST velocity chunk"));
    }
    let mut palette: Option<Vec<f32>> = None;
    if occ_mode == OCC_MODE_PALETTE_U8 {
        let palette_len = usize::from(codec::read_u16_le(
            bytes,
            &mut offset,
            "BNST palette length",
        )?);
        if !(1..=256).contains(&palette_len) {
            return Err(FluidError::InvalidGeometry(format!(
                "BNST v2 frame {frame} has invalid palette length {palette_len} (must be 1..=256)"
            )));
        }
        let mut entries = codec::try_vec_with_capacity::<f32>(palette_len, "BNST palette")?;
        for entry_index in 0..palette_len {
            let value = codec::read_f32_le(bytes, &mut offset, "BNST palette entry")?;
            if !value.is_finite() || value < 0.0 || value > 1.0 + OCCUPANCY_EPS {
                return Err(FluidError::InvalidGeometry(format!(
                    "BNST v2 frame {frame} palette entry {entry_index} value {value} is outside [0, 1]"
                )));
            }
            entries.push(value.clamp(0.0, 1.0));
        }
        palette = Some(entries);
    }
    let (occ_codec, occ_stored) =
        codec::read_chunk_slice(bytes, &mut offset, "BNST occupancy chunk")?;
    specs.push((occ_codec, occ_stored, occ_expected, "BNST occupancy chunk"));
    if offset != bytes.len() {
        return Err(FluidError::InvalidGeometry(format!(
            "BNST v2 frame {frame} has {} trailing bytes",
            bytes.len().saturating_sub(offset)
        )));
    }

    let decoded = codec::decode_chunks_parallel(&specs)?;
    let mut decoded_iter = decoded.into_iter();
    let mut idx_chunks: Vec<Vec<u8>> = Vec::with_capacity(idx_chunk_count);
    for _ in 0..idx_chunk_count {
        idx_chunks.push(decoded_iter.next().ok_or_else(|| {
            FluidError::InvalidGeometry("BNST v2 chunk schedule mismatch".into())
        })?);
    }
    let mut vel_chunks: Vec<Vec<u8>> = Vec::with_capacity(3);
    for _ in 0..3 {
        vel_chunks.push(decoded_iter.next().ok_or_else(|| {
            FluidError::InvalidGeometry("BNST v2 chunk schedule mismatch".into())
        })?);
    }
    let occ_chunk = decoded_iter
        .next()
        .ok_or_else(|| FluidError::InvalidGeometry("BNST v2 chunk schedule mismatch".into()))?;
    if decoded_iter.next().is_some() {
        return Err(FluidError::InvalidGeometry(
            "BNST v2 chunk schedule mismatch".into(),
        ));
    }

    let index_source = match idx_mode {
        IDX_LINEAR_U32 => BnstIndexSource::LinearU32(codec::decode_u32_delta_shuf(
            &idx_chunks[0],
            n,
            "BNST index",
        )?),
        IDX_LINEAR_U64 => BnstIndexSource::LinearU64(codec::decode_u64_delta_shuf(
            &idx_chunks[0],
            n,
            "BNST index",
        )?),
        IDX_IJK_U32 => {
            let xs = codec::decode_u32_delta_shuf(&idx_chunks[0], n, "BNST index i")?;
            let ys = codec::decode_u32_delta_shuf(&idx_chunks[1], n, "BNST index j")?;
            let zs = codec::decode_u32_delta_shuf(&idx_chunks[2], n, "BNST index k")?;
            BnstIndexSource::Ijk(xs, ys, zs)
        }
        other => {
            return Err(FluidError::InvalidGeometry(format!(
                "invalid BNST v2 index mode {other}"
            )));
        }
    };

    let decode_vel = |chunk: &[u8], label: &str| -> FluidResult<Vec<f32>> {
        if vel_f16 {
            codec::decode_f16_xor_shuf(chunk, n, label)
        } else {
            codec::decode_f32_xor_shuf(chunk, n, label)
        }
    };
    let vel_x = decode_vel(&vel_chunks[0], "BNST velocity x")?;
    let vel_y = decode_vel(&vel_chunks[1], "BNST velocity y")?;
    let vel_z = decode_vel(&vel_chunks[2], "BNST velocity z")?;

    let occupancy_source = match occ_mode {
        OCC_MODE_PALETTE_U8 => {
            let entries = palette
                .ok_or_else(|| FluidError::InvalidGeometry("BNST v2 missing palette".into()))?;
            for (index, &palette_index) in occ_chunk.iter().enumerate() {
                if usize::from(palette_index) >= entries.len() {
                    return Err(FluidError::InvalidGeometry(format!(
                        "BNST v2 frame {frame} cell {index} palette index {palette_index} is out of bounds for palette length {}",
                        entries.len()
                    )));
                }
            }
            BnstOccupancySource::PaletteU8(occ_chunk, entries)
        }
        OCC_MODE_QUANT_U8 => BnstOccupancySource::QuantU8(occ_chunk),
        OCC_MODE_F32 => {
            BnstOccupancySource::F32(codec::decode_f32_xor_shuf(&occ_chunk, n, "BNST occupancy")?)
        }
        other => {
            return Err(FluidError::InvalidGeometry(format!(
                "invalid BNST v2 occupancy mode {other}"
            )));
        }
    };

    let mut cells = codec::try_vec_with_capacity::<CoarseCell>(n, "BNST cells")?;
    for index in 0..n {
        let ijk = match &index_source {
            BnstIndexSource::LinearU32(values) => {
                linear_to_ijk(u128::from(values[index]), dims, total_cells, frame, index)?
            }
            BnstIndexSource::LinearU64(values) => {
                linear_to_ijk(u128::from(values[index]), dims, total_cells, frame, index)?
            }
            BnstIndexSource::Ijk(xs, ys, zs) => [xs[index], ys[index], zs[index]],
        };
        let vel_world = [vel_x[index], vel_y[index], vel_z[index]];
        let occupancy = match &occupancy_source {
            BnstOccupancySource::PaletteU8(indices, entries) => {
                entries[usize::from(indices[index])]
            }
            BnstOccupancySource::QuantU8(bytes) => f32::from(bytes[index]) / 255.0,
            BnstOccupancySource::F32(values) => values[index],
        };
        let mut cell = CoarseCell {
            ijk,
            vel_world,
            occupancy,
        };
        validate_cell(frame, index, &cell, dims)?;
        cell.occupancy = cell.occupancy.clamp(0.0, 1.0);
        cells.push(cell);
    }

    Ok(CoarseSnapshot {
        frame,
        time_s,
        dt,
        dx,
        dims,
        local_min,
        transform,
        cells,
    })
}

/// Write a coarse snapshot to disk as `BNST` v2 in lossless mode.
pub fn write_bnst_file(path: impl AsRef<Path>, snap: &CoarseSnapshot) -> FluidResult<()> {
    let bytes = write_bnst_bytes(snap)?;
    fs::write(path, bytes)?;
    Ok(())
}

/// Write a coarse snapshot to disk as `BNST` v2 with the given compression mode.
pub fn write_bnst_v2_file(
    path: impl AsRef<Path>,
    snap: &CoarseSnapshot,
    compression: BnstCompression,
) -> FluidResult<()> {
    let bytes = write_bnst_v2_bytes(snap, compression)?;
    fs::write(path, bytes)?;
    Ok(())
}

/// Read and validate a coarse snapshot from disk.
pub fn read_bnst_file(path: impl AsRef<Path>) -> FluidResult<CoarseSnapshot> {
    let bytes = fs::read(path)?;
    read_bnst_bytes(&bytes)
}

fn splitmix64(mut state: u64) -> u64 {
    state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    state = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    state = (state ^ (state >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    state ^ (state >> 31)
}

fn unit_from_bits(bits: u64) -> f32 {
    ((bits >> 40) as f32) * (1.0 / 16_777_216.0)
}

/// Particle is alive iff flag bit 0 of `c2_flags.w` is set.
fn particle_is_alive(particle: &GpuParticle) -> bool {
    (particle.c2_flags[3].to_bits() & 1) != 0
}

/// Build a coarse snapshot from local-space particles, skipping dead ones.
/// Cells store mean world-space velocity and occupancy `min(count / ppc, 1)`,
/// sorted by `(k, j, i)` for byte-deterministic output.
#[allow(clippy::too_many_arguments)]
pub fn build_from_particles(
    frame: u32,
    time_s: f64,
    dt: f32,
    dx: f32,
    dims: [u32; 3],
    local_min: [f32; 3],
    transform: &DomainTransform,
    particles_local: &[GpuParticle],
    ppc: u32,
) -> CoarseSnapshot {
    let inv_dx = if dx.is_finite() && dx > 0.0 {
        1.0 / dx
    } else {
        0.0
    };
    let ppc_f = ppc.max(1) as f32;
    let mut accum: HashMap<[u32; 3], (u32, [f64; 3])> = HashMap::new();
    if inv_dx > 0.0 {
        for particle in particles_local {
            if !particle_is_alive(particle) {
                continue;
            }
            let p = [
                particle.pos_mass[0],
                particle.pos_mass[1],
                particle.pos_mass[2],
            ];
            if p.iter().any(|v| !v.is_finite()) {
                continue;
            }
            let mut cell = [0u32; 3];
            let mut inside = true;
            for axis in 0..3 {
                let g = ((p[axis] - local_min[axis]) * inv_dx).floor();
                if !g.is_finite() || g < 0.0 || g >= dims[axis] as f32 {
                    inside = false;
                    break;
                }
                cell[axis] = g as u32;
            }
            if !inside {
                continue;
            }
            let entry = accum.entry(cell).or_insert((0, [0.0; 3]));
            entry.0 += 1;
            for axis in 0..3 {
                let v = particle.vel_vol[axis];
                if v.is_finite() {
                    entry.1[axis] += f64::from(v);
                }
            }
        }
    }

    let mut cells: Vec<CoarseCell> = accum
        .into_iter()
        .map(|(ijk, (count, vel_sum))| {
            let inv_count = 1.0 / f64::from(count.max(1));
            let vel_local = [
                (vel_sum[0] * inv_count) as f32,
                (vel_sum[1] * inv_count) as f32,
                (vel_sum[2] * inv_count) as f32,
            ];
            CoarseCell {
                ijk,
                vel_world: transform.dir_local_to_world(vel_local),
                occupancy: (count as f32 / ppc_f).clamp(0.0, 1.0),
            }
        })
        .collect();
    cells.sort_by_key(|c| (c.ijk[2], c.ijk[1], c.ijk[0]));

    CoarseSnapshot {
        frame,
        time_s,
        dt,
        dx,
        dims,
        local_min,
        transform: *transform,
        cells,
    }
}

/// Counts of particles touched by `apply_boundary_feed`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NestedFeedStats {
    /// Live particles whose velocity was blended toward the coarse field.
    pub relaxed_particles: usize,
    /// New live particles seeded into under-filled boundary shell cells.
    pub seeded_particles: usize,
}

/// Relax boundary-band particle velocities toward the coarse field and seed
/// under-filled cells in the outer shell of the child domain. Only the outer
/// `min(band_cells, 2)` shell is visited so cost scales with surface area.
#[allow(clippy::too_many_arguments)]
pub fn apply_boundary_feed(
    coarse: &CoarseField,
    child_local_min: [f32; 3],
    child_dims: [u32; 3],
    child_dx: f32,
    child_transform: &DomainTransform,
    band_cells: u32,
    relax_rate: f32,
    ppc: u32,
    particles_local: &mut [GpuParticle],
    seed: u64,
    frame: u32,
    rest_density: f32,
) -> (Vec<GpuParticle>, NestedFeedStats) {
    let mut stats = NestedFeedStats::default();
    let mut seeded = Vec::new();
    if !child_dx.is_finite() || child_dx <= 0.0 {
        return (seeded, stats);
    }
    let band = band_cells as f32;

    if band_cells > 0 {
        let relax = if relax_rate.is_finite() {
            relax_rate.clamp(0.0, 1.0)
        } else {
            0.0
        };
        for particle in particles_local.iter_mut() {
            if !particle_is_alive(particle) {
                continue;
            }
            let p = [
                particle.pos_mass[0],
                particle.pos_mass[1],
                particle.pos_mass[2],
            ];
            if p.iter().any(|v| !v.is_finite()) {
                continue;
            }
            let mut nearest = f32::INFINITY;
            for axis in 0..3 {
                let min_face = (p[axis] - child_local_min[axis]) / child_dx;
                let max_face = ((child_local_min[axis] + child_dims[axis] as f32 * child_dx)
                    - p[axis])
                    / child_dx;
                nearest = nearest.min(min_face).min(max_face);
            }
            if nearest >= band {
                continue;
            }
            let d = nearest.max(0.0);
            let pos_world = child_transform.point_local_to_world(p);
            let (vel_world, occ) = coarse.sample_world(pos_world);
            if occ <= 0.05 {
                continue;
            }
            let t = ((band - d) / band).clamp(0.0, 1.0);
            let w = relax * t * t * (3.0 - 2.0 * t);
            if w <= 0.0 {
                continue;
            }
            let target = child_transform.dir_world_to_local(vel_world);
            for axis in 0..3 {
                let current = particle.vel_vol[axis];
                if current.is_finite() {
                    particle.vel_vol[axis] = current + (target[axis] - current) * w;
                } else {
                    particle.vel_vol[axis] = target[axis] * w;
                }
            }
            stats.relaxed_particles += 1;
        }
    }

    let shell = band_cells.min(2);
    if shell == 0 || child_dims.contains(&0) {
        return (seeded, stats);
    }

    // Count live particles per child cell once.
    let mut counts: HashMap<[u32; 3], usize> = HashMap::new();
    for particle in particles_local.iter() {
        if !particle_is_alive(particle) {
            continue;
        }
        let p = [
            particle.pos_mass[0],
            particle.pos_mass[1],
            particle.pos_mass[2],
        ];
        if p.iter().any(|v| !v.is_finite()) {
            continue;
        }
        let mut cell = [0u32; 3];
        let mut inside = true;
        for axis in 0..3 {
            let g = ((p[axis] - child_local_min[axis]) / child_dx).floor();
            if !g.is_finite() || g < 0.0 || g >= child_dims[axis] as f32 {
                inside = false;
                break;
            }
            cell[axis] = g as u32;
        }
        if inside {
            *counts.entry(cell).or_insert(0) += 1;
        }
    }

    let ppc_f = ppc.max(1) as f32;
    let mass = if rest_density.is_finite() && rest_density > 0.0 {
        (f64::from(rest_density) * f64::from(child_dx).powi(3) / f64::from(ppc.max(1))) as f32
    } else {
        0.0
    };
    let rest_volume = (f64::from(child_dx).powi(3) / f64::from(ppc.max(1))) as f32;
    let seed_frame = seed ^ u64::from(frame).wrapping_mul(0x9E37_79B9_7F4A_7C15);

    for k in 0..child_dims[2] {
        for j in 0..child_dims[1] {
            for i in 0..child_dims[0] {
                let interior = i >= shell
                    && i < child_dims[0].saturating_sub(shell)
                    && j >= shell
                    && j < child_dims[1].saturating_sub(shell)
                    && k >= shell
                    && k < child_dims[2].saturating_sub(shell);
                if interior {
                    continue;
                }
                let ijk = [i, j, k];
                let cell_center = [
                    child_local_min[0] + (i as f32 + 0.5) * child_dx,
                    child_local_min[1] + (j as f32 + 0.5) * child_dx,
                    child_local_min[2] + (k as f32 + 0.5) * child_dx,
                ];
                let world = child_transform.point_local_to_world(cell_center);
                let (vel_world, occ) = coarse.sample_world(world);
                if occ <= 0.15 {
                    continue;
                }
                let target = (occ * ppc_f).round() as usize;
                let current = counts.get(&ijk).copied().unwrap_or(0);
                if current >= target {
                    continue;
                }
                let deficit = target - current;
                let vel_local = child_transform.dir_world_to_local(vel_world);
                let cell_base = seed_frame
                    ^ (u64::from(i)).wrapping_mul(0xD1B5_4A32_D192_ED03)
                    ^ (u64::from(j)).wrapping_mul(0x94D0_49BB_1331_11EB)
                    ^ (u64::from(k)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                let cell_min = [
                    child_local_min[0] + i as f32 * child_dx,
                    child_local_min[1] + j as f32 * child_dx,
                    child_local_min[2] + k as f32 * child_dx,
                ];
                for ordinal in 0..deficit {
                    let key_ord = cell_base ^ (ordinal as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    let mut pos = [0.0f32; 3];
                    for axis in 0..3 {
                        let key = key_ord ^ (axis as u64 + 1).wrapping_mul(0x1656_67B1_9E37_79F9);
                        let frac = unit_from_bits(splitmix64(key));
                        pos[axis] = cell_min[axis] + frac * child_dx;
                    }
                    seeded.push(GpuParticle {
                        pos_mass: [pos[0], pos[1], pos[2], mass],
                        vel_vol: [vel_local[0], vel_local[1], vel_local[2], rest_volume],
                        c0_wet: [0.0; 4],
                        c1_age: [0.0; 4],
                        c2_flags: [0.0, 0.0, 0.0, f32::from_bits(1)],
                    });
                }
                stats.seeded_particles += deficit;
            }
        }
    }
    (seeded, stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_snapshot() -> CoarseSnapshot {
        CoarseSnapshot {
            frame: 12,
            time_s: 0.5,
            dt: 1.0 / 24.0,
            dx: 0.25,
            dims: [4, 4, 4],
            local_min: [-0.5, -0.5, -0.5],
            transform: DomainTransform::identity(),
            cells: vec![
                CoarseCell {
                    ijk: [1, 2, 3],
                    vel_world: [1.0, -2.0, 0.5],
                    occupancy: 0.75,
                },
                CoarseCell {
                    ijk: [0, 0, 0],
                    vel_world: [0.1, 0.2, 0.3],
                    occupancy: 1.0,
                },
            ],
        }
    }

    fn live_particle(pos: [f32; 3], vel: [f32; 3]) -> GpuParticle {
        GpuParticle {
            pos_mass: [pos[0], pos[1], pos[2], 1.0],
            vel_vol: [vel[0], vel[1], vel[2], 1.0],
            c0_wet: [0.0; 4],
            c1_age: [0.0; 4],
            c2_flags: [0.0, 0.0, 0.0, f32::from_bits(1)],
        }
    }

    #[test]
    fn filename_is_zero_padded() {
        assert_eq!(snapshot_filename(0), "nested_0000.bnst");
        assert_eq!(snapshot_filename(42), "nested_0042.bnst");
    }

    #[test]
    fn round_trip_bytes_and_file() {
        let snap = sample_snapshot();
        let bytes = write_bnst_v1_bytes(&snap).expect("write");
        assert_eq!(bytes.len(), BNST_HEADER_LEN + 2 * BNST_CELL_STRIDE);
        let read = read_bnst_bytes(&bytes).expect("read");
        assert_eq!(read, snap);

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join(snapshot_filename(snap.frame));
        write_bnst_file(&path, &snap).expect("write file");
        let from_file = read_bnst_file(&path).expect("read file");
        assert_eq!(from_file, snap);
        fs::write(&path, &bytes).expect("write v1 file");
        let from_v1_file = read_bnst_file(&path).expect("read v1 file");
        assert_eq!(from_v1_file, snap);
    }

    #[test]
    fn checksum_corruption_is_rejected() {
        let snap = sample_snapshot();
        let mut bytes = write_bnst_v1_bytes(&snap).expect("write");
        let last_payload = bytes.len() - 1;
        bytes[last_payload] ^= 0x01;
        assert!(read_bnst_bytes(&bytes).is_err());

        let mut bytes = write_bnst_v1_bytes(&snap).expect("write");
        bytes[16] ^= 0x80;
        assert!(read_bnst_bytes(&bytes).is_err());
    }

    #[test]
    fn trailing_and_truncated_bytes_are_rejected() {
        let snap = sample_snapshot();
        let bytes = write_bnst_v1_bytes(&snap).expect("write");
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(read_bnst_bytes(&extra).is_err());
        assert!(read_bnst_bytes(&bytes[..bytes.len() - 1]).is_err());
        assert!(read_bnst_bytes(&bytes[..BNST_HEADER_LEN - 1]).is_err());
    }

    #[test]
    fn bad_magic_and_version_are_rejected() {
        let snap = sample_snapshot();
        let mut v1 = write_bnst_v1_bytes(&snap).expect("write");
        v1[0] = b'X';
        assert!(read_bnst_bytes(&v1).is_err());
        let v1 = write_bnst_v1_bytes(&snap).expect("write");
        for version in [0u32, 2, 3, u32::MAX] {
            let mut bytes = v1.clone();
            bytes[4..8].copy_from_slice(&version.to_le_bytes());
            assert!(
                read_bnst_bytes(&bytes).is_err(),
                "v1 bytes with version {version} must be rejected"
            );
        }

        let mut v2 = write_bnst_v2_bytes(&snap, BnstCompression::Lossless).expect("write");
        v2[0] = b'X';
        assert!(read_bnst_bytes(&v2).is_err());
        let v2 = write_bnst_v2_bytes(&snap, BnstCompression::Lossless).expect("write");
        for version in [0u32, 1, 3] {
            let mut bytes = v2.clone();
            bytes[4..8].copy_from_slice(&version.to_le_bytes());
            assert!(
                read_bnst_bytes(&bytes).is_err(),
                "v2 bytes with version {version} must be rejected"
            );
        }
    }

    fn tamper_payload(bytes: &mut [u8], record: usize, offset: usize, replacement: [u8; 4]) {
        let start = BNST_HEADER_LEN + record * BNST_CELL_STRIDE + offset;
        bytes[start..start + 4].copy_from_slice(&replacement);
        // Recompute checksum over header prefix + payload.
        let mut hasher = blake3::Hasher::new();
        hasher.update(&bytes[..BNST_HEADER_PREFIX_LEN]);
        hasher.update(&bytes[BNST_HEADER_LEN..]);
        let checksum = *hasher.finalize().as_bytes();
        bytes[BNST_HEADER_PREFIX_LEN..BNST_HEADER_LEN].copy_from_slice(&checksum);
    }

    #[test]
    fn nan_velocity_is_rejected() {
        let snap = sample_snapshot();
        let mut bytes = write_bnst_v1_bytes(&snap).expect("write");
        tamper_payload(&mut bytes, 0, 12, f32::NAN.to_le_bytes());
        assert!(read_bnst_bytes(&bytes).is_err());
    }

    #[test]
    fn out_of_bounds_ijk_and_occupancy_are_rejected() {
        let snap = sample_snapshot();
        let mut bytes = write_bnst_v1_bytes(&snap).expect("write");
        tamper_payload(&mut bytes, 0, 0, 99u32.to_le_bytes());
        assert!(read_bnst_bytes(&bytes).is_err());

        let mut bytes = write_bnst_v1_bytes(&snap).expect("write");
        tamper_payload(&mut bytes, 0, 24, 1.5f32.to_le_bytes());
        assert!(read_bnst_bytes(&bytes).is_err());

        // Slight overshoot within epsilon is clamped to 1.0.
        let mut bytes = write_bnst_v1_bytes(&snap).expect("write");
        tamper_payload(&mut bytes, 0, 24, (1.0f32 + 5.0e-5).to_le_bytes());
        let read = read_bnst_bytes(&bytes).expect("clamped read");
        assert_eq!(read.cells[0].occupancy, 1.0);
    }

    #[test]
    fn invalid_header_fields_are_rejected() {
        let base = sample_snapshot();
        let mut bad = base.clone();
        bad.dx = 0.0;
        assert!(write_bnst_bytes(&bad).is_err());
        assert!(write_bnst_v1_bytes(&bad).is_err());
        let mut bad = base.clone();
        bad.dims = [0, 4, 4];
        assert!(write_bnst_bytes(&bad).is_err());
        assert!(write_bnst_v1_bytes(&bad).is_err());
        let mut bad = base;
        bad.local_min = [f32::NAN, 0.0, 0.0];
        assert!(write_bnst_bytes(&bad).is_err());
        assert!(write_bnst_v1_bytes(&bad).is_err());
    }

    #[test]
    fn sample_world_trilinearly_interpolates_occupancy_and_velocity() {
        let snap = CoarseSnapshot {
            frame: 0,
            time_s: 0.0,
            dt: 0.1,
            dx: 1.0,
            dims: [2, 2, 2],
            local_min: [0.0, 0.0, 0.0],
            transform: DomainTransform::identity(),
            cells: vec![
                CoarseCell {
                    ijk: [0, 0, 0],
                    vel_world: [1.0, 0.0, 0.0],
                    occupancy: 1.0,
                },
                CoarseCell {
                    ijk: [1, 0, 0],
                    vel_world: [3.0, 0.0, 0.0],
                    occupancy: 0.5,
                },
            ],
        };
        let field = CoarseField::from_snapshot(&snap);
        // Midpoint between cell centers [0.5,0.5,0.5] and [1.5,0.5,0.5].
        let (vel, occ) = field.sample_world([1.0, 0.5, 0.5]);
        assert!((occ - 0.75).abs() < 1e-5, "occ = {occ}");
        // Weighted average: (1.0*1.0 + 3.0*0.5) / 1.5 = 1.666...
        assert!((vel[0] - (1.0 + 1.5) / 1.5).abs() < 1e-4, "vel = {vel:?}");
        assert!(vel[1].abs() < 1e-6 && vel[2].abs() < 1e-6);
    }

    #[test]
    fn sample_interpolated_blends_two_fields() {
        let a = CoarseField::from_snapshot(&CoarseSnapshot {
            frame: 0,
            time_s: 0.0,
            dt: 0.1,
            dx: 1.0,
            dims: [1, 1, 1],
            local_min: [0.0, 0.0, 0.0],
            transform: DomainTransform::identity(),
            cells: vec![CoarseCell {
                ijk: [0, 0, 0],
                vel_world: [2.0, 0.0, 0.0],
                occupancy: 1.0,
            }],
        });
        let b = CoarseField::from_snapshot(&CoarseSnapshot {
            frame: 1,
            time_s: 0.1,
            dt: 0.1,
            dx: 1.0,
            dims: [1, 1, 1],
            local_min: [0.0, 0.0, 0.0],
            transform: DomainTransform::identity(),
            cells: vec![CoarseCell {
                ijk: [0, 0, 0],
                vel_world: [4.0, 0.0, 0.0],
                occupancy: 0.4,
            }],
        });
        let (vel, occ) = CoarseField::sample_interpolated(&a, &b, 0.25, [0.5, 0.5, 0.5]);
        assert!((vel[0] - 2.5).abs() < 1e-5);
        assert!((occ - 0.85).abs() < 1e-5);
    }

    #[test]
    fn tilted_coarse_samples_at_tilted_fine_point() {
        let transform =
            DomainTransform::from_euler_xyz([1.0, 2.0, 3.0], [0.0, 0.0, 0.5]).expect("rotation");
        let snap = CoarseSnapshot {
            frame: 0,
            time_s: 0.0,
            dt: 0.1,
            dx: 1.0,
            dims: [1, 1, 1],
            local_min: [0.0, 0.0, 0.0],
            transform,
            cells: vec![CoarseCell {
                ijk: [0, 0, 0],
                vel_world: [0.0, 5.0, 0.0],
                occupancy: 0.8,
            }],
        };
        let field = CoarseField::from_snapshot(&snap);
        let world = transform.point_local_to_world([0.5, 0.5, 0.5]);
        let (vel, occ) = field.sample_world(world);
        assert!((vel[1] - 5.0).abs() < 1e-5, "vel = {vel:?}");
        assert!((occ - 0.8).abs() < 1e-5);
        // A point far outside the tilted cell samples as empty.
        let (_, empty) = field.sample_world([100.0, 100.0, 100.0]);
        assert_eq!(empty, 0.0);
    }

    #[test]
    fn build_from_particles_skips_dead_and_sorts() {
        let particles = vec![
            live_particle([0.6, 0.1, 0.1], [1.0, 0.0, 0.0]),
            live_particle([0.4, 0.1, 0.1], [3.0, 0.0, 0.0]),
            // Dead particle (active bit clear).
            GpuParticle {
                pos_mass: [0.1, 0.1, 0.1, 1.0],
                vel_vol: [9.0, 0.0, 0.0, 1.0],
                c0_wet: [0.0; 4],
                c1_age: [0.0; 4],
                c2_flags: [0.0; 4],
            },
        ];
        let snap = build_from_particles(
            3,
            0.25,
            0.1,
            1.0,
            [2, 1, 1],
            [0.0, 0.0, 0.0],
            &DomainTransform::identity(),
            &particles,
            4,
        );
        assert_eq!(snap.cells.len(), 1);
        assert_eq!(snap.cells[0].ijk, [0, 0, 0]);
        assert!((snap.cells[0].vel_world[0] - 2.0).abs() < 1e-5);
        assert!((snap.cells[0].occupancy - 0.5).abs() < 1e-5);

        let sort_snap = build_from_particles(
            0,
            0.0,
            0.1,
            1.0,
            [2, 2, 2],
            [0.0, 0.0, 0.0],
            &DomainTransform::identity(),
            &[
                live_particle([1.5, 1.5, 1.5], [0.0; 3]),
                live_particle([0.5, 0.5, 0.5], [0.0; 3]),
                live_particle([0.5, 1.5, 1.5], [0.0; 3]),
            ],
            1,
        );
        assert_eq!(
            sort_snap.cells.iter().map(|c| c.ijk).collect::<Vec<_>>(),
            vec![[0, 0, 0], [0, 1, 1], [1, 1, 1]]
        );
    }

    #[test]
    fn boundary_relaxation_and_deficit_seeding() {
        // Coarse domain covers [0,2]^3 at dx=1 with uniform world velocity [10,0,0]
        // and full occupancy.
        let coarse_snap = CoarseSnapshot {
            frame: 0,
            time_s: 0.0,
            dt: 0.1,
            dx: 1.0,
            dims: [2, 2, 2],
            local_min: [0.0, 0.0, 0.0],
            transform: DomainTransform::identity(),
            cells: (0..2)
                .flat_map(|k| {
                    (0..2).flat_map(move |j| {
                        (0..2).map(move |i| CoarseCell {
                            ijk: [i, j, k],
                            vel_world: [10.0, 0.0, 0.0],
                            occupancy: 1.0,
                        })
                    })
                })
                .collect(),
        };
        let coarse = CoarseField::from_snapshot(&coarse_snap);
        let transform = DomainTransform::identity();
        let child_min = [0.5, 0.5, 0.5];
        let child_dims = [4, 4, 4];
        let child_dx = 0.25;
        // Particle on the min-x face, at rest.
        let mut particles = vec![live_particle([0.5, 1.0, 1.0], [0.0, 0.0, 0.0])];
        let (seeded, stats) = apply_boundary_feed(
            &coarse,
            child_min,
            child_dims,
            child_dx,
            &transform,
            2,
            1.0,
            8,
            &mut particles,
            7,
            4,
            1000.0,
        );
        assert_eq!(stats.relaxed_particles, 1);
        assert!(
            particles[0].vel_vol[0] > 5.0,
            "vel = {:?}",
            particles[0].vel_vol
        );
        assert!((particles[0].vel_vol[0] - 10.0).abs() < 1e-3);
        // Outer 2-cell shell has full occupancy, target = 8, the one particle is in
        // the [1,2,1] cell which already has 1 particle -> deficit 7 there, and all
        // other shell cells deficit 8. Check stats consistency.
        assert_eq!(stats.seeded_particles, seeded.len());
        assert!(!seeded.is_empty());
        for p in &seeded {
            assert!(particle_is_alive(p));
            // mass = rest_density * dx^3 / ppc = 1000 * 0.015625 / 8
            assert!((p.pos_mass[3] - 1000.0 * 0.25f32.powi(3) / 8.0).abs() < 1e-4);
            assert!((p.vel_vol[0] - 10.0).abs() < 1e-4);
            assert!((p.vel_vol[3] - 0.25f32.powi(3) / 8.0).abs() < 1e-6);
            // Seeded within the child domain.
            for axis in 0..3 {
                assert!((child_min[axis]..=child_min[axis] + 1.0).contains(&p.pos_mass[axis]));
            }
        }
    }

    #[test]
    fn zero_occupancy_is_a_no_op() {
        let coarse = CoarseField::from_snapshot(&CoarseSnapshot {
            frame: 0,
            time_s: 0.0,
            dt: 0.1,
            dx: 1.0,
            dims: [2, 2, 2],
            local_min: [0.0, 0.0, 0.0],
            transform: DomainTransform::identity(),
            cells: Vec::new(),
        });
        let mut particles = vec![live_particle([0.5, 0.5, 0.5], [1.0, 2.0, 3.0])];
        let before = particles[0];
        let (seeded, stats) = apply_boundary_feed(
            &coarse,
            [0.5, 0.5, 0.5],
            [4, 4, 4],
            0.25,
            &DomainTransform::identity(),
            2,
            0.65,
            8,
            &mut particles,
            1,
            0,
            1000.0,
        );
        assert!(seeded.is_empty());
        assert_eq!(stats, NestedFeedStats::default());
        assert_eq!(particles[0].vel_vol, before.vel_vol);
    }

    #[test]
    fn interior_particles_outside_band_are_untouched() {
        let coarse = CoarseField::from_snapshot(&CoarseSnapshot {
            frame: 0,
            time_s: 0.0,
            dt: 0.1,
            dx: 1.0,
            dims: [4, 4, 4],
            local_min: [0.0, 0.0, 0.0],
            transform: DomainTransform::identity(),
            cells: vec![CoarseCell {
                ijk: [2, 2, 2],
                vel_world: [5.0, 0.0, 0.0],
                occupancy: 1.0,
            }],
        });
        let mut particles = vec![live_particle([1.0, 1.0, 1.0], [0.0, 0.0, 0.0])];
        let (seeded, stats) = apply_boundary_feed(
            &coarse,
            [0.0, 0.0, 0.0],
            [4, 4, 4],
            0.25,
            &DomainTransform::identity(),
            1,
            0.65,
            8,
            &mut particles,
            1,
            0,
            1000.0,
        );
        assert_eq!(stats.relaxed_particles, 0);
        assert!(seeded.is_empty());
        assert_eq!(particles[0].vel_vol[0], 0.0);
    }

    fn v2_flags(bytes: &[u8]) -> u32 {
        u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]])
    }

    fn v2_recompute_checksum(bytes: &mut [u8]) {
        let checksum = crate::codec::checksum_split(
            &bytes[..BNST_HEADER_PREFIX_LEN],
            &bytes[BNST_HEADER_LEN..],
        );
        bytes[BNST_HEADER_PREFIX_LEN..BNST_HEADER_LEN].copy_from_slice(&checksum);
    }

    fn v2_set_flags(bytes: &mut [u8], flags: u32) {
        bytes[8..12].copy_from_slice(&flags.to_le_bytes());
        v2_recompute_checksum(bytes);
    }

    fn v2_after_index_vel_offset(bytes: &[u8]) -> usize {
        let flags = v2_flags(bytes);
        let idx_chunk_count = if (flags & IDX_MODE_MASK) == IDX_IJK_U32 {
            3
        } else {
            1
        };
        let mut offset = BNST_HEADER_LEN;
        for _ in 0..idx_chunk_count {
            let _ = crate::codec::read_chunk_slice(bytes, &mut offset, "test").unwrap();
        }
        for _ in 0..3 {
            let _ = crate::codec::read_chunk_slice(bytes, &mut offset, "test").unwrap();
        }
        offset
    }

    fn unique_occupancy_snapshot(cell_count: usize) -> CoarseSnapshot {
        let cells = (0..cell_count)
            .map(|i| CoarseCell {
                ijk: [i as u32, 0, 0],
                vel_world: [i as f32 * 0.25, -(i as f32) * 0.5, 0.125],
                occupancy: (i as f32 + 0.5) / cell_count as f32,
            })
            .collect();
        CoarseSnapshot {
            frame: 7,
            time_s: 0.25,
            dt: 1.0 / 60.0,
            dx: 0.1,
            dims: [cell_count as u32, 1, 1],
            local_min: [0.0, 0.0, 0.0],
            transform: DomainTransform::identity(),
            cells,
        }
    }

    #[test]
    fn v2_lossless_round_trip_palette_and_file() {
        let snap = sample_snapshot();
        let bytes = write_bnst_v2_bytes(&snap, BnstCompression::Lossless).expect("write");
        let flags = v2_flags(&bytes);
        assert_eq!(flags & IDX_MODE_MASK, IDX_LINEAR_U32);
        assert_eq!(flags & FLAG_VEL_F16, 0);
        assert_eq!((flags & OCC_MODE_MASK) >> OCC_SHIFT, OCC_MODE_PALETTE_U8);
        assert_eq!(read_bnst_bytes(&bytes).expect("read"), snap);
        assert_eq!(write_bnst_bytes(&snap).expect("write default"), bytes);

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join(snapshot_filename(snap.frame));
        write_bnst_v2_file(&path, &snap, BnstCompression::Lossless).expect("write v2 file");
        assert_eq!(read_bnst_file(&path).expect("read v2 file"), snap);
        write_bnst_file(&path, &snap).expect("write default file");
        assert_eq!(read_bnst_file(&path).expect("read default file"), snap);
    }

    #[test]
    fn v2_lossless_ppc8_palette_round_trip() {
        let particles = vec![
            live_particle([0.1, 0.1, 0.1], [1.0, 2.0, 3.0]),
            live_particle([0.2, 0.1, 0.1], [1.0, 2.0, 3.0]),
            live_particle([0.1, 0.2, 0.1], [-1.0, 0.5, 0.25]),
            live_particle([1.1, 0.1, 0.1], [0.0, 0.0, 0.0]),
        ];
        let snap = build_from_particles(
            2,
            0.1,
            1.0 / 24.0,
            1.0,
            [2, 1, 1],
            [0.0, 0.0, 0.0],
            &DomainTransform::identity(),
            &particles,
            8,
        );
        assert_eq!(snap.cells.len(), 2);
        let bytes = write_bnst_v2_bytes(&snap, BnstCompression::Lossless).expect("write");
        assert_eq!(
            (v2_flags(&bytes) & OCC_MODE_MASK) >> OCC_SHIFT,
            OCC_MODE_PALETTE_U8
        );
        let read = read_bnst_bytes(&bytes).expect("read");
        assert_eq!(read, snap);
    }

    #[test]
    fn v2_lossless_many_unique_occupancies_use_f32() {
        let snap = unique_occupancy_snapshot(300);
        let bytes = write_bnst_v2_bytes(&snap, BnstCompression::Lossless).expect("write");
        let flags = v2_flags(&bytes);
        assert_eq!(flags & FLAG_VEL_F16, 0);
        assert_eq!((flags & OCC_MODE_MASK) >> OCC_SHIFT, OCC_MODE_F32);
        let read = read_bnst_bytes(&bytes).expect("read");
        assert_eq!(read.cells.len(), 300);
        assert_eq!(read, snap);
    }

    #[test]
    fn v2_compact_uses_f16_and_quant_u8() {
        let exact = CoarseSnapshot {
            frame: 1,
            time_s: 0.5,
            dt: 1.0 / 48.0,
            dx: 0.125,
            dims: [4, 4, 4],
            local_min: [-0.25, -0.25, -0.25],
            transform: DomainTransform::identity(),
            cells: vec![
                CoarseCell {
                    ijk: [1, 2, 3],
                    vel_world: [1.0, -2.0, 0.5],
                    occupancy: 0.75,
                },
                CoarseCell {
                    ijk: [0, 0, 0],
                    vel_world: [0.0, 0.25, -0.5],
                    occupancy: 1.0,
                },
            ],
        };
        let bytes = write_bnst_v2_bytes(&exact, BnstCompression::Compact).expect("write");
        let flags = v2_flags(&bytes);
        assert_ne!(flags & FLAG_VEL_F16, 0);
        assert_eq!((flags & OCC_MODE_MASK) >> OCC_SHIFT, OCC_MODE_PALETTE_U8);
        assert_eq!(read_bnst_bytes(&bytes).expect("read"), exact);

        let many = unique_occupancy_snapshot(300);
        let bytes = write_bnst_v2_bytes(&many, BnstCompression::Compact).expect("write");
        let flags = v2_flags(&bytes);
        assert_ne!(flags & FLAG_VEL_F16, 0);
        assert_eq!((flags & OCC_MODE_MASK) >> OCC_SHIFT, OCC_MODE_QUANT_U8);
        let read = read_bnst_bytes(&bytes).expect("read");
        assert_eq!(read.cells.len(), many.cells.len());
        for (orig, decoded) in many.cells.iter().zip(&read.cells) {
            assert_eq!(orig.ijk, decoded.ijk);
            for axis in 0..3 {
                assert!(
                    (orig.vel_world[axis] - decoded.vel_world[axis]).abs()
                        <= orig.vel_world[axis].abs() * 1.0e-3 + 1.0e-3
                );
            }
            assert!((orig.occupancy - decoded.occupancy).abs() <= 0.5 / 255.0 + 1.0e-6);
        }

        let overflow = CoarseSnapshot {
            frame: 2,
            time_s: 0.0,
            dt: 0.01,
            dx: 1.0,
            dims: [1, 1, 1],
            local_min: [0.0, 0.0, 0.0],
            transform: DomainTransform::identity(),
            cells: vec![CoarseCell {
                ijk: [0, 0, 0],
                vel_world: [70_000.0, -1.0, 0.5],
                occupancy: 0.5,
            }],
        };
        let bytes = write_bnst_v2_bytes(&overflow, BnstCompression::Compact).expect("write");
        let flags = v2_flags(&bytes);
        assert_eq!(flags & FLAG_VEL_F16, 0);
        assert_eq!(read_bnst_bytes(&bytes).expect("read"), overflow);
    }

    #[test]
    fn v2_empty_snapshot_round_trip() {
        let snap = CoarseSnapshot {
            frame: 0,
            time_s: 0.0,
            dt: 0.1,
            dx: 1.0,
            dims: [4, 4, 4],
            local_min: [0.0, 0.0, 0.0],
            transform: DomainTransform::identity(),
            cells: Vec::new(),
        };
        for compression in [BnstCompression::Lossless, BnstCompression::Compact] {
            let bytes = write_bnst_v2_bytes(&snap, compression).expect("write");
            assert_eq!(bytes.len(), BNST_HEADER_LEN);
            assert_eq!(v2_flags(&bytes), 0);
            let read = read_bnst_bytes(&bytes).expect("read");
            assert_eq!(read, snap);
            assert!(read.cells.is_empty());
        }
        let bytes = write_bnst_v2_bytes(&snap, BnstCompression::Lossless).expect("write");
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(read_bnst_bytes(&extra).is_err());
    }

    #[test]
    fn v2_preserves_unsorted_and_duplicate_cells() {
        let snap = CoarseSnapshot {
            frame: 9,
            time_s: 1.25,
            dt: 0.05,
            dx: 0.5,
            dims: [4, 4, 4],
            local_min: [0.0, 0.0, 0.0],
            transform: DomainTransform::identity(),
            cells: vec![
                CoarseCell {
                    ijk: [2, 1, 3],
                    vel_world: [1.0, 2.0, 3.0],
                    occupancy: 0.75,
                },
                CoarseCell {
                    ijk: [0, 0, 0],
                    vel_world: [-1.0, 0.5, 0.25],
                    occupancy: 0.25,
                },
                CoarseCell {
                    ijk: [2, 1, 3],
                    vel_world: [-4.0, 5.0, -6.0],
                    occupancy: 0.5,
                },
                CoarseCell {
                    ijk: [0, 0, 0],
                    vel_world: [0.0, 0.0, 0.0],
                    occupancy: 1.0,
                },
                CoarseCell {
                    ijk: [2, 1, 3],
                    vel_world: [7.0, 8.0, 9.0],
                    occupancy: 0.75,
                },
            ],
        };
        let bytes = write_bnst_v2_bytes(&snap, BnstCompression::Lossless).expect("write");
        let read = read_bnst_bytes(&bytes).expect("read");
        assert_eq!(read, snap);
        assert_eq!(read.cells[0].ijk, [2, 1, 3]);
        assert_eq!(read.cells[2].ijk, [2, 1, 3]);
        assert_eq!(read.cells[4].ijk, [2, 1, 3]);
    }

    #[test]
    fn v2_linear_u64_index_mode_round_trip() {
        let snap = CoarseSnapshot {
            frame: 4,
            time_s: 1.0,
            dt: 0.1,
            dx: 0.5,
            dims: [100_000, 100_000, 10],
            local_min: [0.0, 0.0, 0.0],
            transform: DomainTransform::identity(),
            cells: vec![
                CoarseCell {
                    ijk: [99_999, 99_999, 9],
                    vel_world: [1.0, 2.0, 3.0],
                    occupancy: 1.0,
                },
                CoarseCell {
                    ijk: [0, 0, 0],
                    vel_world: [-1.0, 0.0, 0.5],
                    occupancy: 0.25,
                },
                CoarseCell {
                    ijk: [12_345, 67_890, 4],
                    vel_world: [0.0, -2.5, 1.5],
                    occupancy: 0.5,
                },
            ],
        };
        let bytes = write_bnst_v2_bytes(&snap, BnstCompression::Lossless).expect("write");
        assert_eq!(v2_flags(&bytes) & IDX_MODE_MASK, IDX_LINEAR_U64);
        let read = read_bnst_bytes(&bytes).expect("read");
        assert_eq!(read, snap);
    }

    #[test]
    fn v2_ijk_u32_index_mode_round_trip() {
        let snap = CoarseSnapshot {
            frame: 5,
            time_s: 2.0,
            dt: 0.1,
            dx: 0.5,
            dims: [u32::MAX, u32::MAX, 4],
            local_min: [0.0, 0.0, 0.0],
            transform: DomainTransform::identity(),
            cells: vec![
                CoarseCell {
                    ijk: [u32::MAX - 1, u32::MAX - 1, 3],
                    vel_world: [1.0, 2.0, 3.0],
                    occupancy: 0.75,
                },
                CoarseCell {
                    ijk: [0, 0, 0],
                    vel_world: [0.0, 0.0, 0.0],
                    occupancy: 0.0,
                },
                CoarseCell {
                    ijk: [12_345, 67_890, 2],
                    vel_world: [-1.0, 0.5, -0.25],
                    occupancy: 1.0,
                },
            ],
        };
        let bytes = write_bnst_v2_bytes(&snap, BnstCompression::Lossless).expect("write");
        assert_eq!(v2_flags(&bytes) & IDX_MODE_MASK, IDX_IJK_U32);
        let read = read_bnst_bytes(&bytes).expect("read");
        assert_eq!(read, snap);
    }

    #[test]
    fn v2_hostile_cell_count_is_rejected_without_oom() {
        let snap = sample_snapshot();
        let base = write_bnst_v2_bytes(&snap, BnstCompression::Lossless).expect("write");
        for count in [u64::MAX, 1u64 << 40] {
            let mut bytes = base.clone();
            bytes[84..92].copy_from_slice(&count.to_le_bytes());
            v2_recompute_checksum(&mut bytes);
            let err = read_bnst_bytes(&bytes).expect_err("hostile cell count must be rejected");
            assert!(matches!(err, FluidError::InvalidGeometry(_)));
        }
    }

    #[test]
    fn v2_checksum_flags_and_modes_are_rejected() {
        let snap = sample_snapshot();
        let base = write_bnst_v2_bytes(&snap, BnstCompression::Lossless).expect("write");

        let mut bytes = base.clone();
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        assert!(matches!(
            read_bnst_bytes(&bytes),
            Err(FluidError::InvalidGeometry(_))
        ));
        let mut bytes = base.clone();
        bytes[16] ^= 0x80;
        assert!(matches!(
            read_bnst_bytes(&bytes),
            Err(FluidError::InvalidGeometry(_))
        ));

        let flags = v2_flags(&base);
        for bad_flags in [flags | (1 << 5), flags | (1 << 31)] {
            let mut bytes = base.clone();
            v2_set_flags(&mut bytes, bad_flags);
            assert!(matches!(
                read_bnst_bytes(&bytes),
                Err(FluidError::InvalidGeometry(_))
            ));
        }

        let mut bytes = base.clone();
        v2_set_flags(&mut bytes, (flags & !IDX_MODE_MASK) | IDX_MODE_INVALID);
        assert!(matches!(
            read_bnst_bytes(&bytes),
            Err(FluidError::InvalidGeometry(_))
        ));

        let mut bytes = base.clone();
        v2_set_flags(
            &mut bytes,
            (flags & !OCC_MODE_MASK) | (OCC_MODE_INVALID << OCC_SHIFT),
        );
        assert!(matches!(
            read_bnst_bytes(&bytes),
            Err(FluidError::InvalidGeometry(_))
        ));

        let empty = CoarseSnapshot {
            cells: Vec::new(),
            ..snap
        };
        let mut bytes = write_bnst_v2_bytes(&empty, BnstCompression::Lossless).expect("write");
        v2_set_flags(&mut bytes, IDX_LINEAR_U64);
        assert!(matches!(
            read_bnst_bytes(&bytes),
            Err(FluidError::InvalidGeometry(_))
        ));
    }

    #[test]
    fn v2_palette_validation_rejects_bad_entries_and_indices() {
        let snap = sample_snapshot();
        let base = write_bnst_v2_bytes(&snap, BnstCompression::Lossless).expect("write");
        assert_eq!(
            (v2_flags(&base) & OCC_MODE_MASK) >> OCC_SHIFT,
            OCC_MODE_PALETTE_U8
        );
        let palette_offset = v2_after_index_vel_offset(&base);
        let palette_len =
            u16::from_le_bytes([base[palette_offset], base[palette_offset + 1]]) as usize;
        assert_eq!(palette_len, 2);
        let occ_header = palette_offset + 2 + palette_len * 4;
        assert_eq!(base[occ_header], 0, "small occupancy chunk should be raw");
        let occ_data = occ_header + 9;

        let mut bytes = base.clone();
        bytes[occ_data] = 255;
        v2_recompute_checksum(&mut bytes);
        assert!(matches!(
            read_bnst_bytes(&bytes),
            Err(FluidError::InvalidGeometry(_))
        ));

        let mut bytes = base.clone();
        bytes[palette_offset..palette_offset + 2].copy_from_slice(&0u16.to_le_bytes());
        v2_recompute_checksum(&mut bytes);
        assert!(matches!(
            read_bnst_bytes(&bytes),
            Err(FluidError::InvalidGeometry(_))
        ));

        let mut bytes = base.clone();
        bytes[palette_offset + 2..palette_offset + 6].copy_from_slice(&f32::NAN.to_le_bytes());
        v2_recompute_checksum(&mut bytes);
        assert!(matches!(
            read_bnst_bytes(&bytes),
            Err(FluidError::InvalidGeometry(_))
        ));

        let mut bytes = base;
        bytes[palette_offset + 2..palette_offset + 6].copy_from_slice(&1.5f32.to_le_bytes());
        v2_recompute_checksum(&mut bytes);
        assert!(matches!(
            read_bnst_bytes(&bytes),
            Err(FluidError::InvalidGeometry(_))
        ));
    }

    #[test]
    fn v2_trailing_and_truncated_bytes_are_rejected() {
        let snap = sample_snapshot();
        let base = write_bnst_v2_bytes(&snap, BnstCompression::Lossless).expect("write");

        let mut extra = base.clone();
        extra.push(0);
        v2_recompute_checksum(&mut extra);
        assert!(matches!(
            read_bnst_bytes(&extra),
            Err(FluidError::InvalidGeometry(_))
        ));

        let mut truncated = base.clone();
        truncated.pop();
        v2_recompute_checksum(&mut truncated);
        assert!(matches!(
            read_bnst_bytes(&truncated),
            Err(FluidError::InvalidGeometry(_))
        ));

        assert!(read_bnst_bytes(&base[..base.len() - 1]).is_err());
        assert!(read_bnst_bytes(&base[..BNST_HEADER_LEN - 1]).is_err());

        let mut header_only = base[..BNST_HEADER_LEN].to_vec();
        v2_recompute_checksum(&mut header_only);
        assert!(matches!(
            read_bnst_bytes(&header_only),
            Err(FluidError::InvalidGeometry(_))
        ));
    }
}
