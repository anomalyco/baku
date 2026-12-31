//! Nested coarse-to-fine fluid coupling and the versioned `BNST` v1 binary format.
//!
//! A coarse run exports one snapshot per frame as packed little-endian records;
//! a fine child run reads the parent snapshot, relaxes particles in the
//! boundary band toward the coarse world velocity and seeds cells that the
//! coarse stream indicates should be occupied more densely. No JSON, no
//! arbitrary limits: every length is derived from the header with checked
//! arithmetic and verified against a BLAKE3 checksum.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::error::{FluidError, FluidResult};
use crate::transform::DomainTransform;
use crate::types::GpuParticle;

/// Magic bytes at offset 0 of every `BNST` file.
pub const BNST_MAGIC: [u8; 4] = *b"BNST";
/// Container version understood by this module.
pub const BNST_VERSION: u32 = 1;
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

fn validate_snapshot(snap: &CoarseSnapshot) -> FluidResult<()> {
    if !snap.dx.is_finite() || snap.dx <= 0.0 {
        return Err(FluidError::InvalidGeometry(format!(
            "BNST frame {} has invalid dx {} (must be finite and > 0)",
            snap.frame, snap.dx
        )));
    }
    if !snap.dt.is_finite() {
        return Err(FluidError::InvalidGeometry(format!(
            "BNST frame {} has non-finite dt {}",
            snap.frame, snap.dt
        )));
    }
    if !snap.time_s.is_finite() {
        return Err(FluidError::InvalidGeometry(format!(
            "BNST frame {} has non-finite time_s {}",
            snap.frame, snap.time_s
        )));
    }
    if snap.dims.contains(&0) {
        return Err(FluidError::InvalidGeometry(format!(
            "BNST frame {} has zero grid dimension {:?}",
            snap.frame, snap.dims
        )));
    }
    if snap.local_min.iter().any(|v| !v.is_finite()) {
        return Err(FluidError::InvalidGeometry(format!(
            "BNST frame {} has non-finite local_min {:?}",
            snap.frame, snap.local_min
        )));
    }
    snap.transform.validate().map_err(|e| {
        FluidError::InvalidGeometry(format!(
            "BNST frame {} has invalid transform: {e}",
            snap.frame
        ))
    })?;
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
pub fn write_bnst_bytes(snap: &CoarseSnapshot) -> FluidResult<Vec<u8>> {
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
    push_u32(&mut out, BNST_VERSION);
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

/// Parse and strictly validate one `BNST` v1 snapshot.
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
    if version != BNST_VERSION {
        return Err(FluidError::InvalidGeometry(format!(
            "unsupported BNST version {version}, this build reads version {BNST_VERSION}"
        )));
    }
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

/// Write a coarse snapshot to disk as `BNST` v1.
pub fn write_bnst_file(path: impl AsRef<Path>, snap: &CoarseSnapshot) -> FluidResult<()> {
    let bytes = write_bnst_bytes(snap)?;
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
        let bytes = write_bnst_bytes(&snap).expect("write");
        assert_eq!(bytes.len(), BNST_HEADER_LEN + 2 * BNST_CELL_STRIDE);
        let read = read_bnst_bytes(&bytes).expect("read");
        assert_eq!(read, snap);

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join(snapshot_filename(snap.frame));
        write_bnst_file(&path, &snap).expect("write file");
        let from_file = read_bnst_file(&path).expect("read file");
        assert_eq!(from_file, snap);
    }

    #[test]
    fn checksum_corruption_is_rejected() {
        let snap = sample_snapshot();
        let mut bytes = write_bnst_bytes(&snap).expect("write");
        let last_payload = bytes.len() - 1;
        bytes[last_payload] ^= 0x01;
        assert!(read_bnst_bytes(&bytes).is_err());

        let mut bytes = write_bnst_bytes(&snap).expect("write");
        bytes[16] ^= 0x80;
        assert!(read_bnst_bytes(&bytes).is_err());
    }

    #[test]
    fn trailing_and_truncated_bytes_are_rejected() {
        let snap = sample_snapshot();
        let bytes = write_bnst_bytes(&snap).expect("write");
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(read_bnst_bytes(&extra).is_err());
        assert!(read_bnst_bytes(&bytes[..bytes.len() - 1]).is_err());
        assert!(read_bnst_bytes(&bytes[..BNST_HEADER_LEN - 1]).is_err());
    }

    #[test]
    fn bad_magic_and_version_are_rejected() {
        let snap = sample_snapshot();
        let mut bytes = write_bnst_bytes(&snap).expect("write");
        bytes[0] = b'X';
        assert!(read_bnst_bytes(&bytes).is_err());
        let mut bytes = write_bnst_bytes(&snap).expect("write");
        bytes[4..8].copy_from_slice(&2u32.to_le_bytes());
        assert!(read_bnst_bytes(&bytes).is_err());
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
        let mut bytes = write_bnst_bytes(&snap).expect("write");
        tamper_payload(&mut bytes, 0, 12, f32::NAN.to_le_bytes());
        assert!(read_bnst_bytes(&bytes).is_err());
    }

    #[test]
    fn out_of_bounds_ijk_and_occupancy_are_rejected() {
        let snap = sample_snapshot();
        let mut bytes = write_bnst_bytes(&snap).expect("write");
        tamper_payload(&mut bytes, 0, 0, 99u32.to_le_bytes());
        assert!(read_bnst_bytes(&bytes).is_err());

        let mut bytes = write_bnst_bytes(&snap).expect("write");
        tamper_payload(&mut bytes, 0, 24, 1.5f32.to_le_bytes());
        assert!(read_bnst_bytes(&bytes).is_err());

        // Slight overshoot within epsilon is clamped to 1.0.
        let mut bytes = write_bnst_bytes(&snap).expect("write");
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
        let mut bad = base.clone();
        bad.dims = [0, 4, 4];
        assert!(write_bnst_bytes(&bad).is_err());
        let mut bad = base;
        bad.local_min = [f32::NAN, 0.0, 0.0];
        assert!(write_bnst_bytes(&bad).is_err());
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
}
