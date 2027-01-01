//! CPU-side export of solved fluid surfaces and spray.
//!
//! Four sinks are implemented here, all strictly validated before a single byte
//! reaches the disk. Every entry point consumes the canonical
//! [`FluidMesh`](crate::mesher::FluidMesh) produced by the GPU mesher, so the
//! exporters never define a second, drifting mesh type:
//!
//! * [`write_bfluid_bytes`] / [`read_bfluid_bytes`] — the compact `.bfluid` frame
//!   container used for deterministic playblast/render caches.
//! * [`write_ply_file`] — binary little-endian `.ply` with position, normal and
//!   velocity vertex properties (Houdini/Blender/Cycles motion-blur ready).
//! * [`write_obj_file`] — ASCII `.obj` with `v`, `vn` and `f` records.
//! * [`to_blender_mesh_payload`] — a zero-disk, in-memory payload matching
//!   Blender 5.3's `ba_mesh_upload` C ABI (flat XYZ vertices, flat face indices,
//!   per-face sizes).
//!
//! # `.bfluid` layout (version 1, all integers and floats little-endian)
//!
//! ```text
//! offset  size  field
//! 0       4     magic b"BFLD"
//! 4       4     format version (1)
//! 8       4     frame index
//! 12      4     vertex count  (n)
//! 16      4     index count   (m, a multiple of 3)
//! 20      4     whitewater count (w)
//! 24      12*n  positions  x, y, z    (f32 per vertex)
//! ...     12*n  normals    nx, ny, nz (f32 per vertex)
//! ...     12*n  velocities vx, vy, vz (f32 per vertex)
//! ...     4*m   indices    u32 triangle indices, all < n
//! ...     48*w  whitewater  [`GpuWhitewater`] records (pos_life, vel_kind, meta)
//! ```
//!
//! The container is deliberately header-counted: the reader derives the exact
//! expected length from the counts with checked arithmetic, rejects truncation
//! and trailing garbage, verifies every float is finite and every index is in
//! bounds, so a corrupt cache can never index out of bounds or allocate from a
//! hostile count.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::codec;
use crate::config::CacheCompression;
use crate::error::{FluidError, FluidResult};
use crate::mesher::{
    BALLISTIC_SPHERE_TRIANGLES, BALLISTIC_SPHERE_VERTICES, BallisticSphere, FluidMesh,
    append_ballistic_spheres, compute_normals_with_fallback, sphere_expansion_is_finite,
};
use crate::transform::DomainTransform;
use crate::types::GpuWhitewater;

/// `.bfluid` magic number at byte offset 0.
pub const BFLUID_MAGIC: [u8; 4] = *b"BFLD";
/// Legacy version-1 `.bfluid` container version.
pub const BFLUID_VERSION_V1: u32 = 1;
/// Current version-2 `.bfluid` container version.
pub const BFLUID_VERSION_V2: u32 = 2;
/// `.bfluid` container version written by this module.
pub const BFLUID_VERSION: u32 = BFLUID_VERSION_V2;
/// Size of the fixed version-1 `.bfluid` header in bytes.
pub const BFLUID_HEADER_LEN: usize = 24;
/// Size of the version-2 header prefix preceding the BLAKE3 checksum.
pub const BFLUID_V2_HEADER_PREFIX_LEN: usize = 64;
/// Size of the version-2 BLAKE3-256 header checksum.
pub const BFLUID_V2_CHECKSUM_LEN: usize = 32;
/// Size of the fixed version-2 `.bfluid` header in bytes.
pub const BFLUID_V2_HEADER_LEN: usize = BFLUID_V2_HEADER_PREFIX_LEN + BFLUID_V2_CHECKSUM_LEN;
/// Stride of one whitewater record inside a version-1 `.bfluid` payload.
pub const BFLUID_WHITEWATER_STRIDE: usize = 48;

/// Version-2 flag: MC positions use quantized `i32` delta-shuffled coordinates.
pub const BFLUID_V2_FLAG_POS_QUANTIZED: u32 = 1 << 0;
/// Version-2 flag: MC normals are recomputed from decoded geometry.
pub const BFLUID_V2_FLAG_RECOMPUTE_NORMALS: u32 = 1 << 1;
/// Version-2 flag: MC normals use octahedral signed-normalized 16-bit pairs.
pub const BFLUID_V2_FLAG_NORMALS_OCT16: u32 = 1 << 2;
/// Version-2 flag: MC velocities use `f16` XOR-delta shuffled planes.
pub const BFLUID_V2_FLAG_VEL_F16: u32 = 1 << 3;
/// Version-2 flag: a packed 2-bit per-triangle meshopt corner-rotation chunk follows.
pub const BFLUID_V2_FLAG_INDEX_ROTATIONS: u32 = 1 << 4;
/// Version-2 flag: ballistic spheres use quantized centres, `f16` radii and velocities.
pub const BFLUID_V2_FLAG_SPHERES_QUANTIZED: u32 = 1 << 5;
/// Version-2 flag: whitewater positions use quantized `i32` delta-shuffled coordinates.
pub const BFLUID_V2_FLAG_WW_POS_QUANTIZED: u32 = 1 << 6;
/// Version-2 flag: whitewater velocities use `f16` XOR-delta shuffled planes.
pub const BFLUID_V2_FLAG_WW_VEL_F16: u32 = 1 << 7;
/// Version-2 flag: whitewater radii use a shared `u16` quantization step.
pub const BFLUID_V2_FLAG_WW_RADIUS_U16: u32 = 1 << 8;
/// Version-2 flag: whitewater initial lifetimes use `f16` plus a cap sentinel.
pub const BFLUID_V2_FLAG_WW_LIFETIME_F16: u32 = 1 << 9;
/// Version-2 flag: whitewater remaining lifetimes are derived from one drop time.
pub const BFLUID_V2_FLAG_WW_DERIVE_LIFE: u32 = 1 << 10;
/// Version-2 flag: whitewater stable pool slots use `u32` delta-shuffled values.
pub const BFLUID_V2_FLAG_WW_SLOT_U32_DELTA: u32 = 1 << 11;
/// Version-2 flag: sparse `oct16` normal overrides applied after
/// [`BFLUID_V2_FLAG_RECOMPUTE_NORMALS`] for vertices whose quantized
/// recomputed normal deviates from the authored normal.
pub const BFLUID_V2_FLAG_NORMAL_OVERRIDES: u32 = 1 << 12;
const BFLUID_V2_KNOWN_FLAGS: u32 = (1 << 13) - 1;
const BFLUID_V2_WW_FLAGS: u32 = BFLUID_V2_FLAG_WW_POS_QUANTIZED
    | BFLUID_V2_FLAG_WW_VEL_F16
    | BFLUID_V2_FLAG_WW_RADIUS_U16
    | BFLUID_V2_FLAG_WW_LIFETIME_F16
    | BFLUID_V2_FLAG_WW_DERIVE_LIFE
    | BFLUID_V2_FLAG_WW_SLOT_U32_DELTA;
const BFLUID_V2_MC_VERTEX_FLAGS: u32 = BFLUID_V2_FLAG_POS_QUANTIZED
    | BFLUID_V2_FLAG_RECOMPUTE_NORMALS
    | BFLUID_V2_FLAG_NORMALS_OCT16
    | BFLUID_V2_FLAG_NORMAL_OVERRIDES
    | BFLUID_V2_FLAG_VEL_F16;
const WW_LIFETIME_CAP_SENTINEL: u16 = 0xFFFF;

/// Bytes of position/normal/velocity data stored per vertex (3 floats each).
const VERTEX_STRIDE: usize = 36;
/// Bytes of one `u32` triangle index.
const INDEX_STRIDE: usize = 4;

/// Exact "is this exactly 0, 1 or 2" test for the whitewater kind lane.
///
/// Written through `total_cmp` so no float equality lint fires and NaN/Inf are
/// rejected without panicking.
fn whitewater_kind_is_valid(kind: f32) -> bool {
    let rounded = kind as i32;
    (0..=2).contains(&rounded) && kind.total_cmp(&(rounded as f32)).is_eq()
}

/// Shorthand for a geometry/format failure.
fn invalid_geometry<T>(message: impl Into<String>) -> FluidResult<T> {
    Err(FluidError::InvalidGeometry(message.into()))
}

/// A single vectorizable reduction on the hot path; find the bad component
/// for diagnostics only if a column actually contains a NaN or infinity.
pub(crate) fn all_finite(values: &[f32]) -> bool {
    let mut finite = true;
    for &value in values {
        finite &= value.is_finite();
    }
    finite
}

/// Validate a mesher mesh before export.
///
/// Rejects mismatched parallel-array lengths, non-triangle index lists,
/// non-finite positions/normals/velocities and indices that point past the
/// vertex arrays. Every exporter calls this first, so a bad GPU readback fails
/// with a descriptive [`FluidError::InvalidGeometry`] instead of writing garbage.
pub fn validate_mesh(mesh: &FluidMesh) -> FluidResult<()> {
    let vertex_count = mesh.positions.len();
    if mesh.normals.len() != vertex_count {
        return invalid_geometry(format!(
            "mesh has {vertex_count} positions but {} normals",
            mesh.normals.len()
        ));
    }
    if mesh.velocities.len() != vertex_count {
        return invalid_geometry(format!(
            "mesh has {vertex_count} positions but {} velocities",
            mesh.velocities.len()
        ));
    }

    if !mesh.indices.len().is_multiple_of(3) {
        return invalid_geometry(format!(
            "mesh has {} indices, which is not a multiple of 3 (triangles only)",
            mesh.indices.len()
        ));
    }

    for (name, values) in [
        ("position", mesh.positions.as_flattened()),
        ("normal", mesh.normals.as_flattened()),
        ("velocity", mesh.velocities.as_flattened()),
    ] {
        if !all_finite(values) {
            let i = values.iter().position(|v| !v.is_finite()).unwrap();
            return invalid_geometry(format!(
                "mesh vertex {} {name} component {} is not finite ({})",
                i / 3,
                i % 3,
                values[i]
            ));
        }
    }

    if let Some(i) = mesh
        .indices
        .iter()
        .position(|&v| v as usize >= vertex_count)
    {
        return invalid_geometry(format!(
            "mesh triangle {} corner {} indexes vertex {}, but only {vertex_count} vertices exist",
            i / 3,
            i % 3,
            mesh.indices[i]
        ));
    }

    Ok(())
}

/// One exported simulation frame: surface mesh plus surviving spray/foam/bubbles.
#[derive(Debug, Clone, Default)]
pub struct BfluidFrame {
    /// Simulation frame index this payload was extracted from.
    pub frame: u32,
    /// Extracted surface mesh.
    pub mesh: FluidMesh,
    /// Active secondary whitewater particles.
    pub whitewater: Vec<GpuWhitewater>,
}

/// Options controlling `BFLD` version-2 cache encoding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BfluidWriteOptions {
    pub compression: CacheCompression,
    /// Quantization step in metres for visually lossless positions (typically
    /// `surface_dx / 1024.0`). When `None`, derives ~1 ppm of AABB extent.
    pub pos_step: Option<f32>,
    /// Rigid domain transform stored in the v2 header (used for oriented
    /// ballistic-sphere expansion and degenerate-normal fallback).
    pub transform: DomainTransform,
    /// Optional solver `drop_time` for deriving whitewater `life`.
    pub ww_drop_time: Option<f32>,
    /// Optional exact solver whitewater radius quantum (`radius_limit / 4095.0`).
    pub ww_radius_step: Option<f32>,
    /// Optional solver whitewater lifetime cap (`lifetime_s`).
    pub ww_lifetime_cap: Option<f32>,
}

impl Default for BfluidWriteOptions {
    fn default() -> Self {
        Self {
            compression: CacheCompression::VisuallyLossless,
            pos_step: None,
            transform: DomainTransform::identity(),
            ww_drop_time: None,
            ww_radius_step: None,
            ww_lifetime_cap: None,
        }
    }
}

impl BfluidWriteOptions {
    /// Bit-exact round-trip options.
    #[must_use]
    pub fn lossless() -> Self {
        Self {
            compression: CacheCompression::Lossless,
            ..Self::default()
        }
    }
}

/// Parsed header of a version-1 or version-2 `.bfluid` frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BfluidHeader {
    pub version: u32,
    pub frame: u32,
    pub mc_vertices: usize,
    pub mc_indices: usize,
    pub sphere_count: usize,
    pub whitewater_count: usize,
    pub flags: u32,
    pub transform: DomainTransform,
}

impl BfluidHeader {
    /// Total mesh vertices after expanding ballistic spheres.
    pub fn expanded_vertices(&self) -> Option<usize> {
        self.sphere_count
            .checked_mul(BALLISTIC_SPHERE_VERTICES)?
            .checked_add(self.mc_vertices)
    }

    /// Total mesh triangles after expanding ballistic spheres.
    pub fn expanded_triangles(&self) -> Option<usize> {
        self.sphere_count
            .checked_mul(BALLISTIC_SPHERE_TRIANGLES)?
            .checked_add(self.mc_indices / 3)
    }
}

/// Parsed `.bfluid` frame with ballistic spheres left unexpanded.
#[derive(Debug, Clone, Default)]
pub struct BfluidParts {
    pub version: u32,
    pub frame: u32,
    pub mesh: FluidMesh,
    pub ballistic_spheres: Vec<BallisticSphere>,
    pub whitewater: Vec<GpuWhitewater>,
    pub transform: DomainTransform,
}

impl BfluidParts {
    /// Expand the unexpanded ballistic spheres onto the surface mesh.
    pub fn into_frame(mut self) -> FluidResult<BfluidFrame> {
        append_ballistic_spheres(&mut self.mesh, &self.ballistic_spheres, &self.transform)?;
        Ok(BfluidFrame {
            frame: self.frame,
            mesh: self.mesh,
            whitewater: self.whitewater,
        })
    }
}

// ---------------------------------------------------------------------------
// little-endian primitives
// ---------------------------------------------------------------------------

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_f32(out: &mut Vec<u8>, value: f32) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// All .bfluid columns consist of consecutive 32-bit words. Bulk-copying on
/// little-endian hosts avoids a per-component encode/decode loop for every
/// vertex and whitewater particle without changing a byte of the v1 format.
fn push_column<T: bytemuck::Pod>(out: &mut Vec<u8>, items: &[T]) {
    #[cfg(target_endian = "little")]
    out.extend_from_slice(bytemuck::cast_slice(items));
    #[cfg(target_endian = "big")]
    for &word in bytemuck::cast_slice::<T, u32>(items) {
        push_u32(out, word);
    }
}

/// Reject non-finite lanes and unknown whitewater kinds before encoding.
fn validate_whitewater(particles: &[GpuWhitewater]) -> FluidResult<()> {
    for (index, particle) in particles.iter().enumerate() {
        let fields: [(&str, &[f32; 4]); 3] = [
            ("position/lifetime", &particle.pos_life),
            ("velocity/kind", &particle.vel_kind),
            ("metadata", &particle.meta),
        ];
        for (name, lanes) in fields {
            if let Some(lane) = lanes.iter().position(|component| !component.is_finite()) {
                return invalid_geometry(format!(
                    "whitewater particle {index} {name} component {lane} is not finite ({})",
                    lanes[lane]
                ));
            }
        }
        let kind = particle.vel_kind[3];
        if !whitewater_kind_is_valid(kind) {
            return invalid_geometry(format!(
                "whitewater particle {index} has kind {kind}, expected 0 (spray), 1 (foam) or 2 (bubble)"
            ));
        }
    }
    Ok(())
}

/// Exact payload size (excluding the header) for the given counts.
fn bfluid_payload_len(
    vertex_count: u32,
    index_count: u32,
    whitewater_count: u32,
) -> FluidResult<usize> {
    let vertices = (vertex_count as usize)
        .checked_mul(VERTEX_STRIDE)
        .ok_or_else(|| {
            FluidError::InvalidGeometry(".bfluid vertex payload overflows usize".to_string())
        })?;
    let indices = (index_count as usize)
        .checked_mul(INDEX_STRIDE)
        .ok_or_else(|| {
            FluidError::InvalidGeometry(".bfluid index payload overflows usize".to_string())
        })?;
    let whitewater = (whitewater_count as usize)
        .checked_mul(BFLUID_WHITEWATER_STRIDE)
        .ok_or_else(|| {
            FluidError::InvalidGeometry(".bfluid whitewater payload overflows usize".to_string())
        })?;
    vertices
        .checked_add(indices)
        .and_then(|total| total.checked_add(whitewater))
        .ok_or_else(|| {
            FluidError::InvalidGeometry(".bfluid payload size overflows usize".to_string())
        })
}

/// Add the fixed header length to a payload length with overflow checking.
fn bfluid_total_len(payload: usize) -> FluidResult<usize> {
    BFLUID_HEADER_LEN.checked_add(payload).ok_or_else(|| {
        FluidError::InvalidGeometry(".bfluid frame size overflows usize".to_string())
    })
}

// ---------------------------------------------------------------------------
// .bfluid v2 helpers and whitewater scalar planning
// ---------------------------------------------------------------------------

fn validate_export_transform(transform: &DomainTransform) -> FluidResult<()> {
    transform.validate().map_err(|error| {
        FluidError::InvalidGeometry(format!(".bfluid v2 transform is invalid: {error}"))
    })
}

fn validate_ballistic_spheres(
    spheres: &[BallisticSphere],
    transform: &DomainTransform,
) -> FluidResult<()> {
    for (index, sphere) in spheres.iter().enumerate() {
        if let Some(axis) = sphere.centre.iter().position(|value| !value.is_finite()) {
            return invalid_geometry(format!(
                "ballistic sphere {index} centre component {axis} is not finite ({})",
                sphere.centre[axis]
            ));
        }
        if let Some(axis) = sphere.velocity.iter().position(|value| !value.is_finite()) {
            return invalid_geometry(format!(
                "ballistic sphere {index} velocity component {axis} is not finite ({})",
                sphere.velocity[axis]
            ));
        }
        if !sphere.radius.is_finite() || sphere.radius < 0.0 {
            return invalid_geometry(format!(
                "ballistic sphere {index} radius {} must be finite and >= 0",
                sphere.radius
            ));
        }
        if !sphere_expansion_is_finite(sphere, transform) {
            return invalid_geometry(format!(
                "ballistic sphere {index} expands to non-finite vertex coordinates"
            ));
        }
    }
    Ok(())
}

fn checked_column_bytes(count: usize, stride: usize, label: &str) -> FluidResult<usize> {
    count
        .checked_mul(stride)
        .ok_or_else(|| FluidError::InvalidGeometry(format!("{label}: byte length overflows usize")))
}

fn normal_fallback(transform: &DomainTransform) -> [f32; 3] {
    if transform.is_identity() {
        [0.0, 0.0, 1.0]
    } else {
        transform.dir_local_to_world([0.0, 0.0, 1.0])
    }
}

#[derive(Clone, Copy)]
struct QuantizedMeta {
    origin: [f32; 3],
    step: f32,
}

#[derive(Clone, Copy)]
struct SphereQuantizedMeta {
    origin: [f32; 3],
    step: f32,
    radius_scale: f32,
}

fn validate_quantized_meta(origin: [f32; 3], step: f32, label: &str) -> FluidResult<()> {
    if origin.iter().any(|value| !value.is_finite()) {
        return invalid_geometry(format!("{label}: quantization origin must be finite"));
    }
    if !step.is_finite() || step <= 0.0 {
        return invalid_geometry(format!(
            "{label}: quantization step must be finite and > 0, got {step}"
        ));
    }
    Ok(())
}

fn read_quantized_meta(
    bytes: &[u8],
    offset: &mut usize,
    label: &str,
) -> FluidResult<QuantizedMeta> {
    let origin = [
        codec::read_f32_le(bytes, offset, label)?,
        codec::read_f32_le(bytes, offset, label)?,
        codec::read_f32_le(bytes, offset, label)?,
    ];
    let step = codec::read_f32_le(bytes, offset, label)?;
    validate_quantized_meta(origin, step, label)?;
    Ok(QuantizedMeta { origin, step })
}

fn decode_ww_radius_u16(code: u16, step: f32) -> f32 {
    f32::from(code) * step
}

fn ww_derived_life(lifetime: f32, birth: f32, drop_time: f32) -> f32 {
    lifetime - (drop_time - birth).max(0.0)
}

struct WwRadiusPlan {
    step: f32,
    codes: Vec<u16>,
}

struct WwLifetimePlan {
    cap: f32,
    codes: Vec<u16>,
    decoded: Vec<f32>,
}

struct WwLifePlan {
    drop_time: f32,
}
struct WwScalarPlans {
    radius: Option<WwRadiusPlan>,
    lifetime: Option<WwLifetimePlan>,
    life: Option<WwLifePlan>,
    decoded_lifetimes: Vec<f32>,
}

fn plan_ww_radius(
    particles: &[GpuWhitewater],
    options: &BfluidWriteOptions,
) -> Option<WwRadiusPlan> {
    if particles.is_empty() {
        return None;
    }
    if let Some(step) = options
        .ww_radius_step
        .filter(|step| step.is_finite() && *step > 0.0)
    {
        let step_d = f64::from(step);
        let mut codes = Vec::with_capacity(particles.len());
        let mut exact = true;
        for particle in particles {
            let radius = particle.meta[0];
            let q = (f64::from(radius) / step_d).round();
            if !(0.0..=65535.0).contains(&q)
                || ((q as u16 as f32) * step).to_bits() != radius.to_bits()
            {
                exact = false;
                break;
            }
            codes.push(q as u16);
        }
        if exact {
            return Some(WwRadiusPlan { step, codes });
        }
    }
    if !matches!(options.compression, CacheCompression::VisuallyLossless) {
        return None;
    }
    if particles
        .iter()
        .any(|particle| !particle.meta[0].is_finite() || particle.meta[0] < 0.0)
    {
        return None;
    }
    let mut max_r = 0.0_f32;
    let mut min_pos_r = 0.0_f32;
    let mut has_pos = false;
    for particle in particles {
        let radius = particle.meta[0];
        if radius > max_r {
            max_r = radius;
        }
        if radius > 0.0 && (!has_pos || radius < min_pos_r) {
            min_pos_r = radius;
            has_pos = true;
        }
    }
    if max_r == 0.0 {
        return Some(WwRadiusPlan {
            step: 1.0,
            codes: vec![0u16; particles.len()],
        });
    }
    let step = (f64::from(max_r) / 65535.0) as f32;
    if !step.is_finite() || step <= 0.0 {
        return None;
    }
    if has_pos && min_pos_r < step * 0.5 {
        return None;
    }
    let mut codes = Vec::with_capacity(particles.len());
    for particle in particles {
        let radius = particle.meta[0];
        let code = if radius == 0.0 {
            0u16
        } else {
            let q = (f64::from(radius) / f64::from(step)).round();
            if !q.is_finite() || !(1.0..=65535.0).contains(&q) {
                return None;
            }
            let code = q as u16;
            let decoded = (code as f32) * step;
            if !decoded.is_finite() || decoded <= 0.0 {
                return None;
            }
            code
        };
        codes.push(code);
    }
    Some(WwRadiusPlan { step, codes })
}

fn plan_ww_lifetime(
    particles: &[GpuWhitewater],
    options: &BfluidWriteOptions,
) -> Option<WwLifetimePlan> {
    if particles.is_empty() {
        return None;
    }
    let cap = if let Some(cap) = options.ww_lifetime_cap.filter(|cap| cap.is_finite()) {
        cap
    } else {
        let mut max_lifetime = f32::NEG_INFINITY;
        for particle in particles {
            if particle.meta[1].is_finite() {
                max_lifetime = max_lifetime.max(particle.meta[1]);
            }
        }
        if !max_lifetime.is_finite() {
            return None;
        }
        max_lifetime
    };
    let visually_lossless = matches!(options.compression, CacheCompression::VisuallyLossless);
    let mut codes = Vec::with_capacity(particles.len());
    let mut decoded = Vec::with_capacity(particles.len());
    for (index, particle) in particles.iter().enumerate() {
        let lifetime = particle.meta[1];
        if !lifetime.is_finite() {
            return None;
        }
        let (code, decoded_lifetime) = if lifetime.to_bits() == cap.to_bits() {
            (WW_LIFETIME_CAP_SENTINEL, cap)
        } else {
            let bits = codec::f32_to_f16_finite(lifetime)?;
            let value =
                codec::f16_bits_to_f32_finite(bits, "bfluid v2 whitewater lifetimes", index)
                    .ok()?;
            (bits, value)
        };
        if visually_lossless {
            if lifetime > 0.0 && decoded_lifetime <= 0.0 {
                return None;
            }
        } else if decoded_lifetime.to_bits() != lifetime.to_bits() {
            return None;
        }
        codes.push(code);
        decoded.push(decoded_lifetime);
    }
    Some(WwLifetimePlan {
        cap,
        codes,
        decoded,
    })
}

fn plan_ww_life(
    particles: &[GpuWhitewater],
    decoded_lifetimes: &[f32],
    options: &BfluidWriteOptions,
) -> Option<WwLifePlan> {
    if particles.is_empty() || decoded_lifetimes.len() != particles.len() {
        return None;
    }
    let drop_time = if let Some(drop_time) = options.ww_drop_time.filter(|time| time.is_finite()) {
        drop_time
    } else {
        let mut candidate = None;
        for particle in particles {
            if particle.pos_life[3] < particle.meta[1] {
                let time = particle.meta[2] + (particle.meta[1] - particle.pos_life[3]);
                if time.is_finite() {
                    candidate = Some(time);
                    break;
                }
            }
        }
        candidate?
    };
    if !drop_time.is_finite() {
        return None;
    }
    let visually_lossless = matches!(options.compression, CacheCompression::VisuallyLossless);
    for (particle, &lifetime) in particles.iter().zip(decoded_lifetimes) {
        let remaining = ww_derived_life(lifetime, particle.meta[2], drop_time);
        if !remaining.is_finite() {
            return None;
        }
        if visually_lossless {
            if (remaining > 0.0) != (particle.pos_life[3] > 0.0) {
                return None;
            }
            let tolerance = 1e-4 * particle.meta[1].abs().max(1.0);
            if (remaining - particle.pos_life[3]).abs() > tolerance {
                return None;
            }
        } else if remaining.to_bits() != particle.pos_life[3].to_bits() {
            return None;
        }
    }
    Some(WwLifePlan { drop_time })
}

fn plan_ww_scalars(particles: &[GpuWhitewater], options: &BfluidWriteOptions) -> WwScalarPlans {
    let mut decoded_lifetimes = Vec::with_capacity(particles.len());
    for particle in particles {
        decoded_lifetimes.push(particle.meta[1]);
    }
    let radius = plan_ww_radius(particles, options);
    let mut lifetime = plan_ww_lifetime(particles, options);
    if let Some(plan) = &lifetime {
        decoded_lifetimes.copy_from_slice(&plan.decoded);
    }
    let mut life = plan_ww_life(particles, &decoded_lifetimes, options);
    if matches!(options.compression, CacheCompression::VisuallyLossless)
        && life.is_none()
        && let Some(plan) = &lifetime
    {
        let mismatch = particles
            .iter()
            .zip(&plan.decoded)
            .any(|(particle, &lt_q)| {
                particle.pos_life[3] <= particle.meta[1] + 1e-5
                    && particle.pos_life[3] > lt_q + 1e-5
            });
        if mismatch {
            lifetime = None;
            for (decoded, particle) in decoded_lifetimes.iter_mut().zip(particles) {
                *decoded = particle.meta[1];
            }
            life = plan_ww_life(particles, &decoded_lifetimes, options);
        }
    }
    WwScalarPlans {
        radius,
        lifetime,
        life,
        decoded_lifetimes,
    }
}

/// Update whitewater scalar lanes in-place to the exact values a visually
/// lossless v2 cache would decode, using the same shared planning decisions as
/// the encoder.
pub(crate) fn apply_whitewater_scalar_quantization(
    points: &mut [GpuWhitewater],
    options: &BfluidWriteOptions,
) {
    if points.is_empty() || matches!(options.compression, CacheCompression::Lossless) {
        return;
    }
    let plans = plan_ww_scalars(points, options);
    for (index, point) in points.iter_mut().enumerate() {
        if let Some(plan) = &plans.radius {
            point.meta[0] = decode_ww_radius_u16(plan.codes[index], plan.step);
        }
        if let Some(plan) = &plans.lifetime {
            point.meta[1] = plan.decoded[index];
        }
        if let Some(plan) = &plans.life {
            point.pos_life[3] = ww_derived_life(
                plans.decoded_lifetimes[index],
                point.meta[2],
                plan.drop_time,
            );
        }
    }
}

struct QuantizedSpheres {
    origin: [f32; 3],
    step: f32,
    radius_scale: f32,
    centre_planes: [Vec<u8>; 3],
    radius_bits: Vec<u16>,
    velocity_planes: [Vec<u8>; 3],
}

fn plan_quantized_spheres(
    spheres: &[BallisticSphere],
    options: &BfluidWriteOptions,
) -> Option<QuantizedSpheres> {
    if spheres.is_empty() {
        return None;
    }
    let mut centres =
        codec::try_vec_with_capacity::<[f32; 3]>(spheres.len(), "bfluid v2 sphere centres").ok()?;
    for sphere in spheres {
        centres.push(sphere.centre);
    }
    let step = options
        .pos_step
        .or_else(|| codec::auto_pos_step(&centres))?;
    let (origin, centre_planes) = codec::try_encode_quantized_vec3(&centres, step)?;
    let max_radius = spheres
        .iter()
        .map(|sphere| sphere.radius)
        .fold(0.0_f32, f32::max);
    let radius_scale = if max_radius == 0.0 {
        1.0
    } else {
        codec::scaled_f16_scale(max_radius)?
    };
    let mut radius_bits =
        codec::try_vec_with_capacity::<u16>(spheres.len(), "bfluid v2 sphere radii").ok()?;
    for (index, sphere) in spheres.iter().enumerate() {
        let bits = codec::quantize_scaled_f16(sphere.radius, radius_scale, false)?;
        let decoded =
            codec::dequantize_scaled_f16(bits, radius_scale, "bfluid v2 sphere radii", index)
                .ok()?;
        if sphere.radius > 0.0 && decoded <= 0.0 {
            return None;
        }
        let step_d = f64::from(step);
        let mut qcentre = [0.0f32; 3];
        for a in 0..3 {
            let orig_d = f64::from(origin[a]);
            let q = ((f64::from(sphere.centre[a]) - orig_d) / step_d).round() as i32;
            qcentre[a] = (orig_d + f64::from(q) * step_d) as f32;
        }
        let candidate = BallisticSphere {
            centre: qcentre,
            radius: decoded,
            velocity: [0.0; 3],
        };
        if !sphere_expansion_is_finite(&candidate, &options.transform) {
            return None;
        }
        radius_bits.push(bits);
    }
    let vx = codec::try_encode_f16_xor_shuf_iter(
        spheres.len(),
        spheres.iter().map(|sphere| sphere.velocity[0]),
    )?;
    let vy = codec::try_encode_f16_xor_shuf_iter(
        spheres.len(),
        spheres.iter().map(|sphere| sphere.velocity[1]),
    )?;
    let vz = codec::try_encode_f16_xor_shuf_iter(
        spheres.len(),
        spheres.iter().map(|sphere| sphere.velocity[2]),
    )?;
    Some(QuantizedSpheres {
        origin,
        step,
        radius_scale,
        centre_planes,
        radius_bits,
        velocity_planes: [vx, vy, vz],
    })
}

fn whitewater_slots_exact(particles: &[GpuWhitewater]) -> bool {
    particles.iter().all(|particle| {
        let slot = particle.meta[3];
        (0.0..4_294_967_296.0_f32).contains(&slot)
            && ((slot as u32) as f32).to_bits() == slot.to_bits()
    })
}

// ---------------------------------------------------------------------------
// .bfluid v1 encoding
// ---------------------------------------------------------------------------

/// Serialize one frame into the legacy version-1 `.bfluid` byte container.
///
/// Rejects oversized counts, non-finite floats, out-of-bounds indices and a
/// non-triangle index list before allocating the output buffer.
pub fn write_bfluid_v1_bytes(frame: &BfluidFrame) -> FluidResult<Vec<u8>> {
    validate_mesh(&frame.mesh)?;
    validate_whitewater(&frame.whitewater)?;

    let vertex_count = u32::try_from(frame.mesh.positions.len()).map_err(|_| {
        FluidError::InvalidGeometry(format!(
            "mesh has {} vertices, more than the .bfluid header can address",
            frame.mesh.positions.len()
        ))
    })?;
    let index_count = u32::try_from(frame.mesh.indices.len()).map_err(|_| {
        FluidError::InvalidGeometry(format!(
            "mesh has {} indices, more than the .bfluid header can address",
            frame.mesh.indices.len()
        ))
    })?;
    let whitewater_count = u32::try_from(frame.whitewater.len()).map_err(|_| {
        FluidError::InvalidGeometry(format!(
            "frame {} has {} whitewater particles, more than the .bfluid header can address",
            frame.frame,
            frame.whitewater.len()
        ))
    })?;

    let payload = bfluid_payload_len(vertex_count, index_count, whitewater_count)?;
    let total = bfluid_total_len(payload)?;

    let mut out: Vec<u8> = Vec::with_capacity(total);
    out.extend_from_slice(&BFLUID_MAGIC);
    push_u32(&mut out, BFLUID_VERSION_V1);
    push_u32(&mut out, frame.frame);
    push_u32(&mut out, vertex_count);
    push_u32(&mut out, index_count);
    push_u32(&mut out, whitewater_count);

    push_column(&mut out, &frame.mesh.positions);
    push_column(&mut out, &frame.mesh.normals);
    push_column(&mut out, &frame.mesh.velocities);
    push_column(&mut out, &frame.mesh.indices);
    push_column(&mut out, &frame.whitewater);

    debug_assert_eq!(out.len(), total);
    Ok(out)
}

// ---------------------------------------------------------------------------
// .bfluid v2 encoding
// ---------------------------------------------------------------------------

enum V2Entry {
    Inline(Vec<u8>),
    Chunk(usize),
}

fn push_raw(entries: &mut Vec<V2Entry>, raws: &mut Vec<Vec<u8>>, raw: Vec<u8>) {
    let index = raws.len();
    raws.push(raw);
    entries.push(V2Entry::Chunk(index));
}

fn push_f32_metadata(values: &[f32]) -> V2Entry {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &value in values {
        push_f32(&mut bytes, value);
    }
    V2Entry::Inline(bytes)
}

/// Serialize one frame and optional ballistic spheres into `BFLD` v2 bytes.
pub fn write_bfluid_v2_bytes(
    frame: &BfluidFrame,
    ballistic_spheres: &[BallisticSphere],
    options: &BfluidWriteOptions,
) -> FluidResult<Vec<u8>> {
    validate_mesh(&frame.mesh)?;
    validate_whitewater(&frame.whitewater)?;
    validate_export_transform(&options.transform)?;
    validate_ballistic_spheres(ballistic_spheres, &options.transform)?;
    if let Some(step) = options.pos_step
        && (!step.is_finite() || step <= 0.0)
    {
        return invalid_geometry(format!(
            ".bfluid v2 pos_step must be finite and > 0, got {step}"
        ));
    }

    let vertex_count = u32::try_from(frame.mesh.positions.len()).map_err(|_| {
        FluidError::InvalidGeometry(format!(
            "mesh has {} vertices, more than the .bfluid header can address",
            frame.mesh.positions.len()
        ))
    })?;
    let index_count = u32::try_from(frame.mesh.indices.len()).map_err(|_| {
        FluidError::InvalidGeometry(format!(
            "mesh has {} indices, more than the .bfluid header can address",
            frame.mesh.indices.len()
        ))
    })?;
    let whitewater_count = u32::try_from(frame.whitewater.len()).map_err(|_| {
        FluidError::InvalidGeometry(format!(
            "frame {} has {} whitewater particles, more than the .bfluid header can address",
            frame.frame,
            frame.whitewater.len()
        ))
    })?;
    let sphere_count = u32::try_from(ballistic_spheres.len()).map_err(|_| {
        FluidError::InvalidGeometry(format!(
            "frame {} has {} ballistic spheres, more than the .bfluid header can address",
            frame.frame,
            ballistic_spheres.len()
        ))
    })?;

    let sphere_vertex_span = u32::try_from(BALLISTIC_SPHERE_VERTICES).map_err(|_| {
        FluidError::InvalidGeometry("ballistic sphere vertex span does not fit u32".into())
    })?;
    sphere_count
        .checked_mul(sphere_vertex_span)
        .and_then(|extra| vertex_count.checked_add(extra))
        .ok_or_else(|| {
            FluidError::InvalidGeometry(format!(
                ".bfluid v2 frame {} expanded vertex count exceeds u32",
                frame.frame
            ))
        })?;
    let sphere_index_span = BALLISTIC_SPHERE_TRIANGLES.checked_mul(3).ok_or_else(|| {
        FluidError::InvalidGeometry("ballistic sphere index span overflows usize".into())
    })?;
    ballistic_spheres
        .len()
        .checked_mul(sphere_index_span)
        .and_then(|extra| frame.mesh.indices.len().checked_add(extra))
        .ok_or_else(|| {
            FluidError::InvalidGeometry(format!(
                ".bfluid v2 frame {} expanded index count overflows usize",
                frame.frame
            ))
        })?;

    let visually_lossless = matches!(options.compression, CacheCompression::VisuallyLossless);
    let vertex_count_usize = frame.mesh.positions.len();
    let index_count_usize = frame.mesh.indices.len();
    let whitewater_count_usize = frame.whitewater.len();
    let sphere_count_usize = ballistic_spheres.len();

    let mut entries: Vec<V2Entry> = Vec::new();
    let mut raws: Vec<Vec<u8>> = Vec::new();
    let mut flags = 0u32;

    // Pre-encode MC indices so visually lossless normal verification inspects
    // the exact decoded triangle corner order alongside decoded positions.
    let mut encoded_indices: Option<(Vec<u8>, Option<Vec<u8>>)> = None;
    let mut decoded_indices_for_normals: Option<Vec<u32>> = None;
    if index_count_usize > 0 {
        let bound = meshoptimizer::encode_index_buffer_bound(index_count_usize, vertex_count_usize)
            .map_err(|error| {
                FluidError::InvalidGeometry(format!(
                    "meshopt index bound calculation failed: {error}"
                ))
            })?;
        let mut buffer = codec::try_vec_repeat(0u8, bound, "bfluid v2 meshopt indices")?;
        let len = meshoptimizer::encode_index_buffer(
            &mut buffer,
            bound,
            &frame.mesh.indices,
            index_count_usize,
        )
        .map_err(|error| {
            FluidError::InvalidGeometry(format!("meshopt index encoding failed: {error}"))
        })?;
        if len == 0 {
            return invalid_geometry(".bfluid v2 meshopt index encoder produced zero bytes");
        }
        buffer.truncate(len);
        let mut check =
            codec::try_vec_repeat(0u32, index_count_usize, "bfluid v2 meshopt check")?;
        meshoptimizer::decode_index_buffer(
            &mut check,
            index_count_usize,
            &buffer,
            buffer.len(),
        )
        .map_err(|error| {
            FluidError::InvalidGeometry(format!("meshopt index verification failed: {error}"))
        })?;
        let mut rotation_chunk = None;
        if visually_lossless {
            decoded_indices_for_normals = Some(check);
        } else {
            let triangle_count = index_count_usize / 3;
            let mut rotations =
                codec::try_vec_repeat(0u8, triangle_count.div_ceil(4), "bfluid v2 rotations")?;
            let mut any = false;
            for triangle in 0..triangle_count {
                let base = triangle * 3;
                let original = [
                    frame.mesh.indices[base],
                    frame.mesh.indices[base + 1],
                    frame.mesh.indices[base + 2],
                ];
                let decoded = [check[base], check[base + 1], check[base + 2]];
                let rotation = if decoded == original {
                    0u8
                } else if [decoded[1], decoded[2], decoded[0]] == original {
                    1
                } else if [decoded[2], decoded[0], decoded[1]] == original {
                    2
                } else {
                    return invalid_geometry(".bfluid v2 meshopt index rotation mismatch");
                };
                if rotation != 0 {
                    any = true;
                    rotations[triangle >> 2] |= rotation << ((triangle & 3) * 2);
                }
            }
            if any {
                flags |= BFLUID_V2_FLAG_INDEX_ROTATIONS;
                rotation_chunk = Some(rotations);
            }
        }
        encoded_indices = Some((buffer, rotation_chunk));
    }

    // MC positions.
    let mut quantized_pos_meta: Option<([f32; 3], f32)> = None;
    if vertex_count_usize > 0 {
        let mut quantized = None;
        if visually_lossless
            && let Some(step) = options
                .pos_step
                .or_else(|| codec::auto_pos_step(&frame.mesh.positions))
            && let Some((origin, planes)) =
                codec::try_encode_quantized_vec3(&frame.mesh.positions, step)
        {
            quantized = Some((origin, step, planes));
        }
        if let Some((origin, step, planes)) = quantized {
            flags |= BFLUID_V2_FLAG_POS_QUANTIZED;
            quantized_pos_meta = Some((origin, step));
            entries.push(push_f32_metadata(&[origin[0], origin[1], origin[2], step]));
            for plane in planes {
                push_raw(&mut entries, &mut raws, plane);
            }
        } else {
            for axis in 0..3 {
                let raw = codec::encode_f32_xor_shuf_iter(
                    vertex_count_usize,
                    frame.mesh.positions.iter().map(|position| position[axis]),
                );
                push_raw(&mut entries, &mut raws, raw);
            }
        }
    }

    // MC normals.
    if vertex_count_usize > 0 {
        let fallback = normal_fallback(&options.transform);
        let mut stored_lossless = false;
        if visually_lossless {
            let all_unit = frame.mesh.normals.iter().all(|normal| {
                let len_sq = normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
                (len_sq - 1.0).abs() <= 2e-2
            });
            if all_unit {
                // Evaluate normal omission against the exact geometry the
                // decoder will reconstruct so quantized slivers cannot flip a
                // vertex's shading normal.
                let decoded_positions = if let Some((origin, step)) = quantized_pos_meta {
                    let step_d = f64::from(step);
                    let orig_d = origin.map(f64::from);
                    let mut qpos = codec::try_vec_with_capacity::<[f32; 3]>(
                        vertex_count_usize,
                        "bfluid v2 quantized positions check",
                    )?;
                    for p in &frame.mesh.positions {
                        let mut out = [0.0f32; 3];
                        for a in 0..3 {
                            let q = ((f64::from(p[a]) - orig_d[a]) / step_d).round() as i32;
                            out[a] = (orig_d[a] + f64::from(q) * step_d) as f32;
                        }
                        qpos.push(out);
                    }
                    Some(qpos)
                } else {
                    None
                };
                let pos_ref = decoded_positions
                    .as_deref()
                    .unwrap_or(&frame.mesh.positions);
                let idx_ref = decoded_indices_for_normals
                    .as_deref()
                    .unwrap_or(&frame.mesh.indices);
                let recomputed = compute_normals_with_fallback(pos_ref, idx_ref, fallback)?;
                if recomputed.len() != vertex_count_usize {
                    return invalid_geometry(format!(
                        ".bfluid v2 normal recomputation produced {} normals for {vertex_count_usize} vertices",
                        recomputed.len()
                    ));
                }
                let mut override_idx = Vec::new();
                for (i, (area, given)) in recomputed.iter().zip(&frame.mesh.normals).enumerate() {
                    let dot = area[0] * given[0] + area[1] * given[1] + area[2] * given[2];
                    let area_len =
                        (area[0] * area[0] + area[1] * area[1] + area[2] * area[2]).sqrt();
                    let given_len =
                        (given[0] * given[0] + given[1] * given[1] + given[2] * given[2]).sqrt();
                    if !dot.is_finite() || dot < (1.0 - 1e-4) * area_len * given_len {
                        override_idx.push(i as u32);
                    }
                }
                if override_idx.is_empty() {
                    flags |= BFLUID_V2_FLAG_RECOMPUTE_NORMALS;
                } else if override_idx.len().saturating_mul(2) < vertex_count_usize {
                    flags |= BFLUID_V2_FLAG_RECOMPUTE_NORMALS | BFLUID_V2_FLAG_NORMAL_OVERRIDES;
                    let count = override_idx.len();
                    let mut ox =
                        codec::try_vec_with_capacity::<i16>(count, "bfluid v2 normal overrides")?;
                    let mut oy =
                        codec::try_vec_with_capacity::<i16>(count, "bfluid v2 normal overrides")?;
                    for &idx in &override_idx {
                        let [x, y] = codec::encode_oct16(frame.mesh.normals[idx as usize]);
                        ox.push(x);
                        oy.push(y);
                    }
                    entries.push(V2Entry::Inline((count as u32).to_le_bytes().to_vec()));
                    push_raw(
                        &mut entries,
                        &mut raws,
                        codec::encode_u32_delta_shuf(&override_idx),
                    );
                    push_raw(&mut entries, &mut raws, codec::encode_i16_delta_shuf(&ox));
                    push_raw(&mut entries, &mut raws, codec::encode_i16_delta_shuf(&oy));
                } else {
                    flags |= BFLUID_V2_FLAG_NORMALS_OCT16;
                    let mut ox = codec::try_vec_with_capacity::<i16>(
                        vertex_count_usize,
                        "bfluid v2 oct normals",
                    )?;
                    let mut oy = codec::try_vec_with_capacity::<i16>(
                        vertex_count_usize,
                        "bfluid v2 oct normals",
                    )?;
                    for normal in &frame.mesh.normals {
                        let [x, y] = codec::encode_oct16(*normal);
                        ox.push(x);
                        oy.push(y);
                    }
                    push_raw(&mut entries, &mut raws, codec::encode_i16_delta_shuf(&ox));
                    push_raw(&mut entries, &mut raws, codec::encode_i16_delta_shuf(&oy));
                }
            } else {
                stored_lossless = true;
            }
        } else {
            let recomputed = compute_normals_with_fallback(
                &frame.mesh.positions,
                &frame.mesh.indices,
                fallback,
            )?;
            if recomputed.len() != vertex_count_usize {
                return invalid_geometry(format!(
                    ".bfluid v2 normal recomputation produced {} normals for {vertex_count_usize} vertices",
                    recomputed.len()
                ));
            }
            let bit_exact = recomputed
                .iter()
                .zip(&frame.mesh.normals)
                .all(|(area, given)| area.map(f32::to_bits) == given.map(f32::to_bits));
            if bit_exact {
                flags |= BFLUID_V2_FLAG_RECOMPUTE_NORMALS;
            } else {
                stored_lossless = true;
            }
        }
        if stored_lossless {
            for axis in 0..3 {
                let raw = codec::encode_f32_xor_shuf_iter(
                    vertex_count_usize,
                    frame.mesh.normals.iter().map(|normal| normal[axis]),
                );
                push_raw(&mut entries, &mut raws, raw);
            }
        }
    }
    drop(decoded_indices_for_normals);

    // MC velocities.
    if vertex_count_usize > 0 {
        let mut f16_planes: [Option<Vec<u8>>; 3] = [None, None, None];
        let mut use_f16 = false;
        if visually_lossless {
            use_f16 = true;
            for (axis, plane) in f16_planes.iter_mut().enumerate() {
                match codec::try_encode_f16_xor_shuf_iter(
                    vertex_count_usize,
                    frame.mesh.velocities.iter().map(|velocity| velocity[axis]),
                ) {
                    Some(raw) => *plane = Some(raw),
                    None => {
                        use_f16 = false;
                        break;
                    }
                }
            }
        }
        if use_f16 {
            flags |= BFLUID_V2_FLAG_VEL_F16;
            for plane in f16_planes.into_iter().flatten() {
                push_raw(&mut entries, &mut raws, plane);
            }
        } else {
            for axis in 0..3 {
                let raw = codec::encode_f32_xor_shuf_iter(
                    vertex_count_usize,
                    frame.mesh.velocities.iter().map(|velocity| velocity[axis]),
                );
                push_raw(&mut entries, &mut raws, raw);
            }
        }
    }

    // MC indices (emitted in wire order after MC velocities).
    if let Some((buffer, rotation_chunk)) = encoded_indices {
        entries.push(V2Entry::Inline((buffer.len() as u64).to_le_bytes().to_vec()));
        push_raw(&mut entries, &mut raws, buffer);
        if let Some(rotations) = rotation_chunk {
            push_raw(&mut entries, &mut raws, rotations);
        }
    }

    // Ballistic spheres.
    if sphere_count_usize > 0 {
        let quantized = if visually_lossless {
            plan_quantized_spheres(ballistic_spheres, options)
        } else {
            None
        };
        if let Some(plan) = quantized {
            flags |= BFLUID_V2_FLAG_SPHERES_QUANTIZED;
            entries.push(push_f32_metadata(&[
                plan.origin[0],
                plan.origin[1],
                plan.origin[2],
                plan.step,
                plan.radius_scale,
            ]));
            for plane in plan.centre_planes {
                push_raw(&mut entries, &mut raws, plane);
            }
            push_raw(
                &mut entries,
                &mut raws,
                codec::encode_u16_xor_shuf(&plan.radius_bits),
            );
            for plane in plan.velocity_planes {
                push_raw(&mut entries, &mut raws, plane);
            }
        } else {
            for axis in 0..3 {
                let raw = codec::encode_f32_xor_shuf_iter(
                    sphere_count_usize,
                    ballistic_spheres.iter().map(|sphere| sphere.centre[axis]),
                );
                push_raw(&mut entries, &mut raws, raw);
            }
            let raw = codec::encode_f32_xor_shuf_iter(
                sphere_count_usize,
                ballistic_spheres.iter().map(|sphere| sphere.radius),
            );
            push_raw(&mut entries, &mut raws, raw);
            for axis in 0..3 {
                let raw = codec::encode_f32_xor_shuf_iter(
                    sphere_count_usize,
                    ballistic_spheres.iter().map(|sphere| sphere.velocity[axis]),
                );
                push_raw(&mut entries, &mut raws, raw);
            }
        }
    }

    // Whitewater.
    if whitewater_count_usize > 0 {
        let mut quantized_positions = None;
        if visually_lossless {
            let mut points = codec::try_vec_with_capacity::<[f32; 3]>(
                whitewater_count_usize,
                "bfluid v2 whitewater positions",
            )?;
            for particle in &frame.whitewater {
                points.push([
                    particle.pos_life[0],
                    particle.pos_life[1],
                    particle.pos_life[2],
                ]);
            }
            if let Some(step) = options.pos_step.or_else(|| codec::auto_pos_step(&points))
                && let Some((origin, planes)) = codec::try_encode_quantized_vec3(&points, step)
            {
                quantized_positions = Some((origin, step, planes));
            }
        }
        if let Some((origin, step, planes)) = quantized_positions {
            flags |= BFLUID_V2_FLAG_WW_POS_QUANTIZED;
            entries.push(push_f32_metadata(&[origin[0], origin[1], origin[2], step]));
            for plane in planes {
                push_raw(&mut entries, &mut raws, plane);
            }
        } else {
            for axis in 0..3 {
                let raw = codec::encode_f32_xor_shuf_iter(
                    whitewater_count_usize,
                    frame
                        .whitewater
                        .iter()
                        .map(|particle| particle.pos_life[axis]),
                );
                push_raw(&mut entries, &mut raws, raw);
            }
        }

        let mut vel_f16_planes = None;
        if visually_lossless {
            let encode_axis = |axis: usize| {
                codec::try_encode_f16_xor_shuf_iter(
                    whitewater_count_usize,
                    frame
                        .whitewater
                        .iter()
                        .map(|particle| particle.vel_kind[axis]),
                )
            };
            if let (Some(vx), Some(vy), Some(vz)) = (encode_axis(0), encode_axis(1), encode_axis(2))
            {
                vel_f16_planes = Some([vx, vy, vz]);
            }
        }
        if let Some(planes) = vel_f16_planes {
            flags |= BFLUID_V2_FLAG_WW_VEL_F16;
            for plane in planes {
                push_raw(&mut entries, &mut raws, plane);
            }
        } else {
            for axis in 0..3 {
                let raw = codec::encode_f32_xor_shuf_iter(
                    whitewater_count_usize,
                    frame
                        .whitewater
                        .iter()
                        .map(|particle| particle.vel_kind[axis]),
                );
                push_raw(&mut entries, &mut raws, raw);
            }
        }

        let mut kinds = codec::try_vec_with_capacity::<u8>(
            whitewater_count_usize,
            "bfluid v2 whitewater kinds",
        )?;
        for particle in &frame.whitewater {
            debug_assert!(whitewater_kind_is_valid(particle.vel_kind[3]));
            kinds.push(particle.vel_kind[3] as u8);
        }
        push_raw(&mut entries, &mut raws, kinds);

        let plans = plan_ww_scalars(&frame.whitewater, options);

        if let Some(plan) = &plans.radius {
            flags |= BFLUID_V2_FLAG_WW_RADIUS_U16;
            entries.push(V2Entry::Inline(plan.step.to_le_bytes().to_vec()));
            push_raw(&mut entries, &mut raws, codec::shuffle_u16(&plan.codes));
        } else {
            let raw = codec::encode_f32_xor_shuf_iter(
                whitewater_count_usize,
                frame.whitewater.iter().map(|particle| particle.meta[0]),
            );
            push_raw(&mut entries, &mut raws, raw);
        }

        if let Some(plan) = &plans.lifetime {
            flags |= BFLUID_V2_FLAG_WW_LIFETIME_F16;
            entries.push(V2Entry::Inline(plan.cap.to_le_bytes().to_vec()));
            push_raw(&mut entries, &mut raws, codec::shuffle_u16(&plan.codes));
        } else {
            let raw = codec::encode_f32_xor_shuf_iter(
                whitewater_count_usize,
                frame.whitewater.iter().map(|particle| particle.meta[1]),
            );
            push_raw(&mut entries, &mut raws, raw);
        }

        let birth = codec::encode_f32_xor_shuf_iter(
            whitewater_count_usize,
            frame.whitewater.iter().map(|particle| particle.meta[2]),
        );
        push_raw(&mut entries, &mut raws, birth);

        if let Some(plan) = &plans.life {
            flags |= BFLUID_V2_FLAG_WW_DERIVE_LIFE;
            entries.push(V2Entry::Inline(plan.drop_time.to_le_bytes().to_vec()));
        } else {
            let raw = codec::encode_f32_xor_shuf_iter(
                whitewater_count_usize,
                frame.whitewater.iter().map(|particle| particle.pos_life[3]),
            );
            push_raw(&mut entries, &mut raws, raw);
        }

        if whitewater_slots_exact(&frame.whitewater) {
            flags |= BFLUID_V2_FLAG_WW_SLOT_U32_DELTA;
            let mut slots = codec::try_vec_with_capacity::<u32>(
                whitewater_count_usize,
                "bfluid v2 whitewater slots",
            )?;
            for particle in &frame.whitewater {
                slots.push(particle.meta[3] as u32);
            }
            push_raw(
                &mut entries,
                &mut raws,
                codec::encode_u32_delta_shuf(&slots),
            );
        } else {
            let raw = codec::encode_f32_xor_shuf_iter(
                whitewater_count_usize,
                frame.whitewater.iter().map(|particle| particle.meta[3]),
            );
            push_raw(&mut entries, &mut raws, raw);
        }
    }

    let raw_refs: Vec<&[u8]> = raws.iter().map(Vec::as_slice).collect();
    let encoded = codec::encode_chunks_parallel(&raw_refs);
    debug_assert_eq!(encoded.len(), raws.len());

    let mut total = BFLUID_V2_HEADER_LEN;
    for entry in &entries {
        if let V2Entry::Inline(bytes) = entry {
            total = total.checked_add(bytes.len()).ok_or_else(|| {
                FluidError::InvalidGeometry(".bfluid v2 frame size overflows usize".into())
            })?;
        }
    }
    for (_, data) in &encoded {
        let chunk_len = data.len().checked_add(9).ok_or_else(|| {
            FluidError::InvalidGeometry(".bfluid v2 frame size overflows usize".into())
        })?;
        total = total.checked_add(chunk_len).ok_or_else(|| {
            FluidError::InvalidGeometry(".bfluid v2 frame size overflows usize".into())
        })?;
    }

    let mut out = codec::try_vec_with_capacity::<u8>(total, ".bfluid v2 frame")?;
    out.extend_from_slice(&BFLUID_MAGIC);
    push_u32(&mut out, BFLUID_VERSION_V2);
    push_u32(&mut out, frame.frame);
    push_u32(&mut out, vertex_count);
    push_u32(&mut out, index_count);
    push_u32(&mut out, whitewater_count);
    push_u32(&mut out, sphere_count);
    push_u32(&mut out, flags);
    out.extend_from_slice(&options.transform.to_le_bytes());
    push_u32(&mut out, 0);
    debug_assert_eq!(out.len(), BFLUID_V2_HEADER_PREFIX_LEN);
    out.resize(BFLUID_V2_HEADER_LEN, 0);
    for entry in entries {
        match entry {
            V2Entry::Inline(bytes) => out.extend_from_slice(&bytes),
            V2Entry::Chunk(index) => {
                let (chunk_codec, data) = &encoded[index];
                codec::write_encoded_chunk(&mut out, *chunk_codec, data);
            }
        }
    }
    let checksum = codec::checksum_split(
        &out[..BFLUID_V2_HEADER_PREFIX_LEN],
        &out[BFLUID_V2_HEADER_LEN..],
    );
    out[BFLUID_V2_HEADER_PREFIX_LEN..BFLUID_V2_HEADER_LEN].copy_from_slice(&checksum);
    debug_assert_eq!(out.len(), total);
    Ok(out)
}

/// Serialize one frame with default lossless options and no ballistic spheres.
pub fn write_bfluid_bytes(frame: &BfluidFrame) -> FluidResult<Vec<u8>> {
    write_bfluid_v2_bytes(frame, &[], &BfluidWriteOptions::lossless())
}

// ---------------------------------------------------------------------------
// .bfluid v1 decoding primitives
// ---------------------------------------------------------------------------

/// Cursor over a `.bfluid` payload with bounds-checked little-endian reads.
struct ByteReader<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> ByteReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.offset)
    }

    fn take(&mut self, len: usize) -> FluidResult<&'a [u8]> {
        let end = self.offset.checked_add(len).ok_or_else(|| {
            FluidError::InvalidGeometry(format!(
                ".bfluid payload offset overflows at byte {}",
                self.offset
            ))
        })?;
        let slice = self.bytes.get(self.offset..end).ok_or_else(|| {
            FluidError::InvalidGeometry(format!(
                ".bfluid frame truncated: need {len} bytes at byte {}, only {} remain",
                self.offset,
                self.remaining()
            ))
        })?;
        self.offset = end;
        Ok(slice)
    }

    fn column<T: bytemuck::Pod>(&mut self, count: usize) -> FluidResult<Vec<T>> {
        let len = count
            .checked_mul(size_of::<T>())
            .ok_or_else(|| FluidError::InvalidGeometry(".bfluid column size overflow".into()))?;
        let src = self.take(len)?; // The byte buffer passed by a caller need not be aligned.
        let mut column = codec::try_vec_repeat(T::zeroed(), count, ".bfluid column")?;
        bytemuck::cast_slice_mut(&mut column).copy_from_slice(src);
        #[cfg(target_endian = "big")]
        for word in bytemuck::cast_slice_mut::<T, u32>(&mut column) {
            *word = u32::from_le(*word);
        }
        Ok(column)
    }
}

// ---------------------------------------------------------------------------
// .bfluid header parsing
// ---------------------------------------------------------------------------

fn bfluid_version(bytes: &[u8]) -> FluidResult<u32> {
    let magic = bytes.get(..4).ok_or_else(|| {
        FluidError::InvalidGeometry(format!(
            ".bfluid header truncated: need 4 bytes, found {}",
            bytes.len()
        ))
    })?;
    if magic != BFLUID_MAGIC.as_slice() {
        return invalid_geometry(format!(
            "not a .bfluid file: magic {magic:?}, expected {BFLUID_MAGIC:?}"
        ));
    }
    let version = bytes.get(4..8).ok_or_else(|| {
        FluidError::InvalidGeometry(format!(
            ".bfluid header truncated: need 8 bytes, found {}",
            bytes.len()
        ))
    })?;
    Ok(u32::from_le_bytes([
        version[0], version[1], version[2], version[3],
    ]))
}

fn parse_v1_header(bytes: &[u8]) -> FluidResult<BfluidHeader> {
    if bytes.len() < BFLUID_HEADER_LEN {
        return invalid_geometry(format!(
            ".bfluid header truncated: need {BFLUID_HEADER_LEN} bytes, found {}",
            bytes.len()
        ));
    }
    let version = bfluid_version(bytes)?;
    if version != BFLUID_VERSION_V1 {
        return invalid_geometry(format!(
            "unsupported .bfluid version {version}, this build reads versions {BFLUID_VERSION_V1} and {BFLUID_VERSION_V2}"
        ));
    }
    let mut offset = 8usize;
    let frame = codec::read_u32_le(bytes, &mut offset, ".bfluid header")?;
    let vertex_count = codec::read_u32_le(bytes, &mut offset, ".bfluid header")?;
    let index_count = codec::read_u32_le(bytes, &mut offset, ".bfluid header")?;
    let whitewater_count = codec::read_u32_le(bytes, &mut offset, ".bfluid header")?;
    if !index_count.is_multiple_of(3) {
        return invalid_geometry(format!(
            ".bfluid frame {frame} declares {index_count} indices, which is not a multiple of 3"
        ));
    }
    if index_count > 0 && vertex_count == 0 {
        return invalid_geometry(format!(
            ".bfluid frame {frame} declares {index_count} indices but no vertices"
        ));
    }
    let payload = bfluid_payload_len(vertex_count, index_count, whitewater_count)?;
    bfluid_total_len(payload)?;
    Ok(BfluidHeader {
        version: BFLUID_VERSION_V1,
        frame,
        mc_vertices: vertex_count as usize,
        mc_indices: index_count as usize,
        sphere_count: 0,
        whitewater_count: whitewater_count as usize,
        flags: 0,
        transform: DomainTransform::identity(),
    })
}

fn parse_v2_header(bytes: &[u8]) -> FluidResult<BfluidHeader> {
    if bytes.len() < BFLUID_V2_HEADER_LEN {
        return invalid_geometry(format!(
            ".bfluid v2 header truncated: need {BFLUID_V2_HEADER_LEN} bytes, found {}",
            bytes.len()
        ));
    }
    let version = bfluid_version(bytes)?;
    if version != BFLUID_VERSION_V2 {
        return invalid_geometry(format!(
            "unsupported .bfluid version {version}, this build reads versions {BFLUID_VERSION_V1} and {BFLUID_VERSION_V2}"
        ));
    }
    let mut offset = 8usize;
    let frame = codec::read_u32_le(bytes, &mut offset, ".bfluid v2 header")?;
    let vertex_count = codec::read_u32_le(bytes, &mut offset, ".bfluid v2 header")?;
    let index_count = codec::read_u32_le(bytes, &mut offset, ".bfluid v2 header")?;
    let whitewater_count = codec::read_u32_le(bytes, &mut offset, ".bfluid v2 header")?;
    let sphere_count = codec::read_u32_le(bytes, &mut offset, ".bfluid v2 header")?;
    let flags = codec::read_u32_le(bytes, &mut offset, ".bfluid v2 header")?;

    if flags & !BFLUID_V2_KNOWN_FLAGS != 0 {
        return invalid_geometry(format!(
            ".bfluid v2 frame {frame} has unknown flags {flags:#x}"
        ));
    }
    if flags & BFLUID_V2_FLAG_RECOMPUTE_NORMALS != 0 && flags & BFLUID_V2_FLAG_NORMALS_OCT16 != 0 {
        return invalid_geometry(format!(
            ".bfluid v2 frame {frame} sets both recompute-normals and oct16-normals flags"
        ));
    }
    if flags & BFLUID_V2_FLAG_NORMAL_OVERRIDES != 0
        && flags & BFLUID_V2_FLAG_RECOMPUTE_NORMALS == 0
    {
        return invalid_geometry(format!(
            ".bfluid v2 frame {frame} sets normal-overrides flag without recompute-normals"
        ));
    }
    if vertex_count == 0 && flags & BFLUID_V2_MC_VERTEX_FLAGS != 0 {
        return invalid_geometry(format!(
            ".bfluid v2 frame {frame} sets vertex flags with zero vertices"
        ));
    }
    if index_count == 0 && flags & BFLUID_V2_FLAG_INDEX_ROTATIONS != 0 {
        return invalid_geometry(format!(
            ".bfluid v2 frame {frame} sets index-rotation flags with zero indices"
        ));
    }
    if sphere_count == 0 && flags & BFLUID_V2_FLAG_SPHERES_QUANTIZED != 0 {
        return invalid_geometry(format!(
            ".bfluid v2 frame {frame} sets sphere-quantization flags with zero spheres"
        ));
    }
    if whitewater_count == 0 && flags & BFLUID_V2_WW_FLAGS != 0 {
        return invalid_geometry(format!(
            ".bfluid v2 frame {frame} sets whitewater flags with zero particles"
        ));
    }

    let mut transform_bytes = [0u8; 28];
    transform_bytes.copy_from_slice(&bytes[32..60]);
    let transform = DomainTransform::from_le_bytes(transform_bytes);
    transform.validate().map_err(|error| {
        FluidError::InvalidGeometry(format!(
            ".bfluid v2 frame {frame} has invalid transform: {error}"
        ))
    })?;
    let reserved = u32::from_le_bytes([bytes[60], bytes[61], bytes[62], bytes[63]]);
    if reserved != 0 {
        return invalid_geometry(format!(
            ".bfluid v2 frame {frame} reserved field must be 0, found {reserved}"
        ));
    }
    if !index_count.is_multiple_of(3) {
        return invalid_geometry(format!(
            ".bfluid v2 frame {frame} declares {index_count} indices, which is not a multiple of 3"
        ));
    }
    if index_count > 0 && vertex_count == 0 {
        return invalid_geometry(format!(
            ".bfluid v2 frame {frame} declares {index_count} indices but no vertices"
        ));
    }
    let sphere_vertex_span = u32::try_from(BALLISTIC_SPHERE_VERTICES).map_err(|_| {
        FluidError::InvalidGeometry("ballistic sphere vertex span does not fit u32".into())
    })?;
    sphere_count
        .checked_mul(sphere_vertex_span)
        .and_then(|extra| vertex_count.checked_add(extra))
        .ok_or_else(|| {
            FluidError::InvalidGeometry(format!(
                ".bfluid v2 frame {frame} expanded vertex count exceeds u32"
            ))
        })?;
    let sphere_index_span = BALLISTIC_SPHERE_TRIANGLES.checked_mul(3).ok_or_else(|| {
        FluidError::InvalidGeometry("ballistic sphere index span overflows usize".into())
    })?;
    (sphere_count as usize)
        .checked_mul(sphere_index_span)
        .and_then(|extra| (index_count as usize).checked_add(extra))
        .ok_or_else(|| {
            FluidError::InvalidGeometry(format!(
                ".bfluid v2 frame {frame} expanded index count overflows usize"
            ))
        })?;

    Ok(BfluidHeader {
        version: BFLUID_VERSION_V2,
        frame,
        mc_vertices: vertex_count as usize,
        mc_indices: index_count as usize,
        sphere_count: sphere_count as usize,
        whitewater_count: whitewater_count as usize,
        flags,
        transform,
    })
}

/// Parse and validate a version-1 or version-2 `.bfluid` header without
/// decompressing the payload or verifying the version-2 BLAKE3 checksum.
pub fn read_bfluid_header(bytes: &[u8]) -> FluidResult<BfluidHeader> {
    match bfluid_version(bytes)? {
        version if version == BFLUID_VERSION_V1 => parse_v1_header(bytes),
        version if version == BFLUID_VERSION_V2 => parse_v2_header(bytes),
        other => invalid_geometry(format!(
            "unsupported .bfluid version {other}, this build reads versions {BFLUID_VERSION_V1} and {BFLUID_VERSION_V2}"
        )),
    }
}

// ---------------------------------------------------------------------------
// .bfluid decoding
// ---------------------------------------------------------------------------

type ChunkSpec<'a> = (u8, &'a [u8], usize, &'a str);

fn parse_chunk_spec<'a>(
    bytes: &'a [u8],
    offset: &mut usize,
    expected_len: usize,
    label: &'a str,
    specs: &mut Vec<ChunkSpec<'a>>,
) -> FluidResult<()> {
    let (chunk_codec, stored) = codec::read_chunk_slice(bytes, offset, label)?;
    specs.push((chunk_codec, stored, expected_len, label));
    Ok(())
}

fn next_decoded<'a>(
    decoded: &'a [Vec<u8>],
    index: &mut usize,
    frame: u32,
) -> FluidResult<&'a [u8]> {
    let chunk = decoded.get(*index).ok_or_else(|| {
        FluidError::InvalidGeometry(format!(
            ".bfluid v2 frame {frame} is missing decoded chunk {}",
            *index
        ))
    })?;
    *index += 1;
    Ok(chunk.as_slice())
}

fn assemble_vec3(x: Vec<f32>, y: Vec<f32>, z: Vec<f32>, label: &str) -> FluidResult<Vec<[f32; 3]>> {
    if y.len() != x.len() || z.len() != x.len() {
        return invalid_geometry(format!("{label}: mismatched decoded column lengths"));
    }
    let mut out = codec::try_vec_with_capacity(x.len(), label)?;
    for ((x, y), z) in x.into_iter().zip(y).zip(z) {
        out.push([x, y, z]);
    }
    Ok(out)
}

fn read_v1_parts(bytes: &[u8]) -> FluidResult<BfluidParts> {
    let header = parse_v1_header(bytes)?;
    let vertex_count = u32::try_from(header.mc_vertices)
        .map_err(|_| FluidError::InvalidGeometry(".bfluid vertex count overflows u32".into()))?;
    let index_count = u32::try_from(header.mc_indices)
        .map_err(|_| FluidError::InvalidGeometry(".bfluid index count overflows u32".into()))?;
    let whitewater_count = u32::try_from(header.whitewater_count).map_err(|_| {
        FluidError::InvalidGeometry(".bfluid whitewater count overflows u32".into())
    })?;
    let payload = bfluid_payload_len(vertex_count, index_count, whitewater_count)?;
    let expected = bfluid_total_len(payload)?;
    let actual = bytes.len();
    if actual != expected {
        let problem = if actual < expected {
            "truncated"
        } else {
            "has trailing bytes"
        };
        return invalid_geometry(format!(
            ".bfluid frame {} {problem}: header {{vertices: {vertex_count}, indices: {index_count}, whitewater: {whitewater_count}}} requires {expected} bytes, found {actual}",
            header.frame
        ));
    }
    let mut reader = ByteReader::new(bytes);
    reader.offset = BFLUID_HEADER_LEN;
    let mesh = FluidMesh {
        positions: reader.column(header.mc_vertices)?,
        normals: reader.column(header.mc_vertices)?,
        velocities: reader.column(header.mc_vertices)?,
        indices: reader.column(header.mc_indices)?,
        ..FluidMesh::default()
    };
    validate_mesh(&mesh)?;
    let whitewater = reader.column::<GpuWhitewater>(header.whitewater_count)?;
    validate_whitewater(&whitewater)?;
    debug_assert_eq!(reader.remaining(), 0);
    Ok(BfluidParts {
        version: BFLUID_VERSION_V1,
        frame: header.frame,
        mesh,
        ballistic_spheres: Vec::new(),
        whitewater,
        transform: header.transform,
    })
}

fn read_v2_parts(bytes: &[u8]) -> FluidResult<BfluidParts> {
    let header = parse_v2_header(bytes)?;
    let computed = codec::checksum_split(
        &bytes[..BFLUID_V2_HEADER_PREFIX_LEN],
        &bytes[BFLUID_V2_HEADER_LEN..],
    );
    if computed[..] != bytes[BFLUID_V2_HEADER_PREFIX_LEN..BFLUID_V2_HEADER_LEN] {
        return invalid_geometry(format!(
            ".bfluid v2 frame {} BLAKE3 checksum mismatch",
            header.frame
        ));
    }

    let n = header.mc_vertices;
    let m = header.mc_indices;
    let w = header.whitewater_count;
    let s = header.sphere_count;
    let flags = header.flags;
    let transform = header.transform;
    let pos_quantized = flags & BFLUID_V2_FLAG_POS_QUANTIZED != 0;
    let recompute_normals = flags & BFLUID_V2_FLAG_RECOMPUTE_NORMALS != 0;
    let normals_oct16 = flags & BFLUID_V2_FLAG_NORMALS_OCT16 != 0;
    let normal_overrides = flags & BFLUID_V2_FLAG_NORMAL_OVERRIDES != 0;
    let vel_f16 = flags & BFLUID_V2_FLAG_VEL_F16 != 0;
    let index_rotations = flags & BFLUID_V2_FLAG_INDEX_ROTATIONS != 0;
    let spheres_quantized = flags & BFLUID_V2_FLAG_SPHERES_QUANTIZED != 0;
    let ww_pos_quantized = flags & BFLUID_V2_FLAG_WW_POS_QUANTIZED != 0;
    let ww_vel_f16 = flags & BFLUID_V2_FLAG_WW_VEL_F16 != 0;
    let ww_radius_u16 = flags & BFLUID_V2_FLAG_WW_RADIUS_U16 != 0;
    let ww_lifetime_f16 = flags & BFLUID_V2_FLAG_WW_LIFETIME_F16 != 0;
    let ww_derive_life = flags & BFLUID_V2_FLAG_WW_DERIVE_LIFE != 0;
    let ww_slot_u32_delta = flags & BFLUID_V2_FLAG_WW_SLOT_U32_DELTA != 0;

    let mut specs: Vec<ChunkSpec<'_>> = Vec::new();
    let mut offset = BFLUID_V2_HEADER_LEN;
    let mut mc_pos_meta = None;
    if n > 0 {
        if pos_quantized {
            mc_pos_meta = Some(read_quantized_meta(
                bytes,
                &mut offset,
                ".bfluid v2 mc positions",
            )?);
            for label in [
                "bfluid v2 mc positions x",
                "bfluid v2 mc positions y",
                "bfluid v2 mc positions z",
            ] {
                parse_chunk_spec(
                    bytes,
                    &mut offset,
                    checked_column_bytes(n, 4, label)?,
                    label,
                    &mut specs,
                )?;
            }
        } else {
            for label in [
                "bfluid v2 mc positions x",
                "bfluid v2 mc positions y",
                "bfluid v2 mc positions z",
            ] {
                parse_chunk_spec(
                    bytes,
                    &mut offset,
                    checked_column_bytes(n, 4, label)?,
                    label,
                    &mut specs,
                )?;
            }
        }
    }

    let mut normal_override_count = 0usize;
    if n > 0 && recompute_normals && normal_overrides {
        let count = codec::read_u32_le(bytes, &mut offset, ".bfluid v2 normal override count")?
            as usize;
        if count == 0 || count > n {
            return invalid_geometry(format!(
                ".bfluid v2 frame {} normal override count {count} out of range 1..={n}",
                header.frame
            ));
        }
        normal_override_count = count;
        parse_chunk_spec(
            bytes,
            &mut offset,
            checked_column_bytes(count, 4, "bfluid v2 normal override indices")?,
            "bfluid v2 normal override indices",
            &mut specs,
        )?;
        for label in [
            "bfluid v2 normal override oct x",
            "bfluid v2 normal override oct y",
        ] {
            parse_chunk_spec(
                bytes,
                &mut offset,
                checked_column_bytes(count, 2, label)?,
                label,
                &mut specs,
            )?;
        }
    } else if n > 0 && !recompute_normals {
        if normals_oct16 {
            for label in ["bfluid v2 mc normals oct x", "bfluid v2 mc normals oct y"] {
                parse_chunk_spec(
                    bytes,
                    &mut offset,
                    checked_column_bytes(n, 2, label)?,
                    label,
                    &mut specs,
                )?;
            }
        } else {
            for label in [
                "bfluid v2 mc normals x",
                "bfluid v2 mc normals y",
                "bfluid v2 mc normals z",
            ] {
                parse_chunk_spec(
                    bytes,
                    &mut offset,
                    checked_column_bytes(n, 4, label)?,
                    label,
                    &mut specs,
                )?;
            }
        }
    }

    if n > 0 {
        let stride = if vel_f16 { 2 } else { 4 };
        for label in [
            "bfluid v2 mc velocities x",
            "bfluid v2 mc velocities y",
            "bfluid v2 mc velocities z",
        ] {
            parse_chunk_spec(
                bytes,
                &mut offset,
                checked_column_bytes(n, stride, label)?,
                label,
                &mut specs,
            )?;
        }
    }

    let mut meshopt_len = None;
    if m > 0 {
        let meshopt_len_u64 = codec::read_u64_le(bytes, &mut offset, ".bfluid v2 meshopt length")?;
        let meshopt_len_usize = usize::try_from(meshopt_len_u64).map_err(|_| {
            FluidError::InvalidGeometry(format!(
                ".bfluid v2 frame {} meshopt length {meshopt_len_u64} overflows usize",
                header.frame
            ))
        })?;
        let min_len = (m / 3).checked_add(17).ok_or_else(|| {
            FluidError::InvalidGeometry(".bfluid v2 meshopt minimum length overflows usize".into())
        })?;
        let bound = meshoptimizer::encode_index_buffer_bound(m, n).map_err(|error| {
            FluidError::InvalidGeometry(format!(
                ".bfluid v2 frame {} meshopt bound calculation failed: {error}",
                header.frame
            ))
        })?;
        if meshopt_len_usize < min_len || meshopt_len_usize > bound {
            return invalid_geometry(format!(
                ".bfluid v2 frame {} meshopt length {meshopt_len_usize} is outside [{min_len}, {bound}]",
                header.frame
            ));
        }
        meshopt_len = Some(meshopt_len_usize);
        parse_chunk_spec(
            bytes,
            &mut offset,
            meshopt_len_usize,
            "bfluid v2 mc indices meshopt",
            &mut specs,
        )?;
        if index_rotations {
            let rotation_len = checked_column_bytes((m / 3).div_ceil(4), 1, "bfluid v2 rotations")?;
            parse_chunk_spec(
                bytes,
                &mut offset,
                rotation_len,
                "bfluid v2 mc index rotations",
                &mut specs,
            )?;
        }
    }

    let mut sphere_meta = None;
    if s > 0 {
        if spheres_quantized {
            let origin = [
                codec::read_f32_le(bytes, &mut offset, ".bfluid v2 sphere centres")?,
                codec::read_f32_le(bytes, &mut offset, ".bfluid v2 sphere centres")?,
                codec::read_f32_le(bytes, &mut offset, ".bfluid v2 sphere centres")?,
            ];
            let step = codec::read_f32_le(bytes, &mut offset, ".bfluid v2 sphere centres")?;
            validate_quantized_meta(origin, step, ".bfluid v2 sphere centres")?;
            let radius_scale = codec::read_f32_le(bytes, &mut offset, ".bfluid v2 sphere radii")?;
            if !radius_scale.is_finite() || radius_scale <= 0.0 {
                return invalid_geometry(format!(
                    ".bfluid v2 frame {} sphere radius_scale must be finite and > 0, got {radius_scale}",
                    header.frame
                ));
            }
            sphere_meta = Some(SphereQuantizedMeta {
                origin,
                step,
                radius_scale,
            });
            for (label, stride) in [
                ("bfluid v2 sphere centres x", 4usize),
                ("bfluid v2 sphere centres y", 4),
                ("bfluid v2 sphere centres z", 4),
                ("bfluid v2 sphere radii", 2),
                ("bfluid v2 sphere velocities x", 2),
                ("bfluid v2 sphere velocities y", 2),
                ("bfluid v2 sphere velocities z", 2),
            ] {
                parse_chunk_spec(
                    bytes,
                    &mut offset,
                    checked_column_bytes(s, stride, label)?,
                    label,
                    &mut specs,
                )?;
            }
        } else {
            for label in [
                "bfluid v2 sphere centres x",
                "bfluid v2 sphere centres y",
                "bfluid v2 sphere centres z",
                "bfluid v2 sphere radii",
                "bfluid v2 sphere velocities x",
                "bfluid v2 sphere velocities y",
                "bfluid v2 sphere velocities z",
            ] {
                parse_chunk_spec(
                    bytes,
                    &mut offset,
                    checked_column_bytes(s, 4, label)?,
                    label,
                    &mut specs,
                )?;
            }
        }
    }

    let mut ww_pos_meta = None;
    let mut ww_radius_step = None;
    let mut ww_lifetime_cap = None;
    let mut ww_drop_time = None;
    if w > 0 {
        if ww_pos_quantized {
            ww_pos_meta = Some(read_quantized_meta(
                bytes,
                &mut offset,
                ".bfluid v2 whitewater positions",
            )?);
        }
        for label in [
            "bfluid v2 whitewater positions x",
            "bfluid v2 whitewater positions y",
            "bfluid v2 whitewater positions z",
        ] {
            parse_chunk_spec(
                bytes,
                &mut offset,
                checked_column_bytes(w, 4, label)?,
                label,
                &mut specs,
            )?;
        }
        let stride = if ww_vel_f16 { 2 } else { 4 };
        for label in [
            "bfluid v2 whitewater velocities x",
            "bfluid v2 whitewater velocities y",
            "bfluid v2 whitewater velocities z",
        ] {
            parse_chunk_spec(
                bytes,
                &mut offset,
                checked_column_bytes(w, stride, label)?,
                label,
                &mut specs,
            )?;
        }
        parse_chunk_spec(
            bytes,
            &mut offset,
            checked_column_bytes(w, 1, "bfluid v2 whitewater kinds")?,
            "bfluid v2 whitewater kinds",
            &mut specs,
        )?;
        if ww_radius_u16 {
            let step = codec::read_f32_le(bytes, &mut offset, ".bfluid v2 whitewater radius_step")?;
            if !step.is_finite() || step <= 0.0 {
                return invalid_geometry(format!(
                    ".bfluid v2 frame {} whitewater radius_step must be finite and > 0, got {step}",
                    header.frame
                ));
            }
            ww_radius_step = Some(step);
            parse_chunk_spec(
                bytes,
                &mut offset,
                checked_column_bytes(w, 2, "bfluid v2 whitewater radii")?,
                "bfluid v2 whitewater radii",
                &mut specs,
            )?;
        } else {
            parse_chunk_spec(
                bytes,
                &mut offset,
                checked_column_bytes(w, 4, "bfluid v2 whitewater radii")?,
                "bfluid v2 whitewater radii",
                &mut specs,
            )?;
        }
        if ww_lifetime_f16 {
            let cap = codec::read_f32_le(bytes, &mut offset, ".bfluid v2 whitewater lifetime_cap")?;
            if !cap.is_finite() {
                return invalid_geometry(format!(
                    ".bfluid v2 frame {} whitewater lifetime_cap must be finite, got {cap}",
                    header.frame
                ));
            }
            ww_lifetime_cap = Some(cap);
            parse_chunk_spec(
                bytes,
                &mut offset,
                checked_column_bytes(w, 2, "bfluid v2 whitewater lifetimes")?,
                "bfluid v2 whitewater lifetimes",
                &mut specs,
            )?;
        } else {
            parse_chunk_spec(
                bytes,
                &mut offset,
                checked_column_bytes(w, 4, "bfluid v2 whitewater lifetimes")?,
                "bfluid v2 whitewater lifetimes",
                &mut specs,
            )?;
        }
        parse_chunk_spec(
            bytes,
            &mut offset,
            checked_column_bytes(w, 4, "bfluid v2 whitewater birth")?,
            "bfluid v2 whitewater birth",
            &mut specs,
        )?;
        if ww_derive_life {
            let drop_time =
                codec::read_f32_le(bytes, &mut offset, ".bfluid v2 whitewater drop_time")?;
            if !drop_time.is_finite() {
                return invalid_geometry(format!(
                    ".bfluid v2 frame {} whitewater drop_time must be finite, got {drop_time}",
                    header.frame
                ));
            }
            ww_drop_time = Some(drop_time);
        } else {
            parse_chunk_spec(
                bytes,
                &mut offset,
                checked_column_bytes(w, 4, "bfluid v2 whitewater life")?,
                "bfluid v2 whitewater life",
                &mut specs,
            )?;
        }
        parse_chunk_spec(
            bytes,
            &mut offset,
            checked_column_bytes(w, 4, "bfluid v2 whitewater slots")?,
            "bfluid v2 whitewater slots",
            &mut specs,
        )?;
    }
    if offset != bytes.len() {
        return invalid_geometry(format!(
            ".bfluid v2 frame {} has trailing bytes: payload ended at byte {offset}, file has {}",
            header.frame,
            bytes.len()
        ));
    }

    let decoded = codec::decode_chunks_parallel(&specs)?;
    let mut chunk_index = 0usize;

    let mut positions = Vec::new();
    if n > 0 {
        if let Some(meta) = mc_pos_meta {
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let x = codec::decode_quantized_axis(
                raw,
                n,
                meta.origin[0],
                meta.step,
                "bfluid v2 mc positions x",
            )?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let y = codec::decode_quantized_axis(
                raw,
                n,
                meta.origin[1],
                meta.step,
                "bfluid v2 mc positions y",
            )?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let z = codec::decode_quantized_axis(
                raw,
                n,
                meta.origin[2],
                meta.step,
                "bfluid v2 mc positions z",
            )?;
            positions = assemble_vec3(x, y, z, "bfluid v2 mc positions")?;
        } else {
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let x = codec::decode_f32_xor_shuf(raw, n, "bfluid v2 mc positions x")?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let y = codec::decode_f32_xor_shuf(raw, n, "bfluid v2 mc positions y")?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let z = codec::decode_f32_xor_shuf(raw, n, "bfluid v2 mc positions z")?;
            positions = assemble_vec3(x, y, z, "bfluid v2 mc positions")?;
        }
    }

    let mut normals = Vec::new();
    let mut decoded_normal_overrides: Option<(Vec<u32>, Vec<i16>, Vec<i16>)> = None;
    if n > 0 && recompute_normals && normal_overrides {
        let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
        let idxs = codec::decode_u32_delta_shuf(
            raw,
            normal_override_count,
            "bfluid v2 normal override indices",
        )?;
        let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
        let ox = codec::decode_i16_delta_shuf(
            raw,
            normal_override_count,
            "bfluid v2 normal override oct x",
        )?;
        let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
        let oy = codec::decode_i16_delta_shuf(
            raw,
            normal_override_count,
            "bfluid v2 normal override oct y",
        )?;
        let mut prev: Option<u32> = None;
        for (pos, &idx) in idxs.iter().enumerate() {
            if idx as usize >= n || prev.is_some_and(|p| idx <= p) {
                return invalid_geometry(format!(
                    ".bfluid v2 frame {} invalid normal override index {idx} at {pos}",
                    header.frame
                ));
            }
            prev = Some(idx);
        }
        decoded_normal_overrides = Some((idxs, ox, oy));
    } else if n > 0 && !recompute_normals {
        if normals_oct16 {
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let ox = codec::decode_i16_delta_shuf(raw, n, "bfluid v2 mc normals oct x")?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let oy = codec::decode_i16_delta_shuf(raw, n, "bfluid v2 mc normals oct y")?;
            if ox.len() != n || oy.len() != n {
                return invalid_geometry(".bfluid v2 oct16 normals column length mismatch");
            }
            normals = codec::try_vec_with_capacity(n, "bfluid v2 mc normals")?;
            for (ox, oy) in ox.into_iter().zip(oy) {
                normals.push(codec::decode_oct16(ox, oy));
            }
        } else {
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let x = codec::decode_f32_xor_shuf(raw, n, "bfluid v2 mc normals x")?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let y = codec::decode_f32_xor_shuf(raw, n, "bfluid v2 mc normals y")?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let z = codec::decode_f32_xor_shuf(raw, n, "bfluid v2 mc normals z")?;
            normals = assemble_vec3(x, y, z, "bfluid v2 mc normals")?;
        }
    }

    let mut velocities = Vec::new();
    if n > 0 {
        if vel_f16 {
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let x = codec::decode_f16_xor_shuf(raw, n, "bfluid v2 mc velocities x")?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let y = codec::decode_f16_xor_shuf(raw, n, "bfluid v2 mc velocities y")?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let z = codec::decode_f16_xor_shuf(raw, n, "bfluid v2 mc velocities z")?;
            velocities = assemble_vec3(x, y, z, "bfluid v2 mc velocities")?;
        } else {
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let x = codec::decode_f32_xor_shuf(raw, n, "bfluid v2 mc velocities x")?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let y = codec::decode_f32_xor_shuf(raw, n, "bfluid v2 mc velocities y")?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let z = codec::decode_f32_xor_shuf(raw, n, "bfluid v2 mc velocities z")?;
            velocities = assemble_vec3(x, y, z, "bfluid v2 mc velocities")?;
        }
    }

    let mut indices = Vec::new();
    if m > 0 {
        let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
        let expected_meshopt_len = meshopt_len.ok_or_else(|| {
            FluidError::InvalidGeometry(format!(
                ".bfluid v2 frame {} missing meshopt length",
                header.frame
            ))
        })?;
        if raw.len() != expected_meshopt_len {
            return invalid_geometry(format!(
                ".bfluid v2 frame {} meshopt chunk has {} bytes, expected {expected_meshopt_len}",
                header.frame,
                raw.len()
            ));
        }
        let mut decoded_indices = codec::try_vec_repeat(0u32, m, "bfluid v2 mc indices")?;
        meshoptimizer::decode_index_buffer(&mut decoded_indices, m, raw, raw.len()).map_err(
            |error| {
                FluidError::InvalidGeometry(format!(
                    ".bfluid v2 frame {} meshopt index decoding failed: {error}",
                    header.frame
                ))
            },
        )?;
        if index_rotations {
            let rotations = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let triangle_count = m / 3;
            let remainder = triangle_count % 4;
            if remainder != 0 {
                let last = rotations.last().copied().ok_or_else(|| {
                    FluidError::InvalidGeometry(format!(
                        ".bfluid v2 frame {} index rotations chunk is empty",
                        header.frame
                    ))
                })?;
                let used_bits = remainder * 2;
                let padding_mask = !((1u8 << used_bits) - 1);
                if last & padding_mask != 0 {
                    return invalid_geometry(format!(
                        ".bfluid v2 frame {} index rotation padding bits are nonzero",
                        header.frame
                    ));
                }
            }
            for triangle in 0..triangle_count {
                let rotation = (rotations[triangle >> 2] >> ((triangle & 3) * 2)) & 3;
                let base = triangle * 3;
                match rotation {
                    0 => {}
                    1 => {
                        let [d0, d1, d2] = [
                            decoded_indices[base],
                            decoded_indices[base + 1],
                            decoded_indices[base + 2],
                        ];
                        decoded_indices[base] = d1;
                        decoded_indices[base + 1] = d2;
                        decoded_indices[base + 2] = d0;
                    }
                    2 => {
                        let [d0, d1, d2] = [
                            decoded_indices[base],
                            decoded_indices[base + 1],
                            decoded_indices[base + 2],
                        ];
                        decoded_indices[base] = d2;
                        decoded_indices[base + 1] = d0;
                        decoded_indices[base + 2] = d1;
                    }
                    _ => {
                        return invalid_geometry(format!(
                            ".bfluid v2 frame {} triangle {triangle} has invalid index rotation 3",
                            header.frame
                        ));
                    }
                }
            }
        }
        if let Some(position) = decoded_indices
            .iter()
            .position(|&value| value as usize >= n)
        {
            return invalid_geometry(format!(
                ".bfluid v2 frame {} index {position} references vertex {} of {n}",
                header.frame, decoded_indices[position]
            ));
        }
        indices = decoded_indices;
    }

    if n > 0 && recompute_normals {
        let fallback = normal_fallback(&transform);
        let mut recomputed = compute_normals_with_fallback(&positions, &indices, fallback)?;
        if recomputed.len() != n {
            return invalid_geometry(format!(
                ".bfluid v2 frame {} normal recomputation produced {} normals for {n} vertices",
                header.frame,
                recomputed.len()
            ));
        }
        if let Some((idxs, ox, oy)) = decoded_normal_overrides {
            for ((idx, x), y) in idxs.into_iter().zip(ox).zip(oy) {
                recomputed[idx as usize] = codec::decode_oct16(x, y);
            }
        }
        if !all_finite(recomputed.as_flattened()) {
            return invalid_geometry(format!(
                ".bfluid v2 frame {} recomputed normals contain non-finite values",
                header.frame
            ));
        }
        normals = recomputed;
    }

    let mut ballistic_spheres = Vec::new();
    if s > 0 {
        if let Some(meta) = sphere_meta {
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let cx = codec::decode_quantized_axis(
                raw,
                s,
                meta.origin[0],
                meta.step,
                "bfluid v2 sphere centres x",
            )?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let cy = codec::decode_quantized_axis(
                raw,
                s,
                meta.origin[1],
                meta.step,
                "bfluid v2 sphere centres y",
            )?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let cz = codec::decode_quantized_axis(
                raw,
                s,
                meta.origin[2],
                meta.step,
                "bfluid v2 sphere centres z",
            )?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let radius_bits = codec::decode_u16_xor_shuf(raw, s, "bfluid v2 sphere radii")?;
            let mut radii = codec::try_vec_with_capacity(s, "bfluid v2 sphere radii")?;
            for (index, &bits) in radius_bits.iter().enumerate() {
                radii.push(codec::dequantize_scaled_f16(
                    bits,
                    meta.radius_scale,
                    "bfluid v2 sphere radii",
                    index,
                )?);
            }
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let vx = codec::decode_f16_xor_shuf(raw, s, "bfluid v2 sphere velocities x")?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let vy = codec::decode_f16_xor_shuf(raw, s, "bfluid v2 sphere velocities y")?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let vz = codec::decode_f16_xor_shuf(raw, s, "bfluid v2 sphere velocities z")?;
            if cx.len() != s
                || cy.len() != s
                || cz.len() != s
                || radii.len() != s
                || vx.len() != s
                || vy.len() != s
                || vz.len() != s
            {
                return invalid_geometry(".bfluid v2 quantized sphere column length mismatch");
            }
            ballistic_spheres = codec::try_vec_with_capacity(s, "bfluid v2 ballistic spheres")?;
            for (index, centre) in cx
                .into_iter()
                .zip(cy)
                .zip(cz)
                .map(|((x, y), z)| [x, y, z])
                .enumerate()
            {
                ballistic_spheres.push(BallisticSphere {
                    centre,
                    radius: radii[index],
                    velocity: [vx[index], vy[index], vz[index]],
                });
            }
        } else {
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let cx = codec::decode_f32_xor_shuf(raw, s, "bfluid v2 sphere centres x")?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let cy = codec::decode_f32_xor_shuf(raw, s, "bfluid v2 sphere centres y")?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let cz = codec::decode_f32_xor_shuf(raw, s, "bfluid v2 sphere centres z")?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let radii = codec::decode_f32_xor_shuf(raw, s, "bfluid v2 sphere radii")?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let vx = codec::decode_f32_xor_shuf(raw, s, "bfluid v2 sphere velocities x")?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let vy = codec::decode_f32_xor_shuf(raw, s, "bfluid v2 sphere velocities y")?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let vz = codec::decode_f32_xor_shuf(raw, s, "bfluid v2 sphere velocities z")?;
            if cx.len() != s
                || cy.len() != s
                || cz.len() != s
                || radii.len() != s
                || vx.len() != s
                || vy.len() != s
                || vz.len() != s
            {
                return invalid_geometry(".bfluid v2 sphere column length mismatch");
            }
            ballistic_spheres = codec::try_vec_with_capacity(s, "bfluid v2 ballistic spheres")?;
            for (index, centre) in cx
                .into_iter()
                .zip(cy)
                .zip(cz)
                .map(|((x, y), z)| [x, y, z])
                .enumerate()
            {
                ballistic_spheres.push(BallisticSphere {
                    centre,
                    radius: radii[index],
                    velocity: [vx[index], vy[index], vz[index]],
                });
            }
        }
        validate_ballistic_spheres(&ballistic_spheres, &transform)?;
    }

    let mut whitewater = Vec::new();
    if w > 0 {
        let (px, py, pz) = if let Some(meta) = ww_pos_meta {
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let x = codec::decode_quantized_axis(
                raw,
                w,
                meta.origin[0],
                meta.step,
                "bfluid v2 whitewater positions x",
            )?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let y = codec::decode_quantized_axis(
                raw,
                w,
                meta.origin[1],
                meta.step,
                "bfluid v2 whitewater positions y",
            )?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let z = codec::decode_quantized_axis(
                raw,
                w,
                meta.origin[2],
                meta.step,
                "bfluid v2 whitewater positions z",
            )?;
            (x, y, z)
        } else {
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let x = codec::decode_f32_xor_shuf(raw, w, "bfluid v2 whitewater positions x")?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let y = codec::decode_f32_xor_shuf(raw, w, "bfluid v2 whitewater positions y")?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let z = codec::decode_f32_xor_shuf(raw, w, "bfluid v2 whitewater positions z")?;
            (x, y, z)
        };
        let (vx, vy, vz) = if ww_vel_f16 {
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let x = codec::decode_f16_xor_shuf(raw, w, "bfluid v2 whitewater velocities x")?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let y = codec::decode_f16_xor_shuf(raw, w, "bfluid v2 whitewater velocities y")?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let z = codec::decode_f16_xor_shuf(raw, w, "bfluid v2 whitewater velocities z")?;
            (x, y, z)
        } else {
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let x = codec::decode_f32_xor_shuf(raw, w, "bfluid v2 whitewater velocities x")?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let y = codec::decode_f32_xor_shuf(raw, w, "bfluid v2 whitewater velocities y")?;
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let z = codec::decode_f32_xor_shuf(raw, w, "bfluid v2 whitewater velocities z")?;
            (x, y, z)
        };
        let kinds = next_decoded(&decoded, &mut chunk_index, header.frame)?;
        if kinds.len() != w {
            return invalid_geometry(".bfluid v2 whitewater kind column length mismatch");
        }
        let radii = if let Some(step) = ww_radius_step {
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let codes = codec::unshuffle_u16(raw, w, "bfluid v2 whitewater radii")?;
            let mut radii = codec::try_vec_with_capacity(w, "bfluid v2 whitewater radii")?;
            for &code in &codes {
                let radius = decode_ww_radius_u16(code, step);
                if !radius.is_finite() {
                    return invalid_geometry(format!(
                        ".bfluid v2 frame {} whitewater radius is not finite",
                        header.frame
                    ));
                }
                radii.push(radius);
            }
            radii
        } else {
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            codec::decode_f32_xor_shuf(raw, w, "bfluid v2 whitewater radii")?
        };
        let lifetimes = if let Some(cap) = ww_lifetime_cap {
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let codes = codec::unshuffle_u16(raw, w, "bfluid v2 whitewater lifetimes")?;
            let mut lifetimes = codec::try_vec_with_capacity(w, "bfluid v2 whitewater lifetimes")?;
            for (index, &code) in codes.iter().enumerate() {
                let lifetime = if code == WW_LIFETIME_CAP_SENTINEL {
                    cap
                } else {
                    codec::f16_bits_to_f32_finite(code, "bfluid v2 whitewater lifetimes", index)?
                };
                lifetimes.push(lifetime);
            }
            lifetimes
        } else {
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            codec::decode_f32_xor_shuf(raw, w, "bfluid v2 whitewater lifetimes")?
        };
        let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
        let birth = codec::decode_f32_xor_shuf(raw, w, "bfluid v2 whitewater birth")?;
        let life = if let Some(drop_time) = ww_drop_time {
            let mut lives = codec::try_vec_with_capacity(w, "bfluid v2 whitewater life")?;
            for (index, &lifetime) in lifetimes.iter().enumerate() {
                let remaining = ww_derived_life(lifetime, birth[index], drop_time);
                if !remaining.is_finite() {
                    return invalid_geometry(format!(
                        ".bfluid v2 frame {} whitewater particle {index} derived life is not finite",
                        header.frame
                    ));
                }
                lives.push(remaining);
            }
            lives
        } else {
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            codec::decode_f32_xor_shuf(raw, w, "bfluid v2 whitewater life")?
        };
        let slots = if ww_slot_u32_delta {
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            let values = codec::decode_u32_delta_shuf(raw, w, "bfluid v2 whitewater slots")?;
            let mut slots = codec::try_vec_with_capacity(w, "bfluid v2 whitewater slots")?;
            for value in values {
                slots.push(value as f32);
            }
            slots
        } else {
            let raw = next_decoded(&decoded, &mut chunk_index, header.frame)?;
            codec::decode_f32_xor_shuf(raw, w, "bfluid v2 whitewater slots")?
        };
        if px.len() != w
            || py.len() != w
            || pz.len() != w
            || vx.len() != w
            || vy.len() != w
            || vz.len() != w
            || radii.len() != w
            || lifetimes.len() != w
            || birth.len() != w
            || life.len() != w
            || slots.len() != w
        {
            return invalid_geometry(".bfluid v2 whitewater column length mismatch");
        }
        whitewater = codec::try_vec_with_capacity(w, "bfluid v2 whitewater")?;
        for index in 0..w {
            let kind = kinds[index];
            if kind > 2 {
                return invalid_geometry(format!(
                    ".bfluid v2 frame {} whitewater particle {index} has kind code {kind}, expected 0, 1 or 2",
                    header.frame
                ));
            }
            whitewater.push(GpuWhitewater {
                pos_life: [px[index], py[index], pz[index], life[index]],
                vel_kind: [vx[index], vy[index], vz[index], f32::from(kind)],
                meta: [radii[index], lifetimes[index], birth[index], slots[index]],
            });
        }
        validate_whitewater(&whitewater)?;
    }
    if chunk_index != decoded.len() {
        return invalid_geometry(format!(
            ".bfluid v2 frame {} has {} unconsumed decoded chunks",
            header.frame,
            decoded.len() - chunk_index
        ));
    }

    let mesh = FluidMesh {
        positions,
        normals,
        velocities,
        indices,
        ..FluidMesh::default()
    };
    validate_mesh(&mesh)?;
    Ok(BfluidParts {
        version: BFLUID_VERSION_V2,
        frame: header.frame,
        mesh,
        ballistic_spheres,
        whitewater,
        transform,
    })
}

/// Parse and strictly validate one `.bfluid` frame (version 1 or version 2).
pub fn read_bfluid_parts_bytes(bytes: &[u8]) -> FluidResult<BfluidParts> {
    match bfluid_version(bytes)? {
        version if version == BFLUID_VERSION_V1 => read_v1_parts(bytes),
        version if version == BFLUID_VERSION_V2 => read_v2_parts(bytes),
        other => invalid_geometry(format!(
            "unsupported .bfluid version {other}, this build reads versions {BFLUID_VERSION_V1} and {BFLUID_VERSION_V2}"
        )),
    }
}

/// Parse and strictly validate one `.bfluid` frame, expanding ballistic spheres.
pub fn read_bfluid_bytes(bytes: &[u8]) -> FluidResult<BfluidFrame> {
    read_bfluid_parts_bytes(bytes)?.into_frame()
}

/// Serialize one frame with default lossless options and write it to `path`,
/// returning the byte count written.
pub fn write_bfluid_file(path: &Path, frame: &BfluidFrame) -> FluidResult<usize> {
    let bytes = write_bfluid_bytes(frame)?;
    fs::write(path, &bytes)?;
    Ok(bytes.len())
}

/// Serialize one frame and optional ballistic spheres with explicit v2 options
/// and write it to `path`, returning the byte count written.
pub fn write_bfluid_v2_file(
    path: &Path,
    frame: &BfluidFrame,
    ballistic_spheres: &[BallisticSphere],
    options: &BfluidWriteOptions,
) -> FluidResult<usize> {
    let bytes = write_bfluid_v2_bytes(frame, ballistic_spheres, options)?;
    fs::write(path, &bytes)?;
    Ok(bytes.len())
}

/// Read, validate and return one `.bfluid` frame from `path`.
pub fn read_bfluid_file(path: &Path) -> FluidResult<BfluidFrame> {
    let bytes = fs::read(path)?;
    read_bfluid_bytes(&bytes)
}

// ---------------------------------------------------------------------------
// .ply (binary little-endian)
// ---------------------------------------------------------------------------

/// Buffered writer that counts the logical bytes handed to it.
struct CountingWriter<W: Write> {
    inner: W,
    written: usize,
}

impl<W: Write> CountingWriter<W> {
    fn new(inner: W) -> Self {
        Self { inner, written: 0 }
    }

    fn written(&self) -> usize {
        self.written
    }
}

impl<W: Write> Write for CountingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let written = self.inner.write(buf)?;
        self.written += written;
        Ok(written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

fn counting_writer(path: &Path) -> FluidResult<CountingWriter<BufWriter<File>>> {
    Ok(CountingWriter::new(BufWriter::new(File::create(path)?)))
}

/// PLY vertex property names in storage order: `x, y, z, nx, ny, nz, vx, vy, vz`.
const PLY_PROPERTIES: [&str; 9] = ["x", "y", "z", "nx", "ny", "nz", "vx", "vy", "vz"];

/// Write a binary little-endian `.ply` with position, normal and velocity vertex
/// properties and triangle faces, returning the byte count written.
///
/// Blender, Houdini and MeshLab read this directly; the velocity property lets
/// Cycles reconstruct motion blur without a sidecar cache.
pub fn write_ply_file(path: &Path, mesh: &FluidMesh) -> FluidResult<usize> {
    write_ply_columns(path, mesh, &[])
}

/// The layered writer also carries the scalar attributes into a PLY sidecar.
pub(crate) fn write_ply_columns(
    path: &Path,
    mesh: &FluidMesh,
    columns: &[(&str, Vec<f32>)],
) -> FluidResult<usize> {
    validate_mesh(mesh)?;

    let vertex_count = u32::try_from(mesh.positions.len()).map_err(|_| {
        FluidError::InvalidGeometry(format!(
            "mesh has {} vertices, more than the .ply header can address",
            mesh.positions.len()
        ))
    })?;
    let triangle_count = mesh.indices.len() / 3;
    let face_count = u32::try_from(triangle_count).map_err(|_| {
        FluidError::InvalidGeometry(format!(
            "mesh has {triangle_count} triangles, more than the .ply header can address"
        ))
    })?;

    let mut header = String::with_capacity(320);
    header.push_str("ply\n");
    header.push_str("format binary_little_endian 1.0\n");
    header.push_str("comment ba-fluid-gpu surface mesh\n");
    header.push_str(&format!("element vertex {vertex_count}\n"));
    for name in PLY_PROPERTIES {
        header.push_str(&format!("property float {name}\n"));
    }
    for (name, values) in columns {
        if values.len() != mesh.vertex_count() || !values.iter().all(|v| v.is_finite()) {
            return invalid_geometry(format!("invalid PLY column {name}"));
        }
        header.push_str(&format!("property float {name}\n"));
    }
    header.push_str(&format!("element face {face_count}\n"));
    header.push_str("property list uchar int vertex_indices\n");
    header.push_str("end_header\n");

    let stride = VERTEX_STRIDE + columns.len() * size_of::<f32>();
    let mut vertex_bytes = Vec::with_capacity(mesh.positions.len().saturating_mul(stride));
    for (i, ((position, normal), velocity)) in mesh
        .positions
        .iter()
        .zip(&mesh.normals)
        .zip(&mesh.velocities)
        .enumerate()
    {
        for lane in [
            position[0],
            position[1],
            position[2],
            normal[0],
            normal[1],
            normal[2],
            velocity[0],
            velocity[1],
            velocity[2],
        ] {
            push_f32(&mut vertex_bytes, lane);
        }
        for (_, values) in columns {
            push_f32(&mut vertex_bytes, values[i]);
        }
    }

    let mut face_bytes = Vec::with_capacity(triangle_count.saturating_mul(13));
    for corners in mesh.indices.as_chunks::<3>().0 {
        face_bytes.push(3u8);
        for &index in corners {
            let index = i32::try_from(index).map_err(|_| {
                FluidError::InvalidGeometry(format!(
                    "vertex index {index} does not fit the .ply signed 32-bit face layout"
                ))
            })?;
            face_bytes.extend_from_slice(&index.to_le_bytes());
        }
    }

    let mut writer = counting_writer(path)?;
    writer.write_all(header.as_bytes())?;
    writer.write_all(&vertex_bytes)?;
    writer.write_all(&face_bytes)?;
    writer.flush()?;
    Ok(writer.written())
}

// ---------------------------------------------------------------------------
// .obj (ASCII)
// ---------------------------------------------------------------------------

/// Write an ASCII `.obj` with `v`, `vn` and triangle `f` records, returning the
/// byte count written.
///
/// Normals are emitted one-to-one with vertices and referenced with `v//vn`, so
/// importers that split on smoothing groups still get the solver normals.
pub fn write_obj_file(path: &Path, mesh: &FluidMesh) -> FluidResult<usize> {
    validate_mesh(mesh)?;

    let mut writer = counting_writer(path)?;
    writer.write_all(b"# ba-fluid-gpu surface mesh\n")?;
    writer.write_all(
        format!(
            "# {} vertices, {} triangles\n",
            mesh.vertex_count(),
            mesh.triangle_count()
        )
        .as_bytes(),
    )?;

    for [x, y, z] in &mesh.positions {
        writeln!(writer, "v {x:.6} {y:.6} {z:.6}")?;
    }
    for [x, y, z] in &mesh.normals {
        writeln!(writer, "vn {x:.6} {y:.6} {z:.6}")?;
    }
    // Offset the cost of canonicalizing OBJ readback: format each remapped
    // index only once for both the vertex and its matching normal.
    let mut number = itoa::Buffer::new();
    for corners in mesh.indices.as_chunks::<3>().0 {
        writer.write_all(b"f")?;
        for &corner in corners {
            let digits = number.format(corner + 1).as_bytes();
            writer.write_all(b" ")?;
            writer.write_all(digits)?;
            writer.write_all(b"//")?;
            writer.write_all(digits)?;
        }
        writer.write_all(b"\n")?;
    }

    writer.flush()?;
    Ok(writer.written())
}

// ---------------------------------------------------------------------------
// Blender in-memory handoff
// ---------------------------------------------------------------------------

/// Zero-disk mesh payload matching Blender 5.3's `ba_mesh_upload` C ABI.
///
/// `verts_xyz` is a flat XYZ triple list, `face_verts` concatenates the 0-based
/// vertex indices of every face and `face_sizes` gives each face's loop count
/// (3 for these triangle meshes). Nothing is written to disk: the daemon hands
/// the vectors straight to the Blender bridge.
#[derive(Debug, Clone, Default)]
pub struct BlenderMeshPayload {
    /// Flat XYZ triples: `[x0, y0, z0, x1, y1, z1, ...]`.
    pub verts_xyz: Vec<f32>,
    /// Concatenated 0-based vertex indices for every face.
    pub face_verts: Vec<i32>,
    /// Number of vertices in each face (always 3 for this module).
    pub face_sizes: Vec<i32>,
    /// Shade smooth across the surface when Blender builds the mesh.
    pub smooth: bool,
}

impl BlenderMeshPayload {
    /// Number of vertices in the payload.
    pub fn vertex_count(&self) -> usize {
        self.verts_xyz.len() / 3
    }

    /// Number of faces in the payload.
    pub fn polygon_count(&self) -> usize {
        self.face_sizes.len()
    }

    /// True when the payload has no faces to hand to Blender.
    pub fn is_empty(&self) -> bool {
        self.face_sizes.is_empty()
    }
}

/// Convert a solved triangle mesh into Blender's in-memory upload payload.
///
/// Returns [`FluidError::InvalidGeometry`] for mismatched parallel arrays,
/// non-finite vertices, non-triangle index lists, out-of-bounds indices or
/// vertices that do not fit Blender's signed 32-bit face layout.
pub fn to_blender_mesh_payload(mesh: &FluidMesh, smooth: bool) -> FluidResult<BlenderMeshPayload> {
    validate_mesh(mesh)?;

    let mut verts_xyz = Vec::with_capacity(mesh.positions.len().saturating_mul(3));
    for position in &mesh.positions {
        verts_xyz.extend_from_slice(position);
    }

    let mut face_verts = Vec::with_capacity(mesh.indices.len());
    for &index in &mesh.indices {
        let signed = i32::try_from(index).map_err(|_| {
            FluidError::InvalidGeometry(format!(
                "vertex index {index} does not fit Blender's signed 32-bit face layout"
            ))
        })?;
        face_verts.push(signed);
    }

    let face_sizes = vec![3i32; mesh.indices.len() / 3];

    Ok(BlenderMeshPayload {
        verts_xyz,
        face_verts,
        face_sizes,
        smooth,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quad() -> FluidMesh {
        FluidMesh {
            positions: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 4],
            velocities: vec![
                [0.1, 0.0, 0.0],
                [0.2, 0.0, 0.0],
                [0.3, 0.0, 0.0],
                [0.4, 0.0, 0.0],
            ],
            indices: vec![0, 1, 2, 0, 2, 3],
            ..FluidMesh::default()
        }
    }

    fn spray() -> Vec<GpuWhitewater> {
        vec![
            GpuWhitewater {
                pos_life: [0.5, 0.75, 0.25, 1.5],
                vel_kind: [0.0, 1.0, 0.0, 0.0],
                meta: [0.02, 2.0, 0.5, 0.0],
            },
            GpuWhitewater {
                pos_life: [1.5, 2.75, -0.25, 0.25],
                vel_kind: [-1.0, 0.5, 2.0, 1.0],
                meta: [0.01, 1.0, 0.25, 0.0],
            },
        ]
    }

    fn sample_frame() -> BfluidFrame {
        BfluidFrame {
            frame: 4242,
            mesh: quad(),
            whitewater: spray(),
        }
    }

    struct Offsets {
        normals: usize,
        velocities: usize,
        indices: usize,
        whitewater: usize,
    }

    fn offsets(vertex_count: usize, index_count: usize) -> Offsets {
        let positions = BFLUID_HEADER_LEN;
        let normals = positions + vertex_count * 12;
        let velocities = normals + vertex_count * 12;
        let indices = velocities + vertex_count * 12;
        let whitewater = indices + index_count * 4;
        Offsets {
            normals,
            velocities,
            indices,
            whitewater,
        }
    }

    fn f32_at(bytes: &[u8], offset: usize) -> f32 {
        f32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("4 bytes"))
    }

    fn u32_at(bytes: &[u8], offset: usize) -> u32 {
        u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("4 bytes"))
    }

    fn i32_at(bytes: &[u8], offset: usize) -> i32 {
        i32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("4 bytes"))
    }

    fn is_invalid_geometry<T>(result: FluidResult<T>) -> bool {
        matches!(result, Err(FluidError::InvalidGeometry(_)))
    }

    fn resign_v2(bytes: &mut [u8]) {
        assert!(bytes.len() >= BFLUID_V2_HEADER_LEN);
        let checksum = codec::checksum_split(
            &bytes[..BFLUID_V2_HEADER_PREFIX_LEN],
            &bytes[BFLUID_V2_HEADER_LEN..],
        );
        bytes[BFLUID_V2_HEADER_PREFIX_LEN..BFLUID_V2_HEADER_LEN].copy_from_slice(&checksum);
    }

    fn craft_v2_header(n: u32, m: u32, w: u32, s: u32, flags: u32) -> Vec<u8> {
        let mut bytes = vec![0u8; BFLUID_V2_HEADER_LEN];
        bytes[0..4].copy_from_slice(&BFLUID_MAGIC);
        bytes[4..8].copy_from_slice(&BFLUID_VERSION_V2.to_le_bytes());
        bytes[8..12].copy_from_slice(&42u32.to_le_bytes());
        bytes[12..16].copy_from_slice(&n.to_le_bytes());
        bytes[16..20].copy_from_slice(&m.to_le_bytes());
        bytes[20..24].copy_from_slice(&w.to_le_bytes());
        bytes[24..28].copy_from_slice(&s.to_le_bytes());
        bytes[28..32].copy_from_slice(&flags.to_le_bytes());
        bytes[32..60].copy_from_slice(&DomainTransform::identity().to_le_bytes());
        bytes
    }

    fn push_raw_chunk(out: &mut Vec<u8>, raw: &[u8]) {
        out.push(codec::CODEC_RAW);
        out.extend_from_slice(&(raw.len() as u64).to_le_bytes());
        out.extend_from_slice(raw);
    }

    fn bits3(values: &[[f32; 3]]) -> Vec<[u32; 3]> {
        values
            .iter()
            .map(|v| v.map(f32::to_bits))
            .collect::<Vec<_>>()
    }

    #[test]
    fn bfluid_roundtrip_preserves_every_field() {
        let frame = sample_frame();
        let bytes = write_bfluid_v1_bytes(&frame).expect("encode");
        let layout = offsets(4, 6);

        assert_eq!(
            bytes.len(),
            layout.whitewater + 2 * BFLUID_WHITEWATER_STRIDE
        );
        assert_eq!(bytes.len(), BFLUID_HEADER_LEN + 4 * 36 + 6 * 4 + 2 * 48);

        assert_eq!(&bytes[0..4], b"BFLD");
        assert_eq!(u32_at(&bytes, 4), BFLUID_VERSION_V1);
        assert_eq!(u32_at(&bytes, 8), 4242);
        assert_eq!(u32_at(&bytes, 12), 4);
        assert_eq!(u32_at(&bytes, 16), 6);
        assert_eq!(u32_at(&bytes, 20), 2);

        assert_eq!(f32_at(&bytes, BFLUID_HEADER_LEN), 0.0);
        assert_eq!(f32_at(&bytes, BFLUID_HEADER_LEN + 4), 0.0);
        assert_eq!(f32_at(&bytes, layout.normals + 8), 1.0);
        assert_eq!(f32_at(&bytes, layout.velocities), 0.1);
        assert_eq!(u32_at(&bytes, layout.indices + 4), 1);
        assert_eq!(f32_at(&bytes, layout.whitewater + 12), 1.5);
        assert_eq!(u32_at(&bytes, layout.whitewater + 16), 0);

        let decoded = read_bfluid_bytes(&bytes).expect("decode");
        assert_eq!(decoded.frame, 4242);
        assert_eq!(decoded.mesh.indices, vec![0, 1, 2, 0, 2, 3]);
        assert_eq!(decoded.mesh.positions, frame.mesh.positions);
        assert_eq!(decoded.mesh.normals, frame.mesh.normals);
        assert_eq!(decoded.mesh.velocities, frame.mesh.velocities);
        assert_eq!(decoded.whitewater.len(), 2);
        for (actual, expected) in decoded.whitewater.iter().zip(&frame.whitewater) {
            assert_eq!(actual.pos_life, expected.pos_life);
            assert_eq!(actual.vel_kind, expected.vel_kind);
            assert_eq!(actual.meta, expected.meta);
        }
        assert_eq!(decoded.mesh.vertex_count(), 4);
        assert_eq!(decoded.mesh.triangle_count(), 2);
        assert!(!decoded.mesh.is_empty());
    }

    #[test]
    fn bfluid_empty_frame_roundtrips() {
        let bytes = write_bfluid_v1_bytes(&BfluidFrame::default()).expect("encode");
        assert_eq!(bytes.len(), BFLUID_HEADER_LEN);
        let decoded = read_bfluid_bytes(&bytes).expect("decode");
        assert_eq!(decoded.frame, 0);
        assert!(decoded.mesh.positions.is_empty());
        assert!(decoded.mesh.indices.is_empty());
        assert!(decoded.whitewater.is_empty());
        assert!(decoded.mesh.is_empty());
    }

    #[test]
    fn bfluid_rejects_bad_magic() {
        let mut bytes = write_bfluid_v1_bytes(&sample_frame()).expect("encode");
        bytes[0] = b'X';
        assert!(is_invalid_geometry(read_bfluid_bytes(&bytes)));
    }

    #[test]
    fn bfluid_rejects_unknown_version() {
        let v1 = write_bfluid_v1_bytes(&sample_frame()).expect("encode");
        for version in [0u32, 2, 3, u32::MAX] {
            let mut bytes = v1.clone();
            bytes[4..8].copy_from_slice(&version.to_le_bytes());
            assert!(
                is_invalid_geometry(read_bfluid_bytes(&bytes)),
                "v1 header with version {version} must be rejected"
            );
        }
        let v2 = write_bfluid_bytes(&sample_frame()).expect("encode");
        for version in [0u32, 1, 3, u32::MAX] {
            let mut bytes = v2.clone();
            bytes[4..8].copy_from_slice(&version.to_le_bytes());
            assert!(
                is_invalid_geometry(read_bfluid_bytes(&bytes)),
                "v2 header with version {version} must be rejected"
            );
        }
    }

    #[test]
    fn bfluid_rejects_every_truncation() {
        let bytes = write_bfluid_v1_bytes(&sample_frame()).expect("encode");
        for cut in 0..bytes.len() {
            assert!(
                is_invalid_geometry(read_bfluid_bytes(&bytes[..cut])),
                "prefix of {cut} bytes must be rejected"
            );
        }
    }

    #[test]
    fn bfluid_rejects_trailing_bytes() {
        let mut bytes = write_bfluid_v1_bytes(&sample_frame()).expect("encode");
        bytes.push(0);
        assert!(is_invalid_geometry(read_bfluid_bytes(&bytes)));
    }

    #[test]
    fn bfluid_rejects_non_finite_vertices_on_write() {
        let mut frame = sample_frame();
        frame.mesh.positions[1][1] = f32::NAN;
        assert!(is_invalid_geometry(write_bfluid_v1_bytes(&frame)));

        let mut frame = sample_frame();
        frame.mesh.normals[0][2] = f32::INFINITY;
        assert!(is_invalid_geometry(write_bfluid_v1_bytes(&frame)));

        let mut frame = sample_frame();
        frame.mesh.velocities[3][0] = f32::NEG_INFINITY;
        assert!(is_invalid_geometry(write_bfluid_v1_bytes(&frame)));

        let mut frame = sample_frame();
        frame.whitewater[0].meta[0] = f32::NEG_INFINITY;
        assert!(is_invalid_geometry(write_bfluid_v1_bytes(&frame)));
    }

    #[test]
    fn bfluid_rejects_non_finite_payload_floats() {
        let layout = offsets(4, 6);

        let mut bytes = write_bfluid_v1_bytes(&sample_frame()).expect("encode");
        bytes[BFLUID_HEADER_LEN..BFLUID_HEADER_LEN + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(is_invalid_geometry(read_bfluid_bytes(&bytes)));

        let mut bytes = write_bfluid_v1_bytes(&sample_frame()).expect("encode");
        bytes[layout.normals..layout.normals + 4].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(is_invalid_geometry(read_bfluid_bytes(&bytes)));

        let mut bytes = write_bfluid_v1_bytes(&sample_frame()).expect("encode");
        bytes[layout.velocities..layout.velocities + 4]
            .copy_from_slice(&f32::NEG_INFINITY.to_le_bytes());
        assert!(is_invalid_geometry(read_bfluid_bytes(&bytes)));
    }

    #[test]
    fn bfluid_rejects_mismatched_parallel_arrays_on_write() {
        let mut frame = sample_frame();
        frame.mesh.normals.pop();
        assert!(is_invalid_geometry(write_bfluid_v1_bytes(&frame)));

        let mut frame = sample_frame();
        frame.mesh.velocities.clear();
        assert!(is_invalid_geometry(write_bfluid_v1_bytes(&frame)));
    }

    #[test]
    fn bfluid_rejects_out_of_bounds_index_on_write() {
        let mut frame = sample_frame();
        frame.mesh.indices[4] = 4;
        assert!(is_invalid_geometry(write_bfluid_v1_bytes(&frame)));
    }

    #[test]
    fn bfluid_rejects_out_of_bounds_index_in_bytes() {
        let mut bytes = write_bfluid_v1_bytes(&sample_frame()).expect("encode");
        let layout = offsets(4, 6);
        bytes[layout.indices..layout.indices + 4].copy_from_slice(&4u32.to_le_bytes());
        assert!(is_invalid_geometry(read_bfluid_bytes(&bytes)));
    }

    #[test]
    fn bfluid_rejects_non_triangle_index_count() {
        let mut bytes = write_bfluid_v1_bytes(&sample_frame()).expect("encode");
        let layout = offsets(4, 6);
        bytes[16..20].copy_from_slice(&4u32.to_le_bytes());
        bytes.truncate(layout.indices + 4 * 4);
        assert!(is_invalid_geometry(read_bfluid_bytes(&bytes)));
    }

    #[test]
    fn bfluid_rejects_hostile_counts_without_allocating() {
        let mut bytes = vec![0u8; BFLUID_HEADER_LEN];
        bytes[0..4].copy_from_slice(&BFLUID_MAGIC);
        bytes[4..8].copy_from_slice(&BFLUID_VERSION_V1.to_le_bytes());
        bytes[8..12].copy_from_slice(&7u32.to_le_bytes());
        bytes[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        bytes[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
        bytes[20..24].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(is_invalid_geometry(read_bfluid_bytes(&bytes)));
    }

    #[test]
    fn whitewater_kind_validation_accepts_only_spray_foam_bubble() {
        assert!(whitewater_kind_is_valid(0.0));
        assert!(whitewater_kind_is_valid(1.0));
        assert!(whitewater_kind_is_valid(2.0));
        for kind in [
            -0.5,
            1.5,
            2.5,
            3.0,
            -1.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            assert!(
                !whitewater_kind_is_valid(kind),
                "kind {kind} must be rejected"
            );
        }
    }

    #[test]
    fn bfluid_rejects_invalid_whitewater_kind() {
        let mut frame = sample_frame();
        frame.whitewater[0].vel_kind[3] = 7.0;
        assert!(is_invalid_geometry(write_bfluid_v1_bytes(&frame)));

        let mut frame = sample_frame();
        frame.whitewater[1].vel_kind[3] = 1.5;
        assert!(is_invalid_geometry(write_bfluid_v1_bytes(&frame)));

        let mut bytes = write_bfluid_v1_bytes(&sample_frame()).expect("encode");
        let layout = offsets(4, 6);
        bytes[layout.whitewater + 28..layout.whitewater + 32]
            .copy_from_slice(&3.0f32.to_le_bytes());
        assert!(is_invalid_geometry(read_bfluid_bytes(&bytes)));
    }

    #[test]
    fn bfluid_v2_empty_frame_is_exactly_the_header() {
        let bytes = write_bfluid_bytes(&BfluidFrame::default()).expect("encode");
        assert_eq!(bytes.len(), BFLUID_V2_HEADER_LEN);
        assert_eq!(&bytes[0..4], b"BFLD");
        assert_eq!(u32_at(&bytes, 4), BFLUID_VERSION_V2);
        assert_eq!(u32_at(&bytes, 8), 0);
        assert_eq!(u32_at(&bytes, 28), 0);
        assert_eq!(u32_at(&bytes, 60), 0);
        let header = read_bfluid_header(&bytes).expect("header");
        assert_eq!(
            header,
            BfluidHeader {
                version: BFLUID_VERSION_V2,
                frame: 0,
                mc_vertices: 0,
                mc_indices: 0,
                sphere_count: 0,
                whitewater_count: 0,
                flags: 0,
                transform: DomainTransform::identity(),
            }
        );
        assert_eq!(header.expanded_vertices(), Some(0));
        assert_eq!(header.expanded_triangles(), Some(0));
        let parts = read_bfluid_parts_bytes(&bytes).expect("parts");
        assert_eq!(parts.version, BFLUID_VERSION_V2);
        assert!(parts.mesh.is_empty());
        assert!(parts.ballistic_spheres.is_empty());
        assert!(parts.whitewater.is_empty());
        let frame = read_bfluid_bytes(&bytes).expect("frame");
        assert_eq!(frame.frame, 0);
        assert!(frame.mesh.is_empty());
    }

    #[test]
    fn bfluid_v2_lossless_roundtrip_is_bit_exact_with_spheres() {
        let mut frame = sample_frame();
        frame.mesh.positions = vec![
            [f32::from_bits(0x8000_0000), -3.25, f32::from_bits(1)],
            [f32::from_bits(0x3a83_126f), 0.0, -0.0],
            [1.0, f32::from_bits(0x7f7f_ffff), 1e-30],
            [-1.5, 2.5, 0.125],
        ];
        frame.mesh.normals = vec![
            [0.5, -0.25, 0.75],
            [-0.0, 0.0, -1.0],
            [0.1, 0.2, 0.3],
            [1.0, 0.0, 0.0],
        ];
        frame.mesh.velocities = vec![
            [-0.0, 1000.0, -1.0e-20],
            [0.5, -0.25, 3.0],
            [1.0e6, -2.0e5, 0.0],
            [0.001, 0.002, 0.003],
        ];
        frame.mesh.indices = vec![0, 1, 2, 2, 3, 0, 0, 2, 1];
        frame.whitewater = vec![
            GpuWhitewater {
                pos_life: [-0.0, 0.5, 1.5, 0.75],
                vel_kind: [0.25, -0.5, 1.0, 0.0],
                meta: [-0.0, 1.000_000_1, 0.5, 1.5],
            },
            GpuWhitewater {
                pos_life: [2.0, -3.0, 4.0, -0.0],
                vel_kind: [-1.0, 70_000.0, 0.125, 2.0],
                meta: [0.125, 2.0, 0.25, -0.0],
            },
        ];
        let spheres = vec![
            BallisticSphere {
                centre: [
                    f32::from_bits(0x3f80_0001),
                    -0.0,
                    f32::from_bits(0x8000_0000),
                ],
                radius: 0.375,
                velocity: [-0.0, 12.5, -3.25],
            },
            BallisticSphere {
                centre: [10.0, -20.0, 30.0],
                radius: 0.0,
                velocity: [0.5, 0.25, 0.125],
            },
        ];
        let options = BfluidWriteOptions::lossless();
        let bytes = write_bfluid_v2_bytes(&frame, &spheres, &options).expect("encode v2 lossless");
        let flags = u32_at(&bytes, 28);
        assert_eq!(
            flags
                & (BFLUID_V2_FLAG_POS_QUANTIZED
                    | BFLUID_V2_FLAG_NORMALS_OCT16
                    | BFLUID_V2_FLAG_VEL_F16
                    | BFLUID_V2_FLAG_SPHERES_QUANTIZED
                    | BFLUID_V2_FLAG_WW_POS_QUANTIZED
                    | BFLUID_V2_FLAG_WW_VEL_F16),
            0
        );

        let header = read_bfluid_header(&bytes).expect("header");
        assert_eq!(header.version, BFLUID_VERSION_V2);
        assert_eq!(header.frame, 4242);
        assert_eq!(header.mc_vertices, 4);
        assert_eq!(header.mc_indices, 9);
        assert_eq!(header.sphere_count, 2);
        assert_eq!(header.whitewater_count, 2);
        assert_eq!(header.flags, flags);
        assert_eq!(header.transform, DomainTransform::identity());
        assert_eq!(header.expanded_vertices(), Some(4 + 2 * 42));
        assert_eq!(header.expanded_triangles(), Some(3 + 2 * 80));

        let parts = read_bfluid_parts_bytes(&bytes).expect("decode parts");
        assert_eq!(parts.version, BFLUID_VERSION_V2);
        assert_eq!(parts.frame, 4242);
        assert_eq!(bits3(&parts.mesh.positions), bits3(&frame.mesh.positions));
        assert_eq!(bits3(&parts.mesh.normals), bits3(&frame.mesh.normals));
        assert_eq!(bits3(&parts.mesh.velocities), bits3(&frame.mesh.velocities));
        assert_eq!(parts.mesh.indices, frame.mesh.indices);
        assert_eq!(parts.ballistic_spheres.len(), 2);
        for (actual, expected) in parts.ballistic_spheres.iter().zip(&spheres) {
            assert_eq!(
                actual.centre.map(f32::to_bits),
                expected.centre.map(f32::to_bits)
            );
            assert_eq!(actual.radius.to_bits(), expected.radius.to_bits());
            assert_eq!(
                actual.velocity.map(f32::to_bits),
                expected.velocity.map(f32::to_bits)
            );
        }
        for (actual, expected) in parts.whitewater.iter().zip(&frame.whitewater) {
            assert_eq!(
                actual.pos_life.map(f32::to_bits),
                expected.pos_life.map(f32::to_bits)
            );
            assert_eq!(
                actual.vel_kind.map(f32::to_bits),
                expected.vel_kind.map(f32::to_bits)
            );
            assert_eq!(
                actual.meta.map(f32::to_bits),
                expected.meta.map(f32::to_bits)
            );
        }
        let expanded = read_bfluid_bytes(&bytes).expect("decode frame");
        assert_eq!(expanded.mesh.positions.len(), 4 + 2 * 42);
        assert_eq!(expanded.mesh.indices.len(), 9 + 2 * 240);
        assert_eq!(expanded.mesh.triangle_count(), 3 + 2 * 80);
        assert_eq!(expanded.whitewater.len(), 2);
    }

    #[test]
    fn bfluid_v2_visually_lossless_uses_quantized_sections() {
        let mut frame = sample_frame();
        frame.mesh.normals = compute_normals_with_fallback(
            &frame.mesh.positions,
            &frame.mesh.indices,
            [0.0, 0.0, 1.0],
        )
        .expect("normals");
        frame.whitewater = vec![
            GpuWhitewater {
                pos_life: [0.25, 0.5, 0.75, 1.5],
                vel_kind: [0.5, -0.25, 0.125, 0.0],
                meta: [0.0625, 2.0, 0.5, 0.0],
            },
            GpuWhitewater {
                pos_life: [1.25, 1.5, 1.75, 0.75],
                vel_kind: [-0.5, 0.25, -0.125, 1.0],
                meta: [0.03125, 1.5, 0.25, 1.0],
            },
            GpuWhitewater {
                pos_life: [2.25, 2.5, 2.75, 1.5],
                vel_kind: [0.0, 0.5, 0.0, 2.0],
                meta: [0.125, 2.0, 0.5, 2.0],
            },
        ];
        let transform =
            DomainTransform::from_euler_xyz([1.0, -2.0, 0.5], [0.3, -0.5, 0.7]).expect("transform");
        let spheres = vec![
            BallisticSphere {
                centre: [0.5, 1.0, 1.5],
                radius: 0.25,
                velocity: [1.0, -0.5, 0.25],
            },
            BallisticSphere {
                centre: [2.0, 3.0, 4.0],
                radius: 0.125,
                velocity: [-1.0, 0.75, -0.25],
            },
        ];
        let options = BfluidWriteOptions {
            compression: CacheCompression::VisuallyLossless,
            pos_step: Some(0.001),
            transform,
            ww_drop_time: Some(1.0),
            ww_radius_step: None,
            ww_lifetime_cap: None,
        };
        let bytes = write_bfluid_v2_bytes(&frame, &spheres, &options).expect("encode");
        let flags = u32_at(&bytes, 28);
        assert!(flags & BFLUID_V2_FLAG_POS_QUANTIZED != 0);
        assert!(flags & BFLUID_V2_FLAG_RECOMPUTE_NORMALS != 0);
        assert!(flags & BFLUID_V2_FLAG_NORMALS_OCT16 == 0);
        assert!(flags & BFLUID_V2_FLAG_VEL_F16 != 0);
        assert!(flags & BFLUID_V2_FLAG_SPHERES_QUANTIZED != 0);
        assert!(flags & BFLUID_V2_FLAG_WW_POS_QUANTIZED != 0);
        assert!(flags & BFLUID_V2_FLAG_WW_VEL_F16 != 0);
        assert!(flags & BFLUID_V2_FLAG_WW_RADIUS_U16 != 0);
        assert!(flags & BFLUID_V2_FLAG_WW_LIFETIME_F16 != 0);
        assert!(flags & BFLUID_V2_FLAG_WW_DERIVE_LIFE != 0);
        assert!(flags & BFLUID_V2_FLAG_WW_SLOT_U32_DELTA != 0);

        let header = read_bfluid_header(&bytes).expect("header");
        assert_eq!(header.transform, transform);
        let parts = read_bfluid_parts_bytes(&bytes).expect("decode parts");
        assert_eq!(parts.transform, transform);
        for (actual, expected) in parts.mesh.positions.iter().zip(&frame.mesh.positions) {
            for axis in 0..3 {
                assert!((actual[axis] - expected[axis]).abs() <= 0.001);
            }
        }
        for (actual, expected) in parts.mesh.normals.iter().zip(&frame.mesh.normals) {
            let dot = actual[0] * expected[0] + actual[1] * expected[1] + actual[2] * expected[2];
            assert!(dot > 0.999);
        }
        for (actual, expected) in parts.mesh.velocities.iter().zip(&frame.mesh.velocities) {
            for axis in 0..3 {
                assert!(
                    (actual[axis] - expected[axis]).abs() <= expected[axis].abs() * 1e-3 + 1e-4
                );
            }
        }
        assert_eq!(parts.mesh.indices.len(), frame.mesh.indices.len());
        assert_eq!(parts.ballistic_spheres.len(), spheres.len());
        for (actual, expected) in parts.ballistic_spheres.iter().zip(&spheres) {
            for axis in 0..3 {
                assert!((actual.centre[axis] - expected.centre[axis]).abs() <= 0.001);
                assert!(
                    (actual.velocity[axis] - expected.velocity[axis]).abs()
                        <= expected.velocity[axis].abs() * 1e-3 + 1e-4
                );
            }
            assert!((actual.radius - expected.radius).abs() <= expected.radius * 1e-3);
        }

        let mut applied = frame.whitewater.clone();
        apply_whitewater_scalar_quantization(&mut applied, &options);
        assert_eq!(parts.whitewater.len(), applied.len());
        for (decoded, expected) in parts.whitewater.iter().zip(&applied) {
            assert_eq!(decoded.meta[0].to_bits(), expected.meta[0].to_bits());
            assert_eq!(decoded.meta[1].to_bits(), expected.meta[1].to_bits());
            assert_eq!(
                decoded.pos_life[3].to_bits(),
                expected.pos_life[3].to_bits()
            );
        }

        let mut untouched = frame.whitewater.clone();
        apply_whitewater_scalar_quantization(&mut untouched, &BfluidWriteOptions::lossless());
        for (actual, expected) in untouched.iter().zip(&frame.whitewater) {
            assert_eq!(
                actual.pos_life.map(f32::to_bits),
                expected.pos_life.map(f32::to_bits)
            );
            assert_eq!(
                actual.meta.map(f32::to_bits),
                expected.meta.map(f32::to_bits)
            );
        }
    }

    #[test]
    fn bfluid_v2_rejects_every_truncation_trailing_and_checksum_flips() {
        let spheres = vec![BallisticSphere {
            centre: [0.5, 0.25, 0.75],
            radius: 0.125,
            velocity: [0.5, 0.0, -0.5],
        }];
        let bytes =
            write_bfluid_v2_bytes(&sample_frame(), &spheres, &BfluidWriteOptions::default())
                .expect("encode");
        for cut in 0..bytes.len() {
            assert!(
                is_invalid_geometry(read_bfluid_bytes(&bytes[..cut])),
                "v2 prefix of {cut} bytes must be rejected"
            );
        }
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(is_invalid_geometry(read_bfluid_bytes(&trailing)));

        let mut checksum_flip = bytes.clone();
        checksum_flip[64] ^= 1;
        assert!(is_invalid_geometry(read_bfluid_bytes(&checksum_flip)));
        assert!(
            read_bfluid_header(&checksum_flip).is_ok(),
            "read_bfluid_header must not verify the payload checksum"
        );
        let mut payload_flip = bytes.clone();
        payload_flip[96] ^= 1;
        assert!(is_invalid_geometry(read_bfluid_bytes(&payload_flip)));
        assert!(is_invalid_geometry(read_bfluid_bytes(&[])));
        assert!(is_invalid_geometry(read_bfluid_bytes(&bytes[..7])));
    }

    #[test]
    fn bfluid_v2_rejects_bad_client_flags_reserved_and_transform() {
        let sample = write_bfluid_bytes(&sample_frame()).expect("encode");
        let mut unknown = sample.clone();
        unknown[28..32].copy_from_slice(&(BFLUID_V2_KNOWN_FLAGS + 1).to_le_bytes());
        resign_v2(&mut unknown);
        assert!(is_invalid_geometry(read_bfluid_header(&unknown)));
        assert!(is_invalid_geometry(read_bfluid_bytes(&unknown)));

        let mut both_normals = sample.clone();
        let conflicting = BFLUID_V2_FLAG_RECOMPUTE_NORMALS | BFLUID_V2_FLAG_NORMALS_OCT16;
        both_normals[28..32].copy_from_slice(&conflicting.to_le_bytes());
        resign_v2(&mut both_normals);
        assert!(is_invalid_geometry(read_bfluid_header(&both_normals)));
        assert!(is_invalid_geometry(read_bfluid_bytes(&both_normals)));

        let mut reserved = sample.clone();
        reserved[60..64].copy_from_slice(&1u32.to_le_bytes());
        resign_v2(&mut reserved);
        assert!(is_invalid_geometry(read_bfluid_header(&reserved)));
        assert!(is_invalid_geometry(read_bfluid_bytes(&reserved)));

        let mut bad_transform = sample;
        bad_transform[44..48].copy_from_slice(&2.0f32.to_le_bytes());
        resign_v2(&mut bad_transform);
        assert!(is_invalid_geometry(read_bfluid_header(&bad_transform)));
        assert!(is_invalid_geometry(read_bfluid_bytes(&bad_transform)));

        let empty = write_bfluid_bytes(&BfluidFrame::default()).expect("encode");
        for flag in [
            BFLUID_V2_FLAG_POS_QUANTIZED,
            BFLUID_V2_FLAG_RECOMPUTE_NORMALS,
            BFLUID_V2_FLAG_NORMALS_OCT16,
            BFLUID_V2_FLAG_VEL_F16,
            BFLUID_V2_FLAG_INDEX_ROTATIONS,
            BFLUID_V2_FLAG_SPHERES_QUANTIZED,
            BFLUID_V2_FLAG_WW_POS_QUANTIZED,
            BFLUID_V2_FLAG_WW_VEL_F16,
            BFLUID_V2_FLAG_WW_RADIUS_U16,
            BFLUID_V2_FLAG_WW_LIFETIME_F16,
            BFLUID_V2_FLAG_WW_DERIVE_LIFE,
            BFLUID_V2_FLAG_WW_SLOT_U32_DELTA,
        ] {
            let mut bytes = empty.clone();
            bytes[28..32].copy_from_slice(&flag.to_le_bytes());
            resign_v2(&mut bytes);
            assert!(
                is_invalid_geometry(read_bfluid_header(&bytes)),
                "flag {flag:#x} with zero counts must be rejected"
            );
            assert!(is_invalid_geometry(read_bfluid_bytes(&bytes)));
        }
    }

    #[test]
    fn bfluid_v2_hostile_counts_with_valid_checksum_do_not_allocate() {
        let mut header_only = craft_v2_header(u32::MAX, 0, 0, 0, 0);
        resign_v2(&mut header_only);
        assert!(read_bfluid_header(&header_only).is_ok());
        assert!(is_invalid_geometry(read_bfluid_parts_bytes(&header_only)));

        let mut hostile_both = craft_v2_header(u32::MAX, u32::MAX, 0, 0, 0);
        resign_v2(&mut hostile_both);
        assert!(read_bfluid_header(&hostile_both).is_ok());
        assert!(is_invalid_geometry(read_bfluid_parts_bytes(&hostile_both)));

        let mut hostile_spheres = craft_v2_header(1, 0, 0, u32::MAX, 0);
        resign_v2(&mut hostile_spheres);
        assert!(is_invalid_geometry(read_bfluid_header(&hostile_spheres)));
        assert!(is_invalid_geometry(read_bfluid_parts_bytes(
            &hostile_spheres
        )));

        // Huge triangle count: positions and velocities decompress to 4 bytes,
        // then the meshopt lower bound rejects the tiny meshopt length before
        // reading or allocating indices.
        let mut hostile_indices =
            craft_v2_header(1, 4_294_967_295, 0, 0, BFLUID_V2_FLAG_RECOMPUTE_NORMALS);
        for _ in 0..3 {
            push_raw_chunk(&mut hostile_indices, &0u32.to_le_bytes());
        }
        for _ in 0..3 {
            push_raw_chunk(&mut hostile_indices, &0u32.to_le_bytes());
        }
        hostile_indices.extend_from_slice(&17u64.to_le_bytes());
        resign_v2(&mut hostile_indices);
        assert!(is_invalid_geometry(read_bfluid_parts_bytes(
            &hostile_indices
        )));

        // Tiny Zstandard chunks claiming a u32::MAX vertex count must fail
        // streaming decompression without allocating the claimed payload.
        let (chunk_codec, zstd_bytes) = codec::encode_chunk(&[0u8; 1024]);
        assert_eq!(chunk_codec, codec::CODEC_ZSTD);
        let mut zstd_hostile = craft_v2_header(u32::MAX, 0, 0, 0, 0);
        for _ in 0..9 {
            zstd_hostile.push(chunk_codec);
            zstd_hostile.extend_from_slice(&(zstd_bytes.len() as u64).to_le_bytes());
            zstd_hostile.extend_from_slice(&zstd_bytes);
        }
        resign_v2(&mut zstd_hostile);
        assert!(is_invalid_geometry(read_bfluid_parts_bytes(&zstd_hostile)));
    }

    #[test]
    fn bfluid_v2_normals_recompute_oct16_and_non_unit_fallback() {
        let mut frame = sample_frame();
        frame.whitewater.clear();
        frame.mesh.normals = compute_normals_with_fallback(
            &frame.mesh.positions,
            &frame.mesh.indices,
            [0.0, 0.0, 1.0],
        )
        .expect("normals");
        let recompute =
            write_bfluid_v2_bytes(&frame, &[], &BfluidWriteOptions::lossless()).expect("encode");
        assert!(u32_at(&recompute, 28) & BFLUID_V2_FLAG_RECOMPUTE_NORMALS != 0);
        assert!(u32_at(&recompute, 28) & BFLUID_V2_FLAG_NORMALS_OCT16 == 0);
        let decoded = read_bfluid_parts_bytes(&recompute).expect("decode");
        assert_eq!(bits3(&decoded.mesh.normals), bits3(&frame.mesh.normals));

        let tilted = [0.1_f32, 0.0, (1.0_f32 - 0.01).sqrt()];
        let mut oct_frame = sample_frame();
        oct_frame.whitewater.clear();
        oct_frame.mesh.normals = vec![tilted; 4];
        let oct_bytes = write_bfluid_v2_bytes(
            &oct_frame,
            &[],
            &BfluidWriteOptions {
                compression: CacheCompression::VisuallyLossless,
                ..BfluidWriteOptions::default()
            },
        )
        .expect("encode oct");
        let oct_flags = u32_at(&oct_bytes, 28);
        assert!(oct_flags & BFLUID_V2_FLAG_NORMALS_OCT16 != 0);
        assert!(oct_flags & BFLUID_V2_FLAG_RECOMPUTE_NORMALS == 0);
        let oct_decoded = read_bfluid_parts_bytes(&oct_bytes).expect("decode oct");
        for normal in &oct_decoded.mesh.normals {
            let len =
                (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-5);
            let dot = normal[0] * tilted[0] + normal[1] * tilted[1] + normal[2] * tilted[2];
            assert!(dot > 0.999);
        }

        let mut non_unit = sample_frame();
        non_unit.whitewater.clear();
        non_unit.mesh.normals = vec![
            [0.0, 0.0, 1.0],
            [2.0, 0.0, 0.0],
            [0.0, -2.0, 0.0],
            [0.0, 0.0, 0.0],
        ];
        let fallback_bytes = write_bfluid_v2_bytes(
            &non_unit,
            &[],
            &BfluidWriteOptions {
                compression: CacheCompression::VisuallyLossless,
                ..BfluidWriteOptions::default()
            },
        )
        .expect("encode fallback");
        let fallback_flags = u32_at(&fallback_bytes, 28);
        assert!(fallback_flags & BFLUID_V2_FLAG_RECOMPUTE_NORMALS == 0);
        assert!(fallback_flags & BFLUID_V2_FLAG_NORMALS_OCT16 == 0);
        let fallback_decoded = read_bfluid_parts_bytes(&fallback_bytes).expect("decode fallback");
        assert_eq!(
            bits3(&fallback_decoded.mesh.normals),
            bits3(&non_unit.mesh.normals)
        );

        let transform =
            DomainTransform::from_euler_xyz([1.5, -2.5, 3.5], [0.2, -0.4, 0.6]).expect("transform");
        let fallback_normal = transform.dir_local_to_world([0.0, 0.0, 1.0]);
        let oriented = BfluidFrame {
            frame: 9,
            mesh: FluidMesh {
                positions: vec![[1.0, 2.0, 3.0]],
                normals: vec![fallback_normal],
                velocities: vec![[0.0, 0.0, 0.0]],
                ..FluidMesh::default()
            },
            whitewater: vec![],
        };
        let oriented_options = BfluidWriteOptions {
            compression: CacheCompression::Lossless,
            transform,
            ..BfluidWriteOptions::default()
        };
        let oriented_bytes =
            write_bfluid_v2_bytes(&oriented, &[], &oriented_options).expect("encode");
        assert!(u32_at(&oriented_bytes, 28) & BFLUID_V2_FLAG_RECOMPUTE_NORMALS != 0);
        let oriented_decoded = read_bfluid_parts_bytes(&oriented_bytes).expect("decode");
        assert_eq!(oriented_decoded.transform, transform);
        assert_eq!(
            oriented_decoded.mesh.normals[0].map(f32::to_bits),
            fallback_normal.map(f32::to_bits)
        );
    }

    #[test]
    fn bfluid_v2_ballistic_spheres_quantized_roundtrip_and_fallback() {
        let frame = BfluidFrame {
            frame: 77,
            mesh: quad(),
            whitewater: vec![],
        };
        let transform =
            DomainTransform::from_euler_xyz([0.5, -1.0, 2.0], [0.4, 0.2, -0.6]).expect("transform");
        let spheres = vec![
            BallisticSphere {
                centre: [0.25, 0.5, 0.75],
                radius: 0.25,
                velocity: [1.0, -2.0, 0.5],
            },
            BallisticSphere {
                centre: [1.25, -0.5, 2.75],
                radius: 0.125,
                velocity: [-0.5, 0.25, 1.5],
            },
        ];
        let options = BfluidWriteOptions {
            compression: CacheCompression::VisuallyLossless,
            pos_step: Some(0.001),
            transform,
            ..BfluidWriteOptions::default()
        };
        let bytes = write_bfluid_v2_bytes(&frame, &spheres, &options).expect("encode");
        assert!(u32_at(&bytes, 28) & BFLUID_V2_FLAG_SPHERES_QUANTIZED != 0);
        let parts = read_bfluid_parts_bytes(&bytes).expect("parts");
        assert_eq!(parts.transform, transform);
        for (actual, expected) in parts.ballistic_spheres.iter().zip(&spheres) {
            for axis in 0..3 {
                assert!((actual.centre[axis] - expected.centre[axis]).abs() <= 0.001);
                assert!(
                    (actual.velocity[axis] - expected.velocity[axis]).abs()
                        <= expected.velocity[axis].abs() * 1e-3 + 1e-4
                );
            }
            assert!((actual.radius - expected.radius).abs() <= expected.radius * 1e-3);
        }
        let header = read_bfluid_header(&bytes).expect("header");
        let expanded = read_bfluid_bytes(&bytes).expect("frame");
        assert_eq!(
            expanded.mesh.positions.len(),
            header.expanded_vertices().expect("vertices")
        );
        assert_eq!(
            expanded.mesh.triangle_count(),
            header.expanded_triangles().expect("triangles")
        );
        assert_eq!(expanded.mesh.indices.len(), 6 + spheres.len() * 240);

        let overflow_velocity = vec![BallisticSphere {
            centre: [0.5, 0.5, 0.5],
            radius: 0.25,
            velocity: [70_000.0, 0.0, 0.0],
        }];
        let lossless =
            write_bfluid_v2_bytes(&frame, &overflow_velocity, &options).expect("encode fallback");
        assert!(u32_at(&lossless, 28) & BFLUID_V2_FLAG_SPHERES_QUANTIZED == 0);
        let decoded = read_bfluid_parts_bytes(&lossless).expect("decode fallback");
        assert_eq!(
            decoded.ballistic_spheres[0].velocity.map(f32::to_bits),
            overflow_velocity[0].velocity.map(f32::to_bits)
        );
        assert_eq!(
            decoded.ballistic_spheres[0].centre.map(f32::to_bits),
            overflow_velocity[0].centre.map(f32::to_bits)
        );
    }

    #[test]
    fn bfluid_v2_whitewater_derived_life_sentinel_and_slot_delta() {
        let particles = vec![
            GpuWhitewater {
                pos_life: [0.0, 0.0, 0.0, 1.5],
                vel_kind: [0.5, 0.0, 0.0, 0.0],
                meta: [0.25, 2.0, 0.5, 0.0],
            },
            GpuWhitewater {
                pos_life: [1.0, 0.0, 0.0, 0.75],
                vel_kind: [0.0, 0.5, 0.0, 1.0],
                meta: [0.125, 1.5, 0.25, 1.0],
            },
            GpuWhitewater {
                pos_life: [2.0, 0.0, 0.0, 1.5],
                vel_kind: [0.0, 0.0, 0.5, 2.0],
                meta: [0.5, 2.0, 0.5, 2.0],
            },
        ];
        let frame = BfluidFrame {
            frame: 3,
            mesh: FluidMesh::default(),
            whitewater: particles.clone(),
        };
        let bytes =
            write_bfluid_v2_bytes(&frame, &[], &BfluidWriteOptions::lossless()).expect("encode");
        let flags = u32_at(&bytes, 28);
        assert!(flags & BFLUID_V2_FLAG_WW_LIFETIME_F16 != 0);
        assert!(flags & BFLUID_V2_FLAG_WW_DERIVE_LIFE != 0);
        assert!(flags & BFLUID_V2_FLAG_WW_SLOT_U32_DELTA != 0);
        assert!(flags & BFLUID_V2_FLAG_WW_RADIUS_U16 == 0);
        let decoded = read_bfluid_parts_bytes(&bytes).expect("decode");
        for (actual, expected) in decoded.whitewater.iter().zip(&particles) {
            assert_eq!(
                actual.pos_life.map(f32::to_bits),
                expected.pos_life.map(f32::to_bits)
            );
            assert_eq!(
                actual.meta.map(f32::to_bits),
                expected.meta.map(f32::to_bits)
            );
            assert_eq!(
                actual.vel_kind.map(f32::to_bits),
                expected.vel_kind.map(f32::to_bits)
            );
        }

        let sentinel = vec![
            GpuWhitewater {
                pos_life: [0.0, 0.0, 0.0, 100_000.0],
                vel_kind: [0.0, 0.0, 0.0, 0.0],
                meta: [0.0625, 100_000.0, 0.0, 0.0],
            },
            GpuWhitewater {
                pos_life: [1.0, 0.0, 0.0, 2.0],
                vel_kind: [0.0, 0.0, 0.0, 1.0],
                meta: [0.0625, 2.0, 0.0, 1.0],
            },
        ];
        let sentinel_frame = BfluidFrame {
            frame: 4,
            mesh: FluidMesh::default(),
            whitewater: sentinel.clone(),
        };
        let sentinel_options = BfluidWriteOptions {
            compression: CacheCompression::Lossless,
            ww_drop_time: Some(0.0),
            ww_lifetime_cap: Some(100_000.0),
            ww_radius_step: Some(1.0 / 16.0),
            ..BfluidWriteOptions::default()
        };
        let bytes = write_bfluid_v2_bytes(&sentinel_frame, &[], &sentinel_options).expect("encode");
        let flags = u32_at(&bytes, 28);
        assert!(flags & BFLUID_V2_FLAG_WW_LIFETIME_F16 != 0);
        assert!(flags & BFLUID_V2_FLAG_WW_RADIUS_U16 != 0);
        assert!(flags & BFLUID_V2_FLAG_WW_DERIVE_LIFE != 0);
        let decoded = read_bfluid_parts_bytes(&bytes).expect("decode");
        assert_eq!(
            decoded.whitewater[0].meta[1].to_bits(),
            100_000.0f32.to_bits()
        );
        assert_eq!(decoded.whitewater[1].meta[1].to_bits(), 2.0f32.to_bits());
        for (actual, expected) in decoded.whitewater.iter().zip(&sentinel) {
            assert_eq!(actual.meta[0].to_bits(), expected.meta[0].to_bits());
            assert_eq!(
                actual.pos_life.map(f32::to_bits),
                expected.pos_life.map(f32::to_bits)
            );
        }
    }

    #[test]
    fn bfluid_v2_whitewater_quantization_fallbacks() {
        let options = BfluidWriteOptions {
            compression: CacheCompression::VisuallyLossless,
            ww_drop_time: Some(0.0),
            ..BfluidWriteOptions::default()
        };

        let fallback_radius = vec![GpuWhitewater {
            pos_life: [0.0, 0.0, 0.0, 1.0],
            vel_kind: [0.0, 0.0, 0.0, 0.0],
            meta: [-0.5, 1.0, 0.0, 1.5],
        }];
        let frame = BfluidFrame {
            frame: 5,
            mesh: FluidMesh::default(),
            whitewater: fallback_radius.clone(),
        };
        let bytes = write_bfluid_v2_bytes(&frame, &[], &options).expect("encode");
        let flags = u32_at(&bytes, 28);
        assert!(flags & BFLUID_V2_FLAG_WW_RADIUS_U16 == 0);
        assert!(flags & BFLUID_V2_FLAG_WW_SLOT_U32_DELTA == 0);
        let decoded = read_bfluid_parts_bytes(&bytes).expect("decode");
        assert_eq!(decoded.whitewater[0].meta[0].to_bits(), (-0.5f32).to_bits());
        assert_eq!(decoded.whitewater[0].meta[3].to_bits(), 1.5f32.to_bits());
        let mut applied = fallback_radius.clone();
        apply_whitewater_scalar_quantization(&mut applied, &options);
        assert_eq!(applied[0].meta[0].to_bits(), (-0.5f32).to_bits());
        assert_eq!(applied[0].meta[3].to_bits(), 1.5f32.to_bits());

        let huge_lifetimes = vec![
            GpuWhitewater {
                pos_life: [0.0, 0.0, 0.0, 80_000.0],
                vel_kind: [0.0, 0.0, 0.0, 0.0],
                meta: [0.125, 80_000.0, 0.0, 0.0],
            },
            GpuWhitewater {
                pos_life: [1.0, 0.0, 0.0, 70_000.0],
                vel_kind: [0.0, 0.0, 0.0, 1.0],
                meta: [0.125, 70_000.0, 0.0, 1.0],
            },
        ];
        let huge_frame = BfluidFrame {
            frame: 6,
            mesh: FluidMesh::default(),
            whitewater: huge_lifetimes.clone(),
        };
        let huge_bytes = write_bfluid_v2_bytes(&huge_frame, &[], &options).expect("encode");
        assert!(u32_at(&huge_bytes, 28) & BFLUID_V2_FLAG_WW_LIFETIME_F16 == 0);
        let huge_decoded = read_bfluid_parts_bytes(&huge_bytes).expect("decode");
        for (actual, expected) in huge_decoded.whitewater.iter().zip(&huge_lifetimes) {
            assert_eq!(actual.meta[1].to_bits(), expected.meta[1].to_bits());
            assert_eq!(
                actual.pos_life.map(f32::to_bits),
                expected.pos_life.map(f32::to_bits)
            );
        }

        let mismatch = vec![
            GpuWhitewater {
                pos_life: [0.0, 0.0, 0.0, 1.000_25],
                vel_kind: [0.0, 0.0, 0.0, 0.0],
                meta: [0.125, 1.000_3, 0.0, 0.0],
            },
            GpuWhitewater {
                pos_life: [1.0, 0.0, 0.0, 2.0],
                vel_kind: [0.0, 0.0, 0.0, 1.0],
                meta: [0.125, 2.0, -1.0, 1.0],
            },
        ];
        let mismatch_frame = BfluidFrame {
            frame: 7,
            mesh: FluidMesh::default(),
            whitewater: mismatch.clone(),
        };
        let mismatch_options = BfluidWriteOptions {
            compression: CacheCompression::VisuallyLossless,
            ..BfluidWriteOptions::default()
        };
        let mismatch_bytes =
            write_bfluid_v2_bytes(&mismatch_frame, &[], &mismatch_options).expect("encode");
        assert!(u32_at(&mismatch_bytes, 28) & BFLUID_V2_FLAG_WW_LIFETIME_F16 == 0);
        let mismatch_decoded = read_bfluid_parts_bytes(&mismatch_bytes).expect("decode");
        for (actual, expected) in mismatch_decoded.whitewater.iter().zip(&mismatch) {
            assert_eq!(actual.meta[1].to_bits(), expected.meta[1].to_bits());
            assert_eq!(
                actual.pos_life.map(f32::to_bits),
                expected.pos_life.map(f32::to_bits)
            );
        }

        let velocity_fallback = vec![GpuWhitewater {
            pos_life: [0.0, 0.0, 0.0, 1.0],
            vel_kind: [70_000.0, 0.0, 0.0, 0.0],
            meta: [0.125, 1.0, 0.0, 0.0],
        }];
        let velocity_frame = BfluidFrame {
            frame: 8,
            mesh: FluidMesh::default(),
            whitewater: velocity_fallback.clone(),
        };
        let velocity_bytes = write_bfluid_v2_bytes(&velocity_frame, &[], &options).expect("encode");
        assert!(u32_at(&velocity_bytes, 28) & BFLUID_V2_FLAG_WW_VEL_F16 == 0);
        let velocity_decoded = read_bfluid_parts_bytes(&velocity_bytes).expect("decode");
        assert_eq!(
            velocity_decoded.whitewater[0].vel_kind.map(f32::to_bits),
            velocity_fallback[0].vel_kind.map(f32::to_bits)
        );
    }

    #[test]
    fn bfluid_v2_rejects_writes_bad_options_and_bad_whitewater_kind() {
        let frame = sample_frame();
        let mut options = BfluidWriteOptions::lossless();
        options.pos_step = Some(0.0);
        assert!(is_invalid_geometry(write_bfluid_v2_bytes(
            &frame,
            &[],
            &options
        )));
        options.pos_step = Some(f32::NAN);
        assert!(is_invalid_geometry(write_bfluid_v2_bytes(
            &frame,
            &[],
            &options
        )));
        options.pos_step = Some(-1.0);
        assert!(is_invalid_geometry(write_bfluid_v2_bytes(
            &frame,
            &[],
            &options
        )));

        let mut bad_transform = DomainTransform::identity();
        bad_transform.rotation = [0.0, 0.0, 0.0, 2.0];
        let options = BfluidWriteOptions {
            transform: bad_transform,
            ..BfluidWriteOptions::default()
        };
        assert!(is_invalid_geometry(write_bfluid_v2_bytes(
            &frame,
            &[],
            &options
        )));

        let mut bad_kind = sample_frame();
        bad_kind.whitewater[0].vel_kind[3] = 3.0;
        assert!(is_invalid_geometry(write_bfluid_v2_bytes(
            &bad_kind,
            &[],
            &BfluidWriteOptions::lossless()
        )));
        let mut bad_sphere = vec![BallisticSphere {
            centre: [0.0, 0.0, 0.0],
            radius: -0.25,
            velocity: [0.0, 0.0, 0.0],
        }];
        assert!(is_invalid_geometry(write_bfluid_v2_bytes(
            &frame,
            &bad_sphere,
            &BfluidWriteOptions::lossless()
        )));
        bad_sphere[0].radius = 0.25;
        bad_sphere[0].centre[0] = f32::INFINITY;
        assert!(is_invalid_geometry(write_bfluid_v2_bytes(
            &frame,
            &bad_sphere,
            &BfluidWriteOptions::lossless()
        )));
    }

    #[test]
    fn bfluid_v2_rejects_tampered_chunk_and_decoded_index_kind() {
        let bytes = write_bfluid_bytes(&sample_frame()).expect("encode");
        let mut unknown_chunk = bytes.clone();
        unknown_chunk[96] = 99;
        resign_v2(&mut unknown_chunk);
        assert!(is_invalid_geometry(read_bfluid_parts_bytes(&unknown_chunk)));

        // A valid-checksum mesh whose decoded meshopt indices point past n.
        let mut bad_index = craft_v2_header(2, 3, 0, 0, BFLUID_V2_FLAG_RECOMPUTE_NORMALS);
        for axis in 0..3 {
            let values = [axis as f32, (axis as f32) + 1.0];
            push_raw_chunk(&mut bad_index, &codec::encode_f32_xor_shuf(&values));
        }
        for _ in 0..3 {
            let values = [0.0_f32, 0.0];
            push_raw_chunk(&mut bad_index, &codec::encode_f32_xor_shuf(&values));
        }
        let bound = meshoptimizer::encode_index_buffer_bound(3, 2).expect("bound");
        let mut meshopt = vec![0u8; bound];
        let encoded_len = meshoptimizer::encode_index_buffer(&mut meshopt, bound, &[0u32, 1, 5], 3)
            .expect("encode");
        assert!(encoded_len >= 1 + 1 + 16);
        meshopt.truncate(encoded_len);
        bad_index.extend_from_slice(&(meshopt.len() as u64).to_le_bytes());
        push_raw_chunk(&mut bad_index, &meshopt);
        resign_v2(&mut bad_index);
        assert!(is_invalid_geometry(read_bfluid_parts_bytes(&bad_index)));

        // Rotation code 3 is never valid even with clean padding bits.
        let mut bad_rotation = craft_v2_header(
            4,
            3,
            0,
            0,
            BFLUID_V2_FLAG_RECOMPUTE_NORMALS | BFLUID_V2_FLAG_INDEX_ROTATIONS,
        );
        for _ in 0..3 {
            let values = [0.0_f32, 1.0, 2.0, 3.0];
            push_raw_chunk(&mut bad_rotation, &codec::encode_f32_xor_shuf(&values));
        }
        for _ in 0..3 {
            let values = [0.0_f32; 4];
            push_raw_chunk(&mut bad_rotation, &codec::encode_f32_xor_shuf(&values));
        }
        let bound = meshoptimizer::encode_index_buffer_bound(3, 4).expect("bound");
        let mut meshopt = vec![0u8; bound];
        let encoded_len = meshoptimizer::encode_index_buffer(&mut meshopt, bound, &[0u32, 1, 2], 3)
            .expect("encode");
        meshopt.truncate(encoded_len);
        bad_rotation.extend_from_slice(&(meshopt.len() as u64).to_le_bytes());
        push_raw_chunk(&mut bad_rotation, &meshopt);
        push_raw_chunk(&mut bad_rotation, &[0x03]);
        resign_v2(&mut bad_rotation);
        assert!(is_invalid_geometry(read_bfluid_parts_bytes(&bad_rotation)));

        // Whitewater kind byte 3 is rejected on decode.
        let mut bad_kind = craft_v2_header(0, 0, 1, 0, 0);
        for _ in 0..3 {
            push_raw_chunk(&mut bad_kind, &codec::encode_f32_xor_shuf(&[0.0]));
        }
        for _ in 0..3 {
            push_raw_chunk(&mut bad_kind, &codec::encode_f32_xor_shuf(&[0.0]));
        }
        push_raw_chunk(&mut bad_kind, &[3u8]);
        for _ in 0..5 {
            push_raw_chunk(&mut bad_kind, &codec::encode_f32_xor_shuf(&[0.0]));
        }
        resign_v2(&mut bad_kind);
        assert!(is_invalid_geometry(read_bfluid_parts_bytes(&bad_kind)));
    }

    #[test]
    fn bfluid_v2_file_writer_roundtrip_matches_bytes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("frame_v2.bfluid");
        let frame = sample_frame();
        let spheres = vec![BallisticSphere {
            centre: [0.5, 0.25, 0.75],
            radius: 0.125,
            velocity: [0.5, 0.0, -0.5],
        }];
        let options = BfluidWriteOptions::default();
        let expected =
            write_bfluid_v2_bytes(&frame, &spheres, &options).expect("encode v2 options");
        let written = write_bfluid_v2_file(&path, &frame, &spheres, &options).expect("write v2");
        assert_eq!(written, expected.len());
        assert_eq!(std::fs::read(&path).expect("read bytes"), expected);
        let decoded = read_bfluid_file(&path).expect("read v2 file");
        assert_eq!(decoded.frame, frame.frame);
        assert_eq!(decoded.whitewater.len(), frame.whitewater.len());
        assert_eq!(decoded.mesh.positions.len(), 4 + 42);
    }

    #[test]
    fn bfluid_file_roundtrip_matches_bytes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("frame_0042.bfluid");
        let frame = sample_frame();
        let expected = write_bfluid_bytes(&frame).expect("encode");

        let written = write_bfluid_file(&path, &frame).expect("write");
        assert_eq!(written, expected.len());
        assert_eq!(std::fs::read(&path).expect("read bytes"), expected);

        let decoded = read_bfluid_file(&path).expect("read frame");
        assert_eq!(decoded.frame, frame.frame);
        assert_eq!(decoded.mesh.indices, frame.mesh.indices);
        assert_eq!(decoded.mesh.positions, frame.mesh.positions);
        assert_eq!(decoded.whitewater.len(), frame.whitewater.len());
    }

    #[test]
    fn bfluid_write_failure_does_not_create_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("broken.bfluid");
        let mut frame = sample_frame();
        frame.mesh.indices[0] = 99;
        assert!(is_invalid_geometry(write_bfluid_file(&path, &frame)));
        assert!(!path.exists());
    }

    #[test]
    fn bfluid_read_missing_file_reports_io_error() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("absent.bfluid");
        assert!(matches!(read_bfluid_file(&path), Err(FluidError::Io(_))));
    }

    #[test]
    fn bfluid_rejects_truncated_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("truncated.bfluid");
        write_bfluid_file(&path, &sample_frame()).expect("write");
        let mut bytes = std::fs::read(&path).expect("read bytes");
        bytes.truncate(bytes.len() - 8);
        std::fs::write(&path, &bytes).expect("rewrite");
        assert!(is_invalid_geometry(read_bfluid_file(&path)));
    }

    #[test]
    fn ply_writes_documented_header_and_payload() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("mesh.ply");
        let written = write_ply_file(&path, &quad()).expect("write ply");
        let bytes = std::fs::read(&path).expect("read ply");
        assert_eq!(written, bytes.len());

        let header_end = bytes
            .windows(11)
            .position(|window| window == b"end_header\n")
            .expect("header terminator")
            + 11;
        let header = std::str::from_utf8(&bytes[..header_end]).expect("utf8 header");
        assert!(header.starts_with("ply\nformat binary_little_endian 1.0\n"));
        assert!(header.contains("element vertex 4\n"));
        assert!(header.contains("element face 2\n"));
        assert!(header.contains("property list uchar int vertex_indices\n"));
        for name in PLY_PROPERTIES {
            assert!(
                header.contains(&format!("property float {name}\n")),
                "missing {name} property"
            );
        }

        let body = &bytes[header_end..];
        assert_eq!(body.len(), 4 * 36 + 2 * 13);
        let floats: Vec<f32> = body[..36]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect();
        assert_eq!(floats, vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.1, 0.0, 0.0]);

        let second_face = 4 * 36 + 13;
        assert_eq!(body[4 * 36], 3);
        assert_eq!(i32_at(body, 4 * 36 + 1), 0);
        assert_eq!(i32_at(body, 4 * 36 + 5), 1);
        assert_eq!(i32_at(body, 4 * 36 + 9), 2);
        assert_eq!(body[second_face], 3);
        assert_eq!(i32_at(body, second_face + 1), 0);
        assert_eq!(i32_at(body, second_face + 5), 2);
        assert_eq!(i32_at(body, second_face + 9), 3);
    }

    #[test]
    fn ply_empty_mesh_writes_header_only() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("empty.ply");
        let written = write_ply_file(&path, &FluidMesh::default()).expect("write ply");
        let bytes = std::fs::read(&path).expect("read ply");
        assert_eq!(written, bytes.len());
        let header = std::str::from_utf8(&bytes).expect("utf8 header");
        assert!(header.starts_with("ply\n"));
        assert!(header.contains("element vertex 0\n"));
        assert!(header.contains("element face 0\n"));
        assert!(header.ends_with("end_header\n"));
    }

    #[test]
    fn ply_rejects_invalid_mesh() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("bad.ply");

        let mut mesh = quad();
        mesh.indices = vec![0, 1, 2, 9];
        assert!(is_invalid_geometry(write_ply_file(&path, &mesh)));

        let mut mesh = quad();
        mesh.normals[2][0] = f32::NAN;
        assert!(is_invalid_geometry(write_ply_file(&path, &mesh)));
        assert!(!path.exists());
    }

    #[test]
    fn obj_writes_v_vn_and_f_records() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("mesh.obj");
        let written = write_obj_file(&path, &quad()).expect("write obj");
        let bytes = std::fs::read(&path).expect("read obj");
        assert_eq!(written, bytes.len());
        let text = String::from_utf8(bytes).expect("utf8 obj");

        let v_lines: Vec<&str> = text.lines().filter(|line| line.starts_with("v ")).collect();
        let vn_lines: Vec<&str> = text
            .lines()
            .filter(|line| line.starts_with("vn "))
            .collect();
        let f_lines: Vec<&str> = text.lines().filter(|line| line.starts_with("f ")).collect();
        assert_eq!(v_lines.len(), 4);
        assert_eq!(vn_lines.len(), 4);
        assert_eq!(f_lines.len(), 2);
        assert_eq!(v_lines[0], "v 0.000000 0.000000 0.000000");
        assert_eq!(v_lines[3], "v 0.000000 1.000000 0.000000");
        assert_eq!(vn_lines[0], "vn 0.000000 0.000000 1.000000");
        assert_eq!(f_lines[0], "f 1//1 2//2 3//3");
        assert_eq!(f_lines[1], "f 1//1 3//3 4//4");
    }

    #[test]
    fn obj_empty_mesh_has_no_geometry_records() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("empty.obj");
        let written = write_obj_file(&path, &FluidMesh::default()).expect("write obj");
        let bytes = std::fs::read(&path).expect("read obj");
        assert_eq!(written, bytes.len());
        let text = String::from_utf8(bytes).expect("utf8 obj");
        assert!(!text.lines().any(|line| line.starts_with("v ")));
        assert!(!text.lines().any(|line| line.starts_with("vn ")));
        assert!(!text.lines().any(|line| line.starts_with("f ")));
        assert!(text.starts_with("# ba-fluid-gpu surface mesh\n"));
    }

    #[test]
    fn blender_payload_is_flat_and_triangulated() {
        let payload = to_blender_mesh_payload(&quad(), true).expect("payload");
        assert_eq!(payload.verts_xyz.len(), 12);
        assert_eq!(payload.verts_xyz[..3], [0.0, 0.0, 0.0]);
        assert_eq!(payload.verts_xyz[9..12], [0.0, 1.0, 0.0]);
        assert_eq!(payload.face_verts, vec![0, 1, 2, 0, 2, 3]);
        assert_eq!(payload.face_sizes, vec![3, 3]);
        assert!(payload.smooth);
        assert_eq!(payload.vertex_count(), 4);
        assert_eq!(payload.polygon_count(), 2);
        assert!(!payload.is_empty());

        let flat = to_blender_mesh_payload(&quad(), false).expect("payload");
        assert!(!flat.smooth);
    }

    #[test]
    fn blender_payload_default_is_empty() {
        let payload = BlenderMeshPayload::default();
        assert!(payload.verts_xyz.is_empty());
        assert!(payload.face_verts.is_empty());
        assert!(payload.face_sizes.is_empty());
        assert!(!payload.smooth);
        assert!(payload.is_empty());
        assert_eq!(payload.vertex_count(), 0);
        assert_eq!(payload.polygon_count(), 0);
    }

    #[test]
    fn blender_payload_rejects_invalid_mesh() {
        let mut mesh = quad();
        mesh.indices = vec![0, 1, 2, 7];
        assert!(is_invalid_geometry(to_blender_mesh_payload(&mesh, true)));

        let mut mesh = quad();
        mesh.positions[0][0] = f32::INFINITY;
        assert!(is_invalid_geometry(to_blender_mesh_payload(&mesh, true)));

        let mut mesh = quad();
        mesh.indices.pop();
        assert!(is_invalid_geometry(to_blender_mesh_payload(&mesh, true)));
    }

    #[test]
    fn mesh_validation_accepts_a_well_formed_quad() {
        let mesh = quad();
        validate_mesh(&mesh).expect("quad is valid");
        assert_eq!(mesh.vertex_count(), 4);
        assert_eq!(mesh.triangle_count(), 2);
        assert!(!mesh.is_empty());
    }

    #[test]
    fn mesh_validation_rejects_non_finite_and_oob_data() {
        let mut mesh = quad();
        mesh.indices = vec![0, 1, 2, 3];
        assert!(is_invalid_geometry(validate_mesh(&mesh)));

        let mut mesh = quad();
        mesh.indices = vec![0, 1, 5];
        assert!(is_invalid_geometry(validate_mesh(&mesh)));

        let mut mesh = quad();
        mesh.velocities[3][1] = f32::NAN;
        assert!(is_invalid_geometry(validate_mesh(&mesh)));

        let mut mesh = quad();
        mesh.normals.truncate(2);
        assert!(is_invalid_geometry(validate_mesh(&mesh)));
    }

    #[test]
    fn bfluid_offsets_match_documented_layout() {
        let layout = offsets(4, 6);
        assert_eq!(layout.normals, BFLUID_HEADER_LEN + 48);
        assert_eq!(layout.velocities, BFLUID_HEADER_LEN + 96);
        assert_eq!(layout.indices, BFLUID_HEADER_LEN + 144);
        assert_eq!(layout.whitewater, layout.indices + 24);
        assert_eq!(
            bfluid_payload_len(4, 6, 2).expect("payload"),
            4 * 36 + 6 * 4 + 2 * 48
        );
        assert_eq!(bfluid_total_len(0).expect("total"), BFLUID_HEADER_LEN);
    }
}
