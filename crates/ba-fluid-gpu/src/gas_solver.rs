//! EmberGen-class sparse 3D GPU smoke, fire and explosion solver.
//!
//! [`GpuGasSolver`] owns the whole gas pipeline: collocated velocity, scalars
//! `(density, temperature_k, fuel, flame)`, combustion, vorticity confinement,
//! buoyancy, wind, radiative cooling, a Red-Black SOR pressure projection and
//! MacCormack/BFECC advection on the shared sparse `8^3` brick grid.
//!
//! Every pass binds the standalone WGSL shaders exactly as they are written (no
//! string splicing, no uniform re-interpretation):
//!
//! * `shaders/gas_advect.wgsl` — entry points `gas_emit_and_forces`,
//!   `gas_vorticity`, `gas_advect_forward`, `gas_advect_maccormack`
//!   - `@binding(0)` uniform `GpuGasParams`
//!   - `@binding(1)` storage read `array<vec4<f32>>` velocity in
//!   - `@binding(2)` storage read-write `array<vec4<f32>>` velocity out
//!   - `@binding(3)` storage read `array<vec4<f32>>` scalars in
//!   - `@binding(4)` storage read-write `array<vec4<f32>>` scalars out
//!   - `@binding(5)` storage read `array<GpuGasEmitter>`
//!   - `@binding(6)` storage read `array<vec4<f32>>` obstacle SDF
//!   - `@binding(7)` storage read-write `array<f32>` volumetric expansion
//! * `shaders/pressure_solve.wgsl` — entry points `compute_divergence`,
//!   `pressure_sor_red`, `pressure_sor_black`, `subtract_pressure_gradient`
//!   - `@binding(0)` uniform `GpuPressureParams`
//!   - `@binding(1)` storage read-write `array<vec4<f32>>` velocity
//!   - `@binding(2)` storage read-write `array<f32>` pressure
//!   - `@binding(3)` storage read-write `array<f32>` divergence
//!   - `@binding(4)` storage read `array<vec4<f32>>` obstacle SDF
//!   - `@binding(5)` storage read `array<vec4<f32>>` obstacle velocity
//!   - `@binding(6)` storage read `array<f32>` expansion
//! * `shaders/collider_sdf.wgsl` — entry point `voxelize_colliders`
//!   - `@binding(0)` uniform `GpuColliderParams`
//!   - `@binding(1)` storage read `array<GpuColliderPrim>`
//!   - `@binding(2)` storage read-write `array<vec4<f32>>` obstacle SDF
//!   - `@binding(3)` storage read-write `array<vec4<f32>>` obstacle velocity
//! * `shaders/sparse_bricks.wgsl` — entry points `clear_bricks`,
//!   `mark_gas_bricks`, `compact_bricks`, `write_dispatch_args`
//!   - `@binding(0)` uniform `GpuSparseParams`
//!   - `@binding(1)` storage read `array<vec4<f32>>` scalars
//!   - `@binding(2)` storage read-write `array<atomic<u32>>` brick flags
//!   - `@binding(3)` storage read-write `array<u32>` page table
//!   - `@binding(4)` storage read-write `array<u32>` active bricks
//!   - `@binding(5)` storage read-write `array<atomic<u32>>` counters
//!   - `@binding(6)` storage read-write `array<u32>` dispatch arguments
//!
//! A whole frame is encoded into a single [`wgpu::CommandEncoder`] and
//! submitted once, however many substeps the CFL clamp asks for, and each
//! substep keeps exactly one [`wgpu::ComputePass`] open for every one of its
//! dispatches:
//!
//! ```text
//! (collider SDF: once when static colliders change, every substep when animated)
//! gas_emit_and_forces -> gas_vorticity -> compute_divergence
//!   -> pressure_sor_red / pressure_sor_black  x pressure_iters
//!   -> subtract_pressure_gradient -> gas_advect_maccormack | gas_advect_forward
//!   -> clear_bricks -> mark_gas_bricks -> compact_bricks -> write_dispatch_args
//!   -> reduce_max_temperature (last substep only)
//! ```
//!
//! Two standalone helpers (`gas_brick_gather`, `gas_frame_statistics`)
//! only move and reduce data the public shaders already produced — a brick
//! gather for [`GpuGasSolver::extract_volume_frame`] and a max-temperature
//! reduction for [`GpuGasSolver::step_frame`].
//!
//! Every pass uses the shaders' flat dispatch convention
//! (`idx = global_invocation_id.x + global_invocation_id.y * WG_SIZE`), which caps
//! a single pass at `WG_SIZE * (2 * max_compute_workgroups_per_dimension - 1)`
//! items. `gas_advect.wgsl` and `pressure_solve.wgsl` tile 128 invocations per
//! workgroup, the remaining kernels 64, and [`GpuGasSolver::new`] checks both
//! sizes, so no pass can be silently truncated.

use std::mem::size_of;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::time::Instant;

use bytemuck::{Pod, Zeroable, bytes_of, cast_slice};
use wgpu::util::DeviceExt as _;

use crate::collider::{Collider, ColliderShape, voxelize_triangle_meshes_cpu};
use crate::config::{BRICK_DIM, BRICK_VOXELS, BoundaryMask, DomainConfig, GasConfig, SolverMode};
use crate::emitter::GasEmitter;
use crate::error::{FluidError, FluidResult};
use crate::gpu_context::GpuContext;
use crate::types::{
    GpuColliderParams, GpuColliderPrim, GpuCounters, GpuGasEmitter, GpuGasParams,
    GpuPressureParams, GpuSparseParams,
};

/// Compute workgroup size of `gas_advect.wgsl` and `pressure_solve.wgsl`.
///
/// 128 invocations per workgroup is the shared sweet spot of every backend the
/// crate targets: it is a whole 128-lane wave on Apple and AMD, two full 64-lane
/// waves on NVIDIA, stays under the 256-invocation default of WebGPU's
/// `maxComputeInvocationsPerWorkgroup`, and halves the workgroup count — hence
/// the dispatch and scheduling overhead — of the flat passes relative to 64.
const GAS_WORKGROUP_SIZE: u32 = 128;
/// Compute workgroup size of `collider_sdf.wgsl`, `sparse_bricks.wgsl` and the
/// two private kernels of this module (`GATHER_WGSL`, `STATS_WGSL`).
///
/// Those passes were not retiled, so their dispatch sizes stay on 64.
const GRID_WORKGROUP_SIZE: u32 = 64;
/// Voxels per sparse brick edge (matches `BRICK_AXIS` in `sparse_bricks.wgsl`).
const BRICK_AXIS: u32 = BRICK_DIM;

/// Air density used to turn the shader's kinematic pressure into pascals.
///
/// Any positive constant cancels between `rhs = div * rho / dt` and
/// `vel -= grad(p) * dt / rho`; `1.2 kg/m^3` keeps the intermediate pressure a
/// physical number instead of an arbitrary one.
const GAS_REST_DENSITY_KG_M3: f32 = 1.2;
/// Density / fuel / flame cutoff above which `mark_gas_bricks` keeps a brick.
///
/// This is the GPU sparse-brick residency test (fed to `sparse_bricks.wgsl` as
/// `pool.w`), not the export test: it has to be at least as permissive as any
/// threshold a caller passes to [`GpuGasSolver::extract_volume_frame`], because
/// a brick the GPU dropped can never be extracted again. At `0.01` a caller
/// extracting with `1e-3` silently lost every fading smoke brick; `1e-4`
/// matches the Vec3/scalar "above background" cutoff of the VDB writer.
const GAS_ACTIVE_THRESHOLD: f32 = 1.0e-4;
/// Temperature above which `mark_gas_bricks` keeps a brick even without soot.
const GAS_HOT_TEMP_K: f32 = 315.0;
/// Hard temperature ceiling shared with `gas_advect.wgsl` (`MAX_TEMP_K`).
const MAX_TEMP_K: f32 = 8_000.0;
/// Upper bound on emitters packed into one step (guards the emitter buffer).
const MAX_GAS_EMITTERS: usize = 2_048;
/// Upper bound on collider primitives packed into one static upload.
const MAX_GAS_COLLIDERS: usize = 4_096;
/// Upper bound on per-substep collider primitives packed for one animated frame.
const MAX_GAS_ANIMATED_COLLIDERS: usize = 16_384;

/// Storage buffers a single compute stage must be able to bind.
///
/// The widest layout of the gas pipeline is `gas_advect.wgsl` (bindings 1..=7,
/// seven storage buffers); the WebGPU baseline guarantees eight. Checking the
/// baseline up front turns a downlevel adapter into a clean
/// [`FluidError::GpuUnavailable`] instead of a panic during pipeline validation.
const MIN_STORAGE_BUFFERS: u32 = 8;

/// `counters[5]` bit `sparse_bricks.wgsl` sets when the active-brick pool fills.
///
/// Matches `OVERFLOW_ACTIVE_BRICKS` in `shaders/sparse_bricks.wgsl`: bricks
/// past the pool capacity are dropped, so an extraction taken while it is set
/// would silently export a truncated volume.
const COUNTER_OVERFLOW_ACTIVE_BRICKS: u32 = 4;
/// Slot of [`GpuCounters`] the gas pipeline uses for the max-temperature bits.
///
/// `max_speed_fixed` is a liquid-only counter; gas uses it to carry
/// `bitcast<u32>(max_temperature_k)` out of `STATS_WGSL`, which is how
/// [`GpuGasSolver::step_frame`] reports [`GasStepStats::max_temp_k`] without a
/// full-grid read-back.
const COUNTER_MAX_TEMP: usize = 6;

/// FNV-1a 64-bit offset basis, used for the collider fingerprint.
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a 64-bit prime.
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

const _: () = assert!(BRICK_VOXELS == BRICK_AXIS * BRICK_AXIS * BRICK_AXIS);
const _: () = assert!(COUNTER_MAX_TEMP < size_of::<GpuCounters>() / size_of::<u32>());

/// Private brick-gather kernel: packs every active `8^3` brick into a dense,
/// brick-major pair of buffers for [`GpuGasSolver::extract_volume_frame`].
const GATHER_WGSL: &str = crate::shaders::GAS_BRICK_GATHER;

/// Private reduction kernel: `max(temperature_k)` over the grid into
/// [`GpuCounters`] slot [`COUNTER_MAX_TEMP`], carried as raw float bits.
const STATS_WGSL: &str = crate::shaders::GAS_FRAME_STATISTICS;

/// One active `8^3` gas brick, unpacked for host-side consumers (VDB export,
/// volume rendering, CPU tests).
///
/// Every `Vec` has exactly [`BRICK_VOXELS`] entries in the renderer-independent
/// order `x + y * 8 + z * 64` (`x` fastest), which is exactly how the sparse
/// shaders decode a compacted brick key.
#[derive(Debug, Clone)]
pub struct GasBrickData {
    /// Brick coordinate in brick space (`cell = brick * 8 + local`).
    pub brick_coord: [u32; 3],
    /// Soot / smoke density per voxel (dimensionless, `>= 0`).
    pub density: Vec<f32>,
    /// Temperature in Kelvin per voxel.
    pub temperature: Vec<f32>,
    /// Flame / reaction progress per voxel in `[0, 4]` (0 = no fire).
    pub flame: Vec<f32>,
    /// Velocity in m/s per voxel.
    pub velocity: Vec<[f32; 3]>,
}

impl GasBrickData {
    /// Allocates one gas brick with zeroed density/flame/velocity and the
    /// temperature of an untouched cell (`ambient_temp_k`).
    #[must_use]
    pub fn new(brick_coord: [u32; 3], ambient_temp_k: f32) -> Self {
        let voxels = BRICK_VOXELS as usize;
        Self {
            brick_coord,
            density: vec![0.0; voxels],
            temperature: vec![ambient_temp_k; voxels],
            flame: vec![0.0; voxels],
            velocity: vec![[0.0; 3]; voxels],
        }
    }

    /// Linear voxel index of the local coordinate `(x, y, z)` inside a brick.
    #[must_use]
    pub const fn voxel_index(x: u32, y: u32, z: u32) -> usize {
        (x + y * BRICK_AXIS + z * BRICK_AXIS * BRICK_AXIS) as usize
    }

    /// Highest density in this brick (0 for an empty brick).
    #[must_use]
    pub fn max_density(&self) -> f32 {
        self.density.iter().copied().fold(0.0, f32::max)
    }

    /// Highest temperature in this brick, clamped to the shader ceiling.
    #[must_use]
    pub fn max_temperature(&self) -> f32 {
        self.temperature
            .iter()
            .copied()
            .fold(0.0, f32::max)
            .min(MAX_TEMP_K)
    }
}

/// One extracted gas volume frame.
///
/// `active_bricks` holds only the bricks that still carry smoke, fire or heat
/// (the same test `mark_gas_bricks` uses), so an idle or fully dissipated frame
/// comes back empty instead of as a dense zero grid.
#[derive(Debug, Clone)]
pub struct GasVolumeFrame {
    /// Frame index this snapshot was extracted from.
    pub frame: u32,
    /// Voxel resolution `[nx, ny, nz]`.
    pub resolution: [u32; 3],
    /// World-space AABB minimum corner in meters.
    pub domain_min: [f32; 3],
    /// Uniform voxel size in meters.
    pub voxel_size: f32,
    /// Active bricks, in page-table (compaction) order.
    pub active_bricks: Vec<GasBrickData>,
    /// Integral of density over the active volume, in density-cubic-meters.
    pub total_density: f64,
    /// Highest voxel temperature in Kelvin.
    pub max_temp_k: f32,
    /// Wall-clock time of the step that produced this state, in milliseconds.
    pub step_ms: f64,
}

impl GasVolumeFrame {
    /// Number of extracted bricks.
    #[must_use]
    pub fn brick_count(&self) -> usize {
        self.active_bricks.len()
    }

    /// True when nothing is left to render or export.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.active_bricks.is_empty()
    }

    /// Looks a brick up by its brick-space coordinate.
    #[must_use]
    pub fn brick(&self, coord: [u32; 3]) -> Option<&GasBrickData> {
        self.active_bricks
            .iter()
            .find(|brick| brick.brick_coord == coord)
    }

    /// World-space center of a voxel inside an extracted brick.
    #[must_use]
    pub fn voxel_center(&self, brick_coord: [u32; 3], local: [u32; 3]) -> [f32; 3] {
        let cell = [
            brick_coord[0] * BRICK_AXIS + local[0],
            brick_coord[1] * BRICK_AXIS + local[1],
            brick_coord[2] * BRICK_AXIS + local[2],
        ];
        [
            self.domain_min[0] + (cell[0] as f32 + 0.5) * self.voxel_size,
            self.domain_min[1] + (cell[1] as f32 + 0.5) * self.voxel_size,
            self.domain_min[2] + (cell[2] as f32 + 0.5) * self.voxel_size,
        ]
    }
}

/// Per-frame timing and occupancy reported by [`GpuGasSolver::step_frame`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GasStepStats {
    /// Substeps executed for the frame (CFL-clamped to the configured range).
    pub substeps: u32,
    /// Sparse bricks that were active after the last substep.
    pub active_bricks: u32,
    /// Highest voxel temperature in Kelvin after the last substep.
    pub max_temp_k: f32,
    /// Wall-clock time of the whole call (encode, submit and read-back), in ms.
    pub step_ms: f64,
}

/// Uniform block of the private gather kernel (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
struct GpuExtractParams {
    /// `nx, ny, nz, active_brick_count`.
    grid_dims: [u32; 4],
}

/// Uniform block of the private statistics kernel (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
struct GpuStatsParams {
    /// `nx, ny, nz, cell_count`.
    grid_dims: [u32; 4],
}

const _: () = assert!(size_of::<GpuExtractParams>() == 16);
const _: () = assert!(size_of::<GpuStatsParams>() == 16);
/// Bind-group layouts of every pass (one per distinct binding signature).
struct GasLayouts {
    /// Eight bindings of `gas_advect.wgsl`.
    gas: wgpu::BindGroupLayout,
    /// Seven bindings of `pressure_solve.wgsl`.
    pressure: wgpu::BindGroupLayout,
    /// Four bindings of `collider_sdf.wgsl`.
    collider: wgpu::BindGroupLayout,
    /// Seven bindings of `sparse_bricks.wgsl`.
    sparse: wgpu::BindGroupLayout,
    /// Six bindings of the private brick gather.
    extract: wgpu::BindGroupLayout,
    /// Three bindings of the private statistics reduction.
    stats: wgpu::BindGroupLayout,
}

/// Every compute pipeline of the gas solver.
struct GasPipelines {
    emit: wgpu::ComputePipeline,
    vorticity: wgpu::ComputePipeline,
    advect_forward: wgpu::ComputePipeline,
    advect_maccormack: wgpu::ComputePipeline,
    divergence: wgpu::ComputePipeline,
    sor_red: wgpu::ComputePipeline,
    sor_black: wgpu::ComputePipeline,
    subtract_gradient: wgpu::ComputePipeline,
    collider_voxelize: wgpu::ComputePipeline,
    sparse_clear: wgpu::ComputePipeline,
    sparse_mark: wgpu::ComputePipeline,
    sparse_compact: wgpu::ComputePipeline,
    sparse_write_args: wgpu::ComputePipeline,
    reduce_stats: wgpu::ComputePipeline,
    gather_bricks: wgpu::ComputePipeline,
}

/// Uniform blocks of every pass.
///
/// `gas`, the three pressure slabs and `collider` hold one slot per substep
/// (stride `uniform_stride`, aligned to the device requirement), so a frame's
/// uniform writes never overwrite a block an already-encoded dispatch still
/// reads. The remaining blocks are identical for every substep and own a single
/// slot.
struct GasUniforms {
    gas: wgpu::Buffer,
    pressure_divergence: wgpu::Buffer,
    pressure_red: wgpu::Buffer,
    pressure_black: wgpu::Buffer,
    sparse: wgpu::Buffer,
    collider: wgpu::Buffer,
    stats: wgpu::Buffer,
}

/// Dense per-cell fields of the gas grid.
struct GasGrid {
    /// Ping-pong velocity (`vec4<f32>` per cell; `.w` is unused by gas).
    vel: [wgpu::Buffer; 2],
    /// Ping-pong scalars (`density, temperature_k, fuel, flame`).
    scalars: [wgpu::Buffer; 2],
    /// Pressure in pascals (`f32` per cell).
    pressure: wgpu::Buffer,
    /// Velocity divergence in `1/s` (`f32` per cell).
    divergence: wgpu::Buffer,
    /// Volumetric expansion source produced by combustion (`f32` per cell).
    expansion: wgpu::Buffer,
    /// Obstacle field `(normal.xyz, signed_distance)` (`vec4<f32>` per cell).
    obs_sdf: wgpu::Buffer,
    /// Obstacle surface velocity `(velocity.xyz, adhesion)` (`vec4<f32>` per cell).
    obs_vel: wgpu::Buffer,
}

/// Sparse brick page table, compaction pool and counters.
struct SparseBuffers {
    brick_flags: wgpu::Buffer,
    page_table: wgpu::Buffer,
    active_bricks: wgpu::Buffer,
    counters: wgpu::Buffer,
    dispatch_args: wgpu::Buffer,
}

/// Everything one substep needs that is not solver state.
#[derive(Debug, Clone, Copy)]
struct SubstepDesc {
    /// Frame index handed to the shaders (`bounds_flags.y`).
    frame: u32,
    /// Substeps already executed in this frame (`bounds_flags.z`).
    substep: u32,
    /// Absolute simulation time of this substep, in seconds.
    time_s: f32,
    /// Substeps time step, in seconds.
    dt: f32,
}

/// Every bind group the gas pipeline uses, created once.
///
/// Each entry binds a fixed buffer range — one exact uniform slot, or a whole
/// storage buffer — so a frame never calls `create_bind_group`: the per-substep
/// arrays are sized to `max_substeps` and indexed as
/// `[substep][front velocity buffer]`.
///
/// Cached bind groups are dropped whenever a buffer they name is replaced (the
/// emitter and collider pools grow on demand) and rebuilt on the next frame.
struct GasBindings {
    /// `gas_emit_and_forces`, read front / write back velocity.
    emit: Vec<[wgpu::BindGroup; 2]>,
    /// `gas_vorticity`, read back / write front velocity.
    vorticity: Vec<[wgpu::BindGroup; 2]>,
    /// `gas_advect_forward` / `gas_advect_maccormack`.
    advect: Vec<[wgpu::BindGroup; 2]>,
    /// `compute_divergence` and `subtract_pressure_gradient`.
    divergence: Vec<[wgpu::BindGroup; 2]>,
    /// `pressure_sor_red`.
    sor_red: Vec<[wgpu::BindGroup; 2]>,
    /// `pressure_sor_black`.
    sor_black: Vec<[wgpu::BindGroup; 2]>,
    /// The four sparse brick passes; one uniform block serves the whole frame.
    sparse: wgpu::BindGroup,
    /// Analytic collider voxelization, one bind group per substep.
    collider: Vec<wgpu::BindGroup>,
    /// Max-temperature reduction of the last substep.
    stats: wgpu::BindGroup,
    /// Scalar ping-pong polarity these bind groups were built for.
    scal_front: usize,
}

/// References needed to build the gas bind groups once.
struct GasBindingContext<'a> {
    /// The six bind-group layouts.
    layouts: &'a GasLayouts,
    /// The uniform slabs.
    uniforms: &'a GasUniforms,
    /// The dense per-cell fields.
    grid: &'a GasGrid,
    /// The sparse brick buffers.
    sparse: &'a SparseBuffers,
    /// Packed emitters (may be reallocated when the emitter set grows).
    emitters: &'a wgpu::Buffer,
    /// Packed analytic colliders (may be reallocated when the set grows).
    collider_prims: &'a wgpu::Buffer,
    /// Uniform slot stride in bytes.
    stride: u64,
    /// Substeps one submission can hold.
    max_substeps: u32,
    /// Current scalar ping-pong polarity.
    scal_front: usize,
}

/// Builds every bind group of the gas pipeline for `buffers` exactly once.
fn create_gas_bindings(device: &wgpu::Device, buffers: &GasBindingContext<'_>) -> GasBindings {
    let layouts = buffers.layouts;
    let uniforms = buffers.uniforms;
    let grid = buffers.grid;
    let scal_front = buffers.scal_front;
    let scal_back = 1 - scal_front;
    let gas_size = u64::try_from(size_of::<GpuGasParams>()).unwrap_or(160);
    let pressure_size = u64::try_from(size_of::<GpuPressureParams>()).unwrap_or(64);
    let slots = usize::try_from(buffers.max_substeps).unwrap_or(1).max(1);

    let mut emit = Vec::with_capacity(slots);
    let mut vorticity = Vec::with_capacity(slots);
    let mut advect = Vec::with_capacity(slots);
    let mut divergence = Vec::with_capacity(slots);
    let mut sor_red = Vec::with_capacity(slots);
    let mut sor_black = Vec::with_capacity(slots);

    for slot in 0..slots {
        let offset = u64::try_from(slot).unwrap_or(0) * buffers.stride;

        // Emit, vorticity and advection share the 8-binding layout and differ
        // only in which side of the velocity / scalar ping-pong they read.
        emit.push(std::array::from_fn(|front| {
            create_bind(
                device,
                "ba-fluid-gpu gas emit bind",
                &layouts.gas,
                &[
                    uniform_binding(0, &uniforms.gas, offset, gas_size),
                    buffer_binding(1, &grid.vel[front]),
                    buffer_binding(2, &grid.vel[1 - front]),
                    buffer_binding(3, &grid.scalars[scal_front]),
                    buffer_binding(4, &grid.scalars[scal_back]),
                    buffer_binding(5, buffers.emitters),
                    buffer_binding(6, &grid.obs_sdf),
                    buffer_binding(7, &grid.expansion),
                ],
            )
        }));
        vorticity.push(std::array::from_fn(|front| {
            create_bind(
                device,
                "ba-fluid-gpu gas vorticity bind",
                &layouts.gas,
                &[
                    uniform_binding(0, &uniforms.gas, offset, gas_size),
                    buffer_binding(1, &grid.vel[1 - front]),
                    buffer_binding(2, &grid.vel[front]),
                    buffer_binding(3, &grid.scalars[scal_front]),
                    buffer_binding(4, &grid.scalars[scal_back]),
                    buffer_binding(5, buffers.emitters),
                    buffer_binding(6, &grid.obs_sdf),
                    buffer_binding(7, &grid.expansion),
                ],
            )
        }));
        advect.push(std::array::from_fn(|front| {
            create_bind(
                device,
                "ba-fluid-gpu gas advect bind",
                &layouts.gas,
                &[
                    uniform_binding(0, &uniforms.gas, offset, gas_size),
                    buffer_binding(1, &grid.vel[front]),
                    buffer_binding(2, &grid.vel[1 - front]),
                    buffer_binding(3, &grid.scalars[scal_back]),
                    buffer_binding(4, &grid.scalars[scal_front]),
                    buffer_binding(5, buffers.emitters),
                    buffer_binding(6, &grid.obs_sdf),
                    buffer_binding(7, &grid.expansion),
                ],
            )
        }));

        // The three projection blocks each own a slab; only the uniform slot
        // (and the front velocity buffer) moves between substeps.
        let pressure_bind = |label: &str, uniform: &wgpu::Buffer, front: usize| {
            create_bind(
                device,
                label,
                &layouts.pressure,
                &[
                    uniform_binding(0, uniform, offset, pressure_size),
                    buffer_binding(1, &grid.vel[front]),
                    buffer_binding(2, &grid.pressure),
                    buffer_binding(3, &grid.divergence),
                    buffer_binding(4, &grid.obs_sdf),
                    buffer_binding(5, &grid.obs_vel),
                    buffer_binding(6, &grid.expansion),
                ],
            )
        };
        divergence.push(std::array::from_fn(|front| {
            pressure_bind(
                "ba-fluid-gpu gas divergence bind",
                &uniforms.pressure_divergence,
                front,
            )
        }));
        sor_red.push(std::array::from_fn(|front| {
            pressure_bind(
                "ba-fluid-gpu gas sor red bind",
                &uniforms.pressure_red,
                front,
            )
        }));
        sor_black.push(std::array::from_fn(|front| {
            pressure_bind(
                "ba-fluid-gpu gas sor black bind",
                &uniforms.pressure_black,
                front,
            )
        }));
    }

    GasBindings {
        emit,
        vorticity,
        advect,
        divergence,
        sor_red,
        sor_black,
        sparse: create_bind(
            device,
            "ba-fluid-gpu gas sparse bind",
            &layouts.sparse,
            &[
                uniform_binding(0, &uniforms.sparse, 0, buffers.stride),
                buffer_binding(1, &grid.scalars[scal_front]),
                buffer_binding(2, &buffers.sparse.brick_flags),
                buffer_binding(3, &buffers.sparse.page_table),
                buffer_binding(4, &buffers.sparse.active_bricks),
                buffer_binding(5, &buffers.sparse.counters),
                buffer_binding(6, &buffers.sparse.dispatch_args),
            ],
        ),
        collider: (0..buffers.max_substeps)
            .map(|substep| {
                create_bind(
                    device,
                    "ba-fluid-gpu gas collider bind",
                    &layouts.collider,
                    &[
                        uniform_binding(
                            0,
                            &uniforms.collider,
                            u64::from(substep) * buffers.stride,
                            buffers.stride,
                        ),
                        buffer_binding(1, buffers.collider_prims),
                        buffer_binding(2, &grid.obs_sdf),
                        buffer_binding(3, &grid.obs_vel),
                    ],
                )
            })
            .collect(),
        stats: create_bind(
            device,
            "ba-fluid-gpu gas statistics bind",
            &layouts.stats,
            &[
                uniform_binding(0, &uniforms.stats, 0, buffers.stride),
                buffer_binding(1, &grid.scalars[scal_front]),
                buffer_binding(2, &buffers.sparse.counters),
            ],
        ),
        scal_front,
    }
}

/// EmberGen-class GPU gas / smoke / fire / explosion solver.
///
/// Construct one per simulation domain with [`GpuGasSolver::new`], push
/// obstacles with [`GpuGasSolver::upload_colliders`], then call
/// [`GpuGasSolver::step_frame`] once per rendered frame. The device is owned by
/// the shared [`GpuContext`], so several solvers (and several scenes) can run on
/// one GPU without duplicating the adapter or the queue.
pub struct GpuGasSolver {
    ctx: Arc<GpuContext>,
    domain: DomainConfig,
    gas: GasConfig,
    dims: [u32; 3],
    cells: u32,
    dx: f32,
    inv_dx: f32,
    brick_dims: [u32; 3],
    total_bricks: u32,
    max_active_bricks: u32,
    max_workgroups: u32,
    dispatch: (u32, u32),
    aux_dispatch: (u32, u32),
    brick_dispatch: (u32, u32),
    lattice_dispatch: (u32, u32, u32),
    uniform_stride: u64,
    max_substeps: u32,
    /// `gas_advect.wgsl` wall mask: one bit per face, set = closed
    /// (`bit0 = x-`, `bit1 = x+`, `bit2 = y-`, `bit3 = y+`, `bit4 = z-`,
    /// `bit5 = z+`).
    closed_mask: u32,
    /// `pressure_solve.wgsl` open mask: one bit per face, set = open
    /// (`bit0 = x-`, `bit1 = y-`, `bit2 = z-`, `bit3 = x+`, `bit4 = y+`,
    /// `bit5 = z+`).
    open_mask: u32,
    layouts: GasLayouts,
    pipelines: GasPipelines,
    uniforms: GasUniforms,
    grid: GasGrid,
    sparse: SparseBuffers,
    emitters: wgpu::Buffer,
    emitter_capacity: u32,
    emitter_count: u32,
    collider_prims: wgpu::Buffer,
    collider_capacity: u32,
    collider_count: u32,
    collider_signature: u64,
    colliders_dirty: bool,
    /// True when any enabled collider has a multi-key trajectory; the obstacle
    /// field is then re-voxelized from its per-substep pose on every substep.
    animated: bool,
    /// Frozen CPU narrow-band mesh SDF/velocity kept beside animated analytic
    /// colliders and copied back before each substep so stale analytic poses
    /// never linger in the preserved band.
    mesh_band: Option<[wgpu::Buffer; 2]>,
    /// Fixed solver allocations in bytes, excluding the optional animated mesh
    /// snapshot band (which is added per budget check).
    resident_bytes: u64,
    binds: Option<GasBindings>,
    cpu_band: bool,
    vel_front: bool,
    scal_front: bool,
    pressure_initialized: bool,
    last_frame_index: u32,
    last_active_bricks: u32,
    last_max_temp_k: f32,
    last_step_ms: f64,
}

/// Bytes a collider-primitive buffer holding `capacity` primitives occupies.
fn collider_capacity_bytes(capacity: usize) -> u64 {
    u64::try_from(capacity)
        .unwrap_or(u64::MAX)
        .saturating_mul(u64::try_from(size_of::<GpuColliderPrim>()).unwrap_or(80))
}

/// Fixed solver allocations in bytes, excluding the optional animated mesh band.
fn gas_base_resident_bytes(
    cell_vec4_bytes: u64,
    cells_u64: u64,
    total_bricks_u64: u64,
    max_active_bricks: u32,
    uniform_bytes: u64,
    emitter_bytes: u64,
    collider_bytes: u64,
) -> u64 {
    cell_vec4_bytes
        .saturating_mul(6)
        .saturating_add(cells_u64.saturating_mul(4).saturating_mul(3))
        .saturating_add(total_bricks_u64.saturating_mul(8))
        .saturating_add(u64::from(max_active_bricks).saturating_mul(4))
        .saturating_add(u64::try_from(size_of::<GpuCounters>()).unwrap_or(32))
        .saturating_add(16)
        .saturating_add(uniform_bytes)
        .saturating_add(emitter_bytes)
        .saturating_add(collider_bytes)
}

/// Rejects an allocation request larger than `budget_bytes`.
fn ensure_vram_budget(
    requested_bytes: u64,
    budget_bytes: u64,
    context: impl Into<String>,
) -> FluidResult<()> {
    if requested_bytes > budget_bytes {
        return Err(FluidError::MemoryBudgetExceeded {
            requested_bytes,
            budget_bytes,
            context: context.into(),
        });
    }
    Ok(())
}

impl GpuGasSolver {
    /// Creates the gas solver and every GPU resource it needs.
    ///
    /// # Errors
    ///
    /// * [`FluidError::InvalidConfig`] for an invalid [`DomainConfig`], a
    ///   liquid-only mode, a grid whose flat dispatch would be truncated by the
    ///   adapter, or a field larger than one storage-buffer binding.
    /// * [`FluidError::MemoryBudgetExceeded`] when the real buffer pool is
    ///   larger than `domain.memory_budget.max_vram_bytes`.
    /// * [`FluidError::GpuUnavailable`] when the adapter cannot bind the
    ///   pipeline's storage-buffer count (downlevel devices).
    /// * [`FluidError::GpuExecution`] when a shader or pipeline is rejected by
    ///   the device.
    pub fn new(ctx: Arc<GpuContext>, mut domain: DomainConfig) -> FluidResult<Self> {
        domain.validate()?;
        domain.memory_budget.max_vram_bytes = domain.memory_budget.resolve(&ctx.summary);
        if matches!(domain.mode, SolverMode::Liquid) {
            return Err(FluidError::InvalidConfig(
                "gas solver requires SolverMode::Gas or SolverMode::Coupled".to_string(),
            ));
        }

        let dims = domain.resolution;
        let cells_u64 = domain.total_cells().ok_or_else(|| {
            FluidError::InvalidConfig("resolution product overflows u64".to_string())
        })?;
        if cells_u64 == 0 || cells_u64 > u64::from(u32::MAX) {
            return Err(FluidError::InvalidConfig(format!(
                "gas grid of {cells_u64} cells does not fit a 32-bit cell index"
            )));
        }
        let cells = cells_u64 as u32;

        let dx = domain.voxel_size();
        if !dx.is_finite() || dx <= 0.0 {
            return Err(FluidError::InvalidConfig(format!(
                "voxel size {dx} must be finite and > 0"
            )));
        }

        check_storage_buffers(&ctx)?;

        let limits = ctx.device.limits();
        let max_workgroups = limits.max_compute_workgroups_per_dimension.max(1);
        let dispatch = split_dispatch(cells_u64, max_workgroups, GAS_WORKGROUP_SIZE)?;
        let aux_dispatch = split_dispatch(cells_u64, max_workgroups, GRID_WORKGROUP_SIZE)?;
        let uniform_stride = uniform_slot_stride(&limits);
        let max_substeps = domain.max_substeps.max(1);

        let brick_dims = domain.brick_dims();
        let total_bricks_u64 = u64::from(brick_dims[0])
            .checked_mul(u64::from(brick_dims[1]))
            .and_then(|value| value.checked_mul(u64::from(brick_dims[2])))
            .ok_or_else(|| FluidError::InvalidConfig("brick grid overflows u64".to_string()))?;
        if total_bricks_u64 == 0 || total_bricks_u64 > u64::from(u32::MAX) {
            return Err(FluidError::InvalidConfig(format!(
                "brick grid of {total_bricks_u64} bricks does not fit a 32-bit index"
            )));
        }
        let total_bricks = total_bricks_u64 as u32;
        let brick_dispatch = split_dispatch(total_bricks_u64, max_workgroups, GRID_WORKGROUP_SIZE)?;
        let lattice_dispatch = (
            dims[0].div_ceil(GRID_WORKGROUP_SIZE).max(1),
            dims[1].max(1),
            dims[2].max(1),
        );

        let max_active_bricks = {
            let requested = if domain.memory_budget.max_sparse_bricks > 0 {
                u64::from(domain.memory_budget.max_sparse_bricks)
            } else {
                total_bricks_u64
            };
            requested.clamp(1, total_bricks_u64) as u32
        };

        // One `vec4<f32>` field must fit inside a single storage-buffer binding.
        let cell_vec4_bytes = cells_u64 * 16;
        if cell_vec4_bytes > limits.max_storage_buffer_binding_size {
            let hint = crate::config::format_min_cell_hint(
                domain.domain_min,
                domain.domain_max,
                16,
                limits.max_storage_buffer_binding_size,
                false,
            );
            return Err(FluidError::InvalidConfig(format!(
                "a {cell_vec4_bytes}-byte gas field exceeds the adapter's {}-byte max_storage_buffer_binding_size; {hint}",
                limits.max_storage_buffer_binding_size
            )));
        }
        if cell_vec4_bytes > limits.max_buffer_size {
            let hint = crate::config::format_min_cell_hint(
                domain.domain_min,
                domain.domain_max,
                16,
                limits.max_buffer_size,
                false,
            );
            return Err(FluidError::InvalidConfig(format!(
                "a {cell_vec4_bytes}-byte gas field exceeds the adapter's {}-byte max_buffer_size; {hint}",
                limits.max_buffer_size
            )));
        }

        let emitter_bytes = u64::try_from(size_of::<GpuGasEmitter>()).unwrap_or(64);
        let collider_bytes = collider_capacity_bytes(1);
        // Five slots per substep (`GpuGasParams`, the three pressure blocks,
        // and the collider pose) and one single slot each for the sparse and
        // statistics blocks, all rounded up to the device's uniform offset
        // alignment.
        let uniform_bytes = u64::from(max_substeps)
            .saturating_mul(5)
            .saturating_add(2)
            .saturating_mul(uniform_stride);
        let resident_bytes = gas_base_resident_bytes(
            cell_vec4_bytes,
            cells_u64,
            total_bricks_u64,
            max_active_bricks,
            uniform_bytes,
            emitter_bytes,
            collider_bytes,
        );
        ensure_vram_budget(
            resident_bytes,
            domain.memory_budget.max_vram_bytes,
            format!("gas solver grid {dims:?} ({cells} cells)"),
        )?;

        let device = &ctx.device;
        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let uniform = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let make_buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };

        let f32_bytes = cells_u64 * 4;
        let grid = GasGrid {
            vel: [
                make_buffer("ba-fluid-gpu gas velocity A", cell_vec4_bytes, storage),
                make_buffer("ba-fluid-gpu gas velocity B", cell_vec4_bytes, storage),
            ],
            scalars: [
                make_buffer("ba-fluid-gpu gas scalars A", cell_vec4_bytes, storage),
                make_buffer("ba-fluid-gpu gas scalars B", cell_vec4_bytes, storage),
            ],
            pressure: make_buffer("ba-fluid-gpu gas pressure", f32_bytes, storage),
            divergence: make_buffer("ba-fluid-gpu gas divergence", f32_bytes, storage),
            expansion: make_buffer("ba-fluid-gpu gas expansion", f32_bytes, storage),
            obs_sdf: make_buffer("ba-fluid-gpu gas obstacle sdf", cell_vec4_bytes, storage),
            obs_vel: make_buffer(
                "ba-fluid-gpu gas obstacle velocity",
                cell_vec4_bytes,
                storage,
            ),
        };

        let sparse = SparseBuffers {
            brick_flags: make_buffer(
                "ba-fluid-gpu gas brick flags",
                total_bricks_u64 * 4,
                storage,
            ),
            page_table: make_buffer("ba-fluid-gpu gas page table", total_bricks_u64 * 4, storage),
            active_bricks: make_buffer(
                "ba-fluid-gpu gas active bricks",
                u64::from(max_active_bricks) * 4,
                storage,
            ),
            counters: make_buffer(
                "ba-fluid-gpu gas counters",
                u64::try_from(size_of::<GpuCounters>()).unwrap_or(32),
                storage,
            ),
            dispatch_args: make_buffer("ba-fluid-gpu gas dispatch args", 16, storage),
        };

        let emitters = make_buffer("ba-fluid-gpu gas emitters", emitter_bytes, storage);
        let collider_prims =
            make_buffer("ba-fluid-gpu gas collider prims", collider_bytes, storage);

        // One contiguous slab per uniform block type: substep `i` always reads
        // slot `i`, so a frame's uniform writes never clash with each other or
        // with a later frame.
        let slab_bytes = u64::from(max_substeps) * uniform_stride;
        let uniforms = GasUniforms {
            gas: make_buffer("ba-fluid-gpu gas params", slab_bytes, uniform),
            pressure_divergence: make_buffer(
                "ba-fluid-gpu gas pressure divergence",
                slab_bytes,
                uniform,
            ),
            pressure_red: make_buffer("ba-fluid-gpu gas pressure red", slab_bytes, uniform),
            pressure_black: make_buffer("ba-fluid-gpu gas pressure black", slab_bytes, uniform),
            sparse: make_buffer("ba-fluid-gpu gas sparse params", uniform_stride, uniform),
            collider: make_buffer("ba-fluid-gpu gas collider params", slab_bytes, uniform),
            stats: make_buffer("ba-fluid-gpu gas stats params", uniform_stride, uniform),
        };

        let layouts = create_layouts(device);
        let pipelines = create_pipelines(device, &ctx, &layouts)?;
        let (closed_mask, open_mask) = boundary_masks(domain.boundaries);

        let mut solver = Self {
            ctx,
            gas: domain.gas,
            domain,
            dims,
            cells,
            dx,
            inv_dx: 1.0 / dx,
            brick_dims,
            total_bricks,
            max_active_bricks,
            max_workgroups,
            dispatch,
            aux_dispatch,
            brick_dispatch,
            lattice_dispatch,
            uniform_stride,
            max_substeps,
            closed_mask,
            open_mask,
            layouts,
            pipelines,
            uniforms,
            grid,
            sparse,
            emitters,
            emitter_capacity: 1,
            emitter_count: 0,
            collider_prims,
            collider_capacity: 1,
            collider_count: 0,
            collider_signature: FNV_OFFSET,
            colliders_dirty: false,
            animated: false,
            mesh_band: None,
            resident_bytes,
            binds: None,
            cpu_band: false,
            vel_front: false,
            scal_front: false,
            pressure_initialized: false,
            last_frame_index: 0,
            last_active_bricks: 0,
            last_max_temp_k: 0.0,
            last_step_ms: 0.0,
        };
        solver.reset()?;
        Ok(solver)
    }
    /// The validated domain configuration this solver runs.
    #[must_use]
    pub fn config(&self) -> &DomainConfig {
        &self.domain
    }

    /// Voxel resolution `[nx, ny, nz]`.
    #[must_use]
    pub fn resolution(&self) -> [u32; 3] {
        self.dims
    }

    /// Uniform voxel size in meters.
    #[must_use]
    pub fn voxel_size(&self) -> f32 {
        self.dx
    }

    /// Active sparse bricks after the most recent [`GpuGasSolver::step_frame`].
    #[must_use]
    pub fn active_bricks(&self) -> u32 {
        self.last_active_bricks
    }

    /// Total number of sparse bricks in the domain (active or not).
    #[must_use]
    pub fn total_bricks(&self) -> u32 {
        self.total_bricks
    }

    /// Frame index of the most recent [`GpuGasSolver::step_frame`].
    #[must_use]
    pub fn last_frame(&self) -> u32 {
        self.last_frame_index
    }

    /// Highest voxel temperature reported by the most recent step, in Kelvin.
    #[must_use]
    pub fn last_max_temperature_k(&self) -> f32 {
        self.last_max_temp_k
    }

    /// Wall-clock duration of the most recent step, in milliseconds.
    #[must_use]
    pub fn last_step_ms(&self) -> f64 {
        self.last_step_ms
    }

    /// Clears every field and drops all uploaded colliders.
    ///
    /// After a reset the obstacle field is the far field (`SDF_FAR`, so no cell
    /// is solid), the velocity / scalar / pressure grids are zero, the sparse
    /// page table is empty and the solver is ready for a first step. Call
    /// [`GpuGasSolver::upload_colliders`] again to reintroduce obstacles.
    ///
    /// # Errors
    ///
    /// [`FluidError::GpuExecution`] if the device rejects the clear or the
    /// obstacle-field submission.
    pub fn reset(&mut self) -> FluidResult<()> {
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ba-fluid-gpu gas reset"),
            });
        let buffers: [&wgpu::Buffer; 11] = [
            &self.grid.vel[0],
            &self.grid.vel[1],
            &self.grid.scalars[0],
            &self.grid.scalars[1],
            &self.grid.pressure,
            &self.grid.divergence,
            &self.grid.expansion,
            &self.grid.obs_vel,
            &self.sparse.brick_flags,
            &self.sparse.page_table,
            &self.sparse.counters,
        ];
        for buffer in buffers {
            encoder.clear_buffer(buffer, 0, None);
        }
        encoder.clear_buffer(&self.sparse.dispatch_args, 0, None);

        // The collider pass doubles as an obstacle-field reset: with zero
        // primitives and `preserve = 0` it writes `(0, 0, 1, SDF_FAR)` into every
        // cell, which is exactly "no solid anywhere".
        self.cpu_band = false;
        self.queue().write_buffer(
            &self.uniforms.collider,
            0,
            bytes_of(&self.collider_uniform(0)),
        );
        let bind_group = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ba-fluid-gpu gas collider reset"),
                layout: &self.layouts.collider,
                entries: &[
                    uniform_binding(0, &self.uniforms.collider, 0, self.uniform_stride),
                    buffer_binding(1, &self.collider_prims),
                    buffer_binding(2, &self.grid.obs_sdf),
                    buffer_binding(3, &self.grid.obs_vel),
                ],
            });
        dispatch(
            &mut encoder,
            "gas obstacle far field",
            &self.pipelines.collider_voxelize,
            &bind_group,
            self.lattice_dispatch,
        );
        self.queue().submit(Some(encoder.finish()));

        self.vel_front = false;
        self.scal_front = false;
        self.pressure_initialized = false;
        self.collider_count = 0;
        self.collider_signature = FNV_OFFSET;
        self.colliders_dirty = false;
        self.animated = false;
        self.mesh_band = None;
        self.cpu_band = false;
        self.emitter_count = 0;
        self.last_frame_index = 0;
        self.last_active_bricks = 0;
        self.last_max_temp_k = self.gas.ambient_temp_k;
        self.last_step_ms = 0.0;
        Ok(())
    }

    /// Bytes occupied by the frozen CPU mesh snapshot buffers, when present.
    fn mesh_band_bytes(&self) -> u64 {
        self.mesh_band
            .as_ref()
            .map_or(0, |band| band[0].size().saturating_add(band[1].size()))
    }

    /// Capacity and extra resident bytes required to hold `needed` primitives.
    fn collider_growth(&self, needed: usize) -> (usize, u64) {
        if needed <= self.collider_capacity as usize {
            return (self.collider_capacity as usize, 0);
        }
        let capacity = needed.next_power_of_two();
        let additional_bytes =
            collider_capacity_bytes(capacity).saturating_sub(self.collider_prims.size());
        (capacity, additional_bytes)
    }

    /// Replaces `collider_prims` with the budget-approved larger allocation.
    fn grow_collider_prims(&mut self, capacity: usize, additional_bytes: u64) {
        if additional_bytes == 0 {
            return;
        }
        self.collider_prims = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ba-fluid-gpu gas collider prims"),
            size: collider_capacity_bytes(capacity),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.collider_capacity = u32::try_from(capacity).unwrap_or(u32::MAX);
        self.resident_bytes = self.resident_bytes.saturating_add(additional_bytes);
        // The cached bind groups still name the previous buffer.
        self.binds = None;
    }

    /// Uploads (or removes) the obstacle set.
    ///
    /// Disabled colliders and triangle meshes produce no [`GpuColliderPrim`];
    /// meshes are instead rasterized into the same narrow-band SDF on the CPU
    /// (see [`voxelize_triangle_meshes_cpu`]) and unioned with the analytic
    /// primitives by the next voxelization pass. Colliders with more than one
    /// keyframe are **animated**: their pose is packed per substep by
    /// [`GpuGasSolver::step_frame`] and the obstacle field is re-voxelized
    /// before every substep. The upload itself is cheap: the GPU work happens
    /// in the first substep of the next [`GpuGasSolver::step_frame`].
    ///
    /// # Errors
    ///
    /// * [`FluidError::InvalidGeometry`] from [`Collider::validate`].
    /// * [`FluidError::InvalidConfig`] when more analytic primitives are
    ///   supplied than the solver's primitive capacity.
    /// * [`FluidError::MemoryBudgetExceeded`] when growing the collider
    ///   primitive buffer or allocating the animated mesh snapshot band would
    ///   exceed `domain.memory_budget.max_vram_bytes`.
    pub fn upload_colliders(&mut self, colliders: &[Collider]) -> FluidResult<()> {
        let prims = pack_colliders(colliders)?;
        let animated = colliders.iter().any(|c| c.enabled && c.keyframes.len() > 1);
        let mesh_band = if colliders
            .iter()
            .any(|c| c.enabled && matches!(c.shape, ColliderShape::TriangleMesh(_)))
        {
            let (sdf, velocity, any_mesh) = voxelize_triangle_meshes_cpu(&self.domain, colliders);
            let band_valid = any_mesh
                && sdf.len() == self.cells as usize
                && velocity.len() == self.cells as usize;
            band_valid.then_some((sdf, velocity))
        } else {
            None
        };

        let needed = prims.len().max(1);
        let (capacity, collider_growth_bytes) = self.collider_growth(needed);
        let snapshot_bytes = if animated && mesh_band.is_some() {
            self.grid
                .obs_sdf
                .size()
                .saturating_add(self.grid.obs_vel.size())
        } else {
            0
        };
        let requested_bytes = self
            .resident_bytes
            .saturating_add(collider_growth_bytes)
            .saturating_add(snapshot_bytes);
        let context = if snapshot_bytes > 0 {
            format!("gas animated colliders ({needed} primitives) with triangle SDF band")
        } else {
            format!("gas collider primitives ({needed} primitives)")
        };
        ensure_vram_budget(
            requested_bytes,
            self.domain.memory_budget.max_vram_bytes,
            context,
        )?;

        self.mesh_band = None;
        self.grow_collider_prims(capacity, collider_growth_bytes);
        if prims.is_empty() {
            self.queue().write_buffer(
                &self.collider_prims,
                0,
                cast_slice(&[GpuColliderPrim::default()]),
            );
        } else {
            self.queue()
                .write_buffer(&self.collider_prims, 0, cast_slice(&prims));
        }
        self.collider_count = prims.len() as u32;
        self.animated = animated;
        self.cpu_band = false;
        if let Some((sdf, velocity)) = mesh_band {
            self.queue()
                .write_buffer(&self.grid.obs_sdf, 0, cast_slice(&sdf));
            self.queue()
                .write_buffer(&self.grid.obs_vel, 0, cast_slice(&velocity));
            if animated {
                let usage = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
                let make_snapshot = |label: &str, bytes: &[u8]| {
                    self.ctx
                        .device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some(label),
                            contents: bytes,
                            usage,
                        })
                };
                self.mesh_band = Some([
                    make_snapshot("ba-fluid-gpu gas frozen mesh SDF band", cast_slice(&sdf)),
                    make_snapshot(
                        "ba-fluid-gpu gas frozen mesh obstacle band",
                        cast_slice(&velocity),
                    ),
                ]);
            }
            self.cpu_band = true;
        }
        self.collider_signature = collider_signature(colliders);
        self.colliders_dirty = true;
        Ok(())
    }

    /// Validates one frame of gas inputs without mutating solver or GPU state.
    ///
    /// [`FluidSession::step_frame`] calls this before its liquid phase in
    /// `Coupled` mode so configuration, wall-CFL, substep-primitive-cap and
    /// VRAM-budget errors are reported before any liquid particle or grid
    /// buffer advances.
    ///
    /// # Errors
    ///
    /// Returns the same input-dependent errors as [`GpuGasSolver::step_frame`]:
    /// [`FluidError::InvalidConfig`], [`FluidError::InvalidGeometry`],
    /// [`FluidError::InvalidState`] and [`FluidError::MemoryBudgetExceeded`].
    pub fn prevalidate_step(
        &self,
        frame_index: u32,
        time_s: f32,
        emitters: &[GasEmitter],
        colliders: &[Collider],
    ) -> FluidResult<()> {
        self.prepare_step(frame_index, time_s, emitters, colliders)
            .map(|_| ())
    }

    fn prepare_step(
        &self,
        frame_index: u32,
        time_s: f32,
        emitters: &[GasEmitter],
        colliders: &[Collider],
    ) -> FluidResult<(f32, u32, Vec<GpuGasEmitter>)> {
        if !time_s.is_finite() {
            return Err(FluidError::InvalidConfig(format!(
                "time_s={time_s} must be finite"
            )));
        }
        let signature_changed = collider_signature(colliders) != self.collider_signature;
        let upload_projection = if signature_changed {
            let prims = pack_colliders(colliders)?;
            let animated = colliders.iter().any(|c| c.enabled && c.keyframes.len() > 1);
            let has_mesh = colliders
                .iter()
                .any(|c| c.enabled && matches!(c.shape, ColliderShape::TriangleMesh(_)));
            let needed = prims.len().max(1);
            let (capacity, collider_growth_bytes) = self.collider_growth(needed);
            let snapshot_bytes = if animated && has_mesh {
                self.grid
                    .obs_sdf
                    .size()
                    .saturating_add(self.grid.obs_vel.size())
            } else {
                0
            };
            let requested_bytes = self
                .resident_bytes
                .saturating_add(collider_growth_bytes)
                .saturating_add(snapshot_bytes);
            let context = if snapshot_bytes > 0 {
                format!("gas animated colliders ({needed} primitives) with triangle SDF band")
            } else {
                format!("gas collider primitives ({needed} primitives)")
            };
            ensure_vram_budget(
                requested_bytes,
                self.domain.memory_budget.max_vram_bytes,
                context,
            )?;
            Some((
                capacity,
                requested_bytes.saturating_sub(snapshot_bytes),
                animated,
                snapshot_bytes,
            ))
        } else {
            None
        };

        let packed = pack_emitters(emitters, frame_index, self.domain.seed)?;
        let frame_dt = self.domain.frame_dt();
        if !frame_dt.is_finite() || frame_dt <= 0.0 {
            return Err(FluidError::InvalidConfig(format!(
                "frame delta {frame_dt} must be finite and > 0"
            )));
        }
        let sweep = colliders
            .iter()
            .map(|c| c.sweep_distance(frame_index, &self.domain))
            .fold(0.0_f32, f32::max);
        let wall_steps = (sweep / (0.25 * self.dx)).ceil() as u32;
        if wall_steps > self.max_substeps {
            return Err(FluidError::InvalidConfig(format!(
                "collider sweep requires {wall_steps} substeps at frame {} (limit {}); increase max_substeps or slow the keyframes",
                frame_index + 1,
                self.max_substeps
            )));
        }
        let substeps = self.substep_count(frame_dt).max(wall_steps);
        let (projected_capacity, projected_resident, projected_animated, projected_mesh_bytes) =
            match upload_projection {
                Some((capacity, resident, animated, snapshot_bytes)) => {
                    (capacity, resident, animated, snapshot_bytes)
                }
                None => (
                    self.collider_capacity as usize,
                    self.resident_bytes,
                    self.animated,
                    self.mesh_band_bytes(),
                ),
            };
        if projected_animated {
            let prims = pack_animated_colliders(colliders, frame_index, substeps, frame_dt)?;
            let substep_count = usize::try_from(substeps).unwrap_or(usize::MAX);
            let per_substep = prims.len().checked_div(substep_count).unwrap_or(0);
            if per_substep.saturating_mul(substep_count) != prims.len() {
                return Err(FluidError::InvalidState(format!(
                    "animated gas colliders packed {} primitives for {substeps} substeps",
                    prims.len()
                )));
            }
            let _ = u32::try_from(per_substep).map_err(|_| {
                FluidError::InvalidConfig(format!(
                    "animated gas collider count {per_substep} exceeds a 32-bit uniform field"
                ))
            })?;
            let needed = prims.len().max(1);
            if needed > projected_capacity {
                let capacity = needed.next_power_of_two();
                let collider_growth_bytes = collider_capacity_bytes(capacity)
                    .saturating_sub(collider_capacity_bytes(projected_capacity));
                let requested_bytes = projected_resident
                    .saturating_add(projected_mesh_bytes)
                    .saturating_add(collider_growth_bytes);
                ensure_vram_budget(
                    requested_bytes,
                    self.domain.memory_budget.max_vram_bytes,
                    format!(
                        "animated gas colliders ({} substep primitives over {substeps} substeps)",
                        prims.len()
                    ),
                )?;
            }
        }
        Ok((frame_dt, substeps, packed))
    }

    /// Advances the simulation by one frame.
    ///
    /// The frame is split into `min_substeps..=max_substeps` CFL-clamped
    /// substeps. **Every** substep of the frame is encoded into one single
    /// [`wgpu::CommandEncoder`] and the queue is asked to submit once, so the
    /// host pays one submission per frame instead of one per substep, and each
    /// substep reads its own pre-aligned uniform slot rather than overwriting a
    /// block a queued dispatch still needs.
    ///
    /// # Errors
    ///
    /// * [`FluidError::InvalidConfig`] for a non-finite `time_s`, a degenerate
    ///   frame delta, an invalid emitter, more emitters than supported, or more
    ///   animated collider substep primitives than supported.
    /// * [`FluidError::InvalidGeometry`] from [`Collider::validate`] when the
    ///   collider set changes.
    /// * [`FluidError::MemoryBudgetExceeded`] when animated colliders need
    ///   more primitive storage or mesh snapshot memory than
    ///   `domain.memory_budget.max_vram_bytes` allows.
    /// * [`FluidError::InvalidState`] if the packed animated collider slices
    ///   do not evenly cover the substeps.
    /// * [`FluidError::GpuExecution`] if a device poll or read-back fails.
    pub fn step_frame(
        &mut self,
        frame_index: u32,
        time_s: f32,
        emitters: &[GasEmitter],
        colliders: &[Collider],
    ) -> FluidResult<GasStepStats> {
        let started = Instant::now();
        let (frame_dt, substeps, packed) =
            self.prepare_step(frame_index, time_s, emitters, colliders)?;
        if collider_signature(colliders) != self.collider_signature {
            self.upload_colliders(colliders)?;
        }
        self.write_emitters(&packed)?;
        let dt = frame_dt / substeps as f32;

        // `counters[max_speed_fixed]` carries the per-frame max temperature; it
        // must start at zero before the last substep accumulates into it.
        self.queue().write_buffer(
            &self.sparse.counters,
            u64::try_from(COUNTER_MAX_TEMP * size_of::<u32>()).unwrap_or(24),
            &[0u8; 4],
        );

        // Every uniform write below lands before the single submission, so each
        // slot is fully specified for the one pass that reads it.
        self.write_frame_uniforms();
        self.write_collider_uniforms(colliders, frame_index, substeps)?;
        for substep in 0..substeps {
            let desc = SubstepDesc {
                frame: frame_index,
                substep,
                time_s: time_s + dt * substep as f32,
                dt,
            };
            self.write_substep_uniforms(&desc, usize::try_from(substep).unwrap_or(usize::MAX));
        }

        self.ensure_binds();
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ba-fluid-gpu gas frame"),
            });
        let Some(binds) = self.binds.as_ref() else {
            return Err(FluidError::GpuExecution(
                "gas bind-group cache was not built".to_string(),
            ));
        };
        self.encode_frame(&mut encoder, binds, substeps);
        self.queue().submit(Some(encoder.finish()));

        // The velocity ping-pong advanced once per encoded substep.
        if substeps % 2 == 1 {
            self.vel_front = !self.vel_front;
        }

        self.colliders_dirty = false;
        if self.gas.pressure_iters > 0 {
            self.pressure_initialized = true;
        }
        self.last_frame_index = frame_index;

        let counters = self.read_counters()?;
        let active = counters.active_brick_count.min(self.max_active_bricks);
        let reported = f32::from_bits(counters.max_speed_fixed);
        let max_temp = if reported.is_finite() && reported > 0.0 {
            reported.clamp(self.gas.ambient_temp_k, MAX_TEMP_K)
        } else {
            self.gas.ambient_temp_k
        };

        self.last_active_bricks = active;
        self.last_max_temp_k = max_temp;
        self.last_step_ms = started.elapsed().as_secs_f64() * 1000.0;
        Ok(GasStepStats {
            substeps,
            active_bricks: active,
            max_temp_k: max_temp,
            step_ms: self.last_step_ms,
        })
    }
}

impl GpuGasSolver {
    /// Queue shared by every submission of this solver.
    fn queue(&self) -> &wgpu::Queue {
        &self.ctx.queue
    }

    /// Creates one bind group; `entries` must match the shader's binding list.
    fn bind_group<'a>(
        &'a self,
        label: &str,
        layout: &'a wgpu::BindGroupLayout,
        entries: &'a [wgpu::BindGroupEntry<'a>],
    ) -> wgpu::BindGroup {
        self.ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries,
            })
    }

    /// Reads the 32-byte counter block back to the host.
    fn read_counters(&self) -> FluidResult<GpuCounters> {
        let values = self
            .ctx
            .read_buffer_typed::<GpuCounters>(&self.sparse.counters, 1)?;
        values.into_iter().next().ok_or_else(|| {
            FluidError::GpuExecution("gas counter read-back returned no element".to_string())
        })
    }

    /// CFL-clamped number of substeps for one frame.
    ///
    /// The characteristic speed is the thermal-expansion velocity of the hottest
    /// gas the preset can produce, `sqrt(2 * beta * (T_ignition - T_ambient) * H)`,
    /// which is what governs how far a buoyant plume can move per step. It is
    /// floored at 1 m/s (a cold smoke box still needs a sane CFL limit) and
    /// capped at the configured `max_speed` clamp.
    fn substep_count(&self, frame_dt: f32) -> u32 {
        let height = self
            .domain
            .domain_max
            .iter()
            .zip(self.domain.domain_min.iter())
            .fold(0.0f32, |acc, (high, low)| acc.max(high - low));
        let delta_t = (self.gas.ignition_temp_k - self.gas.ambient_temp_k).max(0.0);
        let thermal = (2.0 * self.gas.buoyancy_beta * delta_t * height).sqrt();
        let characteristic = thermal.max(1.0).min(self.domain.max_speed.max(1.0));
        let dt_cfl = self.domain.cfl * self.dx / characteristic;
        let requested = if dt_cfl.is_finite() && dt_cfl > 0.0 {
            let needed = (frame_dt / dt_cfl).ceil();
            if needed.is_finite() {
                needed.max(1.0)
            } else {
                self.domain.max_substeps as f32
            }
        } else {
            self.domain.max_substeps as f32
        };
        let requested = requested as u32;
        requested
            .clamp(self.domain.min_substeps, self.domain.max_substeps)
            .max(1)
    }

    /// Packs obstacle primitives and writes the collider uniform slots of one
    /// frame.
    ///
    /// Static sets reuse the single upload from `upload_colliders`: one uniform
    /// slot and one voxelization on the first substep. Animated sets are sampled
    /// at every substep endpoint (matching the liquid solver) and packed into
    /// one contiguous buffer, with `flags.y` selecting each substep's slice so
    /// every voxelization sees the exact pose of the pressure solve beside it.
    ///
    /// # Errors
    ///
    /// * [`FluidError::InvalidConfig`] when the packed substep primitive count
    ///   exceeds [`MAX_GAS_ANIMATED_COLLIDERS`].
    /// * [`FluidError::MemoryBudgetExceeded`] when growing collider primitive
    ///   storage would exceed `domain.memory_budget.max_vram_bytes`.
    fn write_collider_uniforms(
        &mut self,
        colliders: &[Collider],
        frame: u32,
        substeps: u32,
    ) -> FluidResult<()> {
        if !self.animated {
            if self.colliders_dirty {
                self.queue().write_buffer(
                    &self.uniforms.collider,
                    0,
                    bytes_of(&self.collider_uniform(self.collider_count)),
                );
            }
            return Ok(());
        }

        let prims = pack_animated_colliders(colliders, frame, substeps, self.domain.frame_dt())?;
        let substep_count = usize::try_from(substeps).unwrap_or(usize::MAX);
        let per_substep = prims.len().checked_div(substep_count).unwrap_or(0);
        if per_substep.saturating_mul(substep_count) != prims.len() {
            return Err(FluidError::InvalidState(format!(
                "animated gas colliders packed {} primitives for {substeps} substeps",
                prims.len()
            )));
        }
        let per_substep_u32 = u32::try_from(per_substep).map_err(|_| {
            FluidError::InvalidConfig(format!(
                "animated gas collider count {per_substep} exceeds a 32-bit uniform field"
            ))
        })?;
        let needed = prims.len().max(1);
        let (capacity, collider_growth_bytes) = self.collider_growth(needed);
        if collider_growth_bytes > 0 {
            let requested_bytes = self
                .resident_bytes
                .saturating_add(self.mesh_band_bytes())
                .saturating_add(collider_growth_bytes);
            ensure_vram_budget(
                requested_bytes,
                self.domain.memory_budget.max_vram_bytes,
                format!(
                    "animated gas colliders ({} substep primitives over {substeps} substeps)",
                    prims.len()
                ),
            )?;
            self.grow_collider_prims(capacity, collider_growth_bytes);
        }
        if prims.is_empty() {
            self.queue().write_buffer(
                &self.collider_prims,
                0,
                cast_slice(&[GpuColliderPrim::default()]),
            );
        } else {
            self.queue()
                .write_buffer(&self.collider_prims, 0, cast_slice(&prims));
        }

        for substep in 0..substeps {
            let base = u32::try_from(substep as usize * per_substep).map_err(|_| {
                FluidError::InvalidConfig(format!(
                    "animated gas collider slice offset exceeds u32 at substep {substep}"
                ))
            })?;
            let params = GpuColliderParams {
                grid_dims: [self.dims[0], self.dims[1], self.dims[2], per_substep_u32],
                domain_min_dx: [
                    self.domain.domain_min[0],
                    self.domain.domain_min[1],
                    self.domain.domain_min[2],
                    self.dx,
                ],
                flags: [u32::from(self.cpu_band), base, 0, 0],
            };
            self.queue().write_buffer(
                &self.uniforms.collider,
                u64::from(substep) * self.uniform_stride,
                bytes_of(&params),
            );
        }
        Ok(())
    }

    /// Writes the uniform blocks that are identical for every substep.
    ///
    /// Sparse brick activity and the statistics reduction do not depend on the
    /// substep, so one block serves the whole frame.
    fn write_frame_uniforms(&self) {
        let queue = self.queue();
        queue.write_buffer(&self.uniforms.sparse, 0, bytes_of(&self.sparse_uniform()));
        queue.write_buffer(&self.uniforms.stats, 0, bytes_of(&self.stats_uniform()));
    }

    /// Writes the uniform blocks of one substep into its own slot.
    ///
    /// `slot` must be smaller than `max_substeps`; the bind-group cache is
    /// sized to exactly that many slots.
    fn write_substep_uniforms(&self, desc: &SubstepDesc, slot: usize) {
        let queue = self.queue();
        let last_slot = usize::try_from(self.max_substeps)
            .unwrap_or(1)
            .saturating_sub(1);
        let offset = u64::try_from(slot.min(last_slot)).unwrap_or(0) * self.uniform_stride;
        queue.write_buffer(
            &self.uniforms.gas,
            offset,
            bytes_of(&self.gas_uniform(desc)),
        );
        if self.gas.pressure_iters > 0 {
            let warm_start = u32::from(self.pressure_initialized);
            queue.write_buffer(
                &self.uniforms.pressure_divergence,
                offset,
                bytes_of(&self.pressure_uniform(desc.dt, 0, warm_start)),
            );
            queue.write_buffer(
                &self.uniforms.pressure_red,
                offset,
                bytes_of(&self.pressure_uniform(desc.dt, 0, warm_start)),
            );
            queue.write_buffer(
                &self.uniforms.pressure_black,
                offset,
                bytes_of(&self.pressure_uniform(desc.dt, 1, warm_start)),
            );
        }
    }

    /// Builds the bind-group cache once, after a reset or a pool reallocation.
    fn ensure_binds(&mut self) {
        let stale = match self.binds.as_ref() {
            Some(binds) => binds.scal_front != usize::from(self.scal_front),
            None => true,
        };
        if stale {
            self.binds = Some(self.build_binds());
        }
    }

    /// Creates every bind group of the gas pipeline for the current buffers.
    fn build_binds(&self) -> GasBindings {
        create_gas_bindings(
            &self.ctx.device,
            &GasBindingContext {
                layouts: &self.layouts,
                uniforms: &self.uniforms,
                grid: &self.grid,
                sparse: &self.sparse,
                emitters: &self.emitters,
                collider_prims: &self.collider_prims,
                stride: self.uniform_stride,
                max_substeps: self.max_substeps,
                scal_front: usize::from(self.scal_front),
            },
        )
    }

    /// `GpuGasParams` for one substep (field order matches `gas_advect.wgsl`).
    fn gas_uniform(&self, desc: &SubstepDesc) -> GpuGasParams {
        let gas = &self.gas;
        let maccormack_blend = if gas.maccormack { 1.0 } else { 0.0 };
        GpuGasParams {
            grid_dims: [self.dims[0], self.dims[1], self.dims[2], self.emitter_count],
            domain_min_dx: [
                self.domain.domain_min[0],
                self.domain.domain_min[1],
                self.domain.domain_min[2],
                self.dx,
            ],
            gravity_dt: [
                self.domain.gravity[0],
                self.domain.gravity[1],
                self.domain.gravity[2],
                desc.dt,
            ],
            buoyancy_vort: [
                gas.buoyancy_alpha,
                gas.buoyancy_beta,
                gas.ambient_temp_k,
                gas.vorticity,
            ],
            dissipation: [
                gas.density_dissipation,
                gas.temp_cooling,
                gas.fuel_dissipation,
                gas.flame_dissipation,
            ],
            combustion: [
                gas.ignition_temp_k,
                gas.burn_rate,
                gas.heat_release_k,
                gas.soot_rate,
            ],
            expansion_wind: [
                gas.expansion_rate,
                self.domain.wind[0],
                self.domain.wind[1],
                self.domain.wind[2],
            ],
            radiative: [
                gas.radiative_cooling,
                gas.velocity_damping,
                maccormack_blend,
                desc.time_s,
            ],
            bounds_flags: [self.closed_mask, desc.frame, desc.substep, 0],
            sor_extra: [
                gas.sor_omega,
                self.domain.max_speed,
                self.inv_dx,
                self.collider_count as f32,
            ],
        }
    }

    /// `GpuPressureParams` for one substep (`mode = 1`: gas is all fluid).
    fn pressure_uniform(&self, dt: f32, parity: u32, warm_start: u32) -> GpuPressureParams {
        GpuPressureParams {
            grid_dims: [self.dims[0], self.dims[1], self.dims[2], 1],
            domain_dx: [self.dx, self.inv_dx, dt, GAS_REST_DENSITY_KG_M3],
            solver: [self.gas.sor_omega, self.domain.max_speed, 1.0, 0.0],
            flags: [self.open_mask, parity, warm_start, 0],
        }
    }

    /// `GpuColliderParams` for the analytic obstacle pass.
    ///
    /// `flags.x` is `preserve_base_sdf`: 1 unions the analytic primitives with
    /// the CPU-voxelized triangle-mesh band already in the obstacle buffers, 0
    /// overwrites them from the far field.
    fn collider_uniform(&self, prim_count: u32) -> GpuColliderParams {
        GpuColliderParams {
            grid_dims: [self.dims[0], self.dims[1], self.dims[2], prim_count],
            domain_min_dx: [
                self.domain.domain_min[0],
                self.domain.domain_min[1],
                self.domain.domain_min[2],
                self.dx,
            ],
            flags: [u32::from(self.cpu_band), 0, 0, 0],
        }
    }

    /// `GpuSparseParams` for the brick activity passes.
    ///
    /// `pool.y = 1` is the gas scalar stride in `vec4<f32>` units (one cell is
    /// one element) and `pool.w` is the density/fuel/flame cutoff as float bits.
    fn sparse_uniform(&self) -> GpuSparseParams {
        GpuSparseParams {
            grid_dims: [self.dims[0], self.dims[1], self.dims[2], 0],
            brick_dims: [
                self.brick_dims[0],
                self.brick_dims[1],
                self.brick_dims[2],
                BRICK_AXIS,
            ],
            pool: [self.max_active_bricks, 1, 0, GAS_ACTIVE_THRESHOLD.to_bits()],
            domain_min_inv_dx: [
                self.domain.domain_min[0],
                self.domain.domain_min[1],
                self.domain.domain_min[2],
                self.inv_dx,
            ],
        }
    }

    /// `GpuStatsParams` for the private max-temperature reduction.
    fn stats_uniform(&self) -> GpuStatsParams {
        GpuStatsParams {
            grid_dims: [self.dims[0], self.dims[1], self.dims[2], self.cells],
        }
    }

    /// Uploads the packed emitters, growing the buffer only when needed.
    fn write_emitters(&mut self, packed: &[GpuGasEmitter]) -> FluidResult<()> {
        let needed = packed.len().max(1);
        if needed > self.emitter_capacity as usize {
            let capacity = needed.next_power_of_two();
            self.emitters = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ba-fluid-gpu gas emitters"),
                size: u64::try_from(capacity * size_of::<GpuGasEmitter>()).unwrap_or(u64::MAX),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.emitter_capacity = capacity as u32;
            // The cached bind groups still name the previous buffer.
            self.binds = None;
        }
        if packed.is_empty() {
            self.queue()
                .write_buffer(&self.emitters, 0, cast_slice(&[GpuGasEmitter::default()]));
        } else {
            self.queue()
                .write_buffer(&self.emitters, 0, cast_slice(packed));
        }
        self.emitter_count = packed.len() as u32;
        Ok(())
    }

    /// Encodes every substep of one frame into `encoder`.
    ///
    /// Pass order is the contract of this solver:
    /// `(colliders) -> emit/forces -> vorticity -> divergence -> red/black SOR ->
    /// subtract gradient -> advect -> sparse brick update -> (statistics)`.
    ///
    /// Each substep keeps one single [`wgpu::ComputePass`] open for all of its
    /// dispatches and reads only the bind groups cached for its own uniform slot
    /// and velocity parity. wgpu emits the memory barriers between consecutive
    /// dispatches of a pass (usage scopes are per dispatch), so the pipeline
    /// stays strictly ordered while the host pays for one pass object per
    /// substep instead of one per dispatch.
    fn encode_frame(&self, encoder: &mut wgpu::CommandEncoder, binds: &GasBindings, substeps: u32) {
        let cells = (self.dispatch.0, self.dispatch.1, 1);
        let aux = (self.aux_dispatch.0, self.aux_dispatch.1, 1);
        let bricks = (self.brick_dispatch.0, self.brick_dispatch.1, 1);
        let slots = binds.emit.len();
        let mut vel_front = usize::from(self.vel_front);

        for substep in 0..substeps {
            // The frame never asks for more substeps than the bind cache holds.
            let slot = usize::try_from(substep)
                .unwrap_or(usize::MAX)
                .min(slots.saturating_sub(1));
            if self.animated
                && let Some(band) = &self.mesh_band
            {
                encoder.copy_buffer_to_buffer(&band[0], 0, &self.grid.obs_sdf, 0, band[0].size());
                encoder.copy_buffer_to_buffer(&band[1], 0, &self.grid.obs_vel, 0, band[1].size());
            }
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ba-fluid-gpu gas substep"),
                timestamp_writes: None,
            });

            // Static obstacles are voxelized once per frame; animated ones
            // before every substep, using that substep's collider uniform slot.
            if self.animated || (substep == 0 && self.colliders_dirty) {
                pass_dispatch(
                    &mut pass,
                    &self.pipelines.collider_voxelize,
                    &binds.collider[slot],
                    self.lattice_dispatch,
                );
            }

            // 1) Emission, combustion, buoyancy, wind, damping, boundary clamps.
            pass_dispatch(
                &mut pass,
                &self.pipelines.emit,
                &binds.emit[slot][vel_front],
                cells,
            );

            // 2) Vorticity confinement, back into the front velocity buffer.
            pass_dispatch(
                &mut pass,
                &self.pipelines.vorticity,
                &binds.vorticity[slot][vel_front],
                cells,
            );

            // 3) Projection: divergence, Red-Black SOR, gradient subtraction.
            if self.gas.pressure_iters > 0 {
                pass_dispatch(
                    &mut pass,
                    &self.pipelines.divergence,
                    &binds.divergence[slot][vel_front],
                    cells,
                );
                for _ in 0..self.gas.pressure_iters {
                    pass_dispatch(
                        &mut pass,
                        &self.pipelines.sor_red,
                        &binds.sor_red[slot][vel_front],
                        cells,
                    );
                    pass_dispatch(
                        &mut pass,
                        &self.pipelines.sor_black,
                        &binds.sor_black[slot][vel_front],
                        cells,
                    );
                }
                // `subtract_pressure_gradient` ignores `flags.z` (the warm-start
                // flag), so it reuses the divergence bind group unchanged.
                pass_dispatch(
                    &mut pass,
                    &self.pipelines.subtract_gradient,
                    &binds.divergence[slot][vel_front],
                    cells,
                );
            }

            // 4) MacCormack/BFECC (or first-order) advection of velocity + scalars.
            let advect_pipeline = if self.gas.maccormack {
                &self.pipelines.advect_maccormack
            } else {
                &self.pipelines.advect_forward
            };
            pass_dispatch(
                &mut pass,
                advect_pipeline,
                &binds.advect[slot][vel_front],
                cells,
            );

            // The dense solver never reads export membership. Only
            // publish the final scalar state, including its overflow bit.
            if substep + 1 == substeps {
                pass_dispatch(
                    &mut pass,
                    &self.pipelines.sparse_clear,
                    &binds.sparse,
                    bricks,
                );
                pass_dispatch(&mut pass, &self.pipelines.sparse_mark, &binds.sparse, aux);
                pass_dispatch(
                    &mut pass,
                    &self.pipelines.sparse_compact,
                    &binds.sparse,
                    bricks,
                );
                pass_dispatch(
                    &mut pass,
                    &self.pipelines.sparse_write_args,
                    &binds.sparse,
                    (1, 1, 1),
                );

                // 6) Frame statistics (last substep only).
                pass_dispatch(&mut pass, &self.pipelines.reduce_stats, &binds.stats, aux);
            }

            // A substep always writes the buffer it did not read.
            vel_front ^= 1;
        }
    }

    /// Extracts the current gas state as sparse bricks.
    ///
    /// Only bricks that still pass `threshold` on density, flame, or
    /// [`GAS_HOT_TEMP_K`] on temperature are returned, which is the same test
    /// `mark_gas_bricks` uses, so an extracted frame and the GPU active set
    /// agree. `total_density` integrates the density of *every* active brick
    /// before filtering, so it is the mass proxy of the whole plume.
    ///
    /// # Errors
    ///
    /// * [`FluidError::InvalidConfig`] for a non-finite or negative `threshold`.
    /// * [`FluidError::BufferOverflow`] when the gathered brick payload exceeds
    ///   the adapter's storage-buffer binding / buffer size, or when the sparse
    ///   pool overflowed (`counters[5] & 4`) and the active set is therefore
    ///   incomplete.
    /// * [`FluidError::GpuExecution`] if the gather dispatch, the device poll or
    ///   any read-back fails.
    pub fn extract_volume_frame(&self, frame: u32, threshold: f32) -> FluidResult<GasVolumeFrame> {
        if !threshold.is_finite() || threshold < 0.0 {
            return Err(FluidError::InvalidConfig(format!(
                "extract threshold {threshold} must be finite and >= 0"
            )));
        }
        let counters = self.read_counters()?;
        if counters.overflow_flags & COUNTER_OVERFLOW_ACTIVE_BRICKS != 0 {
            // The sparse pool filled up, so bricks past `max_active_bricks` were
            // never registered and cannot be gathered: exporting now would write
            // a silently truncated volume.
            return Err(FluidError::BufferOverflow {
                kind: "gas sparse bricks",
                needed: u64::from(self.max_active_bricks).saturating_add(1),
                capacity: u64::from(self.max_active_bricks),
            });
        }
        let active = counters.active_brick_count.min(self.max_active_bricks) as usize;
        let mut volume = GasVolumeFrame {
            frame,
            resolution: self.dims,
            domain_min: self.domain.domain_min,
            voxel_size: self.dx,
            active_bricks: Vec::new(),
            total_density: 0.0,
            max_temp_k: self.gas.ambient_temp_k,
            step_ms: self.last_step_ms,
        };
        if active == 0 {
            return Ok(volume);
        }

        let brick_voxels = BRICK_VOXELS as usize;
        let voxels = active.checked_mul(brick_voxels).ok_or_else(|| {
            FluidError::InvalidConfig(format!(
                "{active} active bricks overflow the host voxel count"
            ))
        })?;
        let field_bytes = u64::try_from(voxels)
            .ok()
            .and_then(|count| count.checked_mul(16))
            .ok_or_else(|| {
                FluidError::InvalidConfig(format!(
                    "a {voxels}-voxel gather does not fit a 64-bit buffer size"
                ))
            })?;
        // The gather writes a *padded* brick-major field: `active * 8^3`
        // `vec4<f32>`, not the real grid, so it can exceed the pool that
        // `new()` checked. Validate both adapter limits before allocating so a
        // huge active set reports BufferOverflow instead of panicking inside
        // `create_buffer`.
        let binding_limit = self.ctx.summary.max_storage_buffer_binding_size;
        if field_bytes > binding_limit {
            return Err(FluidError::BufferOverflow {
                kind: "gas gather field",
                needed: field_bytes,
                capacity: binding_limit,
            });
        }
        let buffer_limit = self.ctx.summary.max_buffer_size;
        if field_bytes > buffer_limit {
            return Err(FluidError::BufferOverflow {
                kind: "gas gather field",
                needed: field_bytes,
                capacity: buffer_limit,
            });
        }

        let device = &self.ctx.device;
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let scalars_out = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ba-fluid-gpu gas gather scalars"),
            size: field_bytes,
            usage,
            mapped_at_creation: false,
        });
        let velocity_out = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ba-fluid-gpu gas gather velocity"),
            size: field_bytes,
            usage,
            mapped_at_creation: false,
        });
        let params = GpuExtractParams {
            grid_dims: [
                self.dims[0],
                self.dims[1],
                self.dims[2],
                u32::try_from(active).unwrap_or(u32::MAX),
            ],
        };
        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ba-fluid-gpu gas gather params"),
            contents: bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bind = self.bind_group(
            "ba-fluid-gpu gas gather",
            &self.layouts.extract,
            &[
                buffer_binding(0, &params_buffer),
                buffer_binding(1, &self.grid.scalars[usize::from(self.scal_front)]),
                buffer_binding(2, &self.grid.vel[usize::from(self.vel_front)]),
                buffer_binding(3, &self.sparse.active_bricks),
                buffer_binding(4, &scalars_out),
                buffer_binding(5, &velocity_out),
            ],
        );
        let groups = split_dispatch(
            u64::try_from(voxels).unwrap_or(u64::MAX),
            self.max_workgroups,
            GRID_WORKGROUP_SIZE,
        )?;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ba-fluid-gpu gas gather"),
        });
        dispatch(
            &mut encoder,
            "gas gather bricks",
            &self.pipelines.gather_bricks,
            &bind,
            (groups.0, groups.1, 1),
        );
        self.queue().submit(Some(encoder.finish()));

        let keys = self
            .ctx
            .read_buffer_typed::<u32>(&self.sparse.active_bricks, active)?;
        let scalars = self
            .ctx
            .read_buffer_typed::<[f32; 4]>(&scalars_out, voxels)?;
        let velocities = self
            .ctx
            .read_buffer_typed::<[f32; 4]>(&velocity_out, voxels)?;
        if keys.len() != active || scalars.len() != voxels || velocities.len() != voxels {
            return Err(FluidError::GpuExecution(format!(
                "gas gather read-back returned {} keys / {} scalars / {} velocities, expected {active} / {voxels} / {voxels}",
                keys.len(),
                scalars.len(),
                velocities.len()
            )));
        }

        let ambient = self.gas.ambient_temp_k;
        let cell_volume = f64::from(self.dx).powi(3);
        let mut total_density = 0.0f64;
        let mut max_temp_k = ambient;
        let mut bricks = Vec::new();
        for (index, key) in keys.iter().enumerate() {
            let coord = [key & 1023, (key >> 10) & 1023, key >> 20];
            let start = index * brick_voxels;
            let mut brick = GasBrickData::new(coord, ambient);
            for voxel in 0..brick_voxels {
                let scalar = scalars[start + voxel];
                let velocity = velocities[start + voxel];
                brick.density[voxel] = scalar[0].max(0.0);
                brick.temperature[voxel] = scalar[1].clamp(ambient, MAX_TEMP_K);
                brick.flame[voxel] = scalar[3].clamp(0.0, 4.0);
                brick.velocity[voxel] = [velocity[0], velocity[1], velocity[2]];
            }
            for density in &brick.density {
                total_density += f64::from(*density) * cell_volume;
            }
            max_temp_k = max_temp_k.max(brick.max_temperature());
            if brick_is_hot(&brick, threshold) {
                bricks.push(brick);
            }
        }

        volume.active_bricks = bricks;
        volume.total_density = total_density;
        volume.max_temp_k = max_temp_k;
        Ok(volume)
    }
}
/// Rejects an adapter that cannot bind the pipeline's widest storage-block set.
///
/// The widest bind-group layout of the gas pipeline is `gas_advect.wgsl`
/// (bindings 1..=7, seven storage buffers). Downlevel devices expose as few as
/// four, which would otherwise surface as an opaque pipeline-validation panic
/// deep inside `wgpu`.
fn check_storage_buffers(ctx: &GpuContext) -> FluidResult<()> {
    let available = ctx.summary.max_storage_buffers;
    if available < MIN_STORAGE_BUFFERS {
        return Err(FluidError::GpuUnavailable(format!(
            "the gas solver needs {MIN_STORAGE_BUFFERS} storage buffers per shader stage but \
             adapter '{}' only exposes {available}",
            ctx.summary.name
        )));
    }
    Ok(())
}

/// Splits `items` flat invocations into the `(x, y)` workgroup counts a
/// `WG_SIZE`-wide shader's `idx = gid.x + gid.y * (nwg.x * WG_SIZE)` convention
/// can address.
///
/// A dispatch of `(gx, gy)` reaches `workgroup * (gx + gy - 1)` consecutive
/// items because consecutive `y` rows overlap by `workgroup * (gx - 1)`
/// invocations. The helper picks the smallest `gx` that keeps `gy` legal, and
/// rejects item counts the adapter cannot address instead of truncating the
/// pass. `workgroup` is [`GAS_WORKGROUP_SIZE`] for the advect / pressure passes
/// and [`GRID_WORKGROUP_SIZE`] for every other kernel.
fn split_dispatch(items: u64, max_workgroups: u32, workgroup: u32) -> FluidResult<(u32, u32)> {
    let workgroup = u64::from(workgroup.max(1));
    let max = u64::from(max_workgroups.max(1));
    let groups = items.div_ceil(workgroup).max(1);
    if groups <= max {
        return Ok((groups as u32, 1));
    }
    let y = groups.div_ceil(max);
    if y > max {
        return Err(FluidError::InvalidConfig(format!(
            "{items} items need {groups} workgroups, exceeding 2D dispatch capacity ({max}x{max})"
        )));
    }
    let x = groups.div_ceil(y);
    Ok((x as u32, y as u32))
}

/// Boundary bits of `gas_advect.wgsl` (wall clamps) and `pressure_solve.wgsl`
/// (open faces).
///
/// Both shaders test one bit per *face*:
///
/// * the returned `closed` mask (`BoundaryMask::to_bitmask`, set bit = the face
///   is a wall) is bit0 = x-, bit1 = x+, bit2 = y-, bit3 = y+, bit4 = z-,
///   bit5 = z+ and is what `gas_advect.wgsl` clamps;
/// * the returned `open` mask is the same six faces for `pressure_solve.wgsl`
///   with a set bit meaning "open", in the liquid pressure layout
///   (bit0 = x-, bit1 = y-, bit2 = z-, bit3 = x+, bit4 = y+, bit5 = z+).
///
/// Collapsing an axis to one bit ("closed when *either* face is closed") turned
/// `BoundaryMask::open_top()` into a fully sealed box: the ceiling was clamped
/// exactly like the floor. Keeping the six faces independent lets an open top
/// vent while the floor stays solid.
fn boundary_masks(boundaries: BoundaryMask) -> (u32, u32) {
    let closed = boundaries.to_bitmask();

    let mut open = 0u32;
    if !boundaries.x_min_closed {
        open |= 1 << 0;
    }
    if !boundaries.y_min_closed {
        open |= 1 << 1;
    }
    if !boundaries.z_min_closed {
        open |= 1 << 2;
    }
    if !boundaries.x_max_closed {
        open |= 1 << 3;
    }
    if !boundaries.y_max_closed {
        open |= 1 << 4;
    }
    if !boundaries.z_max_closed {
        open |= 1 << 5;
    }
    (closed, open)
}

/// FNV-1a over `bytes`, continuing from `hash`.
fn fnv_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Structural fingerprint of a collider set.
///
/// Analytic primitives are hashed as their exact GPU layout (which already
/// carries their linear/angular velocity). Triangle meshes produce no primitive,
/// so their vertex positions **and** triangle indices are hashed, and the
/// rigid-body velocities of every collider are mixed in as well: a rotating or
/// sliding mesh bakes a different surface velocity into `grid_obs_vel`, so a
/// velocity-only edit must not reuse the previous voxelized band. Keyframe
/// trajectories, sticky flags and wall overrides are part of the fingerprint so
/// editing a path or switching animated/static uploads cannot reuse stale
/// collider state. Meshes therefore cost `O(V + T)` per frame, which is
/// negligible next to the voxelization they trigger.
fn collider_signature(colliders: &[Collider]) -> u64 {
    let mut hash = FNV_OFFSET;
    for collider in colliders {
        hash = fnv_bytes(hash, collider.id.as_bytes());
        hash = fnv_bytes(
            hash,
            &[u8::from(collider.enabled), u8::from(collider.sticky)],
        );
        match collider.pivot {
            Some(pivot) => {
                hash = fnv_bytes(hash, &[1]);
                hash = fnv_bytes(hash, cast_slice(&pivot));
            }
            None => hash = fnv_bytes(hash, &[0]),
        }
        for v in [collider.adhesion_override, collider.friction_override] {
            hash = fnv_bytes(hash, &v.unwrap_or(-1.0).to_le_bytes());
        }
        for key in &collider.keyframes {
            hash = fnv_bytes(hash, &key.frame.to_le_bytes());
            hash = fnv_bytes(hash, cast_slice(&key.translation));
            hash = fnv_bytes(hash, cast_slice(&key.rotation));
        }
        for component in collider.linear_velocity {
            hash = fnv_bytes(hash, &component.to_le_bytes());
        }
        for component in collider.angular_velocity {
            hash = fnv_bytes(hash, &component.to_le_bytes());
        }
        if let Some(prim) = collider.to_gpu_prim() {
            hash = fnv_bytes(hash, cast_slice(&[prim]));
        }
        if let ColliderShape::TriangleMesh(mesh) = &collider.shape {
            hash = fnv_bytes(hash, &(mesh.vertices.len() as u64).to_le_bytes());
            hash = fnv_bytes(hash, &(mesh.triangles.len() as u64).to_le_bytes());
            for vertex in &mesh.vertices {
                for component in vertex {
                    hash = fnv_bytes(hash, &component.to_le_bytes());
                }
            }
            for triangle in &mesh.triangles {
                for index in triangle {
                    hash = fnv_bytes(hash, &index.to_le_bytes());
                }
            }
        }
    }
    hash
}

/// Validates `colliders` and packs the analytic ones into their GPU layout.
///
/// Disabled colliders and triangle meshes produce no primitive: meshes travel
/// through the CPU narrow-band voxelizer instead, and the analytic pass unions
/// the two fields with `preserve_base_sdf = 1`.
fn pack_colliders(colliders: &[Collider]) -> FluidResult<Vec<GpuColliderPrim>> {
    let mut prims = Vec::new();
    for collider in colliders {
        collider.validate()?;
        if collider.keyed_mesh().is_some() {
            return Err(FluidError::InvalidConfig(
                "animated colliders require mode: liquid".into(),
            ));
        }
        if let Some(prim) = collider.to_gpu_prim() {
            prims.push(prim);
        }
    }
    if prims.len() > MAX_GAS_COLLIDERS {
        return Err(FluidError::InvalidConfig(format!(
            "{} analytic colliders exceed the {MAX_GAS_COLLIDERS}-primitive capacity",
            prims.len()
        )));
    }
    Ok(prims)
}

/// Packs one slice of primitives per substep for an animated collider set.
///
/// Upload-time validation ([`pack_colliders`]) owns [`Collider::validate`], so
/// this per-frame path only samples the keyed poses. Each primitive is sampled
/// at the **end** of its substep, matching the liquid solver and the pressure
/// boundary the gas step uses alongside it. The returned vector is contiguous:
/// substep `s` owns `[s * per_substep .. (s + 1) * per_substep]` where
/// `per_substep` is the number of enabled analytic primitives.
fn pack_animated_colliders(
    colliders: &[Collider],
    frame: u32,
    substeps: u32,
    frame_dt: f32,
) -> FluidResult<Vec<GpuColliderPrim>> {
    let per_substep = colliders
        .iter()
        .filter(|c| c.enabled && c.shape.is_analytic())
        .count();
    let total = per_substep.saturating_mul(substeps as usize);
    if total > MAX_GAS_ANIMATED_COLLIDERS {
        return Err(FluidError::InvalidConfig(format!(
            "animated gas colliders require {total} substep primitives (limit {MAX_GAS_ANIMATED_COLLIDERS})"
        )));
    }
    let mut prims = Vec::with_capacity(total);
    for substep in 0..substeps {
        let end = f64::from(frame) + f64::from(substep + 1) / f64::from(substeps);
        let start = prims.len();
        prims.extend(
            colliders
                .iter()
                .filter_map(|c| c.primitive_at(end, frame_dt)),
        );
        let packed = prims.len() - start;
        if packed != per_substep {
            return Err(FluidError::InvalidState(format!(
                "animated gas colliders packed {packed} primitives at substep {substep}, expected {per_substep}"
            )));
        }
    }
    Ok(prims)
}

/// Validates `emitters` and packs the ones injecting on `frame`.
fn pack_emitters(
    emitters: &[GasEmitter],
    frame: u32,
    seed: u64,
) -> FluidResult<Vec<GpuGasEmitter>> {
    let seed_base = (seed & 0xffff_ffff) as u32;
    let mut packed = Vec::new();
    for (index, emitter) in emitters.iter().enumerate() {
        emitter.validate()?;
        if !emitter.is_active(frame) {
            continue;
        }
        let per_emitter = seed_base ^ (index as u32).wrapping_mul(0x9e37_79b9);
        packed.push(emitter.to_gpu(frame, per_emitter));
    }
    if packed.len() > MAX_GAS_EMITTERS {
        return Err(FluidError::InvalidConfig(format!(
            "{} active gas emitters exceed the {MAX_GAS_EMITTERS}-emitter capacity",
            packed.len()
        )));
    }
    Ok(packed)
}

/// True when a brick still carries smoke, fire or heat.
fn brick_is_hot(brick: &GasBrickData, threshold: f32) -> bool {
    brick.density.iter().any(|density| *density >= threshold)
        || brick.flame.iter().any(|flame| *flame >= threshold)
        || brick
            .temperature
            .iter()
            .any(|temperature| *temperature >= GAS_HOT_TEMP_K)
}

/// Bind-group entry for a uniform buffer.
fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Bind-group entry for a storage buffer.
fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Bind-group entry for the whole of `buffer` at offset zero.
fn buffer_binding(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer,
            offset: 0,
            size: None,
        }),
    }
}

/// Bind-group entry for one exact-size uniform slot.
fn uniform_binding(
    binding: u32,
    buffer: &wgpu::Buffer,
    offset: u64,
    size: u64,
) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer,
            offset,
            size: NonZeroU64::new(size),
        }),
    }
}

/// Creates one bind group; `entries` must match the shader's binding list.
fn create_bind(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    entries: &[wgpu::BindGroupEntry<'_>],
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries,
    })
}

/// Byte stride between two uniform slots of one slab.
///
/// Uniform offsets bound to a bind group must be a multiple of the adapter's
/// `min_uniform_buffer_offset_alignment` (256 bytes on every desktop backend),
/// so the stride is at least 256 bytes and always a whole multiple of that
/// alignment.
fn uniform_slot_stride(limits: &wgpu::Limits) -> u64 {
    let align = u64::from(limits.min_uniform_buffer_offset_alignment.max(1));
    256u64.max(align).div_ceil(align) * align
}

/// Encodes one standalone compute pass: pipeline, bind group and dispatch.
///
/// Only the one-shot passes outside [`GpuGasSolver::step_frame`] (the reset far
/// field and the brick gather) use this; a frame keeps one pass open per
/// substep and calls [`pass_dispatch`] instead.
fn dispatch(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    pipeline: &wgpu::ComputePipeline,
    bind_group: &wgpu::BindGroup,
    groups: (u32, u32, u32),
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: None,
    });
    pass_dispatch(&mut pass, pipeline, bind_group, groups);
}

/// Dispatches one pass into an already open compute pass.
///
/// Keeping the pass open across a substep's dispatches lets the driver record
/// one pass object per substep instead of one per dispatch; wgpu still inserts
/// the memory barriers between them because compute usage scopes are per
/// dispatch.
fn pass_dispatch(
    pass: &mut wgpu::ComputePass<'_>,
    pipeline: &wgpu::ComputePipeline,
    bind_group: &wgpu::BindGroup,
    groups: (u32, u32, u32),
) {
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.dispatch_workgroups(groups.0, groups.1, groups.2);
}

/// Single-group pipeline layout for one bind-group layout.
fn pipeline_layout(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
) -> wgpu::PipelineLayout {
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    })
}

/// Compiles one WGSL source, reporting a device validation error as data.
fn compile_module(ctx: &GpuContext, label: &str, wgsl: &str) -> FluidResult<wgpu::ShaderModule> {
    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = ctx.create_shader(label, wgsl);
    if let Some(error) = pollster::block_on(scope.pop()) {
        return Err(FluidError::GpuExecution(format!(
            "shader {label} failed to compile: {error}"
        )));
    }
    Ok(module)
}

/// Creates the compute pipeline for one entry point of `module`.
fn build_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry: &str,
) -> FluidResult<wgpu::ComputePipeline> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    if let Some(error) = pollster::block_on(scope.pop()) {
        return Err(FluidError::GpuExecution(format!(
            "pipeline {label} (entry point {entry}) was rejected: {error}"
        )));
    }
    Ok(pipeline)
}

/// Bind-group layouts of every pass, matching the shader binding lists one to
/// one.
fn create_layouts(device: &wgpu::Device) -> GasLayouts {
    let gas = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ba-fluid-gpu gas advect layout"),
        entries: &[
            uniform_entry(0),
            storage_entry(1, true),
            storage_entry(2, false),
            storage_entry(3, true),
            storage_entry(4, false),
            storage_entry(5, true),
            storage_entry(6, true),
            storage_entry(7, false),
        ],
    });
    let pressure = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ba-fluid-gpu gas pressure layout"),
        entries: &[
            uniform_entry(0),
            storage_entry(1, false),
            storage_entry(2, false),
            storage_entry(3, false),
            storage_entry(4, true),
            storage_entry(5, true),
            storage_entry(6, true),
        ],
    });
    let collider = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ba-fluid-gpu gas collider layout"),
        entries: &[
            uniform_entry(0),
            storage_entry(1, true),
            storage_entry(2, false),
            storage_entry(3, false),
        ],
    });
    let sparse = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ba-fluid-gpu gas sparse layout"),
        entries: &[
            uniform_entry(0),
            storage_entry(1, true),
            storage_entry(2, false),
            storage_entry(3, false),
            storage_entry(4, false),
            storage_entry(5, false),
            storage_entry(6, false),
        ],
    });
    let extract = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ba-fluid-gpu gas gather layout"),
        entries: &[
            uniform_entry(0),
            storage_entry(1, true),
            storage_entry(2, true),
            storage_entry(3, true),
            storage_entry(4, false),
            storage_entry(5, false),
        ],
    });
    let stats = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ba-fluid-gpu gas statistics layout"),
        entries: &[
            uniform_entry(0),
            storage_entry(1, true),
            storage_entry(2, false),
        ],
    });
    GasLayouts {
        gas,
        pressure,
        collider,
        sparse,
        extract,
        stats,
    }
}

/// Compiles every shader and builds every compute pipeline.
fn create_pipelines(
    device: &wgpu::Device,
    ctx: &GpuContext,
    layouts: &GasLayouts,
) -> FluidResult<GasPipelines> {
    let gas_module = compile_module(ctx, "gas_advect", crate::shaders::GAS_ADVECT)?;
    let pressure_module = compile_module(ctx, "pressure_solve", crate::shaders::PRESSURE_SOLVE)?;
    let collider_module = compile_module(ctx, "collider_sdf", crate::shaders::COLLIDER_SDF)?;
    let sparse_module = compile_module(ctx, "sparse_bricks", crate::shaders::SPARSE_BRICKS)?;
    let gather_module = compile_module(ctx, "gas_brick_gather", GATHER_WGSL)?;
    let stats_module = compile_module(ctx, "gas_frame_statistics", STATS_WGSL)?;

    let gas_layout = pipeline_layout(device, "ba-fluid-gpu gas advect", &layouts.gas);
    let pressure_layout = pipeline_layout(device, "ba-fluid-gpu gas pressure", &layouts.pressure);
    let collider_layout = pipeline_layout(device, "ba-fluid-gpu gas collider", &layouts.collider);
    let sparse_layout = pipeline_layout(device, "ba-fluid-gpu gas sparse", &layouts.sparse);
    let gather_layout = pipeline_layout(device, "ba-fluid-gpu gas gather", &layouts.extract);
    let stats_layout = pipeline_layout(device, "ba-fluid-gpu gas statistics", &layouts.stats);

    Ok(GasPipelines {
        emit: build_pipeline(
            device,
            "gas-emit-and-forces",
            &gas_layout,
            &gas_module,
            "gas_emit_and_forces",
        )?,
        vorticity: build_pipeline(
            device,
            "gas-vorticity",
            &gas_layout,
            &gas_module,
            "gas_vorticity",
        )?,
        advect_forward: build_pipeline(
            device,
            "gas-advect-forward",
            &gas_layout,
            &gas_module,
            "gas_advect_forward",
        )?,
        advect_maccormack: build_pipeline(
            device,
            "gas-advect-maccormack",
            &gas_layout,
            &gas_module,
            "gas_advect_maccormack",
        )?,
        divergence: build_pipeline(
            device,
            "gas-compute-divergence",
            &pressure_layout,
            &pressure_module,
            "compute_divergence",
        )?,
        sor_red: build_pipeline(
            device,
            "gas-pressure-sor-red",
            &pressure_layout,
            &pressure_module,
            "pressure_sor_red",
        )?,
        sor_black: build_pipeline(
            device,
            "gas-pressure-sor-black",
            &pressure_layout,
            &pressure_module,
            "pressure_sor_black",
        )?,
        subtract_gradient: build_pipeline(
            device,
            "gas-subtract-pressure-gradient",
            &pressure_layout,
            &pressure_module,
            "subtract_pressure_gradient",
        )?,
        collider_voxelize: build_pipeline(
            device,
            "gas-voxelize-colliders",
            &collider_layout,
            &collider_module,
            "voxelize_colliders",
        )?,
        sparse_clear: build_pipeline(
            device,
            "gas-clear-bricks",
            &sparse_layout,
            &sparse_module,
            "clear_bricks",
        )?,
        sparse_mark: build_pipeline(
            device,
            "gas-mark-bricks",
            &sparse_layout,
            &sparse_module,
            "mark_gas_bricks",
        )?,
        sparse_compact: build_pipeline(
            device,
            "gas-compact-bricks",
            &sparse_layout,
            &sparse_module,
            "compact_bricks",
        )?,
        sparse_write_args: build_pipeline(
            device,
            "gas-write-dispatch-args",
            &sparse_layout,
            &sparse_module,
            "write_dispatch_args",
        )?,
        reduce_stats: build_pipeline(
            device,
            "gas-reduce-max-temperature",
            &stats_layout,
            &stats_module,
            "reduce_max_temperature",
        )?,
        gather_bricks: build_pipeline(
            device,
            "gas-gather-bricks",
            &gather_layout,
            &gather_module,
            "gather_bricks",
        )?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collider::ColliderKeyframe;

    fn sphere_collider(center: [f32; 3]) -> Collider {
        Collider {
            id: "obstacle".to_string(),
            shape: ColliderShape::Sphere {
                center,
                radius: 0.25,
            },
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            keyframes: Vec::new(),
            pivot: None,
            sticky: false,
            friction_override: None,
            adhesion_override: None,
            enabled: true,
        }
    }

    #[test]
    fn brick_voxel_layout_is_x_fastest() {
        assert_eq!(GasBrickData::voxel_index(0, 0, 0), 0);
        assert_eq!(GasBrickData::voxel_index(7, 0, 0), 7);
        assert_eq!(GasBrickData::voxel_index(0, 1, 0), 8);
        assert_eq!(GasBrickData::voxel_index(0, 0, 1), 64);
        assert_eq!(GasBrickData::voxel_index(7, 7, 7), 511);
        assert_eq!(BRICK_VOXELS as usize, 512);
    }

    #[test]
    fn new_brick_starts_at_ambient() {
        let brick = GasBrickData::new([1, 2, 3], 300.0);
        assert_eq!(brick.brick_coord, [1, 2, 3]);
        assert_eq!(brick.density.len(), 512);
        assert_eq!(brick.temperature.len(), 512);
        assert_eq!(brick.flame.len(), 512);
        assert_eq!(brick.velocity.len(), 512);
        assert_eq!(brick.max_density(), 0.0);
        assert_eq!(brick.max_temperature(), 300.0);
        assert!(!brick_is_hot(&brick, GAS_ACTIVE_THRESHOLD));
    }

    #[test]
    fn hot_brick_detection_uses_all_three_channels() {
        let ambient = 300.0;
        let mut sooty = GasBrickData::new([0, 0, 0], ambient);
        sooty.density[17] = 0.5;
        assert!(brick_is_hot(&sooty, 0.01));

        let mut burning = GasBrickData::new([0, 0, 0], ambient);
        burning.flame[3] = 1.0;
        assert!(brick_is_hot(&burning, 0.01));

        let mut hot = GasBrickData::new([0, 0, 0], ambient);
        hot.temperature[9] = GAS_HOT_TEMP_K + 1.0;
        assert!(brick_is_hot(&hot, 0.01));

        let cold = GasBrickData::new([0, 0, 0], ambient);
        assert!(!brick_is_hot(&cold, 0.01));
    }

    #[test]
    fn dispatch_split_covers_every_item() {
        for max in [1u32, 3, 7, 65_535] {
            for items in [0u64, 1, 63, 64, 65, 4_096, 1 << 20] {
                for workgroup in [GAS_WORKGROUP_SIZE, GRID_WORKGROUP_SIZE] {
                    let Ok((x, y)) = split_dispatch(items, max, workgroup) else {
                        continue;
                    };
                    assert!(x >= 1 && y >= 1);
                    assert!(x <= max && y <= max, "dispatch {x}x{y} exceeds {max}");
                    let reached = u64::from(workgroup) * u64::from(x) * u64::from(y);
                    assert!(reached >= items, "{items} items not covered by {x}x{y}");
                }
            }
        }
    }

    #[test]
    fn dispatch_split_rejects_unaddressable_grids() {
        let error = split_dispatch(1 << 40, 65_535, GRID_WORKGROUP_SIZE).expect_err("must reject");
        assert!(matches!(error, FluidError::InvalidConfig(_)));
        let (x, y) = split_dispatch(134_217_728, 65_535, GRID_WORKGROUP_SIZE)
            .expect("512^3 grid must fit 2D dispatch");
        assert!(x <= 65_535 && y <= 65_535);
        assert!(u64::from(x) * u64::from(y) * 64 >= 134_217_728);
        // The 128-wide gas passes need half the workgroups of the 64-wide ones.
        let (gx, gy) = split_dispatch(134_217_728, 65_535, GAS_WORKGROUP_SIZE)
            .expect("512^3 grid must fit 2D dispatch");
        assert!(gx * gy * GAS_WORKGROUP_SIZE >= 134_217_728);
        assert!(gx <= x && gy <= y);
    }

    #[test]
    fn boundary_masks_map_to_shader_bits() {
        let (closed, open) = boundary_masks(BoundaryMask::all_closed());
        assert_eq!(closed, 0b11_1111);
        assert_eq!(open, 0);

        // An open ceiling must leave the floor (bit4) and every side closed.
        let (closed, open) = boundary_masks(BoundaryMask::open_top());
        assert_eq!(closed, 0b01_1111);
        assert_eq!(open, 1 << 5);

        let (closed, open) = boundary_masks(BoundaryMask::open_sides_and_top());
        assert_eq!(closed, 1 << 4);
        // Every side and the top are open: x_min, x_max, y_min, y_max, z_max.
        assert_eq!(open, (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4) | (1 << 5));
    }

    #[test]
    fn collider_signature_tracks_geometry() {
        let a = sphere_collider([0.0, 0.0, 0.0]);
        let b = sphere_collider([0.0, 0.5, 0.0]);
        let single = std::slice::from_ref(&a);
        assert_eq!(collider_signature(single), collider_signature(single));
        assert_ne!(
            collider_signature(single),
            collider_signature(std::slice::from_ref(&b))
        );
        assert_ne!(collider_signature(single), collider_signature(&[]));
    }

    #[test]
    fn collider_signature_tracks_keyframes_and_wall_material() {
        let mut a = sphere_collider([0.0, 0.0, 0.0]);
        a.keyframes = vec![
            ColliderKeyframe {
                frame: 0,
                translation: [0.0, 0.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
            },
            ColliderKeyframe {
                frame: 10,
                translation: [1.0, 0.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
            },
        ];
        let base = collider_signature(std::slice::from_ref(&a));
        let mut moved = a.clone();
        moved.keyframes[1].translation[0] = 2.0;
        assert_ne!(base, collider_signature(&[moved]));

        let mut sticky = a.clone();
        sticky.sticky = true;
        assert_ne!(base, collider_signature(&[sticky]));

        let mut pivoted = a.clone();
        pivoted.pivot = Some([0.25, 0.0, 0.0]);
        assert_ne!(base, collider_signature(&[pivoted]));

        let mut friction = a;
        friction.friction_override = Some(0.25);
        assert_ne!(base, collider_signature(&[friction]));
    }

    #[test]
    fn animated_colliders_sample_each_substep_endpoint() {
        let mut moving = sphere_collider([0.0, 0.0, 0.0]);
        moving.keyframes = vec![
            ColliderKeyframe {
                frame: 0,
                translation: [0.0, 0.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
            },
            ColliderKeyframe {
                frame: 1,
                translation: [1.0, 0.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
            },
        ];
        let prims = pack_animated_colliders(std::slice::from_ref(&moving), 0, 4, 1.0)
            .expect("valid animated collider");
        assert_eq!(prims.len(), 4);
        for (i, prim) in prims.iter().enumerate() {
            let expected = (i as f32 + 1.0) / 4.0;
            assert!(
                (prim.translation[0] - expected).abs() < 1e-5,
                "substep {i}: translation {}, expected {expected}",
                prim.translation[0]
            );
            assert!((prim.vel_lin[0] - 1.0).abs() < 1e-5);
            assert_eq!(prim.kind_flags[2], 1, "keyed flag must be set");
        }

        let mut disabled = moving.clone();
        disabled.enabled = false;
        let prims = pack_animated_colliders(&[moving.clone(), disabled], 0, 4, 1.0)
            .expect("disabled colliders emit no primitives");
        assert_eq!(prims.len(), 4);
        assert!(prims.iter().all(|prim| prim.kind_flags[2] == 1));

        let too_many = pack_animated_colliders(
            std::slice::from_ref(&moving),
            0,
            u32::try_from(MAX_GAS_ANIMATED_COLLIDERS).unwrap() + 1,
            1.0,
        )
        .expect_err("substep capacity must be enforced");
        assert!(matches!(too_many, FluidError::InvalidConfig(_)));
    }

    #[test]
    fn gas_memory_budget_accounts_for_animated_colliders_and_mesh_band() {
        let one_prim = collider_capacity_bytes(1);
        let animated_prims = collider_capacity_bytes(MAX_GAS_ANIMATED_COLLIDERS);
        assert_eq!(
            animated_prims,
            u64::try_from(MAX_GAS_ANIMATED_COLLIDERS).unwrap()
                * u64::try_from(size_of::<GpuColliderPrim>()).unwrap()
        );
        let static_resident = gas_base_resident_bytes(16 * 1024, 1024, 8, 8, 256, 64, one_prim);
        let animated_resident =
            gas_base_resident_bytes(16 * 1024, 1024, 8, 8, 256, 64, animated_prims);
        assert_eq!(
            animated_resident - static_resident,
            animated_prims - one_prim,
            "static baseline must reserve one primitive, not the animated capacity"
        );

        let mesh_band = 2 * 64 * 64 * 64 * 16;
        let requested = animated_resident + mesh_band;
        let budget = requested - 1;
        ensure_vram_budget(requested - 1, budget, "animated colliders").expect("fits exactly");
        let error = ensure_vram_budget(requested, budget, "animated colliders with triangle SDF")
            .expect_err("mesh band must be charged against the budget");
        match error {
            FluidError::MemoryBudgetExceeded {
                requested_bytes,
                budget_bytes,
                context,
            } => {
                assert_eq!(requested_bytes, requested);
                assert_eq!(budget_bytes, budget);
                assert!(context.contains("triangle SDF"));
            }
            other => panic!("expected MemoryBudgetExceeded, got {other:?}"),
        }
    }

    #[test]
    fn volume_frame_lookups_are_consistent() {
        let frame = GasVolumeFrame {
            frame: 7,
            resolution: [64, 32, 16],
            domain_min: [-1.0, -1.0, 0.0],
            voxel_size: 0.25,
            active_bricks: vec![GasBrickData::new([2, 1, 0], 300.0)],
            total_density: 0.0,
            max_temp_k: 300.0,
            step_ms: 1.5,
        };
        assert_eq!(frame.brick_count(), 1);
        assert!(!frame.is_empty());
        assert!(frame.brick([2, 1, 0]).is_some());
        assert!(frame.brick([0, 0, 0]).is_none());
        let center = frame.voxel_center([2, 1, 0], [1, 0, 0]);
        assert!((center[0] - 3.375).abs() < 1e-5);
        assert!((center[1] - 1.125).abs() < 1e-5);
        assert!((center[2] - 0.125).abs() < 1e-5);
    }
}
