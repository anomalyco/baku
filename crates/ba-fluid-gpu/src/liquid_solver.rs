//! Hybrid APIC/FLIP liquid solver: MLS-MPM P2G, fixed-point grid, implicit
//! viscosity, tile SOR or V-cycle PCG pressure projection, G2P advection with wall
//! adhesion, whitewater emission and Morton sorting.
//!
//! [`GpuLiquidSolver`] binds the standalone WGSL programs directly. The
//! grid update writes the pre-force FLIP snapshot and an immutable RHS;
//! pressure_solve uses its occupancy lane while assembling the fractional
//! face stencil. The GPU compacts active 8³ tiles and determines its own
//! red/black dispatch sizes. G2P and whitewater kick velocities, then the
//! collider module drifts both populations through the same moving solids.
//! Receiver-local contact fields are advanced after the last substep.
//!
//! # One encoder, one submit
//!
//! A frame is split into CFL-adaptive substeps and **every** substep is encoded
//! into one [`wgpu::CommandEncoder`] that is submitted once. The next substep
//! therefore always sees exactly the buffers the previous one wrote.
//!
//! Uniform data is the exception: `Queue::write_buffer` executes *before* the
//! whole submission, so a single uniform block cannot carry a different
//! `substep_index` (or Red-Black parity) per pass. This module therefore
//! allocates a per-substep uniform slab and binds a distinct aligned slot for
//! every substep. The Red-Black passes are the sharpest case:
//!
//! * viscosity parity is `substep_index & 1` in `grid_viscosity_rb`, so each
//!   substep owns three `GpuSimParams` slots (exact index, parity 0, parity 1)
//!   and the sweeps alternate the parity slots *inside* the single encoder;
//! * pressure parity is `flags.y`, so the `assemble_tiles`/SOR/gradient
//!   passes bind two pre-written `GpuPressureParams` slots (parity 0 and 1) and
//!   alternate them across the SOR sweeps.
//!
//! # Flat versus lattice dispatch
//!
//! Whitewater, sorting and particle passes use a flat particle index.
//! Pressure tiles are dispatched indirectly per colour. The grid-update entry points
//! and `collider_sdf.wgsl` index the lattice as `x + y * nx + z * nx * ny` and
//! use `gid.x/y/z` as the voxel coordinate, so they are dispatched as
//! `(pad_nx / 64, ny, nz)` workgroups. The X resolution is padded up to a
//! multiple of the 64-wide workgroup so those entries see one invocation per
//! voxel with no out-of-lattice spill; the padding columns are ghost cells with
//! no particle mass, so they never carry fluid. Every flat pass linearizes
//! `gid.x + gid.y * num_workgroups.x * 64`, so a grid too large for one
//! dispatch dimension is launched as a 2D `(x, y, 1)` grid instead.
//!
use std::mem::size_of;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::time::Instant;

mod band;
mod cellular;
mod coupling;
mod mgpcg;
mod optics;
mod separation;
pub mod sparse;
mod timing;
mod viscous;
pub mod window;
pub use band::BandStats;
pub use window::{WindowShiftStats, WindowState};
use bytemuck::{bytes_of, cast_slice};
pub use coupling::{DynamicSolidBuffers, LiquidCouplingView};

use crate::collider::{Collider, ColliderShape, SDF_FAR, voxelize_triangle_meshes_cpu};
use crate::config::{BoundaryMask, DomainConfig, LiquidConfig, SolverMode, WindowConfig};
use crate::error::{FluidError, FluidResult};
use crate::gpu_context::GpuContext;
use crate::types::{
    FIXED_POINT_VEL_SCALE, GpuColliderParams, GpuColliderPrim, GpuCounters, GpuParticle,
    GpuPressureParams, GpuSimParams, GpuSortParams, GpuWhitewater,
};
use crate::wetting::{self, Chart, GpuChart};

/// Compute workgroup size of the lattice, whitewater, collider and Morton
/// entry points this solver dispatches.
const WORKGROUP_SIZE: u32 = 64;

/// Compute workgroup size of the flat grid and particle entry points:
/// liquid_p2g.wgsl (clear_grid, p2g_scatter), pressure_solve.wgsl (all four
/// entry points) and liquid_g2p.wgsl (g2p_advect).
///
/// 128 threads per group halves the dispatch count of the cell-heavy passes
/// while still fitting every supported adapter (256 threads per group min).
const GRID_WORKGROUP_SIZE: u32 = 128;

/// Frames between two Morton re-sorts. The particle order is amortized across
/// frames instead of being rebuilt after every substep.
const SORT_INTERVAL_FRAMES: u32 = 4;

/// Initial lower slab capacity for analytic collider primitives. The slab grows
/// with the uploaded collider set (checked against the adapter's buffer and
/// storage-binding limits) while mesh BVH nodes live above it.
const MAX_LIQUID_COLLIDERS: usize = 16_384;

/// Storage buffers a single compute stage must be able to bind.
///
/// Swept contacts with receiver charts use eight storage buffers, which
/// the WebGPU baseline guarantees. Requiring the
/// baseline here turns a downlevel adapter into a clean
/// [`FluidError::GpuUnavailable`] instead of a panic deep inside pipeline
/// validation.
const MIN_STORAGE_BUFFERS: u32 = 8;

/// Bytes per particle, derived from the WGSL layout (5 x `vec4<f32>`).
const PARTICLE_STRIDE: u64 = size_of::<GpuParticle>() as u64;
// See packed_drop.wgsl. The public 48-byte cache ABI is unchanged.
type PackedDrop = [u32; 6];
pub(crate) const WHITEWATER_STRIDE: u64 = size_of::<PackedDrop>() as u64;

struct TrackedDrop {
    drop: GpuWhitewater,
    optical: [f32; 4],
}
/// Bytes per `vec2<u32>` Morton key.
const KEY_STRIDE: u64 = 8;

/// FNV-1a 64-bit offset basis (collider fingerprint).
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a 64-bit prime.
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

const _: () = assert!(WORKGROUP_SIZE == 64);
const _: () = assert!(GRID_WORKGROUP_SIZE == 128);
const _: () = assert!(PARTICLE_STRIDE == 80);
const _: () = assert!(WHITEWATER_STRIDE == 24);

/// Per-frame timing, occupancy and health reported by
/// [`GpuLiquidSolver::step_frame`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StepStats {
    pub band: Option<BandStats>,
    pub resident_bytes: u64,
    /// Substeps executed for the frame (CFL-clamped to the configured range).
    pub substeps: u32,
    /// Uncapped CFL/sweep request, so a capped time step is observable.
    pub requested_substeps: u32,
    /// Velocity limits applied to primary particles, before or after contact.
    pub primary_speed_clamps: u32,
    /// Live particles in the GPU particle buffer after the last substep.
    pub particle_count: u32,
    /// Live droplets on the final substep, including survivors (`counters[3]`).
    pub whitewater_count: u32,
    /// Candidate births turned down by saturated slot blocks. Live records are never overwritten.
    pub whitewater_rejected: u32,
    /// Wall-contacted particles reported stuck, accumulated over the frame.
    pub stuck_particles: u32,
    /// Highest primary speed observed during the frame, in m/s.
    pub max_speed: f32,
    /// Wall-clock time of the whole call (encode, submit and read-back), in ms.
    pub step_ms: f64,
    /// Overflow bits set by the shaders (`counters[5]`, e.g. bit 1 = whitewater).
    pub overflow_flags: u32,
}

/// Bind-group layouts of every distinct binding signature.
struct LiquidLayouts {
    /// Four bindings of `liquid_p2g.wgsl`.
    p2g: wgpu::BindGroupLayout,
    /// Seven bindings of `liquid_grid_update.wgsl`.
    grid: wgpu::BindGroupLayout,
    /// APIC gather and marking spray candidates.
    g2p: wgpu::BindGroupLayout,
    /// Whitewater, including the aliased clump-density scratch.
    whitewater: wgpu::BindGroupLayout,
    /// Seven bindings of `pressure_solve.wgsl`.
    pressure: wgpu::BindGroupLayout,
    size_tiles: wgpu::BindGroupLayout,
    /// Four bindings of `morton_sort.wgsl`.
    sort: wgpu::BindGroupLayout,
    /// Voxelization and shared particle drift.
    collider: wgpu::BindGroupLayout,
    wetting: wgpu::BindGroupLayout,
}

struct SecondaryPipelines {
    whitewater: wgpu::ComputePipeline,
    cluster_clear: wgpu::ComputePipeline,
    history_clear: wgpu::ComputePipeline,
    cluster_deposit: wgpu::ComputePipeline,
    splat_history: wgpu::ComputePipeline,
    gather_history: wgpu::ComputePipeline,
    spawn: wgpu::ComputePipeline,
}

/// Every compute pipeline of the liquid solver.
struct LiquidPipelines {
    clear_grid: wgpu::ComputePipeline,
    p2g_scatter: wgpu::ComputePipeline,
    grid_normalize: wgpu::ComputePipeline,
    grid_viscosity: wgpu::ComputePipeline,
    freeze_stress: wgpu::ComputePipeline,
    freeze_faces: wgpu::ComputePipeline,
    seed_head: wgpu::ComputePipeline,
    exchange: wgpu::ComputePipeline,
    assemble_tiles: wgpu::ComputePipeline,
    size_tiles: wgpu::ComputePipeline,
    solve_tiles: wgpu::ComputePipeline,
    subtract_gradient: wgpu::ComputePipeline,
    g2p_advect: wgpu::ComputePipeline,
    secondary: Option<SecondaryPipelines>,
    morton_keys: wgpu::ComputePipeline,
    morton_step: wgpu::ComputePipeline,
    morton_reorder: wgpu::ComputePipeline,
    collider_voxelize: wgpu::ComputePipeline,
    advect: wgpu::ComputePipeline,
    mesh_contacts: Option<wgpu::ComputePipeline>,
    wetting: wgpu::ComputePipeline,
}

/// Uniform slabs rewritten once per frame (and per substep for the simulation
/// block).
struct LiquidUniforms {
    /// `max_substeps * 3` `GpuSimParams` slots.
    sim: wgpu::Buffer,
    /// Two `GpuPressureParams` slots (Red-Black parity).
    pressure: wgpu::Buffer,
    /// One `GpuSortParams` slot for the key/reorder passes plus one per
    /// bitonic step.
    sort: wgpu::Buffer,
    /// One `GpuColliderParams` slot per substep.
    collider: wgpu::Buffer,
}

/// Dense per-cell & MAC face fields of the liquid grid.
struct GridBuffers {
    /// Fixed-point MAC momentum, mass and volume; optional four-lane mixture tail.
    fixed: wgpu::Buffer,
    /// MAC staggered velocity `(u, v, w, cell_mass)` on `(nx+1, ny+1, nz+1)`.
    vel: wgpu::Buffer,
    /// Strict pre-force velocity snapshot `(u0, v0, w0, valid_bits)` for FLIP.
    vel_prev: wgpu::Buffer,
    /// Frozen post-force, pre-viscosity RHS `(u_rhs, v_rhs, w_rhs, cell_mass)` for backward-Euler viscosity.
    vel_rhs: wgpu::Buffer,
    /// Pressure in pascals (`f32` per cell).
    pressure: wgpu::Buffer,
    sigma: wgpu::Buffer,
    /// Active tile indices by parity and two indirect dispatch commands.
    tiles: wgpu::Buffer,
    tile_args: wgpu::Buffer,
    wet_charts: wgpu::Buffer,
    wet_hits: wgpu::Buffer,
    wet_state: wgpu::Buffer,
    wet_next: wgpu::Buffer,
    /// Obstacle field `(normal.xyz, signed_distance)` per cell.
    obs_sdf: wgpu::Buffer,
    /// Obstacle surface velocity `(v.xyz, packed_wall_material)` per cell.
    obs_vel: wgpu::Buffer,
}

/// Pre-built bind groups, all bound to fixed buffer ranges so they stay valid
/// for the whole lifetime of the solver.
struct LiquidBindings {
    /// One per substep (exact uniform slot).
    p2g: Vec<wgpu::BindGroup>,
    /// Three per substep (exact slot, parity 0, parity 1).
    grid: Vec<wgpu::BindGroup>,
    /// One per substep.
    g2p: Vec<wgpu::BindGroup>,
    /// One per substep.
    whitewater: Vec<wgpu::BindGroup>,
    /// Red-Black pressure parity 0 / 1.
    pressure: [wgpu::BindGroup; 2],
    size_tiles: wgpu::BindGroup,
    /// Sort slot 0 (keys/reorder) followed by one per bitonic step.
    sort: Vec<wgpu::BindGroup>,
    /// Analytic collider voxelization.
    collider: Vec<wgpu::BindGroup>,
    wetting: wgpu::BindGroup,
}
/// Hybrid APIC/FLIP GPU liquid solver.
///
/// Construct one per simulation domain with [`GpuLiquidSolver::new`], push
/// particles with [`GpuLiquidSolver::append_particles`], upload obstacles with
/// [`GpuLiquidSolver::upload_colliders`] and call
/// [`GpuLiquidSolver::step_frame`] once per rendered frame. The device is owned
/// by the shared [`GpuContext`], so several solvers can run on one GPU.
pub struct GpuLiquidSolver {
    pub(crate) palette: crate::phase::Palette,
    optics: Option<optics::Optics>,
    band: Option<band::Band>,
    mgpcg: Option<mgpcg::Mgpcg>,
    separation: Option<separation::Separation>,
    cellular: Option<cellular::Cellular>,
    viscous: Option<viscous::Viscous>,
    timing: Option<timing::Timing>,
    ctx: Arc<GpuContext>,
    domain: DomainConfig,
    liquid: LiquidConfig,
    /// Real (unpadded) grid resolution (physical boundary == grid boundary!).
    real_dims: [u32; 3],
    /// Physical cell grid resolution `[nx, ny, nz]` (no phantom X padding).
    dims: [u32; 3],
    /// Staggered MAC face grid dimensions `[nx + 1, ny + 1, nz + 1]`.
    face_dims: [u32; 3],
    /// Number of cells in the cell grid.
    cells: u32,
    /// Uniform cell size in meters.
    dx: f32,
    /// `1 / dx`.
    inv_dx: f32,
    tile_dims: [u32; 3],
    /// Two-dimensional `(x, y)` dispatch size of MAC face flat passes (`(nx+1)*(ny+1)*(nz+1)`).
    face_groups: (u32, u32),
    /// X workgroup count of cell-centered lattice passes (collider voxelization).
    lattice_x_groups: u32,
    /// X workgroup count of MAC face lattice passes (normalize/forces & viscosity).
    face_lattice_x_groups: u32,
    /// Per-substep uniform slot stride (multiple of the device alignment).
    uniform_stride: u64,
    max_substeps: u32,
    max_particles: u32,
    /// `max_particles` rounded up to a power of two (Morton padding), or `1`
    /// when `liquid.enable_morton_sort` is off and no sort is ever dispatched.
    padded_capacity: u32,
    closed_mask: u32,
    open_mask: u32,
    pipelines: LiquidPipelines,
    uniforms: LiquidUniforms,
    grid: GridBuffers,
    binds: LiquidBindings,
    particles: wgpu::Buffer,
    sort_scratch: wgpu::Buffer,
    sort_keys: wgpu::Buffer,
    whitewater: wgpu::Buffer,
    whitewater_capacity: u32,
    counters: wgpu::Buffer,
    collider_prims: wgpu::Buffer,
    /// Capacity of the lower rigid/animated primitive slab; mesh BVH nodes
    /// start at this index in the primitive buffer.
    collider_slab: u32,
    // Descriptor slot -> root in the tail of collider_prims.
    mesh_roots: Vec<(usize, u32)>,
    // Reusable per-frame refitted BVHs for deforming triangle-mesh colliders.
    deforming_meshes: Vec<DeformingMeshSlot>,
    collider_count: u32,
    collider_signature: u64,
    colliders_dirty: bool,
    cpu_band: bool,
    animated: bool,
    charts: Vec<Chart>,
    // Restore the frozen mesh band before each moving primitive union.
    mesh_band: Option<[wgpu::Buffer; 2]>,
    dynamic_solid: Option<coupling::DynamicSolid>,
    resident_bytes: u64,
    particle_count: u32,
    default_particle_volume: f32,
    pressure_initialized: bool,
    last_max_speed: f32,
    last_stats: StepStats,
    drop_time: f32,
    window: WindowState,
    colliders_need_reupload: bool,
}

pub(crate) const COLLIDER_SLAB_BYTES: u64 =
    MAX_LIQUID_COLLIDERS as u64 * size_of::<GpuColliderPrim>() as u64;
pub(crate) fn v6_bytes(domain: &DomainConfig) -> u64 {
    if !domain.liquid.v6
        || domain.mode == SolverMode::Gas
        || domain
            .resolution
            .iter()
            .any(|&d| !(crate::MIN_GRID_RES..=crate::MAX_GRID_RES).contains(&d))
    {
        return 0;
    }
    let mut bytes = separation::bytes(domain);
    if domain.liquid.uses_foam() {
        bytes = bytes.saturating_add(cellular::bytes(domain));
    }
    if domain.liquid.viscosity_iters > 0 {
        bytes = bytes.saturating_add(viscous::bytes(domain));
    }
    if domain.liquid.pressure_iters > 0 {
        bytes = bytes.saturating_add(mgpcg::bytes(domain.resolution));
    }
    bytes
}

impl GpuLiquidSolver {
    /// Resident scratch bytes for cellular foam. Zero skips pipeline construction and execution.
    pub fn cellular_foam_bytes(&self) -> u64 {
        self.cellular
            .as_ref()
            .map_or(0, |_| cellular::bytes(&self.domain))
    }

    /// Creates the liquid solver and every GPU resource it needs.
    ///
    /// # Errors
    ///
    /// * [`FluidError::InvalidConfig`] for an invalid [`DomainConfig`], a
    ///   gas-only mode, a grid or particle capacity that a flat dispatch would
    ///   truncate on this adapter, or a field larger than one storage-buffer
    ///   binding.
    /// * [`FluidError::MemoryBudgetExceeded`] when the real buffer pool is
    ///   larger than `domain.memory_budget.max_vram_bytes`.
    /// * [`FluidError::GpuUnavailable`] when the adapter cannot bind the
    ///   pipeline's storage-buffer count (downlevel devices).
    /// * [`FluidError::GpuExecution`] when a shader or pipeline is rejected by
    ///   the device.
    pub fn new(ctx: Arc<GpuContext>, domain: DomainConfig) -> FluidResult<Self> {
        let palette = crate::phase::Palette::new(&domain, &[])?;
        Self::with_receivers(ctx, domain, &[], palette)
    }

    pub(crate) fn with_receivers(
        ctx: Arc<GpuContext>,
        mut domain: DomainConfig,
        charts: &[Chart],
        palette: crate::phase::Palette,
    ) -> FluidResult<Self> {
        domain.validate()?;
        domain.memory_budget.max_vram_bytes = domain.memory_budget.resolve(&ctx.summary);
        let texels = wetting::validate(charts)?.max(1) as u64;
        let skin_triangles = wetting::triangles(charts, &domain);
        let chart_bytes =
            (charts.len() + skin_triangles.len()).max(1) as u64 * size_of::<GpuChart>() as u64;
        if matches!(domain.mode, SolverMode::Gas) {
            return Err(FluidError::InvalidConfig(
                "liquid solver requires SolverMode::Liquid or SolverMode::Coupled".to_string(),
            ));
        }

        let real_dims = domain.resolution;
        let dx = domain.voxel_size();
        if !dx.is_finite() || dx <= 0.0 {
            return Err(FluidError::InvalidConfig(format!(
                "voxel size {dx} must be finite and > 0"
            )));
        }

        // Use exact physical dimensions (no phantom X-padding that shifts high-X boundaries).
        // Every WGSL shader guards `gid.x >= dims.x` cleanly.
        let dims = real_dims;
        let face_dims = [
            dims[0].saturating_add(1),
            dims[1].saturating_add(1),
            dims[2].saturating_add(1),
        ];

        let cells_u64 = u64::from(dims[0])
            .checked_mul(u64::from(dims[1]))
            .and_then(|value| value.checked_mul(u64::from(dims[2])))
            .ok_or_else(|| FluidError::InvalidConfig("cell count overflows u64".to_string()))?;
        let face_cells_u64 = u64::from(face_dims[0])
            .checked_mul(u64::from(face_dims[1]))
            .and_then(|value| value.checked_mul(u64::from(face_dims[2])))
            .ok_or_else(|| {
                FluidError::InvalidConfig("face cell count overflows u64".to_string())
            })?;
        let cells = u32::try_from(cells_u64).map_err(|_| {
            FluidError::InvalidConfig(format!(
                "grid of {cells_u64} cells does not fit a 32-bit cell index"
            ))
        })?;
        if cells == 0 {
            return Err(FluidError::InvalidConfig(
                "grid must contain at least one cell".to_string(),
            ));
        }

        check_storage_buffers(&ctx)?;

        let limits = ctx.device.limits();
        let max_workgroups = limits.max_compute_workgroups_per_dimension.max(1);
        let tile_dims = dims.map(|n| n.div_ceil(8));
        let tiles_u64 = tile_dims
            .iter()
            .copied()
            .fold(1_u64, |acc, n| acc.saturating_mul(u64::from(n)));
        let tile_bytes = 4_u64
            .saturating_add(tiles_u64.saturating_mul(2))
            .saturating_mul(4);
        let face_groups = check_workgroups_2d(
            face_cells_u64,
            "liquid MAC face grid",
            max_workgroups,
            GRID_WORKGROUP_SIZE,
        )?;

        let lattice_x_groups = dims[0].div_ceil(WORKGROUP_SIZE).max(1);
        let face_lattice_x_groups = face_dims[0].div_ceil(WORKGROUP_SIZE).max(1);
        if face_lattice_x_groups > max_workgroups
            || face_dims[1] > max_workgroups
            || face_dims[2] > max_workgroups
        {
            return Err(FluidError::InvalidConfig(format!(
                "grid {dims:?} needs a {face_lattice_x_groups}x{}x{} face lattice dispatch but the \
                 device allows {max_workgroups} workgroups per dimension",
                face_dims[1], face_dims[2]
            )));
        }

        let max_particles = domain.liquid.max_particles;
        check_workgroups_2d(
            u64::from(max_particles),
            "liquid particle capacity",
            max_workgroups,
            GRID_WORKGROUP_SIZE,
        )?;
        // Morton sorting is optional: when it is disabled the solver never
        // allocates the scratch/order buffers nor dispatches a bitonic network,
        // so neither the power-of-two padding nor its dispatch width may reject
        // a domain that is otherwise perfectly runnable.
        let narrow = domain.liquid.uses_narrow_band();
        let sort_enabled = domain.liquid.enable_morton_sort && !narrow;
        let padded_capacity = if sort_enabled {
            let padded = max_particles.checked_next_power_of_two().ok_or_else(|| {
                FluidError::InvalidConfig("particle capacity overflows a power of two".to_string())
            })?;
            check_workgroups_2d(
                u64::from(padded),
                "Morton sort padding",
                max_workgroups,
                WORKGROUP_SIZE,
            )?;
            padded
        } else {
            1
        };
        let sort_slots = bitonic_step_count(padded_capacity) + 1;

        let whitewater_capacity = if domain.liquid.uses_whitewater() {
            domain.liquid.whitewater.max_particles
        } else {
            0
        };
        let whitewater_elements = whitewater_capacity;
        if whitewater_capacity > 0 {
            check_workgroups_2d(
                u64::from(whitewater_elements),
                "liquid whitewater capacity",
                max_workgroups,
                WORKGROUP_SIZE,
            )?;
        }

        let uniform_stride = uniform_slot_stride(&limits);
        let max_substeps = domain.max_substeps.max(1);

        let particle_bytes = u64::from(max_particles).saturating_mul(PARTICLE_STRIDE);
        // The sort ping-pong and the Morton key array only exist when sorting is
        // enabled; otherwise one element keeps the buffers bindable and the
        // resident-byte accounting honest.
        let scratch_bytes = if sort_enabled {
            particle_bytes
        } else {
            PARTICLE_STRIDE
        };
        let key_bytes = if sort_enabled {
            u64::from(padded_capacity).saturating_mul(KEY_STRIDE)
        } else {
            KEY_STRIDE
        };
        let whitewater_bytes =
            u64::from(whitewater_elements).saturating_mul(WHITEWATER_STRIDE);
        let cell_vec_bytes = cells_u64.saturating_mul(16);
        let cell_scalar_bytes = cells_u64.saturating_mul(4);
        let face_vec_bytes = face_cells_u64.saturating_mul(16);
        let face_fixed_bytes =
            face_cells_u64.saturating_mul(if palette.mixed() { 48 } else { 32 });

        let uniform_bytes = u64::from(max_substeps)
            .saturating_mul(3)
            .saturating_mul(uniform_stride)
            .saturating_add(2 * uniform_stride)
            .saturating_add(u64::from(sort_slots).saturating_mul(uniform_stride))
            .saturating_add(u64::from(max_substeps).saturating_mul(uniform_stride));

        let collider_slab = u32::try_from(MAX_LIQUID_COLLIDERS).unwrap_or(u32::MAX);
        let collider_bytes = u64::from(collider_slab)
            .saturating_mul(size_of::<GpuColliderPrim>() as u64);

        // One storage field must fit a single storage binding.
        let largest_binding = face_fixed_bytes
            .max(face_vec_bytes)
            .max(cell_vec_bytes)
            .max(cell_scalar_bytes)
            .max(particle_bytes)
            .max(whitewater_bytes)
            .max(key_bytes)
            .max(collider_bytes);
        let binding_limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if largest_binding > binding_limit {
            let face_bpc = if palette.mixed() { 48 } else { 32 };
            let limit_name = if limits.max_storage_buffer_binding_size <= limits.max_buffer_size {
                "max_storage_buffer_binding_size"
            } else {
                "max_buffer_size"
            };
            let detail = if face_fixed_bytes == largest_binding {
                let hint = crate::config::format_min_cell_hint(
                    domain.domain_min,
                    domain.domain_max,
                    face_bpc,
                    binding_limit,
                    true,
                );
                format!("grid_fixed ({face_bpc} B/face); {hint}")
            } else if particle_bytes == largest_binding {
                let max_fit = binding_limit / PARTICLE_STRIDE;
                format!(
                    "particles ({PARTICLE_STRIDE} B/particle); lower max_particles to <= {max_fit}"
                )
            } else if collider_bytes == largest_binding {
                format!(
                    "analytic collider slab ({} B/primitive); reduce the collider count",
                    size_of::<GpuColliderPrim>()
                )
            } else {
                crate::config::format_min_cell_hint(
                    domain.domain_min,
                    domain.domain_max,
                    face_bpc,
                    binding_limit,
                    true,
                )
            };
            return Err(FluidError::InvalidConfig(format!(
                "a {largest_binding}-byte liquid field exceeds the adapter's \
                 {binding_limit}-byte {limit_name} ({detail})"
            )));
        }

        let sigma_bytes = if domain.liquid.v6 && palette.mixed() {
            cell_scalar_bytes
        } else {
            4
        };
        let extra = v6_bytes(&domain);
        let resident_bytes = face_fixed_bytes
            .saturating_add(sigma_bytes)
            .saturating_add(extra)
            .saturating_add(if narrow {
                band::bytes(cells_u64, u64::from(max_particles))
            } else {
                0
            })
            .saturating_add(texels.saturating_mul(36))
            .saturating_add(chart_bytes)
            .saturating_add(face_vec_bytes.saturating_mul(3))
            .saturating_add(cell_vec_bytes.saturating_mul(2))
            .saturating_add(cell_scalar_bytes)
            .saturating_add(tile_bytes)
            .saturating_add(32)
            .saturating_add(particle_bytes)
            .saturating_add(scratch_bytes)
            .saturating_add(key_bytes)
            .saturating_add(whitewater_bytes)
            .saturating_add(collider_bytes)
            .saturating_add(uniform_bytes)
            .saturating_add(size_of::<GpuCounters>() as u64)
            .saturating_add(band::STATS_BYTES);
        let budget = domain.memory_budget.max_vram_bytes;
        if resident_bytes > budget {
            let hint = crate::config::format_min_cell_hint(
                domain.domain_min,
                domain.domain_max,
                crate::config::LIQUID_GRID_BYTES_PER_CELL,
                budget,
                false,
            );
            return Err(FluidError::MemoryBudgetExceeded {
                requested_bytes: resident_bytes,
                budget_bytes: budget,
                context: format!(
                    "liquid solver grid {dims:?} ({cells} cells) and {max_particles} particles; {hint}"
                ),
            });
        }

        let device = &ctx.device;
        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let uniform = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;

        let mut live = 0_u64;
        let mut make =
            |label: &str, size: u64, usage: wgpu::BufferUsages| -> FluidResult<wgpu::Buffer> {
                let b = create_buffer(device, label, size, usage, limits.max_buffer_size)?;
                live += b.size();
                Ok(b)
            };

        let grid = GridBuffers {
            fixed: make("ba-fluid liquid grid_fixed", face_fixed_bytes, storage)?,
            vel: make("ba-fluid liquid grid_vel", face_vec_bytes, storage)?,
            vel_prev: make("ba-fluid liquid grid_vel_prev", face_vec_bytes, storage)?,
            vel_rhs: make("ba-fluid liquid grid_vel_rhs", face_vec_bytes, storage)?,
            pressure: make("ba-fluid liquid grid_pressure", cell_scalar_bytes, storage)?,
            sigma: make("fluid surface tension", sigma_bytes, storage)?,
            wet_charts: make("wetting charts", chart_bytes, storage)?,
            wet_hits: make("wetting contact", texels * 4, storage)?,
            wet_state: make("wetting state", texels * 16, storage)?,
            wet_next: make("wetting runoff", texels * 16, storage)?,
            tiles: make("ba-fluid active pressure tiles", tile_bytes, storage)?,
            tile_args: make(
                "ba-fluid tile dispatch",
                32,
                storage | wgpu::BufferUsages::INDIRECT,
            )?,
            obs_sdf: make("ba-fluid liquid grid_obs_sdf", cell_vec_bytes, storage)?,
            obs_vel: make("ba-fluid liquid grid_obs_vel", cell_vec_bytes, storage)?,
        };

        let uniforms = LiquidUniforms {
            sim: make(
                "ba-fluid liquid sim uniforms",
                u64::from(max_substeps)
                    .saturating_mul(3)
                    .saturating_mul(uniform_stride),
                uniform,
            )?,
            pressure: make(
                "ba-fluid liquid pressure uniforms",
                2 * uniform_stride,
                uniform,
            )?,
            sort: make(
                "ba-fluid liquid sort uniforms",
                u64::from(sort_slots).saturating_mul(uniform_stride),
                uniform,
            )?,
            collider: make(
                "ba-fluid liquid collider uniform",
                u64::from(max_substeps) * uniform_stride,
                uniform,
            )?,
        };

        let particles = make("ba-fluid liquid particles", particle_bytes, storage)?;
        let sort_scratch = make("ba-fluid liquid sort scratch", scratch_bytes, storage)?;
        let sort_keys = make("ba-fluid liquid sort keys", key_bytes, storage)?;
        // A disabled specialization never accesses binding 6. Borrow the dead
        // FLIP snapshot for the binding instead of allocating even a dummy pool.
        let whitewater = if whitewater_capacity > 0 {
            make("ba-fluid liquid whitewater", whitewater_bytes, storage)?
        } else {
            grid.vel_prev.clone()
        };
        let counters = make(
            "ba-fluid liquid counters",
            (size_of::<GpuCounters>() as u64)
                .saturating_add(band::STATS_BYTES)
                .saturating_add(separation::chord_bytes(&domain)),
            storage,
        )?;
        let collider_prims = make("ba-fluid liquid collider prims", collider_bytes, storage)?;

        let layouts = create_layouts(device);
        let pipelines = create_pipelines(
            device,
            &ctx,
            &layouts,
            palette.mixed(),
            whitewater_capacity > 0,
            if domain.liquid.uses_foam() {
                domain.liquid.foam.nucleation_rate
            } else {
                0.
            },
            domain.liquid.whitewater.air_shear,
        )?;

        let (closed_mask, open_mask) = boundary_masks(domain.boundaries);

        let bind_ctx = BindingContext {
            particles: &particles,
            sort_scratch: &sort_scratch,
            sort_keys: &sort_keys,
            whitewater: &whitewater,
            use_secondaries: whitewater_capacity > 0,
            counters: &counters,
            collider_prims: &collider_prims,
            grid: &grid,
            uniforms: &uniforms,
            stride: uniform_stride,
        };
        let binds = create_bindings(device, &layouts, max_substeps, sort_slots, &bind_ctx);

        let band = if narrow {
            Some(band::Band::new(
                &ctx,
                &grid,
                &particles,
                cells,
                max_particles,
                palette.mixed(),
            )?)
        } else {
            None
        };
        let mgpcg = (domain.liquid.v6 && domain.liquid.pressure_iters > 0)
            .then(|| {
                mgpcg::Mgpcg::new(
                    &ctx,
                    &grid,
                    dims,
                    palette.mixed(),
                    domain.liquid.pressure_iters,
                )
            })
            .transpose()?;
        let separation = domain
            .liquid
            .v6
            .then(|| {
                separation::Separation::new(
                    &ctx,
                    &grid,
                    &particles,
                    &uniforms,
                    uniform_stride,
                    &domain,
                )
            })
            .transpose()?;
        let cellular = (domain.liquid.v6 && domain.liquid.uses_foam())
            .then(|| {
                cellular::Cellular::new(
                    &ctx,
                    &grid,
                    &whitewater,
                    &uniforms,
                    uniform_stride,
                    &domain,
                )
            })
            .transpose()?;
        let viscous = (domain.liquid.v6 && domain.liquid.viscosity_iters > 0)
            .then(|| viscous::Viscous::new(&ctx, &grid, &uniforms, uniform_stride, &domain))
            .transpose()?;
        let resident_bytes = live + extra - separation::chord_bytes(&domain)
            + band.as_ref().map_or(0, |b| b.allocated_bytes);
        let window = WindowState::new(domain.domain_min, domain.domain_max);
        let mut solver = Self {
            optics: if palette.mixed() || domain.liquid.uses_foam() {
                Some(optics::Optics::new(&ctx)?)
            } else {
                None
            },
            palette,
            band,
            mgpcg,
            separation,
            viscous,
            timing: timing::Timing::new(&ctx, max_substeps),
            cellular,
            ctx,
            liquid: domain.liquid,
            domain,
            real_dims,
            dims,
            face_dims,
            cells,
            dx,
            inv_dx: 1.0 / dx,
            tile_dims,
            face_groups,
            lattice_x_groups,
            face_lattice_x_groups,
            uniform_stride,
            max_substeps,
            max_particles,
            padded_capacity,
            closed_mask,
            open_mask,
            pipelines,
            uniforms,
            grid,
            binds,
            particles,
            sort_scratch,
            sort_keys,
            whitewater,
            whitewater_capacity,
            counters,
            collider_prims,
            collider_slab,
            mesh_roots: Vec::new(),
            deforming_meshes: Vec::new(),
            collider_count: 0,
            collider_signature: FNV_OFFSET,
            colliders_dirty: true,
            cpu_band: false,
            animated: false,
            charts: charts.to_vec(),
            mesh_band: None,
            dynamic_solid: None,
            resident_bytes,
            particle_count: 0,
            default_particle_volume: dx * dx * dx,
            pressure_initialized: false,
            last_max_speed: 0.0,
            last_stats: StepStats::default(),
            drop_time: 0.,
            window,
            colliders_need_reupload: false,
        };
        solver.reset()?;
        if !skin_triangles.is_empty() {
            solver.queue().write_buffer(
                &solver.grid.wet_charts,
                (charts.len() * size_of::<GpuChart>()) as u64,
                cast_slice(&skin_triangles),
            );
        }
        Ok(solver)
    }

    /// The validated domain configuration this solver runs.
    #[must_use]
    pub fn config(&self) -> &DomainConfig {
        &self.domain
    }

    /// Current world-space domain bounds `(domain_min, domain_max)`.
    #[must_use]
    pub fn domain_bounds(&self) -> ([f32; 3], [f32; 3]) {
        (self.domain.domain_min, self.domain.domain_max)
    }

    /// Particle capacity of the GPU particle buffer.
    #[must_use]
    pub fn max_particles(&self) -> u32 {
        self.max_particles
    }

    /// A read-only view of the GPU particle buffer (80-byte [`GpuParticle`]s).
    #[must_use]
    pub fn particle_buffer(&self) -> &wgpu::Buffer {
        &self.particles
    }

    /// Exact byte size of every allocated dense grid buffer.
    #[must_use]
    pub fn grid_vram_bytes(&self) -> u64 {
        self.grid.fixed.size()
            + self.grid.vel.size()
            + self.grid.vel_prev.size()
            + self.grid.vel_rhs.size()
            + self.grid.pressure.size()
            + self.grid.sigma.size()
            + self.grid.tiles.size()
            + self.grid.tile_args.size()
            + self.grid.wet_charts.size()
            + self.grid.wet_hits.size()
            + self.grid.wet_state.size()
            + self.grid.wet_next.size()
            + self.grid.obs_sdf.size()
            + self.grid.obs_vel.size()
    }

    pub(crate) fn grid_interior(&self) -> Option<&wgpu::Buffer> {
        self.band.as_ref().map(|b| &b.cells)
    }

    /// True when the narrow-band grid currently holds no retired interior liquid cells.
    pub(crate) fn has_grid_interior_liquid(&self) -> bool {
        self.last_stats
            .band
            .is_some_and(|b| b.grid_cells > 0 || b.grid_volume_m3 > 0.0)
    }

    pub(crate) fn obstacle_sdf(&self) -> &wgpu::Buffer {
        &self.grid.obs_sdf
    }

    /// Number of particles currently uploaded (active prefix of the buffer).
    #[must_use]
    pub fn particle_count(&self) -> u32 {
        self.particle_count
    }

    /// Statistics of the last completed [`GpuLiquidSolver::step_frame`].
    #[must_use]
    pub fn last_stats(&self) -> StepStats {
        self.last_stats
    }

    /// Lazily enables an external dynamic solid SDF/velocity/porosity overlay
    /// (for two-way GPU coupling with e.g. `ba-snow-gpu`). When never called,
    /// zero coupling buffers are allocated and zero extra dispatches run.
    pub fn enable_dynamic_solid(
        &mut self,
        overlap_min_world: [f32; 3],
        overlap_max_world: [f32; 3],
        porosity_drag: f32,
    ) -> FluidResult<()> {
        let mut lo = [0u32; 3];
        let mut sz = [0u32; 3];
        for a in 0..3 {
            let min_c =
                ((overlap_min_world[a] - self.domain.domain_min[a]) * self.inv_dx).floor() as i64;
            let max_c =
                ((overlap_max_world[a] - self.domain.domain_min[a]) * self.inv_dx).ceil() as i64;
            // Expand by 2 cells for clean SDF surface collar & finite differences.
            let c0 = (min_c - 2).clamp(0, i64::from(self.dims[a])) as u32;
            let c1 = (max_c + 2).clamp(0, i64::from(self.dims[a])) as u32;
            lo[a] = c0;
            sz[a] = c1.saturating_sub(c0);
        }
        let need_cells = (u64::from(sz[0])
            .saturating_mul(u64::from(sz[1]))
            .saturating_mul(u64::from(sz[2])))
        .max(1);
        if let Some(ds) = self.dynamic_solid.as_mut()
            && ds.overlap_cap >= need_cells
        {
            ds.overlap_min = lo;
            ds.overlap_size = sz;
            ds.porosity_drag = porosity_drag.max(0.0);
            if self.cpu_band && self.mesh_band.is_none() {
                self.snapshot_mesh_band()?;
            }
            return Ok(());
        }
        let prev_temp = self.dynamic_solid.as_ref().map_or(10.0, |d| d.src_temp_c);
        let mut ds = coupling::DynamicSolid::new(
            &self.ctx,
            &self.grid,
            &self.particles,
            self.domain.domain_min,
            self.domain.domain_max,
            lo,
            sz,
            porosity_drag.max(0.0),
        )?;
        ds.src_temp_c = prev_temp;
        self.dynamic_solid = Some(ds);
        // Preserve static triangle-mesh SDF before the first dynamic merge so
        // melted or drained snow never stays permanently frozen in grid.obs_sdf.
        if self.cpu_band && self.mesh_band.is_none() {
            self.snapshot_mesh_band()?;
        }
        Ok(())
    }

    /// Snapshots `grid.obs_sdf` and `grid.obs_vel` into `self.mesh_band` so
    /// animated or dynamic-solid merges can restore the clean static mesh SDF.
    fn snapshot_mesh_band(&mut self) -> FluidResult<()> {
        let bytes = self.grid.obs_sdf.size();
        let requested_bytes = self.resident_bytes + 2 * bytes;
        let budget_bytes = self.domain.memory_budget.max_vram_bytes;
        if requested_bytes > budget_bytes {
            return Err(FluidError::MemoryBudgetExceeded {
                requested_bytes,
                budget_bytes,
                context: "dynamic/animated colliders with triangle SDF".into(),
            });
        }
        let band = self.mesh_band.get_or_insert_with(|| {
            std::array::from_fn(|_| {
                self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("ba-fluid frozen mesh collision band"),
                    size: bytes,
                    usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
        });
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.grid.obs_sdf, 0, &band[0], 0, bytes);
        encoder.copy_buffer_to_buffer(&self.grid.obs_vel, 0, &band[1], 0, bytes);
        self.ctx.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// Updates porous drag strength on an active dynamic solid overlay.
    pub fn set_dynamic_solid_drag(&mut self, porosity_drag: f32) {
        if let Some(ds) = self.dynamic_solid.as_mut() {
            ds.porosity_drag = porosity_drag.max(0.0);
        }
    }

    /// Sets the source temperature (Celsius) for freshly emitted liquid
    /// particles absorbed into an active porous dynamic-solid overlay.
    pub fn set_dynamic_solid_temp_c(&mut self, temp_c: f32) {
        if let Some(ds) = self.dynamic_solid.as_mut() {
            ds.src_temp_c = temp_c;
        }
    }

    /// Disables and releases the dynamic solid overlay buffers.
    pub fn disable_dynamic_solid(&mut self) {
        if self.dynamic_solid.take().is_some() {
            self.colliders_dirty = true;
            if !self.animated
                && let Some(band) = self.mesh_band.take()
            {
                let mut enc = self.ctx.device.create_command_encoder(&Default::default());
                enc.copy_buffer_to_buffer(&band[0], 0, &self.grid.obs_sdf, 0, band[0].size());
                enc.copy_buffer_to_buffer(&band[1], 0, &self.grid.obs_vel, 0, band[1].size());
                self.ctx.queue.submit(Some(enc.finish()));
            }
        }
    }

    #[must_use]
    pub fn has_dynamic_solid(&self) -> bool {
        self.dynamic_solid.is_some()
    }

    /// GPU buffers for writing an external dynamic solid field directly on GPU.
    #[must_use]
    pub fn dynamic_solid_buffers(&self) -> Option<DynamicSolidBuffers<'_>> {
        let ds = self.dynamic_solid.as_ref()?;
        Some(DynamicSolidBuffers {
            ctx: &self.ctx,
            obs_sdf: &ds.obs_sdf,
            obs_vel: &ds.obs_vel,
            porosity: &ds.porosity,
            infil_cap: &ds.infil_cap,
            infil_mass: &ds.infil_mass,
            infil_heat: &ds.infil_heat,
            dims: self.dims,
            domain_min: self.domain.domain_min,
            domain_max: self.domain.domain_max,
            dx: self.dx,
            rest_density: self.liquid.rest_density,
            viscosity: self.liquid.viscosity,
            preset: self.liquid.preset,
            overlap_min: ds.overlap_min,
            overlap_size: ds.overlap_size,
        })
    }

    /// GPU view into the live liquid velocity, occupancy, particle, and
    /// porous-infiltration buffers.
    #[must_use]
    pub fn coupling_view(&self) -> LiquidCouplingView<'_> {
        let (ov_min, ov_size) = self
            .dynamic_solid
            .as_ref()
            .map_or(([0; 3], [0; 3]), |d| (d.overlap_min, d.overlap_size));
        LiquidCouplingView {
            ctx: &self.ctx,
            grid_vel: &self.grid.vel,
            grid_vel_prev: &self.grid.vel_prev,
            obs_sdf: &self.grid.obs_sdf,
            particles: &self.particles,
            impact_accum: self.dynamic_solid.as_ref().map(|d| &d.impact_accum),
            infil_mass: self.dynamic_solid.as_ref().map(|d| &d.infil_mass),
            infil_heat: self.dynamic_solid.as_ref().map(|d| &d.infil_heat),
            dims: self.dims,
            face_dims: self.face_dims,
            overlap_min: ov_min,
            overlap_size: ov_size,
            domain_min: self.domain.domain_min,
            domain_max: self.domain.domain_max,
            dx: self.dx,
            rest_density: self.liquid.rest_density,
            viscosity: self.liquid.viscosity,
            preset: self.liquid.preset,
            frame_dt: self.domain.frame_dt(),
            particle_count: self.particle_count,
        }
    }

    /// Grows the lower collider primitive slab when the uploaded collider set
    /// needs more slots than the current allocation. Mesh BVH nodes stay above
    /// the slab and are re-uploaded by the mesh uploader after this returns.
    fn ensure_collider_slab(&mut self, needed: usize) -> FluidResult<()> {
        let needed = needed.max(1);
        if needed <= self.collider_slab as usize {
            return Ok(());
        }
        let stride = size_of::<GpuColliderPrim>() as u64;
        let needed_bytes = u64::try_from(needed)
            .map_err(|_| FluidError::InvalidConfig("collider count overflows u64".into()))?
            .saturating_mul(stride);
        let device = &self.ctx.device;
        let limits = device.limits();
        let max_bytes = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        let max_count = max_bytes
            .checked_div(stride)
            .unwrap_or(0)
            .min(u64::from(u32::MAX)) as usize;
        if needed > max_count {
            return Err(FluidError::MemoryBudgetExceeded {
                requested_bytes: needed_bytes,
                budget_bytes: max_bytes,
                context: "liquid collider primitive slab exceeds GPU adapter limit".into(),
            });
        }
        let initial = MAX_LIQUID_COLLIDERS.max(1);
        let mut capacity = needed.max(initial);
        if let Some(next) = capacity.checked_next_power_of_two() {
            capacity = next;
        }
        let capacity = capacity.min(max_count).max(needed);
        let bytes = (capacity as u64).saturating_mul(stride);
        let old_size = self.collider_prims.size();
        let requested_bytes = self
            .resident_bytes
            .saturating_add(bytes)
            .saturating_sub(old_size);
        let budget_bytes = self.domain.memory_budget.max_vram_bytes;
        if requested_bytes > budget_bytes {
            return Err(FluidError::MemoryBudgetExceeded {
                requested_bytes,
                budget_bytes,
                context: "liquid collider primitive slab".into(),
            });
        }
        let buffer = create_buffer(
            device,
            "ba-fluid liquid collider prims",
            bytes,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            max_bytes,
        )?;
        let layout = self.pipelines.advect.get_bind_group_layout(0);
        self.binds.collider = collider_bindings(
            device,
            &layout,
            self.max_substeps,
            &BindingContext {
                particles: &self.particles,
                sort_scratch: &self.sort_scratch,
                sort_keys: &self.sort_keys,
                whitewater: &self.whitewater,
                use_secondaries: self.whitewater_capacity > 0,
                counters: &self.counters,
                collider_prims: &buffer,
                grid: &self.grid,
                uniforms: &self.uniforms,
                stride: self.uniform_stride,
            },
        );
        self.collider_prims = buffer;
        self.collider_slab = u32::try_from(capacity).map_err(|_| {
            FluidError::InvalidConfig("collider slab capacity exceeds u32::MAX".into())
        })?;
        self.resident_bytes = requested_bytes;
        Ok(())
    }

    /// Grow the primitive binding once for the bind-space BVHs. Compile
    /// the contact pass only for keyed meshes. The existing layout fits
    /// the eight storage bindings guaranteed on baseline devices.
    fn upload_meshes(
        &mut self,
        colliders: &[Collider],
        prims: &mut [GpuColliderPrim],
    ) -> FluidResult<()> {
        let keyed_count: u64 = colliders
            .iter()
            .filter_map(Collider::keyed_mesh)
            .map(|m| m.triangles.len() as u64)
            .sum();
        let domain_cull = Some((
            self.domain.domain_min,
            self.domain.domain_max,
            4.0 * self.dx,
        ));
        let mut built_deform: Vec<(usize, crate::collider::DeformingBvh)> = Vec::new();
        let mut deform_count = 0u64;
        for (collider_index, collider) in colliders.iter().enumerate() {
            if let Some(mesh) = collider.deforming_mesh() {
                let bvh = crate::collider::DeformingBvh::new_in_domain(mesh, domain_cull)?;
                deform_count =
                    deform_count.saturating_add((bvh.node_count() as u64).saturating_mul(2));
                built_deform.push((collider_index, bvh));
            }
        }
        let count = keyed_count.saturating_add(deform_count);
        if count == 0 {
            self.mesh_roots.clear();
            self.deforming_meshes.clear();
            return Ok(());
        }
        let stride = size_of::<GpuColliderPrim>() as u64;
        let bytes = u64::from(self.collider_slab)
            .saturating_add(count)
            .saturating_mul(stride);
        if bytes > u64::from(u32::MAX).saturating_mul(stride) {
            return Err(FluidError::InvalidGeometry(
                "moving mesh BVH exceeds 32-bit primitive indexing".into(),
            ));
        }
        let device = &self.ctx.device;
        if bytes > self.collider_prims.size() {
            let requested_bytes = self
                .resident_bytes
                .saturating_add(bytes)
                .saturating_sub(self.collider_prims.size());
            let budget_bytes = self.domain.memory_budget.max_vram_bytes;
            if requested_bytes > budget_bytes {
                return Err(FluidError::MemoryBudgetExceeded {
                    requested_bytes,
                    budget_bytes,
                    context: "moving mesh BVH".into(),
                });
            }
            let limits = device.limits();
            let buffer = create_buffer(
                device,
                "moving mesh BVH",
                bytes,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                limits
                    .max_buffer_size
                    .min(limits.max_storage_buffer_binding_size),
            )?;
            let layout = self.pipelines.advect.get_bind_group_layout(0);
            if self.pipelines.mesh_contacts.is_none() {
                let module = compile_module(&self.ctx, "keyed mesh", crate::shaders::COLLIDER_SDF)?;
                let pl = pipeline_layout(device, "moving mesh", &layout);
                self.pipelines.mesh_contacts = Some(build_pipeline(
                    device,
                    "mesh contacts",
                    &pl,
                    &module,
                    "mesh_contacts",
                )?);
            }
            self.binds.collider = collider_bindings(
                device,
                &layout,
                self.max_substeps,
                &BindingContext {
                    particles: &self.particles,
                    sort_scratch: &self.sort_scratch,
                    sort_keys: &self.sort_keys,
                    whitewater: &self.whitewater,
                    use_secondaries: self.whitewater_capacity > 0,
                    counters: &self.counters,
                    collider_prims: &buffer,
                    grid: &self.grid,
                    uniforms: &self.uniforms,
                    stride: self.uniform_stride,
                },
            );
            self.collider_prims = buffer;
            self.resident_bytes = requested_bytes;
        }
        let mut base = self.collider_slab;
        self.mesh_roots.clear();
        self.deforming_meshes.clear();
        let frame_dt = self.domain.frame_dt();
        for (slot, (collider_index, collider)) in colliders
            .iter()
            .enumerate()
            .filter(|(_, c)| c.has_descriptor())
            .enumerate()
        {
            if let Some(mesh) = collider.keyed_mesh() {
                let nodes = crate::collider::collision_nodes(mesh, base);
                if nodes.is_empty() {
                    return Err(FluidError::InvalidGeometry("empty moving mesh BVH".into()));
                }
                self.ctx.queue.write_buffer(
                    &self.collider_prims,
                    u64::from(base) * stride,
                    cast_slice(&nodes),
                );
                self.mesh_roots.push((slot, base));
                prims[slot].kind_flags[2] = base;
                base = u32::try_from(
                    u64::from(base).saturating_add(nodes.len() as u64),
                )
                .map_err(|_| {
                    FluidError::InvalidGeometry("moving mesh BVH offset overflow".into())
                })?;
            } else if let Some(mesh) = collider.deforming_mesh() {
                let pos = built_deform
                    .iter()
                    .position(|(idx, _)| *idx == collider_index)
                    .expect("deforming bvh prebuilt above");
                let (_, mut bvh) = built_deform.swap_remove(pos);
                if bvh.is_empty() {
                    prims[slot].kind_flags[2] = u32::MAX;
                    continue;
                }
                bvh.refit_step(mesh, 1, frame_dt);
                let mut scratch = Vec::with_capacity(bvh.node_count() * 2);
                bvh.pack_fluid_nodes(base, &mut scratch);
                let used = u32::try_from(scratch.len()).map_err(|_| {
                    FluidError::InvalidGeometry("deforming mesh BVH exceeds 32-bit index".into())
                })?;
                self.ctx.queue.write_buffer(
                    &self.collider_prims,
                    u64::from(base) * stride,
                    cast_slice(&scratch),
                );
                self.mesh_roots.push((slot, base));
                prims[slot].kind_flags[2] = base;
                self.deforming_meshes.push(DeformingMeshSlot {
                    collider_index,
                    prim_slot: slot,
                    base,
                    bvh,
                    scratch,
                    last_end_frame: Some(1),
                });
                base = base.checked_add(used).ok_or_else(|| {
                    FluidError::InvalidGeometry("deforming mesh BVH offset overflow".into())
                })?;
            }
        }
        Ok(())
    }

    /// Upload rigid descriptors, keyed mesh BVHs and the frozen CPU band.
    pub fn upload_colliders(&mut self, colliders: &[Collider]) -> FluidResult<()> {
        let mut prims = pack_colliders(colliders)?;
        let animated = colliders
            .iter()
            .any(|c| c.enabled && (c.keyframes.len() > 1 || c.is_deforming_animated()));
        let slab_needed = if animated {
            colliders.len().saturating_mul(self.max_substeps as usize)
        } else {
            prims.len()
        };
        self.ensure_collider_slab(slab_needed)?;
        self.upload_meshes(colliders, &mut prims)?;
        wetting::assign_ranges(&self.charts, &mut prims);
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
        self.collider_count = u32::try_from(prims.len()).unwrap_or(u32::MAX);

        // Rasterizing the mesh band costs one full-grid allocation, so only do
        // it when the collider set actually carries a triangle mesh.
        let has_mesh = colliders.iter().any(|collider| {
            collider.enabled
                && collider.keyframes.is_empty()
                && matches!(&collider.shape, ColliderShape::TriangleMesh(_))
        });
        let real_cells = u64::from(self.real_dims[0])
            .saturating_mul(u64::from(self.real_dims[1]))
            .saturating_mul(u64::from(self.real_dims[2]));
        let mut band_valid = false;
        if has_mesh {
            let (sdf, velocity, any_mesh) = voxelize_triangle_meshes_cpu(&self.domain, colliders);
            band_valid = any_mesh
                && u64::try_from(sdf.len()).unwrap_or(u64::MAX) == real_cells
                && u64::try_from(velocity.len()).unwrap_or(u64::MAX) == real_cells;
            if band_valid {
                self.write_padded_band(&sdf, &velocity)?;
            }
        }
        self.cpu_band = band_valid;
        self.animated = colliders
            .iter()
            .any(|c| c.enabled && (c.keyframes.len() > 1 || c.is_deforming_animated()));
        if self.cpu_band && (self.animated || self.dynamic_solid.is_some()) {
            self.snapshot_mesh_band()?;
        } else {
            self.mesh_band = None;
        }
        self.collider_signature = collider_signature(colliders);
        self.colliders_dirty = true;
        self.colliders_need_reupload = false;
        Ok(())
    }

    /// Appends particles to the GPU buffer and returns the **new total**.
    ///
    /// Each particle is sanitized before upload: non-finite positions,
    /// velocities and APIC rows are zeroed, a non-positive or non-finite mass
    /// becomes `1.0`, a non-positive volume becomes one voxel (`dx^3`), and the
    /// activity flag is mirrored into both lanes the shaders disagree about
    /// (`c2_flags.x` is read as a float flag by `liquid_g2p.wgsl`, while
    /// `liquid_p2g.wgsl` bitcasts `c2_flags.w`).
    ///
    /// The fastest appended particle also raises `last_max_speed`, which is the
    /// characteristic speed of the next frame's CFL substep count. Without it a
    /// brand-new high-speed jet would step frame 0 with a single substep (the
    /// previous frame measured 0 m/s) and tunnel straight through thin walls.
    ///
    /// # Errors
    ///
    /// [`FluidError::BufferOverflow`] when the particles do not fit in
    /// `liquid.max_particles`.
    pub fn append_particles(&mut self, new_particles: &[GpuParticle]) -> FluidResult<u32> {
        if new_particles.is_empty() {
            return Ok(self.particle_count);
        }
        let needed = u64::from(self.particle_count)
            .saturating_add(u64::try_from(new_particles.len()).unwrap_or(u64::MAX));
        if needed > u64::from(self.max_particles) {
            return Err(FluidError::BufferOverflow {
                kind: "particles",
                needed,
                capacity: u64::from(self.max_particles),
            });
        }

        let mut packed = Vec::with_capacity(new_particles.len());
        let mut batch_max_speed = 0.0f32;
        for particle in new_particles {
            let particle = normalize_particle(*particle, self.default_particle_volume);
            batch_max_speed = batch_max_speed.max(particle_speed(&particle));
            packed.push(particle);
        }
        let offset = u64::from(self.particle_count) * PARTICLE_STRIDE;
        self.queue()
            .write_buffer(&self.particles, offset, cast_slice(&packed));
        self.particle_count = u32::try_from(needed).unwrap_or(self.max_particles);
        self.last_max_speed = self.last_max_speed.max(batch_max_speed);
        Ok(self.particle_count)
    }

    /// Replaces the active particle prefix with `particles`.
    ///
    /// The GPU particle buffer keeps its existing capacity of
    /// [`Self::max_particles`]; every particle is sanitized exactly as in
    /// [`Self::append_particles`]. Stale narrow-band volumes, counters and
    /// Morton scratch are cleared so the next step starts from only the new
    /// particle set.
    ///
    /// # Errors
    ///
    /// [`FluidError::BufferOverflow`] when `particles` exceeds
    /// `liquid.max_particles`.
    pub fn replace_particles(&mut self, particles: &[GpuParticle]) -> FluidResult<()> {
        let count = u32::try_from(particles.len()).map_err(|_| FluidError::BufferOverflow {
            kind: "particles",
            needed: particles.len() as u64,
            capacity: u64::from(self.max_particles),
        })?;
        if count > self.max_particles {
            return Err(FluidError::BufferOverflow {
                kind: "particles",
                needed: u64::from(count),
                capacity: u64::from(self.max_particles),
            });
        }
        let mut packed = Vec::with_capacity(particles.len());
        let mut max_speed = 0.0f32;
        for particle in particles {
            let particle = normalize_particle(*particle, self.default_particle_volume);
            max_speed = max_speed.max(particle_speed(&particle));
            packed.push(particle);
        }
        if !packed.is_empty() {
            self.queue()
                .write_buffer(&self.particles, 0, cast_slice(&packed));
        }
        self.particle_count = count;
        self.last_max_speed = max_speed;
        if let Some(stats) = self.last_stats.band.as_mut() {
            *stats = BandStats::default();
        }
        self.last_stats.particle_count = count;

        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ba-fluid-gpu liquid particle replacement"),
            });
        encoder.clear_buffer(&self.counters, 0, Some(size_of::<GpuCounters>() as u64));
        encoder.clear_buffer(&self.sort_scratch, 0, None);
        encoder.clear_buffer(&self.sort_keys, 0, None);
        if let Some(band) = &self.band {
            encoder.clear_buffer(&band.cells, 0, None);
            encoder.clear_buffer(&band.stats, 0, None);
        }
        self.queue().submit(Some(encoder.finish()));
        Ok(())
    }

    /// Shifts the moving window so its center tracks `desired_center_local`.
    ///
    /// The shift snaps to exact integer cells. When the window does not move,
    /// this returns zero-shift statistics without touching GPU state. A move
    /// keeps every interior particle's inertial world position and velocity
    /// untouched, compacts dead and open-face-escaped particles, clamps closed
    /// walls, damps open-face backflow, re-anchors whitewater drop coordinates,
    /// clears pressure/grid transients and forces colliders to be re-voxelized
    /// at the new origin on the next step.
    ///
    /// # Errors
    ///
    /// [`FluidError::InvalidConfig`] when `desired_center_local` is not finite,
    /// or any read-back/write error from the GPU.
    pub fn shift_domain_to_center(
        &mut self,
        desired_center_local: [f32; 3],
        window_cfg: &WindowConfig,
    ) -> FluidResult<WindowShiftStats> {
        if desired_center_local.iter().any(|c| !c.is_finite()) {
            return Err(FluidError::InvalidConfig(format!(
                "window center {desired_center_local:?} must be finite"
            )));
        }
        let delta = self.window.compute_delta(desired_center_local, self.dx);
        if delta == [0, 0, 0] {
            let (new_min, new_max) = self.window.current_bounds(self.dx);
            return Ok(WindowShiftStats {
                shift_cells: [0; 3],
                total_offset_cells: self.window.cell_offset,
                shift_events: self.window.shift_events,
                new_min,
                new_max,
                ..WindowShiftStats::default()
            });
        }

        let mut particles = self.read_particles()?;
        let (new_min, new_max) = self.window.apply_delta(delta, self.dx);
        self.domain.domain_min = new_min;
        self.domain.domain_max = new_max;
        let (culled_particles, damped_particles) =
            window::reconcile_particles_for_window(
                &mut particles,
                new_min,
                new_max,
                self.dx,
                &self.domain.boundaries,
                window_cfg.sponge_cells,
                window_cfg.sponge_strength,
                window_cfg.outflow_only,
                delta,
            );
        self.replace_particles(&particles)?;
        self.reconcile_whitewater_for_window(delta)?;

        self.pressure_initialized = false;
        self.collider_signature = FNV_OFFSET;
        self.colliders_dirty = true;
        self.colliders_need_reupload = true;
        self.cpu_band = false;
        self.animated = false;
        self.mesh_band = None;

        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ba-fluid-gpu liquid window shift"),
            });
        for buffer in [
            &self.grid.fixed,
            &self.grid.vel,
            &self.grid.vel_prev,
            &self.grid.vel_rhs,
            &self.grid.pressure,
            &self.grid.sigma,
            &self.grid.tiles,
            &self.grid.tile_args,
        ] {
            encoder.clear_buffer(buffer, 0, None);
        }
        self.queue().submit(Some(encoder.finish()));

        Ok(WindowShiftStats {
            shift_cells: delta,
            total_offset_cells: self.window.cell_offset,
            shift_events: self.window.shift_events,
            culled_particles,
            damped_particles,
            new_min,
            new_max,
        })
    }

    /// Re-anchors packed whitewater drops from the old window to the shifted one.
    fn reconcile_whitewater_for_window(&mut self, delta: [i64; 3]) -> FluidResult<u32> {
        if self.whitewater_capacity == 0 || self.last_stats.whitewater_count == 0 {
            return Ok(self
                .last_stats
                .whitewater_count
                .min(self.whitewater_capacity));
        }
        let capacity = self.whitewater_capacity as usize;
        let mut pool = self
            .ctx
            .read_buffer_typed::<PackedDrop>(&self.whitewater, capacity)?;
        let dims = self.dims.map(f64::from);
        let mut survivors = 0u32;
        let mut changed = false;
        for drop in &mut pool {
            if drop[4] >> 16 == 0 {
                continue;
            }
            let mut alive = true;
            for axis in 0..3 {
                let raw = drop[axis];
                let quant = f64::from(raw & 0x000f_ffff);
                let cell = quant * (dims[axis] / 1_048_575.0);
                let shifted = cell - delta[axis] as f64;
                if shifted < 0.0 || shifted > dims[axis] {
                    alive = false;
                    break;
                }
                let new_q = ((shifted / dims[axis]).clamp(0.0, 1.0) * 1_048_575.0).round() as u32;
                let new_q = new_q.min(0x000f_ffff);
                drop[axis] = (raw & !0x000f_ffff) | new_q;
            }
            if alive {
                survivors = survivors.saturating_add(1);
            } else {
                // Zero lifetime marks the slot as a hole for shader and host readers.
                drop[4] = 0;
            }
            changed = true;
        }
        if changed {
            self.queue()
                .write_buffer(&self.whitewater, 0, cast_slice(&pool));
        }
        self.last_stats.whitewater_count = survivors;
        Ok(survivors)
    }

    /// Advances the simulation by one frame.
    ///
    /// The frame is split into `min_substeps..=max_substeps` CFL-clamped
    /// substeps; every substep is encoded into one [`wgpu::CommandEncoder`] and
    /// the whole frame is submitted once, with one counter read-back.
    ///
    /// # Errors
    ///
    /// * [`FluidError::InvalidConfig`] for a non-finite `time_s` or a degenerate
    ///   frame delta.
    /// * [`FluidError::InvalidGeometry`] from [`Collider::validate`] when the
    ///   collider set changed.
    /// * [`FluidError::GpuExecution`] if a device poll or read-back fails.
    pub fn step_frame(
        &mut self,
        frame_index: u32,
        time_s: f32,
        colliders: &[Collider],
    ) -> FluidResult<StepStats> {
        self.step_with_inlets_inner(frame_index, time_s, colliders, false, 0.0, |_, _, _, _| {
            Ok(())
        })
    }

    /// Same as [`Self::step_frame`], for callers (such as [`FluidSession`]) that
    /// already guarantee `colliders` match the last [`Self::upload_colliders`].
    pub(crate) fn step_frame_synced(
        &mut self,
        frame_index: u32,
        time_s: f32,
        colliders: &[Collider],
    ) -> FluidResult<StepStats> {
        self.step_with_inlets_inner(frame_index, time_s, colliders, true, 0.0, |_, _, _, _| {
            Ok(())
        })
    }

    /// One upload in order of crossing. Per-substep uniforms expose only
    /// the prefix that was born before that substep began. The final
    /// interval is already at the export time and must not drift twice.
    pub(crate) fn step_with_inlets(
        &mut self,
        frame_index: u32,
        time_s: f32,
        colliders: &[Collider],
        jet_speed: f32,
        emit: impl FnMut(u32, u32, &crate::phase::Palette, &mut Vec<GpuParticle>) -> FluidResult<()>,
    ) -> FluidResult<StepStats> {
        self.step_with_inlets_inner(frame_index, time_s, colliders, true, jet_speed, emit)
    }

    fn step_with_inlets_inner(
        &mut self,
        frame_index: u32,
        time_s: f32,
        colliders: &[Collider],
        colliders_synced: bool,
        jet_speed: f32,
        mut emit: impl FnMut(u32, u32, &crate::phase::Palette, &mut Vec<GpuParticle>) -> FluidResult<()>,
    ) -> FluidResult<StepStats> {
        let started = Instant::now();
        if !time_s.is_finite() {
            return Err(FluidError::InvalidConfig(format!(
                "time_s={time_s} must be finite"
            )));
        }
        if self.colliders_need_reupload {
            self.upload_colliders(colliders)?;
            self.colliders_need_reupload = false;
        } else if !colliders_synced && collider_signature(colliders) != self.collider_signature {
            self.upload_colliders(colliders)?;
        }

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
        let inlet_steps = (jet_speed * frame_dt / (self.domain.cfl * self.dx)).ceil() as u32;
        let requested_substeps = self.cfl_substeps(frame_dt).max(wall_steps).max(inlet_steps);
        // Never abort on fast moving/deforming colliders: when wall_steps exceeds
        // the per-submission uniform ring (`self.max_substeps`), chunk the frame
        // across sequential GPU submissions sharing the same `dt = frame_dt / substeps`.
        let substeps = self
            .cfl_substeps(frame_dt)
            .max(inlet_steps)
            .min(self.max_substeps)
            .max(wall_steps)
            .max(1);
        let dt = frame_dt / substeps as f32;
        let mut counts = vec![self.particle_count; substeps as usize];
        let mut births = Vec::new();
        if self.liquid.v6 && self.liquid.lip_inlet {
            for step in 0..substeps {
                counts[step as usize] = self.particle_count + births.len() as u32;
                emit(step, substeps, &self.palette, &mut births)?;
            }
            self.append_particles(&births)?;
        }
        // Fast path for completely dry frames (e.g. before the first emitter
        // fires): skip dense multi-substep collider voxelization, P2G, pressure
        // projection, and G2P while keeping coupling accumulators zeroed.
        if self.particle_count == 0
            && !self.has_grid_interior_liquid()
            && self.last_stats.whitewater_count == 0
            && self.charts.is_empty()
        {
            if let Some(ds) = &self.dynamic_solid {
                let mut enc =
                    self.ctx
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("ba-fluid-gpu dry frame clear"),
                        });
                enc.clear_buffer(&ds.impact_accum, 0, None);
                enc.clear_buffer(&ds.infil_mass, 0, None);
                enc.clear_buffer(&ds.infil_heat, 0, None);
                self.queue().submit(Some(enc.finish()));
            }
            let stats = StepStats {
                band: self.band.as_ref().map(|_| BandStats::default()),
                resident_bytes: self.resident_bytes
                    + self
                        .mesh_band
                        .as_ref()
                        .map_or(0, |b| b[0].size() + b[1].size())
                    + self.dynamic_solid.as_ref().map_or(0, |d| d.allocated_bytes),
                substeps,
                requested_substeps,
                primary_speed_clamps: 0,
                particle_count: 0,
                whitewater_count: 0,
                whitewater_rejected: 0,
                stuck_particles: 0,
                max_speed: 0.0,
                step_ms: started.elapsed().as_secs_f64() * 1000.0,
                overflow_flags: 0,
            };
            self.last_max_speed = jet_speed;
            self.last_stats = stats;
            self.drop_time = time_s + frame_dt;
            return Ok(stats);
        }
        let padded = padded_particle_count(self.particle_count).min(self.padded_capacity);

        // One-time frame-level preparations.
        if let Some(band) = &self.band {
            band.prepare(self, dt);
        }
        if self.padded_capacity > 1 && frame_index.is_multiple_of(SORT_INTERVAL_FRAMES) {
            self.write_sort_uniforms(self.particle_count, padded);
        }
        if let Some(ds) = &self.dynamic_solid {
            ds.prepare(
                self.queue(),
                self.dims,
                self.domain.domain_min,
                self.dx,
                self.liquid.rest_density,
                self.particle_count,
                self.collider_count > 0 || self.cpu_band,
                substeps,
                dt,
                self.domain.max_speed,
            );
        }
        if !self.charts.is_empty() {
            let charts = wetting::descriptors(&self.charts, &self.domain, frame_index + 1)?;
            self.queue()
                .write_buffer(&self.grid.wet_charts, 0, cast_slice(&charts));
        }

        let max_batch = if self.animated && self.collider_count > 0 {
            let cap = (self.collider_slab / self.collider_count).max(1);
            self.max_substeps.min(cap).max(1)
        } else {
            self.max_substeps.max(1)
        };
        let mut chunk_start = 0u32;
        while chunk_start < substeps {
            let chunk_len = (substeps - chunk_start).min(max_batch);
            self.write_sim_uniforms(
                chunk_start,
                chunk_len,
                substeps,
                frame_index,
                time_s,
                dt,
                &counts[chunk_start as usize..(chunk_start + chunk_len) as usize],
            );
            self.write_pressure_uniforms(dt);
            self.write_collider_uniforms(
                colliders,
                frame_index,
                chunk_start,
                chunk_len,
                substeps,
                sweep,
            )?;

            let mut encoder =
                self.ctx
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("ba-fluid-gpu liquid frame"),
                    });
            self.encode_frame(
                &mut encoder,
                frame_index,
                chunk_start,
                chunk_len,
                substeps,
                padded,
                &counts[chunk_start as usize..(chunk_start + chunk_len) as usize],
            );
            self.queue().submit(Some(encoder.finish()));

            self.colliders_dirty = false;
            if self.liquid.pressure_iters > 0 {
                self.pressure_initialized = true;
            }
            if let Some(t) = &self.timing {
                t.report(&self.ctx)?;
            }
            chunk_start += chunk_len;
        }
        let (counters, summary) = self.read_counters()?;
        let band = self.band.as_ref().map(|_| {
            let (n, stats) = BandStats::read(summary, self.dx);
            self.particle_count = n;
            stats
        });
        if counters.triangle_count != 0 || counters.active_cell_count != 0 {
            return Err(FluidError::InvalidState(format!(
                "DRY_WITNESS F{}: {} primary and {} droplet substep hits. Check gate seals and source timing.",
                frame_index + 1,
                counters.triangle_count,
                counters.active_cell_count
            )));
        }
        let max_speed = sanitize_speed(counters.max_speed_fixed);
        let stats = StepStats {
            band,
            resident_bytes: self.resident_bytes
                + self
                    .mesh_band
                    .as_ref()
                    .map_or(0, |b| b[0].size() + b[1].size())
                + self.dynamic_solid.as_ref().map_or(0, |d| d.allocated_bytes),
            substeps,
            requested_substeps,
            // Lane 4 is reserved for the active brick count in gas mode.
            primary_speed_clamps: counters.active_brick_count,
            particle_count: self.particle_count,
            whitewater_count: counters.whitewater_count.min(self.whitewater_capacity),
            whitewater_rejected: counters.vertex_count,
            stuck_particles: counters.stuck_particle_count,
            max_speed,
            step_ms: started.elapsed().as_secs_f64() * 1000.0,
            overflow_flags: counters.overflow_flags,
        };
        self.last_max_speed = max_speed.max(jet_speed);
        self.last_stats = stats;
        self.drop_time = time_s + frame_dt;
        Ok(stats)
    }

    /// Resets every simulation field, the particle/whitewater pools and the
    /// obstacle set. The configuration and the GPU allocations are kept.
    ///
    /// # Errors
    ///
    /// [`FluidError::GpuExecution`] when the reset pass cannot be encoded or the
    /// far-field obstacle initialization fails.
    pub fn reset(&mut self) -> FluidResult<()> {
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ba-fluid-gpu liquid reset"),
            });
        if let Some(band) = &self.band {
            encoder.clear_buffer(&band.cells, 0, None);
        }
        if self.whitewater_capacity > 0 {
            encoder.clear_buffer(&self.whitewater, 0, None);
        }
        for buffer in [
            &self.particles,
            &self.sort_scratch,
            &self.sort_keys,
            &self.grid.fixed,
            &self.grid.vel,
            &self.grid.vel_prev,
            &self.grid.vel_rhs,
            &self.grid.pressure,
            &self.grid.tiles,
            &self.grid.wet_hits,
            &self.grid.wet_state,
            &self.grid.obs_vel,
            &self.counters,
            &self.collider_prims,
        ] {
            encoder.clear_buffer(buffer, 0, None);
        }
        self.queue().submit(Some(encoder.finish()));

        self.write_obs_far()?;
        if let Some(ds) = &self.dynamic_solid {
            ds.reset(&self.ctx);
        }
        self.particle_count = 0;
        self.collider_count = 0;
        self.collider_signature = FNV_OFFSET;
        self.colliders_dirty = true;
        self.cpu_band = false;
        self.animated = false;
        self.mesh_roots.clear();
        self.deforming_meshes.clear();
        self.mesh_band = None;
        self.pressure_initialized = false;
        self.last_max_speed = 0.0;
        self.last_stats = StepStats::default();
        self.drop_time = 0.;
        self.window = WindowState::new(self.domain.domain_min, self.domain.domain_max);
        self.colliders_need_reupload = false;
        Ok(())
    }

    /// Reads the active particle prefix back to the host.
    ///
    /// # Errors
    ///
    /// [`FluidError::GpuExecution`] when the buffer cannot be mapped.
    pub fn read_particles(&self) -> FluidResult<Vec<GpuParticle>> {
        if self.particle_count == 0 {
            return Ok(Vec::new());
        }
        self.ctx.read_buffer_typed::<GpuParticle>(
            &self.particles,
            usize::try_from(self.particle_count).unwrap_or(usize::MAX),
        )
    }

    /// Reads the live whitewater particles back to the host.
    ///
    /// Dead slots (`pos_life.w <= 0`) are filtered out, so the result length is
    /// the number of spray / foam / bubble particles still alive.
    ///
    /// # Errors
    ///
    /// [`FluidError::GpuExecution`] when the buffer cannot be mapped.
    pub fn read_whitewater(&self) -> FluidResult<Vec<GpuWhitewater>> {
        let mut points = Vec::with_capacity(self.last_stats.whitewater_count as usize);
        self.visit_drops(|p| points.push(p.drop))?;
        Ok(points)
    }

    fn radius_limit(&self) -> f32 {
        (0.36 * self.dx)
            .min(self.liquid.whitewater.radius_max_m)
            .max(1e-5)
    }

    /// Solver-side encoding hints `(drop_time, radius_step, lifetime_cap)` that
    /// let `BFLD` v2 store whitewater radii, lifetimes, and derived remaining
    /// life bit-exactly in compact form.
    pub(crate) fn whitewater_cache_hints(&self) -> (f32, f32, f32) {
        (
            self.drop_time,
            self.radius_limit() / 4095.0,
            self.liquid.whitewater.lifetime_s,
        )
    }

    fn unpack_drop(&self, slot: usize, p: PackedDrop) -> Option<TrackedDrop> {
        let [x, y, z, vxy, vzt, birth] = p;
        if vzt >> 16 == 0 {
            return None;
        }
        let half = |bits: u32| half::f16::from_bits(bits as u16).to_f32();
        let cap = self.liquid.whitewater.lifetime_s;
        let duration = half(vzt >> 16);
        let lifetime = if duration < 0. {
            cap
        } else {
            duration.min(cap)
        };
        let born = f32::from_bits(birth);
        let age = (self.drop_time - born).max(0.);
        let life = lifetime - age;
        if life <= 0. {
            return None;
        }
        let dt = self.domain.frame_dt();
        let smooth = |t: f32| {
            let u = t.clamp(0., 1.);
            u * u * (3. - 2. * u)
        };
        let fade = smooth(age / (6. * dt)) * smooth(life / (12. * dt));
        let position = |i: usize| {
            let cell = (p[i] & 0xfffff) as f32 * (self.dims[i] as f32 / 1048575.);
            self.domain.domain_min[i] + self.dx * cell
        };
        Some(TrackedDrop {
            drop: GpuWhitewater {
                pos_life: [position(0), position(1), position(2), life],
                vel_kind: [
                    half(vxy),
                    half(vxy >> 16),
                    half(vzt),
                    ((x >> 27) & 3) as f32,
                ],
                meta: [
                    (z >> 20) as f32 * (self.radius_limit() / 4095.),
                    lifetime,
                    born,
                    slot as f32,
                ],
            },
            optical: [
                ((x >> 20) & 127) as f32 / 127.,
                ((y >> 20) & 511) as f32 * (self.dx / 128.),
                fade,
                ((x >> 29) | ((y >> 29) << 3)) as f32 / 63.,
            ],
        })
    }

    // A slot index is part of the public identity. Scan the full mapped
    // capacity in order: a live count is only a reservation hint.
    fn visit_drops(&self, mut visit: impl FnMut(TrackedDrop)) -> FluidResult<()> {
        if self.last_stats.whitewater_count == 0 {
            return Ok(());
        }
        self.ctx
            .with_buffer_bytes(&self.whitewater, self.whitewater.size(), |bytes| {
                let pool = bytemuck::try_cast_slice::<u8, PackedDrop>(bytes).map_err(|e| {
                    FluidError::GpuExecution(format!("invalid mapped whitewater: {e}"))
                })?;
                for (slot, &raw) in pool.iter().enumerate() {
                    if let Some(p) = self.unpack_drop(slot, raw) {
                        visit(p);
                    }
                }
                Ok(())
            })
    }

    pub(crate) fn optical_drops(
        &self,
    ) -> FluidResult<(Vec<GpuWhitewater>, crate::sequence::PointFields)> {
        let n = self.last_stats.whitewater_count as usize;
        let mut points = Vec::with_capacity(n);
        let mut fog = Vec::with_capacity(n);
        let mut film = Vec::with_capacity(n);
        let mut limit = Vec::with_capacity(n);
        let pitch = self.liquid.foam.voxel_pitch(self.dx);
        self.visit_drops(|p| {
            let [coverage, gap, envelope, fraction] = p.optical;
            let r = p.drop.meta[0];
            // Leave space for trilinear reconstruction beyond active VDB
            // voxel centres; a grazing film may have no safe fog support.
            let clear = (gap - self.dx * 0.001).max(0.);
            let dense = coverage.clamp(0., 1.);
            // Isolated menisci scatter through the film shader. Fade in
            // volumetric support only as the advected density accumulates.
            // No coverage discontinuity for sparse V6 rafts. Both the fade and
            // the reconciled film fraction still attenuate optical depth.
            let onset = if self.liquid.v6 { 0.0 } else { 0.2 };
            let t = ((dense - onset) / 0.5).clamp(0., 1.);
            let support =
                (0.92 * r + self.dx * 0.16 * dense).min(4. * pitch) * t * t * (3. - 2. * t);
            fog.push((support * envelope * fraction).min((clear - 3.0 * pitch).max(0.)));
            film.push((r * envelope * (1. - 0.10 * dense * fraction)).min(clear));
            limit.push(clear);
            points.push(p.drop);
        })?;
        Ok((
            points,
            vec![
                ("film_radius", film),
                ("fog_radius", fog),
                ("wall_limit", limit),
            ],
        ))
    }
    pub(crate) fn clear_receivers(&mut self) {
        self.charts.clear();
    }
    pub(crate) fn wetting_state(&self) -> FluidResult<Vec<[f32; 4]>> {
        self.ctx.read_buffer_typed(
            &self.grid.wet_state,
            (self.grid.wet_state.size() / 16) as usize,
        )
    }
}
impl GpuLiquidSolver {
    /// Queue shared by every submission of this solver.
    fn queue(&self) -> &wgpu::Queue {
        &self.ctx.queue
    }

    /// CFL request before applying the frame budget.
    ///
    /// The characteristic speed is the previous frame's measured maximum
    /// of primary centres after drift (`counters[6]`), floored at 1 mm/s
    /// so a fluid at rest still gets a finite CFL step
    /// and never forces the maximum substep count.
    ///
    /// Surface tension is an explicit force, so the step also stays under
    /// the capillary limit: at millimetre voxels a drop at rest would
    /// otherwise take one long step a frame and never round off.
    fn cfl_substeps(&self, frame_dt: f32) -> u32 {
        let speed = self.last_max_speed.max(1.0e-3);
        let dt_cfl = self.domain.cfl * self.dx / speed;
        let dt = self.capillary_dt().map_or(dt_cfl, |c| dt_cfl.min(c));
        ((frame_dt / dt).ceil() as u32).max(self.domain.min_substeps)
    }

    /// Largest stable step of the explicit surface-tension force,
    /// `sqrt(rho dx^3 / (2 pi sigma))` (Brackbill, Kothe and Zemach 1992),
    /// over every liquid of the palette. `None` without surface tension.
    fn capillary_dt(&self) -> Option<f32> {
        capillary_dt(
            self.dx,
            self.palette
                .recipes
                .iter()
                .map(|r| (r.physics.rest_density, r.physics.surface_tension)),
        )
    }

    // Capillary coupling is slower than the CFL-limited velocity kick.
    // Resolve it at least once per frame, at <= 1/120 s intervals when possible.
    fn cluster_interval(&self, step: u32, steps: u32) -> u32 {
        if !self.liquid.uses_foam() || self.liquid.foam.clumping <= 0. {
            return 0;
        }
        let period = ((steps as f32 * self.domain.fps / 120.).floor() as u32).clamp(1, steps);
        if step + 1 == steps || (step + 1).is_multiple_of(period) {
            step % period + 1
        } else {
            0
        }
    }

    /// Writes the three `GpuSimParams` slots of every substep:
    ///   slot 0: exact substep (with bit 16 set on the final substep for distinct stuck count)
    ///   slot 1: Red-Black viscosity parity 0 (red)
    ///   slot 2: Red-Black viscosity parity 1 (black)
    #[allow(clippy::too_many_arguments)]
    fn write_sim_uniforms(
        &self,
        chunk_start: u32,
        chunk_len: u32,
        total_substeps: u32,
        frame_index: u32,
        time_s: f32,
        dt: f32,
        counts: &[u32],
    ) {
        let stride = self.uniform_stride as usize;
        let mut data = vec![0u8; 3 * stride * chunk_len as usize];
        let mut params = self.sim_params(0, frame_index, time_s, dt);
        for substep in 0..chunk_len {
            let global_step = chunk_start + substep;
            let base = substep as usize * 3 * stride;
            params.grid_dims[3] = counts[substep as usize];
            params.extra[0] = time_s + dt * global_step as f32;
            let last = (u32::from(global_step + 1 == total_substeps) << 16)
                | (self.cluster_interval(global_step, total_substeps) << 17);
            for (slot, code) in [global_step | last, 0, 1].into_iter().enumerate() {
                params.bounds_flags[1] = code;
                let start = base + slot * stride;
                data[start..start + size_of::<GpuSimParams>()].copy_from_slice(bytes_of(&params));
            }
        }
        self.queue().write_buffer(&self.uniforms.sim, 0, &data);
    }

    /// `GpuSimParams` for one substep (field order matches the WGSL blocks).
    fn sim_params(
        &self,
        substep_index: u32,
        frame_index: u32,
        time_s: f32,
        dt: f32,
    ) -> GpuSimParams {
        let adhesion = &self.liquid.adhesion;
        let adhesion_strength = if adhesion.enabled {
            adhesion.strength
        } else {
            0.0
        };
        let contact_cos = adhesion.contact_angle_deg.to_radians().cos();
        let whitewater = &self.liquid.whitewater;
        let max_whitewater = self.whitewater_capacity as f32;

        let witness = self
            .domain
            .dry_witness
            .filter(|region| frame_index < region.through);
        let foam = self.liquid.foam;
        let palette = &self.palette;
        GpuSimParams {
            foam_a: [
                foam.trapped_air_rate,
                foam.crest_threshold,
                foam.edge_affinity,
                foam.edge_shear_threshold,
            ],
            foam_b: [
                foam.vorticity_threshold,
                foam.clumping,
                foam.dissolve_rate_s,
                if self.liquid.uses_foam() {
                    foam.bubble_radius_mm
                } else {
                    0.
                },
            ],
            densities: if palette.mixed() {
                palette.column(|r| r.physics.rest_density)
            } else {
                [0.; 4]
            },
            viscosities: palette.column(|r| r.physics.viscosity),
            exponents: palette.column(|r| r.physics.shear_thinning_index),
            yields: palette.column(|r| r.physics.yield_stress),
            tensions: palette.column(|r| r.physics.surface_tension),
            mixing: palette.column(|r| r.physics.mixing_rate),
            zero_mu: palette.column(|r| r.physics.viscosity_zero.unwrap_or_default()),
            inf_mu: palette.column(|r| r.physics.viscosity_inf.unwrap_or_default()),
            seconds: palette.column(|r| r.physics.carreau().map_or(0., |p| p.2)),
            witness_min: witness.map_or([0.0; 4], |w| [w.min[0], w.min[1], w.min[2], 1.0]),
            witness_max: witness.map_or([0.0, 0.0, 0.0, whitewater.radius_max_m], |w| {
                [w.max[0], w.max[1], w.max[2], whitewater.radius_max_m]
            }),
            grid_dims: [
                self.dims[0],
                self.dims[1],
                self.dims[2],
                self.particle_count,
            ],
            domain_min_dx: [
                self.domain.domain_min[0],
                self.domain.domain_min[1],
                self.domain.domain_min[2],
                self.dx,
            ],
            domain_max_inv_dx: [
                self.domain.domain_max[0],
                self.domain.domain_max[1],
                self.domain.domain_max[2],
                self.inv_dx,
            ],
            gravity_dt: [
                self.domain.gravity[0],
                self.domain.gravity[1],
                self.domain.gravity[2],
                dt,
            ],
            fluid_phys: [
                self.liquid.rest_density,
                self.liquid.bulk_modulus,
                self.liquid.viscosity,
                self.liquid.surface_tension,
            ],
            rheology: [
                self.liquid.shear_thinning_index,
                self.liquid.yield_stress,
                self.liquid.flip_ratio,
                self.domain.max_speed,
            ],
            adhesion_a: [
                adhesion_strength,
                contact_cos,
                adhesion.wall_friction,
                adhesion.detach_velocity,
            ],
            adhesion_b: [
                adhesion.rivulet_anisotropy,
                adhesion.band_voxels,
                adhesion.pin_noise,
                adhesion.kinetic_friction_ratio,
            ],
            whitewater_cfg: [
                whitewater.velocity_threshold,
                whitewater.crest_threshold,
                whitewater.air_drag,
                max_whitewater,
            ],
            force_field: [
                self.domain.wind[0],
                self.domain.wind[1],
                self.domain.wind[2],
                self.domain.vortex_strength,
            ],
            bounds_flags: [
                self.closed_mask
                    | (u32::from(self.liquid.v6) << 10)
                    | (u32::from(self.last_stats.whitewater_rejected > 0) << 9)
                    | if self.collider_count == 0 && !self.cpu_band && self.dynamic_solid.is_none()
                    {
                        1 << 8
                    } else {
                        0
                    },
                substep_index,
                frame_index,
                self.max_particles,
            ],
            extra: [
                time_s,
                whitewater.radius_min_m,
                adhesion.yield_stress,
                whitewater.lifetime_s,
            ],
        }
    }

    /// Keep the requested sweeps exact. Exchange halos every pair in
    /// the high-accuracy regime; long modes converge faster than with
    /// stale tile boundaries. Batch 2-3 local pairs for short solves.
    fn local_iterations(&self) -> u32 {
        if self.liquid.pressure_iters > 32 {
            return 1;
        }
        if self.liquid.pressure_iters.is_multiple_of(3) {
            3
        } else if self.liquid.pressure_iters.is_multiple_of(2) {
            2
        } else {
            1
        }
    }

    /// Writes the Red-Black pressure slots (parity 0 and 1) for one substep.
    fn write_pressure_uniforms(&self, dt: f32) {
        let queue = self.queue();
        for parity in 0..2u32 {
            let params = self.pressure_params(dt, parity);
            queue.write_buffer(
                &self.uniforms.pressure,
                u64::from(parity) * self.uniform_stride,
                bytes_of(&params),
            );
        }
    }

    /// `GpuPressureParams` for one Red-Black parity (`mode = 0`: liquid MAC free-surface).
    fn pressure_params(&self, dt: f32, parity: u32) -> GpuPressureParams {
        GpuPressureParams {
            grid_dims: [self.dims[0], self.dims[1], self.dims[2], 0],
            domain_dx: [self.dx, self.inv_dx, dt, self.liquid.rest_density],
            solver: [
                self.liquid.sor_omega,
                self.domain.max_speed,
                -(-dt / 0.04).exp_m1() / dt,
                if self.palette.mixed() {
                    self.palette
                        .recipes
                        .iter()
                        .map(|p| p.physics.rest_density)
                        .fold(f32::INFINITY, f32::min)
                } else {
                    0.
                },
            ],
            flags: [
                self.open_mask,
                if self.liquid.v6 { parity + 2 } else { parity },
                u32::from(self.pressure_initialized && (!self.liquid.v6 || parity == 0)),
                if self.liquid.v6 {
                    self.liquid.surface_tension.to_bits()
                } else {
                    self.local_iterations()
                },
            ],
        }
    }

    /// Writes the Morton key slot and every bitonic step slot of this frame.
    fn write_sort_uniforms(&self, count: u32, padded: u32) {
        if count <= 1 || !self.liquid.enable_morton_sort {
            return;
        }
        let queue = self.queue();
        let keys = GpuSortParams {
            counts: [count, padded, 0, 0],
            domain_min_inv_dx: [
                self.domain.domain_min[0],
                self.domain.domain_min[1],
                self.domain.domain_min[2],
                self.inv_dx,
            ],
            grid_dims: [self.dims[0], self.dims[1], self.dims[2], 0],
        };
        queue.write_buffer(&self.uniforms.sort, 0, bytes_of(&keys));
        for (index, (k_stage, j_step)) in bitonic_steps(padded).into_iter().enumerate() {
            let params = GpuSortParams {
                counts: [count, padded, k_stage, j_step],
                ..keys
            };
            queue.write_buffer(
                &self.uniforms.sort,
                u64::try_from(index + 1).unwrap_or(u64::MAX) * self.uniform_stride,
                bytes_of(&params),
            );
        }
    }

    /// Fill non-overlapping slots: queue writes all precede the command
    /// buffer, so reusing slot zero would freeze the whole frame at its end.
    fn write_collider_uniforms(
        &mut self,
        colliders: &[Collider],
        frame: u32,
        chunk_start: u32,
        chunk_len: u32,
        total_steps: u32,
        sweep: f32,
    ) -> FluidResult<()> {
        let frame_dt = self.domain.frame_dt();
        let end_frame = frame.saturating_add(1);
        let stride = size_of::<GpuColliderPrim>() as u64;
        for entry in &mut self.deforming_meshes {
            if entry.last_end_frame == Some(end_frame) {
                continue;
            }
            if let Some(mesh) = colliders
                .get(entry.collider_index)
                .and_then(Collider::deforming_mesh)
            {
                entry.bvh.refit_step(mesh, end_frame, frame_dt);
                entry.bvh.pack_fluid_nodes(entry.base, &mut entry.scratch);
                self.ctx.queue.write_buffer(
                    &self.collider_prims,
                    u64::from(entry.base) * stride,
                    cast_slice(&entry.scratch),
                );
                entry.last_end_frame = Some(end_frame);
            }
        }
        let mut prims = Vec::new();
        let slab_capacity = self.collider_slab as usize;
        let animated_prims = (self.collider_count as usize).saturating_mul(chunk_len as usize);
        if self.animated && animated_prims > slab_capacity {
            return Err(FluidError::InvalidConfig(format!(
                "animated collider substeps need {animated_prims} primitives, slab holds {slab_capacity}"
            )));
        }
        let inv_dt = if frame_dt.is_finite() && frame_dt > 0.0 {
            1.0 / frame_dt
        } else {
            0.0
        };
        for substep in 0..chunk_len {
            let global_step = chunk_start + substep;
            let base = prims.len() as u32;
            if self.animated {
                let alpha = (global_step + 1) as f32 / total_steps as f32;
                let end = f64::from(frame) + f64::from(global_step + 1) / f64::from(total_steps);
                prims.extend(
                    colliders
                        .iter()
                        .filter_map(|c| c.primitive_at(end, frame_dt)),
                );
                for &(slot, root) in &self.mesh_roots {
                    prims[base as usize + slot].kind_flags[2] = root;
                }
                for entry in &self.deforming_meshes {
                    let p = &mut prims[base as usize + entry.prim_slot];
                    p.p0[0] = alpha;
                    p.p0[1] = inv_dt;
                }
                wetting::assign_ranges(&self.charts, &mut prims[base as usize..]);
            }
            let params = GpuColliderParams {
                grid_dims: [
                    self.dims[0],
                    self.dims[1],
                    self.dims[2],
                    self.collider_count,
                ],
                domain_min_dx: [
                    self.domain.domain_min[0],
                    self.domain.domain_min[1],
                    self.domain.domain_min[2],
                    self.dx,
                ],
                flags: [
                    u32::from(self.cpu_band)
                        | (u32::from(!self.mesh_roots.is_empty()) << 1)
                        | (u32::from(self.dynamic_solid.is_some()) << 2),
                    base,
                    (sweep / total_steps as f32).to_bits(),
                    wetting::split(&self.charts),
                ],
            };
            self.queue().write_buffer(
                &self.uniforms.collider,
                u64::from(substep) * self.uniform_stride,
                bytes_of(&params),
            );
        }
        if !prims.is_empty() {
            self.queue()
                .write_buffer(&self.collider_prims, 0, cast_slice(&prims));
        }
        Ok(())
    }

    /// Execute the production cut-cell projection. The wave regression
    /// drives this exact path and measures the result independently.
    fn project(&self, pass: &mut wgpu::ComputePass<'_>, stage: usize) {
        let [tx, ty, tz] = self.tile_dims;
        let faces = (self.face_groups.0, self.face_groups.1, 1);
        if self.liquid.pressure_iters > 0 {
            dispatch(
                pass,
                "liquid-assemble-tiles",
                &self.pipelines.assemble_tiles,
                &self.binds.pressure[stage],
                (tx, ty, tz),
            );
            if let Some(t) = &self.timing {
                t.stamp(pass, "assembly");
            }
            if let Some(mg) = &self.mgpcg {
                let budget = self.liquid.pressure_iters;
                let iters = budget.div_ceil(4).max(4).min(budget);
                mg.solve(
                    pass,
                    iters,
                    stage == 1,
                    self.collider_count > 0 || self.cpu_band || self.dynamic_solid.is_some(),
                    self.timing.as_ref(),
                );
            } else {
                dispatch(
                    pass,
                    "liquid-size-tiles",
                    &self.pipelines.size_tiles,
                    &self.binds.size_tiles,
                    (1, 1, 1),
                );
                pass.set_pipeline(&self.pipelines.solve_tiles);
                for _ in 0..self.liquid.pressure_iters / self.local_iterations() {
                    for colour in 0..2 {
                        pass.set_bind_group(0, &self.binds.pressure[colour], &[]);
                        pass.dispatch_workgroups_indirect(&self.grid.tile_args, colour as u64 * 16);
                    }
                }
            }
            if let Some(t) = &self.timing {
                t.stamp(pass, "pressure");
            }
            dispatch(
                pass,
                "liquid-pressure-gradient",
                &self.pipelines.subtract_gradient,
                &self.binds.pressure[stage],
                faces,
            );
            if let Some(t) = &self.timing {
                t.stamp(pass, "gradient");
            }
        }
    }

    /// Encodes every pass of every substep into one command encoder.
    ///
    /// The substep loop shares a compute pass except for sorted-buffer
    /// copies and restoring a static mesh band. The order is rebuilt at
    /// `substep == 0` of every [`SORT_INTERVAL_FRAMES`]-th frame instead of
    /// after every substep.
    #[allow(clippy::too_many_arguments)]
    fn encode_frame(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        frame_index: u32,
        chunk_start: u32,
        chunk_len: u32,
        total_substeps: u32,
        padded: u32,
        counts: &[u32],
    ) {
        let faces = (self.face_groups.0, self.face_groups.1, 1);
        let collider_lattice = (
            self.lattice_x_groups,
            self.dims[1].max(1),
            self.dims[2].max(1),
        );
        let face_lattice = (
            self.face_lattice_x_groups,
            self.face_dims[1].max(1),
            self.face_dims[2].max(1),
        );

        let cluster_groups = if self.liquid.uses_foam() {
            flat_groups(
                self.dims
                    .map(|d| d.next_multiple_of(2))
                    .into_iter()
                    .product(),
                128,
            )
        } else {
            (0, 0, 0)
        };
        let whitewater = flat_groups(self.whitewater_capacity, WORKGROUP_SIZE);

        if chunk_start == 0 {
            if let Some(band) = &self.band {
                encoder.clear_buffer(&band.stats, 0, None);
            }
            if let Some(ds) = &self.dynamic_solid {
                encoder.clear_buffer(&ds.impact_accum, 0, None);
                encoder.clear_buffer(&ds.infil_mass, 0, None);
                encoder.clear_buffer(&ds.infil_heat, 0, None);
            }
            encoder.clear_buffer(&self.counters, 0, Some(size_of::<GpuCounters>() as u64));
        }
        let sort_now = self.padded_capacity > 1
            && self.particle_count > 1
            && frame_index.is_multiple_of(SORT_INTERVAL_FRAMES);

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("ba-fluid-gpu liquid substeps"),
            timestamp_writes: None,
        });

        let dt = self.domain.frame_dt() / total_substeps as f32;
        let dual = self.viscous.is_some()
            && self.palette.recipes.iter().any(|p| {
                let m = &p.physics;
                m.yield_stress > 0.0
                    || m.carreau().map_or(m.viscosity, |p| p.0) * dt
                        > 0.01 * m.rest_density * self.dx * self.dx
            });
        if let Some(t) = &self.timing {
            t.begin();
            t.stamp(&mut pass, "start");
        }
        for substep in 0..chunk_len {
            let global_step = chunk_start + substep;
            if let Some(band) = &self.mesh_band
                && (global_step == 0 || self.animated)
            {
                drop(pass);
                encoder.copy_buffer_to_buffer(&band[0], 0, &self.grid.obs_sdf, 0, band[0].size());
                encoder.copy_buffer_to_buffer(&band[1], 0, &self.grid.obs_vel, 0, band[1].size());
                pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ba-fluid moving colliders"),
                    timestamp_writes: None,
                });
            }
            let refresh_static = self.animated
                || (global_step == 0
                    && (self.colliders_dirty
                        || (self.dynamic_solid.is_some() && self.collider_count > 0)));
            if refresh_static {
                dispatch(
                    &mut pass,
                    "liquid-collider-sdf",
                    &self.pipelines.collider_voxelize,
                    &self.binds.collider[substep as usize],
                    collider_lattice,
                );
            }
            if let Some(ds) = &self.dynamic_solid
                && (global_step == 0 || self.animated)
            {
                ds.encode_merge(&mut pass);
            }

            let sim_index = usize::try_from(substep)
                .unwrap_or(usize::MAX)
                .min(self.binds.p2g.len().saturating_sub(1));
            if let Some(t) = &self.timing {
                t.stamp(&mut pass, "walls");
            }
            let active = counts[sim_index];
            let particles = flat_groups(active, GRID_WORKGROUP_SIZE);
            if let Some(separation) = &self.separation {
                separation.encode(&mut pass, sim_index, active);
            }
            if let Some(t) = &self.timing {
                t.stamp(&mut pass, "separation");
            }
            dispatch(
                &mut pass,
                "liquid-clear-grid",
                &self.pipelines.clear_grid,
                &self.binds.p2g[sim_index],
                faces,
            );
            dispatch(
                &mut pass,
                "liquid-p2g",
                &self.pipelines.p2g_scatter,
                &self.binds.p2g[sim_index],
                particles,
            );
            if let Some(band) = &self.band {
                band.couple(&mut pass);
            }

            if let Some(t) = &self.timing {
                t.stamp(&mut pass, "p2g");
            }
            let grid_index = sim_index
                .saturating_mul(3)
                .min(self.binds.grid.len().saturating_sub(3));
            dispatch(
                &mut pass,
                "liquid-grid-normalize",
                &self.pipelines.grid_normalize,
                &self.binds.grid[grid_index],
                face_lattice,
            );
            if let Some(ds) = &self.dynamic_solid {
                ds.encode_drag(&mut pass);
            }

            if self.palette.mixed() {
                if self.viscous.is_none() && self.liquid.viscosity_iters > 0 {
                    dispatch(
                        &mut pass,
                        "freeze rheology",
                        &self.pipelines.freeze_stress,
                        &self.binds.grid[grid_index],
                        face_lattice,
                    );
                    dispatch(
                        &mut pass,
                        "face conductance",
                        &self.pipelines.freeze_faces,
                        &self.binds.grid[grid_index],
                        face_lattice,
                    );
                }
                if global_step == 0
                    && !self.pressure_initialized
                    && self.last_max_speed < 1e-5
                    && self.liquid.pressure_iters > 0
                    && self.domain.gravity[2] < 0.0
                {
                    dispatch(
                        &mut pass,
                        "hydrostatic head",
                        &self.pipelines.seed_head,
                        &self.binds.grid[grid_index],
                        (self.lattice_x_groups, self.dims[1], 1),
                    );
                }
            }
            if let Some(t) = &self.timing {
                t.stamp(&mut pass, "normalize");
            }
            if let Some(viscous) = &self.viscous {
                if dual {
                    self.project(&mut pass, 0);
                }
                viscous.encode(&mut pass, sim_index);
            } else {
                // True Red-Black PAIRS for frozen-RHS backward-Euler implicit viscosity.
                let red_slot = (grid_index + 1).min(self.binds.grid.len().saturating_sub(1));
                let black_slot = (grid_index + 2).min(self.binds.grid.len().saturating_sub(1));
                let red_black = (
                    self.face_dims[0].div_ceil(128),
                    self.face_dims[1],
                    self.face_dims[2],
                );
                for _ in 0..self.liquid.viscosity_iters {
                    dispatch(
                        &mut pass,
                        "liquid-grid-viscosity-red",
                        &self.pipelines.grid_viscosity,
                        &self.binds.grid[red_slot],
                        red_black,
                    );
                    dispatch(
                        &mut pass,
                        "liquid-grid-viscosity-black",
                        &self.pipelines.grid_viscosity,
                        &self.binds.grid[black_slot],
                        red_black,
                    );
                }
            }
            if let Some(t) = &self.timing {
                t.stamp(&mut pass, "stress");
            }
            self.project(&mut pass, usize::from(dual));
            if let Some(band) = &self.band {
                band.advect(&mut pass, global_step + 1 == total_substeps);
            }

            dispatch(
                &mut pass,
                "liquid-g2p",
                &self.pipelines.g2p_advect,
                &self.binds.g2p[sim_index],
                particles,
            );

            if self.palette.mixed()
                && self
                    .palette
                    .recipes
                    .iter()
                    .any(|r| r.physics.mixing_rate > 0.)
            {
                dispatch(
                    &mut pass,
                    "conservative composition",
                    &self.pipelines.exchange,
                    &self.binds.g2p[sim_index],
                    flat_groups(self.cells, 128),
                );
            }
            if let Some(t) = &self.timing {
                t.stamp(&mut pass, "g2p");
            }
            if let Some(secondary) = &self.pipelines.secondary {
                if self.cellular.is_none()
                    && self.cluster_interval(global_step, total_substeps) != 0
                {
                    let bind = &self.binds.whitewater[sim_index];
                    dispatch(
                        &mut pass,
                        "clear foam population",
                        &secondary.cluster_clear,
                        bind,
                        cluster_groups,
                    );
                    dispatch(
                        &mut pass,
                        "deposit foam population",
                        &secondary.cluster_deposit,
                        bind,
                        whitewater,
                    );
                }
                dispatch(
                    &mut pass,
                    "liquid-whitewater",
                    &secondary.whitewater,
                    &self.binds.whitewater[sim_index],
                    whitewater,
                );
                if let Some(cellular) = &self.cellular
                    && self.cluster_interval(global_step, total_substeps) != 0
                {
                    cellular.encode(&mut pass, sim_index);
                }
                dispatch(
                    &mut pass,
                    "liquid-spawn-spray",
                    &secondary.spawn,
                    &self.binds.whitewater[sim_index],
                    whitewater,
                );
            }

            if self.whitewater_capacity != 0
                || self.palette.mixed()
                || self.collider_count != 0
                || self.cpu_band
                || self.dynamic_solid.is_some()
            {
                dispatch(
                    &mut pass,
                    "liquid-shared-drift",
                    &self.pipelines.advect,
                    &self.binds.collider[sim_index],
                    flat_groups(
                        self.particle_count.max(self.whitewater_capacity),
                        GRID_WORKGROUP_SIZE,
                    ),
                );
            }
            if !self.mesh_roots.is_empty()
                && let Some(kernel) = &self.pipelines.mesh_contacts
            {
                let (x, y, _) = flat_groups(
                    self.particle_count.max(self.whitewater_capacity),
                    GRID_WORKGROUP_SIZE,
                );
                dispatch(
                    &mut pass,
                    "moving mesh contacts",
                    kernel,
                    &self.binds.collider[sim_index],
                    (x, y, 1 + u32::from(self.whitewater_capacity > 0)),
                );
            }
            if let Some(ds) = &self.dynamic_solid {
                ds.encode_absorb(&mut pass, active);
            }
            // The final drift has finished. Grid scratch is dead until
            // rebalance. Advect history even on frames skipped by export.
            if global_step + 1 == total_substeps
                && self.liquid.uses_foam()
                && let Some(sec) = &self.pipelines.secondary
            {
                let bind = &self.binds.whitewater[sim_index];
                dispatch(
                    &mut pass,
                    "clear optical grid",
                    &sec.history_clear,
                    bind,
                    cluster_groups,
                );
                dispatch(
                    &mut pass,
                    "scatter carried density",
                    &sec.splat_history,
                    bind,
                    whitewater,
                );
                dispatch(
                    &mut pass,
                    "gather filtered density",
                    &sec.gather_history,
                    bind,
                    whitewater,
                );
            }

            if let Some(t) = &self.timing {
                t.stamp(&mut pass, "drift_secondary");
            }
            let sort_step = if self.liquid.v6 && self.liquid.lip_inlet {
                total_substeps - 1
            } else {
                0
            };
            if sort_now && global_step == sort_step {
                // The sort ends in a buffer copy, so the fused pass has to be
                // closed and reopened around it.
                drop(pass);
                self.encode_sort(encoder, padded);
                pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ba-fluid-gpu liquid substeps (post-sort)"),
                    timestamp_writes: None,
                });
            }
        }

        if let Some(band) = &self.band {
            band.rebalance(&mut pass, self.particle_count);
        }
        if !self.charts.is_empty() {
            let cells = (self.grid.wet_state.size() / 16) as u32;
            dispatch(
                &mut pass,
                "wetting-runoff",
                &self.pipelines.wetting,
                &self.binds.wetting,
                (cells.div_ceil(128), 1, 1),
            );
        }
        if let Some(t) = &self.timing {
            t.stamp(&mut pass, "finish");
        }
        drop(pass);
        if let Some(t) = &self.timing {
            t.resolve(encoder);
        }
        if let Some(band) = &self.band {
            encoder.copy_buffer_to_buffer(&band.stats, 0, &self.counters, 32, band::STATS_BYTES);
        }
        if !self.charts.is_empty() {
            encoder.copy_buffer_to_buffer(
                &self.grid.wet_next,
                0,
                &self.grid.wet_state,
                0,
                self.grid.wet_state.size(),
            );
        }
    }

    /// Encodes `compute_morton_keys -> bitonic steps -> reorder -> copy back`.
    ///
    /// Keys, every bitonic step and the reorder share one compute pass, so the
    /// only encoder-level command between them is the single copy back into
    /// the particle buffer.
    fn encode_sort(&self, encoder: &mut wgpu::CommandEncoder, padded: u32) {
        let groups = flat_groups(padded, WORKGROUP_SIZE);
        let reorder_groups = flat_groups(self.particle_count, WORKGROUP_SIZE);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ba-fluid-gpu liquid morton sort"),
                timestamp_writes: None,
            });
            dispatch(
                &mut pass,
                "liquid-morton-keys",
                &self.pipelines.morton_keys,
                &self.binds.sort[0],
                groups,
            );
            for index in 0..bitonic_steps(padded).len() {
                let binding = index + 1;
                if let Some(bind) = self.binds.sort.get(binding) {
                    dispatch(
                        &mut pass,
                        "liquid-morton-step",
                        &self.pipelines.morton_step,
                        bind,
                        groups,
                    );
                }
            }
            dispatch(
                &mut pass,
                "liquid-morton-reorder",
                &self.pipelines.morton_reorder,
                &self.binds.sort[0],
                reorder_groups,
            );
        }
        let bytes = u64::from(self.particle_count).saturating_mul(PARTICLE_STRIDE);
        if bytes > 0 {
            encoder.copy_buffer_to_buffer(&self.sort_scratch, 0, &self.particles, 0, bytes);
        }
    }

    /// One readback for both pressure/velocity counters and the marker budget.
    fn read_counters(&self) -> FluidResult<(GpuCounters, [u32; 16])> {
        let data = self.ctx.read_buffer_typed::<u32>(&self.counters, 24)?;
        Ok((
            bytemuck::pod_read_unaligned(cast_slice(&data[..8])),
            data[8..].try_into().unwrap(),
        ))
    }

    /// Fills the obstacle field with the analytic far field (`+SDF_FAR`).
    fn write_obs_far(&self) -> FluidResult<()> {
        const CHUNK_CELLS: usize = 65_536;
        let total = usize::try_from(self.cells).map_err(|_| {
            FluidError::GpuExecution("cell count does not fit the host address space".to_string())
        })?;
        let chunk: Vec<[f32; 4]> = vec![[0.0, 0.0, 1.0, SDF_FAR]; CHUNK_CELLS.min(total)];
        let mut written = 0usize;
        while written < total {
            let count = CHUNK_CELLS.min(total - written);
            let offset = u64::try_from(written)
                .unwrap_or(u64::MAX)
                .saturating_mul(16);
            self.queue()
                .write_buffer(&self.grid.obs_sdf, offset, cast_slice(&chunk[..count]));
            written += count;
        }
        Ok(())
    }

    /// Copies a real-resolution CPU SDF band into the padded internal grid.
    fn write_padded_band(&self, sdf: &[[f32; 4]], velocity: &[[f32; 4]]) -> FluidResult<()> {
        let nx = usize::try_from(self.real_dims[0]).unwrap_or(0);
        let ny = usize::try_from(self.real_dims[1]).unwrap_or(0);
        let nz = usize::try_from(self.real_dims[2]).unwrap_or(0);
        let pad_x = usize::try_from(self.dims[0]).unwrap_or(nx);
        let real_cells = nx.saturating_mul(ny).saturating_mul(nz);
        if nx == 0 || ny == 0 || nz == 0 || sdf.len() < real_cells || velocity.len() < real_cells {
            return Err(FluidError::InvalidGeometry(
                "CPU collider band does not match the domain resolution".to_string(),
            ));
        }

        if pad_x == nx {
            self.queue()
                .write_buffer(&self.grid.obs_sdf, 0, cast_slice(&sdf[..real_cells]));
            self.queue()
                .write_buffer(&self.grid.obs_vel, 0, cast_slice(&velocity[..real_cells]));
            return Ok(());
        }

        let total = usize::try_from(self.cells).map_err(|_| {
            FluidError::GpuExecution("cell count does not fit the host address space".to_string())
        })?;
        let mut padded_sdf: Vec<[f32; 4]> = vec![[0.0, 0.0, 1.0, SDF_FAR]; total];
        let mut padded_vel: Vec<[f32; 4]> = vec![[0.0f32; 4]; total];
        for z in 0..nz {
            for y in 0..ny {
                let src = (z * ny + y) * nx;
                let dst = (z * ny + y) * pad_x;
                if src + nx > real_cells || dst + pad_x > total {
                    continue;
                }
                padded_sdf[dst..dst + nx].copy_from_slice(&sdf[src..src + nx]);
                padded_vel[dst..dst + nx].copy_from_slice(&velocity[src..src + nx]);
                // Ghost columns edge-clamp the last real column. Leaving them
                // at `SDF_FAR` would let the shader's trilinear / min reads at
                // the +X seam see empty space and push fluid out of the grid.
                let edge_sdf = sdf[src + nx - 1];
                let edge_vel = velocity[src + nx - 1];
                for cell in &mut padded_sdf[dst + nx..dst + pad_x] {
                    *cell = edge_sdf;
                }
                for cell in &mut padded_vel[dst + nx..dst + pad_x] {
                    *cell = edge_vel;
                }
            }
        }
        self.queue()
            .write_buffer(&self.grid.obs_sdf, 0, cast_slice(&padded_sdf));
        self.queue()
            .write_buffer(&self.grid.obs_vel, 0, cast_slice(&padded_vel));
        Ok(())
    }
}
/// References needed to build every bind group once.
struct BindingContext<'a> {
    particles: &'a wgpu::Buffer,
    sort_scratch: &'a wgpu::Buffer,
    sort_keys: &'a wgpu::Buffer,
    whitewater: &'a wgpu::Buffer,
    use_secondaries: bool,
    counters: &'a wgpu::Buffer,
    collider_prims: &'a wgpu::Buffer,
    grid: &'a GridBuffers,
    uniforms: &'a LiquidUniforms,
    stride: u64,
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
fn storage_binding<'a>(binding: u32, buffer: &'a wgpu::Buffer) -> wgpu::BindGroupEntry<'a> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer,
            offset: 0,
            size: None,
        }),
    }
}

/// A single uniform slot or a bounded range of aliased storage.
fn ranged_binding<'a>(
    binding: u32,
    buffer: &'a wgpu::Buffer,
    offset: u64,
    size: u64,
) -> wgpu::BindGroupEntry<'a> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer,
            offset,
            size: Some(non_zero_size(size)),
        }),
    }
}

/// Non-zero binding size; the call sites pass compile-time struct sizes.
fn non_zero_size(bytes: u64) -> NonZeroU64 {
    NonZeroU64::new(bytes).expect("uniform block sizes are non-zero constants")
}

/// Creates one GPU buffer with a checked size.
fn create_buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
    max_buffer_size: u64,
) -> FluidResult<wgpu::Buffer> {
    if size == 0 {
        return Err(FluidError::InvalidConfig(format!(
            "{label} would be a zero-byte buffer"
        )));
    }
    let limits = device.limits();
    let mut cap = max_buffer_size.min(limits.max_buffer_size);
    if usage.contains(wgpu::BufferUsages::STORAGE) {
        cap = cap.min(limits.max_storage_buffer_binding_size);
    }
    if size > cap {
        return Err(FluidError::InvalidConfig(format!(
            "{label} needs {size} bytes but the adapter allows {cap}"
        )));
    }
    Ok(device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    }))
}

/// Rejects an adapter that cannot bind the pipeline's widest storage-block set.
///
/// The widest bind-group layout of the liquid pipeline is `liquid_g2p.wgsl`
/// (bindings 1..=7, seven storage buffers). Downlevel devices expose as few as
/// four, which would otherwise surface as an opaque pipeline-validation panic
/// deep inside `wgpu`.
fn check_storage_buffers(ctx: &GpuContext) -> FluidResult<()> {
    let available = ctx.summary.max_storage_buffers;
    if available < MIN_STORAGE_BUFFERS {
        return Err(FluidError::GpuUnavailable(format!(
            "the liquid solver needs {MIN_STORAGE_BUFFERS} storage buffers per shader stage, \
             but adapter '{}' only exposes {available}",
            ctx.summary.name
        )));
    }
    Ok(())
}

/// Converts an item count into a checked 2D dispatch size `(x, y)`.
///
/// One dispatch dimension tops out at the adapter's workgroup limit, so a large
/// grid is split over Y and then packed tight along X. The caller dispatches
/// the pair as `(x, y, 1)`.
fn check_workgroups_2d(
    items: u64,
    what: &str,
    max_workgroups: u32,
    workgroup: u32,
) -> FluidResult<(u32, u32)> {
    let groups = items.div_ceil(u64::from(workgroup)).max(1);
    let limit = u64::from(max_workgroups.max(1));
    if groups <= limit {
        return Ok((u32::try_from(groups).unwrap_or(max_workgroups), 1));
    }
    let y = groups.div_ceil(limit);
    if y > limit {
        return Err(FluidError::InvalidConfig(format!(
            "{what} pass needs {groups} workgroups, over the device's {limit}x{limit} \
             two-dimensional dispatch limit"
        )));
    }
    let x = groups.div_ceil(y);
    Ok((
        u32::try_from(x).unwrap_or(max_workgroups),
        u32::try_from(y).unwrap_or(max_workgroups),
    ))
}

/// Slot stride of a uniform slab, aligned to the device requirement.
fn uniform_slot_stride(limits: &wgpu::Limits) -> u64 {
    let align = u64::from(limits.min_uniform_buffer_offset_alignment.max(1));
    let floor = (size_of::<GpuSimParams>() as u64).max(align);
    floor.div_ceil(align) * align
}

/// Converts [`BoundaryMask`] into the two bit layouts the shaders expect.
///
/// The returned pair is `(closed, open)`:
/// * `closed` is the per-face closed mask used by `liquid_grid_update.wgsl`
///   and `liquid_g2p.wgsl` (`bit0 = x-`, `bit1 = x+`, `bit2 = y-`,
///   `bit3 = y+`, `bit4 = z-`, `bit5 = z+`);
/// * `open` is the per-face open mask used by `pressure_solve.wgsl`
///   (`bit0 = x-`, `bit1 = y-`, `bit2 = z-`, `bit3 = x+`, `bit4 = y+`,
///   `bit5 = z+`).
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

/// Number of bitonic compare-and-swap passes needed for `padded` elements.
fn bitonic_step_count(padded: u32) -> u32 {
    let stages = 31 - padded.max(1).leading_zeros();
    stages.saturating_mul(stages + 1) / 2
}

/// `(k_stage, j_step)` pairs of a full ascending bitonic network.
///
/// The network is `k = 2, 4, ... padded` and `j = k/2 ... 1`, which is the
/// sequence documented by `morton_sort.wgsl` (its comment stops one stage early;
/// the final `k = padded` stage is what produces a fully ordered array).
fn bitonic_steps(padded: u32) -> Vec<(u32, u32)> {
    let mut steps = Vec::new();
    if padded <= 1 {
        return steps;
    }
    let mut k = 2u32;
    while k <= padded {
        let mut j = k / 2;
        while j >= 1 {
            steps.push((k, j));
            j /= 2;
        }
        match k.checked_mul(2) {
            Some(next) => k = next,
            None => break,
        }
    }
    steps
}

/// Capillary time-step limit `sqrt(rho dx^3 / (2 pi sigma))` in seconds, the
/// smallest over `(rest_density, surface_tension)` pairs. Liquids without
/// surface tension set no limit.
fn capillary_dt(dx: f32, liquids: impl Iterator<Item = (f32, f32)>) -> Option<f32> {
    liquids
        .filter(|&(rho, sigma)| rho > 0.0 && sigma > 0.0)
        .map(|(rho, sigma)| (rho * dx.powi(3) / (std::f32::consts::TAU * sigma)).sqrt())
        .reduce(f32::min)
}

/// Smallest power-of-two sort width that covers `count` particles.
fn padded_particle_count(count: u32) -> u32 {
    count.max(1).checked_next_power_of_two().unwrap_or(u32::MAX)
}

/// Speed of one (already sanitized) particle in m/s.
///
/// Fresh emissions carry their velocity in `vel_vol.xyz` in m/s, which is
/// exactly the unit `counters[6]` reports after a step, so the two can be
/// compared directly when seeding the CFL characteristic speed.
fn particle_speed(particle: &GpuParticle) -> f32 {
    let [vx, vy, vz] = [
        particle.vel_vol[0],
        particle.vel_vol[1],
        particle.vel_vol[2],
    ];
    let speed = (vx * vx + vy * vy + vz * vz).sqrt();
    if speed.is_finite() {
        speed.max(0.0)
    } else {
        0.0
    }
}

/// Decodes `counters[6]` (fixed-point speed, `FIXED_POINT_VEL_SCALE` units).
fn sanitize_speed(fixed: u32) -> f32 {
    let speed = fixed as f32 / FIXED_POINT_VEL_SCALE;
    if speed.is_finite() && speed >= 0.0 {
        speed
    } else {
        0.0
    }
}

/// FNV-1a over `bytes`, continuing from `hash`.
fn fnv_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Stable fingerprint of a collider set (geometry, motion and overrides).
///
/// Analytic primitives are hashed as their exact GPU layout, which already
/// carries their linear/angular velocity. Triangle meshes produce no primitive,
/// so their vertex positions **and** triangle indices are hashed here, and the
/// rigid-body velocities are mixed in for every collider: a rotating or sliding
/// mesh must re-voxelize its band (surface velocity is baked into
/// `grid_obs_vel`), and a pure index/velocity edit would otherwise reuse a
/// stale band.
fn collider_signature(colliders: &[Collider]) -> u64 {
    let mut hash = FNV_OFFSET;
    for collider in colliders {
        hash = fnv_bytes(hash, collider.id.as_bytes());
        hash = fnv_bytes(
            hash,
            &[u8::from(collider.enabled), u8::from(collider.sticky)],
        );
        for v in [collider.adhesion_override, collider.friction_override] {
            hash = fnv_bytes(hash, &v.unwrap_or(-1.0).to_le_bytes());
        }
        if let Some(pivot) = collider.pivot {
            hash = fnv_bytes(hash, cast_slice(&pivot));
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
        if let crate::collider::ColliderShape::TriangleMesh(mesh) = &collider.shape {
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
        } else if let crate::collider::ColliderShape::DeformingMesh(mesh) = &collider.shape {
            let mut h = blake3::Hasher::new();
            h.update(b"deform-mesh-v1");
            mesh.hash_into(&mut h);
            hash = fnv_bytes(hash, h.finalize().as_bytes());
        }
    }
    hash
}

struct DeformingMeshSlot {
    collider_index: usize,
    prim_slot: usize,
    base: u32,
    bvh: crate::collider::DeformingBvh,
    scratch: Vec<GpuColliderPrim>,
    last_end_frame: Option<u32>,
}

/// Validates `colliders` and packs rigid descriptors into their GPU layout.
fn pack_colliders(colliders: &[Collider]) -> FluidResult<Vec<GpuColliderPrim>> {
    let mut prims = Vec::new();
    for collider in colliders {
        collider.validate()?;
        if let Some(prim) = collider.primitive_at(0., 1.) {
            prims.push(prim);
        }
    }
    Ok(prims)
}

/// Sanitizes one uploaded particle and mirrors its active flag into both lanes
/// the shaders disagree about.
fn normalize_particle(mut particle: GpuParticle, default_volume: f32) -> GpuParticle {
    for component in 0..3 {
        if !particle.pos_mass[component].is_finite() {
            particle.pos_mass[component] = 0.0;
        }
        if !particle.vel_vol[component].is_finite() {
            particle.vel_vol[component] = 0.0;
        }
        if !particle.c0_wet[component].is_finite() {
            particle.c0_wet[component] = 0.0;
        }
        if !particle.c1_age[component].is_finite() {
            particle.c1_age[component] = 0.0;
        }
        if !particle.c2_flags[component].is_finite() {
            particle.c2_flags[component] = 0.0;
        }
    }

    let mass = particle.pos_mass[3];
    if !mass.is_finite() || mass <= 0.0 {
        particle.pos_mass[3] = 1.0;
    }
    let volume = particle.vel_vol[3];
    if !volume.is_finite() || volume <= 0.0 {
        particle.vel_vol[3] = default_volume;
    }

    let wetness = particle.c0_wet[3];
    particle.c0_wet[3] = if wetness.is_finite() {
        wetness.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let age = particle.c1_age[3];
    particle.c1_age[3] = if age.is_finite() { age } else { 0.0 };

    // All shaders consistently test bit 0 of `bitcast<u32>(c2_flags.w)`; keep c2_flags[0..3] for APIC C row 2.
    let flags = particle.c2_flags[3].to_bits();
    let active = (flags & 1) != 0;
    particle.c2_flags[3] = f32::from_bits(if active { flags | 1 } else { flags & !1 });
    particle
}

/// Linearize wide marker passes using the portable 65535-group limit.
fn flat_groups(count: u32, size: u32) -> (u32, u32, u32) {
    let groups = count.div_ceil(size).max(1);
    let y = groups.div_ceil(65535);
    (groups.div_ceil(y), y, 1)
}

/// Records one dispatch (pipeline, bind group, workgroup counts) into the
/// long-lived compute pass of the frame.
///
/// The label becomes a debug group instead of a pass label, so a capture still
/// shows one named scope per dispatch.
fn dispatch(
    pass: &mut wgpu::ComputePass<'_>,
    label: &str,
    pipeline: &wgpu::ComputePipeline,
    bind_group: &wgpu::BindGroup,
    groups: (u32, u32, u32),
) {
    pass.push_debug_group(label);
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.dispatch_workgroups(groups.0, groups.1, groups.2);
    pass.pop_debug_group();
}

/// Bind-group layouts of every pass, matching the shader binding lists exactly.
fn create_layouts(device: &wgpu::Device) -> LiquidLayouts {
    let p2g = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ba-fluid-gpu liquid p2g layout"),
        entries: &[
            uniform_entry(0),
            storage_entry(1, true),
            storage_entry(2, false),
            storage_entry(3, true),
        ],
    });
    let grid = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ba-fluid-gpu liquid grid layout"),
        entries: &[
            uniform_entry(0),
            storage_entry(1, false),
            storage_entry(2, false),
            storage_entry(3, false),
            storage_entry(4, true),
            storage_entry(5, true),
            storage_entry(7, false),
            storage_entry(8, false),
            storage_entry(9, false),
        ],
    });
    let g2p = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ba-fluid-gpu liquid g2p layout"),
        entries: &[
            uniform_entry(0),
            storage_entry(1, false),
            storage_entry(2, true),
            storage_entry(3, true),
            storage_entry(4, true),
            storage_entry(5, true),
            storage_entry(6, true),
            storage_entry(7, false),
        ],
    });
    let whitewater = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ba-fluid-gpu liquid whitewater layout"),
        entries: &[
            uniform_entry(0),
            storage_entry(1, false),
            storage_entry(2, true),
            storage_entry(3, true),
            storage_entry(4, false),
            storage_entry(5, false),
        ],
    });
    let pressure = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ba-fluid-gpu liquid pressure layout"),
        entries: &[
            uniform_entry(0),
            storage_entry(1, false),
            storage_entry(2, false),
            storage_entry(4, true),
            storage_entry(5, true),
            storage_entry(6, true),
            storage_entry(7, false),
            storage_entry(8, false),
            storage_entry(10, true),
        ],
    });
    let size_tiles = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("liquid tile indirect layout"),
        entries: &[storage_entry(8, false), storage_entry(9, false)],
    });
    let sort = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ba-fluid-gpu liquid sort layout"),
        entries: &[
            uniform_entry(0),
            storage_entry(1, true),
            storage_entry(2, false),
            storage_entry(3, false),
        ],
    });
    let collider = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ba-fluid-gpu liquid collider layout"),
        entries: &[
            uniform_entry(0),
            storage_entry(1, true),
            storage_entry(2, false),
            storage_entry(3, false),
            uniform_entry(4),
            storage_entry(5, false),
            storage_entry(6, false),
            storage_entry(7, false),
            storage_entry(8, true),
            storage_entry(9, false),
        ],
    });
    let wetting = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("wetting layout"),
        entries: &[
            storage_entry(8, true),
            storage_entry(9, false),
            storage_entry(10, true),
            storage_entry(11, false),
        ],
    });
    LiquidLayouts {
        p2g,
        grid,
        g2p,
        whitewater,
        pressure,
        size_tiles,
        sort,
        collider,
        wetting,
    }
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

/// Creates the compute pipeline for one entry point of `module`.
fn build_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry: &str,
) -> FluidResult<wgpu::ComputePipeline> {
    specialized(device, label, layout, module, entry, &[])
}

fn specialized(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry: &str,
    constants: &[(&str, f64)],
) -> FluidResult<wgpu::ComputePipeline> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions {
            constants,
            ..Default::default()
        },
        cache: None,
    });
    if let Some(error) = pollster::block_on(scope.pop()) {
        return Err(FluidError::GpuExecution(format!(
            "pipeline {label} (entry point {entry}) was rejected: {error}"
        )));
    }
    Ok(pipeline)
}

/// Compiles every shader and builds every compute pipeline.
fn create_pipelines(
    device: &wgpu::Device,
    ctx: &GpuContext,
    layouts: &LiquidLayouts,
    mixed: bool,
    foam: bool,
    nucleation_rate: f32,
    air_shear: Option<crate::config::AirShearConfig>,
) -> FluidResult<LiquidPipelines> {
    let shear = air_shear.filter(|s| s.rate > 0.0);
    let p2g_module = compile_module(ctx, "liquid_p2g", crate::shaders::LIQUID_P2G)?;
    let grid_module = compile_module(
        ctx,
        "liquid_grid_update",
        crate::shaders::LIQUID_GRID_UPDATE,
    )?;
    let pressure_module = compile_module(ctx, "pressure_solve", crate::shaders::PRESSURE_SOLVE)?;
    let g2p_module = compile_module(ctx, "liquid_g2p", crate::shaders::LIQUID_G2P)?;
    let whitewater_module = foam
        .then(|| compile_module(ctx, "whitewater", crate::shaders::WHITEWATER))
        .transpose()?;
    let sort_module = compile_module(ctx, "morton_sort", crate::shaders::MORTON_SORT)?;
    let collider_module = compile_module(ctx, "collider_sdf", crate::shaders::COLLIDER_SDF)?;

    let p2g_layout = pipeline_layout(device, "ba-fluid-gpu liquid p2g", &layouts.p2g);
    let grid_layout = pipeline_layout(device, "ba-fluid-gpu liquid grid", &layouts.grid);
    let g2p_layout = pipeline_layout(device, "ba-fluid-gpu liquid g2p", &layouts.g2p);
    let whitewater_layout = pipeline_layout(
        device,
        "ba-fluid-gpu liquid whitewater",
        &layouts.whitewater,
    );
    let pressure_layout =
        pipeline_layout(device, "ba-fluid-gpu liquid pressure", &layouts.pressure);
    let size_layout = pipeline_layout(device, "liquid tile args", &layouts.size_tiles);
    let sort_layout = pipeline_layout(device, "ba-fluid-gpu liquid sort", &layouts.sort);
    let collider_layout =
        pipeline_layout(device, "ba-fluid-gpu liquid collider", &layouts.collider);

    let wetting_layout = pipeline_layout(device, "wetting", &layouts.wetting);
    Ok(LiquidPipelines {
        wetting: build_pipeline(
            device,
            "liquid-wetting",
            &wetting_layout,
            &collider_module,
            "advance_wetting",
        )?,
        clear_grid: specialized(
            device,
            "liquid-clear-grid",
            &p2g_layout,
            &p2g_module,
            "clear_grid",
            &[("PHASES", f64::from(mixed))],
        )?,
        p2g_scatter: specialized(
            device,
            "liquid-p2g-scatter",
            &p2g_layout,
            &p2g_module,
            "p2g_scatter",
            &[("PHASES", f64::from(mixed))],
        )?,
        grid_normalize: specialized(
            device,
            "liquid-grid-normalize-and-forces",
            &grid_layout,
            &grid_module,
            "grid_normalize_and_forces",
            &[("PHASES", f64::from(mixed))],
        )?,
        freeze_faces: build_pipeline(
            device,
            "face conductance",
            &grid_layout,
            &grid_module,
            "freeze_faces",
        )?,
        freeze_stress: build_pipeline(
            device,
            "freeze rheology",
            &grid_layout,
            &grid_module,
            "freeze_stress",
        )?,
        seed_head: build_pipeline(
            device,
            "seed hydrostatic head",
            &grid_layout,
            &grid_module,
            "seed_head",
        )?,
        exchange: build_pipeline(
            device,
            "conservative pairs",
            &g2p_layout,
            &g2p_module,
            "exchange_pairs",
        )?,
        grid_viscosity: specialized(
            device,
            "liquid-grid-viscosity-rb",
            &grid_layout,
            &grid_module,
            "grid_viscosity_rb",
            &[("PHASES", f64::from(mixed))],
        )?,
        // Preserve the same pressure operator on Metal for both modes.
        // Specializing away the scalar mobility changes shader contraction
        // and eventually changes the active-cell set.
        assemble_tiles: build_pipeline(
            device,
            "assemble-tiles",
            &pressure_layout,
            &pressure_module,
            "assemble_tiles",
        )?,
        size_tiles: build_pipeline(
            device,
            "size-tiles",
            &size_layout,
            &pressure_module,
            "size_tiles",
        )?,
        solve_tiles: build_pipeline(
            device,
            "solve-tiles",
            &pressure_layout,
            &pressure_module,
            "solve_tiles",
        )?,
        subtract_gradient: build_pipeline(
            device,
            "liquid-subtract-pressure-gradient",
            &pressure_layout,
            &pressure_module,
            "subtract_liquid_pressure_gradient",
        )?,
        g2p_advect: specialized(
            device,
            "liquid-g2p-advect",
            &g2p_layout,
            &g2p_module,
            "g2p_advect",
            &[
                ("PHASES", f64::from(mixed)),
                ("AERATION", f64::from(foam)),
                ("NUCLEATION", f64::from(nucleation_rate)),
                ("AIR_SHEAR_RATE", shear.map_or(0.0, |s| f64::from(s.rate))),
                (
                    "AIR_SHEAR_WEBER",
                    f64::from(shear.unwrap_or_default().weber),
                ),
            ],
        )?,
        secondary: if let Some(whitewater_module) = whitewater_module {
            Some(SecondaryPipelines {
                splat_history: build_pipeline(
                    device,
                    "foam-history-splat",
                    &whitewater_layout,
                    &whitewater_module,
                    "splat_history",
                )?,
                gather_history: build_pipeline(
                    device,
                    "foam-history-gather",
                    &whitewater_layout,
                    &whitewater_module,
                    "gather_history",
                )?,
                spawn: specialized(
                    device,
                    "liquid-spawn-spray",
                    &whitewater_layout,
                    &whitewater_module,
                    "spawn_whitewater",
                    &[(
                        "AIR_SHEAR_EJECT",
                        f64::from(shear.unwrap_or_default().eject),
                    )],
                )?,
                history_clear: build_pipeline(
                    device,
                    "clear film history",
                    &whitewater_layout,
                    &whitewater_module,
                    "clear_history",
                )?,
                cluster_clear: build_pipeline(
                    device,
                    "clear clusters",
                    &whitewater_layout,
                    &whitewater_module,
                    "clear_clusters",
                )?,
                cluster_deposit: build_pipeline(
                    device,
                    "deposit clusters",
                    &whitewater_layout,
                    &whitewater_module,
                    "deposit_clusters",
                )?,
                whitewater: specialized(
                    device,
                    "liquid-step-whitewater",
                    &whitewater_layout,
                    &whitewater_module,
                    "step_whitewater",
                    &[("CARBONATED", f64::from(nucleation_rate > 0.))],
                )?,
            })
        } else {
            None
        },
        morton_keys: build_pipeline(
            device,
            "liquid-compute-morton-keys",
            &sort_layout,
            &sort_module,
            "compute_morton_keys",
        )?,
        morton_step: build_pipeline(
            device,
            "liquid-bitonic-sort-step",
            &sort_layout,
            &sort_module,
            "bitonic_sort_step",
        )?,
        morton_reorder: build_pipeline(
            device,
            "liquid-reorder-particles",
            &sort_layout,
            &sort_module,
            "reorder_particles",
        )?,
        collider_voxelize: build_pipeline(
            device,
            "liquid-voxelize-colliders",
            &collider_layout,
            &collider_module,
            "voxelize_colliders",
        )?,
        mesh_contacts: None,
        advect: specialized(
            device,
            "liquid-shared-drift",
            &collider_layout,
            &collider_module,
            "advect_particles",
            &[("PHASES", f64::from(mixed)), ("AERATION", f64::from(foam))],
        )?,
    })
}

fn collider_bindings(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    max_substeps: u32,
    buffers: &BindingContext<'_>,
) -> Vec<wgpu::BindGroup> {
    let collider_size = size_of::<GpuColliderParams>() as u64;
    let sim_size = size_of::<GpuSimParams>() as u64;
    (0..max_substeps)
        .map(|substep| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ba-fluid-gpu liquid collider bind"),
                layout,
                entries: &[
                    ranged_binding(
                        0,
                        &buffers.uniforms.collider,
                        u64::from(substep) * buffers.stride,
                        collider_size,
                    ),
                    storage_binding(1, buffers.collider_prims),
                    storage_binding(2, &buffers.grid.obs_sdf),
                    storage_binding(3, &buffers.grid.obs_vel),
                    ranged_binding(
                        4,
                        &buffers.uniforms.sim,
                        u64::from(substep) * 3 * buffers.stride,
                        sim_size,
                    ),
                    storage_binding(5, buffers.particles),
                    storage_binding(6, buffers.whitewater),
                    storage_binding(7, buffers.counters),
                    storage_binding(8, &buffers.grid.wet_charts),
                    storage_binding(9, &buffers.grid.wet_hits),
                ],
            })
        })
        .collect()
}

/// Builds every bind group once, at fixed buffer offsets.
fn create_bindings(
    device: &wgpu::Device,
    layouts: &LiquidLayouts,
    max_substeps: u32,
    sort_slots: u32,
    buffers: &BindingContext<'_>,
) -> LiquidBindings {
    let sim_size = size_of::<GpuSimParams>() as u64;
    let pressure_size = size_of::<GpuPressureParams>() as u64;
    let sort_size = size_of::<GpuSortParams>() as u64;

    let substeps = usize::try_from(max_substeps).unwrap_or(1).max(1);
    let mut p2g = Vec::with_capacity(substeps);
    let mut grid = Vec::with_capacity(substeps * 3);
    let mut g2p = Vec::with_capacity(substeps);
    let mut whitewater = Vec::with_capacity(substeps);

    for substep in 0..substeps {
        let base = u64::try_from(substep).unwrap_or(0) * 3 * buffers.stride;
        for slot in 0..3 {
            let offset = base + u64::try_from(slot).unwrap_or(0) * buffers.stride;
            let grid_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ba-fluid-gpu liquid grid bind"),
                layout: &layouts.grid,
                entries: &[
                    ranged_binding(0, &buffers.uniforms.sim, offset, sim_size),
                    storage_binding(1, &buffers.grid.fixed),
                    storage_binding(2, &buffers.grid.vel),
                    storage_binding(3, &buffers.grid.vel_prev),
                    storage_binding(4, &buffers.grid.obs_sdf),
                    storage_binding(5, &buffers.grid.obs_vel),
                    storage_binding(9, &buffers.grid.sigma),
                    storage_binding(7, &buffers.grid.vel_rhs),
                    storage_binding(8, &buffers.grid.pressure),
                ],
            });
            grid.push(grid_bind);

            if slot == 0 {
                p2g.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ba-fluid-gpu liquid p2g bind"),
                    layout: &layouts.p2g,
                    entries: &[
                        ranged_binding(0, &buffers.uniforms.sim, offset, sim_size),
                        storage_binding(1, buffers.particles),
                        storage_binding(2, &buffers.grid.fixed),
                        storage_binding(3, &buffers.grid.obs_sdf),
                    ],
                }));
                g2p.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ba-fluid-gpu liquid g2p bind"),
                    layout: &layouts.g2p,
                    entries: &[
                        ranged_binding(0, &buffers.uniforms.sim, offset, sim_size),
                        storage_binding(1, buffers.particles),
                        storage_binding(2, &buffers.grid.vel),
                        storage_binding(3, &buffers.grid.vel_prev),
                        storage_binding(4, &buffers.grid.obs_sdf),
                        storage_binding(5, &buffers.grid.obs_vel),
                        storage_binding(6, &buffers.grid.fixed),
                        storage_binding(7, buffers.counters),
                    ],
                }));
                if buffers.use_secondaries {
                    whitewater.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("ba-fluid-gpu liquid whitewater bind"),
                        layout: &layouts.whitewater,
                        entries: &[
                            ranged_binding(0, &buffers.uniforms.sim, offset, sim_size),
                            storage_binding(1, buffers.whitewater),
                            storage_binding(2, &buffers.grid.vel),
                            storage_binding(3, buffers.particles),
                            storage_binding(4, buffers.counters),
                            storage_binding(5, &buffers.grid.fixed),
                        ],
                    }));
                }
            }
        }
    }

    let pressure_bind = |parity: u32| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ba-fluid-gpu liquid pressure bind"),
            layout: &layouts.pressure,
            entries: &[
                ranged_binding(
                    0,
                    &buffers.uniforms.pressure,
                    u64::from(parity) * buffers.stride,
                    pressure_size,
                ),
                storage_binding(1, &buffers.grid.vel),
                storage_binding(2, &buffers.grid.pressure),
                // Pressure runs after the last viscosity scratch read.
                // Only the first 16N of the 32F-byte prefix is overwritten;
                // the composition election tail at 32F survives until G2P.
                ranged_binding(7, &buffers.grid.fixed, 0, buffers.grid.obs_sdf.size()),
                storage_binding(8, &buffers.grid.tiles),
                storage_binding(10, &buffers.grid.sigma),
                storage_binding(4, &buffers.grid.obs_sdf),
                storage_binding(5, &buffers.grid.obs_vel),
                storage_binding(6, &buffers.grid.vel_rhs),
            ],
        })
    };
    let pressure = [pressure_bind(0), pressure_bind(1)];
    let size_tiles = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("liquid tile args"),
        layout: &layouts.size_tiles,
        entries: &[
            storage_binding(8, &buffers.grid.tiles),
            storage_binding(9, &buffers.grid.tile_args),
        ],
    });

    let mut sort = Vec::with_capacity(usize::try_from(sort_slots).unwrap_or(1));
    for slot in 0..sort_slots {
        sort.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ba-fluid-gpu liquid sort bind"),
            layout: &layouts.sort,
            entries: &[
                ranged_binding(
                    0,
                    &buffers.uniforms.sort,
                    u64::from(slot) * buffers.stride,
                    sort_size,
                ),
                storage_binding(1, buffers.particles),
                storage_binding(2, buffers.sort_scratch),
                storage_binding(3, buffers.sort_keys),
            ],
        }));
    }

    let collider = collider_bindings(device, &layouts.collider, max_substeps, buffers);
    let wetting = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("wetting"),
        layout: &layouts.wetting,
        entries: &[
            storage_binding(8, &buffers.grid.wet_charts),
            storage_binding(9, &buffers.grid.wet_hits),
            storage_binding(10, &buffers.grid.wet_state),
            storage_binding(11, &buffers.grid.wet_next),
        ],
    });
    LiquidBindings {
        p2g,
        grid,
        g2p,
        whitewater,
        pressure,
        size_tiles,
        sort,
        collider,
        wetting,
    }
}

/// Measures exact MAC pressure-projection divergence convergence on the real GPU
/// using the shipped `pressure_solve.wgsl` compute shader on a longitudinal
/// sinusoidal velocity wave `u(x) = sin(2*pi * x / wave_period_cells)` in an
/// fully occupied liquid MAC domain (open `z_max` gauge anchor, closed X/Y/Z_min).
///
/// Returns `(initial_div_l2, residual_div_l2)`. With algebraically compatible
/// `D_mac * G_mac == L_7pt`, a 4-cell wave (`k*dx = pi/2`) converges to
/// `residual / initial < 1e-4` (whereas collocated central-diff stalls at 50%!).
pub fn measure_mac_pressure_wave_residual(
    ctx: Arc<GpuContext>,
    res: [u32; 3],
    wave_period_cells: u32,
    sor_iters: u32,
) -> FluidResult<(f64, f64)> {
    measure_wave(ctx, res, wave_period_cells, sor_iters, false, false)
}

/// Measure a MAC pressure mode using the production V-cycle PCG solve.
/// A closed tank has no atmospheric Dirichlet row.
pub fn measure_mgpcg_wave_residual(
    ctx: Arc<GpuContext>,
    res: [u32; 3],
    period: u32,
    iters: u32,
    closed: bool,
) -> FluidResult<(f64, f64)> {
    measure_wave(ctx, res, period, iters, true, closed)
}

fn measure_wave(
    ctx: Arc<GpuContext>,
    res: [u32; 3],
    wave_period_cells: u32,
    sor_iters: u32,
    v6: bool,
    closed: bool,
) -> FluidResult<(f64, f64)> {
    let domain = DomainConfig {
        resolution: res,
        domain_min: [0.0; 3],
        domain_max: res.map(|n| n as f32),
        boundaries: if closed {
            BoundaryMask::all_closed()
        } else {
            BoundaryMask::open_top()
        },
        liquid: LiquidConfig {
            v6,
            pressure_iters: sor_iters,
            max_particles: 1,
            whitewater: crate::WhitewaterConfig {
                enabled: false,
                ..Default::default()
            },
            ..Default::default()
        },
        ..Default::default()
    };
    let solver = GpuLiquidSolver::new(ctx.clone(), domain)?;
    let [nx, ny, nz] = res.map(|n| n as usize);
    let row = nx + 1;
    let plane = row * (ny + 1);
    let len = plane * (nz + 1);
    let mut initial = vec![[0.0; 4]; len];
    let period = wave_period_cells.max(2) as f32;
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..=nx {
                let face = &mut initial[x + y * row + z * plane];
                face[0] = (std::f32::consts::TAU * x as f32 / period).sin();
                if x < nx {
                    face[3] = 1.0;
                }
            }
        }
    }
    let norm = |v: &[[f32; 4]]| {
        let mut sum = 0.0;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let i = x + y * row + z * plane;
                    let div =
                        v[i + 1][0] - v[i][0] + v[i + row][1] - v[i][1] + v[i + plane][2] - v[i][2];
                    sum += f64::from(div).powi(2);
                }
            }
        }
        sum.sqrt()
    };
    ctx.queue
        .write_buffer(&solver.grid.vel, 0, cast_slice(&initial));
    ctx.queue
        .write_buffer(&solver.grid.vel_rhs, 0, cast_slice(&initial));
    solver.write_pressure_uniforms(solver.domain.frame_dt());
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        solver.project(&mut pass, 0);
    }
    ctx.queue.submit(Some(encoder.finish()));
    let projected = ctx.read_buffer_typed::<[f32; 4]>(&solver.grid.vel, len)?;
    Ok((norm(&initial), norm(&projected)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capillary_step_follows_the_voxel_and_the_stiffest_liquid() {
        // Blood at 0.1 mm: 57 microseconds. A room-scale voxel sets no
        // practical limit, and a liquid without surface tension none at all.
        let blood = (1060.0, 0.052);
        let fine = capillary_dt(1.0e-4, [blood].into_iter()).unwrap();
        assert!((fine - 5.7e-5).abs() < 2.0e-6, "{fine}");
        let room = capillary_dt(0.012, [blood].into_iter()).unwrap();
        assert!(room > 1.0 / 24.0, "{room}");
        assert_eq!(capillary_dt(1.0e-4, [(1000.0, 0.0)].into_iter()), None);
        // Mercury beside water: the smaller step wins.
        let pair = capillary_dt(1.0e-3, [(1000.0, 0.072), (13534.0, 0.485)].into_iter()).unwrap();
        let water = capillary_dt(1.0e-3, [(1000.0, 0.072)].into_iter()).unwrap();
        assert!(pair <= water);
    }

    #[test]
    fn boundary_masks_match_shader_bits() {
        let (closed, open) = boundary_masks(BoundaryMask::all_closed());
        assert_eq!(closed, 0b11_1111);
        assert_eq!(open, 0);

        let (closed, open) = boundary_masks(BoundaryMask::open_top());
        assert_eq!(closed, 0b01_1111);
        assert_eq!(open, 1 << 5);

        let (closed, open) = boundary_masks(BoundaryMask::open_sides_and_top());
        assert_eq!(closed, 1 << 4);
        assert_eq!(open, (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4) | (1 << 5));
    }

    #[test]
    fn bitonic_network_covers_every_stage() {
        assert_eq!(bitonic_steps(1), Vec::new());
        assert_eq!(
            bitonic_steps(8),
            vec![(2, 1), (4, 2), (4, 1), (8, 4), (8, 2), (8, 1)]
        );
        assert_eq!(bitonic_step_count(8), 6);
        assert_eq!(bitonic_step_count(1), 0);
        assert_eq!(bitonic_step_count(524_288), 190);
        assert_eq!(bitonic_steps(8).len() as u32, bitonic_step_count(8));
    }

    #[test]
    fn workgroup_splitting_covers_large_grids() {
        // One dimension is enough while the cell count fits the device limit.
        assert_eq!(
            check_workgroups_2d(64, "grid", 65_535, GRID_WORKGROUP_SIZE).unwrap(),
            (1, 1)
        );
        assert_eq!(
            check_workgroups_2d(3_000_000, "grid", 65_535, GRID_WORKGROUP_SIZE).unwrap(),
            (23_438, 1)
        );

        // 192^3 and 512^3 cells exceed one dimension and spread over Y.
        for cells in [192u64.pow(3), 256u64.pow(3), 512u64.pow(3)] {
            let (x, y) = check_workgroups_2d(cells, "grid", 65_535, GRID_WORKGROUP_SIZE).unwrap();
            assert!(x <= 65_535 && y <= 65_535);
            let covered = u64::from(x) * u64::from(y) * u64::from(GRID_WORKGROUP_SIZE);
            assert!(covered >= cells);
            assert!(covered - u64::from(y) * u64::from(GRID_WORKGROUP_SIZE) < cells);
        }
    }
    #[test]
    fn sort_padding_rounds_up() {
        assert_eq!(padded_particle_count(0), 1);
        assert_eq!(padded_particle_count(1), 1);
        assert_eq!(padded_particle_count(3), 4);
        assert_eq!(padded_particle_count(1024), 1024);
        assert_eq!(padded_particle_count(1025), 2048);
    }

    #[test]
    fn normalized_particles_preserve_apic_row2_and_flag_bit() {
        let active = GpuParticle {
            pos_mass: [1.0, 2.0, 3.0, 0.0],
            c2_flags: [0.25, -0.5, 0.75, f32::from_bits(1)],
            ..GpuParticle::default()
        };
        let active = normalize_particle(active, 0.125);
        assert!((active.pos_mass[3] - 1.0).abs() < f32::EPSILON);
        assert!((active.vel_vol[3] - 0.125).abs() < f32::EPSILON);
        assert!((active.c2_flags[0] - 0.25).abs() < f32::EPSILON);
        assert_eq_bit(&active);

        let inactive = normalize_particle(GpuParticle::default(), 0.125);
        assert_eq!(inactive.c2_flags[0], 0.0);
        assert_eq!(inactive.c2_flags[3], 0.0);
        assert_eq!(inactive.c2_flags[3].to_bits() & 1, 0);

        let dirty = GpuParticle {
            pos_mass: [f32::NAN, 0.0, 0.0, f32::INFINITY],
            c0_wet: [0.0, 0.0, 0.0, 7.0],
            ..GpuParticle::default()
        };
        let dirty = normalize_particle(dirty, 0.5);
        assert_eq!(dirty.pos_mass[0], 0.0);
        assert_eq!(dirty.pos_mass[3], 1.0);
        assert!((dirty.c0_wet[3] - 1.0).abs() < f32::EPSILON);
    }

    fn assert_eq_bit(particle: &GpuParticle) {
        assert_eq!(particle.c2_flags[3].to_bits() & 1, 1);
    }

    #[test]
    fn fixed_point_speed_decodes() {
        assert!((sanitize_speed(4096 * 5) - 5.0).abs() < 1.0e-4);
        assert_eq!(sanitize_speed(0), 0.0);
    }
}

#[cfg(test)]
mod sealed_links {
    use super::*;

    #[test]
    fn spray_birth_phase_controls_one_swept_drift() {
        let ctx = GpuContext::acquire().unwrap();
        let mut domain = DomainConfig {
            resolution: [8; 3],
            domain_min: [0.; 3],
            domain_max: [0.08; 3],
            gravity: [0.; 3],
            fps: 100.,
            ..Default::default()
        };
        domain.liquid.v6 = true;
        domain.liquid.whitewater.enabled = true;
        domain.liquid.whitewater.max_particles = 64;
        domain.liquid.foam.enabled = true;
        domain.liquid.max_particles = 64;
        let mut s = GpuLiquidSolver::new(ctx.clone(), domain).unwrap();
        // Force coincident foam requests in dry air. These should be
        // born as spray, with independent substep phases and directions.
        let p = GpuParticle {
            pos_mass: [0.04, 0.04, 0.04, 0.001],
            vel_vol: [1., 0., 0., 1e-6],
            c2_flags: [0., 0., 0., f32::from_bits(5 | (1 << 19))],
            ..Default::default()
        };
        s.append_particles(&[p; 64]).unwrap();
        let dt = 0.01;
        s.write_sim_uniforms(0, 1, 1, 0, 0., dt, &[64]);
        s.write_collider_uniforms(&[], 0, 0, 1, 1, 0.).unwrap();
        let run = || {
            // Drift consumes the one-shot request bit. Replay from identical parents.
            ctx.queue
                .write_buffer(&s.particles, 0, cast_slice(&[p; 64]));
            let chord = [0.7_f32, 0.15, 0.];
            ctx.queue
                .write_buffer(&s.counters, 24 * 4, cast_slice(&[chord; 64]));
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            encoder.clear_buffer(&s.whitewater, 0, None);
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                dispatch(
                    &mut pass,
                    "birth",
                    &s.pipelines.secondary.as_ref().unwrap().spawn,
                    &s.binds.whitewater[0],
                    (1, 1, 1),
                );
                dispatch(
                    &mut pass,
                    "sweep",
                    &s.pipelines.advect,
                    &s.binds.collider[0],
                    (1, 1, 1),
                );
            }
            ctx.queue.submit([encoder.finish()]);
            ctx.read_buffer_typed::<PackedDrop>(&s.whitewater, 64)
                .unwrap()
        };
        let records = run();
        assert_eq!(records, run(), "slot and substep must replay");
        let mut bins = [0; 8];
        let mut transverse = 0.;
        for (i, raw) in records.into_iter().enumerate() {
            let w = s.unpack_drop(i, raw).unwrap().drop;
            assert_eq!(w.vel_kind[3], 0.);
            let born = w.meta[2];
            assert!(born > 0. && born < dt);
            bins[(born * 8. / dt) as usize] += 1;
            transverse += w.vel_kind[1].abs();
            for a in 0..3 {
                let expected =
                    p.pos_mass[a] + born * [0.7, 0.15, 0.][a] + (dt - born) * w.vel_kind[a];
                assert!((w.pos_life[a] - expected).abs() < 2e-6);
            }
        }
        assert!(bins.iter().all(|&n| n > 0), "{bins:?}");
        assert!(transverse > 1.);
    }

    #[test]
    fn disconnected_tanks_balance_sources_without_disturbing_an_air_pocket() {
        let ctx = GpuContext::acquire().unwrap();
        let mut domain = DomainConfig {
            resolution: [23, 8, 8],
            domain_min: [0.; 3],
            domain_max: [0.23, 0.08, 0.08],
            boundaries: BoundaryMask::all_closed(),
            ..Default::default()
        };
        domain.liquid.v6 = true;
        domain.liquid.max_particles = 1;
        domain.liquid.surface_tension = 0.;
        domain.liquid.pressure_iters = 32;
        domain.liquid.whitewater.enabled = false;
        let mut solver = GpuLiquidSolver::new(ctx.clone(), domain).unwrap();
        solver.cpu_band = true;
        let mut walls = vec![[0f32, 0., 0., 10.]; 23 * 8 * 8];
        for (i, cell) in walls.iter_mut().enumerate() {
            if matches!(i % 23, 6 | 15) {
                cell[3] = -1.;
            }
        }
        ctx.queue
            .write_buffer(&solver.grid.obs_sdf, 0, cast_slice(&walls));
        // Two full tanks request incompatible expansions of opposite signs.
        // A third component has an atmospheric anchor and a nonzero kick.
        let run = |left: f32, middle: f32| {
            let mut faces = vec![[0f32; 4]; 24 * 9 * 9];
            for (i, face) in faces.iter_mut().enumerate() {
                let x = i % 24;
                face[3] = match x {
                    0..=5 => left,
                    7..=14 => middle,
                    16..=20 => 1.,
                    _ => 0.,
                };
                if x == 18 {
                    face[0] = 0.25;
                }
            }
            ctx.queue
                .write_buffer(&solver.grid.vel, 0, cast_slice(&faces));
            ctx.queue
                .write_buffer(&solver.grid.vel_rhs, 0, cast_slice(&faces));
            solver.write_pressure_uniforms(0.001);
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                solver.project(&mut pass, 0);
            }
            ctx.queue.submit([encoder.finish()]);
            ctx.read_buffer_typed::<f32>(&solver.grid.pressure, 23 * 8 * 8)
                .unwrap()
        };
        let reference = run(1., 1.);
        let charged = run(1.4, 0.65);
        assert!(reference[16].abs() > 100.);
        assert_eq!(charged[0], 0.);
        assert_eq!(charged[7], 0.);
        for (i, (&x, &y)) in charged.iter().zip(&reference).enumerate() {
            assert!((x - y).abs() < 0.2, "cell {i}: {x} vs {y}");
        }
    }

    #[test]
    fn closed_tank_removes_uniform_compression_and_pins_the_gauge() {
        let ctx = GpuContext::acquire().unwrap();
        let mut domain = DomainConfig {
            resolution: [8; 3],
            domain_min: [0.; 3],
            domain_max: [0.08; 3],
            boundaries: BoundaryMask::all_closed(),
            ..Default::default()
        };
        domain.liquid.v6 = true;
        domain.liquid.max_particles = 1;
        domain.liquid.whitewater.enabled = false;
        domain.liquid.pressure_iters = 16;
        let mut solver = GpuLiquidSolver::new(ctx.clone(), domain).unwrap();
        solver.pressure_initialized = true;
        // Uniform excess mass requests a source everywhere, impossible with
        // sealed walls. Add one internal face impulse to force a nonzero solve.
        let mut state = vec![[0_f32, 0., 0., 1.5]; 9 * 9 * 9];
        state[4 + 9 * (4 + 9 * 4)][0] = 0.25;
        let mut control: Vec<f32> = Vec::new();
        for mass in [1.0, 1.5] {
            for face in &mut state {
                face[3] = mass;
            }
            ctx.queue
                .write_buffer(&solver.grid.vel, 0, cast_slice(&state));
            ctx.queue
                .write_buffer(&solver.grid.vel_rhs, 0, cast_slice(&state));
            ctx.queue
                .write_buffer(&solver.grid.pressure, 0, cast_slice(&[50_f32; 512]));
            solver.write_pressure_uniforms(0.001);
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                solver.project(&mut pass, 0);
            }
            ctx.queue.submit([encoder.finish()]);
            let pressure = ctx
                .read_buffer_typed::<f32>(&solver.grid.pressure, 512)
                .unwrap();
            assert_eq!(pressure[0], 0.);
            assert!(pressure.iter().any(|p| p.abs() > 10.));
            if !control.is_empty() {
                for (&p, &q) in pressure.iter().zip(&control) {
                    assert!((p - q).abs() < 0.1, "{p} vs {q}");
                }
            }
            control = pressure;
        }
    }

    #[test]
    fn sealed_face_blocks_pressure_gradient() {
        if !crate::gpu_context::gpu_available() {
            return;
        }
        let ctx = GpuContext::acquire().unwrap();
        let mut d = DomainConfig {
            resolution: [12; 3],
            domain_min: [0.; 3],
            domain_max: [0.12; 3],
            fps: 100.,
            ..Default::default()
        };
        d.liquid.whitewater.enabled = false;
        d.liquid.max_particles = 16;
        let s = GpuLiquidSolver::new(ctx.clone(), d).unwrap();
        let cell = 12 * 12 * 12;
        let face = 13 * 13 * 13;
        let sdf: Vec<[f32; 4]> = (0..cell)
            .map(|i| {
                let x = i % 12;
                let dist = (x as f32 + 0.5) - 5.;
                [dist.signum(), 0., 0., (dist.abs() - 0.1) * 0.01]
            })
            .collect();
        let pressure: Vec<f32> = (0..cell)
            .map(|i| if i % 12 < 5 { 0. } else { 1000. })
            .collect();
        let state = vec![[0_f32, 0., 0., 1.]; face];
        for (buf, bytes) in [
            (&s.grid.vel, cast_slice(&state)),
            (&s.grid.vel_rhs, cast_slice(&state)),
            (&s.grid.obs_sdf, cast_slice(&sdf)),
            (&s.grid.pressure, cast_slice(&pressure)),
        ] {
            ctx.queue.write_buffer(buf, 0, bytes);
        }
        s.write_pressure_uniforms(0.001);
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            dispatch(
                &mut pass,
                "gradient",
                &s.pipelines.subtract_gradient,
                &s.binds.pressure[0],
                (s.face_groups.0, s.face_groups.1, 1),
            );
        }
        ctx.queue.submit([encoder.finish()]);
        let vel = ctx
            .read_buffer_typed::<[f32; 4]>(&s.grid.vel, face)
            .unwrap();
        let u = vel[5 + 13 * (6 + 13 * 6)][0];
        assert_eq!(u, 0.);
    }

    #[test]
    fn sealed_face_blocks_dye_exchange() {
        if !crate::gpu_context::gpu_available() {
            return;
        }
        use crate::session::FluidSession;
        use serde_json::json;
        let mut d = DomainConfig {
            resolution: [12; 3],
            domain_min: [0.; 3],
            domain_max: [0.12; 3],
            gravity: [0.; 3],
            fps: 100.,
            ..Default::default()
        };
        d.liquid.whitewater.enabled = false;
        d.liquid.max_particles = 64;
        d.liquid.enable_morton_sort = false;
        d.liquid.mixing_rate = 10.;
        d.liquid.viscosity_iters = 0;
        d.liquid.pressure_iters = 0;
        d.liquid.surface_tension = 0.;
        let mut s = FluidSession::new();
        s.init_domain(d).unwrap();
        for (i, x) in [0.04, 0.05].into_iter().enumerate() {
            let phase = if i == 0 {
                json!(null)
            } else {
                json!({"color":[1,1,0]})
            };
            let emitter = json!({
                "id": i.to_string(),
                "shape": {"Box": {"min": [x, 0.06, 0.06], "max": [x + 0.01, 0.07, 0.07]}},
                "initial_velocity": [0, 0, 0], "continuous": false,
                "particles_per_cell": 1, "jitter": 0, "start_frame": 0,
                "enabled": true, "phase": phase
            });
            s.add_emitter(serde_json::from_value(emitter).unwrap())
                .unwrap();
        }
        let pane = json!({
            "id": "pane",
            "shape": {"Box": {"center": [0.05, 0.06, 0.06], "half_extents": [0.001, 0.06, 0.06]}},
            "linear_velocity": [0, 0, 0], "angular_velocity": [0, 0, 0],
            "sticky": false, "enabled": true
        });
        s.add_obstacle(serde_json::from_value(pane).unwrap())
            .unwrap();
        s.step_frame().unwrap();
        let p = s.read_particles().unwrap();
        assert_eq!(p.len(), 2);
        let dye: Vec<_> = p
            .iter()
            .map(|v| (v.phase_fractions()[1] * 1023.).round() as u32)
            .collect();
        assert_eq!(dye, [0, 1023]);
    }
}
