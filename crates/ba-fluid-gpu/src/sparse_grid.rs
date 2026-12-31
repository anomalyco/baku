//! O(1) page-table sparse 8^3 brick grid for `shaders/sparse_bricks.wgsl`.
//!
//! A [`SparseBrickGrid`] owns every resource the four-stage brick pass needs, and
//! records that pass into a caller-supplied [`wgpu::CommandEncoder`]:
//!
//! | binding | buffer | contents |
//! |---------|--------|----------|
//! | 0 | `params` | `GpuSparseParams` uniform (64 B): `grid_dims`, `brick_dims`, `pool`, `domain_min_inv_dx` |
//! | 1 | caller (`data_in`) | `GpuParticle` stream (5 `vec4<f32>` per particle) or gas scalars (1 `vec4<f32>` per cell) |
//! | 2 | `brick_flags` | `atomic<u32>` per brick; `1` = active this frame |
//! | 3 | `page_table` | `u32` per brick; `0` = inactive, otherwise `slot + 1` |
//! | 4 | `active_bricks` | compacted 30-bit brick keys, slot order is unspecified |
//! | 5 | caller (`counters`) | `GpuCounters`; slot 4 = active brick count, slot 5 = overflow flags |
//! | 6 | `dispatch_args` | `(x, y, 1, brick_count)`, ready for an indirect dispatch |
//!
//! Brick keys pack `(bx, by, bz)` as `bx | (by << 10) | (bz << 20)`, which caps the
//! domain at 1024 bricks (8192 voxels) per axis. [`pack_brick_coord`] and
//! [`unpack_brick_coord`] are the Rust counterparts of the shader's `brick_key()`.
//!
//! The page table stays zero-initialised: an inactive brick is `0`, an active brick
//! stores `slot + 1`, so slot 0 is never mistaken for "no brick".

use std::borrow::Cow;
use std::sync::Arc;
use std::time::Duration;

use bytemuck::bytes_of;

use crate::config::{BRICK_DIM, DomainConfig};
use crate::error::{FluidError, FluidResult};
use crate::gpu_context::GpuContext;
use crate::types::{GpuCounters, GpuDispatchArgs, GpuParticle, GpuSparseParams};

/// Workgroup size of every `sparse_bricks.wgsl` entry point except `write_dispatch_args`.
const WORKGROUP_SIZE: u32 = 64;

/// Upper bound on how long a blocking sparse-brick read-back waits for the GPU.
const READBACK_TIMEOUT: Duration = Duration::from_secs(30);

/// Bits per packed brick coordinate field (10 bits => 1024 bricks => 8192 voxels per axis).
const BRICK_KEY_BITS: u32 = 10;

/// Mask of one packed brick coordinate field.
const BRICK_KEY_MASK: u32 = (1 << BRICK_KEY_BITS) - 1;

/// Maximum number of bricks along one axis that the 30-bit key can represent.
const MAX_BRICKS_PER_AXIS: u32 = BRICK_KEY_MASK + 1;

/// `data_in` stride of a liquid particle in `vec4<f32>` units (`GpuParticle` = 80 B).
const LIQUID_STRIDE_VEC4: u32 = 5;

/// `data_in` stride of a gas cell in `vec4<f32>` units (density, temperature, fuel, flame = 16 B).
const GAS_STRIDE_VEC4: u32 = 1;

/// Bytes per liquid particle in `data_in`.
const PARTICLE_BYTES: u64 = std::mem::size_of::<GpuParticle>() as u64;

/// Bytes per gas cell in `data_in`.
const SCALAR_BYTES: u64 = 16;

/// Size of [`GpuSparseParams`] in bytes; also the uniform binding's `min_binding_size`.
const PARAMS_BYTES: u64 = std::mem::size_of::<GpuSparseParams>() as u64;

/// Size of the indirect dispatch argument block in bytes.
const DISPATCH_ARGS_BYTES: u64 = std::mem::size_of::<GpuDispatchArgs>() as u64;

const _: () = assert!(BRICK_DIM == 8);
const _: () = assert!(PARTICLE_BYTES == SCALAR_BYTES * LIQUID_STRIDE_VEC4 as u64);
const _: () = assert!(SCALAR_BYTES == 16 * GAS_STRIDE_VEC4 as u64);
const _: () = assert!(PARAMS_BYTES == 64);
const _: () = assert!(DISPATCH_ARGS_BYTES == 16);
const _: () = assert!(std::mem::size_of::<GpuCounters>() == 32);

/// Packs a brick coordinate into the 30-bit key handed to brick consumers.
///
/// Each axis is clipped to 10 bits (`& 1023`), exactly as the shader does, so
/// `pack_brick_coord(1024, 0, 0) == pack_brick_coord(0, 0, 0)`. The key stays below
/// bit 30, leaving the top two bits clear for flags.
#[must_use]
pub fn pack_brick_coord(bx: u32, by: u32, bz: u32) -> u32 {
    (bx & BRICK_KEY_MASK)
        | ((by & BRICK_KEY_MASK) << BRICK_KEY_BITS)
        | ((bz & BRICK_KEY_MASK) << (2 * BRICK_KEY_BITS))
}

/// Unpacks a 30-bit brick key produced by [`pack_brick_coord`] or read from `active_bricks[]`.
#[must_use]
pub fn unpack_brick_coord(packed: u32) -> [u32; 3] {
    [
        packed & BRICK_KEY_MASK,
        (packed >> BRICK_KEY_BITS) & BRICK_KEY_MASK,
        (packed >> (2 * BRICK_KEY_BITS)) & BRICK_KEY_MASK,
    ]
}

/// Validated brick-grid geometry derived from a [`DomainConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GridLayout {
    /// Voxels per axis `[nx, ny, nz]`.
    voxels: [u32; 3],
    /// Bricks per axis `[ceil(nx/8), ceil(ny/8), ceil(nz/8)]`.
    brick_dims: [u32; 3],
    /// Total page-table entries `bricks_x * bricks_y * bricks_z`.
    total_bricks: u32,
}

impl GridLayout {
    /// Derives and validates the brick grid for `domain`.
    fn from_domain(domain: &DomainConfig) -> FluidResult<Self> {
        let voxels = domain.resolution;
        let brick_dims = domain.brick_dims();
        for (axis, &bricks) in brick_dims.iter().enumerate() {
            if bricks == 0 || bricks > MAX_BRICKS_PER_AXIS {
                return Err(FluidError::InvalidConfig(format!(
                    "sparse brick grid: {bricks} bricks along axis {axis} must be in 1..={MAX_BRICKS_PER_AXIS}"
                )));
            }
        }
        let total_bricks = brick_dims[0]
            .checked_mul(brick_dims[1])
            .and_then(|plane| plane.checked_mul(brick_dims[2]))
            .ok_or_else(|| {
                FluidError::InvalidConfig(format!(
                    "sparse brick grid: {}x{}x{} bricks overflow u32",
                    brick_dims[0], brick_dims[1], brick_dims[2]
                ))
            })?;
        Ok(Self {
            voxels,
            brick_dims,
            total_bricks,
        })
    }
}

/// GPU page table, brick pool and compute pipelines of `sparse_bricks.wgsl`.
///
/// All buffers are allocated once in [`SparseBrickGrid::new`]; per-frame work only records the
/// four compute stages into the caller's encoder.
///
/// The `data_in` binding differs between the liquid and the gas pass, so a bind group is built
/// per encode call (one small allocation per substep, negligible next to a dispatch).
pub struct SparseBrickGrid {
    ctx: Arc<GpuContext>,
    /// Voxels per axis `[nx, ny, nz]`.
    voxels: [u32; 3],
    /// Bricks per axis.
    brick_dims: [u32; 3],
    /// Total page-table entries.
    total_bricks: u32,
    /// Capacity of `active_bricks[]` (always `>= 1`).
    max_active_bricks: u32,
    /// `max_compute_workgroups_per_dimension` of the device, `>= 1`.
    ///
    /// The brick kernels linearize a two-dimensional dispatch, so this is the
    /// per-axis ceiling of the `(x, y, 1)` split of every dispatch.
    max_workgroups: u32,
    /// World-space AABB minimum corner.
    domain_min: [f32; 3],
    /// Reciprocal of the uniform voxel size.
    inv_dx: f32,
    /// `atomic<u32>` per brick: `1` if the brick is active this frame.
    brick_flags: wgpu::Buffer,
    /// `u32` per brick: `0` or `slot + 1`.
    page_table: wgpu::Buffer,
    /// Compacted brick keys of the active page table.
    active_bricks: wgpu::Buffer,
    /// `(workgroups, 1, 1, brick_count)` for indirect brick consumers.
    dispatch_args: wgpu::Buffer,
    /// `GpuSparseParams` uniform, rewritten in-stream by every encode call.
    params: wgpu::Buffer,
    /// The simulation's `GpuCounters` (slot 4 = active bricks, slot 5 = overflow flags).
    counters: wgpu::Buffer,
    bind_group_layout: wgpu::BindGroupLayout,
    clear_pipeline: wgpu::ComputePipeline,
    mark_liquid_pipeline: wgpu::ComputePipeline,
    mark_gas_pipeline: wgpu::ComputePipeline,
    compact_pipeline: wgpu::ComputePipeline,
    dispatch_args_pipeline: wgpu::ComputePipeline,
}

impl SparseBrickGrid {
    /// Allocates the page table, brick pool, dispatch arguments and the five compute pipelines.
    ///
    /// `counters_buf` is the simulation-wide [`GpuCounters`] buffer, shared with the Marching
    /// Cubes and whitewater passes: the brick pass resets slot 4 and sets slot 5's overflow bit,
    /// so the buffer must be created with `STORAGE` usage and be at least 32 bytes long.
    ///
    /// The active-brick pool defaults to the worst case (every brick active). A non-zero
    /// `memory_budget.max_sparse_bricks` caps it; a cap below the number of touching bricks is
    /// handled by the shader, which raises the overflow flag instead of writing out of bounds.
    pub fn new(
        ctx: Arc<GpuContext>,
        domain: &DomainConfig,
        counters_buf: &wgpu::Buffer,
    ) -> FluidResult<Self> {
        domain.validate()?;
        let layout = GridLayout::from_domain(domain)?;

        if !counters_buf.usage().contains(wgpu::BufferUsages::STORAGE) {
            return Err(FluidError::InvalidConfig(
                "sparse brick grid: the shared counters buffer must be created with STORAGE usage"
                    .into(),
            ));
        }
        let counters_bytes = std::mem::size_of::<GpuCounters>() as u64;
        if counters_buf.size() < counters_bytes {
            return Err(FluidError::InvalidConfig(format!(
                "sparse brick grid: the shared counters buffer must hold GpuCounters ({counters_bytes} B), got {} B",
                counters_buf.size()
            )));
        }

        let dx = domain.voxel_size();
        if !dx.is_finite() || dx <= 0.0 {
            return Err(FluidError::InvalidConfig(format!(
                "sparse brick grid: voxel size {dx} must be finite and positive"
            )));
        }

        let device = &ctx.device;
        let limits = device.limits();
        let max_binding = limits.max_storage_buffer_binding_size;
        let max_workgroups = limits.max_compute_workgroups_per_dimension.max(1);

        // Every entry point linearizes `gid.x + gid.y * (num_workgroups.x * 64)`,
        // so a pass may span `max_workgroups` rows of `max_workgroups`
        // workgroups. Both dimensions are checked here: 512^3 voxels need about
        // 2.1M workgroups, far inside 65535^2, while an absurd resolution fails
        // loudly instead of silently dropping the tail of the grid.
        let dispatch_slots = u64::from(max_workgroups) * u64::from(max_workgroups);
        let gas_cells = u64::from(layout.voxels[0])
            .saturating_mul(u64::from(layout.voxels[1]))
            .saturating_mul(u64::from(layout.voxels[2]));
        for (what, elements) in [
            ("page table", u64::from(layout.total_bricks)),
            ("gas grid", gas_cells),
            ("liquid particle", u64::from(domain.liquid.max_particles)),
        ] {
            let groups = u64::from(workgroups(elements));
            if groups > dispatch_slots {
                return Err(FluidError::InvalidConfig(format!(
                    "sparse brick grid: the {what} pass needs {groups} workgroups, but the device \
                     allows only {max_workgroups} per dispatch dimension ({dispatch_slots} in a \
                     2D split)"
                )));
            }
        }

        let table_bytes = u64::from(layout.total_bricks) * 4;
        if table_bytes > max_binding || table_bytes > limits.max_buffer_size {
            return Err(FluidError::InvalidConfig(format!(
                "sparse brick grid: {} page-table entries ({table_bytes} B) exceed the device limit \
                 (storage binding {max_binding} B, buffer {} B)",
                layout.total_bricks, limits.max_buffer_size
            )));
        }

        let requested_cap = match domain.memory_budget.max_sparse_bricks {
            0 => layout.total_bricks,
            explicit => explicit.min(layout.total_bricks),
        };
        let slots = u64::from(requested_cap)
            .max(1)
            .min(max_binding / 4)
            .min(u64::from(layout.total_bricks));
        let max_active_bricks = u32::try_from(slots).map_err(|_| {
            FluidError::InvalidConfig("sparse brick grid: active brick capacity exceeds u32".into())
        })?;
        let active_bytes = u64::from(max_active_bricks) * 4;

        let requested_bytes = table_bytes * 2 + active_bytes + DISPATCH_ARGS_BYTES + PARAMS_BYTES;
        let budget_bytes = domain.memory_budget.max_vram_bytes;
        if budget_bytes > 0 && requested_bytes > budget_bytes {
            return Err(FluidError::MemoryBudgetExceeded {
                requested_bytes,
                budget_bytes,
                context: format!(
                    "sparse brick page table {}x{}x{} ({} bricks, {max_active_bricks} active slots)",
                    layout.brick_dims[0],
                    layout.brick_dims[1],
                    layout.brick_dims[2],
                    layout.total_bricks
                ),
            });
        }

        let brick_flags = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ba-fluid sparse brick_flags"),
            size: table_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let page_table = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ba-fluid sparse page_table"),
            size: table_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let active_bricks = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ba-fluid sparse active_bricks"),
            size: active_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let dispatch_args = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ba-fluid sparse dispatch_args"),
            size: DISPATCH_ARGS_BYTES,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ba-fluid sparse params"),
            size: PARAMS_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group_layout = create_bind_group_layout(device);
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ba-fluid sparse pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ba-fluid sparse_bricks.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                "../shaders/sparse_bricks.wgsl"
            ))),
        });
        let clear_pipeline = create_pipeline(device, &pipeline_layout, &shader, "clear_bricks");
        let mark_liquid_pipeline =
            create_pipeline(device, &pipeline_layout, &shader, "mark_liquid_bricks");
        let mark_gas_pipeline =
            create_pipeline(device, &pipeline_layout, &shader, "mark_gas_bricks");
        let compact_pipeline = create_pipeline(device, &pipeline_layout, &shader, "compact_bricks");
        let dispatch_args_pipeline =
            create_pipeline(device, &pipeline_layout, &shader, "write_dispatch_args");

        let grid = Self {
            brick_flags,
            page_table,
            active_bricks,
            dispatch_args,
            params,
            counters: counters_buf.clone(),
            bind_group_layout,
            clear_pipeline,
            mark_liquid_pipeline,
            mark_gas_pipeline,
            compact_pipeline,
            dispatch_args_pipeline,
            ctx,
            voxels: layout.voxels,
            brick_dims: layout.brick_dims,
            total_bricks: layout.total_bricks,
            max_active_bricks,
            max_workgroups,
            domain_min: domain.domain_min,
            inv_dx: 1.0 / dx,
        };

        // Idle defaults: one workgroup so an indirect dispatch recorded before the first update
        // is still legal, and a zero brick count so it does no work.
        grid.ctx.queue.write_buffer(
            &grid.dispatch_args,
            0,
            bytes_of(&GpuDispatchArgs {
                x: 1,
                y: 1,
                z: 1,
                _pad: 0,
            }),
        );
        grid.ctx
            .queue
            .write_buffer(&grid.params, 0, bytes_of(&grid.liquid_params(0)));

        Ok(grid)
    }

    /// Records clear -> mark -> compact -> write_dispatch_args for the liquid particle buffer.
    ///
    /// `particle_count` is clamped to the number of `GpuParticle` slots actually present in
    /// `particles_buf`, so a stale count can never read past the buffer. A count of zero still
    /// clears the page table and publishes an empty active-brick list.
    ///
    /// Only bit zero of the raw `c2_flags.w` word marks a live parcel.
    pub fn encode_update_liquid(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        particles_buf: &wgpu::Buffer,
        particle_count: u32,
    ) {
        let capacity = u32::try_from(particles_buf.size() / PARTICLE_BYTES).unwrap_or(u32::MAX);
        let live = particle_count.min(capacity);
        self.upload_params(encoder, &self.liquid_params(live));
        let bind_group = self.create_bind_group(particles_buf);
        let mark = (live > 0).then_some((&self.mark_liquid_pipeline, live));
        self.encode_chain(encoder, &bind_group, mark);
    }

    /// Records clear -> mark -> compact -> write_dispatch_args for the gas scalar buffer.
    ///
    /// `scalars_buf` holds one `vec4<f32>` (density, temperature_k, fuel, flame) per cell.
    /// `threshold` is the density/fuel/flame cutoff; a non-finite or non-positive value falls
    /// back to the shader's 0.01 default instead of poisoning the comparison.
    pub fn encode_update_gas(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        scalars_buf: &wgpu::Buffer,
        threshold: f32,
    ) {
        let cells =
            u64::from(self.voxels[0]) * u64::from(self.voxels[1]) * u64::from(self.voxels[2]);
        let live = cells
            .min(scalars_buf.size() / SCALAR_BYTES)
            .min(u64::from(u32::MAX));
        let live = u32::try_from(live).unwrap_or(u32::MAX);
        let threshold_bits = if threshold.is_finite() && threshold > 0.0 {
            threshold.to_bits()
        } else {
            0
        };
        self.upload_params(encoder, &self.gas_params(live, threshold_bits));
        let bind_group = self.create_bind_group(scalars_buf);
        let mark = (live > 0).then_some((&self.mark_gas_pipeline, live));
        self.encode_chain(encoder, &bind_group, mark);
    }

    /// Reads back the compacted brick coordinates of the most recently encoded update.
    ///
    /// The count comes from `dispatch_args[3]`, which `write_dispatch_args` publishes inside the
    /// command stream, so the result always matches the submitted pass. Blocks until the readback
    /// completes; intended for diagnostics, meshing hand-off and tests, not for the hot path.
    pub fn read_active_bricks(&self) -> FluidResult<Vec<[u32; 3]>> {
        let args = self.read_words(&self.dispatch_args, 0, 4)?;
        let Some(&count) = args.get(3) else {
            return Err(FluidError::GpuExecution(format!(
                "sparse brick readback: expected 4 dispatch words, got {}",
                args.len()
            )));
        };
        let count = count.min(self.max_active_bricks);
        if count == 0 {
            return Ok(Vec::new());
        }
        let keys = self.read_words(&self.active_bricks, 0, u64::from(count))?;
        if keys.len() < count as usize {
            return Err(FluidError::GpuExecution(format!(
                "sparse brick readback: expected {count} brick keys, got {}",
                keys.len()
            )));
        }
        Ok(keys.iter().map(|&key| unpack_brick_coord(key)).collect())
    }

    /// The indirect dispatch arguments `(x, y, 1, brick_count)` of the latest update.
    ///
    /// As `write_dispatch_args` specifies, the launch is split over X and Y so neither axis
    /// exceeds the 65535-workgroup per-dimension limit, with one workgroup per active brick
    /// (and both axes clamped to at least one). The arguments read `(1, 1, 1, 0)` before the
    /// first update.
    #[must_use]
    pub fn dispatch_args_buffer(&self) -> &wgpu::Buffer {
        &self.dispatch_args
    }

    /// Capacity of `active_bricks[]` in bricks.
    #[must_use]
    pub fn max_active_bricks(&self) -> u32 {
        self.max_active_bricks
    }

    /// Total page-table entries (`bricks_x * bricks_y * bricks_z`).
    #[must_use]
    pub fn total_bricks(&self) -> u32 {
        self.total_bricks
    }

    /// Bricks per axis.
    #[must_use]
    pub fn brick_dims(&self) -> [u32; 3] {
        self.brick_dims
    }

    /// The `u32` page table (`0`, or `slot + 1`): input for brick consumers.
    #[must_use]
    pub fn page_table_buffer(&self) -> &wgpu::Buffer {
        &self.page_table
    }

    /// The `atomic<u32>` brick flags of the latest update.
    #[must_use]
    pub fn brick_flags_buffer(&self) -> &wgpu::Buffer {
        &self.brick_flags
    }

    /// The compacted brick key pool (`active_bricks`).
    #[must_use]
    pub fn active_bricks_buffer(&self) -> &wgpu::Buffer {
        &self.active_bricks
    }

    /// Uniform parameters of the liquid pass; `pool.z` stays 0 (full 1-brick halo).
    fn liquid_params(&self, live_particles: u32) -> GpuSparseParams {
        GpuSparseParams {
            grid_dims: [
                self.voxels[0],
                self.voxels[1],
                self.voxels[2],
                live_particles,
            ],
            brick_dims: [
                self.brick_dims[0],
                self.brick_dims[1],
                self.brick_dims[2],
                BRICK_DIM,
            ],
            pool: [self.max_active_bricks, LIQUID_STRIDE_VEC4, 0, 0],
            domain_min_inv_dx: [
                self.domain_min[0],
                self.domain_min[1],
                self.domain_min[2],
                self.inv_dx,
            ],
        }
    }

    /// Uniform parameters of the gas pass; `grid_dims.w` is unused (every cell is visited).
    fn gas_params(&self, live_cells: u32, threshold_bits: u32) -> GpuSparseParams {
        GpuSparseParams {
            grid_dims: [self.voxels[0], self.voxels[1], self.voxels[2], live_cells],
            brick_dims: [
                self.brick_dims[0],
                self.brick_dims[1],
                self.brick_dims[2],
                BRICK_DIM,
            ],
            pool: [self.max_active_bricks, GAS_STRIDE_VEC4, 0, threshold_bits],
            domain_min_inv_dx: [
                self.domain_min[0],
                self.domain_min[1],
                self.domain_min[2],
                self.inv_dx,
            ],
        }
    }

    /// Stages `params` and copies it into the uniform buffer *inside* the command stream.
    ///
    /// A plain `queue.write_buffer()` would be applied at the next submit, i.e. before every
    /// dispatch of this encoder, so a second update recorded in the same encoder (another
    /// substep, or the gas pass after the liquid pass) would silently overwrite the first one's
    /// parameters. The staging buffer is dropped immediately: wgpu keeps command-buffer resources
    /// alive until the submission that references them has finished.
    fn upload_params(&self, encoder: &mut wgpu::CommandEncoder, params: &GpuSparseParams) {
        let staging = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ba-fluid sparse params staging"),
            size: PARAMS_BYTES,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.ctx.queue.write_buffer(&staging, 0, bytes_of(params));
        encoder.copy_buffer_to_buffer(&staging, 0, &self.params, 0, PARAMS_BYTES);
    }

    /// Builds the seven-binding group of `sparse_bricks.wgsl` around one `data_in` buffer.
    fn create_bind_group(&self, data_in: &wgpu::Buffer) -> wgpu::BindGroup {
        let entries = [
            wgpu::BindGroupEntry {
                binding: 0,
                resource: self.params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: data_in.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: self.brick_flags.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: self.page_table.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: self.active_bricks.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: self.counters.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: self.dispatch_args.as_entire_binding(),
            },
        ];
        self.ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ba-fluid sparse brick bind group"),
                layout: &self.bind_group_layout,
                entries: &entries,
            })
    }

    /// Records the four dependent compute stages in one pass (wgpu inserts the storage barriers).
    fn encode_chain(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        bind_group: &wgpu::BindGroup,
        mark: Option<(&wgpu::ComputePipeline, u32)>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("ba-fluid sparse bricks"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, bind_group, &[]);

        // A grid above 64 * 65535 bricks or elements needs more workgroups than
        // one dispatch dimension allows, so every stage is split over Y and
        // packed along X; the shaders linearize the id the same way.
        let (brick_x, brick_y) =
            split_workgroups_2d(u64::from(self.total_bricks), self.max_workgroups);
        pass.set_pipeline(&self.clear_pipeline);
        pass.dispatch_workgroups(brick_x, brick_y, 1);

        if let Some((pipeline, elements)) = mark
            && elements > 0
        {
            let (x, y) = split_workgroups_2d(u64::from(elements), self.max_workgroups);
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(x, y, 1);
        }

        pass.set_pipeline(&self.compact_pipeline);
        pass.dispatch_workgroups(brick_x, brick_y, 1);

        pass.set_pipeline(&self.dispatch_args_pipeline);
        pass.dispatch_workgroups(1, 1, 1);
    }

    /// Copies `count` `u32` words out of `buffer` and blocks on the map.
    fn read_words(&self, buffer: &wgpu::Buffer, offset: u64, count: u64) -> FluidResult<Vec<u32>> {
        let Some(bytes) = count.checked_mul(4) else {
            return Err(FluidError::GpuExecution(
                "sparse brick readback: size overflow".into(),
            ));
        };
        if bytes == 0 {
            return Ok(Vec::new());
        }
        let end = offset.saturating_add(bytes);
        if end > buffer.size() {
            return Err(FluidError::BufferOverflow {
                kind: "sparse brick readback",
                needed: end,
                capacity: buffer.size(),
            });
        }

        let staging = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ba-fluid sparse readback staging"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ba-fluid sparse readback encoder"),
            });
        encoder.copy_buffer_to_buffer(buffer, offset, &staging, 0, bytes);
        self.ctx.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        // Never wait forever: a wedged or lost GPU must surface as an error
        // instead of hanging a Bake run or script. Each failure path unmaps the
        // staging buffer so no mapping is left pending.
        match self.ctx.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(READBACK_TIMEOUT),
        }) {
            Ok(status) if status.wait_finished() => {}
            Ok(status) => {
                staging.unmap();
                return Err(FluidError::GpuExecution(format!(
                    "sparse brick readback poll did not complete ({status:?})"
                )));
            }
            Err(wgpu::PollError::Timeout) => {
                staging.unmap();
                return Err(FluidError::GpuExecution(format!(
                    "timed out after {READBACK_TIMEOUT:?} waiting for the sparse brick readback"
                )));
            }
            Err(err) => {
                staging.unmap();
                return Err(FluidError::GpuExecution(format!(
                    "sparse brick readback poll failed: {err}"
                )));
            }
        }
        match receiver.recv_timeout(READBACK_TIMEOUT) {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                staging.unmap();
                return Err(FluidError::GpuExecution(format!(
                    "sparse brick buffer map failed: {err}"
                )));
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                staging.unmap();
                return Err(FluidError::GpuExecution(format!(
                    "timed out after {READBACK_TIMEOUT:?} waiting for the sparse brick map callback"
                )));
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                staging.unmap();
                return Err(FluidError::GpuExecution(
                    "sparse brick map callback never ran: channel closed".into(),
                ));
            }
        }

        let words = {
            let view = slice.get_mapped_range().map_err(|err| {
                staging.unmap();
                FluidError::GpuExecution(format!("sparse brick mapped range failed: {err}"))
            })?;
            let bytes: &[u8] = view.as_ref();
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| u32::from_le_bytes(*word))
                .collect::<Vec<u32>>()
        };
        staging.unmap();
        Ok(words)
    }
}

impl std::fmt::Debug for SparseBrickGrid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SparseBrickGrid")
            .field("voxels", &self.voxels)
            .field("brick_dims", &self.brick_dims)
            .field("total_bricks", &self.total_bricks)
            .field("max_active_bricks", &self.max_active_bricks)
            .finish_non_exhaustive()
    }
}

/// Creates the group-0 layout of `sparse_bricks.wgsl` (bindings 0..=6).
fn create_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ba-fluid sparse brick bind group layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(PARAMS_BYTES),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    })
}

/// Compiles one entry point of `sparse_bricks.wgsl` against the shared pipeline layout.
fn create_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry_point: &'static str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry_point),
        layout: Some(layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

/// Number of `WORKGROUP_SIZE`-wide workgroups needed for `elements`, never zero.
fn workgroups(elements: u64) -> u32 {
    u32::try_from(elements.div_ceil(u64::from(WORKGROUP_SIZE)).max(1)).unwrap_or(u32::MAX)
}

/// Splits `elements` into a checked `(x, y)` dispatch of `(x, y, 1)`.
///
/// `clear_bricks`, `mark_liquid_bricks`, `mark_gas_bricks` and
/// `compact_bricks` all linearize `gid.x + gid.y * (num_workgroups.x * 64)`,
/// so each axis must stay at or below the device's
/// `max_compute_workgroups_per_dimension` (65535 on every current backend,
/// i.e. a single dimension covers only 4.2M elements). Grids above that, such
/// as 512^3 (134M voxels), are split over Y and packed tight along X.
/// `SparseBrickGrid::new` rejects a grid that would not fit in
/// `max_workgroups^2` workgroups at all, so the clamp below never drops work.
fn split_workgroups_2d(elements: u64, max_workgroups: u32) -> (u32, u32) {
    let limit = max_workgroups.max(1);
    let groups = workgroups(elements);
    if groups <= limit {
        return (groups, 1);
    }
    let y = groups.div_ceil(limit).clamp(1, limit);
    let x = groups.div_ceil(y).clamp(1, limit);
    (x, y)
}

pub use crate::liquid_solver::sparse::{ParkedTile, SPARSE_BRICK_DIM, SparseLiquidSolver, SparseStats};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{MemoryBudgetConfig, SolverMode};

    fn domain(resolution: [u32; 3]) -> DomainConfig {
        DomainConfig {
            mode: SolverMode::Liquid,
            resolution,
            domain_min: [-1.0, -2.0, 0.0],
            domain_max: [1.0, 2.0, 4.0],
            ..DomainConfig::default()
        }
    }

    #[test]
    fn brick_keys_round_trip() {
        for (bx, by, bz) in [
            (0, 0, 0),
            (1, 0, 0),
            (0, 1, 0),
            (0, 0, 1),
            (7, 5, 3),
            (1023, 1023, 1023),
        ] {
            assert_eq!(
                unpack_brick_coord(pack_brick_coord(bx, by, bz)),
                [bx, by, bz]
            );
        }
    }

    #[test]
    fn brick_keys_match_shader_bit_layout() {
        assert_eq!(pack_brick_coord(1, 0, 0), 1);
        assert_eq!(pack_brick_coord(0, 1, 0), 1 << 10);
        assert_eq!(pack_brick_coord(0, 0, 1), 1 << 20);
        assert!(pack_brick_coord(1023, 1023, 1023) < 1 << 30);
    }

    #[test]
    fn brick_keys_clip_out_of_range_axes() {
        assert_eq!(
            pack_brick_coord(1024, 2048, 4096),
            pack_brick_coord(0, 0, 0)
        );
        assert_eq!(unpack_brick_coord(u32::MAX), [1023, 1023, 1023]);
    }

    #[test]
    fn layout_matches_domain_brick_dims() {
        let layout = GridLayout::from_domain(&domain([128, 128, 128])).expect("valid domain");
        assert_eq!(layout.voxels, [128, 128, 128]);
        assert_eq!(layout.brick_dims, [16, 16, 16]);
        assert_eq!(layout.total_bricks, 4096);

        let layout = GridLayout::from_domain(&domain([8, 17, 512])).expect("valid domain");
        assert_eq!(layout.brick_dims, [1, 3, 64]);
        assert_eq!(layout.total_bricks, 192);
    }

    #[test]
    fn new_rejects_an_out_of_range_resolution_before_touching_the_gpu() {
        // `SparseBrickGrid::new` validates the domain first, so a resolution below
        // `MIN_GRID_RES` never reaches buffer allocation.
        let mut bad = domain([128, 128, 128]);
        bad.resolution[0] = 4;
        let message = bad
            .validate()
            .expect_err("resolution 4 must be rejected")
            .to_string();
        assert!(
            message.contains("resolution[0]"),
            "unexpected message: {message}"
        );
    }

    #[test]
    fn workgroup_counts_cover_every_element() {
        assert_eq!(workgroups(0), 1);
        assert_eq!(workgroups(1), 1);
        assert_eq!(workgroups(64), 1);
        assert_eq!(workgroups(65), 2);
        assert_eq!(workgroups(4096), 64);
        assert_eq!(workgroups(u64::MAX), u32::MAX);
    }

    #[test]
    fn two_dimensional_split_keeps_every_axis_under_the_limit() {
        // Small counts stay one-dimensional.
        assert_eq!(split_workgroups_2d(0, 65_535), (1, 1));
        assert_eq!(split_workgroups_2d(4096, 65_535), (64, 1));
        assert_eq!(split_workgroups_2d(64 * 65_535, 65_535), (65_535, 1));

        // One element over the 1D ceiling moves into a second row.
        assert_eq!(split_workgroups_2d(64 * 65_535 + 1, 65_535), (32_768, 2));

        for (cells, limit) in [
            (512u64 * 512 * 512, 65_535u32), // 134M voxels, 2.1M workgroups
            (1000u64 * 1000 * 1000, 65_535), // 1G voxels, 15.6M workgroups
            (1u64 << 34, 65_535),            // 17.2G voxels, still one Y row of 4097
            (64 * 65_535 * 2, 65_535),
        ] {
            let (x, y) = split_workgroups_2d(cells, limit);
            assert!(x >= 1 && y >= 1);
            assert!(x <= limit, "x {x} exceeds the limit {limit}");
            assert!(y <= limit, "y {y} exceeds the limit {limit}");
            let groups = u64::from(workgroups(cells));
            assert!(
                u64::from(x) * u64::from(y) >= groups,
                "{x}x{y} does not cover {groups} workgroups"
            );
            // Packed tight: no row may be dropped and X stays full.
            assert!(u64::from(x) * u64::from(y) < groups + u64::from(y).max(1));
        }
    }

    #[test]
    fn memory_budget_default_allows_the_full_page_table() {
        let budget = MemoryBudgetConfig::default();
        assert_eq!(budget.max_sparse_bricks, 0);
        assert!(budget.max_vram_bytes >= 4096 * 2 * 4);
    }
}
