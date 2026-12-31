//! GPU-resident sparse 8^3 active-brick FLIP/APIC liquid solver with
//! lossless host-RAM sleeping-brick paging.
//!
//! Every grid buffer is allocated only for active 8x8x8 bricks around live
//! particles plus a ghost halo. Brick lookup is an open-addressing GPU hash
//! table with cached six-neighbour slot indices, so there is no dense
//! nx*ny*nz allocation and no packed coordinate bit limit.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::num::NonZeroU64;

use bytemuck::{bytes_of, cast_slice};
use glam::Vec3;

use crate::collider::{Collider, ColliderShape, SDF_FAR};
use crate::config::DomainConfig;
use crate::error::{FluidError, FluidResult};
use crate::gpu_context::GpuContext;
use crate::types::{GpuColliderPrim, GpuParticle};

/// Leaf brick edge length in voxels.
pub const SPARSE_BRICK_DIM: u32 = 8;
/// Cells per leaf brick.
const CELLS_PER_BRICK: u32 = 512;
/// Linearization workgroup size shared with the WGSL entry points.
const WORKGROUP_SIZE: u32 = 64;
/// Bytes per solid cell (vec4 f32).
const SOLID_CELL_BYTES: u64 = 16;
/// Bytes per solid leaf brick (512 * 16).
const SOLID_BRICK_BYTES: u64 = SOLID_CELL_BYTES * CELLS_PER_BRICK as u64;
/// Macro-tile edge in voxels (2x2x2 leaf bricks) for sleeping-brick paging.
const MACRO_TILE_CELLS: f32 = 16.0;
/// Initial brick pool capacity (one brick keeps every binding non-zero).
const INITIAL_BRICK_CAPACITY: u32 = 1;
/// Initial hash-table capacity.
const INITIAL_HASH_CAPACITY: u32 = 64;

const _: () = assert!(SPARSE_BRICK_DIM == 8);
const _: () = assert!(std::mem::size_of::<GpuParticle>() == 80);
const _: () = assert!(std::mem::size_of::<GpuColliderPrim>() == 128);

type Aabb = ([f32; 3], [f32; 3]);

/// Per-frame statistics and occupancy of the sparse solver.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SparseStats {
    pub active_bricks: u32,
    pub total_domain_bricks: u64,
    pub allocated_brick_capacity: u32,
    pub gpu_grid_bytes: u64,
    pub dense_equivalent_bytes: u64,
    pub resident_particles: u32,
    pub sleeping_tiles: usize,
    pub sleeping_particles: usize,
    pub paged_out_events: u64,
    pub paged_in_events: u64,
    pub pressure_iters: u32,
    pub pressure_residual: f32,
}

/// Sleeping 16^3 macro-tile parked bit-exactly in host RAM.
#[derive(Debug, Clone)]
pub struct ParkedTile {
    pub particles: Vec<GpuParticle>,
    pub min: [f32; 3],
    pub max: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct SparseParams {
    grid_dims: [u32; 4],
    brick_dims: [u32; 4],
    counts: [u32; 4],
    domain_min_dx: [f32; 4],
    domain_max_inv_dx: [f32; 4],
    gravity_dt: [f32; 4],
    liquid: [f32; 4],
    solver: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<SparseParams>() == 128);

#[derive(Clone, Copy)]
enum BindKind {
    Uniform,
    StorageRead,
    StorageRw,
}

fn make_layout(
    device: &wgpu::Device,
    label: &str,
    entries: &[(u32, BindKind)],
) -> wgpu::BindGroupLayout {
    let entries: Vec<wgpu::BindGroupLayoutEntry> = entries
        .iter()
        .map(|&(binding, kind)| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: match kind {
                BindKind::Uniform => wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(std::mem::size_of::<SparseParams>() as u64),
                },
                BindKind::StorageRead => wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                BindKind::StorageRw => wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            },
            count: None,
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    })
}

fn make_bind_group(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    entries: &[(u32, &wgpu::Buffer)],
) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry<'_>> = entries
        .iter()
        .map(|&(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
}

fn make_pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    entry_point: &'static str,
    layouts: &[Option<&wgpu::BindGroupLayout>],
) -> wgpu::ComputePipeline {
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(entry_point),
        bind_group_layouts: layouts,
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry_point),
        layout: Some(&pipeline_layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

fn make_storage(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

struct SparseLayouts {
    g0_p: wgpu::BindGroupLayout,
    g0_ph: wgpu::BindGroupLayout,
    g0_po: wgpu::BindGroupLayout,
    g0_pon: wgpu::BindGroupLayout,
    g1_vva: wgpu::BindGroupLayout,
    g1_a: wgpu::BindGroupLayout,
    g1_v: wgpu::BindGroupLayout,
    g1_vt: wgpu::BindGroupLayout,
    g1_vv: wgpu::BindGroupLayout,
    g2_p: wgpu::BindGroupLayout,
    g2_sp: wgpu::BindGroupLayout,
    g2_ps: wgpu::BindGroupLayout,
    g2_gp: wgpu::BindGroupLayout,
    g3_r: wgpu::BindGroupLayout,
}

struct SparsePipelines {
    clear: wgpu::ComputePipeline,
    reset_solid: wgpu::ComputePipeline,
    eval_solids: wgpu::ComputePipeline,
    p2g: wgpu::ComputePipeline,
    normalize: wgpu::ComputePipeline,
    build_rhs: wgpu::ComputePipeline,
    rbgs: wgpu::ComputePipeline,
    project: wgpu::ComputePipeline,
    extrapolate: wgpu::ComputePipeline,
    extrapolate_back: wgpu::ComputePipeline,
    g2p: wgpu::ComputePipeline,
    residual: wgpu::ComputePipeline,
}

struct SparseBindGroups {
    g0_p: wgpu::BindGroup,
    g0_ph: wgpu::BindGroup,
    g0_po: wgpu::BindGroup,
    g0_pon: wgpu::BindGroup,
    g0_pon_red: wgpu::BindGroup,
    g0_pon_black: wgpu::BindGroup,
    g1_vva: wgpu::BindGroup,
    g1_a: wgpu::BindGroup,
    g1_v: wgpu::BindGroup,
    g1_vt: wgpu::BindGroup,
    g1_vv: wgpu::BindGroup,
    g2_p: wgpu::BindGroup,
    g2_sp: wgpu::BindGroup,
    g2_ps: wgpu::BindGroup,
    g2_gp: wgpu::BindGroup,
    g3_r: wgpu::BindGroup,
}

/// GPU-resident sparse active-brick FLIP/APIC liquid solver.
pub struct SparseLiquidSolver {
    config: DomainConfig,
    resolution: [u32; 3],
    brick_dims: [u32; 3],
    domain_min: [f32; 3],
    domain_max: [f32; 3],
    dx: f32,
    inv_dx: f32,
    max_workgroups: u32,

    hash_table: wgpu::Buffer,
    hash_capacity: u32,
    brick_origins: wgpu::Buffer,
    brick_nbr: wgpu::Buffer,
    accum: wgpu::Buffer,
    vel: wgpu::Buffer,
    vel_prev: wgpu::Buffer,
    vel_tmp: wgpu::Buffer,
    solid: wgpu::Buffer,
    pressure: wgpu::Buffer,
    brick_capacity: u32,

    particles: wgpu::Buffer,
    particle_capacity: u32,
    resident_count: u32,

    collider_prims: wgpu::Buffer,
    collider_capacity: u32,
    solid_staging: Option<(wgpu::Buffer, u64)>,

    params_main: wgpu::Buffer,
    params_red: wgpu::Buffer,
    params_black: wgpu::Buffer,
    residual: wgpu::Buffer,

    layouts: SparseLayouts,
    pipelines: SparsePipelines,
    bind_groups: Option<SparseBindGroups>,

    active_brick_coords: Vec<[i32; 3]>,
    active_bricks: u32,

    parked: BTreeMap<[i32; 3], ParkedTile>,
    calm_frames: HashMap<[i32; 3], u32>,
    paged_out_events: u64,
    paged_in_events: u64,
    pressure_iters: u32,
    pressure_residual: f32,
}

impl SparseLiquidSolver {
    /// Allocates minimal placeholder GPU buffers, pipelines and an empty brick pool.
    pub fn new(ctx: &GpuContext, config: &DomainConfig) -> FluidResult<Self> {
        for (axis, &res) in config.resolution.iter().enumerate() {
            if res < 8 {
                return Err(FluidError::InvalidConfig(format!(
                    "sparse liquid solver: resolution[{axis}]={res} must be >= 8"
                )));
            }
        }
        let total_cells = u64::from(config.resolution[0])
            .checked_mul(u64::from(config.resolution[1]))
            .and_then(|v| v.checked_mul(u64::from(config.resolution[2])))
            .ok_or_else(|| {
                FluidError::InvalidConfig("sparse liquid solver: resolution overflows u64".into())
            })?;
        if total_cells == 0 {
            return Err(FluidError::InvalidConfig(
                "sparse liquid solver: empty resolution".into(),
            ));
        }
        let mut domain_min = [0.0f32; 3];
        let mut domain_max = [0.0f32; 3];
        for axis in 0..3 {
            let lo = config.domain_min[axis];
            let hi = config.domain_max[axis];
            if !lo.is_finite() || !hi.is_finite() || hi - lo <= 1e-4 {
                return Err(FluidError::InvalidConfig(format!(
                    "sparse liquid solver: invalid domain bounds on axis {axis}"
                )));
            }
            domain_min[axis] = lo;
            domain_max[axis] = hi;
        }
        let dx = config.voxel_size();
        if !dx.is_finite() || dx <= 0.0 {
            return Err(FluidError::InvalidConfig(format!(
                "sparse liquid solver: voxel size {dx} must be finite and positive"
            )));
        }
        config.liquid.sparse.validate()?;
        let resolution = config.resolution;
        let brick_dims = config.brick_dims();
        for (axis, &n) in brick_dims.iter().enumerate() {
            if n == 0 {
                return Err(FluidError::InvalidConfig(format!(
                    "sparse liquid solver: zero bricks on axis {axis}"
                )));
            }
        }
        let limits = ctx.device.limits();
        let max_workgroups = limits.max_compute_workgroups_per_dimension.max(1);

        let device = &ctx.device;
        let layouts = SparseLayouts {
            g0_p: make_layout(device, "sparse g0_p", &[(0, BindKind::Uniform)]),
            g0_ph: make_layout(
                device,
                "sparse g0_ph",
                &[(0, BindKind::Uniform), (1, BindKind::StorageRead)],
            ),
            g0_po: make_layout(
                device,
                "sparse g0_po",
                &[(0, BindKind::Uniform), (2, BindKind::StorageRead)],
            ),
            g0_pon: make_layout(
                device,
                "sparse g0_pon",
                &[
                    (0, BindKind::Uniform),
                    (2, BindKind::StorageRead),
                    (3, BindKind::StorageRead),
                ],
            ),
            g1_vva: make_layout(
                device,
                "sparse g1_vva",
                &[
                    (0, BindKind::StorageRw),
                    (1, BindKind::StorageRw),
                    (3, BindKind::StorageRw),
                ],
            ),
            g1_a: make_layout(device, "sparse g1_a", &[(3, BindKind::StorageRw)]),
            g1_v: make_layout(device, "sparse g1_v", &[(0, BindKind::StorageRw)]),
            g1_vt: make_layout(
                device,
                "sparse g1_vt",
                &[(0, BindKind::StorageRw), (2, BindKind::StorageRw)],
            ),
            g1_vv: make_layout(
                device,
                "sparse g1_vv",
                &[(0, BindKind::StorageRw), (1, BindKind::StorageRw)],
            ),
            g2_p: make_layout(device, "sparse g2_p", &[(0, BindKind::StorageRw)]),
            g2_sp: make_layout(
                device,
                "sparse g2_sp",
                &[(1, BindKind::StorageRw), (3, BindKind::StorageRead)],
            ),
            g2_ps: make_layout(
                device,
                "sparse g2_ps",
                &[(0, BindKind::StorageRw), (1, BindKind::StorageRw)],
            ),
            g2_gp: make_layout(
                device,
                "sparse g2_gp",
                &[(1, BindKind::StorageRw), (2, BindKind::StorageRw)],
            ),
            g3_r: make_layout(device, "sparse g3_r", &[(0, BindKind::StorageRw)]),
        };

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ba-fluid sparse_liquid.wgsl"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!(
                "../../shaders/sparse_liquid.wgsl"
            ))),
        });

        let pipelines = SparsePipelines {
            clear: make_pipeline(
                device,
                &shader,
                "sparse_clear",
                &[
                    Some(&layouts.g0_p),
                    Some(&layouts.g1_vva),
                    Some(&layouts.g2_p),
                ],
            ),
            reset_solid: make_pipeline(
                device,
                &shader,
                "sparse_reset_solid",
                &[Some(&layouts.g0_po), None, Some(&layouts.g2_sp)],
            ),
            eval_solids: make_pipeline(
                device,
                &shader,
                "sparse_eval_solids",
                &[Some(&layouts.g0_po), None, Some(&layouts.g2_sp)],
            ),
            p2g: make_pipeline(
                device,
                &shader,
                "sparse_p2g",
                &[
                    Some(&layouts.g0_ph),
                    Some(&layouts.g1_a),
                    Some(&layouts.g2_gp),
                ],
            ),
            normalize: make_pipeline(
                device,
                &shader,
                "sparse_normalize_forces",
                &[
                    Some(&layouts.g0_pon),
                    Some(&layouts.g1_vva),
                    Some(&layouts.g2_ps),
                ],
            ),
            build_rhs: make_pipeline(
                device,
                &shader,
                "sparse_build_rhs",
                &[
                    Some(&layouts.g0_pon),
                    Some(&layouts.g1_v),
                    Some(&layouts.g2_p),
                ],
            ),
            rbgs: make_pipeline(
                device,
                &shader,
                "sparse_rbgs",
                &[Some(&layouts.g0_pon), None, Some(&layouts.g2_p)],
            ),
            project: make_pipeline(
                device,
                &shader,
                "sparse_project",
                &[
                    Some(&layouts.g0_pon),
                    Some(&layouts.g1_v),
                    Some(&layouts.g2_ps),
                ],
            ),
            extrapolate: make_pipeline(
                device,
                &shader,
                "sparse_extrapolate",
                &[Some(&layouts.g0_pon), Some(&layouts.g1_vt)],
            ),
            extrapolate_back: make_pipeline(
                device,
                &shader,
                "sparse_extrapolate_back",
                &[Some(&layouts.g0_pon), Some(&layouts.g1_vt)],
            ),
            g2p: make_pipeline(
                device,
                &shader,
                "sparse_g2p",
                &[
                    Some(&layouts.g0_ph),
                    Some(&layouts.g1_vv),
                    Some(&layouts.g2_gp),
                ],
            ),
            residual: make_pipeline(
                device,
                &shader,
                "sparse_residual",
                &[
                    Some(&layouts.g0_pon),
                    None,
                    Some(&layouts.g2_p),
                    Some(&layouts.g3_r),
                ],
            ),
        };

        let hash_capacity = INITIAL_HASH_CAPACITY;
        let brick_capacity = INITIAL_BRICK_CAPACITY;
        let particle_capacity = 1;
        let collider_capacity = 1;
        let hash_table = make_storage(device, "sparse hash_table", u64::from(hash_capacity) * 16);
        let brick_origins = make_storage(device, "sparse brick_origins", 16);
        let brick_nbr = make_storage(device, "sparse brick_nbr", 32);
        let accum = make_storage(
            device,
            "sparse accum",
            u64::from(brick_capacity) * CELLS_PER_BRICK as u64 * 8 * 4,
        );
        let vel = make_storage(
            device,
            "sparse vel",
            u64::from(brick_capacity) * CELLS_PER_BRICK as u64 * 16,
        );
        let vel_prev = make_storage(
            device,
            "sparse vel_prev",
            u64::from(brick_capacity) * CELLS_PER_BRICK as u64 * 16,
        );
        let vel_tmp = make_storage(
            device,
            "sparse vel_tmp",
            u64::from(brick_capacity) * CELLS_PER_BRICK as u64 * 16,
        );
        let solid = make_storage(
            device,
            "sparse solid",
            u64::from(brick_capacity) * CELLS_PER_BRICK as u64 * 16,
        );
        let pressure = make_storage(
            device,
            "sparse pressure",
            u64::from(brick_capacity) * CELLS_PER_BRICK as u64 * 16,
        );
        let particles = make_storage(
            device,
            "sparse particles",
            u64::from(particle_capacity) * 80,
        );
        let collider_prims = make_storage(
            device,
            "sparse collider_prims",
            u64::from(collider_capacity) * 128,
        );
        let params_main = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sparse params_main"),
            size: std::mem::size_of::<SparseParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params_red = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sparse params_red"),
            size: std::mem::size_of::<SparseParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params_black = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sparse params_black"),
            size: std::mem::size_of::<SparseParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let residual = make_storage(device, "sparse residual", 16);

        let mut solver = Self {
            config: config.clone(),
            resolution,
            brick_dims,
            domain_min,
            domain_max,
            dx,
            inv_dx: 1.0 / dx,
            max_workgroups,
            hash_table,
            hash_capacity,
            brick_origins,
            brick_nbr,
            accum,
            vel,
            vel_prev,
            vel_tmp,
            solid,
            pressure,
            brick_capacity,
            particles,
            particle_capacity,
            resident_count: 0,
            collider_prims,
            collider_capacity,
            solid_staging: None,
            params_main,
            params_red,
            params_black,
            residual,
            layouts,
            pipelines,
            bind_groups: None,
            active_brick_coords: Vec::new(),
            active_bricks: 0,
            parked: BTreeMap::new(),
            calm_frames: HashMap::new(),
            paged_out_events: 0,
            paged_in_events: 0,
            pressure_iters: 0,
            pressure_residual: 0.0,
        };
        solver.rebuild_bind_groups(ctx);
        Ok(solver)
    }

    fn rebuild_bind_groups(&mut self, ctx: &GpuContext) {
        self.bind_groups = None;
        let device = &ctx.device;
        let l = &self.layouts;
        let bg = SparseBindGroups {
            g0_p: make_bind_group(device, "sparse bg g0_p", &l.g0_p, &[(0, &self.params_main)]),
            g0_ph: make_bind_group(
                device,
                "sparse bg g0_ph",
                &l.g0_ph,
                &[(0, &self.params_main), (1, &self.hash_table)],
            ),
            g0_po: make_bind_group(
                device,
                "sparse bg g0_po",
                &l.g0_po,
                &[(0, &self.params_main), (2, &self.brick_origins)],
            ),
            g0_pon: make_bind_group(
                device,
                "sparse bg g0_pon",
                &l.g0_pon,
                &[
                    (0, &self.params_main),
                    (2, &self.brick_origins),
                    (3, &self.brick_nbr),
                ],
            ),
            g0_pon_red: make_bind_group(
                device,
                "sparse bg g0_pon_red",
                &l.g0_pon,
                &[
                    (0, &self.params_red),
                    (2, &self.brick_origins),
                    (3, &self.brick_nbr),
                ],
            ),
            g0_pon_black: make_bind_group(
                device,
                "sparse bg g0_pon_black",
                &l.g0_pon,
                &[
                    (0, &self.params_black),
                    (2, &self.brick_origins),
                    (3, &self.brick_nbr),
                ],
            ),
            g1_vva: make_bind_group(
                device,
                "sparse bg g1_vva",
                &l.g1_vva,
                &[(0, &self.vel), (1, &self.vel_prev), (3, &self.accum)],
            ),
            g1_a: make_bind_group(device, "sparse bg g1_a", &l.g1_a, &[(3, &self.accum)]),
            g1_v: make_bind_group(device, "sparse bg g1_v", &l.g1_v, &[(0, &self.vel)]),
            g1_vt: make_bind_group(
                device,
                "sparse bg g1_vt",
                &l.g1_vt,
                &[(0, &self.vel), (2, &self.vel_tmp)],
            ),
            g1_vv: make_bind_group(
                device,
                "sparse bg g1_vv",
                &l.g1_vv,
                &[(0, &self.vel), (1, &self.vel_prev)],
            ),
            g2_p: make_bind_group(device, "sparse bg g2_p", &l.g2_p, &[(0, &self.pressure)]),
            g2_sp: make_bind_group(
                device,
                "sparse bg g2_sp",
                &l.g2_sp,
                &[(1, &self.solid), (3, &self.collider_prims)],
            ),
            g2_ps: make_bind_group(
                device,
                "sparse bg g2_ps",
                &l.g2_ps,
                &[(0, &self.pressure), (1, &self.solid)],
            ),
            g2_gp: make_bind_group(
                device,
                "sparse bg g2_gp",
                &l.g2_gp,
                &[(1, &self.solid), (2, &self.particles)],
            ),
            g3_r: make_bind_group(device, "sparse bg g3_r", &l.g3_r, &[(0, &self.residual)]),
        };
        self.bind_groups = Some(bg);
    }

    fn check_buffer_size(&self, ctx: &GpuContext, size: u64, what: &str) -> FluidResult<()> {
        let limits = ctx.device.limits();
        let limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if size > limit {
            return Err(FluidError::MemoryBudgetExceeded {
                requested_bytes: size,
                budget_bytes: limit,
                context: format!("sparse liquid {what} buffer exceeds device limit"),
            });
        }
        Ok(())
    }

    fn ensure_brick_capacity(&mut self, ctx: &GpuContext, needed: usize) -> FluidResult<()> {
        let needed_u32 = u32::try_from(needed.max(1)).map_err(|_| FluidError::BufferOverflow {
            kind: "sparse brick pool",
            needed: needed as u64,
            capacity: u64::from(self.brick_capacity),
        })?;
        if needed_u32 <= self.brick_capacity {
            return Ok(());
        }
        let mut new_cap = self.brick_capacity.max(1);
        while new_cap < needed_u32 {
            new_cap = new_cap
                .checked_mul(2)
                .ok_or_else(|| FluidError::BufferOverflow {
                    kind: "sparse brick pool",
                    needed: u64::from(needed_u32),
                    capacity: u64::from(self.brick_capacity),
                })?;
        }
        self.resize_brick_pool(ctx, new_cap)
    }

    fn resize_brick_pool(&mut self, ctx: &GpuContext, new_cap: u32) -> FluidResult<()> {
        let new_cap = new_cap.max(1);
        if new_cap == self.brick_capacity {
            return Ok(());
        }
        let cells = u64::from(new_cap) * u64::from(CELLS_PER_BRICK);
        let sizes = [
            ("brick_origins", u64::from(new_cap) * 16),
            ("brick_nbr", u64::from(new_cap) * 32),
            ("accum", cells * 32),
            ("vel", cells * 16),
            ("vel_prev", cells * 16),
            ("vel_tmp", cells * 16),
            ("solid", cells * 16),
            ("pressure", cells * 16),
        ];
        for (what, size) in sizes {
            self.check_buffer_size(ctx, size, what)?;
        }
        let device = &ctx.device;
        self.bind_groups = None;
        self.brick_origins.destroy();
        self.brick_nbr.destroy();
        self.accum.destroy();
        self.vel.destroy();
        self.vel_prev.destroy();
        self.vel_tmp.destroy();
        self.solid.destroy();
        self.pressure.destroy();
        self.brick_origins = make_storage(device, "sparse brick_origins", u64::from(new_cap) * 16);
        self.brick_nbr = make_storage(device, "sparse brick_nbr", u64::from(new_cap) * 32);
        self.accum = make_storage(device, "sparse accum", cells * 32);
        self.vel = make_storage(device, "sparse vel", cells * 16);
        self.vel_prev = make_storage(device, "sparse vel_prev", cells * 16);
        self.vel_tmp = make_storage(device, "sparse vel_tmp", cells * 16);
        self.solid = make_storage(device, "sparse solid", cells * 16);
        self.pressure = make_storage(device, "sparse pressure", cells * 16);
        self.brick_capacity = new_cap;
        self.rebuild_bind_groups(ctx);
        Ok(())
    }

    fn ensure_hash_capacity(&mut self, ctx: &GpuContext, needed: u32) -> FluidResult<()> {
        if needed <= self.hash_capacity {
            return Ok(());
        }
        let mut new_cap = self.hash_capacity.max(INITIAL_HASH_CAPACITY);
        while new_cap < needed {
            new_cap = new_cap
                .checked_mul(2)
                .ok_or_else(|| FluidError::BufferOverflow {
                    kind: "sparse hash table",
                    needed: u64::from(needed),
                    capacity: u64::from(self.hash_capacity),
                })?;
        }
        self.resize_hash_table(ctx, new_cap)
    }

    fn resize_hash_table(&mut self, ctx: &GpuContext, new_cap: u32) -> FluidResult<()> {
        let new_cap = new_cap.max(INITIAL_HASH_CAPACITY);
        if new_cap == self.hash_capacity {
            return Ok(());
        }
        let size = u64::from(new_cap) * 16;
        self.check_buffer_size(ctx, size, "hash table")?;
        self.bind_groups = None;
        self.hash_table.destroy();
        self.hash_table = make_storage(&ctx.device, "sparse hash_table", size);
        self.hash_capacity = new_cap;
        self.rebuild_bind_groups(ctx);
        Ok(())
    }

    fn ensure_particle_capacity(&mut self, ctx: &GpuContext, needed: usize) -> FluidResult<()> {
        let needed_u32 = u32::try_from(needed.max(1)).map_err(|_| FluidError::BufferOverflow {
            kind: "sparse particles",
            needed: needed as u64,
            capacity: u64::from(self.particle_capacity),
        })?;
        if needed_u32 <= self.particle_capacity {
            return Ok(());
        }
        let mut new_cap = self.particle_capacity.max(1);
        while new_cap < needed_u32 {
            new_cap = new_cap
                .checked_mul(2)
                .ok_or_else(|| FluidError::BufferOverflow {
                    kind: "sparse particles",
                    needed: u64::from(needed_u32),
                    capacity: u64::from(self.particle_capacity),
                })?;
        }
        self.resize_particle_buffer(ctx, new_cap)
    }

    fn resize_particle_buffer(&mut self, ctx: &GpuContext, new_cap: u32) -> FluidResult<()> {
        let new_cap = new_cap.max(1);
        if new_cap == self.particle_capacity {
            return Ok(());
        }
        let size = u64::from(new_cap) * 80;
        self.check_buffer_size(ctx, size, "particle")?;
        self.bind_groups = None;
        self.particles.destroy();
        self.particles = make_storage(&ctx.device, "sparse particles", size);
        self.particle_capacity = new_cap;
        self.rebuild_bind_groups(ctx);
        Ok(())
    }

    fn ensure_collider_capacity(&mut self, ctx: &GpuContext, needed: usize) -> FluidResult<()> {
        let needed_u32 = u32::try_from(needed.max(1)).map_err(|_| FluidError::BufferOverflow {
            kind: "sparse collider primitives",
            needed: needed as u64,
            capacity: u64::from(self.collider_capacity),
        })?;
        if needed_u32 <= self.collider_capacity {
            return Ok(());
        }
        let mut new_cap = self.collider_capacity.max(1);
        while new_cap < needed_u32 {
            new_cap = new_cap
                .checked_mul(2)
                .ok_or_else(|| FluidError::BufferOverflow {
                    kind: "sparse collider primitives",
                    needed: u64::from(needed_u32),
                    capacity: u64::from(self.collider_capacity),
                })?;
        }
        let size = u64::from(new_cap) * 128;
        self.check_buffer_size(ctx, size, "collider primitives")?;
        self.bind_groups = None;
        self.collider_prims.destroy();
        self.collider_prims = make_storage(&ctx.device, "sparse collider_prims", size);
        self.collider_capacity = new_cap;
        self.rebuild_bind_groups(ctx);
        Ok(())
    }

    /// Updates the world-space domain bounds and derived voxel size.
    pub fn set_domain_bounds(&mut self, domain_min: [f32; 3], domain_max: [f32; 3]) {
        for axis in 0..3 {
            if domain_min[axis].is_finite()
                && domain_max[axis].is_finite()
                && domain_max[axis] > domain_min[axis]
            {
                self.domain_min[axis] = domain_min[axis];
                self.domain_max[axis] = domain_max[axis];
            }
        }
        let mut dx = 0.0f32;
        for axis in 0..3 {
            let step = (self.domain_max[axis] - self.domain_min[axis])
                / (self.resolution[axis].max(1) as f32);
            if step.is_finite() && step > dx {
                dx = step;
            }
        }
        if dx.is_finite() && dx > 0.0 {
            self.dx = dx;
            self.inv_dx = 1.0 / dx;
        }
        self.calm_frames.clear();
    }

    /// Current world-space domain AABB.
    #[must_use]
    pub fn domain_bounds(&self) -> ([f32; 3], [f32; 3]) {
        (self.domain_min, self.domain_max)
    }

    /// Replaces the whole particle population (clears parked host-RAM tiles).
    pub fn upload_particles(
        &mut self,
        ctx: &GpuContext,
        particles: &[GpuParticle],
    ) -> FluidResult<()> {
        self.parked.clear();
        self.calm_frames.clear();
        let count = u32::try_from(particles.len()).map_err(|_| FluidError::BufferOverflow {
            kind: "sparse particles",
            needed: particles.len() as u64,
            capacity: u64::from(u32::MAX),
        })?;
        self.ensure_particle_capacity(ctx, particles.len().max(1))?;
        if !particles.is_empty() {
            ctx.queue
                .write_buffer(&self.particles, 0, cast_slice(particles));
        }
        self.resident_count = count;
        Ok(())
    }

    /// Appends particles to the resident GPU particle buffer.
    pub fn append_particles(
        &mut self,
        ctx: &GpuContext,
        particles: &[GpuParticle],
    ) -> FluidResult<()> {
        if particles.is_empty() {
            return Ok(());
        }
        let old = self.resident_count as usize;
        let new_len = old
            .checked_add(particles.len())
            .ok_or(FluidError::BufferOverflow {
                kind: "sparse particles",
                needed: u64::MAX,
                capacity: u64::from(self.particle_capacity),
            })?;
        let new_count = u32::try_from(new_len).map_err(|_| FluidError::BufferOverflow {
            kind: "sparse particles",
            needed: new_len as u64,
            capacity: u64::from(u32::MAX),
        })?;
        if new_len > self.particle_capacity as usize {
            let mut all = self.read_resident_particles(ctx)?;
            all.extend_from_slice(particles);
            self.ensure_particle_capacity(ctx, new_len)?;
            ctx.queue.write_buffer(&self.particles, 0, cast_slice(&all));
        } else {
            let offset = (old as u64) * 80;
            ctx.queue
                .write_buffer(&self.particles, offset, cast_slice(particles));
        }
        self.resident_count = new_count;
        if !self.parked.is_empty() {
            let positions: Vec<[f32; 3]> = particles
                .iter()
                .map(|p| [p.pos_mass[0], p.pos_mass[1], p.pos_mass[2]])
                .collect();
            self.wake_parked_for_positions(ctx, &positions)?;
        }
        Ok(())
    }

    /// Reads resident GPU particles plus all parked host-RAM particles losslessly.
    pub fn read_particles(&self, ctx: &GpuContext) -> FluidResult<Vec<GpuParticle>> {
        let mut out = self.read_resident_particles(ctx)?;
        for tile in self.parked.values() {
            out.extend_from_slice(&tile.particles);
        }
        Ok(out)
    }

    /// Reads only the resident GPU particle prefix.
    pub fn read_resident_particles(&self, ctx: &GpuContext) -> FluidResult<Vec<GpuParticle>> {
        if self.resident_count == 0 {
            return Ok(Vec::new());
        }
        ctx.read_buffer_typed::<GpuParticle>(&self.particles, self.resident_count as usize)
    }

    /// Restores every parked host-RAM tile to the GPU; returns the tile count.
    pub fn page_in_all(&mut self, ctx: &GpuContext) -> FluidResult<usize> {
        if self.parked.is_empty() {
            return Ok(0);
        }
        let keys: Vec<[i32; 3]> = self.parked.keys().copied().collect();
        let mut restored = Vec::new();
        for key in &keys {
            if let Some(tile) = self.parked.remove(key) {
                restored.extend(tile.particles);
                self.calm_frames.remove(key);
                self.paged_in_events += 1;
            }
        }
        if !restored.is_empty() {
            let mut all = self.read_resident_particles(ctx)?;
            all.extend(restored);
            self.write_resident_all(ctx, &all)?;
        }
        Ok(keys.len())
    }

    /// Removes inactive resident particles (flag bit 0 clear) from the GPU buffer.
    pub fn compact_dead_particles(&mut self, ctx: &GpuContext) -> FluidResult<usize> {
        let resident = self.read_resident_particles(ctx)?;
        let kept: Vec<GpuParticle> = resident.into_iter().filter(|p| is_live(*p)).collect();
        let removed = self.resident_count as usize - kept.len();
        if removed > 0 {
            self.write_resident_all(ctx, &kept)?;
        }
        Ok(removed)
    }

    /// The GPU particle buffer (array of GpuParticle, 80 bytes per slot).
    #[must_use]
    pub fn particle_buffer(&self) -> &wgpu::Buffer {
        &self.particles
    }

    /// Number of resident GPU particle slots.
    #[must_use]
    pub fn resident_particle_count(&self) -> u32 {
        self.resident_count
    }

    /// Total particle count across resident GPU slots and parked host-RAM tiles.
    #[must_use]
    pub fn total_particle_count(&self) -> usize {
        self.resident_count as usize
            + self
                .parked
                .values()
                .map(|tile| tile.particles.len())
                .sum::<usize>()
    }

    /// Current occupancy and paging statistics.
    #[must_use]
    pub fn stats(&self) -> SparseStats {
        let total_domain_bricks = u64::from(self.brick_dims[0])
            .saturating_mul(u64::from(self.brick_dims[1]))
            .saturating_mul(u64::from(self.brick_dims[2]));
        let dense_equivalent_bytes =
            self.resolution[0] as u64 * self.resolution[1] as u64 * self.resolution[2] as u64 * 116;
        let gpu_grid_bytes = [
            &self.hash_table,
            &self.brick_origins,
            &self.brick_nbr,
            &self.accum,
            &self.vel,
            &self.vel_prev,
            &self.vel_tmp,
            &self.solid,
            &self.pressure,
        ]
        .into_iter()
        .fold(0u64, |acc, buf| acc.saturating_add(buf.size()));
        SparseStats {
            active_bricks: self.active_bricks,
            total_domain_bricks,
            allocated_brick_capacity: self.brick_capacity,
            gpu_grid_bytes,
            dense_equivalent_bytes,
            resident_particles: self.resident_count,
            sleeping_tiles: self.parked.len(),
            sleeping_particles: self.parked.values().map(|t| t.particles.len()).sum(),
            paged_out_events: self.paged_out_events,
            paged_in_events: self.paged_in_events,
            pressure_iters: self.pressure_iters,
            pressure_residual: self.pressure_residual,
        }
    }

    /// World-space AABB of live particles (resident and parked), or None.
    pub fn active_particle_aabb(
        &self,
        ctx: &GpuContext,
    ) -> FluidResult<Option<([f32; 3], [f32; 3])>> {
        let particles = self.read_particles(ctx)?;
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        let mut any = false;
        for p in particles {
            if !is_live(p) {
                continue;
            }
            any = true;
            for axis in 0..3 {
                let c = p.pos_mass[axis];
                if c < lo[axis] {
                    lo[axis] = c;
                }
                if c > hi[axis] {
                    hi[axis] = c;
                }
            }
        }
        Ok(any.then_some((lo, hi)))
    }

    fn write_resident_all(
        &mut self,
        ctx: &GpuContext,
        particles: &[GpuParticle],
    ) -> FluidResult<()> {
        let count = u32::try_from(particles.len()).map_err(|_| FluidError::BufferOverflow {
            kind: "sparse particles",
            needed: particles.len() as u64,
            capacity: u64::from(u32::MAX),
        })?;
        self.ensure_particle_capacity(ctx, particles.len().max(1))?;
        let desired = (particles.len().max(1) as u32)
            .checked_next_power_of_two()
            .unwrap_or(u32::MAX);
        if desired < self.particle_capacity && desired.saturating_mul(2) <= self.particle_capacity {
            self.resize_particle_buffer(ctx, desired)?;
        }
        if !particles.is_empty() {
            ctx.queue
                .write_buffer(&self.particles, 0, cast_slice(particles));
        }
        self.resident_count = count;
        Ok(())
    }

    fn tile_size(&self) -> f32 {
        MACRO_TILE_CELLS * self.dx
    }

    fn tile_key(&self, pos: [f32; 3]) -> [i32; 3] {
        let size = self.tile_size().max(1e-12);
        let mut key = [0i32; 3];
        for axis in 0..3 {
            let v = (pos[axis] - self.domain_min[axis]) / size;
            if v.is_finite() {
                key[axis] = v.floor().clamp(-1.0e9, 1.0e9) as i32;
            }
        }
        key
    }

    fn tile_bounds(&self, key: [i32; 3]) -> Aabb {
        let size = self.tile_size();
        let mut lo = [0.0f32; 3];
        let mut hi = [0.0f32; 3];
        for axis in 0..3 {
            let base = self.domain_min[axis] + key[axis] as f32 * size;
            lo[axis] = base;
            hi[axis] = base + size;
        }
        (lo, hi)
    }

    fn wake_parked_for_positions(
        &mut self,
        ctx: &GpuContext,
        positions: &[[f32; 3]],
    ) -> FluidResult<()> {
        if self.parked.is_empty() || positions.is_empty() {
            return Ok(());
        }
        let mut keys = HashSet::new();
        for &pos in positions {
            keys.insert(self.tile_key(pos));
        }
        let mut wake = Vec::new();
        for &parked_key in self.parked.keys() {
            let mut hit = false;
            'search: for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if keys.contains(&[
                            parked_key[0] + dx,
                            parked_key[1] + dy,
                            parked_key[2] + dz,
                        ]) {
                            hit = true;
                            break 'search;
                        }
                    }
                }
            }
            if hit {
                wake.push(parked_key);
            }
        }
        if wake.is_empty() {
            return Ok(());
        }
        let mut restored = Vec::new();
        for key in wake {
            if let Some(tile) = self.parked.remove(&key) {
                restored.extend(tile.particles);
                self.calm_frames.remove(&key);
                self.paged_in_events += 1;
            }
        }
        if !restored.is_empty() {
            let mut all = self.read_resident_particles(ctx)?;
            all.extend(restored);
            self.write_resident_all(ctx, &all)?;
        }
        Ok(())
    }

    fn build_active_bricks(
        &mut self,
        ctx: &GpuContext,
        particles: &[GpuParticle],
        frame_dt: f32,
    ) -> FluidResult<()> {
        let max_brick_axis = self.brick_dims.into_iter().max().unwrap_or(1);
        let ghost = self.config.liquid.sparse.ghost_bricks.max(1) as i64;
        let mut max_speed = 0.0f32;
        for p in particles {
            if !is_live(*p) {
                continue;
            }
            let sp = particle_speed(*p);
            if sp.is_finite() && sp > max_speed {
                max_speed = sp;
            }
        }
        let extra = if self.dx > 0.0 && frame_dt.is_finite() {
            ((max_speed * frame_dt) / (8.0 * self.dx)).ceil()
        } else {
            0.0
        };
        let extra_i = if extra.is_finite() {
            extra.clamp(0.0, max_brick_axis as f32) as i64
        } else {
            0
        };
        let ring = (ghost + extra_i).clamp(0, max_brick_axis as i64) as i32;

        let mut set: BTreeSet<[i32; 3]> = BTreeSet::new();
        for p in particles {
            if !is_live(*p) {
                continue;
            }
            let mut cell = [0i32; 3];
            for axis in 0..3 {
                let q = (p.pos_mass[axis] - self.domain_min[axis]) * self.inv_dx;
                let c = if q.is_finite() { q.floor() } else { 0.0 };
                let max_cell = self.resolution[axis] as f32 - 1.0;
                cell[axis] = c.clamp(0.0, max_cell.max(0.0)) as i32;
            }
            let bx = cell[0].div_euclid(8);
            let by = cell[1].div_euclid(8);
            let bz = cell[2].div_euclid(8);
            for dx in -ring..=ring {
                let xx = bx + dx;
                if xx < 0 || xx >= self.brick_dims[0] as i32 {
                    continue;
                }
                for dy in -ring..=ring {
                    let yy = by + dy;
                    if yy < 0 || yy >= self.brick_dims[1] as i32 {
                        continue;
                    }
                    for dz in -ring..=ring {
                        let zz = bz + dz;
                        if zz < 0 || zz >= self.brick_dims[2] as i32 {
                            continue;
                        }
                        set.insert([xx, yy, zz]);
                    }
                }
            }
        }
        self.active_brick_coords = set.into_iter().collect();
        let count = self.active_brick_coords.len();
        if count > (u32::MAX / CELLS_PER_BRICK) as usize || count > i32::MAX as usize {
            return Err(FluidError::BufferOverflow {
                kind: "sparse active bricks",
                needed: count as u64,
                capacity: u64::from(u32::MAX / CELLS_PER_BRICK),
            });
        }
        self.active_bricks = count as u32;
        self.ensure_brick_capacity(ctx, count.max(1))?;
        let desired_bricks = (count.max(1) as u32)
            .checked_next_power_of_two()
            .unwrap_or(u32::MAX)
            .max(1);
        if desired_bricks < self.brick_capacity
            && desired_bricks.saturating_mul(2) <= self.brick_capacity
        {
            self.resize_brick_pool(ctx, desired_bricks)?;
        }

        let needed_hash = ((count.max(1) as u64) * 2)
            .next_power_of_two()
            .max(INITIAL_HASH_CAPACITY as u64);
        let needed_hash = u32::try_from(needed_hash).map_err(|_| FluidError::BufferOverflow {
            kind: "sparse hash table",
            needed: needed_hash,
            capacity: u64::from(self.hash_capacity),
        })?;
        if needed_hash < self.hash_capacity && needed_hash.saturating_mul(2) <= self.hash_capacity {
            self.resize_hash_table(ctx, needed_hash)?;
        } else {
            self.ensure_hash_capacity(ctx, needed_hash)?;
        }
        let capacity = self.hash_capacity;
        let mask = capacity - 1;
        let mut table = vec![[0i32, 0, 0, -1]; capacity as usize];
        for (slot, coord) in self.active_brick_coords.iter().enumerate() {
            let mut idx = hash_brick(coord[0], coord[1], coord[2]) & mask;
            loop {
                if table[idx as usize][3] < 0 {
                    table[idx as usize] = [coord[0], coord[1], coord[2], slot as i32];
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
        ctx.queue
            .write_buffer(&self.hash_table, 0, cast_slice(&table));

        if !self.active_brick_coords.is_empty() {
            let origins: Vec<[i32; 4]> = self
                .active_brick_coords
                .iter()
                .map(|c| [c[0], c[1], c[2], 1])
                .collect();
            ctx.queue
                .write_buffer(&self.brick_origins, 0, cast_slice(&origins));
            let mut nbrs: Vec<[u32; 4]> = Vec::with_capacity(self.active_brick_coords.len() * 2);
            let offsets: [[i32; 3]; 6] = [
                [-1, 0, 0],
                [1, 0, 0],
                [0, -1, 0],
                [0, 1, 0],
                [0, 0, -1],
                [0, 0, 1],
            ];
            for coord in &self.active_brick_coords {
                let mut slots = [u32::MAX; 6];
                for (d, off) in offsets.iter().enumerate() {
                    let target = [coord[0] + off[0], coord[1] + off[1], coord[2] + off[2]];
                    slots[d] = lookup_table(&table, capacity, target).unwrap_or(u32::MAX);
                }
                nbrs.push([slots[0], slots[1], slots[2], slots[3]]);
                nbrs.push([slots[4], slots[5], u32::MAX, u32::MAX]);
            }
            ctx.queue
                .write_buffer(&self.brick_nbr, 0, cast_slice(&nbrs));
        }
        Ok(())
    }

    fn make_params(
        &self,
        gravity_local: [f32; 3],
        dt_sub: f32,
        prim_count: u32,
        parity: u32,
    ) -> SparseParams {
        let liquid = &self.config.liquid;
        let sor_omega = if liquid.sor_omega.is_finite() {
            liquid.sor_omega.clamp(1.0, 1.95)
        } else {
            1.6
        };
        let max_speed = self.config.max_speed;
        let wall_friction = if liquid.adhesion.enabled { liquid.adhesion.wall_friction } else { 0.02 };
        SparseParams {
            grid_dims: [
                self.resolution[0],
                self.resolution[1],
                self.resolution[2],
                self.active_bricks,
            ],
            brick_dims: [
                self.brick_dims[0],
                self.brick_dims[1],
                self.brick_dims[2],
                self.hash_capacity,
            ],
            counts: [
                self.resident_count,
                prim_count,
                parity,
                self.config.boundaries.to_bitmask(),
            ],
            domain_min_dx: [
                self.domain_min[0],
                self.domain_min[1],
                self.domain_min[2],
                self.dx,
            ],
            domain_max_inv_dx: [
                self.domain_max[0],
                self.domain_max[1],
                self.domain_max[2],
                self.inv_dx,
            ],
            gravity_dt: [gravity_local[0], gravity_local[1], gravity_local[2], dt_sub],
            liquid: [liquid.rest_density, liquid.flip_ratio, max_speed, sor_omega],
            solver: [
                if wall_friction.is_finite() {
                    wall_friction.clamp(0.0, 1.0)
                } else {
                    0.0
                },
                0.0,
                0.0,
                0.0,
            ],
        }
    }

    fn prepare_mesh_solid_slabs(
        &mut self,
        ctx: &GpuContext,
        colliders: &[Collider],
        frame: f64,
        frame_dt: f32,
    ) -> FluidResult<Vec<(u32, u64)>> {
        let mut mesh_colliders: Vec<(&Collider, Aabb)> = Vec::new();
        for collider in colliders {
            if !collider.enabled {
                continue;
            }
            let is_mesh = matches!(
                &collider.shape,
                ColliderShape::TriangleMesh(_) | ColliderShape::DeformingMesh(_)
            );
            if is_mesh && let Some(bounds) = collider_aabb(collider, frame, frame_dt) {
                mesh_colliders.push((collider, bounds));
            }
        }
        if mesh_colliders.is_empty() || self.active_brick_coords.is_empty() {
            return Ok(Vec::new());
        }
        let pad = 2.0 * self.dx;
        let mut dirty_slots: Vec<u32> = Vec::new();
        for (slot, coord) in self.active_brick_coords.iter().enumerate() {
            let mut brick_lo = [0.0f32; 3];
            let mut brick_hi = [0.0f32; 3];
            for axis in 0..3 {
                brick_lo[axis] = self.domain_min[axis] + (coord[axis] * 8) as f32 * self.dx;
                brick_hi[axis] = brick_lo[axis] + 8.0 * self.dx;
            }
            let hit = mesh_colliders.iter().any(|(_, (lo, hi))| {
                let mut plo = *lo;
                let mut phi = *hi;
                for axis in 0..3 {
                    plo[axis] -= pad;
                    phi[axis] += pad;
                }
                aabb_overlap(plo, phi, brick_lo, brick_hi)
            });
            if hit {
                dirty_slots.push(slot as u32);
            }
        }
        if dirty_slots.is_empty() {
            return Ok(Vec::new());
        }
        let mut all_slabs: Vec<[f32; 4]> =
            vec![[SDF_FAR, 0.0, 0.0, 0.0]; dirty_slots.len() * CELLS_PER_BRICK as usize];
        for (dirty_index, &slot) in dirty_slots.iter().enumerate() {
            let coord = self.active_brick_coords[slot as usize];
            let base_cell = dirty_index * CELLS_PER_BRICK as usize;
            for local in 0..CELLS_PER_BRICK {
                let lx = local % 8;
                let ly = (local / 8) % 8;
                let lz = local / 64;
                let gx = coord[0] * 8 + lx as i32;
                let gy = coord[1] * 8 + ly as i32;
                let gz = coord[2] * 8 + lz as i32;
                let p = [
                    self.domain_min[0] + (gx as f32 + 0.5) * self.dx,
                    self.domain_min[1] + (gy as f32 + 0.5) * self.dx,
                    self.domain_min[2] + (gz as f32 + 0.5) * self.dx,
                ];
                let mut best = all_slabs[base_cell + local as usize];
                for (collider, (lo, hi)) in &mesh_colliders {
                    if p[0] < lo[0] - pad
                        || p[0] > hi[0] + pad
                        || p[1] < lo[1] - pad
                        || p[1] > hi[1] + pad
                        || p[2] < lo[2] - pad
                        || p[2] > hi[2] + pad
                    {
                        continue;
                    }
                    let (sd, vel) = mesh_sdf_and_velocity(collider, p, frame, frame_dt);
                    if sd < best[0] {
                        best = [sd, vel[0], vel[1], vel[2]];
                    }
                }
                all_slabs[base_cell + local as usize] = best;
            }
        }
        let bytes = (all_slabs.len() as u64) * SOLID_CELL_BYTES;
        self.ensure_solid_staging(ctx, bytes)?;
        let (staging, _) = self
            .solid_staging
            .as_ref()
            .ok_or_else(|| FluidError::InvalidState("sparse solid staging missing".into()))?;
        ctx.queue.write_buffer(staging, 0, cast_slice(&all_slabs));
        Ok(dirty_slots
            .into_iter()
            .enumerate()
            .map(|(i, slot)| (slot, i as u64 * SOLID_BRICK_BYTES))
            .collect())
    }

    fn ensure_solid_staging(&mut self, ctx: &GpuContext, bytes: u64) -> FluidResult<()> {
        if let Some((_, capacity)) = &self.solid_staging
            && *capacity >= bytes
        {
            return Ok(());
        }
        self.check_buffer_size(ctx, bytes, "solid staging")?;
        let capacity = bytes.checked_next_power_of_two().unwrap_or(bytes).max(16);
        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sparse solid staging"),
            size: capacity,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.solid_staging = Some((buffer, capacity));
        Ok(())
    }

    /// Advances the sparse liquid simulation by one frame.
    pub fn step_frame(
        &mut self,
        ctx: &GpuContext,
        dt: f32,
        time_s: f32,
        gravity_local: [f32; 3],
        substeps: u32,
        colliders: &[Collider],
    ) -> FluidResult<SparseStats> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(FluidError::InvalidConfig(format!(
                "sparse liquid step: dt={dt} must be finite and positive"
            )));
        }
        if !gravity_local.iter().all(|g| g.is_finite()) {
            return Err(FluidError::InvalidConfig(
                "sparse liquid step: gravity must be finite".into(),
            ));
        }
        let substeps = substeps.max(1);
        let frame_dt_collider = if self.config.fps.is_finite() && self.config.fps > 0.0 {
            1.0 / self.config.fps
        } else {
            dt
        };
        let base_frame = if time_s.is_finite() {
            time_s as f64 * self.config.fps as f64
        } else {
            0.0
        };
        let sleep_enabled =
            self.config.liquid.sparse.sleep_frames > 0 && self.config.liquid.sparse.host_paging;
        let sleep_speed = self.config.liquid.sparse.sleep_speed_mps;

        let mut resident = self.read_resident_particles(ctx)?;
        let mut resident_dirty = false;

        let collider_boxes = |frame: f64| -> Vec<Aabb> {
            let mut boxes = Vec::new();
            for collider in colliders {
                if collider.enabled
                    && collider.is_moving()
                    && let Some(bounds) = collider_aabb(collider, frame, frame_dt_collider)
                {
                    boxes.push(bounds);
                }
            }
            boxes
        };

        if !self.parked.is_empty() {
            let moving = collider_boxes(base_frame + 1.0);
            let mut triggers: HashSet<[i32; 3]> = HashSet::new();
            for p in &resident {
                if is_live(*p) && particle_speed(*p) >= sleep_speed {
                    triggers.insert(self.tile_key([p.pos_mass[0], p.pos_mass[1], p.pos_mass[2]]));
                }
            }
            let tile_size = self.tile_size();
            let mut wake = Vec::new();
            for &key in self.parked.keys() {
                let (lo, hi) = self.tile_bounds(key);
                let mut ring_lo = [0.0f32; 3];
                let mut ring_hi = [0.0f32; 3];
                for axis in 0..3 {
                    ring_lo[axis] = lo[axis] - tile_size;
                    ring_hi[axis] = hi[axis] + tile_size;
                }
                let mut hit = moving
                    .iter()
                    .any(|(blo, bhi)| aabb_overlap(*blo, *bhi, ring_lo, ring_hi));
                if !hit {
                    'trig: for dx in -1..=1 {
                        for dy in -1..=1 {
                            for dz in -1..=1 {
                                if triggers.contains(&[key[0] + dx, key[1] + dy, key[2] + dz]) {
                                    hit = true;
                                    break 'trig;
                                }
                            }
                        }
                    }
                }
                if hit {
                    wake.push(key);
                }
            }
            if !wake.is_empty() {
                let mut restored = Vec::new();
                for key in wake {
                    if let Some(tile) = self.parked.remove(&key) {
                        restored.extend(tile.particles);
                        self.calm_frames.remove(&key);
                        self.paged_in_events += 1;
                    }
                }
                if !restored.is_empty() {
                    resident.extend(restored);
                    resident_dirty = true;
                }
            }
        }

        if sleep_enabled {
            let moving = collider_boxes(base_frame + 1.0);
            let mut fast_tiles: HashSet<[i32; 3]> = HashSet::new();
            let mut tile_particles: HashMap<[i32; 3], Vec<usize>> = HashMap::new();
            for (i, p) in resident.iter().enumerate() {
                if !is_live(*p) {
                    continue;
                }
                let key = self.tile_key([p.pos_mass[0], p.pos_mass[1], p.pos_mass[2]]);
                if particle_speed(*p) >= sleep_speed {
                    fast_tiles.insert(key);
                }
                tile_particles.entry(key).or_default().push(i);
            }
            let mut to_park: Vec<[i32; 3]> = Vec::new();
            let sleep_frames = self.config.liquid.sparse.sleep_frames;
            for &key in tile_particles.keys() {
                let mut calm = !fast_tiles.contains(&key);
                if calm {
                    'neigh: for dx in -1..=1 {
                        for dy in -1..=1 {
                            for dz in -1..=1 {
                                if fast_tiles.contains(&[key[0] + dx, key[1] + dy, key[2] + dz]) {
                                    calm = false;
                                    break 'neigh;
                                }
                            }
                        }
                    }
                }
                if calm && !moving.is_empty() {
                    let (lo, hi) = self.tile_bounds(key);
                    let mut mut_lo = [0.0f32; 3];
                    let mut mut_hi = [0.0f32; 3];
                    let pad = 2.0 * self.dx;
                    for axis in 0..3 {
                        mut_lo[axis] = lo[axis] - pad;
                        mut_hi[axis] = hi[axis] + pad;
                    }
                    if moving
                        .iter()
                        .any(|(blo, bhi)| aabb_overlap(*blo, *bhi, mut_lo, mut_hi))
                    {
                        calm = false;
                    }
                }
                if calm {
                    let entry = self.calm_frames.entry(key).or_insert(0);
                    *entry = entry.saturating_add(1);
                    if *entry >= sleep_frames {
                        to_park.push(key);
                    }
                } else {
                    self.calm_frames.remove(&key);
                }
            }
            if !to_park.is_empty() {
                let mut remove = vec![false; resident.len()];
                for key in to_park {
                    let Some(indices) = tile_particles.get(&key) else {
                        continue;
                    };
                    let mut particles = Vec::with_capacity(indices.len());
                    let mut lo = [f32::INFINITY; 3];
                    let mut hi = [f32::NEG_INFINITY; 3];
                    for &i in indices {
                        let p = resident[i];
                        particles.push(p);
                        for axis in 0..3 {
                            let c = p.pos_mass[axis];
                            if c < lo[axis] {
                                lo[axis] = c;
                            }
                            if c > hi[axis] {
                                hi[axis] = c;
                            }
                        }
                        remove[i] = true;
                    }
                    if particles.is_empty() {
                        continue;
                    }
                    self.parked
                        .entry(key)
                        .and_modify(|tile| tile.particles.extend(particles.iter().copied()))
                        .or_insert(ParkedTile {
                            particles,
                            min: lo,
                            max: hi,
                        });
                    self.calm_frames.remove(&key);
                    self.paged_out_events += 1;
                }
                let mut kept = Vec::with_capacity(resident.len());
                for (i, p) in resident.iter().enumerate() {
                    if !remove[i] {
                        kept.push(*p);
                    }
                }
                resident = kept;
                resident_dirty = true;
            }
        }

        if resident_dirty {
            self.write_resident_all(ctx, &resident)?;
        }
        self.resident_count =
            u32::try_from(resident.len()).map_err(|_| FluidError::BufferOverflow {
                kind: "sparse particles",
                needed: resident.len() as u64,
                capacity: u64::from(u32::MAX),
            })?;

        self.build_active_bricks(ctx, &resident, dt)?;
        self.pressure_iters = 0;
        self.pressure_residual = 0.0;
        if self.active_bricks == 0 || resident.is_empty() {
            return Ok(self.stats());
        }
        let pressure_iters = self.config.liquid.pressure_iters.max(16);
        self.pressure_iters = pressure_iters;
        let max_wg = self.max_workgroups;
        let cell_total = u64::from(self.active_bricks) * u64::from(CELLS_PER_BRICK);
        let (cell_x, cell_y) = split_workgroups(cell_total, max_wg, WORKGROUP_SIZE);
        let particle_total = resident.len() as u64;
        let (part_x, part_y) = split_workgroups(particle_total, max_wg, WORKGROUP_SIZE);

        // Use actual live particle speed for CFL substepping (bounded by caller's requested count)
        // so slow/moderate flows don't waste 32 substeps against the 60 m/s safety ceiling.
        let mut actual_max_speed = 0.0f32;
        for p in &resident {
            if is_live(*p) {
                let sp = particle_speed(*p);
                if sp.is_finite() && sp > actual_max_speed {
                    actual_max_speed = sp;
                }
            }
        }
        let g_mag = (gravity_local[0] * gravity_local[0]
            + gravity_local[1] * gravity_local[1]
            + gravity_local[2] * gravity_local[2])
            .sqrt();
        let eff_speed = (actual_max_speed + g_mag * dt).max(1.0e-3);
        let cfl_sub = if self.dx > 0.0 && self.config.cfl > 0.0 {
            ((eff_speed * dt) / (self.config.cfl * self.dx)).ceil() as u32
        } else {
            substeps
        };
        let substeps = cfl_sub
            .max(self.config.min_substeps.max(1))
            .min(substeps.max(1));
        let dt_sub = dt / substeps as f32;

        let any_moving_mesh = colliders.iter().any(|c| {
            c.enabled
                && matches!(
                    &c.shape,
                    ColliderShape::TriangleMesh(_) | ColliderShape::DeformingMesh(_)
                )
                && c.is_moving()
        });
        let static_copies = if !any_moving_mesh {
            Some(self.prepare_mesh_solid_slabs(ctx, colliders, base_frame, frame_dt_collider)?)
        } else {
            None
        };

        let mut last_residual = 0.0f32;
        for substep in 0..substeps {
            let end_frame = base_frame + f64::from(substep + 1) / f64::from(substeps);
            let mut prims: Vec<GpuColliderPrim> = Vec::new();
            for collider in colliders {
                if !collider.enabled {
                    continue;
                }
                if let Some(prim) = collider.primitive_at(end_frame, frame_dt_collider)
                    && prim.kind_flags[0] <= 4
                {
                    prims.push(prim);
                }
            }
            self.ensure_collider_capacity(ctx, prims.len().max(1))?;
            if !prims.is_empty() {
                ctx.queue
                    .write_buffer(&self.collider_prims, 0, cast_slice(&prims));
            }
            let dynamic_copies;
            let copies: &[(u32, u64)] = if let Some(ref cached) = static_copies {
                cached.as_slice()
            } else {
                dynamic_copies =
                    self.prepare_mesh_solid_slabs(ctx, colliders, end_frame, frame_dt_collider)?;
                dynamic_copies.as_slice()
            };

            let params = self.make_params(gravity_local, dt_sub, prims.len() as u32, 0);
            let mut params_red = params;
            params_red.counts[2] = 0;
            let mut params_black = params;
            params_black.counts[2] = 1;
            ctx.queue
                .write_buffer(&self.params_main, 0, bytes_of(&params));
            ctx.queue
                .write_buffer(&self.params_red, 0, bytes_of(&params_red));
            ctx.queue
                .write_buffer(&self.params_black, 0, bytes_of(&params_black));

            let mut encoder = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("ba-fluid sparse liquid substep"),
                });
            encoder.clear_buffer(&self.residual, 0, None);
            let bg = self
                .bind_groups
                .as_ref()
                .ok_or_else(|| FluidError::InvalidState("sparse bind groups missing".into()))?;

            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("sparse reset solid"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipelines.reset_solid);
                pass.set_bind_group(0, &bg.g0_po, &[]);
                pass.set_bind_group(2, &bg.g2_sp, &[]);
                pass.dispatch_workgroups(cell_x, cell_y, 1);
            }
            if !copies.is_empty()
                && let Some((staging, _)) = self.solid_staging.as_ref()
            {
                for &(slot, staging_offset) in copies {
                    encoder.copy_buffer_to_buffer(
                        staging,
                        staging_offset,
                        &self.solid,
                        u64::from(slot) * SOLID_BRICK_BYTES,
                        SOLID_BRICK_BYTES,
                    );
                }
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("sparse liquid substep"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipelines.clear);
                pass.set_bind_group(0, &bg.g0_p, &[]);
                pass.set_bind_group(1, &bg.g1_vva, &[]);
                pass.set_bind_group(2, &bg.g2_p, &[]);
                pass.dispatch_workgroups(cell_x, cell_y, 1);

                pass.set_pipeline(&self.pipelines.eval_solids);
                pass.set_bind_group(0, &bg.g0_po, &[]);
                pass.set_bind_group(2, &bg.g2_sp, &[]);
                pass.dispatch_workgroups(cell_x, cell_y, 1);

                pass.set_pipeline(&self.pipelines.p2g);
                pass.set_bind_group(0, &bg.g0_ph, &[]);
                pass.set_bind_group(1, &bg.g1_a, &[]);
                pass.set_bind_group(2, &bg.g2_gp, &[]);
                pass.dispatch_workgroups(part_x, part_y, 1);

                pass.set_pipeline(&self.pipelines.normalize);
                pass.set_bind_group(0, &bg.g0_pon, &[]);
                pass.set_bind_group(1, &bg.g1_vva, &[]);
                pass.set_bind_group(2, &bg.g2_ps, &[]);
                pass.dispatch_workgroups(cell_x, cell_y, 1);

                pass.set_pipeline(&self.pipelines.build_rhs);
                pass.set_bind_group(0, &bg.g0_pon, &[]);
                pass.set_bind_group(1, &bg.g1_v, &[]);
                pass.set_bind_group(2, &bg.g2_p, &[]);
                pass.dispatch_workgroups(cell_x, cell_y, 1);

                pass.set_pipeline(&self.pipelines.rbgs);
                for iter in 0..pressure_iters {
                    let group = if iter % 2 == 0 {
                        &bg.g0_pon_red
                    } else {
                        &bg.g0_pon_black
                    };
                    pass.set_bind_group(0, group, &[]);
                    pass.set_bind_group(2, &bg.g2_p, &[]);
                    pass.dispatch_workgroups(cell_x, cell_y, 1);
                }

                pass.set_pipeline(&self.pipelines.residual);
                pass.set_bind_group(0, &bg.g0_pon, &[]);
                pass.set_bind_group(2, &bg.g2_p, &[]);
                pass.set_bind_group(3, &bg.g3_r, &[]);
                pass.dispatch_workgroups(cell_x, cell_y, 1);

                pass.set_pipeline(&self.pipelines.project);
                pass.set_bind_group(0, &bg.g0_pon, &[]);
                pass.set_bind_group(1, &bg.g1_v, &[]);
                pass.set_bind_group(2, &bg.g2_ps, &[]);
                pass.dispatch_workgroups(cell_x, cell_y, 1);

                pass.set_pipeline(&self.pipelines.extrapolate);
                pass.set_bind_group(0, &bg.g0_pon, &[]);
                pass.set_bind_group(1, &bg.g1_vt, &[]);
                pass.dispatch_workgroups(cell_x, cell_y, 1);
                pass.set_pipeline(&self.pipelines.extrapolate_back);
                pass.dispatch_workgroups(cell_x, cell_y, 1);

                pass.set_pipeline(&self.pipelines.g2p);
                pass.set_bind_group(0, &bg.g0_ph, &[]);
                pass.set_bind_group(1, &bg.g1_vv, &[]);
                pass.set_bind_group(2, &bg.g2_gp, &[]);
                pass.dispatch_workgroups(part_x, part_y, 1);
            }
            ctx.queue.submit(Some(encoder.finish()));
        }
        let words = ctx.read_buffer_typed::<u32>(&self.residual, 1)?;
        if let Some(&word) = words.first() {
            last_residual = f32::from_bits(word);
        }
        self.pressure_residual = if last_residual.is_finite() {
            last_residual
        } else {
            0.0
        };
        Ok(self.stats())
    }
}

fn is_live(particle: GpuParticle) -> bool {
    (particle.c2_flags[3].to_bits() & 1) != 0
}

fn particle_speed(particle: GpuParticle) -> f32 {
    let vx = particle.vel_vol[0];
    let vy = particle.vel_vol[1];
    let vz = particle.vel_vol[2];
    (vx * vx + vy * vy + vz * vz).sqrt()
}

fn hash_brick(bx: i32, by: i32, bz: i32) -> u32 {
    (bx as u32).wrapping_mul(73_856_093)
        ^ (by as u32).wrapping_mul(19_349_663)
        ^ (bz as u32).wrapping_mul(83_492_791)
}

fn lookup_table(table: &[[i32; 4]], capacity: u32, coord: [i32; 3]) -> Option<u32> {
    if capacity == 0 {
        return None;
    }
    let mask = capacity - 1;
    let mut idx = hash_brick(coord[0], coord[1], coord[2]) & mask;
    for _ in 0..capacity {
        let e = table[idx as usize];
        if e[3] < 0 {
            return None;
        }
        if e[0] == coord[0] && e[1] == coord[1] && e[2] == coord[2] {
            return Some(e[3] as u32);
        }
        idx = (idx + 1) & mask;
    }
    None
}

fn split_workgroups(elements: u64, max_workgroups: u32, workgroup_size: u32) -> (u32, u32) {
    let limit = max_workgroups.max(1);
    let groups = u32::try_from(elements.div_ceil(u64::from(workgroup_size.max(1))).max(1))
        .unwrap_or(u32::MAX);
    if groups <= limit {
        return (groups, 1);
    }
    let y = groups.div_ceil(limit).clamp(1, limit);
    let x = groups.div_ceil(y).clamp(1, limit);
    (x, y)
}

fn aabb_overlap(alo: [f32; 3], ahi: [f32; 3], blo: [f32; 3], bhi: [f32; 3]) -> bool {
    alo[0] <= bhi[0]
        && alo[1] <= bhi[1]
        && alo[2] <= bhi[2]
        && blo[0] <= ahi[0]
        && blo[1] <= ahi[1]
        && blo[2] <= ahi[2]
}

fn extend_aabb(lo: &mut [f32; 3], hi: &mut [f32; 3], p: Vec3) {
    let a = p.to_array();
    for axis in 0..3 {
        if a[axis] < lo[axis] {
            lo[axis] = a[axis];
        }
        if a[axis] > hi[axis] {
            hi[axis] = a[axis];
        }
    }
}

fn mesh_sdf_and_velocity(
    collider: &Collider,
    p: [f32; 3],
    frame: f64,
    frame_dt: f32,
) -> (f32, [f32; 3]) {
    match &collider.shape {
        ColliderShape::TriangleMesh(_) => {
            let pose = collider.pose(frame, frame_dt);
            let local = pose.local(Vec3::from(p));
            let (_n, d) = collider.shape.evaluate_sdf(local.to_array());
            let vel = pose.velocity(Vec3::from(p)).to_array();
            (d, vel)
        }
        ColliderShape::DeformingMesh(mesh) => {
            let (_n, d, vel) = mesh.evaluate_sdf_and_velocity(p, frame, frame_dt);
            (d, vel)
        }
        _ => (SDF_FAR, [0.0; 3]),
    }
}

fn collider_aabb(collider: &Collider, frame: f64, frame_dt: f32) -> Option<Aabb> {
    if !collider.enabled {
        return None;
    }
    let pose = collider.pose(frame, frame_dt);
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    match &collider.shape {
        ColliderShape::Plane { .. } => return Some(([-1.0e30; 3], [1.0e30; 3])),
        ColliderShape::Sphere { center, radius } => {
            let c = pose.world(Vec3::from(*center));
            let r = *radius;
            extend_aabb(&mut lo, &mut hi, c - Vec3::splat(r));
            extend_aabb(&mut lo, &mut hi, c + Vec3::splat(r));
        }
        ColliderShape::Box {
            center,
            half_extents,
        } => {
            let c = Vec3::from(*center);
            let h = Vec3::from(*half_extents);
            for &sx in &[-1.0f32, 1.0] {
                for &sy in &[-1.0f32, 1.0] {
                    for &sz in &[-1.0f32, 1.0] {
                        extend_aabb(
                            &mut lo,
                            &mut hi,
                            pose.world(c + Vec3::new(sx * h.x, sy * h.y, sz * h.z)),
                        );
                    }
                }
            }
        }
        ColliderShape::Capsule { a, b, radius } => {
            let a = Vec3::from(*a);
            let b = Vec3::from(*b);
            let r = *radius;
            let min = a.min(b) - Vec3::splat(r);
            let max = a.max(b) + Vec3::splat(r);
            for &sx in &[0.0f32, 1.0] {
                for &sy in &[0.0f32, 1.0] {
                    for &sz in &[0.0f32, 1.0] {
                        let corner = Vec3::new(
                            min.x + (max.x - min.x) * sx,
                            min.y + (max.y - min.y) * sy,
                            min.z + (max.z - min.z) * sz,
                        );
                        extend_aabb(&mut lo, &mut hi, pose.world(corner));
                    }
                }
            }
        }
        ColliderShape::Cylinder {
            center,
            radius,
            half_height,
        } => {
            let c = Vec3::from(*center);
            let r = *radius;
            let hh = *half_height;
            for &sx in &[-1.0f32, 1.0] {
                for &sy in &[-1.0f32, 1.0] {
                    for &sz in &[-1.0f32, 1.0] {
                        extend_aabb(
                            &mut lo,
                            &mut hi,
                            pose.world(c + Vec3::new(sx * r, sy * r, sz * hh)),
                        );
                    }
                }
            }
        }
        ColliderShape::TriangleMesh(mesh) => {
            if mesh.vertices.is_empty() {
                return None;
            }
            let mut min = [f32::INFINITY; 3];
            let mut max = [f32::NEG_INFINITY; 3];
            for v in &mesh.vertices {
                for axis in 0..3 {
                    if v[axis] < min[axis] {
                        min[axis] = v[axis];
                    }
                    if v[axis] > max[axis] {
                        max[axis] = v[axis];
                    }
                }
            }
            for &sx in &[0.0f32, 1.0] {
                for &sy in &[0.0f32, 1.0] {
                    for &sz in &[0.0f32, 1.0] {
                        let corner = Vec3::new(
                            min[0] + (max[0] - min[0]) * sx,
                            min[1] + (max[1] - min[1]) * sy,
                            min[2] + (max[2] - min[2]) * sz,
                        );
                        extend_aabb(&mut lo, &mut hi, pose.world(corner));
                    }
                }
            }
        }
        ColliderShape::DeformingMesh(mesh) => {
            let (a, b) = mesh.bounds_at(frame);
            lo = a;
            hi = b;
        }
    }
    if !lo.iter().all(|v| v.is_finite()) || !hi.iter().all(|v| v.is_finite()) {
        return None;
    }
    Some((lo, hi))
}
