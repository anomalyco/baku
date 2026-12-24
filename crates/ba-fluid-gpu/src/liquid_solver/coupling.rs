//! Zero-overhead GPU coupling bridge for external dynamic solid fields (e.g.
//! live deforming snowpack from `ba-snow-gpu`) interacting with `GpuLiquidSolver`.
//!
//! Nothing in this module is allocated or compiled unless a caller explicitly
//! enables dynamic solid coupling on a [`GpuLiquidSolver`].

use super::*;

const DYNAMIC_SOLID_WGSL: &str = include_str!("../../shaders/dynamic_solid.wgsl");

/// Read-only GPU view into a [`GpuLiquidSolver`]'s live velocity and occupancy
/// fields for zero-copy GPU-to-GPU coupling (zero CPU readbacks).
pub struct LiquidCouplingView<'a> {
    pub ctx: &'a Arc<GpuContext>,
    /// Post-pressure divergence-free MAC velocity `(u, v, w, cell_mass)` on
    /// `(nx + 1, ny + 1, nz + 1)`.
    pub grid_vel: &'a wgpu::Buffer,
    /// Pre-force / pre-clamp MAC velocity `(u0, v0, w0, valid_bits)` on
    /// `(nx + 1, ny + 1, nz + 1)`, preserving incoming impact momentum against
    /// solid barriers.
    pub grid_vel_prev: &'a wgpu::Buffer,
    /// Optional substep-integrated `(momentum.xyz, occ)` per liquid cell `[nx, ny, nz]`
    /// accumulated across every substep of the last frame (when dynamic solid is active).
    pub impact_accum: Option<&'a wgpu::Buffer>,
    /// Cell grid dimensions `[nx, ny, nz]`.
    pub dims: [u32; 3],
    /// Staggered face grid dimensions `[nx + 1, ny + 1, nz + 1]`.
    pub face_dims: [u32; 3],
    /// World-space minimum corner of the liquid domain, metres.
    pub domain_min: [f32; 3],
    /// World-space maximum corner of the liquid domain, metres.
    pub domain_max: [f32; 3],
    /// Uniform voxel size `dx`, metres.
    pub dx: f32,
    /// Liquid rest density, kg/m^3.
    pub rest_density: f32,
    /// Duration of one liquid frame, seconds.
    pub frame_dt: f32,
    /// Number of live liquid particles in the solver.
    pub particle_count: u32,
}

/// GPU buffers owned by [`GpuLiquidSolver`] when dynamic solid coupling is
/// enabled, written directly on GPU by an external solver (such as
/// `ba-snow-gpu`) before each liquid frame.
pub struct DynamicSolidBuffers<'a> {
    pub ctx: &'a Arc<GpuContext>,
    /// Cell-centered `(normal.xyz, signed_distance_m)` on `[nx, ny, nz]`.
    pub obs_sdf: &'a wgpu::Buffer,
    /// Cell-centered `(vel.xyz, packed_wall_material)` on `[nx, ny, nz]`.
    pub obs_vel: &'a wgpu::Buffer,
    /// Cell-centered porous solid fraction `[0..1]` on `[nx, ny, nz]` for
    /// Darcy/Forchheimer drag in loose snow fringe cells.
    pub porosity: &'a wgpu::Buffer,
    pub dims: [u32; 3],
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    pub dx: f32,
    pub overlap_min: [u32; 3],
    pub overlap_size: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DynamicSolidParams {
    dims: [u32; 4],
    overlap_min: [u32; 4],
    overlap_size: [u32; 4],
    drag_dt: [f32; 4],
}

pub(super) struct DynamicSolid {
    pub obs_sdf: wgpu::Buffer,
    pub obs_vel: wgpu::Buffer,
    pub porosity: wgpu::Buffer,
    pub impact_accum: wgpu::Buffer,
    params: wgpu::Buffer,
    merge_bind: wgpu::BindGroup,
    drag_bind: wgpu::BindGroup,
    merge_pipeline: wgpu::ComputePipeline,
    drag_pipeline: wgpu::ComputePipeline,
    pub overlap_min: [u32; 3],
    pub overlap_size: [u32; 3],
    pub porosity_drag: f32,
    pub allocated_bytes: u64,
}

impl DynamicSolid {
    pub(super) fn new(
        ctx: &GpuContext,
        grid: &GridBuffers,
        dims: [u32; 3],
        overlap_min: [u32; 3],
        overlap_size: [u32; 3],
        porosity_drag: f32,
    ) -> FluidResult<Self> {
        let device = &ctx.device;
        let max_buf = device.limits().max_buffer_size;
        let cells = u64::from(dims[0]) * u64::from(dims[1]) * u64::from(dims[2]);
        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;

        let obs_sdf = create_buffer(device, "dynamic solid sdf", cells * 16, storage, max_buf)?;
        let obs_vel = create_buffer(device, "dynamic solid vel", cells * 16, storage, max_buf)?;
        let porosity = create_buffer(device, "dynamic solid porosity", cells * 4, storage, max_buf)?;
        let impact_accum = create_buffer(device, "dynamic solid impact", cells * 16, storage, max_buf)?;
        let params = create_buffer(
            device,
            "dynamic solid params",
            size_of::<DynamicSolidParams>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            max_buf,
        )?;

        // Initialize obs_sdf to SDF_FAR so untouched cells never block liquid.
        let far = vec![[0.0f32, 0.0, 1.0, SDF_FAR]; cells as usize];
        ctx.queue.write_buffer(&obs_sdf, 0, cast_slice(&far));
        let mut init_enc = device.create_command_encoder(&Default::default());
        init_enc.clear_buffer(&obs_vel, 0, None);
        init_enc.clear_buffer(&porosity, 0, None);
        init_enc.clear_buffer(&impact_accum, 0, None);
        ctx.queue.submit([init_enc.finish()]);

        let module = compile_module(ctx, "dynamic_solid", DYNAMIC_SOLID_WGSL)?;

        let merge_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dynamic solid merge layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
            ],
        });
        let merge_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dynamic solid merge"),
            layout: &merge_layout,
            entries: &[
                ranged_binding(0, &params, 0, params.size()),
                storage_binding(1, &obs_sdf),
                storage_binding(2, &obs_vel),
                storage_binding(3, &grid.obs_sdf),
                storage_binding(4, &grid.obs_vel),
            ],
        });
        let merge_pl = pipeline_layout(device, "dynamic solid merge", &merge_layout);
        let merge_pipeline =
            build_pipeline(device, "merge_dynamic_solid", &merge_pl, &module, "merge_dynamic_solid")?;

        let drag_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dynamic solid drag layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(2, true),
                storage_entry(5, true),
                storage_entry(6, false),
                storage_entry(7, false),
                storage_entry(8, true),
                storage_entry(9, false),
            ],
        });
        let drag_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dynamic solid drag"),
            layout: &drag_layout,
            entries: &[
                ranged_binding(0, &params, 0, params.size()),
                storage_binding(2, &obs_vel),
                storage_binding(5, &porosity),
                storage_binding(6, &grid.vel),
                storage_binding(7, &grid.vel_rhs),
                storage_binding(8, &grid.vel_prev),
                storage_binding(9, &impact_accum),
            ],
        });
        let drag_pl = pipeline_layout(device, "dynamic solid drag", &drag_layout);
        let drag_pipeline =
            build_pipeline(device, "apply_porous_drag", &drag_pl, &module, "apply_porous_drag")?;

        let allocated_bytes =
            obs_sdf.size() + obs_vel.size() + porosity.size() + impact_accum.size() + params.size();
        Ok(Self {
            obs_sdf,
            obs_vel,
            porosity,
            impact_accum,
            params,
            merge_bind,
            drag_bind,
            merge_pipeline,
            drag_pipeline,
            overlap_min,
            overlap_size,
            porosity_drag,
            allocated_bytes,
        })
    }

    pub(super) fn prepare(
        &self,
        queue: &wgpu::Queue,
        dims: [u32; 3],
        has_static: bool,
        substeps: u32,
        dt: f32,
        max_speed: f32,
    ) {
        let params = DynamicSolidParams {
            dims: [dims[0], dims[1], dims[2], u32::from(has_static)],
            overlap_min: [
                self.overlap_min[0],
                self.overlap_min[1],
                self.overlap_min[2],
                substeps.max(1),
            ],
            overlap_size: [
                self.overlap_size[0],
                self.overlap_size[1],
                self.overlap_size[2],
                0,
            ],
            drag_dt: [self.porosity_drag, dt, max_speed, 0.0],
        };
        queue.write_buffer(&self.params, 0, bytes_of(&params));
    }

    fn overlap_cells(&self) -> u32 {
        self.overlap_size[0]
            .saturating_mul(self.overlap_size[1])
            .saturating_mul(self.overlap_size[2])
    }

    pub(super) fn encode_merge(&self, pass: &mut wgpu::ComputePass<'_>) {
        let total = self.overlap_cells();
        if total == 0 {
            return;
        }
        dispatch(
            pass,
            "liquid-merge-dynamic-solid",
            &self.merge_pipeline,
            &self.merge_bind,
            flat_groups(total, WORKGROUP_SIZE),
        );
    }

    pub(super) fn encode_drag(&self, pass: &mut wgpu::ComputePass<'_>) {
        let total = self.overlap_cells();
        if total == 0 {
            return;
        }
        dispatch(
            pass,
            "liquid-porous-drag",
            &self.drag_pipeline,
            &self.drag_bind,
            flat_groups(total, WORKGROUP_SIZE),
        );
    }

    pub(super) fn reset(&self, ctx: &GpuContext, dims: [u32; 3]) {
        let cells = usize::try_from(
            u64::from(dims[0]) * u64::from(dims[1]) * u64::from(dims[2]),
        )
        .unwrap_or(0);
        if cells > 0 {
            let far = vec![[0.0f32, 0.0, 1.0, SDF_FAR]; cells];
            ctx.queue.write_buffer(&self.obs_sdf, 0, cast_slice(&far));
        }
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.clear_buffer(&self.obs_vel, 0, None);
        enc.clear_buffer(&self.porosity, 0, None);
        enc.clear_buffer(&self.impact_accum, 0, None);
        ctx.queue.submit([enc.finish()]);
    }
}