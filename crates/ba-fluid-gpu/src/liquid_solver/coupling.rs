//! Zero-overhead GPU coupling bridge for external porous/deforming media (e.g.
//! live snowpack from `ba-snow-gpu`) interacting with `GpuLiquidSolver`.
//!
//! Nothing in this module is allocated or compiled unless a caller explicitly
//! enables dynamic solid coupling on a [`GpuLiquidSolver`]. All per-cell
//! buffers are sized strictly to the overlap bounding box (64 B/overlap cell).

use super::*;

const DYNAMIC_SOLID_WGSL: &str = include_str!("../../shaders/dynamic_solid.wgsl");

/// GPU view into a [`GpuLiquidSolver`]'s live velocity, occupancy, particle,
/// and porous-infiltration buffers for zero-copy GPU-to-GPU coupling (zero CPU
/// readbacks per substep).
pub struct LiquidCouplingView<'a> {
    pub ctx: &'a Arc<GpuContext>,
    /// Post-pressure divergence-free MAC velocity `(u, v, w, cell_mass)` on
    /// `(nx + 1, ny + 1, nz + 1)`.
    pub grid_vel: &'a wgpu::Buffer,
    /// Pre-force / pre-clamp MAC velocity `(u0, v0, w0, valid_bits)` on
    /// `(nx + 1, ny + 1, nz + 1)`, preserving incoming impact momentum.
    pub grid_vel_prev: &'a wgpu::Buffer,
    /// Merged obstacle SDF `(normal.xyz, signed_distance_m)` on `[nx, ny, nz]`.
    pub obs_sdf: &'a wgpu::Buffer,
    /// Primary liquid particle buffer (`array<GpuParticle>`, 80 B/particle).
    /// Used for per-particle cooling (bits 23..31 of `c2_flags.w`) and
    /// saturation-driven meltwater exfiltration into inactive particle slots.
    pub particles: &'a wgpu::Buffer,
    /// Optional substep-integrated `(momentum.xyz, occ)` per overlap cell
    /// `[ox, oy, oz]` accumulated across every substep of the last frame.
    pub impact_accum: Option<&'a wgpu::Buffer>,
    /// Optional fixed-point absorbed liquid mass per overlap cell `[ox, oy, oz]`
    /// (units of `rest_density * dx^3 * 1e-6` kg).
    pub infil_mass: Option<&'a wgpu::Buffer>,
    /// Optional fixed-point absorbed liquid `mass * temp_c` per overlap cell
    /// `[ox, oy, oz]` (units of `rest_density * dx^3 * 1e-4` kg*C).
    pub infil_heat: Option<&'a wgpu::Buffer>,
    /// Cell grid dimensions `[nx, ny, nz]`.
    pub dims: [u32; 3],
    /// Staggered face grid dimensions `[nx + 1, ny + 1, nz + 1]`.
    pub face_dims: [u32; 3],
    /// Overlap box origin in liquid cell coordinates (zeros when uncoupled).
    pub overlap_min: [u32; 3],
    /// Overlap box size in liquid cells (zeros when uncoupled).
    pub overlap_size: [u32; 3],
    /// World-space minimum corner of the liquid domain, metres.
    pub domain_min: [f32; 3],
    /// World-space maximum corner of the liquid domain, metres.
    pub domain_max: [f32; 3],
    /// Uniform voxel size `dx`, metres.
    pub dx: f32,
    /// Liquid rest density, kg/m^3.
    pub rest_density: f32,
    /// Liquid reference dynamic viscosity, Pa*s.
    pub viscosity: f32,
    /// Liquid rheology preset.
    pub preset: crate::config::LiquidPreset,
    /// Duration of one liquid frame, seconds.
    pub frame_dt: f32,
    /// High-water number of particle slots in `particles` (includes inactive).
    pub particle_count: u32,
}

/// GPU buffers owned by [`GpuLiquidSolver`] when dynamic solid coupling is
/// enabled, written directly on GPU by an external solver (such as
/// `ba-snow-gpu`) before each liquid frame. All buffers are indexed strictly
/// on the overlap box `[0 .. ox * oy * oz)`.
pub struct DynamicSolidBuffers<'a> {
    pub ctx: &'a Arc<GpuContext>,
    /// Cell-centered `(normal.xyz, signed_distance_m)` on `[ox, oy, oz]`.
    /// Negative ONLY for impermeable (saturated / glazed) snow cells.
    pub obs_sdf: &'a wgpu::Buffer,
    /// Cell-centered `(vel.xyz, packed_wall_material)` on `[ox, oy, oz]`.
    pub obs_vel: &'a wgpu::Buffer,
    /// Cell-centered porous drag multiplier on `[ox, oy, oz]` for
    /// Darcy/Forchheimer drag in porous snow.
    pub porosity: &'a wgpu::Buffer,
    /// Fixed-point available infiltration mass capacity (`atomic<u32>`) on
    /// `[ox, oy, oz]`, in units of `rest_density * dx^3 * 1e-6` kg.
    pub infil_cap: &'a wgpu::Buffer,
    /// Fixed-point absorbed liquid mass (`atomic<u32>`) on `[ox, oy, oz]`.
    pub infil_mass: &'a wgpu::Buffer,
    /// Fixed-point absorbed `mass * temp_c` (`atomic<i32>`) on `[ox, oy, oz]`.
    pub infil_heat: &'a wgpu::Buffer,
    pub dims: [u32; 3],
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    pub dx: f32,
    pub rest_density: f32,
    pub viscosity: f32,
    pub preset: crate::config::LiquidPreset,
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
    domain_min_dx: [f32; 4],
    infil_cfg: [f32; 4],
}

pub(super) struct DynamicSolid {
    pub obs_sdf: wgpu::Buffer,
    pub obs_vel: wgpu::Buffer,
    pub porosity: wgpu::Buffer,
    pub impact_accum: wgpu::Buffer,
    pub infil_cap: wgpu::Buffer,
    pub infil_mass: wgpu::Buffer,
    pub infil_heat: wgpu::Buffer,
    params: wgpu::Buffer,
    init_bind: wgpu::BindGroup,
    merge_bind: wgpu::BindGroup,
    drag_bind: wgpu::BindGroup,
    absorb_bind: wgpu::BindGroup,
    init_pipeline: wgpu::ComputePipeline,
    merge_pipeline: wgpu::ComputePipeline,
    drag_pipeline: wgpu::ComputePipeline,
    absorb_pipeline: wgpu::ComputePipeline,
    pub overlap_min: [u32; 3],
    pub overlap_size: [u32; 3],
    pub overlap_cap: u64,
    pub porosity_drag: f32,
    pub src_temp_c: f32,
    pub allocated_bytes: u64,
}

impl DynamicSolid {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        ctx: &GpuContext,
        grid: &GridBuffers,
        particles: &wgpu::Buffer,
        domain_min: [f32; 3],
        domain_max: [f32; 3],
        overlap_min: [u32; 3],
        overlap_size: [u32; 3],
        porosity_drag: f32,
    ) -> FluidResult<Self> {
        let device = &ctx.device;
        let limits = device.limits();
        let max_buf = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        let cells = (u64::from(overlap_size[0])
            .saturating_mul(u64::from(overlap_size[1]))
            .saturating_mul(u64::from(overlap_size[2])))
        .max(1);
        let vec_bytes = cells.saturating_mul(16);
        if vec_bytes > max_buf {
            let hint = crate::config::format_min_cell_hint(
                domain_min, domain_max, 16, max_buf, false,
            );
            return Err(FluidError::InvalidConfig(format!(
                "dynamic solid overlap buffer ({vec_bytes} bytes) exceeds adapter limit ({max_buf} bytes); {hint}"
            )));
        }
        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;

        let obs_sdf = create_buffer(device, "dynamic solid sdf", cells * 16, storage, max_buf)?;
        let obs_vel = create_buffer(device, "dynamic solid vel", cells * 16, storage, max_buf)?;
        let porosity = create_buffer(device, "dynamic solid porosity", cells * 4, storage, max_buf)?;
        let impact_accum =
            create_buffer(device, "dynamic solid impact", cells * 16, storage, max_buf)?;
        let infil_cap =
            create_buffer(device, "dynamic solid infil cap", cells * 4, storage, max_buf)?;
        let infil_mass =
            create_buffer(device, "dynamic solid infil mass", cells * 4, storage, max_buf)?;
        let infil_heat =
            create_buffer(device, "dynamic solid infil heat", cells * 4, storage, max_buf)?;
        let params = create_buffer(
            device,
            "dynamic solid params",
            size_of::<DynamicSolidParams>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            limits.max_buffer_size,
        )?;

        let module = compile_module(ctx, "dynamic_solid", DYNAMIC_SOLID_WGSL)?;

        let init_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dynamic solid init layout"),
            entries: &[uniform_entry(0), storage_entry(3, false)],
        });
        let init_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dynamic solid init"),
            layout: &init_layout,
            entries: &[
                ranged_binding(0, &params, 0, params.size()),
                storage_binding(3, &obs_sdf),
            ],
        });
        let init_pl = pipeline_layout(device, "dynamic solid init", &init_layout);
        let init_pipeline = build_pipeline(
            device,
            "init_dynamic_solid",
            &init_pl,
            &module,
            "init_dynamic_solid",
        )?;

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
        let merge_pipeline = build_pipeline(
            device,
            "merge_dynamic_solid",
            &merge_pl,
            &module,
            "merge_dynamic_solid",
        )?;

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
        let drag_pipeline = build_pipeline(
            device,
            "apply_porous_drag",
            &drag_pl,
            &module,
            "apply_porous_drag",
        )?;

        let absorb_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dynamic solid absorb layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(5, true),
                storage_entry(10, false),
                storage_entry(11, false),
                storage_entry(12, false),
                storage_entry(13, false),
            ],
        });
        let absorb_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dynamic solid absorb"),
            layout: &absorb_layout,
            entries: &[
                ranged_binding(0, &params, 0, params.size()),
                storage_binding(5, &porosity),
                storage_binding(10, particles),
                storage_binding(11, &infil_cap),
                storage_binding(12, &infil_mass),
                storage_binding(13, &infil_heat),
            ],
        });
        let absorb_pl = pipeline_layout(device, "dynamic solid absorb", &absorb_layout);
        let absorb_pipeline = build_pipeline(
            device,
            "absorb_liquid_particles",
            &absorb_pl,
            &module,
            "absorb_liquid_particles",
        )?;

        let allocated_bytes = obs_sdf.size()
            + obs_vel.size()
            + porosity.size()
            + impact_accum.size()
            + infil_cap.size()
            + infil_mass.size()
            + infil_heat.size()
            + params.size();
        let ds = Self {
            obs_sdf,
            obs_vel,
            porosity,
            impact_accum,
            infil_cap,
            infil_mass,
            infil_heat,
            params,
            init_bind,
            merge_bind,
            drag_bind,
            absorb_bind,
            init_pipeline,
            merge_pipeline,
            drag_pipeline,
            absorb_pipeline,
            overlap_min,
            overlap_size,
            overlap_cap: cells,
            porosity_drag,
            src_temp_c: 10.0,
            allocated_bytes,
        };
        ds.reset(ctx);
        Ok(ds)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare(
        &self,
        queue: &wgpu::Queue,
        dims: [u32; 3],
        domain_min: [f32; 3],
        dx: f32,
        rest_density: f32,
        particle_count: u32,
        has_static: bool,
        substeps: u32,
        dt: f32,
        max_speed: f32,
    ) {
        let cell_mass = (f64::from(rest_density) * f64::from(dx).powi(3)).max(1e-18);
        let mass_unit = (cell_mass * 1e-6) as f32;
        let inv_mass_unit = (1e6 / cell_mass) as f32;
        let rest_pmass = (cell_mass / 8.0) as f32;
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
                particle_count,
            ],
            drag_dt: [self.porosity_drag, dt, max_speed, self.src_temp_c],
            domain_min_dx: [domain_min[0], domain_min[1], domain_min[2], dx],
            infil_cfg: [mass_unit, inv_mass_unit, rest_pmass, SDF_FAR],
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

    pub(super) fn encode_absorb(&self, pass: &mut wgpu::ComputePass<'_>, active_particles: u32) {
        if active_particles == 0 || self.overlap_cells() == 0 {
            return;
        }
        dispatch(
            pass,
            "liquid-porous-absorb",
            &self.absorb_pipeline,
            &self.absorb_bind,
            flat_groups(active_particles, GRID_WORKGROUP_SIZE),
        );
    }

    /// GPU-only reset of all dynamic solid buffers (zero host staging allocation).
    pub(super) fn reset(&self, ctx: &GpuContext) {
        let init_params = DynamicSolidParams {
            dims: [0; 4],
            overlap_min: [self.overlap_min[0], self.overlap_min[1], self.overlap_min[2], 1],
            overlap_size: [self.overlap_size[0], self.overlap_size[1], self.overlap_size[2], 0],
            drag_dt: [self.porosity_drag, 0.0, 0.0, self.src_temp_c],
            domain_min_dx: [0.0; 4],
            infil_cfg: [0.0, 0.0, 0.0, SDF_FAR],
        };
        ctx.queue
            .write_buffer(&self.params, 0, bytes_of(&init_params));
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dynamic solid init"),
                timestamp_writes: None,
            });
            let total = u32::try_from(self.overlap_cap).unwrap_or(u32::MAX);
            dispatch(
                &mut pass,
                "liquid-init-dynamic-solid",
                &self.init_pipeline,
                &self.init_bind,
                flat_groups(total, WORKGROUP_SIZE),
            );
        }
        enc.clear_buffer(&self.obs_vel, 0, None);
        enc.clear_buffer(&self.porosity, 0, None);
        enc.clear_buffer(&self.impact_accum, 0, None);
        enc.clear_buffer(&self.infil_cap, 0, None);
        enc.clear_buffer(&self.infil_mass, 0, None);
        enc.clear_buffer(&self.infil_heat, 0, None);
        ctx.queue.submit([enc.finish()]);
    }
}