//! GPU 2D conservative shallow-water wave & wake heightfield solver (`shaders/shallow_water.wgsl`).
//!
//! Solves conservative Saint-Venant equations with well-balanced Local Lax-Friedrichs
//! (Rusanov) fluxes for horizontal lakes, swamps, and pools so impacts and moving
//! bodies generate real traveling gravity waves (`c = sqrt(g * H)`) and wakes instead
//! of flat still planes.
//!
//! Terrain: Audusse et al. (2004), doi:10.1137/S1064827503431090,
//! first-order hydrostatic reconstruction with an LLF flux. Manning drag
//! is integrated semi-implicitly (FullSWOF, arXiv:1401.4125, §2.2).

use std::mem::size_of;
use std::sync::Arc;
use std::time::Instant;

use bytemuck::{Pod, Zeroable, bytes_of, cast_slice};
use serde::{Deserialize, Serialize};

use crate::capillary::Forcing;
use crate::error::{FluidError, FluidResult};
use crate::gpu_context::GpuContext;
use crate::mesher::FluidMesh;
use crate::sequence::Surface;

const WORKGROUP_SIZE: u32 = 128;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
struct GpuShallowWaterParams {
    dims: [u32; 4],
    origin_dx_dy: [f32; 4],
    phys: [f32; 4],
    film: [f32; 4],
}
const _: () = assert!(size_of::<GpuShallowWaterParams>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct StepClock {
    fastest: u32,
    remaining: f32,
    dt: f32,
    peak_cfl: f32,
    steps: u32,
}

/// Contact transport is reserved for a grouted or moving film. Plain
/// rain and flat capillary sheets use conservative cell momenta.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Transport {
    Conservative,
    Contact,
    /// Derived, spillway-balanced rain receiver. Never an SW01 authoring option.
    #[serde(skip)]
    #[doc(hidden)]
    Pinned,
}

/// Configuration for a 2D GPU shallow-water wave/wake patch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ShallowWaterConfig {
    /// Enable the wet/dry pressure and independent capillary mode.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub capillary: Option<crate::capillary::CapillaryConfig>,
    /// Signed row-major offsets from surface_z - base_depth_m, metres.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub bed: Vec<f32>,
    pub resolution: [u32; 2],
    pub origin_xy: [f32; 2],
    pub size_xy: [f32; 2],
    pub base_depth_m: f32,
    pub surface_z: f32,
    pub gravity: f32,
    pub drag_rate: f32,
    /// Manning roughness (s/m^(1/3)); defaults to 0.013 on authored terrain,
    /// zero on legacy flat lakes. Set to zero for a frictionless bed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub manning_n: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transport: Option<Transport>,
    pub sponge_border: bool,
    pub sponge_strength: f32,
    pub substeps_per_frame: u32,
}

impl Default for ShallowWaterConfig {
    fn default() -> Self {
        Self::lake_splash()
    }
}

impl ShallowWaterConfig {
    pub fn lake_splash() -> Self {
        Self {
            capillary: None,
            bed: vec![],
            manning_n: None,
            transport: None,
            resolution: [512, 512],
            origin_xy: [-4.0, -4.0],
            size_xy: [8.0, 8.0],
            base_depth_m: 0.45,
            surface_z: 0.0,
            gravity: 9.81,
            drag_rate: 0.35,
            sponge_border: true,
            sponge_strength: 6.0,
            substeps_per_frame: 8,
        }
    }

    pub fn swamp_plunge() -> Self {
        Self {
            capillary: None,
            bed: vec![],
            manning_n: None,
            transport: None,
            resolution: [512, 512],
            origin_xy: [-4.0, -4.0],
            size_xy: [8.0, 8.0],
            base_depth_m: 0.35,
            surface_z: 0.0,
            gravity: 9.81,
            drag_rate: 1.4,
            sponge_border: true,
            sponge_strength: 8.0,
            substeps_per_frame: 8,
        }
    }

    #[must_use]
    pub fn cell_size(&self) -> (f32, f32) {
        (
            self.size_xy[0] / self.resolution[0].max(1) as f32,
            self.size_xy[1] / self.resolution[1].max(1) as f32,
        )
    }

    /// Collect all independent range and shape violations before touching a GPU.
    pub fn issues(&self) -> Vec<String> {
        let mut errors = vec![];
        let mut check = |ok: bool, why: &str| {
            if !ok {
                errors.push(format!("shallow_water.{why}"));
            }
        };
        for i in 0..2 {
            check(
                (8..=2048).contains(&self.resolution[i]),
                &format!("resolution[{i}] must be in 8..=2048"),
            );
            check(
                self.size_xy[i].is_finite() && self.size_xy[i] > 1e-3,
                &format!("size_xy[{i}] must exceed 1e-3"),
            );
            check(
                self.origin_xy[i].is_finite(),
                &format!("origin_xy[{i}] must be finite"),
            );
        }
        check(
            self.manning_n.is_none_or(|n| (0.0..=1.).contains(&n)),
            "manning_n must be in 0..=1",
        );
        check(self.surface_z.is_finite(), "surface_z must be finite");
        check(
            (0.0..=10000.).contains(&self.drag_rate),
            "drag_rate must be in 0..=10000",
        );
        check(
            self.sponge_strength.is_finite() && self.sponge_strength >= 0.,
            "sponge_strength must be finite and nonnegative",
        );
        check(
            self.base_depth_m.is_finite() && self.base_depth_m >= 0.,
            "base_depth_m must be finite and nonnegative",
        );
        check(
            self.gravity.is_finite() && self.gravity > 0.,
            "gravity must be positive",
        );
        check(
            (1..=128).contains(&self.substeps_per_frame),
            "substeps_per_frame must be in 1..=128",
        );
        let [x, y] = self.resolution;
        check(
            self.bed.is_empty()
                || (self.bed.len() as u64 == u64::from(x) * u64::from(y)
                    && self.bed.iter().all(|h| h.is_finite())),
            "bed needs one finite height per cell",
        );
        check(
            self.capillary.is_some() || self.transport != Some(Transport::Contact),
            "contact transport requires capillary",
        );
        if let Some(c) = &self.capillary {
            check(
                c.driver.is_none() || self.transport != Some(Transport::Conservative),
                "a moving capillary driver requires contact transport",
            );
            check(
                self.bed.is_empty() || c.bed.is_empty(),
                "bed conflicts with capillary.bed",
            );
            c.issues(self.resolution, &mut errors);
        }
        errors
    }

    pub fn validate(&self) -> FluidResult<()> {
        let errors = self.issues();
        if errors.is_empty() {
            Ok(())
        } else {
            Err(FluidError::InvalidConfig(errors.join("; ")))
        }
    }

    // Head-filled terrain pools predate conservative runoff and used the
    // contact solver with an unclipped surface gradient and linear drag.
    fn head_pool(&self) -> bool {
        self.transport.is_none()
            && self.manning_n.is_none()
            && self
                .capillary
                .as_ref()
                .is_some_and(|c| c.head_filled_pool(&self.bed) && c.rain.is_none())
    }

    pub(crate) fn staggered(&self) -> bool {
        match self.transport {
            Some(t) => t == Transport::Contact,
            None => {
                self.head_pool()
                    || self
                        .capillary
                        .as_ref()
                        .is_some_and(|c| c.driver.is_some() || c.grout.is_some())
            }
        }
    }

    /// Cell-centred velocity (m/s), including staggered film discharges.
    pub fn velocity(&self, state: &[[f32; 4]], i: usize) -> [f32; 2] {
        let [h, mut x, mut y, _] = state[i];
        if h <= 1e-7 {
            return [0.; 2];
        }
        if self.staggered() {
            let nx = self.resolution[0] as usize;
            x = 0.5
                * (x + if i.is_multiple_of(nx) {
                    0.
                } else {
                    state[i - 1][1]
                });
            y = 0.5 * (y + if i < nx { 0. } else { state[i - nx][2] });
        }
        [x / h, y / h]
    }
}

/// Summary metrics for one shallow-water step.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct ShallowWaterStats {
    pub total_volume_m3: f64,
    pub max_wave_amplitude_m: f32,
    pub step_ms: f64,
    #[serde(default)]
    pub substeps: u32,
    #[serde(default)]
    pub peak_cfl: f32,
}

/// GPU 2D shallow-water wave & wake solver.
pub struct ShallowWaterSolver {
    sheet: crate::capillary::Sheet,
    pinned_drive: Option<wgpu::ComputePipeline>,
    predict: wgpu::ComputePipeline,
    contact_flux: wgpu::ComputePipeline,
    integrate: wgpu::ComputePipeline,
    ctx: Arc<GpuContext>,
    config: ShallowWaterConfig,
    nx: u32,
    ny: u32,
    total_cells: u32,
    state_a: wgpu::Buffer,
    state_b: wgpu::Buffer,
    params_buf: wgpu::Buffer,
    bg_ab: wgpu::BindGroup,
    bg_ba: wgpu::BindGroup,
    step_pipe: wgpu::ComputePipeline,
    impact: wgpu::ComputePipeline,
    drain_buffer: wgpu::Buffer,
    measure: wgpu::ComputePipeline,
    tick: wgpu::ComputePipeline,
    faces: wgpu::ComputePipeline,
    drain: wgpu::ComputePipeline,
    clock: wgpu::Buffer,
    front_is_a: bool,
    signal_speed: f32,
    // Ordinary steps cache the statistics readback for mesh exporters.
    // Rain steps leave the latest state on the GPU until render time.
    snapshot: Vec<[f32; 4]>,
    snapshot_dirty: bool,
}

impl ShallowWaterSolver {
    pub fn new(ctx: Arc<GpuContext>, mut config: ShallowWaterConfig) -> FluidResult<Self> {
        config.validate()?;
        if let Some(c) = &mut config.capillary
            && !config.bed.is_empty()
        {
            c.bed = std::mem::take(&mut config.bed);
        }
        let [nx, ny] = config.resolution;
        let total_cells = nx
            .checked_mul(ny)
            .ok_or_else(|| FluidError::InvalidConfig("shallow_water cell count overflow".into()))?;
        let device = &ctx.device;
        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let uniform = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;

        let bytes = u64::from(total_cells) * 16;
        let make = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage,
                mapped_at_creation: false,
            })
        };
        let state_a = make("sw-state-a", bytes, storage);
        let state_b = make("sw-state-b", bytes, storage);
        let params_buf = make(
            "sw-params",
            size_of::<GpuShallowWaterParams>() as u64,
            uniform,
        );

        // Initialize flat water at H = base_depth_m, bathy = surface_z - base_depth_m
        let bathy = config.surface_z - config.base_depth_m;
        let grid = crate::capillary::Grid {
            dims: config.resolution,
            origin: config.origin_xy,
            pitch: config.cell_size(),
            film: false,
            gravity: config.gravity,
            plane_origin: [0., 0., bathy],
            u: [1., 0., 0.],
            v: [0., 1., 0.],
        };
        let clock = make("adaptive SWE clock", size_of::<StepClock>() as u64, storage);
        let sheet = crate::capillary::Sheet::with_clock(
            &ctx,
            config.capillary.as_ref(),
            grid,
            [&state_a, &state_b],
            Some(&clock),
        )?;
        let flux = make("shared shallow-water faces", bytes * 2, storage);
        let drain_buffer = make("donor draining fractions", bytes / 4, storage);
        let mut init_state = Vec::with_capacity(total_cells as usize);
        let mut deepest = 0.0f32;
        for i in 0..total_cells as usize {
            let (h, z) = if let Some(cap) = &config.capillary {
                let p = grid.position(i);
                let z = cap.bed_z(p, i);
                (cap.fill(p, config.base_depth_m, z), z)
            } else {
                let z = config.bed.get(i).copied().unwrap_or(0.);
                ((config.base_depth_m - z).max(0.), z)
            };
            deepest = deepest.max(h);
            // Remove the world datum before conversion to f32. The free
            // surface of the initial lake is exactly zero on the GPU.
            let relative = (f64::from(z) - f64::from(config.base_depth_m)) as f32;
            init_state.push([h, 0., 0., relative]);
        }
        ctx.queue.write_buffer(&state_a, 0, cast_slice(&init_state));
        ctx.queue.write_buffer(&state_b, 0, cast_slice(&init_state));

        let rw = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sw-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: rw,
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: rw,
                    count: None,
                },
                crate::capillary::storage(3, true),
                crate::capillary::storage(4, false),
                crate::capillary::storage(5, false),
                crate::capillary::storage(6, false),
            ],
        });

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = ctx.create_shader("shallow_water", crate::shaders::SHALLOW_WATER);
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(FluidError::GpuExecution(format!(
                "shallow_water.wgsl failed validation: {err}"
            )));
        }
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sw-pl"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let make_pipe = |name: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pinned_drive = if config.transport == Some(Transport::Pinned) {
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let module = ctx.create_shader("basin", crate::shaders::BASIN);
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("pinned capillary impacts"),
                layout: None,
                module: &module,
                entry_point: Some("basin_excite"),
                compilation_options: Default::default(),
                cache: None,
            });
            if let Some(err) = pollster::block_on(scope.pop()) {
                return Err(FluidError::GpuExecution(format!("basin excitation: {err}")));
            }
            let (dx, dy) = config.cell_size();
            let grid = GpuShallowWaterParams {
                dims: [nx, ny, 0, 0],
                origin_dx_dy: [config.origin_xy[0], config.origin_xy[1], dx, dy],
                ..Default::default()
            };
            ctx.queue.write_buffer(&params_buf, 0, bytes_of(&grid));
            Some(pipeline)
        } else {
            None
        };
        let step_pipe = make_pipe("sw_step_flux");
        let predict = make_pipe("sw_predict_film");
        let contact_flux = make_pipe("sw_contact_flux");
        let integrate = make_pipe("sw_integrate_film");
        let impact = make_pipe("sw_apply_impact");
        let measure = make_pipe("sw_measure");
        let tick = make_pipe("sw_tick");
        let faces = make_pipe("sw_faces");
        let drain = make_pipe("sw_drain");

        let make_bg = |a: &wgpu::Buffer, b: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sw-bg"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: a.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: b.as_entire_binding(),
                    },
                    crate::capillary::entry(3, &sheet.force),
                    crate::capillary::entry(4, &flux),
                    crate::capillary::entry(5, &drain_buffer),
                    crate::capillary::entry(6, &clock),
                ],
            })
        };
        let bg_ab = make_bg(&state_a, &state_b);
        let bg_ba = make_bg(&state_b, &state_a);

        Ok(Self {
            signal_speed: (config.gravity * deepest).sqrt(),
            snapshot: init_state,
            sheet,
            pinned_drive,
            predict,
            contact_flux,
            integrate,
            ctx,
            config,
            nx,
            ny,
            total_cells,
            state_a,
            state_b,
            params_buf,
            bg_ab,
            bg_ba,
            step_pipe,
            impact,
            snapshot_dirty: false,
            drain_buffer,
            measure,
            tick,
            faces,
            drain,
            clock,
            front_is_a: true,
        })
    }

    /// Inject a zero-net-volume cavity+rim splash or moving-body wake impulse.
    pub fn apply_impact(
        &mut self,
        world_x: f32,
        world_y: f32,
        radius_m: f32,
        depth_delta_m: f32,
        wake_vel_xy: [f32; 2],
        radial_speed: f32,
    ) {
        // The initial state and the last complete frame are already resident
        // on the host. Normalize the *discrete*, clipped rim by what we can
        // actually remove. In particular an empty domain stays empty.
        let (dx, dy) = self.config.cell_size();
        let state = &mut self.snapshot;
        let radius = radius_m.max(dx.max(dy));
        let mut footprint = Vec::new();
        let mut removed = 0.0f64;
        let mut rim = 0.0f64;
        for (i, col) in state.iter().enumerate() {
            let x = self.config.origin_xy[0] + ((i % self.nx as usize) as f32 + 0.5) * dx - world_x;
            let y = self.config.origin_xy[1] + ((i / self.nx as usize) as f32 + 0.5) * dy - world_y;
            let d = (x * x + y * y) / (radius * radius);
            if d > 9. {
                continue;
            }
            let kernel = (-d).exp();
            let change = depth_delta_m * (d - 1.) * kernel;
            rim += f64::from(change.max(0.));
            removed += f64::from(col[0] - (col[0] + change.min(0.)).max(0.));
            footprint.push((i, change));
        }
        for (i, change) in footprint {
            let col = &mut state[i];
            if rim > 0. {
                let old = col[0];
                col[0] = (old
                    + if change > 0. {
                        (f64::from(change) * removed / rim) as f32
                    } else {
                        change
                    })
                .max(0.);
            }
        }
        let params = GpuShallowWaterParams {
            dims: [self.nx, self.ny, 0, 0],
            origin_dx_dy: [self.config.origin_xy[0], self.config.origin_xy[1], dx, dy],
            phys: [wake_vel_xy[0], wake_vel_xy[1], 0., 0.],
            film: [world_x, world_y, radius, radial_speed],
        };
        let thickness: Vec<_> = state.iter().map(|s| s[0]).collect();
        self.ctx
            .queue
            .write_buffer(&self.params_buf, 0, bytes_of(&params));
        self.ctx
            .queue
            .write_buffer(&self.drain_buffer, 0, cast_slice(&thickness));
        let mut enc = self.ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.impact);
            pass.set_bind_group(
                0,
                if self.front_is_a {
                    &self.bg_ab
                } else {
                    &self.bg_ba
                },
                &[],
            );
            pass.dispatch_workgroups(self.total_cells.div_ceil(WORKGROUP_SIZE), 1, 1);
        }
        self.ctx.queue.submit(Some(enc.finish()));
        self.snapshot_dirty = true;
    }

    /// Advance the shallow-water surface by `frame_dt`.
    pub fn step_frame(&mut self, frame_dt: f32) -> FluidResult<ShallowWaterStats> {
        self.step_with_colliders(frame_dt, &[])
    }

    pub(crate) fn rain_forcing(&self) -> &wgpu::Buffer {
        &self.sheet.force
    }

    pub(crate) fn rain_wave(&self) -> FluidResult<&wgpu::Buffer> {
        self.sheet.wave_front()
    }

    pub(crate) fn rain_bed(&self) -> &wgpu::Buffer {
        &self.sheet.bed
    }

    pub(crate) fn step_rain(
        &mut self,
        dt: f32,
        timing: Option<[wgpu::ComputePassDescriptor<'_>; 2]>,
    ) -> FluidResult<()> {
        let Some(drive) = &self.pinned_drive else {
            self.advance(dt, Forcing::Rain, timing)?;
            return Ok(());
        };
        // The basin is at hydrostatic rest and overflow drains immediately.
        // Leave those columns untouched: apply a zero-sum cavity directly
        // to the current sheet, then use its usual dispersive CFL integrator.
        self.sheet.prepare(
            &self.ctx,
            self.config.capillary.as_ref(),
            dt,
            1,
            Forcing::Rain,
        )?;
        let [impacts, waves] = timing.unwrap_or_default();
        let device = &self.ctx.device;
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pinned capillary impacts"),
            layout: &drive.get_bind_group_layout(0),
            entries: &[
                crate::capillary::entry(0, &self.params_buf),
                crate::capillary::entry(1, &self.sheet.force),
                crate::capillary::entry(2, &self.state_a),
                crate::capillary::entry(3, self.sheet.wave_front()?),
            ],
        });
        let wg = self.total_cells.div_ceil(WORKGROUP_SIZE);
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&impacts);
            pass.set_pipeline(drive);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(wg, 1, 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&waves);
            self.sheet.advance(&mut pass, true, wg, 0);
        }
        self.ctx.queue.submit(Some(enc.finish()));
        Ok(())
    }

    fn advance(
        &mut self,
        frame_dt: f32,
        forcing: Forcing<'_>,
        timing: Option<[wgpu::ComputePassDescriptor<'_>; 2]>,
    ) -> FluidResult<StepClock> {
        let [bulk, waves] = timing.unwrap_or_default();
        let (dx, dy) = self.config.cell_size();
        if !frame_dt.is_finite() || frame_dt <= 0. {
            return Err(FluidError::InvalidConfig(
                "shallow_water requires a finite positive time step".into(),
            ));
        }
        let contact = self.config.staggered();
        let cap = self.config.capillary.as_ref();
        let driver = cap.is_some_and(|c| c.driver.is_some());
        let terrain = !self.config.bed.is_empty() || cap.is_some_and(|c| !c.bed.is_empty());
        let head_pool = self.config.head_pool();
        let n = self
            .config
            .manning_n
            .unwrap_or(if terrain && !head_pool { 0.013 } else { 0. });
        // The previous frame is only a dispatch batch estimate, never
        // the stability bound. The GPU selects dt from the live columns.
        let estimate = (frame_dt * self.signal_speed / (0.34 * dx.min(dy))).ceil() as u32;
        let batch = self.config.substeps_per_frame.max(estimate.min(256));
        self.sheet
            .prepare(&self.ctx, cap, frame_dt, batch, forcing)?;
        let params = GpuShallowWaterParams {
            dims: [
                self.nx,
                self.ny,
                u32::from(self.config.sponge_border),
                u32::from(contact) + u32::from(head_pool),
            ],
            origin_dx_dy: [self.config.origin_xy[0], self.config.origin_xy[1], dx, dy],
            phys: [
                self.config.gravity,
                frame_dt / batch as f32,
                self.config.drag_rate,
                self.config.sponge_strength,
            ],
            film: [
                cap.map_or(0., |c| c.yield_pa / c.density_kg_m3),
                -self.config.base_depth_m,
                cap.map_or(0., |c| c.viscosity / c.density_kg_m3),
                self.config.gravity * n * n,
            ],
        };
        self.ctx
            .queue
            .write_buffer(&self.params_buf, 0, bytes_of(&params));
        let wg = self.total_cells.div_ceil(WORKGROUP_SIZE);
        let mut clock = StepClock {
            remaining: frame_dt,
            ..Default::default()
        };
        self.ctx
            .queue
            .write_buffer(&self.clock, 0, bytes_of(&clock));
        let mut count = batch;
        let mut first = true;
        loop {
            let mut enc = self.ctx.device.create_command_encoder(&Default::default());
            {
                let untimed = Default::default();
                let mut pass = enc.begin_compute_pass(if first { &bulk } else { &untimed });
                if first {
                    // Apply the frame's drops before measuring the live speed.
                    self.sheet.drive(&mut pass, self.front_is_a, wg, 0);
                }
                for step in 0..count {
                    let bg = if self.front_is_a {
                        &self.bg_ab
                    } else {
                        &self.bg_ba
                    };
                    pass.set_bind_group(0, bg, &[]);
                    pass.set_pipeline(&self.measure);
                    pass.dispatch_workgroups(wg, 1, 1);
                    pass.set_pipeline(&self.tick);
                    pass.dispatch_workgroups(1, 1, 1);
                    if driver {
                        self.sheet.drive(&mut pass, self.front_is_a, wg, step);
                        pass.set_bind_group(0, bg, &[]);
                    }
                    if contact {
                        pass.set_pipeline(&self.predict);
                        pass.dispatch_workgroups(wg, 1, 1);
                        pass.set_pipeline(&self.contact_flux);
                    } else {
                        pass.set_pipeline(&self.faces);
                    }
                    pass.dispatch_workgroups(wg, 1, 1);
                    pass.set_pipeline(&self.drain);
                    pass.dispatch_workgroups(wg, 1, 1);
                    pass.set_pipeline(if contact {
                        &self.integrate
                    } else {
                        &self.step_pipe
                    });
                    pass.dispatch_workgroups(wg, 1, 1);
                    self.front_is_a = !self.front_is_a;
                    if driver {
                        self.sheet.advance(&mut pass, self.front_is_a, wg, step);
                    }
                }
            }
            self.ctx.queue.submit(Some(enc.finish()));
            self.snapshot_dirty = true;
            clock = self.ctx.read_buffer_typed::<StepClock>(&self.clock, 1)?[0];
            if clock.remaining <= frame_dt * 1e-7 {
                break;
            }
            if clock.steps >= 4096 || !clock.dt.is_finite() || clock.dt <= 0. {
                return Err(FluidError::GpuExecution(
                    "shallow-water adaptive integration exceeded its step budget".into(),
                ));
            }
            count = ((clock.remaining / clock.dt).ceil() as u32).clamp(1, 256);
            first = false;
        }
        if cap.is_some() && !driver {
            let mut enc = self.ctx.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&waves);
                self.sheet
                    .advance(&mut pass, self.front_is_a, wg, batch - 1);
            }
            self.ctx.queue.submit(Some(enc.finish()));
        }
        Ok(clock)
    }

    fn read_front(&self) -> FluidResult<Vec<[f32; 4]>> {
        let front = if self.front_is_a {
            &self.state_a
        } else {
            &self.state_b
        };
        self.ctx.read_buffer_typed(front, self.total_cells as usize)
    }

    pub(crate) fn step_with_colliders(
        &mut self,
        frame_dt: f32,
        colliders: &[crate::collider::Collider],
    ) -> FluidResult<ShallowWaterStats> {
        let started = Instant::now();
        let clock = self.advance(frame_dt, Forcing::Scene(colliders), None)?;
        let state = self.read_front()?;
        let (dx, dy) = self.config.cell_size();
        let contact = self.config.staggered();
        let area = f64::from(dx) * f64::from(dy);
        let mut total_vol = 0.0f64;
        let mut max_amp = 0.0f32;
        self.signal_speed = 0.;
        for s in &state {
            if !s.iter().all(|x| x.is_finite()) {
                return Err(FluidError::GpuExecution(
                    "non-finite shallow-water state".into(),
                ));
            }
            // The wet/dry variant limits all four outflows by donor depth.
            // Rusanov on a deep lake also needs an advective CFL bound.
            if s[0] > 1e-7 {
                let u = if contact { 0. } else { s[1].hypot(s[2]) / s[0] };
                self.signal_speed = self
                    .signal_speed
                    .max(u + (self.config.gravity * s[0]).sqrt());
            }
            total_vol += f64::from(s[0].max(0.0)) * area;
            if s[0] > 1e-6 {
                max_amp = max_amp.max((s[0] + s[3]).abs());
            }
        }

        self.snapshot = state;
        self.snapshot_dirty = false;
        Ok(ShallowWaterStats {
            substeps: clock.steps,
            peak_cfl: clock.peak_cfl,
            total_volume_m3: total_vol,
            max_wave_amplitude_m: max_amp,
            step_ms: started.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub fn read_state(&self) -> FluidResult<Vec<[f32; 4]>> {
        let mut cells = if self.snapshot_dirty {
            self.read_front()?
        } else {
            self.snapshot.clone()
        };
        for cell in &mut cells {
            cell[3] = (f64::from(cell[3]) + f64::from(self.config.surface_z)) as f32;
        }
        Ok(cells)
    }

    /// Independent displacement, vertical velocity, crest foam and bed offset.
    pub fn wave_state(&self) -> FluidResult<Vec<[f32; 4]>> {
        self.sheet.read(&self.ctx)
    }
    pub(crate) fn render_state(&self) -> FluidResult<Vec<[f32; 4]>> {
        let mut fields = self.read_state()?;
        fields.extend(self.wave_state()?);
        Ok(fields)
    }

    /// Extract a smooth displaced wave surface mesh with analytical normals and velocities.
    pub fn extract_mesh(&self) -> FluidResult<FluidMesh> {
        let state = self.render_state()?;
        Ok(self.config.surface(&state).mesh)
    }
}

impl ShallowWaterConfig {
    /// Keep the exact same displacement, normals and point attributes when
    /// loading the regular grid on a machine without a GPU.
    pub(crate) fn surface(&self, state: &[[f32; 4]]) -> Surface {
        self.decode_surface(state, self.staggered())
    }
    pub(crate) fn decode_surface(&self, state: &[[f32; 4]], staggered: bool) -> Surface {
        if self.capillary.is_some() || state.iter().any(|s| s[0] <= 1e-7) {
            let patch = crate::thin_film::ThinFilmConfig {
                origin: [
                    self.origin_xy[0],
                    self.origin_xy[1],
                    self.surface_z - self.base_depth_m,
                ],
                tangent_u: [1., 0., 0.],
                tangent_v: [0., 1., 0.],
                width_m: self.size_xy[0],
                height_m: self.size_xy[1],
                resolution: self.resolution,
                ..Default::default()
            };
            // Reuse the cut-cell wet contour for ordinary SW01 shores.
            // An empty sheet must not turn into a bed-sized foam plane.
            let mut expanded;
            let fields = if self.capillary.is_none() {
                expanded = state.to_vec();
                expanded.extend(
                    state
                        .iter()
                        .enumerate()
                        .map(|(i, _)| [0., 0., 0., self.bed.get(i).copied().unwrap_or(0.)]),
                );
                &expanded
            } else {
                state
            };
            let mut surface = crate::capillary::surface(
                &patch,
                fields,
                if self.capillary.is_none() { 1e-7 } else { 1e-5 },
                1.,
                Some((self.base_depth_m, staggered)),
            );
            if self.capillary.is_none() {
                surface.scalars.truncate(2);
            }
            return surface;
        }
        self.regular_grid(state)
    }

    /// Before v9 even a partially dry SW01 sample included every quad.
    /// Keep reconstructing those counts rather than bypassing validation.
    pub(crate) fn regular_grid(&self, state: &[[f32; 4]]) -> Surface {
        let started = Instant::now();
        let (dx, dy) = self.cell_size();
        let [nx, ny] = self.resolution.map(|n| n as usize);
        let mut heights = Vec::with_capacity(nx * ny);
        let mut foam = Vec::with_capacity(nx * ny);

        let eta = |x: isize, y: isize| -> f32 {
            let cx = x.clamp(0, nx as isize - 1) as usize;
            let cy = y.clamp(0, ny as isize - 1) as usize;
            let s = state[cx + cy * nx];
            s[0] + s[3]
        };

        let mut positions = Vec::with_capacity(nx * ny);
        let mut normals = Vec::with_capacity(nx * ny);
        let mut velocities = Vec::with_capacity(nx * ny);
        for y in 0..ny {
            let wy = self.origin_xy[1] + (y as f32 + 0.5) * dy;
            for x in 0..nx {
                let wx = self.origin_xy[0] + (x as f32 + 0.5) * dx;
                let s = state[x + y * nx];
                let z = s[0] + s[3];
                positions.push([wx, wy, z]);
                // Positive free-surface elevation relative to undisturbed
                // water. A crest 10% of the local rest depth is full white.
                let height = z - self.surface_z;
                heights.push(height);
                foam.push((height / (0.1 * self.base_depth_m.max(1e-6))).clamp(0.0, 1.0));

                let dz_dx = (eta(x as isize + 1, y as isize) - eta(x as isize - 1, y as isize))
                    / (2.0 * dx);
                let dz_dy = (eta(x as isize, y as isize + 1) - eta(x as isize, y as isize - 1))
                    / (2.0 * dy);
                let inv = (dz_dx * dz_dx + dz_dy * dz_dy + 1.0).sqrt().recip();
                normals.push([-dz_dx * inv, -dz_dy * inv, inv]);

                let inv_h = if s[0] > 1e-4 { 1.0 / s[0] } else { 0.0 };
                velocities.push([s[1] * inv_h, s[2] * inv_h, 0.0]);
            }
        }

        let mut indices = Vec::with_capacity((nx - 1) * (ny - 1) * 6);
        for y in 0..ny - 1 {
            for x in 0..nx - 1 {
                let v00 = (x + y * nx) as u32;
                let v10 = (x + 1 + y * nx) as u32;
                let v11 = (x + 1 + (y + 1) * nx) as u32;
                let v01 = (x + (y + 1) * nx) as u32;
                indices.extend_from_slice(&[v00, v10, v11, v00, v11, v01]);
            }
        }

        let mesh = FluidMesh {
            positions,
            normals,
            velocities,
            indices,
            active_cells: ((nx - 1) * (ny - 1)) as u32,
            vertex_overflow: false,
            triangle_overflow: false,
            extract_ms: started.elapsed().as_secs_f64() * 1000.0,
        };
        Surface {
            mesh,
            scalars: vec![("height", heights), ("foam", foam)],
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn heightfield_sub_ulp_rain_accumulates_without_full_kicks() {
        if !crate::gpu_context::gpu_available() {
            return;
        }
        let cfg = ShallowWaterConfig {
            resolution: [8; 2],
            size_xy: [0.08; 2],
            origin_xy: [0.; 2],
            base_depth_m: 0.5,
            surface_z: 0.5,
            capillary: Some(crate::capillary::CapillaryConfig {
                rain: Some(crate::capillary::Rain {
                    rate_mm_hr: 1.,
                    drop_radius_m: 1.,
                    seed: 8,
                    start_frame: 1,
                    end_frame: 24,
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut sw = ShallowWaterSolver::new(GpuContext::acquire().unwrap(), cfg).unwrap();
        for _ in 0..24 {
            sw.step_frame(1. / 24.).unwrap();
        }
        let mean = sw
            .read_state()
            .unwrap()
            .iter()
            .map(|s| f64::from(s[0]) - 0.5)
            .sum::<f64>()
            / 64.;
        assert!((mean - 1. / 3_600_000.).abs() < 3.1e-8, "rain {mean}");
        assert!(sw.wave_state().unwrap().iter().all(|w| w[1].abs() < 1e-6));
    }
    #[test]
    fn heightfield_emergent_high_lake_and_dry_impact() {
        if !crate::gpu_context::gpu_available() {
            return;
        }
        let ctx = GpuContext::acquire().unwrap();
        let mut cfg = street();
        cfg.surface_z = 4096.;
        cfg.base_depth_m = 0.0005;
        cfg.bed = (0..128 * 16)
            .map(|i| 0.0008 * (i as f32 * 0.133).sin())
            .collect();
        let mut lake = ShallowWaterSolver::new(ctx.clone(), cfg.clone()).unwrap();
        for _ in 0..24 {
            lake.step_frame(1. / 24.).unwrap();
        }
        for (s, z) in lake.read_state().unwrap().iter().zip(&cfg.bed) {
            if *z >= cfg.base_depth_m {
                assert_eq!(s[..3], [0.; 3]);
            } else {
                assert!(s[1].hypot(s[2]) < 1e-6 * s[0]);
            }
        }
        cfg.base_depth_m = 0.;
        cfg.bed.fill(0.);
        let mut sw = ShallowWaterSolver::new(ctx, cfg).unwrap();
        sw.apply_impact(0.2, 0.1, 0.25, 0.14, [0., 0.], 1.6);
        assert_eq!(sw.step_frame(1. / 24.).unwrap().total_volume_m3, 0.);
        assert!(sw.extract_mesh().unwrap().indices.is_empty());
    }

    #[test]
    fn heightfield_thin_grade_and_adaptive_deposition() {
        use crate::capillary::{CapillaryConfig, Drop};
        if !crate::gpu_context::gpu_available() {
            return;
        }
        let ctx = GpuContext::acquire().unwrap();
        for slope in [0.03f32, 0.30] {
            let mut axial = 0.;
            for diagonal in [false, true] {
                let mut cfg = street();
                cfg.manning_n = Some(0.);
                cfg.drag_rate = 0.;
                cfg.substeps_per_frame = 1;
                let (sx, sy) = if diagonal {
                    let g = slope * std::f32::consts::FRAC_1_SQRT_2;
                    (g, g)
                } else {
                    (slope, 0.)
                };
                cfg.bed = (0..128 * 16)
                    .map(|i| -0.02 * ((i % 128) as f32 * sx + (i / 128) as f32 * sy))
                    .collect();
                cfg.capillary = Some(CapillaryConfig {
                    local_depth_m: Some(0.0005),
                    ..Default::default()
                });
                let mut sw = ShallowWaterSolver::new(ctx.clone(), cfg).unwrap();
                sw.step_frame(0.001).unwrap();
                let s = sw.read_state().unwrap()[128 * 8 + 32];
                let ax = s[1] / s[0] / 0.001;
                let ay = s[2] / s[0] / 0.001;
                let horizontal = ax.hypot(ay);
                let tangent = horizontal.hypot(sx * ax + sy * ay);
                eprintln!("grade {slope} diagonal={diagonal}: xy={horizontal} tangent={tangent}");
                assert!((horizontal / (9.81 * slope / (1. + slope * slope)) - 1.).abs() < 0.001);
                assert!(
                    (tangent / (9.81 * slope / (1. + slope * slope).sqrt()) - 1.).abs() < 0.001
                );
                if diagonal {
                    assert!((horizontal - axial).abs() < 1e-4 && (ax - ay).abs() < 1e-4);
                } else {
                    axial = horizontal;
                }
            }
        }
        let mut cfg = street();
        cfg.bed.clear();
        cfg.substeps_per_frame = 1;
        cfg.capillary = Some(CapillaryConfig {
            local_depth_m: Some(0.),
            drops: vec![Drop {
                frame: 1,
                center: [1., 0.16],
                radius_m: 0.02,
                volume_ml: 500.,
                impulse_m_s: 0.,
            }],
            ..Default::default()
        });
        assert!(!cfg.staggered());
        let mut sw = ShallowWaterSolver::new(ctx, cfg).unwrap();
        for frame in 1..=4 {
            let stats = sw.step_frame(1. / 24.).unwrap();
            eprintln!("dry deposition {frame}: {stats:?}");
            assert!(stats.peak_cfl <= 0.34001 && stats.substeps > 1);
            assert!((stats.total_volume_m3 / 0.0005 - 1.).abs() < 1e-4);
        }
    }

    #[test]
    fn heightfield_one_face_may_spend_more_than_a_quarter() {
        if !crate::gpu_context::gpu_available() {
            return;
        }
        let mut cfg = street();
        cfg.bed.clear();
        cfg.base_depth_m = 0.001;
        cfg.drag_rate = 0.;
        cfg.substeps_per_frame = 1;
        let mut sw = ShallowWaterSolver::new(GpuContext::acquire().unwrap(), cfg).unwrap();
        let i = 128 * 8 + 64;
        for s in &mut sw.snapshot {
            s[0] = 0.;
        }
        sw.snapshot[i] = [0.001, 0.03, 0., 0.];
        sw.ctx
            .queue
            .write_buffer(&sw.state_a, 0, cast_slice(&sw.snapshot));
        let stats = sw.step_frame(0.334 * 0.02 / 30.).unwrap();
        assert_eq!(stats.substeps, 1);
        let cells = sw.read_state().unwrap();
        assert!(cells[i + 1][0] > 0.00033, "{}", cells[i + 1][0]);
        assert!((stats.total_volume_m3 / 4e-7 - 1.).abs() < 1e-5);
    }

    use super::*;
    #[test]
    fn contact_manning_mirrors_wet_dry_faces() {
        if !crate::gpu_context::gpu_available() {
            return;
        }
        let ctx = GpuContext::acquire().unwrap();
        // Nonzero transverse motion at the front distinguishes a face
        // interpolation from pairing a positive x and y discharge by index.
        let run = |reverse: bool| {
            let cfg = ShallowWaterConfig {
                resolution: [32, 16],
                size_xy: [0.32, 0.16],
                base_depth_m: 0.001,
                transport: Some(Transport::Contact),
                substeps_per_frame: 1,
                manning_n: Some(0.03),
                drag_rate: 0.,
                capillary: Some(crate::capillary::CapillaryConfig {
                    yield_pa: 0.,
                    ..Default::default()
                }),
                ..Default::default()
            };
            let mut sw = ShallowWaterSolver::new(ctx.clone(), cfg).unwrap();
            for (i, s) in sw.snapshot.iter_mut().enumerate() {
                if (i % 32 < 16) == reverse {
                    s[0] = 0.;
                } else {
                    s[2] = 0.0001;
                }
            }
            ctx.queue
                .write_buffer(&sw.state_a, 0, cast_slice(&sw.snapshot));
            sw.step_frame(0.01).unwrap();
            sw.read_state().unwrap()
        };
        let (a, b) = (run(false), run(true));
        assert!(a[8 * 32 + 15][1] > 0.);
        for y in 0..16 {
            for x in 0..32 {
                let i = y * 32 + x;
                let j = y * 32 + 31 - x;
                assert_eq!(a[i][0], b[j][0]);
                assert_eq!(a[i][2], b[j][2]);
                if x < 31 {
                    assert_eq!(a[i][1], -b[j - 1][1]);
                }
            }
        }
    }

    #[test]
    fn adaptive_blade_sweep_uses_the_live_bulk_clock() {
        use crate::capillary::{CapillaryConfig, Drop};
        if !crate::gpu_context::gpu_available() {
            return;
        }
        let ctx = GpuContext::acquire().unwrap();
        let blade=serde_json::from_value(serde_json::json!({
            "id":"blade","shape":{"Box":{"center":[0.16,0.16,0.01],"half_extents":[0.025,0.05,0.01]}},
            "keyframes":[{"frame":0},{"frame":1,"translation":[0.18,0,0]}],
            "linear_velocity":[0,0,0],"angular_velocity":[0,0,0],"sticky":false,"enabled":true
        })).unwrap();
        // The remote impact shrinks the actual dt below both nominal
        // intervals. Grouping those identical steps differently must not
        // change the blade path or the independently integrated ripples.
        let run = |batch| {
            let cfg = ShallowWaterConfig {
                resolution: [64, 32],
                origin_xy: [0.; 2],
                size_xy: [0.64, 0.32],
                base_depth_m: 0.001,
                surface_z: 0.001,
                substeps_per_frame: batch,
                capillary: Some(CapillaryConfig {
                    driver: Some("blade".into()),
                    yield_pa: 0.,
                    depth_m: 0.001,
                    sigma_n_m: 0.,
                    drops: vec![Drop {
                        frame: 1,
                        center: [0.54, 0.16],
                        radius_m: 0.02,
                        volume_ml: 1000.,
                        impulse_m_s: 0.,
                    }],
                    ..Default::default()
                }),
                ..Default::default()
            };
            let mut sw = ShallowWaterSolver::new(ctx.clone(), cfg).unwrap();
            let stats = sw
                .step_with_colliders(0.02, std::slice::from_ref(&blade))
                .unwrap();
            assert!(stats.substeps > batch + 2);
            let bulk = sw.read_state().unwrap();
            let waves = sw.wave_state().unwrap();
            assert!(bulk[16 * 64 + 32][1] > 0.);
            assert!(waves[16 * 64 + 32][0].abs() > 1e-7);
            (stats.substeps, bulk, waves)
        };
        let a = run(1);
        let b = run(2);
        assert_eq!(a.0, b.0);
        for (x, y) in a.1.iter().chain(&a.2).zip(b.1.iter().chain(&b.2)) {
            assert!(
                x.iter().zip(y).all(|(l, r)| (l - r).abs() < 1e-7),
                "{x:?} vs {y:?}"
            );
        }
    }

    fn street() -> ShallowWaterConfig {
        ShallowWaterConfig {
            resolution: [128, 16],
            size_xy: [2.56, 0.32],
            origin_xy: [0.; 2],
            bed: (0..128 * 16)
                .map(|i| {
                    let x = i % 128;
                    0.3 - 0.03 * 0.02 * x as f32 - if x >= 116 { 0.025 } else { 0. }
                })
                .collect(),
            base_depth_m: 0.008,
            surface_z: 0.008,
            sponge_border: false,
            drag_rate: 0.2,
            ..Default::default()
        }
    }

    #[test]
    fn heightfield_lake_and_gutter() {
        if !crate::gpu_context::gpu_available() {
            return;
        }
        let ctx = GpuContext::acquire().unwrap();
        eprintln!("heightfield adapter {:?}", ctx.summary);
        let mut cfg = street();
        cfg.bed = (0..128 * 16)
            .map(|i| 0.007 * (i as f32 * 0.57).sin())
            .collect();
        let mut lake = ShallowWaterSolver::new(ctx.clone(), cfg).unwrap();
        for _ in 0..48 {
            lake.step_frame(1. / 48.).unwrap();
        }
        let speed = lake
            .read_state()
            .unwrap()
            .iter()
            .map(|p| p[1].hypot(p[2]) / p[0])
            .fold(0., f32::max);
        eprintln!("lake peak velocity {speed} m/s");
        assert!(speed < 1e-6);
        let mut cfg = street();
        cfg.capillary = Some(crate::capillary::CapillaryConfig {
            depth_m: 0.008,
            pool: Some(crate::capillary::Pool {
                center: [1.28, 0.16],
                radii: [200., 200.],
            }),
            ..Default::default()
        });
        let mut sw = ShallowWaterSolver::new(ctx, cfg).unwrap();
        let initial = 0.008 * 2.56 * 0.32;
        let mut gutter = 0.;
        for _ in 0..48 {
            let stats = sw.step_frame(1. / 24.).unwrap();
            assert!((stats.total_volume_m3 / initial - 1.).abs() < 2e-5);
            let cells = sw.read_state().unwrap();
            assert!(cells.iter().all(|s| s[0] >= 0.));
            gutter = cells
                .iter()
                .enumerate()
                .filter(|(i, _)| i % 128 >= 116)
                .map(|(_, s)| s[0])
                .sum::<f32>()
                / (16. * 12.);
        }
        eprintln!("gutter depth {gutter} m");
        assert!(gutter > 0.016);
        assert!(sw.read_state().unwrap()[64][1] > 0.);
    }

    #[test]
    fn heightfield_rain_and_simultaneous_drops() {
        use crate::capillary::{CapillaryConfig, Drop, Rain};
        if !crate::gpu_context::gpu_available() {
            return;
        }
        let ctx = GpuContext::acquire().unwrap();
        let run = |seed| {
            let mut cfg = street();
            cfg.capillary = Some(CapillaryConfig {
                local_depth_m: Some(0.),
                drops: [0., 2.56]
                    .map(|x| Drop {
                        frame: 1,
                        center: [x, 0.16],
                        radius_m: 0.012,
                        impulse_m_s: -0.01,
                        volume_ml: 2.,
                    })
                    .to_vec(),
                rain: Some(Rain {
                    rate_mm_hr: 90.,
                    drop_radius_m: 0.001,
                    seed,
                    start_frame: 2,
                    end_frame: 3,
                }),
                ..Default::default()
            });
            let mut sw = ShallowWaterSolver::new(ctx.clone(), cfg).unwrap();
            for frame in 1..=4 {
                let stats = sw.step_frame(1. / 24.).unwrap();
                let expected =
                    4e-6 + 90. / 3_600_000. * 2.56 * 0.32 / 24. * f64::from((frame - 1).min(2));
                assert!(
                    (stats.total_volume_m3 / expected - 1.).abs() < 2e-5,
                    "{stats:?} vs {expected}"
                );
            }
            sw.read_state().unwrap()
        };
        let a = run(17);
        assert_eq!(a, run(17));
        assert_ne!(a, run(18));
    }

    #[test]
    fn blade_wake_is_independent_of_frame_grouping() {
        if !crate::gpu_context::gpu_available() {
            return;
        }
        let ctx = GpuContext::acquire().unwrap();
        // Identical trajectory and physical substep, two output cadences.
        // Frame-wise impulse stamping leaves different ridge spacing here.
        let run = |rate: u32| {
            let mut sw = ShallowWaterSolver::new(
                ctx.clone(),
                ShallowWaterConfig {
                    resolution: [96; 2],
                    origin_xy: [-0.048; 2],
                    size_xy: [0.096; 2],
                    surface_z: 0.0032,
                    base_depth_m: 0.0032,
                    substeps_per_frame: 12 / rate,
                    capillary: Some(crate::capillary::CapillaryConfig {
                        driver: Some("blade".into()),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            )
            .unwrap();
            let blade = serde_json::from_value(serde_json::json!({
                "id":"blade", "shape":{"Box":{
                    "center":[-0.016,0,0.011], "half_extents":[0.003,0.025,0.01]
                }},
                "keyframes":[{"frame":rate},{"frame":9*rate,"translation":[0.032,0,0]}],
                "linear_velocity":[0,0,0], "angular_velocity":[0,0,0], "sticky":false, "enabled":true
            })).unwrap();
            for _ in 0..9 * rate {
                sw.step_with_colliders(1. / (128 * rate) as f32, std::slice::from_ref(&blade))
                    .unwrap();
            }
            sw.wave_state().unwrap()
        };
        let (a, b) = (run(1), run(2));
        let peak = a.iter().map(|w| w[0].abs()).fold(0., f32::max);
        assert!(peak > 1e-5);
        assert!(
            a.iter()
                .zip(b)
                .all(|(x, y)| (x[0] - y[0]).abs() < 0.001 * peak)
        );
    }

    #[test]
    fn default_shallow_water_presets_validate() {
        assert!(ShallowWaterConfig::lake_splash().validate().is_ok());
        assert!(ShallowWaterConfig::swamp_plunge().validate().is_ok());
    }
}
