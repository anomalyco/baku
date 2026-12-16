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
    impact_pos: [f32; 4],
    impact_mom: [f32; 4],
}

const _: () = assert!(size_of::<GpuShallowWaterParams>() == 80);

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
        if let Some(c) = &self.capillary {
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

    fn staggered(&self) -> bool {
        self.capillary.as_ref().is_some_and(|c| {
            c.driver.is_some() || c.grout.is_some() || (c.bed.is_empty() && self.bed.is_empty())
        })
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
}

/// GPU 2D shallow-water wave & wake solver.
pub struct ShallowWaterSolver {
    sheet: crate::capillary::Sheet,
    predict: wgpu::ComputePipeline,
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
    impact_pipe: wgpu::ComputePipeline,
    front_is_a: bool,
    signal_speed: f32,
    // The CFL readback already contains the exact frame requested by
    // texture and mesh exporters. Any GPU mutation invalidates it.
    snapshot: Option<Vec<[f32; 4]>>,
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
        let sheet = crate::capillary::Sheet::new(
            &ctx,
            config.capillary.as_ref(),
            grid,
            [&state_a, &state_b],
        )?;
        let flux = make(
            "shallow-film discharge",
            if config.staggered() { bytes / 2 } else { 16 },
            storage,
        );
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
            init_state.push([h, 0., 0., z + bathy]);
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
        let step_pipe = make_pipe("sw_step_flux");
        let predict = make_pipe("sw_predict_film");
        let integrate = make_pipe("sw_integrate_film");
        let impact_pipe = make_pipe("sw_apply_impact");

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
                ],
            })
        };
        let bg_ab = make_bg(&state_a, &state_b);
        let bg_ba = make_bg(&state_b, &state_a);

        Ok(Self {
            signal_speed: (config.gravity * deepest).sqrt(),
            snapshot: None,
            sheet,
            predict,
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
            impact_pipe,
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
        let (dx, dy) = self.config.cell_size();
        self.snapshot = None;
        let c = (self.config.gravity * (self.config.base_depth_m + depth_delta_m.abs())).sqrt();
        self.signal_speed = self
            .signal_speed
            .max(c + wake_vel_xy[0].hypot(wake_vel_xy[1]) + radial_speed.abs());
        let params = GpuShallowWaterParams {
            dims: [self.nx, self.ny, u32::from(self.config.sponge_border), 0],
            origin_dx_dy: [self.config.origin_xy[0], self.config.origin_xy[1], dx, dy],
            phys: [
                self.config.gravity,
                0.0,
                self.config.drag_rate,
                self.config.sponge_strength,
            ],
            impact_pos: [world_x, world_y, radius_m.max(dx), depth_delta_m],
            impact_mom: [wake_vel_xy[0], wake_vel_xy[1], radial_speed, 1.0],
        };
        self.ctx
            .queue
            .write_buffer(&self.params_buf, 0, bytes_of(&params));

        let wg = self.total_cells.div_ceil(WORKGROUP_SIZE).max(1);
        let bg = if self.front_is_a {
            &self.bg_ab
        } else {
            &self.bg_ba
        };
        let mut enc = self.ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.impact_pipe);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(wg, 1, 1);
        }
        self.ctx.queue.submit(Some(enc.finish()));
    }

    /// Advance the shallow-water surface by `frame_dt`.
    pub fn step_frame(&mut self, frame_dt: f32) -> FluidResult<ShallowWaterStats> {
        self.step_with_colliders(frame_dt, &[])
    }

    pub(crate) fn step_with_colliders(
        &mut self,
        frame_dt: f32,
        colliders: &[crate::collider::Collider],
    ) -> FluidResult<ShallowWaterStats> {
        let started = Instant::now();
        // A 512² lake needs shorter Rusanov steps than the previous
        // 128² default. Include the impact speed on the very first step
        // and update the CFL bound in the existing statistics readback.
        let (dx, dy) = self.config.cell_size();
        let needed = (frame_dt * self.signal_speed / (0.34 * dx.min(dy))).ceil() as u32;
        if !frame_dt.is_finite() || frame_dt <= 0. || needed > 256 {
            return Err(FluidError::InvalidConfig(
                "shallow-water CFL: use a finite positive step, higher fps or larger cells".into(),
            ));
        }
        let substeps = self.config.substeps_per_frame.max(needed);
        let dt = frame_dt / substeps as f32;
        self.sheet.prepare(
            &self.ctx,
            self.config.capillary.as_ref(),
            frame_dt,
            substeps,
            colliders,
        )?;

        let params = GpuShallowWaterParams {
            dims: [self.nx, self.ny, u32::from(self.config.sponge_border), 0],
            origin_dx_dy: [self.config.origin_xy[0], self.config.origin_xy[1], dx, dy],
            phys: [
                self.config.gravity,
                dt,
                self.config.drag_rate,
                self.config.sponge_strength,
            ],
            impact_pos: self.config.capillary.as_ref().map_or([0.; 4], |cap| {
                [
                    cap.yield_pa / cap.density_kg_m3,
                    self.config.surface_z - self.config.base_depth_m,
                    cap.viscosity / cap.density_kg_m3,
                    0.,
                ]
            }),
            impact_mom: {
                let terrain = !self.config.bed.is_empty()
                    || self
                        .config
                        .capillary
                        .as_ref()
                        .is_some_and(|c| !c.bed.is_empty());
                let n = self
                    .config
                    .manning_n
                    .unwrap_or(if terrain { 0.013 } else { 0. });
                [self.config.gravity * n * n, 0., 0., 0.]
            },
        };
        self.ctx
            .queue
            .write_buffer(&self.params_buf, 0, bytes_of(&params));

        let wg = self.total_cells.div_ceil(WORKGROUP_SIZE).max(1);
        let mut enc = self.ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for step in 0..substeps {
                self.sheet.drive(&mut pass, self.front_is_a, wg, step);
                let bg = if self.front_is_a {
                    &self.bg_ab
                } else {
                    &self.bg_ba
                };
                if self.config.staggered() {
                    pass.set_pipeline(&self.predict);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(wg, 1, 1);
                    pass.set_pipeline(&self.integrate);
                } else {
                    pass.set_pipeline(&self.step_pipe);
                    pass.set_bind_group(0, bg, &[]);
                }
                pass.dispatch_workgroups(wg, 1, 1);
                self.front_is_a = !self.front_is_a;
                self.sheet.advance(&mut pass, self.front_is_a, wg, step);
            }
        }
        self.ctx.queue.submit(Some(enc.finish()));

        self.snapshot = None;
        let state = self.read_state()?;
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
                let u = if self.config.staggered() {
                    0.
                } else {
                    s[1].abs().max(s[2].abs()) / s[0]
                };
                self.signal_speed = self
                    .signal_speed
                    .max(u + (self.config.gravity * s[0]).sqrt());
            }
            total_vol += f64::from(s[0].max(0.0)) * area;
            if s[0] > 1e-6 {
                max_amp = max_amp.max((s[0] + s[3] - self.config.surface_z).abs());
            }
        }

        self.snapshot = Some(state);
        Ok(ShallowWaterStats {
            total_volume_m3: total_vol,
            max_wave_amplitude_m: max_amp,
            step_ms: started.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub fn read_state(&self) -> FluidResult<Vec<[f32; 4]>> {
        if let Some(state) = &self.snapshot {
            return Ok(state.clone());
        }
        let front = if self.front_is_a {
            &self.state_a
        } else {
            &self.state_b
        };
        self.ctx
            .read_buffer_typed::<[f32; 4]>(front, self.total_cells as usize)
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
        let started = Instant::now();
        let (dx, dy) = self.cell_size();
        let [nx, ny] = self.resolution.map(|n| n as usize);
        if self.capillary.is_some() {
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
            return crate::capillary::surface(
                &patch,
                state,
                1e-5,
                1.,
                Some((self.base_depth_m, self.staggered())),
            );
        }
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
    use super::*;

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
