//! Optional, zero-overhead two-way GPU coupling between `ba-fluid-gpu` (liquid)
//! and `ba-snow-gpu` (snow), with physical thermal phase-change melting (334 kJ/kg
//! latent heat), downslope liquid cooling, porous slush sinking, and localized
//! capillary staining.
//!
//! When coupling is not enabled, nothing in this module is allocated, compiled,
//! or dispatched (`0%` overhead for snow-only or liquid-only scenes).

use std::sync::Arc;

use ba_fluid_gpu::{
    DynamicSolidBuffers, LiquidCouplingView, LiquidPreset, materials::BeerLambertLiquidShader,
    session::FluidSession,
};
use bytemuck::{Pod, Zeroable};
use wgpu::{Buffer, BufferUsages as Usage};

use crate::{
    SnowError, SnowResult, SnowSession, SnowSolver, SnowStats,
    gpu::{
        Access::{Read as R, Uniform as U, Write as W},
        Kernel, shader, storage,
    },
    solver::{COLLIDER, COMMON, Slot},
};

pub(crate) const COUPLE_WGSL: &str = include_str!("../shaders/couple.wgsl");
pub(crate) const COUPLE_STEP_WGSL: &str = include_str!("../shaders/couple_step.wgsl");
pub(crate) const COUPLE_MESH_WGSL: &str = include_str!("../shaders/couple_mesh.wgsl");

/// Sentinel `liquid_temp_c` value meaning auto-derive temperature from the liquid preset.
pub const AUTO_LIQUID_TEMP_C: f32 = -1000.0;

/// Parameters controlling optional two-way GPU coupling between a liquid
/// solver (`ba-fluid-gpu`) and a snow solver (`ba-snow-gpu`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SnowLiquidCoupling {
    /// Master enable switch. When `false`, zero coupling buffers or dispatches run.
    pub enabled: bool,
    /// Drag & momentum transfer multiplier from liquid into snow (default `1.0`).
    pub momentum_transfer: f32,
    /// Wetness soaking rate `[1/s]` on liquid contact (default `3.5`).
    pub wet_rate: f32,
    /// Thermal phase-change melt multiplier calibrated to ice latent heat `334 kJ/kg` (default `1.0`).
    pub melt_rate: f32,
    /// Porous Darcy/Forchheimer drag `[1/s]` exerted by loose snow fringe & slush on liquid (default `12.0`).
    pub porosity_drag: f32,
    /// Pigment stain absorption rate `[1/s]` into contacted snow (default `9.0`).
    pub stain_absorption: f32,
    /// Tight localized capillary wicking diffusivity across 1-2 adjacent snow cells (default `0.18`).
    pub stain_wicking: f32,
    /// Linear RGB stain color deposited by the liquid.
    /// When `stain_color[0] < 0.0` (default), the stain color is auto-derived
    /// from the liquid's preset or Beer-Lambert optical shader.
    pub stain_color: [f32; 3],
    /// Minimum snow solid fraction in `(0, 1)` acting as a solid barrier to liquid (default `0.48`).
    pub solid_threshold: f32,
    /// Initial liquid temperature in degrees Celsius.
    /// Values `<= -273.15` (default `-1000.0`) auto-derive from the liquid preset
    /// (`37.0 C` for `ArterialBlood`/`ThickBlood`, `10.0 C` for `Water`).
    pub liquid_temp_c: f32,
    /// Initial snowpack temperature in degrees Celsius (default `-4.0 C`).
    pub snow_temp_c: f32,
    /// Convective thermal conductance scale (default `1.0`).
    pub thermal_conductance: f32,
}

impl Default for SnowLiquidCoupling {
    fn default() -> Self {
        Self {
            enabled: true,
            momentum_transfer: 1.0,
            wet_rate: 3.5,
            melt_rate: 1.0,
            porosity_drag: 12.0,
            stain_absorption: 9.0,
            stain_wicking: 0.18,
            stain_color: [-1.0, 0.0, 0.0],
            solid_threshold: 0.48,
            liquid_temp_c: AUTO_LIQUID_TEMP_C,
            snow_temp_c: -4.0,
            thermal_conductance: 1.0,
        }
    }
}

impl SnowLiquidCoupling {
    /// Coupling explicitly disabled (`0%` overhead).
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            ..Self::default()
        }
    }

    pub fn validate(&self) -> SnowResult<()> {
        let non_neg = [
            ("momentum_transfer", self.momentum_transfer),
            ("wet_rate", self.wet_rate),
            ("melt_rate", self.melt_rate),
            ("porosity_drag", self.porosity_drag),
            ("stain_absorption", self.stain_absorption),
            ("stain_wicking", self.stain_wicking),
            ("thermal_conductance", self.thermal_conductance),
        ];
        for (name, v) in non_neg {
            if !v.is_finite() || v < 0.0 {
                return Err(SnowError::InvalidConfig(format!(
                    "coupling.{name} must be finite and >= 0, got {v}"
                )));
            }
        }
        if !self.solid_threshold.is_finite() || !(0.05..=0.95).contains(&self.solid_threshold) {
            return Err(SnowError::InvalidConfig(format!(
                "coupling.solid_threshold must be in [0.05, 0.95], got {}",
                self.solid_threshold
            )));
        }
        if !self.liquid_temp_c.is_finite() || !self.snow_temp_c.is_finite() {
            return Err(SnowError::InvalidConfig(
                "coupling temperatures must be finite".into(),
            ));
        }
        if self.snow_temp_c < -273.15 || self.snow_temp_c > 0.0 {
            return Err(SnowError::InvalidConfig(format!(
                "coupling.snow_temp_c must be in [-273.15, 0.0], got {}",
                self.snow_temp_c
            )));
        }
        if self.stain_color[0] >= 0.0 {
            for (i, c) in self.stain_color.iter().enumerate() {
                if !c.is_finite() || !(0.0..=1.0).contains(c) {
                    return Err(SnowError::InvalidConfig(format!(
                        "coupling.stain_color[{i}] must be in [0, 1], got {c}"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Returns explicit `stain_color` if configured, otherwise uses `fallback`.
    #[must_use]
    pub fn resolved_stain_color(&self, fallback: [f32; 3]) -> [f32; 3] {
        if self.stain_color[0] >= 0.0 {
            self.stain_color
        } else {
            fallback
        }
    }

    /// Returns explicit `liquid_temp_c` if above absolute zero, otherwise `fallback`.
    #[must_use]
    pub fn resolved_liquid_temp_c(&self, fallback: f32) -> f32 {
        if self.liquid_temp_c > -273.15 {
            self.liquid_temp_c
        } else {
            fallback
        }
    }
}

/// Computes the world-space intersection of two axis-aligned bounding boxes, or
/// `None` if they do not overlap with positive volume.
#[must_use]
pub fn overlap_bounds(
    a_min: [f32; 3],
    a_max: [f32; 3],
    b_min: [f32; 3],
    b_max: [f32; 3],
) -> Option<([f32; 3], [f32; 3])> {
    let min = [
        a_min[0].max(b_min[0]),
        a_min[1].max(b_min[1]),
        a_min[2].max(b_min[2]),
    ];
    let max = [
        a_max[0].min(b_max[0]),
        a_max[1].min(b_max[1]),
        a_max[2].min(b_max[2]),
    ];
    if min[0] < max[0] && min[1] < max[1] && min[2] < max[2] {
        Some((min, max))
    } else {
        None
    }
}

/// Derives a physically realistic default liquid temperature (Celsius) from a liquid preset.
#[must_use]
pub fn derive_liquid_temp_c(preset: LiquidPreset) -> f32 {
    match preset {
        LiquidPreset::ArterialBlood | LiquidPreset::ThickBlood => 37.0,
        LiquidPreset::Water => 10.0,
        LiquidPreset::Honey
        | LiquidPreset::Oil
        | LiquidPreset::Milk
        | LiquidPreset::Slime
        | LiquidPreset::Ooze
        | LiquidPreset::Mercury
        | LiquidPreset::Custom => 22.0,
    }
}

/// Derives a physically plausible linear RGB snow-stain pigment from a liquid
/// preset and optional custom Beer-Lambert shader.
#[must_use]
pub fn derive_stain_color(
    preset: LiquidPreset,
    optics: Option<&BeerLambertLiquidShader>,
) -> [f32; 3] {
    if let Some(sh) = optics {
        let t = sh.transmittance(0.015);
        let base = sh.base_color;
        let is_clear_water =
            t[0] > 0.85 && t[1] > 0.85 && t[2] > 0.85 && base[0] > 0.85 && base[1] > 0.85;
        if is_clear_water {
            return [0.76, 0.84, 0.92];
        }
        let mut out = [0.0f32; 3];
        for c in 0..3 {
            out[c] = (t[c] * 0.55 + base[c] * 0.45).clamp(0.005, 0.98);
        }
        return out;
    }
    match preset {
        LiquidPreset::ArterialBlood => [0.38, 0.011, 0.013],
        LiquidPreset::ThickBlood => [0.22, 0.006, 0.008],
        LiquidPreset::Water => [0.76, 0.84, 0.92],
        LiquidPreset::Honey => [0.72, 0.38, 0.04],
        LiquidPreset::Oil => [0.06, 0.05, 0.04],
        LiquidPreset::Milk => [0.95, 0.94, 0.90],
        LiquidPreset::Slime => [0.18, 0.62, 0.14],
        LiquidPreset::Ooze => [0.14, 0.34, 0.08],
        LiquidPreset::Mercury => [0.62, 0.65, 0.70],
        LiquidPreset::Custom => [0.76, 0.84, 0.92],
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CoupleParamsUniform {
    liq_dims: [u32; 4],
    liq_min_dx: [f32; 4],
    liq_max_rho: [f32; 4],
    overlap_min: [u32; 4],
    overlap_size: [u32; 4],
    rates: [f32; 4],
    stain_cfg: [f32; 4],
    extra: [f32; 4],
    thermal: [f32; 4],
}

/// Lazily allocated GPU state owned by [`SnowSolver`] ONLY when coupling is enabled.
pub(crate) struct CouplingGpu {
    pub params: Buffer,
    pub snow_frac: Option<Buffer>,
    pub liq_temp: Option<Buffer>,
    pub overlap_cap: u32,
    pub last_overlap_min: [u32; 3],
    pub last_overlap_size: [u32; 3],
    pub move_wet_layout: Kernel,
    pub move_wet_full: Kernel,
    pub snow_to_liquid_splat: Kernel,
    pub snow_to_liquid_sdf: Kernel,
    pub update_liquid_temp: Kernel,
    pub wake_from_liquid: Kernel,
    pub liquid_to_snow_particles: Kernel,
    pub liquid_to_snow_grid: Kernel,
    pub wick_stain: Kernel,
    pub advance_coupled: Kernel,
    pub emit_vertices_coupled: Kernel,
}

impl CouplingGpu {
    pub(crate) fn new(
        ctx: &ba_fluid_gpu::gpu_context::GpuContext,
        substep_layout: &wgpu::BindGroupLayout,
    ) -> SnowResult<Self> {
        let params = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("snow couple params"),
            size: size_of::<CoupleParamsUniform>() as u64,
            usage: Usage::UNIFORM | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        let couple_mod = shader(ctx, "snow couple", &[COMMON, COUPLE_WGSL].concat());
        let step_mod = shader(
            ctx,
            "snow couple step",
            &[
                COMMON,
                include_str!("../shaders/snow.wgsl"),
                COUPLE_STEP_WGSL,
                COLLIDER,
            ]
            .concat(),
        );
        let mesh_mod = shader(ctx, "snow couple mesh", &[COMMON, COUPLE_MESH_WGSL].concat());

        let move_wet_layout = Kernel::new(
            ctx,
            &couple_mod,
            "move_wet_layout",
            &[(0, R), (1, W), (2, R), (3, R), (4, R), (5, R)],
            None,
        );
        let move_wet_full = Kernel::new(
            ctx,
            &couple_mod,
            "move_wet_full",
            &[(0, R), (1, W), (2, R), (3, R), (5, R)],
            None,
        );
        let snow_to_liquid_splat = Kernel::new(
            ctx,
            &couple_mod,
            "snow_to_liquid_splat",
            &[
                (0, R),
                (6, U),
                (7, U),
                (8, R),
                (9, R),
                (10, R),
                (11, R),
                (12, R),
                (13, W),
                (15, W),
                (16, W),
                (26, W),
            ],
            None,
        );
        let snow_to_liquid_sdf = Kernel::new(
            ctx,
            &couple_mod,
            "snow_to_liquid_sdf",
            &[(7, U), (13, W), (14, W)],
            None,
        );
        let update_liquid_temp = Kernel::new(
            ctx,
            &couple_mod,
            "update_liquid_temp",
            &[(7, U), (13, W), (17, R), (18, R), (26, W)],
            None,
        );
        let wake_from_liquid = Kernel::new(
            ctx,
            &couple_mod,
            "wake_from_liquid",
            &[(3, R), (6, U), (7, U), (17, R), (19, R), (20, W)],
            None,
        );
        let liquid_to_snow_particles = Kernel::new(
            ctx,
            &couple_mod,
            "liquid_to_snow_particles",
            &[
                (1, W),
                (3, R),
                (6, U),
                (7, U),
                (8, R),
                (10, R),
                (17, R),
                (18, R),
                (21, W),
                (22, W),
                (23, R),
                (26, W),
            ],
            None,
        );
        let liquid_to_snow_grid = Kernel::new(
            ctx,
            &couple_mod,
            "liquid_to_snow_grid",
            &[(6, U), (7, U), (17, R), (18, R), (24, R), (25, W), (26, W)],
            None,
        );
        let wick_stain = Kernel::new(
            ctx,
            &couple_mod,
            "wick_stain",
            &[
                (0, R),
                (1, W),
                (3, R),
                (6, U),
                (7, U),
                (8, R),
                (11, R),
                (12, R),
            ],
            None,
        );
        let advance_coupled = Kernel::new(
            ctx,
            &step_mod,
            "advance_coupled",
            &[
                (0, U),
                (1, R),
                (2, W),
                (3, W),
                (4, W),
                (5, R),
                (6, R),
                (7, R),
                (8, R),
                (9, W),
                (10, R),
                (11, R),
                (12, R),
                (13, R),
                (14, W),
                (16, R),
            ],
            Some(substep_layout),
        );
        let emit_vertices_coupled = Kernel::new(
            ctx,
            &mesh_mod,
            "emit_vertices_coupled",
            &[
                (0, U),
                (1, R),
                (2, R),
                (3, R),
                (4, R),
                (5, R),
                (6, R),
                (7, W),
                (8, W),
                (10, W),
                (11, W),
                (12, W),
                (13, W),
                (17, R),
                (19, R),
            ],
            None,
        );

        Ok(Self {
            params,
            snow_frac: None,
            liq_temp: None,
            overlap_cap: 0,
            last_overlap_min: [0; 3],
            last_overlap_size: [0; 3],
            move_wet_layout,
            move_wet_full,
            snow_to_liquid_splat,
            snow_to_liquid_sdf,
            update_liquid_temp,
            wake_from_liquid,
            liquid_to_snow_particles,
            liquid_to_snow_grid,
            wick_stain,
            advance_coupled,
            emit_vertices_coupled,
        })
    }

    pub(crate) fn ensure_overlap_buffers(
        &mut self,
        ctx: &ba_fluid_gpu::gpu_context::GpuContext,
        cells: u32,
    ) -> SnowResult<()> {
        let want = cells.max(1);
        if self.snow_frac.is_none() || self.liq_temp.is_none() || self.overlap_cap < want {
            let cap = want.max(self.overlap_cap);
            self.snow_frac = Some(storage(
                ctx,
                "snow couple frac",
                u64::from(cap) * 4,
                Usage::empty(),
            )?);
            let temp_buf = storage(ctx, "snow couple liq temp", u64::from(cap) * 4, Usage::empty())?;
            // Initialize liquid temperature sentinel to -100 C (empty cell).
            let init_temp = vec![-100.0f32; cap as usize];
            ctx.queue
                .write_buffer(&temp_buf, 0, bytemuck::cast_slice(&init_temp));
            self.liq_temp = Some(temp_buf);
            self.overlap_cap = cap;
        }
        Ok(())
    }
}

fn flat_groups_64(total: u32) -> (u32, u32, u32) {
    let groups = total.div_ceil(64).max(1);
    const MAX_X: u32 = 65_535;
    if groups <= MAX_X {
        (groups, 1, 1)
    } else {
        let y = groups.div_ceil(MAX_X);
        let x = groups.div_ceil(y);
        (x, y, 1)
    }
}

fn thermal_uniform(cfg: &SnowLiquidCoupling) -> [f32; 4] {
    let t_liq = cfg.resolved_liquid_temp_c(37.0);
    let t_snow = cfg.snow_temp_c;
    // Specific energy ratio relative to latent heat of fusion (334 kJ/kg):
    // colder snow requires extra sensible heat (2.1 kJ/(kg*K)) before melting.
    let energy_ratio = 334.0 / (334.0 + 2.1 * (-t_snow).max(0.0));
    [t_liq, t_snow, cfg.thermal_conductance, energy_ratio]
}

impl SnowSolver {
    /// Returns `true` if GPU snow-liquid coupling state has been activated on
    /// this solver.
    #[must_use]
    pub fn is_coupled(&self) -> bool {
        self.coupling.is_some()
    }

    /// Lazily allocates per-particle wetness/stain/melt buffers and compiles
    /// coupled GPU kernels. Safe to call multiple times (idempotent).
    pub fn enable_coupling(&mut self) -> SnowResult<()> {
        if self.coupling.is_some() {
            return Ok(());
        }
        let gpu = CouplingGpu::new(&self.ctx, &self.substeps_layout)?;
        let cap = self.particle_capacity.max(1);
        let bytes = u64::from(cap) * 16;
        self.put(Slot::WetStain(0), "snow wet stain", bytes, Usage::empty())?;
        self.put(Slot::WetStain(1), "snow wet stain", bytes, Usage::empty())?;
        if self.particles > 0 {
            let b = self.ctx.read_buffer_typed::<[f32; 4]>(
                &self.buffers[&Slot::StrainB(self.particle_side)],
                self.particles as usize,
            )?;
            let mut init = Vec::with_capacity(self.particles as usize);
            for sb in &b {
                let mat_idx = (sb[3].to_bits() & 255) as usize;
                let wet = self
                    .config
                    .materials
                    .get(mat_idx)
                    .map_or(0.0, |m| m.wetness);
                init.push([wet, 0.0, 0.0, 0.0]);
            }
            self.ctx.queue.write_buffer(
                &self.buffers[&Slot::WetStain(self.particle_side)],
                0,
                bytemuck::cast_slice(&init),
            );
        }
        self.coupling = Some(gpu);
        Ok(())
    }

    /// Reads per-particle `[wetness, stain_amount, stain_r, stain_g, stain_b]`
    /// back for diagnostics and tests. Empty if coupling is not enabled.
    pub fn read_wet_stain(&self) -> SnowResult<Vec<[f32; 5]>> {
        if self.coupling.is_none() || self.particles == 0 {
            return Ok(Vec::new());
        }
        let raw = self.ctx.read_buffer_typed::<[f32; 4]>(
            &self.buffers[&Slot::WetStain(self.particle_side)],
            self.particles as usize,
        )?;
        let unpack_2x16 = |bits: u32| -> (f32, f32) {
            let lo = (bits & 0xffff) as f32 / 65535.0;
            let hi = ((bits >> 16) & 0xffff) as f32 / 65535.0;
            (lo, hi)
        };
        Ok(raw
            .into_iter()
            .map(|v| {
                let (r, g) = unpack_2x16(v[2].to_bits());
                let (b, _) = unpack_2x16(v[3].to_bits());
                [v[0], v[1], r, g, b]
            })
            .collect())
    }

    /// Reads per-particle `[wetness, stain_amount, melt_progress]` back for thermal
    /// verification tests. Empty if coupling is not enabled.
    pub fn read_thermal_state(&self) -> SnowResult<Vec<[f32; 3]>> {
        if self.coupling.is_none() || self.particles == 0 {
            return Ok(Vec::new());
        }
        let raw = self.ctx.read_buffer_typed::<[f32; 4]>(
            &self.buffers[&Slot::WetStain(self.particle_side)],
            self.particles as usize,
        )?;
        Ok(raw
            .into_iter()
            .map(|v| {
                let melt = ((v[3].to_bits() >> 16) & 0xffff) as f32 / 65535.0;
                [v[0], v[1], melt]
            })
            .collect())
    }

    /// **Snow → Liquid (GPU):** rasterizes the current live snowpack (effective
    /// solid fraction accounting for melted voids, velocity, outward normal SDF,
    /// and porous slush drag) directly into `ba-fluid-gpu`'s dynamic solid buffers.
    pub fn rasterize_to_liquid(
        &mut self,
        target: &DynamicSolidBuffers<'_>,
        cfg: &SnowLiquidCoupling,
    ) -> SnowResult<()> {
        cfg.validate()?;
        if !cfg.enabled || self.particles == 0 {
            return Ok(());
        }
        if !Arc::ptr_eq(&self.ctx, target.ctx) {
            return Err(SnowError::InvalidConfig(
                "coupled snow and liquid solvers must share the same GpuContext".into(),
            ));
        }
        self.enable_coupling()?;
        if !self.sorted {
            self.sort_all()?;
        }
        let total = target.overlap_size[0]
            .saturating_mul(target.overlap_size[1])
            .saturating_mul(target.overlap_size[2]);
        if total == 0 {
            return Ok(());
        }

        let now_u = self.uniform(self.frame().max(1), 1.0);
        self.ctx
            .queue
            .write_buffer(&self.buffers[&Slot::Now], 0, bytemuck::bytes_of(&now_u));

        let stain = cfg.resolved_stain_color([0.38, 0.011, 0.013]);
        let cp = CoupleParamsUniform {
            liq_dims: [target.dims[0], target.dims[1], target.dims[2], 1 | 4],
            liq_min_dx: [
                target.domain_min[0],
                target.domain_min[1],
                target.domain_min[2],
                target.dx,
            ],
            liq_max_rho: [
                target.domain_max[0],
                target.domain_max[1],
                target.domain_max[2],
                1000.0,
            ],
            overlap_min: [
                target.overlap_min[0],
                target.overlap_min[1],
                target.overlap_min[2],
                self.particles,
            ],
            overlap_size: [
                target.overlap_size[0],
                target.overlap_size[1],
                target.overlap_size[2],
                self.stats.blocks,
            ],
            rates: [
                cfg.momentum_transfer,
                cfg.wet_rate,
                cfg.melt_rate,
                cfg.porosity_drag,
            ],
            stain_cfg: [stain[0], stain[1], stain[2], cfg.stain_absorption],
            extra: [
                cfg.stain_wicking,
                cfg.solid_threshold,
                self.dt(),
                1.0 / self.config.fps,
            ],
            thermal: thermal_uniform(cfg),
        };

        let p = self.particle_side;
        let ctx = &self.ctx;
        let gpu = self.coupling.as_mut().expect("coupling enabled");
        gpu.last_overlap_min = target.overlap_min;
        gpu.last_overlap_size = target.overlap_size;
        ctx.queue
            .write_buffer(&gpu.params, 0, bytemuck::bytes_of(&cp));
        gpu.ensure_overlap_buffers(ctx, total)?;
        let snow_frac = gpu.snow_frac.as_ref().expect("snow_frac");
        let liq_temp = gpu.liq_temp.as_ref().expect("liq_temp");

        let splat_bind = gpu.snow_to_liquid_splat.bind(
            ctx,
            &[
                (0, &self.buffers[&Slot::WetStain(p)]),
                (6, &self.buffers[&Slot::Now]),
                (7, &gpu.params),
                (8, &self.buffers[&Slot::Place(p)]),
                (9, &self.buffers[&Slot::StrainB(p)]),
                (10, &self.buffers[&Slot::Motion(p)]),
                (11, &self.buffers[&Slot::FullPages]),
                (12, &self.buffers[&Slot::Cells]),
                (13, snow_frac),
                (15, target.obs_vel),
                (16, target.porosity),
                (26, liq_temp),
            ],
        );
        let sdf_bind = gpu.snow_to_liquid_sdf.bind(
            ctx,
            &[(7, &gpu.params), (13, snow_frac), (14, target.obs_sdf)],
        );

        let (gx, gy, gz) = flat_groups_64(total);
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("snow-to-liquid"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&gpu.snow_to_liquid_splat.pipeline);
            pass.set_bind_group(0, &splat_bind, &[]);
            pass.dispatch_workgroups(gx, gy, gz);
            pass.set_pipeline(&gpu.snow_to_liquid_sdf.pipeline);
            pass.set_bind_group(0, &sdf_bind, &[]);
            pass.dispatch_workgroups(gx, gy, gz);
        }
        ctx.queue.submit([encoder.finish()]);
        Ok(())
    }

    /// **Liquid → Snow (GPU):** advances snow by one frame while reading live
    /// liquid velocity, occupancy, and cooled temperature directly on GPU —
    /// waking snow, transferring momentum & thermal phase-change melt energy,
    /// removing melted ice mass (`DEAD`), softening slush, staining, and tight
    /// localized wicking.
    pub fn step_frame_coupled(
        &mut self,
        liq: &LiquidCouplingView<'_>,
        cfg: &SnowLiquidCoupling,
    ) -> SnowResult<SnowStats> {
        cfg.validate()?;
        if !cfg.enabled
            || overlap_bounds(
                self.config.min,
                self.config.max,
                liq.domain_min,
                liq.domain_max,
            )
            .is_none()
        {
            return self.step_frame();
        }
        if !Arc::ptr_eq(&self.ctx, liq.ctx) {
            return Err(SnowError::InvalidConfig(
                "coupled snow and liquid solvers must share the same GpuContext".into(),
            ));
        }
        self.enable_coupling()?;

        let stain = cfg.resolved_stain_color([0.38, 0.011, 0.013]);
        let (ov_min, ov_size, has_temp) = {
            let gpu = self.coupling.as_mut().expect("coupling enabled");
            if gpu.last_overlap_size == [0; 3] {
                gpu.ensure_overlap_buffers(&self.ctx, 1)?;
                ([0u32; 3], [0u32; 3], false)
            } else {
                let total = gpu.last_overlap_size[0]
                    .saturating_mul(gpu.last_overlap_size[1])
                    .saturating_mul(gpu.last_overlap_size[2]);
                gpu.ensure_overlap_buffers(&self.ctx, total.max(1))?;
                (gpu.last_overlap_min, gpu.last_overlap_size, total > 0)
            }
        };

        let has_liquid = u32::from(liq.particle_count > 0)
            | (u32::from(liq.impact_accum.is_some()) << 1)
            | (u32::from(has_temp) << 2);

        let mut cp = CoupleParamsUniform {
            liq_dims: [liq.dims[0], liq.dims[1], liq.dims[2], has_liquid],
            liq_min_dx: [
                liq.domain_min[0],
                liq.domain_min[1],
                liq.domain_min[2],
                liq.dx,
            ],
            liq_max_rho: [
                liq.domain_max[0],
                liq.domain_max[1],
                liq.domain_max[2],
                liq.rest_density,
            ],
            overlap_min: [ov_min[0], ov_min[1], ov_min[2], self.particles],
            overlap_size: [ov_size[0], ov_size[1], ov_size[2], self.stats.blocks],
            rates: [
                cfg.momentum_transfer,
                cfg.wet_rate,
                cfg.melt_rate,
                cfg.porosity_drag,
            ],
            stain_cfg: [stain[0], stain[1], stain[2], cfg.stain_absorption],
            extra: [
                cfg.stain_wicking,
                cfg.solid_threshold,
                self.dt(),
                1.0 / self.config.fps,
            ],
            thermal: thermal_uniform(cfg),
        };
        if let Some(gpu) = &self.coupling {
            self.ctx
                .queue
                .write_buffer(&gpu.params, 0, bytemuck::bytes_of(&cp));
            // Update liquid cooling field on GPU before waking & melting snow!
            if has_temp && liq.particle_count > 0 {
                let total = ov_size[0] * ov_size[1] * ov_size[2];
                let snow_frac = gpu.snow_frac.as_ref().expect("snow_frac");
                let liq_temp = gpu.liq_temp.as_ref().expect("liq_temp");
                let bind = gpu.update_liquid_temp.bind(
                    &self.ctx,
                    &[
                        (7, &gpu.params),
                        (13, snow_frac),
                        (17, liq.grid_vel),
                        (18, liq.impact_accum.unwrap_or(liq.grid_vel_prev)),
                        (26, liq_temp),
                    ],
                );
                let (gx, gy, gz) = flat_groups_64(total);
                let mut enc = self.ctx.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("snow update liquid temp"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&gpu.update_liquid_temp.pipeline);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups(gx, gy, gz);
                }
                self.ctx.queue.submit([enc.finish()]);
            }
        }

        // Wake any sleeping snow blocks touched by the liquid that just stepped.
        self.sort_all_with_liquid(liq)?;

        cp.overlap_min[3] = self.particles;
        cp.overlap_size[3] = self.stats.blocks;
        cp.extra[2] = self.dt();
        if let Some(gpu) = &self.coupling {
            self.ctx
                .queue
                .write_buffer(&gpu.params, 0, bytemuck::bytes_of(&cp));
        }

        self.step_frame_internal(Some((liq, cfg)))
    }
}

/// High-level lockstep two-way GPU coordinator for a [`FluidSession`] and a
/// [`SnowSession`] sharing the same [`ba_fluid_gpu::gpu_context::GpuContext`].
pub struct CoupledStepper;

impl CoupledStepper {
    /// Enables GPU coupling on both sessions if their world domains overlap and
    /// `cfg.enabled` is true. Returns `true` when coupling is active.
    pub fn prepare(
        fluid: &mut FluidSession,
        snow: &mut SnowSession,
        cfg: &SnowLiquidCoupling,
    ) -> SnowResult<bool> {
        cfg.validate()?;
        if !cfg.enabled {
            return Ok(false);
        }
        let Some(domain) = fluid.domain() else {
            return Ok(false);
        };
        let s_cfg = &snow.config().solver;
        let Some((ov_min, ov_max)) =
            overlap_bounds(domain.domain_min, domain.domain_max, s_cfg.min, s_cfg.max)
        else {
            return Ok(false);
        };
        fluid.prepare_liquid_solver()?;
        if let Some(liq) = fluid.liquid_solver_mut() {
            liq.enable_dynamic_solid(ov_min, ov_max, cfg.porosity_drag)?;
        }
        snow.solver_mut().enable_coupling()?;
        Ok(true)
    }

    /// Advances both `fluid` and `snow` by one coupled frame on GPU with zero
    /// CPU round-trips per substep.
    pub fn step_frame(
        fluid: &mut FluidSession,
        snow: &mut SnowSession,
        cfg: &SnowLiquidCoupling,
    ) -> SnowResult<SnowStats> {
        let active = Self::prepare(fluid, snow, cfg)?;
        if !active {
            fluid.step_frame()?;
            return snow.step();
        }
        if let Some(liq) = fluid.liquid_solver()
            && let Some(bufs) = liq.dynamic_solid_buffers()
        {
            snow.solver_mut().rasterize_to_liquid(&bufs, cfg)?;
        }
        fluid.step_frame()?;
        let stats = if let Some(liq) = fluid.liquid_solver() {
            let view = liq.coupling_view();
            snow.step_coupled(&view, cfg)?
        } else {
            snow.step()?
        };
        Ok(stats)
    }
}