//! Optional, zero-overhead two-way GPU coupling between `ba-fluid-gpu` (liquid)
//! and `ba-snow-gpu` (snow) at any temperature:
//! - Porous Darcy-Richards infiltration (Calonne et al. 2012 permeability,
//!   Vogel temperature-dependent viscosity, Yamaguchi 2012 capillary suction).
//! - Mass-conserving per-substep FLIP particle absorption into unsaturated snow
//!   pores (unsaturated snow is permeable, never a solid wall!).
//! - Conservative, zero-atomic 3D finite-volume pore-water percolation,
//!   enthalpy advection, and dye transport with meltwater dilution.
//! - Unconditionally stable Stefan enthalpy phase change (334 kJ/kg latent heat):
//!   melting (ice -> 0 C meltwater) and refreezing (pore liquid -> refrozen ice
//!   glaze crust that seals porosity).
//! - Saturation- and cavity-driven exfiltration into inactive FLIP particle slots.
//!
//! When coupling is not enabled, nothing in this module is allocated, compiled,
//! or dispatched (0% overhead for snow-only or liquid-only scenes).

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

/// Number of conservative Darcy-Richards substeps per frame (split into 2 rounds
/// of 3 substeps interleaved with Stefan enthalpy phase-change updates).
const DARCY_ROUNDS: u32 = 2;
const DARCY_PER_ROUND: u32 = 3;
const DARCY_TOTAL: u32 = DARCY_ROUNDS * DARCY_PER_ROUND;

/// Packs an initial per-snow-particle `WetStain` record (`S_w = wet`, all else 0).
#[must_use]
pub(crate) fn pack_wet_stain_init(wet: f32) -> [f32; 4] {
    let q = (wet.clamp(0.0, 1.0) * 65535.0).round() as u32;
    [f32::from_bits(q & 0xffff), 0.0, 0.0, 0.0]
}

fn unpack_2x16(bits: u32) -> (f32, f32) {
    let lo = (bits & 0xffff) as f32 / 65535.0;
    let hi = ((bits >> 16) & 0xffff) as f32 / 65535.0;
    (lo, hi)
}

/// Quantitative diagnostic snapshot of the GPU-resident porous snow coupling
/// grid. Read back only on explicit request (never during simulation stepping).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CouplingStats {
    /// Total liquid mass currently stored inside snow pores and open melt
    /// cavities on the overlap grid (kg).
    pub pore_liquid_mass_kg: f64,
    /// Total refrozen ice-glaze mass currently stored on the overlap grid (kg).
    pub glaze_mass_kg: f64,
    /// Peak pore-water saturation `S_w` in `[0, 1]` across snow cells.
    pub max_saturation: f32,
    /// Mean pore-water saturation `S_w` across wetted snow cells (`S_w > 0.01`).
    pub mean_wet_saturation: f32,
    /// Peak refrozen ice-glaze volume fraction `phi_glaze` in `[0, 1]`.
    pub max_glaze_frac: f32,
    /// Number of overlap snow cells with `S_w > 0.01`.
    pub wet_cells: u32,
    /// Number of overlap cells with `phi_glaze > 0.001`.
    pub glazed_cells: u32,
    /// Total GPU bytes allocated by `CouplingGpu` overlap buffers.
    pub overlap_bytes: u64,
}

/// Parameters controlling optional two-way GPU coupling between a liquid
/// solver (`ba-fluid-gpu`) and a snow solver (`ba-snow-gpu`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SnowLiquidCoupling {
    /// Master enable switch. When `false`, zero coupling buffers or dispatches run.
    pub enabled: bool,
    /// Drag & momentum transfer multiplier from liquid into snow (default `1.0`).
    pub momentum_transfer: f32,
    /// Porous infiltration scale (default `3.5` = 1.0x physical Calonne 2012
    /// hydraulic conductivity; `0.0` disables infiltration).
    pub wet_rate: f32,
    /// Thermal phase-change melt multiplier (`1.0` = exact SI Stefan melting at
    /// `L_f = 334 kJ/kg`; `0.0` disables melting).
    pub melt_rate: f32,
    /// Porous Darcy/Forchheimer drag `[1/s]` exerted by snow on infiltrating liquid (default `12.0`).
    pub porosity_drag: f32,
    /// Pigment stain adsorption gain onto wetted snow grains (default `9.0`).
    pub stain_absorption: f32,
    /// Localized capillary wicking scale (default `0.18` = 1.0x tight capillary spread).
    pub stain_wicking: f32,
    /// Linear RGB stain color deposited by the liquid.
    /// When `stain_color[0] < 0.0` (default), the stain color is auto-derived
    /// from the liquid's preset or Beer-Lambert optical shader (clear water
    /// deposits zero pigment and darkens purely via wet-snow optics).
    pub stain_color: [f32; 3],
    /// Minimum impermeable (saturated/glazed) fraction in `(0, 1)` acting as a
    /// solid barrier to free-surface liquid (default `0.48`).
    pub solid_threshold: f32,
    /// Initial liquid temperature in degrees Celsius.
    /// Values `<= -273.15` (default `-1000.0`) auto-derive from the liquid preset
    /// (`37.0 C` for `ArterialBlood`/`ThickBlood`, `10.0 C` for `Water`).
    pub liquid_temp_c: f32,
    /// Initial snowpack temperature in degrees Celsius (default `-4.0 C`).
    pub snow_temp_c: f32,
    /// Interfacial thermal conductance scale (default `1.0`).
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
    /// Coupling explicitly disabled (0% overhead).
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

/// Specific heat capacity `c_l` in `J/(kg*K)` for a liquid preset.
#[must_use]
pub fn derive_specific_heat(preset: LiquidPreset) -> f32 {
    match preset {
        LiquidPreset::ArterialBlood | LiquidPreset::ThickBlood => 3600.0,
        LiquidPreset::Water | LiquidPreset::Slime | LiquidPreset::Ooze | LiquidPreset::Custom => {
            4184.0
        }
        LiquidPreset::Milk => 3930.0,
        LiquidPreset::Honey => 2400.0,
        LiquidPreset::Oil => 2000.0,
        LiquidPreset::Mercury => 140.0,
    }
}

/// Dynamic viscosity ratio relative to water at the same temperature.
/// Used to scale the Vogel water viscosity curve `mu_w(T)` for Darcy-Richards flow.
#[must_use]
fn derive_viscosity_ratio(preset: LiquidPreset, viscosity_pa_s: f32) -> f32 {
    match preset {
        LiquidPreset::Water => (viscosity_pa_s / 0.001).clamp(0.5, 50.0),
        // Whole blood is ~3.5 mPa*s at 37 C vs water 0.69 mPa*s (~5.0x), and
        // ~9.0 mPa*s at 2 C vs water 1.65 mPa*s (~5.4x).
        LiquidPreset::ArterialBlood => 4.8,
        LiquidPreset::ThickBlood => 7.5,
        _ => (viscosity_pa_s / 0.001).clamp(0.5, 500.0),
    }
}

/// Sentinel stain color returned for clear unpigmented water so it darkens snow
/// purely through refractive-index-matching wet-snow optics (`S_w`) rather than
/// painting an opaque pigment.
const CLEAR_WATER_TINT: [f32; 3] = [0.76, 0.84, 0.92];

/// Returns pigment dye strength in `[0, 1]` (`0.0` for clear water, `1.0` for
/// pigmented liquids such as blood).
#[must_use]
fn derive_dye_strength(preset: LiquidPreset, resolved_stain: [f32; 3]) -> f32 {
    let is_clear_tint = (resolved_stain[0] - CLEAR_WATER_TINT[0]).abs() < 1e-3
        && (resolved_stain[1] - CLEAR_WATER_TINT[1]).abs() < 1e-3
        && (resolved_stain[2] - CLEAR_WATER_TINT[2]).abs() < 1e-3;
    let is_clear_water = (is_clear_tint
        && matches!(preset, LiquidPreset::Water | LiquidPreset::Custom))
        || (matches!(preset, LiquidPreset::Water)
            && resolved_stain[0] > 0.72
            && resolved_stain[1] > 0.78
            && resolved_stain[2] > 0.84);
    if is_clear_water { 0.0 } else { 1.0 }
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
            return CLEAR_WATER_TINT;
        }
        let mut out = [0.0f32; 3];
        for c in 0..3 {
            out[c] = (t[c] * 0.55 + base[c] * 0.45).clamp(0.005, 0.98);
        }
        return out;
    }
    match preset {
        LiquidPreset::ArterialBlood => [0.46, 0.009, 0.011],
        LiquidPreset::ThickBlood => [0.22, 0.006, 0.008],
        LiquidPreset::Water => CLEAR_WATER_TINT,
        LiquidPreset::Honey => [0.72, 0.38, 0.04],
        LiquidPreset::Oil => [0.06, 0.05, 0.04],
        LiquidPreset::Milk => [0.95, 0.94, 0.90],
        LiquidPreset::Slime => [0.18, 0.62, 0.14],
        LiquidPreset::Ooze => [0.14, 0.34, 0.08],
        LiquidPreset::Mercury => [0.62, 0.65, 0.70],
        LiquidPreset::Custom => CLEAR_WATER_TINT,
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
    phys: [f32; 4],
    sub: [f32; 4],
}

/// Lazily allocated GPU state owned by [`SnowSolver`] ONLY when coupling is enabled.
/// Overlap-grid footprint is strictly 72 bytes per overlap cell.
pub(crate) struct CouplingGpu {
    pub params: Buffer,
    pub snow_cell: Option<Buffer>,
    pub pore_state: Option<[Buffer; 2]>,
    pub pore_dye: Option<[Buffer; 2]>,
    pub melt_budget: Option<Buffer>,
    pub melt_actual: Option<Buffer>,
    pub dead_slots: Option<Buffer>,
    pub dead_meta: Buffer,
    pub dead_cap: u32,
    pub overlap_cap: u32,
    pub last_overlap_min: [u32; 3],
    pub last_overlap_size: [u32; 3],
    pub last_ldx: f32,
    pub last_rho_l: f32,
    /// Set once any liquid particle has been observed in `step_frame_coupled`
    /// (or explicit wet/stain seeding occurred). While `false`, the pore grid is
    /// guaranteed strictly dry, so Darcy-Richards, Stefan, and liquid-wake
    /// sorts are exact no-ops and can be skipped.
    pub ever_had_liquid: bool,
    pub init_pore_grid: Kernel,
    pub move_wet_layout: Kernel,
    pub move_wet_full: Kernel,
    pub snow_to_liquid_splat: Kernel,
    pub snow_to_liquid_sdf: Kernel,
    pub cool_free_liquid_particles: Kernel,
    pub ingest_infiltration: Kernel,
    pub darcy_richards_step: Kernel,
    pub stefan_enthalpy_step: Kernel,
    pub wake_from_liquid: Kernel,
    pub liquid_to_snow_particles: Kernel,
    pub commit_meltwater: Kernel,
    pub collect_dead_slots: Kernel,
    pub exfiltrate_pore_liquid: Kernel,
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
        let dead_meta = storage(ctx, "snow couple dead meta", 16, Usage::empty())?;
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

        let init_pore_grid = Kernel::new(
            ctx,
            &couple_mod,
            "init_pore_grid",
            &[(7, U), (13, W), (27, W), (29, W)],
            None,
        );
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
                (23, R),
                (26, R),
                (30, W),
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
        let cool_free_liquid_particles = Kernel::new(
            ctx,
            &couple_mod,
            "cool_free_liquid_particles",
            &[(7, U), (13, W), (26, R), (32, W), (35, W)],
            None,
        );
        let ingest_infiltration = Kernel::new(
            ctx,
            &couple_mod,
            "ingest_infiltration",
            &[
                (7, U),
                (13, W),
                (27, W),
                (29, W),
                (31, W),
                (32, W),
                (33, W),
            ],
            None,
        );
        let darcy_richards_step = Kernel::new(
            ctx,
            &couple_mod,
            "darcy_richards_step",
            &[
                (7, U),
                (13, W),
                (26, R),
                (27, W),
                (28, R),
                (29, W),
                (36, R),
            ],
            None,
        );
        let stefan_enthalpy_step = Kernel::new(
            ctx,
            &couple_mod,
            "stefan_enthalpy_step",
            &[(7, U), (13, W), (27, W), (33, W)],
            None,
        );
        let wake_from_liquid = Kernel::new(
            ctx,
            &couple_mod,
            "wake_from_liquid",
            &[
                (3, R),
                (6, U),
                (7, U),
                (17, R),
                (19, R),
                (20, W),
                (26, R),
                (33, W),
            ],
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
                (13, W),
                (17, R),
                (18, R),
                (21, W),
                (22, W),
                (23, R),
                (26, R),
                (28, R),
                (33, W),
                (34, W),
            ],
            None,
        );
        let commit_meltwater = Kernel::new(
            ctx,
            &couple_mod,
            "commit_meltwater",
            &[(7, U), (27, W), (33, W), (34, W)],
            None,
        );
        let collect_dead_slots = Kernel::new(
            ctx,
            &couple_mod,
            "collect_dead_slots",
            &[(7, U), (35, W), (37, W), (38, W)],
            None,
        );
        let exfiltrate_pore_liquid = Kernel::new(
            ctx,
            &couple_mod,
            "exfiltrate_pore_liquid",
            &[
                (6, U),
                (7, U),
                (13, W),
                (27, W),
                (29, W),
                (35, W),
                (36, R),
                (37, W),
                (38, W),
            ],
            None,
        );
        let liquid_to_snow_grid = Kernel::new(
            ctx,
            &couple_mod,
            "liquid_to_snow_grid",
            &[(6, U), (7, U), (17, R), (18, R), (24, R), (25, W)],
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
            snow_cell: None,
            pore_state: None,
            pore_dye: None,
            melt_budget: None,
            melt_actual: None,
            dead_slots: None,
            dead_meta,
            dead_cap: 0,
            overlap_cap: 0,
            last_overlap_min: [0; 3],
            last_overlap_size: [0; 3],
            last_ldx: 0.0,
            last_rho_l: 1000.0,
            ever_had_liquid: false,
            init_pore_grid,
            move_wet_layout,
            move_wet_full,
            snow_to_liquid_splat,
            snow_to_liquid_sdf,
            cool_free_liquid_particles,
            ingest_infiltration,
            darcy_richards_step,
            stefan_enthalpy_step,
            wake_from_liquid,
            liquid_to_snow_particles,
            commit_meltwater,
            collect_dead_slots,
            exfiltrate_pore_liquid,
            liquid_to_snow_grid,
            wick_stain,
            advance_coupled,
            emit_vertices_coupled,
        })
    }

    pub(crate) fn overlap_bytes(&self) -> u64 {
        let mut total = self.params.size() + self.dead_meta.size();
        if let Some(b) = &self.snow_cell {
            total += b.size();
        }
        if let Some([a, b]) = &self.pore_state {
            total += a.size() + b.size();
        }
        if let Some([a, b]) = &self.pore_dye {
            total += a.size() + b.size();
        }
        if let Some(b) = &self.melt_budget {
            total += b.size();
        }
        if let Some(b) = &self.melt_actual {
            total += b.size();
        }
        if let Some(b) = &self.dead_slots {
            total += b.size();
        }
        total
    }

    pub(crate) fn ensure_overlap_buffers(
        &mut self,
        ctx: &ba_fluid_gpu::gpu_context::GpuContext,
        cells: u32,
        domain_min: [f32; 3],
        domain_max: [f32; 3],
        reinit: bool,
    ) -> SnowResult<()> {
        let want = cells.max(1);
        let need_alloc = self.snow_cell.is_none() || self.overlap_cap < want;
        if need_alloc {
            let cap = want.max(self.overlap_cap);
            let cap64 = u64::from(cap);
            let limit = ctx
                .summary
                .max_storage_buffer_binding_size
                .min(ctx.summary.max_buffer_size);
            if cap64.saturating_mul(16) > limit {
                let hint = ba_fluid_gpu::config::format_min_cell_hint(
                    domain_min, domain_max, 16, limit, false,
                );
                return Err(SnowError::InvalidConfig(format!(
                    "snow-liquid porous coupling grid ({} bytes) exceeds adapter limit ({limit} bytes); {hint}",
                    cap64 * 16
                )));
            }
            self.snow_cell = Some(storage(ctx, "snow couple cell", cap64 * 16, Usage::empty())?);
            self.pore_state = Some([
                storage(ctx, "snow pore state a", cap64 * 16, Usage::empty())?,
                storage(ctx, "snow pore state b", cap64 * 16, Usage::empty())?,
            ]);
            self.pore_dye = Some([
                storage(ctx, "snow pore dye a", cap64 * 8, Usage::empty())?,
                storage(ctx, "snow pore dye b", cap64 * 8, Usage::empty())?,
            ]);
            self.melt_budget = Some(storage(ctx, "snow melt budget", cap64 * 4, Usage::empty())?);
            self.melt_actual = Some(storage(ctx, "snow melt actual", cap64 * 4, Usage::empty())?);
            self.overlap_cap = cap;
        }
        if need_alloc || reinit {
            let sc = self.snow_cell.as_ref().expect("snow_cell");
            let [pa, pb] = self.pore_state.as_ref().expect("pore_state");
            let [da, db] = self.pore_dye.as_ref().expect("pore_dye");
            let mb = self.melt_budget.as_ref().expect("melt_budget");
            let ma = self.melt_actual.as_ref().expect("melt_actual");
            let bind_a = self
                .init_pore_grid
                .bind(ctx, &[(7, &self.params), (13, sc), (27, pa), (29, da)]);
            let bind_b = self
                .init_pore_grid
                .bind(ctx, &[(7, &self.params), (13, sc), (27, pb), (29, db)]);
            let (gx, gy, gz) = flat_groups(self.overlap_cap, 64);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("snow init pore grid"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.init_pore_grid.pipeline);
                pass.set_bind_group(0, &bind_a, &[]);
                pass.dispatch_workgroups(gx, gy, gz);
                pass.set_bind_group(0, &bind_b, &[]);
                pass.dispatch_workgroups(gx, gy, gz);
            }
            enc.clear_buffer(mb, 0, None);
            enc.clear_buffer(ma, 0, None);
            ctx.queue.submit([enc.finish()]);
        }
        Ok(())
    }

    pub(crate) fn ensure_dead_slots(
        &mut self,
        ctx: &ba_fluid_gpu::gpu_context::GpuContext,
        particle_count: u32,
    ) -> SnowResult<()> {
        let want = particle_count.max(1);
        if self.dead_slots.is_none() || self.dead_cap < want {
            let cap = want.max(self.dead_cap.saturating_mul(2)).max(1024);
            self.dead_slots = Some(storage(
                ctx,
                "snow couple dead slots",
                u64::from(cap) * 4,
                Usage::empty(),
            )?);
            self.dead_cap = cap;
        }
        Ok(())
    }
}

pub(crate) fn flat_groups(total: u32, wg: u32) -> (u32, u32, u32) {
    let groups = total.div_ceil(wg).max(1);
    const MAX_X: u32 = 65_535;
    if groups <= MAX_X {
        (groups, 1, 1)
    } else {
        let y = groups.div_ceil(MAX_X);
        let x = groups.div_ceil(y);
        (x, y, 1)
    }
}

#[allow(clippy::too_many_arguments)]
fn build_params(
    cfg: &SnowLiquidCoupling,
    preset: LiquidPreset,
    viscosity: f32,
    dims: [u32; 3],
    flags: u32,
    domain_min: [f32; 3],
    domain_max: [f32; 3],
    ldx: f32,
    rho_l: f32,
    ov_min: [u32; 3],
    ov_size: [u32; 3],
    snow_particles: u32,
    liq_particles: u32,
    step_dt: f32,
    frame_dt: f32,
    snow_ref_density: f32,
) -> CoupleParamsUniform {
    let auto_stain = derive_stain_color(preset, None);
    let stain = cfg.resolved_stain_color(auto_stain);
    let t_liq = cfg.resolved_liquid_temp_c(derive_liquid_temp_c(preset));
    let c_liq = derive_specific_heat(preset);
    let mu_ratio = derive_viscosity_ratio(preset, viscosity);
    let dye_strength = derive_dye_strength(preset, stain);
    let cell_mass = (f64::from(rho_l) * f64::from(ldx).powi(3)).max(1e-18);
    let mass_unit = (cell_mass * 1e-6) as f32;
    let inv_mass_unit = (1e6 / cell_mass) as f32;
    let rest_pmass = (cell_mass / 8.0) as f32;
    let darcy_dt = frame_dt / DARCY_TOTAL as f32;
    // 0.35 of frame_dt is applied on ingest; remaining 0.65 splits across the 2 rounds.
    let stefan_dt = (frame_dt * 0.65) / DARCY_ROUNDS as f32;
    CoupleParamsUniform {
        liq_dims: [dims[0], dims[1], dims[2], flags],
        liq_min_dx: [domain_min[0], domain_min[1], domain_min[2], ldx],
        liq_max_rho: [domain_max[0], domain_max[1], domain_max[2], rho_l],
        overlap_min: [ov_min[0], ov_min[1], ov_min[2], snow_particles],
        overlap_size: [ov_size[0], ov_size[1], ov_size[2], liq_particles],
        rates: [
            cfg.momentum_transfer,
            cfg.wet_rate,
            cfg.melt_rate,
            cfg.porosity_drag,
        ],
        stain_cfg: [stain[0], stain[1], stain[2], cfg.stain_absorption],
        extra: [cfg.stain_wicking, cfg.solid_threshold, step_dt, frame_dt],
        thermal: [t_liq, cfg.snow_temp_c, cfg.thermal_conductance, c_liq],
        phys: [mass_unit, inv_mass_unit, mu_ratio, dye_strength],
        sub: [darcy_dt, stefan_dt, snow_ref_density, rest_pmass],
    }
}

impl SnowSolver {
    /// Returns `true` if GPU snow-liquid coupling state has been activated on
    /// this solver.
    #[must_use]
    pub fn is_coupled(&self) -> bool {
        self.coupling.is_some()
    }

    /// Lazily allocates per-particle wetness/glaze/stain/melt buffers and
    /// compiles coupled GPU kernels. Safe to call multiple times (idempotent).
    pub fn enable_coupling(&mut self) -> SnowResult<()> {
        if self.coupling.is_some() {
            return Ok(());
        }
        self.page_in_all()?;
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
                init.push(pack_wet_stain_init(wet));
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
        Ok(raw
            .into_iter()
            .map(|v| {
                let (s_w, _glaze) = unpack_2x16(v[0].to_bits());
                let (stain_amt, _) = unpack_2x16(v[1].to_bits());
                let (r, g) = unpack_2x16(v[2].to_bits());
                let (b, _) = unpack_2x16(v[3].to_bits());
                [s_w, stain_amt, r, g, b]
            })
            .collect())
    }

    /// Reads per-particle `[wetness, stain_amount, melt_progress, glaze]` back
    /// for thermal verification tests. Empty if coupling is not enabled.
    pub fn read_thermal_state(&self) -> SnowResult<Vec<[f32; 4]>> {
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
                let (s_w, glaze) = unpack_2x16(v[0].to_bits());
                let (stain_amt, _) = unpack_2x16(v[1].to_bits());
                let (_, melt) = unpack_2x16(v[3].to_bits());
                [s_w, stain_amt, melt, glaze]
            })
            .collect())
    }

    /// Reads quantitative mass-conservation and saturation/glaze diagnostics
    /// from the GPU-resident pore-space overlap grid. Only called on demand.
    pub fn read_coupling_stats(&self) -> SnowResult<CouplingStats> {
        let Some(gpu) = &self.coupling else {
            return Ok(CouplingStats::default());
        };
        let total = (u64::from(gpu.last_overlap_size[0])
            * u64::from(gpu.last_overlap_size[1])
            * u64::from(gpu.last_overlap_size[2])) as usize;
        let Some([pore_a, _]) = &gpu.pore_state else {
            return Ok(CouplingStats {
                overlap_bytes: gpu.overlap_bytes(),
                ..CouplingStats::default()
            });
        };
        let Some(sc_buf) = &gpu.snow_cell else {
            return Ok(CouplingStats::default());
        };
        if total == 0 || gpu.last_ldx <= 0.0 {
            return Ok(CouplingStats {
                overlap_bytes: gpu.overlap_bytes(),
                ..CouplingStats::default()
            });
        }
        let pores = self.ctx.read_buffer_typed::<[f32; 4]>(pore_a, total)?;
        let cells = self.ctx.read_buffer_typed::<[f32; 4]>(sc_buf, total)?;
        let v_c = f64::from(gpu.last_ldx).powi(3);
        let rho_l = f64::from(gpu.last_rho_l);
        let mut stats = CouplingStats {
            overlap_bytes: gpu.overlap_bytes(),
            ..CouplingStats::default()
        };
        let mut sw_sum = 0.0_f64;
        for (ps, sc) in pores.iter().zip(&cells) {
            let m_p = f64::from(ps[0].max(0.0));
            let m_g = f64::from(ps[2].max(0.0));
            stats.pore_liquid_mass_kg += m_p;
            stats.glaze_mass_kg += m_g;
            let phi_g = (m_g / (917.0 * v_c)).clamp(0.0, 1.0) as f32;
            if phi_g > stats.max_glaze_frac {
                stats.max_glaze_frac = phi_g;
            }
            if phi_g > 0.001 {
                stats.glazed_cells += 1;
            }
            if sc[1] >= 0.05 {
                let phi_i = (f64::from(sc[0].max(0.0)) / (917.0 * v_c)).clamp(0.0, 0.99);
                let phi_eff = (1.0 - phi_i - f64::from(phi_g)).max(0.0);
                let cap = rho_l * v_c * phi_eff * 0.92;
                if cap > 1e-12 {
                    let sw = (m_p / cap).clamp(0.0, 1.0) as f32;
                    if sw > stats.max_saturation {
                        stats.max_saturation = sw;
                    }
                    if sw > 0.01 {
                        stats.wet_cells += 1;
                        sw_sum += f64::from(sw);
                    }
                }
            }
        }
        if stats.wet_cells > 0 {
            stats.mean_wet_saturation = (sw_sum / f64::from(stats.wet_cells)) as f32;
        }
        Ok(stats)
    }

    /// **Snow -> Liquid (GPU):** rasterizes exact cell ice mass, smooth
    /// occupancy, Calonne (2012) `K_sat`, per-frame atomic infiltration
    /// capacity, Darcy-Forchheimer drag, and impermeable-only (saturated or
    /// glazed) SDF directly into `ba-fluid-gpu`'s overlap buffers.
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
        self.ensure_materials_uploaded()?;

        let snow_ref_rho = self.config.materials.first().map_or(260.0, |m| m.density);
        let cp = build_params(
            cfg,
            target.preset,
            target.viscosity,
            target.dims,
            1 | 4 | 8,
            target.domain_min,
            target.domain_max,
            target.dx,
            target.rest_density,
            target.overlap_min,
            target.overlap_size,
            self.particles,
            0,
            self.dt(),
            1.0 / self.config.fps,
            snow_ref_rho,
        );

        let p = self.particle_side;
        let ctx = &self.ctx;
        let gpu = self.coupling.as_mut().expect("coupling enabled");
        let geom_changed = gpu.last_overlap_min != target.overlap_min
            || gpu.last_overlap_size != target.overlap_size
            || (gpu.last_ldx - target.dx).abs() > 1e-6;
        gpu.last_overlap_min = target.overlap_min;
        gpu.last_overlap_size = target.overlap_size;
        gpu.last_ldx = target.dx;
        gpu.last_rho_l = target.rest_density;
        ctx.queue
            .write_buffer(&gpu.params, 0, bytemuck::bytes_of(&cp));
        gpu.ensure_overlap_buffers(ctx, total, target.domain_min, target.domain_max, geom_changed)?;

        let snow_cell = gpu.snow_cell.as_ref().expect("snow_cell");
        let [pore_a, _] = gpu.pore_state.as_ref().expect("pore_state");

        let splat_bind = gpu.snow_to_liquid_splat.bind(
            ctx,
            &[
                (6, &self.buffers[&Slot::Now]),
                (7, &gpu.params),
                (8, &self.buffers[&Slot::Place(p)]),
                (9, &self.buffers[&Slot::StrainB(p)]),
                (10, &self.buffers[&Slot::Motion(p)]),
                (11, &self.buffers[&Slot::FullPages]),
                (12, &self.buffers[&Slot::Cells]),
                (13, snow_cell),
                (15, target.obs_vel),
                (16, target.porosity),
                (23, &self.buffers[&Slot::Materials]),
                (26, pore_a),
                (30, target.infil_cap),
            ],
        );
        let sdf_bind = gpu.snow_to_liquid_sdf.bind(
            ctx,
            &[(7, &gpu.params), (13, snow_cell), (14, target.obs_sdf)],
        );

        let (gx, gy, gz) = flat_groups(total, 64);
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

    /// **Liquid -> Snow (GPU):** ingests absorbed liquid mass/enthalpy/dye,
    /// exchanges convective heat with free-surface liquid, runs conservative
    /// 3D Darcy-Richards percolation interleaved with Stefan enthalpy melting &
    /// refreezing, wakes affected snow blocks, dissolves exact melted ice mass,
    /// commits 0 C meltwater, exfiltrates excess runoff, and steps MPM snow
    /// with wet-snow capillary collapse and glaze stiffening.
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
        if liq.particle_count > 0 {
            if let Some(gpu) = self.coupling.as_mut() {
                gpu.ever_had_liquid = true;
            }
        } else if self
            .coupling
            .as_ref()
            .is_some_and(|gpu| !gpu.ever_had_liquid)
        {
            // Strictly dry pre-emission frame: no liquid has ever entered the
            // domain or pore grid, so step snow directly (preserving the
            // zero-active sleeping fast path and skipping Darcy-Stefan + extra
            // full-domain sort).
            return self.step_frame();
        }

        let (ov_min, ov_size, has_pore) = {
            let gpu = self.coupling.as_mut().expect("coupling enabled");
            if gpu.last_overlap_size == [0; 3] {
                gpu.ensure_overlap_buffers(&self.ctx, 1, liq.domain_min, liq.domain_max, false)?;
                ([0u32; 3], [0u32; 3], false)
            } else {
                let total = gpu.last_overlap_size[0]
                    .saturating_mul(gpu.last_overlap_size[1])
                    .saturating_mul(gpu.last_overlap_size[2]);
                gpu.ensure_overlap_buffers(
                    &self.ctx,
                    total.max(1),
                    liq.domain_min,
                    liq.domain_max,
                    false,
                )?;
                (gpu.last_overlap_min, gpu.last_overlap_size, total > 0)
            }
        };

        let has_infil = has_pore && liq.infil_mass.is_some() && liq.infil_heat.is_some();
        let flags = u32::from(liq.particle_count > 0)
            | (u32::from(liq.impact_accum.is_some()) << 1)
            | (u32::from(has_pore) << 2)
            | (u32::from(has_infil) << 3);
        let snow_ref_rho = self.config.materials.first().map_or(260.0, |m| m.density);
        let mut cp = build_params(
            cfg,
            liq.preset,
            liq.viscosity,
            liq.dims,
            flags,
            liq.domain_min,
            liq.domain_max,
            liq.dx,
            liq.rest_density,
            ov_min,
            ov_size,
            self.particles,
            liq.particle_count,
            self.dt(),
            1.0 / self.config.fps,
            snow_ref_rho,
        );

        if let Some(gpu) = self.coupling.as_mut() {
            gpu.last_ldx = liq.dx;
            gpu.last_rho_l = liq.rest_density;
            self.ctx
                .queue
                .write_buffer(&gpu.params, 0, bytemuck::bytes_of(&cp));
            if has_pore {
                let total = ov_size[0] * ov_size[1] * ov_size[2];
                let (gx, gy, gz) = flat_groups(total, 64);
                let sc = gpu.snow_cell.as_ref().expect("snow_cell");
                let [pa, pb] = gpu.pore_state.as_ref().expect("pore_state");
                let [da, db] = gpu.pore_dye.as_ref().expect("pore_dye");
                let mb = gpu.melt_budget.as_ref().expect("melt_budget");
                let ma = gpu.melt_actual.as_ref().expect("melt_actual");

                let mut enc = self.ctx.device.create_command_encoder(&Default::default());
                enc.clear_buffer(mb, 0, None);
                enc.clear_buffer(ma, 0, None);

                let cool_bind = if has_infil && liq.particle_count > 0 {
                    Some(gpu.cool_free_liquid_particles.bind(
                        &self.ctx,
                        &[
                            (7, &gpu.params),
                            (13, sc),
                            (26, pa),
                            (32, liq.infil_heat.expect("infil_heat")),
                            (35, liq.particles),
                        ],
                    ))
                } else {
                    None
                };
                let ingest_bind = if has_infil {
                    Some(gpu.ingest_infiltration.bind(
                        &self.ctx,
                        &[
                            (7, &gpu.params),
                            (13, sc),
                            (27, pa),
                            (29, da),
                            (31, liq.infil_mass.expect("infil_mass")),
                            (32, liq.infil_heat.expect("infil_heat")),
                            (33, mb),
                        ],
                    ))
                } else {
                    None
                };
                let darcy_ab = gpu.darcy_richards_step.bind(
                    &self.ctx,
                    &[
                        (7, &gpu.params),
                        (13, sc),
                        (26, pa),
                        (27, pb),
                        (28, da),
                        (29, db),
                        (36, liq.obs_sdf),
                    ],
                );
                let darcy_ba = gpu.darcy_richards_step.bind(
                    &self.ctx,
                    &[
                        (7, &gpu.params),
                        (13, sc),
                        (26, pb),
                        (27, pa),
                        (28, db),
                        (29, da),
                        (36, liq.obs_sdf),
                    ],
                );
                let stefan_a = gpu
                    .stefan_enthalpy_step
                    .bind(&self.ctx, &[(7, &gpu.params), (13, sc), (27, pa), (33, mb)]);
                let stefan_b = gpu
                    .stefan_enthalpy_step
                    .bind(&self.ctx, &[(7, &gpu.params), (13, sc), (27, pb), (33, mb)]);

                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("snow porous darcy-stefan"),
                        timestamp_writes: None,
                    });
                    if let Some(cb) = &cool_bind {
                        let (px, py, pz) = flat_groups(liq.particle_count, 128);
                        pass.set_pipeline(&gpu.cool_free_liquid_particles.pipeline);
                        pass.set_bind_group(0, cb, &[]);
                        pass.dispatch_workgroups(px, py, pz);
                    }
                    if let Some(ib) = &ingest_bind {
                        pass.set_pipeline(&gpu.ingest_infiltration.pipeline);
                        pass.set_bind_group(0, ib, &[]);
                        pass.dispatch_workgroups(gx, gy, gz);
                    }
                    // 2 rounds of (3 Darcy-Richards substeps + 1 Stefan enthalpy step).
                    // Ping-pong parity: 6 total Darcy steps -> ends cleanly back in `pa`/`da`.
                    let mut side = 0u32;
                    for _ in 0..DARCY_ROUNDS {
                        pass.set_pipeline(&gpu.darcy_richards_step.pipeline);
                        for _ in 0..DARCY_PER_ROUND {
                            pass.set_bind_group(
                                0,
                                if side == 0 { &darcy_ab } else { &darcy_ba },
                                &[],
                            );
                            pass.dispatch_workgroups(gx, gy, gz);
                            side ^= 1;
                        }
                        pass.set_pipeline(&gpu.stefan_enthalpy_step.pipeline);
                        pass.set_bind_group(0, if side == 0 { &stefan_a } else { &stefan_b }, &[]);
                        pass.dispatch_workgroups(gx, gy, gz);
                    }
                    debug_assert_eq!(side, 0);
                }
                self.ctx.queue.submit([enc.finish()]);
            }
        }

        // Wake any sleeping snow blocks touched by free liquid, pore water, or melt.
        self.sort_all_with_liquid(liq)?;

        cp.overlap_min[3] = self.particles;
        cp.extra[2] = self.dt();
        if let Some(gpu) = self.coupling.as_mut() {
            if has_pore && liq.particle_count > 0 && cfg.wet_rate > 0.0 {
                gpu.ensure_dead_slots(&self.ctx, liq.particle_count)?;
            }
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
        let preset = domain.liquid.preset;
        let s_cfg = &snow.config().solver;
        let Some((ov_min, ov_max)) =
            overlap_bounds(domain.domain_min, domain.domain_max, s_cfg.min, s_cfg.max)
        else {
            return Ok(false);
        };
        fluid.prepare_liquid_solver()?;
        if let Some(liq) = fluid.liquid_solver_mut() {
            liq.enable_dynamic_solid(ov_min, ov_max, cfg.porosity_drag)?;
            let t_src = cfg.resolved_liquid_temp_c(derive_liquid_temp_c(preset));
            liq.set_dynamic_solid_temp_c(t_src);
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
        let has_liquid_now = fluid.has_or_will_emit_liquid();
        let ever_wet = snow
            .solver()
            .coupling
            .as_ref()
            .is_some_and(|g| g.ever_had_liquid);
        if (has_liquid_now || ever_wet)
            && let Some(liq) = fluid.liquid_solver()
            && let Some(bufs) = liq.dynamic_solid_buffers()
        {
            snow.solver_mut().rasterize_to_liquid(&bufs, cfg)?;
        }
        fluid.step_frame()?;
        if has_liquid_now
            && let Some(gpu) = snow.solver_mut().coupling.as_mut()
        {
            gpu.ever_had_liquid = true;
        }
        let stats = if let Some(liq) = fluid.liquid_solver() {
            let view = liq.coupling_view();
            snow.step_coupled(&view, cfg)?
        } else {
            snow.step()?
        };
        Ok(stats)
    }
}