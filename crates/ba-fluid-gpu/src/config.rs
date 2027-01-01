//! Serializable, strictly validated configuration types for `ba-fluid-gpu`.

use crate::error::{FluidError, FluidResult};
use crate::transform::DomainTransform;
use serde::{Deserialize, Serialize};

/// Minimum allowed grid dimension along any axis (at least 1 full 8^3 brick).
pub const MIN_GRID_RES: u32 = 8;
/// Maximum allowed grid dimension along any axis (512^3 = 64^3 bricks = 1 MiB page table).
pub const MAX_GRID_RES: u32 = 512;
/// Sparse brick edge length in voxels (maps 1:1 to OpenVDB LeafNode<3> 8x8x8 leaves).
pub const BRICK_DIM: u32 = 8;
/// Voxels per brick (8^3 = 512).
pub const BRICK_VOXELS: u32 = BRICK_DIM * BRICK_DIM * BRICK_DIM;

/// Bytes of dense grid state a liquid solver keeps resident for **one cell**.
///
/// Sum of the buffers `GpuLiquidSolver` allocates per cell (MAC staggered):
/// fixed-point face momentum/mass (32 B), velocity (16 B), pre-force FLIP snapshot
/// (16 B), frozen viscosity RHS (16 B), pressure (4 B), cut-cell stencil
/// (16 B), obstacle SDF (16 B) and obstacle surface velocity (16 B).
pub const LIQUID_GRID_BYTES_PER_CELL: u64 = 132;

/// Bytes of dense grid state a gas solver keeps resident for **one cell**.
///
/// Sum of the buffers `GpuGasSolver` allocates per cell: velocity ping-pong
/// (2 x 16 B), scalar ping-pong (2 x 16 B), pressure (4 B), divergence (4 B),
/// volumetric expansion (4 B), the obstacle SDF (16 B) and the obstacle surface
/// velocity (16 B).
pub const GAS_GRID_BYTES_PER_CELL: u64 = 108;

/// Simulation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SolverMode {
    /// 3D Hybrid APIC/MLS-MPM + Divergence-Free Pressure Projection liquid solver.
    #[default]
    Liquid,
    /// EmberGen-class sparse 3D GPU smoke, fire & explosion solver.
    Gas,
    /// Coupled liquid + gas/smoke simulation on the shared sparse 8^3 brick grid.
    Coupled,
}

/// Physical preset for liquid rheology, surface tension, and wall adhesion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LiquidPreset {
    Water,
    #[default]
    #[serde(rename = "blood", alias = "arterial_blood")]
    ArterialBlood,
    ThickBlood,
    Slime,
    #[serde(rename = "goo", alias = "ooze")]
    Ooze,
    Honey,
    Oil,
    Milk,
    Mercury,
    Custom,
}

/// Physical preset for gas/smoke/fire simulations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum GasPreset {
    Smoke,
    #[default]
    Fire,
    Explosion,
    Steam,
    Custom,
}

/// Domain boundary behavior per face (`x_min`, `x_max`, `y_min`, `y_max`, `z_min`, `z_max`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoundaryMask {
    pub x_min_closed: bool,
    pub x_max_closed: bool,
    pub y_min_closed: bool,
    pub y_max_closed: bool,
    pub z_min_closed: bool,
    pub z_max_closed: bool,
}

impl Default for BoundaryMask {
    fn default() -> Self {
        Self::all_closed()
    }
}

impl BoundaryMask {
    pub const fn all_closed() -> Self {
        Self {
            x_min_closed: true,
            x_max_closed: true,
            y_min_closed: true,
            y_max_closed: true,
            z_min_closed: true,
            z_max_closed: true,
        }
    }

    pub const fn open_top() -> Self {
        Self {
            x_min_closed: true,
            x_max_closed: true,
            y_min_closed: true,
            y_max_closed: true,
            z_min_closed: true,
            z_max_closed: false,
        }
    }

    pub const fn open_sides_and_top() -> Self {
        Self {
            x_min_closed: false,
            x_max_closed: false,
            y_min_closed: false,
            y_max_closed: false,
            z_min_closed: true,
            z_max_closed: false,
        }
    }

    pub const fn open_all() -> Self {
        Self {
            x_min_closed: false,
            x_max_closed: false,
            y_min_closed: false,
            y_max_closed: false,
            z_min_closed: false,
            z_max_closed: false,
        }
    }

    pub const fn to_bitmask(self) -> u32 {
        (self.x_min_closed as u32)
            | ((self.x_max_closed as u32) << 1)
            | ((self.y_min_closed as u32) << 2)
            | ((self.y_max_closed as u32) << 3)
            | ((self.z_min_closed as u32) << 4)
            | ((self.z_max_closed as u32) << 5)
    }
}

/// Real wall/surface adhesion & contact-angle friction parameters (solving Mantaflow's wall detachment).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AdhesionConfig {
    /// Enable wall/obstacle adhesion & wetting.
    pub enabled: bool,
    /// Characteristic adhesion acceleration scale `a0` (m/s^2). Higher = stronger clinging to vertical walls.
    pub strength: f32,
    /// Equilibrium contact angle in degrees (0 = super-hydrophilic, 25 = blood on glass, 65 = parchment, 120 = hydrophobic).
    pub contact_angle_deg: f32,
    /// Static Coulomb friction coefficient `mu_s` against obstacle walls.
    pub wall_friction: f32,
    /// Kinetic/static friction ratio (`mu_k / mu_s`, typically 0.65..0.85).
    pub kinetic_friction_ratio: f32,
    /// Tangential yield stress (Pa) that must be exceeded before a clinging film starts creeping downward.
    pub yield_stress: f32,
    /// Normal separation velocity scale `v_detach` (m/s) above which adhesion releases cleanly without rubber-banding.
    pub detach_velocity: f32,
    /// Gravity-aligned mobility anisotropy (0 = isotropic, 0.35 = organic downward rivulets).
    pub rivulet_anisotropy: f32,
    /// Spatial width of the adhesion band around obstacle SDFs in voxels (typically 1.5..3.5).
    pub band_voxels: f32,
    /// Deterministic spatial contact-line pinning noise amplitude (0..0.6) to break up uniform sheets into drips.
    pub pin_noise: f32,
}

impl Default for AdhesionConfig {
    fn default() -> Self {
        Self::arterial_blood()
    }
}

impl AdhesionConfig {
    pub fn water() -> Self {
        Self {
            enabled: true,
            strength: 2.5,
            contact_angle_deg: 55.0,
            wall_friction: 0.15,
            kinetic_friction_ratio: 0.8,
            yield_stress: 0.2,
            detach_velocity: 0.8,
            rivulet_anisotropy: 0.2,
            band_voxels: 1.5,
            pin_noise: 0.1,
        }
    }

    pub fn arterial_blood() -> Self {
        Self {
            enabled: true,
            strength: 18.0,
            contact_angle_deg: 28.0,
            wall_friction: 0.85,
            kinetic_friction_ratio: 0.7,
            yield_stress: 4.5,
            detach_velocity: 1.4,
            rivulet_anisotropy: 0.38,
            band_voxels: 2.5,
            pin_noise: 0.25,
        }
    }

    pub fn thick_blood() -> Self {
        Self {
            enabled: true,
            strength: 28.0,
            contact_angle_deg: 22.0,
            wall_friction: 1.35,
            kinetic_friction_ratio: 0.65,
            yield_stress: 12.0,
            detach_velocity: 1.8,
            rivulet_anisotropy: 0.45,
            band_voxels: 3.0,
            pin_noise: 0.35,
        }
    }

    pub fn ooze() -> Self {
        Self {
            enabled: true,
            strength: 35.0,
            contact_angle_deg: 18.0,
            wall_friction: 1.8,
            kinetic_friction_ratio: 0.6,
            yield_stress: 22.0,
            detach_velocity: 2.2,
            rivulet_anisotropy: 0.3,
            band_voxels: 3.0,
            pin_noise: 0.4,
        }
    }

    pub fn honey() -> Self {
        Self {
            enabled: true,
            strength: 24.0,
            contact_angle_deg: 30.0,
            wall_friction: 1.2,
            kinetic_friction_ratio: 0.75,
            yield_stress: 6.0,
            detach_velocity: 1.5,
            rivulet_anisotropy: 0.25,
            band_voxels: 2.5,
            pin_noise: 0.15,
        }
    }

    pub fn validate(&self) -> FluidResult<()> {
        check_finite_range("adhesion.strength", self.strength, 0.0, 1e4)?;
        check_finite_range(
            "adhesion.contact_angle_deg",
            self.contact_angle_deg,
            0.0,
            180.0,
        )?;
        check_finite_range("adhesion.wall_friction", self.wall_friction, 0.0, 100.0)?;
        check_finite_range(
            "adhesion.kinetic_friction_ratio",
            self.kinetic_friction_ratio,
            0.0,
            1.0,
        )?;
        check_finite_range("adhesion.yield_stress", self.yield_stress, 0.0, 1e5)?;
        check_finite_range("adhesion.detach_velocity", self.detach_velocity, 1e-4, 1e4)?;
        check_finite_range(
            "adhesion.rivulet_anisotropy",
            self.rivulet_anisotropy,
            0.0,
            0.95,
        )?;
        check_finite_range("adhesion.band_voxels", self.band_voxels, 0.25, 16.0)?;
        check_finite_range("adhesion.pin_noise", self.pin_noise, 0.0, 1.0)?;
        Ok(())
    }
}

/// Surface foam generated from trapped air, crests, edges and vorticity.
///
/// Foam is subordinate to `WhitewaterConfig.enabled`: whitewater is the master
/// switch for all secondary spray/foam/bubble particles.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FoamConfig {
    pub enabled: bool,
    pub tint: [f32; 3],
    /// Rate at which crest/edge air is trapped into foam (s^-1).
    pub trapped_air_rate: f32,
    /// Exsolution events per occupied surface cell per second in a
    /// carbonated liquid. Zero for unpressurised fluids.
    #[serde(skip_serializing_if = "zero_rate")]
    pub nucleation_rate: f32,
    /// Dimensionless crest curvature/height threshold for foam generation.
    pub crest_threshold: f32,
    /// Affinity of foam particles for wet edges/sheets.
    pub edge_affinity: f32,
    /// Minimum edge shear speed for foam detachment (m/s).
    pub edge_shear_threshold: f32,
    /// Vorticity threshold above which turbulent foam is generated (s^-1).
    pub vorticity_threshold: f32,
    /// Bubble clumping/coalescence strength in 0..=1.
    pub clumping: f32,
    /// Foam dissolve rate (s^-1), the inverse of nominal foam lifetime.
    pub dissolve_rate_s: f32,
    /// Characteristic bubble radius in millimetres.
    pub bubble_radius_mm: f32,
}

fn zero_rate(x: &f32) -> bool {
    *x == 0.
}

impl Default for FoamConfig {
    fn default() -> Self {
        Self::from_preset(LiquidPreset::Water)
    }
}

impl FoamConfig {
    /// Shared by the support clip and Blender's Points to Volume node.
    pub fn voxel_pitch(&self, dx: f32) -> f32 {
        (0.08 * dx).max(0.00016 * self.bubble_radius_mm)
    }

    pub fn from_preset(preset: LiquidPreset) -> Self {
        let water = Self {
            enabled: true,
            tint: [0.93, 0.96, 0.98],
            trapped_air_rate: 18.0,
            nucleation_rate: 0.,
            crest_threshold: 0.3,
            edge_affinity: 1.5,
            edge_shear_threshold: 0.4,
            vorticity_threshold: 30.0,
            clumping: 0.55,
            dissolve_rate_s: 0.8,
            bubble_radius_mm: 0.6,
        };
        match preset {
            LiquidPreset::Water => water,
            LiquidPreset::ArterialBlood => Self {
                enabled: false,
                tint: [0.82, 0.68, 0.68],
                trapped_air_rate: 14.0,
                crest_threshold: 0.26,
                edge_affinity: 1.8,
                edge_shear_threshold: 0.52,
                vorticity_threshold: 40.0,
                clumping: 0.65,
                dissolve_rate_s: 0.65,
                bubble_radius_mm: 0.45,
                ..water
            },
            LiquidPreset::ThickBlood => Self {
                tint: [0.72, 0.56, 0.56],
                trapped_air_rate: 10.0,
                crest_threshold: 0.32,
                edge_affinity: 2.0,
                edge_shear_threshold: 0.62,
                vorticity_threshold: 45.0,
                clumping: 0.75,
                dissolve_rate_s: 0.5,
                bubble_radius_mm: 0.38,
                ..water
            },
            LiquidPreset::Milk => Self {
                tint: [0.98, 0.96, 0.91],
                trapped_air_rate: 20.0,
                crest_threshold: 0.28,
                edge_affinity: 1.6,
                edge_shear_threshold: 0.42,
                vorticity_threshold: 32.0,
                clumping: 0.7,
                dissolve_rate_s: 0.72,
                bubble_radius_mm: 0.52,
                ..water
            },
            LiquidPreset::Slime
            | LiquidPreset::Ooze
            | LiquidPreset::Honey
            | LiquidPreset::Oil
            | LiquidPreset::Mercury => {
                let mut foam = water;
                foam.enabled = false;
                foam
            }
            LiquidPreset::Custom => water,
        }
    }

    pub fn validate(&self) -> FluidResult<()> {
        for (i, &c) in self.tint.iter().enumerate() {
            check_finite_range(&format!("foam.tint[{i}]"), c, 0.0, 1.0)?;
        }
        check_finite_range("foam.nucleation_rate", self.nucleation_rate, 0., 1000.)?;
        check_finite_range("foam.trapped_air_rate", self.trapped_air_rate, 0.0, 1e4)?;
        check_finite_range("foam.crest_threshold", self.crest_threshold, 0.0, 100.0)?;
        check_finite_range("foam.edge_affinity", self.edge_affinity, 0.0, 1e3)?;
        check_finite_range(
            "foam.edge_shear_threshold",
            self.edge_shear_threshold,
            0.0,
            1e4,
        )?;
        check_finite_range(
            "foam.vorticity_threshold",
            self.vorticity_threshold,
            0.0,
            1e5,
        )?;
        check_finite_range("foam.clumping", self.clumping, 0.0, 1.0)?;
        check_finite_range("foam.dissolve_rate_s", self.dissolve_rate_s, 1e-5, 1e5)?;
        check_finite_range("foam.bubble_radius_mm", self.bubble_radius_mm, 1e-4, 1e3)?;
        Ok(())
    }
}

/// Liquid rheology, surface tension, and APIC/FLIP solver settings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct LiquidConfig {
    pub preset: LiquidPreset,
    /// Rest fluid density in kg/m^3 (water ~1000, blood ~1060, honey ~1420).
    pub rest_density: f32,
    /// Weak-compressibility bulk modulus (Pa) used in Tait EOS safeguard.
    pub bulk_modulus: f32,
    /// Dynamic viscosity (Pa.s) — handled unconditionally stably via implicit Red-Black Gauss-Seidel.
    pub viscosity: f32,
    /// Optional Carreau–Yasuda plateaus (Pa·s).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub viscosity_zero: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub viscosity_inf: Option<f32>,
    /// Relaxation time in seconds; zero selects the legacy power law.
    #[serde(default, skip_serializing_if = "is_zero_time")]
    pub relaxation_s: f32,
    /// Flow index n for either constitutive law (1 = constant viscosity).
    pub shear_thinning_index: f32,
    /// Bingham plastic bulk yield stress (Pa) for thick blood/mud/ooze.
    pub yield_stress: f32,
    /// Surface tension coefficient (N/m: water 0.072, blood 0.058).
    pub surface_tension: f32,
    /// APIC/FLIP blend factor (0.0 = pure APIC, 0.95 = FLIP-dominant; 1.0 = FLIP velocity increments).
    pub flip_ratio: f32,
    /// SOR sweep budget. V6 maps this to multigrid V-cycles; 0 disables projection.
    pub pressure_iters: u32,
    /// SOR relaxation factor `omega` in (1.0, 1.95).
    pub sor_omega: f32,
    /// Number of implicit viscous diffusion sweeps per substep.
    pub viscosity_iters: u32,
    /// Maximum particles allowed in the GPU particle buffer.
    pub max_particles: u32,
    /// Auto selects the grid-interior solver for million-slot liquid
    /// budgets. Set explicitly for smaller experiments or fixed-count FLIP.
    pub narrow_band: Option<bool>,
    /// Target marker density in the particle collar (per pressure cell).
    pub surface_particles_per_cell: u32,
    /// Enable Morton / Z-order spatial sorting of particles for L1/L2 cache locality.
    pub enable_morton_sort: bool,
    /// Wall/obstacle adhesion & wetting model.
    pub adhesion: AdhesionConfig,
    /// Secondary whitewater (spray, foam, bubbles) configuration.
    pub whitewater: WhitewaterConfig,
    /// Foam generation/dissolve configuration. Whitewater is the master switch.
    pub foam: FoamConfig,
    /// Sparse 8^3 brick-grid execution settings.
    #[serde(default, skip_serializing_if = "SparseGridConfig::is_default")]
    pub sparse: SparseGridConfig,
    /// Surfactant/mixing rate (s^-1, 0 disables component mixing).
    pub mixing_rate: f32,
    /// Meter continuous jets by the positive nozzle-relative normal flux.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub metered_inlet: bool,
    /// Seed continuous jets after the step of each frame, metered, with a
    /// plug one frame of travel long: every sampled frame shows the column
    /// leaving the jet origin, and nothing is ever seeded behind it.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub lip_inlet: bool,
    /// Opt in to the multigrid, particle and surface quality path.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub v6: bool,
}

/// Default capacity, independent of the number emitted or actually resident.
pub const DEFAULT_PARTICLES: u32 = 4_000_000;

fn is_zero_time(seconds: &f32) -> bool {
    *seconds == 0.
}

impl Default for LiquidConfig {
    fn default() -> Self {
        Self::from_preset(LiquidPreset::ArterialBlood)
    }
}

impl LiquidConfig {
    /// V6 gates all secondary resources on foam. The legacy arterial recipe
    /// retains its independent spray for existing bakes.
    pub fn uses_whitewater(&self) -> bool {
        self.whitewater.enabled
            && self.whitewater.max_particles > 0
            && (self.foam.enabled || (!self.v6 && self.preset == LiquidPreset::ArterialBlood))
    }

    pub fn uses_foam(&self) -> bool {
        self.uses_whitewater() && self.foam.enabled
    }

    /// Incomplete or reversed plateaus retain the original constitutive law.
    pub fn carreau(&self) -> Option<(f32, f32, f32)> {
        let (zero, inf) = (self.viscosity_zero?, self.viscosity_inf?);
        (zero > inf && inf > 0. && self.relaxation_s > 0.).then_some((zero, inf, self.relaxation_s))
    }

    /// Dynamic viscosity before the separate regularized yield stress (Pa·s).
    pub fn shear_viscosity(&self, rate: f32) -> f32 {
        let n = self.shear_thinning_index;
        if let Some((zero, inf, seconds)) = self.carreau() {
            let x = rate.abs().min(1e19 / seconds.max(1.)) * seconds;
            return (inf + (zero - inf) * (1. + x * x).powf((n - 1.) * 0.5)).clamp(inf, zero);
        }
        if n == 1. {
            return self.viscosity;
        }
        let regular = (rate * rate + 0.04).sqrt();
        (self.viscosity * regular.powf(n - 1.))
            .clamp(0.1 * self.viscosity, (64. * self.viscosity).min(1e5))
    }

    pub fn uses_narrow_band(&self) -> bool {
        self.narrow_band.unwrap_or(self.max_particles >= 1_000_000)
    }

    pub fn from_preset(preset: LiquidPreset) -> Self {
        match preset {
            LiquidPreset::Water => Self {
                preset,
                rest_density: 1000.0,
                bulk_modulus: 4000.0,
                viscosity: 0.001,
                viscosity_zero: None,
                viscosity_inf: None,
                relaxation_s: 0.,
                shear_thinning_index: 1.0,
                yield_stress: 0.0,
                surface_tension: 0.072,
                flip_ratio: 0.12,
                pressure_iters: 24,
                sor_omega: 1.72,
                viscosity_iters: 2,
                max_particles: DEFAULT_PARTICLES,
                narrow_band: None,
                surface_particles_per_cell: 12,
                enable_morton_sort: true,
                adhesion: AdhesionConfig::water(),
                whitewater: WhitewaterConfig::default(),
                foam: FoamConfig::from_preset(preset),
                mixing_rate: 0.0,
                metered_inlet: false,
                lip_inlet: false,
                v6: false,
                sparse: SparseGridConfig::default(),
            },
            LiquidPreset::ArterialBlood => Self {
                preset,
                rest_density: 1060.0,
                bulk_modulus: 4500.0,
                // Retain more filament motion as the high-shear rim thins.
                viscosity: 0.0045,
                viscosity_zero: Some(0.056),
                viscosity_inf: Some(0.0035),
                relaxation_s: 3.31,
                shear_thinning_index: 0.357,
                yield_stress: 1.2,
                surface_tension: 0.058,
                flip_ratio: 0.73,
                pressure_iters: 24,
                sor_omega: 1.72,
                viscosity_iters: 1,
                max_particles: DEFAULT_PARTICLES,
                narrow_band: None,
                surface_particles_per_cell: 12,
                enable_morton_sort: true,
                adhesion: AdhesionConfig::arterial_blood(),
                whitewater: WhitewaterConfig {
                    velocity_threshold: 1.25,
                    crest_threshold: 0.085,
                    ..WhitewaterConfig::blood_splatter()
                },
                foam: FoamConfig::from_preset(preset),
                mixing_rate: 0.0,
                metered_inlet: false,
                lip_inlet: false,
                v6: false,
                sparse: SparseGridConfig::default(),
            },
            LiquidPreset::ThickBlood => Self {
                preset,
                rest_density: 1080.0,
                bulk_modulus: 5000.0,
                viscosity: 0.35,
                viscosity_zero: Some(0.45),
                viscosity_inf: Some(0.018),
                relaxation_s: 4.5,
                shear_thinning_index: 0.32,
                yield_stress: 8.0,
                surface_tension: 0.064,
                flip_ratio: 0.04,
                pressure_iters: 24,
                sor_omega: 1.7,
                viscosity_iters: 8,
                max_particles: DEFAULT_PARTICLES,
                narrow_band: None,
                surface_particles_per_cell: 12,
                enable_morton_sort: true,
                adhesion: AdhesionConfig::thick_blood(),
                whitewater: WhitewaterConfig::blood_splatter(),
                foam: FoamConfig::from_preset(preset),
                mixing_rate: 0.0,
                metered_inlet: false,
                lip_inlet: false,
                v6: false,
                sparse: SparseGridConfig::default(),
            },
            LiquidPreset::Ooze => Self {
                preset,
                rest_density: 1250.0,
                bulk_modulus: 5500.0,
                viscosity: 2.5,
                viscosity_zero: None,
                viscosity_inf: None,
                relaxation_s: 0.,
                shear_thinning_index: 0.6,
                yield_stress: 12.0,
                surface_tension: 0.08,
                flip_ratio: 0.02,
                pressure_iters: 20,
                sor_omega: 1.65,
                viscosity_iters: 12,
                max_particles: DEFAULT_PARTICLES,
                narrow_band: None,
                surface_particles_per_cell: 12,
                enable_morton_sort: true,
                adhesion: AdhesionConfig::ooze(),
                whitewater: WhitewaterConfig {
                    enabled: false,
                    ..WhitewaterConfig::default()
                },
                foam: FoamConfig::from_preset(preset),
                mixing_rate: 0.0,
                metered_inlet: false,
                lip_inlet: false,
                v6: false,
                sparse: SparseGridConfig::default(),
            },
            LiquidPreset::Honey => Self {
                preset,
                rest_density: 1420.0,
                bulk_modulus: 6000.0,
                viscosity: 6.0,
                viscosity_zero: None,
                viscosity_inf: None,
                relaxation_s: 0.,
                shear_thinning_index: 0.95,
                yield_stress: 0.5,
                surface_tension: 0.068,
                flip_ratio: 0.02,
                pressure_iters: 20,
                sor_omega: 1.65,
                viscosity_iters: 14,
                max_particles: DEFAULT_PARTICLES,
                narrow_band: None,
                surface_particles_per_cell: 12,
                enable_morton_sort: true,
                adhesion: AdhesionConfig::honey(),
                whitewater: WhitewaterConfig {
                    enabled: false,
                    ..WhitewaterConfig::default()
                },
                foam: FoamConfig::from_preset(preset),
                mixing_rate: 0.0,
                metered_inlet: false,
                lip_inlet: false,
                v6: false,
                sparse: SparseGridConfig::default(),
            },
            LiquidPreset::Slime => Self {
                preset,
                rest_density: 1080.,
                viscosity: 0.68,
                shear_thinning_index: 0.51,
                yield_stress: 4.8,
                surface_tension: 0.052,
                flip_ratio: 0.09,
                viscosity_iters: 9,
                adhesion: AdhesionConfig {
                    strength: 20.,
                    contact_angle_deg: 36.,
                    ..AdhesionConfig::ooze()
                },
                ..Self::from_preset(LiquidPreset::Ooze)
            },
            LiquidPreset::Oil => Self {
                preset,
                rest_density: 895.,
                viscosity: 0.077,
                shear_thinning_index: 1.,
                yield_stress: 0.,
                surface_tension: 0.031,
                flip_ratio: 0.21,
                viscosity_iters: 5,
                adhesion: AdhesionConfig {
                    strength: 7.,
                    contact_angle_deg: 18.,
                    ..AdhesionConfig::water()
                },
                foam: FoamConfig::from_preset(preset),
                whitewater: WhitewaterConfig {
                    enabled: false,
                    ..Default::default()
                },
                ..Self::from_preset(LiquidPreset::Water)
            },
            LiquidPreset::Milk => Self {
                preset,
                rest_density: 1030.,
                viscosity: 0.002,
                shear_thinning_index: 0.99,
                yield_stress: 0.,
                surface_tension: 0.048,
                flip_ratio: 0.28,
                viscosity_iters: 2,
                adhesion: AdhesionConfig {
                    strength: 5.,
                    contact_angle_deg: 42.,
                    ..AdhesionConfig::water()
                },
                whitewater: WhitewaterConfig {
                    velocity_threshold: 1.4,
                    crest_threshold: 0.19,
                    ..Default::default()
                },
                foam: FoamConfig::from_preset(preset),
                ..Self::from_preset(LiquidPreset::Water)
            },
            LiquidPreset::Mercury => Self {
                preset,
                rest_density: 13534.,
                viscosity: 0.00153,
                surface_tension: 0.485,
                adhesion: AdhesionConfig {
                    enabled: false,
                    contact_angle_deg: 140.,
                    ..AdhesionConfig::water()
                },
                foam: FoamConfig::from_preset(preset),
                whitewater: WhitewaterConfig {
                    enabled: false,
                    ..Default::default()
                },
                ..Self::from_preset(LiquidPreset::Water)
            },
            LiquidPreset::Custom => Self {
                preset,
                ..Self::from_preset(LiquidPreset::Water)
            },
        }
    }

    pub fn validate(&self) -> FluidResult<()> {
        check_finite_range("liquid.rest_density", self.rest_density, 1.0, 1e5)?;
        check_finite_range("liquid.bulk_modulus", self.bulk_modulus, 1.0, 1e8)?;
        check_finite_range("liquid.viscosity", self.viscosity, 0.0, 1e4)?;
        for (name, value) in [
            ("liquid.viscosity_zero", self.viscosity_zero),
            ("liquid.viscosity_inf", self.viscosity_inf),
        ] {
            if let Some(mu) = value {
                check_finite_range(name, mu, 0., 1e4)?;
            }
        }
        check_finite_range("liquid.relaxation_s", self.relaxation_s, 0., 1e6)?;
        check_finite_range(
            "liquid.shear_thinning_index",
            self.shear_thinning_index,
            0.1,
            2.0,
        )?;
        check_finite_range("liquid.yield_stress", self.yield_stress, 0.0, 1e5)?;
        check_finite_range("liquid.surface_tension", self.surface_tension, 0.0, 10.0)?;
        check_finite_range("liquid.flip_ratio", self.flip_ratio, 0.0, 1.0)?;
        check_finite_range("liquid.sor_omega", self.sor_omega, 0.5, 1.98)?;
        if self.surface_particles_per_cell == 0 {
            return Err(FluidError::InvalidConfig(
                "surface_particles_per_cell must be >= 1".into(),
            ));
        }
        if self.max_particles == 0 {
            return Err(FluidError::InvalidConfig(
                "liquid.max_particles must be >= 1".into(),
            ));
        }
        self.adhesion.validate()?;
        self.whitewater.validate()?;
        self.foam.validate()?;
        check_finite_range("liquid.mixing_rate", self.mixing_rate, 0.0, 1e5)?;
        self.sparse.validate()?;
        Ok(())
    }
}

/// Secondary spray, foam & bubble particle configuration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WhitewaterConfig {
    pub enabled: bool,
    pub max_particles: u32,
    pub velocity_threshold: f32,
    pub crest_threshold: f32,
    pub air_drag: f32,
    pub lifetime_s: f32,
    /// Radius in metres. Independent of the particle support radius.
    pub radius_min_m: f32,
    pub radius_max_m: f32,
    /// Spray torn off a fast free surface by the air. A free jet has no
    /// crest and no impact, so without this it sheds nothing until it lands.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub air_shear: Option<AirShearConfig>,
}

/// Aerodynamic stripping of a free surface: the atomisation of a hose jet.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AirShearConfig {
    /// Drops per surface cell per second once fully developed (s^-1).
    pub rate: f32,
    /// Gas Weber number `1.2 |v - wind|² dx / surface_tension` at which
    /// stripping starts; it is fully developed at four times this.
    pub weber: f32,
    /// Share of its slip against the air that a drop gets along the outward
    /// normal. The drag (`air_drag`, by radius) then opens the cone.
    pub eject: f32,
}

impl Default for AirShearConfig {
    fn default() -> Self {
        Self {
            rate: 60.0,
            weber: 40.0,
            eject: 0.12,
        }
    }
}

impl AirShearConfig {
    pub fn validate(&self) -> FluidResult<()> {
        check_finite_range("whitewater.air_shear.rate", self.rate, 0.0, 512.0)?;
        check_finite_range("whitewater.air_shear.weber", self.weber, 0.01, 1e6)?;
        check_finite_range("whitewater.air_shear.eject", self.eject, 0.0, 2.0)
    }
}

impl Default for WhitewaterConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_particles: 100_000,
            velocity_threshold: 2.5,
            crest_threshold: 0.35,
            air_drag: 0.45,
            lifetime_s: 1.5,
            radius_min_m: 0.00009,
            radius_max_m: 0.0011,
            air_shear: None,
        }
    }
}

impl WhitewaterConfig {
    pub fn blood_splatter() -> Self {
        Self {
            enabled: true,
            max_particles: 80_000,
            velocity_threshold: 1.55,
            crest_threshold: 0.145,
            air_drag: 0.25,
            lifetime_s: 2.0,
            radius_min_m: 0.00012,
            radius_max_m: 0.00125,
            air_shear: None,
        }
    }

    pub fn validate(&self) -> FluidResult<()> {
        check_finite_range("whitewater.radius_min_m", self.radius_min_m, 0.000001, 0.1)?;
        check_finite_range(
            "whitewater.radius_max_m",
            self.radius_max_m,
            self.radius_min_m,
            0.1,
        )?;
        check_finite_range(
            "whitewater.velocity_threshold",
            self.velocity_threshold,
            0.0,
            1e4,
        )?;
        check_finite_range(
            "whitewater.crest_threshold",
            self.crest_threshold,
            0.0,
            100.0,
        )?;
        check_finite_range("whitewater.air_drag", self.air_drag, 0.0, 100.0)?;
        check_finite_range("whitewater.lifetime_s", self.lifetime_s, 0.01, 600.0)?;
        if let Some(shear) = &self.air_shear {
            shear.validate()?;
        }
        Ok(())
    }
}

/// EmberGen-class GPU gas, smoke, fire & explosion parameters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GasConfig {
    pub preset: GasPreset,
    /// Gravity soot drag factor (`alpha`, pulls heavy smoke downward).
    pub buoyancy_alpha: f32,
    /// Thermal buoyancy lift factor (`beta`, pushes hot gas upward).
    pub buoyancy_beta: f32,
    /// Ambient temperature in Kelvin (default 300 K).
    pub ambient_temp_k: f32,
    /// Vorticity confinement strength (`epsilon`, 0.0..20.0).
    pub vorticity: f32,
    /// Smoke density dissipation rate (1/s).
    pub density_dissipation: f32,
    /// Linear temperature cooling rate (1/s).
    pub temp_cooling: f32,
    /// Radiative T^4 cooling coefficient.
    pub radiative_cooling: f32,
    /// Fuel dissipation rate (1/s).
    pub fuel_dissipation: f32,
    /// Flame decay rate (1/s).
    pub flame_dissipation: f32,
    /// Ignition threshold temperature in Kelvin (e.g. 520 K).
    pub ignition_temp_k: f32,
    /// Fuel burn rate (1/s).
    pub burn_rate: f32,
    /// Temperature increase (K) per unit fuel burned.
    pub heat_release_k: f32,
    /// Smoke soot density generated per unit fuel burned.
    pub soot_rate: f32,
    /// Volumetric explosive divergence expansion (`div(u) = S_burn`) per unit fuel burned.
    pub expansion_rate: f32,
    /// Velocity damping rate (1/s).
    pub velocity_damping: f32,
    /// Pressure projection SOR iterations per substep.
    pub pressure_iters: u32,
    /// SOR relaxation factor `omega`.
    pub sor_omega: f32,
    /// Use MacCormack/BFECC clamped advection (true = razor-sharp curls; false = 1st-order semi-Lagrangian).
    pub maccormack: bool,
}

impl Default for GasConfig {
    fn default() -> Self {
        Self::from_preset(GasPreset::Fire)
    }
}

impl GasConfig {
    pub fn from_preset(preset: GasPreset) -> Self {
        match preset {
            GasPreset::Smoke => Self {
                preset,
                buoyancy_alpha: 0.15,
                buoyancy_beta: 0.015,
                ambient_temp_k: 300.0,
                vorticity: 4.5,
                density_dissipation: 0.08,
                temp_cooling: 0.35,
                radiative_cooling: 1e-11,
                fuel_dissipation: 0.5,
                flame_dissipation: 2.0,
                ignition_temp_k: 900.0,
                burn_rate: 0.0,
                heat_release_k: 0.0,
                soot_rate: 0.0,
                expansion_rate: 0.0,
                velocity_damping: 0.04,
                pressure_iters: 24,
                sor_omega: 1.72,
                maccormack: true,
            },
            GasPreset::Fire => Self {
                preset,
                buoyancy_alpha: 0.08,
                buoyancy_beta: 0.028,
                ambient_temp_k: 300.0,
                vorticity: 6.0,
                density_dissipation: 0.18,
                temp_cooling: 0.55,
                radiative_cooling: 2.5e-10,
                fuel_dissipation: 0.15,
                flame_dissipation: 2.4,
                ignition_temp_k: 500.0,
                burn_rate: 3.5,
                heat_release_k: 1850.0,
                soot_rate: 1.35,
                expansion_rate: 1.8,
                velocity_damping: 0.03,
                pressure_iters: 24,
                sor_omega: 1.72,
                maccormack: true,
            },
            GasPreset::Explosion => Self {
                preset,
                buoyancy_alpha: 0.05,
                buoyancy_beta: 0.035,
                ambient_temp_k: 300.0,
                vorticity: 9.5,
                density_dissipation: 0.12,
                temp_cooling: 0.45,
                radiative_cooling: 3.0e-10,
                fuel_dissipation: 0.08,
                flame_dissipation: 1.8,
                ignition_temp_k: 450.0,
                burn_rate: 7.5,
                heat_release_k: 2600.0,
                soot_rate: 2.2,
                expansion_rate: 6.5,
                velocity_damping: 0.02,
                pressure_iters: 28,
                sor_omega: 1.74,
                maccormack: true,
            },
            GasPreset::Steam => Self {
                preset,
                buoyancy_alpha: 0.02,
                buoyancy_beta: 0.018,
                ambient_temp_k: 300.0,
                vorticity: 2.5,
                density_dissipation: 0.35,
                temp_cooling: 0.8,
                radiative_cooling: 1e-11,
                fuel_dissipation: 1.0,
                flame_dissipation: 4.0,
                ignition_temp_k: 1200.0,
                burn_rate: 0.0,
                heat_release_k: 0.0,
                soot_rate: 0.0,
                expansion_rate: 0.0,
                velocity_damping: 0.08,
                pressure_iters: 20,
                sor_omega: 1.7,
                maccormack: true,
            },
            GasPreset::Custom => Self::from_preset(GasPreset::Fire),
        }
    }

    pub fn validate(&self) -> FluidResult<()> {
        check_finite_range("gas.buoyancy_alpha", self.buoyancy_alpha, 0.0, 100.0)?;
        check_finite_range("gas.buoyancy_beta", self.buoyancy_beta, 0.0, 10.0)?;
        check_finite_range("gas.ambient_temp_k", self.ambient_temp_k, 1.0, 5000.0)?;
        check_finite_range("gas.vorticity", self.vorticity, 0.0, 100.0)?;
        check_finite_range(
            "gas.density_dissipation",
            self.density_dissipation,
            0.0,
            100.0,
        )?;
        check_finite_range("gas.temp_cooling", self.temp_cooling, 0.0, 100.0)?;
        check_finite_range("gas.radiative_cooling", self.radiative_cooling, 0.0, 1.0)?;
        check_finite_range("gas.fuel_dissipation", self.fuel_dissipation, 0.0, 100.0)?;
        check_finite_range("gas.flame_dissipation", self.flame_dissipation, 0.0, 100.0)?;
        check_finite_range("gas.ignition_temp_k", self.ignition_temp_k, 1.0, 10000.0)?;
        check_finite_range("gas.burn_rate", self.burn_rate, 0.0, 100.0)?;
        check_finite_range("gas.heat_release_k", self.heat_release_k, 0.0, 20000.0)?;
        check_finite_range("gas.soot_rate", self.soot_rate, 0.0, 100.0)?;
        check_finite_range("gas.expansion_rate", self.expansion_rate, 0.0, 100.0)?;
        check_finite_range("gas.velocity_damping", self.velocity_damping, 0.0, 100.0)?;
        check_finite_range("gas.sor_omega", self.sor_omega, 0.5, 1.98)?;
        Ok(())
    }
}

fn is_zero_f32(value: &f32) -> bool {
    *value == 0.0
}

/// Compression mode for `BFLD` v2 and `BSAT` v2 fluid cache files.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheCompression {
    /// Visually lossless quantization (`surface_dx / 1024` positions, `f16`
    /// velocities, per-column scaled `f16` scalars, parametric ballistic
    /// spheres, `meshopt` index coding, and Zstandard).
    #[default]
    VisuallyLossless,
    /// Bit-exact `f32` round-trip (SoA XOR-delta + byte-shuffle + Zstandard,
    /// exact 28-byte ballistic spheres, `meshopt` indices with exact corner
    /// rotation, and normal omission only when bit-exact).
    Lossless,
}

impl CacheCompression {
    /// Returns `true` when equal to [`CacheCompression::default`].
    #[must_use]
    pub const fn is_default(&self) -> bool {
        matches!(self, Self::VisuallyLossless)
    }
}

/// GPU surface meshing (Anisotropic PCA SDF + Narrow-Band Smoothing + Marching Cubes) config.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MeshingConfig {
    /// 1: base pitch; 2: sparse 8³ pages at half the pressure-grid pitch.
    pub surface_scale: u32,
    pub enabled: bool,
    /// Enable Yu & Turk anisotropic PCA kernel for razor-thin liquid sheets (zero blobby metaballs).
    pub anisotropic: bool,
    /// Maximum eigenvalue aspect ratio `kr` for anisotropic kernels (default 3.0).
    pub anisotropic_kr: f32,
    /// Particle splat radius in voxels (default 1.65).
    pub particle_radius_voxels: f32,
    /// Nominal isodensity (0.48); bounded volume matching follows filtering.
    pub iso_level: f32,
    /// Narrow-band SDF smoothing passes on GPU (default 3).
    pub sdf_smoothing_iters: u32,
    /// Morphological closing (dilate before, erode after) unit-radius steps
    /// for v6 liquids. `None` preserves the default (2 steps when
    /// `sdf_smoothing_iters > 0`, 0 otherwise). Set `Some(n)` to run closing
    /// even when `sdf_smoothing_iters == 0`, or `Some(0)` to disable it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub closing_iters: Option<u32>,
    /// Remove closed, oriented, edge-manifold connected components with
    /// negative signed volume (interior air cavities) after surface finishing,
    /// leaving exterior vertices, normals, ripples, and tendrils bit-for-bit
    /// untouched (default `false`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cull_interior_cavities: bool,
    /// Post-extraction Taubin volume-preserving mesh smoothing iterations (default 2).
    pub taubin_iters: u32,
    /// Optional error-bounded QEM mesh simplification threshold in surface
    /// voxels (`0.0` disables simplification).
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub simplify_error_voxels: f32,
    /// Maximum output vertices allocated on GPU (prevents OOM / device loss).
    pub max_vertices: u32,
    /// Maximum output triangles allocated on GPU.
    pub max_triangles: u32,
    /// Compute smooth vertex normals from SDF gradient.
    pub smooth_normals: bool,
}

impl Default for MeshingConfig {
    fn default() -> Self {
        Self {
            surface_scale: 2,
            enabled: true,
            anisotropic: true,
            anisotropic_kr: 3.0,
            particle_radius_voxels: 1.65,
            iso_level: 0.48,
            sdf_smoothing_iters: 3,
            closing_iters: None,
            cull_interior_cavities: false,
            taubin_iters: 2,
            simplify_error_voxels: 0.0,
            max_vertices: 3_000_000,
            max_triangles: 6_000_000,
            smooth_normals: true,
        }
    }
}

impl MeshingConfig {
    /// Effective morphological closing step count (dilate passes before SDF
    /// smoothing and matching erode passes after).
    #[must_use]
    pub const fn effective_closing_iters(&self) -> u32 {
        match self.closing_iters {
            Some(iters) => iters,
            None if self.sdf_smoothing_iters > 0 => 2,
            None => 0,
        }
    }

    pub fn validate(&self) -> FluidResult<()> {
        if !(1..=2).contains(&self.surface_scale) {
            return Err(FluidError::InvalidConfig(
                "meshing.surface_scale must be 1 or 2".into(),
            ));
        }
        check_finite_range("meshing.anisotropic_kr", self.anisotropic_kr, 1.0, 16.0)?;
        check_finite_range(
            "meshing.particle_radius_voxels",
            self.particle_radius_voxels,
            0.3,
            6.0,
        )?;
        check_finite_range("meshing.iso_level", self.iso_level, 0.01, 10.0)?;
        if !self.simplify_error_voxels.is_finite() || self.simplify_error_voxels < 0.0 {
            return Err(FluidError::InvalidConfig(
                "meshing.simplify_error_voxels must be finite and >= 0.0".into(),
            ));
        }
        if self.max_vertices == 0 {
            return Err(FluidError::InvalidConfig(
                "meshing.max_vertices must be >= 1".into(),
            ));
        }
        if self.max_triangles == 0 {
            return Err(FluidError::InvalidConfig(
                "meshing.max_triangles must be >= 1".into(),
            ));
        }
        Ok(())
    }
}

/// Sentinel `max_vram_bytes` value requesting automatic sizing from the GPU
/// adapter's actual device-local VRAM (no arbitrary 4 GiB cap). `0` is also
/// accepted as auto.
pub const AUTO_VRAM_BYTES: u64 = u64::MAX;

/// Computes the smallest uniform cell size (in metres) for which a dense grid
/// over `[domain_min, domain_max]` with `bytes_per_cell` fits inside
/// `limit_bytes` (optionally staggered `(nx+1)*(ny+1)*(nz+1)`).
#[must_use]
pub fn min_cell_size_for_binding(
    domain_min: [f32; 3],
    domain_max: [f32; 3],
    bytes_per_cell: u64,
    limit_bytes: u64,
    staggered: bool,
) -> f64 {
    let lx = f64::from((domain_max[0] - domain_min[0]).max(1e-4));
    let ly = f64::from((domain_max[1] - domain_min[1]).max(1e-4));
    let lz = f64::from((domain_max[2] - domain_min[2]).max(1e-4));
    let max_cells = (limit_bytes / bytes_per_cell.max(1)).max(1);
    let pad = u128::from(staggered);
    let fits = |dx: f64| -> bool {
        if !dx.is_finite() || dx <= 0.0 {
            return false;
        }
        let nx = (lx / dx).ceil().max(1.0) as u128 + pad;
        let ny = (ly / dx).ceil().max(1.0) as u128 + pad;
        let nz = (lz / dx).ceil().max(1.0) as u128 + pad;
        nx.saturating_mul(ny).saturating_mul(nz) <= u128::from(max_cells)
    };
    let mut lo = ((lx * ly * lz) / max_cells as f64).cbrt() * 0.9;
    let mut hi = lo.max(1e-4) * 1.25;
    while !fits(hi) && hi < 1e6 {
        lo = hi;
        hi *= 1.5;
    }
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        if fits(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

/// Formats an actionable smallest-cell-size hint for a grid buffer limit error.
#[must_use]
pub fn format_min_cell_hint(
    domain_min: [f32; 3],
    domain_max: [f32; 3],
    bytes_per_cell: u64,
    limit_bytes: u64,
    staggered: bool,
) -> String {
    let dx = min_cell_size_for_binding(
        domain_min,
        domain_max,
        bytes_per_cell,
        limit_bytes,
        staggered,
    );
    let grid: [u32; 3] = std::array::from_fn(|a| {
        let len = f64::from((domain_max[a] - domain_min[a]).max(1e-4));
        (len / dx).floor().max(f64::from(MIN_GRID_RES)) as u32
    });
    format!(
        "smallest uniform cell size that fits these bounds is {:.4} m ({:.2} cm, ~grid {grid:?})",
        dx,
        dx * 100.0
    )
}

/// VRAM budget and sparse brick pool guardrails.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MemoryBudgetConfig {
    /// Hard VRAM budget in bytes. Defaults to [`AUTO_VRAM_BYTES`] (auto-derived
    /// from the GPU adapter's actual device-local VRAM; `0` also selects auto).
    /// Set an explicit value `>= 16 MiB` to enforce a custom cap.
    pub max_vram_bytes: u64,
    /// Optional explicit cap on sparse active 8^3 bricks (0 = auto-derived from grid size & VRAM budget).
    pub max_sparse_bricks: u32,
}

impl MemoryBudgetConfig {
    /// Returns `true` when the VRAM budget should be derived from the live GPU adapter.
    #[must_use]
    pub const fn is_auto(self) -> bool {
        self.max_vram_bytes == 0 || self.max_vram_bytes == AUTO_VRAM_BYTES
    }

    /// Resolves this budget against an acquired GPU adapter's limits and VRAM.
    #[must_use]
    pub fn resolve(self, summary: &crate::gpu_context::GpuAdapterSummary) -> u64 {
        if self.is_auto() {
            summary.default_vram_budget_bytes()
        } else {
            self.max_vram_bytes
        }
    }
}

impl Default for MemoryBudgetConfig {
    fn default() -> Self {
        Self {
            max_vram_bytes: AUTO_VRAM_BYTES,
            max_sparse_bricks: 0,
        }
    }
}

/// A downstream region that must remain dry through the indicated
/// source frame (inclusive). Optional, independent of solid distance.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DryWitness {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub through: u32,
}

impl DryWitness {
    pub fn contains(&self, p: [f32; 3]) -> bool {
        (0..3).all(|i| p[i] >= self.min[i] && p[i] <= self.max[i])
    }
}

/// Sparse `8^3` brick grid execution settings on `LiquidConfig.sparse`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SparseGridConfig {
    pub enabled: bool,
    pub ghost_bricks: u32,
    pub sleep_frames: u32,
    pub sleep_speed_mps: f32,
    pub host_paging: bool,
    pub vram_target_bytes: u64,
}

impl Default for SparseGridConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            ghost_bricks: 1,
            sleep_frames: 0,
            sleep_speed_mps: 0.02,
            host_paging: true,
            vram_target_bytes: 0,
        }
    }
}

impl SparseGridConfig {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    pub fn validate(&self) -> FluidResult<()> {
        check_finite_min("sparse.sleep_speed_mps", self.sleep_speed_mps, 0.0)
    }
}

/// One explicit moving-window keyframe. Frame semantics mirror collider keyframes:
/// the center holds outside the keyed range and interpolates linearly between keys.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WindowKeyframe {
    pub frame: i32,
    pub center: [f32; 3],
}

impl Default for WindowKeyframe {
    fn default() -> Self {
        Self {
            frame: 0,
            center: [0.0; 3],
        }
    }
}

/// Moving-domain window configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WindowConfig {
    pub enabled: bool,
    pub keyframes: Vec<WindowKeyframe>,
    /// Center offset from the tracked target origin/bounds center, in metres.
    pub anchor_offset: [f32; 3],
    pub sponge_cells: u32,
    pub sponge_strength: f32,
    pub outflow_only: bool,
}

impl Default for WindowConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            keyframes: Vec::new(),
            anchor_offset: [0.0; 3],
            sponge_cells: 4,
            sponge_strength: 0.35,
            outflow_only: true,
        }
    }
}

impl WindowConfig {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Evaluate the window center at `frame`, or `None` when disabled or unkeyed.
    pub fn evaluate_center(&self, frame: f32) -> Option<[f32; 3]> {
        if !self.enabled || self.keyframes.is_empty() || !frame.is_finite() {
            return None;
        }
        let keys = &self.keyframes;
        let last = keys.len() - 1;
        let center = if frame <= keys[0].frame as f32 {
            keys[0].center
        } else if frame >= keys[last].frame as f32 {
            keys[last].center
        } else {
            let next = keys.partition_point(|k| (k.frame as f32) < frame);
            let b = &keys[next];
            let a = &keys[next - 1];
            let span = (b.frame - a.frame) as f32;
            let t = (frame - a.frame as f32) / span;
            [
                a.center[0] + (b.center[0] - a.center[0]) * t,
                a.center[1] + (b.center[1] - a.center[1]) * t,
                a.center[2] + (b.center[2] - a.center[2]) * t,
            ]
        };
        Some([
            center[0] + self.anchor_offset[0],
            center[1] + self.anchor_offset[1],
            center[2] + self.anchor_offset[2],
        ])
    }

    pub fn validate(&self) -> FluidResult<()> {
        for v in self.anchor_offset {
            if !v.is_finite() {
                return Err(FluidError::InvalidConfig(
                    "window.anchor_offset must be finite".into(),
                ));
            }
        }
        check_finite_min("window.sponge_strength", self.sponge_strength, 0.0)?;
        let mut previous: Option<i32> = None;
        for (i, key) in self.keyframes.iter().enumerate() {
            if let Some(prev) = previous
                && key.frame <= prev
            {
                return Err(FluidError::InvalidConfig(format!(
                    "window.keyframes[{i}].frame={} must be strictly greater than {prev}",
                    key.frame
                )));
            }
            if key.center.iter().any(|v| !v.is_finite()) {
                return Err(FluidError::InvalidConfig(format!(
                    "window.keyframes[{i}].center must be finite"
                )));
            }
            previous = Some(key.frame);
        }
        Ok(())
    }
}

/// Nested parent/child band coupling configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct NestedConfig {
    pub enabled: bool,
    pub band_cells: u32,
    pub relax_rate: f32,
    pub particles_per_cell: u32,
    pub parent_dir: Option<String>,
    pub export_dir: Option<String>,
}

impl Default for NestedConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            band_cells: 4,
            relax_rate: 0.65,
            particles_per_cell: 8,
            parent_dir: None,
            export_dir: None,
        }
    }
}

impl NestedConfig {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    pub fn validate(&self) -> FluidResult<()> {
        if self.band_cells == 0 {
            return Err(FluidError::InvalidConfig(
                "nested.band_cells must be >= 1".into(),
            ));
        }
        check_finite_range("nested.relax_rate", self.relax_rate, 0.0, 1.0)?;
        if self.particles_per_cell == 0 {
            return Err(FluidError::InvalidConfig(
                "nested.particles_per_cell must be >= 1".into(),
            ));
        }
        for (name, dir) in [
            ("nested.parent_dir", &self.parent_dir),
            ("nested.export_dir", &self.export_dir),
        ] {
            if let Some(path) = dir
                && path.trim().is_empty()
            {
                return Err(FluidError::InvalidConfig(format!(
                    "{name} must not be empty"
                )));
            }
        }
        Ok(())
    }
}

fn check_finite_min(name: &str, v: f32, min: f32) -> FluidResult<()> {
    if !v.is_finite() || v < min {
        return Err(FluidError::InvalidConfig(format!(
            "{name}={v} must be finite and >= {min}"
        )));
    }
    Ok(())
}

/// Top-level 3D fluid domain configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DomainConfig {
    pub mode: SolverMode,
    /// Grid resolution `[nx, ny, nz]` (each rounded/required in `8..=512`, multiple of 8 recommended).
    pub resolution: [u32; 3],
    /// World-space AABB minimum corner `[x, y, z]` in meters.
    pub domain_min: [f32; 3],
    /// World-space AABB maximum corner `[x, y, z]` in meters.
    pub domain_max: [f32; 3],
    /// Gravity vector in m/s^2 (Blender Z-up default: `[0.0, 0.0, -9.81]`).
    pub gravity: [f32; 3],
    /// Ambient wind velocity in m/s.
    pub wind: [f32; 3],
    /// Procedural vortex field strength (rad/s).
    pub vortex_strength: f32,
    /// Frames per second (default 24.0).
    pub fps: f32,
    /// Time scale multiplier (default 1.0).
    pub time_scale: f32,
    /// CFL safety factor (typically 0.4..0.8).
    pub cfl: f32,
    /// Minimum substeps per frame.
    pub min_substeps: u32,
    /// Maximum substeps per frame.
    pub max_substeps: u32,
    /// Maximum velocity clamp (m/s) preventing numerical explosions.
    pub max_speed: f32,
    /// Deterministic RNG seed for emitters & contact-line pinning.
    pub seed: u64,
    /// Domain boundary closed/open flags.
    pub boundaries: BoundaryMask,
    /// Liquid solver parameters.
    pub liquid: LiquidConfig,
    /// Fully resolved render settings. A raw solver need never create a shader.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub optics: Option<crate::materials::BeerLambertLiquidShader>,
    /// Gas/smoke/fire solver parameters.
    pub gas: GasConfig,
    /// Surface extraction / Marching Cubes parameters.
    pub meshing: MeshingConfig,
    /// VRAM & buffer guardrails.
    pub memory_budget: MemoryBudgetConfig,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dry_witness: Option<DryWitness>,
    /// Rigid local-to-world domain transform (identity by default).
    #[serde(default, skip_serializing_if = "DomainTransform::is_default")]
    pub transform: DomainTransform,
    /// Moving-window tracking configuration.
    #[serde(default, skip_serializing_if = "WindowConfig::is_default")]
    pub window: WindowConfig,
    /// Nested parent/child domain configuration.
    #[serde(default, skip_serializing_if = "NestedConfig::is_default")]
    pub nested: NestedConfig,
}

impl Default for DomainConfig {
    fn default() -> Self {
        Self {
            mode: SolverMode::Liquid,
            resolution: [128, 128, 128],
            domain_min: [-1.0, -1.0, 0.0],
            domain_max: [1.0, 1.0, 2.0],
            gravity: [0.0, 0.0, -9.81],
            wind: [0.0, 0.0, 0.0],
            vortex_strength: 0.0,
            fps: 24.0,
            time_scale: 1.0,
            cfl: 0.8,
            min_substeps: 1,
            max_substeps: 32,
            max_speed: 60.0,
            seed: 0xBA5E_F100_D00D,
            boundaries: BoundaryMask::all_closed(),
            liquid: LiquidConfig::default(),
            optics: None,
            gas: GasConfig::default(),
            meshing: MeshingConfig::default(),
            memory_budget: MemoryBudgetConfig::default(),
            dry_witness: None,
            transform: DomainTransform::identity(),
            window: WindowConfig::default(),
            nested: NestedConfig::default(),
        }
    }
}

/// Why a requested half-pitch surface was lowered to the pressure pitch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SurfaceFallback {
    #[error(
        "fine surface scratch ({samples} samples including halo, {bytes} bytes including page tables) exceeds GPU {name} ({limit} bytes)"
    )]
    Device {
        samples: u64,
        bytes: u64,
        name: &'static str,
        limit: u64,
    },
    #[error(
        "estimated scene allocation at scale 2 ({bytes} bytes) exceeds memory_budget.max_vram_bytes ({limit} bytes)"
    )]
    Budget { bytes: u64, limit: u64 },
}

impl SurfaceFallback {
    pub fn fix_hint(self) -> &'static str {
        match self {
            Self::Device { .. } => "Reduce domain resolution or set meshing.surface_scale: 1.",
            Self::Budget { .. } => {
                "Lower the resolution, set meshing.surface_scale: 1 or raise memory_budget.max_vram_bytes."
            }
        }
    }
}

impl DomainConfig {
    /// Uniform voxel size `dx` derived from the longest domain axis / resolution.
    pub fn voxel_size(&self) -> f32 {
        let sx = (self.domain_max[0] - self.domain_min[0]) / self.resolution[0].max(1) as f32;
        let sy = (self.domain_max[1] - self.domain_min[1]) / self.resolution[1].max(1) as f32;
        let sz = (self.domain_max[2] - self.domain_min[2]) / self.resolution[2].max(1) as f32;
        sx.max(sy).max(sz)
    }

    /// The pressure pitch, not an upsampled surface, determines which
    /// flow features can be resolved. Do not suggest a grid beyond the cap.
    pub fn resolution_warning(&self) -> Option<crate::session::SceneValidationIssue> {
        let dx = self.voxel_size();
        if self.mode == SolverMode::Gas || dx <= 0.025 * (1.0 + 1e-6) {
            return None;
        }
        let need: [u32; 3] = std::array::from_fn(|a| {
            (((self.domain_max[a] - self.domain_min[a]) / 0.025).ceil() as u32).max(MIN_GRID_RES)
        });
        let resolution = if need.iter().all(|n| *n <= MAX_GRID_RES) {
            format!(" to at least {need:?}")
        } else {
            format!(" (the current bounds need {need:?}; crop axes exceeding {MAX_GRID_RES})")
        };
        Some(crate::session::SceneValidationIssue {
            code: "COARSE_LIQUID_VOXEL".into(),
            message: format!(
                "voxel_mm = {:.3} exceeds 25 mm; thin liquid sheets and splash detail will be under-resolved",
                dx * 1000.0
            ),
            fix_hint: format!(
                "Tighten domain bounds or increase resolution{resolution} for voxel_mm <= 25. Use allow_coarse:true (CLI: --allow-coarse) only for a diagnostic preview."
            ),
        })
    }

    /// Total cell count `nx * ny * nz` checked for overflow.
    pub fn total_cells(&self) -> Option<u64> {
        let nx = self.resolution[0] as u64;
        let ny = self.resolution[1] as u64;
        let nz = self.resolution[2] as u64;
        nx.checked_mul(ny)?.checked_mul(nz)
    }

    /// Dense cell count `nx * ny * nz` (checked for overflow), even in sparse mode.
    pub fn dense_cell_count(&self) -> Option<u64> {
        self.total_cells()
    }

    /// World-space AABB of the domain bounds under `self.transform`.
    pub fn world_aabb(&self) -> ([f32; 3], [f32; 3]) {
        self.transform.world_aabb(self.domain_min, self.domain_max)
    }

    /// Brick grid dimensions `[ceil(nx/8), ceil(ny/8), ceil(nz/8)]`.
    pub fn brick_dims(&self) -> [u32; 3] {
        [
            self.resolution[0].div_ceil(BRICK_DIM),
            self.resolution[1].div_ceil(BRICK_DIM),
            self.resolution[2].div_ceil(BRICK_DIM),
        ]
    }

    /// Frame delta time in seconds (`time_scale / fps`).
    pub fn frame_dt(&self) -> f32 {
        self.time_scale / self.fps
    }

    /// Desired 8³ surface pool shared by preflight and allocation. Reserve
    /// one page per sixteen primary slots, bounded by the virtual grid.
    pub(crate) fn surface_pages(&self) -> u64 {
        let total = self
            .resolution
            .into_iter()
            .map(|n| u64::from(n.div_ceil(4)))
            .fold(1u64, u64::saturating_mul);
        total.min(u64::from(self.liquid.max_particles.div_ceil(16).max(2048)))
    }

    /// Estimate total GPU VRAM required by this configuration.
    ///
    /// Includes the MAC outer lattice, sort padding, full surface page
    /// pool, indexed MC outputs and their staging buffers. The device
    /// checks individual allocation and binding limits at initialization.
    pub fn estimate_vram_bytes(&self) -> u64 {
        self.bytes_at(self.effective_surface_scale(u64::MAX))
    }

    /// Lower only the surface lattice when its planned sparse pages would
    /// exceed either the scene budget or one adapter binding. Never shrink
    /// the MAC domain or silently publish a truncated surface.
    pub fn effective_surface_scale(&self, binding_limit: u64) -> u32 {
        if self.surface_fallback(binding_limit, u64::MAX).is_some() {
            1
        } else {
            self.meshing.surface_scale
        }
    }

    /// Use the same page count and byte layout as allocation. A hardware
    /// constraint takes precedence: buying more scene budget cannot fix it.
    pub fn surface_fallback(&self, binding: u64, buffer: u64) -> Option<SurfaceFallback> {
        if self.liquid.v6
            || self.meshing.surface_scale != 2
            || !self.meshing.enabled
            || self.mode == SolverMode::Gas
        {
            return None;
        }
        let samples = (self.surface_pages() + 1) * 512;
        let bytes = (samples * 16).saturating_add(self.page_header_bytes());
        let limit = binding.min(buffer);
        if bytes > limit && self.total_cells()?.saturating_mul(16) <= limit {
            return Some(SurfaceFallback::Device {
                samples,
                bytes,
                limit,
                name: if binding <= buffer {
                    "max_storage_buffer_binding_size"
                } else {
                    "max_buffer_size"
                },
            });
        }
        if self.memory_budget.is_auto() {
            return None;
        }
        let bytes = self.bytes_at(2);
        let limit = self.memory_budget.max_vram_bytes;
        (bytes > limit && self.bytes_at(1) < bytes)
            .then_some(SurfaceFallback::Budget { bytes, limit })
    }

    fn page_header_bytes(&self) -> u64 {
        let tiles = self
            .resolution
            .into_iter()
            .map(|n| u64::from(n.div_ceil(4)))
            .fold(1u64, u64::saturating_mul);
        tiles
            .saturating_add(self.surface_pages() + 1)
            .saturating_mul(4)
    }

    fn bytes_at(&self, scale: u32) -> u64 {
        let grid_bytes_per_cell: u64 = match self.mode {
            SolverMode::Liquid => LIQUID_GRID_BYTES_PER_CELL,
            SolverMode::Gas => GAS_GRID_BYTES_PER_CELL,
            SolverMode::Coupled => LIQUID_GRID_BYTES_PER_CELL + GAS_GRID_BYTES_PER_CELL,
        };
        let (cells, grid_bytes) = if self.liquid.sparse.enabled {
            // Sparse execution only keeps active 8^3 bricks resident; size the
            // footprint from the particle budget instead of the dense grid.
            let ppc = u64::from(self.liquid.surface_particles_per_cell.max(1));
            let active_cells =
                (u64::from(self.liquid.max_particles) / ppc).max(u64::from(BRICK_VOXELS));
            let bricks = active_cells.div_ceil(u64::from(BRICK_VOXELS));
            let occupied = bricks.saturating_mul(u64::from(BRICK_VOXELS));
            let mut grid = occupied.saturating_mul(grid_bytes_per_cell);
            if self.mode != SolverMode::Gas {
                grid = grid
                    .saturating_add(occupied.saturating_mul(80))
                    .saturating_add(crate::liquid_solver::COLLIDER_SLAB_BYTES);
            }
            (occupied, grid)
        } else {
            let dense_cells = self.total_cells().unwrap_or(u64::MAX);
            let mut grid = dense_cells.saturating_mul(grid_bytes_per_cell);
            if self.mode != SolverMode::Gas {
                let faces = self
                    .resolution
                    .into_iter()
                    .map(|n| u64::from(n) + 1)
                    .fold(1u64, u64::saturating_mul);
                grid = grid
                    .saturating_add(faces.saturating_sub(dense_cells).saturating_mul(80))
                    .saturating_add(crate::liquid_solver::COLLIDER_SLAB_BYTES);
            }
            (dense_cells, grid)
        };
        let particle_bytes = if matches!(self.mode, SolverMode::Liquid | SolverMode::Coupled) {
            let cap = u64::from(self.liquid.max_particles);
            let p = if self.liquid.uses_narrow_band() {
                // In-place compact/reseed: two indices per particle replace the
                // entire second particle array and power-of-two Morton padding.
                cap.saturating_mul(88)
                    .saturating_add(cells.saturating_mul(16))
                    .saturating_add(cells.max(cap).div_ceil(128).saturating_mul(16))
                    .saturating_add(64)
            } else if self.liquid.enable_morton_sort {
                cap.saturating_mul(160)
                    .saturating_add(cap.max(1).next_power_of_two().saturating_mul(8))
            } else {
                cap.saturating_mul(80)
            };
            let ww = if self.liquid.uses_whitewater() {
                (self.liquid.whitewater.max_particles as u64)
                    .saturating_mul(crate::liquid_solver::WHITEWATER_STRIDE)
            } else {
                0
            };
            p.saturating_add(ww)
        } else {
            0
        };
        let other = grid_bytes
            .saturating_add(particle_bytes)
            .saturating_add(crate::liquid_solver::v6_bytes(self));
        if self.liquid.v6 && scale == 2 && self.meshing.enabled && self.mode != SolverMode::Gas {
            return other.saturating_add(self.v6_surface_bytes(other));
        }
        let mesh_bytes = if self.meshing.enabled
            && matches!(self.mode, SolverMode::Liquid | SolverMode::Coupled)
        {
            let v = u64::from(self.meshing.max_vertices).saturating_mul(32);
            let t = u64::from(self.meshing.max_triangles).saturating_mul(12);
            let samples = if scale == 2 {
                self.surface_pages().saturating_add(1).saturating_mul(512)
            } else {
                cells
            };
            // 16 B fixed weights/edge slots, 2x4 B scalar ping-pong,
            // 16 B weighted velocity and 8 B active cells.
            samples
                .saturating_mul(48)
                .saturating_add(v.saturating_add(t).saturating_mul(2))
                .saturating_add(if scale == 2 {
                    self.page_header_bytes()
                } else {
                    0
                })
        } else {
            0
        };
        other.saturating_add(mesh_bytes)
    }

    /// Validate all fields strictly (rejecting NaN, Inf, zero/negative volumes, out-of-range caps, OOM).
    pub fn validate(&self) -> FluidResult<()> {
        if self.liquid.sparse.enabled {
            for (i, &r) in self.resolution.iter().enumerate() {
                if r < MIN_GRID_RES {
                    return Err(FluidError::InvalidConfig(format!(
                        "resolution[{i}]={r} must be >= {MIN_GRID_RES} in sparse mode"
                    )));
                }
            }
            self.total_cells().ok_or_else(|| {
                FluidError::InvalidConfig("resolution product overflows u64".into())
            })?;
        } else {
            for (i, &r) in self.resolution.iter().enumerate() {
                if !(MIN_GRID_RES..=MAX_GRID_RES).contains(&r) {
                    return Err(FluidError::InvalidConfig(format!(
                        "resolution[{i}]={r} must be in {MIN_GRID_RES}..={MAX_GRID_RES}"
                    )));
                }
            }
            let cells = self.total_cells().ok_or_else(|| {
                FluidError::InvalidConfig("resolution product overflows u64".into())
            })?;
            if cells > 134_217_728 {
                return Err(FluidError::InvalidConfig(format!(
                    "total cells {cells} exceeds 512^3 limit"
                )));
            }
        }
        for i in 0..3 {
            let lo = self.domain_min[i];
            let hi = self.domain_max[i];
            if !lo.is_finite() || !hi.is_finite() {
                return Err(FluidError::InvalidConfig(format!(
                    "domain bounds along axis {i} must be finite"
                )));
            }
            if hi - lo <= 1e-4 {
                return Err(FluidError::InvalidConfig(format!(
                    "domain extent along axis {i} must be > 1e-4 m (got min={lo}, max={hi})"
                )));
            }
            if hi - lo > 1e4 {
                return Err(FluidError::InvalidConfig(format!(
                    "domain extent along axis {i} exceeds 10,000 m"
                )));
            }
            if !self.gravity[i].is_finite() || self.gravity[i].abs() > 1e4 {
                return Err(FluidError::InvalidConfig(format!(
                    "gravity[{i}] must be finite and |g| <= 1e4"
                )));
            }
            if !self.wind[i].is_finite() || self.wind[i].abs() > 1e4 {
                return Err(FluidError::InvalidConfig(format!(
                    "wind[{i}] must be finite and |w| <= 1e4"
                )));
            }
        }
        check_finite_range("vortex_strength", self.vortex_strength, -1e3, 1e3)?;
        check_finite_range("fps", self.fps, 1.0, 1000.0)?;
        check_finite_range("time_scale", self.time_scale, 1e-4, 100.0)?;
        check_finite_range("cfl", self.cfl, 0.05, 4.0)?;
        check_finite_range("max_speed", self.max_speed, 0.1, 1e4)?;
        if self.min_substeps == 0 || self.max_substeps == 0 || self.min_substeps > self.max_substeps
        {
            return Err(FluidError::InvalidConfig(format!(
                "invalid substeps range: min={} max={}",
                self.min_substeps, self.max_substeps
            )));
        }
        if !self.memory_budget.is_auto() && self.memory_budget.max_vram_bytes < 16 * 1024 * 1024 {
            return Err(FluidError::InvalidConfig(
                "memory_budget.max_vram_bytes must be 0 (auto) or >= 16 MiB".into(),
            ));
        }
        if let Some(box_) = self.dry_witness
            && (self.mode == SolverMode::Gas
                || (0..3).any(|a| {
                    !box_.min[a].is_finite()
                        || !box_.max[a].is_finite()
                        || box_.min[a] >= box_.max[a]
                        || box_.min[a] >= self.domain_max[a]
                        || box_.max[a] <= self.domain_min[a]
                }))
        {
            return Err(FluidError::InvalidConfig(
                "dry_witness needs a finite box intersecting the liquid domain".into(),
            ));
        }
        self.liquid.validate()?;
        if let Some(look) = &self.optics {
            look.validate()?;
        }
        self.gas.validate()?;
        self.meshing.validate()?;
        self.transform.validate()?;
        self.window.validate()?;
        self.nested.validate()?;

        if !self.memory_budget.is_auto() {
            let est = self.estimate_vram_bytes();
            if est > self.memory_budget.max_vram_bytes {
                let bpc = match self.mode {
                    SolverMode::Liquid => LIQUID_GRID_BYTES_PER_CELL,
                    SolverMode::Gas => GAS_GRID_BYTES_PER_CELL,
                    SolverMode::Coupled => LIQUID_GRID_BYTES_PER_CELL + GAS_GRID_BYTES_PER_CELL,
                };
                let hint = format_min_cell_hint(
                    self.domain_min,
                    self.domain_max,
                    bpc,
                    self.memory_budget.max_vram_bytes,
                    false,
                );
                return Err(FluidError::MemoryBudgetExceeded {
                    requested_bytes: est,
                    budget_bytes: self.memory_budget.max_vram_bytes,
                    context: format!("domain {:?} mode {:?}; {hint}", self.resolution, self.mode),
                });
            }
        }
        Ok(())
    }
}

pub(crate) fn check_finite_range(name: &str, v: f32, min: f32, max: f32) -> FluidResult<()> {
    if !v.is_finite() || v < min || v > max {
        return Err(FluidError::InvalidConfig(format!(
            "{name}={v} must be finite and within [{min}, {max}]"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validation_accepts_large_finite_budgets() {
        let mut cfg = DomainConfig::default();
        cfg.liquid.max_particles = 50_000_000;
        cfg.liquid.whitewater.max_particles = 25_000_000;
        cfg.meshing.max_vertices = 50_000_000;
        cfg.meshing.max_triangles = 50_000_000;
        cfg.max_substeps = 256;
        cfg.liquid.pressure_iters = 1024;
        cfg.liquid.viscosity_iters = 512;
        cfg.gas.pressure_iters = 1024;
        cfg.meshing.sdf_smoothing_iters = 32;
        cfg.meshing.taubin_iters = 32;
        cfg.liquid.surface_particles_per_cell = 64;
        cfg.validate().expect("large finite budgets must validate");
    }

    #[test]
    fn validation_rejects_zero_sizes_and_inverted_substeps() {
        let mut cfg = DomainConfig::default();
        cfg.liquid.max_particles = 0;
        assert!(cfg.validate().is_err());

        let mut cfg = DomainConfig::default();
        cfg.liquid.surface_particles_per_cell = 0;
        assert!(cfg.validate().is_err());

        let mut cfg = DomainConfig::default();
        cfg.meshing.max_vertices = 0;
        assert!(cfg.validate().is_err());

        let mut cfg = DomainConfig::default();
        cfg.meshing.max_triangles = 0;
        assert!(cfg.validate().is_err());

        let cfg = DomainConfig {
            max_substeps: 0,
            ..Default::default()
        };
        assert!(cfg.validate().is_err());

        let cfg = DomainConfig {
            min_substeps: 4,
            max_substeps: 2,
            ..Default::default()
        };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn vram_estimate_saturates_with_u32_max_budgets() {
        let mut cfg = DomainConfig::default();
        cfg.liquid.max_particles = u32::MAX;
        cfg.liquid.whitewater.max_particles = u32::MAX;
        cfg.meshing.max_vertices = u32::MAX;
        cfg.meshing.max_triangles = u32::MAX;
        cfg.liquid.pressure_iters = u32::MAX;
        cfg.liquid.viscosity_iters = u32::MAX;

        let narrow = cfg.estimate_vram_bytes();
        assert!(narrow >= u64::from(u32::MAX).saturating_mul(80));

        cfg.liquid.narrow_band = Some(false);
        cfg.liquid.enable_morton_sort = true;
        let morton = cfg.estimate_vram_bytes();
        assert!(morton >= u64::from(u32::MAX).saturating_mul(160));

        cfg.liquid.enable_morton_sort = false;
        let plain = cfg.estimate_vram_bytes();
        assert!(plain >= u64::from(u32::MAX).saturating_mul(80));
    }
}
