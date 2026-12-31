//! Physically-based Cycles material presets for liquid and gas/volumetric fluids.
//!
//! Two Cycles node graphs cover every fluid this crate produces:
//!
//! * **Liquids** use a [`BeerLambertLiquidShader`]: a dielectric surface (optionally mixed
//!   with a chromatic random-walk body) plus a single Principled Volume driven by the
//!   calibrated absorption and scattering coefficients.
//!   The volume follows the Beer-Lambert law `T = exp(-sigma_t * d)` with
//!   `sigma_t = sigma_a + sigma_s` per channel, so `volume_absorption_density` is
//!   expressed in inverse meters and is independent of the render's domain scale.
//!   The cinematic profiles use physical refractive indices (water `n = 1.333`,
//!   blood `n = 1.38`, honey `n = 1.49`), which keeps caustics and the Fresnel
//!   reflectance `F0 = ((n - 1) / (n + 1))^2` physically correct.
//!
//! * **Gas / smoke / fire** use a [`VolumeFireShader`]: a Principled Volume whose
//!   density and temperature are read from the solver's scalar channels, plus a
//!   Blackbody Emission shader so flame color follows Planck's law instead of an
//!   art-directed gradient. The blackbody fit used by
//!   [`VolumeFireShader::emission_color`] is valid from 1000 K to 40000 K, covering
//!   smouldering soot (~900 K) through a detonation core (~4000 K).
//!
//! Every preset is plain data (`serde`-serializable), so it can be written into a
//! `.blend` file, a preset JSON, or reconstructed inside Blender by a node builder
//! without ever duplicating the calibration numbers.

use crate::config::{GasPreset, LiquidPreset, check_finite_range};
use crate::error::{FluidError, FluidResult};
use serde::{Deserialize, Serialize};

/// Lowest temperature the Planckian fit is calibrated for (deep red, 1000 K).
pub const MIN_BLACKBODY_TEMP_K: f32 = 1000.0;
/// Highest temperature the Planckian fit is calibrated for (blue-white, 40000 K).
pub const MAX_BLACKBODY_TEMP_K: f32 = 40_000.0;
/// Maximum accepted byte length of a preset identifier.
pub const MAX_PRESET_NAME_LEN: usize = 128;
/// Maximum accepted byte length of a grid scalar attribute name.
pub const MAX_ATTRIBUTE_NAME_LEN: usize = 64;

/// Cycles Beer-Lambert liquid shader preset (Principled BSDF transmission + volume pair).
///
/// The surface node and the volume nodes must stay in sync: `volume_absorption_color`
/// is the *complement* of the normalized
/// per-channel extinction coefficient.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BeerLambertLiquidShader {
    /// Stable lowercase identifier of the preset (matches the `LiquidPreset` name).
    pub name: String,
    /// Principled BSDF `Base Color` (linear RGB + alpha).
    pub base_color: [f32; 4],
    /// Omit the default so legacy manifest checksums are unchanged.
    #[serde(skip_serializing_if = "zero_metallic")]
    pub metallic: f32,
    /// Index of refraction of the liquid at the sodium D line (1.333 water .. 1.49 honey).
    pub ior: f32,
    /// Principled BSDF `Roughness` of the free surface.
    pub roughness: f32,
    /// Principled BSDF `Transmission Weight` (1.0 = fully refractive volume, 0.0 = opaque).
    pub transmission_weight: f32,
    /// Principled BSDF `Coat Weight` (fresh wet film on top of the liquid).
    pub coat_weight: f32,
    /// Principled BSDF `Coat Roughness`.
    pub coat_roughness: f32,
    /// Volume Absorption `Color`: C in T(d) = exp(-density * (1-C) * d).
    pub volume_absorption_color: [f32; 3],
    /// Volume Absorption `Density` in inverse meters (`sigma_a` at unit color distance).
    pub volume_absorption_density: f32,
    /// Volume Scatter `Color` (linear RGB albedo of the scattering medium).
    pub volume_scatter_color: [f32; 3],
    /// Volume Scatter `Density` in inverse meters (`sigma_s`).
    pub volume_scatter_density: f32,
    /// Volume Scatter `Anisotropy` (Henyey-Greenstein `g`, -1..1; blood scatters forward).
    pub volume_anisotropy: f32,
    /// Principled Specular IOR Level and subsurface weight.
    pub specular: f32,
    pub subsurface: f32,
    /// World-space wavelength (m), bump strength and crest sheen.
    pub micro_ripple_scale: f32,
    pub micro_ripple_strength: f32,
    pub foam_strength: f32,
    /// Fraction of fully transmissive interfaces; one keeps the original single BSDF.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub clear_fraction: f32,
    #[serde(default = "white", skip_serializing_if = "is_white")]
    pub clear_tint: [f32; 3],
    /// None uses the body IOR minus 0.02 (minimum 1).
    #[serde(default = "auto_ior", skip_serializing_if = "is_auto_ior")]
    pub clear_ior: Option<f32>,
    /// Relative random-walk distances, multiplied by subsurface_scale_m.
    #[serde(default = "radius", skip_serializing_if = "is_radius")]
    pub subsurface_radius: [f32; 3],
    #[serde(default = "millimetre", skip_serializing_if = "is_millimetre")]
    pub subsurface_scale_m: f32,
    #[serde(default = "zero", skip_serializing_if = "is_zero")]
    pub subsurface_anisotropy: f32,
    #[serde(default = "film_ior", skip_serializing_if = "is_film_ior")]
    pub coat_ior: f32,
    #[serde(default = "white", skip_serializing_if = "is_white")]
    pub coat_tint: [f32; 3],
    /// Independent wet-film wavelength in metres.
    #[serde(default = "ripple_scale", skip_serializing_if = "is_ripple_scale")]
    pub coat_ripple_scale: f32,
    #[serde(default = "zero", skip_serializing_if = "is_zero")]
    pub coat_ripple_strength: f32,
    #[serde(default = "zero", skip_serializing_if = "is_zero")]
    pub heterogeneity_strength: f32,
    #[serde(default = "swirl_scale", skip_serializing_if = "is_swirl_scale")]
    pub heterogeneity_scale_m: f32,
    /// Linear pigment endpoints; base_color is the midpoint.
    #[serde(default = "black", skip_serializing_if = "is_black")]
    pub color_deep: [f32; 3],
    #[serde(default = "white", skip_serializing_if = "is_white")]
    pub color_thin: [f32; 3],
}

// Sequence::open re-encodes and hashes the typed manifest. Missing fields
// must be independent of the current default preset and disappear on write.
macro_rules! optical_default {
    ($get:ident, $test:ident, $ty:ty, $value:expr) => {
        fn $get() -> $ty {
            $value
        }
        fn $test(v: &$ty) -> bool {
            *v == $get()
        }
    };
}
optical_default!(one, is_one, f32, 1.);
optical_default!(white, is_white, [f32; 3], [1.; 3]);
optical_default!(radius, is_radius, [f32; 3], [1., 0.76, 0.49]);
optical_default!(millimetre, is_millimetre, f32, 0.001);
optical_default!(film_ior, is_film_ior, f32, 1.45);
optical_default!(ripple_scale, is_ripple_scale, f32, 0.012);
optical_default!(swirl_scale, is_swirl_scale, f32, 0.05);
optical_default!(zero, is_zero, f32, 0.);
optical_default!(black, is_black, [f32; 3], [0.; 3]);
optical_default!(auto_ior, is_auto_ior, Option<f32>, None);

fn zero_metallic(m: &f32) -> bool {
    *m == 0.
}

impl Default for BeerLambertLiquidShader {
    fn default() -> Self {
        liquid_material_preset(LiquidPreset::ArterialBlood)
    }
}

impl BeerLambertLiquidShader {
    /// Fresnel reflectance at normal incidence, `F0 = ((n - 1) / (n + 1))^2`.
    pub fn f0(&self) -> f32 {
        let n = self.ior.max(0.0);
        let r = (n - 1.0) / (n + 1.0);
        r * r
    }

    /// Direct-beam extinction in inverse metres: absorption plus out-scatter.
    pub fn extinction_coefficient(&self) -> [f32; 3] {
        let density = self.volume_absorption_density.max(0.0);
        let mut out = self.scattering_coefficient();
        for (slot, channel) in out.iter_mut().zip(self.volume_absorption_color) {
            *slot += density * (1.0 - channel.clamp(0.0, 1.0));
        }
        out
    }

    /// Per-channel scattering coefficient `sigma_s = density * color` in inverse meters.
    pub fn scattering_coefficient(&self) -> [f32; 3] {
        let density = self.volume_scatter_density.max(0.0);
        let mut out = [0.0_f32; 3];
        for (slot, channel) in out.iter_mut().zip(self.volume_scatter_color) {
            *slot = density * channel.clamp(0.0, 1.0);
        }
        out
    }

    /// Beer-Lambert transmittance `exp(-sigma_t * d)` for a path of `distance_m` meters.
    pub fn transmittance(&self, distance_m: f32) -> [f32; 3] {
        let distance = distance_m.max(0.0);
        let extinction = self.extinction_coefficient();
        let mut out = [1.0_f32; 3];
        for (slot, sigma) in out.iter_mut().zip(extinction) {
            *slot = (-sigma * distance).exp().clamp(0.0, 1.0);
        }
        out
    }

    /// Reject NaN/Inf, out-of-range colors, non-physical IOR and impossible volumes.
    pub fn validate(&self) -> FluidResult<()> {
        validate_preset_name(&self.name)?;
        if let Some(ior) = self.clear_ior {
            check_finite_range("optics.clear_ior", ior, 1., 2.5)?;
        }
        check_finite_range("optics.coat_ior", self.coat_ior, 1., 2.5)?;
        check_finite_range(
            "optics.subsurface_anisotropy",
            self.subsurface_anisotropy,
            -1.,
            1.,
        )?;
        for (key, v) in [
            ("optics.clear_fraction", self.clear_fraction),
            ("optics.coat_ripple_strength", self.coat_ripple_strength),
            ("optics.heterogeneity_strength", self.heterogeneity_strength),
        ] {
            check_finite_range(key, v, 0., 1.)?;
        }
        for (key, v) in [
            ("optics.coat_ripple_scale", self.coat_ripple_scale),
            ("optics.subsurface_scale_m", self.subsurface_scale_m),
            ("optics.heterogeneity_scale_m", self.heterogeneity_scale_m),
        ] {
            check_finite_range(key, v, 1e-6, 100.)?;
        }
        for r in self.subsurface_radius {
            check_finite_range("optics.subsurface_radius", r, 0., 100.)?;
        }
        validate_color("optics.clear_tint", self.clear_tint)?;
        validate_color("optics.coat_tint", self.coat_tint)?;
        validate_color("optics.color_deep", self.color_deep)?;
        validate_color("optics.color_thin", self.color_thin)?;
        check_finite_range("optics.specular", self.specular, 0., 1.)?;
        check_finite_range("optics.subsurface", self.subsurface, 0., 1.)?;
        check_finite_range(
            "optics.micro_ripple_scale",
            self.micro_ripple_scale,
            0.00001,
            10.,
        )?;
        check_finite_range(
            "optics.micro_ripple_strength",
            self.micro_ripple_strength,
            0.,
            1.,
        )?;
        check_finite_range("optics.foam_strength", self.foam_strength, 0., 1.)?;
        check_finite_range("liquid.base_color[0]", self.base_color[0], 0.0, 1.0)?;
        check_finite_range("liquid.base_color[1]", self.base_color[1], 0.0, 1.0)?;
        check_finite_range("liquid.base_color[2]", self.base_color[2], 0.0, 1.0)?;
        check_finite_range("liquid.base_color[3]", self.base_color[3], 0.0, 1.0)?;
        check_finite_range("liquid.metallic", self.metallic, 0., 1.)?;
        check_finite_range("liquid.ior", self.ior, 1.0, 2.5)?;
        check_finite_range("liquid.roughness", self.roughness, 0.0, 1.0)?;
        check_finite_range(
            "liquid.transmission_weight",
            self.transmission_weight,
            0.0,
            1.0,
        )?;
        check_finite_range("liquid.coat_weight", self.coat_weight, 0.0, 1.0)?;
        check_finite_range("liquid.coat_roughness", self.coat_roughness, 0.0, 1.0)?;
        validate_color(
            "liquid.volume_absorption_color",
            self.volume_absorption_color,
        )?;
        validate_color("liquid.volume_scatter_color", self.volume_scatter_color)?;
        check_finite_range(
            "liquid.volume_absorption_density",
            self.volume_absorption_density,
            0.0,
            1e5,
        )?;
        check_finite_range(
            "liquid.volume_scatter_density",
            self.volume_scatter_density,
            0.0,
            1e5,
        )?;
        check_finite_range(
            "liquid.volume_anisotropy",
            self.volume_anisotropy,
            -1.0,
            1.0,
        )?;
        Ok(())
    }
}


/// Cycles Principled Volume + Blackbody Emission preset for smoke, fire, explosions and steam.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct VolumeFireShader {
    /// Stable lowercase identifier of the preset (matches the `GasPreset` name).
    pub name: String,
    /// Principled Volume `Color` (linear RGB soot/smoke albedo).
    pub smoke_color: [f32; 3],
    /// Principled Volume `Density` multiplier applied to the solver density channel.
    pub density_scale: f32,
    /// Principled Volume `Anisotropy` (Henyey-Greenstein `g`, -1..1).
    pub anisotropy: f32,
    /// Blackbody Emission `Blackbody Intensity` (0.0 disables thermal emission entirely).
    pub blackbody_intensity: f32,
    /// Blackbody Emission `Blackbody Tint` (linear RGB, multiplied into the Planckian color).
    pub blackbody_tint: [f32; 3],
    /// Multiplier converting the solver's Kelvin temperature channel into shader Kelvin.
    pub temperature_scale: f32,
    /// Emission `Strength` (radiance multiplier, 0.0 = no emission).
    pub emission_strength: f32,
    /// Grid scalar channel carrying smoke/soot density (authored by the gas shaders).
    pub density_attribute: String,
    /// Grid scalar channel carrying temperature in Kelvin.
    pub temperature_attribute: String,
    /// Grid scalar channel carrying the flame/combustion mask.
    pub flame_attribute: String,
}

impl Default for VolumeFireShader {
    fn default() -> Self {
        gas_material_preset(GasPreset::Fire)
    }
}

impl VolumeFireShader {
    /// Shader-side temperature in Kelvin after applying the preset's `temperature_scale`.
    pub fn blackbody_temperature(&self, attribute_kelvin: f32) -> f32 {
        let scaled = attribute_kelvin.max(0.0) * self.temperature_scale.max(0.0);
        scaled.clamp(MIN_BLACKBODY_TEMP_K, MAX_BLACKBODY_TEMP_K)
    }

    /// Emission color: Planckian color at the scaled temperature, tinted by the preset.
    pub fn emission_color(&self, attribute_kelvin: f32) -> [f32; 3] {
        let planck = blackbody_color(self.blackbody_temperature(attribute_kelvin));
        let mut out = [0.0_f32; 3];
        for (slot, (p, tint)) in out
            .iter_mut()
            .zip(planck.into_iter().zip(self.blackbody_tint))
        {
            *slot = p * tint.clamp(0.0, 1.0);
        }
        out
    }

    /// Emitted radiance for a voxel of `density` at `attribute_kelvin`.
    ///
    /// Zero for pure smoke presets (`blackbody_intensity == 0.0`) and for empty voxels.
    pub fn radiance(&self, density: f32, attribute_kelvin: f32) -> [f32; 3] {
        let weight = density.max(0.0)
            * self.density_scale.max(0.0)
            * self.blackbody_intensity.max(0.0)
            * self.emission_strength.max(0.0);
        let color = self.emission_color(attribute_kelvin);
        let mut out = [0.0_f32; 3];
        for (slot, channel) in out.iter_mut().zip(color) {
            *slot = channel * weight;
        }
        out
    }

    /// Reject NaN/Inf, out-of-range colors, negative densities and malformed attribute names.
    pub fn validate(&self) -> FluidResult<()> {
        validate_preset_name(&self.name)?;
        validate_color("gas.smoke_color", self.smoke_color)?;
        validate_color("gas.blackbody_tint", self.blackbody_tint)?;
        check_finite_range("gas.density_scale", self.density_scale, 0.0, 1e5)?;
        check_finite_range("gas.anisotropy", self.anisotropy, -1.0, 1.0)?;
        check_finite_range(
            "gas.blackbody_intensity",
            self.blackbody_intensity,
            0.0,
            1e6,
        )?;
        check_finite_range("gas.temperature_scale", self.temperature_scale, 1e-3, 1e3)?;
        check_finite_range("gas.emission_strength", self.emission_strength, 0.0, 1e6)?;
        validate_attribute_name("gas.density_attribute", &self.density_attribute)?;
        validate_attribute_name("gas.temperature_attribute", &self.temperature_attribute)?;
        validate_attribute_name("gas.flame_attribute", &self.flame_attribute)?;
        Ok(())
    }
}

/// A calibrated Cycles preset for either a refractive liquid or an emissive volume.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MaterialPreset {
    /// Beer-Lambert refractive liquid (Principled BSDF + Volume Absorption/Scatter).
    Liquid(BeerLambertLiquidShader),
    /// Principled Volume + Blackbody Emission gas/smoke/fire.
    Volume(VolumeFireShader),
}

impl Default for MaterialPreset {
    fn default() -> Self {
        Self::Liquid(BeerLambertLiquidShader::default())
    }
}

impl MaterialPreset {
    /// Stable lowercase preset identifier (`"arterial_blood"`, `"fire"`, ...).
    pub fn name(&self) -> &str {
        match self {
            Self::Liquid(shader) => &shader.name,
            Self::Volume(shader) => &shader.name,
        }
    }

    /// `true` for refractive liquid presets, `false` for volumetric gas presets.
    pub fn is_liquid(&self) -> bool {
        matches!(self, Self::Liquid(_))
    }

    /// `true` for Principled Volume gas/smoke/fire presets.
    pub fn is_volume(&self) -> bool {
        matches!(self, Self::Volume(_))
    }

    /// Borrow the liquid shader, if this preset is a liquid.
    pub fn as_liquid(&self) -> Option<&BeerLambertLiquidShader> {
        match self {
            Self::Liquid(shader) => Some(shader),
            Self::Volume(_) => None,
        }
    }

    /// Borrow the volume shader, if this preset is a gas/smoke/fire.
    pub fn as_volume(&self) -> Option<&VolumeFireShader> {
        match self {
            Self::Volume(shader) => Some(shader),
            Self::Liquid(_) => None,
        }
    }

    /// Validate the contained shader preset.
    pub fn validate(&self) -> FluidResult<()> {
        match self {
            Self::Liquid(shader) => shader.validate(),
            Self::Volume(shader) => shader.validate(),
        }
    }
}

impl std::fmt::Display for MaterialPreset {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl From<LiquidPreset> for BeerLambertLiquidShader {
    fn from(preset: LiquidPreset) -> Self {
        liquid_material_preset(preset)
    }
}

impl From<GasPreset> for VolumeFireShader {
    fn from(preset: GasPreset) -> Self {
        gas_material_preset(preset)
    }
}

/// Calibrated Beer-Lambert preset for a liquid rheology preset.
///
/// `LiquidPreset::Custom` has no calibrated optics and falls back to `Water`
/// (the solver treats a custom rheology as water-like for shading purposes).
pub fn liquid_material_preset(preset: LiquidPreset) -> BeerLambertLiquidShader {
    match preset {
        // Pure water: n = 1.333, nearly neutral absorption, faint blue-green scatter.
        LiquidPreset::Water => BeerLambertLiquidShader {
            name: "water".to_string(),
            base_color: [1.0, 1.0, 1.0, 1.0],
            metallic: 0.,
            ior: 1.333,
            roughness: 0.02,
            transmission_weight: 1.0,
            coat_weight: 0.0,
            coat_roughness: 0.02,
            volume_absorption_color: [0.84, 0.96, 1.0],
            volume_absorption_density: 0.35,
            volume_scatter_color: [0.70, 0.86, 1.0],
            volume_scatter_density: 0.02,
            volume_anisotropy: 0.30,
            specular: 0.50,
            subsurface: 0.,
            micro_ripple_scale: 0.009,
            micro_ripple_strength: 0.10,
            foam_strength: 0.25,
            clear_fraction: one(),
            clear_tint: white(),
            clear_ior: auto_ior(),
            subsurface_radius: radius(),
            subsurface_scale_m: millimetre(),
            subsurface_anisotropy: zero(),
            coat_ior: film_ior(),
            coat_tint: white(),
            coat_ripple_scale: ripple_scale(),
            coat_ripple_strength: zero(),
            heterogeneity_strength: zero(),
            heterogeneity_scale_m: swirl_scale(),
            color_deep: black(),
            color_thin: white(),
        },
        LiquidPreset::ArterialBlood | LiquidPreset::ThickBlood => {
            let thick = preset == LiquidPreset::ThickBlood;
            let absorption = if thick {
                [28., 210., 210.]
            } else {
                [22., 180., 180.]
            };
            let density = absorption[2];
            BeerLambertLiquidShader {
                name: if thick {
                    "thick_blood"
                } else {
                    "arterial_blood"
                }
                .into(),
                base_color: [0.062, 0.0018, 0.0022, 1.],
                color_deep: [0.014, 0.0006, 0.0009],
                color_thin: [0.230, 0.0070, 0.0060],
                heterogeneity_strength: if thick { 0.75 } else { 0.55 },
                ior: 1.38,
                roughness: if thick { 0.038 } else { 0.025 },
                clear_fraction: if thick { 0.42 } else { 0.55 },
                clear_tint: [1., 0.955, 0.94],
                coat_weight: if thick { 0.60 } else { 0.55 },
                coat_roughness: if thick { 0.018 } else { 0.014 },
                coat_tint: [1., 0.94, 0.92],
                coat_ripple_strength: 0.035,
                volume_absorption_color: absorption.map(|v| 1.0 - v / density),
                volume_absorption_density: density,
                volume_scatter_color: [0.94, 0.014, 0.03],
                volume_scatter_density: 14.,
                volume_anisotropy: 0.65,
                subsurface: if thick { 0.55 } else { 0.45 },
                subsurface_radius: [1., 0.13, 0.07],
                subsurface_scale_m: if thick { 0.007 } else { 0.009 },
                subsurface_anisotropy: 0.75,
                micro_ripple_scale: if thick { 0.009 } else { 0.0065 },
                micro_ripple_strength: if thick { 0.04 } else { 0.075 },
                foam_strength: if thick { 0.04 } else { 0.12 },
                ..liquid_material_preset(LiquidPreset::Water)
            }
        }
        // Toxic ooze: n = 1.42, green-absorbing dye, heavy dense scatter, wet gel coat.
        LiquidPreset::Ooze => BeerLambertLiquidShader {
            name: "ooze".to_string(),
            base_color: [0.10, 0.20, 0.045, 1.0],
            metallic: 0.,
            ior: 1.420,
            roughness: 0.32,
            transmission_weight: 0.95,
            coat_weight: 0.90,
            coat_roughness: 0.22,
            volume_absorption_color: [0.30, 0.80, 0.10],
            volume_absorption_density: 10.0,
            volume_scatter_color: [0.42, 0.92, 0.18],
            volume_scatter_density: 2.60,
            volume_anisotropy: 0.55,
            specular: 0.58,
            clear_fraction: 0.20,
            subsurface: 0.76,
            subsurface_radius: [0.18, 1., 0.35],
            subsurface_scale_m: 0.012,
            coat_ripple_strength: 0.03,
            micro_ripple_scale: 0.014,
            micro_ripple_strength: 0.018,
            foam_strength: 0.04,
            ..liquid_material_preset(LiquidPreset::Water)
        },
        // Honey: n = 1.49, amber Beer-Lambert tail, low scatter, thin sugar coat.
        LiquidPreset::Honey => BeerLambertLiquidShader {
            name: "honey".to_string(),
            base_color: [0.86, 0.42, 0.06, 1.0],
            metallic: 0.,
            ior: 1.490,
            roughness: 0.06,
            transmission_weight: 1.0,
            coat_weight: 0.35,
            coat_roughness: 0.10,
            volume_absorption_color: [1.0, 0.58, 0.10],
            volume_absorption_density: 2.40,
            volume_scatter_color: [1.0, 0.72, 0.22],
            volume_scatter_density: 0.30,
            volume_anisotropy: 0.22,
            specular: 0.54,
            subsurface: 0.,
            micro_ripple_scale: 0.012,
            micro_ripple_strength: 0.015,
            foam_strength: 0.,
            ..liquid_material_preset(LiquidPreset::Water)
        },
        LiquidPreset::Slime => BeerLambertLiquidShader {
            name: "slime".into(),
            ior: 1.395,
            roughness: 0.045,
            base_color: [0.028, 0.48, 0.085, 1.],
            transmission_weight: 1.,
            volume_absorption_color: [0.34, 0.93, 0.19],
            volume_absorption_density: 28.,
            volume_scatter_density: 1.9,
            coat_roughness: 0.022,
            micro_ripple_strength: 0.034,
            subsurface: 0.95,
            subsurface_scale_m: 0.022,
            ..liquid_material_preset(LiquidPreset::Ooze)
        },
        LiquidPreset::Oil => BeerLambertLiquidShader {
            name: "oil".into(),
            ior: 1.465,
            roughness: 0.016,
            coat_weight: 0.36,
            coat_roughness: 0.014,
            volume_absorption_color: [0.97, 0.71, 0.14],
            volume_absorption_density: 8.6,
            volume_scatter_density: 0.01,
            micro_ripple_strength: 0.042,
            foam_strength: 0.,
            ..liquid_material_preset(LiquidPreset::Water)
        },
        LiquidPreset::Milk => BeerLambertLiquidShader {
            name: "milk".into(),
            ior: 1.345,
            roughness: 0.085,
            base_color: [1., 0.97, 0.9, 1.],
            transmission_weight: 0.71,
            volume_absorption_color: [0.99, 0.94, 0.72],
            volume_absorption_density: 20.,
            volume_scatter_color: [0.96, 0.98, 1.],
            volume_scatter_density: 340.,
            volume_anisotropy: 0.52,
            clear_fraction: 0.06,
            subsurface: 1.,
            subsurface_radius: [1., 0.88, 0.72],
            subsurface_scale_m: 0.015,
            coat_weight: 0.25,
            micro_ripple_strength: 0.055,
            foam_strength: 0.32,
            ..liquid_material_preset(LiquidPreset::Water)
        },
        LiquidPreset::Mercury => BeerLambertLiquidShader {
            name: "mercury".into(),
            base_color: [0.78, 0.79, 0.81, 1.],
            metallic: 1.,
            roughness: 0.036,
            transmission_weight: 0.,
            volume_absorption_density: 0.,
            volume_scatter_density: 0.,
            foam_strength: 0.,
            ..liquid_material_preset(LiquidPreset::Water)
        },
        LiquidPreset::Custom => BeerLambertLiquidShader {
            name: "custom".into(),
            ..liquid_material_preset(LiquidPreset::Water)
        },
    }
}

/// Calibrated Principled Volume + Blackbody preset for a gas/smoke/fire rheology preset.
///
/// `GasPreset::Custom` has no calibrated optics and falls back to `Fire`.
pub fn gas_material_preset(preset: GasPreset) -> VolumeFireShader {
    match preset {
        // Cool soot plume: no thermal emission, grey absorbing/scattering volume.
        GasPreset::Smoke => VolumeFireShader {
            name: "smoke".to_string(),
            smoke_color: [0.16, 0.16, 0.17],
            density_scale: 2.60,
            anisotropy: 0.45,
            blackbody_intensity: 0.0,
            blackbody_tint: [1.0, 1.0, 1.0],
            temperature_scale: 1.0,
            emission_strength: 0.0,
            density_attribute: "density".to_string(),
            temperature_attribute: "temperature".to_string(),
            flame_attribute: "flame".to_string(),
        },
        // Wood/kerosene flame: ~1800 K soot, strong orange tint, dense blackbody core.
        GasPreset::Fire => VolumeFireShader {
            name: "fire".to_string(),
            smoke_color: [0.075, 0.068, 0.060],
            density_scale: 1.15,
            anisotropy: 0.35,
            blackbody_intensity: 1.0,
            blackbody_tint: [1.0, 0.42, 0.11],
            temperature_scale: 1.0,
            emission_strength: 16.0,
            density_attribute: "density".to_string(),
            temperature_attribute: "temperature".to_string(),
            flame_attribute: "flame".to_string(),
        },
        // Detonation: hotter, sootier, far brighter, near-isotropic soot core.
        GasPreset::Explosion => VolumeFireShader {
            name: "explosion".to_string(),
            smoke_color: [0.045, 0.040, 0.036],
            density_scale: 1.90,
            anisotropy: 0.22,
            blackbody_intensity: 7.50,
            blackbody_tint: [1.0, 0.52, 0.16],
            temperature_scale: 1.15,
            emission_strength: 36.0,
            density_attribute: "density".to_string(),
            temperature_attribute: "temperature".to_string(),
            flame_attribute: "flame".to_string(),
        },
        // Steam: bright white condensate, strong forward scatter, negligible emission.
        GasPreset::Steam => VolumeFireShader {
            name: "steam".to_string(),
            smoke_color: [0.93, 0.95, 1.0],
            density_scale: 0.85,
            anisotropy: 0.62,
            blackbody_intensity: 0.015,
            blackbody_tint: [0.88, 0.93, 1.0],
            temperature_scale: 1.0,
            emission_strength: 0.20,
            density_attribute: "density".to_string(),
            temperature_attribute: "temperature".to_string(),
            flame_attribute: "flame".to_string(),
        },
        GasPreset::Custom => gas_material_preset(GasPreset::Fire),
    }
}

/// Every calibrated preset, liquids first, in stable order.
pub fn list_material_presets() -> Vec<MaterialPreset> {
    let liquids = [
        LiquidPreset::ArterialBlood,
        LiquidPreset::ThickBlood,
        LiquidPreset::Water,
        LiquidPreset::Ooze,
        LiquidPreset::Honey,
        LiquidPreset::Slime,
        LiquidPreset::Oil,
        LiquidPreset::Milk,
        LiquidPreset::Mercury,
    ];
    let gases = [
        GasPreset::Fire,
        GasPreset::Smoke,
        GasPreset::Explosion,
        GasPreset::Steam,
    ];
    let mut out = Vec::with_capacity(liquids.len() + gases.len());
    for preset in liquids {
        out.push(MaterialPreset::Liquid(liquid_material_preset(preset)));
    }
    for preset in gases {
        out.push(MaterialPreset::Volume(gas_material_preset(preset)));
    }
    out
}

/// Look a preset up by identifier, display name or common alias (case/space/`-`/`_` insensitive).
///
/// Accepts `"Arterial Blood"`, `"arterial-blood"`, `"arterialBlood"`, `"blood"`,
/// `"liquid_arterial_blood"`, `"fire_shader"`, ... Returns `None` for unknown names.
pub fn material_preset_by_name(name: &str) -> Option<MaterialPreset> {
    let key = normalize_preset_key(name);
    if let Some(preset) = resolve_preset_key(&key) {
        return Some(preset);
    }

    let mut base = key.as_str();
    for suffix in ["_preset", "_shader", "_material"] {
        base = base.strip_suffix(suffix).unwrap_or(base);
    }
    for prefix in ["liquid_", "volume_", "gas_", "material_"] {
        base = base.strip_prefix(prefix).unwrap_or(base);
    }
    if base == key.as_str() {
        return None;
    }
    resolve_preset_key(base)
}

/// Planckian (blackbody) linear RGB color for a temperature in Kelvin.
///
/// Uses the Tanner Helland / Neil Bartlett fit, clamped to `1000..=40000 K`, normalized
/// to a peak channel of 1.0 (radiance scale is supplied by the shader's emission strength).
pub fn blackbody_color(temperature_k: f32) -> [f32; 3] {
    if !temperature_k.is_finite() {
        return [1.0, 1.0, 1.0];
    }
    let t = temperature_k.clamp(MIN_BLACKBODY_TEMP_K, MAX_BLACKBODY_TEMP_K) / 100.0;

    let red = if t <= 66.0 {
        255.0
    } else {
        329.698_73 * (t - 60.0).powf(-0.133_2)
    };
    let green = if t <= 66.0 {
        99.4708 * t.ln() - 161.1196
    } else {
        288.122_16 * (t - 60.0).powf(-0.075_5)
    };
    let blue = if t >= 66.0 {
        255.0
    } else if t <= 19.0 {
        0.0
    } else {
        138.517_73 * (t - 10.0).ln() - 305.0448
    };

    [
        (red / 255.0).clamp(0.0, 1.0),
        (green / 255.0).clamp(0.0, 1.0),
        (blue / 255.0).clamp(0.0, 1.0),
    ]
}

fn resolve_preset_key(key: &str) -> Option<MaterialPreset> {
    let liquid = |preset| Some(MaterialPreset::Liquid(liquid_material_preset(preset)));
    let gas = |preset| Some(MaterialPreset::Volume(gas_material_preset(preset)));
    match key {
        "water" | "h2o" | "lake_splash" => liquid(LiquidPreset::Water),
        "swamp_plunge" | "swamp" => Some(MaterialPreset::Liquid(BeerLambertLiquidShader {
            name: "swamp_plunge".into(),
            roughness: 0.025,
            volume_absorption_color: [0.58, 0.65, 0.18],
            volume_absorption_density: 6.5,
            volume_scatter_color: [0.36, 0.40, 0.11],
            volume_scatter_density: 0.8,
            ..liquid_material_preset(LiquidPreset::Water)
        })),
        "arterial_blood"
        | "blood"
        | "blood_arterial"
        | "blood_splatter"
        | "wall_splat_rivulets"
        | "blood_spray" => liquid(LiquidPreset::ArterialBlood),
        "thick_blood" | "coagulated_blood" | "viscous_blood" => liquid(LiquidPreset::ThickBlood),
        "slime" => liquid(LiquidPreset::Slime),
        "milk" => liquid(LiquidPreset::Milk),
        "mercury" => liquid(LiquidPreset::Mercury),
        "oil" => liquid(LiquidPreset::Oil),
        "custom" => liquid(LiquidPreset::Custom),
        "ooze" | "goo" | "mud" => liquid(LiquidPreset::Ooze),
        "honey" | "syrup" => liquid(LiquidPreset::Honey),
        "fire" | "flame" | "combustion" => gas(GasPreset::Fire),
        "smoke" | "soot" => gas(GasPreset::Smoke),
        "explosion" | "blast" => gas(GasPreset::Explosion),
        "steam" | "vapor" | "vapour" | "mist" => gas(GasPreset::Steam),
        _ => None,
    }
}

/// Lowercase a preset name and collapse `-`, ` `, `.`, `/` and camelCase into `_`.
fn normalize_preset_key(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_lower = false;
    for ch in raw.chars() {
        if matches!(ch, '-' | ' ' | '.' | '/' | ':' | '\\') {
            if !out.is_empty() && !out.ends_with('_') {
                out.push('_');
            }
            prev_lower = false;
            continue;
        }
        if ch.is_uppercase() && prev_lower && !out.ends_with('_') {
            out.push('_');
        }
        for lower in ch.to_lowercase() {
            out.push(lower);
        }
        prev_lower = ch.is_lowercase() || ch.is_ascii_digit();
    }
    out.trim_matches('_').to_string()
}

fn validate_preset_name(name: &str) -> FluidResult<()> {
    if name.trim().is_empty() {
        return Err(FluidError::InvalidConfig(
            "material.name must not be empty".into(),
        ));
    }
    if name.len() > MAX_PRESET_NAME_LEN {
        return Err(FluidError::InvalidConfig(format!(
            "material.name must be <= {MAX_PRESET_NAME_LEN} bytes (got {})",
            name.len()
        )));
    }
    Ok(())
}

fn validate_attribute_name(field: &str, value: &str) -> FluidResult<()> {
    if value.is_empty() {
        return Err(FluidError::InvalidConfig(format!(
            "{field} must not be empty"
        )));
    }
    if value.len() > MAX_ATTRIBUTE_NAME_LEN {
        return Err(FluidError::InvalidConfig(format!(
            "{field} must be <= {MAX_ATTRIBUTE_NAME_LEN} bytes (got {})",
            value.len()
        )));
    }
    if let Some(bad) = value
        .chars()
        .find(|c| !(c.is_ascii_alphanumeric() || *c == '_' || *c == '.'))
    {
        return Err(FluidError::InvalidConfig(format!(
            "{field}={value:?} contains invalid character {bad:?} (allowed: A-Z a-z 0-9 _ .)"
        )));
    }
    Ok(())
}

fn validate_color(field: &str, color: [f32; 3]) -> FluidResult<()> {
    for (axis, channel) in color.iter().enumerate() {
        check_finite_range(&format!("{field}[{axis}]"), *channel, 0.0, 1.0)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIQUIDS: [LiquidPreset; 8] = [
        LiquidPreset::ArterialBlood,
        LiquidPreset::ThickBlood,
        LiquidPreset::Water,
        LiquidPreset::Ooze,
        LiquidPreset::Honey,
        LiquidPreset::Slime,
        LiquidPreset::Oil,
        LiquidPreset::Milk,
    ];
    const GASES: [GasPreset; 4] = [
        GasPreset::Fire,
        GasPreset::Smoke,
        GasPreset::Explosion,
        GasPreset::Steam,
    ];

    fn approx(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn liquid_presets_are_physically_calibrated() {
        for preset in LIQUIDS {
            let shader = liquid_material_preset(preset);
            shader.validate().expect("liquid preset must validate");
            assert!(
                shader.transmission_weight > 0.5,
                "{} must transmit",
                shader.name
            );
            assert!(
                (1.3..=1.5).contains(&shader.ior),
                "{} ior {}",
                shader.name,
                shader.ior
            );
            assert!(shader.volume_anisotropy > -1.0 && shader.volume_anisotropy < 1.0);
            assert!(
                shader.f0() > 0.0 && shader.f0() < 0.1,
                "{} F0 {}",
                shader.name,
                shader.f0()
            );
        }
    }

    #[test]
    fn liquid_preset_names_are_stable() {
        assert_eq!(liquid_material_preset(LiquidPreset::Water).name, "water");
        assert_eq!(
            liquid_material_preset(LiquidPreset::ArterialBlood).name,
            "arterial_blood"
        );
        assert_eq!(
            liquid_material_preset(LiquidPreset::ThickBlood).name,
            "thick_blood"
        );
        assert_eq!(liquid_material_preset(LiquidPreset::Ooze).name, "ooze");
        assert_eq!(liquid_material_preset(LiquidPreset::Honey).name, "honey");
    }

    #[test]
    fn liquid_optics_match_known_refractive_indices() {
        assert!(approx(
            liquid_material_preset(LiquidPreset::Water).ior,
            1.333,
            0.005
        ));
        assert!(approx(
            liquid_material_preset(LiquidPreset::ArterialBlood).ior,
            1.38,
            0.001
        ));
        assert!(approx(
            liquid_material_preset(LiquidPreset::Honey).ior,
            1.49,
            0.01
        ));
        assert!(approx(
            liquid_material_preset(LiquidPreset::Water).f0(),
            0.0204,
            0.002
        ));
    }

    #[test]
    fn blood_presets_hit_calibrated_turbid_wet_sweet_spot() {
        let arterial = liquid_material_preset(LiquidPreset::ArterialBlood);
        let thick = liquid_material_preset(LiquidPreset::ThickBlood);
        assert!(approx(arterial.roughness, 0.025, 1e-6));
        assert!(approx(thick.roughness, 0.038, 1e-6));
        assert!(approx(arterial.clear_fraction, 0.55, 1e-6));
        assert!(approx(thick.clear_fraction, 0.42, 1e-6));
        assert!(approx(arterial.coat_weight, 0.55, 1e-6));
        assert!(approx(thick.coat_weight, 0.60, 1e-6));
        assert!(approx(arterial.coat_roughness, 0.014, 1e-6));
        assert!(approx(thick.coat_roughness, 0.018, 1e-6));
        assert!(approx(arterial.subsurface, 0.45, 1e-6));
        assert!(approx(thick.subsurface, 0.55, 1e-6));
        assert!(approx(arterial.volume_scatter_density, 14.0, 1e-6));
        assert!(approx(thick.volume_scatter_density, 14.0, 1e-6));
    }

    #[test]
    fn blood_is_more_absorbing_than_water() {
        let water = liquid_material_preset(LiquidPreset::Water);
        let blood = liquid_material_preset(LiquidPreset::ArterialBlood);
        let thick = liquid_material_preset(LiquidPreset::ThickBlood);
        let w = water.transmittance(0.05);
        let b = blood.transmittance(0.05);
        let t = thick.transmittance(0.05);
        assert!(b[0] < w[0] && b[1] < w[1] && b[2] < w[2]);
        assert!(
            t[0] < b[0],
            "thick blood must be denser than arterial blood"
        );
    }

    #[test]
    fn beer_lambert_transmittance_is_exponential() {
        let shader = liquid_material_preset(LiquidPreset::ArterialBlood);
        let zero = shader.transmittance(0.0);
        assert!(approx(zero[0], 1.0, 1e-6) && approx(zero[1], 1.0, 1e-6));

        let near = shader.transmittance(0.01);
        let far = shader.transmittance(0.2);
        for axis in 0..3 {
            assert!(
                far[axis] < near[axis],
                "transmittance must fall with distance"
            );
            assert!((0.0..=1.0).contains(&far[axis]));
        }

        let sigma = shader.extinction_coefficient()[0];
        let expected = (-sigma * 0.1_f32).exp();
        assert!(approx(shader.transmittance(0.1)[0], expected, 1e-6));
        for d in [0.0005_f32, 0.001, 0.002, 0.005, 0.05, 0.1] {
            let expected =
                [22. + 14. * 0.94, 180. + 14. * 0.014, 180. + 14. * 0.03].map(|s| (-s * d).exp());
            for (actual, goal) in shader.transmittance(d).into_iter().zip(expected) {
                assert!(
                    approx(actual, goal, 0.001),
                    "path={d} actual={actual}, expected {goal}"
                );
            }
        }
    }

    #[test]
    fn gas_presets_are_physically_calibrated() {
        for preset in GASES {
            let shader = gas_material_preset(preset);
            shader.validate().expect("gas preset must validate");
            assert!(shader.density_scale > 0.0);
            assert!(shader.temperature_scale > 0.0);
            assert_eq!(shader.density_attribute, "density");
            assert_eq!(shader.temperature_attribute, "temperature");
            assert_eq!(shader.flame_attribute, "flame");
        }
    }

    #[test]
    fn gas_preset_names_are_stable() {
        assert_eq!(gas_material_preset(GasPreset::Fire).name, "fire");
        assert_eq!(gas_material_preset(GasPreset::Smoke).name, "smoke");
        assert_eq!(gas_material_preset(GasPreset::Explosion).name, "explosion");
        assert_eq!(gas_material_preset(GasPreset::Steam).name, "steam");
    }

    #[test]
    fn smoke_does_not_emit_and_fire_does() {
        let smoke = gas_material_preset(GasPreset::Smoke);
        assert_eq!(smoke.blackbody_intensity, 0.0);
        assert_eq!(smoke.emission_strength, 0.0);
        for axis in 0..3 {
            assert_eq!(smoke.radiance(1.0, 1800.0)[axis], 0.0);
        }

        let fire = gas_material_preset(GasPreset::Fire);
        let hot = fire.radiance(1.0, 1800.0);
        assert!(
            hot[0] > hot[1] && hot[1] > hot[2],
            "1800 K must be red-dominant"
        );
        assert!(hot[0] > 0.0);
        let dense = fire.radiance(2.0, 1800.0);
        assert!(approx(dense[0], hot[0] * 2.0, 1e-4));
        assert_eq!(fire.radiance(0.0, 1800.0), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn blackbody_color_follows_planckian_locus() {
        let ember = blackbody_color(1000.0);
        assert!(ember[0] > ember[1] && ember[1] >= ember[2]);
        let flame = blackbody_color(1800.0);
        assert!(flame[0] > flame[1] && flame[1] > flame[2]);
        let daylight = blackbody_color(6500.0);
        assert!(daylight.iter().all(|c| *c > 0.9));
        let arc = blackbody_color(9000.0);
        assert!(
            arc[2] > arc[1] && arc[1] > arc[0],
            "9000 K must be blue-dominant"
        );
        assert_eq!(blackbody_color(f32::NAN), [1.0, 1.0, 1.0]);
        assert_eq!(blackbody_color(0.0), blackbody_color(MIN_BLACKBODY_TEMP_K));
        assert_eq!(
            blackbody_color(1.0e9),
            blackbody_color(MAX_BLACKBODY_TEMP_K)
        );
    }

    #[test]
    fn emission_color_respects_tint_and_temperature_scale() {
        let fire = gas_material_preset(GasPreset::Fire);
        let color = fire.emission_color(1800.0);
        assert!(color[0] > color[1] && color[1] > color[2]);
        assert_eq!(
            fire.emission_color(0.0),
            fire.emission_color(MIN_BLACKBODY_TEMP_K)
        );

        let cooler = VolumeFireShader {
            temperature_scale: 0.5,
            ..fire.clone()
        };
        assert!(cooler.emission_color(1800.0)[1] < color[1]);
        assert!(approx(fire.blackbody_temperature(1800.0), 1800.0, 1e-3));
        assert!(approx(cooler.blackbody_temperature(1800.0), 1000.0, 1e-3));
    }

    #[test]
    fn preset_lookup_accepts_aliases_and_formatting() {
        for name in [
            "arterial_blood",
            "Arterial Blood",
            "arterial-blood",
            "arterialBlood",
        ] {
            let preset = material_preset_by_name(name).expect("alias must resolve");
            assert_eq!(preset.name(), "arterial_blood");
            assert!(preset.is_liquid());
        }

        let cases = [
            ("blood", "arterial_blood"),
            ("flame", "fire"),
            ("vapour", "steam"),
            ("slime", "slime"),
            ("goo", "ooze"),
            ("custom", "custom"),
            ("liquid_water", "water"),
            ("honey_shader", "honey"),
            ("volume explosion", "explosion"),
        ];
        for (input, expected) in cases {
            let preset = material_preset_by_name(input).expect("alias must resolve");
            assert_eq!(preset.name(), expected, "alias {input}");
        }
        assert!(
            material_preset_by_name("fire")
                .expect("fire preset")
                .is_volume()
        );
    }

    #[test]
    fn preset_lookup_rejects_unknown() {
        for name in ["", "   ", "plasma", "lava", "unobtainium", "waterx"] {
            assert!(
                material_preset_by_name(name).is_none(),
                "{name:?} must not resolve"
            );
        }
    }

    #[test]
    fn preset_catalog_is_unique_and_complete() {
        let presets = list_material_presets();
        assert_eq!(presets.len(), 13);
        assert_eq!(presets.iter().filter(|p| p.is_liquid()).count(), 9);
        assert_eq!(presets.iter().filter(|p| p.is_volume()).count(), 4);

        let mut names: Vec<&str> = presets.iter().map(|p| p.name()).collect();
        names.sort_unstable();
        let mut unique = names.clone();
        unique.dedup();
        assert_eq!(unique.len(), names.len(), "preset names must be unique");

        for preset in &presets {
            preset.validate().expect("catalog preset must validate");
            let resolved =
                material_preset_by_name(preset.name()).expect("catalog name must resolve");
            assert_eq!(resolved.name(), preset.name());
            assert_eq!(resolved.is_liquid(), preset.is_liquid());
        }
    }

    #[test]
    fn presets_round_trip_through_json() {
        for preset in list_material_presets() {
            let json = serde_json::to_string(&preset).expect("serialize material preset");
            let back: MaterialPreset =
                serde_json::from_str(&json).expect("deserialize material preset");
            assert_eq!(back.name(), preset.name());
            let again = serde_json::to_string(&back).expect("re-serialize material preset");
            assert_eq!(json, again);

            let value: serde_json::Value =
                serde_json::from_str(&json).expect("material preset json");
            let kind = value
                .get("kind")
                .and_then(|k| k.as_str())
                .expect("preset kind tag");
            assert_eq!(
                kind,
                if preset.is_liquid() {
                    "liquid"
                } else {
                    "volume"
                }
            );
        }
    }

    #[test]
    fn validation_rejects_non_physical_values() {
        let mut liquid = liquid_material_preset(LiquidPreset::Water);
        liquid.ior = f32::NAN;
        assert!(liquid.validate().is_err());

        let mut liquid = liquid_material_preset(LiquidPreset::Honey);
        liquid.roughness = 1.5;
        assert!(liquid.validate().is_err());

        let mut liquid = liquid_material_preset(LiquidPreset::Ooze);
        liquid.volume_absorption_density = -1.0;
        assert!(liquid.validate().is_err());

        let mut liquid = liquid_material_preset(LiquidPreset::Water);
        liquid.name = String::new();
        assert!(liquid.validate().is_err());

        let mut gas = gas_material_preset(GasPreset::Fire);
        gas.anisotropy = 1.4;
        assert!(gas.validate().is_err());

        let mut gas = gas_material_preset(GasPreset::Fire);
        gas.density_attribute = "bad attribute".to_string();
        assert!(gas.validate().is_err());

        let mut gas = gas_material_preset(GasPreset::Steam);
        gas.temperature_scale = 0.0;
        assert!(gas.validate().is_err());

        let mut gas = gas_material_preset(GasPreset::Smoke);
        gas.smoke_color = [1.2, 0.0, 0.0];
        assert!(gas.validate().is_err());

        let mut preset = MaterialPreset::Volume(gas_material_preset(GasPreset::Smoke));
        if let MaterialPreset::Volume(shader) = &mut preset {
            shader.emission_strength = f32::INFINITY;
        }
        assert!(preset.validate().is_err());
    }

    #[test]
    fn custom_presets_fall_back_to_calibrated_ones() {
        let water = liquid_material_preset(LiquidPreset::Water);
        let custom_liquid = liquid_material_preset(LiquidPreset::Custom);
        assert_eq!(custom_liquid.name, "custom");
        assert_eq!(custom_liquid.ior, water.ior);

        let fire = gas_material_preset(GasPreset::Fire);
        let custom_gas = gas_material_preset(GasPreset::Custom);
        assert_eq!(custom_gas.name, fire.name);
        assert_eq!(custom_gas.emission_strength, fire.emission_strength);
    }

    #[test]
    fn preset_accessors_expose_the_right_shader() {
        let preset = MaterialPreset::Liquid(liquid_material_preset(LiquidPreset::Honey));
        assert!(preset.as_liquid().is_some());
        assert!(preset.as_volume().is_none());
        assert_eq!(preset.to_string(), "honey");

        let preset = MaterialPreset::Volume(gas_material_preset(GasPreset::Explosion));
        assert!(preset.as_volume().is_some());
        assert!(preset.as_liquid().is_none());
        assert_eq!(preset.name(), "explosion");

        let default: MaterialPreset = MaterialPreset::default();
        assert_eq!(default.name(), "arterial_blood");
        assert_eq!(BeerLambertLiquidShader::default().name, "arterial_blood");
        assert_eq!(VolumeFireShader::default().name, "fire");
    }
}
