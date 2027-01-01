//! Liquid presets are data, not solver modes. Choose one complete starting
//! recipe, then patch only the requested leaves. All callers hand the same
//! raw values to the physics pipeline and the material builder.
use crate::{
    FluidError, FluidResult, LiquidConfig, LiquidPreset, MeshingConfig,
    materials::{BeerLambertLiquidShader, liquid_material_preset},
};
use serde::{Deserialize, Deserializer, Serialize, de::DeserializeOwned};
use serde_json::{Map, Value};

impl LiquidPreset {
    pub const ALL: [Self; 10] = [
        Self::Water,
        Self::ArterialBlood,
        Self::ThickBlood,
        Self::Slime,
        Self::Ooze,
        Self::Honey,
        Self::Oil,
        Self::Milk,
        Self::Mercury,
        Self::Custom,
    ];

    pub fn aliases(self) -> &'static [&'static str] {
        match self {
            Self::ArterialBlood => &["arterial_blood"],
            Self::Ooze => &["ooze"],
            _ => &[],
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        match name
            .trim()
            .to_ascii_lowercase()
            .replace([' ', '_', '-'], "")
            .as_str()
        {
            "blood" | "arterialblood" => Some(Self::ArterialBlood),
            "thickblood" => Some(Self::ThickBlood),
            "water" => Some(Self::Water),
            "goo" | "ooze" => Some(Self::Ooze),
            "slime" => Some(Self::Slime),
            "honey" => Some(Self::Honey),
            "oil" => Some(Self::Oil),
            "milk" => Some(Self::Milk),
            "mercury" => Some(Self::Mercury),
            "custom" => Some(Self::Custom),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LiquidRecipe {
    pub physics: LiquidConfig,
    pub meshing: MeshingConfig,
    pub optics: BeerLambertLiquidShader,
}

fn invalid(reason: impl Into<String>) -> FluidError {
    FluidError::InvalidConfig(reason.into())
}

fn decode<T: DeserializeOwned>(key: &str, v: Value) -> FluidResult<T> {
    serde_json::from_value(v).map_err(|e| invalid(format!("invalid {key}: {e}")))
}

fn object(value: Value, key: &str) -> FluidResult<Map<String, Value>> {
    match value {
        Value::Object(v) => Ok(v),
        _ => Err(invalid(format!("{key} must be an object"))),
    }
}

/// Serialize the *resolved* base first, never use the defaults of a
/// nested struct when only one of its fields has been supplied.
fn overlay<T: DeserializeOwned + Serialize>(base: &T, key: &str, v: Value) -> FluidResult<T> {
    let mut current = object(
        serde_json::to_value(base).map_err(|e| invalid(e.to_string()))?,
        key,
    )?;
    match v {
        Value::Bool(enabled) if current.contains_key("enabled") => {
            current.insert("enabled".into(), enabled.into());
        }
        Value::Object(fields) => {
            for (k, val) in fields {
                // Left out of the serialized base while they are off.
                let optional = matches!(
                    (key, k.as_str()),
                    ("foam", "nucleation_rate")
                        | ("whitewater", "air_shear")
                        | ("meshing", "closing_iters")
                        | ("meshing", "cull_interior_cavities")
                        | ("meshing", "simplify_error_voxels")
                );
                if !current.contains_key(&k)
                    && !optional
                    && !(key == "optics" && LiquidRecipe::OPTICAL_FIELDS.contains(&k.as_str()))
                {
                    return Err(invalid(format!("unknown {key}.{k}")));
                }
                current.insert(k, val);
            }
        }
        _ => return Err(invalid(format!("invalid {key} patch"))),
    }
    decode(key, Value::Object(current))
}

// One list drives both the command's allowed field names and the
// strongly typed assignments. New raw knobs cannot silently lose their
// inherited value when the caller sends a partial object.
macro_rules! liquid_fields {
    ($($field:ident),+ $(,)?) => {
        impl LiquidRecipe {
            pub const PHYSICAL_FIELDS: &'static [&'static str] = &[
                $(stringify!($field),)+ "whitewater", "adhesion", "foam", "meshing", "physics", "optics",
            ];
        }

        impl LiquidConfig {
            fn override_fields(&mut self, patch: Map<String, Value>) -> FluidResult<()> {
                // A serialized recipe is a snapshot, not a partial patch.
                // Old full snapshots predate the bounded law; do not let a
                // newly calibrated preset silently override their rheology.
                if ["viscosity","rest_density","bulk_modulus","shear_thinning_index","yield_stress","surface_tension","adhesion","whitewater"].iter().all(|k| patch.contains_key(*k)) {
                    self.viscosity_zero = None;
                    self.viscosity_inf = None;
                    self.relaxation_s = 0.;
                }
                for (key, value) in patch {
                    match key.as_str() {
                        $(stringify!($field) => self.$field = decode(&key, value)?,)+
                        "whitewater" => self.whitewater = overlay(&self.whitewater, &key, value)?,
                        "adhesion" => self.adhesion = overlay(&self.adhesion, &key, value)?,
                        "foam" => self.foam = overlay(&self.foam, &key, value)?,
                        _ => return Err(invalid(format!("unknown liquid field '{key}'"))),
                    }
                }
                Ok(())
            }
        }
    };
}

liquid_fields!(
    rest_density,
    bulk_modulus,
    viscosity,
    viscosity_zero,
    viscosity_inf,
    relaxation_s,
    shear_thinning_index,
    yield_stress,
    surface_tension,
    flip_ratio,
    pressure_iters,
    sor_omega,
    viscosity_iters,
    max_particles,
    narrow_band,
    surface_particles_per_cell,
    enable_morton_sort,
    mixing_rate,
    metered_inlet,
    lip_inlet,
    v6,
    sparse,
);

fn take_preset(map: &mut Map<String, Value>) -> FluidResult<Option<LiquidPreset>> {
    map.remove("preset")
        .map(|v| {
            v.as_str()
                .and_then(LiquidPreset::parse)
                .ok_or_else(|| invalid(format!("unknown liquid preset {v}")))
        })
        .transpose()
}

impl<'de> Deserialize<'de> for LiquidConfig {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        let mut fields = Map::<String, Value>::deserialize(de)?;
        let preset = take_preset(&mut fields)
            .map_err(serde::de::Error::custom)?
            .unwrap_or(LiquidPreset::Custom);
        let mut physics = Self::from_preset(preset);
        physics
            .override_fields(fields)
            .map_err(serde::de::Error::custom)?;
        Ok(physics)
    }
}

impl LiquidRecipe {
    pub fn from_domain(domain: &crate::DomainConfig) -> Self {
        Self {
            physics: domain.liquid,
            meshing: domain.meshing,
            optics: domain
                .optics
                .clone()
                .unwrap_or_else(|| liquid_material_preset(domain.liquid.preset)),
        }
    }

    /// Resolve once, before validation, GPU allocation and cache hashing.
    pub fn apply(self, domain: &mut crate::DomainConfig) {
        domain.liquid = self.physics;
        domain.meshing = self.meshing;
        domain.optics = Some(self.optics);
    }

    pub fn is_field(k: &str) -> bool {
        Self::PHYSICAL_FIELDS.contains(&k) || Self::OPTICAL_FIELDS.contains(&k)
    }

    pub fn from_preset(preset: LiquidPreset) -> Self {
        let physics = LiquidConfig::from_preset(preset);
        let mut meshing = MeshingConfig::default();
        match preset {
            LiquidPreset::Water => meshing.particle_radius_voxels = 1.60,
            LiquidPreset::ArterialBlood => meshing.particle_radius_voxels = 1.52,
            LiquidPreset::Milk => meshing.anisotropic_kr = 2.7,
            LiquidPreset::Oil => meshing.sdf_smoothing_iters = 4,
            LiquidPreset::Slime
            | LiquidPreset::Ooze
            | LiquidPreset::Honey
            | LiquidPreset::ThickBlood => {
                meshing.sdf_smoothing_iters = 4;
                meshing.anisotropic_kr = 2.45;
            }
            _ => {}
        }
        Self {
            physics,
            meshing,
            optics: liquid_material_preset(preset),
        }
    }

    /// Accept raw physics fields flat or in `physics`, plus nested
    /// `adhesion`, `whitewater`, `foam`, `meshing` and `optics` patches.
    pub fn resolve(base: Option<Self>, value: Value) -> FluidResult<Self> {
        let mut map = object(value, "recipe")?;
        let mut physics = map
            .remove("physics")
            .map(|v| object(v, "physics"))
            .transpose()?
            .unwrap_or_default();
        let preset = match (take_preset(&mut map)?, take_preset(&mut physics)?) {
            (Some(_), Some(_)) => return Err(invalid("give the liquid preset once")),
            (p, q) => p.or(q),
        };
        let mut out = preset
            .map(Self::from_preset)
            .or(base)
            .unwrap_or_else(|| Self::from_preset(LiquidPreset::Custom));
        if let Some(v) = map.remove("meshing") {
            out.meshing = overlay(&out.meshing, "meshing", v)?;
        }
        let mut optics = map
            .remove("optics")
            .map(|v| object(v, "optics"))
            .transpose()?
            .unwrap_or_default();
        for (key, value) in map {
            let fields = if Self::OPTICAL_FIELDS.contains(&key.as_str()) {
                &mut optics
            } else {
                &mut physics
            };
            if fields.insert(key.clone(), value).is_some() {
                return Err(invalid(format!("duplicate liquid field '{key}'")));
            }
        }
        out.physics.override_fields(physics)?;
        if optics.contains_key("name")
            && optics.contains_key("volume_absorption_density")
            && optics.contains_key("base_color")
        {
            // Fully serialized optics carry a name and their own defaults.
            // A partial override instead inherits the selected preset.
            out.optics = decode("optics", Value::Object(optics))?;
        } else if !optics.is_empty() {
            out.optics = Self::patch_optics(&out.optics, Value::Object(optics))?;
        }
        out.physics.validate()?;
        out.meshing.validate()?;
        out.optics.validate()?;
        Ok(out)
    }

    pub const OPTICAL_FIELDS: &'static [&'static str] = &[
        "ior",
        "metallic",
        "roughness",
        "specular",
        "subsurface",
        "clear_fraction",
        "clear_tint",
        "clear_ior",
        "subsurface_radius",
        "subsurface_scale_m",
        "subsurface_anisotropy",
        "coat_ior",
        "coat_tint",
        "coat_ripple_scale",
        "coat_ripple_strength",
        "heterogeneity_strength",
        "heterogeneity_scale_m",
        "color_deep",
        "color_thin",
        "base_color",
        "transmission_weight",
        "coat_weight",
        "coat_roughness",
        "volume_absorption_color",
        "volume_absorption_density",
        "volume_scatter_color",
        "volume_scatter_density",
        "volume_anisotropy",
        "micro_ripple_scale",
        "micro_ripple_strength",
        "foam_strength",
        "absorption",
    ];

    /// `absorption` is the per-channel coefficient (m⁻¹), equivalent
    /// to the native Cycles density/colour pair.
    pub fn patch_optics(
        base: &BeerLambertLiquidShader,
        value: Value,
    ) -> FluidResult<BeerLambertLiquidShader> {
        let mut fields = object(value, "optics")?;
        if let Some(rgb) = fields.remove("absorption") {
            if fields.contains_key("volume_absorption_color")
                || fields.contains_key("volume_absorption_density")
            {
                return Err(invalid(
                    "give optics.absorption or the absorption color/density pair, not both",
                ));
            }
            let rgb: [f32; 3] = decode("optics.absorption", rgb)?;
            if !rgb.iter().all(|c| (0.0..=1e5).contains(c)) {
                return Err(invalid("invalid optics.absorption coefficients"));
            }
            let density = rgb.into_iter().fold(0.0_f32, f32::max);
            fields.insert("volume_absorption_density".into(), density.into());
            fields.insert(
                "volume_absorption_color".into(),
                serde_json::json!(rgb.map(|c| 1. - c / density.max(1e-12))),
            );
        }
        let out = overlay(base, "optics", Value::Object(fields))?;
        out.validate()?;
        Ok(out)
    }
}

impl<'de> Deserialize<'de> for LiquidRecipe {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Self::resolve(None, Value::deserialize(d)?).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn old_snapshot_and_explicitly_disabled_layers_stay_disabled() {
        let mut recipe = LiquidRecipe::from_preset(LiquidPreset::ArterialBlood);
        recipe.optics.clear_fraction = 1.;
        recipe.optics.heterogeneity_strength = 0.;
        recipe.physics.viscosity_zero = None;
        recipe.physics.viscosity_inf = None;
        recipe.physics.relaxation_s = 0.;
        let mut old = serde_json::to_value(&recipe).unwrap();
        for key in ["viscosity_zero", "viscosity_inf", "relaxation_s"] {
            old["physics"].as_object_mut().unwrap().remove(key);
        }
        assert_eq!(serde_json::from_value::<LiquidRecipe>(old).unwrap(), recipe);
        let patched:LiquidRecipe=serde_json::from_value(json!({"preset":"water","viscosity_zero":0.7,"viscosity_inf":0.004,"relaxation_s":2.,"optics":{"clear_fraction":0.4,"color_deep":[0.11,0.04,0.8],"coat_ior":1.6,"subsurface_scale_m":0.03}})).unwrap();
        assert_eq!(patched.physics.carreau(), Some((0.7, 0.004, 2.)));
        assert_eq!(patched.optics.coat_ior, 1.6);
        assert_eq!(patched.optics.clear_fraction, 0.4);
        assert_eq!(patched.optics.color_deep, [0.11, 0.04, 0.8]);
    }

    #[test]
    fn single_blood_knob_preserves_every_other_field() {
        let mut expected = LiquidRecipe::from_preset(LiquidPreset::ArterialBlood);
        let actual: LiquidRecipe =
            serde_json::from_value(json!({"preset":"blood","viscosity":0.012})).unwrap();
        expected.physics.viscosity = 0.012;
        assert_eq!(actual, expected);
        let via_alias: LiquidConfig =
            serde_json::from_str(r#"{"preset":"arterial_blood","viscosity":0.012}"#).unwrap();
        assert_eq!(via_alias, expected.physics);
    }

    #[test]
    fn nested_overrides_survive_roundtrip_for_all_profiles() {
        for p in LiquidPreset::ALL {
            let mut reference = LiquidRecipe::from_preset(p);
            reference.physics.surface_tension = 0.045;
            reference.physics.adhesion.strength = 3.;
            reference.physics.whitewater.lifetime_s = 1.23;
            reference.optics.roughness = 0.031;
            reference.meshing.taubin_iters = 1;
            let parsed: LiquidRecipe =
                serde_json::from_value(json!({"preset":p,"physics":{"surface_tension":0.045},
                "adhesion":{"strength":3.},"whitewater":{"lifetime_s":1.23},
                "optics":{"roughness":0.031},"meshing":{"taubin_iters":1}}))
                .unwrap();
            assert_eq!(parsed, reference);
            assert_eq!(
                serde_json::from_str::<LiquidRecipe>(&serde_json::to_string(&parsed).unwrap())
                    .unwrap(),
                reference
            );
        }
    }

    #[test]
    fn all_named_profiles_can_be_recreated_from_raw_settings() {
        for preset in LiquidPreset::ALL {
            let mut expected = LiquidRecipe::from_preset(preset);
            for alias in preset.aliases() {
                let named: LiquidRecipe = serde_json::from_value(json!({"preset":alias})).unwrap();
                assert_eq!(named, expected);
            }
            let mut fields = serde_json::to_value(&expected).unwrap();
            fields["physics"].as_object_mut().unwrap().remove("preset");
            expected.physics.preset = LiquidPreset::Custom;
            let raw: LiquidRecipe = serde_json::from_value(fields).unwrap();
            assert_eq!(raw, expected);
        }
    }

    #[test]
    fn raw_custom_and_named_recipes_use_the_same_units() {
        let mut patch = json!({"rest_density":910,"viscosity":0.013,"ior":1.44,"optics":{"absorption":[35.,240.,730.]}});
        let implicit = LiquidRecipe::resolve(None, patch.clone()).unwrap();
        patch["preset"] = "custom".into();
        let explicit = LiquidRecipe::resolve(None, patch).unwrap();
        assert_eq!(implicit, explicit);
        assert_eq!(explicit.physics.preset, LiquidPreset::Custom);
        assert_eq!(explicit.optics.ior, 1.44);
        assert_eq!(LiquidPreset::parse("ooze"), LiquidPreset::parse("goo"));
        assert_ne!(LiquidPreset::parse("slime"), LiquidPreset::parse("goo"));
        assert!(LiquidRecipe::resolve(None, json!({"optics":{"roughnes":0.3}})).is_err());
    }

    #[test]
    fn foam_partial_inheritance_and_bool_patch_preserve_other_fields() {
        for preset in [
            LiquidPreset::Water,
            LiquidPreset::ArterialBlood,
            LiquidPreset::Oil,
            LiquidPreset::Mercury,
        ] {
            let base = LiquidRecipe::from_preset(preset);
            let mut expected = base.clone();
            expected.physics.foam.clumping = 0.21;
            let parsed: LiquidRecipe = serde_json::from_value(json!({
                "preset": preset,
                "foam": {"clumping": 0.21}
            }))
            .unwrap();
            assert_eq!(parsed, expected);
            assert_eq!(parsed.physics.foam.tint, base.physics.foam.tint);
            assert_eq!(
                parsed.physics.foam.trapped_air_rate,
                base.physics.foam.trapped_air_rate
            );
            assert_eq!(
                parsed.physics.foam.bubble_radius_mm,
                base.physics.foam.bubble_radius_mm
            );

            let mut toggled = base.clone();
            toggled.physics.foam.enabled = !base.physics.foam.enabled;
            let parsed: LiquidRecipe = serde_json::from_value(json!({
                "preset": preset,
                "foam": toggled.physics.foam.enabled
            }))
            .unwrap();
            assert_eq!(parsed, toggled);
            assert_eq!(parsed.physics.foam.clumping, base.physics.foam.clumping);
        }
    }

    #[test]
    fn foam_defaults_follow_preset_and_whitewater_master() {
        let blood = LiquidConfig::from_preset(LiquidPreset::ArterialBlood);
        assert!(blood.uses_whitewater() && !blood.foam.enabled);
        for preset in [
            LiquidPreset::Water,
            LiquidPreset::ThickBlood,
            LiquidPreset::Milk,
        ] {
            let cfg = LiquidConfig::from_preset(preset);
            assert!(cfg.foam.enabled);
            assert_eq!(cfg.foam.enabled, cfg.whitewater.enabled);
        }
        for preset in [
            LiquidPreset::Oil,
            LiquidPreset::Honey,
            LiquidPreset::Ooze,
            LiquidPreset::Slime,
        ] {
            let cfg = LiquidConfig::from_preset(preset);
            assert!(!cfg.foam.enabled);
            assert_eq!(cfg.foam.enabled, cfg.whitewater.enabled);
        }
    }

    #[test]
    fn mixing_rate_inherits_and_validates() {
        let mut expected = LiquidRecipe::from_preset(LiquidPreset::Water);
        expected.physics.mixing_rate = 2.5;
        let flat: LiquidRecipe = serde_json::from_value(json!({
            "preset": "water",
            "mixing_rate": 2.5
        }))
        .unwrap();
        assert_eq!(flat, expected);
        let nested: LiquidRecipe = serde_json::from_value(json!({
            "preset": "water",
            "physics": {"mixing_rate": 2.5}
        }))
        .unwrap();
        assert_eq!(nested, expected);
        assert_eq!(
            LiquidRecipe::from_preset(LiquidPreset::Water)
                .physics
                .mixing_rate,
            0.0
        );
        assert!(LiquidRecipe::resolve(None, json!({"mixing_rate": -0.1})).is_err());
        assert!(LiquidRecipe::resolve(None, json!({"foam": {"clumping": 1.5}})).is_err());
        assert!(LiquidRecipe::resolve(None, json!({"foam": {"bubble_radius_mm": 0.0}})).is_err());
        assert!(LiquidRecipe::resolve(None, json!({"foam": {"dissolve_rate_s": 0.0}})).is_err());
        assert!(LiquidRecipe::resolve(None, json!({"foam": {"unknown": 1.0}})).is_err());
    }

    #[test]
    fn optional_meshing_fields_resolve_and_validate() {
        let closing =
            LiquidRecipe::resolve(None, json!({"meshing": {"closing_iters": 1}})).unwrap();
        assert_eq!(closing.meshing.closing_iters, Some(1));
        assert_eq!(closing.meshing.effective_closing_iters(), 1);
        let simplify =
            LiquidRecipe::resolve(None, json!({"meshing": {"simplify_error_voxels": 0.5}}))
                .unwrap();
        assert_eq!(simplify.meshing.simplify_error_voxels, 0.5);
        assert!(!simplify.meshing.cull_interior_cavities);
        let culled =
            LiquidRecipe::resolve(None, json!({"meshing": {"cull_interior_cavities": true}}))
                .unwrap();
        assert!(culled.meshing.cull_interior_cavities);
        assert!(
            LiquidRecipe::resolve(None, json!({"meshing": {"simplify_error_voxels": -0.1}}))
                .is_err()
        );
        assert!(LiquidRecipe::resolve(None, json!({"meshing": {"unknown": 1}})).is_err());
    }
}
