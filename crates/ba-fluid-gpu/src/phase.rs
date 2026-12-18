//! A phase is a patch, not another solver. The four material columns are
//! shared by all sources; the first is always the domain liquid.
use crate::{
    DomainConfig, FluidError, FluidResult, GpuParticle, LiquidRecipe, emitter::LiquidEmitter,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PhaseConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color: Option<[f32; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub absorption: Option<[f32; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub roughness: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subsurface: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ior: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transmission_weight: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rest_density: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub viscosity: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub viscosity_zero: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub viscosity_inf: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub relaxation_s: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shear_thinning_index: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub yield_stress: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub surface_tension: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mixing_rate: Option<f32>,
}

impl PhaseConfig {
    pub fn resolve(&self, domain: &DomainConfig) -> FluidResult<LiquidRecipe> {
        let mut patch =
            serde_json::to_value(self).map_err(|e| FluidError::InvalidConfig(e.to_string()))?;
        let fields = patch.as_object_mut().unwrap();
        // serde_json encodes non-finite Rust floats as null; leave them
        // in the patch so the typed resolver rejects them.
        if let Some([r, g, b]) = self.color {
            fields.remove("color");
            fields.insert("base_color".into(), serde_json::json!([r, g, b, 1.0]));
        }
        let mut recipe = LiquidRecipe::resolve(Some(LiquidRecipe::from_domain(domain)), patch)?;
        if self.mixing_rate.is_none() {
            recipe.physics.mixing_rate = domain.liquid.mixing_rate;
        }
        Ok(recipe)
    }
}

pub(crate) fn parse_phase<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Option<PhaseConfig>, D::Error> {
    match Value::deserialize(d)? {
        Value::Null => Ok(None),
        Value::String(name) => Ok(Some(PhaseConfig {
            preset: Some(name),
            ..Default::default()
        })),
        v => serde_json::from_value(v)
            .map(Some)
            .map_err(serde::de::Error::custom),
    }
}

pub(crate) struct Palette {
    pub recipes: Vec<LiquidRecipe>,
    slots: Vec<usize>,
    pub phase_sss: bool,
}
impl Palette {
    pub fn new(domain: &DomainConfig, emitters: &[LiquidEmitter]) -> FluidResult<Self> {
        let mut recipes = vec![LiquidRecipe::from_domain(domain)];
        let mut slots = Vec::with_capacity(emitters.len());
        for e in emitters {
            let Some(config) = &e.phase else {
                slots.push(0);
                continue;
            };
            let r = config.resolve(domain)?;
            let slot = recipes.iter().position(|p| p == &r).unwrap_or_else(|| {
                recipes.push(r);
                recipes.len() - 1
            });
            if slot > 3 {
                return Err(FluidError::InvalidConfig(
                    "at most three distinct emitter phases plus the domain liquid".into(),
                ));
            }
            slots.push(slot);
        }
        if recipes.len() > 1
            && recipes.iter().any(|r| {
                !(0.2..=5.0).contains(&(r.physics.rest_density / domain.liquid.rest_density))
                    || r.physics.rest_density > 65000.
            })
        {
            return Err(FluidError::InvalidConfig(
                "phase density must fit half precision and be within 0.2–5× domain density".into(),
            ));
        }
        let phase_sss = recipes.len() > 1
            && emitters
                .iter()
                .any(|e| e.phase.as_ref().is_some_and(|p| p.subsurface.is_some()));
        Ok(Self {
            recipes,
            slots,
            phase_sss,
        })
    }

    pub fn mixed(&self) -> bool {
        self.recipes.len() > 1
    }
    pub fn column(&self, f: impl Fn(&LiquidRecipe) -> f32) -> [f32; 4] {
        std::array::from_fn(|i| f(self.recipes.get(i).unwrap_or(&self.recipes[0])))
    }
    pub fn bind(&self, index: usize, batch: &mut [GpuParticle]) {
        let slot = self.slots[index];
        if slot == 0 {
            return;
        }
        let density = self.recipes[slot].physics.rest_density;
        // Negative normal floats have a spare 30-bit payload without NaNs,
        // denormals or loss on Metal. Base-only markers keep their age lane.
        let payload = 1023 << ((slot - 1) * 10);
        for (i, p) in batch.iter_mut().enumerate() {
            let phase = (i as u32).wrapping_mul(2654435769) >> 16;
            p.c2_flags[3] = f32::from_bits(1 | (phase << 3));
            p.pos_mass[3] = density * p.vel_vol[3];
            p.c1_age[3] = f32::from_bits(0x80800000 + payload);
        }
    }
}
impl GpuParticle {
    /// Volume fractions in palette order (domain, then first use of each phase).
    pub fn phase_fractions(&self) -> [f32; 4] {
        let bits = if self.c1_age[3] < 0. {
            self.c1_age[3].to_bits().saturating_sub(0x80800000)
        } else {
            0
        };
        let [a, b, c] = [0, 10, 20].map(|shift| ((bits >> shift) & 1023u32) as f32 / 1023.);
        [(1. - a - b - c).max(0.), a, b, c]
    }
}
