//! Layer-specific dielectrics. Only a caller-supplied material bypasses them.
use super::*;
use ba_fluid_gpu::{
    LiquidPreset,
    materials::{BeerLambertLiquidShader as Look, liquid_material_preset},
    precipitation::{PuddlePreset, RainConfig},
};
use ba_scene_graph::shader::{Link, Node, Value::*};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct BaLiquidLook {
    pub custom: u32,
    pub ior: f32,
    pub roughness: f32,
    pub transmission: f32,
    pub sss: f32,
    pub base_color: [f32; 3],
    pub absorption_color: [f32; 3],
    pub absorption_density: f32,
    pub scatter_color: [f32; 3],
    pub scatter_density: f32,
    pub anisotropy: f32,
    pub coat: f32,
    pub coat_roughness: f32,
}

impl BaLiquidLook {
    pub(super) fn resolve(self, preset: LiquidPreset) -> Result<Look> {
        let mut l = liquid_material_preset(preset);
        if self.custom != 0 {
            l.base_color[..3].copy_from_slice(&self.base_color);
            l.color_thin = self.base_color;
            l.ior = self.ior;
            l.roughness = self.roughness;
            l.transmission_weight = self.transmission;
            l.clear_fraction = self.transmission;
            l.subsurface = self.sss;
            l.volume_absorption_color = self.absorption_color;
            l.volume_absorption_density = self.absorption_density;
            l.volume_scatter_color = self.scatter_color;
            l.volume_scatter_density = self.scatter_density;
            l.volume_anisotropy = self.anisotropy;
            l.coat_weight = self.coat;
            l.coat_roughness = self.coat_roughness;
            l.validate().map_err(|e| invalid(&e.to_string()))?;
        }
        Ok(l)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Layers {
    pub body: u32,
    pub spray: u32,
    pub pool: u32,
    pub streaks: u32,
}
impl Layers {
    pub fn manual(d: &Document, id: u32) -> Result<Self> {
        film::check_material(d, id)?;
        Ok(Self {
            body: id,
            spray: id,
            pool: id,
            streaks: id,
        })
    }
    pub fn resolve(d: &mut Document, id: u32, l: &Look, rain: Option<&RainConfig>) -> Result<Self> {
        if id != u32::MAX {
            return Self::manual(d, id);
        }
        let mut add = |role: &str, p: BaPbr| -> Result<u32> {
            let mut graph = p.graph(&mut d.textures.assets).map_err(engine)?;
            let bsdf = &mut graph.nodes.get_mut(&1).unwrap().params;
            bsdf.insert("coat_ior", F32(l.coat_ior));
            bsdf.insert("coat_tint", F3(l.coat_tint));
            if p.sss > 0. {
                bsdf.insert("subsurface_radius", F3(l.subsurface_radius));
                bsdf.insert("subsurface_scale", F32(l.subsurface_scale_m));
                bsdf.insert("subsurface_anisotropy", F32(l.subsurface_anisotropy));
            }
            if matches!(role, "Streaks" | "Receiver") {
                bsdf.remove("alpha");
                graph.nodes.insert(
                    2,
                    Node {
                        ty: "attribute",
                        params: BTreeMap::from([(
                            "attribute",
                            Str(if role == "Streaks" {
                                ".cycles.attr.rain_weight"
                            } else {
                                ".cycles.attr.wet_mask"
                            }
                            .into()),
                        )]),
                    },
                );
                graph.links.push(Link {
                    src: 2,
                    out: "fac",
                    dst: 1,
                    inlet: "alpha",
                });
            }
            let index = d.scene.materials.len();
            d.scene
                .materials
                .push(p.shader(format!("Liquid.{index}.{role}")));
            d.textures.graphs.insert(index, graph);
            Ok(index as u32)
        };
        let p = BaPbr {
            base_color: l.base_color[..3].try_into().unwrap(),
            metallic: l.metallic,
            roughness: l.roughness,
            ior: l.ior,
            specular: l.specular,
            coat: l.coat_weight,
            coat_roughness: l.coat_roughness,
            transmission: if l.clear_fraction < 1. {
                l.clear_fraction
            } else {
                l.transmission_weight
            },
            sss: l.subsurface,
            ..Default::default()
        };
        let chord = |m, mix: f32| {
            let beam = l.transmittance(m);
            std::array::from_fn(|i| beam[i] * (1. - mix + mix * l.color_thin[i]))
        };
        let thin = BaPbr {
            thin_wall: 1,
            sss: 0.,
            base_color: chord(0.004, 0.35),
            ..p
        };
        if let Some(cfg) = rain {
            let o = cfg.optics;
            let streaks = if cfg.show_streaks {
                add(
                    "Streaks",
                    BaPbr {
                        base_color: o.tint,
                        roughness: o.roughness.clamp(0.015, 0.14),
                        transmission: 0.88,
                        coat: p.coat.max(0.65),
                        coat_roughness: 0.03,
                        ..thin
                    },
                )?
            } else {
                0
            };
            let blood = cfg
                .puddle
                .as_ref()
                .is_some_and(|pool| pool.preset == PuddlePreset::BloodPool);
            let pool =
                if cfg.puddle.is_some() || cfg.shallow_water.is_some() || cfg.thin_film.is_some() {
                    add(
                        "Receiver",
                        if blood {
                            BaPbr {
                                base_color: chord(0.018, 0.55),
                                transmission: 0.65,
                                coat: 0.9,
                                coat_roughness: 0.025,
                                roughness: o.roughness.clamp(0.01, 0.08),
                                ..thin
                            }
                        } else {
                            BaPbr {
                                transmission: 0.97,
                                coat: p.coat.max(0.32),
                                coat_roughness: p.coat_roughness.max(0.04),
                                roughness: o.roughness,
                                ..thin
                            }
                        },
                    )?
                } else {
                    0
                };
            if cfg.surface_drops.is_none() {
                return Ok(Self {
                    body: pool,
                    spray: pool,
                    pool,
                    streaks,
                });
            }
            let drops = add(
                "Beads",
                BaPbr {
                    transmission: 0.995,
                    roughness: 0.032,
                    coat: 0.32,
                    coat_roughness: 0.026,
                    ..thin
                },
            )?;
            let glass = add(
                "Pane",
                BaPbr {
                    base_color: [1.; 3],
                    ior: 1.5,
                    transmission: 1.,
                    roughness: 0.02,
                    thin_wall: 1,
                    ..Default::default()
                },
            )?;
            return Ok(Self {
                body: glass,
                spray: drops,
                pool,
                streaks,
            });
        }
        let body = add(
            "Body",
            BaPbr {
                volume_absorption_color: l.volume_absorption_color,
                volume_absorption_density: l.volume_absorption_density,
                volume_scatter_color: l.volume_scatter_color,
                volume_scatter_density: l.volume_scatter_density,
                volume_anisotropy: l.volume_anisotropy,
                ..p
            },
        )?;
        let drops = if l.clear_fraction < 1. {
            thin
        } else {
            BaPbr {
                base_color: p.base_color.map(|x| 0.84 + 0.16 * x),
                ..p
            }
        };
        let spray = add(
            "Spray",
            BaPbr {
                transmission: 0.995,
                roughness: 0.032,
                sss: 0.,
                coat: 0.32,
                coat_roughness: 0.026,
                ..drops
            },
        )?;
        Ok(Self {
            body,
            spray,
            pool: body,
            streaks: body,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_fluid_gpu::precipitation::{RainPreset, Streak, streak_surface};

    #[test]
    fn native_layers_separate_closed_volume_open_receiver_and_weighted_rain() {
        let mut d = Document {
            scene: Scene::default(),
            film: Default::default(),
            textures: Default::default(),
            source: None,
            edited: false,
        };
        let look = liquid_material_preset(LiquidPreset::ArterialBlood);
        let jet = Layers::resolve(&mut d, u32::MAX, &look, None).unwrap();
        assert_ne!(jet.body, jet.spray);
        let body = &d.textures.graphs[&(jet.body as usize)];
        assert!(body.nodes.values().any(|n| n.ty == "add_closure"));
        assert!(
            d.textures
                .assets
                .0
                .values()
                .any(|b| b.starts_with(b"BACL0001"))
        );
        let mut cfg = RainPreset::BloodRain.config();
        cfg.puddle = Some(PuddlePreset::BloodPool.config());
        let rain = Layers::resolve(&mut d, u32::MAX, &look, Some(&cfg)).unwrap();
        let streak = &d.textures.graphs[&(rain.streaks as usize)];
        assert_eq!(streak.nodes[&1].params["thin_wall"], I32(1));
        assert!(
            streak
                .links
                .iter()
                .any(|l| l.inlet == "alpha" && l.out == "fac")
        );
        assert_ne!(rain.pool, rain.streaks);
        let pool = &d.textures.graphs[&(rain.pool as usize)];
        assert_eq!(pool.nodes[&1].params["coat"], F32(0.9));
        assert!(pool.links.iter().any(|l| l.inlet == "alpha"));
        assert_eq!(
            pool.nodes[&2].params["attribute"],
            Str(".cycles.attr.wet_mask".into())
        );
        let drop = Streak {
            head: [0., 0., 0.75, 0.003],
            tail: [0., 0., 1., 1.],
            motion: [0.; 4],
        };
        let surface = streak_surface(&cfg, &[drop], Some([1., 0., 0.])).unwrap();
        assert_eq!(surface.mesh.indices.len(), 6);
        let weights = &surface.scalars[0].1;
        assert!(weights[0] == 0. && weights[2] == 0. && weights[1] > 0. && weights[3] > 0.);
        let override_layers = Layers::resolve(&mut d, jet.body, &look, Some(&cfg)).unwrap();
        assert_eq!(override_layers.streaks, jet.body);
        assert_eq!(override_layers.pool, jet.body);
    }
}
