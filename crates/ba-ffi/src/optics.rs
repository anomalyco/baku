//! Layer-specific dielectrics. Only a caller-supplied material bypasses them.
//!
//! Closed liquid bodies with `clear_fraction < 1.0` (such as `ArterialBlood` and
//! `ThickBlood`) build the full PR #487 multi-node Cycles shader graph:
//! - Dual-BSDF closure mix: opaque `RANDOM_WALK` hemoglobin subsurface body +
//!   pure transmissive mirror-wet clear dielectric (`mix_closure`),
//! - 2-octave micro-ripple normal bump + wet-film coat ripple bump,
//! - 2-octave domain-warped dark oxblood heterogeneity swirl (`rgb_ramp`,
//!   roughness, subsurface scale, clear tint, and turbid/clear balance),
//! - True Beer-Lambert volume absorption + forward-scattering volume medium.
use super::*;
use ba_fluid_gpu::{
    LiquidPreset,
    materials::{BeerLambertLiquidShader as Look, liquid_material_preset},
    precipitation::{PuddlePreset, RainConfig},
};
use ba_scene_graph::{
    MaterialGraph,
    shader::{Link, Node, Value::*},
};
use std::collections::BTreeMap;

#[derive(Clone, Default)]
pub(crate) struct OpticsMatMeta {
    pub absorption: [f32; 3],
    pub scatter: [f32; 3],
    pub anisotropy: f32,
    pub ramp_stops: Vec<(f32, [f32; 4])>,
}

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

fn is_blood_look(l: &Look) -> bool {
    matches!(l.name.as_str(), "arterial_blood" | "thick_blood")
}

/// Build the full PR #487 multi-node Cycles graph for a closed liquid body:
/// dual-BSDF turbid `RANDOM_WALK` subsurface + mirror-wet clear dielectric,
/// 2-octave micro-ripple normal bump, coat ripple bump, swirling dark oxblood
/// heterogeneity (`rgb_ramp`), and Beer-Lambert volume absorption + scatter.
fn build_body_graph(d: &mut Document, l: &Look) -> Result<MaterialGraph> {
    let blood = is_blood_look(l);
    let turbid = l.clear_fraction < 1.0;
    let base_rgb: [f32; 3] = l.base_color[..3].try_into().unwrap();
    let wet_coat = l.coat_weight;
    let coat_rough = if blood {
        l.coat_roughness.clamp(0.012, 0.022)
    } else {
        l.coat_roughness
    };
    let body_sss = if blood {
        l.subsurface.max(0.18)
    } else {
        l.subsurface
    };

    // Node 1 is the primary Principled BSDF (contiguous 1-based IDs required by add_medium).
    let mut g = MaterialGraph::principled(base_rgb);
    shader::set(&mut g, 1, "metallic", F32(l.metallic))?;
    shader::set(&mut g, 1, "roughness", F32(l.roughness))?;
    shader::set(&mut g, 1, "ior", F32(l.ior))?;
    shader::set(&mut g, 1, "specular_ior_level", F32(l.specular))?;
    shader::set(&mut g, 1, "coat", F32(wet_coat))?;
    shader::set(&mut g, 1, "coat_roughness", F32(coat_rough))?;
    shader::set(&mut g, 1, "coat_ior", F32(l.coat_ior))?;
    shader::set(&mut g, 1, "coat_tint", F3(l.coat_tint))?;
    shader::set(&mut g, 1, "thin_wall", I32(0))?;

    // Gate Random-Walk SSS to primary camera rays so turbid liquids (blood,
    // milk, slime, ooze) keep their full translucent look without paying
    // expensive random-walk traversal on every secondary bounce ray.
    let gate_sss = |g: &mut MaterialGraph, weight: f32| -> Result<()> {
        if weight <= 0.0 {
            shader::set(g, 1, "subsurface_weight", F32(0.0))?;
            return Ok(());
        }
        let lp = shader::add(g, "light_path")?;
        let mul = shader::add(g, "math")?;
        shader::set(g, mul, "math_type", Enum("multiply".into()))?;
        shader::set(g, mul, "value2", F32(weight))?;
        shader::link(g, lp, "is_camera_ray", mul, "value1")?;
        shader::link(g, mul, "value", 1, "subsurface_weight")?;
        Ok(())
    };

    let (clear_id, mix_id) = if turbid {
        // Opaque RANDOM_WALK hemoglobin subsurface body branch
        shader::set(&mut g, 1, "transmission", F32(0.0))?;
        shader::set(&mut g, 1, "subsurface_method", Enum("random_walk".into()))?;
        gate_sss(&mut g, body_sss)?;
        shader::set(&mut g, 1, "subsurface_radius", F3(l.subsurface_radius))?;
        shader::set(&mut g, 1, "subsurface_scale", F32(l.subsurface_scale_m))?;
        shader::set(
            &mut g,
            1,
            "subsurface_anisotropy",
            F32(l.subsurface_anisotropy),
        )?;

        // Mirror-wet pure transmissive clear dielectric branch
        let clear = shader::add(&mut g, "principled_bsdf")?;
        let clear_ior = l.clear_ior.unwrap_or((l.ior - 0.02).max(1.0));
        shader::set(&mut g, clear, "base_color", F3(l.clear_tint))?;
        shader::set(&mut g, clear, "metallic", F32(0.0))?;
        shader::set(&mut g, clear, "roughness", F32(coat_rough))?;
        shader::set(&mut g, clear, "ior", F32(clear_ior))?;
        shader::set(&mut g, clear, "specular_ior_level", F32(l.specular))?;
        shader::set(&mut g, clear, "transmission", F32(1.0))?;
        shader::set(&mut g, clear, "coat", F32(wet_coat))?;
        shader::set(&mut g, clear, "coat_roughness", F32(coat_rough))?;
        shader::set(&mut g, clear, "coat_ior", F32(l.coat_ior))?;
        shader::set(&mut g, clear, "coat_tint", F3(l.coat_tint))?;
        shader::set(&mut g, clear, "subsurface_weight", F32(0.0))?;
        shader::set(&mut g, clear, "thin_wall", I32(0))?;

        let mix = shader::add(&mut g, "mix_closure")?;
        shader::set(&mut g, mix, "fac", F32(l.clear_fraction))?;
        shader::link(&mut g, 1, "BSDF", mix, "closure1")?;
        shader::link(&mut g, clear, "BSDF", mix, "closure2")?;
        shader::link(&mut g, mix, "closure", 0, "surface")?;
        (Some(clear), Some(mix))
    } else {
        shader::set(&mut g, 1, "transmission", F32(l.transmission_weight))?;
        gate_sss(&mut g, l.subsurface)?;
        if l.subsurface > 0.0 {
            shader::set(&mut g, 1, "subsurface_method", Enum("random_walk".into()))?;
            shader::set(&mut g, 1, "subsurface_radius", F3(l.subsurface_radius))?;
            shader::set(&mut g, 1, "subsurface_scale", F32(l.subsurface_scale_m))?;
            shader::set(
                &mut g,
                1,
                "subsurface_anisotropy",
                F32(l.subsurface_anisotropy),
            )?;
        }
        (None, None)
    };

    let need_coords = l.micro_ripple_strength > 0.0
        || (l.coat_ripple_strength > 0.0 && wet_coat > 0.0)
        || (l.heterogeneity_strength > 0.0 && turbid);
    let tex_coord = if need_coords {
        Some(shader::add(&mut g, "texture_coordinate")?)
    } else {
        None
    };

    // 2-octave micro-ripple normal bump (high + medium frequency organic liquid shimmer)
    if l.micro_ripple_strength > 0.0
        && let Some(tc) = tex_coord
    {
        let inv_scale = 1.0 / l.micro_ripple_scale.max(1e-5);
        let n1 = shader::add(&mut g, "noise_texture")?;
        shader::set(&mut g, n1, "scale", F32(inv_scale))?;
        shader::set(&mut g, n1, "detail", F32(2.0))?;
        shader::set(&mut g, n1, "dimensions", Enum("3D".into()))?;
        shader::link(&mut g, tc, "object", n1, "vector")?;

        let n2 = shader::add(&mut g, "noise_texture")?;
        shader::set(&mut g, n2, "scale", F32(inv_scale * 2.17))?;
        shader::set(&mut g, n2, "detail", F32(2.0))?;
        shader::set(&mut g, n2, "dimensions", Enum("3D".into()))?;
        shader::link(&mut g, tc, "object", n2, "vector")?;

        let sum = shader::add(&mut g, "math")?;
        shader::set(&mut g, sum, "math_type", Enum("multiply_add".into()))?;
        shader::set(&mut g, sum, "value2", F32(0.32))?;
        shader::link(&mut g, n2, "fac", sum, "value1")?;
        shader::link(&mut g, n1, "fac", sum, "value3")?;

        let bump = shader::add(&mut g, "bump")?;
        shader::set(&mut g, bump, "distance", F32(0.23 * l.micro_ripple_scale))?;
        shader::set(&mut g, bump, "strength", F32(l.micro_ripple_strength))?;
        shader::link(&mut g, sum, "value", bump, "height")?;
        shader::link(&mut g, bump, "normal", 1, "normal")?;
        if let Some(clear) = clear_id {
            shader::link(&mut g, bump, "normal", clear, "normal")?;
        }
        if !turbid && l.coat_ripple_strength == 0.0 && wet_coat > 0.0 {
            shader::link(&mut g, bump, "normal", 1, "coat_normal")?;
        }
    }

    // Independent wet-film coat ripple bump driving Coat Normal
    if l.coat_ripple_strength > 0.0
        && wet_coat > 0.0
        && let Some(tc) = tex_coord
    {
        let cn = shader::add(&mut g, "noise_texture")?;
        shader::set(&mut g, cn, "scale", F32(1.0 / l.coat_ripple_scale.max(1e-5)))?;
        shader::set(&mut g, cn, "detail", F32(1.0))?;
        shader::set(&mut g, cn, "dimensions", Enum("3D".into()))?;
        shader::link(&mut g, tc, "object", cn, "vector")?;

        let cbump = shader::add(&mut g, "bump")?;
        shader::set(&mut g, cbump, "distance", F32(0.08 * l.coat_ripple_scale))?;
        shader::set(&mut g, cbump, "strength", F32(l.coat_ripple_strength))?;
        shader::link(&mut g, cn, "fac", cbump, "height")?;
        shader::link(&mut g, cbump, "normal", 1, "coat_normal")?;
        if let Some(clear) = clear_id {
            shader::link(&mut g, cbump, "normal", clear, "coat_normal")?;
        }
    }

    // Swirling dark oxblood heterogeneity (2-octave domain-warped noise -> ColorRamp + roughness + mix)
    if l.heterogeneity_strength > 0.0
        && let (Some(tc), Some(clear), Some(mix)) = (tex_coord, clear_id, mix_id)
    {
        let s = l.heterogeneity_strength.clamp(0.0, 1.0);
        let base_freq = (0.22 / l.heterogeneity_scale_m.max(1e-4)).max(0.25);

        let coarse = shader::add(&mut g, "noise_texture")?;
        shader::set(&mut g, coarse, "scale", F32(base_freq))?;
        shader::set(&mut g, coarse, "detail", F32(1.6))?;
        shader::set(&mut g, coarse, "distortion", F32(0.65))?;
        shader::set(&mut g, coarse, "dimensions", Enum("3D".into()))?;
        shader::link(&mut g, tc, "object", coarse, "vector")?;

        let fine = shader::add(&mut g, "noise_texture")?;
        shader::set(&mut g, fine, "scale", F32(base_freq * 2.15))?;
        shader::set(&mut g, fine, "detail", F32(1.2))?;
        shader::set(&mut g, fine, "distortion", F32(0.42))?;
        shader::set(&mut g, fine, "dimensions", Enum("3D".into()))?;
        shader::link(&mut g, tc, "object", fine, "vector")?;

        let coarse_w = shader::add(&mut g, "math")?;
        shader::set(&mut g, coarse_w, "math_type", Enum("multiply".into()))?;
        shader::set(&mut g, coarse_w, "value2", F32(0.74))?;
        shader::link(&mut g, coarse, "fac", coarse_w, "value1")?;

        let swirl = shader::add(&mut g, "math")?;
        shader::set(&mut g, swirl, "math_type", Enum("multiply_add".into()))?;
        shader::set(&mut g, swirl, "value2", F32(0.26))?;
        shader::link(&mut g, fine, "fac", swirl, "value1")?;
        shader::link(&mut g, coarse_w, "value", swirl, "value3")?;

        let pigment = shader::add(&mut g, "map_range")?;
        shader::set(&mut g, pigment, "range_type", Enum("smootherstep".into()))?;
        shader::set(&mut g, pigment, "clamp", Bool(true))?;
        shader::set(&mut g, pigment, "from_min", F32(0.26))?;
        shader::set(&mut g, pigment, "from_max", F32(0.74))?;
        shader::set(&mut g, pigment, "to_min", F32(0.5 - 0.5 * s))?;
        shader::set(&mut g, pigment, "to_max", F32(0.5 + 0.5 * s))?;
        shader::link(&mut g, swirl, "value", pigment, "value")?;

        // 3-stop ColorRamp: dark venous clot (color_deep) -> base_color -> bright arterial (color_thin)
        let ramp_id = shader::add(&mut g, "rgb_ramp")?;
        let ramp_data = shader::ramp(
            &[0.0, 0.5, 1.0],
            &[
                [l.color_deep[0], l.color_deep[1], l.color_deep[2], 1.0],
                [base_rgb[0], base_rgb[1], base_rgb[2], 1.0],
                [l.color_thin[0], l.color_thin[1], l.color_thin[2], 1.0],
            ],
        )?;
        let hash = ba_scene_graph::wire::slab_hash(13, 8, 16, 257, &ramp_data);
        shader::set(&mut g, ramp_id, "color_ramp", Array(hash))?;
        d.textures.arrays.insert(hash, ramp_data);
        shader::link(&mut g, pigment, "result", ramp_id, "fac")?;
        shader::link(&mut g, ramp_id, "color", 1, "base_color")?;

        // Modulate transmitted tint through dense venous patches
        let clear_fac = shader::add(&mut g, "map_range")?;
        shader::set(&mut g, clear_fac, "range_type", Enum("smootherstep".into()))?;
        shader::set(&mut g, clear_fac, "clamp", Bool(true))?;
        shader::set(&mut g, clear_fac, "from_min", F32(0.15))?;
        shader::set(&mut g, clear_fac, "from_max", F32(0.82))?;
        shader::set(&mut g, clear_fac, "to_min", F32(0.0))?;
        shader::set(&mut g, clear_fac, "to_max", F32(1.0))?;
        shader::link(&mut g, pigment, "result", clear_fac, "value")?;

        let clear_swirl = shader::add(&mut g, "mix")?;
        shader::set(&mut g, clear_swirl, "mix_type", Enum("mix".into()))?;
        shader::set(&mut g, clear_swirl, "use_clamp", Bool(true))?;
        shader::set(
            &mut g,
            clear_swirl,
            "color1",
            F3([
                l.clear_tint[0] * (1.0 - 0.65 * s),
                l.clear_tint[1] * (1.0 - 0.90 * s),
                l.clear_tint[2] * (1.0 - 0.90 * s),
            ]),
        )?;
        shader::set(&mut g, clear_swirl, "color2", F3(l.clear_tint))?;
        shader::link(&mut g, clear_fac, "result", clear_swirl, "fac")?;
        shader::link(&mut g, clear_swirl, "color", clear, "base_color")?;

        // Modulate turbid/clear closure mix fraction
        let lo_frac = (l.clear_fraction * (1.0 - 0.68 * s)).clamp(0.16, 1.0);
        let hi_frac = (l.clear_fraction + 0.08 * s).min(0.99);
        let frac_map = shader::add(&mut g, "map_range")?;
        shader::set(&mut g, frac_map, "range_type", Enum("linear".into()))?;
        shader::set(&mut g, frac_map, "clamp", Bool(true))?;
        shader::set(&mut g, frac_map, "from_min", F32(0.0))?;
        shader::set(&mut g, frac_map, "from_max", F32(1.0))?;
        shader::set(&mut g, frac_map, "to_min", F32(lo_frac))?;
        shader::set(&mut g, frac_map, "to_max", F32(hi_frac))?;
        shader::link(&mut g, pigment, "result", frac_map, "value")?;
        shader::link(&mut g, frac_map, "result", mix, "fac")?;

        // Subtle organic roughness variation across patches
        let rough_map = shader::add(&mut g, "map_range")?;
        shader::set(&mut g, rough_map, "range_type", Enum("linear".into()))?;
        shader::set(&mut g, rough_map, "clamp", Bool(true))?;
        shader::set(&mut g, rough_map, "from_min", F32(0.0))?;
        shader::set(&mut g, rough_map, "from_max", F32(1.0))?;
        shader::set(&mut g, rough_map, "to_min", F32(l.roughness * 0.84))?;
        shader::set(
            &mut g,
            rough_map,
            "to_max",
            F32((l.roughness * 1.16).min(1.0)),
        )?;
        shader::link(&mut g, pigment, "result", rough_map, "value")?;
        shader::link(&mut g, rough_map, "result", 1, "roughness")?;

        // Subsurface scale variation across fresh vs dense venous zones
        let sss_map = shader::add(&mut g, "map_range")?;
        shader::set(&mut g, sss_map, "range_type", Enum("linear".into()))?;
        shader::set(&mut g, sss_map, "clamp", Bool(true))?;
        shader::set(&mut g, sss_map, "from_min", F32(0.0))?;
        shader::set(&mut g, sss_map, "from_max", F32(1.0))?;
        shader::set(
            &mut g,
            sss_map,
            "to_min",
            F32(l.subsurface_scale_m * 0.68),
        )?;
        shader::set(
            &mut g,
            sss_map,
            "to_max",
            F32(l.subsurface_scale_m * 1.22),
        )?;
        shader::link(&mut g, pigment, "result", sss_map, "value")?;
        shader::link(&mut g, sss_map, "result", 1, "subsurface_scale")?;
    }

    // Beer-Lambert true volume absorption + forward scatter
    ba_core::blend_bridge::add_medium(
        &mut g,
        &mut d.textures.assets,
        l.volume_absorption_color
            .map(|c| (1.0 - c) * l.volume_absorption_density),
        l.volume_scatter_color
            .map(|c| c * l.volume_scatter_density),
        l.volume_anisotropy,
    )
    .map_err(engine)?;
    Ok(g)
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
        let add = |d: &mut Document, role: &str, p: BaPbr| -> Result<u32> {
            let mut graph = p.graph(&mut d.textures.assets).map_err(engine)?;
            let bsdf = &mut graph.nodes.get_mut(&1).unwrap().params;
            bsdf.insert("coat_ior", F32(l.coat_ior));
            bsdf.insert("coat_tint", F3(l.coat_tint));
            if p.sss > 0. {
                bsdf.insert("subsurface_method", Enum("random_walk".into()));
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
                    d,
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
                        d,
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
                d,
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
                d,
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

        // Closed liquid body: full PR #487 multi-node Cycles shader graph
        let body_graph = build_body_graph(d, l)?;
        let body_index = d.scene.materials.len();
        d.scene
            .materials
            .push(p.shader(format!("Liquid.{body_index}.Body")));
        d.textures.graphs.insert(body_index, body_graph);
        let base_rgb: [f32; 3] = l.base_color[..3].try_into().unwrap();
        let turbid = l.clear_fraction < 1.0;
        let ramp_stops = if l.heterogeneity_strength > 0.0 && turbid {
            vec![
                (
                    0.0,
                    [
                        l.color_deep[0],
                        l.color_deep[1],
                        l.color_deep[2],
                        1.0,
                    ],
                ),
                (0.5, [base_rgb[0], base_rgb[1], base_rgb[2], 1.0]),
                (
                    1.0,
                    [
                        l.color_thin[0],
                        l.color_thin[1],
                        l.color_thin[2],
                        1.0,
                    ],
                ),
            ]
        } else {
            Vec::new()
        };
        d.textures.optics_meta.insert(
            body_index,
            OpticsMatMeta {
                absorption: l
                    .volume_absorption_color
                    .map(|c| (1.0 - c) * l.volume_absorption_density),
                scatter: l
                    .volume_scatter_color
                    .map(|c| c * l.volume_scatter_density),
                anisotropy: l.volume_anisotropy,
                ramp_stops,
            },
        );
        let body = body_index as u32;

        // Airborne splash / spray droplets: thin-wall vivid translucent ruby for blood,
        // clean refractive dielectric for clear liquids.
        let spray = if is_blood_look(l) {
            let ruby = if l.name == "thick_blood" {
                [0.46, 0.011, 0.009]
            } else {
                [0.64, 0.016, 0.012]
            };
            add(
                d,
                "Spray",
                BaPbr {
                    base_color: ruby,
                    ior: l.ior,
                    specular: l.specular,
                    transmission: 0.92,
                    roughness: 0.02,
                    sss: 0.0,
                    coat: 1.0,
                    coat_roughness: 0.015,
                    thin_wall: 1,
                    ..Default::default()
                },
            )?
        } else {
            let drops = if l.clear_fraction < 1. {
                thin
            } else {
                BaPbr {
                    base_color: p.base_color.map(|x| 0.84 + 0.16 * x),
                    ..p
                }
            };
            add(
                d,
                "Spray",
                BaPbr {
                    transmission: 0.995,
                    roughness: 0.032,
                    sss: 0.,
                    coat: 0.32,
                    coat_roughness: 0.026,
                    ..drops
                },
            )?
        };
        // Persistent surface-wetting thin film on sticky colliders:
        // damp-satin soaked-in dark crimson stain for blood (NOT mirror-glossy
        // lacquer) with wet_mask -> Principled.Alpha feathering.
        let pool = if is_blood_look(l) {
            let stain = if l.name == "thick_blood" {
                [0.065, 0.0018, 0.0022]
            } else {
                [0.10, 0.0028, 0.003]
            };
            add(
                d,
                "Receiver",
                BaPbr {
                    base_color: stain,
                    ior: l.ior,
                    specular: l.specular,
                    transmission: 0.18,
                    roughness: 0.22,
                    sss: 0.0,
                    coat: 0.30,
                    coat_roughness: 0.15,
                    thin_wall: 1,
                    ..Default::default()
                },
            )?
        } else {
            add(
                d,
                "Receiver",
                BaPbr {
                    transmission: 0.85,
                    roughness: l.roughness.clamp(0.04, 0.14),
                    sss: 0.0,
                    coat: 0.35,
                    coat_roughness: 0.08,
                    ..thin
                },
            )?
        };
        Ok(Self {
            body,
            spray,
            pool,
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
        let mut d = Document::default();
        let look = liquid_material_preset(LiquidPreset::ArterialBlood);
        let jet = Layers::resolve(&mut d, u32::MAX, &look, None).unwrap();
        assert_ne!(jet.body, jet.spray);
        let body = &d.textures.graphs[&(jet.body as usize)];
        // Dual-BSDF turbid RANDOM_WALK + clear mix + Beer-Lambert volume + 2-octave micro-ripples + heterogeneity ColorRamp
        assert!(body.nodes.values().any(|n| n.ty == "add_closure"));
        assert!(body.nodes.values().any(|n| n.ty == "mix_closure"));
        assert_eq!(
            body.nodes.values().filter(|n| n.ty == "principled_bsdf").count(),
            2
        );
        assert_eq!(
            body.nodes[&1].params.get("subsurface_method"),
            Some(&Enum("random_walk".into()))
        );
        // Turbid liquid Random-Walk SSS is gated by Light Path -> Is Camera Ray.
        let sss_link = body
            .links
            .iter()
            .find(|l| l.dst == 1 && l.inlet == "subsurface_weight")
            .expect("turbid liquid subsurface_weight must be camera-ray gated");
        assert!(body.links.iter().any(|l| l.dst == sss_link.src
            && l.out == "is_camera_ray"
            && body.nodes[&l.src].ty == "light_path"));
        // Clear presets (Water) stay free of SSS gating; Milk (SSS=1.0) is gated.
        let milk = Layers::resolve(
            &mut d,
            u32::MAX,
            &liquid_material_preset(LiquidPreset::Milk),
            None,
        )
        .unwrap();
        let milk_body = &d.textures.graphs[&(milk.body as usize)];
        assert!(milk_body.nodes.values().any(|n| n.ty == "light_path"));
        let water = Layers::resolve(
            &mut d,
            u32::MAX,
            &liquid_material_preset(LiquidPreset::Water),
            None,
        )
        .unwrap();
        let water_body = &d.textures.graphs[&(water.body as usize)];
        assert!(!water_body.nodes.values().any(|n| n.ty == "light_path"));
        assert_eq!(water_body.nodes[&1].params.get("subsurface_weight"), Some(&F32(0.0)));
        let body = &d.textures.graphs[&(jet.body as usize)];
        assert!(body.nodes.values().filter(|n| n.ty == "noise_texture").count() >= 4);
        assert!(body.nodes.values().filter(|n| n.ty == "bump").count() >= 2);
        assert!(body.nodes.values().any(|n| n.ty == "rgb_ramp"));
        assert!(!d.textures.arrays.is_empty());
        assert!(
            d.textures
                .assets
                .0
                .values()
                .any(|b| b.starts_with(b"BACL0001"))
        );
        // Ruby translucent Spray droplet material
        let spray = &d.textures.graphs[&(jet.spray as usize)];
        assert_eq!(spray.nodes[&1].params["thin_wall"], I32(1));
        assert_eq!(spray.nodes[&1].params["transmission"], F32(0.92));
        assert_eq!(spray.nodes[&1].params["roughness"], F32(0.02));
        assert_eq!(spray.nodes[&1].params["coat"], F32(1.0));
        // Damp-satin persistent wetting thin-film Receiver material on sticky colliders
        assert_ne!(jet.pool, jet.body);
        let wet = &d.textures.graphs[&(jet.pool as usize)];
        assert_eq!(wet.nodes[&1].params["thin_wall"], I32(1));
        assert_eq!(wet.nodes[&1].params["roughness"], F32(0.22));
        assert_eq!(wet.nodes[&1].params["coat"], F32(0.30));
        assert_eq!(wet.nodes[&1].params["coat_roughness"], F32(0.15));
        assert_eq!(
            wet.nodes[&2].params["attribute"],
            Str(".cycles.attr.wet_mask".into())
        );
        assert!(
            wet.links
                .iter()
                .any(|l| l.src == 2 && l.out == "fac" && l.dst == 1 && l.inlet == "alpha")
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