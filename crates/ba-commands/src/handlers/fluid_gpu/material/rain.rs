//! Camera-only exposure ribbons and wet, reflecting receiver surfaces.

use super::super::{playback, validation};
use super::receivers::{self, DropMaterials};
use super::{
    Arg, BeerLambertLiquidShader, GRAPH, R, Variant, input, link, node, rgb, scalar,
    surface_detail, tagged, thin_wall,
};
use ba_fluid_gpu::{
    LiquidPreset,
    materials::liquid_material_preset,
    precipitation::{RainConfig, RainOptics, RainPreset},
};

use crate::handlers::asset::Handles;
use ba_protocol::CommandError;
use blender_sys::BlenderEngine;

pub(in super::super) struct RainMaterials {
    streaks: Option<R>,
    drops: Option<DropMaterials>,
    puddle: Option<R>,
    film: Option<R>,
}

impl RainMaterials {
    /// Keep the caustics undo log and its RNA handles alive through the final
    /// cancellation check, collection swap and frame evaluation in `stage`.
    pub(in super::super) fn stage(
        engine: &BlenderEngine,
        base: &str,
        end: u32,
        build: impl FnOnce(&mut playback::Track<'_>) -> Result<Option<Self>, String>,
    ) -> Result<Vec<String>, CommandError> {
        let _handles =
            Handles::acquire().map_err(|e| validation(e, "Cannot prepare rain materials."))?;
        let mut changes = receivers::Caustics::default();
        let names = playback::stage(engine, base, end, |track| {
            if let Some(drops) = build(track)?.and_then(|materials| materials.drops) {
                changes.enable(&drops, base)?;
            }
            Ok(())
        })?;
        changes.commit();
        Ok(names)
    }

    pub(in super::super) fn new(config: &RainConfig) -> Result<Self, String> {
        let look = liquid_material_preset(if config.preset == RainPreset::BloodRain {
            LiquidPreset::ArterialBlood
        } else {
            LiquidPreset::Water
        });
        let optics = config.optics;
        // Mean chord through a sphere is 2/3 of its diameter. Use the size
        // range before the artist's screen-width gain, once per material.
        let beam = look.transmittance((config.min_mm + config.max_mm) / 3000.);
        let tint = std::array::from_fn(|i| optics.tint[i] * beam[i]);
        let neon = config.preset == RainPreset::NeonNoir;
        let streaks = config
            .show_streaks
            .then(|| {
                material("streaks", &(&look, optics, tint, neon), |tree| {
                    ribbons(tree, &look, optics, tint, neon)
                })
            })
            .transpose()?;
        let receiver = |label: &str, film: bool| {
            let scale = R::context()?
                .ptr("scene")?
                .ptr("unit_settings")?
                .num("scale_length")?;
            material(label, &(&look, optics, scale, film), |tree| {
                let surface = wet_surface(tree, &look, optics, scale)?;
                if !film {
                    return Ok(surface);
                }
                // A micron-scale partial film over glazing should not repeat
                // the entire reflected emitter on every wet triangle.
                let thickness = attribute(tree, "thickness", -240., -300.)?;
                let fraction = math(tree, "MULTIPLY_ADD", 5., -300.)?;
                fraction.set_bool("use_clamp", true)?;
                link(tree, thickness, 2, fraction.ptr("inputs")?.at(0)?)?;
                constant(fraction, 1, 1600.)?;
                constant(fraction, 2, 0.065)?;
                let clear = node(tree, "ShaderNodeBsdfTransparent", 0., -60.)?;
                let wet = mix_shader(tree, clear, surface, 200., 120.)?;
                link(tree, fraction, 0, input(wet, "Fac")?)?;
                Ok(wet)
            })
        };
        Ok(Self {
            streaks,
            drops: config
                .surface_drops
                .as_ref()
                .map(DropMaterials::new)
                .transpose()?,
            puddle: match &config.puddle {
                Some(puddle) => Some(receivers::puddle(puddle)?),
                None => config
                    .shallow_water
                    .as_ref()
                    .map(|_| receiver("puddle", false))
                    .transpose()?,
            },
            film: config
                .thin_film
                .as_ref()
                .map(|_| receiver("film", true))
                .transpose()?,
        })
    }

    pub(in super::super) fn bind(&mut self, object: R, layer: &str) -> Result<(), String> {
        let material = match layer {
            "rain" => {
                // A ribbon is already a camera-space shutter integral. It
                // must neither cast a solid shadow nor be blurred again.
                object.set_bool("visible_camera", true)?;
                for flag in [
                    "visible_diffuse",
                    "visible_glossy",
                    "visible_transmission",
                    "visible_volume_scatter",
                    "visible_shadow",
                ] {
                    object.set_bool(flag, false)?;
                }
                let cycles = object.ptr("cycles")?;
                cycles.set_bool("use_motion_blur", false)?;
                cycles.set_bool("use_deform_motion", false)?;
                self.streaks.ok_or("rain streaks are hidden")?
            }
            "surface_drops" => {
                return self
                    .drops
                    .as_mut()
                    .ok_or("rain has no surface drops")?
                    .bind(object);
            }
            "shallow_water" => self.puddle.ok_or("rain has no puddle")?,
            "thin_film" => self.film.ok_or("rain has no film")?,
            _ => return Err(format!("unknown rain layer '{layer}'")),
        };
        object.set_ptr("active_material", Some(material))
    }
}

/// One editable graph per look, shared by all keyed frames and cache seeks.
fn material(
    label: &str,
    key: &impl serde::Serialize,
    build: impl FnOnce(R) -> Result<R, String>,
) -> Result<R, String> {
    graph(1, label, key, |tree| Ok((build(tree)?, None)))
}

pub(super) fn graph(
    version: u8,
    label: &str,
    key: &impl serde::Serialize,
    build: impl FnOnce(R) -> Result<(R, Option<R>), String>,
) -> Result<R, String> {
    let digest = blake3::hash(&serde_json::to_vec(key).map_err(|e| e.to_string())?).to_hex();
    let name = format!("BA Rain v{version} · {label} · {}", &digest[..16]);
    let materials = R::data()?.ptr("materials")?;
    if let Some(mat) = materials.named(&name)?
        && tagged(mat, &name)
    {
        return Ok(mat);
    }
    let mat = materials.make("new", &[Arg::Str(&name)])?;
    mat.set_bool("use_nodes", true)?;
    // Never put thousands of subpixel glints in the Cycles light sampler.
    mat.ptr("cycles")?.set_str("emission_sampling", "NONE")?;
    let tree = mat.ptr("node_tree")?;
    tree.ptr("nodes")?.exec("clear", &[])?;
    let (surface, medium) = build(tree)?;
    let output = node(tree, "ShaderNodeOutputMaterial", 450., 300.)?;
    link(tree, surface, 0, input(output, "Surface")?)?;
    if let Some(medium) = medium {
        link(tree, medium, 0, input(output, "Volume")?)?;
    }
    mat.custom(GRAPH, Arg::Str(&name))?;
    Ok(mat)
}

pub(super) fn attribute(tree: R, name: &str, x: f32, y: f32) -> Result<R, String> {
    let n = node(tree, "ShaderNodeAttribute", x, y)?;
    n.set_str("attribute_name", name)?;
    Ok(n)
}

pub(super) fn math(tree: R, op: &str, x: f32, y: f32) -> Result<R, String> {
    let n = node(tree, "ShaderNodeMath", x, y)?;
    n.set_str("operation", op)?;
    Ok(n)
}

pub(super) fn constant(n: R, index: usize, value: f32) -> Result<(), String> {
    n.ptr("inputs")?
        .at(index)?
        .write("default_value", Arg::Num(value.into()))
}

pub(super) fn mix_shader(tree: R, a: R, b: R, x: f32, y: f32) -> Result<R, String> {
    let mix = node(tree, "ShaderNodeMixShader", x, y)?;
    link(tree, a, 0, mix.ptr("inputs")?.at(1)?)?;
    link(tree, b, 0, mix.ptr("inputs")?.at(2)?)?;
    Ok(mix)
}

fn ribbons(
    tree: R,
    look: &BeerLambertLiquidShader,
    optics: RainOptics,
    [r, g, b]: [f32; 3],
    neon: bool,
) -> Result<R, String> {
    // Reserve a broad forward-scattering lobe for backlights. A flat
    // ribbon alone can only refract a narrow slice of the scene.
    const BACKLIGHT: f32 = 0.18;

    // Sample the centres of four constant bands. RGB controls the glint
    // spectrum; alpha is relative coverage of liquid, ice, crown and mist.
    let kind = attribute(tree, "rain_kind", -1810., 100.)?;
    let index = math(tree, "MULTIPLY_ADD", -1570., 100.)?;
    link(tree, kind, 2, index.ptr("inputs")?.at(0)?)?;
    constant(index, 1, 0.25)?;
    constant(index, 2, 0.125)?;
    let palette = node(tree, "ShaderNodeValToRGB", -1320., 100.)?;
    link(tree, index, 0, input(palette, "Fac")?)?;
    let ramp = palette.ptr("color_ramp")?;
    ramp.set_str("interpolation", "CONSTANT")?;
    let stops = ramp.ptr("elements")?;
    stops.at(0)?.write("color", Arg::Array(&[r, g, b, 0.86]))?;
    stops.at(1)?.write("position", Arg::Num(0.75))?;
    stops.at(1)?.write("color", Arg::Array(&[r, g, b, 0.28]))?;
    for (position, color) in [
        (0.25, [0.9 * r.sqrt(), 0.97 * g.sqrt(), b.sqrt(), 1.]),
        (0.5, [r, g, b, 1.]),
    ] {
        stops
            .make("new", &[Arg::Num(position)])?
            .write("color", Arg::Array(&color))?;
    }

    // Geometry already includes shutter dwell, per-flight glint and taper.
    // Apply that weight just once to the entire thin-wall closure.
    let weight = attribute(tree, "rain_weight", -1570., 650.)?;
    let gain = math(tree, "MULTIPLY", -1320., 650.)?;
    link(tree, weight, 2, gain.ptr("inputs")?.at(0)?)?;
    constant(gain, 1, optics.opacity)?;
    let exposure = math(tree, "MULTIPLY", -1030., 650.)?;
    link(tree, gain, 0, exposure.ptr("inputs")?.at(0)?)?;
    link(tree, palette, 1, exposure.ptr("inputs")?.at(1)?)?;
    let coverage = math(tree, "MINIMUM", -815., 650.)?;
    link(tree, exposure, 0, coverage.ptr("inputs")?.at(0)?)?;
    constant(coverage, 1, 0.55)?;

    // After the transparent mix, emitted radiance is tint * x/(1+x),
    // x = coverage * glint. Short, end-on pellets cannot blow out to white.
    let knee = math(tree, "MULTIPLY_ADD", -815., 310.)?;
    link(tree, coverage, 0, knee.ptr("inputs")?.at(0)?)?;
    constant(knee, 1, optics.glint)?;
    constant(knee, 2, 1.)?;
    let radiance = math(tree, "DIVIDE", -585., 310.)?;
    constant(radiance, 0, optics.glint / (1. - BACKLIGHT))?;
    link(tree, knee, 0, radiance.ptr("inputs")?.at(1)?)?;

    let body = node(tree, "ShaderNodeBsdfPrincipled", -345., 175.)?;
    let [red, green, blue, _] = thin_wall(body, look)?;
    let dye = [red * r.sqrt(), green * g.sqrt(), blue * b.sqrt()];
    rgb(body, "Base Color", dye)?;
    scalar(body, "IOR", look.ior)?;
    scalar(body, "Roughness", optics.roughness.hypot(0.08).min(1.))?;
    let ice = math(tree, "COMPARE", -1320., -280.)?;
    link(tree, kind, 2, ice.ptr("inputs")?.at(0)?)?;
    constant(ice, 1, 1.)?;
    constant(ice, 2, 0.25)?;
    let transmission = math(tree, "MULTIPLY_ADD", -815., -280.)?;
    link(tree, ice, 0, transmission.ptr("inputs")?.at(0)?)?;
    constant(transmission, 1, -0.53)?;
    constant(transmission, 2, 0.84)?;
    link(tree, transmission, 0, input(body, "Transmission Weight")?)?;
    let glint = if neon {
        // Glints from opposing cyan and magenta sources slide continuously
        // across the lens. Window coordinates stay fixed as topology changes.
        let coords = node(tree, "ShaderNodeTexCoord", -1540., -600.)?;
        let x = node(tree, "ShaderNodeSeparateXYZ", -1300., -600.)?;
        link(tree, coords, 5, input(x, "Vector")?)?;
        let blend = math(tree, "MULTIPLY_ADD", -1060., -600.)?;
        blend.set_bool("use_clamp", true)?;
        link(tree, x, 0, blend.ptr("inputs")?.at(0)?)?;
        constant(blend, 1, 2.5)?;
        constant(blend, 2, -0.75)?;
        let glow = node(tree, "ShaderNodeMixRGB", -770., -600.)?;
        link(tree, blend, 0, input(glow, "Fac")?)?;
        rgb(glow, "Color1", [(3. * r).min(1.), 0.07 * g, 0.65 * b])?;
        rgb(glow, "Color2", [0.08 * r, g, b])?;
        glow
    } else {
        palette
    };
    link(tree, glint, 0, input(body, "Emission Color")?)?;
    link(tree, radiance, 0, input(body, "Emission Strength")?)?;

    let scatter = node(tree, "ShaderNodeBsdfTranslucent", -345., 410.)?;
    rgb(scatter, "Color", dye)?;
    let drop = mix_shader(tree, body, scatter, -85., 250.)?;
    scalar(drop, "Fac", BACKLIGHT)?;
    let clear = node(tree, "ShaderNodeBsdfTransparent", -85., 535.)?;
    let mix = mix_shader(tree, clear, drop, 165., 420.)?;
    link(tree, coverage, 0, input(mix, "Fac")?)?;
    Ok(mix)
}

/// Both capillary meshes carry the same physical thickness and residual
/// wetness channels. Leave the underlying set material intact: darken its
/// transmitted light and add a smooth coat only where liquid is present.
fn wet_surface(
    tree: R,
    look: &BeerLambertLiquidShader,
    optics: RainOptics,
    scale: f32,
) -> Result<R, String> {
    let body = node(tree, "ShaderNodeBsdfPrincipled", -250., 500.)?;
    let tint = thin_wall(body, look)?;
    let mask = attribute(tree, "wet_mask", -2000., 2510.)?;
    let film = attribute(tree, "thickness", -2000., 2300.)?;
    let wet = math(tree, "MULTIPLY_ADD", -1710., 2420.)?;
    wet.set_bool("use_clamp", true)?;
    link(tree, film, 2, wet.ptr("inputs")?.at(0)?)?;
    constant(wet, 1, 2000.)?;
    link(tree, mask, 2, wet.ptr("inputs")?.at(2)?)?;
    let darken = node(tree, "ShaderNodeMixRGB", -1400., 2420.)?;
    link(tree, wet, 0, input(darken, "Fac")?)?;
    rgb(darken, "Color1", [1.; 3])?;
    rgb(
        darken,
        "Color2",
        std::array::from_fn(|i| tint[i] * (0.72 + 0.19 * optics.tint[i])),
    )?;
    link(tree, darken, 0, input(body, "Base Color")?)?;
    let coat = math(tree, "MULTIPLY", -1100., 2420.)?;
    link(tree, wet, 0, coat.ptr("inputs")?.at(0)?)?;
    constant(coat, 1, look.coat_weight.max(0.32))?;
    link(tree, coat, 0, input(body, "Coat Weight")?)?;
    scalar(body, "IOR", look.ior)?;
    scalar(body, "Transmission Weight", 0.97)?;
    scalar(body, "Coat Roughness", look.coat_roughness.max(0.04))?;
    surface_detail(
        tree,
        body,
        look,
        scale,
        &Variant {
            thin: true,
            ..Variant::legacy()
        },
    )
}
