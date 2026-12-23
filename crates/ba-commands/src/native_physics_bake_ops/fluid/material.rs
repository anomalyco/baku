//! Cycles optics for fluid playback. One managed material per look is shared by every sample
//! of a take: a Principled surface with the look's dielectric values and, for a closed
//! liquid body, Beer–Lambert absorption and scattering in its volume.

use ba_core::dom::{Handle, Kind, NativeEngine, ShimError};
use ba_fluid_gpu::{
    GasPreset,
    materials::{
        BeerLambertLiquidShader, VolumeFireShader, gas_material_preset, material_preset_by_name,
    },
    sequence::{Layer, Sequence},
};
use std::collections::BTreeMap;

/// Custom property that marks a material as one of this module's graphs. Its value is the
/// name the graph was built under, so a renamed or user-made lookalike is never reused.
const GRAPH: &str = "baku_fluid_graph";

const PRINCIPLED: &str = "ShaderNodeBsdfPrincipled";
const OUTPUT: &str = "ShaderNodeOutputMaterial";
/// Name of the volume node of a liquid body.
const MEDIUM: &str = "Medium";

type Result<T> = std::result::Result<T, String>;

fn text(error: ShimError) -> String {
    error.to_string()
}

fn tagged(engine: &NativeEngine, material: Handle, name: &str) -> bool {
    engine
        .idprop_get(material, GRAPH)
        .is_ok_and(|value| value.as_str() == Some(name))
}

fn id_name(engine: &NativeEngine, handle: Handle) -> Result<String> {
    Ok(engine.value(handle).map_err(text)?.id_name().to_owned())
}

/// The material in the object's first filled slot, unless it is a managed graph. A look
/// the user assigned stays on the object when its geometry is replaced.
pub(super) fn user_material(engine: &NativeEngine, object: &str) -> Option<Handle> {
    let object = engine.find(Kind::Object, object).ok()?;
    let material = engine
        .material_slots(object)
        .ok()?
        .into_iter()
        .flatten()
        .next()?;
    if engine.value(material).ok()?.ptr("id.lib") == 0
        && engine
            .idprop_get(material, GRAPH)
            .is_ok_and(|value| value.is_string())
    {
        return None;
    }
    Some(material)
}

pub(super) fn resolved_look(seq: &Sequence) -> Result<BeerLambertLiquidShader> {
    if let Some(optics) = &seq.optics {
        return Ok(optics.clone());
    }
    let preset = seq.look.as_deref().unwrap_or("water");
    material_preset_by_name(preset)
        .ok_or_else(|| format!("unknown liquid look '{preset}'"))?
        .as_liquid()
        .cloned()
        .ok_or_else(|| "a gas shader cannot shade a liquid".to_string())
}

/// The optical preset for a gas/smoke/fire volume. A volume look names its
/// preset directly; a liquid look on a coupled bake or an absent look falls
/// back to the neutral smoke optics.
fn resolved_gas_look(seq: &Sequence) -> VolumeFireShader {
    if let Some(name) = seq.look.as_deref()
        && let Some(preset) = material_preset_by_name(name)
        && let Some(volume) = preset.as_volume()
    {
        return volume.clone();
    }
    gas_material_preset(GasPreset::Smoke)
}

/// Resolve the current node and socket by name as the graph is built.
struct Graph<'a> {
    engine: &'a mut NativeEngine,
    material: String,
}

impl Graph<'_> {
    fn tree(&self) -> Result<Handle> {
        let material = self
            .engine
            .find(Kind::Material, &self.material)
            .map_err(text)?;
        self.engine
            .node_tree(material)
            .map_err(text)?
            .ok_or_else(|| format!("material '{}' has no node tree", self.material))
    }

    /// The node named `node`, or the first node of that type.
    fn node(&self, node: &str) -> Result<Handle> {
        let tree = self.tree()?;
        for handle in self.engine.nodes(tree).map_err(text)? {
            let value = self.engine.value(handle).map_err(text)?;
            if value.string("name") == node || value.string("idname") == node {
                return Ok(handle);
            }
        }
        Err(format!("material '{}' has no {node} node", self.material))
    }

    fn input(&self, node: &str, socket: &str) -> Result<Handle> {
        let handle = self.node(node)?;
        for input in self.engine.inputs(handle).map_err(text)? {
            let value = self.engine.value(input).map_err(text)?;
            if value.string("identifier") == socket || value.string("name") == socket {
                return Ok(input);
            }
        }
        Err(format!("{node} missing input '{socket}'"))
    }

    fn scalar(&mut self, node: &str, socket: &str, value: f32) -> Result<()> {
        let socket = self.input(node, socket)?;
        self.engine.set_socket_float(socket, value).map_err(text)
    }

    fn color(&mut self, node: &str, socket: &str, value: [f32; 4]) -> Result<()> {
        let socket = self.input(node, socket)?;
        self.engine.set_socket_color(socket, value).map_err(text)
    }

    fn vector(&mut self, node: &str, socket: &str, value: [f32; 3]) -> Result<()> {
        let socket = self.input(node, socket)?;
        self.engine.set_socket_vector(socket, value).map_err(text)
    }

    fn flag(&mut self, node: &str, socket: &str, value: bool) -> Result<()> {
        let socket = self.input(node, socket)?;
        self.engine.set_socket_bool(socket, value).map_err(text)
    }

    /// Add a volume shader node with its `(type, name)` inputs and its `Volume` output.
    fn shader(
        &mut self,
        idname: &str,
        name: &str,
        location: [f32; 2],
        inputs: &[(&str, &str)],
    ) -> Result<()> {
        let tree = self.tree()?;
        self.engine
            .create_node_at(tree, idname, name, location)
            .map_err(text)?;
        for (kind, socket) in inputs {
            let node = self.node(name)?;
            self.engine
                .create_input_socket(node, kind, socket, socket)
                .map_err(text)?;
        }
        let node = self.node(name)?;
        self.engine
            .create_output_socket(node, "NodeSocketShader", "Volume", "Volume")
            .map_err(text)?;
        Ok(())
    }

    /// Remove every link of the fresh tree, leaving its nodes unconnected.
    fn clear_links(&mut self) -> Result<()> {
        let tree = self.tree()?;
        let links = self.engine.links(tree).map_err(text)?;
        for link in links {
            self.engine.remove_link(tree, link).map_err(text)?;
        }
        Ok(())
    }

    /// Remove the nodes of one type from the graph.
    fn remove_nodes(&mut self, idname: &str) -> Result<()> {
        let tree = self.tree()?;
        let nodes: Vec<Handle> = self
            .engine
            .nodes(tree)
            .map_err(text)?
            .into_iter()
            .filter(|&node| {
                self.engine
                    .value(node)
                    .is_ok_and(|value| value.string("idname") == idname)
            })
            .collect();
        for node in nodes {
            self.engine.remove_node(tree, node).map_err(text)?;
        }
        Ok(())
    }

    fn link(&mut self, from: &str, output: &str, to: &str, input: &str) -> Result<()> {
        let tree = self.tree()?;
        let from_node = self.node(from)?;
        let from_socket = self
            .engine
            .outputs(from_node)
            .map_err(text)?
            .into_iter()
            .find(|&socket| {
                self.engine
                    .value(socket)
                    .is_ok_and(|value| value.string("identifier") == output)
            })
            .ok_or_else(|| format!("{from} missing output '{output}'"))?;
        let to_node = self.node(to)?;
        let to_socket = self.input(to, input)?;
        self.engine
            .create_link(tree, from_node, from_socket, to_node, to_socket)
            .map(|_| ())
            .map_err(text)
    }
}

/// Absorption and scattering in one Principled Volume node.
///
/// The look gives a scattering coefficient `s` (colour times density) and an absorption
/// coefficient `a` ((1 - colour) times density) per channel. The node scatters
/// `Color * Density` and absorbs `(1 - Color) * (1 - sqrt(Absorption Color)) * Density`, so
/// with `Density = max(s + a)`, `Color = s / Density` and
/// `Absorption Color = (1 - a / (Density - s))²` it has exactly those coefficients. Summing
/// two closures needs an Add Shader node, whose input and output share an identifier the
/// engine keeps distinct.
fn scattering_medium(
    graph: &mut Graph<'_>,
    look: &BeerLambertLiquidShader,
    scale: f32,
) -> Result<()> {
    let scatter = look
        .volume_scatter_color
        .map(|c| c.max(0.0) * look.volume_scatter_density * scale);
    let absorb = look
        .volume_absorption_color
        .map(|c| (1.0 - c).max(0.0) * look.volume_absorption_density * scale);
    let density = (0..3)
        .map(|i| scatter[i] + absorb[i])
        .fold(0.0f32, f32::max);
    let mut color = [0.0, 0.0, 0.0, 1.0];
    let mut absorption = [1.0; 4];
    for i in 0..3 {
        if density > 0.0 {
            color[i] = scatter[i] / density;
        }
        let rest = density - scatter[i];
        if rest > 0.0 {
            absorption[i] = (1.0 - (absorb[i] / rest).min(1.0)).powi(2);
        }
    }
    graph.shader(
        "ShaderNodeVolumePrincipled",
        MEDIUM,
        [-550.0, -320.0],
        &[
            ("NodeSocketColor", "Color"),
            ("NodeSocketFloat", "Density"),
            ("NodeSocketString", "Density Attribute"),
            ("NodeSocketFloatFactor", "Anisotropy"),
            ("NodeSocketColor", "Absorption Color"),
            ("NodeSocketFloat", "Emission Strength"),
            ("NodeSocketFloatFactor", "Blackbody Intensity"),
        ],
    )?;
    graph.color(MEDIUM, "Color", color)?;
    graph.scalar(MEDIUM, "Density", density)?;
    let attribute = graph.input(MEDIUM, "Density Attribute")?;
    graph
        .engine
        .set_socket_string(attribute, "")
        .map_err(text)?;
    graph.scalar(MEDIUM, "Anisotropy", look.volume_anisotropy)?;
    graph.color(MEDIUM, "Absorption Color", absorption)?;
    graph.scalar(MEDIUM, "Emission Strength", 0.0)?;
    graph.scalar(MEDIUM, "Blackbody Intensity", 0.0)
}

/// Scene unit scale: metres per scene unit.
fn unit_scale(engine: &NativeEngine) -> f32 {
    engine
        .active_scene()
        .and_then(|scene| engine.value(scene))
        .map(|scene| scene.float("unit.scale_length"))
        .ok()
        .filter(|scale| scale.is_finite() && *scale > 0.0)
        .unwrap_or(1.0)
}

/// The managed material `name`, created with a Principled surface when it does not exist.
/// Returns the graph and whether it still has to be filled in.
fn managed<'a>(engine: &'a mut NativeEngine, name: &str) -> Result<(Graph<'a>, bool)> {
    // A material of this name that this module does not own stays as it is. The managed
    // one then has a suffixed name, so it is found by its tag.
    let earlier = engine.items(Kind::Material).into_iter().find(|&material| {
        engine.value(material).is_ok_and(|v| v.ptr("id.lib") == 0) && tagged(engine, material, name)
    });
    if let Some(earlier) = earlier {
        let material = id_name(engine, earlier)?;
        return Ok((Graph { engine, material }, false));
    }
    let created = engine.create(Kind::Material, name).map_err(text)?;
    let material = id_name(engine, created)?;
    engine.enable_nodes(created).map_err(text)?;
    Ok((Graph { engine, material }, true))
}

/// Mark a filled-in graph as managed, under the name it was requested by.
fn finish(graph: Graph<'_>, name: &str) -> Result<String> {
    let material = graph
        .engine
        .find(Kind::Material, &graph.material)
        .map_err(text)?;
    graph
        .engine
        .idprop_set(material, GRAPH, serde_json::Value::String(name.to_owned()))
        .map_err(text)?;
    Ok(graph.material)
}

fn principled(graph: &mut Graph<'_>, look: &BeerLambertLiquidShader) -> Result<()> {
    graph.color(PRINCIPLED, "Base Color", look.base_color)?;
    for (key, value) in [
        ("Metallic", look.metallic),
        ("Transmission Weight", look.transmission_weight),
        ("IOR", look.ior),
        ("Roughness", look.roughness),
        ("Specular IOR Level", look.specular),
        ("Subsurface Weight", look.subsurface),
        ("Coat Weight", look.coat_weight),
        ("Coat Roughness", look.coat_roughness),
    ] {
        graph.scalar(PRINCIPLED, key, value)?;
    }
    Ok(())
}

/// Open interfaces have no reliable exit hit. Approximate a short chord
/// with a surface tint instead of marching a volume or a random walk.
fn thin_wall(graph: &mut Graph<'_>, look: &BeerLambertLiquidShader) -> Result<[f32; 4]> {
    graph.flag(PRINCIPLED, "Thin Wall", true)?;
    graph.scalar(PRINCIPLED, "Subsurface Weight", 0.)?;
    let mut tint = [1.; 4];
    let beam = look.transmittance(0.004);
    for i in 0..3 {
        tint[i] = beam[i] * (0.65 + 0.35 * look.color_thin[i]);
    }
    graph.color(PRINCIPLED, "Base Color", tint)?;
    Ok(tint)
}

/// The liquid surface: the look's dielectric with its coat. A turbid look transmits its
/// clear fraction and scatters the rest below the surface; a thin look is an open film.
fn dielectric(
    engine: &mut NativeEngine,
    look: &BeerLambertLiquidShader,
    thin: bool,
) -> Result<String> {
    let scale = unit_scale(engine);
    let digest =
        blake3::hash(&serde_json::to_vec(&(look, scale)).map_err(|e| e.to_string())?).to_hex();
    let revision = if thin { "p1 thin" } else { "p1" };
    let name = format!(
        "BA Fluid {revision} · {:.22} · {}",
        look.name,
        &digest[..16]
    );
    let (mut graph, fresh) = managed(engine, &name)?;
    if !fresh {
        return Ok(graph.material);
    }
    principled(&mut graph, look)?;
    graph.scalar(PRINCIPLED, "Coat IOR", look.coat_ior)?;
    let [r, g, b] = look.coat_tint;
    graph.color(PRINCIPLED, "Coat Tint", [r, g, b, 1.0])?;
    if thin {
        thin_wall(&mut graph, look)?;
        graph.scalar(PRINCIPLED, "Transmission Weight", 0.88)?;
        return finish(graph, &name);
    }
    if look.clear_fraction < 1. {
        graph.scalar(PRINCIPLED, "Transmission Weight", look.clear_fraction)?;
        graph.vector(PRINCIPLED, "Subsurface Radius", look.subsurface_radius)?;
        graph.scalar(
            PRINCIPLED,
            "Subsurface Anisotropy",
            look.subsurface_anisotropy,
        )?;
        graph.scalar(
            PRINCIPLED,
            "Subsurface Scale",
            look.subsurface_scale_m / scale,
        )?;
    }
    // Cycles uses sigma_a = (1 - color) * density. The BSDF stays
    // neutral at *both* interfaces; it is optical path length that tints.
    if look.volume_scatter_density > 0.0 {
        scattering_medium(&mut graph, look, scale)?;
    } else {
        graph.shader(
            "ShaderNodeVolumeAbsorption",
            MEDIUM,
            [-550.0, -320.0],
            &[("NodeSocketColor", "Color"), ("NodeSocketFloat", "Density")],
        )?;
        let [r, g, b] = look.volume_absorption_color;
        graph.color(MEDIUM, "Color", [r, g, b, 1.0])?;
        graph.scalar(MEDIUM, "Density", look.volume_absorption_density * scale)?;
    }
    graph.link(MEDIUM, "Volume", OUTPUT, "Volume")?;
    finish(graph, &name)
}

/// Airborne spray: a thin refracting lens. It does not take the opaque colour or the
/// subsurface thickness of an entire column of the carrier.
fn droplet_material(engine: &mut NativeEngine, look: &BeerLambertLiquidShader) -> Result<String> {
    let scale = unit_scale(engine);
    let digest =
        blake3::hash(&serde_json::to_vec(&(look, scale)).map_err(|e| e.to_string())?).to_hex();
    let name = format!("BA drops p1 · {:.16} · {}", look.name, &digest[..16]);
    let (mut graph, fresh) = managed(engine, &name)?;
    if !fresh {
        return Ok(graph.material);
    }
    principled(&mut graph, look)?;
    if look.clear_fraction < 1. {
        thin_wall(&mut graph, look)?;
    } else {
        let [r, g, b, a] = look.base_color.map(|c| 0.84 + 0.16 * c);
        graph.color(PRINCIPLED, "Base Color", [r, g, b, a])?;
    }
    for (key, value) in [
        ("Transmission Weight", 0.995),
        ("Roughness", 0.032),
        ("Subsurface Weight", 0.0),
        ("Coat Weight", 0.32),
        ("Coat Roughness", 0.026),
    ] {
        graph.scalar(PRINCIPLED, key, value)?;
    }
    finish(graph, &name)
}

/// Cycles Principled Volume optics for a gas, smoke or fire volume. Only the
/// Volume input of the material output is linked: the VDB grids drive density
/// and temperature, never a uniform surface or emission box.
fn gas_material(engine: &mut NativeEngine, look: &VolumeFireShader) -> Result<String> {
    let name = format!("baku_fluid_gas_{}", look.name);
    let (mut graph, fresh) = managed(engine, &name)?;
    if !fresh {
        return Ok(graph.material);
    }
    graph.clear_links()?;
    graph.remove_nodes(PRINCIPLED)?;
    graph.shader(
        "ShaderNodeVolumePrincipled",
        MEDIUM,
        [-550.0, -320.0],
        &[
            ("NodeSocketColor", "Color"),
            ("NodeSocketFloat", "Density"),
            ("NodeSocketString", "Density Attribute"),
            ("NodeSocketFloat", "Anisotropy"),
            ("NodeSocketFloat", "Emission Strength"),
            ("NodeSocketFloatFactor", "Blackbody Intensity"),
            ("NodeSocketColor", "Blackbody Tint"),
            ("NodeSocketFloat", "Temperature"),
            ("NodeSocketString", "Temperature Attribute"),
        ],
    )?;
    let [r, g, b] = look.smoke_color;
    graph.color(MEDIUM, "Color", [r, g, b, 1.0])?;
    graph.scalar(MEDIUM, "Density", look.density_scale)?;
    graph.scalar(MEDIUM, "Anisotropy", look.anisotropy)?;
    graph.scalar(MEDIUM, "Emission Strength", 0.0)?;
    graph.scalar(MEDIUM, "Blackbody Intensity", look.blackbody_intensity)?;
    let [r, g, b] = look.blackbody_tint;
    graph.color(MEDIUM, "Blackbody Tint", [r, g, b, 1.0])?;
    graph.scalar(MEDIUM, "Temperature", look.temperature_scale)?;
    let density_attribute = graph.input(MEDIUM, "Density Attribute")?;
    graph
        .engine
        .set_socket_string(density_attribute, &look.density_attribute)
        .map_err(text)?;
    let temperature_attribute = graph.input(MEDIUM, "Temperature Attribute")?;
    graph
        .engine
        .set_socket_string(temperature_attribute, &look.temperature_attribute)
        .map_err(text)?;
    graph.link(MEDIUM, "Volume", OUTPUT, "Volume")?;
    finish(graph, &name)
}

/// Cycles optics for a precipitation take: camera streaks, wet receivers, glass drops.
pub(super) struct RainMaterials {
    streaks: Option<String>,
    puddle: Option<String>,
    film: Option<String>,
    drops: Option<[String; 4]>,
}

fn rain_look(
    _config: &ba_fluid_gpu::precipitation::RainConfig,
    blood: bool,
) -> BeerLambertLiquidShader {
    let preset = if blood {
        ba_fluid_gpu::LiquidPreset::ArterialBlood
    } else {
        ba_fluid_gpu::LiquidPreset::Water
    };
    ba_fluid_gpu::materials::liquid_material_preset(preset)
}

fn rain_graph(
    engine: &mut NativeEngine,
    version: u8,
    label: &str,
    key: &impl serde::Serialize,
    build: impl FnOnce(&mut Graph<'_>) -> Result<()>,
) -> Result<String> {
    let digest = blake3::hash(&serde_json::to_vec(key).map_err(|e| e.to_string())?).to_hex();
    let name = format!("BA Rain v{version} · {label} · {}", &digest[..16]);
    let (mut graph, fresh) = managed(engine, &name)?;
    if !fresh {
        return Ok(graph.material);
    }
    build(&mut graph)?;
    finish(graph, &name)
}

impl RainMaterials {
    pub(super) fn resolve(
        engine: &mut NativeEngine,
        config: &ba_fluid_gpu::precipitation::RainConfig,
    ) -> Result<Self> {
        use ba_fluid_gpu::precipitation::{PuddlePreset, RainPreset, SurfacePreset};
        let streaks = config
            .show_streaks
            .then(|| {
                let look = rain_look(config, config.preset == RainPreset::BloodRain);
                let optics = config.optics;
                rain_graph(engine, 2, "streaks", &(&look, optics), |graph| {
                    principled(graph, &look)?;
                    graph.flag(PRINCIPLED, "Thin Wall", true)?;
                    let [r, g, b] = optics.tint;
                    graph.color(PRINCIPLED, "Base Color", [r, g, b, 1.0])?;
                    graph.color(PRINCIPLED, "Emission Color", [0.0, 0.0, 0.0, 1.0])?;
                    graph.scalar(PRINCIPLED, "Emission Strength", 0.0)?;
                    graph.scalar(PRINCIPLED, "IOR", look.ior)?;
                    graph.scalar(PRINCIPLED, "Roughness", optics.roughness.clamp(0.015, 0.14))?;
                    graph.scalar(PRINCIPLED, "Transmission Weight", 0.88)?;
                    graph.scalar(PRINCIPLED, "Coat Weight", look.coat_weight.max(0.65))?;
                    graph.scalar(PRINCIPLED, "Coat Roughness", 0.03)?;
                    // Feather streak quads smoothly to zero alpha at tail/head tips using
                    // the per-vertex rain_weight attribute (already scaled by optics.opacity).
                    let tree = graph.tree()?;
                    let attr = graph
                        .engine
                        .create_node_at(tree, "ShaderNodeAttribute", "RainWeight", [-320.0, -180.0])
                        .map_err(text)?;
                    graph
                        .engine
                        .create_output_socket(attr, "NodeSocketFloat", "Fac", "Fac")
                        .map_err(text)?;
                    graph
                        .engine
                        .set_json(
                            attr,
                            "attribute_name",
                            serde_json::Value::String("rain_weight".to_owned()),
                        )
                        .map_err(text)?;
                    graph.link("RainWeight", "Fac", PRINCIPLED, "Alpha")
                })
            })
            .transpose()?;
        let receiver = |engine: &mut NativeEngine,
                        label: &str,
                        key: &(BeerLambertLiquidShader, f32, bool),
                        film: bool|
         -> Result<String> {
            let (look, roughness, blood) = key;
            rain_graph(engine, 3, label, key, |graph| {
                let mut filled = look.clone();
                filled.roughness = if *blood {
                    roughness.clamp(0.01, 0.08)
                } else {
                    *roughness
                };
                principled(graph, &filled)?;
                thin_wall(graph, &filled)?;
                if *blood {
                    let beam = filled.transmittance(0.018);
                    graph.color(
                        PRINCIPLED,
                        "Base Color",
                        [
                            beam[0] * (0.45 + 0.55 * filled.color_thin[0]),
                            beam[1] * (0.45 + 0.55 * filled.color_thin[1]),
                            beam[2] * (0.45 + 0.55 * filled.color_thin[2]),
                            1.0,
                        ],
                    )?;
                    graph.scalar(PRINCIPLED, "Transmission Weight", 0.65)?;
                    graph.scalar(PRINCIPLED, "Coat Weight", 0.9)?;
                    graph.scalar(PRINCIPLED, "Coat Roughness", 0.025)?;
                } else {
                    graph.scalar(PRINCIPLED, "Transmission Weight", 0.97)?;
                    graph.scalar(PRINCIPLED, "Coat Weight", filled.coat_weight.max(0.32))?;
                    graph.scalar(
                        PRINCIPLED,
                        "Coat Roughness",
                        filled.coat_roughness.max(0.04),
                    )?;
                }
                graph.scalar(PRINCIPLED, "IOR", filled.ior)?;
                if film {
                    graph.scalar(PRINCIPLED, "Roughness", 0.05)?;
                } else {
                    // Feather the outer puddle shoreline smoothly to zero alpha using the
                    // per-vertex wet_mask computed by the basin solver so the 1–2 mm sheet
                    // blends into the deck instead of ending in a sharp plastic cutout.
                    let tree = graph.tree()?;
                    let attr = graph
                        .engine
                        .create_node_at(tree, "ShaderNodeAttribute", "WetMask", [-320.0, -180.0])
                        .map_err(text)?;
                    graph
                        .engine
                        .create_output_socket(attr, "NodeSocketFloat", "Fac", "Fac")
                        .map_err(text)?;
                    graph
                        .engine
                        .set_json(
                            attr,
                            "attribute_name",
                            serde_json::Value::String("wet_mask".to_owned()),
                        )
                        .map_err(text)?;
                    graph.link("WetMask", "Fac", PRINCIPLED, "Alpha")?;
                }
                Ok(())
            })
        };
        let puddle = match &config.puddle {
            Some(puddle) => {
                let blood = puddle.preset == PuddlePreset::BloodPool
                    || config.preset == RainPreset::BloodRain;
                let look = rain_look(config, blood);
                let key = (look, config.optics.roughness, blood);
                Some(receiver(engine, "puddle", &key, false)?)
            }
            None if config.shallow_water.is_some() => {
                let look = rain_look(config, config.preset == RainPreset::BloodRain);
                let key = (look, config.optics.roughness, false);
                Some(receiver(engine, "puddle", &key, false)?)
            }
            None => None,
        };
        let film = match &config.thin_film {
            Some(film_cfg) if config.surface_drops.is_none() => {
                let blood = config.preset == RainPreset::BloodRain || film_cfg.density > 1030.0;
                let look = rain_look(config, blood);
                let key = (look, config.optics.roughness, blood);
                Some(receiver(engine, "film", &key, true)?)
            }
            _ => None,
        };
        let drops = match &config.surface_drops {
            Some(drops) => {
                let blood = drops.preset == SurfacePreset::BloodOnGlass;
                let mut look = rain_look(config, blood);
                if blood {
                    look.volume_absorption_density *= 8.0;
                    look.volume_scatter_density *= 8.0;
                }
                let make = |engine: &mut NativeEngine, label: &str, version: u8, outside: f32| {
                    let key = (
                        &look,
                        drops.roughness,
                        outside,
                        drops.glass_contact,
                        drops.mist,
                        label,
                    );
                    rain_graph(engine, version, label, &key, |graph| {
                        principled(graph, &look)?;
                        graph.scalar(PRINCIPLED, "IOR", look.ior / outside)?;
                        graph.scalar(PRINCIPLED, "Roughness", drops.roughness.max(0.02))?;
                        if label == "mist" {
                            graph.scalar(PRINCIPLED, "Transmission Weight", 1.0)?;
                            graph.scalar(PRINCIPLED, "Roughness", 0.42)?;
                            graph.color(PRINCIPLED, "Base Color", [1.0, 1.0, 1.0, 1.0])?;
                        } else {
                            graph.scalar(PRINCIPLED, "Transmission Weight", 0.995)?;
                            let [r, g, b] = look.clear_tint;
                            graph.color(PRINCIPLED, "Base Color", [r, g, b, 1.0])?;
                        }
                        Ok(())
                    })
                };
                let front = make(engine, "front", 5, 1.0)?;
                let contact = make(
                    engine,
                    "contact",
                    5,
                    if drops.glass_contact { 1.50 } else { 1.0 },
                )?;
                let trail = make(engine, "trail", 3, 1.0)?;
                let mist = make(engine, "mist", 3, 1.0)?;
                Some([front, contact, trail, mist])
            }
            None => None,
        };
        Ok(Self {
            streaks,
            puddle,
            film,
            drops,
        })
    }

    pub(super) fn bind(
        &self,
        engine: &mut NativeEngine,
        object: &str,
        layer: &str,
        user: Option<Handle>,
    ) -> Result<()> {
        if layer == "surface_drops" {
            let names = self.drops.as_ref().ok_or("rain has no surface drops")?;
            let handle = engine.find(Kind::Object, object).map_err(text)?;
            let mut slots = engine.material_slots(handle).map_err(text)?;
            for (index, name) in names.iter().enumerate() {
                let material = engine.find(Kind::Material, name).map_err(text)?;
                match slots.get(index).copied() {
                    None => {
                        engine.append_material(handle, material).map_err(text)?;
                        slots.push(Some(material));
                    }
                    Some(Some(current)) if current == material => {}
                    Some(_) => engine
                        .set_material_slot(handle, index, Some(material))
                        .map_err(text)?,
                }
            }
            return Ok(());
        }
        let automatic = match layer {
            "rain" => self.streaks.as_ref(),
            "shallow_water" | "puddle" => self.puddle.as_ref(),
            "thin_film" => self.film.as_ref(),
            _ => None,
        };
        let material = match (user, automatic) {
            (Some(handle), _) => handle,
            (_, Some(name)) => engine.find(Kind::Material, name).map_err(text)?,
            _ => return Ok(()),
        };
        let handle = engine.find(Kind::Object, object).map_err(text)?;
        match engine.material_slots(handle).map_err(text)?.first() {
            None => engine.append_material(handle, material).map_err(text)?,
            Some(Some(current)) if *current == material => {}
            Some(_) => engine
                .set_material_slot(handle, 0, Some(material))
                .map_err(text)?,
        }
        Ok(())
    }
}

/// The materials of one take, by name: the ones the request names per layer, and the
/// automatic ones.
pub(super) struct Materials {
    custom: BTreeMap<Layer, String>,
    default: Option<String>,
    liquid: Option<String>,
    droplets: Option<String>,
    /// The open film of a turbid look.
    thin_film: Option<String>,
    /// The Principled Volume optical preset of a gas/smoke/fire volume.
    gas: Option<String>,
}

impl Materials {
    /// Look up the materials the request names and build the automatic ones the take's
    /// layers need.
    pub(super) fn resolve(
        engine: &mut NativeEngine,
        seq: &Sequence,
        names: &BTreeMap<Layer, String>,
    ) -> Result<Self> {
        let mut custom = BTreeMap::new();
        for (&layer, name) in names {
            engine
                .find(Kind::Material, name)
                .map_err(|_| format!("material '{name}' not found"))?;
            custom.insert(layer, name.clone());
        }
        let auto = |layer: Layer| seq.auto_material != Some(false) && !custom.contains_key(&layer);
        let has_liquid = seq.layers.contains_key(&Layer::Liquid) && auto(Layer::Liquid);
        let has_spray =
            (seq.layers.contains_key(&Layer::Spray) || seq.embedded_spray()) && auto(Layer::Spray);
        let has_thin = seq.layers.contains_key(&Layer::ThinFilm) && auto(Layer::ThinFilm);
        let has_vdb = seq.layers.contains_key(&Layer::Vdb) && auto(Layer::Vdb);
        let has_other = seq.layers.keys().any(|layer| {
            !matches!(
                *layer,
                Layer::Vdb | Layer::Liquid | Layer::Spray | Layer::ThinFilm
            ) && auto(*layer)
        });
        let mut default = None;
        let mut liquid = None;
        let mut droplets = None;
        let mut thin_film = None;
        let mut gas = None;
        if has_liquid || has_spray || has_other || has_thin {
            let look = resolved_look(seq)?;
            if has_thin && look.clear_fraction < 1. {
                thin_film = Some(dielectric(engine, &look, true)?);
            }
            if seq.legacy_foam() {
                default = Some(dielectric(engine, &look, false)?);
            } else {
                if has_liquid {
                    liquid = Some(dielectric(engine, &look, false)?);
                }
                if has_other || (has_thin && look.clear_fraction == 1.) {
                    default = Some(dielectric(engine, &look, false)?);
                }
                if has_spray {
                    droplets = Some(droplet_material(engine, &look)?);
                }
            }
        }
        if has_vdb {
            let look = resolved_gas_look(seq);
            gas = Some(gas_material(engine, &look)?);
        }
        Ok(Self {
            custom,
            default,
            liquid,
            droplets,
            thin_film,
            gas,
        })
    }

    /// Put the layer's material in the first slot of `object`. A material the request names
    /// wins, then the look the user had on the object (`user`), then the automatic one.
    pub(super) fn bind(
        &self,
        engine: &mut NativeEngine,
        object: &str,
        layer: Layer,
        user: Option<Handle>,
    ) -> Result<()> {
        let automatic = match layer {
            Layer::Liquid => self.liquid.as_ref().or(self.default.as_ref()),
            Layer::Spray => self.droplets.as_ref().or(self.default.as_ref()),
            Layer::ThinFilm => self.thin_film.as_ref().or(self.default.as_ref()),
            Layer::Vdb => self.gas.as_ref(),
            _ => self.default.as_ref(),
        };
        let named = |name: &String| {
            engine
                .find(Kind::Material, name)
                .map_err(|_| format!("material '{name}' not found"))
        };
        let material = match (self.custom.get(&layer), user, automatic) {
            (Some(name), _, _) => named(name)?,
            (_, Some(handle), _) => handle,
            (_, _, Some(name)) => named(name)?,
            _ => return Ok(()),
        };
        let handle = engine.find(Kind::Object, object).map_err(text)?;
        match engine.material_slots(handle).map_err(text)?.first() {
            None => engine.append_material(handle, material),
            Some(Some(current)) if *current == material => Ok(()),
            Some(_) => engine.set_material_slot(handle, 0, Some(material)),
        }
        .map_err(text)
    }
}
