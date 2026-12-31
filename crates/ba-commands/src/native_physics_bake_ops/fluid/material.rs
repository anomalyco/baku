//! Cycles optics for fluid and precipitation playback. One managed material per look is shared
//! by every sample of a take: advected dual-frequency surface micro-ripples, dual-BSDF turbid
//! random-walk + heterogeneity swirl, coat film ripple bump, cellular contact foam dissolve,
//! multi-phase surface Beer-Lambert backface absorption, 3D whitewater droplets/films/bubbles,
//! Principled Volume gas/fire, and precipitation ribbons, pinned shoreline basins, thin films
//! and refractive glass/blood lenses.

mod weather;

use ba_core::dom::{Handle, Kind, NativeEngine, ShimError, StorageField};
use ba_ffi::snow_recipe;
use ba_fluid_gpu::{
    FoamConfig, GasPreset, LiquidPreset,
    materials::{
        BeerLambertLiquidShader, VolumeFireShader, gas_material_preset, liquid_material_preset,
        material_preset_by_name,
    },
    precipitation::{Puddle, PuddlePreset, RainConfig, RainOptics, RainPreset, SurfacePreset},
    sequence::{Layer, Sequence},
};
use serde_json::json;
use std::collections::{BTreeMap, HashMap};

/// Custom property that marks a material as one of this module's graphs. Its value is the
/// name the graph was built under, so a renamed or user-made lookalike is never reused.
const GRAPH: &str = "baku_fluid_graph";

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

#[derive(Clone)]
struct Variant {
    mixed: bool,
    phase_sss: bool,
    foam: Option<FoamConfig>,
    legacy: bool,
    thin: bool,
}

impl Variant {
    fn legacy() -> Self {
        Self {
            mixed: false,
            phase_sss: false,
            foam: None,
            legacy: true,
            thin: false,
        }
    }

    fn from_sequence(seq: &Sequence) -> Self {
        Self {
            mixed: seq.mixed,
            phase_sss: seq.phase_sss,
            foam: seq.foam,
            legacy: false,
            thin: false,
        }
    }

    fn is_legacy(&self) -> bool {
        self.legacy
    }
}

/// Handle-based node-tree builder over `NativeEngine` SDNA records.
struct Builder<'a> {
    engine: &'a mut NativeEngine,
    material: Handle,
    material_name: String,
    tree: Handle,
    attrs: HashMap<String, Handle>,
    light_path_node: Option<Handle>,
    tex_coord_node: Option<Handle>,
    flow_exists_node: Option<Handle>,
}

impl<'a> Builder<'a> {
    /// Look up an existing managed material by its `GRAPH` tag, or create a fresh cleared tree.
    fn open(engine: &'a mut NativeEngine, name: &str) -> Result<std::result::Result<Self, String>> {
        let earlier = engine.items(Kind::Material).into_iter().find(|&material| {
            engine.value(material).is_ok_and(|v| v.ptr("id.lib") == 0)
                && tagged(engine, material, name)
        });
        if let Some(earlier) = earlier {
            return Ok(Err(id_name(engine, earlier)?));
        }
        let material = engine.create(Kind::Material, name).map_err(text)?;
        let material_name = id_name(engine, material)?;
        engine.enable_nodes(material).map_err(text)?;
        let tree = engine
            .node_tree(material)
            .map_err(text)?
            .ok_or_else(|| format!("material '{material_name}' has no node tree"))?;
        for link in engine.links(tree).map_err(text)? {
            engine.remove_link(tree, link).map_err(text)?;
        }
        for node in engine.nodes(tree).map_err(text)? {
            engine.remove_node(tree, node).map_err(text)?;
        }
        Ok(Ok(Self {
            engine,
            material,
            material_name,
            tree,
            attrs: HashMap::new(),
            light_path_node: None,
            tex_coord_node: None,
            flow_exists_node: None,
        }))
    }

    fn finish(self, tag: &str) -> Result<String> {
        self.engine
            .idprop_set(self.material, GRAPH, json!(tag))
            .map_err(text)?;
        Ok(self.material_name)
    }

    fn create(&mut self, idname: &str, label: &str, x: f32, y: f32) -> Result<Handle> {
        self.engine
            .create_node_at(self.tree, idname, label, [x, y])
            .map_err(text)
    }

    fn add_in(&mut self, node: Handle, kind: &str, id: &str, name: &str) -> Result<Handle> {
        self.engine
            .create_input_socket(node, kind, id, name)
            .map_err(text)
    }

    fn add_in_float(
        &mut self,
        node: Handle,
        kind: &str,
        id: &str,
        name: &str,
        v: f32,
    ) -> Result<Handle> {
        let s = self.add_in(node, kind, id, name)?;
        self.engine.set_socket_float(s, v).map_err(text)?;
        Ok(s)
    }

    fn add_in_color(&mut self, node: Handle, id: &str, name: &str, v: [f32; 4]) -> Result<Handle> {
        let s = self.add_in(node, "NodeSocketColor", id, name)?;
        self.engine.set_socket_color(s, v).map_err(text)?;
        Ok(s)
    }

    fn add_in_vec(&mut self, node: Handle, id: &str, name: &str, v: [f32; 3]) -> Result<Handle> {
        let s = self.add_in(node, "NodeSocketVector", id, name)?;
        self.engine.set_socket_vector(s, v).map_err(text)?;
        Ok(s)
    }

    fn add_in_bool(&mut self, node: Handle, id: &str, name: &str, v: bool) -> Result<Handle> {
        let s = self.add_in(node, "NodeSocketBool", id, name)?;
        self.engine.set_socket_bool(s, v).map_err(text)?;
        Ok(s)
    }

    fn add_out(&mut self, node: Handle, kind: &str, id: &str, name: &str) -> Result<Handle> {
        self.engine
            .create_output_socket(node, kind, id, name)
            .map_err(text)
    }

    fn input(&self, node: Handle, socket: &str) -> Result<Handle> {
        for input in self.engine.inputs(node).map_err(text)? {
            let value = self.engine.value(input).map_err(text)?;
            if value.string("identifier") == socket || value.string("name") == socket {
                return Ok(input);
            }
        }
        let idname = self
            .engine
            .value(node)
            .map_or_else(|_| "node".to_owned(), |v| v.string("idname").to_owned());
        Err(format!("{idname} missing input '{socket}'"))
    }

    fn input_at(&self, node: Handle, index: usize) -> Result<Handle> {
        self.engine
            .inputs(node)
            .map_err(text)?
            .into_iter()
            .nth(index)
            .ok_or_else(|| format!("missing input socket at index {index}"))
    }

    fn output(&self, node: Handle, socket: &str) -> Result<Handle> {
        for output in self.engine.outputs(node).map_err(text)? {
            let value = self.engine.value(output).map_err(text)?;
            if value.string("identifier") == socket || value.string("name") == socket {
                return Ok(output);
            }
        }
        let idname = self
            .engine
            .value(node)
            .map_or_else(|_| "node".to_owned(), |v| v.string("idname").to_owned());
        Err(format!("{idname} missing output '{socket}'"))
    }

    fn output_at(&self, node: Handle, index: usize) -> Result<Handle> {
        self.engine
            .outputs(node)
            .map_err(text)?
            .into_iter()
            .nth(index)
            .ok_or_else(|| format!("missing output socket at index {index}"))
    }

    fn scalar(&mut self, node: Handle, socket: &str, value: f32) -> Result<()> {
        let s = self.input(node, socket)?;
        self.engine.set_socket_float(s, value).map_err(text)
    }

    fn constant(&mut self, node: Handle, index: usize, value: f32) -> Result<()> {
        let s = self.input_at(node, index)?;
        self.engine.set_socket_float(s, value).map_err(text)
    }

    fn rgba(&mut self, node: Handle, socket: &str, value: [f32; 4]) -> Result<()> {
        let s = self.input(node, socket)?;
        self.engine.set_socket_color(s, value).map_err(text)
    }

    fn rgb(&mut self, node: Handle, socket: &str, [r, g, b]: [f32; 3]) -> Result<()> {
        self.rgba(node, socket, [r, g, b, 1.0])
    }

    fn vector(&mut self, node: Handle, socket: &str, value: [f32; 3]) -> Result<()> {
        let s = self.input(node, socket)?;
        self.engine.set_socket_vector(s, value).map_err(text)
    }

    fn vector_at(&mut self, node: Handle, index: usize, value: [f32; 3]) -> Result<()> {
        let s = self.input_at(node, index)?;
        self.engine.set_socket_vector(s, value).map_err(text)
    }

    fn flag(&mut self, node: Handle, socket: &str, value: bool) -> Result<()> {
        let s = self.input(node, socket)?;
        self.engine.set_socket_bool(s, value).map_err(text)
    }

    fn set_str(&mut self, node: Handle, key: &str, value: &str) -> Result<()> {
        self.engine.set_str(node, key, value).map_err(text)
    }

    fn set_bool(&mut self, node: Handle, key: &str, value: bool) -> Result<()> {
        self.engine.set_bool(node, key, value).map_err(text)
    }

    fn link_sockets(
        &mut self,
        from_node: Handle,
        from_sock: Handle,
        to_node: Handle,
        to_sock: Handle,
    ) -> Result<()> {
        self.engine
            .create_link(self.tree, from_node, from_sock, to_node, to_sock)
            .map(|_| ())
            .map_err(text)
    }

    fn link(&mut self, from: Handle, out_slot: usize, to: Handle, in_name: &str) -> Result<()> {
        let from_sock = self.output_at(from, out_slot)?;
        let to_sock = self.input(to, in_name)?;
        self.link_sockets(from, from_sock, to, to_sock)
    }

    fn connect(
        &mut self,
        from: Handle,
        out_slot: usize,
        to: Handle,
        in_index: usize,
    ) -> Result<()> {
        let from_sock = self.output_at(from, out_slot)?;
        let to_sock = self.input_at(to, in_index)?;
        self.link_sockets(from, from_sock, to, to_sock)
    }

    fn link_named(
        &mut self,
        from: Handle,
        out_name: &str,
        to: Handle,
        in_name: &str,
    ) -> Result<()> {
        let from_sock = self.output(from, out_name)?;
        let to_sock = self.input(to, in_name)?;
        self.link_sockets(from, from_sock, to, to_sock)
    }

    fn link_named_at(
        &mut self,
        from: Handle,
        out_name: &str,
        to: Handle,
        in_index: usize,
    ) -> Result<()> {
        let from_sock = self.output(from, out_name)?;
        let to_sock = self.input_at(to, in_index)?;
        self.link_sockets(from, from_sock, to, to_sock)
    }

    // ---- Typed ShaderNode constructors ----

    fn output_material(&mut self, x: f32, y: f32) -> Result<Handle> {
        let n = self.create("ShaderNodeOutputMaterial", "Material Output", x, y)?;
        self.add_in(n, "NodeSocketShader", "Surface", "Surface")?;
        self.add_in(n, "NodeSocketShader", "Volume", "Volume")?;
        self.add_in_vec(n, "Displacement", "Displacement", [0.0; 3])?;
        Ok(n)
    }

    fn principled_node(&mut self, label: &str, x: f32, y: f32) -> Result<Handle> {
        let n = self.create("ShaderNodeBsdfPrincipled", label, x, y)?;
        self.add_in_color(n, "Base Color", "Base Color", [0.8, 0.8, 0.8, 1.0])?;
        self.add_in_float(n, "NodeSocketFloatFactor", "Metallic", "Metallic", 0.0)?;
        self.add_in_float(n, "NodeSocketFloatFactor", "Roughness", "Roughness", 0.5)?;
        self.add_in_float(n, "NodeSocketFloat", "IOR", "IOR", 1.5)?;
        self.add_in_float(n, "NodeSocketFloatFactor", "Alpha", "Alpha", 1.0)?;
        self.add_in_bool(n, "Thin Wall", "Thin Wall", false)?;
        self.add_in_vec(n, "Normal", "Normal", [0.0; 3])?;
        self.add_in_float(
            n,
            "NodeSocketFloatFactor",
            "Diffuse Roughness",
            "Diffuse Roughness",
            0.0,
        )?;
        self.add_in_float(
            n,
            "NodeSocketFloatFactor",
            "Subsurface Weight",
            "Subsurface Weight",
            0.0,
        )?;
        self.add_in_vec(n, "Subsurface Radius", "Subsurface Radius", [1.0, 0.2, 0.1])?;
        self.add_in_float(
            n,
            "NodeSocketFloatDistance",
            "Subsurface Scale",
            "Subsurface Scale",
            0.05,
        )?;
        self.add_in_float(
            n,
            "NodeSocketFloatFactor",
            "Subsurface IOR",
            "Subsurface IOR",
            1.4,
        )?;
        self.add_in_float(
            n,
            "NodeSocketFloatFactor",
            "Subsurface Anisotropy",
            "Subsurface Anisotropy",
            0.0,
        )?;
        self.add_in_float(
            n,
            "NodeSocketFloatFactor",
            "Specular IOR Level",
            "Specular IOR Level",
            0.5,
        )?;
        self.add_in_color(n, "Specular Tint", "Specular Tint", [1.0; 4])?;
        self.add_in_float(
            n,
            "NodeSocketFloatFactor",
            "Anisotropic",
            "Anisotropic",
            0.0,
        )?;
        self.add_in_float(
            n,
            "NodeSocketFloatFactor",
            "Anisotropic Rotation",
            "Anisotropic Rotation",
            0.0,
        )?;
        self.add_in_vec(n, "Tangent", "Tangent", [0.0; 3])?;
        self.add_in_float(
            n,
            "NodeSocketFloatFactor",
            "Transmission Weight",
            "Transmission Weight",
            0.0,
        )?;
        self.add_in_float(
            n,
            "NodeSocketFloatFactor",
            "Transmission Dispersion Scale",
            "Transmission Dispersion Scale",
            0.0,
        )?;
        self.add_in_float(
            n,
            "NodeSocketFloat",
            "Transmission Dispersion Abbe Number",
            "Transmission Dispersion Abbe Number",
            20.0,
        )?;
        self.add_in_float(
            n,
            "NodeSocketFloatFactor",
            "Coat Weight",
            "Coat Weight",
            0.0,
        )?;
        self.add_in_float(
            n,
            "NodeSocketFloatFactor",
            "Coat Roughness",
            "Coat Roughness",
            0.03,
        )?;
        self.add_in_float(n, "NodeSocketFloat", "Coat IOR", "Coat IOR", 1.5)?;
        self.add_in_color(n, "Coat Tint", "Coat Tint", [1.0; 4])?;
        self.add_in_vec(n, "Coat Normal", "Coat Normal", [0.0; 3])?;
        self.add_in_float(
            n,
            "NodeSocketFloatFactor",
            "Sheen Weight",
            "Sheen Weight",
            0.0,
        )?;
        self.add_in_float(
            n,
            "NodeSocketFloatFactor",
            "Sheen Roughness",
            "Sheen Roughness",
            0.5,
        )?;
        self.add_in_color(n, "Sheen Tint", "Sheen Tint", [1.0; 4])?;
        self.add_in_color(n, "Emission Color", "Emission Color", [1.0; 4])?;
        self.add_in_float(
            n,
            "NodeSocketFloat",
            "Emission Strength",
            "Emission Strength",
            0.0,
        )?;
        self.add_in_float(
            n,
            "NodeSocketFloatWavelength",
            "Thin Film Thickness",
            "Thin Film Thickness",
            0.0,
        )?;
        self.add_in_float(n, "NodeSocketFloat", "Thin Film IOR", "Thin Film IOR", 1.33)?;
        self.add_out(n, "NodeSocketShader", "BSDF", "BSDF")?;
        Ok(n)
    }

    fn apply_look(&mut self, bsdf: Handle, look: &BeerLambertLiquidShader) -> Result<()> {
        self.rgba(bsdf, "Base Color", look.base_color)?;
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
            self.scalar(bsdf, key, value)?;
        }
        Ok(())
    }

    fn glass_bsdf(&mut self, x: f32, y: f32) -> Result<Handle> {
        let n = self.create("ShaderNodeBsdfGlass", "Glass BSDF", x, y)?;
        self.add_in_color(n, "Color", "Color", [1.0; 4])?;
        self.add_in_float(n, "NodeSocketFloatFactor", "Roughness", "Roughness", 0.0)?;
        self.add_in_float(n, "NodeSocketFloat", "IOR", "IOR", 1.45)?;
        self.add_in_vec(n, "Normal", "Normal", [0.0; 3])?;
        self.add_out(n, "NodeSocketShader", "BSDF", "BSDF")?;
        Ok(n)
    }

    fn transparent_bsdf(&mut self, x: f32, y: f32) -> Result<Handle> {
        let n = self.create("ShaderNodeBsdfTransparent", "Transparent BSDF", x, y)?;
        self.add_in_color(n, "Color", "Color", [1.0; 4])?;
        self.add_out(n, "NodeSocketShader", "BSDF", "BSDF")?;
        Ok(n)
    }

    fn translucent_bsdf(&mut self, x: f32, y: f32) -> Result<Handle> {
        let n = self.create("ShaderNodeBsdfTranslucent", "Translucent BSDF", x, y)?;
        self.add_in_color(n, "Color", "Color", [0.8, 0.8, 0.8, 1.0])?;
        self.add_in_vec(n, "Normal", "Normal", [0.0; 3])?;
        self.add_out(n, "NodeSocketShader", "BSDF", "BSDF")?;
        Ok(n)
    }

    fn mix_shader(&mut self, a: Handle, b: Handle, x: f32, y: f32) -> Result<Handle> {
        let n = self.create("ShaderNodeMixShader", "Mix Shader", x, y)?;
        self.add_in_float(n, "NodeSocketFloatFactor", "Fac", "Fac", 0.5)?;
        self.add_in(n, "NodeSocketShader", "Shader", "Shader")?;
        self.add_in(n, "NodeSocketShader", "Shader_001", "Shader")?;
        self.add_out(n, "NodeSocketShader", "Shader", "Shader")?;
        self.connect(a, 0, n, 1)?;
        self.connect(b, 0, n, 2)?;
        Ok(n)
    }

    fn voronoi_f1(&mut self, scale: f32, x: f32, y: f32) -> Result<Handle> {
        let n = self.create("ShaderNodeTexVoronoi", "Voronoi Texture", x, y)?;
        self.add_in_vec(n, "Vector", "Vector", [0.0; 3])?;
        self.add_in_float(n, "NodeSocketFloat", "W", "W", 0.0)?;
        self.add_in_float(n, "NodeSocketFloat", "Scale", "Scale", scale)?;
        self.add_in_float(n, "NodeSocketFloat", "Detail", "Detail", 0.0)?;
        self.add_in_float(n, "NodeSocketFloat", "Roughness", "Roughness", 0.5)?;
        self.add_in_float(n, "NodeSocketFloat", "Lacunarity", "Lacunarity", 2.0)?;
        self.add_in_float(n, "NodeSocketFloat", "Smoothness", "Smoothness", 1.0)?;
        self.add_in_float(n, "NodeSocketFloat", "Exponent", "Exponent", 0.5)?;
        self.add_in_float(n, "NodeSocketFloat", "Randomness", "Randomness", 1.0)?;
        self.add_out(n, "NodeSocketFloat", "Distance", "Distance")?;
        self.add_out(n, "NodeSocketColor", "Color", "Color")?;
        self.add_out(n, "NodeSocketVector", "Position", "Position")?;
        self.add_out(n, "NodeSocketFloat", "W", "W")?;
        self.add_out(n, "NodeSocketFloat", "Radius", "Radius")?;
        if self
            .engine
            .document()
            .dna()
            .find("NodeTexVoronoi")
            .is_some()
        {
            self.engine
                .create_node_storage(
                    n,
                    "NodeTexVoronoi",
                    &[
                        StorageField::Int("dimensions", 3),
                        StorageField::Int("feature", 0),
                        StorageField::Int("distance", 0),
                        StorageField::Int("normalize", 0),
                    ],
                )
                .map_err(text)?;
        }
        Ok(n)
    }

    fn build_managed(
        engine: &'a mut NativeEngine,
        name: &str,
        build: impl FnOnce(&mut Builder<'_>) -> Result<()>,
    ) -> Result<String> {
        let mut built = Ok(String::new());
        engine
            .defer_evaluation(|eng| {
                built = match Builder::open(eng, name) {
                    Ok(Ok(mut b)) => build(&mut b).and_then(|()| b.finish(name)),
                    Ok(Err(existing)) => Ok(existing),
                    Err(err) => Err(err),
                };
                Ok(())
            })
            .map_err(text)?;
        built
    }

    /// One Attribute node per name, shared by every consumer in the tree.
    fn attribute(&mut self, name: &str, x: f32, y: f32) -> Result<Handle> {
        if let Some(&node) = self.attrs.get(name) {
            return Ok(node);
        }
        let n = self.create("ShaderNodeAttribute", name, x, y)?;
        self.add_out(n, "NodeSocketColor", "Color", "Color")?;
        self.add_out(n, "NodeSocketVector", "Vector", "Vector")?;
        self.add_out(n, "NodeSocketFloat", "Fac", "Fac")?;
        self.add_out(n, "NodeSocketFloat", "Alpha", "Alpha")?;
        self.set_str(n, "attribute_name", name)?;
        self.attrs.insert(name.to_owned(), n);
        Ok(n)
    }

    fn tex_coord(&mut self, x: f32, y: f32) -> Result<Handle> {
        if let Some(n) = self.tex_coord_node {
            return Ok(n);
        }
        let n = self.create("ShaderNodeTexCoord", "Texture Coordinate", x, y)?;
        for out in [
            "Generated",
            "Normal",
            "UV",
            "Object",
            "Camera",
            "Window",
            "Reflection",
        ] {
            self.add_out(n, "NodeSocketVector", out, out)?;
        }
        self.tex_coord_node = Some(n);
        Ok(n)
    }

    fn flow_exists(&mut self, flow_a: Handle, y: f32) -> Result<Handle> {
        if let Some(n) = self.flow_exists_node {
            return Ok(n);
        }
        let length = self.vector_math("LENGTH", -2660.0, y + 320.0)?;
        self.link(flow_a, 1, length, "Vector")?;
        let exists = self.math("GREATER_THAN", -2400.0, y + 320.0)?;
        self.constant(exists, 1, 0.0)?;
        self.link_named_at(length, "Value", exists, 0)?;
        self.flow_exists_node = Some(exists);
        Ok(exists)
    }

    fn lerp_float(
        &mut self,
        a: (Handle, usize),
        b: (Handle, usize),
        fac: (Handle, usize),
        x: f32,
        y: f32,
    ) -> Result<Handle> {
        let diff = self.math("SUBTRACT", x - 140.0, y)?;
        self.connect(b.0, b.1, diff, 0)?;
        self.connect(a.0, a.1, diff, 1)?;
        let out = self.math("MULTIPLY_ADD", x, y)?;
        self.connect(diff, 0, out, 0)?;
        self.connect(fac.0, fac.1, out, 1)?;
        self.connect(a.0, a.1, out, 2)?;
        Ok(out)
    }

    fn noise(&mut self, scale: f32, detail: f32, x: f32, y: f32) -> Result<Handle> {
        let n = self.create("ShaderNodeTexNoise", "Noise Texture", x, y)?;
        self.add_in_vec(n, "Vector", "Vector", [0.0; 3])?;
        self.add_in_float(n, "NodeSocketFloat", "W", "W", 0.0)?;
        self.add_in_float(n, "NodeSocketFloat", "Scale", "Scale", scale)?;
        self.add_in_float(n, "NodeSocketFloat", "Detail", "Detail", detail)?;
        self.add_in_float(n, "NodeSocketFloatFactor", "Roughness", "Roughness", 0.5)?;
        self.add_in_float(n, "NodeSocketFloat", "Lacunarity", "Lacunarity", 2.0)?;
        self.add_in_float(n, "NodeSocketFloat", "Offset", "Offset", 0.0)?;
        self.add_in_float(n, "NodeSocketFloat", "Gain", "Gain", 1.0)?;
        self.add_in_float(n, "NodeSocketFloat", "Distortion", "Distortion", 0.0)?;
        self.add_out(n, "NodeSocketFloat", "Fac", "Fac")?;
        self.add_out(n, "NodeSocketColor", "Color", "Color")?;
        self.engine
            .create_node_storage(
                n,
                "NodeTexNoise",
                &[
                    StorageField::Int("dimensions", 3),
                    StorageField::Int("type", 1),
                    StorageField::Int("normalize", 1),
                ],
            )
            .map_err(text)?;
        Ok(n)
    }

    fn mix_rgb(&mut self, blend_type: &str, x: f32, y: f32) -> Result<Handle> {
        let n = self.create("ShaderNodeMixRGB", "MixRGB", x, y)?;
        self.add_in_float(n, "NodeSocketFloatFactor", "Fac", "Fac", 0.5)?;
        self.add_in_color(n, "Color1", "Color1", [0.5, 0.5, 0.5, 1.0])?;
        self.add_in_color(n, "Color2", "Color2", [0.5, 0.5, 0.5, 1.0])?;
        self.add_out(n, "NodeSocketColor", "Color", "Color")?;
        self.set_str(n, "blend_type", blend_type)?;
        Ok(n)
    }

    fn math(&mut self, op: &str, x: f32, y: f32) -> Result<Handle> {
        let n = self.create("ShaderNodeMath", "Math", x, y)?;
        self.add_in_float(n, "NodeSocketFloat", "Value", "Value", 0.5)?;
        self.add_in_float(n, "NodeSocketFloat", "Value_001", "Value", 0.5)?;
        self.add_in_float(n, "NodeSocketFloat", "Value_002", "Value", 0.5)?;
        self.add_out(n, "NodeSocketFloat", "Value", "Value")?;
        self.set_str(n, "operation", op)?;
        Ok(n)
    }

    fn vector_math(&mut self, op: &str, x: f32, y: f32) -> Result<Handle> {
        let n = self.create("ShaderNodeVectorMath", "Vector Math", x, y)?;
        self.add_in_vec(n, "Vector", "Vector", [0.0; 3])?;
        self.add_in_vec(n, "Vector_001", "Vector", [0.0; 3])?;
        self.add_in_vec(n, "Vector_002", "Vector", [0.0; 3])?;
        self.add_in_float(n, "NodeSocketFloat", "Scale", "Scale", 1.0)?;
        self.add_out(n, "NodeSocketVector", "Vector", "Vector")?;
        self.add_out(n, "NodeSocketFloat", "Value", "Value")?;
        self.set_str(n, "operation", op)?;
        Ok(n)
    }

    fn vector_transform(
        &mut self,
        vector_type: &str,
        convert_from: &str,
        convert_to: &str,
        x: f32,
        y: f32,
    ) -> Result<Handle> {
        let n = self.create("ShaderNodeVectorTransform", "Vector Transform", x, y)?;
        self.add_in_vec(n, "Vector", "Vector", [0.5, 0.5, 0.5])?;
        self.add_out(n, "NodeSocketVector", "Vector", "Vector")?;
        self.engine
            .create_node_storage(
                n,
                "NodeShaderVectTransform",
                &[
                    StorageField::Int("type", 0),
                    StorageField::Int("convert_from", 0),
                    StorageField::Int("convert_to", 1),
                ],
            )
            .map_err(text)?;
        self.set_str(n, "vector_type", vector_type)?;
        self.set_str(n, "convert_from", convert_from)?;
        self.set_str(n, "convert_to", convert_to)?;
        Ok(n)
    }

    fn map_range(
        &mut self,
        interpolation: &str,
        clamp: bool,
        bounds: [f32; 4],
        x: f32,
        y: f32,
    ) -> Result<Handle> {
        let n = self.create("ShaderNodeMapRange", "Map Range", x, y)?;
        let [from_min, from_max, to_min, to_max] = bounds;
        self.add_in_float(n, "NodeSocketFloat", "Value", "Value", 1.0)?;
        self.add_in_float(n, "NodeSocketFloat", "From Min", "From Min", from_min)?;
        self.add_in_float(n, "NodeSocketFloat", "From Max", "From Max", from_max)?;
        self.add_in_float(n, "NodeSocketFloat", "To Min", "To Min", to_min)?;
        self.add_in_float(n, "NodeSocketFloat", "To Max", "To Max", to_max)?;
        self.add_in_float(n, "NodeSocketFloat", "Steps", "Steps", 4.0)?;
        self.add_out(n, "NodeSocketFloat", "Result", "Result")?;
        self.set_str(n, "interpolation_type", interpolation)?;
        self.set_bool(n, "clamp", clamp)?;
        Ok(n)
    }

    fn map_clamped(
        &mut self,
        source: Handle,
        out_slot: usize,
        bounds: [f32; 4],
        x: f32,
        y: f32,
    ) -> Result<Handle> {
        let n = self.map_range("LINEAR", true, bounds, x, y)?;
        self.link(source, out_slot, n, "Value")?;
        Ok(n)
    }

    fn bump(&mut self, x: f32, y: f32) -> Result<Handle> {
        let n = self.create("ShaderNodeBump", "Bump", x, y)?;
        self.add_in_float(n, "NodeSocketFloatFactor", "Strength", "Strength", 1.0)?;
        self.add_in_float(n, "NodeSocketFloat", "Distance", "Distance", 1.0)?;
        self.add_in_float(n, "NodeSocketFloat", "Filter Width", "Filter Width", 0.1)?;
        self.add_in_float(n, "NodeSocketFloat", "Height", "Height", 0.0)?;
        self.add_in_vec(n, "Normal", "Normal", [0.0; 3])?;
        self.add_out(n, "NodeSocketVector", "Normal", "Normal")?;
        Ok(n)
    }

    fn combine_xyz(&mut self, x: f32, y: f32) -> Result<Handle> {
        let n = self.create("ShaderNodeCombineXYZ", "Combine XYZ", x, y)?;
        for axis in ["X", "Y", "Z"] {
            self.add_in_float(n, "NodeSocketFloat", axis, axis, 0.0)?;
        }
        self.add_out(n, "NodeSocketVector", "Vector", "Vector")?;
        Ok(n)
    }

    fn separate_xyz(&mut self, x: f32, y: f32) -> Result<Handle> {
        let n = self.create("ShaderNodeSeparateXYZ", "Separate XYZ", x, y)?;
        self.add_in_vec(n, "Vector", "Vector", [0.0; 3])?;
        for axis in ["X", "Y", "Z"] {
            self.add_out(n, "NodeSocketFloat", axis, axis)?;
        }
        Ok(n)
    }

    fn separate_color(&mut self, x: f32, y: f32) -> Result<Handle> {
        let n = self.create("ShaderNodeSeparateColor", "Separate Color", x, y)?;
        self.add_in_color(n, "Color", "Color", [0.0; 4])?;
        for out in ["Red", "Green", "Blue"] {
            self.add_out(n, "NodeSocketFloat", out, out)?;
        }
        Ok(n)
    }

    fn geometry(&mut self, x: f32, y: f32) -> Result<Handle> {
        let n = self.create("ShaderNodeNewGeometry", "Geometry", x, y)?;
        for out in [
            "Position",
            "Normal",
            "Tangent",
            "True Normal",
            "Incoming",
            "Parametric",
        ] {
            self.add_out(n, "NodeSocketVector", out, out)?;
        }
        for out in ["Backfacing", "Pointiness", "Random Per Island"] {
            self.add_out(n, "NodeSocketFloat", out, out)?;
        }
        Ok(n)
    }

    fn light_path(&mut self, x: f32, y: f32) -> Result<Handle> {
        if let Some(node) = self.light_path_node {
            return Ok(node);
        }
        let n = self.create("ShaderNodeLightPath", "Light Path", x, y)?;
        for out in [
            "Is Camera Ray",
            "Is Shadow Ray",
            "Is Diffuse Ray",
            "Is Glossy Ray",
            "Is Singular Ray",
            "Is Reflection Ray",
            "Is Transmission Ray",
            "Is Volume Scatter Ray",
            "Ray Length",
            "Ray Depth",
            "Diffuse Depth",
            "Glossy Depth",
            "Transparent Depth",
            "Transmission Depth",
            "Portal Depth",
        ] {
            self.add_out(n, "NodeSocketFloat", out, out)?;
        }
        self.light_path_node = Some(n);
        Ok(n)
    }

    fn val_to_rgb(
        &mut self,
        interpolation: &str,
        stops: &[(f32, [f32; 4])],
        x: f32,
        y: f32,
    ) -> Result<Handle> {
        let n = self.create("ShaderNodeValToRGB", "Color Ramp", x, y)?;
        self.add_in_float(n, "NodeSocketFloatFactor", "Fac", "Fac", 0.5)?;
        self.add_out(n, "NodeSocketColor", "Color", "Color")?;
        self.add_out(n, "NodeSocketFloat", "Alpha", "Alpha")?;
        self.engine
            .set_color_ramp(n, interpolation, stops)
            .map_err(text)?;
        Ok(n)
    }

    /// Combined Beer-Lambert absorption and Henyey-Greenstein scattering in one Principled Volume
    /// node named `Medium`, preserving exact per-channel `s = Color * Density` and
    /// `a = (1 - Color) * (1 - sqrt(Absorption Color)) * Density` coefficients.
    fn scattering_medium(&mut self, look: &BeerLambertLiquidShader, scale: f32) -> Result<Handle> {
        let scatter = look
            .volume_scatter_color
            .map(|c| c.max(0.0) * look.volume_scatter_density * scale);
        let absorb = look
            .volume_absorption_color
            .map(|c| (1.0 - c).max(0.0) * look.volume_absorption_density * scale);
        let density = (0..3)
            .map(|i| scatter[i] + absorb[i])
            .fold(0.0_f32, f32::max);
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
        let n = self.create("ShaderNodeVolumePrincipled", "Medium", -550.0, -320.0)?;
        self.add_in_color(n, "Color", "Color", color)?;
        self.add_in_float(n, "NodeSocketFloat", "Density", "Density", density)?;
        let da = self.add_in(
            n,
            "NodeSocketString",
            "Density Attribute",
            "Density Attribute",
        )?;
        self.engine.set_socket_string(da, "").map_err(text)?;
        self.add_in_float(
            n,
            "NodeSocketFloatFactor",
            "Anisotropy",
            "Anisotropy",
            look.volume_anisotropy,
        )?;
        self.add_in_color(n, "Absorption Color", "Absorption Color", absorption)?;
        self.add_in_float(
            n,
            "NodeSocketFloat",
            "Emission Strength",
            "Emission Strength",
            0.0,
        )?;
        self.add_in_float(
            n,
            "NodeSocketFloatFactor",
            "Blackbody Intensity",
            "Blackbody Intensity",
            0.0,
        )?;
        self.add_out(n, "NodeSocketShader", "Volume", "Volume")?;
        Ok(n)
    }
}

/// Sample each staggered solver flow coordinate separately. Interpolating vectors before
/// evaluating noise would slide the pattern every time a phase resets; when flow attributes
/// are absent (`LENGTH(flow_a) == 0`), fall back cleanly to `TexCoord.Object`.
fn advected_noise(b: &mut Builder<'_>, frequency: f32, y: f32) -> Result<Handle> {
    advected_noise_with(b, frequency, 1.0, 0.0, y)
}

fn advected_noise_with(
    b: &mut Builder<'_>,
    frequency: f32,
    detail: f32,
    distortion: f32,
    y: f32,
) -> Result<Handle> {
    let a = b.attribute("flow_a", -2950.0, y)?;
    let b_flow = b.attribute("flow_b", -2950.0, y - 400.0)?;
    let flow_mix = b.attribute("flow_mix", -2950.0, y + 200.0)?;
    let exists = b.flow_exists(a, y)?;
    let object = b.tex_coord(-2670.0, y - 810.0)?;

    let make_noise = |b: &mut Builder<'_>, ny: f32| -> Result<Handle> {
        let n = b.noise(frequency, detail, -2660.0, ny)?;
        if distortion > 0.0 {
            b.scalar(n, "Distortion", distortion)?;
        }
        Ok(n)
    };

    let noise_a = make_noise(b, y)?;
    b.link_named(a, "Vector", noise_a, "Vector")?;
    let noise_b = make_noise(b, y - 400.0)?;
    b.link_named(b_flow, "Vector", noise_b, "Vector")?;
    let noise_obj = make_noise(b, y - 820.0)?;
    b.link_named(object, "Object", noise_obj, "Vector")?;

    // Scalar lerp avoids Float<->Color conversions (3 SVM stack slots each, x3 under Bump).
    let cross = b.lerp_float((noise_a, 0), (noise_b, 0), (flow_mix, 2), -2350.0, y)?;
    b.lerp_float((noise_obj, 0), (cross, 0), (exists, 0), -2090.0, y)
}

/// Independent wet-film coat IOR, tint, and advected ripple bump driving `Coat Normal`.
fn film(
    b: &mut Builder<'_>,
    look: &BeerLambertLiquidShader,
    scale: f32,
    surfaces: &[Handle],
) -> Result<()> {
    let bump = if look.coat_ripple_strength > 0.0 && look.coat_weight > 0.0 {
        let height = advected_noise(b, scale / look.coat_ripple_scale, -2700.0)?;
        let bump = b.bump(-850.0, -2700.0)?;
        b.scalar(bump, "Distance", 0.08 * look.coat_ripple_scale / scale)?;
        b.scalar(bump, "Strength", look.coat_ripple_strength)?;
        b.link(height, 0, bump, "Height")?;
        Some(bump)
    } else {
        None
    };
    for &bsdf in surfaces {
        b.scalar(bsdf, "Coat IOR", look.coat_ior)?;
        b.rgb(bsdf, "Coat Tint", look.coat_tint)?;
        if let Some(bump) = bump {
            b.link(bump, 0, bsdf, "Coat Normal")?;
        }
    }
    Ok(())
}

struct Layers {
    color: Option<Handle>,
    roughness: Option<Handle>,
    fraction: Option<Handle>,
}

/// Turbid input modulation for closed liquids (`clear_fraction < 1.0`): configures the single
/// `RANDOM_WALK` Principled BSDF and returns advected swirl pigment, roughness and clear
/// fraction handles that blend into its inputs, with no second surface BSDF or Mix Shader.
fn layered(
    b: &mut Builder<'_>,
    body: Handle,
    look: &BeerLambertLiquidShader,
    scale: f32,
) -> Result<Layers> {
    b.set_str(body, "subsurface_method", "RANDOM_WALK")?;
    b.vector(body, "Subsurface Radius", look.subsurface_radius)?;
    b.scalar(body, "Subsurface Anisotropy", look.subsurface_anisotropy)?;
    b.scalar(body, "Subsurface Scale", look.subsurface_scale_m / scale)?;

    let mut out = Layers {
        color: None,
        roughness: None,
        fraction: None,
    };
    if look.heterogeneity_strength > 0.0 {
        let swirl = advected_swirl(b, scale / look.heterogeneity_scale_m, -1100.0)?;
        let s = look.heterogeneity_strength.clamp(0.0, 1.0);
        let pigment = b.map_range(
            "SMOOTHERSTEP",
            true,
            [0.26, 0.74, 0.5 - 0.5 * s, 0.5 + 0.5 * s],
            -1560.0,
            -920.0,
        )?;
        b.link(swirl, 0, pigment, "Value")?;

        let deep = b.mix_rgb("MIX", -1100.0, -940.0)?;
        b.rgb(deep, "Color1", look.color_deep)?;
        b.rgba(deep, "Color2", look.base_color)?;
        let deep_fac = b.map_clamped(pigment, 0, [0.0, 0.5, 0.0, 1.0], -1560.0, -1220.0)?;
        b.link(deep_fac, 0, deep, "Fac")?;

        let thin = b.mix_rgb("MIX", -820.0, -940.0)?;
        b.rgb(thin, "Color2", look.color_thin)?;
        let thin_fac = b.map_clamped(pigment, 0, [0.5, 1.0, 0.0, 1.0], -1560.0, -1520.0)?;
        b.link(thin_fac, 0, thin, "Fac")?;
        b.link(deep, 0, thin, "Color1")?;
        out.color = Some(thin);

        let lo_frac = (look.clear_fraction * (1.0 - 0.68 * s)).clamp(0.16, 1.0);
        let hi_frac = (look.clear_fraction + 0.08 * s).min(0.99);
        let fraction = b.map_clamped(pigment, 0, [0.0, 1.0, lo_frac, hi_frac], -1560.0, -1820.0)?;
        out.fraction = Some(fraction);

        let rough = b.map_clamped(
            pigment,
            0,
            [
                0.0,
                1.0,
                look.roughness * (1.0 - 0.16),
                (look.roughness * (1.0 + 0.16)).min(1.0),
            ],
            -1560.0,
            -2120.0,
        )?;
        out.roughness = Some(rough);

        let radius = look.subsurface_scale_m / scale;
        let sss_scale = b.map_clamped(
            pigment,
            0,
            [0.0, 1.0, radius * 0.68, radius * 1.22],
            -1560.0,
            -2420.0,
        )?;
        b.link(sss_scale, 0, body, "Subsurface Scale")?;
    }
    Ok(out)
}

/// Two-octave domain-warped advected swirl field (`0.74 * coarse + 0.26 * fine`) for broad,
/// organic fluid patches and tendrils rather than high-frequency Perlin speckles.
/// Blender's `ShaderNodeTexNoise` already cycles ~4 times per unit coordinate, so scale by
/// `0.22` to align `heterogeneity_scale_m` with physical patch diameter in metres.
fn advected_swirl(b: &mut Builder<'_>, inv_scale_m: f32, y: f32) -> Result<Handle> {
    let base_freq = (0.22 * inv_scale_m).max(0.25);
    let coarse = advected_noise_with(b, base_freq, 1.6, 0.65, y)?;
    let fine = advected_noise_with(b, base_freq * 2.15, 1.2, 0.42, y - 1350.0)?;
    let coarse_w = b.math("MULTIPLY", -1860.0, y)?;
    b.constant(coarse_w, 1, 0.74)?;
    b.connect(coarse, 0, coarse_w, 0)?;
    let combined = b.math("MULTIPLY_ADD", -1710.0, y)?;
    b.constant(combined, 1, 0.26)?;
    b.connect(fine, 0, combined, 0)?;
    b.connect(coarse_w, 0, combined, 2)?;
    Ok(combined)
}

/// Gate Random-Walk subsurface weight to primary camera rays and attenuate it under
/// turbid transmission and foam, keeping closed liquids at a single Principled BSDF.
fn apply_sss(
    b: &mut Builder<'_>,
    bsdf: Handle,
    look: &BeerLambertLiquidShader,
    layers: &Layers,
    source: Option<(Handle, usize)>,
    froth: Option<Handle>,
    turbid: bool,
) -> Result<()> {
    let mut current = source;
    if current.is_none() && look.subsurface > 0.0 {
        let node = b.math("MULTIPLY", -1980.0, 160.0)?;
        b.constant(node, 0, look.subsurface)?;
        b.constant(node, 1, 1.0)?;
        current = Some((node, 0));
    }
    let Some(mut current) = current else {
        return Ok(());
    };
    if turbid {
        if let Some(fraction) = layers.fraction {
            let one_minus = b.math("SUBTRACT", -1760.0, 120.0)?;
            b.constant(one_minus, 0, 1.0)?;
            b.connect(fraction, 0, one_minus, 1)?;
            let mul = b.math("MULTIPLY", -1620.0, 120.0)?;
            b.connect(current.0, current.1, mul, 0)?;
            b.connect(one_minus, 0, mul, 1)?;
            current = (mul, 0);
        } else if look.clear_fraction > 0.0 {
            let mul = b.math("MULTIPLY", -1620.0, 120.0)?;
            b.connect(current.0, current.1, mul, 0)?;
            b.constant(mul, 1, 1.0 - look.clear_fraction)?;
            current = (mul, 0);
        }
    }
    if let Some(froth) = froth {
        let one_minus = b.math("SUBTRACT", -1620.0, 20.0)?;
        b.constant(one_minus, 0, 1.0)?;
        b.connect(froth, 0, one_minus, 1)?;
        let mul = b.math("MULTIPLY", -1480.0, 20.0)?;
        b.connect(current.0, current.1, mul, 0)?;
        b.connect(one_minus, 0, mul, 1)?;
        current = (mul, 0);
    }
    let path = b.light_path(-1480.0, 200.0)?;
    let gate = b.math("MULTIPLY", -1340.0, 200.0)?;
    b.connect(path, 0, gate, 0)?;
    b.connect(current.0, current.1, gate, 1)?;
    b.link(gate, 0, bsdf, "Subsurface Weight")
}

/// Dual-frequency advected micro-ripples, turbid/film layering, multi-phase surface
/// Beer-Lambert backface absorption, and cellular contact foam with exponential age dissolve.
/// Everything blends into the inputs of one Principled BSDF; no surface Mix Shader is emitted.
fn surface_detail(
    b: &mut Builder<'_>,
    bsdf: Handle,
    look: &BeerLambertLiquidShader,
    scale: f32,
    variant: &Variant,
) -> Result<Handle> {
    if look.micro_ripple_strength > 0.0 {
        let mut octave = |coord: &str, y: f32| -> Result<Handle> {
            let flow = b.attribute(coord, -1980.0, y)?;
            let n1 = b.noise(scale / look.micro_ripple_scale, 0.0, -1720.0, y)?;
            b.link(flow, 1, n1, "Vector")?;
            let n2 = b.noise(
                scale * 2.17 / look.micro_ripple_scale,
                0.0,
                -1720.0,
                y - 480.0,
            )?;
            b.link(flow, 1, n2, "Vector")?;
            let sum = b.math("MULTIPLY_ADD", -1490.0, y)?;
            b.constant(sum, 1, 0.32)?;
            b.connect(n2, 0, sum, 0)?;
            b.connect(n1, 0, sum, 2)?;
            Ok(sum)
        };
        let a = octave("flow_a", 1800.0)?;
        let b_oct = octave("flow_b", 770.0)?;
        let flow_mix = b.attribute("flow_mix", -1980.0, -240.0)?;
        let cross = b.mix_rgb("MIX", -1210.0, 1200.0)?;
        b.connect(flow_mix, 2, cross, 0)?;
        b.connect(a, 0, cross, 1)?;
        b.connect(b_oct, 0, cross, 2)?;

        let ripple = b.attribute("ripple", -1980.0, -430.0)?;
        let gain = b.math("MULTIPLY", -1120.0, 810.0)?;
        b.constant(gain, 1, look.micro_ripple_strength)?;
        b.connect(ripple, 2, gain, 0)?;

        let bump = b.bump(-800.0, 1140.0)?;
        b.scalar(bump, "Distance", 0.23 * look.micro_ripple_scale / scale)?;
        b.link(cross, 0, bump, "Height")?;
        b.link(gain, 0, bump, "Strength")?;
        b.link(bump, 0, bsdf, "Normal")?;
        if look.clear_fraction == 1.0 && look.coat_ripple_strength == 0.0 {
            b.link(bump, 0, bsdf, "Coat Normal")?;
        }
    }

    let turbid = look.clear_fraction < 1.0 && !variant.thin;
    let layers = if turbid {
        film(b, look, scale, &[bsdf])?;
        layered(b, bsdf, look, scale)?
    } else {
        if look.coat_ripple_strength > 0.0 || look.coat_ior != 1.45 || look.coat_tint != [1.0; 3] {
            film(b, look, scale, &[bsdf])?;
        }
        Layers {
            color: None,
            roughness: None,
            fraction: None,
        }
    };

    if variant.is_legacy() {
        if let Some(n) = layers.fraction {
            b.link(n, 0, bsdf, "Transmission Weight")?;
        }
        if let Some(n) = layers.color {
            b.link(n, 0, bsdf, "Base Color")?;
        }
        if look.foam_strength > 0.0 {
            let foam_attr = b.attribute("foam", -1980.0, -620.0)?;
            let foam = b.math("MULTIPLY", -1120.0, 345.0)?;
            b.constant(foam, 1, look.foam_strength)?;
            b.connect(foam_attr, 2, foam, 0)?;
            b.link(foam, 0, bsdf, "Sheen Weight")?;

            let rough = b.math("MULTIPLY_ADD", -800.0, 345.0)?;
            b.constant(rough, 1, 0.4)?;
            if let Some(n) = layers.roughness {
                b.connect(n, 0, rough, 2)?;
            } else {
                b.constant(rough, 2, look.roughness)?;
            }
            b.connect(foam, 0, rough, 0)?;
            b.link(rough, 0, bsdf, "Roughness")?;
        } else if let Some(n) = layers.roughness {
            b.link(n, 0, bsdf, "Roughness")?;
        }
        if turbid {
            apply_sss(b, bsdf, look, &layers, None, None, true)?;
        }
        return Ok(bsdf);
    }

    let mut base_color = layers.color.map(|node| (node, 0));
    let mut roughness = layers.roughness.map(|node| (node, 0));
    let mut transmission = layers.fraction.map(|node| (node, 0));
    let transmission_default = if turbid {
        look.clear_fraction
    } else {
        look.transmission_weight
    };
    let mut sss_source = None;

    if variant.mixed {
        let color_attr = b.attribute("mix_color", -1980.0, 1340.0)?;
        let absorption = b.attribute("mix_absorption", -1980.0, 1180.0)?;
        let separate = b.separate_xyz(-1760.0, 1350.0)?;
        b.connect(absorption, 1, separate, 0)?;
        let combine = b.combine_xyz(-1200.0, 1350.0)?;
        let geometry = b.geometry(-1980.0, 1180.0)?;
        let light_path = b.light_path(-1980.0, 1040.0)?;
        for slot in 0..3 {
            let y = 1400.0 - slot as f32 * 150.0;
            let mul = b.math("MULTIPLY", -1560.0, y)?;
            b.connect(separate, slot, mul, 0)?;
            b.link_named_at(light_path, "Ray Length", mul, 1)?;
            let neg = b.math("MULTIPLY", -1400.0, y)?;
            b.constant(neg, 1, -scale)?;
            b.connect(mul, 0, neg, 0)?;
            let exp = b.math("EXPONENT", -1240.0, y)?;
            b.connect(neg, 0, exp, 0)?;
            b.connect(exp, 0, combine, slot)?;
        }
        let beer = b.mix_rgb("MULTIPLY", -1000.0, 1350.0)?;
        if turbid {
            b.rgb(beer, "Color1", look.clear_tint)?;
            b.link_named(geometry, "Backfacing", beer, "Fac")?;
            b.connect(combine, 0, beer, 2)?;
            let tinted = b.mix_rgb("MULTIPLY", -760.0, 1350.0)?;
            b.scalar(tinted, "Fac", 1.0)?;
            b.connect(color_attr, 1, tinted, 1)?;
            b.connect(beer, 0, tinted, 2)?;
            base_color = Some((tinted, 0));
        } else {
            b.link_named(geometry, "Backfacing", beer, "Fac")?;
            b.connect(color_attr, 1, beer, 1)?;
            b.connect(combine, 0, beer, 2)?;
            base_color = Some((beer, 0));
        }
        let mix_rough = b.attribute("mix_roughness", -1980.0, 760.0)?;
        roughness = Some((mix_rough, 2));
        let mix_metal = b.attribute("mix_metallic", -1980.0, 610.0)?;
        b.link(mix_metal, 2, bsdf, "Metallic")?;
        let mix_ior = b.attribute("mix_ior", -1980.0, 480.0)?;
        b.link(mix_ior, 2, bsdf, "IOR")?;
        let mix_trans = b.attribute("mix_transmission", -1980.0, 300.0)?;
        transmission = Some((mix_trans, 2));
        if variant.phase_sss {
            let mix_sss = b.attribute("mix_subsurface", -1980.0, 160.0)?;
            sss_source = Some((mix_sss, 2));
            if !turbid {
                b.scalar(bsdf, "Subsurface Scale", 0.001 / scale.max(1e-6))?;
                b.vector(bsdf, "Subsurface Radius", [1.0, 0.76, 0.49])?;
            }
        }
    }

    let mut froth_handle = None;
    if let Some(foam) = variant.foam.as_ref() {
        let density_attr = b.attribute("foam_density", -1980.0, 920.0)?;
        let coverage = b.math("MULTIPLY", -1530.0, 920.0)?;
        b.constant(coverage, 1, look.foam_strength.sqrt())?;
        b.connect(density_attr, 2, coverage, 0)?;

        let age_attr = b.attribute("foam_age", -1980.0, 660.0)?;
        let decay = b.math("MULTIPLY", -1530.0, 660.0)?;
        b.constant(decay, 1, -0.65 * foam.dissolve_rate_s)?;
        b.connect(age_attr, 2, decay, 0)?;
        let drainage = b.math("EXPONENT", -1340.0, 660.0)?;
        b.connect(decay, 0, drainage, 0)?;

        let depth = b.math("MULTIPLY", -1120.0, 920.0)?;
        b.connect(coverage, 0, depth, 0)?;
        b.connect(drainage, 0, depth, 1)?;

        let froth = b.map_range("SMOOTHERSTEP", true, [0.16, 0.94, 0.0, 0.17], -880.0, 920.0)?;
        b.connect(depth, 0, froth, 0)?;
        froth_handle = Some(froth);

        let foam_mix = b.mix_rgb("MIX", -520.0, 520.0)?;
        if base_color.is_none() {
            b.rgba(foam_mix, "Color1", look.base_color)?;
        }
        b.rgb(foam_mix, "Color2", foam.tint)?;
        b.connect(froth, 0, foam_mix, 0)?;
        if let Some((base, slot)) = base_color {
            b.connect(base, slot, foam_mix, 1)?;
        }
        b.link(foam_mix, 0, bsdf, "Base Color")?;

        let one_minus = b.math("SUBTRACT", -700.0, 170.0)?;
        b.constant(one_minus, 0, 1.0)?;
        b.connect(froth, 0, one_minus, 1)?;

        let trans = b.math("MULTIPLY", -520.0, 170.0)?;
        if let Some((src, slot)) = transmission {
            b.connect(src, slot, trans, 1)?;
        } else {
            b.constant(trans, 1, transmission_default)?;
        }
        b.connect(one_minus, 0, trans, 0)?;
        b.link(trans, 0, bsdf, "Transmission Weight")?;

        let rough_delta = b.math("SUBTRACT", -700.0, 20.0)?;
        b.constant(rough_delta, 0, 0.39)?;
        let rough = b.math("MULTIPLY_ADD", -520.0, 20.0)?;
        if let Some((src, slot)) = roughness {
            b.connect(src, slot, rough_delta, 1)?;
            b.connect(src, slot, rough, 2)?;
        } else {
            b.constant(rough_delta, 1, look.roughness)?;
            b.constant(rough, 2, look.roughness)?;
        }
        b.connect(froth, 0, rough, 0)?;
        b.connect(rough_delta, 0, rough, 1)?;
        b.link(rough, 0, bsdf, "Roughness")?;
        b.link(froth, 0, bsdf, "Sheen Weight")?;

        // Foam breaks the mirror-wet clear coat while keeping its IOR, tint and ripples.
        let coat = b.math("MULTIPLY_ADD", -700.0, -140.0)?;
        b.constant(coat, 1, -0.35 * look.coat_weight)?;
        b.constant(coat, 2, look.coat_weight)?;
        b.connect(froth, 0, coat, 0)?;
        b.link(coat, 0, bsdf, "Coat Weight")?;
    } else {
        if let Some((base, slot)) = base_color {
            b.link(base, slot, bsdf, "Base Color")?;
        }
        if let Some((src, slot)) = roughness {
            b.link(src, slot, bsdf, "Roughness")?;
        }
        if let Some((src, slot)) = transmission {
            b.link(src, slot, bsdf, "Transmission Weight")?;
        } else if turbid {
            b.scalar(bsdf, "Transmission Weight", transmission_default)?;
        }
    }

    if turbid || (variant.mixed && variant.phase_sss) {
        apply_sss(
            b,
            bsdf,
            look,
            &layers,
            sss_source,
            froth_handle,
            turbid,
        )?;
    }
    Ok(bsdf)
}

/// Open interfaces have no reliable exit hit. Approximate a short chord
/// with a surface tint instead of marching a volume or a random walk.
fn thin_wall(
    b: &mut Builder<'_>,
    bsdf: Handle,
    look: &BeerLambertLiquidShader,
) -> Result<[f32; 4]> {
    b.flag(bsdf, "Thin Wall", true)?;
    b.scalar(bsdf, "Subsurface Weight", 0.0)?;
    let mut tint = [1.0; 4];
    let beam = look.transmittance(0.004);
    for i in 0..3 {
        tint[i] = beam[i] * (0.65 + 0.35 * look.color_thin[i]);
    }
    b.rgba(bsdf, "Base Color", tint)?;
    Ok(tint)
}

/// Managed dielectric liquid shader: one Principled BSDF blending turbid random-walk, clear
/// transmission, advected micro-ripples, coat ripples and foam, plus one Beer-Lambert
/// Principled Volume medium.
fn dielectric(
    engine: &mut NativeEngine,
    look: &BeerLambertLiquidShader,
    variant: &Variant,
) -> Result<String> {
    let scale = unit_scale(engine);
    let digest = if variant.is_legacy() {
        blake3::hash(&serde_json::to_vec(&(look, scale, variant.thin)).map_err(|e| e.to_string())?)
            .to_hex()
    } else {
        let foam = variant
            .foam
            .as_ref()
            .map(|f| (f.tint, f.bubble_radius_mm, f.clumping, f.dissolve_rate_s));
        blake3::hash(
            &serde_json::to_vec(&(look, scale, variant.mixed, variant.phase_sss, foam))
                .map_err(|e| e.to_string())?,
        )
        .to_hex()
    };
    let revision = if variant.thin { "p1 thin" } else { "p1" };
    let name = format!(
        "BA Fluid {revision} · {:.22} · {}",
        look.name,
        &digest[..16]
    );
    Builder::build_managed(engine, &name, |b| {
        let out_x = if look.clear_fraction < 1.0 && !variant.thin {
            420.0
        } else {
            100.0
        };
        let output = b.output_material(out_x, 300.0)?;
        let bsdf = b.principled_node("Principled BSDF", -250.0, 500.0)?;
        b.apply_look(bsdf, look)?;
        if variant.thin {
            thin_wall(b, bsdf, look)?;
            b.scalar(bsdf, "Transmission Weight", 0.88)?;
        }
        let surface = surface_detail(b, bsdf, look, scale, variant)?;
        b.link(surface, 0, output, "Surface")?;

        let medium = if variant.thin {
            None
        } else {
            // One Principled Volume carries Beer-Lambert absorption and forward scatter for
            // every closed look, including mixed-phase fluids and zero-density metals.
            Some(b.scattering_medium(look, scale)?)
        };
        if let Some(medium) = medium {
            b.link(medium, 0, output, "Volume")?;
        }
        Ok(())
    })
}

/// 3D droplet shader shared by spray/embedded whitewater geometry. The `kind` POINT attribute
/// selects airborne liquid (0), floating foam films (1), or clear underwater air bubbles (2).
fn droplet_material(
    engine: &mut NativeEngine,
    look: &BeerLambertLiquidShader,
    variant: &Variant,
) -> Result<String> {
    let scale = unit_scale(engine);
    let foam_key = variant
        .foam
        .as_ref()
        .map(|f| (f.tint, f.bubble_radius_mm, f.clumping, f.dissolve_rate_s));
    let digest = blake3::hash(
        &serde_json::to_vec(&(look, scale, variant.mixed, foam_key)).map_err(|e| e.to_string())?,
    )
    .to_hex();
    let name = format!("BA drops p1 · {:.16} · {}", look.name, &digest[..16]);
    Builder::build_managed(engine, &name, |b| {
        let output = b.output_material(100.0, 300.0)?;
        let bsdf = b.principled_node("Principled BSDF", -250.0, 500.0)?;
        b.apply_look(bsdf, look)?;

        let kind = b.attribute("kind", -1980.0, 520.0)?;
        let foam_fac = b.math("COMPARE", -1720.0, 560.0)?;
        b.constant(foam_fac, 1, 1.0)?;
        b.constant(foam_fac, 2, 0.5)?;
        b.connect(kind, 2, foam_fac, 0)?;

        let bubble_fac = b.math("COMPARE", -1720.0, 360.0)?;
        b.constant(bubble_fac, 1, 2.0)?;
        b.constant(bubble_fac, 2, 0.5)?;
        b.connect(kind, 2, bubble_fac, 0)?;

        let tint = variant.foam.map_or([1.0; 3], |f| f.tint);
        let dye = if look.clear_fraction < 1.0 {
            thin_wall(b, bsdf, look)?
        } else {
            look.base_color.map(|c| 0.84 + 0.16 * c)
        };
        let surface = b.mix_rgb("MIX", -860.0, 750.0)?;
        b.rgba(surface, "Color1", dye)?;
        b.rgb(surface, "Color2", tint)?;
        b.connect(foam_fac, 0, surface, 0)?;

        let clear = b.mix_rgb("MIX", -580.0, 750.0)?;
        b.rgba(clear, "Color2", [1.0; 4])?;
        b.connect(bubble_fac, 0, clear, 0)?;
        b.connect(surface, 0, clear, 1)?;
        b.link(clear, 0, bsdf, "Base Color")?;

        for (key, lo, hi, y) in [
            ("Transmission Weight", 0.995_f32, 0.76_f32, 440.0_f32),
            ("Roughness", 0.032_f32, 0.085_f32, 180.0_f32),
        ] {
            let v = b.math("MULTIPLY_ADD", -820.0, y)?;
            b.constant(v, 1, hi - lo)?;
            b.constant(v, 2, lo)?;
            b.connect(foam_fac, 0, v, 0)?;
            b.link(v, 0, bsdf, key)?;
        }
        b.scalar(bsdf, "Subsurface Weight", 0.0)?;
        b.scalar(bsdf, "Coat Weight", 0.32)?;
        b.scalar(bsdf, "Coat Roughness", 0.026)?;

        let ior = b.math("MULTIPLY_ADD", -820.0, -60.0)?;
        b.constant(ior, 1, 1.0 / look.ior - look.ior)?;
        b.constant(ior, 2, look.ior)?;
        b.connect(bubble_fac, 0, ior, 0)?;
        b.link(ior, 0, bsdf, "IOR")?;

        b.link(bsdf, 0, output, "Surface")?;
        Ok(())
    })
}

/// Cycles Principled Volume optics for a gas, smoke or fire volume. Only the
/// Volume input of the material output is linked: the VDB grids drive density
/// and temperature, never a uniform surface or emission box.
/// Managed Cycles snow shader: compaction from the `snow_state` colour drives base colour,
/// roughness and the random-walk subsurface radius, over two scales of noise bump and
/// per-cell ice facets.
pub(crate) fn snow(engine: &mut NativeEngine) -> Result<String> {
    use snow_recipe as r;
    Builder::build_managed(engine, "BA Snow", |b| {
        let attr = b.attribute("snow_state", -2200.0, 800.0)?;
        let separate = b.separate_color(-1950.0, 800.0)?;
        b.link_named(attr, "Color", separate, "Color")?;
        let pos = b.geometry(-2200.0, 500.0)?;

        // Optional zero-default `snow_pack` raises existing compaction up to
        // the authored value without ever lowering it below `snow_state.r`.
        let pack_attr = b.attribute("snow_pack", -2200.0, 1020.0)?;
        let pack_max = b.math("MAXIMUM", -1820.0, 860.0)?;
        b.link_named(separate, "Red", pack_max, "Value")?;
        b.link_named(pack_attr, "Fac", pack_max, "Value_001")?;
        let packed = b.map_range("LINEAR", true, r::PACKED_RANGE, -1700.0, 800.0)?;
        b.link_named(pack_max, "Value", packed, "Value")?;

        let stops = [
            (r::TINT_POS[0], r::TINT_COLORS[0]),
            (r::TINT_POS[1], r::TINT_COLORS[1]),
            (r::TINT_POS[2], r::TINT_COLORS[2]),
        ];
        let tint = b.val_to_rgb("LINEAR", &stops, -1450.0, 800.0)?;
        b.link_named(packed, "Result", tint, "Fac")?;
        let patch = b.noise(r::PATCH_NOISE[0], r::PATCH_NOISE[1], -1450.0, 1120.0)?;
        b.scalar(patch, "Roughness", r::PATCH_NOISE[2])?;
        b.link_named(pos, "Position", patch, "Vector")?;
        let mottled = b.map_range("LINEAR", true, r::MOTTLE_RANGE, -1180.0, 1120.0)?;
        b.link_named(patch, "Fac", mottled, "Value")?;
        let color = b.vector_math("SCALE", -920.0, 800.0)?;
        b.link_named(tint, "Color", color, "Vector")?;
        b.link_named(mottled, "Result", color, "Scale")?;

        let clod = b.noise(r::CLOD_NOISE[0], r::CLOD_NOISE[1], -1700.0, 540.0)?;
        b.scalar(clod, "Roughness", r::CLOD_NOISE[2])?;
        b.link_named(pos, "Position", clod, "Vector")?;
        let fine = b.noise(r::FINE_NOISE[0], r::FINE_NOISE[1], -1700.0, 340.0)?;
        b.scalar(fine, "Roughness", r::FINE_NOISE[2])?;
        b.link_named(pos, "Position", fine, "Vector")?;
        let [whole, broken, height] = r::relief(r::CLOD_BUMP, r::GRAIN);
        let b1 = b.bump(-1050.0, 540.0)?;
        let torn = b.map_range(
            "LINEAR",
            true,
            [r::BROKEN_RANGE[0], r::BROKEN_RANGE[1], whole, broken],
            -1300.0,
            660.0,
        )?;
        b.link_named(separate, "Green", torn, "Value")?;
        b.link_named(torn, "Result", b1, "Strength")?;
        b.scalar(b1, "Distance", height)?;
        b.link_named(clod, "Fac", b1, "Height")?;
        let [whole, broken, height] = r::relief(r::FINE_BUMP, r::GRAIN);
        let b2 = b.bump(-800.0, 540.0)?;
        let rasp = b.map_range(
            "LINEAR",
            true,
            [r::BROKEN_RANGE[0], r::BROKEN_RANGE[1], whole, broken],
            -1300.0,
            420.0,
        )?;
        b.link_named(separate, "Green", rasp, "Value")?;
        b.link_named(rasp, "Result", b2, "Strength")?;
        b.scalar(b2, "Distance", height)?;
        b.link_named(fine, "Fac", b2, "Height")?;
        b.link_named(b1, "Normal", b2, "Normal")?;

        let rough = b.map_range("LINEAR", true, r::ROUGH_RANGE, -720.0, 940.0)?;
        b.link_named(packed, "Result", rough, "Value")?;
        let depth = b.map_range("LINEAR", true, r::DEPTH_RANGE, -720.0, 820.0)?;
        b.link_named(packed, "Result", depth, "Value")?;

        let stain = b.attribute("snow_stain", -2200.0, 1180.0)?;
        // Fail-safe guard: missing attribute returns Color=(0,0,0), Alpha=1.0 in Blender;
        // gating Alpha by length(Color) > 0 guarantees ordinary static meshes stay white snow!
        let stain_len = b.vector_math("LENGTH", -2020.0, 1340.0)?;
        b.link_named(stain, "Color", stain_len, "Vector")?;
        let color_present =
            b.map_range("LINEAR", true, [0.005, 0.03, 0.0, 1.0], -1850.0, 1340.0)?;
        b.link_named(stain_len, "Value", color_present, "Value")?;
        let stain_safe = b.math("MULTIPLY", -1680.0, 1340.0)?;
        b.link_named(stain, "Alpha", stain_safe, "Value")?;
        b.link_named(color_present, "Result", stain_safe, "Value_001")?;

        let deep_stain = b.vector_math("SCALE", -1900.0, 1220.0)?;
        b.link_named(stain, "Color", deep_stain, "Vector")?;
        b.scalar(deep_stain, "Scale", 0.20)?;
        let sat_fac = b.map_range("LINEAR", true, [0.28, 0.80, 0.0, 1.0], -1500.0, 1140.0)?;
        b.link_named(stain_safe, "Value", sat_fac, "Value")?;
        let stain_albedo = b.mix_rgb("MIX", -1300.0, 1220.0)?;
        b.link_named(sat_fac, "Result", stain_albedo, "Fac")?;
        b.link_named(stain, "Color", stain_albedo, "Color1")?;
        b.link_named(deep_stain, "Vector", stain_albedo, "Color2")?;
        // Refractive-index-matching clear-water damp undertone from snow_state.b (S_w).
        let wet_state = b.map_range("LINEAR", true, r::WET_STATE_RANGE, -1500.0, 980.0)?;
        b.link_named(separate, "Blue", wet_state, "Value")?;
        let wet_dark_fac = b.map_range("LINEAR", true, [0.0, 0.62, 0.0, 0.88], -1250.0, 980.0)?;
        b.link_named(wet_state, "Result", wet_dark_fac, "Value")?;
        let wet_color = b.mix_rgb("MIX", -980.0, 980.0)?;
        b.link_named(wet_dark_fac, "Result", wet_color, "Fac")?;
        b.link_named(color, "Vector", wet_color, "Color1")?;
        b.rgba(wet_color, "Color2", [0.16, 0.21, 0.29, 1.0])?;

        let albedo_fac = b.map_range("LINEAR", true, [0.03, 0.52, 0.0, 0.98], -1300.0, 1060.0)?;
        b.link_named(stain_safe, "Value", albedo_fac, "Value")?;
        let final_color = b.mix_rgb("MIX", -650.0, 1100.0)?;
        b.link_named(albedo_fac, "Result", final_color, "Fac")?;
        b.link_named(wet_color, "Color", final_color, "Color1")?;
        b.link_named(stain_albedo, "Color", final_color, "Color2")?;

        let glaze_attr = b.attribute("snow_glaze", -2200.0, 1480.0)?;
        let glaze_sep = b.separate_color(-1950.0, 1480.0)?;
        b.link_named(glaze_attr, "Color", glaze_sep, "Color")?;
        let glaze_inv = b.map_range("LINEAR", true, [0.0, 1.0, 1.0, 0.0], -1700.0, 1480.0)?;
        b.link_named(glaze_sep, "Red", glaze_inv, "Value")?;

        let wet_or_stain = b.math("MAXIMUM", -1500.0, 1240.0)?;
        b.link_named(wet_state, "Result", wet_or_stain, "Value")?;
        b.link_named(stain_safe, "Value", wet_or_stain, "Value_001")?;

        // Wet or stained grains stand out; dry snow keeps the relief above.
        let grain_vor = b.voronoi_f1(900.0, -1700.0, -180.0)?;
        b.link_named(pos, "Position", grain_vor, "Vector")?;
        let wet_grain =
            b.map_range("LINEAR", true, [0.04, 0.55, 0.0, 0.85], -1300.0, -180.0)?;
        b.link_named(wet_or_stain, "Value", wet_grain, "Value")?;
        let grain_gated = b.math("MULTIPLY", -900.0, -180.0)?;
        b.link_named(wet_grain, "Result", grain_gated, "Value")?;
        b.link_named(glaze_inv, "Result", grain_gated, "Value_001")?;
        let grain_bump = b.bump(-660.0, -180.0)?;
        b.link_named(grain_gated, "Value", grain_bump, "Strength")?;
        b.scalar(grain_bump, "Distance", 0.0018)?;
        b.link_named(grain_vor, "Distance", grain_bump, "Height")?;
        b.link_named(b2, "Normal", grain_bump, "Normal")?;

        // Unsaturated wet snow stays matte-to-damp; only saturated slush (S_w >= 0.68)
        // lowers roughness and gets a subtle grain-bumped coat; glaze gets smooth coat.
        let damp_rough = b.map_range("LINEAR", true, [0.0, 0.68, 1.0, 0.86], -720.0, 1060.0)?;
        b.link_named(wet_state, "Result", damp_rough, "Value")?;
        let slush_rough = b.map_range("LINEAR", true, [0.68, 0.96, 1.0, 0.52], -720.0, 1160.0)?;
        b.link_named(wet_state, "Result", slush_rough, "Value")?;
        let rough_scale = b.math("MULTIPLY", -580.0, 1080.0)?;
        b.link_named(damp_rough, "Result", rough_scale, "Value")?;
        b.link_named(slush_rough, "Result", rough_scale, "Value_001")?;
        let rough_wet = b.math("MULTIPLY", -480.0, 960.0)?;
        b.link_named(rough, "Result", rough_wet, "Value")?;
        b.link_named(rough_scale, "Value", rough_wet, "Value_001")?;
        let final_rough = b.map_range("LINEAR", true, [0.18, 0.94, 0.18, 0.94], -300.0, 960.0)?;
        b.link_named(rough_wet, "Value", final_rough, "Value")?;

        let slush_coat = b.map_range("LINEAR", true, [0.68, 0.95, 0.0, 0.24], -620.0, 1280.0)?;
        b.link_named(wet_state, "Result", slush_coat, "Value")?;
        let glaze_coat = b.map_range("LINEAR", true, [0.02, 0.70, 0.0, 0.92], -620.0, 1420.0)?;
        b.link_named(glaze_sep, "Red", glaze_coat, "Value")?;
        let wet_coat = b.math("MAXIMUM", -420.0, 1320.0)?;
        b.link_named(slush_coat, "Result", wet_coat, "Value")?;
        b.link_named(glaze_coat, "Result", wet_coat, "Value_001")?;
        let coat_rough = b.map_range("LINEAR", true, [0.0, 0.70, 0.20, 0.035], -420.0, 1440.0)?;
        b.link_named(glaze_sep, "Red", coat_rough, "Value")?;

        let specular = b.map_range(
            "LINEAR",
            true,
            [0.0, 1.0, r::SPECULAR_RANGE[0], r::SPECULAR_RANGE[1]],
            -480.0,
            1100.0,
        )?;
        b.link_named(wet_state, "Result", specular, "Value")?;
        let sss_weight = b.map_range(
            "LINEAR",
            true,
            [0.0, 0.85, r::SUBSURFACE_WEIGHT, 0.22],
            -480.0,
            760.0,
        )?;
        b.link_named(wet_or_stain, "Value", sss_weight, "Value")?;

        let bsdf = b.principled_node("Principled BSDF", -250.0, 700.0)?;
        b.link_named(sss_weight, "Result", bsdf, "Subsurface Weight")?;
        b.vector(bsdf, "Subsurface Radius", r::SUBSURFACE_RADIUS)?;
        b.link_named(specular, "Result", bsdf, "Specular IOR Level")?;
        b.scalar(bsdf, "Coat IOR", 1.333)?;
        b.link_named(final_color, "Color", bsdf, "Base Color")?;
        b.link_named(final_rough, "Result", bsdf, "Roughness")?;
        b.link_named(wet_coat, "Value", bsdf, "Coat Weight")?;
        b.link_named(coat_rough, "Result", bsdf, "Coat Roughness")?;
        b.link_named(grain_bump, "Normal", bsdf, "Coat Normal")?;
        b.link_named(depth, "Result", bsdf, "Subsurface Scale")?;
        b.link_named(grain_bump, "Normal", bsdf, "Normal")?;

        let cells = b.voronoi_f1(r::VORONOI_SCALE, -1700.0, -400.0)?;
        b.link_named(pos, "Position", cells, "Vector")?;
        let chance = b.separate_color(-1380.0, -400.0)?;
        b.link_named(cells, "Color", chance, "Color")?;
        let tilt = b.vector_math("SUBTRACT", -1140.0, -400.0)?;
        b.link_named(cells, "Color", tilt, "Vector")?;
        b.vector(tilt, "Vector_001", r::TILT_CENTER)?;
        let wide = b.vector_math("SCALE", -900.0, -400.0)?;
        b.link_named(tilt, "Vector", wide, "Vector")?;
        b.scalar(wide, "Scale", r::FACET_SCALE)?;
        let facing = b.vector_math("ADD", -660.0, -400.0)?;
        b.link_named(wide, "Vector", facing, "Vector")?;
        b.link_named(pos, "Normal", facing, "Vector_001")?;
        let facet = b.vector_math("NORMALIZE", -420.0, -400.0)?;
        b.link_named(facing, "Vector", facet, "Vector")?;
        let lit_bounds = [
            1.0 - r::SPARKLE,
            1.0 - r::SPARKLE + r::SPARKLE_WIDTH,
            r::SPARKLE_TO[0],
            r::SPARKLE_TO[1],
        ];
        let lit = b.map_range("LINEAR", true, lit_bounds, -180.0, -400.0)?;
        b.link_named(chance, "Blue", lit, "Value")?;

        let mirror = b.create("ShaderNodeBsdfGlossy", "Glossy BSDF", 120.0, -400.0)?;
        b.add_in_color(mirror, "Color", "Color", [0.8, 0.8, 0.8, 1.0])?;
        b.add_in_float(
            mirror,
            "NodeSocketFloatFactor",
            "Roughness",
            "Roughness",
            0.5,
        )?;
        b.add_in_float(mirror, "NodeSocketFloat", "Anisotropy", "Anisotropy", 0.0)?;
        b.add_in_float(mirror, "NodeSocketFloatFactor", "Rotation", "Rotation", 0.0)?;
        b.add_in_vec(mirror, "Normal", "Normal", [0.0; 3])?;
        b.add_in_vec(mirror, "Tangent", "Tangent", [0.0; 3])?;
        b.add_in_float(mirror, "NodeSocketFloat", "Weight", "Weight", 0.0)?;
        b.add_out(mirror, "NodeSocketShader", "BSDF", "BSDF")?;
        let [cr, cg, cb] = r::MIRROR_COLOR;
        b.rgba(mirror, "Color", [cr, cg, cb, 1.0])?;
        b.scalar(mirror, "Roughness", r::MIRROR_ROUGHNESS)?;
        b.link_named(facet, "Vector", mirror, "Normal")?;

        let dry_sparkle = b.map_range("LINEAR", true, [0.0, 0.35, 1.0, 0.0], -180.0, -560.0)?;
        b.link_named(stain_safe, "Value", dry_sparkle, "Value")?;
        let final_lit = b.math("MULTIPLY", -20.0, -400.0)?;
        b.link_named(lit, "Result", final_lit, "Value")?;
        b.link_named(dry_sparkle, "Result", final_lit, "Value_001")?;
        let mix = b.mix_shader(bsdf, mirror, 360.0, 700.0)?;
        b.connect(final_lit, 0, mix, 0)?;

        let light_path = b.light_path(-180.0, 1500.0)?;
        let veil =
            b.map_range("LINEAR", true, [0.0, r::VEIL_REACH, r::VEIL[0], r::VEIL[1]], 20.0, 1500.0)?;
        b.link_named(light_path, "Ray Length", veil, "Value")?;
        let share = b.math("MULTIPLY", 200.0, 1500.0)?;
        b.link_named(veil, "Result", share, "Value")?;
        b.link_named(sss_weight, "Result", share, "Value_001")?;
        let filtered = b.math("MULTIPLY", 360.0, 1500.0)?;
        b.link_named(light_path, "Is Shadow Ray", filtered, "Value")?;
        b.link_named(share, "Value", filtered, "Value_001")?;
        let clear = b.transparent_bsdf(360.0, 520.0)?;
        let veiled = b.mix_shader(mix, clear, 560.0, 700.0)?;
        b.connect(filtered, 0, veiled, 0)?;
        let out = b.output_material(760.0, 700.0)?;
        b.link(veiled, 0, out, "Surface")?;
        Ok(())
    })
}

fn gas_material(engine: &mut NativeEngine, look: &VolumeFireShader) -> Result<String> {
    let name = format!("baku_fluid_gas_{}", look.name);
    Builder::build_managed(engine, &name, |b| {
        let output = b.output_material(300.0, 300.0)?;
        let medium = b.create("ShaderNodeVolumePrincipled", "Medium", -550.0, -320.0)?;
        let [r, g, b_ch] = look.smoke_color;
        b.add_in_color(medium, "Color", "Color", [r, g, b_ch, 1.0])?;
        b.add_in_float(
            medium,
            "NodeSocketFloat",
            "Density",
            "Density",
            look.density_scale,
        )?;
        let da = b.add_in(
            medium,
            "NodeSocketString",
            "Density Attribute",
            "Density Attribute",
        )?;
        b.engine
            .set_socket_string(da, &look.density_attribute)
            .map_err(text)?;
        b.add_in_float(
            medium,
            "NodeSocketFloat",
            "Anisotropy",
            "Anisotropy",
            look.anisotropy,
        )?;
        b.add_in_float(
            medium,
            "NodeSocketFloat",
            "Emission Strength",
            "Emission Strength",
            0.0,
        )?;
        b.add_in_float(
            medium,
            "NodeSocketFloatFactor",
            "Blackbody Intensity",
            "Blackbody Intensity",
            look.blackbody_intensity,
        )?;
        let [br, bg, bb] = look.blackbody_tint;
        b.add_in_color(
            medium,
            "Blackbody Tint",
            "Blackbody Tint",
            [br, bg, bb, 1.0],
        )?;
        b.add_in_float(
            medium,
            "NodeSocketFloat",
            "Temperature",
            "Temperature",
            look.temperature_scale,
        )?;
        let ta = b.add_in(
            medium,
            "NodeSocketString",
            "Temperature Attribute",
            "Temperature Attribute",
        )?;
        b.engine
            .set_socket_string(ta, &look.temperature_attribute)
            .map_err(text)?;
        b.add_out(medium, "NodeSocketShader", "Volume", "Volume")?;
        b.link(medium, 0, output, "Volume")?;
        Ok(())
    })
}


// ---------------------------------------------------------------------------
// Precipitation (RainMaterials: streaks, puddle, thin_film, surface_drops)
// ---------------------------------------------------------------------------

/// Deep near-black coagulated oxblood clot color inside a thick blood pool.
const BLOOD_POOL_CLOT_DEEP: [f32; 3] = [0.0035, 0.0001, 0.0002];
/// Rich dark arterial claret interior color swirling between near-black oxblood clots.
const BLOOD_POOL_OXBLOOD: [f32; 3] = [0.068, 0.0012, 0.0014];
/// Translucent ruby claret color at the thin `rain_rim` meniscus of a blood pool.
const BLOOD_POOL_RUBY_EDGE: [f32; 3] = [0.23, 0.0065, 0.006];

/// Cycles optics for a precipitation take: camera streaks, wet receivers, glass drops.
pub(super) struct RainMaterials {
    streaks: Option<String>,
    puddle: Option<String>,
    film: Option<String>,
    drops: Option<[String; 4]>,
    caustics_caster: bool,
}

fn rain_graph(
    engine: &mut NativeEngine,
    version: u8,
    label: &str,
    key: &impl serde::Serialize,
    build: impl FnOnce(&mut Builder<'_>) -> Result<(Handle, Option<Handle>)>,
) -> Result<String> {
    let digest = blake3::hash(&serde_json::to_vec(key).map_err(|e| e.to_string())?).to_hex();
    let name = format!("BA Rain v{version} · {label} · {}", &digest[..16]);
    Builder::build_managed(engine, &name, |b| {
        let _ = b
            .engine
            .set_json(b.material, "cycles.emission_sampling", json!("NONE"));
        let output = b.output_material(450.0, 300.0)?;
        let (surface, medium) = build(b)?;
        b.link(surface, 0, output, "Surface")?;
        if let Some(medium) = medium {
            b.link(medium, 0, output, "Volume")?;
        }
        Ok(())
    })
}

fn mist_coverage(b: &mut Builder<'_>, mist: f32, x: f32, y: f32) -> Result<Handle> {
    let clear = b.attribute("rain_clear", x - 270.0, y)?;
    let coverage = b.math("MULTIPLY_ADD", x, y)?;
    b.set_bool(coverage, "use_clamp", true)?;
    b.constant(coverage, 1, -mist)?;
    b.constant(coverage, 2, mist)?;
    b.connect(clear, 2, coverage, 0)?;
    Ok(coverage)
}

/// Ordinary direct lighting sees the transmitted beam rather than an opaque silhouette.
fn shadows(b: &mut Builder<'_>, surface: Handle, beam: [f32; 3]) -> Result<Handle> {
    let path = b.light_path(-130.0, 1050.0)?;
    let direct = b.transparent_bsdf(-130.0, 100.0)?;
    b.rgb(direct, "Color", beam)?;
    let mix = b.mix_shader(surface, direct, 140.0, 400.0)?;
    b.link_named(path, "Is Shadow Ray", mix, "Fac")?;
    Ok(mix)
}

/// Thin-walled refractive liquid sheet over an existing receiver surface.
fn sheet(
    b: &mut Builder<'_>,
    look: &BeerLambertLiquidShader,
    roughness: f32,
    depth_m: f32,
    detail_scale: Option<f32>,
) -> Result<Handle> {
    let wet = b.principled_node("Principled BSDF", -490.0, 440.0)?;
    b.apply_look(wet, look)?;
    b.flag(wet, "Thin Wall", true)?;
    b.scalar(wet, "Subsurface Weight", 0.0)?;
    let beam = look.transmittance(depth_m);
    let tint: [f32; 3] = std::array::from_fn(|i| beam[i] * look.color_thin[i]);
    b.rgb(wet, "Base Color", tint)?;
    b.scalar(wet, "IOR", look.ior)?;
    b.scalar(wet, "Roughness", roughness)?;
    b.scalar(wet, "Transmission Weight", look.clear_fraction)?;
    b.scalar(wet, "Coat Weight", look.coat_weight.max(0.32))?;
    b.scalar(wet, "Coat Roughness", look.coat_roughness.max(0.04))?;
    let shaded = if let Some(scale) = detail_scale {
        let mut detailed = look.clone();
        detailed.roughness = roughness;
        surface_detail(
            b,
            wet,
            &detailed,
            scale,
            &Variant {
                thin: true,
                ..Variant::legacy()
            },
        )?
    } else {
        wet
    };
    shadows(b, shaded, tint)
}

/// Mirror-wet Beer-Lambert blood pool surface (`Roughness = 0.012`, `IOR = 1.38`,
/// `Coat Weight = 1.0`, `Coat Roughness = 0.01`): deep dark oxblood `[0.045, 0.001, 0.0015]`
/// with low `0.15` transmission in the thick interior (so bright grey studio floors never wash
/// the pool out to pink vinyl), transitioning via `thickness` and `rain_rim` to translucent ruby
/// `[0.22, 0.006, 0.006]` at thin meniscus edges and feathering smoothly to zero alpha via
/// `wet_mask → Alpha`.
fn blood_puddle_surface(
    b: &mut Builder<'_>,
    look: &BeerLambertLiquidShader,
    scale: f32,
    use_rain_rim: bool,
) -> Result<Handle> {
    let pool = b.principled_node("Principled BSDF", -320.0, 520.0)?;
    b.apply_look(pool, look)?;
    b.flag(pool, "Thin Wall", true)?;
    b.scalar(pool, "Subsurface Weight", 0.0)?;
    b.scalar(pool, "IOR", 1.38)?;
    b.scalar(pool, "Roughness", 0.012)?;
    b.scalar(pool, "Coat Weight", 1.0)?;
    b.scalar(pool, "Coat Roughness", 0.01)?;
    b.scalar(pool, "Coat IOR", look.coat_ior)?;
    b.rgb(pool, "Coat Tint", look.coat_tint)?;

    // Beer-Lambert optical thinness from physical sheet `thickness` (1.0 at zero depth,
    // decaying exponentially into deep dark oxblood across sub-millimetre/millimetre depths).
    let thickness = b.attribute("thickness", -1980.0, 2120.0)?;
    let neg_tau = b.math("MULTIPLY", -1720.0, 2120.0)?;
    b.constant(neg_tau, 1, -780.0)?;
    b.connect(thickness, 2, neg_tau, 0)?;
    let depth_thin = b.math("EXPONENT", -1480.0, 2120.0)?;
    b.connect(neg_tau, 0, depth_thin, 0)?;

    let thin_fac = if use_rain_rim {
        let rim = b.attribute("rain_rim", -1980.0, 1860.0)?;
        let rim_thin = b.map_range(
            "SMOOTHERSTEP",
            true,
            [0.34, 0.92, 0.0, 1.0],
            -1480.0,
            1860.0,
        )?;
        b.link(rim, 2, rim_thin, "Value")?;
        let depth_scaled = b.math("MULTIPLY", -1240.0, 2120.0)?;
        b.constant(depth_scaled, 1, 0.55)?;
        b.connect(depth_thin, 0, depth_scaled, 0)?;
        let combined = b.math("MAXIMUM", -1020.0, 1980.0)?;
        b.connect(rim_thin, 0, combined, 0)?;
        b.connect(depth_scaled, 0, combined, 1)?;
        combined
    } else {
        b.map_clamped(depth_thin, 0, [0.0, 1.0, 0.0, 1.0], -1240.0, 2120.0)?
    };

    if look.heterogeneity_strength > 0.0 {
        // Broad, domain-warped darker near-black oxblood patches swirling with rich dark
        // arterial claret inside the mirror-wet 0.012-roughness pool, with organic clot fingers
        // reaching irregularly into the translucent ruby shoreline meniscus.
        let s = look.heterogeneity_strength.clamp(0.45, 1.0);
        let swirl_raw = advected_swirl(b, scale / look.heterogeneity_scale_m.max(0.015), 3400.0)?;
        let patch = b.map_range("SMOOTHERSTEP", true, [0.36, 0.64, 0.0, s], -1240.0, 2600.0)?;
        b.link(swirl_raw, 0, patch, "Value")?;

        let clot_deep = [
            BLOOD_POOL_CLOT_DEEP[0].min(look.color_deep[0]),
            BLOOD_POOL_CLOT_DEEP[1].min(look.color_deep[1]),
            BLOOD_POOL_CLOT_DEEP[2].min(look.color_deep[2]),
        ];
        let deep_patches = b.mix_rgb("MIX", -980.0, 2440.0)?;
        b.rgb(deep_patches, "Color1", clot_deep)?;
        b.rgb(deep_patches, "Color2", BLOOD_POOL_OXBLOOD)?;
        b.link(patch, 0, deep_patches, "Fac")?;

        let rim_patches = b.mix_rgb("MIX", -980.0, 2220.0)?;
        b.rgb(rim_patches, "Color1", [0.055, 0.0011, 0.0013])?;
        b.rgb(rim_patches, "Color2", look.color_thin)?;
        b.link(patch, 0, rim_patches, "Fac")?;

        // Modulate shoreline thinness organically by `patch` so darker clots break up any
        // uniform concentric ring near the waterline.
        let rim_gain = b.math("MULTIPLY_ADD", -980.0, 1980.0)?;
        b.constant(rim_gain, 1, 0.45)?;
        b.constant(rim_gain, 2, 0.55)?;
        b.connect(patch, 0, rim_gain, 0)?;
        let organic_thin = b.math("MULTIPLY", -850.0, 1980.0)?;
        b.connect(thin_fac, 0, organic_thin, 0)?;
        b.connect(rim_gain, 0, organic_thin, 1)?;

        let claret = b.mix_rgb("MIX", -720.0, 2100.0)?;
        b.link(organic_thin, 0, claret, "Fac")?;
        b.link(deep_patches, 0, claret, "Color1")?;
        b.link(rim_patches, 0, claret, "Color2")?;
        b.link(claret, 0, pool, "Base Color")?;

        // Dense dark clots block floor bleed-through (~0.03 transmission), rising to ~0.12 in
        // arterial interior swirls and ~0.42 at the thin translucent ruby shoreline meniscus.
        let core_trans = b.math("MULTIPLY_ADD", -980.0, 1740.0)?;
        b.constant(core_trans, 1, 0.09)?;
        b.constant(core_trans, 2, 0.03)?;
        b.connect(patch, 0, core_trans, 0)?;

        let edge_trans = b.math("MULTIPLY_ADD", -980.0, 1580.0)?;
        b.constant(edge_trans, 1, 0.30)?;
        b.connect(thin_fac, 0, edge_trans, 0)?;
        b.connect(core_trans, 0, edge_trans, 2)?;
        b.link(edge_trans, 0, pool, "Transmission Weight")?;
    } else {
        let claret = b.mix_rgb("MIX", -760.0, 1980.0)?;
        b.rgb(claret, "Color1", BLOOD_POOL_OXBLOOD)?;
        b.rgb(claret, "Color2", BLOOD_POOL_RUBY_EDGE)?;
        b.link(thin_fac, 0, claret, "Fac")?;
        b.link(claret, 0, pool, "Base Color")?;

        let trans = b.math("MULTIPLY_ADD", -760.0, 1700.0)?;
        b.constant(trans, 1, 0.33)?;
        b.constant(trans, 2, 0.15)?;
        b.connect(thin_fac, 0, trans, 0)?;
        b.link(trans, 0, pool, "Transmission Weight")?;
    }

    // Smooth shoreline feathering via `wet_mask -> Alpha`.
    let wet = b.attribute("wet_mask", -1980.0, 1540.0)?;
    let alpha = b.map_range("SMOOTHERSTEP", true, [0.0, 0.92, 0.0, 1.0], -1020.0, 1540.0)?;
    b.link(wet, 2, alpha, "Value")?;
    b.link(alpha, 0, pool, "Alpha")?;

    // Keep mirror-wet 0.012 roughness across `surface_detail` micro-ripples and foam.
    let mut mirror_blood = look.clone();
    mirror_blood.roughness = 0.012;
    mirror_blood.coat_weight = 1.0;
    mirror_blood.coat_roughness = 0.01;
    mirror_blood.coat_ripple_strength = look.coat_ripple_strength.min(0.008);
    let detailed = surface_detail(
        b,
        pool,
        &mirror_blood,
        scale,
        &Variant {
            thin: true,
            ..Variant::legacy()
        },
    )?;
    shadows(b, detailed, BLOOD_POOL_RUBY_EDGE)
}

/// Camera-space exposure ribbon shader: 4-band constant `rain_kind` spectrum, `rain_weight`
/// alpha/transparent feathering to zero at tail/head tips, knee-compressed glint radiance,
/// ice/sleet transmission modulation, optional `NeonNoir` screen-space cyan/magenta gradient,
/// and forward-scattering `Translucent BSDF` backlight lobe.
fn ribbons(
    b: &mut Builder<'_>,
    look: &BeerLambertLiquidShader,
    optics: RainOptics,
    [r, g, b_ch]: [f32; 3],
    neon: bool,
) -> Result<Handle> {
    const BACKLIGHT: f32 = 0.18;

    let kind = b.attribute("rain_kind", -1810.0, 100.0)?;
    let index = b.math("MULTIPLY_ADD", -1570.0, 100.0)?;
    b.constant(index, 1, 0.25)?;
    b.constant(index, 2, 0.125)?;
    b.connect(kind, 2, index, 0)?;

    let stops = [
        (0.0_f32, [r, g, b_ch, 0.86]),
        (0.25, [0.9 * r.sqrt(), 0.97 * g.sqrt(), b_ch.sqrt(), 1.0]),
        (0.5, [r, g, b_ch, 1.0]),
        (0.75, [r, g, b_ch, 0.28]),
    ];
    let palette = b.val_to_rgb("CONSTANT", &stops, -1320.0, 100.0)?;
    b.link(index, 0, palette, "Fac")?;

    // `playback.rs` pre-scales per-vertex `rain_weight` by `0.55 * optics.opacity` (0 at tips).
    // Recover the unclipped exposure and multiply once by the per-kind palette coverage.
    let weight = b.attribute("rain_weight", -1570.0, 650.0)?;
    let gain = b.math("MULTIPLY", -1320.0, 650.0)?;
    b.constant(gain, 1, 1.0 / 0.55)?;
    b.connect(weight, 2, gain, 0)?;

    let exposure = b.math("MULTIPLY", -1030.0, 650.0)?;
    b.connect(gain, 0, exposure, 0)?;
    b.connect(palette, 1, exposure, 1)?;

    let coverage = b.math("MINIMUM", -815.0, 650.0)?;
    b.constant(coverage, 1, 0.55)?;
    b.connect(exposure, 0, coverage, 0)?;

    let knee = b.math("MULTIPLY_ADD", -815.0, 310.0)?;
    b.constant(knee, 1, optics.glint)?;
    b.constant(knee, 2, 1.0)?;
    b.connect(coverage, 0, knee, 0)?;

    let radiance = b.math("DIVIDE", -585.0, 310.0)?;
    b.constant(radiance, 0, optics.glint / (1.0 - BACKLIGHT))?;
    b.connect(knee, 0, radiance, 1)?;

    let body = b.principled_node("Principled BSDF", -345.0, 175.0)?;
    b.apply_look(body, look)?;
    let [red, green, blue, _] = thin_wall(b, body, look)?;
    let dye = [red * r.sqrt(), green * g.sqrt(), blue * b_ch.sqrt()];
    b.rgb(body, "Base Color", dye)?;
    b.scalar(body, "IOR", look.ior)?;
    b.scalar(
        body,
        "Roughness",
        optics.roughness.clamp(0.015, 0.35).hypot(0.06).min(1.0),
    )?;
    b.scalar(body, "Coat Weight", look.coat_weight.max(0.65))?;
    b.scalar(body, "Coat Roughness", 0.03)?;

    let ice = b.math("COMPARE", -1320.0, -280.0)?;
    b.constant(ice, 1, 1.0)?;
    b.constant(ice, 2, 0.25)?;
    b.connect(kind, 2, ice, 0)?;

    let transmission = b.math("MULTIPLY_ADD", -815.0, -280.0)?;
    b.constant(transmission, 1, -0.53)?;
    b.constant(transmission, 2, 0.88)?;
    b.connect(ice, 0, transmission, 0)?;
    b.link(transmission, 0, body, "Transmission Weight")?;

    let glint = if neon {
        let coords = b.tex_coord(-1540.0, -600.0)?;
        let x = b.separate_xyz(-1300.0, -600.0)?;
        b.link_named(coords, "Window", x, "Vector")?;
        let blend = b.math("MULTIPLY_ADD", -1060.0, -600.0)?;
        b.set_bool(blend, "use_clamp", true)?;
        b.constant(blend, 1, 2.5)?;
        b.constant(blend, 2, -0.75)?;
        b.connect(x, 0, blend, 0)?;
        let glow = b.mix_rgb("MIX", -770.0, -600.0)?;
        b.rgb(glow, "Color1", [(3.0 * r).min(1.0), 0.07 * g, 0.65 * b_ch])?;
        b.rgb(glow, "Color2", [0.08 * r, g, b_ch])?;
        b.link(blend, 0, glow, "Fac")?;
        glow
    } else {
        palette
    };
    b.link(glint, 0, body, "Emission Color")?;
    b.link(radiance, 0, body, "Emission Strength")?;

    let scatter = b.translucent_bsdf(-345.0, 410.0)?;
    b.rgb(scatter, "Color", dye)?;
    let drop = b.mix_shader(body, scatter, -85.0, 250.0)?;
    b.scalar(drop, "Fac", BACKLIGHT)?;
    let clear = b.transparent_bsdf(-85.0, 535.0)?;
    let mix = b.mix_shader(clear, drop, 165.0, 420.0)?;
    b.link(coverage, 0, mix, "Fac")?;
    Ok(mix)
}

/// Capillary wave-grid receiver surface (`shallow_water` without `puddle`, and `thin_film`).
fn wet_surface(
    b: &mut Builder<'_>,
    look: &BeerLambertLiquidShader,
    optics: RainOptics,
    scale: f32,
    feather_alpha: bool,
) -> Result<Handle> {
    let body = b.principled_node("Principled BSDF", -250.0, 500.0)?;
    b.apply_look(body, look)?;
    let tint = thin_wall(b, body, look)?;
    let mask = b.attribute("wet_mask", -2000.0, 2510.0)?;
    let film_attr = b.attribute("thickness", -2000.0, 2300.0)?;
    let wet = b.math("MULTIPLY_ADD", -1710.0, 2420.0)?;
    b.set_bool(wet, "use_clamp", true)?;
    b.constant(wet, 1, 2000.0)?;
    b.connect(film_attr, 2, wet, 0)?;
    b.connect(mask, 2, wet, 2)?;

    let darken = b.mix_rgb("MIX", -1400.0, 2420.0)?;
    b.rgb(darken, "Color1", [1.0; 3])?;
    b.rgb(
        darken,
        "Color2",
        std::array::from_fn(|i| tint[i] * (0.72 + 0.19 * optics.tint[i])),
    )?;
    b.link(wet, 0, darken, "Fac")?;
    b.link(darken, 0, body, "Base Color")?;

    let coat = b.math("MULTIPLY", -1100.0, 2420.0)?;
    b.constant(coat, 1, look.coat_weight.max(0.32))?;
    b.connect(wet, 0, coat, 0)?;
    b.link(coat, 0, body, "Coat Weight")?;

    b.scalar(body, "IOR", look.ior)?;
    b.scalar(body, "Transmission Weight", 0.97)?;
    b.scalar(body, "Coat Roughness", look.coat_roughness.max(0.04))?;
    if feather_alpha {
        b.link(wet, 0, body, "Alpha")?;
    }
    surface_detail(
        b,
        body,
        look,
        scale,
        &Variant {
            thin: true,
            ..Variant::legacy()
        },
    )
}

/// Pinned shoreline puddle shader:
/// - Blood pools (`BloodPool` / `BloodRain`): mirror-wet (`Roughness = 0.012`, `IOR = 1.38`,
///   `Coat Weight = 1.0`, `Coat Roughness = 0.01`) Beer-Lambert oxblood-to-ruby claret ramp
///   driven by `thickness` + `rain_rim`, low `0.15` interior transmission, and `wet_mask → Alpha`
///   shoreline feathering.
/// - Water pools: thin-walled interior pool with micro-ripples & shadow-ray transmission,
///   `rain_rim` (`0.5..1.0` `SMOOTHERSTEP`) waterline transition into a dark wet damp inner
///   annulus (`gain * color_thin`), fading to pure `[1, 1, 1]` transparency (`Alpha = 0`) as
///   `wet_mask → 0` at the outer boundary.
fn puddle_basin(
    engine: &mut NativeEngine,
    cfg: &Puddle,
    rain_preset: RainPreset,
) -> Result<String> {
    let blood = cfg.preset == PuddlePreset::BloodPool || rain_preset == RainPreset::BloodRain;
    let look = liquid_material_preset(if blood {
        LiquidPreset::ArterialBlood
    } else {
        LiquidPreset::Water
    });
    let scale = unit_scale(engine);
    rain_graph(
        engine,
        5,
        "basin",
        &(&look, cfg.preset, cfg.depth_mm, blood, scale),
        |b| {
            if blood {
                return Ok((blood_puddle_surface(b, &look, scale, true)?, None));
            }
            let pool = sheet(
                b,
                &look,
                look.roughness,
                (cfg.depth_mm * 0.001).max(0.001),
                Some(scale),
            )?;

            let rim = b.attribute("rain_rim", -1080.0, 1420.0)?;
            let edge = b.map_range("SMOOTHERSTEP", true, [0.5, 1.0, 0.0, 1.0], -780.0, 1420.0)?;
            b.link(rim, 2, edge, "Value")?;

            let wet = b.attribute("wet_mask", -1080.0, 1880.0)?;
            let tint = b.mix_rgb("MIX", -780.0, 1880.0)?;
            let gain = if cfg.preset == PuddlePreset::CobblestonePuddle {
                0.68
            } else {
                0.54
            };
            b.rgb(tint, "Color1", [1.0; 3])?;
            b.rgb(tint, "Color2", look.color_thin.map(|c| gain * c))?;
            b.link(wet, 2, tint, "Fac")?;

            let collar = b.transparent_bsdf(-400.0, 1600.0)?;
            b.link(tint, 0, collar, "Color")?;

            let mix = b.mix_shader(pool, collar, 180.0, 1340.0)?;
            b.link(edge, 0, mix, "Fac")?;
            Ok((mix, None))
        },
    )
}

/// Closed cap lens shader (`front` and `contact` slots of `surface_drops`): refractive
/// `ShaderNodeBsdfGlass` attenuated per-channel by `exp(-sigma * rain_path_m)` for non-water
/// liquids (`BloodOnGlass`, `OilBeads`), with transparent colored shadow-ray bypass unless MNEE
/// caustics are active.
fn cap_lens(
    b: &mut Builder<'_>,
    look: &BeerLambertLiquidShader,
    roughness: f32,
    outside: f32,
    caustics: bool,
) -> Result<(Handle, Option<Handle>)> {
    let ior = look.ior / outside;
    let glass = b.glass_bsdf(-780.0, 330.0)?;
    b.scalar(glass, "IOR", ior)?;
    b.scalar(glass, "Roughness", roughness)?;
    b.rgb(glass, "Color", look.clear_tint)?;

    if look.name != "water" {
        let path = b.attribute("rain_path_m", -1810.0, 300.0)?;
        let rgb = b.combine_xyz(-1080.0, 300.0)?;
        for (i, sigma) in look.extinction_coefficient().into_iter().enumerate() {
            let y = 620.0 - 250.0 * i as f32;
            let atten = b.math("MULTIPLY", -1570.0, y)?;
            b.constant(atten, 1, -sigma)?;
            b.connect(path, 2, atten, 0)?;
            let beam = b.math("EXPONENT", -1320.0, y)?;
            b.connect(atten, 0, beam, 0)?;
            b.connect(beam, 0, rgb, i)?;
        }
        b.link(rgb, 0, glass, "Color")?;
    }
    let f0 = ((ior - 1.0) / (ior + 1.0)).powi(2);
    let beam = look
        .clear_tint
        .map(|c| c * (1.0 - f0) * look.clear_fraction);
    let surface = if caustics {
        glass
    } else {
        shadows(b, glass, beam)?
    };
    Ok((surface, None))
}

impl RainMaterials {
    pub(super) fn resolve(engine: &mut NativeEngine, config: &RainConfig) -> Result<Self> {
        let blood_rain = config.preset == RainPreset::BloodRain;
        let look = liquid_material_preset(if blood_rain {
            LiquidPreset::ArterialBlood
        } else {
            LiquidPreset::Water
        });
        let optics = config.optics;
        let beam = look.transmittance((config.min_mm + config.max_mm) / 3000.0);
        let tint: [f32; 3] = std::array::from_fn(|i| optics.tint[i] * beam[i]);
        let neon = config.preset == RainPreset::NeonNoir;

        let streaks = config
            .show_streaks
            .then(|| {
                rain_graph(engine, 3, "streaks", &(&look, optics, tint, neon), |b| {
                    Ok((ribbons(b, &look, optics, tint, neon)?, None))
                })
            })
            .transpose()?;

        let receiver = |engine: &mut NativeEngine,
                        label: &str,
                        receiver_look: &BeerLambertLiquidShader,
                        blood_sheet: bool,
                        film_layer: bool|
         -> Result<String> {
            let scale = unit_scale(engine);
            rain_graph(
                engine,
                5,
                label,
                &(receiver_look, optics, scale, blood_sheet, film_layer),
                |b| {
                    if blood_sheet && !film_layer {
                        return Ok((blood_puddle_surface(b, receiver_look, scale, false)?, None));
                    }
                    let surface = wet_surface(b, receiver_look, optics, scale, !film_layer)?;
                    if !film_layer {
                        return Ok((surface, None));
                    }
                    let thickness = b.attribute("thickness", -240.0, -300.0)?;
                    let fraction = b.math("MULTIPLY_ADD", 5.0, -300.0)?;
                    b.set_bool(fraction, "use_clamp", true)?;
                    b.constant(fraction, 1, 1600.0)?;
                    b.constant(fraction, 2, 0.065)?;
                    b.connect(thickness, 2, fraction, 0)?;
                    let clear = b.transparent_bsdf(0.0, -60.0)?;
                    let wet = b.mix_shader(clear, surface, 200.0, 120.0)?;
                    b.link(fraction, 0, wet, "Fac")?;
                    Ok((wet, None))
                },
            )
        };

        let puddle = match &config.puddle {
            Some(puddle) => Some(puddle_basin(engine, puddle, config.preset)?),
            None if config.shallow_water.is_some() => {
                Some(receiver(engine, "puddle", &look, blood_rain, false)?)
            }
            None => None,
        };

        let film = match &config.thin_film {
            Some(film_cfg) if config.surface_drops.is_none() => {
                let film_blood = blood_rain || film_cfg.density > 1030.0;
                let film_look = liquid_material_preset(if film_blood {
                    LiquidPreset::ArterialBlood
                } else {
                    LiquidPreset::Water
                });
                Some(receiver(engine, "film", &film_look, film_blood, true)?)
            }
            _ => None,
        };

        let mut caustics_caster = false;
        let drops = match &config.surface_drops {
            Some(cfg) => {
                let drop_blood = cfg.preset == SurfacePreset::BloodOnGlass;
                let mut drop_look = liquid_material_preset(match cfg.preset {
                    SurfacePreset::BloodOnGlass => LiquidPreset::ArterialBlood,
                    SurfacePreset::OilBeads => LiquidPreset::Oil,
                    _ => LiquidPreset::Water,
                });
                if drop_blood {
                    drop_look.volume_absorption_density *= 8.0;
                    drop_look.volume_scatter_density *= 8.0;
                }
                let caustics = cfg.caustic_light.is_some() || cfg.caustic_receiver.is_some();
                caustics_caster = caustics;

                let front = rain_graph(
                    engine,
                    6,
                    "front",
                    &(&drop_look, cfg.roughness, 1.0_f32, caustics),
                    |b| cap_lens(b, &drop_look, cfg.roughness, 1.0, caustics),
                )?;
                let contact_outside = if cfg.glass_contact { 1.50 } else { 1.0 };
                let contact = rain_graph(
                    engine,
                    6,
                    "contact",
                    &(&drop_look, cfg.roughness, contact_outside, caustics),
                    |b| cap_lens(b, &drop_look, cfg.roughness, contact_outside, caustics),
                )?;
                let trail = rain_graph(
                    engine,
                    4,
                    "trail",
                    &(&drop_look, cfg.roughness, drop_blood),
                    |b| {
                        let wet = sheet(b, &drop_look, cfg.roughness, 0.0001, None)?;
                        let coverage = b.attribute("rain_clear", -830.0, -160.0)?;
                        let air = b.transparent_bsdf(-340.0, -180.0)?;
                        let mix = b.mix_shader(air, wet, 220.0, 120.0)?;
                        b.link(coverage, 2, mix, "Fac")?;
                        Ok((mix, None))
                    },
                )?;
                // Slot 3 is the receiver itself in weather takes, even at zero mist.
                let pane = if let Some(weather) = &cfg.weather {
                    weather::pane(engine, cfg, weather, &drop_look)?
                } else {
                    rain_graph(engine, 4, "mist", &cfg.mist, |b| {
                        let coverage = mist_coverage(b, cfg.mist, -420.0, 630.0)?;

                        let air = b.transparent_bsdf(-200.0, 400.0)?;
                        let fog = b.principled_node("Principled BSDF", -200.0, 190.0)?;
                        b.flag(fog, "Thin Wall", true)?;
                        b.scalar(fog, "IOR", 1.333)?;
                        b.scalar(fog, "Roughness", 0.42)?;
                        b.scalar(fog, "Transmission Weight", 1.0)?;
                        b.rgb(fog, "Base Color", [1.0; 3])?;
                        let fog_shaded = shadows(b, fog, [1.0; 3])?;
                        let mix = b.mix_shader(air, fog_shaded, 100.0, 400.0)?;
                        b.link(coverage, 0, mix, "Fac")?;
                        Ok((mix, None))
                    })?
                };
                Some([front, contact, trail, pane])
            }
            None => None,
        };

        Ok(Self {
            streaks,
            puddle,
            film,
            drops,
            caustics_caster,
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
            if self.caustics_caster {
                let mut cycles = engine
                    .idprop_get(handle, "cycles")
                    .ok()
                    .and_then(|v| v.as_object().cloned())
                    .unwrap_or_default();
                cycles.insert("is_caustics_caster".to_owned(), json!(1));
                let _ = engine.idprop_set(handle, "cycles", serde_json::Value::Object(cycles));
            }
            return Ok(());
        }

        let handle = engine.find(Kind::Object, object).map_err(text)?;
        if layer == "rain" {
            let _ = engine.set_bool(handle, "visible_camera", true);
            for flag in [
                "visible_diffuse",
                "visible_glossy",
                "visible_transmission",
                "visible_volume_scatter",
                "visible_shadow",
            ] {
                let _ = engine.set_bool(handle, flag, false);
            }
            let mut cycles = engine
                .idprop_get(handle, "cycles")
                .ok()
                .and_then(|v| v.as_object().cloned())
                .unwrap_or_default();
            cycles.insert("use_motion_blur".to_owned(), json!(0));
            cycles.insert("use_deform_motion".to_owned(), json!(0));
            let _ = engine.idprop_set(handle, "cycles", serde_json::Value::Object(cycles));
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
        let variant = Variant::from_sequence(seq);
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
            if has_thin && look.clear_fraction < 1.0 {
                thin_film = Some(dielectric(
                    engine,
                    &look,
                    &Variant {
                        thin: true,
                        ..Variant::legacy()
                    },
                )?);
            }
            if variant.is_legacy() {
                default = Some(dielectric(engine, &look, &variant)?);
            } else {
                if has_liquid {
                    liquid = Some(dielectric(engine, &look, &variant)?);
                }
                if has_other || (has_thin && look.clear_fraction == 1.0) {
                    default = Some(dielectric(engine, &look, &Variant::legacy())?);
                }
                if has_spray {
                    droplets = Some(droplet_material(engine, &look, &variant)?);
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

#[cfg(test)]
mod tests {
    use super::super::super::testing;
    use super::*;

    fn count_idname(engine: &NativeEngine, mat_name: &str, idname: &str) -> usize {
        let mat = engine.find(Kind::Material, mat_name).unwrap();
        let tree = engine.node_tree(mat).unwrap().unwrap();
        engine
            .nodes(tree)
            .unwrap()
            .into_iter()
            .filter(|&n| engine.value(n).unwrap().string("idname") == idname)
            .count()
    }

    fn has_attr_node(engine: &NativeEngine, mat_name: &str, attr: &str) -> bool {
        let mat = engine.find(Kind::Material, mat_name).unwrap();
        let tree = engine.node_tree(mat).unwrap().unwrap();
        engine.nodes(tree).unwrap().into_iter().any(|n| {
            engine.value(n).unwrap().string("idname") == "ShaderNodeAttribute"
                && engine
                    .get_json(n, "attribute_name")
                    .ok()
                    .and_then(|v| v.as_str().map(|s| s == attr))
                    .unwrap_or(false)
        })
    }

    #[test]
    fn arterial_blood_restores_single_bsdf_heterogeneity_coat_micro_ripples_and_foam() {
        let mut engine = testing::factory();
        let look = liquid_material_preset(LiquidPreset::ArterialBlood);
        let variant = Variant {
            mixed: true,
            phase_sss: true,
            foam: Some(FoamConfig::default()),
            legacy: false,
            thin: false,
        };
        let mat_name = dielectric(&mut engine, &look, &variant).unwrap();
        assert!(mat_name.starts_with("BA Fluid p1 · arterial_blood · "));

        // One Principled BSDF blends body, clear transmission, coat, ripples and foam;
        // no surface Mix Shader or second Principled BSDF remains.
        assert_eq!(
            count_idname(&engine, &mat_name, "ShaderNodeBsdfPrincipled"),
            1
        );
        assert_eq!(count_idname(&engine, &mat_name, "ShaderNodeMixShader"), 0);
        assert_eq!(
            count_idname(&engine, &mat_name, "ShaderNodeVolumePrincipled"),
            1
        );
        assert_eq!(
            count_idname(&engine, &mat_name, "ShaderNodeVolumeAbsorption"),
            0
        );
        assert_eq!(
            count_idname(&engine, &mat_name, "ShaderNodeVolumeScatter"),
            0
        );
        assert_eq!(count_idname(&engine, &mat_name, "ShaderNodeAddShader"), 0);
        // Advected noise (3 for coat ripple + 6 for 2-octave heterogeneity swirl = 9)
        // + dual-frequency micro-ripple (4 noise nodes) = 13 noise textures.
        assert_eq!(count_idname(&engine, &mat_name, "ShaderNodeTexNoise"), 13);
        assert_eq!(count_idname(&engine, &mat_name, "ShaderNodeBump"), 2);
        assert!(count_idname(&engine, &mat_name, "ShaderNodeMapRange") >= 7);
        assert_eq!(count_idname(&engine, &mat_name, "ShaderNodeLightPath"), 1);
        assert_eq!(count_idname(&engine, &mat_name, "ShaderNodeNewGeometry"), 1);
        // Every attribute is cached once per material.
        assert_eq!(
            count_idname(&engine, &mat_name, "ShaderNodeAttribute"),
            13
        );

        for attr in [
            "flow_a",
            "flow_b",
            "flow_mix",
            "ripple",
            "foam_density",
            "foam_age",
            "mix_color",
            "mix_absorption",
            "mix_roughness",
            "mix_metallic",
            "mix_ior",
            "mix_transmission",
            "mix_subsurface",
        ] {
            assert!(
                has_attr_node(&engine, &mat_name, attr),
                "missing attribute node '{attr}' in {mat_name}"
            );
        }

        // Bind to default Cube and verify BSG1 evaluation lowers the full graph cleanly.
        let cube = engine.find(Kind::Object, "Cube").unwrap();
        let mat = engine.find(Kind::Material, &mat_name).unwrap();
        if engine.material_slots(cube).unwrap().is_empty() {
            engine.append_material(cube, mat).unwrap();
        } else {
            engine.set_material_slot(cube, 0, Some(mat)).unwrap();
        }
        let frame_id = engine
            .material_frame_id(mat)
            .unwrap()
            .expect("lowered BSG1 material id");
        let snapshot = engine.snapshot();
        let eval = ba_core::scene::rebuild(&snapshot).unwrap();
        let surface = eval.materials.get(&frame_id).expect("BSG1 material");
        assert!(
            surface.nodes.values().any(|n| n.ty == "noise_texture"),
            "ShaderNodeTexNoise must lower to BSG1 noise_texture without silent drop"
        );
        assert!(
            surface.nodes.values().any(|n| n.ty == "bump"),
            "ShaderNodeBump must lower to BSG1 bump"
        );
        assert!(
            !surface.nodes.values().any(|n| n.ty == "mix_closure"),
            "single-BSDF material must not lower to mix_closure"
        );
        assert!(
            surface.nodes.values().any(|n| n.ty == "add_closure"),
            "surface and Principled Volume must combine through add_closure"
        );
        assert_eq!(
            surface
                .nodes
                .values()
                .filter(|n| n.ty == "principled_bsdf")
                .count(),
            1
        );
        assert!(
            surface.nodes.values().any(|n| {
                n.ty == "principled_bsdf"
                    && n.params.get("subsurface_method")
                        == Some(&ba_data_abi::scene_graph::shader::Value::Enum(
                            "random_walk".to_owned(),
                        ))
            }),
            "Body BSDF must use random_walk subsurface_method"
        );
        let counts = ba_core::shader_limits::closure_counts(&snapshot, surface);
        assert_eq!(counts.surface, 12);
        assert_eq!(counts.volume, 32);
        assert_eq!(counts.total, 44);
        assert_eq!(counts.cycles_main, 32);
        assert!(
            ba_core::shader_limits::graph_stack_slots(surface) <= 207,
            "arterial blood must stay under the SVM stack budget"
        );
    }

    #[test]
    fn every_liquid_preset_stays_under_the_closure_and_stack_budget() {
        let mut engine = testing::factory();
        let cube = engine.find(Kind::Object, "Cube").unwrap();
        let presets = [
            LiquidPreset::Water,
            LiquidPreset::ArterialBlood,
            LiquidPreset::ThickBlood,
            LiquidPreset::Slime,
            LiquidPreset::Ooze,
            LiquidPreset::Honey,
            LiquidPreset::Oil,
            LiquidPreset::Milk,
            LiquidPreset::Mercury,
            LiquidPreset::Custom,
        ];
        let variants = [
            (
                "closed",
                Variant {
                    mixed: false,
                    phase_sss: false,
                    foam: None,
                    legacy: false,
                    thin: false,
                },
            ),
            (
                "mixed",
                Variant {
                    mixed: true,
                    phase_sss: true,
                    foam: Some(FoamConfig::default()),
                    legacy: false,
                    thin: false,
                },
            ),
        ];
        for preset in presets {
            let look = liquid_material_preset(preset);
            for (tag, variant) in &variants {
                let mat_name = dielectric(&mut engine, &look, variant).unwrap();
                assert_eq!(
                    count_idname(&engine, &mat_name, "ShaderNodeBsdfPrincipled"),
                    1,
                    "{preset:?} {tag}"
                );
                assert_eq!(
                    count_idname(&engine, &mat_name, "ShaderNodeMixShader"),
                    0,
                    "{preset:?} {tag}"
                );
                assert!(
                    count_idname(&engine, &mat_name, "ShaderNodeVolumePrincipled") <= 1,
                    "{preset:?} {tag}"
                );
                assert_eq!(
                    count_idname(&engine, &mat_name, "ShaderNodeVolumeAbsorption"),
                    0,
                    "{preset:?} {tag}"
                );
                assert_eq!(
                    count_idname(&engine, &mat_name, "ShaderNodeVolumeScatter"),
                    0,
                    "{preset:?} {tag}"
                );
                assert_eq!(
                    count_idname(&engine, &mat_name, "ShaderNodeAddShader"),
                    0,
                    "{preset:?} {tag}"
                );
                let mat = engine.find(Kind::Material, &mat_name).unwrap();
                if engine.material_slots(cube).unwrap().is_empty() {
                    engine.append_material(cube, mat).unwrap();
                } else {
                    engine.set_material_slot(cube, 0, Some(mat)).unwrap();
                }
                let frame_id = engine
                    .material_frame_id(mat)
                    .unwrap()
                    .unwrap_or_else(|| panic!("{preset:?} {tag} failed BSG1 lowering"));
                let snapshot = engine.snapshot();
                let eval = ba_core::scene::rebuild(&snapshot).unwrap();
                let graph = &eval.materials[&frame_id];
                let counts = ba_core::shader_limits::closure_counts(&snapshot, graph);
                assert_eq!(counts.surface, 12, "{preset:?} {tag}");
                assert_eq!(counts.volume, 32, "{preset:?} {tag}");
                assert_eq!(counts.total, 44, "{preset:?} {tag}");
                assert!(counts.total <= 48, "{preset:?} {tag}");
                assert_eq!(counts.cycles_main, 32, "{preset:?} {tag}");
                assert!(
                    ba_core::shader_limits::graph_stack_slots(graph) <= 207,
                    "{preset:?} {tag} exceeds the SVM stack budget: {}",
                    ba_core::shader_limits::graph_stack_slots(graph)
                );
            }
        }
    }

    #[test]
    fn rain_materials_restore_ribbons_mirror_blood_puddle_water_annulus_and_glass_lenses() {
        let mut engine = testing::factory();
        let blood_cfg = RainConfig::resolve(&json!({
            "preset": "blood_rain",
            "drops": 64,
            "puddle": {
                "preset": "blood_pool",
                "resolution": 32,
                "depth_mm": 6.0
            },
            "surface_drops": {
                "preset": "blood_on_glass",
                "count": 16
            }
        }))
        .unwrap();
        let rain = RainMaterials::resolve(&mut engine, &blood_cfg).unwrap();

        let streaks = rain.streaks.as_ref().unwrap();
        assert_eq!(count_idname(&engine, streaks, "ShaderNodeValToRGB"), 1);
        assert_eq!(
            count_idname(&engine, streaks, "ShaderNodeBsdfTranslucent"),
            1
        );
        assert_eq!(
            count_idname(&engine, streaks, "ShaderNodeBsdfTransparent"),
            1
        );
        assert!(has_attr_node(&engine, streaks, "rain_kind"));
        assert!(has_attr_node(&engine, streaks, "rain_weight"));

        let puddle = rain.puddle.as_ref().unwrap();
        assert!(has_attr_node(&engine, puddle, "thickness"));
        assert!(has_attr_node(&engine, puddle, "rain_rim"));
        assert!(has_attr_node(&engine, puddle, "wet_mask"));
        assert!(has_attr_node(&engine, puddle, "flow_a"));
        assert!(count_idname(&engine, puddle, "ShaderNodeTexNoise") >= 10);
        assert_eq!(count_idname(&engine, puddle, "ShaderNodeLightPath"), 1);

        // Verify water puddle keeps the dark damp inner annulus Transparent collar too.
        let water_cfg = RainConfig::resolve(&json!({
            "preset": "steady_rain",
            "drops": 64,
            "puddle": {
                "preset": "cobblestone_puddle",
                "resolution": 32,
                "depth_mm": 4.0
            }
        }))
        .unwrap();
        let water_rain = RainMaterials::resolve(&mut engine, &water_cfg).unwrap();
        let water_puddle = water_rain.puddle.as_ref().unwrap();
        assert!(has_attr_node(&engine, water_puddle, "rain_rim"));
        assert!(has_attr_node(&engine, water_puddle, "wet_mask"));
        assert!(count_idname(&engine, water_puddle, "ShaderNodeBsdfTransparent") >= 2);

        let [front, contact, trail, mist] = rain.drops.as_ref().unwrap();
        assert_eq!(count_idname(&engine, front, "ShaderNodeBsdfGlass"), 1);
        assert!(has_attr_node(&engine, front, "rain_path_m"));
        assert_eq!(count_idname(&engine, contact, "ShaderNodeBsdfGlass"), 1);
        assert!(has_attr_node(&engine, contact, "rain_path_m"));
        assert!(has_attr_node(&engine, trail, "rain_clear"));
        assert!(has_attr_node(&engine, mist, "rain_clear"));

        // Verify all rain materials lower cleanly into BSG1.
        let cube = engine.find(Kind::Object, "Cube").unwrap();
        for name in [streaks, puddle, water_puddle, front, contact, trail, mist] {
            let mat = engine.find(Kind::Material, name).unwrap();
            if engine.material_slots(cube).unwrap().is_empty() {
                engine.append_material(cube, mat).unwrap();
            } else {
                engine.set_material_slot(cube, 0, Some(mat)).unwrap();
            }
            let id = engine
                .material_frame_id(mat)
                .unwrap()
                .unwrap_or_else(|| panic!("{name} failed BSG1 lowering"));
            let eval = ba_core::scene::rebuild(&engine.snapshot()).unwrap();
            assert!(
                !eval.materials[&id].nodes.is_empty(),
                "{name} missing BSG1 surface nodes"
            );
        }
    }

    #[test]
    fn rain_weather_pane_substrates_resolve_and_lower() {
        let mut engine = testing::factory();
        let cube = engine.find(Kind::Object, "Cube").unwrap();
        for substrate in ["glass", "paint", "porous", "metal"] {
            let cfg = RainConfig::resolve(&json!({
                "preset": "steady_rain",
                "drops": 64,
                "surface_drops": {
                    "preset": "glass_rain",
                    "count": 16,
                    "mist": 0.4,
                    "weather": {
                        "substrate": substrate,
                        "resolution": [16, 16]
                    }
                }
            }))
            .unwrap();
            let rain = RainMaterials::resolve(&mut engine, &cfg).unwrap();
            let [_, _, _, pane] = rain.drops.as_ref().unwrap();
            assert!(has_attr_node(&engine, pane, "rain_wet"), "{substrate} missing rain_wet");
            if substrate == "glass" {
                assert!(has_attr_node(&engine, pane, "rain_clear"));
                assert_eq!(count_idname(&engine, pane, "ShaderNodeBsdfTranslucent"), 1);
            } else if substrate == "metal" {
                assert_eq!(count_idname(&engine, pane, "ShaderNodeVectorTransform"), 1);
            }
            let mat = engine.find(Kind::Material, pane).unwrap();
            if engine.material_slots(cube).unwrap().is_empty() {
                engine.append_material(cube, mat).unwrap();
            } else {
                engine.set_material_slot(cube, 0, Some(mat)).unwrap();
            }
            let id = engine
                .material_frame_id(mat)
                .unwrap()
                .unwrap_or_else(|| panic!("{substrate} pane {pane} failed BSG1 lowering"));
            let eval = ba_core::scene::rebuild(&engine.snapshot()).unwrap();
            assert!(
                !eval.materials[&id].nodes.is_empty(),
                "{substrate} pane {pane} missing BSG1 surface nodes"
            );
        }
    }

    #[test]
    fn snow_glows_in_every_crumb_and_turns_glossy_when_pressed() {
        let mut engine = testing::factory();
        let name = snow(&mut engine).unwrap();
        let cube = engine.find(Kind::Object, "Cube").unwrap();
        let mat = engine.find(Kind::Material, &name).unwrap();
        if engine.material_slots(cube).unwrap().is_empty() {
            engine.append_material(cube, mat).unwrap();
        } else {
            engine.set_material_slot(cube, 0, Some(mat)).unwrap();
        }
        let id = engine
            .material_frame_id(mat)
            .unwrap()
            .expect("snow BSG1 material");
        let eval = ba_core::scene::rebuild(&engine.snapshot()).unwrap();
        let surface = &eval.materials[&id];
        let (&body, _) = surface
            .nodes
            .iter()
            .find(|(_, n)| n.ty == "principled_bsdf")
            .expect("snow body");
        let shade = |state: [f32; 4]| {
            let probe = ba_data_abi::scene_graph::shader::probe::Probe {
                graph: surface,
                attribute: &|name| (name == "snow_state").then_some(state),
                ramp: &|hash| eval.resources.bytes(*hash).map(<[u8]>::to_vec),
                position: [0.31, -0.12, 0.24],
                normal: [0.0, 0.0, 1.0],
                view_distance: 1.5,
                ray: ba_data_abi::scene_graph::shader::probe::Ray::Camera,
            };
            ["base_color", "roughness", "subsurface_weight", "subsurface_scale"]
                .map(|inlet| probe.input(body, inlet).unwrap())
        };
        let fresh = shade([0.0, 0.0, 0.05, 0.0]);
        let crumb = shade([0.0, 0.9, 0.05, 0.95]);
        let pressed = shade([0.5, 0.9, 0.05, 0.0]);
        assert_eq!(fresh, crumb);
        assert_eq!(fresh[2][0], 1.0);
        assert!(fresh[1][0] - pressed[1][0] > 0.35 && pressed[3][0] < 0.2 * fresh[3][0]);
        assert!(fresh[0][0] > 0.85 && pressed[0][2] - pressed[0][0] > 0.15);
        assert!(!surface.links.is_empty());
        assert!(surface.encode().is_ok());
    }
}
