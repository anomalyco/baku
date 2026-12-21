//! Lower a reflected bpy shader-node tree to the pinned BSG1 Cycles shader
//! registry. Only nodes with an exact registry representation are emitted;
//! unreachable authoring nodes are ignored and reachable unrepresented nodes
//! request fallback with a descriptive reason.

use crate::fallback;
use anyhow::{Context, Result, bail};
use ba_scene_graph as bsg;
use bsg::shader::{Link, Node, Value};
use serde_json::Value as Json;
use std::collections::{BTreeMap, HashMap, HashSet};

type Params = BTreeMap<&'static str, Value>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Float,
    Color,
    Vector,
    Closure,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShaderKind {
    Principled,
    Emission,
    Glass,
    MixShader,
    Background,
    OutputMaterial,
    OutputWorld,
    TexCoord,
    Mapping,
    TexImage,
    TexSky,
    TexNoise,
    TexVoronoi,
    TexWave,
    ValToRGB,
    Bump,
    NormalMap,
    Mix,
    MixRgb,
    Math,
    VectorMath,
    SeparateXyz,
    CombineXyz,
    MapRange,
    Fresnel,
    LayerWeight,
    HueSaturation,
    BrightContrast,
    AmbientOcclusion,
    Bevel,
    TexChecker,
    TexGradient,
    Unknown,
}

#[derive(Clone)]
struct RawNode {
    id: u32,
    ty: String,
    inputs: Vec<(String, Json)>,
    props: Json,
    image: Option<Json>,
    ramp: Option<Json>,
}

impl RawNode {
    fn input(&self, names: &[&str]) -> Option<&Json> {
        self.inputs
            .iter()
            .find(|(name, _)| names.contains(&name.as_str()))
            .map(|(_, value)| value)
    }

    fn prop(&self, key: &str) -> Option<&Json> {
        self.props.get(key)
    }
}

#[derive(Clone)]
struct RawLink {
    from: u32,
    out: String,
    to: u32,
    input: String,
}

enum Binding {
    Const(Value),
    Link(u32, &'static str),
}

fn kind_of(node_type: &str) -> ShaderKind {
    let name = node_type.strip_prefix("ShaderNode").unwrap_or(node_type);
    match name {
        "BsdfPrincipled" => ShaderKind::Principled,
        "Emission" => ShaderKind::Emission,
        "BsdfGlass" => ShaderKind::Glass,
        "MixShader" => ShaderKind::MixShader,
        "Background" => ShaderKind::Background,
        "OutputMaterial" => ShaderKind::OutputMaterial,
        "OutputWorld" => ShaderKind::OutputWorld,
        "TexCoord" => ShaderKind::TexCoord,
        "Mapping" => ShaderKind::Mapping,
        "TexImage" => ShaderKind::TexImage,
        "TexSky" => ShaderKind::TexSky,
        "TexNoise" => ShaderKind::TexNoise,
        "TexVoronoi" => ShaderKind::TexVoronoi,
        "TexWave" => ShaderKind::TexWave,
        "ValToRGB" => ShaderKind::ValToRGB,
        "Bump" => ShaderKind::Bump,
        "NormalMap" => ShaderKind::NormalMap,
        "Mix" => ShaderKind::Mix,
        "MixRGB" => ShaderKind::MixRgb,
        "Math" => ShaderKind::Math,
        "VectorMath" => ShaderKind::VectorMath,
        "SeparateXYZ" => ShaderKind::SeparateXyz,
        "CombineXYZ" => ShaderKind::CombineXyz,
        "MapRange" => ShaderKind::MapRange,
        "Fresnel" => ShaderKind::Fresnel,
        "LayerWeight" => ShaderKind::LayerWeight,
        "HueSaturation" => ShaderKind::HueSaturation,
        "BrightContrast" => ShaderKind::BrightContrast,
        "AmbientOcclusion" => ShaderKind::AmbientOcclusion,
        "Bevel" => ShaderKind::Bevel,
        "TexChecker" => ShaderKind::TexChecker,
        "TexGradient" => ShaderKind::TexGradient,
        _ => ShaderKind::Unknown,
    }
}

fn is_representable(kind: ShaderKind) -> bool {
    matches!(
        kind,
        ShaderKind::Principled
            | ShaderKind::Emission
            | ShaderKind::Glass
            | ShaderKind::Background
            | ShaderKind::TexImage
            | ShaderKind::TexSky
            | ShaderKind::TexNoise
            | ShaderKind::ValToRGB
            | ShaderKind::Bump
            | ShaderKind::TexCoord
            | ShaderKind::Mapping
            | ShaderKind::SeparateXyz
            | ShaderKind::AmbientOcclusion
            | ShaderKind::Bevel
            | ShaderKind::TexChecker
            | ShaderKind::TexVoronoi
            | ShaderKind::TexWave
            | ShaderKind::MixRgb
    )
}

fn output_socket(kind: ShaderKind, out_name: &str) -> Option<(&'static str, Kind)> {
    match kind {
        ShaderKind::Principled | ShaderKind::Emission | ShaderKind::Glass => match out_name {
            "BSDF" | "Shader" | "Emission" => Some(("BSDF", Kind::Closure)),
            _ => None,
        },
        ShaderKind::Background => match out_name {
            "Background" => Some(("background", Kind::Closure)),
            _ => None,
        },
        ShaderKind::TexSky => match out_name {
            "Color" => Some(("color", Kind::Color)),
            _ => None,
        },
        ShaderKind::TexImage => match out_name {
            "Color" => Some(("color", Kind::Color)),
            "Alpha" => Some(("alpha", Kind::Float)),
            _ => None,
        },
        ShaderKind::TexNoise => match out_name {
            "Fac" | "Factor" => Some(("fac", Kind::Float)),
            "Color" => Some(("color", Kind::Color)),
            _ => None,
        },
        ShaderKind::ValToRGB => match out_name {
            "Color" => Some(("color", Kind::Color)),
            _ => None,
        },
        ShaderKind::Bump => match out_name {
            "Normal" => Some(("normal", Kind::Vector)),
            _ => None,
        },
        ShaderKind::Bevel => match out_name {
            "Normal" => Some(("bevel", Kind::Vector)),
            _ => None,
        },
        ShaderKind::TexCoord => match out_name {
            "Generated" => Some(("generated", Kind::Vector)),
            "Normal" => Some(("normal", Kind::Vector)),
            "UV" => Some(("UV", Kind::Vector)),
            "Object" => Some(("object", Kind::Vector)),
            "Camera" => Some(("camera", Kind::Vector)),
            "Window" => Some(("window", Kind::Vector)),
            "Reflection" => Some(("reflection", Kind::Vector)),
            _ => None,
        },
        ShaderKind::Mapping => match out_name {
            "Vector" => Some(("vector", Kind::Vector)),
            _ => None,
        },
        ShaderKind::SeparateXyz => match out_name {
            "X" => Some(("x", Kind::Float)),
            "Y" => Some(("y", Kind::Float)),
            "Z" => Some(("z", Kind::Float)),
            _ => None,
        },
        ShaderKind::AmbientOcclusion => match out_name {
            "AO" => Some(("ao", Kind::Float)),
            "Color" => Some(("color", Kind::Color)),
            _ => None,
        },
        ShaderKind::TexChecker | ShaderKind::TexWave => match out_name {
            "Color" => Some(("color", Kind::Color)),
            "Fac" | "Factor" => Some(("fac", Kind::Float)),
            _ => None,
        },
        ShaderKind::TexVoronoi => match out_name {
            "Distance" => Some(("distance", Kind::Float)),
            "Color" => Some(("color", Kind::Color)),
            _ => None,
        },
        ShaderKind::MixRgb => match out_name {
            "Color" => Some(("color", Kind::Color)),
            _ => None,
        },
        _ => None,
    }
}

fn parse_id(value: Option<&Json>, what: &str) -> Result<u32> {
    let raw = value
        .and_then(Json::as_u64)
        .with_context(|| format!("{what} must be an unsigned integer"))?;
    u32::try_from(raw).with_context(|| format!("{what} out of range"))
}

fn near(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-5 * (1.0 + a.abs().max(b.abs()))
}

fn json_f32(value: &Json, what: &str) -> Result<f32> {
    match value {
        Json::Number(number) => {
            let wide = number
                .as_f64()
                .with_context(|| format!("{what} must be a finite number"))?;
            let narrow = wide as f32;
            if !wide.is_finite() || !narrow.is_finite() {
                bail!("{what} must be a finite number");
            }
            Ok(narrow)
        }
        Json::Bool(flag) => Ok(if *flag { 1.0 } else { 0.0 }),
        Json::Array(items) => {
            let first = items
                .first()
                .with_context(|| format!("{what} must not be an empty array"))?;
            json_f32(first, what)
        }
        _ => bail!("{what} must be a number"),
    }
}

fn json_bool(value: &Json, what: &str) -> Result<bool> {
    match value {
        Json::Bool(flag) => Ok(*flag),
        Json::Number(number) => Ok(number.as_f64().unwrap_or(0.0) != 0.0),
        _ => bail!("{what} must be a boolean"),
    }
}

fn json_color(value: &Json, what: &str) -> Result<[f32; 3]> {
    match value {
        Json::Array(items) if items.len() >= 3 => Ok([
            json_f32(&items[0], what)?,
            json_f32(&items[1], what)?,
            json_f32(&items[2], what)?,
        ]),
        Json::Array(items) if items.len() == 1 => {
            let channel = json_f32(&items[0], what)?;
            Ok([channel; 3])
        }
        Json::Array(_) => bail!("{what} must have at least three color channels"),
        Json::Number(_) | Json::Bool(_) => {
            let channel = json_f32(value, what)?;
            Ok([channel; 3])
        }
        _ => bail!("{what} must be a color"),
    }
}

fn json_vec3(value: &Json, what: &str) -> Result<[f32; 3]> {
    match value {
        Json::Array(items) if items.len() >= 3 => Ok([
            json_f32(&items[0], what)?,
            json_f32(&items[1], what)?,
            json_f32(&items[2], what)?,
        ]),
        Json::Array(items) if items.len() == 2 => {
            Ok([json_f32(&items[0], what)?, json_f32(&items[1], what)?, 0.0])
        }
        Json::Array(_) => bail!("{what} must have three components"),
        Json::Number(_) | Json::Bool(_) => {
            let channel = json_f32(value, what)?;
            Ok([channel; 3])
        }
        _ => bail!("{what} must be a vector"),
    }
}

fn prop_string<'a>(props: &'a Json, keys: &[&str]) -> Option<&'a str> {
    for key in keys {
        if let Some(value) = props.get(*key) {
            if let Some(text) = value.as_str() {
                return Some(text);
            }
            if let Some(text) = value.get("name").and_then(Json::as_str) {
                return Some(text);
            }
        }
    }
    None
}

struct Compiler<'a> {
    raw: BTreeMap<u32, RawNode>,
    incoming: HashMap<u32, Vec<RawLink>>,
    images: &'a Json,
    scene: &'a mut bsg::Scene,
    assigned: HashMap<u32, u32>,
    visiting: HashSet<u32>,
    next_id: u32,
    nodes: BTreeMap<u32, Node>,
    links: Vec<Link>,
}

impl<'a> Compiler<'a> {
    fn socket_link(&self, node_id: u32, names: &[&str]) -> Option<RawLink> {
        self.incoming
            .get(&node_id)?
            .iter()
            .find(|link| names.contains(&link.input.as_str()))
            .cloned()
    }

    fn check_links(&self, node: &RawNode, allowed: &[&str]) -> Result<()> {
        let Some(links) = self.incoming.get(&node.id) else {
            return Ok(());
        };
        for link in links {
            if !allowed.contains(&link.input.as_str()) {
                let ty = &node.ty;
                let input = &link.input;
                return Err(fallback(format!("{ty} input {input} is not representable")));
            }
        }
        Ok(())
    }

    fn input_active(&self, node: &RawNode, names: &[&str]) -> Result<bool> {
        if self.socket_link(node.id, names).is_some() {
            return Ok(true);
        }
        match node.input(names) {
            Some(value) if !value.is_null() => {
                let value = json_f32(value, "shader input")?;
                Ok(!near(value, 0.0))
            }
            _ => Ok(false),
        }
    }

    fn lower_output(&mut self, output_id: u32) -> Result<()> {
        let incoming = self.incoming.get(&output_id).cloned().unwrap_or_default();
        for link in &incoming {
            if !link.input.eq_ignore_ascii_case("Surface") {
                let ty = &self.raw[&output_id].ty;
                let input = &link.input;
                return Err(fallback(format!("{ty} input {input} is not representable")));
            }
        }
        let surface = incoming
            .iter()
            .find(|link| link.input.eq_ignore_ascii_case("Surface"))
            .cloned()
            .ok_or_else(|| fallback("shader output surface is not connected"))?;
        match self.lower_expect(&surface, Kind::Closure, "surface")? {
            Binding::Link(src, out) => {
                self.links.push(Link {
                    src,
                    out,
                    dst: 0,
                    inlet: "surface",
                });
                Ok(())
            }
            Binding::Const(_) => Err(fallback("shader output cannot take a constant closure")),
        }
    }

    fn lower_source(&mut self, src_id: u32, out_name: &str) -> Result<(u32, &'static str, Kind)> {
        let node = self
            .raw
            .get(&src_id)
            .cloned()
            .with_context(|| format!("shader link references missing node {src_id}"))?;
        let kind = kind_of(&node.ty);
        if matches!(kind, ShaderKind::OutputMaterial | ShaderKind::OutputWorld) {
            return Err(fallback("shader output cannot be used as an input"));
        }
        if !is_representable(kind) {
            let ty = &node.ty;
            return Err(fallback(format!("shader node {ty} is not representable")));
        }
        let (mapped, out_kind) = output_socket(kind, out_name).ok_or_else(|| {
            let ty = &node.ty;
            fallback(format!("{ty} output {out_name} is not representable"))
        })?;
        let id = self.intern(node)?;
        Ok((id, mapped, out_kind))
    }

    fn intern(&mut self, node: RawNode) -> Result<u32> {
        if let Some(&id) = self.assigned.get(&node.id) {
            return Ok(id);
        }
        if self.visiting.contains(&node.id) {
            return Err(fallback("cyclic shader graph"));
        }
        if self.next_id > 1024 {
            return Err(fallback("shader graph exceeds 1024 nodes"));
        }
        let id = self.next_id;
        self.next_id += 1;
        self.visiting.insert(node.id);
        let kind = kind_of(&node.ty);
        let (ty, params) = self.lower_node(id, &node, kind)?;
        self.visiting.remove(&node.id);
        self.nodes.insert(id, Node { ty, params });
        self.assigned.insert(node.id, id);
        Ok(id)
    }

    fn lower_node(
        &mut self,
        dst: u32,
        node: &RawNode,
        kind: ShaderKind,
    ) -> Result<(&'static str, Params)> {
        match kind {
            ShaderKind::Principled => self.lower_principled(dst, node),
            ShaderKind::Emission => self.lower_emission(dst, node),
            ShaderKind::Glass => self.lower_glass(dst, node),
            ShaderKind::Background => self.lower_background(dst, node),
            ShaderKind::TexImage => self.lower_image(dst, node),
            ShaderKind::TexSky => {
                let model: u32 = match node.prop("sky_type").and_then(Json::as_str).unwrap_or("NISHITA") {
                    "PREETHAM" => 0,
                    "HOSEK_WILKIE" => 1,
                    "MULTIPLE_SCATTERING" => 3,
                    _ => 2,
                };
                let sun_disc = node.prop("sun_disc").and_then(Json::as_bool).unwrap_or(true);
                let f = |k: &str, def: f32| node.prop(k).and_then(Json::as_f64).map_or(def, |x| x as f32);
                let elev = f("sun_elevation", 0.261_799);
                let rot = f("sun_rotation", 0.0);
                let dir = node.prop("sun_direction").and_then(Json::as_array).filter(|a| a.len() == 3).map(|a| {
                    [
                        a[0].as_f64().unwrap_or(0.0) as f32,
                        a[1].as_f64().unwrap_or(0.0) as f32,
                        a[2].as_f64().unwrap_or(1.0) as f32,
                    ]
                }).unwrap_or_else(|| [rot.sin() * elev.cos(), -rot.cos() * elev.cos(), elev.sin()]);
                let dust = node.prop("dust_density").or_else(|| node.prop("aerosol_density")).and_then(Json::as_f64).map_or(1.0f32, |x| x as f32);
                let vals = [
                    dir[0], dir[1], dir[2],
                    f("turbidity", 2.2).clamp(1.0, 10.0),
                    f("ground_albedo", 0.3).clamp(0.0, 1.0),
                    f("sun_size", 0.009_512).clamp(0.0, std::f32::consts::TAU),
                    f("sun_intensity", 1.0).clamp(0.0, 1e8),
                    elev.clamp(-1e6, 1e6),
                    rot.clamp(-1e6, 1e6),
                    f("altitude", 0.0).clamp(0.0, 1e5),
                    f("air_density", 1.0).clamp(0.0, 1000.0),
                    dust.clamp(0.0, 1000.0),
                    f("ozone_density", 1.0).clamp(0.0, 1000.0),
                ];
                let mut bytes = b"BASKY001".to_vec();
                bytes.extend_from_slice(&model.to_le_bytes());
                bytes.extend_from_slice(&u32::from(sun_disc).to_le_bytes());
                for v in vals {
                    bytes.extend_from_slice(&if v == 0.0 || !v.is_finite() { 0.0f32 } else { v }.to_le_bytes());
                }
                let h = bsg::wire::slab_hash(13, 1, 1, bytes.len() as u64, &bytes);
                self.scene.assets.0.entry(h[..16].try_into().unwrap()).or_insert(bytes);
                let mut params = Params::new();
                params.insert("filename", Value::Asset(h));
                params.insert("colorspace", Value::Enum("Linear".to_owned()));
                params.insert("alpha_type", Value::Enum("auto".to_owned()));
                if let Some(v) = self.bind_vector_opt(node, &["Vector"], "Sky Vector")? {
                    self.put_binding(dst, "vector", v, &mut params);
                }
                Ok(("environment_texture", params))
            }
            ShaderKind::TexNoise => self.lower_noise(dst, node),
            ShaderKind::ValToRGB => self.lower_ramp(dst, node),
            ShaderKind::Bump => self.lower_bump(dst, node),
            ShaderKind::TexCoord => Ok((
                "texture_coordinate",
                Params::from([("from_dupli", Value::Bool(false))]),
            )),
            ShaderKind::Mapping => {
                let mut params = Params::from([("mapping_type", Value::Enum("point".to_owned()))]);
                if let Some(v) = self.bind_vector_opt(node, &["Vector"], "Mapping Vector")? {
                    self.put_binding(dst, "vector", v, &mut params);
                }
                for (name, key, def) in [
                    ("Location", "location", [0.0; 3]),
                    ("Rotation", "rotation", [0.0; 3]),
                    ("Scale", "scale", [1.0; 3]),
                ] {
                    if let Some(b) = self.bind_vector_opt(node, &[name], name)? {
                        self.put_binding(dst, key, b, &mut params);
                    } else {
                        params.insert(key, Value::F3(def));
                    }
                }
                Ok(("mapping", params))
            }
            ShaderKind::SeparateXyz => {
                let mut params = Params::new();
                if let Some(link) = self.socket_link(node.id, &["Vector"]) {
                    let (src, out, actual) = self.lower_source(link.from, &link.out)?;
                    if matches!(actual, Kind::Vector | Kind::Color) {
                        self.put_binding(dst, "vector", Binding::Link(src, out), &mut params);
                    } else {
                        return Err(fallback("SeparateXYZ Vector requires Color or Vector"));
                    }
                } else if let Some(v) = self.bind_vector_opt(node, &["Vector"], "SeparateXYZ Vector")? {
                    self.put_binding(dst, "vector", v, &mut params);
                }
                Ok(("separate_xyz", params))
            }
            ShaderKind::AmbientOcclusion => {
                let samples = node
                    .prop("samples")
                    .and_then(Json::as_i64)
                    .unwrap_or(16)
                    .clamp(1, 128) as i32;
                let only_local = node
                    .prop("only_local")
                    .and_then(Json::as_bool)
                    .unwrap_or(false);
                let mut params = Params::from([
                    ("samples", Value::I32(samples)),
                    ("inside", Value::Bool(false)),
                    ("only_local", Value::Bool(only_local)),
                ]);
                let color = self.bind_color(node, &["Color"], [1.0; 3], "AO Color")?;
                self.put_binding(dst, "color", color, &mut params);
                let dist = self.bind_f32(node, &["Distance"], 1.0, "AO Distance")?;
                self.put_binding(dst, "distance", dist, &mut params);
                Ok(("ambient_occlusion", params))
            }
            ShaderKind::Bevel => {
                let samples = node
                    .prop("samples")
                    .and_then(Json::as_i64)
                    .unwrap_or(4)
                    .clamp(1, 16) as i32;
                let mut params = Params::from([("samples", Value::I32(samples))]);
                let radius = self.bind_f32(node, &["Radius"], 0.05, "Bevel Radius")?;
                self.put_binding(dst, "radius", radius, &mut params);
                if let Some(n) = self.bind_vector_opt(node, &["Normal"], "Bevel Normal")? {
                    self.put_binding(dst, "normal", n, &mut params);
                }
                Ok(("bevel", params))
            }
            ShaderKind::TexChecker => {
                let mut params = Params::new();
                if let Some(v) = self.bind_vector_opt(node, &["Vector"], "Checker Vector")? {
                    self.put_binding(dst, "vector", v, &mut params);
                }
                let c1 = self.bind_color(node, &["Color1"], [0.8; 3], "Checker Color1")?;
                let c2 = self.bind_color(node, &["Color2"], [0.2; 3], "Checker Color2")?;
                let scale = self.bind_f32(node, &["Scale"], 5.0, "Checker Scale")?;
                self.put_binding(dst, "color1", c1, &mut params);
                self.put_binding(dst, "color2", c2, &mut params);
                self.put_binding(dst, "scale", scale, &mut params);
                Ok(("checker_texture", params))
            }
            ShaderKind::TexVoronoi => {
                let mut params = Params::from([
                    ("dimensions", Value::Enum("3D".to_owned())),
                    ("feature", Value::Enum("f1".to_owned())),
                    ("metric", Value::Enum("euclidean".to_owned())),
                ]);
                if let Some(v) = self.bind_vector_opt(node, &["Vector"], "Voronoi Vector")? {
                    self.put_binding(dst, "vector", v, &mut params);
                }
                let scale = self.bind_f32(node, &["Scale"], 5.0, "Voronoi Scale")?;
                let rand = self.bind_f32(node, &["Randomness"], 1.0, "Voronoi Randomness")?;
                self.put_binding(dst, "scale", scale, &mut params);
                self.put_binding(dst, "randomness", rand, &mut params);
                Ok(("voronoi_texture", params))
            }
            ShaderKind::TexWave => {
                let mut params = Params::from([
                    ("wave_type", Value::Enum("bands".to_owned())),
                    ("bands_direction", Value::Enum("x".to_owned())),
                    ("rings_direction", Value::Enum("x".to_owned())),
                    ("profile", Value::Enum("sine".to_owned())),
                ]);
                if let Some(v) = self.bind_vector_opt(node, &["Vector"], "Wave Vector")? {
                    self.put_binding(dst, "vector", v, &mut params);
                }
                let scale = self.bind_f32(node, &["Scale"], 5.0, "Wave Scale")?;
                let dist = self.bind_f32(node, &["Distortion"], 0.0, "Wave Distortion")?;
                let detail = self.bind_f32(node, &["Detail"], 2.0, "Wave Detail")?;
                self.put_binding(dst, "scale", scale, &mut params);
                self.put_binding(dst, "distortion", dist, &mut params);
                self.put_binding(dst, "detail", detail, &mut params);
                Ok(("wave_texture", params))
            }
            ShaderKind::MixRgb => {
                let mix_type = match node.prop("blend_type").and_then(Json::as_str) {
                    Some("MULTIPLY") => "multiply",
                    Some("ADD") => "add",
                    Some("SCREEN") => "screen",
                    _ => "mix",
                };
                let clamp = node.prop("use_clamp").and_then(Json::as_bool).unwrap_or(false);
                let mut params = Params::from([
                    ("mix_type", Value::Enum(mix_type.to_owned())),
                    ("use_clamp", Value::Bool(clamp)),
                ]);
                let fac = self.bind_f32(node, &["Fac", "Factor"], 0.5, "MixRGB Fac")?;
                let c1 = self.bind_color(node, &["Color1"], [0.0; 3], "MixRGB Color1")?;
                let c2 = self.bind_color(node, &["Color2"], [0.0; 3], "MixRGB Color2")?;
                self.put_binding(dst, "fac", fac, &mut params);
                self.put_binding(dst, "color1", c1, &mut params);
                self.put_binding(dst, "color2", c2, &mut params);
                Ok(("mix", params))
            }
            _ => {
                let ty = &node.ty;
                Err(fallback(format!("shader node {ty} is not representable")))
            }
        }
    }

    fn lower_expect(&mut self, link: &RawLink, expected: Kind, what: &str) -> Result<Binding> {
        if expected == Kind::Float {
            return self.lower_float_link(link, 0);
        }
        let (src, out, actual) = self.lower_source(link.from, &link.out)?;
        if actual != expected {
            return Err(fallback(format!(
                "shader link for {what} has incompatible socket types"
            )));
        }
        Ok(Binding::Link(src, out))
    }

    fn lower_float_link(&mut self, link: &RawLink, depth: usize) -> Result<Binding> {
        if depth >= 64 {
            return Err(fallback("shader conversion chain is too deep"));
        }
        if let Some(source) = self.raw.get(&link.from).cloned()
            && kind_of(&source.ty) == ShaderKind::ValToRGB
            && link.out == "Color"
            && is_identity_gray_ramp(&source)
        {
            if let Some(fac_link) = self.socket_link(source.id, &["Fac", "Factor"]) {
                return self.lower_float_link(&fac_link, depth + 1);
            }
            let value = match source.input(&["Fac", "Factor"]) {
                Some(value) if !value.is_null() => json_f32(value, "Color Ramp Fac")?,
                _ => 0.5,
            };
            return Ok(Binding::Const(Value::F32(value)));
        }
        let (src, out, actual) = self.lower_source(link.from, &link.out)?;
        if actual != Kind::Float {
            let from = link.from;
            return Err(fallback(format!(
                "shader link from node {from} is not a float output"
            )));
        }
        Ok(Binding::Link(src, out))
    }

    fn bind_f32(
        &mut self,
        node: &RawNode,
        names: &[&str],
        default: f32,
        what: &str,
    ) -> Result<Binding> {
        if let Some(link) = self.socket_link(node.id, names) {
            return self.lower_expect(&link, Kind::Float, what);
        }
        let value = match node.input(names) {
            Some(value) if !value.is_null() => json_f32(value, what)?,
            _ => default,
        };
        Ok(Binding::Const(Value::F32(value)))
    }

    fn bind_color(
        &mut self,
        node: &RawNode,
        names: &[&str],
        default: [f32; 3],
        what: &str,
    ) -> Result<Binding> {
        if let Some(link) = self.socket_link(node.id, names) {
            return self.lower_expect(&link, Kind::Color, what);
        }
        let value = match node.input(names) {
            Some(value) if !value.is_null() => json_color(value, what)?,
            _ => default,
        };
        Ok(Binding::Const(Value::F3(value)))
    }

    fn bind_vector_opt(
        &mut self,
        node: &RawNode,
        names: &[&str],
        what: &str,
    ) -> Result<Option<Binding>> {
        if let Some(link) = self.socket_link(node.id, names) {
            if kind_of(&node.ty) == ShaderKind::TexNoise
                && link.out == "Object"
                && self
                    .raw
                    .get(&link.from)
                    .is_some_and(|src| kind_of(&src.ty) == ShaderKind::TexCoord)
            {
                return Ok(None);
            }
            return self.lower_expect(&link, Kind::Vector, what).map(Some);
        }
        let Some(value) = node.input(names).filter(|value| !value.is_null()) else {
            return Ok(None);
        };
        let vector = json_vec3(value, what)?;
        if vector.iter().all(|&channel| near(channel, 0.0)) {
            return Ok(None);
        }
        Ok(Some(Binding::Const(Value::F3(vector))))
    }

    fn put_binding(
        &mut self,
        dst: u32,
        inlet: &'static str,
        binding: Binding,
        params: &mut Params,
    ) {
        match binding {
            Binding::Const(value) => {
                params.insert(inlet, value);
            }
            Binding::Link(src, out) => {
                self.links.push(Link {
                    src,
                    out,
                    dst,
                    inlet,
                });
            }
        }
    }

    fn lower_principled(&mut self, dst: u32, node: &RawNode) -> Result<(&'static str, Params)> {
        const LINKABLE: &[&str] = &[
            "Base Color",
            "Metallic",
            "Roughness",
            "IOR",
            "Alpha",
            "Emission Color",
            "Emission",
            "Emission Strength",
            "Transmission Weight",
            "Transmission",
            "Coat Weight",
            "Clearcoat",
            "Normal",
        ];
        self.check_links(node, LINKABLE)?;
        let subsurface = self.input_active(node, &["Subsurface Weight"])?;
        let anisotropic = self.input_active(node, &["Anisotropic"])?;
        let dispersion = self.input_active(node, &["Transmission Dispersion"])?;
        let coat = self.input_active(node, &["Coat Weight", "Clearcoat"])?;
        let sheen = self.input_active(node, &["Sheen Weight"])?;
        for (name, value) in &node.inputs {
            if value.is_null() || LINKABLE.contains(&name.as_str()) {
                continue;
            }
            match name.as_str() {
                "Weight" => {
                    let v = json_f32(value, "Principled Weight")?;
                    if !(near(v, 0.0) || near(v, 1.0)) {
                        return Err(fallback(format!(
                            "Principled Weight {v} is not representable"
                        )));
                    }
                }
                "Diffuse Roughness" => {
                    let v = json_f32(value, "Diffuse Roughness")?;
                    if !near(v, 0.0) {
                        return Err(fallback("Principled Diffuse Roughness"));
                    }
                }
                "Subsurface Weight"
                | "Subsurface Scale"
                | "Anisotropic"
                | "Anisotropic Rotation"
                | "Coat Roughness"
                | "Coat Tint"
                | "Sheen Weight"
                | "Sheen Tint"
                | "Thin Film Thickness"
                | "Thin Film IOR" => {}
                "Subsurface Radius"
                | "Subsurface IOR"
                | "Subsurface Anisotropy"
                | "Subsurface Color" => {
                    if subsurface {
                        return Err(fallback(format!("Principled {name}")));
                    }
                }
                "Specular IOR Level" => {
                    let v = json_f32(value, "Specular IOR Level")?;
                    if !near(v, 0.5) {
                        return Err(fallback("Principled Specular IOR Level"));
                    }
                }
                "Specular Tint" => {
                    let color = json_color(value, "Specular Tint")?;
                    if !color.iter().all(|&channel| near(channel, 1.0)) {
                        return Err(fallback("Principled Specular Tint"));
                    }
                }
                "Tangent" => {
                    if anisotropic {
                        return Err(fallback(format!("Principled {name}")));
                    }
                }
                "Transmission Dispersion" => {
                    let v = json_f32(value, "Transmission Dispersion")?;
                    if !near(v, 0.0) {
                        return Err(fallback("Principled Transmission Dispersion"));
                    }
                }
                "Transmission Dispersion Scale" | "Transmission Dispersion Abbe Number" => {
                    if dispersion {
                        return Err(fallback(format!("Principled {name}")));
                    }
                }
                "Coat IOR" => {
                    let v = json_f32(value, "Coat IOR")?;
                    if coat && !near(v, 1.5) {
                        return Err(fallback("Principled Coat IOR"));
                    }
                }
                "Coat Normal" => {
                    let normal = json_vec3(value, "Coat Normal")?;
                    if coat && !normal.iter().all(|&channel| near(channel, 0.0)) {
                        return Err(fallback("Principled Coat Normal"));
                    }
                }
                "Sheen Roughness" => {
                    if sheen {
                        return Err(fallback(format!("Principled {name}")));
                    }
                }
                "Thin Wall" => {
                    if json_bool(value, "Thin Wall")? {
                        return Err(fallback("Principled Thin Wall"));
                    }
                }
                _ => {
                    let ty = &node.ty;
                    return Err(fallback(format!("{ty} input {name} is not representable")));
                }
            }
        }
        let mut params = Params::new();
        let base_color = self.bind_color(node, &["Base Color"], [0.8; 3], "Base Color")?;
        self.put_binding(dst, "base_color", base_color, &mut params);
        let metallic = self.bind_f32(node, &["Metallic"], 0.0, "Metallic")?;
        self.put_binding(dst, "metallic", metallic, &mut params);
        let roughness = self.bind_f32(node, &["Roughness"], 0.5, "Roughness")?;
        self.put_binding(dst, "roughness", roughness, &mut params);
        let ior = self.bind_f32(node, &["IOR"], 1.5, "IOR")?;
        self.put_binding(dst, "ior", ior, &mut params);
        let alpha = self.bind_f32(node, &["Alpha"], 1.0, "Alpha")?;
        self.put_binding(dst, "alpha", alpha, &mut params);
        let emission_color = self.bind_color(
            node,
            &["Emission Color", "Emission"],
            [1.0; 3],
            "Emission Color",
        )?;
        self.put_binding(dst, "emission_color", emission_color, &mut params);
        let emission_strength =
            self.bind_f32(node, &["Emission Strength"], 0.0, "Emission Strength")?;
        self.put_binding(dst, "emission_strength", emission_strength, &mut params);
        let transmission = self.bind_f32(
            node,
            &["Transmission Weight", "Transmission"],
            0.0,
            "Transmission Weight",
        )?;
        self.put_binding(dst, "transmission", transmission, &mut params);
        let coat = self.bind_f32(node, &["Coat Weight", "Clearcoat"], 0.0, "Coat Weight")?;
        self.put_binding(dst, "coat", coat, &mut params);
        for (sock, key) in [
            ("Subsurface Weight", "subsurface_weight"),
            ("Subsurface Scale", "subsurface_scale"),
            ("Anisotropic", "anisotropic"),
            ("Anisotropic Rotation", "anisotropic_rotation"),
            ("Coat Roughness", "coat_roughness"),
            ("Sheen Weight", "sheen_weight"),
            ("Thin Film Thickness", "thin_film_thickness"),
            ("Thin Film IOR", "thin_film_ior"),
        ] {
            if let Some(val) = node.inputs.iter().rev().find(|(n, v)| n == sock && !v.is_null()).map(|(_, v)| v) {
                params.insert(key, Value::F32(json_f32(val, sock)?));
            }
        }
        for (sock, key) in [("Coat Tint", "coat_tint"), ("Sheen Tint", "sheen_tint")] {
            if let Some(val) = node.inputs.iter().rev().find(|(n, v)| n == sock && !v.is_null()).map(|(_, v)| v) {
                params.insert(key, Value::F3(json_color(val, sock)?));
            }
        }
        if let Some(normal) = self.bind_vector_opt(node, &["Normal"], "Normal")? {
            self.put_binding(dst, "normal", normal, &mut params);
        }
        Ok(("principled_bsdf", params))
    }

    fn lower_emission(&mut self, dst: u32, node: &RawNode) -> Result<(&'static str, Params)> {
        self.check_links(node, &["Color", "Strength"])?;
        for (name, value) in &node.inputs {
            if value.is_null() || matches!(name.as_str(), "Color" | "Strength") {
                continue;
            }
            if name.as_str() == "Weight" {
                let v = json_f32(value, "Emission Weight")?;
                if !(near(v, 0.0) || near(v, 1.0)) {
                    return Err(fallback(format!(
                        "Emission Weight {v} is not representable"
                    )));
                }
            } else {
                return Err(fallback(format!(
                    "Emission input {name} is not representable"
                )));
            }
        }
        let mut params = Params::new();
        params.insert("base_color", Value::F3([0.0; 3]));
        params.insert("metallic", Value::F32(0.0));
        params.insert("roughness", Value::F32(0.5));
        params.insert("ior", Value::F32(1.0));
        params.insert("alpha", Value::F32(1.0));
        params.insert("transmission", Value::F32(0.0));
        params.insert("coat", Value::F32(0.0));
        let color = self.bind_color(node, &["Color"], [1.0; 3], "Emission Color")?;
        self.put_binding(dst, "emission_color", color, &mut params);
        let strength = self.bind_f32(node, &["Strength"], 1.0, "Emission Strength")?;
        self.put_binding(dst, "emission_strength", strength, &mut params);
        Ok(("principled_bsdf", params))
    }

    fn lower_glass(&mut self, dst: u32, node: &RawNode) -> Result<(&'static str, Params)> {
        const LINKABLE: &[&str] = &["Color", "Roughness", "IOR", "Normal"];
        self.check_links(node, LINKABLE)?;
        let film = self.input_active(node, &["Thin Film Thickness"])?;
        for (name, value) in &node.inputs {
            if value.is_null() || LINKABLE.contains(&name.as_str()) {
                continue;
            }
            match name.as_str() {
                "Weight" => {
                    let v = json_f32(value, "Glass Weight")?;
                    if !(near(v, 0.0) || near(v, 1.0)) {
                        return Err(fallback(format!("Glass Weight {v} is not representable")));
                    }
                }
                "Thin Film Thickness" => {
                    let v = json_f32(value, "Thin Film Thickness")?;
                    if !near(v, 0.0) {
                        return Err(fallback("Glass Thin Film Thickness"));
                    }
                }
                "Thin Film IOR" => {
                    if film {
                        return Err(fallback("Glass Thin Film IOR"));
                    }
                }
                _ => {
                    let ty = &node.ty;
                    return Err(fallback(format!("{ty} input {name} is not representable")));
                }
            }
        }
        let mut params = Params::new();
        params.insert("metallic", Value::F32(0.0));
        params.insert("alpha", Value::F32(1.0));
        params.insert("emission_color", Value::F3([0.0; 3]));
        params.insert("emission_strength", Value::F32(0.0));
        params.insert("transmission", Value::F32(1.0));
        params.insert("coat", Value::F32(0.0));
        let color = self.bind_color(node, &["Color"], [1.0; 3], "Glass Color")?;
        self.put_binding(dst, "base_color", color, &mut params);
        let roughness = self.bind_f32(node, &["Roughness"], 0.0, "Glass Roughness")?;
        self.put_binding(dst, "roughness", roughness, &mut params);
        let ior = self.bind_f32(node, &["IOR"], 1.45, "Glass IOR")?;
        self.put_binding(dst, "ior", ior, &mut params);
        if let Some(normal) = self.bind_vector_opt(node, &["Normal"], "Glass Normal")? {
            self.put_binding(dst, "normal", normal, &mut params);
        }
        Ok(("principled_bsdf", params))
    }

    fn lower_background(&mut self, dst: u32, node: &RawNode) -> Result<(&'static str, Params)> {
        self.check_links(node, &["Color", "Strength"])?;
        for (name, value) in &node.inputs {
            if value.is_null() || matches!(name.as_str(), "Color" | "Strength") {
                continue;
            }
            return Err(fallback(format!(
                "Background input {name} is not representable"
            )));
        }
        let mut params = Params::new();
        let color = self.bind_color(node, &["Color"], [0.8; 3], "Background Color")?;
        self.put_binding(dst, "color", color, &mut params);
        let strength = self.bind_f32(node, &["Strength"], 1.0, "Background Strength")?;
        self.put_binding(dst, "strength", strength, &mut params);
        Ok(("background_shader", params))
    }

    fn lower_noise(&mut self, dst: u32, node: &RawNode) -> Result<(&'static str, Params)> {
        const LINKABLE: &[&str] = &["Scale", "Detail", "Roughness", "Vector"];
        self.check_links(node, LINKABLE)?;

        let dimensions = match node
            .prop("noise_dimensions")
            .filter(|value| !value.is_null())
            .or_else(|| node.prop("dimensions").filter(|value| !value.is_null()))
        {
            None => "3D",
            Some(Json::String(text)) => match text.to_ascii_uppercase().as_str() {
                "2D" => "2D",
                "3D" => "3D",
                "4D" => "4D",
                _ => {
                    let dimension = text.as_str();
                    return Err(fallback(format!("noise dimension {dimension}")));
                }
            },
            Some(Json::Number(number)) => match number.as_i64() {
                Some(2) => "2D",
                Some(3) => "3D",
                Some(4) => "4D",
                _ => return Err(fallback("noise dimension")),
            },
            Some(_) => return Err(fallback("noise dimension")),
        };
        if let Some(value) = node.prop("normalize").filter(|value| !value.is_null())
            && !json_bool(value, "noise normalize")?
        {
            return Err(fallback("unnormalized noise"));
        }
        if let Some(value) = node.prop("noise_type").filter(|value| !value.is_null()) {
            match value {
                Json::String(text) if text.eq_ignore_ascii_case("FBM") => {}
                Json::String(text) => {
                    let noise_type = text.as_str();
                    return Err(fallback(format!("noise type {noise_type}")));
                }
                Json::Number(number) if number.as_i64() == Some(0) => {}
                _ => return Err(fallback("noise type")),
            }
        }
        if let Some(value) = node.prop("noise_basis").filter(|value| !value.is_null()) {
            match value.as_str() {
                Some("BLENDER_ORIGINAL") => {}
                Some(basis) => {
                    let basis = basis.to_owned();
                    return Err(fallback(format!("noise basis {basis}")));
                }
                None => return Err(fallback("noise basis")),
            }
        }
        for (name, value) in &node.inputs {
            if value.is_null() || LINKABLE.contains(&name.as_str()) {
                continue;
            }
            match name.as_str() {
                "Lacunarity" => {
                    let v = json_f32(value, "noise Lacunarity")?;
                    if !near(v, 2.0) {
                        return Err(fallback("noise Lacunarity"));
                    }
                }
                "Distortion" => {
                    let v = json_f32(value, "noise Distortion")?;
                    if !near(v, 0.0) {
                        return Err(fallback("noise Distortion"));
                    }
                }
                "Offset" => {
                    let v = json_f32(value, "noise Offset")?;
                    if !near(v, 0.0) {
                        return Err(fallback("noise Offset"));
                    }
                }
                "Gain" => {
                    let v = json_f32(value, "noise Gain")?;
                    if !near(v, 1.0) {
                        return Err(fallback("noise Gain"));
                    }
                }
                "W" => {
                    let v = json_f32(value, "noise W")?;
                    if !near(v, 0.0) {
                        return Err(fallback("noise W"));
                    }
                }
                _ => {
                    let ty = &node.ty;
                    return Err(fallback(format!("{ty} input {name} is not representable")));
                }
            }
        }

        let mut params = Params::new();
        params.insert("dimensions", Value::Enum(dimensions.to_owned()));
        let scale = self.bind_f32(node, &["Scale"], 5.0, "noise Scale")?;
        self.put_binding(dst, "scale", scale, &mut params);
        let detail = self.bind_f32(node, &["Detail"], 2.0, "noise Detail")?;
        self.put_binding(dst, "detail", detail, &mut params);
        let roughness = self.bind_f32(node, &["Roughness"], 0.5, "noise Roughness")?;
        self.put_binding(dst, "roughness", roughness, &mut params);
        if let Some(vector) = self.bind_vector_opt(node, &["Vector"], "noise Vector")? {
            self.put_binding(dst, "vector", vector, &mut params);
        }
        Ok(("noise_texture", params))
    }

    fn lower_ramp(&mut self, dst: u32, node: &RawNode) -> Result<(&'static str, Params)> {
        const LINKABLE: &[&str] = &["Fac", "Factor"];
        self.check_links(node, LINKABLE)?;
        for (name, value) in &node.inputs {
            if value.is_null() || LINKABLE.contains(&name.as_str()) {
                continue;
            }
            let ty = &node.ty;
            return Err(fallback(format!("{ty} input {name} is not representable")));
        }
        let ramp = node
            .ramp
            .clone()
            .or_else(|| node.prop("ramp").cloned())
            .filter(|value| !value.is_null())
            .ok_or_else(|| fallback("color ramp node is missing its ramp"))?;
        let interpolation = ramp
            .get("interpolation")
            .and_then(Json::as_str)
            .unwrap_or("LINEAR");
        let interpolate = !interpolation.eq_ignore_ascii_case("CONSTANT");
        let lut = crate::ramp::lut(&ramp)?;
        if lut.len() != 257 {
            bail!("color ramp LUT must contain 257 entries");
        }
        let mut bytes = Vec::with_capacity(257 * 16);
        for color in lut {
            for value in color {
                if !value.is_finite() {
                    bail!("color ramp LUT contains a non-finite value");
                }
                let bits = if value == 0.0 { 0u32 } else { value.to_bits() };
                bytes.extend_from_slice(&bits.to_le_bytes());
            }
        }
        let hash = self.scene.resources.raw(8, bytes)?;
        let mut params = Params::new();
        params.insert("color_ramp", Value::Array(hash));
        params.insert("interpolate", Value::Bool(interpolate));
        let fac = self.bind_f32(node, &["Fac", "Factor"], 0.5, "Color Ramp Fac")?;
        self.put_binding(dst, "fac", fac, &mut params);
        Ok(("rgb_ramp", params))
    }

    fn lower_image(&mut self, dst: u32, node: &RawNode) -> Result<(&'static str, Params)> {
        self.check_links(node, &["Vector"])?;
        for (name, value) in &node.inputs {
            if value.is_null() || name.as_str() == "Vector" {
                continue;
            }
            return Err(fallback(format!(
                "{} input {name} is not representable",
                node.ty
            )));
        }
        if let Some(interpolation) = prop_string(&node.props, &["interpolation"])
            && !interpolation.eq_ignore_ascii_case("linear")
        {
            return Err(fallback(format!("image interpolation {interpolation}")));
        }
        if let Some(projection) = prop_string(&node.props, &["projection"])
            && !projection.eq_ignore_ascii_case("flat")
        {
            return Err(fallback(format!("image projection {projection}")));
        }
        if let Some(extension) = prop_string(&node.props, &["extension"])
            && !extension.eq_ignore_ascii_case("repeat")
        {
            return Err(fallback(format!("image extension {extension}")));
        }
        let image_ref = node
            .image
            .as_ref()
            .or_else(|| node.prop("image"))
            .filter(|value| !value.is_null())
            .ok_or_else(|| fallback("image texture has no image"))?;
        let entry = match image_ref {
            Json::String(name) => {
                let entries = self.images.as_array().context("images must be an array")?;
                entries
                    .iter()
                    .find(|entry| entry.get("name").and_then(Json::as_str) == Some(name.as_str()))
                    .with_context(|| format!("image {name:?} not found"))?
                    .clone()
            }
            Json::Object(_) => (*image_ref).clone(),
            _ => bail!("image reference must be a name or record"),
        };
        let space_name = prop_string(
            &node.props,
            &[
                "colorspace",
                "color_space",
                "colorspace_settings",
                "color_space_settings",
            ],
        )
        .or_else(|| {
            prop_string(
                &entry,
                &[
                    "colorspace",
                    "color_space",
                    "colorspace_settings",
                    "color_space_settings",
                ],
            )
        })
        .or_else(|| {
            if entry.get("is_data").and_then(Json::as_bool) == Some(true) {
                Some("Non-Color")
            } else {
                None
            }
        })
        .unwrap_or("sRGB");
        let colorspace = map_colorspace(space_name)?;
        let alpha_lower = prop_string(&node.props, &["alpha_type", "alpha_mode"])
            .or_else(|| prop_string(&entry, &["alpha_type"]))
            .map(|text| text.to_ascii_lowercase());
        let alpha_type = match alpha_lower.as_deref() {
            None | Some("auto") => "auto",
            Some("premul" | "premultiplied" | "premul_alpha") => "premul",
            Some("straight" | "straight_alpha") => "straight",
            Some(other) => {
                let other = other.to_owned();
                return Err(fallback(format!("image alpha type {other}")));
            }
        };
        let hash = crate::images::texture(&entry, self.scene)?;
        let mut params = Params::new();
        params.insert("filename", Value::Asset(hash));
        params.insert("colorspace", Value::Enum(colorspace.to_owned()));
        params.insert("alpha_type", Value::Enum(alpha_type.to_owned()));
        if let Some(vector) = self.bind_vector_opt(node, &["Vector"], "image Vector")? {
            self.put_binding(dst, "vector", vector, &mut params);
        }
        Ok(("image_texture", params))
    }

    fn lower_bump(&mut self, dst: u32, node: &RawNode) -> Result<(&'static str, Params)> {
        self.check_links(node, &["Strength", "Height", "Normal"])?;
        if let Some(value) = node.prop("invert").filter(|value| !value.is_null())
            && json_bool(value, "bump invert")?
        {
            return Err(fallback("bump invert"));
        }
        for (name, value) in &node.inputs {
            if value.is_null() || matches!(name.as_str(), "Strength" | "Height" | "Normal") {
                continue;
            }
            match name.as_str() {
                // Distance and Filter Width are not exposed by the pinned
                // bump node; accept their authoring defaults/records silently.
                "Distance" | "Filter Width" => {}
                _ => {
                    let ty = &node.ty;
                    return Err(fallback(format!("{ty} input {name} is not representable")));
                }
            }
        }
        let mut params = Params::new();
        let strength = self.bind_f32(node, &["Strength"], 1.0, "Bump Strength")?;
        self.put_binding(dst, "strength", strength, &mut params);
        let height = self.bind_f32(node, &["Height"], 1.0, "Bump Height")?;
        self.put_binding(dst, "height", height, &mut params);
        if let Some(normal) = self.bind_vector_opt(node, &["Normal"], "Bump Normal")? {
            self.put_binding(dst, "normal", normal, &mut params);
        }
        Ok(("bump", params))
    }
}

fn map_colorspace(name: &str) -> Result<&'static str> {
    let lower = name.to_ascii_lowercase();
    if lower.starts_with("srgb") {
        Ok("sRGB")
    } else if matches!(
        lower.as_str(),
        "non-color" | "noncolor" | "non color" | "raw" | "data"
    ) {
        Ok("Non-Color")
    } else if lower.starts_with("linear") {
        Ok("Linear")
    } else {
        Err(fallback(format!("image colorspace {name}")))
    }
}

fn is_identity_gray_ramp(node: &RawNode) -> bool {
    let Some(ramp) = node.ramp.as_ref().or_else(|| node.prop("ramp")) else {
        return false;
    };
    let interpolation = ramp
        .get("interpolation")
        .and_then(Json::as_str)
        .unwrap_or("LINEAR");
    if !interpolation.eq_ignore_ascii_case("LINEAR") {
        return false;
    }
    let Some(elements) = ramp.get("elements").and_then(Json::as_array) else {
        return false;
    };
    if elements.len() != 2 {
        return false;
    }
    let mut stops = Vec::with_capacity(2);
    for element in elements {
        let Some(position) = element.get("position").and_then(Json::as_f64) else {
            return false;
        };
        let Some(colors) = element.get("color").and_then(Json::as_array) else {
            return false;
        };
        if colors.len() < 3 {
            return false;
        }
        let Some(r) = colors[0].as_f64() else {
            return false;
        };
        let Some(g) = colors[1].as_f64() else {
            return false;
        };
        let Some(b) = colors[2].as_f64() else {
            return false;
        };
        stops.push((position as f32, [r as f32, g as f32, b as f32]));
    }
    stops.sort_by(|a, b| a.0.total_cmp(&b.0));
    near(stops[0].0, 0.0)
        && near(stops[1].0, 1.0)
        && stops[0].1.iter().all(|&channel| near(channel, 0.0))
        && stops[1].1.iter().all(|&channel| near(channel, 1.0))
}

pub(crate) fn compile(
    raw: &serde_json::Value,
    images: &serde_json::Value,
    scene: &mut ba_scene_graph::Scene,
) -> anyhow::Result<ba_scene_graph::MaterialGraph> {
    let object = raw.as_object().context("shader tree must be an object")?;
    let node_values = object
        .get("nodes")
        .and_then(Json::as_array)
        .context("shader tree nodes must be an array")?;
    let link_values: &[Json] = match object.get("links") {
        None | Some(Json::Null) => &[],
        Some(Json::Array(items)) => items.as_slice(),
        Some(_) => bail!("shader tree links must be an array"),
    };

    let mut raw_nodes = BTreeMap::new();
    for item in node_values {
        let id = parse_id(item.get("id"), "shader node id")?;
        let ty = item
            .get("type")
            .and_then(Json::as_str)
            .context("shader node type must be a string")?
            .to_owned();
        let mut inputs = Vec::new();
        match item.get("inputs") {
            None | Some(Json::Null) => {}
            Some(Json::Array(values)) => {
                for input in values {
                    let name = input
                        .get("name")
                        .and_then(Json::as_str)
                        .context("shader input name must be a string")?
                        .to_owned();
                    let value = input.get("value").cloned().unwrap_or(Json::Null);
                    inputs.push((name, value));
                }
            }
            Some(_) => bail!("shader node inputs must be an array"),
        }
        let props = item.get("props").cloned().unwrap_or(Json::Null);
        let image = item.get("image").filter(|value| !value.is_null()).cloned();
        let ramp = item.get("ramp").filter(|value| !value.is_null()).cloned();
        if raw_nodes
            .insert(
                id,
                RawNode {
                    id,
                    ty,
                    inputs,
                    props,
                    image,
                    ramp,
                },
            )
            .is_some()
        {
            bail!("duplicate shader node id {id}");
        }
    }

    let mut links = Vec::with_capacity(link_values.len());
    for item in link_values {
        let from = parse_id(item.get("from"), "shader link from")?;
        let to = parse_id(item.get("to"), "shader link to")?;
        let out = item
            .get("out")
            .and_then(Json::as_str)
            .context("shader link output socket must be a string")?
            .to_owned();
        let input = item
            .get("input")
            .and_then(Json::as_str)
            .context("shader link input socket must be a string")?
            .to_owned();
        if !raw_nodes.contains_key(&from) {
            bail!("shader link references missing source node {from}");
        }
        if !raw_nodes.contains_key(&to) {
            bail!("shader link references missing destination node {to}");
        }
        links.push(RawLink {
            from,
            out,
            to,
            input,
        });
    }

    let mut incoming: HashMap<u32, Vec<RawLink>> = HashMap::new();
    let mut seen = HashSet::new();
    for link in links {
        if !seen.insert((link.to, link.input.clone())) {
            let input = &link.input;
            bail!("duplicate shader link to input {input}");
        }
        incoming.entry(link.to).or_default().push(link);
    }

    let mut outputs = Vec::new();
    for (&id, node) in &raw_nodes {
        if matches!(
            kind_of(&node.ty),
            ShaderKind::OutputMaterial | ShaderKind::OutputWorld
        ) {
            outputs.push(id);
        }
    }
    let output_id = match outputs.as_slice() {
        [id] => *id,
        [] => return Err(fallback("shader tree has no output node")),
        _ => return Err(fallback("shader tree has multiple output nodes")),
    };

    let mut compiler = Compiler {
        raw: raw_nodes,
        incoming,
        images,
        scene,
        assigned: HashMap::new(),
        visiting: HashSet::new(),
        next_id: 1,
        nodes: BTreeMap::new(),
        links: Vec::new(),
    };
    compiler.lower_output(output_id)?;
    compiler.links.sort_unstable_by_key(|l| (l.dst, l.inlet));
    Ok(bsg::MaterialGraph {
        nodes: compiler.nodes,
        links: compiler.links,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FallbackRequired;
    use serde_json::json;

    fn is_fallback(error: &anyhow::Error) -> bool {
        error.downcast_ref::<FallbackRequired>().is_some()
    }

    fn output_tree(nodes: Vec<Json>, links: Vec<Json>) -> Json {
        json!({"nodes": nodes, "links": links})
    }

    #[test]
    fn compiles_principled_noise_ramp_bump_and_encodes() {
        let ramp = json!({
            "interpolation": "LINEAR",
            "elements": [
                {"position": 0.0, "color": [0.0, 0.0, 0.0, 1.0]},
                {"position": 0.5, "color": [0.8, 0.2, 0.1, 1.0]},
                {"position": 1.0, "color": [1.0, 1.0, 1.0, 1.0]}
            ]
        });
        let raw = output_tree(
            vec![
                json!({
                    "id": 1,
                    "type": "ShaderNodeBsdfPrincipled",
                    "inputs": [
                        {"name": "Roughness", "value": 0.3},
                        {"name": "Metallic", "value": 0.1},
                        {"name": "IOR", "value": 1.45},
                        {"name": "Alpha", "value": 1.0}
                    ]
                }),
                json!({
                    "id": 2,
                    "type": "ShaderNodeTexNoise",
                    "props": {"noise_dimensions": "3D", "noise_type": "FBM", "normalize": true},
                    "inputs": [
                        {"name": "Scale", "value": 8.0},
                        {"name": "Detail", "value": 4.0},
                        {"name": "Roughness", "value": 0.6},
                        {"name": "Lacunarity", "value": 2.0},
                        {"name": "Distortion", "value": 0.0}
                    ]
                }),
                json!({
                    "id": 3,
                    "type": "ShaderNodeValToRGB",
                    "ramp": ramp,
                    "inputs": [{"name": "Fac", "value": 0.5}]
                }),
                json!({
                    "id": 4,
                    "type": "ShaderNodeBump",
                    "props": {"invert": false},
                    "inputs": [
                        {"name": "Strength", "value": 0.4},
                        {"name": "Distance", "value": 0.001},
                        {"name": "Height", "value": 1.0}
                    ]
                }),
                json!({"id": 5, "type": "ShaderNodeOutputMaterial"}),
            ],
            vec![
                json!({"from": 2, "out": "Fac", "to": 3, "input": "Fac"}),
                json!({"from": 3, "out": "Color", "to": 1, "input": "Base Color"}),
                json!({"from": 2, "out": "Fac", "to": 4, "input": "Height"}),
                json!({"from": 4, "out": "Normal", "to": 1, "input": "Normal"}),
                json!({"from": 1, "out": "BSDF", "to": 5, "input": "Surface"}),
            ],
        );
        let mut scene = bsg::Scene::default();
        let graph = compile(&raw, &json!([]), &mut scene).unwrap();
        let kinds: HashSet<&str> = graph.nodes.values().map(|node| node.ty).collect();
        assert_eq!(
            kinds,
            HashSet::from(["principled_bsdf", "noise_texture", "rgb_ramp", "bump"])
        );
        assert!(
            graph
                .links
                .iter()
                .any(|link| link.dst == 0 && link.inlet == "surface" && link.out == "BSDF")
        );
        let (encoded, strings) = graph.encode().unwrap();
        let decoded = bsg::MaterialGraph::decode(&encoded, &strings).unwrap();
        assert_eq!(decoded, graph);
        scene.materials.insert([9; 16], graph);
        scene.build().unwrap();
    }

    #[test]
    fn identity_gray_ramp_redirects_color_into_float_height() {
        let raw = output_tree(
            vec![
                json!({"id": 1, "type": "ShaderNodeBsdfPrincipled"}),
                json!({
                    "id": 2,
                    "type": "ShaderNodeTexNoise",
                    "inputs": [{"name": "Scale", "value": 4.0}]
                }),
                json!({
                    "id": 3,
                    "type": "ShaderNodeValToRGB",
                    "ramp": {
                        "interpolation": "LINEAR",
                        "elements": [
                            {"position": 0.0, "color": [0.0, 0.0, 0.0, 1.0]},
                            {"position": 1.0, "color": [1.0, 1.0, 1.0, 1.0]}
                        ]
                    }
                }),
                json!({"id": 4, "type": "ShaderNodeBump", "inputs": [{"name": "Strength", "value": 1.0}]}),
                json!({"id": 5, "type": "ShaderNodeOutputMaterial"}),
            ],
            vec![
                json!({"from": 2, "out": "Fac", "to": 3, "input": "Fac"}),
                json!({"from": 3, "out": "Color", "to": 4, "input": "Height"}),
                json!({"from": 4, "out": "Normal", "to": 1, "input": "Normal"}),
                json!({"from": 1, "out": "BSDF", "to": 5, "input": "Surface"}),
            ],
        );
        let mut scene = bsg::Scene::default();
        let graph = compile(&raw, &json!([]), &mut scene).unwrap();
        assert!(graph.nodes.values().all(|node| node.ty != "rgb_ramp"));
        let noise_id = graph
            .nodes
            .iter()
            .find(|(_, node)| node.ty == "noise_texture")
            .map(|(id, _)| *id)
            .unwrap();
        let height = graph
            .links
            .iter()
            .find(|link| link.inlet == "height")
            .unwrap();
        assert_eq!(height.out, "fac");
        assert_eq!(height.src, noise_id);
        graph.encode().unwrap();
    }

    #[test]
    fn emission_glass_background_and_world_lower_to_registry_nodes() {
        let emission = output_tree(
            vec![
                json!({
                    "id": 1,
                    "type": "ShaderNodeEmission",
                    "inputs": [
                        {"name": "Color", "value": [0.2, 0.4, 0.6, 1.0]},
                        {"name": "Strength", "value": 2.0}
                    ]
                }),
                json!({"id": 2, "type": "ShaderNodeOutputMaterial"}),
            ],
            vec![json!({"from": 1, "out": "Emission", "to": 2, "input": "Surface"})],
        );
        let mut scene = bsg::Scene::default();
        let graph = compile(&emission, &json!([]), &mut scene).unwrap();
        let node = graph.nodes.get(&1).unwrap();
        assert_eq!(node.ty, "principled_bsdf");
        assert_eq!(node.params["base_color"], Value::F3([0.0; 3]));
        assert_eq!(node.params["ior"], Value::F32(1.0));
        assert_eq!(node.params["emission_color"], Value::F3([0.2, 0.4, 0.6]));
        assert_eq!(node.params["emission_strength"], Value::F32(2.0));
        graph.encode().unwrap();

        let glass = output_tree(
            vec![
                json!({
                    "id": 1,
                    "type": "ShaderNodeBsdfGlass",
                    "inputs": [
                        {"name": "Roughness", "value": 0.05},
                        {"name": "IOR", "value": 1.45}
                    ]
                }),
                json!({"id": 2, "type": "ShaderNodeOutputMaterial"}),
            ],
            vec![json!({"from": 1, "out": "BSDF", "to": 2, "input": "Surface"})],
        );
        let mut scene = bsg::Scene::default();
        let graph = compile(&glass, &json!([]), &mut scene).unwrap();
        let node = graph.nodes.get(&1).unwrap();
        assert_eq!(node.ty, "principled_bsdf");
        assert_eq!(node.params["transmission"], Value::F32(1.0));
        assert_eq!(node.params["roughness"], Value::F32(0.05));
        assert_eq!(node.params["ior"], Value::F32(1.45));
        graph.encode().unwrap();

        let world = output_tree(
            vec![
                json!({
                    "id": 1,
                    "type": "ShaderNodeBackground",
                    "inputs": [
                        {"name": "Color", "value": [0.1, 0.2, 0.3, 1.0]},
                        {"name": "Strength", "value": 0.75}
                    ]
                }),
                json!({"id": 2, "type": "ShaderNodeOutputWorld"}),
            ],
            vec![json!({"from": 1, "out": "Background", "to": 2, "input": "Surface"})],
        );
        let mut scene = bsg::Scene::default();
        let graph = compile(&world, &json!([]), &mut scene).unwrap();
        let node = graph.nodes.get(&1).unwrap();
        assert_eq!(node.ty, "background_shader");
        assert_eq!(node.params["color"], Value::F3([0.1, 0.2, 0.3]));
        assert_eq!(node.params["strength"], Value::F32(0.75));
        assert_eq!(graph.links[0].dst, 0);
        assert_eq!(graph.links[0].inlet, "surface");
        assert_eq!(graph.links[0].out, "background");
        graph.encode().unwrap();
    }

    #[test]
    fn image_texture_registers_embedded_png_and_uses_colorspace() {
        const PNG: &[u8] = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89";
        let images = json!([{
            "name": "atlas",
            "filepath": "atlas.png",
            "source": "FILE",
            "data": PNG.to_vec(),
            "colorspace_settings": {"name": "Non-Color"},
        }]);
        let raw = output_tree(
            vec![
                json!({"id": 1, "type": "ShaderNodeBsdfPrincipled"}),
                json!({
                    "id": 2,
                    "type": "ShaderNodeTexImage",
                    "image": "atlas",
                    "props": {
                        "interpolation": "Linear",
                        "projection": "FLAT",
                        "extension": "REPEAT"
                    },
                    "inputs": [{"name": "Vector", "value": [0.0, 0.0, 0.0]}]
                }),
                json!({"id": 3, "type": "ShaderNodeOutputMaterial"}),
            ],
            vec![
                json!({"from": 2, "out": "Color", "to": 1, "input": "Base Color"}),
                json!({"from": 1, "out": "BSDF", "to": 3, "input": "Surface"}),
            ],
        );
        let mut scene = bsg::Scene::default();
        let graph = compile(&raw, &images, &mut scene).unwrap();
        let image_node = graph
            .nodes
            .values()
            .find(|node| node.ty == "image_texture")
            .unwrap();
        assert_eq!(
            image_node.params["colorspace"],
            Value::Enum("Non-Color".to_owned())
        );
        assert_eq!(
            image_node.params["alpha_type"],
            Value::Enum("auto".to_owned())
        );
        assert!(matches!(
            image_node.params.get("filename"),
            Some(Value::Asset(_))
        ));
        graph.encode().unwrap();
        scene.materials.insert([7; 16], graph);
        scene.build().unwrap();
    }

    #[test]
    fn unsupported_image_options_and_missing_image_fail_cleanly() {
        let raw = output_tree(
            vec![
                json!({"id": 1, "type": "ShaderNodeBsdfPrincipled"}),
                json!({
                    "id": 2,
                    "type": "ShaderNodeTexImage",
                    "image": "atlas",
                    "props": {"projection": "BOX"}
                }),
                json!({"id": 3, "type": "ShaderNodeOutputMaterial"}),
            ],
            vec![
                json!({"from": 2, "out": "Color", "to": 1, "input": "Base Color"}),
                json!({"from": 1, "out": "BSDF", "to": 3, "input": "Surface"}),
            ],
        );
        let mut scene = bsg::Scene::default();
        let error = compile(&raw, &json!([]), &mut scene).unwrap_err();
        assert!(is_fallback(&error));

        let missing = output_tree(
            vec![
                json!({"id": 1, "type": "ShaderNodeBsdfPrincipled"}),
                json!({
                    "id": 2,
                    "type": "ShaderNodeTexImage",
                    "image": "missing"
                }),
                json!({"id": 3, "type": "ShaderNodeOutputMaterial"}),
            ],
            vec![
                json!({"from": 2, "out": "Color", "to": 1, "input": "Base Color"}),
                json!({"from": 1, "out": "BSDF", "to": 3, "input": "Surface"}),
            ],
        );
        let mut scene = bsg::Scene::default();
        assert!(compile(&missing, &json!([]), &mut scene).is_err());
    }

    #[test]
    fn all_unrepresentable_requested_nodes_fall_back() {
        let unsupported = [
            "ShaderNodeMixShader",
            "ShaderNodeTexCoord",
            "ShaderNodeMapping",
            "ShaderNodeTexVoronoi",
            "ShaderNodeTexWave",
            "ShaderNodeNormalMap",
            "ShaderNodeMix",
            "ShaderNodeMixRGB",
            "ShaderNodeMath",
            "ShaderNodeVectorMath",
            "ShaderNodeSeparateXYZ",
            "ShaderNodeCombineXYZ",
            "ShaderNodeMapRange",
            "ShaderNodeFresnel",
            "ShaderNodeLayerWeight",
            "ShaderNodeHueSaturation",
            "ShaderNodeBrightContrast",
            "ShaderNodeAmbientOcclusion",
        ];
        for node_type in unsupported {
            let raw = output_tree(
                vec![
                    json!({"id": 1, "type": node_type}),
                    json!({"id": 2, "type": "ShaderNodeOutputMaterial"}),
                ],
                vec![json!({"from": 1, "out": "Color", "to": 2, "input": "Surface"})],
            );
            let mut scene = bsg::Scene::default();
            let error = compile(&raw, &json!([]), &mut scene).unwrap_err();
            assert!(
                is_fallback(&error),
                "{node_type} should require fallback, got {error}"
            );
        }
    }

    #[test]
    fn unsupported_socket_options_request_fallback() {
        let cases = [
            (
                output_tree(
                    vec![
                        json!({
                            "id": 1,
                            "type": "ShaderNodeBsdfPrincipled",
                            "inputs": [{"name": "Diffuse Roughness", "value": 0.5}]
                        }),
                        json!({"id": 2, "type": "ShaderNodeOutputMaterial"}),
                    ],
                    vec![json!({"from": 1, "out": "BSDF", "to": 2, "input": "Surface"})],
                ),
                true,
            ),
            (
                output_tree(
                    vec![
                        json!({
                            "id": 1,
                            "type": "ShaderNodeBsdfPrincipled",
                            "inputs": [{"name": "Base Color", "value": [0.2, 0.3, 0.4, 1.0]}]
                        }),
                        json!({"id": 2, "type": "ShaderNodeOutputMaterial"}),
                    ],
                    vec![json!({"from": 1, "out": "BSDF", "to": 2, "input": "Surface"})],
                ),
                false,
            ),
            (
                output_tree(
                    vec![
                        json!({
                            "id": 1,
                            "type": "ShaderNodeTexNoise",
                            "inputs": [{"name": "Distortion", "value": 0.25}]
                        }),
                        json!({"id": 2, "type": "ShaderNodeOutputMaterial"}),
                    ],
                    vec![json!({"from": 1, "out": "Color", "to": 2, "input": "Surface"})],
                ),
                true,
            ),
            (
                output_tree(
                    vec![
                        json!({
                            "id": 1,
                            "type": "ShaderNodeBump",
                            "props": {"invert": true}
                        }),
                        json!({"id": 2, "type": "ShaderNodeOutputMaterial"}),
                    ],
                    vec![json!({"from": 1, "out": "Normal", "to": 2, "input": "Surface"})],
                ),
                true,
            ),
            (
                output_tree(
                    vec![
                        json!({
                            "id": 1,
                            "type": "ShaderNodeValToRGB",
                            "ramp": {
                                "interpolation": "CONSTANT",
                                "elements": [
                                    {"position": 0.0, "color": [0.0, 0.0, 0.0, 1.0]},
                                    {"position": 1.0, "color": [1.0, 1.0, 1.0, 1.0]}
                                ]
                            }
                        }),
                        json!({"id": 2, "type": "ShaderNodeOutputMaterial"}),
                    ],
                    vec![json!({"from": 1, "out": "Color", "to": 2, "input": "Surface"})],
                ),
                true,
            ),
        ];
        for (raw, should_fail) in cases {
            let mut scene = bsg::Scene::default();
            let result = compile(&raw, &json!([]), &mut scene);
            if should_fail {
                let error = result.unwrap_err();
                assert!(is_fallback(&error), "expected fallback, got {error}");
            } else {
                let graph = result.unwrap();
                graph.encode().unwrap();
            }
        }
    }

    #[test]
    fn empty_and_cyclic_graphs_fail() {
        let mut scene = bsg::Scene::default();
        assert!(compile(&json!({"nodes": []}), &json!([]), &mut scene).is_err());

        let cycle = output_tree(
            vec![
                json!({"id": 1, "type": "ShaderNodeTexNoise"}),
                json!({"id": 2, "type": "ShaderNodeBump"}),
                json!({"id": 3, "type": "ShaderNodeOutputMaterial"}),
            ],
            vec![
                json!({"from": 2, "out": "Normal", "to": 1, "input": "Vector"}),
                json!({"from": 1, "out": "Fac", "to": 2, "input": "Height"}),
                json!({"from": 2, "out": "Normal", "to": 3, "input": "Surface"}),
            ],
        );
        let mut scene = bsg::Scene::default();
        let error = compile(&cycle, &json!([]), &mut scene).unwrap_err();
        assert!(is_fallback(&error));
    }
}
