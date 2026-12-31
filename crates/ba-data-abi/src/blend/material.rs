//! Typed material and shader node tree views over SDNA data.

use std::collections::HashSet;

use super::core::decode_err;
use super::{Blend, Error, Result, Value};
use crate::wire::{R, W};

const OP_SET_BASE_COLOR: u32 = 0x020A;
const OP_MATERIALS: u32 = 0x0220;
const OP_NODE_TREES: u32 = 0x0221;
const OP_MATERIAL_FROM_VALUE: u32 = 0x0222;
const OP_NODE_TREE_FROM_VALUE: u32 = 0x0223;

/// Boolean socket type code.
pub const SOCK_BOOLEAN: i32 = 4;
/// Color socket type code.
pub const SOCK_RGBA: i32 = 2;
/// Float socket type code.
pub const SOCK_FLOAT: i32 = 0;
/// Vector socket type code.
pub const SOCK_VECTOR: i32 = 1;

fn call_ok(blend: &Blend<'_>, op: u32, input: &[u8]) -> Result<Vec<u8>> {
    let (rc, out) = blend.call(op, input);
    if rc == 0 {
        Ok(out)
    } else {
        Err(decode_err(rc, &out))
    }
}

fn decode<T>(
    out: &[u8],
    f: impl FnOnce(&mut R<'_>) -> std::result::Result<T, String>,
) -> Result<T> {
    let mut r = R::new(out);
    f(&mut r).map_err(Error::Invalid)
}

/// The default value stored in a node input socket.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum SocketValue {
    /// No value block is present for this socket.
    #[default]
    None,
    /// A single-precision float.
    Float(f32),
    /// A vector, padded to four components as in Blender's socket storage.
    Vector([f32; 4]),
    /// An RGBA color.
    Color([f32; 4]),
    /// A signed integer.
    Int(i32),
    /// A boolean.
    Bool(bool),
    /// A string (image paths, attribute names, and similar).
    String(String),
    /// An image ID pointer.
    Image(u64),
    /// An object ID pointer.
    Object(u64),
    /// A material ID pointer.
    Material(u64),
    /// A texture ID pointer.
    Texture(u64),
    /// A menu enum value.
    Menu(i32),
}

impl SocketValue {
    /// Returns the scalar float value, if this is a float.
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::Float(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns the four-component color or vector value.
    pub fn as_color(&self) -> Option<[f32; 4]> {
        match self {
            Self::Color(v) | Self::Vector(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns the first three components as a vector.
    pub fn as_vector(&self) -> Option<[f32; 3]> {
        self.as_color().map(|v| [v[0], v[1], v[2]])
    }

    /// Returns the integer value for integer, menu, boolean or float sockets.
    pub fn as_int(&self) -> Option<i64> {
        match self {
            Self::Int(v) | Self::Menu(v) => Some(i64::from(*v)),
            Self::Bool(v) => Some(i64::from(*v)),
            Self::Float(v) => Some(*v as i64),
            _ => None,
        }
    }

    /// Returns the string value.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(v) => Some(v),
            _ => None,
        }
    }
}

/// An input or output socket on a shader node.
#[derive(Debug, Clone)]
pub struct Socket {
    /// Block address of the `bNodeSocket`.
    pub old: u64,
    /// Blender's stable socket identifier (for example `A_Color`).
    pub identifier: String,
    /// UI name (for example `A`).
    pub name: String,
    /// Socket type idname (for example `NodeSocketColor`).
    pub idname: String,
    /// Raw `eNodeSocketDatatype` code.
    pub type_code: i32,
    /// Raw `eNodeSocketFlag` bits.
    pub flag: i32,
    /// Raw `eNodeSocketInOut` bits.
    pub in_out: i32,
    /// Whether this is an input socket.
    pub is_input: bool,
    /// Whether this is an output socket.
    pub is_output: bool,
    /// Whether a link is attached to this socket.
    pub linked: bool,
    /// Default value used when the socket is unlinked.
    pub default: SocketValue,
}

fn socket_type_name(code: i32) -> &'static str {
    match code {
        0 => "FLOAT",
        1 => "VECTOR",
        2 => "RGBA",
        3 => "SHADER",
        4 => "BOOLEAN",
        6 => "INT",
        7 => "STRING",
        8 => "OBJECT",
        9 => "IMAGE",
        10 => "GEOMETRY",
        11 => "COLLECTION",
        12 => "TEXTURE",
        13 => "MATERIAL",
        14 => "ROTATION",
        15 => "MENU",
        16 => "MATRIX",
        17 => "BUNDLE",
        18 => "CLOSURE",
        _ => "CUSTOM",
    }
}

fn find_socket<'a>(sockets: &'a [Socket], name: &str) -> Option<&'a Socket> {
    sockets
        .iter()
        .find(|s| s.identifier == name)
        .or_else(|| sockets.iter().find(|s| s.name == name))
        .or_else(|| sockets.iter().find(|s| s.idname == name))
}

impl Socket {
    /// Returns the raw SDNA socket type name, such as `FLOAT` or `RGBA`.
    pub fn type_name(&self) -> &'static str {
        socket_type_name(self.type_code)
    }

    /// Returns the stored default value.
    pub fn value(&self) -> &SocketValue {
        &self.default
    }

    /// Returns the stored default value (Blender's usual property name).
    pub fn default_value(&self) -> &SocketValue {
        &self.default
    }

    /// Returns the socket's default as a float, or zero for non-numeric sockets.
    pub fn float(&self) -> f32 {
        match &self.default {
            SocketValue::Float(v) => *v,
            SocketValue::Int(v) => *v as f32,
            SocketValue::Bool(v) => {
                if *v {
                    1.0
                } else {
                    0.0
                }
            }
            SocketValue::Vector(v) | SocketValue::Color(v) => v[0],
            _ => 0.0,
        }
    }

    /// Returns the default as RGBA. A scalar is expanded to opaque grey.
    pub fn color(&self) -> [f32; 4] {
        match &self.default {
            SocketValue::Color(v) | SocketValue::Vector(v) => *v,
            SocketValue::Float(v) => [*v, *v, *v, 1.0],
            _ => [0.0; 4],
        }
    }

    /// Alias for [`Socket::color`].
    pub fn rgba(&self) -> [f32; 4] {
        self.color()
    }

    /// Returns the default as a three-component vector.
    pub fn vector(&self) -> [f32; 3] {
        let c = self.color();
        [c[0], c[1], c[2]]
    }

    /// Returns the default as an integer.
    pub fn int(&self) -> i64 {
        self.default.as_int().unwrap_or(0)
    }

    /// Returns the default as a boolean.
    pub fn bool_value(&self) -> bool {
        match &self.default {
            SocketValue::Bool(v) => *v,
            SocketValue::Int(v) | SocketValue::Menu(v) => *v != 0,
            SocketValue::Float(v) => *v != 0.0,
            _ => false,
        }
    }

    /// Returns the default string value, or an empty string.
    pub fn string(&self) -> &str {
        self.default.as_str().unwrap_or_default()
    }

    /// Whether a link is attached to this socket.
    pub fn is_linked(&self) -> bool {
        self.linked
    }
}

/// A link between an output socket and an input socket.
#[derive(Debug, Clone)]
pub struct Link {
    /// Block address of the `bNodeLink`.
    pub old: u64,
    /// Source node block address.
    pub from_node: u64,
    /// Destination node block address.
    pub to_node: u64,
    /// Source socket block address.
    pub from_socket: u64,
    /// Destination socket block address.
    pub to_socket: u64,
    /// Source node name.
    pub from_node_name: String,
    /// Destination node name.
    pub to_node_name: String,
    /// Source socket UI name.
    pub from_socket_name: String,
    /// Destination socket UI name.
    pub to_socket_name: String,
    /// Source socket stable identifier.
    pub from_socket_identifier: String,
    /// Destination socket stable identifier.
    pub to_socket_identifier: String,
    /// Raw `eNodeLink_Flag` bits.
    pub flag: i32,
    /// Ordering index for multi-input sockets.
    pub multi_input_index: i32,
    /// Whether the link is muted.
    pub muted: bool,
}

/// One stop in a color ramp.
#[derive(Debug, Clone, PartialEq)]
pub struct RampStop {
    /// Position along the ramp, normally in `0.0..=1.0`.
    pub position: f32,
    /// Alias of [`RampStop::position`], matching Blender's `pos` member.
    pub pos: f32,
    /// Stop color, RGBA.
    pub color: [f32; 4],
}

impl RampStop {
    /// Returns the stop's position.
    pub fn pos(&self) -> f32 {
        self.pos
    }

    /// Returns the stop's RGBA color.
    pub fn rgba(&self) -> [f32; 4] {
        self.color
    }
}

/// Typed ColorRamp (`ShaderNodeValToRGB`) storage.
#[derive(Debug, Clone, PartialEq)]
pub struct ColorRamp {
    /// Node block address.
    pub old: u64,
    /// Node name.
    pub name: String,
    /// Storage (`ColorBand`) block address, if present.
    pub storage_old: u64,
    /// Interpolation mode: 0 linear, 1 ease, 2 B-spline, 3 cardinal, 4 constant.
    pub interpolation: u8,
    /// Hue interpolation mode: 0 near, 1 far, 2 clockwise, 3 counter-clockwise.
    pub hue_interpolation: u8,
    /// Color blend mode: 0 RGB, 1 HSV, 2 HSL.
    pub color_mode: u8,
    /// Active stop index.
    pub active: usize,
    /// Ramp stops in storage order.
    pub stops: Vec<RampStop>,
}

impl ColorRamp {
    /// Human-readable interpolation mode name.
    pub fn interpolation_name(&self) -> &'static str {
        match self.interpolation {
            0 => "Linear",
            1 => "Ease",
            2 => "B-Spline",
            3 => "Cardinal",
            4 => "Constant",
            _ => "Unknown",
        }
    }

    /// Human-readable color mode name.
    pub fn color_mode_name(&self) -> &'static str {
        match self.color_mode {
            0 => "RGB",
            1 => "HSV",
            2 => "HSL",
            _ => "Unknown",
        }
    }
}

/// Typed Principled BSDF inputs.
#[derive(Debug, Clone)]
pub struct PrincipledBsdf {
    pub old: u64,
    pub name: String,
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub ior: f32,
    pub alpha: f32,
    pub normal: [f32; 3],
    pub weight: f32,
    pub diffuse_roughness: f32,
    pub subsurface_weight: f32,
    pub subsurface_radius: [f32; 3],
    pub subsurface_scale: f32,
    pub subsurface_ior: f32,
    pub subsurface_anisotropy: f32,
    pub specular_ior_level: f32,
    pub specular_tint: [f32; 4],
    pub anisotropic: f32,
    pub anisotropic_rotation: f32,
    pub tangent: [f32; 3],
    pub transmission_weight: f32,
    pub transmission_dispersion: f32,
    pub transmission_dispersion_scale: f32,
    pub transmission_dispersion_abbe_number: f32,
    pub coat_weight: f32,
    pub coat_roughness: f32,
    pub coat_ior: f32,
    pub coat_tint: [f32; 4],
    pub coat_normal: [f32; 3],
    pub sheen_weight: f32,
    pub sheen_roughness: f32,
    pub sheen_tint: [f32; 4],
    pub emission_color: [f32; 4],
    pub emission_strength: f32,
    pub thin_wall: bool,
    pub thin_film_thickness: f32,
    pub thin_film_ior: f32,
    pub inputs: Vec<Socket>,
}

impl PrincipledBsdf {
    /// Looks up an input socket by identifier or UI name.
    pub fn input(&self, name: &str) -> Option<&Socket> {
        find_socket(&self.inputs, name)
    }

    /// Returns emission color multiplied by emission strength.
    pub fn emission(&self) -> [f32; 4] {
        let s = self.emission_strength;
        [
            self.emission_color[0] * s,
            self.emission_color[1] * s,
            self.emission_color[2] * s,
            self.emission_color[3] * s,
        ]
    }
}

/// Typed Noise Texture node (`ShaderNodeTexNoise`).
#[derive(Debug, Clone)]
pub struct Noise {
    pub old: u64,
    pub name: String,
    pub dimensions: i32,
    pub noise_type: u8,
    pub normalize: bool,
    pub vector: [f32; 3],
    pub scale: f32,
    pub detail: f32,
    pub roughness: f32,
    pub lacunarity: f32,
    pub offset: f32,
    pub gain: f32,
    pub distortion: f32,
}

/// Typed Wave Texture node (`ShaderNodeTexWave`).
#[derive(Debug, Clone)]
pub struct Wave {
    pub old: u64,
    pub name: String,
    pub wave_type: i32,
    pub bands_direction: i32,
    pub rings_direction: i32,
    pub wave_profile: i32,
    pub scale: f32,
    pub distortion: f32,
    pub detail: f32,
    pub detail_scale: f32,
    pub detail_roughness: f32,
    pub phase_offset: f32,
}

/// Typed Image Texture node (`ShaderNodeTexImage`).
#[derive(Debug, Clone)]
pub struct ImageTexture {
    pub old: u64,
    pub name: String,
    pub image_name: Option<String>,
    pub image: Option<String>,
    pub image_old: u64,
    pub projection: i32,
    pub interpolation: i32,
    pub extension: i32,
    pub projection_blend: f32,
    pub color_space: i32,
}

/// Typed Bump node (`ShaderNodeBump`).
#[derive(Debug, Clone)]
pub struct Bump {
    pub old: u64,
    pub name: String,
    pub invert: bool,
    pub strength: f32,
    pub distance: f32,
    pub filter_width: f32,
    pub height: f32,
    pub normal: [f32; 3],
}

/// Typed Mix node (`ShaderNodeMix` and legacy `ShaderNodeMixRGB`).
#[derive(Debug, Clone)]
pub struct Mix {
    pub old: u64,
    pub name: String,
    pub data_type: i32,
    pub factor_mode: i32,
    pub clamp_factor: bool,
    pub clamp_result: bool,
    pub blend_type: i32,
    pub factor: f32,
    pub factor_vector: [f32; 3],
    pub a_float: f32,
    pub b_float: f32,
    pub a_vector: [f32; 3],
    pub b_vector: [f32; 3],
    pub a_color: [f32; 4],
    pub b_color: [f32; 4],
}

impl Mix {
    /// Returns the scalar factor.
    pub fn fac(&self) -> f32 {
        self.factor
    }
}

/// Typed Mapping node (`ShaderNodeMapping`).
#[derive(Debug, Clone)]
pub struct Mapping {
    pub old: u64,
    pub name: String,
    pub mapping_type: i32,
    pub vector: [f32; 3],
    pub location: [f32; 3],
    pub rotation: [f32; 3],
    pub scale: [f32; 3],
}

impl Mapping {
    /// Alias for [`Mapping::mapping_type`].
    pub fn vector_type(&self) -> i32 {
        self.mapping_type
    }
}

/// Typed Texture Coordinate node (`ShaderNodeTexCoord`).
#[derive(Debug, Clone)]
pub struct TexCoord {
    pub old: u64,
    pub name: String,
    pub object: Option<u64>,
    pub object_name: Option<String>,
    pub from_instancer: bool,
}

/// A shader node with generic sockets and typed storage for common nodes.
#[derive(Debug, Clone)]
pub struct Node {
    pub old: u64,
    pub name: String,
    pub idname: String,
    pub label: String,
    pub node_type: i16,
    pub identifier: i32,
    pub flag: i32,
    pub location: [f32; 2],
    pub width: f32,
    pub height: f32,
    pub custom1: i16,
    pub custom2: i16,
    pub custom3: f32,
    pub custom4: f32,
    pub id: u64,
    pub inputs: Vec<Socket>,
    pub outputs: Vec<Socket>,
    pub principled: Option<Box<PrincipledBsdf>>,
    pub noise: Option<Box<Noise>>,
    pub wave: Option<Box<Wave>>,
    pub image: Option<Box<ImageTexture>>,
    pub color_ramp: Option<Box<ColorRamp>>,
    pub bump: Option<Box<Bump>>,
    pub mix: Option<Box<Mix>>,
    pub mapping: Option<Box<Mapping>>,
    pub tex_coord: Option<Box<TexCoord>>,
}

impl Node {
    /// Finds an input socket by stable identifier or UI name.
    pub fn input(&self, name: &str) -> Option<&Socket> {
        find_socket(&self.inputs, name)
    }

    /// Finds an output socket by stable identifier or UI name.
    pub fn output(&self, name: &str) -> Option<&Socket> {
        find_socket(&self.outputs, name)
    }

    /// Finds an input or output socket by name.
    pub fn socket(&self, name: &str) -> Option<&Socket> {
        self.input(name).or_else(|| self.output(name))
    }

    /// Returns the node's legacy type code.
    pub fn legacy_type(&self) -> i16 {
        self.node_type
    }

    /// Returns the display label when set, otherwise the node name.
    pub fn label_or_name(&self) -> &str {
        if self.label.is_empty() {
            &self.name
        } else {
            &self.label
        }
    }

    /// Returns typed Principled BSDF data, if present.
    pub fn principled(&self) -> Option<&PrincipledBsdf> {
        self.principled.as_deref()
    }

    /// Returns typed Noise Texture data, if present.
    pub fn noise(&self) -> Option<&Noise> {
        self.noise.as_deref()
    }

    /// Returns typed Wave Texture data, if present.
    pub fn wave(&self) -> Option<&Wave> {
        self.wave.as_deref()
    }

    /// Returns typed Image Texture data, if present.
    pub fn image(&self) -> Option<&ImageTexture> {
        self.image.as_deref()
    }

    /// Returns typed ColorRamp data, if present.
    pub fn color_ramp(&self) -> Option<&ColorRamp> {
        self.color_ramp.as_deref()
    }

    /// Alias for [`Node::color_ramp`].
    pub fn ramp(&self) -> Option<&ColorRamp> {
        self.color_ramp.as_deref()
    }

    /// Returns typed Bump data, if present.
    pub fn bump(&self) -> Option<&Bump> {
        self.bump.as_deref()
    }

    /// Returns typed Mix data, if present.
    pub fn mix(&self) -> Option<&Mix> {
        self.mix.as_deref()
    }

    /// Returns typed Mapping data, if present.
    pub fn mapping(&self) -> Option<&Mapping> {
        self.mapping.as_deref()
    }

    /// Returns typed Texture Coordinate data, if present.
    pub fn tex_coord(&self) -> Option<&TexCoord> {
        self.tex_coord.as_deref()
    }

    /// Returns the ColorRamp stops, if this is a ColorRamp node.
    pub fn stops(&self) -> Option<&[RampStop]> {
        self.color_ramp.as_deref().map(|r| r.stops.as_slice())
    }
}

/// A shader/material node tree (including embedded trees owned by materials).
#[derive(Debug, Clone)]
pub struct NodeTree {
    pub old: u64,
    pub name: String,
    pub idname: String,
    pub description: String,
    pub tree_type: i32,
    pub owner_id: u64,
    pub nodes: Vec<Node>,
    pub links: Vec<Link>,
}

impl NodeTree {
    /// Finds a node by name (also checking custom labels).
    pub fn node(&self, name: &str) -> Option<&Node> {
        self.nodes
            .iter()
            .find(|n| n.name == name || n.label == name)
            .or_else(|| self.nodes.iter().find(|n| n.name == name))
    }

    /// Finds the first node with the given type idname.
    pub fn node_by_idname(&self, idname: &str) -> Option<&Node> {
        self.nodes.iter().find(|n| n.idname == idname)
    }

    /// Iterates over all nodes with the given type idname.
    pub fn nodes_of<'a>(&'a self, idname: &'a str) -> impl Iterator<Item = &'a Node> + 'a {
        self.nodes.iter().filter(move |n| n.idname == idname)
    }

    /// Returns the Principled BSDF node, if any.
    pub fn principled(&self) -> Option<&Node> {
        let outputs: HashSet<_> = self
            .nodes_of("ShaderNodeOutputMaterial")
            .map(|n| n.old)
            .collect();
        let connected: HashSet<_> = self
            .links
            .iter()
            .filter(|link| outputs.contains(&link.to_node))
            .map(|link| link.from_node)
            .collect();
        let mut candidates = self
            .nodes_of("ShaderNodeBsdfPrincipled")
            .filter(|node| node.input("Base Color").is_some());
        candidates
            .find(|node| connected.contains(&node.old))
            .or_else(|| self.node_by_idname("ShaderNodeBsdfPrincipled"))
    }

    /// Returns the typed Principled BSDF inputs, if any.
    pub fn principled_bsdf(&self) -> Option<&PrincipledBsdf> {
        self.principled().and_then(Node::principled)
    }

    /// Alias for [`NodeTree::principled_bsdf`].
    pub fn bsdf(&self) -> Option<&PrincipledBsdf> {
        self.principled_bsdf()
    }

    /// Returns the Material Output node, if any.
    pub fn output(&self) -> Option<&Node> {
        self.node_by_idname("ShaderNodeOutputMaterial")
    }

    /// Looks up an input socket default by node name and socket name.
    pub fn input(&self, node: &str, socket: &str) -> Option<&Socket> {
        self.node(node)?.input(socket)
    }

    /// Returns a linked output socket by node and socket name.
    pub fn output_socket(&self, node: &str, socket: &str) -> Option<&Socket> {
        self.node(node)?.output(socket)
    }

    /// Reads a typed node tree view from a `bNodeTree` value.
    pub fn from_value(value: Value<'_>) -> Self {
        let blend = value.file();
        let mut w = W::new();
        w.u64(blend.handle());
        value.write_ref(&mut w);
        match call_ok(blend, OP_NODE_TREE_FROM_VALUE, &w.buf) {
            Ok(out) => decode(&out, read_node_tree).unwrap_or_else(|_| Self::empty()),
            Err(_) => Self::empty(),
        }
    }

    fn empty() -> Self {
        Self {
            old: 0,
            name: String::new(),
            idname: String::new(),
            description: String::new(),
            tree_type: 0,
            owner_id: 0,
            nodes: Vec::new(),
            links: Vec::new(),
        }
    }
}

/// A typed material ID.
#[derive(Debug, Clone)]
pub struct Material {
    pub old: u64,
    pub name: String,
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub use_nodes: bool,
    pub node_tree: Option<NodeTree>,
}

impl Material {
    fn empty(old: u64) -> Self {
        Self {
            old,
            name: String::new(),
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: 0.0,
            base_color: [0.0; 4],
            metallic: 0.0,
            roughness: 0.0,
            use_nodes: false,
            node_tree: None,
        }
    }

    /// Reads a typed material view from a `Material` value.
    pub fn from_value(value: Value<'_>) -> Self {
        let blend = value.file();
        let mut w = W::new();
        w.u64(blend.handle());
        value.write_ref(&mut w);
        match call_ok(blend, OP_MATERIAL_FROM_VALUE, &w.buf) {
            Ok(out) => decode(&out, read_material).unwrap_or_else(|_| Self::empty(value.old())),
            Err(_) => Self::empty(value.old()),
        }
    }

    /// Returns the embedded node tree, if present.
    pub fn node_tree(&self) -> Option<&NodeTree> {
        self.node_tree.as_ref()
    }

    /// Alias for [`Material::node_tree`] using the SDNA field name.
    pub fn nodetree(&self) -> Option<&NodeTree> {
        self.node_tree.as_ref()
    }

    /// Returns the typed Principled BSDF inputs, if present.
    pub fn bsdf(&self) -> Option<&PrincipledBsdf> {
        self.node_tree.as_ref().and_then(NodeTree::bsdf)
    }

    /// Alias for [`Material::bsdf`].
    pub fn principled(&self) -> Option<&PrincipledBsdf> {
        self.node_tree.as_ref().and_then(NodeTree::bsdf)
    }

    /// Returns the RGBA base color stored on the material.
    pub fn base_color(&self) -> [f32; 4] {
        self.base_color
    }
}

fn read_socket_value(r: &mut R<'_>) -> std::result::Result<SocketValue, String> {
    Ok(match r.u8()? {
        0 => SocketValue::None,
        1 => SocketValue::Float(r.f32()?),
        2 => SocketValue::Vector(r.f32_4()?),
        3 => SocketValue::Color(r.f32_4()?),
        4 => SocketValue::Int(r.i32()?),
        5 => SocketValue::Bool(r.bool()?),
        6 => SocketValue::String(r.str()?),
        7 => SocketValue::Image(r.u64()?),
        8 => SocketValue::Object(r.u64()?),
        9 => SocketValue::Material(r.u64()?),
        10 => SocketValue::Texture(r.u64()?),
        11 => SocketValue::Menu(r.i32()?),
        _ => return Err("invalid socket value tag".to_owned()),
    })
}

fn read_socket(r: &mut R<'_>) -> std::result::Result<Socket, String> {
    Ok(Socket {
        old: r.u64()?,
        identifier: r.str()?,
        name: r.str()?,
        idname: r.str()?,
        type_code: r.i32()?,
        flag: r.i32()?,
        in_out: r.i32()?,
        is_input: r.bool()?,
        is_output: r.bool()?,
        linked: r.bool()?,
        default: read_socket_value(r)?,
    })
}

fn read_link(r: &mut R<'_>) -> std::result::Result<Link, String> {
    Ok(Link {
        old: r.u64()?,
        from_node: r.u64()?,
        to_node: r.u64()?,
        from_socket: r.u64()?,
        to_socket: r.u64()?,
        from_node_name: r.str()?,
        to_node_name: r.str()?,
        from_socket_name: r.str()?,
        to_socket_name: r.str()?,
        from_socket_identifier: r.str()?,
        to_socket_identifier: r.str()?,
        flag: r.i32()?,
        multi_input_index: r.i32()?,
        muted: r.bool()?,
    })
}

fn read_ramp_stop(r: &mut R<'_>) -> std::result::Result<RampStop, String> {
    Ok(RampStop {
        position: r.f32()?,
        pos: r.f32()?,
        color: r.f32_4()?,
    })
}

pub(crate) fn read_color_ramp(r: &mut R<'_>) -> std::result::Result<ColorRamp, String> {
    let old = r.u64()?;
    let name = r.str()?;
    let storage_old = r.u64()?;
    let interpolation = r.u8()?;
    let hue_interpolation = r.u8()?;
    let color_mode = r.u8()?;
    let active = r.usize()?;
    let n = r.count(1)?;
    let mut stops = Vec::with_capacity(n);
    for _ in 0..n {
        stops.push(read_ramp_stop(r)?);
    }
    Ok(ColorRamp {
        old,
        name,
        storage_old,
        interpolation,
        hue_interpolation,
        color_mode,
        active,
        stops,
    })
}

fn read_principled(r: &mut R<'_>) -> std::result::Result<PrincipledBsdf, String> {
    let old = r.u64()?;
    let name = r.str()?;
    let base_color = r.f32_4()?;
    let metallic = r.f32()?;
    let roughness = r.f32()?;
    let ior = r.f32()?;
    let alpha = r.f32()?;
    let normal = r.f32_3()?;
    let weight = r.f32()?;
    let diffuse_roughness = r.f32()?;
    let subsurface_weight = r.f32()?;
    let subsurface_radius = r.f32_3()?;
    let subsurface_scale = r.f32()?;
    let subsurface_ior = r.f32()?;
    let subsurface_anisotropy = r.f32()?;
    let specular_ior_level = r.f32()?;
    let specular_tint = r.f32_4()?;
    let anisotropic = r.f32()?;
    let anisotropic_rotation = r.f32()?;
    let tangent = r.f32_3()?;
    let transmission_weight = r.f32()?;
    let transmission_dispersion = r.f32()?;
    let transmission_dispersion_scale = r.f32()?;
    let transmission_dispersion_abbe_number = r.f32()?;
    let coat_weight = r.f32()?;
    let coat_roughness = r.f32()?;
    let coat_ior = r.f32()?;
    let coat_tint = r.f32_4()?;
    let coat_normal = r.f32_3()?;
    let sheen_weight = r.f32()?;
    let sheen_roughness = r.f32()?;
    let sheen_tint = r.f32_4()?;
    let emission_color = r.f32_4()?;
    let emission_strength = r.f32()?;
    let thin_wall = r.bool()?;
    let thin_film_thickness = r.f32()?;
    let thin_film_ior = r.f32()?;
    let n = r.count(1)?;
    let mut inputs = Vec::with_capacity(n);
    for _ in 0..n {
        inputs.push(read_socket(r)?);
    }
    Ok(PrincipledBsdf {
        old,
        name,
        base_color,
        metallic,
        roughness,
        ior,
        alpha,
        normal,
        weight,
        diffuse_roughness,
        subsurface_weight,
        subsurface_radius,
        subsurface_scale,
        subsurface_ior,
        subsurface_anisotropy,
        specular_ior_level,
        specular_tint,
        anisotropic,
        anisotropic_rotation,
        tangent,
        transmission_weight,
        transmission_dispersion,
        transmission_dispersion_scale,
        transmission_dispersion_abbe_number,
        coat_weight,
        coat_roughness,
        coat_ior,
        coat_tint,
        coat_normal,
        sheen_weight,
        sheen_roughness,
        sheen_tint,
        emission_color,
        emission_strength,
        thin_wall,
        thin_film_thickness,
        thin_film_ior,
        inputs,
    })
}

fn read_noise(r: &mut R<'_>) -> std::result::Result<Noise, String> {
    Ok(Noise {
        old: r.u64()?,
        name: r.str()?,
        dimensions: r.i32()?,
        noise_type: r.u8()?,
        normalize: r.bool()?,
        vector: r.f32_3()?,
        scale: r.f32()?,
        detail: r.f32()?,
        roughness: r.f32()?,
        lacunarity: r.f32()?,
        offset: r.f32()?,
        gain: r.f32()?,
        distortion: r.f32()?,
    })
}

fn read_wave(r: &mut R<'_>) -> std::result::Result<Wave, String> {
    Ok(Wave {
        old: r.u64()?,
        name: r.str()?,
        wave_type: r.i32()?,
        bands_direction: r.i32()?,
        rings_direction: r.i32()?,
        wave_profile: r.i32()?,
        scale: r.f32()?,
        distortion: r.f32()?,
        detail: r.f32()?,
        detail_scale: r.f32()?,
        detail_roughness: r.f32()?,
        phase_offset: r.f32()?,
    })
}

fn read_image_texture(r: &mut R<'_>) -> std::result::Result<ImageTexture, String> {
    Ok(ImageTexture {
        old: r.u64()?,
        name: r.str()?,
        image_name: r.opt_str()?,
        image: r.opt_str()?,
        image_old: r.u64()?,
        projection: r.i32()?,
        interpolation: r.i32()?,
        extension: r.i32()?,
        projection_blend: r.f32()?,
        color_space: r.i32()?,
    })
}

fn read_bump(r: &mut R<'_>) -> std::result::Result<Bump, String> {
    Ok(Bump {
        old: r.u64()?,
        name: r.str()?,
        invert: r.bool()?,
        strength: r.f32()?,
        distance: r.f32()?,
        filter_width: r.f32()?,
        height: r.f32()?,
        normal: r.f32_3()?,
    })
}

fn read_mix(r: &mut R<'_>) -> std::result::Result<Mix, String> {
    Ok(Mix {
        old: r.u64()?,
        name: r.str()?,
        data_type: r.i32()?,
        factor_mode: r.i32()?,
        clamp_factor: r.bool()?,
        clamp_result: r.bool()?,
        blend_type: r.i32()?,
        factor: r.f32()?,
        factor_vector: r.f32_3()?,
        a_float: r.f32()?,
        b_float: r.f32()?,
        a_vector: r.f32_3()?,
        b_vector: r.f32_3()?,
        a_color: r.f32_4()?,
        b_color: r.f32_4()?,
    })
}

fn read_mapping(r: &mut R<'_>) -> std::result::Result<Mapping, String> {
    Ok(Mapping {
        old: r.u64()?,
        name: r.str()?,
        mapping_type: r.i32()?,
        vector: r.f32_3()?,
        location: r.f32_3()?,
        rotation: r.f32_3()?,
        scale: r.f32_3()?,
    })
}

fn read_tex_coord(r: &mut R<'_>) -> std::result::Result<TexCoord, String> {
    Ok(TexCoord {
        old: r.u64()?,
        name: r.str()?,
        object: r.opt_u64()?,
        object_name: r.opt_str()?,
        from_instancer: r.bool()?,
    })
}

fn read_boxed<T>(
    r: &mut R<'_>,
    f: fn(&mut R<'_>) -> std::result::Result<T, String>,
) -> std::result::Result<Option<Box<T>>, String> {
    if r.bool()? {
        Ok(Some(Box::new(f(r)?)))
    } else {
        Ok(None)
    }
}

fn read_node(r: &mut R<'_>) -> std::result::Result<Node, String> {
    let old = r.u64()?;
    let name = r.str()?;
    let idname = r.str()?;
    let label = r.str()?;
    let node_type = r.i16()?;
    let identifier = r.i32()?;
    let flag = r.i32()?;
    let location = r.f32_2()?;
    let width = r.f32()?;
    let height = r.f32()?;
    let custom1 = r.i16()?;
    let custom2 = r.i16()?;
    let custom3 = r.f32()?;
    let custom4 = r.f32()?;
    let id = r.u64()?;
    let ni = r.count(1)?;
    let mut inputs = Vec::with_capacity(ni);
    for _ in 0..ni {
        inputs.push(read_socket(r)?);
    }
    let no = r.count(1)?;
    let mut outputs = Vec::with_capacity(no);
    for _ in 0..no {
        outputs.push(read_socket(r)?);
    }
    let principled = read_boxed(r, read_principled)?;
    let noise = read_boxed(r, read_noise)?;
    let wave = read_boxed(r, read_wave)?;
    let image = read_boxed(r, read_image_texture)?;
    let color_ramp = read_boxed(r, read_color_ramp)?;
    let bump = read_boxed(r, read_bump)?;
    let mix = read_boxed(r, read_mix)?;
    let mapping = read_boxed(r, read_mapping)?;
    let tex_coord = read_boxed(r, read_tex_coord)?;
    Ok(Node {
        old,
        name,
        idname,
        label,
        node_type,
        identifier,
        flag,
        location,
        width,
        height,
        custom1,
        custom2,
        custom3,
        custom4,
        id,
        inputs,
        outputs,
        principled,
        noise,
        wave,
        image,
        color_ramp,
        bump,
        mix,
        mapping,
        tex_coord,
    })
}

fn read_node_tree(r: &mut R<'_>) -> std::result::Result<NodeTree, String> {
    let old = r.u64()?;
    let name = r.str()?;
    let idname = r.str()?;
    let description = r.str()?;
    let tree_type = r.i32()?;
    let owner_id = r.u64()?;
    let nn = r.count(1)?;
    let mut nodes = Vec::with_capacity(nn);
    for _ in 0..nn {
        nodes.push(read_node(r)?);
    }
    let nl = r.count(1)?;
    let mut links = Vec::with_capacity(nl);
    for _ in 0..nl {
        links.push(read_link(r)?);
    }
    Ok(NodeTree {
        old,
        name,
        idname,
        description,
        tree_type,
        owner_id,
        nodes,
        links,
    })
}

fn read_material(r: &mut R<'_>) -> std::result::Result<Material, String> {
    let old = r.u64()?;
    let name = r.str()?;
    let rr = r.f32()?;
    let g = r.f32()?;
    let b = r.f32()?;
    let a = r.f32()?;
    let base_color = r.f32_4()?;
    let metallic = r.f32()?;
    let roughness = r.f32()?;
    let use_nodes = r.bool()?;
    let node_tree = if r.bool()? {
        Some(read_node_tree(r)?)
    } else {
        None
    };
    Ok(Material {
        old,
        name,
        r: rr,
        g,
        b,
        a,
        base_color,
        metallic,
        roughness,
        use_nodes,
        node_tree,
    })
}

type FieldPatch = (u64, u64, u64, Vec<u8>);

fn read_patches(r: &mut R<'_>) -> std::result::Result<Vec<FieldPatch>, String> {
    let n = r.count(32)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let owner = r.u64()?;
        let old = r.u64()?;
        let offset = r.u64()?;
        let data = r.bytes()?;
        out.push((owner, old, offset, data));
    }
    Ok(out)
}

fn apply_patches(blend: &mut Blend<'_>, patches: &[FieldPatch]) -> Result<()> {
    for (owner, old, offset, data) in patches {
        let off = usize::try_from(*offset)
            .map_err(|_| Error::Invalid("edit outside block".to_owned()))?;
        let dest = blend.data_mut_in(*owner, *old)?;
        let end = off
            .checked_add(data.len())
            .ok_or_else(|| Error::Invalid("edit outside block".to_owned()))?;
        let dst = dest
            .get_mut(off..end)
            .ok_or_else(|| Error::Invalid("edit outside block".to_owned()))?;
        dst.copy_from_slice(data);
    }
    Ok(())
}

impl Blend<'_> {
    /// Iterates over all material IDs (`MA`).
    pub fn materials(&self) -> impl Iterator<Item = Material> + '_ {
        let mut w = W::new();
        w.u64(self.handle());
        let (rc, out) = self.call(OP_MATERIALS, &w.buf);
        let items = if rc == 0 {
            decode(&out, |r| {
                let n = r.count(1)?;
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    out.push(read_material(r)?);
                }
                Ok(out)
            })
            .unwrap_or_default()
        } else {
            Vec::new()
        };
        items.into_iter()
    }

    /// Iterates over all node trees, including embedded material trees.
    pub fn node_trees(&self) -> impl Iterator<Item = NodeTree> + '_ {
        let mut w = W::new();
        w.u64(self.handle());
        let (rc, out) = self.call(OP_NODE_TREES, &w.buf);
        let items = if rc == 0 {
            decode(&out, |r| {
                let n = r.count(1)?;
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    out.push(read_node_tree(r)?);
                }
                Ok(out)
            })
            .unwrap_or_default()
        } else {
            Vec::new()
        };
        items.into_iter()
    }

    /// Sets a material's RGBA base color and its Principled BSDF Base Color.
    pub fn set_base_color(&mut self, old: u64, rgba: [f32; 4]) -> Result<()> {
        let mut w = W::new();
        w.u64(self.handle());
        w.u64(old);
        w.f32_4(rgba);
        let out = call_ok(self, OP_SET_BASE_COLOR, &w.buf)?;
        let patches = decode(&out, read_patches)?;
        apply_patches(self, &patches)
    }
}