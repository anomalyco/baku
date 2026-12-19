//! Typed material and shader node tree views over SDNA data.
//!
//! The readers in this module copy only small typed views out of a [`Blend`];
//! they never follow pointers outside a known block and never trust counts or
//! list links. `Blend::set_base_color` edits the material's legacy RGBA fields
//! and its Principled BSDF Base Color socket default in place.
use crate::{Blend, Error, Result, Value};
use std::collections::HashSet;

const MAX_NODES: usize = 65_536;
const MAX_SOCKETS: usize = 16_384;
const MAX_LINKS: usize = 262_144;

/// Boolean socket type code.
pub const SOCK_BOOLEAN: i32 = 4;
/// Color socket type code.
pub const SOCK_RGBA: i32 = 2;
/// Float socket type code.
pub const SOCK_FLOAT: i32 = 0;
/// Vector socket type code.
pub const SOCK_VECTOR: i32 = 1;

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
#[derive(Debug, Clone)]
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
    /// Node block address.
    pub old: u64,
    /// Node name (normally `Principled BSDF`).
    pub name: String,
    /// Base Color, RGBA.
    pub base_color: [f32; 4],
    /// Metallic factor.
    pub metallic: f32,
    /// Roughness factor.
    pub roughness: f32,
    /// Index of refraction.
    pub ior: f32,
    /// Alpha factor.
    pub alpha: f32,
    /// Normal input vector.
    pub normal: [f32; 3],
    /// Weight input.
    pub weight: f32,
    /// Diffuse roughness.
    pub diffuse_roughness: f32,
    /// Subsurface weight.
    pub subsurface_weight: f32,
    /// Subsurface scattering radius.
    pub subsurface_radius: [f32; 3],
    /// Subsurface scale.
    pub subsurface_scale: f32,
    /// Subsurface IOR.
    pub subsurface_ior: f32,
    /// Subsurface anisotropy.
    pub subsurface_anisotropy: f32,
    /// Specular IOR level.
    pub specular_ior_level: f32,
    /// Specular tint, RGBA.
    pub specular_tint: [f32; 4],
    /// Anisotropic factor.
    pub anisotropic: f32,
    /// Anisotropic rotation.
    pub anisotropic_rotation: f32,
    /// Tangent vector.
    pub tangent: [f32; 3],
    /// Transmission weight.
    pub transmission_weight: f32,
    /// Transmission dispersion.
    pub transmission_dispersion: f32,
    /// Transmission dispersion scale (newer layouts).
    pub transmission_dispersion_scale: f32,
    /// Transmission dispersion Abbe number (newer layouts).
    pub transmission_dispersion_abbe_number: f32,
    /// Coat weight.
    pub coat_weight: f32,
    /// Coat roughness.
    pub coat_roughness: f32,
    /// Coat IOR.
    pub coat_ior: f32,
    /// Coat tint, RGBA.
    pub coat_tint: [f32; 4],
    /// Coat normal vector.
    pub coat_normal: [f32; 3],
    /// Sheen weight.
    pub sheen_weight: f32,
    /// Sheen roughness.
    pub sheen_roughness: f32,
    /// Sheen tint, RGBA.
    pub sheen_tint: [f32; 4],
    /// Emission color, RGBA.
    pub emission_color: [f32; 4],
    /// Emission strength.
    pub emission_strength: f32,
    /// Thin wall flag.
    pub thin_wall: bool,
    /// Thin film thickness.
    pub thin_film_thickness: f32,
    /// Thin film IOR.
    pub thin_film_ior: f32,
    /// All input sockets of the node in file order.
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
    /// Node block address.
    pub old: u64,
    /// Node name.
    pub name: String,
    /// Noise dimensions (1, 2, 3 or 4).
    pub dimensions: i32,
    /// Noise type enum byte.
    pub noise_type: u8,
    /// Whether FBM noise is normalized.
    pub normalize: bool,
    /// Vector input.
    pub vector: [f32; 3],
    /// Scale input.
    pub scale: f32,
    /// Detail input.
    pub detail: f32,
    /// Roughness input.
    pub roughness: f32,
    /// Lacunarity input.
    pub lacunarity: f32,
    /// Offset input.
    pub offset: f32,
    /// Gain input.
    pub gain: f32,
    /// Distortion input.
    pub distortion: f32,
}

/// Typed Wave Texture node (`ShaderNodeTexWave`).
#[derive(Debug, Clone)]
pub struct Wave {
    /// Node block address.
    pub old: u64,
    /// Node name.
    pub name: String,
    /// Wave type (bands or rings).
    pub wave_type: i32,
    /// Bands direction.
    pub bands_direction: i32,
    /// Rings direction.
    pub rings_direction: i32,
    /// Wave profile (sine, saw or triangle).
    pub wave_profile: i32,
    /// Scale input.
    pub scale: f32,
    /// Distortion input.
    pub distortion: f32,
    /// Detail input.
    pub detail: f32,
    /// Detail scale input.
    pub detail_scale: f32,
    /// Detail roughness input.
    pub detail_roughness: f32,
    /// Phase offset input.
    pub phase_offset: f32,
}

/// Typed Image Texture node (`ShaderNodeTexImage`).
#[derive(Debug, Clone)]
pub struct ImageTexture {
    /// Node block address.
    pub old: u64,
    /// Node name.
    pub name: String,
    /// Referenced image name, if the node points at an image ID.
    pub image_name: Option<String>,
    /// Alias of [`ImageTexture::image_name`].
    pub image: Option<String>,
    /// Referenced image ID block address.
    pub image_old: u64,
    /// Projection mode.
    pub projection: i32,
    /// Interpolation mode.
    pub interpolation: i32,
    /// Extension mode.
    pub extension: i32,
    /// Projection blend factor.
    pub projection_blend: f32,
    /// Legacy color space field.
    pub color_space: i32,
}

/// Typed Bump node (`ShaderNodeBump`).
#[derive(Debug, Clone)]
pub struct Bump {
    /// Node block address.
    pub old: u64,
    /// Node name.
    pub name: String,
    /// Invert flag (`custom1`).
    pub invert: bool,
    /// Strength input.
    pub strength: f32,
    /// Distance input.
    pub distance: f32,
    /// Filter width input.
    pub filter_width: f32,
    /// Height input.
    pub height: f32,
    /// Normal input vector.
    pub normal: [f32; 3],
}

/// Typed Mix node (`ShaderNodeMix` and legacy `ShaderNodeMixRGB`).
#[derive(Debug, Clone)]
pub struct Mix {
    /// Node block address.
    pub old: u64,
    /// Node name.
    pub name: String,
    /// Data type socket code.
    pub data_type: i32,
    /// Factor mode (uniform or non-uniform vector factor).
    pub factor_mode: i32,
    /// Clamp factor flag.
    pub clamp_factor: bool,
    /// Clamp result flag.
    pub clamp_result: bool,
    /// Blend type enum.
    pub blend_type: i32,
    /// Scalar factor input.
    pub factor: f32,
    /// Vector factor input.
    pub factor_vector: [f32; 3],
    /// Float A input.
    pub a_float: f32,
    /// Float B input.
    pub b_float: f32,
    /// Vector A input.
    pub a_vector: [f32; 3],
    /// Vector B input.
    pub b_vector: [f32; 3],
    /// Color A input (legacy `Color1`).
    pub a_color: [f32; 4],
    /// Color B input (legacy `Color2`).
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
    /// Node block address.
    pub old: u64,
    /// Node name.
    pub name: String,
    /// Mapping vector type (`custom1`): 0 point, 1 texture, 2 vector, 3 normal.
    pub mapping_type: i32,
    /// Vector input.
    pub vector: [f32; 3],
    /// Location input.
    pub location: [f32; 3],
    /// Rotation input in radians.
    pub rotation: [f32; 3],
    /// Scale input.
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
    /// Node block address.
    pub old: u64,
    /// Node name.
    pub name: String,
    /// Referenced object ID block address, if any.
    pub object: Option<u64>,
    /// Referenced object name, if any.
    pub object_name: Option<String>,
    /// Whether coordinates come from the instancer (`custom1`).
    pub from_instancer: bool,
}

/// A shader node with generic sockets and typed storage for common nodes.
#[derive(Debug, Clone)]
pub struct Node {
    /// Block address of the `bNode`.
    pub old: u64,
    /// Node name.
    pub name: String,
    /// Node type idname (for example `ShaderNodeBsdfPrincipled`).
    pub idname: String,
    /// User label, possibly empty.
    pub label: String,
    /// Legacy node type code.
    pub node_type: i16,
    /// Node identifier within the tree.
    pub identifier: i32,
    /// Raw `eNode_Flag` bits.
    pub flag: i32,
    /// UI location.
    pub location: [f32; 2],
    /// UI width.
    pub width: f32,
    /// UI height.
    pub height: f32,
    /// First builtin custom property.
    pub custom1: i16,
    /// Second builtin custom property.
    pub custom2: i16,
    /// First float custom property.
    pub custom3: f32,
    /// Second float custom property.
    pub custom4: f32,
    /// Referenced ID pointer (`node->id`), or zero.
    pub id: u64,
    /// Input sockets in file order.
    pub inputs: Vec<Socket>,
    /// Output sockets in file order.
    pub outputs: Vec<Socket>,
    /// Typed Principled BSDF data, if this is one.
    pub principled: Option<Box<PrincipledBsdf>>,
    /// Typed Noise Texture data, if this is one.
    pub noise: Option<Box<Noise>>,
    /// Typed Wave Texture data, if this is one.
    pub wave: Option<Box<Wave>>,
    /// Typed Image Texture data, if this is one.
    pub image: Option<Box<ImageTexture>>,
    /// Typed ColorRamp data, if this is one.
    pub color_ramp: Option<Box<ColorRamp>>,
    /// Typed Bump data, if this is one.
    pub bump: Option<Box<Bump>>,
    /// Typed Mix data, if this is one.
    pub mix: Option<Box<Mix>>,
    /// Typed Mapping data, if this is one.
    pub mapping: Option<Box<Mapping>>,
    /// Typed Texture Coordinate data, if this is one.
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
    /// Block address of the `bNodeTree`.
    pub old: u64,
    /// ID name with the two-letter prefix stripped.
    pub name: String,
    /// Tree type idname, such as `ShaderNodeTree`.
    pub idname: String,
    /// Optional description string.
    pub description: String,
    /// Tree type (`0` shader, `1` compositor, `2` texture, `3` geometry).
    pub tree_type: i32,
    /// Owning ID block address, or zero.
    pub owner_id: u64,
    /// Nodes in list order.
    pub nodes: Vec<Node>,
    /// Links in list order.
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
}

/// A typed material ID.
#[derive(Debug, Clone)]
pub struct Material {
    /// Block address of the `Material` ID.
    pub old: u64,
    /// Material name without the `MA` prefix.
    pub name: String,
    /// Legacy diffuse red channel.
    pub r: f32,
    /// Legacy diffuse green channel.
    pub g: f32,
    /// Legacy diffuse blue channel.
    pub b: f32,
    /// Legacy alpha / opacity channel.
    pub a: f32,
    /// RGBA base color (BSDF Base Color when present, otherwise legacy RGBA).
    pub base_color: [f32; 4],
    /// Legacy metallic field.
    pub metallic: f32,
    /// Legacy roughness field.
    pub roughness: f32,
    /// Deprecated `use_nodes` flag.
    pub use_nodes: bool,
    /// Embedded node tree, if the material has one.
    pub node_tree: Option<NodeTree>,
}

impl Material {
    /// Reads a typed material view from a `Material` value.
    pub fn from_value(value: Value<'_>) -> Self {
        let old = value.old();
        let name = value.id_name().to_string();
        let r = value.float("r");
        let g = value.float("g");
        let b = value.float("b");
        let a = value.float("a");
        let metallic = value.float("metallic");
        let roughness = value.float("roughness");
        let use_nodes = value.int("use_nodes") != 0;
        let node_tree = value
            .follow("nodetree")
            .filter(|t| t.ty() == "bNodeTree")
            .map(NodeTree::from_value);
        let bsdf = node_tree.as_ref().and_then(NodeTree::bsdf);
        let base_color = bsdf.as_ref().map_or([r, g, b, a], |bsdf| bsdf.base_color);
        Self {
            old,
            name,
            r,
            g,
            b,
            a,
            base_color,
            metallic,
            roughness,
            use_nodes,
            node_tree,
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

impl Blend<'_> {
    /// Iterates over all material IDs (`MA`).
    pub fn materials(&self) -> impl Iterator<Item = Material> + '_ {
        self.ids("MA").map(Material::from_value)
    }

    /// Iterates over all node trees, including embedded material trees.
    pub fn node_trees(&self) -> impl Iterator<Item = NodeTree> + '_ {
        let tree = self.dna().find("bNodeTree");
        self.blocks()
            .iter()
            .filter(move |b| Some(b.sdna) == tree)
            .filter_map(|b| Value::new(self, b, 0))
            .map(NodeTree::from_value)
    }

    /// Sets a material's RGBA base color and its Principled BSDF Base Color.
    ///
    /// Both the legacy `r/g/b/a` material fields and the active Principled
    /// BSDF's Base Color RGBA socket default are patched in place. Returns
    /// [`Error::Invalid`] when `old` is not a material or the BSDF value block
    /// is missing or malformed. A material without a Principled BSDF updates
    /// only its legacy fields.
    pub fn set_base_color(&mut self, old: u64, rgba: [f32; 4]) -> Result<()> {
        if !rgba.iter().all(|x| x.is_finite()) {
            return Err(Error::Invalid("non-finite base color"));
        }
        let block = self.block(old).ok_or(Error::Invalid("missing material"))?;
        if block.code != [b'M', b'A', 0, 0] {
            return Err(Error::Invalid("not a material"));
        }
        let material = self.get(old).ok_or(Error::Invalid("missing material"))?;
        if material.ty() != "Material" {
            return Err(Error::Invalid("not a material"));
        }

        let mut color_offsets = [0usize; 4];
        for (offset, name) in color_offsets.iter_mut().zip(["r", "g", "b", "a"]) {
            let field = material
                .field(name)
                .ok_or(Error::Invalid("material color field missing"))?;
            if field.ty() != "float" || field.bytes().len() != 4 {
                return Err(Error::Invalid("malformed material color"));
            }
            *offset = field.offset();
        }

        let mut base_patch = None;
        if let Some(tree) = material
            .follow("nodetree")
            .filter(|t| t.ty() == "bNodeTree")
            && let Some(socket) = principled_base_color_socket(tree)
        {
            let block_old = socket.ptr("default_value");
            if block_old == 0 {
                return Err(Error::Invalid("missing base color value"));
            }
            let value = socket
                .follow("default_value")
                .ok_or(Error::Invalid("missing base color value"))?;
            let offset = value
                .field("value")
                .ok_or(Error::Invalid("missing base color value"))?
                .offset();
            if value.ty() != "bNodeSocketValueRGBA" {
                return Err(Error::Invalid("invalid base color type"));
            }
            let len = value.bytes().len();
            if offset.checked_add(16).is_none_or(|end| end > len) {
                return Err(Error::Invalid("missing base color value"));
            }
            base_patch = Some((block_old, offset));
        }

        for (offset, value) in color_offsets.into_iter().zip(rgba.iter()) {
            self.patch_f32(old, offset, std::slice::from_ref(value))?;
        }
        if let Some((block_old, offset)) = base_patch {
            self.patch_in(old, block_old, offset, &rgba)?;
        }
        Ok(())
    }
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

fn find_any_socket<'a>(sockets: &'a [Socket], names: &[&str]) -> Option<&'a Socket> {
    names.iter().find_map(|name| find_socket(sockets, name))
}

fn input_f32(sockets: &[Socket], name: &str) -> f32 {
    find_socket(sockets, name).map_or(0.0, Socket::float)
}

fn input_color(sockets: &[Socket], name: &str) -> [f32; 4] {
    find_socket(sockets, name).map_or([0.0; 4], Socket::color)
}

fn input_vector(sockets: &[Socket], name: &str) -> [f32; 3] {
    find_socket(sockets, name).map_or([0.0; 3], Socket::vector)
}

fn input_bool(sockets: &[Socket], name: &str) -> bool {
    find_socket(sockets, name).is_some_and(Socket::bool_value)
}

fn read_socket_value(value: Value<'_>) -> SocketValue {
    let Some(block) = value.follow("default_value") else {
        return SocketValue::None;
    };
    match block.ty() {
        "bNodeSocketValueFloat" => SocketValue::Float(block.float("value")),
        "bNodeSocketValueInt" => SocketValue::Int(block.int("value") as i32),
        "bNodeSocketValueBoolean" => SocketValue::Bool(block.int("value") != 0),
        "bNodeSocketValueVector" => SocketValue::Vector(block.floats::<4>("value")),
        "bNodeSocketValueRGBA" => SocketValue::Color(block.floats::<4>("value")),
        "bNodeSocketValueString" => SocketValue::String(block.string("value").to_string()),
        "bNodeSocketValueMenu" => SocketValue::Menu(block.int("value") as i32),
        "bNodeSocketValueImage" => SocketValue::Image(block.ptr("value")),
        "bNodeSocketValueObject" => SocketValue::Object(block.ptr("value")),
        "bNodeSocketValueMaterial" => SocketValue::Material(block.ptr("value")),
        "bNodeSocketValueTexture" => SocketValue::Texture(block.ptr("value")),
        _ => SocketValue::None,
    }
}

fn read_socket(value: Value<'_>) -> Socket {
    let old = value.old();
    let identifier = value.string("identifier").to_string();
    let name = value.string("name").to_string();
    let idname = value.string("idname").to_string();
    let type_code = value.int("type") as i32;
    let flag = value.int("flag") as i32;
    let in_out = value.int("in_out") as i32;
    let default = read_socket_value(value);
    Socket {
        old,
        identifier,
        name,
        idname,
        type_code,
        flag,
        in_out,
        is_input: in_out & 1 != 0,
        is_output: in_out & 2 != 0,
        linked: flag & 4 != 0,
        default,
    }
}

fn read_link(value: Value<'_>) -> Link {
    let old = value.old();
    let from_node = value.ptr("fromnode");
    let to_node = value.ptr("tonode");
    let from_socket = value.ptr("fromsock");
    let to_socket = value.ptr("tosock");
    let from_node_name = value
        .follow("fromnode")
        .map_or_else(String::new, |n| n.string("name").to_string());
    let to_node_name = value
        .follow("tonode")
        .map_or_else(String::new, |n| n.string("name").to_string());
    let from_socket_name = value
        .follow("fromsock")
        .map_or_else(String::new, |s| s.string("name").to_string());
    let to_socket_name = value
        .follow("tosock")
        .map_or_else(String::new, |s| s.string("name").to_string());
    let from_socket_identifier = value
        .follow("fromsock")
        .map_or_else(String::new, |s| s.string("identifier").to_string());
    let to_socket_identifier = value
        .follow("tosock")
        .map_or_else(String::new, |s| s.string("identifier").to_string());
    let flag = value.int("flag") as i32;
    let multi_input_index = value.int("multi_input_socket_index") as i32;
    Link {
        old,
        from_node,
        to_node,
        from_socket,
        to_socket,
        from_node_name,
        to_node_name,
        from_socket_name,
        to_socket_name,
        from_socket_identifier,
        to_socket_identifier,
        flag,
        multi_input_index,
        muted: flag & 16 != 0,
    }
}

fn read_principled(value: Value<'_>, name: &str, inputs: &[Socket]) -> PrincipledBsdf {
    let mut base_color = input_color(inputs, "Base Color");
    if base_color == [0.0; 4] && find_socket(inputs, "Base Color").is_none() {
        base_color = [0.8, 0.8, 0.8, 1.0];
    }
    PrincipledBsdf {
        old: value.old(),
        name: name.to_string(),
        base_color,
        metallic: input_f32(inputs, "Metallic"),
        roughness: input_f32(inputs, "Roughness"),
        ior: input_f32(inputs, "IOR"),
        alpha: input_f32(inputs, "Alpha"),
        normal: input_vector(inputs, "Normal"),
        weight: input_f32(inputs, "Weight"),
        diffuse_roughness: input_f32(inputs, "Diffuse Roughness"),
        subsurface_weight: input_f32(inputs, "Subsurface Weight"),
        subsurface_radius: input_vector(inputs, "Subsurface Radius"),
        subsurface_scale: input_f32(inputs, "Subsurface Scale"),
        subsurface_ior: input_f32(inputs, "Subsurface IOR"),
        subsurface_anisotropy: input_f32(inputs, "Subsurface Anisotropy"),
        specular_ior_level: input_f32(inputs, "Specular IOR Level"),
        specular_tint: input_color(inputs, "Specular Tint"),
        anisotropic: input_f32(inputs, "Anisotropic"),
        anisotropic_rotation: input_f32(inputs, "Anisotropic Rotation"),
        tangent: input_vector(inputs, "Tangent"),
        transmission_weight: input_f32(inputs, "Transmission Weight"),
        transmission_dispersion: input_f32(inputs, "Transmission Dispersion"),
        transmission_dispersion_scale: input_f32(inputs, "Transmission Dispersion Scale"),
        transmission_dispersion_abbe_number: input_f32(
            inputs,
            "Transmission Dispersion Abbe Number",
        ),
        coat_weight: input_f32(inputs, "Coat Weight"),
        coat_roughness: input_f32(inputs, "Coat Roughness"),
        coat_ior: input_f32(inputs, "Coat IOR"),
        coat_tint: input_color(inputs, "Coat Tint"),
        coat_normal: input_vector(inputs, "Coat Normal"),
        sheen_weight: input_f32(inputs, "Sheen Weight"),
        sheen_roughness: input_f32(inputs, "Sheen Roughness"),
        sheen_tint: input_color(inputs, "Sheen Tint"),
        emission_color: input_color(inputs, "Emission Color"),
        emission_strength: input_f32(inputs, "Emission Strength"),
        thin_wall: input_bool(inputs, "Thin Wall"),
        thin_film_thickness: input_f32(inputs, "Thin Film Thickness"),
        thin_film_ior: input_f32(inputs, "Thin Film IOR"),
        inputs: inputs.to_vec(),
    }
}

fn read_noise(value: Value<'_>, name: &str, inputs: &[Socket]) -> Noise {
    let storage = value.follow("storage");
    let field_i64 = |name: &str| storage.map_or(0, |s| s.int(name));
    Noise {
        old: value.old(),
        name: name.to_string(),
        dimensions: field_i64("dimensions") as i32,
        noise_type: field_i64("type").clamp(0, 255) as u8,
        normalize: field_i64("normalize") != 0,
        vector: input_vector(inputs, "Vector"),
        scale: input_f32(inputs, "Scale"),
        detail: input_f32(inputs, "Detail"),
        roughness: input_f32(inputs, "Roughness"),
        lacunarity: input_f32(inputs, "Lacunarity"),
        offset: input_f32(inputs, "Offset"),
        gain: input_f32(inputs, "Gain"),
        distortion: input_f32(inputs, "Distortion"),
    }
}

fn read_wave(value: Value<'_>, name: &str, inputs: &[Socket]) -> Wave {
    let storage = value.follow("storage");
    let field_i64 = |name: &str| storage.map_or(0, |s| s.int(name));
    Wave {
        old: value.old(),
        name: name.to_string(),
        wave_type: field_i64("wave_type") as i32,
        bands_direction: field_i64("bands_direction") as i32,
        rings_direction: field_i64("rings_direction") as i32,
        wave_profile: field_i64("wave_profile") as i32,
        scale: input_f32(inputs, "Scale"),
        distortion: input_f32(inputs, "Distortion"),
        detail: input_f32(inputs, "Detail"),
        detail_scale: input_f32(inputs, "Detail Scale"),
        detail_roughness: input_f32(inputs, "Detail Roughness"),
        phase_offset: input_f32(inputs, "Phase Offset"),
    }
}

fn read_image(value: Value<'_>, name: &str) -> ImageTexture {
    let storage = value.follow("storage");
    let field_i64 = |name: &str| storage.map_or(0, |s| s.int(name));
    let image_old = value.ptr("id");
    let image_name = value
        .follow("id")
        .map(|id| id.id_name().to_string())
        .filter(|name| !name.is_empty());
    ImageTexture {
        old: value.old(),
        name: name.to_string(),
        image_name: image_name.clone(),
        image: image_name,
        image_old,
        projection: field_i64("projection") as i32,
        interpolation: field_i64("interpolation") as i32,
        extension: field_i64("extension") as i32,
        projection_blend: storage.map_or(0.0, |s| s.float("projection_blend")),
        color_space: field_i64("color_space") as i32,
    }
}

fn read_color_ramp(value: Value<'_>, name: &str) -> ColorRamp {
    let Some(storage) = value.follow("storage") else {
        return ColorRamp {
            old: value.old(),
            name: name.to_string(),
            storage_old: 0,
            interpolation: 0,
            hue_interpolation: 0,
            color_mode: 0,
            active: 0,
            stops: Vec::new(),
        };
    };
    let total = storage.int("tot").clamp(0, 32) as usize;
    let active = storage.int("cur").clamp(0, 31) as usize;
    let mut stops = Vec::with_capacity(total);
    if let Some(data) = storage.field("data") {
        for index in 0..total {
            let Some(stop) = data.at(index) else {
                break;
            };
            let position = stop.float("pos");
            stops.push(RampStop {
                position,
                pos: position,
                color: [
                    stop.float("r"),
                    stop.float("g"),
                    stop.float("b"),
                    stop.float("a"),
                ],
            });
        }
    }
    ColorRamp {
        old: value.old(),
        name: name.to_string(),
        storage_old: storage.old(),
        interpolation: storage.int("ipotype").clamp(0, 255) as u8,
        hue_interpolation: storage.int("ipotype_hue").clamp(0, 255) as u8,
        color_mode: storage.int("color_mode").clamp(0, 255) as u8,
        active,
        stops,
    }
}

fn read_bump(value: Value<'_>, name: &str, inputs: &[Socket]) -> Bump {
    Bump {
        old: value.old(),
        name: name.to_string(),
        invert: value.int("custom1") != 0,
        strength: input_f32(inputs, "Strength"),
        distance: input_f32(inputs, "Distance"),
        filter_width: input_f32(inputs, "Filter Width"),
        height: input_f32(inputs, "Height"),
        normal: input_vector(inputs, "Normal"),
    }
}

fn read_mix(value: Value<'_>, name: &str, inputs: &[Socket]) -> Mix {
    let legacy = value.string("idname") == "ShaderNodeMixRGB";
    let storage = value
        .follow("storage")
        .filter(|s| s.ty() == "NodeShaderMix");
    let data_type = storage.map_or(if legacy { SOCK_RGBA } else { SOCK_FLOAT }, |s| {
        s.int("data_type") as i32
    });
    let factor_mode = storage.map_or(0, |s| s.int("factor_mode") as i32);
    let clamp_factor = storage.is_some_and(|s| s.int("clamp_factor") != 0);
    let clamp_result = storage.map_or_else(
        || legacy && value.int("custom2") & 2 != 0,
        |s| s.int("clamp_result") != 0,
    );
    let blend_type = storage.map_or_else(
        || {
            if legacy {
                value.int("custom1") as i32
            } else {
                0
            }
        },
        |s| s.int("blend_type") as i32,
    );
    let factor = if legacy {
        find_any_socket(inputs, &["Fac", "Factor"]).map_or(0.0, Socket::float)
    } else if data_type == SOCK_VECTOR && factor_mode != 0 {
        find_socket(inputs, "Factor_Vector").map_or(0.0, Socket::float)
    } else {
        find_socket(inputs, "Factor_Float")
            .or_else(|| find_any_socket(inputs, &["Factor", "Fac"]))
            .map_or(0.0, Socket::float)
    };
    let factor_vector = find_socket(inputs, "Factor_Vector").map_or([0.0; 3], Socket::vector);
    let a_float = find_any_socket(inputs, &["A_Float", "A"])
        .filter(|s| s.type_code == SOCK_FLOAT)
        .map_or(0.0, Socket::float);
    let b_float = find_any_socket(inputs, &["B_Float", "B"])
        .filter(|s| s.type_code == SOCK_FLOAT)
        .map_or(0.0, Socket::float);
    let a_vector = find_any_socket(inputs, &["A_Vector"])
        .or_else(|| find_socket(inputs, "A").filter(|s| s.type_code == SOCK_VECTOR))
        .map_or([0.0; 3], Socket::vector);
    let b_vector = find_any_socket(inputs, &["B_Vector"])
        .or_else(|| find_socket(inputs, "B").filter(|s| s.type_code == SOCK_VECTOR))
        .map_or([0.0; 3], Socket::vector);
    let a_color = if legacy {
        find_any_socket(inputs, &["Color1", "A"]).map_or([0.0; 4], Socket::color)
    } else {
        find_socket(inputs, "A_Color")
            .or_else(|| find_socket(inputs, "A").filter(|s| s.type_code == SOCK_RGBA))
            .map_or([0.0; 4], Socket::color)
    };
    let b_color = if legacy {
        find_any_socket(inputs, &["Color2", "B"]).map_or([0.0; 4], Socket::color)
    } else {
        find_socket(inputs, "B_Color")
            .or_else(|| find_socket(inputs, "B").filter(|s| s.type_code == SOCK_RGBA))
            .map_or([0.0; 4], Socket::color)
    };
    Mix {
        old: value.old(),
        name: name.to_string(),
        data_type,
        factor_mode,
        clamp_factor,
        clamp_result,
        blend_type,
        factor,
        factor_vector,
        a_float,
        b_float,
        a_vector,
        b_vector,
        a_color,
        b_color,
    }
}

fn read_mapping(value: Value<'_>, name: &str, inputs: &[Socket]) -> Mapping {
    Mapping {
        old: value.old(),
        name: name.to_string(),
        mapping_type: value.int("custom1") as i32,
        vector: input_vector(inputs, "Vector"),
        location: input_vector(inputs, "Location"),
        rotation: input_vector(inputs, "Rotation"),
        scale: input_vector(inputs, "Scale"),
    }
}

fn read_tex_coord(value: Value<'_>, name: &str) -> TexCoord {
    let object_ptr = value.ptr("id");
    let object_name = value
        .follow("id")
        .map(|id| id.id_name().to_string())
        .filter(|name| !name.is_empty());
    TexCoord {
        old: value.old(),
        name: name.to_string(),
        object: (object_ptr != 0).then_some(object_ptr),
        object_name,
        from_instancer: value.int("custom1") != 0,
    }
}

fn read_node(value: Value<'_>, sockets: &mut HashSet<u64>) -> Node {
    let old = value.old();
    let name = value.string("name").to_string();
    let idname = value.string("idname").to_string();
    let label = value.string("label").to_string();
    let node_type = value.int("type") as i16;
    let identifier = value.int("identifier") as i32;
    let flag = value.int("flag") as i32;
    let location = value.floats::<2>("location");
    let width = value.float("width");
    let height = value.float("height");
    let custom1 = value.int("custom1") as i16;
    let custom2 = value.int("custom2") as i16;
    let custom3 = value.float("custom3");
    let custom4 = value.float("custom4");
    let id = value.ptr("id");
    let inputs: Vec<Socket> = value
        .list("inputs")
        .take(MAX_SOCKETS)
        .take_while(|s| s.ty() == "bNodeSocket" && sockets.insert(s.old()))
        .map(read_socket)
        .collect();
    let outputs: Vec<Socket> = value
        .list("outputs")
        .take(MAX_SOCKETS)
        .take_while(|s| s.ty() == "bNodeSocket" && sockets.insert(s.old()))
        .map(read_socket)
        .collect();
    let mut node = Node {
        old,
        name: name.clone(),
        idname: idname.clone(),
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
        principled: None,
        noise: None,
        wave: None,
        image: None,
        color_ramp: None,
        bump: None,
        mix: None,
        mapping: None,
        tex_coord: None,
    };
    match idname.as_str() {
        "ShaderNodeBsdfPrincipled" => {
            node.principled = Some(Box::new(read_principled(value, &name, &node.inputs)));
        }
        "ShaderNodeTexNoise" => {
            node.noise = Some(Box::new(read_noise(value, &name, &node.inputs)));
        }
        "ShaderNodeTexWave" => {
            node.wave = Some(Box::new(read_wave(value, &name, &node.inputs)));
        }
        "ShaderNodeTexImage" => {
            node.image = Some(Box::new(read_image(value, &name)));
        }
        "ShaderNodeValToRGB" => {
            node.color_ramp = Some(Box::new(read_color_ramp(value, &name)));
        }
        "ShaderNodeBump" => {
            node.bump = Some(Box::new(read_bump(value, &name, &node.inputs)));
        }
        "ShaderNodeMix" | "ShaderNodeMixRGB" => {
            node.mix = Some(Box::new(read_mix(value, &name, &node.inputs)));
        }
        "ShaderNodeMapping" => {
            node.mapping = Some(Box::new(read_mapping(value, &name, &node.inputs)));
        }
        "ShaderNodeTexCoord" => {
            node.tex_coord = Some(Box::new(read_tex_coord(value, &name)));
        }
        _ => {}
    }
    node
}

fn read_node_tree(value: Value<'_>) -> NodeTree {
    let old = value.old();
    let name = value.id_name().to_string();
    let idname = value.string("idname").to_string();
    let description = value.string("description").to_string();
    let tree_type = value.int("type") as i32;
    let owner_id = value.ptr("owner_id");
    // Each socket belongs to exactly one node. A shared or cyclic tail
    // in a malformed file must not multiply allocations by the node count.
    let mut sockets = HashSet::new();
    let mut nodes: Vec<Node> = value
        .list("nodes")
        .take(MAX_NODES)
        .filter(|v| v.ty() == "bNode")
        .map(|v| read_node(v, &mut sockets))
        .collect();
    let links: Vec<Link> = value.list("links").take(MAX_LINKS).map(read_link).collect();
    if !links.is_empty() {
        let mut linked = HashSet::new();
        for link in &links {
            if link.from_socket != 0 {
                linked.insert(link.from_socket);
            }
            if link.to_socket != 0 {
                linked.insert(link.to_socket);
            }
        }
        for node in &mut nodes {
            for socket in node.inputs.iter_mut().chain(node.outputs.iter_mut()) {
                if linked.contains(&socket.old) {
                    socket.linked = true;
                }
            }
        }
    }
    NodeTree {
        old,
        name,
        idname,
        description,
        tree_type,
        owner_id,
        nodes,
        links,
    }
}

impl NodeTree {
    /// Reads a typed node tree view from a `bNodeTree` value.
    pub fn from_value(value: Value<'_>) -> Self {
        read_node_tree(value)
    }
}

fn principled_base_color_socket<'a>(tree: Value<'a>) -> Option<Value<'a>> {
    let mut output_nodes = HashSet::new();
    for link in tree.list("links").take(MAX_LINKS) {
        if link
            .follow("tonode")
            .is_some_and(|to| to.string("idname") == "ShaderNodeOutputMaterial")
        {
            output_nodes.insert(link.ptr("fromnode"));
        }
    }
    let mut fallback = None;
    for node in tree.list("nodes").take(MAX_NODES) {
        if node.string("idname") != "ShaderNodeBsdfPrincipled" {
            continue;
        }
        let Some(socket) = node
            .list("inputs")
            .take(MAX_SOCKETS)
            .find(|s| s.string("identifier") == "Base Color" || s.string("name") == "Base Color")
        else {
            continue;
        };
        if output_nodes.contains(&node.old()) {
            return Some(socket);
        }
        if fallback.is_none() {
            fallback = Some(socket);
        }
    }
    fallback
}
