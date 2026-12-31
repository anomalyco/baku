//! Connected GeometryNode SDNA evaluation through the ba-geonodes-gpu graph.
//!
//! This is a fail-closed decoder for constant geometry chains: it follows the
//! actual linked sockets from NodeGroupOutput to NodeGroupInput/primitives and
//! builds a typed NodeGraph. Unsupported nodes, fields, or layouts return
//! None so the caller can fall through to the other native paths.

use anyhow::{Result, anyhow, bail, ensure};
use ba_data_abi::blend::{
    Blend,
    material::{Link, Node, NodeTree, Socket, SocketValue},
    mesh::Mesh as BlendMesh,
    scene::{MaterialSlot, Object},
};
use ba_geonodes_gpu::{
    Axis, CompareOp, Engine, FieldExpr, Mat4, Mesh as GeoMesh, MeshPrimitive, Node as GpuNode,
    NodeGraph, NodeId, Quat, Topology, Vec2, Vec3, Vec4,
};
use std::collections::{HashMap, HashSet};

const SOCK_FLOAT: i32 = 0;
const SOCK_VECTOR: i32 = 1;
const SOCK_RGBA: i32 = 2;
const SOCK_BOOLEAN: i32 = 4;
const SOCK_INT: i32 = 6;
const SOCK_GEOMETRY: i32 = 10;

fn is_geometry_socket(socket: &Socket) -> bool {
    socket.type_code == SOCK_GEOMETRY || socket.idname == "NodeSocketGeometry"
}

fn output_is(socket: &Socket, name: &str) -> bool {
    socket.identifier == name || socket.name == name
}

fn find_input<'n>(node: &'n Node, ids: &[&str]) -> Option<&'n Socket> {
    ids.iter().find_map(|id| {
        node.inputs
            .iter()
            .find(|s| s.identifier == *id || s.name == *id)
    })
}

fn find_geometry_input<'n>(node: &'n Node, ids: &[&str]) -> Option<&'n Socket> {
    find_input(node, ids).or_else(|| node.inputs.iter().find(|s| is_geometry_socket(s)))
}

fn default_field(socket: &Socket) -> Option<FieldExpr> {
    match &socket.default {
        SocketValue::Float(v) => Some(FieldExpr::Float(*v)),
        SocketValue::Int(v) => Some(FieldExpr::Float(*v as f32)),
        SocketValue::Bool(v) => Some(FieldExpr::Bool(*v)),
        SocketValue::Vector(v) | SocketValue::Color(v) => {
            Some(FieldExpr::Vector(Vec3::new(v[0], v[1], v[2])))
        }
        SocketValue::Menu(v) => Some(FieldExpr::Float(*v as f32)),
        _ => None,
    }
}

fn is_constant(expr: &FieldExpr) -> bool {
    match expr {
        FieldExpr::Position | FieldExpr::Normal | FieldExpr::Index => false,
        FieldExpr::Float(_)
        | FieldExpr::Vector(_)
        | FieldExpr::Bool(_)
        | FieldExpr::ColorRamp { .. }
        | FieldExpr::Noise3D { .. }
        | FieldExpr::Voronoi3D { .. } => true,
        FieldExpr::Add(a, b)
        | FieldExpr::Subtract(a, b)
        | FieldExpr::Multiply(a, b)
        | FieldExpr::Divide(a, b)
        | FieldExpr::Min(a, b)
        | FieldExpr::Max(a, b)
        | FieldExpr::Dot(a, b)
        | FieldExpr::Cross(a, b)
        | FieldExpr::Compare { a, b, .. } => is_constant(a) && is_constant(b),
        FieldExpr::Clamp(a, b, c) | FieldExpr::CombineXYZ(a, b, c) => {
            is_constant(a) && is_constant(b) && is_constant(c)
        }
        FieldExpr::SeparateXYZ(v, _)
        | FieldExpr::Normalize(v)
        | FieldExpr::Length(v)
        | FieldExpr::Absolute(v)
        | FieldExpr::Sine(v)
        | FieldExpr::Cosine(v) => is_constant(v),
        FieldExpr::MapRange {
            value,
            from_min,
            from_max,
            to_min,
            to_max,
            ..
        }
        | FieldExpr::MapRangeSmooth {
            value,
            from_min,
            from_max,
            to_min,
            to_max,
            ..
        } => {
            is_constant(value)
                && is_constant(from_min)
                && is_constant(from_max)
                && is_constant(to_min)
                && is_constant(to_max)
        }
        FieldExpr::Select {
            condition,
            if_true,
            if_false,
        } => is_constant(condition) && is_constant(if_true) && is_constant(if_false),
    }
}

fn div_guard(a: f32, b: f32) -> f32 {
    if b.abs() > 1e-12 { a / b } else { 0.0 }
}

fn eval_constant(expr: &FieldExpr) -> Option<Vec3> {
    let value = match expr {
        FieldExpr::Float(v) => Vec3::splat(*v),
        FieldExpr::Vector(v) => *v,
        FieldExpr::Bool(b) => Vec3::splat(if *b { 1.0 } else { 0.0 }),
        FieldExpr::Add(a, b) => eval_constant(a)? + eval_constant(b)?,
        FieldExpr::Subtract(a, b) => eval_constant(a)? - eval_constant(b)?,
        FieldExpr::Multiply(a, b) => eval_constant(a)? * eval_constant(b)?,
        FieldExpr::Divide(a, b) => {
            let a = eval_constant(a)?;
            let b = eval_constant(b)?;
            Vec3::new(
                div_guard(a.x, b.x),
                div_guard(a.y, b.y),
                div_guard(a.z, b.z),
            )
        }
        FieldExpr::Min(a, b) => eval_constant(a)?.min(eval_constant(b)?),
        FieldExpr::Max(a, b) => eval_constant(a)?.max(eval_constant(b)?),
        FieldExpr::Clamp(a, b, c) => eval_constant(a)?
            .max(eval_constant(b)?)
            .min(eval_constant(c)?),
        FieldExpr::CombineXYZ(x, y, z) => Vec3::new(
            eval_constant(x)?.x,
            eval_constant(y)?.x,
            eval_constant(z)?.x,
        ),
        FieldExpr::SeparateXYZ(v, axis) => Vec3::splat(eval_constant(v)?[*axis as usize]),
        FieldExpr::Dot(a, b) => Vec3::splat(eval_constant(a)?.dot(eval_constant(b)?)),
        FieldExpr::Cross(a, b) => eval_constant(a)?.cross(eval_constant(b)?),
        FieldExpr::Normalize(v) => eval_constant(v)?.normalize_or_zero(),
        FieldExpr::Length(v) => Vec3::splat(eval_constant(v)?.length()),
        FieldExpr::Absolute(v) => {
            let v = eval_constant(v)?;
            Vec3::new(v.x.abs(), v.y.abs(), v.z.abs())
        }
        FieldExpr::Sine(v) => {
            let v = eval_constant(v)?;
            Vec3::new(v.x.sin(), v.y.sin(), v.z.sin())
        }
        FieldExpr::Cosine(v) => {
            let v = eval_constant(v)?;
            Vec3::new(v.x.cos(), v.y.cos(), v.z.cos())
        }
        FieldExpr::MapRange {
            value,
            from_min,
            from_max,
            to_min,
            to_max,
            clamp,
        } => {
            let v = eval_constant(value)?.x;
            let fmin = eval_constant(from_min)?.x;
            let fmax = eval_constant(from_max)?.x;
            let tmin = eval_constant(to_min)?.x;
            let tmax = eval_constant(to_max)?.x;
            let denom = fmax - fmin;
            let mut t = if denom.abs() > 1e-12 {
                (v - fmin) / denom
            } else {
                0.0
            };
            if *clamp {
                t = t.clamp(0.0, 1.0);
            }
            Vec3::splat(tmin + t * (tmax - tmin))
        }
        FieldExpr::MapRangeSmooth {
            value,
            from_min,
            from_max,
            to_min,
            to_max,
            smoother,
        } => {
            let v = eval_constant(value)?.x;
            let fmin = eval_constant(from_min)?.x;
            let fmax = eval_constant(from_max)?.x;
            let tmin = eval_constant(to_min)?.x;
            let tmax = eval_constant(to_max)?.x;
            let denom = fmax - fmin;
            let raw = if denom.abs() > 1e-12 {
                (v - fmin) / denom
            } else {
                0.0
            };
            let t = raw.clamp(0.0, 1.0);
            let factor = if *smoother {
                t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
            } else {
                (3.0 - 2.0 * t) * (t * t)
            };
            Vec3::splat(tmin + factor * (tmax - tmin))
        }
        FieldExpr::Compare { a, b, op } => {
            let a = eval_constant(a)?.x;
            let b = eval_constant(b)?.x;
            let cond = match op {
                CompareOp::Eq => a == b,
                CompareOp::Ne => a != b,
                CompareOp::Lt => a < b,
                CompareOp::Le => a <= b,
                CompareOp::Gt => a > b,
                CompareOp::Ge => a >= b,
            };
            Vec3::splat(if cond { 1.0 } else { 0.0 })
        }
        FieldExpr::Select {
            condition,
            if_true,
            if_false,
        } => {
            if eval_constant(condition)?.x != 0.0 {
                eval_constant(if_true)?
            } else {
                eval_constant(if_false)?
            }
        }
        FieldExpr::Position
        | FieldExpr::Normal
        | FieldExpr::Index
        | FieldExpr::ColorRamp { .. }
        | FieldExpr::Noise3D { .. }
        | FieldExpr::Voronoi3D { .. } => return None,
    };
    value.is_finite().then_some(value)
}

struct Decoded {
    graph: NodeGraph,
    materials: Vec<u64>,
}

enum Built {
    New(Box<GpuNode>),
    Existing(NodeId),
}

impl Built {
    fn node(node: GpuNode) -> Self {
        Self::New(Box::new(node))
    }
}

struct Decoder<'f, 'a> {
    file: &'f Blend<'a>,
    nodes: HashMap<u64, &'f Node>,
    links_to: HashMap<u64, Vec<&'f Link>>,
    memo: HashMap<u64, NodeId>,
    visiting: HashSet<u64>,
    graph: NodeGraph,
    materials: Vec<u64>,
    field_visiting: HashSet<(u64, u64)>,
}

impl<'f, 'a> Decoder<'f, 'a> {
    fn new(file: &'f Blend<'a>, tree: &'f NodeTree) -> Option<Self> {
        if tree.tree_type != 3 {
            return None;
        }
        let nodes: HashMap<u64, &'f Node> =
            tree.nodes.iter().map(|node| (node.old, node)).collect();
        if nodes.len() != tree.nodes.len() {
            return None;
        }
        let mut links_to: HashMap<u64, Vec<&'f Link>> = HashMap::new();
        for link in &tree.links {
            if link.muted {
                continue;
            }
            links_to.entry(link.to_socket).or_default().push(link);
        }
        for node in &tree.nodes {
            if node.idname == "NodeGroupInput"
                && node
                    .outputs
                    .iter()
                    .filter(|s| is_geometry_socket(s))
                    .count()
                    > 1
            {
                return None;
            }
        }
        let empty = GeoMesh::new(&Engine::cpu(), &[], Topology::default(), &[]).ok()?;
        let graph = NodeGraph {
            nodes: vec![GpuNode::Input(empty)],
            output: 0,
        };
        Some(Self {
            file,
            nodes,
            links_to,
            memo: HashMap::new(),
            visiting: HashSet::new(),
            graph,
            materials: Vec::new(),
            field_visiting: HashSet::new(),
        })
    }

    fn links_for(&self, socket: &Socket) -> &[&'f Link] {
        self.links_to.get(&socket.old).map_or(&[], Vec::as_slice)
    }

    fn link_sort_id(&self, link: &Link) -> i32 {
        self.file
            .get(link.old)
            .map_or(link.multi_input_index, |value| {
                if value.field("multi_input_sort_id").is_some() {
                    value.int("multi_input_sort_id") as i32
                } else {
                    link.multi_input_index
                }
            })
    }

    fn decode_input_link(&mut self, link: &Link, to: &Socket, depth: usize) -> Option<FieldExpr> {
        let from = *self.nodes.get(&link.from_node)?;
        if from.flag & 512 != 0 {
            return None;
        }
        let from_socket = from.outputs.iter().find(|s| s.old == link.from_socket)?;
        let value = self.decode_field(from, from_socket, depth)?;
        // Fields carry scalars as a splat. A vector entering a float
        // socket becomes the mean of its components, and a number entering
        // a boolean socket is true when positive, as Blender converts
        // them. Colors and vectors into integers or booleans decline.
        match (from_socket.type_code, to.type_code) {
            (SOCK_FLOAT | SOCK_INT, SOCK_BOOLEAN) => Some(FieldExpr::Compare {
                a: Box::new(value),
                b: Box::new(FieldExpr::Float(0.0)),
                op: CompareOp::Gt,
            }),
            // One dot product, so a chain of such links stays linear.
            (SOCK_VECTOR, SOCK_FLOAT) => Some(FieldExpr::Divide(
                Box::new(FieldExpr::Dot(
                    Box::new(value),
                    Box::new(FieldExpr::Vector(Vec3::ONE)),
                )),
                Box::new(FieldExpr::Float(3.0)),
            )),
            (SOCK_VECTOR | SOCK_RGBA, SOCK_BOOLEAN | SOCK_INT) | (SOCK_RGBA, SOCK_FLOAT) => None,
            _ => Some(value),
        }
    }

    fn input_field(&mut self, node: &'f Node, ids: &[&str], depth: usize) -> Option<FieldExpr> {
        let socket = find_input(node, ids)?;
        let links = self.links_for(socket).to_vec();
        if links.is_empty() {
            return default_field(socket);
        }
        if links.len() != 1 {
            return None;
        }
        let link = links[0];
        if link.to_node != node.old || link.to_socket != socket.old {
            return None;
        }
        self.decode_input_link(link, socket, depth + 1)
    }

    fn constant_vector_input(
        &mut self,
        node: &'f Node,
        ids: &[&str],
        fallback: Vec3,
    ) -> Option<Vec3> {
        let socket = find_input(node, ids)?;
        let links = self.links_for(socket).to_vec();
        if links.is_empty() {
            if let Some(field) = default_field(socket) {
                return self.constant_field_vector(&field);
            }
            if let Some(default) = self
                .file
                .get(socket.old)
                .and_then(|value| value.follow("default_value"))
                && default.ty() == "bNodeSocketValueRotation"
            {
                let values = default.floats::<3>("value_euler");
                if values.iter().all(|v| v.is_finite()) {
                    return Some(Vec3::from_array(values));
                }
                return None;
            }
            return Some(fallback);
        }
        if links.len() != 1 || links[0].to_node != node.old || links[0].to_socket != socket.old {
            return None;
        }
        let field = self.decode_input_link(links[0], socket, 1)?;
        self.constant_field_vector(&field)
    }

    fn constant_field_vector(&self, field: &FieldExpr) -> Option<Vec3> {
        if !is_constant(field) {
            return None;
        }
        eval_constant(field)
    }

    fn constant_scalar_input(&mut self, node: &'f Node, ids: &[&str]) -> Option<f32> {
        let field = self.input_field(node, ids, 0)?;
        self.constant_field_vector(&field).map(|v| v.x)
    }

    fn constant_int_input(&mut self, node: &'f Node, ids: &[&str]) -> Option<i64> {
        let value = self.constant_scalar_input(node, ids)?;
        (value.is_finite() && value.abs() <= 16_777_216.0).then_some(value.trunc() as i64)
    }

    fn constant_int_or(&mut self, node: &'f Node, ids: &[&str], fallback: i64) -> Option<i64> {
        let Some(socket) = find_input(node, ids) else {
            return Some(fallback);
        };
        if self.links_for(socket).is_empty() && matches!(&socket.default, SocketValue::None) {
            return Some(fallback);
        }
        self.constant_int_input(node, ids)
    }

    fn constant_bool_input(&mut self, node: &'f Node, ids: &[&str]) -> Option<bool> {
        let field = self.input_field(node, ids, 0)?;
        self.constant_field_vector(&field).map(|v| v.x != 0.0)
    }

    fn constant_bool_or(&mut self, node: &'f Node, ids: &[&str], fallback: bool) -> Option<bool> {
        let Some(socket) = find_input(node, ids) else {
            return Some(fallback);
        };
        if self.links_for(socket).is_empty() && matches!(&socket.default, SocketValue::None) {
            return Some(fallback);
        }
        self.constant_bool_input(node, ids)
    }

    fn decode_field(
        &mut self,
        node: &'f Node,
        socket: &'f Socket,
        depth: usize,
    ) -> Option<FieldExpr> {
        if node.flag & 512 != 0 {
            return None;
        }
        let key = (node.old, socket.old);
        if !self.field_visiting.insert(key) {
            return None;
        }
        let result = self.decode_field_inner(node, socket, depth);
        self.field_visiting.remove(&key);
        result
    }

    fn decode_field_inner(
        &mut self,
        node: &'f Node,
        socket: &'f Socket,
        depth: usize,
    ) -> Option<FieldExpr> {
        match node.idname.as_str() {
            "GeometryNodeInputPosition" => {
                if !output_is(socket, "Position") {
                    return None;
                }
                Some(FieldExpr::Position)
            }
            "GeometryNodeInputNormal" => {
                if !output_is(socket, "Normal") {
                    return None;
                }
                Some(FieldExpr::Normal)
            }
            "GeometryNodeInputIndex" => {
                if !output_is(socket, "Index") {
                    return None;
                }
                Some(FieldExpr::Index)
            }
            "ShaderNodeMath" => {
                if !output_is(socket, "Value") {
                    return None;
                }
                let a = self.input_field(node, &["Value"], depth)?;
                let value = match node.custom1 {
                    0 | 1 | 2 | 3 | 12 | 13 | 15 | 16 => {
                        let b = self.input_field(node, &["Value_001"], depth)?;
                        match node.custom1 {
                            0 => FieldExpr::Add(Box::new(a), Box::new(b)),
                            1 => FieldExpr::Subtract(Box::new(a), Box::new(b)),
                            2 => FieldExpr::Multiply(Box::new(a), Box::new(b)),
                            3 => FieldExpr::Divide(Box::new(a), Box::new(b)),
                            12 => FieldExpr::Min(Box::new(a), Box::new(b)),
                            13 => FieldExpr::Max(Box::new(a), Box::new(b)),
                            15 => FieldExpr::Compare {
                                a: Box::new(a),
                                b: Box::new(b),
                                op: CompareOp::Lt,
                            },
                            16 => FieldExpr::Compare {
                                a: Box::new(a),
                                b: Box::new(b),
                                op: CompareOp::Gt,
                            },
                            _ => return None,
                        }
                    }
                    4 => FieldExpr::Sine(Box::new(a)),
                    5 => FieldExpr::Cosine(Box::new(a)),
                    18 => FieldExpr::Absolute(Box::new(a)),
                    _ => return None,
                };
                Some(if node.custom2 != 0 {
                    FieldExpr::Clamp(
                        Box::new(value),
                        Box::new(FieldExpr::Float(0.0)),
                        Box::new(FieldExpr::Float(1.0)),
                    )
                } else {
                    value
                })
            }
            "ShaderNodeVectorMath" => {
                // Dot, Distance and Length expose only the scalar output;
                // every other operation only the vector one.
                let scalar = matches!(node.custom1, 7..=9);
                if !output_is(socket, if scalar { "Value" } else { "Vector" }) {
                    return None;
                }
                let a = self.input_field(node, &["Vector"], depth)?;
                Some(match node.custom1 {
                    0 => {
                        let b = self.input_field(node, &["Vector_001"], depth)?;
                        FieldExpr::Add(Box::new(a), Box::new(b))
                    }
                    1 => {
                        let b = self.input_field(node, &["Vector_001"], depth)?;
                        FieldExpr::Subtract(Box::new(a), Box::new(b))
                    }
                    2 => {
                        let b = self.input_field(node, &["Vector_001"], depth)?;
                        FieldExpr::Multiply(Box::new(a), Box::new(b))
                    }
                    3 => {
                        let b = self.input_field(node, &["Vector_001"], depth)?;
                        FieldExpr::Divide(Box::new(a), Box::new(b))
                    }
                    4 => {
                        let b = self.input_field(node, &["Vector_001"], depth)?;
                        FieldExpr::Cross(Box::new(a), Box::new(b))
                    }
                    7 => {
                        let b = self.input_field(node, &["Vector_001"], depth)?;
                        FieldExpr::Dot(Box::new(a), Box::new(b))
                    }
                    8 => {
                        let b = self.input_field(node, &["Vector_001"], depth)?;
                        FieldExpr::Length(Box::new(FieldExpr::Subtract(Box::new(a), Box::new(b))))
                    }
                    9 => FieldExpr::Length(Box::new(a)),
                    10 => {
                        let scale = self.input_field(node, &["Scale"], depth)?;
                        FieldExpr::Multiply(Box::new(a), Box::new(scale))
                    }
                    11 => FieldExpr::Normalize(Box::new(a)),
                    17 => FieldExpr::Absolute(Box::new(a)),
                    21 => FieldExpr::Sine(Box::new(a)),
                    22 => FieldExpr::Cosine(Box::new(a)),
                    18 => {
                        let b = self.input_field(node, &["Vector_001"], depth)?;
                        FieldExpr::Min(Box::new(a), Box::new(b))
                    }
                    19 => {
                        let b = self.input_field(node, &["Vector_001"], depth)?;
                        FieldExpr::Max(Box::new(a), Box::new(b))
                    }
                    _ => return None,
                })
            }
            "ShaderNodeCombineXYZ" => {
                if !output_is(socket, "Vector") {
                    return None;
                }
                let x = self.input_field(node, &["X"], depth)?;
                let y = self.input_field(node, &["Y"], depth)?;
                let z = self.input_field(node, &["Z"], depth)?;
                Some(FieldExpr::CombineXYZ(Box::new(x), Box::new(y), Box::new(z)))
            }
            "ShaderNodeSeparateXYZ" => {
                let axis = if output_is(socket, "X") {
                    Axis::X
                } else if output_is(socket, "Y") {
                    Axis::Y
                } else if output_is(socket, "Z") {
                    Axis::Z
                } else {
                    return None;
                };
                let vector = self.input_field(node, &["Vector"], depth)?;
                Some(FieldExpr::SeparateXYZ(Box::new(vector), axis))
            }
            "ShaderNodeClamp" => {
                if !output_is(socket, "Result") || node.custom1 != 0 {
                    return None;
                }
                let value = self.input_field(node, &["Value"], depth)?;
                let min = self.input_field(node, &["Min"], depth)?;
                let max = self.input_field(node, &["Max"], depth)?;
                Some(FieldExpr::Clamp(
                    Box::new(value),
                    Box::new(min),
                    Box::new(max),
                ))
            }
            "ShaderNodeMapRange" => {
                if !output_is(socket, "Result") {
                    return None;
                }
                let storage = self.file.get(node.old)?.follow("storage")?;
                // The storage holds an eCustomDataType: 10 is CD_PROP_FLOAT.
                if storage.ty() != "NodeMapRange" || storage.int("data_type") != 10 {
                    return None;
                }
                let interpolation = storage.int("interpolation_type");
                if !matches!(interpolation, 0 | 2 | 3) {
                    return None;
                }
                let clamp = storage.int("clamp") != 0;
                let value = self.input_field(node, &["Value"], depth)?;
                let from_min = self.input_field(node, &["From Min", "From_Min"], depth)?;
                let from_max = self.input_field(node, &["From Max", "From_Max"], depth)?;
                let to_min = self.input_field(node, &["To Min", "To_Min"], depth)?;
                let to_max = self.input_field(node, &["To Max", "To_Max"], depth)?;
                Some(if interpolation == 0 {
                    FieldExpr::MapRange {
                        value: Box::new(value),
                        from_min: Box::new(from_min),
                        from_max: Box::new(from_max),
                        to_min: Box::new(to_min),
                        to_max: Box::new(to_max),
                        clamp,
                    }
                } else {
                    FieldExpr::MapRangeSmooth {
                        value: Box::new(value),
                        from_min: Box::new(from_min),
                        from_max: Box::new(from_max),
                        to_min: Box::new(to_min),
                        to_max: Box::new(to_max),
                        smoother: interpolation == 3,
                    }
                })
            }
            "FunctionNodeCompare" => {
                if !output_is(socket, "Result") {
                    return None;
                }
                let storage = self.file.get(node.old)?.follow("storage")?;
                if storage.ty() != "NodeFunctionCompare"
                    || storage.int("data_type") != 0
                    || storage.int("mode") != 0
                {
                    return None;
                }
                let op = match storage.int("operation") {
                    0 => CompareOp::Lt,
                    1 => CompareOp::Le,
                    2 => CompareOp::Gt,
                    3 => CompareOp::Ge,
                    4 => CompareOp::Eq,
                    5 => CompareOp::Ne,
                    _ => return None,
                };
                let a = self.input_field(node, &["A"], depth)?;
                let b = self.input_field(node, &["B"], depth)?;
                Some(FieldExpr::Compare {
                    a: Box::new(a),
                    b: Box::new(b),
                    op,
                })
            }
            "FunctionNodeBooleanMath" => {
                if !output_is(socket, "Boolean") {
                    return None;
                }
                let a = self.input_field(node, &["Boolean"], depth)?;
                let not = |value: FieldExpr| FieldExpr::Compare {
                    a: Box::new(value),
                    b: Box::new(FieldExpr::Bool(false)),
                    op: CompareOp::Eq,
                };
                let b = if node.custom1 == 2 {
                    None
                } else {
                    Some(self.input_field(node, &["Boolean_001"], depth)?)
                };
                Some(match node.custom1 {
                    0 => FieldExpr::Select {
                        condition: Box::new(a),
                        if_true: Box::new(b?),
                        if_false: Box::new(FieldExpr::Bool(false)),
                    },
                    1 => FieldExpr::Select {
                        condition: Box::new(a),
                        if_true: Box::new(FieldExpr::Bool(true)),
                        if_false: Box::new(b?),
                    },
                    2 => not(a),
                    3 => not(FieldExpr::Select {
                        condition: Box::new(a),
                        if_true: Box::new(b?),
                        if_false: Box::new(FieldExpr::Bool(false)),
                    }),
                    4 => not(FieldExpr::Select {
                        condition: Box::new(a),
                        if_true: Box::new(FieldExpr::Bool(true)),
                        if_false: Box::new(b?),
                    }),
                    5 => not(FieldExpr::Compare {
                        a: Box::new(a),
                        b: Box::new(b?),
                        op: CompareOp::Ne,
                    }),
                    6 => FieldExpr::Compare {
                        a: Box::new(a),
                        b: Box::new(b?),
                        op: CompareOp::Ne,
                    },
                    7 => FieldExpr::Select {
                        condition: Box::new(a),
                        if_true: Box::new(b?),
                        if_false: Box::new(FieldExpr::Bool(true)),
                    },
                    8 => FieldExpr::Select {
                        condition: Box::new(a),
                        if_true: Box::new(not(b?)),
                        if_false: Box::new(FieldExpr::Bool(false)),
                    },
                    _ => return None,
                })
            }
            _ => None,
        }
    }

    fn geometry_input(&mut self, node: &'f Node, ids: &[&str]) -> Option<NodeId> {
        let socket = find_geometry_input(node, ids)?;
        let links = self.links_for(socket).to_vec();
        if links.len() != 1 {
            return None;
        }
        let link = links[0];
        if link.to_node != node.old || link.to_socket != socket.old {
            return None;
        }
        self.decode_geometry_link(link)
    }

    fn decode_geometry_link(&mut self, link: &'f Link) -> Option<NodeId> {
        let from = *self.nodes.get(&link.from_node)?;
        if from.flag & 512 != 0 {
            return None;
        }
        let socket = from.outputs.iter().find(|s| s.old == link.from_socket)?;
        if !is_geometry_socket(socket) {
            return None;
        }
        self.decode_geometry_node(from, socket)
    }

    fn decode_geometry_node(&mut self, node: &'f Node, socket: &'f Socket) -> Option<NodeId> {
        if node.idname == "NodeGroupInput" {
            if node.outputs.first()?.old != socket.old {
                return None;
            }
            if node
                .outputs
                .iter()
                .filter(|s| is_geometry_socket(s))
                .count()
                != 1
            {
                return None;
            }
            return Some(0);
        }
        if self.visiting.contains(&node.old) {
            return None;
        }
        if let Some(&id) = self.memo.get(&node.old) {
            return Some(id);
        }
        self.visiting.insert(node.old);
        let built = self.build_geometry_node(node, socket);
        self.visiting.remove(&node.old);
        match built? {
            Built::Existing(id) => {
                self.memo.insert(node.old, id);
                Some(id)
            }
            Built::New(built) => {
                let id = self.graph.nodes.len();
                self.graph.nodes.push(*built);
                self.memo.insert(node.old, id);
                Some(id)
            }
        }
    }

    fn material_index(&mut self, node: &'f Node) -> Option<u32> {
        let socket = find_input(node, &["Material"])?;
        if !self.links_for(socket).is_empty() {
            return None;
        }
        let id = match &socket.default {
            SocketValue::Material(id) if *id != 0 => *id,
            _ => return None,
        };
        let index = if let Some(index) = self.materials.iter().position(|&m| m == id) {
            index
        } else {
            self.materials.push(id);
            self.materials.len() - 1
        };
        u32::try_from(index).ok()
    }

    fn build_geometry_node(&mut self, node: &'f Node, socket: &'f Socket) -> Option<Built> {
        match node.idname.as_str() {
            "GeometryNodeSetPosition" => {
                if !is_geometry_socket(socket) && !output_is(socket, "Geometry") {
                    return None;
                }
                let input = self.geometry_input(node, &["Geometry"])?;
                let selection = self.input_field(node, &["Selection"], 0)?;
                let position_socket = find_input(node, &["Position"])?;
                let position = if self.links_for(position_socket).is_empty() {
                    FieldExpr::Position
                } else {
                    self.input_field(node, &["Position"], 0)?
                };
                let offset = self.input_field(node, &["Offset"], 0)?;
                Some(Built::node(GpuNode::SetPosition {
                    input,
                    position,
                    offset,
                    selection,
                }))
            }
            "GeometryNodeJoinGeometry" => {
                let dest = find_geometry_input(node, &["Geometry"])?;
                let mut links = self.links_for(dest).to_vec();
                if links.is_empty() {
                    return None;
                }
                let mut keyed = Vec::with_capacity(links.len());
                for link in links.drain(..) {
                    if link.to_node != node.old || link.to_socket != dest.old {
                        return None;
                    }
                    keyed.push((self.link_sort_id(link), link));
                }
                keyed.sort_by_key(|a| std::cmp::Reverse(a.0));
                let mut inputs = Vec::with_capacity(keyed.len());
                for (_, link) in keyed {
                    inputs.push(self.decode_geometry_link(link)?);
                }
                Some(Built::node(GpuNode::JoinGeometry(inputs)))
            }
            "GeometryNodeTransform" | "GeometryNodeTransformGeometry" => {
                let input = self.geometry_input(node, &["Geometry"])?;
                let mode = if let Some(mode_socket) = find_input(node, &["Mode"]) {
                    if !self.links_for(mode_socket).is_empty() {
                        return None;
                    }
                    match &mode_socket.default {
                        SocketValue::Menu(v) | SocketValue::Int(v) => *v,
                        SocketValue::String(s) if s.eq_ignore_ascii_case("Matrix") => 1,
                        SocketValue::String(s) if s.eq_ignore_ascii_case("Components") => 0,
                        SocketValue::None => 0,
                        _ => return None,
                    }
                } else {
                    0
                };
                if mode != 0 {
                    return None;
                }
                let translation = self.constant_vector_input(node, &["Translation"], Vec3::ZERO)?;
                let rotation = self.constant_vector_input(node, &["Rotation"], Vec3::ZERO)?;
                let scale = self.constant_vector_input(node, &["Scale"], Vec3::ONE)?;
                let quat =
                    Quat::from_euler(glam::EulerRot::ZYX, rotation.z, rotation.y, rotation.x);
                let transform = Mat4::from_translation(translation)
                    * Mat4::from_quat(quat)
                    * Mat4::from_scale(scale);
                Some(Built::node(GpuNode::TransformGeometry { input, transform }))
            }
            "GeometryNodeMeshCube" => {
                let size = self.constant_vector_input(node, &["Size"], Vec3::ONE)?;
                for (id, alt) in [
                    ("Vertices X", "Vertices_X"),
                    ("Vertices Y", "Vertices_Y"),
                    ("Vertices Z", "Vertices_Z"),
                ] {
                    if self.constant_int_or(node, &[id, alt], 2)? != 2 {
                        return None;
                    }
                }
                Some(Built::node(GpuNode::MeshPrimitive(MeshPrimitive::Cube {
                    size,
                })))
            }
            "GeometryNodeMeshGrid" => {
                let sx = self.constant_scalar_input(node, &["Size X", "Size_X"])?;
                let sy = self.constant_scalar_input(node, &["Size Y", "Size_Y"])?;
                let nx = self.constant_int_input(node, &["Vertices X", "Vertices_X"])?;
                let ny = self.constant_int_input(node, &["Vertices Y", "Vertices_Y"])?;
                if !(2..=1000).contains(&nx) || !(2..=1000).contains(&ny) {
                    return None;
                }
                Some(Built::node(GpuNode::MeshPrimitive(MeshPrimitive::Grid {
                    vertices: [nx as u32, ny as u32],
                    size: Vec2::new(sx, sy),
                })))
            }
            "GeometryNodeMeshUVSphere" => {
                let segments = self.constant_int_input(node, &["Segments"])?;
                let rings = self.constant_int_input(node, &["Rings"])?;
                let radius = self.constant_scalar_input(node, &["Radius"])?;
                if !(3..=1024).contains(&segments) || !(2..=1024).contains(&rings) {
                    return None;
                }
                Some(Built::node(GpuNode::MeshPrimitive(
                    MeshPrimitive::UVSphere {
                        segments: segments as u32,
                        rings: rings as u32,
                        radius,
                    },
                )))
            }
            "GeometryNodeMeshIcoSphere" => {
                let radius = self.constant_scalar_input(node, &["Radius"])?;
                let subdivisions = self.constant_int_input(node, &["Subdivisions"])?;
                if !(1..=7).contains(&subdivisions) {
                    return None;
                }
                Some(Built::node(GpuNode::MeshPrimitive(
                    MeshPrimitive::IcoSphere {
                        subdivisions: subdivisions as u32,
                        radius,
                    },
                )))
            }
            "GeometryNodeMeshCylinder" => {
                let vertices = self.constant_int_input(node, &["Vertices"])?;
                let side = self.constant_int_or(node, &["Side Segments", "Side_Segments"], 1)?;
                let fill = self.constant_int_or(node, &["Fill Segments", "Fill_Segments"], 1)?;
                let radius = self.constant_scalar_input(node, &["Radius"])?;
                let depth = self.constant_scalar_input(node, &["Depth"])?;
                let fill_type = self
                    .file
                    .get(node.old)
                    .and_then(|v| v.follow("storage"))
                    .map_or(1, |s| s.int("fill_type"));
                if !(3..=512).contains(&vertices) || side != 1 || fill != 1 || fill_type != 1 {
                    return None;
                }
                Some(Built::node(GpuNode::MeshPrimitive(
                    MeshPrimitive::Cylinder {
                        vertices: vertices as u32,
                        radius,
                        depth,
                    },
                )))
            }
            "GeometryNodeMeshCone" => {
                let vertices = self.constant_int_input(node, &["Vertices"])?;
                let side = self.constant_int_or(node, &["Side Segments", "Side_Segments"], 1)?;
                let fill = self.constant_int_or(node, &["Fill Segments", "Fill_Segments"], 1)?;
                let radius_top = self.constant_scalar_input(node, &["Radius Top", "Radius_Top"])?;
                let radius_bottom =
                    self.constant_scalar_input(node, &["Radius Bottom", "Radius_Bottom"])?;
                let depth = self.constant_scalar_input(node, &["Depth"])?;
                let fill_type = self
                    .file
                    .get(node.old)
                    .and_then(|v| v.follow("storage"))
                    .map_or(1, |s| s.int("fill_type"));
                if !(3..=512).contains(&vertices) || side != 1 || fill != 1 || fill_type != 1 {
                    return None;
                }
                Some(Built::node(GpuNode::MeshPrimitive(MeshPrimitive::Cone {
                    vertices: vertices as u32,
                    radius_bottom,
                    radius_top,
                    depth,
                })))
            }
            "GeometryNodeMeshTorus" => {
                let major_segments =
                    self.constant_int_input(node, &["Major Segments", "Major_Segments"])?;
                let minor_segments =
                    self.constant_int_input(node, &["Minor Segments", "Minor_Segments"])?;
                let major_radius =
                    self.constant_scalar_input(node, &["Major Radius", "Major_Radius"])?;
                let minor_radius =
                    self.constant_scalar_input(node, &["Minor Radius", "Minor_Radius"])?;
                if !(3..=1024).contains(&major_segments) || !(3..=1024).contains(&minor_segments) {
                    return None;
                }
                Some(Built::node(GpuNode::MeshPrimitive(MeshPrimitive::Torus {
                    major_segments: major_segments as u32,
                    minor_segments: minor_segments as u32,
                    major_radius,
                    minor_radius,
                })))
            }
            "GeometryNodeSubdivideMesh" => {
                let input = self.geometry_input(node, &["Mesh", "Geometry"])?;
                let level = self.constant_int_input(node, &["Level"])?;
                if !(0..=15).contains(&level) {
                    return None;
                }
                Some(Built::node(GpuNode::SubdivideMesh {
                    input,
                    levels: level as u32,
                }))
            }
            "GeometryNodeSetMaterial" => {
                let input = self.geometry_input(node, &["Geometry"])?;
                let selection = self.constant_bool_input(node, &["Selection"])?;
                if !selection {
                    return Some(Built::Existing(input));
                }
                let material = self.material_index(node)?;
                Some(Built::node(GpuNode::SetMaterial { input, material }))
            }
            "GeometryNodeSetShadeSmooth" => {
                if node.custom1 != 2 {
                    return None;
                }
                let input = self.geometry_input(node, &["Geometry", "Mesh"])?;
                let selection = self.constant_bool_input(node, &["Selection"])?;
                if !selection {
                    return Some(Built::Existing(input));
                }
                let smooth = self.constant_bool_input(node, &["Shade Smooth", "Shade_Smooth"])?;
                Some(Built::node(GpuNode::SetShadeSmooth { input, smooth }))
            }
            "GeometryNodeInstanceOnPoints" => {
                if !output_is(socket, "Instances") && !is_geometry_socket(socket) {
                    return None;
                }
                let points = self.geometry_input(node, &["Points"])?;
                let prototype = self.geometry_input(node, &["Instance"])?;
                let selection = self.constant_bool_input(node, &["Selection"])?;
                if !selection {
                    return None;
                }
                let pick = self.constant_bool_input(node, &["Pick Instance", "Pick_Instance"])?;
                if pick {
                    return None;
                }
                let rotation = self.constant_vector_input(node, &["Rotation"], Vec3::ZERO)?;
                let scale = self.constant_vector_input(node, &["Scale"], Vec3::ONE)?;
                let quat =
                    Quat::from_euler(glam::EulerRot::ZYX, rotation.z, rotation.y, rotation.x);
                let transform = Mat4::from_quat(quat) * Mat4::from_scale(scale);
                Some(Built::node(GpuNode::InstanceOnPoints {
                    points,
                    prototype,
                    transform,
                }))
            }
            "GeometryNodeRealizeInstances" => {
                let input = self.geometry_input(node, &["Geometry"])?;
                let selection = self.constant_bool_input(node, &["Selection"])?;
                if !selection {
                    return None;
                }
                let realize_all =
                    self.constant_bool_or(node, &["Realize All", "Realize_All"], true)?;
                let depth = self.constant_int_or(node, &["Depth"], 0)?;
                if !realize_all && depth < 1 {
                    return None;
                }
                if !matches!(&self.graph.nodes[input], GpuNode::InstanceOnPoints { .. }) {
                    return Some(Built::Existing(input));
                }
                Some(Built::node(GpuNode::RealizeInstances { input }))
            }
            _ => None,
        }
    }

    fn finish(mut self, output_node: &'f Node) -> Option<Decoded> {
        let socket = find_geometry_input(output_node, &["Geometry"])?;
        if output_node.inputs.first()?.old != socket.old {
            return None;
        }
        let links = self.links_for(socket).to_vec();
        if links.len() != 1 {
            return None;
        }
        let link = links[0];
        if link.to_node != output_node.old || link.to_socket != socket.old {
            return None;
        }
        let output = self.decode_geometry_link(link)?;
        self.graph.output = output;
        Some(Decoded {
            graph: self.graph,
            materials: self.materials,
        })
    }
}

fn decode_tree<'f, 'a>(file: &'f Blend<'a>, tree: &'f NodeTree) -> Option<Decoded> {
    let mut outputs = tree
        .nodes
        .iter()
        .filter(|node| node.idname == "NodeGroupOutput");
    let output = outputs.next()?;
    if outputs.next().is_some() {
        return None;
    }
    let decoder = Decoder::new(file, tree)?;
    decoder.finish(output)
}

fn decode_modifier(file: &Blend<'_>, modifier: u64) -> Option<Decoded> {
    let raw = file.get(modifier)?;
    let group_pointer = raw.ptr("node_group");
    if group_pointer == 0 {
        return None;
    }
    let group = file
        .get(group_pointer)
        .filter(|value| value.ty() == "bNodeTree")?;
    if group.ptr("adt") != 0 {
        return None;
    }
    let tree = NodeTree::from_value(group);
    decode_tree(file, &tree)
}

fn build_input(engine: &Engine, mesh: &BlendMesh, slot_count: usize) -> Result<GeoMesh> {
    ensure!(
        mesh.positions
            .iter()
            .flatten()
            .all(|value| value.is_finite()),
        "non-finite geometry-nodes input position"
    );
    let corner_count = mesh.corner_verts.len();
    if corner_count == 0 && mesh.face_offsets.len() > 1 {
        bail!("geometry-nodes input has faces without corners");
    }
    let face_count = if corner_count == 0 {
        0
    } else {
        ensure!(
            mesh.face_offsets.len() >= 2 && mesh.face_offsets[0] == 0,
            "invalid geometry-nodes input face offsets"
        );
        mesh.face_offsets.len() - 1
    };
    if corner_count > 0 {
        ensure!(
            mesh.face_offsets.last().copied() == Some(corner_count as i32),
            "invalid geometry-nodes input face offsets"
        );
    }
    for face in 0..face_count {
        let start = mesh.face_offsets[face];
        let end = mesh.face_offsets[face + 1];
        ensure!(
            start >= 0 && end >= start && end as usize <= corner_count,
            "invalid geometry-nodes input face range"
        );
        ensure!(
            end - start >= 3,
            "geometry-nodes input face has fewer than three vertices"
        );
        for &vertex in &mesh.corner_verts[start as usize..end as usize] {
            ensure!(
                vertex >= 0 && (vertex as usize) < mesh.positions.len(),
                "geometry-nodes input index out of range"
            );
        }
    }
    // Fields consume the physical point domain. Never split a point
    // because its loops happen to lie in different UV islands.
    let positions: Vec<_> = mesh
        .positions
        .iter()
        .map(|&p| Vec3::from(p).extend(1.))
        .collect();
    let uvs: Vec<Vec2> = Vec::new();
    let indices = mesh.corner_verts.iter().map(|&i| i as u32).collect();
    let face_offsets = if corner_count == 0 {
        vec![0]
    } else {
        mesh.face_offsets.iter().map(|&i| i as u32).collect()
    };
    let last_slot = slot_count.max(1).saturating_sub(1) as i32;
    let materials: Vec<u32> = (0..face_count)
        .map(|face| {
            mesh.material_indices
                .get(face)
                .copied()
                .unwrap_or(0)
                .max(0)
                .min(last_slot) as u32
        })
        .collect();
    let smooth: Vec<u32> = (0..face_count)
        .map(|face| u32::from(!mesh.sharp_face.get(face).copied().unwrap_or(false)))
        .collect();
    let topology = Topology {
        indices,
        face_offsets,
    };
    GeoMesh::from_parts(
        engine,
        engine.upload(&positions)?,
        engine.upload(&uvs)?,
        topology,
        engine.upload(&materials)?,
        engine.upload(&smooth)?,
    )
}

fn graph_uses_input(graph: &NodeGraph) -> bool {
    if graph.output == 0 {
        return true;
    }
    graph.nodes.iter().skip(1).any(|node| match node {
        GpuNode::Input(_) | GpuNode::MeshPrimitive(_) => false,
        GpuNode::Modifier { input, .. }
        | GpuNode::TransformGeometry { input, .. }
        | GpuNode::SetPosition { input, .. }
        | GpuNode::SubdivideMesh { input, .. }
        | GpuNode::ExtrudeMesh { input, .. }
        | GpuNode::DistributePointsOnFaces { input, .. }
        | GpuNode::RealizeInstances { input }
        | GpuNode::MergeByDistance { input, .. }
        | GpuNode::SetShadeSmooth { input, .. }
        | GpuNode::SetMaterial { input, .. } => *input == 0,
        GpuNode::InstanceOnPoints {
            points, prototype, ..
        } => *points == 0 || *prototype == 0,
        GpuNode::JoinGeometry(inputs) => inputs.contains(&0),
    })
}

fn lower_output(engine: &Engine, mesh: &GeoMesh) -> Result<BlendMesh> {
    mesh.validate()?;
    let positions = engine.download(&mesh.positions)?;
    let uvs = engine.download(&mesh.uvs)?;
    let materials = engine.download(&mesh.materials)?;
    let smooth = engine.download(&mesh.smooth)?;
    let face_count = mesh.topology.face_count();
    ensure!(
        materials.len() == face_count && smooth.len() == face_count,
        "evaluated face attribute length mismatch"
    );
    let has_uvs = uvs.iter().any(|uv| uv.x != 0.0 || uv.y != 0.0);
    let corner_uvs: Vec<[f32; 2]> = if has_uvs {
        mesh.topology
            .indices
            .iter()
            .map(|&index| {
                let uv = uvs[index as usize];
                [uv.x, uv.y]
            })
            .collect()
    } else {
        Vec::new()
    };
    Ok(BlendMesh {
        positions: positions.iter().map(|p| [p.x, p.y, p.z]).collect(),
        corner_verts: mesh.topology.indices.iter().map(|&i| i as i32).collect(),
        face_offsets: mesh
            .topology
            .face_offsets
            .iter()
            .map(|&i| i as i32)
            .collect(),
        material_indices: materials.iter().map(|&m| m as i32).collect(),
        sharp_face: smooth.iter().map(|&s| s == 0).collect(),
        uvs: corner_uvs.into(),
        ..BlendMesh::default()
    })
}

// The decoder emits post-order IDs. Reserve all intermediate meshes before
// evaluation; small inputs can expand exponentially through joins, repeated
// subdivisions or instance products. Bounds include both corners and points.
fn reserve(graph: &NodeGraph, remaining: &mut usize) -> Result<()> {
    let mut sizes: Vec<usize> = Vec::with_capacity(graph.nodes.len());
    for node in &graph.nodes {
        let cost = match node {
            GpuNode::Input(m) => m.vertex_count().max(m.topology.indices.len()),
            GpuNode::MeshPrimitive(p) => match *p {
                MeshPrimitive::Cube { .. } => 24,
                MeshPrimitive::Grid {
                    vertices: [x, y], ..
                } => 4usize
                    .checked_mul(x as usize)
                    .and_then(|n| n.checked_mul(y as usize))
                    .ok_or_else(|| anyhow!("geometry node size overflow"))?,
                MeshPrimitive::UVSphere {
                    segments, rings, ..
                } => 6usize
                    .checked_mul(segments as usize)
                    .and_then(|n| n.checked_mul(rings as usize))
                    .ok_or_else(|| anyhow!("geometry node size overflow"))?,
                MeshPrimitive::IcoSphere { subdivisions, .. } => {
                    let steps = 4usize
                        .checked_pow(subdivisions.saturating_sub(1))
                        .ok_or_else(|| anyhow!("geometry node size overflow"))?;
                    60usize
                        .checked_mul(steps)
                        .ok_or_else(|| anyhow!("geometry node size overflow"))?
                }
                MeshPrimitive::Cylinder { vertices, .. } | MeshPrimitive::Cone { vertices, .. } => {
                    10usize
                        .checked_mul(vertices as usize)
                        .ok_or_else(|| anyhow!("geometry node size overflow"))?
                }
                MeshPrimitive::Torus {
                    major_segments,
                    minor_segments,
                    ..
                } => 4usize
                    .checked_mul(major_segments as usize)
                    .and_then(|n| n.checked_mul(minor_segments as usize))
                    .ok_or_else(|| anyhow!("geometry node size overflow"))?,
            },
            GpuNode::SubdivideMesh { input, levels } => {
                let factor = 4usize
                    .checked_pow(*levels)
                    .ok_or_else(|| anyhow!("geometry node size overflow"))?;
                sizes[*input]
                    .checked_mul(factor)
                    .ok_or_else(|| anyhow!("geometry node size overflow"))?
            }
            GpuNode::JoinGeometry(inputs) => inputs
                .iter()
                .fold(0usize, |n, &i| n.saturating_add(sizes[i])),
            GpuNode::InstanceOnPoints {
                points, prototype, ..
            } => sizes[*points].saturating_mul(sizes[*prototype].max(1)),
            GpuNode::SetPosition { input, .. }
            | GpuNode::SetMaterial { input, .. }
            | GpuNode::SetShadeSmooth { input, .. }
            | GpuNode::TransformGeometry { input, .. }
            | GpuNode::RealizeInstances { input } => sizes[*input],
            _ => bail!("unbounded geometry node"),
        };
        super::charge(remaining, cost)?;
        sizes.push(cost);
    }
    Ok(())
}

// Blender's GN primitives yield flat faces and an unbound UV output is
// anonymous. The engine's standalone primitives instead supply smooth
// shading and procedural UVs. Adapt those defaults at the graph boundary.
fn primitive(engine: &Engine, kind: &MeshPrimitive) -> Result<GeoMesh> {
    let mut mesh = match *kind {
        MeshPrimitive::IcoSphere {
            radius,
            subdivisions,
        } => {
            ensure!(radius.is_finite() && radius > 0., "invalid ico radius");
            let mut positions: Vec<_> = super::surface_geometry::ICO
                .iter()
                .map(|&p| Vec3::from(p) * (radius / 200.))
                .collect();
            let mut tris: Vec<_> = super::surface_geometry::FACES
                .iter()
                .map(|tri| tri.map(|i| i as u32))
                .collect();
            for _ in 1..subdivisions {
                let mut edges = HashMap::new();
                let mut midpoint = |a: u32, b: u32| {
                    *edges.entry((a.min(b), a.max(b))).or_insert_with(|| {
                        let id = positions.len() as u32;
                        positions.push(
                            (positions[a as usize] + positions[b as usize]).normalize() * radius,
                        );
                        id
                    })
                };
                let mut children = Vec::with_capacity(tris.len() * 4);
                for [a, b, c] in tris {
                    let (d, e, f) = (midpoint(a, b), midpoint(b, c), midpoint(c, a));
                    children.extend([[a, d, f], [d, b, e], [f, e, c], [d, e, f]]);
                }
                tris = children;
            }
            let mut topology = Topology::default();
            for tri in tris {
                topology.push(&tri);
            }
            GeoMesh::new(engine, &positions, topology, &[])?
        }
        _ => kind.build(engine)?,
    };
    if let MeshPrimitive::Cone { depth, .. } = *kind {
        let positions = mesh
            .positions
            .cpu()?
            .iter()
            .map(|&p| p + Vec4::Z * depth * 0.5)
            .collect::<Vec<_>>();
        mesh = mesh.with_positions(engine, engine.upload_owned(positions)?)?;
    }
    mesh.smooth = engine.upload_owned(vec![0; mesh.topology.face_count()])?;
    mesh.uvs = engine.upload_owned(vec![Vec2::ZERO; mesh.vertex_count()])?;
    Ok(mesh)
}

fn evaluate_decoded(
    slots: &[u64],
    decoded: Decoded,
    mesh: &BlendMesh,
    remaining: &mut usize,
) -> Result<BlendMesh> {
    let Decoded {
        mut graph,
        materials,
    } = decoded;
    let engine = Engine::cpu();
    let uses_input = graph_uses_input(&graph);
    let preserves = uses_input
        && graph.nodes.iter().skip(1).all(|node| {
            matches!(
                node,
                GpuNode::SetPosition { .. }
                    | GpuNode::TransformGeometry { .. }
                    | GpuNode::SetShadeSmooth { .. }
                    | GpuNode::SetMaterial { .. }
            )
        });
    if uses_input {
        let point_source = graph.nodes.iter().skip(1).all(|n| match n {
            GpuNode::InstanceOnPoints { prototype, .. } => *prototype != 0,
            GpuNode::JoinGeometry(inputs) => !inputs.contains(&0),
            GpuNode::MeshPrimitive(_) => true,
            GpuNode::SetPosition { input, .. }
            | GpuNode::TransformGeometry { input, .. }
            | GpuNode::SetShadeSmooth { input, .. }
            | GpuNode::SetMaterial { input, .. }
            | GpuNode::SubdivideMesh { input, .. } => *input != 0,
            GpuNode::RealizeInstances { input } => *input != 0,
            _ => false,
        });
        ensure!(
            preserves || point_source || (mesh.uvs.is_empty() && !mesh.sharp_edge.contains(&true)),
            "unsupported corner attribute propagation"
        );
        let input = build_input(&engine, mesh, slots.len())?;
        graph.nodes[0] = GpuNode::Input(input);
    }
    for node in &mut graph.nodes {
        if let GpuNode::SetMaterial { material, .. } = node {
            let id = *materials
                .get(*material as usize)
                .ok_or_else(|| anyhow!("invalid geometry-nodes material reference"))?;
            let slot = slots
                .iter()
                .position(|&candidate| candidate == id)
                .ok_or_else(|| anyhow!("geometry-nodes material slot is not bound"))?;
            *material = u32::try_from(slot).map_err(|_| anyhow!("material slot overflow"))?;
        }
    }
    reserve(&graph, remaining)?;
    for node in &mut graph.nodes {
        if let GpuNode::MeshPrimitive(kind) = node {
            *node = GpuNode::Input(primitive(&engine, kind)?);
        }
    }
    let value = graph.evaluate(&engine)?;
    let output = match value {
        ba_geonodes_gpu::SocketValue::Mesh(mesh) => mesh,
        ba_geonodes_gpu::SocketValue::Instances(_) => {
            bail!("unrealized geometry-nodes instances are not a mesh result")
        }
    };
    let mut result = lower_output(&engine, &output)?;
    if preserves {
        ensure!(
            result.corner_verts == mesh.corner_verts
                && result.positions.len() == mesh.positions.len(),
            "geometry nodes changed point domain"
        );
        result.uvs = mesh.uvs.clone();
        result.edges = mesh.edges.clone();
        result.corner_edges = mesh.corner_edges.clone();
        result.sharp_edge = mesh.sharp_edge.clone();
        result.vertex_groups = mesh.vertex_groups.clone();
        result.weights = mesh.weights.clone();
    }
    Ok(result)
}

/// Decode and evaluate a connected constant geometry-nodes chain on the mesh of
/// the object at the saved frame. None means the graph is outside this local
/// evaluator and the caller should try the next native path.
pub(super) fn evaluate(
    file: &Blend<'_>,
    object: &Object,
    modifier: u64,
    mesh: &BlendMesh,
    remaining: &mut usize,
) -> Option<Result<BlendMesh>> {
    let decoded = decode_modifier(file, modifier)?;
    let slots: Vec<u64> = object
        .material_slots
        .iter()
        .map(|slot| slot.material)
        .collect();
    Some(evaluate_decoded(&slots, decoded, mesh, remaining))
}

/// Expose material IDs referenced by supported GeometryNodeSetMaterial nodes
/// to the object slot table before the mesh lowering binds its material IDs.
pub(in crate::blend_bridge) fn bind(file: &Blend<'_>, objects: &mut [Object]) {
    for object in objects {
        let mut required = Vec::new();
        for modifier in object
            .modifiers
            .iter()
            .filter(|m| m.show_render && m.kind == "NODES")
        {
            if let Some(decoded) = decode_modifier(file, modifier.old) {
                required.extend(decoded.materials);
            } else if let Some(materials) = super::nodes_mesh::materials(file, modifier.old) {
                required.extend(materials);
            }
        }
        if required.is_empty() {
            continue;
        }
        // Mesh extraction already clamps stale indices to Mesh.totcol.
        // Never bind extra materials onto an incomplete object slot
        // table: they could otherwise alias a missing authored slot.
        let Some(data) = file
            .get(object.data)
            .filter(|v| v.ty() == "Mesh" && v.field("totcol").is_some())
        else {
            continue;
        };
        if data.int("totcol") > object.material_slots.len() as i64 {
            continue;
        }
        // Slot zero belongs to the untagged input and new primitives.
        // A failed graph must not recolor the authored fallback.
        if object.material_slots.is_empty() {
            object.material_slots.push(MaterialSlot {
                index: 0,
                material: 0,
                name: String::new(),
                linked_to_object: false,
            });
        }
        for id in required {
            if object.material_slots.iter().any(|slot| slot.material == id) {
                continue;
            }
            if id != 0 && file.get(id).is_none_or(|v| v.ty() != "Material") {
                continue;
            }
            object.material_slots.push(MaterialSlot {
                index: object.material_slots.len(),
                material: id,
                name: String::new(),
                linked_to_object: false,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_data_abi::blend::Compression;
    use ba_data_abi::blend::writer;

    fn socket(
        old: u64,
        identifier: &str,
        type_code: i32,
        default: SocketValue,
        input: bool,
    ) -> Socket {
        Socket {
            old,
            identifier: identifier.to_string(),
            name: identifier.to_string(),
            idname: match type_code {
                SOCK_GEOMETRY => "NodeSocketGeometry".into(),
                1 => "NodeSocketVector".into(),
                4 => "NodeSocketBool".into(),
                6 | 15 => "NodeSocketInt".into(),
                13 => "NodeSocketMaterial".into(),
                _ => "NodeSocketFloat".into(),
            },
            type_code,
            flag: 0,
            in_out: if input { 1 } else { 2 },
            is_input: input,
            is_output: !input,
            linked: false,
            default,
        }
    }

    fn node(old: u64, idname: &str, inputs: Vec<Socket>, outputs: Vec<Socket>) -> Node {
        Node {
            old,
            name: format!("node_{old}"),
            idname: idname.to_string(),
            label: String::new(),
            node_type: 0,
            identifier: old as i32,
            flag: 0,
            location: [0.0; 2],
            width: 0.0,
            height: 0.0,
            custom1: 0,
            custom2: 0,
            custom3: 0.0,
            custom4: 0.0,
            id: 0,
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
        }
    }

    fn link(
        old: u64,
        from_node: u64,
        from_socket: u64,
        to_node: u64,
        to_socket: u64,
        order: i32,
    ) -> Link {
        Link {
            old,
            from_node,
            to_node,
            from_socket,
            to_socket,
            from_node_name: String::new(),
            to_node_name: String::new(),
            from_socket_name: String::new(),
            to_socket_name: String::new(),
            from_socket_identifier: String::new(),
            to_socket_identifier: String::new(),
            flag: 0,
            multi_input_index: order,
            muted: false,
        }
    }

    fn tree(nodes: Vec<Node>, links: Vec<Link>) -> NodeTree {
        NodeTree {
            old: 1,
            name: "GNTest".into(),
            idname: "GeometryNodeTree".into(),
            description: String::new(),
            tree_type: 3,
            owner_id: 0,
            nodes,
            links,
        }
    }

    fn run(tree: &NodeTree, slots: &[u64], mesh: &BlendMesh) -> Option<Result<BlendMesh>> {
        let bytes = writer::Scene::default().encode(Compression::Raw).unwrap();
        let file = Blend::parse(&bytes).unwrap();
        let decoded = decode_tree(&file, tree)?;
        let mut remaining = 1_000_000;
        Some(evaluate_decoded(slots, decoded, mesh, &mut remaining))
    }

    fn cube(old: u64, in_old: u64, out_old: u64) -> Node {
        node(
            old,
            "GeometryNodeMeshCube",
            vec![
                socket(
                    in_old,
                    "Size",
                    1,
                    SocketValue::Vector([1.0, 1.0, 1.0, 0.0]),
                    true,
                ),
                socket(in_old + 1, "Vertices X", 6, SocketValue::Int(2), true),
                socket(in_old + 2, "Vertices Y", 6, SocketValue::Int(2), true),
                socket(in_old + 3, "Vertices Z", 6, SocketValue::Int(2), true),
            ],
            vec![socket(
                out_old,
                "Mesh",
                SOCK_GEOMETRY,
                SocketValue::None,
                false,
            )],
        )
    }

    fn grid_2x2(old: u64, in_old: u64, out_old: u64) -> Node {
        node(
            old,
            "GeometryNodeMeshGrid",
            vec![
                socket(in_old, "Size X", 0, SocketValue::Float(1.0), true),
                socket(in_old + 1, "Size Y", 0, SocketValue::Float(1.0), true),
                socket(in_old + 2, "Vertices X", 6, SocketValue::Int(2), true),
                socket(in_old + 3, "Vertices Y", 6, SocketValue::Int(2), true),
            ],
            vec![socket(
                out_old,
                "Mesh",
                SOCK_GEOMETRY,
                SocketValue::None,
                false,
            )],
        )
    }

    #[test]
    fn cube_set_position_set_material_shade_smooth() {
        let cube_node = cube(1, 101, 105);
        let combine = node(
            2,
            "ShaderNodeCombineXYZ",
            vec![
                socket(201, "X", 0, SocketValue::Float(1.0), true),
                socket(202, "Y", 0, SocketValue::Float(2.0), true),
                socket(203, "Z", 0, SocketValue::Float(3.0), true),
            ],
            vec![socket(204, "Vector", 1, SocketValue::None, false)],
        );
        let set_position = node(
            3,
            "GeometryNodeSetPosition",
            vec![
                socket(301, "Geometry", SOCK_GEOMETRY, SocketValue::None, true),
                socket(302, "Selection", 4, SocketValue::Bool(true), true),
                socket(303, "Position", 1, SocketValue::Vector([0.0; 4]), true),
                socket(304, "Offset", 1, SocketValue::Vector([0.0; 4]), true),
            ],
            vec![socket(
                305,
                "Geometry",
                SOCK_GEOMETRY,
                SocketValue::None,
                false,
            )],
        );
        let set_material = node(
            4,
            "GeometryNodeSetMaterial",
            vec![
                socket(401, "Geometry", SOCK_GEOMETRY, SocketValue::None, true),
                socket(402, "Selection", 4, SocketValue::Bool(true), true),
                socket(403, "Material", 13, SocketValue::Material(0x99), true),
            ],
            vec![socket(
                404,
                "Geometry",
                SOCK_GEOMETRY,
                SocketValue::None,
                false,
            )],
        );
        let mut set_shade = node(
            5,
            "GeometryNodeSetShadeSmooth",
            vec![
                socket(501, "Geometry", SOCK_GEOMETRY, SocketValue::None, true),
                socket(502, "Selection", 4, SocketValue::Bool(true), true),
                socket(503, "Shade Smooth", 4, SocketValue::Bool(false), true),
            ],
            vec![socket(
                504,
                "Geometry",
                SOCK_GEOMETRY,
                SocketValue::None,
                false,
            )],
        );
        set_shade.custom1 = 2;
        let output = node(
            6,
            "NodeGroupOutput",
            vec![socket(
                601,
                "Geometry",
                SOCK_GEOMETRY,
                SocketValue::None,
                true,
            )],
            vec![],
        );
        let t = tree(
            vec![
                output,
                set_shade,
                set_material,
                set_position,
                combine,
                cube_node,
            ],
            vec![
                link(1, 1, 105, 3, 301, 0),
                link(2, 2, 204, 3, 304, 0),
                link(3, 3, 305, 4, 401, 0),
                link(4, 4, 404, 5, 501, 0),
                link(5, 5, 504, 6, 601, 0),
            ],
        );
        let mesh = run(&t, &[0x10, 0x99], &BlendMesh::default())
            .unwrap()
            .unwrap();
        assert_eq!(mesh.positions.len(), 8);
        assert_eq!(mesh.face_count(), 6);
        let min_x = mesh
            .positions
            .iter()
            .map(|p| p[0])
            .fold(f32::INFINITY, f32::min);
        let max_x = mesh
            .positions
            .iter()
            .map(|p| p[0])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!((min_x - 0.5).abs() < 1e-6);
        assert!((max_x - 1.5).abs() < 1e-6);
        assert!(mesh.material_indices.iter().all(|&m| m == 1));
        assert!(mesh.sharp_face.iter().all(|&v| v));
    }

    #[test]
    fn transform_join_orders_multi_input_branches() {
        let cube_node = cube(1, 101, 105);
        let transform = node(
            2,
            "GeometryNodeTransform",
            vec![
                socket(201, "Geometry", SOCK_GEOMETRY, SocketValue::None, true),
                socket(202, "Mode", 15, SocketValue::Menu(0), true),
                socket(
                    203,
                    "Translation",
                    1,
                    SocketValue::Vector([1.0, 0.0, 0.0, 0.0]),
                    true,
                ),
                socket(204, "Rotation", 1, SocketValue::None, true),
                socket(
                    205,
                    "Scale",
                    1,
                    SocketValue::Vector([1.0, 1.0, 1.0, 0.0]),
                    true,
                ),
            ],
            vec![socket(
                206,
                "Geometry",
                SOCK_GEOMETRY,
                SocketValue::None,
                false,
            )],
        );
        let grid = grid_2x2(3, 301, 305);
        let join = node(
            4,
            "GeometryNodeJoinGeometry",
            vec![socket(
                401,
                "Geometry",
                SOCK_GEOMETRY,
                SocketValue::None,
                true,
            )],
            vec![socket(
                402,
                "Geometry",
                SOCK_GEOMETRY,
                SocketValue::None,
                false,
            )],
        );
        let output = node(
            5,
            "NodeGroupOutput",
            vec![socket(
                501,
                "Geometry",
                SOCK_GEOMETRY,
                SocketValue::None,
                true,
            )],
            vec![],
        );
        let t = tree(
            vec![output, join, grid, transform, cube_node],
            vec![
                link(1, 1, 105, 2, 201, 0),
                link(2, 3, 305, 4, 401, 0),
                link(3, 2, 206, 4, 401, 1),
                link(4, 4, 402, 5, 501, 0),
            ],
        );
        let mesh = run(&t, &[0], &BlendMesh::default()).unwrap().unwrap();
        assert_eq!(mesh.positions.len(), 12);
        assert_eq!(mesh.face_count(), 7);
        assert!((mesh.positions[0][0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn instance_on_points_realize_instances() {
        let grid = grid_2x2(1, 101, 105);
        let cube_node = cube(2, 201, 205);
        let instances = node(
            3,
            "GeometryNodeInstanceOnPoints",
            vec![
                socket(301, "Points", SOCK_GEOMETRY, SocketValue::None, true),
                socket(302, "Selection", 4, SocketValue::Bool(true), true),
                socket(303, "Instance", SOCK_GEOMETRY, SocketValue::None, true),
                socket(304, "Pick Instance", 4, SocketValue::Bool(false), true),
                socket(305, "Instance Index", 6, SocketValue::Int(0), true),
                socket(306, "Rotation", 1, SocketValue::None, true),
                socket(
                    307,
                    "Scale",
                    1,
                    SocketValue::Vector([1.0, 1.0, 1.0, 0.0]),
                    true,
                ),
            ],
            vec![socket(
                308,
                "Instances",
                SOCK_GEOMETRY,
                SocketValue::None,
                false,
            )],
        );
        let realize = node(
            4,
            "GeometryNodeRealizeInstances",
            vec![
                socket(401, "Geometry", SOCK_GEOMETRY, SocketValue::None, true),
                socket(402, "Selection", 4, SocketValue::Bool(true), true),
                socket(403, "Realize All", 4, SocketValue::Bool(true), true),
                socket(404, "Depth", 6, SocketValue::Int(0), true),
            ],
            vec![socket(
                405,
                "Geometry",
                SOCK_GEOMETRY,
                SocketValue::None,
                false,
            )],
        );
        let output = node(
            5,
            "NodeGroupOutput",
            vec![socket(
                501,
                "Geometry",
                SOCK_GEOMETRY,
                SocketValue::None,
                true,
            )],
            vec![],
        );
        let t = tree(
            vec![output, realize, instances, cube_node, grid],
            vec![
                link(1, 1, 105, 3, 301, 0),
                link(2, 2, 205, 3, 303, 0),
                link(3, 3, 308, 4, 401, 0),
                link(4, 4, 405, 5, 501, 0),
            ],
        );
        let mesh = run(&t, &[0], &BlendMesh::default()).unwrap().unwrap();
        assert_eq!(mesh.positions.len(), 32);
        assert_eq!(mesh.face_count(), 24);
    }

    #[test]
    fn position_field_and_vector_math_offset() {
        let group_input = node(
            1,
            "NodeGroupInput",
            vec![],
            vec![socket(
                101,
                "Geometry",
                SOCK_GEOMETRY,
                SocketValue::None,
                false,
            )],
        );
        let multiply = node(
            2,
            "ShaderNodeVectorMath",
            vec![
                socket(201, "Vector", 1, SocketValue::Vector([0.0; 4]), true),
                socket(
                    202,
                    "Vector_001",
                    1,
                    SocketValue::Vector([0.0, 1.0, 0.0, 0.0]),
                    true,
                ),
            ],
            vec![socket(203, "Vector", 1, SocketValue::None, false)],
        );
        let mut multiply = multiply;
        multiply.custom1 = 2;
        let input_position = node(
            3,
            "GeometryNodeInputPosition",
            vec![],
            vec![socket(301, "Position", 1, SocketValue::None, false)],
        );
        let set_position = node(
            4,
            "GeometryNodeSetPosition",
            vec![
                socket(401, "Geometry", SOCK_GEOMETRY, SocketValue::None, true),
                socket(402, "Selection", 4, SocketValue::Bool(true), true),
                socket(403, "Position", 1, SocketValue::Vector([0.0; 4]), true),
                socket(404, "Offset", 1, SocketValue::Vector([0.0; 4]), true),
            ],
            vec![socket(
                405,
                "Geometry",
                SOCK_GEOMETRY,
                SocketValue::None,
                false,
            )],
        );
        let output = node(
            5,
            "NodeGroupOutput",
            vec![socket(
                501,
                "Geometry",
                SOCK_GEOMETRY,
                SocketValue::None,
                true,
            )],
            vec![],
        );
        let t = tree(
            vec![output, set_position, input_position, multiply, group_input],
            vec![
                link(1, 1, 101, 4, 401, 0),
                link(2, 3, 301, 2, 201, 0),
                link(3, 2, 203, 4, 404, 0),
                link(4, 4, 405, 5, 501, 0),
            ],
        );
        let source = BlendMesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [2.0, 0.0, 1.0]],
            corner_verts: vec![0, 1, 2],
            face_offsets: vec![0, 3],
            material_indices: vec![0],
            sharp_face: vec![false],
            ..BlendMesh::default()
        };
        let mesh = run(&t, &[0], &source).unwrap().unwrap();
        assert_eq!(mesh.positions.len(), 3);
        assert_eq!(mesh.positions[1], [1.0, 4.0, 3.0]);
        assert_eq!(mesh.positions[2], [2.0, 0.0, 1.0]);
    }
}
