//! Bounded native evaluation for a saved geometry-nodes wave tube:
//! Mesh Line -> math field -> Set Position -> Mesh to Curve -> Curve to Mesh
//! (radius circle profile, optional caps) -> Set Material.
//!
//! Every node, link, socket default and storage enum on the path is checked.
//! Anything outside this subset returns None so the caller can fail closed.

use ba_data_abi::blend::{
    Blend,
    material::{Link, Node, NodeTree, Socket, SocketValue},
    mesh::Mesh,
};
use glam::Vec3;
use std::collections::{HashMap, HashSet};

fn charge(remaining: &mut usize, work: usize) -> Option<()> {
    *remaining = remaining.checked_sub(work)?;
    Some(())
}

fn input<'a>(node: &'a Node, name: &str) -> Option<&'a Socket> {
    node.inputs
        .iter()
        .find(|s| s.identifier == name)
        .or_else(|| node.inputs.iter().find(|s| s.name == name))
}

fn output_is(socket: &Socket, name: &str) -> bool {
    socket.identifier == name || socket.name == name
}

fn socket_float(socket: &Socket) -> Option<f32> {
    match &socket.default {
        SocketValue::Float(value) if value.is_finite() => Some(*value),
        _ => None,
    }
}

fn socket_int(socket: &Socket) -> Option<i64> {
    match &socket.default {
        SocketValue::Int(value) => Some(i64::from(*value)),
        _ => None,
    }
}

fn socket_bool(socket: &Socket) -> Option<bool> {
    match &socket.default {
        SocketValue::Bool(value) => Some(*value),
        SocketValue::Int(value) => Some(*value != 0),
        _ => None,
    }
}

fn socket_vector(socket: &Socket) -> Option<[f32; 3]> {
    match &socket.default {
        SocketValue::Vector(value) | SocketValue::Color(value) => {
            let v = [value[0], value[1], value[2]];
            v.iter().all(|x| x.is_finite()).then_some(v)
        }
        _ => None,
    }
}

struct Reader<'a> {
    tree: &'a NodeTree,
    nodes: HashMap<u64, &'a Node>,
    used_links: HashSet<u64>,
    used_nodes: HashSet<u64>,
    active: HashSet<(u64, u64)>,
}

impl<'a> Reader<'a> {
    fn linked(&self, socket: &Socket) -> bool {
        let tree: &'a NodeTree = self.tree;
        tree.links.iter().any(|link| link.to_socket == socket.old)
    }

    fn take_link_for(
        &mut self,
        dest: &'a Node,
        socket: &'a Socket,
    ) -> Option<(&'a Node, &'a Socket)> {
        let tree: &'a NodeTree = self.tree;
        let mut found: Option<&'a Link> = None;
        for link in &tree.links {
            if link.to_socket == socket.old {
                if found.is_some() {
                    return None;
                }
                found = Some(link);
            }
        }
        let link = found?;
        if link.muted || link.to_node != dest.old || link.to_socket != socket.old {
            return None;
        }
        self.used_links.insert(link.old);
        let from_node = self.nodes.get(&link.from_node).copied()?;
        let from_socket = from_node
            .outputs
            .iter()
            .find(|s| s.old == link.from_socket)?;
        Some((from_node, from_socket))
    }

    fn take_input(&mut self, node: &'a Node, name: &str) -> Option<(&'a Node, &'a Socket)> {
        let socket = input(node, name)?;
        self.take_link_for(node, socket)
    }

    fn unlinked(&self, node: &'a Node, name: &str) -> Option<&'a Socket> {
        let socket = input(node, name)?;
        let tree: &'a NodeTree = self.tree;
        if tree.links.iter().any(|link| link.to_socket == socket.old) {
            return None;
        }
        Some(socket)
    }
}

#[derive(Clone, Copy)]
enum MathOp {
    Add,
    Subtract,
    Multiply,
    Divide,
    Sine,
    Cosine,
}

#[derive(Clone)]
enum ScalarField {
    Constant(f32),
    Component(Box<VectorField>, usize),
    Math {
        op: MathOp,
        a: Box<ScalarField>,
        b: Box<ScalarField>,
    },
}

#[derive(Clone)]
enum VectorField {
    Position,
    Constant([f32; 3]),
    Combine(Box<ScalarField>, Box<ScalarField>, Box<ScalarField>),
}

impl ScalarField {
    fn evaluate(&self, position: Vec3) -> f32 {
        match self {
            Self::Constant(value) => *value,
            Self::Component(vector, axis) => vector.evaluate(position)[*axis],
            Self::Math { op, a, b } => {
                let a = a.evaluate(position);
                let b = b.evaluate(position);
                match op {
                    MathOp::Add => a + b,
                    MathOp::Subtract => a - b,
                    MathOp::Multiply => a * b,
                    MathOp::Divide => {
                        if b == 0. {
                            0.
                        } else {
                            a / b
                        }
                    }
                    MathOp::Sine => a.sin(),
                    MathOp::Cosine => a.cos(),
                }
            }
        }
    }
}

impl VectorField {
    fn evaluate(&self, position: Vec3) -> Vec3 {
        match self {
            Self::Position => position,
            Self::Constant(value) => Vec3::from_array(*value),
            Self::Combine(x, y, z) => Vec3::new(
                x.evaluate(position),
                y.evaluate(position),
                z.evaluate(position),
            ),
        }
    }
}

fn vector_input<'a>(
    reader: &mut Reader<'a>,
    node: &'a Node,
    name: &str,
    depth: usize,
) -> Option<VectorField> {
    let socket = input(node, name)?;
    if reader.linked(socket) {
        let (source, source_socket) = reader.take_link_for(node, socket)?;
        compile_vector(reader, source, source_socket, depth)
    } else {
        Some(VectorField::Constant(socket_vector(socket)?))
    }
}

fn scalar_input<'a>(
    reader: &mut Reader<'a>,
    node: &'a Node,
    name: &str,
    depth: usize,
) -> Option<ScalarField> {
    let socket = input(node, name)?;
    if reader.linked(socket) {
        let (source, source_socket) = reader.take_link_for(node, socket)?;
        compile_scalar(reader, source, source_socket, depth)
    } else {
        Some(ScalarField::Constant(socket_float(socket)?))
    }
}

fn compile_vector<'a>(
    reader: &mut Reader<'a>,
    node: &'a Node,
    socket: &'a Socket,
    depth: usize,
) -> Option<VectorField> {
    let key = (node.old, socket.old);
    if !reader.active.insert(key) {
        return None;
    }
    let field = compile_vector_inner(reader, node, socket, depth);
    reader.active.remove(&key);
    field
}

fn compile_vector_inner<'a>(
    reader: &mut Reader<'a>,
    node: &'a Node,
    socket: &'a Socket,
    depth: usize,
) -> Option<VectorField> {
    let _ = depth;
    let field = match node.idname.as_str() {
        "GeometryNodeInputPosition" => {
            if !output_is(socket, "Position") {
                return None;
            }
            reader.used_nodes.insert(node.old);
            VectorField::Position
        }
        "ShaderNodeCombineXYZ" => {
            if !output_is(socket, "Vector") {
                return None;
            }
            reader.used_nodes.insert(node.old);
            let x = scalar_input(reader, node, "X", depth + 1)?;
            let y = scalar_input(reader, node, "Y", depth + 1)?;
            let z = scalar_input(reader, node, "Z", depth + 1)?;
            VectorField::Combine(Box::new(x), Box::new(y), Box::new(z))
        }
        _ => return None,
    };

    Some(field)
}

fn compile_scalar<'a>(
    reader: &mut Reader<'a>,
    node: &'a Node,
    socket: &'a Socket,
    depth: usize,
) -> Option<ScalarField> {
    let key = (node.old, socket.old);
    if !reader.active.insert(key) {
        return None;
    }
    let field = compile_scalar_inner(reader, node, socket, depth);
    reader.active.remove(&key);
    field
}

fn compile_scalar_inner<'a>(
    reader: &mut Reader<'a>,
    node: &'a Node,
    socket: &'a Socket,
    depth: usize,
) -> Option<ScalarField> {
    let _ = depth;
    let field = match node.idname.as_str() {
        "ShaderNodeSeparateXYZ" => {
            let axis = if output_is(socket, "X") {
                0
            } else if output_is(socket, "Y") {
                1
            } else if output_is(socket, "Z") {
                2
            } else {
                return None;
            };
            reader.used_nodes.insert(node.old);
            let vector = vector_input(reader, node, "Vector", depth + 1)?;
            ScalarField::Component(Box::new(vector), axis)
        }
        "ShaderNodeMath" => {
            if !output_is(socket, "Value") || node.custom2 != 0 {
                return None;
            }
            let op = match node.custom1 {
                0 => MathOp::Add,
                1 => MathOp::Subtract,
                2 => MathOp::Multiply,
                3 => MathOp::Divide,
                4 => MathOp::Sine,
                5 => MathOp::Cosine,
                _ => return None,
            };
            reader.used_nodes.insert(node.old);
            let a = scalar_input(reader, node, "Value", depth + 1)?;
            let b = match op {
                MathOp::Sine | MathOp::Cosine => ScalarField::Constant(0.0),
                _ => scalar_input(reader, node, "Value_001", depth + 1)?,
            };
            ScalarField::Math {
                op,
                a: Box::new(a),
                b: Box::new(b),
            }
        }
        _ => return None,
    };

    Some(field)
}

fn normalize(v: Vec3) -> Vec3 {
    let length = v.length();
    if length > 0.0 && length.is_finite() {
        v / length
    } else {
        Vec3::ZERO
    }
}

fn delta_dir(position: Vec3, next: Vec3) -> Option<Vec3> {
    let delta = next - position;
    let length = delta.length();
    (length >= 1e-9).then(|| delta / length)
}

fn direction_bisect(position: Vec3, next: Vec3, other_dir: &mut Vec3, is_equal: &mut bool) -> Vec3 {
    let epsilon = 1e-9f32;
    let previous_equal = *is_equal;
    let next_delta = next - position;
    let next_length = next_delta.length();
    *is_equal = next_length < epsilon;
    if *is_equal {
        return *other_dir;
    }
    let previous_dir = *other_dir;
    *other_dir = next_delta / next_length;
    if previous_equal {
        return *other_dir;
    }
    let tangent = previous_dir + *other_dir;
    let length = tangent.length();
    if length < 0.6627619 {
        if length < 2e-7 {
            return *other_dir;
        }
        let binormal = other_dir.cross(previous_dir);
        let normal = *other_dir - previous_dir;
        return normalize(binormal.cross(normal));
    }
    tangent / length
}

fn open_tangents(positions: &[Vec3]) -> Option<Vec<Vec3>> {
    let count = positions.len();
    if count < 2 {
        return None;
    }
    let mut tangents = vec![Vec3::ZERO; count];
    let mut first_valid = None;
    for i in 0..count - 1 {
        if let Some(direction) = delta_dir(positions[i], positions[i + 1]) {
            tangents[i] = direction;
            first_valid = Some(i);
            break;
        }
    }
    let Some(first) = first_valid else {
        return Some(vec![Vec3::Z; count]);
    };
    let mut previous_delta = tangents[first];
    tangents[..first].fill(previous_delta);
    let mut previous_equal = false;
    for i in first + 1..count - 1 {
        tangents[i] = direction_bisect(
            positions[i],
            positions[i + 1],
            &mut previous_delta,
            &mut previous_equal,
        );
    }
    tangents[count - 1] =
        delta_dir(positions[count - 2], positions[count - 1]).unwrap_or(previous_delta);
    Some(tangents)
}

fn angle_normalized(a: Vec3, b: Vec3) -> f32 {
    if a.dot(b) >= 0.0 {
        2.0 * ((a - b).length() / 2.0).clamp(-1.0, 1.0).asin()
    } else {
        std::f32::consts::PI - 2.0 * ((a + b).length() / 2.0).clamp(-1.0, 1.0).asin()
    }
}

fn rotate_direction_around_axis(direction: Vec3, axis: Vec3, angle: f32) -> Vec3 {
    if angle == 0.0 || direction.length() <= f32::EPSILON {
        return direction;
    }
    let axis_scaled = axis * direction.dot(axis);
    let diff = direction - axis_scaled;
    let cross = axis.cross(diff);
    axis_scaled + diff * angle.cos() + cross * angle.sin()
}

fn next_normal(last_normal: Vec3, last_tangent: Vec3, current_tangent: Vec3) -> Vec3 {
    if last_tangent == Vec3::ZERO || current_tangent == Vec3::ZERO {
        return last_normal;
    }
    let angle = angle_normalized(last_tangent, current_tangent);
    if angle != 0.0 {
        let axis = normalize(last_tangent.cross(current_tangent));
        if axis != Vec3::ZERO {
            return normalize(rotate_direction_around_axis(last_normal, axis, angle));
        }
    }
    last_normal
}

fn open_normals_minimum(tangents: &[Vec3]) -> Vec<Vec3> {
    let mut normals = vec![Vec3::ZERO; tangents.len()];
    if normals.is_empty() {
        return normals;
    }
    let epsilon = 1e-4f32;
    let first = tangents[0];
    normals[0] = if first.x.abs() + first.y.abs() < epsilon {
        Vec3::X
    } else {
        normalize(Vec3::new(first.y, -first.x, 0.0))
    };
    for i in 1..normals.len() {
        normals[i] = next_normal(normals[i - 1], tangents[i - 1], tangents[i]);
    }
    normals
}

pub(super) fn evaluate(
    file: &Blend<'_>,
    modifier: u64,
    remaining: &mut usize,
) -> Option<(Mesh, u64)> {
    let raw_modifier = file.get(modifier)?;
    let group_pointer = raw_modifier.ptr("node_group");
    if group_pointer == 0 {
        return None;
    }
    let group_value = file
        .get(group_pointer)
        .filter(|value| value.ty() == "bNodeTree")?;
    let tree = NodeTree::from_value(group_value);
    if tree.links.iter().any(|link| link.muted) {
        return None;
    }
    let link_ids: HashSet<u64> = tree.links.iter().map(|link| link.old).collect();
    if link_ids.len() != tree.links.len() {
        return None;
    }
    let mut nodes = HashMap::new();
    for node in &tree.nodes {
        if nodes.insert(node.old, node).is_some() {
            return None;
        }
    }
    let group_inputs: Vec<_> = tree
        .nodes
        .iter()
        .filter(|node| node.idname == "NodeGroupInput")
        .collect();
    let group_outputs: Vec<_> = tree
        .nodes
        .iter()
        .filter(|node| node.idname == "NodeGroupOutput")
        .collect();
    if group_inputs.len() != 1 || group_outputs.len() != 1 {
        return None;
    }
    let group_output = group_outputs[0];
    let output_geometry = input(group_output, "Geometry")?;

    let mut reader = Reader {
        tree: &tree,
        nodes,
        used_links: HashSet::new(),
        used_nodes: HashSet::new(),
        active: HashSet::new(),
    };
    reader.used_nodes.insert(group_output.old);

    let (set_material, material_output) = reader.take_link_for(group_output, output_geometry)?;
    if set_material.idname != "GeometryNodeSetMaterial" || !output_is(material_output, "Geometry") {
        return None;
    }
    reader.used_nodes.insert(set_material.old);
    let material_socket = reader.unlinked(set_material, "Material")?;
    let material_old = match &material_socket.default {
        SocketValue::Material(old) if *old != 0 => *old,
        _ => return None,
    };
    if file
        .get(material_old)
        .is_none_or(|value| value.ty() != "Material")
    {
        return None;
    }
    if !socket_bool(reader.unlinked(set_material, "Selection")?)? {
        return None;
    }

    let (curve_to_mesh, sweep_output) = reader.take_input(set_material, "Geometry")?;
    if curve_to_mesh.idname != "GeometryNodeCurveToMesh" || !output_is(sweep_output, "Mesh") {
        return None;
    }
    reader.used_nodes.insert(curve_to_mesh.old);

    let (mesh_to_curve, curve_output) = reader.take_input(curve_to_mesh, "Curve")?;
    if mesh_to_curve.idname != "GeometryNodeMeshToCurve" || !output_is(curve_output, "Curve") {
        return None;
    }
    reader.used_nodes.insert(mesh_to_curve.old);
    let (circle, circle_output) = reader.take_input(curve_to_mesh, "Profile Curve")?;
    if circle.idname != "GeometryNodeCurvePrimitiveCircle" || !output_is(circle_output, "Curve") {
        return None;
    }
    reader.used_nodes.insert(circle.old);

    let scale = socket_float(reader.unlinked(curve_to_mesh, "Scale")?)?;
    if scale < 0.0 {
        return None;
    }
    let fill_caps = socket_bool(reader.unlinked(curve_to_mesh, "Fill Caps")?)?;
    if input(curve_to_mesh, "Miter Scale").is_some()
        && socket_bool(reader.unlinked(curve_to_mesh, "Miter Scale")?)?
    {
        return None;
    }
    if input(curve_to_mesh, "Miter Scale Limit").is_some() {
        reader.unlinked(curve_to_mesh, "Miter Scale Limit")?;
    }

    let circle_raw = file.get(circle.old)?;
    let circle_storage = circle_raw
        .follow("storage")
        .filter(|storage| storage.ty() == "NodeGeometryCurvePrimitiveCircle")?;
    if circle_storage.int("mode") != 1 {
        return None;
    }
    let resolution = socket_int(reader.unlinked(circle, "Resolution")?)?;
    if resolution < 3 {
        return None;
    }
    let resolution = resolution as usize;
    let radius = socket_float(reader.unlinked(circle, "Radius")?)?;
    if radius <= 0.0 {
        return None;
    }

    if mesh_to_curve.custom1 != 0 {
        return None;
    }
    if !socket_bool(reader.unlinked(mesh_to_curve, "Selection")?)? {
        return None;
    }
    let (set_position, position_output) = reader.take_input(mesh_to_curve, "Mesh")?;
    if set_position.idname != "GeometryNodeSetPosition" || !output_is(position_output, "Geometry") {
        return None;
    }
    reader.used_nodes.insert(set_position.old);
    if !socket_bool(reader.unlinked(set_position, "Selection")?)? {
        return None;
    }
    let _position_input = reader.unlinked(set_position, "Position")?;
    let offset_socket = input(set_position, "Offset")?;
    let offset_field = if reader.linked(offset_socket) {
        let (source, source_socket) = reader.take_link_for(set_position, offset_socket)?;
        compile_vector(&mut reader, source, source_socket, 0)?
    } else {
        VectorField::Constant(socket_vector(offset_socket)?)
    };

    let (mesh_line, line_output) = reader.take_input(set_position, "Geometry")?;
    if mesh_line.idname != "GeometryNodeMeshLine" || !output_is(line_output, "Mesh") {
        return None;
    }
    reader.used_nodes.insert(mesh_line.old);
    let line_raw = file.get(mesh_line.old)?;
    let line_storage = line_raw
        .follow("storage")
        .filter(|storage| storage.ty() == "NodeGeometryMeshLine")?;
    if line_storage.int("mode") != 1 || line_storage.int("count_mode") != 0 {
        return None;
    }
    let count = socket_int(reader.unlinked(mesh_line, "Count")?)?;
    if count < 2 {
        return None;
    }
    let count = count as usize;
    let start = socket_vector(reader.unlinked(mesh_line, "Start Location")?)?;
    let line_offset = socket_vector(reader.unlinked(mesh_line, "Offset")?)?;

    for node in &tree.nodes {
        if node.idname != "NodeGroupInput" && !reader.used_nodes.contains(&node.old) {
            return None;
        }
    }
    if reader.used_links.len() != tree.links.len() {
        return None;
    }

    let main_segments = count.checked_sub(1)?;
    let verts = count.checked_mul(resolution)?;
    let tube_faces = main_segments.checked_mul(resolution)?;
    let caps = usize::from(fill_caps) * 2;
    let face_count = tube_faces.checked_add(caps)?;
    let corners = tube_faces
        .checked_mul(4)?
        .checked_add(usize::from(fill_caps) * resolution * 2)?;
    let edge_count = count
        .checked_mul(resolution)?
        .checked_add(main_segments.checked_mul(resolution)?)?;
    let work = verts.checked_add(corners)?.checked_add(edge_count)?;
    charge(remaining, work)?;

    // Mesh Line (offset mode).
    let mut main_positions = Vec::with_capacity(count);
    for i in 0..count {
        let t = i as f32;
        let p = Vec3::new(
            start[0] + line_offset[0] * t,
            start[1] + line_offset[1] * t,
            start[2] + line_offset[2] * t,
        );
        let offset = offset_field.evaluate(p);
        let result = p + offset;
        if !result.is_finite() {
            return None;
        }
        main_positions.push(result);
    }

    // Mesh to Curve: an open Mesh Line is one non-cyclic poly curve.
    let tangents = open_tangents(&main_positions)?;
    let normals = open_normals_minimum(&tangents);

    // Curve Circle (radius mode).
    let theta_step = 2.0 * std::f32::consts::PI / resolution as f32;
    let mut profile_positions = Vec::with_capacity(resolution);
    for i in 0..resolution {
        let theta = theta_step * i as f32;
        profile_positions.push(Vec3::new(radius * theta.cos(), radius * theta.sin(), 0.0));
    }

    // Curve to Mesh sweep. Profile coordinates map through the point frame.
    let mut positions = Vec::with_capacity(verts);
    for i in 0..count {
        let location = main_positions[i];
        let tangent = tangents[i];
        let normal = normals[i];
        let x_axis = normal;
        let z_axis = tangent;
        let y_axis = normalize(tangent.cross(normal));
        for profile in &profile_positions {
            let local = if scale != 1.0 {
                *profile * scale
            } else {
                *profile
            };
            let point = location + x_axis * local.x + y_axis * local.y + z_axis * local.z;
            if !point.is_finite() {
                return None;
            }
            positions.push(point.to_array());
        }
    }

    let pcount = resolution;
    let mut edges = Vec::with_capacity(edge_count);
    let main_edges_start = 0usize;
    for i_profile in 0..pcount {
        for i_ring in 0..main_segments {
            let a = (i_ring * pcount + i_profile) as i32;
            let b = ((i_ring + 1) * pcount + i_profile) as i32;
            edges.push([a, b]);
        }
    }
    let profile_edges_start = pcount * main_segments;
    for i_ring in 0..count {
        for i_profile in 0..pcount {
            let next_profile = if i_profile == pcount - 1 {
                0
            } else {
                i_profile + 1
            };
            let a = (i_ring * pcount + i_profile) as i32;
            let b = (i_ring * pcount + next_profile) as i32;
            edges.push([a, b]);
        }
    }

    let mut corner_verts = Vec::with_capacity(corners);
    let mut corner_edges = Vec::with_capacity(corners);
    let mut face_offsets = Vec::with_capacity(face_count + 1);
    face_offsets.push(0i32);

    for i_ring in 0..main_segments {
        let next_ring = i_ring + 1;
        let ring_vertex = i_ring * pcount;
        let next_vertex = next_ring * pcount;
        let ring_edge_start = profile_edges_start + pcount * i_ring;
        let next_ring_edge_start = profile_edges_start + pcount * next_ring;
        for i_profile in 0..pcount {
            let next_profile = if i_profile == pcount - 1 {
                0
            } else {
                i_profile + 1
            };
            let main_edge = main_edges_start + main_segments * i_profile;
            let next_main_edge = main_edges_start + main_segments * next_profile;
            corner_verts.push((ring_vertex + i_profile) as i32);
            corner_verts.push((ring_vertex + next_profile) as i32);
            corner_verts.push((next_vertex + next_profile) as i32);
            corner_verts.push((next_vertex + i_profile) as i32);
            corner_edges.push((ring_edge_start + i_profile) as i32);
            corner_edges.push((next_main_edge + i_ring) as i32);
            corner_edges.push((next_ring_edge_start + i_profile) as i32);
            corner_edges.push((main_edge + i_ring) as i32);
            face_offsets.push(corner_verts.len() as i32);
        }
    }

    let has_caps = fill_caps;
    if has_caps {
        let last_ring = (count - 1) * pcount;
        let last_ring_edges = profile_edges_start + pcount * (count - 1);
        for i in 0..pcount {
            let reversed = pcount - i - 1;
            corner_verts.push(reversed as i32);
            let edge = if i == pcount - 1 {
                pcount - 1
            } else {
                reversed - 1
            };
            corner_edges.push((profile_edges_start + edge) as i32);
        }
        face_offsets.push(corner_verts.len() as i32);
        for i in 0..pcount {
            corner_verts.push((last_ring + i) as i32);
            corner_edges.push((last_ring_edges + i) as i32);
        }
        face_offsets.push(corner_verts.len() as i32);
    }

    let mut sharp_face = Vec::new();
    let mut sharp_edge = Vec::new();
    if fill_caps {
        sharp_face = vec![false; face_count];
        sharp_face[tube_faces] = true;
        sharp_face[tube_faces + 1] = true;
        sharp_edge = vec![false; edge_count];
        for edge in &mut sharp_edge[profile_edges_start..profile_edges_start + pcount] {
            *edge = true;
        }
        let last_ring_edges = profile_edges_start + pcount * (count - 1);
        for edge in &mut sharp_edge[last_ring_edges..last_ring_edges + pcount] {
            *edge = true;
        }
    }

    let material_indices = vec![0i32; face_count];
    Some((
        Mesh {
            positions,
            edges,
            corner_verts,
            corner_edges,
            face_offsets,
            material_indices,
            sharp_face,
            sharp_edge,
            ..Mesh::default()
        },
        material_old,
    ))
}
