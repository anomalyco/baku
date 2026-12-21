//! Shader node trees saved by older Blender versions. Blender upgrades them
//! on load (`versioning_280.cc`, `versioning_400.cc`, `versioning_404.cc`);
//! the saved bytes still hold the old conventions.
use ba_blend::{
    Blend,
    material::{
        Link, Node, NodeTree, SOCK_BOOLEAN, SOCK_FLOAT, SOCK_RGBA, SOCK_VECTOR, Socket, SocketValue,
    },
};

use std::collections::HashSet;

const SOCK_INT: i32 = 6;
const GLOSSY_SHARP_DEPRECATED: i16 = 1;
const GLOSSY_GGX: i16 = 2;
const NODE_CLAMP_MINMAX: i16 = 0;
const NODE_MATH_MULTIPLY: i16 = 2;
const NODE_MATH_POWER: i16 = 10;
const NODE_VECTOR_MATH_MINIMUM: i16 = 18;
const NODE_VECTOR_MATH_MAXIMUM: i16 = 19;
const TEXMAP_CLIP_MIN: i64 = 1;
const TEXMAP_CLIP_MAX: i64 = 2;

fn version(file: &Blend<'_>) -> (u16, i64) {
    (
        file.header().version,
        file.ids("GLOB").next().map_or(0, |v| v.int("subversion")),
    )
}

/// Before 2.80 `write_node_socket` saved socket values as untyped data; the
/// socket type alone selects the `bNodeSocketValue*` layout.
fn untyped_value(type_code: i32, bytes: &[u8], f32_at: impl Fn(usize) -> f32) -> SocketValue {
    match (type_code, bytes.len()) {
        (SOCK_FLOAT, 16) => SocketValue::Float(f32_at(4)),
        (SOCK_INT, 16) => SocketValue::Int(f32_at(4).to_bits() as i32),
        (SOCK_VECTOR, 24) => SocketValue::Vector([f32_at(4), f32_at(8), f32_at(12), 0.]),
        (SOCK_RGBA, 16) => SocketValue::Color([f32_at(0), f32_at(4), f32_at(8), f32_at(12)]),
        (SOCK_BOOLEAN, 4) => SocketValue::Bool(bytes[0] != 0),
        _ => SocketValue::None,
    }
}

fn restore_values(file: &Blend<'_>, tree: &mut NodeTree) -> bool {
    let endian = file.header().endian;
    let mut changed = false;
    let linked: HashSet<u64> = tree
        .links
        .iter()
        .filter(|l| !l.muted)
        .map(|l| l.to_socket)
        .collect();
    for node in &mut tree.nodes {
        for socket in node.inputs.iter_mut().chain(&mut node.outputs) {
            // Blender never reads the value of a linked input. Leaving it
            // unset keeps an input whose source cannot be lowered unset too.
            if socket.default != SocketValue::None
                || (socket.is_input && linked.contains(&socket.old))
            {
                continue;
            }
            let Some(value) = file.get(socket.old) else {
                continue;
            };
            if value.follow("default_value").is_some() {
                continue;
            }
            let Some(bytes) = value.data("default_value") else {
                continue;
            };
            let at = |i: usize| endian.f32(bytes[i..i + 4].try_into().unwrap());
            socket.default = untyped_value(socket.type_code, bytes, at);
            changed |= socket.default != SocketValue::None;
        }
        if changed
            && node.idname == "ShaderNodeMixRGB"
            && let Some(mix) = node.mix.as_deref_mut()
            && let [fac, a, b, ..] = node.inputs.as_slice()
        {
            mix.factor = fac.float();
            mix.a_color = a.color();
            mix.b_color = b.color();
        }
    }
    changed
}

fn microfacet(node: &Node) -> bool {
    matches!(
        node.idname.as_str(),
        "ShaderNodeBsdfGlass"
            | "ShaderNodeBsdfGlossy"
            | "ShaderNodeBsdfAnisotropic"
            | "ShaderNodeBsdfRefraction"
    )
}

fn input<'a>(node: &'a mut Node, identifier: &str) -> Option<&'a mut Socket> {
    node.inputs.iter_mut().find(|s| s.identifier == identifier)
}

/// Fresh node, socket and link ids. Block addresses are aligned, so odd ids
/// never name a saved block.
struct Ids(u64);

impl Ids {
    fn new(tree: &NodeTree) -> Self {
        let sockets = |n: &Node| n.inputs.iter().chain(&n.outputs).map(|s| s.old).max();
        Self(
            tree.nodes
                .iter()
                .flat_map(|n| [Some(n.old), sockets(n)])
                .flatten()
                .max()
                .unwrap_or(0)
                | 1,
        )
    }

    fn next(&mut self) -> Option<u64> {
        self.0 = self.0.checked_add(2)?;
        Some(self.0)
    }

    fn socket(&mut self, identifier: &str, input: bool, default: SocketValue) -> Option<Socket> {
        let (type_code, idname) = match default {
            SocketValue::Vector(_) => (SOCK_VECTOR, "NodeSocketVector"),
            _ => (SOCK_FLOAT, "NodeSocketFloat"),
        };
        Some(Socket {
            old: self.next()?,
            identifier: identifier.into(),
            name: identifier.into(),
            idname: idname.into(),
            type_code,
            flag: 0,
            in_out: if input { 1 } else { 2 },
            is_input: input,
            is_output: !input,
            linked: false,
            default,
        })
    }

    fn node(&mut self, template: &Node, idname: &str, operation: i16) -> Option<Node> {
        let mut node = template.clone();
        node.old = self.next()?;
        node.name = format!("{idname}.{}", node.old);
        node.idname = idname.into();
        node.label.clear();
        node.flag = 0;
        node.custom1 = operation;
        node.custom2 = 0;
        node.id = 0;
        node.principled = None;
        node.noise = None;
        node.wave = None;
        node.image = None;
        node.color_ramp = None;
        node.bump = None;
        node.mix = None;
        node.mapping = None;
        node.tex_coord = None;
        let float = SocketValue::Float;
        let vector = |v: [f32; 3]| SocketValue::Vector([v[0], v[1], v[2], 0.]);
        if idname == "ShaderNodeMath" {
            node.inputs = ["Value", "Value_001", "Value_002"]
                .into_iter()
                .map(|name| self.socket(name, true, float(0.5)))
                .collect::<Option<_>>()?;
            node.outputs = vec![self.socket("Value", false, float(0.))?];
        } else {
            node.inputs = ["Vector", "Vector_001", "Vector_002"]
                .into_iter()
                .map(|name| self.socket(name, true, vector([0.; 3])))
                .collect::<Option<_>>()?;
            node.inputs.push(self.socket("Scale", true, float(1.))?);
            node.outputs = vec![
                self.socket("Vector", false, vector([0.; 3]))?,
                self.socket("Value", false, float(0.))?,
            ];
        }
        Some(node)
    }

    fn link(&mut self, from: (&Node, usize), to: (&Node, usize)) -> Option<Link> {
        let source = &from.0.outputs[from.1];
        let target = &to.0.inputs[to.1];
        Some(Link {
            old: self.next()?,
            from_node: from.0.old,
            to_node: to.0.old,
            from_socket: source.old,
            to_socket: target.old,
            from_node_name: from.0.name.clone(),
            to_node_name: to.0.name.clone(),
            from_socket_name: source.name.clone(),
            to_socket_name: target.name.clone(),
            from_socket_identifier: source.identifier.clone(),
            to_socket_identifier: target.identifier.clone(),
            flag: 0,
            multi_input_index: 0,
            muted: false,
        })
    }
}

// Route every link into `identifier` of a matching node through a new Math
// node whose second operand is `operand`.
fn insert_math(
    tree: &mut NodeTree,
    ids: &mut Ids,
    matches: impl Fn(&Node) -> bool,
    identifier: &str,
    operation: i16,
    operand: f32,
) -> Option<bool> {
    let mut changed = false;
    for index in (0..tree.links.len()).rev() {
        let link = &tree.links[index];
        let Some(target) = tree.nodes.iter().find(|n| n.old == link.to_node) else {
            continue;
        };
        let Some(slot) = target
            .inputs
            .iter()
            .position(|s| s.old == link.to_socket && s.identifier == identifier)
        else {
            continue;
        };
        if !matches(target) {
            continue;
        }
        let mut math = ids.node(target, "ShaderNodeMath", operation)?;
        math.inputs[1].default = SocketValue::Float(operand);
        math.inputs[0].linked = true;
        math.outputs[0].linked = true;
        let out = ids.link((&math, 0), (target, slot))?;
        let link = &mut tree.links[index];
        // Blender removes the link and adds a new one, which is never muted.
        link.flag = 0;
        link.muted = false;
        link.to_node = math.old;
        link.to_socket = math.inputs[0].old;
        link.to_node_name = math.name.clone();
        link.to_socket_name = "Value".into();
        link.to_socket_identifier = "Value".into();
        tree.links.push(out);
        tree.nodes.push(math);
        changed = true;
    }
    Some(changed)
}

// `square_roughness_node_insert`: the slider is the square root of the old
// value; a linked input gets a Power node with exponent 0.5.
fn square_roughness(tree: &mut NodeTree, ids: &mut Ids) -> Option<bool> {
    let mut changed = insert_math(tree, ids, microfacet, "Roughness", NODE_MATH_POWER, 0.5)?;
    for node in tree.nodes.iter_mut().filter(|n| microfacet(n)) {
        if let Some(socket) = input(node, "Roughness")
            && let SocketValue::Float(value) = &mut socket.default
        {
            *value = value.max(0.).sqrt();
            changed = true;
        }
    }
    Some(changed)
}

// `versioning_remove_microfacet_sharp_distribution`.
fn remove_sharp(tree: &mut NodeTree) -> bool {
    let mut changed = false;
    for node in tree.nodes.iter_mut().filter(|n| microfacet(n)) {
        if node.custom1 != GLOSSY_SHARP_DEPRECATED {
            continue;
        }
        node.custom1 = GLOSSY_GGX;
        changed = true;
        let owner = node.old;
        if let Some(socket) = input(node, "Roughness") {
            socket.linked = false;
            socket.default = SocketValue::Float(0.);
            let socket = socket.old;
            tree.links
                .retain(|l| l.to_node != owner || l.to_socket != socket);
        }
    }
    changed
}

// `update_noise_and_wave_distortion`: 2.82 doubled the distortion range.
fn halve_distortion(tree: &mut NodeTree, ids: &mut Ids) -> Option<bool> {
    let textures = |n: &Node| {
        matches!(
            n.idname.as_str(),
            "ShaderNodeTexNoise" | "ShaderNodeTexWave"
        )
    };
    let mut changed = insert_math(tree, ids, textures, "Distortion", NODE_MATH_MULTIPLY, 0.5)?;
    let linked: Vec<u64> = tree.links.iter().map(|l| l.to_socket).collect();
    for node in tree.nodes.iter_mut().filter(|n| textures(n)) {
        if let Some(socket) = input(node, "Distortion")
            && !linked.contains(&socket.old)
            && let SocketValue::Float(value) = &mut socket.default
            && *value != 0.
        {
            *value *= 0.5;
            changed = true;
        }
    }
    Some(changed)
}

fn displacement_node_insert(tree: &mut NodeTree, ids: &mut Ids) -> Option<bool> {
    if !tree
        .nodes
        .iter()
        .any(|n| n.idname == "ShaderNodeOutputMaterial")
    {
        return Some(false);
    }
    let mut changed = false;
    for index in (0..tree.links.len()).rev() {
        let link = &tree.links[index];
        if link.muted {
            continue;
        }
        let Some(target) = tree.nodes.iter().find(|n| n.old == link.to_node) else {
            continue;
        };
        if target.idname != "ShaderNodeOutputMaterial"
            || !target
                .inputs
                .iter()
                .any(|s| s.old == link.to_socket && s.identifier == "Displacement")
        {
            continue;
        }
        let Some(source) = tree.nodes.iter().find(|n| n.old == link.from_node) else {
            continue;
        };
        if source.idname == "ShaderNodeDisplacement" {
            continue;
        }
        let template = source.clone();
        let mut node = ids.node(&template, "ShaderNodeDisplacement", 0)?;
        node.inputs = vec![
            ids.socket("Height", true, SocketValue::Float(0.))?,
            ids.socket("Midlevel", true, SocketValue::Float(0.))?,
            ids.socket("Scale", true, SocketValue::Float(0.1))?,
            ids.socket("Normal", true, SocketValue::Vector([0.; 4]))?,
        ];
        node.outputs = vec![ids.socket("Displacement", false, SocketValue::Vector([0.; 4]))?];
        node.custom1 = 1;
        let target_slot = tree.nodes.iter().position(|n| n.old == link.to_node)?;
        let height = node.inputs[0].old;
        let out_socket = node.outputs[0].old;
        let node_old = node.old;
        let node_name = node.name.clone();
        let target_socket = tree.links[index].to_socket;
        let target_ref = &tree.nodes[target_slot];
        let target_old = target_ref.old;
        let target_name = target_ref.name.clone();
        let (target_socket_name, target_socket_identifier) = target_ref
            .inputs
            .iter()
            .find(|s| s.old == target_socket)
            .map(|s| (s.name.clone(), s.identifier.clone()))
            .unwrap_or_else(|| ("Displacement".into(), "Displacement".into()));
        tree.links[index].to_node = node_old;
        tree.links[index].to_socket = height;
        tree.links[index].to_node_name = node_name.clone();
        tree.links[index].to_socket_name = "Height".into();
        tree.links[index].to_socket_identifier = "Height".into();
        tree.links[index].flag = 0;
        tree.links[index].muted = false;
        let out = Link {
            old: ids.next()?,
            from_node: node_old,
            to_node: target_old,
            from_socket: out_socket,
            to_socket: target_socket,
            from_node_name: node_name,
            to_node_name: target_name,
            from_socket_name: "Displacement".into(),
            to_socket_name: target_socket_name,
            from_socket_identifier: "Displacement".into(),
            to_socket_identifier: target_socket_identifier,
            flag: 0,
            multi_input_index: 0,
            muted: false,
        };
        tree.links.push(out);
        tree.nodes.push(node);
        changed = true;
    }
    Some(changed)
}

fn displacement_spaces(tree: &mut NodeTree) -> bool {
    let mut changed = false;
    for node in tree.nodes.iter_mut() {
        if node.idname == "ShaderNodeDisplacement" && node.custom1 != 2 {
            node.custom1 = 1;
            changed = true;
        }
    }
    changed
}

fn velvet_to_sheen(tree: &mut NodeTree) -> bool {
    let mut changed = false;
    for node in tree.nodes.iter_mut() {
        if node.idname != "ShaderNodeBsdfVelvet" {
            continue;
        }
        node.idname = "ShaderNodeBsdfSheen".into();
        node.custom1 = 0;
        if let Some(socket) = node
            .inputs
            .iter_mut()
            .find(|s| s.identifier == "Sigma" || s.name == "Sigma")
        {
            socket.identifier = "Roughness".into();
            socket.name = "Roughness".into();
        }
        changed = true;
    }
    changed
}

fn voronoi_fac_output(tree: &mut NodeTree) -> bool {
    let mut changed = false;
    for node in tree.nodes.iter_mut() {
        if node.idname != "ShaderNodeTexVoronoi" {
            continue;
        }
        if let Some(socket) = node.outputs.get_mut(1) {
            socket.identifier = "Distance".into();
            socket.name = "Distance".into();
            changed = true;
        }
    }
    changed
}

/// The `TexMapping` a Mapping node stored before 2.81.8.
pub(crate) struct LegacyMapping {
    pub kind: i16,
    pub location: [f32; 3],
    pub rotation: [f32; 3],
    pub scale: [f32; 3],
    pub min: Option<[f32; 3]>,
    pub max: Option<[f32; 3]>,
}

// `update_mapping_node_inputs_and_properties`: the transform moves to input
// sockets, and clipping becomes Vector Math nodes after the Mapping node.
pub(crate) fn convert_mapping(
    tree: &mut NodeTree,
    index: usize,
    mapping: &LegacyMapping,
) -> Option<()> {
    let mut ids = Ids::new(tree);
    let vector = |v: [f32; 3]| SocketValue::Vector([v[0], v[1], v[2], 0.]);
    let node = &mut tree.nodes[index];
    node.custom1 = mapping.kind;
    if let Some(typed) = node.mapping.as_deref_mut() {
        typed.mapping_type = i32::from(mapping.kind);
    }
    for (identifier, value) in [
        ("Location", mapping.location),
        ("Rotation", mapping.rotation),
        ("Scale", mapping.scale),
    ] {
        match input(node, identifier) {
            Some(socket) => socket.default = vector(value),
            None => node
                .inputs
                .push(ids.socket(identifier, true, vector(value))?),
        }
    }
    let node = node.clone();
    let Some(result) = node.outputs.iter().position(|s| s.identifier == "Vector") else {
        return Some(());
    };
    let mut clip = |operation: i16, bound: Option<[f32; 3]>| {
        let Some(bound) = bound else {
            return Some(None);
        };
        let mut math = ids.node(&node, "ShaderNodeVectorMath", operation)?;
        math.inputs[1].default = vector(bound);
        Some(Some(math))
    };
    let maximum = clip(NODE_VECTOR_MATH_MAXIMUM, mapping.min)?;
    let minimum = clip(NODE_VECTOR_MATH_MINIMUM, mapping.max)?;
    let Some(last) = maximum.as_ref().or(minimum.as_ref()) else {
        return Some(());
    };
    for link in &mut tree.links {
        if link.from_socket == node.outputs[result].old {
            // Blender re-adds these links, which are never muted.
            link.flag = 0;
            link.muted = false;
            link.from_node = last.old;
            link.from_socket = last.outputs[0].old;
            link.from_node_name = last.name.clone();
        }
    }
    if let (Some(minimum), Some(maximum)) = (&minimum, &maximum) {
        tree.links.push(ids.link((minimum, 0), (maximum, 0))?);
    }
    let first = minimum.as_ref().unwrap_or(last);
    tree.links.push(ids.link((&node, result), (first, 0))?);
    tree.nodes.extend(maximum.into_iter().chain(minimum));
    Some(())
}
fn convert_mappings(
    tree: &mut NodeTree,
    storage: impl Fn(&Node) -> Option<LegacyMapping>,
) -> Option<bool> {
    let mut changed = false;
    for index in 0..tree.nodes.len() {
        let node = &tree.nodes[index];
        if node.idname == "ShaderNodeMapping"
            && let Some(mapping) = storage(node)
        {
            convert_mapping(tree, index, &mapping)?;
            changed = true;
        }
    }
    Some(changed)
}

fn stored_mapping(file: &Blend<'_>, node: &Node) -> Option<LegacyMapping> {
    let storage = file
        .get(node.old)?
        .follow("storage")
        .filter(|v| v.ty() == "TexMapping")?;
    let flag = storage.int("flag");
    let rotation = storage.floats("rot");
    // Before 2.73.5 the angles are ZYX Euler (`mapping_node_order_flip`).
    // That conversion is not ported, so such a node is left as saved.
    if version(file) < (273, 5) && rotation != [0.; 3] {
        return None;
    }
    Some(LegacyMapping {
        kind: storage.int("type") as i16,
        location: storage.floats("loc"),
        rotation,
        scale: storage.floats("size"),
        min: (flag & TEXMAP_CLIP_MIN != 0).then(|| storage.floats("min")),
        max: (flag & TEXMAP_CLIP_MAX != 0).then(|| storage.floats("max")),
    })
}

// `versioning_update_noise_texture_node`: 4.1 noise stopped clamping its
// roughness. A constant is clamped in place; the last link into the socket
// is replaced by fresh links through a Clamp node.
fn clamp_noise_roughness(tree: &mut NodeTree, ids: &mut Ids) -> Option<bool> {
    let mut changed = false;
    let noise = |n: &Node| n.idname == "ShaderNodeTexNoise";
    let targets: Vec<usize> = (0..tree.nodes.len())
        .filter(|&i| noise(&tree.nodes[i]))
        .collect();
    for index in targets {
        let node = &tree.nodes[index];
        let Some(slot) = node.inputs.iter().position(|s| s.identifier == "Roughness") else {
            continue;
        };
        let socket = node.inputs[slot].old;
        let Some(link) = tree.links.iter().rposition(|l| l.to_socket == socket) else {
            if let SocketValue::Float(value) = &mut tree.nodes[index].inputs[slot].default {
                *value = value.clamp(0., 1.);
                changed = true;
            }
            continue;
        };
        let mut clamp = ids.node(node, "ShaderNodeMath", NODE_CLAMP_MINMAX)?;
        clamp.idname = "ShaderNodeClamp".into();
        clamp.name = format!("ShaderNodeClamp.{}", clamp.old);
        clamp.inputs = [("Value", 1.), ("Min", 0.), ("Max", 1.)]
            .into_iter()
            .map(|(name, value)| ids.socket(name, true, SocketValue::Float(value)))
            .collect::<Option<_>>()?;
        clamp.outputs = vec![ids.socket("Result", false, SocketValue::Float(0.))?];
        clamp.inputs[0].linked = true;
        clamp.outputs[0].linked = true;
        let out = ids.link((&clamp, 0), (node, slot))?;
        let link = &mut tree.links[link];
        link.to_node = clamp.old;
        link.to_socket = clamp.inputs[0].old;
        link.to_node_name = clamp.name.clone();
        link.to_socket_name = "Value".into();
        link.to_socket_identifier = "Value".into();
        link.flag = 0;
        link.muted = false;
        tree.links.push(out);
        tree.nodes[index].inputs[slot].linked = true;
        tree.nodes.push(clamp);
        changed = true;
    }
    Some(changed)
}

// `do_version_bump_filter_width`: older Bump nodes keep a one pixel filter.
fn bump_filter_width(tree: &mut NodeTree, ids: &mut Ids) -> Option<bool> {
    let mut changed = false;
    for node in &mut tree.nodes {
        if node.idname != "ShaderNodeBump" {
            continue;
        }
        let width = SocketValue::Float(1.);
        match input(node, "Filter Width") {
            Some(socket) => socket.default = width,
            None => node.inputs.push(ids.socket("Filter Width", true, width)?),
        }
        changed = true;
    }
    Some(changed)
}

// `version_principled_bsdf_subsurface`: before 4.0.24 Principled BSDF mixed
// Base Color and Subsurface Color by Subsurface, moved Subsurface to
// Subsurface Scale and set Subsurface Weight to 1.0 whenever any of the three
// sockets had a dynamic link and Subsurface was active.
fn principled_subsurface(tree: &mut NodeTree, ids: &mut Ids) -> Option<bool> {
    let mut changed = false;
    let indices: Vec<usize> = (0..tree.nodes.len())
        .filter(|&i| tree.nodes[i].idname == "ShaderNodeBsdfPrincipled")
        .collect();
    for index in indices {
        let has_scale = tree.nodes[index]
            .inputs
            .iter()
            .any(|s| s.identifier == "Subsurface Scale" || s.name == "Subsurface Scale");
        if has_scale {
            continue;
        }
        let Some(sub_pos) = tree.nodes[index]
            .inputs
            .iter()
            .position(|s| s.identifier == "Subsurface" || s.name == "Subsurface")
        else {
            continue;
        };
        let sub_sock_old = tree.nodes[index].inputs[sub_pos].old;
        let sub_val = tree.nodes[index].inputs[sub_pos].float();
        let sub_link = tree
            .links
            .iter()
            .position(|l| !l.muted && l.to_socket == sub_sock_old);
        if sub_link.is_none() && sub_val == 0.0 {
            continue;
        }
        let Some(base_pos) = tree.nodes[index]
            .inputs
            .iter()
            .position(|s| s.identifier == "Base Color" || s.name == "Base Color")
        else {
            continue;
        };
        let Some(scol_pos) = tree.nodes[index]
            .inputs
            .iter()
            .position(|s| s.identifier == "Subsurface Color" || s.name == "Subsurface Color")
        else {
            continue;
        };
        let base_old = tree.nodes[index].inputs[base_pos].old;
        let scol_old = tree.nodes[index].inputs[scol_pos].old;
        let base_val = tree.nodes[index].inputs[base_pos].color();
        let scol_val = tree.nodes[index].inputs[scol_pos].color();
        let base_link = tree
            .links
            .iter()
            .position(|l| !l.muted && l.to_socket == base_old);
        let scol_link = tree
            .links
            .iter()
            .position(|l| !l.muted && l.to_socket == scol_old);
        if sub_link.is_none() && base_link.is_none() && scol_link.is_none() {
            // Static constants are already folded in surface.rs.
            continue;
        }
        // Add Subsurface Scale socket to the Principled node.
        let mut scale_sock = ids.socket("Subsurface Scale", true, SocketValue::Float(sub_val))?;
        scale_sock.linked = sub_link.is_some();
        let scale_old = scale_sock.old;
        tree.nodes[index].inputs.push(scale_sock);

        // Create ShaderNodeMix (SOCK_RGBA, MIX, clamp_factor=false, clamp_result=false).
        let template = tree.nodes[index].clone();
        let mut mix = ids.node(&template, "ShaderNodeMix", 0)?;
        let rgba_sock = |ids: &mut Ids, name: &str, inp: bool, c: [f32; 4]| -> Option<Socket> {
            Some(Socket {
                old: ids.next()?,
                identifier: name.into(),
                name: name.into(),
                idname: "NodeSocketColor".into(),
                type_code: SOCK_RGBA,
                flag: 0,
                in_out: if inp { 1 } else { 2 },
                is_input: inp,
                is_output: !inp,
                linked: false,
                default: SocketValue::Color(c),
            })
        };
        mix.inputs = vec![
            ids.socket("Factor_Float", true, SocketValue::Float(sub_val))?,
            ids.socket(
                "Factor_Vector",
                true,
                SocketValue::Vector([0.5, 0.5, 0.5, 0.0]),
            )?,
            ids.socket("A_Float", true, SocketValue::Float(0.0))?,
            ids.socket("B_Float", true, SocketValue::Float(0.0))?,
            ids.socket("A_Vector", true, SocketValue::Vector([0.0; 4]))?,
            ids.socket("B_Vector", true, SocketValue::Vector([0.0; 4]))?,
            rgba_sock(ids, "A_Color", true, base_val)?,
            rgba_sock(ids, "B_Color", true, scol_val)?,
        ];
        mix.outputs = vec![
            ids.socket("Result_Float", false, SocketValue::Float(0.0))?,
            ids.socket("Result_Vector", false, SocketValue::Vector([0.0; 4]))?,
            rgba_sock(ids, "Result_Color", false, [0.0; 4])?,
        ];
        mix.mix = Some(Box::new(ba_blend::material::Mix {
            old: mix.old,
            name: mix.name.clone(),
            data_type: SOCK_RGBA,
            factor_mode: 0,
            clamp_factor: false,
            clamp_result: false,
            blend_type: 0,
            factor: sub_val,
            factor_vector: [0.5; 3],
            a_float: 0.0,
            b_float: 0.0,
            a_vector: [0.0; 3],
            b_vector: [0.0; 3],
            a_color: base_val,
            b_color: scol_val,
        }));

        if let Some(li) = base_link {
            mix.inputs[6].linked = true;
            let l = &mut tree.links[li];
            l.to_node = mix.old;
            l.to_socket = mix.inputs[6].old;
            l.to_node_name = mix.name.clone();
            l.to_socket_name = "A_Color".into();
            l.to_socket_identifier = "A_Color".into();
        }
        if let Some(li) = scol_link {
            mix.inputs[7].linked = true;
            let l = &mut tree.links[li];
            l.to_node = mix.old;
            l.to_socket = mix.inputs[7].old;
            l.to_node_name = mix.name.clone();
            l.to_socket_name = "B_Color".into();
            l.to_socket_identifier = "B_Color".into();
        }
        if let Some(li) = sub_link {
            mix.inputs[0].linked = true;
            let src_link = tree.links[li].clone();
            let l = &mut tree.links[li];
            l.to_node = mix.old;
            l.to_socket = mix.inputs[0].old;
            l.to_node_name = mix.name.clone();
            l.to_socket_name = "Factor_Float".into();
            l.to_socket_identifier = "Factor_Float".into();
            tree.links.push(Link {
                old: ids.next()?,
                from_node: src_link.from_node,
                to_node: tree.nodes[index].old,
                from_socket: src_link.from_socket,
                to_socket: scale_old,
                from_node_name: src_link.from_node_name,
                to_node_name: tree.nodes[index].name.clone(),
                from_socket_name: src_link.from_socket_name,
                to_socket_name: "Subsurface Scale".into(),
                from_socket_identifier: src_link.from_socket_identifier,
                to_socket_identifier: "Subsurface Scale".into(),
                flag: 0,
                multi_input_index: 0,
                muted: false,
            });
        }

        mix.outputs[2].linked = true;
        let out_link = Link {
            old: ids.next()?,
            from_node: mix.old,
            to_node: tree.nodes[index].old,
            from_socket: mix.outputs[2].old,
            to_socket: base_old,
            from_node_name: mix.name.clone(),
            to_node_name: tree.nodes[index].name.clone(),
            from_socket_name: "Result_Color".into(),
            to_socket_name: "Base Color".into(),
            from_socket_identifier: "Result_Color".into(),
            to_socket_identifier: "Base Color".into(),
            flag: 0,
            multi_input_index: 0,
            muted: false,
        };
        tree.links.push(out_link);

        let mixed_base =
            std::array::from_fn(|k| base_val[k] + sub_val * (scol_val[k] - base_val[k]));
        tree.nodes[index].inputs[base_pos].default = SocketValue::Color(mixed_base);
        tree.nodes[index].inputs[base_pos].linked = true;
        tree.nodes[index].inputs[sub_pos].default = SocketValue::Float(1.0);
        tree.nodes[index].inputs[sub_pos].linked = false;
        tree.nodes[index].inputs[sub_pos].identifier = "Subsurface Weight".into();
        tree.nodes[index].inputs[sub_pos].name = "Subsurface Weight".into();
        if let Some(p) = tree.nodes[index].principled.as_deref_mut() {
            p.base_color = mixed_base;
            p.subsurface_weight = 1.0;
            p.subsurface_scale = sub_val;
        }
        tree.nodes[index].inputs.remove(scol_pos);
        tree.nodes.push(mix);
        changed = true;
    }
    Some(changed)
}

// `versioning_replace_musgrave_texture_node` (`versioning_401.cc`): converts
// deprecated `ShaderNodeTexMusgrave` nodes into unnormalized `ShaderNodeTexNoise`.
fn replace_musgrave(
    tree: &mut NodeTree,
    ids: &mut Ids,
    musgrave_storage: impl Fn(&Node) -> Option<(i32, u8)>,
) -> Option<bool> {
    let mut changed = false;
    let indices: Vec<usize> = (0..tree.nodes.len())
        .filter(|&i| tree.nodes[i].idname == "ShaderNodeTexMusgrave")
        .collect();
    for index in indices {
        let Some((dimensions, noise_type)) = musgrave_storage(&tree.nodes[index]) else {
            continue;
        };
        if let Some(dim_sock) = tree.nodes[index]
            .inputs
            .iter_mut()
            .find(|s| s.identifier == "Dimension" || s.name == "Dimension")
        {
            dim_sock.identifier = "Roughness".into();
            dim_sock.name = "Roughness".into();
            let old = dim_sock.old;
            for l in &mut tree.links {
                if l.to_socket == old {
                    l.to_socket_identifier = "Roughness".into();
                    l.to_socket_name = "Roughness".into();
                }
            }
        }
        let dist_sock = ids.socket("Distortion", true, SocketValue::Float(0.0))?;
        tree.nodes[index].inputs.push(dist_sock);
        tree.nodes[index].idname = "ShaderNodeTexNoise".into();

        let detail_pos = tree.nodes[index]
            .inputs
            .iter()
            .position(|s| s.identifier == "Detail")?;
        let rough_pos = tree.nodes[index]
            .inputs
            .iter()
            .position(|s| s.identifier == "Roughness")?;
        let lac_pos = tree.nodes[index]
            .inputs
            .iter()
            .position(|s| s.identifier == "Lacunarity")?;
        let detail_old = tree.nodes[index].inputs[detail_pos].old;
        let rough_old = tree.nodes[index].inputs[rough_pos].old;
        let lac_old = tree.nodes[index].inputs[lac_pos].old;

        let detail_linked = tree
            .links
            .iter()
            .any(|l| !l.muted && l.to_socket == detail_old);
        let rough_linked = tree
            .links
            .iter()
            .any(|l| !l.muted && l.to_socket == rough_old);
        let lac_linked = tree
            .links
            .iter()
            .any(|l| !l.muted && l.to_socket == lac_old);
        if detail_linked || rough_linked || lac_linked {
            // Dynamic socket graph expansion is left fail-closed if linked.
            continue;
        }

        let mut detail = tree.nodes[index].inputs[detail_pos].float();
        let mut roughness = tree.nodes[index].inputs[rough_pos].float().max(1e-5);
        let lacunarity = tree.nodes[index].inputs[lac_pos].float().max(1e-5);
        tree.nodes[index].inputs[lac_pos].default = SocketValue::Float(lacunarity);

        let fac_out_old = tree.nodes[index].outputs.first()?.old;
        if detail < 1.0 {
            if !matches!(noise_type, 2 | 4) {
                let orig_detail = detail;
                let template = tree.nodes[index].clone();
                let mut mul = ids.node(&template, "ShaderNodeMath", NODE_MATH_MULTIPLY)?;
                mul.inputs[1].default = SocketValue::Float(orig_detail);
                mul.inputs[0].linked = true;
                mul.outputs[0].linked = true;
                if noise_type == 0 {
                    let mut add = ids.node(&template, "ShaderNodeMath", 0)?;
                    add.inputs[1].default = SocketValue::Float(1.0 - orig_detail);
                    add.inputs[0].linked = true;
                    add.outputs[0].linked = true;
                    for l in &mut tree.links {
                        if l.from_socket == fac_out_old {
                            l.from_node = add.old;
                            l.from_socket = add.outputs[0].old;
                            l.from_node_name = add.name.clone();
                            l.from_socket_name = "Value".into();
                            l.from_socket_identifier = "Value".into();
                        }
                    }
                    tree.links.push(ids.link((&mul, 0), (&add, 0))?);
                    tree.links
                        .push(ids.link((&tree.nodes[index], 0), (&mul, 0))?);
                    tree.nodes.push(add);
                } else {
                    for l in &mut tree.links {
                        if l.from_socket == fac_out_old {
                            l.from_node = mul.old;
                            l.from_socket = mul.outputs[0].old;
                            l.from_node_name = mul.name.clone();
                            l.from_socket_name = "Value".into();
                            l.from_socket_identifier = "Value".into();
                        }
                    }
                    tree.links
                        .push(ids.link((&tree.nodes[index], 0), (&mul, 0))?);
                }
                tree.nodes.push(mul);
                detail = 0.0;
            }
        } else {
            detail = (detail - 1.0).min(14.0);
        }
        roughness = lacunarity.powf(-roughness);
        tree.nodes[index].inputs[detail_pos].default = SocketValue::Float(detail);
        tree.nodes[index].inputs[rough_pos].default = SocketValue::Float(roughness);

        let scale = tree.nodes[index].input("Scale").map_or(5.0, Socket::float);
        let offset = tree.nodes[index].input("Offset").map_or(0.0, Socket::float);
        let gain = tree.nodes[index].input("Gain").map_or(1.0, Socket::float);
        let vector_v = tree.nodes[index]
            .input("Vector")
            .map_or([0.0; 3], Socket::vector);
        tree.nodes[index].noise = Some(Box::new(ba_blend::material::Noise {
            old: tree.nodes[index].old,
            name: tree.nodes[index].name.clone(),
            dimensions,
            noise_type,
            normalize: false,
            vector: vector_v,
            scale,
            detail,
            roughness,
            lacunarity,
            offset,
            gain,
            distortion: 0.0,
        }));
        changed = true;
    }
    Some(changed)
}

/// Apply the node conversions Blender runs for a file of `version`.
/// `storage` yields the `TexMapping` a Mapping node still carries.
pub(crate) fn upgrade_tree(
    version: (u16, i64),
    tree: &mut NodeTree,
    storage: impl Fn(&Node) -> Option<LegacyMapping>,
) -> Option<bool> {
    let mut changed = false;
    let mut ids = Ids::new(tree);
    if version < (279, 2) || ((280, 0)..(280, 4)).contains(&version) {
        changed |= displacement_node_insert(tree, &mut ids)?;
        ids = Ids::new(tree);
    }
    if version < (279, 3) {
        changed |= displacement_spaces(tree);
    }
    if version < (281, 11) {
        changed |= voronoi_fac_output(tree);
    }
    if version < (400, 12) {
        changed |= velvet_to_sheen(tree);
    }
    if version < (400, 24) {
        changed |= principled_subsurface(tree, &mut ids)?;
        ids = Ids::new(tree);
    }
    if version < (279, 4) || ((280, 0)..(280, 5)).contains(&version) {
        changed |= square_roughness(tree, &mut ids)?;
    }
    if version < (281, 8) {
        changed |= convert_mappings(tree, storage)?;
        ids = Ids::new(tree);
    }
    if version < (282, 4) {
        changed |= halve_distortion(tree, &mut ids)?;
    }
    if version < (400, 6) {
        changed |= remove_sharp(tree);
    }
    if version < (401, 4) {
        changed |= clamp_noise_roughness(tree, &mut ids)?;
    }
    if version < (404, 27) {
        changed |= bump_filter_width(tree, &mut ids)?;
    }
    Some(changed)
}

fn stored_musgrave(file: &Blend<'_>, version: (u16, i64), node: &Node) -> Option<(i32, u8)> {
    let storage = file
        .get(node.old)?
        .follow("storage")
        .filter(|v| v.ty() == "NodeTexMusgrave")?;
    let dims = if version < (281, 9) && storage.field("dimensions").is_none() {
        3
    } else {
        let d = storage.int("dimensions") as i32;
        if (1..=4).contains(&d) { d } else { 3 }
    };
    let musgrave_type = u8::try_from(storage.int("musgrave_type"))
        .ok()
        .filter(|&t| t <= 4)?;
    Some((dims, musgrave_type))
}
pub(crate) fn upgrade(file: &Blend<'_>, tree: &NodeTree) -> Option<NodeTree> {
    let version = version(file);
    let mut tree = tree.clone();
    // `node.cc` reads socket values as raw records in every file before 3.0.
    let restored = version < (300, 0) && restore_values(file, &mut tree);
    // Fresh ids that do not fit decline the tree, as group inlining does.
    let mut upgraded = upgrade_tree(version, &mut tree, |node| stored_mapping(file, node))?;
    if version < (401, 4) {
        let mut ids = Ids::new(&tree);
        upgraded |= replace_musgrave(&mut tree, &mut ids, |node| {
            stored_musgrave(file, version, node)
        })?;
    }
    (restored || upgraded).then_some(tree)
}
