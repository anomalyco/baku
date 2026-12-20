//! Build the procedural material node graph for Blender 5.3.
//!
//! The graph wires Noise Texture `Fac` through Color Ramp and Bump into the
//! Principled BSDF Normal input, then connects the BSDF to the Material Output.

use crate::{
    Error, Result,
    writer::{Record, Writer},
};

/// Procedural material parameters.
#[derive(Debug, Clone)]
pub struct Shader {
    /// Material ID name.
    pub name: String,
    /// Linear RGBA base color of the Principled BSDF.
    pub base_color: [f32; 4],
    /// Principled BSDF roughness factor.
    pub roughness: f32,
    /// Principled BSDF metallic factor.
    pub metallic: f32,
    /// Linear RGB and multiplier of the Principled emission sockets.
    pub emission_color: [f32; 3],
    pub emission_strength: f32,
    /// Principled transmission weight.
    pub transmission: f32,
    /// Bump node strength.
    pub bump_strength: f32,
    /// Noise Texture scale.
    pub noise_scale: f32,
}

impl Default for Shader {
    fn default() -> Self {
        Self {
            name: "Material".to_owned(),
            base_color: [0.8, 0.8, 0.8, 1.0],
            roughness: 0.5,
            metallic: 0.0,
            emission_color: [0.; 3],
            emission_strength: 0.,
            transmission: 0.,
            bump_strength: 1.0,
            noise_scale: 5.0,
        }
    }
}

const NODE_OUTPUT: usize = 0;
const NODE_PRINCIPLED: usize = 1;
const NODE_NOISE: usize = 2;
const NODE_RAMP: usize = 3;
const NODE_BUMP: usize = 4;

const SOCK_COLLAPSED: i32 = 1 << 6;
const SOCK_IS_LINKED: i32 = 1 << 2;
const SOCK_HIDE_VALUE: i32 = 1 << 7;

#[derive(Clone, Copy)]
struct SocketValue<'a> {
    kind: SocketKind<'a>,
}

#[derive(Clone, Copy)]
enum SocketKind<'a> {
    Float {
        subtype: i32,
        value: f32,
        min: f32,
        max: f32,
    },
    Color(&'a [f32; 4]),
    Vector,
}

impl<'a> SocketValue<'a> {
    fn float(subtype: i32, value: f32, min: f32, max: f32) -> Self {
        Self {
            kind: SocketKind::Float {
                subtype,
                value,
                min,
                max,
            },
        }
    }

    fn factor(value: f32) -> Self {
        Self::float(15, value, 0.0, 1.0)
    }

    fn color(value: &'a [f32; 4]) -> Self {
        Self {
            kind: SocketKind::Color(value),
        }
    }

    fn vector() -> Self {
        Self {
            kind: SocketKind::Vector,
        }
    }
}

#[derive(Clone, Copy)]
struct SocketSpec<'a> {
    identifier: &'a str,
    name: &'a str,
    ty: i32,
    flag: i32,
    limit: i32,
    in_out: i32,
    idname: &'a str,
    value: Option<SocketValue<'a>>,
    link: Option<u64>,
}

impl<'a> SocketSpec<'a> {
    fn input(identifier: &'a str, name: &'a str, ty: i32, idname: &'a str) -> Self {
        Self {
            identifier,
            name,
            ty,
            flag: SOCK_COLLAPSED,
            limit: 1,
            in_out: 1,
            idname,
            value: None,
            link: None,
        }
    }

    fn output(identifier: &'a str, name: &'a str, ty: i32, idname: &'a str) -> Self {
        Self {
            identifier,
            name,
            ty,
            flag: SOCK_COLLAPSED,
            limit: 4095,
            in_out: 2,
            idname,
            value: None,
            link: None,
        }
    }

    fn hidden(mut self) -> Self {
        self.flag |= SOCK_HIDE_VALUE;
        self
    }

    fn linked(mut self, link: Option<u64>) -> Self {
        self.flag |= SOCK_IS_LINKED;
        self.link = link;
        self
    }

    fn value(mut self, value: SocketValue<'a>) -> Self {
        self.value = Some(value);
        self
    }
}

#[derive(Clone, Copy)]
struct NodeSpec<'a> {
    name: &'a str,
    idname: &'a str,
    ty: i32,
    flag: i32,
    identifier: i32,
    ui_order: i32,
    custom1: i32,
    custom2: i32,
    location: [f32; 2],
    width: f32,
    height: f32,
}

const NODES: [NodeSpec<'static>; 5] = [
    NodeSpec {
        name: "Material Output",
        idname: "ShaderNodeOutputMaterial",
        ty: 124,
        flag: 65603,
        identifier: 156502014,
        ui_order: 0,
        custom1: 0,
        custom2: 0,
        location: [200.0, 100.0],
        width: 140.0,
        height: 100.0,
    },
    NodeSpec {
        name: "Principled BSDF",
        idname: "ShaderNodeBsdfPrincipled",
        ty: 193,
        flag: 65555,
        identifier: 132449552,
        ui_order: 0,
        custom1: 4,
        custom2: 6,
        location: [-200.0, 100.0],
        width: 240.0,
        height: 100.0,
    },
    NodeSpec {
        name: "Noise Texture",
        idname: "ShaderNodeTexNoise",
        ty: 150,
        flag: 65539,
        identifier: 366850414,
        ui_order: 3,
        custom1: 0,
        custom2: 0,
        location: [-900.0, 100.0],
        width: 160.0,
        height: 100.0,
    },
    NodeSpec {
        name: "Color Ramp",
        idname: "ShaderNodeValToRGB",
        ty: 104,
        flag: 65539,
        identifier: 89400484,
        ui_order: 4,
        custom1: 0,
        custom2: 0,
        location: [-600.0, 100.0],
        width: 240.0,
        height: 100.0,
    },
    NodeSpec {
        name: "Bump",
        idname: "ShaderNodeBump",
        ty: 170,
        flag: 65539,
        identifier: 1959434203,
        ui_order: 5,
        custom1: 0,
        custom2: 0,
        location: [-300.0, 100.0],
        width: 140.0,
        height: 100.0,
    },
];

fn validate(shader: &Shader) -> Result<()> {
    if shader.name.is_empty() || shader.name.len() > 255 || shader.name.as_bytes().contains(&0) {
        return Err(Error::Invalid("invalid shader name"));
    }
    let values = [
        shader.base_color[0],
        shader.base_color[1],
        shader.base_color[2],
        shader.base_color[3],
        shader.roughness,
        shader.metallic,
        shader.bump_strength,
        shader.noise_scale,
        shader.emission_color[0],
        shader.emission_color[1],
        shader.emission_color[2],
        shader.emission_strength,
        shader.transmission,
    ];
    if values.iter().any(|value| !value.is_finite()) {
        return Err(Error::Invalid("non-finite shader value"));
    }
    Ok(())
}

fn socket_value_record(w: &Writer, value: SocketValue<'_>) -> Result<Record> {
    match value.kind {
        SocketKind::Float {
            subtype,
            value,
            min,
            max,
        } => {
            let mut record = w.record("bNodeSocketValueFloat")?;
            record.int("subtype", subtype)?;
            record.floats("value", &[value])?;
            record.floats("min", &[min])?;
            record.floats("max", &[max])?;
            Ok(record)
        }
        SocketKind::Color(color) => {
            let mut record = w.record("bNodeSocketValueRGBA")?;
            record.floats("value", color)?;
            Ok(record)
        }
        SocketKind::Vector => {
            let mut record = w.record("bNodeSocketValueVector")?;
            record.int("subtype", 0)?;
            record.floats("value", &[0.0; 4])?;
            record.floats("min", &[f32::MIN])?;
            record.floats("max", &[f32::MAX])?;
            record.int("dimensions", 3)?;
            Ok(record)
        }
    }
}

fn emit_sockets(w: &mut Writer, specs: &[SocketSpec<'_>], ids: &[u64]) -> Result<()> {
    if specs.len() != ids.len() {
        return Err(Error::Invalid("shader socket count mismatch"));
    }
    for (index, (spec, &old)) in specs.iter().zip(ids).enumerate() {
        let value = match spec.value {
            Some(value) => Some((w.alloc(), socket_value_record(w, value)?)),
            None => None,
        };
        let mut record = w.record("bNodeSocket")?;
        record.link(ids, index)?;
        record.text("identifier", spec.identifier)?;
        record.text("name", spec.name)?;
        record.int("type", spec.ty)?;
        record.int("flag", spec.flag)?;
        record.int("limit", spec.limit)?;
        record.int("in_out", spec.in_out)?;
        record.text("idname", spec.idname)?;
        if let Some((value_old, _)) = &value {
            record.ptr("default_value", *value_old)?;
        }
        if let Some(link) = spec.link {
            record.ptr("link", link)?;
        }
        w.emit("DATA", old, record);
        if let Some((value_old, value_record)) = value {
            w.emit("DATA", value_old, value_record);
        }
    }
    Ok(())
}

fn node_record(
    w: &Writer,
    spec: NodeSpec<'_>,
    inputs: &[u64],
    outputs: &[u64],
    storage: u64,
    ids: &[u64],
    index: usize,
) -> Result<Record> {
    let mut record = w.record("bNode")?;
    record.link(ids, index)?;
    record.text("name", spec.name)?;
    record.text("idname", spec.idname)?;
    record.int("type", spec.ty)?;
    record.int("identifier", spec.identifier)?;
    record.int("flag", spec.flag)?;
    record.int("ui_order", spec.ui_order)?;
    record.int("custom1", spec.custom1)?;
    record.int("custom2", spec.custom2)?;
    record.floats("location", &spec.location)?;
    record.floats("locx", &[spec.location[0]])?;
    record.floats("locy", &[spec.location[1]])?;
    record.floats("width", &[spec.width])?;
    record.floats("height", &[spec.height])?;
    record.floats("color", &[0.608; 3])?;
    record.list("inputs", inputs)?;
    record.list("outputs", outputs)?;
    if storage != 0 {
        record.ptr("storage", storage)?;
    }
    Ok(record)
}

/// Emit a Material ID and its complete shader node tree DATA blocks.
///
/// The material is reserved first so its `MA` block precedes all generated
/// DATA; missing unlinked sockets are restored by Blender on load.
pub(crate) fn emit(w: &mut Writer, id: u64, shader: &Shader) -> Result<()> {
    validate(shader)?;
    let slot = w.reserve("MA", id, "Material")?;

    let tree = w.alloc();
    let nodes = [w.alloc(), w.alloc(), w.alloc(), w.alloc(), w.alloc()];
    let links = [w.alloc(), w.alloc(), w.alloc(), w.alloc()];
    let noise_storage = w.alloc();
    let ramp_storage = w.alloc();

    let mut tree_record = w.record("bNodeTree")?;
    tree_record.id("NT", "Shader Nodetree")?;
    tree_record.ptr("owner_id", id)?;
    tree_record.list("nodes", &nodes)?;
    tree_record.list("links", &links)?;
    w.emit("DATA", tree, tree_record);

    let output_inputs = [w.alloc()];
    // Native session.open checks byte-for-byte round trips. Keep the original
    // socket layout (including all later block IDs) for existing materials.
    let optical = shader.emission_color != [0.; 3]
        || shader.emission_strength != 0.
        || shader.transmission != 0.;
    let principled_inputs = w.ids(if optical { 18 } else { 15 });
    let principled_outputs = [w.alloc()];
    let noise_inputs = w.ids(5);
    let noise_outputs = [w.alloc()];
    let ramp_inputs = [w.alloc()];
    let ramp_outputs = [w.alloc()];
    let bump_inputs = w.ids(4);
    let bump_outputs = [w.alloc()];

    let output = node_record(
        w,
        NODES[NODE_OUTPUT],
        &output_inputs,
        &[],
        0,
        &nodes,
        NODE_OUTPUT,
    )?;
    w.emit("DATA", nodes[NODE_OUTPUT], output);
    let output_input_specs =
        [SocketSpec::input("Surface", "Surface", 3, "NodeSocketShader").linked(Some(links[0]))];
    emit_sockets(w, &output_input_specs, &output_inputs)?;

    let principled = node_record(
        w,
        NODES[NODE_PRINCIPLED],
        &principled_inputs,
        &principled_outputs,
        0,
        &nodes,
        NODE_PRINCIPLED,
    )?;
    w.emit("DATA", nodes[NODE_PRINCIPLED], principled);
    let scalar = |name, value| {
        SocketSpec::input(name, name, 0, "NodeSocketFloat").value(SocketValue::float(
            0,
            value,
            0.,
            f32::MAX,
        ))
    };
    let factor = |name, value| {
        SocketSpec::input(name, name, 0, "NodeSocketFloatFactor").value(SocketValue::factor(value))
    };
    let [r, g, b] = shader.emission_color;
    let emission = [r, g, b, 1.];
    let principled_input_specs = [
        SocketSpec::input("Base Color", "Base Color", 2, "NodeSocketColor")
            .value(SocketValue::color(&shader.base_color)),
        SocketSpec::input("Metallic", "Metallic", 0, "NodeSocketFloatFactor")
            .value(SocketValue::factor(shader.metallic)),
        SocketSpec::input("Roughness", "Roughness", 0, "NodeSocketFloatFactor")
            .value(SocketValue::factor(shader.roughness)),
        SocketSpec::input("Normal", "Normal", 1, "NodeSocketVector")
            .hidden()
            .value(SocketValue::vector())
            .linked(Some(links[3])),
        scalar("IOR", 1.5),
        factor("Alpha", 1.),
        factor("Specular IOR Level", 0.5),
        scalar("Subsurface Scale", 0.005),
        scalar("Subsurface IOR", 1.4),
        scalar("Transmission Dispersion Abbe Number", 20.),
        factor("Coat Roughness", 0.03),
        scalar("Coat IOR", 1.5),
        factor("Sheen Roughness", 0.5),
        scalar("Thin Film IOR", 1.33),
        factor("Weight", 0.),
        SocketSpec::input("Emission Color", "Emission Color", 2, "NodeSocketColor")
            .value(SocketValue::color(&emission)),
        scalar("Emission Strength", shader.emission_strength),
        factor("Transmission Weight", shader.transmission),
    ];
    emit_sockets(
        w,
        &principled_input_specs[..principled_inputs.len()],
        &principled_inputs,
    )?;
    let principled_output_specs =
        [SocketSpec::output("BSDF", "BSDF", 3, "NodeSocketShader").linked(None)];
    emit_sockets(w, &principled_output_specs, &principled_outputs)?;

    let noise = node_record(
        w,
        NODES[NODE_NOISE],
        &noise_inputs,
        &noise_outputs,
        noise_storage,
        &nodes,
        NODE_NOISE,
    )?;
    w.emit("DATA", nodes[NODE_NOISE], noise);
    let noise_input_specs = [
        SocketSpec::input("Scale", "Scale", 0, "NodeSocketFloat").value(SocketValue::float(
            0,
            shader.noise_scale,
            -1000.0,
            1000.0,
        )),
        scalar("Detail", 2.),
        factor("Roughness", 0.5),
        scalar("Lacunarity", 2.),
        scalar("Gain", 1.),
    ];
    emit_sockets(w, &noise_input_specs, &noise_inputs)?;
    let noise_output_specs = [SocketSpec::output("Fac", "Factor", 0, "NodeSocketFloat")
        .linked(None)
        .value(SocketValue::float(0, 0.0, f32::MIN, f32::MAX))];
    emit_sockets(w, &noise_output_specs, &noise_outputs)?;
    let noise_storage_record = w.record("NodeTexNoise")?;
    w.emit("DATA", noise_storage, noise_storage_record);

    let ramp = node_record(
        w,
        NODES[NODE_RAMP],
        &ramp_inputs,
        &ramp_outputs,
        ramp_storage,
        &nodes,
        NODE_RAMP,
    )?;
    w.emit("DATA", nodes[NODE_RAMP], ramp);
    let ramp_color = [0.8, 0.8, 0.8, 1.0];
    let ramp_input_specs = [
        SocketSpec::input("Fac", "Factor", 0, "NodeSocketFloatFactor")
            .value(SocketValue::factor(0.5))
            .linked(Some(links[1])),
    ];
    emit_sockets(w, &ramp_input_specs, &ramp_inputs)?;
    let ramp_output_specs = [SocketSpec::output("Color", "Color", 2, "NodeSocketColor")
        .linked(None)
        .value(SocketValue::color(&ramp_color))];
    emit_sockets(w, &ramp_output_specs, &ramp_outputs)?;
    let ramp_storage_record = w.record("ColorBand")?;
    w.emit("DATA", ramp_storage, ramp_storage_record);

    let bump = node_record(
        w,
        NODES[NODE_BUMP],
        &bump_inputs,
        &bump_outputs,
        0,
        &nodes,
        NODE_BUMP,
    )?;
    w.emit("DATA", nodes[NODE_BUMP], bump);
    let bump_input_specs = [
        SocketSpec::input("Strength", "Strength", 0, "NodeSocketFloatFactor")
            .value(SocketValue::factor(shader.bump_strength)),
        SocketSpec::input("Height", "Height", 0, "NodeSocketFloat")
            .hidden()
            .value(SocketValue::float(0, 1.0, -1000.0, 1000.0))
            .linked(Some(links[2])),
        scalar("Distance", 0.001),
        scalar("Filter Width", 0.1),
    ];
    emit_sockets(w, &bump_input_specs, &bump_inputs)?;
    let bump_output_specs = [
        SocketSpec::output("Normal", "Normal", 1, "NodeSocketVector")
            .linked(None)
            .value(SocketValue::vector()),
    ];
    emit_sockets(w, &bump_output_specs, &bump_outputs)?;

    let link_specs = [
        (
            NODE_PRINCIPLED,
            NODE_OUTPUT,
            principled_outputs[0],
            output_inputs[0],
        ),
        (NODE_NOISE, NODE_RAMP, noise_outputs[0], ramp_inputs[0]),
        (NODE_RAMP, NODE_BUMP, ramp_outputs[0], bump_inputs[1]),
        (
            NODE_BUMP,
            NODE_PRINCIPLED,
            bump_outputs[0],
            principled_inputs[3],
        ),
    ];
    for (index, &(from_node, to_node, from_socket, to_socket)) in link_specs.iter().enumerate() {
        let mut link = w.record("bNodeLink")?;
        link.link(&links, index)?;
        link.ptr("fromnode", nodes[from_node])?;
        link.ptr("tonode", nodes[to_node])?;
        link.ptr("fromsock", from_socket)?;
        link.ptr("tosock", to_socket)?;
        link.int("flag", 2)?;
        w.emit("DATA", links[index], link);
    }

    let mut material = w.record("Material")?;
    material.id("MA", &shader.name)?;
    material.ptr("nodetree", tree)?;
    material.int("use_nodes", 1)?;
    material.floats("r", &[shader.base_color[0]])?;
    material.floats("g", &[shader.base_color[1]])?;
    material.floats("b", &[shader.base_color[2]])?;
    material.floats("a", &[shader.base_color[3]])?;
    material.floats("roughness", &[shader.roughness])?;
    material.floats("metallic", &[shader.metallic])?;
    w.fill(slot, material);
    Ok(())
}

/// 5.3 uses the node tree as the render background, independently of the
/// legacy World.hor* viewport color.
pub(crate) fn world(w: &mut Writer, id: u64, color: [f32; 3]) -> Result<()> {
    let tree = w.alloc();
    let mut wo = w.record("World")?;
    wo.id("WO", "World")?;
    for (field, c) in ["horr", "horg", "horb"].into_iter().zip(color) {
        wo.floats(field, &[c])?;
    }
    wo.ptr("nodetree", tree)?;
    wo.int("use_nodes", 1)?;
    w.emit("WO", id, wo);
    let nodes = [w.alloc(), w.alloc()];
    let link = w.alloc();
    let mut nt = w.record("bNodeTree")?;
    nt.id("NT", "Shader Nodetree")?;
    nt.ptr("owner_id", id)?;
    nt.list("nodes", &nodes)?;
    nt.list("links", &[link])?;
    w.emit("DATA", tree, nt);
    let surface = [w.alloc()];
    let output = node_record(
        w,
        NodeSpec {
            name: "World Output",
            idname: "ShaderNodeOutputWorld",
            ty: 125,
            ..NODES[NODE_OUTPUT]
        },
        &surface,
        &[],
        0,
        &nodes,
        0,
    )?;
    w.emit("DATA", nodes[0], output);
    emit_sockets(
        w,
        &[SocketSpec::input("Surface", "Surface", 3, "NodeSocketShader").linked(Some(link))],
        &surface,
    )?;
    let inputs = [w.alloc(), w.alloc()];
    let shader = [w.alloc()];
    let background = node_record(
        w,
        NodeSpec {
            name: "Background",
            idname: "ShaderNodeBackground",
            ty: 130,
            custom1: 0,
            custom2: 0,
            ..NODES[NODE_PRINCIPLED]
        },
        &inputs,
        &shader,
        0,
        &nodes,
        1,
    )?;
    w.emit("DATA", nodes[1], background);
    let rgba = [color[0], color[1], color[2], 1.];
    emit_sockets(
        w,
        &[
            SocketSpec::input("Color", "Color", 2, "NodeSocketColor")
                .value(SocketValue::color(&rgba)),
            SocketSpec::input("Strength", "Strength", 0, "NodeSocketFloat")
                .value(SocketValue::float(0, 1., 0., f32::MAX)),
        ],
        &inputs,
    )?;
    emit_sockets(
        w,
        &[SocketSpec::output("Background", "Background", 3, "NodeSocketShader").linked(None)],
        &shader,
    )?;
    let mut edge = w.record("bNodeLink")?;
    edge.int("flag", 2)?;
    edge.ptr("fromnode", nodes[1])?;
    edge.ptr("tonode", nodes[0])?;
    edge.ptr("fromsock", shader[0])?;
    edge.ptr("tosock", surface[0])?;
    w.emit("DATA", link, edge);
    Ok(())
}
