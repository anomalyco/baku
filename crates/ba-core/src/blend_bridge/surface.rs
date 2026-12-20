//! The v1 worker registry is deliberately smaller than Blender's node graph.
//! Follow the active surface only; keep unrepresented authoring nodes in SDNA.
use super::ramp::ramp;
use anyhow::{Context, Result, ensure};
use ba_blend::{
    Blend,
    material::{Material, Mix, Node as BlenderNode, NodeTree, SOCK_FLOAT, SOCK_RGBA, SOCK_VECTOR},
    writer::Shader,
};
use ba_scene_graph::{
    MaterialGraph, Scene,
    shader::{Link, Node, Value},
};
use std::{collections::BTreeMap, path::Path};

fn rgb([r, g, b, _]: [f32; 4]) -> Value {
    Value::F3([r, g, b])
}

pub(super) fn output<'a>(tree: &'a NodeTree, ty: &str) -> Option<&'a BlenderNode> {
    // Prefer the Cycles target over ALL, and the active output within each.
    tree.nodes
        .iter()
        .filter(|n| n.idname == ty && matches!(n.custom1, 0 | 2))
        .max_by_key(|n| (n.custom1, n.flag & 0x40))
}

pub(super) fn linked<'a>(
    tree: &'a NodeTree,
    to: u64,
    socket: &str,
) -> Option<(&'a BlenderNode, &'a str)> {
    let mut link = tree.links.iter().find(|l| {
        !l.muted
            && l.to_node == to
            && (l.to_socket_identifier == socket || l.to_socket_name == socket)
    })?;
    // Reroutes are transparent. Only bypass a muted node if there is
    // exactly one compatible input. Bound traversal even for cyclic SDNA.
    for _ in 0..64 {
        let node = tree.nodes.iter().find(|n| n.old == link.from_node)?;
        if node.idname == "NodeReroute" {
            link = tree
                .links
                .iter()
                .find(|l| !l.muted && l.to_node == node.old)?;
        } else if node.flag & (1 << 9) != 0 {
            let ty = node.output(&link.from_socket_identifier)?.type_code;
            let mut candidates = node.inputs.iter().filter(|s| s.type_code == ty);
            let input = candidates.next()?;
            if candidates.next().is_some() {
                return None;
            }
            link = tree
                .links
                .iter()
                .find(|l| !l.muted && l.to_node == node.old && l.to_socket == input.old)?;
        } else {
            return Some((node, &link.from_socket_name));
        }
    }
    None
}

// Resolve the source's active socket bank before converting to the destination.
// Inactive Mix sockets still carry defaults in SDNA.
fn mix_value(m: &Mix, color: bool) -> Option<Value> {
    let mix = |a: f32, b: f32, f: f32| {
        let t = if m.clamp_factor { f.clamp(0., 1.) } else { f };
        a * (1. - t) + b * t
    };
    match m.data_type {
        SOCK_FLOAT => {
            let v = mix(m.a_float, m.b_float, m.factor);
            Some(if color {
                Value::F3([v; 3])
            } else {
                Value::F32(v)
            })
        }
        SOCK_RGBA if m.blend_type == 0 && color => Some(Value::F3(std::array::from_fn(|i| {
            let v = mix(m.a_color[i], m.b_color[i], m.factor);
            if m.clamp_result { v.clamp(0., 1.) } else { v }
        }))),
        SOCK_VECTOR => {
            let v = std::array::from_fn(|i| {
                let factor = if m.factor_mode == 0 {
                    m.factor
                } else {
                    m.factor_vector[i]
                };
                mix(m.a_vector[i], m.b_vector[i], factor)
            });
            Some(if color {
                Value::F3(v)
            } else {
                Value::F32(v.iter().sum::<f32>() / 3.)
            })
        }
        _ => None,
    }
}

const BSDF_INPUTS: &[(&str, &str)] = &[
    ("Base Color", "base_color"),
    ("Metallic", "metallic"),
    ("Roughness", "roughness"),
    ("IOR", "ior"),
    ("Alpha", "alpha"),
    ("Emission Color", "emission_color"),
    ("Emission Strength", "emission_strength"),
    ("Transmission Weight", "transmission"),
    ("Coat Weight", "coat"),
    ("Normal", "normal"),
];

pub(super) fn lower(
    blend: &Blend<'_>,
    m: &Material,
    scene: &mut Scene,
    base: &Path,
) -> Result<MaterialGraph> {
    let [r, g, b, _] = m.base_color;
    let mut graph = MaterialGraph::principled([r, g, b]);
    let params = &mut graph.nodes.get_mut(&1).unwrap().params;
    params.insert("metallic", Value::F32(m.metallic));
    params.insert("roughness", Value::F32(m.roughness));
    let Some(tree) = m.node_tree() else {
        return Ok(graph);
    };
    let surface = output(tree, "ShaderNodeOutputMaterial")
        .and_then(|n| linked(tree, n.old, "Surface"))
        .map(|(n, _)| n)
        .or_else(|| tree.principled());
    let Some(root) = surface else {
        return Ok(graph);
    };
    let inputs: &[(&str, &str)] = if let Some(p) = root.principled() {
        params.extend([
            ("metallic", Value::F32(p.metallic)),
            ("roughness", Value::F32(p.roughness)),
            ("ior", Value::F32(p.ior)),
            ("alpha", Value::F32(p.alpha)),
            ("base_color", rgb(p.base_color)),
            ("emission_color", rgb(p.emission_color)),
            ("emission_strength", Value::F32(p.emission_strength)),
            ("coat", Value::F32(p.coat_weight)),
            ("transmission", Value::F32(p.transmission_weight)),
        ]);
        BSDF_INPUTS
    } else if root.idname == "ShaderNodeEmission" {
        // A black, index-matched surface adds no diffuse/specular component.
        params.insert("base_color", Value::F3([0.; 3]));
        params.insert("ior", Value::F32(1.));
        params.insert(
            "emission_color",
            rgb(root.input("Color").context("emission color")?.color()),
        );
        params.insert(
            "emission_strength",
            Value::F32(root.input("Strength").context("emission strength")?.float()),
        );
        &[
            ("Color", "emission_color"),
            ("Strength", "emission_strength"),
        ]
    } else {
        return Ok(graph);
    };
    let mut ids = BTreeMap::from([(root.old, 1u32)]);
    let mut pending = vec![(root, 1, inputs)];
    while let Some((node, dst, sockets)) = pending.pop() {
        for &(socket, inlet) in sockets {
            let Some((src_node, output)) = linked(tree, node.old, socket) else {
                continue;
            };
            let color = matches!(inlet, "base_color" | "emission_color");
            // Blender implicitly takes luminance when an identity grayscale
            // ramp feeds Bump.Height. The v1 registry has no color→float cast.
            let (src_node, output) = if !color
                && inlet != "normal"
                && output == "Color"
                && src_node.ramp().is_some_and(|r| {
                    r.stops.is_empty()
                        || (r.interpolation == 0
                            && r.stops.len() == 2
                            && r.stops[0].position == 0.
                            && r.stops[1].position == 1.
                            && r.stops[0].color[..3] == [0.; 3]
                            && r.stops[1].color[..3] == [1.; 3])
                }) {
                linked(tree, src_node.old, "Fac").unwrap_or((src_node, output))
            } else {
                (src_node, output)
            };
            if inlet != "normal" {
                let value = match src_node.idname.as_str() {
                    "ShaderNodeRGB" if color => src_node.output(output).map(|s| rgb(s.color())),
                    "ShaderNodeValue" => src_node.output(output).map(|s| {
                        if color {
                            Value::F3([s.float(); 3])
                        } else {
                            Value::F32(s.float())
                        }
                    }),
                    "ShaderNodeMix" | "ShaderNodeMixRGB"
                        if !tree
                            .links
                            .iter()
                            .any(|l| !l.muted && l.to_node == src_node.old) =>
                    {
                        src_node.mix().and_then(|m| mix_value(m, color))
                    }
                    _ => None,
                };
                if let Some(value) = value {
                    graph
                        .nodes
                        .get_mut(&dst)
                        .unwrap()
                        .params
                        .insert(inlet, value);
                    continue;
                }
            }
            let out = match (src_node.idname.as_str(), output) {
                ("ShaderNodeBump", "Normal") if inlet == "normal" => "normal",
                ("ShaderNodeTexNoise", "Fac" | "Factor") if !color && inlet != "normal" => "fac",
                ("ShaderNodeTexImage", "Alpha") if !color && inlet != "normal" => "alpha",
                ("ShaderNodeTexNoise" | "ShaderNodeTexImage" | "ShaderNodeValToRGB", "Color")
                    if color =>
                {
                    "color"
                }
                _ => continue,
            };
            let src = if let Some(&id) = ids.get(&src_node.old) {
                id
            } else {
                let id = u32::try_from(ids.len() + 1)?;
                ensure!(id <= 1024, "shader node limit");
                let (ty, params, incoming): (_, BTreeMap<_, _>, &[(&str, &str)]) = if let Some(n) =
                    src_node.noise()
                {
                    (
                        "noise_texture",
                        BTreeMap::from([
                            (
                                "dimensions",
                                Value::Enum(format!("{}D", n.dimensions.clamp(2, 4))),
                            ),
                            ("scale", Value::F32(n.scale)),
                            ("detail", Value::F32(n.detail)),
                            ("roughness", Value::F32(n.roughness)),
                        ]),
                        &[
                            ("Scale", "scale"),
                            ("Detail", "detail"),
                            ("Roughness", "roughness"),
                        ],
                    )
                } else if let Some(b) = src_node.bump() {
                    (
                        "bump",
                        BTreeMap::from([
                            ("height", Value::F32(b.height)),
                            ("strength", Value::F32(b.strength)),
                        ]),
                        &[
                            ("Height", "height"),
                            ("Strength", "strength"),
                            ("Normal", "normal"),
                        ],
                    )
                } else if let Some(band) = src_node.ramp() {
                    (
                        "rgb_ramp",
                        BTreeMap::from([
                            (
                                "fac",
                                Value::F32(src_node.input("Fac").map_or(0.5, |s| s.float())),
                            ),
                            ("color_ramp", ramp(scene, band)?),
                            ("interpolate", Value::Bool(band.interpolation != 4)),
                        ]),
                        &[("Fac", "fac")],
                    )
                } else if let Some(tex) = src_node.image() {
                    let assets = &mut scene.assets;
                    let Ok(hash) = super::image::texture(blend, base, tex.image_old, assets) else {
                        continue;
                    };
                    let space = blend
                        .get(tex.image_old)
                        .map(|im| im.string("colorspace_settings.name"));
                    let space = if space == Some("Non-Color") {
                        "Non-Color"
                    } else {
                        "sRGB"
                    };
                    (
                        "image_texture",
                        BTreeMap::from([
                            ("filename", Value::Asset(hash)),
                            ("colorspace", Value::Enum(space.into())),
                            ("alpha_type", Value::Enum("auto".into())),
                        ]),
                        &[],
                    )
                } else {
                    continue;
                };
                ids.insert(src_node.old, id);
                graph.nodes.insert(id, Node { ty, params });
                pending.push((src_node, id, incoming));
                id
            };
            graph.nodes.get_mut(&dst).unwrap().params.remove(inlet);
            graph.links.push(Link {
                src,
                out,
                dst,
                inlet,
            });
        }
    }
    Ok(graph)
}

pub(super) fn world(w: &ba_blend::scene::World, scene: &mut Scene) -> Result<()> {
    scene.world.shader = scene.resources.material(&MaterialGraph {
        nodes: BTreeMap::from([(
            1,
            Node {
                ty: "background_shader",
                params: BTreeMap::from([
                    ("color", Value::F3(w.color)),
                    ("strength", Value::F32(1.)),
                ]),
            },
        )]),
        links: vec![Link {
            src: 1,
            out: "background",
            dst: 0,
            inlet: "surface",
        }],
    })?;
    Ok(())
}

pub(super) fn fresh(name: String, graph: &MaterialGraph) -> Result<Shader> {
    let bsdf = graph
        .nodes
        .values()
        .find(|n| n.ty == "principled_bsdf")
        .context("expected principled material")?;
    let mut shader = Shader {
        name,
        bump_strength: 0.,
        ..Shader::default()
    };
    if let Some(Value::F3([r, g, b])) = bsdf.params.get("base_color") {
        shader.base_color = [*r, *g, *b, 1.];
    }
    for node in graph.nodes.values() {
        for (inlet, value) in &node.params {
            if let Value::F32(v) = value {
                match (node.ty, *inlet) {
                    ("principled_bsdf", "roughness") => shader.roughness = *v,
                    ("principled_bsdf", "metallic") => shader.metallic = *v,
                    ("principled_bsdf", "alpha") => shader.base_color[3] = *v,
                    ("noise_texture", "scale") => shader.noise_scale = *v,
                    ("bump", "strength") => shader.bump_strength = *v,
                    _ => (),
                }
            }
        }
    }
    Ok(shader)
}

pub(super) fn patch(
    blend: &mut Blend<'_>,
    old: u64,
    before: &MaterialGraph,
    after: &MaterialGraph,
) -> Result<()> {
    ensure!(
        before.links == after.links && before.nodes.keys().eq(after.nodes.keys()),
        "changing shader links requires a fresh export"
    );
    for (&id, node) in &after.nodes {
        let prior = &before.nodes[&id];
        ensure!(
            node.ty == prior.ty && node.params.keys().eq(prior.params.keys()),
            "changing node types requires a fresh export"
        );
        for (&name, value) in &node.params {
            if value == &prior.params[name] {
                continue;
            }
            if let ("base_color", Value::F3([r, g, b])) = (name, value) {
                let alpha = blend.get(old).context("missing material")?.float("a");
                blend.set_base_color(old, [*r, *g, *b, alpha])?;
                continue;
            }
            let (node_type, socket) = match (node.ty, name) {
                ("principled_bsdf", _) => (
                    "ShaderNodeBsdfPrincipled",
                    BSDF_INPUTS
                        .iter()
                        .find_map(|&(s, i)| (i == name).then_some(s))
                        .context("unsupported material edit")?,
                ),
                ("noise_texture", "scale") => ("ShaderNodeTexNoise", "Scale"),
                ("noise_texture", "detail") => ("ShaderNodeTexNoise", "Detail"),
                ("noise_texture", "roughness") => ("ShaderNodeTexNoise", "Roughness"),
                ("bump", "strength") => ("ShaderNodeBump", "Strength"),
                ("bump", "height") => ("ShaderNodeBump", "Height"),
                _ => anyhow::bail!("unsupported {} socket edit: {name}", node.ty),
            };
            let material = blend.get(old).context("missing material")?;
            let tree = material.follow("nodetree").context("missing node tree")?;
            let mut candidates = tree
                .list("nodes")
                .filter(|n| n.string("idname") == node_type);
            let target_node = candidates.next().context("missing shader node")?;
            ensure!(
                candidates.next().is_none(),
                "ambiguous shader node {node_type}"
            );
            drop(candidates);
            let socket = target_node
                .list("inputs")
                .find(|s| s.string("name") == socket)
                .context("missing socket")?;
            let target = socket
                .follow("default_value")
                .context("missing socket data")?;
            let field = target.field("value").context("missing socket value")?;
            let data: &[f32] = match value {
                Value::F32(v) => std::slice::from_ref(v),
                Value::F3(c) => c,
                _ => anyhow::bail!("unsupported edit"),
            };
            ensure!(
                field.bytes().len() >= std::mem::size_of_val(data),
                "invalid socket layout"
            );
            blend.patch_in(old, target.old(), field.offset(), data)?;
        }
    }
    Ok(())
}
