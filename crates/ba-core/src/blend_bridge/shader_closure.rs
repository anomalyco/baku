//! Additional Cycles closures transported in the existing content-addressed
//! asset vocabulary. The environment Vector and emission Strength sockets
//! carry the two varying inputs; the worker restores the closure before SVM
//! compilation. No file name or arbitrary socket name comes from the asset.
use super::{BlenderNode, Definition, MaterialGraph, Node, Value, texture_definition};
use ba_data_abi::blend::Blend;
use ba_data_abi::scene_graph::{H, shader::Link, wire};

/// Every socket stays linkable: strand attributes and textures drive melanin,
/// tint and the random terms as often as color.
fn principled_hair(file: &Blend<'_>, n: &BlenderNode) -> Option<Definition> {
    let storage = file.get(n.old).and_then(|v| v.follow("storage"));
    let model = match storage.map_or(0, |s| s.int("model")) {
        0 => "Chiang",
        1 => "Huang",
        _ => return None,
    };
    let mode = match storage.map_or(i64::from(n.custom1), |s| s.int("parametrization")) {
        0 => "Direct coloring",
        1 => "Melanin concentration",
        2 => "Absorption coefficient",
        _ => return None,
    };
    let mut def = Definition::new("principled_hair_bsdf")
        .param("model", Value::Enum(model.into()))
        .param("parametrization", Value::Enum(mode.into()))
        .input("Color", "color")
        .input("Melanin", "melanin")
        .input("Melanin Redness", "melanin_redness")
        .input("Tint", "tint")
        .input("Absorption Coefficient", "absorption_coefficient")
        .input("Aspect Ratio", "aspect_ratio")
        .input("Roughness", "roughness")
        .input("Radial Roughness", "radial_roughness")
        .input("Coat", "coat")
        .input("IOR", "ior")
        .input("Offset", "offset")
        .input("Random Color", "random_color")
        .input("Random Roughness", "random_roughness")
        .out("BSDF", "BSDF");
    for (identifier, label, key) in [
        ("R lobe", "Reflection", "R"),
        ("TT lobe", "Transmission", "TT"),
        ("TRT lobe", "Secondary Reflection", "TRT"),
    ] {
        let known = n.inputs.iter().any(|s| s.identifier == identifier);
        def = def.input(if known { identifier } else { label }, key);
    }
    // Left alone, Cycles draws the random value of each strand itself.
    if n.input("Random").is_some_and(|s| s.linked) {
        def = def.input("Random", "random");
    }
    Some(def)
}

pub(super) fn describe(file: &Blend<'_>, n: &BlenderNode) -> Option<Definition> {
    let any_linked = |names: &[&str]| {
        names
            .iter()
            .any(|name| n.input(name).is_some_and(|s| s.linked))
    };
    let (kind, scalar) = match n.idname.as_str() {
        "ShaderNodeVolumeAbsorption" => (1u32, "Density"),
        "ShaderNodeVolumeScatter" if (0..=4).contains(&n.custom1) => {
            if any_linked(&["Anisotropy", "IOR", "Backscatter", "Alpha", "Diameter"]) {
                let phase = match n.custom1 {
                    0 => "Henyey-Greenstein",
                    1 => "Fournier-Forand",
                    2 => "Draine",
                    3 => "Rayleigh",
                    _ => "Mie",
                };
                return Some(
                    Definition::new("scatter_volume")
                        .input("Color", "color")
                        .input("Density", "density")
                        .input("Anisotropy", "anisotropy")
                        .input("IOR", "IOR")
                        .input("Backscatter", "backscatter")
                        .input("Alpha", "alpha")
                        .input("Diameter", "diameter")
                        .param("phase", Value::Enum(phase.to_owned()))
                        .output_at(0, "volume"),
                );
            }
            (2, "Density")
        }
        "ShaderNodeVolumePrincipled" => {
            if any_linked(&[
                "Anisotropy",
                "Absorption Color",
                "Emission Strength",
                "Emission Color",
                "Blackbody Intensity",
                "Blackbody Tint",
                "Temperature",
            ]) {
                let attr = |key, fallback: &str| {
                    n.input(key)
                        .and_then(|s| s.default.as_str())
                        .unwrap_or(fallback)
                        .to_owned()
                };
                return Some(
                    Definition::new("principled_volume")
                        .input("Color", "color")
                        .input("Density", "density")
                        .input("Anisotropy", "anisotropy")
                        .input("Absorption Color", "absorption_color")
                        .input("Emission Strength", "emission_strength")
                        .input("Emission Color", "emission_color")
                        .input("Blackbody Intensity", "blackbody_intensity")
                        .input("Blackbody Tint", "blackbody_tint")
                        .input("Temperature", "temperature")
                        .param("color_attribute", Value::Str(attr("Color Attribute", "")))
                        .param(
                            "density_attribute",
                            Value::Str(attr("Density Attribute", "density")),
                        )
                        .param(
                            "temperature_attribute",
                            Value::Str(attr("Temperature Attribute", "temperature")),
                        )
                        .output_at(0, "volume"),
                );
            }
            (3, "Density")
        }
        "ShaderNodeBsdfHairPrincipled" => return principled_hair(file, n),
        "ShaderNodeBsdfHair" => (6, "RoughnessU"),
        _ => return None,
    };
    let mut bytes = b"BACL0001".to_vec();
    bytes.extend(kind.to_le_bytes());
    let mut push = |value: f32| {
        if !value.is_finite() {
            return None;
        }
        bytes.extend(if value == 0. { 0f32 } else { value }.to_le_bytes());
        Some(())
    };
    let number = |key, fallback| n.input(key).map_or(fallback, |s| s.float());
    let color = |key, fallback| n.input(key).map_or(fallback, |s| s.vector());
    let fallback = match kind {
        3 => [0.5; 3],
        _ => [0.8; 3],
    };
    for v in color("Color", fallback) {
        push(v)?;
    }
    match kind {
        2 => {
            for (key, fallback) in [
                ("Anisotropy", 0.),
                ("IOR", 1.33),
                ("Backscatter", 0.1),
                ("Alpha", 0.5),
                ("Diameter", 20.),
            ] {
                push(number(key, fallback))?;
            }
            bytes.extend((n.custom1 as u32).to_le_bytes());
        }
        3 => {
            for (key, fallback) in [
                ("Anisotropy", 0.),
                ("Emission Strength", 0.),
                ("Blackbody Intensity", 0.),
                ("Temperature", 1000.),
            ] {
                push(number(key, fallback))?;
            }
            for (key, fallback) in [
                ("Absorption Color", 0.),
                ("Emission Color", 1.),
                ("Blackbody Tint", 1.),
            ] {
                for v in color(key, [fallback; 3]) {
                    push(v)?;
                }
            }
            for (key, fallback) in [
                ("Density Attribute", "density"),
                ("Color Attribute", ""),
                ("Temperature Attribute", "temperature"),
            ] {
                let label = n
                    .input(key)
                    .and_then(|s| s.default.as_str())
                    .unwrap_or(fallback);
                if label.contains('\0') {
                    return None;
                }
                bytes.extend((label.len() as u32).to_le_bytes());
                bytes.extend(label.as_bytes());
            }
        }
        6 => {
            push(number("Offset", 0.))?;
            push(number("RoughnessV", 1.0))?;
            bytes.extend(u32::from(n.custom1 == 1).to_le_bytes());
        }
        5 => bytes
            .extend(u32::from(n.idname == "ShaderNodeBsdfSheen" && n.custom1 == 1).to_le_bytes()),
        _ => {}
    }
    let mut def = Definition::new("emission")
        .input("Color", "color")
        .input(scalar, "strength")
        .param(
            "strength",
            Value::F32(if kind == 6 { 0.1 } else { 1. }),
        )
        .output_at(0, "emission");
    def.closure = Some(bytes);
    Some(def)
}

pub(super) fn attach(graph: &mut MaterialGraph, id: u32, bytes: &mut [u8]) -> Option<H> {
    // Constant folding can replace the socket's SDNA default.
    if let Some(Value::F3(color)) = graph.nodes.get_mut(&id)?.params.remove("color") {
        for (chunk, value) in bytes[12..24].as_chunks_mut::<4>().0.iter_mut().zip(color) {
            if !value.is_finite() {
                return None;
            }
            chunk.copy_from_slice(&super::super::geometry::color_bytes(value));
        }
    }
    let hash = wire::slab_hash(13, 1, 1, bytes.len() as u64, bytes);
    let marker = graph.nodes.len() as u32 + 1;
    let texture = texture_definition(true, hash, "Linear", None, None).node;
    if let Some(link) = graph
        .links
        .iter_mut()
        .find(|l| l.dst == id && l.inlet == "color")
    {
        link.dst = marker;
        link.inlet = "vector";
    }
    graph.nodes.insert(marker, texture);
    graph.links.push(Link {
        src: marker,
        out: "color",
        dst: id,
        inlet: "color",
    });
    Some(hash)
}

pub(super) fn displacement(surface: &mut MaterialGraph, displacement: MaterialGraph) -> Option<()> {
    let offset = *surface.nodes.keys().next_back().unwrap_or(&0);
    let offset = offset.checked_add(0)?;
    let mut links = displacement.links;
    for link in &mut links {
        link.src = link.src.checked_add(offset)?;
        if link.dst != 0 {
            link.dst = link.dst.checked_add(offset)?;
        }
    }
    for (id, node) in displacement.nodes {
        let id = id.checked_add(offset)?;
        surface.nodes.insert(id, node);
    }
    surface.links.extend(links);
    surface.encode().ok().map(|_| ())
}

// The compact output has one closure socket. Preserve separate surface and
// volume DAGs using an Add at their common root, split again by the worker.
pub(super) fn combine(surface: &mut MaterialGraph, mut volume: MaterialGraph) {
    let offset = surface.nodes.len() as u32;
    let root = offset + volume.nodes.len() as u32 + 1;
    for l in &mut surface.links {
        if l.dst == 0 {
            l.dst = root;
            l.inlet = "closure1";
        }
    }
    for l in &mut volume.links {
        l.src += offset;
        if l.dst == 0 {
            l.dst = root;
            l.inlet = "closure2";
        } else {
            l.dst += offset;
        }
    }
    surface
        .nodes
        .extend(volume.nodes.into_iter().map(|(i, n)| (offset + i, n)));
    surface.nodes.insert(
        root,
        Node {
            ty: "add_closure",
            params: Default::default(),
        },
    );
    surface.links.extend(volume.links);
    surface.links.push(Link {
        src: root,
        out: "closure",
        dst: 0,
        inlet: "surface",
    });
}
