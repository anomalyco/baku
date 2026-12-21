//! Additional Cycles closures transported in the existing content-addressed
//! asset vocabulary. The environment Vector and emission Strength sockets
//! carry the two varying inputs; the worker restores the closure before SVM
//! compilation. No file name or arbitrary socket name comes from the asset.
use super::{BlenderNode, Definition, MaterialGraph, Node, Value, texture_definition};
use ba_blend::Blend;
use ba_scene_graph::{H, shader::Link, wire};

pub(super) fn describe(file: &Blend<'_>, n: &BlenderNode) -> Option<Definition> {
    let (kind, scalar) = match n.idname.as_str() {
        "ShaderNodeVolumeAbsorption" => (1u32, "Density"),
        "ShaderNodeVolumeScatter" if (0..=4).contains(&n.custom1) => (2, "Density"),
        "ShaderNodeVolumePrincipled" => (3, "Density"),
        "ShaderNodeBsdfHairPrincipled" => (4, "Roughness"),
        "ShaderNodeBsdfHair" => (6, "RoughnessU"),
        _ => return None,
    };
    let mut bytes = b"BACL0001".to_vec();
    bytes.extend(kind.to_le_bytes());
    let mut push = |value: f32| {
        if !value.is_finite() || value.abs() > 1e10 {
            return None;
        }
        bytes.extend(if value == 0. { 0f32 } else { value }.to_le_bytes());
        Some(())
    };
    let number = |key, fallback| n.input(key).map_or(fallback, |s| s.float());
    let color = |key, fallback| n.input(key).map_or(fallback, |s| s.vector());
    let fallback = match kind {
        3 => [0.5; 3],
        4 => [0.017513, 0.005763, 0.002059],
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
        4 => {
            let storage = file.get(n.old).and_then(|v| v.follow("storage"));
            let model = storage.map_or(0, |s| s.int("model"));
            let mode = storage.map_or(i64::from(n.custom1), |s| s.int("parametrization"));
            if !(0..=1).contains(&model) || !(0..=2).contains(&mode) {
                return None;
            }
            for (key, fallback) in [
                ("Melanin", 0.8),
                ("Melanin Redness", 1.),
                ("Aspect Ratio", 0.85),
                ("Offset", 2f32.to_radians()),
                ("Radial Roughness", 0.3),
                ("Coat", 0.),
                ("IOR", 1.55),
                ("Random Roughness", 0.),
                ("Random Color", 0.),
                ("R lobe", 1.),
                ("TT lobe", 1.),
                ("TRT lobe", 1.),
            ] {
                push(number(key, fallback))?;
            }
            for v in color("Tint", [1.; 3])
                .into_iter()
                .chain(color("Absorption Coefficient", [0.245531, 0.52, 1.365]))
            {
                push(v)?;
            }
            bytes.extend((model as u32).to_le_bytes());
            bytes.extend((mode as u32).to_le_bytes());
        }
        6 => {
            push(number("Offset", 0.))?;
            push(number("RoughnessV", 0.2))?;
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
            Value::F32(match kind {
                4 => 0.3,
                6 => 0.2,
                _ => 1.,
            }),
        )
        .output_at(0, "emission");
    def.closure = Some(bytes);
    Some(def)
}

pub(super) fn attach(graph: &mut MaterialGraph, id: u32, bytes: &mut [u8]) -> Option<H> {
    // Constant folding can replace the socket's SDNA default.
    if let Some(Value::F3(color)) = graph.nodes.get_mut(&id)?.params.remove("color") {
        for (chunk, value) in bytes[12..24].as_chunks_mut::<4>().0.iter_mut().zip(color) {
            if !value.is_finite() || value.abs() > 1e10 {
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
