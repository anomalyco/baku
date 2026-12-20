//! BSG1 has no Separate XYZ socket. A two-texel linear alpha gradient
//! implements the identity function between texel centers. For materials
//! whose only UV consumer is this gradient we can interpolate a Generated
//! component via the evaluated corner UVs. The sidecar keeps authored UVs.
use anyhow::Result;
use ba_scene_graph::{
    Id, MaterialGraph, Mesh, Scene,
    shader::{Link, Node, Value},
    wire,
};
use image::{ImageEncoder, codecs::png::PngEncoder};
use std::collections::{BTreeMap, HashMap};

fn connect(graph: &mut MaterialGraph, scene: &mut Scene, ramp: u32) -> Result<()> {
    let mut bytes = Vec::new();
    PngEncoder::new(&mut bytes).write_image(
        &[0, 0, 0, 0, 0, 0, 0, 255],
        2,
        1,
        image::ExtendedColorType::Rgba8,
    )?;
    let hash = wire::slab_hash(13, 1, 1, bytes.len() as u64, &bytes);
    scene
        .assets
        .0
        .entry(hash[..16].try_into().unwrap())
        .or_insert(bytes);
    let id = graph.nodes.keys().next_back().unwrap() + 1;
    graph.nodes.insert(
        id,
        Node {
            ty: "image_texture",
            params: BTreeMap::from([
                ("filename", Value::Asset(hash)),
                ("colorspace", Value::Enum("Non-Color".into())),
                ("alpha_type", Value::Enum("auto".into())),
            ]),
        },
    );
    graph.nodes.get_mut(&ramp).unwrap().params.remove("fac");
    graph.links.push(Link {
        src: id,
        out: "alpha",
        dst: ramp,
        inlet: "fac",
    });
    Ok(())
}

pub(super) fn project(mesh: &mut Mesh, axes: &HashMap<Id, usize>) {
    if mesh.indices.is_empty() || !mesh.slots.iter().any(|slot| axes.contains_key(slot)) {
        return;
    }
    let mut lo = mesh.positions[0];
    let mut hi = lo;
    for p in &mesh.positions {
        for i in 0..3 {
            lo[i] = lo[i].min(p[i]);
            hi[i] = hi[i].max(p[i]);
        }
    }
    for ((indices, &slot), uv) in mesh
        .indices
        .iter()
        .zip(&mesh.tri_material)
        .zip(mesh.uv.as_chunks_mut::<3>().0)
    {
        if let Some(&axis) = axes.get(&mesh.slots[slot as usize]) {
            let mid = (hi[axis] + lo[axis]) * 0.5;
            let span = (hi[axis] - lo[axis]).max(2e-5);
            for (&index, dst) in indices.iter().zip(uv) {
                let x = (mesh.positions[index as usize][axis] - mid) / span;
                *dst = [0.5 + 0.5 * x, 0.5];
            }
        }
    }
}

pub(super) fn lower(
    material: &ba_blend::material::Material,
    graph: &mut MaterialGraph,
    scene: &mut Scene,
) -> Result<Option<usize>> {
    let Some(tree) = material.node_tree() else {
        return Ok(None);
    };
    let mut bands = tree.nodes_of("ShaderNodeValToRGB");
    let Some(band) = bands.next() else {
        return Ok(None);
    };
    // With multiple ramps or another texture there is no unique UV binding.
    if bands.next().is_some() || graph.nodes.values().any(|n| n.ty == "image_texture") {
        return Ok(None);
    }
    let Some((&ramp, _)) = graph
        .nodes
        .iter()
        .find(|(_, n)| n.ty == "rgb_ramp" && n.params.contains_key("fac"))
    else {
        return Ok(None);
    };
    let input = |to, name| {
        let link = tree
            .links
            .iter()
            .find(|l| !l.muted && l.to_node == to && l.to_socket_identifier == name)?;
        let node = tree
            .nodes
            .iter()
            .find(|n| n.old == link.from_node && n.flag & (1 << 9) == 0)?;
        Some((node, link.from_socket_identifier.as_str()))
    };
    let Some((sep, component)) = input(band.old, "Fac") else {
        return Ok(None);
    };
    let Some((coord, "Generated")) = input(sep.old, "Vector") else {
        return Ok(None);
    };
    if sep.idname != "ShaderNodeSeparateXYZ"
        || !coord.tex_coord().is_some_and(|c| !c.from_instancer)
    {
        return Ok(None);
    }
    let Some(axis) = ["X", "Y", "Z"].iter().position(|&c| c == component) else {
        return Ok(None);
    };
    connect(graph, scene, ramp)?;
    Ok(Some(axis))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_only_overrides_the_bound_faces() {
        let mut state = 0xa25d_6d3bu32;
        for _ in 0..1024 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let axis = (state % 3) as usize;
            let fraction = ((state >> 8) & 255) as f32 / 256.;
            let mut middle = [1.; 3];
            middle[axis] = fraction * 8. - 4.;
            let mut mesh = Mesh {
                positions: vec![[-4.; 3], middle, [4.; 3]],
                indices: vec![[2, 1, 0], [0, 1, 2]],
                tri_material: vec![0, 1],
                slots: vec![[1; 16], [2; 16]],
                uv: vec![[1., 0.]; 6],
                ..Default::default()
            };
            project(&mut mesh, &HashMap::from([([1; 16], axis)]));
            assert_eq!(
                mesh.uv[..3],
                [[0.75, 0.5], [0.25 + fraction * 0.5, 0.5], [0.25, 0.5]]
            );
            assert_eq!(mesh.uv[3..], [[1., 0.]; 3]);
        }
    }
}
