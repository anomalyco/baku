//! BSG1 has no Separate XYZ socket. A two-texel linear alpha gradient
//! implements the identity function between texel centers. For materials
//! whose only UV consumer is this gradient we can interpolate a Generated
//! component via the evaluated corner UVs. The sidecar keeps authored UVs.
use anyhow::Result;
use ba_data_abi::scene_graph::{
    Id, MaterialGraph, Mesh, Scene,
    shader::{Link, Node, Value},
    wire,
};
use glam::{EulerRot, Mat4};
use image::{ImageEncoder, codecs::png::PngEncoder};
use std::collections::{BTreeMap, HashMap};

/// Cycles transforms Object coordinates by the referenced object's inverse
/// world matrix. The compact texture_coordinate node only knows the shading
/// object, so represent a referenced object's TRS as a Mapping node downstream
/// of world Position.
fn mapping_params(affine: [f32; 12]) -> Option<([f32; 3], [f32; 3], [f32; 3])> {
    let m = Mat4::from_cols_array(&[
        affine[0], affine[4], affine[8], 0., affine[1], affine[5], affine[9], 0., affine[2],
        affine[6], affine[10], 0., affine[3], affine[7], affine[11], 1.,
    ]);
    if !m.to_cols_array().iter().all(|v| v.is_finite()) {
        return None;
    }
    let (scale, rotation, translation) = m.to_scale_rotation_translation();
    let scale = scale.to_array();
    if scale.iter().any(|s| !s.is_finite() || s.abs() <= 1e-6)
        || !rotation.is_finite()
        || !translation.is_finite()
    {
        return None;
    }
    let (z, y, x) = rotation.to_euler(EulerRot::ZYX);
    let rotation = [x, y, z];
    let actual = ba_data_abi::blend::scene::mat4_from_trs(translation.to_array(), rotation, scale);
    if actual
        .as_flattened()
        .iter()
        .zip(m.to_cols_array())
        .any(|(a, b)| !a.is_finite() || (*a - b).abs() > 2e-5 * b.abs().max(1.))
    {
        return None;
    }
    Some((translation.to_array(), rotation, scale))
}

fn rewrite_object_coordinates(
    tree: &ba_data_abi::blend::material::NodeTree,
    graph: &mut MaterialGraph,
    objects: &[ba_data_abi::blend::scene::Object],
) {
    if graph.nodes.values().any(|node| {
        node.ty == "texture_coordinate"
            && node.params.get("use_transform") == Some(&Value::Bool(true))
    }) {
        return;
    }
    let mut tex_coords = tree.nodes_of("ShaderNodeTexCoord");
    let Some(coord) = tex_coords.next() else {
        return;
    };
    if tex_coords.next().is_some()
        || coord
            .tex_coord()
            .is_none_or(|c| c.from_instancer || c.object_name.as_deref().is_none_or(str::is_empty))
    {
        return;
    }
    let object_name = coord.tex_coord().unwrap().object_name.as_deref().unwrap();
    let mut graph_coords = graph
        .nodes
        .iter()
        .filter(|(_, node)| node.ty == "texture_coordinate");
    let Some((&coord_id, _)) = graph_coords.next() else {
        return;
    };
    if graph_coords.next().is_some() {
        return;
    }
    let object_links: Vec<usize> = graph
        .links
        .iter()
        .enumerate()
        .filter_map(|(index, link)| (link.src == coord_id && link.out == "object").then_some(index))
        .collect();
    if object_links.is_empty() {
        return;
    }
    let mut transform = None;
    for entity in objects {
        if entity.name == object_name {
            if transform.is_some() {
                return;
            }
            transform = Some(super::world_transform(entity));
        }
    }
    let Some((location, rotation, scale)) = transform.and_then(mapping_params) else {
        return;
    };
    let previous = graph.clone();
    let base = graph.nodes.keys().next_back().copied().unwrap_or(0);
    let geometry_id = base + 1;
    let mapping_id = base + 2;
    graph.nodes.insert(
        geometry_id,
        Node {
            ty: "geometry",
            params: BTreeMap::new(),
        },
    );
    graph.nodes.insert(
        mapping_id,
        Node {
            ty: "mapping",
            params: BTreeMap::from([
                ("mapping_type", Value::Enum("texture".into())),
                ("location", Value::F3(location)),
                ("rotation", Value::F3(rotation)),
                ("scale", Value::F3(scale)),
            ]),
        },
    );
    for index in object_links {
        graph.links[index].src = mapping_id;
        graph.links[index].out = "vector";
    }
    graph.links.push(Link {
        src: geometry_id,
        out: "position",
        dst: mapping_id,
        inlet: "vector",
    });
    if !graph.links.iter().any(|link| link.src == coord_id) {
        graph.nodes.remove(&coord_id);
    }
    if graph.encode().is_err() {
        *graph = previous;
    }
}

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
                ("colorspace", Value::Str("Non-Color".into())),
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
    material: &ba_data_abi::blend::material::Material,
    graph: &mut MaterialGraph,
    scene: &mut Scene,
    objects: &[ba_data_abi::blend::scene::Object],
) -> Result<Option<usize>> {
    let Some(tree) = material.node_tree() else {
        return Ok(None);
    };
    rewrite_object_coordinates(tree, graph, objects);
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
    fn referenced_object_trs_is_lowered_to_texture_mapping() {
        let location = [1.1, -0.9, 1.4];
        let rotation = [0.3, 0.15, 0.5];
        let scale = [2.4, 1.6, 1.0];
        let m = ba_data_abi::blend::scene::mat4_from_trs(location, rotation, scale);
        let c = m.as_flattened();
        let affine = [
            c[0], c[4], c[8], c[12], c[1], c[5], c[9], c[13], c[2], c[6], c[10], c[14],
        ];
        let (found_location, found_rotation, found_scale) =
            mapping_params(affine).expect("TRS object transform");
        assert_eq!(found_location, location);
        assert!(glam::Vec3::from(found_scale).abs_diff_eq(scale.into(), 1e-6));
        let rebuilt = ba_data_abi::blend::scene::mat4_from_trs(found_location, found_rotation, found_scale);
        assert!(
            rebuilt
                .as_flattened()
                .iter()
                .zip(c)
                .all(|(a, b)| (*a - b).abs() <= 2e-5 * b.abs().max(1.))
        );
        assert!(mapping_params([0.; 12]).is_none());
    }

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
