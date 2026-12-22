//! BSG1 has one default UV stream. Named layers and two-ring pointiness
//! use auxiliary vertex/corner attributes, matched by the canonical mesh
//! position and triangle digests. A topology edit cannot reuse old corners.
use super::{BlenderNode, Definition, MaterialGraph, Scene, Value};
use ba_blend::{
    Blend,
    material::Material,
    mesh::{AttributeValues, Mesh, MeshDomain},
};
use ba_scene_graph::wire;
use glam::Vec3;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

const POINTINESS: &str = ".cycles.pointiness";
const UV: &str = ".cycles.uv.";
const ATTR: &str = ".cycles.attr.";

fn generic_label(name: &str) -> String {
    format!("{ATTR}{name}")
}

fn attribute_values(
    file: &Blend<'_>,
    mesh: &Mesh,
    name: &str,
) -> Option<(MeshDomain, Vec<[f32; 4]>)> {
    if let Ok((attributes, _)) = file.generic_attributes(mesh)
        && let Some(attribute) = attributes.into_iter().find(|attribute| attribute.name == name)
    {
        let values = match attribute.values {
            AttributeValues::Bool(values) => values
                .into_iter()
                .map(|value| {
                    let f = if value { 1.0 } else { 0.0 };
                    [f, f, f, 1.0]
                })
                .collect(),
            AttributeValues::Int(values) => values
                .into_iter()
                .map(|value| {
                    let f = value as f32;
                    [f, f, f, 1.0]
                })
                .collect(),
            AttributeValues::Float(values) => values
                .into_iter()
                .map(|value| [value, value, value, 1.0])
                .collect(),
            AttributeValues::Vector(values) => values
                .into_iter()
                .map(|[x, y, z]| [x, y, z, 1.0])
                .collect(),
        };
        return Some((attribute.domain, values));
    }
    if let Some(layer) = mesh
        .float2_attributes
        .iter()
        .find(|layer| layer.name == name)
    {
        return Some((
            layer.domain,
            layer
                .values
                .iter()
                .map(|&[u, v]| [u, v, 0.0, 1.0])
                .collect(),
        ));
    }
    if let Some(color) = mesh.colors.iter().find(|color| color.name == name) {
        return Some((color.domain, color.values.clone()));
    }
    None
}

pub(super) fn pointiness_socket(node: &BlenderNode, socket: &str) -> bool {
    matches!(
        node.idname.as_str(),
        "ShaderNodeNewGeometry" | "ShaderNodeGeometry"
    ) && socket == "Pointiness"
}

pub(super) fn curvature() -> Definition {
    Definition::new("attribute")
        .param("attribute", Value::Str(POINTINESS.into()))
        .out("Pointiness", "fac")
}

pub(super) fn named_uv(file: &Blend<'_>, node: &BlenderNode) -> Option<Definition> {
    let name = file.get(node.old)?.follow("storage")?.string("uv_map");
    if name.is_empty() || node.custom1 != 0 {
        return None;
    }
    Some(
        Definition::new("attribute")
            .param("attribute", Value::Str(format!("{UV}{name}")))
            .out("UV", "vector"),
    )
}

fn pointiness(mesh: &Mesh, normals: &[[f32; 3]]) -> Option<Vec<[f32; 4]>> {
    let n = mesh.positions.len();
    if n != normals.len() {
        return None;
    }
    let edge_pairs: Vec<[i32; 2]>;
    let raw_edges: &[[i32; 2]] = if !mesh.edges.is_empty() {
        &mesh.edges
    } else {
        let mut list = Vec::new();
        for pair in mesh.face_offsets.windows(2) {
            let start = usize::try_from(pair[0]).ok()?;
            let end = usize::try_from(pair[1]).ok()?;
            let face = mesh.corner_verts.get(start..end)?;
            for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
                if a != b {
                    list.push([a, b]);
                }
            }
        }
        edge_pairs = list;
        &edge_pairs
    };
    if raw_edges.is_empty() {
        return None;
    }
    let mut ring = vec![Vec3::ZERO; n];
    let mut degree = vec![0u32; n];
    let mut edges = Vec::with_capacity(raw_edges.len());
    let mut seen = HashSet::new();
    let mut weld = HashMap::new();
    let mut normal = vec![Vec3::ZERO; n];
    let mut index = Vec::with_capacity(n);
    for (i, p) in mesh.positions.iter().enumerate() {
        let key = p.map(super::super::geometry::color_bytes);
        let root = *weld.entry(key).or_insert(i);
        normal[root] += Vec3::from(normals[i]);
        index.push(root);
    }
    for &[u, v] in raw_edges {
        let a = *index.get(u as usize)?;
        let b = *index.get(v as usize)?;
        if a == b || !seen.insert((a.min(b), a.max(b))) {
            continue;
        }
        let dir =
            (Vec3::from(mesh.positions[b]) - Vec3::from(mesh.positions[a])).normalize_or_zero();
        ring[a] += dir;
        ring[b] -= dir;
        degree[a] += 1;
        degree[b] += 1;
        edges.push((a, b));
    }
    let raw: Vec<_> = (0..n)
        .map(|i| {
            if degree[i] == 0 {
                return 0.;
            }
            let cosine = normal[i]
                .normalize_or_zero()
                .dot(ring[i] / degree[i] as f32);
            cosine.clamp(-1., 1.).acos() * std::f32::consts::FRAC_1_PI
        })
        .collect();
    let mut blurred = raw.clone();
    for (a, b) in edges {
        blurred[a] += raw[b];
        blurred[b] += raw[a];
    }
    Some(
        index
            .into_iter()
            .map(|i| {
                let v = blurred[i] / (degree[i] + 1) as f32;
                [v, v, v, 1.]
            })
            .collect(),
    )
}

pub(super) fn stage(file: &Blend<'_>, m: &Material, graph: &mut MaterialGraph, scene: &mut Scene) {
    let wanted: BTreeSet<_> = graph
        .nodes
        .values()
        .filter(|n| n.ty == "attribute")
        .filter_map(|n| match n.params.get("attribute") {
            Some(Value::Str(name)) if !name.is_empty() => Some(name.clone()),
            _ => None,
        })
        .collect();
    if wanted.is_empty() {
        return;
    }
    let membership = file
        .ids("GLOB")
        .next()
        .and_then(|g| g.follow("curscene"))
        .or_else(|| file.ids("SC").next())
        .and_then(super::super::members);
    let mut objects: Vec<_> = file
        .objects()
        .filter(|o| {
            o.ty == ba_blend::scene::ObjectType::Mesh
                && membership.as_ref().is_none_or(|ids| ids.contains(&o.old))
                && o.material_slots.iter().any(|s| s.material == m.old)
        })
        .collect();
    // A named socket may use the native UV stream only if the requested
    // layer is active on every user with UVs. Classify the original meshes
    // before splitting caps, applying modifiers or spending staging budget.
    let mut present = BTreeSet::new();
    let mut auxiliary = BTreeSet::new();
    if wanted.iter().any(|key| key.starts_with(UV)) {
        let mut seen = HashSet::new();
        for o in &objects {
            if !seen.insert(o.data) {
                continue;
            }
            let Ok(mesh) = file.mesh(o.data) else {
                continue;
            };
            classify_uvs(&mesh, &wanted, &mut present, &mut auxiliary);
        }
    }
    let active = |label: &str| present.contains(label) && !auxiliary.contains(label);
    for (&id, node) in &mut graph.nodes {
        if let Some(Value::Str(name)) = node.params.get("attribute")
            && name.starts_with(UV)
            && active(name)
        {
            *node = Definition::new("texture_coordinate").node;
            for link in graph.links.iter_mut().filter(|l| l.src == id) {
                link.out = "UV";
            }
        }
    }
    // A missing name stays an unbound attribute (zero). Never let a failed
    // user switch the graph back to the active map for successful users.
    let wanted: Vec<_> = wanted
        .iter()
        .filter(|name| {
            if name.as_str() == POINTINESS {
                true
            } else if name.starts_with(UV) {
                present.contains(*name) && !active(name)
            } else {
                true
            }
        })
        .collect();
    if wanted.is_empty() {
        return;
    }
    let mut budget = usize::MAX;
    let mut staged_generic = BTreeSet::new();
    // Use the same convex-polygon loop order as the main mesh pipeline.
    super::super::eval::nonmesh::prepare(file, &mut objects);
    let mut evaluated = BTreeMap::new();
    super::super::eval::nonmesh::collect(file, &objects, &mut evaluated);
    for o in objects {
        let Some(mesh) = evaluated
            .get(&o.data)
            .cloned()
            .or_else(|| file.mesh(o.data).ok())
        else {
            continue;
        };
        for name in &wanted {
            let label = name.as_str();
            let is_uv = label.starts_with(UV);
            let is_pointiness = label == POINTINESS;
            let is_generic = !is_uv && !is_pointiness;
            let mut mesh = mesh.clone();
            let mut generic_source = None;
            if is_generic {
                let Some((domain, values)) = attribute_values(file, &mesh, label) else {
                    continue;
                };
                let expanded = match domain {
                    MeshDomain::Corner | MeshDomain::Face => {
                        super::super::geometry::expanded_faces(&mesh, &mesh.positions).ok()
                    }
                    _ => None,
                };
                generic_source = Some((domain, values, expanded));
            }
            if let Some(name) = label.strip_prefix(UV) {
                let Some(map) = mesh.uv_map(name) else {
                    continue;
                };
                mesh.uvs = map.values.clone();
                if file.get(mesh.old).is_some_and(|v| v.ptr("key") != 0) {
                    let frame = scene.frame as f32 + scene.subframe;
                    let Ok(positions) = super::super::shapes::positions(file, &mesh, frame) else {
                        continue;
                    };
                    mesh.positions = positions;
                    mesh.normals.clear();
                    mesh.custom_normals = None;
                }
            } else if is_pointiness {
                mesh.sharp_face.fill(false);
                mesh.sharp_edge.fill(false);
                mesh.custom_normals = None;
            }
            let slots = vec![[1; 16]; o.material_slots.len().max(1)];
            let mut cage = None;
            let has_stack = o.modifiers.iter().any(|m| m.show_render);
            let lowered = if !is_pointiness && has_stack {
                super::super::eval::lower(file, &mut mesh, &o, &slots, None, &mut budget)
            } else if is_pointiness && has_stack {
                super::super::eval::lower_with_cage(
                    file,
                    &mut mesh,
                    &o,
                    &slots,
                    None,
                    &mut budget,
                    Some(&mut cage),
                )
            } else {
                super::super::geometry::lower(&mesh, slots)
            };
            let Ok(lowered) = lowered else {
                continue;
            };
            if lowered.indices.is_empty() {
                continue;
            }
            let (corners, values): (bool, Vec<[f32; 4]>) = if is_uv {
                (
                    true,
                    lowered
                        .uv
                        .iter()
                        .map(|&[u, v]| [u, v, 0., 1.])
                        .collect(),
                )
            } else if is_pointiness {
                let Some(values) = pointiness(cage.as_ref().unwrap_or(&mesh), &lowered.normals)
                else {
                    continue;
                };
                (false, values)
            } else {
                let Some((domain, source, expanded)) = generic_source.take() else {
                    continue;
                };
                match domain {
                    MeshDomain::Point => {
                        if source.len() != mesh.positions.len()
                            || source.len() != lowered.positions.len()
                        {
                            continue;
                        }
                        (false, source)
                    }
                    MeshDomain::Corner => {
                        let Some((loops, _)) = expanded else {
                            continue;
                        };
                        if source.len() != mesh.corner_verts.len()
                            || loops.len() != lowered.indices.len() * 3
                        {
                            continue;
                        }
                        let mut values = Vec::with_capacity(loops.len());
                        let mut valid = true;
                        for &corner in &loops {
                            if let Some(&value) = source.get(corner) {
                                values.push(value);
                            } else {
                                valid = false;
                                break;
                            }
                        }
                        if !valid {
                            continue;
                        }
                        (true, values)
                    }
                    MeshDomain::Face => {
                        let Some((_, face_ids)) = expanded else {
                            continue;
                        };
                        if source.len() != mesh.face_count()
                            || face_ids.len() != lowered.indices.len() * 3
                        {
                            continue;
                        }
                        let mut values = Vec::with_capacity(face_ids.len());
                        let mut valid = true;
                        for &face in &face_ids {
                            if let Some(&value) = source.get(face) {
                                values.push(value);
                            } else {
                                valid = false;
                                break;
                            }
                        }
                        if !valid {
                            continue;
                        }
                        (true, values)
                    }
                    _ => continue,
                }
            };
            if values.is_empty()
                || !values.iter().flatten().all(|v| v.is_finite())
            {
                continue;
            }
            let emit_label = if is_generic {
                staged_generic.insert(label.to_owned());
                generic_label(label)
            } else {
                label.to_owned()
            };
            let p: Vec<_> = lowered
                .positions
                .iter()
                .flatten()
                .copied()
                .flat_map(super::super::geometry::color_bytes)
                .collect();
            let t: Vec<_> = lowered
                .indices
                .iter()
                .flatten()
                .copied()
                .flat_map(u32::to_le_bytes)
                .collect();
            let mut data = b"BAATTR01".to_vec();
            data.extend(wire::slab_hash(
                13,
                7,
                12,
                lowered.positions.len() as u64,
                &p,
            ));
            data.extend(wire::slab_hash(13, 9, 12, lowered.indices.len() as u64, &t));
            data.extend((o.name.len() as u32).to_le_bytes());
            data.extend(o.name.as_bytes());
            data.extend((emit_label.len() as u32).to_le_bytes());
            data.extend(emit_label.as_bytes());
            data.push(u8::from(corners));
            data.extend(
                values
                    .into_iter()
                    .flatten()
                    .flat_map(super::super::geometry::color_bytes),
            );
            let h = wire::slab_hash(13, 1, 1, data.len() as u64, &data);
            scene
                .assets
                .0
                .entry(h[..16].try_into().unwrap())
                .or_insert(data);
        }
    }
    for node in graph.nodes.values_mut() {
        if node.ty != "attribute" {
            continue;
        }
        let Some(Value::Str(name)) = node.params.get("attribute").cloned() else {
            continue;
        };
        if name.is_empty()
            || name == POINTINESS
            || name.starts_with(UV)
            || !staged_generic.contains(&name)
        {
            continue;
        }
        node.params
            .insert("attribute", Value::Str(generic_label(&name)));
    }
}

fn classify_uvs(
    mesh: &Mesh,
    wanted: &BTreeSet<String>,
    present: &mut BTreeSet<String>,
    auxiliary: &mut BTreeSet<String>,
) {
    for label in wanted {
        let Some(name) = label.strip_prefix(UV) else {
            continue;
        };
        if let Some(map) = mesh.uv_map(name) {
            present.insert(label.clone());
            if !std::sync::Arc::ptr_eq(&mesh.uvs, &map.values) {
                auxiliary.insert(label.clone());
            }
        } else if !mesh.uvs.is_empty() {
            auxiliary.insert(label.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_blend::mesh::{Float2Attribute, MeshDomain};
    #[test]
    fn shared_uv_names_require_agreement_across_meshes() {
        let a = Float2Attribute {
            name: "UVMap".into(),
            domain: MeshDomain::Corner,
            values: vec![[0.9, 0.1]].into(),
        };
        let b = Float2Attribute {
            name: "Second".into(),
            domain: MeshDomain::Corner,
            values: vec![[0.1, 0.9]].into(),
        };
        let first = Mesh {
            uvs: a.values.clone(),
            uv_maps: vec![a.clone(), b.clone()],
            ..Mesh::default()
        };
        let other = Mesh {
            uvs: b.values.clone(),
            uv_maps: vec![b],
            ..Mesh::default()
        };
        let labels = ["UVMap", "Second", "Absent"].map(|name| format!("{UV}{name}"));
        let wanted = BTreeSet::from(labels.clone());
        for users in [[&first, &other], [&other, &first]] {
            let mut present = BTreeSet::new();
            let mut aux = BTreeSet::new();
            for mesh in users {
                classify_uvs(mesh, &wanted, &mut present, &mut aux);
            }
            assert!(!present.contains(&labels[2]));
            assert!(present.contains(&labels[0]) && aux.contains(&labels[0]));
            assert!(present.contains(&labels[1]) && aux.contains(&labels[1]));
        }
    }
}
