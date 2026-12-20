//! BSG1 has one default UV stream. Named layers and two-ring pointiness
//! use auxiliary vertex/corner attributes, matched by the canonical mesh
//! position and triangle digests. A topology edit cannot reuse old corners.
use super::{BlenderNode, Definition, MaterialGraph, Scene, Value};
use ba_blend::{Blend, material::Material, mesh::Mesh};
use ba_scene_graph::wire;
use glam::Vec3;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

const POINTINESS: &str = ".cycles.pointiness";
const UV: &str = ".cycles.uv.";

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
    if name.is_empty() || name.len() > 63 || node.custom1 != 0 {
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
    if n != normals.len() || mesh.edges.is_empty() {
        return None;
    }
    let mut ring = vec![Vec3::ZERO; n];
    let mut degree = vec![0u32; n];
    let mut edges = Vec::with_capacity(mesh.edges.len());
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
    for &[u, v] in &mesh.edges {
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
        .filter_map(|n| match n.params.get("attribute") {
            Some(Value::Str(name)) if name == POINTINESS || name.starts_with(UV) => {
                Some(name.clone())
            }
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
    let mut budget = 1_000_000usize;
    let mut staged = Vec::new();
    let mut auxiliary = BTreeSet::new();
    let mut failed = BTreeSet::new();
    let mut objects: Vec<_> = file
        .objects()
        .filter(|o| {
            o.ty == ba_blend::scene::ObjectType::Mesh
                && membership.as_ref().is_none_or(|ids| ids.contains(&o.old))
                && o.material_slots.iter().any(|s| s.material == m.old)
        })
        .collect();
    // Use the same convex-polygon loop order as the main mesh pipeline.
    super::super::eval::nonmesh::prepare(file, &mut objects);
    let mut evaluated = BTreeMap::new();
    super::super::eval::nonmesh::collect(file, &objects, &mut evaluated);
    for o in objects {
        let Some(mut mesh) = evaluated
            .get(&o.data)
            .cloned()
            .or_else(|| file.mesh(o.data).ok())
        else {
            continue;
        };
        if super::super::legacy::restore(file, &mut mesh).is_err() {
            continue;
        }
        let cost = mesh.positions.len() + mesh.corner_verts.len() + mesh.edges.len();
        if cost > budget {
            failed.extend(wanted.iter().cloned());
            break;
        }
        budget -= cost;
        for name in &wanted {
            let label = name.as_str();
            if staged.len() >= 256 {
                failed.insert(name.clone());
                continue;
            }
            if label.starts_with(UV) && file.get(o.data).is_some_and(|v| v.ptr("key") != 0) {
                failed.insert(name.clone());
                continue;
            }
            let mut mesh = mesh.clone();
            if let Some(name) = label.strip_prefix(UV) {
                let Some(map) = mesh.uv_map(name) else {
                    continue;
                };
                if !std::sync::Arc::ptr_eq(&mesh.uvs, &map.values) {
                    auxiliary.insert(label.to_owned());
                }
                mesh.uvs = map.values.clone();
            } else {
                mesh.sharp_face.fill(false);
                mesh.sharp_edge.fill(false);
                mesh.custom_normals = None;
            }
            let slots = vec![[1; 16]; o.material_slots.len().max(1)];
            let lowered = if label != POINTINESS && o.modifiers.iter().any(|m| m.show_render) {
                super::super::eval::lower(file, &mut mesh, &o, &slots, None, &mut budget)
            } else {
                super::super::geometry::lower(&mesh, slots)
            };
            let Ok(lowered) = lowered else {
                failed.insert(label.to_owned());
                continue;
            };
            if lowered.indices.is_empty() {
                failed.insert(name.clone());
                continue;
            }
            let corners = label != POINTINESS;
            let values = if corners {
                lowered.uv.iter().map(|&[u, v]| [u, v, 0., 1.]).collect()
            } else if let Some(v) = pointiness(&mesh, &lowered.normals) {
                v
            } else {
                continue;
            };
            if values.is_empty()
                || values.len() > budget
                || !values
                    .iter()
                    .flatten()
                    .all(|v| v.is_finite() && v.abs() <= 1e10)
            {
                continue;
            }
            budget -= values.len();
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
            data.extend((label.len() as u32).to_le_bytes());
            data.extend(label.as_bytes());
            data.push(u8::from(corners));
            data.extend(
                values
                    .into_iter()
                    .flatten()
                    .flat_map(super::super::geometry::color_bytes),
            );
            let h = wire::slab_hash(13, 1, 1, data.len() as u64, &data);
            staged.push((name.clone(), h, data));
        }
    }
    // Keep active UVs on the native stream. They follow mesh revisions,
    // including deformation. Use auxiliary corners only for a distinct layer.
    let active =
        |name: &str| name.starts_with(UV) && (!auxiliary.contains(name) || failed.contains(name));
    for (&id, node) in &mut graph.nodes {
        if let Some(Value::Str(name)) = node.params.get("attribute")
            && active(name)
        {
            *node = Definition::new("texture_coordinate").node;
            for link in graph.links.iter_mut().filter(|l| l.src == id) {
                link.out = "UV";
            }
        }
    }
    for (label, hash, bytes) in staged {
        if !active(&label) {
            scene
                .assets
                .0
                .entry(hash[..16].try_into().unwrap())
                .or_insert(bytes);
        }
    }
}
