//! A collection prototype lives in the Empty's local coordinates. Repeated
//! Empties reference one BSG1 mesh, while the sidecar keeps their authored
//! transforms and the original off-scene source objects.
use ba_blend::{
    Blend,
    mesh::Mesh,
    scene::{Instance, InstanceLimits, InstanceMode, MaterialSlot, Object},
};
use glam::Mat4;
use std::collections::{BTreeMap, HashMap, HashSet};

fn prototypes(file: &Blend<'_>, objects: &[Object]) -> BTreeMap<u64, Vec<Instance>> {
    if !objects.iter().any(Object::is_collection_instance) {
        return BTreeMap::new();
    }
    let scene = file
        .ids("GLOB")
        .next()
        .and_then(|v| v.follow("curscene"))
        .filter(|v| v.ty() == "Scene")
        .or_else(|| file.ids("SC").next());
    let Some(direct) = scene.and_then(crate::blend_bridge::members) else {
        return BTreeMap::new();
    };
    let mut seen = HashSet::new();
    let roots: HashSet<_> = objects
        .iter()
        .filter(|o| {
            o.is_collection_instance()
                && direct.contains(&o.old)
                && !o.hide_render
                && Mat4::from_cols_array_2d(&o.matrix_world)
                    .inverse()
                    .is_finite()
                && seen.insert(o.instance_collection)
        })
        .map(|o| o.old)
        .collect();
    let mut groups = BTreeMap::new();
    if roots.is_empty() {
        return groups;
    }
    let limits = InstanceLimits {
        max_instances: 16_384,
        max_depth: 8,
        max_work: 250_000,
    };
    if let Ok(instances) =
        file.collection_instances_with(objects, &roots, InstanceMode::Render, limits)
    {
        for instance in instances {
            if instance.object.object_type == 1 {
                groups
                    .entry(instance.path[1])
                    .or_insert_with(Vec::new)
                    .push(instance);
            }
        }
    }
    // The current editable sidecar has no way to propagate an edit of
    // a direct source into its baked copies. Only realize self-contained
    // prototypes. The raw instance API still exposes the complete graph.
    let parents: HashMap<_, _> = objects.iter().map(|o| (o.old, o.parent_old)).collect();
    let self_contained = |mut old: u64| {
        for _ in 0..64 {
            if old == 0 {
                return true;
            }
            if direct.contains(&old) {
                return false;
            }
            let Some(&parent) = parents.get(&old) else {
                return false;
            };
            old = parent;
        }
        false
    };
    groups.retain(|_, members| {
        members.iter().all(|m| {
            m.path
                .iter()
                .skip(2)
                .step_by(2)
                .copied()
                .all(self_contained)
        })
    });
    groups
}

fn materials(members: &[Instance]) -> Vec<MaterialSlot> {
    let mut slots = Vec::new();
    let mut seen = HashSet::new();
    for member in members {
        for slot in &member.object.material_slots {
            if seen.insert(slot.material) {
                let mut slot = slot.clone();
                slot.index = slots.len();
                slot.linked_to_object = false;
                slots.push(slot);
            }
        }
        if member.object.material_slots.is_empty() && seen.insert(0) {
            slots.push(MaterialSlot {
                index: slots.len(),
                material: 0,
                name: String::new(),
                linked_to_object: false,
            });
        }
    }
    slots
}

pub(super) fn bind(file: &Blend<'_>, objects: &mut [Object]) {
    let groups: HashMap<_, _> = prototypes(file, objects)
        .into_iter()
        .map(|(key, members)| (key, materials(&members)))
        .collect();
    let mut remaining = 250_000usize;
    for o in objects {
        if o.is_collection_instance()
            && let Some(slots) = groups.get(&o.instance_collection)
            && slots.len() <= remaining.min(4096)
        {
            remaining -= slots.len();
            o.ty = ba_blend::scene::ObjectType::Mesh;
            o.data = o.instance_collection;
            o.material_slots = slots.clone();
        }
    }
}

pub(super) fn collect(
    file: &Blend<'_>,
    objects: &[Object],
    out: &mut BTreeMap<u64, Mesh>,
    remaining: &mut usize,
) {
    let groups = prototypes(file, objects);
    if groups.is_empty() {
        return;
    }
    let roots: HashMap<_, _> = objects
        .iter()
        .filter(|o| o.is_collection_instance())
        .map(|o| (o.old, o))
        .collect();
    for (key, members) in groups {
        let Some(root) = roots.get(&members[0].path[0]) else {
            continue;
        };
        if root.data != key {
            continue;
        }
        let inverse = Mat4::from_cols_array_2d(&root.matrix_world).inverse();
        if !inverse.is_finite() {
            continue;
        }
        let slots: HashMap<_, _> = root
            .material_slots
            .iter()
            .map(|s| (s.material, s.index as i32))
            .collect();
        let mut mesh = Mesh {
            old: key,
            face_offsets: vec![0],
            name: root.name.clone(),
            ..Default::default()
        };
        let mut uv = Vec::new();
        let mut has_uv = false;
        for member in members {
            let matrix = inverse * Mat4::from_cols_array_2d(&member.matrix);
            let det = matrix.determinant();
            if !matrix.is_finite() || !det.is_finite() || det == 0. {
                continue;
            }
            let Some(data) = file
                .get(member.object.old)
                .and_then(|v| v.follow("data"))
                .filter(|v| v.ty() == "Mesh")
            else {
                continue;
            };
            let cost = data
                .int("verts_num")
                .max(data.int("totvert"))
                .max(data.int("corners_num"))
                .max(data.int("totloop"));
            let Ok(cost) = usize::try_from(cost) else {
                continue;
            };
            if cost == 0 || cost > *remaining {
                continue;
            }
            *remaining -= cost;
            let Ok(src) = file.mesh(data.old()) else {
                continue;
            };
            if src.positions.len().max(src.corner_verts.len()) > cost {
                continue;
            }
            let base = mesh.positions.len() as i32;
            mesh.positions.extend(
                src.positions
                    .iter()
                    .map(|&p| matrix.transform_point3(p.into()).to_array()),
            );
            has_uv |= !src.uvs.is_empty();
            for (f, pair) in src.face_offsets.windows(2).enumerate() {
                let first = pair[0] as usize;
                let end = pair[1] as usize;
                for i in first..end {
                    let j = if det < 0. && i > first {
                        end - (i - first)
                    } else {
                        i
                    };
                    mesh.corner_verts.push(src.corner_verts[j] + base);
                    uv.push(src.uvs.get(j).copied().unwrap_or_default());
                }
                mesh.face_offsets.push(mesh.corner_verts.len() as i32);
                mesh.sharp_face
                    .push(src.sharp_face.get(f).copied().unwrap_or(false));
                let index = src.material_indices.get(f).copied().unwrap_or(0) as usize;
                let old = member
                    .object
                    .material_slots
                    .get(index)
                    .map_or(0, |s| s.material);
                mesh.material_indices
                    .push(slots.get(&old).copied().unwrap_or(0));
            }
        }
        if !mesh.corner_verts.is_empty() && mesh.positions.iter().flatten().all(|v| v.is_finite()) {
            if has_uv {
                mesh.uvs = uv.into();
            }
            out.insert(key, mesh);
        }
    }
}
