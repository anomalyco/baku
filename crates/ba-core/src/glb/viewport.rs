//! Convert the extra drawable components used by viewport glTF export.
//! Keep the direct MESH inspection API on its original object domain.
use crate::blend_bridge::{animation, key, matrix, world_transform};
use anyhow::{Result, ensure};
use ba_data_abi::blend::{
    Blend,
    scene::{InstanceLimits, InstanceMode, ObjectType},
};
use ba_data_abi::scene_graph::{Entity, Id, MaterialGraph, Scene};
use std::collections::{HashMap, HashSet};

pub(super) fn append(
    file: &Blend<'_>,
    path: &std::path::Path,
    namespace: Id,
    scene: &mut Scene,
) -> Result<()> {
    let mut objects: Vec<_> = file.objects().collect();
    animation::sample(file, &mut objects, scene.frame as f32 + scene.subframe);
    let mut roots = HashSet::new();
    let mut budget = usize::MAX;
    let mut surfaces = HashMap::new();
    for o in &objects {
        let id = key(namespace, b"OB", o.old);
        let Some(entity) = scene.entities.get_mut(&id) else {
            continue;
        };
        if o.is_collection_instance() && o.visible {
            roots.insert(o.old);
        }
        if entity.geometry != [0; 16]
            || o.modifiers.iter().any(|m| m.show_render)
            || !matches!(
                o.ty,
                ObjectType::Font | ObjectType::Curve | ObjectType::Metaball
            )
        {
            continue;
        }
        // Tessellate a shared datablock only once. A second object may
        // override individual slots, so the binding is per object.
        let geometry = key(namespace, b"viewport surface", o.old);
        let mesh = surfaces.entry(o.data).or_insert_with(|| {
            if budget == 0 {
                return None;
            }
            let mesh = match o.ty {
                ObjectType::Font => ba_data_abi::blend::font::tessellate(file, o.data),
                ObjectType::Curve => ba_data_abi::blend::curves::tessellate(file, o.data),
                _ => ba_data_abi::blend::metaballs::tessellate(file, o.data),
            }?;
            if mesh.corner_verts.is_empty()
                || mesh.corner_verts.len().max(mesh.positions.len()) > budget
            {
                return None;
            }
            Some(mesh)
        });
        let Some(mesh) = mesh else {
            continue;
        };
        let Some(left) = budget.checked_sub(mesh.corner_verts.len().max(mesh.positions.len()))
        else {
            continue;
        };
        budget = left;
        let mut slots: Vec<_> = o
            .material_slots
            .iter()
            .map(|s| key(namespace, b"MA", s.material))
            .collect();
        if slots.is_empty() {
            slots.push(key(namespace, b"MA", 0));
        }
        for &slot in &slots {
            scene
                .materials
                .entry(slot)
                .or_insert_with(|| MaterialGraph::principled([0.8; 3]));
        }
        let lowered = super::geometry::lower(mesh, slots)?;
        scene.meshes.insert(geometry, lowered);
        entity.geometry = geometry;
    }
    if roots.is_empty() {
        return Ok(());
    }
    // The instance path, not the name or the shared mesh, identifies a
    // drawn occurrence. Reuse the already evaluated prototype and slots.
    let limits = InstanceLimits {
        max_instances: usize::MAX,
        max_depth: 8,
        max_work: usize::MAX,
    };
    let files = file.open_linked_files(path);
    let mut prototypes = HashMap::new();
    for instance in
        files.collection_instances_with(&objects, &roots, InstanceMode::Viewport, limits)?
    {
        let object = &instance.object;
        let source_key = (instance.file, object.old);
        let mut e = if instance.file == 0
            && let Some(source) = scene.entities.get(&key(namespace, b"OB", object.old))
        {
            if source.geometry == [0; 16] {
                continue;
            }
            let mut e = Entity::new([0; 16]);
            e.name = source.name;
            e.geometry = source.geometry;
            e.override_slots = source.override_slots;
            e
        } else {
            // Off-scene collection members have no direct BSG1 entity.
            // Resolve the object and its mesh in their own address spaces.
            if object.ty != ObjectType::Mesh {
                continue;
            }
            let mut e = Entity::new([0; 16]);
            e.geometry = if let Some(&gid) = prototypes.get(&source_key) {
                gid
            } else {
                // The sampled direct-mesh view can use an OB address
                // as a synthetic binding for a split n-gon. Off-scene
                // prototypes must start from the original ID pointer.
                let Some(data) = files
                    .blend(instance.file)
                    .and_then(|doc| doc.get(object.old))
                    .map(|raw| raw.ptr("data"))
                else {
                    continue;
                };
                let Some((owner, addr)) = files.resolve(instance.file, data) else {
                    continue;
                };
                let Some(doc) = files.blend(owner) else {
                    continue;
                };
                let Some(raw) = doc.get(addr).filter(|v| v.ty() == "Mesh") else {
                    continue;
                };
                let cost = raw
                    .int("verts_num")
                    .max(raw.int("totvert"))
                    .max(raw.int("corners_num"))
                    .max(raw.int("totloop"));
                if cost <= 0 || cost as usize > budget {
                    continue;
                }
                budget -= cost as usize;
                let Ok(mut mesh) = doc.mesh(addr) else {
                    continue;
                };
                let mut slots: Vec<_> = object
                    .material_slots
                    .iter()
                    .map(|slot| {
                        let (f, old) = files
                            .resolve(instance.file, slot.material)
                            .unwrap_or((instance.file, slot.material));
                        let ns = if f == 0 {
                            namespace
                        } else {
                            key(namespace, b"library", f as u64)
                        };
                        key(ns, b"MA", old)
                    })
                    .collect();
                if slots.is_empty() {
                    slots.push(key(namespace, b"MA", 0));
                }
                for &slot in &slots {
                    scene
                        .materials
                        .entry(slot)
                        .or_insert_with(|| MaterialGraph::principled([0.8; 3]));
                }
                let mut user = object.clone();
                user.data = data;
                animation::viewport_stack(&mut user);
                let evaluated =
                    if instance.file == owner && user.modifiers.iter().any(|m| m.show_render) {
                        super::lower(doc, &mut mesh, &user, &slots, None, &mut budget).ok()
                    } else {
                        None
                    };
                let geometry = match evaluated {
                    Some(m) => m,
                    None => super::geometry::lower_owned(mesh, slots)?,
                };
                let gid = key(
                    key(namespace, b"library", instance.file as u64),
                    b"prototype",
                    object.old,
                );
                scene.meshes.insert(gid, geometry);
                prototypes.insert(source_key, gid);
                gid
            };
            e.name = scene.resources.string(&object.name)?;
            e
        };
        let id = instance
            .path
            .iter()
            .zip(&instance.path_files)
            .fold(namespace, |ns, (&old, &file)| {
                key(key(ns, b"source", file as u64), b"instance", old)
            });
        e.id = id;
        e.transform = world_transform(&instance.object);
        let transform = matrix(e.transform);
        if !transform.is_finite() || transform.determinant() == 0. {
            continue;
        }
        ensure!(
            scene.entities.insert(id, e).is_none(),
            "duplicate viewport instance"
        );
    }
    Ok(())
}

/// Blender's glTF exporter rounds corner normals to four decimals and
/// renormalizes them before it merges equal corners into one vertex.
pub(super) fn round_normals(scene: &mut Scene) {
    for mesh in scene.meshes.values_mut() {
        for normal in &mut mesh.normals {
            let rounded = normal.map(|x| (x * 1e4).round_ties_even() / 1e4);
            let length = rounded.iter().map(|x| x * x).sum::<f32>().sqrt();
            *normal = if length == 0. {
                [0., 0., 1.]
            } else {
                rounded.map(|x| x / length)
            };
        }
    }
}
