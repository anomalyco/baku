//! Shading samples for library overrides whose action lives entirely in the
//! linked file. No local Action block exists to trigger the ordinary shutter
//! sampler. Evaluate through the same rig and constraint APIs, including
//! local attachments, and compute normals on the defining polygon mesh.
use super::{light_settings, motion_samples};
use crate::blend_bridge::{animation, constraints, geometry, matrix, rigs, world_transform};
use ba_blend::{Blend, scene::ObjectType};
use ba_scene_graph::{Entity, Id, Scene, wire};
use std::{collections::HashSet, path::Path};

fn id(old: u64) -> Id {
    u128::from(old).to_le_bytes()
}

pub(super) fn stage(file: &Blend<'_>, dir: &Path, scene: &mut Scene) -> Option<()> {
    let shutter = scene.render.shutter;
    if shutter[0] >= shutter[1]
        || file.libraries().next().is_none()
        || file.actions().next().is_some()
        || !file
            .ids("ID")
            .any(|v| v.string("name").starts_with("AC") && v.ptr("lib") != 0)
    {
        return None;
    }
    let sc = file
        .ids("GLOB")
        .next()
        .and_then(|g| g.follow("curscene"))
        .or_else(|| file.ids("SC").next())?;
    let members = super::super::members(sc)?;
    let subframe = sc.float("r.subframe");
    let objects: Vec<_> = file.objects().take(65537).collect();
    if objects.len() > 65536
        || !objects.iter().any(|o| {
            o.ty == ObjectType::Mesh
                && members.contains(&o.old)
                && file.get(o.data).is_some_and(|m| m.ty() == "ID")
        })
    {
        return None;
    }
    let offsets = motion_samples::sample_offsets(shutter, 1);
    let center = offsets.iter().position(|&v| v == 0.)?;
    let mut frames = Vec::new();
    let mut total = 0;
    for &offset in &offsets {
        let mut actors = objects.clone();
        let frame = scene.frame as f32 + subframe + offset;
        let influences = animation::sample(file, &mut actors, frame);
        let rig = rigs::evaluate(file, dir, &actors, frame);
        let mut sample = Scene::default();
        for o in actors.iter().filter(|o| members.contains(&o.old)) {
            let mut entity = Entity::new(id(o.old));
            entity.transform = world_transform(o);
            if o.ty == ObjectType::Mesh {
                entity.geometry = id(o.data);
            }
            sample.entities.insert(entity.id, entity);
        }
        constraints::solve(file, &mut sample, &rig.poses, &influences, &id);
        total += rig.skins.values().map(Vec::len).sum::<usize>();
        if total > 1_000_000 {
            return None;
        }
        frames.push((sample.entities, rig.skins, rig.linked));
    }
    let mut data = b"BAMOT001".to_vec();
    data.extend(scene.frame.to_le_bytes());
    data.extend(geometry::color_bytes(subframe));
    data.extend((offsets.len() as u32).to_le_bytes());
    for t in &offsets {
        data.extend(geometry::color_bytes(
            t * (scene.fps[1] as f32 / scene.fps[0] as f32),
        ));
    }
    let pos = data.len();
    data.extend(0u32.to_le_bytes());
    let mut count = 0u32;
    let mut names = HashSet::new();
    for obj in objects
        .iter()
        .filter(|o| o.ty == ObjectType::Mesh && members.contains(&o.old))
    {
        if obj.name.is_empty() || obj.name.len() > 255 || !names.insert(&obj.name) {
            return None;
        }
        let settings = light_settings::properties(file.get(obj.old)?, "cycles");
        if light_settings::number(settings, "use_motion_blur") == Some(0.)
            || light_settings::number(settings, "motion_steps").is_some_and(|v| v != 1.)
        {
            continue;
        }
        let poses: Vec<_> = frames
            .iter()
            .map(|(entities, _, _)| entities[&id(obj.old)].transform)
            .collect();
        let moving = poses.iter().any(|m| *m != poses[center]);
        if poses
            .iter()
            .any(|m| !matrix(*m).is_finite() || matrix(*m).determinant().abs() < 1e-8)
            || !poses
                .windows(2)
                .all(|p| motion_samples::certifies(&p[0], &p[1]))
        {
            continue;
        }
        let mut deform = Vec::new();
        let mut normals = Vec::new();
        if light_settings::number(settings, "use_deform_motion") != Some(0.)
            && obj
                .modifiers
                .iter()
                .filter(|m| m.show_render)
                .map(|m| m.kind.as_str())
                .eq(["ARMATURE"])
            && let Some(mesh) = frames[center].2.get(&obj.data)
            && let Some(base) = frames[center].1.get(&obj.old)
            && frames
                .iter()
                .any(|(_, skins, _)| skins.get(&obj.old) != Some(base))
        {
            let mut mesh = mesh.clone();
            mesh.normals.clear();
            mesh.custom_normals = None;
            for (_, skins, _) in &frames {
                let points = skins.get(&obj.old)?;
                if points.is_empty() || points.len() != mesh.positions.len() {
                    return None;
                }
                mesh.positions.clone_from(points);
                let shaded = geometry::lower(&mesh, vec![[1; 16]]).ok()?;
                if !shaded.corner_normals && shaded.normals.len() == points.len() {
                    normals.extend(shaded.normals);
                }
                deform.extend_from_slice(points);
            }
        }
        if !moving && deform.is_empty() {
            continue;
        }
        if count >= 4096 {
            return None;
        }
        count += 1;
        data.extend((obj.name.len() as u32).to_le_bytes());
        data.extend(obj.name.as_bytes());
        let has_normals = !normals.is_empty() && normals.len() == deform.len();
        data.push(
            u8::from(moving) | u8::from(!deform.is_empty()) << 1 | u8::from(has_normals) << 2,
        );
        data.push(1);
        data.extend(poses[center].into_iter().flat_map(geometry::color_bytes));
        if moving {
            data.extend(poses.into_iter().flatten().flat_map(geometry::color_bytes));
        }
        if !deform.is_empty() {
            data.extend(((deform.len() / offsets.len()) as u32).to_le_bytes());
            data.extend(deform.into_iter().flatten().flat_map(geometry::color_bytes));
            if has_normals {
                data.extend(
                    normals
                        .into_iter()
                        .flatten()
                        .flat_map(geometry::color_bytes),
                );
            }
        }
    }
    if count == 0 || data.len() > 32 << 20 {
        return None;
    }
    data[pos..pos + 4].copy_from_slice(&count.to_le_bytes());
    let hash = wire::slab_hash(13, 1, 1, data.len() as u64, &data);
    scene.assets.0.insert(hash[..16].try_into().unwrap(), data);
    Some(())
}
