//! Saved-frame shutter motion for transform and deformation animation.
//! The surface hook runs before BSG1 entities and meshes exist, so bind by a
//! bounded content-addressed BAMOT001 asset payload consumed by the worker.
use crate::blend_bridge::{
    animation, constraints, legacy, matrix, members, rigs, shapes, world_transform,
};
use anyhow::Result;
use ba_blend::{
    Blend,
    mesh::Mesh,
    scene::{Object, ObjectType},
};
use ba_scene_graph::{Entity, Id, Scene, wire};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
};

const MAGIC: &[u8; 8] = b"BAMOT001";
const MAX_RECORDS: usize = 4096;
const MAX_VERTICES: usize = 1 << 20;
const MAX_PAYLOAD: usize = 32 << 20;
const DEFORM_WORK: usize = 4_000_000;
const GEOMETRY: Id = [1; 16];

struct Record {
    name: String,
    center: [f32; 12],
    transform: Option<Vec<[f32; 12]>>,
    deform: Option<(u32, Vec<f32>)>,
    normals: Vec<f32>,
    stride: u8,
}

struct Frame {
    transforms: HashMap<u64, [f32; 12]>,
    deform: HashMap<u64, Vec<[f32; 3]>>,
}

fn temp_id(old: u64) -> Id {
    let mut id = [0; 16];
    id[..8].copy_from_slice(&old.to_le_bytes());
    id[8] = 0x42;
    id
}

fn finite(value: f32) -> bool {
    value.is_finite() && value.abs() <= 1e10
}

fn determinant(r0: &[f32; 12], r1: &[f32; 12], r2: &[f32; 12]) -> f64 {
    let [a, b, c, ..] = r0.map(f64::from);
    let [_, _, _, _, d, e, f, ..] = r1.map(f64::from);
    let [.., g, h, i, _] = r2.map(f64::from);
    a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
}

pub(super) fn certifies(a: &[f32; 12], b: &[f32; 12]) -> bool {
    let start = determinant(a, a, a);
    let end = determinant(b, b, b);
    let first = determinant(b, a, a) + determinant(a, b, a) + determinant(a, a, b);
    let second = determinant(a, b, b) + determinant(b, a, b) + determinant(b, b, a);
    let sign = if start < 0.0 { -1.0 } else { 1.0 };
    end * sign > 0.0 && first * sign >= 0.0 && second * sign >= 0.0
}

fn deform_positions(
    file: &Blend<'_>,
    object: &Object,
    frame: f32,
    skins: &HashMap<u64, Vec<[f32; 3]>>,
) -> Option<Vec<[f32; 3]>> {
    if object.ty != ObjectType::Mesh {
        return None;
    }
    let mut active = object.modifiers.iter().filter(|m| m.show_render);
    let first = active.next();
    if first.is_some_and(|m| m.kind == "ARMATURE") && active.next().is_none() {
        return skins.get(&object.old).cloned();
    }
    if first.is_some() {
        return None;
    }
    let value = file.get(object.data)?;
    if value.ty() != "Mesh" || value.ptr("key") == 0 {
        return None;
    }
    let mut mesh: Mesh = file.mesh(object.data).ok()?;
    legacy::restore(file, &mut mesh).ok()?;
    shapes::positions(file, &mesh, frame).ok()
}

fn sample_frame(
    file: &Blend<'_>,
    dir: &Path,
    membership: Option<&HashSet<u64>>,
    frame: f32,
    raw: &[Object],
    mut remaining: usize,
) -> Frame {
    let mut objects = raw.to_vec();
    let influences = animation::sample(file, &mut objects, frame);
    let rigs::Sample {
        skins,
        poses,
        linked,
    } = rigs::evaluate(file, dir, &objects, frame);
    let mut scene = Scene::default();
    for object in &objects {
        if membership.is_some_and(|set| !set.contains(&object.old)) {
            continue;
        }
        let id = temp_id(object.old);
        let mut entity = Entity::new(id);
        entity.transform = world_transform(object);
        if matrix(entity.transform).determinant() == 0. {
            entity.transform = ba_scene_graph::IDENTITY;
            for i in 0..3 {
                entity.transform[i * 4 + 3] = object.matrix_world[3][i];
            }
        }
        if object.ty == ObjectType::Mesh
            && (linked.contains_key(&object.data)
                || file
                    .get(object.data)
                    .is_some_and(|value| value.ty() == "Mesh"))
        {
            entity.geometry = GEOMETRY;
        }
        scene.entities.insert(id, entity);
    }
    constraints::apply(file, &mut scene, &poses, &influences, temp_id);
    let mut transforms = HashMap::new();
    let mut deform = HashMap::new();
    for object in &objects {
        if membership.is_some_and(|set| !set.contains(&object.old)) {
            continue;
        }
        if let Some(entity) = scene.entities.get(&temp_id(object.old)) {
            transforms.insert(object.old, entity.transform);
        }
        if remaining == 0 {
            continue;
        }
        let count = skins.get(&object.old).map_or_else(
            || {
                file.get(object.data).map_or(0, |v| {
                    v.int("verts_num").max(v.int("totvert")).max(0) as usize
                })
            },
            Vec::len,
        );
        if count > remaining {
            continue;
        }
        if let Some(positions) = deform_positions(file, object, frame, &skins)
            && positions.len() <= remaining
        {
            remaining -= positions.len();
            deform.insert(object.old, positions);
        }
    }
    Frame { transforms, deform }
}

fn put_f32(out: &mut Vec<u8>, value: f32) {
    let bits = if value == 0. { 0 } else { value.to_bits() };
    out.extend_from_slice(&bits.to_le_bytes());
}

fn put_affine(out: &mut Vec<u8>, affine: &[f32; 12]) {
    for &value in affine {
        put_f32(out, value);
    }
}

pub(super) fn sample_offsets([open, close]: [f32; 2], steps: usize) -> Vec<f32> {
    let last = 1usize << steps.clamp(1, 3);
    (0..=last)
        .map(|i| {
            if i == 0 {
                open
            } else if i == last {
                close
            } else {
                open + (close - open) * (i as f32 / last as f32)
            }
        })
        .collect()
}

// Cycles otherwise derives off-center normals by averaging triangles.
// Blender recomputes angle-weighted normals from the original polygons.
fn normals(
    file: &Blend<'_>,
    object: &Object,
    positions: &[&Vec<[f32; 3]>],
    limit: usize,
) -> Option<Vec<f32>> {
    let mut mesh = file.mesh(object.data).ok()?;
    if mesh.positions.len() != positions.first()?.len()
        || mesh.positions.len() * positions.len() * 12 > limit
    {
        return None;
    }
    mesh.normals.clear();
    mesh.custom_normals = None;
    let mut values = Vec::new();
    for points in positions {
        mesh.positions.clone_from(points);
        let lowered = crate::blend_bridge::geometry::lower_deformed(&mesh, vec![GEOMETRY]).ok()?;
        if lowered.corner_normals || lowered.normals.len() != points.len() {
            return None;
        }
        values.extend(lowered.normals.into_iter().flatten());
    }
    Some(values)
}

pub(super) fn import(file: &Blend<'_>, scene: &mut Scene, dir: &Path) -> Result<()> {
    let [open, close] = scene.render.shutter;
    if !(open.is_finite() && close.is_finite())
        || open == close
        || !(open <= 0. && close >= 0.)
        || scene.assets.0.values().any(|data| data.starts_with(MAGIC))
        || file.actions().next().is_none()
    {
        return Ok(());
    }
    let [fps_num, fps_den] = scene.fps;
    if fps_num == 0 || fps_den == 0 {
        return Ok(());
    }
    let source = file
        .ids("GLOB")
        .next()
        .and_then(|value| value.follow("curscene"))
        .filter(|value| value.ty() == "Scene")
        .or_else(|| file.ids("SC").next());
    let membership = source.and_then(members);
    let subframe = source.map_or(0., |value| value.float("r.subframe"));
    let base_frame = scene.frame as f32 + subframe;
    let options: HashMap<_, _> = file
        .ids("OB")
        .filter_map(|o| {
            let group = super::light_settings::properties(o, "cycles")?;
            let get = |name| super::light_settings::number(Some(group), name);
            let steps = get("motion_steps").unwrap_or(1.) as usize;
            Some((
                o.old(),
                (
                    get("use_motion_blur") != Some(0.),
                    get("use_deform_motion") != Some(0.),
                    steps.clamp(1, 3),
                ),
            ))
        })
        .collect();
    let steps = options
        .values()
        .filter(|v| v.0)
        .map(|v| v.2)
        .max()
        .unwrap_or(1);
    let relative = sample_offsets([open, close], steps);
    let seconds_per_frame = fps_den as f32 / fps_num as f32;
    let times: Vec<f32> = relative
        .iter()
        .map(|value| value * seconds_per_frame)
        .collect();
    if !times.iter().all(|&value| finite(value))
        || times.windows(2).any(|pair| pair[0] >= pair[1])
        || !times.contains(&0.)
    {
        return Ok(());
    }
    let zero = times
        .iter()
        .position(|&value| value == 0.)
        .unwrap_or_default();
    let objects: Vec<Object> = file.objects().take(65537).collect();
    if objects.len() > 65536 {
        return Ok(());
    }
    let mut names = HashMap::<&str, usize>::new();
    for object in &objects {
        *names.entry(object.name.as_str()).or_default() += 1;
    }
    let cameras: HashSet<u64> = file.cameras().map(|camera| camera.old).collect();
    let frames: Vec<Frame> = relative
        .iter()
        .map(|value| {
            sample_frame(
                file,
                dir,
                membership.as_ref(),
                base_frame + value,
                &objects,
                MAX_PAYLOAD / 12 / relative.len(),
            )
        })
        .collect();
    let samples = times.len() as u32;
    let estimate = 16usize
        .saturating_add(4)
        .saturating_add(times.len().saturating_mul(4))
        .saturating_add(4);
    let mut size = estimate;
    let mut records = Vec::new();
    let mut work = DEFORM_WORK;
    for object in &objects {
        if object.name.is_empty()
            || object.name.len() > 255
            || names.get(object.name.as_str()) != Some(&1)
            || membership
                .as_ref()
                .is_some_and(|set| !set.contains(&object.old))
        {
            continue;
        }
        let (enabled, deform_enabled, object_steps) =
            options.get(&object.old).copied().unwrap_or((true, true, 1));
        if !enabled {
            continue;
        }
        let supported = match object.ty {
            ObjectType::Mesh
            | ObjectType::Curve
            | ObjectType::Surface
            | ObjectType::Font
            | ObjectType::Metaball
            | ObjectType::Curves
            | ObjectType::PointCloud => true,
            ObjectType::Camera => cameras.contains(&object.data),
            _ => false,
        };
        if !supported {
            continue;
        }
        let Some(&center) = frames[zero].transforms.get(&object.old) else {
            continue;
        };
        let stride = 1usize << (steps - object_steps);
        let samples = frames.iter().step_by(stride);
        let mut affines = Vec::with_capacity(samples.len());
        let mut valid = true;
        for frame in samples.clone() {
            let Some(&affine) = frame.transforms.get(&object.old) else {
                valid = false;
                break;
            };
            if !affine.iter().all(|&value| finite(value)) {
                valid = false;
                break;
            }
            affines.push(affine);
        }
        if !valid {
            continue;
        }
        let moving = affines.iter().any(|affine| affine != &center);
        let transform = if moving {
            let certified = affines.windows(2).all(|pair| certifies(&pair[0], &pair[1]));
            if certified
                && affines
                    .iter()
                    .all(|affine| determinant(affine, affine, affine) != 0.)
            {
                Some(affines)
            } else {
                None
            }
        } else {
            None
        };
        let mut deform = None;
        let mut shading = Vec::new();
        if deform_enabled
            && let Some(center_positions) = frames[zero].deform.get(&object.old)
            && !center_positions.is_empty()
            && center_positions.len() <= MAX_VERTICES
        {
            let mut samples_positions = Vec::with_capacity(samples.len());
            let mut differs = false;
            let mut all_valid = true;
            for frame in samples.clone() {
                let Some(positions) = frame.deform.get(&object.old) else {
                    all_valid = false;
                    break;
                };
                if positions.len() != center_positions.len()
                    || positions.iter().flatten().any(|&value| !finite(value))
                {
                    all_valid = false;
                    break;
                }
                differs |= positions != center_positions;
                samples_positions.push(positions);
            }
            if all_valid && differs {
                let vertices = center_positions.len();
                let extra = (samples.len() - 1).saturating_mul(vertices);
                let bytes = samples.len().saturating_mul(vertices).saturating_mul(12);
                if extra <= work && size.saturating_add(bytes) <= MAX_PAYLOAD {
                    work -= extra;
                    let mut flat = Vec::with_capacity(samples.len() * vertices * 3);
                    shading = normals(file, object, &samples_positions, MAX_PAYLOAD - size - bytes)
                        .unwrap_or_default();
                    size += 4 * shading.len();
                    for positions in samples_positions {
                        for point in positions {
                            flat.extend_from_slice(point);
                        }
                    }
                    deform = Some((vertices as u32, flat));
                    size = size.saturating_add(bytes);
                }
            }
        }
        if transform.is_none() && deform.is_none() {
            continue;
        }
        if records.len() >= MAX_RECORDS {
            return Ok(());
        }
        let record_bytes = 4usize
            .saturating_add(object.name.len())
            .saturating_add(1)
            .saturating_add(48)
            .saturating_add(if transform.is_some() {
                times.len().saturating_mul(48)
            } else {
                0
            })
            .saturating_add(if deform.is_some() { 4 } else { 0 });
        if size.saturating_add(record_bytes) > MAX_PAYLOAD {
            return Ok(());
        }
        size = size.saturating_add(record_bytes);
        records.push(Record {
            name: object.name.clone(),
            normals: shading,
            stride: stride as u8,
            center,
            transform,
            deform,
        });
    }
    if records.is_empty() {
        return Ok(());
    }
    let mut payload = Vec::with_capacity(size);
    payload.extend_from_slice(MAGIC);
    payload.extend_from_slice(&scene.frame.to_le_bytes());
    put_f32(&mut payload, subframe);
    payload.extend_from_slice(&samples.to_le_bytes());
    for &time in &times {
        put_f32(&mut payload, time);
    }
    payload.extend_from_slice(&(records.len() as u32).to_le_bytes());
    for record in records {
        payload.extend_from_slice(&(record.name.len() as u32).to_le_bytes());
        payload.extend_from_slice(record.name.as_bytes());
        let flags = u8::from(record.transform.is_some()) | (u8::from(record.deform.is_some()) << 1);
        payload.push(flags | (u8::from(!record.normals.is_empty()) << 2));
        payload.push(record.stride);
        put_affine(&mut payload, &record.center);
        if let Some(affines) = record.transform {
            for affine in affines {
                put_affine(&mut payload, &affine);
            }
        }
        if let Some((vertices, positions)) = record.deform {
            payload.extend_from_slice(&vertices.to_le_bytes());
            for value in positions.into_iter().chain(record.normals) {
                put_f32(&mut payload, value);
            }
        }
    }
    if payload.len() > MAX_PAYLOAD {
        return Ok(());
    }
    let hash = wire::slab_hash(13, 1, 1, payload.len() as u64, &payload);
    let id: Id = hash[..16].try_into().unwrap();
    scene.assets.0.insert(id, payload);
    Ok(())
}
