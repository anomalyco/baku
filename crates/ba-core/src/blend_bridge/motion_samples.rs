//! Saved-frame shutter motion for transform and deformation animation.
//! The surface hook runs before BSG1 entities and meshes exist, so bind by a
//! content-addressed BAMOT001 asset payload consumed by the worker.
use crate::blend_bridge::{animation, constraints, matrix, members, rigs, shapes, world_transform};
use crate::dom::frame_data::{self, DeformSample};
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

// Cycles Object::MAX_MOTION_STEPS is 129 (2^7 intervals + the endpoint).
const MOTION_EXPONENT: usize = 7;
const MAGIC: &[u8; 8] = b"BAMOT001";
const GEOMETRY: Id = [1; 16];

struct Record {
    name: String,
    center: [f32; 12],
    transform: Option<Vec<[f32; 12]>>,
    deform: Option<(u32, Vec<f32>)>,
    normals: Vec<f32>,
    // Triangle corners per step, or zero for one normal per vertex.
    corners: u32,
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
    value.is_finite()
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
    computed: &DeformSample,
) -> Option<Vec<[f32; 3]>> {
    if object.ty != ObjectType::Mesh {
        return None;
    }
    if let Some(points) = computed.get(&object.old) {
        if object.modifiers.iter().all(|m| !m.show_render) {
            return Some(points.as_ref().clone());
        }
        // The worker refits the evaluated surface, so carry the moved cage
        // through the same stack the still frame used.
        let mut mesh: Mesh = file.mesh(object.data).ok()?;
        if mesh.positions.len() != points.len() {
            return None;
        }
        mesh.positions.clone_from(points);
        mesh.normals.clear();
        mesh.custom_normals = None;
        let slots = vec![GEOMETRY; object.material_slots.len().max(1)];
        let mut budget = usize::MAX;
        let lowered = crate::blend_bridge::eval::lower(
            file,
            &mut mesh,
            object,
            &slots,
            None,
            &mut budget,
        )
        .ok()?;
        return Some(lowered.positions);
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
    let mesh: Mesh = file.mesh(object.data).ok()?;
    shapes::positions(file, &mesh, frame).ok()
}

fn sample_frame(
    file: &Blend<'_>,
    dir: &Path,
    membership: Option<&HashSet<u64>>,
    frame: f32,
    raw: &[Object],
    computed: &DeformSample,
) -> Result<Frame> {
    let mut objects = raw.to_vec();
    let influences = animation::sample(file, &mut objects, frame);
    let rigs::Sample {
        skins,
        poses,
        linked,
        ..
    } = rigs::evaluate_pose(file, dir, &objects, frame);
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
        if let Some(positions) = deform_positions(file, object, frame, &skins, computed) {
            deform.insert(object.old, positions);
        }
    }
    Ok(Frame { transforms, deform })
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
    let last = 1usize << steps.clamp(1, MOTION_EXPONENT);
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
// Without a moving corner stream Cycles also discards the static corner
// normals of a flat or split mesh and shades it as one smooth surface.
pub(in crate::blend_bridge) fn normals(
    file: &Blend<'_>,
    object: &Object,
    positions: &[&Vec<[f32; 3]>],
    center: usize,
    limit: usize,
) -> Option<(u32, Vec<f32>)> {
    let mesh = file.mesh(object.data).ok()?;
    normals_for_mesh(mesh, positions, center, limit, false)
}

fn normals_for_mesh(
    mut mesh: Mesh,
    positions: &[&Vec<[f32; 3]>],
    center: usize,
    limit: usize,
    preserve_custom: bool,
) -> Option<(u32, Vec<f32>)> {
    if mesh.positions.len() != positions.first()?.len()
        || mesh
            .positions
            .len()
            .checked_mul(positions.len())?
            .checked_mul(12)?
            > limit
    {
        return None;
    }
    if preserve_custom && mesh.custom_normals.is_some() {
        let reference = crate::blend_bridge::geometry::lower(&mesh, vec![GEOMETRY]).ok()?;
        let expected = if reference.corner_normals {
            reference.indices.len().checked_mul(3)?
        } else {
            positions[center].len()
        };
        if reference.normals.len() != expected
            || expected.checked_mul(positions.len())?.checked_mul(12)? > limit
        {
            return None;
        }
        let mut values = Vec::new();
        values
            .try_reserve_exact(expected.checked_mul(positions.len())?.checked_mul(3)?)
            .ok()?;
        for _ in 0..positions.len() {
            values.extend(reference.normals.iter().flatten().copied());
        }
        let corners = if reference.corner_normals {
            u32::try_from(expected).ok()?
        } else {
            0
        };
        return Some((corners, values));
    }
    mesh.normals.clear();
    mesh.custom_normals = None;
    let offsets = mesh.face_offsets.clone();
    let corner_verts = mesh.corner_verts.clone();
    let mut lower = |points: &Vec<[f32; 3]>| {
        mesh.positions.clone_from(points);
        crate::blend_bridge::geometry::lower(&mesh, vec![GEOMETRY]).ok()
    };
    // The worker's static triangles come from the center sample.
    let reference = lower(positions.get(center)?)?;
    let corner = reference.corner_normals;
    let expected = if corner {
        reference.indices.len().checked_mul(3)?
    } else {
        positions[center].len()
    };
    if reference.normals.len() != expected
        || expected.checked_mul(positions.len())?.checked_mul(12)? > limit
    {
        return None;
    }
    // Lowering validated the polygon spans. For a corner stream, each
    // entry is a polygon's triangle count and whether one vertex appears
    // at several corners. A vertex is stamped with the polygon last seen.
    let vertices = if corner { positions[center].len() } else { 0 };
    let mut stamp = vec![0usize; vertices];
    let mut first = vec![[0f32; 3]; vertices];
    let mut faces: Vec<(usize, bool)> = Vec::new();
    if corner {
        for (index, pair) in offsets.windows(2).enumerate() {
            let face = corner_verts.get(pair[0] as usize..pair[1] as usize)?;
            let mut repeated = false;
            for &vertex in face {
                let slot = stamp.get_mut(usize::try_from(vertex).ok()?)?;
                repeated |= *slot == index + 1;
                *slot = index + 1;
            }
            faces.push((face.len().checked_sub(2)?, repeated));
        }
    }
    let mut generation = faces.len();
    let mut values = Vec::new();
    values
        .try_reserve_exact(expected.checked_mul(positions.len())?.checked_mul(3)?)
        .ok()?;
    for points in positions {
        let lowered = lower(points)?;
        if lowered.corner_normals != corner
            || lowered.normals.len() != expected
            || lowered.indices.len() != reference.indices.len()
        {
            return None;
        }
        if !corner || lowered.indices == reference.indices {
            values.extend(lowered.normals.into_iter().flatten());
            continue;
        }
        // A corner stream is indexed by triangle, and a deforming quad may
        // change its diagonal. A loop normal belongs to the polygon corner,
        // so look it up by vertex inside the same polygon's triangles.
        let mut start = 0;
        for &(count, repeated) in &faces {
            let end = start + count;
            if lowered.indices.get(start..end)? == reference.indices.get(start..end)? {
                let same = lowered.normals.get(3 * start..3 * end)?;
                values.extend(same.iter().flatten());
                start = end;
                continue;
            }
            // Two corners on one vertex cannot be told apart by vertex.
            if repeated {
                return None;
            }
            // The first corner that carries each vertex in this polygon.
            generation += 1;
            for t in start..end {
                for (k, &vertex) in lowered.indices[t].iter().enumerate() {
                    let slot = stamp.get_mut(vertex as usize)?;
                    if *slot != generation {
                        *slot = generation;
                        first[vertex as usize] = lowered.normals[3 * t + k];
                    }
                }
            }
            for tri in reference.indices.get(start..end)? {
                for &vertex in tri {
                    if *stamp.get(vertex as usize)? != generation {
                        return None;
                    }
                    values.extend(first[vertex as usize]);
                }
            }
            start = end;
        }
    }
    let corners = if corner {
        u32::try_from(expected).ok()?
    } else {
        0
    };
    Some((corners, values))
}
fn is_solo_seq_cache(object: &Object) -> bool {
    if object.ty != ObjectType::Mesh {
        return false;
    }
    let mut active = object
        .modifiers
        .iter()
        .filter(|m| m.show_render && !crate::blend_bridge::eval::skip_in_stack(&m.kind));
    active
        .next()
        .is_some_and(|m| m.kind == "MESH_SEQUENCE_CACHE")
        && active.next().is_none()
}

fn integrate_velocity_steps(
    center: &[[f32; 3]],
    velocities: &[[f32; 3]],
    step_times_sec: &[f32],
) -> Option<Vec<Vec<[f32; 3]>>> {
    if center.is_empty() || velocities.len() != center.len() {
        return None;
    }
    if !velocities
        .iter()
        .flatten()
        .any(|&v| v.is_finite() && v != 0.0)
    {
        return None;
    }
    let mut out = Vec::with_capacity(step_times_sec.len());
    for &dt in step_times_sec {
        if dt == 0.0 {
            out.push(center.to_vec());
            continue;
        }
        let mut pts = Vec::new();
        pts.try_reserve_exact(center.len()).ok()?;
        for (p, v) in center.iter().zip(velocities) {
            let q = [p[0] + v[0] * dt, p[1] + v[1] * dt, p[2] + v[2] * dt];
            if !q.iter().all(|&c| finite(c)) {
                return None;
            }
            pts.push(q);
        }
        out.push(pts);
    }
    Some(out)
}

struct PackedDeform {
    vertices: u32,
    positions: Vec<f32>,
    corners: u32,
    normals: Vec<f32>,
}

fn seq_cache_deform(
    file: &Blend<'_>,
    dir: &Path,
    object: &Object,
    base_frame: f32,
    step_rel_frames: &[f32],
    step_times_sec: &[f32],
    center_idx: usize,
) -> Result<Option<PackedDeform>> {
    use crate::blend_bridge::eval::cache_geometry::{SeqCacheOutcome, stage_sequence_cache_for_object};
    let Some(center_out) =
        stage_sequence_cache_for_object(file, dir, object, f64::from(base_frame))
    else {
        return Ok(None);
    };
    let pack = |steps: &[Vec<[f32; 3]>], corners: u32, shading: Vec<f32>| -> Result<PackedDeform> {
        let vertices = steps[0].len();
        let mut flat = Vec::new();
        flat.try_reserve_exact(
            steps
                .len()
                .checked_mul(vertices)
                .and_then(|n| n.checked_mul(3))
                .ok_or_else(|| anyhow::anyhow!("motion vertex count overflow"))?,
        )?;
        for pts in steps {
            for p in pts {
                flat.extend_from_slice(p);
            }
        }
        Ok(PackedDeform {
            vertices: u32::try_from(vertices)?,
            positions: flat,
            corners,
            normals: shading,
        })
    };

    match center_out {
        SeqCacheOutcome::FullMesh(staged) => {
            if staged.mesh.positions.is_empty() {
                return Ok(None);
            }
            let mut sampled: Option<Vec<Vec<[f32; 3]>>> = None;
            let mut used_velocity = false;
            if !staged.topology_varying {
                let mut steps = Vec::with_capacity(step_rel_frames.len());
                let mut all_same_topo = true;
                let mut differs = false;
                for (i, &rel) in step_rel_frames.iter().enumerate() {
                    if i == center_idx {
                        steps.push(staged.mesh.positions.clone());
                        continue;
                    }
                    match stage_sequence_cache_for_object(
                        file,
                        dir,
                        object,
                        f64::from(base_frame + rel),
                    ) {
                        Some(SeqCacheOutcome::FullMesh(other))
                            if other.mesh.positions.len() == staged.mesh.positions.len()
                                && other.mesh.face_offsets == staged.mesh.face_offsets
                                && other.mesh.corner_verts == staged.mesh.corner_verts
                                && other.mesh.positions.iter().flatten().all(|&c| finite(c)) =>
                        {
                            differs |= other.mesh.positions != staged.mesh.positions;
                            steps.push(other.mesh.positions);
                        }
                        _ => {
                            all_same_topo = false;
                            break;
                        }
                    }
                }
                if all_same_topo && differs {
                    sampled = Some(steps);
                }
            }
            if sampled.is_none()
                && let Some(vels) = staged.velocities.as_deref()
                && let Some(steps) =
                    integrate_velocity_steps(&staged.mesh.positions, vels, step_times_sec)
            {
                sampled = Some(steps);
                used_velocity = true;
            }
            let Some(steps) = sampled else {
                return Ok(None);
            };
            let refs: Vec<&Vec<[f32; 3]>> = steps.iter().collect();
            let (corners, shading) = normals_for_mesh(
                staged.mesh,
                &refs,
                center_idx,
                usize::MAX,
                used_velocity,
            )
            .unwrap_or_default();
            Ok(Some(pack(&steps, corners, shading)?))
        }
        SeqCacheOutcome::Positions(center_pts) => {
            if center_pts.is_empty() {
                return Ok(None);
            }
            let mut steps = Vec::with_capacity(step_rel_frames.len());
            let mut differs = false;
            for (i, &rel) in step_rel_frames.iter().enumerate() {
                if i == center_idx {
                    steps.push(center_pts.clone());
                    continue;
                }
                match stage_sequence_cache_for_object(
                    file,
                    dir,
                    object,
                    f64::from(base_frame + rel),
                ) {
                    Some(SeqCacheOutcome::Positions(pts))
                        if pts.len() == center_pts.len()
                            && pts.iter().flatten().all(|&c| finite(c)) =>
                    {
                        differs |= pts != center_pts;
                        steps.push(pts);
                    }
                    _ => return Ok(None),
                }
            }
            if !differs {
                return Ok(None);
            }
            let refs: Vec<&Vec<[f32; 3]>> = steps.iter().collect();
            let (corners, shading) =
                normals(file, object, &refs, center_idx, usize::MAX).unwrap_or_default();
            Ok(Some(pack(&steps, corners, shading)?))
        }
        SeqCacheOutcome::Warn(_) | SeqCacheOutcome::Disabled => Ok(None),
    }
}

pub(super) fn import(file: &Blend<'_>, scene: &mut Scene, dir: &Path) -> Result<()> {
    let [open, close] = scene.render.shutter;
    if !(open.is_finite() && close.is_finite())
        || open == close
        || !(open <= 0. && close >= 0.)
        || scene.assets.0.values().any(|data| data.starts_with(MAGIC))
    {
        return Ok(());
    }
    if file.actions().next().is_none()
        && !frame_data::has_bindings(file)
        && !file.objects().any(|o| is_solo_seq_cache(&o))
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
                    steps.clamp(1, MOTION_EXPONENT),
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
    let objects: Vec<Object> = file.objects().collect();
    let mut names = HashMap::<&str, usize>::new();
    for object in &objects {
        *names.entry(object.name.as_str()).or_default() += 1;
    }
    let cameras: HashSet<u64> = file.cameras().map(|camera| camera.old).collect();
    let moments: Vec<f32> = relative.iter().map(|value| base_frame + value).collect();
    let computed = frame_data::sample(file, &moments)?;
    let frames: Vec<Frame> = (moments.into_iter().zip(computed))
        .map(|(at, computed)| sample_frame(file, dir, membership.as_ref(), at, &objects, &computed))
        .collect::<Result<_>>()?;
    let samples = times.len() as u32;
    let mut records = Vec::new();
    for object in &objects {
        if object.name.is_empty()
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
        let mut corners = 0;
        if deform_enabled
            && let Some(center_positions) = frames[zero].deform.get(&object.old)
            && !center_positions.is_empty()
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
                let mut flat = Vec::new();
                flat.try_reserve_exact(
                    samples
                        .len()
                        .checked_mul(vertices)
                        .and_then(|n| n.checked_mul(3))
                        .ok_or_else(|| anyhow::anyhow!("motion vertex count overflow"))?,
                )?;
                (corners, shading) =
                    normals(file, object, &samples_positions, zero / stride, usize::MAX)
                        .unwrap_or_default();
                for positions in samples_positions {
                    for point in positions {
                        flat.extend_from_slice(point);
                    }
                }
                deform = Some((u32::try_from(vertices)?, flat));
            }
        } else if deform_enabled && is_solo_seq_cache(object) {
            let step_rel: Vec<f32> = relative.iter().copied().step_by(stride).collect();
            let step_times: Vec<f32> = times.iter().copied().step_by(stride).collect();
            if let Some(packed) = seq_cache_deform(
                file,
                dir,
                object,
                base_frame,
                &step_rel,
                &step_times,
                zero / stride,
            )? {
                deform = Some((packed.vertices, packed.positions));
                corners = packed.corners;
                shading = packed.normals;
            }
        }
        if transform.is_none() && deform.is_none() {
            continue;
        }
        records.push(Record {
            name: object.name.clone(),
            normals: shading,
            corners,
            stride: stride as u8,
            center,
            transform,
            deform,
        });
    }
    if records.is_empty() {
        return Ok(());
    }
    let mut payload = Vec::new();
    payload.extend_from_slice(MAGIC);
    payload.extend_from_slice(&scene.frame.to_le_bytes());
    put_f32(&mut payload, subframe);
    payload.extend_from_slice(&samples.to_le_bytes());
    for &time in &times {
        put_f32(&mut payload, time);
    }
    payload.extend_from_slice(&u32::try_from(records.len())?.to_le_bytes());
    for record in records {
        payload.extend_from_slice(&u32::try_from(record.name.len())?.to_le_bytes());
        payload.extend_from_slice(record.name.as_bytes());
        let flags = u8::from(record.transform.is_some()) | (u8::from(record.deform.is_some()) << 1);
        payload.push(
            flags
                | (u8::from(!record.normals.is_empty()) << 2)
                | (u8::from(record.corners != 0) << 3),
        );
        payload.push(record.stride);
        put_affine(&mut payload, &record.center);
        if let Some(affines) = record.transform {
            for affine in affines {
                put_affine(&mut payload, &affine);
            }
        }
        if let Some((vertices, positions)) = record.deform {
            payload.extend_from_slice(&vertices.to_le_bytes());
            for value in positions {
                put_f32(&mut payload, value);
            }
            if record.corners != 0 {
                payload.extend_from_slice(&record.corners.to_le_bytes());
            }
            for value in record.normals {
                put_f32(&mut payload, value);
            }
        }
    }
    let hash = wire::slab_hash(13, 1, 1, payload.len() as u64, &payload);
    let id: Id = hash[..16].try_into().unwrap();
    scene.assets.0.insert(id, payload);
    Ok(())
}
