//! Scene access shared by the native bake and physics handlers: object lookup, evaluated
//! transforms and meshes, frame sampling and the transform key writer.

use super::xform::{self, M4};
use ba_core::dom::{Handle, Kind, NativeEngine, ShimError, eval::EvaluatedMesh};
use ba_protocol::{CommandError, ErrorCode};
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub(crate) type Result<T> = std::result::Result<T, CommandError>;

/// An engine error as a command error that says what the handler was doing.
pub(crate) fn shim(what: &str, error: ShimError) -> CommandError {
    let code = error.protocol_code();
    CommandError::new(code, format!("{what}: {error}"))
}

pub(crate) fn internal(message: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::InternalError, message)
}

/// The object named `name`, or NOT_FOUND with the usual hint.
pub(crate) fn object(engine: &NativeEngine, name: &str) -> Result<Handle> {
    engine.find(Kind::Object, name).map_err(|_| {
        CommandError::new(ErrorCode::NotFound, format!("Object '{name}' not found"))
            .with_hint("Run scene.inspect to list object names.")
    })
}

pub(crate) fn name(engine: &NativeEngine, handle: Handle) -> Result<String> {
    Ok(engine
        .value(handle)
        .map_err(|error| shim("reading a name", error))?
        .id_name()
        .to_owned())
}

/// Blender's object type name (MESH, EMPTY, CURVES, ...).
pub(crate) fn object_type(engine: &NativeEngine, object: Handle) -> Result<String> {
    let value = engine
        .get_json(object, "type")
        .map_err(|error| shim("reading an object type", error))?;
    Ok(value.as_str().unwrap_or_default().to_owned())
}

fn collect_objects(
    engine: &NativeEngine,
    collection: Handle,
    seen: &mut Vec<u64>,
    out: &mut Vec<Handle>,
    depth: usize,
) -> std::result::Result<(), ShimError> {
    if depth > 64 || seen.contains(&collection.old()) {
        return Ok(());
    }
    seen.push(collection.old());
    for object in engine.collection_items(collection, "objects")? {
        if !out.contains(&object) {
            out.push(object);
        }
    }
    for child in engine.collection_items(collection, "children")? {
        collect_objects(engine, child, seen, out, depth + 1)?;
    }
    Ok(())
}

/// Every object linked into the active scene, in collection order, with its name.
pub(crate) fn scene_objects(engine: &NativeEngine) -> Result<Vec<(String, Handle)>> {
    let walk = || -> std::result::Result<Vec<Handle>, ShimError> {
        let scene = engine.active_scene()?;
        let master = engine
            .ptr(scene, "master_collection")?
            .ok_or_else(|| ShimError::missing("active scene has no master collection"))?;
        let mut out = Vec::new();
        collect_objects(engine, master, &mut Vec::new(), &mut out, 0)?;
        Ok(out)
    };
    let handles = walk().map_err(|error| shim("listing scene objects", error))?;
    handles
        .into_iter()
        .map(|handle| Ok((name(engine, handle)?, handle)))
        .collect()
}

fn matrix_from_columns(flat: &[f64]) -> Option<M4> {
    if flat.len() != 16 || flat.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let mut out = [[0.0; 4]; 4];
    for (r, row) in out.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = flat[c * 4 + r];
        }
    }
    Some(out)
}

/// The evaluated world matrix of `object` at the current frame, row-major.
pub(crate) fn world_matrix(engine: &NativeEngine, object: Handle) -> Result<M4> {
    let value = engine
        .get_json(object, "matrix_world")
        .map_err(|error| shim("reading a world matrix", error))?;
    let flat: Vec<f64> = value
        .as_array()
        .map(|items| items.iter().filter_map(Value::as_f64).collect())
        .unwrap_or_default();
    matrix_from_columns(&flat).ok_or_else(|| internal("The engine returned a malformed matrix"))
}

pub(crate) fn parent(engine: &NativeEngine, object: Handle) -> Result<Option<Handle>> {
    engine
        .ptr(object, "parent")
        .map_err(|error| shim("reading an object's parent", error))
}

/// `Object.parentinv` as a row-major matrix; identity when it was never set.
pub(crate) fn parent_inverse(engine: &NativeEngine, object: Handle) -> Result<M4> {
    let value = engine
        .value(object)
        .map_err(|error| shim("reading a parent inverse", error))?;
    let flat = value.floats::<16>("parentinv").map(f64::from);
    if flat == [0.0; 16] {
        return Ok(xform::identity4());
    }
    matrix_from_columns(&flat).ok_or_else(|| internal("An object has a non-finite parent inverse"))
}

pub(crate) fn rotation_mode(engine: &NativeEngine, object: Handle) -> String {
    engine
        .get_json(object, "rotation_mode")
        .ok()
        .and_then(|value| value.as_str().map(str::to_owned))
        .unwrap_or_else(|| "XYZ".into())
}

/// The active scene's frame range, 1..250 when the document has no scene settings.
pub(crate) fn frame_range(engine: &NativeEngine) -> (i64, i64) {
    let read = |key: &str, default: i64| {
        engine
            .active_scene()
            .and_then(|scene| engine.get_json(scene, key))
            .ok()
            .and_then(|value| value.as_i64())
            .unwrap_or(default)
    };
    (read("frame_start", 1), read("frame_end", 250))
}

/// Frames per second of the active scene (fps / fps_base), 24 when unset.
pub(crate) fn fps(engine: &NativeEngine) -> f64 {
    let Ok(scene) = engine.active_scene().and_then(|scene| engine.value(scene)) else {
        return 24.0;
    };
    let rate = scene.int("r.frs_sec") as f64;
    let base = f64::from(scene.float("r.frs_sec_base"));
    if rate > 0.0 && base.is_finite() && base > 0.0 {
        rate / base
    } else {
        24.0
    }
}

/// Scene gravity in m/s²: zero when the scene turns gravity off.
pub(crate) fn gravity(engine: &NativeEngine) -> [f32; 3] {
    let Ok(scene) = engine.active_scene().and_then(|scene| engine.value(scene)) else {
        return [0.0, 0.0, -9.81];
    };
    if scene.field("physics_settings").is_none() {
        return [0.0, 0.0, -9.81];
    }
    if scene.int("physics_settings.flag") & 1 == 0 {
        return [0.0; 3];
    }
    let gravity = scene.floats::<3>("physics_settings.gravity");
    if gravity.iter().all(|value| value.is_finite()) {
        gravity
    } else {
        [0.0, 0.0, -9.81]
    }
}

/// One modifier of an object's stack.
#[derive(Clone, Debug)]
pub(crate) struct ModifierRef {
    pub handle: Handle,
    pub kind: &'static str,
    pub name: String,
    pub show_viewport: bool,
    pub show_render: bool,
}

pub(crate) fn modifiers(engine: &NativeEngine, object: Handle) -> Result<Vec<ModifierRef>> {
    let read = || -> std::result::Result<Vec<ModifierRef>, ShimError> {
        engine
            .modifiers(object)?
            .into_iter()
            .map(|handle| {
                let value = engine.value(handle)?;
                let base = value.field("modifier").unwrap_or(value);
                let mode = base.int("mode");
                Ok(ModifierRef {
                    handle,
                    kind: engine.modifier_kind(handle)?,
                    name: base.string("name").to_owned(),
                    show_viewport: mode & 1 != 0,
                    show_render: mode & 2 != 0,
                })
            })
            .collect()
    };
    read().map_err(|error| shim("reading a modifier stack", error))
}

/// Run `sample` with the scene at each of `frames`, then put the document back exactly as it
/// was, including the frame it was on.
pub(crate) fn at_frames<T>(
    engine: &mut NativeEngine,
    frames: &[i64],
    mut sample: impl FnMut(&NativeEngine, i64) -> Result<T>,
) -> Result<Vec<T>> {
    let checkpoint = engine.checkpoint();
    let mut out = Vec::with_capacity(frames.len());
    let mut failure = None;
    for &frame in frames {
        let step = i32::try_from(frame)
            .map_err(|_| {
                super::invalid(
                    format!("Frame {frame} is out of range"),
                    "Use a frame within the scene limits.",
                )
            })
            .and_then(|frame| {
                engine
                    .frame_set(frame)
                    .map_err(|error| shim("seeking the scene", error))
            })
            .and_then(|()| sample(engine, frame));
        match step {
            Ok(value) => out.push(value),
            Err(error) => {
                failure = Some(error);
                break;
            }
        }
    }
    engine
        .restore(&checkpoint)
        .map_err(|error| shim("restoring the scene frame", error))?;
    match failure {
        Some(error) => Err(error),
        None => Ok(out),
    }
}

/// Evaluated world matrices by object name, for one frame.
pub(crate) type FrameMatrices = BTreeMap<String, M4>;

/// Evaluated world matrices of `objects` at each frame, in frame order.
pub(crate) fn world_matrices(
    engine: &mut NativeEngine,
    objects: &[String],
    frames: &[i64],
) -> Result<Vec<FrameMatrices>> {
    at_frames(engine, frames, |engine, _| {
        let mut matrices = FrameMatrices::new();
        for name in objects {
            matrices.insert(name.clone(), world_matrix(engine, object(engine, name)?)?);
        }
        Ok(matrices)
    })
}

/// The evaluated mesh of the object named `name` at the current frame, in object space.
pub(crate) fn evaluated_mesh(engine: &NativeEngine, name: &str) -> Result<EvaluatedMesh> {
    let handle = object(engine, name)?;
    let kind = object_type(engine, handle)?;
    if kind != "MESH" {
        return Err(super::state(
            format!("Object '{name}' is a {kind} object, not a mesh"),
            "Pass a mesh object.",
        ));
    }
    engine
        .evaluated_mesh_named(name)
        .map_err(|error| shim(&format!("evaluating mesh '{name}'"), error))
}

/// Create the mesh object `name`, or replace its geometry, from triangles.
#[cfg(test)]
pub(crate) fn upload_triangles(
    engine: &mut NativeEngine,
    name: &str,
    positions: &[[f32; 3]],
    triangles: &[[u32; 3]],
    smooth: bool,
) -> Result<Handle> {
    let corners: Vec<i32> = triangles
        .iter()
        .flatten()
        .map(|&index| i32::try_from(index))
        .collect::<std::result::Result<_, _>>()
        .map_err(|_| internal("A mesh index does not fit a signed 32-bit corner"))?;
    engine
        .mesh_upload(
            name,
            positions.as_flattened(),
            &corners,
            &vec![3; triangles.len()],
            smooth,
        )
        .map_err(|error| shim(&format!("uploading mesh '{name}'"), error))?;
    object(engine, name)
}

/// The collection named `name`, linked under the scene's master collection: created when
/// missing, linked when it exists but the active scene does not reach it.
pub(crate) fn ensure_collection(engine: &mut NativeEngine, name: &str) -> Result<Handle> {
    let build = |engine: &mut NativeEngine| -> std::result::Result<Handle, ShimError> {
        let scene = engine.active_scene()?;
        let master = engine
            .ptr(scene, "master_collection")?
            .ok_or_else(|| ShimError::missing("active scene has no master collection"))?;
        let collection = match engine.find(Kind::Collection, name) {
            Ok(found) => {
                if scene_collections(engine)?.contains(&found) {
                    return Ok(found);
                }
                found
            }
            Err(_) => engine.create(Kind::Collection, name)?,
        };
        engine.link_child(master, collection)?;
        engine.find(Kind::Collection, name)
    };
    build(engine).map_err(|error| shim(&format!("creating collection '{name}'"), error))
}

/// The collections of the active scene: its master collection first, then every collection
/// below it.
pub(crate) fn scene_collections(
    engine: &NativeEngine,
) -> std::result::Result<Vec<Handle>, ShimError> {
    fn walk(
        engine: &NativeEngine,
        collection: Handle,
        out: &mut Vec<Handle>,
        depth: usize,
    ) -> std::result::Result<(), ShimError> {
        if depth > 64 || out.contains(&collection) {
            return Ok(());
        }
        out.push(collection);
        for child in engine.collection_items(collection, "children")? {
            walk(engine, child, out, depth + 1)?;
        }
        Ok(())
    }
    let scene = engine.active_scene()?;
    let master = engine
        .ptr(scene, "master_collection")?
        .ok_or_else(|| ShimError::missing("active scene has no master collection"))?;
    let mut out = Vec::new();
    walk(engine, master, &mut out, 0)?;
    Ok(out)
}

/// Link `object` into `collection` only, removing it from the scene's master collection.
pub(crate) fn move_to_collection(
    engine: &mut NativeEngine,
    object_name: &str,
    collection_name: &str,
) -> Result<()> {
    let run = |engine: &mut NativeEngine| -> std::result::Result<(), ShimError> {
        let collection = engine.find(Kind::Collection, collection_name)?;
        let handle = engine.find(Kind::Object, object_name)?;
        if !engine
            .collection_items(collection, "objects")?
            .contains(&handle)
        {
            engine.link_object(collection, handle)?;
        }
        let scene = engine.active_scene()?;
        let master = engine
            .ptr(scene, "master_collection")?
            .ok_or_else(|| ShimError::missing("active scene has no master collection"))?;
        let handle = engine.find(Kind::Object, object_name)?;
        if master != engine.find(Kind::Collection, collection_name)?
            && engine
                .collection_items(master, "objects")?
                .contains(&handle)
        {
            engine.unlink_object(master, handle)?;
        }
        Ok(())
    };
    run(engine).map_err(|error| {
        shim(
            &format!("moving '{object_name}' into collection '{collection_name}'"),
            error,
        )
    })
}

pub(crate) fn rotation_path(mode: &str) -> &'static str {
    match mode {
        "AXIS_ANGLE" => "rotation_axis_angle",
        "QUATERNION" => "rotation_quaternion",
        _ => "rotation_euler",
    }
}

fn set_pose(
    engine: &mut NativeEngine,
    hooks: &super::GpuHooks,
    name: &str,
    path: &str,
    values: &[f32],
) -> Result<()> {
    let handle = object(engine, name)?;
    if path != "rotation_axis_angle" {
        return engine.set_vec(handle, path, values).map_err(Into::into);
    }
    engine.check_driven(handle, path)?;
    let raw = engine.value(handle)?;
    let mut patches = super::sdna::Patches::new(engine);
    let missing = || internal("Missing axis-angle transform");
    patches.float(raw.field("rotAngle").ok_or_else(missing)?, values[0])?;
    let axis = raw.field("rotAxis").ok_or_else(missing)?;
    for (i, &v) in values[1..].iter().enumerate() {
        patches.float(axis.at(i).ok_or_else(missing)?, v)?;
    }
    patches.apply(engine, hooks)
}

/// Remove stale keys between the samples, without touching keys outside this bake or
/// curves belonging to another slot of the same Action.
fn remove_intermediate_keys(
    engine: &mut NativeEngine,
    name: &str,
    rotation: &str,
    frames: &[i64],
) -> Result<()> {
    let handle = object(engine, name)?;
    let raw = engine.value(handle)?;
    let Some(anim) = ba_blend::rig::anim_data(raw) else {
        return Ok(());
    };
    let Some(action) = raw
        .follow("adt")
        .and_then(|adt| adt.follow("action"))
        .and_then(ba_blend::rig::action)
    else {
        return Ok(());
    };
    let start = frames[0] as f32;
    let end = frames[frames.len() - 1] as f32;
    for curve in action
        .fcurves
        .iter()
        .chain(action.slot_fcurves(anim.slot_handle))
    {
        if curve.path() != "location" && curve.path() != rotation {
            continue;
        }
        for key in curve.keys() {
            if (start..=end).contains(&key.frame)
                && (key.frame.fract() != 0. || frames.binary_search(&(key.frame as i64)).is_err())
            {
                engine.keyframe_delete(
                    handle,
                    curve.path(),
                    curve.array_index,
                    Some(f64::from(key.frame)),
                )?;
            }
        }
    }
    Ok(())
}

/// Write location and rotation keys for `objects` from world matrices sampled at `frames`.
///
/// Keys are in parent space and in each object's rotation mode; Euler angles stay continuous
/// and quaternions keep their sign from one key to the next. `world` holds one matrix per
/// frame for every keyed object and for every parent that is not itself keyed in `world`
/// (those are evaluated here). Returns `keys_inserted`, `keyed` and `keyed_frames`.
pub(crate) fn write_transform_keys(
    engine: &mut NativeEngine,
    hooks: &super::GpuHooks,
    objects: &[String],
    frames: &[i64],
    world: &BTreeMap<String, Vec<M4>>,
) -> Result<Value> {
    if frames.is_empty() || frames.windows(2).any(|w| w[0] >= w[1]) {
        return Err(internal("Expected increasing transform samples"));
    }
    struct Track {
        name: String,
        mode: String,
        parent: Option<String>,
        parent_inverse: M4,
        /// Sign of the authored scale per axis, delta scale included.
        mirror: [f64; 3],
        delta_location: [f64; 3],
        /// Inverse of the delta rotation, as a quaternion.
        undo_delta_rotation: [f64; 4],
    }
    let mut tracks = Vec::with_capacity(objects.len());
    let mut missing = Vec::new();
    for object_name in objects {
        let handle = object(engine, object_name)?;
        let mode = rotation_mode(engine, handle);
        let parent_handle = parent(engine, handle)?;
        let parent_name = parent_handle
            .map(|parent| name(engine, parent))
            .transpose()?;
        if let Some(parent_name) = &parent_name
            && world
                .get(parent_name)
                .is_none_or(|rows| rows.len() != frames.len())
            && !missing.contains(parent_name)
        {
            missing.push(parent_name.clone());
        }
        let value = engine
            .value(handle)
            .map_err(|error| shim("reading an object's transform", error))?;
        let scale = if value.field("scale").is_some() {
            "scale"
        } else {
            "size"
        };
        let scale = value.floats::<3>(scale);
        let delta_scale = value.field("dscale").map_or([1.; 3], |v| v.floats::<3>(""));
        let mirror = [0, 1, 2].map(|axis| {
            if f64::from(scale[axis]) * f64::from(delta_scale[axis]) < 0.0 {
                -1.0
            } else {
                1.0
            }
        });
        let delta_rotation = if mode == "AXIS_ANGLE" {
            let axis = glam::Vec3::from(value.floats::<3>("drotAxis")).normalize_or(glam::Vec3::Z);
            let q = glam::Quat::from_axis_angle(axis, value.float("drotAngle"));
            [q.w, q.x, q.y, q.z].map(f64::from)
        } else if mode == "QUATERNION" {
            let mut quat = value.floats::<4>("dquat").map(f64::from);
            xform::quat_normalize(&mut quat);
            quat
        } else {
            xform::euler_to_quat(value.floats::<3>("drot").map(f64::from), &mode)
        };
        tracks.push(Track {
            name: object_name.clone(),
            mode,
            parent_inverse: match parent_handle {
                Some(_) => parent_inverse(engine, handle)?,
                None => xform::identity4(),
            },
            parent: parent_name,
            mirror,
            delta_location: value.floats::<3>("dloc").map(f64::from),
            undo_delta_rotation: xform::quat_conj(delta_rotation),
        });
    }
    let evaluated = if missing.is_empty() {
        vec![FrameMatrices::new(); frames.len()]
    } else {
        world_matrices(engine, &missing, frames)?
    };
    let sampled = |object_name: &str, position: usize| -> Option<M4> {
        world
            .get(object_name)
            .filter(|rows| rows.len() == frames.len())
            .map(|rows| rows[position])
            .or_else(|| evaluated[position].get(object_name).copied())
    };

    let mut keyed = Vec::with_capacity(tracks.len());
    let mut keys_inserted = 0usize;
    for track in &tracks {
        let rotation_path = rotation_path(&track.mode);
        remove_intermediate_keys(engine, &track.name, rotation_path, frames)?;
        let current = i64::from(engine.frame());
        let outside = current < frames[0] || current > frames[frames.len() - 1];
        let prior = if outside {
            let raw = engine.value(object(engine, &track.name)?)?;
            let axis = raw.floats::<3>("rotAxis");
            let rotation = match track.mode.as_str() {
                "AXIS_ANGLE" => vec![raw.float("rotAngle"), axis[0], axis[1], axis[2]],
                "QUATERNION" => raw.floats::<4>("quat").to_vec(),
                _ => raw.floats::<3>("rot").to_vec(),
            };
            let mut location = raw.floats::<3>("loc");
            let mut rotation = rotation;
            let mut existing = false;
            if let Some(anim) = ba_blend::rig::anim_data(raw)
                && let Some(action) = raw
                    .follow("adt")
                    .and_then(|adt| adt.follow("action"))
                    .and_then(ba_blend::rig::action)
            {
                for curve in action
                    .fcurves
                    .iter()
                    .chain(action.slot_fcurves(anim.slot_handle))
                {
                    let property = if curve.path() == "location" {
                        &mut location[..]
                    } else if curve.path() == rotation_path {
                        &mut rotation[..]
                    } else {
                        continue;
                    };
                    if let Some(key) = curve.keys().iter().find(|key| key.frame == current as f32)
                        && let Some(component) = property.get_mut(curve.array_index as usize)
                    {
                        *component = key.value;
                        existing = true;
                    }
                }
            }
            existing.then_some((location, rotation))
        } else {
            None
        };
        let mut previous_euler: Option<[f64; 3]> = None;
        let mut previous_quat: Option<[f64; 4]> = None;
        let mut poses: Vec<([f32; 3], Vec<f32>)> = Vec::with_capacity(frames.len());
        for (position, &frame) in frames.iter().enumerate() {
            let matrix = sampled(&track.name, position).ok_or_else(|| {
                internal(format!(
                    "No transform for '{}' at frame {frame}",
                    track.name
                ))
            })?;
            let basis = match &track.parent {
                None => matrix,
                Some(parent_name) => {
                    let parent_world = sampled(parent_name, position).ok_or_else(|| {
                        internal(format!(
                            "No transform for parent '{parent_name}' of '{}'",
                            track.name
                        ))
                    })?;
                    let inverse = xform::invert4(xform::mat4_mul(parent_world, track.parent_inverse))
                        .ok_or_else(|| {
                            super::state(
                                format!(
                                    "Parent '{parent_name}' of '{}' has a non-invertible world matrix at frame {frame}",
                                    track.name
                                ),
                                "Clear the parent's zero scale, then bake again.",
                            )
                        })?;
                    xform::mat4_mul(inverse, matrix)
                }
            };
            // The object keeps its authored scale, so take its mirrored axes out of the basis
            // before reading the rotation; the delta transform is applied on top of the keys.
            let mut basis = basis;
            for row in basis.iter_mut().take(3) {
                for (axis, sign) in track.mirror.iter().enumerate() {
                    row[axis] *= sign;
                }
            }
            let (location, quat, _) = xform::decompose(basis);
            let location = [0, 1, 2].map(|axis| location[axis] - track.delta_location[axis]);
            let quat = xform::quat_mul(track.undo_delta_rotation, quat);
            let rotation: Vec<f32> = if track.mode == "AXIS_ANGLE" {
                let q = glam::DQuat::from_xyzw(quat[1], quat[2], quat[3], quat[0]).normalize();
                let (axis, angle) = q.to_axis_angle();
                vec![angle as f32, axis.x as f32, axis.y as f32, axis.z as f32]
            } else if track.mode == "QUATERNION" {
                let flip = previous_quat
                    .is_some_and(|p| (0..4).map(|i| p[i] * quat[i]).sum::<f64>() < 0.0);
                let quat = if flip { quat.map(|value| -value) } else { quat };
                previous_quat = Some(quat);
                quat.iter().map(|&value| value as f32).collect()
            } else {
                let euler = xform::continuous_euler(quat, &track.mode, previous_euler);
                previous_euler = Some(euler);
                euler.iter().map(|&value| value as f32).collect()
            };
            let location = location.map(|value| value as f32);
            for (path, values) in [("location", &location[..]), (rotation_path, &rotation[..])] {
                set_pose(engine, hooks, &track.name, path, values)?;
                engine.keyframe_insert(
                    object(engine, &track.name)?,
                    path,
                    -1,
                    Some(frame as f64),
                )?;
            }
            poses.push((location, rotation));
        }
        // Leave the authored transform on the sample the scene's frame plays, as a seek does.
        let current = i64::from(engine.frame());
        let at = frames
            .partition_point(|&frame| frame <= current)
            .saturating_sub(1);
        if let Some((location, rotation)) = prior {
            set_pose(engine, hooks, &track.name, "location", &location)?;
            set_pose(engine, hooks, &track.name, rotation_path, &rotation)?;
        } else if at + 1 != frames.len()
            && let Some((mut location, mut rotation)) = poses.get(at).cloned()
        {
            if current > frames[at] {
                let t = (current - frames[at]) as f32 / (frames[at + 1] - frames[at]) as f32;
                for (value, next) in location
                    .iter_mut()
                    .chain(&mut rotation)
                    .zip(poses[at + 1].0.iter().chain(&poses[at + 1].1))
                {
                    *value += t * (next - *value);
                }
            }
            set_pose(engine, hooks, &track.name, "location", &location)?;
            set_pose(engine, hooks, &track.name, rotation_path, &rotation)?;
        }
        let channels = 3 + rotation_channels(&track.mode);
        keys_inserted += channels * frames.len();
        keyed.push(json!({
            "object": track.name,
            "rotation_mode": track.mode,
            "channels": channels,
            "keys": channels * frames.len(),
        }));
    }
    Ok(json!({
        "keys_inserted": keys_inserted,
        "keyed": keyed,
        "keyed_frames": frames.len(),
    }))
}

/// How the keys of a curve interpolate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KeyShape<'a> {
    /// Hold each key's value until the next key, as the curve of a boolean property does.
    Constant,
    Linear(&'a [i64]),
}

/// Queue edits that make the selected keys of `object`'s curves for the properties in `paths`
/// interpolate as `shape`. A constant curve is also marked as holding discrete integer values.
/// Returns the number of curves found.
pub(crate) fn shape_keys(
    engine: &NativeEngine,
    patches: &mut super::sdna::Patches,
    object_name: &str,
    paths: &[&str],
    shape: KeyShape<'_>,
) -> Result<usize> {
    const INT_VALUES: i64 = 1 << 11;
    const DISCRETE_VALUES: i64 = 1 << 12;
    let read =
        |what: &str, error: ShimError| shim(&format!("reading {what} of '{object_name}'"), error);
    let value = engine
        .value(object(engine, object_name)?)
        .map_err(|error| read("the animation", error))?;
    let Some(action) = value.follow("adt").and_then(|data| data.follow("action")) else {
        return Ok(0);
    };
    let decoded = ba_blend::rig::action(action).ok_or_else(|| internal("Invalid action"))?;
    let slot = ba_blend::rig::anim_data(value)
        .ok_or_else(|| internal("Missing action slot"))?
        .slot_handle;
    let channels = decoded.fcurves.iter().chain(decoded.slot_fcurves(slot));
    let mut found = 0;
    for channel in channels {
        if !paths.contains(&channel.path()) {
            continue;
        }
        let curve = action
            .get(channel.old)
            .ok_or_else(|| internal("Missing curve"))?;
        found += 1;
        let missing = |name: &str| internal(format!("A curve has no '{name}' field"));
        for key in curve.array("bezt") {
            if let KeyShape::Linear(frames) = shape {
                let time = key.floats::<9>("vec")[3];
                if time.fract() != 0. || frames.binary_search(&(time as i64)).is_err() {
                    continue;
                }
            }
            let slot = key.field("ipo").ok_or_else(|| missing("ipo"))?;
            patches.int(slot, if shape == KeyShape::Constant { 0 } else { 1 })?;
        }
        if shape == KeyShape::Constant {
            let flag = curve.int("flag") | INT_VALUES | DISCRETE_VALUES;
            patches.int(curve.field("flag").ok_or_else(|| missing("flag"))?, flag)?;
        }
    }
    Ok(found)
}

fn rotation_channels(mode: &str) -> usize {
    if matches!(mode, "QUATERNION" | "AXIS_ANGLE") {
        4
    } else {
        3
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing;
    use super::*;

    #[test]
    fn scene_reads_match_the_factory_document() {
        let engine = testing::factory();
        let names: Vec<String> = scene_objects(&engine)
            .unwrap()
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        assert!(names.contains(&"Cube".to_string()), "{names:?}");
        let cube = object(&engine, "Cube").unwrap();
        assert_eq!(object_type(&engine, cube).unwrap(), "MESH");
        assert_eq!(world_matrix(&engine, cube).unwrap(), xform::identity4());
        assert_eq!(frame_range(&engine), (1, 250));
        assert_eq!(fps(&engine), 24.0);
        assert_eq!(gravity(&engine), [0.0, 0.0, -9.81]);
        assert_eq!(
            object(&engine, "Nope").unwrap_err().code,
            ErrorCode::NotFound
        );
        let mesh = evaluated_mesh(&engine, "Cube").unwrap();
        assert_eq!(mesh.triangles.len(), 12);
        assert_eq!(
            evaluated_mesh(&engine, "Camera").unwrap_err().code,
            ErrorCode::InvalidState
        );
    }

    #[test]
    fn sampling_frames_leaves_the_document_untouched() {
        let mut engine = testing::factory();
        let before = engine.exact_save().to_vec();
        let rows = world_matrices(&mut engine, &["Cube".into()], &[1, 5, 9]).unwrap();
        assert_eq!(rows.len(), 3);
        assert_eq!(engine.exact_save(), before);
        assert_eq!(engine.frame(), 1);
    }

    #[test]
    fn transform_keys_play_back_through_the_evaluated_graph() {
        let mut engine = testing::factory();
        let frames = [1, 2, 3, 4];
        let rows: Vec<M4> = frames
            .iter()
            .map(|&frame| {
                let mut m = xform::identity4();
                m[0][3] = frame as f64;
                m[2][3] = -0.5 * frame as f64;
                m
            })
            .collect();
        let world = BTreeMap::from([("Cube".to_string(), rows.clone())]);
        let report = write_transform_keys(
            &mut engine,
            &super::super::GpuHooks::default(),
            &["Cube".into()],
            &frames,
            &world,
        )
        .unwrap();
        assert_eq!(report["keys_inserted"], 24);
        assert_eq!(report["keyed_frames"], 4);
        assert_eq!(report["keyed"][0]["channels"], 6);
        let played = world_matrices(&mut engine, &["Cube".into()], &frames).unwrap();
        for (position, row) in rows.iter().enumerate() {
            let got = played[position]["Cube"];
            for r in 0..3 {
                assert!((got[r][3] - row[r][3]).abs() < 1e-5, "{got:?} {row:?}");
            }
        }
    }

    #[test]
    fn collections_hold_the_objects_moved_into_them() {
        let mut engine = testing::factory();
        upload_triangles(
            &mut engine,
            "Tri",
            &[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            &[[0, 1, 2]],
            false,
        )
        .unwrap();
        ensure_collection(&mut engine, "Baked").unwrap();
        ensure_collection(&mut engine, "Baked").unwrap();
        move_to_collection(&mut engine, "Tri", "Baked").unwrap();
        let collection = engine.find(Kind::Collection, "Baked").unwrap();
        let tri = object(&engine, "Tri").unwrap();
        assert!(
            engine
                .collection_items(collection, "objects")
                .unwrap()
                .contains(&tri)
        );
        assert!(
            scene_objects(&engine)
                .unwrap()
                .iter()
                .any(|(name, _)| name == "Tri")
        );
    }

    fn place(x: f64, y: f64, z: f64) -> M4 {
        let mut m = xform::identity4();
        m[0][3] = x;
        m[1][3] = y;
        m[2][3] = z;
        m
    }

    fn close(a: M4, b: M4) -> bool {
        (0..3).all(|r| (0..4).all(|c| (a[r][c] - b[r][c]).abs() < 1e-4))
    }

    #[test]
    fn shaped_keys_interpolate_as_asked() {
        let mut engine = testing::factory();
        let world = BTreeMap::from([(
            "Cube".to_string(),
            vec![place(1., 0., 0.), place(5., 0., 8.)],
        )]);
        write_transform_keys(
            &mut engine,
            &super::super::GpuHooks::default(),
            &["Cube".into()],
            &[1, 5],
            &world,
        )
        .unwrap();
        // Between two keys an eased curve lags behind the straight line.
        let eased = world_matrices(&mut engine, &["Cube".into()], &[2]).unwrap()[0]["Cube"];
        assert!(eased[0][3] < 1.9, "{}", eased[0][3]);
        let mut patches = super::super::sdna::Patches::new(&engine);
        let curves = shape_keys(
            &engine,
            &mut patches,
            "Cube",
            &["location", "rotation_euler"],
            KeyShape::Linear(&[1, 5]),
        )
        .unwrap();
        assert_eq!(curves, 6);
        patches
            .apply(&mut engine, &super::super::GpuHooks::default())
            .unwrap();
        let rows = world_matrices(&mut engine, &["Cube".into()], &[1, 2, 3, 4, 5]).unwrap();
        for (step, row) in rows.iter().enumerate() {
            assert!(
                close(row["Cube"], place(1. + step as f64, 0., 2. * step as f64)),
                "{step}"
            );
        }

        // A constant curve holds its value and is marked as a curve of discrete values.
        let cube = object(&engine, "Cube").unwrap();
        engine.set_bool(cube, "hide_render", true).unwrap();
        let cube = object(&engine, "Cube").unwrap();
        engine
            .keyframe_insert(cube, "hide_render", -1, Some(3.0))
            .unwrap();
        let mut patches = super::super::sdna::Patches::new(&engine);
        assert_eq!(
            shape_keys(
                &engine,
                &mut patches,
                "Cube",
                &["hide_render"],
                KeyShape::Constant
            )
            .unwrap(),
            1
        );
        assert_eq!(
            shape_keys(
                &engine,
                &mut patches,
                "Camera",
                &["hide_render"],
                KeyShape::Constant
            )
            .unwrap(),
            0
        );
        patches
            .apply(&mut engine, &super::super::GpuHooks::default())
            .unwrap();
        let value = engine.value(object(&engine, "Cube").unwrap()).unwrap();
        let action = value.follow("adt").unwrap().follow("action").unwrap();
        let action = engine.find(Kind::Action, action.id_name()).unwrap();
        let mut shapes = Vec::new();
        for curve in engine.collection_items(action, "fcurves").unwrap() {
            let curve = engine.value(curve).unwrap();
            let path = curve.data("rna_path").unwrap();
            let held = path.starts_with(b"hide_render");
            for key in curve.array("bezt") {
                assert_eq!(key.int("ipo"), if held { 0 } else { 1 });
            }
            shapes.push((held, curve.int("flag") & (3 << 11) == 3 << 11));
        }
        assert_eq!(
            shapes
                .iter()
                .filter(|shape| **shape == (true, true))
                .count(),
            1
        );
        assert_eq!(
            shapes
                .iter()
                .filter(|shape| **shape == (false, false))
                .count(),
            6
        );
    }

    #[test]
    fn keys_reproduce_the_sampled_matrices_for_mirrored_and_offset_objects() {
        for (mode, scale) in [
            ("XYZ", [1.0f32, -1.0, 1.0]),
            ("QUATERNION", [-2.0, -1.0, 0.5]),
            ("ZXY", [1.0, 1.0, -1.5]),
            ("XYZ", [-1.0, -1.0, -1.0]),
        ] {
            let mut engine = testing::factory();
            let cube = object(&engine, "Cube").unwrap();
            engine.set_str(cube, "rotation_mode", mode).unwrap();
            let cube = object(&engine, "Cube").unwrap();
            engine.set_vec(cube, "scale", &scale).unwrap();
            let cube = object(&engine, "Cube").unwrap();
            engine
                .set_vec(cube, "rotation_euler", &[0.4, -0.3, 1.1])
                .unwrap();
            let cube = object(&engine, "Cube").unwrap();
            engine
                .set_vec(cube, "rotation_quaternion", &[0.8, 0.2, -0.4, 0.4])
                .unwrap();
            let cube = object(&engine, "Cube").unwrap();
            engine
                .set_vec(cube, "delta_location", &[0.5, -1.5, 2.0])
                .unwrap();
            let cube = object(&engine, "Cube").unwrap();
            engine
                .set_vec(cube, "delta_rotation_euler", &[0.2, 0.0, -0.6])
                .unwrap();
            let authored = world_matrix(&engine, object(&engine, "Cube").unwrap()).unwrap();
            // The authored pose, moved: keying it must give it back, mirrored axes included.
            let rows: Vec<M4> = (0..3)
                .map(|step| {
                    let mut row = authored;
                    row[0][3] += step as f64;
                    row[2][3] -= 2.0 * step as f64;
                    row
                })
                .collect();
            let world = BTreeMap::from([("Cube".to_string(), rows.clone())]);
            write_transform_keys(
                &mut engine,
                &super::super::GpuHooks::default(),
                &["Cube".into()],
                &[4, 5, 6],
                &world,
            )
            .unwrap();
            let played = world_matrices(&mut engine, &["Cube".into()], &[4, 5, 6]).unwrap();
            for (row, played) in rows.iter().zip(&played) {
                assert!(
                    close(played["Cube"], *row),
                    "{mode} {scale:?}: {:?} {row:?}",
                    played["Cube"]
                );
            }
            // The scene is on frame 1, before the first key: the object rests on that key.
            let now = world_matrix(&engine, object(&engine, "Cube").unwrap()).unwrap();
            assert!(close(now, rows[0]), "{mode} {scale:?}");
        }
    }

    #[test]
    fn a_collection_the_scene_does_not_reach_is_linked_before_use() {
        let mut engine = testing::factory();
        engine.create(Kind::Collection, "Loose").unwrap();
        upload_triangles(
            &mut engine,
            "Tri",
            &[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            &[[0, 1, 2]],
            false,
        )
        .unwrap();
        let loose = ensure_collection(&mut engine, "Loose").unwrap();
        assert!(scene_collections(&engine).unwrap().contains(&loose));
        move_to_collection(&mut engine, "Tri", "Loose").unwrap();
        assert!(
            scene_objects(&engine)
                .unwrap()
                .iter()
                .any(|(name, _)| name == "Tri")
        );
        assert!(engine.evaluated_mesh_named("Tri").is_ok());
    }
}
