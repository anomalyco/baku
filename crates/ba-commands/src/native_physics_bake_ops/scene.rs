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

/// The collection named `name`, created under the scene's master collection when missing.
pub(crate) fn ensure_collection(engine: &mut NativeEngine, name: &str) -> Result<Handle> {
    if let Ok(found) = engine.find(Kind::Collection, name) {
        return Ok(found);
    }
    let build = |engine: &mut NativeEngine| -> std::result::Result<Handle, ShimError> {
        let collection = engine.create(Kind::Collection, name)?;
        let scene = engine.active_scene()?;
        let master = engine
            .ptr(scene, "master_collection")?
            .ok_or_else(|| ShimError::missing("active scene has no master collection"))?;
        engine.link_child(master, collection)?;
        // An edit reissues handles for records it rewrites; resolve by name again.
        engine.find(Kind::Collection, name)
    };
    build(engine).map_err(|error| shim(&format!("creating collection '{name}'"), error))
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

/// Key `hide_viewport` and `hide_render` of `object_name` to `hidden` at `frame`.
pub(crate) fn key_visibility(
    engine: &mut NativeEngine,
    object_name: &str,
    frame: i64,
    hidden: bool,
) -> Result<()> {
    let run = |engine: &mut NativeEngine| -> std::result::Result<(), ShimError> {
        for path in ["hide_viewport", "hide_render"] {
            let handle = engine.find(Kind::Object, object_name)?;
            engine.set_bool(handle, path, hidden)?;
            let handle = engine.find(Kind::Object, object_name)?;
            engine.keyframe_insert(handle, path, -1, Some(frame as f64))?;
        }
        Ok(())
    };
    run(engine).map_err(|error| shim(&format!("keying visibility of '{object_name}'"), error))
}

/// Write location and rotation keys for `objects` from world matrices sampled at `frames`.
///
/// Keys are in parent space and in each object's rotation mode; Euler angles stay continuous
/// and quaternions keep their sign from one key to the next. `world` holds one matrix per
/// frame for every keyed object and for every parent that is not itself keyed in `world`
/// (those are evaluated here). Returns `keys_inserted`, `keyed` and `keyed_frames`.
pub(crate) fn write_transform_keys(
    engine: &mut NativeEngine,
    objects: &[String],
    frames: &[i64],
    world: &BTreeMap<String, Vec<M4>>,
) -> Result<Value> {
    struct Track {
        name: String,
        mode: String,
        parent: Option<String>,
        parent_inverse: M4,
    }
    let mut tracks = Vec::with_capacity(objects.len());
    let mut missing = Vec::new();
    for object_name in objects {
        let handle = object(engine, object_name)?;
        let mode = rotation_mode(engine, handle);
        if mode == "AXIS_ANGLE" {
            return Err(super::state(
                format!(
                    "'{object_name}' uses AXIS_ANGLE rotation, which the native key writer cannot key"
                ),
                "Set the object's rotation_mode to QUATERNION or an Euler order, then bake again.",
            ));
        }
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
        tracks.push(Track {
            name: object_name.clone(),
            mode,
            parent_inverse: match parent_handle {
                Some(_) => parent_inverse(engine, handle)?,
                None => xform::identity4(),
            },
            parent: parent_name,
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
        let rotation_path = if track.mode == "QUATERNION" {
            "rotation_quaternion"
        } else {
            "rotation_euler"
        };
        let mut previous_euler: Option<[f64; 3]> = None;
        let mut previous_quat: Option<[f64; 4]> = None;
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
            let (location, quat, _) = xform::decompose(basis);
            let rotation: Vec<f32> = if track.mode == "QUATERNION" {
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
            let write = |engine: &mut NativeEngine| -> std::result::Result<(), ShimError> {
                for (path, values) in [("location", &location[..]), (rotation_path, &rotation[..])]
                {
                    let handle = engine.find(Kind::Object, &track.name)?;
                    engine.set_vec(handle, path, values)?;
                    let handle = engine.find(Kind::Object, &track.name)?;
                    engine.keyframe_insert(handle, path, -1, Some(frame as f64))?;
                }
                Ok(())
            };
            write(engine).map_err(|error| {
                shim(&format!("keying '{}' at frame {frame}", track.name), error)
            })?;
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

fn rotation_channels(mode: &str) -> usize {
    if mode == "QUATERNION" { 4 } else { 3 }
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
        let report = write_transform_keys(&mut engine, &["Cube".into()], &frames, &world).unwrap();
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
    fn collections_and_visibility_keys_round_trip() {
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
        key_visibility(&mut engine, "Tri", 1, true).unwrap();
        key_visibility(&mut engine, "Tri", 2, false).unwrap();
        let tri = object(&engine, "Tri").unwrap();
        assert_eq!(engine.get_json(tri, "hide_render").unwrap(), json!(false));
    }
}
