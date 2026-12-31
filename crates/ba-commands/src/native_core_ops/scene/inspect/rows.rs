//! scene.object_inspect's objects/frames form: evaluated rows per object per frame.

use super::{MAX_FRAME, as_vec3, current_frame, matrix_rows, on_scratch, props, r5, world_bbox};
use crate::native_core_ops::geom::capture::{self, ObjectInfo};
use crate::native_core_ops::geom::math::M4;
use crate::native_core_ops::support::{
    bool_param, not_found, shim, str_param, validation,
};
use ba_data_abi::blend::Value as Record;
use ba_core::dom::NativeEngine;
use ba_core::engine_abi::CommandError;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

/// World location, Euler XYZ rotation and scale of a matrix. A mirrored matrix reads as a
/// negative scale on every axis; of the two Euler solutions the smaller one is taken. An axis
/// scaled to nothing has no direction, and adds no rotation.
pub(super) fn decompose(m: &M4) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let location = [m[0][3], m[1][3], m[2][3]];
    // Column `c` of the rotation, normalized: `axes[c][row]`.
    let mut axes = [[0.0; 3]; 3];
    let mut scale = [0.0; 3];
    for c in 0..3 {
        let column = [m[0][c], m[1][c], m[2][c]];
        scale[c] = column.iter().map(|v| v * v).sum::<f64>().sqrt();
        if scale[c] > 0.0 && scale[c].is_finite() {
            axes[c] = column.map(|v| v / scale[c]);
        }
    }
    let det = axes[0][0] * (axes[1][1] * axes[2][2] - axes[1][2] * axes[2][1])
        - axes[1][0] * (axes[0][1] * axes[2][2] - axes[0][2] * axes[2][1])
        + axes[2][0] * (axes[0][1] * axes[1][2] - axes[0][2] * axes[1][1]);
    if det < 0.0 {
        axes = axes.map(|axis| axis.map(|v| -v));
        scale = scale.map(|v| -v);
    }
    let cy = axes[0][0].hypot(axes[0][1]);
    let (first, second) = if cy > 16.0 * f64::from(f32::EPSILON) {
        (
            [
                axes[1][2].atan2(axes[2][2]),
                (-axes[0][2]).atan2(cy),
                axes[0][1].atan2(axes[0][0]),
            ],
            [
                (-axes[1][2]).atan2(-axes[2][2]),
                (-axes[0][2]).atan2(-cy),
                (-axes[0][1]).atan2(-axes[0][0]),
            ],
        )
    } else {
        let only = [
            (-axes[2][1]).atan2(axes[1][1]),
            (-axes[0][2]).atan2(cy),
            0.0,
        ];
        (only, only)
    };
    let size = |e: &[f64; 3]| e.iter().map(|v| v.abs()).sum::<f64>();
    let rotation = if size(&first) > size(&second) {
        second
    } else {
        first
    };
    (location, rotation, scale)
}

/// Numbers as a row reports them: unrounded, and zero for one that is not a number.
fn numbers(values: [f64; 3]) -> Value {
    json!(values.map(|v| if v.is_finite() { v } else { 0.0 }))
}

/// The object's own evaluated location, rotation and scale. Only animation or a driver moves
/// them off what the document holds, and only then is the engine asked to sample them.
fn local_transform(
    engine: &NativeEngine,
    record: Record<'_>,
    info: &ObjectInfo,
) -> Result<[[f64; 3]; 3], CommandError> {
    let authored = [info.location, info.rotation_euler, info.scale];
    if record.ptr("adt") == 0 {
        return Ok(authored);
    }
    let detail = engine.object_inspect(&info.name).map_err(shim)?;
    let sampled =
        |key: &str, fallback: [f64; 3]| as_vec3(&detail["transform"][key]).unwrap_or(fallback);
    Ok([
        sampled("location", authored[0]),
        sampled("rotation_euler", authored[1]),
        sampled("scale", authored[2]),
    ])
}

/// One object's evaluated row at the engine's current frame.
fn row(
    engine: &NativeEngine,
    record: Record<'_>,
    info: &ObjectInfo,
    include_bones: bool,
) -> Result<Value, CommandError> {
    let (location, rotation, scale) = decompose(&info.matrix_world);
    let [local_location, local_rotation, local_scale] = local_transform(engine, record, info)?;
    let evaluated = engine
        .evaluated_document()
        .get(record.old())
        .unwrap_or(record);
    let mut out = json!({
        "name": info.name,
        "type": info.kind,
        "location": numbers(location),
        "rotation_euler": numbers(rotation),
        "scale": numbers(scale),
        "local_location": numbers(local_location),
        "local_rotation_euler": numbers(local_rotation),
        "local_scale": numbers(local_scale),
        "matrix_world": matrix_rows(&info.matrix_world),
        "world_bbox": world_bbox(info),
        "custom_props": props::values(evaluated),
    });
    if include_bones
        && info.kind == "ARMATURE"
        && let Ok(ob_handle) = engine.find(ba_core::dom::Kind::Object, &info.name)
        && let Ok(pose) = engine.evaluated_bone_matrices(ob_handle)
    {
        let mut bone_lengths = std::collections::HashMap::new();
        if let Some(arm_rec) = record.follow("data") {
            fn walk_bones<'a>(
                list: impl Iterator<Item = Record<'a>>,
                out: &mut std::collections::HashMap<String, f32>,
            ) {
                for b in list {
                    out.insert(b.string("name").to_owned(), b.float("length"));
                    walk_bones(b.list("childbase"), out);
                }
            }
            walk_bones(arm_rec.list("bonebase"), &mut bone_lengths);
        }
        let mut bones_json = Vec::with_capacity(pose.bones.len());
        for b in &pose.bones {
            let wm = pose.world * b.matrix;
            let len = bone_lengths.get(&b.name).copied().unwrap_or(0.0);
            let head = wm.w_axis.truncate();
            let tail = head + wm.y_axis.truncate() * len;
            let cols = wm.to_cols_array_2d();
            let rows_m = [
                [f64::from(cols[0][0]), f64::from(cols[1][0]), f64::from(cols[2][0]), f64::from(cols[3][0])],
                [f64::from(cols[0][1]), f64::from(cols[1][1]), f64::from(cols[2][1]), f64::from(cols[3][1])],
                [f64::from(cols[0][2]), f64::from(cols[1][2]), f64::from(cols[2][2]), f64::from(cols[3][2])],
                [f64::from(cols[0][3]), f64::from(cols[1][3]), f64::from(cols[2][3]), f64::from(cols[3][3])],
            ];
            bones_json.push(json!({
                "name": b.name,
                "head": numbers([f64::from(head.x), f64::from(head.y), f64::from(head.z)]),
                "tail": numbers([f64::from(tail.x), f64::from(tail.y), f64::from(tail.z)]),
                "matrix_world": matrix_rows(&rows_m),
            }));
        }
        out["bones"] = json!(bones_json);
    }
    Ok(out)
}

/// Whole frames read as integers, like every other frame in results.
fn frame_json(frame: f64) -> Value {
    if frame.fract() == 0.0 {
        json!(frame as i64)
    } else {
        json!(r5(frame))
    }
}

/// The rows of one frame, in name order. The scene is read once for all of them.
fn frame_rows(
    engine: &NativeEngine,
    frame: f64,
    names: Option<&BTreeSet<String>>,
    include_bones: bool,
) -> Result<Value, CommandError> {
    let file = engine.document();
    // Objects and their records are both in the document's order. Of two objects with one
    // name the file's own comes before a linked one.
    let mut chosen: BTreeMap<String, (Record<'_>, ObjectInfo)> = BTreeMap::new();
    for (record, info) in file.ids("OB").zip(capture::objects(engine)?) {
        if record.id_name() != info.name || names.is_some_and(|names| !names.contains(&info.name)) {
            continue;
        }
        let local = record.ptr("id.lib") == 0;
        match chosen.get(&info.name) {
            Some((held, _)) if held.ptr("id.lib") == 0 || !local => {}
            _ => {
                chosen.insert(info.name.clone(), (record, info));
            }
        }
    }
    let objects = chosen
        .values()
        .map(|(record, info)| row(engine, *record, info, include_bones))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(json!({"frame": frame_json(frame), "objects": objects}))
}

/// Evaluated transforms, world bounds and custom properties of the named objects (none:
/// every object) at each frame (none: the current one; subframes allowed), in name order.
pub(super) fn evaluated(engine: &mut NativeEngine, params: &Value) -> Result<Value, CommandError> {
    let strings = |key: &str| -> Option<Vec<String>> {
        params.get(key).and_then(Value::as_array).map(|list| {
            list.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
    };
    let objects = match (str_param(params, "name"), strings("objects")) {
        (Some(_), Some(_)) => {
            return Err(
                validation("Pass either 'name' (one object) or 'objects', not both")
                    .with_hint("Put every object in 'objects'."),
            );
        }
        (Some(name), None) => Some(vec![name.to_string()]),
        (None, objects) => objects.filter(|list| !list.is_empty()),
    };
    let frames: Vec<f64> = match (params.get("frame"), params.get("frames")) {
        (Some(_), Some(_)) => {
            return Err(validation("Pass either 'frame' or 'frames', not both")
                .with_hint("Put every frame in 'frames'."));
        }
        (Some(frame), None) => frame.as_f64().into_iter().collect(),
        (None, Some(frames)) => frames
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_f64)
            .collect(),
        (None, None) => Vec::new(),
    };
    let limit = MAX_FRAME as f64;
    if let Some(frame) = frames.iter().find(|f| !(-limit..=limit).contains(*f)) {
        return Err(validation(format!(
            "Frame {frame} is outside the scene's limits (-{MAX_FRAME} to {MAX_FRAME})"
        ))
        .with_hint("Pass frames inside the scene's limits."));
    }

    let names: Option<BTreeSet<String>> = objects.map(|list| list.into_iter().collect());
    let file = engine.document();
    let known: BTreeSet<&str> = file.ids("OB").map(|object| object.id_name()).collect();
    if let Some(missing) = names
        .iter()
        .flatten()
        .find(|name| !known.contains(name.as_str()))
    {
        return Err(not_found(format!("Object not found: {missing}"))
            .with_hint("Check object names with scene.inspect."));
    }
    let include_bones = bool_param(params, "bones", false);
    let current = current_frame(engine)?;
    let frames = if frames.is_empty() {
        vec![current]
    } else {
        frames
    };
    let rows = if frames.iter().all(|frame| *frame == current) {
        frames
            .iter()
            .map(|frame| frame_rows(engine, *frame, names.as_ref(), include_bones))
            .collect::<Result<Vec<_>, _>>()?
    } else {
        on_scratch(engine, |scratch| {
            frames
                .iter()
                .map(|frame| {
                    let whole = frame.floor();
                    scratch
                        .frame_set_subframe(whole as i32, (frame - whole) as f32)
                        .map_err(shim)?;
                    scratch.flush_deferred_eval().map_err(shim)?;
                    frame_rows(scratch, *frame, names.as_ref(), include_bones)
                })
                .collect::<Result<Vec<_>, _>>()
        })?
    };
    Ok(json!({"frames": rows}))
}
