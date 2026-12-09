//! Evaluated poses: the shim's `pose_eval` op behind `scene.object_inspect`'s
//! objects/frames form. Result shaping happens in pure Rust; no handler calls Python.
//!
//! Keys and F-curve modifiers are written through the bpy binding inside `script.run`
//! (`fcurve.keyframe_points`, `fcurve.modifiers.new`), not through commands of their own.

use crate::handlers::session::map_shim_err;
use ba_protocol::{CommandError, ErrorCode};
use blender_sys::BlenderEngine;
use serde_json::{Value, json};

fn exec_pose_eval(engine: &BlenderEngine, payload: &Value) -> Result<Value, CommandError> {
    let raw = engine
        .anim_op_json("pose_eval", &payload.to_string())
        .map_err(|e| map_shim_err(e).with_hint("Check object names with scene.inspect."))?;
    serde_json::from_str(&raw).map_err(|e| {
        CommandError::new(
            ErrorCode::InternalError,
            format!("Invalid pose_eval JSON: {e}"),
        )
    })
}

fn round5(value: f64) -> f64 {
    (value * 100000.0).round() / 100000.0
}

/// Evaluated transforms, world bounds and custom properties of `objects` (None: every object)
/// at each of `frames` (empty: the current frame; subframes allowed), with pose bones in world
/// space when `bones`; the scene frame is restored. Rows of scene.object_inspect's
/// objects/frames form: {"frames": [{"frame", "objects": [row]}]}.
pub(crate) fn evaluate_rows(
    engine: &BlenderEngine,
    objects: Option<&[String]>,
    frames: &[f64],
    bones: bool,
) -> Result<Value, CommandError> {
    let result = exec_pose_eval(
        engine,
        &json!({"objects": objects, "frames": frames, "bones": bones}),
    )?;
    let frames: Vec<Value> = result
        .get("frames")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .map(|mut frame| {
            let rows: Vec<Value> = frame
                .get("objects")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .map(|(name, mut row)| {
                    shape_world_bbox(&mut row);
                    row["name"] = json!(name);
                    row
                })
                .collect();
            // Whole frames read as integers, like every other frame in results.
            let number = frame["frame"].as_f64().unwrap_or(0.0);
            frame["frame"] = if number.fract() == 0.0 {
                json!(number as i64)
            } else {
                json!(round5(number))
            };
            frame["objects"] = Value::Array(rows);
            frame
        })
        .collect();
    Ok(json!({"frames": frames}))
}

fn shape_world_bbox(entry: &mut Value) {
    let bbox = match entry.get("world_bbox_corners") {
        Some(Value::Array(corners)) if !corners.is_empty() => {
            let mut points: Vec<[f64; 3]> = Vec::with_capacity(corners.len());
            for corner in corners {
                let Some(xyz) = corner.as_array() else {
                    points.clear();
                    break;
                };
                let (Some(x), Some(y), Some(z)) = (
                    xyz.first().and_then(Value::as_f64),
                    xyz.get(1).and_then(Value::as_f64),
                    xyz.get(2).and_then(Value::as_f64),
                ) else {
                    points.clear();
                    break;
                };
                points.push([x, y, z]);
            }
            if points.is_empty() {
                Value::Null
            } else {
                let mut min = [f64::INFINITY; 3];
                let mut max = [f64::NEG_INFINITY; 3];
                for point in &points {
                    for axis in 0..3 {
                        min[axis] = min[axis].min(point[axis]);
                        max[axis] = max[axis].max(point[axis]);
                    }
                }
                json!({
                    "min": [round5(min[0]), round5(min[1]), round5(min[2])],
                    "max": [round5(max[0]), round5(max[1]), round5(max[2])],
                })
            }
        }
        _ => Value::Null,
    };
    if let Some(map) = entry.as_object_mut() {
        map.remove("world_bbox_corners");
        map.insert("world_bbox".into(), bbox);
    }
}
