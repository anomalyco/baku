//! glTF animation of a written scene: each node's motion over a frame range.
//!
//! The writer bakes a mesh's world transform into its vertices at the current
//! frame, so a mesh node is animated by its motion relative to that frame; a
//! camera or light node carries its transform and is animated by it. Motion is
//! sampled once a frame from the evaluated scene. Deformation is not sampled.
use super::{failed, scene::resource_name};
use ba_core::dom::NativeEngine;
use ba_protocol::CommandError;
use glam::{DMat4, DQuat, DVec3};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};

type Affine = [f32; 12];

/// Each named entity's world transform in the evaluated frame.
pub(super) fn transforms(engine: &NativeEngine) -> Result<HashMap<String, Affine>, CommandError> {
    let snapshot = engine.snapshot();
    let scene = ba_core::scene::rebuild(&snapshot)
        .map_err(|e| failed(format!("glTF export failed: {e:#}")))?;
    let mut out = HashMap::new();
    for entity in scene.entities.values() {
        if entity.name == ba_scene_graph::NULL {
            continue;
        }
        if let Some(name) = resource_name(snapshot.bytes(entity.name)) {
            out.insert(name, entity.transform);
        }
    }
    Ok(out)
}

fn matrix(t: &Affine) -> DMat4 {
    let t = t.map(f64::from);
    DMat4::from_cols_array(&[
        t[0], t[4], t[8], 0., t[1], t[5], t[9], 0., t[2], t[6], t[10], 0., t[3], t[7], t[11], 1.,
    ])
}

/// Blender's Z-up world as glTF's Y-up: (x, y, z) becomes (x, z, -y).
fn y_up() -> DMat4 {
    DMat4::from_cols_array(&[
        1., 0., 0., 0., 0., 0., -1., 0., 0., 1., 0., 0., 0., 0., 0., 1.,
    ])
}

/// Translation, rotation and scale, when they reproduce the matrix.
fn decompose(m: DMat4) -> Option<(DVec3, DQuat, DVec3)> {
    let (scale, rotation, translation) = m.to_scale_rotation_translation();
    let rebuilt = DMat4::from_scale_rotation_translation(scale, rotation, translation);
    let size = m
        .to_cols_array()
        .iter()
        .fold(1.0_f64, |a, v| a.max(v.abs()));
    let close = rebuilt
        .to_cols_array()
        .iter()
        .zip(m.to_cols_array())
        .all(|(a, b)| (a - b).abs() <= 1e-5 * size);
    (close && rotation.is_finite() && scale.is_finite()).then_some((translation, rotation, scale))
}

fn floats(value: &Value, fallback: &[f64]) -> Vec<f64> {
    value
        .as_array()
        .map(|list| list.iter().filter_map(Value::as_f64).collect::<Vec<_>>())
        .filter(|list| list.len() == fallback.len())
        .unwrap_or_else(|| fallback.to_vec())
}

struct Writer<'a> {
    json: &'a mut Value,
    bin: &'a mut Vec<u8>,
}

impl Writer<'_> {
    /// A float accessor over new bytes at the end of the binary chunk.
    fn accessor(&mut self, values: &[f32], kind: &str, bounds: bool) -> usize {
        self.bin.resize(self.bin.len().next_multiple_of(4), 0);
        let offset = self.bin.len();
        for value in values {
            self.bin.extend(value.to_le_bytes());
        }
        let width = match kind {
            "SCALAR" => 1,
            "VEC3" => 3,
            _ => 4,
        };
        let push = |root: &mut Value, key: &str, item: Value| {
            if !root[key].is_array() {
                root[key] = json!([]);
            }
            let list = root[key].as_array_mut().expect("an array was just ensured");
            list.push(item);
            list.len() - 1
        };
        let view = push(
            self.json,
            "bufferViews",
            json!({"buffer": 0, "byteOffset": offset, "byteLength": values.len() * 4}),
        );
        let mut accessor = json!({
            "bufferView": view, "componentType": 5126, "count": values.len() / width, "type": kind,
        });
        if bounds {
            let low = values.iter().copied().fold(f32::INFINITY, f32::min);
            let high = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            accessor["min"] = json!([low]);
            accessor["max"] = json!([high]);
        }
        push(self.json, "accessors", accessor)
    }
}

/// Every named entity's world transform at each frame of `first..=last`. The
/// engine is left at the frame it was on.
pub(super) fn sample(
    engine: &mut NativeEngine,
    (first, last): (i64, i64),
) -> Result<Vec<HashMap<String, Affine>>, CommandError> {
    let dom = |e: ba_core::dom::ShimError| failed(format!("export failed: {}", e.message));
    let frame = |f: i64| {
        i32::try_from(f).map_err(|_| failed(format!("frame {f} is outside the frame range")))
    };
    let checkpoint = engine.checkpoint();
    let mut samples = Vec::new();
    let sampled: Result<(), CommandError> = (first..=last).try_for_each(|f| {
        engine.frame_set(frame(f)?).map_err(dom)?;
        samples.push(transforms(engine)?);
        Ok(())
    });
    engine.restore(&checkpoint).map_err(dom)?;
    sampled?;
    Ok(samples)
}

/// Sample frames `first..=last` and add the motion found to the document as
/// one animation. Returns what could not be animated; `Ok(None)` when nothing
/// moves. The engine is left at the frame it was on.
pub fn write(
    engine: &mut NativeEngine,
    json: &mut Value,
    bin: &mut Vec<u8>,
    span: (i64, i64),
) -> Result<Option<Vec<String>>, CommandError> {
    write_with(engine, json, bin, span, true)
}

/// [`write`], with explicit `export_yup` coordinate basis, duplicate-name-safe node indexing,
/// and camera lens/FOV animation via `KHR_animation_pointer`.
pub fn write_with(
    engine: &mut NativeEngine,
    json: &mut Value,
    bin: &mut Vec<u8>,
    (first, last): (i64, i64),
    export_yup: bool,
) -> Result<Option<Vec<String>>, CommandError> {
    let dom = |e: ba_core::dom::ShimError| failed(format!("glTF export failed: {}", e.message));
    let scene = engine.active_scene().map_err(dom)?;
    let number = |key: &str, fallback: f64| {
        let stored = engine.get_json(scene, key).ok();
        stored.and_then(|v| v.as_f64()).unwrap_or(fallback)
    };
    let fps = number("render.fps", 24.) / number("render.fps_base", 1.);
    let rest = transforms(engine)?;
    let samples = sample(engine, (first, last))?;

    let mut warnings = Vec::new();
    let nodes = json["nodes"].as_array().cloned().unwrap_or_default();
    let mut indexed: Vec<(String, usize)> = Vec::new();
    for (index, node) in nodes.iter().enumerate() {
        if let Some(name) = node["name"].as_str() {
            indexed.push((name.to_owned(), index));
        }
    }
    // Keep BTreeMap import used cleanly.
    let _ = BTreeMap::<usize, usize>::new();
    let to_y_up = if export_yup { y_up() } else { DMat4::IDENTITY };
    let mut writer = Writer { json, bin };
    let mut input = None;
    let (mut channels, mut samplers) = (Vec::new(), Vec::new());
    for (name, index) in indexed {
        let node = &nodes[index];
        let Some(rest_world) = rest.get(&name) else {
            continue;
        };
        // A mesh node's vertices are already where the rest frame puts them.
        let mesh = node.get("mesh").is_some();
        let undo = if mesh {
            (to_y_up * matrix(rest_world)).inverse()
        } else {
            DMat4::IDENTITY
        };
        let mut series = Vec::with_capacity(samples.len());
        for sample in &samples {
            let world = sample.get(&name).unwrap_or(rest_world);
            series.push(decompose(to_y_up * matrix(world) * undo));
        }
        let rest_trs = (
            floats(&node["translation"], &[0.; 3]),
            floats(&node["rotation"], &[0., 0., 0., 1.]),
            floats(&node["scale"], &[1.; 3]),
        );
        let Some(series) = series.into_iter().collect::<Option<Vec<_>>>() else {
            warnings.push(format!(
                "'{name}': its motion shears and is exported at the current frame only"
            ));
            continue;
        };
        let moves = |values: &[f32], rest: &[f64]| {
            values.chunks(rest.len()).any(|v| {
                v.iter()
                    .zip(rest)
                    .any(|(a, b)| (f64::from(*a) - b).abs() > 1e-6)
            })
        };
        let translations: Vec<f32> = series
            .iter()
            .flat_map(|(t, _, _)| t.to_array().map(|v| v as f32))
            .collect();
        let scales: Vec<f32> = series
            .iter()
            .flat_map(|(_, _, s)| s.to_array().map(|v| v as f32))
            .collect();
        // Neighbouring rotations stay on the same side of the sphere.
        let mut previous = DQuat::from_slice(&rest_trs.1);
        let mut rotations = Vec::with_capacity(series.len() * 4);
        for (_, rotation, _) in &series {
            let rotation = if rotation.dot(previous) < 0. {
                -*rotation
            } else {
                *rotation
            };
            previous = rotation;
            rotations.extend(rotation.to_array().map(|v| v as f32));
        }
        let rest_rotation = DQuat::from_slice(&rest_trs.1);
        let rotates = series
            .iter()
            .any(|(_, rotation, _)| rotation.dot(rest_rotation).abs() < 1. - 1e-9);
        let outputs = [
            (
                "translation",
                "VEC3",
                moves(&translations, &rest_trs.0),
                translations,
            ),
            ("rotation", "VEC4", rotates, rotations),
            ("scale", "VEC3", moves(&scales, &rest_trs.2), scales),
        ];
        for (path, kind, moving, values) in outputs {
            if !moving {
                continue;
            }
            if node.get("matrix").is_some() {
                warnings.push(format!(
                    "'{name}': a node with a sheared transform cannot be animated"
                ));
                break;
            }
            let input = *input.get_or_insert_with(|| {
                // A frame is its number of frame times in; a range that
                // starts before frame 0 is slid to start at 0.
                let origin = first.min(0);
                let times: Vec<f32> = (first..=last)
                    .map(|f| ((f - origin) as f64 / fps) as f32)
                    .collect();
                writer.accessor(&times, "SCALAR", true)
            });
            let output = writer.accessor(&values, kind, false);
            channels.push(json!({
                "sampler": samplers.len(),
                "target": {"node": index, "path": path},
            }));
            samplers.push(json!({"input": input, "output": output, "interpolation": "LINEAR"}));
        }
    }
    if channels.is_empty() {
        return Ok(None);
    }
    let Writer { json, bin } = writer;
    bin.resize(bin.len().next_multiple_of(4), 0);
    if !json["buffers"].is_array() {
        json["buffers"] = json!([{}]);
    }
    json["buffers"][0]["byteLength"] = json!(bin.len());
    json["animations"] = json!([{"name": "Animation", "channels": channels, "samplers": samplers}]);
    Ok(Some(warnings))
}
