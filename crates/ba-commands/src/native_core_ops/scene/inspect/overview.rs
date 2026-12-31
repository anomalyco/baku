//! scene.inspect's grouped sections: the engine's structural walk of the file, shaped, with
//! the scene's output settings, markers and shots read from the document.

use super::{
    MAX_FRAME, as_vec3, r5, require_numbers, round_json_value, round_vec3, scene_record,
    zero_null_elements,
};
use crate::native_core_ops::support::shim;
use crate::shots::{Marker, Shot, resolve_shots};
use ba_data_abi::blend::Value as Record;
use ba_core::dom::NativeEngine;
use ba_core::engine_abi::CommandError;
use serde_json::{Map, Value, json};
use std::collections::{HashMap, HashSet};

/// Nest the walk's breadth-first collection list (each node with its parent).
fn collection_tree(flat: Vec<Value>) -> Vec<Value> {
    // A node's parent is the first node of that name ahead of it in the list.
    let mut first: HashMap<String, usize> = HashMap::new();
    let mut parents: Vec<Option<usize>> = Vec::with_capacity(flat.len());
    let mut nodes: Vec<Value> = Vec::with_capacity(flat.len());
    for (index, mut node) in flat.into_iter().enumerate() {
        let parent = node.get("parent").and_then(Value::as_str);
        parents.push(parent.and_then(|parent| first.get(parent).copied()));
        if let Some(name) = node["name"].as_str() {
            first.entry(name.to_string()).or_insert(index);
        }
        if let Some(map) = node.as_object_mut() {
            map.remove("parent");
            if map.get("objects").and_then(Value::as_i64) == Some(0) {
                map.remove("objects");
            }
            if map
                .get("names")
                .and_then(Value::as_object)
                .is_some_and(Map::is_empty)
            {
                map.remove("names");
            }
        }
        nodes.push(node);
    }
    // Deepest first, so a node already carries its own children when it is attached.
    let mut children: Vec<Vec<Value>> = vec![Vec::new(); nodes.len()];
    let mut roots: Vec<Value> = Vec::new();
    while let Some(mut node) = nodes.pop() {
        let mut own = std::mem::take(&mut children[nodes.len()]);
        own.reverse();
        if !own.is_empty()
            && let Some(map) = node.as_object_mut()
        {
            map.insert("children".into(), Value::Array(own));
        }
        match parents[nodes.len()] {
            Some(parent) => children[parent].push(node),
            // A root, or a parent the walk did not reach: keep the node rather than drop it.
            None => roots.push(node),
        }
    }
    roots.reverse();
    roots
}

/// An anchor as the overview reports it: its name with the value and type of its "anchor"
/// property, without the UI-only metadata a control panel needs.
fn shape_anchors(anchors: &mut Value) {
    for entry in anchors
        .as_array_mut()
        .into_iter()
        .flatten()
        .filter_map(Value::as_object_mut)
    {
        let Some(anchor) = entry.remove("anchor") else {
            continue;
        };
        for key in ["value", "type"] {
            if let Some(value) = anchor.get(key) {
                entry.insert(key.into(), value.clone());
            }
        }
    }
}

/// An object whose only custom property is its "anchor" is an anchor and is listed once,
/// under `anchors`; one that carries more keeps its whole control panel in `custom_props`.
fn drop_anchor_only_controls(controls: &mut Value) {
    let Some(items) = controls.as_array_mut() else {
        return;
    };
    items.retain(|entry| {
        entry
            .get("props")
            .and_then(Value::as_object)
            .is_none_or(|props| props.keys().any(|key| key != "anchor"))
    });
}

/// Bounds this far out are "no limit" sentinels, not a range an agent can drive.
const NO_BOUND: f64 = 1e30;

/// A control property as the overview reports it: what it takes to drive it (value, bounds,
/// default, description, subtype), without the UI-only step and precision, without soft
/// bounds that repeat the hard ones, without an unset bound and without a default that
/// repeats the value.
fn shape_control_props(props: &mut Value) {
    let Some(props) = props.as_object_mut() else {
        return;
    };
    for prop in props.values_mut().filter_map(Value::as_object_mut) {
        prop.remove("step");
        prop.remove("precision");
        if prop.get("subtype").and_then(Value::as_str) == Some("NONE") {
            prop.remove("subtype");
        }
        if prop.get("type").and_then(Value::as_str) == Some("FLOAT") {
            prop.remove("type");
        }
        for (soft, hard) in [("soft_min", "min"), ("soft_max", "max")] {
            if prop.get(soft) == prop.get(hard) {
                prop.remove(soft);
            }
        }
        for key in ["min", "max", "soft_min", "soft_max"] {
            if prop
                .get(key)
                .and_then(Value::as_f64)
                .is_some_and(|v| v.abs() >= NO_BOUND)
            {
                prop.remove(key);
            }
        }
        if prop.get("default") == prop.get("value") {
            prop.remove("default");
        }
    }
}

/// Drop the nulls a shaped section carries (an unbound marker's camera). A property's or an
/// anchor's `value` stays: null is what an empty datablock pointer holds.
pub(super) fn drop_unset_deep(value: &mut Value) {
    match value {
        Value::Array(items) => items.iter_mut().for_each(drop_unset_deep),
        Value::Object(fields) => {
            fields.retain(|key, v| key == "value" || !v.is_null());
            fields.values_mut().for_each(drop_unset_deep);
        }
        _ => {}
    }
}

/// The render output's file format by its RNA name.
fn image_format(code: i64) -> Option<&'static str> {
    Some(match code {
        0 => "TARGA",
        1 => "IRIS",
        4 => "JPEG",
        14 => "TARGA_RAW",
        17 => "PNG",
        20 => "BMP",
        21 => "HDR",
        22 => "TIFF",
        23 => "OPEN_EXR",
        24 => "FFMPEG",
        26 => "CINEON",
        27 => "DPX",
        28 => "OPEN_EXR_MULTILAYER",
        30 => "JPEG2000",
        35 => "WEBP",
        _ => return None,
    })
}

/// Where a render would be written; only what is set.
fn output_settings(scene: Record<'_>) -> Map<String, Value> {
    let mut output = Map::new();
    let path = scene.string("r.pic");
    if !path.is_empty() {
        output.insert("path".into(), json!(path));
    }
    if let Some(format) = image_format(scene.int("r.im_format.imtype")) {
        output.insert("format".into(), json!(format));
    }
    if scene.int("r.alphamode") & 1 != 0 {
        output.insert("film_transparent".into(), json!(true));
    }
    output
}

/// Every timeline marker of the scene, in list order.
fn markers(scene: Record<'_>) -> Vec<Marker> {
    scene
        .list("markers")
        .enumerate()
        .map(|(index, marker)| Marker {
            index,
            name: marker.string("name").to_string(),
            frame: marker.int("frame") as i32,
            camera: marker
                .follow("camera")
                .map(|camera| camera.id_name().to_string())
                .filter(|name| !name.is_empty()),
        })
        .collect()
}

/// The shots the camera-bound markers define over `start..=end`. A marker whose camera is
/// hidden for render, or gone, takes no part.
fn shots(
    engine: &NativeEngine,
    scene: Record<'_>,
    markers: &[Marker],
    start: i64,
    end: i64,
) -> Vec<Shot> {
    if markers.iter().all(|marker| marker.camera.is_none()) {
        return Vec::new();
    }
    let rendered: HashSet<String> = engine
        .document()
        .objects()
        .filter(|object| !object.hide_render)
        .map(|object| object.name)
        .collect();
    let hidden = |camera: &str| !rendered.contains(camera);
    // A file can hold any range; the timeline does not, and every frame of it is visited.
    let frame = |frame: i64| frame.clamp(-MAX_FRAME, MAX_FRAME) as i32;
    let (start, end) = (frame(start), frame(end));
    // The scene-time factor, as frame remapping stores it: new over old.
    let (new, old) = (scene.int("r.images"), scene.int("r.framapto"));
    let frame_len = if scene.field("r.images").is_some() && old > 0 {
        new as f32 / old as f32
    } else {
        1.0
    };
    resolve_shots(markers, hidden, start, end, frame_len).0
}

/// The overview's grouped sections: the structural walk, shaped and without its empty
/// classes, plus the scene's output settings, markers and shots. `objects` are the scene's
/// rows, for the local transform and parent of each camera and light.
pub(super) fn sections(
    engine: &NativeEngine,
    scene: &mut Map<String, Value>,
    objects: &[Value],
    compact: bool,
) -> Result<(), CommandError> {
    let frame_start = scene
        .get("frame_start")
        .and_then(Value::as_i64)
        .unwrap_or(1);
    let frame_end = scene
        .get("frame_end")
        .and_then(Value::as_i64)
        .unwrap_or(250);
    let mut raw = engine.inspect_overview().map_err(shim)?;
    let mut out = Map::new();
    if let Some(map) = raw.as_object_mut() {
        // The walk and the rows list objects in the same order: join by object name.
        for (key, kind) in [("cameras", "CAMERA"), ("lights", "LIGHT")] {
            if let Some(items) = map.get_mut(key).and_then(Value::as_array_mut) {
                let mut rows = objects.iter().filter(|row| row["type"] == kind);
                for item in items {
                    if let Some(row) = rows.find(|row| row["name"] == item["name"]) {
                        for field in ["location", "rotation_euler"] {
                            if let Some(v) = as_vec3(&row[field]) {
                                item[field] = round_vec3(v);
                            }
                        }
                        item["parent"] = row["parent"].clone();
                    }
                }
            }
        }
        if let Some(anchors) = map.get_mut("anchors") {
            shape_anchors(anchors);
        }
        let mut controls = map
            .remove("custom_props")
            .unwrap_or_else(|| Value::Array(Vec::new()));
        drop_anchor_only_controls(&mut controls);
        for (key, value) in std::mem::take(map) {
            let empty = match &value {
                Value::Array(items) => items.is_empty(),
                Value::Object(fields) => fields.is_empty(),
                _ => false,
            };
            if !empty {
                out.insert(key, value);
            }
        }
        if controls.as_array().is_some_and(|items| !items.is_empty()) {
            out.insert("custom_props".into(), controls);
        }
    }
    let record = scene_record(engine)?;
    let output = output_settings(record);
    if !output.is_empty() {
        out.insert("output".into(), Value::Object(output));
    }
    // Only a non-integer frame rate needs its base (fps 24000 with base 1001 is 23.976).
    let base = f64::from(record.float("r.frs_sec_base"));
    if base.is_finite() && base > 0.0 && (base - 1.0).abs() > 1e-6 {
        out.insert("fps_base".into(), json!(r5(base)));
    }
    let markers = markers(record);
    if !markers.is_empty() {
        out.insert(
            "markers".into(),
            json!(markers.iter().map(Marker::to_json).collect::<Vec<_>>()),
        );
    }
    let shots = shots(engine, record, &markers, frame_start, frame_end);
    if !shots.is_empty() {
        out.insert(
            "shots".into(),
            json!(shots.iter().map(Shot::to_json).collect::<Vec<_>>()),
        );
    }
    for entry in out
        .get_mut("custom_props")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
    {
        if let Some(props) = entry.get_mut("props") {
            shape_control_props(props);
        }
    }
    for control in out
        .get_mut("armatures")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
        .filter_map(|arm| arm.get_mut("controls"))
        .filter_map(Value::as_array_mut)
        .flatten()
    {
        if let Some(props) = control.get_mut("props") {
            shape_control_props(props);
        }
    }
    require_numbers(out.get_mut("actions"), &["frame_start", "frame_end"]);
    let mut sections = Value::Object(out);
    round_json_value(&mut sections);
    drop_unset_deep(&mut sections);
    zero_null_elements(&mut sections);
    if let Value::Object(sections) = sections {
        scene.extend(sections);
    }
    if compact {
        // Budget the flat walk: even one root can contain the entire file.
        crate::compact::bound_overview(scene);
    }
    if let Some(Value::Array(flat)) = scene.remove("collections") {
        scene.insert("collections".into(), Value::Array(collection_tree(flat)));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_core_ops::testkit::Harness;

    #[test]
    fn shots_stay_on_the_timeline_whatever_range_a_file_holds() {
        let h = Harness::factory();
        let scene = scene_record(&h.engine).expect("scene");
        let markers = [
            Marker {
                index: 0,
                name: "Wide".into(),
                frame: 1,
                camera: Some("Camera".into()),
            },
            Marker {
                index: 1,
                name: "Loose".into(),
                frame: i32::MAX,
                camera: None,
            },
        ];
        let limit = MAX_FRAME as i32;
        for (start, end) in [
            (-1_100_000_000, 1_100_000_000),
            (0, i64::from(i32::MAX)),
            (i64::MIN, i64::MAX),
        ] {
            let shots = shots(&h.engine, scene, &markers, start, end);
            assert_eq!(shots.len(), 1);
            assert_eq!(shots[0].start, start.clamp(-MAX_FRAME, MAX_FRAME) as i32);
            assert_eq!(shots[0].end, limit);
            // The row counts its frames without overflowing.
            let row = shots[0].to_json();
            assert_eq!(
                row["frame_count"],
                i64::from(shots[0].end) - i64::from(shots[0].start) + 1
            );
        }
        // An inverted range has no frames, and so no shots.
        assert!(shots(&h.engine, scene, &markers, 10, 1).is_empty());
    }

    #[test]
    fn a_long_chain_of_collections_nests_in_order() {
        let count = 50_000;
        let flat: Vec<Value> = (0..count)
            .map(|index| {
                let parent = (index > 0).then(|| format!("C{}", (index - 1) / 2));
                json!({"name": format!("C{index}"), "parent": parent, "objects": 0, "names": {}})
            })
            .collect();
        let roots = collection_tree(flat);
        assert_eq!(roots.len(), 1);
        assert_eq!(roots[0]["name"], "C0");
        // Each node holds its two children, in the list's order, all the way down.
        let mut node = &roots[0];
        let mut index = 0;
        while let Some(children) = node.get("children").and_then(Value::as_array) {
            let names: Vec<&str> = children.iter().filter_map(|c| c["name"].as_str()).collect();
            let expected: Vec<String> = [2 * index + 1, 2 * index + 2]
                .into_iter()
                .filter(|child| *child < count)
                .map(|child| format!("C{child}"))
                .collect();
            assert_eq!(names, expected);
            index = 2 * index + 2;
            node = children.last().expect("child");
        }
        assert!(index >= count / 2, "the walk reached the leaves");
        // A parent the list never names keeps its node at the top.
        let stray = collection_tree(vec![
            json!({"name": "A", "parent": null}),
            json!({"name": "B", "parent": "Gone"}),
        ]);
        assert_eq!(
            stray,
            json!([{"name": "A"}, {"name": "B"}])
                .as_array()
                .expect("list")
                .clone()
        );
    }
}
