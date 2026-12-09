//! Compact results: what reaches the model by default. A command with a compact form declares
//! `detail` (ba_spec::detail_param, whose text says what it leaves out); without `detail: true`
//! dispatch passes its result through `compact`, which drops what carries no information there:
//! unset values (null, false, empty lists and maps), values equal to their documented default,
//! echoes of the request and listings a dedicated read command gives. Inside script.run calls
//! default to `detail: true`, since their results go to the program, not to the model.

use serde_json::{Map, Value, json};

/// Rows a compact scene.inspect lists when no limit is given.
pub const COMPACT_ROWS: usize = 100;

/// The compact form of `cmd`'s result (unchanged for commands without one).
pub fn compact(cmd: &str, params: &Value, out: &mut Value) {
    let Some(obj) = out.as_object_mut() else {
        return;
    };
    match cmd {
        "scene.inspect" => scene_inspect(obj, params),
        "render.contact_sheet" => contact_sheet(obj, params),
        "render.sequence" => sequence(obj, params),
        _ => {}
    }
}

/// The overview form (no object rows) keeps its grouped sections and only names the rows it
/// left out. A row form has no collection and material lists, no unset camera or world, rows
/// without unset or default fields, and at most COMPACT_ROWS rows unless a limit was given
/// (objects_omitted counts the rest).
fn scene_inspect(obj: &mut Map<String, Value>, params: &Value) {
    if !obj.contains_key("objects") {
        // The overview is already grouped and empty-class free; only the rows are left out,
        // plus any grouped list past its cap (detail: true lists every entry).
        let mut omitted = vec![
            "each object's own row (transform, parent, modifiers, constraints, material slots \
             and custom properties); scene.object_inspect reads one object in depth"
                .to_string(),
        ];
        for (key, what) in [
            ("actions_omitted", "actions"),
            ("materials_omitted", "materials"),
            ("parents_omitted", "parent entries"),
            ("custom_props_omitted", "control objects"),
            ("markers_omitted", "markers"),
        ] {
            if let Some(count) = obj.get(key).and_then(Value::as_i64) {
                omitted.push(format!("{count} {what} past the first 48"));
            }
        }
        more(
            obj,
            &omitted.join("; "),
            "scene.inspect",
            with_detail(params),
        );
        return;
    }
    let lists: Vec<&str> = ["collection", "material"]
        .into_iter()
        .zip(["collections", "materials"])
        .filter(|(_, key)| obj.remove(*key).is_some_and(|v| !is_unset(&v)))
        .map(|(what, _)| what)
        .collect();
    drop_unset(obj, &["camera", "world"]);
    let mut omitted = 0;
    if let Some(Value::Array(rows)) = obj.get_mut("objects") {
        if params.get("limit").is_none() && rows.len() > COMPACT_ROWS {
            omitted = rows.len() - COMPACT_ROWS;
            rows.truncate(COMPACT_ROWS);
        }
        for row in rows.iter_mut().filter_map(Value::as_object_mut) {
            drop_unset(
                row,
                &[
                    "parent",
                    "hide_render",
                    "hide_viewport",
                    "modifiers",
                    "constraints",
                    "materials",
                    "custom_props",
                ],
            );
            drop_default(row, "modifiers_count", &json!(0));
            drop_default(row, "drivers_count", &json!(0));
            transform_defaults(row);
        }
    }
    let mut left_out = Vec::new();
    if !lists.is_empty() {
        left_out.push(format!("the {} list", lists.join(" and the ")));
    }
    if omitted > 0 {
        obj.insert("objects_omitted".into(), json!(omitted));
        left_out.push(format!(
            "{omitted} object rows past the first {COMPACT_ROWS}"
        ));
    }
    if !left_out.is_empty() {
        more(
            obj,
            &left_out.join(" and "),
            "scene.inspect",
            with_detail(params),
        );
    }
}

/// Say what a compact result left out and the exact call that returns it.
fn more(obj: &mut Map<String, Value>, omitted: &str, command: &str, params: Value) {
    obj.insert(
        "more".into(),
        json!({"omitted": omitted, "command": command, "params": params}),
    );
}

/// The request's own params with detail: true.
fn with_detail(params: &Value) -> Value {
    let mut full = params.clone();
    if let Some(map) = full.as_object_mut() {
        map.insert("detail".into(), json!(true));
    }
    full
}

fn transform_defaults(obj: &mut Map<String, Value>) {
    for key in ["location", "rotation_euler", "rotation_degrees"] {
        drop_default(obj, key, &json!([0, 0, 0]));
    }
    drop_default(obj, "scale", &json!([1, 1, 1]));
}

fn contact_sheet(obj: &mut Map<String, Value>, params: &Value) {
    const KEEP: [&str; 12] = [
        "path",
        "preview",
        "cells",
        "source",
        "width",
        "height",
        "cols",
        "rows",
        "frames",
        "elapsed_ms",
        "gpu_wait_ms",
        "warnings",
    ];
    let before = obj.len();
    // What the shot tile cache saved: tiles rendered and reused.
    let cache = obj
        .get("cache")
        .map(|c| json!({"tiles_rendered": c["tiles_rendered"], "tiles_reused": c["tiles_reused"]}));
    obj.retain(|key, _| KEEP.contains(&key.as_str()));
    if let Some(cache) = cache {
        obj.insert("cache".into(), cache);
    }
    drop_unset(obj, &["warnings"]);
    if obj
        .get("gpu_wait_ms")
        .and_then(Value::as_f64)
        .is_some_and(|ms| ms < 1.0)
    {
        obj.remove("gpu_wait_ms");
    }
    if obj.len() < before {
        more(
            obj,
            "render timings, tile layout, sheet statistics, the shot report and the rest of the cache report (labels and per-cell luminance are in cells)",
            "render.contact_sheet",
            with_detail(params),
        );
    }
}

/// render.sequence: no per-frame row (a range of them says the same thing as its count and
/// its directory, and grows with the range) and no per-chunk timing; the frames ba found
/// blank stay, because they are the ones worth looking at.
fn sequence(obj: &mut Map<String, Value>, params: &Value) {
    let before = obj.len();
    let blank: Vec<Value> = obj
        .get("frames")
        .and_then(Value::as_array)
        .map(|rows| {
            rows.iter()
                .filter(|row| row["is_blank"] == json!(true))
                .map(|row| row["frame"].clone())
                .collect()
        })
        .unwrap_or_default();
    obj.remove("frames");
    obj.remove("chunks");
    if !blank.is_empty() {
        obj.insert("blank_frames".into(), json!(blank));
    }
    drop_unset(obj, &["warnings", "video_path"]);
    if obj
        .get("gpu_wait_ms")
        .and_then(Value::as_f64)
        .is_some_and(|ms| ms < 1.0)
    {
        obj.remove("gpu_wait_ms");
    }
    if obj.len() < before {
        more(
            obj,
            "the per-frame rows (frame, path, luminance) and the per-chunk timings",
            "render.sequence",
            with_detail(params),
        );
    }
}

/// Each control without default UI metadata (step 1, subtype NONE, precision 3, soft limits
/// equal to the hard ones, a value equal to the default); no empty lists or echoed object.
pub fn wants_detail(params: &Value) -> bool {
    params.get("detail").and_then(Value::as_bool) == Some(true)
}

/// Remove each of `keys` whose value is null, false, an empty array or an empty object.
pub fn drop_unset(obj: &mut Map<String, Value>, keys: &[&str]) {
    for key in keys {
        if obj.get(*key).is_some_and(is_unset) {
            obj.remove(*key);
        }
    }
}

/// Remove `key` when its value equals `default` (numbers compared by value).
pub fn drop_default(obj: &mut Map<String, Value>, key: &str, default: &Value) {
    if obj.get(key).is_some_and(|value| same(value, default)) {
        obj.remove(key);
    }
}

fn is_unset(value: &Value) -> bool {
    match value {
        Value::Null | Value::Bool(false) => true,
        Value::Array(items) => items.is_empty(),
        Value::Object(map) => map.is_empty(),
        _ => false,
    }
}

fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(x, y)| same(x, y))
        }
        _ => a == b,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn drops_unset_values_and_defaults_only() {
        let mut obj = json!({"a": null, "b": false, "c": [], "d": {}, "e": 0, "f": "", "g": [0.0, 0.0], "h": [1, 0]})
            .as_object()
            .cloned()
            .unwrap();
        drop_unset(&mut obj, &["a", "b", "c", "d", "e", "f"]);
        drop_default(&mut obj, "g", &json!([0, 0]));
        drop_default(&mut obj, "h", &json!([0, 0]));
        assert_eq!(Value::Object(obj), json!({"e": 0, "f": "", "h": [1, 0]}));
        assert!(wants_detail(&json!({"detail": true})));
        assert!(!wants_detail(&json!({})));
    }
}
