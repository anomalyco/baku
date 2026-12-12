//! Custom-property `extras`: Blender's `generate_extras` without Python.
//!
//! The same blacklist and value conversions as `io_scene_gltf2/blender/com/extras.py`. The
//! caller decides whether `export_extras` is on; this only gathers. Kinds the shim cannot read
//! (ID property groups and string lists) are reported on [`Doc::warnings`] and left out.

use blender_sys::rna::{self, Value as Rna};
use serde_json::{Map, Value, json};

use super::{Doc, R, Result};

/// Custom properties never exported, as in the add-on.
const BLACK_LIST: [&str; 4] = [
    "cycles",
    "cycles_visibility",
    "cycles_curves",
    "glTF2ExportSettings",
];

/// `generate_extras`: the ID properties of `ob` as a JSON object, or `None` when nothing is left.
pub(super) fn extras(doc: &mut Doc, ob: R) -> Result<Option<Value>> {
    let mut extras = Map::new();
    gather(doc, ob, &mut extras, 0)?;
    if let Ok(system) = ob.call("bl_system_properties_get", &[]) {
        gather(doc, system, &mut extras, 0)?;
    }
    Ok((!extras.is_empty()).then_some(Value::Object(extras)))
}

fn gather(doc: &mut Doc, ob: R, extras: &mut Map<String, Value>, depth: usize) -> Result<()> {
    if depth > 16 {
        return Err("custom-property nesting exceeds 16 groups".into());
    }
    let keys = rna::idprop_keys(ob.0).map_err(|e| e.message)?;
    let keys: Vec<String> =
        serde_json::from_str(&keys).map_err(|e| format!("malformed ID property names: {e}"))?;
    for key in keys {
        if BLACK_LIST.contains(&key.as_str()) || key.starts_with("gltf") {
            continue;
        }
        match rna::idprop_get(ob.0, &key) {
            Ok(value) => {
                if let Some(value) = convert(&key, value)? {
                    extras.insert(key, value);
                }
            }
            Err(error) => {
                if let Ok(v) = rna::path_resolve(ob.0, &format!("[{}]", json!(key)), true)
                    && v.tag == rna::HANDLE
                {
                    let mut group = Map::new();
                    gather(doc, R(v.num), &mut group, depth + 1)?;
                    if !group.is_empty() {
                        extras.insert(key, Value::Object(group));
                    }
                    continue;
                }
                doc.warnings.push(format!(
                    "{}: skipped extras '{key}': {}",
                    ob.string("name").unwrap_or_else(|_| "?".into()),
                    error.message
                ));
            }
        }
    }
    Ok(())
}

/// `__to_json_compatible`: `None` drops the property, as does a stored `None`.
fn convert(key: &str, value: Rna) -> Result<Option<Value>> {
    Ok(match value.tag {
        rna::NONE | rna::UNSET => None,
        rna::BOOL => Some(Value::Bool(value.num != 0.)),
        rna::NUMBER => Some(number(key, value.num)?),
        rna::STRING => Some(Value::String(value.text().into_owned())),
        rna::ARRAY => Some(Value::Array(
            value
                .numbers()
                .iter()
                .map(|&number_| number(key, number_))
                .collect::<Result<_>>()?,
        )),
        rna::BOOL_ARRAY => Some(Value::Array(
            value
                .numbers()
                .iter()
                .map(|&number_| Value::Bool(number_ != 0.))
                .collect(),
        )),
        rna::HANDLE => Some(id(value.num)?),
        tag => return Err(format!("extras '{key}': unexpected value kind {tag}")),
    })
}

/// `BlenderJSONEncoder`'s data-block value: `{"name": ..., "type": ...}`.
fn id(handle: f64) -> Result<Value> {
    let element = R(handle).string("name")?;
    let id = (handle as u64 % 65_536) as u32;
    let raw = rna::type_json(id).map_err(|e| e.message)?;
    let ty: Value =
        serde_json::from_str(&raw).map_err(|e| format!("malformed RNA type metadata: {e}"))?;
    Ok(json!({"name": element, "type": ty["name"].as_str().unwrap_or("ID")}))
}

/// A glTF number; the add-on refuses non-finite values when it saves the file.
fn number(key: &str, value: f64) -> Result<Value> {
    if !value.is_finite() {
        return Err(format!("extras '{key}': {value} is not finite"));
    }
    Ok(Value::from(value))
}
