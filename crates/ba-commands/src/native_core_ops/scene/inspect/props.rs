//! Custom properties read from the document: plain values, and values with the UI metadata a
//! control panel shows (bounds, default, subtype, description).

use ba_data_abi::blend::Value as Record;
use serde_json::{Map, Value, json};

const STRING: i64 = 0;
const INT: i64 = 1;
const FLOAT: i64 = 2;
const ARRAY: i64 = 5;
const GROUP: i64 = 6;
const ID: i64 = 7;
const DOUBLE: i64 = 8;
const BOOLEAN: i64 = 10;

/// A finite number, or null: JSON has no other way to say "not a number".
fn number(value: f64) -> Value {
    if value.is_finite() {
        json!(if value == 0.0 { 0.0 } else { value })
    } else {
        Value::Null
    }
}

/// The custom property group of a datablock or a pose bone.
pub(in crate::native_core_ops::scene) fn group(owner: Record<'_>) -> Option<Record<'_>> {
    ["id.properties", "properties", "prop"]
        .into_iter()
        .filter_map(|path| owner.follow(path))
        .find(|root| root.ty() == "IDProperty" && root.int("type") == GROUP)
}

/// The properties of a group, in order.
fn members(group: Record<'_>) -> impl Iterator<Item = Record<'_>> {
    group
        .list("data.group")
        .filter(|prop| prop.ty() == "IDProperty")
}

/// A property of a group by name; None when `group` is not a group.
pub(in crate::native_core_ops::scene) fn child<'a>(
    group: Record<'a>,
    name: &str,
) -> Option<Record<'a>> {
    (group.int("type") == GROUP)
        .then(|| members(group).find(|prop| prop.string("name") == name))
        .flatten()
}

/// A double is stored across the two halves of the property's value.
fn double(prop: Record<'_>) -> f64 {
    let halves = (prop.field("data.val"), prop.field("data.val2"));
    if let (Some(low), Some(high)) = halves
        && let (Ok(low), Ok(high)) = (
            <[u8; 4]>::try_from(low.bytes()),
            <[u8; 4]>::try_from(high.bytes()),
        )
    {
        let mut bits = [0u8; 8];
        bits[..4].copy_from_slice(&low);
        bits[4..].copy_from_slice(&high);
        return f64::from_bits(prop.header().endian.u64(bits));
    }
    f64::from(prop.float("data.val"))
}

/// The value of a numeric property (integer, float, double or boolean), whatever its type.
pub(in crate::native_core_ops::scene) fn scalar(prop: Record<'_>) -> Option<f64> {
    match prop.int("type") {
        INT | BOOLEAN => Some(prop.int("data.val") as f64),
        FLOAT => Some(f64::from(prop.float("data.val"))),
        DOUBLE => Some(double(prop)),
        _ => None,
    }
}

fn text(prop: Record<'_>) -> String {
    let bytes = prop.data("data.pointer").unwrap_or(&[]);
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// How many elements an array property holds.
pub(in crate::native_core_ops::scene) fn array_len(prop: Record<'_>) -> Option<usize> {
    (prop.int("type") == ARRAY)
        .then(|| usize::try_from(prop.int("len")).ok())
        .flatten()
}

/// The elements of an integer, float, double or boolean array.
fn array(prop: Record<'_>) -> Option<Vec<Value>> {
    let len = array_len(prop)?;
    let data = prop.data("data.pointer").unwrap_or(&[]);
    let endian = prop.header().endian;
    let out: Vec<Value> = match prop.int("subtype") {
        INT => data
            .as_chunks::<4>()
            .0
            .iter()
            .take(len)
            .map(|raw| json!(endian.u32(*raw) as i32))
            .collect(),
        FLOAT => data
            .as_chunks::<4>()
            .0
            .iter()
            .take(len)
            .map(|raw| number(f64::from(endian.f32(*raw))))
            .collect(),
        DOUBLE => data
            .as_chunks::<8>()
            .0
            .iter()
            .take(len)
            .map(|raw| number(f64::from_bits(endian.u64(*raw))))
            .collect(),
        BOOLEAN => data
            .iter()
            .take(len)
            .map(|byte| json!(*byte != 0))
            .collect(),
        _ => return None,
    };
    // A length the data does not cover is not an array this can report.
    (out.len() == len).then_some(out)
}

/// The value and type name of a property; None for a kind that has no JSON form here (a
/// nested group, an array of groups).
fn typed(prop: Record<'_>) -> Option<(Value, &'static str)> {
    Some(match prop.int("type") {
        INT => (json!(prop.int("data.val")), "INT"),
        FLOAT => (number(f64::from(prop.float("data.val"))), "FLOAT"),
        DOUBLE => (number(double(prop)), "FLOAT"),
        BOOLEAN => (json!(prop.int("data.val") != 0), "BOOL"),
        STRING => (json!(text(prop)), "STRING"),
        // A datablock pointer: its name, null for an empty one.
        ID => {
            let name = prop
                .get(prop.ptr("data.pointer"))
                .map(|id| id.id_name())
                .filter(|name| !name.is_empty());
            (json!(name), "ID")
        }
        ARRAY => {
            let kind = match prop.int("subtype") {
                INT => "INT_ARRAY",
                FLOAT | DOUBLE => "FLOAT_ARRAY",
                BOOLEAN => "BOOL_ARRAY",
                _ => return None,
            };
            (Value::Array(array(prop)?), kind)
        }
        _ => return None,
    })
}

fn subtype_name(code: i64) -> &'static str {
    match code {
        1 => "UNSIGNED",
        2 => "PERCENTAGE",
        3 => "FACTOR",
        4 => "ANGLE",
        5 => "TIME",
        6 => "DISTANCE",
        7 => "PIXEL",
        8 => "VELOCITY",
        9 => "ACCELERATION",
        10 => "COLOR",
        11 => "COLOR_GAMMA",
        12 => "TRANSLATION",
        13 => "DIRECTION",
        14 => "QUATERNION",
        15 => "EULER",
        16 => "AXISANGLE",
        17 => "XYZ",
        _ => "NONE",
    }
}

/// A float or double member of the UI data.
fn ui_float(ui: Record<'_>, name: &str) -> Option<f64> {
    let field = ui.field(name)?;
    let endian = ui.header().endian;
    match field.bytes().len() {
        8 => Some(f64::from_bits(endian.u64(field.bytes().try_into().ok()?))),
        4 => Some(f64::from(endian.f32(field.bytes().try_into().ok()?))),
        _ => None,
    }
}

/// The property with what its UI data says of it. An unset bound, a non-finite one included,
/// is left out rather than reported as null.
fn with_ui(prop: Record<'_>) -> Option<Value> {
    let (value, type_name) = typed(prop)?;
    let mut entry = Map::new();
    entry.insert("value".into(), value);
    entry.insert("type".into(), json!(type_name));
    let Some(ui) = prop.follow("ui_data").filter(|ui| !ui.ty().is_empty()) else {
        return Some(Value::Object(entry));
    };
    let base = |name: &str| {
        if ui.ty() == "IDPropertyUIData" {
            name.to_string()
        } else {
            format!("base.{name}")
        }
    };
    let description = ui.string(&base("description"));
    if !description.is_empty() {
        entry.insert("description".into(), json!(description));
    }
    entry.insert(
        "subtype".into(),
        json!(subtype_name(ui.int(&base("rna_subtype")))),
    );
    let scalar = !type_name.ends_with("_ARRAY");
    let mut put = |key: &str, value: Value| {
        if !value.is_null() {
            entry.insert(key.into(), value);
        }
    };
    match type_name {
        "FLOAT" | "FLOAT_ARRAY" => {
            for key in ["min", "max", "soft_min", "soft_max", "step"] {
                if let Some(v) = ui_float(ui, key) {
                    put(key, number(v));
                }
            }
            if ui.field("precision").is_some() {
                put("precision", json!(ui.int("precision")));
            }
            if scalar && let Some(v) = ui_float(ui, "default_value") {
                put("default", number(v));
            }
        }
        "INT" | "INT_ARRAY" => {
            for key in ["min", "max", "soft_min", "soft_max", "step"] {
                if ui.field(key).is_some() {
                    put(key, json!(ui.int(key)));
                }
            }
            if scalar && ui.field("default_value").is_some() {
                put("default", json!(ui.int("default_value")));
            }
        }
        _ => {}
    }
    Some(Value::Object(entry))
}

fn collect(owner: Record<'_>, read: fn(Record<'_>) -> Option<Value>) -> Map<String, Value> {
    let mut out = Map::new();
    for prop in group(owner).into_iter().flat_map(|group| members(group)) {
        let name = prop.string("name");
        if name.is_empty() || name == "_RNA_UI" {
            continue;
        }
        if let Some(value) = read(prop) {
            out.insert(name.to_string(), value);
        }
    }
    out
}

/// The owner's custom properties as plain values, by name.
pub(in crate::native_core_ops::scene) fn values(owner: Record<'_>) -> Map<String, Value> {
    collect(owner, |prop| typed(prop).map(|(value, _)| value))
}

/// The owner's custom properties with their type and UI metadata, by name.
pub(in crate::native_core_ops::scene) fn detailed(owner: Record<'_>) -> Map<String, Value> {
    collect(owner, with_ui)
}
