use regex_lite::Regex;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// Validate command parameters against the JSON Schema subset used by
/// [`CommandSpec::params_schema`](crate::schema::CommandSpec).
///
/// Returns one human-readable message per problem, each prefixed with the JSON
/// path of the offending value (for example `params.name: missing required parameter`).
/// An empty vector means the parameters are valid.
///
/// Supported keywords: `type` (including unions such as `["string", "null"]`),
/// `required`, `properties`, `additionalProperties` (boolean or schema),
/// `enum`, `const`, `minimum`/`maximum`, `exclusiveMinimum`/`exclusiveMaximum`,
/// `minLength`/`maxLength`, `pattern`, `minItems`/`maxItems`, `uniqueItems`,
/// `items` (schema or tuple), `minProperties`/`maxProperties`, `anyOf`, `oneOf`
/// and `allOf`. Combinators apply together with their sibling keywords, as in
/// JSON Schema. `pattern` is an unanchored regex search, as in JSON Schema; a
/// pattern that does not compile rejects the value.
///
/// Unknown keywords are ignored, so the schema can carry documentation-only
/// annotations (for example `description`) without affecting validation.
pub fn validate_params(params: &Value, schema: &Value) -> Vec<String> {
    let mut errs = Vec::new();
    if !params.is_object() {
        errs.push("params must be a JSON object".to_string());
        return errs;
    }
    validate_value(params, schema, "params", &mut errs);
    errs
}

/// Read unambiguous strings as the type the schema asks for, in place: "true"/"false"/"1"/"0"
/// for a boolean, "110" for an integer, "0.5" for a number, wherever the schema doesn't also
/// accept a string (agents and shells send numbers and flags as text). Anything else is left
/// for [`validate_params`] to refuse with an example.
pub fn coerce_params(params: &mut Value, schema: &Value) {
    let Some(schema) = schema.as_object() else {
        return;
    };
    match params {
        Value::String(text) => {
            let types: Vec<&str> = match schema.get("type") {
                Some(Value::String(name)) => vec![name.as_str()],
                Some(Value::Array(names)) => names.iter().filter_map(Value::as_str).collect(),
                _ => return,
            };
            if types.contains(&"string") {
                return;
            }
            let text = text.trim();
            let read = types.iter().find_map(|name| match *name {
                "boolean" => match text {
                    "true" | "1" => Some(Value::Bool(true)),
                    "false" | "0" => Some(Value::Bool(false)),
                    _ => None,
                },
                "integer" => text.parse::<i64>().ok().map(Value::from),
                "number" => text
                    .parse::<f64>()
                    .ok()
                    .filter(|number| number.is_finite())
                    .and_then(serde_json::Number::from_f64)
                    .map(Value::Number),
                _ => None,
            });
            if let Some(read) = read {
                *params = read;
            }
        }
        Value::Object(object) => {
            let Some(properties) = schema.get("properties").and_then(Value::as_object) else {
                return;
            };
            for (key, child) in object.iter_mut() {
                if let Some(child_schema) = properties.get(key) {
                    coerce_params(child, child_schema);
                }
            }
        }
        Value::Array(items) => {
            if let Some(item_schema) = schema.get("items").filter(|items| items.is_object()) {
                for item in items {
                    coerce_params(item, item_schema);
                }
            }
        }
        _ => {}
    }
}

/// A failed validation, as every entry point reports it (VALIDATION_ERROR).
#[derive(Debug, Clone)]
pub struct Invalid {
    pub message: String,
    pub hint: String,
    /// `{command, errors, fix?}`: `fix` is [`fix_for`]'s answer when it has one.
    pub details: Value,
}

/// [`validate_params`] for command `cmd`, with the message, hint and details every entry point
/// (daemon, job control, CLI) puts in its VALIDATION_ERROR.
pub fn check(cmd: &str, params: &Value, schema: &Value) -> Result<(), Invalid> {
    let errs = validate_params(params, schema);
    if errs.is_empty() {
        return Ok(());
    }
    let fix = fix_for(cmd, params, schema);
    let view_error = matches!(cmd, "render.frame" | "render.contact_sheet")
        && errs.iter().any(|e| e.starts_with("params.view"));
    let hint = match fix.as_ref() {
        None if view_error =>
            "Each view needs a 16-number matrix_world or view_matrix, or distinct location and target arrays of three finite numbers; use a nonzero up vector, lens >= 1 mm and 0.000001 <= clip_start < clip_end.".into(),
        Some(fix) if fix.get("accepted").is_some() => {
            // details.fix.accepted as it is: every parameter name, or every value of an enum.
            let accepted: Vec<String> = fix["accepted"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|value| {
                    value
                        .as_str()
                        .map(str::to_string)
                        .unwrap_or_else(|| compact(value))
                })
                .collect();
            let param = fix["param"].as_str().unwrap_or("the value");
            let declared = schema
                .get("properties")
                .and_then(|properties| properties.get(param.trim_start_matches("params.")))
                .is_some();
            match (declared, accepted.is_empty()) {
                (true, _) => format!(
                    "{param} is not accepted; use one of: {}. Run `ba describe {cmd}` for types and defaults.",
                    accepted.join(", ")
                ),
                (false, true) => format!("{param} is not accepted; '{cmd}' takes no parameters."),
                (false, false) => format!(
                    "{param} is not a parameter of '{cmd}'; its parameters: {}. Run `ba describe {cmd}` for types and defaults.",
                    accepted.join(", ")
                ),
            }
        }
        Some(_) => format!(
            "Retry with details.fix.params (the same call with the names corrected). Run `ba describe {cmd}` for types and defaults."
        ),
        None => format!("Run `ba describe {cmd}` to inspect required fields and types."),
    };
    let mut details = serde_json::json!({"command": cmd, "errors": errs});
    if let Some(fix) = fix {
        details["fix"] = fix;
    }
    Err(Invalid {
        message: format!("Invalid parameters for '{cmd}': {}", errs.join("; ")),
        hint,
        details,
    })
}

/// The fix for invalid `params` as data, when one can be derived from the schema:
/// `{cmd, params}`, the corrected call, when renaming unknown keys to their closest parameter
/// (or moving them into the nested object that declares them) makes the params valid; else
/// `{param, accepted}` for the first unknown key (every parameter name, in the schema's order) or
/// the first value outside an enum (its values).
pub fn fix_for(cmd: &str, params: &Value, schema: &Value) -> Option<Value> {
    let object = params.as_object()?;
    let properties = schema.get("properties").and_then(Value::as_object);
    let unknown: Vec<&String> = object
        .keys()
        .filter(|key| properties.is_none_or(|properties| !properties.contains_key(*key)))
        .collect();
    if schema.get("additionalProperties") == Some(&Value::Bool(false)) && !unknown.is_empty() {
        let mut corrected = object.clone();
        for key in &unknown {
            let value = corrected.remove(*key).unwrap_or(Value::Null);
            if let Some(owner) = nested_owner(properties, key) {
                let nested = corrected
                    .entry(owner.to_string())
                    .or_insert_with(|| Value::Object(Default::default()));
                if let Some(nested) = nested.as_object_mut() {
                    nested.insert((*key).clone(), value);
                    continue;
                }
                return None;
            }
            match similar_params(key, properties, Some(object)).first() {
                Some(name) if !corrected.contains_key(*name) => {
                    corrected.insert(name.to_string(), value);
                }
                _ => {
                    return Some(serde_json::json!({
                        "param": format!("params.{key}"),
                        "accepted": accepted_params(properties),
                    }));
                }
            }
        }
        let corrected = Value::Object(corrected);
        return validate_params(&corrected, schema)
            .is_empty()
            .then(|| serde_json::json!({"cmd": cmd, "params": corrected}));
    }
    for (key, value) in object {
        let Some(values) = properties
            .and_then(|properties| properties.get(key))
            .and_then(|property| property.get("enum"))
            .and_then(Value::as_array)
        else {
            continue;
        };
        if !values.contains(value) {
            return Some(serde_json::json!({"param": format!("params.{key}"), "accepted": values}));
        }
    }
    None
}

/// Every declared parameter name, in the schema's order: what an unknown parameter's error
/// lists as accepted (its hint and details.fix.accepted alike).
pub fn accepted_params(properties: Option<&serde_json::Map<String, Value>>) -> Vec<String> {
    properties
        .map(|properties| properties.keys().cloned().collect())
        .unwrap_or_default()
}

/// A value the schema accepts, for "send …" in a type error: its default, an example from its
/// enum, else one per type.
fn example_value(schema: &serde_json::Map<String, Value>) -> Value {
    if let Some(default) = schema.get("default") {
        return default.clone();
    }
    if let Some(first) = schema
        .get("enum")
        .and_then(Value::as_array)
        .and_then(|e| e.first())
    {
        return first.clone();
    }
    let name = match schema.get("type") {
        Some(Value::String(name)) => name.as_str(),
        Some(Value::Array(names)) => names
            .iter()
            .filter_map(Value::as_str)
            .find(|name| *name != "null")
            .unwrap_or("null"),
        _ => "null",
    };
    let minimum = schema.get("minimum").cloned();
    match name {
        "boolean" => Value::Bool(true),
        "integer" => minimum.filter(Value::is_i64).unwrap_or(Value::from(1)),
        "number" => minimum.unwrap_or(Value::from(1.0)),
        "string" => Value::from("text"),
        "array" => {
            let item = schema
                .get("items")
                .and_then(Value::as_object)
                .map(example_value)
                .unwrap_or(Value::Null);
            Value::Array(vec![item])
        }
        "object" => Value::Object(Default::default()),
        _ => Value::Null,
    }
}

/// The sibling object property whose own properties declare `key`, if any.
fn nested_owner<'a>(
    properties: Option<&'a serde_json::Map<String, Value>>,
    key: &str,
) -> Option<&'a str> {
    properties?.iter().find_map(|(name, schema)| {
        schema
            .get("properties")
            .and_then(Value::as_object)
            .is_some_and(|nested| nested.contains_key(key))
            .then_some(name.as_str())
    })
}

fn validate_value(value: &Value, schema: &Value, path: &str, errs: &mut Vec<String>) {
    let Some(schema_obj) = schema.as_object() else {
        // A non-object schema (for example `true`) permits any value.
        return;
    };

    if let Some(branches) = schema_obj.get("anyOf").and_then(Value::as_array) {
        let matched = branches.iter().any(|branch| {
            let mut branch_errs = Vec::new();
            validate_value(value, branch, path, &mut branch_errs);
            branch_errs.is_empty()
        });
        if !matched {
            errs.push(format!(
                "{path}: value does not match any allowed schema variant"
            ));
        }
    }

    if let Some(branches) = schema_obj.get("oneOf").and_then(Value::as_array) {
        let matches = branches
            .iter()
            .filter(|branch| {
                let mut branch_errs = Vec::new();
                validate_value(value, branch, path, &mut branch_errs);
                branch_errs.is_empty()
            })
            .count();
        if matches != 1 {
            errs.push(format!(
                "{path}: value must match exactly one schema variant (matched {matches})"
            ));
        }
    }

    if let Some(branches) = schema_obj.get("allOf").and_then(Value::as_array) {
        for branch in branches {
            validate_value(value, branch, path, errs);
        }
    }

    if let Some(expected) = schema_obj.get("type")
        && !matches_type(value, expected)
    {
        errs.push(format!(
            "{path}: expected type {}, got {}: send {}",
            describe_expected_type(expected),
            value_type_name(value),
            compact(&example_value(schema_obj))
        ));
        return;
    }

    if let Some(enum_values) = schema_obj.get("enum").and_then(Value::as_array)
        && !enum_values.iter().any(|candidate| candidate == value)
    {
        let allowed = enum_values
            .iter()
            .map(compact)
            .collect::<Vec<_>>()
            .join(", ");
        errs.push(format!(
            "{path}: value {} must be one of [{allowed}]",
            compact(value)
        ));
        return;
    }

    if let Some(expected) = schema_obj.get("const")
        && value != expected
    {
        errs.push(format!("{path}: value must be {}", compact(expected)));
        return;
    }

    if let Some(number) = value.as_f64() {
        check_number_bounds(number, schema_obj, path, errs);
    }

    if let Some(text) = value.as_str() {
        let length = text.chars().count() as u64;
        if let Some(min) = schema_obj.get("minLength").and_then(Value::as_u64)
            && length < min
        {
            errs.push(format!("{path}: string length {length} < minLength {min}"));
        }
        if let Some(max) = schema_obj.get("maxLength").and_then(Value::as_u64)
            && length > max
        {
            errs.push(format!("{path}: string length {length} > maxLength {max}"));
        }
        if let Some(pattern) = schema_obj.get("pattern").and_then(Value::as_str) {
            match pattern_matches(pattern, text) {
                Some(true) => {}
                Some(false) => {
                    errs.push(format!("{path}: string does not match pattern {pattern}"));
                }
                None => errs.push(format!(
                    "{path}: schema pattern {pattern} is not a valid regex"
                )),
            }
        }
    }

    if let Some(items) = value.as_array() {
        check_array_bounds(items, schema_obj, path, errs);
        if let Some(item_schema) = schema_obj.get("items") {
            match item_schema {
                Value::Array(tuple_schemas) => {
                    for (index, (item, item_schema)) in
                        items.iter().zip(tuple_schemas.iter()).enumerate()
                    {
                        validate_value(item, item_schema, &format!("{path}[{index}]"), errs);
                    }
                }
                Value::Object(_) | Value::Bool(_) => {
                    for (index, item) in items.iter().enumerate() {
                        validate_value(item, item_schema, &format!("{path}[{index}]"), errs);
                    }
                }
                _ => {}
            }
        }
    }

    if let Some(object) = value.as_object() {
        check_object_bounds(object, schema_obj, path, errs);
        let properties = schema_obj.get("properties").and_then(Value::as_object);
        if let Some(required) = schema_obj.get("required").and_then(Value::as_array) {
            for key in required.iter().filter_map(Value::as_str) {
                if !object.contains_key(key) {
                    errs.push(format!("{path}.{key}: missing required parameter"));
                }
            }
        }
        let additional = schema_obj.get("additionalProperties");
        for (key, child) in object {
            let child_path = format!("{path}.{key}");
            match properties.and_then(|props| props.get(key)) {
                Some(child_schema) => validate_value(child, child_schema, &child_path, errs),
                None => match additional {
                    Some(Value::Bool(false)) => match nested_owner(properties, key) {
                        // The key belongs to a nested object here (object.create's params): say
                        // where it goes, since "params.light_type" reads like that nested object.
                        Some(owner) if path == "params" => errs.push(format!(
                            "{child_path}: unexpected parameter ({key} is not a top-level \
                             parameter; pass it inside {owner}: {{\"{key}\": ...}})"
                        )),
                        Some(owner) => errs.push(format!(
                            "{child_path}: unexpected parameter (pass it inside {path}.{owner}: \
                             {{\"{key}\": ...}})"
                        )),
                        None => match similar_params(key, properties, Some(object)).as_slice() {
                            [] => errs.push(format!("{child_path}: unexpected parameter")),
                            similar => errs.push(format!(
                                "{child_path}: unexpected parameter (did you mean {}?)",
                                similar.join(" or ")
                            )),
                        },
                    },
                    Some(schema @ Value::Object(_)) => {
                        validate_value(child, schema, &child_path, errs);
                    }
                    Some(Value::Bool(true)) | None => {}
                    Some(_) => {}
                },
            }
        }
    }
}

/// The declared parameters an unexpected `key` probably meant, at most three: close spellings
/// (`frames` -> `frame`; keys of three or more characters), else names sharing a whole word with it (`bounds` -> `include_bounds`,
/// `new_name` -> `name`), else the parameters whose description's first sentence names it
/// (`snapshot` -> `name`, "Snapshot to compare against"). Names in `supplied` (the caller's
/// own params) are never suggested.
pub fn similar_params<'a>(
    key: &str,
    properties: Option<&'a serde_json::Map<String, Value>>,
    supplied: Option<&serde_json::Map<String, Value>>,
) -> Vec<&'a str> {
    let Some(properties) = properties else {
        return Vec::new();
    };
    let unprovided = |name: &String| !supplied.is_some_and(|params| params.contains_key(name));
    let key = key.to_lowercase();
    // One edit per three characters: keys shorter than that (x, y) get no spelling match.
    let limit = key.chars().count() / 3;
    let words = |text: &str| -> Vec<String> {
        text.to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|word| word.len() >= 3)
            .map(str::to_string)
            .collect()
    };
    let key_words = words(&key);
    type Rule<'r> = &'r dyn Fn(&str, &Value) -> bool;
    let rules: [Rule; 3] = [
        &|name, _| limit > 0 && edit_distance(&key, &name.to_lowercase()) <= limit,
        &|name, _| {
            let name_words = words(name);
            name_words.contains(&key) || key_words.contains(&name.to_lowercase())
        },
        &|_, schema| {
            let description = schema
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("");
            let first = description.split(". ").next().unwrap_or("");
            words(first).contains(&key)
        },
    ];
    for rule in rules {
        let mut found: Vec<&str> = properties
            .iter()
            .filter(|(name, schema)| unprovided(name) && rule(name, schema))
            .map(|(name, _)| name.as_str())
            .collect();
        if !found.is_empty() {
            found.truncate(3);
            return found;
        }
    }
    Vec::new()
}

/// Optimal string alignment distance: Levenshtein plus adjacent transpositions ("lfit" -> "lift"
/// is 1).
pub fn edit_distance(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut d = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    for (i, row) in d.iter_mut().enumerate() {
        row[0] = i;
    }
    for (j, cell) in d[0].iter_mut().enumerate() {
        *cell = j;
    }
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            d[i][j] = (d[i - 1][j] + 1)
                .min(d[i][j - 1] + 1)
                .min(d[i - 1][j - 1] + cost);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                d[i][j] = d[i][j].min(d[i - 2][j - 2] + 1);
            }
        }
    }
    d[a.len()][b.len()]
}

/// Unanchored regex search, compiling each distinct pattern once. `None` when the
/// pattern does not compile.
fn pattern_matches(pattern: &str, text: &str) -> Option<bool> {
    static CACHE: OnceLock<Mutex<HashMap<String, Option<Regex>>>> = OnceLock::new();
    let mut cache = CACHE
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    cache
        .entry(pattern.to_string())
        .or_insert_with(|| Regex::new(pattern).ok())
        .as_ref()
        .map(|regex| regex.is_match(text))
}

fn check_number_bounds(
    number: f64,
    schema: &serde_json::Map<String, Value>,
    path: &str,
    errs: &mut Vec<String>,
) {
    if let Some(min) = schema.get("minimum").and_then(Value::as_f64)
        && number < min
    {
        errs.push(format!("{path}: {number} < minimum {min}"));
    }
    if let Some(max) = schema.get("maximum").and_then(Value::as_f64)
        && number > max
    {
        errs.push(format!("{path}: {number} > maximum {max}"));
    }
    if let Some(min) = schema.get("exclusiveMinimum").and_then(Value::as_f64)
        && number <= min
    {
        errs.push(format!("{path}: {number} <= exclusiveMinimum {min}"));
    }
    if let Some(max) = schema.get("exclusiveMaximum").and_then(Value::as_f64)
        && number >= max
    {
        errs.push(format!("{path}: {number} >= exclusiveMaximum {max}"));
    }
}

fn check_array_bounds(
    items: &[Value],
    schema: &serde_json::Map<String, Value>,
    path: &str,
    errs: &mut Vec<String>,
) {
    let length = items.len() as u64;
    if let Some(min) = schema.get("minItems").and_then(Value::as_u64)
        && length < min
    {
        errs.push(format!("{path}: array length {length} < minItems {min}"));
    }
    if let Some(max) = schema.get("maxItems").and_then(Value::as_u64)
        && length > max
    {
        errs.push(format!("{path}: array length {length} > maxItems {max}"));
    }
    if schema.get("uniqueItems").and_then(Value::as_bool) == Some(true) {
        for (index, item) in items.iter().enumerate() {
            if items[..index].iter().any(|previous| previous == item) {
                errs.push(format!("{path}[{index}]: duplicate item (uniqueItems)"));
            }
        }
    }
}

fn check_object_bounds(
    object: &serde_json::Map<String, Value>,
    schema: &serde_json::Map<String, Value>,
    path: &str,
    errs: &mut Vec<String>,
) {
    let length = object.len() as u64;
    if let Some(min) = schema.get("minProperties").and_then(Value::as_u64)
        && length < min
    {
        errs.push(format!(
            "{path}: object has {length} properties < minProperties {min}"
        ));
    }
    if let Some(max) = schema.get("maxProperties").and_then(Value::as_u64)
        && length > max
    {
        errs.push(format!(
            "{path}: object has {length} properties > maxProperties {max}"
        ));
    }
}

fn matches_type(value: &Value, expected: &Value) -> bool {
    match expected {
        Value::String(name) => matches_single_type(value, name),
        Value::Array(names) => names
            .iter()
            .filter_map(Value::as_str)
            .any(|name| matches_single_type(value, name)),
        _ => true,
    }
}

fn matches_single_type(value: &Value, name: &str) -> bool {
    match name {
        "null" => value.is_null(),
        "boolean" => value.is_boolean(),
        "integer" => match value {
            Value::Number(number) => {
                if number.is_i64() || number.is_u64() {
                    true
                } else {
                    number
                        .as_f64()
                        .is_some_and(|n| n.is_finite() && n.fract() == 0.0)
                }
            }
            _ => false,
        },
        "number" => value.is_number(),
        "string" => value.is_string(),
        "array" => value.is_array(),
        "object" => value.is_object(),
        // Unknown type names are treated permissively.
        _ => true,
    }
}

fn describe_expected_type(expected: &Value) -> String {
    match expected {
        Value::String(name) => name.clone(),
        _ => compact(expected),
    }
}

fn value_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(number) if number.is_i64() || number.is_u64() => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn compact(value: &Value) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| value.to_string())
}
