//! Shared helpers for the command specification and MCP properties (see tear/PROPERTIES.md).
//!
//! - [valid] turns a command's params schema (the JSON Schema subset the command specification uses) into a
//!   tear-pbt generator of params that conform to it, composed recursively so values shrink.
//! - [conforms] is an independent conformance check with standard JSON Schema semantics: keywords
//!   next to `anyOf`/`oneOf` apply as well as the chosen branch.
//! - [mutation_sites] lists every single-violation mutation of a valid value, each with the error
//!   path `validate_params` should name. Inside `anyOf`/`oneOf` that is the path of the
//!   outermost combinator, since the validator cannot know which branch was meant.
#![allow(dead_code)]

use serde_json::{Map, Number, Value, json};
use tear_pbt::prelude::*;

/// Keywords the generator, checker and mutator understand. Every keyword in a registered schema
/// must be here or in [ANNOTATIONS] (checked by a test), so a new keyword is not silently skipped.
pub const SUPPORTED_KEYWORDS: &[&str] = &[
    "type",
    "properties",
    "required",
    "additionalProperties",
    "enum",
    "const",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minLength",
    "maxLength",
    "pattern",
    "minItems",
    "maxItems",
    "items",
    "uniqueItems",
    "minProperties",
    "maxProperties",
    "anyOf",
    "oneOf",
    "allOf",
];

/// Documentation-only keywords; they never affect validation.
pub const ANNOTATIONS: &[&str] = &["description", "default", "title", "examples", "deprecated"];

const HEX_COLOR: &str = "^#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$";

/// The error path at the start of a `validate_params` message (`params.a.b: ...`).
pub fn error_path(message: &str) -> Option<&str> {
    message.split_once(": ").map(|(path, _)| path)
}

fn pattern_matches(pattern: &str, text: &str) -> bool {
    match pattern {
        HEX_COLOR => text.strip_prefix('#').is_some_and(|hex| {
            (hex.len() == 6 || hex.len() == 8) && hex.chars().all(|c| c.is_ascii_hexdigit())
        }),
        other => panic!("schema pattern {other:?} has no matcher in tear/tests/support; add one"),
    }
}

fn pattern_gen(pattern: &str) -> Gen<String> {
    match pattern {
        HEX_COLOR => {
            let hex = r#gen::constant_from("0123456789abcdefABCDEF".chars().collect::<Vec<_>>());
            r#gen::bool().flat_map(move |eight| {
                r#gen::vec(hex.clone(), if eight { 8 } else { 6 })
                    .map(|chars| format!("#{}", chars.into_iter().collect::<String>()))
            })
        }
        other => panic!("schema pattern {other:?} has no generator in tear/tests/support; add one"),
    }
}

fn number(value: f64) -> Value {
    Number::from_f64(value).map_or(Value::Null, Value::Number)
}

/// Any JSON value: nested arrays and objects of scalars, including extreme numbers.
pub fn any_json() -> Gen<Value> {
    let leaf = r#gen::one_of([
        r#gen::constant(Value::Null),
        r#gen::bool().map(Value::Bool),
        r#gen::i64_range(i64::MIN..=i64::MAX).map(Value::from),
        r#gen::u64_range(0..=u64::MAX).map(Value::from),
        r#gen::f64().map(number),
        r#gen::string().max_len(12).map(Value::String),
    ]);
    r#gen::recursive(leaf, |child| {
        r#gen::one_of([
            r#gen::vec(child.clone(), 0..=4).map(Value::Array),
            r#gen::vec(r#gen::tuple((r#gen::string().max_len(6), child)), 0..=4)
                .map(|entries| Value::Object(entries.into_iter().collect())),
        ])
    })
}

/// Draws each generator in order (a fixed-shape sequence that shrinks element-wise).
fn seq<T: 'static>(gens: Vec<Gen<T>>) -> Gen<Vec<T>> {
    Gen::from_fn(move |src| gens.iter().map(|g| g.draw(src)).collect())
}

fn merge(base: &Map<String, Value>, branch: &Value) -> Value {
    let mut out = base.clone();
    if let Some(branch) = branch.as_object() {
        for (key, value) in branch {
            match (key.as_str(), out.get_mut(key)) {
                ("required", Some(Value::Array(existing))) => {
                    for item in value.as_array().into_iter().flatten() {
                        if !existing.contains(item) {
                            existing.push(item.clone());
                        }
                    }
                }
                ("properties", Some(Value::Object(existing))) => {
                    for (name, schema) in value.as_object().into_iter().flatten() {
                        existing.insert(name.clone(), schema.clone());
                    }
                }
                _ => {
                    out.insert(key.clone(), value.clone());
                }
            }
        }
    }
    Value::Object(out)
}

fn schema_types(schema: &Map<String, Value>) -> Vec<String> {
    match schema.get("type") {
        Some(Value::String(name)) => return vec![name.clone()],
        Some(Value::Array(names)) => {
            return names
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect();
        }
        _ => {}
    }
    let has = |keys: &[&str]| keys.iter().any(|k| schema.contains_key(*k));
    if has(&[
        "properties",
        "required",
        "additionalProperties",
        "minProperties",
        "maxProperties",
    ]) {
        vec!["object".into()]
    } else if has(&["items", "minItems", "maxItems", "uniqueItems"]) {
        vec!["array".into()]
    } else if has(&["minLength", "maxLength", "pattern"]) {
        vec!["string".into()]
    } else if has(&["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"]) {
        vec!["number".into()]
    } else {
        Vec::new()
    }
}

/// Params (or any value) conforming to schema, as a shrinking tear-pbt generator.
pub fn valid(schema: &Value) -> Gen<Value> {
    let check = schema.clone();
    raw_valid(schema).filter_with_tries(64, move |value| conforms(value, &check))
}

fn raw_valid(schema: &Value) -> Gen<Value> {
    let Some(obj) = schema.as_object() else {
        return any_json();
    };
    if let Some(value) = obj.get("const") {
        return r#gen::constant(value.clone());
    }
    for combinator in ["anyOf", "oneOf"] {
        if let Some(Value::Array(branches)) = obj.get(combinator) {
            let mut siblings = obj.clone();
            siblings.remove(combinator);
            let gens: Vec<Gen<Value>> = branches
                .iter()
                .map(|b| valid(&merge(&siblings, b)))
                .collect();
            return r#gen::one_of(gens);
        }
    }
    if let Some(Value::Array(all)) = obj.get("allOf") {
        let mut rest = obj.clone();
        rest.remove("allOf");
        let merged = all.iter().fold(Value::Object(rest), |acc, b| {
            merge(acc.as_object().expect("merge keeps objects"), b)
        });
        return raw_valid(&merged);
    }
    if let Some(Value::Array(values)) = obj.get("enum") {
        return r#gen::constant_from(values.clone());
    }
    let types = schema_types(obj);
    if types.is_empty() {
        return any_json();
    }
    r#gen::one_of(types.iter().map(|t| typed(t, obj)).collect::<Vec<_>>())
}

fn f64_key(schema: &Map<String, Value>, key: &str) -> Option<f64> {
    schema.get(key).and_then(Value::as_f64)
}

fn usize_key(schema: &Map<String, Value>, key: &str) -> Option<usize> {
    schema.get(key).and_then(Value::as_u64).map(|n| n as usize)
}

/// Integer bounds of a schema, or None when no integer satisfies them.
fn integer_bounds(schema: &Map<String, Value>) -> Option<(i64, i64)> {
    let mut lo = i64::MIN as f64;
    let mut hi = i64::MAX as f64;
    if let Some(m) = f64_key(schema, "minimum") {
        lo = lo.max(m.ceil());
    }
    if let Some(m) = f64_key(schema, "exclusiveMinimum") {
        lo = lo.max(m.floor() + 1.0);
    }
    if let Some(m) = f64_key(schema, "maximum") {
        hi = hi.min(m.floor());
    }
    if let Some(m) = f64_key(schema, "exclusiveMaximum") {
        hi = hi.min(m.ceil() - 1.0);
    }
    (lo <= hi).then_some((lo as i64, hi as i64))
}

fn typed(name: &str, schema: &Map<String, Value>) -> Gen<Value> {
    match name {
        "null" => r#gen::constant(Value::Null),
        "boolean" => r#gen::bool().map(Value::Bool),
        "integer" => {
            let (lo, hi) = integer_bounds(schema).expect("schema admits no integer");
            let ints = r#gen::i64_range(lo..=hi);
            // JSON integers may also be written as integral floats (3.0); the validator accepts them.
            r#gen::frequency([
                (6, ints.clone().map(Value::from)),
                (
                    1,
                    ints.filter(|n| n.unsigned_abs() < (1 << 53))
                        .map(|n| number(n as f64)),
                ),
            ])
        }
        "number" => {
            let lo = f64_key(schema, "minimum")
                .or(f64_key(schema, "exclusiveMinimum"))
                .unwrap_or(-1e15);
            let hi = f64_key(schema, "maximum")
                .or(f64_key(schema, "exclusiveMaximum"))
                .unwrap_or(1e15);
            let floats = r#gen::f64_range(lo..=hi).map(number);
            match integer_bounds(schema) {
                Some((ilo, ihi)) if ilo.max(-(1 << 53)) <= ihi.min(1 << 53) => r#gen::one_of([
                    floats,
                    r#gen::i64_range(ilo.max(-(1 << 53))..=ihi.min(1 << 53)).map(Value::from),
                ]),
                _ => floats,
            }
        }
        "string" => {
            let min = usize_key(schema, "minLength").unwrap_or(0);
            let max = usize_key(schema, "maxLength").unwrap_or(min + 16);
            match schema.get("pattern").and_then(Value::as_str) {
                Some(pattern) => pattern_gen(pattern).map(Value::String),
                None => r#gen::string().min_len(min).max_len(max).map(Value::String),
            }
        }
        "array" => {
            let min = usize_key(schema, "minItems").unwrap_or(0);
            let max = usize_key(schema, "maxItems").map_or(min + 4, |m| m.min(min + 6));
            match schema.get("items") {
                Some(Value::Array(tuple)) => {
                    let tuple: Vec<Gen<Value>> = tuple.iter().map(valid).collect();
                    r#gen::usize_range(min..=max).flat_map(move |n| {
                        let gens = (0..n)
                            .map(|i| tuple.get(i).cloned().unwrap_or_else(any_json))
                            .collect();
                        seq(gens).map(Value::Array)
                    })
                }
                Some(items) => r#gen::vec(valid(items), min..=max).map(Value::Array),
                None => r#gen::vec(any_json(), min..=max).map(Value::Array),
            }
        }
        "object" => object_gen(schema),
        // Unknown type names are permissive in the validator; any value will do.
        _ => any_json(),
    }
}

fn object_gen(schema: &Map<String, Value>) -> Gen<Value> {
    let empty = Map::new();
    let props = schema
        .get("properties")
        .and_then(Value::as_object)
        .unwrap_or(&empty);
    let required: Vec<String> = schema
        .get("required")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_string)
        .collect();
    let mut fields: Vec<Gen<Option<(String, Value)>>> = Vec::new();
    for (key, sub) in props {
        let key = key.clone();
        let value = valid(sub);
        fields.push(if required.contains(&key) {
            value.map(move |v| Some((key.clone(), v)))
        } else {
            r#gen::option(value).map(move |v| v.map(|v| (key.clone(), v)))
        });
    }
    for key in required.iter().filter(|k| !props.contains_key(*k)) {
        let key = key.clone();
        fields.push(any_json().map(move |v| Some((key.clone(), v))));
    }
    let extra_key = r#gen::alphanumeric()
        .min_len(1)
        .max_len(8)
        .map(|k| format!("x_{k}"));
    let extras = match schema.get("additionalProperties") {
        Some(Value::Bool(false)) => r#gen::constant(Vec::new()),
        Some(sub @ Value::Object(_)) => r#gen::vec(r#gen::tuple((extra_key, valid(sub))), 0..=3),
        _ => r#gen::vec(r#gen::tuple((extra_key, any_json())), 0..=2),
    };
    let fields = seq(fields);
    Gen::from_fn(move |src| {
        let mut out = Map::new();
        for (key, value) in fields.draw(src)?.into_iter().flatten() {
            out.insert(key, value);
        }
        for (key, value) in extras.draw(src)? {
            out.entry(key).or_insert(value);
        }
        Ok(Value::Object(out))
    })
}

fn type_matches(value: &Value, name: &str) -> bool {
    match name {
        "null" => value.is_null(),
        "boolean" => value.is_boolean(),
        "integer" => match value {
            Value::Number(n) => {
                n.is_i64()
                    || n.is_u64()
                    || n.as_f64()
                        .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
            }
            _ => false,
        },
        "number" => value.is_number(),
        "string" => value.is_string(),
        "array" => value.is_array(),
        "object" => value.is_object(),
        _ => true,
    }
}

fn types_match(value: &Value, expected: &Value) -> bool {
    match expected {
        Value::String(name) => type_matches(value, name),
        Value::Array(names) => names
            .iter()
            .filter_map(Value::as_str)
            .any(|n| type_matches(value, n)),
        _ => true,
    }
}

/// Whether value conforms to schema (standard JSON Schema semantics for the command specification subset).
pub fn conforms(value: &Value, schema: &Value) -> bool {
    let Some(s) = schema.as_object() else {
        return schema != &Value::Bool(false);
    };
    if let Some(Value::Array(b)) = s.get("anyOf")
        && !b.iter().any(|b| conforms(value, b))
    {
        return false;
    }
    if let Some(Value::Array(b)) = s.get("oneOf")
        && b.iter().filter(|b| conforms(value, b)).count() != 1
    {
        return false;
    }
    if let Some(Value::Array(b)) = s.get("allOf")
        && !b.iter().all(|b| conforms(value, b))
    {
        return false;
    }
    if let Some(t) = s.get("type")
        && !types_match(value, t)
    {
        return false;
    }
    if let Some(Value::Array(e)) = s.get("enum")
        && !e.contains(value)
    {
        return false;
    }
    if let Some(c) = s.get("const")
        && c != value
    {
        return false;
    }
    if let Some(n) = value.as_f64() {
        let fails =
            |key: &str, bad: fn(f64, f64) -> bool| f64_key(s, key).is_some_and(|b| bad(n, b));
        if fails("minimum", |n, b| n < b)
            || fails("maximum", |n, b| n > b)
            || fails("exclusiveMinimum", |n, b| n <= b)
            || fails("exclusiveMaximum", |n, b| n >= b)
        {
            return false;
        }
    }
    if let Some(text) = value.as_str() {
        let len = text.chars().count();
        if usize_key(s, "minLength").is_some_and(|m| len < m)
            || usize_key(s, "maxLength").is_some_and(|m| len > m)
        {
            return false;
        }
        if let Some(p) = s.get("pattern").and_then(Value::as_str)
            && !pattern_matches(p, text)
        {
            return false;
        }
    }
    if let Some(items) = value.as_array() {
        if usize_key(s, "minItems").is_some_and(|m| items.len() < m)
            || usize_key(s, "maxItems").is_some_and(|m| items.len() > m)
        {
            return false;
        }
        if s.get("uniqueItems") == Some(&Value::Bool(true))
            && items
                .iter()
                .enumerate()
                .any(|(i, item)| items[..i].contains(item))
        {
            return false;
        }
        let items_ok = match s.get("items") {
            Some(Value::Array(tuple)) => items
                .iter()
                .zip(tuple)
                .all(|(item, sub)| conforms(item, sub)),
            Some(sub) => items.iter().all(|item| conforms(item, sub)),
            None => true,
        };
        if !items_ok {
            return false;
        }
    }
    if let Some(obj) = value.as_object() {
        if usize_key(s, "minProperties").is_some_and(|m| obj.len() < m)
            || usize_key(s, "maxProperties").is_some_and(|m| obj.len() > m)
        {
            return false;
        }
        if s.get("required")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .any(|k| !obj.contains_key(k))
        {
            return false;
        }
        let props = s.get("properties").and_then(Value::as_object);
        for (key, child) in obj {
            let ok = match props.and_then(|p| p.get(key)) {
                Some(sub) => conforms(child, sub),
                None => s
                    .get("additionalProperties")
                    .is_none_or(|ap| conforms(child, ap)),
            };
            if !ok {
                return false;
            }
        }
    }
    true
}

#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    Key(String),
    Index(usize),
}

#[derive(Clone, Debug)]
pub enum Op {
    Replace(Value),
    Remove(String),
    Insert(String, Value),
}

/// One violation: what to do where, and the error path the validator should name.
#[derive(Clone, Debug)]
pub struct Mutation {
    pub kind: &'static str,
    pub expected_path: String,
    pub location: Vec<Step>,
    pub op: Op,
}

pub fn apply(params: &Value, mutation: &Mutation) -> Value {
    let mut out = params.clone();
    let mut node = &mut out;
    for step in &mutation.location {
        node = match step {
            Step::Key(k) => node.get_mut(k.as_str()).expect("mutation key exists"),
            Step::Index(i) => node.get_mut(*i).expect("mutation index exists"),
        };
    }
    match &mutation.op {
        Op::Replace(v) => *node = v.clone(),
        Op::Remove(k) => {
            node.as_object_mut().expect("remove from object").remove(k);
        }
        Op::Insert(k, v) => {
            node.as_object_mut()
                .expect("insert into object")
                .insert(k.clone(), v.clone());
        }
    }
    out
}

/// Every single-violation mutation of params (valid for schema), rooted at the path `params`.
pub fn mutation_sites(params: &Value, schema: &Value) -> Vec<Mutation> {
    let mut out = Vec::new();
    sites(params, schema, "params", &mut Vec::new(), None, &mut out);
    out
}

fn wrong_type_candidates() -> [Value; 7] {
    [
        json!(null),
        json!(true),
        json!("x"),
        json!(1.5),
        json!(7),
        json!([]),
        json!({}),
    ]
}

fn sites(
    value: &Value,
    schema: &Value,
    path: &str,
    location: &mut Vec<Step>,
    report: Option<&str>,
    out: &mut Vec<Mutation>,
) {
    let Some(s) = schema.as_object() else {
        return;
    };
    let at = |p: &str| report.unwrap_or(p).to_string();
    let here = location.clone();
    let mut push = |kind: &'static str, expected_path: String, op: Op| {
        out.push(Mutation {
            kind,
            expected_path,
            location: here.clone(),
            op,
        });
    };

    let is_int = s.get("type") == Some(&json!("integer"));
    if let Some(t) = s.get("type")
        && !here.is_empty()
    {
        for candidate in wrong_type_candidates() {
            if !types_match(&candidate, t) {
                push("wrong_type", at(path), Op::Replace(candidate));
            }
        }
    }
    if let Some(Value::Array(e)) = s.get("enum")
        && !here.is_empty()
    {
        let outside = json!("zz_not_in_enum");
        if !e.contains(&outside) {
            push("enum", at(path), Op::Replace(outside));
        }
    }
    if let Some(c) = s.get("const")
        && !here.is_empty()
    {
        let other = if c == &json!("zz_not_const") {
            json!(0)
        } else {
            json!("zz_not_const")
        };
        push("const", at(path), Op::Replace(other));
    }
    if value.is_number() {
        let as_value = |f: f64| -> Option<Value> {
            if is_int {
                (f.fract() == 0.0 && f.abs() < 9.0e15).then(|| Value::from(f as i64))
            } else {
                Number::from_f64(f).map(Value::Number)
            }
        };
        let below = |m: f64| if is_int { m.ceil() - 1.0 } else { m - 1.0 };
        let above = |m: f64| if is_int { m.floor() + 1.0 } else { m + 1.0 };
        let bounds = [
            ("minimum", f64_key(s, "minimum").map(below)),
            ("maximum", f64_key(s, "maximum").map(above)),
            (
                "exclusive_minimum",
                f64_key(s, "exclusiveMinimum").map(|e| if is_int { e.floor() } else { e }),
            ),
            (
                "exclusive_maximum",
                f64_key(s, "exclusiveMaximum").map(|e| if is_int { e.ceil() } else { e }),
            ),
        ];
        for (kind, outside) in bounds {
            if let Some(v) = outside.filter(|v| v.is_finite()).and_then(as_value) {
                push(kind, at(path), Op::Replace(v));
            }
        }
    }
    if value.is_string() {
        if let Some(n) = usize_key(s, "minLength").filter(|n| *n > 0) {
            push(
                "min_length",
                at(path),
                Op::Replace(json!("a".repeat(n - 1))),
            );
        }
        if let Some(n) = usize_key(s, "maxLength") {
            // Multi-byte characters: the limit counts characters, not bytes.
            push(
                "max_length",
                at(path),
                Op::Replace(json!("é".repeat(n + 1))),
            );
        }
        if let Some(p) = s.get("pattern").and_then(Value::as_str)
            && !pattern_matches(p, "#zz")
        {
            push("pattern", at(path), Op::Replace(json!("#zz")));
        }
    }
    if let Some(items) = value.as_array() {
        if let Some(n) = usize_key(s, "minItems").filter(|n| *n > 0) {
            let shorter = items[..(n - 1).min(items.len())].to_vec();
            push("min_items", at(path), Op::Replace(Value::Array(shorter)));
        }
        if let Some(n) = usize_key(s, "maxItems") {
            let filler = items.last().cloned().unwrap_or(Value::Null);
            let mut longer = items.clone();
            longer.resize(n + 1, filler);
            push("max_items", at(path), Op::Replace(Value::Array(longer)));
        }
        if s.get("uniqueItems") == Some(&Value::Bool(true)) && !items.is_empty() {
            let mut dup = items.clone();
            dup.push(items[0].clone());
            push(
                "unique_items",
                at(&format!("{path}[{}]", items.len())),
                Op::Replace(Value::Array(dup)),
            );
        }
    }
    if let Some(obj) = value.as_object() {
        for key in s
            .get("required")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
        {
            if obj.contains_key(key) {
                push(
                    "drop_required",
                    at(&format!("{path}.{key}")),
                    Op::Remove(key.into()),
                );
            }
        }
        if s.get("additionalProperties") == Some(&Value::Bool(false)) {
            let props = s.get("properties").and_then(Value::as_object);
            if !props.is_some_and(|p| p.contains_key("zz_unknown")) {
                push(
                    "unknown_key",
                    at(&format!("{path}.zz_unknown")),
                    Op::Insert("zz_unknown".into(), json!(1)),
                );
            }
        }
        if let Some(n) = usize_key(s, "minProperties").filter(|n| *n > 0) {
            let fewer: Map<String, Value> = obj
                .iter()
                .take(n - 1)
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            push(
                "min_properties",
                at(path),
                Op::Replace(Value::Object(fewer)),
            );
        }
        if let Some(n) = usize_key(s, "maxProperties") {
            let mut more = obj.clone();
            let mut i = 0;
            while more.len() <= n {
                more.insert(format!("zz_extra{i}"), json!(1));
                i += 1;
            }
            push("max_properties", at(path), Op::Replace(Value::Object(more)));
        }
    }

    // Children.
    if let Some(items) = value.as_array() {
        for (i, item) in items.iter().enumerate() {
            let sub = match s.get("items") {
                Some(Value::Array(tuple)) => tuple.get(i),
                other => other,
            };
            if let Some(sub) = sub {
                location.push(Step::Index(i));
                sites(item, sub, &format!("{path}[{i}]"), location, report, out);
                location.pop();
            }
        }
    }
    if let Some(obj) = value.as_object() {
        let props = s.get("properties").and_then(Value::as_object);
        for (key, child) in obj {
            let sub = props
                .and_then(|p| p.get(key))
                .or_else(|| s.get("additionalProperties").filter(|ap| ap.is_object()));
            if let Some(sub) = sub {
                location.push(Step::Key(key.clone()));
                sites(child, sub, &format!("{path}.{key}"), location, report, out);
                location.pop();
            }
        }
    }
    // Inside a combinator, errors are reported at the (outermost) combinator's path.
    for combinator in ["anyOf", "oneOf"] {
        if let Some(Value::Array(branches)) = s.get(combinator)
            && let Some(branch) = branches.iter().find(|b| conforms(value, b))
        {
            let inner = report.unwrap_or(path).to_string();
            sites(value, branch, path, location, Some(&inner), out);
        }
    }
    if let Some(Value::Array(all)) = s.get("allOf") {
        for branch in all {
            sites(value, branch, path, location, report, out);
        }
    }
}

/// A valid value for schema plus, when it has any, one of its mutation sites: first a mutation
/// kind (uniformly among the kinds the value offers, so rare keywords are not drowned out by
/// wrong types), then a site of that kind.
/// The choice of kind and site is drawn before the value and resolved against it (the first
/// offered kind at or after the drawn one), so shrinking the value keeps the same kind of mutation.
pub fn valid_and_mutation(schema: &Value) -> Gen<(Value, Option<Mutation>)> {
    mutation_of(valid(schema), schema)
}

/// [valid_and_mutation] over values from base (which must conform to schema).
pub fn mutation_of(base: Gen<Value>, schema: &Value) -> Gen<(Value, Option<Mutation>)> {
    let schema = schema.clone();
    let pick = r#gen::tuple((
        r#gen::usize_range(0..=MUTATION_KINDS.len() - 1),
        r#gen::usize_range(0..=63),
    ));
    r#gen::tuple((pick, base)).map(move |((kind, site), v)| {
        let sites = mutation_sites(&v, &schema);
        let chosen = (0..MUTATION_KINDS.len())
            .map(|offset| MUTATION_KINDS[(kind + offset) % MUTATION_KINDS.len()])
            .find_map(|k| {
                let of_kind: Vec<&Mutation> = sites.iter().filter(|m| m.kind == k).collect();
                (!of_kind.is_empty()).then(|| of_kind[site % of_kind.len()].clone())
            });
        (v, chosen)
    })
}

/// Every mutation kind [mutation_sites] produces.
pub const MUTATION_KINDS: &[&str] = &[
    "wrong_type",
    "enum",
    "const",
    "minimum",
    "maximum",
    "exclusive_minimum",
    "exclusive_maximum",
    "min_length",
    "max_length",
    "pattern",
    "min_items",
    "max_items",
    "unique_items",
    "drop_required",
    "unknown_key",
    "min_properties",
    "max_properties",
];

/// Every keyword used anywhere in schema (outside property-name maps), with the path it is at.
pub fn keywords(schema: &Value, path: &str, out: &mut Vec<(String, String)>) {
    match schema {
        Value::Object(obj) => {
            for (key, child) in obj {
                out.push((key.clone(), path.to_string()));
                if key == "properties" {
                    for (name, sub) in child.as_object().into_iter().flatten() {
                        keywords(sub, &format!("{path}/properties/{name}"), out);
                    }
                } else if !ANNOTATIONS.contains(&key.as_str()) && key != "enum" && key != "const" {
                    keywords(child, &format!("{path}/{key}"), out);
                }
            }
        }
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                keywords(item, &format!("{path}/{i}"), out);
            }
        }
        _ => {}
    }
}
