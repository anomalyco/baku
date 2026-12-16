//! Validator regression tests: combinators apply together with their sibling
//! keywords, `pattern` is enforced, and every keyword the command specs use in
//! their params schemas is one the validator implements.

use ba_spec::{SpecRegistry, validate_params};
use serde_json::{Map, Value, json};
use std::collections::BTreeSet;

fn validate(name: &str, params: Value) -> Vec<String> {
    let registry = SpecRegistry::load_all();
    let spec = registry
        .get(name)
        .unwrap_or_else(|| panic!("missing spec {name}"));
    validate_params(&params, &spec.params_schema)
}

#[test]
fn any_of_siblings_are_checked() {
    // Two alternative sources plus shared options, checked together with the anyOf.
    let schema = json!({
        "type": "object",
        "properties": {
            "path": {"type": "string", "minLength": 1},
            "package": {"type": "string", "minLength": 1},
            "repo": {"type": "string"},
            "enable": {"type": "boolean"}
        },
        "anyOf": [{"required": ["path"]}, {"required": ["package"]}],
        "additionalProperties": false
    });
    let check = |params: Value, needle: Option<&str>| {
        let errs = validate_params(&params, &schema);
        match needle {
            None => assert!(errs.is_empty(), "{params} errors {errs:?}"),
            Some(needle) => assert!(
                errs.iter().any(|err| err.contains(needle)),
                "{params} errors {errs:?} should mention {needle:?}"
            ),
        }
    };
    check(json!({"path": "/tmp/a.py"}), None);
    check(json!({"package": "pkg", "enable": false}), None);
    check(
        json!({"path": null}),
        Some("params.path: expected type string, got null"),
    );
    check(
        json!({"path": ""}),
        Some("params.path: string length 0 < minLength 1"),
    );
    check(
        json!({"path": "a", "zz_unknown": 1}),
        Some("params.zz_unknown: unexpected parameter"),
    );
    check(
        json!({"path": "a", "enable": "yes"}),
        Some("params.enable: expected type boolean, got string"),
    );
    check(
        json!({"repo": "r"}),
        Some("params: value does not match any allowed schema variant"),
    );
}

#[test]
fn one_of_siblings_are_checked() {
    let schema = json!({
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "oneOf": [{"required": ["a"]}, {"required": ["b"]}],
        "additionalProperties": false
    });
    assert!(validate_params(&json!({"a": 1}), &schema).is_empty());
    let errs = validate_params(&json!({"a": "x", "zz": 1}), &schema);
    assert!(
        errs.iter()
            .any(|e| e.starts_with("params.a: expected type integer, got string")),
        "{errs:?}"
    );
    assert!(
        errs.iter().any(|e| e == "params.zz: unexpected parameter"),
        "{errs:?}"
    );
    let errs = validate_params(&json!({"a": 1, "b": 2}), &schema);
    assert!(
        errs.iter()
            .any(|e| e.contains("must match exactly one schema variant")),
        "{errs:?}"
    );
}

#[test]
fn pattern_is_enforced() {
    // Unanchored search, as in JSON Schema.
    let schema =
        json!({"type": "object", "properties": {"s": {"type": "string", "pattern": "b+"}}});
    assert!(validate_params(&json!({"s": "abba"}), &schema).is_empty());
    assert_eq!(
        validate_params(&json!({"s": "aca"}), &schema),
        vec!["params.s: string does not match pattern b+".to_string()]
    );
    // A pattern that does not compile fails closed.
    let broken = json!({"properties": {"s": {"type": "string", "pattern": "("}}});
    assert!(!validate_params(&json!({"s": "("}), &broken).is_empty());
}

const SUPPORTED: &[&str] = &[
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
    "uniqueItems",
    "items",
    "minProperties",
    "maxProperties",
    "anyOf",
    "oneOf",
    "allOf",
];

/// Documentation-only annotations; they never constrain values.
const ANNOTATIONS: &[&str] = &["description", "default", "title", "examples", "deprecated"];

fn walk(schema: &Value, at: &str, unknown: &mut Vec<String>, patterns: &mut BTreeSet<String>) {
    let Some(obj) = schema.as_object() else {
        return;
    };
    for (key, value) in obj {
        if !SUPPORTED.contains(&key.as_str()) && !ANNOTATIONS.contains(&key.as_str()) {
            unknown.push(format!("{at}: {key}"));
        }
        match key.as_str() {
            "properties" => {
                for (name, child) in value.as_object().unwrap_or(&Map::new()) {
                    walk(child, &format!("{at}.{name}"), unknown, patterns);
                }
            }
            "additionalProperties" => walk(value, &format!("{at}.*"), unknown, patterns),
            "items" => match value {
                Value::Array(tuple) => {
                    for (index, child) in tuple.iter().enumerate() {
                        walk(child, &format!("{at}[{index}]"), unknown, patterns);
                    }
                }
                other => walk(other, &format!("{at}[]"), unknown, patterns),
            },
            "anyOf" | "oneOf" | "allOf" => {
                for (index, child) in value.as_array().into_iter().flatten().enumerate() {
                    walk(child, &format!("{at}/{key}[{index}]"), unknown, patterns);
                }
            }
            "pattern" => {
                patterns.insert(value.as_str().unwrap_or_default().to_string());
            }
            _ => {}
        }
    }
}

#[test]
fn every_params_schema_keyword_is_implemented() {
    let registry = SpecRegistry::load_all();
    let mut unknown = Vec::new();
    let mut patterns = BTreeSet::new();
    for spec in registry.all() {
        walk(&spec.params_schema, &spec.name, &mut unknown, &mut patterns);
    }
    assert!(
        unknown.is_empty(),
        "params schemas use keywords the validator does not implement: {unknown:?}"
    );

    // Each pattern used by a spec, with values it must accept and reject. A new
    // pattern fails here until it gets cases of its own. No kept command's params
    // schema uses a pattern today (material.create was the last one).
    let cases: &[(&str, &[&str], &[&str])] = &[];
    let known: BTreeSet<String> = cases.iter().map(|(p, _, _)| p.to_string()).collect();
    assert_eq!(patterns, known, "patterns used by specs vs. covered here");
    for (pattern, accept, reject) in cases {
        let schema = json!({"properties": {"s": {"type": "string", "pattern": pattern}}});
        for value in *accept {
            let errs = validate_params(&json!({ "s": value }), &schema);
            assert!(errs.is_empty(), "{pattern} must accept {value:?}: {errs:?}");
        }
        for value in *reject {
            let errs = validate_params(&json!({ "s": value }), &schema);
            assert!(!errs.is_empty(), "{pattern} must reject {value:?}");
        }
    }
}

#[test]
fn a_nested_key_at_the_top_level_says_where_it_belongs() {
    let schema = json!({
        "type": "object",
        "properties": {"outer": {
            "type": "object",
            "additionalProperties": false,
            "properties": {"inner": {"type": "object", "properties": {"k": {"type": "number"}}}}
        }}
    });
    assert_eq!(
        validate_params(&json!({"outer": {"k": 1}}), &schema),
        vec![
            "params.outer.k: unexpected parameter (pass it inside params.outer.inner: {\"k\": ...})"
        ]
    );
}

#[test]
fn an_unexpected_key_names_the_parameter_it_probably_meant() {
    // Close spelling, a shared word, or the parameter whose description names it.
    for (command, params, wanted) in [
        (
            "render.frame",
            json!({"frames": [1, 2]}),
            "params.frames: unexpected parameter (did you mean frame?)",
        ),
        (
            "scene.inspect",
            json!({"bounds": true}),
            "params.bounds: unexpected parameter (did you mean include_bounds?)",
        ),
        (
            "snapshot.diff",
            json!({"snapshot": "s1"}),
            "params.snapshot: unexpected parameter (did you mean name?)",
        ),
    ] {
        assert_eq!(validate(command, params), vec![wanted], "{command}");
    }
    let schema = json!({
        "type": "object",
        "properties": {"name": {"type": "string"}, "width": {"type": "integer"}},
        "additionalProperties": false
    });
    assert_eq!(
        validate_params(&json!({"new_name": "x"}), &schema),
        vec!["params.new_name: unexpected parameter (did you mean name?)"]
    );
    assert_eq!(
        validate_params(&json!({"qqq": 1}), &schema),
        vec!["params.qqq: unexpected parameter"]
    );
}

#[test]
fn image_inputs_and_results_are_exclusive() {
    for p in [
        json!({"a":"a","sequence":"*"}),
        json!({"b":"b","sequence":"*"}),
        json!({"a":"a","b":"b","sequence":"*"}),
    ] {
        assert!(!validate("image.diff", p.clone()).is_empty(), "{p}");
    }
    for cmd in ["image.stats", "image.diff"] {
        let spec = ba_spec::SpecRegistry::find_command(cmd).unwrap();
        for receipt in [
            json!({}),
            json!({"path":"x"}),
            json!({"results":[]}),
            json!({"results":[{"width":1}]}),
        ] {
            assert!(
                !ba_spec::validate_params(&receipt, &spec.result_schema).is_empty(),
                "{receipt}"
            );
        }
    }
}
