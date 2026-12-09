//! Lenient coercion of unambiguous strings, refusals with an example, and the fix as data.

use ba_spec::{SpecRegistry, check, coerce_params, fix_for, validate_params};
use serde_json::json;

fn schema(command: &str) -> serde_json::Value {
    SpecRegistry::find_command(command).unwrap().params_schema
}

#[test]
fn unambiguous_strings_are_read_as_their_types() {
    let schema = schema("render.frame");
    let mut params =
        json!({"width": "320", "height": " 180 ", "film_transparent": "true", "samples": "1"});
    coerce_params(&mut params, &schema);
    assert_eq!(
        params,
        json!({"width": 320, "height": 180, "film_transparent": true, "samples": 1})
    );
    assert!(validate_params(&params, &schema).is_empty());
    let mut params = json!({"film_transparent": "0"});
    coerce_params(&mut params, &schema);
    assert_eq!(params["film_transparent"], false);
}

#[test]
fn other_strings_are_refused_with_an_example() {
    let schema = schema("render.frame");
    let mut params = json!({"width": "wide", "film_transparent": "yes please"});
    coerce_params(&mut params, &schema);
    assert_eq!(params["width"], "wide");
    let errors = validate_params(&params, &schema);
    assert!(
        errors
            .iter()
            .any(|e| e.starts_with("params.width: expected type integer, got string: send ")),
        "{errors:?}"
    );
    // A string parameter keeps a numeric-looking string.
    let schema = self::schema("asset.export");
    let mut params = json!({"path": "110"});
    coerce_params(&mut params, &schema);
    assert_eq!(params["path"], "110");
}

#[test]
fn an_unknown_argument_gets_the_corrected_call_or_the_accepted_names() {
    let schema = schema("scene.object_inspect");
    let fix = fix_for(
        "scene.object_inspect",
        &json!({"nme": "Cube", "frame": 48}),
        &schema,
    )
    .unwrap();
    assert_eq!(
        fix,
        json!({"cmd": "scene.object_inspect", "params": {"name": "Cube", "frame": 48}})
    );

    let fix = fix_for(
        "scene.object_inspect",
        &json!({"name": "Cube", "zzzz": 1}),
        &schema,
    )
    .unwrap();
    assert_eq!(fix["param"], "params.zzzz");
    let accepted = fix["accepted"].as_array().unwrap();
    let declared = schema["properties"].as_object().unwrap().len();
    assert_eq!(accepted.len(), declared);

    let fix = fix_for(
        "scene.object_inspect",
        &json!({"name": "Cube", "fram": 48}),
        &schema,
    )
    .unwrap();
    assert_eq!(fix["params"]["frame"], json!(48));
    let invalid = check(
        "scene.object_inspect",
        &json!({"name": "Cube", "zzzz": 1}),
        &schema,
    )
    .unwrap_err();
    assert_eq!(invalid.details["fix"]["param"], "params.zzzz");
    assert!(invalid.hint.contains("frame"), "{}", invalid.hint);
}

#[test]
fn a_value_outside_an_enum_gets_the_accepted_values() {
    let schema = schema("render.frame");
    let fix = fix_for("render.frame", &json!({"preset": "fast"}), &schema).unwrap();
    assert_eq!(fix["param"], "params.preset");
    assert!(
        fix["accepted"]
            .as_array()
            .unwrap()
            .contains(&json!("eevee_fast"))
    );
}
