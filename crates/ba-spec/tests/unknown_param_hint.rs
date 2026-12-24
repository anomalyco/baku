//! An unknown parameter's error names every parameter the command accepts: its hint lists the
//! same names as details.fix.accepted, in the schema's order, the ones the call already gave
//! included (path for session.open, code and params for script.run), so the hint never reads as
//! if those were not accepted.

use ba_spec::SpecRegistry;
use serde_json::{Value, json};

fn accepted(details: &Value) -> Vec<String> {
    details["fix"]["accepted"]
        .as_array()
        .expect("details.fix.accepted")
        .iter()
        .map(|name| name.as_str().unwrap().to_string())
        .collect()
}

#[test]
fn an_unknown_parameter_lists_every_parameter_in_the_hint_and_details_alike() {
    for (cmd, params, given) in [
        (
            "session.open",
            json!({"path": "/tmp/a.blend", "allow_scripts": true}),
            vec!["path"],
        ),
        (
            "program.run",
            json!({"code": "use baku", "render": "/tmp/a.png", "bogus": 1}),
            vec!["code", "render"],
        ),
    ] {
        let schema = SpecRegistry::find_command(cmd).unwrap().params_schema;
        let error = ba_spec::check(cmd, &params, &schema).unwrap_err();
        let names = accepted(&error.details);
        let declared: Vec<String> = schema["properties"]
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect();
        assert_eq!(names, declared, "{cmd}: details.fix.accepted");
        for name in given {
            assert!(names.iter().any(|n| n == name), "{cmd}: {names:?}");
        }
        assert!(
            error
                .hint
                .contains(&format!("its parameters: {}.", names.join(", "))),
            "{cmd}: {}",
            error.hint
        );
    }
}
