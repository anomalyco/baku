//! Step 1 regressions: the short describe names where output goes, and an unknown parameter is
//! never "suggested" to a caller who already supplied it.

use ba_spec::SpecRegistry;
use ba_spec::describe::short_text;
use serde_json::json;

/// The signature line of the short describe text, as `ba describe X` prints it (without
/// `--json`).
fn signature(command: &str) -> String {
    let registry = SpecRegistry::load_all();
    let spec = registry.get(command).unwrap();
    let more = format!("More: ba describe {command} --full; ba guide");
    short_text(spec, &more)
        .lines()
        .next()
        .unwrap()
        .split(" -> ")
        .next()
        .unwrap()
        .to_string()
}

/// Whether the signature shows a parameter (not just its name inside another item's type).
fn shows_param(line: &str, name: &str) -> bool {
    line.split(' ').skip(1).any(|item| {
        item.trim_start_matches('+')
            .split(',')
            .any(|item| item.split([':', '=', '?']).next() == Some(name))
    })
}

#[test]
fn short_describe_shows_where_the_output_goes() {
    for (command, param) in [
        ("render.contact_sheet", "path"),
        ("render.frame", "path"),
        ("render.sequence", "out_dir"),
    ] {
        let line = signature(command);
        assert!(shows_param(&line, param), "{command} hides {param}: {line}");
    }
}

#[test]
fn an_unknown_key_is_not_suggested_to_the_caller_who_gave_it() {
    // camera is given, so a misspelt camera parameter is not suggested back as camera.
    let schema = SpecRegistry::find_command("camera.project")
        .unwrap()
        .params_schema;
    let params = json!({"camera": "Cam", "object": ["Hero"]});
    assert_eq!(
        ba_spec::validate_params(&params, &schema),
        vec!["params.object: unexpected parameter (did you mean objects?)"]
    );
    // The fix is the corrected call, not a second camera.
    assert_eq!(
        ba_spec::fix_for("camera.project", &params, &schema).unwrap()["params"],
        json!({"camera": "Cam", "objects": ["Hero"]})
    );
    let error = ba_spec::check("camera.project", &params, &schema).unwrap_err();
    assert!(
        error.message.contains("did you mean objects?"),
        "{}",
        error.message
    );
    // The hint names the command (camera.project) but must not offer the camera parameter.
    let hint = error.hint.replace("camera.project", "");
    assert!(!hint.contains("camera"), "{}", error.hint);
}

#[test]
fn a_close_spelling_of_a_given_parameter_is_not_suggested_back() {
    let schema = SpecRegistry::find_command("render.frame")
        .unwrap()
        .params_schema;
    let params = json!({"path": "/tmp/a.png", "pathh": "/tmp/b.png"});
    assert_eq!(
        ba_spec::validate_params(&params, &schema),
        vec!["params.pathh: unexpected parameter"]
    );
    let error = ba_spec::check("render.frame", &params, &schema).unwrap_err();
    assert!(
        !error.message.contains("did you mean path"),
        "{}",
        error.message
    );
    assert!(!error.hint.contains("did you mean path"), "{}", error.hint);
}

#[test]
fn the_short_describe_always_shows_an_example_and_keeps_its_parameters() {
    // A long signature never pushes the example out: it goes on its own line past the cap.
    let registry = SpecRegistry::load_all();
    for spec in registry.all() {
        if spec.examples.is_empty() {
            continue;
        }
        let more = format!("More: ba describe {} --full; ba guide", spec.name);
        let text = short_text(spec, &more);
        assert!(
            text.contains("\ne.g. "),
            "{} shows no example:\n{text}",
            spec.name
        );
        let without: usize = text
            .lines()
            .filter(|l| !l.starts_with("e.g. "))
            .map(|l| l.len() + 1)
            .sum();
        assert!(
            without <= ba_spec::describe::SHORT_MAX_BYTES,
            "{}: {without} bytes:\n{text}",
            spec.name
        );
    }
    // Showing the example takes no parameter name off the signature.
    for (command, param) in [
        ("program.run", "post_render"),
        ("config.set", "script_module_paths"),
        ("render.contact_sheet", "tile_height"),
    ] {
        let line = signature(command);
        assert!(shows_param(&line, param), "{command} hides {param}: {line}");
    }
    // Nor does a new parameter in the guide's key signatures.
    let guide = ba_spec::guide::guide();
    let line = guide
        .lines()
        .map(str::trim_start)
        .find(|l| l.starts_with("render.contact_sheet "))
        .unwrap();
    assert!(
        shows_param(line, "images"),
        "the guide hides images: {line}"
    );
}
