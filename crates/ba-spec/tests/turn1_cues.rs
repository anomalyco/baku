//! The turn-1 cues agents rely on stay in what MCP sends before the first call: the primer
//! (the server's instructions) and key command schemas.

use ba_spec::SpecRegistry;
use ba_spec::guide::mcp_primer;

/// The primer's lines joined as the server sends them (indentation trimmed).
fn primer() -> String {
    mcp_primer()
        .lines()
        .map(str::trim_start)
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn the_primer_keeps_every_turn_one_cue() {
    let text = primer();
    for cue in [
        "program_run: Blood 0.0.23",
        "One round = one program_run against the warm session's NativeEngine",
        "camera_fit {reference:target, render:lastPng, apply:true}",
        "rms_px",
        "Native v2 extensions: ba ext native-list / ext.v2.call.",
    ] {
        assert!(text.contains(cue), "the MCP primer lost {cue:?}:\n{text}");
    }
    assert!(!text.contains("script_run"), "primer must not mention script_run:\n{text}");
    assert!(!text.contains("script.run"), "primer must not mention script.run:\n{text}");
}

#[test]
fn program_run_describes_code_path_and_plugin() {
    let registry = SpecRegistry::load_all();
    assert!(registry.get("script.run").is_none());
    assert!(registry.get("script.run_blood").is_none());
    let spec = registry.get("program.run").expect("program.run");
    assert!(spec.summary.contains("Blood 0.0.23"), "{}", spec.summary);
    for key in ["code", "path", "plugin", "render", "views"] {
        assert!(
            spec.params_schema["properties"].get(key).is_some(),
            "program.run missing {key}"
        );
    }
}

#[test]
fn camera_fit_titles_its_points_and_reference() {
    let registry = SpecRegistry::load_all();
    let props = &registry
        .get("camera.fit")
        .expect("camera.fit")
        .params_schema["properties"];
    let points = props["points"]["title"]
        .as_str()
        .expect("points has a title");
    assert!(
        points.contains("pose needs 4+") && points.contains("pose_lens 6+"),
        "{points}"
    );
    let reference = props["reference"]["title"]
        .as_str()
        .expect("reference has a title");
    assert!(reference.contains("needs render"), "{reference}");
}