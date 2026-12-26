//! What a direct MCP client sees first (the instructions and the slim `--no-output-schema`
//! tools/list) carries the turn-1 cues: the primer's recipes and parameter titles that become
//! descriptions in inputSchema.

use ba_mcp::server::instructions;
use ba_mcp::tools::input_schema;
use ba_spec::SpecRegistry;

#[test]
fn the_instructions_carry_the_primer_recipes() {
    let text = instructions();
    for cue in [
        "program_run: Blood 0.0.23",
        "One round = one program_run against the warm session's NativeEngine",
        "A job holds its session; work in another",
        "{code,fix_hint,retryable,details}",
        "Check details.rolled_back",
        "render_contact_sheet",
        r#"Before Cycles, check geometry/motion with preset:"workbench" or render_contact_sheet"#,
        "Cuts/audio/MP4: ba edit; GPU pool: ba worker (topics edit, farm).",
        "render_sequence",
        "camera_fit {reference:target, render:lastPng, apply:true}",
        "Native v2 extensions: ba ext native-list / ext.v2.call.",
    ] {
        assert!(text.contains(cue), "instructions lost {cue:?}");
    }
    assert!(!text.contains("script_run"), "instructions must not mention script_run");
    assert!(!text.contains("script.run"), "instructions must not mention script.run");
}

#[test]
fn the_listed_schemas_describe_program_run_and_camera_fit() {
    let registry = SpecRegistry::load_all();
    assert!(registry.get("script.run").is_none());
    let prog = input_schema(registry.get("program.run").expect("program.run"));
    assert!(
        prog["properties"]["code"]["description"]
            .as_str()
            .is_some_and(|d| d.contains("Blood 0.0.23")),
        "{prog}"
    );
    let fit = input_schema(registry.get("camera.fit").expect("camera.fit"));
    for key in ["points", "reference"] {
        assert!(
            fit["properties"][key]["description"].is_string(),
            "camera_fit {key} has no description: {fit}"
        );
    }
}
