//! Regression tests for typed flag coercion and local validation (tear P-CLI findings): the CLI
//! validates with ba-spec's validator, reads union types in declared order, keeps root anyOf
//! properties typed, lets typed flags win over --json wherever they stand, and gives every usage
//! error a fix_hint naming the flag.

use ba_cli::args;
use ba_cli::error::CliError;
use ba_cli::params::coerce_params_with_stdin;
use ba_spec::{CommandExample, CommandPlane, CommandSpec, SpecRegistry};
use serde_json::{Value, json};

fn spec(name: &str) -> CommandSpec {
    SpecRegistry::find_command(name).expect("registered command")
}

fn run(name: &str, tokens: &[&str]) -> Result<Value, CliError> {
    run_spec(&spec(name), tokens)
}

fn run_spec(spec: &CommandSpec, tokens: &[&str]) -> Result<Value, CliError> {
    let tokens: Vec<String> = tokens.iter().map(|token| token.to_string()).collect();
    coerce_params_with_stdin(spec, &tokens, &mut std::io::empty())
}

/// A usage error: VALIDATION_ERROR, exit 2, and a hint; `flag` named in the message or hint.
fn rejected(result: Result<Value, CliError>, flag: Option<&str>) -> CliError {
    let error = result.expect_err("must be rejected");
    assert_eq!(error.code, "VALIDATION_ERROR", "{error:?}");
    assert_eq!(error.exit, 2, "{error:?}");
    let hint = error.fix_hint.clone().unwrap_or_default();
    assert!(!hint.trim().is_empty(), "no fix_hint: {error:?}");
    if let Some(flag) = flag {
        assert!(
            error.message.contains(flag) || hint.contains(flag),
            "{flag} not named: {error:?}"
        );
    }
    error
}

fn synthetic(params_schema: Value) -> CommandSpec {
    CommandSpec {
        name: "demo.apply".into(),
        category: "demo".into(),
        summary: "Demo".into(),
        description: "Demo".into(),
        side_effects: "None".into(),
        cost_hint: "< 1 ms".into(),
        params_schema,
        result_schema: json!({"type": "object", "properties": {}}),
        examples: vec![CommandExample {
            params: json!({}),
            note: "Demo".into(),
        }],
        mutating: false,
        scene_write: ba_spec::schema::SceneWrite::Never,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

#[test]
fn one_of_needs_exactly_one_branch() {
    let spec = synthetic(json!({
        "type": "object",
        "properties": {
            "shape": {"oneOf": [
                {"type": "object", "properties": {"r": {"type": "number"}}, "required": ["r"], "additionalProperties": false},
                {"type": "object", "properties": {"w": {"type": "number"}}, "required": ["w"], "additionalProperties": false}
            ]}
        },
        "additionalProperties": false
    }));
    run_spec(&spec, &["--json", r#"{"shape":{"r":1}}"#]).expect("one branch");
    rejected(
        run_spec(&spec, &["--json", r#"{"shape":{}}"#]),
        Some("--shape"),
    );
}

#[test]
fn bmesh_ops_entries_without_op_are_refused() {
    rejected(
        run(
            "mesh.bmesh_ops",
            &["--object", "Hero", "--json", r#"{"ops":[{"cuts":2}]}"#],
        ),
        Some("--ops.0.op"),
    );
}

#[test]
fn union_types_accept_every_member() {
    // images takes one path or a list of paths.
    run(
        "render.contact_sheet",
        &["--json", r#"{"images":["/tmp/a.png","/tmp/b.png"]}"#],
    )
    .expect("images is string|array");
    run("render.contact_sheet", &["--images", "/tmp/a.png"]).expect("one path");
    // type_filter takes one Blender type or a list of them.
    run("scene.inspect", &["--type_filter", "MESH"]).expect("string|array");
    run(
        "scene.inspect",
        &["--json", r#"{"type_filter":["MESH","LIGHT"]}"#],
    )
    .expect("a list of types");
}

#[test]
fn union_flag_text_tries_types_in_declared_order() {
    let spec = synthetic(json!({
        "type": "object",
        "properties": {
            "nb": {"type": ["number", "boolean"]},
            "si": {"type": ["string", "integer"]},
            "ni": {"type": ["integer", "null"]}
        },
        "additionalProperties": false
    }));
    assert_eq!(
        run_spec(&spec, &["--nb", "false", "--si", "0", "--ni", "null"]).unwrap(),
        json!({"nb": false, "si": "0", "ni": null})
    );
    assert_eq!(run_spec(&spec, &["--nb=2.5"]).unwrap(), json!({"nb": 2.5}));
    let error = rejected(run_spec(&spec, &["--nb", "maybe"]), Some("--nb"));
    assert!(error.message.contains("number or boolean"), "{error:?}");
}

#[test]
fn alternatives_hint_says_what_is_accepted() {
    // No shipped spec has an array-or-pattern colour any more, so the alternatives hint is
    // checked on a schema with that shape.
    let spec = synthetic(json!({
        "type": "object",
        "properties": {
            "base_color": {
                "anyOf": [
                    {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                    {"type": "string", "pattern": "^#[0-9a-f]{6}$"}
                ]
            }
        },
        "additionalProperties": false
    }));
    let error = rejected(
        run_spec(&spec, &["--base_color", "#zz"]),
        Some("--base_color"),
    );
    let hint = error.fix_hint.unwrap_or_default();
    assert!(
        hint.contains("array") && hint.contains("string matching"),
        "{hint}"
    );
}

#[test]
fn numeric_exclusive_bounds_are_checked() {
    rejected(
        run("camera.fit", &["--objects", r#"["Hero"]"#, "--fill", "0"]),
        Some("--fill"),
    );
}

#[test]
fn object_and_array_keywords_are_checked() {
    rejected(
        run_spec(
            &synthetic(json!({
                "type": "object",
                "properties": {
                    "values": {"type": "object", "properties": {"gpu": {"type": "boolean"}}, "minProperties": 1}
                },
                "additionalProperties": false
            })),
            &["--json", r#"{"values":{"gpu":false}}"#, "--values", "{}"],
        ),
        Some("--values"),
    );
    rejected(
        run(
            "asset.load",
            &[
                "--path",
                "/tmp/library.blend",
                "--json",
                r#"{"datablocks":{}}"#,
            ],
        ),
        Some("--datablocks"),
    );
    // additionalProperties given as a schema: no command declares one that rejects a
    // value, so the validator's handling of it is checked on its own schema.
    rejected(
        run_spec(
            &synthetic(json!({
                "type": "object",
                "properties": {
                    "batch": {"type": "object", "additionalProperties": {"type": "array"}}
                },
                "additionalProperties": false
            })),
            &["--json", r#"{"batch":{"ka":"zz"}}"#],
        ),
        Some("--batch.ka"),
    );
    // minItems on an array schema without items, likewise.
    rejected(
        run_spec(
            &synthetic(json!({
                "type": "object",
                "properties": {
                    "keys": {"type": "array", "items": {"type": "array", "minItems": 2}}
                },
                "additionalProperties": false
            })),
            &["--json", r#"{"keys":[[1],[0,0]]}"#],
        ),
        Some("--keys.0"),
    );
    // Tuple items.
    let tuple = synthetic(json!({
        "type": "object",
        "properties": {
            "pair": {"type": "array", "items": [{"type": "integer"}, {"type": "string"}]}
        },
        "additionalProperties": false
    }));
    rejected(
        run_spec(&tuple, &["--json", r#"{"pair":["x","y"]}"#]),
        Some("--pair.0"),
    );
}

#[test]
fn untyped_parameters_accept_null() {
    assert_eq!(
        run_spec(&key_value(), &["--key", "log_level", "--value", "null"]).unwrap(),
        json!({"key": "log_level", "value": null})
    );
    run_spec(
        &key_value(),
        &["--json", r#"{"key":"log_level","value":null}"#],
    )
    .expect("null via --json");
}

/// A spec with an untyped parameter (`value`, any JSON) next to a typed one.
fn key_value() -> CommandSpec {
    synthetic(json!({
        "type": "object",
        "properties": {"key": {"type": "string"}, "value": {"description": "Any JSON."}},
        "additionalProperties": false
    }))
}

#[test]
fn root_any_of_keeps_flags_typed_and_checks_alternatives() {
    // Two alternative sources plus shared options (no shipped spec has such a root anyOf now).
    let mut install = spec("render.frame");
    install.params_schema = json!({
        "type": "object",
        "properties": {
            "path": {"type": "string", "minLength": 1},
            "package": {"type": "string", "minLength": 1},
            "enable": {"type": "boolean", "default": true}
        },
        "anyOf": [{"required": ["path"]}, {"required": ["package"]}],
        "additionalProperties": false
    });
    let run = |_: &str, tokens: &[&str]| run_spec(&install, tokens);
    assert_eq!(
        run("demo.apply", &["--path", "/tmp/a.zip", "--enable=false"]).unwrap(),
        json!({"path": "/tmp/a.zip", "enable": false})
    );
    let error = rejected(run("demo.apply", &["--enable=false"]), None);
    let hint = error.fix_hint.unwrap_or_default();
    assert!(
        hint.contains("--path") && hint.contains("--package"),
        "{hint}"
    );
    rejected(
        run("demo.apply", &["--path", "/tmp/a.zip", "--enable=zza"]),
        Some("--enable"),
    );
    assert_eq!(
        run("demo.apply", &["--path", "/tmp/a.zip", "--enable"]).unwrap(),
        json!({"path": "/tmp/a.zip", "enable": true})
    );
    rejected(
        run("demo.apply", &["--json", r#"{"path":7}"#]),
        Some("--path"),
    );
}

#[test]
fn a_parameter_named_params_takes_the_params_flag() {
    assert_eq!(
        run(
            "script.run",
            &["--code", "return params", "--params", r#"{"segments":48}"#]
        )
        .unwrap(),
        json!({"code": "return params", "params": {"segments": 48}})
    );
    assert_eq!(
        run(
            "script.run",
            &["--json", r#"{"code":"return 1"}"#, "--params={}"]
        )
        .unwrap(),
        json!({"code": "return 1", "params": {}})
    );
    rejected(
        run("script.run", &["--code", "return 1", "--params", "[1]"]),
        Some("--params"),
    );
    // Commands without a 'params' parameter keep --params as the whole-object source.
    assert_eq!(
        run("scene.inspect", &["--params", r#"{"detail":true}"#]).unwrap(),
        json!({"detail": true})
    );
}

#[test]
fn typed_flags_beat_json_wherever_they_stand() {
    assert_eq!(
        run(
            "config.set",
            &["--persist=false", "--json", r#"{"persist":true}"#]
        )
        .unwrap(),
        json!({"persist": false})
    );
    assert_eq!(
        run(
            "scene.overlaps",
            &[
                r#"--objects=["Keep"]"#,
                "--json",
                r#"{"objects":["Drop","Gone"],"gap":true}"#
            ]
        )
        .unwrap(),
        json!({"objects": ["Keep"], "gap": true})
    );
    // Two whole-object sources deep-merge, the later one winning per key.
    assert_eq!(
        run(
            "render.frame",
            &[
                "--json",
                r#"{"path":"/tmp/a.png","frame":35}"#,
                "--params",
                r#"{"frame":50}"#
            ]
        )
        .unwrap(),
        json!({"path": "/tmp/a.png", "frame": 50})
    );
}

#[test]
fn usage_errors_carry_a_hint_naming_the_flag() {
    for (argv, flag) in [
        (&["--session=", "session.ping"][..], "--session"),
        (&["--socket=", "session.ping"][..], "--socket"),
        (&["--runtime-dir=", "session.ping"][..], "--runtime-dir"),
        (&["--pretty=maybe", "session.ping"][..], "--pretty"),
        (&["--no-start=2", "session.ping"][..], "--no-start"),
    ] {
        let argv: Vec<String> = argv.iter().map(|arg| arg.to_string()).collect();
        let error = args::parse(&argv).expect_err("bad global");
        assert_eq!(error.code, "PARSE_ERROR");
        let hint = error.fix_hint.clone().unwrap_or_default();
        assert!(!hint.is_empty(), "{error:?}");
        assert!(
            error.message.contains(flag) || hint.contains(flag),
            "{error:?}"
        );
    }

    rejected(run("session.ping", &["--json"]), Some("--json"));
    rejected(run("session.ping", &["--params"]), Some("--params"));
    for bad in ["[1]", "3", r#""s""#, "null"] {
        rejected(
            run("session.ping", &[&format!("--json={bad}")]),
            Some("--json"),
        );
    }
    rejected(
        run(
            "session.ping",
            &["--json", "@/nonexistent-ba-cli-test/p.json"],
        ),
        Some("--json"),
    );
    rejected(run("render.frame", &["--samples=0"]), Some("--samples"));
    rejected(run("config.set", &["--cache_dir="]), Some("--cache_dir"));
    rejected(
        run_spec(
            &synthetic(json!({
                "type": "object",
                "properties": {
                    "values": {"type": "object", "properties": {"log_level": {"type": "string"}}, "additionalProperties": false}
                },
                "additionalProperties": false
            })),
            &["--values.log_level", "debug", "--values.nope", "1"],
        ),
        Some("--values.nope"),
    );
    rejected(
        run(
            "render.contact_sheet",
            &["--json", r#"{"frames":5}"#, "--frames.0", "1"],
        ),
        Some("--frames"),
    );
}

#[test]
fn a_nested_key_passed_at_the_top_level_points_at_its_dotted_flag() {
    // object.create carried light_type inside params; no shipped spec nests a parameter that
    // way any more, so this checks the flag mapping on that schema shape.
    let spec = synthetic(json!({
        "type": "object",
        "properties": {
            "type": {"type": "string"},
            "params": {
                "type": "object",
                "properties": {"light_type": {"type": "string"}},
                "additionalProperties": false
            }
        },
        "additionalProperties": false
    }));
    let error = rejected(
        run_spec(&spec, &["--type", "light", "--light_type", "AREA"]),
        Some("--params.light_type"),
    );
    assert!(
        error
            .message
            .contains("light_type is not a top-level parameter; pass it inside params"),
        "{error:?}"
    );
    assert!(
        error
            .fix_hint
            .unwrap()
            .starts_with("--light_type is not a parameter here; pass --params.light_type VALUE"),
    );
    let error = rejected(
        run_spec(
            &spec,
            &["--json", r#"{"type":"light","light_type":"AREA"}"#],
        ),
        Some("--params.light_type"),
    );
    assert!(
        error
            .message
            .contains("light_type is not a top-level parameter"),
        "{error:?}"
    );
    assert_eq!(
        run_spec(&spec, &["--type", "light", "--params.light_type", "AREA"]).unwrap(),
        json!({"type": "light", "params": {"light_type": "AREA"}})
    );
}

#[test]
fn an_untyped_flag_reads_json_then_raw_text() {
    // An untyped value reads JSON first (so '["lift"]' is an array), else the raw text.
    let value = |text: &str| {
        run_spec(&key_value(), &["--key", "log_level", "--value", text]).unwrap()["value"].clone()
    };
    assert_eq!(value(r#"["lift"]"#), json!(["lift"]));
    assert_eq!(value(r#""[\"lift\"]""#), json!("[\"lift\"]"));
    assert_eq!(value("lift"), json!("lift"));
    assert_eq!(value("1"), json!(1));
    assert_eq!(value(r#""1""#), json!("1"));
}

#[test]
fn an_unknown_flag_names_the_parameter_it_probably_meant() {
    let error = rejected(
        run("render.frame", &["--frames", "[1, 2]"]),
        Some("--frame"),
    );
    assert!(
        error.message.ends_with("(did you mean frame?)"),
        "{error:?}"
    );
    assert!(
        error.fix_hint.unwrap().contains("did you mean --frame?"),
        "hint names the flag"
    );
    let error = rejected(
        run("snapshot.diff", &["--json", r#"{"snapshot": "s1"}"#]),
        Some("--snapshot"),
    );
    assert!(
        error.fix_hint.unwrap().contains("did you mean --name?"),
        "hint names the flag"
    );
}

#[test]
fn a_command_parameter_before_the_command_names_its_place() {
    let argv: Vec<String> = ["--session", "s", "--timeout_ms", "5000", "script", "-"]
        .iter()
        .map(|arg| arg.to_string())
        .collect();
    let error = args::parse(&argv).expect_err("a command parameter given as a global flag");
    assert_eq!(error.code, "PARSE_ERROR");
    let details = error.details.clone().expect("details");
    assert_eq!(details["flag"], "--timeout_ms", "{error:?}");
    assert_eq!(details["command"], "script.run", "{error:?}");
    let hint = error.fix_hint.clone().unwrap_or_default();
    assert!(hint.contains("script --timeout_ms"), "{error:?}");

    // The --name=value form and a registry command name it the same way.
    let argv: Vec<String> = ["--samples=4", "render.frame", "--path", "/tmp/x.png"]
        .iter()
        .map(|arg| arg.to_string())
        .collect();
    let error = args::parse(&argv).expect_err("a command parameter given as a global flag");
    assert_eq!(
        error.details.clone().expect("details")["command"],
        "render.frame"
    );

    // A flag of no command stays an unknown global flag.
    let argv: Vec<String> = ["--nope", "script", "-"]
        .iter()
        .map(|a| a.to_string())
        .collect();
    let error = args::parse(&argv).expect_err("unknown flag");
    assert_eq!(error.code, "PARSE_ERROR");
    assert!(error.details.is_none(), "{error:?}");
}

#[test]
fn sculpt_recipe_accepts_pin_or_curve() {
    let strokes = r#"[{"op":"grab","at":[0,1,0],"delta":[0,0,0.02],"radius":0.1},{"op":"pinch","curve":[[0,1,0],[0,2,0]],"radius":0.03,"strength":0.4}]"#;
    let params = run(
        "mesh.sculpt_strokes",
        &["--object", "Head", "--space", "world", "--strokes", strokes],
    )
    .unwrap();
    assert_eq!(
        params["strokes"],
        serde_json::from_str::<Value>(strokes).unwrap()
    );
    for stroke in [
        json!({"op":"grab","at":[0,0,0],"radius":1}),
        json!({"op":"smooth","at":[0,0,0],"radius":1,"strength":1.1}),
        json!({"op":"inflate","at":[0,0,0],"curve":[[0,0,0],[0,1,0]],"radius":1,"strength":0.1}),
    ] {
        rejected(
            run(
                "mesh.sculpt_strokes",
                &[
                    "--object",
                    "Head",
                    "--strokes",
                    &json!([stroke]).to_string(),
                ],
            ),
            None,
        );
    }
}

#[test]
fn rig_lint_flags_are_opt_in_and_typed() {
    assert_eq!(run("scene.lint", &[]).unwrap(), json!({}));
    assert_eq!(
        run(
            "scene.lint",
            &[
                "--rig",
                "--rig-max-influences",
                "6",
                "--rig-min-area-ratio",
                "0.12",
                "--objects",
                r#"["Body"]"#
            ]
        )
        .unwrap(),
        json!({"rig":true,"rig_max_influences":6,"rig_min_area_ratio":0.12,"objects":["Body"]})
    );
    for (key, value) in [
        ("rig_max_influences", "0"),
        ("rig_min_area_ratio", "1.1"),
        ("rig_max_edge_strain", "0.5"),
    ] {
        rejected(run("scene.lint", &[&format!("--{key}"), value]), Some(key));
    }
    let config = tempfile::tempdir().unwrap();
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_ba"))
        .env("BAKU_CONFIG", config.path().join("config.json"))
        .args(["describe", "scene.lint", "--json"])
        .output()
        .unwrap();
    let doc: Value = serde_json::from_slice(&out.stdout).unwrap();
    let sig = doc["signature"].as_str().unwrap();
    for field in [
        "rig=false",
        "rig_max_influences=4",
        "rig_min_area_ratio=0.25",
        "rig_max_area_ratio=2.2",
        "rig_min_edge_ratio=0.45",
        "rig_max_edge_strain=1.65",
    ] {
        assert!(sig.contains(field), "{sig}");
    }
}

#[test]
fn mesh_evaluate_flags_are_typed() {
    let params = run(
        "mesh.evaluate",
        &[
            "--objects",
            r#"["Cube","Skin"]"#,
            "--frames",
            "[1,10]",
            "--solver",
            "GPU",
            "--apply",
        ],
    )
    .unwrap();
    assert_eq!(
        params,
        json!({"objects":["Cube","Skin"],"frames":[1,10],"solver":"GPU","apply":true})
    );
    rejected(
        run("mesh.evaluate", &["--objects", "[]"]),
        Some("--objects"),
    );
    rejected(
        run(
            "mesh.evaluate",
            &["--objects", r#"["Cube"]"#, "--solver", "CPU"],
        ),
        Some("--solver"),
    );
}
