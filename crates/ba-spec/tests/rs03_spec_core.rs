//! RS-03 unit tests: JSON Schema validation and the core agent-first command catalog.

use ba_spec::{SpecRegistry, validate_params};
use serde_json::{Value, json};
use std::sync::OnceLock;

static REGISTRY: OnceLock<SpecRegistry> = OnceLock::new();

fn registry() -> &'static SpecRegistry {
    REGISTRY.get_or_init(SpecRegistry::load_all)
}

fn validate(name: &str, params: Value) -> Vec<String> {
    let spec = registry()
        .get(name)
        .unwrap_or_else(|| panic!("missing spec {name}"));
    validate_params(&params, &spec.params_schema)
}

fn assert_ok(name: &str, params: Value) {
    let errs = validate(name, params.clone());
    assert!(errs.is_empty(), "{name} should accept {params}: {errs:?}");
}

fn assert_err(name: &str, params: Value, needle: &str) {
    let errs = validate(name, params.clone());
    assert!(!errs.is_empty(), "{name} should reject {params}");
    assert!(
        errs.iter().any(|err| err.contains(needle)),
        "{name} {params} errors {errs:?} should mention {needle:?}"
    );
}

#[test]
fn validator_types_required_and_bounds() {
    let schema = json!({
        "type": "object",
        "properties": {
            "name": {"type": "string", "minLength": 2, "maxLength": 5},
            "count": {"type": "integer", "minimum": 1, "maximum": 10},
            "ratio": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
            "flag": {"type": "boolean"},
            "tags": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 3},
            "nested": {
                "type": "object",
                "properties": {"x": {"type": "number"}},
                "required": ["x"],
                "additionalProperties": false
            },
            "mode": {"type": "string", "enum": ["a", "b"]},
            "maybe": {"type": ["string", "null"]}
        },
        "required": ["name", "count"],
        "additionalProperties": false
    });

    assert!(validate_params(&json!({"name": "ab", "count": 3}), &schema).is_empty());
    assert!(
        validate_params(
            &json!({
                "name": "ab", "count": 3, "ratio": 0.5, "flag": true,
                "tags": ["x", "y"], "nested": {"x": 1}, "mode": "a", "maybe": null
            }),
            &schema
        )
        .is_empty()
    );

    let missing = validate_params(&json!({}), &schema);
    assert_eq!(missing.len(), 2, "{missing:?}");
    assert!(missing.contains(&"params.name: missing required parameter".to_string()));
    assert!(missing.contains(&"params.count: missing required parameter".to_string()));

    let unexpected = validate_params(&json!({"name": "ab", "count": 1, "bogus": true}), &schema);
    assert_eq!(unexpected, vec!["params.bogus: unexpected parameter"]);

    let errs = validate_params(&json!({"name": "a", "count": 1}), &schema);
    assert_eq!(errs, vec!["params.name: string length 1 < minLength 2"]);
    let errs = validate_params(&json!({"name": "abcdef", "count": 1}), &schema);
    assert_eq!(errs, vec!["params.name: string length 6 > maxLength 5"]);

    let errs = validate_params(&json!({"name": "ab", "count": 0}), &schema);
    assert_eq!(errs, vec!["params.count: 0 < minimum 1"]);
    let errs = validate_params(&json!({"name": "ab", "count": 11}), &schema);
    assert_eq!(errs, vec!["params.count: 11 > maximum 10"]);

    let errs = validate_params(&json!({"name": "ab", "count": 1.5}), &schema);
    assert_eq!(
        errs,
        vec!["params.count: expected type integer, got number: send 1"]
    );
    // JSON Schema treats an integral float as an integer.
    assert!(validate_params(&json!({"name": "ab", "count": 3.0}), &schema).is_empty());

    let errs = validate_params(&json!({"name": "ab", "count": 1, "ratio": 0}), &schema);
    assert_eq!(errs, vec!["params.ratio: 0 <= exclusiveMinimum 0"]);
    let errs = validate_params(&json!({"name": "ab", "count": 1, "ratio": 1}), &schema);
    assert_eq!(errs, vec!["params.ratio: 1 >= exclusiveMaximum 1"]);

    let errs = validate_params(&json!({"name": "ab", "count": 1, "tags": ["x"]}), &schema);
    assert_eq!(errs, vec!["params.tags: array length 1 < minItems 2"]);
    let errs = validate_params(
        &json!({"name": "ab", "count": 1, "tags": ["a", "b", "c", "d"]}),
        &schema,
    );
    assert_eq!(errs, vec!["params.tags: array length 4 > maxItems 3"]);
    let errs = validate_params(
        &json!({"name": "ab", "count": 1, "tags": ["a", 2]}),
        &schema,
    );
    assert_eq!(
        errs,
        vec!["params.tags[1]: expected type string, got integer: send \"text\""]
    );

    let errs = validate_params(&json!({"name": "ab", "count": 1, "nested": {}}), &schema);
    assert_eq!(errs, vec!["params.nested.x: missing required parameter"]);
    let errs = validate_params(
        &json!({"name": "ab", "count": 1, "nested": {"x": 1, "y": 2}}),
        &schema,
    );
    assert_eq!(errs, vec!["params.nested.y: unexpected parameter"]);

    let errs = validate_params(&json!({"name": "ab", "count": 1, "mode": "c"}), &schema);
    assert!(errs[0].contains("must be one of"), "{errs:?}");

    assert!(validate_params(&json!({"name": "ab", "count": 1, "maybe": null}), &schema).is_empty());
    let errs = validate_params(&json!({"name": "ab", "count": 1, "maybe": 5}), &schema);
    assert!(errs[0].contains("expected type"), "{errs:?}");

    assert_eq!(
        validate_params(&json!([1, 2]), &schema),
        vec!["params must be a JSON object"]
    );
}

#[test]
fn validator_variants_maps_and_tuples() {
    let any_of = json!({
        "type": "object",
        "properties": {
            "target": {
                "anyOf": [
                    {"type": "string"},
                    {"type": "array", "items": {"type": "integer"}, "minItems": 1}
                ]
            }
        },
        "additionalProperties": false
    });
    assert!(validate_params(&json!({"target": "MESH"}), &any_of).is_empty());
    assert!(validate_params(&json!({"target": [1, 2]}), &any_of).is_empty());
    for bad in [
        json!({"target": 5}),
        json!({"target": []}),
        json!({"target": ["x"]}),
    ] {
        let errs = validate_params(&bad, &any_of);
        assert_eq!(
            errs,
            vec!["params.target: value does not match any allowed schema variant"]
        );
    }

    let one_of = json!({
        "type": "object",
        "properties": {
            "value": {
                "oneOf": [
                    {"type": "string"},
                    {"type": "string", "minLength": 3}
                ]
            }
        },
        "additionalProperties": false
    });
    assert!(validate_params(&json!({"value": "ab"}), &one_of).is_empty());
    let errs = validate_params(&json!({"value": "abc"}), &one_of);
    assert_eq!(
        errs,
        vec!["params.value: value must match exactly one schema variant (matched 2)"]
    );
    let errs = validate_params(&json!({"value": 5}), &one_of);
    assert_eq!(
        errs,
        vec!["params.value: value must match exactly one schema variant (matched 0)"]
    );

    let map_schema = json!({
        "type": "object",
        "additionalProperties": {"type": "string"}
    });
    assert!(validate_params(&json!({"a": "ok"}), &map_schema).is_empty());
    assert_eq!(
        validate_params(&json!({"a": 1}), &map_schema),
        vec!["params.a: expected type string, got integer: send \"text\""]
    );

    let tuple_schema = json!({
        "type": "object",
        "properties": {
            "pair": {
                "type": "array",
                "items": [{"type": "string"}, {"type": "integer"}]
            }
        },
        "additionalProperties": false
    });
    assert!(validate_params(&json!({"pair": ["a", 1]}), &tuple_schema).is_empty());

    let all_of = json!({
        "type": "object",
        "properties": {
            "value": {
                "allOf": [
                    {"type": "string"},
                    {"minLength": 3}
                ]
            }
        },
        "additionalProperties": false
    });
    assert_eq!(
        validate_params(&json!({"value": "ab"}), &all_of),
        vec!["params.value: string length 2 < minLength 3"]
    );

    let unique = json!({
        "type": "object",
        "properties": {
            "ids": {"type": "array", "uniqueItems": true, "items": {"type": "integer"}}
        },
        "additionalProperties": false
    });
    assert_eq!(
        validate_params(&json!({"ids": [1, 1]}), &unique),
        vec!["params.ids[1]: duplicate item (uniqueItems)"]
    );

    let min_props = json!({
        "type": "object",
        "properties": {
            "value": {"type": "object", "minProperties": 2}
        },
        "additionalProperties": false
    });
    assert_eq!(
        validate_params(&json!({"value": {"a": 1}}), &min_props),
        vec!["params.value: object has 1 properties < minProperties 2"]
    );
}

#[test]
fn catalog_has_expected_core_commands() {
    let names = registry().names();
    for (prefix, expected) in [
        ("session.", 6usize),
        ("snapshot.", 3),
        ("scene.", 5),
        ("config.", 2),
        ("job.", 4),
        ("camera.", 2),
        ("render.", 3),
        ("asset.", 5),
        ("schema.", 2),
    ] {
        let count = names.iter().filter(|name| name.starts_with(prefix)).count();
        assert_eq!(count, expected, "category {prefix} has {count} commands");
    }

    let mut seen = std::collections::BTreeSet::new();
    let mut seen_mcp = std::collections::BTreeSet::new();
    for name in &names {
        assert!(seen.insert(name.clone()), "duplicate command {name}");
        let spec = registry().get(name).unwrap();
        assert!(
            seen_mcp.insert(spec.mcp_tool_name()),
            "duplicate MCP tool name for {name}"
        );
    }

    for category in [
        "session", "snapshot", "scene", "config", "job", "camera", "render", "asset", "schema",
    ] {
        for spec in registry()
            .all()
            .into_iter()
            .filter(|spec| spec.category == category)
        {
            assert!(
                spec.name.starts_with(&format!("{category}.")),
                "{} is in category {category}",
                spec.name
            );
            // A mutating command says what it changes. A read-only one states side
            // effects only when it has an effect outside the scene (a file written, VRAM
            // held, the frame restored afterwards), else nothing: the flag already says it.
            assert!(
                !spec.mutating || !spec.side_effects.is_empty(),
                "{} mutates and must state its side_effects",
                spec.name
            );
            assert!(
                !spec.cost_hint.is_empty(),
                "{} missing cost_hint",
                spec.name
            );
            assert!(!spec.examples.is_empty(), "{} missing examples", spec.name);
            assert_eq!(
                spec.params_schema["type"],
                json!("object"),
                "{} params schema",
                spec.name
            );
            assert_eq!(
                spec.result_schema["type"],
                json!("object"),
                "{} result schema",
                spec.name
            );
            // One shape, or alternative shapes (oneOf) that each require fields.
            let shapes = match spec.result_schema["oneOf"].as_array() {
                Some(branches) => branches.iter().collect(),
                None => vec![&spec.result_schema],
            };
            assert!(
                shapes.iter().all(|shape| shape["required"]
                    .as_array()
                    .is_some_and(|required| !required.is_empty())),
                "{} result schema has no required fields",
                spec.name
            );
            for example in &spec.examples {
                assert!(
                    !example.note.is_empty(),
                    "{} example without note",
                    spec.name
                );
                let errs = validate_params(&example.params, &spec.params_schema);
                assert!(
                    errs.is_empty(),
                    "{} example {} invalid: {errs:?}",
                    spec.name,
                    example.params
                );
            }
            let errs = validate_params(&json!({"__unexpected__": 1}), &spec.params_schema);
            assert!(
                errs.iter().any(|err| err.contains("unexpected parameter")),
                "{} should reject unknown params: {errs:?}",
                spec.name
            );
        }
    }

    assert_eq!(
        registry().get_by_mcp_name("snapshot_save").unwrap().name,
        "snapshot.save"
    );
    assert_eq!(
        registry()
            .search("snapshot")
            .iter()
            .filter(|spec| spec.category == "snapshot")
            .count(),
        3
    );
    let grouped = registry().by_category();
    assert_eq!(grouped["config"].len(), 2);
}

#[test]
fn core_command_parameter_contracts() {
    // session.*
    assert_err(
        "session.open",
        json!({}),
        "params.path: missing required parameter",
    );
    assert_err("session.open", json!({"path": ""}), "minLength 1");
    assert_ok("session.open", json!({"path": "/data/scene.blend"}));
    // allow_scripts and run_scripts are gone: opening never executes embedded scripts.
    assert_err(
        "session.open",
        json!({"path": "/data/scene.blend", "run_scripts": true}),
        "unexpected parameter",
    );
    assert_err(
        "session.open",
        json!({"path": "/data/scene.blend", "allow_scripts": true}),
        "unexpected parameter",
    );
    assert_err("session.reset", json!({"width": 3}), "< minimum 4");
    assert_ok(
        "session.reset",
        json!({"width": 320, "height": 180, "samples": 4, "fps": 24}),
    );
    assert_ok("session.reset", json!({"samples": 5000, "width": 8192}));
    assert_err("session.reset", json!({"width": 70000}), "> maximum 65536");
    assert_err(
        "session.save",
        json!({"path": "/tmp/a.blend", "pretty": true}),
        "unexpected parameter",
    );

    // snapshot.*
    let long_name = "x".repeat(129);
    assert_err(
        "snapshot.save",
        json!({"name": long_name}),
        "> maxLength 128",
    );
    assert_ok(
        "snapshot.save",
        json!({"name": "base", "note": "clean blockout"}),
    );
    assert_ok("snapshot.save", json!({}));
    assert_err("snapshot.restore", json!({"steps": 0}), "> maximum -1");
    assert_ok("snapshot.restore", json!({"steps": -1}));
    assert_ok("snapshot.restore", json!({"name": "base"}));
    assert_ok("snapshot.diff", json!({"name": "base"}));

    // scene.*
    assert_ok("scene.inspect", json!({"type_filter": "MESH"}));
    assert_ok(
        "scene.inspect",
        json!({"type_filter": ["MESH", "LIGHT"], "limit": 10}),
    );
    assert_err(
        "scene.inspect",
        json!({"type_filter": [1]}),
        "does not match any allowed schema variant",
    );
    assert_err(
        "scene.inspect",
        json!({"include_bounds": "yes"}),
        "expected type boolean, got string",
    );
    assert_err("scene.inspect", json!({"limit": -1}), "< minimum 0");
    assert_err(
        "scene.object_inspect",
        json!({"frames": []}),
        "params.frames",
    );
    assert_ok("scene.object_inspect", json!({"name": "Cube", "frame": 48}));
    assert_ok("scene.object_inspect", json!({}));
    assert_ok("scene.validate", json!({}));

    // config.*
    assert_ok("config.get", json!({}));
    assert_err("config.set", json!({}), "< minProperties 1");
    assert_err(
        "config.set",
        json!({"log_level": "loud"}),
        "params.log_level: value \"loud\" must be one of",
    );
    assert_err(
        "config.set",
        json!({"bogus": 1}),
        "params.bogus: unexpected parameter",
    );
    assert_err(
        "config.set",
        json!({"values": {"log_level": "debug"}}),
        "params.values: unexpected parameter",
    );
    assert_err(
        "config.set",
        json!({"key": "log_level", "value": "debug"}),
        "params.key: unexpected parameter",
    );
    assert_ok(
        "config.set",
        json!({"default_timeout_ms": 4, "log_level": "debug"}),
    );

    // job.*
    assert_ok("job.list", json!({}));
    assert_ok("job.list", json!({"state": "running", "limit": 10}));
    assert_ok("job.list", json!({"state": ["queued", "failed"]}));
    assert_err(
        "job.list",
        json!({"state": "waiting"}),
        "does not match any allowed schema variant",
    );
    assert_err(
        "job.list",
        json!({"state": []}),
        "does not match any allowed schema variant",
    );
    assert_err("job.list", json!({"limit": 0}), "< minimum 1");
    assert_err(
        "job.status",
        json!({}),
        "params.job_id: missing required parameter",
    );
    assert_err("job.status", json!({"job_id": ""}), "minLength 1");
    assert_err(
        "job.wait",
        json!({"job_id": "j", "timeout_ms": -1}),
        "< minimum 0",
    );
    assert_err(
        "job.wait",
        json!({"job_id": "j", "timeout_ms": 86_400_001}),
        "> maximum 86400000",
    );
    assert_ok("job.wait", json!({"job_id": "j", "timeout_ms": 0}));
    assert_ok("job.cancel", json!({"job_id": "j"}));
}

#[test]
fn result_schemas_expose_documented_fields() {
    let diff = registry().get("snapshot.diff").unwrap();
    for kind in ["objects", "materials"] {
        let names = &diff.result_schema["properties"][kind];
        for field in ["added", "removed", "changed"] {
            assert!(
                names["required"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|value| value == field),
                "snapshot.diff {kind} needs {field}"
            );
        }
    }
    let datablocks = &diff.result_schema["properties"]["datablocks"];
    for kind in [
        "scenes",
        "lights",
        "cameras",
        "meshes",
        "actions",
        "worlds",
        "collections",
        "armatures",
        "node_trees",
        "other",
    ] {
        assert!(
            datablocks["properties"][kind].is_object(),
            "snapshot.diff datablocks needs {kind}"
        );
    }

    let config_get = registry().get("config.get").unwrap();
    let config_props = &config_get.result_schema["properties"]["config"]["properties"];
    assert!(config_props["default_timeout_ms"].is_object());
    assert!(
        config_props["cache_dir"]["type"]
            .as_array()
            .unwrap()
            .iter()
            .any(|value| value == "null")
    );

    let wait = registry().get("job.wait").unwrap();
    assert!(wait.result_schema["properties"]["timed_out"].is_object());
    assert!(wait.result_schema["properties"]["error"].is_object());
    // Job records expose the daemon's real field names: state/cmd/created_at/frame.
    let statuses = wait.result_schema["properties"]["state"]["enum"]
        .as_array()
        .unwrap();
    assert!(statuses.iter().any(|value| value == "cancelled"));
    assert!(statuses.iter().any(|value| value == "succeeded"));
    assert!(
        wait.result_schema["required"]
            .as_array()
            .unwrap()
            .iter()
            .any(|value| value == "timed_out")
    );
    for field in ["cmd", "created_at", "frame"] {
        assert!(
            wait.result_schema["properties"][field].is_object(),
            "job.wait must document the real record field {field}"
        );
    }
    assert!(
        wait.result_schema["properties"].get("command").is_none(),
        "job.wait must not document a non-existent command field"
    );

    // Object rows carry world_bbox, whether the call asks for rows or the overview.
    let scene_inspect = registry().get("scene.inspect").unwrap();
    let row = &scene_inspect.result_schema["properties"]["objects"]["items"];
    assert!(row["properties"]["world_bbox"].is_object(), "{row}");
}

/// mesh.bmesh_ops's schema names the op of every entry (each op's own parameters are checked by
/// the handler against its op's schema, see ba-commands' rs06 test).
#[test]
fn bmesh_ops_entries_must_name_a_known_op() {
    let ops = |ops: Value| json!({"object": "Cube", "ops": ops});
    assert_ok(
        "mesh.bmesh_ops",
        ops(json!([{"op": "bevel", "segments": 3}])),
    );
    assert_err(
        "mesh.bmesh_ops",
        ops(json!([{"cuts": 2}])),
        "params.ops[0].op",
    );
    assert_err(
        "mesh.bmesh_ops",
        ops(json!([{"op": "spin"}])),
        "params.ops[0].op",
    );
    assert_err("mesh.bmesh_ops", ops(json!([])), "params.ops");
    for name in ba_spec::specs::mesh::op_names() {
        let schema = ba_spec::specs::mesh::op_schema(&name).expect("op schema");
        assert!(
            validate_params(&json!({"op": name}), &schema).is_empty(),
            "{name}"
        );
        assert!(
            !validate_params(&json!({"op": name, "nope": 1}), &schema).is_empty(),
            "{name}"
        );
    }
}

#[test]
fn mutating_and_image_flags_are_accurate() {
    let expectations = [
        ("session.ping", false, false),
        ("session.info", false, false),
        ("session.reset", true, false),
        ("session.open", true, false),
        ("session.save", true, false),
        ("session.shutdown", true, false),
        ("snapshot.save", true, false),
        ("snapshot.restore", true, false),
        ("snapshot.diff", false, false),
        ("scene.inspect", false, false),
        ("scene.object_inspect", false, false),
        ("scene.validate", false, false),
        ("scene.overlaps", false, false),
        ("scene.lint", false, false),
        ("camera.project", false, false),
        ("camera.fit", true, false),
        ("config.get", false, false),
        ("config.set", true, false),
        ("job.list", false, false),
        ("job.status", false, false),
        ("job.wait", false, false),
        ("job.cancel", true, false),
        ("mesh.bmesh_ops", true, false),
        ("mesh.sculpt_strokes", true, false),
        ("mesh.remesh", true, false),
        ("mesh.boolean", true, false),
        ("mesh.inspect", false, false),
        ("mesh.decimate", true, false),
        ("mesh.from_buffers", true, false),
        ("mesh.compare", false, false),
        ("mesh.evaluate", true, false),
        ("render.frame", false, true),
        ("render.contact_sheet", false, true),
        ("render.sequence", false, false),
        ("bake.physics", true, false),
        ("bake.clear", true, false),
        ("bake.maps", true, false),
        ("bake.cycles", true, false),
        ("bake.snow", true, false),
        ("asset.library", false, false),
        ("asset.load", true, false),
        ("asset.import", true, false),
        ("asset.catalog", false, false),
        ("asset.export", false, false),
        ("image.save", false, false),
        ("image.stats", false, false),
        ("image.diff", false, false),
        ("image.resize", false, false),
        ("export.glb", false, false),
        ("texture.project", false, false),
        ("texture.extract", false, false),
        ("texture.delight", false, false),
        ("schema.search", false, false),
        ("schema.describe", false, false),
        ("program.run", true, true),
    ];
    assert_eq!(expectations.len(), 55);
    for (name, mutating, returns_image) in expectations {
        let spec = registry()
            .get(name)
            .unwrap_or_else(|| panic!("missing {name}"));
        assert_eq!(spec.mutating, mutating, "{name} mutating flag");
        assert_eq!(
            spec.returns_image, returns_image,
            "{name} returns_image flag"
        );
    }
}
