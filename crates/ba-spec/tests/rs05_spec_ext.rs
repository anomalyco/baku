//! RS-05 acceptance tests: agent-first specs for rig, animation, render, bake,
//! compositor, asset, schema oracle, embedded Python, add-ons and escape hatches.
//!
//! The tests are pure (no Blender init): they validate registry coverage, schema
//! strictness, example validity and v2-specific semantics
//! such as render preview modes and uncapped Python timeouts.

use ba_spec::schema::CommandSpec;
use ba_spec::{SpecRegistry, validate_params};
use serde_json::Value;

/// (command, category, mutating, returns_image) for every RS-05 command still kept: the
/// render, bake, asset and schema families. rig.*, render.configure, compositor.*,
/// python.run_file, addon.* and the rna/ops escape hatches were deleted; program.run and
/// the bpy binding replace them.
const EXPECTED: &[(&str, &str, bool, bool)] = &[
    ("render.frame", "render", false, true),
    ("render.contact_sheet", "render", false, true),
    ("render.sequence", "render", false, false),
    ("bake.physics", "bake", true, false),
    ("bake.clear", "bake", true, false),
    ("asset.library", "asset", false, false),
    ("asset.load", "asset", true, false),
    ("asset.import", "asset", true, false),
    ("asset.catalog", "asset", false, false),
    ("asset.export", "asset", false, false),
    ("schema.search", "schema", false, false),
    ("schema.describe", "schema", false, false),
];

fn rs05_specs() -> Vec<CommandSpec> {
    let names: Vec<&str> = EXPECTED.iter().map(|e| e.0).collect();
    let registry = SpecRegistry::load_all();
    names
        .iter()
        .map(|name| {
            registry
                .get(name)
                .unwrap_or_else(|| panic!("missing RS-05 command '{name}'"))
                .clone()
        })
        .collect()
}

fn param_property<'a>(spec: &'a CommandSpec, name: &str) -> &'a Value {
    let schema = &spec.params_schema;
    if let Some(props) = schema.get("properties") {
        return props
            .get(name)
            .unwrap_or_else(|| panic!("{}: missing param '{name}'", spec.name));
    }
    for branch in schema
        .get("anyOf")
        .and_then(|v| v.as_array())
        .unwrap_or_else(|| panic!("{}: params schema has no properties or anyOf", spec.name))
    {
        if let Some(v) = branch.get("properties").and_then(|p| p.get(name)) {
            return v;
        }
    }
    panic!(
        "{}: missing param '{name}' in every anyOf branch",
        spec.name
    )
}

/// Recursively check that object schemas are strict and complete.
fn assert_schema_quality(spec: &str, node: &Value, path: &str, errors: &mut Vec<String>) {
    if let Some(obj) = node.as_object() {
        let is_object = obj
            .get("type")
            .map(|t| match t {
                Value::String(s) => s == "object",
                Value::Array(types) => types.iter().any(|v| v == "object"),
                _ => false,
            })
            .unwrap_or(false);
        // A root anyOf/oneOf is closed by its branches (checked below); its own
        // properties only list keys every branch shares, such as the job options.
        let branched = obj.contains_key("anyOf") || obj.contains_key("oneOf");
        if is_object && obj.contains_key("properties") && !branched {
            match obj.get("additionalProperties") {
                Some(Value::Bool(false)) => {}
                Some(Value::Bool(true))
                    if ["inputs", "props", "args", "params", "batch", "custom_props"]
                        .iter()
                        .any(|k| path.ends_with(k)) => {}
                Some(Value::Object(_)) => {}
                other => errors.push(format!(
                    "{spec}: {path}: object schema must set additionalProperties=false (got {other:?})"
                )),
            }
            if let (Some(props), Some(required)) = (
                obj.get("properties").and_then(|v| v.as_object()),
                obj.get("required").and_then(|v| v.as_array()),
            ) {
                for r in required {
                    if let Some(name) = r.as_str()
                        && !props.contains_key(name)
                    {
                        errors.push(format!(
                            "{spec}: {path}: required '{name}' missing from properties"
                        ));
                    }
                }
            }
        }
        for (key, child) in obj {
            let child_path = if path.is_empty() {
                key.clone()
            } else {
                format!("{path}.{key}")
            };
            assert_schema_quality(spec, child, &child_path, errors);
        }
    } else if let Some(arr) = node.as_array() {
        for (i, child) in arr.iter().enumerate() {
            assert_schema_quality(spec, child, &format!("{path}[{i}]"), errors);
        }
    }
}

#[test]
fn rs05_registry_covers_all_commands_with_metadata() {
    let registry = SpecRegistry::load_all();
    let mut errors = Vec::new();
    for (name, category, mutating, returns_image) in EXPECTED {
        let Some(spec) = registry.get(name) else {
            errors.push(format!("missing '{name}'"));
            continue;
        };
        if spec.category != *category {
            errors.push(format!(
                "{name}: category '{}' != '{category}'",
                spec.category
            ));
        }
        if spec.mutating != *mutating {
            errors.push(format!("{name}: mutating {} != {mutating}", spec.mutating));
        }
        if spec.returns_image != *returns_image {
            errors.push(format!(
                "{name}: returns_image {} != {returns_image}",
                spec.returns_image
            ));
        }
        if spec.name != *name {
            errors.push(format!("{name}: embedded name '{}'", spec.name));
        }
        if spec.mcp_tool_name() != name.replace('.', "_") {
            errors.push(format!(
                "{name}: unexpected MCP tool name '{}'",
                spec.mcp_tool_name()
            ));
        }
    }
    let rs05_count = registry
        .all()
        .iter()
        .filter(|s| EXPECTED.iter().any(|e| e.0 == s.name))
        .count();
    if rs05_count != EXPECTED.len() {
        errors.push(format!(
            "expected {} RS-05 commands, found {rs05_count}",
            EXPECTED.len()
        ));
    }
    assert!(errors.is_empty(), "registry errors:\n{}", errors.join("\n"));
}

#[test]
fn rs05_specs_have_examples_and_object_schemas() {
    let mut errors = Vec::new();
    for spec in rs05_specs() {
        let name = &spec.name;
        if spec.examples.is_empty() {
            errors.push(format!("{name}: at least one example required"));
        }
        for (i, example) in spec.examples.iter().enumerate() {
            if !example.params.is_object() {
                errors.push(format!("{name}: example {i} params must be an object"));
            }
        }
        if spec.params_schema.get("type").and_then(|v| v.as_str()) != Some("object")
            && spec.params_schema.get("anyOf").is_none()
        {
            errors.push(format!(
                "{name}: params_schema must be an object schema or anyOf"
            ));
        }
        if spec.result_schema.get("type").and_then(|v| v.as_str()) != Some("object") {
            errors.push(format!("{name}: result_schema must be an object schema"));
        }
    }
    assert!(errors.is_empty(), "spec errors:\n{}", errors.join("\n"));
}

#[test]
fn rs05_examples_validate_against_params_schemas() {
    let mut errors = Vec::new();
    for spec in rs05_specs() {
        for (i, example) in spec.examples.iter().enumerate() {
            let errs = validate_params(&example.params, &spec.params_schema);
            for e in errs {
                errors.push(format!("{} example {i}: {e}", spec.name));
            }
        }
    }
    assert!(
        errors.is_empty(),
        "example validation errors:\n{}",
        errors.join("\n")
    );
}

#[test]
fn rs05_schemas_are_strict_and_required_fields_exist() {
    let mut errors = Vec::new();
    for spec in rs05_specs() {
        assert_schema_quality(&spec.name, &spec.params_schema, "params", &mut errors);
        assert_schema_quality(&spec.name, &spec.result_schema, "result", &mut errors);
    }
    assert!(
        errors.is_empty(),
        "schema quality errors:\n{}",
        errors.join("\n")
    );
}

#[test]
fn rs05_render_preview_semantics() {
    let registry = SpecRegistry::load_all();
    let frame = registry.get("render.frame").expect("render.frame");
    let mode = param_property(frame, "preset");
    assert_eq!(
        mode.get("enum"),
        Some(&serde_json::json!([
            "scene",
            "workbench",
            "wireframe",
            "eevee_fast",
            "eevee_full"
        ])),
    );
    assert_eq!(mode.get("default"), Some(&serde_json::json!("scene")));
    let result_props = frame.result_schema.get("properties").unwrap();
    for required in ["preview", "preset"] {
        assert!(
            result_props.get(required).is_some(),
            "preview result missing '{required}'"
        );
    }
    // Contact sheet offers the same strategies ("scene", its default: the scene's own engine
    // and settings), and the preview contract.
    let sheet = registry
        .get("render.contact_sheet")
        .expect("render.contact_sheet");
    let sheet_mode = param_property(sheet, "preset");
    assert_eq!(sheet_mode["default"], "scene");
    assert_eq!(Some(&sheet_mode["enum"]), mode.get("enum"));
    assert!(sheet.result_schema["properties"].get("preview").is_some());
    // Variant grids: per-tile labels, marker-named labels and a title header.
    assert_eq!(param_property(sheet, "labels")["type"], "array");
    assert_eq!(param_property(sheet, "labels")["items"]["type"], "string");
    assert_eq!(
        param_property(sheet, "labels_from_markers")["type"],
        "boolean"
    );
    assert_eq!(param_property(sheet, "title")["type"], "string");
    assert!(sheet.result_schema["properties"].get("labels").is_some());
    // Production stills and previews are image-returning; sequences are not.
    assert!(frame.returns_image);
    assert!(registry.get("render.frame").unwrap().returns_image);
    assert!(sheet.returns_image);
    assert!(!registry.get("render.sequence").unwrap().returns_image);
}

#[test]
fn rs05_asset_export_formats_match_contract() {
    let registry = SpecRegistry::load_all();
    let export = registry.get("asset.export").expect("asset.export");
    // Exchange formats only: .blend data-blocks come in through asset.load and a .blend file
    // is written by session.save.
    let format = param_property(export, "format");
    let listed = format
        .get("enum")
        .and_then(|v| v.as_array())
        .expect("format enum");
    let listed: Vec<&str> = listed.iter().filter_map(|v| v.as_str()).collect();
    for f in ["GLB", "GLTF", "USD", "OBJ", "STL", "PLY", "FBX"] {
        assert!(listed.contains(&f), "asset.export: missing format {f}");
    }
    assert!(!listed.contains(&"BLEND"), "asset.export writes no .blend");
    assert!(!listed.contains(&"ALEMBIC"), "asset.export has no native Alembic writer");
    // Omitted, the path's extension sets the format: no default to disagree with it.
    assert_eq!(format.get("default"), None);
    assert!(param_property(export, "path").get("minLength").is_some());
    assert_eq!(
        param_property(export, "apply_modifiers").get("type"),
        Some(&serde_json::json!("boolean"))
    );
    // The way in, with its own contract.
    let load = registry.get("asset.load").expect("asset.load");
    assert!(
        param_property(load, "datablocks")
            .get("minProperties")
            .is_some()
    );
    assert!(
        registry.get("asset.import").is_some(),
        "native glTF import is registered"
    );
}

#[test]
fn rs05_unknown_params_and_missing_required_are_rejected() {
    let registry = SpecRegistry::load_all();
    let frame = registry.get("render.frame").expect("render.frame");
    let errs = validate_params(&serde_json::json!({"bogus": 1}), &frame.params_schema);
    assert!(
        errs.iter().any(|e| e.contains("unexpected parameter")),
        "unknown render.frame param must be rejected: {errs:?}"
    );
    let inspect = registry
        .get("scene.object_inspect")
        .expect("scene.object_inspect");
    let errs = validate_params(
        &serde_json::json!({"objects": ["Cube"]}),
        &inspect.params_schema,
    );
    assert!(
        errs.is_empty(),
        "object_inspect rows default the frame: {errs:?}"
    );
    let export = registry.get("asset.export").expect("asset.export");
    let errs = validate_params(&serde_json::json!({}), &export.params_schema);
    assert!(
        errs.iter().any(|e| e.contains("path")),
        "asset.export needs path"
    );
}

#[test]
fn rs05_names_are_unique_across_registry() {
    let registry = SpecRegistry::load_all();
    let names = registry.names();
    let unique: std::collections::BTreeSet<&String> = names.iter().collect();
    assert_eq!(
        unique.len(),
        names.len(),
        "duplicate command names in registry"
    );
    let mcp: std::collections::BTreeSet<String> =
        registry.all().iter().map(|s| s.mcp_tool_name()).collect();
    assert_eq!(
        mcp.len(),
        names.len(),
        "duplicate MCP tool names in registry"
    );
}

#[test]
fn rs05_specs_serialize_round_trip() {
    for spec in rs05_specs() {
        let json = serde_json::to_string(&spec).expect("serialize");
        let decoded: CommandSpec = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(decoded.name, spec.name);
        assert_eq!(decoded.params_schema, spec.params_schema);
        assert_eq!(decoded.result_schema, spec.result_schema);
        assert_eq!(decoded.examples.len(), spec.examples.len());
        assert_eq!(decoded.mutating, spec.mutating);
        assert_eq!(decoded.returns_image, spec.returns_image);
    }
}
