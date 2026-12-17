//! Remesh, boolean and decimate specs, routed through ba_exec and off the MCP tool list.

use ba_spec::{SpecRegistry, validate_params};
use serde_json::json;

fn registry() -> SpecRegistry {
    SpecRegistry::load_all()
}

fn spec(name: &str) -> ba_spec::CommandSpec {
    registry()
        .get(name)
        .unwrap_or_else(|| panic!("missing {name}"))
        .clone()
}

#[test]
fn mesh_ops_are_registered_off_the_mcp_tool_list() {
    let registry = registry();
    for name in ["mesh.remesh", "mesh.boolean", "mesh.decimate"] {
        let spec = spec(name);
        assert_eq!(spec.category, "mesh");
        assert_eq!(
            spec.mcp_endpoint(),
            "ba_exec",
            "{name} should route via ba_exec"
        );
        assert!(SpecRegistry::via_exec(name), "{name}");
        assert!(!registry.mcp_commands().iter().any(|s| s.name == name));
        assert!(spec.mutating, "{name} mutating");
        assert!(!spec.returns_image, "{name} returns_image");
        assert!(!spec.examples.is_empty(), "{name} examples");
        for example in &spec.examples {
            assert!(
                validate_params(&example.params, &spec.params_schema).is_empty(),
                "{name} example {} invalid: {:?}",
                example.params,
                validate_params(&example.params, &spec.params_schema)
            );
        }
        assert_eq!(
            spec.result_schema["required"],
            json!(["object", "vertices", "triangles"]),
            "{name} result"
        );
        let result_props = spec.result_schema["properties"].as_object().unwrap();
        let mut keys: Vec<&str> = result_props.keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            ["gpu_slot", "gpu_wait_ms", "object", "triangles", "vertices"],
            "{name} result props"
        );
        assert_eq!(result_props["vertices"]["type"], "integer");
        assert_eq!(result_props["triangles"]["type"], "integer");
    }
}

#[test]
fn remesh_schema_defaults_and_bounds() {
    let spec = spec("mesh.remesh");
    let props = &spec.params_schema["properties"];
    assert_eq!(
        props["mode"]["enum"],
        json!(["dual_contour", "surface_nets"])
    );
    assert_eq!(props["mode"]["default"], "dual_contour");
    assert_eq!(props["adaptivity"]["minimum"], 0.0);
    assert_eq!(props["adaptivity"]["exclusiveMaximum"], 1.0);
    assert_eq!(props["preserve_sharp"]["default"], true);
    assert_eq!(props["transfer_attributes"]["default"], true);
    assert!(
        validate_params(
            &json!({"object": "Hero", "voxel_size_mm": 1}),
            &spec.params_schema
        )
        .is_empty()
    );
    assert!(validate_params(&json!({"object": "Hero", "voxel_size_mm": 1, "mode": "surface_nets", "adaptivity": 0.5}), &spec.params_schema).is_empty());
    for bad in [
        json!({"object": "Hero"}),
        json!({"voxel_size_mm": 1}),
        json!({"object": "Hero", "voxel_size_mm": 0}),
        json!({"object": "Hero", "voxel_size_mm": -1}),
        json!({"object": "Hero", "voxel_size_mm": 1, "mode": "marching_cubes"}),
        json!({"object": "Hero", "voxel_size_mm": 1, "adaptivity": 1}),
        json!({"object": "Hero", "voxel_size_mm": 1, "adaptivity": -0.1}),
        json!({"object": "Hero", "voxel_size_mm": 1, "nope": true}),
    ] {
        assert!(
            !validate_params(&bad, &spec.params_schema).is_empty(),
            "remesh should reject {bad}"
        );
    }
}

#[test]
fn boolean_schema_ops_and_defaults() {
    let spec = spec("mesh.boolean");
    let props = &spec.params_schema["properties"];
    assert_eq!(
        props["op"]["enum"],
        json!([
            "union",
            "difference",
            "intersect",
            "smooth_union",
            "smooth_difference"
        ])
    );
    assert_eq!(props["voxel_size_mm"]["default"], 1.0);
    assert_eq!(props["smooth_radius_mm"]["default"], 2.0);
    assert!(
        validate_params(
            &json!({"a": "A", "b": "B", "op": "union"}),
            &spec.params_schema
        )
        .is_empty()
    );
    assert!(validate_params(&json!({"a": "A", "b": "B", "op": "smooth_difference", "voxel_size_mm": 0.5, "smooth_radius_mm": 3}), &spec.params_schema).is_empty());
    for bad in [
        json!({"a": "A", "b": "B"}),
        json!({"a": "A", "op": "union"}),
        json!({"b": "B", "op": "union"}),
        json!({"a": "A", "b": "B", "op": "xor"}),
        json!({"a": "A", "b": "B", "op": "union", "voxel_size_mm": 0}),
        json!({"a": "A", "b": "B", "op": "union", "smooth_radius_mm": -1}),
        json!({"a": "A", "b": "B", "op": "union", "nope": 1}),
    ] {
        assert!(
            !validate_params(&bad, &spec.params_schema).is_empty(),
            "boolean should reject {bad}"
        );
    }
}

#[test]
fn decimate_needs_exactly_one_of_ratio_or_target_tris() {
    let spec = spec("mesh.decimate");
    let props = &spec.params_schema["properties"];
    assert_eq!(props["preserve_uv_seams"]["default"], true);
    assert_eq!(props["preserve_boundaries"]["default"], true);
    for ok in [
        json!({"object": "Hero", "ratio": 0.5}),
        json!({"object": "Hero", "ratio": 1}),
        json!({"object": "Hero", "target_tris": 12000}),
        json!({"object": "Hero", "ratio": 0.5, "preserve_uv_seams": false, "preserve_boundaries": false}),
    ] {
        assert!(
            validate_params(&ok, &spec.params_schema).is_empty(),
            "decimate should accept {ok}: {:?}",
            validate_params(&ok, &spec.params_schema)
        );
    }
    for bad in [
        json!({"object": "Hero"}),
        json!({"object": "Hero", "ratio": 0.5, "target_tris": 12000}),
        json!({"object": "Hero", "ratio": 0}),
        json!({"object": "Hero", "ratio": 1.1}),
        json!({"object": "Hero", "target_tris": 0}),
        json!({"target_tris": 100}),
        json!({"object": "Hero", "target_tris": 100, "nope": 1}),
    ] {
        assert!(
            !validate_params(&bad, &spec.params_schema).is_empty(),
            "decimate should reject {bad}"
        );
    }
}
