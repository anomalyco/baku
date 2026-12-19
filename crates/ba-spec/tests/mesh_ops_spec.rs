//! Remesh, boolean, inspect and decimate specs, routed through ba_exec and off the MCP tool list.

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
    for name in ["mesh.remesh", "mesh.decimate"] {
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
fn boolean_and_inspect_are_registered_off_the_mcp_tool_list() {
    let registry = registry();
    for name in ["mesh.boolean", "mesh.inspect"] {
        let spec = spec(name);
        assert_eq!(spec.category, "mesh");
        assert_eq!(
            spec.mcp_endpoint(),
            "ba_exec",
            "{name} should route via ba_exec"
        );
        assert!(SpecRegistry::via_exec(name), "{name}");
        assert!(!registry.mcp_commands().iter().any(|s| s.name == name));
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
        let result_props = spec.result_schema["properties"].as_object().unwrap();
        for key in [
            "object",
            "vertices",
            "triangles",
            "watertight",
            "non_manifold_edges",
            "boundary_edges",
            "connected_components",
            "genus",
            "signed_volume",
            "bbox",
        ] {
            assert!(result_props.contains_key(key), "{name} result misses {key}");
        }
    }
    assert!(spec("mesh.boolean").mutating);
    assert!(!spec("mesh.inspect").mutating);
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
fn boolean_schema_operations_and_operands() {
    let spec = spec("mesh.boolean");
    let props = &spec.params_schema["properties"];
    assert_eq!(
        props["operation"]["enum"],
        json!(["union", "difference", "intersect"])
    );
    assert_eq!(props["name"]["default"], "Boolean");
    assert_eq!(spec.result_schema["additionalProperties"], true);
    assert_eq!(
        spec.result_schema["properties"]["object"]["type"],
        json!(["string", "null"])
    );
    for ok in [
        json!({"operation": "union", "base": "A", "cutters": "B"}),
        json!({"operation": "difference", "base": "A", "cutters": ["B", "C"], "name": "Cut"}),
        json!({"operation": "intersect", "base": {"type": "sphere", "radius": 1.0}, "cutters": {"type": "box", "size": [1, 2, 3]}}),
        json!({"operation": "union", "base": "A", "cutters": [{"type": "cylinder", "radius": 0.5, "height": 2, "segments": 3, "center": [0, 0, 0]}, "B"]}),
        json!({"operation": "union", "base": "A", "cutters": {"type": "sphere", "radius": 1, "segments": 2048, "rings": 1024}}),
    ] {
        assert!(
            validate_params(&ok, &spec.params_schema).is_empty(),
            "boolean should accept {ok}: {:?}",
            validate_params(&ok, &spec.params_schema)
        );
    }
    for bad in [
        json!({}),
        json!({"operation": "union", "base": "A"}),
        json!({"operation": "union", "cutters": "B"}),
        json!({"base": "A", "cutters": "B"}),
        json!({"operation": "xor", "base": "A", "cutters": "B"}),
        json!({"operation": "union", "base": "", "cutters": "B"}),
        json!({"operation": "union", "base": ["A"], "cutters": "B"}),
        json!({"operation": "union", "base": "A", "cutters": []}),
        json!({"operation": "union", "base": "A", "cutters": [1]}),
        json!({"operation": "union", "base": "A", "cutters": {"type": "sphere", "radius": 0}}),
        json!({"operation": "union", "base": "A", "cutters": {"type": "sphere", "radius": 1, "segments": 2}}),
        json!({"operation": "union", "base": "A", "cutters": {"type": "sphere", "radius": 1, "rings": 1}}),
        json!({"operation": "union", "base": "A", "cutters": {"type": "box", "size": [1, 0, 1]}}),
        json!({"operation": "union", "base": "A", "cutters": {"type": "box", "size": [1, 1]}}),
        json!({"operation": "union", "base": "A", "cutters": {"type": "cylinder", "radius": 1, "height": 0}}),
        json!({"operation": "union", "base": "A", "cutters": {"type": "cone", "radius": 1}}),
        json!({"operation": "union", "base": "A", "cutters": "B", "nope": 1}),
        json!({"operation": "union", "base": "A", "cutters": "B", "name": ""}),
    ] {
        assert!(
            !validate_params(&bad, &spec.params_schema).is_empty(),
            "boolean should reject {bad}"
        );
    }
}

#[test]
fn inspect_schema_and_result_fields() {
    let spec = spec("mesh.inspect");
    assert_eq!(spec.params_schema["required"], json!(["object"]));
    assert!(validate_params(&json!({"object": "Cube"}), &spec.params_schema).is_empty());
    for bad in [
        json!({}),
        json!({"object": ""}),
        json!({"object": "Cube", "nope": 1}),
    ] {
        assert!(
            !validate_params(&bad, &spec.params_schema).is_empty(),
            "inspect should reject {bad}"
        );
    }
    assert_eq!(
        spec.result_schema["required"],
        json!([
            "object",
            "vertices",
            "triangles",
            "watertight",
            "non_manifold_edges",
            "boundary_edges",
            "connected_components",
            "genus",
            "signed_volume",
            "bbox"
        ])
    );
    assert_eq!(
        spec.result_schema["properties"]["genus"]["type"],
        json!(["integer", "null"])
    );
    assert_eq!(
        spec.result_schema["properties"]["bbox"]["required"],
        json!(["min", "max"])
    );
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
