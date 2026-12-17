//! Rigid-body solve, presets, alias and CLI discoverability contracts.

use ba_spec::{SpecRegistry, validate_params};
use serde_json::json;

fn registry() -> SpecRegistry {
    SpecRegistry::load_all()
}

#[test]
fn rigid_commands_exist_and_stay_off_the_mcp_wire_tool_list() {
    let registry = registry();
    for name in ["rigid.solve", "rigid.presets"] {
        let spec = registry
            .get(name)
            .unwrap_or_else(|| panic!("missing {name}"));
        assert_eq!(spec.category, "rigid");
        assert_eq!(
            spec.mcp_endpoint(),
            "ba_exec",
            "{name} should route via ba_exec"
        );
        assert!(SpecRegistry::via_exec(name));
        assert!(!registry.mcp_commands().iter().any(|s| s.name == name));
        assert!(!spec.examples.is_empty());
        for example in &spec.examples {
            assert!(
                validate_params(&example.params, &spec.params_schema).is_empty(),
                "{name} example {} invalid",
                example.params
            );
        }
    }
    assert!(registry.get("rigid.solve").unwrap().mutating);
    assert!(!registry.get("rigid.presets").unwrap().mutating);
}

#[test]
fn bake_physics_accepts_rigid_aliases_solvers_and_presets() {
    let registry = registry();
    let bake = registry.get("bake.physics").unwrap();
    let phrase = |key: &str| {
        bake.params_schema["properties"][key]["enum"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str())
            .collect::<Vec<_>>()
    };
    let kinds = phrase("kind");
    assert!(kinds.contains(&"RIGIDBODY"));
    assert!(kinds.contains(&"RIGID_BODY"));
    let solvers = phrase("solver");
    for solver in ["AUTO", "MANTAFLOW", "BULLET", "GPU"] {
        assert!(
            solvers.contains(&solver),
            "bake.physics solver missing {solver}"
        );
    }
    assert_eq!(
        bake.params_schema["properties"]["solver"]["default"],
        "MANTAFLOW"
    );
    assert_eq!(
        phrase("rigid_preset"),
        vec!["preview", "balanced", "quality"]
    );
    assert_eq!(
        bake.params_schema["properties"]["rigid_preset"]["default"],
        "balanced"
    );
    for params in [
        json!({"kind": "RIGID_BODY"}),
        json!({"kind": "RIGIDBODY", "solver": "AUTO", "rigid_preset": "preview"}),
        json!({"kind": "RIGIDBODY", "solver": "BULLET", "rigid_preset": "quality"}),
        json!({"kind": "RIGID_BODY", "solver": "GPU", "rigid_preset": "balanced"}),
        json!({"kind": "FLUID", "solver": "MANTAFLOW"}),
        json!({"kind": "FLUID", "solver": "GPU"}),
    ] {
        assert!(
            validate_params(&params, &bake.params_schema).is_empty(),
            "bake.physics should accept {params}"
        );
    }
    for bad in [
        json!({"kind": "RIGIDBODY", "rigid_preset": "fast"}),
        json!({"kind": "RIGIDBODY", "solver": "XPBD"}),
    ] {
        assert!(
            !validate_params(&bad, &bake.params_schema).is_empty(),
            "bake.physics should reject {bad}"
        );
    }
}

#[test]
fn rigid_solve_mirrors_bake_with_rigid_defaults_and_same_result() {
    let registry = registry();
    let bake = registry.get("bake.physics").unwrap();
    let solve = registry.get("rigid.solve").unwrap();
    assert_eq!(solve.result_schema, bake.result_schema);
    let props = &solve.params_schema["properties"];
    assert_eq!(props["to_keyframes"]["default"], true);
    assert_eq!(props["solver"]["default"], "AUTO");
    assert_eq!(props["solver"]["enum"], json!(["AUTO", "BULLET", "GPU"]));
    assert_eq!(
        props["rigid_preset"]["enum"],
        json!(["preview", "balanced", "quality"])
    );
    assert_eq!(props["rigid_preset"]["default"], "balanced");
    assert_eq!(props["kind"]["enum"], json!(["RIGIDBODY", "RIGID_BODY"]));
    for params in [
        json!({}),
        json!({"kind": "RIGID_BODY", "solver": "GPU", "rigid_preset": "preview"}),
        json!({"frame_start": 1, "frame_end": 48, "to_keyframes": false, "solver": "BULLET"}),
    ] {
        assert!(
            validate_params(&params, &solve.params_schema).is_empty(),
            "rigid.solve should accept {params}"
        );
    }
    for bad in [
        json!({"kind": "CLOTH"}),
        json!({"solver": "MANTAFLOW"}),
        json!({"rigid_preset": "fast"}),
    ] {
        assert!(
            !validate_params(&bad, &solve.params_schema).is_empty(),
            "rigid.solve should reject {bad}"
        );
    }
}

#[test]
fn rigid_presets_lists_the_three_quality_presets() {
    let registry = registry();
    let spec = registry.get("rigid.presets").unwrap();
    let own: Vec<&String> = spec.params_schema["properties"]
        .as_object()
        .unwrap()
        .keys()
        .filter(|key| !ba_spec::job_options::JOB_OPTION_KEYS.contains(&key.as_str()))
        .collect();
    assert!(own.is_empty(), "rigid.presets takes no parameters: {own:?}");
    let presets = &spec.result_schema["properties"]["presets"];
    assert_eq!(presets["type"], "array");
    assert_eq!(
        presets["items"]["enum"],
        json!(["preview", "balanced", "quality"])
    );
    assert_eq!(spec.result_schema["required"], json!(["presets"]));
    assert!(validate_params(&json!({}), &spec.params_schema).is_empty());
    assert!(!validate_params(&json!({"nope": 1}), &spec.params_schema).is_empty());
}
