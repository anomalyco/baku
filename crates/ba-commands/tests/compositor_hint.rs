//! scene.validate's compositor fix_hints name properties the scene has: setting them as the hint
//! says, from script.run, clears the warning (compositor_unbound binds the tree,
//! compositor_disabled turns compositing on).

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};

/// Validate, follow the fix_hint of the issue `code` and check the issue is gone.
fn follow(ok: &mut dyn FnMut(&str, Value) -> Value, code: &str) {
    let issues = ok("scene.validate", json!({}))["issues"].clone();
    let issue = issues
        .as_array()
        .unwrap()
        .iter()
        .find(|issue| issue["code"] == code)
        .unwrap_or_else(|| panic!("{code} expected: {issues}"))
        .clone();
    let hint = issue["fix_hint"].as_str().unwrap().to_string();
    let set: Value = hint
        .strip_prefix("Set ")
        .and_then(|rest| rest.split_once(" on the scene"))
        .and_then(|(params, _)| serde_json::from_str(params).ok())
        .unwrap_or_else(|| panic!("the hint names scene properties to set: {hint}"));
    // Each named scene property takes the value; a string names the node tree.
    for (property, value) in set.as_object().unwrap() {
        let value = match value {
            Value::String(name) => format!("D.node_groups.get({})", json!(name)),
            other => other.to_string(),
        };
        ok(
            "script.run",
            json!({"code": format!("C.scene.{property} = {value}; return true;")}),
        );
    }
    let codes: Vec<Value> = ok("scene.validate", json!({}))["issues"]
        .as_array()
        .unwrap()
        .iter()
        .map(|issue| issue["code"].clone())
        .collect();
    assert!(
        !codes.contains(&json!(code)),
        "following the hint clears {code}: {hint} -> {codes:?}"
    );
}

#[test]
fn compositor_hints_fix_what_they_warn_about() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut eng = NativeEngine::init_default(false).expect("ba_init failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("teartest-compositor-hint");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::Off,
        cycles_device: "CPU".into(),
        ..BaConfig::default()
    };
    let mut ok = |cmd: &str, params: Value| -> Value {
        handlers
            .dispatch(cmd, &params, &mut eng, &mut state, &mut cfg, &specs)
            .unwrap_or_else(|e| panic!("{cmd} {params} failed: {e:?}"))
    };

    ok(
        "script.run",
        json!({"code": r#"const group = D.node_groups.new("Comp", "CompositorNodeTree");
group.interface.new_socket("Image", {in_out: "OUTPUT", socket_type: "NodeSocketColor"});
const rl = group.nodes.new("CompositorNodeRLayers");
const out = group.nodes.new("NodeGroupOutput");
group.links.new(rl.outputs[0], out.inputs[0]);
C.scene.compositing_node_group = null;
C.scene.render.use_compositing = true;
return true;"#}),
    );
    follow(&mut ok, "compositor_unbound");

    ok(
        "script.run",
        json!({"code": "C.scene.render.use_compositing = false; return true;"}),
    );
    follow(&mut ok, "compositor_disabled");
}

#[test]
fn missing_scene_node_tree_points_to_blender_53_compositor() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut eng = NativeEngine::init_default(false).unwrap();
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("scene-compositor-hint");
    let mut config = BaConfig::default();
    for code in [
        "C.scene.use_nodes=true; const t=C.scene.node_tree; return t.nodes;",
        "return C.scene.path_resolve('node_tree');",
    ] {
        let error = handlers
            .dispatch(
                "script.run",
                &json!({"code":code}),
                &mut eng,
                &mut state,
                &mut config,
                &specs,
            )
            .unwrap_err();
        let hint = error.fix_hint.unwrap();
        assert!(
            hint.contains("scene.compositing_node_group") && hint.contains("bloom:true"),
            "{hint}"
        );
    }
}
