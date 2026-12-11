//! scene.validate's compositor_unbound fix_hint names a property the scene has: setting it as
//! the hint says, from script.run, binds the tree and clears the warning.

#![cfg(feature = "script")]

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::BlenderEngine;
use serde_json::{Value, json};

#[test]
fn compositor_unbound_hint_binds_the_tree() {
    let eng = BlenderEngine::init_default(false).expect("ba_init failed");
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
            .dispatch(cmd, &params, &eng, &mut state, &mut cfg, &specs)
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
    let issues = ok("scene.validate", json!({}))["issues"].clone();
    let issue = issues
        .as_array()
        .unwrap()
        .iter()
        .find(|issue| issue["code"] == "compositor_unbound")
        .unwrap_or_else(|| panic!("an unbound tree with nodes warns: {issues}"))
        .clone();
    let hint = issue["fix_hint"].as_str().unwrap();
    let set: Value = hint
        .strip_prefix("Set ")
        .and_then(|rest| rest.split_once(" on the scene"))
        .and_then(|(params, _)| serde_json::from_str(params).ok())
        .unwrap_or_else(|| panic!("the hint names scene properties to set: {hint}"));

    // Follow the hint: each named scene property takes the named tree.
    for (property, name) in set.as_object().unwrap() {
        ok(
            "script.run",
            json!({"code": format!(
                "C.scene.{property} = D.node_groups.get({name}); return true;"
            )}),
        );
    }
    let codes: Vec<Value> = ok("scene.validate", json!({}))["issues"]
        .as_array()
        .unwrap()
        .iter()
        .map(|issue| issue["code"].clone())
        .collect();
    assert!(
        !codes.contains(&json!("compositor_unbound")),
        "following the hint binds the tree: {hint} -> {codes:?}"
    );
}
