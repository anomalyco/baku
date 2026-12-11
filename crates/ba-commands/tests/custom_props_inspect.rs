//! Custom properties that hold a data-block pointer (bpy's ob['k'] = some_id) or None (ob['k'] =
//! None, an empty pointer) are reported by scene.object_inspect and scene.inspect like any other
//! property: the data-block's name, or null.
//!
//! Blender is initialized once for this binary. No GPU, no render. Run with --test-threads=1.
#![cfg(feature = "script")]

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::{BlenderEngine, shared_engine};
use serde_json::{Value, json};

#[test]
fn pointer_and_none_properties_are_inspected() {
    shared_engine(main_test);
}

fn main_test(eng: &BlenderEngine) {
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("teartest-custom-props-inspect");
    let mut cfg = BaConfig::default();
    let mut call = |cmd: &str, params: Value| {
        handlers
            .dispatch(cmd, &params, eng, &mut state, &mut cfg, &specs)
            .unwrap_or_else(|e| panic!("{cmd} {params} failed: {e:?}"))
    };
    call("session.reset", json!({}));
    call(
        "script.run",
        json!({"code": "const ob = D.objects.new('Holder', null);\nC.scene.collection.objects.link(ob);\nob['empty'] = null;\nob['ptr'] = D.objects.new('Target', null);\nob['n'] = 2;"}),
    );

    let one = call("scene.object_inspect", json!({"name": "Holder"}));
    let props = &one["custom_props"];
    let value = |p: &Value| {
        if p.is_object() {
            p["value"].clone()
        } else {
            p.clone()
        }
    };
    assert_eq!(value(&props["empty"]), Value::Null, "{one}");
    assert!(
        props.get("empty").is_some(),
        "the None property is listed: {one}"
    );
    assert_eq!(value(&props["ptr"]), json!("Target"), "{one}");
    assert_eq!(value(&props["n"]), json!(2), "{one}");

    let rows = call(
        "scene.inspect",
        json!({"detail": true, "name_prefix": "Holder"}),
    );
    let row = rows["objects"]
        .as_array()
        .and_then(|objects| objects.iter().find(|o| o["name"] == "Holder"))
        .unwrap_or_else(|| panic!("no Holder row: {rows}"))
        .clone();
    let props = &row["custom_props"];
    assert!(props.get("empty").is_some(), "{row}");
    assert_eq!(value(&props["empty"]), Value::Null, "{row}");
    assert_eq!(value(&props["ptr"]), json!("Target"), "{row}");
}
