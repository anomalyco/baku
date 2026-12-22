//! Custom properties that hold a data-block pointer (bpy's ob['k'] = some_id) or None (ob['k'] =
//! None, an empty pointer) are reported by scene.object_inspect and scene.inspect like any other
//! property: the data-block's name, or null.
//!
//! Blender is initialized once for this binary. No GPU, no render. Run with --test-threads=1.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::{NativeEngine, shared_engine};
use serde_json::{Value, json};

#[test]
fn pointer_and_none_properties_are_inspected() {
    shared_engine(main_test);
}

fn main_test(eng: &mut NativeEngine) {
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("teartest-custom-props-inspect");
    let mut cfg = BaConfig::default();
    let mut call = |eng: &mut NativeEngine, cmd: &str, params: Value| {
        handlers
            .dispatch(cmd, &params, eng, &mut state, &mut cfg, &specs)
            .unwrap_or_else(|e| panic!("{cmd} {params} failed: {e:?}"))
    };
    call(eng, "session.reset", json!({}));
    call(
        eng,
        "script.run",
        json!({"code": "const ob = D.objects.new('Holder', null);\nC.scene.collection.objects.link(ob);\nD.objects.new('Target', null);\nob['empty'] = null;\nob['ptr'] = null;\nob['n'] = 2;"}),
    );
    // Point Holder['ptr'] (IDP_ID) at Target in SDNA so scene.inspect / object_inspect read a live IDP_ID pointer.
    {
        let doc = eng.document();
        let holder = doc.ids("OB").find(|v| v.id_name() == "Holder").unwrap();
        let target_old = doc.ids("OB").find(|v| v.id_name() == "Target").unwrap().old();
        let props = holder.follow("id.properties").unwrap();
        let ptr_prop = props.list("data.group").find(|p| p.string("name") == "ptr").unwrap();
        let field = ptr_prop.field("data.pointer").unwrap();
        let off = field.bytes().as_ptr() as usize - doc.as_bytes().as_ptr() as usize;
        let ptr_sz = doc.header().pointer_size;
        let mut raw = doc.as_bytes().to_vec();
        raw[off..off + ptr_sz].copy_from_slice(&target_old.to_le_bytes()[..ptr_sz]);
        *eng = NativeEngine::from_bytes(&raw).unwrap();
    }

    let one = call(eng, "scene.object_inspect", json!({"name": "Holder"}));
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
        eng,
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
