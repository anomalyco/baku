//! A script.run result is the whole return value, never part of it in another type: up to 32 KiB
//! of JSON it is inline; past that `result` is null and `result_file` names a JSON file in the
//! session's scratch dir holding exactly the whole value, with `result_bytes` its size. MCP passes
//! the same on, in structuredContent and in its text.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};

#[test]
fn script_result_is_inline_or_in_a_file() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut eng = NativeEngine::init_default(false).expect("ba_init failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("teartest-script-result");
    let scratch = state.scratch_dir.clone();
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::Off,
        cycles_device: "CPU".into(),
        ..BaConfig::default()
    };
    let mut run = |code: &str| -> Value {
        handlers
            .dispatch(
                "script.run",
                &json!({"code": code}),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap_or_else(|e| panic!("script.run failed: {e:?}"))
    };

    // About 40 KB of JSON, past the 32 KiB inline limit: an object, as a build report would be.
    let big = "const items = {}; for (let i = 0; i < 1500; i++) items['item' + i] = {index: i, name: 'n' + i, w: i / 7}; return {count: 1500, items};";
    let over = run(big);
    assert!(
        over["result"].is_null(),
        "an oversized result is null: {}",
        &over.to_string()[..200.min(over.to_string().len())]
    );
    let path = over["result_file"]
        .as_str()
        .expect("result_file names the file");
    assert!(
        std::path::Path::new(path).starts_with(&scratch),
        "{path} is in the session scratch dir {}",
        scratch.display()
    );
    let text = std::fs::read_to_string(path).unwrap();
    assert_eq!(
        over["result_bytes"],
        json!(text.len()),
        "result_bytes is the file's size"
    );
    assert!(text.len() > 32 << 10, "{}", text.len());
    let whole: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(whole["count"], json!(1500));
    assert_eq!(whole["items"].as_object().unwrap().len(), 1500);
    assert_eq!(
        whole["items"]["item1499"],
        json!({"index": 1499, "name": "n1499", "w": 1499.0 / 7.0})
    );

    // A second oversized run gets its own file; the first stays.
    let again = run(big);
    assert_ne!(again["result_file"], over["result_file"], "{again}");
    assert!(std::path::Path::new(path).is_file());

    // Up to the limit nothing changes.
    let small = run("return {a: 1, b: [1, 2, 3], c: 'x'};");
    assert_eq!(small["result"], json!({"a": 1, "b": [1, 2, 3], "c": "x"}));
    assert!(
        small.get("result_file").is_none() && small.get("result_bytes").is_none(),
        "{small}"
    );
    assert_eq!(run("return 'short text';")["result"], json!("short text"));

    // MCP shows the same: null and the file, in structuredContent and its text.
    let spec = specs.get("script.run").unwrap();
    let mcp = ba_mcp::result::tool_result(spec, &over);
    assert!(
        mcp["structuredContent"]["result"].is_null(),
        "{}",
        mcp["structuredContent"]
    );
    assert_eq!(mcp["structuredContent"]["result_file"], over["result_file"]);
    let mcp_text: Value =
        serde_json::from_str(mcp["content"][0]["text"].as_str().unwrap()).unwrap();
    assert!(mcp_text["result"].is_null(), "{mcp_text}");
    assert_eq!(mcp_text["result_file"], over["result_file"]);
}
