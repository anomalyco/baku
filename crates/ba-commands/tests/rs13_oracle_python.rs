//! RS-13 acceptance tests: the RNA/node/operator schema oracle (schema.search and
//! schema.describe). Blender is initialised ONCE, without a GPU: every case here is
//! introspection-only, so no render is required.

use ba_commands::{HandlerRegistry, SessionState};
use ba_core::engine_abi::{BaConfig, CommandError, ErrorCode};
use ba_commands::spec_abi::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};
use std::time::Instant;

struct Harness {
    engine: NativeEngine,
    handlers: HandlerRegistry,
    state: SessionState,
    config: BaConfig,
    specs: SpecRegistry,
}

impl Harness {
    fn call(&mut self, cmd: &str, params: Value) -> Result<Value, CommandError> {
        self.handlers.dispatch(
            cmd,
            &params,
            &mut self.engine,
            &mut self.state,
            &mut self.config,
            &self.specs,
        )
    }

    fn ok(&mut self, cmd: &str, params: Value) -> Value {
        self.call(cmd, params.clone())
            .unwrap_or_else(|e| panic!("{cmd} {params} failed: {e:?}"))
    }
}

#[test]
fn rs13_schema_oracle() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut engine = NativeEngine::init_default(false).expect("ba_init (no GPU) failed");
    engine
        .file_reset(320, 180, 4, 24)
        .expect("file_reset failed");

    let handlers = HandlerRegistry::new();
    for command in ["schema.search", "schema.describe"] {
        assert!(
            handlers.names().iter().any(|name| name == command),
            "missing handler {command}"
        );
    }

    let mut h = Harness {
        engine,
        handlers,
        state: SessionState::new("rs13-test"),
        config: BaConfig::default(),
        specs: SpecRegistry::load_all(),
    };

    // ------------------------------------------------------------------- schema.search
    let build_started = Instant::now();
    let first_search = h.ok("schema.search", json!({"query": "Principled", "limit": 5}));
    let first_elapsed = build_started.elapsed();
    assert_eq!(first_search["index_cached"], false);
    assert!(first_search["index_build_ms"].as_f64().unwrap() > 0.0);
    let items = first_search["items"].as_array().expect("items");
    assert!(!items.is_empty());
    assert_eq!(items[0]["id"], "ShaderNodeBsdfPrincipled");
    assert_eq!(items[0]["kind"], "shader_node");
    assert!(
        !items[0]["sockets_preview"]["inputs"]
            .as_array()
            .unwrap()
            .is_empty(),
        "node socket preview must be populated"
    );

    let cached_started = Instant::now();
    let mut cached_iterations = 0;
    let mut cached_result = Value::Null;
    for _ in 0..50 {
        cached_result = h.ok("schema.search", json!({"query": "Principled", "limit": 5}));
        cached_iterations += 1;
    }
    let cached_avg_us =
        cached_started.elapsed().as_secs_f64() * 1_000_000.0 / cached_iterations as f64;
    assert_eq!(cached_result["index_cached"], true);
    assert_eq!(cached_result["index_build_ms"], 0.0);
    assert_eq!(cached_result["items"][0]["id"], "ShaderNodeBsdfPrincipled");

    let modifier = h.ok(
        "schema.search",
        json!({"query": "Displace", "category": "modifier", "limit": 5}),
    );
    assert_eq!(modifier["items"][0]["kind"], "modifier");
    assert_eq!(modifier["items"][0]["id"], "DisplaceModifier");

    let headless_ops = h.ok(
        "schema.search",
        json!({"query": "cube", "category": "operator", "headless_only": true, "limit": 10}),
    );
    for item in headless_ops["items"].as_array().unwrap() {
        assert_eq!(item["kind"], "operator");
        assert_eq!(item["headless_safe"], true);
    }

    let empty_query = h
        .call("schema.search", json!({"query": "   "}))
        .unwrap_err();
    assert_eq!(empty_query.code, ErrorCode::ValidationError);

    // ----------------------------------------------------------------- schema.describe
    let node = h.ok("schema.describe", json!({"id": "ShaderNodeBsdfPrincipled"}));
    assert_eq!(node["kind"], "shader_node");
    assert_eq!(node["id"], "ShaderNodeBsdfPrincipled");
    assert!(node["inputs"].as_array().unwrap().len() > 5);
    assert!(
        node["inputs"]
            .as_array()
            .unwrap()
            .iter()
            .any(|socket| socket["name"] == "Base Color"),
        "missing Base Color socket"
    );

    let modifier_info = h.ok(
        "schema.describe",
        json!({"id": "DisplaceModifier", "kind": "modifier"}),
    );
    assert_eq!(modifier_info["kind"], "modifier");
    assert!(
        modifier_info["properties"]
            .as_array()
            .unwrap()
            .iter()
            .any(|prop| prop["name"] == "strength"),
        "missing strength property"
    );

    let operator_info = h.ok(
        "schema.describe",
        json!({"id": "mesh.primitive_cube_add", "kind": "operator"}),
    );
    assert_eq!(operator_info["kind"], "operator");
    assert_eq!(operator_info["headless_safe"], true);
    assert!(
        operator_info["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .any(|param| param["name"] == "size"),
        "missing size parameter"
    );

    let unknown = h
        .call("schema.describe", json!({"id": "DefinitelyNotARealNode"}))
        .unwrap_err();
    assert_eq!(unknown.code, ErrorCode::NotFound);
    assert!(
        unknown
            .details
            .as_ref()
            .and_then(|details| details.get("suggestions"))
            .and_then(Value::as_array)
            .is_some_and(|suggestions| !suggestions.is_empty()),
        "expected suggestions in details"
    );

    eprintln!(
        "RS13 metrics: index build {:.1} ms, cached search {:.1} us",
        first_elapsed.as_secs_f64() * 1000.0,
        cached_avg_us,
    );
}
