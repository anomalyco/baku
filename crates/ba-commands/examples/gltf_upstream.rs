//! Bridge between the upstream test drivers and the native command implementation.
use ba_commands::{HandlerRegistry, NativeEngine, SessionState};
use ba_core::engine_abi::BaConfig;
use ba_commands::spec_abi::SpecRegistry;
use serde_json::{Value, json};
use std::io::{self, BufRead};

fn export_params(raw: &Value) -> Value {
    let mut params = if raw.is_object() {
        raw.clone()
    } else {
        json!({})
    };
    if params.get("path").is_none()
        && let Some(filepath) = params
            .as_object_mut()
            .and_then(|map| map.remove("filepath"))
    {
        params["path"] = filepath;
    }
    params
}

fn main() {
    let mut engine = NativeEngine::init_default(false).expect("initialize engine");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("gltf-upstream");
    let mut config = BaConfig::default();
    for line in io::stdin().lock().lines() {
        let request: Value = serde_json::from_str(&line.unwrap()).expect("glTF test request");
        engine
            .file_open(request["scene"].as_str().unwrap())
            .expect("open glTF input");
        if let Some(file) = request["import"].as_str() {
            let timer = std::time::Instant::now();
            let mut params = if request["options"].is_object() {
                request["options"].clone()
            } else {
                json!({})
            };
            params["path"] = json!(file);
            let result = handlers
                .dispatch(
                    "asset.import",
                    &params,
                    &mut engine,
                    &mut state,
                    &mut config,
                    &specs,
                )
                .expect("native glTF import");
            let elapsed = timer.elapsed().as_secs_f64() * 1000.;
            if request["oracle"] == true {
                eprintln!("import stock {elapsed} ms");
                continue;
            }
            eprintln!("import native {elapsed} ms: {result}");
            if let Some(out) = request["output"].as_str() {
                engine.file_save_exact(out).expect("save imported blend");
            }
        }
        if let Some(export) = request.get("export") {
            let params = export_params(export);
            handlers
                .dispatch(
                    "asset.export",
                    &params,
                    &mut engine,
                    &mut state,
                    &mut config,
                    &specs,
                )
                .expect("native glTF re-export");
        } else if request["import"].is_null() {
            let params = export_params(&request["options"]);
            handlers
                .dispatch(
                    "asset.export",
                    &params,
                    &mut engine,
                    &mut state,
                    &mut config,
                    &specs,
                )
                .expect("native glTF export");
        }
    }
}