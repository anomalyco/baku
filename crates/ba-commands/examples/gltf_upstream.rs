//! Bridge between the upstream test drivers and the native command implementation.
//! The stock importer is only used for explicit timing requests.
use ba_commands::handlers::asset;
use blender_sys::BlenderEngine;
use serde_json::Value;
use std::io::{self, BufRead};

fn main() {
    let engine = BlenderEngine::init_default(false).expect("initialize Blender");
    for line in io::stdin().lock().lines() {
        let request: Value = serde_json::from_str(&line.unwrap()).expect("glTF test request");
        engine
            .file_open(request["scene"].as_str().unwrap())
            .expect("open glTF input");
        if let Some(file) = request["import"].as_str() {
            let timer = std::time::Instant::now();
            if request["oracle"] == true {
                let mut options = request["options"].clone();
                options["filepath"] = serde_json::json!(file);
                let result = engine
                    .op_call_json("IMPORT_SCENE_OT_gltf", &options.to_string(), None)
                    .expect("stock importer");
                let elapsed = timer.elapsed().as_secs_f64() * 1000.;
                assert!(result.contains("FINISHED"), "{result}");
                eprintln!("import stock {elapsed} ms");
                continue;
            }
            let result =
                asset::import_gltf(&engine, std::path::Path::new(file), &request["options"])
                    .expect("native glTF import");
            eprintln!(
                "import native {} ms: {}",
                timer.elapsed().as_secs_f64() * 1000.,
                result
            );
            if let Some(out) = request["output"].as_str() {
                engine.file_save_exact(out).expect("save imported blend");
            }
        }
        if let Some(export) = request.get("export") {
            asset::export_gltf(&engine, export).expect("native glTF re-export");
        } else if request["import"].is_null() {
            asset::export_gltf(&engine, &request["options"]).expect("native glTF export");
        }
    }
}
