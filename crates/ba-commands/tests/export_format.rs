//! asset.export takes its format from the path's extension, and an explicit format must match
//! it: format GLTF with a .glb path used to write .gltf + .bin beside it instead of a binary
//! .glb. GPU-free; the tests share the process's one engine (crate::support::shared_engine).

use ba_commands::{HandlerRegistry, SessionState};
use ba_core::engine_abi::{BaConfig, CommandError};
use ba_commands::spec_abi::SpecRegistry;
use crate::support::shared_engine;
use serde_json::{Value, json};
use std::path::Path;

fn export(eng: &mut crate::support::NativeEngine, params: Value) -> Result<Value, CommandError> {
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("teartest-export-format");
    let mut cfg = BaConfig::default();
    handlers
        .dispatch(
            "session.reset",
            &json!({}),
            eng,
            &mut state,
            &mut cfg,
            &specs,
        )
        .unwrap();
    let verts: [f32; 24] = [
        -0.5, -0.5, -0.5, 0.5, -0.5, -0.5, 0.5, 0.5, -0.5, -0.5, 0.5, -0.5,
        -0.5, -0.5, 0.5, 0.5, -0.5, 0.5, 0.5, 0.5, 0.5, -0.5, 0.5, 0.5,
    ];
    let faces: [i32; 24] = [
        0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4,
        1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7,
    ];
    eng.mesh_upload("Cube", &verts, &faces, &[4; 6], false).unwrap();
    handlers.dispatch("asset.export", &params, eng, &mut state, &mut cfg, &specs)
}

fn files(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("ba-export-format-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn a_format_the_extension_does_not_match_is_rejected_and_writes_nothing() {
    shared_engine(|eng| {
        let dir = temp_dir("mismatch");
        let err = export(eng, json!({"path": dir.join("cube.glb"), "format": "GLTF"})).unwrap_err();
        assert_eq!(err.code.as_str(), "VALIDATION_ERROR", "{err:?}");
        assert!(
            err.message
                .contains("path ends in .glb; use format: 'GLB' for binary glTF or a .gltf path"),
            "{err:?}"
        );
        assert_eq!(files(&dir), Vec::<String>::new());
        let _ = std::fs::remove_dir_all(&dir);
    });
}

#[test]
fn a_glb_path_writes_binary_gltf_and_a_gltf_path_separate_files() {
    shared_engine(|eng| {
        let dir = temp_dir("written");
        let out = export(eng, json!({"path": dir.join("cube.glb")})).unwrap();
        assert_eq!(out["format"], "glb", "{out}");
        let glb = std::fs::read(dir.join("cube.glb")).unwrap();
        assert_eq!(&glb[..4], b"glTF", "GLB magic");
        assert_eq!(
            u32::from_le_bytes(glb[4..8].try_into().unwrap()),
            2,
            "GLB version"
        );
        assert_eq!(files(&dir), ["cube.glb"]);

        let out = export(eng, json!({"path": dir.join("parts.gltf")})).unwrap();
        assert_eq!(out["format"], "gltf", "{out}");
        assert_eq!(files(&dir), ["cube.glb", "parts.bin", "parts.gltf"]);
        let gltf: Value =
            serde_json::from_slice(&std::fs::read(dir.join("parts.gltf")).unwrap()).unwrap();
        assert_eq!(gltf["asset"]["version"], "2.0", "{gltf}");
        assert_eq!(gltf["buffers"][0]["uri"], "parts.bin", "{gltf}");
        let _ = std::fs::remove_dir_all(&dir);
    });
}

#[test]
fn an_unknown_extension_without_a_format_names_the_accepted_ones() {
    shared_engine(|eng| {
        let dir = temp_dir("unknown");
        let err = export(eng, json!({"path": dir.join("cube.mesh")})).unwrap_err();
        assert_eq!(err.code.as_str(), "VALIDATION_ERROR", "{err:?}");
        assert!(err.message.contains(".glb, .gltf, .usd"), "{err:?}");
        assert_eq!(files(&dir), Vec::<String>::new());
        let _ = std::fs::remove_dir_all(&dir);
    });
}
