//! P-SCR: `program.run` trusted-cache confinement and parameter validation invariants.
//!
//! PR #522 removed the Psychoscript VM (`script.run`, `script_modules::Loader`, and
//! `native_script_ops::fs::Jail`) and replaced it with `program.run`, which only loads
//! pre-compiled shared libraries inside canonical `<runtime>/blood-cache/<64-lower-hex>.<dll>`.
//!
//! - **P-SCR-1**: `program.run` refuses every plugin path outside canonical
//!   `<runtime>/blood-cache/` (symlinks pointing out, `..` escapes, prefix-colliding sibling
//!   directories, absolute paths outside the cache, and missing cache directories).
//! - **P-SCR-2**: `program.run` refuses every entry inside `blood-cache/` whose filename is not
//!   exactly 64 lowercase ASCII hex digits followed by the platform DLL extension, or that is a
//!   directory rather than a regular file.
//! - **P-SCR-3**: `blood::validate` strictly enforces the `program.run` RPC parameter contract
//!   (rejects missing/empty `plugin`, daemon-side `code`/`path`, combined `plugin` + `code`/`path`,
//!   non-object payloads, and unknown keys) without mutating the scene.

use ba_commands::handlers::blood::{self, BLOOD_CACHE_SUBDIR};
use ba_commands::{CommandContext, HandlerRegistry, NativeEngine, SessionState};
use ba_core::engine_abi::{BaConfig, ErrorCode};
use ba_commands::spec_abi::SpecRegistry;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;
use tear_pbt::prelude::*;

fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn valid_name(byte: u8) -> String {
    let hex = format!("{byte:02x}").repeat(32);
    format!("{hex}.{}", std::env::consts::DLL_EXTENSION)
}

fn run_plugin(runtime: &Path, plugin: &str) -> Result<Value, ba_core::engine_abi::CommandError> {
    let mut engine = NativeEngine::new().expect("engine");
    let before = sha256(engine.exact_save());
    let mut state = SessionState::new("pbt-scr");
    let mut config = BaConfig::default();
    let specs = SpecRegistry::load_all();
    let names = HandlerRegistry::new().names();
    let mut ctx = CommandContext {
        engine: &mut engine,
        state: &mut state,
        config: &mut config,
        registry: &specs,
        registered_commands: &names,
    };
    let res = blood::handle_with_runtime(&mut ctx, &json!({ "plugin": plugin }), Some(runtime));
    assert_eq!(
        sha256(engine.exact_save()),
        before,
        "rejected program.run must leave engine bytes identical"
    );
    res
}

#[tear_pbt::test]
fn p_scr_1_program_run_confines_plugins_to_trusted_cache() {
    property(r#gen::u8_range(0..=255), |_cx, seed| {
        let tmp = tempfile::tempdir().expect("tempdir");
        let runtime = tmp.path().join("rt");
        let cache = runtime.join(BLOOD_CACHE_SUBDIR);
        let sibling = runtime.join(format!("{BLOOD_CACHE_SUBDIR}-evil"));
        let outside = tmp.path().join("outside");
        fs::create_dir_all(&sibling).unwrap();
        fs::create_dir_all(&outside).unwrap();

        let name = valid_name(seed);
        let outside_file = outside.join(&name);
        let sibling_file = sibling.join(&name);
        fs::write(&outside_file, b"not-a-dll").unwrap();
        fs::write(&sibling_file, b"not-a-dll").unwrap();

        // Missing blood-cache directory fails closed.
        let err = run_plugin(&runtime, outside_file.to_str().unwrap()).unwrap_err();
        prop_assert_eq!(err.code, ErrorCode::ValidationError);

        fs::create_dir_all(&cache).unwrap();

        // Direct path outside cache is rejected.
        let err = run_plugin(&runtime, outside_file.to_str().unwrap()).unwrap_err();
        prop_assert_eq!(err.code, ErrorCode::ValidationError);
        prop_assert!(err.message.contains("PERMISSION_DENIED"), "{}", err.message);

        // Prefix-colliding sibling directory is rejected.
        let err = run_plugin(&runtime, sibling_file.to_str().unwrap()).unwrap_err();
        prop_assert_eq!(err.code, ErrorCode::ValidationError);
        prop_assert!(err.message.contains("PERMISSION_DENIED"), "{}", err.message);

        // Lexical `..` escape starting inside blood-cache is rejected.
        let escaped = cache
            .join("..")
            .join(format!("{BLOOD_CACHE_SUBDIR}-evil"))
            .join(&name);
        let err = run_plugin(&runtime, escaped.to_str().unwrap()).unwrap_err();
        prop_assert_eq!(err.code, ErrorCode::ValidationError);
        prop_assert!(err.message.contains("PERMISSION_DENIED"), "{}", err.message);

        // Symlink inside blood-cache pointing outside is rejected after canonicalization.
        #[cfg(unix)]
        {
            let link = cache.join(&name);
            std::os::unix::fs::symlink(&outside_file, &link).unwrap();
            let err = run_plugin(&runtime, link.to_str().unwrap()).unwrap_err();
            prop_assert_eq!(err.code, ErrorCode::ValidationError);
            prop_assert!(err.message.contains("PERMISSION_DENIED"), "{}", err.message);

            let dangling = cache.join(valid_name(seed.wrapping_add(1)));
            std::os::unix::fs::symlink(outside.join("missing.so"), &dangling).unwrap();
            let err = run_plugin(&runtime, dangling.to_str().unwrap()).unwrap_err();
            prop_assert_eq!(err.code, ErrorCode::NotFound);
        }

        // Nested subdirectory inside blood-cache is rejected.
        let nested_dir = cache.join("sub");
        fs::create_dir_all(&nested_dir).unwrap();
        let nested_file = nested_dir.join(&name);
        fs::write(&nested_file, b"not-a-dll").unwrap();
        let err = run_plugin(&runtime, nested_file.to_str().unwrap()).unwrap_err();
        prop_assert_eq!(err.code, ErrorCode::ValidationError);
        prop_assert!(err.message.contains("PERMISSION_DENIED"), "{}", err.message);
    })
    .property_id("P-SCR-1")
    .seed(0x0522_0001)
    .check();
}

#[tear_pbt::test]
fn p_scr_2_program_run_enforces_strict_blake3_plugin_filename() {
    let ext = std::env::consts::DLL_EXTENSION;
    let bad_names = vec![
        format!("{}.{ext}", "a".repeat(63)),
        format!("{}.{ext}", "a".repeat(65)),
        format!("{}.{ext}", "A".repeat(64)),
        format!("{}g.{ext}", "a".repeat(63)),
        format!("{}.bin", "a".repeat(64)),
        format!("{}.{ext}.bak", "a".repeat(64)),
        format!("plugin.{ext}"),
        "a".repeat(64),
    ];
    property(r#gen::constant_from(bad_names), |_cx, bad| {
        let tmp = tempfile::tempdir().expect("tempdir");
        let runtime = tmp.path().join("rt");
        let cache = runtime.join(BLOOD_CACHE_SUBDIR);
        fs::create_dir_all(&cache).unwrap();
        let candidate = cache.join(&bad);
        fs::write(&candidate, b"not-a-dll").unwrap();
        let err = run_plugin(&runtime, candidate.to_str().unwrap()).unwrap_err();
        prop_assert_eq!(err.code, ErrorCode::ValidationError);
        prop_assert!(err.message.contains("PERMISSION_DENIED"), "{}", err.message);
    })
    .property_id("P-SCR-2")
    .seed(0x0522_0002)
    .check();

    // A directory bearing a valid 64-hex plugin name must also be refused.
    let tmp = tempfile::tempdir().expect("tempdir");
    let runtime = tmp.path().join("rt");
    let cache = runtime.join(BLOOD_CACHE_SUBDIR);
    let dir_as_plugin = cache.join(valid_name(0xab));
    fs::create_dir_all(&dir_as_plugin).unwrap();
    let err = run_plugin(&runtime, dir_as_plugin.to_str().unwrap()).unwrap_err();
    assert_eq!(err.code, ErrorCode::ValidationError);
    assert!(err.message.contains("PERMISSION_DENIED"), "{}", err.message);
}

#[tear_pbt::test]
fn p_scr_3_program_run_validate_rejects_invalid_and_legacy_params() {
    let invalid = vec![
        json!(null),
        json!([]),
        json!("plugin.so"),
        json!({}),
        json!({ "plugin": "" }),
        json!({ "plugin": "   " }),
        json!({ "code": "" }),
        json!({ "path": "" }),
        json!({ "path": "   " }),
        json!({ "code": "x", "path": "/tmp/x.blood" }),
        json!({ "plugin": "/tmp/a.so", "code": "x" }),
        json!({ "plugin": "/tmp/a.so", "path": "/tmp/x.blood" }),
        json!({ "plugin": "/tmp/a.so", "unknown_key": 1 }),
        json!({ "plugin": "/tmp/a.so", "max_heap_mb": 64 }),
        json!({ "plugin": "/tmp/a.so", "module_paths": [] }),
    ];
    property(r#gen::constant_from(invalid), |_cx, params| {
        let err = blood::validate(&params).unwrap_err();
        prop_assert_eq!(err.code, ErrorCode::ValidationError);
    })
    .property_id("P-SCR-3")
    .seed(0x0522_0003)
    .check();

    // Valid daemon RPC payload passes validation unchanged.
    let ok_params = json!({
        "plugin": format!("/tmp/{}", valid_name(0x11)),
        "cwd": "/tmp",
        "inputs": [],
        "denoise": false,
        "include_qa": true,
    });
    assert_eq!(blood::validate(&ok_params).unwrap(), ok_params);
    for ok_src in [
        json!({ "code": "use baku\npub fn run(s: baku.Scene) {}" }),
        json!({ "path": "/tmp/scene.blood" }),
    ] {
        assert_eq!(blood::validate(&ok_src).unwrap(), ok_src);
    }

    // Removed `script.run` command must fail admission cleanly as UnknownCommand.
    let reg = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let err = reg
        .admit("script.run", &json!({ "code": "return 1;" }), &specs)
        .unwrap_err();
    assert_eq!(err.code, ErrorCode::UnknownCommand);
}
