//! session.open: replace the scene with a .blend, preserving embedded Text datablocks losslessly
//! without executing scripts.

use super::super::NativeCommandContext;
use super::super::support::{bool_param, not_found, shim, str_param};
use super::source;
use ba_core::dom::NativeEngine;
use ba_core::engine_abi::CommandError;
use serde_json::{Value, json};
use std::path::Path;

/// Text.flags bit of a block Blender would register (use_module).
const TXT_ISSCRIPT: i64 = 1 << 4;

fn looks_like_python_text(name: &str, body: &str) -> bool {
    if name.ends_with(".py") {
        return true;
    }
    body.contains("bpy.app.handlers")
        || body.contains("import bpy")
        || body.contains("from bpy ")
        || body.lines().any(|line| {
            let trimmed = line.trim_start();
            trimmed.starts_with("def ")
                || trimmed.starts_with("import ")
                || trimmed.starts_with("from ")
        })
}

/// Warnings for Python auto-execute scripts (`use_module`) or `bpy.app.handlers`
/// text datablocks that Baku cannot execute (no CPython interpreter).
pub(crate) fn scene_python_script_warnings(engine: &NativeEngine) -> Vec<String> {
    let mut out = Vec::new();
    for handle in engine.items(ba_core::dom::Kind::Text) {
        let Ok(value) = engine.value(handle) else {
            continue;
        };
        let name = value.id_name().to_owned();
        let use_module = value.int("flags") & TXT_ISSCRIPT != 0;
        let body = engine.text_string(handle).unwrap_or_default();
        let has_handlers = body.contains("bpy.app.handlers");
        if has_handlers {
            out.push(format!(
                "Text datablock '{name}' references bpy.app.handlers: Baku has no CPython interpreter and does not execute Python frame/render handlers; scripted animation will not update across frames."
            ));
        } else if use_module && looks_like_python_text(&name, &body) {
            out.push(format!(
                "Text datablock '{name}' is marked Register (use_module) with Python source: Baku has no CPython interpreter and will not auto-execute Python scripts."
            ));
        }
    }
    out
}

/// Warnings surfaced on `session.open` for unsupported/missing mesh caches and
/// Python auto-execute / `bpy.app.handlers` text blocks.
fn scene_open_warnings(engine: &NativeEngine) -> Vec<String> {
    let mut warnings = Vec::new();
    for warning in engine.warnings() {
        if (warning.contains("MESH_SEQUENCE_CACHE")
            || warning.contains("MESH_CACHE")
            || warning.contains("unresolved saved cache"))
            && !warnings.iter().any(|seen| seen == warning)
        {
            warnings.push(warning.clone());
        }
    }
    for warning in scene_python_script_warnings(engine) {
        if !warnings.iter().any(|seen| seen == &warning) {
            warnings.push(warning);
        }
    }
    warnings
}

pub(super) fn handle_open(
    ctx: &mut NativeCommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    // Already home-expanded by the registry.
    let path = str_param(params, "path").unwrap_or("");
    let (resolved, report, access) =
        source::open(ctx, path, bool_param(params, "read_only", false))?;
    let path = resolved.as_str();
    let file = source::absolute(Path::new(path))?;
    if !file.exists() {
        return Err(not_found(format!(
            "Blend file not found: {}",
            file.display()
        )));
    }
    let objects = ctx.engine.file_open(&file).map_err(|err| {
        let cmd_err = shim(err);
        if cmd_err.fix_hint.is_some() {
            cmd_err
        } else {
            cmd_err.with_hint(
                "Verify that the .blend file and any linked library files exist and are intact, then retry.",
            )
        }
    })?;
    ctx.state.dirty = false;
    let mut result = json!({"path": path, "object_count": objects, "dirty": false});
    let open_warnings = scene_open_warnings(ctx.engine);
    if !open_warnings.is_empty() {
        result["warnings"] = json!(open_warnings);
    }
    source::attach(&mut result, report);
    ctx.state.access = access;
    ctx.state.loaded_source = None;
    ctx.state.metal_tile_cap = None;
    ctx.state.replica_sync = None;
    ctx.state.blood_scene = None;
    ctx.state.inputs = Default::default();
    #[cfg(feature = "farm")]
    ctx.state.clear_remote_scene();
    source::loaded(ctx, &result);
    crate::render_executor::reset();
    crate::set_dirty_override(Some(false));
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::super::super::testkit::Harness;
    use ba_core::dom::Kind;
    use ba_core::engine_abi::ErrorCode;
    use serde_json::json;

    #[test]
    fn open_replaces_the_scene_and_is_clean() {
        let mut h = Harness::factory();
        let file = h.path("scene.blend");
        h.engine.create_object("Extra", None).unwrap();
        h.ok("session.save", json!({"path": file}));
        let original = h.engine.exact_save().to_vec();

        h.ok("session.reset", json!({}));
        h.engine.create_object("Other", None).unwrap();
        h.state.dirty = true;

        let opened = h.ok("session.open", json!({"path": file}));
        assert_eq!(opened["path"], file);
        assert_eq!(opened["dirty"], false);
        assert!(!h.state.dirty);
        assert!(h.engine.find(Kind::Object, "Extra").is_ok());
        assert!(h.engine.find(Kind::Object, "Other").is_err());
        assert_eq!(h.engine.exact_save(), original.as_slice());
    }

    #[test]
    fn a_missing_or_corrupt_file_leaves_the_session() {
        let mut h = Harness::factory();
        let before = h.engine.exact_save().to_vec();
        let missing = h.path("nope.blend");
        let err = h.err("session.open", json!({"path": missing}));
        assert_eq!(err.code, ErrorCode::NotFound);
        assert_eq!(h.engine.exact_save(), before.as_slice());

        let corrupt = h.path("corrupt.blend");
        std::fs::write(&corrupt, b"not a blend").unwrap();
        let err = h.err("session.open", json!({"path": corrupt}));
        assert_ne!(err.code, ErrorCode::NotFound);
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    #[test]
    fn read_only_opens_without_taking_the_scene() {
        let mut h = Harness::factory();
        let file = h.path("ro.blend");
        h.ok("session.save", json!({"path": file}));
        let opened = h.ok("session.open", json!({"path": file, "read_only": true}));
        assert_eq!(opened["path"], file);
        assert_eq!(opened["dirty"], false);
    }

    #[test]
    fn open_preserves_text_datablocks_and_warns_on_python_text() {
        let mut h = Harness::factory();
        let file = h.path("with_py.blend");
        let txt = h.engine.create_text("auto.py", "import bpy\nprint('hi')\n").unwrap();
        h.engine.set_json(txt, "use_module", json!(true)).unwrap();
        h.ok("session.save", json!({"path": file}));
        h.ok("session.reset", json!({}));

        let opened = h.ok("session.open", json!({"path": file}));
        let warnings = opened["warnings"].as_array().expect("python text warning");
        assert!(
            warnings.iter().any(|w| w.as_str().is_some_and(|s| s.contains("auto.py") && s.contains("no CPython"))),
            "expected Python text warning: {warnings:?}"
        );
        let kept = h.engine.find(Kind::Text, "auto.py").expect("text preserved losslessly");
        assert_eq!(h.engine.text_string(kept).unwrap(), "import bpy\nprint('hi')\n");
    }
}
