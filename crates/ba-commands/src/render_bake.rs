//! Image buffer transfer and isolated Cycles bake helpers for `NativeEngine`.
//!
//! `NativeEngine` stores packed image pixels directly inside its SDNA document
//! stream, so ordinary scene saves already carry every authored image without
//! separate unsaved in-memory pixel buffers. When an isolated worker executes a
//! bake, target image buffers can still be staged via `images.json` + raw
//! `ImagePixels` files and restored atomically into the owning engine.
use crate::native_physics_bake_ops::{self, DirectHost, GpuHooks, NativeContext};
use ba_core::dom::{Kind, NativeEngine, media::ImagePixels};
use ba_protocol::{CommandError, ErrorCode};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

pub(crate) type Targets = BTreeMap<String, BTreeSet<String>>;

fn invalid(e: impl std::fmt::Display) -> CommandError {
    CommandError::new(ErrorCode::InvalidState, format!("Render bake: {e}"))
}

fn write_index(dir: &Path, entries: &[(String, u32, u32, bool)]) -> Result<(), CommandError> {
    fs::create_dir_all(dir).map_err(invalid)?;
    let bytes = serde_json::to_vec(entries).map_err(invalid)?;
    fs::write(dir.join("images.json"), bytes).map_err(invalid)
}

fn capture_matching(
    engine: &NativeEngine,
    dir: &Path,
    mut keep: impl FnMut(&str) -> bool,
) -> Result<(), CommandError> {
    fs::create_dir_all(dir).map_err(invalid)?;
    let mut index = Vec::new();
    for handle in engine.items(Kind::Image) {
        let Ok(value) = engine.value(handle) else {
            continue;
        };
        let name = value.id_name().to_owned();
        if !keep(&name) {
            continue;
        }
        let pixels = engine.image_pixels(handle).map_err(invalid)?;
        let slot = index.len();
        let raw: &[u8] = bytemuck::cast_slice(&pixels.rgba);
        fs::write(dir.join(format!("{slot}.bin")), raw).map_err(invalid)?;
        index.push((name, pixels.width, pixels.height, true));
    }
    write_index(dir, &index)
}

fn restore_buffers(
    engine: &mut NativeEngine,
    dir: &Path,
    expected: Option<&Targets>,
) -> Result<(), CommandError> {
    let index_path = dir.join("images.json");
    if !index_path.exists() {
        if let Some(expected) = expected
            && !expected.is_empty()
        {
            return Err(invalid(format!(
                "Incomplete bake transfer; expected image/object pairs {expected:?}"
            )));
        }
        return Ok(());
    }
    let index: Vec<(String, u32, u32, bool)> =
        serde_json::from_slice(&fs::read(&index_path).map_err(invalid)?).map_err(invalid)?;
    if let Some(expected) = expected
        && !expected.keys().eq(index.iter().map(|v| &v.0))
    {
        return Err(invalid(format!(
            "Incomplete bake transfer; expected image/object pairs {expected:?}"
        )));
    }
    if index.is_empty() {
        return Ok(());
    }
    let mut staged = Vec::with_capacity(index.len());
    for (slot, (name, w, h, _float)) in index.into_iter().enumerate() {
        let handle = engine
            .find(Kind::Image, &name)
            .map_err(|e| invalid(format!("missing target image '{name}': {e}")))?;
        let raw = fs::read(dir.join(format!("{slot}.bin"))).map_err(invalid)?;
        let expected_floats = (w as usize)
            .checked_mul(h as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| invalid("bake image dimensions overflow"))?;
        let expected_bytes = expected_floats
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| invalid("bake image byte size overflow"))?;
        if raw.len() != expected_bytes {
            return Err(invalid(format!(
                "bake image '{name}' byte count {} does not match {expected_bytes}",
                raw.len()
            )));
        }
        let rgba: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let pixels = ImagePixels::new(w, h, rgba).map_err(invalid)?;
        staged.push((handle, pixels));
    }
    let checkpoint = engine.checkpoint();
    for (handle, pixels) in staged {
        if let Err(err) = engine.set_image_pixels(handle, &pixels) {
            let _ = engine.restore(&checkpoint);
            return Err(invalid(err));
        }
    }
    Ok(())
}

/// Restore staged image buffers into `engine`.
pub fn restore(engine: &mut NativeEngine, dir: &Path) -> Result<(), CommandError> {
    restore_buffers(engine, dir, None)
}

pub(crate) fn restore_baked(
    engine: &mut NativeEngine,
    dir: &Path,
    expected: &Targets,
) -> Result<(), CommandError> {
    restore_buffers(engine, dir, Some(expected))
}

/// `NativeEngine` persists packed image bytes directly inside `exact_save()`,
/// so no dirty out-of-band buffers need to be captured for ordinary renders.
pub fn capture_scoped(_engine: &NativeEngine, dir: &Path) -> Result<(), CommandError> {
    write_index(dir, &[])
}

pub fn capture_bake_inputs(
    engine: &NativeEngine,
    dir: &Path,
    targets: &Value,
) -> Result<(), CommandError> {
    capture_matching(engine, dir, |name| targets.get(name).is_some())
}

pub fn restore_worker(engine: &mut NativeEngine, dir: &Path) -> Result<(), CommandError> {
    restore_buffers(engine, dir, None)
}

/// `NativeEngine` commits image edits straight into its document stream, so
/// there are never unsaved out-of-band pixel buffers.
pub(crate) fn dirty_pixels() -> Result<bool, CommandError> {
    Ok(false)
}

pub fn restore_scoped(engine: &mut NativeEngine, dir: &Path) -> Result<(), CommandError> {
    restore(engine, dir)
}

pub(crate) fn plan(
    _engine: &NativeEngine,
    op: &str,
    args: &Value,
    _overrides: &Value,
    _isolated: bool,
) -> Result<Targets, CommandError> {
    if !matches!(op, "object.bake" | "object.bake_image") {
        return Err(CommandError::new(
            ErrorCode::ValidationError,
            format!("Unknown bake operation '{op}'"),
        ));
    }
    let mut targets = Targets::new();
    if let (Some(image), Some(object)) = (args["image"].as_str(), args["object"].as_str()) {
        targets
            .entry(image.to_owned())
            .or_default()
            .insert(object.to_owned());
    }
    Ok(targets)
}

pub fn validate(engine: &NativeEngine, args: &Value) -> Result<(), CommandError> {
    validate_op(engine, "object.bake", args, &Value::Null)
}

pub fn validate_op(
    engine: &NativeEngine,
    op: &str,
    args: &Value,
    overrides: &Value,
) -> Result<(), CommandError> {
    plan(engine, op, args, overrides, true).map(drop)
}

pub fn finished(raw: &Value) -> bool {
    raw["ok"] == true
        && raw["polled"] == true
        && raw["status"]
            .as_array()
            .is_some_and(|s| s.iter().any(|v| v == "FINISHED"))
}

pub fn execute(
    eng: &mut NativeEngine,
    op: &str,
    args: &Value,
    overrides: &Value,
) -> Result<Value, CommandError> {
    run(eng, op, args, overrides, true, None)
}

pub fn execute_worker(
    eng: &mut NativeEngine,
    op: &str,
    args: &Value,
    overrides: &Value,
    dir: &Path,
) -> Result<Value, CommandError> {
    run(eng, op, args, overrides, true, Some(dir))
}

pub(crate) fn run(
    eng: &mut NativeEngine,
    op: &str,
    args: &Value,
    overrides: &Value,
    isolated: bool,
    output: Option<&Path>,
) -> Result<Value, CommandError> {
    let targets = plan(eng, op, args, overrides, isolated)?;
    let Some(object) = args["object"].as_str() else {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            format!(
                "Isolated worker operator '{op}' requires an explicit 'object' target on the \
                 native engine; use the `bake` or `bake.maps` command directly."
            ),
        ));
    };
    let tmp = tempfile::tempdir().map_err(invalid)?;
    let out_path = args["path"]
        .as_str()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| tmp.path().join("bake.png"));
    let mut params = serde_json::Map::new();
    params.insert("object".into(), json!(object));
    params.insert("path".into(), json!(out_path));
    for key in ["type", "resolution", "samples", "margin", "device", "uv", "unwrap"] {
        if let Some(value) = args.get(key) {
            params.insert(key.into(), value.clone());
        }
    }
    let mut host = DirectHost::default();
    let mut hooks = GpuHooks::default();
    let mut ctx = NativeContext {
        engine: eng,
        host: &mut host,
        hooks: &mut hooks,
    };
    native_physics_bake_ops::cycles_bake::handle(&mut ctx, &Value::Object(params))?;
    if let Some(image_name) = args["image"].as_str()
        && let Ok(handle) = eng.find(Kind::Image, image_name)
    {
        let encoded = fs::read(&out_path).map_err(invalid)?;
        let pixels = ImagePixels::from_encoded(&encoded).map_err(invalid)?;
        eng.set_image_pixels(handle, &pixels).map_err(invalid)?;
    }
    if let Some(dir) = output {
        capture_matching(eng, dir, |name| targets.contains_key(name))?;
    }
    Ok(json!({
        "ok": true,
        "polled": true,
        "status": ["FINISHED"],
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restore_baked_allows_empty_expectation_with_empty_index() {
        let mut eng = NativeEngine::new().unwrap();
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("images.json"), "[]").unwrap();
        restore_baked(&mut eng, dir.path(), &Targets::new()).unwrap();

        fs::write(dir.path().join("images.json"), r#"[["Img",1,1,true]]"#).unwrap();
        assert!(restore_baked(&mut eng, dir.path(), &Targets::new()).is_err());
    }
}