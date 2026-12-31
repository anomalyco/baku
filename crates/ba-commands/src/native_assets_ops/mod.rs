//! Asset, library, image and texture commands over the native SDNA document.
//!
//! Every handler takes a [`NativeContext`]: the authoring engine and the host's
//! file authority. Nothing here loads the Blender library; a format that has no
//! native writer is refused by name instead of being handed to an operator.
//! Results follow the `ba-spec` result schemas of the commands in [`HANDLERS`].
pub mod animation;
pub mod bvh;
pub mod svg;
pub mod uv_layout;
pub mod draco;
pub mod export;
pub mod fbx;
pub mod files;
pub mod gltf;
pub(crate) mod gltf_decode;
pub(crate) mod gltf_rig;
pub mod image;
pub mod import;
pub mod ktx2;
pub mod library;
pub mod meshopt;
pub mod model;
pub mod obj;
pub mod ply;
pub mod usd;
pub mod scene;
pub mod stl;
pub mod texture;

#[cfg(test)]
mod p0_parity_tests;
#[cfg(test)]
mod tests;

use ba_core::dom::NativeEngine;
use ba_core::engine_abi::{CommandError, ErrorCode};
use serde_json::{Value, json};
use std::time::Instant;

/// What a native handler works on: the document and the caller's files.
pub struct NativeContext<'a> {
    pub engine: &'a mut NativeEngine,
    pub files: &'a mut dyn files::FileHost,
}

pub type NativeHandler = fn(&mut NativeContext<'_>, &Value) -> Result<Value, CommandError>;

/// Commands served here, by their `ba-spec` name.
pub const HANDLERS: &[(&str, NativeHandler)] = &[
    ("asset.catalog", library::catalog),
    ("asset.export", export::asset_export),
    ("asset.import", import::asset_import),
    ("asset.library", library::library),
    ("asset.load", library::load),
    ("export.glb", export::export_glb),
    ("image.diff", image::diff),
    ("image.resize", image::resize),
    ("image.save", image::save),
    ("image.stats", image::stats),
    ("texture.delight", texture::delight),
    ("texture.extract", texture::extract),
    ("texture.project", texture::project),
];

pub fn handler(name: &str) -> Option<NativeHandler> {
    HANDLERS
        .iter()
        .find(|(command, _)| *command == name)
        .map(|(_, run)| *run)
}

/// Run one command. Parameters are expected to have passed spec admission;
/// their paths are expanded here as the registry expands them (`~`, and `//`
/// against the open document), so a handler sees none of either.
pub fn dispatch(
    ctx: &mut NativeContext<'_>,
    name: &str,
    params: &Value,
) -> Result<Value, CommandError> {
    let run = handler(name).ok_or_else(|| {
        CommandError::new(
            ErrorCode::NotFound,
            format!("'{name}' is not a native asset command"),
        )
    })?;
    let mut params = params.clone();
    crate::expand_path_params(name, &mut params, &ctx.engine.file_path())?;
    run(ctx, &params)
}

pub(crate) fn invalid(message: impl Into<String>, hint: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message).with_hint(hint)
}

pub(crate) fn failed(message: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::BlenderError, message)
}

pub(crate) fn elapsed_ms(started: Instant) -> Value {
    json!((started.elapsed().as_secs_f64() * 1_000_000.0).round() / 1000.0)
}

pub(crate) fn text<'a>(params: &'a Value, key: &str) -> Result<Option<&'a str>, CommandError> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_str()
            .map(Some)
            .ok_or_else(|| invalid(format!("'{key}' must be a string"), "Pass a JSON string.")),
    }
}

/// A required path, trimmed.
pub(crate) fn required_text<'a>(
    params: &'a Value,
    key: &str,
    hint: &str,
) -> Result<&'a str, CommandError> {
    required_name(params, key, hint).map(str::trim)
}

/// A required name, exactly as given: a data-block's name may end in a space.
pub(crate) fn required_name<'a>(
    params: &'a Value,
    key: &str,
    hint: &str,
) -> Result<&'a str, CommandError> {
    text(params, key)?
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| invalid(format!("Missing required field '{key}'"), hint))
}

pub(crate) fn flag(params: &Value, key: &str, default: bool) -> Result<bool, CommandError> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => value
            .as_bool()
            .ok_or_else(|| invalid(format!("'{key}' must be a boolean"), "Use true or false.")),
    }
}

/// The non-empty strings of an array parameter; absent is empty.
pub(crate) fn names(params: &Value, key: &str) -> Result<Vec<String>, CommandError> {
    let Some(value) = params.get(key).filter(|value| !value.is_null()) else {
        return Ok(Vec::new());
    };
    let items = value.as_array().ok_or_else(|| {
        invalid(
            format!("'{key}' must be an array of strings"),
            "Pass a JSON array.",
        )
    })?;
    items
        .iter()
        .map(|item| {
            // Names are exact: only an entry of nothing but spaces is refused.
            item.as_str()
                .filter(|name| !name.trim().is_empty())
                .map(str::to_owned)
                .ok_or_else(|| {
                    invalid(
                        format!("'{key}' must contain only non-empty strings"),
                        "Each entry is an exact name.",
                    )
                })
        })
        .collect()
}
