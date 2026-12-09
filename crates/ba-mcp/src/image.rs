//! The MCP image block of a render result.
//!
//! A render command's picture travels as one ImageContent block, never as base64 in the text:
//! the file at the result's `preview.path`, which the daemon already sized and encoded for a
//! model (ba_imaging::model_image), base64-encoded as-is with no image decode here. A preview
//! that cannot be attached (the file is gone, unreadable or not an image) is reported as a
//! warning in the result.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};

/// Takes the picture out of a render result: `Ok(Some(block))` to attach, `Ok(None)` when the
/// result names no image, `Err(warning)` when it names one that cannot be attached.
pub fn take_image(result: &Value) -> Result<Option<Value>, String> {
    match result
        .get("preview")
        .and_then(|preview| preview.get("path"))
        .and_then(Value::as_str)
    {
        Some(path) => from_path(path).map(Some),
        None => Ok(None),
    }
}

fn from_path(path: &str) -> Result<Value, String> {
    let file = ba_protocol::platform::expand_home(path);
    let bytes =
        std::fs::read(&file).map_err(|e| format!("No image attached: cannot read {path}: {e}."))?;
    let mime = sniff_mime(&bytes)
        .ok_or_else(|| format!("No image attached: {path} is not a PNG or JPEG image."))?;
    Ok(json!({
        "type": "image",
        "data": STANDARD.encode(&bytes),
        "mimeType": mime,
    }))
}

fn sniff_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]) {
        return Some("image/png");
    }
    if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        return Some("image/jpeg");
    }
    None
}
