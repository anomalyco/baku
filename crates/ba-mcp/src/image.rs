//! The MCP image block of a render result.
//!
//! A render command's picture travels as one ImageContent block, never as base64 in the text:
//! the result's `inline_thumbnail` (moved out of the result) when the call asked for one, else
//! the written file at `path`. Files are never re-encoded here (no image decode in the MCP hot
//! path): PNG/JPEG/GIF/WebP bytes are base64-encoded as-is. A file that cannot be attached is
//! reported as a warning in the result.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};

/// Raw image bytes above this size are not attached rather than blowing up the stdio frame.
/// Full-resolution renders still live on disk; thumbnails are far below this.
pub const MAX_IMAGE_BYTES: usize = 16 * 1024 * 1024;

/// Takes the picture out of a render result: `Ok(Some(block))` to attach, `Ok(None)` when the
/// result names no image, `Err(warning)` when it names one that cannot be attached.
pub fn take_image(result: &mut Value) -> Result<Option<Value>, String> {
    if let Some(base64) = result
        .get_mut("inline_thumbnail")
        .and_then(Value::as_object_mut)
        .and_then(|thumbnail| thumbnail.remove("base64"))
    {
        let base64 = base64.as_str().unwrap_or_default();
        return from_base64(base64).map(Some).ok_or_else(|| {
            "No image attached: inline_thumbnail is not a base64 PNG, JPEG, GIF or WebP."
                .to_string()
        });
    }
    match result.get("path").and_then(Value::as_str) {
        Some(path) => from_path(path).map(Some),
        None => Ok(None),
    }
}

fn from_base64(data: &str) -> Option<Value> {
    let bytes = STANDARD.decode(data.trim()).ok()?;
    from_bytes(&bytes)
}

fn from_path(path: &str) -> Result<Value, String> {
    let file = ba_protocol::platform::expand_home(path);
    let unreadable = |e: std::io::Error| format!("No image attached: cannot read {path}: {e}.");
    let size = std::fs::metadata(&file).map_err(unreadable)?.len();
    if size as usize > MAX_IMAGE_BYTES {
        return Err(format!(
            "No image attached: {path} is {size} bytes, over the {} MiB image limit; inline_thumbnail attaches a downscaled PNG instead.",
            MAX_IMAGE_BYTES / (1024 * 1024)
        ));
    }
    let bytes = std::fs::read(&file).map_err(unreadable)?;
    from_bytes(&bytes).ok_or_else(|| {
        format!(
            "No image attached: {path} is not PNG, JPEG, GIF or WebP; inline_thumbnail attaches a PNG thumbnail instead."
        )
    })
}

fn from_bytes(bytes: &[u8]) -> Option<Value> {
    if bytes.is_empty() || bytes.len() > MAX_IMAGE_BYTES {
        return None;
    }
    let mime = sniff_mime(bytes)?;
    Some(json!({
        "type": "image",
        "data": STANDARD.encode(bytes),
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
    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        return Some("image/gif");
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Some("image/webp");
    }
    None
}
