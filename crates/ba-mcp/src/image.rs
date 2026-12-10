//! The MCP image blocks of a result.
//!
//! A command's pictures travel as ImageContent blocks, never as base64 in the text: the file at
//! the result's `preview.path` (render.frame, render.contact_sheet) and each file in its
//! `previews` (script.run: every image its calls rendered), in that order, each once. The daemon
//! already sized and encoded them for a model (ba_imaging::model_image); they are base64-encoded
//! as-is with no image decode here. A preview that cannot be attached (the file is gone,
//! unreadable or not an image) is reported as a warning in the result.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};

/// The image blocks of a result's previews, in order, and a warning for each preview that
/// cannot be attached.
pub fn take_images(result: &Value) -> (Vec<Value>, Vec<String>) {
    let mut paths: Vec<&str> = Vec::new();
    let listed = result["previews"].as_array().into_iter().flatten();
    for path in std::iter::once(&result["preview"]["path"])
        .chain(listed)
        .filter_map(Value::as_str)
    {
        if !paths.contains(&path) {
            paths.push(path);
        }
    }
    let (mut images, mut warnings) = (Vec::new(), Vec::new());
    for path in paths {
        match from_path(path) {
            Ok(image) => images.push(image),
            Err(warning) => warnings.push(warning),
        }
    }
    (images, warnings)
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
