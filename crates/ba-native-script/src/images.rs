//! Secure loading and BSG1 registration of encoded image textures.
//!
//! Images are read once at load time, confined to the supplied script root,
//! and kept self-contained in their JSON record. Projecting a material later
//! never touches the filesystem; it only registers the embedded PNG payload.

use anyhow::{Context, Result, ensure};
use ba_scene_graph::{H, Scene, wire};
use serde_json::{Value, json};
use std::{
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};

const MAX_IMAGE: usize = 64 << 20;
const PNG_SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
const BASE64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn fallback(reason: impl Into<String>) -> anyhow::Error {
    crate::fallback(reason)
}

fn encode_base64(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = chunk.get(1).map_or(0, |&b| u32::from(b));
        let b2 = chunk.get(2).map_or(0, |&b| u32::from(b));
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(BASE64[((n >> 18) & 63) as usize] as char);
        out.push(BASE64[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(BASE64[((n >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(BASE64[(n & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn base64_value(byte: u8) -> Option<u8> {
    match byte {
        b'A'..=b'Z' => Some(byte - b'A'),
        b'a'..=b'z' => Some(byte - b'a' + 26),
        b'0'..=b'9' => Some(byte - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

fn decode_base64(text: &str) -> Result<Vec<u8>> {
    let text = text.trim();
    let text = text.strip_prefix("data:").map_or(text, |rest| {
        rest.split_once(',').map_or(rest, |(_, body)| body)
    });
    let clean: Vec<u8> = text.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    ensure!(
        clean.len().is_multiple_of(4),
        "invalid base64 image data length"
    );
    let mut out = Vec::with_capacity(clean.len() / 4 * 3);
    for (index, chunk) in clean.as_chunks::<4>().0.iter().enumerate() {
        let last = index + 1 == clean.len() / 4;
        let pad = if chunk[2] == b'=' {
            ensure!(last && chunk[3] == b'=', "invalid base64 padding");
            2
        } else if chunk[3] == b'=' {
            ensure!(last, "invalid base64 padding");
            1
        } else {
            0
        };
        let a = base64_value(chunk[0]).context("invalid base64 image data")?;
        let b = base64_value(chunk[1]).context("invalid base64 image data")?;
        let c = if pad >= 2 {
            0
        } else {
            base64_value(chunk[2]).context("invalid base64 image data")?
        };
        let d = if pad >= 1 {
            0
        } else {
            base64_value(chunk[3]).context("invalid base64 image data")?
        };
        ensure!(pad < 2 || b & 0x0f == 0, "non-canonical base64 padding");
        ensure!(pad < 1 || c & 0x03 == 0, "non-canonical base64 padding");
        let n = (u32::from(a) << 18) | (u32::from(b) << 12) | (u32::from(c) << 6) | u32::from(d);
        out.push(((n >> 16) & 0xff) as u8);
        if pad < 2 {
            out.push(((n >> 8) & 0xff) as u8);
        }
        if pad < 1 {
            out.push((n & 0xff) as u8);
        }
        ensure!(out.len() <= MAX_IMAGE, "image exceeds 64 MiB");
    }
    Ok(out)
}

fn decode_bytes(value: &Value) -> Result<Option<Vec<u8>>> {
    match value {
        Value::Null => Ok(None),
        Value::String(text) => {
            if text.is_empty() {
                return Ok(None);
            }
            if let Some(hex) = text.strip_prefix("hex:") {
                ensure!(hex.len().is_multiple_of(2), "invalid hex image data length");
                let mut bytes = Vec::with_capacity(hex.len() / 2);
                for pair in hex.as_bytes().as_chunks::<2>().0 {
                    let digit = |b: u8| -> Result<u8> {
                        match b {
                            b'0'..=b'9' => Ok(b - b'0'),
                            b'a'..=b'f' => Ok(b - b'a' + 10),
                            b'A'..=b'F' => Ok(b - b'A' + 10),
                            _ => anyhow::bail!("invalid hex image data"),
                        }
                    };
                    bytes.push((digit(pair[0])? << 4) | digit(pair[1])?);
                }
                Ok(Some(bytes))
            } else {
                decode_base64(text).map(Some)
            }
        }
        Value::Array(items) => {
            ensure!(items.len() <= MAX_IMAGE, "image exceeds 64 MiB");
            let mut bytes = Vec::with_capacity(items.len());
            for item in items {
                let byte = item.as_u64().context("image data must contain bytes")?;
                ensure!(byte <= 255, "image data must contain bytes");
                bytes.push(byte as u8);
            }
            Ok(Some(bytes))
        }
        Value::Object(map) => {
            for key in [
                "data",
                "encoded",
                "encoded_data",
                "bytes",
                "payload",
                "packed_data",
                "content",
            ] {
                if let Some(found) = map.get(key)
                    && let Some(bytes) = decode_bytes(found)?
                {
                    return Ok(Some(bytes));
                }
            }
            Ok(None)
        }
        _ => anyhow::bail!("image data must be base64 text or a byte array"),
    }
}

pub(crate) fn embedded_data(image: &Value) -> Result<Option<Vec<u8>>> {
    for key in [
        "data",
        "encoded",
        "encoded_data",
        "bytes",
        "payload",
        "packed_data",
        "content",
        "packed_file",
    ] {
        if let Some(found) = image.get(key)
            && let Some(bytes) = decode_bytes(found)?
        {
            return Ok(Some(bytes));
        }
    }
    if let Some(packed) = image.get("packed")
        && !packed.is_boolean()
        && let Some(bytes) = decode_bytes(packed)?
    {
        return Ok(Some(bytes));
    }
    Ok(None)
}

fn validate_png(bytes: &[u8]) -> Result<()> {
    ensure!(bytes.len() <= MAX_IMAGE, "image exceeds 64 MiB");
    if !bytes.starts_with(PNG_SIGNATURE) || bytes.len() < 33 {
        return Err(fallback("unsupported image format: expected PNG"));
    }
    Ok(())
}

fn png_size(bytes: &[u8]) -> Option<[u32; 2]> {
    if bytes.len() < 24 || &bytes[12..16] != b"IHDR" {
        return None;
    }
    let width = u32::from_be_bytes(bytes[16..20].try_into().ok()?);
    let height = u32::from_be_bytes(bytes[20..24].try_into().ok()?);
    (width > 0 && height > 0).then_some([width, height])
}

/// Return the canonical path of a regular image file, confined to `root`
/// whenever the request supplied one.
fn resolve(root: Option<&Path>, path: &str) -> Result<PathBuf> {
    ensure!(!path.is_empty(), "image path required");
    ensure!(!path.contains('\0'), "image path contains NUL");
    let raw = Path::new(path);
    let resolved = if let Some(root) = root {
        let root = root.canonicalize().context("image root is unavailable")?;
        ensure!(root.is_dir(), "image root is not a directory");
        let target = if raw.is_absolute() {
            raw.to_path_buf()
        } else {
            root.join(raw)
        };
        let target = target.canonicalize().context("image file is unavailable")?;
        ensure!(target.starts_with(&root), "image outside script root");
        target
    } else {
        raw.canonicalize().context("image file is unavailable")?
    };
    let file = File::open(&resolved).context("open image file")?;
    let metadata = file.metadata().context("image metadata")?;
    ensure!(metadata.is_file(), "expected a regular image file");
    ensure!(metadata.len() <= MAX_IMAGE as u64, "image exceeds 64 MiB");
    Ok(resolved)
}

/// Load a PNG into a self-contained image record. No path resolution happens
/// later when a material projects this record into BSG1.
pub(crate) fn load(root: Option<&Path>, path: &str) -> Result<Value> {
    let resolved = resolve(root, path)?;
    let file = File::open(&resolved).context("open image file")?;
    let mut bytes = Vec::new();
    file.take(MAX_IMAGE as u64 + 1)
        .read_to_end(&mut bytes)
        .context("read image file")?;
    validate_png(&bytes)?;
    let name = Path::new(path)
        .file_name()
        .and_then(|part| part.to_str())
        .filter(|name| !name.is_empty())
        .context("image name required")?;
    let mut record = json!({
        "name": name,
        "filepath": path,
        "source": "FILE",
        "packed": false,
        "format": "PNG",
        "encoding": "base64",
        "data": encode_base64(&bytes),
        "colorspace_settings": {"name": "sRGB"},
    });
    if let Some(size) = png_size(&bytes) {
        record["size"] = json!(size);
        record["width"] = json!(size[0]);
        record["height"] = json!(size[1]);
    }
    Ok(record)
}

/// Register the image's embedded PNG payload as a BSG1 image asset and return
/// the asset hash to bind in an `image_texture` node's `filename` field.
pub(crate) fn texture(image: &Value, scene: &mut Scene) -> Result<H> {
    let object = image.as_object().context("image must be a record")?;
    if let Some(source) = object.get("source").and_then(Value::as_str)
        && !matches!(source, "FILE" | "SEQUENCE")
    {
        return Err(fallback(format!("image source {source} is not supported")));
    }
    let bytes = embedded_data(image)?
        .ok_or_else(|| fallback("image texture requires embedded image data"))?;
    validate_png(&bytes)?;
    let hash = wire::slab_hash(13, 1, 1, bytes.len() as u64, &bytes);
    let id = hash[..16].try_into().context("image asset id")?;
    scene.assets.0.entry(id).or_insert(bytes);
    Ok(hash)
}

/// Freeze a sequence's selected frame at the transaction boundary. Loading
/// another document never consults paths embedded in the saved sidecar.
/// The same image can be used by several nodes only if their timing agrees.
pub(crate) fn sequence_frames(root: Option<&Path>, state: &mut Value) -> Result<()> {
    let frame = state["scene"]["frame_current"].as_i64().unwrap_or(1);
    let mut requests = std::collections::BTreeMap::new();
    for key in ["materials", "worlds"] {
        for owner in state[key].as_array().into_iter().flatten() {
            for node in owner["tree"]["nodes"].as_array().into_iter().flatten() {
                let Some(name) = node["image"].as_str() else {
                    continue;
                };
                let Some(img) = crate::studio::named(&state["images"], name) else {
                    continue;
                };
                if img["source"] != "SEQUENCE" {
                    continue;
                }
                let user = &node["image_user"];
                let start = user["frame_start"].as_i64().unwrap_or(1);
                let duration = user["frame_duration"].as_i64().unwrap_or(1);
                let offset = user["frame_offset"].as_i64().unwrap_or(0);
                ensure!(
                    (1..=1_000_000).contains(&duration),
                    "invalid image duration"
                );
                let relative = frame
                    .checked_sub(start)
                    .context("sequence frame overflow")?;
                let local = if user["use_cyclic"] == true {
                    relative.rem_euclid(duration)
                } else {
                    relative.clamp(0, duration - 1)
                };
                let index = local
                    .checked_add(offset)
                    .context("sequence offset overflow")?;
                if requests
                    .insert(name.to_owned(), index)
                    .is_some_and(|prev| prev != index)
                {
                    return Err(fallback(
                        "image_user: conflicting sequence frame selections",
                    ));
                }
            }
        }
    }
    for image in state["images"].as_array_mut().into_iter().flatten() {
        let Some(index) = image["name"].as_str().and_then(|n| requests.get(n)) else {
            continue;
        };
        if image["frame_index"].as_i64() == Some(*index) {
            continue;
        }
        let path = image["filepath"].as_str().context("missing image path")?;
        let end = path.rfind('.').context("sequence extension")?;
        let start = path[..end]
            .trim_end_matches(|c: char| c.is_ascii_digit())
            .len();
        ensure!(
            (1..=12).contains(&(end - start)),
            "expected numbered sequence filename"
        );
        let n = path[start..end]
            .parse::<i64>()?
            .checked_add(*index)
            .context("frame overflow")?;
        ensure!(n >= 0, "negative image number");
        let filename = format!(
            "{}{:0width$}{}",
            &path[..start],
            n,
            &path[end..],
            width = end - start
        );
        let mut loaded = load(root, &filename)?;
        for key in ["data", "width", "height", "size"] {
            image[key] = loaded[key].take();
        }
        image["frame_index"] = json!(index);
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    const PNG: &[u8] = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89";

    #[test]
    fn round_trips_base64() {
        for bytes in [&b""[..], b"a", b"ab", b"abc", PNG] {
            let encoded = encode_base64(bytes);
            assert_eq!(decode_base64(&encoded).unwrap(), bytes);
        }
        assert!(decode_base64("abc").is_err());
        assert!(decode_base64("!!!!").is_err());
        assert_eq!(decode_base64("data:image/png;base64,YQ==").unwrap(), b"a");
    }

    #[test]
    fn load_confines_and_embeds_png() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("tex.png");
        fs::write(&file, PNG).unwrap();
        let record = load(Some(dir.path()), "tex.png").unwrap();
        assert_eq!(record["name"], "tex.png");
        assert_eq!(record["filepath"], "tex.png");
        assert_eq!(record["source"], "FILE");
        assert_eq!(record["packed"].as_bool(), Some(false));
        assert_eq!(record["size"], json!([1, 1]));
        assert_eq!(
            decode_base64(record["data"].as_str().unwrap()).unwrap(),
            PNG
        );

        let absolute = load(None, file.to_str().unwrap()).unwrap();
        assert_eq!(absolute["name"], "tex.png");
    }

    #[test]
    fn load_rejects_traversal_directories_and_non_png() {
        let outer = tempfile::tempdir().unwrap();
        let root = outer.path().join("root");
        fs::create_dir(&root).unwrap();
        let outside = outer.path().join("secret.png");
        fs::write(&outside, PNG).unwrap();
        fs::write(root.join("ok.png"), PNG).unwrap();

        assert!(load(Some(&root), "../secret.png").is_err());
        assert!(load(Some(&root), outside.to_str().unwrap()).is_err());
        assert!(load(Some(&root), ".").is_err());
        assert!(load(Some(&root), "missing.png").is_err());

        let text = root.join("note.txt");
        fs::write(&text, b"not a png image at all, definitely too short").unwrap();
        let error = load(Some(&root), "note.txt").unwrap_err();
        assert!(error.downcast_ref::<crate::FallbackRequired>().is_some());
    }

    #[cfg(unix)]
    #[test]
    fn load_rejects_symlink_escape() {
        let outer = tempfile::tempdir().unwrap();
        let root = outer.path().join("root");
        fs::create_dir(&root).unwrap();
        let outside = outer.path().join("secret.png");
        fs::write(&outside, PNG).unwrap();
        std::os::unix::fs::symlink(&outside, root.join("link.png")).unwrap();
        assert!(load(Some(&root), "link.png").is_err());
    }

    #[test]
    fn texture_registers_asset_from_embedded_data_only() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("tex.png");
        fs::write(&file, PNG).unwrap();
        let record = load(Some(dir.path()), "tex.png").unwrap();
        let mut scene = Scene::default();
        let hash = texture(&record, &mut scene).unwrap();
        assert_eq!(hash, wire::slab_hash(13, 1, 1, PNG.len() as u64, PNG));
        let id: [u8; 16] = hash[..16].try_into().unwrap();
        assert_eq!(scene.assets.0.get(&id).map(Vec::as_slice), Some(PNG));
        scene.build().unwrap();

        // Even if the original file changes or disappears, the record no
        // longer consults the filesystem.
        fs::remove_file(&file).unwrap();
        let mut again = Scene::default();
        assert_eq!(texture(&record, &mut again).unwrap(), hash);
    }

    #[test]
    fn texture_never_reads_filepath_and_rejects_unsupported_input() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("tex.png");
        fs::write(&file, PNG).unwrap();
        let mut scene = Scene::default();
        let missing = json!({
            "name": "tex.png",
            "filepath": file.to_str().unwrap(),
            "source": "FILE",
            "packed": false,
        });
        let error = texture(&missing, &mut scene).unwrap_err();
        assert!(error.downcast_ref::<crate::FallbackRequired>().is_some());
        assert!(scene.assets.0.is_empty());

        let unsupported = json!({
            "name": "movie.png",
            "filepath": "movie.mp4",
            "source": "MOVIE",
            "data": encode_base64(PNG),
        });
        let error = texture(&unsupported, &mut scene).unwrap_err();
        assert!(error.downcast_ref::<crate::FallbackRequired>().is_some());

        let not_png = json!({
            "name": "bad.png",
            "source": "FILE",
            "data": encode_base64(b"not a png image at all, definitely too short"),
        });
        let error = texture(&not_png, &mut scene).unwrap_err();
        assert!(error.downcast_ref::<crate::FallbackRequired>().is_some());

        let array_data = json!({
            "name": "tex.png",
            "source": "FILE",
            "data": PNG,
        });
        assert_eq!(
            texture(&array_data, &mut scene).unwrap(),
            wire::slab_hash(13, 1, 1, PNG.len() as u64, PNG)
        );
    }
}
