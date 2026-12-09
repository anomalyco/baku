//! The model image of a render: the picture a model is handed, sized and encoded for vision
//! models; the full-resolution file stays as written.
//!
//! Size: Claude reads an image at its native resolution up to 1568 px on the long edge on every
//! model (the standard tier; Claude 4.7 and later read up to 2576 px) and charges
//! ceil(w/28) x ceil(h/28) visual tokens for it, so pixels past 1568 cost up to ~3x the tokens
//! on the high-resolution tier for a render check
//! (https://platform.claude.com/docs/en/build-with-claude/vision, "Resolution and token cost").
//! 1568 also stays inside what clients resize to on their own: Claude Code and the API's
//! many-image limit (2000 px), OpenCode's default image limits (2000 x 2000, 5 MB base64,
//! packages/core/src/image.ts) and Codex (2048 px, codex-rs/utils/image), so no client resizes
//! it again (the standard tier's token budget still shrinks a 1568x882 image to 1456x819).
//!
//! Encoding: JPEG at quality 90 for opaque images: sampling noise and one-pixel edges stay
//! distinguishable from compression artefacts, and a 1568 px render is about 100 KB. PNG
//! when the image has alpha (a transparent-film render), which JPEG cannot carry. Bytes stay
//! under 5 MB base64 (Amazon Bedrock's per-image limit, the tightest Claude platform; the
//! Claude API takes 10 MB): an image over it is shrunk by a quarter until it fits.

use image::codecs::jpeg::JpegEncoder;
use image::{ExtendedColorType, ImageEncoder, RgbImage, RgbaImage};
use std::path::Path;

/// Longest side of a model image in pixels.
pub const MODEL_IMAGE_MAX_EDGE: u32 = 1568;
/// Largest model image in bytes: 5 MB once base64-encoded.
pub const MODEL_IMAGE_MAX_BYTES: u64 = 5 * 1024 * 1024 / 4 * 3;
/// JPEG quality of an opaque model image.
pub const MODEL_IMAGE_JPEG_QUALITY: u8 = 90;

/// An encoded model image.
#[derive(Debug, Clone)]
pub struct ModelImage {
    pub bytes: Vec<u8>,
    pub mime: &'static str,
    pub width: u32,
    pub height: u32,
}

/// The extension of a model image's MIME type.
pub fn model_image_extension(mime: &str) -> &'static str {
    if mime == "image/png" { "png" } else { "jpg" }
}

/// Whether an encoded PNG or JPEG of this size can be handed to a model as it is.
pub fn is_model_sized(width: u32, height: u32, bytes: u64) -> bool {
    width.max(height) <= MODEL_IMAGE_MAX_EDGE && bytes <= MODEL_IMAGE_MAX_BYTES
}

/// The model image of top-down RGBA8 pixels: downscaled (never up) to MODEL_IMAGE_MAX_EDGE,
/// PNG keeping the alpha when `alpha`, else JPEG.
pub fn model_image_rgba8(
    width: u32,
    height: u32,
    rgba: &[u8],
    alpha: bool,
) -> Result<ModelImage, String> {
    let img = RgbaImage::from_raw(width, height, rgba.to_vec()).ok_or_else(|| {
        format!(
            "RGBA buffer has {} bytes for a {width}x{height} image",
            rgba.len()
        )
    })?;
    if alpha {
        fit(img, encode_png_rgba)
    } else {
        fit(
            image::DynamicImage::ImageRgba8(img).to_rgb8(),
            encode_jpeg_rgb,
        )
    }
}

/// The model image of a PNG or JPEG file (any file name): PNG when the file has an alpha
/// channel, else JPEG.
pub fn model_image_file(path: &Path) -> Result<ModelImage, String> {
    let img = image::ImageReader::open(path)
        .and_then(|reader| reader.with_guessed_format())
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?
        .decode()
        .map_err(|e| format!("cannot decode {}: {e}", path.display()))?;
    if img.color().has_alpha() {
        fit(img.to_rgba8(), encode_png_rgba)
    } else {
        fit(img.to_rgb8(), encode_jpeg_rgb)
    }
}

/// Encodes one 8-bit image buffer as a model image.
type Encode<P> = fn(&image::ImageBuffer<P, Vec<u8>>) -> Result<ModelImage, String>;

/// Downscales to the edge cap, then by a quarter at a time while the encoding is over the byte cap.
fn fit<P: image::Pixel<Subpixel = u8> + 'static>(
    img: image::ImageBuffer<P, Vec<u8>>,
    encode: Encode<P>,
) -> Result<ModelImage, String> {
    let mut edge = MODEL_IMAGE_MAX_EDGE;
    loop {
        let (w, h) = fitted(img.width(), img.height(), edge);
        let encoded = if (w, h) == img.dimensions() {
            encode(&img)?
        } else {
            encode(&image::imageops::resize(
                &img,
                w,
                h,
                image::imageops::FilterType::Lanczos3,
            ))?
        };
        if encoded.bytes.len() as u64 <= MODEL_IMAGE_MAX_BYTES || w.max(h) <= 1 {
            return Ok(encoded);
        }
        edge = w.max(h) * 3 / 4;
    }
}

/// The size of the model image of a `width` x `height` image: the long side at most
/// MODEL_IMAGE_MAX_EDGE, the aspect kept to the nearest pixel; never upscaled.
pub fn model_image_size(width: u32, height: u32) -> (u32, u32) {
    fitted(width, height, MODEL_IMAGE_MAX_EDGE)
}

/// The size that fits `edge` on the long side, keeping the aspect ratio; never upscales.
fn fitted(width: u32, height: u32, edge: u32) -> (u32, u32) {
    let longest = width.max(height);
    if longest <= edge {
        return (width, height);
    }
    let scale = edge as f64 / longest as f64;
    (
        ((width as f64 * scale).round() as u32).max(1),
        ((height as f64 * scale).round() as u32).max(1),
    )
}

fn encode_jpeg_rgb(img: &RgbImage) -> Result<ModelImage, String> {
    let mut bytes = Vec::new();
    JpegEncoder::new_with_quality(&mut bytes, MODEL_IMAGE_JPEG_QUALITY)
        .write_image(
            img.as_raw(),
            img.width(),
            img.height(),
            ExtendedColorType::Rgb8,
        )
        .map_err(|e| format!("failed to encode JPEG: {e}"))?;
    Ok(ModelImage {
        bytes,
        mime: "image/jpeg",
        width: img.width(),
        height: img.height(),
    })
}

fn encode_png_rgba(img: &RgbaImage) -> Result<ModelImage, String> {
    Ok(ModelImage {
        bytes: crate::encode_png_rgba8(img.width(), img.height(), img.as_raw(), true)?,
        mime: "image/png",
        width: img.width(),
        height: img.height(),
    })
}
