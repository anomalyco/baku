//! PNG encoding and the decoders of the rasters Blender writes (RS-02).

use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{ExtendedColorType, ImageEncoder, RgbImage};
use std::path::Path;

/// PNG bytes for an RGB image, encoded with the fast profile used across
/// ba-imaging.
pub fn encode_png_rgb8(img: &RgbImage) -> Result<Vec<u8>, String> {
    let (width, height) = img.dimensions();
    let mut out = Vec::new();
    PngEncoder::new_with_quality(&mut out, CompressionType::Fast, FilterType::Adaptive)
        .write_image(img.as_raw(), width, height, ExtendedColorType::Rgb8)
        .map_err(|e| format!("failed to encode PNG: {e}"))?;
    Ok(out)
}

/// PNG bytes for row-major, top-down RGBA8 pixels. `with_alpha = false` writes
/// RGB8 and drops the alpha channel (the format non-transparent renders expect).
pub fn encode_png_rgba8(
    width: u32,
    height: u32,
    rgba: &[u8],
    with_alpha: bool,
) -> Result<Vec<u8>, String> {
    if rgba.len() != width as usize * height as usize * 4 {
        return Err(format!(
            "RGBA buffer has {} bytes for a {width}x{height} image",
            rgba.len()
        ));
    }
    let mut out = Vec::new();
    let encoder =
        PngEncoder::new_with_quality(&mut out, CompressionType::Fast, FilterType::Adaptive);
    if with_alpha {
        encoder
            .write_image(rgba, width, height, ExtendedColorType::Rgba8)
            .map_err(|e| format!("failed to encode PNG: {e}"))?;
    } else {
        let rgb: Vec<u8> = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|px| [px[0], px[1], px[2]])
            .collect();
        encoder
            .write_image(&rgb, width, height, ExtendedColorType::Rgb8)
            .map_err(|e| format!("failed to encode PNG: {e}"))?;
    }
    Ok(out)
}

/// Decode a Blender TARGA/TARGA_RAW file (24/32-bit uncompressed or RLE) into
/// top-down RGBA8: (width, height, pixels).
pub fn decode_tga(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    let u16_le = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
    if bytes.len() < 18 {
        return Err("TGA file is shorter than its 18-byte header".to_string());
    }
    let id_len = bytes[0] as usize;
    if bytes[1] != 0 {
        return Err("TGA color-mapped images are not supported".to_string());
    }
    let image_type = bytes[2];
    let width = u16_le(12) as u32;
    let height = u16_le(14) as u32;
    let bpp = bytes[16];
    let descriptor = bytes[17];
    if width == 0 || height == 0 {
        return Err("TGA image has zero width or height".to_string());
    }
    if bpp != 24 && bpp != 32 {
        return Err(format!(
            "Unsupported TGA bit depth {} (expected 24 or 32)",
            bpp
        ));
    }
    let bytes_pp = (bpp / 8) as usize;
    let mut offset = 18 + id_len;
    let total = width as usize * height as usize;
    let mut pixels = vec![0u8; total * bytes_pp];

    match image_type {
        2 => {
            let needed = total * bytes_pp;
            if bytes.len() < offset + needed {
                return Err(format!(
                    "TGA pixel data truncated: need {} bytes, have {}",
                    needed,
                    bytes.len().saturating_sub(offset)
                ));
            }
            pixels.copy_from_slice(&bytes[offset..offset + needed]);
        }
        10 => {
            let mut written = 0usize;
            while written < total {
                if offset >= bytes.len() {
                    return Err("TGA RLE stream ended early".to_string());
                }
                let packet = bytes[offset];
                offset += 1;
                let count = (packet & 0x7F) as usize + 1;
                let run = packet & 0x80 != 0;
                if written + count > total {
                    return Err("TGA RLE packet overruns the image".to_string());
                }
                if run {
                    if offset + bytes_pp > bytes.len() {
                        return Err("TGA RLE run is truncated".to_string());
                    }
                    let value = &bytes[offset..offset + bytes_pp];
                    for _ in 0..count {
                        pixels[written * bytes_pp..(written + 1) * bytes_pp].copy_from_slice(value);
                        written += 1;
                    }
                    offset += bytes_pp;
                } else {
                    let needed = count * bytes_pp;
                    if offset + needed > bytes.len() {
                        return Err("TGA RLE literal packet is truncated".to_string());
                    }
                    pixels[written * bytes_pp..written * bytes_pp + needed]
                        .copy_from_slice(&bytes[offset..offset + needed]);
                    offset += needed;
                    written += count;
                }
            }
        }
        other => {
            return Err(format!(
                "Unsupported TGA image type {} (expected 2 or 10)",
                other
            ));
        }
    }

    let top_origin = descriptor & 0x20 != 0;
    let right_origin = descriptor & 0x10 != 0;
    let mut out = vec![0u8; total * 4];
    for y in 0..height {
        let src_y = if top_origin { y } else { height - 1 - y };
        for x in 0..width {
            let src_x = if right_origin { width - 1 - x } else { x };
            let si = (src_y as usize * width as usize + src_x as usize) * bytes_pp;
            let di = (y as usize * width as usize + x as usize) * 4;
            out[di] = pixels[si + 2];
            out[di + 1] = pixels[si + 1];
            out[di + 2] = pixels[si];
            out[di + 3] = if bytes_pp == 4 { pixels[si + 3] } else { 255 };
        }
    }
    Ok((width, height, out))
}

/// Width and height of an image file, read from its header (the format from its content, so
/// any file name works).
pub fn image_dimensions(path: &Path) -> Result<(u32, u32), String> {
    image::ImageReader::open(path)
        .and_then(|reader| reader.with_guessed_format())
        .map_err(|e| format!("failed to read image {}: {e}", path.display()))?
        .into_dimensions()
        .map_err(|e| format!("failed to read image {}: {e}", path.display()))
}

/// Load an image and scale it to fit inside max_w x max_h, keeping its aspect
/// ratio (up or down; a contact-sheet cell centres the result).
pub fn fit_image_rgb8(path: &Path, max_w: u32, max_h: u32) -> Result<RgbImage, String> {
    if max_w == 0 || max_h == 0 {
        return Err("fit size must be greater than 0".to_string());
    }
    let img = image::open(path)
        .map_err(|e| format!("failed to open image {}: {e}", path.display()))?
        .to_rgb8();
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return Err(format!("image {} has an empty size", path.display()));
    }
    let scale = (max_w as f64 / w as f64).min(max_h as f64 / h as f64);
    let tw = ((w as f64 * scale).round() as u32).clamp(1, max_w);
    let th = ((h as f64 * scale).round() as u32).clamp(1, max_h);
    if (tw, th) == (w, h) {
        return Ok(img);
    }
    Ok(image::imageops::resize(
        &img,
        tw,
        th,
        image::imageops::FilterType::Triangle,
    ))
}

/// Decode an encoded image (PNG, ...) into (width, height, top-down RGBA8).
pub fn decode_rgba8(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    let img = image::load_from_memory(bytes)
        .map_err(|e| format!("failed to decode image: {e}"))?
        .to_rgba8();
    let (w, h) = img.dimensions();
    Ok((w, h, img.into_raw()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_rgba8_roundtrips_with_and_without_alpha() {
        let rgba = [
            255, 0, 0, 255, 0, 255, 0, 128, 0, 0, 255, 0, 10, 20, 30, 255,
        ];
        for with_alpha in [true, false] {
            let png = encode_png_rgba8(2, 2, &rgba, with_alpha).unwrap();
            assert_eq!(&png[..8], &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
            let (w, h, decoded) = decode_rgba8(&png).unwrap();
            assert_eq!((w, h), (2, 2));
            for at in [0, 4, 8] {
                assert_eq!(&decoded[at..at + 3], &rgba[at..at + 3]);
            }
            assert_eq!(decoded[7], if with_alpha { 128 } else { 255 });
            assert_eq!(decoded[11], if with_alpha { 0 } else { 255 });
        }
        assert!(encode_png_rgba8(2, 2, &rgba[..15], true).is_err());
    }

    #[test]
    fn tga_24bit_bottom_up_decodes_flipped_and_converted() {
        // 2x2, bottom-up origin (descriptor 0), BGR order.
        let mut bytes = vec![0u8; 18];
        bytes[2] = 2;
        bytes[12] = 2;
        bytes[14] = 2;
        bytes[16] = 24;
        // bottom row: blue, green ; top row: red, white
        bytes.extend_from_slice(&[255, 0, 0, 0, 255, 0]);
        bytes.extend_from_slice(&[0, 0, 255, 255, 255, 255]);
        let (w, h, rgba) = decode_tga(&bytes).unwrap();
        assert_eq!((w, h), (2, 2));
        assert_eq!(&rgba[0..4], &[255, 0, 0, 255]);
        assert_eq!(&rgba[4..8], &[255, 255, 255, 255]);
        assert_eq!(&rgba[8..12], &[0, 0, 255, 255]);
    }

    #[test]
    fn tga_32bit_top_down_rle() {
        let mut bytes = vec![0u8; 18];
        bytes[2] = 10;
        bytes[12] = 2;
        bytes[14] = 2;
        bytes[16] = 32;
        bytes[17] = 0x28; // top-down + 8 alpha bits
        bytes.extend_from_slice(&[0x81, 0, 0, 255, 128]);
        bytes.extend_from_slice(&[0x01, 255, 0, 0, 255, 0, 255, 0, 200]);
        let (w, h, rgba) = decode_tga(&bytes).unwrap();
        assert_eq!((w, h), (2, 2));
        assert_eq!(&rgba[0..4], &[255, 0, 0, 128]);
        assert_eq!(&rgba[4..8], &[255, 0, 0, 128]);
        assert_eq!(&rgba[8..12], &[0, 0, 255, 255]);
        assert_eq!(&rgba[12..16], &[0, 255, 0, 200]);
    }
}
