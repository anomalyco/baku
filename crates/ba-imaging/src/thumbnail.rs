//! PNG encoding and the decoders of the rasters Blender writes (RS-02).

use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{ExtendedColorType, ImageEncoder, RgbImage};
use std::io::Write;
use std::path::Path;

/// `image` exposes no sRGB intent on its PNG encoder. Insert the fixed
/// perceptual sRGB chunk immediately after IHDR as the display raster is
/// streamed out. No second image buffer, color conversion or pixel hashing.
fn srgb_encoder(writer: impl Write, width: u32, height: u32) -> PngEncoder<impl Write> {
    struct Tagged<W> {
        writer: W,
        header_left: usize,
    }
    impl<W: Write> Write for Tagged<W> {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if self.header_left == 0 {
                return self.writer.write(buf);
            }
            let written = self.writer.write(&buf[..buf.len().min(self.header_left)])?;
            self.header_left -= written;
            if self.header_left == 0 {
                // Length, type, intent 0, CRC-32 of b"sRGB\0".
                self.writer.write_all(b"\0\0\0\x01sRGB\0\xae\xce\x1c\xe9")?;
            }
            Ok(written)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.writer.flush()
        }
    }
    let tagged = Tagged {
        writer,
        header_left: 8 + 12 + 13, // signature + chunk envelope + IHDR
    };
    // Large display rasters: Sub skips the per-row search across five filters.
    // Keep adaptive compression for thumbnails and their byte budgets.
    let filter = if width.max(height) > crate::MODEL_IMAGE_MAX_EDGE {
        FilterType::Sub
    } else {
        FilterType::Adaptive
    };
    PngEncoder::new_with_quality(tagged, CompressionType::Fast, filter)
}

/// Stream to an open file. A failed open never removes the previous file; a failed write
/// or flush never leaves a partial PNG behind.
fn write_png(
    path: &Path,
    encode: impl FnOnce(&mut std::io::BufWriter<std::fs::File>) -> Result<(), String>,
) -> Result<u64, String> {
    let file = std::fs::File::create(path).map_err(|e| e.to_string())?;
    let mut writer = std::io::BufWriter::new(file);
    if let Err(e) = encode(&mut writer).and_then(|_| writer.flush().map_err(|e| e.to_string())) {
        drop(writer);
        if let Err(cleanup) = std::fs::remove_file(path)
            && cleanup.kind() != std::io::ErrorKind::NotFound
        {
            return Err(format!(
                "{e}; could not remove partial PNG {}: {cleanup}",
                path.display()
            ));
        }
        return Err(e);
    }
    writer
        .get_ref()
        .metadata()
        .map(|m| m.len())
        .map_err(|e| e.to_string())
}

pub(crate) fn write_png_rgb8(path: &Path, img: &RgbImage) -> Result<u64, String> {
    write_png(path, |writer| encode_png_rgb8_to(writer, img))
}

/// Write a full-resolution PNG without retaining another copy for a preview.
pub fn write_png_rgba8(
    path: &Path,
    width: u32,
    height: u32,
    rgba: &[u8],
    channels: PngChannels,
) -> Result<u64, String> {
    write_png(path, |writer| {
        encode_png_rgba8_to(writer, width, height, rgba, channels)
    })
}

/// PNG bytes for an RGB image, encoded with the fast profile used across
/// ba-imaging.
pub fn encode_png_rgb8(img: &RgbImage) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    encode_png_rgb8_to(&mut out, img)?;
    Ok(out)
}

/// Write the PNG of an RGB image to `writer`, encoding as it goes: the encoded file is never
/// held in memory, so a large image costs its pixels plus the encoder's buffers, not its pixels
/// plus a second full copy of the file.
fn encode_png_rgb8_to(writer: impl Write, img: &RgbImage) -> Result<(), String> {
    let (width, height) = img.dimensions();
    srgb_encoder(writer, width, height)
        .write_image(img.as_raw(), width, height, ExtendedColorType::Rgb8)
        .map_err(|e| format!("failed to encode PNG: {e}"))
}

/// The channels a PNG of RGBA8 pixels keeps, as Blender's colour modes BW, RGB and RGBA write
/// them: `Grey` keeps red (Blender's BW pixels have red = green = blue), `Rgb` drops alpha.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PngChannels {
    Grey,
    Rgb,
    Rgba,
}

/// PNG bytes for row-major, top-down RGBA8 pixels, with `channels` of them.
pub fn encode_png_rgba8(
    width: u32,
    height: u32,
    rgba: &[u8],
    channels: PngChannels,
) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    encode_png_rgba8_to(&mut out, width, height, rgba, channels)?;
    Ok(out)
}

/// Uncompressed 8-bit PNG bytes for off-thread compression pipelines.
pub fn encode_png_rgba8_uncompressed(
    width: u32,
    height: u32,
    rgba: &[u8],
    channels: PngChannels,
) -> Result<Vec<u8>, String> {
    if rgba.len() != width as usize * height as usize * 4 {
        return Err(format!(
            "RGBA buffer has {} bytes for a {width}x{height} image",
            rgba.len()
        ));
    }
    let mut out = Vec::new();
    let mut enc = png::Encoder::new(&mut out, width, height);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::NoCompression);
    let color_type = match channels {
        PngChannels::Grey => png::ColorType::Grayscale,
        PngChannels::Rgb => png::ColorType::Rgb,
        PngChannels::Rgba => png::ColorType::Rgba,
    };
    enc.set_color(color_type);
    let mut writer = enc
        .write_header()
        .map_err(|e| format!("failed to write PNG header: {e}"))?;
    match channels {
        PngChannels::Rgba => writer
            .write_image_data(rgba)
            .map_err(|e| format!("failed to encode PNG: {e}"))?,
        PngChannels::Rgb => {
            let rgb: Vec<u8> = rgba
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|px| [px[0], px[1], px[2]])
                .collect();
            writer
                .write_image_data(&rgb)
                .map_err(|e| format!("failed to encode PNG: {e}"))?;
        }
        PngChannels::Grey => {
            let grey: Vec<u8> = rgba.as_chunks::<4>().0.iter().map(|px| px[0]).collect();
            writer
                .write_image_data(&grey)
                .map_err(|e| format!("failed to encode PNG: {e}"))?;
        }
    }
    drop(writer);
    Ok(out)
}

/// Encode a true 16-bit PNG directly from scene-linear associated RGBA floats
/// via the scene's `DisplayView`, preserving full 16-bit tonal precision
/// (`0..=65535`) without an 8-bit quantization bottleneck.
pub fn encode_png_from_linear16(
    width: u32,
    height: u32,
    linear_rgba: &[[f32; 4]],
    view: &crate::view::DisplayView,
    channels: PngChannels,
    compression: i32,
) -> Result<Vec<u8>, String> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "PNG dimensions overflow".to_owned())?;
    if width == 0 || height == 0 || linear_rgba.len() != expected {
        return Err(format!(
            "Linear buffer has {} pixels for a {width}x{height} image",
            linear_rgba.len()
        ));
    }
    let mut flat: Vec<f32> = Vec::with_capacity(expected * 4);
    for px in linear_rgba {
        flat.extend_from_slice(px);
    }
    view.apply_rgba(&mut flat, true);

    let mut out = Vec::new();
    let mut enc = png::Encoder::new(&mut out, width, height);
    enc.set_depth(png::BitDepth::Sixteen);
    let comp = if compression == 0 {
        png::Compression::NoCompression
    } else if compression >= 85 {
        png::Compression::High
    } else if compression >= 40 {
        png::Compression::Balanced
    } else {
        png::Compression::Fast
    };
    enc.set_compression(comp);
    let (color_type, stride) = match channels {
        PngChannels::Grey => (png::ColorType::Grayscale, 2usize),
        PngChannels::Rgb => (png::ColorType::Rgb, 6usize),
        PngChannels::Rgba => (png::ColorType::Rgba, 8usize),
    };
    enc.set_color(color_type);
    let mut writer = enc
        .write_header()
        .map_err(|e| format!("failed to write 16-bit PNG header: {e}"))?;
    let to_u16 = |v: f32| -> u16 {
        if v.is_nan() {
            0
        } else {
            (v.clamp(0.0, 1.0) * 65535.0).round() as u16
        }
    };
    let mut data = Vec::with_capacity(expected * stride);
    for px in flat.as_chunks::<4>().0 {
        match channels {
            PngChannels::Grey => {
                let luma = 0.2126 * px[0].clamp(0.0, 1.0)
                    + 0.7152 * px[1].clamp(0.0, 1.0)
                    + 0.0722 * px[2].clamp(0.0, 1.0);
                data.extend_from_slice(&to_u16(luma).to_be_bytes());
            }
            PngChannels::Rgb => {
                data.extend_from_slice(&to_u16(px[0]).to_be_bytes());
                data.extend_from_slice(&to_u16(px[1]).to_be_bytes());
                data.extend_from_slice(&to_u16(px[2]).to_be_bytes());
            }
            PngChannels::Rgba => {
                data.extend_from_slice(&to_u16(px[0]).to_be_bytes());
                data.extend_from_slice(&to_u16(px[1]).to_be_bytes());
                data.extend_from_slice(&to_u16(px[2]).to_be_bytes());
                data.extend_from_slice(&to_u16(px[3]).to_be_bytes());
            }
        }
    }
    writer
        .write_image_data(&data)
        .map_err(|e| format!("failed to encode 16-bit PNG: {e}"))?;
    drop(writer);
    Ok(out)
}

/// Write the PNG of row-major, top-down RGBA8 pixels with `channels` of them to `writer`,
/// encoding as it goes: the encoded file is never held in memory, so a large image costs its
/// pixels plus the encoder's buffers, not its pixels plus a second full copy of the file.
fn encode_png_rgba8_to(
    writer: impl Write,
    width: u32,
    height: u32,
    rgba: &[u8],
    channels: PngChannels,
) -> Result<(), String> {
    if rgba.len() != width as usize * height as usize * 4 {
        return Err(format!(
            "RGBA buffer has {} bytes for a {width}x{height} image",
            rgba.len()
        ));
    }
    let encoder = srgb_encoder(writer, width, height);
    let pixels = rgba.as_chunks::<4>().0.iter();
    // RGBA needs no conversion buffer at all; RGB and BW do, as Blender's writer drops the rest.
    let converted: Vec<u8>;
    let (data, color): (&[u8], ExtendedColorType) = match channels {
        PngChannels::Rgba => (rgba, ExtendedColorType::Rgba8),
        PngChannels::Rgb => {
            converted = pixels.flat_map(|px| [px[0], px[1], px[2]]).collect();
            (&converted, ExtendedColorType::Rgb8)
        }
        PngChannels::Grey => {
            converted = pixels.map(|px| px[0]).collect();
            (&converted, ExtendedColorType::L8)
        }
    };
    encoder
        .write_image(data, width, height, color)
        .map_err(|e| format!("failed to encode PNG: {e}"))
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
    let reader = image::ImageReader::open(path)
        .and_then(|reader| reader.with_guessed_format())
        .map_err(|e| format!("failed to read image {}: {e}", path.display()))?;
    if reader.format() == Some(image::ImageFormat::OpenExr) {
        let [w, h] = crate::exr_io::exr_dimensions_from_reader(reader.into_inner(), None)
            .map_err(|e| format!("failed to read image {}: {e}", path.display()))?;
        return Ok((w, h));
    }
    reader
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

/// fit_image_rgb8 with the alpha kept: scaled (up or down) with premultiplied alpha, so a
/// transparent pixel's colour never bleeds into its opaque neighbours.
pub fn fit_image_rgba8(path: &Path, max_w: u32, max_h: u32) -> Result<image::RgbaImage, String> {
    if max_w == 0 || max_h == 0 {
        return Err("fit size must be greater than 0".to_string());
    }
    let img = image::open(path)
        .map_err(|e| format!("failed to open image {}: {e}", path.display()))?
        .to_rgba8();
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
    let mut premultiplied = image::Rgba32FImage::new(w, h);
    for (out, px) in premultiplied.pixels_mut().zip(img.pixels()) {
        let a = px[3] as f32 / 255.0;
        *out = image::Rgba([
            px[0] as f32 / 255.0 * a,
            px[1] as f32 / 255.0 * a,
            px[2] as f32 / 255.0 * a,
            a,
        ]);
    }
    let resized = image::imageops::resize(
        &premultiplied,
        tw,
        th,
        image::imageops::FilterType::Triangle,
    );
    let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    Ok(image::RgbaImage::from_fn(tw, th, |x, y| {
        let px = resized.get_pixel(x, y);
        let a = px[3];
        let c = |v: f32| if a > 0.0 { byte(v / a) } else { 0 };
        image::Rgba([c(px[0]), c(px[1]), c(px[2]), byte(a)])
    }))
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
            let channels = if with_alpha {
                PngChannels::Rgba
            } else {
                PngChannels::Rgb
            };
            let png = encode_png_rgba8(2, 2, &rgba, channels).unwrap();
            assert_eq!(&png[..8], &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
            let (w, h, decoded) = decode_rgba8(&png).unwrap();
            assert_eq!((w, h), (2, 2));
            for at in [0, 4, 8] {
                assert_eq!(&decoded[at..at + 3], &rgba[at..at + 3]);
            }
            assert_eq!(decoded[7], if with_alpha { 128 } else { 255 });
            assert_eq!(decoded[11], if with_alpha { 0 } else { 255 });
        }
        assert!(encode_png_rgba8(2, 2, &rgba[..15], PngChannels::Rgba).is_err());
    }

    #[test]
    fn streamed_file_stats_agree_with_decoded_pixels_for_all_channel_modes() {
        let path = std::env::temp_dir().join(format!("ba-stream-{}.png", std::process::id()));
        let rgba: Vec<u8> = (0..(37 * 23 * 4)).map(|i| (i * 7 % 251) as u8).collect();
        for channels in [PngChannels::Rgba, PngChannels::Rgb, PngChannels::Grey] {
            let len = write_png_rgba8(&path, 37, 23, &rgba, channels).unwrap();
            assert_eq!(len, std::fs::metadata(&path).unwrap().len());
            let from_file = crate::compute_image_stats(&path).unwrap();
            let from_pixels =
                crate::compute_image_stats_from_pixels(37, 23, &rgba, channels).unwrap();
            assert_eq!(from_file, from_pixels);
        }
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn linear16_png_preserves_precision_beyond_8bit_levels() {
        let view = crate::view::DisplayView::new("Raw", "None", 0.0, 1.0).unwrap();
        // 512 smooth ramp steps across [0, 1]: 8-bit upscaling (v * 257) can only
        // ever produce <= 256 distinct 16-bit levels, all divisible by 257.
        let linear: Vec<[f32; 4]> = (0..512)
            .map(|i| {
                let v = i as f32 / 511.0;
                [v, v, v, 1.0]
            })
            .collect();
        let bytes = encode_png_from_linear16(512, 1, &linear, &view, PngChannels::Rgb, 15).unwrap();
        let decoder = png::Decoder::new(std::io::Cursor::new(&bytes));
        let mut reader = decoder.read_info().unwrap();
        assert_eq!(reader.info().bit_depth, png::BitDepth::Sixteen);
        assert_eq!(reader.info().color_type, png::ColorType::Rgb);
        let mut raw = vec![0u8; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut raw).unwrap();
        let samples: Vec<u16> = raw[..info.buffer_size()]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_be_bytes(*b))
            .collect();
        let red_values: std::collections::BTreeSet<u16> =
            samples.iter().step_by(3).copied().collect();
        assert!(
            red_values.len() > 400,
            "expected >400 distinct 16-bit levels, got {}",
            red_values.len()
        );
        assert!(
            red_values.iter().any(|&v| v % 257 != 0),
            "16-bit PNG must not be 8-bit upscaled (v * 257)"
        );
    }

    #[test]
    fn grey_png_is_one_channel_of_red() {
        let rgba = [
            7, 7, 7, 255, 128, 128, 128, 0, 250, 250, 250, 40, 0, 0, 0, 255,
        ];
        let png = encode_png_rgba8(2, 2, &rgba, PngChannels::Grey).unwrap();
        // IHDR colour type 0: greyscale, no alpha.
        assert_eq!(png[25], 0);
        let img = image::load_from_memory(&png).unwrap();
        assert_eq!(img.color(), image::ColorType::L8);
        assert_eq!(img.as_bytes(), &[7, 128, 250, 0]);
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
