//! Only bytes in the document or beside it may enter a renderer lease.
#[cfg(all(test, feature = "standalone-mbt"))]
#[path = "../../../../tear/tests/pbt_no_arbitrary_caps.rs"]
mod pbt_no_arbitrary_caps;
#[path = "texture_exr.rs"]
mod texture_exr;
use anyhow::{Context, Result, ensure};
use ba_data_abi::blend::Blend;
use ba_data_abi::scene_graph::{AssetIndex, H};
use image::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};
use std::{
    borrow::Cow,
    io::{Cursor, Read},
    path::{Component, Path},
};

fn encode_png(pixels: &[u8], width: u32, height: u32, color: ExtendedColorType) -> Result<Vec<u8>> {
    let mut png = Vec::new();
    PngEncoder::new(&mut png).write_image(pixels, width, height, color)?;
    Ok(png)
}

fn tga_to_png(bytes: &[u8]) -> Result<Vec<u8>> {
    ensure!(bytes.len() >= 18, "short TGA header");
    let id_len = usize::from(bytes[0]);
    let cmap_type = bytes[1];
    let image_type = bytes[2];
    let cmap_len = usize::from(u16::from_le_bytes([bytes[5], bytes[6]]));
    let cmap_depth = usize::from(bytes[7]);
    let width = usize::from(u16::from_le_bytes([bytes[12], bytes[13]]));
    let height = usize::from(u16::from_le_bytes([bytes[14], bytes[15]]));
    let depth = usize::from(bytes[16]);
    let descriptor = bytes[17];
    ensure!(
        width > 0 && height > 0 && matches!(depth, 8 | 16 | 24 | 32),
        "invalid TGA geometry"
    );
    ensure!(cmap_type <= 1, "invalid TGA palette");
    let cmap_entry = cmap_depth.div_ceil(8);
    let cmap_bytes = cmap_len
        .checked_mul(cmap_entry)
        .context("TGA palette overflow")?;
    let header = 18usize
        .checked_add(id_len)
        .and_then(|n| n.checked_add(cmap_bytes))
        .context("TGA header overflow")?;
    ensure!(header <= bytes.len(), "truncated TGA header");
    let mut data = &bytes[header..];
    let pixel_bytes = depth / 8;
    let count = width.checked_mul(height).context("TGA size overflow")?;
    let rle = matches!(image_type, 9..=11);
    let color = matches!(image_type, 1 | 2 | 9 | 10);
    let gray = matches!(image_type, 3 | 11);
    ensure!(
        (color && matches!(image_type, 1 | 9) && cmap_type == 1
            || color && matches!(image_type, 2 | 10) && cmap_type == 0 && depth >= 16
            || gray && matches!(image_type, 3 | 11) && cmap_type == 0 && depth == 8),
        "unsupported TGA type"
    );
    let mut raw = Vec::with_capacity(count.checked_mul(4).context("TGA size overflow")?);
    let decode_pixel = |p: &[u8]| -> Result<[u8; 4]> {
        if gray {
            return Ok([p[0], p[0], p[0], 255]);
        }
        if matches!(image_type, 1 | 9) {
            let index = usize::from(p[0]);
            ensure!(index < cmap_len, "TGA palette index");
            let start = 18 + id_len + index * cmap_entry;
            let c = &bytes[start..start + cmap_entry];
            return Ok(match cmap_entry {
                3 => [c[2], c[1], c[0], 255],
                4 => [c[2], c[1], c[0], c[3]],
                _ => return Err(anyhow::anyhow!("unsupported TGA palette depth")),
            });
        }
        Ok(match depth {
            16 => {
                let v = u16::from_le_bytes([p[0], p[1]]);
                let r = (v >> 10) & 31;
                let g = (v >> 5) & 31;
                let b = v & 31;
                [
                    ((r * 255 + 15) / 31) as u8,
                    ((g * 255 + 15) / 31) as u8,
                    ((b * 255 + 15) / 31) as u8,
                    255,
                ]
            }
            24 => [p[2], p[1], p[0], 255],
            _ => [p[2], p[1], p[0], p[3]],
        })
    };
    if rle {
        while raw.len() / 4 < count {
            let packet = *data.first().context("truncated TGA RLE")?;
            data = &data[1..];
            let n = usize::from(packet & 0x7f) + 1;
            ensure!(raw.len() / 4 + n <= count, "TGA RLE overflow");
            if packet & 0x80 != 0 {
                ensure!(data.len() >= pixel_bytes, "truncated TGA pixel");
                let px = decode_pixel(&data[..pixel_bytes])?;
                data = &data[pixel_bytes..];
                for _ in 0..n {
                    raw.extend_from_slice(&px);
                }
            } else {
                let need = n.checked_mul(pixel_bytes).context("TGA size overflow")?;
                ensure!(data.len() >= need, "truncated TGA pixels");
                for chunk in data[..need].chunks_exact(pixel_bytes) {
                    raw.extend_from_slice(&decode_pixel(chunk)?);
                }
                data = &data[need..];
            }
        }
    } else {
        let need = count
            .checked_mul(pixel_bytes)
            .context("TGA size overflow")?;
        ensure!(data.len() >= need, "truncated TGA pixels");
        for chunk in data[..need].chunks_exact(pixel_bytes) {
            raw.extend_from_slice(&decode_pixel(chunk)?);
        }
    }
    let top = descriptor & 0x20 != 0;
    let right = descriptor & 0x10 != 0;
    let row = width * 4;
    let mut pixels = vec![0u8; raw.len()];
    for y in 0..height {
        let src_y = if top { y } else { height - 1 - y };
        let src = &raw[src_y * row..(src_y + 1) * row];
        let dst = &mut pixels[y * row..(y + 1) * row];
        if right {
            for x in 0..width {
                dst[x * 4..x * 4 + 4].copy_from_slice(&src[(width - 1 - x) * 4..(width - x) * 4]);
            }
        } else {
            dst.copy_from_slice(src);
        }
    }
    encode_png(
        &pixels,
        u32::try_from(width)?,
        u32::try_from(height)?,
        ExtendedColorType::Rgba8,
    )
}

/// Preserve the encoded bytes. Transcoding a JPEG to PNG on every
/// import duplicated the worker's decode and inflated large leases.
fn normalized<'a>(bytes: Cow<'a, [u8]>) -> Result<Cow<'a, [u8]>> {
    ensure!(!bytes.is_empty(), "empty image");
    if bytes.len() >= 33
        && (bytes.starts_with(b"\x89PNG\r\n\x1a\n") || bytes.starts_with(b"#?RADIANCE\n"))
    {
        return Ok(bytes);
    }
    if bytes.len() >= 29 && bytes.starts_with(b"#?RGBE\n") {
        let mut out = Vec::with_capacity(bytes.len() + 4);
        out.extend_from_slice(b"#?RADIANCE\n");
        out.extend_from_slice(&bytes[b"#?RGBE\n".len()..]);
        return Ok(Cow::Owned(out));
    }
    if bytes.starts_with(&[0x76, 0x2f, 0x31, 1]) {
        ensure!(
            texture_exr::layout(&bytes).is_some(),
            "unsupported EXR texture layout"
        );
        return Ok(bytes);
    }
    if bytes.len() >= 3 && bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        let mut reader =
            image::ImageReader::with_format(Cursor::new(bytes.as_ref()), image::ImageFormat::Jpeg);
        reader.limits(image::Limits::no_limits());
        let (width, height) = reader.into_dimensions()?;
        ensure!(width > 0 && height > 0, "unsupported image dimensions");
        return Ok(bytes);
    }
    if let Ok(fmt) = image::guess_format(bytes.as_ref())
        && matches!(
            fmt,
            image::ImageFormat::Tiff | image::ImageFormat::Bmp | image::ImageFormat::WebP
        )
    {
        let mut reader = image::ImageReader::with_format(Cursor::new(bytes.as_ref()), fmt);
        reader.limits(image::Limits::no_limits());
        let decoded = reader.decode()?;
        let (w, h) = (decoded.width(), decoded.height());
        ensure!(w > 0 && h > 0, "unsupported image dimensions");
        let rgba = decoded.to_rgba8();
        return Ok(Cow::Owned(encode_png(
            rgba.as_raw(),
            w,
            h,
            ExtendedColorType::Rgba8,
        )?));
    }
    if let Ok(png) = tga_to_png(bytes.as_ref()) {
        return Ok(Cow::Owned(png));
    }
    Err(anyhow::anyhow!(
        "expected packed or relative PNG, Radiance, EXR, JPEG, TIFF, BMP, WebP or TGA image"
    ))
}

fn relative(base: &Path, name: &str, bound: Option<&Path>) -> Result<Vec<u8>> {
    // Blender normalizes both separators on every platform.
    let path = name.replace('\\', "/");
    let blender_relative = path.starts_with("//");
    let relative = Path::new(path.strip_prefix("//").unwrap_or(&path));
    let absolute = !blender_relative && relative.is_absolute();
    ensure!(
        absolute
            || relative.components().all(|c| matches!(
                c,
                Component::Normal(_) | Component::CurDir | Component::ParentDir
            )),
        "expected a document-relative image path"
    );
    let base = base.canonicalize()?;
    let root = bound.unwrap_or(&base);
    let joined = if absolute {
        relative.to_path_buf()
    } else {
        base.join(relative)
    };
    let path = joined.canonicalize()?;
    ensure!(
        path.starts_with(root) && path.is_file(),
        "image outside document"
    );
    let mut bytes = Vec::new();
    std::fs::File::open(path)?.read_to_end(&mut bytes)?;
    Ok(bytes)
}

fn hsv_to_rgb(h: f32) -> [u8; 3] {
    let (s, v) = (0.9f32, 0.9f32);
    let clamp = |x: f32| x.clamp(0., 1.);
    let nr = clamp((h * 6. - 3.).abs() - 1.);
    let ng = clamp(2. - (h * 6. - 2.).abs());
    let nb = clamp(2. - (h * 6. - 4.).abs());
    let r = ((nr - 1.) * s + 1.) * v;
    let g = ((ng - 1.) * s + 1.) * v;
    let b = ((nb - 1.) * s + 1.) * v;
    [(r * 255.) as u8, (g * 255.) as u8, (b * 255.) as u8]
}

fn generated_grid(width: usize, height: usize) -> Vec<u8> {
    let mut pixels = vec![0u8; width * height * 4];
    for y in 0..height {
        let hoffs = 0.125 * (y as f32 / 32.).floor();
        for x in 0..width {
            let light = ((x / 32) + (y / 32)) % 2 == 0;
            let c = if light { 150 } else { 64 };
            let at = (y * width + x) * 4;
            pixels[at..at + 4].copy_from_slice(&[c, c, c, 255]);
            let test_x = ((x % 32) as i32 - 16).abs();
            let test_y = ((y % 32) as i32 - 16).abs();
            if test_x < 4 && test_y < 4 && (test_x < 1 || test_y < 1) {
                let h = (0.125 * (x as f32 / 32.).floor() - hoffs).abs() % 1.;
                let [r, g, b] = hsv_to_rgb(h);
                pixels[at..at + 4].copy_from_slice(&[r, g, b, 255]);
            }
        }
    }
    pixels
}

fn generated_color_grid(width: usize, height: usize) -> Vec<u8> {
    let mut pixels = vec![0u8; width * height * 4];
    let tile = 32usize;
    let block = 128usize;
    for y in 0..height {
        for x in 0..width {
            let bx = x / block;
            let by = y / block;
            let h = (((bx * 3 + by * 5) % 12) as f32) / 12.0;
            let [br, bg, bb] = hsv_to_rgb(h);
            let checker = ((x / tile) + (y / tile)).is_multiple_of(2);
            let sub = ((x / 8) + (y / 8)).is_multiple_of(2);
            let scale = match (checker, sub) {
                (true, true) => 0.85_f32,
                (true, false) => 0.72,
                (false, true) => 0.55,
                (false, false) => 0.42,
            };
            let is_line = x.is_multiple_of(tile) || y.is_multiple_of(tile);
            let rgb = if is_line {
                [220, 220, 220]
            } else {
                [
                    (f32::from(br) * scale) as u8,
                    (f32::from(bg) * scale) as u8,
                    (f32::from(bb) * scale) as u8,
                ]
            };
            let at = (y * width + x) * 4;
            pixels[at..at + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
        }
    }
    pixels
}

fn generated(blend: &Blend<'_>, image: &ba_data_abi::blend::library::Image) -> Result<Vec<u8>> {
    let raw = blend.get(image.old).context("missing generated image")?;
    let width = raw.field("gen_x").map_or(0, |v| v.int(""));
    let height = raw.field("gen_y").map_or(0, |v| v.int(""));
    ensure!(width > 0 && height > 0, "invalid generated image size");
    let width = usize::try_from(width)?;
    let height = usize::try_from(height)?;
    let w32 = u32::try_from(width)?;
    let h32 = u32::try_from(height)?;
    match raw.field("gen_type").map_or(0, |v| v.int("")) {
        0 => {
            let c = if raw.field("gen_color").is_some() {
                raw.floats::<4>("gen_color")
            } else {
                [0.0, 0.0, 0.0, 1.0]
            };
            let px = c.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8);
            let mut pixels = Vec::with_capacity(width * height * 4);
            for _ in 0..width * height {
                pixels.extend_from_slice(&px);
            }
            encode_png(&pixels, w32, h32, ExtendedColorType::Rgba8)
        }
        1 => {
            let pixels = generated_grid(width, height);
            encode_png(&pixels, w32, h32, ExtendedColorType::Rgba8)
        }
        2 => {
            let pixels = generated_color_grid(width, height);
            encode_png(&pixels, w32, h32, ExtendedColorType::Rgba8)
        }
        _ => Err(anyhow::anyhow!("unsupported generated image type")),
    }
}

pub fn missing(assets: &mut AssetIndex) -> Result<H> {
    let png = encode_png(&[255, 0, 255], 1, 1, ExtendedColorType::Rgb8)?;
    Ok(assets.intern_encoded(vec![Cow::Owned(png)])?)
}

/// A single content-addressed asset carries the tile list and encoded pixels.
/// No filename or directory from the document crosses the renderer boundary.
fn tiled<'a>(
    blend: &'a Blend<'_>,
    base: &Path,
    image: &ba_data_abi::blend::library::Image,
) -> Result<Vec<Cow<'a, [u8]>>> {
    let raw = blend.get(image.old).context("missing tiled image")?;
    let tiles: Vec<_> = raw.list("tiles").map(|v| v.int("tile_number")).collect();
    tile_parts(tiles, |tile| {
        let packed = image
            .packed_files
            .iter()
            .find(|p| p.view == 0 && i64::from(p.tile_number) == tile);
        let bytes = if let Some(p) = packed {
            Cow::Borrowed(p.bytes(blend).context("invalid packed tile")?)
        } else {
            ensure!(
                image.path.contains("<UDIM>") || image.path.contains("<UVTILE>"),
                "missing UDIM token"
            );
            let uv = format!("u{}_v{}", (tile - 1001) % 10 + 1, (tile - 1001) / 10 + 1);
            let name = image
                .path
                .replace("<UDIM>", &tile.to_string())
                .replace("<UVTILE>", &uv);
            Cow::Owned(relative(base, &name, blend.root_bound())?)
        };
        Ok(bytes)
    })
}

fn tile_parts<'a>(
    mut tiles: Vec<i64>,
    mut resolve: impl FnMut(i64) -> Result<Cow<'a, [u8]>>,
) -> Result<Vec<Cow<'a, [u8]>>> {
    ensure!(!tiles.is_empty(), "unsupported tile count");
    tiles.sort_unstable();
    ensure!(!tiles.windows(2).any(|t| t[0] == t[1]), "duplicate tile");
    let mut data = b"BAUDIM01".to_vec();
    data.extend_from_slice(&u32::try_from(tiles.len())?.to_le_bytes());
    let mut len = data.len();
    let mut parts = vec![Cow::Owned(data)];
    let mut extension: Option<&str> = None;
    for tile in tiles {
        ensure!(
            (1001..=i64::from(i32::MAX)).contains(&tile),
            "invalid UDIM number"
        );
        let bytes = resolve(tile)?;
        let bytes = normalized(bytes)?;
        let kind = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            "png"
        } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
            "jpg"
        } else if bytes.starts_with(&[0x76, 0x2f, 0x31, 1]) {
            "exr"
        } else {
            ensure!(
                bytes.starts_with(b"#?RADIANCE\n"),
                "unsupported UDIM tile format"
            );
            "hdr"
        };
        if let Some(previous) = extension {
            ensure!(kind == previous, "mixed UDIM tile formats");
        } else {
            extension = Some(kind);
        }
        len = len
            .checked_add(8)
            .and_then(|n| n.checked_add(bytes.len()))
            .context("UDIM length overflow")?;
        let mut header = Vec::with_capacity(8);
        header.extend_from_slice(&(tile as u32).to_le_bytes());
        header.extend_from_slice(&u32::try_from(bytes.len())?.to_le_bytes());
        parts.push(Cow::Owned(header));
        parts.push(bytes);
    }
    Ok(parts)
}

#[cfg(test)]
pub(super) fn tile_set<'a>(
    tiles: Vec<i64>,
    resolve: impl FnMut(i64) -> Result<Cow<'a, [u8]>>,
) -> Result<Vec<u8>> {
    Ok(tile_parts(tiles, resolve)?.concat())
}
/// The compact graph distinguishes straight and premultiplied alpha.
/// Channel-packed and ignored alpha require a different image loader mode.
fn tag_alpha(parts: &mut Vec<Cow<'_, [u8]>>, alpha: i64) -> Result<()> {
    if !matches!(alpha, 2 | 3) || parts[0].starts_with(&[0xff, 0xd8, 0xff]) {
        return Ok(());
    }
    parts
        .iter()
        .try_fold(12usize, |len, p| len.checked_add(p.len()))
        .context("image length overflow")?;
    let mut tag = b"BAALPH01".to_vec();
    tag.extend_from_slice(&(alpha as u32).to_le_bytes());
    parts.insert(0, Cow::Owned(tag));
    Ok(())
}

#[cfg(test)]
pub(super) fn with_alpha(bytes: Cow<'_, [u8]>, alpha: i64) -> Result<Cow<'_, [u8]>> {
    let mut parts = vec![bytes];
    tag_alpha(&mut parts, alpha)?;
    Ok(if parts.len() == 1 {
        parts.pop().unwrap()
    } else {
        Cow::Owned(parts.concat())
    })
}

/// Resolve a packed or document-relative image into a BSG1 asset.
pub fn texture(blend: &Blend<'_>, base: &Path, old: u64, assets: &mut AssetIndex) -> Result<H> {
    let image = blend
        .images()
        .find(|img| img.old == old)
        .context("missing image ID")?;
    let mut parts = if image.source == 6 {
        tiled(blend, base, &image)?
    } else if image.source == 4 {
        vec![Cow::Owned(generated(blend, &image)?)]
    } else if let Some(packed) = image.packed_bytes(blend) {
        vec![normalized(Cow::Borrowed(packed))?]
    } else {
        vec![normalized(Cow::Owned(relative(
            base,
            &image.path,
            blend.root_bound(),
        )?))?]
    };
    let alpha = blend.get(old).map_or(0, |v| v.int("alpha_mode"));
    tag_alpha(&mut parts, alpha)?;
    Ok(assets.intern_encoded(parts)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jpeg_keeps_original_bytes_in_renderer_lease() -> Result<()> {
        let mut jpeg = Vec::new();
        let pixels = [255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255];
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 100).write_image(
            &pixels,
            2,
            2,
            ExtendedColorType::Rgb8,
        )?;
        let asset = normalized(Cow::Borrowed(&jpeg))?;
        assert!(matches!(asset, Cow::Borrowed(_)));
        assert_eq!(asset.as_ref(), jpeg.as_slice());
        Ok(())
    }

    #[test]
    fn png_and_invalid_assets_are_not_reencoded() -> Result<()> {
        let mut png = Vec::new();
        PngEncoder::new(&mut png).write_image(
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            2,
            2,
            ExtendedColorType::Rgb8,
        )?;
        let asset = normalized(Cow::Borrowed(&png))?;
        assert!(matches!(&asset, Cow::Borrowed(_)));
        assert_eq!(asset.as_ref(), png.as_slice());
        assert!(normalized(Cow::Borrowed(b"not an image")).is_err());
        assert!(normalized(Cow::Borrowed(&[0xff, 0xd8, 0xff, 0xe0])).is_err());
        Ok(())
    }
}
