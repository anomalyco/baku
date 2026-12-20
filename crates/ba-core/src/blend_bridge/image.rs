//! Only bytes in the document or beside it may enter a renderer lease.
#[path = "texture_exr.rs"]
mod texture_exr;
use anyhow::{Context, Result, ensure};
use ba_blend::Blend;
use ba_scene_graph::{AssetIndex, H};
#[cfg(test)]
use image::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};
use std::{
    borrow::Cow,
    io::{Cursor, Read},
    path::{Component, Path},
};

const MAX_IMAGE: usize = 64 << 20;
const MAX_IMAGE_DIMENSION: u32 = 8192;
const MAX_IMAGE_ALLOC: u64 = 256 << 20;

/// Preserve the encoded bytes. Transcoding a JPEG to PNG on every
/// import duplicated the worker's decode and inflated large leases.
fn normalized<'a>(bytes: Cow<'a, [u8]>) -> Result<Cow<'a, [u8]>> {
    ensure!(
        !bytes.is_empty() && bytes.len() <= MAX_IMAGE,
        "expected an image no larger than 64 MiB"
    );
    if (33..=MAX_IMAGE).contains(&bytes.len())
        && (bytes.starts_with(b"\x89PNG\r\n\x1a\n") || bytes.starts_with(b"#?RADIANCE\n"))
    {
        return Ok(bytes);
    }
    if bytes.starts_with(&[0x76, 0x2f, 0x31, 1]) {
        ensure!(
            texture_exr::layout(&bytes).is_some(),
            "unsupported EXR texture layout"
        );
        return Ok(bytes);
    }
    ensure!(
        bytes.len() >= 3 && bytes.starts_with(&[0xff, 0xd8, 0xff]),
        "expected packed or relative PNG, Radiance, EXR or JPEG image"
    );
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_DIMENSION);
    limits.max_image_height = Some(MAX_IMAGE_DIMENSION);
    limits.max_alloc = Some(MAX_IMAGE_ALLOC);
    let mut reader =
        image::ImageReader::with_format(Cursor::new(bytes.as_ref()), image::ImageFormat::Jpeg);
    reader.limits(limits);
    let (width, height) = reader.into_dimensions()?;
    ensure!(
        width > 0 && height > 0 && width <= MAX_IMAGE_DIMENSION && height <= MAX_IMAGE_DIMENSION,
        "unsupported image dimensions"
    );
    Ok(bytes)
}

fn relative(base: &Path, name: &str) -> Result<Vec<u8>> {
    let relative = Path::new(name.strip_prefix("//").unwrap_or(name));
    ensure!(
        relative
            .components()
            .all(|c| matches!(c, Component::Normal(_) | Component::CurDir)),
        "expected a document-relative image path"
    );
    let root = base.canonicalize()?;
    let path = root.join(relative).canonicalize()?;
    ensure!(
        path.starts_with(root) && path.is_file(),
        "image outside document"
    );
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take((MAX_IMAGE + 1) as u64)
        .read_to_end(&mut bytes)?;
    Ok(bytes)
}

/// A single content-addressed asset carries the tile list and encoded pixels.
/// No filename or directory from the document crosses the renderer boundary.
fn tiled<'a>(
    blend: &'a Blend<'_>,
    base: &Path,
    image: &ba_blend::library::Image,
) -> Result<Vec<Cow<'a, [u8]>>> {
    let raw = blend.get(image.old).context("missing tiled image")?;
    let tiles: Vec<_> = raw
        .list("tiles")
        .take(129)
        .map(|v| v.int("tile_number"))
        .collect();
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
            Cow::Owned(relative(base, &name)?)
        };
        Ok(bytes)
    })
}

fn tile_parts<'a>(
    mut tiles: Vec<i64>,
    mut resolve: impl FnMut(i64) -> Result<Cow<'a, [u8]>>,
) -> Result<Vec<Cow<'a, [u8]>>> {
    ensure!((1..=128).contains(&tiles.len()), "unsupported tile count");
    tiles.sort_unstable();
    ensure!(!tiles.windows(2).any(|t| t[0] == t[1]), "duplicate tile");
    let mut data = b"BAUDIM01".to_vec();
    data.extend_from_slice(&(tiles.len() as u32).to_le_bytes());
    let mut len = data.len();
    let mut parts = vec![Cow::Owned(data)];
    let mut extension: Option<&str> = None;
    for tile in tiles {
        ensure!((1001..=2000).contains(&tile), "invalid UDIM number");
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
        ensure!(len + 8 + bytes.len() <= MAX_IMAGE, "UDIM asset too large");
        len += 8 + bytes.len();
        let mut header = Vec::with_capacity(8);
        header.extend_from_slice(&(tile as u32).to_le_bytes());
        header.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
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
    ensure!(
        parts.iter().map(|p| p.len()).sum::<usize>() <= MAX_IMAGE - 12,
        "image too large"
    );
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
    } else if let Some(packed) = image.packed_bytes(blend) {
        vec![normalized(Cow::Borrowed(packed))?]
    } else {
        vec![normalized(Cow::Owned(relative(base, &image.path)?))?]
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
