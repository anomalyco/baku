//! Only bytes in the document or beside it may enter a renderer lease.
use anyhow::{Context, Result, ensure};
use ba_blend::Blend;
use ba_scene_graph::{AssetIndex, H, wire};
use image::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};
use std::{
    borrow::Cow,
    io::{Cursor, Read},
    path::{Component, Path},
};

const MAX_IMAGE: usize = 64 << 20;
const MAX_IMAGE_DIMENSION: u32 = 8192;
const MAX_IMAGE_ALLOC: u64 = 256 << 20;

/// Renderer leases only carry PNG or Radiance bytes. Decode JPEG inputs to
/// PNG so packed and document-relative JPEG textures resolve like Blender.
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
    ensure!(
        bytes.len() >= 3 && bytes.starts_with(&[0xff, 0xd8, 0xff]),
        "expected packed or relative PNG, Radiance or JPEG image"
    );
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_DIMENSION);
    limits.max_image_height = Some(MAX_IMAGE_DIMENSION);
    limits.max_alloc = Some(MAX_IMAGE_ALLOC);
    let mut reader =
        image::ImageReader::with_format(Cursor::new(bytes.as_ref()), image::ImageFormat::Jpeg);
    reader.limits(limits);
    let decoded = reader.decode()?;
    let (width, height) = (decoded.width(), decoded.height());
    ensure!(
        width > 0 && height > 0 && width <= MAX_IMAGE_DIMENSION && height <= MAX_IMAGE_DIMENSION,
        "unsupported image dimensions"
    );
    let rgb = decoded.to_rgb8();
    let mut png = Vec::new();
    PngEncoder::new(&mut png).write_image(rgb.as_raw(), width, height, ExtendedColorType::Rgb8)?;
    ensure!(
        (33..=MAX_IMAGE).contains(&png.len()),
        "expected an encoded PNG no larger than 64 MiB"
    );
    Ok(Cow::Owned(png))
}

/// Resolve a packed or document-relative image into a BSG1 asset.
pub fn texture(blend: &Blend<'_>, base: &Path, old: u64, assets: &mut AssetIndex) -> Result<H> {
    let image = blend
        .images()
        .find(|img| img.old == old)
        .context("missing image ID")?;
    let raw = if let Some(packed) = image.packed_bytes(blend) {
        Cow::Borrowed(packed)
    } else {
        let relative = Path::new(image.path.strip_prefix("//").unwrap_or(&image.path));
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
        Cow::Owned(bytes)
    };
    let bytes = normalized(raw)?;
    let hash = wire::slab_hash(13, 1, 1, bytes.len() as u64, &bytes);
    let id = hash[..16].try_into().unwrap();
    assets.0.entry(id).or_insert_with(|| bytes.into_owned());
    Ok(hash)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jpeg_is_transcoded_to_renderer_png_asset() -> Result<()> {
        let mut jpeg = Vec::new();
        let pixels = [255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255];
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 100).write_image(
            &pixels,
            2,
            2,
            ExtendedColorType::Rgb8,
        )?;
        let asset = normalized(Cow::Borrowed(&jpeg))?;
        assert!(asset.starts_with(b"\x89PNG\r\n\x1a\n"));
        let decoded = image::load_from_memory(&asset)?.to_rgb8();
        assert_eq!(decoded.dimensions(), (2, 2));
        assert_eq!(decoded, image::load_from_memory(&jpeg)?.to_rgb8());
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
