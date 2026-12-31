//! Local, CPU-only swatch rectification, illumination separation and UV baking.
//! RGB inputs and albedo are sRGB; masks, tangent normals and scalars are data.
mod bake;
mod bvh;
mod color;
mod extract;
mod lighting;
mod mesh;
mod pyramid;

pub use bake::{Camera, Photo, Projection, project, project_pixels, project_with};
pub use bvh::Bvh;
pub use extract::{
    ExtractMetrics, Homography, PeriodHint, Region, TileMetrics, extract, extract_pixels,
    extract_region, tile, tile_with, validate_period,
};
pub use lighting::{Lighting, delight};
pub use mesh::Mesh;
pub use pyramid::inpaint;

use anyhow::{Result, ensure};
use image::{DynamicImage, GrayImage, ImageDecoder, ImageReader, RgbaImage, metadata::Orientation};
use rayon::prelude::*;
use std::{
    io::{BufRead, Cursor, Seek},
    path::Path,
};

/// Decoded RGBA8 image with its EXIF orientation already applied.
pub struct Decoded {
    pub image: RgbaImage,
    pub exif_orientation: u8,
}

fn read_orientation<D: ImageDecoder>(decoder: &mut D) -> Orientation {
    let orient = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    if orient != Orientation::NoTransforms {
        return orient;
    }
    // Some WebP/PNG encoders include a leading "Exif\0\0" header inside the raw
    // EXIF chunk, which `Orientation::from_exif_chunk` expects stripped.
    if let Ok(Some(raw)) = decoder.exif_metadata()
        && let Some(stripped) = raw.strip_prefix(b"Exif\0\0")
        && let Some(parsed) = Orientation::from_exif_chunk(stripped)
    {
        return parsed;
    }
    Orientation::NoTransforms
}

fn decode_dynamic<R: BufRead + Seek>(reader: ImageReader<R>) -> Result<(DynamicImage, u8)> {
    let mut decoder = reader.with_guessed_format()?.into_decoder()?;
    let (w, h) = decoder.dimensions();
    let bytes = u64::from(w)
        .checked_mul(u64::from(h))
        .and_then(|pixels| pixels.checked_mul(4));
    ensure!(
        w > 0 && h > 0 && bytes.is_some_and(|b| b <= isize::MAX as u64),
        "invalid image dimensions"
    );
    let orientation = read_orientation(&mut decoder);
    let mut img = DynamicImage::from_decoder(decoder)?;
    img.apply_orientation(orientation);
    Ok((img, orientation.to_exif()))
}

pub fn load_oriented(path: &Path) -> Result<Decoded> {
    let (img, exif_orientation) = decode_dynamic(ImageReader::open(path)?)?;
    Ok(Decoded {
        image: img.into_rgba8(),
        exif_orientation,
    })
}

pub fn load(path: &Path) -> Result<RgbaImage> {
    Ok(load_oriented(path)?.image)
}

/// All referenced files (including OBJ libraries and view masks) go through
/// the caller's reader. Never reopen a validated manifest by name.
pub type Reader<'a> = dyn Fn(&Path) -> Result<Vec<u8>> + 'a;

pub(super) fn dimensions(bytes: &[u8]) -> Result<(u32, u32)> {
    let mut decoder = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()?
        .into_decoder()?;
    let (w, h) = decoder.dimensions();
    let bytes = u64::from(w)
        .checked_mul(u64::from(h))
        .and_then(|pixels| pixels.checked_mul(4));
    ensure!(
        w > 0 && h > 0 && bytes.is_some_and(|b| b <= isize::MAX as u64),
        "invalid image dimensions"
    );
    let orientation = read_orientation(&mut decoder);
    Ok(if matches!(orientation.to_exif(), 5..=8) {
        (h, w)
    } else {
        (w, h)
    })
}

pub fn decode_oriented(bytes: &[u8]) -> Result<Decoded> {
    let (img, exif_orientation) = decode_dynamic(ImageReader::new(Cursor::new(bytes)))?;
    Ok(Decoded {
        image: img.into_rgba8(),
        exif_orientation,
    })
}

pub fn decode(bytes: &[u8]) -> Result<RgbaImage> {
    Ok(decode_oriented(bytes)?.image)
}

pub(super) fn decode_luma(bytes: &[u8], expected: (u32, u32)) -> Result<GrayImage> {
    ensure!(dimensions(bytes)? == expected, "mask dimensions must match");
    let (img, _) = decode_dynamic(ImageReader::new(Cursor::new(bytes)))?;
    Ok(img.into_luma8())
}

/// Alpha-weighted mean sRGB albedo in 0..=1 over visible pixels (alpha > 0).
pub fn mean_srgb(image: &RgbaImage) -> [f64; 3] {
    let mut sum = [0.0_f64; 3];
    let mut weight = 0.0_f64;
    for p in image.pixels() {
        if p[3] > 0 {
            let a = f64::from(p[3]);
            sum[0] += f64::from(p[0]) * a;
            sum[1] += f64::from(p[1]) * a;
            sum[2] += f64::from(p[2]) * a;
            weight += a;
        }
    }
    if weight == 0.0 {
        return [0.0; 3];
    }
    let inv = 1.0 / (weight * 255.0);
    [sum[0] * inv, sum[1] * inv, sum[2] * inv]
}

fn write(
    dest: impl std::io::Write,
    w: u32,
    h: u32,
    color: png::ColorType,
    bytes: &[u8],
) -> Result<()> {
    let mut encoder = png::Encoder::new(dest, w, h);
    encoder.set_color(color);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_filter(png::Filter::Sub);
    encoder.set_deflate_compression(png::DeflateCompression::Level(
        flate2::Compression::fast().level() as u8,
    ));
    let mut writer = encoder.write_header()?;
    writer.write_image_data(bytes)?;
    writer.finish()?;
    Ok(())
}

/// Encode in parallel without touching the filesystem, for journalled command writes.
pub fn png_maps(
    image: &RgbaImage,
    coverage: Option<&image::GrayImage>,
    pbr: bool,
    periodic: bool,
) -> Result<Vec<(&'static str, Vec<u8>)>> {
    encode_maps(image, coverage, pbr, periodic, |name, color, data| {
        let mut bytes = Vec::new();
        write(&mut bytes, image.width(), image.height(), color, data)?;
        Ok((name, bytes))
    })
}

fn encode_maps<T: Send>(
    image: &RgbaImage,
    coverage: Option<&image::GrayImage>,
    pbr: bool,
    periodic: bool,
    emit: impl Fn(&'static str, png::ColorType, &[u8]) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let (w, h) = image.dimensions();
    ensure!(w > 0 && h > 0, "empty image");
    let maps = pbr.then(|| lighting::detail(image, periodic));
    use png::ColorType::{Grayscale, Rgb, Rgba};
    let n = w as usize * h as usize;
    let mut outputs = vec![("albedo.png", Rgba, &image.as_raw()[..4 * n])];
    if let Some(c) = coverage {
        ensure!(c.dimensions() == (w, h), "coverage size mismatch");
        outputs.push(("coverage.png", Grayscale, &c.as_raw()[..n]));
    }
    if let Some(m) = &maps {
        outputs.extend([
            ("normal.png", Rgb, m.normal.as_slice()),
            ("height.png", Grayscale, m.height.as_slice()),
            ("roughness.png", Grayscale, m.roughness.as_slice()),
            ("cavity.png", Grayscale, m.cavity.as_slice()),
        ]);
    }
    outputs
        .par_iter()
        .map(|&(name, c, bytes)| emit(name, c, bytes))
        .collect()
}

#[cfg(test)]
mod tests;
