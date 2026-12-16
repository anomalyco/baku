//! Local, CPU-only swatch rectification, illumination separation and UV baking.
//! RGB inputs and albedo are sRGB; masks, tangent normals and scalars are data.
mod bake;
mod bvh;
mod extract;
mod lighting;
mod mesh;
mod pyramid;

pub use bake::{Camera, Projection, project, project_with};
pub use bvh::Bvh;
pub use extract::{Homography, extract, tile};
pub use lighting::{Lighting, delight};
pub use mesh::Mesh;
pub use pyramid::inpaint;

use anyhow::{Result, ensure};
use image::RgbaImage;
use rayon::prelude::*;
use std::io::BufWriter;
use std::path::Path;

pub fn load(path: &Path) -> Result<RgbaImage> {
    let (w, h) = image::image_dimensions(path)?;
    ensure!(
        w > 0 && h > 0 && u64::from(w) * u64::from(h) <= 67_108_864,
        "expected 1..64 Mi pixels"
    );
    Ok(image::open(path)?.into_rgba8())
}

/// All referenced files (including OBJ libraries and view masks) go through
/// the caller's reader. Never reopen a validated manifest by name.
pub type Reader<'a> = dyn Fn(&Path) -> Result<Vec<u8>> + 'a;

pub fn decode(bytes: &[u8]) -> Result<RgbaImage> {
    let reader = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format()?;
    let (w, h) = reader.into_dimensions()?;
    ensure!(
        w > 0 && h > 0 && u64::from(w) * u64::from(h) <= 67_108_864,
        "expected 1..64 Mi pixels"
    );
    Ok(image::load_from_memory(bytes)?.into_rgba8())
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

/// Write the pack, returning the names of exactly the maps generated this run.
pub fn save(
    dir: &Path,
    image: &RgbaImage,
    coverage: Option<&image::GrayImage>,
    pbr: bool,
    periodic: bool,
) -> Result<Vec<&'static str>> {
    std::fs::create_dir_all(dir)?;
    let (w, h) = image.dimensions();
    encode_maps(image, coverage, pbr, periodic, |name, color, data| {
        let dest = BufWriter::new(std::fs::File::create(dir.join(name))?);
        write(dest, w, h, color, data)?;
        Ok(name)
    })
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
    let mut outputs = vec![("albedo.png", Rgba, image.as_raw())];
    if let Some(c) = coverage {
        ensure!(c.dimensions() == (w, h), "coverage size mismatch");
        outputs.push(("coverage.png", Grayscale, c.as_raw()));
    }
    if let Some(m) = &maps {
        outputs.extend([
            ("normal.png", Rgb, &m.normal),
            ("height.png", Grayscale, &m.height),
            ("roughness.png", Grayscale, &m.roughness),
            ("cavity.png", Grayscale, &m.cavity),
        ]);
    }
    outputs
        .par_iter()
        .map(|&(name, c, bytes)| emit(name, c, bytes))
        .collect()
}
