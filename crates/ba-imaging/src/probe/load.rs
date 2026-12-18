//! Decode any supported still into RGB floats without changing its values.

use super::{decode, encode, finite};
use exr::prelude::{FlatSamples, ReadChannels, ReadLayers};
use image::{DynamicImage, ImageFormat, ImageReader};
use rayon::prelude::*;
use std::{io::Cursor, path::Path};

/// Upper bound on decoded pixels, as the display loader's.
const MAX_PIXELS: usize = 512 * 1024 * 1024 / 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    /// Encoded 0..1 values of an integer format (PNG, JPEG, WebP).
    Display,
    /// Unclamped scene-linear floats (EXR).
    Linear,
}

impl Space {
    pub fn name(self) -> &'static str {
        match self {
            Self::Display => "display",
            Self::Linear => "linear",
        }
    }
}

/// The space a measurement runs in. Auto keeps a single space and falls back
/// to display values for a mixed pair.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpaceChoice {
    #[default]
    Auto,
    Display,
    Linear,
}

impl std::str::FromStr for SpaceChoice {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "auto" => Ok(Self::Auto),
            "display" => Ok(Self::Display),
            "linear" => Ok(Self::Linear),
            _ => Err("space expects auto, display or linear".into()),
        }
    }
}

/// Top-down RGB floats. A grey source repeats its value; alpha stays separate.
#[derive(Clone, Debug)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    /// Channels the file stored: 1 grey, 2 grey+alpha, 3 RGB, 4 RGBA.
    pub channels: u8,
    pub space: Space,
    pub rgb: Vec<[f32; 3]>,
    pub alpha: Option<Vec<f32>>,
    /// Pixels with a NaN or infinite colour sample. They stay in `rgb`.
    pub nonfinite: u64,
}

impl Frame {
    pub fn new(width: u32, height: u32, space: Space, rgb: Vec<[f32; 3]>) -> Result<Self, String> {
        if width == 0 || height == 0 || rgb.len() != width as usize * height as usize {
            return Err(format!("{} pixels do not fill {width}x{height}", rgb.len()));
        }
        let nonfinite = rgb.iter().filter(|p| !finite(**p)).count() as u64;
        Ok(Self {
            width,
            height,
            channels: 3,
            space,
            rgb,
            alpha: None,
            nonfinite,
        })
    }

    pub fn len(&self) -> usize {
        self.rgb.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rgb.is_empty()
    }

    /// Convert in place. Linear to display clamps to 0..1 first.
    pub fn convert(&mut self, space: Space) {
        if self.space == space {
            return;
        }
        let f = if space == Space::Display {
            encode
        } else {
            decode
        };
        for p in &mut self.rgb {
            if finite(*p) {
                *p = p.map(f);
            }
        }
        self.space = space;
    }

    /// Bring a pair into one space under `choice`; returns that space.
    pub fn unify(a: &mut Self, b: &mut Self, choice: SpaceChoice) -> Space {
        let space = match choice {
            SpaceChoice::Display => Space::Display,
            SpaceChoice::Linear => Space::Linear,
            SpaceChoice::Auto if a.space == b.space => a.space,
            SpaceChoice::Auto => Space::Display,
        };
        a.convert(space);
        b.convert(space);
        space
    }
}

pub fn load(path: &Path) -> Result<Frame, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    load_bytes(path, &bytes)
}

pub fn load_bytes(path: &Path, bytes: &[u8]) -> Result<Frame, String> {
    let fail = |e: String| format!("{}: {e}", path.display());
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| fail(e.to_string()))?;
    if reader.format() == Some(ImageFormat::OpenExr) {
        return exr_frame(bytes).map_err(fail);
    }
    let image = reader.decode().map_err(|e| fail(e.to_string()))?;
    Ok(integer_frame(image))
}

fn integer_frame(image: DynamicImage) -> Frame {
    let (width, height) = (image.width(), image.height());
    let channels = image.color().channel_count();
    let n = width as usize * height as usize;
    let mut rgb = Vec::with_capacity(n);
    let mut alpha = None;
    // Tables keep the 8-bit paths to one load and one store per sample.
    let byte: [f32; 256] = std::array::from_fn(|i| i as f32 / 255.);
    let word = |v: u16| f32::from(v) / 65535.;
    match &image {
        DynamicImage::ImageLuma8(img) => rgb.extend(img.iter().map(|v| [byte[*v as usize]; 3])),
        DynamicImage::ImageLumaA8(img) => {
            let px = img.as_chunks::<2>().0;
            rgb.extend(px.iter().map(|p| [byte[p[0] as usize]; 3]));
            alpha = Some(px.iter().map(|p| byte[p[1] as usize]).collect());
        }
        DynamicImage::ImageRgb8(img) => rgb.extend(
            img.as_chunks::<3>()
                .0
                .iter()
                .map(|p| p.map(|v| byte[v as usize])),
        ),
        DynamicImage::ImageRgba8(img) => {
            let px = img.as_chunks::<4>().0;
            rgb.extend(px.iter().map(|p| {
                [
                    byte[p[0] as usize],
                    byte[p[1] as usize],
                    byte[p[2] as usize],
                ]
            }));
            alpha = Some(px.iter().map(|p| byte[p[3] as usize]).collect());
        }
        DynamicImage::ImageLuma16(img) => rgb.extend(img.iter().map(|v| [word(*v); 3])),
        DynamicImage::ImageLumaA16(img) => {
            let px = img.as_chunks::<2>().0;
            rgb.extend(px.iter().map(|p| [word(p[0]); 3]));
            alpha = Some(px.iter().map(|p| word(p[1])).collect());
        }
        DynamicImage::ImageRgb16(img) => {
            rgb.extend(img.as_chunks::<3>().0.iter().map(|p| p.map(word)))
        }
        DynamicImage::ImageRgba16(img) => {
            let px = img.as_chunks::<4>().0;
            rgb.extend(px.iter().map(|p| [word(p[0]), word(p[1]), word(p[2])]));
            alpha = Some(px.iter().map(|p| word(p[3])).collect());
        }
        other => {
            let img = other.to_rgba32f();
            let px = img.as_chunks::<4>().0;
            rgb.extend(px.iter().map(|p| [p[0], p[1], p[2]]));
            if other.color().has_alpha() {
                alpha = Some(px.iter().map(|p| p[3]).collect());
            }
        }
    }
    let nonfinite = rgb.iter().filter(|p| !finite(**p)).count() as u64;
    Frame {
        width,
        height,
        channels,
        space: Space::Display,
        rgb,
        alpha,
        nonfinite,
    }
}

/// One float plane per channel, in the file's channel order.
struct Planes {
    width: usize,
    height: usize,
    names: Vec<String>,
    planes: Vec<Vec<f32>>,
}

/// The common file: one flat scan-line layer. Its blocks are inflated on
/// all cores; anything else (tiles, several layers) reads through the crate's own path.
fn exr_scanlines(bytes: &[u8]) -> Result<Option<Planes>, String> {
    use exr::block::{UncompressedBlock, chunk::Chunk};
    use exr::meta::{BlockDescription, attribute::SampleType};
    let error = |e: exr::error::Error| e.to_string();
    let reader = exr::block::read(Cursor::new(bytes), false).map_err(error)?;
    let meta = reader.meta_data().clone();
    let [header] = &meta.headers[..] else {
        return Ok(None);
    };
    let channels = &header.channels.list;
    if header.deep
        || header.blocks != BlockDescription::ScanLines
        || channels.iter().any(|c| c.sampling != exr::math::Vec2(1, 1))
    {
        return Ok(None);
    }
    let (width, height) = (header.layer_size.width(), header.layer_size.height());
    let pixels = width.checked_mul(height);
    if pixels.is_none_or(|n| n == 0 || n > MAX_PIXELS) || channels.len() > 64 {
        return Err("EXR too large".into());
    }
    let chunks: Vec<Chunk> = reader
        .all_chunks(false)
        .map_err(error)?
        .collect::<Result<_, _>>()
        .map_err(error)?;
    let blocks: Vec<UncompressedBlock> = chunks
        .into_par_iter()
        .map(|chunk| UncompressedBlock::decompress_chunk(chunk, &meta, false))
        .collect::<Result<_, _>>()
        .map_err(error)?;
    let mut planes = vec![vec![0f32; width * height]; channels.len()];
    let truncated = || "EXR block does not hold its scan lines".to_string();
    for block in &blocks {
        let (x0, y0) = (
            block.index.pixel_position.x(),
            block.index.pixel_position.y(),
        );
        let (w, h) = (
            block.index.pixel_size.width(),
            block.index.pixel_size.height(),
        );
        if x0 + w > width || y0 + h > height {
            return Err(truncated());
        }
        let mut data = &block.data[..];
        for y in y0..y0 + h {
            for (channel, plane) in channels.iter().zip(&mut planes) {
                let out = &mut plane[y * width + x0..y * width + x0 + w];
                let size = match channel.sample_type {
                    SampleType::F16 => 2,
                    SampleType::F32 | SampleType::U32 => 4,
                };
                let (row, rest) = data.split_at_checked(size * w).ok_or_else(truncated)?;
                data = rest;
                match channel.sample_type {
                    SampleType::F16 => {
                        for (o, b) in out.iter_mut().zip(row.as_chunks::<2>().0) {
                            *o = exr::prelude::f16::from_ne_bytes(*b).to_f32();
                        }
                    }
                    SampleType::F32 => {
                        for (o, b) in out.iter_mut().zip(row.as_chunks::<4>().0) {
                            *o = f32::from_ne_bytes(*b);
                        }
                    }
                    SampleType::U32 => {
                        for (o, b) in out.iter_mut().zip(row.as_chunks::<4>().0) {
                            *o = u32::from_ne_bytes(*b) as f32;
                        }
                    }
                }
            }
        }
    }
    Ok(Some(Planes {
        width,
        height,
        names: channels
            .iter()
            .map(|c| c.name.to_string().to_ascii_uppercase())
            .collect(),
        planes,
    }))
}

fn exr_layers(bytes: &[u8]) -> Result<Planes, String> {
    let error = |e: exr::error::Error| e.to_string();
    // Bound the allocation from the header, before any pixel block is read.
    let meta = exr::meta::MetaData::read_from_buffered(Cursor::new(bytes), false).map_err(error)?;
    for header in &meta.headers {
        let size = header.layer_size;
        let pixels = size.width().checked_mul(size.height());
        if pixels.is_none_or(|n| n == 0 || n > MAX_PIXELS) || header.channels.list.len() > 64 {
            return Err("EXR too large".into());
        }
    }
    let image = exr::prelude::read()
        .no_deep_data()
        .largest_resolution_level()
        .all_channels()
        .first_valid_layer()
        .all_attributes()
        .from_buffered(Cursor::new(bytes))
        .map_err(error)?;
    let layer = image.layer_data;
    let (width, height) = (layer.size.width(), layer.size.height());
    let channels = layer.channel_data.list;
    if channels
        .iter()
        .any(|c| c.sample_data.len() != width * height || c.sampling != exr::math::Vec2(1, 1))
    {
        return Err("subsampled EXR channels are not supported".into());
    }
    Ok(Planes {
        width,
        height,
        names: channels
            .iter()
            .map(|c| c.name.to_string().to_ascii_uppercase())
            .collect(),
        planes: channels
            .into_iter()
            .map(|c| match c.sample_data {
                FlatSamples::F16(v) => v.par_iter().map(|s| s.to_f32()).collect(),
                FlatSamples::F32(v) => v,
                FlatSamples::U32(v) => v.par_iter().map(|s| *s as f32).collect(),
            })
            .collect(),
    })
}

fn exr_frame(bytes: &[u8]) -> Result<Frame, String> {
    let Planes {
        width,
        height,
        names,
        mut planes,
    } = match exr_scanlines(bytes)? {
        Some(planes) => planes,
        None => exr_layers(bytes)?,
    };
    let n = width * height;
    // One layer of a multilayer file: the first that holds R, G and B, else the first.
    let layer = |i: usize| names[i].rsplit_once('.').map_or("", |(layer, _)| layer);
    let role = |i: usize| names[i].rsplit('.').next().unwrap_or_default();
    let complete = |i: &usize| {
        ["R", "G", "B"]
            .iter()
            .all(|want| (0..names.len()).any(|j| layer(j) == layer(*i) && role(j) == *want))
    };
    let chosen = layer((0..names.len()).find(complete).unwrap_or(0));
    let find = |want: &str| (0..names.len()).find(|i| layer(*i) == chosen && role(*i) == want);
    // RGB, a vector pass (XYZ), or whatever the layer has in its own order.
    let mut picked: Vec<usize> =
        if let (Some(r), Some(g), Some(b)) = (find("R"), find("G"), find("B")) {
            vec![r, g, b]
        } else if let (Some(x), Some(y), Some(z)) = (find("X"), find("Y"), find("Z")) {
            vec![x, y, z]
        } else {
            (0..names.len())
                .filter(|i| layer(*i) == chosen && role(*i) != "A")
                .take(3)
                .collect()
        };
    // A lone alpha channel is a mask: read it as grey.
    if picked.is_empty() {
        picked.extend(find("A"));
    }
    if picked.is_empty() {
        return Err("EXR has no colour channel".into());
    }
    let rgb: Vec<[f32; 3]> = match picked[..] {
        [c] => planes[c].par_iter().map(|v| [*v; 3]).collect(),
        [a, b] => planes[a]
            .par_iter()
            .zip(&planes[b])
            .map(|(a, b)| [*a, *b, 0.])
            .collect(),
        _ => {
            let (r, g, b) = (&planes[picked[0]], &planes[picked[1]], &planes[picked[2]]);
            (0..n).into_par_iter().map(|i| [r[i], g[i], b[i]]).collect()
        }
    };
    let alpha = find("A")
        .filter(|a| !picked.contains(a))
        .map(|a| std::mem::take(&mut planes[a]));
    let nonfinite = rgb.par_iter().filter(|p| !finite(**p)).count() as u64;
    Ok(Frame {
        width: width as u32,
        height: height as u32,
        channels: (picked.len() + usize::from(alpha.is_some())) as u8,
        space: Space::Linear,
        rgb,
        alpha,
        nonfinite,
    })
}

/// A region of interest from a mask image of the same size. With `id` the
/// mask is an object-index pass and selects that value; otherwise white selects.
pub fn mask_from(mask: &Frame, id: Option<f64>, size: (u32, u32)) -> Result<Vec<bool>, String> {
    if (mask.width, mask.height) != size {
        return Err(format!(
            "mask is {}x{}, the image {}x{}",
            mask.width, mask.height, size.0, size.1
        ));
    }
    Ok(match id {
        Some(id) => mask
            .rgb
            .iter()
            .map(|p| (f64::from(p[0]) - id).abs() < 0.5)
            .collect(),
        None => mask
            .rgb
            .iter()
            .map(|p| p[0].max(p[1]).max(p[2]) > 0.5)
            .collect(),
    })
}

/// Write RGB as an EXR: HALF or FLOAT samples, ZIP compressed. A grey frame
/// (`channels` 1) writes its single value as Y.
pub fn write_exr(path: &Path, frame: &Frame, half: bool) -> Result<(), String> {
    use exr::prelude::{
        AnyChannel, AnyChannels, Encoding, Image, Layer, LayerAttributes, WritableImage, f16,
    };
    let n = frame.len();
    let plane = |c: usize| -> FlatSamples {
        if half {
            FlatSamples::F16(frame.rgb.iter().map(|p| f16::from_f32(p[c])).collect())
        } else {
            FlatSamples::F32(frame.rgb.iter().map(|p| p[c]).collect())
        }
    };
    let mut list = if frame.channels <= 2 {
        vec![AnyChannel::new("Y", plane(0))]
    } else {
        vec![
            AnyChannel::new("B", plane(2)),
            AnyChannel::new("G", plane(1)),
            AnyChannel::new("R", plane(0)),
        ]
    };
    if let Some(alpha) = frame.alpha.as_ref().filter(|a| a.len() == n) {
        let data = if half {
            FlatSamples::F16(alpha.iter().map(|v| f16::from_f32(*v)).collect())
        } else {
            FlatSamples::F32(alpha.clone())
        };
        list.insert(0, AnyChannel::new("A", data));
    }
    let layer = Layer::new(
        (frame.width as usize, frame.height as usize),
        LayerAttributes::default(),
        Encoding::SMALL_LOSSLESS,
        AnyChannels::sort(list.into()),
    );
    Image::from_layer(layer)
        .write()
        .to_file(path)
        .map_err(|e| format!("{}: {e}", path.display()))
}
