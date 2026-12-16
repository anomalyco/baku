//! Inputs for display-referred image measurements.

use exr::prelude::{ReadChannels, ReadLayers, read};
use image::{DynamicImage, ImageFormat, ImageReader, Rgb, RgbImage};
use std::{path::Path, str::FromStr};

/// Read stored RGB (ignore alpha); transfer linear EXR RGB to clipped sRGB8.
pub fn load_rgb8(path: &Path) -> Result<RgbImage, String> {
    decode(path).map(DynamicImage::into_rgb8)
}

pub(super) fn decode(path: &Path) -> Result<DynamicImage, String> {
    let error = |e: std::io::Error| format!("{}: {e}", path.display());
    let reader = ImageReader::open(path)
        .and_then(|r| r.with_guessed_format())
        .map_err(error)?;
    decode_reader(path, reader)
}

pub(super) fn decode_bytes(path: &Path, bytes: &[u8]) -> Result<DynamicImage, String> {
    let reader = ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    decode_reader(path, reader)
}

fn decode_reader<R: std::io::BufRead + std::io::Seek>(
    path: &Path,
    reader: ImageReader<R>,
) -> Result<DynamicImage, String> {
    if reader.format() != Some(ImageFormat::OpenExr) {
        return reader
            .decode()
            .map_err(|e| format!("{}: {e}", path.display()));
    }

    fn srgb(linear: f32) -> u8 {
        let v = linear.clamp(0., 1.);
        let encoded = if v <= 0.0031308 {
            12.92 * v
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        (encoded * 255.).round() as u8
    }

    let image = read()
        .no_deep_data()
        .largest_resolution_level()
        .rgba_channels(
            |size, _| {
                // Bound the output allocation like ImageReader, even for an invalid header.
                let n = size.width().checked_mul(size.height())?;
                (n <= 512 * 1024 * 1024 / 3)
                    .then(|| RgbImage::new(size.width() as u32, size.height() as u32))
            },
            |out, pos, (r, g, b, _): (f32, f32, f32, f32)| {
                if let Some(img) = out {
                    img.put_pixel(pos.x() as u32, pos.y() as u32, Rgb([r, g, b].map(srgb)));
                }
            },
        )
        .first_valid_layer()
        .all_attributes()
        .from_buffered(reader.into_inner())
        .map_err(|e| format!("{}: {e}", path.display()))?;
    image
        .layer_data
        .channel_data
        .pixels
        .map(DynamicImage::ImageRgb8)
        .ok_or_else(|| format!("{}: EXR too large", path.display()))
}

/// Top-left origin, inclusive endpoints. Integers are pixels; `norm:` or
/// decimal fractions map 0 and 1 to the first and last pixel centers.
#[derive(Clone, Copy, Debug)]
pub struct Crop {
    coords: [f64; 4],
    normalized: bool,
}

impl Default for Crop {
    fn default() -> Self {
        Self {
            coords: [0., 0., 1., 1.],
            normalized: true,
        }
    }
}

impl FromStr for Crop {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        let (normalized, values) = match s.split_once(':') {
            Some(("norm", v)) => (true, v),
            Some(("px", v)) => (false, v),
            _ => (s.contains('.'), s),
        };
        let mut parts = values.split(',');
        let mut coords = [0.; 4];
        let invalid = || "expected --box x0,y0,x1,y1 (integer pixels or norm:0,0,1,1)".to_string();
        for v in &mut coords {
            let part = parts.next().ok_or_else(invalid)?.trim();
            *v = if normalized {
                part.parse().map_err(|_| invalid())?
            } else {
                part.parse::<i64>().map_err(|_| invalid())? as f64
            };
            if normalized && !(0.0..=1.0).contains(v) {
                return Err(invalid());
            }
        }
        if parts.next().is_some() || coords[0] > coords[2] || coords[1] > coords[3] {
            return Err(invalid());
        }
        Ok(Self { coords, normalized })
    }
}

impl Crop {
    pub(super) fn resolve(self, width: u32, height: u32) -> Result<[u32; 4], String> {
        if width == 0 || height == 0 {
            return Err("empty image".into());
        }
        Ok(std::array::from_fn(|i| {
            let end = [width, height][i % 2] - 1;
            let v = self.coords[i];
            if self.normalized {
                (v * end as f64).round() as u32
            } else {
                (v as u32).min(end)
            }
        }))
    }
}

/// Conjunction of channel comparisons compiled once to three byte lookup tables.
#[derive(Clone, Debug)]
pub struct Mask([[bool; 256]; 3]);

impl FromStr for Mask {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        let mut mask = Self([[true; 256]; 3]);
        for term in s.split(',') {
            let invalid = || format!("invalid --mask term '{term}'; use e.g. 'r>80,g<25,b<40'");
            let mut chars = term.trim().chars();
            let c = match chars.next() {
                Some('r') => 0,
                Some('g') => 1,
                Some('b') => 2,
                _ => return Err(invalid()),
            };
            let rest = chars.as_str().trim();
            let (op, value) = ["<=", ">=", "<", ">", "="]
                .into_iter()
                .find_map(|op| rest.strip_prefix(op).map(|v| (op, v)))
                .ok_or_else(invalid)?;
            let value = value.trim().parse::<u8>().map_err(|_| invalid())?;
            for (i, keep) in mask.0[c].iter_mut().enumerate() {
                let x = i as u8;
                *keep &= match op {
                    "<" => x < value,
                    ">" => x > value,
                    "<=" => x <= value,
                    ">=" => x >= value,
                    _ => x == value,
                };
            }
        }
        Ok(mask)
    }
}

impl Mask {
    pub(super) fn matches(&self, [r, g, b]: [u8; 3]) -> bool {
        self.0[0][r as usize] & self.0[1][g as usize] & self.0[2][b as usize]
    }
}
