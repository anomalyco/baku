//! Bounded, in-memory BKU1 still-frame conversion.
use anyhow::{Result, bail, ensure};
use bytes::Bytes;
use exr::prelude::{Compression, MetaData, ReadChannels, ReadLayers, read};
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits, Rgba, RgbaImage};
use rayon::prelude::*;
use std::{
    io::{self, Cursor, Write},
    sync::LazyLock,
};

const MAX_BYTES: usize = 64 << 20;
const MAX_SIDE: u32 = 8192;
const MAX_PIXELS: u32 = 16_777_216;

fn check_size(w: u32, h: u32) -> Result<()> {
    ensure!(
        (1..=MAX_SIDE).contains(&w) && (1..=MAX_SIDE).contains(&h) && w * h <= MAX_PIXELS,
        "frame dimensions out of range: {w}x{h}"
    );
    Ok(())
}

// A linear-light table also round-trips all 256 source codes through the
// HALF values stored in ba-edit plates. Alpha never goes through the OETF.
static SRGB: LazyLock<Vec<u8>> = LazyLock::new(|| {
    (0..=u16::MAX)
        .map(|i| {
            let v = f32::from(i) / 65535.;
            let encoded = if v <= 0.0031308 {
                12.92 * v
            } else {
                1.055 * v.powf(1. / 2.4) - 0.055
            };
            (encoded * 255.).round() as u8
        })
        .collect()
});

static LINEAR: LazyLock<[f32; 256]> = LazyLock::new(|| {
    std::array::from_fn(|i| {
        let v = i as f32 / 255.;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    })
});

fn srgb(table: &[u8], v: f32) -> u8 {
    // Saturating float cast clips HDR highlights and maps NaN to black.
    table[(v * 65535.).round() as u16 as usize]
}

fn decode_exr(input: &[u8]) -> Result<DynamicImage> {
    // Limit the metadata read *before* the decoder builds its offset tables.
    // Display bounds alone don't constrain the data window, tiles or channels.
    let meta = MetaData::read_from_buffered(&input[..input.len().min(256 << 10)], true)?;
    let [header] = meta.headers.as_slice() else {
        bail!("expected a single EXR frame");
    };
    let display = header.shared_attributes.display_window;
    for size in [
        display.size,
        header.layer_size,
        header.max_block_pixel_size(),
    ] {
        check_size(size.x().try_into()?, size.y().try_into()?)?;
    }
    ensure!(
        !header.deep
            && header.channels.list.len() <= 16
            && header.chunk_count <= 262_144
            && header.max_block_byte_size() <= 16 << 20,
        "unsupported EXR layout"
    );
    // DWA has separate stream allocation sizes not bounded by the tile size.
    ensure!(
        !matches!(
            header.compression,
            Compression::DWAA(_) | Compression::DWAB(_)
        ),
        "unsupported EXR compression"
    );
    let layer = header.own_attributes.layer_position;
    let offset = (
        i64::from(layer.x()) - i64::from(display.position.x()),
        i64::from(layer.y()) - i64::from(display.position.y()),
    );
    let (w, h) = (display.size.x() as u32, display.size.y() as u32);
    let table = &*SRGB;
    let frame = read()
        .no_deep_data()
        .largest_resolution_level()
        .rgba_channels(
            move |_, _| RgbaImage::new(w, h),
            move |out, pos, (r, g, b, a): (f32, f32, f32, f32)| {
                let x = (pos.x() as i64 + offset.0) as u32;
                let y = (pos.y() as i64 + offset.1) as u32;
                if x < w && y < h {
                    out.put_pixel(
                        x,
                        y,
                        Rgba([
                            srgb(table, r),
                            srgb(table, g),
                            srgb(table, b),
                            (a * 255.).round() as u8,
                        ]),
                    );
                }
            },
        )
        .first_valid_layer()
        .all_attributes()
        .non_parallel()
        .pedantic()
        .from_buffered(Cursor::new(input))?;
    Ok(DynamicImage::ImageRgba8(
        frame.layer_data.channel_data.pixels,
    ))
}

fn decode(input: &[u8]) -> Result<DynamicImage> {
    ensure!(input.len() <= MAX_BYTES, "encoded frame exceeds 64 MiB");
    let format = image::guess_format(input)?;
    match format {
        ImageFormat::OpenExr => return decode_exr(input),
        ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP => {}
        _ => bail!("expected a PNG, JPEG, WebP or EXR frame"),
    }
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_SIDE);
    limits.max_image_height = Some(MAX_SIDE);
    limits.max_alloc = Some(u64::from(MAX_PIXELS) * 8); // RGBA16
    let mut reader = ImageReader::with_format(Cursor::new(input), format);
    reader.limits(limits.clone());
    let decoder = reader.into_decoder()?;
    let (w, h) = decoder.dimensions();
    check_size(w, h)?;
    limits.reserve(decoder.total_bytes())?;
    Ok(DynamicImage::from_decoder(decoder)?)
}

fn fit(w: u32, h: u32, max_width: u32, max_height: u32) -> (u32, u32) {
    if max_width == 0 {
        return (w, h);
    }
    let x = w.min(max_width);
    let y = if max_height == 0 {
        h
    } else {
        h.min(max_height)
    };
    if x * h <= y * w {
        (x, ((x * h + w / 2) / w).max(1))
    } else {
        (((y * w + h / 2) / h).max(1), y)
    }
}

// Exact area coverage in integer units. Adjacent destinations share a
// fraction of a source pixel when the scale isn't an integer ratio.
fn coverage(i: u32, src: u32, dst: u32) -> impl Iterator<Item = (u32, u32)> + Clone {
    let lo = i * src;
    let hi = lo + src;
    (lo / dst..hi.div_ceil(dst)).map(move |p| (p, hi.min((p + 1) * dst) - lo.max(p * dst)))
}

// A 1080p RGB take in a 960x540 pane is exactly a 2x2 box. Avoid
// expanding to RGBA and recomputing per-pixel coverage for that common case.
fn half_rgb(src: &image::RgbImage, w: u32, h: u32) -> DynamicImage {
    let mut out = image::RgbImage::new(w, h);
    let stride = w as usize * 6;
    let table = &*SRGB;
    let linear = &*LINEAR;
    out.par_chunks_exact_mut(stride / 2)
        .zip(src.par_chunks_exact(stride * 2))
        .for_each(|(row, rows)| {
            let (a, b) = rows.split_at(stride);
            for ((p, t), u) in row
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(a.as_chunks::<6>().0)
                .zip(b.as_chunks::<6>().0)
            {
                for i in 0..3 {
                    let sum = linear[t[i] as usize]
                        + linear[t[i + 3] as usize]
                        + linear[u[i] as usize]
                        + linear[u[i + 3] as usize];
                    p[i] = srgb(table, sum * 0.25);
                }
            }
        });
    DynamicImage::ImageRgb8(out)
}

fn scale(src: RgbaImage, w: u32, h: u32) -> DynamicImage {
    let (sw, sh) = src.dimensions();
    let mut out = RgbaImage::new(w, h);
    let linear = &*LINEAR;
    let table = &*SRGB;
    // Accumulate premultiplied linear light, returning straight alpha. Each
    // worker needs only a single pixel of scratch, even for an 8K-wide input.
    out.par_chunks_exact_mut(w as usize * 4)
        .enumerate()
        .for_each(|(y, row)| {
            let rows = coverage(y as u32, sh, h);
            for (x, pixel) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let cols = coverage(x as u32, sw, w);
                let mut sum = [0.; 3];
                let mut alpha = 0.;
                for (sy, dy) in rows.clone() {
                    for (sx, dx) in cols.clone() {
                        let rgba = src.get_pixel(sx, sy).0;
                        let weight = f64::from(dx * dy * u32::from(rgba[3]));
                        for c in 0..3 {
                            sum[c] += weight * f64::from(linear[rgba[c] as usize]);
                        }
                        alpha += weight;
                    }
                }
                if alpha > 0. {
                    for c in 0..3 {
                        pixel[c] = srgb(table, (sum[c] / alpha) as f32);
                    }
                    pixel[3] = (alpha / f64::from(sw * sh)).round() as u8;
                }
            }
        });
    DynamicImage::ImageRgba8(out)
}

#[derive(Default)]
struct Encoded {
    bytes: Vec<u8>,
    overflow: bool,
}

impl Write for Encoded {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.overflow || buf.len() > MAX_BYTES - self.bytes.len() {
            self.overflow = true;
            return Err(io::Error::other("encoded frame exceeds 64 MiB"));
        }
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Return `(width, height, payload)` for RGB8 (0), RGBA8 (1), JPEG (2) or
/// PNG (3). Rows are packed, top first. Width zero selects native resolution;
/// height zero with a width limit constrains only the width. Never upscale.
pub fn transcode(
    input: &[u8],
    max_width: u32,
    max_height: u32,
    format: u8,
) -> Result<(u32, u32, Bytes)> {
    ensure!(format <= 3, "unknown frame format: {format}");
    let mut frame = decode(input)?;
    let (w, h) = fit(frame.width(), frame.height(), max_width, max_height);
    if frame.width() == w * 2
        && frame.height() == h * 2
        && let Some(rgb) = frame.as_rgb8()
    {
        frame = half_rgb(rgb, w, h);
    } else if w != frame.width() || h != frame.height() {
        frame = scale(frame.into_rgba8(), w, h);
    }
    match format {
        0 => return Ok((w, h, frame.into_rgb8().into_raw().into())),
        1 => return Ok((w, h, frame.into_rgba8().into_raw().into())),
        _ => {}
    }

    // Both encoders accept packed RGB *and* RGBA, so no extra full-frame
    // copy for JPEG from a scaled frame or PNG from an opaque RGB input.
    let alpha = frame.color().has_alpha();
    let pixels = if alpha {
        frame.into_rgba8().into_raw()
    } else {
        frame.into_rgb8().into_raw()
    };
    let mut encoded = Encoded::default();
    if format == 2 {
        use jpeg_encoder::ColorType;
        let color = if alpha {
            ColorType::Rgba
        } else {
            ColorType::Rgb
        };
        jpeg_encoder::Encoder::new(&mut encoded, 85).encode(&pixels, w as u16, h as u16, color)?;
    } else {
        use png::ColorType;
        let mut encoder = png::Encoder::new(&mut encoded, w, h);
        encoder.set_color(if alpha {
            ColorType::Rgba
        } else {
            ColorType::Rgb
        });
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
        encoder.set_compression(png::Compression::Fast);
        let mut writer = encoder.write_header()?;
        let mut stream = writer.stream_writer_with_size(64 << 10)?;
        stream.write_all(&pixels)?;
        stream.finish()?;
        writer.finish()?;
    }
    ensure!(!encoded.overflow, "encoded frame exceeds 64 MiB");
    Ok((w, h, Bytes::from(encoded.bytes.into_boxed_slice())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use exr::prelude::{Encoding, Image, SpecificChannels, Vec2, WritableImage, f16};

    fn png(frame: RgbaImage) -> Result<Vec<u8>> {
        let mut out = Cursor::new(Vec::new());
        frame.write_to(&mut out, ImageFormat::Png)?;
        Ok(out.into_inner())
    }

    #[test]
    fn formats_and_packed_rows() -> Result<()> {
        let frame = RgbaImage::from_fn(7, 3, |x, y| Rgba([x as u8, y as u8, 44, 90]));
        let input = png(frame.clone())?;
        let (w, h, rgb) = transcode(&input, 0, 1, 0)?;
        assert_eq!((w, h), (7, 3));
        assert_eq!(
            rgb.as_ref(),
            DynamicImage::ImageRgba8(frame.clone()).into_rgb8().as_raw()
        );
        let (_, _, encoded) = transcode(&input, 64, 64, 3)?;
        assert_eq!(image::guess_format(&encoded)?, ImageFormat::Png);
        assert_eq!(transcode(&encoded, 0, 0, 1)?.2.as_ref(), frame.as_raw());

        let solid = png(RgbaImage::from_pixel(17, 13, Rgba([210, 50, 89, 255])))?;
        let (_, _, jpeg) = transcode(&solid, 0, 0, 2)?;
        assert_eq!(image::guess_format(&jpeg)?, ImageFormat::Jpeg);
        let (w, h, pixels) = transcode(&jpeg, 0, 0, 0)?;
        assert_eq!((w, h, pixels.len()), (17, 13, 17 * 13 * 3));
        for p in pixels.as_chunks::<3>().0 {
            assert!(p[0].abs_diff(210) <= 3 && p[1].abs_diff(50) <= 3 && p[2].abs_diff(89) <= 3);
        }
        Ok(())
    }

    #[test]
    fn fit_and_linear_area_filter() -> Result<()> {
        assert_eq!(fit(1920, 1080, 360, 0), (360, 203));
        assert_eq!(fit(1920, 1080, 640, 180), (320, 180));
        assert_eq!(fit(1, 8192, 1, 1), (1, 1));
        assert_eq!(fit(23, 9, u32::MAX, u32::MAX), (23, 9));
        let input = png(RgbaImage::from_fn(3, 1, |x, _| {
            [
                Rgba([0, 0, 0, 255]),
                Rgba([255, 255, 255, 255]),
                Rgba([255, 0, 0, 0]),
            ][x as usize]
        }))?;
        let (w, h, pixels) = transcode(&input, 2, 0, 1)?;
        assert_eq!((w, h), (2, 1));
        assert_eq!(pixels.as_ref(), &[156, 156, 156, 255, 255, 255, 255, 85]);
        assert_eq!(
            transcode(&input, 1, 1, 1)?.2.as_ref(),
            &[188, 188, 188, 170]
        );
        Ok(())
    }

    #[test]
    fn half_plate_and_png_parity() -> Result<()> {
        let channels = SpecificChannels::rgba(|p: Vec2<usize>| {
            let v = f16::from_f32(LINEAR[p.x()]);
            (v, f16::ZERO, f16::ONE, f16::from_f32(0.5))
        });
        let plate = Image::from_encoded_channels((256, 1), Encoding::SMALL_LOSSLESS, channels);
        let mut exr = Cursor::new(Vec::new());
        plate.write().non_parallel().to_buffered(&mut exr)?;
        let reference = png(RgbaImage::from_fn(256, 1, |x, _| {
            Rgba([x as u8, 0, 255, 128])
        }))?;
        for width in [0, 71] {
            assert_eq!(
                transcode(exr.get_ref(), width, 0, 1)?,
                transcode(&reference, width, 0, 1)?
            );
        }
        Ok(())
    }

    #[test]
    fn reject_out_of_budget_before_scaling() -> Result<()> {
        assert!(check_size(4096, 4096).is_ok());
        assert!(check_size(4097, 4096).is_err());
        assert!(check_size(8193, 1).is_err());
        assert!(transcode(b"not a frame", 0, 0, 0).is_err());
        let input = png(RgbaImage::new(1, 1))?;
        assert!(transcode(&input, 0, 0, 4).is_err());

        let channels = SpecificChannels::rgb(|_| (0_f32, 0_f32, 0_f32));
        let mut frame = Image::from_channels((1, 1), channels);
        frame.attributes.display_window.size = Vec2(8193, 1);
        let mut exr = Cursor::new(Vec::new());
        frame.write().non_parallel().to_buffered(&mut exr)?;
        let error = transcode(exr.get_ref(), 1, 1, 0).unwrap_err();
        assert!(error.to_string().contains("8193x1"));
        Ok(())
    }
}
