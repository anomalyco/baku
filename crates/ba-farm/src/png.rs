//! Strict, bounded PNG validation for images returned by a render child, plus
//! a canonical lossless re-encoding for the home side.
//!
//! The accepted profile is deliberately small: 8-bit RGB or RGBA, no
//! interlacing, no palette, no transparency chunk, no animation. Blender's
//! bounded sRGB profile is ignored (never decompressed) and dropped by the
//! decoder. Validation checks every chunk CRC and the exact end of the
//! stream, then fully decodes the pixels with the `png` crate under a memory
//! limit. Canonicalisation decodes the same profile and rewrites it with fixed
//! encoder settings and no ancillary metadata except a present `sRGB` intent.
use anyhow::{Context, Result, bail, ensure};
use std::io::{self, Write};

/// 256 MiB is the transfer cap; the extra MiB lets a canonical re-encoding of
/// a maximal incompressible image still validate.
const MAX_PNG_BYTES: usize = 256 * 1024 * 1024 + 1024 * 1024;
const MAX_PIXELS: u64 = 64_000_000;
use ba_protocol::farm::MAX_SIDE;
const MAX_METADATA_BYTES: usize = 1024 * 1024;
const MAX_CHUNKS: usize = 4096;
const MAX_IDAT_OVERHEAD: u64 = 1024 * 1024;
const DECODE_SLACK: usize = 8 * 1024 * 1024;
/// 2.0/255 in normalized terms, expressed per sample in thousandths.
const MAE_MILLI_LIMIT: u32 = 2_000;
/// 32/255 in normalized terms, expressed per sample.
const MAX_SAMPLE_LIMIT: u8 = 32;
const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Color {
    Rgb,
    Rgba,
}

impl Color {
    fn channels(self) -> u64 {
        match self {
            Self::Rgb => 3,
            Self::Rgba => 4,
        }
    }

    fn png(self) -> png::ColorType {
        match self {
            Self::Rgb => png::ColorType::Rgb,
            Self::Rgba => png::ColorType::Rgba,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Header {
    width: u32,
    height: u32,
    color: Color,
    srgb: Option<u8>,
}

struct Decoded {
    width: u32,
    height: u32,
    color: Color,
    srgb: Option<u8>,
    pixels: Vec<u8>,
}

/// Validate a complete PNG and require its decoded dimensions to match.
pub fn validate(data: &[u8], dimensions: [u32; 2]) -> Result<()> {
    decode(data, dimensions).map(|_| ())
}

/// Validate and deterministically re-encode the image without lossy
/// conversions: the sample values and channel count are preserved, while
/// unrelated text, time, physical-size and unknown chunks are removed.
pub fn canonical(data: &[u8], dimensions: [u32; 2]) -> Result<Vec<u8>> {
    let decoded = decode(data, dimensions)?;
    let raw = raw_len(&Header {
        width: decoded.width,
        height: decoded.height,
        color: decoded.color,
        srgb: decoded.srgb,
    })?;
    let limit = usize::try_from(raw + MAX_IDAT_OVERHEAD)
        .context("canonical PNG size does not fit in memory")?
        .min(MAX_PNG_BYTES);
    let mut out = Bounded::new(limit);
    {
        let mut encoder = png::Encoder::new(&mut out, decoded.width, decoded.height);
        encoder.set_color(decoded.color.png());
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        encoder.set_filter(png::Filter::Adaptive);
        if let Some(intent) = decoded.srgb {
            encoder.set_source_srgb(srgb_intent(intent));
        }
        let mut writer = encoder
            .write_header()
            .context("writing canonical PNG header")?;
        writer
            .write_image_data(&decoded.pixels)
            .context("writing canonical PNG pixels")?;
    }
    let bytes = out.into_inner();
    scan(&bytes, dimensions).context("canonical PNG failed its own validation")?;
    Ok(bytes)
}

/// Sample error between two canonical images of the same shape.
///
/// `mae_milli` is the mean absolute per-sample error in thousandths of one
/// 8-bit sample, rounded up so a non-zero error never reads as perfect.
/// `max` is the largest absolute per-sample error. When both images are RGBA
/// every statistic includes the alpha samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Metrics {
    pub mae_milli: u32,
    pub max: u8,
    /// Nearest-rank 99.99th percentile of all channel differences.
    pub p99_99: u8,
    pub outliers_gt32: u32,
}

impl Metrics {
    /// At least 99.99% of samples must be within 32, including alpha.
    pub fn acceptable(self) -> bool {
        self.mae_milli <= MAE_MILLI_LIMIT && self.p99_99 <= MAX_SAMPLE_LIMIT
    }

    pub fn passes(self, policy: ba_protocol::farm::Calibration) -> bool {
        use ba_protocol::farm::Calibration;
        match policy {
            Calibration::Default => self.acceptable(),
            Calibration::Strict => {
                self.mae_milli <= MAE_MILLI_LIMIT && self.max <= MAX_SAMPLE_LIMIT
            }
            Calibration::Off => true,
        }
    }
}

/// Compare two canonical PNGs at the given dimensions. Both are decoded with
/// the same strict profile and memory bound as `validate`; RGB and RGBA are
/// not interchangeable, and alpha differences count when both carry alpha.
pub fn compare(reference: &[u8], candidate: &[u8], dimensions: [u32; 2]) -> Result<Metrics> {
    let reference = decode(reference, dimensions).context("decoding the reference PNG")?;
    let candidate = decode(candidate, dimensions).context("decoding the candidate PNG")?;
    ensure!(
        reference.width == candidate.width && reference.height == candidate.height,
        "reference and candidate dimensions differ"
    );
    ensure!(
        reference.color == candidate.color,
        "reference and candidate channel layouts differ; alpha is not interchangeable"
    );
    ensure!(
        !reference.pixels.is_empty() && reference.pixels.len() == candidate.pixels.len(),
        "reference and candidate sample counts differ"
    );

    let mut total = 0u64;
    let mut max = 0u8;
    // At most 64M pixels x 4 channels. No sorted sample buffer.
    let mut histogram = [0u32; 256];
    for (&left, &right) in reference.pixels.iter().zip(&candidate.pixels) {
        let difference = left.abs_diff(right);
        histogram[difference as usize] += 1;
        total += u64::from(difference);
        max = max.max(difference);
    }
    let samples = reference.pixels.len() as u64;
    let mae_milli = u32::try_from((total * 1000).div_ceil(samples))
        .context("mean sample error does not fit in u32")?;
    // Discard exactly floor(N/10000) highest samples; for N < 10000 use max.
    let mut tail = samples as u32 / 10_000;
    let mut p99_99 = max;
    while histogram[p99_99 as usize] <= tail {
        tail -= histogram[p99_99 as usize];
        p99_99 -= 1;
    }
    let outliers_gt32 = histogram[MAX_SAMPLE_LIMIT as usize + 1..].iter().sum();
    Ok(Metrics {
        mae_milli,
        max,
        p99_99,
        outliers_gt32,
    })
}

fn decode(data: &[u8], dimensions: [u32; 2]) -> Result<Decoded> {
    let header = scan(data, dimensions)?;
    let raw = raw_len(&header)?;
    let limit = usize::try_from(raw)
        .context("PNG does not fit in memory")?
        .checked_add(DECODE_SLACK)
        .context("PNG decode limit overflow")?
        .min(MAX_PNG_BYTES);

    let mut options = png::DecodeOptions::default();
    options.set_ignore_adler32(false);
    options.set_ignore_crc(false);
    options.set_skip_ancillary_crc_failures(false);
    options.set_ignore_text_chunk(true);
    options.set_ignore_iccp_chunk(true);
    let mut decoder = png::Decoder::new_with_options(io::Cursor::new(data), options);
    decoder.set_limits(png::Limits { bytes: limit });
    let mut reader = decoder.read_info().context("decoding PNG header")?;
    {
        let info = reader.info();
        ensure!(
            info.width == header.width && info.height == header.height,
            "PNG decoder dimensions do not match the header"
        );
        ensure!(!info.interlaced, "interlaced PNG is unsupported");
        ensure!(
            info.bit_depth == png::BitDepth::Eight,
            "PNG bit depth is unsupported"
        );
        ensure!(
            info.color_type == header.color.png(),
            "PNG colour type changed during decoding"
        );
        ensure!(
            info.palette.is_none()
                && info.trns.is_none()
                && info.sbit.is_none()
                && info.icc_profile.is_none()
                && info.animation_control.is_none()
                && info.frame_control.is_none(),
            "PNG carries unsupported colour or animation metadata"
        );
        ensure!(
            info.srgb.is_some() == header.srgb.is_some(),
            "PNG sRGB metadata changed during decoding"
        );
    }

    let expected = (header.width as usize)
        .checked_mul(header.height as usize)
        .and_then(|n| n.checked_mul(header.color.channels() as usize))
        .context("PNG size overflow")?;
    let size = reader
        .output_buffer_size()
        .context("PNG output buffer is too large")?;
    ensure!(size == expected, "PNG decoder output size is unexpected");
    let mut pixels = vec![0u8; size];
    let frame = reader
        .next_frame(&mut pixels)
        .context("decoding PNG pixels")?;
    ensure!(
        frame.width == header.width
            && frame.height == header.height
            && frame.color_type == header.color.png()
            && frame.bit_depth == png::BitDepth::Eight
            && frame.buffer_size() == size,
        "PNG decoded frame shape is unexpected"
    );
    if let Err(error) = reader.finish() {
        // The pixel read normally consumes IEND; polling after the end is the
        // expected second call. Structural validation above already covered
        // every chunk and the exact end of the stream.
        if !matches!(error, png::DecodingError::Parameter(_)) {
            return Err(error).context("finishing PNG decode");
        }
    }
    Ok(Decoded {
        width: header.width,
        height: header.height,
        color: header.color,
        srgb: header.srgb,
        pixels,
    })
}

fn scan(data: &[u8], dimensions: [u32; 2]) -> Result<Header> {
    ensure!(
        data.len() <= MAX_PNG_BYTES,
        "PNG exceeds the maximum image size"
    );
    ensure!(
        data.len() >= SIGNATURE.len() + 12,
        "PNG is truncated before its first chunk"
    );
    ensure!(
        data[..SIGNATURE.len()] == SIGNATURE,
        "PNG signature is invalid"
    );

    let mut pos = SIGNATURE.len();
    let mut header = None;
    let mut seen_idat = false;
    let mut seen_iend = false;
    let mut idat_bytes = 0u64;
    let mut metadata_bytes = 0usize;
    let mut icc = false;
    let mut chunks = 0usize;

    while pos < data.len() {
        chunks += 1;
        ensure!(chunks <= MAX_CHUNKS, "PNG has too many chunks");
        ensure!(
            data.len() - pos >= 12,
            "PNG chunk header or CRC is truncated"
        );
        let len = u32::from_be_bytes(data[pos..pos + 4].try_into().expect("four bytes"));
        let end = (pos as u64)
            .checked_add(12)
            .and_then(|n| n.checked_add(u64::from(len)))
            .context("PNG chunk length overflow")?;
        ensure!(end <= data.len() as u64, "PNG chunk is truncated");
        let end = end as usize;
        let kind: &[u8; 4] = data[pos + 4..pos + 8].try_into().expect("four bytes");
        ensure!(
            kind.iter().all(|b| b.is_ascii_alphabetic()),
            "PNG chunk type is invalid"
        );
        let body = &data[pos + 8..pos + 8 + len as usize];
        let stored = u32::from_be_bytes(
            data[pos + 8 + len as usize..end]
                .try_into()
                .expect("four bytes"),
        );
        ensure!(
            crc32(&[kind.as_slice(), body]) == stored,
            "PNG chunk CRC mismatch"
        );

        match kind {
            b"IHDR" => {
                ensure!(header.is_none(), "PNG has more than one IHDR");
                ensure!(pos == SIGNATURE.len(), "PNG IHDR is not the first chunk");
                ensure!(len == 13, "PNG IHDR has the wrong length");
                let width = u32::from_be_bytes(body[0..4].try_into().expect("four bytes"));
                let height = u32::from_be_bytes(body[4..8].try_into().expect("four bytes"));
                ensure!(width > 0 && height > 0, "PNG dimensions are zero");
                ensure!(
                    width <= MAX_SIDE && height <= MAX_SIDE,
                    "PNG dimensions exceed the supported side"
                );
                ensure!(
                    u64::from(width) * u64::from(height) <= MAX_PIXELS,
                    "PNG exceeds the maximum pixel count"
                );
                ensure!(body[8] == 8, "PNG bit depth is unsupported");
                let color = match body[9] {
                    2 => Color::Rgb,
                    6 => Color::Rgba,
                    _ => bail!("PNG colour type is unsupported"),
                };
                ensure!(
                    body[10] == 0 && body[11] == 0 && body[12] == 0,
                    "PNG compression, filter or interlace method is unsupported"
                );
                header = Some(Header {
                    width,
                    height,
                    color,
                    srgb: None,
                });
            }
            b"IDAT" => {
                let current = header.context("PNG IDAT precedes IHDR")?;
                ensure!(!seen_iend, "PNG IDAT follows IEND");
                seen_idat = true;
                idat_bytes = idat_bytes
                    .checked_add(u64::from(len))
                    .context("PNG compressed size overflow")?;
                ensure!(
                    idat_bytes <= raw_len(&current)? + MAX_IDAT_OVERHEAD,
                    "PNG compressed data exceeds the decoded size bound"
                );
            }
            b"IEND" => {
                ensure!(len == 0, "PNG IEND has a body");
                ensure!(seen_idat, "PNG has no image data");
                ensure!(!seen_iend, "PNG has more than one IEND");
                ensure!(end == data.len(), "PNG has trailing bytes after IEND");
                seen_iend = true;
            }
            _ => {
                let current = header.context("PNG metadata precedes IHDR")?;
                ensure!(!seen_idat, "PNG metadata follows image data");
                ensure!(!seen_iend, "PNG metadata follows IEND");
                ensure!(
                    !kind[0].is_ascii_uppercase(),
                    "PNG contains an unknown critical chunk"
                );
                metadata_bytes = metadata_bytes
                    .checked_add(len as usize)
                    .context("PNG metadata size overflow")?;
                ensure!(
                    metadata_bytes <= MAX_METADATA_BYTES,
                    "PNG metadata exceeds the size bound"
                );
                match kind {
                    b"sRGB" => {
                        ensure!(len == 1, "PNG sRGB chunk has the wrong length");
                        ensure!(current.srgb.is_none(), "PNG repeats its sRGB chunk");
                        ensure!(body[0] <= 3, "PNG sRGB intent is invalid");
                        header = Some(Header {
                            srgb: Some(body[0]),
                            ..current
                        });
                    }
                    // Blender 5.3 writes all of these, including a redundant
                    // ICC profile. Never let the decoder inflate a profile.
                    b"cICP" => ensure!(body == [1, 13, 0, 1], "unsupported PNG colour space"),
                    b"iCCP" => {
                        ensure!(
                            !icc && len <= 65_536 && body.starts_with(b"Embedded Profile\0\0"),
                            "unexpected ICC profile"
                        );
                        icc = true;
                    }
                    b"gAMA" => ensure!(body == 45_455u32.to_be_bytes(), "unsupported PNG gamma"),
                    b"cHRM" => ensure!(len == 32, "invalid chromaticity chunk"),
                    b"eXIf" => ensure!((8..=65_536).contains(&len), "invalid Exif size"),
                    b"oFFs" | b"pHYs" => ensure!(len == 9, "invalid PNG geometry metadata"),
                    b"tIME" => ensure!(len == 7, "PNG tIME chunk has the wrong length"),
                    b"tEXt" => ensure!(len >= 1, "PNG tEXt chunk is empty"),
                    _ => bail!(
                        "PNG contains unsupported chunk {}",
                        String::from_utf8_lossy(kind)
                    ),
                }
            }
        }
        pos = end;
    }

    ensure!(seen_iend, "PNG is missing IEND");
    let header = header.context("PNG is missing IHDR")?;
    ensure!(
        !icc || header.srgb.is_some(),
        "unsupported non-sRGB profile"
    );
    ensure!(
        header.width == dimensions[0] && header.height == dimensions[1],
        "PNG dimensions {}x{} do not match the expected {}x{}",
        header.width,
        header.height,
        dimensions[0],
        dimensions[1]
    );
    Ok(header)
}

fn raw_len(header: &Header) -> Result<u64> {
    (1 + u64::from(header.width) * header.color.channels())
        .checked_mul(u64::from(header.height))
        .context("PNG decoded size overflow")
}

fn srgb_intent(value: u8) -> png::SrgbRenderingIntent {
    match value {
        0 => png::SrgbRenderingIntent::Perceptual,
        1 => png::SrgbRenderingIntent::RelativeColorimetric,
        2 => png::SrgbRenderingIntent::Saturation,
        _ => png::SrgbRenderingIntent::AbsoluteColorimetric,
    }
}

struct Bounded {
    out: Vec<u8>,
    max: usize,
}

impl Bounded {
    fn new(max: usize) -> Self {
        Self {
            out: Vec::new(),
            max,
        }
    }

    fn into_inner(self) -> Vec<u8> {
        self.out
    }
}

impl Write for Bounded {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let next = self
            .out
            .len()
            .checked_add(buf.len())
            .filter(|n| *n <= self.max)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::WriteZero, "canonical PNG is too large")
            })?;
        self.out.reserve(next - self.out.len());
        self.out.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

const CRC_TABLE: [u32; 256] = crc_table();

const fn crc_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut n = 0;
    while n < 256 {
        let mut value = n as u32;
        let mut bit = 0;
        while bit < 8 {
            value = if value & 1 != 0 {
                0xedb8_8320 ^ (value >> 1)
            } else {
                value >> 1
            };
            bit += 1;
        }
        table[n] = value;
        n += 1;
    }
    table
}

fn crc32(parts: &[&[u8]]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for part in parts {
        for byte in *part {
            crc = CRC_TABLE[((crc ^ u32::from(*byte)) & 0xff) as usize] ^ (crc >> 8);
        }
    }
    crc ^ 0xffff_ffff
}
#[cfg(test)]
mod tests {
    use super::*;

    fn pixel_bytes(width: u32, height: u32, color: Color) -> Vec<u8> {
        let len = width as usize * height as usize * color.channels() as usize;
        (0..len).map(|index| (index * 37 % 251) as u8).collect()
    }

    fn encode(width: u32, height: u32, color: Color, data: &[u8], srgb: bool) -> Vec<u8> {
        let mut out = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut out, width, height);
            encoder.set_color(color.png());
            encoder.set_depth(png::BitDepth::Eight);
            encoder.set_compression(png::Compression::Fast);
            encoder.set_filter(png::Filter::NoFilter);
            if srgb {
                encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
            }
            let mut writer = encoder.write_header().unwrap();
            writer.write_image_data(data).unwrap();
        }
        out
    }

    fn chunk(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(body.len() + 12);
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(body);
        out.extend_from_slice(&crc32(&[kind.as_slice(), body]).to_be_bytes());
        out
    }

    fn insert_after_ihdr(data: &[u8], kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
        assert_eq!(&data[12..16], b"IHDR");
        let end = 8 + 12 + 13;
        let mut out = data[..end].to_vec();
        out.extend_from_slice(&chunk(kind, body));
        out.extend_from_slice(&data[end..]);
        out
    }

    fn insert_before_iend(data: &[u8], kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let end = data.len() - 12;
        assert_eq!(&data[end + 4..end + 8], b"IEND");
        let mut out = data[..end].to_vec();
        out.extend_from_slice(&chunk(kind, body));
        out.extend_from_slice(&data[end..]);
        out
    }

    fn ihdr(width: u32, height: u32, depth: u8, color: u8, interlace: u8) -> Vec<u8> {
        let mut body = Vec::with_capacity(13);
        body.extend_from_slice(&width.to_be_bytes());
        body.extend_from_slice(&height.to_be_bytes());
        body.extend_from_slice(&[depth, color, 0, 0, interlace]);
        let mut out = SIGNATURE.to_vec();
        out.extend_from_slice(&chunk(b"IHDR", &body));
        out
    }

    fn decoded(data: &[u8]) -> (png::ColorType, Vec<u8>) {
        let decoder = png::Decoder::new(std::io::Cursor::new(data));
        let mut reader = decoder.read_info().unwrap();
        let size = reader.output_buffer_size().unwrap();
        let mut pixels = vec![0u8; size];
        reader.next_frame(&mut pixels).unwrap();
        (reader.info().color_type, pixels)
    }

    #[test]
    fn validates_and_roundtrips_rgb_and_rgba() {
        for color in [Color::Rgb, Color::Rgba] {
            let pixels = pixel_bytes(7, 5, color);
            let data = encode(7, 5, color, &pixels, true);
            validate(&data, [7, 5]).unwrap();
            let reencoded = canonical(&data, [7, 5]).unwrap();
            validate(&reencoded, [7, 5]).unwrap();
            let (decoded_color, decoded_pixels) = decoded(&reencoded);
            assert_eq!(decoded_color, color.png());
            assert_eq!(decoded_pixels, pixels);
            assert_eq!(canonical(&reencoded, [7, 5]).unwrap(), reencoded);
            assert!(reencoded.windows(4).any(|window| window == b"sRGB"));
        }
    }

    #[test]
    fn dimensions_must_match_exactly() {
        let pixels = pixel_bytes(4, 4, Color::Rgba);
        let data = encode(4, 4, Color::Rgba, &pixels, false);
        assert!(validate(&data, [4, 4]).is_ok());
        assert!(validate(&data, [5, 4]).is_err());
        assert!(validate(&data, [4, 5]).is_err());
    }

    #[test]
    fn trailing_bytes_are_rejected() {
        let pixels = pixel_bytes(4, 4, Color::Rgba);
        let mut data = encode(4, 4, Color::Rgba, &pixels, false);
        data.push(0);
        assert!(validate(&data, [4, 4]).is_err());
    }

    #[test]
    fn truncated_and_crc_damaged_streams_are_rejected() {
        let pixels = pixel_bytes(8, 8, Color::Rgba);
        let data = encode(8, 8, Color::Rgba, &pixels, false);
        assert!(validate(&data[..data.len() - 4], [8, 8]).is_err());
        assert!(validate(&data[..data.len() / 2], [8, 8]).is_err());

        let mut damaged = data.clone();
        let idat = damaged
            .windows(4)
            .position(|window| window == b"IDAT")
            .expect("IDAT");
        let body = idat + 4;
        damaged[body] ^= 0xff;
        assert!(validate(&damaged, [8, 8]).is_err());

        let mut crc_damaged = data;
        let iend = crc_damaged.len() - 12;
        crc_damaged[iend + 8] ^= 0xff;
        assert!(validate(&crc_damaged, [8, 8]).is_err());
    }

    #[test]
    fn zlib_checksum_damage_is_rejected() {
        let pixels = pixel_bytes(8, 8, Color::Rgba);
        let data = encode(8, 8, Color::Rgba, &pixels, false);
        let mut damaged = data.clone();
        let mut pos = SIGNATURE.len();
        let mut last = None;
        while pos < damaged.len() {
            let len = u32::from_be_bytes(damaged[pos..pos + 4].try_into().unwrap()) as usize;
            if &damaged[pos + 4..pos + 8] == b"IDAT" {
                last = Some(pos);
            }
            pos += 12 + len;
        }
        let pos = last.expect("IDAT");
        let len = u32::from_be_bytes(damaged[pos..pos + 4].try_into().unwrap()) as usize;
        let body = pos + 8;
        damaged[body + len - 1] ^= 0xff;
        let crc = crc32(&[&damaged[pos + 4..pos + 8], &damaged[body..body + len]]);
        damaged[body + len..body + len + 4].copy_from_slice(&crc.to_be_bytes());
        assert!(validate(&damaged, [8, 8]).is_err());
        assert!(validate(&data, [8, 8]).is_ok());
    }

    #[test]
    fn unknown_and_unsupported_chunks_are_rejected() {
        let pixels = pixel_bytes(4, 4, Color::Rgba);
        let data = encode(4, 4, Color::Rgba, &pixels, false);

        let critical = insert_after_ihdr(&data, b"ZZZZ", b"payload");
        assert!(validate(&critical, [4, 4]).is_err());

        let ancillary = insert_after_ihdr(&data, b"aaAa", b"payload");
        assert!(validate(&ancillary, [4, 4]).is_err());

        let animation = insert_after_ihdr(&data, b"acTL", &[0, 0, 0, 1, 0, 0, 0, 0]);
        assert!(validate(&animation, [4, 4]).is_err());

        let profile = insert_after_ihdr(&data, b"iCCP", b"name\0\0payload");
        assert!(validate(&profile, [4, 4]).is_err());

        let transparency = insert_after_ihdr(&data, b"tRNS", &[0, 1, 2, 3, 4, 5]);
        assert!(validate(&transparency, [4, 4]).is_err());
    }

    #[test]
    fn metadata_after_image_data_is_rejected() {
        let pixels = pixel_bytes(4, 4, Color::Rgba);
        let data = encode(4, 4, Color::Rgba, &pixels, false);
        let late = insert_before_iend(&data, b"tEXt", b"key\0value");
        assert!(validate(&late, [4, 4]).is_err());
    }

    #[test]
    fn canonical_strips_text_without_changing_pixels() {
        let pixels = pixel_bytes(9, 3, Color::Rgba);
        let data = encode(9, 3, Color::Rgba, &pixels, false);
        let text = insert_after_ihdr(&data, b"tEXt", b"render\0worker 7");
        validate(&text, [9, 3]).unwrap();

        let reencoded = canonical(&text, [9, 3]).unwrap();
        validate(&reencoded, [9, 3]).unwrap();
        assert!(!contains(&reencoded, b"tEXt"));
        assert_eq!(decoded(&reencoded).1, pixels);
    }

    fn contains(data: &[u8], needle: &[u8]) -> bool {
        data.windows(needle.len()).any(|window| window == needle)
    }

    #[test]
    fn unsupported_color_profiles_are_rejected() {
        let palette = ihdr(4, 4, 8, 3, 0);
        let interlaced = ihdr(4, 4, 8, 6, 1);
        let sixteen_bit = ihdr(4, 4, 16, 6, 0);
        assert!(validate(&palette, [4, 4]).is_err());
        assert!(validate(&interlaced, [4, 4]).is_err());
        assert!(validate(&sixteen_bit, [4, 4]).is_err());

        let mut gray = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut gray, 4, 4);
            encoder.set_color(png::ColorType::Grayscale);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder.write_header().unwrap();
            writer.write_image_data(&[7; 16]).unwrap();
        }
        assert!(validate(&gray, [4, 4]).is_err());
    }

    #[test]
    fn oversized_pixel_count_fails_before_decoding() {
        let header = ihdr(65_536, 65_536, 8, 6, 0);
        assert!(validate(&header, [65_536, 65_536]).is_err());
        let wide = ihdr(65_537, 1, 8, 6, 0);
        assert!(validate(&wide, [65_537, 1]).is_err());
    }

    #[test]
    fn metadata_is_bounded() {
        let pixels = pixel_bytes(2, 2, Color::Rgba);
        let data = encode(2, 2, Color::Rgba, &pixels, false);
        let mut body = b"k\0".to_vec();
        body.resize(MAX_METADATA_BYTES + 1, b'a');
        let bomb = insert_after_ihdr(&data, b"tEXt", &body);
        assert!(validate(&bomb, [2, 2]).is_err());
    }

    #[test]
    fn identical_images_have_no_error() {
        for color in [Color::Rgb, Color::Rgba] {
            let pixels = pixel_bytes(5, 4, color);
            let reference = encode(5, 4, color, &pixels, false);
            let candidate = encode(5, 4, color, &pixels, true);
            let metrics = compare(&reference, &candidate, [5, 4]).unwrap();
            assert_eq!(
                metrics,
                Metrics {
                    mae_milli: 0,
                    max: 0,
                    p99_99: 0,
                    outliers_gt32: 0,
                }
            );
            assert!(metrics.acceptable());
        }
    }

    #[test]
    fn mean_error_is_ceil_in_thousandths() {
        let reference = [10, 20, 30, 40, 50, 60, 70, 80];
        let candidate = [11, 20, 30, 40, 50, 60, 70, 83];
        let reference = encode(2, 1, Color::Rgba, &reference, false);
        let candidate = encode(2, 1, Color::Rgba, &candidate, false);
        assert_eq!(
            compare(&reference, &candidate, [2, 1]).unwrap(),
            Metrics {
                mae_milli: 500,
                max: 3,
                p99_99: 3,
                outliers_gt32: 0,
            }
        );

        let reference = encode(1, 1, Color::Rgb, &[0, 0, 0], false);
        let candidate = encode(1, 1, Color::Rgb, &[1, 0, 0], false);
        assert_eq!(
            compare(&reference, &candidate, [1, 1]).unwrap(),
            Metrics {
                mae_milli: 334,
                max: 1,
                p99_99: 1,
                outliers_gt32: 0,
            }
        );
    }

    #[test]
    fn alpha_samples_are_counted() {
        let reference = encode(1, 1, Color::Rgba, &[10, 20, 30, 0], false);
        let candidate = encode(1, 1, Color::Rgba, &[10, 20, 30, 100], false);
        let metrics = compare(&reference, &candidate, [1, 1]).unwrap();
        assert_eq!(metrics.mae_milli, 25_000);
        assert_eq!(metrics.max, 100);
        assert!(!metrics.acceptable());
    }

    #[test]
    fn channel_layout_and_dimensions_must_match() {
        let rgb = encode(2, 2, Color::Rgb, &[0; 12], false);
        let rgba = encode(2, 2, Color::Rgba, &[0; 16], false);
        assert!(compare(&rgb, &rgba, [2, 2]).is_err());
        assert!(compare(&rgba, &rgb, [2, 2]).is_err());

        let small = encode(2, 2, Color::Rgba, &[0; 16], false);
        let wide = encode(3, 2, Color::Rgba, &[0; 24], false);
        assert!(compare(&small, &wide, [2, 2]).is_err());
        assert!(compare(&small, &small, [3, 2]).is_err());
    }

    #[test]
    fn preview_bounds_are_inclusive_and_conservative() {
        let reference = encode(2, 2, Color::Rgba, &[0; 16], false);
        let at_mae_limit = encode(2, 2, Color::Rgba, &[2; 16], false);
        let over_mae_limit = encode(2, 2, Color::Rgba, &[3; 16], false);
        assert_eq!(
            compare(&reference, &at_mae_limit, [2, 2]).unwrap(),
            Metrics {
                mae_milli: 2_000,
                max: 2,
                p99_99: 2,
                outliers_gt32: 0,
            }
        );
        assert!(
            compare(&reference, &at_mae_limit, [2, 2])
                .unwrap()
                .acceptable()
        );
        assert!(
            !compare(&reference, &over_mae_limit, [2, 2])
                .unwrap()
                .acceptable()
        );

        let reference = encode(8, 1, Color::Rgba, &[0; 32], false);
        let mut at_max_limit = [0u8; 32];
        at_max_limit[7] = 32;
        let mut over_max_limit = at_max_limit;
        over_max_limit[7] = 33;
        let at_max_limit = encode(8, 1, Color::Rgba, &at_max_limit, false);
        let over_max_limit = encode(8, 1, Color::Rgba, &over_max_limit, false);
        assert_eq!(
            compare(&reference, &at_max_limit, [8, 1]).unwrap(),
            Metrics {
                mae_milli: 1_000,
                max: 32,
                p99_99: 32,
                outliers_gt32: 0,
            }
        );
        assert!(
            compare(&reference, &at_max_limit, [8, 1])
                .unwrap()
                .acceptable()
        );
        let over = compare(&reference, &over_max_limit, [8, 1]).unwrap();
        assert_eq!(over.max, 33);
        assert!(!over.acceptable());
    }

    #[test]
    fn isolated_ray_ties_pass_but_broad_drift_does_not() {
        let pixels = vec![0; 100_000];
        let baseline = encode(250, 100, Color::Rgba, &pixels, false);
        let mut changed = pixels;
        let metrics = |data: &[u8]| {
            compare(
                &baseline,
                &encode(250, 100, Color::Rgba, data, false),
                [250, 100],
            )
            .unwrap()
        };
        changed[..10].fill(84);
        let m = metrics(&changed);
        assert_eq!(
            (m.mae_milli, m.max, m.p99_99, m.outliers_gt32),
            (9, 84, 0, 10)
        );
        assert!(m.acceptable());
        assert!(!m.passes(ba_protocol::farm::Calibration::Strict));
        changed[10] = 33;
        assert_eq!(metrics(&changed).p99_99, 33);
        assert!(!metrics(&changed).acceptable());
        changed.fill(3);
        assert!(!metrics(&changed).acceptable());
    }

    #[test]
    fn malformed_input_is_an_error() {
        let data = encode(2, 2, Color::Rgba, &[0; 16], false);
        assert!(compare(&data[..data.len() - 5], &data, [2, 2]).is_err());
    }
}
