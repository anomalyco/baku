//! Strict PNG validation for images returned by a render child, plus
//! a canonical lossless re-encoding for the home side.
//!
//! The accepted profile is deliberately small: 8-bit or 16-bit RGB or RGBA,
//! no interlacing, no palette, no transparency chunk, no animation. Blender's
//! sRGB profile is ignored (never decompressed) and dropped by the
//! decoder. Validation checks every chunk CRC and the exact end of the
//! stream, then fully decodes the pixels with the `png` crate.
//! Canonicalisation rewrites the same profile at the exact
//! same bit depth and channel layout with fixed encoder settings and no
//! ancillary metadata except a present `sRGB` intent; it never downconverts.
use anyhow::{Context, Result, bail, ensure};
use std::io;

/// 2.0/255 in normalized terms, expressed per sample in thousandths.
const MAE_MILLI_LIMIT: u32 = 2_000;
/// 32/255 in normalized terms, expressed per sample.
const MAX_SAMPLE_LIMIT: u8 = 32;
const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];

/// OpenEXR file magic bytes (`0x76, 0x2f, 0x31, 0x01`).
pub const EXR_MAGIC: [u8; 4] = [0x76, 0x2f, 0x31, 0x01];

fn exr_metadata(data: &[u8]) -> Result<exr::prelude::MetaData> {
    ensure!(
        data.len() >= 8 && data.starts_with(&EXR_MAGIC) && data[4] == 2,
        "invalid EXR header magic or version"
    );
    let meta = exr::prelude::MetaData::read_from_buffered(io::Cursor::new(data), true)
        .context("malformed EXR header")?;
    ensure!(!meta.headers.is_empty(), "EXR contains no headers");
    Ok(meta)
}

fn check_exr_headers(meta: &exr::prelude::MetaData, dimensions: Option<[u32; 2]>) -> Result<()> {
    let first = meta.headers[0].shared_attributes.display_window;
    let w = u32::try_from(first.size.x()).context("EXR width overflow")?;
    let h = u32::try_from(first.size.y()).context("EXR height overflow")?;
    ensure!(w > 0 && h > 0, "EXR dimensions must be non-zero");
    if let Some([ew, eh]) = dimensions {
        ensure!(
            w == ew && h == eh,
            "EXR dimensions mismatch: got {w}x{h}, expected {ew}x{eh}"
        );
    }
    for (idx, hdr) in meta.headers.iter().enumerate() {
        ensure!(!hdr.deep, "deep EXR layer {idx} is not supported");
        ensure!(
            hdr.shared_attributes.display_window == first,
            "EXR layer {idx} displayWindow mismatch"
        );
        let dw = hdr.data_window();
        let dw_w = u32::try_from(dw.size.x())
            .with_context(|| format!("EXR layer {idx} dataWindow width overflow"))?;
        let dw_h = u32::try_from(dw.size.y())
            .with_context(|| format!("EXR layer {idx} dataWindow height overflow"))?;
        ensure!(
            dw_w > 0 && dw_h > 0,
            "EXR layer {idx} has empty dataWindow"
        );
        if let Some([ew, eh]) = dimensions {
            ensure!(
                dw_w == ew && dw_h == eh,
                "EXR layer {idx} dataWindow mismatch: got {dw_w}x{dw_h}, expected {ew}x{eh}"
            );
        }
        ensure!(
            !hdr.channels.list.is_empty(),
            "EXR layer {idx} has no channels"
        );
    }
    Ok(())
}

/// Validate an OpenEXR header, its `displayWindow` and every layer's
/// `dataWindow` without decompressing pixel data (used by the worker outbox).
/// Farm units are always full-frame, so a supplied `dimensions` must match the
/// data window of every layer as well as the display window.
pub fn validate_exr_header(data: &[u8], dimensions: Option<[u32; 2]>) -> Result<()> {
    let meta = exr_metadata(data)?;
    check_exr_headers(&meta, dimensions)
}

/// Validate an OpenEXR header that must carry named layers: a multipart file,
/// a non-empty layer name, or dotted `layer.channel` names, matching
/// `ba_imaging::verify_exr`'s named-layer rule.
pub fn validate_exr_multilayer_header(data: &[u8], dimensions: Option<[u32; 2]>) -> Result<()> {
    let meta = exr_metadata(data)?;
    check_exr_headers(&meta, dimensions)?;
    let has_named_layers = meta.headers.len() > 1
        || meta.headers.iter().any(|hdr| {
            hdr.own_attributes
                .layer_name
                .as_ref()
                .is_some_and(|name| !name.as_slice().is_empty())
                || hdr
                    .channels
                    .list
                    .iter()
                    .any(|channel| channel.name.to_string().contains('.'))
        });
    ensure!(
        has_named_layers,
        "EXR is not a multi-layer or named-layer image"
    );
    Ok(())
}

type DecodedExr = exr::prelude::Image<
    exr::prelude::Layers<exr::prelude::AnyChannels<exr::prelude::FlatSamples>>,
>;

fn decode_exr(data: &[u8], dimensions: [u32; 2]) -> Result<DecodedExr> {
    use exr::prelude::{ReadChannels, ReadLayers};
    validate_exr_header(data, Some(dimensions))?;
    exr::prelude::read()
        .no_deep_data()
        .largest_resolution_level()
        .all_channels()
        .all_layers()
        .all_attributes()
        .pedantic()
        .from_buffered(io::Cursor::new(data))
        .context("decoding EXR frame")
}

/// Validate and fully decode a returned OpenEXR frame (single- or multi-layer).
pub fn validate_exr(data: &[u8], dimensions: [u32; 2]) -> Result<()> {
    decode_exr(data, dimensions).map(|_| ())
}

fn compare_exr(reference: &[u8], candidate: &[u8], dimensions: [u32; 2]) -> Result<Metrics> {
    let r = decode_exr(reference, dimensions).context("decoding the reference EXR")?;
    let c = decode_exr(candidate, dimensions).context("decoding the candidate EXR")?;
    ensure!(
        r.layer_data.len() == c.layer_data.len(),
        "reference and candidate EXR layer counts differ"
    );
    let mut histogram = [0u64; 256];
    let mut total = 0u128;
    let mut samples = 0u64;
    for (rl, cl) in r.layer_data.iter().zip(&c.layer_data) {
        ensure!(
            rl.attributes.layer_name == cl.attributes.layer_name
                && rl.size == cl.size
                && rl.channel_data.list.len() == cl.channel_data.list.len(),
            "reference and candidate EXR layer layouts differ"
        );
        for (rc, cc) in rl.channel_data.list.iter().zip(&cl.channel_data.list) {
            ensure!(
                rc.name == cc.name
                    && std::mem::discriminant(&rc.sample_data) == std::mem::discriminant(&cc.sample_data),
                "reference and candidate EXR channel layouts differ"
            );
            for (a, b) in rc
                .sample_data
                .values_as_f32()
                .zip(cc.sample_data.values_as_f32())
            {
                let diff = if a.to_bits() == b.to_bits() {
                    0u8
                } else if !a.is_finite() || !b.is_finite() {
                    255u8
                } else {
                    // Normalize HDR differences relative to max(1, |ref|, |cand|) onto 0..=255.
                    let denom = 1.0f64.max(f64::from(a).abs()).max(f64::from(b).abs());
                    let rel = (f64::from(a) - f64::from(b)).abs() / denom;
                    (rel * 255.0).ceil().clamp(1.0, 255.0) as u8
                };
                total += u128::from(diff);
                histogram[diff as usize] += 1;
                samples += 1;
            }
        }
    }
    ensure!(samples > 0, "EXR contains no samples");
    let max = histogram.iter().rposition(|&n| n > 0).unwrap_or(0) as u8;
    let p99_99 = percentile(&histogram, u32::from(max), samples) as u8;
    let outliers_gt32 = histogram[usize::from(MAX_SAMPLE_LIMIT) + 1..]
        .iter()
        .sum::<u64>()
        .min(u64::from(u32::MAX)) as u32;
    let mae_milli = (total * 1000)
        .div_ceil(u128::from(samples))
        .min(u128::from(u32::MAX)) as u32;
    Ok(Metrics {
        mae_milli,
        max,
        p99_99,
        outliers_gt32,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Rgb8,
    Rgba8,
    Rgb16,
    Rgba16,
}

impl Format {
    /// Number of colour channels, including alpha for RGBA layouts.
    pub fn channels(self) -> u8 {
        match self {
            Self::Rgb8 | Self::Rgb16 => 3,
            Self::Rgba8 | Self::Rgba16 => 4,
        }
    }

    /// Bits stored per channel: 8 or 16.
    pub fn bit_depth(self) -> u8 {
        match self {
            Self::Rgb8 | Self::Rgba8 => 8,
            Self::Rgb16 | Self::Rgba16 => 16,
        }
    }

    fn bytes_per_sample(self) -> u64 {
        u64::from(self.bit_depth() / 8)
    }

    fn bytes_per_pixel(self) -> u64 {
        u64::from(self.channels()) * self.bytes_per_sample()
    }

    fn png_color(self) -> png::ColorType {
        match self {
            Self::Rgb8 | Self::Rgb16 => png::ColorType::Rgb,
            Self::Rgba8 | Self::Rgba16 => png::ColorType::Rgba,
        }
    }

    fn png_depth(self) -> png::BitDepth {
        match self {
            Self::Rgb8 | Self::Rgba8 => png::BitDepth::Eight,
            Self::Rgb16 | Self::Rgba16 => png::BitDepth::Sixteen,
        }
    }

    /// Native code-value span divided by the 8-bit span (1 or 257).
    fn sample_scale(self) -> u64 {
        match self {
            Self::Rgb8 | Self::Rgba8 => 1,
            Self::Rgb16 | Self::Rgba16 => 257,
        }
    }
}

/// Canonical shape and format of a validated returned image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageInfo {
    pub width: u32,
    pub height: u32,
    pub format: Format,
}

#[derive(Clone, Copy, Debug)]
struct Header {
    width: u32,
    height: u32,
    format: Format,
    srgb: Option<u8>,
}

struct Decoded {
    width: u32,
    height: u32,
    format: Format,
    srgb: Option<u8>,
    /// Raw PNG sample bytes, big-endian for 16-bit layouts.
    pixels: Vec<u8>,
}

/// Validate a complete PNG and require its decoded dimensions to match.
pub fn validate(data: &[u8], dimensions: [u32; 2]) -> Result<()> {
    decode(data, dimensions).map(|_| ())
}

/// Validate a complete PNG and report its exact channel layout and bit depth.
pub fn inspect(data: &[u8], dimensions: [u32; 2]) -> Result<ImageInfo> {
    let decoded = decode(data, dimensions)?;
    Ok(ImageInfo {
        width: decoded.width,
        height: decoded.height,
        format: decoded.format,
    })
}

/// Validate and deterministically re-encode the image without lossy
/// conversions: the sample values and channel count are preserved, while
/// unrelated text, time, physical-size and unknown chunks are removed.
pub fn canonical(data: &[u8], dimensions: [u32; 2]) -> Result<Vec<u8>> {
    if data.starts_with(&EXR_MAGIC) {
        validate_exr(data, dimensions)?;
        return Ok(data.to_vec());
    }
    let decoded = decode(data, dimensions)?;
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, decoded.width, decoded.height);
        encoder.set_color(decoded.format.png_color());
        encoder.set_depth(decoded.format.png_depth());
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
    let bytes = out;
    scan(&bytes, dimensions).context("canonical PNG failed its own validation")?;
    Ok(bytes)
}

/// Sample error between two canonical images of the same shape.
///
/// Sixteen-bit samples are compared at full precision, then reported
/// conservatively on the same normalized 8-bit-equivalent scale as the
/// calibration thresholds: `mae_milli` is the mean absolute per-sample error
/// in thousandths of one 8-bit sample, rounded up so a non-zero error never
/// reads as perfect; `max` and `p99_99` are the corresponding per-sample
/// errors in 0..255 units, rounded up to the next whole unit. When both images
/// are RGBA every statistic includes the alpha samples.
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
/// the same strict profile as `validate`; channel layout and
/// bit depth are not interchangeable, and alpha differences count when both
/// carry alpha.
pub fn compare(reference: &[u8], candidate: &[u8], dimensions: [u32; 2]) -> Result<Metrics> {
    match (reference.starts_with(&EXR_MAGIC), candidate.starts_with(&EXR_MAGIC)) {
        (true, true) => return compare_exr(reference, candidate, dimensions),
        (true, false) | (false, true) => bail!("reference and candidate image formats differ (EXR vs PNG)"),
        (false, false) => {}
    }
    let reference = decode(reference, dimensions).context("decoding the reference PNG")?;
    let candidate = decode(candidate, dimensions).context("decoding the candidate PNG")?;
    ensure!(
        reference.width == candidate.width && reference.height == candidate.height,
        "reference and candidate dimensions differ"
    );
    ensure!(
        reference.format == candidate.format,
        "reference and candidate PNG formats differ; channel layout and bit depth are not interchangeable"
    );
    ensure!(
        !reference.pixels.is_empty() && reference.pixels.len() == candidate.pixels.len(),
        "reference and candidate sample counts differ"
    );

    let format = reference.format;
    let scale = format.sample_scale();
    let samples = reference.pixels.len() as u64 / format.bytes_per_sample();
    // Rounding up is monotonic, so percentiles and maxima need only 256
    // bins even for 16-bit input. Accumulate the mean before rounding.
    let mut histogram = [0u64; 256];
    let mut total = 0u128;
    let mut record = |difference: u16| {
        total += u128::from(difference);
        histogram[u64::from(difference).div_ceil(scale) as usize] += 1;
    };
    if format.bit_depth() == 8 {
        for (&a, &b) in reference.pixels.iter().zip(&candidate.pixels) {
            record(u16::from(a.abs_diff(b)));
        }
    } else {
        for (&a, &b) in reference
            .pixels
            .as_chunks::<2>()
            .0
            .iter()
            .zip(candidate.pixels.as_chunks::<2>().0)
        {
            record(u16::from_be_bytes(a).abs_diff(u16::from_be_bytes(b)));
        }
    }

    let max = histogram
        .iter()
        .rposition(|&count| count != 0)
        .context("empty image")? as u8;
    Ok(Metrics {
        mae_milli: (total * 1000).div_ceil(u128::from(samples) * u128::from(scale)) as u32,
        max,
        p99_99: percentile(&histogram, u32::from(max), samples) as u8,
        outliers_gt32: histogram[usize::from(MAX_SAMPLE_LIMIT) + 1..]
            .iter()
            .sum::<u64>()
            .try_into()
            .context("outlier count overflow")?,
    })
}

// Discard exactly floor(N/10000) highest samples; for N < 10000 use max.
fn percentile(histogram: &[u64], max: u32, samples: u64) -> u32 {
    let mut tail = samples / 10_000;
    let mut value = max;
    while value > 0 && histogram[value as usize] <= tail {
        tail -= histogram[value as usize];
        value -= 1;
    }
    value
}

fn decode(data: &[u8], dimensions: [u32; 2]) -> Result<Decoded> {
    let header = scan(data, dimensions)?;

    let mut options = png::DecodeOptions::default();
    options.set_ignore_adler32(false);
    options.set_ignore_crc(false);
    options.set_skip_ancillary_crc_failures(false);
    options.set_ignore_text_chunk(true);
    options.set_ignore_iccp_chunk(true);
    let mut decoder = png::Decoder::new_with_options(io::Cursor::new(data), options);
    decoder.set_limits(png::Limits { bytes: usize::MAX });
    let mut reader = decoder.read_info().context("decoding PNG header")?;
    {
        let info = reader.info();
        ensure!(
            info.width == header.width && info.height == header.height,
            "PNG decoder dimensions do not match the header"
        );
        ensure!(!info.interlaced, "interlaced PNG is unsupported");
        ensure!(
            info.bit_depth == header.format.png_depth(),
            "PNG bit depth changed during decoding"
        );
        ensure!(
            info.color_type == header.format.png_color(),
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
        .and_then(|n| n.checked_mul(header.format.bytes_per_pixel() as usize))
        .context("PNG size overflow")?;
    let size = reader
        .output_buffer_size()
        .context("PNG output buffer is too large")?;
    ensure!(size == expected, "PNG decoder output size is unexpected");
    let mut pixels = Vec::new();
    pixels.try_reserve_exact(size)?;
    pixels.resize(size, 0);
    let frame = reader
        .next_frame(&mut pixels)
        .context("decoding PNG pixels")?;
    ensure!(
        frame.width == header.width
            && frame.height == header.height
            && frame.color_type == header.format.png_color()
            && frame.bit_depth == header.format.png_depth()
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
        format: header.format,
        srgb: header.srgb,
        pixels,
    })
}

fn scan(data: &[u8], dimensions: [u32; 2]) -> Result<Header> {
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
    let mut icc = false;

    while pos < data.len() {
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
                    i32::try_from(width).is_ok() && i32::try_from(height).is_ok(),
                    "invalid PNG dimensions"
                );
                let format = match (body[8], body[9]) {
                    (8, 2) => Format::Rgb8,
                    (8, 6) => Format::Rgba8,
                    (16, 2) => Format::Rgb16,
                    (16, 6) => Format::Rgba16,
                    (8 | 16, _) => bail!("PNG colour type is unsupported"),
                    _ => bail!("PNG bit depth is unsupported"),
                };
                ensure!(
                    body[10] == 0 && body[11] == 0 && body[12] == 0,
                    "PNG compression, filter or interlace method is unsupported"
                );
                header = Some(Header {
                    width,
                    height,
                    format,
                    srgb: None,
                });
            }
            b"IDAT" => {
                header.context("PNG IDAT precedes IHDR")?;
                ensure!(!seen_iend, "PNG IDAT follows IEND");
                seen_idat = true;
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

fn srgb_intent(value: u8) -> png::SrgbRenderingIntent {
    match value {
        0 => png::SrgbRenderingIntent::Perceptual,
        1 => png::SrgbRenderingIntent::RelativeColorimetric,
        2 => png::SrgbRenderingIntent::Saturation,
        _ => png::SrgbRenderingIntent::AbsoluteColorimetric,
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

    fn pixel_bytes(width: u32, height: u32, format: Format) -> Vec<u8> {
        let len = width as usize
            * height as usize
            * format.channels() as usize
            * (format.bit_depth() / 8) as usize;
        (0..len)
            .map(|index| {
                if format.bit_depth() == 8 {
                    (index * 37 % 251) as u8
                } else {
                    (index * 7919 % 65521) as u8
                }
            })
            .collect()
    }

    fn encode(width: u32, height: u32, format: Format, data: &[u8], srgb: bool) -> Vec<u8> {
        let mut out = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut out, width, height);
            encoder.set_color(format.png_color());
            encoder.set_depth(format.png_depth());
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

    fn decoded(data: &[u8]) -> (png::ColorType, png::BitDepth, Vec<u8>) {
        let decoder = png::Decoder::new(std::io::Cursor::new(data));
        let mut reader = decoder.read_info().unwrap();
        let size = reader.output_buffer_size().unwrap();
        let mut pixels = vec![0u8; size];
        reader.next_frame(&mut pixels).unwrap();
        (reader.info().color_type, reader.info().bit_depth, pixels)
    }

    #[test]
    fn validates_and_roundtrips_all_supported_formats() {
        for format in [Format::Rgb8, Format::Rgba8, Format::Rgb16, Format::Rgba16] {
            let pixels = pixel_bytes(7, 5, format);
            let data = encode(7, 5, format, &pixels, true);
            validate(&data, [7, 5]).unwrap();
            let info = inspect(&data, [7, 5]).unwrap();
            assert_eq!(info.width, 7);
            assert_eq!(info.height, 5);
            assert_eq!(info.format, format);
            let reencoded = canonical(&data, [7, 5]).unwrap();
            validate(&reencoded, [7, 5]).unwrap();
            assert_eq!(inspect(&reencoded, [7, 5]).unwrap().format, format);
            let (decoded_color, depth, decoded_pixels) = decoded(&reencoded);
            assert_eq!(decoded_color, format.png_color());
            assert_eq!(depth, format.png_depth());
            assert_eq!(decoded_pixels, pixels);
            assert_eq!(canonical(&reencoded, [7, 5]).unwrap(), reencoded);
            assert!(reencoded.windows(4).any(|window| window == b"sRGB"));
        }
    }

    #[test]
    fn sixteen_bit_canonical_preserves_high_byte_precision_and_metadata_rules() {
        let mut pixels = pixel_bytes(4, 2, Format::Rgb16);
        pixels[0] = 0x12;
        pixels[1] = 0x34;
        let data = encode(4, 2, Format::Rgb16, &pixels, false);
        let text = insert_after_ihdr(&data, b"tEXt", b"render\0worker 16");
        validate(&text, [4, 2]).unwrap();
        let reencoded = canonical(&text, [4, 2]).unwrap();
        assert!(!contains(&reencoded, b"tEXt"));
        assert_eq!(reencoded[24], 16);
        assert_eq!(reencoded[25], 2);
        let (_, depth, decoded_pixels) = decoded(&reencoded);
        assert_eq!(depth, png::BitDepth::Sixteen);
        assert_eq!(decoded_pixels, pixels);
    }

    #[test]
    fn dimensions_must_match_exactly() {
        let pixels = pixel_bytes(4, 4, Format::Rgba8);
        let data = encode(4, 4, Format::Rgba8, &pixels, false);
        assert!(validate(&data, [4, 4]).is_ok());
        assert!(validate(&data, [5, 4]).is_err());
        assert!(validate(&data, [4, 5]).is_err());
    }

    #[test]
    fn trailing_bytes_are_rejected() {
        let pixels = pixel_bytes(4, 4, Format::Rgba8);
        let mut data = encode(4, 4, Format::Rgba8, &pixels, false);
        data.push(0);
        assert!(validate(&data, [4, 4]).is_err());
    }

    #[test]
    fn truncated_and_crc_damaged_streams_are_rejected() {
        let pixels = pixel_bytes(8, 8, Format::Rgba8);
        let data = encode(8, 8, Format::Rgba8, &pixels, false);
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
        let pixels = pixel_bytes(8, 8, Format::Rgba8);
        let data = encode(8, 8, Format::Rgba8, &pixels, false);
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
        let pixels = pixel_bytes(4, 4, Format::Rgba8);
        let data = encode(4, 4, Format::Rgba8, &pixels, false);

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
        let pixels = pixel_bytes(4, 4, Format::Rgba8);
        let data = encode(4, 4, Format::Rgba8, &pixels, false);
        let late = insert_before_iend(&data, b"tEXt", b"key\0value");
        assert!(validate(&late, [4, 4]).is_err());
    }

    #[test]
    fn canonical_strips_text_without_changing_pixels() {
        let pixels = pixel_bytes(9, 3, Format::Rgba8);
        let data = encode(9, 3, Format::Rgba8, &pixels, false);
        let text = insert_after_ihdr(&data, b"tEXt", b"render\0worker 7");
        validate(&text, [9, 3]).unwrap();

        let reencoded = canonical(&text, [9, 3]).unwrap();
        validate(&reencoded, [9, 3]).unwrap();
        assert!(!contains(&reencoded, b"tEXt"));
        assert_eq!(decoded(&reencoded).2, pixels);
    }

    fn contains(data: &[u8], needle: &[u8]) -> bool {
        data.windows(needle.len()).any(|window| window == needle)
    }

    #[test]
    fn unsupported_color_profiles_are_rejected() {
        let palette = ihdr(4, 4, 8, 3, 0);
        let interlaced = ihdr(4, 4, 8, 6, 1);
        let four_bit = ihdr(4, 4, 4, 6, 0);
        assert!(validate(&palette, [4, 4]).is_err());
        assert!(validate(&interlaced, [4, 4]).is_err());
        assert!(validate(&four_bit, [4, 4]).is_err());

        for depth in [png::BitDepth::Eight, png::BitDepth::Sixteen] {
            let bytes = if depth == png::BitDepth::Eight {
                16
            } else {
                32
            };
            let mut gray = Vec::new();
            {
                let mut encoder = png::Encoder::new(&mut gray, 4, 4);
                encoder.set_color(png::ColorType::Grayscale);
                encoder.set_depth(depth);
                let mut writer = encoder.write_header().unwrap();
                writer.write_image_data(&vec![7; bytes]).unwrap();
            }
            assert!(validate(&gray, [4, 4]).is_err());
        }
    }

    #[test]
    fn incomplete_large_headers_are_rejected() {
        let header = ihdr(65_536, 65_536, 8, 6, 0);
        assert!(validate(&header, [65_536, 65_536]).is_err());
        let wide = ihdr(65_537, 1, 8, 6, 0);
        assert!(validate(&wide, [65_537, 1]).is_err());
    }

    #[test]
    fn large_text_metadata_is_skipped() {
        let pixels = pixel_bytes(2, 2, Format::Rgba8);
        let data = encode(2, 2, Format::Rgba8, &pixels, false);
        let mut body = b"k\0".to_vec();
        body.resize((1 << 20) + 1, b'a');
        let tagged = insert_after_ihdr(&data, b"tEXt", &body);
        assert_eq!(
            canonical(&tagged, [2, 2]).unwrap(),
            canonical(&data, [2, 2]).unwrap()
        );
    }

    #[test]
    fn identical_images_have_no_error() {
        for format in [Format::Rgb8, Format::Rgba8, Format::Rgb16, Format::Rgba16] {
            let pixels = pixel_bytes(5, 4, format);
            let reference = encode(5, 4, format, &pixels, false);
            let candidate = encode(5, 4, format, &pixels, true);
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
        let reference = encode(2, 1, Format::Rgba8, &reference, false);
        let candidate = encode(2, 1, Format::Rgba8, &candidate, false);
        assert_eq!(
            compare(&reference, &candidate, [2, 1]).unwrap(),
            Metrics {
                mae_milli: 500,
                max: 3,
                p99_99: 3,
                outliers_gt32: 0,
            }
        );

        let reference = encode(1, 1, Format::Rgb8, &[0, 0, 0], false);
        let candidate = encode(1, 1, Format::Rgb8, &[1, 0, 0], false);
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
        let reference = encode(1, 1, Format::Rgba8, &[10, 20, 30, 0], false);
        let candidate = encode(1, 1, Format::Rgba8, &[10, 20, 30, 100], false);
        let metrics = compare(&reference, &candidate, [1, 1]).unwrap();
        assert_eq!(metrics.mae_milli, 25_000);
        assert_eq!(metrics.max, 100);
        assert!(!metrics.acceptable());
    }

    #[test]
    fn channel_layout_and_dimensions_must_match() {
        let rgb = encode(2, 2, Format::Rgb8, &[0; 12], false);
        let rgba = encode(2, 2, Format::Rgba8, &[0; 16], false);
        assert!(compare(&rgb, &rgba, [2, 2]).is_err());
        assert!(compare(&rgba, &rgb, [2, 2]).is_err());

        let small = encode(2, 2, Format::Rgba8, &[0; 16], false);
        let wide = encode(3, 2, Format::Rgba8, &[0; 24], false);
        assert!(compare(&small, &wide, [2, 2]).is_err());
        assert!(compare(&small, &small, [3, 2]).is_err());

        let rgb16 = encode(2, 2, Format::Rgb16, &[0; 24], false);
        let rgba16 = encode(2, 2, Format::Rgba16, &[0; 32], false);
        assert!(compare(&rgb, &rgb16, [2, 2]).is_err());
        assert!(compare(&rgb16, &rgb, [2, 2]).is_err());
        assert!(compare(&rgb16, &rgba16, [2, 2]).is_err());
        assert!(compare(&rgba, &rgba16, [2, 2]).is_err());
    }

    #[test]
    fn preview_bounds_are_inclusive_and_conservative() {
        let reference = encode(2, 2, Format::Rgba8, &[0; 16], false);
        let at_mae_limit = encode(2, 2, Format::Rgba8, &[2; 16], false);
        let over_mae_limit = encode(2, 2, Format::Rgba8, &[3; 16], false);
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

        let reference = encode(8, 1, Format::Rgba8, &[0; 32], false);
        let mut at_max_limit = [0u8; 32];
        at_max_limit[7] = 32;
        let mut over_max_limit = at_max_limit;
        over_max_limit[7] = 33;
        let at_max_limit = encode(8, 1, Format::Rgba8, &at_max_limit, false);
        let over_max_limit = encode(8, 1, Format::Rgba8, &over_max_limit, false);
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

    fn encode_samples16(width: u32, height: u32, format: Format, samples: &[u16]) -> Vec<u8> {
        let bytes: Vec<u8> = samples
            .iter()
            .flat_map(|sample| sample.to_be_bytes())
            .collect();
        encode(width, height, format, &bytes, false)
    }

    #[test]
    fn sixteen_bit_metrics_keep_full_precision_without_downconversion() {
        let zero = encode_samples16(1, 1, Format::Rgba16, &[0; 4]);
        let at = encode_samples16(1, 1, Format::Rgba16, &[514; 4]);
        assert_eq!(
            compare(&zero, &at, [1, 1]).unwrap(),
            Metrics {
                mae_milli: 2_000,
                max: 2,
                p99_99: 2,
                outliers_gt32: 0,
            }
        );
        assert!(compare(&zero, &at, [1, 1]).unwrap().acceptable());
        let over = encode_samples16(1, 1, Format::Rgba16, &[515; 4]);
        let metrics = compare(&zero, &over, [1, 1]).unwrap();
        assert_eq!(metrics.mae_milli, 2_004);
        assert_eq!(metrics.max, 3);
        assert!(!metrics.acceptable());

        let zero_tail = encode_samples16(8, 1, Format::Rgba16, &[0; 32]);
        let mut samples = vec![0u16; 32];
        samples[3] = 8_224;
        let at = encode_samples16(8, 1, Format::Rgba16, &samples);
        let metrics = compare(&zero_tail, &at, [8, 1]).unwrap();
        assert_eq!(
            (
                metrics.mae_milli,
                metrics.max,
                metrics.p99_99,
                metrics.outliers_gt32
            ),
            (1_000, 32, 32, 0)
        );
        assert!(metrics.acceptable());
        assert!(metrics.passes(ba_protocol::farm::Calibration::Strict));

        samples[3] = 8_225;
        let over = encode_samples16(8, 1, Format::Rgba16, &samples);
        let metrics = compare(&zero_tail, &over, [8, 1]).unwrap();
        assert_eq!(
            (metrics.max, metrics.p99_99, metrics.outliers_gt32),
            (33, 33, 1)
        );
        assert!(!metrics.acceptable());
        assert!(!metrics.passes(ba_protocol::farm::Calibration::Strict));

        // A one-code 16-bit difference is not silently rounded to zero.
        let tiny = encode_samples16(1, 1, Format::Rgba16, &[1, 0, 0, 0]);
        let metrics = compare(&zero, &tiny, [1, 1]).unwrap();
        assert_eq!((metrics.max, metrics.p99_99), (1, 1));
        assert_eq!(metrics.mae_milli, 1);
    }

    #[test]
    fn alpha_samples_are_counted_at_sixteen_bits() {
        let reference = encode_samples16(1, 1, Format::Rgba16, &[10, 20, 30, 0]);
        let candidate = encode_samples16(1, 1, Format::Rgba16, &[10, 20, 30, 25_700]);
        let metrics = compare(&reference, &candidate, [1, 1]).unwrap();
        assert_eq!(metrics.mae_milli, 25_000);
        assert_eq!(metrics.max, 100);
        assert!(!metrics.acceptable());
    }

    #[test]
    fn isolated_ray_ties_pass_but_broad_drift_does_not() {
        let pixels = vec![0; 100_000];
        let baseline = encode(250, 100, Format::Rgba8, &pixels, false);
        let mut changed = pixels;
        let metrics = |data: &[u8]| {
            compare(
                &baseline,
                &encode(250, 100, Format::Rgba8, data, false),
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
        let data = encode(2, 2, Format::Rgba8, &[0; 16], false);
        assert!(compare(&data[..data.len() - 5], &data, [2, 2]).is_err());
    }

    type TestExrLayer =
        exr::prelude::Layer<exr::prelude::AnyChannels<exr::prelude::FlatSamples>>;

    fn exr_layer(name: Option<&str>, origin: [i32; 2], data: [u32; 2]) -> TestExrLayer {
        use exr::prelude::{
            AnyChannel, AnyChannels, Encoding, FlatSamples, Layer, LayerAttributes, SmallVec, Text,
            Vec2,
        };
        let count = (data[0] as usize) * (data[1] as usize);
        let mut chans: SmallVec<[AnyChannel<FlatSamples>; 4]> = SmallVec::new();
        for channel in ["B", "G", "R"] {
            chans.push(AnyChannel::new(
                Text::from(channel),
                FlatSamples::F32(vec![0.5; count]),
            ));
        }
        let mut attrs = match name {
            Some(name) => LayerAttributes::named(Text::from(name)),
            None => LayerAttributes::default(),
        };
        attrs.layer_position = Vec2(origin[0], origin[1]);
        Layer::new(
            (data[0] as usize, data[1] as usize),
            attrs,
            Encoding::FAST_LOSSLESS,
            AnyChannels::sort(chans),
        )
    }

    fn exr_attributes(display: [u32; 2]) -> exr::prelude::ImageAttributes {
        use exr::prelude::{ImageAttributes, IntegerBounds};
        ImageAttributes::new(IntegerBounds::from_dimensions((
            display[0] as usize,
            display[1] as usize,
        )))
    }

    fn exr_single(display: [u32; 2], layer: TestExrLayer) -> Vec<u8> {
        use exr::prelude::{Image, WritableImage};
        let image = Image {
            attributes: exr_attributes(display),
            layer_data: layer,
        };
        let mut buf = io::Cursor::new(Vec::new());
        image.write().to_buffered(&mut buf).unwrap();
        buf.into_inner()
    }

    fn exr_multipart(display: [u32; 2], layers: Vec<TestExrLayer>) -> Vec<u8> {
        use exr::prelude::{Image, WritableImage};
        let image = Image::from_layers(exr_attributes(display), layers);
        let mut buf = io::Cursor::new(Vec::new());
        image.write().to_buffered(&mut buf).unwrap();
        buf.into_inner()
    }

    #[test]
    fn exr_header_accepts_single_named_and_multipart_layers() {
        let single = exr_single([4, 3], exr_layer(None, [0, 0], [4, 3]));
        validate_exr_header(&single, Some([4, 3])).unwrap();
        validate_exr_header(&single, None).unwrap();
        assert!(validate_exr_header(&single, Some([3, 4])).is_err());
        assert!(validate_exr_multilayer_header(&single, Some([4, 3])).is_err());

        let named = exr_single([4, 3], exr_layer(Some("ViewLayer.Combined"), [0, 0], [4, 3]));
        validate_exr_header(&named, Some([4, 3])).unwrap();
        validate_exr_multilayer_header(&named, Some([4, 3])).unwrap();
        assert!(validate_exr_multilayer_header(&named, Some([5, 3])).is_err());

        let multipart = exr_multipart(
            [4, 3],
            vec![
                exr_layer(Some("ViewLayer.Combined"), [0, 0], [4, 3]),
                exr_layer(Some("ViewLayer.Depth"), [0, 0], [4, 3]),
            ],
        );
        validate_exr_header(&multipart, Some([4, 3])).unwrap();
        validate_exr_multilayer_header(&multipart, Some([4, 3])).unwrap();
    }

    #[test]
    fn exr_header_checks_display_and_data_windows() {
        let other = exr_single([5, 3], exr_layer(None, [0, 0], [5, 3]));
        assert!(validate_exr_header(&other, None).is_ok());
        assert!(validate_exr_header(&other, Some([4, 3])).is_err());

        let cropped = exr_single([4, 3], exr_layer(None, [1, 1], [2, 1]));
        assert!(validate_exr_header(&cropped, None).is_ok());
        let err = validate_exr_header(&cropped, Some([4, 3])).unwrap_err();
        assert!(format!("{err:#}").contains("dataWindow mismatch"));

        let multipart_cropped = exr_multipart(
            [4, 3],
            vec![
                exr_layer(Some("ViewLayer.Combined"), [0, 0], [4, 3]),
                exr_layer(Some("ViewLayer.Depth"), [0, 0], [2, 3]),
            ],
        );
        let err = validate_exr_header(&multipart_cropped, Some([4, 3])).unwrap_err();
        assert!(format!("{err:#}").contains("dataWindow mismatch"));
    }

    #[test]
    fn exr_header_rejects_malformed_bytes() {
        let valid = exr_single([4, 3], exr_layer(None, [0, 0], [4, 3]));
        assert!(validate_exr_header(&[], None).is_err());
        assert!(validate_exr_multilayer_header(&[], None).is_err());

        let mut bad_magic = valid.clone();
        bad_magic[0] ^= 0xff;
        assert!(validate_exr_header(&bad_magic, Some([4, 3])).is_err());
        assert!(validate_exr_multilayer_header(&bad_magic, Some([4, 3])).is_err());

        let mut bad_version = valid.clone();
        bad_version[4] = 3;
        assert!(validate_exr_header(&bad_version, Some([4, 3])).is_err());

        assert!(validate_exr_header(&valid[..16], Some([4, 3])).is_err());
        assert!(validate_exr_multilayer_header(&valid[..16], Some([4, 3])).is_err());
    }
}
