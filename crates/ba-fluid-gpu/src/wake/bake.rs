//! Unlit linear AOV baking for the boat-wake surface.
//!
//! Each frame is written as a synchronized set of single-plane linear F32
//! OpenEXR images and non-interlaced grayscale 8-bit PNG previews. The EXR
//! images are the authoritative data: no light, exposure, tone mapping, gamma
//! or sRGB transfer is applied. The PNG previews are a direct linear
//! quantisation of the same planes (see [`HEIGHT_MIN_M`], [`HEIGHT_MAX_M`] and
//! the encode helpers below).
//!
//! Planes, all row-major with origin at the top-left:
//!
//! * `coverage` — dimensionless `[0, 1]`
//! * `bubble_opacity` — dimensionless `[0, 1]`
//! * `spray` — dimensionless `[0, 1]`
//! * `height` — signed metres
//! * `normal_x`, `normal_y`, `normal_z` — signed unit-normal components
//!
//! File layout:
//!
//! ```text
//! <out_dir>/
//!   exr/<plane>_<frame:04>.exr   single channel "Y", F32, uncompressed
//!   png/<plane>_<frame:04>.png   grayscale 8-bit, non-interlaced
//!   metadata.json                written last, after every frame succeeded
//! ```

use crate::wake::{WakeConfig, WakeFrame};
use crate::{FluidError, FluidResult};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// Subdirectory holding the linear F32 EXR sequence.
pub const EXR_DIR: &str = "exr";
/// Subdirectory holding the grayscale PNG8 preview sequence.
pub const PNG_DIR: &str = "png";
/// Sequence metadata file, published after all frames are written.
pub const METADATA_FILE: &str = "metadata.json";

/// Every written plane in output order.
pub const PLANE_NAMES: [&str; 7] = [
    "coverage",
    "bubble_opacity",
    "spray",
    "height",
    "normal_x",
    "normal_y",
    "normal_z",
];

/// PNG8 height encoding lower bound in metres.
pub const HEIGHT_MIN_M: f32 = -2.0;
/// PNG8 height encoding upper bound in metres.
pub const HEIGHT_MAX_M: f32 = 2.0;

/// Metadata written to `metadata.json` after a sequence completes.
///
/// The JSON object contains exactly these five fields:
/// `meters_per_px`, `transom_px` (`[x, y]`), `fps`, `frame_count` and
/// `seamless_loop`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WakeMetadata {
    /// World metres covered by one horizontal or vertical grid pixel.
    pub meters_per_px: f32,
    /// Transom (boat stern centreline) position in pixels, `[x, y]`.
    pub transom_px: [f32; 2],
    /// Frame rate of the written sequence.
    pub fps: f64,
    /// Number of consecutive frames, indexed `0..frame_count`.
    pub frame_count: u32,
    /// Whether frame `frame_count - 1` wraps directly to frame `0`.
    pub seamless_loop: bool,
}

/// Sequence timing and looping options.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SequenceOptions {
    /// Frame rate in frames per second; must be finite and positive.
    pub fps: f64,
    /// Number of frames to write; must be positive.
    pub frame_count: u32,
    /// Whether the sequence is a continuous loop without a duplicate end frame.
    pub seamless_loop: bool,
}

impl SequenceOptions {
    /// Build options, rejecting non-positive frame counts or invalid rates.
    pub fn new(fps: f64, frame_count: u32, seamless_loop: bool) -> FluidResult<Self> {
        let options = Self {
            fps,
            frame_count,
            seamless_loop,
        };
        options.validate()?;
        Ok(options)
    }

    /// Validate the options without writing anything.
    pub fn validate(&self) -> FluidResult<()> {
        if !self.fps.is_finite() || self.fps <= 0.0 {
            return Err(invalid("fps must be finite and positive"));
        }
        if self.frame_count == 0 {
            return Err(invalid("frame_count must be positive"));
        }
        Ok(())
    }
}

/// Linear `[0, 1]` float to PNG8 grayscale.
///
/// No gamma or transfer curve is applied: `round(clamp(v, 0, 1) * 255)`.
#[must_use]
pub fn encode_unit8(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Decode a linear PNG8 value back to `[0, 1]`.
#[must_use]
pub fn decode_unit8(code: u8) -> f32 {
    f32::from(code) / 255.0
}

/// Signed normal component `[-1, 1]` to PNG8 grayscale.
///
/// `round((clamp(n, -1, 1) * 0.5 + 0.5) * 255)`; zero maps to 128.
#[must_use]
pub fn encode_normal8(value: f32) -> u8 {
    ((value.clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round() as u8
}

/// Decode a PNG8 normal component back to `[-1, 1]`.
#[must_use]
pub fn decode_normal8(code: u8) -> f32 {
    (f32::from(code) / 255.0) * 2.0 - 1.0
}

/// Signed height in metres to PNG8 grayscale over
/// [`HEIGHT_MIN_M`, `HEIGHT_MAX_M`].
///
/// `round(clamp((h - HEIGHT_MIN_M) / (HEIGHT_MAX_M - HEIGHT_MIN_M), 0, 1) * 255)`.
#[must_use]
pub fn encode_height8(height_m: f32) -> u8 {
    let t = ((height_m - HEIGHT_MIN_M) / (HEIGHT_MAX_M - HEIGHT_MIN_M)).clamp(0.0, 1.0);
    (t * 255.0).round() as u8
}

/// Decode a PNG8 height code back to metres.
#[must_use]
pub fn decode_height8(code: u8) -> f32 {
    HEIGHT_MIN_M + (f32::from(code) / 255.0) * (HEIGHT_MAX_M - HEIGHT_MIN_M)
}

/// Timestamp in nanoseconds for zero-based `frame` at `fps`.
///
/// Uses `round(frame * 1e9 / fps)`, so 60 fps yields repeating 16,666,667 and
/// 16,666,666 ns steps.
pub fn frame_timestamp_ns(frame: u32, fps: f64) -> FluidResult<u64> {
    if !fps.is_finite() || fps <= 0.0 {
        return Err(invalid("fps must be finite and positive"));
    }
    let time = (f64::from(frame) * 1_000_000_000.0 / fps).round();
    if time >= u64::MAX as f64 {
        return Err(invalid("frame timestamp exceeds the nanosecond clock"));
    }
    Ok(time as u64)
}

/// Validate a wake frame against the configured grid dimensions.
pub fn validate_frame(config: &WakeConfig, frame: &WakeFrame) -> FluidResult<()> {
    let pixels = grid_len(config)?;
    for (name, values) in [
        ("coverage", &frame.coverage),
        ("bubble_opacity", &frame.bubble_opacity),
        ("spray", &frame.spray),
        ("height", &frame.height),
    ] {
        if values.len() != pixels {
            return Err(invalid(format!(
                "{name} has {} values, expected {pixels}",
                values.len()
            )));
        }
        if !values.iter().all(|value| value.is_finite()) {
            return Err(invalid(format!("{name} contains a non-finite value")));
        }
    }
    let normal_len = pixels
        .checked_mul(3)
        .ok_or_else(|| invalid("normal plane size overflow"))?;
    if frame.normal.len() != normal_len {
        return Err(invalid(format!(
            "normal has {} values, expected {normal_len}",
            frame.normal.len()
        )));
    }
    if !frame.normal.iter().all(|value| value.is_finite()) {
        return Err(invalid("normal contains a non-finite value"));
    }
    Ok(())
}

/// Path of the EXR plane file for `frame`.
#[must_use]
pub fn exr_path(out_dir: &Path, plane: &str, frame: u32) -> PathBuf {
    out_dir
        .join(EXR_DIR)
        .join(format!("{plane}_{frame:04}.exr"))
}

/// Path of the PNG8 plane file for `frame`.
#[must_use]
pub fn png_path(out_dir: &Path, plane: &str, frame: u32) -> PathBuf {
    out_dir
        .join(PNG_DIR)
        .join(format!("{plane}_{frame:04}.png"))
}

/// Path of `metadata.json`.
#[must_use]
pub fn metadata_path(out_dir: &Path) -> PathBuf {
    out_dir.join(METADATA_FILE)
}

/// Build the metadata record from the current configuration.
pub fn metadata(config: &WakeConfig, options: &SequenceOptions) -> FluidResult<WakeMetadata> {
    options.validate()?;
    grid_len(config)?;
    if !config.meters_per_px.is_finite() || config.meters_per_px <= 0.0 {
        return Err(invalid("meters_per_px must be finite and positive"));
    }
    if !config.transom_px.iter().all(|value| value.is_finite()) {
        return Err(invalid("transom_px must be finite"));
    }
    Ok(WakeMetadata {
        meters_per_px: config.meters_per_px,
        transom_px: config.transom_px,
        fps: options.fps,
        frame_count: options.frame_count,
        seamless_loop: options.seamless_loop,
    })
}

/// Write all seven EXR planes and seven PNG8 planes for one frame.
///
/// The frame is validated before any file is created. Every file is written
/// through a temporary file in its destination directory and atomically
/// renamed into place.
pub fn write_frame(
    out_dir: &Path,
    config: &WakeConfig,
    frame_index: u32,
    frame: &WakeFrame,
) -> FluidResult<()> {
    validate_frame(config, frame)?;
    let width = config.width as usize;
    let height = config.height as usize;

    let coverage = frame.coverage.as_slice();
    let bubble_opacity = frame.bubble_opacity.as_slice();
    let spray = frame.spray.as_slice();
    let height_m = frame.height.as_slice();
    let normal = frame.normal.as_slice();
    let pixels = normal.as_chunks::<3>().0;
    let normal_x: Vec<f32> = pixels.iter().map(|pixel| pixel[0]).collect();
    let normal_y: Vec<f32> = pixels.iter().map(|pixel| pixel[1]).collect();
    let normal_z: Vec<f32> = pixels.iter().map(|pixel| pixel[2]).collect();

    let exr = out_dir.join(EXR_DIR);
    let png = out_dir.join(PNG_DIR);
    fs::create_dir_all(&exr)?;
    fs::create_dir_all(&png)?;

    for (plane, data) in [
        ("coverage", coverage),
        ("bubble_opacity", bubble_opacity),
        ("spray", spray),
        ("height", height_m),
        ("normal_x", normal_x.as_slice()),
        ("normal_y", normal_y.as_slice()),
        ("normal_z", normal_z.as_slice()),
    ] {
        write_exr(&exr_path(out_dir, plane, frame_index), width, height, data)?;
    }

    for (plane, data, encoding) in [
        ("coverage", coverage, Encoding::Unit),
        ("bubble_opacity", bubble_opacity, Encoding::Unit),
        ("spray", spray, Encoding::Unit),
        ("height", height_m, Encoding::Height),
        ("normal_x", normal_x.as_slice(), Encoding::Normal),
        ("normal_y", normal_y.as_slice(), Encoding::Normal),
        ("normal_z", normal_z.as_slice(), Encoding::Normal),
    ] {
        let pixels: Vec<u8> = data.iter().map(|&value| encoding.encode(value)).collect();
        write_png8(
            &png_path(out_dir, plane, frame_index),
            width,
            height,
            &pixels,
        )?;
    }
    Ok(())
}

/// Write `metadata.json` atomically.
pub fn write_metadata(out_dir: &Path, metadata: &WakeMetadata) -> FluidResult<()> {
    validate_metadata(metadata)?;
    fs::create_dir_all(out_dir)?;
    let mut encoded = serde_json::to_vec_pretty(metadata)
        .map_err(|error| invalid(format!("metadata serialization failed: {error}")))?;
    encoded.push(b'\n');
    write_atomic(&metadata_path(out_dir), |file| file.write_all(&encoded))
}

/// Write a complete sequence, publishing `metadata.json` only after every
/// frame succeeded. `frame_at` receives zero-based frame indices.
pub fn bake_sequence<F>(
    out_dir: &Path,
    config: &WakeConfig,
    options: &SequenceOptions,
    mut frame_at: F,
) -> FluidResult<WakeMetadata>
where
    F: FnMut(u32) -> FluidResult<WakeFrame>,
{
    let metadata = metadata(config, options)?;
    // Invalidate a previous completion marker before replacing any planes.
    match fs::remove_file(metadata_path(out_dir)) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    for frame_index in 0..options.frame_count {
        let frame = frame_at(frame_index)?;
        write_frame(out_dir, config, frame_index, &frame)?;
    }
    write_metadata(out_dir, &metadata)?;
    Ok(metadata)
}

/// Validate a metadata record before it is serialized.
pub fn validate_metadata(metadata: &WakeMetadata) -> FluidResult<()> {
    if !metadata.meters_per_px.is_finite() || metadata.meters_per_px <= 0.0 {
        return Err(invalid("meters_per_px must be finite and positive"));
    }
    if !metadata.transom_px.iter().all(|value| value.is_finite()) {
        return Err(invalid("transom_px must be finite"));
    }
    if !metadata.fps.is_finite() || metadata.fps <= 0.0 {
        return Err(invalid("fps must be finite and positive"));
    }
    if metadata.frame_count == 0 {
        return Err(invalid("frame_count must be positive"));
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum Encoding {
    Unit,
    Height,
    Normal,
}

impl Encoding {
    fn encode(self, value: f32) -> u8 {
        match self {
            Self::Unit => encode_unit8(value),
            Self::Height => encode_height8(value),
            Self::Normal => encode_normal8(value),
        }
    }
}

fn grid_len(config: &WakeConfig) -> FluidResult<usize> {
    if config.width == 0 || config.height == 0 {
        return Err(invalid("wake output width and height must be positive"));
    }
    (config.width as usize)
        .checked_mul(config.height as usize)
        .ok_or_else(|| invalid("wake output dimensions overflow"))
}

fn invalid(message: impl Into<String>) -> FluidError {
    FluidError::InvalidConfig(message.into())
}

fn write_atomic(
    path: &Path,
    write: impl FnOnce(&mut File) -> std::io::Result<()>,
) -> FluidResult<()> {
    let parent = path
        .parent()
        .ok_or_else(|| invalid(format!("output path has no parent: {}", path.display())))?;
    fs::create_dir_all(parent)?;
    let mut temp = tempfile::NamedTempFile::new_in(parent)?;
    write(temp.as_file_mut())?;
    temp.as_file_mut().flush()?;
    temp.persist(path)
        .map_err(|error| FluidError::Io(error.error))?;
    Ok(())
}

fn write_exr(path: &Path, width: usize, height: usize, data: &[f32]) -> FluidResult<()> {
    use exr::prelude::{Encoding as ExrEncoding, Image, SpecificChannels, Vec2, WritableImage};

    write_atomic(path, |file| {
        let channels = SpecificChannels::build()
            .with_channel::<f32>("Y")
            .with_pixel_fn(|position: Vec2<usize>| (data[position.y() * width + position.x()],));
        let image =
            Image::from_encoded_channels((width, height), ExrEncoding::UNCOMPRESSED, channels);
        let mut out = BufWriter::new(file);
        image
            .write()
            .to_buffered(&mut out)
            .map_err(std::io::Error::other)?;
        out.flush()
    })
}

fn write_png8(path: &Path, width: usize, height: usize, data: &[u8]) -> FluidResult<()> {
    write_atomic(path, |file| {
        let mut out = BufWriter::new(file);
        {
            let mut encoder = png::Encoder::new(&mut out, width as u32, height as u32);
            encoder.set_color(png::ColorType::Grayscale);
            encoder.set_depth(png::BitDepth::Eight);
            encoder.set_compression(png::Compression::Fast);
            encoder.set_filter(png::Filter::Sub);
            let mut writer = encoder.write_header()?;
            writer.write_image_data(data)?;
            writer.finish()?;
        }
        out.flush()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config() -> WakeConfig {
        WakeConfig {
            width: 2,
            height: 2,
            meters_per_px: 0.25,
            transom_px: [1.5, 3.0],
            ..WakeConfig::default()
        }
    }

    fn test_frame() -> WakeFrame {
        WakeFrame {
            coverage: vec![0.0, 0.5, 1.0, 2.0],
            bubble_opacity: vec![0.25, 0.5, 0.75, 1.0],
            spray: vec![1.0, 0.0, 0.5, 0.25],
            height: vec![-2.0, -0.5, 0.0, 2.0],
            normal: vec![0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0],
        }
    }

    #[test]
    fn unit_normal_and_height_codes_round_trip() -> FluidResult<()> {
        assert_eq!(encode_unit8(-1.0), 0);
        assert_eq!(encode_unit8(0.5), 128);
        assert_eq!(encode_unit8(2.0), 255);
        assert_eq!(encode_normal8(-1.0), 0);
        assert_eq!(encode_normal8(0.0), 128);
        assert_eq!(encode_normal8(1.0), 255);
        assert!((decode_normal8(encode_normal8(0.25)) - 0.25).abs() <= 1.0 / 255.0);
        assert_eq!(encode_height8(HEIGHT_MIN_M), 0);
        assert_eq!(encode_height8(HEIGHT_MAX_M), 255);
        assert_eq!(encode_height8(-100.0), 0);
        assert_eq!(encode_height8(100.0), 255);
        assert!((decode_height8(encode_height8(0.5)) - 0.5).abs() <= 4.0 / 255.0);
        assert!((decode_height8(encode_height8(0.0))).abs() <= 4.0 / 255.0);
        assert_eq!(frame_timestamp_ns(120, 60.0)?, 2_000_000_000);
        Ok(())
    }

    #[test]
    fn writes_synced_exr_and_png_planes_and_metadata() -> FluidResult<()> {
        let dir = tempfile::tempdir()?;
        let config = test_config();
        let frame = test_frame();
        let options = SequenceOptions::new(60.0, 1, true)?;
        let metadata = metadata(&config, &options)?;
        write_frame(dir.path(), &config, 0, &frame)?;
        write_metadata(dir.path(), &metadata)?;

        for plane in PLANE_NAMES {
            assert!(
                exr_path(dir.path(), plane, 0).is_file(),
                "missing EXR {plane}"
            );
            assert!(
                png_path(dir.path(), plane, 0).is_file(),
                "missing PNG {plane}"
            );
        }

        let image =
            exr::prelude::read_first_flat_layer_from_file(exr_path(dir.path(), "height", 0))
                .map_err(|error| invalid(error.to_string()))?;
        assert_eq!(
            (image.layer_data.size.x(), image.layer_data.size.y()),
            (2, 2)
        );
        assert_eq!(image.layer_data.channel_data.list.len(), 1);
        let channel = &image.layer_data.channel_data.list[0];
        assert_eq!(channel.name.to_string(), "Y");
        assert!(matches!(
            channel.sample_data,
            exr::prelude::FlatSamples::F32(_)
        ));
        let heights: Vec<f32> = channel.sample_data.values_as_f32().collect();
        assert_eq!(heights, frame.height);

        let file = File::open(png_path(dir.path(), "normal_x", 0))?;
        let decoder = png::Decoder::new(std::io::BufReader::new(file));
        let mut reader = decoder
            .read_info()
            .map_err(|error| invalid(error.to_string()))?;
        {
            let info = reader.info();
            assert_eq!(info.width, 2);
            assert_eq!(info.height, 2);
            assert_eq!(info.color_type, png::ColorType::Grayscale);
            assert_eq!(info.bit_depth, png::BitDepth::Eight);
            assert!(!info.interlaced);
        }
        let mut buffer = vec![0; reader.output_buffer_size().unwrap_or(4)];
        let output = reader
            .next_frame(&mut buffer)
            .map_err(|error| invalid(error.to_string()))?;
        assert_eq!(buffer[..output.buffer_size()], [128, 0, 128, 128]);

        let json: serde_json::Value = serde_json::from_slice(&fs::read(metadata_path(dir.path()))?)
            .map_err(|error| invalid(error.to_string()))?;
        let keys: Vec<&str> = json
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            keys,
            [
                "fps",
                "frame_count",
                "meters_per_px",
                "seamless_loop",
                "transom_px"
            ]
        );
        assert_eq!(json["meters_per_px"], 0.25);
        assert_eq!(json["transom_px"], serde_json::json!([1.5, 3.0]));
        assert_eq!(json["fps"], 60.0);
        assert_eq!(json["frame_count"], 1);
        assert_eq!(json["seamless_loop"], true);
        Ok(())
    }

    #[test]
    fn rejects_bad_frames_and_options() {
        let config = test_config();
        let mut frame = test_frame();
        frame.normal.pop();
        assert!(validate_frame(&config, &frame).is_err());
        frame = test_frame();
        frame.height[1] = f32::NAN;
        assert!(validate_frame(&config, &frame).is_err());
        let dir = tempfile::tempdir().unwrap();
        assert!(write_frame(dir.path(), &config, 0, &frame).is_err());
        assert!(!dir.path().join(EXR_DIR).exists());
        assert!(!dir.path().join(PNG_DIR).exists());
        assert!(frame_timestamp_ns(1, f64::MIN_POSITIVE).is_err());
        assert!(SequenceOptions::new(0.0, 1, false).is_err());
        assert!(SequenceOptions::new(60.0, 0, false).is_err());
        let mut zero = test_config();
        zero.width = 0;
        assert!(validate_frame(&zero, &test_frame()).is_err());
    }

    #[test]
    fn bake_sequence_writes_every_frame_then_metadata() -> FluidResult<()> {
        let dir = tempfile::tempdir()?;
        let config = test_config();
        let options = SequenceOptions::new(30.0, 3, true)?;
        let written = bake_sequence(dir.path(), &config, &options, |_| Ok(test_frame()))?;
        assert_eq!(written.frame_count, 3);
        for index in 0..3 {
            assert!(exr_path(dir.path(), "normal_z", index).is_file());
            assert!(png_path(dir.path(), "coverage", index).is_file());
        }
        assert!(metadata_path(dir.path()).is_file());
        let failed = bake_sequence(dir.path(), &config, &options, |frame| {
            if frame == 1 {
                return Err(invalid("interrupted"));
            }
            Ok(test_frame())
        });
        assert!(failed.is_err());
        assert!(!metadata_path(dir.path()).exists());
        Ok(())
    }
}
