//! Blender-compatible image-sequence and decoded-video frame resolution.
//!
//! The frame mapping follows `BKE_image_user_frame_get` exactly: `start_frame`
//! is Blender's `sfra` (the global frame at which picture 1 is shown), `offset`
//! is applied after range clamping/cycling, `cyclic` wraps the duration, and a
//! duration of zero yields frame zero. Sequence paths are expanded with the
//! same filename rules as `BLI_path_sequence_decode`/`BLI_path_sequence_encode`
//! (the last digit run in the basename is replaced, zero-padding preserved),
//! with `#` runs and printf-style `%04d` placeholders accepted as well.
//!
//! Decoded frame buffers are RGBA8 (tagged sRGB or linear) or linear RGBA32.
//! Every constructor validates dimensions, buffer length and finite values;
//! colour conversion uses Blender's `srgb_to_linearrgb`/`linearrgb_to_srgb`
//! formulas on straight alpha, leaving alpha untouched.

use anyhow::{Context, Result, bail, ensure};
use ba_data_abi::blend::{Blend, Value};
use std::io::Cursor;
use std::path::{Path, PathBuf};

/// The colour space of an RGBA8 buffer or the target used when decoding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FrameColorSpace {
    /// sRGB-encoded byte values; linearised when building a linear buffer.
    #[default]
    Srgb,
    /// Values are already scene-linear (or non-colour data) with no transform.
    Linear,
}

impl FrameColorSpace {
    /// Map a Blender colour-space setting name to the conversion this module
    /// performs. Exact names are matched case-insensitively, with conservative
    /// substrings as a fallback for config-specific spellings.
    pub fn from_blender_name(name: &str) -> Self {
        let lower = name.trim().to_ascii_lowercase();
        match lower.as_str() {
            ""
            | "srgb"
            | "srgb8"
            | "srgb rec.709"
            | "srgb_rec709"
            | "srgb_rec709_display"
            | "rec.709"
            | "rec709"
            | "display p3" => Self::Srgb,
            "linear" | "linear rec.709" | "linear_rec709" | "lin_rec709" | "scene linear"
            | "scene_linear" | "linear srgb" | "non-color" | "noncolor" | "raw" | "data" => {
                Self::Linear
            }
            _ if lower.contains("linear")
                || lower.contains("non-color")
                || lower.contains("raw") =>
            {
                Self::Linear
            }
            _ => Self::Srgb,
        }
    }

    pub fn is_srgb(self) -> bool {
        self == Self::Srgb
    }
}

/// Blender's `Image.alpha_mode` (`eImageAlphaMode`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AlphaMode {
    #[default]
    Straight,
    Premultiplied,
    ChannelPacked,
    Ignore,
}

impl AlphaMode {
    pub fn from_blender(value: i64) -> Self {
        match value {
            1 => Self::Premultiplied,
            2 => Self::ChannelPacked,
            3 => Self::Ignore,
            _ => Self::Straight,
        }
    }

    pub fn as_blender(self) -> i32 {
        match self {
            Self::Straight => 0,
            Self::Premultiplied => 1,
            Self::ChannelPacked => 2,
            Self::Ignore => 3,
        }
    }
}

/// Blender `ImageUser` animation fields, using the RNA-style names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageUser {
    /// `ImageUser.sfra` / `frame_start`: global frame showing picture 1.
    pub start_frame: i32,
    /// `ImageUser.offset` / `frame_offset`: added after clamping/cycling.
    pub offset: i32,
    /// `ImageUser.cycl` / `use_cyclic`: wrap the range into `1..=duration`.
    pub cyclic: bool,
    /// `ImageUser.frames` / `frame_duration`: number of frames to use; 0 means none.
    pub duration: i32,
}

impl Default for ImageUser {
    fn default() -> Self {
        Self {
            start_frame: 1,
            offset: 0,
            cyclic: false,
            duration: 1,
        }
    }
}

/// Result of mapping a scene frame through an [`ImageUser`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameResolution {
    /// Blender `framenr`: 1-based image index (plus offset), or 0 when no frame applies.
    pub frame: i32,
    /// Blender's `IMA_USER_FRAME_IN_RANGE` flag.
    pub in_range: bool,
}

impl ImageUser {
    /// Read `sfra`, `offset`, `cycl` and `frames` from an `ImageUser` value, a
    /// struct containing an inline `iuser` (`NodeTexImage`, `Tex`), or a node
    /// whose `storage` block holds a `NodeTexImage` with an inline `iuser`.
    /// Missing fields fall back to the defaults.
    pub fn from_value(value: Value<'_>) -> Self {
        if value.ty() == "ImageUser" {
            return Self::read(value);
        }
        if let Some(user) = value.field("iuser") {
            return Self::read(user);
        }
        if let Some(user) = value
            .follow("storage")
            .and_then(|storage| storage.field("iuser"))
        {
            return Self::read(user);
        }
        Self::default()
    }

    /// Read the `iuser` embedded in a `ShaderNodeTexImage` (or other image
    /// node) `bNode`; returns `None` when the node has no image user storage.
    pub fn from_node_texture(node: Value<'_>) -> Option<Self> {
        if node.ty() == "ImageUser" {
            return Some(Self::read(node));
        }
        if let Some(user) = node.field("iuser") {
            return Some(Self::read(user));
        }
        let old = node.ptr("storage");
        if old == 0 {
            return None;
        }
        let storage = node.get(old).or_else(|| node.follow("storage"))?;
        storage.field("iuser").map(Self::read)
    }

    fn read(value: Value<'_>) -> Self {
        let int = |name: &str| i32::try_from(value.int(name)).unwrap_or(0);
        Self {
            start_frame: int("sfra"),
            offset: int("offset"),
            cyclic: value.int("cycl") != 0,
            duration: int("frames"),
        }
    }

    /// Reject a negative duration, which Blender's RNA forbids.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.duration >= 0,
            "image frame duration must not be negative (got {})",
            self.duration
        );
        Ok(())
    }

    /// Map `scene_frame` with Blender's `BKE_image_user_frame_get` algorithm.
    /// Exact for all signed frames; arithmetic is widened to `i64` so extreme
    /// inputs cannot overflow.
    pub fn resolve(&self, scene_frame: i32) -> FrameResolution {
        let len = self.duration.max(0) as i64;
        if len == 0 {
            return FrameResolution {
                frame: 0,
                in_range: false,
            };
        }
        let mut relative = scene_frame as i64 - self.start_frame as i64 + 1;
        let mut in_range = false;
        if self.cyclic {
            relative = relative.rem_euclid(len);
            if relative == 0 {
                relative = len;
            }
            in_range = true;
        } else if relative < 0 {
            relative = 0;
        } else if relative > len {
            relative = len;
        } else {
            // Matches Blender: relative == 0 (one frame before start) is
            // reported in range even though the mapped frame is 0.
            in_range = true;
        }
        let mut frame = relative.min(len);
        if self.cyclic {
            frame = frame.rem_euclid(len);
            if frame == 0 {
                frame = len;
            }
        }
        let frame = (frame + self.offset as i64).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        FrameResolution { frame, in_range }
    }

    /// Resolve an animated source; a still image always reports frame 0 in range.
    pub fn resolve_image(&self, animated: bool, scene_frame: i32) -> FrameResolution {
        if animated {
            self.resolve(scene_frame)
        } else {
            FrameResolution {
                frame: 0,
                in_range: true,
            }
        }
    }
}

/// Convenience wrapper around [`ImageUser::resolve`].
pub fn resolve_frame(
    scene_frame: i32,
    start_frame: i32,
    offset: i32,
    cyclic: bool,
    duration: i32,
) -> FrameResolution {
    ImageUser {
        start_frame,
        offset,
        cyclic,
        duration,
    }
    .resolve(scene_frame)
}

/// Blender `linearrgb_to_srgb`: negative values clamp to zero; values above one
/// are not clamped so HDR inputs can be detected by callers.
pub fn linear_to_srgb(c: f32) -> f32 {
    if c < 0.003_130_8 {
        if c < 0.0 { 0.0 } else { c * 12.92 }
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Blender `srgb_to_linearrgb`: negative values clamp to zero.
pub fn srgb_to_linear(c: f32) -> f32 {
    if c < 0.040_45 {
        if c < 0.0 { 0.0 } else { c / 12.92 }
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Convert one sRGB byte channel to scene-linear float using Blender's curve.
pub fn srgb8_to_linear(value: u8) -> f32 {
    srgb_to_linear(f32::from(value) / 255.0)
}

fn checked_pixel_count(width: u32, height: u32, channels: usize) -> Result<usize> {
    ensure!(
        width > 0 && height > 0,
        "frame dimensions must be non-zero (got {width}x{height})"
    );
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(channels))
        .context("frame dimensions overflow the buffer length")
}

/// Decoded RGBA8 pixels in row-major order (top row first), with a colour-space tag.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rgba8Frame {
    pub width: u32,
    pub height: u32,
    /// `width * height * 4` bytes: R, G, B, A.
    pub pixels: Vec<u8>,
    pub color_space: FrameColorSpace,
}

impl Rgba8Frame {
    /// Validate and construct an RGBA8 frame.
    pub fn new(
        width: u32,
        height: u32,
        pixels: Vec<u8>,
        color_space: FrameColorSpace,
    ) -> Result<Self> {
        let frame = Self {
            width,
            height,
            pixels,
            color_space,
        };
        frame.validate()?;
        Ok(frame)
    }

    /// Recheck dimensions and buffer length; useful after direct field edits.
    pub fn validate(&self) -> Result<()> {
        let expected = checked_pixel_count(self.width, self.height, 4)?;
        ensure!(
            self.pixels.len() == expected,
            "RGBA8 buffer has {} bytes, expected {expected} for {}x{}",
            self.pixels.len(),
            self.width,
            self.height
        );
        Ok(())
    }

    /// Convert to straight-alpha linear RGBA32 using Blender's sRGB curve when
    /// tagged sRGB, or byte/255 scaling when tagged [`FrameColorSpace::Linear`].
    pub fn to_linear(&self) -> Result<LinearRgbaFrame> {
        self.validate()?;
        let mut out = Vec::with_capacity(self.pixels.len());
        for pixel in self.pixels.as_chunks::<4>().0 {
            let channel = |b: u8| match self.color_space {
                FrameColorSpace::Srgb => srgb8_to_linear(b),
                FrameColorSpace::Linear => f32::from(b) / 255.0,
            };
            out.extend_from_slice(&[
                channel(pixel[0]),
                channel(pixel[1]),
                channel(pixel[2]),
                f32::from(pixel[3]) / 255.0,
            ]);
        }
        LinearRgbaFrame::new(self.width, self.height, out)
    }

    /// Borrow one RGBA pixel, or `None` when out of bounds.
    pub fn pixel(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let index = ((y as usize) * (self.width as usize) + x as usize).checked_mul(4)?;
        self.pixels.get(index..index + 4)?.try_into().ok()
    }
}

/// Decoded straight-alpha linear RGBA32 pixels in row-major order (top first).
/// Values must be finite; negative and HDR values above one are permitted.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearRgbaFrame {
    pub width: u32,
    pub height: u32,
    /// `width * height * 4` floats: R, G, B, A.
    pub pixels: Vec<f32>,
}

impl LinearRgbaFrame {
    pub fn new(width: u32, height: u32, pixels: Vec<f32>) -> Result<Self> {
        let frame = Self {
            width,
            height,
            pixels,
        };
        frame.validate()?;
        Ok(frame)
    }

    /// Recheck dimensions, length and finite values.
    pub fn validate(&self) -> Result<()> {
        let expected = checked_pixel_count(self.width, self.height, 4)?;
        ensure!(
            self.pixels.len() == expected,
            "linear RGBA buffer has {} floats, expected {expected} for {}x{}",
            self.pixels.len(),
            self.width,
            self.height
        );
        if let Some((index, _)) = self
            .pixels
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            bail!("linear RGBA buffer contains a non-finite value at index {index}");
        }
        Ok(())
    }

    /// Encode to RGBA8 sRGB, clamping channels to `0..=1` and rounding to nearest.
    pub fn to_rgba8_srgb(&self) -> Result<Rgba8Frame> {
        self.validate()?;
        let encode = |value: f32| -> u8 {
            (linear_to_srgb(value).clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8
        };
        let mut out = Vec::with_capacity(self.pixels.len());
        for pixel in self.pixels.as_chunks::<4>().0 {
            out.extend_from_slice(&[
                encode(pixel[0]),
                encode(pixel[1]),
                encode(pixel[2]),
                (pixel[3].clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8,
            ]);
        }
        Rgba8Frame::new(self.width, self.height, out, FrameColorSpace::Srgb)
    }
}

/// A decoded still, sequence frame or video frame usable as texture input.
#[derive(Clone, Debug, PartialEq)]
pub enum DecodedFrame {
    /// 8-bit RGBA, tagged sRGB or linear.
    Rgba8(Rgba8Frame),
    /// Linear 32-bit float RGBA.
    Linear(LinearRgbaFrame),
}

impl DecodedFrame {
    pub fn new_rgba8(
        width: u32,
        height: u32,
        pixels: Vec<u8>,
        color_space: FrameColorSpace,
    ) -> Result<Self> {
        Ok(Self::Rgba8(Rgba8Frame::new(
            width,
            height,
            pixels,
            color_space,
        )?))
    }

    pub fn new_linear(width: u32, height: u32, pixels: Vec<f32>) -> Result<Self> {
        Ok(Self::Linear(LinearRgbaFrame::new(width, height, pixels)?))
    }

    /// Decode PNG or JPEG bytes into validated RGBA8; PNG alpha is preserved
    /// straight, JPEG gains opaque alpha. The caller supplies the colour space
    /// Blender would have assigned to the image.
    pub fn decode_encoded(bytes: &[u8], color_space: FrameColorSpace) -> Result<Self> {
        ensure!(!bytes.is_empty(), "encoded image is empty");
        let reader = image::ImageReader::new(Cursor::new(bytes))
            .with_guessed_format()
            .context("failed to inspect encoded image")?;
        let format = reader.format();
        ensure!(
            matches!(
                format,
                Some(image::ImageFormat::Png | image::ImageFormat::Jpeg)
            ),
            "unsupported image format {format:?}; only PNG and JPEG are supported"
        );
        let decoded = reader.decode().context("failed to decode image")?;
        let rgba = decoded.to_rgba8();
        let (width, height) = rgba.dimensions();
        Self::new_rgba8(width, height, rgba.into_raw(), color_space)
    }

    /// Read and decode one PNG or JPEG file.
    pub fn decode_file(path: &Path, color_space: FrameColorSpace) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("failed to read image {}", path.display()))?;
        Self::decode_encoded(&bytes, color_space)
            .with_context(|| format!("failed to decode image {}", path.display()))
    }

    pub fn width(&self) -> u32 {
        match self {
            Self::Rgba8(frame) => frame.width,
            Self::Linear(frame) => frame.width,
        }
    }

    pub fn height(&self) -> u32 {
        match self {
            Self::Rgba8(frame) => frame.height,
            Self::Linear(frame) => frame.height,
        }
    }

    /// The colour space this frame's stored values are in.
    pub fn color_space(&self) -> FrameColorSpace {
        match self {
            Self::Rgba8(frame) => frame.color_space,
            Self::Linear(_) => FrameColorSpace::Linear,
        }
    }

    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Rgba8(frame) => frame.validate(),
            Self::Linear(frame) => frame.validate(),
        }
    }

    /// Convert to validated straight-alpha linear RGBA32.
    pub fn to_linear(&self) -> Result<LinearRgbaFrame> {
        match self {
            Self::Rgba8(frame) => frame.to_linear(),
            Self::Linear(frame) => {
                frame.validate()?;
                Ok(frame.clone())
            }
        }
    }

    /// Convert to validated RGBA8 sRGB (already-sRGB 8-bit frames are cloned).
    pub fn to_rgba8_srgb(&self) -> Result<Rgba8Frame> {
        match self {
            Self::Rgba8(frame) if frame.color_space == FrameColorSpace::Srgb => {
                frame.validate()?;
                Ok(frame.clone())
            }
            Self::Rgba8(_) | Self::Linear(_) => self.to_linear()?.to_rgba8_srgb(),
        }
    }

    /// Whether the frame's stored values are already linear floats.
    pub fn is_linear_buffers(&self) -> bool {
        matches!(self, Self::Linear(_))
    }
}

/// A still image or image-sequence path with Blender image-user settings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageSequence {
    /// Raw image path (`Image.filepath`, stored as `name` in 5.3 SDNA).
    pub path: String,
    /// Directory of the owning `.blend` used to resolve leading `//`.
    pub blend_dir: Option<PathBuf>,
    /// Frame mapping settings.
    pub user: ImageUser,
    /// True for sequence/movie images; still images ignore frame numbers.
    pub animated: bool,
    /// True only for `IMA_SRC_SEQUENCE`; substitutes the frame into the path.
    pub expand_frame: bool,
    pub color_space: FrameColorSpace,
    pub alpha_mode: AlphaMode,
}

/// One resolved sequence/still path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedImagePath {
    pub path: PathBuf,
    pub frame: FrameResolution,
}

/// A resolved and decoded image-sequence frame.
#[derive(Clone, Debug, PartialEq)]
pub struct LoadedImageFrame {
    pub path: PathBuf,
    pub frame: FrameResolution,
    pub image: DecodedFrame,
}

impl ImageSequence {
    /// A still image: its path is never frame-expanded.
    pub fn still(path: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            blend_dir: None,
            user: ImageUser::default(),
            animated: false,
            expand_frame: false,
            color_space: FrameColorSpace::Srgb,
            alpha_mode: AlphaMode::Straight,
        }
    }

    /// An image sequence whose path is expanded per frame.
    pub fn sequence(path: impl Into<String>) -> Self {
        Self {
            animated: true,
            expand_frame: true,
            ..Self::still(path)
        }
    }

    pub fn with_blend_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.blend_dir = Some(dir.into());
        self
    }

    pub fn with_user(mut self, user: ImageUser) -> Self {
        self.user = user;
        self
    }

    pub fn with_color_space(mut self, color_space: FrameColorSpace) -> Self {
        self.color_space = color_space;
        self
    }

    pub fn with_alpha_mode(mut self, alpha_mode: AlphaMode) -> Self {
        self.alpha_mode = alpha_mode;
        self
    }

    /// Build from a blend's `Image` datablock. File stills, sequences and
    /// movies are accepted; generated, viewer, tiled (UDIM) and multilayer
    /// images are rejected. The image path alias (`filepath` or 5.3 `name`)
    /// and colour-space/alpha fields are read through SDNA.
    pub fn from_blend(
        blend: &Blend<'_>,
        image_old: u64,
        user: &ImageUser,
        blend_dir: Option<&Path>,
    ) -> Result<Self> {
        let image = blend
            .images()
            .find(|image| image.old == image_old)
            .with_context(|| format!("image block {image_old} not found or not an Image"))?;
        ensure!(
            image.image_type == 0,
            "image '{}' has unsupported type {} (only single-layer images are supported)",
            image.name,
            image.image_type
        );
        let (animated, expand_frame) = match image.source {
            1 => (false, false), // IMA_SRC_FILE
            2 => (true, true),   // IMA_SRC_SEQUENCE
            3 => (true, false),  // IMA_SRC_MOVIE
            other => bail!(
                "image '{}' has source {other}; only file, sequence and movie images are supported",
                image.name
            ),
        };
        let value = blend.get(image_old);
        let color_space = value
            .map(|value| {
                FrameColorSpace::from_blender_name(value.string("colorspace_settings.name"))
            })
            .unwrap_or_default();
        let alpha_mode = value
            .map(|value| AlphaMode::from_blender(value.int("alpha_mode")))
            .unwrap_or_default();
        Ok(Self {
            path: image.path,
            blend_dir: blend_dir.map(Path::to_path_buf),
            user: *user,
            animated,
            expand_frame,
            color_space,
            alpha_mode,
        })
    }

    /// Build from an image texture `bNode` (`ShaderNodeTexImage`): reads the
    /// node's image ID and embedded `ImageUser`.
    pub fn from_node_texture(
        blend: &Blend<'_>,
        node: Value<'_>,
        blend_dir: Option<&Path>,
    ) -> Result<Self> {
        let image_old = node.ptr("id");
        ensure!(image_old != 0, "image texture node has no image");
        let user = ImageUser::from_node_texture(node).unwrap_or_default();
        Self::from_blend(blend, image_old, &user, blend_dir)
    }

    /// Resolve the scene frame to the actual file path using Blender's mapping
    /// and path expansion rules.
    pub fn resolve(&self, scene_frame: i32) -> Result<ResolvedImagePath> {
        let frame = self.user.resolve_image(self.animated, scene_frame);
        let pattern = if self.expand_frame {
            expand_sequence_path(&self.path, frame.frame)?
        } else {
            self.path.clone()
        };
        let path = resolve_blend_path(&pattern, self.blend_dir.as_deref())?;
        Ok(ResolvedImagePath { path, frame })
    }

    /// Resolve and decode one frame from disk.
    pub fn load(&self, scene_frame: i32) -> Result<LoadedImageFrame> {
        let resolved = self.resolve(scene_frame)?;
        let image = DecodedFrame::decode_file(&resolved.path, self.color_space)?;
        Ok(LoadedImageFrame {
            path: resolved.path,
            frame: resolved.frame,
            image,
        })
    }

    /// Count consecutive existing files starting at the frame number embedded
    /// in the path (or 1 for `#`/printf patterns). Still images report 1;
    /// movies require a video decoder and return an error.
    pub fn discover_duration(&self) -> Result<i32> {
        if !self.animated {
            return Ok(1);
        }
        ensure!(
            self.expand_frame,
            "discovering movie duration requires a video decoder; only image sequences can be scanned"
        );
        let start = sequence_frame_info(&self.path).map_or(1, |(frame, _)| frame);
        let mut count: i32 = 0;
        let mut frame = start;
        loop {
            let expanded = expand_sequence_path(&self.path, frame)?;
            let path = resolve_blend_path(&expanded, self.blend_dir.as_deref())?;
            if !path.is_file() {
                break;
            }
            count = count.saturating_add(1);
            let Some(next) = frame.checked_add(1) else {
                break;
            };
            frame = next;
        }
        ensure!(
            count > 0,
            "no image sequence frames found for '{}'",
            self.path
        );
        Ok(count)
    }
}

/// Decoded video frames in display order (index 0 is Blender frame 1), with
/// Blender `ImageUser` frame mapping and movie clamping semantics.
#[derive(Clone, Debug)]
pub struct DecodedVideo {
    frames: Vec<DecodedFrame>,
    width: u32,
    height: u32,
}

/// A frame selected from a [`DecodedVideo`].
#[derive(Clone, Copy, Debug)]
pub struct ResolvedVideoFrame<'a> {
    /// 1-based frame actually selected after Blender's movie clamp.
    pub frame_number: i32,
    /// Mapped `ImageUser.framenr` before the movie clamp to available frames.
    pub requested_frame: i32,
    /// `IMA_USER_FRAME_IN_RANGE` for the configured user duration.
    pub in_range: bool,
    pub frame: &'a DecodedFrame,
}

impl ResolvedVideoFrame<'_> {
    /// True when the movie clamp changed the requested frame.
    pub fn was_clamped(&self) -> bool {
        self.frame_number != self.requested_frame
    }
}

impl DecodedVideo {
    /// Validate and store decoded frames; all frames must be valid and share
    /// the same non-zero dimensions.
    pub fn new(frames: Vec<DecodedFrame>) -> Result<Self> {
        ensure!(!frames.is_empty(), "decoded video has no frames");
        ensure!(
            frames.len() <= i32::MAX as usize,
            "decoded video has too many frames"
        );
        let first = frames.first().context("decoded video has no frames")?;
        first.validate().context("invalid first video frame")?;
        let width = first.width();
        let height = first.height();
        for (index, frame) in frames.iter().enumerate() {
            frame
                .validate()
                .with_context(|| format!("invalid video frame at index {index}"))?;
            ensure!(
                frame.width() == width && frame.height() == height,
                "video frame {index} is {}x{}, expected {width}x{height}",
                frame.width(),
                frame.height()
            );
        }
        Ok(Self {
            frames,
            width,
            height,
        })
    }

    pub fn duration(&self) -> i32 {
        self.frames.len() as i32
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn frames(&self) -> &[DecodedFrame] {
        &self.frames
    }

    /// Exact 1-based frame lookup without clamping.
    pub fn frame(&self, frame_number: i32) -> Option<&DecodedFrame> {
        let index = usize::try_from(frame_number.checked_sub(1)?).ok()?;
        self.frames.get(index)
    }

    /// Resolve a scene frame with Blender's mapping. A user duration of zero
    /// adopts the decoded frame count (as `load_movie_single` does), and the
    /// mapped frame is then clamped to `1..=available_frames` just as the
    /// movie reader clamps `frame - 1` to its decoded range.
    pub fn resolve<'a>(
        &'a self,
        user: &ImageUser,
        scene_frame: i32,
    ) -> Result<ResolvedVideoFrame<'a>> {
        user.validate()?;
        let duration = if user.duration == 0 {
            self.duration()
        } else {
            user.duration
        };
        let effective = ImageUser { duration, ..*user };
        let resolution = effective.resolve(scene_frame);
        let requested_frame = resolution.frame;
        let frame_number = requested_frame.clamp(1, self.duration());
        let index = usize::try_from(frame_number - 1).context("invalid video frame index")?;
        let frame = self
            .frames
            .get(index)
            .context("video frame index out of range")?;
        Ok(ResolvedVideoFrame {
            frame_number,
            requested_frame,
            in_range: resolution.in_range,
            frame,
        })
    }
}

fn last_component_start(path: &str) -> usize {
    path.rfind(['/', '\\']).map_or(0, |index| index + 1)
}

/// Blender's `BLI_path_extension_or_end`: the last dot in the final path
/// component that has a non-dot character before it, or the end of the string.
fn extension_index(basename: &str) -> usize {
    let mut extension = None;
    let mut has_non_ext = false;
    for (index, byte) in basename.bytes().enumerate() {
        match byte {
            b'.' if has_non_ext => extension = Some(index),
            b'.' => {}
            _ => has_non_ext = true,
        }
    }
    extension.unwrap_or(basename.len())
}

fn hash_run(basename: &str) -> Option<(usize, usize)> {
    let bytes = basename.as_bytes();
    let mut run = None;
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'#' {
            let start = index;
            while index < bytes.len() && bytes[index] == b'#' {
                index += 1;
            }
            run = Some((start, index));
        } else {
            index += 1;
        }
    }
    run
}

fn digit_run(stem: &str) -> Option<(usize, usize)> {
    let bytes = stem.as_bytes();
    let mut cursor = bytes.len();
    while cursor > 0 {
        cursor -= 1;
        if bytes[cursor].is_ascii_digit() {
            let end = cursor + 1;
            while cursor > 0 && bytes[cursor - 1].is_ascii_digit() {
                cursor -= 1;
            }
            return Some((cursor, end));
        }
    }
    None
}

/// Last printf-style integer conversion (`%d`, `%04d`, `%i`) in `stem`:
/// `(start, end, width, zero_padded)`.
fn printf_run(stem: &str) -> Option<(usize, usize, usize, bool)> {
    let bytes = stem.as_bytes();
    let mut result = None;
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] != b'%' {
            index += 1;
            continue;
        }
        let start = index;
        index += 1;
        if bytes.get(index) == Some(&b'%') {
            index += 1;
            continue;
        }
        let zero_padded = bytes.get(index) == Some(&b'0');
        if zero_padded {
            index += 1;
        }
        let width_start = index;
        let mut width: usize = 0;
        while let Some(&byte) = bytes.get(index) {
            if !byte.is_ascii_digit() {
                break;
            }
            width = width
                .saturating_mul(10)
                .saturating_add(usize::from(byte - b'0'));
            index += 1;
        }
        if index == width_start && zero_padded {
            width = 0;
        }
        match bytes.get(index) {
            Some(b'd' | b'i') => {
                index += 1;
                result = Some((start, index, width, zero_padded));
            }
            _ => {
                // Not a valid placeholder; continue scanning after the `%`.
                index = start + 1;
            }
        }
    }
    result
}

/// Zero-pad the magnitude to at least `digits` digits, keeping a leading `-`
/// outside the padding (C's `%.*d` precision behaviour used by Blender).
fn format_precision(value: i32, digits: usize) -> String {
    let negative = value < 0;
    let magnitude = i64::from(value).abs();
    let body = format!("{magnitude:0digits$}");
    if negative { format!("-{body}") } else { body }
}

/// Extract the last digit run in the basename stem: `(value, digit_count)`.
/// Returns `None` when there is no run or it does not fit a non-negative `i32`
/// (the same limit `BLI_path_sequence_decode` accepts).
pub fn sequence_frame_info(path: &str) -> Option<(i32, usize)> {
    let start = last_component_start(path);
    let basename = &path[start..];
    let extension = extension_index(basename);
    let stem = &basename[..extension];
    if hash_run(basename).is_some() || printf_run(basename).is_some() {
        return None;
    }
    let (begin, end) = digit_run(stem)?;
    let digits = &stem[begin..end];
    let value: i64 = digits.parse().ok()?;
    let value = i32::try_from(value).ok()?;
    Some((value, end - begin))
}

/// Expand a sequence path for `frame`.
///
/// Placeholders in the final path component are selected in this order: the
/// last run of `#`, then the last `%[0][width]d` conversion, then the last digit run in
/// the stem before the extension (zero-padded to its original width, negative
/// frames clamped to zero as in Blender),
/// or, with no placeholder, the unpadded frame appended before the extension.
pub fn expand_sequence_path(pattern: &str, frame: i32) -> Result<String> {
    ensure!(!pattern.is_empty(), "image sequence path is empty");
    let start = last_component_start(pattern);
    let basename = &pattern[start..];
    let extension = extension_index(basename);

    if let Some((run_start, run_end)) = hash_run(basename) {
        let mut out = String::with_capacity(pattern.len() + 8);
        out.push_str(&pattern[..start + run_start]);
        out.push_str(&format_precision(frame, run_end - run_start));
        out.push_str(&pattern[start + run_end..]);
        return Ok(out);
    }

    if let Some((run_start, run_end, width, zero_padded)) = printf_run(basename) {
        ensure!(width <= 1024, "sequence frame width too large");
        let formatted = if zero_padded {
            format!("{frame:0width$}")
        } else {
            format!("{frame:width$}")
        };
        let mut out = String::with_capacity(pattern.len() + 8);
        out.push_str(&pattern[..start + run_start]);
        out.push_str(&formatted);
        out.push_str(&pattern[start + run_end..]);
        return Ok(out);
    }

    let stem = &basename[..extension];
    if let Some((run_start, run_end)) = digit_run(stem) {
        let mut out = String::with_capacity(pattern.len() + 8);
        out.push_str(&pattern[..start + run_start]);
        out.push_str(&format_precision(frame.max(0), run_end - run_start));
        out.push_str(&pattern[start + run_end..]);
        return Ok(out);
    }

    let insert = start + extension;
    let mut out = String::with_capacity(pattern.len() + 12);
    out.push_str(&pattern[..insert]);
    out.push_str(&frame.max(0).to_string());
    out.push_str(&pattern[insert..]);
    Ok(out)
}

/// Resolve a Blender image path: backslashes become `/`, a leading `//` is
/// joined to `blend_dir` (the directory containing the `.blend`) or stripped
/// when no directory is known, and other relative or absolute paths pass
/// through unchanged. Tilde expansion is not performed, matching Blender.
pub fn resolve_blend_path(path: &str, blend_dir: Option<&Path>) -> Result<PathBuf> {
    ensure!(!path.is_empty(), "image path is empty");
    let normalized = path.replace('\\', "/");
    if let Some(relative) = normalized.strip_prefix("//") {
        let relative = relative.trim_start_matches('/');
        ensure!(
            !relative.is_empty(),
            "blend-relative image path has no file name"
        );
        return Ok(match blend_dir {
            Some(directory) => directory.join(relative),
            None => PathBuf::from(relative),
        });
    }
    Ok(PathBuf::from(normalized))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn temp_dir(tag: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let serial = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ba-anim-video-frame-{}-{tag}-{serial}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn png_bytes(width: u32, height: u32, pixels: &[[u8; 4]]) -> Vec<u8> {
        assert_eq!(pixels.len(), (width * height) as usize);
        let raw: Vec<u8> = pixels.iter().flatten().copied().collect();
        let image = image::RgbaImage::from_raw(width, height, raw).unwrap();
        let mut out = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgba8(image)
            .write_to(&mut out, image::ImageFormat::Png)
            .unwrap();
        out.into_inner()
    }

    fn jpeg_bytes(width: u32, height: u32, rgb: [u8; 3]) -> Vec<u8> {
        let image = image::RgbImage::from_pixel(width, height, image::Rgb(rgb));
        let mut out = Vec::new();
        let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 95);
        encoder.encode_image(&image).unwrap();
        out
    }

    #[test]
    fn resolves_frames_like_blender() {
        // Non-cyclic with the default start frame.
        let user = ImageUser {
            start_frame: 1,
            offset: 0,
            cyclic: false,
            duration: 5,
        };
        assert_eq!(
            user.resolve(-2),
            FrameResolution {
                frame: 0,
                in_range: false
            }
        );
        // One frame before start maps to frame 0 but Blender still flags it in range.
        assert_eq!(
            user.resolve(0),
            FrameResolution {
                frame: 0,
                in_range: true
            }
        );
        assert_eq!(
            user.resolve(1),
            FrameResolution {
                frame: 1,
                in_range: true
            }
        );
        assert_eq!(
            user.resolve(5),
            FrameResolution {
                frame: 5,
                in_range: true
            }
        );
        assert_eq!(
            user.resolve(6),
            FrameResolution {
                frame: 5,
                in_range: false
            }
        );

        // Non-default start frame and offset applied after clamping.
        let user = ImageUser {
            start_frame: 10,
            offset: 9,
            cyclic: false,
            duration: 5,
        };
        assert_eq!(
            user.resolve(10),
            FrameResolution {
                frame: 10,
                in_range: true
            }
        );
        assert_eq!(
            user.resolve(20),
            FrameResolution {
                frame: 14,
                in_range: false
            }
        );
        assert_eq!(
            user.resolve(9),
            FrameResolution {
                frame: 9,
                in_range: true
            }
        );
        assert_eq!(
            user.resolve(8),
            FrameResolution {
                frame: 9,
                in_range: false
            }
        );

        // Cyclic wraps into 1..=duration before offset.
        let user = ImageUser {
            start_frame: 1,
            offset: 10,
            cyclic: true,
            duration: 5,
        };
        assert_eq!(
            user.resolve(1),
            FrameResolution {
                frame: 11,
                in_range: true
            }
        );
        assert_eq!(
            user.resolve(5),
            FrameResolution {
                frame: 15,
                in_range: true
            }
        );
        assert_eq!(
            user.resolve(6),
            FrameResolution {
                frame: 11,
                in_range: true
            }
        );
        assert_eq!(
            user.resolve(0),
            FrameResolution {
                frame: 15,
                in_range: true
            }
        );
        assert_eq!(
            user.resolve(-4),
            FrameResolution {
                frame: 11,
                in_range: true
            }
        );

        let user = ImageUser {
            start_frame: 10,
            offset: 0,
            cyclic: true,
            duration: 4,
        };
        assert_eq!(
            user.resolve(10),
            FrameResolution {
                frame: 1,
                in_range: true
            }
        );
        assert_eq!(
            user.resolve(9),
            FrameResolution {
                frame: 4,
                in_range: true
            }
        );
        assert_eq!(
            user.resolve(13),
            FrameResolution {
                frame: 4,
                in_range: true
            }
        );
        assert_eq!(
            user.resolve(14),
            FrameResolution {
                frame: 1,
                in_range: true
            }
        );

        // Duration zero returns frame zero before offset is applied.
        let user = ImageUser {
            start_frame: 3,
            offset: 7,
            cyclic: true,
            duration: 0,
        };
        assert_eq!(
            user.resolve(3),
            FrameResolution {
                frame: 0,
                in_range: false
            }
        );

        // Static wrapper and image mode.
        assert_eq!(
            resolve_frame(6, 1, 10, true, 5),
            FrameResolution {
                frame: 11,
                in_range: true
            }
        );
        let still = ImageUser {
            start_frame: 10,
            offset: 4,
            cyclic: true,
            duration: 5,
        };
        assert_eq!(
            still.resolve_image(false, 3),
            FrameResolution {
                frame: 0,
                in_range: true
            }
        );
        assert_eq!(
            still.resolve_image(true, 10),
            FrameResolution {
                frame: 5,
                in_range: true
            }
        );

        // Extreme inputs saturate instead of overflowing.
        let extreme = ImageUser {
            start_frame: i32::MAX,
            offset: i32::MAX,
            cyclic: false,
            duration: i32::MAX,
        };
        let resolved = extreme.resolve(i32::MIN);
        assert_eq!(resolved.frame, i32::MAX);
        assert!(!resolved.in_range);
        assert!(
            ImageUser {
                duration: -1,
                ..ImageUser::default()
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn expands_sequence_paths_like_blender() {
        assert_eq!(sequence_frame_info("//frame_%04d.png"), None);
        assert_eq!(sequence_frame_info("//shot02_####.png"), None);
        assert_eq!(
            expand_sequence_path("frame_0001.png", 12).unwrap(),
            "frame_0012.png"
        );
        assert_eq!(
            expand_sequence_path("frame_0001.png", 12345).unwrap(),
            "frame_12345.png"
        );
        assert_eq!(
            expand_sequence_path("frame_0001.png", -3).unwrap(),
            "frame_0000.png"
        );
        // Only the last digit run in the stem changes.
        assert_eq!(
            expand_sequence_path("shot_2_frame_0003.png", 7).unwrap(),
            "shot_2_frame_0007.png"
        );
        // Directories and extension digits are not frame numbers.
        assert_eq!(
            expand_sequence_path("/shot_0099/frame_0001.v2.png", 4).unwrap(),
            "/shot_0099/frame_0001.v4.png"
        );
        assert_eq!(
            expand_sequence_path("clip.0001.mp4", 3).unwrap(),
            "clip.0003.mp4"
        );
        // Hash runs are precision-padded and accept signed frames.
        assert_eq!(
            expand_sequence_path("frame_####.png", 12).unwrap(),
            "frame_0012.png"
        );
        assert_eq!(
            expand_sequence_path("frame_###.png", -2).unwrap(),
            "frame_-002.png"
        );
        assert_eq!(
            expand_sequence_path("a_##_b_##.png", 7).unwrap(),
            "a_##_b_07.png"
        );
        // printf-style placeholders.
        assert!(expand_sequence_path("frame_%09999999999999d.png", 12).is_err());
        assert_eq!(
            expand_sequence_path("frame_%04d.png", 12).unwrap(),
            "frame_0012.png"
        );
        assert_eq!(
            expand_sequence_path("frame_%d.png", 12).unwrap(),
            "frame_12.png"
        );
        assert_eq!(
            expand_sequence_path("frame_%03d.png", -2).unwrap(),
            "frame_-02.png"
        );
        // No placeholder: append the frame before the extension like sequence_encode.
        assert_eq!(expand_sequence_path("frame.png", 5).unwrap(), "frame5.png");
        assert_eq!(expand_sequence_path("frame", 5).unwrap(), "frame5");
        assert!(expand_sequence_path("", 1).is_err());

        assert_eq!(sequence_frame_info("shot_2_frame_0003.png"), Some((3, 4)));
        assert_eq!(sequence_frame_info("frame.png"), None);
        assert_eq!(sequence_frame_info("frame_99999999999999999999.png"), None);
    }

    #[test]
    fn resolves_blend_relative_and_sequence_paths() {
        let dir = Path::new("/project/blend");
        assert_eq!(
            resolve_blend_path("//tex/frame_0001.png", Some(dir)).unwrap(),
            PathBuf::from("/project/blend/tex/frame_0001.png")
        );
        assert_eq!(
            resolve_blend_path("//tex/frame_0001.png", None).unwrap(),
            PathBuf::from("tex/frame_0001.png")
        );
        assert_eq!(
            resolve_blend_path("//tex\\sub\\frame_0001.png", Some(dir)).unwrap(),
            PathBuf::from("/project/blend/tex/sub/frame_0001.png")
        );
        assert_eq!(
            resolve_blend_path("/abs/frame_0001.png", Some(dir)).unwrap(),
            PathBuf::from("/abs/frame_0001.png")
        );
        assert!(resolve_blend_path("//", Some(dir)).is_err());
        assert!(resolve_blend_path("", None).is_err());

        let sequence = ImageSequence::sequence("//tex/shot_0001.png")
            .with_blend_dir(dir)
            .with_user(ImageUser {
                start_frame: 10,
                offset: 0,
                cyclic: false,
                duration: 4,
            });
        let resolved = sequence.resolve(11).unwrap();
        assert_eq!(
            resolved.path,
            PathBuf::from("/project/blend/tex/shot_0002.png")
        );
        assert_eq!(
            resolved.frame,
            FrameResolution {
                frame: 2,
                in_range: true
            }
        );
        let resolved = sequence.resolve(20).unwrap();
        assert_eq!(
            resolved.path,
            PathBuf::from("/project/blend/tex/shot_0004.png")
        );
        assert_eq!(
            resolved.frame,
            FrameResolution {
                frame: 4,
                in_range: false
            }
        );

        let cyclic = ImageSequence::sequence("//shot_####.png")
            .with_blend_dir(dir)
            .with_user(ImageUser {
                start_frame: 1,
                offset: 1,
                cyclic: true,
                duration: 4,
            });
        assert_eq!(
            cyclic.resolve(5).unwrap().path,
            PathBuf::from("/project/blend/shot_0002.png")
        );

        // Still paths are not expanded even when they contain digits.
        let still = ImageSequence::still("//tex/plate_0042.png")
            .with_blend_dir(dir)
            .with_user(ImageUser {
                start_frame: 10,
                offset: 3,
                cyclic: true,
                duration: 4,
            });
        let resolved = still.resolve(7).unwrap();
        assert_eq!(
            resolved.path,
            PathBuf::from("/project/blend/tex/plate_0042.png")
        );
        assert_eq!(
            resolved.frame,
            FrameResolution {
                frame: 0,
                in_range: true
            }
        );
    }

    #[test]
    fn validates_rgba8_and_linear_buffers() {
        assert!(Rgba8Frame::new(0, 1, vec![], FrameColorSpace::Srgb).is_err());
        assert!(Rgba8Frame::new(1, 1, vec![0, 0, 0], FrameColorSpace::Srgb).is_err());
        assert!(Rgba8Frame::new(1, 1, vec![0, 0, 0, 0, 0], FrameColorSpace::Srgb).is_err());
        assert!(Rgba8Frame::new(u32::MAX, u32::MAX, Vec::new(), FrameColorSpace::Srgb).is_err());

        let frame = Rgba8Frame::new(
            2,
            1,
            vec![255, 0, 0, 255, 0, 128, 0, 128],
            FrameColorSpace::Srgb,
        )
        .unwrap();
        assert_eq!(frame.pixel(0, 0), Some([255, 0, 0, 255]));
        assert_eq!(frame.pixel(1, 0), Some([0, 128, 0, 128]));
        assert_eq!(frame.pixel(2, 0), None);
        let linear = frame.to_linear().unwrap();
        assert_eq!(&linear.pixels[0..4], &[1.0, 0.0, 0.0, 1.0]);
        let mid = srgb_to_linear(128.0 / 255.0);
        assert!((linear.pixels[5] - mid).abs() < 1e-6);
        // Straight alpha: RGB is not premultiplied before or after conversion.
        assert!((linear.pixels[7] - 128.0 / 255.0).abs() < 1e-6);
        assert!((linear.pixels[4] - 0.0).abs() < 1e-6);
        assert_eq!(linear.pixels[6], 0.0);

        // Linear-tagged bytes bypass the sRGB curve.
        let linear8 =
            Rgba8Frame::new(1, 1, vec![255, 0, 128, 64], FrameColorSpace::Linear).unwrap();
        let converted = linear8.to_linear().unwrap();
        assert_eq!(converted.pixels[0], 1.0);
        assert_eq!(converted.pixels[1], 0.0);
        assert!((converted.pixels[2] - 128.0 / 255.0).abs() < 1e-6);
        assert!((converted.pixels[3] - 64.0 / 255.0).abs() < 1e-6);

        // Float buffers reject wrong lengths and non-finite values but allow HDR/negatives.
        assert!(LinearRgbaFrame::new(1, 1, vec![0.0; 3]).is_err());
        assert!(LinearRgbaFrame::new(1, 1, vec![0.0, 0.0, 0.0, f32::NAN]).is_err());
        assert!(LinearRgbaFrame::new(1, 1, vec![0.0, 0.0, f32::INFINITY, 1.0]).is_err());
        let hdr = LinearRgbaFrame::new(1, 1, vec![4.0, -1.0, 0.5, 0.25]).unwrap();
        let encoded = hdr.to_rgba8_srgb().unwrap();
        assert_eq!(encoded.color_space, FrameColorSpace::Srgb);
        assert_eq!(encoded.pixel(0, 0), Some([255, 0, 188, 64]));

        // Round-trip through linear is stable to the byte.
        let round = encoded.to_linear().unwrap();
        assert!((round.pixels[0] - 1.0).abs() < 1e-6);
        assert!(round.pixels[1].abs() < 1e-6);
        assert!((round.pixels[2] - 0.5).abs() < 0.005);
        assert!((round.pixels[3] - 0.25).abs() < 0.005);
        assert_eq!(
            DecodedFrame::new_linear(1, 1, vec![1.0, 0.0, 0.0, 1.0])
                .unwrap()
                .to_rgba8_srgb()
                .unwrap()
                .pixels,
            vec![255, 0, 0, 255]
        );
        assert!(DecodedFrame::new_linear(1, 1, vec![f32::NAN; 4]).is_err());
    }

    #[test]
    fn decodes_png_and_jpeg_and_loads_sequence_frames() {
        // PNG keeps straight alpha exactly.
        let png = png_bytes(2, 1, &[[255, 0, 0, 255], [0, 255, 0, 128]]);
        let decoded = DecodedFrame::decode_encoded(&png, FrameColorSpace::Srgb).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (2, 1));
        let DecodedFrame::Rgba8(rgba) = &decoded else {
            panic!("expected RGBA8")
        };
        assert_eq!(rgba.pixels, vec![255, 0, 0, 255, 0, 255, 0, 128]);

        // JPEG decodes to opaque RGBA8.
        let jpeg = jpeg_bytes(3, 2, [255, 0, 0]);
        let decoded = DecodedFrame::decode_encoded(&jpeg, FrameColorSpace::Linear).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (3, 2));
        assert_eq!(decoded.color_space(), FrameColorSpace::Linear);
        let linear = decoded.to_linear().unwrap();
        assert_eq!(linear.pixels.len(), 3 * 2 * 4);
        assert!(linear.pixels[3] == 1.0);
        assert!(linear.pixels[0] > 0.9);

        // Unsupported/corrupt bytes are rejected.
        assert!(DecodedFrame::decode_encoded(&[], FrameColorSpace::Srgb).is_err());
        assert!(DecodedFrame::decode_encoded(b"not an image", FrameColorSpace::Srgb).is_err());

        // Disk load and sequence resolution across scene frames.
        let dir = temp_dir("load");
        std::fs::write(
            dir.join("frame_0001.png"),
            png_bytes(1, 1, &[[255, 0, 0, 255]]),
        )
        .unwrap();
        std::fs::write(
            dir.join("frame_0002.png"),
            png_bytes(1, 1, &[[0, 255, 0, 255]]),
        )
        .unwrap();
        std::fs::write(
            dir.join("frame_0003.png"),
            png_bytes(1, 1, &[[0, 0, 255, 255]]),
        )
        .unwrap();
        // A gap at frame 4 must stop contiguous discovery.
        std::fs::write(
            dir.join("frame_0005.png"),
            png_bytes(1, 1, &[[255, 255, 255, 255]]),
        )
        .unwrap();
        let pattern = dir.join("frame_0001.png").to_string_lossy().into_owned();
        let sequence = ImageSequence::sequence(pattern).with_user(ImageUser {
            start_frame: 10,
            offset: 0,
            cyclic: true,
            duration: 3,
        });
        assert_eq!(sequence.discover_duration().unwrap(), 3);

        let first = sequence.load(10).unwrap();
        assert_eq!(
            first.frame,
            FrameResolution {
                frame: 1,
                in_range: true
            }
        );
        let DecodedFrame::Rgba8(first_px) = &first.image else {
            panic!("expected RGBA8")
        };
        assert_eq!(first_px.pixel(0, 0), Some([255, 0, 0, 255]));

        let wrapped = sequence.load(13).unwrap();
        assert_eq!(
            wrapped.frame,
            FrameResolution {
                frame: 1,
                in_range: true
            }
        );
        assert!(wrapped.path.ends_with("frame_0001.png"));

        let third = sequence.load(12).unwrap();
        let DecodedFrame::Rgba8(third_px) = &third.image else {
            panic!("expected RGBA8")
        };
        assert_eq!(third_px.pixel(0, 0), Some([0, 0, 255, 255]));

        // Out-of-range non-cyclic clamps to the last frame and still decodes.
        let clamped = ImageSequence::sequence(dir.join("frame_0001.png").to_string_lossy())
            .with_user(ImageUser {
                start_frame: 1,
                offset: 0,
                cyclic: false,
                duration: 3,
            });
        let last = clamped.load(99).unwrap();
        assert!(!last.frame.in_range);
        assert!(last.path.ends_with("frame_0003.png"));

        // Missing files fail with context; non-sequence discovery is 1.
        let missing = ImageSequence::sequence(dir.join("missing_0001.png").to_string_lossy());
        assert!(missing.load(1).is_err());
        assert!(missing.discover_duration().is_err());
        assert_eq!(
            ImageSequence::still("anything.png")
                .discover_duration()
                .unwrap(),
            1
        );
        let movie = ImageSequence {
            animated: true,
            expand_frame: false,
            ..ImageSequence::still("clip.mp4")
        };
        assert!(movie.discover_duration().is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn solid(red: u8) -> DecodedFrame {
        DecodedFrame::new_rgba8(1, 1, vec![red, 0, 0, 255], FrameColorSpace::Srgb).unwrap()
    }

    #[test]
    fn resolves_decoded_video_frames_like_blender_movies() {
        let video = DecodedVideo::new((1..=5).map(|n| solid(n as u8)).collect()).unwrap();
        assert_eq!(video.duration(), 5);
        assert_eq!((video.width(), video.height()), (1, 1));
        assert!(video.frame(0).is_none());
        assert!(video.frame(5).is_some());
        assert!(video.frame(6).is_none());

        // Start frame and offset.
        let user = ImageUser {
            start_frame: 10,
            offset: 2,
            cyclic: false,
            duration: 5,
        };
        let resolved = video.resolve(&user, 10).unwrap();
        assert_eq!(resolved.frame_number, 3);
        assert_eq!(resolved.requested_frame, 3);
        assert!(resolved.in_range);
        assert!(!resolved.was_clamped());
        assert_eq!(resolved.frame, &solid(3));

        // Mapping clamps to the configured duration, then the movie clamps to
        // the available decoded frames.
        let wide = ImageUser {
            start_frame: 1,
            offset: 0,
            cyclic: false,
            duration: 10,
        };
        let resolved = video.resolve(&wide, 12).unwrap();
        assert_eq!(resolved.requested_frame, 10);
        assert_eq!(resolved.frame_number, 5);
        assert!(!resolved.in_range);
        assert!(resolved.was_clamped());
        assert_eq!(resolved.frame, &solid(5));

        // Frame zero/negative maps to movie frame 1 (clamp of frame - 1 to 0).
        let resolved = video.resolve(&ImageUser { offset: 0, ..user }, 1).unwrap();
        assert_eq!(resolved.requested_frame, 0);
        assert_eq!(resolved.frame_number, 1);
        assert!(!resolved.in_range);
        assert_eq!(resolved.frame, &solid(1));

        // Cyclic wraps within the configured duration before offset.
        let cyclic = ImageUser {
            start_frame: 1,
            offset: 0,
            cyclic: true,
            duration: 3,
        };
        let resolved = video.resolve(&cyclic, 4).unwrap();
        assert_eq!(resolved.frame_number, 1);
        assert!(resolved.in_range);
        assert_eq!(resolved.frame, &solid(1));
        let resolved = video.resolve(&cyclic, 6).unwrap();
        assert_eq!(resolved.frame_number, 3);
        assert_eq!(resolved.frame, &solid(3));

        // A zero duration adopts the decoded frame count (load_movie_single).
        let auto = ImageUser {
            start_frame: 1,
            offset: 0,
            cyclic: false,
            duration: 0,
        };
        assert_eq!(video.resolve(&auto, 3).unwrap().frame_number, 3);
        assert_eq!(video.resolve(&auto, 3).unwrap().requested_frame, 3);
        let auto_cyclic = ImageUser {
            start_frame: 1,
            offset: 0,
            cyclic: true,
            duration: 0,
        };
        assert_eq!(video.resolve(&auto_cyclic, 7).unwrap().frame_number, 2);
        assert_eq!(video.resolve(&auto_cyclic, 0).unwrap().frame_number, 5);

        // Validation of the video and user.
        assert!(DecodedVideo::new(Vec::new()).is_err());
        assert!(
            DecodedVideo::new(vec![
                DecodedFrame::new_rgba8(1, 1, vec![0; 4], FrameColorSpace::Srgb).unwrap(),
                DecodedFrame::new_rgba8(2, 1, vec![0; 8], FrameColorSpace::Srgb).unwrap(),
            ])
            .is_err()
        );
        let bad = ImageUser {
            duration: -1,
            ..ImageUser::default()
        };
        assert!(video.resolve(&bad, 1).is_err());
    }
}
