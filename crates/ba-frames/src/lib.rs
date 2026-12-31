//! Shared by `render.sequence` and editorial source reads. A pathname is never a
//! hit. The renderer hands us *one* frozen dependency proof, not a scene callback
//! to execute for each frame. Render output directories are disposable copies.
use anyhow::{Context, Result, bail, ensure};
use ba_imaging::{ImageStats, PngChannels};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;
pub mod binary;
pub use binary::KeyHasher;
mod compress;
pub use compress::compress_staged;
mod png8;
mod versions;
pub use versions::Versions;
mod prune;
mod stage;
use stage::Stage;
pub use stage::sweep;

#[cfg(feature = "test-hooks")]
pub static HASH_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub fn sha256(bytes: &[u8]) -> String {
    #[cfg(feature = "test-hooks")]
    HASH_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("{:x}", Sha256::digest(bytes))
}

pub fn file_hash(path: &Path) -> Result<String> {
    #[cfg(feature = "test-hooks")]
    HASH_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut hash = Sha256::new();
    std::io::copy(&mut File::open(path)?, &mut hash)?;
    Ok(format!("{:x}", hash.finalize()))
}

/// Callers use structs, tuples and sorted maps with explicit integer units.
pub fn key(domain: &str, value: &impl Serialize) -> Result<String> {
    #[cfg(feature = "test-hooks")]
    HASH_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut hash = Sha256::new();
    hash.update(domain);
    hash.update([0]);
    serde_json::to_writer(&mut hash, value)?;
    Ok(format!("{:x}", hash.finalize()))
}

pub fn sync_dir(dir: &Path) -> Result<()> {
    #[cfg(unix)]
    File::open(dir)?.sync_all()?;
    #[cfg(not(unix))]
    let _ = dir;
    Ok(())
}

/// Publish only complete bytes, replacing even a previous hard link by name.
pub fn atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path.parent().context("missing parent")?;
    fs::create_dir_all(parent)?;
    let mut file = NamedTempFile::new_in(parent)?;
    file.write_all(bytes)?;
    file.as_file().sync_all()?;
    file.persist(path)?;
    sync_dir(parent)
}

pub fn json(path: &Path, data: &impl Serialize) -> Result<()> {
    atomic(path, &serde_json::to_vec_pretty(data)?)
}

pub fn lock(path: &Path) -> Result<File> {
    fs::create_dir_all(path.parent().context("missing lock parent")?)?;
    let file = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?;
    file.lock()?;
    Ok(file)
}

/// Output image format stored and verified by `ba-frames`.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum FrameFormat {
    #[default]
    #[serde(rename = "PNG")]
    Png,
    #[serde(rename = "OPEN_EXR")]
    OpenExr,
    #[serde(rename = "OPEN_EXR_MULTILAYER")]
    OpenExrMultilayer,
}

impl FrameFormat {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "PNG" => Ok(Self::Png),
            "OPEN_EXR" => Ok(Self::OpenExr),
            "OPEN_EXR_MULTILAYER" => Ok(Self::OpenExrMultilayer),
            other => bail!("unsupported frame format '{other}'"),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Png => "PNG",
            Self::OpenExr => "OPEN_EXR",
            Self::OpenExrMultilayer => "OPEN_EXR_MULTILAYER",
        }
    }

    pub const fn extension(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::OpenExr | Self::OpenExrMultilayer => "exr",
        }
    }

    pub const fn tag(self) -> u8 {
        match self {
            Self::Png => 0,
            Self::OpenExr => 1,
            Self::OpenExrMultilayer => 2,
        }
    }

    pub fn from_tag(tag: u8) -> Result<Self> {
        match tag {
            0 => Ok(Self::Png),
            1 => Ok(Self::OpenExr),
            2 => Ok(Self::OpenExrMultilayer),
            other => bail!("unknown frame format tag {other}"),
        }
    }

    pub const fn is_png(self) -> bool {
        matches!(self, Self::Png)
    }

    pub const fn is_exr(self) -> bool {
        matches!(self, Self::OpenExr | Self::OpenExrMultilayer)
    }

    fn is_default(&self) -> bool {
        *self == Self::Png
    }
}

/// A global change invalidates the whole take. Only an adapter with a
/// *proven* local footprint may put dependencies in `mapped` instead.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Frozen {
    pub scene: String,
    pub renderer: String,
    pub size: [u32; 2],
    #[serde(default, skip_serializing_if = "FrameFormat::is_default")]
    pub file_format: FrameFormat,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub passes: Vec<String>,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "frame_map"
    )]
    pub mapped: BTreeMap<i32, String>,
}

// Internally tagged variants buffer the object before replaying it into
// Frozen. At that boundary the JSON keys are strings, not integer map keys.
fn frame_map<'de, D: serde::Deserializer<'de>>(d: D) -> Result<BTreeMap<i32, String>, D::Error> {
    use serde::de::Error;
    BTreeMap::<String, String>::deserialize(d)?
        .into_iter()
        .map(|(name, hash)| {
            let frame = name.parse::<i32>().map_err(D::Error::custom)?;
            if name != frame.to_string() {
                return Err(D::Error::custom("noncanonical frame number"));
            }
            Ok((frame, hash))
        })
        .collect()
}

/// Only an exact renderer can populate a Frozen proof. Mixed farm
/// previews are verified and delivered but are not reusable evidence.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Provenance {
    Exact,
    Mixed,
}

impl Frozen {
    pub fn new(size: [u32; 2], scene: &impl Serialize, renderer: &impl Serialize) -> Result<Self> {
        Ok(Self {
            size,
            scene: key("scene:v1", scene)?,
            renderer: key("renderer:v1", renderer)?,
            file_format: FrameFormat::Png,
            camera: None,
            passes: Vec::new(),
            mapped: BTreeMap::new(),
        })
    }

    /// Construct a `Frozen` proof from pre-hashed binary digests (zero JSON).
    pub fn from_digests(size: [u32; 2], scene: String, renderer: String) -> Self {
        Self {
            scene,
            renderer,
            size,
            file_format: FrameFormat::Png,
            camera: None,
            passes: Vec::new(),
            mapped: BTreeMap::new(),
        }
    }

    pub fn with_format(mut self, file_format: FrameFormat) -> Self {
        self.file_format = file_format;
        self
    }

    pub fn with_camera(mut self, camera: Option<String>) -> Self {
        self.camera = camera;
        self
    }

    /// Attach a canonicalized (sorted, deduplicated) list of requested passes.
    pub fn with_passes(mut self, passes: impl IntoIterator<Item = impl Into<String>>) -> Self {
        let mut set = std::collections::BTreeSet::new();
        for p in passes {
            set.insert(p.into());
        }
        self.passes = set.into_iter().collect();
        self
    }

    /// True for an unextended PNG proof that preserves exact legacy v1 keys and sidecars.
    pub fn is_legacy_png(&self) -> bool {
        self.file_format == FrameFormat::Png && self.camera.is_none() && self.passes.is_empty()
    }

    /// Deterministic packed-binary SHA-256 digest of the canonical pass list.
    pub fn passes_digest(&self) -> Option<String> {
        if self.passes.is_empty() {
            return None;
        }
        let mut sorted = self.passes.clone();
        sorted.sort();
        sorted.dedup();
        let mut h = KeyHasher::new("passes:v1");
        h.u32(sorted.len() as u32);
        for p in &sorted {
            h.str(p);
        }
        Some(h.finish_hex())
    }

    fn take_id(&self) -> Result<String> {
        if self.is_legacy_png() {
            return key("take:v1", &(&self.scene, &self.renderer, self.size));
        }
        let mut h = KeyHasher::new("take:v2");
        h.str(&self.scene)
            .str(&self.renderer)
            .u32(self.size[0])
            .u32(self.size[1])
            .u8(self.file_format.tag())
            .opt_str(self.camera.as_deref())
            .opt_str(self.passes_digest().as_deref());
        Ok(h.finish_hex())
    }

    pub fn frame_key(&self, frame: i32) -> Result<String> {
        if self.is_legacy_png() {
            return key(
                "baku.source.png:v1",
                &(
                    &self.scene,
                    &self.renderer,
                    self.size,
                    frame,
                    self.mapped.get(&frame),
                ),
            );
        }
        let domain = match self.file_format {
            FrameFormat::Png => "baku.source.png:v2",
            FrameFormat::OpenExr => "baku.source.exr:v1",
            FrameFormat::OpenExrMultilayer => "baku.source.exr_multilayer:v1",
        };
        let mut h = KeyHasher::new(domain);
        h.str(&self.scene)
            .str(&self.renderer)
            .u32(self.size[0])
            .u32(self.size[1])
            .u8(self.file_format.tag())
            .opt_str(self.camera.as_deref())
            .opt_str(self.passes_digest().as_deref())
            .i32(frame)
            .opt_str(self.mapped.get(&frame).map(String::as_str));
        Ok(h.finish_hex())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Receipt {
    pub frame: i32,
    pub key: String,
    pub blob: String,
    pub pixels: String,
    pub bytes: u64,
    pub depth: u8,
    pub alpha: bool,
    #[serde(default, skip_serializing_if = "FrameFormat::is_default")]
    pub format: FrameFormat,
    pub stats: ImageStats,
}

/// Stored separately from ephemeral run statistics, so the same take always
/// has the same identity, whether freshly rendered or resumed.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub frozen: Frozen,
    pub frames: Vec<Receipt>,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Report {
    pub requested: usize,
    pub hit_verified: usize,
    pub rematerialized: usize,
    pub rendered: usize,
    pub rejected: usize,
    /// Inclusive, preserves source phase/stride.
    pub runs: Vec<[i32; 3]>,
}

pub fn path(dir: &Path, frame: i32) -> PathBuf {
    path_for(dir, frame, FrameFormat::Png)
}

pub fn path_for(dir: &Path, frame: i32, format: FrameFormat) -> PathBuf {
    dir.join(format!("frame_{frame:04}.{}", format.extension()))
}

/// Split on discontinuities *before* applying the chunk cap. Passing a sparse
/// vector to a first/last renderer would overwrite intervening good frames.
pub fn runs(frames: &[i32], step: i32, limit: usize) -> impl Iterator<Item = &[i32]> {
    frames
        .chunk_by(move |a, b| a.checked_add(step) == Some(*b))
        .flat_map(move |run| run.chunks(limit.max(1)))
}

// Many display decoders intentionally ignore the Adler trailer, or stop
// after the final scanline. Feed *one* checked zlib stream across all IDAT
// chunks and insist on stream end, even if the display decoder sees pixels.
struct RasterStream {
    z: flate2::Decompress,
    buffer: Vec<u8>,
    retain: bool,
    expected: u64,
    finished: bool,
}

impl RasterStream {
    fn new([w, h]: [u32; 2], depth: u8, color: u8, interlace: u8, decode: bool) -> Result<Self> {
        let channels = match color {
            0 => 1,
            2 => 3,
            4 => 2,
            6 => 4,
            _ => bail!("unsupported PNG color"),
        };
        ensure!(
            matches!(depth, 8 | 16) && interlace <= 1 && w != 0 && h != 0,
            "invalid PNG raster"
        );
        let stride = channels * u64::from(depth / 8);
        // Count the filter byte for every nonempty row, including each
        // Adam7 pass. Bound the inflate before allocating a decoded image.
        let [w, h] = [u64::from(w), u64::from(h)];
        let bytes = w
            .checked_mul(h)
            .and_then(|pixels| pixels.checked_mul(stride))
            .context("oversized PNG raster")?;
        ensure!(bytes <= isize::MAX as u64, "oversized PNG raster");
        let pass = |x, y, dx, dy| {
            let width = w.saturating_sub(x).div_ceil(dx);
            if width == 0 {
                0
            } else {
                (1 + width * stride) * h.saturating_sub(y).div_ceil(dy)
            }
        };
        let expected = if interlace == 0 {
            pass(0, 0, 1, 1)
        } else {
            [
                (0, 0, 8, 8),
                (4, 0, 8, 8),
                (0, 4, 4, 8),
                (2, 0, 4, 4),
                (0, 2, 2, 4),
                (1, 0, 2, 2),
                (0, 1, 1, 2),
            ]
            .into_iter()
            .map(|(x, y, dx, dy)| pass(x, y, dx, dy))
            .sum()
        };
        let retain = decode
            && depth == 8
            && interlace == 0
            && matches!(color, 2 | 6)
            && expected <= 64 << 20;
        Ok(Self {
            z: flate2::Decompress::new(true),
            // Reuse a bounded inflate buffer across all the IDAT chunks.
            buffer: if retain {
                Vec::with_capacity(expected as usize + 1)
            } else {
                vec![0; expected.min(128 * 1024) as usize]
            },
            retain,
            expected,
            finished: false,
        })
    }

    fn feed(&mut self, mut input: &[u8], last: bool) -> Result<()> {
        use flate2::{FlushDecompress, Status};
        while !input.is_empty() || (last && !self.finished) {
            ensure!(!self.finished, "trailing PNG image data");
            let before = (self.z.total_in(), self.z.total_out());
            let flush = if last {
                FlushDecompress::Finish
            } else {
                FlushDecompress::None
            };
            let status = if self.retain {
                self.z.decompress_vec(input, &mut self.buffer, flush)
            } else {
                self.z.decompress(input, &mut self.buffer, flush)
            }
            .context("bad PNG zlib stream")?;
            input = &input[(self.z.total_in() - before.0) as usize..];
            ensure!(
                self.z.total_out() <= self.expected,
                "oversized PNG image data"
            );
            self.finished = status == Status::StreamEnd;
            ensure!(
                self.finished || before != (self.z.total_in(), self.z.total_out()),
                "incomplete PNG zlib stream"
            );
        }
        ensure!(
            !last || self.z.total_out() == self.expected,
            "wrong PNG scanline count"
        );
        Ok(())
    }
}

// A decoder can stop after the last IDAT scanline. Check all chunks including
// CRCs and IEND so that a truncated, partially flushed PNG cannot be accepted.
fn check_png(
    data: &[u8],
    size: [u32; 2],
    decode: bool,
    mut color: impl FnMut(&[u8]),
) -> Result<Option<image::DynamicImage>> {
    ensure!(
        data.starts_with(b"\x89PNG\r\n\x1a\n"),
        "empty or invalid PNG"
    );
    let mut chunks = &data[8..];
    let mut raster: Option<RasterStream> = None;
    let mut after_data = false;
    loop {
        ensure!(chunks.len() >= 12, "truncated PNG: missing IEND");
        let n = u32::from_be_bytes(chunks[..4].try_into()?) as usize;
        ensure!(n <= chunks.len() - 12, "truncated PNG chunk");
        let chunk = &chunks[..12 + n];
        ensure!(
            crc32fast::hash(&chunk[4..8 + n]) == u32::from_be_bytes(chunk[8 + n..].try_into()?),
            "PNG CRC mismatch"
        );
        if raster.as_ref().is_some_and(|r| r.z.total_in() != 0)
            && !matches!(&chunk[4..8], b"IDAT" | b"IEND")
        {
            after_data = true;
        }
        match &chunk[4..8] {
            b"IHDR" => {
                ensure!(
                    n == 13
                        && chunk[8..12] == size[0].to_be_bytes()
                        && chunk[12..16] == size[1].to_be_bytes(),
                    "expected PNG dimensions {}x{}",
                    size[0],
                    size[1]
                );
                ensure!(raster.is_none(), "duplicate PNG header");
                raster = Some(RasterStream::new(
                    size, chunk[16], chunk[17], chunk[20], decode,
                )?);
                color(&chunk[8..18]);
            }
            b"IDAT" => raster
                .as_mut()
                .context("missing PNG header")?
                .feed(&chunk[8..8 + n], false)?,
            b"gAMA" | b"cHRM" | b"iCCP" | b"sRGB" | b"cICP" | b"sBIT" => color(chunk),
            b"acTL" => bail!("animated PNG is not a single source frame"),
            b"IEND" => {
                ensure!(n == 0 && chunks.len() == 12, "invalid PNG end");
                let mut raster = raster.context("missing PNG header")?;
                raster.feed(&[], true)?;
                return if raster.retain && !after_data {
                    Ok(png8::decode(data, raster.buffer))
                } else {
                    Ok(None)
                };
            }
            _ => {}
        }
        chunks = &chunks[12 + n..];
    }
}

fn stats(decoded: image::DynamicImage) -> Result<ImageStats> {
    if !decoded.color().has_alpha() {
        return Ok(ba_imaging::compute_image_stats_from_rgb8(
            &decoded.into_rgb8(),
        ));
    }
    let rgba = decoded.into_rgba8();
    ba_imaging::compute_image_stats_from_pixels(
        rgba.width(),
        rgba.height(),
        rgba.as_raw(),
        PngChannels::Rgba,
    )
    .map_err(anyhow::Error::msg)
}

pub fn verify(proof: &Frozen, frame: i32, data: &[u8]) -> Result<Receipt> {
    if proof.file_format.is_exr() {
        let mut pixels = Sha256::new();
        pixels.update(b"pixels:exr:v1");
        let info = ba_imaging::verify_exr(data, Some(proof.size), |bytes| pixels.update(bytes))
            .map_err(anyhow::Error::msg)?;
        if proof.file_format == FrameFormat::OpenExrMultilayer {
            ensure!(
                info.has_named_layers,
                "expected multilayer EXR with named layers"
            );
        }
        return Ok(Receipt {
            frame,
            key: proof.frame_key(frame)?,
            blob: sha256(data),
            pixels: format!("{:x}", pixels.finalize()),
            bytes: data.len() as u64,
            depth: info.depth,
            alpha: info.alpha,
            format: proof.file_format,
            stats: info.stats,
        });
    }
    let mut pixels = Sha256::new();
    pixels.update(b"pixels:v1");
    let decoded = match check_png(data, proof.size, true, |bytes| pixels.update(bytes))? {
        Some(img) => img,
        None => image::load_from_memory_with_format(data, image::ImageFormat::Png)?,
    };
    let alpha = decoded.color().has_alpha();
    pixels.update(decoded.as_bytes());
    let stats = stats(decoded)?;
    Ok(Receipt {
        frame,
        key: proof.frame_key(frame)?,
        blob: sha256(data),
        pixels: format!("{:x}", pixels.finalize()),
        bytes: data.len() as u64,
        depth: data[24],
        alpha,
        format: FrameFormat::Png,
        stats,
    })
}

fn read_png(file: &Path) -> Result<Vec<u8>> {
    let mut src = File::open(file)?;
    let meta = src.metadata()?;
    ensure!(meta.is_file() && meta.len() >= 1, "empty PNG");
    let len = usize::try_from(meta.len()).context("PNG file size overflow")?;
    let mut bytes = Vec::with_capacity(len);
    src.read_to_end(&mut bytes)?;
    Ok(bytes)
}

fn read_frame(file: &Path, format: FrameFormat) -> Result<Vec<u8>> {
    if format.is_png() {
        return read_png(file);
    }
    let mut src = File::open(file)?;
    let meta = src.metadata()?;
    ensure!(meta.is_file() && meta.len() >= 1, "empty or invalid EXR");
    let len = usize::try_from(meta.len()).context("EXR file size overflow")?;
    let mut bytes = Vec::with_capacity(len);
    src.read_to_end(&mut bytes)?;
    Ok(bytes)
}

pub(crate) fn read_receipt_file(path: &Path) -> Result<Receipt> {
    let raw = fs::read(path)?;
    if path.extension().is_some_and(|e| e == binary::RECEIPT_EXT) {
        binary::decode_receipt(&raw)
    } else {
        Ok(serde_json::from_slice(&raw)?)
    }
}

fn encode_receipt_for(proof: &Frozen, r: &Receipt) -> Result<Vec<u8>> {
    if proof.is_legacy_png() {
        Ok(serde_json::to_vec_pretty(r)?)
    } else {
        binary::encode_receipt(r)
    }
}

#[derive(Debug, Clone)]
pub struct Store {
    root: PathBuf,
}

/// Notifications run on the calling thread, where the renderer owns its
/// job scope and GPU slot. A retry has a new, smaller pending list.
pub enum Event<'a> {
    Hit(i32),
    Pending(&'a [i32]),
    Rendered,
    Verified(i32),
}

// Keep Blender and progress on their actor. A bounded channel per lane
// streams verified frames back in request order, without waiting for the
// whole take or holding its decoded pixels in memory.
fn parallel<T: Send>(
    size: [u32; 2],
    budget: usize,
    frames: &[i32],
    op: impl Fn(i32) -> Result<T> + Sync,
    mut accept: impl FnMut(i32, T) -> Result<()>,
) -> Result<()> {
    let pixels = u64::from(size[0]) * u64::from(size[1]);
    let width = (((budget as u64 * (4 << 20)) / pixels.max(1)).clamp(1, budget as u64) as usize)
        .min(frames.len());
    if width <= 1 {
        for &f in frames {
            accept(f, op(f)?)?;
        }
        return Ok(());
    }
    std::thread::scope(|scope| {
        let op = &op;
        let lanes: Vec<_> = (0..width)
            .map(|i| {
                let (tx, rx) = std::sync::mpsc::sync_channel(1);
                scope.spawn(move || {
                    for &f in frames[i..].iter().step_by(width) {
                        if tx.send(op(f)).is_err() {
                            break;
                        }
                    }
                });
                rx
            })
            .collect();
        for (&f, lane) in frames.iter().zip(lanes.iter().cycle()) {
            accept(f, lane.recv()??)?;
        }
        Ok(())
    })
}

impl Store {
    pub fn sweep(&self) {
        sweep(&self.root);
    }

    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn from_env() -> Option<Self> {
        std::env::var_os("BAKU_FRAME_STORE")
            .filter(|p| !p.is_empty())
            .map(Self::new)
    }

    pub fn blob(&self, receipt: &Receipt) -> Result<PathBuf> {
        ensure!(
            receipt.blob.len() == 64 && receipt.blob.bytes().all(|b| b.is_ascii_hexdigit()),
            "invalid blob ID"
        );
        Ok(self
            .root
            .join("blobs")
            .join(format!("{}.{}", receipt.blob, receipt.format.extension())))
    }

    fn receipt(&self, proof: &Frozen, key: &str) -> PathBuf {
        let ext = if proof.is_legacy_png() {
            "json"
        } else {
            binary::RECEIPT_EXT
        };
        self.root.join("frames").join(format!("{key}.{ext}"))
    }

    /// Validate content even on a warm hit. No reliance on mtime, directory
    /// entries, filenames, a previous process' trust or symlink identity.
    fn hit(&self, proof: &Frozen, f: i32, path: &Path) -> Result<(Receipt, Vec<u8>)> {
        let receipt = read_receipt_file(path)?;
        let bytes = read_frame(&self.blob(&receipt)?, proof.file_format)?;
        ensure!(
            receipt == verify(proof, f, &bytes)?,
            "stale receipt at frame {f}"
        );
        Ok((receipt, bytes))
    }

    /// Resolve receipts from an independently content-addressed reel. Unlike
    /// a renderer, the importer already verified and pinned the exact PNG,
    /// pixels and statistics. Never trust a store receipt on its own.
    pub fn resolve_pinned<'a>(
        &self,
        proof: &Frozen,
        frames: &[i32],
        pinned: impl Fn(i32) -> &'a Receipt + Sync,
        restore: impl Fn(i32) -> Result<Vec<u8>> + Sync,
    ) -> Result<(Manifest, Report)> {
        self.resolve_pinned_with(
            proof,
            frames,
            |f| Ok(pinned(f)),
            restore,
            &Versions::default(),
        )
    }

    /// Build-only memoization. The reel page still independently pins
    /// every field of the receipt, including the compressed byte digest.
    pub fn resolve_pinned_with<'a>(
        &self,
        proof: &Frozen,
        frames: &[i32],
        pinned: impl Fn(i32) -> Result<&'a Receipt> + Sync,
        restore: impl Fn(i32) -> Result<Vec<u8>> + Sync,
        versions: &Versions,
    ) -> Result<(Manifest, Report)> {
        ensure!(
            !frames.is_empty() && frames.windows(2).all(|p| p[0] < p[1]),
            "expected ordered unique frames"
        );
        let id = proof.take_id()?;
        let _read = self.pin()?;
        let _lease = lock(&self.root.join("leases").join(id))?;
        let mut report = Report {
            requested: frames.len(),
            ..Default::default()
        };
        let mut restored = Vec::new();
        let mut receipts = Vec::with_capacity(frames.len());
        // Both files are disposable copies of durable originals. Replace by
        // name atomically; a torn or lost copy is a miss on the next read.
        let replace = |path: &Path, bytes: &[u8]| -> Result<()> {
            let dir = path.parent().context("missing store directory")?;
            fs::create_dir_all(dir)?;
            let mut tmp = NamedTempFile::new_in(dir)?;
            tmp.write_all(bytes)?;
            tmp.persist(path)?;
            Ok(())
        };
        parallel(
            proof.size,
            // A cold sealed reel verifies independent images. For
            // repeat builds the same four metadata lanes are sufficient.
            if versions.has_previous() {
                4
            } else {
                std::thread::available_parallelism()
                    .map_or(1, usize::from)
                    .min(16)
            },
            frames,
            |f| {
                let r = pinned(f)?;
                ensure!(
                    r.frame == f && r.key == proof.frame_key(f)?,
                    "wrong pinned frame {f}"
                );
                let path = self.receipt(proof, &r.key);
                let blob = self.blob(r)?;
                let pin = if proof.is_legacy_png() {
                    key("sealed-receipt:v1", r)?
                } else {
                    sha256(&binary::encode_receipt(r)?)
                };
                let check_receipt = || {
                    versions.verify(&path, &pin, || {
                        let found = read_receipt_file(&path)?;
                        ensure!(found == *r, "different receipt");
                        Ok(())
                    })
                };
                let check_blob = || {
                    versions.verify(&blob, &r.blob, || {
                        let bytes = read_frame(&blob, proof.file_format)?;
                        ensure!(
                            bytes.len() as u64 == r.bytes && sha256(&bytes) == r.blob,
                            "changed frame blob"
                        );
                        Ok(())
                    })
                };
                if check_receipt().is_ok() {
                    if check_blob().is_ok() {
                        return Ok((r.clone(), None));
                    }
                } else if let Ok((other, _)) = self.hit(proof, f, &path) {
                    // A shared render can use different PNG compression.
                    ensure!(other.pixels == r.pixels, "pixel drift at frame {f}");
                    return Ok((other, None));
                }
                let rejected = path.exists();
                let bytes = restore(f)?;
                ensure!(verify(proof, f, &bytes)? == *r, "changed pinned frame {f}");
                if check_blob().is_err() {
                    replace(&blob, &bytes)?;
                    check_blob()?;
                }
                replace(&path, &encode_receipt_for(proof, r)?)?;
                check_receipt()?;
                Ok((r.clone(), Some(rejected)))
            },
            |f, (r, miss)| {
                receipts.push(r);
                if let Some(rejected) = miss {
                    report.rejected += usize::from(rejected);
                    restored.push(f);
                } else {
                    report.hit_verified += 1;
                }
                Ok(())
            },
        )?;
        report.rendered = restored.len();
        report.runs = runs(&restored, 1, 48)
            .map(|run| [run[0], run[run.len() - 1], 1])
            .collect();
        Ok((
            Manifest {
                frozen: proof.clone(),
                frames: receipts,
            },
            report,
        ))
    }

    /// `render` must write one numbered PNG per frame to the empty staging
    /// directory. Each accepted frame survives a failure in a later chunk.
    /// Lease the *take*, including across processes, for lookup through commit.
    /// This coalesces overlapping readers without unbounded per-frame lock sets.
    pub fn resolve(
        &self,
        proof: &Frozen,
        frames: &[i32],
        step: i32,
        chunk: usize,
        out: Option<&Path>,
        render: impl FnMut(&[i32], &Path) -> Result<()>,
    ) -> Result<(Manifest, Report)> {
        self.resolve_with_progress(proof, frames, step, chunk, out, render, |_| Ok(()))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn resolve_with_progress(
        &self,
        proof: &Frozen,
        frames: &[i32],
        step: i32,
        chunk: usize,
        out: Option<&Path>,
        mut render: impl FnMut(&[i32], &Path) -> Result<()>,
        notify: impl FnMut(Event<'_>) -> Result<()>,
    ) -> Result<(Manifest, Report)> {
        self.resolve_with_provenance(
            proof,
            frames,
            step,
            chunk,
            out,
            |run, stage| {
                render(run, stage)?;
                Ok(Provenance::Exact)
            },
            notify,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn resolve_with_provenance(
        &self,
        proof: &Frozen,
        frames: &[i32],
        step: i32,
        chunk: usize,
        out: Option<&Path>,
        mut render: impl FnMut(&[i32], &Path) -> Result<Provenance>,
        mut notify: impl FnMut(Event<'_>) -> Result<()>,
    ) -> Result<(Manifest, Report)> {
        let mut exact_take = true;
        ensure!(
            !frames.is_empty()
                && step > 0
                && chunk > 0
                && frames.windows(2).all(|pair| pair[0] < pair[1]),
            "expected ordered unique frames, positive step and chunk size"
        );
        let id = proof.take_id()?;
        let _read = self.pin()?;
        let _lease = lock(&self.root.join("leases").join(id))?;
        sweep(&self.root);
        let mut report = Report {
            requested: frames.len(),
            ..Default::default()
        };
        let mut verified = BTreeMap::new();
        let mut missing = Vec::new();
        parallel(
            proof.size,
            4,
            frames,
            |f| -> Result<_> {
                let path = self.receipt(proof, &proof.frame_key(f)?);
                match self.hit(proof, f, &path) {
                    Ok((r, bytes)) => {
                        let copied = match out {
                            Some(dir) => materialize(dir, &r, &bytes)?,
                            None => false,
                        };
                        Ok((Some(r), copied))
                    }
                    Err(_) => Ok((None, path.exists())),
                }
            },
            |f, hit| {
                match hit {
                    (Some(r), copied) => {
                        report.rematerialized += usize::from(copied);
                        verified.insert(f, r);
                        report.hit_verified += 1;
                        notify(Event::Hit(f))?;
                    }
                    (None, rejected) => {
                        report.rejected += usize::from(rejected);
                        missing.push(f);
                    }
                }
                Ok(())
            },
        )?;
        // Checkpoint every good file even when the renderer silently left
        // some empty. Give only those independent holes one fresh attempt.
        for attempt in 0..2 {
            let mut retry = Vec::new();
            notify(Event::Pending(&missing))?;
            for run in runs(&missing, step, chunk) {
                let stage = Stage::new(&self.root)?;
                report.runs.push([run[0], run[run.len() - 1], step]);
                let exact = render(run, &stage.frames)? == Provenance::Exact;
                exact_take &= exact;
                if run.last() == missing.last() {
                    notify(Event::Rendered)?;
                }
                report.rendered += run.len();
                parallel(
                    proof.size,
                    4,
                    run,
                    |f| -> Result<Option<Receipt>> {
                        let data = read_frame(
                            &path_for(&stage.frames, f, proof.file_format),
                            proof.file_format,
                        )
                        .and_then(|bytes| Ok((verify(proof, f, &bytes)?, bytes)));
                        let (r, bytes) = match data {
                            Ok(data) => data,
                            Err(_) if attempt == 0 => return Ok(None),
                            Err(e) => {
                                return Err(e).with_context(|| {
                                    format!(
                                        "{} after retry",
                                        frame_error(out, f, proof.file_format)
                                    )
                                });
                            }
                        };
                        if exact {
                            let blob = self.blob(&r)?;
                            if file_hash(&blob).ok().as_ref() != Some(&r.blob) {
                                atomic(&blob, &bytes)?;
                            }
                            atomic(&self.receipt(proof, &r.key), &encode_receipt_for(proof, &r)?)?;
                        }
                        if let Some(out) = out {
                            materialize(out, &r, &bytes)?;
                        }
                        Ok(Some(r))
                    },
                    |f, result| {
                        if let Some(receipt) = result {
                            verified.insert(f, receipt);
                            notify(Event::Verified(f))?;
                        } else {
                            retry.push(f);
                            report.rejected += 1;
                        }
                        Ok(())
                    },
                )?;
            }
            if retry.is_empty() {
                break;
            }
            missing = retry;
        }
        let manifest = Manifest {
            frozen: proof.clone(),
            frames: verified.into_values().collect(),
        };
        if let Some(dir) = out.filter(|_| exact_take) {
            if proof.is_legacy_png() {
                json(&dir.join("frame-report.json"), &report)?;
                json(&dir.join("frames.json"), &manifest)?;
            } else {
                atomic(&dir.join(binary::REPORT_FILE), &binary::encode_report(&report)?)?;
                atomic(
                    &dir.join(binary::MANIFEST_FILE),
                    &binary::encode_manifest(&manifest)?,
                )?;
            }
        }
        Ok((manifest, report))
    }
}

fn materialize(dir: &Path, r: &Receipt, bytes: &[u8]) -> Result<bool> {
    let dst = path_for(dir, r.frame, r.format);
    if file_hash(&dst).ok().as_ref() == Some(&r.blob) {
        return Ok(false);
    }
    atomic(&dst, bytes)?;
    Ok(true)
}

/// Retire only our own delivery sidecars. A cold job may target a directory
/// containing unrelated, user-authored files of the same name.
pub fn delivery_sidecars(dir: &Path) -> std::io::Result<Vec<PathBuf>> {
    fn recognized<T: serde::de::DeserializeOwned>(path: &Path) -> std::io::Result<bool> {
        let meta = match fs::symlink_metadata(path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            result => result?,
        };
        Ok(meta.is_file()
            && serde_json::from_reader::<_, T>(std::io::BufReader::new(File::open(path)?)).is_ok())
    }
    fn recognized_bin(path: &Path, check: fn(&[u8]) -> bool) -> std::io::Result<bool> {
        let meta = match fs::symlink_metadata(path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            result => result?,
        };
        Ok(meta.is_file() && fs::read(path).is_ok_and(|b| check(&b)))
    }
    let mut files = Vec::new();
    let manifest = dir.join("frames.json");
    let report = dir.join("frame-report.json");
    if recognized::<Manifest>(&manifest)? {
        files.push(manifest);
    }
    if recognized::<Report>(&report)? {
        files.push(report);
    }
    let bin_manifest = dir.join(binary::MANIFEST_FILE);
    let bin_report = dir.join(binary::REPORT_FILE);
    if recognized_bin(&bin_manifest, |b| binary::decode_manifest(b).is_ok())? {
        files.push(bin_manifest);
    }
    if recognized_bin(&bin_report, |b| binary::decode_report(b).is_ok())? {
        files.push(bin_report);
    }
    Ok(files)
}

/// Retire a previous cached delivery when an uncached take replaces it.
pub fn retire_delivery(dir: &Path) -> Result<()> {
    for path in delivery_sidecars(dir)? {
        fs::remove_file(path)?;
        sync_dir(dir)?;
    }
    Ok(())
}

fn frame_error(out: Option<&Path>, f: i32, format: FrameFormat) -> String {
    match out {
        Some(dir) => format!(
            "invalid rendered frame {f}: {}",
            path_for(dir, f, format).display()
        ),
        None => format!("invalid rendered frame {f}"),
    }
}

/// Uncached sequences need the raster checks and stats, but have no use
/// for a source key, blob digest, pixel digest or persistent receipt.
pub fn render_once(
    out: &Path,
    size: Option<[u32; 2]>,
    frames: &[i32],
    step: i32,
    chunk: usize,
    render: impl FnMut(&[i32], &Path) -> Result<()>,
) -> Result<Vec<ImageStats>> {
    render_once_with_progress(out, size, frames, step, chunk, render, |_| Ok(()))
}

pub fn render_once_with_progress(
    out: &Path,
    size: Option<[u32; 2]>,
    frames: &[i32],
    step: i32,
    chunk: usize,
    render: impl FnMut(&[i32], &Path) -> Result<()>,
    notify: impl FnMut(Event<'_>) -> Result<()>,
) -> Result<Vec<ImageStats>> {
    render_once_with_format(
        out,
        size,
        FrameFormat::Png,
        frames,
        step,
        chunk,
        render,
        notify,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn render_once_with_format(
    out: &Path,
    size: Option<[u32; 2]>,
    format: FrameFormat,
    frames: &[i32],
    step: i32,
    chunk: usize,
    mut render: impl FnMut(&[i32], &Path) -> Result<()>,
    mut notify: impl FnMut(Event<'_>) -> Result<()>,
) -> Result<Vec<ImageStats>> {
    ensure!(
        !frames.is_empty() && step > 0 && chunk > 0 && frames.windows(2).all(|w| w[0] < w[1]),
        "expected ordered unique frames, positive step and chunk size"
    );
    sweep(out);
    let stage = Stage::new(out)?;
    for run in runs(frames, step, chunk) {
        render(run, &stage.frames)?;
    }
    // The owner can release GPU admission before even opening a frame.
    notify(Event::Rendered)?;
    let mut result = Vec::with_capacity(frames.len());
    parallel(
        size.unwrap_or([4096, 4096]),
        4,
        frames,
        |f| {
            let inspect = || -> Result<ImageStats> {
                let bytes = read_frame(&path_for(&stage.frames, f, format), format)?;
                if format.is_exr() {
                    let info = ba_imaging::verify_exr(&bytes, size, |_| {})
                        .map_err(anyhow::Error::msg)?;
                    if format == FrameFormat::OpenExrMultilayer {
                        ensure!(
                            info.has_named_layers,
                            "expected multilayer EXR with named layers"
                        );
                    }
                    return Ok(info.stats);
                }
                let expected = match size {
                    Some(size) => size,
                    None => {
                        let header = bytes.get(16..24).context("missing PNG dimensions")?;
                        [
                            u32::from_be_bytes(header[..4].try_into()?),
                            u32::from_be_bytes(header[4..].try_into()?),
                        ]
                    }
                };
                let decoded = match check_png(&bytes, expected, true, |_| {})? {
                    Some(img) => img,
                    None => image::load_from_memory_with_format(&bytes, image::ImageFormat::Png)?,
                };
                stats(decoded)
            };
            inspect().with_context(|| frame_error(Some(out), f, format))
        },
        |f, s| {
            notify(Event::Verified(f))?;
            if result.is_empty() {
                retire_delivery(out)?;
            }
            let public = path_for(out, f, format);
            fs::rename(path_for(&stage.frames, f, format), &public)
                .with_context(|| format!("publish {}", public.display()))?;
            result.push(s);
            Ok(())
        },
    )?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_raster_guard_checks_overflow_without_a_fixed_byte_cap() {
        assert!(RasterStream::new([65_536, 65_536], 8, 2, 0, false).is_ok());
        assert!(RasterStream::new([u32::MAX, u32::MAX], 16, 6, 0, false).is_err());
        assert!(RasterStream::new([0, 1], 8, 2, 0, false).is_err());
    }
}
