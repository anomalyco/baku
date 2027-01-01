//! Thin pure-RPC client for `ba_frames` (`blood/ba-frames`), drop-in
//! compatible with the public API of the `ba-frames` crate.
//!
//! No PNG/EXR verification, frame-store, receipt/manifest/report codec,
//! validation-set, staging or key logic lives in this crate: every operation
//! is marshalled over packed little-endian payloads to the pure-Blood
//! `ba_data` dispatcher (`blood/ba-data/frames_ops.blood`).

use anyhow::{Context, Result};
use ba_imaging::ImageStats;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    path::{Path, PathBuf},
};

use crate::{
    hook,
    wire::{R, W},
};

const OP_SHA256_HEX: u32 = 0x0600;
const OP_FILE_HASH: u32 = 0x0601;
const OP_KEY_RAW: u32 = 0x0602;
const OP_SYNC_DIR: u32 = 0x0603;
const OP_ATOMIC_WRITE: u32 = 0x0604;
const OP_FRAME_PATH_FOR: u32 = 0x0605;
const OP_FRAME_RUNS: u32 = 0x0606;
const OP_VERIFY_FRAME: u32 = 0x0607;
const OP_PASSES_DIGEST: u32 = 0x0608;
const OP_FRAME_KEY: u32 = 0x060A;
const OP_KEYHASHER_FINISH: u32 = 0x060B;
const OP_ENCODE_RECEIPT: u32 = 0x060C;
const OP_DECODE_RECEIPT: u32 = 0x060D;
const OP_ENCODE_MANIFEST: u32 = 0x060E;
const OP_DECODE_MANIFEST: u32 = 0x060F;
const OP_ENCODE_REPORT: u32 = 0x0610;
const OP_DECODE_REPORT: u32 = 0x0611;
const OP_COMPRESS_STAGED: u32 = 0x0612;
const OP_VERSIONS_NEW: u32 = 0x0613;
const OP_VERSIONS_DROP: u32 = 0x0614;
const OP_VERSIONS_HAS_PREVIOUS: u32 = 0x0615;
const OP_VERSIONS_UNCHANGED: u32 = 0x0616;
const OP_VERSIONS_COPY: u32 = 0x0617;
const OP_VERSIONS_PUBLISHED: u32 = 0x0618;
const OP_VERSIONS_RESTORE: u32 = 0x0619;
const OP_VERSIONS_SNAPSHOT: u32 = 0x061A;
const OP_VERSIONS_VERIFY: u32 = 0x061B;
const OP_STORE_SWEEP: u32 = 0x061C;
const OP_STORE_FROM_ENV: u32 = 0x061D;
const OP_STORE_BLOB: u32 = 0x061E;
const OP_STORE_PRUNE: u32 = 0x061F;
const OP_STORE_RESOLVE_PROVENANCE: u32 = 0x0620;
const OP_STORE_RESOLVE_PINNED_WITH: u32 = 0x0621;
const OP_DELIVERY_SIDECARS: u32 = 0x0622;
const OP_RETIRE_DELIVERY: u32 = 0x0623;
const OP_RENDER_ONCE: u32 = 0x0624;
#[cfg(feature = "test-hooks")]
const OP_HASH_GET: u32 = 0x0625;
#[cfg(feature = "test-hooks")]
const OP_HASH_SET: u32 = 0x0626;
const OP_FROZEN_WITH_PASSES: u32 = 0x0627;

const CB_RENDER: u32 = 1;
const CB_NOTIFY: u32 = 2;
const CB_PINNED: u32 = 3;
const CB_RESTORE: u32 = 4;
const CB_CHECK: u32 = 5;
const CB_REPLACE: u32 = 6;

type SResult<T> = std::result::Result<T, String>;

fn call_bytes(op: u32, input: &[u8]) -> SResult<Vec<u8>> {
    let (rc, out) = hook::call(op, input, &[], &[]);
    if rc == 0 {
        return Ok(out);
    }
    let (_, msg) = hook::split_err(rc, &out);
    Err(msg)
}

fn call_anyhow(op: u32, input: &[u8]) -> Result<Vec<u8>> {
    call_bytes(op, input).map_err(anyhow::Error::msg)
}

fn out_string(out: Vec<u8>) -> Result<String> {
    String::from_utf8(out)
        .map_err(|e| anyhow::Error::msg(format!("invalid UTF-8 from ba_frames: {e}")))
}

fn write_stats(w: &mut W, s: &ImageStats) {
    w.u32(s.width);
    w.u32(s.height);
    w.f32(s.mean_luma);
    w.f32(s.min_luma);
    w.f32(s.max_luma);
    w.f32(s.std_luma);
    w.f32(s.clipped_pct);
    w.bool(s.is_blank);
}

fn read_stats(r: &mut R<'_>) -> SResult<ImageStats> {
    Ok(ImageStats {
        width: r.u32()?,
        height: r.u32()?,
        mean_luma: r.f32()?,
        min_luma: r.f32()?,
        max_luma: r.f32()?,
        std_luma: r.f32()?,
        clipped_pct: r.f32()?,
        is_blank: r.bool()?,
    })
}

fn write_receipt(w: &mut W, receipt: &Receipt) {
    w.i32(receipt.frame);
    w.str(&receipt.key);
    w.str(&receipt.blob);
    w.str(&receipt.pixels);
    w.u64(receipt.bytes);
    w.u8(receipt.depth);
    w.bool(receipt.alpha);
    w.u8(receipt.format.tag());
    write_stats(w, &receipt.stats);
}

fn read_receipt(r: &mut R<'_>) -> SResult<Receipt> {
    let frame = r.i32()?;
    let key = r.str()?;
    let blob = r.str()?;
    let pixels = r.str()?;
    let bytes = r.u64()?;
    let depth = r.u8()?;
    let alpha = r.bool()?;
    let format = FrameFormat::from_tag(r.u8()?).map_err(|e| e.to_string())?;
    let stats = read_stats(r)?;
    Ok(Receipt {
        frame,
        key,
        blob,
        pixels,
        bytes,
        depth,
        alpha,
        format,
        stats,
    })
}

fn write_frozen(w: &mut W, f: &Frozen) {
    w.str(&f.scene);
    w.str(&f.renderer);
    w.u32(f.size[0]);
    w.u32(f.size[1]);
    w.u8(f.file_format.tag());
    w.opt_str(f.camera.as_deref());
    w.strs(&f.passes);
    w.u64(f.mapped.len() as u64);
    for (&frame, hash) in &f.mapped {
        w.i32(frame);
        w.str(hash);
    }
}

fn read_frozen(r: &mut R<'_>) -> SResult<Frozen> {
    let scene = r.str()?;
    let renderer = r.str()?;
    let width = r.u32()?;
    let height = r.u32()?;
    let file_format = FrameFormat::from_tag(r.u8()?).map_err(|e| e.to_string())?;
    let camera = r.opt_str()?;
    let passes = r.strs()?;
    let map_count = r.usize()?;
    if map_count > r.rem() / 8 {
        return Err("truncated frame proof".to_owned());
    }
    let mut mapped = BTreeMap::new();
    for _ in 0..map_count {
        let frame = r.i32()?;
        let hash = r.str()?;
        if mapped.insert(frame, hash).is_some() {
            return Err(format!("duplicate mapped frame {frame}"));
        }
    }
    Ok(Frozen {
        scene,
        renderer,
        size: [width, height],
        file_format,
        camera,
        passes,
        mapped,
    })
}

fn write_manifest(w: &mut W, manifest: &Manifest) {
    write_frozen(w, &manifest.frozen);
    w.u64(manifest.frames.len() as u64);
    for receipt in &manifest.frames {
        write_receipt(w, receipt);
    }
}

fn read_manifest(r: &mut R<'_>) -> SResult<Manifest> {
    let frozen = read_frozen(r)?;
    let count = r.usize()?;
    if count > r.rem() / 4 {
        return Err("truncated manifest frames".to_owned());
    }
    let mut frames = Vec::with_capacity(count);
    for _ in 0..count {
        frames.push(read_receipt(r)?);
    }
    Ok(Manifest { frozen, frames })
}

fn write_report(w: &mut W, report: &Report) {
    w.u64(report.requested as u64);
    w.u64(report.hit_verified as u64);
    w.u64(report.rematerialized as u64);
    w.u64(report.rendered as u64);
    w.u64(report.rejected as u64);
    w.u64(report.runs.len() as u64);
    for run in &report.runs {
        w.i32(run[0]);
        w.i32(run[1]);
        w.i32(run[2]);
    }
}

fn read_report(r: &mut R<'_>) -> SResult<Report> {
    let requested = r.usize()?;
    let hit_verified = r.usize()?;
    let rematerialized = r.usize()?;
    let rendered = r.usize()?;
    let rejected = r.usize()?;
    let count = r.usize()?;
    if count > r.rem() / 12 {
        return Err("truncated report runs".to_owned());
    }
    let mut runs = Vec::with_capacity(count);
    for _ in 0..count {
        runs.push([r.i32()?, r.i32()?, r.i32()?]);
    }
    Ok(Report {
        requested,
        hit_verified,
        rematerialized,
        rendered,
        rejected,
        runs,
    })
}

fn write_size_opt(w: &mut W, size: Option<[u32; 2]>) {
    match size {
        Some(v) => {
            w.bool(true);
            w.u32(v[0]);
            w.u32(v[1]);
        }
        None => w.bool(false),
    }
}

pub mod binary {
    use super::{
        OP_DECODE_MANIFEST, OP_DECODE_RECEIPT, OP_DECODE_REPORT, OP_ENCODE_MANIFEST,
        OP_ENCODE_RECEIPT, OP_ENCODE_REPORT, OP_KEYHASHER_FINISH, R, W, call_anyhow,
        call_bytes, read_manifest, read_receipt, read_report, write_manifest, write_receipt,
        write_report,
    };
    use super::{Manifest, Receipt, Report};
    use anyhow::Result;

    pub const RECEIPT_MAGIC: [u8; 8] = *b"BAFR0001";
    pub const MANIFEST_MAGIC: [u8; 8] = *b"BAFM0001";
    pub const REPORT_MAGIC: [u8; 8] = *b"BAFP0001";
    pub const RECEIPT_VERSION: u32 = 1;
    pub const MANIFEST_VERSION: u32 = 1;
    pub const REPORT_VERSION: u32 = 1;
    /// Exact encoded byte size of one BAFR0001 receipt.
    pub const RECEIPT_BYTES: usize = 8 + 4 + 4 + 4 + 8 + 32 + 32 + 32 + 8 + 20;

    pub const RECEIPT_EXT: &str = "bfr";
    pub const MANIFEST_FILE: &str = "frames.bfm";
    pub const REPORT_FILE: &str = "frame-report.bfrp";

    /// Deterministic packed little-endian SHA-256 key builder (zero JSON).
    pub struct KeyHasher {
        domain: String,
        ops: Vec<u8>,
    }

    impl KeyHasher {
        pub fn new(domain: &str) -> Self {
            Self {
                domain: domain.to_owned(),
                ops: Vec::new(),
            }
        }

        pub fn u8(&mut self, v: u8) -> &mut Self {
            self.ops.push(1);
            self.ops.push(v);
            self
        }

        pub fn bool(&mut self, v: bool) -> &mut Self {
            self.u8(u8::from(v))
        }

        pub fn i32(&mut self, v: i32) -> &mut Self {
            self.ops.push(2);
            self.ops.extend_from_slice(&v.to_le_bytes());
            self
        }

        pub fn u32(&mut self, v: u32) -> &mut Self {
            self.ops.push(3);
            self.ops.extend_from_slice(&v.to_le_bytes());
            self
        }

        pub fn u64(&mut self, v: u64) -> &mut Self {
            self.ops.push(4);
            self.ops.extend_from_slice(&v.to_le_bytes());
            self
        }

        pub fn bytes(&mut self, v: &[u8]) -> &mut Self {
            self.ops.push(5);
            self.ops.extend_from_slice(&(v.len() as u64).to_le_bytes());
            self.ops.extend_from_slice(v);
            self
        }

        pub fn str(&mut self, v: &str) -> &mut Self {
            self.bytes(v.as_bytes())
        }

        pub fn opt_str(&mut self, v: Option<&str>) -> &mut Self {
            self.ops.push(6);
            match v {
                Some(s) => {
                    self.ops.push(1);
                    self.ops.extend_from_slice(&(s.len() as u64).to_le_bytes());
                    self.ops.extend_from_slice(s.as_bytes());
                }
                None => self.ops.push(0),
            }
            self
        }

        pub fn opt_i32(&mut self, v: Option<i32>) -> &mut Self {
            self.ops.push(7);
            match v {
                Some(n) => {
                    self.ops.push(1);
                    self.ops.extend_from_slice(&n.to_le_bytes());
                }
                None => self.ops.push(0),
            }
            self
        }

        pub fn opt_bool(&mut self, v: Option<bool>) -> &mut Self {
            self.ops.push(8);
            match v {
                Some(b) => {
                    self.ops.push(1);
                    self.ops.push(u8::from(b));
                }
                None => self.ops.push(0),
            }
            self
        }

        pub fn finish_hex(self) -> String {
            let mut w = W::new();
            w.str(&self.domain);
            w.bytes(&self.ops);
            let out = call_bytes(OP_KEYHASHER_FINISH, &w.buf)
                .expect("ba_frames KeyHasher::finish_hex");
            String::from_utf8(out).expect("ba_frames KeyHasher::finish_hex UTF-8")
        }
    }

    pub fn encode_receipt(r: &Receipt) -> Result<Vec<u8>> {
        let mut w = W::new();
        write_receipt(&mut w, r);
        call_anyhow(OP_ENCODE_RECEIPT, &w.buf)
    }

    pub fn decode_receipt(bytes: &[u8]) -> Result<Receipt> {
        let out = call_anyhow(OP_DECODE_RECEIPT, bytes)?;
        let mut r = R::new(&out);
        read_receipt(&mut r).map_err(anyhow::Error::msg)
    }

    pub fn encode_manifest(m: &Manifest) -> Result<Vec<u8>> {
        let mut w = W::new();
        write_manifest(&mut w, m);
        call_anyhow(OP_ENCODE_MANIFEST, &w.buf)
    }

    pub fn decode_manifest(bytes: &[u8]) -> Result<Manifest> {
        let out = call_anyhow(OP_DECODE_MANIFEST, bytes)?;
        let mut r = R::new(&out);
        read_manifest(&mut r).map_err(anyhow::Error::msg)
    }

    pub fn encode_report(r: &Report) -> Result<Vec<u8>> {
        let mut w = W::new();
        write_report(&mut w, r);
        call_anyhow(OP_ENCODE_REPORT, &w.buf)
    }

    pub fn decode_report(bytes: &[u8]) -> Result<Report> {
        let out = call_anyhow(OP_DECODE_REPORT, bytes)?;
        let mut r = R::new(&out);
        read_report(&mut r).map_err(anyhow::Error::msg)
    }
}

pub use binary::KeyHasher;

#[cfg(feature = "test-hooks")]
pub struct HashCalls;

#[cfg(feature = "test-hooks")]
impl HashCalls {
    pub fn load(&self, _order: std::sync::atomic::Ordering) -> usize {
        if !hook::is_installed() {
            return 0;
        }
        let Ok(out) = call_bytes(OP_HASH_GET, &[]) else {
            return 0;
        };
        let mut r = R::new(&out);
        match r.u64() {
            Ok(v) => usize::try_from(v).unwrap_or(usize::MAX),
            Err(_) => 0,
        }
    }

    pub fn store(&self, val: usize, _order: std::sync::atomic::Ordering) {
        if !hook::is_installed() {
            return;
        }
        let mut w = W::new();
        w.u64(val as u64);
        let _ = call_bytes(OP_HASH_SET, &w.buf);
    }
}

#[cfg(feature = "test-hooks")]
pub static HASH_CALLS: HashCalls = HashCalls;

pub fn sha256(bytes: &[u8]) -> String {
    let out = call_bytes(OP_SHA256_HEX, bytes).expect("ba_frames sha256");
    String::from_utf8(out).expect("ba_frames sha256 UTF-8")
}

pub fn file_hash(path: &Path) -> Result<String> {
    let mut w = W::new();
    w.try_path(path).map_err(anyhow::Error::msg)?;
    let out = call_anyhow(OP_FILE_HASH, &w.buf)?;
    out_string(out)
}

/// Callers use structs, tuples and sorted maps with explicit integer units.
pub fn key(domain: &str, value: &impl Serialize) -> Result<String> {
    let bytes = serde_json::to_vec(value)?;
    let mut w = W::new();
    w.str(domain);
    w.raw(&bytes);
    let out = call_anyhow(OP_KEY_RAW, &w.buf)?;
    out_string(out)
}

pub fn sync_dir(dir: &Path) -> Result<()> {
    let mut w = W::new();
    w.try_path(dir).map_err(anyhow::Error::msg)?;
    let _ = call_anyhow(OP_SYNC_DIR, &w.buf)?;
    Ok(())
}

/// Publish only complete bytes, replacing even a previous hard link by name.
pub fn atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut w = W::new();
    w.try_path(path).map_err(anyhow::Error::msg)?;
    w.raw(bytes);
    let _ = call_anyhow(OP_ATOMIC_WRITE, &w.buf)?;
    Ok(())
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
            other => anyhow::bail!("unsupported frame format '{other}'"),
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
            other => anyhow::bail!("unknown frame format tag {other}"),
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
fn frame_map<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<BTreeMap<i32, String>, D::Error> {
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
    pub fn with_passes(self, passes: impl IntoIterator<Item = impl Into<String>>) -> Self {
        let list: Vec<String> = passes.into_iter().map(Into::into).collect();
        let mut w = W::new();
        write_frozen(&mut w, &self);
        w.strs(&list);
        let out = call_bytes(OP_FROZEN_WITH_PASSES, &w.buf)
            .expect("ba_frames Frozen::with_passes");
        let mut r = R::new(&out);
        read_frozen(&mut r).expect("ba_frames Frozen::with_passes decode")
    }

    /// True for an unextended PNG proof that preserves exact legacy v1 keys and sidecars.
    pub fn is_legacy_png(&self) -> bool {
        self.file_format == FrameFormat::Png && self.camera.is_none() && self.passes.is_empty()
    }

    /// Deterministic packed-binary SHA-256 digest of the canonical pass list.
    pub fn passes_digest(&self) -> Option<String> {
        let mut w = W::new();
        write_frozen(&mut w, self);
        let out = call_bytes(OP_PASSES_DIGEST, &w.buf).expect("ba_frames passes_digest");
        let mut r = R::new(&out);
        r.opt_str().expect("ba_frames passes_digest decode")
    }

    pub fn frame_key(&self, frame: i32) -> Result<String> {
        let mut w = W::new();
        write_frozen(&mut w, self);
        w.i32(frame);
        let out = call_anyhow(OP_FRAME_KEY, &w.buf)?;
        out_string(out)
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
    let mut w = W::new();
    w.str("");
    w.i32(frame);
    w.u8(format.tag());
    let out = call_bytes(OP_FRAME_PATH_FOR, &w.buf).expect("ba_frames path_for");
    let s = String::from_utf8(out).expect("ba_frames path_for UTF-8");
    let name = s.trim_start_matches(['/', '\\']);
    dir.join(name)
}

/// Split on discontinuities *before* applying the chunk cap. Passing a sparse
/// vector to a first/last renderer would overwrite intervening good frames.
pub fn runs<'a>(frames: &'a [i32], step: i32, limit: usize) -> impl Iterator<Item = &'a [i32]> + 'a {
    let mut w = W::new();
    w.i32s(frames);
    w.i32(step);
    w.u64(limit as u64);
    let out = call_bytes(OP_FRAME_RUNS, &w.buf).expect("ba_frames runs");
    let mut r = R::new(&out);
    let lengths = r.u64s().expect("ba_frames runs decode");
    let mut offset = 0usize;
    let mut bounds = Vec::with_capacity(lengths.len());
    for len in lengths {
        let len = usize::try_from(len).expect("ba_frames run length overflow");
        let end = offset.checked_add(len).expect("ba_frames run offset overflow");
        bounds.push((offset, end));
        offset = end;
    }
    bounds
        .into_iter()
        .map(move |(start, end)| frames.get(start..end).unwrap_or(&[]))
}

pub fn verify(proof: &Frozen, frame: i32, data: &[u8]) -> Result<Receipt> {
    let mut w = W::new();
    write_frozen(&mut w, proof);
    w.i32(frame);
    w.raw(data);
    let out = call_anyhow(OP_VERIFY_FRAME, &w.buf)?;
    let mut r = R::new(&out);
    read_receipt(&mut r).map_err(anyhow::Error::msg)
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

impl Store {
    pub fn sweep(&self) {
        let mut w = W::new();
        if w.try_path(&self.root).is_err() {
            return;
        }
        let _ = call_bytes(OP_STORE_SWEEP, &w.buf);
    }

    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn from_env() -> Option<Self> {
        let out = call_bytes(OP_STORE_FROM_ENV, &[]).expect("ba_frames Store::from_env");
        let mut r = R::new(&out);
        let root = r.opt_str().expect("ba_frames Store::from_env decode");
        root.map(Self::new)
    }

    pub fn blob(&self, receipt: &Receipt) -> Result<PathBuf> {
        let mut w = W::new();
        w.try_path(&self.root).map_err(anyhow::Error::msg)?;
        write_receipt(&mut w, receipt);
        let out = call_anyhow(OP_STORE_BLOB, &w.buf)?;
        Ok(PathBuf::from(out_string(out)?))
    }

    /// Hold a shared lease while consuming blob paths outside a resolve.
    pub fn pin(&self) -> Result<File> {
        fs::create_dir_all(&self.root)?;
        let file = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(self.root.join(".ba-maintenance"))?;
        file.lock_shared()?;
        Ok(file)
    }

    /// Trim this store's PNGs and receipts to `max_bytes`, returning bytes
    /// retained. Refuse to race a renderer, editor or another maintenance job.
    pub fn prune(&self, max_bytes: u64) -> Result<u64> {
        let mut w = W::new();
        w.try_path(&self.root).map_err(anyhow::Error::msg)?;
        w.u64(max_bytes);
        let out = call_anyhow(OP_STORE_PRUNE, &w.buf)?;
        let mut r = R::new(&out);
        r.u64().map_err(anyhow::Error::msg)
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
        let pinned_vec = |f: i32| -> Result<Vec<u8>> {
            let receipt = pinned(f)?;
            let mut w = W::new();
            write_receipt(&mut w, receipt);
            Ok(w.buf)
        };
        let state = PinnedState {
            pinned: &pinned_vec,
            restore: &restore,
            last_err: std::sync::Mutex::new(None),
        };
        let mut w = W::new();
        w.try_path(&self.root).map_err(anyhow::Error::msg)?;
        write_frozen(&mut w, proof);
        w.i32s(frames);
        w.u64(versions.handle);
        w.u64(cb_pinned_addr());
        w.u64((&state as *const PinnedState<'_>) as usize as u64);
        let out = call_anyhow(OP_STORE_RESOLVE_PINNED_WITH, &w.buf).map_err(|e| {
            state
                .last_err
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
                .unwrap_or(e)
        })?;
        let mut r = R::new(&out);
        let manifest = read_manifest(&mut r).map_err(anyhow::Error::msg)?;
        let report = read_report(&mut r).map_err(anyhow::Error::msg)?;
        Ok((manifest, report))
    }

    /// `render` must write one numbered PNG per frame to the empty staging
    /// directory. Each accepted frame survives a failure in a later chunk.
    pub fn resolve(
        &self,
        proof: &Frozen,
        frames: &[i32],
        step: i32,
        chunk: usize,
        out: Option<&Path>,
        render: impl FnMut(&[i32], &Path) -> Result<()>,
    ) -> Result<(Manifest, Report)> {
        self.resolve_with_progress(proof, frames, step, chunk, out, render, ignore_event)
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
        let mut state = ResolveState {
            render: &mut render,
            notify: &mut notify,
            last_err: None,
        };
        let mut w = W::new();
        w.try_path(&self.root).map_err(anyhow::Error::msg)?;
        write_frozen(&mut w, proof);
        w.i32s(frames);
        w.i32(step);
        w.u64(chunk as u64);
        match out {
            Some(p) => {
                w.bool(true);
                w.try_path(p).map_err(anyhow::Error::msg)?;
            }
            None => w.bool(false),
        }
        w.u64(cb_resolve_addr());
        w.u64((&mut state as *mut ResolveState<'_>) as usize as u64);
        let out_bytes = call_anyhow(OP_STORE_RESOLVE_PROVENANCE, &w.buf)
            .map_err(|e| state.last_err.take().unwrap_or(e))?;
        let mut r = R::new(&out_bytes);
        let manifest = read_manifest(&mut r).map_err(anyhow::Error::msg)?;
        let report = read_report(&mut r).map_err(anyhow::Error::msg)?;
        Ok((manifest, report))
    }
}

fn ignore_event(_event: Event<'_>) -> Result<()> {
    Ok(())
}

/// Retire only our own delivery sidecars. A cold job may target a directory
/// containing unrelated, user-authored files of the same name.
pub fn delivery_sidecars(dir: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut w = W::new();
    w.try_path(dir).map_err(std::io::Error::other)?;
    let out = call_bytes(OP_DELIVERY_SIDECARS, &w.buf).map_err(std::io::Error::other)?;
    let mut r = R::new(&out);
    let paths = r.strs().map_err(std::io::Error::other)?;
    Ok(paths.into_iter().map(PathBuf::from).collect())
}

/// Retire a previous cached delivery when an uncached take replaces it.
pub fn retire_delivery(dir: &Path) -> Result<()> {
    let mut w = W::new();
    w.try_path(dir).map_err(anyhow::Error::msg)?;
    let _ = call_anyhow(OP_RETIRE_DELIVERY, &w.buf)?;
    Ok(())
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
    render_once_with_progress(out, size, frames, step, chunk, render, ignore_event)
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
    let mut prov = |run: &[i32], stage: &Path| -> Result<Provenance> {
        render(run, stage)?;
        Ok(Provenance::Exact)
    };
    let mut state = ResolveState {
        render: &mut prov,
        notify: &mut notify,
        last_err: None,
    };
    let mut w = W::new();
    w.try_path(out).map_err(anyhow::Error::msg)?;
    write_size_opt(&mut w, size);
    w.u8(format.tag());
    w.i32s(frames);
    w.i32(step);
    w.u64(chunk as u64);
    w.u64(cb_resolve_addr());
    w.u64((&mut state as *mut ResolveState<'_>) as usize as u64);
    let out_bytes = call_anyhow(OP_RENDER_ONCE, &w.buf)
        .map_err(|e| state.last_err.take().unwrap_or(e))?;
    let mut r = R::new(&out_bytes);
    let count = r.count(29).map_err(anyhow::Error::msg)?;
    let mut stats = Vec::with_capacity(count);
    for _ in 0..count {
        stats.push(read_stats(&mut r).map_err(anyhow::Error::msg)?);
    }
    Ok(stats)
}

pub fn compress_staged(
    path: &Path,
    size: [u32; 2],
    replace: impl FnOnce(&Path, &Path) -> std::io::Result<()>,
) -> Result<()> {
    let mut once = Some(replace);
    let mut wrapper = |a: &Path, b: &Path| -> std::io::Result<()> {
        match once.take() {
            Some(f) => f(a, b),
            None => Err(std::io::Error::other("replace callback called twice")),
        }
    };
    let mut state = ReplaceState {
        replace: &mut wrapper,
        last_err: None,
    };
    let mut w = W::new();
    w.try_path(path).map_err(anyhow::Error::msg)?;
    w.u32(size[0]);
    w.u32(size[1]);
    w.u64(cb_replace_addr());
    w.u64((&mut state as *mut ReplaceState<'_>) as usize as u64);
    let _ = call_anyhow(OP_COMPRESS_STAGED, &w.buf)
        .map_err(|e| state.last_err.take().map(anyhow::Error::from).unwrap_or(e))?;
    Ok(())
}

/// Short-lived proof of which exact file versions passed content validation.
pub struct Versions {
    handle: u64,
}

impl Default for Versions {
    fn default() -> Self {
        let out = call_bytes(OP_VERSIONS_NEW, &[]).expect("ba_frames Versions::default");
        let mut r = R::new(&out);
        let handle = r.u64().expect("ba_frames Versions::default decode");
        Self { handle }
    }
}

impl Drop for Versions {
    fn drop(&mut self) {
        if self.handle != 0 && hook::is_installed() {
            let mut w = W::new();
            w.u64(self.handle);
            let _ = call_bytes(OP_VERSIONS_DROP, &w.buf);
        }
    }
}

impl Versions {
    #[allow(dead_code)]
    pub(crate) fn has_previous(&self) -> bool {
        let mut w = W::new();
        w.u64(self.handle);
        let Ok(out) = call_bytes(OP_VERSIONS_HAS_PREVIOUS, &w.buf) else {
            return false;
        };
        let mut r = R::new(&out);
        r.bool().unwrap_or(false)
    }

    pub fn unchanged(&self, path: &Path, expected: &str) -> bool {
        let mut w = W::new();
        w.u64(self.handle);
        if w.try_path(path).is_err() {
            return false;
        }
        w.str(expected);
        let Ok(out) = call_bytes(OP_VERSIONS_UNCHANGED, &w.buf) else {
            return false;
        };
        let mut r = R::new(&out);
        r.bool().unwrap_or(false)
    }

    /// Check that a previously verified input did not change during a
    /// private copy. An unknown version requires hashing the copy.
    pub fn copy(&self, source: &Path, stage: &Path, expected: &str) -> Result<bool> {
        let mut w = W::new();
        w.u64(self.handle);
        w.try_path(source).map_err(anyhow::Error::msg)?;
        w.try_path(stage).map_err(anyhow::Error::msg)?;
        w.str(expected);
        let out = call_anyhow(OP_VERSIONS_COPY, &w.buf)?;
        let mut r = R::new(&out);
        r.bool().map_err(anyhow::Error::msg)
    }

    /// Record a private staging file under its eventual name. Only the
    /// parent directory is renamed at publication, not the file itself.
    pub fn published(&self, stage: &Path, dest: &Path, expected: &str) {
        let mut w = W::new();
        w.u64(self.handle);
        if w.try_path(stage).is_err() || w.try_path(dest).is_err() {
            return;
        }
        w.str(expected);
        let _ = call_bytes(OP_VERSIONS_PUBLISHED, &w.buf);
    }

    pub fn restore(bytes: &[u8]) -> Result<Self> {
        let out = call_anyhow(OP_VERSIONS_RESTORE, bytes)?;
        let mut r = R::new(&out);
        let handle = r.u64().map_err(anyhow::Error::msg)?;
        Ok(Self { handle })
    }

    pub fn snapshot(&self) -> Vec<u8> {
        let mut w = W::new();
        w.u64(self.handle);
        call_bytes(OP_VERSIONS_SNAPSHOT, &w.buf).expect("ba_frames Versions::snapshot")
    }

    /// The expected digest comes from the caller's independent proof. A
    /// failed check or a change during I/O must never seed a later hit.
    pub fn verify(
        &self,
        path: &Path,
        expected: &str,
        check: impl Fn() -> Result<()>,
    ) -> Result<()> {
        let state = CheckState {
            check: &check,
            last_err: std::cell::RefCell::new(None),
        };
        let mut w = W::new();
        w.u64(self.handle);
        w.try_path(path).map_err(anyhow::Error::msg)?;
        w.str(expected);
        w.u64(cb_check_addr());
        w.u64((&state as *const CheckState<'_>) as usize as u64);
        let _ = call_anyhow(OP_VERSIONS_VERIFY, &w.buf)
            .map_err(|e| state.last_err.borrow_mut().take().unwrap_or(e))?;
        Ok(())
    }
}

// -----------------------------------------------------------------------------
// Synchronous Rust callbacks bridged from the Blood dispatcher
// -----------------------------------------------------------------------------

type RenderFn<'a> = dyn FnMut(&[i32], &Path) -> Result<Provenance> + 'a;
type NotifyFn<'a> = dyn for<'e> FnMut(Event<'e>) -> Result<()> + 'a;

struct ResolveState<'a> {
    render: &'a mut RenderFn<'a>,
    notify: &'a mut NotifyFn<'a>,
    last_err: Option<anyhow::Error>,
}

struct PinnedState<'a> {
    pinned: &'a dyn Fn(i32) -> Result<Vec<u8>>,
    restore: &'a dyn Fn(i32) -> Result<Vec<u8>>,
    last_err: std::sync::Mutex<Option<anyhow::Error>>,
}

struct CheckState<'a> {
    check: &'a dyn Fn() -> Result<()>,
    last_err: std::cell::RefCell<Option<anyhow::Error>>,
}

struct ReplaceState<'a> {
    replace: &'a mut (dyn FnMut(&Path, &Path) -> std::io::Result<()> + 'a),
    last_err: Option<std::io::Error>,
}

fn cb_resolve_addr() -> u64 {
    cb_resolve as *const () as usize as u64
}

fn cb_pinned_addr() -> u64 {
    cb_pinned as *const () as usize as u64
}

fn cb_check_addr() -> u64 {
    cb_check as *const () as usize as u64
}

fn cb_replace_addr() -> u64 {
    cb_replace as *const () as usize as u64
}

fn emit(out_fn: hook::WriteOutFn, out_ctx: u64, bytes: &[u8]) {
    let addr = out_fn as *const () as usize;
    if bytes.is_empty() || addr == 0 {
        return;
    }
    // SAFETY: out_fn/out_ctx are supplied by ba_data for this synchronous callback.
    unsafe {
        out_fn(out_ctx, bytes.as_ptr(), bytes.len());
    }
}

fn emit_err(out_fn: hook::WriteOutFn, out_ctx: u64, msg: &str) -> i32 {
    emit(out_fn, out_ctx, msg.as_bytes());
    1
}

/// # Safety
/// `ptr` must be valid for `len` readable bytes for the duration of the callback.
unsafe fn cb_input<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if len == 0 || ptr.is_null() {
        &[]
    } else {
        // SAFETY: guaranteed by the caller contract.
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }
}

fn emit_anyhow_err(
    slot: &mut Option<anyhow::Error>,
    out_fn: hook::WriteOutFn,
    out_ctx: u64,
    err: anyhow::Error,
) -> i32 {
    let msg = err.to_string();
    *slot = Some(err);
    emit_err(out_fn, out_ctx, &msg)
}

fn handle_notify(
    notify: &mut NotifyFn<'_>,
    last_err: &mut Option<anyhow::Error>,
    input: &[u8],
    out_fn: hook::WriteOutFn,
    out_ctx: u64,
) -> i32 {
    let mut r = R::new(input);
    let tag = match r.u8() {
        Ok(v) => v,
        Err(e) => return emit_err(out_fn, out_ctx, &e),
    };
    match tag {
        0 => {
            let frame = match r.i32() {
                Ok(v) => v,
                Err(e) => return emit_err(out_fn, out_ctx, &e),
            };
            match notify(Event::Hit(frame)) {
                Ok(()) => 0,
                Err(e) => emit_anyhow_err(last_err, out_fn, out_ctx, e),
            }
        }
        1 => {
            let frames = match r.i32s() {
                Ok(v) => v,
                Err(e) => return emit_err(out_fn, out_ctx, &e),
            };
            match notify(Event::Pending(&frames)) {
                Ok(()) => 0,
                Err(e) => emit_anyhow_err(last_err, out_fn, out_ctx, e),
            }
        }
        2 => match notify(Event::Rendered) {
            Ok(()) => 0,
            Err(e) => emit_anyhow_err(last_err, out_fn, out_ctx, e),
        },
        3 => {
            let frame = match r.i32() {
                Ok(v) => v,
                Err(e) => return emit_err(out_fn, out_ctx, &e),
            };
            match notify(Event::Verified(frame)) {
                Ok(()) => 0,
                Err(e) => emit_anyhow_err(last_err, out_fn, out_ctx, e),
            }
        }
        _ => emit_err(out_fn, out_ctx, "invalid frame event tag"),
    }
}

unsafe extern "C" fn cb_resolve(
    cb_ctx: u64,
    kind: u32,
    in_ptr: *const u8,
    in_len: usize,
    out_fn: hook::WriteOutFn,
    out_ctx: u64,
) -> i32 {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: cb_ctx points to the live ResolveState for this synchronous call.
        let state = unsafe { &mut *(cb_ctx as usize as *mut ResolveState<'_>) };
        let input = unsafe { cb_input(in_ptr, in_len) };
        match kind {
            CB_RENDER => {
                let mut r = R::new(input);
                let frames = match r.i32s() {
                    Ok(v) => v,
                    Err(e) => return emit_err(out_fn, out_ctx, &e),
                };
                let stage = match r.str() {
                    Ok(v) => v,
                    Err(e) => return emit_err(out_fn, out_ctx, &e),
                };
                let render = &mut *state.render;
                match render(&frames, Path::new(&stage)) {
                    Ok(Provenance::Exact) => {
                        emit(out_fn, out_ctx, &[0u8]);
                        0
                    }
                    Ok(Provenance::Mixed) => {
                        emit(out_fn, out_ctx, &[1u8]);
                        0
                    }
                    Err(e) => emit_anyhow_err(&mut state.last_err, out_fn, out_ctx, e),
                }
            }
            CB_NOTIFY => handle_notify(&mut *state.notify, &mut state.last_err, input, out_fn, out_ctx),
            _ => emit_err(out_fn, out_ctx, "unknown frame resolve callback"),
        }
    }));
    match result {
        Ok(rc) => rc,
        Err(_) => emit_err(out_fn, out_ctx, "frame resolve callback panicked"),
    }
}

unsafe extern "C" fn cb_pinned(
    cb_ctx: u64,
    kind: u32,
    in_ptr: *const u8,
    in_len: usize,
    out_fn: hook::WriteOutFn,
    out_ctx: u64,
) -> i32 {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: cb_ctx points to the live PinnedState for this synchronous call.
        let state = unsafe { &*(cb_ctx as usize as *const PinnedState<'_>) };
        let input = unsafe { cb_input(in_ptr, in_len) };
        let mut r = R::new(input);
        match kind {
            CB_PINNED => {
                let frame = match r.i32() {
                    Ok(v) => v,
                    Err(e) => return emit_err(out_fn, out_ctx, &e),
                };
                match (state.pinned)(frame) {
                    Ok(bytes) => {
                        emit(out_fn, out_ctx, &bytes);
                        0
                    }
                    Err(e) => {
                        let msg = e.to_string();
                        *state
                            .last_err
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(e);
                        emit_err(out_fn, out_ctx, &msg)
                    }
                }
            }
            CB_RESTORE => {
                let frame = match r.i32() {
                    Ok(v) => v,
                    Err(e) => return emit_err(out_fn, out_ctx, &e),
                };
                match (state.restore)(frame) {
                    Ok(bytes) => {
                        emit(out_fn, out_ctx, &bytes);
                        0
                    }
                    Err(e) => {
                        let msg = e.to_string();
                        *state
                            .last_err
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(e);
                        emit_err(out_fn, out_ctx, &msg)
                    }
                }
            }
            _ => emit_err(out_fn, out_ctx, "unknown frame pinned callback"),
        }
    }));
    match result {
        Ok(rc) => rc,
        Err(_) => emit_err(out_fn, out_ctx, "frame pinned callback panicked"),
    }
}

unsafe extern "C" fn cb_check(
    cb_ctx: u64,
    kind: u32,
    _in_ptr: *const u8,
    _in_len: usize,
    out_fn: hook::WriteOutFn,
    out_ctx: u64,
) -> i32 {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if kind != CB_CHECK {
            return emit_err(out_fn, out_ctx, "unknown frame check callback");
        }
        // SAFETY: cb_ctx points to the live CheckState for this synchronous call.
        let state = unsafe { &*(cb_ctx as usize as *const CheckState<'_>) };
        match (state.check)() {
            Ok(()) => 0,
            Err(e) => {
                let msg = e.to_string();
                *state.last_err.borrow_mut() = Some(e);
                emit_err(out_fn, out_ctx, &msg)
            }
        }
    }));
    match result {
        Ok(rc) => rc,
        Err(_) => emit_err(out_fn, out_ctx, "frame check callback panicked"),
    }
}

unsafe extern "C" fn cb_replace(
    cb_ctx: u64,
    kind: u32,
    in_ptr: *const u8,
    in_len: usize,
    out_fn: hook::WriteOutFn,
    out_ctx: u64,
) -> i32 {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if kind != CB_REPLACE {
            return emit_err(out_fn, out_ctx, "unknown frame replace callback");
        }
        // SAFETY: cb_ctx points to the live ReplaceState for this synchronous call.
        let state = unsafe { &mut *(cb_ctx as usize as *mut ReplaceState<'_>) };
        let input = unsafe { cb_input(in_ptr, in_len) };
        let mut r = R::new(input);
        let src = match r.str() {
            Ok(v) => v,
            Err(e) => return emit_err(out_fn, out_ctx, &e),
        };
        let dst = match r.str() {
            Ok(v) => v,
            Err(e) => return emit_err(out_fn, out_ctx, &e),
        };
        let replace = &mut *state.replace;
        match replace(Path::new(&src), Path::new(&dst)) {
            Ok(()) => 0,
            Err(e) => {
                let msg = e.to_string();
                state.last_err = Some(e);
                emit_err(out_fn, out_ctx, &msg)
            }
        }
    }));
    match result {
        Ok(rc) => rc,
        Err(_) => emit_err(out_fn, out_ctx, "frame replace callback panicked"),
    }
}

// -----------------------------------------------------------------------------
// Imaging callbacks installed into ba_frames.FramesOs by hook::register_imaging_cbs
// -----------------------------------------------------------------------------

pub(crate) fn imaging_cb_addrs() -> (u64, u64) {
    (
        exr_verify_cb as *const () as usize as u64,
        png_encode_cb as *const () as usize as u64,
    )
}

unsafe extern "C" fn exr_verify_cb(
    data: *const u8,
    len: usize,
    has_size: i32,
    w: u32,
    h: u32,
    write_out: hook::WriteOutFn,
    write_ctx: u64,
) -> i32 {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
        || -> std::result::Result<(), String> {
            let slice: &[u8] = if len == 0 {
                &[]
            } else if data.is_null() {
                return Err("EXR callback received null data".to_owned());
            } else {
                // SAFETY: ba_data passes len bytes at data for this synchronous callback.
                unsafe { std::slice::from_raw_parts(data, len) }
            };
            let expected = if has_size != 0 { Some([w, h]) } else { None };
            let mut pixels = Sha256::new();
            pixels.update(b"pixels:exr:v1");
            let info = ba_imaging::verify_exr(slice, expected, |bytes| {
                pixels.update(bytes);
            })?;
            let mut out = [0u8; 64];
            out[0] = info.depth;
            out[1] = u8::from(info.alpha);
            out[2] = u8::from(info.has_named_layers);
            out[3] = u8::from(info.stats.is_blank);
            let digest: [u8; 32] = pixels.finalize().into();
            out[4..36].copy_from_slice(&digest);
            out[36..40].copy_from_slice(&info.stats.width.to_le_bytes());
            out[40..44].copy_from_slice(&info.stats.height.to_le_bytes());
            out[44..48].copy_from_slice(&info.stats.mean_luma.to_bits().to_le_bytes());
            out[48..52].copy_from_slice(&info.stats.min_luma.to_bits().to_le_bytes());
            out[52..56].copy_from_slice(&info.stats.max_luma.to_bits().to_le_bytes());
            out[56..60].copy_from_slice(&info.stats.std_luma.to_bits().to_le_bytes());
            out[60..64].copy_from_slice(&info.stats.clipped_pct.to_bits().to_le_bytes());
            emit(write_out, write_ctx, &out);
            Ok(())
        },
    ));
    match result {
        Ok(Ok(())) => 0,
        Ok(Err(msg)) => emit_err(write_out, write_ctx, &msg),
        Err(_) => emit_err(write_out, write_ctx, "EXR validation failed"),
    }
}

unsafe extern "C" fn png_encode_cb(
    w: u32,
    h: u32,
    channels: u32,
    data: *const u8,
    len: usize,
    write_out: hook::WriteOutFn,
    write_ctx: u64,
) -> i32 {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
        || -> std::result::Result<(), String> {
            let slice: &[u8] = if len == 0 {
                &[]
            } else if data.is_null() {
                return Err("PNG encoder callback received null data".to_owned());
            } else {
                // SAFETY: ba_data passes len bytes at data for this synchronous callback.
                unsafe { std::slice::from_raw_parts(data, len) }
            };
            let count = u64::from(w)
                .checked_mul(u64::from(h))
                .and_then(|n| n.checked_mul(u64::from(channels)))
                .ok_or_else(|| "PNG image size overflow".to_owned())?;
            let expected =
                usize::try_from(count).map_err(|_| "PNG image size overflow".to_owned())?;
            if slice.len() != expected {
                return Err(format!(
                    "PNG buffer has {} bytes for a {w}x{h} image",
                    slice.len()
                ));
            }
            let encoded = match channels {
                3 => {
                    let pixels = expected / 3;
                    let rgba_len = pixels
                        .checked_mul(4)
                        .ok_or_else(|| "PNG image size overflow".to_owned())?;
                    let mut rgba = Vec::with_capacity(rgba_len);
                    for px in slice.as_chunks::<3>().0 {
                        rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
                    }
                    ba_imaging::encode_png_rgba8(w, h, &rgba, ba_imaging::PngChannels::Rgb)?
                }
                4 => ba_imaging::encode_png_rgba8(w, h, slice, ba_imaging::PngChannels::Rgba)?,
                _ => return Err(format!("unsupported PNG channel count {channels}")),
            };
            emit(write_out, write_ctx, &encoded);
            Ok(())
        },
    ));
    match result {
        Ok(Ok(())) => 0,
        Ok(Err(msg)) => emit_err(write_out, write_ctx, &msg),
        Err(_) => emit_err(write_out, write_ctx, "PNG encoding failed"),
    }
}

/// Remove abandoned `.ba-render-*` staging directories under `root`.
pub fn sweep(root: &Path) {
    Store::new(root).sweep();
}
