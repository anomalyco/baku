//! Packed, versioned, little-endian binary formats for in-datacenter remote
//! `ba run` execution, pinned remote CAS scene manifests, and explicit
//! `--pull-scene` transfers.
//!
//! Zero JSON, zero arbitrary payload/file-count caps:
//! - `BRRB0001`: streaming input bundle (script/modules, `--in` inputs, and
//!   referenced assets with per-file BLAKE3 verification and portable paths).
//! - `BRSP0001`: pinned remote CAS scene manifest stored on Home's session
//!   (and as a checkpoint sidecar) without downloading baked scene/sim bytes.
//! - `BRRR0001`: remote run result (either a [`RemoteScenePin`] + stdout/timings
//!   or a full, untruncated error + stdout).
//! - `BRRC0001`: framed binary IPC between a farm worker and its persistent
//!   `ba-daemon --remote-run-child` subprocess.
//! - `BFI1`: framed binary IPC prefix between a local session daemon and the
//!   local farm broker for remote-run, pinned-render, and pull-scene calls.

use super::{
    Device,
    ext::{ExtRequirement, ExtRunSpec, ExtSource, decode_provenance, encode_provenance},
    linked,
};
use std::{
    collections::BTreeSet,
    fs::{self, File},
    io::{self, BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
};

pub const BUNDLE_MAGIC: &[u8; 8] = b"BRRB0001";
pub const BUNDLE_VERSION: u32 = 1;

pub const PIN_MAGIC: &[u8; 8] = b"BRSP0001";
pub const PIN_VERSION: u32 = 1;
const PIN_VERSION_SLICED: u32 = 2;

pub const RESULT_MAGIC: &[u8; 8] = b"BRRR0001";
pub const RESULT_VERSION: u32 = 1;

pub const CHILD_MAGIC: &[u8; 8] = b"BRRC0001";
pub const CHILD_VERSION: u32 = 1;

/// Four-byte magic prefix on the local farm broker IPC socket. Interpreted as
/// a big-endian frame length (`0x4246_4931`), it exceeds the legacy 1 MiB
/// `REQUEST_LIMIT`, so legacy and binary IPC sessions are strictly disjoint.
pub const IPC_MAGIC: [u8; 4] = *b"BFI1";
pub const IPC_VERSION: u8 = 1;
/// Fixed `BFI1` frame header: `magic[4] | version[1] | tag[1] | body_len_le[4]`.
pub const IPC_HEADER_LEN: usize = 10;

// `BFI1` client -> broker tags.
pub const IPC_TAG_REMOTE_RUN: u8 = 1;
pub const IPC_TAG_START_REMOTE: u8 = 2;
pub const IPC_TAG_PULL_SCENE: u8 = 3;
pub const IPC_TAG_PUBLISHED: u8 = 4;
pub const IPC_TAG_CLIENT_ALIVE: u8 = 5;

// `BFI1` broker -> client tags.
pub const IPC_TAG_UPLOAD_READY: u8 = 100;
pub const IPC_TAG_HEARTBEAT: u8 = 101;
pub const IPC_TAG_REMOTE_RUN_DONE: u8 = 102;
pub const IPC_TAG_VERIFIED_FRAME: u8 = 103;
pub const IPC_TAG_RENDERED: u8 = 104;
pub const IPC_TAG_COMPLETE: u8 = 105;
pub const IPC_TAG_REFUSED: u8 = 106;
pub const IPC_TAG_SCENE_CHUNK: u8 = 107;
pub const IPC_TAG_PULL_DONE: u8 = 108;

/// Streaming copy buffer size (not a payload cap).
const IO_BUF_BYTES: usize = 256 * 1024;

/// Progress stages emitted during a remote `ba run` or `--pull-scene`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum RemoteRunStage {
    Uploading = 0,
    Unpacking = 1,
    Compiling = 2,
    Executing = 3,
    Packing = 4,
    IndexingCas = 5,
    Pulling = 6,
}

impl RemoteRunStage {
    pub const fn code(self) -> u8 {
        self as u8
    }

    pub fn from_code(code: u8) -> Option<Self> {
        Some(match code {
            0 => Self::Uploading,
            1 => Self::Unpacking,
            2 => Self::Compiling,
            3 => Self::Executing,
            4 => Self::Packing,
            5 => Self::IndexingCas,
            6 => Self::Pulling,
            _ => return None,
        })
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Uploading => "uploading",
            Self::Unpacking => "unpacking",
            Self::Compiling => "compiling",
            Self::Executing => "executing",
            Self::Packing => "packing",
            Self::IndexingCas => "indexing_cas",
            Self::Pulling => "pulling",
        }
    }

    /// Worker `state` label surfaced in `ba status` and farm telemetry while a
    /// remote run is executing this stage.
    pub const fn worker_state(self) -> &'static str {
        match self {
            Self::Uploading => "staging",
            Self::Unpacking => "unpacking",
            Self::Compiling => "compiling",
            Self::Executing => "executing",
            Self::Packing => "sealing",
            Self::IndexingCas => "indexing",
            Self::Pulling => "pulling",
        }
    }

    /// True for non-`"staging"` worker state labels emitted during a remote run.
    pub fn is_active_worker_state(state: &str) -> bool {
        matches!(
            state,
            "unpacking" | "compiling" | "executing" | "sealing" | "indexing" | "pulling"
        )
    }
}

/// How the remote Blood entry point is provided inside a `BRRB0001` bundle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum EntryMode {
    /// `entry` is a portable relative path inside the unpacked project root
    /// (either a `.blood` file or a directory containing `main.blood`).
    Path = 0,
    /// `entry` is inline Blood source text (e.g. `ba run -` from stdin).
    Code = 1,
}

impl EntryMode {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Path),
            1 => Ok(Self::Code),
            other => Err(format!("unknown remote-run entry mode {other}")),
        }
    }
}

/// Specification for executing a Blood program and sealing its scene/sim on a
/// remote farm worker.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoteRunSpec {
    pub session_id: String,
    /// Keep the warm `--remote-run-child` alive on the worker after this call
    /// so subsequent `ba run - --session S` edits mutate in place.
    pub keep_session: bool,
    /// Reset the worker's warm session scene and unpacked workspace before running.
    pub reset: bool,
    pub entry_mode: EntryMode,
    /// Portable relative path (for [`EntryMode::Path`]) or inline source (for [`EntryMode::Code`]).
    pub entry: String,
    /// Portable relative working directory inside the unpacked project root (`""` = root).
    pub rel_cwd: String,
    /// Portable relative paths of `--in` / `--open` assets inside the project root.
    pub inputs: Vec<String>,
    /// Runtime `key=value` script arguments (excluded from compile hash).
    pub args: Vec<(String, String)>,
    pub denoise: bool,
    pub include_qa: bool,
    pub bake_actors: bool,
    /// Explicit frames to ensure/bake and pack into `BASIM001`. When empty, the
    /// worker packs the scene's full `frame_start..=frame_end` range.
    pub frames: Vec<i32>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub samples: Option<u32>,
    /// Optional render output format override (`PNG`, `OPEN_EXR`, `OPEN_EXR_MULTILAYER`).
    pub file_format: Option<String>,
    pub film_transparent: Option<bool>,
    /// Optional render engine override (defaults to `CYCLES` when sealing for farm).
    pub engine: Option<String>,
    /// Preferred worker endpoint ID (for warm incremental edits on an existing session).
    pub preferred_seeder: Option<[u8; 32]>,
    /// Fail closed if `preferred_seeder` is not available in the active cohort.
    pub require_preferred_seeder: bool,
    /// Non-secret provenance carried into the resulting [`RemoteScenePin`].
    pub provider: String,
    pub preset: String,
    pub volume_id: String,
    /// Required/explicit extension metadata resolved on Home before dispatch.
    pub extensions: ExtRunSpec,
}

impl Default for RemoteRunSpec {
    fn default() -> Self {
        Self {
            session_id: String::new(),
            keep_session: false,
            reset: false,
            entry_mode: EntryMode::Code,
            entry: String::new(),
            rel_cwd: String::new(),
            inputs: Vec::new(),
            args: Vec::new(),
            denoise: true,
            include_qa: true,
            bake_actors: false,
            frames: Vec::new(),
            width: None,
            height: None,
            samples: None,
            file_format: None,
            film_transparent: None,
            engine: None,
            preferred_seeder: None,
            require_preferred_seeder: false,
            provider: String::new(),
            preset: String::new(),
            volume_id: String::new(),
            extensions: ExtRunSpec::default(),
        }
    }
}

impl RemoteRunSpec {
    pub fn encode_le(&self) -> Result<Vec<u8>, String> {
        let mut w = Writer::new();
        w.u32(1); // spec version
        w.str(&self.session_id)?;
        w.bool(self.keep_session);
        w.bool(self.reset);
        w.u8(self.entry_mode as u8);
        w.str(&self.entry)?;
        w.str(&self.rel_cwd)?;
        w.len(self.inputs.len())?;
        for inp in &self.inputs {
            w.str(inp)?;
        }
        w.len(self.args.len())?;
        for (k, v) in &self.args {
            w.str(k)?;
            w.str(v)?;
        }
        w.bool(self.denoise);
        w.bool(self.include_qa);
        w.bool(self.bake_actors);
        w.len(self.frames.len())?;
        for &f in &self.frames {
            w.i32(f);
        }
        w.opt_u32(self.width);
        w.opt_u32(self.height);
        w.opt_u32(self.samples);
        w.opt_str(self.file_format.as_deref())?;
        w.opt_bool(self.film_transparent);
        w.opt_str(self.engine.as_deref())?;
        w.opt_hash(self.preferred_seeder.as_ref());
        w.bool(self.require_preferred_seeder);
        w.str(&self.provider)?;
        w.str(&self.preset)?;
        w.str(&self.volume_id)?;
        write_ext_run_spec(&mut w, &self.extensions)?;
        Ok(w.0)
    }

    pub fn decode_le(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader::new(bytes);
        let ver = r.u32()?;
        if ver != 1 {
            return Err(format!("unsupported RemoteRunSpec version {ver}"));
        }
        let session_id = r.str()?;
        let keep_session = r.bool()?;
        let reset = r.bool()?;
        let entry_mode = EntryMode::from_u8(r.u8()?)?;
        let entry = r.str()?;
        let rel_cwd = r.str()?;
        if !rel_cwd.is_empty() && !linked::portable(&rel_cwd) {
            return Err(format!("non-portable remote-run rel_cwd: {rel_cwd}"));
        }
        if entry_mode == EntryMode::Path && !entry.is_empty() && !linked::portable(&entry) {
            return Err(format!("non-portable remote-run entry path: {entry}"));
        }
        let icount = r.count(4)?;
        let mut inputs = Vec::with_capacity(icount);
        for _ in 0..icount {
            let p = r.str()?;
            if !linked::portable(&p) {
                return Err(format!("non-portable remote-run input path: {p}"));
            }
            inputs.push(p);
        }
        let acount = r.count(8)?;
        let mut args = Vec::with_capacity(acount);
        for _ in 0..acount {
            args.push((r.str()?, r.str()?));
        }
        let denoise = r.bool()?;
        let include_qa = r.bool()?;
        let bake_actors = r.bool()?;
        let fcount = r.count(4)?;
        let mut frames = Vec::with_capacity(fcount);
        for _ in 0..fcount {
            frames.push(r.i32()?);
        }
        let width = r.opt_u32()?;
        let height = r.opt_u32()?;
        let samples = r.opt_u32()?;
        let file_format = r.opt_str()?;
        let film_transparent = r.opt_bool()?;
        let engine = r.opt_str()?;
        let preferred_seeder = r.opt_hash()?;
        let require_preferred_seeder = r.bool()?;
        let provider = r.str()?;
        let preset = r.str()?;
        let volume_id = r.str()?;
        let extensions = read_ext_run_spec(&mut r)?;
        r.finish()?;
        Ok(Self {
            session_id,
            keep_session,
            reset,
            entry_mode,
            entry,
            rel_cwd,
            inputs,
            args,
            denoise,
            include_qa,
            bake_actors,
            frames,
            width,
            height,
            samples,
            file_format,
            film_transparent,
            engine,
            preferred_seeder,
            require_preferred_seeder,
            provider,
            preset,
            volume_id,
            extensions,
        })
    }
}

/// Lightweight scene metadata captured on the producer worker when sealing the
/// baked `.blend` + `BASIM001` (+ optional `BALINK01`) payload.
#[derive(Clone, Debug, PartialEq)]
pub struct RemoteSceneMeta {
    pub width: u32,
    pub height: u32,
    pub percentage: u32,
    pub samples: u32,
    pub device: Device,
    pub frame_start: i32,
    pub frame_end: i32,
    pub fps: f32,
    pub engine: String,
    pub file_format: String,
    pub color_mode: String,
    pub color_depth: String,
    pub film_transparent: bool,
    pub packed_frames: Vec<i32>,
    pub has_sim_bundle: bool,
    pub sim_bytes: u64,
    pub blend_bytes: u64,
    /// Exact byte length of the sealed scene before any appended `BAEXTE01` trailer.
    pub raw_scene_len: u64,
    /// Exact SHA-256 of the sealed scene before any appended `BAEXTE01` trailer.
    pub raw_scene_sha256: [u8; 32],
    /// Whether the indexed CAS manifest already carries a trailing `BAEXTE01`
    /// extension envelope so sibling pods pull extensions directly from Pod 0.
    pub has_ext_envelope: bool,
    pub required_extensions: Vec<ExtRequirement>,
    pub warnings: Vec<String>,
}

impl RemoteSceneMeta {
    pub fn is_exr(&self) -> bool {
        matches!(
            self.file_format.as_str(),
            "OPEN_EXR" | "OPEN_EXR_MULTILAYER"
        )
    }

    pub fn is_multilayer_exr(&self) -> bool {
        self.file_format == "OPEN_EXR_MULTILAYER"
    }

    pub fn write_to(&self, w: &mut Writer) -> Result<(), String> {
        if !self.fps.is_finite() || self.fps <= 0.0 {
            return Err("RemoteSceneMeta fps must be finite and positive".to_owned());
        }
        w.u32(self.width);
        w.u32(self.height);
        w.u32(self.percentage);
        w.u32(self.samples);
        w.u8(encode_device(self.device));
        w.i32(self.frame_start);
        w.i32(self.frame_end);
        w.raw(&self.fps.to_le_bytes());
        w.str(&self.engine)?;
        w.str(&self.file_format)?;
        w.str(&self.color_mode)?;
        w.str(&self.color_depth)?;
        w.bool(self.film_transparent);
        w.len(self.packed_frames.len())?;
        for &f in &self.packed_frames {
            w.i32(f);
        }
        w.bool(self.has_sim_bundle);
        w.u64(self.sim_bytes);
        w.u64(self.blend_bytes);
        w.u64(self.raw_scene_len);
        w.raw(&self.raw_scene_sha256);
        w.bool(self.has_ext_envelope);
        write_ext_requirements(w, &self.required_extensions)?;
        w.len(self.warnings.len())?;
        for warn in &self.warnings {
            w.str(warn)?;
        }
        Ok(())
    }

    pub fn read_from(r: &mut Reader<'_>) -> Result<Self, String> {
        let width = r.u32()?;
        let height = r.u32()?;
        let percentage = r.u32()?;
        let samples = r.u32()?;
        let device = decode_device(r.u8()?)?;
        let frame_start = r.i32()?;
        let frame_end = r.i32()?;
        let fps = f32::from_le_bytes(r.array::<4>()?);
        if !fps.is_finite() || fps <= 0.0 {
            return Err("invalid RemoteSceneMeta fps".to_owned());
        }
        let engine = r.str()?;
        let file_format = r.str()?;
        let color_mode = r.str()?;
        let color_depth = r.str()?;
        let film_transparent = r.bool()?;
        let pf_count = r.count(4)?;
        let mut packed_frames = Vec::with_capacity(pf_count);
        for _ in 0..pf_count {
            packed_frames.push(r.i32()?);
        }
        let has_sim_bundle = r.bool()?;
        let sim_bytes = r.u64()?;
        let blend_bytes = r.u64()?;
        let raw_scene_len = r.u64()?;
        let raw_scene_sha256 = r.array::<32>()?;
        let has_ext_envelope = r.bool()?;
        let required_extensions = read_ext_requirements(r)?;
        let wcount = r.count(4)?;
        let mut warnings = Vec::with_capacity(wcount);
        for _ in 0..wcount {
            warnings.push(r.str()?);
        }
        Ok(Self {
            width,
            height,
            percentage,
            samples,
            device,
            frame_start,
            frame_end,
            fps,
            engine,
            file_format,
            color_mode,
            color_depth,
            film_transparent,
            packed_frames,
            has_sim_bundle,
            sim_bytes,
            blend_bytes,
            raw_scene_len,
            raw_scene_sha256,
            has_ext_envelope,
            required_extensions,
            warnings,
        })
    }

    pub fn encode_le(&self) -> Result<Vec<u8>, String> {
        let mut w = Writer::new();
        self.write_to(&mut w)?;
        Ok(w.0)
    }

    pub fn decode_le(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader::new(bytes);
        let meta = Self::read_from(&mut r)?;
        r.finish()?;
        Ok(meta)
    }
}

/// Per-frame `blend == 0` delta simulation slice (`BASIM001`/`BAFLUID1`)
/// indexed in the producer worker's CAS (and optional shared volume).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoteFrameSlice {
    pub frame: i32,
    /// Canonical encoded `Manifest` descriptor for this frame's delta slice.
    pub manifest_descriptor: Vec<u8>,
    /// SHA-256 of `manifest_descriptor`.
    pub manifest_sha256: [u8; 32],
    /// Total logical bytes of this frame's delta slice.
    pub logical_bytes: u64,
    /// Dynamic simulation sample payload bytes in this frame's delta slice.
    pub sample_bytes: u64,
}

/// Pre-indexed remote delta simulation slices for a `SceneBacking::Remote`
/// run so every pod stages and opens the static base `.blend` ONCE and pulls
/// only lightweight per-lease delta slices via P2P or shared CAS (0 Home bytes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoteSimSlices {
    /// Canonical encoded `Manifest` descriptor for the once-staged base scene
    /// (base `.blend` + `BALINK01` + shared static snow chunks + empty-frame
    /// `BASIM001` + optional `BAEXTE01`).
    pub base_manifest_descriptor: Vec<u8>,
    /// SHA-256 of `base_manifest_descriptor`.
    pub base_manifest_sha256: [u8; 32],
    /// Total logical bytes of the base scene.
    pub base_logical_bytes: u64,
    /// Per-frame delta slices sorted ascending by `frame`.
    pub frames: Vec<RemoteFrameSlice>,
}

/// Pinned reference to a baked scene + `BASIM001` living exclusively in a
/// remote worker's CAS (and optional shared cloud volume). Home never holds
/// the payload bytes unless the user explicitly passes `--pull-scene`.
#[derive(Clone, Debug, PartialEq)]
pub struct RemoteScenePin {
    /// Canonical encoded `ba_farm::manifest::Manifest` descriptor.
    pub manifest_descriptor: Vec<u8>,
    /// SHA-256 of `manifest_descriptor`.
    pub manifest_sha256: [u8; 32],
    /// Total logical bytes described by `manifest_descriptor` (including any `BAEXTE01`).
    pub logical_bytes: u64,
    /// Public endpoint ID of the producer worker holding the pinned CAS chunks.
    pub seeder_id: [u8; 32],
    /// Whether the producer worker flushed all chunks to a shared cloud volume CAS.
    pub shared_volume: bool,
    pub volume_id: String,
    pub provider: String,
    pub preset: String,
    pub meta: RemoteSceneMeta,
    /// Input bundle bytes actually transferred from Home to the producer worker.
    pub input_bytes_uploaded: u64,
    /// Input bundle bytes satisfied from the producer worker's CAS.
    pub input_cache_hit_bytes: u64,
    /// Newly inserted baked CAS bytes on the producer worker.
    pub cas_new_bytes: u64,
    /// Previously cached baked CAS bytes reused on the producer worker (warm edits).
    pub cas_reused_bytes: u64,
    /// Optional pre-indexed base + per-frame delta simulation slices so
    /// `SceneBacking::Remote` sim runs stage the base `.blend` ONCE per pod.
    pub sim_slices: Option<RemoteSimSlices>,
}

impl RemoteScenePin {
    pub fn seeder_hex(&self) -> String {
        hex_lower(&self.seeder_id)
    }

    pub fn manifest_hex(&self) -> String {
        hex_lower(&self.manifest_sha256)
    }

    pub fn raw_scene_hex(&self) -> String {
        hex_lower(&self.meta.raw_scene_sha256)
    }

    pub fn encode_le(&self) -> Result<Vec<u8>, String> {
        let mut w = Writer::new();
        w.raw(PIN_MAGIC);
        let ver = if self.sim_slices.is_some() {
            PIN_VERSION_SLICED
        } else {
            PIN_VERSION
        };
        w.u32(ver);
        w.bytes(&self.manifest_descriptor)?;
        w.raw(&self.manifest_sha256);
        w.u64(self.logical_bytes);
        w.raw(&self.seeder_id);
        w.bool(self.shared_volume);
        w.str(&self.volume_id)?;
        w.str(&self.provider)?;
        w.str(&self.preset)?;
        self.meta.write_to(&mut w)?;
        w.u64(self.input_bytes_uploaded);
        w.u64(self.input_cache_hit_bytes);
        w.u64(self.cas_new_bytes);
        w.u64(self.cas_reused_bytes);
        if let Some(slices) = &self.sim_slices {
            w.bytes(&slices.base_manifest_descriptor)?;
            w.raw(&slices.base_manifest_sha256);
            w.u64(slices.base_logical_bytes);
            w.u32(
                u32::try_from(slices.frames.len())
                    .map_err(|_| "BRSP0001 remote sim slice frame count overflow".to_owned())?,
            );
            for f in &slices.frames {
                w.i32(f.frame);
                w.bytes(&f.manifest_descriptor)?;
                w.raw(&f.manifest_sha256);
                w.u64(f.logical_bytes);
                w.u64(f.sample_bytes);
            }
        }
        Ok(w.0)
    }

    pub fn decode_le(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader::new(bytes);
        if r.take(8)? != PIN_MAGIC {
            return Err("invalid BRSP0001 magic".to_owned());
        }
        let ver = r.u32()?;
        if ver != PIN_VERSION && ver != PIN_VERSION_SLICED {
            return Err(format!("unsupported BRSP0001 version {ver}"));
        }
        let manifest_descriptor = r.bytes()?;
        let manifest_sha256 = r.array::<32>()?;
        let logical_bytes = r.u64()?;
        let seeder_id = r.array::<32>()?;
        let shared_volume = r.bool()?;
        let volume_id = r.str()?;
        let provider = r.str()?;
        let preset = r.str()?;
        let meta = RemoteSceneMeta::read_from(&mut r)?;
        let input_bytes_uploaded = r.u64()?;
        let input_cache_hit_bytes = r.u64()?;
        let cas_new_bytes = r.u64()?;
        let cas_reused_bytes = r.u64()?;
        let sim_slices = if ver == PIN_VERSION_SLICED {
            let base_manifest_descriptor = r.bytes()?;
            let base_manifest_sha256 = r.array::<32>()?;
            let base_logical_bytes = r.u64()?;
            let count = r.u32()? as usize;
            if count > 1_048_576 {
                return Err("BRSP0001 remote sim slice frame count out of range".to_owned());
            }
            let mut frames = Vec::with_capacity(count.min(4096));
            let mut prev_frame: Option<i32> = None;
            for _ in 0..count {
                let frame = r.i32()?;
                if let Some(prev) = prev_frame
                    && frame <= prev
                {
                    return Err("BRSP0001 remote sim slice frames must be strictly ascending".to_owned());
                }
                prev_frame = Some(frame);
                let manifest_descriptor = r.bytes()?;
                let manifest_sha256 = r.array::<32>()?;
                let logical_bytes = r.u64()?;
                let sample_bytes = r.u64()?;
                frames.push(RemoteFrameSlice {
                    frame,
                    manifest_descriptor,
                    manifest_sha256,
                    logical_bytes,
                    sample_bytes,
                });
            }
            Some(RemoteSimSlices {
                base_manifest_descriptor,
                base_manifest_sha256,
                base_logical_bytes,
                frames,
            })
        } else {
            None
        };
        r.finish()?;
        Ok(Self {
            manifest_descriptor,
            manifest_sha256,
            logical_bytes,
            seeder_id,
            shared_volume,
            volume_id,
            provider,
            preset,
            meta,
            input_bytes_uploaded,
            input_cache_hit_bytes,
            cas_new_bytes,
            cas_reused_bytes,
            sim_slices,
        })
    }
}

/// Successful remote `ba run` payload returned from the producer worker.
#[derive(Clone, Debug, PartialEq)]
pub struct RemoteRunOk {
    pub pin: RemoteScenePin,
    pub stdout: String,
    pub artifact_hash: String,
    pub cache_hit: bool,
    pub compile_ms: u64,
    pub exec_ms: u64,
    pub pack_ms: u64,
    pub qa_summary: String,
}

/// Untruncated error returned from a remote `ba run`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoteRunErr {
    pub error_code: String,
    pub message: String,
    pub hint: String,
    pub stdout: String,
}

/// Outcome of a remote `ba run` (`BRRR0001`).
#[derive(Clone, Debug, PartialEq)]
pub enum RemoteRunResult {
    Ok(Box<RemoteRunOk>),
    Err(RemoteRunErr),
}

impl RemoteRunResult {
    pub fn encode_le(&self) -> Result<Vec<u8>, String> {
        let mut w = Writer::new();
        w.raw(RESULT_MAGIC);
        w.u32(RESULT_VERSION);
        match self {
            Self::Ok(ok) => {
                w.u8(1);
                let pin_bytes = ok.pin.encode_le()?;
                w.bytes(&pin_bytes)?;
                w.str(&ok.stdout)?;
                w.str(&ok.artifact_hash)?;
                w.bool(ok.cache_hit);
                w.u64(ok.compile_ms);
                w.u64(ok.exec_ms);
                w.u64(ok.pack_ms);
                w.str(&ok.qa_summary)?;
            }
            Self::Err(err) => {
                w.u8(0);
                w.str(&err.error_code)?;
                w.str(&err.message)?;
                w.str(&err.hint)?;
                w.str(&err.stdout)?;
            }
        }
        Ok(w.0)
    }

    pub fn decode_le(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader::new(bytes);
        if r.take(8)? != RESULT_MAGIC {
            return Err("invalid BRRR0001 magic".to_owned());
        }
        let ver = r.u32()?;
        if ver != RESULT_VERSION {
            return Err(format!("unsupported BRRR0001 version {ver}"));
        }
        let ok = r.bool()?;
        let out = if ok {
            let pin_bytes = r.bytes()?;
            let pin = RemoteScenePin::decode_le(&pin_bytes)?;
            let stdout = r.str()?;
            let artifact_hash = r.str()?;
            let cache_hit = r.bool()?;
            let compile_ms = r.u64()?;
            let exec_ms = r.u64()?;
            let pack_ms = r.u64()?;
            let qa_summary = r.str()?;
            Self::Ok(Box::new(RemoteRunOk {
                pin,
                stdout,
                artifact_hash,
                cache_hit,
                compile_ms,
                exec_ms,
                pack_ms,
                qa_summary,
            }))
        } else {
            Self::Err(RemoteRunErr {
                error_code: r.str()?,
                message: r.str()?,
                hint: r.str()?,
                stdout: r.str()?,
            })
        };
        r.finish()?;
        Ok(out)
    }
}

/// Request sent from `ba-daemon --farm-worker` to `ba-daemon --remote-run-child`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RemoteRunChildReq {
    Run {
        bundle_path: String,
        out_scene_path: String,
    },
    Shutdown,
}

/// Response sent from `ba-daemon --remote-run-child` to `ba-daemon --farm-worker`.
#[derive(Clone, Debug, PartialEq)]
pub enum RemoteRunChildResp {
    Progress {
        stage: u8,
        elapsed_ms: u64,
    },
    Done {
        meta: Box<RemoteSceneMeta>,
        stdout: String,
        artifact_hash: String,
        cache_hit: bool,
        compile_ms: u64,
        exec_ms: u64,
        pack_ms: u64,
        qa_summary: String,
    },
    Error(RemoteRunErr),
}

impl RemoteRunChildReq {
    pub fn encode_frame(&self) -> Result<Vec<u8>, String> {
        let mut w = Writer::new();
        match self {
            Self::Run {
                bundle_path,
                out_scene_path,
            } => {
                w.u8(1);
                w.str(bundle_path)?;
                w.str(out_scene_path)?;
            }
            Self::Shutdown => w.u8(2),
        }
        wrap_child_frame(&w.0)
    }

    pub fn decode_body(body: &[u8]) -> Result<Self, String> {
        let mut r = Reader::new(body);
        let tag = r.u8()?;
        let out = match tag {
            1 => Self::Run {
                bundle_path: r.str()?,
                out_scene_path: r.str()?,
            },
            2 => Self::Shutdown,
            other => return Err(format!("unknown BRRC0001 request tag {other}")),
        };
        r.finish()?;
        Ok(out)
    }
}

impl RemoteRunChildResp {
    pub fn encode_frame(&self) -> Result<Vec<u8>, String> {
        let mut w = Writer::new();
        match self {
            Self::Progress { stage, elapsed_ms } => {
                w.u8(1);
                w.u8(*stage);
                w.u64(*elapsed_ms);
            }
            Self::Done {
                meta,
                stdout,
                artifact_hash,
                cache_hit,
                compile_ms,
                exec_ms,
                pack_ms,
                qa_summary,
            } => {
                w.u8(2);
                meta.write_to(&mut w)?;
                w.str(stdout)?;
                w.str(artifact_hash)?;
                w.bool(*cache_hit);
                w.u64(*compile_ms);
                w.u64(*exec_ms);
                w.u64(*pack_ms);
                w.str(qa_summary)?;
            }
            Self::Error(err) => {
                w.u8(3);
                w.str(&err.error_code)?;
                w.str(&err.message)?;
                w.str(&err.hint)?;
                w.str(&err.stdout)?;
            }
        }
        wrap_child_frame(&w.0)
    }

    pub fn decode_body(body: &[u8]) -> Result<Self, String> {
        let mut r = Reader::new(body);
        let tag = r.u8()?;
        let out = match tag {
            1 => Self::Progress {
                stage: r.u8()?,
                elapsed_ms: r.u64()?,
            },
            2 => {
                let meta = RemoteSceneMeta::read_from(&mut r)?;
                Self::Done {
                    meta: Box::new(meta),
                    stdout: r.str()?,
                    artifact_hash: r.str()?,
                    cache_hit: r.bool()?,
                    compile_ms: r.u64()?,
                    exec_ms: r.u64()?,
                    pack_ms: r.u64()?,
                    qa_summary: r.str()?,
                }
            }
            3 => Self::Error(RemoteRunErr {
                error_code: r.str()?,
                message: r.str()?,
                hint: r.str()?,
                stdout: r.str()?,
            }),
            other => return Err(format!("unknown BRRC0001 response tag {other}")),
        };
        r.finish()?;
        Ok(out)
    }
}

/// Fixed `BRRC0001` frame header length: `magic[8] | version[4] | len_le[4]`.
pub const CHILD_HEADER_LEN: usize = 16;

fn wrap_child_frame(body: &[u8]) -> Result<Vec<u8>, String> {
    let len = u32::try_from(body.len()).map_err(|_| "BRRC0001 frame overflow".to_owned())?;
    let mut out = Vec::with_capacity(CHILD_HEADER_LEN + body.len());
    out.extend_from_slice(CHILD_MAGIC);
    out.extend_from_slice(&CHILD_VERSION.to_le_bytes());
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(body);
    Ok(out)
}

pub fn decode_child_header(hdr: &[u8; CHILD_HEADER_LEN]) -> Result<u32, String> {
    if &hdr[..8] != CHILD_MAGIC {
        return Err("invalid BRRC0001 magic".to_owned());
    }
    let ver = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
    if ver != CHILD_VERSION {
        return Err(format!("unsupported BRRC0001 version {ver}"));
    }
    Ok(u32::from_le_bytes(hdr[12..16].try_into().unwrap()))
}

pub fn read_child_frame_sync(r: &mut impl Read) -> io::Result<Option<Vec<u8>>> {
    let mut hdr = [0u8; CHILD_HEADER_LEN];
    match r.read_exact(&mut hdr[..1]) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    r.read_exact(&mut hdr[1..])?;
    let len = decode_child_header(&hdr)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))? as usize;
    let mut body = vec![0u8; len];
    r.read_exact(&mut body)?;
    Ok(Some(body))
}

/// Encode a `BFI1` frame with header and body.
pub fn encode_ipc_frame(tag: u8, body: &[u8]) -> Result<Vec<u8>, String> {
    let len = u32::try_from(body.len()).map_err(|_| "BFI1 frame length overflow".to_owned())?;
    let mut out = Vec::with_capacity(IPC_HEADER_LEN + body.len());
    out.extend_from_slice(&IPC_MAGIC);
    out.push(IPC_VERSION);
    out.push(tag);
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(body);
    Ok(out)
}

/// Decode the remaining 6 bytes of a `BFI1` header after `IPC_MAGIC` was read.
pub fn decode_ipc_header_tail(tail: &[u8; 6]) -> Result<(u8, u32), String> {
    if tail[0] != IPC_VERSION {
        return Err(format!("unsupported BFI1 version {}", tail[0]));
    }
    let tag = tail[1];
    let len = u32::from_le_bytes(tail[2..6].try_into().unwrap());
    Ok((tag, len))
}

/// Write a `BFI1` frame to a synchronous stream and flush.
pub fn write_ipc_frame(w: &mut impl Write, tag: u8, body: &[u8]) -> io::Result<()> {
    let len = u32::try_from(body.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "BFI1 frame length overflow"))?;
    let mut hdr = [0u8; IPC_HEADER_LEN];
    hdr[..4].copy_from_slice(&IPC_MAGIC);
    hdr[4] = IPC_VERSION;
    hdr[5] = tag;
    hdr[6..10].copy_from_slice(&len.to_le_bytes());
    w.write_all(&hdr)?;
    if !body.is_empty() {
        w.write_all(body)?;
    }
    w.flush()
}

/// Read one `BFI1` frame from a synchronous stream.
pub fn read_ipc_frame(r: &mut impl Read) -> io::Result<(u8, Vec<u8>)> {
    let mut hdr = [0u8; IPC_HEADER_LEN];
    r.read_exact(&mut hdr)?;
    if hdr[..4] != IPC_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid BFI1 magic",
        ));
    }
    let tail: [u8; 6] = hdr[4..10].try_into().unwrap();
    let (tag, len) = decode_ipc_header_tail(&tail)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let mut body = vec![0u8; len as usize];
    if !body.is_empty() {
        r.read_exact(&mut body)?;
    }
    Ok((tag, body))
}

/// Stream a `BRRB0001` input bundle to `out_path`.
///
/// Each entry in `files` is `(portable_rel_path, source_path_on_disk)`. Files
/// are streamed in fixed 256 KiB chunks with per-file BLAKE3 verification so
/// arbitrarily large input assets never buffer in RAM.
pub fn write_input_bundle(
    out_path: &Path,
    spec: &RemoteRunSpec,
    files: &[(String, PathBuf)],
) -> io::Result<u64> {
    let spec_bytes = spec
        .encode_le()
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    let spec_len = u32::try_from(spec_bytes.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "remote-run spec overflow"))?;
    let file_count = u32::try_from(files.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "remote-run file count overflow"))?;

    let mut seen = BTreeSet::new();
    for (rel, _) in files {
        if !linked::portable(rel) || !seen.insert(rel.to_lowercase()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid or duplicate portable bundle path: {rel}"),
            ));
        }
    }

    let file = File::create(out_path)?;
    let mut w = BufWriter::with_capacity(IO_BUF_BYTES, file);
    w.write_all(BUNDLE_MAGIC)?;
    w.write_all(&BUNDLE_VERSION.to_le_bytes())?;
    w.write_all(&spec_len.to_le_bytes())?;
    w.write_all(&spec_bytes)?;
    w.write_all(&file_count.to_le_bytes())?;

    let mut total: u64 = 8 + 4 + 4 + spec_bytes.len() as u64 + 4;
    let mut buf = vec![0u8; IO_BUF_BYTES];

    // Sort deterministically by relative path for reproducible CAS chunks.
    let mut sorted: Vec<&(String, PathBuf)> = files.iter().collect();
    sorted.sort_by(|a, b| a.0.cmp(&b.0));

    for (rel, src_path) in sorted {
        let rel_bytes = rel.as_bytes();
        let rel_len = u32::try_from(rel_bytes.len()).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "bundle relative path overflow")
        })?;
        // Pass 1: hash and measure exact file length without buffering.
        let mut src = File::open(src_path)?;
        let mut hasher = blake3::Hasher::new();
        let mut expected_len = 0u64;
        loop {
            let n = src.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            expected_len = expected_len.checked_add(n as u64).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "bundle file length overflow")
            })?;
        }
        let digest = *hasher.finalize().as_bytes();

        w.write_all(&rel_len.to_le_bytes())?;
        w.write_all(rel_bytes)?;
        w.write_all(&expected_len.to_le_bytes())?;
        w.write_all(&digest)?;
        total += 4 + rel_bytes.len() as u64 + 8 + 32;

        // Pass 2: stream exact bytes while re-verifying against concurrent modification.
        use std::io::Seek;
        src.rewind()?;
        let mut check = blake3::Hasher::new();
        let mut copied = 0u64;
        loop {
            let n = src.read(&mut buf)?;
            if n == 0 {
                break;
            }
            check.update(&buf[..n]);
            w.write_all(&buf[..n])?;
            copied += n as u64;
        }
        if copied != expected_len || *check.finalize().as_bytes() != digest {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("input file changed while packing remote-run bundle: {}", src_path.display()),
            ));
        }
        total += copied;
    }

    w.flush()?;
    let inner = w.into_inner().map_err(|e| e.into_error())?;
    inner.sync_data()?;
    Ok(total)
}

/// Read only the [`RemoteRunSpec`] header from a `BRRB0001` bundle file.
pub fn read_input_bundle_spec(bundle_path: &Path) -> io::Result<RemoteRunSpec> {
    let mut r = BufReader::new(File::open(bundle_path)?);
    read_bundle_spec_from(&mut r)
}

fn read_bundle_spec_from(r: &mut impl Read) -> io::Result<RemoteRunSpec> {
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != BUNDLE_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid BRRB0001 magic",
        ));
    }
    let mut u32_buf = [0u8; 4];
    r.read_exact(&mut u32_buf)?;
    let ver = u32::from_le_bytes(u32_buf);
    if ver != BUNDLE_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported BRRB0001 version {ver}"),
        ));
    }
    r.read_exact(&mut u32_buf)?;
    let spec_len = u32::from_le_bytes(u32_buf) as usize;
    let mut spec_bytes = vec![0u8; spec_len];
    r.read_exact(&mut spec_bytes)?;
    RemoteRunSpec::decode_le(&spec_bytes)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

/// Stream-unpack a `BRRB0001` bundle into `dest_root`, verifying every path is
/// strictly portable/confined and every file matches its recorded BLAKE3 digest.
///
/// When `spec.reset` is true, any existing contents of `dest_root` are cleared
/// first; otherwise files overlay cleanly onto an existing warm workspace.
pub fn unpack_input_bundle(bundle_path: &Path, dest_root: &Path) -> io::Result<RemoteRunSpec> {
    let mut r = BufReader::with_capacity(IO_BUF_BYTES, File::open(bundle_path)?);
    let spec = read_bundle_spec_from(&mut r)?;
    if spec.reset && dest_root.exists() {
        fs::remove_dir_all(dest_root)?;
    }
    fs::create_dir_all(dest_root)?;
    let canon_root = fs::canonicalize(dest_root)?;

    let mut u32_buf = [0u8; 4];
    let mut u64_buf = [0u8; 8];
    r.read_exact(&mut u32_buf)?;
    let file_count = u32::from_le_bytes(u32_buf);

    let mut seen = BTreeSet::new();
    let mut buf = vec![0u8; IO_BUF_BYTES];

    for _ in 0..file_count {
        r.read_exact(&mut u32_buf)?;
        let rel_len = u32::from_le_bytes(u32_buf) as usize;
        if rel_len == 0 || rel_len > 1024 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid BRRB0001 relative path length",
            ));
        }
        let mut rel_bytes = vec![0u8; rel_len];
        r.read_exact(&mut rel_bytes)?;
        let rel = String::from_utf8(rel_bytes).map_err(|e| {
            io::Error::new(io::ErrorKind::InvalidData, format!("non-UTF8 path: {e}"))
        })?;
        if !linked::portable(&rel) || !seen.insert(rel.to_lowercase()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid or duplicate BRRB0001 path: {rel}"),
            ));
        }
        r.read_exact(&mut u64_buf)?;
        let file_len = u64::from_le_bytes(u64_buf);
        let mut expected_hash = [0u8; 32];
        r.read_exact(&mut expected_hash)?;

        let mut target = canon_root.clone();
        for part in rel.split('/') {
            target.push(part);
        }
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
            let canon_parent = fs::canonicalize(parent)?;
            if !canon_parent.starts_with(&canon_root) {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!("BRRB0001 path escapes workspace root: {rel}"),
                ));
            }
        }
        // Refuse writing through a pre-existing symlink.
        if let Ok(meta) = fs::symlink_metadata(&target)
            && meta.file_type().is_symlink()
        {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("BRRB0001 target is a symlink: {rel}"),
            ));
        }

        let tmp = target.with_extension(format!("brrb.tmp.{}", std::process::id()));
        let mut out = BufWriter::with_capacity(IO_BUF_BYTES, File::create(&tmp)?);
        let mut hasher = blake3::Hasher::new();
        let mut remaining = file_len;
        while remaining > 0 {
            let want = usize::try_from(remaining.min(buf.len() as u64)).unwrap();
            r.read_exact(&mut buf[..want])?;
            hasher.update(&buf[..want]);
            out.write_all(&buf[..want])?;
            remaining -= want as u64;
        }
        out.flush()?;
        drop(out);
        if *hasher.finalize().as_bytes() != expected_hash {
            let _ = fs::remove_file(&tmp);
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("BRRB0001 BLAKE3 mismatch for {rel}"),
            ));
        }
        fs::rename(&tmp, &target).inspect_err(|_| {
            let _ = fs::remove_file(&tmp);
        })?;
    }

    // Reject trailing garbage (any `BAEXTE01` envelope must be stripped first).
    let mut extra = [0u8; 1];
    if r.read(&mut extra)? != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "trailing bytes in BRRB0001 bundle",
        ));
    }
    Ok(spec)
}

pub fn hex_lower(bytes: &[u8]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(LUT[(b >> 4) as usize] as char);
        out.push(LUT[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn encode_device(d: Device) -> u8 {
    match d {
        Device::Cpu => 0,
        Device::Optix => 1,
        Device::Cuda => 2,
        Device::Hip => 3,
        Device::Oneapi => 4,
        Device::Metal => 5,
    }
}

pub fn decode_device(v: u8) -> Result<Device, String> {
    match v {
        0 => Ok(Device::Cpu),
        1 => Ok(Device::Optix),
        2 => Ok(Device::Cuda),
        3 => Ok(Device::Hip),
        4 => Ok(Device::Oneapi),
        5 => Ok(Device::Metal),
        other => Err(format!("unknown device code {other}")),
    }
}

fn write_ext_requirements(w: &mut Writer, reqs: &[ExtRequirement]) -> Result<(), String> {
    w.len(reqs.len())?;
    for req in reqs {
        w.str(&req.id)?;
        w.len(req.eval_ids.len())?;
        for ev in &req.eval_ids {
            w.str(ev)?;
        }
        match &req.provenance {
            Some(p) => {
                w.bool(true);
                let raw = encode_provenance(std::slice::from_ref(p));
                w.bytes(&raw)?;
            }
            None => w.bool(false),
        }
    }
    Ok(())
}

fn read_ext_requirements(r: &mut Reader<'_>) -> Result<Vec<ExtRequirement>, String> {
    let count = r.count(9)?;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let id = r.str()?;
        let ecount = r.count(4)?;
        let mut eval_ids = Vec::with_capacity(ecount);
        for _ in 0..ecount {
            eval_ids.push(r.str()?);
        }
        let provenance = if r.bool()? {
            let raw = r.bytes()?;
            let mut list = decode_provenance(&raw)?;
            if list.len() != 1 {
                return Err("expected single BAEXTM01 provenance record".to_owned());
            }
            Some(list.remove(0))
        } else {
            None
        };
        out.push(ExtRequirement {
            id,
            eval_ids,
            provenance,
        });
    }
    Ok(out)
}

fn write_ext_run_spec(w: &mut Writer, ext: &ExtRunSpec) -> Result<(), String> {
    write_ext_requirements(w, &ext.required)?;
    w.len(ext.sources.len())?;
    for s in &ext.sources {
        w.str(&s.id)?;
        w.str(&s.source)?;
        w.opt_str(s.target.as_deref())?;
    }
    w.bool(ext.bake_actors);
    Ok(())
}

fn read_ext_run_spec(r: &mut Reader<'_>) -> Result<ExtRunSpec, String> {
    let required = read_ext_requirements(r)?;
    let scount = r.count(9)?;
    let mut sources = Vec::with_capacity(scount);
    for _ in 0..scount {
        sources.push(ExtSource {
            id: r.str()?,
            source: r.str()?,
            target: r.opt_str()?,
        });
    }
    let bake_actors = r.bool()?;
    Ok(ExtRunSpec {
        required,
        sources,
        bake_actors,
    })
}

/// Minimal packed little-endian binary writer shared with `BFI1` callers.
#[derive(Default)]
pub struct Writer(pub Vec<u8>);

impl Writer {
    pub fn new() -> Self {
        Self(Vec::new())
    }
    pub fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    pub fn bool(&mut self, v: bool) {
        self.0.push(u8::from(v));
    }
    pub fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn i32(&mut self, v: i32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn raw(&mut self, b: &[u8]) {
        self.0.extend_from_slice(b);
    }
    pub fn len(&mut self, n: usize) -> Result<(), String> {
        let v = u32::try_from(n).map_err(|_| "binary length overflow".to_owned())?;
        self.u32(v);
        Ok(())
    }
    pub fn bytes(&mut self, b: &[u8]) -> Result<(), String> {
        self.len(b.len())?;
        self.raw(b);
        Ok(())
    }
    pub fn str(&mut self, s: &str) -> Result<(), String> {
        self.bytes(s.as_bytes())
    }
    pub fn opt_str(&mut self, s: Option<&str>) -> Result<(), String> {
        match s {
            Some(v) => {
                self.bool(true);
                self.str(v)
            }
            None => {
                self.bool(false);
                Ok(())
            }
        }
    }
    pub fn opt_u32(&mut self, v: Option<u32>) {
        match v {
            Some(n) => {
                self.bool(true);
                self.u32(n);
            }
            None => self.bool(false),
        }
    }
    pub fn opt_bool(&mut self, v: Option<bool>) {
        match v {
            Some(b) => {
                self.bool(true);
                self.bool(b);
            }
            None => self.bool(false),
        }
    }
    pub fn opt_hash(&mut self, h: Option<&[u8; 32]>) {
        match h {
            Some(b) => {
                self.bool(true);
                self.raw(b);
            }
            None => self.bool(false),
        }
    }
}

/// Minimal bounds-checked packed little-endian binary reader.
pub struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self(bytes)
    }
    pub fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let (head, tail) = self
            .0
            .split_at_checked(n)
            .ok_or_else(|| "unexpected end of binary remote-run record".to_owned())?;
        self.0 = tail;
        Ok(head)
    }
    pub fn array<const N: usize>(&mut self) -> Result<[u8; N], String> {
        Ok(self.take(N)?.try_into().unwrap())
    }
    pub fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    pub fn bool(&mut self) -> Result<bool, String> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            v => Err(format!("invalid binary bool {v}")),
        }
    }
    pub fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.array::<4>()?))
    }
    pub fn i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.array::<4>()?))
    }
    pub fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.array::<8>()?))
    }
    pub fn count(&mut self, min_elem_bytes: usize) -> Result<usize, String> {
        let n = self.u32()? as usize;
        if min_elem_bytes > 0 && n > self.0.len() / min_elem_bytes {
            return Err("truncated binary sequence".to_owned());
        }
        Ok(n)
    }
    pub fn bytes(&mut self) -> Result<Vec<u8>, String> {
        let n = self.u32()? as usize;
        Ok(self.take(n)?.to_vec())
    }
    pub fn str(&mut self) -> Result<String, String> {
        let n = self.u32()? as usize;
        let b = self.take(n)?;
        std::str::from_utf8(b)
            .map(str::to_owned)
            .map_err(|e| format!("invalid UTF-8 in binary remote-run record: {e}"))
    }
    pub fn opt_str(&mut self) -> Result<Option<String>, String> {
        if self.bool()? {
            Ok(Some(self.str()?))
        } else {
            Ok(None)
        }
    }
    pub fn opt_u32(&mut self) -> Result<Option<u32>, String> {
        if self.bool()? {
            Ok(Some(self.u32()?))
        } else {
            Ok(None)
        }
    }
    pub fn opt_bool(&mut self) -> Result<Option<bool>, String> {
        if self.bool()? {
            Ok(Some(self.bool()?))
        } else {
            Ok(None)
        }
    }
    pub fn opt_hash(&mut self) -> Result<Option<[u8; 32]>, String> {
        if self.bool()? {
            Ok(Some(self.array::<32>()?))
        } else {
            Ok(None)
        }
    }
    pub fn finish(&self) -> Result<(), String> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err("trailing bytes in binary remote-run record".to_owned())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_meta() -> RemoteSceneMeta {
        RemoteSceneMeta {
            width: 1920,
            height: 1080,
            percentage: 100,
            samples: 64,
            device: Device::Optix,
            frame_start: 1,
            frame_end: 24,
            fps: 24.0,
            engine: "CYCLES".into(),
            file_format: "OPEN_EXR".into(),
            color_mode: "RGBA".into(),
            color_depth: "16".into(),
            film_transparent: true,
            packed_frames: vec![1, 2, 3],
            has_sim_bundle: true,
            sim_bytes: 4_194_304,
            blend_bytes: 1_048_576,
            raw_scene_len: 5_242_880,
            raw_scene_sha256: [0x42; 32],
            has_ext_envelope: true,
            required_extensions: vec![ExtRequirement {
                id: "baku.demo".into(),
                eval_ids: vec!["baku.demo.eval".into()],
                provenance: None,
            }],
            warnings: vec!["note".into()],
        }
    }

    #[test]
    fn spec_pin_result_and_child_roundtrip() {
        let spec = RemoteRunSpec {
            session_id: "shot04".into(),
            keep_session: true,
            reset: false,
            entry_mode: EntryMode::Path,
            entry: "shots/s04/main.blood".into(),
            rel_cwd: "shots/s04".into(),
            inputs: vec!["assets/hero.blend".into()],
            args: vec![("beat".into(), "4".into())],
            denoise: true,
            include_qa: false,
            bake_actors: false,
            frames: vec![1, 2, 3],
            width: Some(1280),
            height: Some(720),
            samples: Some(32),
            file_format: Some("PNG".into()),
            film_transparent: Some(false),
            engine: Some("CYCLES".into()),
            preferred_seeder: Some([0x11; 32]),
            require_preferred_seeder: true,
            provider: "studio".into(),
            preset: "rtx4090".into(),
            volume_id: "vol_1".into(),
            extensions: ExtRunSpec {
                required: vec![ExtRequirement {
                    id: "baku.demo".into(),
                    eval_ids: vec![],
                    provenance: None,
                }],
                sources: vec![ExtSource {
                    id: "baku.demo".into(),
                    source: "/tmp/demo".into(),
                    target: Some("source".into()),
                }],
                bake_actors: false,
            },
        };
        let raw = spec.encode_le().unwrap();
        assert_eq!(RemoteRunSpec::decode_le(&raw).unwrap(), spec);
        assert!(RemoteRunSpec::decode_le(&raw[..raw.len() - 1]).is_err());

        let pin = RemoteScenePin {
            manifest_descriptor: vec![1, 2, 3, 4, 5],
            manifest_sha256: [0xaa; 32],
            logical_bytes: 5_242_880,
            seeder_id: [0xbb; 32],
            shared_volume: true,
            volume_id: "vol_1".into(),
            provider: "studio".into(),
            preset: "rtx4090".into(),
            meta: sample_meta(),
            input_bytes_uploaded: 2048,
            input_cache_hit_bytes: 512,
            cas_new_bytes: 4_000_000,
            cas_reused_bytes: 1_242_880,
            sim_slices: None,
        };
        let pin_raw = pin.encode_le().unwrap();
        assert!(pin_raw.starts_with(PIN_MAGIC));
        assert_eq!(RemoteScenePin::decode_le(&pin_raw).unwrap(), pin);

        let mut sliced_pin = pin.clone();
        sliced_pin.sim_slices = Some(RemoteSimSlices {
            base_manifest_descriptor: vec![9, 8, 7],
            base_manifest_sha256: [0x12; 32],
            base_logical_bytes: 2_000_000,
            frames: vec![
                RemoteFrameSlice {
                    frame: 1,
                    manifest_descriptor: vec![1, 1],
                    manifest_sha256: [0x21; 32],
                    logical_bytes: 4096,
                    sample_bytes: 3800,
                },
                RemoteFrameSlice {
                    frame: 2,
                    manifest_descriptor: vec![2, 2],
                    manifest_sha256: [0x22; 32],
                    logical_bytes: 5120,
                    sample_bytes: 4800,
                },
            ],
        });
        let sliced_raw = sliced_pin.encode_le().unwrap();
        assert_eq!(RemoteScenePin::decode_le(&sliced_raw).unwrap(), sliced_pin);

        let res = RemoteRunResult::Ok(Box::new(RemoteRunOk {
            pin,
            stdout: "baked 24 frames\n".into(),
            artifact_hash: "c".repeat(64),
            cache_hit: false,
            compile_ms: 120,
            exec_ms: 4500,
            pack_ms: 90,
            qa_summary: "ok".into(),
        }));
        let res_raw = res.encode_le().unwrap();
        assert!(res_raw.starts_with(RESULT_MAGIC));
        assert_eq!(RemoteRunResult::decode_le(&res_raw).unwrap(), res);

        let err = RemoteRunResult::Err(RemoteRunErr {
            error_code: "SCRIPT_ERROR".into(),
            message: "boom".into(),
            hint: "fix line 3".into(),
            stdout: "partial\n".into(),
        });
        assert_eq!(
            RemoteRunResult::decode_le(&err.encode_le().unwrap()).unwrap(),
            err
        );

        let req = RemoteRunChildReq::Run {
            bundle_path: "/tmp/in.brrb".into(),
            out_scene_path: "/tmp/out.scene".into(),
        };
        let frame = req.encode_frame().unwrap();
        let body = read_child_frame_sync(&mut &frame[..]).unwrap().unwrap();
        assert_eq!(RemoteRunChildReq::decode_body(&body).unwrap(), req);

        let resp = RemoteRunChildResp::Progress {
            stage: RemoteRunStage::Executing.code(),
            elapsed_ms: 3000,
        };
        let rframe = resp.encode_frame().unwrap();
        let rbody = read_child_frame_sync(&mut &rframe[..]).unwrap().unwrap();
        assert_eq!(RemoteRunChildResp::decode_body(&rbody).unwrap(), resp);
    }

    #[test]
    fn input_bundle_streams_verifies_and_rejects_traversal_and_corruption() {
        let dir = std::env::temp_dir().join(format!("ba-brrb-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("src")).unwrap();
        let script = dir.join("src/main.blood");
        let asset = dir.join("src/hero.blend");
        fs::write(&script, b"use baku;\n").unwrap();
        fs::write(&asset, vec![0x7f; 300_000]).unwrap();

        let spec = RemoteRunSpec {
            session_id: "s1".into(),
            entry_mode: EntryMode::Path,
            entry: "shots/main.blood".into(),
            ..Default::default()
        };
        let bundle = dir.join("in.brrb");
        assert!(
            write_input_bundle(&bundle, &spec, &[("../escape.blood".into(), script.clone())])
                .is_err()
        );
        let written = write_input_bundle(
            &bundle,
            &spec,
            &[
                ("shots/main.blood".into(), script.clone()),
                ("assets/hero.blend".into(), asset.clone()),
            ],
        )
        .unwrap();
        assert_eq!(fs::metadata(&bundle).unwrap().len(), written);
        assert_eq!(read_input_bundle_spec(&bundle).unwrap(), spec);

        let dst = dir.join("dst");
        let unpacked = unpack_input_bundle(&bundle, &dst).unwrap();
        assert_eq!(unpacked, spec);
        assert_eq!(fs::read(dst.join("shots/main.blood")).unwrap(), b"use baku;\n");
        assert_eq!(fs::read(dst.join("assets/hero.blend")).unwrap().len(), 300_000);

        // Flip the final byte and ensure BLAKE3 rejects it.
        let mut raw = fs::read(&bundle).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xff;
        fs::write(&bundle, &raw).unwrap();
        assert!(unpack_input_bundle(&bundle, &dir.join("bad")).is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}