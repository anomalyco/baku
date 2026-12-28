//! Packed, versioned, little-endian binary protocol (`BCB1`) for paired
//! LAN-peer cloud-broker discovery and render forwarding via Home.
//!
//! Zero JSON, zero secrets: [`ProviderSummary`] intentionally omits API key
//! values, `api_key_env` names, adapter origins/headers, and auth tokens.

use super::{
    Calibration, Device, Product, Recipe, RunSpec, Unit,
    ext::{ExtRequirement, ExtRunSpec, ExtSource, decode_provenance, encode_provenance},
};
use std::fmt;

/// Dedicated QUIC ALPN registered on Home's paired farm endpoint.
pub const ALPN: &[u8] = b"baku/cloud-broker/1";

/// Four-byte frame magic for the binary cloud-broker protocol.
pub const MAGIC: [u8; 4] = *b"BCB1";

/// Wire format version.
pub const VERSION: u8 = 1;

/// Fixed frame header size: `magic[4] | version[1] | tag[1] | body_len_le[4]`.
pub const HEADER_LEN: usize = 10;

/// QUIC application close codes for `baku/cloud-broker/1`.
pub const CLOSE_OK: u32 = 0;
pub const CLOSE_UNPAIRED: u32 = 2;
pub const CLOSE_REVOKED: u32 = 3;
pub const CLOSE_UNAVAILABLE: u32 = 4;

// Client -> Home frame tags.
pub const TAG_LIST_PROVIDERS: u8 = 1;
pub const TAG_SUBMIT_JOB: u8 = 2;
pub const TAG_CANCEL: u8 = 3;
pub const TAG_SUBMIT_REMOTE_RUN: u8 = 4;
pub const TAG_SUBMIT_REMOTE_JOB: u8 = 5;
pub const TAG_PULL_SCENE: u8 = 6;

// Home -> Client frame tags.
pub const TAG_UPLOAD_READY: u8 = 100;
pub const TAG_CATALOG: u8 = 101;
pub const TAG_ACCEPTED: u8 = 102;
pub const TAG_VERIFIED_FRAME: u8 = 103;
pub const TAG_DIAGNOSTIC: u8 = 104;
pub const TAG_COMPLETE: u8 = 105;
pub const TAG_ERROR: u8 = 106;
pub const TAG_PROGRESS: u8 = 107;
pub const TAG_REMOTE_RUN_DONE: u8 = 108;
pub const TAG_SCENE_CHUNK: u8 = 109;

/// Non-secret summary of one machine preset on a Home cloud provider.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PresetSummary {
    pub name: String,
    pub gpu: String,
    pub vram_gb: u32,
    pub disk_gb: u32,
    pub region: String,
    pub cloud: String,
    pub max_usd_per_hour_micro: u64,
    pub has_volume: bool,
}

/// Non-secret summary of a Home cloud provider's configured limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LimitsSummary {
    pub max_instances: u32,
    pub max_hourly_micro: u64,
    pub max_total_micro: u64,
    pub idle_shutdown_s: u64,
    pub max_lifetime_s: u64,
}

/// Non-secret projection of Home's single authoritative ledger for a provider.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BudgetSummary {
    pub active_pods: u32,
    pub retiring_pods: u32,
    pub active_hourly_micro: u64,
    pub spent_micro: u64,
    pub reserved_micro: u64,
    pub remaining_total_micro: u64,
    pub remaining_hourly_micro: u64,
}

/// Strictly non-secret summary of a cloud provider configured on Home.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProviderSummary {
    pub name: String,
    pub image: String,
    pub presets: Vec<PresetSummary>,
    pub limits: LimitsSummary,
    pub budget: BudgetSummary,
    /// Whether Home's broker currently holds the provider's local credential.
    /// Never exposes the credential value or environment variable name.
    pub ready: bool,
}

/// Non-secret catalog of cloud providers offered by a paired Home broker.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProviderCatalog {
    pub home_id: [u8; 32],
    pub providers: Vec<ProviderSummary>,
}

/// Cloud provider selection requested by a paired LAN peer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CloudSelection {
    pub provider: String,
    pub preset: String,
    pub count: u32,
    /// Optional per-run image override. When `None`, Home uses its current
    /// configured worker image so `ba farm provider set-image` propagates at once.
    pub image: Option<String>,
    pub keep_warm_s: Option<u64>,
    pub max_usd_micro: Option<u64>,
    pub cloud_only: bool,
    pub region: Option<String>,
    pub volume_id: Option<String>,
    pub volume_mount: Option<String>,
}

/// Metadata for one `BAEXTB01` extension bundle streamed after the scene body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedExtMeta {
    pub id: String,
    pub target: String,
    pub len: u64,
    pub sha256: [u8; 32],
}

/// Header for a forwarded cloud render job. After Home replies with
/// [`ResponseFrame::UploadReady`], the peer streams `scene_len` raw scene bytes
/// followed by each `ext_bundles[i].len` raw `BAEXTB01` bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubmitHeader {
    pub selection: CloudSelection,
    pub scene_label: Option<String>,
    pub spec: RunSpec,
    pub scene_len: u64,
    pub scene_sha256: [u8; 32],
    pub ext_bundles: Vec<PackedExtMeta>,
}

/// Sent by Home once pods are leased on its unified ledger and the run started.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AcceptedInfo {
    pub job_id: [u8; 16],
    pub image: String,
    pub pods: u32,
    pub reused_pods: u32,
}

/// Header for one verified output frame streamed from Home to the peer.
/// Immediately followed on the stream by `len` raw image bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifiedFrameMeta {
    pub unit: Unit,
    pub elapsed_ms: u64,
    pub done: u32,
    pub total: u32,
    pub len: u64,
    pub sha256: [u8; 32],
}

/// Lifecycle phase reported by a [`ProgressInfo`] liveness heartbeat.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ProgressPhase {
    /// LAN peer is hashing or uploading the scene/extension bundles to Home.
    Uploading = 1,
    /// Home is acquiring or warming cloud pods on its unified ledger.
    Provisioning = 2,
    /// Home is staging the uploaded scene into its blob store and starting the run.
    Staging = 3,
    /// Home is uploading the scene to cloud pods, swarming P2P chunks, or rendering.
    Running = 4,
    /// Home is settling, releasing, or keeping warm the cloud lease.
    Finishing = 5,
}

impl ProgressPhase {
    pub const fn code(self) -> u8 {
        self as u8
    }

    pub fn from_code(code: u8) -> Option<Self> {
        Some(match code {
            1 => Self::Uploading,
            2 => Self::Provisioning,
            3 => Self::Staging,
            4 => Self::Running,
            5 => Self::Finishing,
            _ => return None,
        })
    }
}

/// Periodic liveness and transfer/render progress heartbeat streamed across
/// `BCB1` so long-running cloud-forwarded uploads, pod boots, and renders keep
/// downstream idle watchdogs alive without any fixed wall-clock cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgressInfo {
    pub phase: ProgressPhase,
    pub uploaded_bytes: u64,
    pub peer_bytes: u64,
    pub done: u32,
    pub total: u32,
}

/// Final completion summary for a forwarded cloud render job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompleteInfo {
    pub mixed_device: Option<Device>,
    pub verified_frames: u32,
    pub diagnostics: Vec<String>,
}

/// Classified error kinds returned by Home's cloud broker or transport client.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BrokerErrorKind {
    Unauthorized = 1,
    Revoked = 2,
    Unavailable = 3,
    UnknownProvider = 4,
    UnknownPreset = 5,
    OverBudget = 6,
    InvalidRequest = 7,
    DiskFull = 8,
    Cancelled = 9,
    RenderFailed = 10,
    MissingExtension = 11,
}

impl BrokerErrorKind {
    pub const fn code(self) -> u8 {
        self as u8
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unauthorized => "unauthorized",
            Self::Revoked => "revoked",
            Self::Unavailable => "unavailable",
            Self::UnknownProvider => "unknown_provider",
            Self::UnknownPreset => "unknown_preset",
            Self::OverBudget => "over_budget",
            Self::InvalidRequest => "invalid_request",
            Self::DiskFull => "disk_full",
            Self::Cancelled => "cancelled",
            Self::RenderFailed => "render_failed",
            Self::MissingExtension => "missing_extension",
        }
    }

    pub fn from_code(code: u8) -> Option<Self> {
        Some(match code {
            1 => Self::Unauthorized,
            2 => Self::Revoked,
            3 => Self::Unavailable,
            4 => Self::UnknownProvider,
            5 => Self::UnknownPreset,
            6 => Self::OverBudget,
            7 => Self::InvalidRequest,
            8 => Self::DiskFull,
            9 => Self::Cancelled,
            10 => Self::RenderFailed,
            11 => Self::MissingExtension,
            _ => return None,
        })
    }
}

/// Actionable, unredacted error returned across the cloud-broker boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BrokerError {
    pub kind: BrokerErrorKind,
    pub message: String,
}

impl BrokerError {
    pub fn new(kind: BrokerErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
}

impl fmt::Display for BrokerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind.as_str(), self.message)
    }
}

impl std::error::Error for BrokerError {}

/// Header for a forwarded in-DC remote `ba run` (`TAG_SUBMIT_REMOTE_RUN`).
/// Followed by `bundle_len` raw `BRRB0001` bytes and any `ext_bundles`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubmitRemoteRunHeader {
    pub selection: CloudSelection,
    pub session: String,
    pub bundle_len: u64,
    pub bundle_sha256: [u8; 32],
    pub ext_bundles: Vec<PackedExtMeta>,
}

/// Header for a forwarded render against a pinned in-DC `BRSP0001` manifest
/// (`TAG_SUBMIT_REMOTE_JOB`). Zero scene bytes follow this frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubmitRemoteJobHeader {
    pub selection: CloudSelection,
    pub scene_label: Option<String>,
    pub spec: RunSpec,
    pub pin_bytes: Vec<u8>,
}

/// Header for a forwarded explicit `--pull-scene` (`TAG_PULL_SCENE`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PullSceneHeader {
    pub selection: CloudSelection,
    pub session: String,
    pub pin_bytes: Vec<u8>,
}

/// Client -> Home `BCB1` control frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RequestFrame {
    ListProviders,
    SubmitJob(Box<SubmitHeader>),
    Cancel,
    SubmitRemoteRun(Box<SubmitRemoteRunHeader>),
    SubmitRemoteJob(Box<SubmitRemoteJobHeader>),
    PullScene(Box<PullSceneHeader>),
}

/// Home -> Client `BCB1` control frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResponseFrame {
    UploadReady,
    Catalog(ProviderCatalog),
    Accepted(AcceptedInfo),
    VerifiedFrame(VerifiedFrameMeta),
    Diagnostic(String),
    Progress(ProgressInfo),
    Complete(CompleteInfo),
    Error(BrokerError),
    /// Followed by `len` raw `BRRR0001` bytes with matching `sha256`.
    RemoteRunDone { len: u64, sha256: [u8; 32] },
    /// Followed by `len` raw pulled-scene bytes (0 marks end-of-stream).
    SceneChunk { len: u32 },
}

/// Format micro-USD as an exact decimal string with 6 fractional digits.
pub fn format_usd_micro(micro: u64) -> String {
    format!("{}.{:06}", micro / 1_000_000, micro % 1_000_000)
}

/// Decode a 10-byte `BCB1` frame header into `(tag, body_len)`.
pub fn decode_header(raw: &[u8; HEADER_LEN]) -> Result<(u8, u32), String> {
    if raw[..4] != MAGIC {
        return Err("invalid BCB1 frame magic".to_owned());
    }
    if raw[4] != VERSION {
        return Err(format!("unsupported BCB1 version {}", raw[4]));
    }
    let tag = raw[5];
    let len = u32::from_le_bytes([raw[6], raw[7], raw[8], raw[9]]);
    Ok((tag, len))
}

fn wrap_frame(tag: u8, body: &[u8]) -> Result<Vec<u8>, String> {
    let len = u32::try_from(body.len()).map_err(|_| "BCB1 frame body exceeds u32".to_owned())?;
    let mut out = Vec::with_capacity(HEADER_LEN + body.len());
    out.extend_from_slice(&MAGIC);
    out.push(VERSION);
    out.push(tag);
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(body);
    Ok(out)
}

struct Writer(Vec<u8>);

impl Writer {
    fn new() -> Self {
        Self(Vec::new())
    }
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn bool(&mut self, v: bool) {
        self.0.push(u8::from(v));
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn i32(&mut self, v: i32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn raw(&mut self, v: &[u8]) {
        self.0.extend_from_slice(v);
    }
    fn bytes(&mut self, v: &[u8]) -> Result<(), String> {
        let len = u32::try_from(v.len()).map_err(|_| "BCB1 byte slice exceeds u32".to_owned())?;
        self.u32(len);
        self.0.extend_from_slice(v);
        Ok(())
    }
    fn str(&mut self, v: &str) -> Result<(), String> {
        self.bytes(v.as_bytes())
    }
    fn opt_str(&mut self, v: Option<&str>) -> Result<(), String> {
        match v {
            Some(s) => {
                self.u8(1);
                self.str(s)
            }
            None => {
                self.u8(0);
                Ok(())
            }
        }
    }
    fn opt_u64(&mut self, v: Option<u64>) {
        match v {
            Some(n) => {
                self.u8(1);
                self.u64(n);
            }
            None => self.u8(0),
        }
    }
    fn len(&mut self, n: usize) -> Result<(), String> {
        let len = u32::try_from(n).map_err(|_| "BCB1 list length exceeds u32".to_owned())?;
        self.u32(len);
        Ok(())
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "BCB1 offset overflow".to_owned())?;
        if end > self.buf.len() {
            return Err("truncated BCB1 payload".to_owned());
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn bool(&mut self) -> Result<bool, String> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            v => Err(format!("invalid BCB1 bool {v}")),
        }
    }
    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn i32(&mut self) -> Result<i32, String> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn array<const N: usize>(&mut self) -> Result<[u8; N], String> {
        let mut out = [0u8; N];
        out.copy_from_slice(self.take(N)?);
        Ok(out)
    }
    fn bytes(&mut self) -> Result<&'a [u8], String> {
        let n = usize::try_from(self.u32()?).map_err(|_| "BCB1 length overflow".to_owned())?;
        self.take(n)
    }
    fn str(&mut self) -> Result<String, String> {
        let b = self.bytes()?;
        std::str::from_utf8(b)
            .map(str::to_owned)
            .map_err(|_| "invalid UTF-8 in BCB1 string".to_owned())
    }
    fn opt_str(&mut self) -> Result<Option<String>, String> {
        if self.bool()? {
            Ok(Some(self.str()?))
        } else {
            Ok(None)
        }
    }
    fn opt_u64(&mut self) -> Result<Option<u64>, String> {
        if self.bool()? {
            Ok(Some(self.u64()?))
        } else {
            Ok(None)
        }
    }
    /// Read a list count and verify at least `min_elem_bytes` per element
    /// remain in the buffer before allocating (prevents bogus-count OOM without
    /// imposing any artificial element cap).
    fn count(&mut self, min_elem_bytes: usize) -> Result<usize, String> {
        let n = usize::try_from(self.u32()?).map_err(|_| "BCB1 count overflow".to_owned())?;
        let needed = n
            .checked_mul(min_elem_bytes)
            .ok_or_else(|| "BCB1 list size overflow".to_owned())?;
        if needed > self.remaining() {
            return Err("truncated BCB1 list".to_owned());
        }
        Ok(n)
    }
    fn finish(self) -> Result<(), String> {
        if self.pos != self.buf.len() {
            return Err("trailing bytes in BCB1 payload".to_owned());
        }
        Ok(())
    }
}

fn encode_device(d: Device) -> u8 {
    match d {
        Device::Cpu => 0,
        Device::Optix => 1,
        Device::Cuda => 2,
        Device::Hip => 3,
        Device::Oneapi => 4,
        Device::Metal => 5,
    }
}

fn decode_device(v: u8) -> Result<Device, String> {
    match v {
        0 => Ok(Device::Cpu),
        1 => Ok(Device::Optix),
        2 => Ok(Device::Cuda),
        3 => Ok(Device::Hip),
        4 => Ok(Device::Oneapi),
        5 => Ok(Device::Metal),
        _ => Err(format!("invalid BCB1 device code {v}")),
    }
}

fn encode_product(p: Product) -> u8 {
    match p {
        Product::Sequence => 0,
        Product::Tile => 1,
    }
}

fn decode_product(v: u8) -> Result<Product, String> {
    match v {
        0 => Ok(Product::Sequence),
        1 => Ok(Product::Tile),
        _ => Err(format!("invalid BCB1 product code {v}")),
    }
}

fn encode_calibration(c: Calibration) -> u8 {
    match c {
        Calibration::Default => 0,
        Calibration::Strict => 1,
        Calibration::Off => 2,
    }
}

fn decode_calibration(v: u8) -> Result<Calibration, String> {
    match v {
        0 => Ok(Calibration::Default),
        1 => Ok(Calibration::Strict),
        2 => Ok(Calibration::Off),
        _ => Err(format!("invalid BCB1 calibration code {v}")),
    }
}

impl ProviderCatalog {
    pub fn encode_le(&self) -> Result<Vec<u8>, String> {
        let mut w = Writer::new();
        w.raw(&self.home_id);
        w.len(self.providers.len())?;
        for p in &self.providers {
            w.str(&p.name)?;
            w.str(&p.image)?;
            w.bool(p.ready);
            w.len(p.presets.len())?;
            for pr in &p.presets {
                w.str(&pr.name)?;
                w.str(&pr.gpu)?;
                w.u32(pr.vram_gb);
                w.u32(pr.disk_gb);
                w.str(&pr.region)?;
                w.str(&pr.cloud)?;
                w.u64(pr.max_usd_per_hour_micro);
                w.bool(pr.has_volume);
            }
            w.u32(p.limits.max_instances);
            w.u64(p.limits.max_hourly_micro);
            w.u64(p.limits.max_total_micro);
            w.u64(p.limits.idle_shutdown_s);
            w.u64(p.limits.max_lifetime_s);
            w.u32(p.budget.active_pods);
            w.u32(p.budget.retiring_pods);
            w.u64(p.budget.active_hourly_micro);
            w.u64(p.budget.spent_micro);
            w.u64(p.budget.reserved_micro);
            w.u64(p.budget.remaining_total_micro);
            w.u64(p.budget.remaining_hourly_micro);
        }
        Ok(w.0)
    }

    pub fn decode_le(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader::new(bytes);
        let home_id = r.array::<32>()?;
        // Each provider has at least 2 str lens + ready + preset count + limits(36) + budget(48) = 97 bytes.
        let count = r.count(97)?;
        let mut providers = Vec::with_capacity(count);
        for _ in 0..count {
            let name = r.str()?;
            let image = r.str()?;
            let ready = r.bool()?;
            // Each preset has at least 4 str lens + 2 u32 + u64 + bool = 33 bytes.
            let pcount = r.count(33)?;
            let mut presets = Vec::with_capacity(pcount);
            for _ in 0..pcount {
                presets.push(PresetSummary {
                    name: r.str()?,
                    gpu: r.str()?,
                    vram_gb: r.u32()?,
                    disk_gb: r.u32()?,
                    region: r.str()?,
                    cloud: r.str()?,
                    max_usd_per_hour_micro: r.u64()?,
                    has_volume: r.bool()?,
                });
            }
            let limits = LimitsSummary {
                max_instances: r.u32()?,
                max_hourly_micro: r.u64()?,
                max_total_micro: r.u64()?,
                idle_shutdown_s: r.u64()?,
                max_lifetime_s: r.u64()?,
            };
            let budget = BudgetSummary {
                active_pods: r.u32()?,
                retiring_pods: r.u32()?,
                active_hourly_micro: r.u64()?,
                spent_micro: r.u64()?,
                reserved_micro: r.u64()?,
                remaining_total_micro: r.u64()?,
                remaining_hourly_micro: r.u64()?,
            };
            providers.push(ProviderSummary {
                name,
                image,
                presets,
                limits,
                budget,
                ready,
            });
        }
        r.finish()?;
        Ok(Self { home_id, providers })
    }
}

impl CloudSelection {
    fn write_to(&self, w: &mut Writer) -> Result<(), String> {
        w.str(&self.provider)?;
        w.str(&self.preset)?;
        w.u32(self.count);
        w.opt_str(self.image.as_deref())?;
        w.opt_u64(self.keep_warm_s);
        w.opt_u64(self.max_usd_micro);
        w.bool(self.cloud_only);
        w.opt_str(self.region.as_deref())?;
        w.opt_str(self.volume_id.as_deref())?;
        w.opt_str(self.volume_mount.as_deref())?;
        Ok(())
    }

    fn read_from(r: &mut Reader<'_>) -> Result<Self, String> {
        Ok(Self {
            provider: r.str()?,
            preset: r.str()?,
            count: r.u32()?,
            image: r.opt_str()?,
            keep_warm_s: r.opt_u64()?,
            max_usd_micro: r.opt_u64()?,
            cloud_only: r.bool()?,
            region: r.opt_str()?,
            volume_id: r.opt_str()?,
            volume_mount: r.opt_str()?,
        })
    }

    /// Encode with a `BCB1` header for local IPC (e.g. `ba-daemon --farm-admin`).
    pub fn encode_le(&self) -> Result<Vec<u8>, String> {
        let mut w = Writer::new();
        self.write_to(&mut w)?;
        wrap_frame(TAG_SUBMIT_JOB, &w.0)
    }

    /// Decode a `BCB1`-framed [`CloudSelection`].
    pub fn decode_le(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < HEADER_LEN {
            return Err("truncated BCB1 selection header".to_owned());
        }
        let mut hdr = [0u8; HEADER_LEN];
        hdr.copy_from_slice(&bytes[..HEADER_LEN]);
        let (tag, len) = decode_header(&hdr)?;
        if tag != TAG_SUBMIT_JOB {
            return Err(format!("unexpected BCB1 selection tag {tag}"));
        }
        let body = &bytes[HEADER_LEN..];
        if body.len() != usize::try_from(len).map_err(|_| "BCB1 length overflow".to_owned())? {
            return Err("BCB1 selection length mismatch".to_owned());
        }
        let mut r = Reader::new(body);
        let sel = Self::read_from(&mut r)?;
        r.finish()?;
        Ok(sel)
    }
}

fn write_ext_spec(w: &mut Writer, ext: &ExtRunSpec) -> Result<(), String> {
    w.bool(ext.bake_actors);
    w.len(ext.required.len())?;
    for req in &ext.required {
        w.str(&req.id)?;
        w.len(req.eval_ids.len())?;
        for eid in &req.eval_ids {
            w.str(eid)?;
        }
        match &req.provenance {
            Some(p) => {
                w.u8(1);
                let encoded = encode_provenance(std::slice::from_ref(p));
                w.bytes(&encoded)?;
            }
            None => w.u8(0),
        }
    }
    w.len(ext.sources.len())?;
    for src in &ext.sources {
        w.str(&src.id)?;
        w.str(&src.source)?;
        w.opt_str(src.target.as_deref())?;
    }
    Ok(())
}

fn read_ext_spec(r: &mut Reader<'_>) -> Result<ExtRunSpec, String> {
    let bake_actors = r.bool()?;
    let req_count = r.count(9)?;
    let mut required = Vec::with_capacity(req_count);
    for _ in 0..req_count {
        let id = r.str()?;
        let eval_count = r.count(4)?;
        let mut eval_ids = Vec::with_capacity(eval_count);
        for _ in 0..eval_count {
            eval_ids.push(r.str()?);
        }
        let provenance = if r.bool()? {
            let raw = r.bytes()?;
            let mut list = decode_provenance(raw)?;
            if list.len() != 1 {
                return Err("expected single provenance entry in BCB1".to_owned());
            }
            Some(list.remove(0))
        } else {
            None
        };
        required.push(ExtRequirement {
            id,
            eval_ids,
            provenance,
        });
    }
    let src_count = r.count(9)?;
    let mut sources = Vec::with_capacity(src_count);
    for _ in 0..src_count {
        sources.push(ExtSource {
            id: r.str()?,
            source: r.str()?,
            target: r.opt_str()?,
        });
    }
    Ok(ExtRunSpec {
        required,
        sources,
        bake_actors,
    })
}

fn write_run_spec(w: &mut Writer, spec: &RunSpec) -> Result<(), String> {
    w.opt_str(spec.worker.as_deref())?;
    w.u8(encode_calibration(spec.calibration));
    w.str(&spec.session)?;
    w.opt_str(spec.job.as_deref())?;
    w.u8(encode_product(spec.recipe.product));
    w.u8(encode_device(spec.recipe.device));
    w.u32(spec.recipe.width);
    w.u32(spec.recipe.height);
    w.u32(spec.recipe.percentage);
    w.u32(spec.recipe.samples);
    w.len(spec.frames.len())?;
    for &frame in &spec.frames {
        w.i32(frame);
    }
    w.u32(spec.chunk_size);
    write_ext_spec(w, &spec.extensions)?;
    Ok(())
}

fn read_run_spec(r: &mut Reader<'_>) -> Result<RunSpec, String> {
    let worker = r.opt_str()?;
    let calibration = decode_calibration(r.u8()?)?;
    let session = r.str()?;
    let job = r.opt_str()?;
    let recipe = Recipe {
        product: decode_product(r.u8()?)?,
        device: decode_device(r.u8()?)?,
        width: r.u32()?,
        height: r.u32()?,
        percentage: r.u32()?,
        samples: r.u32()?,
    };
    let fcount = r.count(4)?;
    let mut frames = Vec::with_capacity(fcount);
    for _ in 0..fcount {
        frames.push(r.i32()?);
    }
    let chunk_size = r.u32()?;
    let extensions = read_ext_spec(r)?;
    Ok(RunSpec {
        worker,
        calibration,
        session,
        job,
        recipe,
        frames,
        chunk_size,
        extensions,
    })
}

/// Encode a [RunSpec] as packed little-endian binary (shared with `BFI1` IPC).
pub fn encode_run_spec_le(spec: &RunSpec) -> Result<Vec<u8>, String> {
    let mut w = Writer::new();
    write_run_spec(&mut w, spec)?;
    Ok(w.0)
}

/// Decode a [RunSpec] from packed little-endian binary.
pub fn decode_run_spec_le(bytes: &[u8]) -> Result<RunSpec, String> {
    let mut r = Reader::new(bytes);
    let spec = read_run_spec(&mut r)?;
    r.finish()?;
    Ok(spec)
}

impl RequestFrame {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        match self {
            Self::ListProviders => wrap_frame(TAG_LIST_PROVIDERS, &[]),
            Self::Cancel => wrap_frame(TAG_CANCEL, &[]),
            Self::SubmitJob(h) => {
                let mut w = Writer::new();
                h.selection.write_to(&mut w)?;
                w.opt_str(h.scene_label.as_deref())?;
                write_run_spec(&mut w, &h.spec)?;
                w.u64(h.scene_len);
                w.raw(&h.scene_sha256);
                w.len(h.ext_bundles.len())?;
                for b in &h.ext_bundles {
                    w.str(&b.id)?;
                    w.str(&b.target)?;
                    w.u64(b.len);
                    w.raw(&b.sha256);
                }
                wrap_frame(TAG_SUBMIT_JOB, &w.0)
            }
            Self::SubmitRemoteRun(h) => {
                let mut w = Writer::new();
                h.selection.write_to(&mut w)?;
                w.str(&h.session)?;
                w.u64(h.bundle_len);
                w.raw(&h.bundle_sha256);
                w.len(h.ext_bundles.len())?;
                for b in &h.ext_bundles {
                    w.str(&b.id)?;
                    w.str(&b.target)?;
                    w.u64(b.len);
                    w.raw(&b.sha256);
                }
                wrap_frame(TAG_SUBMIT_REMOTE_RUN, &w.0)
            }
            Self::SubmitRemoteJob(h) => {
                let mut w = Writer::new();
                h.selection.write_to(&mut w)?;
                w.opt_str(h.scene_label.as_deref())?;
                write_run_spec(&mut w, &h.spec)?;
                w.bytes(&h.pin_bytes)?;
                wrap_frame(TAG_SUBMIT_REMOTE_JOB, &w.0)
            }
            Self::PullScene(h) => {
                let mut w = Writer::new();
                h.selection.write_to(&mut w)?;
                w.str(&h.session)?;
                w.bytes(&h.pin_bytes)?;
                wrap_frame(TAG_PULL_SCENE, &w.0)
            }
        }
    }

    pub fn decode_body(tag: u8, body: &[u8]) -> Result<Self, String> {
        match tag {
            TAG_LIST_PROVIDERS => {
                if !body.is_empty() {
                    return Err("trailing bytes in ListProviders".to_owned());
                }
                Ok(Self::ListProviders)
            }
            TAG_CANCEL => {
                if !body.is_empty() {
                    return Err("trailing bytes in Cancel".to_owned());
                }
                Ok(Self::Cancel)
            }
            TAG_SUBMIT_JOB => {
                let mut r = Reader::new(body);
                let selection = CloudSelection::read_from(&mut r)?;
                let scene_label = r.opt_str()?;
                let spec = read_run_spec(&mut r)?;
                let scene_len = r.u64()?;
                let scene_sha256 = r.array::<32>()?;
                let ecount = r.count(48)?;
                let mut ext_bundles = Vec::with_capacity(ecount);
                for _ in 0..ecount {
                    ext_bundles.push(PackedExtMeta {
                        id: r.str()?,
                        target: r.str()?,
                        len: r.u64()?,
                        sha256: r.array::<32>()?,
                    });
                }
                r.finish()?;
                Ok(Self::SubmitJob(Box::new(SubmitHeader {
                    selection,
                    scene_label,
                    spec,
                    scene_len,
                    scene_sha256,
                    ext_bundles,
                })))
            }
            TAG_SUBMIT_REMOTE_RUN => {
                let mut r = Reader::new(body);
                let selection = CloudSelection::read_from(&mut r)?;
                let session = r.str()?;
                let bundle_len = r.u64()?;
                let bundle_sha256 = r.array::<32>()?;
                let ecount = r.count(48)?;
                let mut ext_bundles = Vec::with_capacity(ecount);
                for _ in 0..ecount {
                    ext_bundles.push(PackedExtMeta {
                        id: r.str()?,
                        target: r.str()?,
                        len: r.u64()?,
                        sha256: r.array::<32>()?,
                    });
                }
                r.finish()?;
                Ok(Self::SubmitRemoteRun(Box::new(SubmitRemoteRunHeader {
                    selection,
                    session,
                    bundle_len,
                    bundle_sha256,
                    ext_bundles,
                })))
            }
            TAG_SUBMIT_REMOTE_JOB => {
                let mut r = Reader::new(body);
                let selection = CloudSelection::read_from(&mut r)?;
                let scene_label = r.opt_str()?;
                let spec = read_run_spec(&mut r)?;
                let pin_bytes = r.bytes()?.to_vec();
                r.finish()?;
                Ok(Self::SubmitRemoteJob(Box::new(SubmitRemoteJobHeader {
                    selection,
                    scene_label,
                    spec,
                    pin_bytes,
                })))
            }
            TAG_PULL_SCENE => {
                let mut r = Reader::new(body);
                let selection = CloudSelection::read_from(&mut r)?;
                let session = r.str()?;
                let pin_bytes = r.bytes()?.to_vec();
                r.finish()?;
                Ok(Self::PullScene(Box::new(PullSceneHeader {
                    selection,
                    session,
                    pin_bytes,
                })))
            }
            _ => Err(format!("unknown BCB1 request tag {tag}")),
        }
    }
}

impl ResponseFrame {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        match self {
            Self::UploadReady => wrap_frame(TAG_UPLOAD_READY, &[]),
            Self::Catalog(cat) => wrap_frame(TAG_CATALOG, &cat.encode_le()?),
            Self::Accepted(info) => {
                let mut w = Writer::new();
                w.raw(&info.job_id);
                w.str(&info.image)?;
                w.u32(info.pods);
                w.u32(info.reused_pods);
                wrap_frame(TAG_ACCEPTED, &w.0)
            }
            Self::VerifiedFrame(meta) => {
                let mut w = Writer::new();
                w.u32(meta.unit.ordinal);
                w.i32(meta.unit.frame);
                w.u32(meta.unit.recipe_index);
                w.u64(meta.elapsed_ms);
                w.u32(meta.done);
                w.u32(meta.total);
                w.u64(meta.len);
                w.raw(&meta.sha256);
                wrap_frame(TAG_VERIFIED_FRAME, &w.0)
            }
            Self::Diagnostic(msg) => {
                let mut w = Writer::new();
                w.str(msg)?;
                wrap_frame(TAG_DIAGNOSTIC, &w.0)
            }
            Self::Progress(info) => {
                let mut w = Writer::new();
                w.u8(info.phase.code());
                w.u64(info.uploaded_bytes);
                w.u64(info.peer_bytes);
                w.u32(info.done);
                w.u32(info.total);
                wrap_frame(TAG_PROGRESS, &w.0)
            }
            Self::Complete(info) => {
                let mut w = Writer::new();
                match info.mixed_device {
                    Some(d) => {
                        w.u8(1);
                        w.u8(encode_device(d));
                    }
                    None => w.u8(0),
                }
                w.u32(info.verified_frames);
                w.len(info.diagnostics.len())?;
                for d in &info.diagnostics {
                    w.str(d)?;
                }
                wrap_frame(TAG_COMPLETE, &w.0)
            }
            Self::Error(err) => {
                let mut w = Writer::new();
                w.u8(err.kind.code());
                w.str(&err.message)?;
                wrap_frame(TAG_ERROR, &w.0)
            }
            Self::RemoteRunDone { len, sha256 } => {
                let mut w = Writer::new();
                w.u64(*len);
                w.raw(sha256);
                wrap_frame(TAG_REMOTE_RUN_DONE, &w.0)
            }
            Self::SceneChunk { len } => {
                let mut w = Writer::new();
                w.u32(*len);
                wrap_frame(TAG_SCENE_CHUNK, &w.0)
            }
        }
    }

    pub fn decode_body(tag: u8, body: &[u8]) -> Result<Self, String> {
        match tag {
            TAG_UPLOAD_READY => {
                if !body.is_empty() {
                    return Err("trailing bytes in UploadReady".to_owned());
                }
                Ok(Self::UploadReady)
            }
            TAG_CATALOG => Ok(Self::Catalog(ProviderCatalog::decode_le(body)?)),
            TAG_ACCEPTED => {
                let mut r = Reader::new(body);
                let info = AcceptedInfo {
                    job_id: r.array::<16>()?,
                    image: r.str()?,
                    pods: r.u32()?,
                    reused_pods: r.u32()?,
                };
                r.finish()?;
                Ok(Self::Accepted(info))
            }
            TAG_VERIFIED_FRAME => {
                let mut r = Reader::new(body);
                let meta = VerifiedFrameMeta {
                    unit: Unit {
                        ordinal: r.u32()?,
                        frame: r.i32()?,
                        recipe_index: r.u32()?,
                    },
                    elapsed_ms: r.u64()?,
                    done: r.u32()?,
                    total: r.u32()?,
                    len: r.u64()?,
                    sha256: r.array::<32>()?,
                };
                r.finish()?;
                Ok(Self::VerifiedFrame(meta))
            }
            TAG_DIAGNOSTIC => {
                let mut r = Reader::new(body);
                let msg = r.str()?;
                r.finish()?;
                Ok(Self::Diagnostic(msg))
            }
            TAG_PROGRESS => {
                let mut r = Reader::new(body);
                let code = r.u8()?;
                let phase = ProgressPhase::from_code(code)
                    .ok_or_else(|| format!("unknown BCB1 progress phase {code}"))?;
                let info = ProgressInfo {
                    phase,
                    uploaded_bytes: r.u64()?,
                    peer_bytes: r.u64()?,
                    done: r.u32()?,
                    total: r.u32()?,
                };
                r.finish()?;
                Ok(Self::Progress(info))
            }
            TAG_COMPLETE => {
                let mut r = Reader::new(body);
                let mixed_device = if r.bool()? {
                    Some(decode_device(r.u8()?)?)
                } else {
                    None
                };
                let verified_frames = r.u32()?;
                let dcount = r.count(4)?;
                let mut diagnostics = Vec::with_capacity(dcount);
                for _ in 0..dcount {
                    diagnostics.push(r.str()?);
                }
                r.finish()?;
                Ok(Self::Complete(CompleteInfo {
                    mixed_device,
                    verified_frames,
                    diagnostics,
                }))
            }
            TAG_ERROR => {
                let mut r = Reader::new(body);
                let code = r.u8()?;
                let kind = BrokerErrorKind::from_code(code)
                    .ok_or_else(|| format!("unknown BCB1 error kind {code}"))?;
                let message = r.str()?;
                r.finish()?;
                Ok(Self::Error(BrokerError { kind, message }))
            }
            TAG_REMOTE_RUN_DONE => {
                let mut r = Reader::new(body);
                let len = r.u64()?;
                let sha256 = r.array::<32>()?;
                r.finish()?;
                Ok(Self::RemoteRunDone { len, sha256 })
            }
            TAG_SCENE_CHUNK => {
                let mut r = Reader::new(body);
                let len = r.u32()?;
                r.finish()?;
                Ok(Self::SceneChunk { len })
            }
            _ => Err(format!("unknown BCB1 response tag {tag}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_and_selection_roundtrip() {
        let cat = ProviderCatalog {
            home_id: [0xab; 32],
            providers: vec![ProviderSummary {
                name: "studio".into(),
                image: "ghcr.io/anomalyco/baku-worker:v1".into(),
                ready: true,
                presets: vec![PresetSummary {
                    name: "rtx4090".into(),
                    gpu: "NVIDIA GeForce RTX 4090".into(),
                    vram_gb: 24,
                    disk_gb: 50,
                    region: "US-TX-3".into(),
                    cloud: "SECURE".into(),
                    max_usd_per_hour_micro: 690_000,
                    has_volume: true,
                }],
                limits: LimitsSummary {
                    max_instances: 4,
                    max_hourly_micro: 5_000_000,
                    max_total_micro: 25_000_000,
                    idle_shutdown_s: 600,
                    max_lifetime_s: 3600,
                },
                budget: BudgetSummary {
                    active_pods: 1,
                    retiring_pods: 0,
                    active_hourly_micro: 690_000,
                    spent_micro: 1_200_000,
                    reserved_micro: 713_000,
                    remaining_total_micro: 23_087_000,
                    remaining_hourly_micro: 4_310_000,
                },
            }],
        };
        let frame = ResponseFrame::Catalog(cat.clone()).encode().unwrap();
        assert_eq!(&frame[..4], b"BCB1");
        let mut hdr = [0u8; HEADER_LEN];
        hdr.copy_from_slice(&frame[..HEADER_LEN]);
        let (tag, len) = decode_header(&hdr).unwrap();
        assert_eq!(len as usize, frame.len() - HEADER_LEN);
        assert_eq!(
            ResponseFrame::decode_body(tag, &frame[HEADER_LEN..]).unwrap(),
            ResponseFrame::Catalog(cat)
        );

        let sel = CloudSelection {
            provider: "studio".into(),
            preset: "rtx4090".into(),
            count: 2,
            image: None,
            keep_warm_s: Some(300),
            max_usd_micro: Some(5_000_000),
            cloud_only: true,
            region: Some("EU-RO-1".into()),
            volume_id: None,
            volume_mount: None,
        };
        let raw = sel.encode_le().unwrap();
        assert_eq!(CloudSelection::decode_le(&raw).unwrap(), sel);
        assert!(CloudSelection::decode_le(&raw[..raw.len() - 1]).is_err());

        for phase in [
            ProgressPhase::Uploading,
            ProgressPhase::Provisioning,
            ProgressPhase::Staging,
            ProgressPhase::Running,
            ProgressPhase::Finishing,
        ] {
            let info = ProgressInfo {
                phase,
                uploaded_bytes: 554_000_000,
                peer_bytes: 12_345_678,
                done: 3,
                total: 24,
            };
            let pframe = ResponseFrame::Progress(info).encode().unwrap();
            let mut phdr = [0u8; HEADER_LEN];
            phdr.copy_from_slice(&pframe[..HEADER_LEN]);
            let (ptag, plen) = decode_header(&phdr).unwrap();
            assert_eq!(ptag, TAG_PROGRESS);
            assert_eq!(plen, 25);
            let pbody = &pframe[HEADER_LEN..];
            assert_eq!(
                ResponseFrame::decode_body(ptag, pbody).unwrap(),
                ResponseFrame::Progress(info)
            );
            assert!(ResponseFrame::decode_body(ptag, &pbody[..pbody.len() - 1]).is_err());
            let mut trailing = pbody.to_vec();
            trailing.push(0);
            assert!(ResponseFrame::decode_body(ptag, &trailing).is_err());
            let mut bad_phase = pbody.to_vec();
            bad_phase[0] = 99;
            assert!(ResponseFrame::decode_body(ptag, &bad_phase).is_err());
        }
    }
}
