//! Wire v1: control framing and typed bodies for the paired render broker.
//!
//! One ALPN (`ALPN`) carries one ordered control stream, credited uni transfers,
//! and optionally negotiated BKU1 streams (see link).
//! Every frame is `u32be len | u8 version | u8 tag | u64be epoch | u64be seq |
//! body`, where `len` counts version through body and is bounded to
//! `1..=MAX_CONTROL_FRAME`. Bodies are canonical postcard:
//!
//! * integers are LEB128 varints, signed integers zigzag first;
//! * `Id` is 16 raw bytes and `Hash` is 32 raw bytes, without a length prefix;
//! * `Option` is one byte `0`/`1`, enum variants are their index as a varint;
//! * lists are a varint length followed by their elements, in fixed field
//!   order, with no trailing bytes.
//!
//! Decoding is strict: overlong varints, unknown tags, versions or enum codes,
//! truncated or oversized lists and trailing bytes are protocol errors. A peer
//! that triggers one is reset, never downgraded. Epoch zero exists only on the
//! initial `Pair`/`Resume` request; the reply assigns a fresh nonzero epoch,
//! which a [`Reader`] adopts from `Paired`/`Welcome` at sequence one.
pub use crate::diagnostic::RenderChildDiagnostic;
use crate::{Device, Hash, Id, Unit};
use anyhow::{Context, Result, anyhow, bail, ensure};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

/// Opt-in swarm extension of render v1: per-leaf verified peer receipts,
/// cache gauges, relay bulk authorization and per-leaf failure reports.
/// Single-source endpoints negotiate [`ALPN`] instead.
pub const METERED_ALPN: &[u8] = b"baku/render+swarm/3";
pub(crate) fn metered(alpn: &[u8]) -> bool {
    alpn == METERED_ALPN
}

/// Whether bulk stream bodies on `alpn` carry the 1-byte raw/zstd codec prefix.
/// Legacy `ALPN` (`baku/render/1`) keeps exact unprefixed raw bodies.
pub(crate) fn compressed_bulk(alpn: &[u8]) -> bool {
    alpn == METERED_ALPN || alpn == BSG1_ALPN
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeedFailure {
    Grant,
    Revoked,
    Unreachable,
    Quarantined,
    Timeout,
    Verification,
    Transfer,
    NotFound,
    Unauthorized,
    RelayBudget,
}
impl SeedFailure {
    const ALL: [Self; 10] = [
        Self::Grant,
        Self::Revoked,
        Self::Unreachable,
        Self::Quarantined,
        Self::Timeout,
        Self::Verification,
        Self::Transfer,
        Self::NotFound,
        Self::Unauthorized,
        Self::RelayBudget,
    ];
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Grant => "grant_rejected",
            Self::Revoked => "revoked_or_expired",
            Self::Unreachable => "dial_failed",
            Self::Quarantined => "peer_quarantined",
            Self::Timeout => "peer_timeout",
            Self::Verification => "invalid_proof",
            Self::Transfer => "transfer_failed",
            Self::NotFound => "not_found",
            Self::Unauthorized => "unauthorized",
            Self::RelayBudget => "relay_budget",
        }
    }
}

pub const MAX_GRANT: usize = 40 << 10;

/// Opt-in BSG1 extension of render v1. Only a connection that negotiated this
/// ALPN may carry [`Message::Bsg1Caps`]; legacy ALPNs keep their exact frames.
pub const BSG1_ALPN: &[u8] = b"baku/render+bsg1/1";

/// Base ALPN for farm v1. A major version change means a new ALPN.
pub const ALPN: &[u8] = b"baku/render/1";

/// Local scheduling policy. These discriminants are not peer-supplied tags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StreamClass {
    Control,
    Interactive,
    Output,
    Bulk,
}

impl StreamClass {
    pub const fn priority(self) -> i32 {
        match self {
            Self::Control => 100,
            Self::Interactive => 80,
            Self::Output => 40,
            Self::Bulk => 10,
        }
    }

    pub const fn limit(self) -> usize {
        match self {
            Self::Control => 1,
            Self::Interactive => 8,
            Self::Output | Self::Bulk => 4,
        }
    }

    pub fn apply(self, stream: &iroh::endpoint::SendStream) -> Result<()> {
        stream.set_priority(self.priority())?;
        Ok(())
    }
}

/// Wire version carried in every control frame and bulk header.
pub const VERSION: u8 = 1;

/// Bytes from the payload length through the sequence number.
pub const FRAME_HEADER_LEN: usize = 2 + 8 + 8;

/// Largest accepted control payload, length prefix included.
pub const MAX_CONTROL_FRAME: usize = ba_protocol::MAX_FRAME_BYTES;

/// Largest accepted bulk header, length prefix excluded.
pub const MAX_BULK_HEADER: usize = 512;

/// Largest manifest or chunk-table node.
pub const MAX_BULK_NODE: u32 = crate::manifest::MAX_DESCRIPTOR as u32;

/// Largest leaf chunk of a file or image.
pub const MAX_BULK_LEAF: u32 = 4 * 1024 * 1024;

/// Returned images are assembled in a single byte vector.
pub const MAX_RESULT_BYTES: u64 = isize::MAX as u64;

/// Most indices in one `Need` or `Receive`.
pub const MAX_INDICES: usize = 512;

/// Most units in one `Lease` (the scheduler's physical chunk cap).
pub const MAX_UNITS: usize = 64;

/// Most active attempt IDs echoed in one heartbeat.
pub const MAX_ACTIVE: usize = 64;

/// Largest opaque route hint blob.
pub const MAX_ROUTE_HINTS: usize = 1024;

/// Largest BSG1 backend name in a capabilities message.
pub const MAX_GPU_NAME: usize = 256;

/// Most warning codes on one result.
pub const MAX_WARNING_CODES: usize = 64;

/// Result codec the home and worker currently emit: losslessly re-encoded PNG.
/// Other values remain caller policy and are not decoded here.
pub const FORMAT_PNG: u8 = 1;

/// Stream kind of a bulk transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    /// Manifest descriptor page; index 0 is the root descriptor.
    Manifest,
    /// File chunk of an input bundle.
    Input,
    /// Chunk table page.
    Table,
    /// Returned image chunk.
    Output,
}

impl Kind {
    pub const fn class(self) -> StreamClass {
        match self {
            Self::Output => StreamClass::Output,
            Self::Input | Self::Manifest | Self::Table => StreamClass::Bulk,
        }
    }

    /// Stable on-wire code, matching the postcard variant index.
    pub const fn code(self) -> u8 {
        match self {
            Self::Manifest => 0,
            Self::Input => 1,
            Self::Table => 2,
            Self::Output => 3,
        }
    }

    /// Decode a bulk kind code.
    pub fn from_code(code: u8) -> Option<Self> {
        Some(match code {
            0 => Self::Manifest,
            1 => Self::Input,
            2 => Self::Table,
            3 => Self::Output,
            _ => return None,
        })
    }

    /// Largest body this kind may carry on one stream.
    pub const fn len_cap(self) -> u32 {
        match self {
            Self::Manifest | Self::Table => MAX_BULK_NODE,
            Self::Input | Self::Output => MAX_BULK_LEAF,
        }
    }
}

/// Closed reason set shared by declines, failures, yields, stops and errors.
///
/// Codes are frozen for v1. `AssetOutsideRoot` and `Warming` are local policy
/// outcomes that can also be reported to a peer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Reason {
    /// The run, offer or attempt was cancelled.
    Cancelled = 0,
    /// Build or compatibility identity did not match.
    AbiMismatch = 1,
    /// Local work has priority over farm work.
    LocalPriority = 2,
    /// Rendering failed for a scene-specific reason.
    Failed = 3,
    /// No usable render sandbox is available.
    NoSandbox = 4,
    /// The worker's cache or disk budget is exhausted.
    CacheFull = 5,
    /// A payload was rejected as invalid.
    Invalid = 6,
    /// A start or frame budget expired.
    Timeout = 7,
    /// Trust was revoked while the work was live.
    Revoked = 8,
    /// The relay byte budget for the job is spent.
    RelayBudget = 9,
    /// This scene cannot leave the home machine.
    LocalOnly = 10,
    /// A dependency resolved outside the authorized roots.
    AssetOutsideRoot = 11,
    /// The lane is still warming and cannot accept work yet.
    Warming = 12,
    /// A real upload from a lease attempt that is no longer current/superseded.
    StaleLease = 13,
    // Scene diagnostics are only sent after matching the render ABI.
    // Never send child stderr, exception text, scene names or paths.
    SceneInput = 80,
    SceneOpen = 81,
    SceneIneligible = 82,
    SceneSave = 83,
    SceneDigest = 84,
    ReloadMismatch = 85,
    DeviceInit = 86,
    DeviceActivation = 87,
    Kernels = 88,
    CyclesRender = 89,
    FrameOutput = 90,
    FrameAssets = 91,
    RenderState = 92,
    RenderTimeout = 93,
    RenderCrash = 94,
}

impl Reason {
    /// Stable on-wire code, matching the postcard variant index.
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// The only diagnostics allowed across the child and peer boundaries.
    pub fn render_failure(self) -> Option<(&'static str, &'static str)> {
        Some(match self {
            Self::Failed => ("render_child_failed", "Render child refused the unit"),
            Self::SceneInput => (
                "scene_input_failed",
                "Cannot read or digest the sealed scene bundle",
            ),
            Self::SceneOpen => ("scene_open_failed", "Cannot open the sealed scene"),
            Self::SceneIneligible => (
                "scene_ineligible",
                "Reopened scene is not eligible for remote rendering",
            ),
            Self::SceneSave => ("scene_resave_failed", "Cannot re-save the reopened scene"),
            Self::SceneDigest => ("scene_digest_failed", "Cannot digest the reopened scene"),
            Self::ReloadMismatch => (
                "scene_digest_mismatch",
                "Reopened scene digest differs from the sealed input",
            ),
            Self::DeviceInit => (
                "device_init_failed",
                "Cannot initialize Blender on the requested device",
            ),
            Self::DeviceActivation => (
                "cycles_device_failed",
                "Cannot activate or verify the requested Cycles backend",
            ),
            Self::Kernels => (
                "cycles_kernel_failed",
                "Cycles kernels failed or are not ready",
            ),
            Self::CyclesRender => (
                "cycles_render_failed",
                "Cycles failed to render the requested frame",
            ),
            Self::FrameOutput => (
                "frame_output_failed",
                "Cannot validate or write the rendered frame",
            ),
            Self::FrameAssets => ("frame_assets_failed", "Cannot bind or restore frame assets"),
            Self::RenderState => (
                "render_state_invalid",
                "Invalid scene or device state during render",
            ),
            Self::RenderTimeout => ("render_timeout", "Render child exceeded its time limit"),
            Self::RenderCrash => (
                "render_child_terminated",
                "Render child exited without a reported status",
            ),
            _ => return None,
        })
    }

    /// Decode a reason code.
    pub fn from_code(code: u8) -> Option<Self> {
        Some(match code {
            0 => Self::Cancelled,
            1 => Self::AbiMismatch,
            2 => Self::LocalPriority,
            3 => Self::Failed,
            4 => Self::NoSandbox,
            5 => Self::CacheFull,
            6 => Self::Invalid,
            7 => Self::Timeout,
            8 => Self::Revoked,
            9 => Self::RelayBudget,
            10 => Self::LocalOnly,
            11 => Self::AssetOutsideRoot,
            12 => Self::Warming,
            13 => Self::StaleLease,
            80 => Self::SceneInput,
            81 => Self::SceneOpen,
            82 => Self::SceneIneligible,
            83 => Self::SceneSave,
            84 => Self::SceneDigest,
            85 => Self::ReloadMismatch,
            86 => Self::DeviceInit,
            87 => Self::DeviceActivation,
            88 => Self::Kernels,
            89 => Self::CyclesRender,
            90 => Self::FrameOutput,
            91 => Self::FrameAssets,
            92 => Self::RenderState,
            93 => Self::RenderTimeout,
            94 => Self::RenderCrash,
            _ => return None,
        })
    }
}

/// One control message. Variant names are the tag map; fields are snake_case.
#[derive(Clone, PartialEq, Eq)]
pub enum Message {
    // 1..=4: admission. No capabilities, files or work before authorization.
    Pair {
        invite_id: Id,
        token: Hash,
    },
    Resume {
        client_nonce: Id,
    },
    Paired {
        heartbeat_ms: u32,
        lease_ms: u32,
        route_hints: Vec<u8>,
    },
    Welcome {
        heartbeat_ms: u32,
        lease_ms: u32,
        route_hints: Vec<u8>,
    },
    /// Worker capabilities for an opted-in BSG1 ALPN, sent after Welcome.
    Bsg1Caps(crate::bsg::Capabilities),
    // 5..=8: capabilities, heartbeat and routes.
    Caps {
        /// Optional bounded suffix; older workers are selectable by ID.
        names: Option<(String, String)>,
        /// Optional packed little-endian extension & target-triple capabilities suffix.
        ext_caps: Option<ba_protocol::farm::ext::ExtCaps>,
        abi: Hash,
        profile: Hash,
        device: Device,
        caps_rev: u64,
        credit: u8,
    },
    Ping {
        nonce: u64,
        active: Vec<Id>,
    },
    Pong {
        nonce: u64,
        active: Vec<Id>,
    },
    Routes {
        route_hints: Vec<u8>,
    },
    SeedCredit {
        run: Id,
        nonce: u64,
        recipient: Hash,
        leaf: Hash,
    },
    SeedBudget {
        nonce: u64,
        allowed: bool,
    },
    SeedFallback {
        offer: Id,
        index: u32,
        reason: SeedFailure,
    },
    // Only negotiated swarm links carry these messages.
    Swarm {
        run: Id,
        grant: Vec<u8>,
    },
    Seeded {
        offer: Id,
        source: Hash,
        index: u32,
        rtt_us: u32,
    },
    Cache {
        offer: Id,
        used: u64,
        budget: u64,
    },
    /// Reconnected worker flushing a verified outbox frame back to Home.
    FlushResult {
        run: Id,
        offer: Id,
        attempt: Id,
        ordinal: u32,
        frame: i32,
        profile: Hash,
        w: u32,
        h: u32,
        format: u8,
        len: u64,
        sha256: Hash,
        chunk_table_root: Hash,
        timing_ms: u64,
        outbox_remaining: u32,
    },
    /// Home tells a reconnecting worker to discard a stale/cancelled outbox frame.
    FlushDiscard {
        attempt: Id,
        ordinal: u32,
        reason: Reason,
    },
    /// Reconnected worker reporting it is still rendering a leased unit.
    ResumeLease {
        run: Id,
        offer: Id,
        attempt: Id,
        ordinal: u32,
        outbox_frames: u32,
    },
    PeerBytes {
        offer: Id,
        bytes: u64,
    },
    RevokeSwarm {
        run: Id,
    },
    /// No outstanding work remains on this connection. Unlike Ready this
    /// releases any prior epoch's leases without granting new render credit.
    Warming,
    // 10..=15: offers, staging and receipts.
    Ready {
        lane: u8,
        caps_rev: u64,
        credit: u8,
    },
    Offer {
        run: Id,
        offer: Id,
        manifest_sha256: Hash,
        manifest_len: u64,
        recipe_sha256: Hash,
        logical_bytes: u64,
        expires_ms: u32,
    },
    /// In-DC remote Blood execution against an uploaded BRRB0001 bundle.
    RemoteRun {
        run: Id,
        offer: Id,
        manifest_sha256: Hash,
        manifest_len: u64,
        logical_bytes: u64,
    },
    /// Remote run result descriptor (BRRR0001 payload follows via Receive).
    RemoteRunDone {
        offer: Id,
        len: u64,
        sha256: Hash,
        chunk_table_root: Hash,
    },
    /// Explicit --pull-scene request for a pinned remote CAS manifest.
    PullScene {
        run: Id,
        offer: Id,
        manifest_sha256: Hash,
        manifest_len: u64,
    },
    /// Render offer whose scene bytes live only on remote worker CAS/P2P.
    OfferRemote {
        run: Id,
        offer: Id,
        manifest_sha256: Hash,
        manifest_len: u64,
        recipe_sha256: Hash,
        logical_bytes: u64,
        expires_ms: u32,
    },
    /// Per-lease BASIM001/BAFLUID1 delta slice for an already-staged base offer.
    /// Carries only the slice manifest + per-frame sim extents (never the base .blend).
    SimSlice {
        offer: Id,
        attempt: Id,
        manifest_sha256: Hash,
        manifest_len: u64,
        logical_bytes: u64,
    },
    /// Worker acknowledgment that the delta sim slice for `attempt` is verified and staged.
    SimSlicePrepared {
        offer: Id,
        attempt: Id,
        manifest_sha256: Hash,
    },
    /// Home -> designated worker: fetch a URL extension directly, verify,
    /// compile Blood source if needed, pack BAEXTB01 into CAS, and attach to `offer`.
    ExtFetch {
        req_id: Id,
        offer: Id,
        spec: Vec<u8>,
    },
    /// Worker -> Home: compiled/verified BAEXTB01 is pinned in worker CAS.
    ExtReady {
        req_id: Id,
        id: String,
        version: String,
        target: String,
        blake3: Hash,
        len: u64,
        manifest_descriptor: Vec<u8>,
    },
    /// Home -> sibling worker: ensure extension is cached locally (pulling via
    /// the `SeedChunks` grant for `run` if missing) and attach to `offer`.
    ExtStage {
        run: Id,
        req_id: Id,
        offer: Id,
        id: String,
        blake3: Hash,
        len: u64,
        manifest_descriptor: Vec<u8>,
    },
    /// Worker -> Home: extension is installed and attached to the offer.
    ExtStaged {
        req_id: Id,
        blake3: Hash,
        peer_bytes: u64,
    },
    /// Home -> worker (intercepted in link.rs): install an independent
    /// Home-signed P2P grant over an explicit chunk list (for cross-run CAS
    /// input sharing and compiled extension fan-out).
    SeedChunks {
        run: Id,
        grant: Vec<u8>,
        chunks: Vec<u8>,
    },
    /// Canonical cluster locality announced by a peer.
    Locality {
        cluster_id: String,
    },
    Capacity {
        offer: Id,
        quota: bool,
        required: u64,
        available: u64,
    },
    Decline {
        offer: Id,
        reason: Reason,
    },
    Need {
        offer: Id,
        kind: Kind,
        indices: Vec<u32>,
    },
    DataAck {
        transfer: Id,
        hash: Hash,
        status: u8,
    },
    Prepared {
        offer: Id,
        manifest_sha256: Hash,
        observed_profile: Hash,
    },
    // 16..=19: leases and live progress.
    Lease {
        run: Id,
        offer: Id,
        lane: u8,
        attempt: Id,
        units: Vec<Unit>,
        ttl_ms: u32,
    },
    Started {
        attempt: Id,
        profile: Hash,
    },
    Progress {
        attempt: Id,
        stage: u8,
        ordinal: u32,
        elapsed_ms: u64,
    },
    Renew {
        attempt: Id,
        ttl_ms: u32,
    },
    // 20..=22: results and durable acceptance.
    Result {
        run: Id,
        attempt: Id,
        ordinal: u32,
        profile: Hash,
        w: u32,
        h: u32,
        format: u8,
        len: u64,
        sha256: Hash,
        chunk_table_root: Hash,
        timing_ms: u64,
        warning_codes: Vec<u8>,
    },
    Receive {
        attempt: Id,
        ordinal: u32,
        kind: Kind,
        indices: Vec<u32>,
    },
    Committed {
        attempt: Id,
        ordinal: u32,
        sha256: Hash,
    },
    // 23..=28: failures, fences and release.
    Failed {
        attempt: Id,
        reason: Reason,
    },
    /// Same wire tag 23 as `Failed`, with an optional structured diagnostic
    /// suffix. The legacy `Failed` body remains byte-for-byte unchanged.
    FailedDiagnostic {
        attempt: Id,
        reason: Reason,
        diagnostic: RenderChildDiagnostic,
    },
    Yield {
        attempt: Id,
        reason: Reason,
    },
    Cancel {
        run: Id,
        attempt: Option<Id>,
    },
    Stopped {
        attempt: Id,
        reason: Reason,
    },
    Release {
        offer: Id,
    },
    Error {
        reason: Reason,
    },
}

// Control messages can carry an invitation secret. Even incidental error
// formatting must never reflect its contents or a peer's routing metadata.
impl std::fmt::Debug for Message {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl Message {
    /// Numeric tag for this message.
    pub const fn tag(&self) -> u8 {
        match self {
            Self::Pair { .. } => 1,
            Self::Resume { .. } => 2,
            Self::Paired { .. } => 3,
            Self::Welcome { .. } => 4,
            Self::Caps { .. } => 5,
            Self::Ping { .. } => 6,
            Self::Pong { .. } => 7,
            Self::Routes { .. } => 8,
            Self::Ready { .. } => 10,
            Self::Offer { .. } => 11,
            Self::Decline { .. } => 12,
            Self::Need { .. } => 13,
            Self::DataAck { .. } => 14,
            Self::Prepared { .. } => 15,
            Self::Lease { .. } => 16,
            Self::Started { .. } => 17,
            Self::Progress { .. } => 18,
            Self::Renew { .. } => 19,
            Self::Result { .. } => 20,
            Self::Receive { .. } => 21,
            Self::Committed { .. } => 22,
            Self::Failed { .. } | Self::FailedDiagnostic { .. } => 23,
            Self::Yield { .. } => 24,
            Self::Cancel { .. } => 25,
            Self::Stopped { .. } => 26,
            Self::Release { .. } => 27,
            Self::Error { .. } => 28,
            Self::Capacity { .. } => 29,
            Self::Swarm { .. } => 30,
            Self::PeerBytes { .. } => 31,
            Self::RevokeSwarm { .. } => 32,
            Self::Seeded { .. } => 33,
            Self::Cache { .. } => 34,
            Self::FlushResult { .. } => 35,
            Self::FlushDiscard { .. } => 36,
            Self::ResumeLease { .. } => 37,
            Self::Bsg1Caps(_) => 38,
            Self::Warming => 39,
            Self::SeedCredit { .. } => 40,
            Self::SeedBudget { .. } => 41,
            Self::SeedFallback { .. } => 42,
            Self::RemoteRun { .. } => 43,
            Self::RemoteRunDone { .. } => 44,
            Self::PullScene { .. } => 45,
            Self::OfferRemote { .. } => 46,
            Self::SimSlice { .. } => 47,
            Self::SimSlicePrepared { .. } => 48,
            Self::ExtFetch { .. } => 49,
            Self::ExtReady { .. } => 50,
            Self::ExtStage { .. } => 51,
            Self::ExtStaged { .. } => 52,
            Self::SeedChunks { .. } => 53,
            Self::Locality { .. } => 54,
        }
    }

    /// PascalCase tag-map name, for diagnostics only.
    pub fn name(&self) -> &'static str {
        tag_name(self.tag()).expect("every message tag has a name")
    }
}

/// Tag-map name for a numeric tag, or `None` when the tag is unknown.
pub fn tag_name(tag: u8) -> Option<&'static str> {
    Some(match tag {
        1 => "Pair",
        2 => "Resume",
        3 => "Paired",
        4 => "Welcome",
        5 => "Caps",
        6 => "Ping",
        7 => "Pong",
        8 => "Routes",
        10 => "Ready",
        11 => "Offer",
        12 => "Decline",
        13 => "Need",
        14 => "DataAck",
        15 => "Prepared",
        16 => "Lease",
        17 => "Started",
        18 => "Progress",
        19 => "Renew",
        20 => "Result",
        21 => "Receive",
        22 => "Committed",
        23 => "Failed",
        24 => "Yield",
        25 => "Cancel",
        26 => "Stopped",
        27 => "Release",
        28 => "Error",
        29 => "Capacity",
        30 => "Swarm",
        31 => "PeerBytes",
        32 => "RevokeSwarm",
        33 => "Seeded",
        34 => "Cache",
        35 => "FlushResult",
        36 => "FlushDiscard",
        37 => "ResumeLease",
        38 => "Bsg1Caps",
        39 => "Warming",
        40 => "SeedCredit",
        41 => "SeedBudget",
        42 => "SeedFallback",
        43 => "RemoteRun",
        44 => "RemoteRunDone",
        45 => "PullScene",
        46 => "OfferRemote",
        47 => "SimSlice",
        48 => "SimSlicePrepared",
        49 => "ExtFetch",
        50 => "ExtReady",
        51 => "ExtStage",
        52 => "ExtStaged",
        53 => "SeedChunks",
        54 => "Locality",
        _ => return None,
    })
}

/// Header of one bulk stream, before exactly `len` bytes of payload.
///
/// `transfer_id` is derived by the sender from the request sequence and index;
/// this module only checks shape, sizes and the attempt/ordinal coupling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bulk {
    pub epoch: u64,
    pub run: Id,
    pub offer: Id,
    pub attempt: Option<Id>,
    pub ordinal: Option<u32>,
    pub transfer_id: Id,
    pub kind: Kind,
    pub index: u32,
    pub len: u32,
    pub sha256: Hash,
    pub blake3: Hash,
}

impl Bulk {
    fn check(&self) -> Result<()> {
        if self.epoch == 0 {
            bail!("bulk header without a connection epoch");
        }
        if self.len == 0 {
            bail!("bulk header declares an empty body");
        }
        if self.len > self.kind.len_cap() {
            bail!(
                "bulk body of {} bytes exceeds the {} cap for {:?}",
                self.len,
                self.kind.len_cap(),
                self.kind
            );
        }
        if self.attempt.is_some() != self.ordinal.is_some() {
            bail!("bulk header must carry attempt and ordinal together");
        }
        Ok(())
    }
}

/// Writes control frames for one direction of one connection.
#[derive(Debug, Clone)]
pub struct Writer {
    epoch: u64,
    seq: u64,
}

impl Default for Writer {
    fn default() -> Self {
        Self::new()
    }
}

impl Writer {
    /// A writer for a fresh connection: epoch zero, next sequence one.
    pub fn new() -> Self {
        Self { epoch: 0, seq: 1 }
    }

    /// Current epoch stamped on outgoing frames.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Sequence number the next [`Writer::send`] will use.
    pub fn seq(&self) -> u64 {
        self.seq
    }

    /// Adopt the epoch assigned by the home side. Never resets the sequence;
    /// outgoing epoch-zero frames are refused after the initial request.
    pub fn set_epoch(&mut self, epoch: u64) {
        self.epoch = epoch;
    }

    /// Frame and send one message, returning its sequence number.
    pub async fn send(&mut self, w: &mut (impl AsyncWrite + Unpin), msg: &Message) -> Result<u64> {
        let tag = msg.tag();
        let epoch = self.epoch;
        let seq = self.seq;
        check_outgoing(tag, epoch, seq)?;
        let body = encode_body(msg)?;
        let total = FRAME_HEADER_LEN + body.len();
        let mut out = Vec::with_capacity(4 + total);
        out.extend_from_slice(&u32::try_from(total)?.to_be_bytes());
        out.push(VERSION);
        out.push(tag);
        out.extend_from_slice(&epoch.to_be_bytes());
        out.extend_from_slice(&seq.to_be_bytes());
        out.extend_from_slice(&body);
        w.write_all(&out).await.context("control frame write")?;
        w.flush().await.context("control frame flush")?;
        self.seq = seq
            .checked_add(1)
            .ok_or_else(|| anyhow!("control sequence exhausted"))?;
        Ok(seq)
    }
}

/// Reads and validates control frames for one direction of one connection.
#[derive(Debug, Clone)]
pub struct Reader {
    epoch: u64,
    seq: u64,
}

impl Default for Reader {
    fn default() -> Self {
        Self::new()
    }
}

impl Reader {
    /// A reader for a fresh connection: epoch zero, expecting sequence one.
    pub fn new() -> Self {
        Self { epoch: 0, seq: 1 }
    }

    /// Epoch accepted on incoming frames, adopted from `Paired`/`Welcome`.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Sequence number the next [`Reader::recv`] must see.
    pub fn seq(&self) -> u64 {
        self.seq
    }

    /// Adopt the epoch this connection authorized. Never resets the sequence;
    /// `Paired`/`Welcome` adopt their nonzero epoch by themselves at seq one.
    pub fn set_epoch(&mut self, epoch: u64) {
        self.epoch = epoch;
    }

    /// Read one frame, validate it and return its sequence number and message.
    pub async fn recv(&mut self, r: &mut (impl AsyncRead + Unpin)) -> Result<(u64, Message)> {
        let mut lenb = [0u8; 4];
        r.read_exact(&mut lenb)
            .await
            .context("control frame length")?;
        let len = u32::from_be_bytes(lenb) as usize;
        if !(1..=MAX_CONTROL_FRAME).contains(&len) {
            bail!("control payload length {len} outside 1..={MAX_CONTROL_FRAME}");
        }
        if len < FRAME_HEADER_LEN {
            bail!("control payload length {len} shorter than its header");
        }
        let mut buf = vec![0u8; len];
        r.read_exact(&mut buf).await.context("control payload")?;
        let version = buf[0];
        if version != VERSION {
            bail!("control version {version} is not {VERSION}");
        }
        let tag = buf[1];
        if tag_name(tag).is_none() {
            bail!("control tag {tag} is not in v1");
        }
        let epoch = u64::from_be_bytes(buf[2..10].try_into().expect("fixed length"));
        let seq = u64::from_be_bytes(buf[10..18].try_into().expect("fixed length"));
        if seq != self.seq {
            bail!("control sequence {seq}, expected {}", self.seq);
        }
        let msg = decode_body(tag, &buf[FRAME_HEADER_LEN..])?;
        self.accept(tag, epoch, seq)?;
        self.seq = seq
            .checked_add(1)
            .ok_or_else(|| anyhow!("control sequence exhausted"))?;
        Ok((seq, msg))
    }

    fn accept(&mut self, tag: u8, epoch: u64, seq: u64) -> Result<()> {
        match tag {
            1 | 2 => {
                if epoch != 0 {
                    bail!("initial request carried epoch {epoch}");
                }
                if self.epoch != 0 {
                    bail!("initial request after the epoch was assigned");
                }
                if seq != 1 {
                    bail!("initial request at sequence {seq}");
                }
            }
            3 | 4 => {
                if epoch == 0 {
                    bail!("epoch assignment carried epoch zero");
                }
                if seq != 1 {
                    bail!("epoch assignment at sequence {seq}");
                }
                if self.epoch != 0 {
                    bail!("repeated epoch assignment");
                }
                self.epoch = epoch;
            }
            _ => {
                if epoch == 0 {
                    bail!("{} carried epoch zero", tag_name(tag).unwrap_or("frame"));
                }
                if self.epoch == 0 {
                    bail!(
                        "{} before the connection epoch was assigned",
                        tag_name(tag).unwrap_or("frame")
                    );
                }
                if epoch != self.epoch {
                    bail!("epoch {epoch}, expected {}", self.epoch);
                }
            }
        }
        Ok(())
    }
}

fn check_outgoing(tag: u8, epoch: u64, seq: u64) -> Result<()> {
    match tag {
        1 | 2 => {
            if epoch != 0 {
                bail!("initial request must use epoch zero, not {epoch}");
            }
            if seq != 1 {
                bail!("initial request must be sequence one, not {seq}");
            }
        }
        3 | 4 => {
            if epoch == 0 {
                bail!("epoch assignment needs a fresh nonzero epoch");
            }
            if seq != 1 {
                bail!("epoch assignment must be sequence one, not {seq}");
            }
        }
        _ => {
            if epoch == 0 {
                bail!(
                    "{} needs the assigned epoch before it can be sent",
                    tag_name(tag).unwrap_or("frame")
                );
            }
        }
    }
    Ok(())
}

/// Write a bulk header. The caller then writes exactly `b.len` payload bytes
/// and finishes the stream; this function never sends payload.
pub async fn write_bulk_header(w: &mut (impl AsyncWrite + Unpin), b: &Bulk) -> Result<()> {
    let body = encode_bulk(b)?;
    let mut out = Vec::with_capacity(4 + body.len());
    out.extend_from_slice(&u32::try_from(body.len())?.to_be_bytes());
    out.extend_from_slice(&body);
    w.write_all(&out).await.context("bulk header write")?;
    w.flush().await.context("bulk header flush")?;
    Ok(())
}

/// Read and validate a bulk header, leaving the payload unread.
pub async fn read_bulk_header(r: &mut (impl AsyncRead + Unpin)) -> Result<Bulk> {
    let mut lenb = [0u8; 4];
    r.read_exact(&mut lenb)
        .await
        .context("bulk header length")?;
    let len = u32::from_be_bytes(lenb) as usize;
    if !(1..=MAX_BULK_HEADER).contains(&len) {
        bail!("bulk header length {len} outside 1..={MAX_BULK_HEADER}");
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).await.context("bulk header body")?;
    decode_bulk(&buf)
}

fn encode_bulk(b: &Bulk) -> Result<Vec<u8>> {
    b.check()?;
    let mut e = Enc::new();
    e.u64v(b.epoch);
    e.raw(&b.run);
    e.raw(&b.offer);
    e.option_id(b.attempt);
    e.option_u32(b.ordinal);
    e.raw(&b.transfer_id);
    e.u32v(u32::from(b.kind.code()));
    e.u32v(b.index);
    e.u32v(b.len);
    e.raw(&b.sha256);
    e.raw(&b.blake3);
    if e.buf.len() > MAX_BULK_HEADER {
        bail!(
            "bulk header of {} bytes exceeds {MAX_BULK_HEADER}",
            e.buf.len()
        );
    }
    Ok(e.buf)
}

fn decode_bulk(body: &[u8]) -> Result<Bulk> {
    let mut d = Dec::new(body);
    let epoch = d.u64v()?;
    let run = d.id()?;
    let offer = d.id()?;
    let attempt = d.option_id()?;
    let ordinal = d.option_u32()?;
    let transfer_id = d.id()?;
    let kind = match d.u32v()? {
        0 => Kind::Manifest,
        1 => Kind::Input,
        2 => Kind::Table,
        3 => Kind::Output,
        code => bail!("unknown bulk kind {code}"),
    };
    let index = d.u32v()?;
    let len = d.u32v()?;
    let sha256 = d.hash()?;
    let blake3 = d.hash()?;
    d.finish()?;
    let b = Bulk {
        epoch,
        run,
        offer,
        attempt,
        ordinal,
        transfer_id,
        kind,
        index,
        len,
        sha256,
        blake3,
    };
    b.check()?;
    Ok(b)
}

pub(crate) fn valid_hostname(name: &str) -> bool {
    name.len() <= 253
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-._".contains(&b))
        && !name.to_ascii_lowercase().contains("bakuwrk")
}

fn validate(msg: &Message) -> Result<()> {
    match msg {
        Message::Paired {
            heartbeat_ms,
            lease_ms,
            route_hints,
        }
        | Message::Welcome {
            heartbeat_ms,
            lease_ms,
            route_hints,
        } => {
            if *heartbeat_ms == 0 || *lease_ms == 0 {
                bail!("epoch assignment with a zero heartbeat or lease");
            }
            check_hints(route_hints)?;
        }
        Message::Caps {
            names: Some((hostname, label)),
            ..
        } => {
            ensure!(
                valid_hostname(hostname) && matches!(label.as_str(), "linux" | "macos" | "windows"),
                "invalid worker names"
            );
        }
        Message::Routes { route_hints } => check_hints(route_hints)?,
        Message::Ping { active, .. } | Message::Pong { active, .. } => {
            if active.len() > MAX_ACTIVE {
                bail!(
                    "heartbeat lists {} active attempts, cap {MAX_ACTIVE}",
                    active.len()
                );
            }
        }
        Message::Offer { manifest_len, .. }
        | Message::OfferRemote { manifest_len, .. }
        | Message::PullScene { manifest_len, .. } => {
            if *manifest_len == 0 {
                bail!("offer with an empty manifest");
            }
        }
        Message::RemoteRun {
            manifest_len,
            logical_bytes,
            ..
        }
        | Message::SimSlice {
            manifest_len,
            logical_bytes,
            ..
        } => {
            if *manifest_len == 0 {
                bail!("remote run with an empty manifest");
            }
            if *logical_bytes == 0 {
                bail!("remote run with an empty payload");
            }
        }
        Message::RemoteRunDone { len, .. } => {
            if *len == 0 {
                bail!("remote run result without bytes");
            }
        }
        Message::ExtFetch { spec, .. } => {
            if spec.is_empty() || spec.len() > MAX_BULK_NODE as usize {
                bail!("ext fetch with invalid spec of {} bytes", spec.len());
            }
        }
        Message::ExtReady {
            id,
            target,
            len,
            manifest_descriptor,
            ..
        } => {
            if id.is_empty() || target.is_empty() {
                bail!("ext ready with an empty extension identity");
            }
            if *len == 0 || *len > ba_protocol::farm::MAX_SCENE_BYTES {
                bail!("ext ready with invalid length {len}");
            }
            if manifest_descriptor.is_empty() || manifest_descriptor.len() > MAX_BULK_NODE as usize
            {
                bail!(
                    "ext ready with invalid manifest descriptor of {} bytes",
                    manifest_descriptor.len()
                );
            }
        }
        Message::ExtStage {
            id,
            len,
            manifest_descriptor,
            ..
        } => {
            if id.is_empty() {
                bail!("ext stage with an empty extension id");
            }
            if *len == 0 || *len > ba_protocol::farm::MAX_SCENE_BYTES {
                bail!("ext stage with invalid length {len}");
            }
            if manifest_descriptor.is_empty() || manifest_descriptor.len() > MAX_BULK_NODE as usize
            {
                bail!(
                    "ext stage with invalid manifest descriptor of {} bytes",
                    manifest_descriptor.len()
                );
            }
        }
        Message::ExtStaged { peer_bytes, .. } => {
            if *peer_bytes > ba_protocol::farm::MAX_SCENE_BYTES {
                bail!("ext staged peer bytes {peer_bytes} exceed the scene limit");
            }
        }
        Message::SeedChunks { grant, chunks, .. } => {
            if grant.is_empty() || grant.len() > MAX_GRANT {
                bail!("seed chunks with invalid grant of {} bytes", grant.len());
            }
            if chunks.is_empty() || chunks.len() > MAX_BULK_NODE as usize {
                bail!(
                    "seed chunks with invalid chunks of {} bytes",
                    chunks.len()
                );
            }
        }
        Message::Locality { cluster_id } => {
            let parsed =
                crate::locality::Locality::parse(cluster_id).context("invalid cluster locality")?;
            ensure!(
                parsed.cluster_id == *cluster_id,
                "non-canonical cluster locality"
            );
        }
        Message::Need { indices, .. } | Message::Receive { indices, .. } => {
            if indices.is_empty() || indices.len() > MAX_INDICES {
                bail!("request lists {} indices, cap {MAX_INDICES}", indices.len());
            }
        }
        Message::Lease { units, ttl_ms, .. } => {
            if units.is_empty() || units.len() > MAX_UNITS {
                bail!("lease carries {} units, cap {MAX_UNITS}", units.len());
            }
            if *ttl_ms == 0 {
                bail!("lease with a zero ttl");
            }
            for pair in units.windows(2) {
                if pair[0].ordinal.checked_add(1) != Some(pair[1].ordinal) {
                    bail!(
                        "lease units are not contiguous at ordinal {}",
                        pair[0].ordinal
                    );
                }
            }
        }
        Message::Renew { ttl_ms, .. } => {
            if *ttl_ms == 0 {
                bail!("renewal with a zero ttl");
            }
        }
        Message::Decline {
            reason: Reason::StaleLease,
            ..
        }
        | Message::Error {
            reason: Reason::StaleLease,
        }
        | Message::Yield {
            reason: Reason::StaleLease,
            ..
        }
        | Message::Stopped {
            reason: Reason::StaleLease,
            ..
        }
        | Message::Failed {
            reason: Reason::StaleLease,
            ..
        } => bail!("stale lease is a flush response"),
        Message::FailedDiagnostic {
            reason, diagnostic, ..
        } => {
            ensure!(
                reason.render_failure().is_some()
                    && diagnostic.is_valid()
                    && !diagnostic.is_empty(),
                "invalid render child diagnostic"
            );
        }
        Message::Bsg1Caps(caps) => caps.validate()?,
        Message::Result {
            w,
            h,
            len,
            warning_codes,
            ..
        } => {
            if *w == 0
                || *h == 0
                || *w > ba_protocol::farm::MAX_SIDE
                || *h > ba_protocol::farm::MAX_SIDE
            {
                bail!("result dimensions {w}x{h} are out of range");
            }
            if *len == 0 {
                bail!("result without image bytes");
            }
            if *len > MAX_RESULT_BYTES {
                bail!("result of {len} bytes exceeds {MAX_RESULT_BYTES}");
            }
            if warning_codes.len() > MAX_WARNING_CODES {
                bail!(
                    "result lists {} warnings, cap {MAX_WARNING_CODES}",
                    warning_codes.len()
                );
            }
        }
        Message::FlushResult { w, h, len, .. } => {
            if *w == 0
                || *h == 0
                || *w > ba_protocol::farm::MAX_SIDE
                || *h > ba_protocol::farm::MAX_SIDE
            {
                bail!("flush result dimensions {w}x{h} are out of range");
            }
            if *len == 0 {
                bail!("flush result without image bytes");
            }
            if *len > MAX_RESULT_BYTES {
                bail!("flush result of {len} bytes exceeds {MAX_RESULT_BYTES}");
            }
        }
        _ => {}
    }
    Ok(())
}

fn check_hints(hints: &[u8]) -> Result<()> {
    if hints.len() > MAX_ROUTE_HINTS {
        bail!(
            "route hints of {} bytes exceed {MAX_ROUTE_HINTS}",
            hints.len()
        );
    }
    Ok(())
}

fn encode_diagnostic(e: &mut Enc, diagnostic: &RenderChildDiagnostic) {
    let (exit_code, signal, stderr) = diagnostic.parts();
    e.option_u32(exit_code);
    e.option_u32(signal.map(u32::from));
    e.bytes(stderr.as_bytes());
}

fn decode_diagnostic(d: &mut Dec<'_>) -> Result<RenderChildDiagnostic> {
    let exit_code = d.option_u32()?;
    let signal = match d.option_u32()? {
        Some(value) => Some(u8::try_from(value).context("render diagnostic signal exceeds u8")?),
        None => None,
    };
    let raw = d.bytes(d.remaining())?;
    let stderr = String::from_utf8(raw).context("render diagnostic stderr is not valid UTF-8")?;
    RenderChildDiagnostic::from_wire(exit_code, signal, stderr)
        .context("invalid render child diagnostic")
}

fn encode_body(msg: &Message) -> Result<Vec<u8>> {
    validate(msg)?;
    let mut e = Enc::new();
    match msg {
        Message::Pair { invite_id, token } => {
            e.raw(invite_id);
            e.raw(token);
        }
        Message::Resume { client_nonce } => e.raw(client_nonce),
        Message::Bsg1Caps(caps) => {
            e.raw(&caps.bsg1_schema_hash);
            e.u32v(caps.cycles_worker_version);
            e.raw(&caps.ocio_hash);
            e.bytes(caps.gpu.as_bytes());
        }
        Message::Paired {
            heartbeat_ms,
            lease_ms,
            route_hints,
        }
        | Message::Welcome {
            heartbeat_ms,
            lease_ms,
            route_hints,
        } => {
            e.u32v(*heartbeat_ms);
            e.u32v(*lease_ms);
            e.bytes(route_hints);
        }
        Message::Caps {
            names,
            ext_caps,
            abi,
            profile,
            device,
            caps_rev,
            credit,
        } => {
            e.raw(abi);
            e.raw(profile);
            e.u32v(u32::from(device_code(*device)));
            e.u64v(*caps_rev);
            e.byte(*credit);
            if let Some((hostname, label)) = names {
                e.bytes(hostname.as_bytes());
                e.bytes(label.as_bytes());
            } else if ext_caps.is_some() {
                e.bytes(&[]);
                e.bytes(&[]);
            }
            if let Some(caps) = ext_caps {
                let packed = caps.encode_le();
                e.bytes(&packed);
            }
        }
        Message::Ping { nonce, active } | Message::Pong { nonce, active } => {
            e.u64v(*nonce);
            e.ids(active);
        }
        Message::Routes { route_hints } => e.bytes(route_hints),
        Message::Swarm { run, grant } => {
            e.raw(run);
            ensure!(grant.len() <= MAX_GRANT, "oversize grant");
            e.bytes(grant);
        }
        Message::PeerBytes { offer, bytes } => {
            e.raw(offer);
            e.u64v(*bytes);
        }
        Message::RevokeSwarm { run } => e.raw(run),
        Message::Seeded {
            offer,
            source,
            index,
            rtt_us,
        } => {
            e.raw(offer);
            e.raw(source);
            e.u32v(*index);
            e.u32v(*rtt_us);
        }
        Message::Cache {
            offer,
            used,
            budget,
        } => {
            e.raw(offer);
            e.u64v(*used);
            e.u64v(*budget);
        }
        Message::FlushResult {
            run,
            offer,
            attempt,
            ordinal,
            frame,
            profile,
            w,
            h,
            format,
            len,
            sha256,
            chunk_table_root,
            timing_ms,
            outbox_remaining,
        } => {
            e.raw(run);
            e.raw(offer);
            e.raw(attempt);
            e.u32v(*ordinal);
            e.i32v(*frame);
            e.raw(profile);
            e.u32v(*w);
            e.u32v(*h);
            e.byte(*format);
            e.u64v(*len);
            e.raw(sha256);
            e.raw(chunk_table_root);
            e.u64v(*timing_ms);
            e.u32v(*outbox_remaining);
        }
        Message::FlushDiscard {
            attempt,
            ordinal,
            reason,
        } => {
            e.raw(attempt);
            e.u32v(*ordinal);
            e.u32v(u32::from(reason.code()));
        }
        Message::ResumeLease {
            run,
            offer,
            attempt,
            ordinal,
            outbox_frames,
        } => {
            e.raw(run);
            e.raw(offer);
            e.raw(attempt);
            e.u32v(*ordinal);
            e.u32v(*outbox_frames);
        }
        Message::SeedCredit {
            run,
            nonce,
            recipient,
            leaf,
        } => {
            e.raw(run);
            e.u64v(*nonce);
            e.raw(recipient);
            e.raw(leaf);
        }
        Message::SeedBudget { nonce, allowed } => {
            e.u64v(*nonce);
            e.u32v(u32::from(*allowed));
        }
        Message::SeedFallback {
            offer,
            index,
            reason,
        } => {
            e.raw(offer);
            e.u32v(*index);
            e.u32v(*reason as u32);
        }
        Message::Warming => {}
        Message::Ready {
            lane,
            caps_rev,
            credit,
        } => {
            e.byte(*lane);
            e.u64v(*caps_rev);
            e.byte(*credit);
        }
        Message::Offer {
            run,
            offer,
            manifest_sha256,
            manifest_len,
            recipe_sha256,
            logical_bytes,
            expires_ms,
        } => {
            e.raw(run);
            e.raw(offer);
            e.raw(manifest_sha256);
            e.u64v(*manifest_len);
            e.raw(recipe_sha256);
            e.u64v(*logical_bytes);
            e.u32v(*expires_ms);
        }
        Message::OfferRemote {
            run,
            offer,
            manifest_sha256,
            manifest_len,
            recipe_sha256,
            logical_bytes,
            expires_ms,
        } => {
            e.raw(run);
            e.raw(offer);
            e.raw(manifest_sha256);
            e.u64v(*manifest_len);
            e.raw(recipe_sha256);
            e.u64v(*logical_bytes);
            e.u32v(*expires_ms);
        }
        Message::SimSlice {
            offer,
            attempt,
            manifest_sha256,
            manifest_len,
            logical_bytes,
        } => {
            e.raw(offer);
            e.raw(attempt);
            e.raw(manifest_sha256);
            e.u64v(*manifest_len);
            e.u64v(*logical_bytes);
        }
        Message::SimSlicePrepared {
            offer,
            attempt,
            manifest_sha256,
        } => {
            e.raw(offer);
            e.raw(attempt);
            e.raw(manifest_sha256);
        }
        Message::ExtFetch {
            req_id,
            offer,
            spec,
        } => {
            e.raw(req_id);
            e.raw(offer);
            e.bytes(spec);
        }
        Message::ExtReady {
            req_id,
            id,
            version,
            target,
            blake3,
            len,
            manifest_descriptor,
        } => {
            e.raw(req_id);
            e.bytes(id.as_bytes());
            e.bytes(version.as_bytes());
            e.bytes(target.as_bytes());
            e.raw(blake3);
            e.u64v(*len);
            e.bytes(manifest_descriptor);
        }
        Message::ExtStage {
            run,
            req_id,
            offer,
            id,
            blake3,
            len,
            manifest_descriptor,
        } => {
            e.raw(run);
            e.raw(req_id);
            e.raw(offer);
            e.bytes(id.as_bytes());
            e.raw(blake3);
            e.u64v(*len);
            e.bytes(manifest_descriptor);
        }
        Message::ExtStaged {
            req_id,
            blake3,
            peer_bytes,
        } => {
            e.raw(req_id);
            e.raw(blake3);
            e.u64v(*peer_bytes);
        }
        Message::SeedChunks {
            run,
            grant,
            chunks,
        } => {
            e.raw(run);
            e.bytes(grant);
            e.bytes(chunks);
        }
        Message::Locality { cluster_id } => e.bytes(cluster_id.as_bytes()),
        Message::RemoteRun {
            run,
            offer,
            manifest_sha256,
            manifest_len,
            logical_bytes,
        } => {
            e.raw(run);
            e.raw(offer);
            e.raw(manifest_sha256);
            e.u64v(*manifest_len);
            e.u64v(*logical_bytes);
        }
        Message::RemoteRunDone {
            offer,
            len,
            sha256,
            chunk_table_root,
        } => {
            e.raw(offer);
            e.u64v(*len);
            e.raw(sha256);
            e.raw(chunk_table_root);
        }
        Message::PullScene {
            run,
            offer,
            manifest_sha256,
            manifest_len,
        } => {
            e.raw(run);
            e.raw(offer);
            e.raw(manifest_sha256);
            e.u64v(*manifest_len);
        }
        Message::Capacity {
            offer,
            quota,
            required,
            available,
        } => {
            e.raw(offer);
            e.u32v(u32::from(*quota));
            e.u64v(*required);
            e.u64v(*available);
        }
        Message::Decline { offer, reason } => {
            e.raw(offer);
            e.u32v(u32::from(reason.code()));
        }
        Message::Need {
            offer,
            kind,
            indices,
        } => {
            e.raw(offer);
            e.u32v(u32::from(kind.code()));
            e.u32s(indices);
        }
        Message::DataAck {
            transfer,
            hash,
            status,
        } => {
            e.raw(transfer);
            e.raw(hash);
            e.byte(*status);
        }
        Message::Prepared {
            offer,
            manifest_sha256,
            observed_profile,
        } => {
            e.raw(offer);
            e.raw(manifest_sha256);
            e.raw(observed_profile);
        }
        Message::Lease {
            run,
            offer,
            lane,
            attempt,
            units,
            ttl_ms,
        } => {
            e.raw(run);
            e.raw(offer);
            e.byte(*lane);
            e.raw(attempt);
            e.u32v(u32::try_from(units.len())?);
            for unit in units {
                e.u32v(unit.ordinal);
                e.i32v(unit.frame);
                e.u32v(unit.recipe_index);
            }
            e.u32v(*ttl_ms);
        }
        Message::Started { attempt, profile } => {
            e.raw(attempt);
            e.raw(profile);
        }
        Message::Progress {
            attempt,
            stage,
            ordinal,
            elapsed_ms,
        } => {
            e.raw(attempt);
            e.byte(*stage);
            e.u32v(*ordinal);
            e.u64v(*elapsed_ms);
        }
        Message::Renew { attempt, ttl_ms } => {
            e.raw(attempt);
            e.u32v(*ttl_ms);
        }
        Message::Result {
            run,
            attempt,
            ordinal,
            profile,
            w,
            h,
            format,
            len,
            sha256,
            chunk_table_root,
            timing_ms,
            warning_codes,
        } => {
            e.raw(run);
            e.raw(attempt);
            e.u32v(*ordinal);
            e.raw(profile);
            e.u32v(*w);
            e.u32v(*h);
            e.byte(*format);
            e.u64v(*len);
            e.raw(sha256);
            e.raw(chunk_table_root);
            e.u64v(*timing_ms);
            e.bytes(warning_codes);
        }
        Message::Receive {
            attempt,
            ordinal,
            kind,
            indices,
        } => {
            e.raw(attempt);
            e.u32v(*ordinal);
            e.u32v(u32::from(kind.code()));
            e.u32s(indices);
        }
        Message::Committed {
            attempt,
            ordinal,
            sha256,
        } => {
            e.raw(attempt);
            e.u32v(*ordinal);
            e.raw(sha256);
        }
        Message::Failed { attempt, reason } => {
            e.raw(attempt);
            e.u32v(u32::from(reason.code()));
        }
        Message::FailedDiagnostic {
            attempt,
            reason,
            diagnostic,
        } => {
            e.raw(attempt);
            e.u32v(u32::from(reason.code()));
            // Same tag 23 with a backward-compatible optional suffix.
            encode_diagnostic(&mut e, diagnostic);
        }
        Message::Yield { attempt, reason } | Message::Stopped { attempt, reason } => {
            e.raw(attempt);
            e.u32v(u32::from(reason.code()));
        }
        Message::Cancel { run, attempt } => {
            e.raw(run);
            e.option_id(*attempt);
        }
        Message::Release { offer } => e.raw(offer),
        Message::Error { reason } => e.u32v(u32::from(reason.code())),
    }
    if e.buf.len() > MAX_CONTROL_FRAME - FRAME_HEADER_LEN {
        bail!(
            "control body of {} bytes exceeds {}",
            e.buf.len(),
            MAX_CONTROL_FRAME - FRAME_HEADER_LEN
        );
    }
    Ok(e.buf)
}

fn decode_body(tag: u8, body: &[u8]) -> Result<Message> {
    let mut d = Dec::new(body);
    let msg = match tag {
        1 => Message::Pair {
            invite_id: d.id()?,
            token: d.hash()?,
        },
        2 => Message::Resume {
            client_nonce: d.id()?,
        },
        3 => Message::Paired {
            heartbeat_ms: d.u32v()?,
            lease_ms: d.u32v()?,
            route_hints: d.bytes(MAX_ROUTE_HINTS)?,
        },
        4 => Message::Welcome {
            heartbeat_ms: d.u32v()?,
            lease_ms: d.u32v()?,
            route_hints: d.bytes(MAX_ROUTE_HINTS)?,
        },
        5 => {
            let abi = d.hash()?;
            let profile = d.hash()?;
            let device = device_from_code(d.u32v()?)?;
            let caps_rev = d.u64v()?;
            let credit = d.byte()?;
            let (names, ext_caps) = if d.remaining() == 0 {
                (None, None)
            } else {
                let hostname = String::from_utf8(d.bytes(253)?)?;
                let label = String::from_utf8(d.bytes(16)?)?;
                let ext_caps = if d.remaining() > 0 {
                    let raw = d.bytes(MAX_CONTROL_FRAME)?;
                    Some(
                        ba_protocol::farm::ext::ExtCaps::decode_le(&raw)
                            .map_err(anyhow::Error::msg)?,
                    )
                } else {
                    None
                };
                let names = if hostname.is_empty() && label.is_empty() && ext_caps.is_some() {
                    None
                } else {
                    Some((hostname, label))
                };
                (names, ext_caps)
            };
            Message::Caps {
                names,
                ext_caps,
                abi,
                profile,
                device,
                caps_rev,
                credit,
            }
        }
        38 => Message::Bsg1Caps(crate::bsg::Capabilities {
            bsg1_schema_hash: d.hash()?,
            cycles_worker_version: d.u32v()?,
            ocio_hash: d.hash()?,
            gpu: String::from_utf8(d.bytes(MAX_GPU_NAME)?)?,
        }),
        6 => Message::Ping {
            nonce: d.u64v()?,
            active: d.ids(MAX_ACTIVE)?,
        },
        7 => Message::Pong {
            nonce: d.u64v()?,
            active: d.ids(MAX_ACTIVE)?,
        },
        8 => Message::Routes {
            route_hints: d.bytes(MAX_ROUTE_HINTS)?,
        },
        39 => Message::Warming,
        40 => Message::SeedCredit {
            run: d.id()?,
            nonce: d.u64v()?,
            recipient: d.hash()?,
            leaf: d.hash()?,
        },
        41 => Message::SeedBudget {
            nonce: d.u64v()?,
            allowed: match d.u32v()? {
                0 => false,
                1 => true,
                _ => bail!("invalid credit"),
            },
        },
        42 => Message::SeedFallback {
            offer: d.id()?,
            index: d.u32v()?,
            reason: *SeedFailure::ALL
                .get(d.u32v()? as usize)
                .context("invalid fallback")?,
        },
        43 => Message::RemoteRun {
            run: d.id()?,
            offer: d.id()?,
            manifest_sha256: d.hash()?,
            manifest_len: d.u64v()?,
            logical_bytes: d.u64v()?,
        },
        44 => Message::RemoteRunDone {
            offer: d.id()?,
            len: d.u64v()?,
            sha256: d.hash()?,
            chunk_table_root: d.hash()?,
        },
        45 => Message::PullScene {
            run: d.id()?,
            offer: d.id()?,
            manifest_sha256: d.hash()?,
            manifest_len: d.u64v()?,
        },
        46 => Message::OfferRemote {
            run: d.id()?,
            offer: d.id()?,
            manifest_sha256: d.hash()?,
            manifest_len: d.u64v()?,
            recipe_sha256: d.hash()?,
            logical_bytes: d.u64v()?,
            expires_ms: d.u32v()?,
        },
        47 => Message::SimSlice {
            offer: d.id()?,
            attempt: d.id()?,
            manifest_sha256: d.hash()?,
            manifest_len: d.u64v()?,
            logical_bytes: d.u64v()?,
        },
        48 => Message::SimSlicePrepared {
            offer: d.id()?,
            attempt: d.id()?,
            manifest_sha256: d.hash()?,
        },
        49 => Message::ExtFetch {
            req_id: d.id()?,
            offer: d.id()?,
            spec: d.bytes(MAX_BULK_NODE as usize)?,
        },
        50 => Message::ExtReady {
            req_id: d.id()?,
            id: String::from_utf8(d.bytes(MAX_CONTROL_FRAME)?)?,
            version: String::from_utf8(d.bytes(MAX_CONTROL_FRAME)?)?,
            target: String::from_utf8(d.bytes(MAX_CONTROL_FRAME)?)?,
            blake3: d.hash()?,
            len: d.u64v()?,
            manifest_descriptor: d.bytes(MAX_BULK_NODE as usize)?,
        },
        51 => Message::ExtStage {
            run: d.id()?,
            req_id: d.id()?,
            offer: d.id()?,
            id: String::from_utf8(d.bytes(MAX_CONTROL_FRAME)?)?,
            blake3: d.hash()?,
            len: d.u64v()?,
            manifest_descriptor: d.bytes(MAX_BULK_NODE as usize)?,
        },
        52 => Message::ExtStaged {
            req_id: d.id()?,
            blake3: d.hash()?,
            peer_bytes: d.u64v()?,
        },
        53 => Message::SeedChunks {
            run: d.id()?,
            grant: d.bytes(MAX_GRANT)?,
            chunks: d.bytes(MAX_BULK_NODE as usize)?,
        },
        54 => Message::Locality {
            cluster_id: String::from_utf8(d.bytes(crate::locality::MAX_CLUSTER_ID_LEN)?)?,
        },
        10 => Message::Ready {
            lane: d.byte()?,
            caps_rev: d.u64v()?,
            credit: d.byte()?,
        },
        11 => Message::Offer {
            run: d.id()?,
            offer: d.id()?,
            manifest_sha256: d.hash()?,
            manifest_len: d.u64v()?,
            recipe_sha256: d.hash()?,
            logical_bytes: d.u64v()?,
            expires_ms: d.u32v()?,
        },
        30 => Message::Swarm {
            run: d.id()?,
            grant: d.bytes(MAX_GRANT)?,
        },
        31 => Message::PeerBytes {
            offer: d.id()?,
            bytes: d.u64v()?,
        },
        32 => Message::RevokeSwarm { run: d.id()? },
        33 => Message::Seeded {
            offer: d.id()?,
            source: d.hash()?,
            index: d.u32v()?,
            rtt_us: d.u32v()?,
        },
        34 => Message::Cache {
            offer: d.id()?,
            used: d.u64v()?,
            budget: d.u64v()?,
        },
        35 => Message::FlushResult {
            run: d.id()?,
            offer: d.id()?,
            attempt: d.id()?,
            ordinal: d.u32v()?,
            frame: d.i32v()?,
            profile: d.hash()?,
            w: d.u32v()?,
            h: d.u32v()?,
            format: d.byte()?,
            len: d.u64v()?,
            sha256: d.hash()?,
            chunk_table_root: d.hash()?,
            timing_ms: d.u64v()?,
            outbox_remaining: d.u32v()?,
        },
        36 => Message::FlushDiscard {
            attempt: d.id()?,
            ordinal: d.u32v()?,
            reason: reason_from_code(d.u32v()?)?,
        },
        37 => Message::ResumeLease {
            run: d.id()?,
            offer: d.id()?,
            attempt: d.id()?,
            ordinal: d.u32v()?,
            outbox_frames: d.u32v()?,
        },
        29 => Message::Capacity {
            offer: d.id()?,
            quota: match d.u32v()? {
                0 => false,
                1 => true,
                _ => bail!("invalid capacity kind"),
            },
            required: d.u64v()?,
            available: d.u64v()?,
        },
        12 => Message::Decline {
            offer: d.id()?,
            reason: reason_from_code(d.u32v()?)?,
        },
        13 => Message::Need {
            offer: d.id()?,
            kind: kind_from_code(d.u32v()?)?,
            indices: d.u32s(MAX_INDICES)?,
        },
        14 => Message::DataAck {
            transfer: d.id()?,
            hash: d.hash()?,
            status: d.byte()?,
        },
        15 => Message::Prepared {
            offer: d.id()?,
            manifest_sha256: d.hash()?,
            observed_profile: d.hash()?,
        },
        16 => Message::Lease {
            run: d.id()?,
            offer: d.id()?,
            lane: d.byte()?,
            attempt: d.id()?,
            units: d.units()?,
            ttl_ms: d.u32v()?,
        },
        17 => Message::Started {
            attempt: d.id()?,
            profile: d.hash()?,
        },
        18 => Message::Progress {
            attempt: d.id()?,
            stage: d.byte()?,
            ordinal: d.u32v()?,
            elapsed_ms: d.u64v()?,
        },
        19 => Message::Renew {
            attempt: d.id()?,
            ttl_ms: d.u32v()?,
        },
        20 => Message::Result {
            run: d.id()?,
            attempt: d.id()?,
            ordinal: d.u32v()?,
            profile: d.hash()?,
            w: d.u32v()?,
            h: d.u32v()?,
            format: d.byte()?,
            len: d.u64v()?,
            sha256: d.hash()?,
            chunk_table_root: d.hash()?,
            timing_ms: d.u64v()?,
            warning_codes: d.bytes(MAX_WARNING_CODES)?,
        },
        21 => Message::Receive {
            attempt: d.id()?,
            ordinal: d.u32v()?,
            kind: kind_from_code(d.u32v()?)?,
            indices: d.u32s(MAX_INDICES)?,
        },
        22 => Message::Committed {
            attempt: d.id()?,
            ordinal: d.u32v()?,
            sha256: d.hash()?,
        },
        23 => {
            let attempt = d.id()?;
            let reason = reason_from_code(d.u32v()?)?;
            if d.remaining() == 0 {
                Message::Failed { attempt, reason }
            } else {
                Message::FailedDiagnostic {
                    attempt,
                    reason,
                    diagnostic: decode_diagnostic(&mut d)?,
                }
            }
        }
        24 => Message::Yield {
            attempt: d.id()?,
            reason: reason_from_code(d.u32v()?)?,
        },
        25 => Message::Cancel {
            run: d.id()?,
            attempt: d.option_id()?,
        },
        26 => Message::Stopped {
            attempt: d.id()?,
            reason: reason_from_code(d.u32v()?)?,
        },
        27 => Message::Release { offer: d.id()? },
        28 => Message::Error {
            reason: reason_from_code(d.u32v()?)?,
        },
        _ => bail!("control tag {tag} is not in v1"),
    };
    d.finish()?;
    validate(&msg)?;
    Ok(msg)
}

fn device_code(device: Device) -> u8 {
    match device {
        Device::Cpu => 0,
        Device::Optix => 1,
        Device::Cuda => 2,
        Device::Hip => 3,
        Device::Oneapi => 4,
        Device::Metal => 5,
    }
}

fn device_from_code(code: u32) -> Result<Device> {
    Ok(match code {
        0 => Device::Cpu,
        1 => Device::Optix,
        2 => Device::Cuda,
        3 => Device::Hip,
        4 => Device::Oneapi,
        5 => Device::Metal,
        _ => bail!("unknown device code {code}"),
    })
}

fn kind_from_code(code: u32) -> Result<Kind> {
    match code {
        0 => Ok(Kind::Manifest),
        1 => Ok(Kind::Input),
        2 => Ok(Kind::Table),
        3 => Ok(Kind::Output),
        _ => bail!("unknown bulk kind {code}"),
    }
}

fn reason_from_code(code: u32) -> Result<Reason> {
    u8::try_from(code)
        .ok()
        .and_then(Reason::from_code)
        .with_context(|| format!("unknown reason code {code}"))
}

struct Enc {
    buf: Vec<u8>,
}

impl Enc {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }

    fn byte(&mut self, v: u8) {
        self.buf.push(v);
    }

    fn var(&mut self, mut v: u64) {
        while v >= 0x80 {
            self.buf.push((v as u8) | 0x80);
            v >>= 7;
        }
        self.buf.push(v as u8);
    }

    fn u32v(&mut self, v: u32) {
        self.var(u64::from(v));
    }

    fn u64v(&mut self, v: u64) {
        self.var(v);
    }

    fn i32v(&mut self, v: i32) {
        let zig = (v as u32).wrapping_shl(1) ^ ((v >> 31) as u32);
        self.u32v(zig);
    }

    fn raw(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    fn bytes(&mut self, bytes: &[u8]) {
        self.u32v(u32::try_from(bytes.len()).expect("bounded list"));
        self.raw(bytes);
    }

    fn ids(&mut self, ids: &[Id]) {
        self.u32v(u32::try_from(ids.len()).expect("bounded list"));
        for id in ids {
            self.raw(id);
        }
    }

    fn u32s(&mut self, values: &[u32]) {
        self.u32v(u32::try_from(values.len()).expect("bounded list"));
        for &value in values {
            self.u32v(value);
        }
    }

    fn option_id(&mut self, id: Option<Id>) {
        match id {
            None => self.byte(0),
            Some(id) => {
                self.byte(1);
                self.raw(&id);
            }
        }
    }

    fn option_u32(&mut self, value: Option<u32>) {
        match value {
            None => self.byte(0),
            Some(value) => {
                self.byte(1);
                self.u32v(value);
            }
        }
    }
}

struct Dec<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Dec<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| anyhow!("wire body length overflow"))?;
        let buf = self.buf;
        let out = buf
            .get(self.pos..end)
            .ok_or_else(|| anyhow!("wire body truncated"))?;
        self.pos = end;
        Ok(out)
    }

    fn byte(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn var(&mut self) -> Result<u64> {
        let mut value = 0u64;
        for index in 0..10 {
            let byte = self.byte()?;
            if index == 9 && byte & 0xfe != 0 {
                bail!("wire varint overflows u64");
            }
            value |= u64::from(byte & 0x7f) << (index * 7);
            if byte & 0x80 == 0 {
                if index > 0 && byte == 0 {
                    bail!("non-canonical wire varint");
                }
                return Ok(value);
            }
        }
        bail!("wire varint is longer than ten bytes")
    }

    fn u32v(&mut self) -> Result<u32> {
        let value = self.var()?;
        u32::try_from(value).map_err(|_| anyhow!("wire varint {value} exceeds u32"))
    }

    fn u64v(&mut self) -> Result<u64> {
        self.var()
    }

    fn i32v(&mut self) -> Result<i32> {
        let value = self.u32v()?;
        Ok((value >> 1).cast_signed() ^ -((value & 1).cast_signed()))
    }

    fn id(&mut self) -> Result<Id> {
        let mut id = [0u8; 16];
        id.copy_from_slice(self.take(16)?);
        Ok(id)
    }

    fn hash(&mut self) -> Result<Hash> {
        let mut hash = [0u8; 32];
        hash.copy_from_slice(self.take(32)?);
        Ok(hash)
    }

    fn option_tag(&mut self) -> Result<bool> {
        match self.byte()? {
            0 => Ok(false),
            1 => Ok(true),
            tag => bail!("non-canonical option tag {tag}"),
        }
    }

    fn option_id(&mut self) -> Result<Option<Id>> {
        if self.option_tag()? {
            Ok(Some(self.id()?))
        } else {
            Ok(None)
        }
    }

    fn option_u32(&mut self) -> Result<Option<u32>> {
        if self.option_tag()? {
            Ok(Some(self.u32v()?))
        } else {
            Ok(None)
        }
    }

    fn len(&mut self, max: usize) -> Result<usize> {
        let n = self.u32v()? as usize;
        if n > max {
            bail!("wire list of {n} entries exceeds {max}");
        }
        Ok(n)
    }

    fn bytes(&mut self, max: usize) -> Result<Vec<u8>> {
        let n = self.len(max)?;
        Ok(self.take(n)?.to_vec())
    }

    fn ids(&mut self, max: usize) -> Result<Vec<Id>> {
        let n = self.len(max)?;
        if n > self.remaining() / 16 {
            bail!("wire ID list exceeds body length");
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.id()?);
        }
        Ok(out)
    }

    fn u32s(&mut self, max: usize) -> Result<Vec<u32>> {
        let n = self.len(max)?;
        if n > self.remaining() {
            bail!("wire integer list exceeds body length");
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.u32v()?);
        }
        Ok(out)
    }

    fn units(&mut self) -> Result<Vec<Unit>> {
        let n = self.len(MAX_UNITS)?;
        if n.checked_mul(3)
            .is_none_or(|least| least > self.remaining())
        {
            bail!("wire unit list exceeds body length");
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(Unit {
                ordinal: self.u32v()?,
                frame: self.i32v()?,
                recipe_index: self.u32v()?,
            });
        }
        Ok(out)
    }

    fn finish(&self) -> Result<()> {
        if self.remaining() != 0 {
            bail!("wire body has {} trailing bytes", self.remaining());
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use serde::Serialize;
    use std::task::Poll;
    use tokio::io::{AsyncWriteExt, duplex};

    const GOLDEN_PAIR: &str = "111111111111111111111111111111112222222222222222222222222222222222222222222222222222222222222222";
    const GOLDEN_PING: &str = "010133333333333333333333333333333333";
    const GOLDEN_OFFER: &str = "010101010101010101010101010101010202020202020202020202020202020203030303030303030303030303030303030303030303030303030303030303030104040404040404040404040404040404040404040404040404040404040404048001ac02";
    const GOLDEN_STOPPED: &str = "4444444444444444444444444444444407";
    const GOLDEN_BULK: &str = "0101010101010101010101010101010101020202020202020202020202020202020000050505050505050505050505050505050107802006060606060606060606060606060606060606060606060606060606060606060707070707070707070707070707070707070707070707070707070707070707";
    const GOLDEN_PING_FRAME: &str =
        "00000024010600000000000000070000000000000001010133333333333333333333333333333333";

    fn id(seed: u8) -> Id {
        [seed; 16]
    }

    fn hash(seed: u8) -> Hash {
        [seed; 32]
    }

    fn units(from: u32, count: usize) -> Vec<Unit> {
        (0..count)
            .map(|i| Unit {
                ordinal: from + i as u32,
                frame: -12 + i as i32,
                recipe_index: 3,
            })
            .collect()
    }

    fn sample() -> Vec<Message> {
        use Reason::*;
        vec![
            Message::Pair {
                invite_id: id(1),
                token: hash(2),
            },
            Message::Resume {
                client_nonce: id(3),
            },
            Message::Paired {
                heartbeat_ms: 3000,
                lease_ms: 15_000,
                route_hints: vec![1, 2, 3],
            },
            Message::Welcome {
                heartbeat_ms: 3000,
                lease_ms: 15_000,
                route_hints: vec![],
            },
            Message::Caps {
                names: None,
                ext_caps: None,
                abi: hash(4),
                profile: hash(5),
                device: Device::Cuda,
                caps_rev: 7,
                credit: 2,
            },
            Message::Bsg1Caps(crate::bsg::Capabilities {
                bsg1_schema_hash: crate::bsg::SCHEMA_HASH,
                cycles_worker_version: 1,
                ocio_hash: hash(6),
                gpu: "CPU".into(),
            }),
            Message::Ping {
                nonce: 9,
                active: vec![id(6), id(7)],
            },
            Message::Pong {
                nonce: 9,
                active: vec![],
            },
            Message::Swarm {
                run: [2; 16],
                grant: vec![1; 256],
            },
            Message::PeerBytes {
                offer: [3; 16],
                bytes: 7,
            },
            Message::RevokeSwarm { run: [2; 16] },
            Message::Seeded {
                offer: id(2),
                source: hash(7),
                index: 28,
                rtt_us: 7000,
            },
            Message::Cache {
                offer: id(3),
                used: 32,
                budget: 1 << 35,
            },
            Message::FlushResult {
                run: id(40),
                offer: id(41),
                attempt: id(42),
                ordinal: 5,
                frame: 105,
                profile: hash(43),
                w: 1920,
                h: 1080,
                format: FORMAT_PNG,
                len: 123_456,
                sha256: hash(44),
                chunk_table_root: hash(45),
                timing_ms: 900,
                outbox_remaining: 2,
            },
            Message::FlushDiscard {
                attempt: id(42),
                ordinal: 5,
                reason: Cancelled,
            },
            Message::ResumeLease {
                run: id(40),
                offer: id(41),
                attempt: id(42),
                ordinal: 6,
                outbox_frames: 1,
            },
            Message::Routes {
                route_hints: vec![9; 10],
            },
            Message::SeedCredit {
                run: id(1),
                nonce: 12,
                recipient: hash(1),
                leaf: hash(2),
            },
            Message::SeedBudget {
                nonce: 12,
                allowed: true,
            },
            Message::SeedFallback {
                offer: id(9),
                index: 4,
                reason: SeedFailure::Timeout,
            },
            Message::Warming,
            Message::Ready {
                lane: 1,
                caps_rev: 7,
                credit: 3,
            },
            Message::Offer {
                run: id(8),
                offer: id(9),
                manifest_sha256: hash(10),
                manifest_len: 12_345,
                recipe_sha256: hash(11),
                logical_bytes: 6_442_450_944,
                expires_ms: 120_000,
            },
            Message::RemoteRun {
                run: id(8),
                offer: id(9),
                manifest_sha256: hash(10),
                manifest_len: 12_345,
                logical_bytes: 6_442_450_944,
            },
            Message::RemoteRunDone {
                offer: id(9),
                len: 4096,
                sha256: hash(10),
                chunk_table_root: hash(11),
            },
            Message::PullScene {
                run: id(8),
                offer: id(9),
                manifest_sha256: hash(10),
                manifest_len: 12_345,
            },
            Message::OfferRemote {
                run: id(8),
                offer: id(9),
                manifest_sha256: hash(10),
                manifest_len: 12_345,
                recipe_sha256: hash(11),
                logical_bytes: 6_442_450_944,
                expires_ms: 120_000,
            },
            Message::SimSlice {
                offer: id(9),
                attempt: id(21),
                manifest_sha256: hash(10),
                manifest_len: 4_096,
                logical_bytes: 19_000_000,
            },
            Message::SimSlicePrepared {
                offer: id(9),
                attempt: id(21),
                manifest_sha256: hash(10),
            },
            Message::ExtFetch {
                req_id: id(50),
                offer: id(9),
                spec: vec![1, 2, 3, 4],
            },
            Message::ExtReady {
                req_id: id(50),
                id: "baku.test_ext".into(),
                version: "1.0.0".into(),
                target: "linux-x86_64".into(),
                blake3: hash(51),
                len: 4_096,
                manifest_descriptor: vec![5; 64],
            },
            Message::ExtStage {
                run: id(8),
                req_id: id(50),
                offer: id(9),
                id: "baku.test_ext".into(),
                blake3: hash(51),
                len: 4_096,
                manifest_descriptor: vec![5; 64],
            },
            Message::ExtStaged {
                req_id: id(50),
                blake3: hash(51),
                peer_bytes: 4_096,
            },
            Message::SeedChunks {
                run: id(52),
                grant: vec![6; 128],
                chunks: vec![7; 128],
            },
            Message::Locality {
                cluster_id: "cloud:runpod:us-ks-2".into(),
            },
            Message::Decline {
                offer: id(12),
                reason: AbiMismatch,
            },
            Message::Need {
                offer: id(13),
                kind: Kind::Manifest,
                indices: vec![0],
            },
            Message::DataAck {
                transfer: id(14),
                hash: hash(15),
                status: 0,
            },
            Message::Prepared {
                offer: id(16),
                manifest_sha256: hash(17),
                observed_profile: hash(18),
            },
            Message::Lease {
                run: id(19),
                offer: id(20),
                lane: 2,
                attempt: id(21),
                units: units(41, 4),
                ttl_ms: 15_000,
            },
            Message::Started {
                attempt: id(22),
                profile: hash(23),
            },
            Message::Progress {
                attempt: id(24),
                stage: 2,
                ordinal: 42,
                elapsed_ms: 6_789,
            },
            Message::Renew {
                attempt: id(25),
                ttl_ms: 15_000,
            },
            Message::Result {
                run: id(26),
                attempt: id(27),
                ordinal: 43,
                profile: hash(28),
                w: 1920,
                h: 1080,
                format: FORMAT_PNG,
                len: 4_321_000,
                sha256: hash(29),
                chunk_table_root: hash(30),
                timing_ms: 2_700,
                warning_codes: vec![7, 9],
            },
            Message::Receive {
                attempt: id(31),
                ordinal: 43,
                kind: Kind::Table,
                indices: vec![0, 1],
            },
            Message::Committed {
                attempt: id(32),
                ordinal: 43,
                sha256: hash(33),
            },
            Message::Failed {
                attempt: id(34),
                reason: Failed,
            },
            Message::Yield {
                attempt: id(35),
                reason: LocalPriority,
            },
            Message::Cancel {
                run: id(36),
                attempt: None,
            },
            Message::Stopped {
                attempt: id(37),
                reason: Cancelled,
            },
            Message::Release { offer: id(38) },
            Message::Capacity {
                offer: id(39),
                quota: true,
                required: 1 << 34,
                available: 1 << 29,
            },
            Message::Error {
                reason: RelayBudget,
            },
        ]
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    fn unhex(text: &str) -> Vec<u8> {
        assert_eq!(text.len() % 2, 0, "odd hex");
        (0..text.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&text[i..i + 2], 16).expect("hex"))
            .collect()
    }

    fn frame(tag: u8, version: u8, epoch: u64, seq: u64, body: &[u8]) -> Vec<u8> {
        let total = FRAME_HEADER_LEN + body.len();
        let mut out = Vec::new();
        out.extend_from_slice(&(total as u32).to_be_bytes());
        out.push(version);
        out.push(tag);
        out.extend_from_slice(&epoch.to_be_bytes());
        out.extend_from_slice(&seq.to_be_bytes());
        out.extend_from_slice(body);
        out
    }

    async fn feed(reader: &mut Reader, bytes: &[u8]) -> Result<(u64, Message)> {
        let (mut tx, mut rx) = duplex(1 << 17);
        tx.write_all(bytes).await.context("test write")?;
        drop(tx);
        reader.recv(&mut rx).await
    }

    #[derive(Default)]
    struct Collect {
        bytes: Vec<u8>,
    }

    impl AsyncWrite for Collect {
        fn poll_write(
            mut self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
            buf: &[u8],
        ) -> Poll<std::io::Result<usize>> {
            self.bytes.extend_from_slice(buf);
            Poll::Ready(Ok(buf.len()))
        }

        fn poll_flush(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> Poll<std::io::Result<()>> {
            Poll::Ready(Ok(()))
        }

        fn poll_shutdown(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> Poll<std::io::Result<()>> {
            Poll::Ready(Ok(()))
        }
    }

    #[test]
    fn caps_ext_caps_suffix_roundtrips() {
        for names in [None, Some(("node-1".to_owned(), "linux".to_owned()))] {
            let msg = Message::Caps {
                names,
                ext_caps: Some(ba_protocol::farm::ext::ExtCaps {
                    target: "linux-x86_64".into(),
                    has_blood: true,
                    installed: vec![ba_protocol::farm::ext::InstalledExt {
                        id: "baku.test_ext".into(),
                        version: "1.0.0".into(),
                        blake3: hash(9),
                    }],
                }),
                abi: hash(4),
                profile: hash(5),
                device: Device::Optix,
                caps_rev: 1,
                credit: 0,
            };
            let body = encode_body(&msg).expect("encode");
            let decoded = decode_body(msg.tag(), &body).expect("decode");
            assert_eq!(decoded, msg);
        }
    }

    #[test]
    fn tag_map_is_gap_free_and_named() {
        let mut seen = vec![];
        for msg in sample() {
            let tag = msg.tag();
            assert_eq!(tag_name(tag), Some(msg.name()));
            assert!(
                seen.iter().all(|&other| other != tag),
                "duplicate tag {tag}"
            );
            seen.push(tag);
        }
        seen.sort_unstable();
        assert_eq!(seen, (1..=54).filter(|tag| *tag != 9).collect::<Vec<u8>>());
        assert_eq!(tag_name(0), None);
        assert_eq!(tag_name(9), None);
        assert_eq!(tag_name(55), None);
    }

    #[test]
    fn failed_frames_only_accept_known_reason_codes() {
        for code in 0..=u8::MAX {
            let mut body = vec![0; 16];
            if code < 128 {
                body.push(code);
            } else {
                body.extend([code, 1]);
            }
            let decoded = decode_body(23, &body);
            if matches!(code, 0..=12 | 80..=94) {
                let Message::Failed { reason, .. } = decoded.unwrap() else {
                    panic!("wrong frame")
                };
                assert_eq!(reason.code(), code);
                assert_eq!(
                    reason.render_failure().is_some(),
                    matches!(code, 3 | 80..=94)
                );
                assert_eq!(
                    encode_body(&Message::Failed {
                        attempt: [0; 16],
                        reason,
                    })
                    .unwrap(),
                    body
                );
            } else {
                assert!(decoded.is_err(), "unexpected reason {code}");
            }
        }
    }

    #[test]
    fn failed_diagnostic_suffix_is_optional_and_preserves_full_stderr() {
        let raw = concat!(
            "CUDA error: out of memory at /in/scene.blend (OPTIX_ERROR_LAUNCH_FAILED)\n",
            "Stack backtrace:\n",
            "   0: ba_daemon::farm::child::serve\n",
            "             at crates/ba-daemon/src/farm/child.rs:585:10",
        );
        let diagnostic = RenderChildDiagnostic::new(Some(89), None, raw.as_bytes());
        let full = Message::FailedDiagnostic {
            attempt: id(44),
            reason: Reason::CyclesRender,
            diagnostic: diagnostic.clone(),
        };
        let body = encode_body(&full).expect("encode diagnostic");
        let decoded = decode_body(23, &body).expect("decode diagnostic");
        assert_eq!(decoded, full);
        if let Message::FailedDiagnostic { diagnostic, .. } = decoded {
            assert_eq!(diagnostic.stderr(), raw);
        }

        // Large multi-line stack traces (> 64 KiB) round-trip without truncation.
        let large_stderr = "frame trace line\n".repeat(8_000);
        let large = Message::FailedDiagnostic {
            attempt: id(44),
            reason: Reason::RenderCrash,
            diagnostic: RenderChildDiagnostic::new(None, Some(11), large_stderr.as_bytes()),
        };
        let large_body = encode_body(&large).expect("encode large diagnostic");
        assert_eq!(decode_body(23, &large_body).expect("decode large"), large);

        // A legacy body without the optional suffix still decodes unchanged.
        let legacy = encode_body(&Message::Failed {
            attempt: id(44),
            reason: Reason::Kernels,
        })
        .expect("encode legacy");
        assert_eq!(
            decode_body(23, &legacy).expect("decode legacy"),
            Message::Failed {
                attempt: id(44),
                reason: Reason::Kernels,
            }
        );
        assert_eq!(legacy.len(), 16 + 1);

        // Malformed suffix invariants are rejected: both statuses, invalid
        // signal, truncated stderr length and invalid UTF-8.
        let mut both = Enc::new();
        both.raw(&[0; 16]);
        both.u32v(u32::from(Reason::RenderCrash.code()));
        both.option_u32(Some(1));
        both.option_u32(Some(11));
        both.u32v(0);
        assert!(decode_body(23, &both.buf).is_err());

        let mut bad_signal = Enc::new();
        bad_signal.raw(&[0; 16]);
        bad_signal.u32v(u32::from(Reason::RenderCrash.code()));
        bad_signal.option_u32(None);
        bad_signal.option_u32(Some(0));
        bad_signal.u32v(0);
        assert!(decode_body(23, &bad_signal.buf).is_err());

        let mut truncated = Enc::new();
        truncated.raw(&[0; 16]);
        truncated.u32v(u32::from(Reason::RenderCrash.code()));
        truncated.option_u32(None);
        truncated.option_u32(None);
        truncated.u32v(100);
        assert!(decode_body(23, &truncated.buf).is_err());

        let mut bad_utf8 = Enc::new();
        bad_utf8.raw(&[0; 16]);
        bad_utf8.u32v(u32::from(Reason::RenderCrash.code()));
        bad_utf8.option_u32(None);
        bad_utf8.option_u32(Some(11));
        bad_utf8.bytes(&[0xff, 0xfe]);
        assert!(decode_body(23, &bad_utf8.buf).is_err());
    }

    #[test]
    fn every_message_roundtrips() {
        for msg in sample() {
            let body = encode_body(&msg).expect("encode");
            assert!(body.len() <= MAX_CONTROL_FRAME - FRAME_HEADER_LEN);
            assert_eq!(decode_body(msg.tag(), &body).expect("decode"), msg);
        }
        for reason in [
            SeedFailure::NotFound,
            SeedFailure::Unauthorized,
            SeedFailure::RelayBudget,
        ] {
            let msg = Message::SeedFallback {
                offer: id(9),
                index: 4,
                reason,
            };
            let body = encode_body(&msg).expect("encode");
            assert_eq!(decode_body(msg.tag(), &body).expect("decode"), msg);
        }
    }

    #[test]
    fn bsg1_caps_body_is_canonical_and_validated() {
        let caps = crate::bsg::Capabilities {
            bsg1_schema_hash: crate::bsg::SCHEMA_HASH,
            cycles_worker_version: 1,
            ocio_hash: hash(6),
            gpu: "CPU".into(),
        };
        let body = encode_body(&Message::Bsg1Caps(caps.clone())).expect("encode");
        let mut expected = Vec::new();
        expected.extend_from_slice(&crate::bsg::SCHEMA_HASH);
        expected.push(1);
        expected.extend_from_slice(&hash(6));
        expected.push(3);
        expected.extend_from_slice(b"CPU");
        assert_eq!(body, expected);
        assert_eq!(
            decode_body(38, &body).expect("decode"),
            Message::Bsg1Caps(caps.clone())
        );
        // Trailing bytes are never accepted.
        let mut trailing = body.clone();
        trailing.push(0);
        assert!(decode_body(38, &trailing).is_err());

        // Invalid capabilities are rejected before encoding and after decoding.
        let mut bad = caps;
        bad.gpu = "BOGUS".into();
        assert!(encode_body(&Message::Bsg1Caps(bad)).is_err());
        let mut e = Enc::new();
        e.raw(&crate::bsg::SCHEMA_HASH);
        e.u32v(1);
        e.raw(&hash(6));
        e.bytes(b"BOGUS");
        assert!(decode_body(38, &e.buf).is_err());
    }

    #[test]
    fn codec_matches_postcard() {
        #[derive(Serialize)]
        struct PingMirror {
            nonce: u64,
            active: Vec<[u8; 16]>,
        }
        #[derive(Serialize)]
        struct OfferMirror {
            run: [u8; 16],
            offer: [u8; 16],
            manifest_sha256: [u8; 32],
            manifest_len: u64,
            recipe_sha256: [u8; 32],
            logical_bytes: u64,
            expires_ms: u32,
        }
        #[derive(Serialize)]
        struct LeaseMirror {
            run: [u8; 16],
            offer: [u8; 16],
            lane: u8,
            attempt: [u8; 16],
            units: Vec<Unit>,
            ttl_ms: u32,
        }
        #[derive(Serialize)]
        struct ResultMirror {
            run: [u8; 16],
            attempt: [u8; 16],
            ordinal: u32,
            profile: [u8; 32],
            w: u32,
            h: u32,
            format: u8,
            len: u64,
            sha256: [u8; 32],
            chunk_table_root: [u8; 32],
            timing_ms: u64,
            warning_codes: Vec<u8>,
        }
        #[derive(Serialize)]
        struct CapsMirror {
            abi: [u8; 32],
            profile: [u8; 32],
            device: u8,
            caps_rev: u64,
            credit: u8,
        }
        #[derive(Serialize)]
        struct BulkMirror {
            epoch: u64,
            run: [u8; 16],
            offer: [u8; 16],
            attempt: Option<[u8; 16]>,
            ordinal: Option<u32>,
            transfer_id: [u8; 16],
            kind: u8,
            index: u32,
            len: u32,
            sha256: [u8; 32],
            blake3: [u8; 32],
        }

        for (msg, mirror) in [
            (
                Message::Ping {
                    nonce: 9,
                    active: vec![id(6), id(7)],
                },
                postcard::to_allocvec(&PingMirror {
                    nonce: 9,
                    active: vec![id(6), id(7)],
                }),
            ),
            (
                Message::Offer {
                    run: id(8),
                    offer: id(9),
                    manifest_sha256: hash(10),
                    manifest_len: 12_345,
                    recipe_sha256: hash(11),
                    logical_bytes: 6_442_450_944,
                    expires_ms: 120_000,
                },
                postcard::to_allocvec(&OfferMirror {
                    run: id(8),
                    offer: id(9),
                    manifest_sha256: hash(10),
                    manifest_len: 12_345,
                    recipe_sha256: hash(11),
                    logical_bytes: 6_442_450_944,
                    expires_ms: 120_000,
                }),
            ),
            (
                Message::Lease {
                    run: id(19),
                    offer: id(20),
                    lane: 2,
                    attempt: id(21),
                    units: units(41, 4),
                    ttl_ms: 15_000,
                },
                postcard::to_allocvec(&LeaseMirror {
                    run: id(19),
                    offer: id(20),
                    lane: 2,
                    attempt: id(21),
                    units: units(41, 4),
                    ttl_ms: 15_000,
                }),
            ),
            (
                Message::Result {
                    run: id(26),
                    attempt: id(27),
                    ordinal: 43,
                    profile: hash(28),
                    w: 1920,
                    h: 1080,
                    format: FORMAT_PNG,
                    len: 4_321_000,
                    sha256: hash(29),
                    chunk_table_root: hash(30),
                    timing_ms: 2_700,
                    warning_codes: vec![7, 9],
                },
                postcard::to_allocvec(&ResultMirror {
                    run: id(26),
                    attempt: id(27),
                    ordinal: 43,
                    profile: hash(28),
                    w: 1920,
                    h: 1080,
                    format: FORMAT_PNG,
                    len: 4_321_000,
                    sha256: hash(29),
                    chunk_table_root: hash(30),
                    timing_ms: 2_700,
                    warning_codes: vec![7, 9],
                }),
            ),
            (
                Message::Caps {
                    names: None,
                    ext_caps: None,
                    abi: hash(4),
                    profile: hash(5),
                    device: Device::Cuda,
                    caps_rev: 7,
                    credit: 2,
                },
                postcard::to_allocvec(&CapsMirror {
                    abi: hash(4),
                    profile: hash(5),
                    device: device_code(Device::Cuda),
                    caps_rev: 7,
                    credit: 2,
                }),
            ),
        ] {
            assert_eq!(
                encode_body(&msg).unwrap(),
                mirror.unwrap(),
                "{}",
                msg.name()
            );
        }

        for device in [
            Device::Cpu,
            Device::Optix,
            Device::Cuda,
            Device::Hip,
            Device::Oneapi,
            Device::Metal,
        ] {
            assert_eq!(
                postcard::to_allocvec(&device).unwrap(),
                vec![device_code(device)],
                "{device:?}"
            );
        }

        let bulk = Bulk {
            epoch: 1,
            run: id(1),
            offer: id(2),
            attempt: Some(id(3)),
            ordinal: Some(4),
            transfer_id: id(5),
            kind: Kind::Output,
            index: 6,
            len: 1024,
            sha256: hash(6),
            blake3: hash(7),
        };
        let mirror = postcard::to_allocvec(&BulkMirror {
            epoch: bulk.epoch,
            run: bulk.run,
            offer: bulk.offer,
            attempt: bulk.attempt,
            ordinal: bulk.ordinal,
            transfer_id: bulk.transfer_id,
            kind: bulk.kind.code(),
            index: bulk.index,
            len: bulk.len,
            sha256: bulk.sha256,
            blake3: bulk.blake3,
        });
        assert_eq!(encode_bulk(&bulk).unwrap(), mirror.unwrap());
    }

    fn golden_ping() -> Message {
        Message::Ping {
            nonce: 1,
            active: vec![id(0x33)],
        }
    }

    fn golden_offer() -> Message {
        Message::Offer {
            run: id(1),
            offer: id(2),
            manifest_sha256: hash(3),
            manifest_len: 1,
            recipe_sha256: hash(4),
            logical_bytes: 128,
            expires_ms: 300,
        }
    }

    fn golden_bulk() -> Bulk {
        Bulk {
            epoch: 1,
            run: id(1),
            offer: id(2),
            attempt: None,
            ordinal: None,
            transfer_id: id(5),
            kind: Kind::Input,
            index: 7,
            len: 4096,
            sha256: hash(6),
            blake3: hash(7),
        }
    }

    #[tokio::test]
    async fn golden_vectors() {
        let pair = Message::Pair {
            invite_id: id(0x11),
            token: hash(0x22),
        };
        assert_eq!(hex(&encode_body(&pair).unwrap()), GOLDEN_PAIR);
        assert_eq!(hex(&encode_body(&golden_ping()).unwrap()), GOLDEN_PING);
        assert_eq!(hex(&encode_body(&golden_offer()).unwrap()), GOLDEN_OFFER);
        assert_eq!(
            hex(&encode_body(&Message::Error {
                reason: Reason::Cancelled
            })
            .unwrap()),
            "00"
        );
        let stopped = Message::Stopped {
            attempt: id(0x44),
            reason: Reason::Timeout,
        };
        assert_eq!(hex(&encode_body(&stopped).unwrap()), GOLDEN_STOPPED);
        assert_eq!(hex(&encode_bulk(&golden_bulk()).unwrap()), GOLDEN_BULK);

        let mut sink = Collect::default();
        let mut writer = Writer::new();
        writer.set_epoch(7);
        assert_eq!(writer.send(&mut sink, &golden_ping()).await.unwrap(), 1);
        assert_eq!(hex(&sink.bytes), GOLDEN_PING_FRAME);

        let mut reader = Reader::new();
        reader.set_epoch(7);
        let (seq, msg) = feed(&mut reader, &unhex(GOLDEN_PING_FRAME)).await.unwrap();
        assert_eq!((seq, reader.seq(), reader.epoch()), (1, 2, 7));
        assert_eq!(msg, golden_ping());
    }

    #[test]
    fn hostile_bodies_are_rejected() {
        // A varint whose final byte is zero is not canonical.
        assert!(decode_body(6, &[0x80, 0x00, 0x00]).is_err());
        // A u32 varint with five significant bytes overflows.
        let mut need = vec![0u8; 16];
        need.push(0);
        need.push(1);
        need.extend_from_slice(&[0xff, 0xff, 0xff, 0xff, 0x1f]);
        assert!(decode_body(13, &need).is_err());
        // Declared list lengths are capped before allocation.
        assert!(decode_body(6, &[0x01, 0xff, 0xff, 0xff, 0xff, 0x0f]).is_err());
        assert!(decode_body(8, &[0xff, 0xff, 0xff, 0xff, 0x0f]).is_err());
        let mut need = vec![0u8; 16];
        need.push(0);
        need.extend_from_slice(&[0xff, 0xff, 0xff, 0xff, 0x0f]);
        assert!(decode_body(13, &need).is_err());
        // Truncated fixed-width payloads.
        assert!(decode_body(14, &[0u8; 47]).is_err());
        // Unknown enum codes have no permissive fallback.
        let mut decline = vec![0u8; 16];
        decline.push(13);
        assert!(decode_body(12, &decline).is_err());
        let mut need = vec![0u8; 16];
        need.push(9);
        need.push(1);
        assert!(decode_body(13, &need).is_err());
        assert!(decode_body(28, &[13]).is_err());
        let mut caps = vec![0u8; 64];
        caps.push(6);
        assert!(decode_body(5, &caps).is_err());
        // Options are exactly 0 or 1.
        let mut cancel = vec![0u8; 16];
        cancel.push(2);
        assert!(decode_body(25, &cancel).is_err());
        // Trailing bytes are never ignored.
        assert!(decode_body(28, &[0x00, 0x00]).is_err());

        fn result_body(w: &[u8], h: &[u8], len_varint: &[u8], warnings: &[u8]) -> Vec<u8> {
            let mut body = vec![0u8; 16];
            body.extend_from_slice(&[0u8; 16]);
            body.push(1);
            body.extend_from_slice(&[0u8; 32]);
            body.extend_from_slice(w);
            body.extend_from_slice(h);
            body.push(0);
            body.extend_from_slice(len_varint);
            body.extend_from_slice(&[0u8; 32]);
            body.extend_from_slice(&[0u8; 32]);
            body.push(0);
            body.extend_from_slice(warnings);
            body
        }

        // A large nonzero image shape is representable on the wire.
        let square = [0x80, 0x80, 0x04];
        assert!(decode_body(20, &result_body(&square, &square, &[1], &[0])).is_ok());
        // A warning list may not claim more entries than the cap.
        let huge = [0xff, 0xff, 0xff, 0xff, 0x0f];
        assert!(decode_body(20, &result_body(&[1], &[1], &[1], &huge)).is_err());
        // Malformed length varints must still fail.
        assert!(decode_body(20, &result_body(&[1], &[1], &[0xff; 10], &[0])).is_err());

        // A lease with a gap is not a contiguous physical chunk.
        let lease = Message::Lease {
            run: id(1),
            offer: id(2),
            lane: 0,
            attempt: id(3),
            units: vec![
                Unit {
                    ordinal: 1,
                    frame: 1,
                    recipe_index: 0,
                },
                Unit {
                    ordinal: 3,
                    frame: 3,
                    recipe_index: 0,
                },
            ],
            ttl_ms: 15_000,
        };
        assert!(encode_body(&lease).is_err());
        // Empty request lists and zero-length results are meaningless.
        assert!(
            encode_body(&Message::Need {
                offer: id(1),
                kind: Kind::Table,
                indices: vec![]
            })
            .is_err()
        );
        assert!(
            encode_body(&Message::Result {
                run: id(1),
                attempt: id(2),
                ordinal: 0,
                profile: hash(3),
                w: 1,
                h: 1,
                format: FORMAT_PNG,
                len: 0,
                sha256: hash(4),
                chunk_table_root: hash(5),
                timing_ms: 1,
                warning_codes: vec![],
            })
            .is_err()
        );
        // Route hints are bounded.
        assert!(
            encode_body(&Message::Routes {
                route_hints: vec![0; MAX_ROUTE_HINTS + 1]
            })
            .is_err()
        );
        // Heartbeats and leases must carry a working interval.
        assert!(
            encode_body(&Message::Renew {
                attempt: id(1),
                ttl_ms: 0
            })
            .is_err()
        );
        assert!(
            encode_body(&Message::Welcome {
                heartbeat_ms: 0,
                lease_ms: 1,
                route_hints: vec![]
            })
            .is_err()
        );
        // An offer without a manifest cannot be staged.
        let empty_offer = Message::Offer {
            run: id(1),
            offer: id(2),
            manifest_sha256: hash(3),
            manifest_len: 0,
            recipe_sha256: hash(4),
            logical_bytes: 0,
            expires_ms: 1,
        };
        assert!(encode_body(&empty_offer).is_err());
    }

    #[tokio::test]
    async fn hostile_frames_are_rejected() {
        for prefix in [0u32, 1, 17, 65_537, u32::MAX] {
            assert!(
                feed(&mut Reader::new(), &prefix.to_be_bytes())
                    .await
                    .is_err(),
                "{prefix}"
            );
        }
        // A truncated payload never reaches the decoder.
        let short = frame(6, VERSION, 0, 1, &[0, 0, 0]);
        assert!(feed(&mut Reader::new(), &short).await.is_err());
        // Unknown versions and tags.
        assert!(
            feed(&mut Reader::new(), &frame(6, 2, 0, 1, &[0, 0, 0]))
                .await
                .is_err()
        );
        assert!(
            feed(&mut Reader::new(), &frame(9, VERSION, 0, 1, &[]))
                .await
                .is_err()
        );
        assert!(
            feed(&mut Reader::new(), &frame(0, VERSION, 0, 1, &[]))
                .await
                .is_err()
        );
        assert!(
            feed(&mut Reader::new(), &frame(29, VERSION, 0, 1, &[]))
                .await
                .is_err()
        );
        // Sequence continuity is exact.
        assert!(
            feed(&mut Reader::new(), &frame(2, VERSION, 0, 2, &[0u8; 16]))
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn epoch_rules_are_enforced() {
        let ping = encode_body(&golden_ping()).unwrap();
        let welcome = encode_body(&Message::Welcome {
            heartbeat_ms: 3000,
            lease_ms: 15_000,
            route_hints: vec![],
        })
        .unwrap();

        // The initial request uses epoch zero, at sequence one, once.
        assert!(
            feed(&mut Reader::new(), &frame(2, VERSION, 4, 1, &[0u8; 16]))
                .await
                .is_err()
        );
        let mut reader = Reader::new();
        feed(&mut reader, &frame(2, VERSION, 0, 1, &[0u8; 16]))
            .await
            .unwrap();
        assert!(
            feed(&mut reader, &frame(2, VERSION, 0, 2, &[0u8; 16]))
                .await
                .is_err()
        );
        // A worker frame before epoch assignment or with a stale epoch is refused.
        assert!(
            feed(&mut reader, &frame(6, VERSION, 0, 2, &ping))
                .await
                .is_err()
        );
        reader.set_epoch(5);
        assert!(
            feed(&mut reader, &frame(6, VERSION, 6, 2, &ping))
                .await
                .is_err()
        );
        assert!(
            feed(&mut reader, &frame(6, VERSION, 5, 2, &ping))
                .await
                .is_ok()
        );

        // Welcome adopts a nonzero epoch at sequence one only.
        assert!(
            feed(&mut Reader::new(), &frame(4, VERSION, 0, 1, &welcome))
                .await
                .is_err()
        );
        let mut worker = Reader::new();
        assert!(
            feed(&mut worker, &frame(4, VERSION, 9, 1, &welcome))
                .await
                .is_ok()
        );
        assert_eq!(worker.epoch(), 9);
        assert!(
            feed(&mut worker, &frame(4, VERSION, 10, 2, &welcome))
                .await
                .is_err()
        );
        assert!(
            feed(&mut Reader::new(), &frame(4, VERSION, 9, 2, &welcome))
                .await
                .is_err()
        );

        // Writers mirror the same rules.
        let mut sink = Collect::default();
        let mut writer = Writer::new();
        assert!(
            writer
                .send(
                    &mut sink,
                    &Message::Caps {
                        names: None,
                        ext_caps: None,
                        abi: hash(1),
                        profile: hash(2),
                        device: Device::Cpu,
                        caps_rev: 1,
                        credit: 0,
                    },
                )
                .await
                .is_err()
        );
        assert!(
            writer
                .send(
                    &mut sink,
                    &Message::Resume {
                        client_nonce: id(1)
                    }
                )
                .await
                .is_ok()
        );
        assert!(
            writer
                .send(
                    &mut sink,
                    &Message::Resume {
                        client_nonce: id(2)
                    }
                )
                .await
                .is_err()
        );
        writer.set_epoch(3);
        assert!(
            writer
                .send(
                    &mut sink,
                    &Message::Pong {
                        nonce: 1,
                        active: vec![]
                    }
                )
                .await
                .is_ok()
        );
        assert_eq!(writer.seq(), 3);
        let mut sink = Collect::default();
        let mut writer = Writer::new();
        let welcome = Message::Welcome {
            heartbeat_ms: 1,
            lease_ms: 1,
            route_hints: vec![],
        };
        assert!(writer.send(&mut sink, &welcome).await.is_err());
        writer.set_epoch(0);
        assert!(
            writer
                .send(
                    &mut sink,
                    &Message::Ping {
                        nonce: 0,
                        active: vec![]
                    }
                )
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn bulk_headers_roundtrip_and_are_bounded() {
        let b = Bulk {
            epoch: 3,
            run: id(1),
            offer: id(2),
            attempt: Some(id(3)),
            ordinal: Some(9),
            transfer_id: id(4),
            kind: Kind::Output,
            index: 5,
            len: MAX_BULK_LEAF,
            sha256: hash(6),
            blake3: hash(7),
        };
        let (mut tx, mut rx) = duplex(1024);
        write_bulk_header(&mut tx, &b).await.unwrap();
        assert_eq!(read_bulk_header(&mut rx).await.unwrap(), b);

        // An offer-level header has no attempt or ordinal.
        let manifest = Bulk {
            attempt: None,
            ordinal: None,
            kind: Kind::Manifest,
            len: 1,
            ..b
        };
        let (mut tx, mut rx) = duplex(1024);
        write_bulk_header(&mut tx, &manifest).await.unwrap();
        assert_eq!(read_bulk_header(&mut rx).await.unwrap(), manifest);

        // Length caps are enforced by kind, on both sides.
        let over_node = Bulk {
            attempt: None,
            ordinal: None,
            kind: Kind::Table,
            len: MAX_BULK_NODE + 1,
            ..b
        };
        assert!(encode_bulk(&over_node).is_err());
        let over_leaf = Bulk {
            kind: Kind::Input,
            len: MAX_BULK_LEAF + 1,
            attempt: None,
            ordinal: None,
            ..b
        };
        assert!(encode_bulk(&over_leaf).is_err());
        assert!(encode_bulk(&Bulk { len: 0, ..b }).is_err());
        assert!(encode_bulk(&Bulk { epoch: 0, ..b }).is_err());
        assert!(encode_bulk(&Bulk { ordinal: None, ..b }).is_err());

        // Hostile header lengths and bodies.
        let (mut tx, mut rx) = duplex(1024);
        tx.write_all(&0u32.to_be_bytes()).await.unwrap();
        assert!(read_bulk_header(&mut rx).await.is_err());
        let (mut tx, mut rx) = duplex(2048);
        tx.write_all(&(MAX_BULK_HEADER as u32 + 1).to_be_bytes())
            .await
            .unwrap();
        assert!(read_bulk_header(&mut rx).await.is_err());

        let body = encode_bulk(&b).unwrap();
        assert!(decode_bulk(&body[..body.len() - 1]).is_err());
        let mut body = encode_bulk(&manifest).unwrap();
        body.push(0);
        assert!(decode_bulk(&body).is_err());
        let mut body = encode_bulk(&manifest).unwrap();
        body[51] = 4;
        assert!(decode_bulk(&body).is_err());
    }
}
