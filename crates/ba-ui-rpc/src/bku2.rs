//! `BKU2` priority-chunked multiplexed binary session protocol over `BSG1` + `.bmot` v1 + `ba-farm`.
//!
//! Zero JSON on the wire or hot path. All multi-byte integers and IEEE-754 floats are packed
//! little-endian; floats must be finite (`NaN` / `Inf` rejected fail-closed).
//!
//! # 12-Byte Priority Chunk Header (packed little-endian, both directions)
//! - `[0]`     `frame_kind : u8`  (`1=Hello..=8=Reply`)
//! - `[1]`     `prio       : u8`  (`100=Control, 80=Interactive, 40=Output, 10=Bulk`)
//! - `[2]`     `chunk_flags: u8`  (`0x01=FIRST, 0x02=LAST, 0x04=HAS_SCM_FD`)
//! - `[3]`     `lane       : u8`  (`0=Control, 1=Interactive, 2=Output, 3=Bulk`)
//! - `[4..8]`  `stream_id  : u32` (LE monotonic per-direction transfer id)
//! - `[8..12]` `chunk_len  : u32` (LE payload bytes in this chunk; `Bulk` lane `<= 65536` bytes)

use crate::binary::{self, AnimTrack, BinVal, Delta};
use std::collections::{BTreeMap, VecDeque};
use std::io::{self, Read, Write};
use std::sync::Arc;

#[cfg(unix)]
use std::os::fd::{AsRawFd, BorrowedFd, FromRawFd, OwnedFd, RawFd};

/// 4-byte connection preface selecting the persistent multiplexed `BKU2` protocol.
pub const MAGIC: [u8; 4] = *b"BKU2";

/// Protocol version carried in [`Hello::proto`].
pub const PROTO_VERSION: u32 = 2;

/// Exact 32-byte wire schema fingerprint carried in [`Hello::schema_hash`].
pub const SCHEMA_HASH: [u8; 32] = *b"BKU2_BSG1_BMOT1_V2_SCHEMA_000001";

/// Default inline payload threshold (`32 KiB`).
pub const DEFAULT_INLINE_LIMIT: u32 = 32_768;

/// Default initial flow-control credit (`16 MiB`).
pub const DEFAULT_CREDIT_BYTES: u64 = 16 * 1024 * 1024;

/// Fixed byte width of every priority chunk header.
pub const CHUNK_HEADER_LEN: usize = 12;

/// Maximum payload bytes per chunk on the `Bulk` lane (`64 KiB`), guaranteeing `< 100 us`
/// preemption by `Control` and `Interactive` lanes.
pub const BULK_MAX_CHUNK_LEN: usize = 65_536;

/// Maximum reassembled frame size (`128 MiB` + `4 MiB` metadata).
pub const MAX_FRAME_BYTES: usize = ba_protocol::watch::HEADER + ba_protocol::watch::TOTAL;

/// Maximum single chunk size on non-Bulk lanes (`16 MiB`).
pub const MAX_NON_BULK_CHUNK_LEN: usize = 16 * 1024 * 1024;

const MAX_COUNT: usize = 65_536;
const MAX_ITEMS: usize = 262_144;
const MAX_INFLIGHT_STREAMS: usize = 64;

/// Capability flags negotiated in [`Hello::caps`].
pub const CAP_REGION_FD: u32 = 0x01;
pub const CAP_POOL_SLOT: u32 = 0x02;
pub const CAP_BMOT_CHUNKS: u32 = 0x04;
pub const CAP_BSG1_SLABS: u32 = 0x08;
pub const ALL_REMOTE_CAPS: u32 = CAP_BMOT_CHUNKS | CAP_BSG1_SLABS;
pub const ALL_LOCAL_CAPS: u32 = CAP_REGION_FD | CAP_POOL_SLOT | CAP_BMOT_CHUNKS | CAP_BSG1_SLABS;

/// Priority constants (`ChunkHeader::prio`).
pub const PRIO_CONTROL: u8 = 100;
pub const PRIO_INTERACTIVE: u8 = 80;
pub const PRIO_OUTPUT: u8 = 40;
pub const PRIO_BULK: u8 = 10;

/// Chunk flag bits (`ChunkHeader::chunk_flags`).
pub const CHUNK_FLAG_FIRST: u8 = 0x01;
pub const CHUNK_FLAG_LAST: u8 = 0x02;
pub const CHUNK_FLAG_HAS_SCM_FD: u8 = 0x04;
const KNOWN_CHUNK_FLAGS: u8 = CHUNK_FLAG_FIRST | CHUNK_FLAG_LAST | CHUNK_FLAG_HAS_SCM_FD;

pub type H = [u8; 32];

fn invalid(msg: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

#[inline]
fn check(ok: bool, msg: &'static str) -> io::Result<()> {
    if ok {
        Ok(())
    } else {
        Err(invalid(msg))
    }
}

/// Constant-time byte slice equality for session token verification.
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    let max_len = a.len().max(b.len());
    for i in 0..max_len {
        let x = a.get(i).copied().unwrap_or(0);
        let y = b.get(i).copied().unwrap_or(0);
        diff |= usize::from(x ^ y);
    }
    diff == 0
}

/// Map a `BKU2` priority byte (`100 / 80 / 40 / 10`) to its 0-based scheduler lane (`0..=3`).
pub const fn lane_for_prio(prio: u8) -> Lane {
    if prio >= PRIO_CONTROL {
        Lane::Control
    } else if prio >= PRIO_INTERACTIVE {
        Lane::Interactive
    } else if prio >= PRIO_OUTPUT {
        Lane::Output
    } else {
        Lane::Bulk
    }
}

/// Canonical priority byte for a scheduler lane.
pub const fn prio_for_lane(lane: Lane) -> u8 {
    match lane {
        Lane::Control => PRIO_CONTROL,
        Lane::Interactive => PRIO_INTERACTIVE,
        Lane::Output => PRIO_OUTPUT,
        Lane::Bulk => PRIO_BULK,
    }
}

/// `BKU2` top-level frame discriminants (`1..=8`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FrameKind {
    Hello = 1,
    Control = 2,
    State = 3,
    GetBlobs = 4,
    BlobData = 5,
    Ephemeral = 6,
    Action = 7,
    Reply = 8,
}

impl FrameKind {
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Hello),
            2 => Some(Self::Control),
            3 => Some(Self::State),
            4 => Some(Self::GetBlobs),
            5 => Some(Self::BlobData),
            6 => Some(Self::Ephemeral),
            7 => Some(Self::Action),
            8 => Some(Self::Reply),
            _ => None,
        }
    }
}

/// 4-lane priority scheduler lane (`0..=3`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Lane {
    Control = 0,
    Interactive = 1,
    Output = 2,
    Bulk = 3,
}

impl Lane {
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Control),
            1 => Some(Self::Interactive),
            2 => Some(Self::Output),
            3 => Some(Self::Bulk),
            _ => None,
        }
    }
}

/// 12-byte packed little-endian priority chunk header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkHeader {
    pub frame_kind: FrameKind,
    pub prio: u8,
    pub chunk_flags: u8,
    pub lane: Lane,
    pub stream_id: u32,
    pub chunk_len: u32,
}

impl ChunkHeader {
    pub const fn is_first(&self) -> bool {
        (self.chunk_flags & CHUNK_FLAG_FIRST) != 0
    }

    pub const fn is_last(&self) -> bool {
        (self.chunk_flags & CHUNK_FLAG_LAST) != 0
    }

    pub const fn has_scm_fd(&self) -> bool {
        (self.chunk_flags & CHUNK_FLAG_HAS_SCM_FD) != 0
    }

    pub fn to_bytes(&self) -> io::Result<[u8; CHUNK_HEADER_LEN]> {
        check(
            self.chunk_flags & !KNOWN_CHUNK_FLAGS == 0,
            "unknown BKU2 chunk_flags",
        )?;
        if self.lane == Lane::Bulk {
            check(
                (self.chunk_len as usize) <= BULK_MAX_CHUNK_LEN,
                "Bulk chunk exceeds 65536 bytes",
            )?;
        } else {
            check(
                (self.chunk_len as usize) <= MAX_NON_BULK_CHUNK_LEN,
                "chunk_len exceeds non-bulk limit",
            )?;
        }
        let mut out = [0u8; CHUNK_HEADER_LEN];
        out[0] = self.frame_kind.as_u8();
        out[1] = self.prio;
        out[2] = self.chunk_flags;
        out[3] = self.lane.as_u8();
        out[4..8].copy_from_slice(&self.stream_id.to_le_bytes());
        out[8..12].copy_from_slice(&self.chunk_len.to_le_bytes());
        Ok(out)
    }

    pub fn from_bytes(b: &[u8; CHUNK_HEADER_LEN]) -> io::Result<Self> {
        let frame_kind = FrameKind::from_u8(b[0]).ok_or_else(|| invalid("unknown BKU2 frame_kind"))?;
        let prio = b[1];
        let chunk_flags = b[2];
        check(
            chunk_flags & !KNOWN_CHUNK_FLAGS == 0,
            "unknown BKU2 chunk_flags",
        )?;
        let lane = Lane::from_u8(b[3]).ok_or_else(|| invalid("unknown BKU2 lane"))?;
        let stream_id = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        let chunk_len = u32::from_le_bytes([b[8], b[9], b[10], b[11]]);
        if lane == Lane::Bulk {
            check(
                (chunk_len as usize) <= BULK_MAX_CHUNK_LEN,
                "Bulk chunk exceeds 65536 bytes",
            )?;
        } else {
            check(
                (chunk_len as usize) <= MAX_NON_BULK_CHUNK_LEN,
                "chunk_len exceeds non-bulk limit",
            )?;
        }
        Ok(Self {
            frame_kind,
            prio,
            chunk_flags,
            lane,
            stream_id,
            chunk_len,
        })
    }
}

/// Subscription & state topic tags (`1..=8`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Topic {
    Scene = 1,
    StudioPanel = 2,
    StudioOverlay = 3,
    AnimTimeline = 4,
    CyclesLive = 5,
    FarmWatch = 6,
    EditSession = 7,
    Logs = 8,
    ExtState = 9,
}

impl Topic {
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Scene),
            2 => Some(Self::StudioPanel),
            3 => Some(Self::StudioOverlay),
            4 => Some(Self::AnimTimeline),
            5 => Some(Self::CyclesLive),
            6 => Some(Self::FarmWatch),
            7 => Some(Self::EditSession),
            8 => Some(Self::Logs),
            9 => Some(Self::ExtState),
            _ => None,
        }
    }
}

/// Authoring actor role on [`StateFrame::actor_role`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ActorRole {
    Animator = 0,
    Agent = 1,
    System = 2,
}

impl ActorRole {
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Animator),
            1 => Some(Self::Agent),
            2 => Some(Self::System),
            _ => None,
        }
    }
}

/// Content-addressed blob kinds (`1..=10`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlobKind {
    BsgPositions = 1,
    BsgNormals = 2,
    BsgIndices = 3,
    BsgUv = 4,
    BsgSkin = 5,
    BsgEdgeMask = 6,
    BmotChunk96 = 7,
    MeshPack = 8,
    Texture = 9,
    MediaRange = 10,
}

impl BlobKind {
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::BsgPositions),
            2 => Some(Self::BsgNormals),
            3 => Some(Self::BsgIndices),
            4 => Some(Self::BsgUv),
            5 => Some(Self::BsgSkin),
            6 => Some(Self::BsgEdgeMask),
            7 => Some(Self::BmotChunk96),
            8 => Some(Self::MeshPack),
            9 => Some(Self::Texture),
            10 => Some(Self::MediaRange),
            _ => None,
        }
    }
}

/// Ephemeral unhashed stream payload kinds (`1..=6`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EphemeralKind {
    LiveBonePose = 1,
    CyclesProgressive = 2,
    FarmWatchDelta = 3,
    LogTail = 4,
    ExtState = 5,
    ExtOverlay = 6,
}

impl EphemeralKind {
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::LiveBonePose),
            2 => Some(Self::CyclesProgressive),
            3 => Some(Self::FarmWatchDelta),
            4 => Some(Self::LogTail),
            5 => Some(Self::ExtState),
            6 => Some(Self::ExtOverlay),
            _ => None,
        }
    }
}

/// `Action.op` (`u16`) operation discriminants (`1..=19`).
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ActionOp {
    SetFrame = 1,
    ExtList = 2,
    ExtPanel = 3,
    ExtOverlay = 4,
    ExtInvoke = 5,
    DragHandle = 6,
    ClipSelect = 7,
    AnimKeysList = 8,
    AnimKeysEdit = 9,
    SceneLint = 10,
    CyclesPreview = 11,
    PerfDump = 12,
    SessionList = 13,
    ExtStateGet = 14,
    ExtStateSet = 15,
    ExtOpCall = 16,
    ExtPanelV2 = 17,
    ExtOverlayV2 = 18,
    ExtV2List = 19,
}

impl ActionOp {
    pub const fn as_u16(self) -> u16 {
        self as u16
    }

    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            1 => Some(Self::SetFrame),
            2 => Some(Self::ExtList),
            3 => Some(Self::ExtPanel),
            4 => Some(Self::ExtOverlay),
            5 => Some(Self::ExtInvoke),
            6 => Some(Self::DragHandle),
            7 => Some(Self::ClipSelect),
            8 => Some(Self::AnimKeysList),
            9 => Some(Self::AnimKeysEdit),
            10 => Some(Self::SceneLint),
            11 => Some(Self::CyclesPreview),
            12 => Some(Self::PerfDump),
            13 => Some(Self::SessionList),
            14 => Some(Self::ExtStateGet),
            15 => Some(Self::ExtStateSet),
            16 => Some(Self::ExtOpCall),
            17 => Some(Self::ExtPanelV2),
            18 => Some(Self::ExtOverlayV2),
            19 => Some(Self::ExtV2List),
            _ => None,
        }
    }

    /// True when this operation mutates session/scene state and therefore requires `control` grant.
    pub const fn requires_control(self) -> bool {
        matches!(
            self,
            Self::SetFrame
                | Self::ExtInvoke
                | Self::DragHandle
                | Self::ClipSelect
                | Self::AnimKeysEdit
                | Self::ExtStateSet
                | Self::ExtOpCall
        )
    }
}

/// `Reply.status` (`u8`) codes (`0..=3`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReplyStatus {
    Ok = 0,
    Err = 1,
    Cancelled = 2,
    Superseded = 3,
}

impl ReplyStatus {
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Ok),
            1 => Some(Self::Err),
            2 => Some(Self::Cancelled),
            3 => Some(Self::Superseded),
            _ => None,
        }
    }
}

// ============================================================================
// Packed Little-Endian Wire Primitives
// ============================================================================

#[derive(Default)]
struct BufEnc {
    bytes: Vec<u8>,
    items: usize,
}

impl BufEnc {
    fn u8(&mut self, v: u8) {
        self.bytes.push(v);
    }

    fn bool(&mut self, v: bool) {
        self.u8(u8::from(v));
    }

    fn u16(&mut self, v: u16) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    fn u32(&mut self, v: u32) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    fn i32(&mut self, v: i32) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    fn u64(&mut self, v: u64) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    fn f32(&mut self, v: f32) -> io::Result<()> {
        check(v.is_finite(), "non-finite f32 in BKU2")?;
        self.bytes.extend_from_slice(&v.to_le_bytes());
        Ok(())
    }

    fn f32_array<const N: usize>(&mut self, arr: &[f32; N]) -> io::Result<()> {
        for &v in arr {
            self.f32(v)?;
        }
        Ok(())
    }

    fn hash(&mut self, h: &H) {
        self.bytes.extend_from_slice(h);
    }

    fn raw_bytes(&mut self, b: &[u8]) -> io::Result<()> {
        let len = u32::try_from(b.len()).map_err(|_| invalid("BKU2 bytes overflow"))?;
        self.u32(len);
        self.bytes.extend_from_slice(b);
        Ok(())
    }

    fn str(&mut self, s: &str) -> io::Result<()> {
        self.raw_bytes(s.as_bytes())
    }

    fn count(&mut self, n: usize) -> io::Result<()> {
        check(n <= MAX_COUNT, "BKU2 array count exceeds 65536")?;
        self.items = self
            .items
            .checked_add(n)
            .filter(|&tot| tot <= MAX_ITEMS)
            .ok_or_else(|| invalid("BKU2 aggregate item budget exceeded"))?;
        self.u32(n as u32);
        Ok(())
    }

    fn option<T>(
        &mut self,
        opt: &Option<T>,
        mut write_val: impl FnMut(&mut Self, &T) -> io::Result<()>,
    ) -> io::Result<()> {
        match opt {
            None => {
                self.u8(0);
                Ok(())
            }
            Some(v) => {
                self.u8(1);
                write_val(self, v)
            }
        }
    }

    fn binval(&mut self, val: &BinVal) -> io::Result<()> {
        let encoded = binary::encode_binval(val)?;
        self.bytes.extend_from_slice(&encoded);
        Ok(())
    }
}

struct BufDec<'a> {
    input: &'a [u8],
    pos: usize,
    items: usize,
}

impl<'a> BufDec<'a> {
    fn new(input: &'a [u8]) -> Self {
        Self {
            input,
            pos: 0,
            items: MAX_ITEMS,
        }
    }

    fn remaining(&self) -> usize {
        self.input.len() - self.pos
    }

    fn finish(&self) -> io::Result<()> {
        check(self.pos == self.input.len(), "trailing bytes in BKU2 frame")
    }

    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        check(n <= self.remaining(), "truncated BKU2 payload")?;
        let s = self.pos;
        self.pos += n;
        Ok(&self.input[s..self.pos])
    }

    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn bool(&mut self) -> io::Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(invalid("invalid bool byte in BKU2")),
        }
    }

    fn u16(&mut self) -> io::Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> io::Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32(&mut self) -> io::Result<i32> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> io::Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes(b.try_into().unwrap()))
    }

    fn f32(&mut self) -> io::Result<f32> {
        let b = self.take(4)?;
        let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        check(v.is_finite(), "non-finite f32 in BKU2")?;
        Ok(v)
    }

    fn f32_array<const N: usize>(&mut self) -> io::Result<[f32; N]> {
        let mut out = [0.0f32; N];
        for slot in &mut out {
            *slot = self.f32()?;
        }
        Ok(out)
    }

    fn hash(&mut self) -> io::Result<H> {
        Ok(self.take(32)?.try_into().unwrap())
    }

    fn bytes(&mut self) -> io::Result<Vec<u8>> {
        let len = self.u32()? as usize;
        Ok(self.take(len)?.to_vec())
    }

    fn str(&mut self) -> io::Result<String> {
        let raw = self.bytes()?;
        String::from_utf8(raw).map_err(|_| invalid("invalid UTF-8 in BKU2 str"))
    }

    fn count(&mut self) -> io::Result<usize> {
        let n = self.u32()? as usize;
        check(n <= MAX_COUNT && n <= self.remaining(), "BKU2 count out of bounds")?;
        self.items = self
            .items
            .checked_sub(n)
            .ok_or_else(|| invalid("BKU2 aggregate item budget exceeded"))?;
        Ok(n)
    }

    fn vec<T>(&mut self, mut read_elem: impl FnMut(&mut Self) -> io::Result<T>) -> io::Result<Vec<T>> {
        let n = self.count()?;
        let mut out = Vec::with_capacity(n.min(1024));
        for _ in 0..n {
            out.push(read_elem(self)?);
        }
        Ok(out)
    }

    fn option<T>(
        &mut self,
        mut read_val: impl FnMut(&mut Self) -> io::Result<T>,
    ) -> io::Result<Option<T>> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(read_val(self)?)),
            _ => Err(invalid("invalid Option tag in BKU2")),
        }
    }

    fn binval(&mut self) -> io::Result<BinVal> {
        let (val, used) = binary::decode_binval_prefix(&self.input[self.pos..])?;
        self.pos += used;
        Ok(val)
    }
}

// ============================================================================
// Exact 8 Wire Frame Structs
// ============================================================================

/// Frame 1 (`frame_kind = 1`): `Hello` handshake frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hello {
    pub proto: u32,
    pub schema_hash: H,
    pub caps: u32,
    pub inline_limit: u32,
    pub credit_bytes: u64,
    pub auth_cap: Vec<u8>,
}

impl Hello {
    pub fn new(caps: u32, auth_cap: Vec<u8>) -> Self {
        Self {
            proto: PROTO_VERSION,
            schema_hash: SCHEMA_HASH,
            caps,
            inline_limit: DEFAULT_INLINE_LIMIT,
            credit_bytes: DEFAULT_CREDIT_BYTES,
            auth_cap,
        }
    }

    pub fn validate_version_and_schema(&self) -> io::Result<()> {
        check(self.proto == PROTO_VERSION, "unsupported BKU2 proto version")?;
        check(
            self.schema_hash == SCHEMA_HASH,
            "BKU2 schema_hash mismatch",
        )?;
        Ok(())
    }
}

/// Frame 2 (`frame_kind = 2`): `Control` stream management frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Control {
    /// `op = 0`
    Subscribe {
        topic: Topic,
        subject: String,
        max_hz: u16,
        base_rev: u64,
    },
    /// `op = 1`
    Unsubscribe {
        topic: Topic,
        subject: String,
    },
    /// `op = 2`
    Cancel {
        req_id: u64,
    },
    /// `op = 3`
    Release {
        pool: u32,
        slot: u16,
        generation: u32,
    },
    /// `op = 4`
    Credit {
        bytes: u64,
    },
}

/// Out-of-line CAS blob reference inside [`StateFrame::refs`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlobRef {
    pub hash: H,
    pub kind: BlobKind,
    pub len: u64,
    pub prio: u8,
}

/// Inline small CAS blob inside [`StateFrame::inline`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InlineBlob {
    pub hash: H,
    pub kind: BlobKind,
    pub data: Vec<u8>,
}

/// Frame 3 (`frame_kind = 3`): `State` authoritative revision snapshot/delta.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateFrame {
    pub topic: Topic,
    pub rev: u64,
    pub base_rev: u64,
    pub acked_seq: u64,
    pub trace_id: u64,
    pub actor_role: ActorRole,
    pub superseded: u8,
    pub body: Vec<u8>,
    pub refs: Vec<BlobRef>,
    pub inline: Vec<InlineBlob>,
}

/// Split `BSG1` mesh attribute slab references inside `State(Scene)` body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BsgMeshRef {
    pub mesh_hash: H,
    pub vertices: u32,
    pub triangles: u32,
    pub pos_hash: H,
    pub pos_len: u32,
    pub norm_hash: H,
    pub norm_len: u32,
    pub idx_hash: H,
    pub idx_len: u32,
    pub uv_hash: H,
    pub uv_len: u32,
    pub edge_hash: H,
    pub edge_len: u32,
}

/// GPU armature skinning descriptor inside `State(Scene)` body.
#[derive(Clone, Debug, PartialEq)]
pub struct BsgSkinRef {
    pub object_name: String,
    pub rig_name: String,
    pub mesh_hash: H,
    pub bone_names: Vec<String>,
    pub vertices: u32,
    pub bind: [f32; 16],
    pub mesh_to_rig: [f32; 16],
    pub preserve_volume: bool,
    pub skin_hash: H,
    pub skin_len: u32,
}

/// 96-frame `.bmot` v1 chunk reference inside `State(Scene)`, `State(AnimTimeline)`, and `AnimKeysList`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClipChunkRef {
    pub clip: String,
    pub first_frame: i32,
    pub frame_count: u16,
    pub bmot_hash: H,
    pub byte_len: u32,
}

impl ClipChunkRef {
    fn encode(&self, e: &mut BufEnc) -> io::Result<()> {
        e.str(&self.clip)?;
        e.i32(self.first_frame);
        e.u16(self.frame_count);
        e.hash(&self.bmot_hash);
        e.u32(self.byte_len);
        Ok(())
    }

    fn decode(d: &mut BufDec<'_>) -> io::Result<Self> {
        Ok(Self {
            clip: d.str()?,
            first_frame: d.i32()?,
            frame_count: d.u16()?,
            bmot_hash: d.hash()?,
            byte_len: d.u32()?,
        })
    }
}

/// Decoded `State.body` for `Topic::Scene` (`topic == 1`).
#[derive(Clone, Debug, PartialEq)]
pub struct SceneStateBody {
    pub delta: Delta,
    pub mesh_records: Vec<BsgMeshRef>,
    pub skin_records: Vec<BsgSkinRef>,
    pub active_clip: String,
    pub clip_chunks: Vec<ClipChunkRef>,
}

impl SceneStateBody {
    pub fn encode(&self) -> io::Result<Vec<u8>> {
        check(
            self.delta.meshes == 0,
            "BKU2 Scene delta must have 0 embedded raw meshes",
        )?;
        let delta_bytes = binary::Response::Scene {
            delta: self.delta.clone(),
        }
        .encode_body()?;
        let mut e = BufEnc {
            bytes: delta_bytes,
            items: 0,
        };
        e.count(self.mesh_records.len())?;
        for m in &self.mesh_records {
            e.hash(&m.mesh_hash);
            e.u32(m.vertices);
            e.u32(m.triangles);
            e.hash(&m.pos_hash);
            e.u32(m.pos_len);
            e.hash(&m.norm_hash);
            e.u32(m.norm_len);
            e.hash(&m.idx_hash);
            e.u32(m.idx_len);
            e.hash(&m.uv_hash);
            e.u32(m.uv_len);
            e.hash(&m.edge_hash);
            e.u32(m.edge_len);
        }
        e.count(self.skin_records.len())?;
        for s in &self.skin_records {
            e.str(&s.object_name)?;
            e.str(&s.rig_name)?;
            e.hash(&s.mesh_hash);
            e.count(s.bone_names.len())?;
            for b in &s.bone_names {
                e.str(b)?;
            }
            e.u32(s.vertices);
            e.f32_array(&s.bind)?;
            e.f32_array(&s.mesh_to_rig)?;
            e.bool(s.preserve_volume);
            e.hash(&s.skin_hash);
            e.u32(s.skin_len);
        }
        e.str(&self.active_clip)?;
        e.count(self.clip_chunks.len())?;
        for c in &self.clip_chunks {
            c.encode(&mut e)?;
        }
        Ok(e.bytes)
    }

    pub fn decode(bytes: &[u8]) -> io::Result<Self> {
        let (resp, used) = binary::Response::decode_body_prefix(0x83, bytes)?;
        let binary::Response::Scene { delta } = resp else {
            return Err(invalid("expected 0x83 Scene delta"));
        };
        check(
            delta.meshes == 0,
            "BKU2 Scene delta must have 0 embedded raw meshes",
        )?;
        let mut d = BufDec::new(&bytes[used..]);
        let mesh_records = d.vec(|d| {
            Ok(BsgMeshRef {
                mesh_hash: d.hash()?,
                vertices: d.u32()?,
                triangles: d.u32()?,
                pos_hash: d.hash()?,
                pos_len: d.u32()?,
                norm_hash: d.hash()?,
                norm_len: d.u32()?,
                idx_hash: d.hash()?,
                idx_len: d.u32()?,
                uv_hash: d.hash()?,
                uv_len: d.u32()?,
                edge_hash: d.hash()?,
                edge_len: d.u32()?,
            })
        })?;
        let skin_records = d.vec(|d| {
            Ok(BsgSkinRef {
                object_name: d.str()?,
                rig_name: d.str()?,
                mesh_hash: d.hash()?,
                bone_names: d.vec(|d| d.str())?,
                vertices: d.u32()?,
                bind: d.f32_array::<16>()?,
                mesh_to_rig: d.f32_array::<16>()?,
                preserve_volume: d.bool()?,
                skin_hash: d.hash()?,
                skin_len: d.u32()?,
            })
        })?;
        let active_clip = d.str()?;
        let clip_chunks = d.vec(ClipChunkRef::decode)?;
        d.finish()?;
        Ok(Self {
            delta,
            mesh_records,
            skin_records,
            active_clip,
            clip_chunks,
        })
    }
}

/// Decoded `State.body` / `Reply.value` for `Topic::AnimTimeline` (`0x8d` `AnimTimeline` + `[ClipChunkRef]`).
#[derive(Clone, Debug, PartialEq)]
pub struct AnimTimelineBody {
    pub active_clip: String,
    pub tracks: Vec<AnimTrack>,
    pub clip_chunks: Vec<ClipChunkRef>,
}

impl AnimTimelineBody {
    pub fn encode(&self) -> io::Result<Vec<u8>> {
        let base = binary::Response::AnimKeysList {
            active_clip: self.active_clip.clone(),
            tracks: self.tracks.clone(),
        }
        .encode_body()?;
        let mut e = BufEnc {
            bytes: base,
            items: 0,
        };
        e.count(self.clip_chunks.len())?;
        for c in &self.clip_chunks {
            c.encode(&mut e)?;
        }
        Ok(e.bytes)
    }

    pub fn decode(bytes: &[u8]) -> io::Result<Self> {
        let (resp, used) = binary::Response::decode_body_prefix(0x8d, bytes)?;
        let binary::Response::AnimKeysList {
            active_clip,
            tracks,
        } = resp
        else {
            return Err(invalid("expected 0x8d AnimTimeline"));
        };
        let mut d = BufDec::new(&bytes[used..]);
        let clip_chunks = d.vec(ClipChunkRef::decode)?;
        d.finish()?;
        Ok(Self {
            active_clip,
            tracks,
            clip_chunks,
        })
    }
}

/// Byte-range slice request inside [`GetBlobs::items`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlobSliceReq {
    pub hash: H,
    pub offset: u64,
    /// `0` requests the full remaining length from `offset`.
    pub len: u64,
}

/// Frame 4 (`frame_kind = 4`): `GetBlobs` CAS fetch request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GetBlobs {
    pub req_id: u64,
    pub prio: u8,
    pub items: Vec<BlobSliceReq>,
}

/// Payload variant inside [`BlobData::payload`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlobPayload {
    /// `payload_tag = 0`
    Inline(Vec<u8>),
    /// `payload_tag = 1` (FD attached via Unix `SCM_RIGHTS` with `CHUNK_FLAG_HAS_SCM_FD`)
    RegionFd {
        map_len: u64,
        slice_offset: u64,
        slice_len: u64,
    },
    /// `payload_tag = 2`
    Missing,
}

/// Wire payload encoding for [`BlobData::encoding`] and raster transfers (zero PNG on `BKU2`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Encoding {
    Raw = 0,
    Qoi = 1,
}

pub const ENCODING_RAW: u8 = Encoding::Raw as u8;
pub const ENCODING_QOI: u8 = Encoding::Qoi as u8;
pub const RASTER_FMT_RAW_RGBA8: u8 = 0;
pub const RASTER_FMT_QOI: u8 = 1;

impl Encoding {
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Raw),
            1 => Some(Self::Qoi),
            _ => None,
        }
    }
}

/// 13-byte packed metadata of `Ephemeral(CyclesProgressive)` (`spp: u16, max_spp: u16, width: u32, height: u32, format: u8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CyclesProgressiveMeta {
    pub spp: u16,
    pub max_spp: u16,
    pub width: u32,
    pub height: u32,
    /// `0 = RASTER_FMT_RAW_RGBA8` (zero-copy `PoolSlot`), `1 = RASTER_FMT_QOI` (lossless `qoif`).
    pub format: u8,
}

impl CyclesProgressiveMeta {
    pub fn to_bytes(&self) -> [u8; 13] {
        let mut out = [0u8; 13];
        out[0..2].copy_from_slice(&self.spp.to_le_bytes());
        out[2..4].copy_from_slice(&self.max_spp.to_le_bytes());
        out[4..8].copy_from_slice(&self.width.to_le_bytes());
        out[8..12].copy_from_slice(&self.height.to_le_bytes());
        out[12] = self.format;
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        check(bytes.len() == 13, "CyclesProgressiveMeta must be 13 bytes")?;
        let format = bytes[12];
        check(format <= RASTER_FMT_QOI, "unsupported CyclesProgressive format")?;
        Ok(Self {
            spp: u16::from_le_bytes([bytes[0], bytes[1]]),
            max_spp: u16::from_le_bytes([bytes[2], bytes[3]]),
            width: u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            height: u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
            format,
        })
    }
}

/// Frame 5 (`frame_kind = 5`): `BlobData` CAS fetch reply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlobData {
    pub req_id: u64,
    pub hash: H,
    pub offset: u64,
    pub total_len: u64,
    pub encoding: u8,
    pub payload: BlobPayload,
}

/// Payload variant inside [`Ephemeral::payload`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EphemeralPayload {
    /// `payload_tag = 0`
    Inline(Vec<u8>),
    /// `payload_tag = 1`
    PoolSlot {
        pool: u32,
        slot: u16,
        generation: u32,
        byte_len: u32,
    },
}

/// Frame 6 (`frame_kind = 6`): `Ephemeral` unhashed latest-wins stream frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ephemeral {
    pub topic: Topic,
    pub key: u32,
    pub seq: u64,
    pub acked_seq: u64,
    pub trace_id: u64,
    pub kind: EphemeralKind,
    pub meta: Vec<u8>,
    pub payload: EphemeralPayload,
}

/// 10-byte packed metadata of `Ephemeral(LiveBonePose)` (`frame: i32, bone_count: u16, solve_us: u32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveBonePoseMeta {
    pub frame: i32,
    pub bone_count: u16,
    pub solve_us: u32,
}

impl LiveBonePoseMeta {
    pub fn to_bytes(&self) -> [u8; 10] {
        let mut out = [0u8; 10];
        out[0..4].copy_from_slice(&self.frame.to_le_bytes());
        out[4..6].copy_from_slice(&self.bone_count.to_le_bytes());
        out[6..10].copy_from_slice(&self.solve_us.to_le_bytes());
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        check(bytes.len() == 10, "LiveBonePoseMeta must be 10 bytes")?;
        Ok(Self {
            frame: i32::from_le_bytes(bytes[0..4].try_into().unwrap()),
            bone_count: u16::from_le_bytes(bytes[4..6].try_into().unwrap()),
            solve_us: u32::from_le_bytes(bytes[6..10].try_into().unwrap()),
        })
    }
}

/// Inline payload of `Ephemeral(LiveBonePose)`:
/// `rig_world: [f32; 16]` (64 B) + `bone_palette: [[f32; 16]; bone_count + 1]` + `overlay_bytes: bytes`.
#[derive(Clone, Debug, PartialEq)]
pub struct LiveBonePoseData {
    pub rig_world: [f32; 16],
    pub bone_palette: Vec<[f32; 16]>,
    pub overlay_bytes: Vec<u8>,
}

impl LiveBonePoseData {
    pub fn encode(&self, bone_count: u16) -> io::Result<Vec<u8>> {
        let expected_len = usize::from(bone_count) + 1;
        check(
            self.bone_palette.len() == expected_len,
            "LiveBonePoseData bone_palette length must equal bone_count + 1",
        )?;
        let mut e = BufEnc {
            bytes: Vec::with_capacity(64 + expected_len * 64 + 4 + self.overlay_bytes.len()),
            items: 0,
        };
        e.f32_array(&self.rig_world)?;
        for mat in &self.bone_palette {
            e.f32_array(mat)?;
        }
        e.raw_bytes(&self.overlay_bytes)?;
        Ok(e.bytes)
    }

    pub fn decode(bytes: &[u8], bone_count: u16) -> io::Result<Self> {
        let expected_len = usize::from(bone_count) + 1;
        let mut d = BufDec::new(bytes);
        let rig_world = d.f32_array::<16>()?;
        let mut bone_palette = Vec::with_capacity(expected_len);
        for _ in 0..expected_len {
            bone_palette.push(d.f32_array::<16>()?);
        }
        let overlay_bytes = d.bytes()?;
        d.finish()?;
        Ok(Self {
            rig_world,
            bone_palette,
            overlay_bytes,
        })
    }
}

/// Frame 7 (`frame_kind = 7`): `Action` interactive/authoring RPC call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Action {
    pub seq: u64,
    pub trace_id: u64,
    pub topic: Topic,
    pub coalesce_key: u32,
    pub idempotency_key: Option<[u8; 16]>,
    pub op: u16,
    pub args: Vec<u8>,
}

/// Typed `Action` payload codec covering all 13 `ActionOp` variants (`1..=13`).
#[derive(Clone, Debug, PartialEq)]
pub enum ActionCall {
    SetFrame {
        frame: i32,
    },
    ExtList,
    ExtPanel {
        ext_id: String,
        selection: Vec<String>,
    },
    ExtOverlay {
        ext_id: String,
        selection: Vec<String>,
    },
    ExtInvoke {
        ext_id: String,
        operation: String,
        input: BinVal,
    },
    DragHandle {
        ext_id: String,
        handle_id: String,
        /// `0 = start, 1 = move, 2 = end, 3 = cancel`
        phase: u8,
        /// `0 = pull, 1 = translate (positional pull), 2 = rotate`
        mode: u8,
        pos: [f32; 3],
        rot: [f32; 4],
    },
    ClipSelect {
        ext_id: String,
        actor: String,
        clip: String,
    },
    AnimKeysList {
        ext_id: String,
    },
    AnimKeysEdit {
        operation: String,
        input: BinVal,
    },
    SceneLint {
        include_static: bool,
        top: u32,
        rig: bool,
    },
    CyclesPreview {
        width: u32,
        height: u32,
        max_spp: u16,
        camera: Option<String>,
    },
    PerfDump,
    SessionList,
    ExtStateGet {
        entity: String,
        slot_id: String,
    },
    ExtStateSet {
        entity: String,
        slot_id: String,
        bytes: Vec<u8>,
    },
    ExtOpCall {
        op_name: String,
        req: Vec<u8>,
    },
    ExtPanelV2 {
        panel_id: String,
        entity: String,
    },
    ExtOverlayV2 {
        overlay_id: String,
        entity: String,
        frame: f32,
        event: Vec<u8>,
    },
    ExtV2List,
}

impl ActionCall {
    pub const fn op(&self) -> ActionOp {
        match self {
            Self::SetFrame { .. } => ActionOp::SetFrame,
            Self::ExtList => ActionOp::ExtList,
            Self::ExtPanel { .. } => ActionOp::ExtPanel,
            Self::ExtOverlay { .. } => ActionOp::ExtOverlay,
            Self::ExtInvoke { .. } => ActionOp::ExtInvoke,
            Self::DragHandle { .. } => ActionOp::DragHandle,
            Self::ClipSelect { .. } => ActionOp::ClipSelect,
            Self::AnimKeysList { .. } => ActionOp::AnimKeysList,
            Self::AnimKeysEdit { .. } => ActionOp::AnimKeysEdit,
            Self::SceneLint { .. } => ActionOp::SceneLint,
            Self::CyclesPreview { .. } => ActionOp::CyclesPreview,
            Self::PerfDump => ActionOp::PerfDump,
            Self::SessionList => ActionOp::SessionList,
            Self::ExtStateGet { .. } => ActionOp::ExtStateGet,
            Self::ExtStateSet { .. } => ActionOp::ExtStateSet,
            Self::ExtOpCall { .. } => ActionOp::ExtOpCall,
            Self::ExtPanelV2 { .. } => ActionOp::ExtPanelV2,
            Self::ExtOverlayV2 { .. } => ActionOp::ExtOverlayV2,
            Self::ExtV2List => ActionOp::ExtV2List,
        }
    }

    pub fn encode_args(&self) -> io::Result<Vec<u8>> {
        let mut e = BufEnc::default();
        match self {
            Self::SetFrame { frame } => e.i32(*frame),
            Self::ExtList | Self::PerfDump | Self::SessionList | Self::ExtV2List => {}
            Self::ExtPanel { ext_id, selection } | Self::ExtOverlay { ext_id, selection } => {
                e.str(ext_id)?;
                e.count(selection.len())?;
                for s in selection {
                    e.str(s)?;
                }
            }
            Self::ExtInvoke {
                ext_id,
                operation,
                input,
            } => {
                e.str(ext_id)?;
                e.str(operation)?;
                e.binval(input)?;
            }
            Self::DragHandle {
                ext_id,
                handle_id,
                phase,
                mode,
                pos,
                rot,
            } => {
                check(*phase <= 3, "invalid DragHandle phase")?;
                check(*mode <= 2, "invalid DragHandle mode")?;
                e.str(ext_id)?;
                e.str(handle_id)?;
                e.u8(*phase);
                e.u8(*mode);
                e.f32_array(pos)?;
                e.f32_array(rot)?;
            }
            Self::ClipSelect {
                ext_id,
                actor,
                clip,
            } => {
                e.str(ext_id)?;
                e.str(actor)?;
                e.str(clip)?;
            }
            Self::AnimKeysList { ext_id } => {
                e.str(ext_id)?;
            }
            Self::AnimKeysEdit { operation, input } => {
                e.str(operation)?;
                e.binval(input)?;
            }
            Self::SceneLint {
                include_static,
                top,
                rig,
            } => {
                e.bool(*include_static);
                e.u32(*top);
                e.bool(*rig);
            }
            Self::CyclesPreview {
                width,
                height,
                max_spp,
                camera,
            } => {
                e.u32(*width);
                e.u32(*height);
                e.u16(*max_spp);
                e.option(camera, |e, c| e.str(c))?;
            }
            Self::ExtStateGet { entity, slot_id } => {
                e.str(entity)?;
                e.str(slot_id)?;
            }
            Self::ExtStateSet {
                entity,
                slot_id,
                bytes,
            } => {
                e.str(entity)?;
                e.str(slot_id)?;
                e.raw_bytes(bytes)?;
            }
            Self::ExtOpCall { op_name, req } => {
                e.str(op_name)?;
                e.raw_bytes(req)?;
            }
            Self::ExtPanelV2 { panel_id, entity } => {
                e.str(panel_id)?;
                e.str(entity)?;
            }
            Self::ExtOverlayV2 {
                overlay_id,
                entity,
                frame,
                event,
            } => {
                e.str(overlay_id)?;
                e.str(entity)?;
                e.f32(*frame)?;
                e.raw_bytes(event)?;
            }
        }
        Ok(e.bytes)
    }

    pub fn into_action(
        &self,
        seq: u64,
        trace_id: u64,
        topic: Topic,
        coalesce_key: u32,
        idempotency_key: Option<[u8; 16]>,
    ) -> io::Result<Action> {
        Ok(Action {
            seq,
            trace_id,
            topic,
            coalesce_key,
            idempotency_key,
            op: self.op().as_u16(),
            args: self.encode_args()?,
        })
    }

    pub fn decode(op: u16, args: &[u8]) -> io::Result<Self> {
        let action_op = ActionOp::from_u16(op).ok_or_else(|| invalid("unknown BKU2 ActionOp"))?;
        let mut d = BufDec::new(args);
        let out = match action_op {
            ActionOp::SetFrame => Self::SetFrame { frame: d.i32()? },
            ActionOp::ExtList => Self::ExtList,
            ActionOp::ExtPanel => Self::ExtPanel {
                ext_id: d.str()?,
                selection: d.vec(|d| d.str())?,
            },
            ActionOp::ExtOverlay => Self::ExtOverlay {
                ext_id: d.str()?,
                selection: d.vec(|d| d.str())?,
            },
            ActionOp::ExtInvoke => Self::ExtInvoke {
                ext_id: d.str()?,
                operation: d.str()?,
                input: d.binval()?,
            },
            ActionOp::DragHandle => {
                let ext_id = d.str()?;
                let handle_id = d.str()?;
                let phase = d.u8()?;
                let mode = d.u8()?;
                check(phase <= 3, "invalid DragHandle phase")?;
                check(mode <= 2, "invalid DragHandle mode")?;
                let pos = d.f32_array::<3>()?;
                let rot = d.f32_array::<4>()?;
                Self::DragHandle {
                    ext_id,
                    handle_id,
                    phase,
                    mode,
                    pos,
                    rot,
                }
            }
            ActionOp::ClipSelect => Self::ClipSelect {
                ext_id: d.str()?,
                actor: d.str()?,
                clip: d.str()?,
            },
            ActionOp::AnimKeysList => Self::AnimKeysList { ext_id: d.str()? },
            ActionOp::AnimKeysEdit => Self::AnimKeysEdit {
                operation: d.str()?,
                input: d.binval()?,
            },
            ActionOp::SceneLint => Self::SceneLint {
                include_static: d.bool()?,
                top: d.u32()?,
                rig: d.bool()?,
            },
            ActionOp::CyclesPreview => Self::CyclesPreview {
                width: d.u32()?,
                height: d.u32()?,
                max_spp: d.u16()?,
                camera: d.option(|d| d.str())?,
            },
            ActionOp::PerfDump => Self::PerfDump,
            ActionOp::SessionList => Self::SessionList,
            ActionOp::ExtStateGet => Self::ExtStateGet {
                entity: d.str()?,
                slot_id: d.str()?,
            },
            ActionOp::ExtStateSet => Self::ExtStateSet {
                entity: d.str()?,
                slot_id: d.str()?,
                bytes: d.bytes()?,
            },
            ActionOp::ExtOpCall => Self::ExtOpCall {
                op_name: d.str()?,
                req: d.bytes()?,
            },
            ActionOp::ExtPanelV2 => Self::ExtPanelV2 {
                panel_id: d.str()?,
                entity: d.str()?,
            },
            ActionOp::ExtOverlayV2 => Self::ExtOverlayV2 {
                overlay_id: d.str()?,
                entity: d.str()?,
                frame: d.f32()?,
                event: d.bytes()?,
            },
            ActionOp::ExtV2List => Self::ExtV2List,
        };
        d.finish()?;
        Ok(out)
    }
}

/// Frame 8 (`frame_kind = 8`): `Reply` to an [`Action`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reply {
    pub seq: u64,
    pub trace_id: u64,
    pub rev: u64,
    pub status: ReplyStatus,
    pub error: Option<(String, String)>,
    pub value: Option<Vec<u8>>,
}

impl Reply {
    pub fn ok(seq: u64, trace_id: u64, rev: u64, value: Option<Vec<u8>>) -> Self {
        Self {
            seq,
            trace_id,
            rev,
            status: ReplyStatus::Ok,
            error: None,
            value,
        }
    }

    pub fn err(
        seq: u64,
        trace_id: u64,
        rev: u64,
        code: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            seq,
            trace_id,
            rev,
            status: ReplyStatus::Err,
            error: Some((code.into(), message.into())),
            value: None,
        }
    }

    pub fn cancelled(seq: u64, trace_id: u64, rev: u64) -> Self {
        Self {
            seq,
            trace_id,
            rev,
            status: ReplyStatus::Cancelled,
            error: None,
            value: None,
        }
    }

    pub fn superseded(seq: u64, trace_id: u64, rev: u64) -> Self {
        Self {
            seq,
            trace_id,
            rev,
            status: ReplyStatus::Superseded,
            error: None,
            value: None,
        }
    }
}

/// Sum type of all 8 `BKU2` wire frames.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Frame {
    Hello(Hello),
    Control(Control),
    State(StateFrame),
    GetBlobs(GetBlobs),
    BlobData(BlobData),
    Ephemeral(Ephemeral),
    Action(Action),
    Reply(Reply),
}

impl Frame {
    pub const fn kind(&self) -> FrameKind {
        match self {
            Self::Hello(_) => FrameKind::Hello,
            Self::Control(_) => FrameKind::Control,
            Self::State(_) => FrameKind::State,
            Self::GetBlobs(_) => FrameKind::GetBlobs,
            Self::BlobData(_) => FrameKind::BlobData,
            Self::Ephemeral(_) => FrameKind::Ephemeral,
            Self::Action(_) => FrameKind::Action,
            Self::Reply(_) => FrameKind::Reply,
        }
    }

    /// Default wire priority for this frame when not overridden explicitly.
    pub const fn default_prio(&self) -> u8 {
        match self {
            Self::Hello(_) | Self::Control(_) => PRIO_CONTROL,
            Self::Action(_) | Self::Reply(_) | Self::GetBlobs(_) => PRIO_INTERACTIVE,
            Self::State(s) => match s.topic {
                Topic::Scene
                | Topic::StudioPanel
                | Topic::StudioOverlay
                | Topic::AnimTimeline
                | Topic::ExtState => PRIO_INTERACTIVE,
                Topic::CyclesLive | Topic::FarmWatch | Topic::EditSession | Topic::Logs => {
                    PRIO_OUTPUT
                }
            },
            Self::Ephemeral(e) => match e.kind {
                EphemeralKind::LiveBonePose
                | EphemeralKind::ExtState
                | EphemeralKind::ExtOverlay => PRIO_INTERACTIVE,
                EphemeralKind::CyclesProgressive
                | EphemeralKind::FarmWatchDelta
                | EphemeralKind::LogTail => PRIO_OUTPUT,
            },
            Self::BlobData(b) => match b.payload {
                BlobPayload::RegionFd { .. } | BlobPayload::Missing => PRIO_INTERACTIVE,
                BlobPayload::Inline(_) => PRIO_BULK,
            },
        }
    }

    /// Encode this frame's payload (excluding the 12-byte chunk header).
    pub fn encode_payload(&self) -> io::Result<Vec<u8>> {
        let mut e = BufEnc::default();
        match self {
            Self::Hello(h) => {
                e.u32(h.proto);
                e.hash(&h.schema_hash);
                e.u32(h.caps);
                e.u32(h.inline_limit);
                e.u64(h.credit_bytes);
                e.raw_bytes(&h.auth_cap)?;
            }
            Self::Control(c) => match c {
                Control::Subscribe {
                    topic,
                    subject,
                    max_hz,
                    base_rev,
                } => {
                    e.u8(0);
                    e.u8(topic.as_u8());
                    e.str(subject)?;
                    e.u16(*max_hz);
                    e.u64(*base_rev);
                }
                Control::Unsubscribe { topic, subject } => {
                    e.u8(1);
                    e.u8(topic.as_u8());
                    e.str(subject)?;
                }
                Control::Cancel { req_id } => {
                    e.u8(2);
                    e.u64(*req_id);
                }
                Control::Release {
                    pool,
                    slot,
                    generation,
                } => {
                    e.u8(3);
                    e.u32(*pool);
                    e.u16(*slot);
                    e.u32(*generation);
                }
                Control::Credit { bytes } => {
                    e.u8(4);
                    e.u64(*bytes);
                }
            },
            Self::State(s) => {
                e.u8(s.topic.as_u8());
                e.u64(s.rev);
                e.u64(s.base_rev);
                e.u64(s.acked_seq);
                e.u64(s.trace_id);
                e.u8(s.actor_role.as_u8());
                e.u8(s.superseded);
                e.raw_bytes(&s.body)?;
                e.count(s.refs.len())?;
                for r in &s.refs {
                    e.hash(&r.hash);
                    e.u8(r.kind.as_u8());
                    e.u64(r.len);
                    e.u8(r.prio);
                }
                e.count(s.inline.len())?;
                for inl in &s.inline {
                    e.hash(&inl.hash);
                    e.u8(inl.kind.as_u8());
                    e.raw_bytes(&inl.data)?;
                }
            }
            Self::GetBlobs(g) => {
                e.u64(g.req_id);
                e.u8(g.prio);
                e.count(g.items.len())?;
                for it in &g.items {
                    e.hash(&it.hash);
                    e.u64(it.offset);
                    e.u64(it.len);
                }
            }
            Self::BlobData(b) => {
                e.u64(b.req_id);
                e.hash(&b.hash);
                e.u64(b.offset);
                e.u64(b.total_len);
                e.u8(b.encoding);
                match &b.payload {
                    BlobPayload::Inline(data) => {
                        e.u8(0);
                        e.raw_bytes(data)?;
                    }
                    BlobPayload::RegionFd {
                        map_len,
                        slice_offset,
                        slice_len,
                    } => {
                        e.u8(1);
                        e.u64(*map_len);
                        e.u64(*slice_offset);
                        e.u64(*slice_len);
                    }
                    BlobPayload::Missing => {
                        e.u8(2);
                    }
                }
            }
            Self::Ephemeral(eph) => {
                e.u8(eph.topic.as_u8());
                e.u32(eph.key);
                e.u64(eph.seq);
                e.u64(eph.acked_seq);
                e.u64(eph.trace_id);
                e.u8(eph.kind.as_u8());
                e.raw_bytes(&eph.meta)?;
                match &eph.payload {
                    EphemeralPayload::Inline(data) => {
                        e.u8(0);
                        e.raw_bytes(data)?;
                    }
                    EphemeralPayload::PoolSlot {
                        pool,
                        slot,
                        generation,
                        byte_len,
                    } => {
                        e.u8(1);
                        e.u32(*pool);
                        e.u16(*slot);
                        e.u32(*generation);
                        e.u32(*byte_len);
                    }
                }
            }
            Self::Action(a) => {
                e.u64(a.seq);
                e.u64(a.trace_id);
                e.u8(a.topic.as_u8());
                e.u32(a.coalesce_key);
                e.option(&a.idempotency_key, |e, k| {
                    e.bytes.extend_from_slice(k);
                    Ok(())
                })?;
                e.u16(a.op);
                e.raw_bytes(&a.args)?;
            }
            Self::Reply(r) => {
                e.u64(r.seq);
                e.u64(r.trace_id);
                e.u64(r.rev);
                e.u8(r.status.as_u8());
                e.option(&r.error, |e, (code, msg)| {
                    e.str(code)?;
                    e.str(msg)
                })?;
                e.option(&r.value, |e, val| e.raw_bytes(val))?;
            }
        }
        check(e.bytes.len() <= MAX_FRAME_BYTES, "BKU2 frame exceeds max bytes")?;
        Ok(e.bytes)
    }

    /// Decode a complete reassembled frame payload of `kind`.
    pub fn decode_payload(kind: FrameKind, payload: &[u8]) -> io::Result<Self> {
        check(payload.len() <= MAX_FRAME_BYTES, "BKU2 frame exceeds max bytes")?;
        let mut d = BufDec::new(payload);
        let frame = match kind {
            FrameKind::Hello => Self::Hello(Hello {
                proto: d.u32()?,
                schema_hash: d.hash()?,
                caps: d.u32()?,
                inline_limit: d.u32()?,
                credit_bytes: d.u64()?,
                auth_cap: d.bytes()?,
            }),
            FrameKind::Control => {
                let op = d.u8()?;
                let ctrl = match op {
                    0 => {
                        let topic =
                            Topic::from_u8(d.u8()?).ok_or_else(|| invalid("unknown BKU2 Topic"))?;
                        let subject = d.str()?;
                        let max_hz = d.u16()?;
                        let base_rev = d.u64()?;
                        Control::Subscribe {
                            topic,
                            subject,
                            max_hz,
                            base_rev,
                        }
                    }
                    1 => {
                        let topic =
                            Topic::from_u8(d.u8()?).ok_or_else(|| invalid("unknown BKU2 Topic"))?;
                        let subject = d.str()?;
                        Control::Unsubscribe { topic, subject }
                    }
                    2 => Control::Cancel { req_id: d.u64()? },
                    3 => Control::Release {
                        pool: d.u32()?,
                        slot: d.u16()?,
                        generation: d.u32()?,
                    },
                    4 => Control::Credit { bytes: d.u64()? },
                    _ => return Err(invalid("unknown BKU2 Control op")),
                };
                Self::Control(ctrl)
            }
            FrameKind::State => {
                let topic =
                    Topic::from_u8(d.u8()?).ok_or_else(|| invalid("unknown BKU2 Topic"))?;
                let rev = d.u64()?;
                let base_rev = d.u64()?;
                let acked_seq = d.u64()?;
                let trace_id = d.u64()?;
                let actor_role = ActorRole::from_u8(d.u8()?)
                    .ok_or_else(|| invalid("unknown BKU2 ActorRole"))?;
                let superseded = d.u8()?;
                let body = d.bytes()?;
                let refs = d.vec(|d| {
                    let hash = d.hash()?;
                    let kind = BlobKind::from_u8(d.u8()?)
                        .ok_or_else(|| invalid("unknown BKU2 BlobKind"))?;
                    let len = d.u64()?;
                    let prio = d.u8()?;
                    Ok(BlobRef {
                        hash,
                        kind,
                        len,
                        prio,
                    })
                })?;
                let inline = d.vec(|d| {
                    let hash = d.hash()?;
                    let kind = BlobKind::from_u8(d.u8()?)
                        .ok_or_else(|| invalid("unknown BKU2 BlobKind"))?;
                    let data = d.bytes()?;
                    Ok(InlineBlob { hash, kind, data })
                })?;
                Self::State(StateFrame {
                    topic,
                    rev,
                    base_rev,
                    acked_seq,
                    trace_id,
                    actor_role,
                    superseded,
                    body,
                    refs,
                    inline,
                })
            }
            FrameKind::GetBlobs => {
                let req_id = d.u64()?;
                let prio = d.u8()?;
                let items = d.vec(|d| {
                    Ok(BlobSliceReq {
                        hash: d.hash()?,
                        offset: d.u64()?,
                        len: d.u64()?,
                    })
                })?;
                Self::GetBlobs(GetBlobs {
                    req_id,
                    prio,
                    items,
                })
            }
            FrameKind::BlobData => {
                let req_id = d.u64()?;
                let hash = d.hash()?;
                let offset = d.u64()?;
                let total_len = d.u64()?;
                let encoding = d.u8()?;
                check(
                    Encoding::from_u8(encoding).is_some(),
                    "unsupported BKU2 BlobData encoding",
                )?;
                let payload = match d.u8()? {
                    0 => BlobPayload::Inline(d.bytes()?),
                    1 => BlobPayload::RegionFd {
                        map_len: d.u64()?,
                        slice_offset: d.u64()?,
                        slice_len: d.u64()?,
                    },
                    2 => BlobPayload::Missing,
                    _ => return Err(invalid("unknown BKU2 BlobPayload tag")),
                };
                Self::BlobData(BlobData {
                    req_id,
                    hash,
                    offset,
                    total_len,
                    encoding,
                    payload,
                })
            }
            FrameKind::Ephemeral => {
                let topic =
                    Topic::from_u8(d.u8()?).ok_or_else(|| invalid("unknown BKU2 Topic"))?;
                let key = d.u32()?;
                let seq = d.u64()?;
                let acked_seq = d.u64()?;
                let trace_id = d.u64()?;
                let kind = EphemeralKind::from_u8(d.u8()?)
                    .ok_or_else(|| invalid("unknown BKU2 EphemeralKind"))?;
                let meta = d.bytes()?;
                let payload = match d.u8()? {
                    0 => EphemeralPayload::Inline(d.bytes()?),
                    1 => EphemeralPayload::PoolSlot {
                        pool: d.u32()?,
                        slot: d.u16()?,
                        generation: d.u32()?,
                        byte_len: d.u32()?,
                    },
                    _ => return Err(invalid("unknown BKU2 EphemeralPayload tag")),
                };
                Self::Ephemeral(Ephemeral {
                    topic,
                    key,
                    seq,
                    acked_seq,
                    trace_id,
                    kind,
                    meta,
                    payload,
                })
            }
            FrameKind::Action => {
                let seq = d.u64()?;
                let trace_id = d.u64()?;
                let topic =
                    Topic::from_u8(d.u8()?).ok_or_else(|| invalid("unknown BKU2 Topic"))?;
                let coalesce_key = d.u32()?;
                let idempotency_key =
                    d.option(|d| Ok(d.take(16)?.try_into().unwrap()))?;
                let op = d.u16()?;
                let _ = ActionOp::from_u16(op).ok_or_else(|| invalid("unknown BKU2 ActionOp"))?;
                let args = d.bytes()?;
                Self::Action(Action {
                    seq,
                    trace_id,
                    topic,
                    coalesce_key,
                    idempotency_key,
                    op,
                    args,
                })
            }
            FrameKind::Reply => {
                let seq = d.u64()?;
                let trace_id = d.u64()?;
                let rev = d.u64()?;
                let status = ReplyStatus::from_u8(d.u8()?)
                    .ok_or_else(|| invalid("unknown BKU2 ReplyStatus"))?;
                let error = d.option(|d| Ok((d.str()?, d.str()?)))?;
                let value = d.option(|d| d.bytes())?;
                Self::Reply(Reply {
                    seq,
                    trace_id,
                    rev,
                    status,
                    error,
                    value,
                })
            }
        };
        d.finish()?;
        Ok(frame)
    }
}

// ============================================================================
// 4-Lane Priority Preempting Chunk Scheduler & Reassembly Demuxer
// ============================================================================

/// One wire chunk emitted by [`PriorityScheduler`].
#[derive(Debug)]
pub struct OutboundChunk {
    pub header: ChunkHeader,
    pub payload: Vec<u8>,
    #[cfg(unix)]
    pub scm_fd: Option<OwnedFd>,
}

impl OutboundChunk {
    pub fn write_to(&self, out: &mut impl Write) -> io::Result<()> {
        #[cfg(unix)]
        if self.scm_fd.is_some() {
            return Err(invalid(
                "SCM_RIGHTS chunk requires write_chunk_unix on a Unix domain socket",
            ));
        }
        check(
            !self.header.has_scm_fd(),
            "HAS_SCM_FD set without Unix SCM_RIGHTS transport",
        )?;
        out.write_all(&self.header.to_bytes()?)?;
        out.write_all(&self.payload)?;
        Ok(())
    }
}

struct QueuedTransfer {
    req_id: Option<u64>,
    frame_kind: FrameKind,
    prio: u8,
    lane: Lane,
    stream_id: u32,
    payload: Arc<Vec<u8>>,
    offset: usize,
    #[cfg(unix)]
    scm_fd: Option<OwnedFd>,
}

/// 4-lane priority scheduler (`Control=100 > Interactive=80 > Output=40 > Bulk=10`).
///
/// Slices `Bulk` frames into `<= 65536`-byte chunks and checks higher-priority lanes before
/// popping every chunk so `Control` and `Interactive` preempt in-flight `Bulk` transfers
/// between `64 KiB` chunks (`< 100 us`).
pub struct PriorityScheduler {
    next_stream_id: u32,
    lanes: [VecDeque<QueuedTransfer>; 4],
}

impl Default for PriorityScheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl PriorityScheduler {
    pub fn new() -> Self {
        Self {
            next_stream_id: 1,
            lanes: [
                VecDeque::new(),
                VecDeque::new(),
                VecDeque::new(),
                VecDeque::new(),
            ],
        }
    }

    pub fn is_empty(&self) -> bool {
        self.lanes.iter().all(VecDeque::is_empty)
    }

    fn alloc_stream_id(&mut self) -> u32 {
        let id = self.next_stream_id;
        self.next_stream_id = self.next_stream_id.wrapping_add(1).max(1);
        id
    }

    pub fn enqueue(&mut self, frame: &Frame) -> io::Result<u32> {
        self.enqueue_with_prio(frame, frame.default_prio(), None)
    }

    pub fn enqueue_with_prio(
        &mut self,
        frame: &Frame,
        prio: u8,
        req_id: Option<u64>,
    ) -> io::Result<u32> {
        let payload = Arc::new(frame.encode_payload()?);
        let lane = lane_for_prio(prio);
        let stream_id = self.alloc_stream_id();
        self.lanes[lane.as_u8() as usize].push_back(QueuedTransfer {
            req_id,
            frame_kind: frame.kind(),
            prio,
            lane,
            stream_id,
            payload,
            offset: 0,
            #[cfg(unix)]
            scm_fd: None,
        });
        Ok(stream_id)
    }

    #[cfg(unix)]
    pub fn enqueue_with_fd(
        &mut self,
        frame: &Frame,
        prio: u8,
        req_id: Option<u64>,
        fd: OwnedFd,
    ) -> io::Result<u32> {
        let payload = Arc::new(frame.encode_payload()?);
        let lane = lane_for_prio(prio);
        check(
            lane != Lane::Bulk || payload.len() <= BULK_MAX_CHUNK_LEN,
            "SCM_RIGHTS FD frame must fit in a single chunk",
        )?;
        let stream_id = self.alloc_stream_id();
        self.lanes[lane.as_u8() as usize].push_back(QueuedTransfer {
            req_id,
            frame_kind: frame.kind(),
            prio,
            lane,
            stream_id,
            payload,
            offset: 0,
            scm_fd: Some(fd),
        });
        Ok(stream_id)
    }

    /// Cancel queued transfers tagged with `req_id` that have not started transmitting yet.
    /// Returns the number of dropped transfers.
    pub fn cancel_request(&mut self, target_req_id: u64) -> usize {
        let mut removed = 0usize;
        for q in &mut self.lanes {
            let before = q.len();
            q.retain(|t| !(t.req_id == Some(target_req_id) && t.offset == 0));
            removed += before - q.len();
        }
        removed
    }

    /// Pop the next wire chunk from the highest-priority non-empty lane.
    pub fn pop_next_chunk(&mut self) -> io::Result<Option<OutboundChunk>> {
        for lane_q in &mut self.lanes {
            let Some(front) = lane_q.front_mut() else {
                continue;
            };
            let max_slice = if front.lane == Lane::Bulk {
                BULK_MAX_CHUNK_LEN
            } else {
                MAX_NON_BULK_CHUNK_LEN
            };
            let total = front.payload.len();
            let end = (front.offset + max_slice).min(total);
            let mut flags = 0u8;
            if front.offset == 0 {
                flags |= CHUNK_FLAG_FIRST;
            }
            if end == total {
                flags |= CHUNK_FLAG_LAST;
            }
            #[cfg(unix)]
            let scm_fd = if front.offset == 0 {
                front.scm_fd.take()
            } else {
                None
            };
            #[cfg(unix)]
            if scm_fd.is_some() {
                flags |= CHUNK_FLAG_HAS_SCM_FD;
            }
            let slice = front.payload[front.offset..end].to_vec();
            let header = ChunkHeader {
                frame_kind: front.frame_kind,
                prio: front.prio,
                chunk_flags: flags,
                lane: front.lane,
                stream_id: front.stream_id,
                chunk_len: slice.len() as u32,
            };
            front.offset = end;
            if front.offset >= total {
                lane_q.pop_front();
            }
            return Ok(Some(OutboundChunk {
                header,
                payload: slice,
                #[cfg(unix)]
                scm_fd,
            }));
        }
        Ok(None)
    }
}

struct PartialStream {
    frame_kind: FrameKind,
    prio: u8,
    lane: Lane,
    buf: Vec<u8>,
    #[cfg(unix)]
    scm_fd: Option<OwnedFd>,
}

/// Completed frame emitted by [`ChunkAssembler`] once `CHUNK_FLAG_LAST` arrives.
#[derive(Debug)]
pub struct InboundFrame {
    pub frame: Frame,
    pub prio: u8,
    pub lane: Lane,
    pub stream_id: u32,
    #[cfg(unix)]
    pub scm_fd: Option<OwnedFd>,
}

/// Multi-stream chunk demuxer that reassembles interleaved chunks by `stream_id`,
/// delivering preempting `Control` / `Interactive` frames immediately while `Bulk` streams
/// are mid-transfer.
#[derive(Default)]
pub struct ChunkAssembler {
    partials: BTreeMap<u32, PartialStream>,
    buffered_bytes: usize,
}

impl ChunkAssembler {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_chunk(
        &mut self,
        header: ChunkHeader,
        payload: &[u8],
        #[cfg(unix)] scm_fd: Option<OwnedFd>,
    ) -> io::Result<Option<InboundFrame>> {
        check(
            payload.len() == header.chunk_len as usize,
            "chunk payload length mismatch",
        )?;
        #[cfg(unix)]
        check(
            header.has_scm_fd() == scm_fd.is_some(),
            "HAS_SCM_FD flag does not match received SCM_RIGHTS FD",
        )?;
        #[cfg(not(unix))]
        check(
            !header.has_scm_fd(),
            "HAS_SCM_FD unsupported on non-Unix platform",
        )?;

        if header.is_first() && header.is_last() {
            check(
                !self.partials.contains_key(&header.stream_id),
                "duplicate active BKU2 stream_id",
            )?;
            let frame = Frame::decode_payload(header.frame_kind, payload)?;
            return Ok(Some(InboundFrame {
                frame,
                prio: header.prio,
                lane: header.lane,
                stream_id: header.stream_id,
                #[cfg(unix)]
                scm_fd,
            }));
        }

        if header.is_first() {
            check(
                !self.partials.contains_key(&header.stream_id),
                "duplicate FIRST chunk on active BKU2 stream_id",
            )?;
            check(
                self.partials.len() < MAX_INFLIGHT_STREAMS,
                "too many concurrent BKU2 chunked streams",
            )?;
            self.buffered_bytes = self
                .buffered_bytes
                .checked_add(payload.len())
                .filter(|&n| n <= MAX_FRAME_BYTES)
                .ok_or_else(|| invalid("BKU2 chunk reassembly budget exceeded"))?;
            self.partials.insert(
                header.stream_id,
                PartialStream {
                    frame_kind: header.frame_kind,
                    prio: header.prio,
                    lane: header.lane,
                    buf: payload.to_vec(),
                    #[cfg(unix)]
                    scm_fd,
                },
            );
            return Ok(None);
        }

        #[cfg(unix)]
        check(
            scm_fd.is_none(),
            "SCM_RIGHTS FD only permitted on FIRST chunk",
        )?;
        let entry = self
            .partials
            .get_mut(&header.stream_id)
            .ok_or_else(|| invalid("continuation chunk for unknown BKU2 stream_id"))?;
        check(
            entry.frame_kind == header.frame_kind && entry.lane == header.lane,
            "mismatched frame_kind or lane on continuation chunk",
        )?;
        check(
            entry.buf.len().saturating_add(payload.len()) <= MAX_FRAME_BYTES,
            "reassembled BKU2 frame exceeds max bytes",
        )?;
        self.buffered_bytes = self
            .buffered_bytes
            .checked_add(payload.len())
            .filter(|&n| n <= MAX_FRAME_BYTES)
            .ok_or_else(|| invalid("BKU2 chunk reassembly budget exceeded"))?;
        entry.buf.extend_from_slice(payload);

        if header.is_last() {
            let done = self.partials.remove(&header.stream_id).unwrap();
            self.buffered_bytes = self.buffered_bytes.saturating_sub(done.buf.len());
            let frame = Frame::decode_payload(done.frame_kind, &done.buf)?;
            return Ok(Some(InboundFrame {
                frame,
                prio: done.prio,
                lane: done.lane,
                stream_id: header.stream_id,
                #[cfg(unix)]
                scm_fd: done.scm_fd,
            }));
        }
        Ok(None)
    }
}

/// Read one chunk from a standard `Read` stream (no `SCM_RIGHTS` ancillary data).
/// Returns `Ok(None)` on clean EOF at a chunk boundary.
pub fn read_chunk_plain(r: &mut impl Read) -> io::Result<Option<(ChunkHeader, Vec<u8>)>> {
    let mut hdr_bytes = [0u8; CHUNK_HEADER_LEN];
    let first_n = loop {
        match r.read(&mut hdr_bytes[..1]) {
            Ok(0) => return Ok(None),
            Ok(n) => break n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    };
    r.read_exact(&mut hdr_bytes[first_n..])?;
    let hdr = ChunkHeader::from_bytes(&hdr_bytes)?;
    check(
        !hdr.has_scm_fd(),
        "HAS_SCM_FD chunk requires Unix recv_chunk_unix",
    )?;
    let mut payload = vec![0u8; hdr.chunk_len as usize];
    r.read_exact(&mut payload)?;
    Ok(Some((hdr, payload)))
}

// ============================================================================
// Unix AF_UNIX `SCM_RIGHTS` Send / Receive Helpers
// ============================================================================

#[cfg(unix)]
fn set_cloexec(fd: RawFd) -> io::Result<()> {
    // SAFETY: valid open fd just received from kernel recvmsg.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
    if flags < 0 {
        return Err(io::Error::last_os_error());
    }
    if unsafe { libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(unix)]
fn write_all_raw_fd(sock_fd: RawFd, mut data: &[u8]) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    let flags = libc::MSG_NOSIGNAL;
    #[cfg(not(target_os = "linux"))]
    let flags = 0;

    while !data.is_empty() {
        // SAFETY: `data` is a valid slice and `sock_fd` is a live socket descriptor.
        let n = unsafe { libc::send(sock_fd, data.as_ptr().cast(), data.len(), flags) };
        if n > 0 {
            data = &data[n as usize..];
        } else if n == 0 {
            return Err(io::Error::from(io::ErrorKind::WriteZero));
        } else {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
    }
    Ok(())
}

/// Write an [`OutboundChunk`] to a Unix domain `SOCK_STREAM` socket, attaching 1 file descriptor
/// via `SCM_RIGHTS` when `chunk.scm_fd` is `Some`.
#[cfg(unix)]
pub fn write_chunk_unix(sock: &impl AsRawFd, chunk: &OutboundChunk) -> io::Result<()> {
    let sock_fd = sock.as_raw_fd();
    let hdr_bytes = chunk.header.to_bytes()?;
    let Some(ref fd_to_send) = chunk.scm_fd else {
        check(
            !chunk.header.has_scm_fd(),
            "HAS_SCM_FD set without scm_fd",
        )?;
        write_all_raw_fd(sock_fd, &hdr_bytes)?;
        write_all_raw_fd(sock_fd, &chunk.payload)?;
        return Ok(());
    };
    check(
        chunk.header.has_scm_fd(),
        "scm_fd present without HAS_SCM_FD flag",
    )?;

    let mut combined = Vec::with_capacity(CHUNK_HEADER_LEN + chunk.payload.len());
    combined.extend_from_slice(&hdr_bytes);
    combined.extend_from_slice(&chunk.payload);

    let raw_attach: RawFd = fd_to_send.as_raw_fd();
    let cmsg_space = unsafe { libc::CMSG_SPACE(std::mem::size_of::<RawFd>() as _) as usize };
    let mut cmsg_buf = vec![0u64; cmsg_space.div_ceil(8)];
    let mut iov = libc::iovec {
        iov_base: combined.as_ptr().cast_mut().cast(),
        iov_len: combined.len(),
    };

    // SAFETY: zeroed msghdr with properly aligned cmsg buffer sized by CMSG_SPACE(sizeof(RawFd)).
    let sent = unsafe {
        let mut msg: libc::msghdr = std::mem::zeroed();
        msg.msg_iov = &mut iov;
        msg.msg_iovlen = 1;
        msg.msg_control = cmsg_buf.as_mut_ptr().cast();
        msg.msg_controllen = cmsg_space as _;

        let cmsg = libc::CMSG_FIRSTHDR(&msg);
        if cmsg.is_null() {
            return Err(invalid("CMSG_FIRSTHDR returned null"));
        }
        (*cmsg).cmsg_level = libc::SOL_SOCKET;
        (*cmsg).cmsg_type = libc::SCM_RIGHTS;
        (*cmsg).cmsg_len = libc::CMSG_LEN(std::mem::size_of::<RawFd>() as _) as _;
        std::ptr::copy_nonoverlapping(
            std::ptr::from_ref(&raw_attach).cast::<u8>(),
            libc::CMSG_DATA(cmsg),
            std::mem::size_of::<RawFd>(),
        );

        #[cfg(target_os = "linux")]
        let send_flags = libc::MSG_NOSIGNAL;
        #[cfg(not(target_os = "linux"))]
        let send_flags = 0;

        loop {
            let n = libc::sendmsg(sock_fd, &msg, send_flags);
            if n >= 0 {
                break n as usize;
            }
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
    };
    if sent == 0 {
        return Err(io::Error::from(io::ErrorKind::WriteZero));
    }
    if sent < combined.len() {
        write_all_raw_fd(sock_fd, &combined[sent..])?;
    }
    Ok(())
}

/// Raw chunk tuple returned by [`recv_chunk_unix`].
#[cfg(unix)]
pub type UnixRawChunk = (ChunkHeader, Vec<u8>, Option<OwnedFd>);

/// Read one chunk (and optional `SCM_RIGHTS` `OwnedFd`) from a Unix domain `SOCK_STREAM` socket.
/// Returns `Ok(None)` on clean EOF before the first header byte.
#[cfg(unix)]
pub fn recv_chunk_unix(sock: &impl AsRawFd) -> io::Result<Option<UnixRawChunk>> {
    let sock_fd = sock.as_raw_fd();
    let mut hdr_bytes = [0u8; CHUNK_HEADER_LEN];
    let mut captured_fd: Option<OwnedFd> = None;

    let recv_into = |dst: &mut [u8], captured: &mut Option<OwnedFd>| -> io::Result<usize> {
        let cmsg_space = unsafe { libc::CMSG_SPACE(std::mem::size_of::<RawFd>() as _) as usize };
        let mut cmsg_buf = vec![0u64; cmsg_space.div_ceil(8)];
        let mut iov = libc::iovec {
            iov_base: dst.as_mut_ptr().cast(),
            iov_len: dst.len(),
        };
        // SAFETY: `dst` and `cmsg_buf` outlive `recvmsg`; any returned descriptors are immediately
        // wrapped in `OwnedFd` so they can never leak.
        unsafe {
            let mut msg: libc::msghdr = std::mem::zeroed();
            msg.msg_iov = &mut iov;
            msg.msg_iovlen = 1;
            msg.msg_control = cmsg_buf.as_mut_ptr().cast();
            msg.msg_controllen = cmsg_space as _;

            #[cfg(target_os = "linux")]
            let recv_flags = libc::MSG_CMSG_CLOEXEC;
            #[cfg(not(target_os = "linux"))]
            let recv_flags = 0;

            let n = loop {
                let r = libc::recvmsg(sock_fd, &mut msg, recv_flags);
                if r >= 0 {
                    break r as usize;
                }
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            };
            if (msg.msg_flags & libc::MSG_CTRUNC) != 0 {
                return Err(invalid("truncated SCM_RIGHTS control message"));
            }
            let mut cmsg = libc::CMSG_FIRSTHDR(&msg);
            while !cmsg.is_null() {
                if (*cmsg).cmsg_level == libc::SOL_SOCKET && (*cmsg).cmsg_type == libc::SCM_RIGHTS {
                    let data_ptr = libc::CMSG_DATA(cmsg);
                    let base_ptr = cmsg.cast::<u8>();
                    let used_hdr = data_ptr.offset_from(base_ptr) as usize;
                    let cmsg_len = (*cmsg).cmsg_len as usize;
                    if cmsg_len >= used_hdr {
                        let fd_bytes = cmsg_len - used_hdr;
                        let count = fd_bytes / std::mem::size_of::<RawFd>();
                        for i in 0..count {
                            let mut raw: RawFd = -1;
                            std::ptr::copy_nonoverlapping(
                                data_ptr.add(i * std::mem::size_of::<RawFd>()),
                                std::ptr::from_mut(&mut raw).cast::<u8>(),
                                std::mem::size_of::<RawFd>(),
                            );
                            if raw >= 0 {
                                let owned = OwnedFd::from_raw_fd(raw);
                                #[cfg(not(target_os = "linux"))]
                                {
                                    let _ = set_cloexec(owned.as_raw_fd());
                                }
                                let _ = set_cloexec(owned.as_raw_fd());
                                if captured.is_none() {
                                    *captured = Some(owned);
                                } else {
                                    drop(owned);
                                    return Err(invalid("multiple SCM_RIGHTS FDs in one chunk"));
                                }
                            }
                        }
                    }
                }
                cmsg = libc::CMSG_NXTHDR(&msg, cmsg);
            }
            Ok(n)
        }
    };

    let first = recv_into(&mut hdr_bytes[..], &mut captured_fd)?;
    if first == 0 {
        return Ok(None);
    }
    let mut got = first;
    while got < CHUNK_HEADER_LEN {
        let n = recv_into(&mut hdr_bytes[got..], &mut captured_fd)?;
        if n == 0 {
            return Err(io::Error::from(io::ErrorKind::UnexpectedEof));
        }
        got += n;
    }

    let hdr = ChunkHeader::from_bytes(&hdr_bytes)?;
    let mut payload = vec![0u8; hdr.chunk_len as usize];
    let mut p_got = 0usize;
    while p_got < payload.len() {
        let n = if hdr.has_scm_fd() && captured_fd.is_none() {
            recv_into(&mut payload[p_got..], &mut captured_fd)?
        } else {
            // Plain recv without cmsg buffer once FD (if any) was already captured.
            let r = unsafe {
                libc::recv(
                    sock_fd,
                    payload[p_got..].as_mut_ptr().cast(),
                    payload.len() - p_got,
                    0,
                )
            };
            if r < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            r as usize
        };
        if n == 0 {
            return Err(io::Error::from(io::ErrorKind::UnexpectedEof));
        }
        p_got += n;
    }

    check(
        hdr.has_scm_fd() == captured_fd.is_some(),
        "HAS_SCM_FD header flag mismatch with received SCM_RIGHTS FD",
    )?;
    Ok(Some((hdr, payload, captured_fd)))
}

/// Borrow helper for duplicating an existing FD into an `OwnedFd` ready to pass to
/// [`PriorityScheduler::enqueue_with_fd`].
#[cfg(unix)]
pub fn duplicate_fd(fd: BorrowedFd<'_>) -> io::Result<OwnedFd> {
    fd.try_clone_to_owned()
}

// ============================================================================
// 3-Slot `PoolSlot` Shared-Memory / Lease Ring Tracker
// ============================================================================

/// Number of slots in a [`PoolSlotRing`] (`3`-slot triple-buffered ring).
pub const POOL_RING_SLOTS: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcquiredPoolSlot {
    pub pool: u32,
    pub slot: u16,
    pub generation: u32,
    pub byte_len: u32,
    pub first_bind: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolReleaseError {
    WrongPool,
    InvalidSlot,
    NotInFlight,
    StaleGeneration { expected: u32, got: u32 },
}

#[derive(Clone, Copy, Debug, Default)]
struct PoolSlotEntry {
    generation: u32,
    in_flight: bool,
    bound_to_peer: bool,
    byte_len: u32,
}

/// 3-slot `PoolSlot` generation-fenced ring tracker for zero-ABA `Ephemeral::PoolSlot` frames.
///
/// Blocks reuse of any slot whose `in_flight` bit is set until the client explicitly acknowledges
/// GPU/read completion with `Control::Release { pool, slot, generation }`, rejecting stale or
/// mismatched generations.
#[derive(Debug)]
pub struct PoolSlotRing {
    pool: u32,
    cursor: usize,
    slots: [PoolSlotEntry; POOL_RING_SLOTS],
}

impl PoolSlotRing {
    pub const fn new(pool: u32) -> Self {
        Self {
            pool,
            cursor: 0,
            slots: [
                PoolSlotEntry {
                    generation: 0,
                    in_flight: false,
                    bound_to_peer: false,
                    byte_len: 0,
                };
                POOL_RING_SLOTS
            ],
        }
    }

    pub const fn pool_id(&self) -> u32 {
        self.pool
    }

    pub fn in_flight_count(&self) -> usize {
        self.slots.iter().filter(|s| s.in_flight).count()
    }

    /// Acquire the next free slot in `0..3`, incrementing its monotonic `generation` (`>= 1`).
    /// Returns `None` if all 3 slots are currently in-flight awaiting `Control::Release`.
    pub fn try_acquire(&mut self, byte_len: u32) -> Option<AcquiredPoolSlot> {
        for offset in 0..POOL_RING_SLOTS {
            let idx = (self.cursor + offset) % POOL_RING_SLOTS;
            if !self.slots[idx].in_flight {
                self.cursor = (idx + 1) % POOL_RING_SLOTS;
                let entry = &mut self.slots[idx];
                entry.generation = entry.generation.wrapping_add(1).max(1);
                entry.in_flight = true;
                entry.byte_len = byte_len;
                let first_bind = !entry.bound_to_peer;
                entry.bound_to_peer = true;
                return Some(AcquiredPoolSlot {
                    pool: self.pool,
                    slot: idx as u16,
                    generation: entry.generation,
                    byte_len,
                    first_bind,
                });
            }
        }
        None
    }

    /// Release an in-flight `(pool, slot, generation)`, strictly rejecting wrong `pool`, invalid
    /// `slot`, already-free slots, or stale `generation`.
    pub fn release(
        &mut self,
        pool: u32,
        slot: u16,
        generation: u32,
    ) -> Result<(), PoolReleaseError> {
        if pool != self.pool {
            return Err(PoolReleaseError::WrongPool);
        }
        let idx = usize::from(slot);
        if idx >= POOL_RING_SLOTS {
            return Err(PoolReleaseError::InvalidSlot);
        }
        let entry = &mut self.slots[idx];
        if !entry.in_flight {
            return Err(PoolReleaseError::NotInFlight);
        }
        if entry.generation != generation {
            return Err(PoolReleaseError::StaleGeneration {
                expected: entry.generation,
                got: generation,
            });
        }
        entry.in_flight = false;
        Ok(())
    }
}
// =============================================================================
// Generic `ba-ext` v2 Binary Body Codecs (Zero JSON, Zero Domain Hardcoding)
// =============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtStateSyncEntry {
    pub entity: String,
    pub slot_id: String,
    pub blake3: [u8; 32],
    pub bytes: Vec<u8>,
}

fn push_ext_bytes(out: &mut Vec<u8>, b: &[u8]) {
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(b);
}

fn push_ext_str(out: &mut Vec<u8>, s: &str) {
    push_ext_bytes(out, s.as_bytes());
}

pub fn encode_ext_state_sync(entries: &[ExtStateSyncEntry]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for e in entries {
        push_ext_str(&mut out, &e.entity);
        push_ext_str(&mut out, &e.slot_id);
        out.extend_from_slice(&e.blake3);
        push_ext_bytes(&mut out, &e.bytes);
    }
    out
}

pub fn decode_ext_state_sync(body: &[u8]) -> io::Result<Vec<ExtStateSyncEntry>> {
    let mut d = BufDec::new(body);
    let count = d.count()?;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let entity = d.str()?;
        let slot_id = d.str()?;
        let blake3 = d.hash()?;
        let bytes = d.bytes()?;
        out.push(ExtStateSyncEntry {
            entity,
            slot_id,
            blake3,
            bytes,
        });
    }
    d.finish()?;
    Ok(out)
}

pub fn encode_ext_state_get_args(entity: &str, slot_id: &str) -> Vec<u8> {
    let mut out = Vec::new();
    push_ext_str(&mut out, entity);
    push_ext_str(&mut out, slot_id);
    out
}

pub fn decode_ext_state_get_args(args: &[u8]) -> io::Result<(String, String)> {
    let mut d = BufDec::new(args);
    let entity = d.str()?;
    let slot_id = d.str()?;
    d.finish()?;
    Ok((entity, slot_id))
}

pub fn encode_ext_state_get_reply(found: bool, blake3: [u8; 32], bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(37 + bytes.len());
    out.push(u8::from(found));
    out.extend_from_slice(&blake3);
    push_ext_bytes(&mut out, bytes);
    out
}

pub fn decode_ext_state_get_reply(val: &[u8]) -> io::Result<(bool, [u8; 32], Vec<u8>)> {
    let mut d = BufDec::new(val);
    let found = d.u8()? != 0;
    let blake3 = d.hash()?;
    let bytes = d.bytes()?;
    d.finish()?;
    Ok((found, blake3, bytes))
}

pub fn encode_ext_state_set_args(entity: &str, slot_id: &str, bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    push_ext_str(&mut out, entity);
    push_ext_str(&mut out, slot_id);
    push_ext_bytes(&mut out, bytes);
    out
}

pub fn decode_ext_state_set_args(args: &[u8]) -> io::Result<(String, String, Vec<u8>)> {
    let mut d = BufDec::new(args);
    let entity = d.str()?;
    let slot_id = d.str()?;
    let bytes = d.bytes()?;
    d.finish()?;
    Ok((entity, slot_id, bytes))
}

pub fn encode_ext_state_set_reply(blake3: [u8; 32], len: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(36);
    out.extend_from_slice(&blake3);
    out.extend_from_slice(&len.to_le_bytes());
    out
}

pub fn decode_ext_state_set_reply(val: &[u8]) -> io::Result<([u8; 32], u32)> {
    let mut d = BufDec::new(val);
    let blake3 = d.hash()?;
    let len = d.u32()?;
    d.finish()?;
    Ok((blake3, len))
}

pub fn encode_ext_op_call_args(op_name: &str, req: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    push_ext_str(&mut out, op_name);
    push_ext_bytes(&mut out, req);
    out
}

pub fn decode_ext_op_call_args(args: &[u8]) -> io::Result<(String, Vec<u8>)> {
    let mut d = BufDec::new(args);
    let op_name = d.str()?;
    let req = d.bytes()?;
    d.finish()?;
    Ok((op_name, req))
}

pub fn encode_ext_op_call_reply(resp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + resp.len());
    push_ext_bytes(&mut out, resp);
    out
}

pub fn decode_ext_op_call_reply(val: &[u8]) -> io::Result<Vec<u8>> {
    let mut d = BufDec::new(val);
    let resp = d.bytes()?;
    d.finish()?;
    Ok(resp)
}

pub fn encode_ext_panel_v2_args(panel_id: &str, entity: &str) -> Vec<u8> {
    let mut out = Vec::new();
    push_ext_str(&mut out, panel_id);
    push_ext_str(&mut out, entity);
    out
}

pub fn decode_ext_panel_v2_args(args: &[u8]) -> io::Result<(String, String)> {
    let mut d = BufDec::new(args);
    let panel_id = d.str()?;
    let entity = d.str()?;
    d.finish()?;
    Ok((panel_id, entity))
}

pub fn encode_ext_overlay_v2_args(
    overlay_id: &str,
    entity: &str,
    frame: f32,
    event: &[u8],
) -> Vec<u8> {
    let mut out = Vec::new();
    push_ext_str(&mut out, overlay_id);
    push_ext_str(&mut out, entity);
    out.extend_from_slice(&frame.to_le_bytes());
    push_ext_bytes(&mut out, event);
    out
}

pub fn decode_ext_overlay_v2_args(args: &[u8]) -> io::Result<(String, String, f32, Vec<u8>)> {
    let mut d = BufDec::new(args);
    let overlay_id = d.str()?;
    let entity = d.str()?;
    let frame = d.f32()?;
    let event = d.bytes()?;
    d.finish()?;
    Ok((overlay_id, entity, frame, event))
}

pub fn encode_ext_overlay_v2_reply(bov1: &[u8], updated_state: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + bov1.len() + updated_state.len());
    push_ext_bytes(&mut out, bov1);
    push_ext_bytes(&mut out, updated_state);
    out
}

pub fn decode_ext_overlay_v2_reply(val: &[u8]) -> io::Result<(Vec<u8>, Vec<u8>)> {
    let mut d = BufDec::new(val);
    let bov1 = d.bytes()?;
    let updated_state = d.bytes()?;
    d.finish()?;
    Ok((bov1, updated_state))
}

pub fn encode_ephem_ext_state_meta(entity: &str, slot_id: &str) -> Vec<u8> {
    encode_ext_state_get_args(entity, slot_id)
}

pub fn decode_ephem_ext_state_meta(meta: &[u8]) -> io::Result<(String, String)> {
    decode_ext_state_get_args(meta)
}