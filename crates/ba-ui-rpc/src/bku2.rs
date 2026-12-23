//! `BKU2` binary session protocol & generic `ba-ext` v2 wire frames.
//!
//! Zero JSON on the wire. Packed little-endian encoding matching `packages/baku_client/bku2.blood`
//! byte-for-byte.

use std::io::{self, Read, Write};

pub const MAGIC: [u8; 4] = *b"BKU2";
pub const PROTO_VERSION: u32 = 2;
pub const SCHEMA_HASH: [u8; 32] = *b"BKU2_BSG1_BMOT1_V2_SCHEMA_000001";
pub const DEFAULT_INLINE_LIMIT: u32 = 32_768;
pub const DEFAULT_CREDIT_BYTES: u64 = 16 * 1024 * 1024;
pub const CHUNK_HEADER_LEN: usize = 12;
pub const BULK_MAX_CHUNK_LEN: usize = 65_536;
pub const MAX_FRAME_BYTES: usize = ba_protocol::watch::HEADER + ba_protocol::watch::TOTAL;

pub const PRIO_CONTROL: u8 = 100;
pub const PRIO_INTERACTIVE: u8 = 80;
pub const PRIO_OUTPUT: u8 = 40;
pub const PRIO_BULK: u8 = 10;

pub const CHUNK_FLAG_FIRST: u8 = 0x01;
pub const CHUNK_FLAG_LAST: u8 = 0x02;
pub const CHUNK_FLAG_HAS_SCM_FD: u8 = 0x04;

pub const FRAME_HELLO: u8 = 1;
pub const FRAME_CONTROL: u8 = 2;
pub const FRAME_STATE: u8 = 3;
pub const FRAME_GET_BLOBS: u8 = 4;
pub const FRAME_BLOB_DATA: u8 = 5;
pub const FRAME_EPHEMERAL: u8 = 6;
pub const FRAME_ACTION: u8 = 7;
pub const FRAME_REPLY: u8 = 8;

pub const CTRL_SUBSCRIBE: u8 = 0;
pub const CTRL_UNSUBSCRIBE: u8 = 1;
pub const CTRL_CANCEL: u8 = 2;
pub const CTRL_RELEASE: u8 = 3;
pub const CTRL_CREDIT: u8 = 4;

pub const TOPIC_SCENE: u8 = 1;
pub const TOPIC_STUDIO_PANEL: u8 = 2;
pub const TOPIC_STUDIO_OVERLAY: u8 = 3;
pub const TOPIC_ANIM_TIMELINE: u8 = 4;
pub const TOPIC_CYCLES_LIVE: u8 = 5;
pub const TOPIC_FARM_WATCH: u8 = 6;
pub const TOPIC_EDIT_SESSION: u8 = 7;
pub const TOPIC_LOGS: u8 = 8;
pub const TOPIC_EXT_STATE: u8 = 9;

pub const EPHEM_LIVE_BONE_POSE: u8 = 1;
pub const EPHEM_CYCLES_PROGRESSIVE: u8 = 2;
pub const EPHEM_EXT_STATE: u8 = 3;
pub const EPHEM_EXT_OVERLAY: u8 = 4;

pub const ACT_SET_FRAME: u16 = 1;
pub const ACT_EXT_LIST: u16 = 2;
pub const ACT_EXT_PANEL: u16 = 3;
pub const ACT_EXT_OVERLAY: u16 = 4;
pub const ACT_EXT_INVOKE: u16 = 5;
pub const ACT_DRAG_HANDLE: u16 = 6;
pub const ACT_CLIP_SELECT: u16 = 7;
pub const ACT_ANIM_KEYS_LIST: u16 = 8;
pub const ACT_ANIM_KEYS_EDIT: u16 = 9;
pub const ACT_SCENE_LINT: u16 = 10;
pub const ACT_CYCLES_PREVIEW: u16 = 11;
pub const ACT_PERF_DUMP: u16 = 12;
pub const ACT_SESSION_LIST: u16 = 13;
pub const ACT_EXT_STATE_GET: u16 = 14;
pub const ACT_EXT_STATE_SET: u16 = 15;
pub const ACT_EXT_OP_CALL: u16 = 16;
pub const ACT_EXT_PANEL_V2: u16 = 17;
pub const ACT_EXT_OVERLAY_V2: u16 = 18;
pub const ACT_EXT_V2_LIST: u16 = 19;

fn invalid(msg: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkHeader {
    pub frame_kind: u8,
    pub prio: u8,
    pub chunk_flags: u8,
    pub lane: u8,
    pub stream_id: u32,
    pub chunk_len: u32,
}

impl ChunkHeader {
    pub fn encode(&self) -> [u8; CHUNK_HEADER_LEN] {
        let mut out = [0u8; CHUNK_HEADER_LEN];
        out[0] = self.frame_kind;
        out[1] = self.prio;
        out[2] = self.chunk_flags;
        out[3] = self.lane;
        out[4..8].copy_from_slice(&self.stream_id.to_le_bytes());
        out[8..12].copy_from_slice(&self.chunk_len.to_le_bytes());
        out
    }

    pub fn decode(raw: &[u8; CHUNK_HEADER_LEN]) -> io::Result<Self> {
        let frame_kind = raw[0];
        let prio = raw[1];
        let chunk_flags = raw[2];
        let lane = raw[3];
        if !(1..=8).contains(&frame_kind) || lane > 3 || chunk_flags > 7 {
            return Err(invalid("invalid BKU2 chunk header"));
        }
        let stream_id = u32::from_le_bytes(raw[4..8].try_into().unwrap());
        let chunk_len = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        if (chunk_len as usize) > MAX_FRAME_BYTES {
            return Err(invalid("BKU2 chunk length exceeds maximum frame size"));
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

pub fn write_frame(
    w: &mut impl Write,
    frame_kind: u8,
    prio: u8,
    lane: u8,
    stream_id: u32,
    payload: &[u8],
) -> io::Result<()> {
    if payload.is_empty() {
        let hdr = ChunkHeader {
            frame_kind,
            prio,
            chunk_flags: CHUNK_FLAG_FIRST | CHUNK_FLAG_LAST,
            lane,
            stream_id,
            chunk_len: 0,
        };
        w.write_all(&hdr.encode())?;
        return w.flush();
    }
    let chunk_cap = if lane == 3 {
        BULK_MAX_CHUNK_LEN
    } else {
        payload.len()
    };
    let mut off = 0usize;
    while off < payload.len() {
        let step = (payload.len() - off).min(chunk_cap);
        let first = off == 0;
        let last = off + step == payload.len();
        let flags = (if first { CHUNK_FLAG_FIRST } else { 0 })
            | (if last { CHUNK_FLAG_LAST } else { 0 });
        let hdr = ChunkHeader {
            frame_kind,
            prio,
            chunk_flags: flags,
            lane,
            stream_id,
            chunk_len: u32::try_from(step).map_err(|_| invalid("chunk len overflow"))?,
        };
        w.write_all(&hdr.encode())?;
        w.write_all(&payload[off..off + step])?;
        off += step;
    }
    w.flush()
}

/// Read one complete reassembled frame (blocking on stream). Returns `Ok(None)` on clean EOF.
pub fn read_frame(r: &mut impl Read) -> io::Result<Option<(u8, Vec<u8>)>> {
    let mut kind = 0u8;
    let mut payload = Vec::new();
    let mut started = false;
    loop {
        let mut raw = [0u8; CHUNK_HEADER_LEN];
        match r.read_exact(&mut raw) {
            Ok(()) => {}
            Err(e) if !started && e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(e) => return Err(e),
        }
        let hdr = ChunkHeader::decode(&raw)?;
        if !started {
            if (hdr.chunk_flags & CHUNK_FLAG_FIRST) == 0 {
                return Err(invalid("BKU2 frame missing FIRST flag"));
            }
            kind = hdr.frame_kind;
            started = true;
        } else if hdr.frame_kind != kind {
            return Err(invalid("interleaved BKU2 frame kind mismatch"));
        }
        let len = hdr.chunk_len as usize;
        if payload.len().saturating_add(len) > MAX_FRAME_BYTES {
            return Err(invalid("BKU2 reassembled frame exceeds maximum size"));
        }
        let old = payload.len();
        payload.resize(old + len, 0);
        if len > 0 {
            r.read_exact(&mut payload[old..])?;
        }
        if (hdr.chunk_flags & CHUNK_FLAG_LAST) != 0 {
            return Ok(Some((kind, payload)));
        }
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, at: 0 }
    }
    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let end = self.at.checked_add(n).ok_or_else(|| invalid("offset overflow"))?;
        if end > self.buf.len() {
            return Err(invalid("truncated BKU2 payload"));
        }
        let s = &self.buf[self.at..end];
        self.at = end;
        Ok(s)
    }
    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> io::Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> io::Result<f32> {
        let v = f32::from_le_bytes(self.take(4)?.try_into().unwrap());
        if !v.is_finite() {
            return Err(invalid("non-finite float in BKU2 frame"));
        }
        Ok(v)
    }
    fn str(&mut self) -> io::Result<String> {
        let n = self.u32()? as usize;
        let b = self.take(n)?;
        std::str::from_utf8(b)
            .map(str::to_owned)
            .map_err(|_| invalid("invalid UTF-8 in BKU2 string"))
    }
    fn bytes(&mut self) -> io::Result<Vec<u8>> {
        let n = self.u32()? as usize;
        Ok(self.take(n)?.to_vec())
    }
    fn finish(&self) -> io::Result<()> {
        if self.at != self.buf.len() {
            return Err(invalid("trailing bytes in BKU2 payload"));
        }
        Ok(())
    }
}

fn push_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn push_bytes(out: &mut Vec<u8>, b: &[u8]) {
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(b);
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hello {
    pub proto: u32,
    pub schema_hash: [u8; 32],
    pub caps: u32,
    pub inline_limit: u32,
    pub credit_bytes: u64,
    pub auth_cap: Vec<u8>,
}

impl Hello {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(56 + self.auth_cap.len());
        out.extend_from_slice(&self.proto.to_le_bytes());
        out.extend_from_slice(&self.schema_hash);
        out.extend_from_slice(&self.caps.to_le_bytes());
        out.extend_from_slice(&self.inline_limit.to_le_bytes());
        out.extend_from_slice(&self.credit_bytes.to_le_bytes());
        push_bytes(&mut out, &self.auth_cap);
        out
    }

    pub fn decode(payload: &[u8]) -> io::Result<Self> {
        let mut r = Reader::new(payload);
        let proto = r.u32()?;
        let schema_hash: [u8; 32] = r.take(32)?.try_into().unwrap();
        let caps = r.u32()?;
        let inline_limit = r.u32()?;
        let credit_bytes = r.u64()?;
        let auth_cap = r.bytes()?;
        r.finish()?;
        if proto != PROTO_VERSION || schema_hash != SCHEMA_HASH {
            return Err(invalid("BKU2 Hello protocol/schema mismatch"));
        }
        Ok(Self {
            proto,
            schema_hash,
            caps,
            inline_limit,
            credit_bytes,
            auth_cap,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Control {
    Subscribe {
        topic: u8,
        subject: String,
        max_hz: u16,
        base_rev: u64,
    },
    Unsubscribe {
        topic: u8,
        subject: String,
    },
    Cancel {
        req_id: u64,
    },
    Release {
        pool: u32,
        slot: u16,
        generation: u32,
    },
    Credit {
        bytes: u64,
    },
}

impl Control {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        match self {
            Self::Subscribe {
                topic,
                subject,
                max_hz,
                base_rev,
            } => {
                out.push(CTRL_SUBSCRIBE);
                out.push(*topic);
                push_str(&mut out, subject);
                out.extend_from_slice(&max_hz.to_le_bytes());
                out.extend_from_slice(&base_rev.to_le_bytes());
            }
            Self::Unsubscribe { topic, subject } => {
                out.push(CTRL_UNSUBSCRIBE);
                out.push(*topic);
                push_str(&mut out, subject);
            }
            Self::Cancel { req_id } => {
                out.push(CTRL_CANCEL);
                out.extend_from_slice(&req_id.to_le_bytes());
            }
            Self::Release { pool, slot, generation } => {
                out.push(CTRL_RELEASE);
                out.extend_from_slice(&pool.to_le_bytes());
                out.extend_from_slice(&slot.to_le_bytes());
                out.extend_from_slice(&generation.to_le_bytes());
            }
            Self::Credit { bytes } => {
                out.push(CTRL_CREDIT);
                out.extend_from_slice(&bytes.to_le_bytes());
            }
        }
        out
    }

    pub fn decode(payload: &[u8]) -> io::Result<Self> {
        let mut r = Reader::new(payload);
        let op = r.u8()?;
        let out = match op {
            CTRL_SUBSCRIBE => Self::Subscribe {
                topic: r.u8()?,
                subject: r.str()?,
                max_hz: r.u16()?,
                base_rev: r.u64()?,
            },
            CTRL_UNSUBSCRIBE => Self::Unsubscribe {
                topic: r.u8()?,
                subject: r.str()?,
            },
            CTRL_CANCEL => Self::Cancel { req_id: r.u64()? },
            CTRL_RELEASE => Self::Release {
                pool: r.u32()?,
                slot: r.u16()?,
                generation: r.u32()?,
            },
            CTRL_CREDIT => Self::Credit { bytes: r.u64()? },
            _ => return Err(invalid("unknown BKU2 control op")),
        };
        r.finish()?;
        Ok(out)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateFrame {
    pub topic: u8,
    pub rev: u64,
    pub base_rev: u64,
    pub acked_seq: u64,
    pub trace_id: u64,
    pub actor_role: u8,
    pub superseded: u8,
    pub body: Vec<u8>,
}

impl StateFrame {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(47 + self.body.len());
        out.push(self.topic);
        out.extend_from_slice(&self.rev.to_le_bytes());
        out.extend_from_slice(&self.base_rev.to_le_bytes());
        out.extend_from_slice(&self.acked_seq.to_le_bytes());
        out.extend_from_slice(&self.trace_id.to_le_bytes());
        out.push(self.actor_role);
        out.push(self.superseded);
        push_bytes(&mut out, &self.body);
        out.extend_from_slice(&0u32.to_le_bytes()); // refs count = 0
        out.extend_from_slice(&0u32.to_le_bytes()); // inline count = 0
        out
    }

    pub fn decode(payload: &[u8]) -> io::Result<Self> {
        let mut r = Reader::new(payload);
        let topic = r.u8()?;
        let rev = r.u64()?;
        let base_rev = r.u64()?;
        let acked_seq = r.u64()?;
        let trace_id = r.u64()?;
        let actor_role = r.u8()?;
        let superseded = r.u8()?;
        let body = r.bytes()?;
        let refs_count = r.u32()? as usize;
        for _ in 0..refs_count {
            let _ = r.take(42)?;
        }
        let inline_count = r.u32()? as usize;
        for _ in 0..inline_count {
            let _ = r.take(33)?;
            let _ = r.bytes()?;
        }
        r.finish()?;
        Ok(Self {
            topic,
            rev,
            base_rev,
            acked_seq,
            trace_id,
            actor_role,
            superseded,
            body,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EphemeralFrame {
    pub topic: u8,
    pub key: u32,
    pub seq: u64,
    pub acked_seq: u64,
    pub trace_id: u64,
    pub kind: u8,
    pub meta: Vec<u8>,
    pub data: Vec<u8>,
}

impl EphemeralFrame {
    pub fn encode_inline(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(39 + self.meta.len() + self.data.len());
        out.push(self.topic);
        out.extend_from_slice(&self.key.to_le_bytes());
        out.extend_from_slice(&self.seq.to_le_bytes());
        out.extend_from_slice(&self.acked_seq.to_le_bytes());
        out.extend_from_slice(&self.trace_id.to_le_bytes());
        out.push(self.kind);
        push_bytes(&mut out, &self.meta);
        out.push(0); // inline
        push_bytes(&mut out, &self.data);
        out
    }

    pub fn decode(payload: &[u8]) -> io::Result<Self> {
        let mut r = Reader::new(payload);
        let topic = r.u8()?;
        let key = r.u32()?;
        let seq = r.u64()?;
        let acked_seq = r.u64()?;
        let trace_id = r.u64()?;
        let kind = r.u8()?;
        let meta = r.bytes()?;
        let mode = r.u8()?;
        let data = if mode == 0 {
            r.bytes()?
        } else if mode == 1 {
            let _ = r.take(14)?;
            Vec::new()
        } else {
            return Err(invalid("unknown BKU2 ephemeral payload mode"));
        };
        r.finish()?;
        Ok(Self {
            topic,
            key,
            seq,
            acked_seq,
            trace_id,
            kind,
            meta,
            data,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActionFrame {
    pub seq: u64,
    pub trace_id: u64,
    pub topic: u8,
    pub coalesce_key: u32,
    pub idempotency_key: Option<[u8; 16]>,
    pub op: u16,
    pub args: Vec<u8>,
}

impl ActionFrame {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(28 + self.args.len() + 16);
        out.extend_from_slice(&self.seq.to_le_bytes());
        out.extend_from_slice(&self.trace_id.to_le_bytes());
        out.push(self.topic);
        out.extend_from_slice(&self.coalesce_key.to_le_bytes());
        if let Some(k) = &self.idempotency_key {
            out.push(1);
            out.extend_from_slice(k);
        } else {
            out.push(0);
        }
        out.extend_from_slice(&self.op.to_le_bytes());
        push_bytes(&mut out, &self.args);
        out
    }

    pub fn decode(payload: &[u8]) -> io::Result<Self> {
        let mut r = Reader::new(payload);
        let seq = r.u64()?;
        let trace_id = r.u64()?;
        let topic = r.u8()?;
        let coalesce_key = r.u32()?;
        let has_idem = r.u8()?;
        let idempotency_key = match has_idem {
            0 => None,
            1 => Some(r.take(16)?.try_into().unwrap()),
            _ => return Err(invalid("bad idempotency flag in BKU2 Action")),
        };
        let op = r.u16()?;
        let args = r.bytes()?;
        r.finish()?;
        Ok(Self {
            seq,
            trace_id,
            topic,
            coalesce_key,
            idempotency_key,
            op,
            args,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplyFrame {
    pub seq: u64,
    pub trace_id: u64,
    pub rev: u64,
    pub status: u8,
    pub error: Option<(String, String)>,
    pub value: Option<Vec<u8>>,
}

impl ReplyFrame {
    pub fn ok(seq: u64, trace_id: u64, rev: u64, value: Vec<u8>) -> Self {
        Self {
            seq,
            trace_id,
            rev,
            status: 0,
            error: None,
            value: Some(value),
        }
    }

    pub fn err(seq: u64, trace_id: u64, rev: u64, code: &str, msg: &str) -> Self {
        Self {
            seq,
            trace_id,
            rev,
            status: 1,
            error: Some((code.to_owned(), msg.to_owned())),
            value: None,
        }
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(32);
        out.extend_from_slice(&self.seq.to_le_bytes());
        out.extend_from_slice(&self.trace_id.to_le_bytes());
        out.extend_from_slice(&self.rev.to_le_bytes());
        out.push(self.status);
        if let Some((code, msg)) = &self.error {
            out.push(1);
            push_str(&mut out, code);
            push_str(&mut out, msg);
        } else {
            out.push(0);
        }
        if let Some(val) = &self.value {
            out.push(1);
            push_bytes(&mut out, val);
        } else {
            out.push(0);
        }
        out
    }

    pub fn decode(payload: &[u8]) -> io::Result<Self> {
        let mut r = Reader::new(payload);
        let seq = r.u64()?;
        let trace_id = r.u64()?;
        let rev = r.u64()?;
        let status = r.u8()?;
        let has_err = r.u8()?;
        let error = match has_err {
            0 => None,
            1 => Some((r.str()?, r.str()?)),
            _ => return Err(invalid("bad error flag in BKU2 Reply")),
        };
        let has_val = r.u8()?;
        let value = match has_val {
            0 => None,
            1 => Some(r.bytes()?),
            _ => return Err(invalid("bad value flag in BKU2 Reply")),
        };
        r.finish()?;
        Ok(Self {
            seq,
            trace_id,
            rev,
            status,
            error,
            value,
        })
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

pub fn encode_ext_state_sync(entries: &[ExtStateSyncEntry]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for e in entries {
        push_str(&mut out, &e.entity);
        push_str(&mut out, &e.slot_id);
        out.extend_from_slice(&e.blake3);
        push_bytes(&mut out, &e.bytes);
    }
    out
}

pub fn decode_ext_state_sync(body: &[u8]) -> io::Result<Vec<ExtStateSyncEntry>> {
    let mut r = Reader::new(body);
    let count = r.u32()? as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let entity = r.str()?;
        let slot_id = r.str()?;
        let blake3: [u8; 32] = r.take(32)?.try_into().unwrap();
        let bytes = r.bytes()?;
        out.push(ExtStateSyncEntry {
            entity,
            slot_id,
            blake3,
            bytes,
        });
    }
    r.finish()?;
    Ok(out)
}

pub fn encode_ext_state_get_args(entity: &str, slot_id: &str) -> Vec<u8> {
    let mut out = Vec::new();
    push_str(&mut out, entity);
    push_str(&mut out, slot_id);
    out
}

pub fn decode_ext_state_get_args(args: &[u8]) -> io::Result<(String, String)> {
    let mut r = Reader::new(args);
    let entity = r.str()?;
    let slot_id = r.str()?;
    r.finish()?;
    Ok((entity, slot_id))
}

pub fn encode_ext_state_get_reply(found: bool, blake3: [u8; 32], bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(37 + bytes.len());
    out.push(u8::from(found));
    out.extend_from_slice(&blake3);
    push_bytes(&mut out, bytes);
    out
}

pub fn decode_ext_state_get_reply(val: &[u8]) -> io::Result<(bool, [u8; 32], Vec<u8>)> {
    let mut r = Reader::new(val);
    let found = r.u8()? != 0;
    let blake3: [u8; 32] = r.take(32)?.try_into().unwrap();
    let bytes = r.bytes()?;
    r.finish()?;
    Ok((found, blake3, bytes))
}

pub fn encode_ext_state_set_args(entity: &str, slot_id: &str, bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    push_str(&mut out, entity);
    push_str(&mut out, slot_id);
    push_bytes(&mut out, bytes);
    out
}

pub fn decode_ext_state_set_args(args: &[u8]) -> io::Result<(String, String, Vec<u8>)> {
    let mut r = Reader::new(args);
    let entity = r.str()?;
    let slot_id = r.str()?;
    let bytes = r.bytes()?;
    r.finish()?;
    Ok((entity, slot_id, bytes))
}

pub fn encode_ext_state_set_reply(blake3: [u8; 32], len: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(36);
    out.extend_from_slice(&blake3);
    out.extend_from_slice(&len.to_le_bytes());
    out
}

pub fn decode_ext_state_set_reply(val: &[u8]) -> io::Result<([u8; 32], u32)> {
    let mut r = Reader::new(val);
    let blake3: [u8; 32] = r.take(32)?.try_into().unwrap();
    let len = r.u32()?;
    r.finish()?;
    Ok((blake3, len))
}

pub fn encode_ext_op_call_args(op_name: &str, req: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    push_str(&mut out, op_name);
    push_bytes(&mut out, req);
    out
}

pub fn decode_ext_op_call_args(args: &[u8]) -> io::Result<(String, Vec<u8>)> {
    let mut r = Reader::new(args);
    let op_name = r.str()?;
    let req = r.bytes()?;
    r.finish()?;
    Ok((op_name, req))
}

pub fn encode_ext_op_call_reply(resp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + resp.len());
    push_bytes(&mut out, resp);
    out
}

pub fn decode_ext_op_call_reply(val: &[u8]) -> io::Result<Vec<u8>> {
    let mut r = Reader::new(val);
    let resp = r.bytes()?;
    r.finish()?;
    Ok(resp)
}

pub fn encode_ext_panel_v2_args(panel_id: &str, entity: &str) -> Vec<u8> {
    let mut out = Vec::new();
    push_str(&mut out, panel_id);
    push_str(&mut out, entity);
    out
}

pub fn decode_ext_panel_v2_args(args: &[u8]) -> io::Result<(String, String)> {
    let mut r = Reader::new(args);
    let panel_id = r.str()?;
    let entity = r.str()?;
    r.finish()?;
    Ok((panel_id, entity))
}

pub fn encode_ext_overlay_v2_args(
    overlay_id: &str,
    entity: &str,
    frame: f32,
    event: &[u8],
) -> Vec<u8> {
    let mut out = Vec::new();
    push_str(&mut out, overlay_id);
    push_str(&mut out, entity);
    out.extend_from_slice(&frame.to_le_bytes());
    push_bytes(&mut out, event);
    out
}

pub fn decode_ext_overlay_v2_args(args: &[u8]) -> io::Result<(String, String, f32, Vec<u8>)> {
    let mut r = Reader::new(args);
    let overlay_id = r.str()?;
    let entity = r.str()?;
    let frame = r.f32()?;
    let event = r.bytes()?;
    r.finish()?;
    Ok((overlay_id, entity, frame, event))
}

pub fn encode_ext_overlay_v2_reply(bov1: &[u8], updated_state: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + bov1.len() + updated_state.len());
    push_bytes(&mut out, bov1);
    push_bytes(&mut out, updated_state);
    out
}

pub fn decode_ext_overlay_v2_reply(val: &[u8]) -> io::Result<(Vec<u8>, Vec<u8>)> {
    let mut r = Reader::new(val);
    let bov1 = r.bytes()?;
    let updated_state = r.bytes()?;
    r.finish()?;
    Ok((bov1, updated_state))
}

pub fn encode_ephem_ext_state_meta(entity: &str, slot_id: &str) -> Vec<u8> {
    encode_ext_state_get_args(entity, slot_id)
}

pub fn decode_ephem_ext_state_meta(meta: &[u8]) -> io::Result<(String, String)> {
    decode_ext_state_get_args(meta)
}