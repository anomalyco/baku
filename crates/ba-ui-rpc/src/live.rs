//! Transport-neutral extended BKU1 packed live-session protocol.
//!
//! Uses the existing 12-byte BKU1 header
//! (op:u8, flags:u8, reserved:u16 = 0, id:u32, body_len:u32, little endian).
//! Requests start with the `BKU1` magic; replies do not. Requests use opcodes
//! 0x40..=0x45, replies 0xc0..=0xca. Flags are 0 for ordinary frames, or 1
//! when a request prepends a direct session token string to its body. Bodies
//! are packed with no padding: str = u32 byte length + UTF-8, [T] = u32 count +
//! packed elements, raw bytes = u32 length + bytes, JSON = u32 length + compact
//! UTF-8 JSON. Requests are limited to 4 MiB. Replies are limited to 132 MiB,
//! with metadata (everything other than descriptor/slab/PNG raw bytes) limited
//! to 4 MiB. All lengths, counts, tags, flags and trailing bytes are checked.
use serde_json::Value;
use std::io::{self, Read};

use crate::binary::Envelope;
pub use crate::binary::MAGIC;
pub const MAX_METADATA: usize = ba_protocol::watch::HEADER;
pub const MAX_REQUEST: usize = MAX_METADATA;
pub const MAX_REPLY: usize = crate::binary::MAX_FRAME_BYTES;
const MAX_COUNT: usize = 65_536;
const MAX_ITEMS: usize = 262_144;

pub const OP_LIST_SESSIONS: u8 = 0x40;
pub const OP_SUBSCRIBE: u8 = 0x41;
pub const OP_COMMIT: u8 = 0x42;
pub const OP_VIEWPORT: u8 = 0x43;
pub const OP_SLABS: u8 = 0x44;
pub const OP_FETCH: u8 = 0x45;

pub const OP_SESSIONS: u8 = 0xc0;
pub const OP_READY: u8 = 0xc1;
pub const OP_REVISION_DELTA: u8 = 0xc2;
pub const OP_UI_FIELD_SUPERSEDED: u8 = 0xc3;
pub const OP_COMMITTED: u8 = 0xc4;
pub const OP_CONFLICT: u8 = 0xc5;
pub const OP_VIEWPORT_FRAME: u8 = 0xc6;
pub const OP_DESCRIPTOR: u8 = 0xc7;
pub const OP_SLAB: u8 = 0xc8;
pub const OP_ERROR: u8 = 0xc9;
pub const OP_HEARTBEAT: u8 = 0xca;

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid baku live frame")
}
fn check(ok: bool) -> io::Result<()> {
    if ok { Ok(()) } else { Err(invalid()) }
}

struct Encoder {
    bytes: Vec<u8>,
    items: usize,
}
impl Encoder {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            items: 0,
        }
    }
    fn u8(&mut self, v: u8) {
        self.bytes.push(v);
    }
    fn bool(&mut self, v: bool) {
        self.u8(u8::from(v));
    }
    fn u32(&mut self, v: u32) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }
    fn raw(&mut self, bytes: &[u8]) -> io::Result<()> {
        check(bytes.len() <= u32::MAX as usize)?;
        self.u32(bytes.len() as u32);
        self.bytes.extend_from_slice(bytes);
        Ok(())
    }
    fn str(&mut self, s: &str) -> io::Result<()> {
        self.raw(s.as_bytes())
    }
    fn json(&mut self, value: &Value) -> io::Result<()> {
        let bytes = serde_json::to_vec(value).map_err(|_| invalid())?;
        self.raw(&bytes)
    }
    fn count(&mut self, n: usize) -> io::Result<()> {
        check(n <= MAX_COUNT)?;
        self.items = self.items.checked_add(n).ok_or_else(invalid)?;
        check(self.items <= MAX_ITEMS)?;
        self.u32(n as u32);
        Ok(())
    }
}

struct Decoder<'a> {
    input: &'a [u8],
    pos: usize,
    items: usize,
}
impl<'a> Decoder<'a> {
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
        check(self.pos == self.input.len())
    }
    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        check(n <= self.remaining())?;
        let start = self.pos;
        self.pos += n;
        Ok(&self.input[start..self.pos])
    }
    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn bool(&mut self) -> io::Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(invalid()),
        }
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn bytes(&mut self) -> io::Result<Vec<u8>> {
        let n = self.u32()? as usize;
        check(n <= self.remaining())?;
        Ok(self.take(n)?.to_vec())
    }
    fn string(&mut self) -> io::Result<String> {
        let bytes = self.bytes()?;
        String::from_utf8(bytes).map_err(|_| invalid())
    }
    fn json(&mut self) -> io::Result<Value> {
        let bytes = self.bytes()?;
        serde_json::from_slice(&bytes).map_err(|_| invalid())
    }
    fn count(&mut self) -> io::Result<usize> {
        let n = self.u32()? as usize;
        check(n <= MAX_COUNT && n <= self.remaining())?;
        self.items = self.items.checked_sub(n).ok_or_else(invalid)?;
        Ok(n)
    }
    fn array<T>(&mut self, mut read: impl FnMut(&mut Self) -> io::Result<T>) -> io::Result<Vec<T>> {
        let n = self.count()?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(read(self)?);
        }
        Ok(out)
    }
}

/// One live-session request.
#[derive(Debug, Clone, PartialEq)]
pub struct Request {
    pub id: u32,
    pub token: Option<String>,
    pub session: String,
    pub call: Call,
}

/// Live-session operations. `session` travels on the enclosing Request.
#[derive(Debug, Clone, PartialEq)]
pub enum Call {
    ListSessions,
    Subscribe,
    Commit(Value),
    Viewport,
    Slabs { revision: u64 },
    Fetch { revision: u64, hash: [u8; 32] },
}

/// One live-session event reply.
#[derive(Debug, Clone, PartialEq)]
pub struct Reply {
    pub id: u32,
    pub event: Event,
}

/// Live-session events.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Sessions(Vec<SessionInfo>),
    Ready {
        revision: u64,
    },
    RevisionDelta(Value),
    UiFieldSuperseded {
        revision: u64,
        entity: [u8; 16],
        field: String,
        by_actor: String,
        previous_value: Value,
    },
    Committed(Value),
    Conflict(Value),
    ViewportFrame {
        revision: u64,
        samples: u32,
        width: u32,
        height: u32,
        converged: bool,
        png: Vec<u8>,
    },
    Descriptor(Vec<u8>),
    Slab(Vec<u8>),
    Error(String),
    Heartbeat,
}

/// Summary of one session in the Sessions event.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionInfo {
    pub name: String,
    pub revision: u64,
    pub active_actors: Vec<String>,
    pub entity_count: u64,
    pub cycles_active: bool,
}

impl Call {
    fn op(&self) -> u8 {
        match self {
            Self::ListSessions => OP_LIST_SESSIONS,
            Self::Subscribe => OP_SUBSCRIBE,
            Self::Commit(_) => OP_COMMIT,
            Self::Viewport => OP_VIEWPORT,
            Self::Slabs { .. } => OP_SLABS,
            Self::Fetch { .. } => OP_FETCH,
        }
    }
    fn encode(&self, e: &mut Encoder) -> io::Result<()> {
        match self {
            Self::ListSessions | Self::Subscribe | Self::Viewport => Ok(()),
            Self::Commit(value) => e.json(value),
            Self::Slabs { revision } => {
                e.u64(*revision);
                Ok(())
            }
            Self::Fetch { revision, hash } => {
                e.u64(*revision);
                e.bytes.extend_from_slice(hash);
                Ok(())
            }
        }
    }
    fn decode(op: u8, d: &mut Decoder<'_>) -> io::Result<Self> {
        match op {
            OP_LIST_SESSIONS => Ok(Self::ListSessions),
            OP_SUBSCRIBE => Ok(Self::Subscribe),
            OP_COMMIT => Ok(Self::Commit(d.json()?)),
            OP_VIEWPORT => Ok(Self::Viewport),
            OP_SLABS => Ok(Self::Slabs { revision: d.u64()? }),
            OP_FETCH => {
                let revision = d.u64()?;
                let hash: [u8; 32] = d.take(32)?.try_into().unwrap();
                Ok(Self::Fetch { revision, hash })
            }
            _ => Err(invalid()),
        }
    }
}

impl Event {
    fn op(&self) -> u8 {
        match self {
            Self::Sessions(_) => OP_SESSIONS,
            Self::Ready { .. } => OP_READY,
            Self::RevisionDelta(_) => OP_REVISION_DELTA,
            Self::UiFieldSuperseded { .. } => OP_UI_FIELD_SUPERSEDED,
            Self::Committed(_) => OP_COMMITTED,
            Self::Conflict(_) => OP_CONFLICT,
            Self::ViewportFrame { .. } => OP_VIEWPORT_FRAME,
            Self::Descriptor(_) => OP_DESCRIPTOR,
            Self::Slab(_) => OP_SLAB,
            Self::Error(_) => OP_ERROR,
            Self::Heartbeat => OP_HEARTBEAT,
        }
    }
    fn is_raw(&self) -> bool {
        matches!(
            self,
            Self::ViewportFrame { .. } | Self::Descriptor(_) | Self::Slab(_)
        )
    }
    fn encode(&self, e: &mut Encoder) -> io::Result<()> {
        match self {
            Self::Sessions(sessions) => {
                e.count(sessions.len())?;
                for session in sessions {
                    session.encode(e)?;
                }
            }
            Self::Ready { revision } => e.u64(*revision),
            Self::RevisionDelta(delta) => e.json(delta)?,
            Self::UiFieldSuperseded {
                revision,
                entity,
                field,
                by_actor,
                previous_value,
            } => {
                e.u64(*revision);
                e.bytes.extend_from_slice(entity);
                e.str(field)?;
                e.str(by_actor)?;
                e.json(previous_value)?;
            }
            Self::Committed(value) | Self::Conflict(value) => e.json(value)?,
            Self::ViewportFrame {
                revision,
                samples,
                width,
                height,
                converged,
                png,
            } => {
                e.u64(*revision);
                e.u32(*samples);
                e.u32(*width);
                e.u32(*height);
                e.bool(*converged);
                check(e.bytes.len() <= MAX_METADATA)?;
                e.raw(png)?;
            }
            Self::Descriptor(bytes) | Self::Slab(bytes) => {
                check(e.bytes.len() <= MAX_METADATA)?;
                e.raw(bytes)?;
            }
            Self::Error(message) => e.str(message)?,
            Self::Heartbeat => {}
        }
        Ok(())
    }
    fn encode_checked(&self, e: &mut Encoder) -> io::Result<()> {
        self.encode(e)?;
        if !self.is_raw() {
            check(e.bytes.len() <= MAX_METADATA)?;
        }
        Ok(())
    }
    fn decode(op: u8, d: &mut Decoder<'_>) -> io::Result<Self> {
        match op {
            OP_SESSIONS => Ok(Self::Sessions(d.array(SessionInfo::decode)?)),
            OP_READY => Ok(Self::Ready { revision: d.u64()? }),
            OP_REVISION_DELTA => Ok(Self::RevisionDelta(d.json()?)),
            OP_UI_FIELD_SUPERSEDED => {
                let revision = d.u64()?;
                let entity: [u8; 16] = d.take(16)?.try_into().unwrap();
                let field = d.string()?;
                let by_actor = d.string()?;
                let previous_value = d.json()?;
                Ok(Self::UiFieldSuperseded {
                    revision,
                    entity,
                    field,
                    by_actor,
                    previous_value,
                })
            }
            OP_COMMITTED => Ok(Self::Committed(d.json()?)),
            OP_CONFLICT => Ok(Self::Conflict(d.json()?)),
            OP_VIEWPORT_FRAME => {
                let revision = d.u64()?;
                let samples = d.u32()?;
                let width = d.u32()?;
                let height = d.u32()?;
                let converged = d.bool()?;
                check(d.pos <= MAX_METADATA)?;
                let png = d.bytes()?;
                Ok(Self::ViewportFrame {
                    revision,
                    samples,
                    width,
                    height,
                    converged,
                    png,
                })
            }
            OP_DESCRIPTOR => Ok(Self::Descriptor(d.bytes()?)),
            OP_SLAB => Ok(Self::Slab(d.bytes()?)),
            OP_ERROR => Ok(Self::Error(d.string()?)),
            OP_HEARTBEAT => Ok(Self::Heartbeat),
            _ => Err(invalid()),
        }
    }
}

impl SessionInfo {
    fn encode(&self, e: &mut Encoder) -> io::Result<()> {
        e.str(&self.name)?;
        e.u64(self.revision);
        e.count(self.active_actors.len())?;
        for actor in &self.active_actors {
            e.str(actor)?;
        }
        e.u64(self.entity_count);
        e.bool(self.cycles_active);
        Ok(())
    }
    fn decode(d: &mut Decoder<'_>) -> io::Result<Self> {
        let name = d.string()?;
        let revision = d.u64()?;
        let active_actors = d.array(|d| d.string())?;
        let entity_count = d.u64()?;
        let cycles_active = d.bool()?;
        Ok(Self {
            name,
            revision,
            active_actors,
            entity_count,
            cycles_active,
        })
    }
}

fn read_frame(input: &mut impl Read, limit: usize) -> io::Result<(u8, u8, u32, Vec<u8>)> {
    let Envelope { op, flags, id, len } = Envelope::read(input, limit)?;
    if !matches!(op, OP_VIEWPORT_FRAME | OP_DESCRIPTOR | OP_SLAB) {
        check(len <= MAX_METADATA)?;
    }
    let mut body = Vec::new();
    input.take(len as u64).read_to_end(&mut body)?;
    check(body.len() == len)?;
    Ok((op, flags, id, body))
}

impl Request {
    /// Encode a request including the `BKU1` magic.
    pub fn encode(&self) -> io::Result<Vec<u8>> {
        check(self.session.len() <= 255 && self.token.as_ref().is_none_or(|t| t.len() <= 64))?;
        let mut e = Encoder::new();
        if let Some(token) = &self.token {
            e.str(token)?;
        }
        e.str(&self.session)?;
        self.call.encode(&mut e)?;
        check(e.bytes.len() <= MAX_REQUEST)?;
        let flags = u8::from(self.token.is_some());
        let mut out = Vec::with_capacity(4 + 12 + e.bytes.len());
        out.extend_from_slice(&MAGIC);
        Envelope {
            op: self.call.op(),
            flags,
            id: self.id,
            len: e.bytes.len(),
        }
        .write(&mut out)?;
        out.extend_from_slice(&e.bytes);
        Ok(out)
    }

    /// Read one request including and checking the `BKU1` magic.
    pub fn read(input: &mut impl Read) -> io::Result<Self> {
        Self::read_authorized(input, |_, _, _| Ok(())).map(|(r, _)| r)
    }

    /// Authenticate a bounded routing prefix *before* reading or decoding
    /// potentially large edit JSON. Used on the private session socket.
    pub fn read_authorized<T>(
        input: &mut impl Read,
        authorize: impl FnOnce(&str, Option<&str>, bool) -> io::Result<T>,
    ) -> io::Result<(Self, T)> {
        let mut magic = [0; 4];
        input.read_exact(&mut magic)?;
        check(magic == MAGIC)?;
        let Envelope { op, flags, id, len } = Envelope::read(input, MAX_REQUEST)?;
        check(flags <= 1 && (OP_LIST_SESSIONS..=OP_FETCH).contains(&op))?;
        let mut input = input.take(len as u64);
        let mut text = |max| {
            let mut buf = [0; 4];
            input.read_exact(&mut buf)?;
            let size = u32::from_le_bytes(buf) as usize;
            check(size <= max)?;
            let mut value = vec![0; size];
            input.read_exact(&mut value)?;
            String::from_utf8(value).map_err(|_| invalid())
        };
        let token = (flags == 1).then(|| text(64)).transpose()?;
        let session = text(255)?;
        let auth = authorize(&session, token.as_deref(), op == OP_COMMIT)?;
        let mut body = Vec::new();
        input.read_to_end(&mut body)?;
        check(input.limit() == 0)?;
        let mut d = Decoder::new(&body);
        let call = Call::decode(op, &mut d)?;
        d.finish()?;
        Ok((
            Self {
                id,
                token,
                session,
                call,
            },
            auth,
        ))
    }
}

impl Reply {
    /// Write this prefix followed by the borrowed slab directly, without
    /// copying a large immutable payload into an intermediate frame.
    pub fn slab_prefix(id: u32, size: usize) -> io::Result<Vec<u8>> {
        check(size <= MAX_REPLY - 4)?;
        let mut prefix = Vec::with_capacity(16);
        Envelope {
            op: OP_SLAB,
            flags: 0,
            id,
            len: size + 4,
        }
        .write(&mut prefix)?;
        prefix.extend_from_slice(&(size as u32).to_le_bytes());
        Ok(prefix)
    }

    /// Encode a reply as a 12-byte BKU1 header plus body, without magic.
    pub fn encode(&self) -> io::Result<Vec<u8>> {
        let mut e = Encoder::new();
        self.event.encode_checked(&mut e)?;
        check(e.bytes.len() <= MAX_REPLY)?;
        let mut out = Vec::with_capacity(12 + e.bytes.len());
        Envelope {
            op: self.event.op(),
            flags: 0,
            id: self.id,
            len: e.bytes.len(),
        }
        .write(&mut out)?;
        out.extend_from_slice(&e.bytes);
        Ok(out)
    }

    /// Read one reply (header plus body; no magic).
    pub fn read(input: &mut impl Read) -> io::Result<Self> {
        let (op, flags, id, body) = read_frame(input, MAX_REPLY)?;
        check(flags == 0)?;
        let mut d = Decoder::new(&body);
        let event = Event::decode(op, &mut d)?;
        d.finish()?;
        Ok(Self { id, event })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn read_reply(bytes: &[u8]) -> io::Result<Reply> {
        Reply::read(&mut Cursor::new(bytes))
    }
    fn read_request(bytes: &[u8]) -> io::Result<Request> {
        Request::read(&mut Cursor::new(bytes))
    }
    #[test]
    fn request_roundtrip_all_calls() {
        let hash = [0x5au8; 32];
        let calls = [
            Call::ListSessions,
            Call::Subscribe,
            Call::Commit(serde_json::json!({"entity": [1, 2, 3], "name": "café"})),
            Call::Viewport,
            Call::Slabs { revision: u64::MAX },
            Call::Fetch { revision: 42, hash },
        ];
        for (i, call) in calls.into_iter().enumerate() {
            for token in [None, Some("secret-token".to_owned())] {
                let req = Request {
                    id: 100 + i as u32,
                    token,
                    session: "session/one".to_owned(),
                    call: call.clone(),
                };
                let bytes = req.encode().unwrap();
                assert_eq!(&bytes[..4], b"BKU1");
                assert_eq!(bytes[6..8], [0, 0]);
                assert_eq!(
                    u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize,
                    bytes.len() - 16
                );
                assert_eq!(read_request(&bytes).unwrap(), req);
            }
        }
    }

    #[test]
    fn reply_roundtrip_all_events() {
        let sessions = vec![
            SessionInfo {
                name: "alpha".to_owned(),
                revision: 7,
                active_actors: vec!["actor-a".to_owned(), "actor-b".to_owned()],
                entity_count: 1234,
                cycles_active: true,
            },
            SessionInfo {
                name: String::new(),
                revision: 0,
                active_actors: Vec::new(),
                entity_count: 0,
                cycles_active: false,
            },
        ];
        let events = vec![
            Event::Sessions(sessions),
            Event::Ready { revision: 99 },
            Event::RevisionDelta(serde_json::json!({"entities": [{"id": 1}]})),
            Event::UiFieldSuperseded {
                revision: 12,
                entity: [0x11; 16],
                field: "title".to_owned(),
                by_actor: "bob".to_owned(),
                previous_value: serde_json::json!(["old", null, true]),
            },
            Event::Committed(serde_json::json!({"ok": true})),
            Event::Conflict(serde_json::json!({"conflict": "field"})),
            Event::ViewportFrame {
                revision: 55,
                samples: 8,
                width: 640,
                height: 480,
                converged: true,
                png: vec![0, 1, 2, 3, 250, 251, 252, 253],
            },
            Event::Descriptor(vec![9, 8, 7, 6]),
            Event::Slab(vec![0xff; 1024]),
            Event::Error("something failed".to_owned()),
            Event::Heartbeat,
        ];
        for (i, event) in events.into_iter().enumerate() {
            let reply = Reply {
                id: 0xfeed_0000 + i as u32,
                event,
            };
            let bytes = reply.encode().unwrap();
            assert_ne!(&bytes[..4], b"BKU1");
            assert_eq!(bytes[1], 0);
            assert_eq!(&bytes[2..4], &[0, 0]);
            assert_eq!(
                u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
                reply.id
            );
            assert_eq!(
                u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize,
                bytes.len() - 12
            );
            assert_eq!(read_reply(&bytes).unwrap(), reply);
        }
    }

    #[test]
    fn header_opcodes_and_flags() {
        let req = Request {
            id: 9,
            token: Some("t".to_owned()),
            session: "s".to_owned(),
            call: Call::Slabs { revision: 3 },
        };
        let bytes = req.encode().unwrap();
        assert_eq!(bytes[0], b'B');
        assert_eq!(bytes[4], OP_SLABS);
        assert_eq!(bytes[5], 1);

        let reply = Reply {
            id: 10,
            event: Event::ViewportFrame {
                revision: 1,
                samples: 1,
                width: 2,
                height: 3,
                converged: false,
                png: vec![1, 2, 3],
            },
        }
        .encode()
        .unwrap();
        assert_eq!(reply[0], OP_VIEWPORT_FRAME);
        assert_eq!(reply[1], 0);
    }

    #[test]
    fn rejects_bad_magic_flags_reserved_and_opcodes() {
        let req = Request {
            id: 1,
            token: None,
            session: "s".to_owned(),
            call: Call::ListSessions,
        };
        let mut bytes = req.encode().unwrap();
        bytes[0] = b'X';
        assert!(read_request(&bytes).is_err());

        let mut bytes = req.encode().unwrap();
        bytes[5] = 2;
        assert!(read_request(&bytes).is_err());

        let mut bytes = req.encode().unwrap();
        bytes[6] = 1;
        assert!(read_request(&bytes).is_err());

        let mut bytes = req.encode().unwrap();
        bytes[4] = 0x46;
        assert!(read_request(&bytes).is_err());

        let reply = Reply {
            id: 1,
            event: Event::Heartbeat,
        };
        let mut bytes = reply.encode().unwrap();
        bytes[1] = 1;
        assert!(read_reply(&bytes).is_err());

        let mut bytes = reply.encode().unwrap();
        bytes[2] = 1;
        assert!(read_reply(&bytes).is_err());

        let mut bytes = reply.encode().unwrap();
        bytes[0] = 0xcb;
        assert!(read_reply(&bytes).is_err());
    }

    #[test]
    fn rejects_truncated_and_trailing_bytes() {
        let req = Request {
            id: 1,
            token: Some("token".to_owned()),
            session: "s".to_owned(),
            call: Call::Commit(serde_json::json!({"a": 1})),
        };
        let bytes = req.encode().unwrap();
        assert!(read_request(&bytes[..bytes.len() - 1]).is_err());
        assert!(read_request(&bytes[..7]).is_err());
        let mut trailing = bytes.clone();
        trailing.push(0);
        let new_len = (trailing.len() - 16) as u32;
        trailing[12..16].copy_from_slice(&new_len.to_le_bytes());
        assert!(read_request(&trailing).is_err());

        let reply = Reply {
            id: 1,
            event: Event::Descriptor(vec![1, 2, 3]),
        };
        let bytes = reply.encode().unwrap();
        assert!(read_reply(&bytes[..bytes.len() - 1]).is_err());
        let mut trailing = bytes.clone();
        trailing.push(4);
        let new_len = (trailing.len() - 12) as u32;
        trailing[8..12].copy_from_slice(&new_len.to_le_bytes());
        assert!(read_reply(&trailing).is_err());
    }

    #[test]
    fn rejects_oversized_frames_before_body() {
        let mut req = b"BKU1".to_vec();
        req.extend_from_slice(&[OP_SUBSCRIBE, 0, 0, 0]);
        req.extend_from_slice(&1u32.to_le_bytes());
        req.extend_from_slice(&((MAX_REQUEST + 1) as u32).to_le_bytes());
        assert!(read_request(&req).is_err());

        let mut reply = vec![OP_HEARTBEAT, 0, 0, 0];
        reply.extend_from_slice(&1u32.to_le_bytes());
        reply.extend_from_slice(&((MAX_REPLY + 1) as u32).to_le_bytes());
        assert!(read_reply(&reply).is_err());
    }

    #[test]
    fn rejects_invalid_values_and_bounds() {
        let req = Request {
            id: 1,
            token: None,
            session: "s".to_owned(),
            call: Call::ListSessions,
        };
        let base = req.encode().unwrap();

        // Invalid UTF-8 session.
        let mut body = vec![1, 0, 0, 0, 0xff];
        let mut bytes = b"BKU1".to_vec();
        bytes.extend_from_slice(&[OP_LIST_SESSIONS, 0, 0, 0]);
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&(body.len() as u32).to_le_bytes());
        bytes.append(&mut body);
        assert!(read_request(&bytes).is_err());

        // Invalid JSON commit.
        let mut body = Vec::new();
        body.extend_from_slice(&1u32.to_le_bytes());
        body.push(b's');
        body.extend_from_slice(&3u32.to_le_bytes());
        body.extend_from_slice(b"{x}");
        let mut bytes = b"BKU1".to_vec();
        bytes.extend_from_slice(&[OP_COMMIT, 0, 0, 0]);
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&(body.len() as u32).to_le_bytes());
        bytes.append(&mut body);
        assert!(read_request(&bytes).is_err());

        // Count larger than remaining body.
        let mut body = vec![1, 0, 0, 0, b's'];
        body.extend_from_slice(&u32::MAX.to_le_bytes());
        let mut bytes = b"BKU1".to_vec();
        bytes.extend_from_slice(&[OP_LIST_SESSIONS, 0, 0, 0]);
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&(body.len() as u32).to_le_bytes());
        bytes.append(&mut body);
        assert!(read_request(&bytes).is_err());

        // Bad bool in a viewport frame.
        let mut body = Vec::new();
        body.extend_from_slice(&0u64.to_le_bytes());
        body.extend_from_slice(&0u32.to_le_bytes());
        body.extend_from_slice(&0u32.to_le_bytes());
        body.extend_from_slice(&0u32.to_le_bytes());
        body.push(2);
        body.extend_from_slice(&0u32.to_le_bytes());
        let mut bytes = vec![OP_VIEWPORT_FRAME, 0, 0, 0];
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&(body.len() as u32).to_le_bytes());
        bytes.append(&mut body);
        assert!(read_reply(&bytes).is_err());

        // Metadata larger than 4 MiB rejected for a non-raw event.
        let mut body = vec![0u8; MAX_METADATA + 1];
        let msg_len = (MAX_METADATA - 3) as u32;
        body[..4].copy_from_slice(&msg_len.to_le_bytes());
        let mut bytes = vec![OP_ERROR, 0, 0, 0];
        bytes.extend_from_slice(&5u32.to_le_bytes());
        bytes.extend_from_slice(&(body.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&body);
        assert!(read_reply(&bytes).is_err());

        // The base request still parses.
        assert_eq!(read_request(&base).unwrap(), req);
    }

    #[test]
    fn rejects_oversized_encode() {
        let req = Request {
            id: 1,
            token: None,
            session: "s".to_owned(),
            call: Call::Commit(Value::String("x".repeat(MAX_REQUEST))),
        };
        assert!(req.encode().is_err());

        let reply = Reply {
            id: 1,
            event: Event::Error("x".repeat(MAX_METADATA)),
        };
        assert!(reply.encode().is_err());
    }

    #[test]
    fn frame_lengths_match_header() {
        let req = Request {
            id: 123,
            token: Some("tok".to_owned()),
            session: "sess".to_owned(),
            call: Call::Fetch {
                revision: 77,
                hash: [7; 32],
            },
        };
        let bytes = req.encode().unwrap();
        assert_eq!(bytes.len(), 16 + 4 + 3 + 4 + 4 + 8 + 32);
        assert_eq!(
            u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize,
            bytes.len() - 16
        );
    }
}
