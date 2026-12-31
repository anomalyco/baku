//! Minimal, byte-compatible engine-side wire subset for `ba-host-bridge`.
//! Only the transport, JSON framing, BKU1 binary records and BKU2 frame codecs
//! used by the daemon/renderer/remote-edit engine glue live here.

#![allow(dead_code)]
use ba_core::engine_abi::ErrorBody;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub mod transport {
    use std::io;
    use std::path::Path;

    #[cfg(unix)]
    pub use std::os::unix::net::{UnixListener as Listener, UnixStream as Stream};
    #[cfg(windows)]
    pub use uds_windows::{UnixListener as Listener, UnixStream as Stream};

    pub const KIND: &str = "unix";

    pub const MAX_ENDPOINT_PATH_BYTES: usize =
        if cfg!(any(windows, target_os = "linux", target_os = "android")) {
            107
        } else {
            103
        };

    pub fn connect(endpoint: &Path) -> io::Result<Stream> {
        #[cfg(windows)]
        check_endpoint(endpoint)?;
        Stream::connect(endpoint)
    }

    pub fn bind(endpoint: &Path) -> io::Result<Listener> {
        #[cfg(windows)]
        {
            check_endpoint(endpoint)?;
            if endpoint.exists() {
                return Err(io::ErrorKind::AddrInUse.into());
            }
        }
        Listener::bind(endpoint)
    }

    #[cfg(windows)]
    fn check_endpoint(endpoint: &Path) -> io::Result<()> {
        if endpoint
            .to_str()
            .is_none_or(|s| s.is_empty() || s.len() > MAX_ENDPOINT_PATH_BYTES)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "AF_UNIX requires a UTF-8 socket path of 1..={MAX_ENDPOINT_PATH_BYTES} bytes; use a shorter BAKU_RUNTIME_DIR: {}",
                    endpoint.display()
                ),
            ));
        }
        Ok(())
    }

    pub fn pair() -> io::Result<(Stream, Stream)> {
        Stream::pair()
    }

    /// Stop an in-flight reader as well as future reads.
    pub fn interrupt(stream: &Stream, how: std::net::Shutdown) {
        let _ = stream.shutdown(how);
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawSocket;
            use windows_sys::Win32::System::IO::CancelIoEx;
            unsafe { CancelIoEx(stream.as_raw_socket() as _, std::ptr::null()) };
        }
    }

    pub fn probe(endpoint: &Path) -> bool {
        connect(endpoint).is_ok()
    }

    pub fn remove_endpoint(endpoint: &Path) -> io::Result<()> {
        match std::fs::remove_file(endpoint) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        }
    }
}

pub const MAX_FRAME_BYTES: usize = 32 * 1024 * 1024;
pub const LENGTH_PREFIX_BYTES: usize = 4;

fn invalid_data(message: impl Into<String>) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, message.into())
}

pub fn write_frame<W: std::io::Write, T: Serialize>(w: &mut W, msg: &T) -> std::io::Result<()> {
    write_frame_with_limit(w, msg, MAX_FRAME_BYTES)
}

pub fn write_frame_with_limit<W: std::io::Write, T: Serialize>(
    w: &mut W,
    msg: &T,
    limit: usize,
) -> std::io::Result<()> {
    let payload = serde_json::to_vec(msg)
        .map_err(|e| invalid_data(format!("could not serialize frame: {e}")))?;
    if payload.is_empty() {
        return Err(invalid_data("refusing to write an empty frame"));
    }
    if payload.len() > limit {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "frame is {} bytes, exceeding the {} byte limit",
                payload.len(),
                limit
            ),
        ));
    }
    if payload.len() > u32::MAX as usize {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "frame is {} bytes, which does not fit a u32 length prefix",
                payload.len()
            ),
        ));
    }
    w.write_all(&(payload.len() as u32).to_be_bytes())?;
    w.write_all(&payload)?;
    w.flush()
}

pub fn read_frame<R: std::io::Read, T: DeserializeOwned>(r: &mut R) -> std::io::Result<Option<T>> {
    read_frame_with_limit(r, MAX_FRAME_BYTES)
}

pub fn read_frame_with_limit<R: std::io::Read, T: DeserializeOwned>(
    r: &mut R,
    limit: usize,
) -> std::io::Result<Option<T>> {
    let mut len_buf = [0u8; LENGTH_PREFIX_BYTES];
    let mut got = 0usize;
    while got < LENGTH_PREFIX_BYTES {
        match r.read(&mut len_buf[got..]) {
            Ok(0) if got == 0 => return Ok(None),
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!(
                        "truncated frame length prefix: got {got} of {LENGTH_PREFIX_BYTES} bytes"
                    ),
                ));
            }
            Ok(n) => got += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    let declared = u32::from_be_bytes(len_buf) as usize;
    if declared == 0 {
        return Err(invalid_data("invalid frame length 0"));
    }
    if declared > limit {
        return Err(invalid_data(format!(
            "invalid frame length {declared}: exceeds the {limit} byte limit"
        )));
    }
    let mut payload = vec![0u8; declared];
    if let Err(e) = r.read_exact(&mut payload) {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                format!("truncated JSON payload: expected {declared} bytes"),
            ));
        }
        return Err(e);
    }
    let msg = serde_json::from_slice(&payload)
        .map_err(|e| invalid_data(format!("invalid JSON frame: {e}")))?;
    Ok(Some(msg))
}

pub fn encode_frame<T: Serialize>(msg: &T) -> std::io::Result<Vec<u8>> {
    let payload = serde_json::to_vec(msg)
        .map_err(|e| invalid_data(format!("could not serialize frame: {e}")))?;
    if payload.is_empty() || payload.len() > MAX_FRAME_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "frame is {} bytes, outside the allowed 1..={} byte range",
                payload.len(),
                MAX_FRAME_BYTES
            ),
        ));
    }
    let mut out = Vec::with_capacity(LENGTH_PREFIX_BYTES + payload.len());
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(&payload);
    Ok(out)
}

use serde::de::DeserializeOwned;

pub const PROTOCOL_VERSION: u32 = ba_core::engine_abi::PROTOCOL_VERSION;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Request {
    #[serde(default)]
    pub id: Option<String>,
    pub cmd: String,
    #[serde(default)]
    pub params: Value,
    #[serde(default)]
    pub token: Option<String>,
    #[serde(default)]
    pub protocol: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extensions: Option<String>,
}

impl Request {
    pub fn new(cmd: impl Into<String>, params: Value) -> Self {
        Self {
            id: None,
            cmd: cmd.into(),
            params,
            token: None,
            protocol: PROTOCOL_VERSION,
            extensions: None,
        }
    }
    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }
    pub fn with_token(mut self, token: impl Into<String>) -> Self {
        self.token = Some(token.into());
        self
    }
    pub fn with_extensions(mut self, dir: impl Into<String>) -> Self {
        self.extensions = Some(dir.into());
        self
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Response {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub ok: bool,
    pub ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<ErrorBody>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build: Option<String>,
}

impl Response {
    pub fn ok(id: Option<String>, result: Value, ms: f64) -> Self {
        Self {
            id,
            ok: true,
            ms: round_ms(ms),
            result: Some(result),
            error: None,
            build: None,
        }
    }
    pub fn err(id: Option<String>, error: ErrorBody, ms: f64) -> Self {
        Self {
            id,
            ok: false,
            ms: round_ms(ms),
            result: None,
            error: Some(error),
            build: None,
        }
    }
    pub fn with_build(mut self, build: impl Into<String>) -> Self {
        self.build = Some(build.into());
        self
    }
    pub fn is_ok(&self) -> bool {
        self.ok && self.error.is_none()
    }
    pub fn error_code(&self) -> Option<ba_core::engine_abi::ErrorCode> {
        self.error.as_ref().map(|e| e.code)
    }
}

fn round_ms(ms: f64) -> f64 {
    if ms.is_finite() {
        (ms * 1000.0).round() / 1000.0
    } else {
        0.0
    }
}

pub fn keepalive() -> Value {
    serde_json::json!({"keepalive": true})
}

pub mod binary {
    use ba_core::engine_abi::watch::{CHUNK, HEADER, TOTAL, playback};
    use std::collections::BTreeMap;
    use std::io::{self, Read, Result, Write};

    pub const MAGIC: [u8; 4] = *b"BKU1";
    pub const MAX_FRAME_BYTES: usize = HEADER + TOTAL;
    pub const MAX_DEPTH: usize = 32;
    const MAX_COUNT: usize = 65536;
    const MAX_ITEMS: usize = 262144;

    fn invalid() -> io::Error {
        io::Error::new(io::ErrorKind::InvalidData, "invalid baku.bin-rpc/1 frame")
    }
    fn check(ok: bool) -> Result<()> {
        if ok { Ok(()) } else { Err(invalid()) }
    }

    // No length from a peer is used to reserve a collection. Debit both metadata
    // bytes and item budget, including nested containers, before reading children.
    pub(crate) struct Decoder<'a> {
        input: &'a mut dyn Read,
        left: usize,
        items: usize,
    }
    impl Decoder<'_> {
        fn take(&mut self, bytes: &mut [u8]) -> Result<()> {
            self.left = self.left.checked_sub(bytes.len()).ok_or_else(invalid)?;
            self.input.read_exact(bytes)
        }
        fn get<T: Wire>(&mut self) -> Result<T> {
            T::read(self)
        }
        fn count(&mut self) -> Result<usize> {
            let n = self.get::<u32>()? as usize;
            check(n <= MAX_COUNT && n <= self.left)?;
            self.items = self.items.checked_sub(n).ok_or_else(invalid)?;
            Ok(n)
        }
        fn bytes(&mut self) -> Result<Vec<u8>> {
            let n = self.get::<u32>()? as usize;
            check(n <= self.left)?;
            let mut bytes = vec![0; n];
            self.take(&mut bytes)?;
            Ok(bytes)
        }
    }
    #[derive(Default)]
    pub(crate) struct Encoder {
        bytes: Vec<u8>,
        items: usize,
    }
    impl Encoder {
        fn put(&mut self, value: &impl Wire) -> Result<()> {
            value.write(self)?;
            check(self.bytes.len() <= HEADER)
        }
        fn count(&mut self, n: usize) -> Result<()> {
            check(n <= MAX_COUNT)?;
            self.items += n;
            check(self.items <= MAX_ITEMS)?;
            self.put(&(n as u32))
        }
        fn blob(&mut self, bytes: &[u8]) -> Result<()> {
            check(bytes.len() <= HEADER)?;
            self.put(&(bytes.len() as u32))?;
            self.bytes.extend_from_slice(bytes);
            check(self.bytes.len() <= HEADER)
        }
    }
    trait Wire: Sized {
        fn read(d: &mut Decoder<'_>) -> Result<Self>;
        fn write(&self, e: &mut Encoder) -> Result<()>;
    }
    macro_rules! numbers {
    ($($t:ty),*) => {$(
        impl Wire for $t {
            fn read(d: &mut Decoder<'_>) -> Result<Self> {
                let mut b = [0; size_of::<Self>()];
                d.take(&mut b)?;
                let v = Self::from_le_bytes(b);
                check((v as f64).is_finite())?;
                Ok(v)
            }
            fn write(&self, e: &mut Encoder) -> Result<()> {
                check((*self as f64).is_finite())?;
                e.bytes.extend_from_slice(&self.to_le_bytes());
                Ok(())
            }
        }
    )*}
}
    numbers!(u8, u32, i32, u64, i64, f32, f64);
    impl Wire for bool {
        fn read(d: &mut Decoder<'_>) -> Result<Self> {
            match d.get::<u8>()? {
                0 => Ok(false),
                1 => Ok(true),
                _ => Err(invalid()),
            }
        }
        fn write(&self, e: &mut Encoder) -> Result<()> {
            e.put(&u8::from(*self))
        }
    }
    impl Wire for String {
        fn read(d: &mut Decoder<'_>) -> Result<Self> {
            String::from_utf8(d.bytes()?).map_err(|_| invalid())
        }
        fn write(&self, e: &mut Encoder) -> Result<()> {
            e.blob(self.as_bytes())
        }
    }
    impl<T: Wire> Wire for Vec<T> {
        fn read(d: &mut Decoder<'_>) -> Result<Self> {
            (0..d.count()?).map(|_| d.get()).collect()
        }
        fn write(&self, e: &mut Encoder) -> Result<()> {
            e.count(self.len())?;
            self.iter().try_for_each(|x| e.put(x))
        }
    }
    impl<T: Wire> Wire for Option<T> {
        fn read(d: &mut Decoder<'_>) -> Result<Self> {
            d.get::<bool>()?.then(|| d.get()).transpose()
        }
        fn write(&self, e: &mut Encoder) -> Result<()> {
            e.put(&self.is_some())?;
            if let Some(v) = self {
                e.put(v)?
            }
            Ok(())
        }
    }
    impl Wire for [u8; 32] {
        fn read(d: &mut Decoder<'_>) -> Result<Self> {
            let mut bytes = [0; 32];
            d.take(&mut bytes)?;
            Ok(bytes)
        }
        fn write(&self, e: &mut Encoder) -> Result<()> {
            e.bytes.extend_from_slice(self);
            Ok(())
        }
    }
    impl<const N: usize> Wire for [f32; N] {
        fn read(d: &mut Decoder<'_>) -> Result<Self> {
            let mut bytes = [[0; 4]; N];
            d.take(bytes.as_flattened_mut())?;
            let a = bytes.map(f32::from_le_bytes);
            check(a.iter().all(|x| x.is_finite()))?;
            Ok(a)
        }
        fn write(&self, e: &mut Encoder) -> Result<()> {
            check(self.iter().all(|x| x.is_finite()))?;
            e.bytes
                .extend_from_slice(self.map(f32::to_le_bytes).as_flattened());
            Ok(())
        }
    }

    // Each record's field order is shared by both directions.
    macro_rules! record {
    ($name:ident { $($field:ident: $ty:ty),+ $(,)? }) => {
        #[derive(Debug, Clone, PartialEq)]
        pub struct $name { $(pub $field: $ty),+ }

        impl Wire for $name {
            fn read(d: &mut Decoder<'_>) -> Result<Self> {
                Ok(Self { $($field: d.get()?),+ })
            }
            fn write(&self, e: &mut Encoder) -> Result<()> {
                $(e.put(&self.$field)?;)+
                Ok(())
            }
        }
    }
}
    macro_rules! variants {
    ($name:ident { $($tag:literal => $variant:ident { $($field:ident: $ty:ty),* $(,)? }),+ $(,)? }) => {
        #[derive(Debug, Clone, PartialEq)]
        pub enum $name { $($variant { $($field: $ty),* }),+ }

        impl $name {
            pub fn op(&self) -> u8 {
                match self { $(Self::$variant { .. } => $tag),+ }
            }
            pub(super) fn decode(op: u8, d: &mut Decoder<'_>) -> Result<Self> {
                match op {
                    $($tag => Ok(Self::$variant { $($field: d.get()?),* }),)+
                    _ => Err(invalid()),
                }
            }
            pub(super) fn encode(&self, e: &mut Encoder) -> Result<()> {
                match self {
                    $(Self::$variant { $($field),* } => { $(e.put($field)?;)* }),+
                }
                Ok(())
            }
        }
    }
}
    pub(crate) struct Envelope {
        pub(crate) op: u8,
        pub(crate) flags: u8,
        pub(crate) id: u32,
        pub(crate) len: usize,
    }
    impl Envelope {
        pub(crate) fn read(input: &mut dyn Read, limit: usize) -> Result<Self> {
            let mut b = [0; 12];
            input.read_exact(&mut b)?;
            let len = u32::from_le_bytes(b[8..].try_into().unwrap()) as usize;
            check(b[2..4] == [0, 0] && len <= limit.min(MAX_FRAME_BYTES))?;
            Ok(Self {
                op: b[0],
                flags: b[1],
                id: u32::from_le_bytes(b[4..8].try_into().unwrap()),
                len,
            })
        }
        pub(crate) fn write(self, out: &mut dyn Write) -> Result<()> {
            check(self.len <= MAX_FRAME_BYTES)?;
            let mut b = [self.op, self.flags, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            b[4..8].copy_from_slice(&self.id.to_le_bytes());
            b[8..].copy_from_slice(&(self.len as u32).to_le_bytes());
            out.write_all(&b)
        }
    }

    /// One request; route credentials are transport-specific, never forwarded.
    #[derive(Debug, PartialEq)]
    pub struct Request {
        pub id: u32,
        pub token: Option<String>,
        pub peer: Option<String>,
        pub call: Call,
    }
    impl Request {
        /// Called after the four magic bytes have selected this codec.
        pub fn read(input: &mut impl Read, limit: usize) -> Result<Self> {
            let h = Envelope::read(input, limit.min(HEADER))?;
            let mut d = Decoder {
                input,
                left: h.len,
                items: MAX_ITEMS,
            };
            check(h.flags <= 2)?;
            let token = (h.flags == 1).then(|| d.get()).transpose()?;
            let peer = (h.flags == 2).then(|| d.get()).transpose()?;
            let call = Call::decode(h.op, &mut d)?;
            check(d.left == 0 && call.valid())?;
            Ok(Self {
                id: h.id,
                token,
                peer,
                call,
            })
        }
    }
    impl Call {
        pub fn request(&self, id: u32, token: Option<&str>, peer: Option<&str>) -> Result<Vec<u8>> {
            check(self.valid() && !(token.is_some() && peer.is_some()))?;
            let mut e = Encoder::default();
            if let Some(s) = token.or(peer) {
                e.blob(s.as_bytes())?;
            }
            self.encode(&mut e)?;
            let flags = u8::from(token.is_some()) | u8::from(peer.is_some()) << 1;
            let mut bytes = MAGIC.to_vec();
            Envelope {
                op: self.op(),
                flags,
                id,
                len: e.bytes.len(),
            }
            .write(&mut bytes)?;
            bytes.extend(e.bytes);
            Ok(bytes)
        }
    }

    impl Response {
        fn payloads(&self, n: usize, metadata: usize) -> Result<usize> {
            let meshes = match self {
                Self::Scene { delta } => delta.meshes as usize,
                Self::Preview { mime } => {
                    check(*mime < 2 && (1..=TOTAL).contains(&n))?;
                    0
                }
                Self::RenderFrame { file_format, .. } => {
                    check(n == 0 && *file_format <= 2)?;
                    0
                }
                Self::PlaybackPack { pack } => {
                    check(pack.layout()?.bytes == n)?;
                    0
                }
                Self::Lint {
                    strings, findings, ..
                } => {
                    let sid = |&id: &u32| (id as usize) < strings.len();
                    check(
                        n == 0
                            && findings.iter().all(|x| {
                                x.severity <= 2
                                    && sid(&x.code)
                                    && sid(&x.message)
                                    && x.triangle >= -1
                                    && x.objects.iter().all(sid)
                            }),
                    )?;
                    0
                }
                _ => {
                    check(n == 0)?;
                    0
                }
            };
            let descriptors = meshes * 36;
            check(
                metadata + descriptors <= HEADER
                    && n >= descriptors + meshes
                    && n - descriptors <= TOTAL,
            )?;
            if matches!(self, Self::Scene { .. }) && meshes == 0 {
                check(n == 0)?;
            }
            Ok(meshes)
        }
        /// Encode this response's raw body bytes without the 12-byte BKU1 envelope (used by BKU2).
        pub fn encode_body(&self) -> Result<Vec<u8>> {
            let mut e = Encoder::default();
            self.encode(&mut e)?;
            Ok(e.bytes)
        }
        /// Decode a BKU1 response body of opcode `op` from the prefix of `bytes`, returning `(Response, bytes_consumed)`.
        pub fn decode_body_prefix(op: u8, bytes: &[u8]) -> Result<(Self, usize)> {
            let limit = bytes.len().min(HEADER);
            let mut cursor: &[u8] = &bytes[..limit];
            let mut d = Decoder {
                input: &mut cursor,
                left: limit,
                items: MAX_ITEMS,
            };
            let resp = Self::decode(op, &mut d)?;
            let used = limit - d.left;
            let _ = resp.payloads(0, used)?;
            Ok((resp, used))
        }
        /// `remaining` includes the 36-byte descriptor for each mesh.
        pub fn prefix(&self, id: u32, remaining: usize) -> Result<Vec<u8>> {
            check(remaining <= MAX_FRAME_BYTES)?;
            let mut e = Encoder::default();
            self.encode(&mut e)?;
            if matches!(self, Self::PlaybackPack { .. }) {
                e.bytes.resize(e.bytes.len().next_multiple_of(4), 0);
            }
            self.payloads(remaining, e.bytes.len())?;
            let mut bytes = Vec::with_capacity(12 + e.bytes.len());
            Envelope {
                op: self.op(),
                flags: 0,
                id,
                len: e.bytes.len() + remaining,
            }
            .write(&mut bytes)?;
            bytes.extend(e.bytes);
            Ok(bytes)
        }
    }
    pub struct Mesh {
        pub hash: [u8; 32],
        pub len: u32,
    }
    impl Mesh {
        pub fn read(r: &mut impl Read) -> Result<Self> {
            let mut bytes = [0; 36];
            r.read_exact(&mut bytes)?;
            let len = u32::from_le_bytes(bytes[32..].try_into().unwrap());
            check((1..=CHUNK).contains(&(len as usize)))?;
            Ok(Self {
                hash: bytes[..32].try_into().unwrap(),
                len,
            })
        }
        pub fn write(&self, w: &mut impl Write) -> Result<()> {
            check((1..=CHUNK).contains(&(self.len as usize)))?;
            w.write_all(&self.hash)?;
            w.write_all(&self.len.to_le_bytes())
        }
    }
    pub fn encode_binval(val: &BinVal) -> Result<Vec<u8>> {
        let mut e = Encoder::default();
        e.put(val)?;
        Ok(e.bytes)
    }

    pub fn decode_binval_prefix(bytes: &[u8]) -> Result<(BinVal, usize)> {
        let limit = bytes.len().min(HEADER);
        let mut cursor: &[u8] = &bytes[..limit];
        let mut d = Decoder {
            input: &mut cursor,
            left: limit,
            items: MAX_ITEMS,
        };
        let val = d.get::<BinVal>()?;
        Ok((val, limit - d.left))
    }

    variants!(Call {
        1 => List{},
        2 => Watch { session: String, interval_ms: u32 },
        3 => Snapshot { session: String },
        4 => Preview { session: String, width: u32, height: u32, camera: Option<String> },
        5 => SetFrame { session: String, frame: i32 },
        6 => PlaybackPack { session: String, frame_start: Option<i32>, frame_end: Option<i32>, include_skin: Option<bool> },
        7 => ExtList { session: String },
        8 => ExtPanel { session: String, id: String, selection: Vec<String> },
        9 => ExtInvoke { session: String, id: String, operation: String, input: BinVal },
        10 => Lint { session: String, include_static: bool, top: u32, rig: bool },
        12 => ExtOverlay { session: String, id: String, selection: Vec<String> },
        13 => AnimKeysList { session: String },
        14 => AnimKeysEdit { session: String, operation: String, input: BinVal },
        0x0f => SessionInfo { session: String, want_digest: bool, camera: Option<String> },
        0x10 => RenderFrame {
            session: String,
            frame: i32,
            width: u32,
            height: u32,
            percentage: u32,
            samples: u32,
            engine: u8,
            device: u8,
            file_format: u8,
            film_transparent: bool,
            camera: Option<String>,
            scene: Option<String>,
            passes: Vec<String>,
            path: Option<String>,
            use_cache: bool,
        },
        0x1a => RenderSequence {
            session: String,
            start: Option<i32>,
            end: Option<i32>,
            step: Option<i32>,
            frames: Vec<i32>,
            width: u32,
            height: u32,
            percentage: u32,
            samples: u32,
            engine: u8,
            device: u8,
            file_format: u8,
            film_transparent: bool,
            camera: Option<String>,
            scene: Option<String>,
            passes: Vec<String>,
            output_dir: Option<String>,
            use_cache: bool,
        },
        0x1b => ProgramRun {
            session: String,
            mode: u8,
            program: String,
            cwd: String,
            inputs: Vec<String>,
            args: Vec<ProgramArg>,
            denoise: bool,
            include_qa: bool,
        },
        0x31 => RemoteRun {
            session: String,
            permit: String,
            worker: String,
            bundle_path: String,
            result_path: String,
        },
        0x32 => PullScene {
            session: String,
            permit: String,
            dest_path: String,
        },
        0x33 => RemoteSceneInfo {
            session: String,
        }
    });
    impl Call {
        pub fn session(&self) -> Option<&str> {
            match self {
                Self::List {} => None,
                Self::Watch { session, .. }
                | Self::Snapshot { session }
                | Self::Preview { session, .. }
                | Self::SetFrame { session, .. }
                | Self::PlaybackPack { session, .. }
                | Self::ExtList { session }
                | Self::ExtPanel { session, .. }
                | Self::ExtInvoke { session, .. }
                | Self::Lint { session, .. }
                | Self::ExtOverlay { session, .. }
                | Self::AnimKeysList { session }
                | Self::AnimKeysEdit { session, .. }
                | Self::SessionInfo { session, .. }
                | Self::RenderFrame { session, .. }
                | Self::RenderSequence { session, .. }
                | Self::ProgramRun { session, .. }
                | Self::RemoteRun { session, .. }
                | Self::PullScene { session, .. }
                | Self::RemoteSceneInfo { session } => Some(session),
            }
        }
        pub fn requires_control(&self) -> bool {
            matches!(
                self,
                Self::SetFrame { .. }
                    | Self::ExtInvoke { .. }
                    | Self::AnimKeysEdit { .. }
                    | Self::RenderFrame { .. }
                    | Self::RenderSequence { .. }
                    | Self::ProgramRun { .. }
                    | Self::RemoteRun { .. }
                    | Self::PullScene { .. }
            )
        }
        pub(super) fn valid(&self) -> bool {
            if self
                .session()
                .is_some_and(|s| s.is_empty() || s.contains('\0'))
            {
                return false;
            }
            match self {
                Self::Watch { interval_ms, .. } => matches!(*interval_ms, 0 | 8..=60000),
                Self::Preview {
                    width,
                    height,
                    camera,
                    ..
                } => {
                    (4..=65_536).contains(width)
                        && (4..=65_536).contains(height)
                        && camera
                            .as_ref()
                            .is_none_or(|c| !c.is_empty() && !c.contains('\0'))
                }
                Self::SetFrame { frame, .. } => (-1_048_574..=1_048_574).contains(frame),
                Self::PlaybackPack {
                    frame_start,
                    frame_end,
                    include_skin,
                    ..
                } => playback::Range {
                    frame_start: *frame_start,
                    frame_end: *frame_end,
                    include_skin: *include_skin,
                }
                .valid(),
                Self::ExtPanel { id, selection, .. } => {
                    !id.is_empty() && selection.iter().all(|s| !s.is_empty() && !s.contains('\0'))
                }
                Self::ExtInvoke { id, operation, .. } => !id.is_empty() && !operation.is_empty(),
                Self::ExtOverlay { id, selection, .. } => {
                    !id.is_empty() && selection.iter().all(|s| !s.is_empty() && !s.contains('\0'))
                }
                Self::AnimKeysList { .. } => true,
                Self::AnimKeysEdit { operation, .. } => !operation.is_empty(),
                Self::SessionInfo { camera, .. } => camera
                    .as_ref()
                    .is_none_or(|c| !c.is_empty() && !c.contains('\0')),
                Self::RenderFrame {
                    frame,
                    width,
                    height,
                    percentage,
                    samples,
                    engine,
                    device,
                    file_format,
                    camera,
                    scene,
                    passes,
                    path,
                    ..
                } => {
                    let ok_opt = |v: &Option<String>| {
                        v.as_ref()
                            .is_none_or(|s| !s.is_empty() && !s.contains('\0'))
                    };
                    (-1_048_574..=1_048_574).contains(frame)
                        && (*width == 0 || (4..=65_536).contains(width))
                        && (*height == 0 || (4..=65_536).contains(height))
                        && (*percentage == 0 || (1..=32_767).contains(percentage))
                        && (*samples == 0 || (1..=16_777_216).contains(samples))
                        && *engine <= 3
                        && *device <= 4
                        && *file_format <= 2
                        && ok_opt(camera)
                        && ok_opt(scene)
                        && ok_opt(path)
                        && passes.iter().all(|p| !p.is_empty() && !p.contains('\0'))
                }
                Self::RenderSequence {
                    start,
                    end,
                    step,
                    frames,
                    width,
                    height,
                    percentage,
                    samples,
                    engine,
                    device,
                    file_format,
                    camera,
                    scene,
                    passes,
                    output_dir,
                    ..
                } => {
                    let ok_opt = |v: &Option<String>| {
                        v.as_ref()
                            .is_none_or(|s| !s.is_empty() && !s.contains('\0'))
                    };
                    let ok_frame = |f: &i32| (-1_048_574..=1_048_574).contains(f);
                    start.as_ref().is_none_or(ok_frame)
                        && end.as_ref().is_none_or(ok_frame)
                        && step.as_ref().is_none_or(|s| (1..=1_048_574).contains(s))
                        && frames.iter().all(ok_frame)
                        && (*width == 0 || (4..=65_536).contains(width))
                        && (*height == 0 || (4..=65_536).contains(height))
                        && (*percentage == 0 || (1..=32_767).contains(percentage))
                        && (*samples == 0 || (1..=16_777_216).contains(samples))
                        && *engine <= 3
                        && *device <= 4
                        && *file_format <= 2
                        && ok_opt(camera)
                        && ok_opt(scene)
                        && ok_opt(output_dir)
                        && passes.iter().all(|p| !p.is_empty() && !p.contains('\0'))
                }
                Self::ProgramRun {
                    mode,
                    program,
                    cwd,
                    inputs,
                    args,
                    ..
                } => {
                    let ok_program = if *mode == 1 {
                        !program.is_empty() && !program.contains('\0')
                    } else {
                        !program.trim().is_empty() && !program.contains('\0')
                    };
                    *mode <= 2
                        && ok_program
                        && !cwd.contains('\0')
                        && inputs.iter().all(|s| !s.is_empty() && !s.contains('\0'))
                        && args.iter().all(|a| {
                            !a.key.is_empty() && !a.key.contains('\0') && !a.value.contains('\0')
                        })
                }
                Self::RemoteRun {
                    permit,
                    worker,
                    bundle_path,
                    result_path,
                    ..
                } => {
                    !permit.contains('\0')
                        && !worker.contains('\0')
                        && !bundle_path.trim().is_empty()
                        && !bundle_path.contains('\0')
                        && !result_path.trim().is_empty()
                        && !result_path.contains('\0')
                }
                Self::PullScene {
                    permit, dest_path, ..
                } => {
                    !permit.contains('\0')
                        && !dest_path.trim().is_empty()
                        && !dest_path.contains('\0')
                }
                _ => true,
            }
        }
        pub fn accepts(&self, op: u8) -> bool {
            op == 0x80
                || op == 0x81
                || op
                    == match self {
                        Self::List {} => 0x82,
                        Self::Watch { .. } => 0x83,
                        _ => self.op() | 0x80,
                    }
        }
    }

    record!(Session {
        name: String,
        peer: String,
        blend_path: String,
        dirty: bool,
        frame: i32,
        readonly: bool
    });
    record!(PanelSpec {
        title: String,
        icon: Option<String>,
        state_op: String,
        overlay_op: Option<String>,
        drag_op: Option<String>,
        select_op: Option<String>,
        actions: Vec<String>
    });
    record!(Extension { id: String, version: String, summary: String, operations: Vec<String>, panel: Option<PanelSpec> });
    record!(Section { id: String, title: String, collapsible: bool, controls: Vec<Control> });
    record!(Choice {
        value: String,
        label: String
    });
    record!(SegmentedChoice {
        value: String,
        label: String,
        shortcut: Option<String>
    });
    record!(ToolbarItem {
        id: String,
        label: String,
        shortcut: Option<String>,
        icon: Option<String>,
        active: bool,
        tone: String,
        group: u8,
        op: String,
        input: BinVal
    });
    record!(Drawer {
        tab: String,
        tab_op: String,
        tabs: Vec<Choice>,
        groups: Vec<DrawerGroup>
    });
    record!(DrawerGroup {
        id: String,
        title: String,
        action_label: Option<String>,
        action_op: Option<String>,
        action_input: BinVal,
        controls: Vec<Control>
    });
    record!(InspectorCard {
        title: String,
        subtitle: Option<String>,
        badge: Option<String>,
        badge_tone: Option<String>,
        sections: Vec<Section>
    });
    record!(OverlayBone {
        a: [f32; 3],
        b: [f32; 3],
        color: u32,
        width: f32
    });
    record!(OverlayHandle {
        id: String,
        label: String,
        pos: [f32; 3],
        rot: [f32; 4],
        color: u32,
        radius: f32,
        pinned: bool,
        selected: bool,
        gizmo: u8
    });
    record!(AnimKey {
        frame: i32,
        author: u8,
        ease_in: u8,
        ease_out: u8
    });
    record!(AnimTrack {
        actor: String,
        clip: String,
        length: i32,
        fps: f32,
        looping: bool,
        keys: Vec<AnimKey>,
        sparkline: Vec<f32>
    });
    record!(Finding { severity: u8, code: u32, message: u32, triangle: i32, objects: Vec<u32> });
    record!(RenderedFrame {
        frame: i32,
        path: String,
        cached: bool
    });
    record!(ProgramArg {
        key: String,
        value: String
    });
    variants!(Control {
        0 => Slider { id: String, label: String, op: String, param: String, value: f32, min: f32, max: f32, step: f32, unit: Option<String> },
        1 => Toggle { id: String, label: String, op: String, param: String, value: bool },
        2 => Select { id: String, label: String, op: String, param: String, value: String, options: Vec<Choice> },
        3 => Color { id: String, label: String, op: String, param: String, value: [f32;3] },
        4 => Button { id: String, label: String, op: String, input: BinVal },
        5 => Readonly { id: String, label: String, value: BinVal },
        6 => Segmented { id: String, label: String, op: String, param: String, value: String, input: BinVal, options: Vec<SegmentedChoice> },
        7 => Number { id: String, label: String, op: String, param: String, value: f32, min: f32, max: f32, step: f32, unit: Option<String> },
        8 => Vec2 { id: String, label: String, op: String, param_x: String, param_y: String, axis_x: String, axis_y: String, value: [f32;2], min: f32, max: f32, step: f32 },
        9 => Badge { id: String, label: String, text: String, tone: String },
        10 => ClipRow { id: String, label: String, selected: bool, looping: bool, tag: Option<String>, select_op: String, input: BinVal, rename_op: Option<String>, duplicate_op: Option<String>, delete_op: Option<String> }
    });
    impl Wire for Control {
        fn read(d: &mut Decoder<'_>) -> Result<Self> {
            Self::decode(d.get()?, d)
        }
        fn write(&self, e: &mut Encoder) -> Result<()> {
            e.put(&self.op())?;
            self.encode(e)
        }
    }
    variants!(Response {
        0x80 => Error { code: String, message: String, fix_hint: String },
        0x81 => Heartbeat{},
        0x82 => List { sessions: Vec<Session> },
        0x83 => Scene { delta: Delta },
        0x84 => Preview { mime: u8 },
        0x85 => SetFrame { frame: i32, revision: u64 },
        0x86 => PlaybackPack { pack: Pack },
        0x87 => ExtList { extensions: Vec<Extension> },
        0x88 => ExtPanel {
            sections: Vec<Section>,
            toolbar: Vec<ToolbarItem>,
            drawer: Option<Drawer>,
            inspector: Option<InspectorCard>
        },
        0x89 => ExtInvoke { ok: bool, revision: u64, output: BinVal },
        0x8a => Lint { errors: u32, warnings: u32, strings: Vec<String>, findings: Vec<Finding> },
        0x8c => ExtOverlay {
            show_joints: bool,
            studio_floor: bool,
            bones: Vec<OverlayBone>,
            handles: Vec<OverlayHandle>
        },
        0x8d => AnimKeysList { active_clip: String, tracks: Vec<AnimTrack> },
        0x8e => AnimKeysEdit { ok: bool, revision: u64, output: BinVal },
        0x8f => SessionInfo {
            session_id: String,
            pid: u32,
            producer_generation: u64,
            scene: String,
            filepath: String,
            dirty: bool,
            sequence_digest: Option<String>,
        },
        0x90 => RenderFrame {
            path: String,
            frame: i32,
            width: u32,
            height: u32,
            file_format: u8,
            bytes: u64,
            producer_generation: u64,
            cached: bool,
        },
        0x9a => RenderSequence {
            sequence_digest: String,
            producer_generation: u64,
            cached_count: u32,
            rendered_count: u32,
            frames: Vec<RenderedFrame>,
        },
        0x9b => ProgramRun {
            cache_hit: bool,
            compile_ms: f64,
            dlopen_exec_ms: f64,
            sync_ms: f64,
            flush_ms: f64,
            worker_render_ms: f64,
            worker_pid: u32,
            artifact_hash: String,
        },
        0xb1 => RemoteRun {
            ok: bool,
            result_bytes: u64,
        },
        0xb2 => PullScene {
            bytes: u64,
            sha256_hex: String,
        },
        0xb3 => RemoteSceneInfo {
            pinned: bool,
            provider: String,
            preset: String,
            volume_id: String,
            seeder_hex: String,
            manifest_hex: String,
            logical_bytes: u64,
        }
    });
    #[derive(Debug, PartialEq, Clone)]
    pub enum BinVal {
        Null,
        Bool(bool),
        I64(i64),
        F64(f64),
        Str(String),
        Bytes(Vec<u8>),
        Array(Vec<Self>),
        Map(BTreeMap<String, Self>),
    }
    impl Wire for BinVal {
        fn read(d: &mut Decoder<'_>) -> Result<Self> {
            Self::decode(d, 1)
        }
        fn write(&self, e: &mut Encoder) -> Result<()> {
            self.encode(e, 1)
        }
    }
    impl BinVal {
        fn decode(d: &mut Decoder<'_>, depth: usize) -> Result<Self> {
            check(depth <= MAX_DEPTH)?;
            Ok(match d.get::<u8>()? {
                0 => Self::Null,
                1 => Self::Bool(d.get()?),
                2 => Self::I64(d.get()?),
                3 => Self::F64(d.get()?),
                4 => Self::Str(d.get()?),
                5 => Self::Bytes(d.bytes()?),
                6 => Self::Array(
                    (0..d.count()?)
                        .map(|_| Self::decode(d, depth + 1))
                        .collect::<Result<_>>()?,
                ),
                7 => {
                    let mut map = BTreeMap::new();
                    for _ in 0..d.count()? {
                        let key = d.get()?;
                        check(map.insert(key, Self::decode(d, depth + 1)?).is_none())?;
                    }
                    Self::Map(map)
                }
                _ => return Err(invalid()),
            })
        }
        fn encode(&self, e: &mut Encoder, depth: usize) -> Result<()> {
            check(depth <= MAX_DEPTH)?;
            match self {
                Self::Null => e.put(&0u8),
                Self::Bool(v) => {
                    e.put(&1u8)?;
                    e.put(v)
                }
                Self::I64(v) => {
                    e.put(&2u8)?;
                    e.put(v)
                }
                Self::F64(v) => {
                    e.put(&3u8)?;
                    e.put(v)
                }
                Self::Str(v) => {
                    e.put(&4u8)?;
                    e.put(v)
                }
                Self::Bytes(v) => {
                    e.put(&5u8)?;
                    e.blob(v)
                }
                Self::Array(v) => {
                    e.put(&6u8)?;
                    e.count(v.len())?;
                    v.iter().try_for_each(|x| x.encode(e, depth + 1))
                }
                Self::Map(v) => {
                    e.put(&7u8)?;
                    e.count(v.len())?;
                    for (k, x) in v {
                        e.put(k)?;
                        x.encode(e, depth + 1)?
                    }
                    Ok(())
                }
            }
        }
    }

    record!(Camera {
        name: u32,
        matrix_world: [f32; 16],
        lens_mm: f32,
        sensor_width_mm: f32,
        ortho_scale: f32,
        clip_start: f32,
        clip_end: f32,
        flags: u8
    });
    record!(Entity { name: u32, kind: u8, parent: u32, collections: Vec<u32> });
    #[derive(Clone, Debug, PartialEq)]
    pub struct Object {
        pub name: u32,
        pub matrix: Option<[f32; 16]>,
        pub hash: Option<[u8; 32]>,
        pub color: Option<[f32; 4]>,
        pub visible: bool,
        pub polygons: Option<u32>,
    }
    impl Wire for Object {
        fn read(d: &mut Decoder<'_>) -> Result<Self> {
            let name = d.get()?;
            let flags = d.get::<u8>()?;
            check(flags < 32)?;
            Ok(Self {
                name,
                matrix: (flags & 1 != 0).then(|| d.get()).transpose()?,
                hash: (flags & 2 != 0).then(|| d.get()).transpose()?,
                color: (flags & 4 != 0).then(|| d.get()).transpose()?,
                visible: flags & 8 != 0,
                polygons: (flags & 16 != 0).then(|| d.get()).transpose()?,
            })
        }
        fn write(&self, e: &mut Encoder) -> Result<()> {
            e.put(&self.name)?;
            let flags = u8::from(self.matrix.is_some())
                | u8::from(self.hash.is_some()) << 1
                | u8::from(self.color.is_some()) << 2
                | u8::from(self.visible) << 3
                | u8::from(self.polygons.is_some()) << 4;
            e.put(&flags)?;
            if let Some(x) = &self.matrix {
                e.put(x)?;
            }
            if let Some(x) = &self.hash {
                e.put(x)?;
            }
            if let Some(x) = &self.color {
                e.put(x)?;
            }
            if let Some(x) = &self.polygons {
                e.put(x)?;
            }
            Ok(())
        }
    }
    #[derive(Clone, Debug, PartialEq)]
    pub struct Delta {
        pub revision: u64,
        pub frame: i32,
        pub start: i32,
        pub end: i32,
        pub fps: f32,
        pub sections: u32,
        pub strings: Vec<String>,
        pub camera: Option<Camera>,
        pub cameras: Vec<Camera>,
        pub objects: Vec<Object>,
        pub removed: Vec<u32>,
        pub entities: Vec<Entity>,
        pub blend_path: Option<u32>,
        pub subscription: Option<u64>,
        pub meshes: u32,
    }
    impl Delta {
        fn validate(&self) -> Result<()> {
            let sid = |&id: &u32| (id as usize) < self.strings.len();
            let f = self.sections;
            check(
                f < 512
                    && (f & 1 != 0 || self.entities.is_empty())
                    && (f & 2 != 0 || self.frame == 0)
                    && (f & 4 != 0 || self.start == 0)
                    && (f & 8 != 0 || self.end == 0)
                    && (f & 16 != 0 || self.fps == 0.)
                    && (f & 32 != 0 || self.camera.is_none())
                    && (f & 64 != 0 || self.cameras.is_empty())
                    && (f & 128 != 0) == self.blend_path.is_some()
                    && (f & 256 != 0) == self.subscription.is_some()
                    && self.blend_path.as_ref().is_none_or(sid)
                    && self
                        .camera
                        .iter()
                        .chain(&self.cameras)
                        .all(|x| sid(&x.name) && x.flags < 4)
                    && self.objects.iter().all(|x| sid(&x.name))
                    && self.removed.iter().all(sid)
                    && self.entities.iter().all(|x| {
                        sid(&x.name)
                            && x.kind <= 9
                            && (x.parent == u32::MAX || sid(&x.parent))
                            && x.collections.iter().all(sid)
                    })
                    && self.meshes as usize <= MAX_COUNT,
            )
        }
    }
    impl Wire for Delta {
        fn read(d: &mut Decoder<'_>) -> Result<Self> {
            let revision = d.get()?;
            let frame = d.get()?;
            let start = d.get()?;
            let end = d.get()?;
            let fps = d.get()?;
            let has_camera = d.get::<bool>()?;
            let sections = d.get::<u32>()?;
            let v = Self {
                revision,
                frame,
                start,
                end,
                fps,
                sections,
                strings: d.get()?,
                camera: has_camera.then(|| d.get()).transpose()?,
                cameras: d.get()?,
                objects: d.get()?,
                removed: d.get()?,
                entities: if sections & 1 != 0 { d.get()? } else { vec![] },
                blend_path: (sections & 128 != 0).then(|| d.get()).transpose()?,
                subscription: (sections & 256 != 0).then(|| d.get()).transpose()?,
                meshes: d.get()?,
            };
            v.validate()?;
            Ok(v)
        }
        fn write(&self, e: &mut Encoder) -> Result<()> {
            self.validate()?;
            e.put(&self.revision)?;
            e.put(&self.frame)?;
            e.put(&self.start)?;
            e.put(&self.end)?;
            e.put(&self.fps)?;
            e.put(&self.camera.is_some())?;
            e.put(&self.sections)?;
            e.put(&self.strings)?;
            if let Some(camera) = &self.camera {
                e.put(camera)?;
            }
            e.put(&self.cameras)?;
            e.put(&self.objects)?;
            e.put(&self.removed)?;
            if self.sections & 1 != 0 {
                e.put(&self.entities)?;
            }
            if let Some(v) = self.blend_path {
                e.put(&v)?;
            }
            if let Some(v) = self.subscription {
                e.put(&v)?;
            }
            e.put(&self.meshes)
        }
    }
    record!(Rig { name: u32, bones: Vec<u32> });
    record!(Skin {
        object: u32,
        hash: [u8; 32],
        rig: u32,
        vertices: u32,
        bind: [f32; 16],
        mesh_to_rig: [f32; 16],
        preserve_volume: bool
    });
    record!(Pack{
        revision: u64, start: i32, end: i32, fps: f32, frames: u32, strings: Vec<String>,
        objects: Vec<u32>, cameras: Vec<u32>, rigs: Vec<Rig>, skins: Vec<Skin>, include_skin: bool
    });
    impl Pack {
        pub fn layout(&self) -> Result<playback::Layout> {
            let sid = |&id: &u32| (id as usize) < self.strings.len();
            check(
                i64::from(self.end) - i64::from(self.start) + 1 == i64::from(self.frames)
                    && self.objects.iter().all(sid)
                    && self
                        .cameras
                        .iter()
                        .all(|&i| (i as usize) < self.objects.len())
                    && self
                        .rigs
                        .iter()
                        .all(|r| sid(&r.name) && r.bones.iter().all(sid))
                    && self
                        .skins
                        .iter()
                        .all(|s| sid(&s.object) && (s.rig as usize) < self.rigs.len()),
            )?;
            let bones = self
                .rigs
                .iter()
                .try_fold(0usize, |n, r| n.checked_add(r.bones.len()))
                .ok_or_else(invalid)?;
            let vertices = self
                .skins
                .iter()
                .try_fold(0usize, |n, s| n.checked_add(s.vertices as usize))
                .ok_or_else(invalid)?;
            playback::Layout::new(
                self.frames as usize,
                self.objects.len(),
                self.cameras.len(),
                bones,
                vertices,
            )
            .ok_or_else(invalid)
        }
    }

    // Boundary to the actor's in-memory scene and extension values. No textual
    // serialization or parsing. The binary reader never materializes this model.

    use serde_json::Value as V;
    use std::collections::HashMap;

    fn text(v: &V) -> Result<&str> {
        v.as_str().ok_or_else(invalid)
    }
    fn string(v: &V) -> Result<String> {
        Ok(text(v)?.into())
    }
    fn array(v: &V) -> Result<&[V]> {
        v.as_array().map(Vec::as_slice).ok_or_else(invalid)
    }
    fn list<T>(v: &V, f: impl FnMut(&V) -> Result<T>) -> Result<Vec<T>> {
        array(v)?.iter().map(f).collect()
    }
    fn uint(v: &V) -> Result<u32> {
        v.as_u64()
            .and_then(|i| i.try_into().ok())
            .ok_or_else(invalid)
    }
    fn int(v: &V) -> Result<i32> {
        v.as_i64()
            .and_then(|i| i.try_into().ok())
            .ok_or_else(invalid)
    }
    fn float(v: &V) -> Result<f32> {
        v.as_f64().map(|x| x as f32).ok_or_else(invalid)
    }
    fn floats<const N: usize>(v: &V) -> Result<[f32; N]> {
        let values = array(v)?;
        check(values.len() == N)?;
        let mut out = [0.; N];
        for (x, y) in out.iter_mut().zip(values) {
            *x = float(y)?;
        }
        Ok(out)
    }
    fn color(v: &V) -> Result<u32> {
        if let Some(n) = v.as_u64() {
            check(n <= 0xffffff)?;
            return Ok(n as u32);
        }
        if let Some(s) = v.as_str() {
            let hex = s.strip_prefix('#').ok_or_else(invalid)?;
            check(hex.len() == 6 && hex.bytes().all(|b| b.is_ascii_hexdigit()))?;
            return u32::from_str_radix(hex, 16).map_err(|_| invalid());
        }
        Err(invalid())
    }
    fn input(v: &V) -> Result<BinVal> {
        if v.is_null() {
            return Ok(BinVal::Map(Default::default()));
        }
        match BinVal::convert(v, 1)? {
            m @ BinVal::Map(_) => Ok(m),
            _ => Err(invalid()),
        }
    }
    fn choice(v: &V) -> Result<Choice> {
        Ok(Choice {
            value: string(&v["value"])?,
            label: string(&v["label"])?,
        })
    }
    fn section(x: &V) -> Result<Section> {
        Ok(Section {
            id: string(&x["id"])?,
            title: string(&x["title"])?,
            collapsible: x["collapsible"] == true,
            controls: list(&x["controls"], control)?,
        })
    }
    fn opt_string(v: &V) -> Result<Option<String>> {
        match v {
            V::Null => Ok(None),
            V::String(s) => Ok(Some(s.clone())),
            _ => Err(invalid()),
        }
    }
    pub fn hash(v: &V) -> Result<[u8; 32]> {
        let bytes = text(v)?.as_bytes();
        check(bytes.len() == 64)?;
        fn digit(b: u8) -> Result<u8> {
            match b {
                b'0'..=b'9' => Ok(b - b'0'),
                b'a'..=b'f' => Ok(b - b'a' + 10),
                _ => Err(invalid()),
            }
        }
        let mut out = [0; 32];
        for (x, p) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
            *x = digit(p[0])? << 4 | digit(p[1])?;
        }
        Ok(out)
    }
    impl BinVal {
        pub(super) fn convert(v: &V, depth: usize) -> Result<Self> {
            check(depth <= MAX_DEPTH)?;
            let child = |v: &V| Self::convert(v, depth + 1);
            Ok(match v {
                V::Null => Self::Null,
                V::Bool(b) => Self::Bool(*b),
                V::Number(n) if n.is_f64() => Self::F64(n.as_f64().ok_or_else(invalid)?),
                V::Number(n) => Self::I64(n.as_i64().ok_or_else(invalid)?),
                V::String(s) => Self::Str(s.clone()),
                V::Array(a) => Self::Array(a.iter().map(child).collect::<Result<_>>()?),
                V::Object(m) => Self::Map(
                    m.iter()
                        .map(|(k, v)| Ok((k.clone(), child(v)?)))
                        .collect::<Result<_>>()?,
                ),
            })
        }
        /// Extension schemas see a byte vector as an array of unsigned integers.
        pub fn into_input(self) -> V {
            match self {
                Self::Null => V::Null,
                Self::Bool(b) => b.into(),
                Self::I64(n) => n.into(),
                Self::F64(n) => n.into(),
                Self::Str(s) => s.into(),
                Self::Bytes(b) => b.into(),
                Self::Array(a) => V::Array(a.into_iter().map(Self::into_input).collect()),
                Self::Map(m) => {
                    V::Object(m.into_iter().map(|(k, x)| (k, x.into_input())).collect())
                }
            }
        }
    }
    #[derive(Default)]
    struct Table<'a> {
        ids: HashMap<&'a str, u32>,
        strings: Vec<String>,
    }
    impl<'a> Table<'a> {
        fn sid(&mut self, x: &'a V) -> Result<u32> {
            let name = text(x)?;
            Ok(*self.ids.entry(name).or_insert_with(|| {
                let id = self.strings.len() as u32;
                self.strings.push(name.into());
                id
            }))
        }
        fn ids(&mut self, v: &'a V) -> Result<Vec<u32>> {
            array(v)?.iter().map(|x| self.sid(x)).collect()
        }
        fn camera(&mut self, x: &'a V) -> Result<Camera> {
            Ok(Camera {
                name: self.sid(&x["name"])?,
                matrix_world: floats(&x["matrix_world"])?,
                lens_mm: float(&x["lens_mm"])?,
                sensor_width_mm: float(&x["sensor_width_mm"])?,
                ortho_scale: float(&x["ortho_scale"])?,
                clip_start: float(&x["clip_start"])?,
                clip_end: float(&x["clip_end"])?,
                flags: u8::from(x["is_ortho"] == true) | u8::from(x["is_active"] == true) << 1,
            })
        }
    }
    fn delta(h: &V) -> Result<Delta> {
        let mut t = Table::default();
        let mut sections = 0;
        for (i, k) in [
            "outliner",
            "frame",
            "frame_start",
            "frame_end",
            "fps",
            "camera",
            "cameras",
            "blend_path",
            "revision",
        ]
        .iter()
        .enumerate()
        {
            if h.get(k).is_some() {
                sections |= 1 << i;
            }
        }
        let cameras = h.get("cameras").map(array).transpose()?.unwrap_or_default();
        let camera = if h["camera"].is_null() {
            None
        } else {
            let active = cameras
                .iter()
                .find(|x| x["name"] == h["camera"]["name"])
                .ok_or_else(invalid)?;
            Some(t.camera(active)?)
        };
        let cameras = cameras.iter().map(|x| t.camera(x)).collect::<Result<_>>()?;
        let mut objects = vec![];
        for x in array(&h["objects"])? {
            objects.push(Object {
                name: t.sid(&x["name"])?,
                matrix: x.get("matrix_world").map(floats).transpose()?,
                hash: x.get("mesh_hash").map(hash).transpose()?,
                color: x.get("material_rgba").map(floats).transpose()?,
                visible: x["visible"] != false,
                polygons: x.get("poly_count").map(uint).transpose()?,
            });
        }
        let removed = t.ids(&h["removed"])?;
        let mut entities = vec![];
        for x in h
            .get("outliner")
            .map(array)
            .transpose()?
            .unwrap_or_default()
        {
            let kind = [
                "MESH", "CAMERA", "LIGHT", "ARMATURE", "CURVE", "CURVES", "EMPTY", "FONT", "VOLUME",
            ]
            .iter()
            .position(|k| x["object_type"] == *k)
            .unwrap_or(9) as u8;
            entities.push(Entity {
                name: t.sid(&x["name"])?,
                kind,
                parent: if x["parent"].is_null() {
                    u32::MAX
                } else {
                    t.sid(&x["parent"])?
                },
                collections: t.ids(&x["collections"])?,
            });
        }
        let blend_path = h.get("blend_path").map(|x| t.sid(x)).transpose()?;
        Ok(Delta {
            revision: h["scene_revision"].as_u64().ok_or_else(invalid)?,
            frame: h.get("frame").map(int).transpose()?.unwrap_or_default(),
            start: h
                .get("frame_start")
                .map(int)
                .transpose()?
                .unwrap_or_default(),
            end: h.get("frame_end").map(int).transpose()?.unwrap_or_default(),
            fps: h.get("fps").map(float).transpose()?.unwrap_or_default(),
            sections,
            strings: t.strings,
            camera,
            cameras,
            objects,
            removed,
            entities,
            blend_path,
            subscription: h["revision"].as_u64(),
            meshes: array(&h["meshes"])?
                .len()
                .try_into()
                .map_err(|_| invalid())?,
        })
    }
    fn pack(h: &V) -> Result<Pack> {
        let mut t = Table::default();
        let mut objects = vec![];
        for x in array(&h["animated_objects"])? {
            check(uint(&x["index"])? as usize == objects.len())?;
            objects.push(t.sid(&x["name"])?);
        }
        let cameras = list(&h["animated_cameras"], |x| uint(&x["index"]))?;
        let mut rigs = vec![];
        for x in array(&h["armatures"])? {
            rigs.push(Rig {
                name: t.sid(&x["name"])?,
                bones: t.ids(&x["bone_names"])?,
            });
        }
        let mut skins = vec![];
        for x in array(&h["skinned_meshes"])? {
            skins.push(Skin {
                object: t.sid(&x["object_name"])?,
                hash: hash(&x["mesh_hash"])?,
                rig: uint(&x["armature_index"])?,
                vertices: uint(&x["vertex_count"])?,
                bind: floats(&x["bind_world_matrix"])?,
                mesh_to_rig: floats(&x["mesh_to_armature"])?,
                preserve_volume: x["preserve_volume"] == true,
            });
        }
        Ok(Pack {
            revision: h["scene_revision"].as_u64().ok_or_else(invalid)?,
            start: int(&h["frame_start"])?,
            end: int(&h["frame_end"])?,
            fps: float(&h["fps"])?,
            frames: uint(&h["frame_count"])?,
            strings: t.strings,
            objects,
            cameras,
            rigs,
            skins,
            include_skin: h["include_skin"] == true,
        })
    }
    fn control(x: &V) -> Result<Control> {
        let id = string(&x["id"])?;
        let label = string(&x["label"])?;
        let op = || string(&x["op"]);
        let param = || string(&x["param"]);
        let value = &x["value"];
        Ok(match text(&x["type"])? {
            "slider" => Control::Slider {
                id,
                label,
                op: op()?,
                param: param()?,
                value: float(value)?,
                min: float(&x["min"])?,
                max: float(&x["max"])?,
                step: float(&x["step"])?,
                unit: x["unit"].as_str().map(str::to_owned),
            },
            "toggle" => Control::Toggle {
                id,
                label,
                op: op()?,
                param: param()?,
                value: value.as_bool().ok_or_else(invalid)?,
            },
            "select" => Control::Select {
                id,
                label,
                op: op()?,
                param: param()?,
                value: string(value)?,
                options: list(&x["options"], choice)?,
            },
            "color" => Control::Color {
                id,
                label,
                op: op()?,
                param: param()?,
                value: floats(value)?,
            },
            "button" => Control::Button {
                id,
                label,
                op: op()?,
                input: input(&x["input"])?,
            },
            "readonly" => Control::Readonly {
                id,
                label,
                value: BinVal::convert(value, 1)?,
            },
            "segmented" => Control::Segmented {
                id,
                label,
                op: op()?,
                param: param()?,
                value: string(value)?,
                input: input(&x["input"])?,
                options: list(&x["options"], |o| {
                    Ok(SegmentedChoice {
                        value: string(&o["value"])?,
                        label: string(&o["label"])?,
                        shortcut: o["shortcut"].as_str().map(str::to_owned),
                    })
                })?,
            },
            "number" => Control::Number {
                id,
                label,
                op: op()?,
                param: param()?,
                value: float(value)?,
                min: float(&x["min"])?,
                max: float(&x["max"])?,
                step: float(&x["step"])?,
                unit: x["unit"].as_str().map(str::to_owned),
            },
            "vec2" => Control::Vec2 {
                id,
                label,
                op: op()?,
                param_x: string(&x["param_x"])?,
                param_y: string(&x["param_y"])?,
                axis_x: x["axis_x"].as_str().unwrap_or("X").into(),
                axis_y: x["axis_y"].as_str().unwrap_or("Z").into(),
                value: floats(value)?,
                min: float(&x["min"])?,
                max: float(&x["max"])?,
                step: float(&x["step"])?,
            },
            "badge" => Control::Badge {
                id,
                label,
                text: string(&x["text"])?,
                tone: string(&x["tone"])?,
            },
            "clip_row" => Control::ClipRow {
                id,
                label,
                selected: x["selected"].as_bool().ok_or_else(invalid)?,
                looping: x["looping"].as_bool().ok_or_else(invalid)?,
                tag: x["tag"].as_str().map(str::to_owned),
                select_op: string(&x["select_op"])?,
                input: input(&x["input"])?,
                rename_op: x["rename_op"].as_str().map(str::to_owned),
                duplicate_op: x["duplicate_op"].as_str().map(str::to_owned),
                delete_op: x["delete_op"].as_str().map(str::to_owned),
            },
            _ => return Err(invalid()),
        })
    }
    fn extension(x: &V) -> Result<Extension> {
        let panel = if let Some(p) = x.get("panel") {
            Some(PanelSpec {
                title: string(&p["title"])?,
                icon: p["icon"].as_str().map(str::to_owned),
                state_op: string(&p["state_op"])?,
                overlay_op: p["overlay_op"].as_str().map(str::to_owned),
                drag_op: p["drag_op"].as_str().map(str::to_owned),
                select_op: p["select_op"].as_str().map(str::to_owned),
                actions: list(&p["actions"], string)?,
            })
        } else {
            None
        };
        Ok(Extension {
            id: string(&x["id"])?,
            version: string(&x["version"])?,
            summary: string(&x["summary"])?,
            operations: list(&x["operations"], string)?,
            panel,
        })
    }
    fn lint(h: &V) -> Result<Response> {
        let mut t = Table::default();
        let mut findings = vec![];
        for x in array(&h["findings"])? {
            let severity = match text(&x["severity"])? {
                "error" => 0,
                "warning" => 1,
                "info" => 2,
                _ => return Err(invalid()),
            };
            findings.push(Finding {
                severity,
                code: t.sid(&x["kind"])?,
                message: t.sid(x.get("message").unwrap_or(&x["kind"]))?,
                triangle: x.get("triangle").map(int).transpose()?.unwrap_or(-1),
                objects: t.ids(&x["objects"])?,
            });
        }
        Ok(Response::Lint {
            errors: uint(&h["errors"])?,
            warnings: uint(&h["warnings"])?,
            strings: t.strings,
            findings,
        })
    }

    pub fn from_header(h: &V) -> Result<Response> {
        if let Some(err) = h.get("error") {
            let msg = err
                .as_str()
                .or_else(|| err["message"].as_str())
                .unwrap_or("session error");
            let code = err["code"].as_str().unwrap_or(match msg {
                "PERMISSION_DENIED" | "AUTH_ERROR" => msg,
                _ => "SESSION_ERROR",
            });
            return Ok(Response::Error {
                code: code.into(),
                message: msg.into(),
                fix_hint: err["fix_hint"].as_str().unwrap_or_default().into(),
            });
        }
        if h["idle"] == true {
            return Ok(Response::Heartbeat {});
        }
        if h["schema"] == ba_core::engine_abi::watch::SCHEMA {
            return Ok(Response::Scene { delta: delta(h)? });
        }
        if h["schema"] == playback::SCHEMA {
            return Ok(Response::PlaybackPack { pack: pack(h)? });
        }
        if h.get("png_bytes").is_some() {
            return Ok(Response::Preview { mime: 0 });
        }
        if let Some(entries) = h.get("entries") {
            return Ok(Response::List {
                sessions: list(entries, |x| {
                    Ok(Session {
                        name: string(&x["session"])?,
                        peer: x["peer"].as_str().unwrap_or_default().into(),
                        blend_path: x["blend_path"].as_str().unwrap_or_default().into(),
                        dirty: x["dirty"] == true,
                        frame: x.get("frame").map(int).transpose()?.unwrap_or_default(),
                        readonly: x["readonly"] == true || x["state"] != "running",
                    })
                })?,
            });
        }
        if let Some(ext) = h.get("extensions") {
            return Ok(Response::ExtList {
                extensions: list(ext, extension)?,
            });
        }
        if h["schema"] == "baku.panel/1" {
            let opt = |key: &str| -> Result<Option<&V>> {
                match h.get(key) {
                    None | Some(V::Null) => Ok(None),
                    Some(v) => Ok(Some(v)),
                }
            };
            let sections = match opt("sections")? {
                Some(v) => list(v, section)?,
                None => Vec::new(),
            };
            let toolbar = match opt("toolbar")? {
                Some(v) => list(v, |x| {
                    Ok(ToolbarItem {
                        id: string(&x["id"])?,
                        label: string(&x["label"])?,
                        shortcut: opt_string(&x["shortcut"])?,
                        icon: opt_string(&x["icon"])?,
                        active: x["active"].as_bool().ok_or_else(invalid)?,
                        tone: string(&x["tone"])?,
                        group: uint(&x["group"])?.try_into().map_err(|_| invalid())?,
                        op: string(&x["op"])?,
                        input: input(&x["input"])?,
                    })
                })?,
                None => Vec::new(),
            };
            let drawer = match opt("drawer")? {
                Some(d) => Some(Drawer {
                    tab: string(&d["tab"])?,
                    tab_op: string(&d["tab_op"])?,
                    tabs: list(&d["tabs"], choice)?,
                    groups: list(&d["groups"], |g| {
                        Ok(DrawerGroup {
                            id: string(&g["id"])?,
                            title: string(&g["title"])?,
                            action_label: opt_string(&g["action_label"])?,
                            action_op: opt_string(&g["action_op"])?,
                            action_input: input(&g["action_input"])?,
                            controls: list(&g["controls"], control)?,
                        })
                    })?,
                }),
                None => None,
            };
            let inspector = match opt("inspector")? {
                Some(i) => Some(InspectorCard {
                    title: string(&i["title"])?,
                    subtitle: opt_string(&i["subtitle"])?,
                    badge: opt_string(&i["badge"])?,
                    badge_tone: opt_string(&i["badge_tone"])?,
                    sections: match i.get("sections") {
                        None | Some(V::Null) => Vec::new(),
                        Some(v) => list(v, section)?,
                    },
                }),
                None => None,
            };
            return Ok(Response::ExtPanel {
                sections,
                toolbar,
                drawer,
                inspector,
            });
        }
        if h["schema"] == "baku.overlay/1" {
            let bones = match h.get("bones") {
                None | Some(V::Null) => Vec::new(),
                Some(v) => list(v, |b| {
                    Ok(OverlayBone {
                        a: floats(&b["a"])?,
                        b: floats(&b["b"])?,
                        color: match b.get("color") {
                            None | Some(V::Null) => 0x94a3b8,
                            Some(c) => color(c)?,
                        },
                        width: match b.get("width") {
                            None | Some(V::Null) => 1.5,
                            Some(w) => float(w)?,
                        },
                    })
                })?,
            };
            let handles = match h.get("handles") {
                None | Some(V::Null) => Vec::new(),
                Some(v) => list(v, |x| {
                    Ok(OverlayHandle {
                        id: string(&x["id"])?,
                        label: string(&x["label"])?,
                        pos: floats(&x["pos"])?,
                        rot: floats(&x["rot"])?,
                        color: color(&x["color"])?,
                        radius: float(&x["radius"])?,
                        pinned: x["pinned"].as_bool().ok_or_else(invalid)?,
                        selected: x["selected"].as_bool().ok_or_else(invalid)?,
                        gizmo: match text(&x["gizmo"])? {
                            "none" => 0,
                            "translate" => 1,
                            "rotate" => 2,
                            _ => return Err(invalid()),
                        },
                    })
                })?,
            };
            return Ok(Response::ExtOverlay {
                show_joints: h["show_joints"].as_bool().unwrap_or(true),
                studio_floor: h["studio_floor"].as_bool().unwrap_or(false),
                bones,
                handles,
            });
        }
        if h["schema"] == "baku.anim-timeline/1" {
            let tracks = list(&h["tracks"], |x| {
                let key = |k: &V| -> Result<AnimKey> {
                    let author = match &k["author"] {
                        V::Number(_) => uint(&k["author"])?.try_into().map_err(|_| invalid())?,
                        V::String(s) => match s.as_str() {
                            "animator" => 0,
                            "agent" => 1,
                            _ => return Err(invalid()),
                        },
                        _ => return Err(invalid()),
                    };
                    let ease = |e: &V| -> Result<u8> {
                        match e {
                            V::Number(_) => uint(e)?.try_into().map_err(|_| invalid()),
                            V::String(s) => match s.as_str() {
                                "auto" => Ok(0),
                                "linear" => Ok(1),
                                "step" => Ok(2),
                                "ease" => Ok(3),
                                _ => Err(invalid()),
                            },
                            _ => Err(invalid()),
                        }
                    };
                    Ok(AnimKey {
                        frame: int(&k["frame"])?,
                        author,
                        ease_in: ease(&k["ease_in"])?,
                        ease_out: ease(&k["ease_out"])?,
                    })
                };
                Ok(AnimTrack {
                    actor: string(&x["actor"])?,
                    clip: string(&x["clip"])?,
                    length: int(&x["length"])?,
                    fps: float(&x["fps"])?,
                    looping: x["loop"]
                        .as_bool()
                        .or_else(|| x["looping"].as_bool())
                        .ok_or_else(invalid)?,
                    keys: match x.get("keys") {
                        None | Some(V::Null) => Vec::new(),
                        Some(v) => list(v, key)?,
                    },
                    sparkline: match x.get("sparkline") {
                        None | Some(V::Null) => Vec::new(),
                        Some(v) => list(v, float)?,
                    },
                })
            })?;
            return Ok(Response::AnimKeysList {
                active_clip: string(&h["active_clip"])?,
                tracks,
            });
        }
        if h["anim_edit"] == true {
            return Ok(Response::AnimKeysEdit {
                ok: true,
                revision: h["scene_revision"].as_u64().ok_or_else(invalid)?,
                output: BinVal::convert(&h["result"], 1)?,
            });
        }
        if h.get("findings").is_some() {
            return lint(h);
        }
        let revision = h["scene_revision"].as_u64().ok_or_else(invalid)?;
        if let Some(result) = h.get("result") {
            return Ok(Response::ExtInvoke {
                ok: true,
                revision,
                output: BinVal::convert(result, 1)?,
            });
        }
        Ok(Response::SetFrame {
            frame: int(&h["frame"])?,
            revision,
        })
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn preview_accepts_large_frames() {
            let call = Call::Preview {
                session: "s".into(),
                width: 3840,
                height: 2160,
                camera: None,
            };
            assert!(call.valid());
            assert!(
                Call::Preview {
                    session: "s".into(),
                    width: 65_536,
                    height: 65_536,
                    camera: None,
                }
                .valid()
            );
            assert!(
                !Call::Preview {
                    session: "s".into(),
                    width: 3,
                    height: 2160,
                    camera: None,
                }
                .valid()
            );
        }

        #[test]
        fn lint_top_has_no_arbitrary_cap() {
            let call = Call::Lint {
                session: "s".into(),
                include_static: false,
                top: u32::MAX,
                rig: false,
            };
            assert!(call.valid());
        }
    }
}

pub mod bku2 {
    use super::binary::{self, AnimTrack, BinVal, Delta};
    use std::io;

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
    pub const MAX_FRAME_BYTES: usize =
        ba_core::engine_abi::watch::HEADER + ba_core::engine_abi::watch::TOTAL;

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
    pub const ALL_LOCAL_CAPS: u32 =
        CAP_REGION_FD | CAP_POOL_SLOT | CAP_BMOT_CHUNKS | CAP_BSG1_SLABS;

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
        if ok { Ok(()) } else { Err(invalid(msg)) }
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

        pub fn to_bytes(self) -> io::Result<[u8; CHUNK_HEADER_LEN]> {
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
            let frame_kind =
                FrameKind::from_u8(b[0]).ok_or_else(|| invalid("unknown BKU2 frame_kind"))?;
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
            check(
                n <= MAX_COUNT && n <= self.remaining(),
                "BKU2 count out of bounds",
            )?;
            self.items = self
                .items
                .checked_sub(n)
                .ok_or_else(|| invalid("BKU2 aggregate item budget exceeded"))?;
            Ok(n)
        }

        fn vec<T>(
            &mut self,
            mut read_elem: impl FnMut(&mut Self) -> io::Result<T>,
        ) -> io::Result<Vec<T>> {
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
            check(
                self.proto == PROTO_VERSION,
                "unsupported BKU2 proto version",
            )?;
            check(self.schema_hash == SCHEMA_HASH, "BKU2 schema_hash mismatch")?;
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
        Unsubscribe { topic: Topic, subject: String },
        /// `op = 2`
        Cancel { req_id: u64 },
        /// `op = 3`
        Release {
            pool: u32,
            slot: u16,
            generation: u32,
        },
        /// `op = 4`
        Credit { bytes: u64 },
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
        pub fn to_bytes(self) -> [u8; 13] {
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
            check(
                format <= RASTER_FMT_QOI,
                "unsupported CyclesProgressive format",
            )?;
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
        pub fn to_bytes(self) -> [u8; 10] {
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
            self,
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
            let action_op =
                ActionOp::from_u16(op).ok_or_else(|| invalid("unknown BKU2 ActionOp"))?;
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
            check(
                e.bytes.len() <= MAX_FRAME_BYTES,
                "BKU2 frame exceeds max bytes",
            )?;
            Ok(e.bytes)
        }

        /// Decode a complete reassembled frame payload of `kind`.
        pub fn decode_payload(kind: FrameKind, payload: &[u8]) -> io::Result<Self> {
            check(
                payload.len() <= MAX_FRAME_BYTES,
                "BKU2 frame exceeds max bytes",
            )?;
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
                            let topic = Topic::from_u8(d.u8()?)
                                .ok_or_else(|| invalid("unknown BKU2 Topic"))?;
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
                            let topic = Topic::from_u8(d.u8()?)
                                .ok_or_else(|| invalid("unknown BKU2 Topic"))?;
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
                    let idempotency_key = d.option(|d| Ok(d.take(16)?.try_into().unwrap()))?;
                    let op = d.u16()?;
                    let _ =
                        ActionOp::from_u16(op).ok_or_else(|| invalid("unknown BKU2 ActionOp"))?;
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
}
