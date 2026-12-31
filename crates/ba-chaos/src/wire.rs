//! Self-contained BKU1 client wire codec and farm watch v2 decoder used by
//! the out-of-process chaos harness.

#![allow(dead_code)]

use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

#[cfg(unix)]
use std::os::unix::net::UnixStream;
#[cfg(windows)]
use uds_windows::UnixStream;

pub type Stream = UnixStream;

pub const MAGIC: [u8; 4] = *b"BKU1";
const HEADER: usize = 4 * 1024 * 1024;
const TOTAL: usize = 128 * 1024 * 1024;
const MAX_FRAME_BYTES: usize = HEADER + TOTAL;
const MAX_COUNT: usize = 65536;
const MAX_ITEMS: usize = 262144;
const MAX_SOCKET_PATH_BYTES: usize = if cfg!(windows) { 107 } else { 100 };

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid baku.bin-rpc/1 frame")
}

fn check(ok: bool) -> io::Result<()> {
    if ok { Ok(()) } else { Err(invalid()) }
}

struct Decoder<'a> {
    input: &'a [u8],
    pos: usize,
    items: usize,
}

impl<'a> Decoder<'a> {
    fn left(&self) -> usize {
        self.input.len() - self.pos
    }

    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        if n > self.left() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected end of baku.bin-rpc/1 frame",
            ));
        }
        let start = self.pos;
        self.pos += n;
        Ok(&self.input[start..self.pos])
    }

    fn get<T: Wire>(&mut self) -> io::Result<T> {
        T::read(self)
    }

    fn count(&mut self) -> io::Result<usize> {
        let n = self.get::<u32>()? as usize;
        check(n <= MAX_COUNT && n <= self.left())?;
        self.items = self.items.checked_sub(n).ok_or_else(invalid)?;
        Ok(n)
    }

    fn bytes(&mut self) -> io::Result<Vec<u8>> {
        let n = self.get::<u32>()? as usize;
        check(n <= self.left())?;
        Ok(self.take(n)?.to_vec())
    }
}

#[derive(Default)]
struct Encoder {
    bytes: Vec<u8>,
    items: usize,
}

impl Encoder {
    fn put(&mut self, value: &impl Wire) -> io::Result<()> {
        value.write(self)?;
        check(self.bytes.len() <= HEADER)
    }

    fn count(&mut self, n: usize) -> io::Result<()> {
        check(n <= MAX_COUNT)?;
        self.items += n;
        check(self.items <= MAX_ITEMS)?;
        self.put(&(n as u32))
    }

    fn blob(&mut self, bytes: &[u8]) -> io::Result<()> {
        check(bytes.len() <= HEADER)?;
        self.put(&(bytes.len() as u32))?;
        self.bytes.extend_from_slice(bytes);
        check(self.bytes.len() <= HEADER)
    }
}

trait Wire: Sized {
    fn read(d: &mut Decoder<'_>) -> io::Result<Self>;
    fn write(&self, e: &mut Encoder) -> io::Result<()>;
}

macro_rules! numbers {
    ($($t:ty),*) => {$(
        impl Wire for $t {
            fn read(d: &mut Decoder<'_>) -> io::Result<Self> {
                let bytes = d.take(std::mem::size_of::<Self>())?;
                let b = bytes.try_into().map_err(|_| invalid())?;
                let v = Self::from_le_bytes(b);
                check((v as f64).is_finite())?;
                Ok(v)
            }
            fn write(&self, e: &mut Encoder) -> io::Result<()> {
                check((*self as f64).is_finite())?;
                e.bytes.extend_from_slice(&self.to_le_bytes());
                Ok(())
            }
        }
    )*};
}
numbers!(u8, u32, i32, u64, i64, f32, f64);

impl Wire for bool {
    fn read(d: &mut Decoder<'_>) -> io::Result<Self> {
        match d.get::<u8>()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(invalid()),
        }
    }
    fn write(&self, e: &mut Encoder) -> io::Result<()> {
        e.put(&u8::from(*self))
    }
}

impl Wire for String {
    fn read(d: &mut Decoder<'_>) -> io::Result<Self> {
        String::from_utf8(d.bytes()?).map_err(|_| invalid())
    }
    fn write(&self, e: &mut Encoder) -> io::Result<()> {
        e.blob(self.as_bytes())
    }
}

impl<T: Wire> Wire for Vec<T> {
    fn read(d: &mut Decoder<'_>) -> io::Result<Self> {
        (0..d.count()?).map(|_| d.get()).collect()
    }
    fn write(&self, e: &mut Encoder) -> io::Result<()> {
        e.count(self.len())?;
        self.iter().try_for_each(|x| e.put(x))
    }
}

impl<T: Wire> Wire for Option<T> {
    fn read(d: &mut Decoder<'_>) -> io::Result<Self> {
        d.get::<bool>()?.then(|| d.get()).transpose()
    }
    fn write(&self, e: &mut Encoder) -> io::Result<()> {
        e.put(&self.is_some())?;
        if let Some(v) = self {
            e.put(v)?;
        }
        Ok(())
    }
}

macro_rules! record {
    ($name:ident { $($field:ident: $ty:ty),+ $(,)? }) => {
        #[derive(Debug, Clone, PartialEq, Default)]
        pub struct $name { $(pub $field: $ty),+ }

        impl Wire for $name {
            fn read(d: &mut Decoder<'_>) -> io::Result<Self> {
                Ok(Self { $($field: d.get()?),+ })
            }
            fn write(&self, e: &mut Encoder) -> io::Result<()> {
                $(e.put(&self.$field)?;)+
                Ok(())
            }
        }
    };
}

fn write_envelope(
    out: &mut Vec<u8>,
    op: u8,
    flags: u8,
    id: u32,
    len: usize,
) -> io::Result<()> {
    check(len <= MAX_FRAME_BYTES)?;
    out.push(op);
    out.push(flags);
    out.push(0);
    out.push(0);
    out.extend_from_slice(&id.to_le_bytes());
    out.extend_from_slice(&(len as u32).to_le_bytes());
    Ok(())
}

#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq)]
pub enum Call {
    FarmWatch {},
    SessionInfo {
        session: String,
        want_digest: bool,
        camera: Option<String>,
    },
    RenderFrame {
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
    RenderSequence {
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
}

impl Call {
    pub fn op(&self) -> u8 {
        match self {
            Self::FarmWatch {} => 0x30,
            Self::SessionInfo { .. } => 0x0f,
            Self::RenderFrame { .. } => 0x10,
            Self::RenderSequence { .. } => 0x1a,
        }
    }

    pub fn session(&self) -> Option<&str> {
        match self {
            Self::FarmWatch {} => None,
            Self::SessionInfo { session, .. }
            | Self::RenderFrame { session, .. }
            | Self::RenderSequence { session, .. } => Some(session),
        }
    }

    pub fn requires_control(&self) -> bool {
        matches!(
            self,
            Self::RenderFrame { .. } | Self::RenderSequence { .. }
        )
    }

    fn valid(&self) -> bool {
        if self
            .session()
            .is_some_and(|s| s.is_empty() || s.contains('\0'))
        {
            return false;
        }
        let ok_opt = |v: &Option<String>| {
            v.as_ref().is_none_or(|s| !s.is_empty() && !s.contains('\0'))
        };
        match self {
            Self::FarmWatch {} => true,
            Self::SessionInfo { camera, .. } => ok_opt(camera),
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
        }
    }

    fn encode(&self, e: &mut Encoder) -> io::Result<()> {
        match self {
            Self::FarmWatch {} => Ok(()),
            Self::SessionInfo {
                session,
                want_digest,
                camera,
            } => {
                e.put(session)?;
                e.put(want_digest)?;
                e.put(camera)
            }
            Self::RenderFrame {
                session,
                frame,
                width,
                height,
                percentage,
                samples,
                engine,
                device,
                file_format,
                film_transparent,
                camera,
                scene,
                passes,
                path,
                use_cache,
            } => {
                e.put(session)?;
                e.put(frame)?;
                e.put(width)?;
                e.put(height)?;
                e.put(percentage)?;
                e.put(samples)?;
                e.put(engine)?;
                e.put(device)?;
                e.put(file_format)?;
                e.put(film_transparent)?;
                e.put(camera)?;
                e.put(scene)?;
                e.put(passes)?;
                e.put(path)?;
                e.put(use_cache)
            }
            Self::RenderSequence {
                session,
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
                film_transparent,
                camera,
                scene,
                passes,
                output_dir,
                use_cache,
            } => {
                e.put(session)?;
                e.put(start)?;
                e.put(end)?;
                e.put(step)?;
                e.put(frames)?;
                e.put(width)?;
                e.put(height)?;
                e.put(percentage)?;
                e.put(samples)?;
                e.put(engine)?;
                e.put(device)?;
                e.put(file_format)?;
                e.put(film_transparent)?;
                e.put(camera)?;
                e.put(scene)?;
                e.put(passes)?;
                e.put(output_dir)?;
                e.put(use_cache)
            }
        }
    }

    pub fn request(&self, id: u32, token: Option<&str>, peer: Option<&str>) -> io::Result<Vec<u8>> {
        check(self.valid() && !(token.is_some() && peer.is_some()))?;
        let mut e = Encoder::default();
        if let Some(s) = token.or(peer) {
            e.blob(s.as_bytes())?;
        }
        self.encode(&mut e)?;
        let flags = u8::from(token.is_some()) | (u8::from(peer.is_some()) << 1);
        let mut bytes = MAGIC.to_vec();
        write_envelope(&mut bytes, self.op(), flags, id, e.bytes.len())?;
        bytes.extend_from_slice(&e.bytes);
        Ok(bytes)
    }
}

record!(RenderedFrame {
    frame: i32,
    path: String,
    cached: bool,
});

#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq)]
pub enum Response {
    FarmWatch {},
    Error {
        code: String,
        message: String,
        fix_hint: String,
    },
    Heartbeat {},
    SessionInfo {
        session_id: String,
        pid: u32,
        producer_generation: u64,
        scene: String,
        filepath: String,
        dirty: bool,
        sequence_digest: Option<String>,
    },
    RenderFrame {
        path: String,
        frame: i32,
        width: u32,
        height: u32,
        file_format: u8,
        bytes: u64,
        producer_generation: u64,
        cached: bool,
    },
    RenderSequence {
        sequence_digest: String,
        producer_generation: u64,
        cached_count: u32,
        rendered_count: u32,
        frames: Vec<RenderedFrame>,
    },
}

impl Response {
    pub fn op(&self) -> u8 {
        match self {
            Self::FarmWatch {} => 0xb0,
            Self::Error { .. } => 0x80,
            Self::Heartbeat {} => 0x81,
            Self::SessionInfo { .. } => 0x8f,
            Self::RenderFrame { .. } => 0x90,
            Self::RenderSequence { .. } => 0x9a,
        }
    }

    fn decode(op: u8, d: &mut Decoder<'_>) -> io::Result<Self> {
        match op {
            0xb0 => Ok(Self::FarmWatch {}),
            0x80 => Ok(Self::Error {
                code: d.get()?,
                message: d.get()?,
                fix_hint: d.get()?,
            }),
            0x81 => Ok(Self::Heartbeat {}),
            0x8f => Ok(Self::SessionInfo {
                session_id: d.get()?,
                pid: d.get()?,
                producer_generation: d.get()?,
                scene: d.get()?,
                filepath: d.get()?,
                dirty: d.get()?,
                sequence_digest: d.get()?,
            }),
            0x90 => Ok(Self::RenderFrame {
                path: d.get()?,
                frame: d.get()?,
                width: d.get()?,
                height: d.get()?,
                file_format: d.get()?,
                bytes: d.get()?,
                producer_generation: d.get()?,
                cached: d.get()?,
            }),
            0x9a => Ok(Self::RenderSequence {
                sequence_digest: d.get()?,
                producer_generation: d.get()?,
                cached_count: d.get()?,
                rendered_count: d.get()?,
                frames: d.get()?,
            }),
            _ => Err(invalid()),
        }
    }

    fn encode(&self, e: &mut Encoder) -> io::Result<()> {
        match self {
            Self::FarmWatch {} | Self::Heartbeat {} => Ok(()),
            Self::Error {
                code,
                message,
                fix_hint,
            } => {
                e.put(code)?;
                e.put(message)?;
                e.put(fix_hint)
            }
            Self::SessionInfo {
                session_id,
                pid,
                producer_generation,
                scene,
                filepath,
                dirty,
                sequence_digest,
            } => {
                e.put(session_id)?;
                e.put(pid)?;
                e.put(producer_generation)?;
                e.put(scene)?;
                e.put(filepath)?;
                e.put(dirty)?;
                e.put(sequence_digest)
            }
            Self::RenderFrame {
                path,
                frame,
                width,
                height,
                file_format,
                bytes,
                producer_generation,
                cached,
            } => {
                e.put(path)?;
                e.put(frame)?;
                e.put(width)?;
                e.put(height)?;
                e.put(file_format)?;
                e.put(bytes)?;
                e.put(producer_generation)?;
                e.put(cached)
            }
            Self::RenderSequence {
                sequence_digest,
                producer_generation,
                cached_count,
                rendered_count,
                frames,
            } => {
                e.put(sequence_digest)?;
                e.put(producer_generation)?;
                e.put(cached_count)?;
                e.put(rendered_count)?;
                e.put(frames)
            }
        }
    }

    fn payloads(&self, n: usize, metadata: usize) -> io::Result<()> {
        match self {
            Self::FarmWatch {} => check((44..=HEADER).contains(&n))?,
            Self::RenderFrame { file_format, .. } => check(n == 0 && *file_format <= 2)?,
            _ => check(n == 0)?,
        }
        check(metadata <= HEADER)
    }

    pub fn prefix(&self, id: u32, remaining: usize) -> io::Result<Vec<u8>> {
        check(remaining <= MAX_FRAME_BYTES)?;
        let mut e = Encoder::default();
        self.encode(&mut e)?;
        self.payloads(remaining, e.bytes.len())?;
        let mut bytes = Vec::with_capacity(12 + e.bytes.len());
        write_envelope(
            &mut bytes,
            self.op(),
            0,
            id,
            e.bytes.len() + remaining,
        )?;
        bytes.extend_from_slice(&e.bytes);
        Ok(bytes)
    }
}

#[derive(Debug, PartialEq)]
pub struct Frame {
    pub response: Response,
    pub buffers: Vec<Vec<u8>>,
}

impl Frame {
    pub fn read(r: &mut impl Read, id: u32) -> io::Result<Self> {
        let mut h = [0u8; 12];
        r.read_exact(&mut h)?;
        check(h[2..4] == [0, 0] && h[1] == 0)?;
        let op = h[0];
        let frame_id = u32::from_le_bytes([h[4], h[5], h[6], h[7]]);
        check(frame_id == id)?;
        let len = u32::from_le_bytes([h[8], h[9], h[10], h[11]]) as usize;
        check(len <= MAX_FRAME_BYTES)?;
        let mut body = vec![0u8; len];
        r.read_exact(&mut body)?;
        let meta_len = len.min(HEADER);
        let mut d = Decoder {
            input: &body[..meta_len],
            pos: 0,
            items: MAX_ITEMS,
        };
        let response = Response::decode(op, &mut d)?;
        let used = d.pos;
        let remaining = len - used;
        response.payloads(remaining, used)?;
        let buffers = if matches!(response, Response::FarmWatch {}) {
            vec![body[used..].to_vec()]
        } else {
            Vec::new()
        };
        Ok(Self { response, buffers })
    }
}

fn valid_session_id(session_id: &str) -> bool {
    if session_id.is_empty() || session_id.len() > 64 {
        return false;
    }
    let mut chars = session_id.chars();
    let first = chars
        .next()
        .is_some_and(|c| c.is_ascii_alphanumeric());
    first
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

fn observe_socket(root: &Path, name: &str) -> io::Result<(Stream, String)> {
    if !valid_session_id(name) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid session id",
        ));
    }
    let path = root.join("sessions").join(format!("{name}.json"));
    let raw = match fs::read_to_string(&path) {
        Ok(raw) => raw,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "session not running",
            ));
        }
        Err(e) => return Err(e),
    };
    let doc: serde_json::Value =
        serde_json::from_str(&raw).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let socket_path = doc
        .get("socket_path")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "session record missing socket_path"))?;
    let token = doc
        .get("token")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "session record missing token"))?;
    let stream = Stream::connect(socket_path)?;
    stream.set_read_timeout(Some(Duration::from_secs(35)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;
    Ok((stream, token.to_owned()))
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn broker_path(root: &Path, kind: &str) -> PathBuf {
    let plain = root.join("farm").join(format!("{kind}.sock"));
    if plain.as_os_str().as_encoded_bytes().len() <= MAX_SOCKET_PATH_BYTES {
        return plain;
    }
    let mut key = Vec::new();
    key.extend_from_slice(root.as_os_str().as_encoded_bytes());
    key.push(0);
    key.extend_from_slice(kind.as_bytes());
    root.join("s")
        .join(format!("f{:016x}.sock", fnv1a64(&key)))
}

pub fn connect(
    root: &Path,
    peer: Option<&str>,
    id: u32,
    call: &Call,
) -> io::Result<Stream> {
    if peer.is_none()
        && let Some(name) = call.session()
    {
        let (mut stream, token) = observe_socket(root, name)?;
        stream.write_all(&call.request(id, Some(&token), None)?)?;
        return Ok(stream);
    }
    let kind = if call.requires_control() {
        "control"
    } else {
        "watch"
    };
    let path = broker_path(root, kind);
    let mut stream = Stream::connect(&path)?;
    stream.set_read_timeout(Some(Duration::from_secs(45)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;
    let mut cap = path.into_os_string();
    cap.push(".cap");
    let key = fs::read(cap)?;
    if key.len() != 32 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid farm socket capability",
        ));
    }
    stream.write_all(&key)?;
    stream.write_all(&call.request(id, None, peer)?)?;
    Ok(stream)
}

pub mod farm {
    use super::{Decoder, Encoder, HEADER, MAX_ITEMS, Wire, check};
    use std::io;

    pub const VERSION: u32 = 2;
    pub const SECTION_NODES: u8 = 1;
    pub const SECTION_LINKS: u8 = 2;
    pub const SECTION_JOBS: u8 = 4;
    pub const ALL_SECTIONS: u8 = SECTION_NODES | SECTION_LINKS | SECTION_JOBS;
    pub const NO_NODE: u8 = u8::MAX;
    pub const MAX_NODES: usize = 255;
    pub const UNKNOWN_HEADROOM: u64 = u64::MAX;

    record!(Node {
        id: String,
        label: String,
        role: String,
        cycles: String,
        state: String,
        path: String,
        congestion: String,
        active_job_session: String,
        provider: String,
        preset: String,
        last_error: String,
        leased_frames: Vec<i32>,
        verified_frames: u32,
        frame_ms_ema: u64,
        rtt_us: u64,
        rtt_baseline_us: u64,
        tx_bps: u64,
        rx_bps: u64,
        peer_tx_bps: u64,
        peer_rx_bps: u64,
        cache_used_bytes: u64,
        cache_budget_bytes: u64,
        cache_hit_bytes: u64,
        warm_remaining_s: u64,
        rate_micro_hr: u64,
        relay_peer_id: String,
        health_status: String,
        outbox_frames: u32,
        grace_remaining_s: u64
    });

    record!(Link {
        from: u8,
        to: u8,
        kind: String,
        path: String,
        bytes_per_sec: u64,
        bytes_transferred: u64,
        bytes_total: u64,
        rtt_us: u64,
        congested: bool,
        active: bool
    });

    record!(Calibration {
        owner: u8,
        mae_milli: u32,
        max: u8,
        ok: bool
    });

    record!(Frame {
        number: i32,
        state: u8,
        owner: u8,
        ms: u32
    });

    record!(Job {
        session: String,
        scene_label: String,
        stage: String,
        verified: u32,
        total: u32,
        in_flight: u32,
        retries: u32,
        eta_s: u64,
        elapsed_s: u64,
        home_bytes_sent: u64,
        peer_bytes_transferred: u64,
        p2p_saved_bytes: u64,
        cache_hit_bytes: u64,
        fluid_sample_bytes: u64,
        output_bytes: u64,
        relay_bytes: u64,
        calibration: Vec<Calibration>,
        frames: Vec<Frame>
    });

    #[derive(Debug, Clone, PartialEq, Default)]
    pub struct Snapshot {
        pub active_pods: u32,
        pub hourly_micro: u64,
        pub spent_micro: u64,
        pub headroom_micro: Option<u64>,
        pub nodes: Vec<Node>,
        pub links: Vec<Link>,
        pub jobs: Vec<Job>,
    }

    #[derive(Debug, Clone, PartialEq, Default)]
    pub struct Update {
        pub sequence: u64,
        pub active_pods: u32,
        pub hourly_micro: u64,
        pub spent_micro: u64,
        pub headroom_micro: Option<u64>,
        pub nodes: Option<Vec<Node>>,
        pub links: Option<Vec<Link>>,
        pub jobs: Option<Vec<Job>>,
    }

    fn hash_hex(s: &str) -> bool {
        s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    }

    fn validate_node(node: &Node) -> io::Result<()> {
        check(hash_hex(&node.id))?;
        check(node.relay_peer_id.is_empty() || hash_hex(&node.relay_peer_id))?;
        check(matches!(
            node.health_status.as_str(),
            "healthy" | "unhealthy" | "terminated" | "unknown"
        ))
    }

    fn validate_owner(owner: u8, nodes: Option<&[Node]>) -> io::Result<()> {
        if owner != NO_NODE
            && let Some(nodes) = nodes
        {
            check((owner as usize) < nodes.len())?;
        }
        Ok(())
    }

    fn validate_links(nodes: Option<&[Node]>, links: &[Link]) -> io::Result<()> {
        for edge in links {
            check(edge.from != NO_NODE && edge.to != NO_NODE)?;
            if let Some(nodes) = nodes {
                check((edge.from as usize) < nodes.len() && (edge.to as usize) < nodes.len())?;
            }
        }
        Ok(())
    }

    fn validate_jobs(nodes: Option<&[Node]>, jobs: &[Job]) -> io::Result<()> {
        for job in jobs {
            check(job.frames.iter().all(|frame| frame.state <= 3))?;
            for calibration in &job.calibration {
                validate_owner(calibration.owner, nodes)?;
            }
            for frame in &job.frames {
                validate_owner(frame.owner, nodes)?;
            }
        }
        Ok(())
    }

    impl Update {
        fn mask(&self) -> u8 {
            (u8::from(self.nodes.is_some()) * SECTION_NODES)
                | (u8::from(self.links.is_some()) * SECTION_LINKS)
                | (u8::from(self.jobs.is_some()) * SECTION_JOBS)
        }

        fn validate(&self) -> io::Result<()> {
            check(self.headroom_micro != Some(UNKNOWN_HEADROOM))?;
            let nodes = self.nodes.as_deref();
            if let Some(nodes) = nodes {
                check(nodes.len() <= MAX_NODES)?;
                for node in nodes {
                    validate_node(node)?;
                }
            }
            validate_links(nodes, self.links.as_deref().unwrap_or_default())?;
            validate_jobs(nodes, self.jobs.as_deref().unwrap_or_default())
        }

        pub fn decode(bytes: &[u8]) -> io::Result<Self> {
            check(bytes.len() <= HEADER)?;
            let mut d = Decoder {
                input: bytes,
                pos: 0,
                items: MAX_ITEMS,
            };
            let version: u32 = d.get()?;
            check(version == VERSION)?;
            let sequence: u64 = d.get()?;
            let mask: u32 = d.get()?;
            check(mask <= u32::from(ALL_SECTIONS))?;
            let active_pods: u32 = d.get()?;
            let hourly_micro: u64 = d.get()?;
            let spent_micro: u64 = d.get()?;
            let headroom_micro = match d.get::<u64>()? {
                UNKNOWN_HEADROOM => None,
                value => Some(value),
            };
            let nodes = if mask & u32::from(SECTION_NODES) != 0 {
                Some(d.get::<Vec<Node>>()?)
            } else {
                None
            };
            let links = if mask & u32::from(SECTION_LINKS) != 0 {
                Some(d.get::<Vec<Link>>()?)
            } else {
                None
            };
            let jobs = if mask & u32::from(SECTION_JOBS) != 0 {
                Some(d.get::<Vec<Job>>()?)
            } else {
                None
            };
            check(d.left() == 0)?;
            let update = Self {
                sequence,
                active_pods,
                hourly_micro,
                spent_micro,
                headroom_micro,
                nodes,
                links,
                jobs,
            };
            update.validate()?;
            Ok(update)
        }
    }

    #[derive(Debug, Clone, PartialEq, Default)]
    pub struct Watch {
        snapshot: Snapshot,
        sequence: Option<u64>,
    }

    impl Watch {
        pub fn new() -> Self {
            Self::default()
        }

        pub fn snapshot(&self) -> &Snapshot {
            &self.snapshot
        }

        pub fn into_snapshot(self) -> Snapshot {
            self.snapshot
        }

        pub fn sequence(&self) -> Option<u64> {
            self.sequence
        }

        pub fn apply(&mut self, bytes: &[u8]) -> io::Result<&Snapshot> {
            let update = Update::decode(bytes)?;
            let sequence = update.sequence;
            match self.sequence {
                None => check(sequence == 0 && update.mask() == ALL_SECTIONS)?,
                Some(last) => check(last.checked_add(1) == Some(sequence))?,
            }
            let nodes = update.nodes.as_deref().unwrap_or(&self.snapshot.nodes);
            if update.nodes.is_some() != update.links.is_some() {
                validate_links(
                    Some(nodes),
                    update.links.as_deref().unwrap_or(&self.snapshot.links),
                )?;
            }
            if update.nodes.is_some() != update.jobs.is_some() {
                validate_jobs(
                    Some(nodes),
                    update.jobs.as_deref().unwrap_or(&self.snapshot.jobs),
                )?;
            }
            self.snapshot.active_pods = update.active_pods;
            self.snapshot.hourly_micro = update.hourly_micro;
            self.snapshot.spent_micro = update.spent_micro;
            self.snapshot.headroom_micro = update.headroom_micro;
            if let Some(nodes) = update.nodes {
                self.snapshot.nodes = nodes;
            }
            if let Some(links) = update.links {
                self.snapshot.links = links;
            }
            if let Some(jobs) = update.jobs {
                self.snapshot.jobs = jobs;
            }
            self.sequence = Some(sequence);
            Ok(&self.snapshot)
        }
    }
}
