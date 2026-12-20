//! BKU1 keeps its own direct-session authentication and one-call framing.
//! Private BCO1: magic, op:u8, session_len:u8, session UTF-8, 64-byte
//! token, OK byte. Writers exchange bounded length-prefixed JSON records.
//! Watch sends an initial BKU1 snapshot, then (Change, BKU1 delta) pairs.
//! Pin sends revision:u64, then receives BSG1 descriptor, lease ticket and
//! a platform capability. Integers and u32 record lengths are little endian.
use crate::{
    CommitRequest, ConflictError,
    session::Receipt,
    transport::{self, Stream},
};
use ba_scene_graph::{
    H, Id,
    lease::{Alignment, LeaseDescriptor, ReadLease},
    wire,
};
use ba_ui_rpc::binary::{Call, Frame, Response};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{
    io::{self, BufReader, Read, Write},
    path::PathBuf,
};

pub(crate) const WRITE: u8 = 1;
pub(crate) const PIN: u8 = 2;
pub(crate) const WATCH: u8 = 3;
const LIMIT: usize = 4 << 20;

pub(crate) fn invalid(e: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, e.to_string())
}

pub(crate) fn read_array<const N: usize>(s: &mut impl Read) -> io::Result<[u8; N]> {
    let mut buf = [0; N];
    s.read_exact(&mut buf)?;
    Ok(buf)
}

pub(crate) fn send(s: &mut Stream, bytes: &[u8]) -> io::Result<()> {
    let len = u32::try_from(bytes.len()).map_err(invalid)?;
    s.write_all(&len.to_le_bytes())?;
    s.write_all(bytes)
}

fn recv(s: &mut impl Read, max: usize) -> io::Result<Vec<u8>> {
    let n = u32::from_le_bytes(read_array(s)?) as usize;
    if n > max {
        return Err(invalid("oversize record"));
    }
    let mut buf = vec![0; n];
    s.read_exact(&mut buf)?;
    Ok(buf)
}

// Coalesce length and body. Separate writes wake a synchronous pipe
// reader before the payload is available and amplify scheduling latency.
pub(crate) fn json_record(value: &impl Serialize) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(512);
    bytes.resize(4, 0);
    serde_json::to_writer(&mut bytes, value)?;
    let len = bytes.len() - 4;
    if len > LIMIT {
        return Err(invalid("oversize JSON record"));
    }
    bytes[..4].copy_from_slice(&(len as u32).to_le_bytes());
    Ok(bytes)
}
pub(crate) fn write_json(s: &mut Stream, value: &impl Serialize) -> io::Result<()> {
    s.write_all(&json_record(value)?)
}
pub(crate) fn read_json<T: DeserializeOwned>(s: &mut impl Read) -> io::Result<T> {
    Ok(serde_json::from_slice(&recv(s, LIMIT)?)?)
}

/// Bearer credential. Pass only over a private channel (e.g. worker stdin).
#[derive(Clone, Serialize, Deserialize)]
pub struct Client {
    pub endpoint: PathBuf,
    pub session: String,
    pub token: String,
}

impl Client {
    fn connect(&self, op: u8) -> io::Result<Stream> {
        if self.token.len() != 64 || self.session.len() > 255 {
            return Err(invalid("credential length"));
        }
        let mut stream = transport::connect(&self.endpoint)?;
        stream.write_all(b"BCO1")?;
        stream.write_all(&[op, self.session.len() as u8])?;
        stream.write_all(self.session.as_bytes())?;
        stream.write_all(self.token.as_bytes())?;
        if read_array::<1>(&mut stream)? != [1] {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        Ok(stream)
    }
    pub fn writer(&self) -> io::Result<Writer> {
        self.connect(WRITE).map(|s| Writer(Some(s)))
    }
    pub fn watch(&self) -> io::Result<(Frame, Watcher)> {
        let mut s = BufReader::new(self.connect(WATCH)?);
        let frame = Frame::read(&mut s, 0)?;
        Ok((frame, Watcher(s)))
    }
    /// A standard one-shot BKU1 call, including its original response ID.
    pub fn call(&self, id: u32, call: &Call) -> io::Result<Frame> {
        let mut stream = transport::connect(&self.endpoint)?;
        stream.write_all(&call.request(id, Some(&self.token), None)?)?;
        Frame::read(&mut stream, id)
    }

    /// The mapping and its release channel have the same lifetime.
    ///
    /// # Safety
    /// Use only credentials and a private endpoint from a trusted publisher.
    /// On platforms without seals, that publisher must retire all writers
    /// before transferring the read-only capability.
    pub unsafe fn pin(&self, revision: u64) -> io::Result<Pinned> {
        let mut stream = self.connect(PIN)?;
        stream.write_all(&revision.to_le_bytes())?;
        let descriptor = recv(&mut stream, wire::HEADER + wire::ENTRY * wire::MAX_ENTRIES)?;
        if descriptor.is_empty() {
            return Err(io::ErrorKind::NotFound.into());
        }
        let ticket = LeaseDescriptor::decode(&recv(&mut stream, 52 + 56 * wire::MAX_ENTRIES)?)
            .map_err(invalid)?;
        if ticket.revision != revision {
            return Err(invalid("wrong lease revision"));
        }
        // SAFETY: caller vouches for the private publisher, not a peer-supplied path.
        let region = unsafe { transport::recv_region(&mut stream) }?;
        let view =
            ReadLease::map(&region, &ticket, &descriptor, Alignment::Cpu).map_err(invalid)?;
        Ok(Pinned {
            view,
            region,
            descriptor,
            #[cfg(windows)]
            len: ticket
                .entries
                .iter()
                .map(|e| e.allocation_len as usize)
                .sum(),
            _channel: stream,
        })
    }
}

pub struct Pinned {
    view: ReadLease,
    region: ba_scene_graph::lease::Region,
    descriptor: Vec<u8>,
    #[cfg(windows)]
    len: usize,
    _channel: Stream,
}
impl Pinned {
    /// Invoke the opt-in standalone worker with a fixed descriptor and CPU
    /// arena. The host supplies the executable, device and staged output
    /// arguments. The worker still checks every digest and feature itself.
    pub fn run_cycles(
        &self,
        mut worker: std::process::Command,
    ) -> io::Result<std::process::Output> {
        let mut descriptor = tempfile::NamedTempFile::new()?;
        descriptor.write_all(&self.descriptor)?;
        worker.arg("--scene").arg(descriptor.path()).arg("--arena");
        #[cfg(unix)]
        {
            use std::os::fd::AsFd;
            // The worker accepts a regular-file fd on Unix. Only this
            // read-only/sealed arena is inherited, never the control socket.
            worker
                .arg("fd:0")
                .stdin(self.region.as_fd().try_clone_to_owned()?);
        }
        #[cfg(windows)]
        let _arena = {
            // The current Windows C++ entry point accepts file paths only.
            let mut arena = tempfile::NamedTempFile::new()?;
            arena.write_all(&self.region.map(self.len)?)?;
            worker.arg(arena.path());
            arena
        };
        worker.output()
    }
}
impl std::ops::Deref for Pinned {
    type Target = ReadLease;
    fn deref(&self) -> &ReadLease {
        &self.view
    }
}

pub struct Writer(Option<Stream>);
impl Writer {
    /// An I/O failure leaves publication unknown. Invalidate the stream
    /// rather than consuming the wrong receipt or replaying a mutation.
    pub fn commit(
        &mut self,
        request: &CommitRequest,
    ) -> io::Result<Result<Receipt, ConflictError>> {
        let mut stream = self.0.take().ok_or(io::ErrorKind::NotConnected)?;
        write_json(&mut stream, request)?;
        let receipt = read_json(&mut stream)?;
        self.0 = Some(stream);
        Ok(receipt)
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Change {
    pub revision: u64,
    pub parent_revision: u64,
    pub root: H,
    pub actor_id: String,
    pub added_entities: Vec<Id>,
    pub modified_entities: Vec<Id>,
    pub removed_entities: Vec<Id>,
}
pub struct Watcher(BufReader<Stream>);
impl Watcher {
    pub fn next_delta(&mut self) -> io::Result<(Change, Frame)> {
        loop {
            let Some(change) = read_json::<Option<Change>>(&mut self.0)? else {
                continue;
            };
            let frame = Frame::read(&mut self.0, 0)?;
            if !matches!(&frame.response,Response::Scene{delta} if delta.revision==change.revision)
            {
                return Err(invalid("delta revision mismatch"));
            }
            return Ok((change, frame));
        }
    }
}

/// Live BKU1 response stream. The session token is only sent in the opener.
pub struct LiveStream {
    stream: BufReader<Stream>,
    id: u32,
}
impl LiveStream {
    pub fn recv(&mut self) -> io::Result<ba_ui_rpc::live::Event> {
        loop {
            let event = self.recv_raw()?;
            if event != ba_ui_rpc::live::Event::Heartbeat {
                return Ok(event);
            }
        }
    }
    pub fn recv_raw(&mut self) -> io::Result<ba_ui_rpc::live::Event> {
        let reply = ba_ui_rpc::live::Reply::read(&mut self.stream)?;
        if reply.id != self.id {
            return Err(invalid("wrong live response id"));
        }
        Ok(reply.event)
    }
}
impl Client {
    pub fn uri(&self) -> String {
        let scheme = if cfg!(windows) { "pipe" } else { "unix" };
        format!("{scheme}://{}", self.endpoint.display())
    }

    pub fn live(&self, id: u32, call: ba_ui_rpc::live::Call) -> io::Result<LiveStream> {
        let request = ba_ui_rpc::live::Request {
            id,
            call,
            session: self.session.clone(),
            token: Some(self.token.clone()),
        };
        let mut stream = transport::connect(&self.endpoint)?;
        stream.write_all(&request.encode()?)?;
        Ok(LiveStream {
            stream: BufReader::new(stream),
            id,
        })
    }
}
