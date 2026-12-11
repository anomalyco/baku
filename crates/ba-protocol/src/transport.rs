//! Local client <-> daemon transport.
//!
//! Everything that opens a daemon connection goes through [`connect`], [`bind`] and the
//! [`Stream`] / [`Listener`] types, so the transport can change per platform without touching
//! callers. The endpoint is always a filesystem path (the session's socket path):
//!
//! - Unix (Linux, macOS, BSD): a Unix-domain stream socket at that path.
//! - Other platforms (Windows): loopback TCP. The daemon binds `127.0.0.1:0` and writes
//!   `tcp 127.0.0.1:<port>` into the endpoint file; clients read the file and connect. The daemon's
//!   auth token (`BAKU_TOKEN`) is what keeps other local users out, so set one there.
//!   A named-pipe backend can replace this module's `imp` without changing any caller.

use std::io;
use std::path::Path;

pub use imp::{Listener, Stream, bind, connect, pair};

/// Short name of the transport in use, for diagnostics (`unix` or `tcp-loopback`).
pub const KIND: &str = imp::KIND;

/// True when something accepts connections at `endpoint` right now.
pub fn probe(endpoint: &Path) -> bool {
    connect(endpoint).is_ok()
}

/// Remove a stale endpoint (socket or endpoint file). Missing files are fine.
pub fn remove_endpoint(endpoint: &Path) -> io::Result<()> {
    match std::fs::remove_file(endpoint) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

#[cfg(unix)]
mod imp {
    use std::io;
    use std::path::Path;

    pub const KIND: &str = "unix";

    pub type Stream = std::os::unix::net::UnixStream;
    pub type Listener = std::os::unix::net::UnixListener;

    pub fn connect(endpoint: &Path) -> io::Result<Stream> {
        Stream::connect(endpoint)
    }

    pub fn bind(endpoint: &Path) -> io::Result<Listener> {
        Listener::bind(endpoint)
    }

    /// A connected pair of in-process streams (tests, benchmarks).
    pub fn pair() -> io::Result<(Stream, Stream)> {
        Stream::pair()
    }
}

#[cfg(not(unix))]
mod imp {
    use std::io::{self, Write};
    use std::net::{SocketAddr, TcpListener, TcpStream};
    use std::path::Path;

    pub const KIND: &str = "tcp-loopback";

    pub type Stream = TcpStream;
    pub type Listener = TcpListener;

    fn read_endpoint(endpoint: &Path) -> io::Result<SocketAddr> {
        let text = std::fs::read_to_string(endpoint)?;
        let addr = text
            .trim()
            .strip_prefix("tcp ")
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "not a tcp endpoint file"))?;
        let addr: SocketAddr = addr
            .parse()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        if !addr.ip().is_loopback() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "endpoint file names a non-loopback address",
            ));
        }
        Ok(addr)
    }

    pub fn connect(endpoint: &Path) -> io::Result<Stream> {
        TcpStream::connect(read_endpoint(endpoint)?)
    }

    pub fn bind(endpoint: &Path) -> io::Result<Listener> {
        if endpoint.exists() {
            return Err(io::Error::new(
                io::ErrorKind::AddrInUse,
                "endpoint file already exists",
            ));
        }
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let addr = listener.local_addr()?;
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(endpoint)?;
        writeln!(file, "tcp {addr}")?;
        Ok(listener)
    }

    pub fn pair() -> io::Result<(Stream, Stream)> {
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let client = TcpStream::connect(listener.local_addr()?)?;
        let (server, _) = listener.accept()?;
        Ok((client, server))
    }
}
