//! Renderer-independent client. The same typed queries and frames work on
//! the direct session socket and through the local broker's authenticated peer.
use ba_protocol::transport::Stream;
pub use ba_protocol::watch::{Frame, Query, SCHEMA};
use std::{
    io::{self, Write},
    path::Path,
    time::Duration,
};

/// Each call opens one subscription or one request/response exchange.
pub fn connect(root: &Path, peer: Option<&str>, query: &Query) -> io::Result<Stream> {
    if !query.valid() {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    if peer.is_none() && query.session().is_some() {
        return ba_supervisor::session::observe(root, query);
    }
    let path = if query.requires_control() {
        ba_supervisor::farm::control_path(root)
    } else {
        ba_supervisor::farm::watch_path(root)
    };
    let mut stream = ba_protocol::transport::connect(&path)?;
    stream.set_read_timeout(Some(Duration::from_secs(45)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;
    let mut cap = path.into_os_string();
    cap.push(".cap");
    let key = std::fs::read(cap)?;
    if key.len() != 32 {
        return Err(io::ErrorKind::InvalidData.into());
    }
    stream.write_all(&key)?;
    ba_protocol::write_frame(&mut stream, &query.request(peer.map(str::to_owned)))?;
    Ok(stream)
}

/// Read one complete session response, ignoring progress heartbeats.
/// Errors from the host remain structured under `error`.
pub fn call(root: &Path, peer: Option<&str>, query: &Query) -> io::Result<serde_json::Value> {
    single(query, || connect(root, peer, query))
}

/// Bind one local query without changing the session's settings. Project
/// paths are never serialized into a peer query.
pub fn call_local(root: &Path, project: &Path, query: &Query) -> io::Result<serde_json::Value> {
    single(query, || {
        ba_supervisor::session::observe_bound(root, query, Some(project))
    })
}

fn single(
    query: &Query,
    open: impl FnOnce() -> io::Result<Stream>,
) -> io::Result<serde_json::Value> {
    if !query.valid()
        || !matches!(
            query,
            Query::ExtList { .. }
                | Query::ExtPanel { .. }
                | Query::ExtInvoke { .. }
                | Query::SetFrame { .. }
        )
    {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let mut stream = open()?;
    loop {
        let header: serde_json::Value =
            ba_protocol::read_frame_with_limit(&mut stream, ba_protocol::watch::HEADER)?
                .ok_or(io::ErrorKind::UnexpectedEof)?;
        if !Frame::lengths(&header)?.is_empty() {
            return Err(io::ErrorKind::InvalidData.into());
        }
        if header["idle"] != true {
            return Ok(header);
        }
    }
}
