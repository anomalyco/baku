//! Renderer-independent client. The same typed queries and frames work on
//! the direct session socket and through the local broker's authenticated peer.
pub mod binary;
pub mod bku2;
pub mod live;
pub mod qoi;
use ba_protocol::transport::Stream;
pub use ba_protocol::watch::{Frame, Query, SCHEMA, playback};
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
    let mut stream = broker(root, false)?;
    ba_protocol::write_frame(&mut stream, &query.request(peer.map(str::to_owned)))?;
    Ok(stream)
}

fn broker(root: &Path, control: bool) -> io::Result<Stream> {
    let path = if control {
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
    Ok(stream)
}

/// Read a single playback header and its aligned buffer, skipping heartbeats.
pub fn playback_pack(root: &Path, peer: Option<&str>, query: &Query) -> io::Result<Frame> {
    if !matches!(query, Query::PlaybackPack { .. }) {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let mut stream = connect(root, peer, query)?;
    loop {
        let frame = Frame::read(&mut stream)?;
        if frame.header["idle"] == true {
            continue;
        }
        if frame.header.get("error").is_none() && frame.header["schema"] != playback::SCHEMA {
            return Err(io::ErrorKind::InvalidData.into());
        }
        return Ok(frame);
    }
}

