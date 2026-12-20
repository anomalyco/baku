//! `ba-ui-bridge --peer <paired name or key> farm-watch|list-sessions`
//! stdout is a stream of unmodified BKU1 replies (request ID 1). The local
//! broker owns the Ed25519 key and reuses its authenticated iroh route. A
//! Blood client can also send the same request directly to watch.sock with
//! flags=2 and a length-prefixed destination, after the owner capability.
use ba_ui_rpc::binary::{self, Call, Frame, Response};
use std::io::{self, BufReader, Write};

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let usage = || io::Error::other("usage: ba-ui-bridge --peer NAME farm-watch|list-sessions");
    let [flag, peer, operation] = args.as_slice() else {
        return Err(usage());
    };
    if flag != "--peer" || peer.is_empty() {
        return Err(usage());
    }
    let call = match operation.as_str() {
        "farm-watch" => Call::FarmWatch {},
        "list-sessions" => Call::List {},
        _ => return Err(usage()),
    };
    let root = ba_supervisor::resolve_runtime_root(None);
    let mut source = BufReader::new(binary::connect(&root, Some(peer), 1, &call)?);
    let mut out = io::stdout().lock();
    let mut watch = binary::farm::Watch::default();
    loop {
        let frame = Frame::read(&mut source, 1)?;
        if !call.accepts(frame.response.op()) {
            return Err(io::ErrorKind::InvalidData.into());
        }
        if matches!(frame.response, Response::FarmWatch {}) {
            watch.apply(&frame.buffers[0])?;
        }
        frame.write(&mut out, 1)?;
        out.flush()?;
        if !matches!(
            frame.response,
            Response::FarmWatch {} | Response::Heartbeat {}
        ) {
            return Ok(());
        }
    }
}
