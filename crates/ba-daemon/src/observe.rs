//! Observers use their own low-priority mailbox. No socket, sleep, diff,
//! serialization or backpressure on the Blender thread. Idle observers don't
//! claim a session or prevent it parking.
use crate::server::{ActorMsg, Shared, peer_closed};
use ba_commands::handlers::watch::{Cursor, Snapshot};
use ba_protocol::{
    transport::Stream,
    watch::{HEADER, Query, playback},
    write_frame_with_limit,
};
use serde_json::{Value, json};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Subscription<'a>(&'a AtomicUsize);
impl Drop for Subscription<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}
use std::{
    io::{self, Write},
    sync::{Arc, Mutex, mpsc},
    time::{Duration, Instant},
};

pub enum Sample {
    Scene(Arc<Snapshot>, u64),
    Png(Vec<u8>),
    Pack(Value, Vec<u8>),
}
#[derive(Clone, Copy)]
pub enum Read {
    Watch,
    Preview(u8),
    Pack(playback::Range),
}
pub struct Pending {
    pub read: Read,
    pub reply: mpsc::Sender<Result<Sample, String>>,
    pub gone: Arc<std::sync::atomic::AtomicBool>,
}
pub type Mailbox = Mutex<std::collections::VecDeque<Pending>>;

/// Error JSON is legal only between complete frames. Once any part of a
/// header or payload may have reached the reader, a failed write/copy must
/// end with EOF, never bytes from a subsequent frame.
pub(crate) struct Reply<'a> {
    pub socket: &'a Stream,
    partial: bool,
}

impl<'a> Reply<'a> {
    pub fn new(socket: &'a Stream) -> Self {
        Self {
            socket,
            partial: false,
        }
    }

    pub fn frame(
        &mut self,
        header: &Value,
        payload: impl FnOnce(&mut &Stream) -> io::Result<()>,
    ) -> io::Result<()> {
        self.partial = true;
        write_frame_with_limit(&mut self.socket, header, HEADER)?;
        payload(&mut self.socket)?;
        self.partial = false;
        Ok(())
    }
    pub fn json(&mut self, header: &Value) -> io::Result<()> {
        self.frame(header, |_| Ok(()))
    }
    pub fn fail(&mut self, message: &str) {
        if !self.partial {
            let _ = self.json(&json!({"error":message}));
        }
    }
}

pub fn serve(
    s: &mut Reply<'_>,
    shared: &Shared,
    tx: &mpsc::Sender<ActorMsg>,
    req: ba_protocol::Request,
    root: &std::path::Path,
) -> io::Result<()> {
    let (_, query) = Query::parse(req, Some(&shared.session_id))?;
    if matches!(query, Query::List {}) {
        return s.json(&ba_supervisor::logical::list(root).map_err(io::Error::other)?);
    }
    if query.session() != Some(&shared.session_id) {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let (interval, read) = match query {
        Query::Watch { interval_ms, .. } => (Duration::from_millis(interval_ms), Read::Watch),
        Query::Preview { samples, .. } => (Duration::ZERO, Read::Preview(samples)),
        Query::PlaybackPack {
            frame_start,
            frame_end,
            include_skin,
            ..
        } => (
            Duration::ZERO,
            Read::Pack(playback::Range {
                frame_start,
                frame_end,
                include_skin,
            }),
        ),
        _ => return Err(io::ErrorKind::InvalidInput.into()),
    };
    let count = shared.subscriptions.fetch_add(1, Ordering::Relaxed);
    let _slot = Subscription(&shared.subscriptions);
    if count >= 8 {
        return Err(io::Error::other("too many observers"));
    }
    let mut cursor = Cursor::default();
    let mut heartbeat = Instant::now();
    let mut seen = 0;
    loop {
        if shared.stopping() || shared.parking() || peer_closed(s.socket) {
            return Ok(());
        }
        let (reply, rx) = mpsc::channel();
        let gone = Arc::new(std::sync::atomic::AtomicBool::new(false));
        {
            let mut q = shared.observers.lock().unwrap();
            if q.len() >= 8 {
                return Err(io::Error::other("too many observers"));
            }
            q.push_back(Pending {
                read,
                reply,
                gone: gone.clone(),
            });
        }
        tx.send(ActorMsg::Wake)
            .map_err(|_| io::ErrorKind::BrokenPipe)?;
        let sample = loop {
            match rx.recv_timeout(Duration::from_millis(100)) {
                Ok(result) => break result.map_err(io::Error::other)?,
                Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(()),
                Err(_) if shared.stopping() || peer_closed(s.socket) => {
                    gone.store(true, std::sync::atomic::Ordering::Release);
                    return Ok(());
                }
                Err(_) if heartbeat.elapsed() >= Duration::from_secs(1) => {
                    // Long scripts and cold GPU admission do not imply a dead actor.
                    if let Err(e) = s.json(&json!({"idle":true})) {
                        gone.store(true, Ordering::Release);
                        return Err(e);
                    }
                    heartbeat = Instant::now();
                }
                Err(_) => {}
            }
        };
        match sample {
            Sample::Pack(header, bytes) => return s.frame(&header, |out| out.write_all(&bytes)),
            Sample::Png(png) => {
                return s.frame(&json!({"png_bytes":png.len()}), |out| out.write_all(&png));
            }
            Sample::Scene(next, revision) => {
                let delta = cursor
                    .advance_after(next.clone(), revision != seen)
                    .map_err(io::Error::other)?;
                seen = revision;
                if let Some(mut header) = delta {
                    header["scene_revision"] = revision.into();
                    s.frame(&header, |out| {
                        for descriptor in header["meshes"].as_array().unwrap() {
                            out.write_all(&next.meshes[descriptor["mesh_hash"].as_str().unwrap()])?;
                        }
                        Ok(())
                    })?;
                    heartbeat = Instant::now();
                }
            }
        }
        if !query.continuous() {
            return Ok(());
        }
        let deadline = Instant::now() + interval;
        while Instant::now() < deadline {
            let wait = deadline
                .saturating_duration_since(Instant::now())
                .min(Duration::from_millis(200));
            let (current, _) = shared
                .changed
                .wait_timeout_while(shared.scene_revision.lock().unwrap(), wait, |r| *r == seen)
                .unwrap();
            if *current != seen {
                break;
            }
            drop(current);
            if shared.stopping() || peer_closed(s.socket) {
                return Ok(());
            }
            if heartbeat.elapsed() >= Duration::from_secs(1) {
                s.json(&json!({"idle":true}))?;
                heartbeat = Instant::now();
            }
        }
    }
}
