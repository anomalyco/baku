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
use ba_ui_rpc::binary::{self, Call};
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
    Lint(Value),
    Pack(Value, Vec<u8>),
}
#[derive(Clone)]
pub enum Read {
    Watch,
    Preview(Value),
    Lint(Value),
    Pack(playback::Range),
}
pub struct Pending {
    pub read: Read,
    pub reply: mpsc::Sender<Result<Sample, String>>,
    pub gone: Arc<std::sync::atomic::AtomicBool>,
}
pub type Mailbox = Mutex<std::collections::VecDeque<Pending>>;

/// An error frame is legal only between complete frames. Once any part of a
/// header or payload may have reached the reader, a failed write/copy must
/// end with EOF, never bytes from a subsequent frame.
pub(crate) struct Reply<'a> {
    pub socket: &'a Stream,
    pub binary: Option<u32>,
    partial: bool,
}

impl<'a> Reply<'a> {
    pub fn new(socket: &'a Stream) -> Self {
        Self {
            socket,
            binary: None,
            partial: false,
        }
    }

    pub fn frame(
        &mut self,
        header: &Value,
        payload: impl FnOnce(&mut &Stream) -> io::Result<()>,
    ) -> io::Result<()> {
        let prefix = if let Some(id) = self.binary {
            let bytes = ba_protocol::watch::Frame::lengths(header)?
                .into_iter()
                .sum::<usize>();
            let descriptors = header["meshes"].as_array().map_or(0, |m| m.len() * 36);
            Some(binary::from_header(header)?.prefix(id, bytes + descriptors)?)
        } else {
            None
        };
        self.send(|mut socket| {
            if let Some(prefix) = prefix {
                socket.write_all(&prefix)?;
            } else {
                write_frame_with_limit(&mut socket, header, HEADER)?;
            }
            payload(&mut socket)
        })
    }
    pub fn send(&mut self, write: impl FnOnce(&Stream) -> io::Result<()>) -> io::Result<()> {
        self.partial = true;
        write(self.socket)?;
        self.partial = false;
        Ok(())
    }
    pub fn message(&mut self, header: &Value) -> io::Result<()> {
        self.frame(header, |_| Ok(()))
    }
    pub fn fail(&mut self, message: &str) {
        if !self.partial {
            let _ = self.message(&json!({"error":message}));
        }
    }
}

pub fn binary_read(
    s: &mut Reply<'_>,
    shared: &Shared,
    tx: &mpsc::Sender<ActorMsg>,
    call: Call,
    root: &std::path::Path,
) -> io::Result<()> {
    let mut interval = Duration::ZERO;
    let read = match call {
        Call::List {} => {
            return s.message(&ba_supervisor::logical::list(root).map_err(io::Error::other)?);
        }
        Call::Watch { interval_ms, .. } => {
            interval = Duration::from_millis(interval_ms.into());
            Read::Watch
        }
        Call::Snapshot { .. } => Read::Watch,
        Call::Preview {
            width,
            height,
            camera,
            ..
        } => {
            let mut p = json!({"width":width,"height":height,"samples":4});
            if let Some(c) = camera {
                p["camera"] = c.into();
            }
            Read::Preview(p)
        }
        Call::PlaybackPack {
            frame_start,
            frame_end,
            include_skin,
            ..
        } => Read::Pack(playback::Range {
            frame_start,
            frame_end,
            include_skin,
        }),
        Call::Lint {
            include_static,
            top,
            rig,
            ..
        } => Read::Lint(json!({"include_static":include_static,"top":top,"rig":rig})),
        _ => return Err(io::ErrorKind::InvalidInput.into()),
    };
    observe(s, shared, tx, read, interval)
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
        return s.message(&ba_supervisor::logical::list(root).map_err(io::Error::other)?);
    }
    if query.session() != Some(&shared.session_id) {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let (interval, read) = match query {
        Query::Watch {
            interval_ms, once, ..
        } => (
            if once {
                Duration::ZERO
            } else {
                Duration::from_millis(interval_ms)
            },
            Read::Watch,
        ),
        Query::Preview { samples, .. } => {
            (Duration::ZERO, Read::Preview(json!({"samples":samples})))
        }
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
        Query::List {} => return Err(io::ErrorKind::InvalidInput.into()),
    };
    observe(s, shared, tx, read, interval)
}
fn observe(
    s: &mut Reply<'_>,
    shared: &Shared,
    tx: &mpsc::Sender<ActorMsg>,
    read: Read,
    interval: Duration,
) -> io::Result<()> {
    let count = shared.subscriptions.fetch_add(1, Ordering::Relaxed);
    let _slot = Subscription(&shared.subscriptions);
    if count >= 8 {
        return Err(io::Error::other("too many observers"));
    }
    let _ui_sub = (!interval.is_zero()).then(|| crate::server::UiSubscriberGuard::new(shared));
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
                read: read.clone(),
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
                    if let Err(e) = s.message(&json!({"idle":true})) {
                        gone.store(true, Ordering::Release);
                        return Err(e);
                    }
                    heartbeat = Instant::now();
                }
                Err(_) => {}
            }
        };
        match sample {
            Sample::Lint(header) => return s.message(&header),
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
                    let binary = s.binary.is_some();
                    if binary && !header["camera"].is_null() && header.get("cameras").is_none() {
                        header["cameras"] = next.scene["cameras"].clone();
                    }
                    s.frame(&header, |out| {
                        for descriptor in header["meshes"].as_array().unwrap() {
                            if binary {
                                binary::Mesh {
                                    hash: binary::hash(&descriptor["mesh_hash"])?,
                                    len: descriptor["bytes"].as_u64().unwrap() as u32,
                                }
                                .write(out)?;
                            }
                            out.write_all(&next.meshes[descriptor["mesh_hash"].as_str().unwrap()])?;
                        }
                        Ok(())
                    })?;
                    heartbeat = Instant::now();
                }
            }
        }
        if interval.is_zero() {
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
                s.message(&json!({"idle":true}))?;
                heartbeat = Instant::now();
            }
        }
    }
}
