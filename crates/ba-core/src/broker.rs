//! Local session broker. Every stream has its own cursor or lease and
//! blocking writer: a slow client never owns a session or publisher lock.
use crate::{
    ipc::*,
    session::{CommitRequest, Session},
    transport::{self, Stream},
};
use ba_scene_graph::{Snapshot, lease::Alignment};
use ba_ui_rpc::binary::{self, Call, Response};
use ba_ui_rpc::live;
use std::{
    collections::HashMap,
    io::{self, Read, Write},
    path::PathBuf,
    sync::{
        Arc, Weak,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
};
use subtle::ConstantTimeEq;

struct Entry {
    session: Arc<Session>,
    control: String,
    agent: String,
    watch: String,
    render: String,
}
type Registry = HashMap<String, Entry>;

fn token() -> io::Result<String> {
    let mut bytes = [0; 32];
    getrandom::fill(&mut bytes).map_err(invalid)?;
    Ok(blake3::Hash::from_bytes(bytes).to_hex().to_string())
}

impl Entry {
    fn role(&self, key: &str, op: u8) -> io::Result<crate::ActorRole> {
        if bool::from(self.agent.as_bytes().ct_eq(key.as_bytes())) {
            return Ok(crate::ActorRole::Agent);
        }
        self.authorize(key, op)?;
        Ok(crate::ActorRole::Ui)
    }

    fn authorize(&self, key: &str, op: u8) -> io::Result<&Session> {
        let write = self.control.as_bytes().ct_eq(key.as_bytes())
            | self.agent.as_bytes().ct_eq(key.as_bytes());
        let read = self.watch.as_bytes().ct_eq(key.as_bytes());
        let render = self.render.as_bytes().ct_eq(key.as_bytes());
        if bool::from(write)
            || (op == WATCH && bool::from(read))
            || (op == PIN && bool::from(render))
        {
            Ok(&self.session)
        } else {
            Err(io::ErrorKind::PermissionDenied.into())
        }
    }
}

// Only unauthenticated handshakes have a concurrency budget and deadline.
// A slow or silent opener cannot consume an unbounded number of threads.
// Authenticated clients (including arbitrarily long pins) have no such cap.
struct Admission {
    _slot: Arc<()>,
    _finished: std::sync::mpsc::Sender<()>,
}

impl Admission {
    fn begin(handle: &Arc<Stream>, pending: &mut Vec<Weak<()>>) -> io::Result<Self> {
        pending.retain(|slot| slot.strong_count() != 0);
        if pending.len() >= 64 {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        let slot = Arc::new(());
        pending.push(Arc::downgrade(&slot));
        let (finished, rx) = std::sync::mpsc::channel();
        let stream = Arc::downgrade(handle);
        thread::Builder::new()
            .name("ba-core-auth".into())
            .spawn(move || {
                if let Err(std::sync::mpsc::RecvTimeoutError::Timeout) =
                    rx.recv_timeout(std::time::Duration::from_secs(5))
                    && let Some(stream) = stream.upgrade()
                {
                    interrupt(&stream)
                }
            })?;
        Ok(Self {
            _slot: slot,
            _finished: finished,
        })
    }
}
pub struct CoreBroker {
    sessions: Arc<Registry>,
    stopped: Arc<AtomicBool>,
    endpoint: PathBuf,
    listener: Option<JoinHandle<()>>,
    _dir: tempfile::TempDir,
}

impl CoreBroker {
    pub fn start(initial: impl IntoIterator<Item = (String, Snapshot)>) -> io::Result<Self> {
        Self::start_stores(
            initial
                .into_iter()
                .map(|(name, scene)| (name, crate::SceneStore::new(scene))),
        )
    }

    /// Share stores with native evaluators and renderers, including existing pins.
    pub fn start_stores(
        initial: impl IntoIterator<Item = (String, crate::SceneStore)>,
    ) -> io::Result<Self> {
        let mut registry = Registry::new();
        for (name, store) in initial {
            if name.is_empty()
                || name.len() > 255
                || name.contains('\0')
                || registry.contains_key(&name)
            {
                return Err(invalid("invalid or duplicate session"));
            }
            registry.insert(
                name,
                Entry {
                    session: Arc::new(Session::from_store(store)),
                    control: token()?,
                    agent: token()?,
                    watch: token()?,
                    render: token()?,
                },
            );
        }
        let mut builder = tempfile::Builder::new();
        builder.prefix("ba-").rand_bytes(22);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            builder.permissions(std::fs::Permissions::from_mode(0o700));
        }
        let dir = builder.tempdir()?;
        let endpoint = dir.path().join("core");
        let mut socket = transport::bind(&endpoint)?;
        let sessions = Arc::new(registry);
        let stopped = Arc::new(AtomicBool::new(false));
        let registry = sessions.clone();
        let stop = stopped.clone();
        let listener = thread::Builder::new()
            .name("ba-core".into())
            .spawn(move || {
                let mut pending = Vec::new();
                let mut connections: Vec<Weak<Stream>> = Vec::new();
                while !stop.load(Ordering::Acquire) {
                    let stream = match socket.accept() {
                        Ok(s) => s,
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(_) => {
                            // Resource exhaustion or an aborted accept must not disconnect
                            // existing authenticated clients or retire their leases.
                            thread::park_timeout(std::time::Duration::from_millis(10));
                            continue;
                        }
                    };
                    if stop.load(Ordering::Acquire) {
                        break;
                    }
                    let Ok(handle) = stream.try_clone() else {
                        continue;
                    };
                    let handle = Arc::new(handle);
                    let Ok(admission) = Admission::begin(&handle, &mut pending) else {
                        continue;
                    };
                    connections.retain(|s| s.strong_count() > 0);
                    connections.push(Arc::downgrade(&handle));
                    let registry = registry.clone();
                    let _ = thread::Builder::new()
                        .name("ba-core-client".into())
                        .spawn(move || {
                            let _ = serve(stream, &registry, admission);
                            drop(handle);
                        });
                }
                for connection in connections.into_iter().filter_map(|s| s.upgrade()) {
                    interrupt(&connection);
                }
            })?;
        Ok(Self {
            sessions,
            endpoint,
            stopped,
            listener: Some(listener),
            _dir: dir,
        })
    }

    pub fn session(&self, name: &str) -> Option<Arc<Session>> {
        self.sessions.get(name).map(|e| e.session.clone())
    }
    /// A renderer receives a pin-only credential: no writer or UI control privileges.
    pub fn renderer(&self, name: &str) -> Option<Client> {
        let entry = self.sessions.get(name)?;
        Some(Client {
            endpoint: self.endpoint.clone(),
            session: name.into(),
            token: entry.render.clone(),
        })
    }

    /// Dedicated edit capability for trusted agents on the live protocol.
    pub fn agent(&self, name: &str) -> Option<Client> {
        Some(Client {
            endpoint: self.endpoint.clone(),
            session: name.into(),
            token: self.sessions.get(name)?.agent.clone(),
        })
    }

    pub fn client(&self, name: &str, control: bool) -> Option<Client> {
        let entry = self.sessions.get(name)?;
        Some(Client {
            endpoint: self.endpoint.clone(),
            session: name.into(),
            token: if control {
                entry.control.clone()
            } else {
                entry.watch.clone()
            },
        })
    }
}
impl Drop for CoreBroker {
    fn drop(&mut self) {
        self.stopped.store(true, Ordering::Release);
        for entry in self.sessions.values() {
            entry.session.stop()
        }
        // Wake the blocking accept. A failed connect must not hang Drop.
        if let Ok(_wake) = transport::connect(&self.endpoint)
            && let Some(handle) = self.listener.take()
        {
            let _ = handle.join();
        }
    }
}
#[cfg(unix)]
fn interrupt(stream: &Stream) {
    let _ = stream.shutdown(std::net::Shutdown::Both);
}
#[cfg(windows)]
fn interrupt(stream: &Stream) {
    stream.interrupt()
}

fn lookup<'a>(sessions: &'a Registry, name: &str, key: &str, op: u8) -> io::Result<&'a Session> {
    sessions
        .get(name)
        .ok_or(io::ErrorKind::PermissionDenied)?
        .authorize(key, op)
}

fn serve(mut stream: Stream, sessions: &Registry, admission: Admission) -> io::Result<()> {
    #[cfg(unix)]
    {
        let timeout = Some(std::time::Duration::from_secs(5));
        stream.set_read_timeout(timeout)?;
        stream.set_write_timeout(timeout)?;
    }
    let magic = read_array::<4>(&mut stream)?;
    if magic == binary::MAGIC || magic == *b"BAKU" && read_array::<1>(&mut stream)? == [1] {
        let op = read_array::<1>(&mut stream)?;
        if (live::OP_LIST_SESSIONS..=live::OP_FETCH).contains(&op[0]) {
            let (req, (entry, role)) = live::Request::read_authorized(
                &mut binary::MAGIC
                    .as_slice()
                    .chain(op.as_slice())
                    .chain(&mut stream),
                |name, token, write| {
                    let entry = sessions.get(name).ok_or(io::ErrorKind::PermissionDenied)?;
                    let role =
                        entry.role(token.unwrap_or_default(), if write { WRITE } else { WATCH })?;
                    Ok((entry, role))
                },
            )?;
            drop(admission);
            return serve_live(&entry.session, role, req, &mut stream);
        }
        let req = binary::Request::read(&mut op.as_slice().chain(&mut stream), 4096 - 17)?;
        if req.peer.is_some() {
            return Err(invalid("peer routing not supported"));
        }
        let session = lookup(
            sessions,
            req.call.session().unwrap_or_default(),
            req.token.as_deref().unwrap_or_default(),
            if req.call.requires_control() {
                WRITE
            } else {
                WATCH
            },
        )?;
        drop(admission);
        let id = req.id;
        return match req.call {
            Call::Snapshot { .. } => {
                session.snapshot(&mut stream, id, &session.head(), None, None, None)
            }
            Call::Watch { .. } => watch(session, &mut stream, id, false),
            Call::PlaybackPack {
                frame_start,
                frame_end,
                include_skin,
                ..
            } => session.projection.playback(
                &mut stream,
                id,
                &session.head(),
                frame_start,
                frame_end,
                include_skin,
            ),
            Call::SetFrame { frame, .. } => {
                let revision = session.set_frame(frame)?;
                reply(&mut stream, id, Response::SetFrame { frame, revision })
            }
            _ => reply(
                &mut stream,
                id,
                Response::Error {
                    code: "unsupported".into(),
                    message: "unsupported core call".into(),
                    fix_hint: "use the compiler backend".into(),
                },
            ),
        };
    }
    if magic != *b"BCO1" {
        return Err(invalid("bad magic"));
    }
    let [op, len] = read_array(&mut stream)?;
    if !matches!(op, WRITE | WATCH | PIN) {
        return Err(invalid("unknown operation"));
    }
    let mut name = vec![0; len as usize];
    stream.read_exact(&mut name)?;
    let key = read_array::<64>(&mut stream)?;
    let entry = sessions
        .get(std::str::from_utf8(&name).map_err(invalid)?)
        .ok_or(io::ErrorKind::PermissionDenied)?;
    let role = entry.role(std::str::from_utf8(&key).map_err(invalid)?, op)?;
    let session = &entry.session;
    drop(admission);
    stream.write_all(&[1])?;
    match op {
        WRITE => {
            #[cfg(unix)]
            stream.set_read_timeout(None)?;
            loop {
                let request = read_json::<CommitRequest>(&mut stream)?;
                write_json(&mut stream, &session.commit_legacy(request, role))?;
            }
        }
        WATCH => watch(session, &mut stream, 0, true),
        PIN => {
            let revision = u64::from_le_bytes(read_array(&mut stream)?);
            let Some(snapshot) = session.pin(revision) else {
                return send(&mut stream, &[]);
            };
            let guard = session
                .epoch
                .lease(&snapshot, Alignment::Cpu)
                .map_err(invalid)?;
            send(&mut stream, guard.descriptor())?;
            send(&mut stream, &guard.ticket().encode().map_err(invalid)?)?;
            transport::send_region(&mut stream, &guard)?;
            // Never time out a live reader. EOF, including process death,
            // releases our guard. OS references independently pin any views.
            #[cfg(unix)]
            stream.set_read_timeout(None)?;
            let _ = stream.read_exact(&mut [0]);
            Ok(())
        }
        _ => Err(invalid("unknown core operation")),
    }
}

fn reply(stream: &mut Stream, id: u32, response: Response) -> io::Result<()> {
    stream.write_all(&response.prefix(id, 0)?)
}

fn watch(session: &Session, stream: &mut Stream, id: u32, private: bool) -> io::Result<()> {
    let mut sub = session.subscribe();
    // Subscribe first: the initial frame and the next delta are adjacent
    // even if a commit races the (possibly large) snapshot write.
    let mut previous = session.pin(sub.cursor()).unwrap();
    session.snapshot(stream, id, &previous, None, None, private.then(Vec::new))?;
    while session.wait(sub.cursor()) {
        if let Some(d) = sub.try_recv() {
            let next = session.pin(d.revision).unwrap();
            let prelude = if private {
                Some(json_record(&Change {
                    revision: d.revision,
                    parent_revision: d.parent_revision,
                    root: d.root,
                    actor_id: d.actor_id.clone(),
                    added_entities: d.added_entities.clone(),
                    modified_entities: d.modified_entities.clone(),
                    removed_entities: d.removed_entities.clone(),
                })?)
            } else {
                None
            };
            session.snapshot(stream, id, &next, Some(&d), Some(&previous), prelude)?;
            previous = next;
        } else if private {
            write_json(stream, &None::<Change>)?;
        } else {
            reply(stream, id, Response::Heartbeat {})?;
        }
    }
    Ok(())
}

fn serve_live(
    session: &Session,
    role: crate::ActorRole,
    req: live::Request,
    stream: &mut Stream,
) -> io::Result<()> {
    use live::{Call, Event, Reply};
    let mut send = |event| stream.write_all(&Reply { id: req.id, event }.encode()?);
    match req.call {
        Call::ListSessions => send(Event::Sessions(vec![session.info(&req.session)])),
        Call::Commit(value) => send(session.live_commit(None, role, value)),
        Call::Subscribe => {
            let mut sub = session.store().subscribe("live");
            send(Event::Ready {
                revision: sub.cursor(),
            })?;
            while session.wait(sub.cursor()) {
                if let Some(delta) = sub.try_recv() {
                    for event in session.events(&delta) {
                        send(event)?;
                    }
                } else {
                    send(Event::Heartbeat)?;
                }
            }
            Ok(())
        }
        _ => send(Event::Error("use local shared memory for bulk data".into())),
    }
}
