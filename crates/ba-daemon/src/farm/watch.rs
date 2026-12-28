//! One closed RPC vocabulary, never a tunnel to the daemon or broker admin.
//! QUIC carries a single typed query, then only the response flows back.
use super::ipc;
use crate::observe::Reply;
use anyhow::{Context, Result, ensure};
use ba_farm::broker::telemetry::{Encoder, Sections};
use ba_farm::{
    channels::ChannelLimiter,
    iroh::{
        Endpoint, EndpointId,
        endpoint::{Connection, RecvStream, SendStream},
        protocol::{AcceptError, ProtocolHandler, RouterBuilder},
    },
    watch::{Peers, WatchError, error_header, is_busy},
    wire::StreamClass,
};
use ba_protocol::{
    transport::{self, Stream},
    watch::{ALPN, HEADER, Query},
};
use ba_remote_edit::{ClientSlots, Registry as Edits, Slots};
use ba_supervisor::{farm, logical, session};
use ba_ui_rpc::binary::{self, Call};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    io::{Read, Write},
    path::PathBuf,
    sync::Arc,
    time::Duration,
};
use tokio::{runtime::Handle, sync::Semaphore, time::timeout};

#[cfg(test)]
mod edit_lan;
#[cfg(test)]
mod edit_tests;

const OPEN: Duration = Duration::from_secs(10);
const LIMIT: usize = 4096;

/// Routing and authorization are shared; the route never accepts a raw
/// daemon request or forwards a peer-supplied session token.
enum Routed {
    Legacy(Query),
    Binary(u32, binary::Call),
}
impl Routed {
    fn session(&self) -> Option<&str> {
        match self {
            Self::Legacy(q) => q.session(),
            Self::Binary(_, q) => q.session(),
        }
    }
    fn requires_control(&self) -> bool {
        match self {
            Self::Legacy(_) => false,
            Self::Binary(_, q) => q.requires_control(),
        }
    }
    fn open(&self, root: &std::path::Path) -> std::io::Result<Stream> {
        match self {
            Self::Legacy(q) => session::observe(root, q),
            Self::Binary(id, q) => binary::connect(root, None, *id, q),
        }
    }
    fn class(&self) -> StreamClass {
        match self {
            Self::Legacy(Query::Preview { .. })
            | Self::Binary(
                _,
                binary::Call::Preview { .. }
                    | Call::RenderFrame { .. }
                    | Call::RenderSequence { .. },
            ) => StreamClass::Output,
            Self::Binary(
                _,
                Call::SessionInfo { .. }
                    | Call::ProgramRun { .. }
                    | Call::RemoteRun { .. }
                    | Call::PullScene { .. }
                    | Call::RemoteSceneInfo { .. },
            ) => StreamClass::Control,
            Self::Legacy(Query::PlaybackPack { .. })
            | Self::Binary(_, binary::Call::PlaybackPack { .. }) => StreamClass::Bulk,
            Self::Binary(
                _,
                Call::EditApply { .. } | Call::EditBuild { .. } | Call::EditBuildStatus { .. },
            ) => StreamClass::Control,
            Self::Binary(_, Call::EditFrame { prefetch: true, .. }) => StreamClass::Output,
            Self::Binary(
                _,
                Call::EditFrame {
                    max_width: 0,
                    format: 0 | 1 | 3,
                    ..
                },
            ) => StreamClass::Bulk,
            _ => StreamClass::Interactive,
        }
    }
    fn permit(&self, channels: &ChannelLimiter) -> Result<tokio::sync::OwnedSemaphorePermit> {
        if matches!(self, Self::Binary(_, Call::FarmWatch {})) {
            channels.roster()
        } else {
            channels.ui(self.class())
        }
    }

    fn request(&self) -> Result<Vec<u8>> {
        Ok(match self {
            Self::Legacy(q) => binary::bridge::request(q)?,
            Self::Binary(id, q) => q.request(*id, None, None)?,
        })
    }
    fn response(&self, header: &Value) -> Result<Vec<u8>> {
        match self {
            Self::Binary(id, _) => Ok(binary::from_header(header)?.prefix(*id, 0)?),
            Self::Legacy(_) => Ok(binary::bridge::prefix(header)?),
        }
    }
    fn remote(bytes: &[u8]) -> Result<Self> {
        let mut input = bytes
            .strip_prefix(&binary::MAGIC)
            .context("expected BKU1")?;
        if let Some(q) = binary::bridge::decode(input)? {
            return Ok(Self::Legacy(q));
        }
        let r = binary::Request::read(&mut input, LIMIT)?;
        ensure!(
            input.is_empty() && r.peer.is_none() && r.token.is_none(),
            "invalid route"
        );
        Ok(Self::Binary(r.id, r.call))
    }
    fn local_preface(reply: &mut Reply<'_>) -> Result<LocalPreface> {
        match binary::detect(&mut reply.socket)? {
            binary::Preface::Eof => anyhow::bail!("closed"),
            binary::Preface::BinaryV2 => Ok(LocalPreface::Bku2),
            binary::Preface::Legacy(prefix) => {
                let req = ba_protocol::read_frame_with_limit(
                    &mut prefix.as_slice().chain(reply.socket),
                    LIMIT,
                )?
                .context("closed")?;
                let (peer, q) = Query::parse(req, None)?;
                Ok(LocalPreface::Routed(peer, Box::new(Self::Legacy(q))))
            }
            binary::Preface::Binary => {
                reply.binary = Some(0);
                let r = binary::Request::read(&mut reply.socket, LIMIT - 16)?;
                reply.binary = Some(r.id);
                ensure!(r.token.is_none(), "invalid route");
                Ok(LocalPreface::Routed(r.peer, Box::new(Self::Binary(r.id, r.call))))
            }
        }
    }
    #[cfg(test)]
    fn local(reply: &mut Reply<'_>) -> Result<(Option<String>, Self)> {
        match Self::local_preface(reply)? {
            LocalPreface::Routed(peer, q) => Ok((peer, *q)),
            LocalPreface::Bku2 => anyhow::bail!("expected BKU1 or legacy request"),
        }
    }
    fn relay(&self, reply: &mut Reply<'_>, source: &mut impl Read, remote: bool) -> Result<()> {
        match self {
            Self::Legacy(q) => Service::relay(reply, source, q.continuous(), remote),
            Self::Binary(id, q) => {
                let mut source = std::io::BufReader::with_capacity(64 << 10, source);
                loop {
                    let meta = binary::Metadata::read(&mut source, *id)?;
                    let op = meta.response.op();
                    ensure!(q.accepts(op), "unexpected response");
                    reply.send(|mut socket| meta.relay(*id, &mut source, &mut socket))?;
                    if op == 0x80
                        || (op != 0x81 && !matches!(q, Call::Watch { .. } | Call::FarmWatch {}))
                    {
                        return Ok(());
                    }
                }
            }
        }
    }
}

fn edit_slots(session: &ClientSlots, call: &Call) -> Result<Arc<Slots>> {
    if let Call::EditFrame {
        project_id,
        client_id,
        prefetch: false,
        ..
    } = call
    {
        session
            .get(project_id, *client_id)
            .context("client limit reached")
    } else {
        Ok(Arc::default())
    }
}

/// Only the sampling thread holds this mutex; the lock order is always
/// sampler then broker. The writer receives an Arc and holds neither.
#[derive(Default)]
struct Sampler(std::sync::Mutex<Option<(std::time::Instant, Arc<Sections>)>>);
impl Sampler {
    fn sample(&self, home: &ba_farm::broker::Home) -> Arc<Sections> {
        let mut latest = self.0.lock().unwrap();
        if let Some((at, data)) = latest.as_ref()
            && at.elapsed() < Duration::from_millis(95)
        {
            return data.clone();
        }
        let data = Arc::new(home.telemetry().sections());
        *latest = Some((std::time::Instant::now(), data.clone()));
        data
    }
}

// The sampler shares immutable sections, but cursors and backpressure belong
// to a single stream. Opening a stream always starts at sequence 0, mask 7.
// Keep a bounded headroom for chooser/control traffic above the watch cap so
// saturation is reported as WATCH_BUSY rather than turning into a dead listener.
const ROSTERS: usize = ba_farm::channels::WATCH_ROSTERS;
const SHORT: usize = 8;
const IPC_SLOTS: usize = ROSTERS + SHORT + SHORT; // watch + control
const LISTENERS: usize = 2;
const PERIOD: Duration = Duration::from_millis(100);
const RECLAIM: Duration = Duration::from_millis(20);
const LEGACY_DENIED: &str = "session unavailable or peer denied";

fn watch_header(error: &anyhow::Error) -> Value {
    error_header(error).unwrap_or_else(|| WatchError::denied(LEGACY_DENIED).header())
}

/// Structured errors preserve the code for binary clients while keeping the
/// established top-level error field for legacy local readers.
fn reject_local(reply: &mut Reply<'_>, header: Value) {
    let _ = reply.message(&header);
}

async fn reject_remote(send: &mut SendStream, query: &Routed, header: Value) -> Result<()> {
    let bytes = query.response(&header)?;
    timeout(OPEN, send.write_all(&bytes)).await??;
    send.finish()?;
    timeout(OPEN, send.stopped()).await??;
    Ok(())
}
struct Feed<'a> {
    home: &'a ba_farm::broker::Home,
    sampler: &'a Sampler,
    encoder: Encoder,
    next: tokio::time::Instant,
    idle: bool,
    _permit: tokio::sync::SemaphorePermit<'a>,
}

impl Feed<'_> {
    async fn next(&mut self, id: u32) -> Result<(Vec<u8>, Vec<u8>)> {
        // Register before the rate-limit delay: a Ready or reclaim while the
        // stream is cooling down should not cost a whole idle heartbeat.
        let changed = self.home.telemetry_changed();
        if self.idle {
            let _ = tokio::time::timeout_at(self.next + 9 * PERIOD, changed).await;
        }
        tokio::time::sleep_until(self.next).await;
        self.next = tokio::time::Instant::now() + PERIOD;
        let sample = self.sampler.sample(self.home);
        self.idle = sample.idle;
        let body = self.encoder.delta(&sample).context("telemetry limit")?;
        Ok((binary::Response::FarmWatch {}.prefix(id, body.len())?, body))
    }
}

#[derive(Clone)]
pub struct Service {
    telemetry: Arc<Sampler>,
    subscribers: Arc<Semaphore>,
    stopping: ba_farm::CancellationToken,
    handlers: Arc<Semaphore>,
    root: PathBuf,
    peers: Peers,
    control: ba_farm::watch::ControlGrants,
    farm_grants: ba_farm::watch::FarmGrants,
    incoming: Arc<Semaphore>,
    edits: Arc<Edits>,
    local_slots: Arc<ClientSlots>,
}

impl std::fmt::Debug for Service {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Session reads")
    }
}

impl Service {
    pub fn new(root: PathBuf, peers: Peers) -> Self {
        Self {
            root,
            peers,
            control: Default::default(),
            farm_grants: Default::default(),
            incoming: Arc::new(Semaphore::new(IPC_SLOTS)),
            edits: Edits::open(&[], true, String::new()).expect("empty registry"),
            local_slots: Arc::default(),
            telemetry: Arc::default(),
            subscribers: Arc::new(Semaphore::new(ROSTERS)),
            handlers: Arc::new(Semaphore::new(IPC_SLOTS + LISTENERS)),
            stopping: Default::default(),
        }
    }
    pub fn with_edits(mut self, roots: &[PathBuf], read_only: bool) -> Result<Self> {
        let host = hostname::get()?.to_string_lossy().into_owned();
        self.edits = Edits::open(roots, read_only, host)?;

        Ok(self)
    }

    pub fn with_control(mut self, control: ba_farm::watch::ControlGrants) -> Self {
        self.control = control;
        self
    }

    pub fn with_farm_grants(mut self, grants: ba_farm::watch::FarmGrants) -> Self {
        self.farm_grants = grants;
        self
    }

    fn controls_session(&self, id: EndpointId) -> bool {
        self.control.contains(id) || (self.peers.is_home() && self.farm_grants.administers(id))
    }

    fn subscribe(&self) -> Result<Feed<'_>> {
        let home = self.peers.broker().context("no home")?;
        let permit = self
            .subscribers
            .try_acquire()
            .map_err(|_| anyhow::Error::new(WatchError::busy("farm watch busy")))?;
        Ok(Feed {
            home,
            sampler: &self.telemetry,
            encoder: Encoder::default(),
            next: tokio::time::Instant::now(),
            idle: false,
            _permit: permit,
        })
    }

    pub fn register(self, r: RouterBuilder) -> RouterBuilder {
        let service = Arc::new(self);
        service.peers.register(service.clone());
        r.accept(ALPN, service)
    }

    fn allowed(&self, peer: EndpointId, name: &str) -> bool {
        if ba_supervisor::paths::validate_session_id(name).is_err() {
            return false;
        }
        let generation = if self.peers.is_home() {
            farm::generation(&self.root, name).ok().flatten()
        } else {
            None
        };
        self.peers.allowed(peer, name, generation)
    }

    fn list(&self, peer: Option<EndpointId>) -> Result<Value> {
        let mut view = logical::list(&self.root).map_err(anyhow::Error::msg)?;
        if let Some(id) = peer {
            let entries = view["entries"].as_array_mut().context("invalid view")?;
            entries.retain(|e| e["session"].as_str().is_some_and(|n| self.allowed(id, n)));
            let names: Vec<_> = entries.iter().map(|e| e["session"].clone()).collect();
            view["sessions"] = Value::Array(names);
            // Quarantine diagnostics may contain private local paths.
            view.as_object_mut().unwrap().remove("quarantined");
        }
        Ok(view)
    }

    /// This is a separate capability from broker administration. It works
    /// for local subscriptions even when there is no current route to a peer.
    pub fn proxy(&self, endpoint: Endpoint, names: BTreeMap<String, String>) -> Result<()> {
        let watch = ipc::Listener::bind(farm::watch_path(&self.root), ba_farm::random())?;
        let control = ipc::Listener::bind(farm::control_path(&self.root), ba_farm::random())?;
        let names = Arc::new(names);
        self.clone()
            .listen(watch, false, endpoint.clone(), names.clone());
        self.clone().listen(control, true, endpoint, names);
        Ok(())
    }

    /// A local handler may be inside Handle::block_on. Stop the listeners
    /// and drain those threads before releasing the endpoint or its runtime.
    pub async fn shutdown(&self) -> Result<()> {
        self.stopping.cancel();
        for path in [farm::watch_path(&self.root), farm::control_path(&self.root)] {
            let _ = transport::connect(&path);
        }
        let _all = self
            .handlers
            .acquire_many((IPC_SLOTS + LISTENERS) as u32)
            .await?;
        Ok(())
    }

    fn listen(
        self,
        listener: ipc::Listener,
        control: bool,
        endpoint: Endpoint,
        names: Arc<BTreeMap<String, String>>,
    ) {
        // Long-lived watches cannot use up the short chooser/control lanes.
        let slots = Arc::new(Semaphore::new(if control {
            SHORT
        } else {
            ROSTERS + SHORT
        }));
        let rt = Handle::current();
        let listener_slot = self
            .handlers
            .clone()
            .try_acquire_owned()
            .expect("listener slot");
        std::thread::spawn(move || {
            let _listener = listener_slot;
            while !self.stopping.is_cancelled() {
                let Ok(authenticate) = listener.accept_pending() else {
                    continue;
                };
                if self.stopping.is_cancelled() {
                    break;
                }
                let Ok(slot) = slots.clone().try_acquire_owned() else {
                    continue;
                };
                let Ok(handler) = self.handlers.clone().try_acquire_owned() else {
                    // Reject this connection only; never stop serving future
                    // clients because one saturated wave used all handlers.
                    continue;
                };
                let (service, ep, rt, names) =
                    (self.clone(), endpoint.clone(), rt.clone(), names.clone());
                std::thread::spawn(move || {
                    let _slot = (slot, handler);
                    if let Ok(mut stream) = authenticate()
                        && !service.stopping.is_cancelled()
                    {
                        service.answer(&mut stream, ep, &rt, &names, control);
                    }
                });
            }
        });
    }

    fn answer(
        &self,
        stream: &mut Stream,
        ep: Endpoint,
        rt: &Handle,
        names: &BTreeMap<String, String>,
        control: bool,
    ) {
        let mut reply = Reply::new(stream);
        if let Err(error) = self.client(&mut reply, ep, rt, names, control) {
            if is_busy(&error) {
                reply.fail(ba_farm::watch::WATCH_BUSY);
            } else {
                reply.fail(LEGACY_DENIED);
            }
        }
    }

    fn client(
        &self,
        reply: &mut Reply<'_>,
        ep: Endpoint,
        rt: &Handle,
        names: &BTreeMap<String, String>,
        control: bool,
    ) -> Result<()> {
        let (peer, q) = match Routed::local_preface(reply)? {
            LocalPreface::Bku2 => return self.client_bku2(reply.socket, ep, rt, names, control),
            LocalPreface::Routed(peer, q) => (peer, *q),
        };
        if q.requires_control() && !control {
            reply.fail("PERMISSION_DENIED");
            return Ok(());
        }
        if let Routed::Binary(id, Call::FarmWatch {}) = &q {
            ensure!(!control, "watch capability required");
            reply
                .socket
                .set_write_timeout(Some(Duration::from_secs(2)))?;
            if peer.is_none() {
                let mut feed = match self.subscribe() {
                    Ok(feed) => feed,
                    Err(error) => {
                        reject_local(reply, watch_header(&error));
                        return Ok(());
                    }
                };
                while !crate::server::peer_closed(reply.socket) {
                    let next = rt.block_on(async {
                        let tick = feed.next(*id);
                        tokio::pin!(tick);
                        loop {
                            tokio::select! {
                                biased;
                                _ = self.stopping.cancelled() => return None,
                                frame = &mut tick => return Some(frame),
                                _ = tokio::time::sleep(RECLAIM) => {
                                    if crate::server::peer_closed(reply.socket) { return None; }
                                }
                            }
                        }
                    });
                    let Some(frame) = next else { return Ok(()) };
                    let (header, body) = frame?;
                    reply.send(|mut socket| {
                        socket.write_all(&header)?;
                        socket.write_all(&body)
                    })?;
                }
                return Ok(());
            }
        }
        if let Routed::Binary(id, Call::EditPeerNames {}) = &q {
            ensure!(peer.is_none(), "local only");
            let paired = self.peers.paired_ids();
            let response = binary::Response::EditPeerNames {
                names: names
                    .iter()
                    .filter(|(_, peer)| paired.contains(peer))
                    .map(|(name, peer)| binary::EditPeer {
                        peer: peer.clone(),
                        name: name.clone(),
                    })
                    .collect(),
            };
            reply.send(|mut socket| socket.write_all(&response.prefix(*id, 0)?))?;
            return Ok(());
        }
        if let Routed::Binary(id, Call::EditPeers {}) = &q {
            ensure!(peer.is_none(), "local only");
            let response = binary::Response::EditPeers {
                peers: self.peers.paired_ids(),
            };
            reply.send(|mut socket| socket.write_all(&response.prefix(*id, 0)?))?;
            return Ok(());
        }
        let Some(peer) = peer else {
            if let Routed::Binary(id, call) = &q
                && call.is_edit()
            {
                let (response, body) = rt.block_on(self.edits.handle(
                    call.clone(),
                    edit_slots(&self.local_slots, call)?,
                    control,
                    Arc::new(|| true),
                ));
                reply.send(|mut socket| {
                    socket.write_all(&response.prefix(*id, body.len())?)?;
                    socket.write_all(&body)
                })?;
                return Ok(());
            }
            if q.session().is_none() {
                reply.message(&self.list(None)?)?;
            } else {
                q.relay(reply, &mut q.open(&self.root)?, false)?;
            }
            return Ok(());
        };
        let peer = match names.get(&peer) {
            Some(id) => {
                ensure!(id.len() == 64, "expected full peer key");
                id
            }
            None => &peer,
        };
        let farm_watch = matches!(&q, Routed::Binary(_, Call::FarmWatch {}));
        let addr = match self.peers.resolve(peer) {
            Ok(addr) => addr,
            Err(error) if farm_watch => {
                reject_local(reply, watch_header(&error));
                return Ok(());
            }
            Err(error) => return Err(error),
        };
        let id = addr.id;
        let request = q.request()?;
        ensure!(request.len() <= LIMIT, "oversize request");
        let channels = match self.peers.channels(id) {
            Ok(channels) => channels,
            Err(error) if farm_watch => {
                reject_local(reply, watch_header(&error));
                return Ok(());
            }
            Err(error) => return Err(error),
        };
        let _slot = match q.permit(&channels) {
            Ok(slot) => slot,
            Err(error) if farm_watch => {
                reject_local(reply, watch_header(&error));
                return Ok(());
            }
            Err(error) => return Err(error),
        };
        let recv = match rt.block_on(async {
            timeout(OPEN, async {
                let conn = self.peers.connect(&ep, addr, &channels).await?;
                let (mut send, recv) = conn.open_bi().await?;
                q.class().apply(&send)?;
                send.write_all(&request).await?;
                send.finish()?;
                Ok::<_, anyhow::Error>(recv)
            })
            .await?
        }) {
            Ok(recv) => recv,
            Err(error) if farm_watch => {
                reject_local(reply, watch_header(&error));
                return Ok(());
            }
            Err(error) => return Err(error),
        };
        // Validate untrusted lengths here too: a native local consumer may
        // rely on the broker's bounds. Never buffer a whole scene in the proxy.
        let mut source = RemoteReader {
            recv,
            rt,
            client: reply.socket,
            peers: &self.peers,
            pairing: &channels,
            stopping: &self.stopping,
            id,
        };
        q.relay(reply, &mut source, true)
    }

    fn relay(
        reply: &mut Reply<'_>,
        source: &mut impl Read,
        continuous: bool,
        remote: bool,
    ) -> Result<()> {
        let mut source = std::io::BufReader::new(source);
        loop {
            let header = if remote {
                binary::bridge::read(&mut source)?
            } else {
                ba_protocol::read_frame_with_limit::<_, Value>(&mut source, HEADER)?
                    .context("closed")?
            };
            let lengths = ba_protocol::watch::Frame::lengths(&header)?;
            reply.frame(&header, |writer| {
                for n in lengths {
                    let copied = std::io::copy(&mut source.by_ref().take(n as u64), writer)?;
                    if copied != n as u64 {
                        return Err(std::io::ErrorKind::UnexpectedEof.into());
                    }
                }
                Ok(())
            })?;
            if header.get("error").is_some() || (!continuous && header["idle"] != true) {
                break;
            }
        }
        Ok(())
    }

    async fn serve(
        &self,
        mut send: SendStream,
        mut recv: RecvStream,
        id: EndpointId,
        channels: Arc<ChannelLimiter>,
        session: Arc<ClientSlots>,
        opening: tokio::sync::OwnedSemaphorePermit,
    ) -> Result<()> {
        let mut magic = [0u8; 4];
        if timeout(OPEN, recv.read_exact(&mut magic)).await?.is_err() {
            return Ok(());
        }
        if magic == ba_ui_rpc::bku2::MAGIC {
            return self.serve_bku2_quic(send, recv, id, channels, opening).await;
        }
        let tail = timeout(OPEN, recv.read_to_end(LIMIT - 4)).await??;
        let mut bytes = Vec::with_capacity(4 + tail.len());
        bytes.extend_from_slice(&magic);
        bytes.extend_from_slice(&tail);
        drop(opening);
        let query = Routed::remote(&bytes)?;
        let farm_watch = matches!(&query, Routed::Binary(_, Call::FarmWatch {}));
        let slot = match query.permit(&channels) {
            Ok(slot) => slot,
            Err(error) if farm_watch => {
                reject_remote(&mut send, &query, watch_header(&error)).await?;
                return Ok(());
            }
            Err(error) => return Err(error),
        };
        query.class().apply(&send)?;
        if !self.peers.admitted(id) {
            drop(slot);
            if farm_watch {
                reject_remote(&mut send, &query, WatchError::denied("not paired").header()).await?;
                return Ok(());
            }
            anyhow::bail!("denied");
        }
        if let Routed::Binary(request_id, Call::FarmWatch {}) = &query {
            if !self.peers.is_home() || !self.farm_grants.watches(id) {
                drop(slot);
                let bytes = query.response(&serde_json::json!({"error":"PERMISSION_DENIED"}))?;
                timeout(OPEN, send.write_all(&bytes)).await??;
                send.finish()?;
                timeout(OPEN, send.stopped()).await??;
                return Ok(());
            }
            let mut feed = match self.subscribe() {
                Ok(feed) => feed,
                Err(error) => {
                    drop(slot);
                    reject_remote(&mut send, &query, watch_header(&error)).await?;
                    return Ok(());
                }
            };
            loop {
                let (header, body) = tokio::select! {
                    biased;
                    _ = send.stopped() => return Ok(()),
                    _ = self.stopping.cancelled() => return Ok(()),
                    result = feed.next(*request_id) => result?,
                };
                ensure!(!channels.revoked() && self.peers.admitted(id), "revoked");
                timeout(Duration::from_secs(2), async {
                    send.write_all(&header).await?;
                    send.write_all(&body).await
                })
                .await??;
            }
        } else if let Routed::Binary(request_id, call) = &query
            && call.is_edit()
        {
            let pairing = channels.clone();
            let peers = self.peers.clone();
            let allowed: Arc<dyn Fn() -> bool + Send + Sync> =
                Arc::new(move || !pairing.revoked() && peers.admitted(id));
            let slots = edit_slots(&session, call)?;
            let (response, mut body) = self
                .edits
                .handle(
                    call.clone(),
                    slots.clone(),
                    self.control.contains(id),
                    allowed.clone(),
                )
                .await;
            let prefix = response.prefix(*request_id, body.len())?;
            ensure!(allowed(), "revoked");
            timeout(OPEN, async {
                send.write_all(&prefix).await?;
                while !body.is_empty() {
                    ensure!(allowed(), "revoked");
                    if let Call::EditFrame {
                        slot,
                        generation,
                        prefetch: false,
                        ..
                    } = call
                        && !slots.current(*slot, *generation)
                    {
                        let _ = send.reset(3u32.into());
                        anyhow::bail!("superseded")
                    }
                    let n = body.len().min(256 << 10);
                    send.write_chunk(body.split_to(n)).await?;
                }
                Ok::<_, anyhow::Error>(())
            })
            .await??;
        } else if let Some(name) = query.session() {
            // RemoteRun/PullScene carry local filesystem paths and are strictly
            // restricted to the direct local session socket.
            let local_only = matches!(
                query,
                Routed::Binary(_, Call::RemoteRun { .. } | Call::PullScene { .. })
            );
            if local_only
                || !self.allowed(id, name)
                || query.requires_control() && !self.controls_session(id)
            {
                let bytes = query.response(&serde_json::json!({"error":"PERMISSION_DENIED"}))?;
                timeout(OPEN, send.write_all(&bytes)).await??;
                send.finish()?;
                timeout(OPEN, send.stopped()).await??;
                return Ok(());
            }
            let root = self.root.clone();
            let service = self.clone();
            let session = name.to_owned();
            let checked = session.clone();
            let pairing = channels.clone();
            let mutable = query.requires_control();
            let bridge = matches!(query, Routed::Legacy(_));
            let source = tokio::task::spawn_blocking(move || {
                ensure!(
                    service.allowed(id, &checked)
                        && !pairing.revoked()
                        && (!mutable || service.controls_session(id)),
                    "denied"
                );
                Ok::<_, anyhow::Error>(LocalSource(Arc::new(query.open(&root)?)))
            })
            .await??;
            forward(&mut send, source, bridge, || {
                self.allowed(id, &session)
                    && !channels.revoked()
                    && (!mutable || self.controls_session(id))
            })
            .await?;
        } else {
            let svc = self.clone();
            let mut view = tokio::task::spawn_blocking(move || svc.list(Some(id))).await??;
            if let Routed::Binary(..) = query {
                for entry in view["entries"].as_array_mut().context("invalid view")? {
                    entry["readonly"] = (!self.controls_session(id)).into();
                }
            }
            let bytes = query.response(&view)?;
            ensure!(self.peers.admitted(id) && !channels.revoked(), "revoked");
            timeout(OPEN, send.write_all(&bytes)).await??;
        }
        send.finish()?;
        timeout(OPEN, send.stopped()).await??;
        Ok(())
    }
}

pub(crate) fn bku2_prio_to_stream_class(prio: u8) -> StreamClass {
    use ba_ui_rpc::bku2;
    if prio >= bku2::PRIO_CONTROL {
        StreamClass::Control
    } else if prio >= bku2::PRIO_INTERACTIVE {
        StreamClass::Interactive
    } else if prio >= bku2::PRIO_OUTPUT {
        StreamClass::Output
    } else {
        StreamClass::Bulk
    }
}

enum LocalPreface {
    Bku2,
    Routed(Option<String>, Box<Routed>),
}

async fn read_bku2_chunk_quic(
    recv: &mut RecvStream,
) -> Result<Option<(ba_ui_rpc::bku2::ChunkHeader, Vec<u8>)>> {
    use ba_ui_rpc::bku2::{CHUNK_HEADER_LEN, ChunkHeader};
    let mut hdr_buf = [0u8; CHUNK_HEADER_LEN];
    match recv.read(&mut hdr_buf[..1]).await? {
        None | Some(0) => return Ok(None),
        Some(_) => {}
    }
    recv.read_exact(&mut hdr_buf[1..]).await?;
    let hdr = ChunkHeader::from_bytes(&hdr_buf)?;
    ensure!(
        !hdr.has_scm_fd(),
        "SCM_RIGHTS FDs cannot traverse Iroh QUIC"
    );
    let mut payload = vec![0u8; hdr.chunk_len as usize];
    recv.read_exact(&mut payload).await?;
    Ok(Some((hdr, payload)))
}

async fn read_bku2_frame_quic(
    recv: &mut RecvStream,
    asm: &mut ba_ui_rpc::bku2::ChunkAssembler,
) -> Result<Option<ba_ui_rpc::bku2::InboundFrame>> {
    loop {
        let Some((hdr, payload)) = read_bku2_chunk_quic(recv).await? else {
            return Ok(None);
        };
        #[cfg(unix)]
        let done = asm.push_chunk(hdr, &payload, None)?;
        #[cfg(not(unix))]
        let done = asm.push_chunk(hdr, &payload)?;
        if let Some(frame) = done {
            return Ok(Some(frame));
        }
    }
}

fn parse_broker_auth_route(auth_cap: &[u8]) -> Result<(Option<String>, Option<String>)> {
    if auth_cap.is_empty() {
        return Ok((None, None));
    }
    let s = std::str::from_utf8(auth_cap).context("invalid UTF-8 in BKU2 auth_cap")?;
    let trimmed = s.trim();
    if trimmed.is_empty() || trimmed == "@local" {
        return Ok((None, None));
    }
    if let Some(local_sess) = trimmed
        .strip_prefix("session:")
        .or_else(|| trimmed.strip_prefix('/'))
    {
        let sess = (!local_sess.is_empty()).then(|| local_sess.to_owned());
        return Ok((None, sess));
    }
    if let Some((peer_part, sess_part)) = trimmed.split_once('/') {
        let peer_opt = (!peer_part.is_empty() && peer_part != "@local").then(|| peer_part.to_owned());
        let sess_opt = (!sess_part.is_empty()).then(|| sess_part.to_owned());
        return Ok((peer_opt, sess_opt));
    }
    Ok((Some(trimmed.to_owned()), None))
}

fn open_local_bku2_upstream(root: &std::path::Path, session_name: &str) -> Result<Stream> {
    use ba_ui_rpc::bku2;
    let (mut sock, token) = session::observe_socket(root, session_name)?;
    sock.set_read_timeout(None)?;
    sock.set_write_timeout(Some(Duration::from_secs(30)))?;
    sock.write_all(&bku2::MAGIC)?;
    let hello = bku2::Frame::Hello(bku2::Hello::new(
        bku2::ALL_REMOTE_CAPS,
        token.into_bytes(),
    ));
    let mut sched = bku2::PriorityScheduler::new();
    sched.enqueue(&hello)?;
    while let Some(ch) = sched.pop_next_chunk()? {
        ch.write_to(&mut sock)?;
    }
    let mut asm = bku2::ChunkAssembler::new();
    let Some((hdr, payload)) = bku2::read_chunk_plain(&mut sock)? else {
        anyhow::bail!("local session closed before BKU2 Hello");
    };
    #[cfg(unix)]
    let inb = asm.push_chunk(hdr, &payload, None)?;
    #[cfg(not(unix))]
    let inb = asm.push_chunk(hdr, &payload)?;
    match inb {
        Some(bku2::InboundFrame {
            frame: bku2::Frame::Hello(sh),
            ..
        }) => {
            sh.validate_version_and_schema()?;
            Ok(sock)
        }
        _ => anyhow::bail!("expected single-chunk BKU2 Hello from local session"),
    }
}

impl Service {
    fn client_bku2(
        &self,
        socket: &Stream,
        ep: Endpoint,
        rt: &Handle,
        names: &BTreeMap<String, String>,
        control: bool,
    ) -> Result<()> {
        use ba_ui_rpc::bku2;
        use std::sync::{Condvar, Mutex};

        let mut reader_sock = socket.try_clone()?;
        reader_sock.set_read_timeout(None)?;
        let mut asm = bku2::ChunkAssembler::new();
        let client_hello = loop {
            let Some((hdr, payload)) = bku2::read_chunk_plain(&mut reader_sock)? else {
                return Ok(());
            };
            #[cfg(unix)]
            let inb = asm.push_chunk(hdr, &payload, None)?;
            #[cfg(not(unix))]
            let inb = asm.push_chunk(hdr, &payload)?;
            if let Some(item) = inb {
                match item.frame {
                    bku2::Frame::Hello(h) => break h,
                    _ => anyhow::bail!("expected BKU2 Hello"),
                }
            }
        };
        client_hello.validate_version_and_schema()?;
        let (peer_route, default_session) = parse_broker_auth_route(&client_hello.auth_cap)?;

        if let Some(peer_raw) = peer_route {
            let peer = match names.get(&peer_raw) {
                Some(id) => {
                    ensure!(id.len() == 64, "expected full peer key");
                    id.as_str()
                }
                None => peer_raw.as_str(),
            };
            let addr = self.peers.resolve(peer)?;
            let peer_id = addr.id;
            let channels = self.peers.channels(peer_id)?;
            let _slot = channels.ui(StreamClass::Interactive)?;
            let mut client_write = socket.try_clone()?;

            return rt.block_on(async {
                let (mut q_tx, mut q_rx) = timeout(OPEN, async {
                    let conn = self.peers.connect(&ep, addr, &channels).await?;
                    let (mut send, recv) = conn.open_bi().await?;
                    StreamClass::Control.apply(&send)?;
                    send.write_all(&bku2::MAGIC).await?;
                    let fwd_hello = bku2::Frame::Hello(bku2::Hello {
                        proto: bku2::PROTO_VERSION,
                        schema_hash: bku2::SCHEMA_HASH,
                        caps: client_hello.caps & bku2::ALL_REMOTE_CAPS,
                        inline_limit: client_hello.inline_limit.min(bku2::DEFAULT_INLINE_LIMIT),
                        credit_bytes: client_hello.credit_bytes,
                        auth_cap: default_session.unwrap_or_default().into_bytes(),
                    });
                    let mut sched = bku2::PriorityScheduler::new();
                    sched.enqueue(&fwd_hello)?;
                    while let Some(ch) = sched.pop_next_chunk()? {
                        send.write_all(&ch.header.to_bytes()?).await?;
                        send.write_all(&ch.payload).await?;
                    }
                    Ok::<_, anyhow::Error>((send, recv))
                })
                .await??;

                let mut q_asm = bku2::ChunkAssembler::new();
                let Some(remote_inb) = timeout(OPEN, read_bku2_frame_quic(&mut q_rx, &mut q_asm)).await?? else {
                    anyhow::bail!("remote closed before BKU2 Hello");
                };
                let bku2::Frame::Hello(remote_hello) = remote_inb.frame else {
                    anyhow::bail!("expected remote BKU2 Hello");
                };
                remote_hello.validate_version_and_schema()?;

                let out_sched = Arc::new((Mutex::new(bku2::PriorityScheduler::new()), Condvar::new()));
                let out_done = Arc::new(std::sync::atomic::AtomicBool::new(false));
                {
                    let mut g = out_sched.0.lock().unwrap();
                    g.enqueue(&bku2::Frame::Hello(remote_hello))?;
                    out_sched.1.notify_one();
                }

                let writer_sched = Arc::clone(&out_sched);
                let writer_done = Arc::clone(&out_done);
                let local_writer = tokio::task::spawn_blocking(move || -> std::io::Result<()> {
                    loop {
                        let next = {
                            let mut g = writer_sched.0.lock().unwrap();
                            loop {
                                if let Some(ch) = g.pop_next_chunk()? {
                                    break Some(ch);
                                }
                                if writer_done.load(std::sync::atomic::Ordering::Acquire) {
                                    break None;
                                }
                                g = writer_sched
                                    .1
                                    .wait_timeout(g, Duration::from_millis(50))
                                    .unwrap()
                                    .0;
                            }
                        };
                        let Some(ch) = next else { break Ok(()) };
                        ch.write_to(&mut client_write)?;
                        client_write.flush()?;
                    }
                });

                let (c2q_tx, mut c2q_rx) = tokio::sync::mpsc::channel::<bku2::InboundFrame>(64);
                let reader_sched = Arc::clone(&out_sched);
                let local_reader = tokio::task::spawn_blocking(move || {
                    while let Ok(Some((hdr, payload))) = bku2::read_chunk_plain(&mut reader_sock) {
                        #[cfg(unix)]
                        let res = asm.push_chunk(hdr, &payload, None);
                        #[cfg(not(unix))]
                        let res = asm.push_chunk(hdr, &payload);
                        match res {
                            Ok(Some(inb)) => {
                                if let bku2::Frame::Control(bku2::Control::Cancel { req_id }) =
                                    &inb.frame
                                {
                                    reader_sched.0.lock().unwrap().cancel_request(*req_id);
                                }
                                if !control
                                    && let bku2::Frame::Action(ref act) = inb.frame
                                    && bku2::ActionOp::from_u16(act.op)
                                        .is_some_and(bku2::ActionOp::requires_control)
                                {
                                    let err_rep = bku2::Frame::Reply(bku2::Reply::err(
                                        act.seq,
                                        act.trace_id,
                                        0,
                                        "PERMISSION_DENIED",
                                        "control.sock capability required",
                                    ));
                                    let _ = reader_sched.0.lock().unwrap().enqueue(&err_rep);
                                    reader_sched.1.notify_one();
                                    continue;
                                }
                                if c2q_tx.blocking_send(inb).is_err() {
                                    break;
                                }
                            }
                            Ok(None) => {}
                            Err(_) => break,
                        }
                    }
                });

                loop {
                    tokio::select! {
                        biased;
                        _ = self.stopping.cancelled() => break,
                        maybe_out = c2q_rx.recv() => {
                            let Some(inb) = maybe_out else { break };
                            if channels.revoked() || !self.peers.admitted(peer_id) {
                                break;
                            }
                            let class = bku2_prio_to_stream_class(inb.prio);
                            class.apply(&q_tx)?;
                            let mut tmp = bku2::PriorityScheduler::new();
                            tmp.enqueue_with_prio(&inb.frame, inb.prio, None)?;
                            while let Some(ch) = tmp.pop_next_chunk()? {
                                q_tx.write_all(&ch.header.to_bytes()?).await?;
                                q_tx.write_all(&ch.payload).await?;
                            }
                        }
                        remote_res = read_bku2_frame_quic(&mut q_rx, &mut q_asm) => {
                            let Some(rem) = remote_res? else { break };
                            let req_id = match &rem.frame {
                                bku2::Frame::BlobData(b) => Some(b.req_id),
                                _ => None,
                            };
                            out_sched.0.lock().unwrap().enqueue_with_prio(&rem.frame, rem.prio, req_id)?;
                            out_sched.1.notify_one();
                        }
                    }
                }

                let _ = q_tx.finish();
                let _ = q_rx.stop(0u32.into());
                out_done.store(true, std::sync::atomic::Ordering::Release);
                out_sched.1.notify_all();
                let _ = local_reader.await;
                let _ = local_writer.await;
                Ok(())
            });
        }

        // Local broker BKU2 path (no remote peer):
        let negotiated = client_hello.caps & bku2::ALL_REMOTE_CAPS;
        let out_sched = Arc::new((
            Mutex::new(bku2::PriorityScheduler::new()),
            Condvar::new(),
        ));
        let out_done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        {
            let mut g = out_sched.0.lock().unwrap();
            g.enqueue(&bku2::Frame::Hello(bku2::Hello {
                proto: bku2::PROTO_VERSION,
                schema_hash: bku2::SCHEMA_HASH,
                caps: negotiated,
                inline_limit: bku2::DEFAULT_INLINE_LIMIT,
                credit_bytes: bku2::DEFAULT_CREDIT_BYTES,
                auth_cap: Vec::new(),
            }))?;
            out_sched.1.notify_one();
        }

        let mut writer_sock = socket.try_clone()?;
        let writer_sched = Arc::clone(&out_sched);
        let writer_done = Arc::clone(&out_done);
        let writer_handle = std::thread::spawn(move || {
            loop {
                let next = {
                    let mut g = writer_sched.0.lock().unwrap();
                    loop {
                        match g.pop_next_chunk() {
                            Ok(Some(ch)) => break Some(ch),
                            Ok(None) => {
                                if writer_done.load(std::sync::atomic::Ordering::Acquire) {
                                    break None;
                                }
                                g = writer_sched
                                    .1
                                    .wait_timeout(g, Duration::from_millis(50))
                                    .unwrap()
                                    .0;
                            }
                            Err(_) => return,
                        }
                    }
                };
                let Some(ch) = next else { break };
                if ch.write_to(&mut writer_sock).is_err() || writer_sock.flush().is_err() {
                    break;
                }
            }
        });

        let mut upstream: Option<(Stream, std::thread::JoinHandle<()>)> = None;
        let bind_upstream = |sess_name: &str,
                             target: &mut Option<(Stream, std::thread::JoinHandle<()>)>|
         -> Result<()> {
            if target.is_some() {
                return Ok(());
            }
            let up = open_local_bku2_upstream(&self.root, sess_name)?;
            let mut up_read = up.try_clone()?;
            let up_sched = Arc::clone(&out_sched);
            let relay_handle = std::thread::spawn(move || {
                let mut u_asm = bku2::ChunkAssembler::new();
                while let Ok(Some((hdr, payload))) = bku2::read_chunk_plain(&mut up_read) {
                    #[cfg(unix)]
                    let res = u_asm.push_chunk(hdr, &payload, None);
                    #[cfg(not(unix))]
                    let res = u_asm.push_chunk(hdr, &payload);
                    match res {
                        Ok(Some(inb)) => {
                            let req_id = match &inb.frame {
                                bku2::Frame::BlobData(b) => Some(b.req_id),
                                _ => None,
                            };
                            let _ = up_sched.0.lock().unwrap().enqueue_with_prio(
                                &inb.frame,
                                inb.prio,
                                req_id,
                            );
                            up_sched.1.notify_one();
                        }
                        Ok(None) => {}
                        Err(_) => break,
                    }
                }
            });
            *target = Some((up, relay_handle));
            Ok(())
        };

        if let Some(ref sname) = default_session {
            let _ = bind_upstream(sname, &mut upstream);
        }

        while !self.stopping.is_cancelled() {
            let Ok(Some((hdr, payload))) = bku2::read_chunk_plain(&mut reader_sock) else {
                break;
            };
            #[cfg(unix)]
            let inb_res = asm.push_chunk(hdr, &payload, None);
            #[cfg(not(unix))]
            let inb_res = asm.push_chunk(hdr, &payload);
            let Ok(Some(inb)) = inb_res else {
                if inb_res.is_err() {
                    break;
                }
                continue;
            };

            match &inb.frame {
                bku2::Frame::Control(bku2::Control::Cancel { req_id }) => {
                    out_sched.0.lock().unwrap().cancel_request(*req_id);
                }
                bku2::Frame::Control(bku2::Control::Subscribe { subject, topic, .. })
                    if *topic != bku2::Topic::FarmWatch && upstream.is_none() && !subject.is_empty() =>
                {
                    let sess = subject.split(':').next().unwrap_or(subject);
                    let _ = bind_upstream(sess, &mut upstream);
                }
                bku2::Frame::Action(act) if act.op == bku2::ActionOp::SessionList.as_u16() => {
                    let rep = match self
                        .list(None)
                        .and_then(|v| Ok(binary::from_header(&v)?.encode_body()?))
                    {
                        Ok(bytes) => bku2::Reply::ok(act.seq, act.trace_id, 0, Some(bytes)),
                        Err(e) => {
                            bku2::Reply::err(act.seq, act.trace_id, 0, "LIST_ERROR", e.to_string())
                        }
                    };
                    let _ = out_sched.0.lock().unwrap().enqueue(&bku2::Frame::Reply(rep));
                    out_sched.1.notify_one();
                    continue;
                }
                bku2::Frame::Action(act)
                    if !control
                        && bku2::ActionOp::from_u16(act.op)
                            .is_some_and(bku2::ActionOp::requires_control) =>
                {
                    let rep = bku2::Reply::err(
                        act.seq,
                        act.trace_id,
                        0,
                        "PERMISSION_DENIED",
                        "control.sock capability required",
                    );
                    let _ = out_sched.0.lock().unwrap().enqueue(&bku2::Frame::Reply(rep));
                    out_sched.1.notify_one();
                    continue;
                }
                _ => {}
            }

            if let Some((ref mut up_write, _)) = upstream {
                let mut tmp = bku2::PriorityScheduler::new();
                tmp.enqueue_with_prio(&inb.frame, inb.prio, None)?;
                let mut failed = false;
                while let Some(ch) = tmp.pop_next_chunk()? {
                    if ch.write_to(up_write).is_err() {
                        failed = true;
                        break;
                    }
                }
                if failed {
                    break;
                }
            } else if let bku2::Frame::Action(act) = &inb.frame {
                let rep = bku2::Reply::err(
                    act.seq,
                    act.trace_id,
                    0,
                    "NO_SESSION",
                    "no local session bound on BKU2 broker route",
                );
                let _ = out_sched.0.lock().unwrap().enqueue(&bku2::Frame::Reply(rep));
                out_sched.1.notify_one();
            }
        }

        if let Some((up_sock, handle)) = upstream {
            transport::interrupt(&up_sock, std::net::Shutdown::Both);
            let _ = handle.join();
        }
        out_done.store(true, std::sync::atomic::Ordering::Release);
        out_sched.1.notify_all();
        let _ = writer_handle.join();
        Ok(())
    }

    async fn serve_bku2_quic(
        &self,
        mut send: SendStream,
        mut recv: RecvStream,
        id: EndpointId,
        channels: Arc<ChannelLimiter>,
        opening: tokio::sync::OwnedSemaphorePermit,
    ) -> Result<()> {
        use ba_ui_rpc::bku2;
        use std::collections::HashSet;
        use std::sync::Mutex;

        let _perf = ba_core::perf_ring::SpanGuard::start(
            ba_core::perf_ring::kinds::FARM_QUIC_STREAM,
            0,
            0,
        );

        let mut asm = bku2::ChunkAssembler::new();
        let Some(first_inb) = timeout(OPEN, read_bku2_frame_quic(&mut recv, &mut asm)).await?? else {
            return Ok(());
        };
        drop(opening);

        let bku2::Frame::Hello(client_hello) = first_inb.frame else {
            anyhow::bail!("expected BKU2 Hello on QUIC stream");
        };
        client_hello.validate_version_and_schema()?;

        let _slot = channels.ui(StreamClass::Interactive)?;
        ensure!(self.peers.admitted(id) && !channels.revoked(), "denied");

        let default_session = if client_hello.auth_cap.is_empty() {
            None
        } else {
            let s = std::str::from_utf8(&client_hello.auth_cap)
                .context("invalid session UTF-8 in QUIC BKU2 Hello")?
                .trim();
            (!s.is_empty()).then(|| s.to_owned())
        };

        let negotiated_caps = client_hello.caps & bku2::ALL_REMOTE_CAPS;
        let out_sched = Arc::new(Mutex::new(bku2::PriorityScheduler::new()));
        let out_notify = Arc::new(tokio::sync::Notify::new());
        let cancelled = Arc::new(Mutex::new(HashSet::<u64>::new()));

        {
            let mut g = out_sched.lock().unwrap();
            g.enqueue(&bku2::Frame::Hello(bku2::Hello {
                proto: bku2::PROTO_VERSION,
                schema_hash: bku2::SCHEMA_HASH,
                caps: negotiated_caps,
                inline_limit: bku2::DEFAULT_INLINE_LIMIT,
                credit_bytes: bku2::DEFAULT_CREDIT_BYTES,
                auth_cap: Vec::new(),
            }))?;
            out_notify.notify_one();
        }

        let writer_sched = Arc::clone(&out_sched);
        let writer_notify = Arc::clone(&out_notify);
        let writer_channels = Arc::clone(&channels);
        let writer_peers = self.peers.clone();
        let writer_stopping = self.stopping.clone();
        let writer_done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let writer_done_flag = Arc::clone(&writer_done);

        let quic_writer = tokio::spawn(async move {
            let mut last_class = None;
            loop {
                let next_chunk = {
                    let mut g = writer_sched.lock().unwrap();
                    g.pop_next_chunk()?
                };
                let Some(chunk) = next_chunk else {
                    if writer_done_flag.load(std::sync::atomic::Ordering::Acquire) {
                        break;
                    }
                    tokio::select! {
                        biased;
                        _ = writer_stopping.cancelled() => break,
                        _ = send.stopped() => break,
                        _ = writer_notify.notified() => continue,
                    }
                };
                if writer_channels.revoked() || !writer_peers.admitted(id) {
                    let _ = send.reset(2u32.into());
                    anyhow::bail!("revoked");
                }
                let class = bku2_prio_to_stream_class(chunk.header.prio);
                if last_class != Some(class) {
                    class.apply(&send)?;
                    last_class = Some(class);
                }
                let hdr_bytes = chunk.header.to_bytes()?;
                timeout(OPEN, async {
                    send.write_all(&hdr_bytes).await?;
                    send.write_all(&chunk.payload).await
                })
                .await??;
                tokio::task::yield_now().await;
            }
            let _ = send.finish();
            let _ = timeout(OPEN, send.stopped()).await;
            Ok::<_, anyhow::Error>(())
        });

        let mut upstream: Option<(Arc<Stream>, tokio::task::JoinHandle<()>)> = None;
        let bind_session = |sess: String,
                            up_slot: &mut Option<(Arc<Stream>, tokio::task::JoinHandle<()>)>|
         -> Result<bool> {
            if up_slot.is_some() {
                return Ok(true);
            }
            if !self.allowed(id, &sess) {
                return Ok(false);
            }
            let root = self.root.clone();
            let sock = Arc::new(open_local_bku2_upstream(&root, &sess)?);
            let mut read_clone = sock.try_clone()?;
            let sched_c = Arc::clone(&out_sched);
            let notify_c = Arc::clone(&out_notify);
            let cancelled_c = Arc::clone(&cancelled);
            let reader_task = tokio::task::spawn_blocking(move || {
                let mut u_asm = bku2::ChunkAssembler::new();
                while let Ok(Some((hdr, payload))) = bku2::read_chunk_plain(&mut read_clone) {
                    #[cfg(unix)]
                    let res = u_asm.push_chunk(hdr, &payload, None);
                    #[cfg(not(unix))]
                    let res = u_asm.push_chunk(hdr, &payload);
                    match res {
                        Ok(Some(inb)) => {
                            let req_id = match &inb.frame {
                                bku2::Frame::BlobData(b) => Some(b.req_id),
                                _ => None,
                            };
                            if let Some(rid) = req_id
                                && cancelled_c.lock().unwrap().contains(&rid)
                            {
                                continue;
                            }
                            let _ =
                                sched_c.lock().unwrap().enqueue_with_prio(&inb.frame, inb.prio, req_id);
                            notify_c.notify_one();
                        }
                        Ok(None) => {}
                        Err(_) => break,
                    }
                }
            });
            *up_slot = Some((sock, reader_task));
            Ok(true)
        };

        if let Some(ref s) = default_session {
            let sess_clone = s.clone();
            let root_clone = self.root.clone();
            if self.allowed(id, &sess_clone)
                && let Ok(Ok(sock)) = tokio::task::spawn_blocking(move || {
                    open_local_bku2_upstream(&root_clone, &sess_clone)
                })
                .await
            {
                let sock = Arc::new(sock);
                let mut read_clone = sock.try_clone()?;
                let sched_c = Arc::clone(&out_sched);
                let notify_c = Arc::clone(&out_notify);
                let cancelled_c = Arc::clone(&cancelled);
                let reader_task = tokio::task::spawn_blocking(move || {
                    let mut u_asm = bku2::ChunkAssembler::new();
                    while let Ok(Some((hdr, payload))) = bku2::read_chunk_plain(&mut read_clone) {
                        #[cfg(unix)]
                        let res = u_asm.push_chunk(hdr, &payload, None);
                        #[cfg(not(unix))]
                        let res = u_asm.push_chunk(hdr, &payload);
                        if let Ok(Some(inb)) = res {
                            let req_id = match &inb.frame {
                                bku2::Frame::BlobData(b) => Some(b.req_id),
                                _ => None,
                            };
                            if let Some(rid) = req_id
                                && cancelled_c.lock().unwrap().contains(&rid)
                            {
                                continue;
                            }
                            let _ = sched_c.lock().unwrap().enqueue_with_prio(
                                &inb.frame,
                                inb.prio,
                                req_id,
                            );
                            notify_c.notify_one();
                        }
                    }
                });
                upstream = Some((sock, reader_task));
            }
        }

        loop {
            let next_inb = tokio::select! {
                biased;
                _ = self.stopping.cancelled() => break,
                res = read_bku2_frame_quic(&mut recv, &mut asm) => match res? {
                    Some(f) => f,
                    None => break,
                },
            };
            if channels.revoked() || !self.peers.admitted(id) {
                break;
            }

            match &next_inb.frame {
                bku2::Frame::Control(bku2::Control::Cancel { req_id }) => {
                    cancelled.lock().unwrap().insert(*req_id);
                    out_sched.lock().unwrap().cancel_request(*req_id);
                    out_notify.notify_one();
                }
                bku2::Frame::Control(bku2::Control::Subscribe { topic, subject, .. })
                    if *topic != bku2::Topic::FarmWatch && upstream.is_none() && !subject.is_empty() =>
                {
                    let sess = subject.split(':').next().unwrap_or(subject).to_owned();
                    let _ = bind_session(sess, &mut upstream);
                }
                bku2::Frame::Action(act) if act.op == bku2::ActionOp::SessionList.as_u16() => {
                    let svc = self.clone();
                    let ro = !self.controls_session(id);
                    let view_res = tokio::task::spawn_blocking(move || svc.list(Some(id))).await?;
                    let rep = match view_res.and_then(|mut view| {
                        if let Some(entries) = view["entries"].as_array_mut() {
                            for entry in entries {
                                entry["readonly"] = ro.into();
                            }
                        }
                        Ok(binary::from_header(&view)?.encode_body()?)
                    }) {
                        Ok(bytes) => bku2::Reply::ok(act.seq, act.trace_id, 0, Some(bytes)),
                        Err(e) => {
                            bku2::Reply::err(act.seq, act.trace_id, 0, "LIST_ERROR", e.to_string())
                        }
                    };
                    out_sched.lock().unwrap().enqueue(&bku2::Frame::Reply(rep))?;
                    out_notify.notify_one();
                    continue;
                }
                bku2::Frame::Action(act)
                    if bku2::ActionOp::from_u16(act.op)
                        .is_some_and(bku2::ActionOp::requires_control)
                        && !self.controls_session(id) =>
                {
                    let rep = bku2::Reply::err(
                        act.seq,
                        act.trace_id,
                        0,
                        "PERMISSION_DENIED",
                        "peer lacks control grant for mutating BKU2 Action",
                    );
                    out_sched.lock().unwrap().enqueue(&bku2::Frame::Reply(rep))?;
                    out_notify.notify_one();
                    continue;
                }
                bku2::Frame::GetBlobs(gb) if upstream.is_none() => {
                    // Without a bound session, emit `Missing` unless `req_id` was cancelled!
                    let prio = if gb.prio == 0 { bku2::PRIO_BULK } else { gb.prio };
                    for item in &gb.items {
                        if cancelled.lock().unwrap().contains(&gb.req_id) {
                            break;
                        }
                        let miss = bku2::Frame::BlobData(bku2::BlobData {
                            req_id: gb.req_id,
                            hash: item.hash,
                            offset: item.offset,
                            total_len: 0,
                            encoding: 0,
                            payload: bku2::BlobPayload::Missing,
                        });
                        out_sched
                            .lock()
                            .unwrap()
                            .enqueue_with_prio(&miss, prio, Some(gb.req_id))?;
                    }
                    out_notify.notify_one();
                    continue;
                }
                _ => {}
            }

            if let Some((ref up_sock, _)) = upstream {
                let sock_c = Arc::clone(up_sock);
                let frame_c = next_inb.frame.clone();
                let prio_c = next_inb.prio;
                let write_res = tokio::task::spawn_blocking(move || -> std::io::Result<()> {
                    let mut w = sock_c.as_ref();
                    let mut tmp = bku2::PriorityScheduler::new();
                    tmp.enqueue_with_prio(&frame_c, prio_c, None)?;
                    while let Some(ch) = tmp.pop_next_chunk()? {
                        ch.write_to(&mut w)?;
                    }
                    Ok(())
                })
                .await?;
                if write_res.is_err() {
                    break;
                }
            } else if let bku2::Frame::Action(act) = &next_inb.frame {
                let rep = bku2::Reply::err(
                    act.seq,
                    act.trace_id,
                    0,
                    "PERMISSION_DENIED",
                    "session unavailable or peer denied",
                );
                out_sched.lock().unwrap().enqueue(&bku2::Frame::Reply(rep))?;
                out_notify.notify_one();
            }
        }

        if let Some((up_sock, handle)) = upstream {
            transport::interrupt(&up_sock, std::net::Shutdown::Both);
            let _ = handle.await;
        }
        writer_done.store(true, std::sync::atomic::Ordering::Release);
        out_notify.notify_one();
        let _ = quic_writer.await;
        Ok(())
    }
}

/// Dropping an unfinished QUIC sender implicitly sends FIN. Reset instead
/// on a failed local read, short body or failed authorization check.
async fn forward(
    send: &mut SendStream,
    source: LocalSource,
    bridge: bool,
    allowed: impl Fn() -> bool,
) -> Result<()> {
    let result: Result<()> = async {
        // Keep the local read interruptible even if the entire link task
        // is cancelled. Translate only metadata for legacy local clients.
        let mut buffer = vec![0; 65536];
        let mut remaining = 0;
        loop {
            let socket = source.0.clone();
            let read = tokio::task::spawn_blocking(move || {
                let mut input = socket.as_ref();
                if bridge && remaining == 0 {
                    let Some(header) =
                        ba_protocol::read_frame_with_limit::<_, Value>(&mut input, HEADER)?
                    else {
                        return Ok::<_, std::io::Error>((buffer, 0, 0));
                    };
                    let n = ba_protocol::watch::Frame::lengths(&header)?
                        .into_iter()
                        .sum();
                    let prefix = binary::bridge::prefix(&header)?;
                    let len = prefix.len();
                    return Ok((prefix, len, n));
                }
                let size = if bridge { remaining.min(65536) } else { 65536 };
                buffer.resize(size, 0);
                let n = input.read(&mut buffer)?;
                Ok((buffer, n, remaining.saturating_sub(n)))
            });
            let (bytes, n, left) = tokio::select! {
                result=read=>result??,
                _=send.stopped()=>return Ok(())
            };
            remaining = left;
            if n == 0 {
                if remaining != 0 {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "truncated session payload",
                    )
                    .into());
                }
                return Ok(());
            }
            ensure!(allowed(), "revoked");
            timeout(OPEN, send.write_all(&bytes[..n])).await??;
            buffer = bytes;
        }
    }
    .await;
    if result.is_err() {
        let _ = send.reset(1u32.into());
    }
    result
}

struct LocalSource(Arc<Stream>);
impl Drop for LocalSource {
    fn drop(&mut self) {
        transport::interrupt(&self.0, std::net::Shutdown::Both);
    }
}

/// Runs only on the bounded local client threads. QUIC reads are cancel-safe.
struct RemoteReader<'a> {
    recv: ba_farm::iroh::endpoint::RecvStream,
    rt: &'a Handle,
    client: &'a Stream,
    peers: &'a Peers,
    pairing: &'a ChannelLimiter,
    stopping: &'a ba_farm::CancellationToken,
    id: EndpointId,
}

impl Read for RemoteReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let start = std::time::Instant::now();
        while start.elapsed() < Duration::from_secs(40)
            && !self.stopping.is_cancelled()
            && !crate::server::peer_closed(self.client)
            && self.peers.admitted(self.id)
            && !self.pairing.revoked()
        {
            let result = self
                .rt
                .block_on(async { timeout(RECLAIM, self.recv.read(buf)).await });
            if let Ok(n) = result
                && self.peers.admitted(self.id)
                && !self.pairing.revoked()
            {
                return Ok(n.map_err(std::io::Error::other)?.unwrap_or(0));
            }
        }
        Err(std::io::ErrorKind::ConnectionAborted.into())
    }
}

impl Drop for RemoteReader<'_> {
    fn drop(&mut self) {
        // Explicitly stop the remote stream so its Feed permit is reclaimed
        // before the local proxy thread finishes tearing down.
        let _ = self.recv.stop(0u32.into());
    }
}

impl ProtocolHandler for Service {
    async fn accept(&self, conn: Connection) -> Result<(), AcceptError> {
        let id = conn.remote_id();
        let channels = self.peers.incoming(&conn);
        if let Err(error) = &channels
            && !matches!(
                conn.alpn(),
                ba_farm::wire::ALPN | ba_farm::wire::METERED_ALPN
            )
        {
            if is_busy(error) {
                conn.close(1u32.into(), b"busy");
            } else {
                conn.close(2u32.into(), b"denied");
            }
            return Ok(());
        }
        let slots = Arc::new(ClientSlots::default());
        let mut tasks = tokio::task::JoinSet::new();
        loop {
            tokio::select! {
                biased;
                _ = tasks.join_next(), if !tasks.is_empty() => {},
                streams = conn.accept_bi() => {
                    let Ok((mut send, mut recv)) = streams else { break };
                    // An optional service cannot close the shared render link.
                    // Drain denied requests without spawning or reading a body.
                    let Ok(channels) = &channels else {
                        let _ = recv.stop(2u32.into());
                        let _ = send.reset(2u32.into());
                        continue;
                    };
                    // Never queue behind a watch or wait for a partial request
                    // in the accept loop. Reject only the excess stream.
                    let Ok(slot) = self.incoming.clone().try_acquire_owned() else {
                        let _ = recv.stop(2u32.into());
                        let _ = send.reset(2u32.into());
                        continue;
                    };
                    let Ok(opening) = channels.opening() else {
                        let _ = recv.stop(2u32.into());
                        let _ = send.reset(2u32.into());
                        continue;
                    };
                    let service = self.clone();
                    let peer = channels.clone();
                    let slots=slots.clone();
                    tasks.spawn(async move {
                        let _slot = slot;
                        let _ = service.serve(send, recv, id, peer,slots, opening).await;
                    });
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_farm::{
        endpoint::Network,
        iroh::{SecretKey, protocol::Router},
        trust::{Role, Trust},
    };
    use serde_json::json;
    use std::sync::Mutex;

    #[tokio::test]
    async fn truncated_png_never_consumes_an_error_frame() -> Result<()> {
        truncated_preview(false).await
    }
    #[tokio::test]
    async fn truncated_binary_never_consumes_an_error_frame() -> Result<()> {
        truncated_preview(true).await
    }

    async fn truncated_preview(is_binary: bool) -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut trust = Trust::open(&dir.path().join("worker"), Role::Worker)?;
        let net = Network {
            loopback: true,
            ..Default::default()
        };
        let server = net.bind(SecretKey::from_bytes(&ba_farm::random())).await?;
        server.set_alpns(vec![ALPN.to_vec()]);
        trust.pin(net.address(&server)?)?;
        trust.paired(server.id())?;
        let client = net.bind(trust.key()).await?;
        let service = Service::new(
            dir.path().into(),
            Peers::worker(Arc::new(Mutex::new(trust)), net),
        );
        let (mut read, mut write) = transport::pair()?;
        let query = Query::Preview {
            session: "shot".into(),
            samples: 4,
        };
        let call = binary::Call::Preview {
            session: "shot".into(),
            width: 640,
            height: 360,
            camera: None,
        };
        if is_binary {
            use std::io::Write;
            read.write_all(&call.request(42, None, Some(&server.id().to_string()))?)?;
        } else {
            ba_protocol::write_frame(&mut read, &query.request(Some(server.id().to_string())))?;
        }
        let rt = Handle::current();
        let proxy = tokio::task::spawn_blocking(move || {
            service.answer(&mut write, client, &rt, &BTreeMap::new(), false)
        });
        let conn = timeout(OPEN, server.accept())
            .await?
            .context("no client")?
            .await?;
        let (mut tx, mut rx) = conn.accept_bi().await?;
        let request = rx.read_to_end(LIMIT).await?;
        let mut bytes = if is_binary {
            assert_eq!(request, call.request(42, None, None)?);
            binary::Response::Preview { mime: 0 }.prefix(42, 12)?
        } else {
            assert_eq!(request, binary::bridge::request(&query)?);
            binary::bridge::prefix(&json!({"png_bytes":12}))?
        };
        bytes.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        tx.write_all(&bytes).await?;
        tx.finish()?;
        timeout(OPEN, proxy).await??;
        let error = if is_binary {
            binary::Frame::read(&mut read, 42).err()
        } else {
            ba_protocol::watch::Frame::read(&mut read).err()
        };
        assert_eq!(
            error.expect("truncated PNG accepted").kind(),
            std::io::ErrorKind::UnexpectedEof
        );
        server.close().await;
        Ok(())
    }

    #[tokio::test]
    async fn only_completed_pairings_can_read_over_quic() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let trust = Trust::open(&dir.path().join("trust"), Role::Worker)?;
        let net = Network {
            loopback: true,
            ..Default::default()
        };
        let server = net.bind(trust.key()).await?;
        let addr = net.address(&server)?;
        let client = net.bind(SecretKey::from_bytes(&ba_farm::random())).await?;
        let trust = Arc::new(Mutex::new(trust));
        let service = Service::new(dir.path().into(), Peers::worker(trust.clone(), net));
        let router = service.register(Router::builder(server)).spawn();
        let list = || async {
            let conn = client.connect(addr.clone(), ALPN).await?;
            let (mut tx, mut rx) = conn.open_bi().await?;
            tx.write_all(&binary::bridge::request(&Query::List {})?)
                .await?;
            tx.finish()?;
            let bytes = rx.read_to_end(HEADER).await?;
            let view = binary::bridge::read(&mut &bytes[..])?;
            Ok::<_, anyhow::Error>(view)
        };
        assert!(timeout(OPEN, list()).await?.is_err());
        let id = client.id();
        trust.lock().unwrap().pin(net.address(&client)?)?;
        assert!(timeout(OPEN, list()).await?.is_err());
        trust.lock().unwrap().paired(id)?;
        assert_eq!(timeout(OPEN, list()).await??["sessions"], json!([]));
        assert!(trust.lock().unwrap().revoke(&id.to_string())?);
        assert!(timeout(OPEN, list()).await?.is_err());
        router.shutdown().await?;
        client.close().await;
        Ok(())
    }
}

#[cfg(test)]
mod limits;
#[cfg(test)]
mod multiplex;
