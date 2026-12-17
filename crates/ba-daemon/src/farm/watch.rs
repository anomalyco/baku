//! One closed RPC vocabulary, never a tunnel to the daemon or broker admin.
//! QUIC carries a single typed query, then only the response flows back.
use super::ipc;
use crate::observe::Reply;
use anyhow::{Context, Result, ensure};
use ba_farm::{
    iroh::{
        Endpoint, EndpointId,
        endpoint::Connection,
        protocol::{AcceptError, ProtocolHandler, RouterBuilder},
    },
    watch::Peers,
};
use ba_protocol::{
    transport::{self, Stream},
    watch::{ALPN, HEADER, Query},
    write_frame_with_limit,
};
use ba_supervisor::{farm, logical, session};
use ba_ui_rpc::binary;
use serde_json::Value;
use std::{collections::BTreeMap, io::Read, path::PathBuf, sync::Arc, time::Duration};
use tokio::{runtime::Handle, sync::Semaphore, time::timeout};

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
            Self::Legacy(q) => q.requires_control(),
            Self::Binary(_, q) => q.requires_control(),
        }
    }
    fn open(&self, root: &std::path::Path) -> std::io::Result<Stream> {
        match self {
            Self::Legacy(q) => session::observe(root, q),
            Self::Binary(id, q) => binary::connect(root, None, *id, q),
        }
    }
    fn request(&self) -> Result<Vec<u8>> {
        Ok(match self {
            Self::Legacy(q) => serde_json::to_vec(q)?,
            Self::Binary(id, q) => q.request(*id, None, None)?,
        })
    }
    fn response(&self, header: &Value) -> Result<Vec<u8>> {
        match self {
            Self::Binary(id, _) => Ok(binary::from_header(header)?.prefix(*id, 0)?),
            Self::Legacy(_) => {
                let mut bytes = vec![];
                write_frame_with_limit(&mut bytes, header, HEADER)?;
                Ok(bytes)
            }
        }
    }
    fn remote(bytes: &[u8]) -> Result<Self> {
        let mut input = bytes;
        if binary::detect(&mut input)? == binary::Preface::Binary {
            let r = binary::Request::read(&mut input, LIMIT)?;
            ensure!(
                input.is_empty() && r.peer.is_none() && r.token.is_none(),
                "invalid route"
            );
            Ok(Self::Binary(r.id, r.call))
        } else {
            let q: Query = serde_json::from_slice(bytes)?;
            ensure!(q.valid(), "invalid query");
            Ok(Self::Legacy(q))
        }
    }
    fn local(reply: &mut Reply<'_>) -> Result<(Option<String>, Self)> {
        match binary::detect(&mut reply.socket)? {
            binary::Preface::Eof => anyhow::bail!("closed"),
            binary::Preface::Legacy(prefix) => {
                let req = ba_protocol::read_frame_with_limit(
                    &mut prefix.as_slice().chain(reply.socket),
                    LIMIT,
                )?
                .context("closed")?;
                let (peer, q) = Query::parse(req, None)?;
                Ok((peer, Self::Legacy(q)))
            }
            binary::Preface::Binary => {
                reply.binary = Some(0);
                let r = binary::Request::read(&mut reply.socket, LIMIT - 16)?;
                reply.binary = Some(r.id);
                ensure!(r.token.is_none(), "invalid route");
                Ok((r.peer, Self::Binary(r.id, r.call)))
            }
        }
    }
    fn relay(&self, reply: &mut Reply<'_>, source: &mut impl Read) -> Result<()> {
        match self {
            Self::Legacy(q) => Service::relay(reply, source, q.continuous()),
            Self::Binary(id, q) => {
                let mut source = std::io::BufReader::new(source);
                loop {
                    let meta = binary::Metadata::read(&mut source, *id)?;
                    let op = meta.response.op();
                    ensure!(q.accepts(op), "unexpected response");
                    reply.send(|mut socket| meta.relay(*id, &mut source, &mut socket))?;
                    if op == 0x80 || (op != 0x81 && !matches!(q, binary::Call::Watch { .. })) {
                        return Ok(());
                    }
                }
            }
        }
    }
}

#[derive(Clone)]
pub(super) struct Service {
    root: PathBuf,
    peers: Peers,
    control: ba_farm::watch::ControlGrants,
    incoming: Arc<Semaphore>,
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
            incoming: Arc::new(Semaphore::new(4)),
        }
    }
    pub fn with_control(mut self, control: ba_farm::watch::ControlGrants) -> Self {
        self.control = control;
        self
    }

    pub fn register(self, r: RouterBuilder) -> RouterBuilder {
        r.accept(ALPN, self)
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
        self.peers.allowed(peer, generation)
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
    pub fn proxy(self, endpoint: Endpoint, names: BTreeMap<String, String>) -> Result<()> {
        let watch = ipc::Listener::bind(farm::watch_path(&self.root), ba_farm::random())?;
        let control = ipc::Listener::bind(farm::control_path(&self.root), ba_farm::random())?;
        let names = Arc::new(names);
        self.clone()
            .listen(watch, false, endpoint.clone(), names.clone());
        self.listen(control, true, endpoint, names);
        Ok(())
    }

    fn listen(
        self,
        listener: ipc::Listener,
        control: bool,
        endpoint: Endpoint,
        names: Arc<BTreeMap<String, String>>,
    ) {
        let slots = Arc::new(Semaphore::new(8));
        let rt = Handle::current();
        std::thread::spawn(move || {
            loop {
                let Ok(mut stream) = listener.accept() else {
                    continue;
                };
                let Ok(slot) = slots.clone().try_acquire_owned() else {
                    continue;
                };
                let (service, ep, rt, names) =
                    (self.clone(), endpoint.clone(), rt.clone(), names.clone());
                std::thread::spawn(move || {
                    let _slot = slot;
                    service.answer(&mut stream, ep, &rt, &names, control);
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
        if self.client(&mut reply, ep, rt, names, control).is_err() {
            reply.fail("session unavailable or peer denied");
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
        let (peer, q) = Routed::local(reply)?;
        if q.requires_control() && !control {
            reply.fail("PERMISSION_DENIED");
            return Ok(());
        }
        let Some(peer) = peer else {
            if q.session().is_none() {
                reply.message(&self.list(None)?)?;
            } else {
                q.relay(reply, &mut q.open(&self.root)?)?;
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
        let addr = self.peers.resolve(peer)?;
        let id = addr.id;
        let request = q.request()?;
        ensure!(request.len() <= LIMIT, "oversize request");
        let (conn, recv) = rt.block_on(async {
            timeout(OPEN, async {
                let conn = ep.connect(addr, ALPN).await?;
                ensure!(
                    conn.remote_id() == id && conn.alpn() == ALPN && self.peers.admitted(id),
                    "peer denied"
                );
                let (mut send, recv) = conn.open_bi().await?;
                send.write_all(&request).await?;
                send.finish()?;
                Ok::<_, anyhow::Error>((conn, recv))
            })
            .await?
        })?;
        // Validate untrusted lengths here too: a native local consumer may
        // rely on the broker's bounds. Never buffer a whole scene in the proxy.
        let mut source = RemoteReader {
            recv,
            rt,
            client: reply.socket,
            peers: &self.peers,
            id,
        };
        let result = q.relay(reply, &mut source);
        conn.close(0u32.into(), b"done");
        result
    }

    fn relay(reply: &mut Reply<'_>, source: &mut impl Read, continuous: bool) -> Result<()> {
        while let Some(header) = ba_protocol::read_frame_with_limit::<_, Value>(source, HEADER)? {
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

    async fn serve(&self, conn: &Connection, id: EndpointId) -> Result<()> {
        let (mut send, mut recv) = timeout(OPEN, conn.accept_bi()).await??;
        let bytes = timeout(OPEN, recv.read_to_end(LIMIT)).await??;
        let query = Routed::remote(&bytes)?;
        ensure!(self.peers.admitted(id), "denied");
        if let Some(name) = query.session() {
            if !self.allowed(id, name) || query.requires_control() && !self.control.contains(id) {
                let bytes = query.response(&serde_json::json!({"error":"PERMISSION_DENIED"}))?;
                timeout(OPEN, send.write_all(&bytes)).await??;
                send.finish()?;
                timeout(OPEN, send.stopped()).await??;
                return Ok(());
            }
            let source = Arc::new(query.open(&self.root)?);
            // A stopped QUIC stream interrupts the blocking local read too.
            let mut buffer = vec![0; 65536];
            loop {
                let socket = source.clone();
                let read = tokio::task::spawn_blocking(move || {
                    let n = socket.as_ref().read(&mut buffer)?;
                    Ok::<_, std::io::Error>((buffer, n))
                });
                let (bytes, n) = tokio::select! {
                    result=read=>result??,
                    _=send.stopped()=>{
                        transport::interrupt(&source,std::net::Shutdown::Both);
                        return Ok(())
                    }
                };
                if n == 0 {
                    break;
                }
                ensure!(
                    self.allowed(id, name)
                        && (!query.requires_control() || self.control.contains(id)),
                    "revoked"
                );
                timeout(OPEN, send.write_all(&bytes[..n])).await??;
                buffer = bytes;
            }
        } else {
            let svc = self.clone();
            let mut view = tokio::task::spawn_blocking(move || svc.list(Some(id))).await??;
            if let Routed::Binary(..) = query {
                for entry in view["entries"].as_array_mut().context("invalid view")? {
                    entry["readonly"] = (!self.control.contains(id)).into();
                }
            }
            let bytes = query.response(&view)?;
            ensure!(self.peers.admitted(id), "revoked");
            timeout(OPEN, send.write_all(&bytes)).await??;
        }
        send.finish()?;
        timeout(OPEN, send.stopped()).await??;
        Ok(())
    }
}

/// Runs only on the bounded local client threads. QUIC reads are cancel-safe.
struct RemoteReader<'a> {
    recv: ba_farm::iroh::endpoint::RecvStream,
    rt: &'a Handle,
    client: &'a Stream,
    peers: &'a Peers,
    id: EndpointId,
}

impl Read for RemoteReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let start = std::time::Instant::now();
        while start.elapsed() < Duration::from_secs(40)
            && !crate::server::peer_closed(self.client)
            && self.peers.admitted(self.id)
        {
            let result = self
                .rt
                .block_on(async { timeout(Duration::from_millis(250), self.recv.read(buf)).await });
            if let Ok(n) = result
                && self.peers.admitted(self.id)
            {
                return Ok(n.map_err(std::io::Error::other)?.unwrap_or(0));
            }
        }
        Err(std::io::ErrorKind::ConnectionAborted.into())
    }
}

impl ProtocolHandler for Service {
    async fn accept(&self, conn: Connection) -> Result<(), AcceptError> {
        let id = conn.remote_id();
        if !self.peers.admitted(id) {
            conn.close(2u32.into(), b"denied");
            return Ok(());
        }
        let Ok(_slot) = self.incoming.try_acquire() else {
            conn.close(3u32.into(), b"busy");
            return Ok(());
        };
        if self.serve(&conn, id).await.is_err() {
            conn.close(2u32.into(), b"denied");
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
            ba_protocol::encode_frame(&json!({"png_bytes":12}))?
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
            tx.write_all(&serde_json::to_vec(&Query::List {})?).await?;
            tx.finish()?;
            let bytes = rx.read_to_end(HEADER).await?;
            let view: Value = ba_protocol::read_frame(&mut &bytes[..])?.context("denied")?;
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
