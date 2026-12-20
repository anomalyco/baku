//! BKU1 over one authenticated iroh bidirectional QUIC stream per call.
//! A bounded length-prefixed grant precedes the unchanged live request.
//! The client FIN delimits the request; server FIN ends the response stream.
#![forbid(unsafe_code)]
mod capability;
mod cas;
mod dispatch;
pub use capability::{Grant, Right};
pub use cas::{SlabCache, SlabScene};

use anyhow::{Context, Result, bail, ensure};
use ba_core::Session;
use ba_ui_rpc::live::{self, Call, Event, Reply, Request};
use iroh::{
    Endpoint, EndpointAddr, EndpointId,
    endpoint::{Connection, RecvStream, SendStream},
};
use std::{collections::BTreeMap, sync::Arc, time::Duration};
use tokio::{sync::Semaphore, task::JoinSet, time::timeout};

pub const ALPN: &[u8] = b"baku/live/1";
const MAX_GRANT: usize = 8192;
const OPEN: Duration = Duration::from_secs(10);
const CALL: Duration = Duration::from_secs(60);

/// Owns a dedicated endpoint. Dropping the host cancels the accept loop
/// and all its connection/stream tasks; shutdown also waits for close.
pub struct RemoteServer {
    endpoint: Endpoint,
    task: tokio::task::JoinHandle<()>,
}

struct Host {
    sessions: BTreeMap<String, Arc<Session>>,
    issuer: EndpointId,
    readers: Semaphore,
    subscriptions: Semaphore,
    unary: Semaphore,
}

impl RemoteServer {
    pub fn start(
        endpoint: Endpoint,
        sessions: impl IntoIterator<Item = (String, Arc<Session>)>,
    ) -> Result<Self> {
        let runtime = tokio::runtime::Handle::try_current()?;
        let mut registry = BTreeMap::new();
        for (name, session) in sessions {
            ensure!(
                !name.is_empty() && name.len() <= 255 && !name.contains('\0'),
                "invalid session"
            );
            ensure!(
                registry.insert(name, session).is_none(),
                "duplicate session"
            );
        }
        endpoint.set_alpns(vec![ALPN.to_vec()]);
        let host = Arc::new(Host {
            sessions: registry,
            issuer: endpoint.id(),
            readers: Semaphore::new(32),
            subscriptions: Semaphore::new(128),
            unary: Semaphore::new(32),
        });
        let listener = endpoint.clone();
        let task = runtime.spawn(async move {
            let mut clients = JoinSet::new();
            while let Some(incoming) = listener.accept().await {
                while clients.try_join_next().is_some() {}
                if clients.len() >= 64 {
                    incoming.refuse();
                    continue;
                }
                let host = host.clone();
                clients.spawn(async move {
                    if let Ok(Ok(conn)) = timeout(OPEN, async { incoming.await }).await
                        && conn.alpn() == ALPN
                    {
                        host.serve(conn).await;
                    }
                });
            }
            clients.shutdown().await;
        });
        Ok(Self { endpoint, task })
    }

    pub async fn shutdown(mut self) -> Result<()> {
        self.endpoint.close().await;
        (&mut self.task).await?;
        Ok(())
    }
}
impl Drop for RemoteServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

// Verification is per authenticated QUIC connection. Remember just the
// last exact signed token for this peer. Expiry and operation scope are
// checked for every stream, including hits.
struct PeerGrant {
    peer: EndpointId,
    watches: Semaphore,
    last: std::sync::Mutex<Option<(Vec<u8>, Arc<Grant>)>>,
}

impl PeerGrant {
    fn verify(&self, token: Vec<u8>, issuer: EndpointId) -> Result<Arc<Grant>> {
        if let Some((previous, grant)) = &*self.last.lock().unwrap()
            && *previous == token
        {
            grant.remaining()?;
            return Ok(grant.clone());
        }
        let grant = Arc::new(Grant::verify(&token, issuer, self.peer)?);
        *self.last.lock().unwrap() = Some((token, grant.clone()));
        Ok(grant)
    }
}

impl Host {
    async fn serve(self: Arc<Self>, conn: Connection) {
        let grants = Arc::new(PeerGrant {
            peer: conn.remote_id(),
            watches: Semaphore::new(32),
            last: std::sync::Mutex::new(None),
        });
        // Before admission there is exactly one opener, no global permit
        // and a single deadline covering both accept and authentication.
        let first = timeout(OPEN, async {
            let (send, recv) = conn.accept_bi().await?;
            let (grant, req) = self.request(&grants, recv).await?;
            Ok::<_, anyhow::Error>((send, grant, req))
        })
        .await;
        let Ok(Ok((send, grant, req))) = first else {
            conn.close(1u32.into(), b"grant required");
            return;
        };
        let mut streams = JoinSet::new();
        streams.spawn(self.clone().exchange(grants.clone(), grant, req, send));
        loop {
            while streams.try_join_next().is_some() {}
            // Backpressure the connection rather than resetting valid calls.
            if streams.len() >= 64 {
                tokio::select! {
                    _=conn.closed()=>break,
                    _=streams.join_next()=>continue,
                }
            }
            let Ok((send, recv)) = conn.accept_bi().await else {
                break;
            };
            let host = self.clone();
            let grants = grants.clone();
            streams.spawn(async move {
                let (grant, req) = timeout(OPEN, host.request(&grants, recv)).await??;
                host.exchange(grants, grant, req, send).await
            });
        }
        streams.shutdown().await;
    }

    async fn request(
        &self,
        grants: &PeerGrant,
        mut recv: RecvStream,
    ) -> Result<(Arc<Grant>, Request)> {
        let mut length = [0; 4];
        recv.read_exact(&mut length).await?;
        let n = u32::from_le_bytes(length) as usize;
        ensure!(n <= MAX_GRANT, "grant too large");
        let mut token = vec![0; n];
        recv.read_exact(&mut token).await?;
        let grant = grants.verify(token, self.issuer)?;
        let _read = self.readers.acquire().await?;
        let bytes = recv.read_to_end(live::MAX_REQUEST + 16).await?;
        let mut input = bytes.as_slice();
        let req = Request::read(&mut input)?;
        ensure!(
            input.is_empty() && req.token.is_none() && req.session == grant.session,
            "invalid request scope"
        );
        Ok((grant, req))
    }

    async fn exchange(
        self: Arc<Self>,
        peer: Arc<PeerGrant>,
        grant: Arc<Grant>,
        req: Request,
        mut send: SendStream,
    ) -> Result<()> {
        let stopped = send.stopped();
        let limit = grant.remaining()?;
        tokio::select! {
            _=stopped=>return Ok(()),
            result=timeout(limit,self.authorized(&peer,&grant,req,&mut send))=>result??,
        }
        send.finish()?;
        Ok(())
    }

    async fn authorized(
        &self,
        peer: &PeerGrant,
        grant: &Grant,
        req: Request,
        send: &mut SendStream,
    ) -> Result<()> {
        let id = req.id;
        let Some(session) = self.sessions.get(&grant.session) else {
            return dispatch::error(send, id, "unknown session").await;
        };
        if !grant.allows(&req.call) {
            return dispatch::error(send, id, "permission denied").await;
        }
        if matches!(req.call, Call::Subscribe | Call::Viewport) {
            let Ok(_peer_slot) = peer.watches.try_acquire() else {
                return dispatch::error(send, id, "peer subscription limit").await;
            };
            let Ok(_slot) = self.subscriptions.try_acquire() else {
                return dispatch::error(send, id, "subscription limit").await;
            };
            dispatch::serve(session.clone(), grant, req, send).await
        } else {
            let _slot = self.unary.acquire().await?;
            // Check again after queueing, before any mutation.
            grant.remaining()?;
            timeout(CALL, dispatch::serve(session.clone(), grant, req, send)).await?
        }
    }
}
pub fn peer(uri: &str) -> Result<EndpointId> {
    Ok(uri
        .strip_prefix("iroh://")
        .context("expected iroh://<peer>")?
        .parse()?)
}

/// A single connection multiplexes independent watches, edits and slab
/// requests. Addresses can include direct paths and relays from discovery.
pub struct RemoteClient {
    conn: Connection,
    endpoint: Endpoint,
    session: String,
    token: Vec<u8>,
    next: std::sync::atomic::AtomicU32,
}
impl RemoteClient {
    pub async fn connect(
        endpoint: Endpoint,
        addr: impl Into<EndpointAddr>,
        session: String,
        token: Vec<u8>,
    ) -> Result<Self> {
        ensure!(token.len() <= MAX_GRANT, "grant too large");
        let conn = timeout(OPEN, endpoint.connect(addr.into(), ALPN)).await??;
        Ok(Self {
            endpoint,
            conn,
            session,
            token,
            next: std::sync::atomic::AtomicU32::new(1),
        })
    }
    /// Replace the token for future requests without disturbing active streams.
    pub fn renew(&mut self, token: Vec<u8>) -> Result<()> {
        ensure!(token.len() <= MAX_GRANT, "grant too large");
        self.token = token;
        Ok(())
    }

    /// Close the connection and its dedicated endpoint. If sharing an
    /// endpoint, drop this client and close the endpoint from its owner.
    pub async fn close(self) {
        self.conn.close(0u32.into(), b"done");
        self.endpoint.close().await;
    }

    async fn open(&self, call: Call) -> Result<Subscription> {
        let id = self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let req = Request {
            id,
            session: self.session.clone(),
            token: None,
            call,
        }
        .encode()?;
        let mut data = Vec::with_capacity(4 + self.token.len() + req.len());
        data.extend_from_slice(&(self.token.len() as u32).to_le_bytes());
        data.extend_from_slice(&self.token);
        data.extend_from_slice(&req);
        let (mut send, recv) = self.conn.open_bi().await?;
        send.write_all(&data).await?;
        send.finish()?;
        Ok(Subscription {
            id,
            recv,
            header: [0; 16],
            body: vec![],
            filled: 0,
        })
    }

    pub async fn call(&self, call: Call) -> Result<Event> {
        ensure!(
            !matches!(call, Call::Subscribe | Call::Viewport),
            "expected unary call"
        );
        timeout(CALL, async { self.open(call).await?.next().await }).await?
    }
    pub async fn subscribe(&self, call: Call) -> Result<Subscription> {
        ensure!(
            matches!(call, Call::Subscribe | Call::Viewport),
            "expected subscription"
        );
        timeout(OPEN, self.open(call)).await?
    }
}

pub struct Subscription {
    id: u32,
    recv: RecvStream,
    header: [u8; 16],
    body: Vec<u8>,
    filled: usize,
}

impl Subscription {
    async fn fill(&mut self, n: usize, header: bool) -> Result<()> {
        while self.filled < n {
            let buf = if header {
                &mut self.header[..]
            } else {
                &mut self.body[..]
            };
            let count = self
                .recv
                .read(&mut buf[self.filled..n])
                .await?
                .context("truncated BKU1 reply")?;
            self.filled += count;
        }
        Ok(())
    }

    /// Partial reads stay on the subscription, so racing next() against
    /// another stream in select! cannot lose a header or payload prefix.
    pub async fn next(&mut self) -> Result<Event> {
        if self.body.is_empty() {
            self.fill(12, true).await?;
            let n = u32::from_le_bytes(self.header[8..12].try_into()?) as usize;
            let raw = matches!(self.header[0], live::OP_SLAB | live::OP_DESCRIPTOR);
            let limit = if raw || self.header[0] == live::OP_VIEWPORT_FRAME {
                live::MAX_REPLY
            } else {
                live::MAX_METADATA
            };
            ensure!(
                n <= limit
                    && self.header[1..4] == [0; 3]
                    && self.header[4..8] == self.id.to_le_bytes(),
                "invalid reply"
            );
            if raw {
                self.fill(16, true).await?;
                ensure!(
                    n >= 4 && u32::from_le_bytes(self.header[12..16].try_into()?) as usize == n - 4,
                    "bad raw length"
                );
            }
            self.body.resize(n - if raw { 4 } else { 0 }, 0);
            self.filled = 0;
        }
        self.fill(self.body.len(), false).await?;
        self.filled = 0;
        let body = std::mem::take(&mut self.body);
        let event = match self.header[0] {
            live::OP_SLAB => Event::Slab(body),
            live::OP_DESCRIPTOR => Event::Descriptor(body),
            _ => {
                use std::io::Read;
                Reply::read(&mut self.header[..12].chain(body.as_slice()))?.event
            }
        };
        if let Event::Error(message) = event {
            bail!("{message}")
        }
        Ok(event)
    }
}
