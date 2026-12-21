//! One admission domain per authenticated identity, shared by both ALPNs.
//! Registration and revocation run under the owning Trust lock. Never hold
//! either lock over a network wait.
use crate::watch::WatchError;
use crate::wire::StreamClass;
use anyhow::{Context, Result};
use iroh::{EndpointId, endpoint::Connection, protocol::DynProtocolHandler};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, MutexGuard, Weak},
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, TryAcquireError};

/// Watch-specific capacity. These bounds cover 30+ concurrent local, routed
/// and UI watchers with immediate close/reopen churn, without raising the
/// unrelated interactive, output or bulk stream budgets.
pub const WATCH_ROSTERS: usize = 64;
/// Concurrent watch-service stream openings reading their request header.
pub const WATCH_OPENINGS: usize = 64;
/// Incoming watch/UI session connections admitted per identity.
pub const WATCH_ROUTES: usize = 64;
/// Room on one QUIC connection for the full roster, the existing control,
/// interactive, output and bulk budgets, and transient churn overlap.
pub const MAX_BIDI_STREAMS: usize = WATCH_ROSTERS + 32;

#[derive(Default)]
pub(crate) struct Registry {
    peers: Mutex<HashMap<EndpointId, Arc<ChannelLimiter>>>,
    pub handler: Mutex<Option<Weak<dyn DynProtocolHandler>>>,
}

impl Registry {
    pub fn peer(&self, id: EndpointId) -> Arc<ChannelLimiter> {
        let mut peers = self.peers.lock().unwrap();
        if let Some(peer) = peers.get(&id) {
            return peer.clone();
        }
        // Invitations can expire without an explicit revoke. Do not keep
        // an empty limiter for each identity ever presented to this broker.
        peers.retain(|_, peer| Arc::strong_count(peer) > 1 || peer.route().is_some());
        peers.entry(id).or_default().clone()
    }
    pub fn disconnect(&self, id: EndpointId) {
        if let Some(peer) = self.peers.lock().unwrap().remove(&id) {
            peer.close(false);
        }
    }

    pub fn revoke(&self, id: EndpointId) {
        if let Some(peer) = self.peers.lock().unwrap().remove(&id) {
            peer.close(true);
        }
    }
}

/// RPC admission never queues. Only the single credited farm transfer per
/// direction may wait, under its existing transfer deadline.
/// Both directions and all connections share the same four budgets.
pub struct ChannelLimiter {
    slots: [Arc<Semaphore>; 4],
    opening: Arc<Semaphore>,
    // The render connection owns the original Control permit for its lifetime.
    // Reserve a bounded UI control lane independently of that connection.
    ui_control: Arc<Semaphore>,
    // A persistent roster must never consume an interactive session slot.
    rosters: Arc<Semaphore>,
    routes: Mutex<Routes>,
    pub(crate) dial: tokio::sync::Mutex<()>,
}

#[derive(Default)]
struct Routes {
    render: Option<Connection>,
    ready: bool,
    incoming: Vec<Connection>,
    outgoing: Option<Connection>,
}

impl Default for ChannelLimiter {
    fn default() -> Self {
        use StreamClass::*;
        Self {
            slots: [Control, Interactive, Output, Bulk].map(|c| {
                let limit = if c == Control { 2 } else { c.limit() };
                Arc::new(Semaphore::new(limit))
            }),
            opening: Arc::new(Semaphore::new(WATCH_OPENINGS)),
            ui_control: Arc::new(Semaphore::new(4)),
            rosters: Arc::new(Semaphore::new(WATCH_ROSTERS)),
            routes: Mutex::default(),
            dial: Default::default(),
        }
    }
}

fn live(conn: &Connection) -> bool {
    conn.close_reason().is_none()
}

impl ChannelLimiter {
    fn take(semaphore: &Arc<Semaphore>, busy: &'static str) -> Result<OwnedSemaphorePermit> {
        match semaphore.clone().try_acquire_owned() {
            Ok(permit) => Ok(permit),
            Err(TryAcquireError::NoPermits) => Err(WatchError::busy(busy).into()),
            Err(TryAcquireError::Closed) => Err(WatchError::denied("revoked").into()),
        }
    }

    pub fn revoked(&self) -> bool {
        self.opening.is_closed()
    }
    pub fn opening(&self) -> Result<OwnedSemaphorePermit> {
        Self::take(&self.opening, "peer busy")
    }
    pub fn roster(&self) -> Result<OwnedSemaphorePermit> {
        Self::take(&self.rosters, "farm watch busy")
    }
    pub fn ui(&self, class: StreamClass) -> Result<OwnedSemaphorePermit> {
        if class == StreamClass::Control {
            Self::take(&self.ui_control, "control busy")
        } else {
            self.acquire(class)
        }
    }

    pub fn acquire(&self, class: StreamClass) -> Result<OwnedSemaphorePermit> {
        Self::take(&self.slots[class as usize], "channel busy")
    }

    pub(crate) async fn credited(&self, kind: crate::wire::Kind) -> Result<OwnedSemaphorePermit> {
        self.slots[kind.class() as usize]
            .clone()
            .acquire_owned()
            .await
            .context("revoked")
    }

    // A dial may finish after its grant was withdrawn. Check and publish
    // under the very same lock that marks the pairing closed and drains it.
    fn registration(&self, conn: &Connection) -> Result<MutexGuard<'_, Routes>> {
        let routes = self.routes.lock().unwrap();
        if self.revoked() {
            conn.close(0u32.into(), b"stale route");
            return Err(WatchError::denied("revoked").into());
        }
        if !live(conn) {
            return Err(WatchError::denied("connection closed").into());
        }
        Ok(routes)
    }

    pub(crate) fn render(self: &Arc<Self>, conn: &Connection) -> Result<Control> {
        let mut routes = self.registration(conn)?;
        let slot = self.acquire(StreamClass::Control)?;
        let stable_id = conn.stable_id();
        routes.render = Some(conn.clone());
        routes.ready = false;
        Ok(Control {
            peer: self.clone(),
            stable_id,
            _slot: slot,
        })
    }

    pub(crate) fn enable(&self, conn: &Connection) -> Result<()> {
        let mut routes = self.registration(conn)?;
        if !routes
            .render
            .as_ref()
            .is_some_and(|c| c.stable_id() == conn.stable_id())
        {
            return Err(WatchError::denied("stale render").into());
        }
        routes.ready = true;
        Ok(())
    }

    pub(crate) fn route(&self) -> Option<Connection> {
        let r = self.routes.lock().unwrap();
        r.render
            .as_ref()
            .filter(|c| r.ready && live(c))
            .or_else(|| r.outgoing.as_ref().filter(|c| live(c)))
            .cloned()
    }

    pub(crate) fn session(&self, conn: &Connection, incoming: bool) -> Result<()> {
        let mut routes = self.registration(conn)?;
        if incoming {
            // Independent UI processes may dial concurrently. They share the
            // same identity budgets and are all closed together on revocation.
            routes.incoming.retain(live);
            if routes.incoming.len() >= WATCH_ROUTES {
                return Err(WatchError::busy("too many session routes").into());
            }
            routes.incoming.push(conn.clone());
        } else {
            if routes.outgoing.as_ref().is_some_and(live) {
                return Err(WatchError::busy("duplicate route").into());
            }
            routes.outgoing = Some(conn.clone());
        }
        Ok(())
    }

    /// Reclaim a closed connection's route immediately. Stable ids never
    /// alias a later connection, so a late close cannot drop a live route.
    pub(crate) fn expire_route(&self, stable_id: usize) {
        let mut routes = self.routes.lock().unwrap();
        routes
            .incoming
            .retain(|conn| conn.stable_id() != stable_id && live(conn));
        if routes
            .outgoing
            .as_ref()
            .is_some_and(|conn| conn.stable_id() == stable_id || !live(conn))
        {
            routes.outgoing = None;
        }
    }

    fn close(&self, revoked: bool) {
        let routes = {
            let mut routes = self.routes.lock().unwrap();
            self.opening.close();
            self.ui_control.close();
            self.rosters.close();
            for slot in &self.slots {
                slot.close();
            }
            std::mem::take(&mut *routes)
        };
        for conn in routes
            .incoming
            .into_iter()
            .chain(routes.render)
            .chain(routes.outgoing)
        {
            if revoked {
                conn.close(2u32.into(), b"revoked");
            } else {
                conn.close(0u32.into(), b"permissions changed");
            }
        }
    }
}

/// Also owns the connection during the partial Pair/Resume handshake.
pub(crate) struct Control {
    pub peer: Arc<ChannelLimiter>,
    stable_id: usize,
    _slot: OwnedSemaphorePermit,
}

impl Drop for Control {
    fn drop(&mut self) {
        let mut routes = self.peer.routes.lock().unwrap();
        if routes
            .render
            .as_ref()
            .is_some_and(|conn| conn.stable_id() == self.stable_id)
            && let Some(conn) = routes.render.take()
            && live(&conn)
        {
            conn.close(0u32.into(), b"end");
        }
    }
}

#[cfg(test)]
pub(crate) async fn loopback() -> Result<(iroh::Endpoint, iroh::Endpoint, Connection, Connection)> {
    loopback_with(crate::wire::ALPN).await
}

#[cfg(test)]
pub(crate) async fn loopback_with(
    alpn: &'static [u8],
) -> Result<(iroh::Endpoint, iroh::Endpoint, Connection, Connection)> {
    use crate::endpoint::Network;
    let net = Network {
        loopback: true,
        ..Default::default()
    };
    let a = net.bind(iroh::SecretKey::generate()).await?;
    let b = net.bind(iroh::SecretKey::generate()).await?;
    b.set_alpns(vec![alpn.to_vec()]);
    let (client, server) = tokio::join!(a.connect(net.address(&b)?, alpn), async {
        b.accept()
            .await
            .context("closed")?
            .await
            .map_err(anyhow::Error::from)
    });
    Ok((a, b, client?, server?))
}

#[test]
fn watch_capacity_is_busy_and_revocation_is_peer_denied() {
    use crate::watch::{PEER_DENIED, WATCH_BUSY, WatchErrorKind, classify, error_header};
    let peer = Arc::new(ChannelLimiter::default());
    let rosters: Vec<_> = (0..WATCH_ROSTERS)
        .map(|_| peer.roster().expect("roster within cap"))
        .collect();
    let busy = match peer.roster() {
        Ok(_) => panic!("roster cap was not enforced"),
        Err(error) => error,
    };
    assert_eq!(classify(&busy), Some(WatchErrorKind::Busy));
    assert_eq!(busy.to_string(), "farm watch busy");
    assert_eq!(
        error_header(&busy).unwrap()["error"]["code"].as_str(),
        Some(WATCH_BUSY)
    );
    drop(rosters);
    let openings: Vec<_> = (0..WATCH_OPENINGS)
        .map(|_| peer.opening().expect("opening within cap"))
        .collect();
    let opening_busy = match peer.opening() {
        Ok(_) => panic!("opening cap was not enforced"),
        Err(error) => error,
    };
    assert_eq!(classify(&opening_busy), Some(WatchErrorKind::Busy));
    drop(openings);
    peer.close(true);
    let denied = match peer.roster() {
        Ok(_) => panic!("revoked roster admitted"),
        Err(error) => error,
    };
    assert_eq!(classify(&denied), Some(WatchErrorKind::Denied));
    assert_eq!(
        error_header(&denied).unwrap()["error"]["code"].as_str(),
        Some(PEER_DENIED)
    );
}

#[tokio::test]
async fn late_registration_after_revocation_closes_the_dial() -> Result<()> {
    let peer = Arc::new(ChannelLimiter::default());
    peer.close(true);
    for action in ["incoming", "outgoing", "render", "enable"] {
        let (_a, _b, client, server) = loopback().await?;
        let denied = match action {
            "render" => peer.render(&client).map(drop),
            "enable" => peer.enable(&client),
            _ => peer.session(&client, action == "incoming"),
        };
        assert!(denied.is_err(), "{action}");
        assert!(client.close_reason().is_some(), "{action}");
        assert!(peer.route().is_none());
        tokio::time::timeout(crate::link::HELLO, server.closed()).await?;
    }
    Ok(())
}
