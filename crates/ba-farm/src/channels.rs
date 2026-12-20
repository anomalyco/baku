//! One admission domain per authenticated identity, shared by both ALPNs.
//! Registration and revocation run under the owning Trust lock. Never hold
//! either lock over a network wait.
use crate::wire::StreamClass;
use anyhow::{Context, Result, ensure};
use iroh::{EndpointId, endpoint::Connection, protocol::DynProtocolHandler};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, MutexGuard, Weak},
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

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
            opening: Arc::new(Semaphore::new(16)),
            ui_control: Arc::new(Semaphore::new(4)),
            rosters: Arc::new(Semaphore::new(16)),
            routes: Mutex::default(),
            dial: Default::default(),
        }
    }
}

fn live(conn: &Connection) -> bool {
    conn.close_reason().is_none()
}

impl ChannelLimiter {
    pub fn revoked(&self) -> bool {
        self.opening.is_closed()
    }
    pub fn opening(&self) -> Result<OwnedSemaphorePermit> {
        self.opening
            .clone()
            .try_acquire_owned()
            .context("peer busy")
    }
    pub fn roster(&self) -> Result<OwnedSemaphorePermit> {
        self.rosters
            .clone()
            .try_acquire_owned()
            .context("farm watch busy")
    }
    pub fn ui(&self, class: StreamClass) -> Result<OwnedSemaphorePermit> {
        if class == StreamClass::Control {
            self.ui_control
                .clone()
                .try_acquire_owned()
                .context("control busy")
        } else {
            self.acquire(class)
        }
    }

    pub fn acquire(&self, class: StreamClass) -> Result<OwnedSemaphorePermit> {
        self.slots[class as usize]
            .clone()
            .try_acquire_owned()
            .context("channel busy")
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
            anyhow::bail!("revoked");
        }
        ensure!(live(conn), "connection closed");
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
        ensure!(
            routes
                .render
                .as_ref()
                .is_some_and(|c| c.stable_id() == conn.stable_id()),
            "stale render"
        );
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
            ensure!(routes.incoming.len() < 16, "too many session routes");
            routes.incoming.push(conn.clone());
        } else {
            ensure!(
                !routes.outgoing.as_ref().is_some_and(live),
                "duplicate route"
            );
            routes.outgoing = Some(conn.clone());
        }
        Ok(())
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
