//! One admission domain per authenticated identity, shared by both ALPNs.
//! Registration and revocation run under the owning Trust lock. Never hold
//! either lock over a network wait.
use crate::wire::StreamClass;
use anyhow::{Context, Result, ensure};
use iroh::{EndpointId, endpoint::Connection, protocol::DynProtocolHandler};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, Weak},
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
    pub fn revoke(&self, id: EndpointId) {
        if let Some(peer) = self.peers.lock().unwrap().remove(&id) {
            peer.close();
        }
    }
}

/// Non-queuing: callers reject excess streams rather than spawning waiters.
/// Both directions and all connections share the same four budgets.
pub struct ChannelLimiter {
    slots: [Arc<Semaphore>; 4],
    opening: Arc<Semaphore>,
    routes: Mutex<Routes>,
    pub(crate) dial: tokio::sync::Mutex<()>,
}

#[derive(Default)]
struct Routes {
    render: Option<Connection>,
    ready: bool,
    incoming: Option<Connection>,
    outgoing: Option<Connection>,
}

impl Default for ChannelLimiter {
    fn default() -> Self {
        use StreamClass::*;
        Self {
            slots: [Control, Interactive, Output, Bulk]
                .map(|c| Arc::new(Semaphore::new(c.limit()))),
            opening: Arc::new(Semaphore::new(16)),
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
    pub fn acquire(&self, class: StreamClass) -> Result<OwnedSemaphorePermit> {
        self.slots[class as usize]
            .clone()
            .try_acquire_owned()
            .context("channel busy")
    }

    pub(crate) fn render(self: &Arc<Self>, conn: &Connection) -> Result<Control> {
        let slot = self.acquire(StreamClass::Control)?;
        let mut routes = self.routes.lock().unwrap();
        routes.render = Some(conn.clone());
        routes.ready = false;
        Ok(Control {
            peer: self.clone(),
            _slot: slot,
        })
    }

    pub(crate) fn enable(&self, conn: &Connection) -> Result<()> {
        let mut routes = self.routes.lock().unwrap();
        ensure!(
            routes
                .render
                .as_ref()
                .is_some_and(|c| c.stable_id() == conn.stable_id() && live(c)),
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
        let mut routes = self.routes.lock().unwrap();
        let slot = if incoming {
            &mut routes.incoming
        } else {
            &mut routes.outgoing
        };
        ensure!(!slot.as_ref().is_some_and(live), "duplicate route");
        *slot = Some(conn.clone());
        Ok(())
    }

    fn close(&self) {
        self.opening.close();
        for slot in &self.slots {
            slot.close();
        }
        let routes = std::mem::take(&mut *self.routes.lock().unwrap());
        for conn in [routes.render, routes.incoming, routes.outgoing]
            .into_iter()
            .flatten()
        {
            conn.close(2u32.into(), b"revoked");
        }
    }
}

/// Also owns the connection during the partial Pair/Resume handshake.
pub(crate) struct Control {
    pub peer: Arc<ChannelLimiter>,
    _slot: OwnedSemaphorePermit,
}

impl Drop for Control {
    fn drop(&mut self) {
        if let Some(conn) = self.peer.routes.lock().unwrap().render.take()
            && live(&conn)
        {
            conn.close(0u32.into(), b"end");
        }
    }
}
