//! Home side of baku/render/1. Offers name one sealed bundle; even an
//! authenticated peer cannot enumerate or fetch the store by content hash.
use crate::{
    CancellationToken, Hash, Id, Unit,
    broker::{Bundle, Cohort, Home, Peer, PeerLink, State},
    endpoint::{ALPN, Network},
    leases::{Lease, Owner},
    link::{BEAT, HEARTBEAT_MS, HELLO, Hello, LEASE_MS, Link},
    manifest::Manifest,
    random,
    transfer::{Expected, MAX_IMAGE, Scope, Traffic},
    wire::{Kind, Message, Reason},
};
use anyhow::{Context, Result, bail, ensure};
use iroh::{
    EndpointAddr, EndpointId,
    endpoint::Connection,
    protocol::{AcceptError, ProtocolHandler, Router},
};
use iroh_tickets::{Ticket, endpoint::EndpointTicket};
use std::{collections::BTreeSet, sync::Arc, time::Duration};
use tokio::time::timeout;

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod testing;

pub struct Server {
    router: Router,
    network: Network,
}

impl Server {
    pub fn endpoint(&self) -> iroh::Endpoint {
        self.router.endpoint().clone()
    }
    /// Persist the original ephemeral port so previously issued direct hints
    /// continue to work after a login restart without publishing to DNS.
    pub fn port(&self) -> Result<u16> {
        self.router
            .endpoint()
            .bound_sockets()
            .into_iter()
            .find(|s| s.is_ipv4())
            .map(|s| s.port())
            .context("no IPv4 transport")
    }
    pub fn address(&self) -> Result<EndpointAddr> {
        self.network.address(self.router.endpoint())
    }
    pub async fn shutdown(self) -> Result<()> {
        self.router.shutdown().await?;
        Ok(())
    }
}

#[derive(Clone)]
struct Handler {
    home: Home,
    network: Network,
    endpoint: iroh::Endpoint,
}

impl std::fmt::Debug for Handler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Render")
    }
}

impl ProtocolHandler for Handler {
    async fn accept(&self, conn: Connection) -> Result<(), AcceptError> {
        let peer = conn.remote_id();
        let Ok(permit) = self.home.0.handshakes.try_acquire() else {
            return Ok(());
        };
        {
            let mut s = self.home.lock();
            if !self.home.can_handshake(&s, peer) {
                conn.close(2u32.into(), b"denied");
                return Ok(());
            }
            if !s.handshakes.insert(peer) {
                return Ok(());
            }
        }
        let hints = self
            .network
            .address(&self.endpoint)
            .ok()
            .map(|addr| EndpointTicket::new(addr).encode_bytes())
            .filter(|bytes| bytes.len() <= crate::wire::MAX_ROUTE_HINTS)
            .unwrap_or_default();
        let result = timeout(HELLO, self.home.handshake(conn.clone(), hints)).await;
        self.home.lock().handshakes.remove(&peer);
        drop(permit);
        let Ok(Ok((mut link, owner, cohort))) = result else {
            conn.close(1u32.into(), b"handshake");
            return Ok(());
        };
        // Failure in one untrusted conversation fences that peer's attempts.
        // No peer-supplied error string reaches an operator or the task log.
        let _ = self.home.conversation(&mut link, owner, cohort).await;
        self.home.disconnect(peer, owner);
        Ok(())
    }
}

struct Offer {
    reserved: Option<Lease>,
    slices: Option<Arc<crate::slices::Index>>,
    calibrate: bool,
    source: Hash,
    relay: Arc<std::sync::atomic::AtomicU64>,
    scope: Scope,
    bundle: Arc<Bundle>,
    cancel: CancellationToken,
    owner: Owner,
    peer: EndpointId,
    profile: Hash,
}

impl Home {
    pub async fn listen(&self, network: Network) -> Result<Server> {
        self.listen_on(network, 0).await
    }

    pub async fn listen_on(&self, network: Network, port: u16) -> Result<Server> {
        self.listen_with(network, port, |router| router).await
    }

    pub async fn listen_with(
        &self,
        network: Network,
        port: u16,
        register: impl FnOnce(iroh::protocol::RouterBuilder) -> iroh::protocol::RouterBuilder,
    ) -> Result<Server> {
        let key = self.lock().trust.key();
        let ep = network.bind_on(key, port).await?;
        let handler = Handler {
            home: self.clone(),
            network,
            endpoint: ep.clone(),
        };
        let router = register(
            Router::builder(ep)
                .accept(crate::wire::METERED_ALPN, handler.clone())
                .accept(crate::wire::SWARM_ALPN, handler.clone())
                .accept(ALPN, handler),
        )
        .spawn();
        Ok(Server { router, network })
    }

    async fn handshake(
        &self,
        conn: Connection,
        route_hints: Vec<u8>,
    ) -> Result<(Link, Owner, Cohort)> {
        let peer = conn.remote_id();
        let control = {
            let s = self.lock();
            ensure!(self.can_handshake(&s, peer), "denied");
            s.trust.channels.peer(peer).render(&conn)?
        };
        let mut hello = Hello::new(conn.clone(), false, control).await?;
        let (_, message) = hello.reader.recv(&mut hello.recv).await?;
        let epoch = u64::from_be_bytes(random()).max(1);
        let owner = Owner {
            peer: *peer.as_bytes(),
            epoch,
        };
        let (reply, cloud) = self.authenticate(peer, message, route_hints)?;
        hello.writer.set_epoch(epoch);
        hello.writer.send(&mut hello.send, &reply).await?;
        let mut link = hello.finish(epoch);
        let Message::Caps {
            names,
            abi,
            profile,
            device,
            caps_rev: 1,
            credit: 0..=1,
        } = link.recv().await?.1
        else {
            bail!("expected capabilities")
        };
        let route = if matches!(
            conn.alpn(),
            crate::wire::SWARM_ALPN | crate::wire::METERED_ALPN
        ) {
            let Message::Routes { route_hints } = link.recv().await?.1 else {
                bail!("expected routes")
            };
            EndpointTicket::decode_bytes(&route_hints)
                .ok()
                .map(|t| t.endpoint_addr().clone())
                .filter(|addr| addr.id == peer && !addr.is_empty() && addr.addrs.len() <= 16)
        } else {
            None
        };
        let cohort = Cohort {
            abi,
            profile,
            device,
        };
        if self.register(
            peer,
            owner,
            cohort,
            PeerLink::Quic(conn),
            // Disposable endpoints never contribute free-form strings to
            // status, aliases or render receipts. Their public key is enough.
            if cloud.is_some() {
                Default::default()
            } else {
                names.unwrap_or_default()
            },
            cloud,
        )? {
            if let Some(p) = self
                .lock()
                .peers
                .get_mut(&peer)
                .filter(|p| p.owner == owner)
            {
                p.route = route;
            }
            if cloud.is_none() {
                link.multiplex(&self.lock().trust, true);
            }
            return Ok((link, owner, cohort));
        }
        link.send(Message::Error {
            reason: Reason::AbiMismatch,
        })
        .await?;
        bail!("abi_mismatch")
    }

    fn authenticate(
        &self,
        peer: EndpointId,
        message: Message,
        route_hints: Vec<u8>,
    ) -> Result<(Message, Option<Id>)> {
        let mut s = self.lock();
        let (pairing, cloud) = match message {
            Message::Pair { invite_id, token } => {
                (true, self.pair(&mut s, peer, invite_id, token)?)
            }
            Message::Resume { .. } => (false, self.resume(&s, peer)?),
            _ => bail!("no grant"),
        };
        let route_hints = if cloud.is_some() { vec![] } else { route_hints };
        let reply = if pairing {
            Message::Paired {
                heartbeat_ms: HEARTBEAT_MS,
                lease_ms: LEASE_MS,
                route_hints,
            }
        } else {
            Message::Welcome {
                heartbeat_ms: HEARTBEAT_MS,
                lease_ms: LEASE_MS,
                route_hints,
            }
        };
        Ok((reply, cloud))
    }

    fn register(
        &self,
        peer: EndpointId,
        owner: Owner,
        cohort: Cohort,
        conn: PeerLink,
        (hostname, label): (String, String),
        cloud: Option<Id>,
    ) -> Result<bool> {
        let mut s = self.lock();
        ensure!(self.resume(&s, peer)? == cloud, "revoked");
        if !cohort.valid()
            || !self
                .0
                .cohorts
                .iter()
                .any(|ours| self.matches(cohort, ours.device))
        {
            s.reason = Some("abi_mismatch");
            return Ok(false);
        }
        if let Some(old) = s.peers.remove(&peer) {
            old.conn.close(1, b"replaced");
            for r in s.runs.values_mut() {
                r.swarm.leave(old.owner);
                r.release(old.owner);
            }
        }
        s.peers.insert(
            peer,
            Peer {
                meter: Default::default(),
                cloud,
                hostname,
                label,
                owner,
                conn,
                cohort,
                state: "warming",
                reason: None,
                refusal: None,
                leased: vec![],
                hits: 0,
                input: 0,
                last_scene: None,
                route: None,
                peer_bytes: 0,
            },
        );
        Ok(true)
    }

    fn select(&self, peer: EndpointId, owner: Owner, cohort: Cohort) -> Result<Option<Offer>> {
        let mut s = self.lock();
        let lane = s.peers.get(&peer).context("fenced connection")?;
        ensure!(
            lane.owner == owner && lane.cohort == cohort,
            "fenced connection"
        );
        if lane.state != "idle" {
            return Ok(None);
        }
        // Only indexed tracks reserve their physical slice during staging.
        // Ordinary cold workers don't hold back the local lane.
        for _ in 0..s.order.len() {
            let id = s.order.pop_front().context("missing run")?;
            s.order.push_back(id);
            let r = &s.runs[&id];
            if !r.scheduler.can_delegate()
                || r.declined.contains(&owner.peer)
                || !self.allowed(&s, peer, owner, r)
            {
                continue;
            }
            // Conservative cold estimate. No global inventory exchange:
            // only a peer that proved the previous bundle prepared gets
            // a warm allowance. Keep relay overhead out of direct rates.
            let lane = &s.peers[&peer];
            let (path, rtt) = lane.conn.path();
            let relay = path != "direct";
            let warm = lane.last_scene == Some(r.bundle.digest);
            let missing = if let Some(index) = &r.slices {
                let units = r.scheduler.next_slice(owner, r.lanes(&s));
                index.estimate(warm, units, r.bundle.manifest.len)
            } else if warm {
                0
            } else {
                r.bundle.manifest.len
            };
            let rate = if relay { 4 << 20 } else { 64 << 20 };
            let first = r.scheduler.lane_estimate_s(owner, 1, missing, rate)
                + 3.0 * rtt.unwrap_or_default().as_secs_f64();
            let local = (r.scheduler.pending() + r.scheduler.in_flight()) as f64
                * r.scheduler.frame_seconds(Some(Owner::HOME));
            if r.direct.is_none() && first > local {
                let run = s.runs.get_mut(&id).expect("active run");
                run.refusal.get_or_insert_with(|| serde_json::json!({
                    "reason":"transfer_slower_than_local", "worker":peer.to_string(),
                    "missing_bytes":missing, "estimated_worker_s":first, "remaining_local_s":local
                }));
                continue;
            }
            let mut offer = Offer {
                reserved: None,
                slices: r.slices.clone(),
                calibrate: r.direct.is_none()
                    && !self.exact(cohort, r.spec.recipe.device)
                    && r.spec.calibration != ba_protocol::farm::Calibration::Off,
                source: r.bundle.digest,
                relay: r.relay.clone(),
                scope: Scope {
                    run: r.id,
                    offer: random(),
                    attempt: None,
                    ordinal: None,
                },
                bundle: r.bundle.for_device(cohort.device)?,
                cancel: r.cancel.clone(),
                owner,
                peer,
                profile: cohort.profile,
            };
            let route = lane.route.clone();
            if offer.slices.is_some() {
                let lanes = r.lanes(&s);
                let run = s.runs.get_mut(&id).context("missing run")?;
                let Some(lease) =
                    run.pull(owner, cohort.device, offer.calibrate, lanes, self.now())?
                else {
                    continue;
                };
                offer.reserved = Some(lease);
            }
            if let Some(route) = route {
                s.runs.get_mut(&id).unwrap().swarm.join(owner, route);
            }
            let p = s.peers.get_mut(&peer).context("fenced")?;
            // The offer owns this connection until Release. It isn't a
            // free warming lane while staging or waiting for a reference.
            if let Some(lease) = &offer.reserved {
                p.leased = lease.units.iter().map(|u| u.frame).collect();
            }
            p.state = "staging";
            p.meter.run = Some(id);
            p.reason = None;
            p.refusal = None;
            return Ok(Some(offer));
        }
        Ok(None)
    }

    async fn conversation(&self, link: &mut Link, owner: Owner, cohort: Cohort) -> Result<()> {
        let peer = link.conn.remote_id();
        let mut ready = None;
        loop {
            let changed = self.0.changed.notified();
            if ready == Some(true)
                && let Some(mut offer) = self.select(peer, owner, cohort)?
            {
                let cancelled = offer.cancel.clone();
                let stopped = tokio::select! {
                    biased;
                    _=cancelled.cancelled()=>true,
                    res=self.offer(link,&mut offer)=>{
                        if let Err(err) = res {
                            if err.is::<crate::transfer::RelayBudget>() {
                                // Fence the partially consumed credit exchange and
                                // keep this lane from retrying the same run.
                                self.release(&offer, Reason::RelayBudget);
                            }
                            return Err(err);
                        }
                        false
                    }
                };
                if stopped {
                    // Fence first. Don't reuse a stream possibly in the middle of
                    // a credit exchange. A new Resume has a fresh epoch.
                    let _ = link
                        .send(Message::Cancel {
                            run: offer.scope.run,
                            attempt: None,
                        })
                        .await;
                    let _ = timeout(Duration::from_secs(5), async {
                        while let Ok((_, m)) = link.recv().await {
                            if matches!(m, Message::Stopped { .. }) {
                                break;
                            }
                        }
                    })
                    .await;
                    return Ok(());
                }
                link.send(Message::Release {
                    offer: offer.scope.offer,
                })
                .await?;
                if let Some(p) = self
                    .lock()
                    .peers
                    .get_mut(&peer)
                    .filter(|p| p.owner == owner)
                {
                    p.state = "warming";
                    p.leased.clear();
                }
                ready = None;
                continue;
            }
            let message = tokio::select! {
                _=changed=>continue,
                msg=link.recv()=>msg?.1,
            };
            if let Message::Error {
                reason: reason @ (Reason::NoSandbox | Reason::CacheFull),
            } = message
            {
                let mut s = self.lock();
                let p = s
                    .peers
                    .get_mut(&peer)
                    .filter(|p| p.owner == owner)
                    .context("fenced")?;
                p.state = "unavailable";
                p.reason = Some(if reason == Reason::CacheFull {
                    "cache_full"
                } else {
                    "no_sandbox"
                });
                return Ok(());
            }
            let Message::Ready {
                lane: 0,
                caps_rev: 1,
                credit: credit @ 0..=1,
            } = message
            else {
                bail!("expected ready")
            };
            ready = Some(credit == 1);
            self.credit(peer, owner, credit == 1)?;
        }
    }

    fn credit(&self, peer: EndpointId, owner: Owner, ready: bool) -> Result<()> {
        let mut s = self.lock();
        let p = s
            .peers
            .get_mut(&peer)
            .filter(|p| p.owner == owner)
            .context("fenced")?;
        p.leased.clear();
        p.meter.run = None;
        p.state = if ready { "idle" } else { "yielded" };
        p.reason = (!ready).then_some("local_priority");
        self.0.changed.notify_waiters();
        Ok(())
    }

    fn authorize(&self, s: &State, o: &Offer) -> Result<()> {
        let r = s.runs.get(&o.scope.run).context("run closed")?;
        ensure!(
            self.allowed(s, o.peer, o.owner, r)
                && r.bundle.digest == o.source
                && Arc::ptr_eq(&r.bundle.scene, &o.bundle.scene)
                && s.peers[&o.peer].cohort.device == o.bundle.manifest.recipe.device,
            "unauthorized"
        );
        Ok(())
    }

    async fn offer(&self, link: &mut Link, o: &mut Offer) -> Result<()> {
        // Only indexed tracks require an up-front reservation. Reissue a
        // fresh immutable projection for every physical slice (also probes).
        let Some(index) = o.slices.clone() else {
            return self.stage_and_lease(link, o, None).await;
        };
        let lease = o.reserved.take().context("unreserved slice")?;
        let attempt = lease.attempt;
        let units = lease.units.clone();
        let source = o.bundle.clone();
        let budget = Duration::from_millis(crate::transfer::staging_ms(source.manifest.len).into());
        let projection = tokio::task::spawn_blocking(move || index.project(&source, &units));
        o.bundle = transfer_with_renewal(
            async {
                tokio::select! {
                    result=projection=>result?,
                    _=link.conn.closed()=>bail!("disconnected"),
                }
            },
            || self.renew(o, attempt),
            budget,
        )
        .await?;
        self.stage_and_lease(link, o, Some(lease)).await
    }

    async fn grant(&self, link: &Link, o: &Offer) -> Result<bool> {
        if !matches!(
            link.conn.alpn(),
            crate::wire::SWARM_ALPN | crate::wire::METERED_ALPN
        ) {
            return Ok(false);
        }
        let wait = {
            let s = self.lock();
            let run = s.runs.get(&o.scope.run).context("run closed")?;
            s.peers.iter().any(|(id, p)| {
                p.route.is_some() && p.state == "idle" && self.allowed(&s, *id, p.owner, run)
            })
        };
        if wait {
            // Bound rendezvous; never wait for an unavailable or yielding lane.
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        let mut s = self.lock();
        self.authorize(&s, o)?;
        let run = &s.runs[&o.scope.run];
        if run.swarm.participants.len() < 2
            || !run
                .swarm
                .participants
                .iter()
                .all(|(owner, addr)| self.allowed(&s, addr.id, *owner, run))
        {
            return Ok(false);
        }
        let producer = run
            .swarm
            .participants
            .values()
            .find(|a| s.peers[&a.id].last_scene == Some(o.source))
            .map(|a| a.id);
        let manifest = crate::swarm::SeedManifest {
            chunks: &o.bundle.manifest.chunks,
            shared: o.bundle.view.as_ref().map(|v| v.shared),
            producer,
        };
        let key = s.trust.key();
        let run = s.runs.get_mut(&o.scope.run).unwrap();
        run.swarm.send(link, run.id, o.owner, manifest, &key)
    }

    async fn stage_and_lease(
        &self,
        link: &mut Link,
        o: &Offer,
        mut reserved: Option<Lease>,
    ) -> Result<()> {
        let Scope { run, offer, .. } = o.scope;
        let bundle = &o.bundle;
        self.authorize(&self.lock(), o)?;
        let swarm = self.grant(link, o).await?;
        link.send(Message::Offer {
            run,
            offer,
            manifest_sha256: bundle.digest,
            manifest_len: bundle.descriptor.len() as u64,
            recipe_sha256: bundle.manifest.recipe_hash(),
            logical_bytes: bundle.manifest.len,
            expires_ms: crate::transfer::staging_ms(bundle.manifest.len),
        })
        .await?;
        let mut traffic = Traffic {
            relay_bytes: o.relay.clone(),
            #[cfg(feature = "test-hooks")]
            uplink: self.0.uplink.lock().unwrap().clone(),
            ..Default::default()
        };
        let budget = Duration::from_millis(crate::transfer::staging_ms(bundle.manifest.len).into());
        let prepare = self.prepare(link, o, &mut traffic, swarm);
        let prepared = if let Some(lease) = &reserved {
            transfer_with_renewal(prepare, || self.renew(o, lease.attempt), budget).await?
        } else {
            timeout(budget, prepare).await??
        };
        if !prepared {
            return Ok(());
        }
        if o.calibrate {
            // The home always renders ordinal zero. Keep its immutable
            // receipt as the reference for the candidate profile's first unit.
            let mut beat = tokio::time::interval(BEAT);
            loop {
                let changed = self.0.changed.notified();
                {
                    let state = self.lock();
                    let Some(r) = state.runs.get(&run) else {
                        return Ok(());
                    };
                    self.authorize(&state, o)?;
                    if r.local_count > 0 {
                        break;
                    }
                }
                tokio::select! {
                    _ = changed => (),
                    _ = beat.tick(), if reserved.is_some()=> {
                        if let Some(lease)=&reserved { self.renew(o,lease.attempt)?; }
                    }
                    _ = link.conn.closed() => bail!("peer disconnected before calibration"),
                }
            }
        }
        loop {
            let lease = match reserved.take() {
                Some(lease) => lease,
                None => match self.take(o)? {
                    Some(lease) => lease,
                    None => return Ok(()),
                },
            };
            link.send(Message::Lease {
                run,
                offer,
                lane: 0,
                attempt: lease.attempt,
                units: lease.units.clone(),
                ttl_ms: LEASE_MS,
            })
            .await?;
            let started = timeout(Duration::from_secs(15), link.recv()).await??.1;
            match started {
                Message::Started { attempt, profile }
                    if attempt == lease.attempt && profile == o.profile => {}
                Message::Yield { attempt, reason } | Message::Failed { attempt, reason }
                    if attempt == lease.attempt =>
                {
                    self.release(o, reason);
                    return Ok(());
                }
                _ => bail!("expected start"),
            }
            for unit in &lease.units {
                if !self
                    .receive_frame(link, o, lease.attempt, *unit, &mut traffic)
                    .await?
                {
                    return Ok(());
                }
            }
            let mut s = self.lock();
            if let Some(p) = s.peers.get_mut(&o.peer).filter(|p| p.owner == o.owner) {
                p.leased.clear();
            }
            // A new offer gives another waiting run an opportunity.
            if s.order.len() > 1 || o.slices.is_some() {
                return Ok(());
            }
        }
    }

    fn take(&self, o: &Offer) -> Result<Option<Lease>> {
        let mut s = self.lock();
        if !s.runs.contains_key(&o.scope.run) {
            return Ok(None);
        }
        self.authorize(&s, o)?;
        let lanes = s.runs[&o.scope.run].lanes(&s);
        let r = s.runs.get_mut(&o.scope.run).context("run closed")?;
        let lease = r.pull(
            o.owner,
            o.bundle.manifest.recipe.device,
            o.calibrate,
            lanes,
            self.now(),
        )?;
        let probing = r.probing(o.owner);
        if let Some(l) = &lease {
            let p = s.peers.get_mut(&o.peer).context("peer gone")?;
            p.leased = l.units.iter().map(|u| u.frame).collect();
            p.state = if probing { "calibrating" } else { "rendering" };
        }
        Ok(lease)
    }

    fn release(&self, o: &Offer, reason: Reason) {
        let mut s = self.lock();
        if s.peers.get(&o.peer).is_none_or(|p| p.owner != o.owner) {
            return;
        }
        let code = match reason {
            Reason::LocalPriority => "local_priority",
            Reason::NoSandbox => "no_sandbox",
            Reason::CacheFull => "cache_full",
            Reason::RelayBudget => "relay_budget",
            Reason::Timeout => "worker_timeout",
            Reason::Invalid => "invalid_result",
            Reason::Cancelled => "cancelled",
            Reason::Revoked => "revoked",
            Reason::AbiMismatch => "abi_mismatch",
            Reason::Warming => "warming",
            Reason::AssetOutsideRoot => "asset_outside_root",
            Reason::LocalOnly => "local_only",
            _ => "worker_render_failed",
        };
        let failure = crate::worker::render_refusal(reason);
        if let Some(r) = s.runs.get_mut(&o.scope.run) {
            if let Some(mut refusal) = failure.clone() {
                refusal["worker"] = o.peer.to_string().into();
                r.refusal = Some(refusal);
            } else {
                r.refusal.get_or_insert_with(
                    || serde_json::json!({"reason":code,"worker":o.peer.to_string()}),
                );
            }
            r.release(o.owner);
            if !matches!(reason, Reason::LocalPriority) {
                r.declined.insert(o.owner.peer);
            }
        }
        if let Some(p) = s.peers.get_mut(&o.peer) {
            p.leased.clear();
            p.state = "yielded";
            p.reason = Some(code);
            p.refusal = failure;
        }
        self.0.changed.notify_waiters();
    }

    /// Recheck authorization at each handoff, including a fetch queued
    /// before a revoke or epoch change.
    fn input<'a>(&self, o: &'a Offer, kind: Kind, index: u32) -> Result<&'a [u8]> {
        let mut state = self.lock();
        self.authorize(&state, o)?;
        let data = match kind {
            Kind::Manifest if index == 0 => Ok(o.bundle.descriptor.as_slice()),
            Kind::Input if o.bundle.view.is_some() => o
                .bundle
                .view
                .as_ref()
                .unwrap()
                .leaf(o.bundle.scene.as_ref().as_ref(), index as usize),
            Kind::Input => o
                .bundle
                .manifest
                .validated_chunk(index, o.bundle.scene.as_ref().as_ref()),
            _ => bail!("invalid offer input"),
        }?;
        // Charge at the authorized handoff even if the worker disappears
        // before Prepared. All transports use this same accounting boundary.
        state.runs.get_mut(&o.scope.run).context("closed")?.input += data.len() as u64;
        Ok(data)
    }

    fn prepared(&self, o: &Offer, input: u64, misses: u64, peers: u64) -> Result<()> {
        let mut s = self.lock();
        self.authorize(&s, o)?;
        let hits = o
            .bundle
            .manifest
            .len
            .checked_sub(misses)
            .and_then(|n| n.checked_sub(peers))
            .context("invalid inventory")?;
        let r = s.runs.get_mut(&o.scope.run).context("run closed")?;
        r.peer_bytes += peers;
        if let Some(view) = &o.bundle.view {
            r.sample_bytes += view.sample_bytes;
            r.max_sample_bytes = r.max_sample_bytes.max(view.sample_bytes);
        }
        r.hits += hits;
        let p = s.peers.get_mut(&o.peer).context("peer gone")?;
        p.input += input;
        p.peer_bytes += peers;
        p.hits += hits;
        // All projections of one source share the blend, indexes and
        // linked masters. Private samples are still priced per lease.
        p.last_scene = Some(o.source);
        Ok(())
    }

    async fn prepare(
        &self,
        link: &mut Link,
        o: &Offer,
        traffic: &mut Traffic,
        swarm: bool,
    ) -> Result<bool> {
        let mut peer_bytes = None;
        let metered = link.conn.alpn() == crate::wire::METERED_ALPN;
        let mut cache = false;
        let mut seeded = 0u64;
        let mut descriptor = false;
        let mut sent = BTreeSet::new();
        let mut misses = 0;
        loop {
            let (seq, msg) = link.recv().await?;
            match msg {
                Message::Need {
                    offer,
                    kind,
                    indices,
                } if offer == o.scope.offer => {
                    // Validate the entire window before disclosing its first
                    // leaf. A single index remains a valid v1 request.
                    match kind {
                        Kind::Manifest if !descriptor && indices == [0] => descriptor = true,
                        Kind::Input if descriptor => {
                            ensure!(
                                indices.len() <= crate::transfer::INPUT_WINDOW
                                    && indices.iter().all(|&i| {
                                        (i as usize) < o.bundle.manifest.chunks.len()
                                            && sent.insert(i)
                                    }),
                                "invalid input window"
                            );
                        }
                        _ => bail!("unrequested input"),
                    }
                    traffic
                        .send_window(link, o.scope, kind, seq, &indices, |index| {
                            let data = self.input(o, kind, index)?;
                            if kind == Kind::Input {
                                misses += data.len() as u64;
                            }
                            let meter = (kind == Kind::Input).then(|| {
                                let slice = o
                                    .bundle
                                    .view
                                    .as_ref()
                                    .is_some_and(|v| index >= v.shared.0 && index < v.shared.1);
                                self.track(
                                    o.owner,
                                    if slice { "fluid_slice" } else { "scene_upload" },
                                    data.len() as u64,
                                )
                            });
                            Ok((data, meter))
                        })
                        .await?;
                }
                Message::Cache {
                    offer,
                    used,
                    budget,
                } if metered
                    && descriptor
                    && !cache
                    && offer == o.scope.offer
                    && used <= budget =>
                {
                    let mut s = self.lock();
                    self.authorize(&s, o)?;
                    let meter = &mut s.peers.get_mut(&o.peer).context("peer gone")?.meter;
                    meter.used = used;
                    meter.budget = budget;
                    cache = true;
                }
                Message::Seeded {
                    offer,
                    source,
                    index,
                    rtt_us,
                } if metered
                    && swarm
                    && descriptor
                    && offer == o.scope.offer
                    && peer_bytes.is_none() =>
                {
                    let chunk = o
                        .bundle
                        .manifest
                        .chunks
                        .get(index as usize)
                        .context("invalid leaf")?;
                    ensure!(
                        sent.insert(index) && source != o.owner.peer,
                        "duplicate or self seed"
                    );
                    let len = u64::from(chunk.len);
                    seeded += len;
                    let mut s = self.lock();
                    self.authorize(&s, o)?;
                    // A seeder may already have left. Never add a new identity
                    // on the strength of a worker-supplied observation.
                    if s.runs[&o.scope.run]
                        .swarm
                        .participants
                        .keys()
                        .any(|p| p.peer == source)
                    {
                        s.live.seed(source, o.owner.peer, len, rtt_us);
                    }
                }
                Message::PeerBytes { offer, bytes }
                    if swarm && descriptor && offer == o.scope.offer && peer_bytes.is_none() =>
                {
                    ensure!(!metered || bytes == seeded, "invalid seed count");
                    peer_bytes = Some(bytes);
                }
                Message::Prepared {
                    offer,
                    manifest_sha256,
                    observed_profile,
                } if descriptor
                    && offer == o.scope.offer
                    && manifest_sha256 == o.bundle.digest
                    && observed_profile == o.profile =>
                {
                    ensure!(
                        !metered || seeded == peer_bytes.unwrap_or_default(),
                        "missing seed count"
                    );
                    self.prepared(o, traffic.input, misses, peer_bytes.unwrap_or_default())?;
                    return Ok(true);
                }
                Message::Capacity {
                    offer,
                    quota,
                    required,
                    available,
                } if offer == o.scope.offer => {
                    let mut refusal = crate::worker::capacity_detail(quota, required, available);
                    refusal["worker"] = o.peer.to_string().into();
                    if let Some(r) = self.lock().runs.get_mut(&o.scope.run) {
                        r.refusal = Some(refusal);
                    }
                    self.release(o, Reason::CacheFull);
                    return Ok(false);
                }
                Message::Decline { offer, reason } if offer == o.scope.offer => {
                    self.release(o, reason);
                    return Ok(false);
                }
                _ => bail!("expected preparation"),
            }
        }
    }

    fn renew(&self, o: &Offer, attempt: Id) -> Result<()> {
        let mut s = self.lock();
        self.authorize(&s, o)?;
        let r = s.runs.get_mut(&o.scope.run).context("closed")?;
        ensure!(
            r.authority_mut(o.owner).renew(o.owner, attempt, self.now()),
            "stale lease"
        );
        Ok(())
    }

    async fn receive_frame(
        &self,
        link: &mut Link,
        o: &Offer,
        attempt: Id,
        unit: Unit,
        traffic: &mut Traffic,
    ) -> Result<bool> {
        let until = tokio::time::Instant::now() + Duration::from_secs(600);
        let mut beat = tokio::time::interval(BEAT);
        let message = loop {
            tokio::select! {
                _=tokio::time::sleep_until(until)=>bail!("render timeout"),
                _=beat.tick()=>{
                    self.renew(o, attempt)?;
                    link.send(Message::Renew{attempt,ttl_ms:LEASE_MS}).await?;
                }
                msg=link.recv()=>match msg?.1 {
                    Message::Yield{attempt:a,reason}|Message::Failed{attempt:a,reason} if a==attempt=>{
                        self.release(o,reason);
                        return Ok(false);
                    }
                    Message::Progress{attempt:a,ordinal,..} if a==attempt && ordinal==unit.ordinal=>continue,
                    other=>break other,
                },
            }
        };
        let Message::Result {
            run,
            attempt: a,
            ordinal,
            profile,
            w,
            h,
            format: 1,
            len,
            sha256,
            chunk_table_root,
            timing_ms,
            warning_codes,
        } = message
        else {
            bail!("expected result")
        };
        let recipe = o.bundle.manifest.recipe;
        ensure!(
            run == o.scope.run
                && a == attempt
                && ordinal == unit.ordinal
                && profile == o.profile
                && recipe.dimensions() == Some([w, h])
                && (1..=MAX_IMAGE as u64).contains(&len)
                && timing_ms <= 600_000
                && warning_codes.is_empty(),
            "invalid frame receipt"
        );
        {
            let s = self.lock();
            self.authorize(&s, o)?;
            ensure!(
                s.runs[&run]
                    .authority(o.owner)
                    .current(o.owner, attempt, ordinal, self.now()),
                "stale result"
            );
        }
        let scope = o.scope.result(attempt, ordinal);
        let before = traffic.output;
        // One wall-clock budget for the descriptor and all output chunks,
        // independent of each stream's own timeout. Renew during reads too:
        // a single valid stream may outlast the entire lease.
        let transfer = async {
            let table = traffic
                .receive_result(link, scope, 0, Expected::Descriptor(chunk_table_root, None))
                .await?;
            let manifest = Manifest::decode(&table)?;
            ensure!(
                manifest.sha256 == sha256 && manifest.len == len && manifest.recipe == recipe,
                "wrong result table"
            );
            let mut download = self.track(o.owner, "frame_download", len);
            let mut image = Vec::with_capacity(len as usize);
            for (i, chunk) in manifest.chunks.iter().enumerate() {
                self.renew(o, attempt)?;
                let data = traffic
                    .receive_result(link, scope, i as u32, Expected::Chunk(*chunk))
                    .await?;
                download.advance(data.len() as u64);
                image.extend_from_slice(&data);
            }
            tokio::task::spawn_blocking(move || {
                manifest.verify(&image)?;
                Ok::<_, anyhow::Error>(image)
            })
            .await?
        };
        let image = transfer_with_renewal(
            transfer,
            || self.renew(o, attempt),
            Duration::from_secs(600),
        )
        .await?;
        let digest = self
            .commit(run, o.owner, attempt, unit, image, timing_ms)
            .await?;
        if let Some(r) = self.lock().runs.get_mut(&run) {
            r.output += traffic.output - before;
        }
        link.send(Message::Committed {
            attempt,
            ordinal,
            sha256: digest,
        })
        .await?;
        Ok(true)
    }
}

/// Only home extends the lease; traffic cannot reset the overall deadline.
async fn transfer_with_renewal<T>(
    work: impl Future<Output = Result<T>>,
    mut renew: impl FnMut() -> Result<()>,
    budget: Duration,
) -> Result<T> {
    let mut beat = tokio::time::interval(BEAT);
    let deadline = tokio::time::Instant::now() + budget;
    tokio::pin!(work);
    loop {
        tokio::select! {
            biased;
            _=tokio::time::sleep_until(deadline)=>bail!("transfer timeout"),
            _=beat.tick()=>renew()?,
            result=&mut work=>return result,
        }
    }
}

#[tokio::test]
async fn slow_chunks_renew_without_extending_the_transfer_budget() {
    let mut beats = 0;
    let stalled = std::future::pending::<Result<()>>();
    let err = transfer_with_renewal(
        stalled,
        || {
            beats += 1;
            Ok(())
        },
        BEAT * 2 + Duration::from_millis(200),
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("transfer timeout"));
    assert!(beats >= 3);
}
