//! In-memory render membership. A ticket buys a connection and a probe,
//! never a scene. Only a local, one-shot permit can put members on a run.
use super::{
    Access, Home, MAX_PEERS, MAX_RUNS, PullSceneHandle, RemoteRunHandle, RunHandle, State,
};
use crate::{Hash, Id, Product, invite, random};
use anyhow::{Context, Result, bail, ensure};
use ba_protocol::farm::RunSpec;
use ba_protocol::farm::remote_run::{RemoteRunSpec, RemoteScenePin};
use iroh::{EndpointAddr, EndpointId};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
use subtle::ConstantTimeEq;

const PERMIT_SECONDS: u64 = 120;

fn identifier(value: &str) -> Option<Id> {
    let mut id = [0; 16];
    if value.len() != 32 || value.bytes().any(|b| b.is_ascii_uppercase()) {
        return None;
    }
    hex::decode_to_slice(value, &mut id).ok()?;
    Some(id)
}

struct Window {
    issued: u64,
    start: Instant,
    lifetime: u64,
}

impl Window {
    fn live(&self, now: Instant, limit: u64) -> bool {
        // `0` means unbounded on that axis. Pending invites always pass a
        // non-zero `limit` (`invite::TTL_SECS`), so unredeemed tickets still
        // expire promptly even when `self.lifetime == 0`.
        let seconds = match (limit, self.lifetime) {
            (0, 0) => return true,
            (0, l) => l,
            (lim, 0) => lim,
            (lim, l) => lim.min(l),
        };
        invite::now_unix()
            .checked_sub(self.issued)
            .is_some_and(|age| age < seconds)
            && now
                .checked_duration_since(self.start)
                .is_some_and(|age| age < Duration::from_secs(seconds))
    }
}

enum Binding {
    Pending(Hash),
    Paired(EndpointId),
    Rejected(&'static str),
}

struct Grant {
    name: String,
    document: Id,
    window: Window,
    binding: Binding,
    registered: bool,
}

impl Grant {
    fn peer(&self) -> Option<EndpointId> {
        match self.binding {
            Binding::Pending(_) | Binding::Rejected(_) => None,
            Binding::Paired(peer) => Some(peer),
        }
    }

    fn rejected(&self) -> Option<&'static str> {
        match self.binding {
            Binding::Rejected(reason) => Some(reason),
            Binding::Pending(_) | Binding::Paired(_) => None,
        }
    }

    fn live_in(&self, home: &Home, _s: &State, _id: Id) -> bool {
        if !(home.0.document)(&self.name, self.document) {
            return false;
        }
        match self.binding {
            Binding::Rejected(_) => false,
            Binding::Pending(_) => self.window.live(home.now(), invite::TTL_SECS),
            Binding::Paired(_) => self.window.live(home.now(), self.window.lifetime),
        }
    }
}

/// Pin the *grant* as well as the key. A new invite redeemed by a former
/// participant cannot inherit that key's old permits, offers or attempts.
pub(super) struct Members {
    pub document: Id,
    pub(super) peers: BTreeMap<EndpointId, Id>,
}

impl Members {
    pub(super) fn contains(&self, peer: EndpointId, invite: Id) -> bool {
        self.peers.get(&peer) == Some(&invite)
    }

    pub(super) fn peer_count(&self) -> usize {
        self.peers.len()
    }

    pub(super) fn effective_device(
        &self,
        s: &State,
        requested: crate::Device,
        skip_home: bool,
    ) -> crate::Device {
        if skip_home
            && requested == crate::Device::Cpu
            && let Some((&peer, _)) = self.peers.iter().next()
            && let Some(p) = s.peers.get(&peer)
            && p.cohort.device != crate::Device::Cpu
        {
            p.cohort.device
        } else {
            requested
        }
    }

    pub(super) fn refusal(
        &self,
        home: &Home,
        s: &State,
        spec: &RunSpec,
        skip_home: bool,
    ) -> Option<CloudRefusal> {
        let target_device = self.effective_device(s, spec.recipe.device, skip_home);
        for (&peer, &id) in &self.peers {
            if !s.cloud.bound(home, s, peer, id) {
                return Some(CloudRefusal {
                    reason: "worker_unavailable",
                    detail: "no compatible cloud worker (cloud worker grant is expired or revoked)"
                        .to_owned(),
                    hint: Some("Re-provision or re-invite the cloud worker and retry."),
                });
            }
            let Some(p) = s.peers.get(&peer) else {
                return Some(CloudRefusal {
                    reason: "worker_offline",
                    detail: "no compatible cloud worker (cloud worker is disconnected)".to_owned(),
                    hint: Some("Check `ba status` and ensure the cloud worker is connected."),
                });
            };
            if p.cloud != Some(id) {
                return Some(CloudRefusal {
                    reason: "worker_unavailable",
                    detail:
                        "no compatible cloud worker (cloud worker is no longer bound to this permit)"
                            .to_owned(),
                    hint: Some("Retry the cloud render to obtain a fresh permit."),
                });
            }
            if !p.conn.open() {
                return Some(CloudRefusal {
                    reason: "worker_offline",
                    detail: "no compatible cloud worker (cloud worker connection is closed)"
                        .to_owned(),
                    hint: Some("Check `ba status` and ensure the cloud worker is connected."),
                });
            }
            if p.state != "idle" {
                let reason = if matches!(p.state, "rendering" | "staging" | "warming" | "yielded")
                    || ba_protocol::farm::remote_run::RemoteRunStage::is_active_worker_state(p.state)
                {
                    "worker_busy"
                } else {
                    "worker_unavailable"
                };
                let extra = p.reason.map(|r| format!(", reason: {r}")).unwrap_or_default();
                return Some(CloudRefusal {
                    reason,
                    detail: format!(
                        "cloud worker is not idle (state: {}{extra})",
                        p.state
                    ),
                    hint: Some("Wait for the cloud worker to return to idle and retry."),
                });
            }
            if !home.matches_for_run(p.cohort, target_device, skip_home) {
                return Some(home.explain_cohort_mismatch(p.cohort, spec.recipe.device));
            }
        }
        None
    }

    pub(super) fn ready(&self, home: &Home, s: &State, spec: &RunSpec, skip_home: bool) -> bool {
        self.refusal(home, s, spec, skip_home).is_none()
    }
}

/// Typed diagnostic explaining why a cloud permit cannot start a render run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CloudRefusal {
    pub reason: &'static str,
    pub detail: String,
    pub hint: Option<&'static str>,
}

struct Permit {
    window: Window,
    name: String,
    members: Members,
    skip_home: bool,
}

impl Permit {
    fn refusal(&self, home: &Home, s: &State, spec: &RunSpec) -> Option<CloudRefusal> {
        if (home.0.upgrading)() {
            return Some(CloudRefusal {
                reason: "broker_upgrading",
                detail: "Home broker is draining for an upgrade".to_owned(),
                hint: Some("Retry once the Home broker upgrade completes."),
            });
        }
        if self.name != spec.session {
            return Some(CloudRefusal {
                reason: "invalid_permit",
                detail: "cloud permit belongs to a different session".to_owned(),
                hint: Some("Retry the cloud render from the matching session."),
            });
        }
        if spec.recipe.product != Product::Sequence {
            return Some(CloudRefusal {
                reason: "invalid_operation",
                detail: "cloud permits only support sequence/still farm runs".to_owned(),
                hint: None,
            });
        }
        if !self.skip_home && spec.calibration == ba_protocol::farm::Calibration::Off {
            return Some(CloudRefusal {
                reason: "invalid_calibration",
                detail: "hybrid cloud renders require farm calibration".to_owned(),
                hint: Some("Pass --cloud-only to disable calibration, or use default/strict."),
            });
        }
        if self.skip_home
            && spec.calibration == ba_protocol::farm::Calibration::Strict
            && self.members.peers.len() < 2
        {
            return Some(CloudRefusal {
                reason: "invalid_calibration",
                detail: "strict calibration with --cloud-only requires at least 2 cloud workers for cross-checking".to_owned(),
                hint: Some("Pass --count 2 (or more) or use default/off farm calibration."),
            });
        }
        if spec.worker.is_some() {
            return Some(CloudRefusal {
                reason: "invalid_operation",
                detail: "cloud renders cannot be pinned to a single --worker".to_owned(),
                hint: Some("Omit --worker for cloud renders."),
            });
        }
        if !self.window.live(home.now(), PERMIT_SECONDS) {
            return Some(CloudRefusal {
                reason: "invalid_permit",
                detail: "cloud permit expired before the render started".to_owned(),
                hint: Some("Retry the cloud render to obtain a fresh permit."),
            });
        }
        self.members.refusal(home, s, spec, self.skip_home)
    }

    fn valid(&self, home: &Home, s: &State, spec: &RunSpec) -> bool {
        self.refusal(home, s, spec).is_none()
    }
}

#[derive(Default)]
pub(super) struct Pool {
    grants: BTreeMap<Id, Grant>,
    permits: BTreeMap<Id, Permit>,
}

impl Pool {
    pub(super) fn reserved(&self, peer: EndpointId) -> bool {
        self.grants.values().any(|g| g.peer() == Some(peer))
    }

    pub(super) fn active(&self, home: &Home, s: &State) -> bool {
        self.grants.iter().any(|(&id, g)| g.live_in(home, s, id))
    }

    pub(super) fn bound(&self, home: &Home, s: &State, peer: EndpointId, id: Id) -> bool {
        self.grants
            .get(&id)
            .is_some_and(|g| g.peer() == Some(peer) && g.live_in(home, s, id))
    }

    pub(super) fn peer_for_invite(&self, value: &str) -> Option<EndpointId> {
        let id = identifier(value)?;
        self.grants.get(&id)?.peer()
    }

    /// The live lane count and its configured hourly ceiling. A stale ledger
    /// observation must not resurrect a revoked grant, and a lost lane must
    /// stop contributing to both figures before its liability is settled.
    /// Accounting and headroom still use the full ledger in Costs.
    pub(super) fn reject(&mut self, id: Id, reason: &'static str) {
        if let Some(grant) = self.grants.get_mut(&id) {
            if let Some(peer) = grant.peer() {
                self.permits.retain(|_, p| !p.members.contains(peer, id));
            }
            grant.binding = Binding::Rejected(reason);
        }
    }

    pub(super) fn active_rates(&self, s: &State, costs: &super::telemetry::Costs) -> (u32, u64) {
        let mut pods = 0u32;
        let mut hourly = 0u64;
        for (id, grant) in &self.grants {
            if grant.rejected().is_some() {
                continue;
            }
            let Some(pod) = costs.pods.get(&hex::encode(id)) else {
                continue;
            };
            if pod.retiring {
                continue;
            }
            if let Some(peer) = grant.peer() {
                match s.peers.get(&peer) {
                    Some(p)
                        if p.cloud == Some(*id)
                            && !p.health_status.is_dead()
                            && (p.conn.open() || p.state == "reconnecting") => {}
                    // Between `Pair` and `Caps` registration the pod is still
                    // joining; avoid a transient `active_pods` dip.
                    None if !grant.registered => {}
                    _ => continue,
                }
            }
            pods = pods.saturating_add(1);
            hourly = hourly.saturating_add(pod.hourly);
        }
        (pods, hourly)
    }
}

impl State {
    pub(crate) fn reject_cloud_grant(&mut self, id: Id, reason: &'static str) {
        self.cloud.reject(id, reason);
    }

    pub(crate) fn mark_cloud_registered(&mut self, id: Id) {
        if let Some(grant) = self.cloud.grants.get_mut(&id) {
            grant.registered = true;
        }
    }

    pub(super) fn revoke_cloud(&mut self, value: &str) -> bool {
        let Some(id) = identifier(value) else {
            return false;
        };
        self.remove_grant(id)
    }

    pub(super) fn remove_grant(&mut self, id: Id) -> bool {
        let Some(grant) = self.cloud.grants.remove(&id) else {
            return false;
        };
        if let Some(peer) = grant.peer() {
            self.cloud
                .permits
                .retain(|_, p| !p.members.contains(peer, id));
            // Also fence a Pair that was consumed before Caps arrived.
            self.trust.channels.revoke(peer);
            self.fence(peer, 2, b"revoked");
        }
        true
    }
}

impl Home {
    /// A document incarnation is independent of the LAN named grant index.
    /// Authorize a durably paired, non-revoked LAN peer for cloud-broker RPCs.
    /// Ephemeral cloud workers, pending invitations, unpaired peers, and revoked
    /// peers are all rejected with a distinct, actionable error.
    pub fn lan_peer_auth(
        &self,
        peer: EndpointId,
    ) -> std::result::Result<(), ba_protocol::farm::cloud_broker::BrokerError> {
        use ba_protocol::farm::cloud_broker::{BrokerError, BrokerErrorKind};
        let s = self.lock();
        if !s.trust.is_home() {
            return Err(BrokerError::new(
                BrokerErrorKind::Unavailable,
                "this broker is not a Home",
            ));
        }
        if s.trust.admitted(peer) {
            return Ok(());
        }
        if s.trust.is_revoked(peer) {
            return Err(BrokerError::new(
                BrokerErrorKind::Revoked,
                format!(
                    "peer {peer} was revoked on Home; re-pair with `ba --session NAME worker host {peer}`"
                ),
            ));
        }
        Err(BrokerError::new(
            BrokerErrorKind::Unauthorized,
            format!(
                "peer {peer} is not a paired LAN peer on Home; authorize it with `ba --session NAME worker host {peer}`"
            ),
        ))
    }

    /// Without an authoritative supervisor callback cloud access stays shut.
    pub fn with_document_check(
        mut self,
        check: impl Fn(&str, Id) -> bool + Send + Sync + 'static,
    ) -> Self {
        std::sync::Arc::get_mut(&mut self.0)
            .expect("configure before sharing")
            .document = Box::new(check);
        self
    }

    pub fn invite(
        &self,
        name: &str,
        document: Id,
        addr: EndpointAddr,
        lifetime_s: u64,
    ) -> Result<(String, String)> {
        let mut s = self.lock();
        ensure!(
            !(self.0.upgrading)()
                && s.trust.is_home()
                && (1..=64).contains(&name.len())
                && name.as_bytes()[0].is_ascii_alphanumeric()
                && name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
                && (self.0.document)(name, document),
            "cloud invitation unavailable"
        );
        if s.cloud.grants.len() >= MAX_PEERS
            && let Some(evict) = s
                .cloud
                .grants
                .iter()
                .find_map(|(&id, g)| g.rejected().map(|_| id))
        {
            s.cloud.grants.remove(&evict);
        }
        ensure!(s.cloud.grants.len() < MAX_PEERS, "cloud pool full");
        let start = self.now();
        let ticket = invite::cloud::issue(&s.trust.key(), addr, name, document, lifetime_s)?;
        ensure!(
            !s.cloud.grants.contains_key(&ticket.id),
            "duplicate invitation"
        );
        s.cloud.grants.insert(
            ticket.id,
            Grant {
                name: name.to_owned(),
                document,
                window: Window {
                    issued: ticket.issued,
                    start,
                    lifetime: lifetime_s,
                },
                binding: Binding::Pending(ticket.digest),
                registered: false,
            },
        );
        Ok((hex::encode(ticket.id), ticket.encoded))
    }

    /// Issue a signed single-use bootstrap invitation without an artificial pool-count ceiling.
    pub fn invite_unbounded(
        &self,
        name: &str,
        document: Id,
        addr: EndpointAddr,
        lifetime_s: u64,
    ) -> Result<(Id, String)> {
        let mut s = self.lock();
        ensure!(
            !(self.0.upgrading)()
                && s.trust.is_home()
                && (1..=64).contains(&name.len())
                && name.as_bytes()[0].is_ascii_alphanumeric()
                && name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
                && (self.0.document)(name, document),
            "cloud invitation unavailable"
        );
        let start = self.now();
        let ticket = invite::cloud::issue(&s.trust.key(), addr, name, document, lifetime_s)?;
        ensure!(
            !s.cloud.grants.contains_key(&ticket.id),
            "duplicate invitation"
        );
        s.cloud.grants.insert(
            ticket.id,
            Grant {
                name: name.to_owned(),
                document,
                window: Window {
                    issued: ticket.issued,
                    start,
                    lifetime: lifetime_s,
                },
                binding: Binding::Pending(ticket.digest),
                registered: false,
            },
        );
        Ok((ticket.id, ticket.encoded))
    }

    /// Snapshot currently paired live cloud grant `(EndpointId, grant_id)` bindings for `name` + `document`.
    pub fn paired_cloud_members(&self, name: &str, document: Id) -> BTreeMap<EndpointId, Id> {
        let s = self.lock();
        let mut out = BTreeMap::new();
        for (&id, grant) in &s.cloud.grants {
            if grant.name == name
                && grant.document == document
                && grant.live_in(self, &s, id)
                && let Some(peer) = grant.peer()
                && s.peers
                    .get(&peer)
                    .is_some_and(|p| p.cloud == Some(id) && p.conn.open())
            {
                out.insert(peer, id);
            }
        }
        out
    }

    pub fn invite_state(&self, id: &str) -> &'static str {
        let s = self.lock();
        let Some(grant) = identifier(id)
            .and_then(|gid| s.cloud.grants.get(&gid).map(|g| (gid, g)))
            .filter(|(gid, grant)| grant.live_in(self, &s, *gid))
            .map(|(_, grant)| grant)
        else {
            return "gone";
        };
        match grant.peer().and_then(|peer| s.peers.get(&peer)) {
            Some(p) if p.state == "reconnecting" => "reconnecting",
            // A new transport epoch may still be flushing the old epoch's
            // receipts or rendering rebound work before advertising Ready.
            Some(p) if p.conn.open() => {
                if matches!(p.state, "staging" | "reserved")
                    || ba_protocol::farm::remote_run::RemoteRunStage::is_active_worker_state(p.state)
                    || p.outbox_frames != 0
                    || s.assignments().contains_key(&p.owner)
                {
                    "busy"
                } else if p.state == "idle" {
                    "idle"
                } else {
                    "pending"
                }
            }
            _ => "pending",
        }
    }

    /// Terminal rejection reason recorded for a disposable cloud invitation
    /// (for example `"abi_mismatch"` when an incompatible worker image paired).
    pub fn invite_rejection(&self, id: &str) -> Option<&'static str> {
        let s = self.lock();
        identifier(id)
            .and_then(|id| s.cloud.grants.get(&id))
            .and_then(Grant::rejected)
    }

    /// Called by the broker timer. Per-handoff checks do not rely on the
    /// timer firing promptly: the windows and document are checked there too.
    pub fn expire_invites(&self) {
        let mut s = self.lock();
        s.cloud
            .permits
            .retain(|_, p| p.window.live(self.now(), PERMIT_SECONDS));
        let expired: Vec<_> = s
            .cloud
            .grants
            .iter()
            .filter_map(|(&id, g)| {
                let keep_rejection = g.rejected().is_some()
                    && g.window.live(self.now(), invite::TTL_SECS)
                    && (self.0.document)(&g.name, g.document);
                (!g.live_in(self, &s, id) && !keep_rejection).then_some(id)
            })
            .collect();
        if !expired.is_empty() {
            for id in expired {
                s.remove_grant(id);
            }
            self.0.changed.notify_waiters();
        }
    }

    pub(crate) fn can_handshake(&self, s: &State, peer: EndpointId) -> bool {
        s.trust.admitted(peer)
            || s.trust.pending(peer)
            || s.cloud.grants.iter().any(|(&id, g)| {
                (matches!(g.binding, Binding::Pending(_)) || g.peer() == Some(peer))
                    && g.live_in(self, s, id)
            })
    }

    /// Dispatch by invitation ID, never by retrying another form of auth
    /// after a failed proof. Pair and Resume share the broker's lease lock.
    pub(crate) fn pair(
        &self,
        s: &mut State,
        peer: EndpointId,
        id: Id,
        nonce: Hash,
    ) -> Result<Option<Id>> {
        ensure!(!s.cloud.reserved(peer), "already paired");
        if !s.cloud.grants.contains_key(&id) {
            s.trust.redeem(peer, id, nonce)?;
            return Ok(None);
        }
        let grant_live = s
            .cloud
            .grants
            .get(&id)
            .is_some_and(|g| g.live_in(self, s, id));
        ensure!(
            s.trust.may_bind_cloud(peer) && grant_live,
            "pairing refused"
        );
        let grant = s.cloud.grants.get_mut(&id).unwrap();
        let Binding::Pending(expected) = &grant.binding else {
            anyhow::bail!("invitation consumed");
        };
        ensure!(
            bool::from(expected.ct_eq(&invite::cloud::digest(id, nonce))),
            "pairing refused"
        );
        grant.binding = Binding::Paired(peer);
        Ok(Some(id))
    }

    pub(crate) fn resume(&self, s: &State, peer: EndpointId) -> Result<Option<Id>> {
        if s.trust.admitted(peer) {
            return Ok(None);
        }
        let id = s
            .cloud
            .grants
            .iter()
            .find_map(|(&id, g)| (g.peer() == Some(peer) && g.live_in(self, s, id)).then_some(id))
            .context("no grant")?;
        Ok(Some(id))
    }

    pub fn permit(&self, name: &str, document: Id, invites: &[String]) -> Result<String> {
        self.permit_with_options(name, document, invites, false)
    }

    pub fn permit_with_options(
        &self,
        name: &str,
        document: Id,
        invites: &[String],
        skip_home: bool,
    ) -> Result<String> {
        let mut s = self.lock();
        ensure!(
            !(self.0.upgrading)()
                && (1..=MAX_PEERS).contains(&invites.len())
                && s.cloud.permits.len() < MAX_RUNS,
            "cloud permit unavailable"
        );
        let mut peers = BTreeMap::new();
        for value in invites {
            let id = identifier(value).context("invalid invite id")?;
            let grant = s.cloud.grants.get(&id).context("no grant")?;
            let peer = grant.peer().context("worker not paired")?;
            ensure!(
                grant.name == name
                    && grant.document == document
                    && grant.live_in(self, &s, id)
                    && s.peers.get(&peer).is_some_and(|p| {
                        p.cloud == Some(id) && p.conn.open() && p.state == "idle"
                    }),
                "worker not available for this document"
            );
            ensure!(peers.insert(peer, id).is_none(), "duplicate worker");
        }
        let id = random();
        ensure!(!s.cloud.permits.contains_key(&id), "duplicate permit");
        s.cloud.permits.insert(
            id,
            Permit {
                name: name.to_owned(),
                members: Members { document, peers },
                skip_home,
                window: Window {
                    issued: invite::now_unix(),
                    start: self.now(),
                    lifetime: PERMIT_SECONDS,
                },
            },
        );
        Ok(hex::encode(id))
    }

    pub fn permit_skips_home(&self, permit: &str) -> bool {
        let s = self.lock();
        identifier(permit)
            .and_then(|id| s.cloud.permits.get(&id))
            .is_some_and(|p| p.skip_home)
    }

    /// Return the exact reason a cloud permit cannot start `spec`, or `None` if ready.
    pub fn explain_cloud_refusal(
        &self,
        name: &str,
        permit: &str,
        spec: &RunSpec,
    ) -> Option<CloudRefusal> {
        let s = self.lock();
        if name != spec.session {
            return Some(CloudRefusal {
                reason: "invalid_permit",
                detail: "cloud permit belongs to a different session".to_owned(),
                hint: Some("Retry the cloud render from the matching session."),
            });
        }
        let Some(p) = identifier(permit).and_then(|id| s.cloud.permits.get(&id)) else {
            return Some(CloudRefusal {
                reason: "invalid_permit",
                detail: "cloud permit is missing, expired, or already consumed".to_owned(),
                hint: Some("Retry the cloud render to obtain a fresh permit."),
            });
        };
        p.refusal(self, &s, spec)
    }

    pub fn can_start_cloud(&self, name: &str, permit: &str, spec: &RunSpec) -> bool {
        self.explain_cloud_refusal(name, permit, spec).is_none()
    }

    pub fn start_cloud_bytes(
        &self,
        mut spec: RunSpec,
        generation: Option<Id>,
        permit: &str,
        scene: impl AsRef<[u8]> + Send + Sync + 'static,
    ) -> Result<Option<RunHandle>> {
        let (members, skip_home) = {
            let mut s = self.lock();
            let Some(p) = identifier(permit).and_then(|id| s.cloud.permits.remove(&id)) else {
                return Ok(None);
            };
            if !p.valid(self, &s, &spec) {
                return Ok(None);
            }
            spec.recipe.device = p
                .members
                .effective_device(&s, spec.recipe.device, p.skip_home);
            (p.members, p.skip_home)
        };
        let access = Access {
            lan: generation,
            cloud: Some(members),
            skip_home,
        };
        self.start_scoped(spec, access, scene)
    }

    pub fn start_cloud_stream(
        &self,
        mut spec: RunSpec,
        generation: Option<Id>,
        permit: &str,
        size: u64,
        source: impl std::io::Read,
    ) -> Result<Option<RunHandle>> {
        // Consume before reading any bytes, including on an interrupted upload.
        // An operation ID cannot be used to stage two competing scenes.
        let (members, skip_home) = {
            let mut s = self.lock();
            let Some(p) = identifier(permit).and_then(|id| s.cloud.permits.remove(&id)) else {
                return Ok(None);
            };
            if !p.valid(self, &s, &spec) {
                return Ok(None);
            }
            spec.recipe.device = p
                .members
                .effective_device(&s, spec.recipe.device, p.skip_home);
            (p.members, p.skip_home)
        };
        let access = Access {
            lan: generation,
            cloud: Some(members),
            skip_home,
        };
        self.start_scoped(spec, access, self.read_scene(size, source)?)
    }

    fn take_remote_permit(&self, permit: &str, session: &str) -> Result<Permit> {
        let mut s = self.lock();
        if (self.0.upgrading)() {
            bail!(
                "broker_upgrading: Home broker is draining for an upgrade; retry once the upgrade completes"
            );
        }
        let Some(p) = identifier(permit).and_then(|id| s.cloud.permits.remove(&id)) else {
            bail!(
                "invalid_permit: cloud permit is missing, expired, or already consumed; retry the cloud operation to obtain a fresh permit"
            );
        };
        if p.name != session {
            bail!("invalid_permit: cloud permit belongs to a different session");
        }
        if !p.window.live(self.now(), PERMIT_SECONDS) {
            bail!(
                "invalid_permit: cloud permit expired before the remote operation started; retry the cloud operation to obtain a fresh permit"
            );
        }
        if !(self.0.document)(&p.name, p.members.document) {
            bail!(
                "invalid_permit: cloud permit is no longer live for this session document; retry the cloud operation"
            );
        }
        Ok(p)
    }

    pub fn start_cloud_remote_run(
        &self,
        session: &str,
        generation: Option<Id>,
        permit: &str,
        spec: &RemoteRunSpec,
        bundle_path: &Path,
    ) -> Result<RemoteRunHandle> {
        let p = self.take_remote_permit(permit, session)?;
        let access = Access {
            lan: generation,
            cloud: Some(p.members),
            skip_home: true,
        };
        self.start_remote_run_op(session, access, None, spec, bundle_path)
    }

    pub fn start_cloud_pull_scene(
        &self,
        session: &str,
        generation: Option<Id>,
        permit: &str,
        pin: &RemoteScenePin,
        dest_path: PathBuf,
    ) -> Result<PullSceneHandle> {
        let p = self.take_remote_permit(permit, session)?;
        let access = Access {
            lan: generation,
            cloud: Some(p.members),
            skip_home: true,
        };
        self.start_pull_scene_op(session, access, pin, dest_path)
    }

    pub fn start_cloud_remote(
        &self,
        mut spec: RunSpec,
        generation: Option<Id>,
        permit: &str,
        pin: &RemoteScenePin,
    ) -> Result<RunHandle> {
        let members = {
            let mut s = self.lock();
            if (self.0.upgrading)() {
                bail!(
                    "broker_upgrading: Home broker is draining for an upgrade; retry once the upgrade completes"
                );
            }
            let Some(p) = identifier(permit).and_then(|id| s.cloud.permits.remove(&id)) else {
                bail!(
                    "invalid_permit: cloud permit is missing, expired, or already consumed; retry the cloud render to obtain a fresh permit"
                );
            };
            if let Some(refusal) = p.refusal(self, &s, &spec) {
                bail!(
                    "cloud_permit_refused ({}): {}{}",
                    refusal.reason,
                    refusal.detail,
                    refusal
                        .hint
                        .map(|h| format!(" — {h}"))
                        .unwrap_or_default()
                );
            }
            spec.recipe.device = p.members.effective_device(&s, spec.recipe.device, true);
            p.members
        };
        let access = Access {
            lan: generation,
            cloud: Some(members),
            skip_home: true,
        };
        self.start_remote_payload(spec, access, pin, None)
    }
}

#[cfg(test)]
mod tests;
