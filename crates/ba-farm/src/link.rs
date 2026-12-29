//! One ordered control stream. A reader owns the partial frame, so timing
//! out or cancelling a consumer can never lose bytes in the next message.
use crate::{
    Hash, Id,
    channels::Control,
    random,
    trust::Trust,
    wire::StreamClass,
    wire::{Message, Reader, Writer},
};
use anyhow::{Result, bail, ensure};
use iroh::endpoint::{Connection, RecvStream, SendStream};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::{
    sync::{mpsc, oneshot},
    task::JoinSet,
    time::{Instant, MissedTickBehavior, interval, timeout},
};

pub const HELLO: Duration = Duration::from_secs(5);
pub const HEARTBEAT_MS: u32 = 3000;
pub const LEASE_MS: u32 = 15_000;
pub const BEAT: Duration = Duration::from_millis(HEARTBEAT_MS as u64);

pub(crate) struct Hello {
    metered_home: bool,
    control: Control,
    pub conn: Connection,
    pub send: SendStream,
    pub recv: RecvStream,
    pub reader: Reader,
    pub writer: Writer,
}

type Outbound = (Message, Option<oneshot::Sender<u64>>);

pub(crate) struct LinkSwarmCtx {
    pub conn: Connection,
    pub epoch: u64,
    pub fence: Fence,
}

pub(crate) type SwarmUpgradeHook = Arc<dyn Fn(LinkSwarmCtx, Id, Vec<u8>) + Send + Sync>;
pub(crate) type SwarmRevokeHook = Arc<dyn Fn(Option<Id>) + Send + Sync>;
pub(crate) type SeedChunksHook = Arc<dyn Fn(LinkSwarmCtx, Id, Vec<u8>, Vec<u8>) + Send + Sync>;

struct SwarmInbox {
    awaiting_offer: bool,
    active_seeding_run: Option<Id>,
    pre_offer: Option<(Id, Vec<u8>)>,
    on_upgrade: Option<SwarmUpgradeHook>,
    on_revoke: Option<SwarmRevokeHook>,
    on_seed_chunks: Option<SeedChunksHook>,
}

impl Default for SwarmInbox {
    fn default() -> Self {
        Self {
            awaiting_offer: true,
            active_seeding_run: None,
            pre_offer: None,
            on_upgrade: None,
            on_revoke: None,
            on_seed_chunks: None,
        }
    }
}

#[derive(Clone)]
pub(crate) struct LinkGrantSender {
    tx: mpsc::Sender<Outbound>,
    conn: Connection,
    seed_budget: Arc<Mutex<std::sync::Weak<SeedBudget>>>,
    aux_seed_budgets: AuxSeedBudgets,
}

pub(crate) struct Link {
    pub peer_limiter: Arc<crate::channels::ChannelLimiter>,
    control: Option<Control>,
    pub conn: Connection,
    pub epoch: u64,
    tx: mpsc::Sender<Outbound>,
    rx: mpsc::Receiver<(u64, Message)>,
    _tasks: JoinSet<()>,
    // The reader can fence an in-flight peer transfer even while the
    // consumer is blocked on disk, a render or another QUIC stream.
    swarm: Arc<Mutex<Fence>>,
    swarm_inbox: Arc<Mutex<SwarmInbox>>,
    seed_budget: Arc<Mutex<std::sync::Weak<SeedBudget>>>,
    aux_fences: Arc<Mutex<BTreeMap<Id, Fence>>>,
    aux_seed_budgets: AuxSeedBudgets,
    protocol_error: Arc<std::sync::atomic::AtomicBool>,
    swarm_worker: bool,
}

// The run's Revoker is the only strong owner. A relay request can only
// debit this link's issued grant, never select another run's budget.
struct SeedBudget {
    run: Id,
    traffic: crate::transfer::Traffic,
    scope: Arc<crate::swarm::RelayScope>,
}

type PendingCredit = Option<(u64, oneshot::Sender<bool>)>;
type AuxSeedBudgets = Arc<Mutex<BTreeMap<Id, std::sync::Weak<SeedBudget>>>>;

// One authenticated control stream per epoch. Only the home can renew
// an installed grant; neither bulk traffic nor a seeder can extend it.
#[derive(Clone, Default)]
pub(crate) struct Fence {
    run: Id,
    pub cancel: crate::CancellationToken,
    /// Run-scoped cancellation for 1-hop mesh relaying: NOT cancelled by offer
    /// `Release`, ONLY by `RevokeSwarm`, `Cancel`, or link teardown.
    pub mesh_cancel: crate::CancellationToken,
    expiry: Arc<Mutex<Option<Instant>>>,
    credit_tx: Option<mpsc::Sender<Outbound>>,
    credit_lock: Arc<tokio::sync::Mutex<()>>,
    pending: Arc<Mutex<PendingCredit>>,
}

impl Fence {
    // At most one outstanding request per sender. The reader handles
    // replies independently of Need/DataAck and render progress. A cancelled
    // or late response cannot be applied to a different leaf.
    pub async fn reserve_relay(&self, recipient: Hash, leaf: Hash) -> Result<()> {
        let tx = self
            .credit_tx
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("direct only"))?;
        timeout(HELLO, async {
            let _serial = self.credit_lock.lock().await;
            ensure!(
                !self.cancel.is_cancelled() && Instant::now() < self.deadline(),
                "revoked"
            );
            let nonce = u64::from_be_bytes(random());
            let (send, recv) = oneshot::channel();
            *self.pending.lock().unwrap() = Some((nonce, send));
            tx.send((
                Message::SeedCredit {
                    run: self.run,
                    nonce,
                    recipient,
                    leaf,
                },
                None,
            ))
            .await
            .map_err(|_| anyhow::anyhow!("home closed"))?;
            ensure!(recv.await?, "relay budget refused");
            Ok(())
        })
        .await?
    }

    pub fn install(&self, remaining: Duration) {
        *self.expiry.lock().unwrap() = Some(Instant::now() + remaining);
    }

    pub fn ensure_installed(&self, remaining: Duration) {
        let mut expiry = self.expiry.lock().unwrap();
        if expiry.is_none() {
            *expiry = Some(Instant::now() + remaining);
        }
    }

    pub fn deadline(&self) -> Instant {
        self.expiry.lock().unwrap().unwrap_or_else(Instant::now)
    }

    fn heartbeat(&self, active: &[Id]) {
        if active != [self.run] || self.mesh_cancel.is_cancelled() || self.cancel.is_cancelled() {
            return;
        }
        let now = Instant::now();
        let mut expiry = self.expiry.lock().unwrap();
        if let Some(until) = expiry.as_mut()
            && now < *until
        {
            *until = (*until).max(now + Duration::from_secs(crate::swarm::TTL));
        }
    }
}

#[derive(Clone)]
pub(crate) struct HomeLinkHandle {
    pub conn: Connection,
    pub epoch: u64,
    swarm: Arc<Mutex<Fence>>,
    aux_fences: Arc<Mutex<BTreeMap<Id, Fence>>>,
    credit_tx: Option<mpsc::Sender<Outbound>>,
}

impl HomeLinkHandle {
    pub fn fence_for_run(&self, run: Id) -> Option<Fence> {
        if self.conn.close_reason().is_some() {
            return None;
        }
        if let Some(fence) = self.aux_fences.lock().unwrap().get(&run) {
            if fence.cancel.is_cancelled() || fence.mesh_cancel.is_cancelled() {
                return None;
            }
            return Some(fence.clone());
        }
        let mut token = self.swarm.lock().unwrap();
        if token.run == run {
            if token.cancel.is_cancelled() || token.mesh_cancel.is_cancelled() {
                return None;
            }
            return Some(token.clone());
        }
        if token.run == [0; 16] || token.cancel.is_cancelled() {
            token.cancel.cancel();
            token.mesh_cancel.cancel();
            *token = Fence {
                run,
                credit_tx: self.credit_tx.clone(),
                ..Fence::default()
            };
            return Some(token.clone());
        }
        Some(Fence {
            run,
            credit_tx: None,
            ..Fence::default()
        })
    }

    /// Auxiliary grants never replace the primary run fence.
    pub fn aux_fence_for_run(&self, run: Id) -> Option<Fence> {
        if self.conn.close_reason().is_some() {
            return None;
        }
        let mut fences = self.aux_fences.lock().unwrap();
        let fence = fences.entry(run).or_insert_with(|| Fence {
            run,
            credit_tx: self.credit_tx.clone(),
            ..Fence::default()
        });
        if fence.cancel.is_cancelled() || fence.mesh_cancel.is_cancelled() {
            return None;
        }
        Some(fence.clone())
    }
}

impl Hello {
    pub async fn new(conn: Connection, initiator: bool, control: Control) -> Result<Self> {
        let (send, recv) = if initiator {
            conn.open_bi().await?
        } else {
            conn.accept_bi().await?
        };
        StreamClass::Control.apply(&send)?;
        Ok(Self {
            metered_home: !initiator && crate::wire::metered(conn.alpn()),
            control,
            conn,
            send,
            recv,
            reader: Reader::new(),
            writer: Writer::new(),
        })
    }

    pub fn finish(self, epoch: u64) -> Link {
        let Self {
            metered_home,
            control,
            conn,
            mut send,
            mut recv,
            mut reader,
            mut writer,
        } = self;
        reader.set_epoch(epoch);
        writer.set_epoch(epoch);
        let (tx, mut queue) = mpsc::channel::<Outbound>(8);
        let (deliver, rx) = mpsc::channel(8);
        let mut tasks = JoinSet::new();
        let swarm = Arc::new(Mutex::new(Fence::default()));
        let swarm_inbox = Arc::new(Mutex::new(SwarmInbox::default()));
        let protocol_error = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let seed_budget = Arc::new(Mutex::new(std::sync::Weak::<SeedBudget>::new()));
        let budget = seed_budget.clone();
        let aux_fences = Arc::new(Mutex::new(BTreeMap::<Id, Fence>::new()));
        let aux_fences_task = aux_fences.clone();
        let aux_seed_budgets = Arc::new(Mutex::new(BTreeMap::<Id, std::sync::Weak<SeedBudget>>::new()));
        let aux_budgets = aux_seed_budgets.clone();
        let swarm_capable = crate::wire::metered(conn.alpn());
        let fence = swarm.clone();
        let inbox = swarm_inbox.clone();
        let proto_flag = protocol_error.clone();
        let replies = tx.clone();
        let closing = conn.clone();
        tasks.spawn(async move {
            loop {
                let frame = match timeout(BEAT * 5, reader.recv(&mut recv)).await {
                    Ok(Ok(item)) => item,
                    Ok(Err(_)) => {
                        if closing.close_reason().is_none() {
                            proto_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                        break;
                    }
                    Err(_) => break,
                };
                let (seq, msg) = frame;
                match &msg {
                    Message::SeedCredit {
                        run,
                        nonce,
                        recipient,
                        leaf,
                    } if metered_home => {
                        let matched = {
                            let primary = budget.lock().unwrap().upgrade();
                            primary.filter(|b| b.run == *run).or_else(|| {
                                aux_budgets
                                    .lock()
                                    .unwrap()
                                    .get(run)
                                    .and_then(|w| w.upgrade())
                            })
                        };
                        let allowed = matched.is_some_and(|b| {
                            b.scope.charge(
                                *closing.remote_id().as_bytes(),
                                *recipient,
                                *leaf,
                                &b.traffic,
                            )
                        });
                        if replies
                            .try_send((
                                Message::SeedBudget {
                                    nonce: *nonce,
                                    allowed,
                                },
                                None,
                            ))
                            .is_err()
                        {
                            break;
                        }
                        continue;
                    }
                    Message::SeedBudget { nonce, allowed } if swarm_capable && !metered_home => {
                        let primary = {
                            let token = fence.lock().unwrap();
                            let mut pending = token.pending.lock().unwrap();
                            pending.take_if(|(id, _)| id == nonce)
                        };
                        if let Some((_, reply)) = primary {
                            let _ = reply.send(*allowed);
                        } else {
                            let fences = aux_fences_task.lock().unwrap();
                            for token in fences.values() {
                                let mut pending = token.pending.lock().unwrap();
                                if let Some((_, reply)) = pending.take_if(|(id, _)| id == nonce) {
                                    let _ = reply.send(*allowed);
                                    break;
                                }
                            }
                        }
                        continue;
                    }
                    Message::SeedChunks { run, grant, chunks } => {
                        if metered_home || !swarm_capable {
                            proto_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                            break;
                        }
                        let aux_fence = {
                            let mut fences = aux_fences_task.lock().unwrap();
                            let token = fences.entry(*run).or_insert_with(|| Fence {
                                run: *run,
                                credit_tx: Some(replies.clone()),
                                ..Fence::default()
                            });
                            if token.cancel.is_cancelled() || token.mesh_cancel.is_cancelled() {
                                *token = Fence {
                                    run: *run,
                                    credit_tx: Some(replies.clone()),
                                    ..Fence::default()
                                };
                            }
                            token.clone()
                        };
                        let hook = inbox.lock().unwrap().on_seed_chunks.clone();
                        if let Some(hook) = hook {
                            hook(
                                LinkSwarmCtx {
                                    conn: closing.clone(),
                                    epoch,
                                    fence: aux_fence,
                                },
                                *run,
                                grant.clone(),
                                chunks.clone(),
                            );
                        }
                        continue;
                    }
                    Message::Ping { active, .. } => fence.lock().unwrap().heartbeat(active),
                    Message::Swarm { run, grant } => {
                        let intercepted = inbox.lock().unwrap().on_upgrade.is_some();
                        if intercepted && (metered_home || !swarm_capable) {
                            proto_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                            break;
                        }
                        let current_fence = {
                            let mut token = fence.lock().unwrap();
                            if intercepted
                                && token.run == *run
                                && !token.cancel.is_cancelled()
                                && !token.mesh_cancel.is_cancelled()
                            {
                                token.clone()
                            } else {
                                token.cancel.cancel();
                                token.mesh_cancel.cancel();
                                *token = Fence {
                                    run: *run,
                                    credit_tx: (swarm_capable && !metered_home)
                                        .then(|| replies.clone()),
                                    ..Fence::default()
                                };
                                token.clone()
                            }
                        };
                        if intercepted {
                            let upgrade = {
                                let mut guard = inbox.lock().unwrap();
                                let same_seeding = guard.active_seeding_run == Some(*run);
                                if guard.awaiting_offer {
                                    guard.pre_offer = Some((*run, grant.clone()));
                                    if same_seeding {
                                        guard.on_upgrade.clone()
                                    } else {
                                        None
                                    }
                                } else {
                                    guard.on_upgrade.clone()
                                }
                            };
                            if let Some(hook) = upgrade {
                                hook(
                                    LinkSwarmCtx {
                                        conn: closing.clone(),
                                        epoch,
                                        fence: current_fence,
                                    },
                                    *run,
                                    grant.clone(),
                                );
                            }
                            continue;
                        }
                    }
                    Message::RevokeSwarm { run } => {
                        let revoke_hook = {
                            let mut guard = inbox.lock().unwrap();
                            if guard.pre_offer.as_ref().is_some_and(|(r, _)| r == run) {
                                guard.pre_offer = None;
                            }
                            if guard.active_seeding_run == Some(*run) {
                                guard.active_seeding_run = None;
                            }
                            guard.on_revoke.clone()
                        };
                        let token = fence.lock().unwrap();
                        if token.run == *run {
                            token.cancel.cancel();
                            token.mesh_cancel.cancel();
                        }
                        drop(token);
                        if let Some(aux) = aux_fences_task.lock().unwrap().remove(run) {
                            aux.cancel.cancel();
                            aux.mesh_cancel.cancel();
                        }
                        if let Some(hook) = revoke_hook {
                            hook(Some(*run));
                        }
                        continue;
                    }
                    Message::Cancel { run, .. } => {
                        let revoke_hook = {
                            let mut guard = inbox.lock().unwrap();
                            guard.pre_offer = None;
                            if guard.active_seeding_run == Some(*run) {
                                guard.active_seeding_run = None;
                            }
                            guard.on_revoke.clone()
                        };
                        let token = fence.lock().unwrap();
                        token.cancel.cancel();
                        token.mesh_cancel.cancel();
                        drop(token);
                        if let Some(aux) = aux_fences_task.lock().unwrap().remove(run) {
                            aux.cancel.cancel();
                            aux.mesh_cancel.cancel();
                        }
                        if let Some(hook) = revoke_hook {
                            hook(Some(*run));
                        }
                    }
                    _ => {}
                }
                let ok = match msg {
                    Message::Ping { nonce, .. } => replies
                        .try_send((
                            Message::Pong {
                                nonce,
                                active: vec![],
                            },
                            None,
                        ))
                        .is_ok(),
                    Message::Pong { .. } => true,
                    // A warm seeder can finish many leaves before Home has
                    // consumed any reports. Stop reading (QUIC flow control)
                    // rather than dropping receipts or growing the queue.
                    // Never delay the worker-side revoke/cancel reader.
                    other if metered_home => {
                        matches!(timeout(BEAT, deliver.send((seq, other))).await, Ok(Ok(())))
                    }
                    other => deliver.try_send((seq, other)).is_ok(),
                };
                if !ok {
                    break;
                }
            }
            {
                let mut fences = aux_fences_task.lock().unwrap();
                for (_, token) in std::mem::take(&mut *fences) {
                    token.cancel.cancel();
                    token.mesh_cancel.cancel();
                }
            }
            if closing.close_reason().is_none() {
                closing.close(1u32.into(), b"control");
            }
        });
        let closing = conn.clone();
        tasks.spawn(async move {
            let mut seeding = None;
            let mut heartbeat = interval(BEAT);
            heartbeat.set_missed_tick_behavior(MissedTickBehavior::Skip);
            heartbeat.tick().await;
            loop {
                let (msg,ack) = tokio::select! {
                    item = queue.recv() => match item { Some(item)=>item, None=>break },
                    _ = heartbeat.tick() => (Message::Ping {nonce:u64::from_be_bytes(random()),active:seeding.into_iter().collect()},None)
                };
                match &msg {
                    Message::Swarm { run, .. } => seeding = Some(*run),
                    Message::RevokeSwarm { run } if seeding == Some(*run) => seeding = None,
                    Message::Cancel { .. } => seeding = None,
                    _ => {}
                }
                let Ok(Ok(seq)) = timeout(BEAT * 3, writer.send(&mut send,&msg)).await else { break; };
                if let Some(ack) = ack {let _ = ack.send(seq);}
            }
            if closing.close_reason().is_none() {
                closing.close(1u32.into(), b"control");
            }
        });
        let peer_limiter = control.peer.clone();
        Link {
            peer_limiter,
            control: Some(control),
            conn,
            epoch,
            tx,
            rx,
            _tasks: tasks,
            swarm,
            swarm_inbox,
            seed_budget,
            aux_fences,
            aux_seed_budgets,
            protocol_error,
            swarm_worker: swarm_capable && !metered_home,
        }
    }
}

/// Held only by the owning run. A full control queue fails closed.
pub(crate) struct Revoker {
    tx: mpsc::Sender<Outbound>,
    conn: Connection,
    seed_budget: Arc<Mutex<std::sync::Weak<SeedBudget>>>,
    aux_seed_budgets: Option<AuxSeedBudgets>,
    budget: Arc<SeedBudget>,
}

impl Revoker {
    pub fn upgrade(
        &mut self,
        grant: Vec<u8>,
        relay_bytes: Arc<std::sync::atomic::AtomicU64>,
        scope: Arc<crate::swarm::RelayScope>,
    ) -> Result<()> {
        let run = self.budget.run;
        let budget = Arc::new(SeedBudget {
            run,
            traffic: crate::transfer::Traffic {
                relay_bytes,
                ..Default::default()
            },
            scope,
        });
        *self.seed_budget.lock().unwrap() = Arc::downgrade(&budget);
        self.budget = budget;
        ensure!(
            self.tx
                .try_send((Message::Swarm { run, grant }, None))
                .is_ok(),
            "control backpressure"
        );
        Ok(())
    }
}

impl Drop for Revoker {
    fn drop(&mut self) {
        if let Some(aux) = &self.aux_seed_budgets {
            let weak = Arc::downgrade(&self.budget);
            let mut map = aux.lock().unwrap();
            if map
                .get(&self.budget.run)
                .is_some_and(|w| std::sync::Weak::ptr_eq(w, &weak))
            {
                map.remove(&self.budget.run);
            }
        }
        if self
            .tx
            .try_send((
                Message::RevokeSwarm {
                    run: self.budget.run,
                },
                None,
            ))
            .is_err()
        {
            self.conn.close(1u32.into(), b"swarm ended");
        }
    }
}

impl LinkGrantSender {
    pub fn grant(
        &self,
        run: Id,
        grant: Vec<u8>,
        relay_bytes: Arc<std::sync::atomic::AtomicU64>,
        scope: Arc<crate::swarm::RelayScope>,
    ) -> Result<Revoker> {
        let budget = Arc::new(SeedBudget {
            run,
            traffic: crate::transfer::Traffic {
                relay_bytes,
                ..Default::default()
            },
            scope,
        });
        *self.seed_budget.lock().unwrap() = Arc::downgrade(&budget);
        ensure!(
            self.tx
                .try_send((Message::Swarm { run, grant }, None))
                .is_ok(),
            "control backpressure"
        );
        Ok(Revoker {
            tx: self.tx.clone(),
            conn: self.conn.clone(),
            seed_budget: self.seed_budget.clone(),
            aux_seed_budgets: None,
            budget,
        })
    }

    pub fn grant_seed_chunks(
        &self,
        run: Id,
        grant: Vec<u8>,
        chunks: Vec<u8>,
        relay_bytes: Arc<std::sync::atomic::AtomicU64>,
        scope: Arc<crate::swarm::RelayScope>,
    ) -> Result<Revoker> {
        let budget = Arc::new(SeedBudget {
            run,
            traffic: crate::transfer::Traffic {
                relay_bytes,
                ..Default::default()
            },
            scope,
        });
        self.aux_seed_budgets
            .lock()
            .unwrap()
            .insert(run, Arc::downgrade(&budget));
        ensure!(
            self.tx
                .try_send((
                    Message::SeedChunks {
                        run,
                        grant,
                        chunks,
                    },
                    None,
                ))
                .is_ok(),
            "control backpressure"
        );
        Ok(Revoker {
            tx: self.tx.clone(),
            conn: self.conn.clone(),
            seed_budget: self.seed_budget.clone(),
            aux_seed_budgets: Some(self.aux_seed_budgets.clone()),
            budget,
        })
    }
}

impl Link {
    pub fn release_control(&mut self) {
        self.control.take();
    }

    pub fn protocol_error(&self) -> bool {
        self.protocol_error
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn home_handle(&self) -> HomeLinkHandle {
        HomeLinkHandle {
            conn: self.conn.clone(),
            epoch: self.epoch,
            swarm: self.swarm.clone(),
            aux_fences: self.aux_fences.clone(),
            credit_tx: self.swarm_worker.then(|| self.tx.clone()),
        }
    }

    pub fn grant_sender(&self) -> LinkGrantSender {
        LinkGrantSender {
            tx: self.tx.clone(),
            conn: self.conn.clone(),
            seed_budget: self.seed_budget.clone(),
            aux_seed_budgets: self.aux_seed_budgets.clone(),
        }
    }

    pub fn set_swarm_hooks(&self, on_upgrade: SwarmUpgradeHook, on_revoke: SwarmRevokeHook) {
        let mut inbox = self.swarm_inbox.lock().unwrap();
        inbox.on_upgrade = Some(on_upgrade);
        inbox.on_revoke = Some(on_revoke);
    }

    pub fn set_seed_chunks_hook(&self, hook: SeedChunksHook) {
        self.swarm_inbox.lock().unwrap().on_seed_chunks = Some(hook);
    }

    pub fn prepare_for_offer(&self) {
        let mut inbox = self.swarm_inbox.lock().unwrap();
        inbox.awaiting_offer = true;
        inbox.pre_offer = None;
    }

    pub fn take_offer_swarm(&self, expected_run: Id) -> Result<Option<Vec<u8>>> {
        let mut inbox = self.swarm_inbox.lock().unwrap();
        inbox.awaiting_offer = false;
        let prev_seeding = inbox.active_seeding_run;
        inbox.active_seeding_run = Some(expected_run);
        match inbox.pre_offer.take() {
            Some((outer, data)) if outer == expected_run => Ok(Some(data)),
            Some((outer, _)) if prev_seeding == Some(outer) => Ok(None),
            Some(_) => bail!("mismatched swarm run"),
            None => Ok(None),
        }
    }

    pub fn grant(
        &self,
        run: Id,
        grant: Vec<u8>,
        relay_bytes: Arc<std::sync::atomic::AtomicU64>,
        scope: Arc<crate::swarm::RelayScope>,
    ) -> Result<Revoker> {
        self.grant_sender().grant(run, grant, relay_bytes, scope)
    }

    pub fn grant_seed_chunks(
        &self,
        run: Id,
        grant: Vec<u8>,
        chunks: Vec<u8>,
        relay_bytes: Arc<std::sync::atomic::AtomicU64>,
        scope: Arc<crate::swarm::RelayScope>,
    ) -> Result<Revoker> {
        self.grant_sender()
            .grant_seed_chunks(run, grant, chunks, relay_bytes, scope)
    }

    pub fn fence(&self, run: Id) -> Result<Fence> {
        let token = self.swarm.lock().unwrap().clone();
        ensure!(token.run == run, "unfenced grant");
        Ok(token)
    }

    /// Optional, server-initiated capability exchange *after* Caps. The
    /// worker's first bidi is always postcard control. Old brokers never
    /// accept/open the reverse bidi; timeout leaves their render link intact.
    pub fn multiplex(&mut self, trust: &Trust, home: bool) {
        let Some(handler) = trust
            .channels
            .handler
            .lock()
            .unwrap()
            .as_ref()
            .and_then(|h| h.upgrade())
        else {
            return;
        };
        let conn = self.conn.clone();
        let channels = self.peer_limiter.clone();
        self._tasks.spawn(async move {
            let Ok(slot) = channels.acquire(StreamClass::Interactive) else {
                return;
            };
            let negotiated = timeout(HELLO, negotiate(&conn, home)).await;
            drop(slot);
            if matches!(negotiated, Ok(Ok(()))) {
                let _ = handler.accept(conn).await;
            }
        });
    }

    pub fn try_renew(&self, attempt: Id) {
        let _ = self.tx.try_send((
            Message::Renew {
                attempt,
                ttl_ms: LEASE_MS,
            },
            None,
        ));
    }

    pub async fn send(&self, msg: Message) -> Result<u64> {
        ensure!(
            !matches!(&msg, Message::Bsg1Caps(_)) || self.conn.alpn() == crate::wire::BSG1_ALPN,
            "BSG1 capabilities require the negotiated ALPN"
        );
        ensure!(
            !matches!(
                &msg,
                Message::RemoteRun { .. }
                    | Message::RemoteRunDone { .. }
                    | Message::PullScene { .. }
                    | Message::OfferRemote { .. }
                    | Message::SimSlice { .. }
                    | Message::SimSlicePrepared { .. }
            ) || self.conn.alpn() == crate::wire::METERED_ALPN,
            "remote run messages require the negotiated metered ALPN"
        );
        // A mesh revoker can outlive Release. Its routing lifetime must
        // never extend the offer's right to spend seed relay credit.
        if matches!(msg, Message::Release { .. } | Message::Cancel { .. }) {
            *self.seed_budget.lock().unwrap() = std::sync::Weak::new();
        }
        let (ack, receipt) = oneshot::channel();
        ensure!(
            self.tx.try_send((msg, Some(ack))).is_ok(),
            "control backpressure"
        );
        Ok(timeout(BEAT * 4, receipt).await??)
    }

    pub async fn recv(&mut self) -> Result<(u64, Message)> {
        match self.rx.recv().await {
            Some((seq, msg)) => {
                ensure!(
                    !matches!(&msg, Message::Bsg1Caps(_))
                        || self.conn.alpn() == crate::wire::BSG1_ALPN,
                    "BSG1 capabilities require the negotiated ALPN"
                );
                ensure!(
                    !matches!(
                        &msg,
                        Message::RemoteRun { .. }
                            | Message::RemoteRunDone { .. }
                            | Message::PullScene { .. }
                            | Message::OfferRemote { .. }
                            | Message::SimSlice { .. }
                            | Message::SimSlicePrepared { .. }
                    ) || self.conn.alpn() == crate::wire::METERED_ALPN,
                    "remote run messages require the negotiated metered ALPN"
                );
                Ok((seq, msg))
            }
            None => bail!("connection closed"),
        }
    }
}

async fn negotiate(conn: &Connection, home: bool) -> Result<()> {
    const TAG: &[u8] = b"BKM1BKU1";
    let (mut tx, mut rx) = if home {
        conn.open_bi().await?
    } else {
        conn.accept_bi().await?
    };
    StreamClass::Interactive.apply(&tx)?;
    if home {
        tx.write_all(TAG).await?;
        tx.finish()?;
    }
    ensure!(
        rx.read_to_end(TAG.len()).await? == TAG,
        "unsupported channels"
    );
    if !home {
        tx.write_all(TAG).await?;
        tx.finish()?;
    }
    Ok(())
}

impl Drop for Link {
    fn drop(&mut self) {
        {
            let token = self.swarm.lock().unwrap();
            token.cancel.cancel();
            token.mesh_cancel.cancel();
        }
        {
            let mut fences = self.aux_fences.lock().unwrap();
            for (_, token) in std::mem::take(&mut *fences) {
                token.cancel.cancel();
                token.mesh_cancel.cancel();
            }
        }
        if self.conn.close_reason().is_none() {
            self.conn.close(0u32.into(), b"end");
        }
    }
}

#[test]
fn only_matching_home_heartbeats_can_renew_a_live_grant() {
    let fence = Fence {
        run: [7; 16],
        ..Fence::default()
    };
    fence.heartbeat(&[fence.run]);
    assert!(fence.deadline() <= Instant::now());
    fence.install(BEAT);
    let initial = fence.deadline();
    fence.heartbeat(&[[8; 16]]);
    assert_eq!(fence.deadline(), initial);
    fence.heartbeat(&[fence.run]);
    assert!(fence.deadline() > initial);
    fence.install(Duration::ZERO);
    fence.heartbeat(&[fence.run]);
    assert!(fence.deadline() <= Instant::now());
}
