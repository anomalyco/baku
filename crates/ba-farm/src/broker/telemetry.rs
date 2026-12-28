//! Bounded local projection. No routes, credentials, journal paths, worker
//! diagnostics or raw status JSON. IDs on the wire are public endpoint keys.
//! One stream keeps just its last sections; a blocked writer skips samples.
use super::*;
use std::collections::HashMap;

const MAX_EDGES: usize = MAX_PEERS * (MAX_PEERS + 3);
const MAX_STRIP: usize = 65536;
const MAX_ARCHIVE: usize = 8192;
type Key = (Hash, Hash, &'static str);

/// One bounded structured log line for an explicit stale lease rejection.
/// It contains only public identifiers and numeric counters, never paths,
/// tickets or credentials. Home and worker both use the same event schema.
pub(crate) fn stale_event(
    role: &'static str,
    source: &'static str,
    run: Id,
    worker: &[u8],
    attempt: Id,
    ordinal: u32,
    frame: Option<i32>,
) -> Value {
    json!({
        "event": "stale_lease_rejected",
        "role": role,
        "source": source,
        "reason": "stale_lease_rejected",
        "run": hex::encode(run),
        "worker": hex::encode(worker),
        "attempt": hex::encode(attempt),
        "attempt_seq": crate::leases::attempt_sequence(attempt),
        "ordinal": ordinal,
        "frame": frame,
    })
}

pub(crate) fn emit_stale_event(event: &Value) {
    eprintln!("{event}");
}

#[derive(Default)]
pub(crate) struct Meter {
    pub used: u64,
    pub budget: u64,
    pub run: Option<Id>,
    pub(super) baseline: u64,
}
impl Meter {
    pub(super) fn observe(&mut self, path: &str, rtt: u64) -> &'static str {
        self.baseline = baseline(self.baseline, rtt);
        health(path, rtt, self.baseline, false)
    }
}

#[derive(Default)]
pub(crate) struct Live {
    edges: BTreeMap<Key, Counter>,
    recent: VecDeque<Job>,
    pub(super) costs: Arc<Costs>,
}

#[derive(Default)]
pub struct Costs {
    /// Provider ceilings, in millionths of a dollar. Not an invoice.
    pub hourly: u64,
    pub spent: u64,
    pub headroom: Option<u64>,
    pub pods: BTreeMap<String, Pod>,
}
#[derive(Clone)]
pub struct Pod {
    /// Local provider identifier; not sent to watch clients.
    pub instance_id: String,
    pub provider: String,
    pub preset: String,
    pub hourly: u64,
    pub ttl: u64,
    pub retiring: bool,
}

// A frame's public key alone cannot recover its role or backend after EOF.
// Keep identities only as long as their run, independently of the ledger.
#[derive(Clone)]
pub(super) struct Identity {
    cloud: Option<Id>,
    device: Device,
    pod: Option<Pod>,
}

impl State {
    /// Capture on the first authorized offer, including lanes joining a
    /// running sequence. Never infer a disconnected owner from its key.
    pub(crate) fn remember_lane(&mut self, run: Id, peer: EndpointId) {
        let p = &self.peers[&peer];
        self.runs
            .get_mut(&run)
            .expect("selected run")
            .identities
            .entry(*peer.as_bytes())
            .or_insert_with(|| Identity {
                cloud: p.cloud,
                device: p.cohort.device,
                pod: p
                    .cloud
                    .and_then(|k| self.live.costs.pods.get(&hex::encode(k)).cloned()),
            });
    }
}

#[derive(Clone, Debug)]
pub struct Frame {
    pub number: i32,
    /// 0 waiting, 1 leased, 2 accepted, 3 retrying.
    pub state: u8,
    pub owner: Option<Hash>,
    pub ms: u32,
}
#[derive(Clone, Debug)]
pub struct Job {
    pub session: String,
    pub scene_label: String,
    pub stage: &'static str,
    pub verified: u32,
    pub total: u32,
    pub in_flight: u32,
    pub retries: u32,
    pub stale_rejections: u32,
    pub eta_s: u64,
    pub elapsed_ms: u64,
    pub frames: Arc<[Frame]>,
    pub calibration: Vec<(Hash, u32, u8, bool)>,
    pub home_bytes_sent: u64,
    pub home_scene_bytes_sent: u64,
    pub peer_bytes_transferred: u64,
    pub cache_hit_bytes: u64,
    pub fluid_sample_bytes: u64,
    pub output_bytes: u64,
    pub relay_bytes: u64,
}
impl Job {
    pub fn p2p_saved_bytes(&self) -> u64 {
        self.peer_bytes_transferred
    }
    fn capture(r: &Run, limit: usize) -> Self {
        let session = label(&r.spec.session, "session");
        let scene_label = r.scene_label.clone();
        Self {
            session,
            scene_label,
            stage: r.stage(),
            verified: r.scheduler.verified() as u32,
            total: r.spec.frames.len() as u32,
            in_flight: r.scheduler.in_flight() as u32,
            retries: r.scheduler.retries() as u32,
            stale_rejections: r.stale_rejections.min(u32::MAX as u64) as u32,
            eta_s: r.scheduler.eta_s(),
            elapsed_ms: r.started.elapsed().as_millis() as u64,
            frames: r.scheduler.strip().take(limit).collect(),
            calibration: r
                .probes
                .iter()
                .filter_map(|(o, p)| {
                    p.metrics
                        .map(|m| (o.peer, m.mae_milli, m.max, m.passes(r.spec.calibration)))
                })
                .collect(),
            home_bytes_sent: r.input,
            home_scene_bytes_sent: r.home_scene_bytes_sent,
            peer_bytes_transferred: r.peer_bytes,
            cache_hit_bytes: r.hits,
            fluid_sample_bytes: r.sample_bytes,
            output_bytes: r.output,
            relay_bytes: r.relay.load(std::sync::atomic::Ordering::Relaxed),
        }
    }
}

// Never try to scrub a path or an error string. Accept short display names
// only; long opaque IDs, URL syntax and credential-shaped labels fall back.
fn label(text: &str, fallback: &str) -> String {
    if text.len() > 24 {
        return fallback.into();
    }
    let lower = text.to_ascii_lowercase();
    if (1..=24).contains(&text.len())
        && text.as_bytes()[0].is_ascii_alphanumeric()
        && text
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b" .-_".contains(&b))
        && ![
            "..", "bkt1", "key", "secret", "token", "bearer", "sk-", "sk_", "ghp", "gho", "akia",
            "asia", "github", "pass", "auth", "hf_", "xox", "glpat", "rk_", "api-", "api_", "cred",
            "gcp_", "aiza",
        ]
        .iter()
        .any(|v| lower.contains(v))
        && text
            .split(['.', '-', '_', ' '])
            .all(|part| part.len() <= 16)
    {
        text.into()
    } else {
        fallback.into()
    }
}

#[derive(Debug, Default)]
pub struct Node {
    pub id: Hash,
    pub label: String,
    pub role: &'static str,
    pub cycles: &'static str,
    pub state: &'static str,
    pub path: &'static str,
    pub congestion: &'static str,
    pub active_job_session: String,
    pub provider: String,
    pub preset: String,
    pub last_error: &'static str,
    pub leased_frames: Vec<i32>,
    pub verified_frames: u32,
    pub frame_ms_ema: u64,
    pub rtt_us: u64,
    pub rtt_baseline_us: u64,
    pub tx_bps: u64,
    pub rx_bps: u64,
    pub peer_tx_bps: u64,
    pub peer_rx_bps: u64,
    pub cache_used_bytes: u64,
    pub cache_budget_bytes: u64,
    pub cache_hit_bytes: u64,
    pub warm_remaining_s: u64,
    pub rate_micro_hr: u64,
    pub relay_peer_id: Option<Hash>,
    pub outbox_frames: u32,
    pub health_status: &'static str,
    pub grace_remaining_s: u64,
}
#[derive(Debug)]
pub struct Edge {
    pub from_id: Hash,
    pub to_id: Hash,
    pub kind: &'static str,
    pub bytes_per_sec: u64,
    pub bytes_transferred: u64,
    pub bytes_total: u64,
    pub path: &'static str,
    pub rtt_us: u64,
    pub congested: bool,
    pub active: bool,
}
#[derive(Debug, Default)]
pub struct Snapshot {
    pub nodes: Vec<Node>,
    pub jobs: Vec<Job>,
    pub links: Vec<Edge>,
    pub active_pods: u32,
    pub hourly_micro: u64,
    pub spent_micro: u64,
    pub headroom_micro: Option<u64>,
    pub stale_rejections: u64,
}

struct Counter {
    relayed: bool,
    since: Instant,
    touched: Instant,
    flights: u32,
    transferred: u64,
    total: u64,
    bins: [u64; 10],
    tick: u64,
    rtt: u64,
    baseline: u64,
}
impl Counter {
    fn new(now: Instant) -> Self {
        Self {
            since: now,
            relayed: false,
            touched: now,
            flights: 0,
            transferred: 0,
            total: 0,
            bins: [0; 10],
            tick: 0,
            rtt: 0,
            baseline: 0,
        }
    }
    fn roll(&mut self, now: Instant) {
        let tick = (now.duration_since(self.since).as_millis() / 100) as u64;
        for i in self.tick.max(tick.saturating_sub(10))..tick {
            self.bins[((i + 1) % 10) as usize] = 0;
        }
        self.tick = tick;
    }
    fn add(&mut self, now: Instant, n: u64) {
        self.roll(now);
        self.bins[(self.tick % 10) as usize] += n;
        self.touched = now;
        self.transferred += n;
    }
}

fn baseline(old: u64, rtt: u64) -> u64 {
    if old == 0 {
        rtt
    } else if rtt == 0 {
        old
    } else {
        old.min(rtt)
    }
}
fn health(path: &str, rtt: u64, base: u64, stalled: bool) -> &'static str {
    if stalled {
        "stalled"
    } else if path == "relay" || (base > 0 && rtt > base.saturating_mul(3).max(base + 5000)) {
        "congested"
    } else if base > 0 && rtt > (base + base / 2).max(base + 2000) {
        "elevated"
    } else {
        "ok"
    }
}

impl Live {
    /// One pass over the bounded counters for the existing 1 Hz status file.
    pub(super) fn rates(&mut self) -> BTreeMap<Hash, [u64; 4]> {
        let now = Instant::now();
        let mut rates = BTreeMap::new();
        self.edges
            .retain(|_, e| e.flights > 0 || now.duration_since(e.touched) < Duration::from_secs(3));
        for (&(from, to, kind), e) in &mut self.edges {
            e.roll(now);
            let rate = e.bins.iter().sum::<u64>();
            let index = if kind == "p2p_seed" { 2 } else { 0 };
            rates.entry(from).or_insert([0u64; 4])[index] += rate;
            rates.entry(to).or_insert([0u64; 4])[index + 1] += rate;
        }
        rates
    }
    pub(super) fn cost_summary(&self, s: &State) -> Value {
        let c = &self.costs;
        let (active_pods, hourly) = s.cloud.active_rates(s, c);
        json!({"active_pods":active_pods,"usd_per_hour":hourly as f64/1e6,"spent_usd":c.spent as f64/1e6,"headroom_micro_hr":c.headroom})
    }
    fn edge(&mut self, key: Key) -> &mut Counter {
        let now = Instant::now();
        if self.edges.len() >= MAX_EDGES
            && !self.edges.contains_key(&key)
            && let Some(old) = self
                .edges
                .iter()
                .filter(|(_, e)| e.flights == 0)
                .min_by_key(|(_, e)| e.touched)
                .map(|(k, _)| *k)
        {
            self.edges.remove(&old);
        }
        self.edges.entry(key).or_insert_with(|| Counter::new(now))
    }
    pub(crate) fn seed(&mut self, from: Hash, to: Hash, bytes: u64, rtt: u32, relayed: bool) {
        let e = self.edge((from, to, "p2p_seed"));
        e.relayed = relayed;
        e.rtt = rtt.into();
        e.baseline = baseline(e.baseline, e.rtt);
        e.total += bytes;
        e.add(Instant::now(), bytes);
    }
    pub(crate) fn mesh_hop(&mut self, from: Hash, relay: Hash, bytes: u64) {
        let now = Instant::now();
        let e1 = self.edge((from, relay, "mesh_hop"));
        e1.total += bytes;
        e1.add(now, bytes);
        let e2 = self.edge((relay, [0; 32], "mesh_hop"));
        e2.total += bytes;
        e2.add(now, bytes);
    }
    pub(super) fn finish(&mut self, r: &Run) {
        self.recent.push_front(Job::capture(r, MAX_ARCHIVE));
        self.recent.truncate(HISTORY);
    }
}

/// The guard is dropped on every transfer exit, including timeout and
/// cancellation. It holds no lock across the network await.
pub(crate) struct Transfer {
    home: Home,
    key: Key,
    remaining: u64,
}
impl Transfer {
    pub fn advance(&mut self, n: u64) {
        let n = n.min(self.remaining);
        self.remaining -= n;
        if let Some(e) = self.home.lock().live.edges.get_mut(&self.key) {
            e.add(Instant::now(), n);
        }
    }
    pub fn complete(&mut self) {
        self.advance(self.remaining)
    }
}
impl Drop for Transfer {
    fn drop(&mut self) {
        if let Some(e) = self.home.lock().live.edges.get_mut(&self.key) {
            e.flights -= 1;
            e.touched = Instant::now();
        }
    }
}
impl RunHandle {
    pub fn set_scene_label(&self, name: &str) {
        if name.ends_with(".blend")
            && let Some(r) = self.home.lock().runs.get_mut(&self.id)
        {
            r.scene_label = label(name, "");
        }
    }
}
impl Home {
    pub(crate) fn track(&self, owner: Owner, kind: &'static str, len: u64) -> Transfer {
        let key = if kind == "frame_download" {
            (owner.peer, [0; 32], kind)
        } else {
            ([0; 32], owner.peer, kind)
        };
        let mut s = self.lock();
        let e = s.live.edge(key);
        e.flights += 1;
        e.total += len;
        e.touched = Instant::now();
        Transfer {
            home: self.clone(),
            key,
            remaining: len,
        }
    }
    pub fn update_costs(&self, costs: Costs) {
        let mut s = self.lock();
        for run in s.runs.values_mut() {
            for identity in run.identities.values_mut() {
                if identity.pod.is_none()
                    && let Some(k) = identity.cloud
                {
                    identity.pod = costs.pods.get(&hex::encode(k)).cloned();
                }
            }
        }
        s.live.costs = Arc::new(costs);
    }
    /// Idle subscriptions wake on an offer as well as their heartbeat.
    pub async fn telemetry_changed(&self) {
        self.0.changed.notified().await;
    }

    pub fn telemetry(&self) -> Snapshot {
        let mut s = self.lock();
        let now_clock = self.now();
        let mut assignments = s.assignments();
        let costs = s.live.costs.clone();
        let (active_pods, hourly_micro) = s.cloud.active_rates(&s, &costs);
        let mut snapshot = Snapshot {
            active_pods,
            hourly_micro,
            spent_micro: costs.spent,
            headroom_micro: costs.headroom,
            stale_rejections: s.stale_rejections,
            ..Default::default()
        };
        let nodes = &mut snapshot.nodes;
        let home = *s.trust.id().as_bytes();
        let cycles = s
            .runs
            .values()
            .next()
            .map(|r| r.spec.recipe.device)
            .unwrap_or_else(|| self.0.cohorts.last().unwrap().device)
            .backend();
        let local = assignments.remove(&LOCAL).unwrap_or_default();
        nodes.push(Node {
            id: home,
            label: "Home".into(),
            role: "home",
            cycles,
            state: local.state("idle"),
            active_job_session: local
                .run
                .and_then(|id| s.runs.get(&id))
                .map(|r| label(&r.spec.session, "session"))
                .unwrap_or_default(),
            path: "local",
            congestion: "ok",
            health_status: "healthy",
            leased_frames: local.frames,
            ..Default::default()
        });
        let State {
            peers, runs, live, ..
        } = &mut *s;
        for (id, p) in peers.iter_mut() {
            let (path, rtt) = p.conn.path();
            let rtt = rtt.unwrap_or_default().as_micros() as u64;
            let m = &mut p.meter;
            let congestion = m.observe(path, rtt);
            let pod = p.cloud.and_then(|k| costs.pods.get(&hex::encode(k)));
            let key = id.to_string();
            let fallback = &key[..8];
            let name = self
                .0
                .aliases
                .iter()
                .find(|(_, peer)| **peer == key)
                .map(|(name, _)| name)
                .unwrap_or(&p.hostname);
            let grace_remaining_s = if p.state == "reconnecting" {
                p.grace_deadline
                    .map_or(0, |d| d.saturating_duration_since(now_clock).as_secs())
            } else {
                0
            };
            let assignment = assignments
                .remove(&p.reconnecting_owner.unwrap_or(p.owner))
                .unwrap_or_default();
            let state = if pod.is_some_and(|c| c.retiring) {
                "draining"
            } else {
                match assignment.state(p.state) {
                    "unavailable" => "failed",
                    "yielded" if p.reason.is_some() => "failed",
                    "yielded" => "idle",
                    other => other,
                }
            };
            nodes.push(Node {
                id: *id.as_bytes(),
                label: label(name, fallback),
                role: if p.cloud.is_some() { "cloud" } else { "lan" },
                cycles: p.cohort.device.backend(),
                state,
                path,
                congestion,
                active_job_session: assignment
                    .run
                    .or(m.run)
                    .and_then(|k| runs.get(&k))
                    .map(|r| label(&r.spec.session, "session"))
                    .unwrap_or_default(),
                provider: pod.map(|c| label(&c.provider, "cloud")).unwrap_or_default(),
                preset: pod.map(|c| label(&c.preset, "")).unwrap_or_default(),
                last_error: p.reason.unwrap_or(""),
                rtt_us: rtt,
                rtt_baseline_us: m.baseline,
                cache_used_bytes: m.used,
                cache_budget_bytes: m.budget,
                cache_hit_bytes: p.hits,
                warm_remaining_s: pod.map_or(0, |c| c.ttl),
                rate_micro_hr: pod.map_or(0, |c| c.hourly),
                relay_peer_id: p.relay_peer,
                outbox_frames: p.outbox_frames,
                health_status: p.health_status.as_str(),
                grace_remaining_s,
                leased_frames: assignment.frames,
                ..Default::default()
            });
        }
        let mut owners = HashMap::new();
        let mut left = MAX_STRIP;
        for r in runs.values() {
            let job = Job::capture(r, left);
            if matches!(job.stage, "render" | "publishing") {
                for key in r.contributors.keys() {
                    if let Some(identity) = r.identities.get(key) {
                        owners.insert(*key, identity.clone());
                    }
                }
            }
            left -= job.frames.len();
            snapshot.jobs.push(job);
        }
        for j in &live.recent {
            let mut job = j.clone();
            if job.frames.len() > left {
                job.frames = Arc::from(&job.frames[..left]);
            }
            left -= job.frames.len();
            snapshot.jobs.push(job);
        }
        let now = Instant::now();
        live.edges
            .retain(|_, e| e.flights > 0 || now.duration_since(e.touched) < Duration::from_secs(3));
        let mut edges = Vec::with_capacity(live.edges.len());
        for (&key, e) in &mut live.edges {
            e.roll(now);
            edges.push((
                key,
                e.bins.iter().sum::<u64>(),
                e.total,
                e.transferred,
                e.rtt,
                e.baseline,
                e.flights > 0,
                e.relayed,
                now.duration_since(e.touched),
            ));
        }
        drop(s);
        let mut ids: HashMap<_, _> = nodes.iter().enumerate().map(|(i, n)| (n.id, i)).collect();
        ids.insert([0; 32], 0);
        for j in &snapshot.jobs {
            for f in j.frames.iter() {
                let Some(owner) = f.owner else { continue };
                // Only a still-rendering job can retain an offline owner.
                // Archived owners encode as NO_NODE, never a reused index.
                let i = if let Some(i) = ids.get(&owner) {
                    *i
                } else {
                    let Some(identity) = owners.remove(&owner) else {
                        continue;
                    };
                    if nodes.len() >= 128 {
                        continue;
                    }
                    let pod = identity.pod.as_ref();
                    let index = nodes.len();
                    ids.insert(owner, index);
                    nodes.push(Node {
                        id: owner,
                        label: hex::encode(&owner[..4]),
                        role: if identity.cloud.is_some() {
                            "cloud"
                        } else {
                            "lan"
                        },
                        cycles: identity.device.backend(),
                        provider: pod.map(|p| label(&p.provider, "cloud")).unwrap_or_default(),
                        preset: pod.map(|p| label(&p.preset, "")).unwrap_or_default(),
                        state: "failed",
                        path: "unknown",
                        congestion: "ok",
                        last_error: "offline",
                        health_status: "unknown",
                        ..Default::default()
                    });
                    index
                };
                let n = &mut nodes[i];
                if f.state == 2 {
                    n.verified_frames += 1;
                    let ms = u64::from(f.ms);
                    n.frame_ms_ema = if n.frame_ms_ema == 0 {
                        ms
                    } else {
                        (3 * n.frame_ms_ema + ms) / 4
                    };
                }
            }
        }
        for ((from, to, kind), rate, total, done, rtt, base, busy, relayed, age) in edges {
            let (Some(&a), Some(&b)) = (ids.get(&from), ids.get(&to)) else {
                continue;
            };
            let peer = kind == "p2p_seed";
            let mesh = kind == "mesh_hop";
            let remote = a.max(b);
            let path = if peer && relayed {
                "relay"
            } else if peer {
                "direct"
            } else if mesh {
                "mesh_hop"
            } else {
                nodes[remote].path
            };
            let stalled = busy && age > Duration::from_secs(2);
            if stalled && !mesh {
                nodes[remote].congestion = "stalled";
            }
            let congested = if peer || mesh {
                health(path, rtt, base, false) != "ok"
            } else {
                nodes[remote].congestion != "ok"
            };
            if peer || (mesh && a != 0 && b != 0) {
                nodes[a].peer_tx_bps += rate;
                nodes[b].peer_rx_bps += rate;
            } else {
                nodes[a].tx_bps += rate;
                nodes[b].rx_bps += rate;
            }
            snapshot.links.push(Edge {
                from_id: nodes[a].id,
                to_id: nodes[b].id,
                kind,
                bytes_per_sec: rate,
                bytes_transferred: done,
                bytes_total: total,
                path,
                rtt_us: if peer { rtt } else { nodes[remote].rtt_us },
                congested,
                active: busy || rate > 0,
            });
        }
        snapshot
    }
}

/// BKU1 0xb0 payload. First reply has all three sections. Subsequent
/// replies replace only changed sections; 0xff is an absent frame owner.
/// The encoder stores no previous snapshots or unbounded delta queue.
#[derive(Default)]
pub struct Encoder {
    previous: [Arc<[u8]>; 3],
    seq: u64,
}
#[derive(Default)]
struct Bytes(Vec<u8>);
impl Bytes {
    fn text(&mut self, s: &str) {
        self.word(s.len() as u32);
        self.0.extend(s.as_bytes());
    }
    fn word(&mut self, v: u32) {
        self.0.extend(v.to_le_bytes());
    }
    fn wide(&mut self, v: u64) {
        self.0.extend(v.to_le_bytes());
    }
}
/// Serialized once for all observers, independent of their individual
/// sequence numbers, last acknowledged sections and socket write rates.
pub struct Sections {
    summary: [u64; 4],
    data: [Arc<[u8]>; 3],
    pub idle: bool,
}
impl Snapshot {
    pub fn sections(&self) -> Sections {
        let s = self;
        let mut nodes = Bytes::default();
        let mut links = Bytes::default();
        let mut jobs = Bytes::default();
        let mut ids = HashMap::new();
        nodes.word(s.nodes.len() as u32);
        for (i, n) in s.nodes.iter().enumerate() {
            ids.insert(n.id, i as u8);
            nodes.text(&hex::encode(n.id));
            for text in [
                &*n.label,
                n.role,
                n.cycles,
                n.state,
                n.path,
                n.congestion,
                &n.active_job_session,
                &n.provider,
                &n.preset,
                n.last_error,
            ] {
                nodes.text(text);
            }
            nodes.word(n.leased_frames.len() as u32);
            for &f in &n.leased_frames {
                nodes.word(f as u32);
            }
            nodes.word(n.verified_frames);
            for v in [
                n.frame_ms_ema,
                n.rtt_us,
                n.rtt_baseline_us,
                n.tx_bps,
                n.rx_bps,
                n.peer_tx_bps,
                n.peer_rx_bps,
                n.cache_used_bytes,
                n.cache_budget_bytes,
                n.cache_hit_bytes,
                n.warm_remaining_s,
                n.rate_micro_hr,
            ] {
                nodes.wide(v);
            }
            let relay_hex = n.relay_peer_id.map(hex::encode).unwrap_or_default();
            nodes.text(&relay_hex);
            nodes.text(n.health_status);
            nodes.word(n.outbox_frames);
            nodes.wide(n.grace_remaining_s);
        }
        ids.insert([0; 32], 0);
        let index = |h: &Hash| ids.get(h).copied().unwrap_or(255);
        links.word(s.links.len() as u32);
        for e in &s.links {
            links.0.extend([index(&e.from_id), index(&e.to_id)]);
            links.text(e.kind);
            links.text(e.path);
            for v in [
                e.bytes_per_sec,
                e.bytes_transferred,
                e.bytes_total,
                e.rtt_us,
            ] {
                links.wide(v);
            }
            links.0.extend([u8::from(e.congested), u8::from(e.active)]);
        }
        jobs.word(s.jobs.len() as u32);
        for j in &s.jobs {
            jobs.text(&j.session);
            jobs.text(&j.scene_label);
            jobs.text(j.stage);
            for v in [j.verified, j.total, j.in_flight, j.retries] {
                jobs.word(v);
            }
            for v in [
                j.eta_s,
                j.elapsed_ms / 1000,
                j.home_bytes_sent,
                j.peer_bytes_transferred,
                j.p2p_saved_bytes(),
                j.cache_hit_bytes,
                j.fluid_sample_bytes,
                j.output_bytes,
                j.relay_bytes,
            ] {
                jobs.wide(v);
            }
            jobs.word(j.calibration.len() as u32);
            for (h, mae, max, ok) in &j.calibration {
                jobs.0.push(index(h));
                jobs.word(*mae);
                jobs.0.extend([*max, u8::from(*ok)]);
            }
            jobs.word(j.frames.len() as u32);
            for f in j.frames.iter() {
                jobs.word(f.number as u32);
                jobs.0
                    .extend([f.state, f.owner.as_ref().map_or(255, index)]);
                jobs.word(f.ms);
            }
        }
        Sections {
            summary: [
                s.active_pods.into(),
                s.hourly_micro,
                s.spent_micro,
                s.headroom_micro.unwrap_or(u64::MAX),
            ],
            data: [nodes.0.into(), links.0.into(), jobs.0.into()],
            idle: s.links.is_empty()
                && !s
                    .jobs
                    .iter()
                    .any(|j| matches!(j.stage, "render" | "publishing")),
        }
    }
}
impl Encoder {
    pub fn encode(&mut self, s: &Snapshot) -> Option<Vec<u8>> {
        self.delta(&s.sections())
    }
    pub fn delta(&mut self, sections: &Sections) -> Option<Vec<u8>> {
        let mut out = Bytes::default();
        out.word(2);
        out.wide(self.seq);
        out.word(0);
        out.word(sections.summary[0] as u32);
        for v in &sections.summary[1..] {
            out.wide(*v);
        }
        let mut mask = 0u8;
        for (i, section) in sections.data.iter().enumerate() {
            if &self.previous[i] != section {
                mask |= 1 << i;
                out.0.extend_from_slice(section);
                self.previous[i] = section.clone();
            }
        }
        out.0[12] = mask;
        self.seq += 1;
        (out.0.len() <= 4 << 20).then_some(out.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn retry_stall_and_recovery() {
        assert_eq!(health("direct", 3000, 2500, false), "ok");
        assert_eq!(health("direct", 6000, 2500, false), "elevated");
        assert_eq!(health("direct", 20000, 2500, false), "congested");
        assert_eq!(health("relay", 2000, 2500, false), "congested");
        assert_eq!(health("direct", 2000, 2500, true), "stalled");
        assert_eq!(health("direct", 2000, 2500, false), "ok");
    }
    #[test]
    fn stale_event_is_structured_and_bounded() {
        let event = stale_event(
            "home",
            "flush_completed_other",
            [1; 16],
            &[2; 32],
            crate::leases::attempt_token([3; 8], 42),
            7,
            Some(8),
        );
        assert_eq!(event["event"], "stale_lease_rejected");
        assert_eq!(event["reason"], "stale_lease_rejected");
        assert_eq!(event["role"], "home");
        assert_eq!(event["attempt_seq"], 42);
        assert_eq!(event["ordinal"], 7);
        assert_eq!(event["frame"], 8);
        assert!(event.to_string().len() < 512);
    }

    #[test]
    fn labels_are_not_routes_or_secrets() {
        for s in [
            "../foo",
            "bkt1_bearer",
            "/private/job",
            "C:\\work",
            "sk-xx",
            "AKIAabcdefgh",
            "a\nb",
            "user:password",
            "API_KEY",
            "ghp_demo",
            "XOXb-test",
            "api_demo",
            "HF_EXAMPLE",
            "bKt1_a.blend",
        ] {
            assert_eq!(label(s, "safe"), "safe");
        }
    }
}
