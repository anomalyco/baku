//! M-MESH-1..4: Tear 0.4.0 Chaos Model-Based Test for the Self-Healing Render Mesh.
//!
//! Drives the real `ba-farm` `Home`, `Scheduler`, `Journal`, `Outbox`, `HealthStatus`,
//! `telemetry::Snapshot` and `snapshot()` JSON under randomized disconnects, asymmetric
//! 1-hop mesh heals, provider `Healthy`/`Unhealthy`/`Terminated`/`Unknown` flips,
//! outbox flushes, late duplicate arrivals, tampered PNG rejections, and `>= 60 s` grace expiry.
#[path = "../tests/support/farm_fixture.rs"]
mod fixture;

use crate::harness::{
    self, AppTest, Choice, Ctx,
    daemon::{TrialDir, trial_dir},
};
use ba_farm::{
    Id, Unit,
    broker::{Event, RunHandle},
    health::{DEFAULT_DISCONNECT_GRACE_SECS, HealthStatus},
    home::testing::{Driver, Envelope, Participant},
    outbox::{Outbox, OutboxKey},
};
use ba_imaging::{PngChannels, encode_png_rgba8};
use fixture::{COHORT, address, broker, peer, sequence};
use serde::{Deserialize, Serialize};
use std::time::Duration;
use tear_host::{ErasedTest, Failure, TestInfo};
use tokio::runtime::{Builder, Runtime};

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    vec![harness::test(SelfHealingMesh)]
}

const FRAMES: [i32; 6] = [10, 20, 30, 40, 50, 60];
const GENERATION: Id = [9; 16];
const GRACE_S: u64 = DEFAULT_DISCONNECT_GRACE_SECS;

type Result<T> = std::result::Result<T, Failure>;

trait Checked<T> {
    fn at(self, id: &str) -> Result<T>;
}

impl<T, E: std::fmt::Display> Checked<T> for std::result::Result<T, E> {
    fn at(self, id: &str) -> Result<T> {
        self.map_err(|e| Failure::assert(id, format!("unexpected error: {e}")))
    }
}

fn check(ok: bool, id: &str, msg: &str) -> Result<()> {
    ok.then_some(()).ok_or_else(|| Failure::assert(id, msg))
}

fn rgba_pixels(ordinal: u32) -> Vec<u8> {
    [ordinal as u8, 42, 99, 255].repeat(64)
}

fn make_png(ordinal: u32) -> Result<Vec<u8>> {
    encode_png_rgba8(8, 8, &rgba_pixels(ordinal), PngChannels::Rgba).at("M-MESH-4@png")
}

struct SelfHealingMesh;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
enum ProbeFlip {
    Healthy,
    Unknown,
    Unhealthy,
    Terminated,
}

impl ProbeFlip {
    fn status(self) -> HealthStatus {
        match self {
            Self::Healthy => HealthStatus::Healthy,
            Self::Unknown => HealthStatus::Unknown,
            Self::Unhealthy => HealthStatus::Unhealthy,
            Self::Terminated => HealthStatus::Terminated,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
enum Op {
    OfferAndLease(usize),
    RenderOnline(usize),
    DisconnectUnclean(usize),
    RenderOfflineToOutbox(usize),
    ProbeHealth(usize, ProbeFlip),
    ReconnectDirect(usize),
    ReconnectMeshHop(usize),
    AdvanceClock(u64),
    HomeStep,
    TamperedFlush(usize),
    DrainRun,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
enum WorkerState {
    Idle,
    Leased,
    Reconnecting {
        since: u64,
        health: u8, // 0=unknown, 1=healthy
    },
    MeshBridged {
        relay: usize,
    },
    Evicted,
}

#[derive(Clone, Debug, Serialize)]
struct PendingUnit {
    attempt: Id,
    unit: Unit,
}

#[derive(Default, Serialize)]
struct Model {
    now_s: u64,
    workers: Vec<WorkerState>,
    verified: [bool; FRAMES.len()],
    complete: bool,
}

struct WorkerRig {
    lane: Participant,
    outbox: Outbox,
    envelope: Option<Envelope>,
    leased: Vec<PendingUnit>,
    late_outbox: Vec<(Id, Unit)>,
}

struct App {
    driver: Driver,
    run: Option<RunHandle>,
    run_id: Id,
    workers: [WorkerRig; 2],
    runtime: Runtime,
    _root: TrialDir,
}

impl App {
    fn new(ctx: &mut Ctx<Model>) -> Result<Self> {
        let root = trial_dir(&ctx.host, "self-healing-mesh")?;
        let mut driver = broker(root.path());
        driver.home = driver
            .home
            .with_generation_check(|_, id| id == GENERATION);
        let addr = address(driver.home.id());
        let mut make_worker = |idx: u8| -> Result<WorkerRig> {
            let mut lane = peer(idx, COHORT);
            let ticket = driver
                .home
                .host(lane.id, GENERATION, addr.clone())
                .at("M-MESH-1@host")?
                .ok_or_else(|| Failure::assert("M-MESH-1@host", "missing ticket"))?;
            let admitted = driver
                .connect(&mut lane, Some(&ticket.encode()))
                .at("M-MESH-1@connect")?;
            check(admitted, "M-MESH-1@admit", "worker not admitted")?;
            let outbox = Outbox::open(&root.path().join(format!("outbox-{idx}")))
                .at("M-MESH-1@outbox")?;
            Ok(WorkerRig {
                lane,
                outbox,
                envelope: None,
                leased: Vec::new(),
                late_outbox: Vec::new(),
            })
        };
        let w0 = make_worker(1)?;
        let w1 = make_worker(2)?;
        let spec = sequence(FRAMES.to_vec());
        let scene = b"BLENDER-MESH-CHAOS-SCENE".to_vec();
        let mut run = driver
            .home
            .start(spec, GENERATION, scene)
            .at("M-MESH-1@start")?
            .ok_or_else(|| Failure::assert("M-MESH-1@start", "run refused"))?;
        let run_id = run.id();
        let runtime = Builder::new_current_thread()
            .enable_time()
            .build()
            .at("M-MESH-1@rt")?;

        // Commit Home's initial pre-pulled ordinal 0 with realistic 10 s timing so
        // remote delegation heuristic immediately delegates remaining frames.
        let initial_ord = runtime.block_on(async {
            match run.next().await.at("M-MESH-1@init")? {
                Event::Render { attempt, unit } => {
                    run.rendered(attempt, unit, make_png(unit.ordinal)?, 10_000)
                        .await
                        .at("M-MESH-1@init-commit")?;
                    Ok(unit.ordinal as usize)
                }
                _ => Err(Failure::assert("M-MESH-1@init", "expected initial local unit")),
            }
        })?;
        // Drain the first verified event so receipts stay in sync.
        let verified_ord = runtime.block_on(async {
            match run.next().await.at("M-MESH-1@init-v")? {
                Event::Verified { unit, .. } => Ok(unit.ordinal as usize),
                _ => Err(Failure::assert("M-MESH-1@init-v", "expected initial verified")),
            }
        })?;
        check(
            initial_ord == verified_ord,
            "M-MESH-4@init",
            "initial ordinal mismatch",
        )?;

        Ok(Self {
            driver,
            run: Some(run),
            run_id,
            workers: [w0, w1],
            runtime,
            _root: root,
        })
    }

    fn audit(&self, model: &Model) -> Result<()> {
        let tele = self.driver.home.telemetry();
        let snap = self.driver.home.snapshot();
        for (i, w) in self.workers.iter().enumerate() {
            let wid = *w.lane.id.as_bytes();
            let node = tele.nodes.iter().find(|n| n.id == wid);
            match model.workers[i] {
                WorkerState::Reconnecting { since, health } => {
                    let n = node.ok_or_else(|| {
                        Failure::assert("M-MESH-1@grace-held", "reconnecting worker vanished early")
                    })?;
                    check(
                        n.state == "reconnecting",
                        "M-MESH-3@state-reconnecting",
                        "expected state=reconnecting",
                    )?;
                    let expected_rem = GRACE_S.saturating_sub(model.now_s - since);
                    check(
                        n.grace_remaining_s == expected_rem,
                        "M-MESH-3@grace-remaining",
                        "grace_remaining_s diverged from virtual clock",
                    )?;
                    let expected_health = if health == 1 { "healthy" } else { "unknown" };
                    check(
                        n.health_status == expected_health,
                        "M-MESH-3@health-status",
                        "health_status mismatch",
                    )?;
                    let jw = snap["workers"]
                        .as_array()
                        .and_then(|arr| arr.iter().find(|x| x["id"] == w.lane.id.to_string()))
                        .ok_or_else(|| {
                            Failure::assert("M-MESH-3@snap-node", "missing worker in snapshot")
                        })?;
                    check(
                        jw["state"] == "reconnecting" && jw["grace_remaining_s"] == expected_rem,
                        "M-MESH-3@snap-grace",
                        "snapshot JSON grace mismatch",
                    )?;
                }
                WorkerState::MeshBridged { relay } => {
                    let relay_id = self.workers[relay].lane.id;
                    let n = node.ok_or_else(|| {
                        Failure::assert("M-MESH-3@mesh-node", "mesh-bridged worker missing")
                    })?;
                    check(
                        n.path == "mesh_hop" && n.relay_peer_id == Some(*relay_id.as_bytes()),
                        "M-MESH-3@mesh-path",
                        "mesh_hop path or relay_peer_id mismatch",
                    )?;
                }
                WorkerState::Evicted => {
                    if let Some(n) = node {
                        check(
                            n.state != "reconnecting",
                            "M-MESH-2@evicted",
                            "evicted worker still marked reconnecting",
                        )?;
                    }
                }
                WorkerState::Idle | WorkerState::Leased => {}
            }
        }
        Ok(())
    }

    fn flush_worker_outbox(&mut self, i: usize, model: &mut Model) -> Result<()> {
        let entries = self.workers[i].outbox.entries();
        for meta in entries {
            let (_, png) = self.workers[i]
                .outbox
                .read_verified(meta.key)
                .at("M-MESH-4@outbox-read")?;
            let unit = Unit {
                ordinal: meta.key.ordinal,
                frame: meta.frame,
                recipe_index: 0,
            };
            let lane = self.workers[i].lane;
            let run_id = self.run_id;
            let res = self.runtime.block_on(self.driver.flush_reconnected(
                lane,
                run_id,
                meta.key.attempt,
                unit,
                png,
            ));
            match res {
                Ok(committed) => {
                    let ord = unit.ordinal as usize;
                    if committed {
                        check(
                            !model.verified[ord],
                            "M-MESH-4@double-commit",
                            "committed an already-verified ordinal",
                        )?;
                        model.verified[ord] = true;
                    } else {
                        check(
                            model.verified[ord],
                            "M-MESH-4@dedup-truth",
                            "dedup reported on unverified ordinal",
                        )?;
                    }
                    self.workers[i].outbox.remove(meta.key);
                }
                Err(_) => {
                    // Acceptable only if the run already completed/closed.
                    check(
                        model.complete,
                        "M-MESH-4@flush-err",
                        "valid outbox flush unexpectedly rejected on live run",
                    )?;
                    self.workers[i].outbox.remove(meta.key);
                }
            }
        }
        // Also test late duplicate flushes if any were recorded after eviction.
        let late = std::mem::take(&mut self.workers[i].late_outbox);
        for (attempt, unit) in late {
            if model.verified[unit.ordinal as usize] && !model.complete {
                let png = make_png(unit.ordinal)?;
                let lane = self.workers[i].lane;
                let run_id = self.run_id;
                let fresh = self
                    .runtime
                    .block_on(
                        self.driver
                            .flush_reconnected(lane, run_id, attempt, unit, png),
                    )
                    .at("M-MESH-4@late-dup")?;
                check(
                    !fresh,
                    "M-MESH-4@late-dup-false",
                    "late duplicate flush must return Ok(false)",
                )?;
            }
        }
        Ok(())
    }

    fn drain_verified_nonblocking(&mut self, model: &mut Model) -> Result<()> {
        let Some(run) = self.run.as_mut() else {
            return Ok(());
        };
        for _ in 0..FRAMES.len() * 2 {
            let next = self.runtime.block_on(async {
                tokio::select! {
                    biased;
                    ev = run.next() => Some(ev),
                    _ = std::future::ready(()) => None,
                }
            });
            let Some(ev) = next else { break };
            match ev.at("M-MESH-4@drain")? {
                Event::Render { attempt, unit } => {
                    let ord = unit.ordinal as usize;
                    check(
                        !model.verified[ord],
                        "M-MESH-4@home-dup",
                        "home re-rendered already verified frame",
                    )?;
                    let png = make_png(unit.ordinal)?;
                    self.runtime
                        .block_on(run.rendered(attempt, unit, png, 10_000))
                        .at("M-MESH-4@home-render")?;
                    model.verified[ord] = true;
                }
                Event::Verified { unit, png, .. } => {
                    let ord = unit.ordinal as usize;
                    let img = image::load_from_memory(&png)
                        .at("M-MESH-4@decode")?
                        .to_rgba8();
                    check(
                        img.as_raw() == &rgba_pixels(unit.ordinal),
                        "M-MESH-4@psnr-inf",
                        "verified pixels diverged",
                    )?;
                    model.verified[ord] = true;
                }
                Event::Complete => {
                    check(
                        model.verified.iter().all(|&v| v),
                        "M-MESH-4@complete-all",
                        "run completed with missing frames",
                    )?;
                    model.complete = true;
                    break;
                }
            }
        }
        Ok(())
    }
}

impl AppTest for SelfHealingMesh {
    type App = App;
    type State = Model;
    type Action = Op;
    type Reply = serde_json::Value;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "self_healing_mesh".into(),
            description: Some(
                "M-MESH-1..4: >=60s grace, HealthProbe fast-fail, 1-hop mesh, outbox & idempotent flush".into(),
            ),
            max_steps: Some(25),
            ..Default::default()
        }
    }

    fn open(&self, ctx: &mut Ctx<Model>) -> Result<App> {
        let app = App::new(ctx)?;
        ctx.state.now_s = 0;
        ctx.state.workers = vec![WorkerState::Idle, WorkerState::Idle];
        ctx.state.verified = [false; FRAMES.len()];
        ctx.state.verified[0] = true;
        ctx.state.complete = false;
        Ok(app)
    }

    fn choices(&self, app: &App, ctx: &Ctx<Model>) -> Vec<Choice<Op>> {
        let model = &ctx.state;
        if model.complete {
            return vec![];
        }
        let mut choices = Vec::new();
        for i in 0..2 {
            match model.workers[i] {
                WorkerState::Idle => {
                    if !model.verified.iter().all(|&v| v) {
                        choices.push(Choice::exact(Op::OfferAndLease(i)).weight(14));
                    }
                }
                WorkerState::Leased => {
                    choices.push(Choice::exact(Op::RenderOnline(i)).weight(10));
                    choices.push(Choice::exact(Op::DisconnectUnclean(i)).weight(14));
                }
                WorkerState::Reconnecting { .. } => {
                    if !app.workers[i].leased.is_empty() {
                        choices.push(Choice::exact(Op::RenderOfflineToOutbox(i)).weight(16));
                    }
                    choices.push(Choice::exact(Op::ProbeHealth(i, ProbeFlip::Healthy)).weight(8));
                    choices.push(Choice::exact(Op::ProbeHealth(i, ProbeFlip::Unknown)).weight(5));
                    choices.push(Choice::exact(Op::ProbeHealth(i, ProbeFlip::Unhealthy)).weight(6));
                    choices.push(Choice::exact(Op::ProbeHealth(i, ProbeFlip::Terminated)).weight(6));
                    choices.push(Choice::exact(Op::ReconnectDirect(i)).weight(12));
                    if matches!(model.workers[1 - i], WorkerState::Idle | WorkerState::Leased) {
                        choices.push(Choice::exact(Op::ReconnectMeshHop(i)).weight(12));
                    }
                }
                WorkerState::MeshBridged { .. } => {
                    choices.push(Choice::exact(Op::ReconnectDirect(i)).weight(10));
                    choices.push(Choice::exact(Op::TamperedFlush(i)).weight(8));
                }
                WorkerState::Evicted => {
                    choices.push(Choice::exact(Op::ReconnectDirect(i)).weight(8));
                }
            }
        }
        choices.push(Choice::exact(Op::AdvanceClock(10)).weight(8));
        choices.push(Choice::exact(Op::AdvanceClock(50)).weight(6));
        choices.push(Choice::exact(Op::HomeStep).weight(6));
        choices
    }

    fn act(&self, app: &mut App, op: Op, ctx: &mut Ctx<Model>) -> Result<serde_json::Value> {
        let model = &mut ctx.state;
        match op {
            Op::OfferAndLease(i) => {
                if app.workers[i].envelope.is_none()
                    && let Some(env) = app.driver.offer(app.workers[i].lane).at("M-MESH-1@offer")?
                {
                    let _ = app.driver.fetch(&env).at("M-MESH-1@fetch")?;
                    app.workers[i].envelope = Some(env);
                }
                if let Some(env) = &app.workers[i].envelope
                    && let Some(lease) = app.driver.take(env).at("M-MESH-1@take")?
                {
                    app.workers[i].leased = lease
                        .units
                        .into_iter()
                        .map(|unit| PendingUnit {
                            attempt: lease.attempt,
                            unit,
                        })
                        .collect();
                    model.workers[i] = WorkerState::Leased;
                }
            }
            Op::RenderOnline(i) => {
                if let Some(item) = app.workers[i].leased.first().cloned()
                    && let Some(env) = &app.workers[i].envelope
                {
                    let png = make_png(item.unit.ordinal)?;
                    if app
                        .runtime
                        .block_on(app.driver.deliver(env, item.attempt, item.unit, png))
                        .is_ok()
                    {
                        let ord = item.unit.ordinal as usize;
                        check(
                            !model.verified[ord],
                            "M-MESH-4@online-dup",
                            "double commit online",
                        )?;
                        model.verified[ord] = true;
                        app.workers[i].leased.remove(0);
                    }
                    if app.workers[i].leased.is_empty() {
                        app.workers[i].envelope = None;
                        let _ = app.driver.credit(app.workers[i].lane, true);
                        model.workers[i] = WorkerState::Idle;
                    }
                }
            }
            Op::DisconnectUnclean(i) => {
                let entered = app.driver.disconnect_unclean(app.workers[i].lane);
                if entered {
                    model.workers[i] = WorkerState::Reconnecting {
                        since: model.now_s,
                        health: 0,
                    };
                } else {
                    app.workers[i].leased.clear();
                    app.workers[i].envelope = None;
                    model.workers[i] = WorkerState::Evicted;
                }
            }
            Op::RenderOfflineToOutbox(i) => {
                if let Some(item) = app.workers[i].leased.first().cloned() {
                    let png = make_png(item.unit.ordinal)?;
                    let key = OutboxKey {
                        run: app.run_id,
                        offer: [1; 16],
                        attempt: item.attempt,
                        ordinal: item.unit.ordinal,
                    };
                    app.workers[i]
                        .outbox
                        .push(
                            key,
                            item.unit.frame,
                            sequence(FRAMES.to_vec()).recipe,
                            COHORT.profile,
                            500,
                            &png,
                        )
                        .at("M-MESH-4@outbox-push")?;
                    app.workers[i].late_outbox.push((item.attempt, item.unit));
                    app.workers[i].leased.remove(0);
                }
            }
            Op::ProbeHealth(i, flip) => {
                let status = flip.status();
                let _ = app.driver.report_health(app.workers[i].lane, status);
                if let WorkerState::Reconnecting { since, .. } = model.workers[i] {
                    if status.is_dead() {
                        model.workers[i] = WorkerState::Evicted;
                        app.workers[i].leased.clear();
                        app.workers[i].envelope = None;
                    } else {
                        model.workers[i] = WorkerState::Reconnecting {
                            since,
                            health: u8::from(status == HealthStatus::Healthy),
                        };
                    }
                }
            }
            Op::ReconnectDirect(i) => {
                let admitted = app
                    .driver
                    .connect_reconnecting(&mut app.workers[i].lane, None)
                    .at("M-MESH-1@reconnect-direct")?;
                check(
                    admitted,
                    "M-MESH-1@reconnect-direct-admit",
                    "direct reconnect refused",
                )?;
                app.flush_worker_outbox(i, model)?;
                app.workers[i].leased.clear();
                app.workers[i].envelope = None;
                app.driver
                    .credit(app.workers[i].lane, true)
                    .at("M-MESH-1@credit")?;
                model.workers[i] = WorkerState::Idle;
            }
            Op::ReconnectMeshHop(i) => {
                let relay = 1 - i;
                let relay_id = app.workers[relay].lane.id;
                let admitted = app
                    .driver
                    .connect_reconnecting(&mut app.workers[i].lane, Some(relay_id))
                    .at("M-MESH-2@reconnect-mesh")?;
                check(admitted, "M-MESH-2@mesh-admit", "mesh reconnect refused")?;
                model.workers[i] = WorkerState::MeshBridged { relay };
                app.flush_worker_outbox(i, model)?;
                app.workers[i].leased.clear();
                app.workers[i].envelope = None;
            }
            Op::AdvanceClock(secs) => {
                let step = secs.min(10);
                let mut left = secs;
                while left > 0 {
                    let chunk = left.min(step);
                    app.driver.advance(Duration::from_secs(chunk));
                    model.now_s += chunk;
                    for i in 0..2 {
                        if matches!(model.workers[i], WorkerState::Leased)
                            && let Some(env) = &app.workers[i].envelope
                            && let Some(item) = app.workers[i].leased.first()
                        {
                            let _ = app.driver.heartbeat(env, item.attempt);
                        }
                    }
                    let evicted = app.driver.tick_grace();
                    for i in 0..2 {
                        if let WorkerState::Reconnecting { since, .. } = model.workers[i] {
                            let should_evict = model.now_s - since >= GRACE_S;
                            let was_evicted = evicted.contains(&app.workers[i].lane.id);
                            check(
                                should_evict == was_evicted,
                                "M-MESH-1@grace-exact-60s",
                                "grace eviction timing mismatch",
                            )?;
                            if was_evicted {
                                model.workers[i] = WorkerState::Evicted;
                                app.workers[i].leased.clear();
                                app.workers[i].envelope = None;
                            }
                        }
                    }
                    left -= chunk;
                }
            }
            Op::TamperedFlush(i) => {
                if !model.complete {
                    let mut bad = make_png(1)?;
                    bad[12] ^= 0xff;
                    let lane = app.workers[i].lane;
                    let run_id = app.run_id;
                    let res = app.runtime.block_on(app.driver.flush_reconnected(
                        lane,
                        run_id,
                        [7; 16],
                        Unit {
                            ordinal: 1,
                            frame: FRAMES[1],
                            recipe_index: 0,
                        },
                        bad,
                    ));
                    check(
                        res.is_err(),
                        "M-MESH-4@tamper-reject",
                        "tampered flush must be rejected",
                    )?;
                }
            }
            Op::HomeStep => {
                app.drain_verified_nonblocking(model)?;
            }
            Op::DrainRun => {
                for i in 0..2 {
                    if matches!(model.workers[i], WorkerState::Reconnecting { .. }) {
                        app.driver
                            .report_health(app.workers[i].lane, HealthStatus::Terminated);
                        model.workers[i] = WorkerState::Evicted;
                        app.workers[i].leased.clear();
                        app.workers[i].envelope = None;
                    } else if matches!(model.workers[i], WorkerState::Leased | WorkerState::MeshBridged { .. }) {
                        app.driver.disconnect(app.workers[i].lane);
                        model.workers[i] = WorkerState::Evicted;
                        app.workers[i].leased.clear();
                        app.workers[i].envelope = None;
                    }
                }
                app.drain_verified_nonblocking(model)?;
            }
        }
        Ok(serde_json::json!({
            "now_s": model.now_s,
            "verified": model.verified.iter().filter(|&&v| v).count(),
            "complete": model.complete
        }))
    }

    fn check(&self, app: &App, ctx: &Ctx<Model>) -> Result<()> {
        app.audit(&ctx.state)
    }

    fn finish(&self, app: &mut App, ctx: &mut Ctx<Model>) -> Result<()> {
        if !ctx.state.complete {
            let _ = self.act(app, Op::DrainRun, ctx)?;
        }
        check(
            ctx.state.complete && ctx.state.verified.iter().all(|&v| v),
            "M-MESH-4@finish-all-frames",
            "run failed to verify 100% of frames",
        )?;
        drop(app.run.take());
        Ok(())
    }
}