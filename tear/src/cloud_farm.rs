//! M-CLOUD-1..4. Tear drives the production reservation store and Home together.
//! Only provider replies, transport delivery, the monotonic clock and the tiny
//! frame source are controlled. Neither secrets nor random IDs enter Tear's tape.
#[path = "../tests/support/farm_fixture.rs"]
mod fixture;

use crate::harness::{
    self, AppTest, Choice, Ctx,
    daemon::{TrialDir, trial_dir},
};
use ba_farm::{
    Id, Unit,
    broker::{Event, RunHandle},
    home::testing::{Driver, Envelope, Participant},
};
use ba_imaging::{PngChannels, encode_png_rgba8};
use ba_supervisor::farm::{
    self,
    cloud::{Ledger, Limits, Request, Store},
};
use fixture::{COHORT, address, broker, peer, sequence};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{path::Path, time::Duration};
use tear_host::{ErasedTest, Failure, TestInfo};
use tokio::runtime::{Builder, Runtime};

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    vec![harness::test(CloudFarm)]
}

const SESSION: &str = "shot";
const OTHER: &str = "other";
const RATE: u64 = 1_000_001;
// 421 seconds rounds to eight minutes, plus two for stopping. Round each
// reservation up to a whole micro-dollar before adding the pool together.
const UNIT: u64 = 166_667;
const LIMITS: Limits = Limits {
    max_instances: 2,
    max_hourly_micro: 3 * RATE,
    max_total_micro: 3 * UNIT,
    idle_shutdown_s: 180,
    max_lifetime_s: 421,
};
const FRAMES: [i32; 3] = [7, 11, 15];
const LOST_INTENT: &str = "cloud-forget-intent";

type Result<T> = std::result::Result<T, Failure>;

// Do not forward transport or credential-bearing errors to the test report.
trait Checked<T> {
    fn at(self, id: &str) -> Result<T>;
}

impl<T, E> Checked<T> for std::result::Result<T, E> {
    fn at(self, id: &str) -> Result<T> {
        self.map_err(|_| Failure::assert(id, "operation unexpectedly refused"))
    }
}

fn check(ok: bool, id: &str) -> Result<()> {
    ok.then_some(())
        .ok_or_else(|| Failure::assert(id, "invariant violated"))
}

struct CloudFarm;

#[derive(Serialize, Deserialize)]
enum Op {
    Reserve,
    Join(usize),
    Render(usize),
    Resolve(Outcome),
    Advance(u64),
    Rotate,
    Restart,
    Down,
    Terminal(usize),
}

#[derive(Clone, Copy, Serialize, Deserialize, PartialEq)]
enum Outcome {
    Return,
    Disconnect,
    Revoke,
}

#[derive(Serialize)]
struct Machine {
    started: u64,
    touched: u64,
    known: bool,
    retiring: bool,
}

impl Machine {
    fn deadline(&self) -> u64 {
        (self.touched + LIMITS.idle_shutdown_s).min(self.started + LIMITS.max_lifetime_s)
    }

    fn charge(&self, now: u64) -> u64 {
        let seconds = (now - self.started).max(1).div_ceil(60) * 60 + 120;
        let measured = (seconds * RATE).div_ceil(3600);
        if self.known {
            measured
        } else {
            measured.max(UNIT)
        }
    }
}

#[derive(Default, Serialize)]
struct Model {
    now: u64,
    spent: u64,
    machines: Vec<Machine>,
    next_worker: u8,
    renders: u8,
    busy: Option<usize>,
}

impl Model {
    fn request(&self, count: u32) -> Request<'static> {
        Request {
            session: SESSION,
            preset: "render",
            rate_micro: RATE,
            count,
            keep_warm_s: LIMITS.idle_shutdown_s,
            now: self.now,
            max_usd_micro: Some(UNIT * u64::from(count)),
        }
    }

    fn fits(&self, count: u32) -> bool {
        let pool = self.machines.len() as u64 + u64::from(count);
        pool <= u64::from(LIMITS.max_instances)
            && self.spent + pool * UNIT <= LIMITS.max_total_micro
    }

    fn audit(&self, ledger: &Ledger) -> Result<()> {
        check(
            ledger.instances.len() == self.machines.len(),
            "M-CLOUD-1@liabilities",
        )?;
        if ledger.spent_micro != self.spent {
            return Err(Failure::mismatch(
                "M-CLOUD-1@spent",
                self.spent,
                ledger.spent_micro,
            ));
        }
        for count in 0..=3 {
            let plan = ledger.plan(LIMITS, self.request(count));
            check(plan.is_ok() == self.fits(count), "M-CLOUD-1@admission")?;
            if let Ok(p) = plan {
                let pool = self.machines.len() as u64 + u64::from(count);
                check(
                    p.hourly_micro == pool * RATE
                        && p.total_micro == self.spent + pool * UNIT
                        && p.unit_micro == UNIT
                        && p.additional_micro == u64::from(count) * UNIT,
                    "M-CLOUD-1@quote",
                )?;
            }
        }
        let mut short = self.request(1);
        short.max_usd_micro = Some(UNIT - 1);
        check(ledger.plan(LIMITS, short).is_err(), "M-CLOUD-1@request-cap")?;
        let tight = Limits {
            max_hourly_micro: RATE - 1,
            ..LIMITS
        };
        check(
            ledger.plan(tight, self.request(1)).is_err(),
            "M-CLOUD-1@hourly-cap",
        )?;
        check(ledger.check_clock(self.now - 1).is_err(), "M-CLOUD-1@clock")
    }
}

struct Worker {
    lane: Participant,
    ticket: String,
    invite: String,
    tag: String,
    provider_id: String,
}

struct App {
    job: Option<Job>,
    driver: Option<Driver>,
    workers: Vec<Worker>,
    provider: String,
    document: Id,
    other: Id,
    runtime: Runtime,
    root: TrialDir,
}

fn open_driver(root: &Path) -> Driver {
    let mut driver = broker(root);
    let root = root.to_owned();
    driver.home = driver.home.with_document_check(
        move |name, id| matches!(farm::generation(&root, name), Ok(Some(current)) if id == current),
    );
    driver
}

impl App {
    fn store(&self) -> Result<Store> {
        let store = Store::open(self.root.path(), "fixture").at("M-CLOUD-1@reopen")?;
        check(
            store.ledger.provider_id == self.provider,
            "M-CLOUD-1@provider",
        )?;
        Ok(store)
    }

    fn audit(&self, model: &Model) -> Result<()> {
        let ledger = self.store()?.ledger;
        model.audit(&ledger)?;
        let home = &self.driver.as_ref().unwrap().home;
        check(
            self.workers.len() == model.machines.len()
                && home.active() == model.machines.iter().any(|w| !w.retiring),
            "M-CLOUD-4@broker-lifetime",
        )?;
        check(
            !home.can_start(self.document, &sequence(FRAMES.to_vec()))
                && home.roster(self.document).workers.is_empty(),
            "M-CLOUD-2@no-implicit-grant",
        )?;
        for (i, (m, w)) in model.machines.iter().zip(&self.workers).enumerate() {
            let row = ledger
                .instances
                .iter()
                .find(|r| r.tag == w.tag)
                .ok_or_else(|| Failure::assert("M-CLOUD-1@tag", "lost exact launch tag"))?;
            check(
                row.invite == w.invite
                    && row.id.as_deref() == m.known.then_some(w.provider_id.as_str())
                    && row.preset == "render"
                    && row.session == SESSION
                    && row.rate_micro == RATE
                    && row.reserved_micro == UNIT
                    && row.retiring == m.retiring,
                "M-CLOUD-1@reservation",
            )?;
            check(
                row.started_at == m.started
                    && row.last_active == m.touched
                    && row.keep_warm_until == m.deadline()
                    && row.expires_at == m.started + LIMITS.max_lifetime_s
                    && row.due(model.now) == (m.retiring || model.now >= m.deadline())
                    && row.due(m.deadline() - 1) == m.retiring
                    && row.due(m.deadline())
                    && row.due(m.touched - 1),
                "M-CLOUD-4@deadlines",
            )?;
            let state = if m.retiring {
                "gone"
            } else if model.busy == Some(i) {
                "busy"
            } else if m.known {
                "idle"
            } else {
                "pending"
            };
            let observed = home.invite_state(&w.invite);
            if observed != state {
                return Err(Failure::mismatch("M-CLOUD-2@membership", state, observed));
            }
        }
        Ok(())
    }
}

impl Worker {
    fn join(&mut self, driver: &mut Driver, document: Id, other: Id) -> Result<()> {
        let ids = std::slice::from_ref(&self.invite);
        check(
            driver
                .connect_warming(&mut self.lane, Some(&self.ticket))
                .at("M-CLOUD-2@join")?,
            "M-CLOUD-2@compatible",
        )?;
        check(
            driver.home.permit(SESSION, document, ids).is_err(),
            "M-CLOUD-2@warming",
        )?;
        driver.credit(self.lane, true).at("M-CLOUD-2@ready")?;
        // A lost acknowledgement must not let even the same key pair twice.
        let mut same = self.lane;
        let mut foreign = peer(99, COHORT);
        check(
            driver.connect(&mut same, Some(&self.ticket)).is_err()
                && driver.connect(&mut foreign, Some(&self.ticket)).is_err()
                && driver.connect(&mut foreign, None).is_err(),
            "M-CLOUD-2@replay",
        )?;
        check(
            driver.home.permit(OTHER, other, ids).is_err()
                && driver.home.permit(SESSION, other, ids).is_err(),
            "M-CLOUD-2@scope",
        )
    }

    fn retire(&self, driver: &mut Driver, already_gone: bool) -> Result<()> {
        if !already_gone {
            check(
                driver.home.revoke(&self.invite).at("M-CLOUD-4@revoke")?,
                "M-CLOUD-4@live",
            )?;
        }
        let mut old = self.lane;
        check(
            driver.home.invite_state(&self.invite) == "gone"
                && driver.connect(&mut old, Some(&self.ticket)).is_err()
                && driver.connect(&mut old, None).is_err(),
            "M-CLOUD-4@fenced",
        )
    }
}

// A real cloud-only sequence stays live between Render and Resolve. The model
// never chooses the delegated ordinal or asks the scheduler what should win.
struct Job {
    run: RunHandle,
    envelope: Envelope,
    attempt: Id,
    unit: Unit,
    permit: String,
    scene: Vec<u8>,
}

impl Job {
    fn start(
        driver: &Driver,
        workers: &[Worker],
        model: &Model,
        document: Id,
        i: usize,
    ) -> Result<Self> {
        let home = &driver.home;
        let w = &workers[i];
        let permit = home
            .permit(SESSION, document, std::slice::from_ref(&w.invite))
            .at("M-CLOUD-2@permit")?;
        let spec = sequence(FRAMES.to_vec());
        let mut other = spec.clone();
        other.session = OTHER.into();
        check(
            home.can_start_cloud(SESSION, &permit, &spec)
                && !home.can_start_cloud(OTHER, &permit, &other),
            "M-CLOUD-2@operation-scope",
        )?;
        let scene = [b"BLENDER".as_slice(), &[model.renders]].concat();
        let run = home
            .start_cloud_stream(spec, None, &permit, scene.len() as u64, scene.as_slice())
            .at("M-CLOUD-3@start")?
            .ok_or_else(|| Failure::assert("M-CLOUD-3@start", "ready lane refused"))?;
        for (j, other) in workers.iter().enumerate() {
            let m = &model.machines[j];
            if i != j && m.known && !m.retiring {
                check(
                    driver.offer(other.lane).at("M-CLOUD-2@other")?.is_none(),
                    "M-CLOUD-2@subset",
                )?;
            }
        }
        let envelope = driver
            .offer(w.lane)
            .at("M-CLOUD-3@offer")?
            .ok_or_else(|| Failure::assert("M-CLOUD-3@offer", "no delegation"))?;
        check(
            envelope.run() == run.id() && driver.fetch(&envelope).at("M-CLOUD-3@fetch")? == scene,
            "M-CLOUD-3@scene",
        )?;
        let lease = driver
            .take(&envelope)
            .at("M-CLOUD-3@claim")?
            .ok_or_else(|| Failure::assert("M-CLOUD-3@claim", "empty lease"))?;
        check(
            lease.owner == w.lane.owner && lease.units.len() == 1,
            "M-CLOUD-3@lease",
        )?;
        Ok(Self {
            run,
            envelope,
            attempt: lease.attempt,
            unit: lease.units[0],
            permit,
            scene,
        })
    }

    async fn resolve(
        mut self,
        driver: &mut Driver,
        worker: &mut Worker,
        outcome: Outcome,
    ) -> Result<()> {
        let png = frame(&self.scene, self.unit)?;
        match outcome {
            Outcome::Return => {
                let digest = driver
                    .deliver(&self.envelope, self.attempt, self.unit, png.clone())
                    .await
                    .at("M-CLOUD-3@commit")?;
                check(digest == ba_farm::sha256(&png), "M-CLOUD-3@digest")?;
                driver.credit(worker.lane, true).at("M-CLOUD-3@credit")?;
            }
            Outcome::Disconnect => {
                let old = worker.lane;
                driver.disconnect(old);
                check(
                    driver
                        .connect(&mut worker.lane, None)
                        .at("M-CLOUD-3@resume")?,
                    "M-CLOUD-3@ready",
                )?;
                driver.disconnect(old); // old EOF must not evict the replacement
            }
            Outcome::Revoke => worker.retire(driver, false)?,
        }
        if outcome != Outcome::Return {
            check(
                driver.fetch(&self.envelope).is_err()
                    && driver.heartbeat(&self.envelope, self.attempt).is_err()
                    && !matches!(driver.take(&self.envelope), Ok(Some(_))),
                "M-CLOUD-3@lost-attempt",
            )?;
        }
        check(
            driver
                .deliver(&self.envelope, self.attempt, self.unit, png)
                .await
                .is_err(),
            "M-CLOUD-3@late-result",
        )?;
        self.drain(outcome == Outcome::Return).await?;
        drop(self.run);
        check(driver.fetch(&self.envelope).is_err(), "M-CLOUD-3@closed")?;
        // Replay after credit is restored, so busy state cannot mask reuse.
        let spec = sequence(FRAMES.to_vec());
        check(
            !driver.home.can_start_cloud(SESSION, &self.permit, &spec)
                && !matches!(
                    driver.home.start_cloud_stream(
                        spec,
                        None,
                        &self.permit,
                        self.scene.len() as u64,
                        self.scene.as_slice()
                    ),
                    Ok(Some(_))
                ),
            "M-CLOUD-2@single-use",
        )
    }

    async fn drain(&mut self, contributed: bool) -> Result<()> {
        let mut verified = [false; FRAMES.len()];
        let mut local = [false; FRAMES.len()];
        for _ in 0..=FRAMES.len() * 2 {
            // Each action delivered or fenced the only remote lease. A wait
            // here is an orphaned lease, not an invitation to sleep and retry.
            let event = tokio::select! {
                biased;
                event = self.run.next() => event.at("M-CLOUD-3@progress")?,
                _ = std::future::ready(()) => return Err(Failure::assert("M-CLOUD-3@orphan", "home stalled")),
            };
            match event {
                Event::Render { attempt, unit } => {
                    let n = unit.ordinal as usize;
                    let accepted_remote = contributed && unit == self.unit;
                    check(
                        n < FRAMES.len() && !verified[n] && !local[n] && !accepted_remote,
                        "M-CLOUD-3@retry",
                    )?;
                    local[n] = true;
                    self.run
                        .rendered(attempt, unit, frame(&self.scene, unit)?, 1000)
                        .await
                        .at("M-CLOUD-3@home")?;
                }
                Event::Verified {
                    unit, png, done, ..
                } => {
                    let n = unit.ordinal as usize;
                    check(
                        FRAMES.get(n) == Some(&unit.frame)
                            && !verified[n]
                            && (local[n] || (contributed && unit == self.unit)),
                        "M-CLOUD-3@exactly-once",
                    )?;
                    verified[n] = true;
                    let image = image::load_from_memory(&png)
                        .at("M-CLOUD-3@png")?
                        .to_rgba8();
                    check(
                        image.dimensions() == (8, 8)
                            && image.as_raw() == &pixels(&self.scene, unit)
                            && done as usize == verified.iter().filter(|&&v| v).count(),
                        "M-CLOUD-3@receipt",
                    )?;
                }
                Event::Complete => {
                    return check(
                        verified.iter().all(|&v| v)
                            && self.run.home_only().is_some() != contributed,
                        "M-CLOUD-3@complete",
                    );
                }
            }
        }
        Err(Failure::assert("M-CLOUD-3@bounded", "too many events"))
    }
}

fn pixels(scene: &[u8], unit: Unit) -> Vec<u8> {
    [
        ba_farm::sha256(scene)[0],
        unit.frame as u8,
        unit.ordinal as u8,
        255,
    ]
    .repeat(64)
}

fn frame(scene: &[u8], unit: Unit) -> Result<Vec<u8>> {
    encode_png_rgba8(8, 8, &pixels(scene, unit), PngChannels::Rgba).at("M-CLOUD-3@encode")
}

impl App {
    fn reap(&mut self, op: Op, ledger: &mut Ledger, m: &mut Model) -> Result<()> {
        // Keep a previously valid operation across time, generation and
        // broker changes. Check the authorization gate before the timer runs.
        let old = self.driver.as_ref().unwrap();
        let permit = m
            .machines
            .iter()
            .position(|w| w.known && !w.retiring)
            .map(|i| {
                old.home.permit(
                    SESSION,
                    self.document,
                    std::slice::from_ref(&self.workers[i].invite),
                )
            })
            .transpose()
            .at("M-CLOUD-2@before-expiry")?;
        match op {
            Op::Advance(seconds) => {
                m.now += seconds;
                old.advance(Duration::from_secs(seconds));
            }
            Op::Restart => {
                // Reopen the same trust directory with the same identity.
                drop(self.driver.take());
                self.driver = Some(open_driver(self.root.path()));
            }
            Op::Rotate => {
                farm::rotate(self.root.path(), SESSION).at("M-CLOUD-2@rotate")?;
                self.document =
                    farm::grant(self.root.path(), SESSION).at("M-CLOUD-2@new-document")?;
            }
            Op::Down => {}
            _ => unreachable!(),
        }
        let driver = self.driver.as_mut().unwrap();
        if let Some(permit) = permit
            && !matches!(op, Op::Down | Op::Advance(0..120))
        {
            check(
                !driver
                    .home
                    .can_start_cloud(SESSION, &permit, &sequence(FRAMES.to_vec())),
                "M-CLOUD-2@expired-permit",
            )?;
        }
        for (i, machine) in m.machines.iter_mut().enumerate() {
            if machine.retiring {
                continue;
            }
            let ttl = if machine.known {
                LIMITS.max_lifetime_s
            } else {
                300
            };
            let gone = matches!(op, Op::Restart | Op::Rotate) || m.now >= machine.started + ttl;
            let row = &mut ledger.instances[i];
            check(
                row.due(m.now) == (m.now >= machine.deadline()),
                "M-CLOUD-4@idle-cutoff",
            )?;
            if gone || matches!(op, Op::Down) || (machine.known && row.due(m.now)) {
                self.workers[i].retire(driver, gone)?;
                row.retiring = true;
                machine.retiring = true;
            }
        }
        // Late redemption and resume must fail even before the periodic sweep.
        driver.home.expire_invites();
        Ok(())
    }
}

impl AppTest for CloudFarm {
    type App = App;
    type State = Model;
    type Action = Op;
    type Reply = Value;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "cloud_farm".into(),
            description: Some(
                "M-CLOUD-1..4: durable spend, one-shot grants, preemption and teardown".into(),
            ),
            max_steps: Some(20),
            bug: Some(LOST_INTENT.into()),
            ..Default::default()
        }
    }

    fn open(&self, ctx: &mut Ctx<Model>) -> Result<App> {
        let root = trial_dir(&ctx.host, "cloud-farm")?;
        let mut store = Store::open(root.path(), "fixture").at("M-CLOUD-1@open")?;
        ctx.state.now = 1_800_000_000;
        store.ledger.updated_at = ctx.state.now;
        store.save().at("M-CLOUD-1@install")?;
        Ok(App {
            job: None,
            driver: Some(open_driver(root.path())),
            workers: Vec::new(),
            provider: store.ledger.provider_id,
            document: farm::grant(root.path(), SESSION).at("M-CLOUD-2@document")?,
            other: farm::grant(root.path(), OTHER).at("M-CLOUD-2@other-document")?,
            runtime: Builder::new_current_thread()
                .enable_time()
                .build()
                .at("M-CLOUD-3@runtime")?,
            root,
        })
    }

    fn choices(&self, _: &App, ctx: &Ctx<Model>) -> Vec<Choice<Op>> {
        let m = &ctx.state;
        if m.busy.is_some() {
            return vec![
                Choice::exact(Op::Resolve(Outcome::Return)).weight(12),
                Choice::exact(Op::Resolve(Outcome::Disconnect)).weight(8),
                Choice::exact(Op::Resolve(Outcome::Revoke)).weight(6),
            ];
        }
        let mut choices = vec![];
        if m.fits(1) {
            choices.push(Choice::exact(Op::Reserve).weight(10));
        }
        for (i, machine) in m.machines.iter().enumerate() {
            choices.push(if machine.retiring {
                Choice::exact(Op::Terminal(i)).weight(12)
            } else if machine.known {
                Choice::exact(Op::Render(i)).weight(18)
            } else {
                Choice::exact(Op::Join(i)).weight(18)
            });
        }
        if m.machines.iter().any(|w| !w.retiring) {
            choices.extend([
                Choice::exact(Op::Advance(61)).weight(3),
                Choice::exact(Op::Advance(120)).weight(2),
                Choice::exact(Op::Advance(180)),
                Choice::exact(Op::Advance(300)),
                Choice::exact(Op::Advance(421)),
                Choice::exact(Op::Rotate),
                Choice::exact(Op::Restart),
                Choice::exact(Op::Down),
            ]);
        }
        choices
    }

    fn act(&self, app: &mut App, op: Op, ctx: &mut Ctx<Model>) -> Result<Value> {
        let lose = ctx.bug(LOST_INTENT) && matches!(op, Op::Reserve);
        let m = &mut ctx.state;
        let mut store = app.store()?;
        let ledger = &mut store.ledger;
        let driver = app.driver.as_mut().unwrap();
        match op {
            Op::Reserve => {
                let home = &driver.home;
                let (invite, ticket) = home
                    .invite(
                        SESSION,
                        app.document,
                        address(home.id()),
                        LIMITS.max_lifetime_s,
                    )
                    .at("M-CLOUD-2@invite")?;
                check(ticket.starts_with("bkt1_"), "M-CLOUD-2@ticket-format")?;
                let tag = ledger
                    .reserve(LIMITS, m.request(1), &invite)
                    .at("M-CLOUD-1@reserve")?;
                app.workers.push(Worker {
                    lane: peer(m.next_worker, COHORT),
                    ticket,
                    invite,
                    tag,
                    provider_id: format!("vm-{}", m.next_worker),
                });
                m.next_worker += 1;
                m.machines.push(Machine {
                    started: m.now,
                    touched: m.now,
                    known: false,
                    retiring: false,
                });
            }
            Op::Join(i) => {
                // The create acknowledgement arrives in a later transaction.
                // Until then, a lost reply still occupies its full reservation.
                let worker = &mut app.workers[i];
                worker.join(driver, app.document, app.other)?;
                ledger.instances[i].id = Some(worker.provider_id.clone());
                ledger.instances[i].touch(m.now);
                m.machines[i].known = true;
                m.machines[i].touched = m.now;
            }
            Op::Render(i) => {
                m.renders += 1;
                app.job = Some(Job::start(driver, &app.workers, m, app.document, i)?);
                m.busy = Some(i);
            }
            Op::Resolve(outcome) => {
                let i = m.busy.take().unwrap();
                let job = app.job.take().unwrap();
                app.runtime
                    .block_on(job.resolve(driver, &mut app.workers[i], outcome))?;
                if outcome == Outcome::Revoke {
                    ledger.instances[i].retiring = true;
                    m.machines[i].retiring = true;
                } else {
                    ledger.instances[i].touch(m.now);
                    m.machines[i].touched = m.now;
                }
            }
            Op::Terminal(i) => {
                let worker = app.workers.remove(i);
                ledger.release(&worker.tag, m.now).at("M-CLOUD-1@settle")?;
                m.spent += m.machines.remove(i).charge(m.now);
                check(
                    ledger.release(&worker.tag, m.now).is_err(),
                    "M-CLOUD-1@double-settle",
                )?;
            }
            Op::Advance(_) | Op::Rotate | Op::Restart | Op::Down => app.reap(op, ledger, m)?,
        }
        ledger.updated_at = m.now;
        if !lose {
            store.save().at("M-CLOUD-1@save")?;
        }
        let home = &app.driver.as_ref().unwrap().home;
        let grants: Vec<_> = app
            .workers
            .iter()
            .map(|w| home.invite_state(&w.invite))
            .collect();
        Ok(json!({"grants":grants, "spent_micro":store.ledger.spent_micro}))
    }

    fn check(&self, app: &App, ctx: &Ctx<Model>) -> Result<()> {
        app.audit(&ctx.state)
    }

    fn finish(&self, app: &mut App, ctx: &mut Ctx<Model>) -> Result<()> {
        if ctx.state.busy.is_some() {
            self.act(app, Op::Resolve(Outcome::Revoke), ctx)?;
        }
        self.act(app, Op::Down, ctx)?;
        self.check(app, ctx)?;
        while !ctx.state.machines.is_empty() {
            self.act(app, Op::Terminal(0), ctx)?;
            self.check(app, ctx)?;
        }
        check(
            !app.driver.as_ref().unwrap().home.active(),
            "M-CLOUD-4@teardown",
        )?;
        let runs = app.root.path().join("receipts");
        if runs.try_exists().at("M-CLOUD-4@journal-root")? {
            check(
                runs.read_dir().at("M-CLOUD-4@journal")?.next().is_none(),
                "M-CLOUD-4@cleanup",
            )?;
        }
        Ok(())
    }
}
